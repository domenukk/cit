//! High-Level IR Optimizations.
//!
//! Provides scalar replacement of aggregates (SRA), dominator-tree scoped
//! value numbering with memory partition tracking (CSE), loop-invariant
//! code motion (LICM), constant-trip loop unrolling, and dead code elimination (DCE).

pub mod cfg;
pub mod cse;
pub mod dce;
pub mod fsm_thread;
pub mod licm;
pub mod licm_fields;
pub mod loops;
pub mod sra;
pub mod sra_field_types;
pub mod sra_param_provenance;
pub mod sra_phi;
pub mod sra_provenance;
pub mod tco;

use crate::jit::ir::{IrFunction, IrType, ValueId};
use rustc_hash::{FxHashMap, FxHashSet};

/// Runs the complete high-level IR optimization pipeline on `func`.
///
/// Pipeline order:
/// 1. CFG simplification (eliminate unreachable blocks and thread empty trampolines)
/// 2. SRA & Allocation Sinking (eliminate non-escaping object/array temporaries)
/// 3. LICM (hoist loop invariants and bounds guards out of loops)
/// 4. CSE & Algebraic Folding (deduplicate expressions and fold constants)
/// 5. DCE (remove unused pure/reads-mem instructions)
/// 6. Loop rotation & final CFG cleanup pass
#[cfg(any(debug_assertions, test))]
fn verify_reachable_dominance(func: &IrFunction) -> Result<(), String> {
    let mut def_b: std::collections::HashMap<crate::jit::ir::ValueId, crate::jit::ir::BlockId> =
        std::collections::HashMap::new();
    for (bi, blk) in func.blocks().iter().enumerate() {
        let b_id = crate::jit::ir::BlockId(bi as u32);
        for &p in &blk.params {
            def_b.insert(p, b_id);
        }
        for &iv in &blk.insts {
            def_b.insert(iv, b_id);
        }
    }
    let idom = loops::compute_idom(func);
    let mut reachable = std::collections::HashSet::new();
    let mut stack = vec![func.entry()];
    reachable.insert(func.entry());
    while let Some(curr) = stack.pop() {
        match &func.block(curr).term {
            crate::jit::ir::Terminator::Jump { target, .. } => {
                if reachable.insert(*target) {
                    stack.push(*target);
                }
            }
            crate::jit::ir::Terminator::Brif { then_block, else_block, .. } => {
                if reachable.insert(*then_block) {
                    stack.push(*then_block);
                }
                if reachable.insert(*else_block) {
                    stack.push(*else_block);
                }
            }
            _ => {}
        }
    }
    for &b_id in &reachable {
        let blk = func.block(b_id);
        for &iv in &blk.insts {
            if let Some(node) = func.node(iv) {
                for &op in node.operands() {
                    if let Some(&db) = def_b.get(&op) {
                        if !loops::dominates(db, b_id, &idom) {
                            return Err(format!(
                                "block {} inst v{} ({:?}) uses v{} defined in non-dominating block {}",
                                b_id.0, iv.0, node.op, op.0, db.0
                            ));
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[inline]
fn check_pass(func: &IrFunction, _pass_name: &str) {
    #[cfg(any(debug_assertions, test))]
    {
        if let Err(e) = func.verify_ssa_integrity() {
            panic!("SSA integrity violated after pass {}: {}", _pass_name, e);
        }
        if let Err(e) = verify_reachable_dominance(func) {
            panic!("SSA dominance violated after pass {}: {}", _pass_name, e);
        }
    }
    #[cfg(not(any(debug_assertions, test)))]
    let _ = func;
}

fn has_cfg_backedge(func: &IrFunction) -> bool {
    let n = func.blocks().len();
    if n < 2 {
        return false;
    }
    let mut state = vec![0u8; n];
    let mut stack: Vec<(usize, usize)> = vec![(func.entry().0 as usize, 0)];
    state[func.entry().0 as usize] = 1;
    while let Some((u, step)) = stack.last_mut() {
        let u_idx = *u;
        let next_succ = match (&func.blocks()[u_idx].term, *step) {
            (crate::jit::ir::Terminator::Jump { target, .. }, 0) => Some(target.0 as usize),
            (crate::jit::ir::Terminator::Brif { then_block, .. }, 0) => Some(then_block.0 as usize),
            (crate::jit::ir::Terminator::Brif { else_block, .. }, 1) => Some(else_block.0 as usize),
            _ => None,
        };
        if let Some(v) = next_succ {
            *step += 1;
            if v < n {
                if state[v] == 1 {
                    return true;
                }
                if state[v] == 0 {
                    state[v] = 1;
                    stack.push((v, 0));
                }
            }
        } else {
            state[u_idx] = 2;
            stack.pop();
        }
    }
    false
}

fn run_early_loop_unroll_and_split(
    func: &mut IrFunction,
    callee_summaries: &std::collections::HashMap<
        crate::jit::ir::CalleeId,
        sra::CalleeEscapeSummary,
    >,
) {
    if loops::run_small_nest_unroll(func, callee_summaries) {
        check_pass(func, "unroll_small_nest");
    }
    for _unroll_round in 0..2 {
        if loops::run_inner_loop_unroll(func) || sra_phi::unroll_innermost_branchy_loops(func) {
            check_pass(func, "unroll_small_inner");
            cfg::run_cfg_opt(func);
            cse::run_cse_with_callees(func, callee_summaries);
            cfg::run_cfg_opt(func);
        } else {
            break;
        }
    }
    if loops::run_modulo_wrap_loop_split(func) {
        check_pass(func, "modulo_wrap_split");
        cfg::run_cfg_opt(func);
        cse::run_cse_with_callees(func, callee_summaries);
        cfg::run_cfg_opt(func);
    }
    if loops::run_boundary_prefix_loop_split(func) {
        check_pass(func, "boundary_prefix_split");
        cfg::run_cfg_opt(func);
        cse::run_cse_with_callees(func, callee_summaries);
        cfg::run_cfg_opt(func);
        if loops::run_inner_loop_unroll(func) || sra_phi::unroll_innermost_branchy_loops(func) {
            check_pass(func, "unroll_split_prefix");
            cfg::run_cfg_opt(func);
            cse::run_cse_with_callees(func, callee_summaries);
            cfg::run_cfg_opt(func);
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct HomogeneityKey {
    origin: ValueId,
    load_ty: IrType,
}

struct ParamEdgeIndex {
    incoming: FxHashMap<ValueId, Vec<ValueId>>,
    outgoing: FxHashMap<ValueId, Vec<ValueId>>,
}

fn build_param_edge_index(func: &IrFunction) -> ParamEdgeIndex {
    let mut incoming: FxHashMap<ValueId, Vec<ValueId>> = FxHashMap::default();
    let mut outgoing: FxHashMap<ValueId, Vec<ValueId>> = FxHashMap::default();
    for b in func.blocks() {
        match &b.term {
            crate::jit::ir::Terminator::Jump { target, args } => {
                let params = &func.block(*target).params;
                for (&p, &a) in params.iter().zip(args.iter()) {
                    incoming.entry(p).or_default().push(a);
                    outgoing.entry(a).or_default().push(p);
                }
            }
            crate::jit::ir::Terminator::Brif {
                then_block,
                then_args,
                else_block,
                else_args,
                ..
            } => {
                for (target, args) in [(then_block, then_args), (else_block, else_args)] {
                    let params = &func.block(*target).params;
                    for (&p, &a) in params.iter().zip(args.iter()) {
                        incoming.entry(p).or_default().push(a);
                        outgoing.entry(a).or_default().push(p);
                    }
                }
            }
            _ => {}
        }
    }
    ParamEdgeIndex { incoming, outgoing }
}

fn find_may_aliases_with_edges(
    origin: ValueId,
    outgoing: &FxHashMap<ValueId, Vec<ValueId>>,
) -> FxHashSet<ValueId> {
    let mut aliases = FxHashSet::default();
    aliases.insert(origin);
    let mut worklist = vec![origin];
    while let Some(v) = worklist.pop() {
        if let Some(targets) = outgoing.get(&v) {
            for &p in targets {
                if aliases.insert(p) {
                    worklist.push(p);
                }
            }
        }
    }
    aliases
}

/// Collects all `ValueId`s that may alias `origin` via `Jump` or `Brif` block-parameter edges.
pub(crate) fn find_may_aliases(func: &IrFunction, origin: ValueId) -> FxHashSet<ValueId> {
    let mut outgoing: FxHashMap<ValueId, Vec<ValueId>> = FxHashMap::default();
    for b in func.blocks() {
        match &b.term {
            crate::jit::ir::Terminator::Jump { target, args } => {
                let params = &func.block(*target).params;
                for (&p, &a) in params.iter().zip(args.iter()) {
                    outgoing.entry(a).or_default().push(p);
                }
            }
            crate::jit::ir::Terminator::Brif {
                then_block,
                then_args,
                else_block,
                else_args,
                ..
            } => {
                for (target, args) in [(then_block, then_args), (else_block, else_args)] {
                    let params = &func.block(*target).params;
                    for (&p, &a) in params.iter().zip(args.iter()) {
                        outgoing.entry(a).or_default().push(p);
                    }
                }
            }
            _ => {}
        }
    }
    find_may_aliases_with_edges(origin, &outgoing)
}

fn collect_array_base_origins_with_edges(
    start: ValueId,
    incoming: &FxHashMap<ValueId, Vec<ValueId>>,
) -> Vec<ValueId> {
    let mut visited = FxHashSet::default();
    let mut worklist = vec![start];
    let mut origins = Vec::new();
    while let Some(v) = worklist.pop() {
        if !visited.insert(v) {
            continue;
        }
        if let Some(incomings) = incoming.get(&v) {
            for &inc in incomings {
                worklist.push(inc);
            }
        } else {
            origins.push(v);
        }
    }
    origins
}

fn origin_array_is_homogeneous_for_load(
    func: &IrFunction,
    origin: ValueId,
    load_ty: IrType,
    aliases: &FxHashSet<ValueId>,
    callee_summaries: &std::collections::HashMap<
        crate::jit::ir::CalleeId,
        sra::CalleeEscapeSummary,
    >,
) -> bool {
    use crate::jit::ir::{OpCode, ShapeId};
    let is_local_array = func.node(origin).is_some_and(|n| n.op == OpCode::Alloc)
        && func.alloc_shape_id(origin) == Some(ShapeId::ARRAY);
    let entry_params = &func.block(func.entry()).params;
    let is_entry_array = entry_params.contains(&origin)
        && func.entry_param_shapes().get(&origin) == Some(&ShapeId::ARRAY);
    if !is_local_array && !is_entry_array {
        return false;
    }
    for b in func.blocks() {
        for &iv in &b.insts {
            let Some(node) = func.node(iv) else { continue };
            match node.op {
                OpCode::Store => {
                    let ops = node.operands();
                    if ops.len() >= 3 {
                        if aliases.contains(&ops[2]) {
                            return false;
                        }
                        if aliases.contains(&ops[0]) && func.value_type(ops[2]) != load_ty {
                            return false;
                        }
                        if is_entry_array
                            && !aliases.contains(&ops[0])
                            && func.value_type(ops[2]) != load_ty
                            && func.alloc_shape_id(ops[0]).is_none()
                        {
                            return false;
                        }
                    }
                }
                OpCode::SetField => {
                    if node.operands().get(1).is_some_and(|v| aliases.contains(v)) {
                        return false;
                    }
                }
                OpCode::StoreContextSlot => {
                    if node.operands().iter().any(|v| aliases.contains(v)) {
                        return false;
                    }
                }
                OpCode::CallIndirect => {
                    if is_entry_array || node.operands().iter().any(|v| aliases.contains(v)) {
                        return false;
                    }
                }
                OpCode::CallDirect
                    if !call_direct_preserves_array_homogeneity(
                        func,
                        iv,
                        node.operands(),
                        origin,
                        entry_params,
                        aliases,
                        callee_summaries,
                    ) =>
                {
                    return false;
                }
                _ => {}
            }
        }
    }
    true
}

fn call_direct_preserves_array_homogeneity(
    func: &IrFunction,
    iv: ValueId,
    operands: &[ValueId],
    origin: ValueId,
    entry_params: &[ValueId],
    aliases: &FxHashSet<ValueId>,
    callee_summaries: &std::collections::HashMap<
        crate::jit::ir::CalleeId,
        sra::CalleeEscapeSummary,
    >,
) -> bool {
    use crate::jit::ir::CalleeRef;
    for (arg_idx, arg) in operands.iter().enumerate() {
        if !aliases.contains(arg) {
            continue;
        }
        let safe_call = match func.callee_ref(iv) {
            Some(CalleeRef::Direct { callee_id, .. }) => {
                (Some(*callee_id) == func.self_callee_id()
                    && entry_params.get(arg_idx) == Some(&origin))
                    || callee_summaries.get(callee_id).is_some_and(|s| {
                        s.param_escapes.get(arg_idx)
                            == Some(&sra::CalleeParamEscape::ReadOnlyNoEscape)
                    })
            }
            _ => false,
        };
        if !safe_call {
            return false;
        }
    }
    true
}

/// Revokes `type_proven` on any `OpCode::Load` whose array base escapes into a container/call
/// or may receive a heterogeneous (`IrType::Val`/mismatched-type) `Store`.
pub fn sanitize_array_type_provenance(
    func: &mut IrFunction,
    callee_summaries: &std::collections::HashMap<
        crate::jit::ir::CalleeId,
        sra::CalleeEscapeSummary,
    >,
) {
    let mut param_edges: Option<ParamEdgeIndex> = None;
    let mut aliases_memo: FxHashMap<ValueId, FxHashSet<ValueId>> = FxHashMap::default();
    let mut homog_memo: FxHashMap<HomogeneityKey, bool> = FxHashMap::default();
    let mut to_clear = Vec::new();
    for b in func.blocks() {
        for &iv in &b.insts {
            if !func.is_type_proven(iv) {
                continue;
            }
            let Some(node) = func.node(iv) else { continue };
            if node.op != crate::jit::ir::OpCode::Load {
                continue;
            }
            let Some(&base) = node.operands().first() else { continue };
            let edges = param_edges.get_or_insert_with(|| build_param_edge_index(func));
            let origins = collect_array_base_origins_with_edges(base, &edges.incoming);
            let all_homog = !origins.is_empty()
                && origins.iter().all(|&o| {
                    let key = HomogeneityKey { origin: o, load_ty: node.ty };
                    if let Some(&cached) = homog_memo.get(&key) {
                        return cached;
                    }
                    let aliases = aliases_memo
                        .entry(o)
                        .or_insert_with(|| find_may_aliases_with_edges(o, &edges.outgoing));
                    let ok = origin_array_is_homogeneous_for_load(
                        func,
                        o,
                        node.ty,
                        aliases,
                        callee_summaries,
                    );
                    homog_memo.insert(key, ok);
                    ok
                });
            if !all_homog {
                to_clear.push(iv);
            }
        }
    }
    for iv in to_clear {
        func.clear_type_proven(iv);
    }
}

/// Optimizes `func` taking into account inter-procedural escape summaries of known callees.
pub fn optimize_function_with_callees(
    func: &mut IrFunction,
    callee_summaries: &std::collections::HashMap<
        crate::jit::ir::CalleeId,
        sra::CalleeEscapeSummary,
    >,
) {
    check_pass(func, "initial");
    cfg::run_cfg_opt(func);
    check_pass(func, "cfg_1");
    cse::run_cse_with_callees(func, callee_summaries);
    check_pass(func, "cse_1");
    cfg::run_cfg_opt(func);
    check_pass(func, "cfg_post_cse_1");
    if has_cfg_backedge(func) {
        run_early_loop_unroll_and_split(func, callee_summaries);
    }
    if sra::run_sra_interprocedural(func, callee_summaries) {
        check_pass(func, "sra_1");
        cse::run_cse_with_callees(func, callee_summaries);
        check_pass(func, "cse_post_sra_1");
        cfg::run_cfg_opt(func);
        check_pass(func, "cfg_post_sra_1");
    }
    if has_cfg_backedge(func) {
        licm::run_licm_with_callees(func, callee_summaries);
        check_pass(func, "licm_1");
        cse::run_cse_with_callees(func, callee_summaries);
        check_pass(func, "cse_2");
        if sra::run_sra_interprocedural(func, callee_summaries) {
            check_pass(func, "sra_post_licm");
            licm::run_licm_with_callees(func, callee_summaries);
            check_pass(func, "licm_post_sra");
            cse::run_cse_with_callees(func, callee_summaries);
            check_pass(func, "cse_post_sra");
            sra::run_sra_interprocedural(func, callee_summaries);
            check_pass(func, "sra_post_licm_2");
        }
        if loops::run_sliding_window_load_promotion(func) {
            check_pass(func, "sliding_window_promote");
            cse::run_cse_with_callees(func, callee_summaries);
            check_pass(func, "cse_post_sliding_window");
        }
    }
    if dce::run_dce(func) {
        check_pass(func, "dce_1");
        cse::run_cse_with_callees(func, callee_summaries);
        check_pass(func, "cse_3");
        dce::run_dce(func);
        check_pass(func, "dce_2");
    }

    if has_cfg_backedge(func) {
        cfg::run_cfg_opt(func);
        check_pass(func, "pre_rotation_cfg");
        loops::run_loop_rotation(func);
        check_pass(func, "loop_rotation");
        cfg::run_cfg_opt(func);
        check_pass(func, "post_rotation_cfg");
        cse::run_cse_with_callees(func, callee_summaries);
        check_pass(func, "post_rotation_cse");
        if fsm_thread::thread_fsm_dispatch_headers(func) {
            check_pass(func, "fsm_thread");
            cfg::run_cfg_opt(func);
            check_pass(func, "post_fsm_thread_cfg");
            cse::run_cse_with_callees(func, callee_summaries);
            check_pass(func, "post_fsm_thread_cse");
        }
        if sra::run_sra_interprocedural(func, callee_summaries) {
            check_pass(func, "post_rotation_sra");
            cse::run_cse_with_callees(func, callee_summaries);
            check_pass(func, "post_rotation_cse_2");
        }
    }
    dce::run_dce(func);
    check_pass(func, "post_rotation_dce");
    cfg::run_cfg_opt(func);
    check_pass(func, "final_cfg");
    sanitize_array_type_provenance(func, callee_summaries);
}

pub fn optimize_function(func: &mut IrFunction) {
    let empty = std::collections::HashMap::new();
    optimize_function_with_callees(func, &empty);
}

/// Optimizes a complete compilation unit with callers and callees, computing inter-procedural summaries.
pub fn optimize_program(
    func: &mut IrFunction,
    callees: &mut std::collections::HashMap<crate::jit::ir::CalleeId, IrFunction>,
) {
    tco::fuse_tail_calls(callees);
    let mut summaries = std::collections::HashMap::new();
    for (&callee_id, callee_func) in callees.iter_mut() {
        optimize_function(callee_func);
        let summary = sra::analyze_callee_escape(callee_func);
        summaries.insert(callee_id, summary);
    }
    optimize_function_with_callees(func, &summaries);
}
