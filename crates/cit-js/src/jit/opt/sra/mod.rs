//! Escape Analysis and Scalar Replacement of Aggregates (SRA) and
//! Intra-Procedural Heap Allocation Sinking.
//!
//! Identifies non-escaping or cold-only-escaping heap allocations (`Alloc`,
//! `CreateContext`) and replaces field/slot reads and stores on the fast path
//! with direct virtual SSA scalar variables. When an allocation escapes ONLY along
//! Option-B entry bail or exception cold branches, the allocation is sunk to
//! those cold paths so the fast-path loop executes with zero heap memory allocation.

use crate::jit::ir::{
    BlockId, ConstValue, IrFunction, IrType, OpCode, Operands, ShapeId, Terminator, ValueId,
};
use std::collections::{HashMap, HashSet};

/// Maximum aggregate slot count eligible for Scalar Replacement of Aggregates (SRA).
const MAX_SRA_SLOT_COUNT: i32 = 64;

/// Upper bound on sentinel return values indicating cold error / exception exit paths.
const COLD_ERROR_RETURN_THRESHOLD: i32 = -1000;

/// Escape classification for callee parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CalleeParamEscape {
    /// The parameter does not escape the callee body and is read-only.
    ReadOnlyNoEscape,
    /// The parameter's slots may be mutated in-place, but its pointer never escapes
    /// the callee activation (safe to stack-allocate in a caller frame).
    MutatesNoEscape,
    /// The parameter may escape or mutate.
    Escaping,
}

/// Escape summary for a callee function across all its formal parameters.
#[derive(Debug, Clone)]
pub struct CalleeEscapeSummary {
    /// Escape status per formal entry parameter index.
    pub param_escapes: Vec<CalleeParamEscape>,
    /// Set of slot indices read per formal entry parameter index.
    pub slots_read: Vec<HashSet<u32>>,
    /// True if the callee performs zero memory writes and zero allocations.
    pub is_read_only: bool,
    /// Direct `CalleeId`s invoked inside this callee body (used for mutual-recursion reachability).
    pub direct_callees: HashSet<crate::jit::ir::CalleeId>,
    /// True if this callee contains any indirect call (`OpCode::CallIndirect`).
    pub has_indirect_call: bool,
}

/// Escape classification for allocation analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EscapeClassification {
    /// Non-escaping allocation eligible for SRA.
    NonEscaping,
    /// Escaping allocation not eligible for SRA.
    Escaping,
}

/// Runs Scalar Replacement of Aggregates (SRA) and Heap Allocation Sinking on `func`.
pub fn run_sra(func: &mut IrFunction) {
    let empty_summaries = HashMap::new();
    run_sra_interprocedural(func, &empty_summaries);
}

/// Runs SRA taking into account inter-procedural escape summaries of known callees.
pub fn run_sra_interprocedural(
    func: &mut IrFunction,
    callee_summaries: &HashMap<crate::jit::ir::CalleeId, CalleeEscapeSummary>,
) -> bool {
    let mut any_changed = false;
    while crate::jit::opt::sra_phi::try_scalarize_phi_allocs(func) || try_sra_pass(func) {
        any_changed = true;
    }
    if crate::jit::opt::sra_phi::propagate_heap_shape_and_non_null_provenance_with_callees(
        func,
        callee_summaries,
    ) {
        any_changed = true;
    }
    if crate::jit::opt::sra_phi::mark_non_escaping_stack_allocs(func, callee_summaries) {
        any_changed = true;
    }
    any_changed
}

/// Computes an inter-procedural escape summary for a callee function.
pub fn analyze_callee_escape(callee: &IrFunction) -> CalleeEscapeSummary {
    analyze_callee_escape_with_callees(callee, &HashMap::new())
}

/// Computes an inter-procedural escape summary for `callee` taking already-computed callee summaries into account.
pub fn analyze_callee_escape_with_callees(
    callee: &IrFunction,
    known_summaries: &HashMap<crate::jit::ir::CalleeId, CalleeEscapeSummary>,
) -> CalleeEscapeSummary {
    let entry_params = callee.block(callee.entry()).params.clone();
    let is_read_only = callee.blocks().iter().all(|block| {
        block.insts.iter().all(|&inst_id| {
            callee.node(inst_id).is_some_and(|node| match crate::jit::ir::effect_of(node.op) {
                crate::jit::ir::Effect::Pure | crate::jit::ir::Effect::ReadsMem => true,
                crate::jit::ir::Effect::MayGC => {
                    node.op == OpCode::CallDirect
                        && matches!(
                            callee.callee_ref(inst_id),
                            Some(crate::jit::ir::CalleeRef::Direct { callee_id, .. })
                                if Some(*callee_id) == callee.self_callee_id()
                                    || known_summaries
                                        .get(callee_id)
                                        .is_some_and(|s| s.is_read_only && !s.has_indirect_call)
                        )
                }
                crate::jit::ir::Effect::WritesMem => false,
            })
        })
    });
    let param_escapes = entry_params
        .iter()
        .enumerate()
        .map(|(p_idx, &param_id)| {
            let aliases = find_alloc_aliases(callee, param_id);
            let escapes_via_return = callee.blocks().iter().any(|b| match &b.term {
                Terminator::Return { value: Some(v) } => {
                    aliases.contains(v)
                        || matches!(callee.value_type(*v), IrType::Val | IrType::Ptr(_))
                }
                _ => false,
            });
            if escapes_via_return || !callee_param_stays_unexposed(callee, p_idx, &aliases) {
                CalleeParamEscape::Escaping
            } else if is_read_only {
                CalleeParamEscape::ReadOnlyNoEscape
            } else {
                CalleeParamEscape::MutatesNoEscape
            }
        })
        .collect();
    let mut direct_callees = HashSet::new();
    let mut has_indirect_call = false;
    for block in callee.blocks() {
        for &inst_id in &block.insts {
            if let Some(node) = callee.node(inst_id) {
                if node.op == OpCode::CallIndirect {
                    has_indirect_call = true;
                } else if let Some(crate::jit::ir::CalleeRef::Direct { callee_id, .. }) =
                    callee.callee_ref(inst_id)
                {
                    direct_callees.insert(*callee_id);
                }
            }
        }
    }
    CalleeEscapeSummary {
        param_escapes,
        slots_read: vec![HashSet::new(); entry_params.len()],
        is_read_only,
        direct_callees,
        has_indirect_call,
    }
}

pub(super) fn block_terminator_keeps_aliases_closed(
    func: &IrFunction,
    term: &Terminator,
    aliases: &HashSet<ValueId>,
) -> bool {
    let args_contained = |target: BlockId, args: &[ValueId]| -> bool {
        let params = &func.block(target).params;
        args.iter().enumerate().all(|(i, a)| {
            !aliases.contains(a) || params.get(i).is_some_and(|p| aliases.contains(p))
        })
    };
    match term {
        Terminator::Return { value: Some(v) } => !aliases.contains(v),
        Terminator::Return { value: None } | Terminator::EntryBail { .. } => true,
        Terminator::Jump { target, args } => args_contained(*target, args),
        Terminator::Brif { cond, then_block, then_args, else_block, else_args } => {
            !aliases.contains(cond)
                && args_contained(*then_block, then_args)
                && args_contained(*else_block, else_args)
        }
    }
}

fn callee_param_stays_unexposed(
    callee: &IrFunction,
    p_idx: usize,
    aliases: &HashSet<ValueId>,
) -> bool {
    callee.blocks().iter().all(|b| {
        if !block_terminator_keeps_aliases_closed(callee, &b.term, aliases) {
            return false;
        }
        b.insts.iter().all(|&iv| {
            if aliases.contains(&iv) {
                return true;
            }
            let Some(n) = callee.node(iv) else { return true };
            let ops = n.operands();
            if !ops.iter().any(|op| aliases.contains(op)) {
                return true;
            }
            match n.op {
                OpCode::SetField => {
                    ops.len() == 2 && aliases.contains(&ops[0]) && !aliases.contains(&ops[1])
                }
                OpCode::Load | OpCode::LoadRaw => {
                    ops.len() == 2
                        && aliases.contains(&ops[0])
                        && !aliases.contains(&ops[1])
                        && !matches!(callee.value_type(iv), IrType::Val | IrType::Ptr(_))
                }
                OpCode::Store | OpCode::StoreRaw => {
                    ops.len() >= 3
                        && aliases.contains(&ops[0])
                        && !aliases.contains(&ops[1])
                        && !aliases.contains(&ops[2])
                }
                OpCode::GetField => {
                    ops.len() == 1
                        && aliases.contains(&ops[0])
                        && !matches!(callee.value_type(iv), IrType::Val | IrType::Ptr(_))
                }
                OpCode::ArrayLen
                | OpCode::IsNull
                | OpCode::IsUndefined
                | OpCode::IsNullOrUndefined => ops.len() == 1 && aliases.contains(&ops[0]),
                OpCode::CallDirect => {
                    matches!(
                        callee.callee_ref(iv),
                        Some(crate::jit::ir::CalleeRef::Direct { callee_id, .. })
                            if Some(*callee_id) == callee.self_callee_id()
                    ) && ops.iter().enumerate().all(|(i, op)| !aliases.contains(op) || i == p_idx)
                }
                _ => false,
            }
        })
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Plan {
    /// Pure SRA: allocation never escapes anywhere; eliminate completely.
    PureSra,
    /// Intra-procedural Heap Allocation Sinking: allocation escapes ONLY along
    /// Option-B entry bail or exception cold branches. Eliminate on fast path and
    /// materialize at cold branch entry sites.
    SinkToCold,
}

fn try_sra_pass(func: &mut IrFunction) -> bool {
    let cold_blocks = compute_cold_blocks(func);
    let mut candidates: Vec<(ValueId, u32, ShapeId)> = Vec::new();
    let num_blocks = func.blocks().len();

    for i in 0..num_blocks {
        let block_id = BlockId(i as u32);
        let block = func.block(block_id);
        for &inst_id in &block.insts {
            if let Some(node) = func.node(inst_id) {
                if node.op == OpCode::Alloc {
                    let (count_val, shape_id) = match &node.operands {
                        Operands::Alloc { count, shape_id } => (count[0], *shape_id),
                        Operands::Unary(addr) => (addr[0], ShapeId::ARRAY),
                        _ => {
                            let ops = node.operands();
                            if !ops.is_empty() {
                                (ops[0], ShapeId::ARRAY)
                            } else {
                                continue;
                            }
                        }
                    };
                    if let Some(ConstValue::I32(c)) = func.const_value(count_val) {
                        if (0..=MAX_SRA_SLOT_COUNT).contains(&c) {
                            candidates.push((inst_id, c as u32, shape_id));
                        }
                    }
                } else if node.op == OpCode::CreateContext {
                    let ops = node.operands();
                    if !ops.is_empty() {
                        if let Some(ConstValue::I32(c)) = func.const_value(ops[0]) {
                            if (0..=MAX_SRA_SLOT_COUNT).contains(&c) {
                                candidates.push((inst_id, c as u32, ShapeId::ARRAY));
                            }
                        }
                    }
                }
            }
        }
    }

    for (alloc_id, num_slots, shape_id) in candidates {
        if let Some(plan) = classify_allocation(func, alloc_id, num_slots, shape_id, &cold_blocks) {
            if eliminate_or_sink_allocation(func, alloc_id, num_slots, shape_id, plan, &cold_blocks)
            {
                func.mark_alloc_non_escaping(alloc_id);
                return true;
            }
        }
    }

    false
}

/// Identifies blocks that are Option-B entry bail or exception/error cold branches.
///
/// Seeded by blocks ending in `Terminator::EntryBail` or cold error returns, then
/// propagated backwards through CFG edges where every exit path leads to cold blocks.
fn compute_cold_blocks(func: &IrFunction) -> HashSet<BlockId> {
    let mut cold = HashSet::new();
    let num_blocks = func.blocks().len();

    for i in 0..num_blocks {
        let b_id = BlockId(i as u32);
        let block = func.block(b_id);
        match &block.term {
            Terminator::EntryBail { .. } => {
                cold.insert(b_id);
            }
            Terminator::Return { value: Some(val) } => {
                if let Some(ConstValue::I32(c)) = func.const_value(*val) {
                    if c < COLD_ERROR_RETURN_THRESHOLD {
                        cold.insert(b_id);
                    }
                }
            }
            _ => {}
        }
    }

    let mut changed = true;
    while changed {
        changed = false;
        for i in 0..num_blocks {
            let b_id = BlockId(i as u32);
            if cold.contains(&b_id) {
                continue;
            }
            let block = func.block(b_id);
            let succs = match &block.term {
                Terminator::Jump { target, .. } => vec![*target],
                Terminator::Brif { then_block, else_block, .. } => vec![*then_block, *else_block],
                Terminator::Return { .. } | Terminator::EntryBail { .. } => vec![],
            };
            if !succs.is_empty() && succs.iter().all(|s| cold.contains(s)) {
                cold.insert(b_id);
                changed = true;
            }
        }
    }

    cold
}

pub(super) fn find_alloc_aliases(func: &IrFunction, alloc_id: ValueId) -> HashSet<ValueId> {
    let mut reachable = HashSet::new();
    let mut worklist = vec![func.entry()];
    reachable.insert(func.entry());
    while let Some(curr) = worklist.pop() {
        let block = func.block(curr);
        let targets = match &block.term {
            Terminator::Jump { target, .. } => vec![*target],
            Terminator::Brif { then_block, else_block, .. } => vec![*then_block, *else_block],
            _ => vec![],
        };
        for t in targets {
            if reachable.insert(t) {
                worklist.push(t);
            }
        }
    }

    let mut incoming_edges: HashMap<BlockId, Vec<(BlockId, Vec<ValueId>)>> = HashMap::new();
    for &b_id in &reachable {
        let block = func.block(b_id);
        match &block.term {
            Terminator::Jump { target, args } => {
                if reachable.contains(target) {
                    incoming_edges.entry(*target).or_default().push((b_id, args.clone()));
                }
            }
            Terminator::Brif { then_block, then_args, else_block, else_args, .. } => {
                if reachable.contains(then_block) {
                    incoming_edges.entry(*then_block).or_default().push((b_id, then_args.clone()));
                }
                if reachable.contains(else_block) {
                    incoming_edges.entry(*else_block).or_default().push((b_id, else_args.clone()));
                }
            }
            _ => {}
        }
    }

    let mut aliases = HashSet::new();
    aliases.insert(alloc_id);
    let mut changed = true;
    while changed {
        changed = false;
        for &b_id in &reachable {
            let block = func.block(b_id);
            if block.params.is_empty() {
                continue;
            }
            let Some(edges) = incoming_edges.get(&b_id) else {
                continue;
            };
            if edges.is_empty() {
                continue;
            }
            for (idx, &param_id) in block.params.iter().enumerate() {
                if aliases.contains(&param_id) {
                    continue;
                }
                let all_incoming_are_aliases = edges
                    .iter()
                    .all(|(_src, args)| idx < args.len() && aliases.contains(&args[idx]));
                if all_incoming_are_aliases {
                    aliases.insert(param_id);
                    changed = true;
                }
            }
        }
    }
    aliases
}

/// Checks whether operand `other` is a safe local constant or candidate allocation
/// for reference comparison against `alloc_id`.
fn is_local_compare_operand(func: &IrFunction, aliases: &HashSet<ValueId>, other: ValueId) -> bool {
    if aliases.contains(&other) {
        return true;
    }
    if let Some(node) = func.node(other) {
        match node.op {
            OpCode::ConstNull | OpCode::ConstUndefined | OpCode::Alloc | OpCode::CreateContext => {
                return true;
            }
            OpCode::ConstI32 => {
                if let Some(ConstValue::I32(0)) = func.const_value(other) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

mod slot_analysis;
use slot_analysis::*;

/// Evaluates a local comparison statically when `alloc_id` is compared against
/// `null`/`undefined`/self/other allocation. Returns (bool_result, is_supported).
fn eval_local_compare(op: OpCode, aliases: &HashSet<ValueId>, ops: &[ValueId]) -> (bool, bool) {
    match op {
        OpCode::IsNull | OpCode::IsUndefined | OpCode::IsNullOrUndefined => (false, true),
        OpCode::CmpStrictVal | OpCode::CmpLooseVal | OpCode::CmpEqI32 | OpCode::CmpEqF64
            if ops.len() >= 2 =>
        {
            let (a, b) = (ops[0], ops[1]);
            if aliases.contains(&a) && aliases.contains(&b) {
                (true, true)
            } else {
                (false, true)
            }
        }
        OpCode::CmpNeI32 | OpCode::CmpNeF64 if ops.len() >= 2 => {
            let (a, b) = (ops[0], ops[1]);
            if aliases.contains(&a) && aliases.contains(&b) {
                (false, true)
            } else {
                (true, true)
            }
        }
        _ => (false, false),
    }
}

fn sink_alloc_to_cold_branches(
    func: &mut IrFunction,
    alloc_id: ValueId,
    num_slots: u32,
    shape_id: ShapeId,
    cold_blocks: &HashSet<BlockId>,
    slot_map: &mut HashMap<u32, ValueId>,
) {
    let num_blocks = func.blocks().len();
    let mut cold_targets: Vec<BlockId> = Vec::new();
    for i in 0..num_blocks {
        let b_id = BlockId(i as u32);
        if cold_blocks.contains(&b_id) {
            continue;
        }
        let block = func.block(b_id);
        match &block.term {
            Terminator::Jump { target, args } => {
                if args.contains(&alloc_id) && cold_blocks.contains(target) {
                    cold_targets.push(*target);
                }
            }
            Terminator::Brif { then_block, then_args, else_block, else_args, .. } => {
                if then_args.contains(&alloc_id) && cold_blocks.contains(then_block) {
                    cold_targets.push(*then_block);
                }
                if else_args.contains(&alloc_id) && cold_blocks.contains(else_block) {
                    cold_targets.push(*else_block);
                }
            }
            _ => {}
        }
    }

    for cold_b in cold_targets {
        let orig_len = func.block(cold_b).insts.len();
        let count_val = func.get_or_create_const_i32(num_slots as i32);
        let sunk_alloc = func.push_alloc(cold_b, count_val, shape_id);
        let ta_kind = crate::value::TypedArrayKind::from_shape_id(shape_id.as_u32());
        for s in 0..num_slots {
            let val = *slot_map.entry(s).or_insert_with(|| func.get_or_create_const_undefined());
            let idx_val = func.get_or_create_const_i32(s as i32);
            let len_val = func.get_or_create_const_i32(num_slots as i32);
            if let Some(kind) = ta_kind {
                func.build_checked_store_raw(cold_b, sunk_alloc, idx_val, val, len_val, kind);
            } else {
                let tok = func.mint_inbounds(sunk_alloc, idx_val, len_val);
                func.build_store(cold_b, sunk_alloc, idx_val, val, tok);
            }
        }
        let insts = &mut func.block_mut(cold_b).insts;
        let appended_len = insts.len().saturating_sub(orig_len);
        if appended_len > 0 {
            insts.rotate_right(appended_len);
        }
        func.replace_all_uses_in_block(cold_b, alloc_id, sunk_alloc);
    }
}

fn sorted_blocks_by_dom_depth(func: &IrFunction) -> Vec<BlockId> {
    let num_blocks = func.blocks().len();
    let idom = crate::jit::opt::loops::compute_idom(func);
    let mut block_order: Vec<BlockId> = (0..num_blocks).map(|i| BlockId(i as u32)).collect();
    block_order.sort_by_key(|&b| {
        let (mut d, mut cur) = (0usize, b);
        while let Some(&p) = idom.get(&cur) {
            if p == cur || d > num_blocks {
                break;
            }
            cur = p;
            d += 1;
        }
        d
    });
    block_order
}

/// Rewrites `func` to replace `alloc_id` according to `plan`.
fn eliminate_or_sink_allocation(
    func: &mut IrFunction,
    alloc_id: ValueId,
    num_slots: u32,
    shape_id: ShapeId,
    plan: Plan,
    cold_blocks: &HashSet<BlockId>,
) -> bool {
    let aliases = find_alloc_aliases(func, alloc_id);
    let num_blocks = func.blocks().len();
    if !(0..num_blocks).any(|i| func.block(BlockId(i as u32)).insts.contains(&alloc_id)) {
        return false;
    }
    let block_order = sorted_blocks_by_dom_depth(func);

    let mut slot_map: HashMap<u32, ValueId> = HashMap::new();
    let mut replacements: Vec<(ValueId, ValueId)> = Vec::new();
    let mut to_remove: Vec<(BlockId, ValueId)> = Vec::new();

    for b_id in block_order {
        if cold_blocks.contains(&b_id) {
            continue;
        }
        let b_insts = func.block(b_id).insts.clone();
        for inst_id in b_insts {
            if inst_id == alloc_id {
                to_remove.push((b_id, inst_id));
                continue;
            }
            let Some(node) = func.node(inst_id).cloned() else {
                continue;
            };
            if !node.operands().iter().any(|op| aliases.contains(op)) {
                continue;
            }
            if let Some(slot) = get_load_slot(func, inst_id, &node, &aliases, shape_id) {
                let load_ty = func.value_type(inst_id);
                let val = *slot_map.entry(slot).or_insert_with(|| match load_ty {
                    IrType::F64 => func.get_or_create_const_f64(0.0),
                    IrType::Val | IrType::Ptr(_) => func.get_or_create_const_undefined(),
                    IrType::I32 | IrType::Bool => func.get_or_create_const_i32(0),
                });
                if func.value_type(val) != load_ty {
                    return false;
                }
                replacements.push((inst_id, val));
                to_remove.push((b_id, inst_id));
                continue;
            }
            if let Some((slot, val)) = get_store_slot(func, inst_id, &node, &aliases, shape_id) {
                slot_map.insert(slot, val);
                to_remove.push((b_id, inst_id));
                continue;
            }
            if node.op == OpCode::ArrayLen {
                if shape_id != ShapeId(crate::value::ARRAY_SHAPE_ID)
                    && crate::value::TypedArrayKind::from_shape_id(shape_id.as_u32()).is_none()
                {
                    return false;
                }
                let len_val = func.get_or_create_const_i32(num_slots as i32);
                replacements.push((inst_id, len_val));
                to_remove.push((b_id, inst_id));
                continue;
            }
            let (res, ok) = eval_local_compare(node.op, &aliases, node.operands());
            if ok {
                let const_val = func.get_or_create_const_i32(if res { 1 } else { 0 });
                replacements.push((inst_id, const_val));
                to_remove.push((b_id, inst_id));
            }
        }
    }

    for (from, to) in replacements {
        func.replace_all_uses(from, to);
    }

    if plan == Plan::SinkToCold {
        sink_alloc_to_cold_branches(
            func,
            alloc_id,
            num_slots,
            shape_id,
            cold_blocks,
            &mut slot_map,
        );
    }

    if plan == Plan::PureSra {
        for &alias in &aliases {
            let alias_dummy = match func.value_type(alias) {
                IrType::Val | IrType::Ptr(_) => func.get_or_create_const_null(),
                IrType::F64 => func.get_or_create_const_f64(0.0),
                IrType::I32 | IrType::Bool => func.get_or_create_const_i32(0),
            };
            func.replace_all_uses(alias, alias_dummy);
        }
    }

    func.remove_preheader_bounds_guards_for_base(alloc_id);
    for &alias in &aliases {
        func.remove_preheader_bounds_guards_for_base(alias);
    }

    let mut by_block: rustc_hash::FxHashMap<BlockId, rustc_hash::FxHashSet<ValueId>> =
        rustc_hash::FxHashMap::default();
    for (b_id, inst_id) in to_remove {
        by_block.entry(b_id).or_default().insert(inst_id);
    }
    for (b_id, dead_set) in by_block {
        func.remove_insts_in_block(b_id, &dead_set);
    }

    true
}

#[cfg(test)]
mod tests;
