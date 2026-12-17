//! Dominance-preserving FSM loop-header jump threading (`boajit::jit::opt::fsm_thread`).
//!
//! Threads loop backedges and preheader entry edges that pass a statically-known
//! `ConstI32` state argument directly to the target state's leaf block across a
//! pure equality-dispatch chain (`if (state === c0) ... else if (state === c1) ...`),
//! splitting the header's SSA block parameters into each single-predecessor leaf
//! block so SSA dominance holds strictly across all CFG paths.

use crate::jit::ir::{BlockId, ConstValue, IrFunction, IrType, OpCode, Terminator, ValueId};
use crate::jit::opt::loops;
use rustc_hash::FxHashMap;
use std::collections::{HashMap, HashSet};

const MAX_FSM_DISPATCH_STATES: usize = 16;

struct FsmGraphInfo {
    reachable: HashSet<BlockId>,
    pred_edge_counts: HashMap<BlockId, usize>,
    idom: FxHashMap<BlockId, BlockId>,
    def_block: HashMap<ValueId, BlockId>,
    use_blocks: HashMap<ValueId, HashSet<BlockId>>,
}

struct FsmDispatchSpec {
    header: BlockId,
    state_idx: usize,
    state_map: HashMap<i32, BlockId>,
    default_leaf: BlockId,
    leaf_edges: Vec<(BlockId, bool, BlockId)>,
}

fn build_fsm_graph_info(func: &IrFunction) -> FsmGraphInfo {
    let entry = func.entry();
    let mut reachable = HashSet::new();
    let mut pred_edge_counts: HashMap<BlockId, usize> = HashMap::new();
    let mut stack = vec![entry];
    reachable.insert(entry);
    while let Some(curr) = stack.pop() {
        let push_edge = |dst: BlockId,
                         reachable: &mut HashSet<BlockId>,
                         counts: &mut HashMap<BlockId, usize>,
                         stack: &mut Vec<BlockId>| {
            *counts.entry(dst).or_insert(0) += 1;
            if reachable.insert(dst) {
                stack.push(dst);
            }
        };
        match &func.block(curr).term {
            Terminator::Jump { target, .. } => {
                push_edge(*target, &mut reachable, &mut pred_edge_counts, &mut stack);
            }
            Terminator::Brif { then_block, else_block, .. } => {
                push_edge(*then_block, &mut reachable, &mut pred_edge_counts, &mut stack);
                push_edge(*else_block, &mut reachable, &mut pred_edge_counts, &mut stack);
            }
            Terminator::Return { .. } | Terminator::EntryBail { .. } => {}
        }
    }

    let mut def_block = HashMap::new();
    let mut use_blocks: HashMap<ValueId, HashSet<BlockId>> = HashMap::new();
    for (bi, blk) in func.blocks().iter().enumerate() {
        let b_id = BlockId(bi as u32);
        for &p in &blk.params {
            def_block.insert(p, b_id);
        }
        for &iv in blk.insts() {
            def_block.insert(iv, b_id);
        }
        if !reachable.contains(&b_id) {
            continue;
        }
        for &iv in blk.insts() {
            if let Some(node) = func.node(iv) {
                for &op in node.operands() {
                    use_blocks.entry(op).or_default().insert(b_id);
                }
                if let Some(len_v) = node.operands.load_len().or(node.operands.store_len()) {
                    use_blocks.entry(len_v).or_default().insert(b_id);
                }
            }
        }
        match &blk.term {
            Terminator::Jump { args, .. } => {
                for &a in args {
                    use_blocks.entry(a).or_default().insert(b_id);
                }
            }
            Terminator::Brif { cond, then_args, else_args, .. } => {
                use_blocks.entry(*cond).or_default().insert(b_id);
                for &a in then_args.iter().chain(else_args.iter()) {
                    use_blocks.entry(a).or_default().insert(b_id);
                }
            }
            Terminator::Return { value: Some(v) } => {
                use_blocks.entry(*v).or_default().insert(b_id);
            }
            _ => {}
        }
    }
    let idom = loops::compute_idom(func);
    FsmGraphInfo { reachable, pred_edge_counts, idom, def_block, use_blocks }
}

fn match_state_eq_branch(
    func: &IrFunction,
    info: &FsmGraphInfo,
    blk_id: BlockId,
    h_id: BlockId,
    state_param: ValueId,
) -> Option<(i32, BlockId, bool, BlockId, bool)> {
    let blk = func.block(blk_id);
    if blk_id != h_id && (!blk.params.is_empty() || info.pred_edge_counts.get(&blk_id) != Some(&1))
    {
        return None;
    }
    for &iv in blk.insts() {
        let node = func.node(iv)?;
        if !matches!(node.op, OpCode::CmpEqI32 | OpCode::CmpNeI32 | OpCode::ConstI32) {
            return None;
        }
        if info.use_blocks.get(&iv).is_some_and(|ubs| ubs.iter().any(|&ub| ub != blk_id)) {
            return None;
        }
    }
    let Terminator::Brif { cond, then_block, then_args, else_block, else_args } = &blk.term else {
        return None;
    };
    if !then_args.is_empty()
        || !else_args.is_empty()
        || then_block == else_block
        || *then_block == h_id
        || *else_block == h_id
    {
        return None;
    }
    let cnode = func.node(*cond)?;
    let ops = cnode.operands();
    if ops.len() != 2 || !matches!(cnode.op, OpCode::CmpEqI32 | OpCode::CmpNeI32) {
        return None;
    }
    let const_v = if ops[0] == state_param {
        ops[1]
    } else if ops[1] == state_param {
        ops[0]
    } else {
        return None;
    };
    let Some(ConstValue::I32(k)) = func.const_value(const_v) else { return None };
    if cnode.op == OpCode::CmpEqI32 {
        Some((k, *then_block, true, *else_block, false))
    } else {
        Some((k, *else_block, false, *then_block, true))
    }
}

fn validate_leaf_dominance_and_uses(
    func: &IrFunction,
    info: &FsmGraphInfo,
    h_id: BlockId,
    h_params_set: &HashSet<ValueId>,
    region: &HashSet<BlockId>,
    leaves: &[BlockId],
) -> bool {
    for g in func.preheader_bounds_guards() {
        if h_params_set.contains(&g.base)
            || h_params_set.contains(&g.idx_max)
            || h_params_set.contains(&g.arr_len)
            || g.entry_cond.is_some_and(|c| h_params_set.contains(&c))
        {
            return false;
        }
    }
    for &hp in h_params_set {
        if info.use_blocks.get(&hp).is_some_and(|ubs| ubs.iter().any(|ub| !region.contains(ub))) {
            return false;
        }
    }
    for &l_id in leaves {
        let l_blk = func.block(l_id);
        let local_defs: HashSet<ValueId> = l_blk.insts().iter().copied().collect();
        for &iv in l_blk.insts() {
            if info.use_blocks.get(&iv).is_some_and(|ubs| ubs.iter().any(|&ub| ub != l_id)) {
                return false;
            }
            let Some(node) = func.node(iv) else { return false };
            let extra = node.operands.load_len().into_iter().chain(node.operands.store_len());
            for op in node.operands().iter().copied().chain(extra) {
                if local_defs.contains(&op) || h_params_set.contains(&op) {
                    continue;
                }
                let Some(&def_b) = info.def_block.get(&op) else { return false };
                if def_b == h_id || !loops::dominates(def_b, h_id, &info.idom) {
                    return false;
                }
            }
        }
        let check_term_val = |v: ValueId| -> bool {
            if local_defs.contains(&v) || h_params_set.contains(&v) {
                return true;
            }
            info.def_block
                .get(&v)
                .is_some_and(|&def_b| def_b != h_id && loops::dominates(def_b, h_id, &info.idom))
        };
        let term_ok = match &l_blk.term {
            Terminator::Jump { args, .. } => args.iter().copied().all(check_term_val),
            Terminator::Brif { cond, then_args, else_args, .. } => {
                check_term_val(*cond)
                    && then_args.iter().copied().all(check_term_val)
                    && else_args.iter().copied().all(check_term_val)
            }
            Terminator::Return { value } => value.is_none_or(check_term_val),
            Terminator::EntryBail { .. } => false,
        };
        if !term_ok {
            return false;
        }
    }
    true
}

fn discover_fsm_dispatch(
    func: &IrFunction,
    info: &FsmGraphInfo,
    h_id: BlockId,
    state_idx: usize,
) -> Option<FsmDispatchSpec> {
    let h_params = &func.block(h_id).params;
    let state_param = h_params[state_idx];
    if func.value_type(state_param) != IrType::I32 {
        return None;
    }
    let mut dispatch_blocks = Vec::new();
    let mut state_map = HashMap::new();
    let mut leaf_edges = Vec::new();
    let mut curr = h_id;
    let default_leaf;

    loop {
        if dispatch_blocks.len() >= MAX_FSM_DISPATCH_STATES || dispatch_blocks.contains(&curr) {
            return None;
        }
        let (k, eq_b, eq_then, ne_b, ne_then) =
            match_state_eq_branch(func, info, curr, h_id, state_param)?;
        if state_map.contains_key(&k)
            || dispatch_blocks.contains(&eq_b)
            || dispatch_blocks.contains(&ne_b)
        {
            return None;
        }
        dispatch_blocks.push(curr);
        state_map.insert(k, eq_b);
        leaf_edges.push((curr, eq_then, eq_b));

        if ne_b != func.entry()
            && match_state_eq_branch(func, info, ne_b, h_id, state_param).is_some()
        {
            curr = ne_b;
        } else {
            default_leaf = ne_b;
            leaf_edges.push((curr, ne_then, ne_b));
            break;
        }
    }

    if state_map.len() < 2 {
        return None;
    }
    let mut leaves = Vec::with_capacity(leaf_edges.len());
    let mut leaves_set = HashSet::with_capacity(leaf_edges.len());
    for &(_, _, l_id) in &leaf_edges {
        if l_id == func.entry()
            || dispatch_blocks.contains(&l_id)
            || !leaves_set.insert(l_id)
            || !func.block(l_id).params.is_empty()
            || info.pred_edge_counts.get(&l_id) != Some(&1)
        {
            return None;
        }
        leaves.push(l_id);
    }

    let has_const_backedge = leaves.iter().any(|&l_id| {
        let edge_const = |target: BlockId, args: &[ValueId]| -> bool {
            target == h_id
                && args.len() == h_params.len()
                && matches!(func.const_value(args[state_idx]), Some(ConstValue::I32(_)))
        };
        match &func.block(l_id).term {
            Terminator::Jump { target, args } => edge_const(*target, args),
            Terminator::Brif { then_block, then_args, else_block, else_args, .. } => {
                edge_const(*then_block, then_args) || edge_const(*else_block, else_args)
            }
            _ => false,
        }
    });
    if !has_const_backedge {
        return None;
    }

    let region: HashSet<BlockId> = dispatch_blocks.iter().copied().chain(leaves_set).collect();
    let h_params_set: HashSet<ValueId> = h_params.iter().copied().collect();
    if !validate_leaf_dominance_and_uses(func, info, h_id, &h_params_set, &region, &leaves) {
        return None;
    }

    Some(FsmDispatchSpec { header: h_id, state_idx, state_map, default_leaf, leaf_edges })
}

fn apply_fsm_dispatch_threading(
    func: &mut IrFunction,
    reachable: &HashSet<BlockId>,
    spec: &FsmDispatchSpec,
) {
    let h_params = func.block(spec.header).params.clone();
    let h_param_tys: Vec<IrType> = h_params.iter().map(|&p| func.value_type(p)).collect();

    for &(_, _, l_id) in &spec.leaf_edges {
        let mut l_params = Vec::with_capacity(h_param_tys.len());
        for &ty in &h_param_tys {
            l_params.push(func.add_block_param(l_id, ty));
        }
        for (&hp, &lp) in h_params.iter().zip(l_params.iter()) {
            func.replace_all_uses_in_block(l_id, hp, lp);
        }
    }

    for &(disp_b, is_then, _) in &spec.leaf_edges {
        if let Terminator::Brif { then_args, else_args, .. } = &mut func.block_mut(disp_b).term {
            if is_then {
                *then_args = h_params.clone();
            } else {
                *else_args = h_params.clone();
            }
        }
    }

    let num_blocks = func.blocks().len();
    for bi in 0..num_blocks {
        let b_id = BlockId(bi as u32);
        if !reachable.contains(&b_id) {
            continue;
        }
        let resolve_target = |func: &IrFunction, target: BlockId, args: &[ValueId]| -> BlockId {
            if target == spec.header && args.len() == h_params.len() {
                if let Some(ConstValue::I32(k)) = func.const_value(args[spec.state_idx]) {
                    return *spec.state_map.get(&k).unwrap_or(&spec.default_leaf);
                }
            }
            target
        };
        let new_term = match func.block(b_id).term.clone() {
            Terminator::Jump { target, args } => {
                let nt = resolve_target(func, target, &args);
                (nt != target).then_some(Terminator::Jump { target: nt, args })
            }
            Terminator::Brif { cond, then_block, then_args, else_block, else_args } => {
                let nt = resolve_target(func, then_block, &then_args);
                let ne = resolve_target(func, else_block, &else_args);
                (nt != then_block || ne != else_block).then_some(Terminator::Brif {
                    cond,
                    then_block: nt,
                    then_args,
                    else_block: ne,
                    else_args,
                })
            }
            _ => None,
        };
        if let Some(t) = new_term {
            func.block_mut(b_id).term = t;
        }
    }
}

/// Threads constant-state loop backedges and entry edges across pure FSM equality-dispatch headers.
pub fn thread_fsm_dispatch_headers(func: &mut IrFunction) -> bool {
    let mut any_changed = false;
    for _pass in 0..4 {
        let info = build_fsm_graph_info(func);
        let mut found: Option<FsmDispatchSpec> = None;
        for bi in 0..func.blocks().len() {
            let h_id = BlockId(bi as u32);
            if h_id == func.entry() || !info.reachable.contains(&h_id) {
                continue;
            }
            let arity = func.block(h_id).params.len();
            for s_idx in 0..arity {
                if let Some(spec) = discover_fsm_dispatch(func, &info, h_id, s_idx) {
                    found = Some(spec);
                    break;
                }
            }
            if found.is_some() {
                break;
            }
        }
        let Some(spec) = found else { break };
        apply_fsm_dispatch_threading(func, &info.reachable, &spec);
        any_changed = true;
    }
    any_changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::differential::run_both;
    use crate::jit::ir_lower::lower_script_i32;
    use crate::jit::opt::optimize_function;

    #[test]
    fn fsm_dispatch_loop_threads_state_transitions_and_preserves_ssa() {
        let src = "function runVM(steps) { \
            var state = 0; var acc = 0; \
            for (var i = 0; i < steps; i = i + 1) { \
                if (state === 0) { acc = acc + 3; state = 1; } \
                else if (state === 1) { acc = acc * 2; state = 2; } \
                else if (state === 2) { acc = acc - 1; state = 0; } \
            } \
            return acc; \
        } \
        var r = 0; for (var k = 0; k < 10; k = k + 1) { r = r + runVM(100); } r";

        let mut lowered = lower_script_i32(src).expect("lower");
        optimize_function(&mut lowered.func);
        lowered.func.verify_ssa_integrity().expect("valid SSA after FSM jump threading");

        let cmp_eq_count = lowered
            .func
            .blocks()
            .iter()
            .flat_map(|b| b.insts().iter())
            .filter(|&&iv| lowered.func.node(iv).is_some_and(|n| n.op == OpCode::CmpEqI32))
            .count();
        assert_eq!(
            cmp_eq_count, 0,
            "all FSM state === 0/1/2 equality dispatches must be jump-threaded away"
        );

        let outcome = run_both(src);
        assert!(
            outcome.interp.is_value() && outcome.equivalent && !outcome.deopted,
            "outcome={outcome:?}"
        );
    }
}
