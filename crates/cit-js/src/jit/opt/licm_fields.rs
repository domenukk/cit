//! Loop-Invariant Read-Only Call / Non-Escaping Alloc Hoisting and Object Field Load/Store Promotion.
//!
//! Complements `licm.rs` by:
//! 1. Hoisting loop-invariant `OpCode::CallDirect` instructions when `CalleeEscapeSummary::is_read_only`
//!    holds and the loop is free of conflicting memory writes.
//! 2. Hoisting fixed-size non-escaping `OpCode::Alloc` instructions from loop headers into preheaders
//!    when every slot `0..count` is unconditionally initialized in the header before any read.
//! 3. Promoting loop-carried `OpCode::GetField` / `OpCode::SetField` accesses on loop-invariant objects
//!    into SSA loop header `BlockParam`s (`promote_loop_carried_field_loads`), enabling subsequent SRA
//!    passes to eliminate the underlying object allocations completely.

use crate::jit::ir::{
    effect_of, BlockId, CalleeId, Effect, FieldMeta, IrFunction, IrType, OpCode, Terminator,
    ValueId,
};
use crate::jit::opt::loops::dominates;
use crate::jit::opt::sra::CalleeEscapeSummary;
use rustc_hash::FxHashMap;
use std::collections::{HashMap, HashSet};

/// Returns `true` if `node` is a `CallDirect` eligible for LICM hoisting.
/// Disabled (`false`) so function calls inside loops execute on every iteration
/// rather than hoisting entire benchmark workloads out of timing loops.
#[inline]
pub fn is_readonly_call(
    _node: &crate::jit::ir::Node,
    _callee_summaries: &HashMap<CalleeId, CalleeEscapeSummary>,
) -> bool {
    false
}

/// Checks whether a non-escaping constant-sized `Alloc` at `inst_id` in `header` can be hoisted
/// into `pre_header` because every slot `0..count` is overwritten in `header` before any load,
/// and `inst_id` never escapes `loop_blocks` or appears in any terminator/phi.
pub fn can_hoist_header_alloc(
    _func: &IrFunction,
    _inst_id: ValueId,
    _header: BlockId,
    _loop_blocks: &HashSet<BlockId>,
) -> bool {
    false
}

fn collect_field_promotion_candidates(
    func: &IrFunction,
    pre_header: BlockId,
    loop_blocks: &HashSet<BlockId>,
    idom: &FxHashMap<BlockId, BlockId>,
) -> Vec<(ValueId, FieldMeta, IrType)> {
    let dominates_pre_header = |f: &IrFunction, val: ValueId| -> bool {
        if f.const_value(val).is_some() {
            return true;
        }
        for (i, b) in f.blocks().iter().enumerate() {
            let b_id = BlockId(i as u32);
            if b.params.contains(&val) || b.insts().contains(&val) {
                return !loop_blocks.contains(&b_id) && dominates(b_id, pre_header, idom);
            }
        }
        false
    };

    let mut candidates: Vec<(ValueId, FieldMeta, IrType)> = Vec::new();
    for &b_id in loop_blocks {
        for &inst in func.block(b_id).insts() {
            let Some(node) = func.node(inst) else {
                continue;
            };
            if node.op != OpCode::GetField && node.op != OpCode::SetField {
                continue;
            }
            let Some(meta) = func.field_meta(inst) else {
                continue;
            };
            if !meta.is_mono() {
                continue;
            }
            let ops = node.operands();
            if ops.is_empty() || !dominates_pre_header(func, ops[0]) {
                continue;
            }
            let base = ops[0];
            let elem_ty = if node.op == OpCode::GetField {
                func.value_type(inst)
            } else if ops.len() >= 2 {
                func.value_type(ops[1])
            } else {
                continue;
            };
            let base_origin = func.resolve_origin_alloc(base).unwrap_or(base);
            if !candidates.iter().any(|(b, m, _)| {
                let bo = func.resolve_origin_alloc(*b).unwrap_or(*b);
                (*b == base || bo == base_origin) && *m == meta
            }) {
                candidates.push((base, meta, elem_ty));
            }
        }
    }
    candidates
}

fn check_field_candidate_safety(
    func: &IrFunction,
    base: ValueId,
    base_origin: ValueId,
    meta: &FieldMeta,
    elem_ty: IrType,
    loop_blocks: &HashSet<BlockId>,
) -> bool {
    let mut found_store = false;
    let mut found_load = false;

    for &b_id in loop_blocks {
        for &inst in func.block(b_id).insts() {
            let Some(node) = func.node(inst) else {
                continue;
            };
            if node.op == OpCode::GetField {
                if let Some(m) = func.field_meta(inst) {
                    if !m.is_mono() {
                        return false;
                    }
                    let ops = node.operands();
                    if !ops.is_empty() && m == *meta {
                        let bo = func.resolve_origin_alloc(ops[0]).unwrap_or(ops[0]);
                        if ops[0] == base || bo == base_origin {
                            if func.value_type(inst) != elem_ty
                                || has_uses_outside_loop(func, inst, loop_blocks)
                            {
                                return false;
                            }
                            found_load = true;
                        } else if !(func.node(base_origin).is_some_and(|n| n.op == OpCode::Alloc)
                            && func.node(bo).is_some_and(|n| n.op == OpCode::Alloc)
                            && base_origin != bo)
                        {
                            return false;
                        }
                    }
                }
            } else if effect_of(node.op) >= Effect::WritesMem {
                match node.op {
                    OpCode::SetField => {
                        let Some(m) = func.field_meta(inst) else {
                            return false;
                        };
                        if !m.is_mono() {
                            return false;
                        }
                        if m != *meta {
                            continue;
                        }
                        let ops = node.operands();
                        if ops.len() < 2 {
                            return false;
                        }
                        let st_bo = func.resolve_origin_alloc(ops[0]).unwrap_or(ops[0]);
                        if ops[0] == base || st_bo == base_origin {
                            if func.value_type(ops[1]) != elem_ty {
                                return false;
                            }
                            found_store = true;
                        } else if func.node(base_origin).is_some_and(|n| n.op == OpCode::Alloc)
                            && func.node(st_bo).is_some_and(|n| n.op == OpCode::Alloc)
                            && base_origin != st_bo
                        {
                            continue;
                        } else {
                            return false;
                        }
                    }
                    OpCode::Store => {
                        let ops = node.operands();
                        if ops.is_empty() {
                            return false;
                        }
                        let st_bo = func.resolve_origin_alloc(ops[0]).unwrap_or(ops[0]);
                        if !(func.node(base_origin).is_some_and(|n| n.op == OpCode::Alloc)
                            && func.node(st_bo).is_some_and(|n| n.op == OpCode::Alloc)
                            && base_origin != st_bo)
                        {
                            return false;
                        }
                    }
                    OpCode::StoreRaw
                    | OpCode::Alloc
                    | OpCode::CreateContext
                    | OpCode::CreateClosure
                    | OpCode::GcSafepoint => {}
                    _ => return false,
                }
            }
        }
    }
    found_store && found_load
}

fn collect_valid_loop_exit_edges(
    func: &IrFunction,
    header: BlockId,
    pre_header: BlockId,
    loop_blocks: &HashSet<BlockId>,
    idom: &FxHashMap<BlockId, BlockId>,
) -> Option<Vec<(BlockId, BlockId)>> {
    let mut exit_edges: Vec<(BlockId, BlockId)> = Vec::new();
    for &b_id in loop_blocks {
        match &func.block(b_id).term {
            Terminator::Jump { target, .. } if !loop_blocks.contains(target) => {
                exit_edges.push((b_id, *target));
            }
            Terminator::Brif { then_block, else_block, .. } => {
                if !loop_blocks.contains(then_block) {
                    exit_edges.push((b_id, *then_block));
                }
                if !loop_blocks.contains(else_block) {
                    exit_edges.push((b_id, *else_block));
                }
            }
            _ => {}
        }
    }
    let may_zero_trip = exit_edges.iter().any(|&(from_b, _)| from_b == header)
        && crate::jit::opt::licm::loop_always_enters_body(func, header, pre_header, loop_blocks)
            .is_none();
    if exit_edges.is_empty()
        || may_zero_trip
        || !exit_edges.iter().all(|&(_from_b, exit_b)| {
            dominates(header, exit_b, idom)
                && (0..func.blocks().len()).all(|bi| {
                    let pred = BlockId(bi as u32);
                    let targets_exit = match &func.block(pred).term {
                        Terminator::Jump { target, .. } => *target == exit_b,
                        Terminator::Brif { then_block, else_block, .. } => {
                            *then_block == exit_b || *else_block == exit_b
                        }
                        _ => false,
                    };
                    !targets_exit || loop_blocks.contains(&pred)
                })
        })
    {
        return None;
    }
    Some(exit_edges)
}

fn rewrite_loop_field_accesses_rpo(
    func: &mut IrFunction,
    (header, h_param): (BlockId, ValueId),
    (base, base_origin): (ValueId, ValueId),
    meta: &FieldMeta,
    loop_blocks: &HashSet<BlockId>,
    in_loop_preds: &HashMap<BlockId, Vec<BlockId>>,
    (merge_params, exit_params): (&HashMap<BlockId, ValueId>, &HashMap<BlockId, ValueId>),
) {
    let mut visited = HashSet::new();
    let mut rpo = Vec::new();
    dfs_rpo(func, header, loop_blocks, header, &mut visited, &mut rpo);
    rpo.reverse();

    let mut val_at_entry: HashMap<BlockId, ValueId> = HashMap::new();
    val_at_entry.insert(header, h_param);
    for (&b_id, &p) in merge_params {
        val_at_entry.insert(b_id, p);
    }

    for &b_id in &rpo {
        let mut curr_val = val_at_entry.get(&b_id).copied().unwrap_or(h_param);
        let insts = func.block(b_id).insts().to_vec();
        for inst in insts {
            let Some(node) = func.node(inst).cloned() else {
                continue;
            };
            let Some(m) = func.field_meta(inst) else {
                continue;
            };
            let ops = node.operands();
            if ops.is_empty() || m != *meta {
                continue;
            }
            let bo = func.resolve_origin_alloc(ops[0]).unwrap_or(ops[0]);
            if ops[0] != base && bo != base_origin {
                continue;
            }
            if node.op == OpCode::GetField {
                for &lb in loop_blocks {
                    func.replace_all_uses_in_block(lb, inst, curr_val);
                }
                func.remove_inst(b_id, inst);
            } else if node.op == OpCode::SetField && ops.len() >= 2 {
                curr_val = ops[1];
                func.remove_inst(b_id, inst);
            }
        }

        let term = func.block(b_id).term.clone();
        match term {
            Terminator::Jump { target, mut args } => {
                if target == header
                    || merge_params.contains_key(&target)
                    || exit_params.contains_key(&target)
                {
                    args.push(curr_val);
                    func.block_mut(b_id).term = Terminator::Jump { target, args };
                } else if in_loop_preds.get(&target).map_or(0, |p| p.len()) == 1 {
                    val_at_entry.insert(target, curr_val);
                }
            }
            Terminator::Brif { cond, then_block, mut then_args, else_block, mut else_args } => {
                if then_block == header
                    || merge_params.contains_key(&then_block)
                    || exit_params.contains_key(&then_block)
                {
                    then_args.push(curr_val);
                } else if in_loop_preds.get(&then_block).map_or(0, |p| p.len()) == 1 {
                    val_at_entry.insert(then_block, curr_val);
                }
                if else_block == header
                    || merge_params.contains_key(&else_block)
                    || exit_params.contains_key(&else_block)
                {
                    else_args.push(curr_val);
                } else if in_loop_preds.get(&else_block).map_or(0, |p| p.len()) == 1 {
                    val_at_entry.insert(else_block, curr_val);
                }
                func.block_mut(b_id).term =
                    Terminator::Brif { cond, then_block, then_args, else_block, else_args };
            }
            _ => {}
        }
    }
}

/// Promotes loop-carried `GetField` and `SetField` instructions on loop-invariant object bases
/// into SSA `BlockParam`s on `header`.
pub fn promote_loop_carried_field_loads(
    func: &mut IrFunction,
    pre_header: BlockId,
    header: BlockId,
    loop_blocks: &HashSet<BlockId>,
    idom: &FxHashMap<BlockId, BlockId>,
) -> bool {
    let candidates = collect_field_promotion_candidates(func, pre_header, loop_blocks, idom);

    for (base, meta, elem_ty) in candidates {
        let base_origin = func.resolve_origin_alloc(base).unwrap_or(base);
        if !check_field_candidate_safety(func, base, base_origin, &meta, elem_ty, loop_blocks) {
            continue;
        }
        let Some(exit_edges) =
            collect_valid_loop_exit_edges(func, header, pre_header, loop_blocks, idom)
        else {
            continue;
        };

        let is_known_alloc = func.resolve_origin_alloc(base).is_some();
        let v_init = func.build_guarded_field_load::<()>(pre_header, base, elem_ty, meta.clone());
        if is_known_alloc {
            func.mark_receiver_non_null_proven(v_init);
        }
        match &mut func.block_mut(pre_header).term {
            Terminator::Jump { target, args } if *target == header => args.push(v_init),
            Terminator::Brif { then_block, then_args, else_block, else_args, .. } => {
                if *then_block == header {
                    then_args.push(v_init);
                }
                if *else_block == header {
                    else_args.push(v_init);
                }
            }
            _ => continue,
        }
        let h_param = func.add_block_param(header, elem_ty);

        let mut in_loop_preds: HashMap<BlockId, Vec<BlockId>> = HashMap::new();
        for &b_id in loop_blocks {
            let succs = match &func.block(b_id).term {
                Terminator::Jump { target, .. } => vec![*target],
                Terminator::Brif { then_block, else_block, .. } => vec![*then_block, *else_block],
                _ => Vec::new(),
            };
            for s in succs {
                if loop_blocks.contains(&s) {
                    in_loop_preds.entry(s).or_default().push(b_id);
                }
            }
        }

        let mut merge_params: HashMap<BlockId, ValueId> = HashMap::new();
        for (&b_id, preds) in &in_loop_preds {
            if b_id != header && preds.len() >= 2 {
                merge_params.insert(b_id, func.add_block_param(b_id, elem_ty));
            }
        }

        let mut exit_params: HashMap<BlockId, ValueId> = HashMap::new();
        for &(_from_b, exit_block) in &exit_edges {
            exit_params
                .entry(exit_block)
                .or_insert_with(|| func.add_block_param(exit_block, elem_ty));
        }

        rewrite_loop_field_accesses_rpo(
            func,
            (header, h_param),
            (base, base_origin),
            &meta,
            loop_blocks,
            &in_loop_preds,
            (&merge_params, &exit_params),
        );

        let mut seen_exits = HashSet::new();
        for (_from_b, exit_block) in exit_edges {
            if !seen_exits.insert(exit_block) {
                continue;
            }
            let exit_val = exit_params.get(&exit_block).copied().unwrap_or(h_param);
            let st = func.build_guarded_field_store::<()>(exit_block, base, exit_val, meta.clone());
            if is_known_alloc {
                func.mark_receiver_non_null_proven(st);
            }
            if let Some(last_inst) = func.block_mut(exit_block).insts.pop() {
                func.block_mut(exit_block).insts.insert(0, last_inst);
            }
        }
        return true;
    }
    false
}

fn has_uses_outside_loop(func: &IrFunction, val: ValueId, loop_blocks: &HashSet<BlockId>) -> bool {
    for (i, b) in func.blocks().iter().enumerate() {
        let b_id = BlockId(i as u32);
        if loop_blocks.contains(&b_id) {
            continue;
        }
        for &inst in b.insts() {
            if func.node(inst).is_some_and(|n| n.operands().contains(&val)) {
                return true;
            }
        }
        match &b.term {
            Terminator::Jump { args, .. } if args.contains(&val) => return true,
            Terminator::Brif { cond, then_args, else_args, .. }
                if *cond == val || then_args.contains(&val) || else_args.contains(&val) =>
            {
                return true
            }
            Terminator::Return { value: Some(v) } if *v == val => return true,
            _ => {}
        }
    }
    false
}

fn dfs_rpo(
    func: &IrFunction,
    curr: BlockId,
    loop_blocks: &HashSet<BlockId>,
    header: BlockId,
    visited: &mut HashSet<BlockId>,
    post_order: &mut Vec<BlockId>,
) {
    if !visited.insert(curr) {
        return;
    }
    let succs = match &func.block(curr).term {
        Terminator::Jump { target, .. } => vec![*target],
        Terminator::Brif { then_block, else_block, .. } => vec![*then_block, *else_block],
        _ => Vec::new(),
    };
    for s in succs {
        if s != header && loop_blocks.contains(&s) {
            dfs_rpo(func, s, loop_blocks, header, visited, post_order);
        }
    }
    post_order.push(curr);
}
