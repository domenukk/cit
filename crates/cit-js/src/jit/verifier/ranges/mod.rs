//! Convergent path-sensitive `i32` interval analysis over SSA IR (`boajit::jit::verifier::ranges`).

use super::*;
use crate::jit::ir::{BlockId, ShapeId, Terminator, ValueId};
use rustc_hash::FxHashMap;

pub(super) type EdgeRefinedRanges = FxHashMap<ValueId, FxHashMap<BlockId, RangeInterval>>;
type StoresMap =
    (FxHashMap<ValueId, Vec<(BlockId, ValueId)>>, FxHashMap<(u32, u32), Vec<(BlockId, ValueId)>>);

pub(super) fn collect_stores_by_alloc_and_field(func: &IrFunction) -> StoresMap {
    let mut stores_by_alloc: FxHashMap<ValueId, Vec<(BlockId, ValueId)>> = FxHashMap::default();
    let mut stores_by_field: FxHashMap<(u32, u32), Vec<(BlockId, ValueId)>> = FxHashMap::default();
    let mut poisoned_fields: rustc_hash::FxHashSet<(u32, u32)> = rustc_hash::FxHashSet::default();
    let mut call_escaped_allocs: rustc_hash::FxHashSet<ValueId> = rustc_hash::FxHashSet::default();
    let mut has_calls = false;
    for (bi, blk) in func.blocks().iter().enumerate() {
        let st_blk = BlockId(bi as u32);
        for &st_iv in blk.insts() {
            let Some(st_node) = func.node(st_iv) else { continue };
            let ops = st_node.operands();
            if matches!(
                st_node.op,
                OpCode::CallDirect
                    | OpCode::CallIndirect
                    | OpCode::DeleteProp
                    | OpCode::CopyObjectProps
            ) {
                has_calls = true;
                for &op in ops {
                    let origin = func.resolve_origin_alloc(op).unwrap_or(op);
                    call_escaped_allocs.insert(origin);
                }
            } else if (st_node.op == OpCode::Store || st_node.op == OpCode::StoreRaw)
                && ops.len() >= 3
            {
                let st_base = ops[0];
                let alloc_v = func.resolve_origin_alloc(st_base).unwrap_or(st_base);
                stores_by_alloc.entry(alloc_v).or_default().push((st_blk, ops[2]));
                if let Some(shape_id) =
                    func.alloc_shape_id(alloc_v).filter(|&s| s != ShapeId::ARRAY)
                {
                    if let Some(ConstValue::I32(slot)) = func.const_value(ops[1]) {
                        if slot >= 0 {
                            stores_by_field
                                .entry((shape_id.as_u32(), slot as u32))
                                .or_default()
                                .push((st_blk, ops[2]));
                        }
                    }
                }
            } else if st_node.op == OpCode::SetField && ops.len() == 2 {
                if let Some(meta) = func.field_meta(st_iv) {
                    match meta {
                        crate::jit::ir::FieldMeta::Poly(pic) => {
                            for stub in &pic.stubs {
                                poisoned_fields
                                    .insert((stub.shape_id.as_u32(), stub.slot_offset as u32));
                            }
                        }
                        crate::jit::ir::FieldMeta::Mono { shape_id, slot_index } => {
                            stores_by_field
                                .entry((shape_id.as_u32(), slot_index.as_u32()))
                                .or_default()
                                .push((st_blk, ops[1]));
                        }
                    }
                }
            }
        }
    }
    for escaped in call_escaped_allocs {
        stores_by_alloc.remove(&escaped);
    }
    for key in poisoned_fields {
        stores_by_field.remove(&key);
    }
    let empty = std::collections::HashMap::new();
    stores_by_alloc.retain(|&alloc_v, _| {
        crate::jit::opt::sra_provenance::is_alloc_slots_closed_world(func, alloc_v, &empty)
    });
    if has_calls || func.has_heap_entry_params() {
        stores_by_field.clear();
    }
    (stores_by_alloc, stores_by_field)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum ParamEdgeKind {
    Jump,
    BrifThen,
    BrifElse,
}

pub(super) type IncomingParamEdges =
    FxHashMap<(BlockId, usize), Vec<(BlockId, ParamEdgeKind, BlockId, ValueId)>>;

pub(super) fn block_always_bails_statically(
    func: &IrFunction,
    blk: &crate::jit::ir::Block,
) -> bool {
    blk.insts().iter().any(|&iv| {
        let Some(node) = func.node(iv) else { return false };
        if func.is_overflow_proven(iv)
            || !matches!(node.op, OpCode::AddI32Ovf | OpCode::SubI32Ovf | OpCode::MulI32Ovf)
            || node.operands().len() != 2
        {
            return false;
        }
        let (Some(ConstValue::I32(a)), Some(ConstValue::I32(b))) =
            (func.const_value(node.operands()[0]), func.const_value(node.operands()[1]))
        else {
            return false;
        };
        match node.op {
            OpCode::AddI32Ovf => a.checked_add(b).is_none(),
            OpCode::SubI32Ovf => a.checked_sub(b).is_none(),
            OpCode::MulI32Ovf => a.checked_mul(b).is_none(),
            _ => false,
        }
    })
}

pub(super) fn collect_incoming_param_args(func: &IrFunction) -> IncomingParamEdges {
    let mut incoming_param_args: IncomingParamEdges = FxHashMap::default();
    for (bi, pred) in func.blocks().iter().enumerate() {
        if block_always_bails_statically(func, pred) {
            continue;
        }
        let pred_id = BlockId(bi as u32);
        let mut add_edge = |target: BlockId, kind: ParamEdgeKind, args: &[ValueId]| {
            for (p_idx, &arg) in args.iter().enumerate() {
                incoming_param_args
                    .entry((target, p_idx))
                    .or_default()
                    .push((pred_id, kind, target, arg));
            }
        };
        match &pred.term {
            Terminator::Jump { target, args } => add_edge(*target, ParamEdgeKind::Jump, args),
            Terminator::Brif { then_block, then_args, else_block, else_args, .. } => {
                add_edge(*then_block, ParamEdgeKind::BrifThen, then_args);
                add_edge(*else_block, ParamEdgeKind::BrifElse, else_args);
            }
            Terminator::Return { .. } | Terminator::EntryBail { .. } => {}
        }
    }
    incoming_param_args
}

pub(super) fn get_op_range(
    func: &IrFunction,
    blk_id: BlockId,
    v: ValueId,
    ranges: &FxHashMap<ValueId, RangeInterval>,
    idom: &FxHashMap<BlockId, BlockId>,
    edge_refined_ranges: &EdgeRefinedRanges,
) -> Option<RangeInterval> {
    if let Some(ConstValue::I32(val)) = func.const_value(v) {
        Some(RangeInterval::constant(i64::from(val)))
    } else {
        let base_r = ranges.get(&v).copied()?;
        Some(refine_range_along_idom(blk_id, v, base_r, idom, edge_refined_ranges))
    }
}

fn can_reach_header_within_dominated(
    func: &IrFunction,
    start: BlockId,
    header: BlockId,
    idom: &FxHashMap<BlockId, BlockId>,
) -> bool {
    if start == header {
        return true;
    }
    if !crate::jit::opt::loops::dominates(header, start, idom) {
        return false;
    }
    let mut visited = vec![false; func.blocks().len()];
    let mut stack = vec![start];
    visited[start.0 as usize] = true;
    while let Some(curr) = stack.pop() {
        let push_succ = |succ: BlockId, visited: &mut [bool], stack: &mut Vec<BlockId>| -> bool {
            if succ == header {
                return true;
            }
            let idx = succ.0 as usize;
            if idx < visited.len()
                && !visited[idx]
                && crate::jit::opt::loops::dominates(header, succ, idom)
            {
                visited[idx] = true;
                stack.push(succ);
            }
            false
        };
        match &func.block(curr).term {
            Terminator::Jump { target, .. } => {
                if push_succ(*target, &mut visited, &mut stack) {
                    return true;
                }
            }
            Terminator::Brif { then_block, else_block, .. } => {
                if push_succ(*then_block, &mut visited, &mut stack)
                    || push_succ(*else_block, &mut visited, &mut stack)
                {
                    return true;
                }
            }
            Terminator::Return { .. } | Terminator::EntryBail { .. } => {}
        }
    }
    false
}

fn backedge_guarded_upper_limit(
    func: &IrFunction,
    blk_id: BlockId,
    pred_b: BlockId,
    sib_id: ValueId,
    back_arg: ValueId,
    idom: &FxHashMap<BlockId, BlockId>,
) -> Option<i64> {
    let trip_count_for_cmp = |op: OpCode, lim: i32| -> Option<i64> {
        match op {
            OpCode::CmpLtI32 if (1..=100_000).contains(&lim) => Some(i64::from(lim)),
            OpCode::CmpLeI32 if (0..=100_000).contains(&lim) => Some(i64::from(lim) + 1),
            _ => None,
        }
    };
    if let Terminator::Brif { cond, then_block, else_block, .. } = &func.block(pred_b).term {
        if *then_block == blk_id
            && !can_reach_header_within_dominated(func, *else_block, blk_id, idom)
        {
            if let Some(cn) = func.node(*cond) {
                let ops = cn.operands();
                if ops.len() == 2 && ops[0] == back_arg {
                    if let Some(ConstValue::I32(lim)) = func.const_value(ops[1]) {
                        let backedges = match cn.op {
                            OpCode::CmpLtI32 if (1..=100_000).contains(&lim) => {
                                Some(i64::from(lim - 1))
                            }
                            OpCode::CmpLeI32 if (0..=100_000).contains(&lim) => {
                                Some(i64::from(lim))
                            }
                            _ => None,
                        };
                        if let Some(b_cnt) = backedges {
                            return Some(b_cnt);
                        }
                    }
                }
            }
        }
    }
    if let Terminator::Brif { cond, then_block, else_block, .. } = &func.block(blk_id).term {
        if crate::jit::opt::loops::dominates(*then_block, pred_b, idom)
            && !can_reach_header_within_dominated(func, *else_block, blk_id, idom)
        {
            if let Some(cn) = func.node(*cond) {
                let ops = cn.operands();
                if ops.len() == 2 && ops[0] == sib_id {
                    if let Some(ConstValue::I32(lim)) = func.const_value(ops[1]) {
                        if let Some(trips) = trip_count_for_cmp(cn.op, lim) {
                            return Some(trips);
                        }
                    }
                }
            }
        }
    }
    None
}

fn infer_unit_counter_max_iter(
    func: &IrFunction,
    blk_id: BlockId,
    block_params: &[ValueId],
    incoming_param_args: &IncomingParamEdges,
    idom: &FxHashMap<BlockId, BlockId>,
) -> Option<i64> {
    for (s_idx, &sib_id) in block_params.iter().enumerate() {
        let Some(incoming) = incoming_param_args.get(&(blk_id, s_idx)) else { continue };
        if incoming.len() < 2 {
            continue;
        }
        let mut has_zero_init = false;
        let mut all_valid = true;
        let mut max_backedge_lim: Option<i64> = None;
        for &(pred_b, _, _, arg) in incoming {
            let is_backedge = crate::jit::opt::loops::dominates(blk_id, pred_b, idom);
            if !is_backedge {
                if func.const_value(arg) == Some(ConstValue::I32(0)) {
                    has_zero_init = true;
                } else {
                    all_valid = false;
                    break;
                }
                continue;
            }
            let is_plus_one = func.node(arg).is_some_and(|n| {
                let ops = n.operands();
                matches!(n.op, OpCode::AddI32Ovf | OpCode::AddI32)
                    && ops.len() == 2
                    && ((ops[0] == sib_id && func.const_value(ops[1]) == Some(ConstValue::I32(1)))
                        || (ops[1] == sib_id
                            && func.const_value(ops[0]) == Some(ConstValue::I32(1))))
            });
            let Some(lim) = is_plus_one
                .then(|| backedge_guarded_upper_limit(func, blk_id, pred_b, sib_id, arg, idom))
                .flatten()
            else {
                all_valid = false;
                break;
            };
            max_backedge_lim = Some(max_backedge_lim.map_or(lim, |prev| prev.max(lim)));
        }
        if has_zero_init && all_valid {
            if let Some(lim) = max_backedge_lim {
                return Some(lim);
            }
        }
    }
    None
}

fn try_bound_accum_by_unit_counter(
    func: &IrFunction,
    (blk_id, p_idx, param_id): (BlockId, usize, ValueId),
    max_iter: i64,
    incoming_param_args: &IncomingParamEdges,
    ranges: &FxHashMap<ValueId, RangeInterval>,
    idom: &FxHashMap<BlockId, BlockId>,
) -> Option<i64> {
    let block_params = &func.blocks()[blk_id.0 as usize].params;
    let incoming = incoming_param_args.get(&(blk_id, p_idx))?;
    if incoming.len() < 2 {
        return None;
    }
    let mut init_c: Option<i64> = None;
    let mut step_max: Option<i64> = None;
    for &(pred_b, _, _, arg) in incoming {
        if arg == param_id {
            continue;
        }
        let is_backedge = crate::jit::opt::loops::dominates(blk_id, pred_b, idom);
        if !is_backedge {
            if let Some(ConstValue::I32(c)) = func.const_value(arg) {
                if (0..=1_000_000).contains(&c) && init_c.is_none() {
                    init_c = Some(i64::from(c));
                    continue;
                }
            }
            return None;
        }
        if let Some(n) = func.node(arg) {
            let ops = n.operands();
            if matches!(n.op, OpCode::AddI32Ovf | OpCode::AddI32) && ops.len() == 2 {
                let other = if ops[0] == param_id {
                    Some(ops[1])
                } else if ops[1] == param_id {
                    Some(ops[0])
                } else {
                    None
                };
                if let Some(step_v) = other.filter(|v| !block_params.contains(v)) {
                    let sr = if let Some(ConstValue::I32(sc)) = func.const_value(step_v) {
                        Some(RangeInterval::constant(i64::from(sc)))
                    } else {
                        ranges.get(&step_v).copied()
                    };
                    if let Some(r) = sr.filter(|r| r.min >= 0 && (0..=65_536).contains(&r.max)) {
                        step_max = Some(step_max.map_or(r.max, |prev| prev.max(r.max)));
                        continue;
                    }
                }
            }
        }
        return None;
    }
    let bound = init_c? + max_iter * step_max?;
    (bound <= i64::from(i32::MAX) / 2).then_some(bound)
}

/// Pass threshold after which widening falls back to unconstrained `i32::MIN`/`i32::MAX`
/// to guarantee fixed-point convergence across arbitrarily nested loops.
const WIDEN_FALLBACK_PASS: usize = 14;

fn brif_edge_bound_for_arg(
    func: &IrFunction,
    pred_b: BlockId,
    kind: ParamEdgeKind,
    arg: ValueId,
    ranges: &FxHashMap<ValueId, RangeInterval>,
    idom: &FxHashMap<BlockId, BlockId>,
    edge_refined_ranges: &EdgeRefinedRanges,
) -> Option<(Option<i64>, Option<i64>)> {
    if kind == ParamEdgeKind::Jump {
        return None;
    }
    let Terminator::Brif { cond, .. } = &func.block(pred_b).term else { return None };
    let cond_node = func.node(*cond)?;
    let ops = cond_node.operands();
    if ops.len() != 2 || (arg != ops[0] && arg != ops[1]) {
        return None;
    }
    let other = if arg == ops[0] { ops[1] } else { ops[0] };
    let other_r = get_op_range(func, pred_b, other, ranges, idom, edge_refined_ranges)?;
    let is_lhs = arg == ops[0];
    let is_then = kind == ParamEdgeKind::BrifThen;
    let bounds = match (cond_node.op, is_lhs, is_then) {
        (OpCode::CmpLtI32, true, true)
        | (OpCode::CmpGeI32, true, false)
        | (OpCode::CmpGtI32, false, true)
        | (OpCode::CmpLeI32, false, false) => (None, Some(other_r.max.saturating_sub(1))),
        (OpCode::CmpLeI32, true, true)
        | (OpCode::CmpGtI32, true, false)
        | (OpCode::CmpGeI32, false, true)
        | (OpCode::CmpLtI32, false, false) => (None, Some(other_r.max)),
        (OpCode::CmpGtI32, true, true)
        | (OpCode::CmpLeI32, true, false)
        | (OpCode::CmpLtI32, false, true)
        | (OpCode::CmpGeI32, false, false) => (Some(other_r.min.saturating_add(1)), None),
        (OpCode::CmpGeI32, true, true)
        | (OpCode::CmpLtI32, true, false)
        | (OpCode::CmpLeI32, false, true)
        | (OpCode::CmpGtI32, false, false) => (Some(other_r.min), None),
        (OpCode::CmpEqI32, _, true) | (OpCode::CmpNeI32, _, false) => {
            (Some(other_r.min), Some(other_r.max))
        }
        _ => return None,
    };
    Some(bounds)
}

fn refine_arg_on_brif_edge(
    func: &IrFunction,
    (pred_b, kind, arg): (BlockId, ParamEdgeKind, ValueId),
    mut arg_r: RangeInterval,
    ranges: &FxHashMap<ValueId, RangeInterval>,
    idom: &FxHashMap<BlockId, BlockId>,
    edge_refined_ranges: &EdgeRefinedRanges,
) -> RangeInterval {
    if let Some((lb_opt, ub_opt)) =
        brif_edge_bound_for_arg(func, pred_b, kind, arg, ranges, idom, edge_refined_ranges)
    {
        if let Some(lb) = lb_opt {
            arg_r = arg_r.clamp_lower(lb);
        }
        if let Some(ub) = ub_opt {
            arg_r = arg_r.clamp_upper(ub);
        }
    }
    arg_r
}

fn infer_param_edge_ceilings(
    func: &IrFunction,
    blk_id: BlockId,
    param_id: ValueId,
    incoming: &[(BlockId, ParamEdgeKind, BlockId, ValueId)],
    ranges: &FxHashMap<ValueId, RangeInterval>,
    idom: &FxHashMap<BlockId, BlockId>,
    edge_refined_ranges: &EdgeRefinedRanges,
) -> (Option<i64>, Option<i64>) {
    let mut upper_ceil: Option<i64> = None;
    let mut lower_floor: Option<i64> = None;
    let mut upper_ok = true;
    let mut lower_ok = true;
    for &(pred_b, kind, _, arg) in incoming {
        if arg == param_id {
            continue;
        }
        let is_backedge = crate::jit::opt::loops::dominates(blk_id, pred_b, idom);
        let brif_b =
            brif_edge_bound_for_arg(func, pred_b, kind, arg, ranges, idom, edge_refined_ranges);
        let non_back_r = (!is_backedge)
            .then(|| get_op_range(func, pred_b, arg, ranges, idom, edge_refined_ranges))
            .flatten()
            .map(|r| {
                refine_arg_on_brif_edge(
                    func,
                    (pred_b, kind, arg),
                    r,
                    ranges,
                    idom,
                    edge_refined_ranges,
                )
            });
        if upper_ok {
            let edge_ub = brif_b
                .and_then(|(_, ub)| ub)
                .or_else(|| non_back_r.map(|r| r.max))
                .filter(|&u| u < i64::from(i32::MAX));
            if let Some(u) = edge_ub {
                upper_ceil = Some(upper_ceil.map_or(u, |prev| prev.max(u)));
            } else {
                upper_ok = false;
            }
        }
        if lower_ok {
            let edge_lb = brif_b
                .and_then(|(lb, _)| lb)
                .or_else(|| non_back_r.map(|r| r.min))
                .filter(|&l| l > i64::from(i32::MIN));
            if let Some(l) = edge_lb {
                lower_floor = Some(lower_floor.map_or(l, |prev| prev.min(l)));
            } else {
                lower_ok = false;
            }
        }
    }
    (lower_ok.then_some(lower_floor).flatten(), upper_ok.then_some(upper_ceil).flatten())
}

pub(super) fn update_block_param_ranges(
    func: &IrFunction,
    blk_id: BlockId,
    pass: usize,
    incoming_param_args: &IncomingParamEdges,
    ranges: &mut FxHashMap<ValueId, RangeInterval>,
    idom: &FxHashMap<BlockId, BlockId>,
    edge_refined_ranges: &EdgeRefinedRanges,
) -> bool {
    if blk_id == func.entry() {
        return false;
    }
    let mut changed = false;
    let block_params = &func.blocks()[blk_id.0 as usize].params;
    let unit_max_iter = if pass >= 6 && block_params.len() >= 2 {
        infer_unit_counter_max_iter(func, blk_id, block_params, incoming_param_args, idom)
    } else {
        None
    };
    for (p_idx, &param_id) in block_params.iter().enumerate() {
        if func.value_type(param_id) != IrType::I32 {
            continue;
        }
        let mut incoming_range: Option<RangeInterval> = None;
        let incoming_opt = incoming_param_args.get(&(blk_id, p_idx));
        if let Some(incoming) = incoming_opt {
            for &(pred_b, kind, target, arg) in incoming {
                let arg_r = func
                    .const_value(arg)
                    .and_then(|c| match c {
                        ConstValue::I32(v) => Some(RangeInterval::constant(i64::from(v))),
                        _ => None,
                    })
                    .or_else(|| {
                        edge_refined_ranges.get(&param_id).and_then(|m| m.get(&target)).copied()
                    })
                    .or_else(|| edge_refined_ranges.get(&arg).and_then(|m| m.get(&target)).copied())
                    .or_else(|| ranges.get(&arg).copied())
                    .map(|r| {
                        refine_arg_on_brif_edge(
                            func,
                            (pred_b, kind, arg),
                            r,
                            ranges,
                            idom,
                            edge_refined_ranges,
                        )
                    });
                if let Some(r) = arg_r {
                    incoming_range = Some(match incoming_range {
                        Some(acc) => acc.union(r),
                        None => r,
                    });
                }
            }
        }
        if let Some(r) = incoming_range {
            let prev = ranges.get(&param_id).copied();
            let new_range = match prev {
                Some(p) if pass >= 6 => {
                    let mut w = p.union(r);
                    let (floor_opt, ceil_opt) = if pass < WIDEN_FALLBACK_PASS {
                        incoming_opt.map_or((None, None), |inc| {
                            infer_param_edge_ceilings(
                                func,
                                blk_id,
                                param_id,
                                inc,
                                ranges,
                                idom,
                                edge_refined_ranges,
                            )
                        })
                    } else {
                        (None, None)
                    };
                    if w.max > p.max {
                        w.max = ceil_opt
                            .map(|c| c.max(w.max))
                            .or_else(|| {
                                unit_max_iter.and_then(|max_iter| {
                                    try_bound_accum_by_unit_counter(
                                        func,
                                        (blk_id, p_idx, param_id),
                                        max_iter,
                                        incoming_param_args,
                                        ranges,
                                        idom,
                                    )
                                    .map(|c| c.max(p.max))
                                })
                            })
                            .unwrap_or(i64::from(i32::MAX));
                    }
                    if w.min < p.min {
                        w.min = floor_opt.map(|f| f.min(w.min)).unwrap_or(i64::from(i32::MIN));
                    }
                    w
                }
                Some(p) => p.union(r),
                None => r,
            };
            if prev != Some(new_range) {
                ranges.insert(param_id, new_range);
                changed = true;
            }
        }
    }
    changed
}

mod eval;
pub(super) use eval::*;
