//! Instruction-level interval transfer functions and branch-edge range refinement.

use super::*;

pub(super) fn eval_arith_inst_range(
    func: &IrFunction,
    iv: ValueId,
    op: OpCode,
    (_a, _b): (ValueId, ValueId),
    (a_range, b_range): (RangeInterval, RangeInterval),
) -> RangeInterval {
    let use_exact = exact64_operator(op).is_some() || func.is_overflow_proven(iv) || {
        let exact = exact_result_range(op, a_range, b_range);
        exact.min >= i64::from(i32::MIN) && exact.max <= i64::from(i32::MAX)
    };
    if use_exact {
        exact_result_range(op, a_range, b_range)
    } else {
        full_i32_range()
    }
}

pub(super) fn eval_f64_to_int32_range(
    func: &IrFunction,
    blk_id: BlockId,
    f_val: ValueId,
    ranges: &FxHashMap<ValueId, RangeInterval>,
    idom: &FxHashMap<BlockId, BlockId>,
    edge_refined_ranges: &EdgeRefinedRanges,
) -> RangeInterval {
    let Some(f_node) = func.node(f_val) else {
        return full_i32_range();
    };
    if f_node.op == OpCode::ModF64 && f_node.operands().len() == 2 {
        let rhs = f_node.operands()[1];
        let mod_limit = if let Some(ConstValue::F64(f)) = func.const_value(rhs) {
            if f > 0.0 && f.is_finite() && f <= f64::from(i32::MAX) {
                if f.fract() == 0.0 {
                    Some((f as i64) - 1)
                } else {
                    Some(f.trunc() as i64)
                }
            } else {
                None
            }
        } else if let Some(ConstValue::I32(i)) = func.const_value(rhs) {
            (i > 0).then(|| i64::from(i) - 1)
        } else if let Some(rhs_node) = func.node(rhs) {
            if rhs_node.op == OpCode::I32ToF64 && !rhs_node.operands().is_empty() {
                func.const_value(rhs_node.operands()[0]).and_then(|c| match c {
                    ConstValue::I32(i) if i > 0 => Some(i64::from(i) - 1),
                    _ => None,
                })
            } else {
                None
            }
        } else {
            None
        };
        if let Some(limit) = mod_limit.filter(|&l| l >= 0) {
            let lhs_val = f_node.operands()[0];
            let lhs_non_neg = func.node(lhs_val).is_some_and(|lhs_node| {
                if lhs_node.op == OpCode::I32ToF64 && !lhs_node.operands().is_empty() {
                    let raw_lhs = lhs_node.operands()[0];
                    get_op_range(func, blk_id, raw_lhs, ranges, idom, edge_refined_ranges)
                        .is_some_and(|r| r.min >= 0)
                        || crate::jit::opt::cse::is_known_non_negative(func, raw_lhs)
                } else {
                    false
                }
            });
            return RangeInterval {
                min: if lhs_non_neg { 0 } else { -limit },
                max: limit,
                can_be_nan: false,
                can_be_negative_zero: !lhs_non_neg,
            };
        }
    } else if f_node.op == OpCode::MulF64 && f_node.operands().len() == 2 {
        let (lhs_val, rhs_val) = (f_node.operands()[0], f_node.operands()[1]);
        let a_r = func.node(lhs_val).and_then(|lhs_node| {
            (lhs_node.op == OpCode::I32ToF64 && !lhs_node.operands().is_empty()).then(|| {
                get_op_range(
                    func,
                    blk_id,
                    lhs_node.operands()[0],
                    ranges,
                    idom,
                    edge_refined_ranges,
                )
            })?
        });
        if let Some(a_range) = a_r.filter(|r| r.min >= 0 && r.max <= i64::from(i32::MAX)) {
            if let Some(ConstValue::F64(f)) = func.const_value(rhs_val) {
                let hi_f = (a_range.max as f64) * f;
                let lo_f = (a_range.min as f64) * f;
                if f.is_finite()
                    && f >= 0.0
                    && hi_f.is_finite()
                    && lo_f.is_finite()
                    && hi_f <= f64::from(i32::MAX)
                {
                    return RangeInterval {
                        min: lo_f.trunc() as i64,
                        max: (hi_f.trunc() as i64).min(i64::from(i32::MAX)),
                        can_be_nan: false,
                        can_be_negative_zero: false,
                    };
                }
            }
        }
    }
    full_i32_range()
}

pub(super) fn eval_mem_read_range(
    func: &IrFunction,
    (blk_id, iv, op, ops): (BlockId, ValueId, OpCode, &[ValueId]),
    stores: &StoresMap,
    ranges: &FxHashMap<ValueId, RangeInterval>,
    idom: &FxHashMap<BlockId, BlockId>,
    edge_refined_ranges: &EdgeRefinedRanges,
) -> RangeInterval {
    let (stores_by_alloc, stores_by_field) = stores;
    if op == OpCode::ArrayLen && !ops.is_empty() {
        let base = ops[0];
        let alloc_v = func.resolve_origin_alloc(base).unwrap_or(base);
        if let Some(alloc_node) = func.node(alloc_v) {
            if alloc_node.op == OpCode::Alloc && !alloc_node.operands().is_empty() {
                let len_op = alloc_node.operands()[0];
                if let Some(ConstValue::I32(c)) = func.const_value(len_op) {
                    if c >= 0 {
                        return RangeInterval::constant(i64::from(c));
                    }
                }
                if let Some(&lr) = ranges.get(&len_op) {
                    let refined = super::refine_range_along_idom(
                        blk_id,
                        len_op,
                        lr,
                        idom,
                        edge_refined_ranges,
                    );
                    let lo = refined.min.max(0);
                    let hi = refined.max.min(i64::from(i32::MAX));
                    if lo <= hi {
                        return RangeInterval {
                            min: lo,
                            max: hi,
                            can_be_nan: false,
                            can_be_negative_zero: false,
                        };
                    }
                }
            }
        }
        return RangeInterval {
            min: 0,
            max: i64::from(i32::MAX),
            can_be_nan: false,
            can_be_negative_zero: false,
        };
    }
    if op == OpCode::LoadRaw {
        return match func.load_raw_kind(iv) {
            Some(crate::value::TypedArrayKind::Int8) => RangeInterval {
                min: -128,
                max: 127,
                can_be_nan: false,
                can_be_negative_zero: false,
            },
            Some(
                crate::value::TypedArrayKind::Uint8 | crate::value::TypedArrayKind::Uint8Clamped,
            ) => RangeInterval { min: 0, max: 255, can_be_nan: false, can_be_negative_zero: false },
            Some(crate::value::TypedArrayKind::Int16) => RangeInterval {
                min: -32_768,
                max: 32_767,
                can_be_nan: false,
                can_be_negative_zero: false,
            },
            Some(crate::value::TypedArrayKind::Uint16) => RangeInterval {
                min: 0,
                max: 65_535,
                can_be_nan: false,
                can_be_negative_zero: false,
            },
            _ => full_i32_range(),
        };
    }
    if op == OpCode::Load && !ops.is_empty() {
        let base = ops[0];
        let alloc_v = func.resolve_origin_alloc(base).unwrap_or(base);
        if func.node(alloc_v).is_some_and(|n| n.op == OpCode::Alloc) {
            if let Some(store_vals) = stores_by_alloc.get(&alloc_v) {
                let mut store_range: Option<RangeInterval> = Some(RangeInterval::constant(0));
                for &(st_blk, val_id) in store_vals {
                    let v_r = get_op_range(func, st_blk, val_id, ranges, idom, edge_refined_ranges);
                    if let Some(vr) = v_r {
                        store_range = store_range.map(|r| r.union(vr));
                    } else {
                        return full_i32_range();
                    }
                }
                if let Some(sr) = store_range {
                    return sr;
                }
            }
        }
    } else if op == OpCode::GetField && !ops.is_empty() {
        // Do NOT seed GetField with constant(0): uninitialized or externally-mutated fields
        // may hold arbitrary values not observed in `stores_by_field`.
        let _ = stores_by_field;
        return full_i32_range();
    }
    let _ = blk_id;
    full_i32_range()
}

pub(in crate::jit::verifier) fn update_block_inst_ranges(
    func: &IrFunction,
    blk_id: BlockId,
    stores: &StoresMap,
    ranges: &mut FxHashMap<ValueId, RangeInterval>,
    idom: &FxHashMap<BlockId, BlockId>,
    edge_refined_ranges: &EdgeRefinedRanges,
) -> bool {
    let mut changed = false;
    let block_insts = &func.blocks()[blk_id.0 as usize].insts;
    for &iv in block_insts {
        if func.value_type(iv) != IrType::I32 {
            continue;
        }
        let Some(node) = func.node(iv) else { continue };
        let op = node.op;
        let ops = node.operands();
        let mut result_range = full_i32_range();
        if op == OpCode::ConstI32 {
            if let Some(ConstValue::I32(v)) = func.const_value(iv) {
                result_range = RangeInterval::constant(i64::from(v));
            }
        } else if (exact64_operator(op).is_some()
            || matches!(op, OpCode::AddI32 | OpCode::SubI32 | OpCode::MulI32))
            && ops.len() == 2
        {
            let (Some(a_r), Some(b_r)) = (
                get_op_range(func, blk_id, ops[0], ranges, idom, edge_refined_ranges),
                get_op_range(func, blk_id, ops[1], ranges, idom, edge_refined_ranges),
            ) else {
                continue;
            };
            result_range = eval_arith_inst_range(func, iv, op, (ops[0], ops[1]), (a_r, b_r));
        } else if op == OpCode::BitAndI32 && ops.len() == 2 {
            let (Some(a_range), Some(b_range)) = (
                get_op_range(func, blk_id, ops[0], ranges, idom, edge_refined_ranges),
                get_op_range(func, blk_id, ops[1], ranges, idom, edge_refined_ranges),
            ) else {
                continue;
            };
            if let Some(ConstValue::I32(m)) =
                func.const_value(ops[1]).filter(|c| matches!(c, ConstValue::I32(m) if *m >= 0))
            {
                result_range = a_range.bitwise_and_mask(i64::from(m));
            } else if let Some(ConstValue::I32(m)) =
                func.const_value(ops[0]).filter(|c| matches!(c, ConstValue::I32(m) if *m >= 0))
            {
                result_range = b_range.bitwise_and_mask(i64::from(m));
            } else if b_range.min >= 0 && a_range.min >= 0 {
                result_range = RangeInterval {
                    min: 0,
                    max: a_range.max.min(b_range.max),
                    can_be_nan: false,
                    can_be_negative_zero: true,
                };
            } else if b_range.min >= 0 {
                result_range = a_range.bitwise_and_mask(b_range.max);
            } else if a_range.min >= 0 {
                result_range = b_range.bitwise_and_mask(a_range.max);
            }
        } else if (op == OpCode::F64ToInt32 || op == OpCode::F64ToI32) && !ops.is_empty() {
            result_range =
                eval_f64_to_int32_range(func, blk_id, ops[0], ranges, idom, edge_refined_ranges);
        } else if (op == OpCode::ShrI32 || op == OpCode::ShlI32) && ops.len() == 2 {
            let Some(a_range) =
                get_op_range(func, blk_id, ops[0], ranges, idom, edge_refined_ranges)
            else {
                continue;
            };
            if let Some(ConstValue::I32(shift)) = func.const_value(ops[1]) {
                let s = (shift & 31) as u32;
                if op == OpCode::ShrI32 && a_range.min >= 0 {
                    result_range = RangeInterval {
                        min: a_range.min >> s,
                        max: a_range.max >> s,
                        can_be_nan: false,
                        can_be_negative_zero: true,
                    };
                } else if op == OpCode::ShlI32
                    && a_range.min >= 0
                    && a_range.max <= (i64::from(i32::MAX) >> s)
                {
                    result_range = RangeInterval {
                        min: a_range.min << s,
                        max: a_range.max << s,
                        can_be_nan: false,
                        can_be_negative_zero: true,
                    };
                }
            }
        } else if matches!(op, OpCode::ArrayLen | OpCode::Load | OpCode::LoadRaw | OpCode::GetField)
        {
            result_range = eval_mem_read_range(
                func,
                (blk_id, iv, op, ops),
                stores,
                ranges,
                idom,
                edge_refined_ranges,
            );
        }

        if ranges.get(&iv).copied() != Some(result_range) {
            ranges.insert(iv, result_range);
            changed = true;
        }
    }
    changed
}

pub(in crate::jit::verifier) fn precompute_cfg_pred_counts(
    func: &IrFunction,
    idom: &FxHashMap<BlockId, BlockId>,
) -> (Vec<u32>, Vec<u32>) {
    let n = func.blocks().len();
    let mut all_preds = vec![0u32; n];
    let mut non_back_preds = vec![0u32; n];
    for (bi, b) in func.blocks().iter().enumerate() {
        if super::block_always_bails_statically(func, b) {
            continue;
        }
        let src = BlockId(bi as u32);
        let mut bump = |dst: BlockId| {
            let di = dst.0 as usize;
            if di < n {
                all_preds[di] = all_preds[di].saturating_add(1);
                if !crate::jit::opt::loops::dominates(dst, src, idom) {
                    non_back_preds[di] = non_back_preds[di].saturating_add(1);
                }
            }
        };
        match &b.term {
            Terminator::Jump { target, .. } => bump(*target),
            Terminator::Brif { then_block, else_block, .. } => {
                bump(*then_block);
                bump(*else_block);
            }
            _ => {}
        }
    }
    (all_preds, non_back_preds)
}

pub(super) fn record_single_entry_edge_refinements(
    func: &IrFunction,
    target_b: BlockId,
    (lhs, rhs): (ValueId, ValueId),
    (l_ref, r_ref): (RangeInterval, RangeInterval),
    edge_refined_ranges: &mut EdgeRefinedRanges,
) -> bool {
    let target_params = &func.block(target_b).params;
    let mut changed = false;
    if !target_params.contains(&lhs)
        && edge_refined_ranges.entry(lhs).or_default().insert(target_b, l_ref) != Some(l_ref)
    {
        changed = true;
    }
    if !target_params.contains(&rhs)
        && edge_refined_ranges.entry(rhs).or_default().insert(target_b, r_ref) != Some(r_ref)
    {
        changed = true;
    }
    changed
}

fn refine_cmp_pair(
    op: OpCode,
    (lhs_r, rhs_r): (RangeInterval, RangeInterval),
) -> ((RangeInterval, RangeInterval), (RangeInterval, RangeInterval)) {
    let l = match op {
        OpCode::CmpLtI32 => {
            (lhs_r.clamp_upper(rhs_r.max.saturating_sub(1)), lhs_r.clamp_lower(rhs_r.min))
        }
        OpCode::CmpLeI32 => {
            (lhs_r.clamp_upper(rhs_r.max), lhs_r.clamp_lower(rhs_r.min.saturating_add(1)))
        }
        OpCode::CmpGtI32 => {
            (lhs_r.clamp_lower(rhs_r.min.saturating_add(1)), lhs_r.clamp_upper(rhs_r.max))
        }
        OpCode::CmpGeI32 => {
            (lhs_r.clamp_lower(rhs_r.min), lhs_r.clamp_upper(rhs_r.max.saturating_sub(1)))
        }
        OpCode::CmpEqI32 => (lhs_r.intersect(rhs_r), lhs_r),
        _ => (lhs_r, lhs_r),
    };
    let r = match op {
        OpCode::CmpLtI32 => {
            (rhs_r.clamp_lower(lhs_r.min.saturating_add(1)), rhs_r.clamp_upper(lhs_r.max))
        }
        OpCode::CmpLeI32 => {
            (rhs_r.clamp_lower(lhs_r.min), rhs_r.clamp_upper(lhs_r.max.saturating_sub(1)))
        }
        OpCode::CmpGtI32 => {
            (rhs_r.clamp_upper(lhs_r.max.saturating_sub(1)), rhs_r.clamp_lower(lhs_r.min))
        }
        OpCode::CmpGeI32 => {
            (rhs_r.clamp_upper(lhs_r.max), rhs_r.clamp_lower(lhs_r.min.saturating_add(1)))
        }
        OpCode::CmpEqI32 => (rhs_r.intersect(lhs_r), rhs_r),
        _ => (rhs_r, rhs_r),
    };
    (l, r)
}

pub(in crate::jit::verifier) fn refine_block_branch_edges(
    func: &IrFunction,
    blk_id: BlockId,
    ranges: &FxHashMap<ValueId, RangeInterval>,
    idom: &FxHashMap<BlockId, BlockId>,
    pred_counts: &(Vec<u32>, Vec<u32>),
    edge_refined_ranges: &mut EdgeRefinedRanges,
) -> bool {
    let block_term = &func.blocks()[blk_id.0 as usize].term;
    let Terminator::Brif { cond, then_block, then_args, else_block, else_args, .. } = block_term
    else {
        return false;
    };
    let Some(cond_node) = func.node(*cond) else { return false };
    if cond_node.operands().len() != 2 {
        return false;
    }
    let (lhs, rhs) = (cond_node.operands()[0], cond_node.operands()[1]);
    let (Some(lhs_r), Some(rhs_r)) = (
        get_op_range(func, blk_id, lhs, ranges, idom, edge_refined_ranges),
        get_op_range(func, blk_id, rhs, ranges, idom, edge_refined_ranges),
    ) else {
        return false;
    };
    let ((refined_then_lhs, refined_else_lhs), (refined_then_rhs, refined_else_rhs)) =
        refine_cmp_pair(cond_node.op, (lhs_r, rhs_r));

    let mut changed = false;
    let (all_preds, non_back_preds) = pred_counts;
    let then_single_pred = all_preds.get(then_block.0 as usize).copied() == Some(1);
    let else_single_pred = all_preds.get(else_block.0 as usize).copied() == Some(1);
    if !crate::jit::opt::loops::dominates(*then_block, blk_id, idom)
        && non_back_preds.get(then_block.0 as usize).copied() == Some(1)
    {
        changed |= record_single_entry_edge_refinements(
            func,
            *then_block,
            (lhs, rhs),
            (refined_then_lhs, refined_then_rhs),
            edge_refined_ranges,
        );
    }
    if !crate::jit::opt::loops::dominates(*else_block, blk_id, idom)
        && non_back_preds.get(else_block.0 as usize).copied() == Some(1)
    {
        changed |= record_single_entry_edge_refinements(
            func,
            *else_block,
            (lhs, rhs),
            (refined_else_lhs, refined_else_rhs),
            edge_refined_ranges,
        );
    }

    for (branch_target, single_pred, branch_args, l_ref, r_ref) in [
        (*then_block, then_single_pred, then_args, refined_then_lhs, refined_then_rhs),
        (*else_block, else_single_pred, else_args, refined_else_lhs, refined_else_rhs),
    ] {
        if !single_pred {
            continue;
        }
        if let Some(target_b) = func.blocks().get(branch_target.0 as usize) {
            for (i, &arg) in branch_args.iter().enumerate() {
                let target_ref = match (arg == lhs, arg == rhs) {
                    (true, true) => Some(l_ref.intersect(r_ref)),
                    (true, false) => Some(l_ref),
                    (false, true) => Some(r_ref),
                    (false, false) => None,
                };
                if let (Some(new_ref), Some(&p)) = (target_ref, target_b.params.get(i)) {
                    let prev =
                        edge_refined_ranges.entry(p).or_default().insert(branch_target, new_ref);
                    if prev != Some(new_ref) {
                        changed = true;
                    }
                }
            }
        }
    }
    changed
}
