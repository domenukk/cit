//! Non-negativity and branch-contextual interval bound helpers for CSE.

use super::*;

pub(super) const MAX_NON_NEGATIVE_INSPECTION_DEPTH: usize = 12;

pub fn is_known_non_negative(func: &IrFunction, val: ValueId) -> bool {
    is_known_non_negative_depth(func, val, 0)
}

pub fn is_known_non_negative_in_block(func: &IrFunction, block_id: BlockId, val: ValueId) -> bool {
    get_known_lower_bound(func, block_id, val)
        .map_or_else(|| is_known_non_negative(func, val), |lb| lb >= 0)
}

fn is_nonneg_inductive_step(func: &IrFunction, arg: ValueId, param: ValueId, min_val: i64) -> bool {
    if min_val > 0 {
        return false;
    }
    let Some(node) = func.node(arg) else { return false };
    let no_ovf =
        node.op == OpCode::AddI32Ovf || (node.op == OpCode::AddI32 && func.is_overflow_proven(arg));
    if !no_ovf || node.operands().len() != 2 {
        return false;
    }
    let (a, b) = (node.operands()[0], node.operands()[1]);
    (a == param && matches!(func.const_value(b), Some(ConstValue::I32(c)) if c >= 0))
        || (b == param && matches!(func.const_value(a), Some(ConstValue::I32(c)) if c >= 0))
}

pub(super) fn is_brif_branch_at_least(
    func: &IrFunction,
    (val, p_idx): (ValueId, usize),
    cond: ValueId,
    branch_args: &[ValueId],
    is_then: bool,
    min_val: i64,
    depth: usize,
) -> bool {
    if p_idx >= branch_args.len() {
        return false;
    }
    let arg = branch_args[p_idx];
    if is_nonneg_inductive_step(func, arg, val, min_val) {
        return true;
    }
    if arg != val && is_known_at_least(func, arg, min_val, depth + 1) {
        return true;
    }
    if let Some(c_node) = func.node(cond) {
        let c_ops = c_node.operands();
        if c_ops.len() == 2 && c_ops[0] == arg {
            if let Some(ConstValue::I32(limit)) = func.const_value(c_ops[1]) {
                let limit = i64::from(limit);
                if is_then {
                    match c_node.op {
                        OpCode::CmpGtI32 => return limit + 1 >= min_val,
                        OpCode::CmpGeI32 => return limit >= min_val,
                        _ => {}
                    }
                } else {
                    match c_node.op {
                        OpCode::CmpLtI32 => return limit >= min_val,
                        OpCode::CmpLeI32 => return limit + 1 >= min_val,
                        _ => {}
                    }
                }
            }
        }
    }
    false
}

pub(super) fn is_param_known_at_least(
    func: &IrFunction,
    b_id: BlockId,
    val: ValueId,
    min_val: i64,
    depth: usize,
) -> bool {
    if b_id == func.entry() {
        return false;
    }
    let params = &func.block(b_id).params;
    let Some(p_idx) = params.iter().position(|&p| p == val) else {
        return false;
    };
    let mut all_incoming_ge = true;
    let mut pred_count = 0;

    for pred_b in func.blocks().iter() {
        match &pred_b.term {
            Terminator::Jump { target, args } if *target == b_id => {
                if p_idx < args.len() {
                    pred_count += 1;
                    let arg = args[p_idx];
                    if arg != val
                        && !is_nonneg_inductive_step(func, arg, val, min_val)
                        && !is_known_at_least(func, arg, min_val, depth + 1)
                    {
                        all_incoming_ge = false;
                        break;
                    }
                }
            }
            Terminator::Brif { then_block, then_args, else_block, else_args, cond } => {
                if *then_block == b_id {
                    pred_count += 1;
                    if !is_brif_branch_at_least(
                        func,
                        (val, p_idx),
                        *cond,
                        then_args,
                        true,
                        min_val,
                        depth,
                    ) {
                        all_incoming_ge = false;
                        break;
                    }
                }
                if *else_block == b_id {
                    pred_count += 1;
                    if !is_brif_branch_at_least(
                        func,
                        (val, p_idx),
                        *cond,
                        else_args,
                        false,
                        min_val,
                        depth,
                    ) {
                        all_incoming_ge = false;
                        break;
                    }
                }
            }
            _ => {}
        }
    }
    pred_count > 0 && all_incoming_ge
}

pub(super) fn is_known_at_least(
    func: &IrFunction,
    val: ValueId,
    min_val: i64,
    depth: usize,
) -> bool {
    if depth > MAX_NON_NEGATIVE_INSPECTION_DEPTH {
        return false;
    }
    if let Some(c) = func.const_value(val) {
        return match c {
            ConstValue::I32(i) => i64::from(i) >= min_val,
            ConstValue::F64(f) => f.fract() == 0.0 && (f as i64) >= min_val,
        };
    }
    if min_val <= 0 && is_known_non_negative_depth(func, val, depth + 1) {
        return true;
    }
    if let Some(node) = func.node(val) {
        match node.op {
            OpCode::AddI32 | OpCode::AddI32Ovf => {
                let non_wrap = node.op == OpCode::AddI32Ovf || func.is_overflow_proven(val);
                let ops = node.operands();
                if non_wrap && ops.len() == 2 {
                    if let Some(ConstValue::I32(c)) = func.const_value(ops[1]) {
                        return is_known_at_least(
                            func,
                            ops[0],
                            min_val.saturating_sub(i64::from(c)),
                            depth + 1,
                        );
                    }
                    if let Some(ConstValue::I32(c)) = func.const_value(ops[0]) {
                        return is_known_at_least(
                            func,
                            ops[1],
                            min_val.saturating_sub(i64::from(c)),
                            depth + 1,
                        );
                    }
                }
            }
            OpCode::SubI32 | OpCode::SubI32Ovf => {
                let non_wrap = node.op == OpCode::SubI32Ovf || func.is_overflow_proven(val);
                let ops = node.operands();
                if non_wrap && ops.len() == 2 {
                    if let Some(ConstValue::I32(c)) = func.const_value(ops[1]) {
                        return is_known_at_least(
                            func,
                            ops[0],
                            min_val.saturating_add(i64::from(c)),
                            depth + 1,
                        );
                    }
                }
            }
            OpCode::I32ToF64 | OpCode::F64ToI32 => {
                let ops = node.operands();
                if ops.len() == 1 {
                    return is_known_at_least(func, ops[0], min_val, depth + 1);
                }
            }
            _ => {}
        }
    } else if let Some(b_id) = func.param_block(val) {
        return is_param_known_at_least(func, b_id, val, min_val, depth);
    }
    false
}

pub(super) fn is_load_all_stores_non_negative(
    func: &IrFunction,
    base: ValueId,
    depth: usize,
) -> bool {
    let Some(origin) = func.resolve_origin_alloc(base) else {
        return false;
    };
    if !crate::jit::opt::sra_provenance::is_alloc_slots_closed_world(
        func,
        origin,
        &std::collections::HashMap::new(),
    ) {
        return false;
    }
    let mut all_stores_non_negative = true;
    let mut found_any_store = false;
    for block in func.blocks() {
        for &inst in block.insts() {
            if let Some(sn) = func.node(inst) {
                if sn.op == OpCode::Store
                    && sn.operands().len() >= 3
                    && (sn.operands()[0] == origin
                        || func.resolve_origin_alloc(sn.operands()[0]) == Some(origin))
                {
                    found_any_store = true;
                    if !is_known_non_negative_depth(func, sn.operands()[2], depth + 1) {
                        all_stores_non_negative = false;
                        break;
                    }
                }
            }
        }
        if !all_stores_non_negative {
            break;
        }
    }
    found_any_store && all_stores_non_negative
}

pub(super) fn is_incoming_arg_non_negative(
    func: &IrFunction,
    val: ValueId,
    ctx: Option<BranchCondContext>,
    arg: ValueId,
    depth: usize,
) -> bool {
    if arg == val {
        return true;
    }
    if let Some(arg_node) = func.node(arg) {
        let non_wrapping = matches!(arg_node.op, OpCode::AddI32Ovf | OpCode::MulI32Ovf)
            || (matches!(arg_node.op, OpCode::AddI32 | OpCode::MulI32)
                && func.is_overflow_proven(arg));
        if non_wrapping && arg_node.operands().len() == 2 {
            let (a, b) = (arg_node.operands()[0], arg_node.operands()[1]);
            if (a == val && is_known_non_negative_depth(func, b, depth + 1))
                || (b == val && is_known_non_negative_depth(func, a, depth + 1))
            {
                return true;
            }
        }
    }
    if is_known_non_negative_depth(func, arg, depth + 1) {
        return true;
    }
    if let Some(branch_ctx) = ctx {
        match branch_ctx {
            BranchCondContext::ThenBranch(cond) => {
                if let Some(c_node) = func.node(cond) {
                    if (c_node.op == OpCode::CmpLtI32 || c_node.op == OpCode::CmpLeI32)
                        && c_node.operands().len() == 2
                        && func.const_value(c_node.operands()[1]) == Some(ConstValue::I32(0))
                    {
                        let x = c_node.operands()[0];
                        if let Some(arg_node) = func.node(arg) {
                            let non_wrap_sub = arg_node.op == OpCode::SubI32Ovf
                                || (arg_node.op == OpCode::SubI32 && func.is_overflow_proven(arg));
                            if non_wrap_sub
                                && arg_node.operands().len() == 2
                                && func.const_value(arg_node.operands()[0])
                                    == Some(ConstValue::I32(0))
                                && arg_node.operands()[1] == x
                            {
                                return true;
                            }
                        }
                    }
                }
            }
            BranchCondContext::ElseBranch(cond) => {
                if let Some(c_node) = func.node(cond) {
                    if (c_node.op == OpCode::CmpLtI32 || c_node.op == OpCode::CmpLeI32)
                        && c_node.operands().len() == 2
                        && func.const_value(c_node.operands()[1]) == Some(ConstValue::I32(0))
                        && arg == c_node.operands()[0]
                    {
                        return true;
                    }
                }
            }
        }
    }
    false
}

pub(super) fn is_param_known_non_negative(
    func: &IrFunction,
    b_id: BlockId,
    val: ValueId,
    depth: usize,
) -> bool {
    if b_id == func.entry() {
        return false;
    }
    let params = &func.block(b_id).params;
    let Some(p_idx) = params.iter().position(|&p| p == val) else {
        return false;
    };
    let mut all_incoming_non_neg = true;
    let mut pred_count = 0;

    for (pred_idx, pred_b) in func.blocks().iter().enumerate() {
        let pred_id = BlockId(pred_idx as u32);
        match &pred_b.term {
            Terminator::Jump { target, args } if *target == b_id => {
                if p_idx < args.len() {
                    pred_count += 1;
                    let ctx = get_block_branch_context(func, pred_id);
                    if !is_incoming_arg_non_negative(func, val, ctx, args[p_idx], depth) {
                        all_incoming_non_neg = false;
                        break;
                    }
                }
            }
            Terminator::Brif { then_block, then_args, else_block, else_args, cond } => {
                if *then_block == b_id && p_idx < then_args.len() {
                    pred_count += 1;
                    let ctx = Some(BranchCondContext::ThenBranch(*cond));
                    if !is_incoming_arg_non_negative(func, val, ctx, then_args[p_idx], depth) {
                        all_incoming_non_neg = false;
                        break;
                    }
                }
                if *else_block == b_id && p_idx < else_args.len() {
                    pred_count += 1;
                    let ctx = Some(BranchCondContext::ElseBranch(*cond));
                    if !is_incoming_arg_non_negative(func, val, ctx, else_args[p_idx], depth) {
                        all_incoming_non_neg = false;
                        break;
                    }
                }
            }
            _ => {}
        }
    }
    pred_count > 0 && all_incoming_non_neg
}

fn is_mod_f64_to_int32_non_negative(func: &IrFunction, src: ValueId, depth: usize) -> bool {
    func.node(src).is_some_and(|inner| {
        if inner.op != OpCode::ModF64 || inner.operands().len() != 2 {
            return false;
        }
        let (lhs, rhs) = (inner.operands()[0], inner.operands()[1]);
        if !is_known_non_negative_depth(func, lhs, depth + 1) {
            return false;
        }
        let rhs_bounded = matches!(
            func.const_value(rhs),
            Some(ConstValue::F64(d))
                if d.is_finite() && d != 0.0 && d.abs() <= f64::from(i32::MAX)
        );
        let lhs_bounded_i32 = func.node(lhs).is_some_and(|ln| {
            ln.op == OpCode::I32ToF64
                && ln.operands().len() == 1
                && is_known_non_negative_depth(func, ln.operands()[0], depth + 2)
        });
        rhs_bounded || lhs_bounded_i32
    })
}

pub(super) fn is_known_non_negative_depth(func: &IrFunction, val: ValueId, depth: usize) -> bool {
    if depth > MAX_NON_NEGATIVE_INSPECTION_DEPTH {
        return false;
    }
    if let Some(c) = func.const_value(val) {
        return match c {
            ConstValue::I32(i) => i >= 0,
            ConstValue::F64(f) => f >= 0.0 && !f.is_nan() && !f.is_sign_negative(),
        };
    }
    if let Some(node) = func.node(val) {
        let ops = node.operands();
        match node.op {
            OpCode::ArrayLen | OpCode::UshrI32 => return true,
            OpCode::LoadRaw => {
                return func
                    .load_raw_kind(val)
                    .is_some_and(crate::value::TypedArrayKind::is_unsigned_small);
            }
            OpCode::Load => {
                if !ops.is_empty() && is_load_all_stores_non_negative(func, ops[0], depth) {
                    return true;
                }
            }
            OpCode::BitAndI32 => {
                if ops.len() == 2
                    && (is_known_non_negative_depth(func, ops[0], depth + 1)
                        || is_known_non_negative_depth(func, ops[1], depth + 1))
                {
                    return true;
                }
            }
            OpCode::ShrI32 => {
                if ops.len() == 2 && is_known_non_negative_depth(func, ops[0], depth + 1) {
                    return true;
                }
            }
            OpCode::AddI32 | OpCode::AddI32Ovf | OpCode::MulI32 | OpCode::MulI32Ovf => {
                let non_wrap = matches!(node.op, OpCode::AddI32Ovf | OpCode::MulI32Ovf)
                    || func.is_overflow_proven(val);
                if non_wrap
                    && ops.len() == 2
                    && is_known_non_negative_depth(func, ops[0], depth + 1)
                    && is_known_non_negative_depth(func, ops[1], depth + 1)
                {
                    return true;
                }
            }
            OpCode::SubI32 | OpCode::SubI32Ovf => {
                let non_wrap = node.op == OpCode::SubI32Ovf || func.is_overflow_proven(val);
                if non_wrap && ops.len() == 2 {
                    if let Some(ConstValue::I32(c)) = func.const_value(ops[1]) {
                        if c >= 0 && is_known_at_least(func, ops[0], i64::from(c), depth + 1) {
                            return true;
                        }
                    }
                }
            }
            OpCode::CmpEqI32
            | OpCode::CmpNeI32
            | OpCode::CmpLtI32
            | OpCode::CmpLeI32
            | OpCode::CmpGtI32
            | OpCode::CmpGeI32
            | OpCode::CmpEqF64
            | OpCode::CmpNeF64
            | OpCode::CmpLtF64
            | OpCode::CmpLeF64
            | OpCode::CmpGtF64
            | OpCode::CmpGeF64
            | OpCode::CmpStrictVal
            | OpCode::CmpLooseVal
            | OpCode::IsNull
            | OpCode::IsUndefined
            | OpCode::IsNullOrUndefined
            | OpCode::NotBool
            | OpCode::NotF64 => return true,
            OpCode::I32ToF64 | OpCode::F64ToI32 if ops.len() == 1 => {
                return is_known_non_negative_depth(func, ops[0], depth + 1);
            }
            OpCode::F64ToInt32 if ops.len() == 1 => {
                return is_mod_f64_to_int32_non_negative(func, ops[0], depth);
            }
            _ => {}
        }
    } else if let Some(b_id) = func.param_block(val) {
        return is_param_known_non_negative(func, b_id, val, depth);
    }
    false
}

pub(crate) fn get_known_upper_bound(
    func: &IrFunction,
    block_id: BlockId,
    val: ValueId,
) -> Option<i64> {
    get_known_upper_bound_depth(func, block_id, val, 0)
}

pub(super) fn get_brif_bound(
    func: &IrFunction,
    block_id: BlockId,
    val: ValueId,
    is_upper: bool,
) -> Option<i64> {
    let pred_edges: usize = func
        .blocks()
        .iter()
        .map(|b| match &b.term {
            Terminator::Jump { target, .. } => usize::from(*target == block_id),
            Terminator::Brif { then_block, else_block, .. } => {
                usize::from(*then_block == block_id) + usize::from(*else_block == block_id)
            }
            _ => 0,
        })
        .sum();
    if pred_edges != 1 {
        return None;
    }
    let block = func.block(block_id);
    for pred_b in func.blocks() {
        let Terminator::Brif { then_block, then_args, else_block, else_args, cond } = &pred_b.term
        else {
            continue;
        };
        let (is_target, is_then, branch_args) =
            if *then_block == block_id && *else_block != block_id {
                (true, true, then_args.as_slice())
            } else if *else_block == block_id && *then_block != block_id {
                (true, false, else_args.as_slice())
            } else {
                (false, false, &[][..])
            };
        if !is_target {
            continue;
        }
        let Some(cond_node) = func.node(*cond) else {
            continue;
        };
        let ops = cond_node.operands();
        if ops.len() != 2 {
            continue;
        }
        let matches_lhs = ops[0] == val
            || block.params.iter().position(|&p| p == val).and_then(|p_idx| branch_args.get(p_idx))
                == Some(&ops[0]);
        if !matches_lhs {
            continue;
        }
        let Some(ConstValue::I32(limit)) = func.const_value(ops[1]) else {
            continue;
        };
        let limit = i64::from(limit);
        if is_upper {
            if is_then {
                match cond_node.op {
                    OpCode::CmpLtI32 => return Some(limit - 1),
                    OpCode::CmpLeI32 => return Some(limit),
                    _ => {}
                }
            } else {
                match cond_node.op {
                    OpCode::CmpGtI32 => return Some(limit),
                    OpCode::CmpGeI32 => return Some(limit - 1),
                    _ => {}
                }
            }
        } else if is_then {
            match cond_node.op {
                OpCode::CmpGtI32 => return Some(limit + 1),
                OpCode::CmpGeI32 => return Some(limit),
                _ => {}
            }
        } else {
            match cond_node.op {
                OpCode::CmpLtI32 => return Some(limit),
                OpCode::CmpLeI32 => return Some(limit + 1),
                _ => {}
            }
        }
    }
    None
}

pub(super) fn get_load_max_store_val(
    func: &IrFunction,
    base: ValueId,
    depth: usize,
) -> Option<i64> {
    let origin = func.resolve_origin_alloc(base)?;
    if !crate::jit::opt::sra_provenance::is_alloc_slots_closed_world(
        func,
        origin,
        &std::collections::HashMap::new(),
    ) {
        return None;
    }
    let mut max_store_val = Some(0i64);
    let mut found_any_store = false;
    for (bi, block) in func.blocks().iter().enumerate() {
        let store_block_id = BlockId(bi as u32);
        for &inst in block.insts() {
            if let Some(sn) = func.node(inst) {
                if sn.op == OpCode::Store
                    && sn.operands().len() >= 3
                    && (sn.operands()[0] == origin
                        || func.resolve_origin_alloc(sn.operands()[0]) == Some(origin))
                {
                    found_any_store = true;
                    let ub = get_known_upper_bound_depth(
                        func,
                        store_block_id,
                        sn.operands()[2],
                        depth + 1,
                    );
                    match (max_store_val, ub) {
                        (Some(cur_max), Some(val_max)) => {
                            max_store_val = Some(cur_max.max(val_max));
                        }
                        _ => {
                            max_store_val = None;
                            break;
                        }
                    }
                }
            }
        }
        if max_store_val.is_none() {
            break;
        }
    }
    if found_any_store {
        max_store_val
    } else {
        None
    }
}

pub(super) fn get_known_upper_bound_depth(
    func: &IrFunction,
    block_id: BlockId,
    val: ValueId,
    depth: usize,
) -> Option<i64> {
    if depth > 6 {
        return None;
    }
    if let Some(c) = func.const_value(val) {
        return match c {
            ConstValue::I32(i) => Some(i64::from(i)),
            _ => None,
        };
    }

    if let Some(ub) = get_brif_bound(func, block_id, val, true) {
        return Some(ub);
    }

    if let Some(node) = func.node(val) {
        match node.op {
            OpCode::BitAndI32 => {
                let ops = node.operands();
                if ops.len() == 2 {
                    if let Some(ConstValue::I32(m)) = func.const_value(ops[1]) {
                        if m >= 0 {
                            return Some(i64::from(m));
                        }
                    }
                    if let Some(ConstValue::I32(m)) = func.const_value(ops[0]) {
                        if m >= 0 {
                            return Some(i64::from(m));
                        }
                    }
                }
            }
            OpCode::ShrI32 => {
                let ops = node.operands();
                if ops.len() == 2 {
                    if let (Some(u), Some(ConstValue::I32(s))) = (
                        get_known_upper_bound_depth(func, block_id, ops[0], depth + 1),
                        func.const_value(ops[1]),
                    ) {
                        if s > 0 && s < 32 && u >= 0 {
                            return Some(u >> s);
                        }
                    }
                }
            }
            OpCode::LoadRaw => match func.load_raw_kind(val) {
                Some(crate::value::TypedArrayKind::Int8) => return Some(127),
                Some(
                    crate::value::TypedArrayKind::Uint8
                    | crate::value::TypedArrayKind::Uint8Clamped,
                ) => return Some(255),
                Some(crate::value::TypedArrayKind::Int16) => return Some(32_767),
                Some(crate::value::TypedArrayKind::Uint16) => return Some(65_535),
                _ => {}
            },
            OpCode::Load => {
                let ops = node.operands();
                if !ops.is_empty() {
                    if let Some(m) = get_load_max_store_val(func, ops[0], depth) {
                        return Some(m);
                    }
                }
            }
            _ => {}
        }
    }
    None
}

pub(super) fn get_known_lower_bound(
    func: &IrFunction,
    block_id: BlockId,
    val: ValueId,
) -> Option<i64> {
    get_known_lower_bound_depth(func, block_id, val, 0)
}

pub(super) fn get_known_lower_bound_depth(
    func: &IrFunction,
    block_id: BlockId,
    val: ValueId,
    depth: usize,
) -> Option<i64> {
    if depth > 6 {
        return None;
    }
    if let Some(c) = func.const_value(val) {
        return match c {
            ConstValue::I32(i) => Some(i64::from(i)),
            _ => None,
        };
    }
    if let Some(lb) = get_brif_bound(func, block_id, val, false) {
        return Some(lb);
    }
    let node = func.node(val)?;
    let ops = node.operands();
    match node.op {
        OpCode::ArrayLen
        | OpCode::UshrI32
        | OpCode::CmpEqI32
        | OpCode::CmpNeI32
        | OpCode::CmpLtI32
        | OpCode::CmpLeI32
        | OpCode::CmpGtI32
        | OpCode::CmpGeI32
        | OpCode::CmpEqF64
        | OpCode::CmpNeF64
        | OpCode::CmpLtF64
        | OpCode::CmpLeF64
        | OpCode::CmpGtF64
        | OpCode::CmpGeF64
        | OpCode::IsNull
        | OpCode::IsUndefined
        | OpCode::IsNullOrUndefined
        | OpCode::NotBool
        | OpCode::NotF64 => Some(0),
        OpCode::BitAndI32 if ops.len() == 2 => {
            if matches!(func.const_value(ops[1]), Some(ConstValue::I32(m)) if m >= 0)
                || matches!(func.const_value(ops[0]), Some(ConstValue::I32(m)) if m >= 0)
            {
                Some(0)
            } else {
                None
            }
        }
        OpCode::SubI32 | OpCode::SubI32Ovf if ops.len() == 2 => {
            if node.op == OpCode::SubI32 && !func.is_overflow_proven(val) {
                return None;
            }
            let lb_a = get_known_lower_bound_depth(func, block_id, ops[0], depth + 1)?;
            let Some(ConstValue::I32(b_val)) = func.const_value(ops[1]) else {
                return None;
            };
            Some(lb_a.saturating_sub(i64::from(b_val)))
        }
        OpCode::AddI32 | OpCode::AddI32Ovf if ops.len() == 2 => {
            if node.op == OpCode::AddI32 && !func.is_overflow_proven(val) {
                return None;
            }
            let lb_a = get_known_lower_bound_depth(func, block_id, ops[0], depth + 1)?;
            if let Some(ConstValue::I32(b_val)) = func.const_value(ops[1]) {
                return Some(lb_a.saturating_add(i64::from(b_val)));
            }
            let lb_b = get_known_lower_bound_depth(func, block_id, ops[1], depth + 1)?;
            (lb_a >= 0 && lb_b >= 0).then(|| lb_a.saturating_add(lb_b))
        }
        OpCode::ShrI32 if ops.len() == 2 => {
            let lb_a = get_known_lower_bound_depth(func, block_id, ops[0], depth + 1)?;
            let Some(ConstValue::I32(s)) = func.const_value(ops[1]) else {
                return None;
            };
            ((0..32).contains(&s) && lb_a >= 0).then_some(lb_a >> s)
        }
        _ => None,
    }
}
