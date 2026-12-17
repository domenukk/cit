use super::pass::MAX_POWER_OF_TWO_MOD_DIVISOR;
use super::*;

pub(super) fn fold_add_associative(
    func: &mut IrFunction,
    block_id: BlockId,
    inst_id: ValueId,
    op: OpCode,
    ops: &[ValueId],
) -> Option<ValueId> {
    if ops.len() != 2 || (op != OpCode::AddI32 && op != OpCode::AddI32Ovf) {
        return None;
    }
    // (x + c1) + c2 => x + (c1 + c2)
    let (inner_val, c2) = match (func.const_value(ops[0]), func.const_value(ops[1])) {
        (None, Some(ConstValue::I32(c2))) => (ops[0], c2),
        (Some(ConstValue::I32(c2)), None) => (ops[1], c2),
        _ => return None,
    };
    let inner_node = func.node(inner_val)?;
    if op == OpCode::AddI32Ovf {
        if inner_node.op != OpCode::AddI32Ovf || inner_node.operands().len() != 2 {
            return None;
        }
        let inner_ops = inner_node.operands();
        let (x, c1) = match (func.const_value(inner_ops[0]), func.const_value(inner_ops[1])) {
            (None, Some(ConstValue::I32(c1))) => (inner_ops[0], c1),
            (Some(ConstValue::I32(c1)), None) => (inner_ops[1], c1),
            _ => return None,
        };
        if !((c1 >= 0 && c2 >= 0) || (c1 <= 0 && c2 <= 0)) {
            return None;
        }
        let sum = c1.checked_add(c2)?;
        if sum == 0 {
            return Some(x);
        }
        let sum_const = func.get_or_create_const_i32(sum);
        let new_add = func.insert_inst_before(
            block_id,
            inst_id,
            PushableOp::AddI32Ovf,
            vec![x, sum_const],
            IrType::I32,
        );
        return Some(new_add);
    }
    if (inner_node.op == OpCode::AddI32 || inner_node.op == OpCode::AddI32Ovf)
        && inner_node.operands().len() == 2
    {
        let inner_ops = inner_node.operands();
        let (x, c1) = match (func.const_value(inner_ops[0]), func.const_value(inner_ops[1])) {
            (None, Some(ConstValue::I32(c1))) => (inner_ops[0], c1),
            (Some(ConstValue::I32(c1)), None) => (inner_ops[1], c1),
            _ => return None,
        };
        let sum = c1.wrapping_add(c2);
        if sum == 0 {
            return Some(x);
        }
        let sum_const = func.get_or_create_const_i32(sum);
        let new_add = func.insert_inst_before(
            block_id,
            inst_id,
            PushableOp::AddI32,
            vec![x, sum_const],
            IrType::I32,
        );
        return Some(new_add);
    } else if (inner_node.op == OpCode::SubI32 || inner_node.op == OpCode::SubI32Ovf)
        && inner_node.operands().len() == 2
    {
        // (x - c1) + c2 => x + (c2 - c1)
        let inner_ops = inner_node.operands();
        if let Some(ConstValue::I32(c1)) = func.const_value(inner_ops[1]) {
            let x = inner_ops[0];
            let diff = c2.wrapping_sub(c1);
            if diff == 0 {
                return Some(x);
            }
            let diff_const = func.get_or_create_const_i32(diff);
            let new_add = func.insert_inst_before(
                block_id,
                inst_id,
                PushableOp::AddI32,
                vec![x, diff_const],
                IrType::I32,
            );
            return Some(new_add);
        }
    }
    None
}

pub(super) fn fold_sub_associative(
    func: &mut IrFunction,
    block_id: BlockId,
    inst_id: ValueId,
    op: OpCode,
    ops: &[ValueId],
) -> Option<ValueId> {
    if ops.len() != 2 || op != OpCode::SubI32 {
        return None;
    }
    // (x - c1) - c2 => x - (c1 + c2)
    // (x + c1) - c2 => x + (c1 - c2)
    let Some(ConstValue::I32(c2)) = func.const_value(ops[1]) else {
        return None;
    };
    let inner_node = func.node(ops[0])?;
    let inner_ops = inner_node.operands();
    if inner_ops.len() != 2 {
        return None;
    }
    if inner_node.op == OpCode::SubI32 || inner_node.op == OpCode::SubI32Ovf {
        if let Some(ConstValue::I32(c1)) = func.const_value(inner_ops[1]) {
            let x = inner_ops[0];
            let sum = c1.wrapping_add(c2);
            if sum == 0 {
                return Some(x);
            }
            let sum_const = func.get_or_create_const_i32(sum);
            let new_sub = func.insert_inst_before(
                block_id,
                inst_id,
                PushableOp::SubI32,
                vec![x, sum_const],
                IrType::I32,
            );
            return Some(new_sub);
        }
    } else if inner_node.op == OpCode::AddI32 || inner_node.op == OpCode::AddI32Ovf {
        let (x, c1) = match (func.const_value(inner_ops[0]), func.const_value(inner_ops[1])) {
            (None, Some(ConstValue::I32(c1))) => (inner_ops[0], c1),
            (Some(ConstValue::I32(c1)), None) => (inner_ops[1], c1),
            _ => return None,
        };
        let diff = c1.wrapping_sub(c2);
        if diff == 0 {
            return Some(x);
        }
        let diff_const = func.get_or_create_const_i32(diff);
        let new_add = func.insert_inst_before(
            block_id,
            inst_id,
            PushableOp::AddI32,
            vec![x, diff_const],
            IrType::I32,
        );
        return Some(new_add);
    }
    None
}

pub(super) fn match_modulo_sub_divisor(func: &IrFunction, a: ValueId, b: ValueId) -> Option<i32> {
    let b_node = func.node(b)?;
    if !matches!(b_node.op, OpCode::MulI32 | OpCode::MulI32Ovf) || b_node.operands().len() != 2 {
        return None;
    }
    let b_ops = b_node.operands();
    let (q_val, c_val) = if func.const_value(b_ops[1]).is_some() {
        (b_ops[0], b_ops[1])
    } else if func.const_value(b_ops[0]).is_some() {
        (b_ops[1], b_ops[0])
    } else {
        return None;
    };
    let c = match func.const_value(c_val) {
        Some(ConstValue::I32(c)) if c > 0 => c,
        _ => return None,
    };
    let q_node = func.node(q_val)?;
    if !matches!(q_node.op, OpCode::F64ToInt32 | OpCode::F64ToI32) || q_node.operands().is_empty() {
        return None;
    }
    let div_val = q_node.operands()[0];
    let div_node = func.node(div_val)?;
    if div_node.op != OpCode::MulF64 || div_node.operands().len() != 2 {
        return None;
    }
    let div_ops = div_node.operands();
    let (i2f_val, inv_c_val) = if func.const_value(div_ops[1]).is_some() {
        (div_ops[0], div_ops[1])
    } else if func.const_value(div_ops[0]).is_some() {
        (div_ops[1], div_ops[0])
    } else {
        return None;
    };
    let inv_f = match func.const_value(inv_c_val) {
        Some(ConstValue::F64(f)) if f > 0.0 => f,
        _ => return None,
    };
    // IEEE-754 reciprocal `1.0 / c` is exact ONLY when `c` is a power of two; non-power-of-two
    // reciprocals round (e.g. `49 - ((49 * (1/49))|0) * 49 == 49`), so reject them unconditionally.
    if !(c as u32).is_power_of_two() || inv_f.to_bits() != (1.0 / f64::from(c)).to_bits() {
        return None;
    }
    let i2f_node = func.node(i2f_val)?;
    if i2f_node.op != OpCode::I32ToF64 || i2f_node.operands().is_empty() {
        return None;
    }
    if i2f_node.operands()[0] != a || !is_known_non_negative(func, a) {
        return None;
    }
    Some(c)
}

pub(super) fn fold_modulo_sub_pattern(
    func: &mut IrFunction,
    block_id: BlockId,
    inst_id: ValueId,
    a: ValueId,
    b: ValueId,
) -> Option<ValueId> {
    let c = match_modulo_sub_divisor(func, a, b)?;
    let mask = func.get_or_create_const_i32(c - 1);
    let and_val = func.insert_inst_before(
        block_id,
        inst_id,
        PushableOp::BitAndI32,
        vec![a, mask],
        IrType::I32,
    );
    Some(and_val)
}

pub(super) fn fold_bitand_associative(
    func: &mut IrFunction,
    block_id: BlockId,
    inst_id: ValueId,
    ops: &[ValueId],
) -> Option<ValueId> {
    if ops.len() != 2 {
        return None;
    }
    // Absorption law: x & (x | y) => x, (x | y) & x => x
    let check_absorption = |func: &IrFunction, a: ValueId, b: ValueId| -> Option<ValueId> {
        if let Some(b_node) = func.node(b) {
            if b_node.op == OpCode::BitOrI32 && b_node.operands().len() == 2 {
                let b_ops = b_node.operands();
                if b_ops[0] == a || b_ops[1] == a {
                    return Some(a);
                }
            }
        }
        None
    };
    if let Some(res) = check_absorption(func, ops[0], ops[1]) {
        return Some(res);
    }
    if let Some(res) = check_absorption(func, ops[1], ops[0]) {
        return Some(res);
    }

    // (x & c1) & c2 => x & (c1 & c2)
    let (inner_val, c2) = match (func.const_value(ops[0]), func.const_value(ops[1])) {
        (None, Some(ConstValue::I32(c2))) => (ops[0], c2),
        (Some(ConstValue::I32(c2)), None) => (ops[1], c2),
        _ => return None,
    };
    let inner_node = func.node(inner_val)?;
    if inner_node.op == OpCode::BitAndI32 && inner_node.operands().len() == 2 {
        let inner_ops = inner_node.operands();
        let (x, c1) = match (func.const_value(inner_ops[0]), func.const_value(inner_ops[1])) {
            (None, Some(ConstValue::I32(c1))) => (inner_ops[0], c1),
            (Some(ConstValue::I32(c1)), None) => (inner_ops[1], c1),
            _ => return None,
        };
        let combined = c1 & c2;
        if combined == 0 {
            return Some(func.get_or_create_const_i32(0));
        }
        if combined == -1 {
            return Some(x);
        }
        if combined == c1 {
            return Some(inner_val);
        }
        let comb_const = func.get_or_create_const_i32(combined);
        let new_and = func.insert_inst_before(
            block_id,
            inst_id,
            PushableOp::BitAndI32,
            vec![x, comb_const],
            IrType::I32,
        );
        return Some(new_and);
    }
    None
}

pub(super) fn fold_bitor_associative(
    func: &mut IrFunction,
    block_id: BlockId,
    inst_id: ValueId,
    ops: &[ValueId],
) -> Option<ValueId> {
    if ops.len() != 2 {
        return None;
    }
    // Absorption law: x | (x & y) => x, (x & y) | x => x
    let check_absorption = |func: &IrFunction, a: ValueId, b: ValueId| -> Option<ValueId> {
        if let Some(b_node) = func.node(b) {
            if b_node.op == OpCode::BitAndI32 && b_node.operands().len() == 2 {
                let b_ops = b_node.operands();
                if b_ops[0] == a || b_ops[1] == a {
                    return Some(a);
                }
            }
        }
        None
    };
    if let Some(res) = check_absorption(func, ops[0], ops[1]) {
        return Some(res);
    }
    if let Some(res) = check_absorption(func, ops[1], ops[0]) {
        return Some(res);
    }

    // (x | c1) | c2 => x | (c1 | c2)
    let (inner_val, c2) = match (func.const_value(ops[0]), func.const_value(ops[1])) {
        (None, Some(ConstValue::I32(c2))) => (ops[0], c2),
        (Some(ConstValue::I32(c2)), None) => (ops[1], c2),
        _ => return None,
    };
    let inner_node = func.node(inner_val)?;
    if inner_node.op == OpCode::BitOrI32 && inner_node.operands().len() == 2 {
        let inner_ops = inner_node.operands();
        let (x, c1) = match (func.const_value(inner_ops[0]), func.const_value(inner_ops[1])) {
            (None, Some(ConstValue::I32(c1))) => (inner_ops[0], c1),
            (Some(ConstValue::I32(c1)), None) => (inner_ops[1], c1),
            _ => return None,
        };
        let combined = c1 | c2;
        if combined == -1 {
            return Some(func.get_or_create_const_i32(-1));
        }
        if combined == 0 {
            return Some(x);
        }
        if combined == c1 {
            return Some(inner_val);
        }
        let comb_const = func.get_or_create_const_i32(combined);
        let new_or = func.insert_inst_before(
            block_id,
            inst_id,
            PushableOp::BitOrI32,
            vec![x, comb_const],
            IrType::I32,
        );
        return Some(new_or);
    }
    None
}

pub(super) fn fold_bitxor_associative(
    func: &mut IrFunction,
    block_id: BlockId,
    inst_id: ValueId,
    ops: &[ValueId],
) -> Option<ValueId> {
    if ops.len() != 2 {
        return None;
    }
    // (x ^ c1) ^ c2 => x ^ (c1 ^ c2)
    let (inner_val, c2) = match (func.const_value(ops[0]), func.const_value(ops[1])) {
        (None, Some(ConstValue::I32(c2))) => (ops[0], c2),
        (Some(ConstValue::I32(c2)), None) => (ops[1], c2),
        _ => return None,
    };
    let inner_node = func.node(inner_val)?;
    if inner_node.op == OpCode::BitXorI32 && inner_node.operands().len() == 2 {
        let inner_ops = inner_node.operands();
        let (x, c1) = match (func.const_value(inner_ops[0]), func.const_value(inner_ops[1])) {
            (None, Some(ConstValue::I32(c1))) => (inner_ops[0], c1),
            (Some(ConstValue::I32(c1)), None) => (inner_ops[1], c1),
            _ => return None,
        };
        let combined = c1 ^ c2;
        if combined == 0 {
            return Some(x);
        }
        let comb_const = func.get_or_create_const_i32(combined);
        let new_xor = func.insert_inst_before(
            block_id,
            inst_id,
            PushableOp::BitXorI32,
            vec![x, comb_const],
            IrType::I32,
        );
        return Some(new_xor);
    }
    None
}

pub(super) fn fold_shift_associative(
    func: &mut IrFunction,
    block_id: BlockId,
    inst_id: ValueId,
    is_shl: bool,
    ops: &[ValueId],
) -> Option<ValueId> {
    if ops.len() != 2 {
        return None;
    }
    let Some(ConstValue::I32(c2)) = func.const_value(ops[1]) else {
        return None;
    };
    let target_op = if is_shl { OpCode::ShlI32 } else { OpCode::ShrI32 };
    let inner_node = func.node(ops[0])?;
    if inner_node.op == target_op && inner_node.operands().len() == 2 {
        let inner_ops = inner_node.operands();
        if let Some(ConstValue::I32(c1)) = func.const_value(inner_ops[1]) {
            let s1 = (c1 & 31) as u32;
            let s2 = (c2 & 31) as u32;
            let x = inner_ops[0];
            let push_op = if is_shl { PushableOp::ShlI32 } else { PushableOp::ShrI32 };
            if s1 + s2 >= 32 {
                if is_shl {
                    return Some(func.get_or_create_const_i32(0));
                } else {
                    let c31 = func.get_or_create_const_i32(31);
                    let new_shr = func.insert_inst_before(
                        block_id,
                        inst_id,
                        push_op,
                        vec![x, c31],
                        IrType::I32,
                    );
                    return Some(new_shr);
                }
            } else {
                let total_shift = func.get_or_create_const_i32((s1 + s2) as i32);
                let new_shift = func.insert_inst_before(
                    block_id,
                    inst_id,
                    push_op,
                    vec![x, total_shift],
                    IrType::I32,
                );
                return Some(new_shift);
            }
        }
    }
    None
}

pub(super) fn fold_mul_power_of_two(
    func: &mut IrFunction,
    block_id: BlockId,
    inst_id: ValueId,
    op: OpCode,
    ops: &[ValueId],
) -> Option<ValueId> {
    if ops.len() != 2 {
        return None;
    }
    let (x, c_val) = if let Some(ConstValue::I32(c)) = func.const_value(ops[1]) {
        (ops[0], c)
    } else if let Some(ConstValue::I32(c)) = func.const_value(ops[0]) {
        (ops[1], c)
    } else {
        return None;
    };

    if c_val > 1 && (c_val as u32).is_power_of_two() {
        let shift = c_val.trailing_zeros();
        if shift < 31 {
            if op == OpCode::MulI32 {
                let shift_const = func.get_or_create_const_i32(shift as i32);
                let shl = func.insert_inst_before(
                    block_id,
                    inst_id,
                    PushableOp::ShlI32,
                    vec![x, shift_const],
                    IrType::I32,
                );
                return Some(shl);
            } else if op == OpCode::MulI32Ovf && is_known_non_negative_depth(func, x, 0) {
                if let Some(ub) = get_known_upper_bound_depth(func, block_id, x, 0) {
                    if ub.checked_mul(i64::from(c_val)).is_some_and(|p| p <= i64::from(i32::MAX)) {
                        let shift_const = func.get_or_create_const_i32(shift as i32);
                        let shl = func.insert_inst_before(
                            block_id,
                            inst_id,
                            PushableOp::ShlI32,
                            vec![x, shift_const],
                            IrType::I32,
                        );
                        return Some(shl);
                    }
                }
            }
        }
    }
    None
}

mod scalar;
pub(super) use scalar::*;
