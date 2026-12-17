//! Constant and algebraic folding for scalar i32, bitwise, shift, and f64 instructions.

use super::*;

pub(in crate::jit::opt::cse) fn fold_mod_f64_power_of_two(
    func: &mut IrFunction,
    block_id: BlockId,
    inst_id: ValueId,
    ops: &[ValueId],
) -> Option<ValueId> {
    if ops.len() != 2 {
        return None;
    }
    if let Some(ConstValue::F64(b)) = func.const_value(ops[1]) {
        if (2.0..=MAX_POWER_OF_TWO_MOD_DIVISOR).contains(&b) && b.fract() == 0.0 {
            let b_int = b as i32;
            if b_int > 0 && (b_int as u32).is_power_of_two() {
                if let Some(dividend_node) = func.node(ops[0]) {
                    if dividend_node.op == OpCode::I32ToF64 && dividend_node.operands().len() == 1 {
                        let int_h = dividend_node.operands()[0];
                        if is_known_non_negative(func, int_h) {
                            let mask = func.get_or_create_const_i32(b_int - 1);
                            let and_val = func.insert_inst_before(
                                block_id,
                                inst_id,
                                PushableOp::BitAndI32,
                                vec![int_h, mask],
                                IrType::I32,
                            );
                            let res = func.insert_inst_before(
                                block_id,
                                inst_id,
                                PushableOp::I32ToF64,
                                vec![and_val],
                                IrType::F64,
                            );
                            return Some(res);
                        }
                    }
                }
            }
        }
    }
    None
}

pub(in crate::jit::opt::cse) fn fold_f64_to_int32_mul(
    func: &mut IrFunction,
    block_id: BlockId,
    inst_id: ValueId,
    inner_ops: &[ValueId],
) -> Option<ValueId> {
    let Some(ConstValue::F64(b)) = func.const_value(inner_ops[1]) else {
        return None;
    };
    if (2.0..=MAX_POWER_OF_TWO_MOD_DIVISOR).contains(&b) && b.fract() == 0.0 {
        let b_int = b as i32;
        if b_int > 0 && (b_int as u32).is_power_of_two() {
            let k = (b_int as u32).trailing_zeros() as i32;
            if (0..=31).contains(&k) {
                if let Some(dividend_node) = func.node(inner_ops[0]) {
                    if dividend_node.op == OpCode::I32ToF64 && dividend_node.operands().len() == 1 {
                        let int_x = dividend_node.operands()[0];
                        let shift_const = func.get_or_create_const_i32(k);
                        let shl_val = func.insert_inst_before(
                            block_id,
                            inst_id,
                            PushableOp::ShlI32,
                            vec![int_x, shift_const],
                            IrType::I32,
                        );
                        return Some(shl_val);
                    }
                }
            }
        }
    } else if b > 0.0 && b < 1.0 {
        let inv = 1.0 / b;
        if inv.fract() == 0.0 && (2.0..=MAX_POWER_OF_TWO_MOD_DIVISOR).contains(&inv) {
            let inv_int = inv as i32;
            if inv_int > 0 && (inv_int as u32).is_power_of_two() {
                let k = (inv_int as u32).trailing_zeros() as i32;
                if (0..=31).contains(&k) {
                    if let Some(dividend_node) = func.node(inner_ops[0]) {
                        if dividend_node.op == OpCode::I32ToF64
                            && dividend_node.operands().len() == 1
                        {
                            let int_x = dividend_node.operands()[0];
                            if is_known_non_negative_in_block(func, block_id, int_x) {
                                let shift_const = func.get_or_create_const_i32(k);
                                let shr_val = func.insert_inst_before(
                                    block_id,
                                    inst_id,
                                    PushableOp::ShrI32,
                                    vec![int_x, shift_const],
                                    IrType::I32,
                                );
                                return Some(shr_val);
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

pub(in crate::jit::opt::cse) fn fold_f64_to_int32_nested(
    func: &mut IrFunction,
    block_id: BlockId,
    inst_id: ValueId,
    ops: &[ValueId],
) -> Option<ValueId> {
    if ops.len() != 1 {
        return None;
    }
    let inner = func.node(ops[0])?.clone();
    let inner_ops = inner.operands();
    if inner.op == OpCode::I32ToF64 && inner_ops.len() == 1 {
        return Some(inner_ops[0]);
    }
    // F64ToInt32(NegF64(I32ToF64(x))) => SubI32(0, x)
    if inner.op == OpCode::NegF64 && inner_ops.len() == 1 {
        if let Some(neg_inner_node) = func.node(inner_ops[0]) {
            if neg_inner_node.op == OpCode::I32ToF64 && neg_inner_node.operands().len() == 1 {
                let x = neg_inner_node.operands()[0];
                let zero = func.get_or_create_const_i32(0);
                let sub_val = func.insert_inst_before(
                    block_id,
                    inst_id,
                    PushableOp::SubI32,
                    vec![zero, x],
                    IrType::I32,
                );
                return Some(sub_val);
            }
        }
    }
    // F64ToInt32(ModF64(I32ToF64(h), ConstF64(2^k))) => BitAndI32(h, 2^k - 1)
    if inner.op == OpCode::ModF64 && inner_ops.len() == 2 {
        if let Some(ConstValue::F64(b)) = func.const_value(inner_ops[1]) {
            if (2.0..=MAX_POWER_OF_TWO_MOD_DIVISOR).contains(&b) && b.fract() == 0.0 {
                let b_int = b as i32;
                if b_int > 0 && (b_int as u32).is_power_of_two() {
                    if let Some(dividend_node) = func.node(inner_ops[0]) {
                        if dividend_node.op == OpCode::I32ToF64
                            && dividend_node.operands().len() == 1
                        {
                            let int_h = dividend_node.operands()[0];
                            if is_known_non_negative_in_block(func, block_id, int_h) {
                                let mask = func.get_or_create_const_i32(b_int - 1);
                                let and_val = func.insert_inst_before(
                                    block_id,
                                    inst_id,
                                    PushableOp::BitAndI32,
                                    vec![int_h, mask],
                                    IrType::I32,
                                );
                                return Some(and_val);
                            }
                        }
                    }
                }
            }
        }
    }
    // F64ToInt32(DivF64(I32ToF64(x), ConstF64(2^k))) => ShrI32(x, k) when x >= 0
    if inner.op == OpCode::DivF64 && inner_ops.len() == 2 {
        if let Some(ConstValue::F64(b)) = func.const_value(inner_ops[1]) {
            if (2.0..=MAX_POWER_OF_TWO_MOD_DIVISOR).contains(&b) && b.fract() == 0.0 {
                let b_int = b as i32;
                if b_int > 0 && (b_int as u32).is_power_of_two() {
                    let k = (b_int as u32).trailing_zeros() as i32;
                    if let Some(dividend_node) = func.node(inner_ops[0]) {
                        if dividend_node.op == OpCode::I32ToF64
                            && dividend_node.operands().len() == 1
                        {
                            let int_x = dividend_node.operands()[0];
                            if is_known_non_negative_in_block(func, block_id, int_x) {
                                let shift_const = func.get_or_create_const_i32(k);
                                let shr_val = func.insert_inst_before(
                                    block_id,
                                    inst_id,
                                    PushableOp::ShrI32,
                                    vec![int_x, shift_const],
                                    IrType::I32,
                                );
                                return Some(shr_val);
                            }
                        }
                    }
                }
            }
        }
    }
    // F64ToInt32(MulF64(I32ToF64(x), ConstF64(2^k))) => ShlI32(x, k)
    if inner.op == OpCode::MulF64 && inner_ops.len() == 2 {
        return fold_f64_to_int32_mul(func, block_id, inst_id, inner_ops);
    }
    None
}

pub(in crate::jit::opt::cse) fn fold_i32_arith(
    func: &mut IrFunction,
    block_id: BlockId,
    inst_id: ValueId,
    op: OpCode,
    ops: &[ValueId],
) -> Option<ValueId> {
    if ops.len() != 2 {
        return None;
    }
    match op {
        OpCode::AddI32 | OpCode::AddI32Ovf => {
            if let Some(ConstValue::I32(0)) = func.const_value(ops[1]) {
                return Some(ops[0]);
            }
            if let Some(ConstValue::I32(0)) = func.const_value(ops[0]) {
                return Some(ops[1]);
            }
            if let (Some(ConstValue::I32(a)), Some(ConstValue::I32(b))) =
                (func.const_value(ops[0]), func.const_value(ops[1]))
            {
                if let Some(sum) = a.checked_add(b) {
                    return Some(func.get_or_create_const_i32(sum));
                }
            }
            fold_add_associative(func, block_id, inst_id, op, ops)
        }
        OpCode::SubI32 | OpCode::SubI32Ovf => {
            if ops[0] == ops[1] {
                return Some(func.get_or_create_const_i32(0));
            }
            if let Some(ConstValue::I32(0)) = func.const_value(ops[1]) {
                return Some(ops[0]);
            }
            if let Some(inner) = func.node(ops[0]) {
                let can_cancel_add = (op == OpCode::SubI32
                    && (inner.op == OpCode::AddI32 || inner.op == OpCode::AddI32Ovf))
                    || (op == OpCode::SubI32Ovf
                        && func.is_overflow_proven(inst_id)
                        && (inner.op == OpCode::AddI32Ovf
                            || (inner.op == OpCode::AddI32 && func.is_overflow_proven(ops[0]))));
                if can_cancel_add && inner.operands().len() == 2 {
                    if inner.operands()[1] == ops[1] {
                        return Some(inner.operands()[0]);
                    }
                    if inner.operands()[0] == ops[1] {
                        return Some(inner.operands()[1]);
                    }
                }
            }
            if let (Some(ConstValue::I32(a)), Some(ConstValue::I32(b))) =
                (func.const_value(ops[0]), func.const_value(ops[1]))
            {
                if let Some(diff) = a.checked_sub(b) {
                    return Some(func.get_or_create_const_i32(diff));
                }
            }
            if let Some(folded) = fold_sub_associative(func, block_id, inst_id, op, ops) {
                return Some(folded);
            }
            fold_modulo_sub_pattern(func, block_id, inst_id, ops[0], ops[1])
        }
        OpCode::MulI32 | OpCode::MulI32Ovf => {
            if let Some(ConstValue::I32(1)) = func.const_value(ops[1]) {
                return Some(ops[0]);
            }
            if let Some(ConstValue::I32(1)) = func.const_value(ops[0]) {
                return Some(ops[1]);
            }
            if let Some(ConstValue::I32(0)) = func.const_value(ops[1]) {
                if op == OpCode::MulI32 || is_known_non_negative_depth(func, ops[0], 0) {
                    return Some(ops[1]);
                }
            }
            if let Some(ConstValue::I32(0)) = func.const_value(ops[0]) {
                if op == OpCode::MulI32 || is_known_non_negative_depth(func, ops[1], 0) {
                    return Some(ops[0]);
                }
            }
            if let (Some(ConstValue::I32(a)), Some(ConstValue::I32(b))) =
                (func.const_value(ops[0]), func.const_value(ops[1]))
            {
                if let Some(prod) = a.checked_mul(b) {
                    return Some(func.get_or_create_const_i32(prod));
                }
            }
            fold_mul_power_of_two(func, block_id, inst_id, op, ops)
        }
        _ => None,
    }
}

pub(in crate::jit::opt::cse) fn fold_i32_shift(
    func: &mut IrFunction,
    block_id: BlockId,
    inst_id: ValueId,
    op: OpCode,
    ops: &[ValueId],
) -> Option<ValueId> {
    if ops.len() != 2 {
        return None;
    }
    match op {
        OpCode::ShlI32 | OpCode::ShrI32 => {
            let is_shl = op == OpCode::ShlI32;
            if let Some(ConstValue::I32(0)) = func.const_value(ops[1]) {
                return Some(ops[0]);
            }
            if let Some(ConstValue::I32(0)) = func.const_value(ops[0]) {
                return Some(ops[0]);
            }
            if let (Some(ConstValue::I32(a)), Some(ConstValue::I32(b))) =
                (func.const_value(ops[0]), func.const_value(ops[1]))
            {
                let shift = (b & 31) as u32;
                let res = if is_shl { a.wrapping_shl(shift) } else { a.wrapping_shr(shift) };
                return Some(func.get_or_create_const_i32(res));
            }
            fold_shift_associative(func, block_id, inst_id, is_shl, ops)
        }
        OpCode::UshrI32 => {
            if let (Some(ConstValue::I32(a)), Some(ConstValue::I32(b))) =
                (func.const_value(ops[0]), func.const_value(ops[1]))
            {
                let shift = (b & 31) as u32;
                let val = (a as u32).wrapping_shr(shift) as f64;
                return Some(func.get_or_create_const_f64(val));
            }
            None
        }
        _ => None,
    }
}

pub(in crate::jit::opt::cse) fn fold_i32_bitwise(
    func: &mut IrFunction,
    block_id: BlockId,
    inst_id: ValueId,
    op: OpCode,
    ops: &[ValueId],
) -> Option<ValueId> {
    if ops.len() != 2 {
        return None;
    }
    match op {
        OpCode::BitAndI32 => {
            if ops[0] == ops[1] {
                return Some(ops[0]);
            }
            if let Some(ConstValue::I32(0)) = func.const_value(ops[1]) {
                return Some(ops[1]);
            }
            if let Some(ConstValue::I32(0)) = func.const_value(ops[0]) {
                return Some(ops[0]);
            }
            if let Some(ConstValue::I32(-1)) = func.const_value(ops[1]) {
                return Some(ops[0]);
            }
            if let Some(ConstValue::I32(-1)) = func.const_value(ops[0]) {
                return Some(ops[1]);
            }
            if let (Some(ConstValue::I32(a)), Some(ConstValue::I32(b))) =
                (func.const_value(ops[0]), func.const_value(ops[1]))
            {
                return Some(func.get_or_create_const_i32(a & b));
            }
            fold_bitand_associative(func, block_id, inst_id, ops)
        }
        OpCode::BitOrI32 => {
            if ops[0] == ops[1] {
                return Some(ops[0]);
            }
            if let Some(ConstValue::I32(0)) = func.const_value(ops[1]) {
                return Some(ops[0]);
            }
            if let Some(ConstValue::I32(0)) = func.const_value(ops[0]) {
                return Some(ops[1]);
            }
            if let Some(ConstValue::I32(-1)) = func.const_value(ops[1]) {
                return Some(ops[1]);
            }
            if let Some(ConstValue::I32(-1)) = func.const_value(ops[0]) {
                return Some(ops[0]);
            }
            if let (Some(ConstValue::I32(a)), Some(ConstValue::I32(b))) =
                (func.const_value(ops[0]), func.const_value(ops[1]))
            {
                return Some(func.get_or_create_const_i32(a | b));
            }
            fold_bitor_associative(func, block_id, inst_id, ops)
        }
        OpCode::BitXorI32 => {
            if ops[0] == ops[1] {
                return Some(func.get_or_create_const_i32(0));
            }
            if let Some(ConstValue::I32(0)) = func.const_value(ops[1]) {
                return Some(ops[0]);
            }
            if let Some(ConstValue::I32(0)) = func.const_value(ops[0]) {
                return Some(ops[1]);
            }
            if let Some(inner) = func.node(ops[0]) {
                if inner.op == OpCode::BitXorI32 && inner.operands().len() == 2 {
                    if inner.operands()[1] == ops[1] {
                        return Some(inner.operands()[0]);
                    }
                    if inner.operands()[0] == ops[1] {
                        return Some(inner.operands()[1]);
                    }
                }
            }
            if let (Some(ConstValue::I32(a)), Some(ConstValue::I32(b))) =
                (func.const_value(ops[0]), func.const_value(ops[1]))
            {
                return Some(func.get_or_create_const_i32(a ^ b));
            }
            fold_bitxor_associative(func, block_id, inst_id, ops)
        }
        _ => None,
    }
}

pub(in crate::jit::opt::cse) fn fold_mul_f64(
    func: &mut IrFunction,
    block_id: BlockId,
    inst_id: ValueId,
    ops: &[ValueId],
) -> Option<ValueId> {
    if let (Some(ConstValue::F64(a)), Some(ConstValue::F64(b))) =
        (func.const_value(ops[0]), func.const_value(ops[1]))
    {
        return Some(func.get_or_create_const_f64(a * b));
    }
    if func.const_value(ops[1]) == Some(ConstValue::F64(1.0)) {
        return Some(ops[0]);
    }
    if func.const_value(ops[0]) == Some(ConstValue::F64(1.0)) {
        return Some(ops[1]);
    }
    // 2.0 * x === x + x bit-for-bit across all IEEE-754 values (including -0.0, ±Inf, NaN).
    if func.const_value(ops[1]) == Some(ConstValue::F64(2.0)) {
        return Some(func.insert_inst_before(
            block_id,
            inst_id,
            PushableOp::AddF64,
            vec![ops[0], ops[0]],
            IrType::F64,
        ));
    }
    if func.const_value(ops[0]) == Some(ConstValue::F64(2.0)) {
        return Some(func.insert_inst_before(
            block_id,
            inst_id,
            PushableOp::AddF64,
            vec![ops[1], ops[1]],
            IrType::F64,
        ));
    }
    None
}

pub(in crate::jit::opt::cse) fn fold_f64_arith(
    func: &mut IrFunction,
    block_id: BlockId,
    inst_id: ValueId,
    op: OpCode,
    ops: &[ValueId],
) -> Option<ValueId> {
    if ops.len() != 2 {
        return None;
    }
    match op {
        OpCode::AddF64 => {
            if let (Some(ConstValue::F64(a)), Some(ConstValue::F64(b))) =
                (func.const_value(ops[0]), func.const_value(ops[1]))
            {
                return Some(func.get_or_create_const_f64(a + b));
            }
            // Only -0.0 is the IEEE-754 additive identity ((-0.0) + (+0.0) === +0.0).
            if matches!(func.const_value(ops[1]), Some(ConstValue::F64(f)) if f.to_bits() == (-0.0f64).to_bits())
            {
                return Some(ops[0]);
            }
            if matches!(func.const_value(ops[0]), Some(ConstValue::F64(f)) if f.to_bits() == (-0.0f64).to_bits())
            {
                return Some(ops[1]);
            }
            super::fold_misc::try_fold_exact_int_add_sub_f64(func, block_id, inst_id, op, ops)
        }
        OpCode::SubF64 => {
            if let (Some(ConstValue::F64(a)), Some(ConstValue::F64(b))) =
                (func.const_value(ops[0]), func.const_value(ops[1]))
            {
                return Some(func.get_or_create_const_f64(a - b));
            }
            // Only subtracting +0.0 (not -0.0) is the IEEE-754 identity ((-0.0) - (+0.0) === -0.0).
            if matches!(func.const_value(ops[1]), Some(ConstValue::F64(f)) if f.to_bits() == 0.0f64.to_bits())
            {
                return Some(ops[0]);
            }
            super::fold_misc::try_fold_exact_int_add_sub_f64(func, block_id, inst_id, op, ops)
        }
        OpCode::MulF64 => fold_mul_f64(func, block_id, inst_id, ops),
        OpCode::DivF64 => {
            if let (Some(ConstValue::F64(a)), Some(ConstValue::F64(b))) =
                (func.const_value(ops[0]), func.const_value(ops[1]))
            {
                if b != 0.0 && !a.is_nan() && !b.is_nan() {
                    return Some(func.get_or_create_const_f64(a / b));
                }
            }
            // x / 1.0 => x (safe: dividing by 1.0 is identity).
            if func.const_value(ops[1]) == Some(ConstValue::F64(1.0)) {
                return Some(ops[0]);
            }
            if let Some(ConstValue::F64(b)) = func.const_value(ops[1]) {
                if (2.0..=MAX_POWER_OF_TWO_MOD_DIVISOR).contains(&b) && b.fract() == 0.0 {
                    let b_int = b as i32;
                    if b_int > 0 && (b_int as u32).is_power_of_two() {
                        let recip = func.get_or_create_const_f64(1.0 / b);
                        let mul_val = func.insert_inst_before(
                            block_id,
                            inst_id,
                            PushableOp::MulF64,
                            vec![ops[0], recip],
                            IrType::F64,
                        );
                        return Some(mul_val);
                    }
                }
            }
            None
        }
        OpCode::ModF64 => {
            if let (Some(ConstValue::F64(a)), Some(ConstValue::F64(b))) =
                (func.const_value(ops[0]), func.const_value(ops[1]))
            {
                if b != 0.0 && !a.is_nan() && !b.is_nan() {
                    return Some(func.get_or_create_const_f64(a % b));
                }
            }
            fold_mod_f64_power_of_two(func, block_id, inst_id, ops)
        }
        _ => None,
    }
}

pub(in crate::jit::opt::cse) fn fold_math_f64(
    func: &mut IrFunction,
    op: OpCode,
    ops: &[ValueId],
) -> Option<ValueId> {
    match op {
        OpCode::MathUnaryF64 if ops.len() == 2 => {
            if let (Some(ConstValue::I32(kind)), Some(ConstValue::F64(x))) =
                (func.const_value(ops[0]), func.const_value(ops[1]))
            {
                return Some(
                    func.get_or_create_const_f64(crate::value::boajit_rt_math_unary(kind, x)),
                );
            }
            None
        }
        OpCode::MathBinaryF64 if ops.len() == 3 => {
            if let (
                Some(ConstValue::I32(kind)),
                Some(ConstValue::F64(a)),
                Some(ConstValue::F64(b)),
            ) = (func.const_value(ops[0]), func.const_value(ops[1]), func.const_value(ops[2]))
            {
                return Some(
                    func.get_or_create_const_f64(crate::value::boajit_rt_math_binary(kind, a, b)),
                );
            }
            None
        }
        _ => None,
    }
}
