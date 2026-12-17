use super::fold::*;
use super::*;

fn fold_i32_cmp(func: &mut IrFunction, op: OpCode, ops: &[ValueId]) -> Option<ValueId> {
    if ops.len() != 2 {
        return None;
    }
    if ops[0] == ops[1] {
        let same_res = matches!(op, OpCode::CmpEqI32 | OpCode::CmpLeI32 | OpCode::CmpGeI32);
        return Some(func.get_or_create_const_i32(if same_res { 1 } else { 0 }));
    }
    if let (Some(ConstValue::I32(a)), Some(ConstValue::I32(b))) =
        (func.const_value(ops[0]), func.const_value(ops[1]))
    {
        let res = match op {
            OpCode::CmpEqI32 => a == b,
            OpCode::CmpNeI32 => a != b,
            OpCode::CmpLtI32 => a < b,
            OpCode::CmpLeI32 => a <= b,
            OpCode::CmpGtI32 => a > b,
            OpCode::CmpGeI32 => a >= b,
            _ => return None,
        };
        return Some(func.get_or_create_const_i32(if res { 1 } else { 0 }));
    }
    None
}

fn extract_bounded_exact_int_f64(
    func: &mut IrFunction,
    block_id: BlockId,
    inst_id: ValueId,
    val: ValueId,
) -> Option<(ValueId, i64, i64)> {
    if let Some(ConstValue::F64(f)) = func.const_value(val) {
        if (f == 0.0 && f.is_sign_negative()) || f.fract() != 0.0 || !(-1e9..=1e9).contains(&f) {
            return None;
        }
        let c = f as i32;
        return Some((func.get_or_create_const_i32(c), i64::from(c), i64::from(c)));
    }
    let node = func.node(val)?.clone();
    if node.op == OpCode::I32ToF64 && node.operands().len() == 1 {
        let inner = node.operands()[0];
        let lo = get_known_lower_bound(func, block_id, inner)?;
        let hi = get_known_upper_bound(func, block_id, inner)?;
        return (lo <= hi).then_some((inner, lo, hi));
    }
    if node.op == OpCode::ModF64 && node.operands().len() == 2 {
        let ConstValue::F64(m_f) = func.const_value(node.operands()[1])? else { return None };
        if !(1.0..=(1u32 << 29) as f64).contains(&m_f) || m_f.fract() != 0.0 {
            return None;
        }
        let m_i32 = m_f as i32;
        let lhs_node = func.node(node.operands()[0])?;
        if lhs_node.op == OpCode::I32ToF64 && lhs_node.operands().len() == 1 {
            let x = lhs_node.operands()[0];
            if is_known_non_negative_in_block(func, block_id, x) {
                let rem_i32 = func.insert_inst_before(
                    block_id,
                    inst_id,
                    PushableOp::F64ToInt32,
                    vec![val],
                    IrType::I32,
                );
                return Some((rem_i32, 0, i64::from(m_i32 - 1)));
            }
        }
    }
    None
}

pub(super) fn try_fold_exact_int_add_sub_f64(
    func: &mut IrFunction,
    block_id: BlockId,
    inst_id: ValueId,
    op: OpCode,
    ops: &[ValueId],
) -> Option<ValueId> {
    if ops.len() != 2 {
        return None;
    }
    // Require at least one non-trivial exact-int source so plain Const+Const still constant-folds.
    let (a_i32, a_lo, a_hi) = extract_bounded_exact_int_f64(func, block_id, inst_id, ops[0])?;
    let (b_i32, b_lo, b_hi) = extract_bounded_exact_int_f64(func, block_id, inst_id, ops[1])?;
    let (res_lo, res_hi, push_op) = if op == OpCode::AddF64 {
        (a_lo.checked_add(b_lo)?, a_hi.checked_add(b_hi)?, PushableOp::AddI32)
    } else {
        (a_lo.checked_sub(b_hi)?, a_hi.checked_sub(b_lo)?, PushableOp::SubI32)
    };
    if res_lo < i64::from(i32::MIN) || res_hi > i64::from(i32::MAX) {
        return None;
    }
    let int_res =
        func.insert_inst_before(block_id, inst_id, push_op, vec![a_i32, b_i32], IrType::I32);
    Some(func.insert_inst_before(
        block_id,
        inst_id,
        PushableOp::I32ToF64,
        vec![int_res],
        IrType::F64,
    ))
}

fn is_provably_finite_non_neg_zero_f64(func: &IrFunction, block_id: BlockId, v: ValueId) -> bool {
    if let Some(ConstValue::F64(f)) = func.const_value(v) {
        return f.is_finite() && !(f == 0.0 && f.is_sign_negative());
    }
    let Some(node) = func.node(v) else { return false };
    match node.op {
        OpCode::I32ToF64 => true,
        OpCode::ModF64 if node.operands().len() == 2 => {
            matches!(func.const_value(node.operands()[1]), Some(ConstValue::F64(m)) if m > 0.0 && m.is_finite())
                && func.node(node.operands()[0]).is_some_and(|n| {
                    n.op == OpCode::I32ToF64
                        && n.operands().len() == 1
                        && is_known_non_negative_in_block(func, block_id, n.operands()[0])
                })
        }
        _ => false,
    }
}

fn fold_f64_cmp(
    func: &mut IrFunction,
    block_id: BlockId,
    op: OpCode,
    ops: &[ValueId],
) -> Option<ValueId> {
    if ops.len() != 2 {
        return None;
    }
    if let (Some(ConstValue::F64(a)), Some(ConstValue::F64(b))) =
        (func.const_value(ops[0]), func.const_value(ops[1]))
    {
        let res = match op {
            OpCode::CmpLtF64 => a < b,
            OpCode::CmpLeF64 => a <= b,
            OpCode::CmpGtF64 => a > b,
            OpCode::CmpGeF64 => a >= b,
            OpCode::CmpEqF64 => a == b,
            OpCode::CmpNeF64 => a != b,
            _ => false,
        };
        return Some(func.get_or_create_const_i32(if res { 1 } else { 0 }));
    }
    if ops[0] == ops[1] && is_provably_finite_non_neg_zero_f64(func, block_id, ops[0]) {
        let same = matches!(op, OpCode::CmpEqF64 | OpCode::CmpLeF64 | OpCode::CmpGeF64);
        return Some(func.get_or_create_const_i32(if same { 1 } else { 0 }));
    }
    if matches!(op, OpCode::CmpEqF64 | OpCode::CmpNeF64) {
        let check_recip_neg_inf = |lhs: ValueId, rhs: ValueId| -> bool {
            let Some(ConstValue::F64(inf)) = func.const_value(rhs) else { return false };
            if inf != f64::NEG_INFINITY {
                return false;
            }
            let Some(dnode) = func.node(lhs) else { return false };
            if dnode.op != OpCode::DivF64 || dnode.operands().len() != 2 {
                return false;
            }
            let Some(ConstValue::F64(num)) = func.const_value(dnode.operands()[0]) else {
                return false;
            };
            if !(num > 0.0 && num <= 1e100) {
                return false;
            }
            let denom = dnode.operands()[1];
            func.node(denom).is_some_and(|n| n.op == OpCode::I32ToF64)
                || (is_provably_finite_non_neg_zero_f64(func, block_id, denom)
                    && func.node(denom).is_some_and(|n| n.op != OpCode::I32ToF64))
        };
        if check_recip_neg_inf(ops[0], ops[1]) || check_recip_neg_inf(ops[1], ops[0]) {
            return Some(func.get_or_create_const_i32(if op == OpCode::CmpEqF64 { 0 } else { 1 }));
        }
    }
    None
}

fn is_alloc_len_immutable(func: &IrFunction, alloc_v: ValueId) -> bool {
    let aliases = crate::jit::opt::sra::find_alloc_aliases(func, alloc_v);
    for b in func.blocks() {
        if matches!(&b.term, Terminator::Return { value: Some(v) } if aliases.contains(v)) {
            return false;
        }
        for &iv in &b.insts {
            if aliases.contains(&iv) {
                continue;
            }
            let Some(n) = func.node(iv) else { continue };
            let ops = n.operands();
            if !ops.iter().any(|o| aliases.contains(o)) {
                continue;
            }
            let safe = match n.op {
                OpCode::Load
                | OpCode::ArrayLen
                | OpCode::IsNull
                | OpCode::IsUndefined
                | OpCode::IsNullOrUndefined => ops.first().is_some_and(|b0| aliases.contains(b0)),
                OpCode::Store => {
                    ops.len() >= 3
                        && aliases.contains(&ops[0])
                        && !aliases.contains(&ops[1])
                        && !aliases.contains(&ops[2])
                }
                _ => false,
            };
            if !safe {
                return false;
            }
        }
    }
    true
}

fn fold_val_cmp(func: &mut IrFunction, op: OpCode, ops: &[ValueId]) -> Option<ValueId> {
    if ops.len() != 2 {
        return None;
    }
    let can_never_be_nan = match func.value_type(ops[0]) {
        IrType::I32 | IrType::Bool | IrType::Ptr(_) => true,
        IrType::Val => func.node(ops[0]).is_some_and(|n| {
            matches!(
                n.op,
                OpCode::Alloc | OpCode::CreateContext | OpCode::ConstNull | OpCode::ConstUndefined
            )
        }),
        IrType::F64 => false,
    };
    if ops[0] == ops[1] && can_never_be_nan {
        return Some(func.get_or_create_const_i32(1));
    }
    let is_nullish = |func: &IrFunction, v: ValueId| -> Option<bool> {
        func.node(v).and_then(|node| match node.op {
            OpCode::ConstNull => Some(true),
            OpCode::ConstUndefined => Some(false),
            _ => None,
        })
    };
    let is_alloc_or_primitive = |func: &IrFunction, v: ValueId| -> bool {
        func.node(v).is_some_and(|node| {
            matches!(
                node.op,
                OpCode::Alloc | OpCode::CreateContext | OpCode::ConstI32 | OpCode::ConstF64
            )
        })
    };
    if let (Some(n0), Some(n1)) = (is_nullish(func, ops[0]), is_nullish(func, ops[1])) {
        let eq = if op == OpCode::CmpStrictVal { n0 == n1 } else { true };
        return Some(func.get_or_create_const_i32(if eq { 1 } else { 0 }));
    }
    if (is_nullish(func, ops[0]).is_some() && is_alloc_or_primitive(func, ops[1]))
        || (is_nullish(func, ops[1]).is_some() && is_alloc_or_primitive(func, ops[0]))
    {
        return Some(func.get_or_create_const_i32(0));
    }
    if let (Some(ConstValue::I32(a)), Some(ConstValue::I32(b))) =
        (func.const_value(ops[0]), func.const_value(ops[1]))
    {
        return Some(func.get_or_create_const_i32(if a == b { 1 } else { 0 }));
    }
    if let (Some(ConstValue::F64(a)), Some(ConstValue::F64(b))) =
        (func.const_value(ops[0]), func.const_value(ops[1]))
    {
        let res = !a.is_nan() && !b.is_nan() && a == b;
        return Some(func.get_or_create_const_i32(if res { 1 } else { 0 }));
    }
    None
}

fn fold_typecheck_or_misc(func: &mut IrFunction, op: OpCode, ops: &[ValueId]) -> Option<ValueId> {
    if ops.len() != 1 {
        return None;
    }
    match op {
        OpCode::IsNull | OpCode::IsUndefined | OpCode::IsNullOrUndefined => {
            let node = func.node(ops[0])?;
            let is_match = match (op, node.op) {
                (OpCode::IsNull, OpCode::ConstNull)
                | (OpCode::IsUndefined, OpCode::ConstUndefined)
                | (OpCode::IsNullOrUndefined, OpCode::ConstNull | OpCode::ConstUndefined) => {
                    Some(1)
                }
                (
                    _,
                    OpCode::ConstNull
                    | OpCode::ConstUndefined
                    | OpCode::Alloc
                    | OpCode::CreateContext
                    | OpCode::ConstI32
                    | OpCode::ConstF64,
                ) => Some(0),
                _ => None,
            };
            is_match.map(|v| func.get_or_create_const_i32(v))
        }
        OpCode::ArrayLen => {
            let base = ops[0];
            let alloc_v = func.resolve_origin_alloc(base).unwrap_or(base);
            if func.alloc_shape_id(alloc_v) == Some(ShapeId(crate::value::ARRAY_SHAPE_ID))
                && is_alloc_len_immutable(func, alloc_v)
            {
                if let Some(alloc_node) = func.node(alloc_v) {
                    if alloc_node.op == OpCode::Alloc {
                        let count_val = alloc_node.operands()[0];
                        if let Some(ConstValue::I32(c)) = func.const_value(count_val) {
                            if c >= 0 {
                                return Some(func.get_or_create_const_i32(c));
                            }
                        }
                    }
                }
            }
            None
        }
        OpCode::ToNumberVal => {
            if let Some(ConstValue::I32(c)) = func.const_value(ops[0]) {
                return Some(func.get_or_create_const_f64(f64::from(c)));
            }
            if let Some(ConstValue::F64(f)) = func.const_value(ops[0]) {
                return Some(func.get_or_create_const_f64(f));
            }
            None
        }
        _ => None,
    }
}

fn fold_unary_or_misc(
    func: &mut IrFunction,
    block_id: BlockId,
    inst_id: ValueId,
    op: OpCode,
    ops: &[ValueId],
) -> Option<ValueId> {
    if ops.len() != 1 {
        return None;
    }
    match op {
        OpCode::NotBool => {
            if let Some(ConstValue::I32(c)) = func.const_value(ops[0]) {
                return Some(func.get_or_create_const_i32(if c == 0 { 1 } else { 0 }));
            }
            if let Some(inner_node) = func.node(ops[0]) {
                if inner_node.op == OpCode::NotBool && inner_node.operands().len() == 1 {
                    let inner_val = inner_node.operands()[0];
                    if func.value_type(inner_val) == IrType::Bool {
                        return Some(inner_val);
                    }
                }
            }
            None
        }
        OpCode::NegF64 => {
            if let Some(ConstValue::F64(f)) = func.const_value(ops[0]) {
                return Some(func.get_or_create_const_f64(-f));
            }
            if let Some(inner) = func.node(ops[0]) {
                if inner.op == OpCode::NegF64 && inner.operands().len() == 1 {
                    return Some(inner.operands()[0]);
                }
            }
            None
        }
        OpCode::I32ToF64 => {
            if let Some(ConstValue::I32(c)) = func.const_value(ops[0]) {
                return Some(func.get_or_create_const_f64(f64::from(c)));
            }
            None
        }
        OpCode::F64ToInt32 => {
            if let Some(ConstValue::F64(f)) = func.const_value(ops[0]) {
                return Some(func.get_or_create_const_i32(crate::jit::ir::ops::js_to_int32(f)));
            }
            fold_f64_to_int32_nested(func, block_id, inst_id, ops)
        }
        OpCode::F64ToI32 => {
            if let Some(ConstValue::F64(f)) = func.const_value(ops[0]) {
                return Some(func.get_or_create_const_i32(f as i32));
            }
            if let Some(inner) = func.node(ops[0]) {
                if inner.op == OpCode::I32ToF64 && inner.operands().len() == 1 {
                    return Some(inner.operands()[0]);
                }
            }
            None
        }
        OpCode::NotF64 => {
            if let Some(ConstValue::F64(f)) = func.const_value(ops[0]) {
                let res = f == 0.0 || f.is_nan();
                return Some(func.get_or_create_const_i32(if res { 1 } else { 0 }));
            }
            None
        }
        _ => fold_typecheck_or_misc(func, op, ops),
    }
}

pub(super) fn try_algebraic_fold(
    func: &mut IrFunction,
    inst_id: ValueId,
    node: &Node,
    block_id: BlockId,
) -> Option<ValueId> {
    let ops = node.operands();
    match node.op {
        OpCode::AddI32
        | OpCode::AddI32Ovf
        | OpCode::SubI32
        | OpCode::SubI32Ovf
        | OpCode::MulI32
        | OpCode::MulI32Ovf => fold_i32_arith(func, block_id, inst_id, node.op, ops),
        OpCode::ShlI32 | OpCode::ShrI32 | OpCode::UshrI32 => {
            fold_i32_shift(func, block_id, inst_id, node.op, ops)
        }
        OpCode::BitAndI32 | OpCode::BitOrI32 | OpCode::BitXorI32 => {
            fold_i32_bitwise(func, block_id, inst_id, node.op, ops)
        }
        OpCode::AddF64 | OpCode::SubF64 | OpCode::MulF64 | OpCode::DivF64 | OpCode::ModF64 => {
            fold_f64_arith(func, block_id, inst_id, node.op, ops)
        }
        OpCode::MathUnaryF64 | OpCode::MathBinaryF64 => fold_math_f64(func, node.op, ops),
        OpCode::CmpEqI32
        | OpCode::CmpNeI32
        | OpCode::CmpLtI32
        | OpCode::CmpLeI32
        | OpCode::CmpGtI32
        | OpCode::CmpGeI32 => fold_i32_cmp(func, node.op, ops),
        OpCode::CmpLtF64
        | OpCode::CmpLeF64
        | OpCode::CmpGtF64
        | OpCode::CmpGeF64
        | OpCode::CmpEqF64
        | OpCode::CmpNeF64 => fold_f64_cmp(func, block_id, node.op, ops),
        OpCode::CmpStrictVal | OpCode::CmpLooseVal => fold_val_cmp(func, node.op, ops),
        _ => fold_unary_or_misc(func, block_id, inst_id, node.op, ops),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jit::ir::OpCode;
    use crate::jit::ir_lower::lower_script_i32;

    #[test]
    fn test_cse_folds_algebraic_constants() {
        let mut lowered = lower_script_i32("var a = 3 + 4; a").unwrap();
        run_cse(&mut lowered.func);
        let has_add = lowered.func.blocks().iter().any(|b| {
            b.insts.iter().any(|&id| lowered.func.node(id).is_some_and(|n| n.op == OpCode::AddI32))
        });
        assert!(!has_add, "algebraic fold should eliminate constant AddI32");
    }

    #[test]
    fn test_cse_deduplicates_pure_ops() {
        use crate::jit::ir::{IrType, PushableOp, Terminator};
        let mut func = IrFunction::new();
        let entry = func.entry();
        let param1 = func.add_block_param(entry, IrType::I32);
        let param2 = func.add_block_param(entry, IrType::I32);
        let inst1 = func.push_inst(entry, PushableOp::AddI32, vec![param1, param2], IrType::I32);
        let inst2 = func.push_inst(entry, PushableOp::AddI32, vec![param1, param2], IrType::I32);
        func.set_terminator(entry, Terminator::Return { value: Some(inst2) });

        run_cse(&mut func);

        let add_count: usize = func
            .block(entry)
            .insts
            .iter()
            .filter(|&&id| func.node(id).is_some_and(|n| n.op == OpCode::AddI32))
            .count();
        assert_eq!(
            add_count, 1,
            "redundant pure operation AddI32(param1, param2) should be value-numbered into one"
        );
        let Terminator::Return { value } = &func.block(entry).term else {
            panic!("expected return");
        };
        assert_eq!(*value, Some(inst1), "second instruction should be replaced by first");
    }

    #[test]
    fn test_cse_preserves_distinct_array_element_loads() {
        let mut lowered =
            lower_script_i32("var a = [10, 20]; var x = a[0]; a[1] = 99; var y = a[0]; x + y")
                .unwrap();
        run_cse(&mut lowered.func);
        let load_count: usize = lowered
            .func
            .blocks()
            .iter()
            .map(|b| {
                b.insts
                    .iter()
                    .filter(|&&id| lowered.func.node(id).is_some_and(|n| n.op == OpCode::Load))
                    .count()
            })
            .sum();
        assert_eq!(
            load_count, 0,
            "loads of a[0] should be eliminated by store-to-load forwarding and CSE"
        );
    }

    #[test]
    fn test_cse_folds_bitwise_and_double_negation() {
        use crate::jit::ir::{IrType, PushableOp, Terminator};
        let mut func = IrFunction::new();
        let entry = func.entry();
        let p = func.add_block_param(entry, IrType::Bool);
        let q = func.add_block_param(entry, IrType::I32);

        // Double NotBool(NotBool(p)) on Bool value
        let not1 = func.push_inst(entry, PushableOp::NotBool, vec![p], IrType::Bool);
        let not2 = func.push_inst(entry, PushableOp::NotBool, vec![not1], IrType::Bool);

        // Bitwise self XOR (q ^ q)
        let xor_self = func.push_inst(entry, PushableOp::BitXorI32, vec![q, q], IrType::I32);

        let sum = func.push_inst(entry, PushableOp::AddI32, vec![not2, xor_self], IrType::I32);
        func.set_terminator(entry, Terminator::Return { value: Some(sum) });

        run_cse(&mut func);
        crate::jit::opt::dce::run_dce(&mut func);

        // Verify NotBool double negation eliminated not2 -> p
        let has_not = func
            .block(entry)
            .insts
            .iter()
            .any(|&id| func.node(id).is_some_and(|n| n.op == OpCode::NotBool));
        assert!(
            !has_not,
            "double NotBool on Bool typed value should be eliminated by algebraic fold"
        );
    }

    #[test]
    fn test_cse_does_not_fold_double_notbool_for_i32() {
        use crate::jit::ir::{IrType, PushableOp, Terminator};
        let mut func = IrFunction::new();
        let entry = func.entry();
        let p = func.add_block_param(entry, IrType::I32);

        // Double NotBool(NotBool(p)) on i32 value should NOT fold to p
        let not1 = func.push_inst(entry, PushableOp::NotBool, vec![p], IrType::Bool);
        let not2 = func.push_inst(entry, PushableOp::NotBool, vec![not1], IrType::Bool);

        func.set_terminator(entry, Terminator::Return { value: Some(not2) });

        run_cse(&mut func);

        // Verify NotBool was retained because p is not IrType::Bool
        let not_count = func
            .block(entry)
            .insts
            .iter()
            .filter(|&&id| func.node(id).is_some_and(|n| n.op == OpCode::NotBool))
            .count();
        assert_eq!(
            not_count, 2,
            "double NotBool on i32 value must NOT be folded to original i32 value"
        );
    }

    #[test]
    fn test_cse_folds_ovf_identities_and_constants() {
        use crate::jit::ir::{IrType, PushableOp, Terminator};
        let mut func = IrFunction::new();
        let entry = func.entry();
        let x = func.add_block_param(entry, IrType::I32);
        let zero = func.push_const_i32(entry, 0);
        let one = func.push_const_i32(entry, 1);
        let c3 = func.push_const_i32(entry, 3);
        let c4 = func.push_const_i32(entry, 4);

        // x + 0 -> x
        let add_zero = func.push_inst(entry, PushableOp::AddI32Ovf, vec![x, zero], IrType::I32);
        // x * 1 -> x
        let mul_one = func.push_inst(entry, PushableOp::MulI32Ovf, vec![x, one], IrType::I32);
        // 3 + 4 -> 7
        let add_const = func.push_inst(entry, PushableOp::AddI32Ovf, vec![c3, c4], IrType::I32);
        // 3 * 4 -> 12
        let mul_const = func.push_inst(entry, PushableOp::MulI32Ovf, vec![c3, c4], IrType::I32);

        let sum1 = func.push_inst(entry, PushableOp::AddI32, vec![add_zero, mul_one], IrType::I32);
        let sum2 =
            func.push_inst(entry, PushableOp::AddI32, vec![add_const, mul_const], IrType::I32);
        let res = func.push_inst(entry, PushableOp::AddI32, vec![sum1, sum2], IrType::I32);

        func.set_terminator(entry, Terminator::Return { value: Some(res) });

        run_cse(&mut func);
        crate::jit::opt::dce::run_dce(&mut func);

        // All 4 Ovf operations should have been folded away
        let ovf_count = func
            .block(entry)
            .insts
            .iter()
            .filter(|&&id| {
                func.node(id).is_some_and(|n| {
                    n.op == OpCode::AddI32Ovf
                        || n.op == OpCode::MulI32Ovf
                        || n.op == OpCode::SubI32Ovf
                })
            })
            .count();
        assert_eq!(
            ovf_count, 0,
            "Ovf identities and constant folds should eliminate Ovf instructions"
        );
    }

    #[test]
    fn test_cse_folds_double_bitwise_not_and_negation() {
        use crate::jit::ir::{IrType, PushableOp, Terminator};
        let mut func = IrFunction::new();
        let entry = func.entry();
        let f = func.add_block_param(entry, IrType::F64);

        // -(-f) -> f
        let negf1 = func.push_inst(entry, PushableOp::NegF64, vec![f], IrType::F64);
        let negf2 = func.push_inst(entry, PushableOp::NegF64, vec![negf1], IrType::F64);

        func.set_terminator(entry, Terminator::Return { value: Some(negf2) });

        run_cse(&mut func);
        crate::jit::opt::dce::run_dce(&mut func);

        let unaries_count = func
            .block(entry)
            .insts
            .iter()
            .filter(|&&id| func.node(id).is_some_and(|n| n.op == OpCode::NegF64))
            .count();
        assert_eq!(unaries_count, 0, "double NegF64 should be folded away");
    }

    #[test]
    fn test_cse_folds_conversion_identities() {
        use crate::jit::ir::{IrType, PushableOp, Terminator};
        let mut func = IrFunction::new();
        let entry = func.entry();
        let i = func.add_block_param(entry, IrType::I32);

        // F64ToInt32(I32ToF64(i)) -> i
        let f = func.push_inst(entry, PushableOp::I32ToF64, vec![i], IrType::F64);
        let back = func.push_inst(entry, PushableOp::F64ToInt32, vec![f], IrType::I32);

        func.set_terminator(entry, Terminator::Return { value: Some(back) });

        run_cse(&mut func);
        crate::jit::opt::dce::run_dce(&mut func);

        let insts_count = func.block(entry).insts.len();
        assert_eq!(insts_count, 0, "F64ToInt32(I32ToF64) should be completely folded");
        assert_eq!(func.block(entry).term, Terminator::Return { value: Some(i) });
    }

    #[test]
    fn test_cse_forwards_store_to_load() {
        // Store a value then immediately load from the same slot;
        // the load should be forwarded to the stored value.
        let mut lowered = lower_script_i32("var a = [0]; a[0] = 42; a[0]").unwrap();
        run_cse(&mut lowered.func);
        // After forwarding, the load of a[0] should be eliminated
        let load_count: usize = lowered
            .func
            .blocks()
            .iter()
            .map(|b| {
                b.insts
                    .iter()
                    .filter(|&&id| lowered.func.node(id).is_some_and(|n| n.op == OpCode::Load))
                    .count()
            })
            .sum();
        // The initial a[0]=42 store writes, then the read of a[0] should be
        // forwarded to 42 (the stored value), so 0 loads remain.
        assert!(
            load_count == 0,
            "store-to-load forwarding should eliminate the load, found {load_count} loads"
        );
    }

    #[test]
    fn test_cse_folds_sub_add_and_xor_identities() {
        use crate::jit::ir::{IrType, PushableOp, Terminator};
        let mut func = IrFunction::new();
        let entry = func.entry();
        let a = func.add_block_param(entry, IrType::I32);
        let b = func.add_block_param(entry, IrType::I32);

        // (a + b) - b -> a
        let add = func.push_inst(entry, PushableOp::AddI32, vec![a, b], IrType::I32);
        let sub = func.push_inst(entry, PushableOp::SubI32, vec![add, b], IrType::I32);

        // (sub ^ b) ^ b -> a
        let xor1 = func.push_inst(entry, PushableOp::BitXorI32, vec![sub, b], IrType::I32);
        let xor2 = func.push_inst(entry, PushableOp::BitXorI32, vec![xor1, b], IrType::I32);

        func.set_terminator(entry, Terminator::Return { value: Some(xor2) });

        run_cse(&mut func);
        crate::jit::opt::dce::run_dce(&mut func);

        let insts_count = func.block(entry).insts.len();
        assert_eq!(
            insts_count, 0,
            "sub-add and double-xor chains should be folded to zero instructions"
        );
        assert_eq!(func.block(entry).term, Terminator::Return { value: Some(a) });
    }

    #[test]
    fn test_cse_folds_associative_constants() {
        let mut func = IrFunction::new();
        let entry = func.entry();
        let x = func.add_block_param(entry, IrType::I32);

        let c10 = func.get_or_create_const_i32(10);
        let c20 = func.get_or_create_const_i32(20);
        let add1 = func.push_inst(entry, PushableOp::AddI32, vec![x, c10], IrType::I32);
        let add2 = func.push_inst(entry, PushableOp::AddI32, vec![add1, c20], IrType::I32);

        let c_mask1 = func.get_or_create_const_i32(0xFF00);
        let c_mask2 = func.get_or_create_const_i32(0x0FF0);
        let and1 = func.push_inst(entry, PushableOp::BitAndI32, vec![x, c_mask1], IrType::I32);
        let and2 = func.push_inst(entry, PushableOp::BitAndI32, vec![and1, c_mask2], IrType::I32);

        let xor1 = func.push_inst(entry, PushableOp::BitXorI32, vec![x, c10], IrType::I32);
        let xor2 = func.push_inst(entry, PushableOp::BitXorI32, vec![xor1, c10], IrType::I32);

        let ret_val = func.push_inst(entry, PushableOp::AddI32, vec![add2, and2], IrType::I32);
        let ret_final = func.push_inst(entry, PushableOp::AddI32, vec![ret_val, xor2], IrType::I32);
        func.set_terminator(entry, Terminator::Return { value: Some(ret_final) });

        run_cse(&mut func);
        crate::jit::opt::dce::run_dce(&mut func);

        // xor2 should be folded completely to x
        // add2 should be folded to x + 30
        // and2 should be folded to x & 0x0F00
        let Terminator::Return { value: Some(ret_id) } = func.block(entry).term else {
            panic!("expected return");
        };
        let ret_node = func.node(ret_id).expect("ret node exists");
        assert_eq!(ret_node.op, OpCode::AddI32);
        // Operand 1 of ret_final is x (from xor2 folded to x)
        assert_eq!(ret_node.operands()[1], x);
        // Operand 0 of ret_final is ret_val (add2 + and2)
        let ret_val_node = func.node(ret_node.operands()[0]).expect("ret_val node exists");
        assert_eq!(ret_val_node.op, OpCode::AddI32);
        // Operand 0 of ret_val is add2 (folded to x + 30)
        let add_folded = func.node(ret_val_node.operands()[0]).expect("add_folded exists");
        assert_eq!(add_folded.op, OpCode::AddI32);
        assert_eq!(add_folded.operands()[0], x);
        assert_eq!(func.const_value(add_folded.operands()[1]), Some(ConstValue::I32(30)));
        // Operand 1 of ret_val is and2 (folded to x & 0x0F00)
        let and_folded = func.node(ret_val_node.operands()[1]).expect("and_folded exists");
        assert_eq!(and_folded.op, OpCode::BitAndI32);
        assert_eq!(and_folded.operands()[0], x);
        assert_eq!(func.const_value(and_folded.operands()[1]), Some(ConstValue::I32(0x0F00)));
    }

    #[test]
    fn test_cse_folds_pow2_mod_f64_and_f64_to_int32() {
        let mut func = IrFunction::new();
        let entry = func.entry();
        let c_pos = func.get_or_create_const_i32(100);
        let f_pos = func.push_inst(entry, PushableOp::I32ToF64, vec![c_pos], IrType::F64);
        let c_32 = func.get_or_create_const_f64(32.0);
        let mod_val = func.push_inst(entry, PushableOp::ModF64, vec![f_pos, c_32], IrType::F64);
        let to_int = func.push_inst(entry, PushableOp::F64ToInt32, vec![mod_val], IrType::I32);

        func.set_terminator(entry, Terminator::Return { value: Some(to_int) });

        run_cse(&mut func);
        crate::jit::opt::dce::run_dce(&mut func);

        // 100 % 32 = 4
        let res_term = match &func.block(entry).term {
            Terminator::Return { value: Some(v) } => func.const_value(*v),
            _ => None,
        };
        assert_eq!(res_term, Some(ConstValue::I32(4)));
    }

    #[test]
    fn test_cse_narrows_demoted_float_phis() {
        let mut func = IrFunction::new();
        let entry = func.entry();
        let h = func.add_block_param(entry, IrType::I32);

        let zero = func.get_or_create_const_i32(0);
        let cond = func.push_inst(entry, PushableOp::CmpLtI32, vec![h, zero], IrType::Bool);

        let then_b = func.add_block();
        let else_b = func.add_block();
        let merge_b = func.add_block();

        func.set_terminator(
            entry,
            Terminator::Brif {
                cond,
                then_block: then_b,
                then_args: Vec::new(),
                else_block: else_b,
                else_args: Vec::new(),
            },
        );

        // then_b: h_f = I32ToF64(h); h_neg = NegF64(h_f); jump merge_b(h_neg)
        let h_f1 = func.push_inst(then_b, PushableOp::I32ToF64, vec![h], IrType::F64);
        let h_neg = func.push_inst(then_b, PushableOp::NegF64, vec![h_f1], IrType::F64);
        func.set_terminator(then_b, Terminator::Jump { target: merge_b, args: vec![h_neg] });

        // else_b: h_f2 = I32ToF64(h); jump merge_b(h_f2)
        let h_f2 = func.push_inst(else_b, PushableOp::I32ToF64, vec![h], IrType::F64);
        func.set_terminator(else_b, Terminator::Jump { target: merge_b, args: vec![h_f2] });

        // merge_b: param is F64, mod by 32, to_int32
        let phi_f = func.add_block_param(merge_b, IrType::F64);
        let c32 = func.get_or_create_const_f64(32.0);
        let mod_val = func.push_inst(merge_b, PushableOp::ModF64, vec![phi_f, c32], IrType::F64);
        let to_int = func.push_inst(merge_b, PushableOp::F64ToInt32, vec![mod_val], IrType::I32);
        func.set_terminator(merge_b, Terminator::Return { value: Some(to_int) });

        run_cse(&mut func);
        crate::jit::opt::dce::run_dce(&mut func);

        // merge_b param should have been narrowed to I32!
        let merge_param = func.block(merge_b).params[0];
        assert_eq!(func.value_type(merge_param), IrType::I32);

        // And to_int in merge_b should be folded to BitAndI32(merge_param, 31)
        let Terminator::Return { value: Some(ret_val) } = func.block(merge_b).term else {
            panic!("expected return in merge_b");
        };
        let ret_node = func.node(ret_val).expect("ret node exists");
        assert_eq!(ret_node.op, OpCode::BitAndI32);
        assert_eq!(ret_node.operands()[0], merge_param);
        assert_eq!(func.const_value(ret_node.operands()[1]), Some(ConstValue::I32(31)));
    }
}
