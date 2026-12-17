//! Numeric (`i32` / `f64`), modulo strength-reduction, `ToInt32`, and value-equality
//! lowering for the Tier-2 Cranelift backend (`boajit::jit::backend::cranelift::lower_numeric`).

use super::*;

fn find_defining_block(func: &IrFunction, v: ValueId) -> Option<crate::jit::ir::BlockId> {
    if let Some(b_id) = func.param_block(v) {
        return Some(b_id);
    }
    for (bi, blk) in func.blocks().iter().enumerate() {
        if blk.insts().contains(&v) {
            return Some(crate::jit::ir::BlockId(bi as u32));
        }
    }
    None
}

/// Emits div-free `x_i32 % c_val` for a non-negative 31-bit `x_i32` (`0 <= x <= i32::MAX`)
/// and positive constant `c_val` (`1 <= c_val <= i32::MAX`).
///
/// Fast paths:
/// 1. `c_val == 1` -> `0`.
/// 2. `c_val` is a power of two -> `x & (c_val - 1)` (1 cycle).
/// 3. Statically bounded `x < c_val` -> `x` (0 instructions).
/// 4. Statically bounded `x < 2 * c_val` -> branchless `x >= c_val ? x - c_val : x` (2 cycles).
/// 5. General `0 <= x <= i32::MAX`: exact 64-bit reciprocal multiplication
///    `q = (u64::from(x) * M) >> S` with `S = 31 + (32 - (c_val as u32).leading_zeros())`
///    and `M = (1u128 << S) / (c_val as u128) + 1`, avoiding 25-40 cycle `divl`.
fn infer_rotated_loop_param_upper_bound(func: &IrFunction, v: ValueId) -> Option<i64> {
    let hdr_id = func.param_block(v)?;
    if hdr_id == func.entry() {
        return None;
    }
    let p_idx = func.block(hdr_id).params.iter().position(|&p| p == v)?;
    let mut upper: Option<i64> = None;
    let mut saw_edge = false;
    for pred in func.blocks() {
        match &pred.term {
            Terminator::Jump { target, args } if *target == hdr_id => {
                let arg = *args.get(p_idx)?;
                let ConstValue::I32(c) = func.const_value(arg)? else { return None };
                if c < 0 {
                    return None;
                }
                saw_edge = true;
                upper = Some(upper.map_or(i64::from(c), |u| u.max(i64::from(c))));
            }
            Terminator::Brif { cond, then_block, then_args, else_block, else_args } => {
                if *else_block == hdr_id {
                    let arg = *else_args.get(p_idx)?;
                    let ConstValue::I32(c) = func.const_value(arg)? else { return None };
                    if c < 0 {
                        return None;
                    }
                    saw_edge = true;
                    upper = Some(upper.map_or(i64::from(c), |u| u.max(i64::from(c))));
                }
                if *then_block == hdr_id {
                    let arg = *then_args.get(p_idx)?;
                    saw_edge = true;
                    if let Some(ConstValue::I32(c)) = func.const_value(arg) {
                        if c < 0 {
                            return None;
                        }
                        upper = Some(upper.map_or(i64::from(c), |u| u.max(i64::from(c))));
                    } else {
                        let cn = func.node(*cond)?;
                        let ops = cn.operands();
                        if ops.len() != 2 || ops[0] != arg {
                            return None;
                        }
                        let ConstValue::I32(lim) = func.const_value(ops[1])? else { return None };
                        let edge_ub = match cn.op {
                            OpCode::CmpLtI32 if lim >= 1 => i64::from(lim - 1),
                            OpCode::CmpLeI32 if lim >= 0 => i64::from(lim),
                            _ => return None,
                        };
                        upper = Some(upper.map_or(edge_ub, |u| u.max(edge_ub)));
                    }
                }
            }
            _ => {}
        }
    }
    saw_edge.then_some(upper).flatten()
}

fn emit_fast_nonneg_urem_const(
    b: &mut FunctionBuilder,
    func: &IrFunction,
    raw_x: ValueId,
    x_i32: Value,
    c_val: i64,
) -> Value {
    if c_val <= 1 {
        return b.ins().iconst(types::I32, 0);
    }
    if (c_val as u64).is_power_of_two() {
        return b.ins().band_imm_u(x_i32, c_val - 1);
    }
    let known_ub = find_defining_block(func, raw_x)
        .and_then(|blk| crate::jit::opt::cse::get_known_upper_bound(func, blk, raw_x))
        .or_else(|| infer_rotated_loop_param_upper_bound(func, raw_x));
    if let Some(ub) = known_ub {
        if ub >= 0 && ub < c_val {
            return x_i32;
        }
        if let Some(two_c) = c_val.checked_mul(2) {
            if ub >= 0 && ub < two_c {
                let sub = b.ins().iadd_imm_s(x_i32, -c_val);
                let ge = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, x_i32, c_val);
                return b.ins().select(ge, sub, x_i32);
            }
        }
    }
    let d_u32 = c_val as u32;
    let ceil_bits = 32 - d_u32.leading_zeros();
    let shift = 31 + ceil_bits;
    let mult = ((1u128 << shift) / u128::from(d_u32)) + 1;
    let x_u64 = b.ins().uextend(types::I64, x_i32);
    let prod = b.ins().imul_imm_s(x_u64, mult as i64);
    let q_u64 = b.ins().ushr_imm_u(prod, i64::from(shift));
    let q_i32 = b.ins().ireduce(types::I32, q_u64);
    let qd = b.ins().imul_imm_s(q_i32, c_val);
    b.ins().isub(x_i32, qd)
}

pub(super) fn match_fast_mod_f64_i32(
    func: &IrFunction,
    src_id: ValueId,
) -> Option<(ValueId, i64, bool)> {
    let m_node = func.node(src_id)?;
    if m_node.op != OpCode::ModF64 || m_node.operands().len() != 2 {
        return None;
    }
    let x_id = m_node.operands()[0];
    let y_id = m_node.operands()[1];
    let c_val = func.const_value(y_id).and_then(|c| match c {
        ConstValue::F64(f) if f > 0.0 && f.fract() == 0.0 && f <= (i32::MAX as f64) => {
            Some(f as i64)
        }
        ConstValue::I32(i) if i > 0 => Some(i64::from(i)),
        _ => None,
    })?;
    let x_node = func.node(x_id)?;
    if x_node.op == OpCode::I32ToF64 && x_node.operands().len() == 1 {
        let raw_x = x_node.operands()[0];
        Some((raw_x, c_val, crate::jit::opt::cse::is_known_non_negative(func, raw_x)))
    } else {
        None
    }
}

pub(super) fn lower_mod_f64(
    b: &mut FunctionBuilder,
    vals: &mut FxHashMap<u32, Value>,
    iv: ValueId,
    node: &crate::jit::ir::Node,
    ctx: &LowerCtx<'_>,
) -> Result<(), BackendError> {
    let func = ctx.func;
    let x_id = node.operands()[0];
    let y_id = node.operands()[1];
    if let Some((raw_x, c_val, is_non_neg)) = match_fast_mod_f64_i32(func, iv) {
        let x_i32 = value_of(vals, raw_x)?;
        if is_non_neg {
            let rem_i32 = emit_fast_nonneg_urem_const(b, func, raw_x, x_i32, c_val);
            let res = b.ins().fcvt_from_uint(types::F64, rem_i32);
            vals.insert(iv.0, res);
        } else {
            let rem_i32 = b.ins().srem_imm_s(x_i32, c_val);
            let rem_f64 = b.ins().fcvt_from_sint(types::F64, rem_i32);
            let x_f64 = value_of(vals, x_id)?;
            let res = b.ins().fcopysign(rem_f64, x_f64);
            vals.insert(iv.0, res);
        }
    } else {
        let x = value_of(vals, x_id)?;
        let y = value_of(vals, y_id)?;
        let fmod_addr = boajit_cranelift_fmod as *const () as usize as i64;
        let fmod_val = b.ins().iconst(ctx.ptr_ty, fmod_addr);
        let mut fmod_sig = Signature::new(b.func.signature.call_conv);
        fmod_sig.params.push(AbiParam::new(types::F64));
        fmod_sig.params.push(AbiParam::new(types::F64));
        fmod_sig.returns.push(AbiParam::new(types::F64));
        let fmod_sig_ref = b.import_signature(fmod_sig);
        let call = b.ins().call_indirect(fmod_sig_ref, fmod_val, &[x, y]);
        let res = b.inst_results(call)[0];
        vals.insert(iv.0, res);
    }
    Ok(())
}

enum Int32DivOperand {
    Var(ValueId),
    Const(i32),
}

fn extract_i32_div_operand(func: &IrFunction, f64_id: ValueId) -> Option<Int32DivOperand> {
    if let Some(ConstValue::F64(f)) = func.const_value(f64_id) {
        if f.fract() == 0.0 && f >= (i32::MIN as f64) && f <= (i32::MAX as f64) {
            return Some(Int32DivOperand::Const(f as i32));
        }
        return None;
    }
    let node = func.node(f64_id)?;
    if node.op == OpCode::I32ToF64 && node.operands().len() == 1 {
        if let Some(ConstValue::I32(c)) = func.const_value(node.operands()[0]) {
            return Some(Int32DivOperand::Const(c));
        }
        return Some(Int32DivOperand::Var(node.operands()[0]));
    }
    None
}

fn try_lower_fast_i32_div_to_int32(
    b: &mut FunctionBuilder,
    vals: &FxHashMap<u32, Value>,
    func: &IrFunction,
    src_id: ValueId,
) -> Result<Option<Value>, BackendError> {
    let Some(div_node) = func.node(src_id) else {
        return Ok(None);
    };
    if div_node.op != OpCode::DivF64 || div_node.operands().len() != 2 {
        return Ok(None);
    }
    let (Some(lhs_op), Some(rhs_op)) = (
        extract_i32_div_operand(func, div_node.operands()[0]),
        extract_i32_div_operand(func, div_node.operands()[1]),
    ) else {
        return Ok(None);
    };
    let lhs_v = match lhs_op {
        Int32DivOperand::Var(id) => value_of(vals, id)?,
        Int32DivOperand::Const(c) => b.ins().iconst(types::I32, i64::from(c)),
    };
    match rhs_op {
        Int32DivOperand::Const(0) => Ok(Some(b.ins().iconst(types::I32, 0))),
        Int32DivOperand::Const(1) => Ok(Some(lhs_v)),
        Int32DivOperand::Const(-1) => Ok(Some(b.ins().ineg(lhs_v))),
        Int32DivOperand::Const(c) => {
            let rhs_c = b.ins().iconst(types::I32, i64::from(c));
            Ok(Some(b.ins().sdiv(lhs_v, rhs_c)))
        }
        Int32DivOperand::Var(rhs_id) => {
            let rhs_v = value_of(vals, rhs_id)?;
            let is_zero = b.ins().icmp_imm_s(IntCC::Equal, rhs_v, 0);
            let is_min = b.ins().icmp_imm_s(IntCC::Equal, lhs_v, i64::from(i32::MIN));
            let is_neg1 = b.ins().icmp_imm_s(IntCC::Equal, rhs_v, -1);
            let is_ovf = b.ins().band(is_min, is_neg1);
            let use_one = b.ins().bor(is_zero, is_ovf);
            let one = b.ins().iconst(types::I32, 1);
            let safe_rhs = b.ins().select(use_one, one, rhs_v);
            let quot = b.ins().sdiv(lhs_v, safe_rhs);
            let zero = b.ins().iconst(types::I32, 0);
            Ok(Some(b.ins().select(is_zero, zero, quot)))
        }
    }
}

fn is_bounded_i32_as_f64(func: &IrFunction, vid: ValueId) -> bool {
    match func.const_value(vid) {
        Some(ConstValue::F64(f)) => f.is_finite() && f.fract() == 0.0 && f.abs() <= 2_147_483_648.0,
        _ => func.node(vid).is_some_and(|n| n.op == OpCode::I32ToF64),
    }
}

fn is_exact_int64_f64_expr(func: &IrFunction, src_id: ValueId) -> bool {
    let Some(n) = func.node(src_id) else {
        return false;
    };
    matches!(n.op, OpCode::AddF64 | OpCode::SubF64 | OpCode::MulF64)
        && n.operands().len() == 2
        && is_bounded_i32_as_f64(func, n.operands()[0])
        && is_bounded_i32_as_f64(func, n.operands()[1])
}

pub(super) fn lower_f64_to_int32(
    b: &mut FunctionBuilder,
    vals: &mut FxHashMap<u32, Value>,
    iv: ValueId,
    node: &crate::jit::ir::Node,
    func: &IrFunction,
) -> Result<(), BackendError> {
    let src_id = node.operands()[0];
    if let Some((raw_x, c_val, is_non_neg)) = match_fast_mod_f64_i32(func, src_id) {
        let x_i32 = value_of(vals, raw_x)?;
        let res = if is_non_neg {
            emit_fast_nonneg_urem_const(b, func, raw_x, x_i32, c_val)
        } else {
            b.ins().srem_imm_s(x_i32, c_val)
        };
        vals.insert(iv.0, res);
        return Ok(());
    }
    if let Some(div_res) = try_lower_fast_i32_div_to_int32(b, vals, func, src_id)? {
        vals.insert(iv.0, div_res);
        return Ok(());
    }
    let f = value_of(vals, src_id)?;
    if is_exact_int64_f64_expr(func, src_id) {
        // |a op b| <= 2^62 < i64::MAX and finite integer: `fcvt_to_sint_sat` + `ireduce` is exact!
        let sat_i64 = b.ins().fcvt_to_sint_sat(types::I64, f);
        let res = b.ins().ireduce(types::I32, sat_i64);
        vals.insert(iv.0, res);
        return Ok(());
    }
    let is_nan = b.ins().fcmp(FloatCC::NotEqual, f, f);
    let abs_f = b.ins().fabs(f);
    let inf_i64 = b.ins().iconst(types::I64, f64::INFINITY.to_bits() as i64);
    let inf_f64 = b.ins().bitcast(types::F64, MemFlagsData::new(), inf_i64);
    let is_inf = b.ins().fcmp(FloatCC::Equal, abs_f, inf_f64);
    let is_non_finite = b.ins().bor(is_nan, is_inf);
    let zero = b.ins().iconst(types::I32, 0);

    let sat_i64 = b.ins().fcvt_to_sint_sat(types::I64, f);
    let fast = b.ins().ireduce(types::I32, sat_i64);

    const MANTISSA_MASK: i64 = 0x000F_FFFF_FFFF_FFFF;
    const IMPLICIT_ONE: i64 = 0x0010_0000_0000_0000;
    const EXPONENT_MASK: i64 = 0x7FF;
    const MANTISSA_BITS: i64 = 52;
    const EXPONENT_BIAS_PLUS_MANTISSA: i64 = 1023 + 52;
    const LOW32_ZERO_SHIFT: i64 = 32;
    const TWO_POW_63_BITS: i64 = 0x43E0_0000_0000_0000;

    let bits = b.ins().bitcast(types::I64, MemFlagsData::new(), f);
    let raw_exp = b.ins().ushr_imm_u(bits, MANTISSA_BITS);
    let biased_exp = b.ins().band_imm_u(raw_exp, EXPONENT_MASK);
    let mant_bits = b.ins().band_imm_u(bits, MANTISSA_MASK);
    let significand = b.ins().bor_imm_u(mant_bits, IMPLICIT_ONE);
    let k = b.ins().iadd_imm_s(biased_exp, -EXPONENT_BIAS_PLUS_MANTISSA);
    let shifted = b.ins().ishl(significand, k);
    let low = b.ins().ireduce(types::I32, shifted);
    let is_multiple_of_2p32 =
        b.ins().icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, k, LOW32_ZERO_SHIFT);
    let magnitude = b.ins().select(is_multiple_of_2p32, zero, low);
    let neg_magnitude = b.ins().ineg(magnitude);
    let is_negative = b.ins().icmp_imm_s(IntCC::SignedLessThan, bits, 0);
    let slow = b.ins().select(is_negative, neg_magnitude, magnitude);

    let two_63_i64 = b.ins().iconst(types::I64, TWO_POW_63_BITS);
    let two_63 = b.ins().bitcast(types::F64, MemFlagsData::new(), two_63_i64);
    let is_large = b.ins().fcmp(FloatCC::GreaterThanOrEqual, abs_f, two_63);
    let finite = b.ins().select(is_large, slow, fast);
    let res = b.ins().select(is_non_finite, zero, finite);
    vals.insert(iv.0, res);
    Ok(())
}

pub(super) fn lower_i32_arith_and_bitwise(
    b: &mut FunctionBuilder,
    vals: &mut FxHashMap<u32, Value>,
    iv: ValueId,
    node: &crate::jit::ir::Node,
    bail_block: &mut Option<ClifBlock>,
    func: &IrFunction,
) -> Result<(), BackendError> {
    let x = value_of(vals, node.operands()[0])?;
    let y = value_of(vals, node.operands()[1])?;
    match node.op {
        OpCode::AddI32 => {
            vals.insert(iv.0, b.ins().iadd(x, y));
        }
        OpCode::SubI32 => {
            vals.insert(iv.0, b.ins().isub(x, y));
        }
        OpCode::MulI32 => {
            vals.insert(iv.0, b.ins().imul(x, y));
        }
        OpCode::AddI32Ovf | OpCode::SubI32Ovf | OpCode::MulI32Ovf => {
            if func.is_overflow_proven(iv) {
                let res = match node.op {
                    OpCode::AddI32Ovf => b.ins().iadd(x, y),
                    OpCode::SubI32Ovf => b.ins().isub(x, y),
                    OpCode::MulI32Ovf => b.ins().imul(x, y),
                    _ => unreachable!(),
                };
                vals.insert(iv.0, res);
            } else {
                let (res, of) = match node.op {
                    OpCode::AddI32Ovf => b.ins().sadd_overflow(x, y),
                    OpCode::SubI32Ovf => b.ins().ssub_overflow(x, y),
                    OpCode::MulI32Ovf => b.ins().smul_overflow(x, y),
                    _ => return Err(BackendError::UnsupportedOp(node.op)),
                };
                let bail = get_or_create_bail_block(b, bail_block);
                let cont = b.create_block();
                b.ins().brif(of, bail, &[], cont, &[]);
                b.switch_to_block(cont);
                vals.insert(iv.0, res);
            }
        }
        OpCode::CmpLtI32
        | OpCode::CmpLeI32
        | OpCode::CmpGtI32
        | OpCode::CmpGeI32
        | OpCode::CmpEqI32
        | OpCode::CmpNeI32 => {
            let cc = i32_cmp_cc(node.op).ok_or(BackendError::UnsupportedOp(node.op))?;
            vals.insert(iv.0, b.ins().icmp(cc, x, y));
        }
        OpCode::BitAndI32 => {
            vals.insert(iv.0, b.ins().band(x, y));
        }
        OpCode::BitOrI32 => {
            vals.insert(iv.0, b.ins().bor(x, y));
        }
        OpCode::BitXorI32 => {
            vals.insert(iv.0, b.ins().bxor(x, y));
        }
        OpCode::ShlI32 => {
            vals.insert(iv.0, b.ins().ishl(x, y));
        }
        OpCode::ShrI32 => {
            vals.insert(iv.0, b.ins().sshr(x, y));
        }
        OpCode::UshrI32 => {
            let shifted = b.ins().ushr(x, y);
            vals.insert(iv.0, b.ins().fcvt_from_uint(types::F64, shifted));
        }
        _ => return Err(BackendError::UnsupportedOp(node.op)),
    }
    Ok(())
}

pub(super) fn lower_val_equality(
    b: &mut FunctionBuilder,
    vals: &mut FxHashMap<u32, Value>,
    iv: ValueId,
    node: &crate::jit::ir::Node,
    func: &IrFunction,
) -> Result<(), BackendError> {
    let lhs = value_of(vals, node.operands()[0])?;
    let rhs = value_of(vals, node.operands()[1])?;
    let ty0 = func.value_type(node.operands()[0]);
    let ty1 = func.value_type(node.operands()[1]);
    let same_kind = ty0 == ty1
        || (matches!(ty0, IrType::Val | IrType::Ptr(_))
            && matches!(ty1, IrType::Val | IrType::Ptr(_)));
    let res = if same_kind {
        match (ty0, ty1) {
            (IrType::Val | IrType::Ptr(_), IrType::Val | IrType::Ptr(_))
                if node.op == OpCode::CmpLooseVal =>
            {
                let eq = b.ins().icmp(IntCC::Equal, lhs, rhs);
                let l_nullish = b.ins().icmp_imm_s(IntCC::UnsignedLessThanOrEqual, lhs, 1);
                let r_nullish = b.ins().icmp_imm_s(IntCC::UnsignedLessThanOrEqual, rhs, 1);
                let both_nullish = b.ins().band(l_nullish, r_nullish);
                b.ins().bor(eq, both_nullish)
            }
            (IrType::Val | IrType::Ptr(_), IrType::Val | IrType::Ptr(_))
            | (IrType::I32, IrType::I32)
            | (IrType::Bool, IrType::Bool) => b.ins().icmp(IntCC::Equal, lhs, rhs),
            (IrType::F64, IrType::F64) => b.ins().fcmp(FloatCC::Equal, lhs, rhs),
            _ => b.ins().iconst(types::I8, 0),
        }
    } else {
        b.ins().iconst(types::I8, 0)
    };
    vals.insert(iv.0, res);
    Ok(())
}

fn lower_math_rt_call_f64(
    b: &mut FunctionBuilder,
    vals: &mut FxHashMap<u32, Value>,
    iv: ValueId,
    node: &crate::jit::ir::Node,
    ctx: &LowerCtx<'_>,
) -> Result<(), BackendError> {
    let op_id = value_of(vals, node.operands()[0])?;
    let x = value_of(vals, node.operands()[1])?;
    let mut sig = Signature::new(b.func.signature.call_conv);
    sig.params.push(AbiParam::new(types::I32));
    sig.params.push(AbiParam::new(types::F64));
    let call = if node.op == OpCode::MathUnaryF64 {
        sig.returns.push(AbiParam::new(types::F64));
        let fn_addr = crate::value::boajit_rt_math_unary as *const () as usize as i64;
        let fn_val = b.ins().iconst(ctx.ptr_ty, fn_addr);
        let sig_ref = b.import_signature(sig);
        b.ins().call_indirect(sig_ref, fn_val, &[op_id, x])
    } else {
        let y = value_of(vals, node.operands()[2])?;
        sig.params.push(AbiParam::new(types::F64));
        sig.returns.push(AbiParam::new(types::F64));
        let fn_addr = crate::value::boajit_rt_math_binary as *const () as usize as i64;
        let fn_val = b.ins().iconst(ctx.ptr_ty, fn_addr);
        let sig_ref = b.import_signature(sig);
        b.ins().call_indirect(sig_ref, fn_val, &[op_id, x, y])
    };
    vals.insert(iv.0, b.inst_results(call)[0]);
    Ok(())
}

pub(super) fn lower_f64_ops(
    b: &mut FunctionBuilder,
    vals: &mut FxHashMap<u32, Value>,
    iv: ValueId,
    node: &crate::jit::ir::Node,
    ctx: &LowerCtx<'_>,
) -> Result<(), BackendError> {
    let func = ctx.func;
    match node.op {
        OpCode::ConstF64 => {
            let val = match &node.operands {
                crate::jit::ir::Operands::ConstPtr(ptr) => b.ins().iconst(ctx.ptr_ty, *ptr as i64),
                crate::jit::ir::Operands::ConstF64(v) => {
                    let ibits = b.ins().iconst(types::I64, v.to_bits() as i64);
                    b.ins().bitcast(types::F64, MemFlagsData::new(), ibits)
                }
                _ => {
                    return Err(BackendError::UnsupportedShape(
                        "ConstF64 node missing its f64/ptr immediate",
                    ))
                }
            };
            vals.insert(iv.0, val);
        }
        OpCode::AddF64 | OpCode::SubF64 | OpCode::MulF64 | OpCode::DivF64 => {
            let x = value_of(vals, node.operands()[0])?;
            let y = value_of(vals, node.operands()[1])?;
            let res = match node.op {
                OpCode::AddF64 => b.ins().fadd(x, y),
                OpCode::SubF64 => b.ins().fsub(x, y),
                OpCode::MulF64 => b.ins().fmul(x, y),
                OpCode::DivF64 => b.ins().fdiv(x, y),
                _ => return Err(BackendError::UnsupportedOp(node.op)),
            };
            vals.insert(iv.0, res);
        }
        OpCode::ModF64 => lower_mod_f64(b, vals, iv, node, ctx)?,
        OpCode::MathUnaryF64 | OpCode::MathBinaryF64 => {
            lower_math_rt_call_f64(b, vals, iv, node, ctx)?;
        }
        OpCode::I32ToF64 => {
            let x = value_of(vals, node.operands()[0])?;
            vals.insert(iv.0, b.ins().fcvt_from_sint(types::F64, x));
        }
        OpCode::F64ToI32 => {
            let src_id = node.operands()[0];
            if let Some((raw_x, c_val, is_non_neg)) = match_fast_mod_f64_i32(func, src_id) {
                let x_i32 = value_of(vals, raw_x)?;
                let res = if is_non_neg {
                    emit_fast_nonneg_urem_const(b, func, raw_x, x_i32, c_val)
                } else {
                    b.ins().srem_imm_s(x_i32, c_val)
                };
                vals.insert(iv.0, res);
            } else {
                let x = value_of(vals, src_id)?;
                vals.insert(iv.0, b.ins().fcvt_to_sint_sat(types::I32, x));
            }
        }
        OpCode::F64ToInt32 => lower_f64_to_int32(b, vals, iv, node, func)?,
        OpCode::CmpLtF64
        | OpCode::CmpLeF64
        | OpCode::CmpGtF64
        | OpCode::CmpGeF64
        | OpCode::CmpEqF64
        | OpCode::CmpNeF64 => {
            let cc = f64_cmp_cc(node.op).ok_or(BackendError::UnsupportedOp(node.op))?;
            let x = value_of(vals, node.operands()[0])?;
            let y = value_of(vals, node.operands()[1])?;
            vals.insert(iv.0, b.ins().fcmp(cc, x, y));
        }
        OpCode::NegF64 => {
            let x = value_of(vals, node.operands()[0])?;
            vals.insert(iv.0, b.ins().fneg(x));
        }
        OpCode::FroundF64 => {
            let x = value_of(vals, node.operands()[0])?;
            let f32_val = b.ins().fdemote(types::F32, x);
            vals.insert(iv.0, b.ins().fpromote(types::F64, f32_val));
        }
        OpCode::SqrtF64 => {
            let x = value_of(vals, node.operands()[0])?;
            vals.insert(iv.0, b.ins().sqrt(x));
        }
        OpCode::AbsF64 => {
            let x = value_of(vals, node.operands()[0])?;
            vals.insert(iv.0, b.ins().fabs(x));
        }
        OpCode::NotF64 => {
            let x = value_of(vals, node.operands()[0])?;
            let zero_i64 = b.ins().iconst(types::I64, 0);
            let zero_f64 = b.ins().bitcast(types::F64, MemFlagsData::new(), zero_i64);
            let is_zero = b.ins().fcmp(FloatCC::Equal, x, zero_f64);
            let is_nan = b.ins().fcmp(FloatCC::NotEqual, x, x);
            vals.insert(iv.0, b.ins().bor(is_zero, is_nan));
        }
        _ => return Err(BackendError::UnsupportedOp(node.op)),
    }
    Ok(())
}
