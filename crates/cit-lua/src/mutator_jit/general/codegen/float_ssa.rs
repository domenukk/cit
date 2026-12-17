//! Local unboxed IEEE-754 `types::F64` SSA promotion and codegen for Tier-B [`super`].
//!
//! Computes the greatest fixed point of local variables in structured (`num_labels == 0`) Lua
//! functions whose values are strictly initialized before use and assigned exclusively pure
//! IEEE-754 float expressions. Promoted locals stay in hardware `F64` registers across loops,
//! arithmetic, unary negation, `math.{sqrt,abs,sin,cos,tan,exp,deg,rad,min,max}`, and `fcmp`
//! branches, boxing into `DynVal` only at escape boundaries.

use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{types, AbiParam, BlockArg, InstBuilder, Signature, Value};
use cranelift_frontend::FunctionBuilder;

use super::super::fast_types::{NAN_ABS_TAG_START, NAN_PAYLOAD_ABS_MASK};
use super::super::runtime_builtins::{
    jit_gen_f64_cos, jit_gen_f64_exp, jit_gen_f64_sin, jit_gen_f64_tan, GeneralBuiltin,
};
use super::super::{
    encode_f64, GeneralAssignTarget, GeneralExpr, GeneralFuncIr, GeneralStmt, CANON_NAN_BITS,
};
use super::{emit_fuel_check_n, lower_stmt, GenClifState};
use crate::jit::mutator_jit::lua_parser::LuaTok;
use crate::jit::mutator_jit::JitMutatorError;

/// Largest integer magnitude losslessly representable in IEEE-754 binary64 (`2^53`).
const MAX_EXACT_F64_INT: u64 = 1u64 << 53;
/// Maximum expression recursion depth analyzed for unboxed `F64` promotion.
const MAX_F64_EXPR_DEPTH: u32 = 16;

fn is_proven_f53_int_expr(expr: &GeneralExpr, int_vars: &[Option<u64>]) -> bool {
    match expr {
        GeneralExpr::Int(c) => c.unsigned_abs() <= MAX_EXACT_F64_INT,
        _ => super::super::codegen_expr::expr_max_unboxed_int(expr, int_vars)
            .is_some_and(|b| b <= MAX_EXACT_F64_INT),
    }
}

fn is_proven_int_for_f64(expr: &GeneralExpr, int_vars: &[Option<u64>]) -> bool {
    matches!(expr, GeneralExpr::Int(_))
        || super::super::codegen_expr::expr_max_unboxed_int(expr, int_vars).is_some()
}

fn is_num_for_f64(
    expr: &GeneralExpr,
    f64_vars: &[bool],
    int_vars: &[Option<u64>],
    allow_builtins: bool,
    depth: u32,
) -> bool {
    is_f64_expr_inner(expr, f64_vars, int_vars, allow_builtins, depth)
        || is_proven_int_for_f64(expr, int_vars)
}

fn is_f64_expr_inner(
    expr: &GeneralExpr,
    f64_vars: &[bool],
    int_vars: &[Option<u64>],
    allow_builtins: bool,
    depth: u32,
) -> bool {
    if depth > MAX_F64_EXPR_DEPTH {
        return false;
    }
    let nd = depth + 1;
    match expr {
        GeneralExpr::FloatBits(_) => true,
        GeneralExpr::Var(v) => f64_vars.get(*v as usize).copied().unwrap_or(false),
        GeneralExpr::SingleVal(inner) | GeneralExpr::Unary { op: LuaTok::Minus, expr: inner } => {
            is_f64_expr_inner(inner, f64_vars, int_vars, allow_builtins, nd)
        }
        GeneralExpr::Binary { op: LuaTok::Plus | LuaTok::Minus | LuaTok::Star, lhs, rhs } => {
            let (lf, rf) = (
                is_f64_expr_inner(lhs, f64_vars, int_vars, allow_builtins, nd),
                is_f64_expr_inner(rhs, f64_vars, int_vars, allow_builtins, nd),
            );
            (lf && (rf || is_proven_int_for_f64(rhs, int_vars)))
                || (rf && is_proven_int_for_f64(lhs, int_vars))
        }
        GeneralExpr::Binary { op: LuaTok::Slash, lhs, rhs } => {
            is_num_for_f64(lhs, f64_vars, int_vars, allow_builtins, nd)
                && is_num_for_f64(rhs, f64_vars, int_vars, allow_builtins, nd)
        }
        GeneralExpr::BuiltinCall { name, args } if allow_builtins => {
            match GeneralBuiltin::from_name(name) {
                Some(
                    GeneralBuiltin::MathSqrt
                    | GeneralBuiltin::MathSin
                    | GeneralBuiltin::MathCos
                    | GeneralBuiltin::MathTan
                    | GeneralBuiltin::MathExp
                    | GeneralBuiltin::MathDeg
                    | GeneralBuiltin::MathRad,
                ) if args.len() == 1 => {
                    is_num_for_f64(&args[0], f64_vars, int_vars, allow_builtins, nd)
                }
                Some(GeneralBuiltin::MathAbs) if args.len() == 1 => {
                    is_f64_expr_inner(&args[0], f64_vars, int_vars, allow_builtins, nd)
                }
                Some(GeneralBuiltin::MathMin | GeneralBuiltin::MathMax) if args.len() == 2 => {
                    is_f64_expr_inner(&args[0], f64_vars, int_vars, allow_builtins, nd)
                        && is_f64_expr_inner(&args[1], f64_vars, int_vars, allow_builtins, nd)
                }
                _ => false,
            }
        }
        _ => false,
    }
}

fn expr_contains_builtin(expr: &GeneralExpr) -> bool {
    match expr {
        GeneralExpr::BuiltinCall { .. } => true,
        GeneralExpr::SingleVal(inner) | GeneralExpr::Unary { expr: inner, .. } => {
            expr_contains_builtin(inner)
        }
        GeneralExpr::Binary { lhs, rhs, .. } => {
            expr_contains_builtin(lhs) || expr_contains_builtin(rhs)
        }
        _ => false,
    }
}

/// Return `true` if `expr` evaluates strictly to a Lua float with no global-table dependency.
#[inline]
pub(in super::super) fn is_f64_expr(
    expr: &GeneralExpr,
    f64_vars: &[bool],
    int_vars: &[Option<u64>],
) -> bool {
    is_f64_expr_inner(expr, f64_vars, int_vars, false, 0)
}

/// Check whether a `ForRange` has constant float bounds with finite non-zero step and unmutated
/// `loop_var`, allowing a pure unboxed `types::F64` loop.
pub(super) fn const_f64_for_bounds(
    loop_var: u32,
    start: &GeneralExpr,
    end: &GeneralExpr,
    step: &GeneralExpr,
    body: &[GeneralStmt],
) -> Option<(f64, f64, f64)> {
    let (GeneralExpr::FloatBits(sb), GeneralExpr::FloatBits(eb), GeneralExpr::FloatBits(tb)) =
        (start, end, step)
    else {
        return None;
    };
    let (fi, fl, fs) = (f64::from_bits(*sb), f64::from_bits(*eb), f64::from_bits(*tb));
    if fs.is_finite() && fs != 0.0 && super::super::opt::count_var_writes(body, loop_var) == 0 {
        Some((fi, fl, fs))
    } else {
        None
    }
}

fn scan_f64_var_defs(
    stmts: &[GeneralStmt],
    f64_loops: &mut [bool],
    assigns: &mut [Vec<GeneralExpr>],
    disqualified: &mut [bool],
) {
    for stmt in stmts {
        match stmt {
            GeneralStmt::AssignVar { var, expr } => {
                if let Some(slot) = assigns.get_mut(*var as usize) {
                    slot.push(expr.clone());
                }
            }
            GeneralStmt::MultiAssignCall { targets, .. } => {
                for t in targets {
                    if let GeneralAssignTarget::Var(v)
                    | GeneralAssignTarget::TableField { table_var: v, .. } = t
                    {
                        if let Some(d) = disqualified.get_mut(*v as usize) {
                            *d = true;
                        }
                    }
                    if let GeneralAssignTarget::TableField { key_var, .. } = t {
                        if let Some(d) = disqualified.get_mut(*key_var as usize) {
                            *d = true;
                        }
                    }
                }
            }
            GeneralStmt::ForRange { loop_var, start, end, step, body } => {
                let lv = *loop_var as usize;
                if const_f64_for_bounds(*loop_var, start, end, step, body).is_some()
                    && lv < f64_loops.len()
                    && !f64_loops[lv]
                    && assigns[lv].is_empty()
                {
                    f64_loops[lv] = true;
                } else if let Some(d) = disqualified.get_mut(lv) {
                    *d = true;
                }
                scan_f64_var_defs(body, f64_loops, assigns, disqualified);
            }
            GeneralStmt::ForIn { key_var, val_vars, body, .. } => {
                for &v in std::iter::once(key_var).chain(val_vars.iter()) {
                    if let Some(d) = disqualified.get_mut(v as usize) {
                        *d = true;
                    }
                }
                scan_f64_var_defs(body, f64_loops, assigns, disqualified);
            }
            GeneralStmt::CloseVar(v) => {
                if let Some(d) = disqualified.get_mut(*v as usize) {
                    *d = true;
                }
            }
            GeneralStmt::If { then_body, else_body, .. } => {
                scan_f64_var_defs(then_body, f64_loops, assigns, disqualified);
                scan_f64_var_defs(else_body, f64_loops, assigns, disqualified);
            }
            GeneralStmt::While { body, .. }
            | GeneralStmt::RepeatUntil { body, .. }
            | GeneralStmt::IfPreambleNotHydrated(body) => {
                scan_f64_var_defs(body, f64_loops, assigns, disqualified);
            }
            _ => {}
        }
    }
}

/// Identify local variables in `func_ir` that can be safely promoted to unboxed `types::F64` SSA.
pub(super) fn collect_unboxed_f64_vars(
    func_ir: &GeneralFuncIr,
    int_vars: &[Option<u64>],
) -> Vec<bool> {
    let n = func_ir.num_vars as usize;
    if n == 0
        || (func_ir.num_labels > 0
            && !super::super::rebase::labels_are_forward_structured(
                &func_ir.stmts,
                func_ir.num_labels,
            ))
    {
        return vec![false; n];
    }
    let mut f64_loops = vec![false; n];
    let mut assigns = vec![Vec::new(); n];
    let mut disq = vec![false; n];
    for &pv in &func_ir.param_vars {
        if let Some(d) = disq.get_mut(pv as usize) {
            *d = true;
        }
    }
    for &(pv, _) in &func_ir.param_upvals {
        if let Some(d) = disq.get_mut(pv as usize) {
            *d = true;
        }
    }
    let mut init = vec![false; n];
    super::super::rebase::mark_uninit_reads_with_labels(
        &func_ir.stmts,
        func_ir.num_labels,
        &mut init,
        &mut disq,
    );
    scan_f64_var_defs(&func_ir.stmts, &mut f64_loops, &mut assigns, &mut disq);

    let mut cand: Vec<bool> = (0..n)
        .map(|v| {
            !disq[v]
                && int_vars[v].is_none()
                && ((f64_loops[v] && assigns[v].is_empty()) || !assigns[v].is_empty())
        })
        .collect();
    loop {
        let mut changed = false;
        for v in 0..n {
            if cand[v]
                && !assigns[v].is_empty()
                && !assigns[v].iter().all(|e| is_f64_expr(e, &cand, int_vars))
            {
                cand[v] = false;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    cand
}

fn emit_call_f64_unary(
    b: &mut FunctionBuilder<'_>,
    st: &GenClifState,
    addr: usize,
    x: Value,
) -> Value {
    let mut sig = Signature::new(st.call_conv);
    sig.params.push(AbiParam::new(types::F64));
    sig.returns.push(AbiParam::new(types::F64));
    let sig_ref = b.import_signature(sig);
    let callee = b.ins().iconst(types::I64, addr as i64);
    let inst = b.ins().call_indirect(sig_ref, callee, &[x]);
    b.inst_results(inst)[0]
}

fn lower_num_as_f64(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState,
    expr: &GeneralExpr,
) -> Result<Value, JitMutatorError> {
    if is_f64_expr_inner(expr, &st.is_f64_var, &st.nonneg_int_vars, true, 0) {
        return lower_f64_expr(b, st, expr);
    }
    if let GeneralExpr::Int(i) = expr {
        return Ok(b.ins().f64const(*i as f64));
    }
    if super::int_ssa::is_i64_expr(expr, &st.is_i64_var, &st.nonneg_int_vars) {
        let iv = super::int_ssa::lower_i64_expr(b, st, expr)?;
        return Ok(b.ins().fcvt_from_sint(types::F64, iv));
    }
    let iv = super::lower_expr(b, st, expr)?;
    let raw_i = super::loops::emit_unbox_int48(b, iv);
    Ok(b.ins().fcvt_from_sint(types::F64, raw_i))
}

/// If `lhs <op> rhs` is statically proven to be a pure IEEE-754 float expression, lower it
/// directly to unboxed hardware float math (with an `ENV_DIRTY_MATH` fallback to full `DynVal`
/// arithmetic whenever `bin_expr` references `math.*`) and return its NaN-boxed `I64` bit pattern.
pub(in super::super) fn try_lower_f64_binary_bits(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    op: &LuaTok,
    lhs: &GeneralExpr,
    rhs: &GeneralExpr,
) -> Result<Option<Value>, JitMutatorError> {
    let code = match op {
        LuaTok::Plus => 0,
        LuaTok::Minus => 1,
        LuaTok::Star => 2,
        LuaTok::Slash => 3,
        _ => return Ok(None),
    };
    let bin_expr = GeneralExpr::Binary {
        op: op.clone(),
        lhs: Box::new(lhs.clone()),
        rhs: Box::new(rhs.clone()),
    };
    if !is_f64_expr_inner(&bin_expr, &st.is_f64_var, &st.nonneg_int_vars, true, 0) {
        return Ok(None);
    }
    if !expr_contains_builtin(&bin_expr) {
        let fv = lower_f64_expr(b, st, &bin_expr)?;
        return Ok(Some(emit_box_f64(b, fv)));
    }
    let op_diag = st.pending_diag;
    let clean = super::super::codegen_expr::emit_env_clean_i8(
        b,
        st,
        super::super::fast_types::ENV_DIRTY_MATH,
    );
    let (fast_b, slow_b, merge_b) = (b.create_block(), b.create_block(), b.create_block());
    b.append_block_param(merge_b, types::I64);
    b.ins().brif(clean, fast_b, &[], slow_b, &[]);

    b.switch_to_block(fast_b);
    let fv = lower_f64_expr(b, st, &bin_expr)?;
    let fbits = emit_box_f64(b, fv);
    b.ins().jump(merge_b, &[BlockArg::Value(fbits)]);

    b.switch_to_block(slow_b);
    let (lv, rv) = super::vm_link::lower_expr_pair_rooted(b, st, lhs, rhs)?;
    st.pending_diag = op_diag;
    let sbits = super::emit_inline_or_host_add_sub(b, st, lv, rv, code, true);
    b.ins().jump(merge_b, &[BlockArg::Value(sbits)]);

    b.switch_to_block(merge_b);
    Ok(Some(b.block_params(merge_b)[0]))
}

/// Lower a proven-float `expr` directly to an unboxed `types::F64` SSA [`Value`]
/// (caller guarantees `ENV_DIRTY_MATH == 0` when `expr` contains `math.*` builtins).
pub(in super::super) fn lower_f64_expr(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState,
    expr: &GeneralExpr,
) -> Result<Value, JitMutatorError> {
    match expr {
        GeneralExpr::FloatBits(bits) => {
            Ok(b.ins().f64const(f64::from_bits(encode_f64(f64::from_bits(*bits)))))
        }
        GeneralExpr::Var(v) => {
            let fv = st.f64_vars.get(*v as usize).copied().flatten().ok_or_else(|| {
                JitMutatorError::CodegenError(String::from("missing verified f64 var"))
            })?;
            Ok(b.use_var(fv))
        }
        GeneralExpr::SingleVal(inner) => {
            let v = lower_f64_expr(b, st, inner)?;
            super::emit_clear_multi_rets_flag(b, st);
            Ok(v)
        }
        GeneralExpr::Unary { op: LuaTok::Minus, expr: inner } => {
            let v = lower_f64_expr(b, st, inner)?;
            Ok(b.ins().fneg(v))
        }
        GeneralExpr::Binary { op, lhs, rhs } => {
            let lv = lower_num_as_f64(b, st, lhs)?;
            let rv = lower_num_as_f64(b, st, rhs)?;
            Ok(match op {
                LuaTok::Plus => b.ins().fadd(lv, rv),
                LuaTok::Minus => b.ins().fsub(lv, rv),
                LuaTok::Star => b.ins().fmul(lv, rv),
                _ => b.ins().fdiv(lv, rv),
            })
        }
        GeneralExpr::BuiltinCall { name, args } => {
            let builtin = GeneralBuiltin::from_name(name).ok_or_else(|| {
                JitMutatorError::CodegenError(format!("unknown float builtin '{name}'"))
            })?;
            let a0 = lower_num_as_f64(b, st, &args[0])?;
            Ok(match builtin {
                GeneralBuiltin::MathSqrt => b.ins().sqrt(a0),
                GeneralBuiltin::MathAbs => b.ins().fabs(a0),
                GeneralBuiltin::MathSin => {
                    emit_call_f64_unary(b, st, jit_gen_f64_sin as *const () as usize, a0)
                }
                GeneralBuiltin::MathCos => {
                    emit_call_f64_unary(b, st, jit_gen_f64_cos as *const () as usize, a0)
                }
                GeneralBuiltin::MathTan => {
                    emit_call_f64_unary(b, st, jit_gen_f64_tan as *const () as usize, a0)
                }
                GeneralBuiltin::MathExp => {
                    emit_call_f64_unary(b, st, jit_gen_f64_exp as *const () as usize, a0)
                }
                GeneralBuiltin::MathDeg => {
                    let k = b.ins().f64const(180.0_f64 / core::f64::consts::PI);
                    b.ins().fmul(a0, k)
                }
                GeneralBuiltin::MathRad => {
                    let k = b.ins().f64const(core::f64::consts::PI / 180.0_f64);
                    b.ins().fmul(a0, k)
                }
                GeneralBuiltin::MathMin => {
                    let a1 = lower_f64_expr(b, st, &args[1])?;
                    let lt = b.ins().fcmp(FloatCC::LessThan, a1, a0);
                    b.ins().select(lt, a1, a0)
                }
                GeneralBuiltin::MathMax => {
                    let a1 = lower_f64_expr(b, st, &args[1])?;
                    let gt = b.ins().fcmp(FloatCC::GreaterThan, a1, a0);
                    b.ins().select(gt, a1, a0)
                }
                _ => unreachable!(),
            })
        }
        _ => unreachable!(),
    }
}

/// Box an unboxed `types::F64` SSA [`Value`] into a NaN-boxed 64-bit `DynVal`, canonicalizing
/// exotic quiet and signaling payload NaNs (`(bits & NAN_PAYLOAD_ABS_MASK) >= NAN_ABS_TAG_START`)
/// to [`CANON_NAN_BITS`].
#[inline]
pub(in super::super) fn emit_box_f64(b: &mut FunctionBuilder<'_>, fval: Value) -> Value {
    let raw = b.ins().bitcast(types::I64, cranelift_codegen::ir::MemFlagsData::new(), fval);
    let abs = b.ins().band_imm_u(raw, NAN_PAYLOAD_ABS_MASK as i64);
    let abs_lim = b.ins().iconst(types::I64, NAN_ABS_TAG_START as i64);
    let is_tag_nan = b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, abs, abs_lim);
    let canon = b.ins().iconst(types::I64, CANON_NAN_BITS as i64);
    b.ins().select(is_tag_nan, canon, raw)
}

/// Try to emit a zero-allocation `fcmp` returning an `I8` boolean for `lhs <cmp> rhs`.
pub(in super::super) fn try_emit_f64_cmp_i8(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState,
    op: &LuaTok,
    lhs: &GeneralExpr,
    rhs: &GeneralExpr,
) -> Result<Option<Value>, JitMutatorError> {
    let fcc = match op {
        LuaTok::EqEq => FloatCC::Equal,
        LuaTok::TildeEq => FloatCC::NotEqual,
        LuaTok::Lt => FloatCC::LessThan,
        LuaTok::LtEq => FloatCC::LessThanOrEqual,
        LuaTok::Gt => FloatCC::GreaterThan,
        LuaTok::GtEq => FloatCC::GreaterThanOrEqual,
        _ => return Ok(None),
    };
    let lf = is_f64_expr(lhs, &st.is_f64_var, &st.nonneg_int_vars);
    let rf = is_f64_expr(rhs, &st.is_f64_var, &st.nonneg_int_vars);
    let can_cmp = (lf && (rf || is_proven_f53_int_expr(rhs, &st.nonneg_int_vars)))
        || (rf && is_proven_f53_int_expr(lhs, &st.nonneg_int_vars));
    if !can_cmp {
        return Ok(None);
    }
    let lv = lower_num_as_f64(b, st, lhs)?;
    let rv = lower_num_as_f64(b, st, rhs)?;
    Ok(Some(b.ins().fcmp(fcc, lv, rv)))
}

/// Emit a native unboxed `types::F64` numeric `for` loop when `loop_var` is promoted to `F64`.
pub(super) fn lower_unboxed_f64_for_range(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState,
    loop_var: u32,
    (fi, fl, fs): (f64, f64, f64),
    body: &[GeneralStmt],
) -> Result<(), JitMutatorError> {
    let fvar = st.f64_vars.get(loop_var as usize).copied().flatten().ok_or_else(|| {
        JitMutatorError::CodegenError(String::from("missing verified f64 loop var"))
    })?;
    let (init_v, lim_v, step_v) =
        (b.ins().f64const(fi), b.ins().f64const(fl), b.ins().f64const(fs));
    let fcc = if fs > 0.0 { FloatCC::LessThanOrEqual } else { FloatCC::GreaterThanOrEqual };
    let (body_b, exit_b) = (b.create_block(), b.create_block());
    b.append_block_param(body_b, types::F64);
    let first_ok = b.ins().fcmp(fcc, init_v, lim_v);
    b.ins().brif(first_ok, body_b, &[BlockArg::Value(init_v)], exit_b, &[]);

    b.switch_to_block(body_b);
    emit_fuel_check_n(b, st, 1);
    let cur = b.block_params(body_b)[0];
    b.def_var(fvar, cur);
    st.loop_exit_stack.push(exit_b);
    for s in body {
        lower_stmt(b, st, s)?;
    }
    st.loop_exit_stack.pop();
    let next = b.ins().fadd(cur, step_v);
    let cont = b.ins().fcmp(fcc, next, lim_v);
    b.ins().brif(cont, body_b, &[BlockArg::Value(next)], exit_b, &[]);

    b.switch_to_block(exit_b);
    Ok(())
}
