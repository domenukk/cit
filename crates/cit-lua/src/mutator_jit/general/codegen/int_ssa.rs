//! Local unboxed 64-bit signed integer (`types::I64`) SSA promotion and loop-accumulator
//! unboxing for Tier-B [`super`].
//!
//! Computes the greatest fixed point of local variables in structured (`num_labels == 0`) Lua
//! functions whose values are strictly initialized before use and assigned exclusively infallible
//! 64-bit integer expressions. Promoted locals stay in hardware `I64` registers across loops,
//! wrapping `+`/`-`/`*`, `&`/`|`/`~`, Lua 5.4 `<<`/`>>` shifts, positive-constant `//`/`%`,
//! and integer comparisons, boxing into `DynVal` only at escape boundaries (`int48` range check).

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    types, Block as ClifBlock, BlockArg, InstBuilder, MemFlagsData, Value,
};
use cranelift_frontend::{FunctionBuilder, Variable};

use super::super::{GeneralAssignTarget, GeneralExpr, GeneralFuncIr, GeneralStmt};
use super::loops::{emit_box_int_fast, emit_is_int48, emit_unbox_int48};
use super::{emit_fuel_check_n, lower_stmt, GenClifState};
use crate::jit::mutator_jit::lua_parser::LuaTok;
use crate::jit::mutator_jit::{JitMutatorContext, JitMutatorError};

const MAX_I64_EXPR_DEPTH: u32 = 20;

fn is_i64_expr_inner(
    expr: &GeneralExpr,
    i64_vars: &[bool],
    nonneg_vars: &[Option<u64>],
    depth: u32,
) -> bool {
    if depth > MAX_I64_EXPR_DEPTH {
        return false;
    }
    let nd = depth + 1;
    match expr {
        GeneralExpr::Int(_) | GeneralExpr::GetMaxSize => true,
        GeneralExpr::Var(v) => {
            i64_vars.get(*v as usize).copied().unwrap_or(false)
                || nonneg_vars.get(*v as usize).copied().flatten().is_some()
        }
        GeneralExpr::SingleVal(inner)
        | GeneralExpr::Unary { op: LuaTok::Minus | LuaTok::Tilde, expr: inner } => {
            is_i64_expr_inner(inner, i64_vars, nonneg_vars, nd)
        }
        GeneralExpr::Unary { op: LuaTok::Hash, expr: inner } => {
            matches!(&**inner, GeneralExpr::ConstStr(_))
        }
        GeneralExpr::Binary {
            op:
                LuaTok::Plus
                | LuaTok::Minus
                | LuaTok::Star
                | LuaTok::Amp
                | LuaTok::Pipe
                | LuaTok::Tilde
                | LuaTok::Shl
                | LuaTok::Shr,
            lhs,
            rhs,
        } => {
            is_i64_expr_inner(lhs, i64_vars, nonneg_vars, nd)
                && is_i64_expr_inner(rhs, i64_vars, nonneg_vars, nd)
        }
        GeneralExpr::Binary { op: LuaTok::FloorDiv | LuaTok::Percent, lhs, rhs } => {
            matches!(&**rhs, GeneralExpr::Int(d) if *d > 0)
                && is_i64_expr_inner(lhs, i64_vars, nonneg_vars, nd)
        }
        _ => false,
    }
}

/// Return `true` if `expr` infallibly evaluates to an exact 64-bit Lua integer.
#[inline]
pub(in super::super) fn is_i64_expr(
    expr: &GeneralExpr,
    i64_vars: &[bool],
    nonneg_vars: &[Option<u64>],
) -> bool {
    is_i64_expr_inner(expr, i64_vars, nonneg_vars, 0)
}

fn scan_i64_var_defs(
    stmts: &[GeneralStmt],
    i64_loops: &mut [Option<(GeneralExpr, GeneralExpr, i64)>],
    assigns: &mut [Vec<GeneralExpr>],
    disq: &mut [bool],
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
                    match t {
                        GeneralAssignTarget::Var(v) => {
                            if let Some(d) = disq.get_mut(*v as usize) {
                                *d = true;
                            }
                        }
                        GeneralAssignTarget::TableField { table_var, key_var } => {
                            for &tv in [table_var, key_var] {
                                if let Some(d) = disq.get_mut(tv as usize) {
                                    *d = true;
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            GeneralStmt::ForRange { loop_var, start, end, step, body } => {
                let lv = *loop_var as usize;
                if let GeneralExpr::Int(st_c) = step {
                    if *st_c != 0
                        && super::super::opt::count_var_writes(body, *loop_var) == 0
                        && lv < i64_loops.len()
                        && i64_loops[lv].is_none()
                        && assigns[lv].is_empty()
                    {
                        i64_loops[lv] = Some((start.clone(), end.clone(), *st_c));
                    } else if let Some(d) = disq.get_mut(lv) {
                        *d = true;
                    }
                } else if let Some(d) = disq.get_mut(lv) {
                    *d = true;
                }
                scan_i64_var_defs(body, i64_loops, assigns, disq);
            }
            GeneralStmt::ForIn { key_var, val_vars, body, .. } => {
                for &v in std::iter::once(key_var).chain(val_vars.iter()) {
                    if let Some(d) = disq.get_mut(v as usize) {
                        *d = true;
                    }
                }
                scan_i64_var_defs(body, i64_loops, assigns, disq);
            }
            GeneralStmt::CloseVar(v) => {
                if let Some(d) = disq.get_mut(*v as usize) {
                    *d = true;
                }
            }
            GeneralStmt::If { then_body, else_body, .. } => {
                scan_i64_var_defs(then_body, i64_loops, assigns, disq);
                scan_i64_var_defs(else_body, i64_loops, assigns, disq);
            }
            GeneralStmt::While { body, .. }
            | GeneralStmt::RepeatUntil { body, .. }
            | GeneralStmt::IfPreambleNotHydrated(body) => {
                scan_i64_var_defs(body, i64_loops, assigns, disq);
            }
            _ => {}
        }
    }
}

/// Identify local variables in `func_ir` that can be promoted to unboxed `types::I64` SSA
/// (excluding variables already handled by `f64_vars` or `nonneg_int_vars` hoisted table loops).
pub(super) fn collect_unboxed_i64_vars(
    func_ir: &GeneralFuncIr,
    f64_vars: &[bool],
    nonneg_vars: &[Option<u64>],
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
    let mut i64_loops = vec![None; n];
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
    scan_i64_var_defs(&func_ir.stmts, &mut i64_loops, &mut assigns, &mut disq);

    let mut cand: Vec<bool> = (0..n)
        .map(|v| {
            !disq[v]
                && !f64_vars[v]
                && nonneg_vars[v].is_none()
                && ((i64_loops[v].is_some() && assigns[v].is_empty()) || !assigns[v].is_empty())
        })
        .collect();
    loop {
        let mut changed = false;
        for v in 0..n {
            if !cand[v] {
                continue;
            }
            let ok = if let Some((ref s, ref e, _)) = i64_loops[v] {
                assigns[v].is_empty()
                    && is_i64_expr(s, &cand, nonneg_vars)
                    && is_i64_expr(e, &cand, nonneg_vars)
            } else {
                !assigns[v].is_empty()
                    && assigns[v].iter().all(|e| is_i64_expr(e, &cand, nonneg_vars))
            };
            if !ok {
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

pub(super) fn emit_lua_shift(
    b: &mut FunctionBuilder<'_>,
    lv: Value,
    rv: Value,
    is_left: bool,
) -> Value {
    let zero = b.ins().iconst(types::I64, 0);
    let ge0 = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, rv, 0);
    let neg_r = b.ins().ineg(rv);
    let abs_r = b.ins().select(ge0, rv, neg_r);
    let in_64 = b.ins().icmp_imm_s(IntCC::UnsignedLessThan, abs_r, 64);
    let shl_v = b.ins().ishl(lv, abs_r);
    let shr_v = b.ins().ushr(lv, abs_r);
    let dir_v =
        if is_left { b.ins().select(ge0, shl_v, shr_v) } else { b.ins().select(ge0, shr_v, shl_v) };
    b.ins().select(in_64, dir_v, zero)
}

pub(super) fn emit_lua_pos_const_divmod(
    b: &mut FunctionBuilder<'_>,
    lv: Value,
    d: i64,
    is_mod: bool,
) -> Value {
    if d == 1 {
        return if is_mod { b.ins().iconst(types::I64, 0) } else { lv };
    }
    if (d as u64).is_power_of_two() {
        let sh = (d as u64).trailing_zeros() as i64;
        return if is_mod { b.ins().band_imm_u(lv, d - 1) } else { b.ins().sshr_imm_u(lv, sh) };
    }
    if is_mod {
        let r_trunc = b.ins().srem_imm_s(lv, d);
        let r_neg = b.ins().icmp_imm_s(IntCC::SignedLessThan, r_trunc, 0);
        let r_adj = b.ins().iadd_imm_s(r_trunc, d);
        b.ins().select(r_neg, r_adj, r_trunc)
    } else {
        let q_trunc = b.ins().sdiv_imm_s(lv, d);
        let prod = b.ins().imul_imm_s(q_trunc, d);
        let r_trunc = b.ins().isub(lv, prod);
        let r_neg = b.ins().icmp_imm_s(IntCC::SignedLessThan, r_trunc, 0);
        let q_adj = b.ins().iadd_imm_s(q_trunc, -1);
        b.ins().select(r_neg, q_adj, q_trunc)
    }
}

/// Lower a proven-integer `expr` directly to an unboxed `types::I64` SSA [`Value`].
pub(in super::super) fn lower_i64_expr(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    expr: &GeneralExpr,
) -> Result<Value, JitMutatorError> {
    match expr {
        GeneralExpr::Int(i) => Ok(b.ins().iconst(types::I64, *i)),
        GeneralExpr::GetMaxSize => Ok(b.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            st.ctx_ptr,
            JitMutatorContext::MAX_SIZE_OFFSET,
        )),
        GeneralExpr::Var(v) => {
            if let Some(iv) = st.i64_vars.get(*v as usize).copied().flatten() {
                Ok(b.use_var(iv))
            } else {
                let dyn_v = b.use_var(st.script_vars[*v as usize]);
                Ok(emit_unbox_int48(b, dyn_v))
            }
        }
        GeneralExpr::SingleVal(inner) => lower_i64_expr(b, st, inner),
        GeneralExpr::Unary { op: LuaTok::Minus, expr: inner } => {
            let v = lower_i64_expr(b, st, inner)?;
            Ok(b.ins().ineg(v))
        }
        GeneralExpr::Unary { op: LuaTok::Tilde, expr: inner } => {
            let v = lower_i64_expr(b, st, inner)?;
            Ok(b.ins().bnot(v))
        }
        GeneralExpr::Unary { op: LuaTok::Hash, expr: inner } => {
            if let GeneralExpr::ConstStr(cid) = &**inner {
                if let Some(cs) = st.inline_consts {
                    let len = cs.get(*cid as usize).map_or(0, Vec::len) as i64;
                    return Ok(b.ins().iconst(types::I64, len));
                }
                let ptrs = b.ins().load(
                    types::I64,
                    MemFlagsData::trusted(),
                    st.ctx_ptr,
                    JitMutatorContext::STRINGS_PTR_OFFSET,
                );
                let byte_off = i64::from(*cid)
                    .saturating_mul(core::mem::size_of::<super::super::JitStrDesc>() as i64)
                    .saturating_add(core::mem::offset_of!(super::super::JitStrDesc, len) as i64);
                let addr = b.ins().iadd_imm_s(ptrs, byte_off);
                return Ok(b.ins().load(types::I64, MemFlagsData::trusted(), addr, 0));
            }
            unreachable!()
        }
        GeneralExpr::Binary { op, lhs, rhs } => lower_i64_binary(b, st, op, lhs, rhs),
        _ => unreachable!(),
    }
}

fn lower_i64_binary(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    op: &LuaTok,
    lhs: &GeneralExpr,
    rhs: &GeneralExpr,
) -> Result<Value, JitMutatorError> {
    if matches!(op, LuaTok::FloorDiv | LuaTok::Percent) {
        let GeneralExpr::Int(d) = rhs else { unreachable!() };
        let lv = lower_i64_expr(b, st, lhs)?;
        return Ok(emit_lua_pos_const_divmod(b, lv, *d, *op == LuaTok::Percent));
    }
    if matches!(op, LuaTok::Shl | LuaTok::Shr) {
        let lv = lower_i64_expr(b, st, lhs)?;
        if let GeneralExpr::Int(sh) = rhs {
            let s = if *op == LuaTok::Shl { *sh } else { sh.saturating_neg() };
            if s <= -64 || s >= 64 {
                return Ok(b.ins().iconst(types::I64, 0));
            }
            if s == 0 {
                return Ok(lv);
            }
            return Ok(if s > 0 { b.ins().ishl_imm_u(lv, s) } else { b.ins().ushr_imm_u(lv, -s) });
        }
        let rv = lower_i64_expr(b, st, rhs)?;
        return Ok(emit_lua_shift(b, lv, rv, *op == LuaTok::Shl));
    }
    if let Some(imm_val) = try_lower_i64_binary_imm(b, st, op, lhs, rhs)? {
        return Ok(imm_val);
    }
    let lv = lower_i64_expr(b, st, lhs)?;
    let rv = lower_i64_expr(b, st, rhs)?;
    Ok(match op {
        LuaTok::Plus => b.ins().iadd(lv, rv),
        LuaTok::Minus => b.ins().isub(lv, rv),
        LuaTok::Star => b.ins().imul(lv, rv),
        LuaTok::Amp => b.ins().band(lv, rv),
        LuaTok::Pipe => b.ins().bor(lv, rv),
        LuaTok::Tilde => b.ins().bxor(lv, rv),
        _ => unreachable!(),
    })
}

fn try_lower_i64_binary_imm(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    op: &LuaTok,
    lhs: &GeneralExpr,
    rhs: &GeneralExpr,
) -> Result<Option<Value>, JitMutatorError> {
    let fits_i32 = |c: i64| i32::try_from(c).is_ok();
    let (other, imm) = match (op, lhs, rhs) {
        (LuaTok::Minus, _, GeneralExpr::Int(c)) if c.checked_neg().is_some_and(fits_i32) => {
            let lv = lower_i64_expr(b, st, lhs)?;
            return Ok(Some(b.ins().iadd_imm_s(lv, -*c)));
        }
        (
            LuaTok::Plus | LuaTok::Star | LuaTok::Amp | LuaTok::Pipe | LuaTok::Tilde,
            _,
            GeneralExpr::Int(c),
        ) if fits_i32(*c) => (lhs, *c),
        (
            LuaTok::Plus | LuaTok::Star | LuaTok::Amp | LuaTok::Pipe | LuaTok::Tilde,
            GeneralExpr::Int(c),
            _,
        ) if fits_i32(*c) => (rhs, *c),
        _ => return Ok(None),
    };
    let v = lower_i64_expr(b, st, other)?;
    Ok(Some(match op {
        LuaTok::Plus => b.ins().iadd_imm_s(v, imm),
        LuaTok::Star => b.ins().imul_imm_s(v, imm),
        LuaTok::Amp => b.ins().band_imm_u(v, imm),
        LuaTok::Pipe => b.ins().bor_imm_u(v, imm),
        LuaTok::Tilde => b.ins().bxor_imm_u(v, imm),
        _ => unreachable!(),
    }))
}

/// Try to emit a zero-tag-check integer comparison returning an `I8` boolean.
pub(in super::super) fn try_emit_i64_cmp_i8(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    op: &LuaTok,
    lhs: &GeneralExpr,
    rhs: &GeneralExpr,
) -> Result<Option<Value>, JitMutatorError> {
    let icc = match op {
        LuaTok::EqEq => IntCC::Equal,
        LuaTok::TildeEq => IntCC::NotEqual,
        LuaTok::Lt => IntCC::SignedLessThan,
        LuaTok::LtEq => IntCC::SignedLessThanOrEqual,
        LuaTok::Gt => IntCC::SignedGreaterThan,
        LuaTok::GtEq => IntCC::SignedGreaterThanOrEqual,
        _ => return Ok(None),
    };
    if !is_i64_expr(lhs, &st.is_i64_var, &st.nonneg_int_vars)
        || !is_i64_expr(rhs, &st.is_i64_var, &st.nonneg_int_vars)
    {
        return Ok(None);
    }
    let lv = lower_i64_expr(b, st, lhs)?;
    let rv = lower_i64_expr(b, st, rhs)?;
    Ok(Some(b.ins().icmp(icc, lv, rv)))
}

/// Return `true` if `stmts` contains only infallible unboxed `i64`/`f64` assignments, structured
/// `if`s over unboxed comparisons, and metadata statements (zero calls, allocations, or exits).
fn stmts_are_pure_unboxed(st: &GenClifState<'_>, stmts: &[GeneralStmt]) -> bool {
    stmts.iter().all(|s| match s {
        GeneralStmt::AssignVar { var, expr } => {
            let vu = *var as usize;
            (st.i64_vars.get(vu).copied().flatten().is_some()
                && is_i64_expr(expr, &st.is_i64_var, &st.nonneg_int_vars))
                || (st.f64_vars.get(vu).copied().flatten().is_some()
                    && super::float_ssa::is_f64_expr(expr, &st.is_f64_var, &st.nonneg_int_vars))
        }
        GeneralStmt::If { cond, then_body, else_body } => {
            matches!(cond, GeneralExpr::Binary { op, lhs, rhs }
                if matches!(op, LuaTok::EqEq | LuaTok::TildeEq | LuaTok::Lt | LuaTok::LtEq | LuaTok::Gt | LuaTok::GtEq)
                && is_i64_expr(lhs, &st.is_i64_var, &st.nonneg_int_vars)
                && is_i64_expr(rhs, &st.is_i64_var, &st.nonneg_int_vars))
                && stmts_are_pure_unboxed(st, then_body)
                && stmts_are_pure_unboxed(st, else_body)
        }
        s if s.is_meta() => true,
        _ => false,
    })
}

pub(super) fn emit_precharge_dynamic_rem(
    b: &mut FunctionBuilder<'_>,
    st: &GenClifState<'_>,
    rem: Value,
) {
    let fuel = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::FUEL_OFFSET,
    );
    let pos_fuel = b.ins().icmp_imm_s(IntCC::SignedGreaterThan, fuel, 0);
    // Loop completes iff `fuel >= 1` and `(rem as u64) < (fuel as u64)` (since trips = rem + 1).
    let enough = b.ins().icmp(IntCC::UnsignedLessThan, rem, fuel);
    let ok = b.ins().band(pos_fuel, enough);
    let (cont_b, to_b) = (b.create_block(), b.create_block());
    b.ins().brif(ok, cont_b, &[], to_b, &[]);
    b.switch_to_block(to_b);
    let zero = b.ins().iconst(types::I64, 0);
    b.ins().store(MemFlagsData::trusted(), zero, st.ctx_ptr, JitMutatorContext::FUEL_OFFSET);
    let to_st = b.ins().iconst(types::I64, crate::jit::mutator_jit::JIT_STATUS_TIMEOUT as i64);
    b.ins().store(MemFlagsData::trusted(), to_st, st.ctx_ptr, JitMutatorContext::STATUS_OFFSET);
    b.ins().jump(st.abort_block, &[BlockArg::Value(to_st)]);
    b.switch_to_block(cont_b);
    let after_rem = b.ins().isub(fuel, rem);
    let next_fuel = b.ins().iadd_imm_s(after_rem, -1);
    b.ins().store(MemFlagsData::trusted(), next_fuel, st.ctx_ptr, JitMutatorContext::FUEL_OFFSET);
}

struct BoundedModAddPlan {
    acc_var: u32,
    mod_stmt_idx: usize,
    modulus: i64,
    mul_k: i64,
    add_c: i64,
}

#[derive(Clone, Copy)]
enum SymI64 {
    /// `mul_k * loop_var + add_c` with `mul_k >= 0`, `add_c >= 0`.
    Linear { mul_k: i64, add_c: i64 },
    /// `acc_var + (mul_k * loop_var + add_c)` with `mul_k >= 0`, `add_c >= 0`.
    AccPlusLinear { acc_var: u32, mul_k: i64, add_c: i64 },
}

fn eval_sym_i64(
    expr: &GeneralExpr,
    loop_var: u32,
    acc_candidates: &[u32],
    temps: &std::collections::HashMap<u32, SymI64>,
) -> Option<SymI64> {
    match expr {
        GeneralExpr::Int(c) if *c >= 0 => Some(SymI64::Linear { mul_k: 0, add_c: *c }),
        GeneralExpr::Var(v) if *v == loop_var => Some(SymI64::Linear { mul_k: 1, add_c: 0 }),
        GeneralExpr::Var(v) => {
            if let Some(&s) = temps.get(v) {
                Some(s)
            } else if acc_candidates.contains(v) {
                Some(SymI64::AccPlusLinear { acc_var: *v, mul_k: 0, add_c: 0 })
            } else {
                None
            }
        }
        GeneralExpr::Binary { op: LuaTok::Star, lhs, rhs } => {
            let l = eval_sym_i64(lhs, loop_var, acc_candidates, temps)?;
            let r = eval_sym_i64(rhs, loop_var, acc_candidates, temps)?;
            match (l, r) {
                (SymI64::Linear { mul_k: 0, add_c: k }, SymI64::Linear { mul_k, add_c })
                | (SymI64::Linear { mul_k, add_c }, SymI64::Linear { mul_k: 0, add_c: k }) => {
                    Some(SymI64::Linear {
                        mul_k: mul_k.checked_mul(k)?,
                        add_c: add_c.checked_mul(k)?,
                    })
                }
                _ => None,
            }
        }
        GeneralExpr::Binary { op: LuaTok::Plus, lhs, rhs } => {
            let l = eval_sym_i64(lhs, loop_var, acc_candidates, temps)?;
            let r = eval_sym_i64(rhs, loop_var, acc_candidates, temps)?;
            match (l, r) {
                (
                    SymI64::Linear { mul_k: k1, add_c: c1 },
                    SymI64::Linear { mul_k: k2, add_c: c2 },
                ) => {
                    Some(SymI64::Linear { mul_k: k1.checked_add(k2)?, add_c: c1.checked_add(c2)? })
                }
                (
                    SymI64::AccPlusLinear { acc_var, mul_k: k1, add_c: c1 },
                    SymI64::Linear { mul_k: k2, add_c: c2 },
                )
                | (
                    SymI64::Linear { mul_k: k2, add_c: c2 },
                    SymI64::AccPlusLinear { acc_var, mul_k: k1, add_c: c1 },
                ) => Some(SymI64::AccPlusLinear {
                    acc_var,
                    mul_k: k1.checked_add(k2)?,
                    add_c: c1.checked_add(c2)?,
                }),
                _ => None,
            }
        }
        _ => None,
    }
}

fn find_bounded_mod_add_plan(
    loop_var: u32,
    st_c: i64,
    live_in: &[u32],
    body: &[GeneralStmt],
) -> Option<BoundedModAddPlan> {
    if st_c <= 0 {
        return None;
    }
    let mut assign_counts: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
    for s in body {
        if let GeneralStmt::AssignVar { var, .. } = s {
            *assign_counts.entry(*var).or_insert(0) += 1;
        }
    }
    let mut temps: std::collections::HashMap<u32, SymI64> = std::collections::HashMap::new();
    let mut found: Option<BoundedModAddPlan> = None;
    for (idx, s) in body.iter().enumerate() {
        if s.is_meta() {
            continue;
        }
        let GeneralStmt::AssignVar { var, expr } = s else {
            return None;
        };
        if let GeneralExpr::Binary { op: LuaTok::Percent, lhs, rhs } = expr {
            if let GeneralExpr::Int(d) = **rhs {
                if (2..=i64::MAX / 2).contains(&d)
                    && !(d as u64).is_power_of_two()
                    && live_in.contains(var)
                    && assign_counts.get(var).copied() == Some(1)
                {
                    if let Some(SymI64::AccPlusLinear { acc_var, mul_k, add_c }) =
                        eval_sym_i64(lhs, loop_var, live_in, &temps)
                    {
                        if acc_var == *var && add_c <= d {
                            found = Some(BoundedModAddPlan {
                                acc_var,
                                mod_stmt_idx: idx,
                                modulus: d,
                                mul_k,
                                add_c,
                            });
                            temps.remove(var);
                            continue;
                        }
                    }
                }
            }
        }
        if let Some(sym) = eval_sym_i64(expr, loop_var, live_in, &temps) {
            temps.insert(*var, sym);
        } else {
            temps.remove(var);
        }
    }
    found
}

fn emit_bounded_mod_add_guard(
    b: &mut FunctionBuilder<'_>,
    plan: &BoundedModAddPlan,
    acc_init: Value,
    s_raw: Value,
    rem: Value,
    st_c: i64,
) -> Value {
    let acc_ok = b.ins().icmp_imm_s(IntCC::UnsignedLessThan, acc_init, plan.modulus);
    if plan.mul_k == 0 {
        return acc_ok;
    }
    let max_i = (plan.modulus - plan.add_c) / plan.mul_k;
    let s_ge0 = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, s_raw, 0);
    let s_le = b.ins().icmp_imm_s(IntCC::SignedLessThanOrEqual, s_raw, max_i);
    let max_i_v = b.ins().iconst(types::I64, max_i);
    let span = b.ins().isub(max_i_v, s_raw);
    let max_rem = if st_c == 1 { span } else { b.ins().udiv_imm_u(span, st_c) };
    let rem_ok = b.ins().icmp(IntCC::UnsignedLessThanOrEqual, rem, max_rem);
    let c1 = b.ins().band(acc_ok, s_ge0);
    let c2 = b.ins().band(s_le, rem_ok);
    b.ins().band(c1, c2)
}

fn emit_param_accum_body(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    body: &[GeneralStmt],
    bounded_mod: Option<(usize, i64)>,
) -> Result<(), JitMutatorError> {
    for (idx, s) in body.iter().enumerate() {
        if s.is_meta() {
            continue;
        }
        if let Some((m_idx, d)) = bounded_mod {
            if idx == m_idx {
                if let GeneralStmt::AssignVar {
                    var,
                    expr: GeneralExpr::Binary { op: LuaTok::Percent, lhs, .. },
                } = s
                {
                    let sum = lower_i64_expr(b, st, lhs)?;
                    let sub = b.ins().iadd_imm_s(sum, -d);
                    let ge = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, sum, d);
                    let reduced = b.ins().select(ge, sub, sum);
                    if let Some(rv) = st.i64_vars[*var as usize] {
                        b.def_var(rv, reduced);
                        continue;
                    }
                }
            }
        }
        lower_stmt(b, st, s)?;
    }
    Ok(())
}

fn emit_accum_loop_latch(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    loop_rv: Variable,
    st_c: i64,
    body: &[GeneralStmt],
    bounded_mod: Option<(usize, i64)>,
    (hdr_b, fexit_b): (ClifBlock, ClifBlock),
) -> Result<(), JitMutatorError> {
    b.switch_to_block(hdr_b);
    let bp = b.block_params(hdr_b);
    let (cur, rem) = (bp[0], bp[1]);
    b.def_var(loop_rv, cur);
    emit_param_accum_body(b, st, body, bounded_mod)?;
    let more = b.ins().icmp_imm_s(IntCC::NotEqual, rem, 0);
    let next = b.ins().iadd_imm_s(cur, st_c);
    let next_rem = b.ins().iadd_imm_s(rem, -1);
    b.ins().brif(more, hdr_b, &[BlockArg::Value(next), BlockArg::Value(next_rem)], fexit_b, &[]);
    Ok(())
}

fn emit_param_accum_loop(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    (loop_var, loop_rv): (u32, Variable),
    (s_raw, rem, st_c): (Value, Value, i64),
    (acc_vars, live_in): (Vec<u32>, Vec<u32>),
    body: &[GeneralStmt],
    (slow_body_b, exit_b): (ClifBlock, ClifBlock),
) -> Result<(), JitMutatorError> {
    let lv = loop_var as usize;
    let (prev_flag, prev_var) = (st.is_i64_var[lv], st.i64_vars[lv]);
    let hmask = b.ins().uload8(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::HOOK_MASK_OFFSET,
    );
    let mut guard = b.ins().icmp_imm_s(IntCC::Equal, hmask, 0);
    let zero_v = b.ins().iconst(types::I64, 0);
    let mut raw_vars = Vec::with_capacity(acc_vars.len());
    for &av in &acc_vars {
        let init_raw = if live_in.contains(&av) {
            let cur_dyn = b.use_var(st.script_vars[av as usize]);
            let is_i = emit_is_int48(b, cur_dyn);
            guard = b.ins().band(guard, is_i);
            emit_unbox_int48(b, cur_dyn)
        } else {
            zero_v
        };
        let rv = b.declare_var(types::I64);
        b.def_var(rv, init_raw);
        raw_vars.push((av, rv, st.i64_vars[av as usize], st.is_i64_var[av as usize]));
    }
    let mod_plan = find_bounded_mod_add_plan(loop_var, st_c, &live_in, body);
    let (pre_b, fast_b, fexit_b) = (b.create_block(), b.create_block(), b.create_block());
    let init_args = [BlockArg::Value(s_raw), BlockArg::Value(rem)];
    b.ins().brif(guard, pre_b, &[], slow_body_b, &init_args);
    b.switch_to_block(pre_b);
    emit_precharge_dynamic_rem(b, st, rem);
    b.append_block_param(fast_b, types::I64);
    b.append_block_param(fast_b, types::I64);
    let mod_fast_b = mod_plan
        .as_ref()
        .and_then(|mp| {
            raw_vars
                .iter()
                .find(|&&(av, _, _, _)| av == mp.acc_var)
                .map(|&(_, rv, _, _)| (mp, b.use_var(rv)))
        })
        .map(|(mp, ai)| {
            let mb = b.create_block();
            b.append_block_param(mb, types::I64);
            b.append_block_param(mb, types::I64);
            let m_ok = emit_bounded_mod_add_guard(b, mp, ai, s_raw, rem, st_c);
            b.ins().brif(m_ok, mb, &init_args, fast_b, &init_args);
            (mb, mp.mod_stmt_idx, mp.modulus)
        });
    if mod_fast_b.is_none() {
        b.ins().jump(fast_b, &init_args);
    }

    st.is_i64_var[lv] = true;
    st.i64_vars[lv] = Some(loop_rv);
    for &(av, rv, _, _) in &raw_vars {
        st.i64_vars[av as usize] = Some(rv);
        st.is_i64_var[av as usize] = true;
    }
    if let Some((mb, m_idx, d)) = mod_fast_b {
        emit_accum_loop_latch(b, st, loop_rv, st_c, body, Some((m_idx, d)), (mb, fexit_b))?;
    }
    emit_accum_loop_latch(b, st, loop_rv, st_c, body, None, (fast_b, fexit_b))?;
    st.is_i64_var[lv] = prev_flag;
    st.i64_vars[lv] = prev_var;
    for &(av, _, pv, pf) in &raw_vars {
        st.i64_vars[av as usize] = pv;
        st.is_i64_var[av as usize] = pf;
    }
    b.switch_to_block(fexit_b);
    for &(av, rv, _, _) in &raw_vars {
        let final_raw = b.use_var(rv);
        let boxed = emit_box_int_fast(b, st, final_raw);
        st.write_var_boxed(b, av, boxed);
    }
    b.ins().jump(exit_b, &[]);
    Ok(())
}

/// Specialize `for i = s_c, param_n, st_c` when `param_n` passed the inline `int48` header check,
/// `ctx.hook_mask == 0`, and promoting `loop_var` to unboxed `I64` makes `body` 100% pure unboxed.
pub(super) fn try_emit_fast_param_int_loop(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    loop_var: u32,
    (s_raw, rem, st_c): (Value, Value, i64),
    body: &[GeneralStmt],
    (slow_body_b, exit_b): (ClifBlock, ClifBlock),
) -> Result<bool, JitMutatorError> {
    let lv = loop_var as usize;
    let prev_flag = st.is_i64_var[lv];
    let prev_var = st.i64_vars[lv];
    let loop_rv = b.declare_var(types::I64);
    if let Some(cands) = collect_accum_loop_candidates(st, loop_var, body) {
        emit_param_accum_loop(
            b,
            st,
            (loop_var, loop_rv),
            (s_raw, rem, st_c),
            cands,
            body,
            (slow_body_b, exit_b),
        )?;
        return Ok(true);
    }
    st.is_i64_var[lv] = true;
    st.i64_vars[lv] = Some(loop_rv);
    let ok = stmts_are_pure_unboxed(st, body);
    if !ok {
        st.is_i64_var[lv] = prev_flag;
        st.i64_vars[lv] = prev_var;
        return Ok(false);
    }
    let hmask = b.ins().uload8(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::HOOK_MASK_OFFSET,
    );
    let no_hook = b.ins().icmp_imm_s(IntCC::Equal, hmask, 0);
    let (pre_b, fast_b) = (b.create_block(), b.create_block());
    b.ins().brif(no_hook, pre_b, &[], slow_body_b, &[BlockArg::Value(s_raw), BlockArg::Value(rem)]);
    b.switch_to_block(pre_b);
    emit_precharge_dynamic_rem(b, st, rem);
    b.append_block_param(fast_b, types::I64);
    b.append_block_param(fast_b, types::I64);
    b.ins().jump(fast_b, &[BlockArg::Value(s_raw), BlockArg::Value(rem)]);

    b.switch_to_block(fast_b);
    let fbp = b.block_params(fast_b);
    let (fcur, frem) = (fbp[0], fbp[1]);
    b.def_var(loop_rv, fcur);
    for s in body {
        if !s.is_meta() {
            lower_stmt(b, st, s)?;
        }
    }
    st.is_i64_var[lv] = prev_flag;
    st.i64_vars[lv] = prev_var;
    let fmore = b.ins().icmp_imm_s(IntCC::NotEqual, frem, 0);
    let fnext = b.ins().iadd_imm_s(fcur, st_c);
    let fnext_rem = b.ins().iadd_imm_s(frem, -1);
    b.ins().brif(fmore, fast_b, &[BlockArg::Value(fnext), BlockArg::Value(fnext_rem)], exit_b, &[]);
    Ok(true)
}

fn emit_i64_for_range_rem(
    b: &mut FunctionBuilder<'_>,
    init_v: Value,
    lim_v: Value,
    step_c: i64,
) -> Value {
    let (diff, abs_s) = if step_c > 0 {
        (b.ins().isub(lim_v, init_v), step_c)
    } else {
        (b.ins().isub(init_v, lim_v), step_c.unsigned_abs() as i64)
    };
    if abs_s == 1 {
        diff
    } else {
        b.ins().udiv_imm_u(diff, abs_s)
    }
}

/// Emit a native unboxed `types::I64` numeric `for` loop when `loop_var` is promoted to `I64`.
pub(super) fn lower_unboxed_i64_for_range(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    loop_var: u32,
    start: &GeneralExpr,
    end: &GeneralExpr,
    step_c: i64,
    body: &[GeneralStmt],
) -> Result<(), JitMutatorError> {
    let ivar = st.i64_vars.get(loop_var as usize).copied().flatten().ok_or_else(|| {
        JitMutatorError::CodegenError(String::from("missing verified i64 loop var"))
    })?;
    let init_v = lower_i64_expr(b, st, start)?;
    let lim_v = lower_i64_expr(b, st, end)?;
    let icc =
        if step_c > 0 { IntCC::SignedLessThanOrEqual } else { IntCC::SignedGreaterThanOrEqual };
    let (pre_b, body_b, exit_b) = (b.create_block(), b.create_block(), b.create_block());
    let first_ok = b.ins().icmp(icc, init_v, lim_v);
    b.ins().brif(first_ok, pre_b, &[], exit_b, &[]);

    b.switch_to_block(pre_b);
    let rem = emit_i64_for_range_rem(b, init_v, lim_v, step_c);
    let pure_body = stmts_are_pure_unboxed(st, body);
    let mut precharged = false;
    if pure_body {
        let hmask = b.ins().uload8(
            types::I64,
            MemFlagsData::trusted(),
            st.ctx_ptr,
            JitMutatorContext::HOOK_MASK_OFFSET,
        );
        let no_hook = b.ins().icmp_imm_s(IntCC::Equal, hmask, 0);
        let (fast_pre_b, fast_loop_b, hook_loop_b) =
            (b.create_block(), b.create_block(), b.create_block());
        b.ins().brif(no_hook, fast_pre_b, &[], hook_loop_b, &[]);

        b.switch_to_block(fast_pre_b);
        emit_precharge_dynamic_rem(b, st, rem);
        b.append_block_param(fast_loop_b, types::I64);
        b.append_block_param(fast_loop_b, types::I64);
        b.ins().jump(fast_loop_b, &[BlockArg::Value(init_v), BlockArg::Value(rem)]);

        b.switch_to_block(fast_loop_b);
        let fbp = b.block_params(fast_loop_b);
        let (fcur, frem) = (fbp[0], fbp[1]);
        b.def_var(ivar, fcur);
        for s in body {
            if !s.is_meta() {
                lower_stmt(b, st, s)?;
            }
        }
        let fmore = b.ins().icmp_imm_s(IntCC::NotEqual, frem, 0);
        let fnext = b.ins().iadd_imm_s(fcur, step_c);
        let fnext_rem = b.ins().iadd_imm_s(frem, -1);
        b.ins().brif(
            fmore,
            fast_loop_b,
            &[BlockArg::Value(fnext), BlockArg::Value(fnext_rem)],
            exit_b,
            &[],
        );

        b.switch_to_block(hook_loop_b);
    } else if let (GeneralExpr::Int(s_c), GeneralExpr::Int(e_c)) = (start, end) {
        if step_c > 0 && *e_c >= *s_c {
            let trips = (*e_c as i128 - *s_c as i128) / (step_c as i128) + 1;
            if (1..=1024).contains(&trips) {
                emit_fuel_check_n(b, st, trips as i64);
                precharged = true;
            }
        }
    }
    b.append_block_param(body_b, types::I64);
    b.append_block_param(body_b, types::I64);
    b.ins().jump(body_b, &[BlockArg::Value(init_v), BlockArg::Value(rem)]);

    b.switch_to_block(body_b);
    if !precharged {
        emit_fuel_check_n(b, st, 1);
    }
    let bp = b.block_params(body_b);
    let (cur, cur_rem) = (bp[0], bp[1]);
    b.def_var(ivar, cur);
    st.loop_exit_stack.push(exit_b);
    for s in body {
        lower_stmt(b, st, s)?;
    }
    st.loop_exit_stack.pop();
    let has_more = b.ins().icmp_imm_s(IntCC::NotEqual, cur_rem, 0);
    let next = b.ins().iadd_imm_s(cur, step_c);
    let next_rem = b.ins().iadd_imm_s(cur_rem, -1);
    b.ins().brif(
        has_more,
        body_b,
        &[BlockArg::Value(next), BlockArg::Value(next_rem)],
        exit_b,
        &[],
    );

    b.switch_to_block(exit_b);
    Ok(())
}

fn collect_read_vars_not_written(expr: &GeneralExpr, written: &[u32], out: &mut Vec<u32>) {
    match expr {
        GeneralExpr::Var(v) => {
            if !written.contains(v) && !out.contains(v) {
                out.push(*v);
            }
        }
        GeneralExpr::SingleVal(inner) | GeneralExpr::Unary { expr: inner, .. } => {
            collect_read_vars_not_written(inner, written, out);
        }
        GeneralExpr::Binary { lhs, rhs, .. } | GeneralExpr::TableGet { table: lhs, key: rhs } => {
            collect_read_vars_not_written(lhs, written, out);
            collect_read_vars_not_written(rhs, written, out);
        }
        GeneralExpr::BuiltinCall { args, .. } => {
            for a in args {
                collect_read_vars_not_written(a, written, out);
            }
        }
        _ => {}
    }
}

fn collect_accum_loop_candidates(
    st: &GenClifState<'_>,
    loop_var: u32,
    body: &[GeneralStmt],
) -> Option<(Vec<u32>, Vec<u32>)> {
    let real_count = body.iter().filter(|s| !s.is_meta()).count();
    if real_count == 0 || real_count > 4 {
        return None;
    }
    let mut acc_vars: Vec<u32> = Vec::with_capacity(4);
    let mut written: Vec<u32> = vec![loop_var];
    let mut live_in: Vec<u32> = Vec::with_capacity(4);
    for s in body.iter().filter(|s| !s.is_meta()) {
        let GeneralStmt::AssignVar { var, expr } = s else {
            return None;
        };
        let vu = *var as usize;
        if *var == loop_var || vu >= st.script_vars.len() || st.is_f64_var[vu] || st.is_i64_var[vu]
        {
            return None;
        }
        collect_read_vars_not_written(expr, &written, &mut live_in);
        if !written.contains(var) {
            written.push(*var);
        }
        if !acc_vars.contains(var) {
            acc_vars.push(*var);
        }
    }
    if acc_vars.is_empty() || acc_vars.len() > 4 {
        return None;
    }
    let mut trial_i64 = st.is_i64_var.clone();
    trial_i64[loop_var as usize] = true;
    for &av in &acc_vars {
        trial_i64[av as usize] = true;
    }
    for s in body.iter().filter(|s| !s.is_meta()) {
        let GeneralStmt::AssignVar { expr, .. } = s else { unreachable!() };
        if !is_i64_expr(expr, &trial_i64, &st.nonneg_int_vars) {
            return None;
        }
    }
    Some((acc_vars, live_in))
}

/// Try to unbox up to 4 `DynVal`-initialized integer accumulators around a rotated `ForRange`
/// loop (`local acc = #buf; for i = 1, 1000 do acc = (acc * K + C) & M end`), checking each
/// live-in accumulator's inline `int48` tag once before the loop so the hot body runs in raw `I64`.
pub(in super::super) fn try_emit_unboxed_accum_int_loop(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    loop_var: u32,
    (start_v, end_v, step_c): (Value, Value, i64),
    precharged_fuel: bool,
    body: &[GeneralStmt],
    exit_b: ClifBlock,
) -> Result<bool, JitMutatorError> {
    let Some((acc_vars, live_in)) = collect_accum_loop_candidates(st, loop_var, body) else {
        return Ok(false);
    };

    let has_iters = b.ins().icmp(IntCC::UnsignedLessThanOrEqual, start_v, end_v);
    let (guard_b, fast_body_b, fast_exit_b, slow_b) =
        (b.create_block(), b.create_block(), b.create_block(), b.create_block());
    b.ins().brif(has_iters, guard_b, &[], exit_b, &[]);

    b.switch_to_block(guard_b);
    let zero_v = b.ins().iconst(types::I64, 0);
    let start_raw = emit_unbox_int48(b, start_v);
    let end_raw = emit_unbox_int48(b, end_v);
    let mut all_unboxed: Option<Value> = None;
    let mut raw_vars: Vec<(u32, Variable, Option<Variable>, bool)> =
        Vec::with_capacity(acc_vars.len());
    for &av in &acc_vars {
        let init_raw = if live_in.contains(&av) {
            let cur_dyn = b.use_var(st.script_vars[av as usize]);
            let ok = emit_is_int48(b, cur_dyn);
            all_unboxed = Some(match all_unboxed {
                Some(prev) => b.ins().band(prev, ok),
                None => ok,
            });
            emit_unbox_int48(b, cur_dyn)
        } else {
            zero_v
        };
        let rv = b.declare_var(types::I64);
        b.def_var(rv, init_raw);
        raw_vars.push((av, rv, st.i64_vars[av as usize], st.is_i64_var[av as usize]));
    }
    let loop_rv = b.declare_var(types::I64);
    b.def_var(loop_rv, start_raw);
    let prev_loop_iv = st.i64_vars[loop_var as usize];
    let prev_loop_flag = st.is_i64_var[loop_var as usize];
    let guard_cond = all_unboxed.unwrap_or_else(|| b.ins().iconst(types::I8, 1));
    b.append_block_param(fast_body_b, types::I64);
    b.ins().brif(guard_cond, fast_body_b, &[BlockArg::Value(start_raw)], slow_b, &[]);

    b.switch_to_block(fast_body_b);
    if !precharged_fuel {
        emit_fuel_check_n(b, st, 1);
    }
    let cur_i = b.block_params(fast_body_b)[0];
    b.def_var(loop_rv, cur_i);
    st.i64_vars[loop_var as usize] = Some(loop_rv);
    st.is_i64_var[loop_var as usize] = true;
    for &(av, rv, _, _) in &raw_vars {
        st.i64_vars[av as usize] = Some(rv);
        st.is_i64_var[av as usize] = true;
    }
    for s in body {
        lower_stmt(b, st, s)?;
    }
    st.i64_vars[loop_var as usize] = prev_loop_iv;
    st.is_i64_var[loop_var as usize] = prev_loop_flag;
    for &(av, _, prev_v, prev_f) in &raw_vars {
        st.i64_vars[av as usize] = prev_v;
        st.is_i64_var[av as usize] = prev_f;
    }
    let next_i = b.ins().iadd_imm_s(cur_i, step_c);
    let cont = b.ins().icmp(IntCC::SignedLessThanOrEqual, next_i, end_raw);
    b.ins().brif(cont, fast_body_b, &[BlockArg::Value(next_i)], fast_exit_b, &[]);

    b.switch_to_block(fast_exit_b);
    for &(av, rv, _, _) in &raw_vars {
        let final_raw = b.use_var(rv);
        let boxed = emit_box_int_fast(b, st, final_raw);
        b.def_var(st.script_vars[av as usize], boxed);
    }
    b.ins().jump(exit_b, &[]);

    b.switch_to_block(slow_b);
    emit_slow_rotated_body(b, st, loop_var, (start_v, end_v, step_c), precharged_fuel, body, exit_b)
}

fn emit_slow_rotated_body(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    loop_var: u32,
    (start_v, end_v, step_c): (Value, Value, i64),
    precharged_fuel: bool,
    body: &[GeneralStmt],
    exit_b: ClifBlock,
) -> Result<bool, JitMutatorError> {
    let slow_body_b = b.create_block();
    b.append_block_param(slow_body_b, types::I64);
    b.ins().jump(slow_body_b, &[BlockArg::Value(start_v)]);
    b.switch_to_block(slow_body_b);
    if !precharged_fuel {
        emit_fuel_check_n(b, st, 1);
    }
    let s_cur = b.block_params(slow_body_b)[0];
    b.def_var(st.script_vars[loop_var as usize], s_cur);
    st.loop_exit_stack.push(exit_b);
    for s in body {
        lower_stmt(b, st, s)?;
    }
    st.loop_exit_stack.pop();
    let s_next = b.ins().iadd_imm_s(s_cur, step_c);
    let s_cont = b.ins().icmp(IntCC::SignedLessThanOrEqual, s_next, end_v);
    b.ins().brif(s_cont, slow_body_b, &[BlockArg::Value(s_next)], exit_b, &[]);
    Ok(true)
}
