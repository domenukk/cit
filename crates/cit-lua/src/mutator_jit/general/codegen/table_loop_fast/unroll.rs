//! 4×-unrolled main-loop prefix for hoisted dense table loops (`table_loop_fast`).
//!
//! Pre-validates all `TableGet` NaN-box tags across 4 consecutive elements (`[base + 0..32]`) in a
//! single combined branch before any `scalar_vars` mutation or `TableSet` store executes. If any
//! of the 4 elements fails its tag guard, execution falls back with untouched loop state to the
//! 1-element scalar tail loop (`scalar_loop_b`), preserving exact iteration-point bailout,
//! left-to-right IEEE-754 float accumulation order, and table aliasing semantics.

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    types, Block as ClifBlock, BlockArg, InstBuilder, MemFlagsData, Value,
};
use cranelift_frontend::FunctionBuilder;

use super::super::super::dense_table_analysis::{DenseTableLoopPlan, ScalarKind};
use super::super::super::{GeneralExpr, GeneralStmt, INT48_PREFIX_VAL, NAN_TAG_START};
use super::super::float_ssa::emit_box_f64;
use super::super::int_ssa::{emit_lua_pos_const_divmod, emit_lua_shift};
use super::super::loops::{emit_is_int48, emit_unbox_int48};
use super::{HoistedTableRegs, ScalarVarMap};
use crate::jit::mutator_jit::lua_parser::LuaTok;
use crate::jit::mutator_jit::JitMutatorError;

const UNROLL_WIDTH: usize = 4;
const MIN_REM_FOR_UNROLL4: i64 = (UNROLL_WIDTH as i64) - 1;
const ELEM_STRIDE_BYTES: i32 = 8;

type PreloadedReads = Vec<(u32, [Value; UNROLL_WIDTH], ScalarKind)>;

struct UnrollLaneCtx<'a> {
    loop_var: u32,
    cur_i: Value,
    base_off: Value,
    disp: i32,
    lane: usize,
    plan: &'a DenseTableLoopPlan,
    scalar_vars: &'a ScalarVarMap,
    hoisted: &'a [HoistedTableRegs],
    preloaded: &'a PreloadedReads,
}

/// Emits a 4×-unrolled loop prefix before `scalar_loop_b(cur_i, cur_rem)`, jumping directly to
/// `fexit_b` when `rem + 1` is an exact multiple of 4 and handing any `1..=3` remainder (or cold
/// tag-mismatch 4-tuple) to `scalar_loop_b`.
pub(super) fn emit_unrolled4_prefix(
    b: &mut FunctionBuilder<'_>,
    plan: &DenseTableLoopPlan,
    (loop_var, s_raw, rem): (u32, Value, Value),
    body: &[GeneralStmt],
    (scalar_vars, hoisted): (&ScalarVarMap, &[HoistedTableRegs]),
    (scalar_loop_b, fexit_b): (ClifBlock, ClifBlock),
) -> Result<(), JitMutatorError> {
    let has_4 = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, rem, MIN_REM_FOR_UNROLL4);
    let (u4_hdr_b, u4_body_b, u4_tail_b) = (b.create_block(), b.create_block(), b.create_block());
    b.append_block_param(u4_hdr_b, types::I64);
    b.append_block_param(u4_hdr_b, types::I64);
    let init_args = [BlockArg::Value(s_raw), BlockArg::Value(rem)];
    b.ins().brif(has_4, u4_hdr_b, &init_args, scalar_loop_b, &init_args);

    b.switch_to_block(u4_hdr_b);
    let hbp = b.block_params(u4_hdr_b).to_vec();
    let (u_i, u_rem) = (hbp[0], hbp[1]);
    let idx0 = b.ins().iadd_imm_s(u_i, -1);
    let base_off = b.ins().ishl_imm_u(idx0, 3);
    let (preloaded, tags_ok) = preload_and_check_4_lanes(b, plan, hoisted, base_off)?;
    if let Some(ok_cond) = tags_ok {
        let fallback_args = [BlockArg::Value(u_i), BlockArg::Value(u_rem)];
        b.ins().brif(ok_cond, u4_body_b, &[], scalar_loop_b, &fallback_args);
    } else {
        b.ins().jump(u4_body_b, &[]);
    }

    b.switch_to_block(u4_body_b);
    let pref_v = b.ins().iconst(types::I64, INT48_PREFIX_VAL as i64);
    for lane in 0..UNROLL_WIDTH {
        let cur_i = if lane == 0 { u_i } else { b.ins().iadd_imm_s(u_i, lane as i64) };
        let lctx = UnrollLaneCtx {
            loop_var,
            cur_i,
            base_off,
            disp: (lane as i32) * ELEM_STRIDE_BYTES,
            lane,
            plan,
            scalar_vars,
            hoisted,
            preloaded: &preloaded,
        };
        emit_unrolled_lane_body(b, body, pref_v, &lctx)?;
    }
    let next_i = b.ins().iadd_imm_s(u_i, UNROLL_WIDTH as i64);
    let next_rem = b.ins().iadd_imm_s(u_rem, -(UNROLL_WIDTH as i64));
    let more_4 = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, next_rem, MIN_REM_FOR_UNROLL4);
    let next_args = [BlockArg::Value(next_i), BlockArg::Value(next_rem)];
    b.ins().brif(more_4, u4_hdr_b, &next_args, u4_tail_b, &[]);

    b.switch_to_block(u4_tail_b);
    let has_tail = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, next_rem, 0);
    b.ins().brif(has_tail, scalar_loop_b, &next_args, fexit_b, &[]);
    Ok(())
}

fn preload_and_check_4_lanes(
    b: &mut FunctionBuilder<'_>,
    plan: &DenseTableLoopPlan,
    hoisted: &[HoistedTableRegs],
    base_off: Value,
) -> Result<(PreloadedReads, Option<Value>), JitMutatorError> {
    let mut preloaded = Vec::new();
    let mut all_ok: Option<Value> = None;
    let mut nan_s_opt: Option<Value> = None;
    for ti in &plan.tables {
        let Some(rk) = ti.read_kind else {
            continue;
        };
        let h = hoisted.iter().find(|h| h.var == ti.var).ok_or_else(|| {
            JitMutatorError::CodegenError(String::from("missing hoisted table reg"))
        })?;
        let base_addr = b.ins().iadd(h.arr_ptr, base_off);
        let zero_dummy = b.ins().iconst(types::I64, 0);
        let mut vals = [zero_dummy; UNROLL_WIDTH];
        for (lane, slot) in vals.iter_mut().enumerate() {
            let disp = (lane as i32) * ELEM_STRIDE_BYTES;
            let raw = b.ins().load(types::I64, MemFlagsData::trusted(), base_addr, disp);
            let (val, ok) = match rk {
                ScalarKind::Float => {
                    let nan_s = *nan_s_opt
                        .get_or_insert_with(|| b.ins().iconst(types::I64, NAN_TAG_START as i64));
                    let is_f = b.ins().icmp(IntCC::UnsignedLessThan, raw, nan_s);
                    let fv = b.ins().bitcast(types::F64, MemFlagsData::new(), raw);
                    (fv, is_f)
                }
                ScalarKind::Int => (emit_unbox_int48(b, raw), emit_is_int48(b, raw)),
            };
            *slot = val;
            all_ok = Some(match all_ok {
                None => ok,
                Some(prev) => b.ins().band(prev, ok),
            });
        }
        preloaded.push((ti.var, vals, rk));
    }
    Ok((preloaded, all_ok))
}

fn emit_unrolled_lane_body(
    b: &mut FunctionBuilder<'_>,
    body: &[GeneralStmt],
    pref_v: Value,
    lctx: &UnrollLaneCtx<'_>,
) -> Result<(), JitMutatorError> {
    for (idx, s) in body.iter().enumerate() {
        if s.is_meta() {
            continue;
        }
        match s {
            GeneralStmt::AssignVar { var, expr } => {
                let (cv, kind) = lctx.scalar_vars[var];
                if let Some(&(_, _, d)) =
                    lctx.plan.bounded_mods.iter().find(|&&(mi, _, _)| mi == idx)
                {
                    if let GeneralExpr::Binary { op: LuaTok::Percent, lhs, .. } = expr {
                        let (sum_v, _) = emit_lane_expr(b, lhs, lctx)?;
                        let sub = b.ins().iadd_imm_s(sum_v, -d);
                        let ge = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, sum_v, d);
                        let reduced = b.ins().select(ge, sub, sum_v);
                        b.def_var(cv, reduced);
                        continue;
                    }
                }
                let (ev, ek) = emit_lane_expr(b, expr, lctx)?;
                let coerced = if kind == ScalarKind::Float && ek == ScalarKind::Int {
                    b.ins().fcvt_from_sint(types::F64, ev)
                } else {
                    ev
                };
                b.def_var(cv, coerced);
            }
            GeneralStmt::TableSet { table: GeneralExpr::Var(tv), val, .. } => {
                let (ev, ek) = emit_lane_expr(b, val, lctx)?;
                let bits = match ek {
                    ScalarKind::Float => emit_box_f64(b, ev),
                    ScalarKind::Int => b.ins().bor(ev, pref_v),
                };
                if let Some(h) = lctx.hoisted.iter().find(|h| h.var == *tv) {
                    let base_addr = b.ins().iadd(h.arr_ptr, lctx.base_off);
                    b.ins().store(MemFlagsData::trusted(), bits, base_addr, lctx.disp);
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn emit_lane_expr(
    b: &mut FunctionBuilder<'_>,
    expr: &GeneralExpr,
    lctx: &UnrollLaneCtx<'_>,
) -> Result<(Value, ScalarKind), JitMutatorError> {
    match expr {
        GeneralExpr::Int(i) => Ok((b.ins().iconst(types::I64, *i), ScalarKind::Int)),
        GeneralExpr::FloatBits(bits) => {
            let canon = super::super::super::fast_types::encode_f64(f64::from_bits(*bits));
            let v = b.ins().iconst(types::I64, canon as i64);
            Ok((b.ins().bitcast(types::F64, MemFlagsData::new(), v), ScalarKind::Float))
        }
        GeneralExpr::SingleVal(inner) => emit_lane_expr(b, inner, lctx),
        GeneralExpr::Var(v) if *v == lctx.loop_var => Ok((lctx.cur_i, ScalarKind::Int)),
        GeneralExpr::Var(v) => {
            let (cv, k) = lctx.scalar_vars[v];
            Ok((b.use_var(cv), k))
        }
        GeneralExpr::TableGet { table, .. } => {
            let GeneralExpr::Var(tv) = &**table else {
                return Err(JitMutatorError::CodegenError(String::from("non-var hoisted table")));
            };
            let &(_, ref vals, rk) =
                lctx.preloaded.iter().find(|&&(v, _, _)| v == *tv).ok_or_else(|| {
                    JitMutatorError::CodegenError(String::from("missing preloaded table"))
                })?;
            Ok((vals[lctx.lane], rk))
        }
        GeneralExpr::Unary { op: LuaTok::Minus, expr: inner } => {
            let (v, k) = emit_lane_expr(b, inner, lctx)?;
            Ok(match k {
                ScalarKind::Float => (b.ins().fneg(v), ScalarKind::Float),
                ScalarKind::Int => (b.ins().ineg(v), ScalarKind::Int),
            })
        }
        GeneralExpr::Unary { op: LuaTok::Tilde, expr: inner } => {
            let (v, _) = emit_lane_expr(b, inner, lctx)?;
            Ok((b.ins().bnot(v), ScalarKind::Int))
        }
        GeneralExpr::Binary { op, lhs, rhs } => emit_lane_binary(b, op, lhs, rhs, lctx),
        _ => {
            Err(JitMutatorError::CodegenError(String::from("unexpected expr in dense table loop")))
        }
    }
}

fn emit_lane_binary(
    b: &mut FunctionBuilder<'_>,
    op: &LuaTok,
    lhs: &GeneralExpr,
    rhs: &GeneralExpr,
    lctx: &UnrollLaneCtx<'_>,
) -> Result<(Value, ScalarKind), JitMutatorError> {
    let (lv, lk) = emit_lane_expr(b, lhs, lctx)?;
    if matches!(op, LuaTok::FloorDiv | LuaTok::Percent) {
        let GeneralExpr::Int(d) = *rhs else {
            return Err(JitMutatorError::CodegenError(String::from("non-const divmod")));
        };
        return Ok((emit_lua_pos_const_divmod(b, lv, d, *op == LuaTok::Percent), ScalarKind::Int));
    }
    let (rv, rk) = emit_lane_expr(b, rhs, lctx)?;
    if *op == LuaTok::Slash || lk == ScalarKind::Float || rk == ScalarKind::Float {
        let lf = if lk == ScalarKind::Int { b.ins().fcvt_from_sint(types::F64, lv) } else { lv };
        let rf = if rk == ScalarKind::Int { b.ins().fcvt_from_sint(types::F64, rv) } else { rv };
        let fv = match op {
            LuaTok::Plus => b.ins().fadd(lf, rf),
            LuaTok::Minus => b.ins().fsub(lf, rf),
            LuaTok::Star => b.ins().fmul(lf, rf),
            _ => b.ins().fdiv(lf, rf),
        };
        return Ok((fv, ScalarKind::Float));
    }
    let iv = match op {
        LuaTok::Plus => b.ins().iadd(lv, rv),
        LuaTok::Minus => b.ins().isub(lv, rv),
        LuaTok::Star => b.ins().imul(lv, rv),
        LuaTok::Amp => b.ins().band(lv, rv),
        LuaTok::Pipe => b.ins().bor(lv, rv),
        LuaTok::Tilde => b.ins().bxor(lv, rv),
        LuaTok::Shl => emit_lua_shift(b, lv, rv, true),
        LuaTok::Shr => emit_lua_shift(b, lv, rv, false),
        _ => {
            return Err(JitMutatorError::CodegenError(String::from(
                "unexpected binop in dense table loop",
            )));
        }
    };
    Ok((iv, ScalarKind::Int))
}
