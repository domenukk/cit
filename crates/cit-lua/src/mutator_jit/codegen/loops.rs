//! Loop statement lowering (`RepeatUntil`, 1-block fuel-precharged rotated `ForRange`, and
//! wrap-safe general `ForRange`) for [`super::MutatorClifState`].

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{types, InstBuilder, Value};
use cranelift_frontend::{FunctionBuilder, Variable};

use super::super::codegen_expr::lower_expr;
use super::super::range_analysis::{
    clear_written_vars_buf_rel_hi, expr_buf_rel_hi, expr_interval,
    stmts_have_loop_exit_or_var_write, stmts_may_shrink_buf, IntInterval,
};
use super::super::{JitMutatorError, MutatorExpr, MutatorStmt};
use super::{lower_stmt, MutatorClifState};

pub(super) fn lower_while_stmt(
    b: &mut FunctionBuilder<'_>,
    st: &mut MutatorClifState,
    cond: &MutatorExpr,
    body: &[MutatorStmt],
) -> Result<(), JitMutatorError> {
    if stmts_may_shrink_buf(body) {
        st.min_buf_len = 0;
        st.buf_rel_hi.fill(None);
    } else {
        clear_written_vars_buf_rel_hi(body, &mut st.buf_rel_hi);
    }
    let saved_min_len = st.min_buf_len;
    let saved_rel = st.buf_rel_hi.clone();
    let (hdr_b, body_b) = (b.create_block(), b.create_block());
    let (check_exit_b, exit_b) = (b.create_block(), b.create_block());
    b.ins().jump(hdr_b, &[]);
    b.switch_to_block(hdr_b);
    let fuel = b.use_var(st.fuel_var);
    let next_fuel = b.ins().iadd_imm_s(fuel, -1);
    b.def_var(st.fuel_var, next_fuel);
    let fuel_ok = b.ins().icmp_imm_s(IntCC::SignedGreaterThan, next_fuel, 0);
    let cval = lower_expr(b, st, cond)?;
    let cond_ok = b.ins().icmp_imm_s(IntCC::NotEqual, cval, 0);
    let keep_going = b.ins().band(fuel_ok, cond_ok);
    b.ins().brif(keep_going, body_b, &[], check_exit_b, &[]);
    b.switch_to_block(check_exit_b);
    let out_of_fuel = b.ins().icmp_imm_s(IntCC::SignedLessThanOrEqual, next_fuel, 0);
    b.ins().brif(out_of_fuel, st.timeout_block, &[], exit_b, &[]);
    b.switch_to_block(body_b);
    st.loop_exit_stack.push(exit_b);
    st.loop_continue_stack.push(hdr_b);
    for s in body {
        lower_stmt(b, st, s)?;
    }
    st.loop_continue_stack.pop();
    st.loop_exit_stack.pop();
    b.ins().jump(hdr_b, &[]);
    b.switch_to_block(exit_b);
    st.min_buf_len = saved_min_len;
    st.buf_rel_hi = saved_rel;
    Ok(())
}

pub(super) fn lower_repeat_until_stmt(
    b: &mut FunctionBuilder<'_>,
    st: &mut MutatorClifState,
    body: &[MutatorStmt],
    cond: &MutatorExpr,
) -> Result<(), JitMutatorError> {
    if stmts_may_shrink_buf(body) {
        st.min_buf_len = 0;
        st.buf_rel_hi.fill(None);
    } else {
        clear_written_vars_buf_rel_hi(body, &mut st.buf_rel_hi);
    }
    let saved_min_len = st.min_buf_len;
    let saved_rel = st.buf_rel_hi.clone();
    let (hdr_b, body_b, cond_b, exit_b) =
        (b.create_block(), b.create_block(), b.create_block(), b.create_block());
    b.ins().jump(hdr_b, &[]);
    b.switch_to_block(hdr_b);
    let fuel = b.use_var(st.fuel_var);
    let next_fuel = b.ins().iadd_imm_s(fuel, -1);
    b.def_var(st.fuel_var, next_fuel);
    let fuel_ok = b.ins().icmp_imm_s(IntCC::SignedGreaterThan, next_fuel, 0);
    b.ins().brif(fuel_ok, body_b, &[], st.timeout_block, &[]);
    b.switch_to_block(body_b);
    st.loop_exit_stack.push(exit_b);
    st.loop_continue_stack.push(cond_b);
    for s in body {
        lower_stmt(b, st, s)?;
    }
    st.loop_continue_stack.pop();
    st.loop_exit_stack.pop();
    b.ins().jump(cond_b, &[]);
    b.switch_to_block(cond_b);
    let cval = lower_expr(b, st, cond)?;
    let cond_true = b.ins().icmp_imm_s(IntCC::NotEqual, cval, 0);
    b.ins().brif(cond_true, exit_b, &[], hdr_b, &[]);
    b.switch_to_block(exit_b);
    st.min_buf_len = saved_min_len;
    st.buf_rel_hi = saved_rel;
    Ok(())
}

/// Lower an innermost exit-free `ForRange` with `step == Const(c)` (`c > 0`):
/// precharges exact dynamic `trips` fuel once in the preheader (overflow-safe across `i64::MIN..=i64::MAX`)
/// and rotates the loop into a single tight `do { body; i += c } while (i <= end)` block.
fn lower_rotated_pos_step_for_range(
    b: &mut FunctionBuilder<'_>,
    st: &mut MutatorClifState,
    (var, loop_v, counter_v): (u32, Variable, Variable),
    (start_val, end_val, step_c): (Value, Value, i64),
    (no_i64_wrap, writes_var, s_lo, e_hi, end_rel): (bool, bool, i64, i64, Option<i64>),
    body: &[MutatorStmt],
) -> Result<(), JitMutatorError> {
    let precharge_b = b.create_block();
    let empty_b = b.create_block();
    let body_b = b.create_block();
    let exit_b = b.create_block();

    b.def_var(counter_v, start_val);
    let has_trips = b.ins().icmp(IntCC::SignedLessThanOrEqual, start_val, end_val);
    b.ins().brif(has_trips, precharge_b, &[], empty_b, &[]);

    b.switch_to_block(empty_b);
    let efuel = b.use_var(st.fuel_var);
    let enext = b.ins().iadd_imm_s(efuel, -1);
    b.def_var(st.fuel_var, enext);
    let eok = b.ins().icmp_imm_s(IntCC::SignedGreaterThan, enext, 0);
    b.ins().brif(eok, exit_b, &[], st.timeout_block, &[]);

    b.switch_to_block(precharge_b);
    // Unsigned exact distance `diff_u = end_val - start_val` in `0..=u64::MAX`; `trips = q_u + 1`.
    let diff_u = b.ins().isub(end_val, start_val);
    let q_u = if step_c == 1 {
        diff_u
    } else if (step_c as u64).is_power_of_two() {
        b.ins().ushr_imm_u(diff_u, i64::from(step_c.trailing_zeros()))
    } else {
        b.ins().udiv_imm_u(diff_u, step_c)
    };
    let fuel = b.use_var(st.fuel_var);
    let fuel_ge2 = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, fuel, 2);
    let budget_m1 = b.ins().iadd_imm_s(fuel, -1);
    let fits_budget = b.ins().icmp(IntCC::UnsignedLessThan, q_u, budget_m1);
    let enough_fuel = b.ins().band(fuel_ge2, fits_budget);
    let next_fuel = b.ins().isub(budget_m1, q_u);
    b.def_var(st.fuel_var, next_fuel);
    b.ins().brif(enough_fuel, body_b, &[], st.timeout_block, &[]);

    b.switch_to_block(body_b);
    let cur_i = b.use_var(counter_v);
    b.def_var(loop_v, cur_i);

    let saved_iv = st.var_intervals.get(var as usize).copied();
    if !writes_var {
        if let Some(slot) = st.buf_rel_hi.get_mut(var as usize) {
            *slot = end_rel;
        }
        if s_lo >= 1 && s_lo <= e_hi {
            if let Some(slot) = st.var_intervals.get_mut(var as usize) {
                *slot = IntInterval::new(s_lo, e_hi);
            }
        }
    }
    for s in body {
        lower_stmt(b, st, s)?;
    }
    if let (Some(prev), Some(slot)) = (saved_iv, st.var_intervals.get_mut(var as usize)) {
        *slot = prev;
    }

    let next_i = b.ins().iadd_imm_s(cur_i, step_c);
    b.def_var(counter_v, next_i);
    let cont = if no_i64_wrap {
        b.ins().icmp(IntCC::SignedLessThanOrEqual, next_i, end_val)
    } else {
        let rem_u = b.ins().isub(end_val, cur_i);
        b.ins().icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, rem_u, step_c)
    };
    b.ins().brif(cont, body_b, &[], exit_b, &[]);

    b.switch_to_block(exit_b);
    Ok(())
}

pub(super) fn lower_for_range_stmt(
    b: &mut FunctionBuilder<'_>,
    st: &mut MutatorClifState,
    var: u32,
    (start, end, step): (&MutatorExpr, &MutatorExpr, &MutatorExpr),
    body: &[MutatorStmt],
) -> Result<(), JitMutatorError> {
    let s_iv = expr_interval(start, &st.var_intervals);
    let e_iv = expr_interval(end, &st.var_intervals);
    let mut end_rel = expr_buf_rel_hi(end, &st.buf_rel_hi, &st.var_intervals);
    let start_val = lower_expr(b, st, start)?;
    let end_val = lower_expr(b, st, end)?;
    let step_val = lower_expr(b, st, step)?;

    if stmts_may_shrink_buf(body) {
        st.min_buf_len = 0;
        st.buf_rel_hi.fill(None);
        end_rel = None;
    } else {
        clear_written_vars_buf_rel_hi(body, &mut st.buf_rel_hi);
    }
    let saved_min_len = st.min_buf_len;
    let mut post_rel = st.buf_rel_hi.clone();
    if let Some(slot) = post_rel.get_mut(var as usize) {
        *slot = None;
    }

    let loop_v = *st
        .script_vars
        .get(var as usize)
        .ok_or_else(|| JitMutatorError::CodegenError(format!("unknown loop var {var}")))?;
    let counter_v = st.alloc_temp_var(b);
    let (has_loop_or_exit, writes_var) = stmts_have_loop_exit_or_var_write(body, var);

    if let MutatorExpr::Const(c) = step {
        if *c > 0 && !has_loop_or_exit {
            let no_wrap = e_iv.hi <= i64::MAX - *c;
            lower_rotated_pos_step_for_range(
                b,
                st,
                (var, loop_v, counter_v),
                (start_val, end_val, *c),
                (no_wrap, writes_var, s_iv.lo, e_iv.hi, end_rel),
                body,
            )?;
            st.min_buf_len = saved_min_len;
            st.buf_rel_hi = post_rel;
            return Ok(());
        }
    }

    lower_general_for_range(
        b,
        st,
        (var, loop_v, counter_v),
        (start_val, end_val, step, step_val),
        (writes_var, s_iv.lo, e_iv.hi, end_rel),
        body,
    )?;
    st.min_buf_len = saved_min_len;
    st.buf_rel_hi = post_rel;
    Ok(())
}

/// Lower a general `ForRange` (negative/dynamic step, nested loop, or early exit) with per-iteration
/// fuel checks and PUC-Rio Lua 5.4 wrap-safe `maxinteger`/`mininteger` termination.
fn lower_general_for_range(
    b: &mut FunctionBuilder<'_>,
    st: &mut MutatorClifState,
    (var, loop_v, counter_v): (u32, Variable, Variable),
    (start_val, end_val, step_expr, step_val): (Value, Value, &MutatorExpr, Value),
    (writes_var, s_lo, e_hi, end_rel): (bool, i64, i64, Option<i64>),
    body: &[MutatorStmt],
) -> Result<(), JitMutatorError> {
    let (hdr_b, body_b, latch_b, exit_b) =
        (b.create_block(), b.create_block(), b.create_block(), b.create_block());
    b.def_var(counter_v, start_val);
    let init_ok = match step_expr {
        MutatorExpr::Const(c) if *c >= 0 => {
            b.ins().icmp(IntCC::SignedLessThanOrEqual, start_val, end_val)
        }
        MutatorExpr::Const(_) => b.ins().icmp(IntCC::SignedGreaterThanOrEqual, start_val, end_val),
        _ => {
            let neg = b.ins().icmp_imm_s(IntCC::SignedLessThan, step_val, 0);
            let le = b.ins().icmp(IntCC::SignedLessThanOrEqual, start_val, end_val);
            let ge = b.ins().icmp(IntCC::SignedGreaterThanOrEqual, start_val, end_val);
            b.ins().select(neg, ge, le)
        }
    };
    b.ins().brif(init_ok, hdr_b, &[], exit_b, &[]);

    b.switch_to_block(hdr_b);
    let fuel = b.use_var(st.fuel_var);
    let next_fuel = b.ins().iadd_imm_s(fuel, -1);
    b.def_var(st.fuel_var, next_fuel);
    let fuel_ok = b.ins().icmp_imm_s(IntCC::SignedGreaterThan, next_fuel, 0);
    b.ins().brif(fuel_ok, body_b, &[], st.timeout_block, &[]);

    b.switch_to_block(body_b);
    let cur_i = b.use_var(counter_v);
    b.def_var(loop_v, cur_i);

    let saved_iv = st.var_intervals.get(var as usize).copied();
    if !writes_var && matches!(step_expr, MutatorExpr::Const(c) if *c > 0) {
        if let Some(slot) = st.buf_rel_hi.get_mut(var as usize) {
            *slot = end_rel;
        }
        if s_lo >= 1 && s_lo <= e_hi {
            if let Some(slot) = st.var_intervals.get_mut(var as usize) {
                *slot = IntInterval::new(s_lo, e_hi);
            }
        }
    }
    st.loop_exit_stack.push(exit_b);
    st.loop_continue_stack.push(latch_b);
    for s in body {
        lower_stmt(b, st, s)?;
    }
    st.loop_continue_stack.pop();
    st.loop_exit_stack.pop();
    if let (Some(prev), Some(slot)) = (saved_iv, st.var_intervals.get_mut(var as usize)) {
        *slot = prev;
    }
    b.ins().jump(latch_b, &[]);
    b.switch_to_block(latch_b);

    let (more_iters, next_i) = match step_expr {
        MutatorExpr::Const(c) if *c > 0 => {
            let rem_u = b.ins().isub(end_val, cur_i);
            let more = b.ins().icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, rem_u, *c);
            (more, b.ins().iadd_imm_s(cur_i, *c))
        }
        MutatorExpr::Const(0) => {
            let one = b.ins().iconst(types::I64, 1);
            (b.ins().icmp_imm_s(IntCC::NotEqual, one, 0), cur_i)
        }
        MutatorExpr::Const(c) => {
            let rem_u = b.ins().isub(cur_i, end_val);
            let mag_v = b.ins().iconst(types::I64, c.unsigned_abs() as i64);
            (
                b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, rem_u, mag_v),
                b.ins().iadd_imm_s(cur_i, *c),
            )
        }
        _ => {
            let neg = b.ins().icmp_imm_s(IntCC::SignedLessThan, step_val, 0);
            let pos_rem = b.ins().isub(end_val, cur_i);
            let neg_rem = b.ins().isub(cur_i, end_val);
            let rem_u = b.ins().select(neg, neg_rem, pos_rem);
            let neg_step = b.ins().ineg(step_val);
            let mag_u = b.ins().select(neg, neg_step, step_val);
            (
                b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, rem_u, mag_u),
                b.ins().iadd(cur_i, step_val),
            )
        }
    };
    b.def_var(counter_v, next_i);
    b.ins().brif(more_iters, hdr_b, &[], exit_b, &[]);
    b.switch_to_block(exit_b);
    Ok(())
}
