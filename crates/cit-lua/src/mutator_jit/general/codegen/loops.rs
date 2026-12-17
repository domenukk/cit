//! Numeric `for` (`jit_gen_forprep`), generic `for-in`, scalar/table expression, and call-arg
//! Cranelift lowering helpers for [`super`].

use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{
    types, Block as ClifBlock, BlockArg, InstBuilder, MemFlagsData, StackSlotData, StackSlotKind,
    Value,
};
use cranelift_frontend::FunctionBuilder;

use super::super::metatables::{
    jit_gen_closure_new, jit_gen_get_global_env, jit_gen_iter_init, jit_gen_iter_next,
    jit_gen_static_table_new, jit_gen_table_new_arr_map1, jit_gen_table_new_arr_small,
    jit_gen_table_new_map1, jit_gen_table_new_map2, jit_gen_table_new_map3, jit_gen_table_new_map4,
    jit_gen_table_new_with_cap, jit_gen_table_push4,
};
use super::super::runtime::{
    jit_gen_box_int, jit_gen_forprep, jit_gen_get_buf, jit_gen_get_multi_ret, jit_gen_push_arg,
    jit_gen_table_new, jit_gen_table_set, jit_gen_vararg_first,
};
use super::super::utf8_lib::{
    jit_gen_push_multirets, jit_gen_push_varargs, jit_gen_table_append_multirets,
    jit_gen_table_append_varargs,
};
use super::super::{
    encode_f64, encode_inline_int, fits_inline_int, make_tagged, GeneralExpr, GeneralForInKind,
    GeneralStmt, DYN_FALSE, DYN_NIL, DYN_TRUE, INT48_PAYLOAD_MASK, INT48_PREFIX_VAL,
    INT48_TAG_HI_S, KIND_CLOSURE, KIND_STR,
};
use super::{
    check_abort_status, emit_call_ret, emit_call_void, emit_clear_multi_rets_flag, emit_fuel_check,
    emit_upval_load, float_ssa, lower_stmt, GenClifState,
};
use crate::jit::mutator_jit::{JitMutatorContext, JitMutatorError};

/// Check whether `dyn_v` carries the inline 48-bit integer prefix (`0xFFFA_xxxx_xxxx_xxxx`).
#[inline]
pub(in super::super) fn emit_is_int48(b: &mut FunctionBuilder<'_>, dyn_v: Value) -> Value {
    let top16_s = b.ins().sshr_imm_u(dyn_v, 48);
    b.ins().icmp_imm_s(IntCC::Equal, top16_s, INT48_TAG_HI_S)
}

/// Check whether both `lv` and `rv` carry the inline `int48` prefix (`0xFFFA_...`).
#[inline]
pub(in super::super) fn emit_both_int48(
    b: &mut FunctionBuilder<'_>,
    lv: Value,
    rv: Value,
) -> Value {
    let prefix = b.ins().iconst(types::I64, INT48_PREFIX_VAL as i64);
    let lx = b.ins().bxor(lv, prefix);
    let rx = b.ins().bxor(rv, prefix);
    let both = b.ins().bor(lx, rx);
    let hi = b.ins().ushr_imm_u(both, 48);
    b.ins().icmp_imm_s(IntCC::Equal, hi, 0)
}

/// Sign-extend the 48-bit signed integer payload from a verified `int48` `DynVal`.
#[inline]
pub(in super::super) fn emit_unbox_int48(b: &mut FunctionBuilder<'_>, dyn_v: Value) -> Value {
    let shl = b.ins().ishl_imm_u(dyn_v, 16);
    b.ins().sshr_imm_u(shl, 16)
}

/// Check whether raw signed 64-bit `raw_i` fits in `INT48_MIN..=INT48_MAX`.
#[inline]
pub(in super::super) fn emit_fits_int48(b: &mut FunctionBuilder<'_>, raw_i: Value) -> Value {
    let shl = b.ins().ishl_imm_u(raw_i, 16);
    let sext = b.ins().sshr_imm_u(shl, 16);
    b.ins().icmp(IntCC::Equal, sext, raw_i)
}

/// Pack a verified in-range signed 48-bit integer (`INT48_MIN..=INT48_MAX`) into `DynVal`.
#[inline]
pub(in super::super) fn emit_tag_int48(b: &mut FunctionBuilder<'_>, raw_i: Value) -> Value {
    let mask = b.ins().iconst(types::I64, INT48_PAYLOAD_MASK as i64);
    let low = b.ins().band(raw_i, mask);
    let prefix = b.ins().iconst(types::I64, INT48_PREFIX_VAL as i64);
    b.ins().bor(low, prefix)
}

/// Pack a verified non-negative 48-bit integer (`0..=INT48_MAX`) into `DynVal`.
#[inline]
pub(in super::super) fn emit_tag_nonneg_int48(
    b: &mut FunctionBuilder<'_>,
    raw_nonneg: Value,
) -> Value {
    let prefix = b.ins().iconst(types::I64, INT48_PREFIX_VAL as i64);
    b.ins().bor(raw_nonneg, prefix)
}

pub(in super::super) fn emit_box_int_fast(
    b: &mut FunctionBuilder<'_>,
    st: &GenClifState<'_>,
    raw_i: Value,
) -> Value {
    let fits = emit_fits_int48(b, raw_i);
    let tagged = emit_tag_int48(b, raw_i);
    let (slow_b, merge_b) = (b.create_block(), b.create_block());
    b.append_block_param(merge_b, types::I64);
    b.ins().brif(fits, merge_b, &[BlockArg::Value(tagged)], slow_b, &[]);
    b.switch_to_block(slow_b);
    let boxed =
        emit_call_ret(b, st.call_conv, jit_gen_box_int as *const () as usize, &[st.ctx_ptr, raw_i]);
    check_abort_status(b, st);
    b.ins().jump(merge_b, &[BlockArg::Value(boxed)]);
    b.switch_to_block(merge_b);
    b.block_params(merge_b)[0]
}

pub(super) fn lower_for_range(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    loop_var: u32,
    start: &GeneralExpr,
    end: &GeneralExpr,
    step: &GeneralExpr,
    body: &[GeneralStmt],
) -> Result<(), JitMutatorError> {
    if st.f64_vars[loop_var as usize].is_some() {
        if let Some(bounds) = float_ssa::const_f64_for_bounds(loop_var, start, end, step, body) {
            return float_ssa::lower_unboxed_f64_for_range(b, st, loop_var, bounds, body);
        }
    }
    if st.i64_vars[loop_var as usize].is_some() {
        if let GeneralExpr::Int(step_c) = step {
            if *step_c != 0 {
                return super::int_ssa::lower_unboxed_i64_for_range(
                    b, st, loop_var, start, end, *step_c, body,
                );
            }
        }
    }
    if let GeneralExpr::Int(step_c) = step {
        let const_small = matches!(
            (start, end),
            (GeneralExpr::Int(s_c), GeneralExpr::Int(e_c))
                if (0..=65_536).contains(s_c) && (0..=65_536).contains(e_c)
        ) && (1..=65_536).contains(step_c);
        let hoist_cand = (1..=65_536).contains(step_c)
            && super::super::codegen_expr::find_hoistable_loop_table(
                loop_var,
                start,
                end,
                *step_c,
                body,
                &st.nonneg_int_vars,
                &st.int_elem_tables,
            )
            .is_some();
        if const_small || hoist_cand {
            return super::super::codegen_expr::lower_fast_int_for_range(
                b, st, loop_var, start, end, *step_c, body,
            );
        }
    }
    lower_forprep_range(b, st, loop_var, start, end, step, body)
}

fn lower_forprep_range(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    loop_var: u32,
    start: &GeneralExpr,
    end: &GeneralExpr,
    step: &GeneralExpr,
    body: &[GeneralStmt],
) -> Result<(), JitMutatorError> {
    let vals = super::vm_link::lower_expr_refs_rooted(b, st, &[start, end, step])?;
    let (start_v, end_v, step_v) = (vals[0], vals[1], vals[2]);
    lower_forprep_with_vals(b, st, loop_var, (start, step), (start_v, end_v, step_v), body)
}

pub(in super::super) fn lower_forprep_with_vals(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    loop_var: u32,
    (start_e, step_e): (&GeneralExpr, &GeneralExpr),
    (start_v, end_v, step_v): (Value, Value, Value),
    body: &[GeneralStmt],
) -> Result<(), JitMutatorError> {
    if let (GeneralExpr::Int(s_c), GeneralExpr::Int(st_c)) = (start_e, step_e) {
        if *st_c != 0 {
            return emit_int_const_step_forprep_loop(
                b,
                st,
                loop_var,
                (*s_c, *st_c),
                (start_v, end_v, step_v),
                body,
            );
        }
    }
    let (prep_b, body_b, exit_b) = (b.create_block(), b.create_block(), b.create_block());
    b.append_block_param(body_b, types::I64);
    b.append_block_param(body_b, types::I64);
    b.append_block_param(body_b, types::I64);
    b.append_block_param(body_b, types::I64);
    b.ins().jump(prep_b, &[]);

    b.switch_to_block(prep_b);
    st.flush_pending_diag(b);
    let slot = b.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 24, 3));
    let slot_ptr = b.ins().stack_addr(types::I64, slot, 0);
    let mode = emit_call_ret(
        b,
        st.call_conv,
        jit_gen_forprep as *const () as usize,
        &[st.ctx_ptr, start_v, end_v, step_v, slot_ptr],
    );
    check_abort_status(b, st);
    let runs = b.ins().icmp_imm_s(IntCC::NotEqual, mode, 0);
    let load_b = b.create_block();
    b.ins().brif(runs, load_b, &[], exit_b, &[]);
    b.switch_to_block(load_b);
    let s0 = b.ins().stack_load(types::I64, types::I64, slot, 0);
    let s1 = b.ins().stack_load(types::I64, types::I64, slot, 8);
    let s2 = b.ins().stack_load(types::I64, types::I64, slot, 16);
    b.ins().jump(
        body_b,
        &[BlockArg::Value(mode), BlockArg::Value(s0), BlockArg::Value(s1), BlockArg::Value(s2)],
    );

    emit_forprep_body_and_latch(b, st, loop_var, body, body_b, exit_b)
}

fn emit_int_const_step_forprep_loop(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    loop_var: u32,
    (s_c, st_c): (i64, i64),
    (start_v, end_v, step_v): (Value, Value, Value),
    body: &[GeneralStmt],
) -> Result<(), JitMutatorError> {
    let (prep_b, body_b, exit_b) = (b.create_block(), b.create_block(), b.create_block());
    b.append_block_param(body_b, types::I64);
    b.append_block_param(body_b, types::I64);

    if (0..=65_536).contains(&s_c) && (1..=65_536).contains(&st_c) {
        let prefix = b.ins().iconst(types::I64, INT48_PREFIX_VAL as i64);
        let end_raw = b.ins().isub(end_v, prefix);
        let end_hi = b.ins().ushr_imm_u(end_raw, 46);
        let end_fast0 = b.ins().icmp_imm_s(IntCC::Equal, end_hi, 0);
        let end_fast = if !st.is_main {
            let hm = b.ins().uload8(
                types::I64,
                MemFlagsData::trusted(),
                st.ctx_ptr,
                JitMutatorContext::HOOK_MASK_OFFSET,
            );
            let no_hk = b.ins().icmp_imm_s(IntCC::Equal, hm, 0);
            b.ins().band(end_fast0, no_hk)
        } else {
            end_fast0
        };
        let s_raw = b.ins().iconst(types::I64, s_c);
        let has_any = b.ins().icmp(IntCC::SignedLessThanOrEqual, s_raw, end_raw);
        let fast_go_b = b.create_block();
        let chk_b = b.create_block();
        b.ins().brif(end_fast, chk_b, &[], prep_b, &[]);
        b.switch_to_block(chk_b);
        b.ins().brif(has_any, fast_go_b, &[], exit_b, &[]);
        b.switch_to_block(fast_go_b);
        let diff = b.ins().isub(end_raw, s_raw);
        let rem = if st_c == 1 { diff } else { b.ins().udiv_imm_u(diff, st_c) };
        if !super::int_ssa::try_emit_fast_param_int_loop(
            b,
            st,
            loop_var,
            (s_raw, rem, st_c),
            body,
            (body_b, exit_b),
        )? && !super::table_loop_fast::try_emit_fast_param_table_loop(
            b,
            st,
            loop_var,
            (s_c, s_raw, end_raw, rem, st_c),
            body,
            (body_b, exit_b),
        )? {
            super::table_loop_fast::maybe_prealloc_for_range_stride_tables(
                b, st, s_c, end_raw, body,
            );
            b.ins().jump(body_b, &[BlockArg::Value(s_raw), BlockArg::Value(rem)]);
        }
    } else {
        b.ins().jump(prep_b, &[]);
    }

    b.switch_to_block(prep_b);
    st.flush_pending_diag(b);
    let slot = b.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 24, 3));
    let slot_ptr = b.ins().stack_addr(types::I64, slot, 0);
    let mode = emit_call_ret(
        b,
        st.call_conv,
        jit_gen_forprep as *const () as usize,
        &[st.ctx_ptr, start_v, end_v, step_v, slot_ptr],
    );
    check_abort_status(b, st);
    let runs = b.ins().icmp_imm_s(IntCC::NotEqual, mode, 0);
    let load_b = b.create_block();
    b.ins().brif(runs, load_b, &[], exit_b, &[]);
    b.switch_to_block(load_b);
    let s0 = b.ins().stack_load(types::I64, types::I64, slot, 0);
    let s2 = b.ins().stack_load(types::I64, types::I64, slot, 16);
    b.ins().jump(body_b, &[BlockArg::Value(s0), BlockArg::Value(s2)]);

    b.switch_to_block(body_b);
    let bp = b.block_params(body_b);
    let (cur_raw, rem) = (bp[0], bp[1]);
    emit_fuel_check(b, st);
    let iv = emit_box_int_fast(b, st, cur_raw);
    st.write_var_boxed(b, loop_var, iv);
    st.loop_exit_stack.push(exit_b);
    for s in body {
        lower_stmt(b, st, s)?;
    }
    st.loop_exit_stack.pop();
    let has_more = b.ins().icmp_imm_s(IntCC::NotEqual, rem, 0);
    let next_i = if let Ok(imm) = i32::try_from(st_c) {
        b.ins().iadd_imm_s(cur_raw, i64::from(imm))
    } else {
        let sv = b.ins().iconst(types::I64, st_c);
        b.ins().iadd(cur_raw, sv)
    };
    let next_rem = b.ins().iadd_imm_s(rem, -1);
    b.ins().brif(
        has_more,
        body_b,
        &[BlockArg::Value(next_i), BlockArg::Value(next_rem)],
        exit_b,
        &[],
    );
    b.switch_to_block(exit_b);
    Ok(())
}

fn emit_forprep_body_and_latch(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    loop_var: u32,
    body: &[GeneralStmt],
    body_b: ClifBlock,
    exit_b: ClifBlock,
) -> Result<(), JitMutatorError> {
    b.switch_to_block(body_b);
    let bp = b.block_params(body_b);
    let (mode, cur_raw, extra1, extra2) = (bp[0], bp[1], bp[2], bp[3]);
    emit_fuel_check(b, st);

    let is_int = b.ins().icmp_imm_s(IntCC::Equal, mode, 1);
    let (box_i_b, run_b) = (b.create_block(), b.create_block());
    b.append_block_param(run_b, types::I64);
    b.ins().brif(is_int, box_i_b, &[], run_b, &[BlockArg::Value(cur_raw)]);

    b.switch_to_block(box_i_b);
    let iv = emit_box_int_fast(b, st, cur_raw);
    b.ins().jump(run_b, &[BlockArg::Value(iv)]);

    b.switch_to_block(run_b);
    let cur_dyn = b.block_params(run_b)[0];
    st.write_var_boxed(b, loop_var, cur_dyn);
    st.loop_exit_stack.push(exit_b);
    for s in body {
        lower_stmt(b, st, s)?;
    }
    st.loop_exit_stack.pop();

    let (step_i_b, step_f_b) = (b.create_block(), b.create_block());
    b.ins().brif(is_int, step_i_b, &[], step_f_b, &[]);

    b.switch_to_block(step_i_b);
    let has_more = b.ins().icmp_imm_s(IntCC::NotEqual, extra2, 0);
    let next_i = b.ins().iadd(cur_raw, extra1);
    let next_rem = b.ins().iadd_imm_s(extra2, -1);
    b.ins().brif(
        has_more,
        body_b,
        &[
            BlockArg::Value(mode),
            BlockArg::Value(next_i),
            BlockArg::Value(extra1),
            BlockArg::Value(next_rem),
        ],
        exit_b,
        &[],
    );

    b.switch_to_block(step_f_b);
    let cur_f = b.ins().bitcast(types::F64, MemFlagsData::new(), cur_raw);
    let lim_f = b.ins().bitcast(types::F64, MemFlagsData::new(), extra1);
    let step_f = b.ins().bitcast(types::F64, MemFlagsData::new(), extra2);
    let next_f = b.ins().fadd(cur_f, step_f);
    let zero_f = b.ins().f64const(0.0);
    let pos = b.ins().fcmp(FloatCC::GreaterThan, step_f, zero_f);
    let le = b.ins().fcmp(FloatCC::LessThanOrEqual, next_f, lim_f);
    let ge = b.ins().fcmp(FloatCC::GreaterThanOrEqual, next_f, lim_f);
    let in_r = b.ins().select(pos, le, ge);
    let next_bits = super::float_ssa::emit_box_f64(b, next_f);
    b.ins().brif(
        in_r,
        body_b,
        &[
            BlockArg::Value(mode),
            BlockArg::Value(next_bits),
            BlockArg::Value(extra1),
            BlockArg::Value(extra2),
        ],
        exit_b,
        &[],
    );

    b.switch_to_block(exit_b);
    Ok(())
}

fn emit_ipairs_slow_step(
    b: &mut FunctionBuilder<'_>,
    st: &GenClifState<'_>,
    iter_id: Value,
    val_var_opt: Option<u32>,
    (body_b, exit_b): (ClifBlock, ClifBlock),
) {
    let cc = st.call_conv;
    let nil_const = b.ins().iconst(types::I64, DYN_NIL as i64);
    let slow_k =
        emit_call_ret(b, cc, jit_gen_iter_next as *const () as usize, &[st.ctx_ptr, iter_id]);
    check_abort_status(b, st);
    let slow_has = b.ins().icmp(IntCC::NotEqual, slow_k, nil_const);
    let slow_val_b = b.create_block();
    b.ins().brif(slow_has, slow_val_b, &[], exit_b, &[]);
    b.switch_to_block(slow_val_b);
    let slow_v = if val_var_opt.is_some() {
        let zero = b.ins().iconst(types::I64, 0);
        emit_call_ret(b, cc, jit_gen_get_multi_ret as *const () as usize, &[st.ctx_ptr, zero])
    } else {
        nil_const
    };
    b.ins().jump(body_b, &[BlockArg::Value(slow_k), BlockArg::Value(slow_v)]);
}

fn lower_for_in_ipairs(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    key_var: u32,
    val_var_opt: Option<u32>,
    arg_val: Value,
    body: &[GeneralStmt],
) -> Result<(), JitMutatorError> {
    let cc = st.call_conv;
    let clean = super::super::codegen_expr::emit_env_clean_i8(
        b,
        st,
        super::super::fast_types::ENV_DIRTY_BASE,
    );
    let sentinel = b.ins().iconst(types::I64, -1);
    let one = b.ins().iconst(types::I64, encode_inline_int(1) as i64);
    let (slow_init_b, hdr_b, fast_step_b, slow_step_b, body_b, exit_b) = (
        b.create_block(),
        b.create_block(),
        b.create_block(),
        b.create_block(),
        b.create_block(),
        b.create_block(),
    );
    for _ in 0..2 {
        b.append_block_param(hdr_b, types::I64);
        b.append_block_param(body_b, types::I64);
    }
    b.ins().brif(
        clean,
        hdr_b,
        &[BlockArg::Value(sentinel), BlockArg::Value(one)],
        slow_init_b,
        &[],
    );

    b.switch_to_block(slow_init_b);
    let kind_ipairs = b.ins().iconst(types::I64, 1);
    let slow_iter_id = emit_call_ret(
        b,
        cc,
        jit_gen_iter_init as *const () as usize,
        &[st.ctx_ptr, arg_val, kind_ipairs],
    );
    check_abort_status(b, st);
    b.ins().jump(hdr_b, &[BlockArg::Value(slow_iter_id), BlockArg::Value(one)]);

    b.switch_to_block(hdr_b);
    emit_fuel_check(b, st);
    let (iter_id, cur_idx) = (b.block_params(hdr_b)[0], b.block_params(hdr_b)[1]);
    let use_fast = b.ins().icmp(IntCC::Equal, iter_id, sentinel);
    b.ins().brif(use_fast, fast_step_b, &[], slow_step_b, &[]);

    b.switch_to_block(fast_step_b);
    let next_val =
        super::super::codegen_ops::emit_inline_or_host_table_get(b, st, arg_val, cur_idx);
    let nil_const = b.ins().iconst(types::I64, DYN_NIL as i64);
    let has_next = b.ins().icmp(IntCC::NotEqual, next_val, nil_const);
    b.ins().brif(
        has_next,
        body_b,
        &[BlockArg::Value(cur_idx), BlockArg::Value(next_val)],
        exit_b,
        &[],
    );

    b.switch_to_block(slow_step_b);
    emit_ipairs_slow_step(b, st, iter_id, val_var_opt, (body_b, exit_b));

    b.switch_to_block(body_b);
    let (b_key, b_val) = (b.block_params(body_b)[0], b.block_params(body_b)[1]);
    st.write_var_boxed(b, key_var, b_key);
    if let Some(vv) = val_var_opt {
        st.write_var_boxed(b, vv, b_val);
    }
    st.loop_exit_stack.push(exit_b);
    for s in body {
        lower_stmt(b, st, s)?;
    }
    st.loop_exit_stack.pop();
    let next_idx = b.ins().iadd_imm_s(cur_idx, 1);
    b.ins().jump(hdr_b, &[BlockArg::Value(iter_id), BlockArg::Value(next_idx)]);

    b.switch_to_block(exit_b);
    let (rel_b, done_b) = (b.create_block(), b.create_block());
    let need_rel = b.ins().icmp(IntCC::NotEqual, iter_id, sentinel);
    b.ins().brif(need_rel, rel_b, &[], done_b, &[]);
    b.switch_to_block(rel_b);
    emit_call_void(
        b,
        cc,
        super::super::metatables::jit_gen_iter_release as *const () as usize,
        &[st.ctx_ptr, iter_id],
    );
    b.ins().jump(done_b, &[]);
    b.switch_to_block(done_b);
    Ok(())
}

pub(super) fn lower_for_in(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    vars: (u32, &[u32], Option<u32>),
    iter_kind: GeneralForInKind,
    iter_arg: &GeneralExpr,
    body: &[GeneralStmt],
) -> Result<(), JitMutatorError> {
    let (key_var, val_vars, closer_var) = vars;
    let cc = st.call_conv;
    let arg_val = lower_expr(b, st, iter_arg)?;
    if iter_kind == GeneralForInKind::Ipairs && val_vars.len() <= 1 && closer_var.is_none() {
        return lower_for_in_ipairs(b, st, key_var, val_vars.first().copied(), arg_val, body);
    }
    let kind_code = match iter_kind {
        GeneralForInKind::Pairs => 0,
        GeneralForInKind::Ipairs => 1,
        GeneralForInKind::CustomCallable => 2,
    };
    let is_ipairs = b.ins().iconst(types::I64, kind_code);
    let iter_id = emit_call_ret(
        b,
        cc,
        jit_gen_iter_init as *const () as usize,
        &[st.ctx_ptr, arg_val, is_ipairs],
    );
    check_abort_status(b, st);
    if let Some(cv) = closer_var {
        let cl_val = b.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            st.ctx_ptr,
            JitMutatorContext::LAST_ITER_CLOSER_OFFSET,
        );
        st.write_var_boxed(b, cv, cl_val);
    }

    let (hdr_b, body_b, exit_b) = (b.create_block(), b.create_block(), b.create_block());
    b.ins().jump(hdr_b, &[]);
    b.switch_to_block(hdr_b);
    emit_fuel_check(b, st);

    let next_key =
        emit_call_ret(b, cc, jit_gen_iter_next as *const () as usize, &[st.ctx_ptr, iter_id]);
    check_abort_status(b, st);
    let nil_const = b.ins().iconst(types::I64, DYN_NIL as i64);
    let has_next = b.ins().icmp(IntCC::NotEqual, next_key, nil_const);
    b.ins().brif(has_next, body_b, &[], exit_b, &[]);

    b.switch_to_block(body_b);
    st.write_var_boxed(b, key_var, next_key);
    for (idx, &vv) in val_vars.iter().enumerate() {
        let m_idx = b.ins().iconst(types::I64, idx as i64);
        let next_val =
            emit_call_ret(b, cc, jit_gen_get_multi_ret as *const () as usize, &[st.ctx_ptr, m_idx]);
        st.write_var_boxed(b, vv, next_val);
    }
    st.loop_exit_stack.push(exit_b);
    for s in body {
        lower_stmt(b, st, s)?;
    }
    st.loop_exit_stack.pop();
    b.ins().jump(hdr_b, &[]);
    b.switch_to_block(exit_b);
    emit_call_void(
        b,
        cc,
        super::super::metatables::jit_gen_iter_release as *const () as usize,
        &[st.ctx_ptr, iter_id],
    );
    Ok(())
}

fn lower_scalar_const_expr(
    b: &mut FunctionBuilder<'_>,
    st: &GenClifState<'_>,
    expr: &GeneralExpr,
) -> Value {
    let cc = st.call_conv;
    match expr {
        GeneralExpr::Nil => b.ins().iconst(types::I64, DYN_NIL as i64),
        GeneralExpr::Bool(v) => {
            b.ins().iconst(types::I64, (if *v { DYN_TRUE } else { DYN_FALSE }) as i64)
        }
        GeneralExpr::Int(i) => {
            if fits_inline_int(*i) {
                b.ins().iconst(types::I64, encode_inline_int(*i) as i64)
            } else {
                let raw = b.ins().iconst(types::I64, *i);
                let r =
                    emit_call_ret(b, cc, jit_gen_box_int as *const () as usize, &[st.ctx_ptr, raw]);
                check_abort_status(b, st);
                r
            }
        }
        GeneralExpr::FloatBits(bits) => {
            b.ins().iconst(types::I64, encode_f64(f64::from_bits(*bits)) as i64)
        }
        GeneralExpr::ConstStr(idx) => {
            b.ins().iconst(types::I64, make_tagged(KIND_STR, *idx) as i64)
        }
        _ => unreachable!(),
    }
}

pub(in super::super) fn lower_expr(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    expr: &GeneralExpr,
) -> Result<Value, JitMutatorError> {
    let cc = st.call_conv;
    match expr {
        GeneralExpr::Nil
        | GeneralExpr::Bool(_)
        | GeneralExpr::Int(_)
        | GeneralExpr::FloatBits(_)
        | GeneralExpr::ConstStr(_) => Ok(lower_scalar_const_expr(b, st, expr)),
        GeneralExpr::Var(v) => Ok(st.read_var_boxed(b, *v)),
        GeneralExpr::Upval(u) => Ok(emit_upval_load(b, st, *u)),
        GeneralExpr::GetBuf => {
            let cached = b.ins().load(
                types::I64,
                MemFlagsData::trusted(),
                st.ctx_ptr,
                JitMutatorContext::CURRENT_BUF_DYN_OFFSET,
            );
            let inv = b.ins().iconst(types::I64, super::super::INVALID_CACHE_TAG as i64);
            let hit = b.ins().icmp(IntCC::NotEqual, cached, inv);
            let (miss_b, merge_b) = (b.create_block(), b.create_block());
            b.append_block_param(merge_b, types::I64);
            b.ins().brif(hit, merge_b, &[BlockArg::Value(cached)], miss_b, &[]);
            b.switch_to_block(miss_b);
            let res = emit_call_ret(b, cc, jit_gen_get_buf as *const () as usize, &[st.ctx_ptr]);
            check_abort_status(b, st);
            b.ins().jump(merge_b, &[BlockArg::Value(res)]);
            b.switch_to_block(merge_b);
            Ok(b.block_params(merge_b)[0])
        }
        GeneralExpr::GetMaxSize => {
            let raw_ms = b.ins().load(
                types::I64,
                MemFlagsData::trusted(),
                st.ctx_ptr,
                JitMutatorContext::MAX_SIZE_OFFSET,
            );
            Ok(emit_box_int_fast(b, st, raw_ms))
        }
        GeneralExpr::VarargFirst => {
            let np = b.ins().iconst(types::I64, i64::from(st.num_params));
            Ok(emit_call_ret(b, cc, jit_gen_vararg_first as *const () as usize, &[st.ctx_ptr, np]))
        }
        GeneralExpr::GetGlobalEnv => {
            let res =
                emit_call_ret(b, cc, jit_gen_get_global_env as *const () as usize, &[st.ctx_ptr]);
            check_abort_status(b, st);
            Ok(res)
        }
        GeneralExpr::SingleVal(inner) => {
            let v = lower_expr(b, st, inner)?;
            emit_clear_multi_rets_flag(b, st);
            Ok(v)
        }
        GeneralExpr::ClosureNew { proto_id } => {
            let needs_env = proto_id
                .checked_sub(st.proto_base)
                .and_then(|local_idx| st.proto_needs_env.get(local_idx as usize).copied())
                .unwrap_or(true);
            if !needs_env {
                let tagged = make_tagged(KIND_CLOSURE, *proto_id);
                Ok(b.ins().iconst(types::I64, tagged as i64))
            } else {
                let p_arg = b.ins().iconst(types::I64, i64::from(*proto_id));
                let res = emit_call_ret(
                    b,
                    cc,
                    jit_gen_closure_new as *const () as usize,
                    &[st.ctx_ptr, p_arg],
                );
                check_abort_status(b, st);
                Ok(res)
            }
        }
        GeneralExpr::TableNew { array_items, map_items } => {
            lower_table_new(b, st, array_items, map_items)
        }
        GeneralExpr::TableGet { table, key } => {
            super::super::codegen_expr::lower_table_get_expr(b, st, table, key)
        }
        other => {
            if float_ssa::is_f64_expr(other, &st.is_f64_var, &st.nonneg_int_vars) {
                let fval = float_ssa::lower_f64_expr(b, st, other)?;
                if matches!(other, GeneralExpr::BuiltinCall { .. }) {
                    emit_clear_multi_rets_flag(b, st);
                }
                return Ok(float_ssa::emit_box_f64(b, fval));
            }
            if super::int_ssa::is_i64_expr(other, &st.is_i64_var, &st.nonneg_int_vars) {
                let ival = super::int_ssa::lower_i64_expr(b, st, other)?;
                if matches!(other, GeneralExpr::BuiltinCall { .. }) {
                    emit_clear_multi_rets_flag(b, st);
                }
                return Ok(emit_box_int_fast(b, st, ival));
            }
            super::super::codegen_expr::lower_op_or_call_expr(b, st, other)
        }
    }
}

fn try_lower_fast_record_new(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    map_items: &[(GeneralExpr, GeneralExpr)],
) -> Result<Option<Value>, JitMutatorError> {
    let cc = st.call_conv;
    match map_items {
        [(GeneralExpr::ConstStr(s1), v1)] => {
            let sid = b.ins().iconst(types::I64, i64::from(*s1));
            let ev1 = lower_expr(b, st, v1)?;
            Ok(Some(emit_call_ret(
                b,
                cc,
                jit_gen_table_new_map1 as *const () as usize,
                &[st.ctx_ptr, sid, ev1],
            )))
        }
        [(GeneralExpr::ConstStr(s1), v1), (GeneralExpr::ConstStr(s2), v2)] => {
            let k1 = b.ins().iconst(types::I64, make_tagged(KIND_STR, *s1) as i64);
            let k2 = b.ins().iconst(types::I64, make_tagged(KIND_STR, *s2) as i64);
            let (ev1, ev2) = super::vm_link::lower_expr_pair_rooted(b, st, v1, v2)?;
            Ok(Some(emit_call_ret(
                b,
                cc,
                jit_gen_table_new_map2 as *const () as usize,
                &[st.ctx_ptr, k1, ev1, k2, ev2],
            )))
        }
        [(GeneralExpr::ConstStr(s1), v1), (GeneralExpr::ConstStr(s2), v2), (GeneralExpr::ConstStr(s3), v3)] =>
        {
            let p12 = b.ins().iconst(types::I64, (u64::from(*s1) | (u64::from(*s2) << 32)) as i64);
            let p3 = b.ins().iconst(types::I64, i64::from(*s3));
            let vals = super::vm_link::lower_expr_slice_rooted(
                b,
                st,
                &[v1.clone(), v2.clone(), v3.clone()],
            )?;
            Ok(Some(emit_call_ret(
                b,
                cc,
                jit_gen_table_new_map3 as *const () as usize,
                &[st.ctx_ptr, p12, p3, vals[0], vals[1], vals[2]],
            )))
        }
        [(GeneralExpr::ConstStr(s1), v1), (GeneralExpr::ConstStr(s2), v2), (GeneralExpr::ConstStr(s3), v3), (GeneralExpr::ConstStr(s4), v4)] =>
        {
            let p12 = b.ins().iconst(types::I64, (u64::from(*s1) | (u64::from(*s2) << 32)) as i64);
            let p34 = b.ins().iconst(types::I64, (u64::from(*s3) | (u64::from(*s4) << 32)) as i64);
            let vals = super::vm_link::lower_expr_slice_rooted(
                b,
                st,
                &[v1.clone(), v2.clone(), v3.clone(), v4.clone()],
            )?;
            Ok(Some(emit_call_ret(
                b,
                cc,
                jit_gen_table_new_map4 as *const () as usize,
                &[st.ctx_ptr, p12, p34, vals[0], vals[1], vals[2], vals[3]],
            )))
        }
        _ => Ok(None),
    }
}

fn try_lower_fast_small_table_ctor(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    array_items: &[GeneralExpr],
    map_items: &[(GeneralExpr, GeneralExpr)],
    tail_multi: bool,
) -> Result<Option<Value>, JitMutatorError> {
    if tail_multi {
        return Ok(None);
    }
    let cc = st.call_conv;
    if map_items.is_empty() && (1..=4).contains(&array_items.len()) {
        let nil = b.ins().iconst(types::I64, DYN_NIL as i64);
        let vals = super::vm_link::lower_expr_slice_rooted(b, st, array_items)?;
        let v0 = vals[0];
        let v1 = vals.get(1).copied().unwrap_or(nil);
        let v2 = vals.get(2).copied().unwrap_or(nil);
        let v3 = vals.get(3).copied().unwrap_or(nil);
        let cnt = b.ins().iconst(types::I64, array_items.len() as i64);
        return Ok(Some(emit_call_ret(
            b,
            cc,
            jit_gen_table_new_arr_small as *const () as usize,
            &[st.ctx_ptr, cnt, v0, v1, v2, v3],
        )));
    }
    if let [(GeneralExpr::ConstStr(sid), mv)] = map_items {
        if (1..=3).contains(&array_items.len()) {
            let nil = b.ins().iconst(types::I64, DYN_NIL as i64);
            let mv_v = lower_expr(b, st, mv)?;
            let arr_may_gc = array_items.iter().any(expr_may_gc);
            let mv_flag = (arr_may_gc && expr_may_be_unrooted_gc_val(mv))
                .then(|| emit_temp_root_push_if_heap(b, st, mv_v));
            let vals = super::vm_link::lower_expr_slice_rooted(b, st, array_items)?;
            if let Some(f) = mv_flag {
                emit_temp_root_pop_if(b, st, f);
            }
            let v0 = vals[0];
            let v1 = vals.get(1).copied().unwrap_or(nil);
            let v2 = vals.get(2).copied().unwrap_or(nil);
            let packed = (u64::from(*sid) | ((array_items.len() as u64) << 32)) as i64;
            let pk = b.ins().iconst(types::I64, packed);
            return Ok(Some(emit_call_ret(
                b,
                cc,
                jit_gen_table_new_arr_map1 as *const () as usize,
                &[st.ctx_ptr, pk, mv_v, v0, v1, v2],
            )));
        }
    }
    Ok(None)
}

fn try_intern_const_val(
    expr: &GeneralExpr,
    out: &mut Vec<super::super::StaticTableTemplate>,
    depth: usize,
) -> Option<super::super::StaticConstVal> {
    use super::super::StaticConstVal;
    if depth > 24 {
        return None;
    }
    match expr {
        GeneralExpr::Nil => Some(StaticConstVal::Nil),
        GeneralExpr::Bool(b) => Some(StaticConstVal::Bool(*b)),
        GeneralExpr::Int(i) => Some(StaticConstVal::Int(*i)),
        GeneralExpr::FloatBits(bits) => {
            (!f64::from_bits(*bits).is_nan()).then_some(StaticConstVal::FloatBits(*bits))
        }
        GeneralExpr::ConstStr(sid) => Some(StaticConstVal::Str(*sid)),
        GeneralExpr::TableNew { array_items, map_items } => {
            let tid = try_intern_static_table_inner(array_items, map_items, out, depth + 1)?;
            Some(StaticConstVal::Table(tid))
        }
        _ => None,
    }
}

fn try_intern_static_table_inner(
    array_items: &[GeneralExpr],
    map_items: &[(GeneralExpr, GeneralExpr)],
    out: &mut Vec<super::super::StaticTableTemplate>,
    depth: usize,
) -> Option<u32> {
    if depth > 24 || out.len() >= 4_096 {
        return None;
    }
    let start_len = out.len();
    let mut array = Vec::with_capacity(array_items.len());
    for item in array_items {
        let Some(cv) = try_intern_const_val(item, out, depth) else {
            out.truncate(start_len);
            return None;
        };
        array.push(cv);
    }
    let mut map = Vec::with_capacity(map_items.len());
    for (k, v) in map_items {
        let (Some(ck), Some(cv)) =
            (try_intern_const_val(k, out, depth), try_intern_const_val(v, out, depth))
        else {
            out.truncate(start_len);
            return None;
        };
        if !matches!(ck, super::super::StaticConstVal::Str(_)) {
            out.truncate(start_len);
            return None;
        }
        map.push((ck, cv));
    }
    let id = out.len() as u32;
    out.push(super::super::StaticTableTemplate { array, map });
    Some(id)
}

fn lower_table_new(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    array_items: &[GeneralExpr],
    map_items: &[(GeneralExpr, GeneralExpr)],
) -> Result<Value, JitMutatorError> {
    let has_nested_tbl = array_items
        .iter()
        .chain(map_items.iter().flat_map(|(k, v)| [k, v]))
        .any(|e| matches!(e, GeneralExpr::TableNew { .. }));
    if has_nested_tbl || array_items.len() + map_items.len() >= 5 {
        if let Some(ref mut pool) = st.static_tables {
            if let Some(tid) = try_intern_static_table_inner(array_items, map_items, pool, 0) {
                let tid_v = b.ins().iconst(types::I64, i64::from(tid));
                let r = emit_call_ret(
                    b,
                    st.call_conv,
                    jit_gen_static_table_new as *const () as usize,
                    &[st.ctx_ptr, tid_v],
                );
                check_abort_status(b, st);
                return Ok(r);
            }
        }
    }
    let res = lower_table_new_inner(b, st, array_items, map_items);
    if res.is_ok() {
        check_abort_status(b, st);
    }
    res
}

fn lower_table_new_inner(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    array_items: &[GeneralExpr],
    map_items: &[(GeneralExpr, GeneralExpr)],
) -> Result<Value, JitMutatorError> {
    if array_items.is_empty() {
        if let Some(tbl) = try_lower_fast_record_new(b, st, map_items)? {
            return Ok(tbl);
        }
    }
    let tail_multi = array_items.last().is_some_and(|item| {
        matches!(
            item,
            GeneralExpr::VarargFirst | GeneralExpr::Call { .. } | GeneralExpr::BuiltinCall { .. }
        )
    });
    if let Some(tbl) = try_lower_fast_small_table_ctor(b, st, array_items, map_items, tail_multi)? {
        return Ok(tbl);
    }
    let cc = st.call_conv;
    let n_arr = array_items.len();
    let tbl = if n_arr >= 4 {
        let cap_v = b.ins().iconst(types::I64, n_arr as i64);
        emit_call_ret(b, cc, jit_gen_table_new_with_cap as *const () as usize, &[st.ctx_ptr, cap_v])
    } else {
        emit_call_ret(b, cc, jit_gen_table_new as *const () as usize, &[st.ctx_ptr])
    };
    let tbl_items_may_gc = array_items.iter().any(expr_may_gc)
        || map_items.iter().any(|(k, v)| expr_may_gc(k) || expr_may_gc(v));
    if tbl_items_may_gc {
        emit_temp_root_push(b, st, tbl);
    }
    let fixed_len = if tail_multi { n_arr.saturating_sub(1) } else { n_arr };
    let mut i = 0usize;
    while !tbl_items_may_gc && i + 4 <= fixed_len {
        let (v0, v1) =
            (lower_expr(b, st, &array_items[i])?, lower_expr(b, st, &array_items[i + 1])?);
        let (v2, v3) =
            (lower_expr(b, st, &array_items[i + 2])?, lower_expr(b, st, &array_items[i + 3])?);
        let base_v = b.ins().iconst(types::I64, (i + 1) as i64);
        emit_call_void(
            b,
            cc,
            jit_gen_table_push4 as *const () as usize,
            &[st.ctx_ptr, tbl, base_v, v0, v1, v2, v3],
        );
        i += 4;
    }
    for (idx, item) in array_items.iter().enumerate().skip(i) {
        if idx + 1 == n_arr && tail_multi {
            let k_raw = b.ins().iconst(types::I64, (idx + 1) as i64);
            let (fn_addr, arg3) = if matches!(item, GeneralExpr::VarargFirst) {
                (
                    jit_gen_table_append_varargs as *const () as usize,
                    b.ins().iconst(types::I64, i64::from(st.num_params)),
                )
            } else {
                (jit_gen_table_append_multirets as *const () as usize, lower_expr(b, st, item)?)
            };
            emit_call_void(b, cc, fn_addr, &[st.ctx_ptr, tbl, k_raw, arg3]);
            break;
        }
        let k_dyn = b.ins().iconst(types::I64, encode_inline_int((idx + 1) as i64) as i64);
        let v = lower_expr(b, st, item)?;
        emit_call_void(
            b,
            cc,
            jit_gen_table_set as *const () as usize,
            &[st.ctx_ptr, tbl, k_dyn, v],
        );
    }
    for (k_e, v_e) in map_items {
        if let GeneralExpr::ConstStr(sid) = k_e {
            let sid_v = b.ins().iconst(types::I64, i64::from(*sid));
            let v = lower_expr(b, st, v_e)?;
            emit_call_void(
                b,
                cc,
                super::super::table_index::jit_gen_table_set_const_str as *const () as usize,
                &[st.ctx_ptr, tbl, sid_v, v],
            );
        } else {
            let k = lower_expr(b, st, k_e)?;
            let v_may_gc = expr_may_gc(v_e);
            if v_may_gc {
                emit_temp_root_push(b, st, k);
            }
            let v = lower_expr(b, st, v_e)?;
            if v_may_gc {
                emit_temp_root_pop(b, st, 1);
            }
            emit_call_void(
                b,
                cc,
                jit_gen_table_set as *const () as usize,
                &[st.ctx_ptr, tbl, k, v],
            );
            check_abort_status(b, st);
        }
    }
    if tbl_items_may_gc {
        emit_temp_root_pop(b, st, 1);
    }
    Ok(tbl)
}

/// Returns `true` iff evaluating `expr` may invoke arbitrary Lua/builtin code (and thus trigger GC).
pub(in super::super) use super::vm_link::{
    emit_temp_root_pop, emit_temp_root_pop_if, emit_temp_root_push, emit_temp_root_push_if_heap,
    expr_may_be_unrooted_gc_val, expr_may_gc,
};

pub(in super::super) fn emit_push_call_args(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    args: &[GeneralExpr],
) -> Result<Value, JitMutatorError> {
    let cc = st.call_conv;
    let n = args.len();
    let any_may_gc = args.iter().skip(1).any(expr_may_gc);
    if let Some(last) = args.last() {
        let is_va = matches!(last, GeneralExpr::VarargFirst);
        let is_call = matches!(last, GeneralExpr::Call { .. } | GeneralExpr::BuiltinCall { .. });
        if is_va || is_call {
            let mut head_vals = Vec::with_capacity(n - 1);
            let mut pushed_roots = 0usize;
            for a in &args[..n - 1] {
                let v = lower_expr(b, st, a)?;
                if any_may_gc {
                    emit_temp_root_push(b, st, v);
                    pushed_roots += 1;
                }
                head_vals.push(v);
            }
            let tail_arg = if is_va {
                b.ins().iconst(types::I64, i64::from(st.num_params))
            } else {
                lower_expr(b, st, last)?
            };
            emit_temp_root_pop(b, st, pushed_roots);
            for av in &head_vals {
                emit_call_void(b, cc, jit_gen_push_arg as *const () as usize, &[st.ctx_ptr, *av]);
            }
            let fn_addr = if is_va {
                jit_gen_push_varargs as *const () as usize
            } else {
                jit_gen_push_multirets as *const () as usize
            };
            let extra = emit_call_ret(b, cc, fn_addr, &[st.ctx_ptr, tail_arg]);
            return Ok(b.ins().iadd_imm_s(extra, head_vals.len() as i64));
        }
    }
    let mut arg_vals = Vec::with_capacity(n);
    let mut pushed_roots = 0usize;
    for (idx, a) in args.iter().enumerate() {
        let v = lower_expr(b, st, a)?;
        if any_may_gc && idx + 1 < n {
            emit_temp_root_push(b, st, v);
            pushed_roots += 1;
        }
        arg_vals.push(v);
    }
    emit_temp_root_pop(b, st, pushed_roots);
    for av in &arg_vals {
        emit_call_void(b, cc, jit_gen_push_arg as *const () as usize, &[st.ctx_ptr, *av]);
    }
    Ok(b.ins().iconst(types::I64, arg_vals.len() as i64))
}
