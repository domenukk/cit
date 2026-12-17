//! Inline Cranelift signed-int arithmetic, bitwise, division/modulo, comparison, PRNG,
//! concat-chain, and rotated-loop fast-path emitters for [`super::codegen`].

mod inline_ic;

pub(super) use self::inline_ic::{
    emit_inline_or_host_map_get_const_str, emit_inline_or_host_map_set_const_str,
    emit_inline_or_host_table_get, emit_inline_or_host_table_set, try_emit_fast_eq_i8,
    try_lower_setmetatable_fast,
};

use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{
    types, Block as ClifBlock, BlockArg, InstBuilder, MemFlagsData, Value,
};
use cranelift_frontend::FunctionBuilder;

use super::codegen::{
    check_abort_status, emit_bool_from_i8, emit_both_int48, emit_call_ret, emit_fits_int48,
    emit_fuel_check_n, emit_fuel_check_val, emit_is_int48, emit_tag_int48, emit_tag_nonneg_int48,
    emit_unbox_int48, lower_expr, lower_stmt, GenClifState,
};
use super::fast_types::{JitTableFast, STR_TAG_HI_S, TABLE_TAG_HI_S, TBL_FAST_WRITE_BLOCK_MASK};
use super::metatables::{jit_gen_concat3, jit_gen_concat4};
use super::runtime::{jit_gen_arith, jit_gen_bitop, jit_gen_cmp, jit_gen_concat};
use super::runtime_builtins::{jit_gen_builtin_call_reg, GeneralBuiltin};
use super::{
    encode_inline_int, GeneralExpr, GeneralStmt, DYN_NIL, INT48_PREFIX_VAL, NAN_TAG_START,
};
use crate::jit::mutator_jit::lua_parser::LuaTok;
use crate::jit::mutator_jit::{
    JitMutatorContext, JitMutatorError, SPLITMIX_GAMMA, SPLITMIX_MUL1, SPLITMIX_MUL2,
};

#[inline]
fn dyn_val_to_f64_or_int48(
    b: &mut FunctionBuilder<'_>,
    v: Value,
    is_flt: Value,
    is_i48: Value,
) -> (Value, Value) {
    let ok = b.ins().bor(is_flt, is_i48);
    let f_bits = b.ins().bitcast(types::F64, MemFlagsData::new(), v);
    let i_raw = emit_unbox_int48(b, v);
    let f_from_i = b.ins().fcvt_from_sint(types::F64, i_raw);
    let fv = b.ins().select(is_flt, f_bits, f_from_i);
    (ok, fv)
}

#[inline]
fn emit_f64_arith_bits(
    b: &mut FunctionBuilder<'_>,
    lf: Value,
    rf: Value,
    op_code_imm: i64,
) -> Value {
    let res_f64 = match op_code_imm {
        0 => b.ins().fadd(lf, rf),
        1 => b.ins().fsub(lf, rf),
        2 => b.ins().fmul(lf, rf),
        _ => b.ins().fdiv(lf, rf),
    };
    super::codegen::float_ssa::emit_box_f64(b, res_f64)
}

fn emit_inline_flt_or_host_arith(
    b: &mut FunctionBuilder<'_>,
    st: &GenClifState<'_>,
    lv: Value,
    rv: Value,
    op_code_imm: i64,
    (flt_chk_b, slow_b, merge_b): (ClifBlock, ClifBlock, ClifBlock),
) {
    let (flt_b, mix_chk_b, mix_b) = (b.create_block(), b.create_block(), b.create_block());
    b.switch_to_block(flt_chk_b);
    let nan_tag = b.ins().iconst(types::I64, NAN_TAG_START as i64);
    let l_flt = b.ins().icmp(IntCC::UnsignedLessThan, lv, nan_tag);
    let r_flt = b.ins().icmp(IntCC::UnsignedLessThan, rv, nan_tag);
    let both_flt = b.ins().band(l_flt, r_flt);
    b.ins().brif(both_flt, flt_b, &[], mix_chk_b, &[]);

    b.switch_to_block(flt_b);
    let lf = b.ins().bitcast(types::F64, MemFlagsData::new(), lv);
    let rf = b.ins().bitcast(types::F64, MemFlagsData::new(), rv);
    let flt_bits = emit_f64_arith_bits(b, lf, rf, op_code_imm);
    b.ins().jump(merge_b, &[BlockArg::Value(flt_bits)]);

    b.switch_to_block(mix_chk_b);
    let l_i48 = emit_is_int48(b, lv);
    let r_i48 = emit_is_int48(b, rv);
    let (l_ok, mlf) = dyn_val_to_f64_or_int48(b, lv, l_flt, l_i48);
    let (r_ok, mrf) = dyn_val_to_f64_or_int48(b, rv, r_flt, r_i48);
    let both_num = b.ins().band(l_ok, r_ok);
    b.ins().brif(both_num, mix_b, &[], slow_b, &[]);

    b.switch_to_block(mix_b);
    let mix_bits = emit_f64_arith_bits(b, mlf, mrf, op_code_imm);
    b.ins().jump(merge_b, &[BlockArg::Value(mix_bits)]);

    b.switch_to_block(slow_b);
    st.flush_pending_diag(b);
    let op_code = b.ins().iconst(types::I64, op_code_imm);
    let slow_res = emit_call_ret(
        b,
        st.call_conv,
        jit_gen_arith as *const () as usize,
        &[st.ctx_ptr, op_code, lv, rv],
    );
    check_abort_status(b, st);
    b.ins().jump(merge_b, &[BlockArg::Value(slow_res)]);
}

/// Emit inline `int48` `+`/`-`/`*` plus inline IEEE-754 `f64` and mixed `float`/`int48`
/// `+`/`-`/`*`/`/` (zero heap allocation, zero FFI), falling back to `jit_gen_arith` on `int48`
/// overflow, `KIND_BOXED_INT`, numeric strings, or metatables.
pub(super) fn emit_inline_or_host_add_sub(
    b: &mut FunctionBuilder<'_>,
    st: &GenClifState<'_>,
    lv: Value,
    rv: Value,
    op_code_imm: i64,
    prefer_f64: bool,
) -> Value {
    let (flt_chk_b, slow_b, merge_b) = (b.create_block(), b.create_block(), b.create_block());
    b.append_block_param(merge_b, types::I64);
    if op_code_imm == 3 || prefer_f64 {
        b.ins().jump(flt_chk_b, &[]);
    } else {
        let int_b = b.create_block();
        let both_i48 = emit_both_int48(b, lv, rv);
        b.ins().brif(both_i48, int_b, &[], flt_chk_b, &[]);

        b.switch_to_block(int_b);
        let li = emit_unbox_int48(b, lv);
        let ri = emit_unbox_int48(b, rv);
        let raw_res = match op_code_imm {
            0 => b.ins().iadd(li, ri),
            1 => b.ins().isub(li, ri),
            _ => b.ins().imul(li, ri),
        };
        let fits = emit_fits_int48(b, raw_res);
        let tagged = emit_tag_int48(b, raw_res);
        b.ins().brif(fits, merge_b, &[BlockArg::Value(tagged)], slow_b, &[]);
    }
    emit_inline_flt_or_host_arith(b, st, lv, rv, op_code_imm, (flt_chk_b, slow_b, merge_b));
    b.switch_to_block(merge_b);
    b.block_params(merge_b)[0]
}

/// Inline Cranelift fast path for `lhs // d` (`arith_code == 4`) and `lhs % d` (`arith_code == 5`)
/// when `lhs` is a non-negative inline `int48` `< 2^46` and `d` is `1..2^47`.
pub(super) fn emit_inline_or_host_divmod_const(
    b: &mut FunctionBuilder<'_>,
    st: &GenClifState<'_>,
    lv: Value,
    rv: Value,
    d: i64,
    arith_code: i64,
) -> Value {
    let prefix = b.ins().iconst(types::I64, INT48_PREFIX_VAL as i64);
    let l_raw = b.ins().isub(lv, prefix);
    let high = b.ins().ushr_imm_u(l_raw, 46);
    let is_fast = b.ins().icmp_imm_s(IntCC::Equal, high, 0);
    let (fast_b, slow_b, merge_b) = (b.create_block(), b.create_block(), b.create_block());
    b.append_block_param(merge_b, types::I64);
    b.ins().brif(is_fast, fast_b, &[], slow_b, &[]);

    b.switch_to_block(fast_b);
    let raw_res = if (d as u64).is_power_of_two() {
        let sh = (d as u64).trailing_zeros() as i64;
        if arith_code == 4 {
            b.ins().ushr_imm_u(l_raw, sh)
        } else {
            b.ins().band_imm_u(l_raw, d - 1)
        }
    } else if arith_code == 4 {
        b.ins().udiv_imm_u(l_raw, d)
    } else {
        b.ins().urem_imm_u(l_raw, d)
    };
    let fast_res = b.ins().bor(raw_res, prefix);
    b.ins().jump(merge_b, &[BlockArg::Value(fast_res)]);

    b.switch_to_block(slow_b);
    st.flush_pending_diag(b);
    let c_arg = b.ins().iconst(types::I64, arith_code);
    let slow_res = emit_call_ret(
        b,
        st.call_conv,
        jit_gen_arith as *const () as usize,
        &[st.ctx_ptr, c_arg, lv, rv],
    );
    check_abort_status(b, st);
    b.ins().jump(merge_b, &[BlockArg::Value(slow_res)]);

    b.switch_to_block(merge_b);
    b.block_params(merge_b)[0]
}

/// Emit inline `int48` `&`, `|`, `~`, `<<`, `>>` (overflowing shifts fall back to `jit_gen_bitop`).
pub(super) fn emit_inline_or_host_bitop(
    b: &mut FunctionBuilder<'_>,
    st: &GenClifState<'_>,
    lv: Value,
    rv: Value,
    bit_code: i64,
) -> Value {
    let (slow_b, merge_b) = (b.create_block(), b.create_block());
    b.append_block_param(merge_b, types::I64);
    if bit_code <= 2 {
        let both_i48 = emit_both_int48(b, lv, rv);
        let candidate = match bit_code {
            0 => b.ins().band(lv, rv),
            1 => b.ins().bor(lv, rv),
            _ => {
                let x = b.ins().bxor(lv, rv);
                let prefix = b.ins().iconst(types::I64, INT48_PREFIX_VAL as i64);
                b.ins().bor(x, prefix)
            }
        };
        b.ins().brif(both_i48, merge_b, &[BlockArg::Value(candidate)], slow_b, &[]);
    } else {
        let shift_b = b.create_block();
        let l_ok = emit_is_int48(b, lv);
        let prefix = b.ins().iconst(types::I64, INT48_PREFIX_VAL as i64);
        let r_raw = b.ins().isub(rv, prefix);
        let r_ok = b.ins().icmp_imm_s(IntCC::UnsignedLessThan, r_raw, 64);
        let in_ok = b.ins().band(l_ok, r_ok);
        b.ins().brif(in_ok, shift_b, &[], slow_b, &[]);

        b.switch_to_block(shift_b);
        let l_raw = emit_unbox_int48(b, lv);
        let raw_res =
            if bit_code == 3 { b.ins().ishl(l_raw, r_raw) } else { b.ins().ushr(l_raw, r_raw) };
        let fits = emit_fits_int48(b, raw_res);
        let tagged = emit_tag_int48(b, raw_res);
        b.ins().brif(fits, merge_b, &[BlockArg::Value(tagged)], slow_b, &[]);
    }

    b.switch_to_block(slow_b);
    st.flush_pending_diag(b);
    let c_arg = b.ins().iconst(types::I64, bit_code);
    let slow_res = emit_call_ret(
        b,
        st.call_conv,
        jit_gen_bitop as *const () as usize,
        &[st.ctx_ptr, c_arg, lv, rv],
    );
    check_abort_status(b, st);
    b.ins().jump(merge_b, &[BlockArg::Value(slow_res)]);

    b.switch_to_block(merge_b);
    b.block_params(merge_b)[0]
}

fn emit_str_eq_cmp_i8(
    b: &mut FunctionBuilder<'_>,
    st: &GenClifState<'_>,
    (lv, rv): (Value, Value),
    cmp_code: i64,
    (str_chk_b, slow_b, merge_b): (ClifBlock, ClifBlock, ClifBlock),
) {
    b.switch_to_block(str_chk_b);
    let l_tag = b.ins().sshr_imm_u(lv, 32);
    let r_tag = b.ins().sshr_imm_u(rv, 32);
    let l_str = b.ins().icmp_imm_s(IntCC::Equal, l_tag, STR_TAG_HI_S);
    let r_str = b.ins().icmp_imm_s(IntCC::Equal, r_tag, STR_TAG_HI_S);
    let both_str = b.ins().band(l_str, r_str);
    let str_id_b = b.create_block();
    let str_dedup_b = b.create_block();
    b.ins().brif(both_str, str_id_b, &[], slow_b, &[]);

    b.switch_to_block(str_id_b);
    let same = b.ins().icmp(IntCC::Equal, lv, rv);
    let eq_true = b.ins().iconst(types::I8, i64::from(cmp_code == 0));
    b.ins().brif(same, merge_b, &[BlockArg::Value(eq_true)], str_dedup_b, &[]);

    b.switch_to_block(str_dedup_b);
    let dedup = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::DEDUP_CONST_STR_COUNT_OFFSET,
    );
    let lsid = b.ins().band_imm_u(lv, 0xFFFF_FFFF);
    let rsid = b.ins().band_imm_u(rv, 0xFFFF_FFFF);
    let ld = b.ins().icmp(IntCC::UnsignedLessThan, lsid, dedup);
    let rd = b.ins().icmp(IntCC::UnsignedLessThan, rsid, dedup);
    let both_dedup = b.ins().band(ld, rd);
    let neq_true = b.ins().iconst(types::I8, i64::from(cmp_code == 1));
    b.ins().brif(both_dedup, merge_b, &[BlockArg::Value(neq_true)], slow_b, &[]);
}

/// Emit inline `int48`, IEEE-754 `f64`, mixed `float`/`int48`, and `KIND_STR` comparison
/// returning an `I8` (`0` or `1`) predicate.
pub(super) fn emit_inline_or_host_cmp_i8(
    b: &mut FunctionBuilder<'_>,
    st: &GenClifState<'_>,
    lv: Value,
    rv: Value,
    cmp_code: i64,
) -> Value {
    let both_i48 = emit_both_int48(b, lv, rv);
    let (fast_b, flt_chk_b, flt_b, mix_chk_b, mix_b, slow_b, merge_b) = (
        b.create_block(),
        b.create_block(),
        b.create_block(),
        b.create_block(),
        b.create_block(),
        b.create_block(),
        b.create_block(),
    );
    let str_chk_opt = (cmp_code <= 1).then(|| b.create_block());
    b.append_block_param(merge_b, types::I8);
    b.ins().brif(both_i48, fast_b, &[], flt_chk_b, &[]);

    b.switch_to_block(fast_b);
    let icc = match cmp_code {
        0 => IntCC::Equal,
        1 => IntCC::NotEqual,
        2 => IntCC::SignedLessThan,
        3 => IntCC::SignedLessThanOrEqual,
        4 => IntCC::SignedGreaterThan,
        _ => IntCC::SignedGreaterThanOrEqual,
    };
    let cmp_b = if cmp_code <= 1 {
        b.ins().icmp(icc, lv, rv)
    } else {
        let li = emit_unbox_int48(b, lv);
        let ri = emit_unbox_int48(b, rv);
        b.ins().icmp(icc, li, ri)
    };
    b.ins().jump(merge_b, &[BlockArg::Value(cmp_b)]);

    let fcc = match cmp_code {
        0 => FloatCC::Equal,
        1 => FloatCC::NotEqual,
        2 => FloatCC::LessThan,
        3 => FloatCC::LessThanOrEqual,
        4 => FloatCC::GreaterThan,
        _ => FloatCC::GreaterThanOrEqual,
    };
    b.switch_to_block(flt_chk_b);
    let nan_tag = b.ins().iconst(types::I64, NAN_TAG_START as i64);
    let l_flt = b.ins().icmp(IntCC::UnsignedLessThan, lv, nan_tag);
    let r_flt = b.ins().icmp(IntCC::UnsignedLessThan, rv, nan_tag);
    let both_flt = b.ins().band(l_flt, r_flt);
    b.ins().brif(both_flt, flt_b, &[], mix_chk_b, &[]);

    b.switch_to_block(flt_b);
    let lf = b.ins().bitcast(types::F64, MemFlagsData::new(), lv);
    let rf = b.ins().bitcast(types::F64, MemFlagsData::new(), rv);
    let fcmp_b = b.ins().fcmp(fcc, lf, rf);
    b.ins().jump(merge_b, &[BlockArg::Value(fcmp_b)]);

    b.switch_to_block(mix_chk_b);
    let l_i48 = emit_is_int48(b, lv);
    let r_i48 = emit_is_int48(b, rv);
    let (l_ok, mlf) = dyn_val_to_f64_or_int48(b, lv, l_flt, l_i48);
    let (r_ok, mrf) = dyn_val_to_f64_or_int48(b, rv, r_flt, r_i48);
    let both_num = b.ins().band(l_ok, r_ok);
    b.ins().brif(both_num, mix_b, &[], str_chk_opt.unwrap_or(slow_b), &[]);

    b.switch_to_block(mix_b);
    let mcmp_b = b.ins().fcmp(fcc, mlf, mrf);
    b.ins().jump(merge_b, &[BlockArg::Value(mcmp_b)]);

    if let Some(str_chk_b) = str_chk_opt {
        emit_str_eq_cmp_i8(b, st, (lv, rv), cmp_code, (str_chk_b, slow_b, merge_b));
    }

    b.switch_to_block(slow_b);
    st.flush_pending_diag(b);
    let c_arg = b.ins().iconst(types::I64, cmp_code);
    let slow_res = emit_call_ret(
        b,
        st.call_conv,
        jit_gen_cmp as *const () as usize,
        &[st.ctx_ptr, c_arg, lv, rv],
    );
    check_abort_status(b, st);
    let slow_i8 = super::codegen::emit_is_truthy(b, slow_res);
    b.ins().jump(merge_b, &[BlockArg::Value(slow_i8)]);

    b.switch_to_block(merge_b);
    b.block_params(merge_b)[0]
}

pub(super) fn emit_inline_or_host_cmp(
    b: &mut FunctionBuilder<'_>,
    st: &GenClifState<'_>,
    lv: Value,
    rv: Value,
    cmp_code: i64,
) -> Value {
    let i8_res = emit_inline_or_host_cmp_i8(b, st, lv, rv, cmp_code);
    emit_bool_from_i8(b, i8_res)
}

pub(super) fn emit_rotated_int_loop(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    loop_var: u32,
    (start_v, end_v, step_c): (Value, Value, i64),
    precharged_fuel: bool,
    body: &[GeneralStmt],
    exit_b: ClifBlock,
) -> Result<(), JitMutatorError> {
    if st.hoisted_table_arr.is_none()
        && super::codegen::int_ssa::try_emit_unboxed_accum_int_loop(
            b,
            st,
            loop_var,
            (start_v, end_v, step_c),
            precharged_fuel,
            body,
            exit_b,
        )?
    {
        return Ok(());
    }
    let has_iters = b.ins().icmp(IntCC::UnsignedLessThanOrEqual, start_v, end_v);
    if !st.is_main {
        let hm = b.ins().uload8(
            types::I64,
            MemFlagsData::trusted(),
            st.ctx_ptr,
            JitMutatorContext::HOOK_MASK_OFFSET,
        );
        let cbit = b
            .ins()
            .band_imm_u(hm, i64::from(super::runtime_builtins::debug_hooks::HOOK_MASK_COUNT));
        let has_cnt = b.ins().icmp_imm_s(IntCC::NotEqual, cbit, 0);
        let (fp_cnt_b, fp_cont_b) = (b.create_block(), b.create_block());
        b.ins().brif(has_cnt, fp_cnt_b, &[], fp_cont_b, &[]);
        b.switch_to_block(fp_cnt_b);
        let tick4 = super::runtime_builtins::debug_hooks::jit_gen_tick_count_hook_forprep
            as *const () as usize;
        super::codegen::emit_call_void(b, st.call_conv, tick4, &[st.ctx_ptr]);
        check_abort_status(b, st);
        b.ins().jump(fp_cont_b, &[]);
        b.switch_to_block(fp_cont_b);
    }
    let body_b = b.create_block();
    b.append_block_param(body_b, types::I64);
    b.ins().brif(has_iters, body_b, &[BlockArg::Value(start_v)], exit_b, &[]);
    b.switch_to_block(body_b);
    if !precharged_fuel {
        emit_fuel_check_n(b, st, 1);
    } else if !st.is_main {
        let hm = b.ins().uload8(
            types::I64,
            MemFlagsData::trusted(),
            st.ctx_ptr,
            JitMutatorContext::HOOK_MASK_OFFSET,
        );
        let cbit = b
            .ins()
            .band_imm_u(hm, i64::from(super::runtime_builtins::debug_hooks::HOOK_MASK_COUNT));
        let has_cnt = b.ins().icmp_imm_s(IntCC::NotEqual, cbit, 0);
        let (cnt_b, post_cnt_b) = (b.create_block(), b.create_block());
        b.ins().brif(has_cnt, cnt_b, &[], post_cnt_b, &[]);
        b.switch_to_block(cnt_b);
        let tick1 =
            super::runtime_builtins::debug_hooks::jit_gen_tick_count_hook as *const () as usize;
        super::codegen::emit_call_void(b, st.call_conv, tick1, &[st.ctx_ptr]);
        check_abort_status(b, st);
        b.ins().jump(post_cnt_b, &[]);
        b.switch_to_block(post_cnt_b);
    }
    let cur_val = b.block_params(body_b)[0];
    b.def_var(st.script_vars[loop_var as usize], cur_val);
    st.loop_exit_stack.push(exit_b);
    for s in body {
        lower_stmt(b, st, s)?;
    }
    st.loop_exit_stack.pop();
    let next_val = b.ins().iadd_imm_s(cur_val, step_c);
    let in_range = b.ins().icmp(IntCC::UnsignedLessThanOrEqual, next_val, end_v);
    b.ins().brif(in_range, body_b, &[BlockArg::Value(next_val)], exit_b, &[]);
    Ok(())
}

pub(super) fn emit_hoisted_table_loop(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    (t_var, loop_var): (u32, u32),
    bounds: (Value, Value, i64),
    precharged_fuel: bool,
    body: &[GeneralStmt],
    (fallback_b, exit_b): (ClifBlock, ClifBlock),
) -> Result<(), JitMutatorError> {
    let (_, end_v, _) = bounds;
    let tv = st.read_var_boxed(b, t_var);
    let tag_hi = b.ins().sshr_imm_u(tv, 32);
    let tid = b.ins().band_imm_u(tv, 0xFFFF_FFFF);
    let is_tbl = b.ins().icmp_imm_s(IntCC::Equal, tag_hi, TABLE_TAG_HI_S);
    let prefix = b.ins().iconst(types::I64, INT48_PREFIX_VAL as i64);
    let end_raw = b.ins().isub(end_v, prefix);
    let bound_ok = b.ins().icmp_imm_s(IntCC::UnsignedLessThanOrEqual, end_raw, 65_536);
    let (tid_b, hdr_b, fast_pre_b) = (b.create_block(), b.create_block(), b.create_block());
    let tmp_8 = b.ins().band(is_tbl, bound_ok);
    b.ins().brif(tmp_8, tid_b, &[], fallback_b, &[]);

    b.switch_to_block(tid_b);
    let tcap = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::TABLES_LEN_OFFSET,
    );
    let tid_ok = b.ins().icmp(IntCC::UnsignedLessThan, tid, tcap);
    b.ins().brif(tid_ok, hdr_b, &[], fallback_b, &[]);

    b.switch_to_block(hdr_b);
    let tbase = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::TABLES_PTR_OFFSET,
    );
    let tmp_9 = b.ins().ishl_imm_u(tid, JitTableFast::SIZE_SHIFT);
    let hdr = b.ins().iadd(tbase, tmp_9);
    let flags = b.ins().uload32(MemFlagsData::trusted(), hdr, JitTableFast::FLAGS_OFFSET);
    let tmp_10 = b.ins().band_imm_u(flags, TBL_FAST_WRITE_BLOCK_MASK);
    let clean = b.ins().icmp_imm_s(IntCC::Equal, tmp_10, 0);
    let dlen = b.ins().uload32(MemFlagsData::trusted(), hdr, JitTableFast::ARRAY_DENSE_LEN_OFFSET);
    let len_ok = b.ins().icmp(IntCC::UnsignedLessThanOrEqual, end_raw, dlen);
    let tmp_11 = b.ins().band(clean, len_ok);
    b.ins().brif(tmp_11, fast_pre_b, &[], fallback_b, &[]);

    b.switch_to_block(fast_pre_b);
    if !precharged_fuel {
        emit_fuel_check_val(b, st, end_raw);
    }
    let arr_ptr =
        b.ins().load(types::I64, MemFlagsData::trusted(), hdr, JitTableFast::ARRAY_PTR_OFFSET);
    let prev_iv = st.nonneg_int_vars.get(loop_var as usize).copied().flatten();
    if let Some(slot) = st.nonneg_int_vars.get_mut(loop_var as usize) {
        *slot = Some(1024);
    }
    let prev_hoisted = st.hoisted_table_arr.replace((t_var, loop_var, arr_ptr));
    emit_rotated_int_loop(b, st, loop_var, bounds, true, body, exit_b)?;
    st.hoisted_table_arr = prev_hoisted;
    if let Some(slot) = st.nonneg_int_vars.get_mut(loop_var as usize) {
        *slot = prev_iv;
    }
    Ok(())
}

pub(super) use super::rebase::filter_func_frame_local_upvals;

fn emit_inline_splitmix64(b: &mut FunctionBuilder<'_>, ctx_ptr: Value) -> Value {
    let seed =
        b.ins().load(types::I64, MemFlagsData::trusted(), ctx_ptr, JitMutatorContext::SEED_OFFSET);
    let gamma = b.ins().iconst(types::I64, SPLITMIX_GAMMA as i64);
    let next_seed = b.ins().iadd(seed, gamma);
    b.ins().store(MemFlagsData::trusted(), next_seed, ctx_ptr, JitMutatorContext::SEED_OFFSET);
    let tmp_12 = b.ins().ushr_imm_u(next_seed, 30);
    let x1 = b.ins().bxor(next_seed, tmp_12);
    let m1 = b.ins().iconst(types::I64, SPLITMIX_MUL1 as i64);
    let z1 = b.ins().imul(x1, m1);
    let tmp_13 = b.ins().ushr_imm_u(z1, 27);
    let x2 = b.ins().bxor(z1, tmp_13);
    let m2 = b.ins().iconst(types::I64, SPLITMIX_MUL2 as i64);
    let z2 = b.ins().imul(x2, m2);
    let tmp_14 = b.ins().ushr_imm_u(z2, 31);
    b.ins().bxor(z2, tmp_14)
}

fn emit_rem_const_u64(b: &mut FunctionBuilder<'_>, draw: Value, span: u64) -> Value {
    if span <= 1 {
        b.ins().iconst(types::I64, 0)
    } else if span.is_power_of_two() {
        b.ins().band_imm_u(draw, (span - 1) as i64)
    } else {
        b.ins().urem_imm_u(draw, span as i64)
    }
}

pub(super) fn try_emit_inline_prng_builtin(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    builtin: GeneralBuiltin,
    args: &[GeneralExpr],
) -> Result<Option<Value>, JitMutatorError> {
    if builtin == GeneralBuiltin::LuaflRandBelow && args.len() == 1 {
        if let GeneralExpr::Int(c) = args[0] {
            if (0..=1).contains(&c) {
                return Ok(Some(b.ins().iconst(types::I64, encode_inline_int(0) as i64)));
            }
            if c > 1 && (c as u64) < (1u64 << 47) {
                let draw = emit_inline_splitmix64(b, st.ctx_ptr);
                let rem = emit_rem_const_u64(b, draw, c as u64);
                return Ok(Some(emit_tag_nonneg_int48(b, rem)));
            }
        }
        let a0 = lower_expr(b, st, &args[0])?;
        let nil = b.ins().iconst(types::I64, DYN_NIL as i64);
        let prefix = b.ins().iconst(types::I64, INT48_PREFIX_VAL as i64);
        let a0_raw = b.ins().isub(a0, prefix);
        let tmp_15 = b.ins().ushr_imm_u(a0_raw, 46);
        let is_unboxed_nonneg = b.ins().icmp_imm_s(IntCC::Equal, tmp_15, 0);
        let (fast_b, draw_b, slow_b, merge_b) =
            (b.create_block(), b.create_block(), b.create_block(), b.create_block());
        b.append_block_param(merge_b, types::I64);
        b.ins().brif(is_unboxed_nonneg, fast_b, &[], slow_b, &[]);

        b.switch_to_block(fast_b);
        let zero = b.ins().iconst(types::I64, encode_inline_int(0) as i64);
        let gt1 = b.ins().icmp_imm_s(IntCC::SignedGreaterThan, a0_raw, 1);
        b.ins().brif(gt1, draw_b, &[], merge_b, &[BlockArg::Value(zero)]);

        b.switch_to_block(draw_b);
        let draw = emit_inline_splitmix64(b, st.ctx_ptr);
        let r_raw = b.ins().urem(draw, a0_raw);
        let r = b.ins().bor(r_raw, prefix);
        b.ins().jump(merge_b, &[BlockArg::Value(r)]);

        b.switch_to_block(slow_b);
        let p_arg = b.ins().iconst(types::I64, (1i64 << 32) | (builtin as u32 as i64));
        let slow_r = emit_call_ret(
            b,
            st.call_conv,
            jit_gen_builtin_call_reg as *const () as usize,
            &[st.ctx_ptr, p_arg, a0, nil, nil, nil],
        );
        check_abort_status(b, st);
        b.ins().jump(merge_b, &[BlockArg::Value(slow_r)]);

        b.switch_to_block(merge_b);
        return Ok(Some(b.block_params(merge_b)[0]));
    }
    Ok(None)
}

pub(super) use super::rebase::mark_uninit_reads_in_stmts;

fn collect_concat_parts<'a>(expr: &'a GeneralExpr, out: &mut Vec<&'a GeneralExpr>) {
    if let GeneralExpr::Binary { op: LuaTok::Concat, lhs, rhs } = expr {
        if out.len() < 3 {
            collect_concat_parts(lhs, out);
            collect_concat_parts(rhs, out);
            return;
        }
    }
    out.push(expr);
}

fn lower_multi_concat_parts(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    parts: &[&GeneralExpr],
) -> Result<Value, JitMutatorError> {
    let cc = st.call_conv;
    let later_may_gc = parts.iter().skip(1).any(|p| super::codegen::loops::expr_may_gc(p));
    let v0 = lower_expr(b, st, parts[0])?;
    if later_may_gc {
        super::codegen::loops::emit_temp_root_push(b, st, v0);
    }
    let v1 = lower_expr(b, st, parts[1])?;
    if later_may_gc {
        super::codegen::loops::emit_temp_root_push(b, st, v1);
    }
    if parts.len() == 3 {
        let v2 = lower_expr(b, st, parts[2])?;
        if later_may_gc {
            super::codegen::loops::emit_temp_root_pop(b, st, 2);
        }
        let res =
            emit_call_ret(b, cc, jit_gen_concat3 as *const () as usize, &[st.ctx_ptr, v0, v1, v2]);
        check_abort_status(b, st);
        return Ok(res);
    }
    let v2 = lower_expr(b, st, parts[2])?;
    if later_may_gc {
        super::codegen::loops::emit_temp_root_push(b, st, v2);
    }
    let v3 = lower_expr(b, st, parts[3])?;
    if later_may_gc {
        super::codegen::loops::emit_temp_root_pop(b, st, 3);
    }
    let mut res =
        emit_call_ret(b, cc, jit_gen_concat4 as *const () as usize, &[st.ctx_ptr, v0, v1, v2, v3]);
    check_abort_status(b, st);
    for &tail in &parts[4..] {
        let tail_gc = super::codegen::loops::expr_may_gc(tail);
        if tail_gc {
            super::codegen::loops::emit_temp_root_push(b, st, res);
        }
        let tv = lower_expr(b, st, tail)?;
        if tail_gc {
            super::codegen::loops::emit_temp_root_pop(b, st, 1);
        }
        res = emit_call_ret(b, cc, jit_gen_concat as *const () as usize, &[st.ctx_ptr, res, tv]);
        check_abort_status(b, st);
    }
    Ok(res)
}

pub(super) fn lower_concat_chain(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    lhs: &GeneralExpr,
    rhs: &GeneralExpr,
) -> Result<Value, JitMutatorError> {
    let cc = st.call_conv;
    let mut parts = Vec::with_capacity(4);
    collect_concat_parts(lhs, &mut parts);
    collect_concat_parts(rhs, &mut parts);
    if parts.len() >= 3 {
        return lower_multi_concat_parts(b, st, &parts);
    }
    let cat_diag = st.pending_diag;
    if let GeneralExpr::BuiltinCall { name, args } = rhs {
        if name == "tostring" && args.len() == 1 {
            let lv = lower_expr(b, st, lhs)?;
            let clean =
                super::codegen_expr::emit_env_clean_i8(b, st, super::fast_types::ENV_DIRTY_BASE);
            let (fast_b, slow_b, merge_b) = (b.create_block(), b.create_block(), b.create_block());
            b.append_block_param(merge_b, types::I64);
            b.ins().brif(clean, fast_b, &[], slow_b, &[]);

            b.switch_to_block(fast_b);
            let f_root = (super::codegen::loops::expr_may_gc(&args[0])
                && super::codegen::loops::expr_may_be_unrooted_gc_val(lhs))
            .then(|| super::codegen::loops::emit_temp_root_push_if_heap(b, st, lv));
            let av = lower_expr(b, st, &args[0])?;
            if let Some(flag) = f_root {
                super::codegen::loops::emit_temp_root_pop_if(b, st, flag);
            }
            st.pending_diag = cat_diag;
            st.flush_pending_diag(b);
            let fn_addr =
                super::runtime_builtins::table_ops::jit_gen_concat_tostring as *const () as usize;
            let fres = emit_call_ret(b, cc, fn_addr, &[st.ctx_ptr, lv, av]);
            check_abort_status(b, st);
            b.ins().jump(merge_b, &[BlockArg::Value(fres)]);

            b.switch_to_block(slow_b);
            let s_root = super::codegen::loops::expr_may_be_unrooted_gc_val(lhs)
                .then(|| super::codegen::loops::emit_temp_root_push_if_heap(b, st, lv));
            let rv = lower_expr(b, st, rhs)?;
            if let Some(flag) = s_root {
                super::codegen::loops::emit_temp_root_pop_if(b, st, flag);
            }
            st.pending_diag = cat_diag;
            st.flush_pending_diag(b);
            let sres =
                emit_call_ret(b, cc, jit_gen_concat as *const () as usize, &[st.ctx_ptr, lv, rv]);
            check_abort_status(b, st);
            b.ins().jump(merge_b, &[BlockArg::Value(sres)]);

            b.switch_to_block(merge_b);
            return Ok(b.block_params(merge_b)[0]);
        }
    }
    let lv = lower_expr(b, st, lhs)?;
    let root_flag = (super::codegen::loops::expr_may_gc(rhs)
        && super::codegen::loops::expr_may_be_unrooted_gc_val(lhs))
    .then(|| super::codegen::loops::emit_temp_root_push_if_heap(b, st, lv));
    let rv = lower_expr(b, st, rhs)?;
    if let Some(flag) = root_flag {
        super::codegen::loops::emit_temp_root_pop_if(b, st, flag);
    }
    st.pending_diag = cat_diag;
    st.flush_pending_diag(b);
    let res = emit_call_ret(b, cc, jit_gen_concat as *const () as usize, &[st.ctx_ptr, lv, rv]);
    check_abort_status(b, st);
    Ok(res)
}
