//! Multi-table loop-invariant descriptor hoisting, speculative 4×-unrolled unboxed `f64`/`i64`
//! dense array loops, and stride-fill `while` loop specialization for Tier-B Cranelift codegen.

mod unroll;

use std::collections::HashMap;

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    types, Block as ClifBlock, BlockArg, InstBuilder, MemFlagsData, Value,
};
use cranelift_frontend::{FunctionBuilder, Variable};

use super::super::dense_table_analysis::{
    analyze_dense_table_loop, collect_stride_fill_tables, match_stride_fill_while,
    DenseTableLoopPlan, ScalarKind,
};
use super::super::fast_types::{
    encode_f64, JitTableFast, TABLE_TAG_HI_S, TBL_FAST_WRITE_BLOCK_MASK, TBL_FLAG_DENSE_BORDER,
    TBL_FLAG_HAS_METATABLE, TBL_FLAG_HAS_SPARSE_TAIL,
};
use super::super::metatables::jit_gen_table_reserve_nil_array;
use super::super::{GeneralExpr, GeneralStmt, INT48_PREFIX_VAL, NAN_TAG_START};
use super::float_ssa::emit_box_f64;
use super::int_ssa::{emit_lua_pos_const_divmod, emit_lua_shift};
use super::loops::{emit_box_int_fast, emit_is_int48, emit_unbox_int48};
use super::{emit_call_void, GenClifState};
use crate::jit::mutator_jit::lua_parser::LuaTok;
use crate::jit::mutator_jit::{JitMutatorContext, JitMutatorError};

const MAX_FAST_TABLE_PREALLOC: i64 = 65_536;

fn write_scalar_var(
    b: &mut FunctionBuilder<'_>,
    st: &GenClifState<'_>,
    var_id: u32,
    kind: ScalarKind,
    raw: Value,
) {
    let idx = var_id as usize;
    match kind {
        ScalarKind::Float => {
            if let Some(fv) = st.f64_vars.get(idx).copied().flatten() {
                b.def_var(fv, raw);
                return;
            }
            let boxed = emit_box_f64(b, raw);
            st.write_var_boxed(b, var_id, boxed);
        }
        ScalarKind::Int => {
            if let Some(iv) = st.i64_vars.get(idx).copied().flatten() {
                b.def_var(iv, raw);
                return;
            }
            let boxed = emit_box_int_fast(b, st, raw);
            st.write_var_boxed(b, var_id, boxed);
        }
    }
}

fn emit_fuel_guard_or_fallback(
    b: &mut FunctionBuilder<'_>,
    st: &GenClifState<'_>,
    rem: Value,
    fallback_b: ClifBlock,
    fallback_args: &[BlockArg],
) -> Value {
    let cur_fuel = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::FUEL_OFFSET,
    );
    let fuel_pos = b.ins().icmp_imm_s(IntCC::SignedGreaterThan, cur_fuel, 0);
    let rem_lt_fuel = b.ins().icmp(IntCC::UnsignedLessThan, rem, cur_fuel);
    let fuel_ok = b.ins().band(fuel_pos, rem_lt_fuel);
    let ok_b = b.create_block();
    b.ins().brif(fuel_ok, ok_b, &[], fallback_b, fallback_args);
    b.switch_to_block(ok_b);
    cur_fuel
}

fn emit_deduct_precharged_fuel(
    b: &mut FunctionBuilder<'_>,
    st: &GenClifState<'_>,
    cur_fuel: Value,
    rem: Value,
) {
    let after_rem = b.ins().isub(cur_fuel, rem);
    let new_fuel = b.ins().iadd_imm_s(after_rem, -1);
    b.ins().store(MemFlagsData::trusted(), new_fuel, st.ctx_ptr, JitMutatorContext::FUEL_OFFSET);
}

/// Pre-reserves `DYN_NIL` slots with `has_sparse_tail = true` for tables filled by an inner
/// stride-fill `while` loop (e.g. sieve marking) before entering a `for` loop with `end_raw`.
pub(super) fn maybe_prealloc_for_range_stride_tables(
    b: &mut FunctionBuilder<'_>,
    st: &GenClifState<'_>,
    s_c: i64,
    end_raw: Value,
    body: &[GeneralStmt],
) {
    if s_c < 1 {
        return;
    }
    let mut tvars = Vec::new();
    collect_stride_fill_tables(body, &mut tvars);
    if tvars.is_empty() {
        return;
    }
    let in_cap =
        b.ins().icmp_imm_s(IntCC::UnsignedLessThanOrEqual, end_raw, MAX_FAST_TABLE_PREALLOC);
    let (pre_b, cont_b) = (b.create_block(), b.create_block());
    b.ins().brif(in_cap, pre_b, &[], cont_b, &[]);
    b.switch_to_block(pre_b);
    let mark_sparse = b.ins().iconst(types::I64, 1);
    for tv in tvars {
        let tval = st.read_var_boxed(b, tv);
        emit_call_void(
            b,
            st.call_conv,
            jit_gen_table_reserve_nil_array as *const () as usize,
            &[st.ctx_ptr, tval, end_raw, mark_sparse],
        );
    }
    b.ins().jump(cont_b, &[]);
    b.switch_to_block(cont_b);
}

/// Emits a guarded fast path before `hdr_b` for `while m <= limit do t[m] = const; m = m + step end`.
pub(super) fn try_emit_fast_stride_fill_while(
    b: &mut FunctionBuilder<'_>,
    st: &GenClifState<'_>,
    cond: &GeneralExpr,
    body: &[GeneralStmt],
    (hdr_b, exit_b): (ClifBlock, ClifBlock),
) -> bool {
    let Some(plan) = match_stride_fill_while(cond, body) else {
        return false;
    };
    let hm = b.ins().uload8(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::HOOK_MASK_OFFSET,
    );
    let m_dyn = st.read_var_boxed(b, plan.idx_var);
    let lim_dyn = st.read_var_boxed(b, plan.limit_var);
    let step_dyn = st.read_var_boxed(b, plan.step_var);
    let t_dyn = st.read_var_boxed(b, plan.table_var);

    let no_hk = b.ins().icmp_imm_s(IntCC::Equal, hm, 0);
    let m_is_i = emit_is_int48(b, m_dyn);
    let lim_is_i = emit_is_int48(b, lim_dyn);
    let step_is_i = emit_is_int48(b, step_dyn);
    let ls_i = b.ins().band(lim_is_i, step_is_i);
    let all_i = b.ins().band(m_is_i, ls_i);
    let ok_tags = b.ins().band(no_hk, all_i);
    let tag_hi = b.ins().sshr_imm_u(t_dyn, 32);
    let is_tbl = b.ins().icmp_imm_s(IntCC::Equal, tag_hi, TABLE_TAG_HI_S);
    let m_raw = emit_unbox_int48(b, m_dyn);
    let lim_raw = emit_unbox_int48(b, lim_dyn);
    let step_raw = emit_unbox_int48(b, step_dyn);
    let step_pos = b.ins().icmp_imm_s(IntCC::SignedGreaterThan, step_raw, 0);
    let m_pos = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, m_raw, 1);
    let has_trip = b.ins().icmp(IntCC::SignedLessThanOrEqual, m_raw, lim_raw);
    let tags_tbl = b.ins().band(ok_tags, is_tbl);
    let m_range = b.ins().band(m_pos, has_trip);
    let bounds_ok = b.ins().band(step_pos, m_range);
    let pre_ok = b.ins().band(tags_tbl, bounds_ok);
    let tbl_chk_b = b.create_block();
    b.ins().brif(pre_ok, tbl_chk_b, &[], hdr_b, &[]);

    b.switch_to_block(tbl_chk_b);
    let tid = b.ins().band_imm_u(t_dyn, 0xFFFF_FFFF);
    let tlen = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::TABLES_LEN_OFFSET,
    );
    let tptr = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::TABLES_PTR_OFFSET,
    );
    let tid_ok = b.ins().icmp(IntCC::UnsignedLessThan, tid, tlen);
    let hdr_chk_b = b.create_block();
    b.ins().brif(tid_ok, hdr_chk_b, &[], hdr_b, &[]);

    b.switch_to_block(hdr_chk_b);
    let hdr_off = b.ins().imul_imm_s(tid, core::mem::size_of::<JitTableFast>() as i64);
    let hdr = b.ins().iadd(tptr, hdr_off);
    let flags = b.ins().uload32(MemFlagsData::trusted(), hdr, JitTableFast::FLAGS_OFFSET);
    let alen = b.ins().uload32(MemFlagsData::trusted(), hdr, JitTableFast::ARRAY_LEN_OFFSET);
    let dlen = b.ins().uload32(MemFlagsData::trusted(), hdr, JitTableFast::ARRAY_DENSE_LEN_OFFSET);
    let blocked_bits = b.ins().band_imm_u(flags, TBL_FAST_WRITE_BLOCK_MASK);
    let unblocked = b.ins().icmp_imm_s(IntCC::Equal, blocked_bits, 0);
    let in_arr = b.ins().icmp(IntCC::UnsignedLessThanOrEqual, lim_raw, alen);
    let is_overwrite = b.ins().icmp(IntCC::UnsignedLessThanOrEqual, lim_raw, dlen);
    let sparse_bit = b.ins().band_imm_u(flags, i64::from(TBL_FLAG_HAS_SPARSE_TAIL));
    let has_sparse = b.ins().icmp_imm_s(IntCC::NotEqual, sparse_bit, 0);
    let dlen_p1 = b.ins().iadd_imm_s(dlen, 1);
    let strictly_beyond = b.ins().icmp(IntCC::SignedGreaterThan, m_raw, dlen_p1);
    let sparse_ok = b.ins().band(has_sparse, strictly_beyond);
    let border_safe = b.ins().bor(is_overwrite, sparse_ok);
    let ua_ok = b.ins().band(unblocked, in_arr);
    let can_run = b.ins().band(ua_ok, border_safe);
    let (pre_b, loop_b, done_b) = (b.create_block(), b.create_block(), b.create_block());
    b.ins().brif(can_run, pre_b, &[], hdr_b, &[]);

    b.switch_to_block(pre_b);
    let diff = b.ins().isub(lim_raw, m_raw);
    let rem = b.ins().udiv(diff, step_raw);
    let cur_fuel = emit_fuel_guard_or_fallback(b, st, rem, hdr_b, &[]);
    emit_deduct_precharged_fuel(b, st, cur_fuel, rem);
    let arr_ptr =
        b.ins().load(types::I64, MemFlagsData::trusted(), hdr, JitTableFast::ARRAY_PTR_OFFSET);
    let cval = b.ins().iconst(types::I64, plan.const_bits as i64);
    let start_idx0 = b.ins().iadd_imm_s(m_raw, -1);
    b.append_block_param(loop_b, types::I64);
    b.ins().jump(loop_b, &[BlockArg::Value(start_idx0)]);

    b.switch_to_block(loop_b);
    let cur0 = b.block_params(loop_b)[0];
    let byte_off = b.ins().ishl_imm_u(cur0, 3);
    let slot_addr = b.ins().iadd(arr_ptr, byte_off);
    b.ins().store(MemFlagsData::trusted(), cval, slot_addr, 0);
    let next0 = b.ins().iadd(cur0, step_raw);
    let more = b.ins().icmp(IntCC::SignedLessThan, next0, lim_raw);
    b.ins().brif(more, loop_b, &[BlockArg::Value(next0)], done_b, &[]);

    b.switch_to_block(done_b);
    let final_m = b.ins().iadd_imm_s(next0, 1);
    if let Some(tv) = plan.next_temp_var {
        write_scalar_var(b, st, tv, ScalarKind::Int, final_m);
    }
    write_scalar_var(b, st, plan.idx_var, ScalarKind::Int, final_m);
    b.ins().jump(exit_b, &[]);
    true
}
/// Attempts to emit a specialized multi-table dense loop for `for i = 1, end_raw do ... end`.
pub(super) fn try_emit_fast_param_table_loop(
    b: &mut FunctionBuilder<'_>,
    st: &GenClifState<'_>,
    loop_var: u32,
    (s_c, s_raw, end_raw, rem, st_c): (i64, Value, Value, Value, i64),
    body: &[GeneralStmt],
    (slow_body_b, exit_b): (ClifBlock, ClifBlock),
) -> Result<bool, JitMutatorError> {
    if s_c != 1 || st_c != 1 {
        return Ok(false);
    }
    let Some(plan) = analyze_dense_table_loop(&st.is_f64_var, &st.is_i64_var, loop_var, body)
    else {
        return Ok(false);
    };
    let slow_args = [BlockArg::Value(s_raw), BlockArg::Value(rem)];
    let hm = b.ins().uload8(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::HOOK_MASK_OFFSET,
    );
    let mut ok = b.ins().icmp_imm_s(IntCC::Equal, hm, 0);
    let mut scalar_vars: HashMap<u32, (Variable, ScalarKind)> = HashMap::new();
    let zero_i = b.ins().iconst(types::I64, 0);
    let zero_f = b.ins().f64const(0.0);
    let nan_start = b.ins().iconst(types::I64, NAN_TAG_START as i64);
    for &(v, k) in &plan.live_in_vars {
        let dyn_v = st.read_var_boxed(b, v);
        let cv = b.declare_var(match k {
            ScalarKind::Int => types::I64,
            ScalarKind::Float => types::F64,
        });
        match k {
            ScalarKind::Int => {
                let is_i = emit_is_int48(b, dyn_v);
                let raw = emit_unbox_int48(b, dyn_v);
                ok = b.ins().band(ok, is_i);
                for &(_, acc_v, modulus) in &plan.bounded_mods {
                    if acc_v == v {
                        let in_mod = b.ins().icmp_imm_s(IntCC::UnsignedLessThan, raw, modulus);
                        ok = b.ins().band(ok, in_mod);
                    }
                }
                b.def_var(cv, raw);
            }
            ScalarKind::Float => {
                let is_f = b.ins().icmp(IntCC::UnsignedLessThan, dyn_v, nan_start);
                ok = b.ins().band(ok, is_f);
                let fv = b.ins().bitcast(types::F64, MemFlagsData::new(), dyn_v);
                b.def_var(cv, fv);
            }
        }
        scalar_vars.insert(v, (cv, k));
    }
    for &(v, k) in &plan.assigned_vars {
        scalar_vars.entry(v).or_insert_with(|| {
            let cv = b.declare_var(match k {
                ScalarKind::Int => types::I64,
                ScalarKind::Float => types::F64,
            });
            b.def_var(cv, if k == ScalarKind::Int { zero_i } else { zero_f });
            (cv, k)
        });
    }

    let fuel_chk_b = b.create_block();
    b.ins().brif(ok, fuel_chk_b, &[], slow_body_b, &slow_args);
    b.switch_to_block(fuel_chk_b);
    let cur_fuel = emit_fuel_guard_or_fallback(b, st, rem, slow_body_b, &slow_args);

    let Some(hoisted) = emit_table_entry_guards(b, st, &plan, end_raw, slow_body_b, &slow_args)
    else {
        return Ok(false);
    };
    emit_deduct_precharged_fuel(b, st, cur_fuel, rem);
    emit_dense_loop_blocks(
        b,
        st,
        &plan,
        (loop_var, s_raw, end_raw, rem),
        body,
        (&scalar_vars, &hoisted),
        (slow_body_b, exit_b),
    )?;
    Ok(true)
}

struct HoistedTableRegs {
    var: u32,
    arr_ptr: Value,
    hdr: Value,
    old_dlen: Value,
    written: bool,
}

fn maybe_grow_written_tables(
    b: &mut FunctionBuilder<'_>,
    st: &GenClifState<'_>,
    written_hdrs: &[(u32, Value)],
    end_raw: Value,
) {
    if written_hdrs.is_empty() {
        return;
    }
    let in_cap =
        b.ins().icmp_imm_s(IntCC::UnsignedLessThanOrEqual, end_raw, MAX_FAST_TABLE_PREALLOC);
    let mut needs_grow = b.ins().iconst(types::I8, 0);
    for &(_, hdr) in written_hdrs {
        let flags = b.ins().uload32(MemFlagsData::trusted(), hdr, JitTableFast::FLAGS_OFFSET);
        let alen = b.ins().uload32(MemFlagsData::trusted(), hdr, JitTableFast::ARRAY_LEN_OFFSET);
        let blk_bits = b.ins().band_imm_u(flags, TBL_FAST_WRITE_BLOCK_MASK);
        let unblocked = b.ins().icmp_imm_s(IntCC::Equal, blk_bits, 0);
        let dense_bit = b.ins().band_imm_u(flags, i64::from(TBL_FLAG_DENSE_BORDER));
        let dense = b.ins().icmp_imm_s(IntCC::NotEqual, dense_bit, 0);
        let short = b.ins().icmp(IntCC::UnsignedLessThan, alen, end_raw);
        let ud = b.ins().band(unblocked, dense);
        let want = b.ins().band(ud, short);
        needs_grow = b.ins().bor(needs_grow, want);
    }
    let do_grow = b.ins().band(in_cap, needs_grow);
    let (grow_b, after_b) = (b.create_block(), b.create_block());
    b.set_cold_block(grow_b);
    b.ins().brif(do_grow, grow_b, &[], after_b, &[]);
    b.switch_to_block(grow_b);
    let no_sparse = b.ins().iconst(types::I64, 0);
    for &(var, _) in written_hdrs {
        let tv = st.read_var_boxed(b, var);
        emit_call_void(
            b,
            st.call_conv,
            jit_gen_table_reserve_nil_array as *const () as usize,
            &[st.ctx_ptr, tv, end_raw, no_sparse],
        );
    }
    b.ins().jump(after_b, &[]);
    b.switch_to_block(after_b);
}

fn emit_table_entry_guards(
    b: &mut FunctionBuilder<'_>,
    st: &GenClifState<'_>,
    plan: &DenseTableLoopPlan,
    end_raw: Value,
    slow_body_b: ClifBlock,
    slow_args: &[BlockArg; 2],
) -> Option<Vec<HoistedTableRegs>> {
    let tlen = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::TABLES_LEN_OFFSET,
    );
    let tptr = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::TABLES_PTR_OFFSET,
    );
    let mut tids = Vec::with_capacity(plan.tables.len());
    let mut tags_ok = b.ins().iconst(types::I8, 1);
    for ti in &plan.tables {
        let tv = st.read_var_boxed(b, ti.var);
        let tag_hi = b.ins().sshr_imm_u(tv, 32);
        let is_tbl = b.ins().icmp_imm_s(IntCC::Equal, tag_hi, TABLE_TAG_HI_S);
        let tid = b.ins().band_imm_u(tv, 0xFFFF_FFFF);
        let in_tlen = b.ins().icmp(IntCC::UnsignedLessThan, tid, tlen);
        let ti_ok = b.ins().band(is_tbl, in_tlen);
        tags_ok = b.ins().band(tags_ok, ti_ok);
        tids.push((ti, tid));
    }
    let read_chk_b = b.create_block();
    b.ins().brif(tags_ok, read_chk_b, &[], slow_body_b, slow_args);
    b.switch_to_block(read_chk_b);

    let mut reads_ok = b.ins().iconst(types::I8, 1);
    let mut hdrs = Vec::with_capacity(tids.len());
    let mut written_hdrs = Vec::new();
    for (ti, tid) in tids {
        let off = b.ins().imul_imm_s(tid, core::mem::size_of::<JitTableFast>() as i64);
        let hdr = b.ins().iadd(tptr, off);
        if ti.written {
            written_hdrs.push((ti.var, hdr));
        } else {
            let flags = b.ins().uload32(MemFlagsData::trusted(), hdr, JitTableFast::FLAGS_OFFSET);
            let alen =
                b.ins().uload32(MemFlagsData::trusted(), hdr, JitTableFast::ARRAY_LEN_OFFSET);
            let len_ok = b.ins().icmp(IntCC::UnsignedLessThanOrEqual, end_raw, alen);
            let mt_bit = b.ins().band_imm_u(flags, i64::from(TBL_FLAG_HAS_METATABLE));
            let no_mt = b.ins().icmp_imm_s(IntCC::Equal, mt_bit, 0);
            let lf_ok = b.ins().band(len_ok, no_mt);
            reads_ok = b.ins().band(reads_ok, lf_ok);
        }
        hdrs.push((ti, hdr));
    }
    let write_chk_b = b.create_block();
    b.ins().brif(reads_ok, write_chk_b, &[], slow_body_b, slow_args);
    b.switch_to_block(write_chk_b);
    maybe_grow_written_tables(b, st, &written_hdrs, end_raw);

    let mut writes_ok = b.ins().iconst(types::I8, 1);
    let mut hoisted = Vec::with_capacity(hdrs.len());
    for (ti, hdr) in hdrs {
        let old_dlen =
            b.ins().uload32(MemFlagsData::trusted(), hdr, JitTableFast::ARRAY_DENSE_LEN_OFFSET);
        let arr_ptr =
            b.ins().load(types::I64, MemFlagsData::trusted(), hdr, JitTableFast::ARRAY_PTR_OFFSET);
        if ti.written {
            let flags = b.ins().uload32(MemFlagsData::trusted(), hdr, JitTableFast::FLAGS_OFFSET);
            let alen =
                b.ins().uload32(MemFlagsData::trusted(), hdr, JitTableFast::ARRAY_LEN_OFFSET);
            let len_ok = b.ins().icmp(IntCC::UnsignedLessThanOrEqual, end_raw, alen);
            let blk_bits = b.ins().band_imm_u(flags, TBL_FAST_WRITE_BLOCK_MASK);
            let unblocked = b.ins().icmp_imm_s(IntCC::Equal, blk_bits, 0);
            let dense_bit = b.ins().band_imm_u(flags, i64::from(TBL_FLAG_DENSE_BORDER));
            let dense = b.ins().icmp_imm_s(IntCC::NotEqual, dense_bit, 0);
            let ud = b.ins().band(unblocked, dense);
            let wf_ok = b.ins().band(len_ok, ud);
            writes_ok = b.ins().band(writes_ok, wf_ok);
        }
        hoisted.push(HoistedTableRegs { var: ti.var, arr_ptr, hdr, old_dlen, written: ti.written });
    }
    let go_b = b.create_block();
    b.ins().brif(writes_ok, go_b, &[], slow_body_b, slow_args);
    b.switch_to_block(go_b);
    Some(hoisted)
}

struct DenseExprCtx<'a> {
    loop_var: u32,
    cur_i: Value,
    byte_off: Value,
    plan: &'a DenseTableLoopPlan,
    scalar_vars: &'a HashMap<u32, (Variable, ScalarKind)>,
    hoisted: &'a [HoistedTableRegs],
    mid_bail_b: ClifBlock,
    bail_args: &'a [BlockArg],
    used_mid_bail: bool,
}

fn emit_dense_loop_body(
    b: &mut FunctionBuilder<'_>,
    body: &[GeneralStmt],
    ectx: &mut DenseExprCtx<'_>,
) -> Result<(), JitMutatorError> {
    let pref_v = b.ins().iconst(types::I64, INT48_PREFIX_VAL as i64);
    for (idx, s) in body.iter().enumerate() {
        if s.is_meta() {
            continue;
        }
        match s {
            GeneralStmt::AssignVar { var, expr } => {
                let (cv, kind) = ectx.scalar_vars[var];
                if let Some(&(_, _, d)) =
                    ectx.plan.bounded_mods.iter().find(|&&(mi, _, _)| mi == idx)
                {
                    if let GeneralExpr::Binary { op: LuaTok::Percent, lhs, .. } = expr {
                        let (sum_v, _) = emit_dense_expr(b, lhs, ectx)?;
                        let sub = b.ins().iadd_imm_s(sum_v, -d);
                        let ge = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, sum_v, d);
                        let reduced = b.ins().select(ge, sub, sum_v);
                        b.def_var(cv, reduced);
                        continue;
                    }
                }
                let (ev, ek) = emit_dense_expr(b, expr, ectx)?;
                let coerced = if kind == ScalarKind::Float && ek == ScalarKind::Int {
                    b.ins().fcvt_from_sint(types::F64, ev)
                } else {
                    ev
                };
                b.def_var(cv, coerced);
            }
            GeneralStmt::TableSet { table: GeneralExpr::Var(tv), val, .. } => {
                let (ev, ek) = emit_dense_expr(b, val, ectx)?;
                let bits = match ek {
                    ScalarKind::Float => emit_box_f64(b, ev),
                    ScalarKind::Int => b.ins().bor(ev, pref_v),
                };
                if let Some(h) = ectx.hoisted.iter().find(|h| h.var == *tv) {
                    let addr = b.ins().iadd(h.arr_ptr, ectx.byte_off);
                    b.ins().store(MemFlagsData::trusted(), bits, addr, 0);
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn emit_dense_loop_blocks(
    b: &mut FunctionBuilder<'_>,
    st: &GenClifState<'_>,
    plan: &DenseTableLoopPlan,
    (loop_var, s_raw, end_raw, rem): (u32, Value, Value, Value),
    body: &[GeneralStmt],
    (scalar_vars, hoisted): (&HashMap<u32, (Variable, ScalarKind)>, &[HoistedTableRegs]),
    (slow_body_b, exit_b): (ClifBlock, ClifBlock),
) -> Result<(), JitMutatorError> {
    let (loop_b, fexit_b, mid_bail_b) = (b.create_block(), b.create_block(), b.create_block());
    b.set_cold_block(mid_bail_b);
    b.append_block_param(loop_b, types::I64);
    b.append_block_param(loop_b, types::I64);
    b.append_block_param(mid_bail_b, types::I64);
    b.append_block_param(mid_bail_b, types::I64);
    let carried: Vec<(u32, Variable, ScalarKind)> =
        plan.assigned_vars.iter().map(|&(v, k)| (v, scalar_vars[&v].0, k)).collect();
    for &(_, _, k) in &carried {
        b.append_block_param(
            mid_bail_b,
            if k == ScalarKind::Int { types::I64 } else { types::F64 },
        );
    }
    unroll::emit_unrolled4_prefix(
        b,
        plan,
        (loop_var, s_raw, rem),
        body,
        (scalar_vars, hoisted),
        (loop_b, fexit_b),
    )?;

    b.switch_to_block(loop_b);
    let lbp = b.block_params(loop_b).to_vec();
    let (cur_i, cur_rem) = (lbp[0], lbp[1]);
    let idx0 = b.ins().iadd_imm_s(cur_i, -1);
    let byte_off = b.ins().ishl_imm_u(idx0, 3);
    let mut bail_args = Vec::with_capacity(2 + carried.len());
    bail_args.push(BlockArg::Value(cur_i));
    bail_args.push(BlockArg::Value(cur_rem));
    for &(_, cv, _) in &carried {
        bail_args.push(BlockArg::Value(b.use_var(cv)));
    }
    let mut ectx = DenseExprCtx {
        loop_var,
        cur_i,
        byte_off,
        plan,
        scalar_vars,
        hoisted,
        mid_bail_b,
        bail_args: &bail_args,
        used_mid_bail: false,
    };
    emit_dense_loop_body(b, body, &mut ectx)?;
    let used_mid_bail = ectx.used_mid_bail;
    let more = b.ins().icmp_imm_s(IntCC::NotEqual, cur_rem, 0);
    let next_i = b.ins().iadd_imm_s(cur_i, 1);
    let next_rem = b.ins().iadd_imm_s(cur_rem, -1);
    b.ins().brif(more, loop_b, &[BlockArg::Value(next_i), BlockArg::Value(next_rem)], fexit_b, &[]);

    emit_dense_mid_bail_and_exit(
        b,
        st,
        plan,
        end_raw,
        (scalar_vars, hoisted, &carried),
        (mid_bail_b, fexit_b, slow_body_b, exit_b),
        used_mid_bail,
    );
    Ok(())
}

type ScalarVarMap = HashMap<u32, (Variable, ScalarKind)>;
type CarriedScalar = (u32, Variable, ScalarKind);

fn emit_dense_mid_bail_and_exit(
    b: &mut FunctionBuilder<'_>,
    st: &GenClifState<'_>,
    plan: &DenseTableLoopPlan,
    end_raw: Value,
    (scalar_vars, hoisted, carried): (&ScalarVarMap, &[HoistedTableRegs], &[CarriedScalar]),
    (mid_bail_b, fexit_b, slow_body_b, exit_b): (ClifBlock, ClifBlock, ClifBlock, ClifBlock),
    used_mid_bail: bool,
) {
    b.switch_to_block(mid_bail_b);
    if used_mid_bail {
        let mbp = b.block_params(mid_bail_b).to_vec();
        let (b_cur, b_rem) = (mbp[0], mbp[1]);
        let cur_fuel = b.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            st.ctx_ptr,
            JitMutatorContext::FUEL_OFFSET,
        );
        let refund = b.ins().iadd_imm_s(b_rem, 1);
        let restored = b.ins().iadd(cur_fuel, refund);
        b.ins().store(
            MemFlagsData::trusted(),
            restored,
            st.ctx_ptr,
            JitMutatorContext::FUEL_OFFSET,
        );
        let done_count = b.ins().iadd_imm_s(b_cur, -1);
        let had_completed = b.ins().icmp_imm_s(IntCC::NotEqual, done_count, 0);
        let spill_b = b.create_block();
        b.set_cold_block(spill_b);
        let slow_args = [BlockArg::Value(b_cur), BlockArg::Value(b_rem)];
        b.ins().brif(had_completed, spill_b, &[], slow_body_b, &slow_args);
        b.switch_to_block(spill_b);
        update_hoisted_dense_lens(b, hoisted, done_count);
        for (i, &(v, _, k)) in carried.iter().enumerate() {
            write_scalar_var(b, st, v, k, mbp[2 + i]);
        }
        b.ins().jump(slow_body_b, &slow_args);
    } else {
        b.ins().jump(exit_b, &[]);
    }

    b.switch_to_block(fexit_b);
    update_hoisted_dense_lens(b, hoisted, end_raw);
    for &(v, k) in &plan.assigned_vars {
        let raw = b.use_var(scalar_vars[&v].0);
        write_scalar_var(b, st, v, k, raw);
    }
    b.ins().jump(exit_b, &[]);
}

fn update_hoisted_dense_lens(
    b: &mut FunctionBuilder<'_>,
    hoisted: &[HoistedTableRegs],
    written_end: Value,
) {
    for h in hoisted {
        if h.written {
            let gt = b.ins().icmp(IntCC::UnsignedGreaterThan, written_end, h.old_dlen);
            let nd = b.ins().select(gt, written_end, h.old_dlen);
            b.ins().istore32(
                MemFlagsData::trusted(),
                nd,
                h.hdr,
                JitTableFast::ARRAY_DENSE_LEN_OFFSET,
            );
        }
    }
}

fn emit_dense_expr(
    b: &mut FunctionBuilder<'_>,
    expr: &GeneralExpr,
    ectx: &mut DenseExprCtx<'_>,
) -> Result<(Value, ScalarKind), JitMutatorError> {
    match expr {
        GeneralExpr::Int(i) => Ok((b.ins().iconst(types::I64, *i), ScalarKind::Int)),
        GeneralExpr::FloatBits(bits) => {
            let canon = encode_f64(f64::from_bits(*bits));
            let v = b.ins().iconst(types::I64, canon as i64);
            Ok((b.ins().bitcast(types::F64, MemFlagsData::new(), v), ScalarKind::Float))
        }
        GeneralExpr::SingleVal(inner) => emit_dense_expr(b, inner, ectx),
        GeneralExpr::Var(v) if *v == ectx.loop_var => Ok((ectx.cur_i, ScalarKind::Int)),
        GeneralExpr::Var(v) => {
            let (cv, k) = ectx.scalar_vars[v];
            Ok((b.use_var(cv), k))
        }
        GeneralExpr::TableGet { table, .. } => {
            let GeneralExpr::Var(tv) = &**table else {
                return Err(JitMutatorError::CodegenError(String::from("non-var hoisted table")));
            };
            let info = ectx.plan.tables.iter().find(|t| t.var == *tv).ok_or_else(|| {
                JitMutatorError::CodegenError(String::from("missing hoisted table info"))
            })?;
            let h = ectx.hoisted.iter().find(|h| h.var == *tv).ok_or_else(|| {
                JitMutatorError::CodegenError(String::from("missing hoisted table reg"))
            })?;
            let rk = info.read_kind.unwrap_or(ScalarKind::Int);
            let addr = b.ins().iadd(h.arr_ptr, ectx.byte_off);
            let raw = b.ins().load(types::I64, MemFlagsData::trusted(), addr, 0);
            ectx.used_mid_bail = true;
            let ok_b = b.create_block();
            match rk {
                ScalarKind::Float => {
                    let nan_s = b.ins().iconst(types::I64, NAN_TAG_START as i64);
                    let is_f = b.ins().icmp(IntCC::UnsignedLessThan, raw, nan_s);
                    b.ins().brif(is_f, ok_b, &[], ectx.mid_bail_b, ectx.bail_args);
                    b.switch_to_block(ok_b);
                    Ok((b.ins().bitcast(types::F64, MemFlagsData::new(), raw), ScalarKind::Float))
                }
                ScalarKind::Int => {
                    let is_i = emit_is_int48(b, raw);
                    b.ins().brif(is_i, ok_b, &[], ectx.mid_bail_b, ectx.bail_args);
                    b.switch_to_block(ok_b);
                    Ok((emit_unbox_int48(b, raw), ScalarKind::Int))
                }
            }
        }
        GeneralExpr::Unary { op: LuaTok::Minus, expr: inner } => {
            let (v, k) = emit_dense_expr(b, inner, ectx)?;
            Ok(match k {
                ScalarKind::Float => (b.ins().fneg(v), ScalarKind::Float),
                ScalarKind::Int => (b.ins().ineg(v), ScalarKind::Int),
            })
        }
        GeneralExpr::Unary { op: LuaTok::Tilde, expr: inner } => {
            let (v, _) = emit_dense_expr(b, inner, ectx)?;
            Ok((b.ins().bnot(v), ScalarKind::Int))
        }
        GeneralExpr::Binary { op, lhs, rhs } => emit_dense_binary(b, op, lhs, rhs, ectx),
        _ => {
            Err(JitMutatorError::CodegenError(String::from("unexpected expr in dense table loop")))
        }
    }
}

fn emit_dense_binary(
    b: &mut FunctionBuilder<'_>,
    op: &LuaTok,
    lhs: &GeneralExpr,
    rhs: &GeneralExpr,
    ectx: &mut DenseExprCtx<'_>,
) -> Result<(Value, ScalarKind), JitMutatorError> {
    let (lv, lk) = emit_dense_expr(b, lhs, ectx)?;
    if matches!(op, LuaTok::FloorDiv | LuaTok::Percent) {
        let GeneralExpr::Int(d) = *rhs else {
            return Err(JitMutatorError::CodegenError(String::from("non-const divmod")));
        };
        return Ok((emit_lua_pos_const_divmod(b, lv, d, *op == LuaTok::Percent), ScalarKind::Int));
    }
    let (rv, rk) = emit_dense_expr(b, rhs, ectx)?;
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
