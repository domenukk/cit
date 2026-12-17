//! Inline Cranelift field ICs, multi-table array ICs, branchless `nil`/`bool` equality, and
//! zero-call `ConstStr` equality emitters for [`super`].

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{types, BlockArg, InstBuilder, MemFlagsData, Value};
use cranelift_frontend::FunctionBuilder;

use super::super::codegen::{
    check_abort_status, emit_call_ret, emit_call_void, lower_expr, GenClifState,
};
use super::super::fast_types::{
    JitMapEntry, JitStrDesc, JitTableFast, MAP_SLOT_HINTS_MASK, STR_TAG_HI_S, TABLE_TAG_HI_S,
    TBL_FAST_WRITE_BLOCK_MASK, TBL_FLAG_DENSE_BORDER, TBL_FLAG_HAS_METATABLE,
};
use super::super::runtime::{jit_gen_str_eq_const, jit_gen_table_get, jit_gen_table_set};
use super::super::table_index::{jit_gen_table_get_const_str, jit_gen_table_set_const_str};
use super::super::{
    encode_inline_int, make_tagged, GeneralExpr, DYN_FALSE, DYN_NIL, DYN_TRUE, KIND_STR,
};
use crate::jit::mutator_jit::{JitMutatorContext, JitMutatorError};

#[inline]
fn slot_hint_offset(sid: u32) -> i32 {
    JitMutatorContext::MAP_SLOT_HINTS_OFFSET + (((sid as usize) & MAP_SLOT_HINTS_MASK) * 4) as i32
}

/// Emit per-table slot-hinted inline field load for `tbl.field` (`ConstStr(sid)`).
///
/// Works across arbitrarily many record shapes, field counts, multi-table loops, and OOP tables
/// with `__index` metatables (present entries in `tbl.map` are strictly non-nil, so Lua 5.4
/// never invokes `__index` when `entry.key == make_tagged(KIND_STR, sid)`).
pub(in super::super) fn emit_inline_or_host_map_get_const_str(
    b: &mut FunctionBuilder<'_>,
    st: &GenClifState<'_>,
    tv: Value,
    sid: u32,
) -> Value {
    let tag_hi = b.ins().sshr_imm_u(tv, 32);
    let tid = b.ins().band_imm_u(tv, 0xFFFF_FFFF);
    let is_tbl = b.ins().icmp_imm_s(IntCC::Equal, tag_hi, TABLE_TAG_HI_S);
    let tcap = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::TABLES_LEN_OFFSET,
    );
    let tid_ok = b.ins().icmp(IntCC::UnsignedLessThan, tid, tcap);
    let ok_tbl = b.ins().band(is_tbl, tid_ok);
    let (hdr_b, probe_b, slow_b, merge_b) =
        (b.create_block(), b.create_block(), b.create_block(), b.create_block());
    b.append_block_param(merge_b, types::I64);
    b.ins().brif(ok_tbl, hdr_b, &[], slow_b, &[]);

    b.switch_to_block(hdr_b);
    let tbase = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::TABLES_PTR_OFFSET,
    );
    let tmp_1 = b.ins().ishl_imm_u(tid, JitTableFast::SIZE_SHIFT);
    let hdr = b.ins().iadd(tbase, tmp_1);
    let slot = b.ins().uload32(MemFlagsData::trusted(), st.ctx_ptr, slot_hint_offset(sid));
    let map_len = b.ins().uload32(MemFlagsData::trusted(), hdr, JitTableFast::MAP_LEN_OFFSET);
    let slot_ok = b.ins().icmp(IntCC::UnsignedLessThan, slot, map_len);
    b.ins().brif(slot_ok, probe_b, &[], slow_b, &[]);

    b.switch_to_block(probe_b);
    let map_ptr =
        b.ins().load(types::I64, MemFlagsData::trusted(), hdr, JitTableFast::MAP_PTR_OFFSET);
    let tmp_2 = b.ins().ishl_imm_u(slot, JitMapEntry::SIZE_SHIFT);
    let entry = b.ins().iadd(map_ptr, tmp_2);
    let ekey = b.ins().load(types::I64, MemFlagsData::trusted(), entry, JitMapEntry::KEY_OFFSET);
    let fval = b.ins().load(types::I64, MemFlagsData::trusted(), entry, JitMapEntry::VAL_OFFSET);
    let want = b.ins().iconst(types::I64, make_tagged(KIND_STR, sid) as i64);
    let key_hit = b.ins().icmp(IntCC::Equal, ekey, want);
    let nil_val = b.ins().iconst(types::I64, DYN_NIL as i64);
    let val_live = b.ins().icmp(IntCC::NotEqual, fval, nil_val);
    let hit = b.ins().band(key_hit, val_live);
    b.ins().brif(hit, merge_b, &[BlockArg::Value(fval)], slow_b, &[]);

    b.switch_to_block(slow_b);
    st.flush_pending_diag(b);
    let sid_v = b.ins().iconst(types::I64, i64::from(sid));
    let sval = emit_call_ret(
        b,
        st.call_conv,
        jit_gen_table_get_const_str as *const () as usize,
        &[st.ctx_ptr, tv, sid_v],
    );
    check_abort_status(b, st);
    b.ins().jump(merge_b, &[BlockArg::Value(sval)]);

    b.switch_to_block(merge_b);
    b.block_params(merge_b)[0]
}

/// Emit per-table slot-hinted inline field store for non-nil `tbl.field = vv` (`ConstStr(sid)`).
///
/// Guards against `TBL_FLAG_IS_METATABLE` (metatable cache invalidation) and
/// `TBL_FLAG_TRACK_DIRTY` (first write to a hydrated persistent table).
pub(in super::super) fn emit_inline_or_host_map_set_const_str(
    b: &mut FunctionBuilder<'_>,
    st: &GenClifState<'_>,
    tv: Value,
    sid: u32,
    vv: Value,
) {
    let tag_hi = b.ins().sshr_imm_u(tv, 32);
    let tid = b.ins().band_imm_u(tv, 0xFFFF_FFFF);
    let is_tbl = b.ins().icmp_imm_s(IntCC::Equal, tag_hi, TABLE_TAG_HI_S);
    let nil_val = b.ins().iconst(types::I64, DYN_NIL as i64);
    let non_nil = b.ins().icmp(IntCC::NotEqual, vv, nil_val);
    let tcap = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::TABLES_LEN_OFFSET,
    );
    let tid_ok = b.ins().icmp(IntCC::UnsignedLessThan, tid, tcap);
    let pre1 = b.ins().band(is_tbl, non_nil);
    let pre = b.ins().band(pre1, tid_ok);
    let (hdr_b, probe_b, hit_b, slow_b, merge_b) =
        (b.create_block(), b.create_block(), b.create_block(), b.create_block(), b.create_block());
    b.ins().brif(pre, hdr_b, &[], slow_b, &[]);

    b.switch_to_block(hdr_b);
    let tbase = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::TABLES_PTR_OFFSET,
    );
    let tmp_3 = b.ins().ishl_imm_u(tid, JitTableFast::SIZE_SHIFT);
    let hdr = b.ins().iadd(tbase, tmp_3);
    let flags = b.ins().uload32(MemFlagsData::trusted(), hdr, JitTableFast::FLAGS_OFFSET);
    let blocked = b.ins().band_imm_u(flags, TBL_FAST_WRITE_BLOCK_MASK);
    let flags_ok = b.ins().icmp_imm_s(IntCC::Equal, blocked, 0);
    let slot = b.ins().uload32(MemFlagsData::trusted(), st.ctx_ptr, slot_hint_offset(sid));
    let map_len = b.ins().uload32(MemFlagsData::trusted(), hdr, JitTableFast::MAP_LEN_OFFSET);
    let slot_ok = b.ins().icmp(IntCC::UnsignedLessThan, slot, map_len);
    let can_probe = b.ins().band(flags_ok, slot_ok);
    b.ins().brif(can_probe, probe_b, &[], slow_b, &[]);

    b.switch_to_block(probe_b);
    let map_ptr =
        b.ins().load(types::I64, MemFlagsData::trusted(), hdr, JitTableFast::MAP_PTR_OFFSET);
    let tmp_4 = b.ins().ishl_imm_u(slot, JitMapEntry::SIZE_SHIFT);
    let entry = b.ins().iadd(map_ptr, tmp_4);
    let ekey = b.ins().load(types::I64, MemFlagsData::trusted(), entry, JitMapEntry::KEY_OFFSET);
    let want = b.ins().iconst(types::I64, make_tagged(KIND_STR, sid) as i64);
    let hit = b.ins().icmp(IntCC::Equal, ekey, want);
    b.ins().brif(hit, hit_b, &[], slow_b, &[]);

    b.switch_to_block(hit_b);
    b.ins().store(MemFlagsData::trusted(), vv, entry, JitMapEntry::VAL_OFFSET);
    b.ins().jump(merge_b, &[]);

    b.switch_to_block(slow_b);
    st.flush_pending_diag(b);
    let sid_v = b.ins().iconst(types::I64, i64::from(sid));
    emit_call_void(
        b,
        st.call_conv,
        jit_gen_table_set_const_str as *const () as usize,
        &[st.ctx_ptr, tv, sid_v, vv],
    );
    check_abort_status(b, st);
    b.ins().jump(merge_b, &[]);

    b.switch_to_block(merge_b);
}

/// Multi-table inline array read for `tv[kv]` across `1..=array_len` (zero thrashing across
/// `a[i] + b[i]` and zero FFI calls on sparse `nil` holes when no metatable is attached).
pub(in super::super) fn emit_inline_or_host_table_get(
    b: &mut FunctionBuilder<'_>,
    st: &GenClifState<'_>,
    tv: Value,
    kv: Value,
) -> Value {
    let tag_hi = b.ins().sshr_imm_u(tv, 32);
    let tid = b.ins().band_imm_u(tv, 0xFFFF_FFFF);
    let one_dyn = b.ins().iconst(types::I64, encode_inline_int(1) as i64);
    let idx0 = b.ins().isub(kv, one_dyn);
    let is_tbl = b.ins().icmp_imm_s(IntCC::Equal, tag_hi, TABLE_TAG_HI_S);
    let tcap = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::TABLES_LEN_OFFSET,
    );
    let tid_ok = b.ins().icmp(IntCC::UnsignedLessThan, tid, tcap);
    let ok_tbl = b.ins().band(is_tbl, tid_ok);
    let (hdr_b, hit_b, slow_b, merge_b) =
        (b.create_block(), b.create_block(), b.create_block(), b.create_block());
    b.append_block_param(merge_b, types::I64);
    b.ins().brif(ok_tbl, hdr_b, &[], slow_b, &[]);

    b.switch_to_block(hdr_b);
    let tbase = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::TABLES_PTR_OFFSET,
    );
    let tmp_5 = b.ins().ishl_imm_u(tid, JitTableFast::SIZE_SHIFT);
    let hdr = b.ins().iadd(tbase, tmp_5);
    let alen = b.ins().uload32(MemFlagsData::trusted(), hdr, JitTableFast::ARRAY_LEN_OFFSET);
    let in_b = b.ins().icmp(IntCC::UnsignedLessThan, idx0, alen);
    b.ins().brif(in_b, hit_b, &[], slow_b, &[]);

    b.switch_to_block(hit_b);
    let arr_ptr =
        b.ins().load(types::I64, MemFlagsData::trusted(), hdr, JitTableFast::ARRAY_PTR_OFFSET);
    let tmp_6 = b.ins().ishl_imm_u(idx0, 3);
    let elem = b.ins().iadd(arr_ptr, tmp_6);
    let fval = b.ins().load(types::I64, MemFlagsData::trusted(), elem, 0);
    let nil_val = b.ins().iconst(types::I64, DYN_NIL as i64);
    let non_nil = b.ins().icmp(IntCC::NotEqual, fval, nil_val);
    let flags = b.ins().uload32(MemFlagsData::trusted(), hdr, JitTableFast::FLAGS_OFFSET);
    let has_mt = b.ins().band_imm_u(flags, i64::from(TBL_FLAG_HAS_METATABLE));
    let no_mt = b.ins().icmp_imm_s(IntCC::Equal, has_mt, 0);
    let direct_ok = b.ins().bor(non_nil, no_mt);
    b.ins().brif(direct_ok, merge_b, &[BlockArg::Value(fval)], slow_b, &[]);

    b.switch_to_block(slow_b);
    st.flush_pending_diag(b);
    let sval = emit_call_ret(
        b,
        st.call_conv,
        jit_gen_table_get as *const () as usize,
        &[st.ctx_ptr, tv, kv],
    );
    check_abort_status(b, st);
    b.ins().jump(merge_b, &[BlockArg::Value(sval)]);

    b.switch_to_block(merge_b);
    b.block_params(merge_b)[0]
}

/// Multi-table inline array write for non-nil `tv[kv] = vv` across three zero-FFI cases within
/// `1..=array_len`: dense overwrite (`idx0 < dlen`), sequential dense append (`idx0 == dlen` with
/// `TBL_FLAG_DENSE_BORDER`), and sparse hole write (`idx0 > dlen` with neither metatable nor
/// `TBL_FLAG_DENSE_BORDER`).
pub(in super::super) fn emit_inline_or_host_table_set(
    b: &mut FunctionBuilder<'_>,
    st: &GenClifState<'_>,
    tv: Value,
    kv: Value,
    vv: Value,
) {
    let tag_hi = b.ins().sshr_imm_u(tv, 32);
    let tid = b.ins().band_imm_u(tv, 0xFFFF_FFFF);
    let one_dyn = b.ins().iconst(types::I64, encode_inline_int(1) as i64);
    let idx0 = b.ins().isub(kv, one_dyn);
    let is_tbl = b.ins().icmp_imm_s(IntCC::Equal, tag_hi, TABLE_TAG_HI_S);
    let nil_val = b.ins().iconst(types::I64, DYN_NIL as i64);
    let non_nil = b.ins().icmp(IntCC::NotEqual, vv, nil_val);
    let tcap = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::TABLES_LEN_OFFSET,
    );
    let tid_ok = b.ins().icmp(IntCC::UnsignedLessThan, tid, tcap);
    let pre1 = b.ins().band(is_tbl, non_nil);
    let pre = b.ins().band(pre1, tid_ok);
    let (hdr_b, in_arr_b, append_chk_b, append_b, hit_b, slow_b, merge_b) = (
        b.create_block(),
        b.create_block(),
        b.create_block(),
        b.create_block(),
        b.create_block(),
        b.create_block(),
        b.create_block(),
    );
    b.ins().brif(pre, hdr_b, &[], slow_b, &[]);

    b.switch_to_block(hdr_b);
    let tbase = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::TABLES_PTR_OFFSET,
    );
    let tmp_7 = b.ins().ishl_imm_u(tid, JitTableFast::SIZE_SHIFT);
    let hdr = b.ins().iadd(tbase, tmp_7);
    let flags = b.ins().uload32(MemFlagsData::trusted(), hdr, JitTableFast::FLAGS_OFFSET);
    let blocked = b.ins().band_imm_u(flags, TBL_FAST_WRITE_BLOCK_MASK);
    let flags_ok = b.ins().icmp_imm_s(IntCC::Equal, blocked, 0);
    let alen = b.ins().uload32(MemFlagsData::trusted(), hdr, JitTableFast::ARRAY_LEN_OFFSET);
    let in_b = b.ins().icmp(IntCC::UnsignedLessThan, idx0, alen);
    let ok = b.ins().band(flags_ok, in_b);
    b.ins().brif(ok, in_arr_b, &[], slow_b, &[]);

    b.switch_to_block(in_arr_b);
    let dlen = b.ins().uload32(MemFlagsData::trusted(), hdr, JitTableFast::ARRAY_DENSE_LEN_OFFSET);
    let lt_dlen = b.ins().icmp(IntCC::UnsignedLessThan, idx0, dlen);
    b.ins().brif(lt_dlen, hit_b, &[], append_chk_b, &[]);

    b.switch_to_block(append_chk_b);
    let eq_dlen = b.ins().icmp(IntCC::Equal, idx0, dlen);
    let dense_bit = b.ins().band_imm_u(flags, i64::from(TBL_FLAG_DENSE_BORDER));
    let is_dense = b.ins().icmp_imm_s(IntCC::NotEqual, dense_bit, 0);
    let can_append = b.ins().band(eq_dlen, is_dense);
    let sparse_chk_b = b.create_block();
    b.ins().brif(can_append, append_b, &[], sparse_chk_b, &[]);

    // Sparse-hole write within `dlen < idx0 < array_len` when `TBL_FLAG_HAS_SPARSE_TAIL` is
    // already set (and no metatable), so `#t` border and `has_sparse_tail` remain invariant.
    b.switch_to_block(sparse_chk_b);
    let gt_dlen = b.ins().icmp(IntCC::UnsignedGreaterThan, idx0, dlen);
    let sparse_bit =
        b.ins().band_imm_u(flags, i64::from(super::super::fast_types::TBL_FLAG_HAS_SPARSE_TAIL));
    let sparse_flags_ok = b.ins().icmp_imm_s(IntCC::NotEqual, sparse_bit, 0);
    let can_sparse = b.ins().band(gt_dlen, sparse_flags_ok);
    b.ins().brif(can_sparse, hit_b, &[], slow_b, &[]);

    b.switch_to_block(append_b);
    let next_dlen = b.ins().iadd_imm_s(dlen, 1);
    b.ins().istore32(MemFlagsData::trusted(), next_dlen, hdr, JitTableFast::ARRAY_DENSE_LEN_OFFSET);
    b.ins().jump(hit_b, &[]);

    b.switch_to_block(hit_b);
    let arr_ptr =
        b.ins().load(types::I64, MemFlagsData::trusted(), hdr, JitTableFast::ARRAY_PTR_OFFSET);
    let tmp_8 = b.ins().ishl_imm_u(idx0, 3);
    let elem = b.ins().iadd(arr_ptr, tmp_8);
    b.ins().store(MemFlagsData::trusted(), vv, elem, 0);
    b.ins().jump(merge_b, &[]);

    b.switch_to_block(slow_b);
    st.flush_pending_diag(b);
    emit_call_void(
        b,
        st.call_conv,
        jit_gen_table_set as *const () as usize,
        &[st.ctx_ptr, tv, kv, vv],
    );
    check_abort_status(b, st);
    b.ins().jump(merge_b, &[]);

    b.switch_to_block(merge_b);
}

fn match_singleton_tag(expr: &GeneralExpr) -> Option<u64> {
    match expr {
        GeneralExpr::Nil => Some(DYN_NIL),
        GeneralExpr::Bool(true) => Some(DYN_TRUE),
        GeneralExpr::Bool(false) => Some(DYN_FALSE),
        _ => None,
    }
}

/// Try to emit branchless `== nil`/`~= nil`/`== bool`/`~= bool` or inline `s == ConstStr(cid)`.
pub(in super::super) fn try_emit_fast_eq_i8(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    is_neq: bool,
    lhs: &GeneralExpr,
    rhs: &GeneralExpr,
) -> Result<Option<Value>, JitMutatorError> {
    if let Some(tag) = match_singleton_tag(rhs) {
        let lv = lower_expr(b, st, lhs)?;
        let tv = b.ins().iconst(types::I64, tag as i64);
        let cc = if is_neq { IntCC::NotEqual } else { IntCC::Equal };
        return Ok(Some(b.ins().icmp(cc, lv, tv)));
    }
    if let Some(tag) = match_singleton_tag(lhs) {
        let rv = lower_expr(b, st, rhs)?;
        let tv = b.ins().iconst(types::I64, tag as i64);
        let cc = if is_neq { IntCC::NotEqual } else { IntCC::Equal };
        return Ok(Some(b.ins().icmp(cc, rv, tv)));
    }
    let (other, cid) = match (lhs, rhs) {
        (other, GeneralExpr::ConstStr(cid)) => (other, *cid),
        (GeneralExpr::ConstStr(cid), other) => (other, *cid),
        _ => return Ok(None),
    };
    let sv = lower_expr(b, st, other)?;
    let eq_i8 = emit_str_eq_const_i8(b, st, sv, cid);
    let out = if is_neq { b.ins().icmp_imm_s(IntCC::Equal, eq_i8, 0) } else { eq_i8 };
    Ok(Some(out))
}

fn emit_inline_short_bytes_eq(b: &mut FunctionBuilder<'_>, sptr: Value, bytes: &[u8]) -> Value {
    let mf = MemFlagsData::new().with_notrap();
    match bytes.len() {
        0 => b.ins().iconst(types::I8, 1),
        1 => {
            let v = b.ins().uload8(types::I64, mf, sptr, 0);
            b.ins().icmp_imm_s(IntCC::Equal, v, i64::from(bytes[0]))
        }
        2 => {
            let want = u16::from_ne_bytes([bytes[0], bytes[1]]);
            let v = b.ins().uload16(types::I64, mf, sptr, 0);
            b.ins().icmp_imm_s(IntCC::Equal, v, i64::from(want))
        }
        3 => {
            let w0 = u16::from_ne_bytes([bytes[0], bytes[1]]);
            let v0 = b.ins().uload16(types::I64, mf, sptr, 0);
            let v1 = b.ins().uload8(types::I64, mf, sptr, 2);
            let c0 = b.ins().icmp_imm_s(IntCC::Equal, v0, i64::from(w0));
            let c1 = b.ins().icmp_imm_s(IntCC::Equal, v1, i64::from(bytes[2]));
            b.ins().band(c0, c1)
        }
        4 => {
            let want = u32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            let v = b.ins().uload32(mf, sptr, 0);
            b.ins().icmp_imm_s(IntCC::Equal, v, i64::from(want))
        }
        5..=7 => {
            let tail_off = bytes.len() - 4;
            let w0 = u32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            let w1 = u32::from_ne_bytes([
                bytes[tail_off],
                bytes[tail_off + 1],
                bytes[tail_off + 2],
                bytes[tail_off + 3],
            ]);
            let v0 = b.ins().uload32(mf, sptr, 0);
            let v1 = b.ins().uload32(mf, sptr, tail_off as i32);
            let c0 = b.ins().icmp_imm_s(IntCC::Equal, v0, i64::from(w0));
            let c1 = b.ins().icmp_imm_s(IntCC::Equal, v1, i64::from(w1));
            b.ins().band(c0, c1)
        }
        8 => {
            let mut arr = [0u8; 8];
            arr.copy_from_slice(bytes);
            let want = b.ins().iconst(types::I64, i64::from_ne_bytes(arr));
            let v = b.ins().load(types::I64, mf, sptr, 0);
            b.ins().icmp(IntCC::Equal, v, want)
        }
        _ => unreachable!(),
    }
}

fn emit_subfunc_str_eq_guard(
    b: &mut FunctionBuilder<'_>,
    st: &GenClifState<'_>,
    (sv, sid, cid_v): (Value, Value, Value),
    len_b: cranelift_codegen::ir::Block,
    merge_b: cranelift_codegen::ir::Block,
    f_i8: Value,
) {
    let tag_hi = b.ins().sshr_imm_u(sv, 32);
    let is_str = b.ins().icmp_imm_s(IntCC::Equal, tag_hi, STR_TAG_HI_S);
    let dedup = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::DEDUP_CONST_STR_COUNT_OFFSET,
    );
    let scap = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::STRINGS_LEN_OFFSET,
    );
    let c_dedup = b.ins().icmp(IntCC::UnsignedLessThan, cid_v, dedup);
    let s_dedup = b.ins().icmp(IntCC::UnsignedLessThan, sid, dedup);
    let both_dedup = b.ins().band(s_dedup, c_dedup);
    let not_dedup = b.ins().icmp_imm_s(IntCC::Equal, both_dedup, 0);
    let c_in = b.ins().icmp(IntCC::UnsignedLessThan, cid_v, scap);
    let s_in = b.ins().icmp(IntCC::UnsignedLessThan, sid, scap);
    let ok1 = b.ins().band(is_str, not_dedup);
    let ok2 = b.ins().band(c_in, s_in);
    let can_cmp = b.ins().band(ok1, ok2);
    b.ins().brif(can_cmp, len_b, &[], merge_b, &[BlockArg::Value(f_i8)]);
}

fn emit_str_eq_const_i8(
    b: &mut FunctionBuilder<'_>,
    st: &GenClifState<'_>,
    sv: Value,
    cid: u32,
) -> Value {
    let ctag = b.ins().iconst(types::I64, make_tagged(KIND_STR, cid) as i64);
    let same_id = b.ins().icmp(IntCC::Equal, sv, ctag);
    let (chk_b, len_b, cmp_b, merge_b) =
        (b.create_block(), b.create_block(), b.create_block(), b.create_block());
    b.append_block_param(merge_b, types::I8);
    let t_i8 = b.ins().iconst(types::I8, 1);
    let f_i8 = b.ins().iconst(types::I8, 0);
    b.ins().brif(same_id, merge_b, &[BlockArg::Value(t_i8)], chk_b, &[]);

    b.switch_to_block(chk_b);
    let sid = b.ins().band_imm_u(sv, 0xFFFF_FFFF);
    let cid_v = b.ins().iconst(types::I64, i64::from(cid));
    let lit_opt = st.inline_consts.and_then(|cs| cs.get(cid as usize));
    if lit_opt.is_some() && (cid as usize) < st.dedup_inline_const_count {
        let dyn_base = b
            .ins()
            .iconst(types::I64, make_tagged(KIND_STR, st.dedup_inline_const_count as u32) as i64);
        let rel_dyn = b.ins().isub(sv, dyn_base);
        let max_dyn = 1_i64 << 30;
        let maybe_dyn_str = b.ins().icmp_imm_s(IntCC::UnsignedLessThan, rel_dyn, max_dyn);
        let scap_b = b.create_block();
        b.ins().brif(maybe_dyn_str, scap_b, &[], merge_b, &[BlockArg::Value(f_i8)]);
        b.switch_to_block(scap_b);
        let scap = b.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            st.ctx_ptr,
            JitMutatorContext::STRINGS_LEN_OFFSET,
        );
        let in_cap = b.ins().icmp(IntCC::UnsignedLessThan, sid, scap);
        b.ins().brif(in_cap, len_b, &[], merge_b, &[BlockArg::Value(f_i8)]);
    } else {
        emit_subfunc_str_eq_guard(b, st, (sv, sid, cid_v), len_b, merge_b, f_i8);
    }

    b.switch_to_block(len_b);
    let sbase = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::STRINGS_PTR_OFFSET,
    );
    let tmp_13 = b.ins().ishl_imm_u(sid, JitStrDesc::SIZE_SHIFT);
    let sdesc = b.ins().iadd(sbase, tmp_13);
    let slen = b.ins().load(types::I64, MemFlagsData::trusted(), sdesc, JitStrDesc::LEN_OFFSET);
    let len_eq = if let Some(cbytes) = lit_opt {
        b.ins().icmp_imm_s(IntCC::Equal, slen, cbytes.len() as i64)
    } else {
        let tmp_14 = b.ins().ishl_imm_u(cid_v, JitStrDesc::SIZE_SHIFT);
        let cdesc = b.ins().iadd(sbase, tmp_14);
        let clen = b.ins().load(types::I64, MemFlagsData::trusted(), cdesc, JitStrDesc::LEN_OFFSET);
        b.ins().icmp(IntCC::Equal, slen, clen)
    };
    b.ins().brif(len_eq, cmp_b, &[], merge_b, &[BlockArg::Value(f_i8)]);

    b.switch_to_block(cmp_b);
    let eq_res = match lit_opt {
        Some(cbytes) if cbytes.len() <= 8 => {
            let sptr =
                b.ins().load(types::I64, MemFlagsData::trusted(), sdesc, JitStrDesc::PTR_OFFSET);
            emit_inline_short_bytes_eq(b, sptr, cbytes)
        }
        _ => {
            let raw = emit_call_ret(
                b,
                st.call_conv,
                jit_gen_str_eq_const as *const () as usize,
                &[st.ctx_ptr, sid, cid_v],
            );
            b.ins().icmp_imm_s(IntCC::NotEqual, raw, 0)
        }
    };
    b.ins().jump(merge_b, &[BlockArg::Value(eq_res)]);

    b.switch_to_block(merge_b);
    b.block_params(merge_b)[0]
}

fn emit_slow_setmetatable_reg(
    b: &mut FunctionBuilder<'_>,
    st: &GenClifState<'_>,
    t_val: Value,
    mt_val: Value,
) -> Value {
    use super::super::runtime_builtins::{jit_gen_builtin_call_reg, GeneralBuiltin};
    let nil = b.ins().iconst(types::I64, DYN_NIL as i64);
    let packed = (2i64 << 32) | (GeneralBuiltin::Setmetatable as u32 as i64);
    let p_arg = b.ins().iconst(types::I64, packed);
    let slow_r = emit_call_ret(
        b,
        st.call_conv,
        jit_gen_builtin_call_reg as *const () as usize,
        &[st.ctx_ptr, p_arg, t_val, mt_val, nil, nil],
    );
    check_abort_status(b, st);
    slow_r
}

/// Fast-path `setmetatable(t, mt)` (including fused `setmetatable({ k1 = v1, k2 = v2 }, mt)`)
/// with mid-expression GC temporary rooting across all evaluated operands.
pub(in super::super) fn try_lower_setmetatable_fast(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    args: &[GeneralExpr],
) -> Result<Option<Value>, JitMutatorError> {
    use super::super::codegen::vm_link::{
        emit_temp_root_pop_if, emit_temp_root_push_if_heap, expr_may_be_unrooted_gc_val,
        lower_expr_pair_rooted, lower_expr_slice_rooted,
    };
    use super::super::fast_types::ENV_DIRTY_BASE;
    use super::super::metatables::{
        jit_gen_setmetatable, jit_gen_table_new_map2, jit_gen_table_new_map2_mt,
    };
    if args.len() != 2
        || matches!(
            args[1],
            GeneralExpr::VarargFirst | GeneralExpr::Call { .. } | GeneralExpr::BuiltinCall { .. }
        )
    {
        return Ok(None);
    }
    let cc = st.call_conv;
    let env_mask = b.ins().uload32(
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::ENV_DIRTY_MASK_OFFSET,
    );
    let bit = b.ins().band_imm_u(env_mask, i64::from(ENV_DIRTY_BASE));
    let clean = b.ins().icmp_imm_s(IntCC::Equal, bit, 0);
    let (fast_b, slow_b, merge_b) = (b.create_block(), b.create_block(), b.create_block());
    b.append_block_param(merge_b, types::I64);
    if let GeneralExpr::TableNew { array_items, map_items } = &args[0] {
        if array_items.is_empty()
            && map_items.len() == 2
            && matches!(
                (&map_items[0].0, &map_items[1].0),
                (GeneralExpr::ConstStr(_), GeneralExpr::ConstStr(_))
            )
        {
            let k1 = lower_expr(b, st, &map_items[0].0)?;
            let k2 = lower_expr(b, st, &map_items[1].0)?;
            let vals = lower_expr_slice_rooted(
                b,
                st,
                &[map_items[0].1.clone(), map_items[1].1.clone(), args[1].clone()],
            )?;
            let (v1, v2, mt) = (vals[0], vals[1], vals[2]);
            b.ins().brif(clean, fast_b, &[], slow_b, &[]);
            b.switch_to_block(fast_b);
            let fast_r = emit_call_ret(
                b,
                cc,
                jit_gen_table_new_map2_mt as *const () as usize,
                &[st.ctx_ptr, k1, v1, k2, v2, mt],
            );
            check_abort_status(b, st);
            b.ins().jump(merge_b, &[BlockArg::Value(fast_r)]);
            b.switch_to_block(slow_b);
            let mt_flag = expr_may_be_unrooted_gc_val(&args[1])
                .then(|| emit_temp_root_push_if_heap(b, st, mt));
            let tbl = emit_call_ret(
                b,
                cc,
                jit_gen_table_new_map2 as *const () as usize,
                &[st.ctx_ptr, k1, v1, k2, v2],
            );
            if let Some(f) = mt_flag {
                emit_temp_root_pop_if(b, st, f);
            }
            check_abort_status(b, st);
            let slow_r = emit_slow_setmetatable_reg(b, st, tbl, mt);
            b.ins().jump(merge_b, &[BlockArg::Value(slow_r)]);
            b.switch_to_block(merge_b);
            return Ok(Some(b.block_params(merge_b)[0]));
        }
    }
    let (a0, a1) = lower_expr_pair_rooted(b, st, &args[0], &args[1])?;
    b.ins().brif(clean, fast_b, &[], slow_b, &[]);
    b.switch_to_block(fast_b);
    let fast_r =
        emit_call_ret(b, cc, jit_gen_setmetatable as *const () as usize, &[st.ctx_ptr, a0, a1]);
    check_abort_status(b, st);
    b.ins().jump(merge_b, &[BlockArg::Value(fast_r)]);
    b.switch_to_block(slow_b);
    let slow_r = emit_slow_setmetatable_reg(b, st, a0, a1);
    b.ins().jump(merge_b, &[BlockArg::Value(slow_r)]);
    b.switch_to_block(merge_b);
    Ok(Some(b.block_params(merge_b)[0]))
}
