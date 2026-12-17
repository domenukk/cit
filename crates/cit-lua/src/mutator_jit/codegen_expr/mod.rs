//! Cranelift expression and in-place read/write lowering (`boajit::jit::mutator_jit::codegen_expr`).

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{types, BlockArg, InstBuilder, MemFlagsData, Value};
use cranelift_frontend::FunctionBuilder;

use super::codegen::{
    emit_indirect_call, emit_indirect_call_ret_i64, flush_ctx_vars_before_host_call,
    reload_ctx_buffer_vars, MutatorClifState,
};
use super::codegen_divmod::{
    canonicalize_lookup_pairs, emit_bsearch_lookup_tree, emit_floor_div_pos_const,
    emit_floor_mod_dynamic, emit_floor_mod_pos_const, try_emit_packed_dense_lut,
};
use super::host_helpers::{
    jit_host_adler32_range, jit_host_buf_find, jit_host_crc32_range, jit_host_dyn_get_byte1,
    jit_host_dyn_len, jit_host_int_list_get1, jit_host_int_list_len, jit_host_patch_packed_int,
};
use super::range_analysis::{expr_interval, is_0based_byte_in_bounds, is_1based_span_in_bounds};
use super::{JitMutatorError, MutatorExpr, SPLITMIX_GAMMA, SPLITMIX_MUL1, SPLITMIX_MUL2};

pub(super) fn emit_in_place_byte_write(
    b: &mut FunctionBuilder<'_>,
    st: &mut MutatorClifState,
    idx0: Value,
    rhs: Value,
    is_xor: bool,
    proven_in_bounds: bool,
) {
    if proven_in_bounds {
        emit_unchecked_byte_write(b, st, idx0, rhs, is_xor);
        return;
    }
    let len = b.use_var(st.buf_len_var);
    let non_empty = b.ins().icmp_imm_s(IntCC::UnsignedGreaterThan, len, 0);
    let do_write_b = b.create_block();
    let skip_b = b.create_block();
    b.ins().brif(non_empty, do_write_b, &[], skip_b, &[]);

    b.switch_to_block(do_write_b);
    let zero = b.ins().iconst(types::I64, 0);
    let max_idx = b.ins().iadd_imm_s(len, -1);
    let neg = b.ins().icmp_imm_s(IntCC::SignedLessThan, idx0, 0);
    let clamped_low = b.ins().select(neg, zero, idx0);
    let too_high = b.ins().icmp(IntCC::UnsignedGreaterThan, clamped_low, max_idx);
    let safe_idx = b.ins().select(too_high, max_idx, clamped_low);
    emit_unchecked_byte_write(b, st, safe_idx, rhs, is_xor);
    b.ins().jump(skip_b, &[]);

    b.switch_to_block(skip_b);
}

#[inline]
fn emit_unchecked_byte_write(
    b: &mut FunctionBuilder<'_>,
    st: &mut MutatorClifState,
    idx0: Value,
    rhs: Value,
    is_xor: bool,
) {
    let base_ptr = b.use_var(st.buf_ptr_var);
    let addr = b.ins().iadd(base_ptr, idx0);
    let old_byte = b.ins().uload8(types::I64, MemFlagsData::trusted(), addr, 0);
    let new_byte = if is_xor {
        let masked = b.ins().band_imm_u(rhs, 0xff);
        b.ins().bxor(old_byte, masked)
    } else {
        b.ins().band_imm_u(rhs, 0xff)
    };
    let changed = b.ins().icmp(IntCC::NotEqual, old_byte, new_byte);
    b.ins().istore8(MemFlagsData::trusted(), new_byte, addr, 0);
    let prev_mut = b.use_var(st.mutated_var);
    let one = b.ins().iconst(types::I64, 1);
    let next_mut = b.ins().select(changed, one, prev_mut);
    b.def_var(st.mutated_var, next_mut);
}

pub(super) fn emit_in_place_int_write(
    b: &mut FunctionBuilder<'_>,
    st: &mut MutatorClifState,
    offset_1based: Value,
    val: Value,
    width: i64,
    big_endian: bool,
    proven_in_bounds: bool,
) {
    let idx0 = b.ins().iadd_imm_s(offset_1based, -1);
    let blocks = if proven_in_bounds {
        None
    } else {
        let non_neg = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, idx0, 0);
        let end_idx = b.ins().iadd_imm_s(idx0, width);
        let len = b.use_var(st.buf_len_var);
        let fits = b.ins().icmp(IntCC::UnsignedLessThanOrEqual, end_idx, len);
        let ok = b.ins().band(non_neg, fits);

        let (write_b, fallback_b, merge_b) = (b.create_block(), b.create_block(), b.create_block());
        b.ins().brif(ok, write_b, &[], fallback_b, &[]);
        b.switch_to_block(write_b);
        Some((fallback_b, merge_b))
    };
    let base_ptr = b.use_var(st.buf_ptr_var);
    let addr = b.ins().iadd(base_ptr, idx0);
    let unaligned = MemFlagsData::new().with_notrap();
    let changed = if width == 2 {
        let old16 = b.ins().load(types::I16, unaligned, addr, 0);
        let v16 = b.ins().ireduce(types::I16, val);
        let to_store = if big_endian { b.ins().bswap(v16) } else { v16 };
        let diff = b.ins().icmp(IntCC::NotEqual, old16, to_store);
        b.ins().store(unaligned, to_store, addr, 0);
        diff
    } else {
        let old32 = b.ins().load(types::I32, unaligned, addr, 0);
        let v32 = b.ins().ireduce(types::I32, val);
        let to_store = if big_endian { b.ins().bswap(v32) } else { v32 };
        let diff = b.ins().icmp(IntCC::NotEqual, old32, to_store);
        b.ins().store(unaligned, to_store, addr, 0);
        diff
    };
    let prev_mut = b.use_var(st.mutated_var);
    let one = b.ins().iconst(types::I64, 1);
    let next_mut = b.ins().select(changed, one, prev_mut);
    b.def_var(st.mutated_var, next_mut);
    if let Some((fallback_b, merge_b)) = blocks {
        b.ins().jump(merge_b, &[]);
        b.switch_to_block(fallback_b);
        flush_ctx_vars_before_host_call(b, st);
        let packed_mode: i64 = match (width, big_endian) {
            (2, true) => 2,
            (2, false) => 3,
            (4, true) => 4,
            _ => 5,
        };
        let mode_val = b.ins().iconst(types::I64, packed_mode);
        emit_indirect_call(
            b,
            st.call_conv,
            jit_host_patch_packed_int as *const () as usize,
            &[st.ctx_ptr, offset_1based, val, mode_val],
        );
        reload_ctx_buffer_vars(b, st);
        b.ins().jump(merge_b, &[]);
        b.switch_to_block(merge_b);
    }
}

fn load_int_at_addr(
    b: &mut FunctionBuilder<'_>,
    addr: Value,
    width: i64,
    big_endian: bool,
) -> Value {
    let unaligned = MemFlagsData::new().with_notrap();
    if width == 1 {
        b.ins().uload8(types::I64, MemFlagsData::trusted(), addr, 0)
    } else if width == 2 {
        let raw16 = b.ins().load(types::I16, unaligned, addr, 0);
        let ord16 = if big_endian { b.ins().bswap(raw16) } else { raw16 };
        b.ins().uextend(types::I64, ord16)
    } else if width == 3 {
        let raw16 = b.ins().load(types::I16, unaligned, addr, 0);
        let ord16 = if big_endian { b.ins().bswap(raw16) } else { raw16 };
        let w16 = b.ins().uextend(types::I64, ord16);
        let b2 = b.ins().uload8(types::I64, MemFlagsData::trusted(), addr, 2);
        if big_endian {
            let hi = b.ins().ishl_imm_u(w16, 8);
            b.ins().bor(hi, b2)
        } else {
            let hi = b.ins().ishl_imm_u(b2, 16);
            b.ins().bor(w16, hi)
        }
    } else if width == 8 {
        let raw64 = b.ins().load(types::I64, unaligned, addr, 0);
        if big_endian {
            b.ins().bswap(raw64)
        } else {
            raw64
        }
    } else {
        let raw32 = b.ins().load(types::I32, unaligned, addr, 0);
        let ord32 = if big_endian { b.ins().bswap(raw32) } else { raw32 };
        b.ins().uextend(types::I64, ord32)
    }
}

pub(super) fn emit_in_place_int_read(
    b: &mut FunctionBuilder<'_>,
    st: &mut MutatorClifState,
    offset_1based: Value,
    width: i64,
    big_endian: bool,
) -> Value {
    let idx0 = b.ins().iadd_imm_s(offset_1based, -1);
    let non_neg = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, idx0, 0);
    let end_idx = b.ins().iadd_imm_s(idx0, width);
    let len = b.use_var(st.buf_len_var);
    let fits = b.ins().icmp(IntCC::UnsignedLessThanOrEqual, end_idx, len);
    let ok = b.ins().band(non_neg, fits);

    let load_b = b.create_block();
    let oob_b = b.create_block();
    let merge_b = b.create_block();
    b.append_block_param(merge_b, types::I64);
    b.ins().brif(ok, load_b, &[], oob_b, &[]);

    b.switch_to_block(load_b);
    let base_ptr = b.use_var(st.buf_ptr_var);
    let addr = b.ins().iadd(base_ptr, idx0);
    let loaded = load_int_at_addr(b, addr, width, big_endian);
    b.ins().jump(merge_b, &[BlockArg::Value(loaded)]);

    b.switch_to_block(oob_b);
    let zero = b.ins().iconst(types::I64, 0);
    b.ins().jump(merge_b, &[BlockArg::Value(zero)]);

    b.switch_to_block(merge_b);
    b.block_params(merge_b)[0]
}

fn expr_has_side_effect_or_call(expr: &MutatorExpr) -> bool {
    match expr {
        MutatorExpr::Const(_)
        | MutatorExpr::Var(_)
        | MutatorExpr::BufLen
        | MutatorExpr::MaxSize => false,
        MutatorExpr::RandBelow(_)
        | MutatorExpr::Crc32Range1 { .. }
        | MutatorExpr::Adler32Range1 { .. }
        | MutatorExpr::DynBytesLen { .. }
        | MutatorExpr::DynBytesGetByte1 { .. }
        | MutatorExpr::IntListLen { .. }
        | MutatorExpr::IntListGet1 { .. }
        | MutatorExpr::BufFind { .. }
        | MutatorExpr::StateOp { .. }
        | MutatorExpr::Assert { .. } => true,
        MutatorExpr::GetByte0(e)
        | MutatorExpr::GetByte1(e)
        | MutatorExpr::ReadU16Be1(e)
        | MutatorExpr::ReadU16Le1(e)
        | MutatorExpr::ReadU32Be1(e)
        | MutatorExpr::ReadU32Le1(e)
        | MutatorExpr::IsInBounds1 { offset: e, .. }
        | MutatorExpr::BitNot(e) => expr_has_side_effect_or_call(e),
        MutatorExpr::ReadOrDefault1 { offset, default_val, .. }
        | MutatorExpr::ConstIntLookup { idx: offset, default_val, .. } => {
            expr_has_side_effect_or_call(offset) || expr_has_side_effect_or_call(default_val)
        }
        MutatorExpr::SliceBoundIndex1 { start, end, rel_offset, .. }
        | MutatorExpr::Select { cond: start, then_val: end, else_val: rel_offset } => {
            expr_has_side_effect_or_call(start)
                || expr_has_side_effect_or_call(end)
                || expr_has_side_effect_or_call(rel_offset)
        }
        MutatorExpr::Add(l, r)
        | MutatorExpr::Sub(l, r)
        | MutatorExpr::Mul(l, r)
        | MutatorExpr::Div(l, r)
        | MutatorExpr::Mod(l, r)
        | MutatorExpr::BitAnd(l, r)
        | MutatorExpr::BitOr(l, r)
        | MutatorExpr::BitXor(l, r)
        | MutatorExpr::Shl(l, r)
        | MutatorExpr::Shr(l, r)
        | MutatorExpr::Ushr(l, r)
        | MutatorExpr::CmpEq(l, r)
        | MutatorExpr::CmpNe(l, r)
        | MutatorExpr::CmpLt(l, r)
        | MutatorExpr::CmpLe(l, r)
        | MutatorExpr::CmpGt(l, r)
        | MutatorExpr::CmpGe(l, r)
        | MutatorExpr::CmpUlt(l, r) => {
            expr_has_side_effect_or_call(l) || expr_has_side_effect_or_call(r)
        }
    }
}

pub(super) fn lower_expr(
    b: &mut FunctionBuilder<'_>,
    st: &mut MutatorClifState,
    expr: &MutatorExpr,
) -> Result<Value, JitMutatorError> {
    match expr {
        MutatorExpr::Const(v) => Ok(b.ins().iconst(types::I64, *v)),
        MutatorExpr::Var(idx) => {
            let v = *st.script_vars.get(*idx as usize).ok_or_else(|| {
                JitMutatorError::CodegenError(format!("unknown script var {idx}"))
            })?;
            Ok(b.use_var(v))
        }
        MutatorExpr::BufLen => Ok(b.use_var(st.buf_len_var)),
        MutatorExpr::MaxSize => Ok(b.use_var(st.max_size_var)),
        MutatorExpr::GetByte0(inner) | MutatorExpr::GetByte1(inner) => {
            let is_1based = matches!(expr, MutatorExpr::GetByte1(_));
            let proven = if is_1based {
                is_1based_span_in_bounds(
                    st.min_buf_len,
                    &st.var_intervals,
                    &st.buf_rel_hi,
                    inner,
                    1,
                )
            } else {
                is_0based_byte_in_bounds(st.min_buf_len, &st.var_intervals, &st.buf_rel_hi, inner)
            };
            let raw = lower_expr(b, st, inner)?;
            let idx0 = if is_1based { b.ins().iadd_imm_s(raw, -1) } else { raw };
            if proven {
                let ptr = b.use_var(st.buf_ptr_var);
                let addr = b.ins().iadd(ptr, idx0);
                return Ok(b.ins().uload8(types::I64, MemFlagsData::trusted(), addr, 0));
            }
            let len = b.use_var(st.buf_len_var);
            let in_bounds = b.ins().icmp(IntCC::UnsignedLessThan, idx0, len);
            let load_b = b.create_block();
            let oob_b = b.create_block();
            let merge_b = b.create_block();
            b.append_block_param(merge_b, types::I64);
            b.ins().brif(in_bounds, load_b, &[], oob_b, &[]);

            b.switch_to_block(load_b);
            let ptr = b.use_var(st.buf_ptr_var);
            let addr = b.ins().iadd(ptr, idx0);
            let byte_val = b.ins().uload8(types::I64, MemFlagsData::trusted(), addr, 0);
            b.ins().jump(merge_b, &[BlockArg::Value(byte_val)]);

            b.switch_to_block(oob_b);
            let zero = b.ins().iconst(types::I64, 0);
            b.ins().jump(merge_b, &[BlockArg::Value(zero)]);

            b.switch_to_block(merge_b);
            Ok(b.block_params(merge_b)[0])
        }
        MutatorExpr::ReadU16Be1(off)
        | MutatorExpr::ReadU16Le1(off)
        | MutatorExpr::ReadU32Be1(off)
        | MutatorExpr::ReadU32Le1(off) => {
            let (width, big_endian) = match expr {
                MutatorExpr::ReadU16Be1(_) => (2, true),
                MutatorExpr::ReadU16Le1(_) => (2, false),
                MutatorExpr::ReadU32Be1(_) => (4, true),
                _ => (4, false),
            };
            let proven = is_1based_span_in_bounds(
                st.min_buf_len,
                &st.var_intervals,
                &st.buf_rel_hi,
                off,
                width,
            );
            let v = lower_expr(b, st, off)?;
            if proven {
                let idx0 = b.ins().iadd_imm_s(v, -1);
                let base_ptr = b.use_var(st.buf_ptr_var);
                let addr = b.ins().iadd(base_ptr, idx0);
                Ok(load_int_at_addr(b, addr, width, big_endian))
            } else {
                Ok(emit_in_place_int_read(b, st, v, width, big_endian))
            }
        }
        MutatorExpr::IsInBounds1 { offset, width } => lower_is_in_bounds1(b, st, offset, *width),
        MutatorExpr::ReadOrDefault1 { offset, width, big_endian, default_val } => {
            lower_read_or_default1_expr(b, st, offset, *width, *big_endian, default_val)
        }
        MutatorExpr::SliceBoundIndex1 { start, end, rel_offset, width } => {
            lower_slice_bound_index1(b, st, start, end, rel_offset, *width)
        }
        other => lower_host_or_special_expr(b, st, other),
    }
}

fn lower_is_in_bounds1(
    b: &mut FunctionBuilder<'_>,
    st: &mut MutatorClifState,
    offset: &MutatorExpr,
    width: i64,
) -> Result<Value, JitMutatorError> {
    let proven =
        is_1based_span_in_bounds(st.min_buf_len, &st.var_intervals, &st.buf_rel_hi, offset, width);
    let off_v = lower_expr(b, st, offset)?;
    if proven {
        return Ok(b.ins().iconst(types::I64, 1));
    }
    if width < 1 {
        return Ok(b.ins().iconst(types::I64, 0));
    }
    let idx0 = b.ins().iadd_imm_s(off_v, -1);
    let non_neg = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, idx0, 0);
    let len = b.use_var(st.buf_len_var);
    let has_w = b.ins().icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, len, width);
    let max_idx0 = b.ins().iadd_imm_s(len, -width);
    let fits = b.ins().icmp(IntCC::UnsignedLessThanOrEqual, idx0, max_idx0);
    let within = b.ins().band(has_w, fits);
    let ok = b.ins().band(non_neg, within);
    Ok(b.ins().uextend(types::I64, ok))
}

fn lower_slice_bound_index1(
    b: &mut FunctionBuilder<'_>,
    st: &mut MutatorClifState,
    start: &MutatorExpr,
    end: &MutatorExpr,
    rel_offset: &MutatorExpr,
    width: i64,
) -> Result<Value, JitMutatorError> {
    let start_v = lower_expr(b, st, start)?;
    let end_v = lower_expr(b, st, end)?;
    let rel_v = lower_expr(b, st, rel_offset)?;
    let zero = b.ins().iconst(types::I64, 0);
    if width < 1 {
        return Ok(zero);
    }
    let wm1_val = b.ins().iconst(types::I64, width - 1);
    let start_ok = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, start_v, 1);
    let rel_ok = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, rel_v, 1);
    let end_ok = b.ins().icmp(IntCC::SignedGreaterThanOrEqual, end_v, start_v);
    let span = b.ins().isub(end_v, start_v);
    let span_ok = b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, span, wm1_val);
    let max_rel0 = b.ins().isub(span, wm1_val);
    let rel0 = b.ins().iadd_imm_s(rel_v, -1);
    let fit_ok = b.ins().icmp(IntCC::UnsignedLessThanOrEqual, rel0, max_rel0);
    let ok_lo = b.ins().band(start_ok, rel_ok);
    let ok_hi = b.ins().band(end_ok, span_ok);
    let ok_bounds = b.ins().band(ok_lo, ok_hi);
    let in_slice = b.ins().band(ok_bounds, fit_ok);
    let abs_off = b.ins().iadd(start_v, rel0);
    Ok(b.ins().select(in_slice, abs_off, zero))
}

fn lower_read_or_default1_expr(
    b: &mut FunctionBuilder<'_>,
    st: &mut MutatorClifState,
    offset: &MutatorExpr,
    width: i64,
    big_endian: bool,
    default_val: &MutatorExpr,
) -> Result<Value, JitMutatorError> {
    let proven =
        is_1based_span_in_bounds(st.min_buf_len, &st.var_intervals, &st.buf_rel_hi, offset, width);
    let off_v = lower_expr(b, st, offset)?;
    let idx0 = b.ins().iadd_imm_s(off_v, -1);
    if proven {
        let base_ptr = b.use_var(st.buf_ptr_var);
        let addr = b.ins().iadd(base_ptr, idx0);
        return Ok(load_int_at_addr(b, addr, width, big_endian));
    }
    let non_neg = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, idx0, 0);
    let end_idx = b.ins().iadd_imm_s(idx0, width);
    let len = b.use_var(st.buf_len_var);
    let fits = b.ins().icmp(IntCC::UnsignedLessThanOrEqual, end_idx, len);
    let ok = b.ins().band(non_neg, fits);

    let (load_b, oob_b, merge_b) = (b.create_block(), b.create_block(), b.create_block());
    b.append_block_param(merge_b, types::I64);
    b.ins().brif(ok, load_b, &[], oob_b, &[]);

    b.switch_to_block(load_b);
    let base_ptr = b.use_var(st.buf_ptr_var);
    let addr = b.ins().iadd(base_ptr, idx0);
    let loaded = load_int_at_addr(b, addr, width, big_endian);
    b.ins().jump(merge_b, &[BlockArg::Value(loaded)]);

    b.switch_to_block(oob_b);
    let def_v = lower_expr(b, st, default_val)?;
    b.ins().jump(merge_b, &[BlockArg::Value(def_v)]);

    b.switch_to_block(merge_b);
    Ok(b.block_params(merge_b)[0])
}

fn lower_host_or_special_expr(
    b: &mut FunctionBuilder<'_>,
    st: &mut MutatorClifState,
    expr: &MutatorExpr,
) -> Result<Value, JitMutatorError> {
    match expr {
        MutatorExpr::Crc32Range1 { dyn_slot, start, end } => {
            let sval = lower_expr(b, st, start)?;
            let eval = lower_expr(b, st, end)?;
            if let Some(slot) = dyn_slot {
                let s_arg = b.ins().iconst(types::I64, i64::from(*slot));
                Ok(emit_indirect_call_ret_i64(
                    b,
                    st.call_conv,
                    super::host_helpers::jit_host_dyn_crc32_range as *const () as usize,
                    &[st.ctx_ptr, s_arg, sval, eval],
                ))
            } else {
                let ptr = b.use_var(st.buf_ptr_var);
                let len = b.use_var(st.buf_len_var);
                Ok(emit_indirect_call_ret_i64(
                    b,
                    st.call_conv,
                    jit_host_crc32_range as *const () as usize,
                    &[ptr, len, sval, eval],
                ))
            }
        }
        MutatorExpr::Adler32Range1 { dyn_slot, start, end } => {
            let sval = lower_expr(b, st, start)?;
            let eval = lower_expr(b, st, end)?;
            if let Some(slot) = dyn_slot {
                let s_arg = b.ins().iconst(types::I64, i64::from(*slot));
                Ok(emit_indirect_call_ret_i64(
                    b,
                    st.call_conv,
                    super::host_helpers::jit_host_dyn_adler32_range as *const () as usize,
                    &[st.ctx_ptr, s_arg, sval, eval],
                ))
            } else {
                let ptr = b.use_var(st.buf_ptr_var);
                let len = b.use_var(st.buf_len_var);
                Ok(emit_indirect_call_ret_i64(
                    b,
                    st.call_conv,
                    jit_host_adler32_range as *const () as usize,
                    &[ptr, len, sval, eval],
                ))
            }
        }
        MutatorExpr::DynBytesLen { slot } => {
            let s_arg = b.ins().iconst(types::I64, i64::from(*slot));
            Ok(emit_indirect_call_ret_i64(
                b,
                st.call_conv,
                jit_host_dyn_len as *const () as usize,
                &[st.ctx_ptr, s_arg],
            ))
        }
        MutatorExpr::DynBytesGetByte1 { slot, index } => {
            let idx_val = lower_expr(b, st, index)?;
            let s_arg = b.ins().iconst(types::I64, i64::from(*slot));
            Ok(emit_indirect_call_ret_i64(
                b,
                st.call_conv,
                jit_host_dyn_get_byte1 as *const () as usize,
                &[st.ctx_ptr, s_arg, idx_val],
            ))
        }
        MutatorExpr::IntListLen { list_id } => {
            let l_arg = b.ins().iconst(types::I64, i64::from(*list_id));
            Ok(emit_indirect_call_ret_i64(
                b,
                st.call_conv,
                jit_host_int_list_len as *const () as usize,
                &[st.ctx_ptr, l_arg],
            ))
        }
        MutatorExpr::IntListGet1 { list_id, index } => {
            let idx_val = lower_expr(b, st, index)?;
            let l_arg = b.ins().iconst(types::I64, i64::from(*list_id));
            Ok(emit_indirect_call_ret_i64(
                b,
                st.call_conv,
                jit_host_int_list_get1 as *const () as usize,
                &[st.ctx_ptr, l_arg, idx_val],
            ))
        }
        other => lower_special_or_binary_expr(b, st, other),
    }
}

fn lower_special_or_binary_expr(
    b: &mut FunctionBuilder<'_>,
    st: &mut MutatorClifState,
    expr: &MutatorExpr,
) -> Result<Value, JitMutatorError> {
    match expr {
        MutatorExpr::BufFind {
            haystack_dyn_slot,
            needle_is_dyn,
            needle_idx,
            init,
            plain,
            cap_slot,
        } => {
            let init_val = lower_expr(b, st, init)?;
            flush_ctx_vars_before_host_call(b, st);
            let packed_needle = ((u64::from(*needle_is_dyn)) << 32) | u64::from(*needle_idx);
            let (has_cap, c_slot) = match cap_slot {
                Some(s) => (1u64, u64::from(*s)),
                None => (0u64, 0u64),
            };
            let (has_hay_dyn, h_slot) = match haystack_dyn_slot {
                Some(s) => (1u64, u64::from(*s)),
                None => (0u64, 0u64),
            };
            let packed_flags = (c_slot << 32)
                | (h_slot << 3)
                | (has_hay_dyn << 2)
                | (has_cap << 1)
                | u64::from(*plain);
            let n_arg = b.ins().iconst(types::I64, packed_needle as i64);
            let f_arg = b.ins().iconst(types::I64, packed_flags as i64);
            let res = emit_indirect_call_ret_i64(
                b,
                st.call_conv,
                jit_host_buf_find as *const () as usize,
                &[st.ctx_ptr, n_arg, init_val, f_arg],
            );
            let new_seed = b.ins().load(
                types::I64,
                MemFlagsData::trusted(),
                st.ctx_ptr,
                super::JitMutatorContext::SEED_OFFSET,
            );
            b.def_var(st.seed_var, new_seed);
            Ok(res)
        }
        MutatorExpr::RandBelow(bound_expr) => lower_rand_below(b, st, bound_expr),
        MutatorExpr::BitNot(inner) => {
            let v = lower_expr(b, st, inner)?;
            Ok(b.ins().bnot(v))
        }
        MutatorExpr::Select { cond, then_val, else_val } => {
            lower_select(b, st, cond, then_val, else_val)
        }
        MutatorExpr::ConstIntLookup { idx, pairs, default_val } => {
            lower_const_int_lookup(b, st, idx, pairs, default_val)
        }
        MutatorExpr::Assert { cond, val, error_idx } => lower_assert(b, st, cond, val, *error_idx),
        MutatorExpr::StateOp { op, key_const_idx, arg } => {
            let arg_val = lower_expr(b, st, arg)?;
            let packed = ((u64::from(*op)) << 32) | u64::from(*key_const_idx);
            let p_arg = b.ins().iconst(types::I64, packed as i64);
            Ok(emit_indirect_call_ret_i64(
                b,
                st.call_conv,
                super::state_store::jit_host_state_op as *const () as usize,
                &[st.ctx_ptr, p_arg, arg_val],
            ))
        }
        other => lower_binary_expr(b, st, other),
    }
}

fn lower_const_int_lookup(
    b: &mut FunctionBuilder<'_>,
    st: &mut MutatorClifState,
    idx: &MutatorExpr,
    pairs: &[(i64, i64)],
    default_val: &MutatorExpr,
) -> Result<Value, JitMutatorError> {
    let sorted = canonicalize_lookup_pairs(pairs);
    let idx_iv = expr_interval(idx, &st.var_intervals);
    let idx_val = lower_expr(b, st, idx)?;
    if sorted.is_empty() {
        return lower_expr(b, st, default_val);
    }
    let def_effectful = expr_has_side_effect_or_call(default_val);
    if let Some((lut_val, in_range_opt)) = try_emit_packed_dense_lut(b, idx_val, idx_iv, &sorted) {
        let Some(in_range) = in_range_opt else {
            return Ok(lut_val);
        };
        if !def_effectful {
            let def_v = lower_expr(b, st, default_val)?;
            return Ok(b.ins().select(in_range, lut_val, def_v));
        }
        let (hit_b, miss_b, merge_b) = (b.create_block(), b.create_block(), b.create_block());
        b.append_block_param(merge_b, types::I64);
        b.ins().brif(in_range, hit_b, &[], miss_b, &[]);
        b.switch_to_block(hit_b);
        b.ins().jump(merge_b, &[BlockArg::Value(lut_val)]);
        b.switch_to_block(miss_b);
        let def_v = lower_expr(b, st, default_val)?;
        b.ins().jump(merge_b, &[BlockArg::Value(def_v)]);
        b.switch_to_block(merge_b);
        return Ok(b.block_params(merge_b)[0]);
    }
    if sorted.len() >= 8 || def_effectful {
        let (miss_b, merge_b) = (b.create_block(), b.create_block());
        b.append_block_param(merge_b, types::I64);
        emit_bsearch_lookup_tree(b, idx_val, &sorted, miss_b, merge_b);
        b.switch_to_block(miss_b);
        let def_v = lower_expr(b, st, default_val)?;
        b.ins().jump(merge_b, &[BlockArg::Value(def_v)]);
        b.switch_to_block(merge_b);
        return Ok(b.block_params(merge_b)[0]);
    }
    let mut acc = lower_expr(b, st, default_val)?;
    for &(k, v) in &sorted {
        let cmp = b.ins().icmp_imm_s(IntCC::Equal, idx_val, k);
        let v_val = b.ins().iconst(types::I64, v);
        acc = b.ins().select(cmp, v_val, acc);
    }
    Ok(acc)
}

fn lower_assert(
    b: &mut FunctionBuilder<'_>,
    st: &mut MutatorClifState,
    cond: &MutatorExpr,
    val: &MutatorExpr,
    error_idx: u32,
) -> Result<Value, JitMutatorError> {
    let c = lower_expr(b, st, cond)?;
    let ok = b.ins().icmp_imm_s(IntCC::NotEqual, c, 0);
    let ok_b = b.create_block();
    let fail_b = b.create_block();
    b.ins().brif(ok, ok_b, &[], fail_b, &[]);

    b.switch_to_block(fail_b);
    let e_code = b.ins().iconst(types::I64, i64::from(error_idx));
    b.ins().jump(st.error_block, &[BlockArg::Value(e_code)]);

    b.switch_to_block(ok_b);
    if cond == val {
        Ok(c)
    } else {
        lower_expr(b, st, val)
    }
}

fn lower_rand_below(
    b: &mut FunctionBuilder<'_>,
    st: &mut MutatorClifState,
    bound_expr: &MutatorExpr,
) -> Result<Value, JitMutatorError> {
    if let MutatorExpr::Const(c) = bound_expr {
        if *c <= 1 {
            return Ok(b.ins().iconst(types::I64, 0));
        }
    }
    let dyn_bound = match bound_expr {
        MutatorExpr::Const(_) => None,
        other => Some(lower_expr(b, st, other)?),
    };
    let cur_seed = b.use_var(st.seed_var);
    let next_seed = b.ins().iadd_imm_s(cur_seed, SPLITMIX_GAMMA as i64);
    let s1 = b.ins().ushr_imm_u(next_seed, 30);
    let x1 = b.ins().bxor(next_seed, s1);
    let m1 = b.ins().imul_imm_s(x1, SPLITMIX_MUL1 as i64);
    let s2 = b.ins().ushr_imm_u(m1, 27);
    let x2 = b.ins().bxor(m1, s2);
    let m2 = b.ins().imul_imm_s(x2, SPLITMIX_MUL2 as i64);
    let s3 = b.ins().ushr_imm_u(m2, 31);
    let rand_u64 = b.ins().bxor(m2, s3);

    match (bound_expr, dyn_bound) {
        (MutatorExpr::Const(c), None) if (*c as u64).is_power_of_two() => {
            b.def_var(st.seed_var, next_seed);
            Ok(b.ins().band_imm_u(rand_u64, *c - 1))
        }
        (MutatorExpr::Const(c), None) => {
            b.def_var(st.seed_var, next_seed);
            Ok(b.ins().urem_imm_u(rand_u64, *c))
        }
        (_, Some(bound)) => {
            let le_one = b.ins().icmp_imm_s(IntCC::SignedLessThanOrEqual, bound, 1);
            let updated_seed = b.ins().select(le_one, cur_seed, next_seed);
            b.def_var(st.seed_var, updated_seed);
            let one = b.ins().iconst(types::I64, 1);
            let safe_div = b.ins().select(le_one, one, bound);
            let rem = b.ins().urem(rand_u64, safe_div);
            let zero = b.ins().iconst(types::I64, 0);
            Ok(b.ins().select(le_one, zero, rem))
        }
        _ => unreachable!(),
    }
}

fn lower_select(
    b: &mut FunctionBuilder<'_>,
    st: &mut MutatorClifState,
    cond: &MutatorExpr,
    then_val: &MutatorExpr,
    else_val: &MutatorExpr,
) -> Result<Value, JitMutatorError> {
    let c = lower_expr(b, st, cond)?;
    let nz = b.ins().icmp_imm_s(IntCC::NotEqual, c, 0);
    let same_cond_then = cond == then_val;

    if expr_has_side_effect_or_call(then_val) || expr_has_side_effect_or_call(else_val) {
        let then_b = b.create_block();
        let else_b = b.create_block();
        let merge_b = b.create_block();
        b.append_block_param(merge_b, types::I64);
        b.ins().brif(nz, then_b, &[], else_b, &[]);

        b.switch_to_block(then_b);
        let tv = if same_cond_then { c } else { lower_expr(b, st, then_val)? };
        b.ins().jump(merge_b, &[BlockArg::Value(tv)]);

        b.switch_to_block(else_b);
        let ev = lower_expr(b, st, else_val)?;
        b.ins().jump(merge_b, &[BlockArg::Value(ev)]);

        b.switch_to_block(merge_b);
        return Ok(b.block_params(merge_b)[0]);
    }

    let tv = if same_cond_then { c } else { lower_expr(b, st, then_val)? };
    let ev = lower_expr(b, st, else_val)?;
    Ok(b.ins().select(nz, tv, ev))
}

fn lower_binary_expr(
    b: &mut FunctionBuilder<'_>,
    st: &mut MutatorClifState,
    expr: &MutatorExpr,
) -> Result<Value, JitMutatorError> {
    match expr {
        MutatorExpr::Add(l, r) => {
            let lv = lower_expr(b, st, l)?;
            let rv = lower_expr(b, st, r)?;
            Ok(b.ins().iadd(lv, rv))
        }
        MutatorExpr::Sub(l, r) => {
            let lv = lower_expr(b, st, l)?;
            let rv = lower_expr(b, st, r)?;
            Ok(b.ins().isub(lv, rv))
        }
        MutatorExpr::Mul(l, r) => {
            let lv = lower_expr(b, st, l)?;
            let rv = lower_expr(b, st, r)?;
            Ok(b.ins().imul(lv, rv))
        }
        MutatorExpr::Div(l, r) => {
            let lv = lower_expr(b, st, l)?;
            match &**r {
                MutatorExpr::Const(0) => Ok(b.ins().iconst(types::I64, 0)),
                MutatorExpr::Const(1) => Ok(lv),
                MutatorExpr::Const(-1) => Ok(b.ins().ineg(lv)),
                MutatorExpr::Const(c) if *c > 1 && (*c as u64).is_power_of_two() => {
                    Ok(b.ins().sshr_imm_u(lv, i64::from(c.trailing_zeros())))
                }
                MutatorExpr::Const(c) if *c > 2 => {
                    let lhs_iv = expr_interval(l, &st.var_intervals);
                    Ok(emit_floor_div_pos_const(b, lv, *c, lhs_iv))
                }
                other => {
                    let rv = lower_expr(b, st, other)?;
                    Ok(emit_lua_floor_div(b, lv, rv))
                }
            }
        }
        MutatorExpr::Mod(l, r) => {
            let lv = lower_expr(b, st, l)?;
            match &**r {
                MutatorExpr::Const(c) if *c == 1 || *c == -1 => Ok(b.ins().iconst(types::I64, 0)),
                MutatorExpr::Const(c) if *c > 1 && (*c as u64).is_power_of_two() => {
                    Ok(b.ins().band_imm_u(lv, *c - 1))
                }
                MutatorExpr::Const(c) if *c > 2 => {
                    let lhs_iv = expr_interval(l, &st.var_intervals);
                    Ok(emit_floor_mod_pos_const(b, lv, *c, lhs_iv))
                }
                other => {
                    let rv = lower_expr(b, st, other)?;
                    Ok(emit_floor_mod_dynamic(b, lv, rv))
                }
            }
        }
        MutatorExpr::BitAnd(l, r) => {
            let lv = lower_expr(b, st, l)?;
            let rv = lower_expr(b, st, r)?;
            Ok(b.ins().band(lv, rv))
        }
        MutatorExpr::BitOr(l, r) => {
            let lv = lower_expr(b, st, l)?;
            let rv = lower_expr(b, st, r)?;
            Ok(b.ins().bor(lv, rv))
        }
        MutatorExpr::BitXor(l, r) => {
            let lv = lower_expr(b, st, l)?;
            let rv = lower_expr(b, st, r)?;
            Ok(b.ins().bxor(lv, rv))
        }
        MutatorExpr::Shl(l, r) => {
            let lv = lower_expr(b, st, l)?;
            match &**r {
                MutatorExpr::Const(0) => Ok(lv),
                MutatorExpr::Const(c) if *c <= -64 || *c >= 64 => Ok(b.ins().iconst(types::I64, 0)),
                MutatorExpr::Const(c) if *c > 0 => Ok(b.ins().ishl_imm_u(lv, *c)),
                MutatorExpr::Const(c) => Ok(b.ins().ushr_imm_u(lv, -*c)),
                other => {
                    let rv = lower_expr(b, st, other)?;
                    Ok(emit_lua_shift(b, lv, rv, true))
                }
            }
        }
        MutatorExpr::Shr(l, r) => {
            let lv = lower_expr(b, st, l)?;
            let rv = lower_expr(b, st, r)?;
            Ok(b.ins().sshr(lv, rv))
        }
        MutatorExpr::Ushr(l, r) => {
            let lv = lower_expr(b, st, l)?;
            match &**r {
                MutatorExpr::Const(0) => Ok(lv),
                MutatorExpr::Const(c) if *c <= -64 || *c >= 64 => Ok(b.ins().iconst(types::I64, 0)),
                MutatorExpr::Const(c) if *c > 0 => Ok(b.ins().ushr_imm_u(lv, *c)),
                MutatorExpr::Const(c) => Ok(b.ins().ishl_imm_u(lv, -*c)),
                other => {
                    let rv = lower_expr(b, st, other)?;
                    Ok(emit_lua_shift(b, lv, rv, false))
                }
            }
        }
        other => lower_cmp_expr(b, st, other),
    }
}

fn lower_cmp_expr(
    b: &mut FunctionBuilder<'_>,
    st: &mut MutatorClifState,
    expr: &MutatorExpr,
) -> Result<Value, JitMutatorError> {
    match expr {
        MutatorExpr::CmpEq(l, r)
        | MutatorExpr::CmpNe(l, r)
        | MutatorExpr::CmpLt(l, r)
        | MutatorExpr::CmpLe(l, r)
        | MutatorExpr::CmpGt(l, r)
        | MutatorExpr::CmpGe(l, r)
        | MutatorExpr::CmpUlt(l, r) => {
            let lv = lower_expr(b, st, l)?;
            let rv = lower_expr(b, st, r)?;
            let cc = match expr {
                MutatorExpr::CmpEq(..) => IntCC::Equal,
                MutatorExpr::CmpNe(..) => IntCC::NotEqual,
                MutatorExpr::CmpLt(..) => IntCC::SignedLessThan,
                MutatorExpr::CmpLe(..) => IntCC::SignedLessThanOrEqual,
                MutatorExpr::CmpGt(..) => IntCC::SignedGreaterThan,
                MutatorExpr::CmpGe(..) => IntCC::SignedGreaterThanOrEqual,
                _ => IntCC::UnsignedLessThan,
            };
            let cmp = b.ins().icmp(cc, lv, rv);
            Ok(b.ins().uextend(types::I64, cmp))
        }
        _ => Err(JitMutatorError::UnsupportedConstruct(format!("{expr:?}"))),
    }
}

fn emit_lua_floor_div(b: &mut FunctionBuilder<'_>, lv: Value, rv: Value) -> Value {
    let is_zero = b.ins().icmp_imm_s(IntCC::Equal, rv, 0);
    let is_neg_one = b.ins().icmp_imm_s(IntCC::Equal, rv, -1);
    let special = b.ins().bor(is_zero, is_neg_one);
    let one = b.ins().iconst(types::I64, 1);
    let safe_r = b.ins().select(special, one, rv);

    let q = b.ins().sdiv(lv, safe_r);
    let rem = b.ins().srem(lv, safe_r);
    let rem_nz = b.ins().icmp_imm_s(IntCC::NotEqual, rem, 0);
    let xor_signs = b.ins().bxor(lv, safe_r);
    let opp_signs = b.ins().icmp_imm_s(IntCC::SignedLessThan, xor_signs, 0);
    let need_floor = b.ins().band(rem_nz, opp_signs);
    let q_minus_1 = b.ins().iadd_imm_s(q, -1);
    let floored = b.ins().select(need_floor, q_minus_1, q);

    let neg_lv = b.ins().ineg(lv);
    let zero = b.ins().iconst(types::I64, 0);
    let with_neg1 = b.ins().select(is_neg_one, neg_lv, floored);
    b.ins().select(is_zero, zero, with_neg1)
}

fn emit_lua_shift(b: &mut FunctionBuilder<'_>, lv: Value, rv: Value, is_left: bool) -> Value {
    let is_neg = b.ins().icmp_imm_s(IntCC::SignedLessThan, rv, 0);
    let neg_rv = b.ins().ineg(rv);
    let abs_rv = b.ins().select(is_neg, neg_rv, rv);
    let in_range = b.ins().icmp_imm_s(IntCC::UnsignedLessThan, abs_rv, 64);
    let shl_val = b.ins().ishl(lv, abs_rv);
    let shr_val = b.ins().ushr(lv, abs_rv);
    let dir_val = if is_left {
        b.ins().select(is_neg, shr_val, shl_val)
    } else {
        b.ins().select(is_neg, shl_val, shr_val)
    };
    let zero = b.ins().iconst(types::I64, 0);
    b.ins().select(in_range, dir_val, zero)
}

mod ext_stmts;
pub(super) use self::ext_stmts::lower_ext_dyn_stmt;
