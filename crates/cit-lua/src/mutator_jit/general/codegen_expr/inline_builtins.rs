//! Inline Cranelift emitters for `#x`, `string.{len,byte}`, `luafl.{u16,u32}_{le,be}`,
//! `math.{min,max,abs,floor,ceil,tointeger,ult}`, `tonumber`, `bit32.*`, and `type(x) == "lit"`.

use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{types, BlockArg, InstBuilder, MemFlagsData, Value};
use cranelift_frontend::FunctionBuilder;

use super::super::codegen::{
    check_abort_status, emit_bool_from_i8, emit_call_ret, emit_clear_multi_rets_flag,
    emit_fits_int48, emit_is_int48, emit_tag_int48, emit_tag_nonneg_int48, emit_unbox_int48,
    emit_zero_multi_rets_flag, lower_expr, GenClifState,
};
use super::super::fast_types::{
    JitStrDesc, JitTableFast, BOOL_TAG_HI_S, BOXED_INT_TAG_HI_S, CLOSURE_TAG_HI_S, ENV_DIRTY_BASE,
    ENV_DIRTY_BIT32, ENV_DIRTY_MATH, ENV_DIRTY_STRING, STR_TAG_HI_S, TABLE_TAG_HI_S,
    TBL_FLAG_DENSE_BORDER, THREAD_TAG_HI_S, USERDATA_TAG_HI_S,
};
use super::super::runtime::jit_gen_unary;
use super::super::runtime_builtins::{jit_gen_builtin_call_reg, GeneralBuiltin};
use super::super::{
    encode_inline_int, GeneralExpr, DYN_NIL, INT48_PAYLOAD_MASK, INT48_PREFIX_VAL, NAN_TAG_START,
};
use crate::jit::mutator_jit::{JitMutatorContext, JitMutatorError};

/// IEEE-754 mask clearing the sign bit (`abs` on binary64 bit patterns).
const F64_ABS_MASK: i64 = 0x7FFF_FFFF_FFFF_FFFF_u64 as i64;

#[inline]
fn emit_unboxed_int_check(b: &mut FunctionBuilder<'_>, v: Value) -> Value {
    emit_is_int48(b, v)
}

#[inline]
pub(in super::super) fn emit_env_clean_i8(
    b: &mut FunctionBuilder<'_>,
    st: &GenClifState<'_>,
    bit: u32,
) -> Value {
    let mask = b.ins().uload32(
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::ENV_DIRTY_MASK_OFFSET,
    );
    let masked = b.ins().band_imm_u(mask, i64::from(bit));
    let env_ok = b.ins().icmp_imm_s(IntCC::Equal, masked, 0);
    let hm = b.ins().uload8(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::HOOK_MASK_OFFSET,
    );
    let no_hk = b.ins().icmp_imm_s(IntCC::Equal, hm, 0);
    b.ins().band(env_ok, no_hk)
}

#[inline]
fn emit_slow_builtin_reg(
    b: &mut FunctionBuilder<'_>,
    st: &GenClifState<'_>,
    builtin: GeneralBuiltin,
    args: &[Value],
) -> Value {
    let nil = b.ins().iconst(types::I64, DYN_NIL as i64);
    let a0 = args.first().copied().unwrap_or(nil);
    let a1 = args.get(1).copied().unwrap_or(nil);
    let a2 = args.get(2).copied().unwrap_or(nil);
    let a3 = args.get(3).copied().unwrap_or(nil);
    let packed = ((args.len() as i64) << 32) | (builtin as u32 as i64);
    let p_arg = b.ins().iconst(types::I64, packed);
    let res = emit_call_ret(
        b,
        st.call_conv,
        jit_gen_builtin_call_reg as *const () as usize,
        &[st.ctx_ptr, p_arg, a0, a1, a2, a3],
    );
    check_abort_status(b, st);
    res
}

/// Emit inline unary `#v` (`KIND_STR` descriptor length + `TBL_FLAG_DENSE_BORDER` table length)
/// with slow fallback to `jit_gen_unary(ctx, 2, v)`.
pub(super) fn emit_inline_len(
    b: &mut FunctionBuilder<'_>,
    st: &GenClifState<'_>,
    v: Value,
) -> Value {
    let tag_hi = b.ins().sshr_imm_u(v, 32);
    let id = b.ins().band_imm_u(v, 0xFFFF_FFFF);
    let is_str = b.ins().icmp_imm_s(IntCC::Equal, tag_hi, STR_TAG_HI_S);
    let slen_cap = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::STRINGS_LEN_OFFSET,
    );
    let sid_ok = b.ins().icmp(IntCC::UnsignedLessThan, id, slen_cap);
    let str_ok = b.ins().band(is_str, sid_ok);
    let (str_ld_b, chk_tbl_b, tbl_ld_b, slow_b, merge_b) =
        (b.create_block(), b.create_block(), b.create_block(), b.create_block(), b.create_block());
    b.append_block_param(merge_b, types::I64);
    b.ins().brif(str_ok, str_ld_b, &[], chk_tbl_b, &[]);

    b.switch_to_block(str_ld_b);
    let sbase = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::STRINGS_PTR_OFFSET,
    );
    let tmp_1 = b.ins().ishl_imm_u(id, JitStrDesc::SIZE_SHIFT);
    let sdesc = b.ins().iadd(sbase, tmp_1);
    let slen = b.ins().load(types::I64, MemFlagsData::trusted(), sdesc, JitStrDesc::LEN_OFFSET);
    let slen_dyn = emit_tag_nonneg_int48(b, slen);
    b.ins().jump(merge_b, &[BlockArg::Value(slen_dyn)]);

    b.switch_to_block(chk_tbl_b);
    let is_tbl = b.ins().icmp_imm_s(IntCC::Equal, tag_hi, TABLE_TAG_HI_S);
    let tlen_cap = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::TABLES_LEN_OFFSET,
    );
    let tid_ok = b.ins().icmp(IntCC::UnsignedLessThan, id, tlen_cap);
    let tbl_ok = b.ins().band(is_tbl, tid_ok);
    b.ins().brif(tbl_ok, tbl_ld_b, &[], slow_b, &[]);

    b.switch_to_block(tbl_ld_b);
    let tbase = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::TABLES_PTR_OFFSET,
    );
    let tmp_2 = b.ins().ishl_imm_u(id, JitTableFast::SIZE_SHIFT);
    let hdr = b.ins().iadd(tbase, tmp_2);
    let flags = b.ins().uload32(MemFlagsData::trusted(), hdr, JitTableFast::FLAGS_OFFSET);
    let dense_bit = b.ins().band_imm_u(flags, i64::from(TBL_FLAG_DENSE_BORDER));
    let is_dense = b.ins().icmp_imm_s(IntCC::NotEqual, dense_bit, 0);
    let tlen = b.ins().uload32(MemFlagsData::trusted(), hdr, JitTableFast::ARRAY_DENSE_LEN_OFFSET);
    let tlen_dyn = emit_tag_nonneg_int48(b, tlen);
    b.ins().brif(is_dense, merge_b, &[BlockArg::Value(tlen_dyn)], slow_b, &[]);

    b.switch_to_block(slow_b);
    st.flush_pending_diag(b);
    let c_arg = b.ins().iconst(types::I64, 2);
    let slow_res = emit_call_ret(
        b,
        st.call_conv,
        jit_gen_unary as *const () as usize,
        &[st.ctx_ptr, c_arg, v],
    );
    check_abort_status(b, st);
    b.ins().jump(merge_b, &[BlockArg::Value(slow_res)]);

    b.switch_to_block(merge_b);
    b.block_params(merge_b)[0]
}

/// Emit inline unary `-v` (1-insn float sign flip or `int48` negate) or `~v` (1-insn `int48` not).
pub(super) fn emit_inline_neg_or_bnot(
    b: &mut FunctionBuilder<'_>,
    st: &GenClifState<'_>,
    v: Value,
    is_neg: bool,
) -> Value {
    let (slow_b, merge_b) = (b.create_block(), b.create_block());
    b.append_block_param(merge_b, types::I64);
    if is_neg {
        let int_chk_b = b.create_block();
        let nan_tag = b.ins().iconst(types::I64, NAN_TAG_START as i64);
        let is_flt = b.ins().icmp(IntCC::UnsignedLessThan, v, nan_tag);
        let sign_bit = b.ins().iconst(types::I64, i64::MIN);
        let flt_neg = b.ins().bxor(v, sign_bit);
        b.ins().brif(is_flt, merge_b, &[BlockArg::Value(flt_neg)], int_chk_b, &[]);

        b.switch_to_block(int_chk_b);
        let in_ok = emit_is_int48(b, v);
        let raw = emit_unbox_int48(b, v);
        let neg = b.ins().ineg(raw);
        let out_ok = emit_fits_int48(b, neg);
        let fast = b.ins().band(in_ok, out_ok);
        let tagged = emit_tag_int48(b, neg);
        b.ins().brif(fast, merge_b, &[BlockArg::Value(tagged)], slow_b, &[]);
    } else {
        let in_ok = emit_is_int48(b, v);
        let payload_mask = b.ins().iconst(types::I64, INT48_PAYLOAD_MASK as i64);
        let fast_val = b.ins().bxor(v, payload_mask);
        b.ins().brif(in_ok, merge_b, &[BlockArg::Value(fast_val)], slow_b, &[]);
    }

    b.switch_to_block(slow_b);
    st.flush_pending_diag(b);
    let c_arg = b.ins().iconst(types::I64, i64::from(!is_neg));
    let slow_res = emit_call_ret(
        b,
        st.call_conv,
        jit_gen_unary as *const () as usize,
        &[st.ctx_ptr, c_arg, v],
    );
    check_abort_status(b, st);
    b.ins().jump(merge_b, &[BlockArg::Value(slow_res)]);

    b.switch_to_block(merge_b);
    b.block_params(merge_b)[0]
}

/// Try to emit a zero-call inline fast path for string, endian-read, math, and bit32 builtins.
pub(super) fn try_emit_inline_fast_builtin(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    builtin: GeneralBuiltin,
    args: &[GeneralExpr],
) -> Result<Option<Value>, JitMutatorError> {
    if let Some(v) = super::super::codegen_ops::try_emit_inline_prng_builtin(b, st, builtin, args)?
    {
        emit_clear_multi_rets_flag(b, st);
        return Ok(Some(v));
    }
    match (builtin, args.len()) {
        (GeneralBuiltin::StringLen, 1) => Ok(Some(emit_inline_str_len(b, st, &args[0])?)),
        (GeneralBuiltin::StringByte, 1 | 2) => Ok(Some(emit_inline_str_byte(b, st, args)?)),
        (GeneralBuiltin::LuaflU16Le, 2) => {
            Ok(Some(emit_inline_endian_read(b, st, builtin, args, 2, false)?))
        }
        (GeneralBuiltin::LuaflU16Be, 2) => {
            Ok(Some(emit_inline_endian_read(b, st, builtin, args, 2, true)?))
        }
        (GeneralBuiltin::LuaflU32Le, 2) => {
            Ok(Some(emit_inline_endian_read(b, st, builtin, args, 4, false)?))
        }
        (GeneralBuiltin::LuaflU32Be, 2) => {
            Ok(Some(emit_inline_endian_read(b, st, builtin, args, 4, true)?))
        }
        (GeneralBuiltin::MathSqrt, 1) => Ok(Some(emit_inline_math_sqrt(b, st, &args[0])?)),
        (GeneralBuiltin::MathAbs, 1) => Ok(Some(emit_inline_math_abs(b, st, &args[0])?)),
        (
            GeneralBuiltin::MathFloor
            | GeneralBuiltin::MathCeil
            | GeneralBuiltin::MathTointeger
            | GeneralBuiltin::Tonumber
            | GeneralBuiltin::Bit32Bnot
            | GeneralBuiltin::Bit32Band
            | GeneralBuiltin::Bit32Bor
            | GeneralBuiltin::Bit32Bxor,
            1,
        ) => Ok(Some(emit_inline_unary_math_bit(b, st, builtin, &args[0])?)),
        (
            GeneralBuiltin::MathMin
            | GeneralBuiltin::MathMax
            | GeneralBuiltin::MathUlt
            | GeneralBuiltin::Bit32Band
            | GeneralBuiltin::Bit32Bor
            | GeneralBuiltin::Bit32Bxor
            | GeneralBuiltin::Bit32Lshift
            | GeneralBuiltin::Bit32Rshift
            | GeneralBuiltin::Bit32Arshift,
            2,
        ) => Ok(Some(emit_inline_binary_math_bit(b, st, builtin, &args[0], &args[1])?)),
        _ => Ok(None),
    }
}

fn emit_inline_str_len(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    arg0: &GeneralExpr,
) -> Result<Value, JitMutatorError> {
    let s = lower_expr(b, st, arg0)?;
    let tag_hi = b.ins().sshr_imm_u(s, 32);
    let sid = b.ins().band_imm_u(s, 0xFFFF_FFFF);
    let is_str = b.ins().icmp_imm_s(IntCC::Equal, tag_hi, STR_TAG_HI_S);
    let clean = emit_env_clean_i8(b, st, ENV_DIRTY_STRING);
    let fast_str = b.ins().band(is_str, clean);
    let (chk_b, hit_b, slow_b, merge_b) =
        (b.create_block(), b.create_block(), b.create_block(), b.create_block());
    b.append_block_param(merge_b, types::I64);
    b.ins().brif(fast_str, chk_b, &[], slow_b, &[]);

    b.switch_to_block(chk_b);
    let cap = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::STRINGS_LEN_OFFSET,
    );
    let ok = b.ins().icmp(IntCC::UnsignedLessThan, sid, cap);
    b.ins().brif(ok, hit_b, &[], slow_b, &[]);

    b.switch_to_block(hit_b);
    emit_clear_multi_rets_flag(b, st);
    let sbase = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::STRINGS_PTR_OFFSET,
    );
    let tmp_3 = b.ins().ishl_imm_u(sid, JitStrDesc::SIZE_SHIFT);
    let desc = b.ins().iadd(sbase, tmp_3);
    let slen = b.ins().load(types::I64, MemFlagsData::trusted(), desc, JitStrDesc::LEN_OFFSET);
    let slen_dyn = emit_tag_nonneg_int48(b, slen);
    b.ins().jump(merge_b, &[BlockArg::Value(slen_dyn)]);

    b.switch_to_block(slow_b);
    let r = emit_slow_builtin_reg(b, st, GeneralBuiltin::StringLen, &[s]);
    b.ins().jump(merge_b, &[BlockArg::Value(r)]);

    b.switch_to_block(merge_b);
    Ok(b.block_params(merge_b)[0])
}

fn emit_inline_str_byte(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    args: &[GeneralExpr],
) -> Result<Value, JitMutatorError> {
    let (s, i_opt) = if args.len() == 2 {
        let (sv, iv) =
            super::super::codegen::vm_link::lower_expr_pair_rooted(b, st, &args[0], &args[1])?;
        (sv, Some(iv))
    } else {
        (lower_expr(b, st, &args[0])?, None)
    };
    let idx0 = match i_opt {
        Some(iv) => {
            let one_dyn = b.ins().iconst(types::I64, encode_inline_int(1) as i64);
            b.ins().isub(iv, one_dyn)
        }
        None => b.ins().iconst(types::I64, 0),
    };
    let tag_hi = b.ins().sshr_imm_u(s, 32);
    let sid = b.ins().band_imm_u(s, 0xFFFF_FFFF);
    let is_str = b.ins().icmp_imm_s(IntCC::Equal, tag_hi, STR_TAG_HI_S);
    let clean = emit_env_clean_i8(b, st, ENV_DIRTY_STRING);
    let fast_str = b.ins().band(is_str, clean);
    let (chk_b, desc_b, load_b, oob_chk_b, slow_b, merge_b) = (
        b.create_block(),
        b.create_block(),
        b.create_block(),
        b.create_block(),
        b.create_block(),
        b.create_block(),
    );
    b.append_block_param(merge_b, types::I64);
    b.ins().brif(fast_str, chk_b, &[], slow_b, &[]);

    b.switch_to_block(chk_b);
    let cap = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::STRINGS_LEN_OFFSET,
    );
    let ok = b.ins().icmp(IntCC::UnsignedLessThan, sid, cap);
    b.ins().brif(ok, desc_b, &[], slow_b, &[]);

    b.switch_to_block(desc_b);
    let sbase = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::STRINGS_PTR_OFFSET,
    );
    let tmp_4 = b.ins().ishl_imm_u(sid, JitStrDesc::SIZE_SHIFT);
    let desc = b.ins().iadd(sbase, tmp_4);
    let slen = b.ins().load(types::I64, MemFlagsData::trusted(), desc, JitStrDesc::LEN_OFFSET);
    let in_b = b.ins().icmp(IntCC::UnsignedLessThan, idx0, slen);
    b.ins().brif(in_b, load_b, &[], oob_chk_b, &[]);

    b.switch_to_block(load_b);
    emit_clear_multi_rets_flag(b, st);
    let sptr = b.ins().load(types::I64, MemFlagsData::trusted(), desc, JitStrDesc::PTR_OFFSET);
    let bptr = b.ins().iadd(sptr, idx0);
    let byte_v = b.ins().uload8(types::I64, MemFlagsData::new().with_notrap(), bptr, 0);
    let byte_dyn = emit_tag_nonneg_int48(b, byte_v);
    b.ins().jump(merge_b, &[BlockArg::Value(byte_dyn)]);

    b.switch_to_block(oob_chk_b);
    let tmp_5 = b.ins().ushr_imm_u(idx0, 46);
    let pos_oob = b.ins().icmp_imm_s(IntCC::Equal, tmp_5, 0);
    let nil_b = b.create_block();
    b.ins().brif(pos_oob, nil_b, &[], slow_b, &[]);

    b.switch_to_block(nil_b);
    emit_zero_multi_rets_flag(b, st);
    let nil = b.ins().iconst(types::I64, DYN_NIL as i64);
    b.ins().jump(merge_b, &[BlockArg::Value(nil)]);

    b.switch_to_block(slow_b);
    let r = match i_opt {
        Some(iv) => emit_slow_builtin_reg(b, st, GeneralBuiltin::StringByte, &[s, iv]),
        None => emit_slow_builtin_reg(b, st, GeneralBuiltin::StringByte, &[s]),
    };
    b.ins().jump(merge_b, &[BlockArg::Value(r)]);

    b.switch_to_block(merge_b);
    Ok(b.block_params(merge_b)[0])
}

#[derive(Clone, Copy)]
enum EndianIdx {
    Const(i64),
    Dyn(Value),
}

fn emit_endian_load(
    b: &mut FunctionBuilder<'_>,
    addr: Value,
    off_imm: i32,
    width: i64,
    big_endian: bool,
) -> Value {
    let mflags = MemFlagsData::new().with_notrap();
    let need_swap = big_endian == cfg!(target_endian = "little");
    if width == 2 {
        if need_swap {
            let raw16 = b.ins().load(types::I16, mflags, addr, off_imm);
            let swapped = b.ins().bswap(raw16);
            b.ins().uextend(types::I64, swapped)
        } else {
            b.ins().uload16(types::I64, mflags, addr, off_imm)
        }
    } else if need_swap {
        let raw32 = b.ins().load(types::I32, mflags, addr, off_imm);
        let swapped = b.ins().bswap(raw32);
        b.ins().uextend(types::I64, swapped)
    } else {
        b.ins().uload32(mflags, addr, off_imm)
    }
}

fn emit_inline_endian_read(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    builtin: GeneralBuiltin,
    args: &[GeneralExpr],
    width: i64,
    big_endian: bool,
) -> Result<Value, JitMutatorError> {
    let (s, iv) =
        super::super::codegen::vm_link::lower_expr_pair_rooted(b, st, &args[0], &args[1])?;
    let tag_hi = b.ins().sshr_imm_u(s, 32);
    let sid = b.ins().band_imm_u(s, 0xFFFF_FFFF);
    let is_str = b.ins().icmp_imm_s(IntCC::Equal, tag_hi, STR_TAG_HI_S);
    let const_idx0 = match args[1] {
        GeneralExpr::Int(c) if c >= 1 && (c as u64) <= (1u64 << 45) => Some(c - 1),
        _ => None,
    };
    let (endian_idx, pre_ok) = match const_idx0 {
        Some(c0) => (EndianIdx::Const(c0), is_str),
        None => {
            let one_dyn = b.ins().iconst(types::I64, encode_inline_int(1) as i64);
            let idx0 = b.ins().isub(iv, one_dyn);
            let tmp_6 = b.ins().ushr_imm_u(idx0, 45);
            let idx_nonneg = b.ins().icmp_imm_s(IntCC::Equal, tmp_6, 0);
            (EndianIdx::Dyn(idx0), b.ins().band(is_str, idx_nonneg))
        }
    };

    let (chk_b, desc_b, load_b, nil_b, slow_b, merge_b) = (
        b.create_block(),
        b.create_block(),
        b.create_block(),
        b.create_block(),
        b.create_block(),
        b.create_block(),
    );
    b.append_block_param(merge_b, types::I64);
    b.ins().brif(pre_ok, chk_b, &[], slow_b, &[]);

    b.switch_to_block(chk_b);
    let cap = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::STRINGS_LEN_OFFSET,
    );
    let sid_ok = b.ins().icmp(IntCC::UnsignedLessThan, sid, cap);
    b.ins().brif(sid_ok, desc_b, &[], slow_b, &[]);

    b.switch_to_block(desc_b);
    let sbase = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::STRINGS_PTR_OFFSET,
    );
    let tmp_7 = b.ins().ishl_imm_u(sid, JitStrDesc::SIZE_SHIFT);
    let desc = b.ins().iadd(sbase, tmp_7);
    let slen = b.ins().load(types::I64, MemFlagsData::trusted(), desc, JitStrDesc::LEN_OFFSET);
    let in_b = match endian_idx {
        EndianIdx::Const(c0) => {
            b.ins().icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, slen, c0 + width)
        }
        EndianIdx::Dyn(idx0) => {
            let end = b.ins().iadd_imm_s(idx0, width);
            b.ins().icmp(IntCC::UnsignedLessThanOrEqual, end, slen)
        }
    };
    b.ins().brif(in_b, load_b, &[], nil_b, &[]);

    b.switch_to_block(load_b);
    emit_clear_multi_rets_flag(b, st);
    let sptr = b.ins().load(types::I64, MemFlagsData::trusted(), desc, JitStrDesc::PTR_OFFSET);
    let (addr, off_imm) = match endian_idx {
        EndianIdx::Const(c0) => match i32::try_from(c0) {
            Ok(imm) => (sptr, imm),
            Err(_) => {
                let idx_v = b.ins().iconst(types::I64, c0);
                (b.ins().iadd(sptr, idx_v), 0)
            }
        },
        EndianIdx::Dyn(idx0) => (b.ins().iadd(sptr, idx0), 0),
    };
    let val = emit_endian_load(b, addr, off_imm, width, big_endian);
    let val_dyn = emit_tag_nonneg_int48(b, val);
    b.ins().jump(merge_b, &[BlockArg::Value(val_dyn)]);

    b.switch_to_block(nil_b);
    emit_clear_multi_rets_flag(b, st);
    let nil = b.ins().iconst(types::I64, DYN_NIL as i64);
    b.ins().jump(merge_b, &[BlockArg::Value(nil)]);

    b.switch_to_block(slow_b);
    let r = emit_slow_builtin_reg(b, st, builtin, &[s, iv]);
    b.ins().jump(merge_b, &[BlockArg::Value(r)]);

    b.switch_to_block(merge_b);
    Ok(b.block_params(merge_b)[0])
}

fn emit_inline_math_sqrt(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    arg0: &GeneralExpr,
) -> Result<Value, JitMutatorError> {
    let x = lower_expr(b, st, arg0)?;
    let clean = emit_env_clean_i8(b, st, ENV_DIRTY_MATH);
    let (flt_chk_b, flt_b, int_chk_b, int_b, slow_b, merge_b) = (
        b.create_block(),
        b.create_block(),
        b.create_block(),
        b.create_block(),
        b.create_block(),
        b.create_block(),
    );
    b.append_block_param(merge_b, types::I64);
    b.ins().brif(clean, flt_chk_b, &[], slow_b, &[]);

    b.switch_to_block(flt_chk_b);
    let nan_tag = b.ins().iconst(types::I64, NAN_TAG_START as i64);
    let is_flt = b.ins().icmp(IntCC::UnsignedLessThan, x, nan_tag);
    b.ins().brif(is_flt, flt_b, &[], int_chk_b, &[]);

    b.switch_to_block(flt_b);
    emit_clear_multi_rets_flag(b, st);
    let xf = b.ins().bitcast(types::F64, MemFlagsData::new(), x);
    let rf = b.ins().sqrt(xf);
    let rb = super::super::codegen::float_ssa::emit_box_f64(b, rf);
    b.ins().jump(merge_b, &[BlockArg::Value(rb)]);

    b.switch_to_block(int_chk_b);
    let is_i48 = emit_is_int48(b, x);
    b.ins().brif(is_i48, int_b, &[], slow_b, &[]);

    b.switch_to_block(int_b);
    emit_clear_multi_rets_flag(b, st);
    let xi = emit_unbox_int48(b, x);
    let xif = b.ins().fcvt_from_sint(types::F64, xi);
    let rif = b.ins().sqrt(xif);
    let rib = super::super::codegen::float_ssa::emit_box_f64(b, rif);
    b.ins().jump(merge_b, &[BlockArg::Value(rib)]);

    b.switch_to_block(slow_b);
    let r = emit_slow_builtin_reg(b, st, GeneralBuiltin::MathSqrt, &[x]);
    b.ins().jump(merge_b, &[BlockArg::Value(r)]);

    b.switch_to_block(merge_b);
    Ok(b.block_params(merge_b)[0])
}

fn emit_inline_math_abs(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    arg0: &GeneralExpr,
) -> Result<Value, JitMutatorError> {
    let x = lower_expr(b, st, arg0)?;
    let clean = emit_env_clean_i8(b, st, ENV_DIRTY_MATH);
    let (flt_chk_b, flt_b, int_chk_b, hit_b, slow_b, merge_b) = (
        b.create_block(),
        b.create_block(),
        b.create_block(),
        b.create_block(),
        b.create_block(),
        b.create_block(),
    );
    b.append_block_param(hit_b, types::I64);
    b.append_block_param(merge_b, types::I64);
    b.ins().brif(clean, flt_chk_b, &[], slow_b, &[]);

    b.switch_to_block(flt_chk_b);
    let nan_tag = b.ins().iconst(types::I64, NAN_TAG_START as i64);
    let is_flt = b.ins().icmp(IntCC::UnsignedLessThan, x, nan_tag);
    b.ins().brif(is_flt, flt_b, &[], int_chk_b, &[]);

    b.switch_to_block(flt_b);
    let abs_mask = b.ins().iconst(types::I64, F64_ABS_MASK);
    let abs_f = b.ins().band(x, abs_mask);
    b.ins().jump(hit_b, &[BlockArg::Value(abs_f)]);

    b.switch_to_block(int_chk_b);
    let is_int = emit_is_int48(b, x);
    let raw = emit_unbox_int48(b, x);
    let neg = b.ins().ineg(raw);
    let lt0 = b.ins().icmp_imm_s(IntCC::SignedLessThan, raw, 0);
    let av = b.ins().select(lt0, neg, raw);
    let out_ok = emit_fits_int48(b, av);
    let ok = b.ins().band(is_int, out_ok);
    let tagged = emit_tag_nonneg_int48(b, av);
    b.ins().brif(ok, hit_b, &[BlockArg::Value(tagged)], slow_b, &[]);

    b.switch_to_block(hit_b);
    let fv = b.block_params(hit_b)[0];
    emit_clear_multi_rets_flag(b, st);
    b.ins().jump(merge_b, &[BlockArg::Value(fv)]);

    b.switch_to_block(slow_b);
    let r = emit_slow_builtin_reg(b, st, GeneralBuiltin::MathAbs, &[x]);
    b.ins().jump(merge_b, &[BlockArg::Value(r)]);

    b.switch_to_block(merge_b);
    Ok(b.block_params(merge_b)[0])
}

fn emit_inline_unary_math_bit(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    builtin: GeneralBuiltin,
    arg0: &GeneralExpr,
) -> Result<Value, JitMutatorError> {
    let x = lower_expr(b, st, arg0)?;
    let is_int = emit_unboxed_int_check(b, x);
    let (fast_ok, fast_val) = match builtin {
        GeneralBuiltin::Tonumber => {
            let nan_tag = b.ins().iconst(types::I64, NAN_TAG_START as i64);
            let is_flt = b.ins().icmp(IntCC::UnsignedLessThan, x, nan_tag);
            (b.ins().bor(is_int, is_flt), x)
        }
        GeneralBuiltin::Bit32Bnot => {
            let inv = b.ins().bnot(x);
            let u32_v = b.ins().band_imm_u(inv, 0xFFFF_FFFF);
            (is_int, emit_tag_nonneg_int48(b, u32_v))
        }
        GeneralBuiltin::Bit32Band | GeneralBuiltin::Bit32Bor | GeneralBuiltin::Bit32Bxor => {
            let u32_v = b.ins().band_imm_u(x, 0xFFFF_FFFF);
            (is_int, emit_tag_nonneg_int48(b, u32_v))
        }
        _ => (is_int, x),
    };
    let env_bit = match builtin {
        GeneralBuiltin::Tonumber => ENV_DIRTY_BASE,
        GeneralBuiltin::Bit32Bnot
        | GeneralBuiltin::Bit32Band
        | GeneralBuiltin::Bit32Bor
        | GeneralBuiltin::Bit32Bxor => ENV_DIRTY_BIT32,
        _ => ENV_DIRTY_MATH,
    };
    let clean = emit_env_clean_i8(b, st, env_bit);
    let fast_ok = b.ins().band(fast_ok, clean);
    let (hit_b, slow_b, merge_b) = (b.create_block(), b.create_block(), b.create_block());
    b.append_block_param(merge_b, types::I64);
    b.ins().brif(fast_ok, hit_b, &[], slow_b, &[]);

    b.switch_to_block(hit_b);
    emit_clear_multi_rets_flag(b, st);
    b.ins().jump(merge_b, &[BlockArg::Value(fast_val)]);

    b.switch_to_block(slow_b);
    let r = emit_slow_builtin_reg(b, st, builtin, &[x]);
    b.ins().jump(merge_b, &[BlockArg::Value(r)]);

    b.switch_to_block(merge_b);
    Ok(b.block_params(merge_b)[0])
}

fn emit_inline_minmax_float(
    b: &mut FunctionBuilder<'_>,
    st: &GenClifState<'_>,
    builtin: GeneralBuiltin,
    (a, d): (Value, Value),
    (fchk, fb, slow_b, merge_b): (
        cranelift_codegen::ir::Block,
        cranelift_codegen::ir::Block,
        cranelift_codegen::ir::Block,
        cranelift_codegen::ir::Block,
    ),
) {
    b.switch_to_block(fchk);
    let nan_tag = b.ins().iconst(types::I64, NAN_TAG_START as i64);
    let af = b.ins().icmp(IntCC::UnsignedLessThan, a, nan_tag);
    let df = b.ins().icmp(IntCC::UnsignedLessThan, d, nan_tag);
    let both_f = b.ins().band(af, df);
    b.ins().brif(both_f, fb, &[], slow_b, &[]);

    b.switch_to_block(fb);
    emit_clear_multi_rets_flag(b, st);
    let a_f64 = b.ins().bitcast(types::F64, MemFlagsData::new(), a);
    let d_f64 = b.ins().bitcast(types::F64, MemFlagsData::new(), d);
    let cc =
        if builtin == GeneralBuiltin::MathMin { FloatCC::LessThan } else { FloatCC::GreaterThan };
    let pick_d = b.ins().fcmp(cc, d_f64, a_f64);
    let res_f = b.ins().select(pick_d, d, a);
    b.ins().jump(merge_b, &[BlockArg::Value(res_f)]);
}

fn emit_binary_math_bit_fast_val(
    b: &mut FunctionBuilder<'_>,
    builtin: GeneralBuiltin,
    (a, d, d_raw, prefix): (Value, Value, Value, Value),
) -> Value {
    match builtin {
        GeneralBuiltin::MathMin => {
            let (ai, di) = (emit_unbox_int48(b, a), emit_unbox_int48(b, d));
            let lt = b.ins().icmp(IntCC::SignedLessThan, di, ai);
            b.ins().select(lt, d, a)
        }
        GeneralBuiltin::MathMax => {
            let (ai, di) = (emit_unbox_int48(b, a), emit_unbox_int48(b, d));
            let gt = b.ins().icmp(IntCC::SignedGreaterThan, di, ai);
            b.ins().select(gt, d, a)
        }
        GeneralBuiltin::MathUlt => {
            let (ai, di) = (emit_unbox_int48(b, a), emit_unbox_int48(b, d));
            let lt = b.ins().icmp(IntCC::UnsignedLessThan, ai, di);
            emit_bool_from_i8(b, lt)
        }
        GeneralBuiltin::Bit32Band => {
            let raw = b.ins().band(a, d);
            let u32_v = b.ins().band_imm_u(raw, 0xFFFF_FFFF);
            b.ins().bor(u32_v, prefix)
        }
        GeneralBuiltin::Bit32Bor => {
            let raw = b.ins().bor(a, d);
            let u32_v = b.ins().band_imm_u(raw, 0xFFFF_FFFF);
            b.ins().bor(u32_v, prefix)
        }
        GeneralBuiltin::Bit32Bxor => {
            let raw = b.ins().bxor(a, d);
            let u32_v = b.ins().band_imm_u(raw, 0xFFFF_FFFF);
            b.ins().bor(u32_v, prefix)
        }
        GeneralBuiltin::Bit32Lshift => {
            let a_u32 = b.ins().band_imm_u(a, 0xFFFF_FFFF);
            let sh = b.ins().ishl(a_u32, d_raw);
            let u32_v = b.ins().band_imm_u(sh, 0xFFFF_FFFF);
            b.ins().bor(u32_v, prefix)
        }
        GeneralBuiltin::Bit32Rshift => {
            let a_u32 = b.ins().band_imm_u(a, 0xFFFF_FFFF);
            let sh = b.ins().ushr(a_u32, d_raw);
            b.ins().bor(sh, prefix)
        }
        _ => {
            let a32 = b.ins().ireduce(types::I32, a);
            let s32 = b.ins().sshr(a32, d_raw);
            let u32_v = b.ins().uextend(types::I64, s32);
            b.ins().bor(u32_v, prefix)
        }
    }
}

fn emit_inline_binary_math_bit(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    builtin: GeneralBuiltin,
    arg0: &GeneralExpr,
    arg1: &GeneralExpr,
) -> Result<Value, JitMutatorError> {
    let (a, d) = super::super::codegen::vm_link::lower_expr_pair_rooted(b, st, arg0, arg1)?;
    let a_int = emit_unboxed_int_check(b, a);
    let is_shift = matches!(
        builtin,
        GeneralBuiltin::Bit32Lshift | GeneralBuiltin::Bit32Rshift | GeneralBuiltin::Bit32Arshift
    );
    let prefix = b.ins().iconst(types::I64, INT48_PREFIX_VAL as i64);
    let d_raw = b.ins().isub(d, prefix);
    let d_ok = if is_shift {
        b.ins().icmp_imm_s(IntCC::UnsignedLessThan, d_raw, 32)
    } else {
        emit_unboxed_int_check(b, d)
    };
    let env_bit = if matches!(
        builtin,
        GeneralBuiltin::MathMin | GeneralBuiltin::MathMax | GeneralBuiltin::MathUlt
    ) {
        ENV_DIRTY_MATH
    } else {
        ENV_DIRTY_BIT32
    };
    let clean = emit_env_clean_i8(b, st, env_bit);
    let fast_ok = b.ins().band(a_int, d_ok);
    let is_minmax = matches!(builtin, GeneralBuiltin::MathMin | GeneralBuiltin::MathMax);
    let (chk_b, hit_b, flt_chk_b, flt_b, slow_b, merge_b) = (
        b.create_block(),
        b.create_block(),
        is_minmax.then(|| b.create_block()),
        is_minmax.then(|| b.create_block()),
        b.create_block(),
        b.create_block(),
    );
    b.append_block_param(merge_b, types::I64);
    b.ins().brif(clean, chk_b, &[], slow_b, &[]);

    b.switch_to_block(chk_b);
    b.ins().brif(fast_ok, hit_b, &[], flt_chk_b.unwrap_or(slow_b), &[]);

    b.switch_to_block(hit_b);
    emit_clear_multi_rets_flag(b, st);
    let fv = emit_binary_math_bit_fast_val(b, builtin, (a, d, d_raw, prefix));
    b.ins().jump(merge_b, &[BlockArg::Value(fv)]);

    if let (Some(fchk), Some(fb)) = (flt_chk_b, flt_b) {
        emit_inline_minmax_float(b, st, builtin, (a, d), (fchk, fb, slow_b, merge_b));
    }

    b.switch_to_block(slow_b);
    let r = emit_slow_builtin_reg(b, st, builtin, &[a, d]);
    b.ins().jump(merge_b, &[BlockArg::Value(r)]);

    b.switch_to_block(merge_b);
    Ok(b.block_params(merge_b)[0])
}

fn match_type_cmp<'a>(
    lhs: &'a GeneralExpr,
    rhs: &'a GeneralExpr,
) -> Option<(GeneralBuiltin, &'a GeneralExpr, &'a GeneralExpr)> {
    for (call, other) in [(lhs, rhs), (rhs, lhs)] {
        if let GeneralExpr::BuiltinCall { name, args } = call {
            if args.len() == 1 {
                if let Some(bt @ (GeneralBuiltin::Type | GeneralBuiltin::MathType)) =
                    GeneralBuiltin::from_name(name)
                {
                    if matches!(other, GeneralExpr::ConstStr(_) | GeneralExpr::Nil) {
                        return Some((bt, &args[0], other));
                    }
                }
            }
        }
    }
    None
}

/// Try to emit a branchless zero-allocation tag test for `type(x) == "<lit>"` or `math.type(x) == ...`.
pub(super) fn try_emit_inline_type_cmp_i8(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    is_neq: bool,
    lhs: &GeneralExpr,
    rhs: &GeneralExpr,
) -> Result<Option<Value>, JitMutatorError> {
    let Some((bt, arg, lit)) = match_type_cmp(lhs, rhs) else {
        return Ok(None);
    };
    let lit_bytes: Option<Vec<u8>> = match lit {
        GeneralExpr::Nil => None,
        GeneralExpr::ConstStr(cid) => {
            let Some(consts) = st.inline_consts else {
                return Ok(None);
            };
            let Some(bytes) = consts.get(*cid as usize) else {
                return Ok(None);
            };
            Some(bytes.clone())
        }
        _ => return Ok(None),
    };
    let v = lower_expr(b, st, arg)?;
    let env_bit = if bt == GeneralBuiltin::Type { ENV_DIRTY_BASE } else { ENV_DIRTY_MATH };
    let clean = emit_env_clean_i8(b, st, env_bit);
    let (fast_b, slow_b, merge_b) = (b.create_block(), b.create_block(), b.create_block());
    b.append_block_param(merge_b, types::I8);
    b.ins().brif(clean, fast_b, &[], slow_b, &[]);

    b.switch_to_block(fast_b);
    let tag_hi = b.ins().sshr_imm_u(v, 32);
    let is_int = {
        let unb = emit_unboxed_int_check(b, v);
        let bxi = b.ins().icmp_imm_s(IntCC::Equal, tag_hi, BOXED_INT_TAG_HI_S);
        b.ins().bor(unb, bxi)
    };
    let is_flt = {
        let nan_tag = b.ins().iconst(types::I64, NAN_TAG_START as i64);
        b.ins().icmp(IntCC::UnsignedLessThan, v, nan_tag)
    };
    let eq_i8 = match (bt, lit_bytes.as_deref()) {
        (GeneralBuiltin::Type, Some(b"nil")) => {
            let nil = b.ins().iconst(types::I64, DYN_NIL as i64);
            b.ins().icmp(IntCC::Equal, v, nil)
        }
        (GeneralBuiltin::Type, Some(b"boolean")) => {
            b.ins().icmp_imm_s(IntCC::Equal, tag_hi, BOOL_TAG_HI_S)
        }
        (GeneralBuiltin::Type, Some(b"number")) => b.ins().bor(is_int, is_flt),
        (GeneralBuiltin::Type, Some(b"string")) => {
            b.ins().icmp_imm_s(IntCC::Equal, tag_hi, STR_TAG_HI_S)
        }
        (GeneralBuiltin::Type, Some(b"table")) => {
            b.ins().icmp_imm_s(IntCC::Equal, tag_hi, TABLE_TAG_HI_S)
        }
        (GeneralBuiltin::Type, Some(b"function")) => {
            b.ins().icmp_imm_s(IntCC::Equal, tag_hi, CLOSURE_TAG_HI_S)
        }
        (GeneralBuiltin::Type, Some(b"thread")) => {
            b.ins().icmp_imm_s(IntCC::Equal, tag_hi, THREAD_TAG_HI_S)
        }
        (GeneralBuiltin::Type, Some(b"userdata")) => {
            b.ins().icmp_imm_s(IntCC::Equal, tag_hi, USERDATA_TAG_HI_S)
        }
        (GeneralBuiltin::MathType, Some(b"integer")) => is_int,
        (GeneralBuiltin::MathType, Some(b"float")) => is_flt,
        (GeneralBuiltin::MathType, None) => {
            let is_num = b.ins().bor(is_int, is_flt);
            b.ins().icmp_imm_s(IntCC::Equal, is_num, 0)
        }
        _ => b.ins().iconst(types::I8, 0),
    };
    let fast_out = if is_neq { b.ins().icmp_imm_s(IntCC::Equal, eq_i8, 0) } else { eq_i8 };
    b.ins().jump(merge_b, &[BlockArg::Value(fast_out)]);

    b.switch_to_block(slow_b);
    let slow_res = emit_slow_builtin_reg(b, st, bt, &[v]);
    let lit_v = lower_expr(b, st, lit)?;
    let slow_out = super::super::codegen_ops::emit_inline_or_host_cmp_i8(
        b,
        st,
        slow_res,
        lit_v,
        i64::from(is_neq),
    );
    b.ins().jump(merge_b, &[BlockArg::Value(slow_out)]);

    b.switch_to_block(merge_b);
    Ok(Some(b.block_params(merge_b)[0]))
}
