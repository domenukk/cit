//! Unaliased `GetBuf` escape analysis and inline/in-place `AssignBuf` Cranelift lowering for [`super`].

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{types, BlockArg, InstBuilder, MemFlagsData, Value};
use cranelift_frontend::FunctionBuilder;

use super::super::codegen::{
    check_abort_status, emit_call_ret, emit_call_void, emit_is_int48, lower_expr, GenClifState,
};
use super::super::fast_types::STR_TAG_HI_S;
use super::super::runtime::jit_gen_set_buf;
use super::super::runtime_builtins::GeneralBuiltin;
use super::super::runtime_strings::{
    jit_gen_buf_patch_packed_inplace, jit_gen_buf_xor_u8_inplace, jit_gen_patch_packed_int_fast,
};
use super::super::{
    encode_inline_int, GeneralAssignTarget, GeneralExpr, GeneralFuncIr, GeneralStmt, DYN_NIL,
};
use crate::jit::mutator_jit::lua_parser::LuaTok;
use crate::jit::mutator_jit::{JitMutatorContext, JitMutatorError};

pub(super) fn match_packed_patch_call(expr: &GeneralExpr) -> Option<(u64, Option<&GeneralExpr>)> {
    let inner = match expr {
        GeneralExpr::SingleVal(e) => e.as_ref(),
        other => other,
    };
    let GeneralExpr::BuiltinCall { name, args } = inner else {
        return None;
    };
    if args.len() > 1 {
        return None;
    }
    let mode = match GeneralBuiltin::from_name(name)? {
        GeneralBuiltin::LuaflPackU16Be => 0,
        GeneralBuiltin::LuaflPackU16Le => 1,
        GeneralBuiltin::LuaflPackU32Be => 2,
        GeneralBuiltin::LuaflPackU32Le => 3,
        _ => return None,
    };
    Some((mode, args.first()))
}

pub(super) fn try_lower_fused_patch_packed(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    args: &[GeneralExpr],
) -> Result<Option<Value>, JitMutatorError> {
    if args.len() != 3 {
        return Ok(None);
    }
    let Some((mode, val_expr_opt)) = match_packed_patch_call(&args[2]) else {
        return Ok(None);
    };
    let (s_v, pos_v, val_v) = match val_expr_opt {
        Some(ve) => {
            let vs = super::super::codegen::vm_link::lower_expr_refs_rooted(
                b,
                st,
                &[&args[0], &args[1], ve],
            )?;
            (vs[0], vs[1], vs[2])
        }
        None => {
            let (sv, pv) =
                super::super::codegen::vm_link::lower_expr_pair_rooted(b, st, &args[0], &args[1])?;
            (sv, pv, b.ins().iconst(types::I64, DYN_NIL as i64))
        }
    };
    let mode_v = b.ins().iconst(types::I64, mode as i64);
    let res = emit_call_ret(
        b,
        st.call_conv,
        jit_gen_patch_packed_int_fast as *const () as usize,
        &[st.ctx_ptr, s_v, pos_v, val_v, mode_v],
    );
    check_abort_status(b, st);
    Ok(Some(res))
}

fn expr_reads_buf_without_escaping(expr: &GeneralExpr) -> bool {
    match expr {
        GeneralExpr::GetBuf => false,
        GeneralExpr::Unary { op: LuaTok::Hash, expr: inner }
            if matches!(inner.as_ref(), GeneralExpr::GetBuf) =>
        {
            true
        }
        GeneralExpr::SingleVal(inner) | GeneralExpr::Unary { expr: inner, .. } => {
            expr_reads_buf_without_escaping(inner)
        }
        GeneralExpr::Binary { lhs, rhs, .. } | GeneralExpr::TableGet { table: lhs, key: rhs } => {
            expr_reads_buf_without_escaping(lhs) && expr_reads_buf_without_escaping(rhs)
        }
        GeneralExpr::TableNew { array_items, map_items } => {
            array_items.iter().all(expr_reads_buf_without_escaping)
                && map_items.iter().all(|(k, v)| {
                    expr_reads_buf_without_escaping(k) && expr_reads_buf_without_escaping(v)
                })
        }
        GeneralExpr::Call { callee, args } => {
            expr_reads_buf_without_escaping(callee)
                && args.iter().all(expr_reads_buf_without_escaping)
        }
        GeneralExpr::BuiltinCall { name, args } => {
            if matches!(args.first(), Some(GeneralExpr::GetBuf))
                && matches!(
                    GeneralBuiltin::from_name(name),
                    Some(
                        GeneralBuiltin::StringLen
                            | GeneralBuiltin::StringByte
                            | GeneralBuiltin::LuaflU16Be
                            | GeneralBuiltin::LuaflU16Le
                            | GeneralBuiltin::LuaflU24Be
                            | GeneralBuiltin::LuaflU24Le
                            | GeneralBuiltin::LuaflU32Be
                            | GeneralBuiltin::LuaflU32Le
                            | GeneralBuiltin::LuaflU64Be
                            | GeneralBuiltin::LuaflU64Le
                            | GeneralBuiltin::LuaflU64Leb128
                            | GeneralBuiltin::LuaflBitRead
                            | GeneralBuiltin::LuaflCrc32
                            | GeneralBuiltin::LuaflAdler32
                    )
                )
            {
                return args[1..].iter().all(expr_reads_buf_without_escaping);
            }
            args.iter().all(expr_reads_buf_without_escaping)
        }
        _ => true,
    }
}

fn stmts_keep_buf_unaliased(stmts: &[GeneralStmt]) -> bool {
    stmts.iter().all(|stmt| match stmt {
        GeneralStmt::AssignBuf { expr } => match expr {
            GeneralExpr::BuiltinCall { name, args }
                if matches!(args.first(), Some(GeneralExpr::GetBuf)) =>
            {
                let tail_multi = args.last().is_some_and(|e| {
                    matches!(
                        e,
                        GeneralExpr::VarargFirst
                            | GeneralExpr::Call { .. }
                            | GeneralExpr::BuiltinCall { .. }
                    )
                });
                let is_fused_patch = GeneralBuiltin::from_name(name)
                    == Some(GeneralBuiltin::LuaflPatch)
                    && args.len() == 3
                    && match_packed_patch_call(&args[2]).is_some();
                let is_xor = !tail_multi
                    && GeneralBuiltin::from_name(name) == Some(GeneralBuiltin::LuaflXorU8)
                    && args.len() == 3;
                (is_fused_patch || is_xor) && args[1..].iter().all(expr_reads_buf_without_escaping)
            }
            other => expr_reads_buf_without_escaping(other),
        },
        GeneralStmt::AssignVar { expr, .. }
        | GeneralStmt::AssignUpval { expr, .. }
        | GeneralStmt::ExprStmt(expr) => expr_reads_buf_without_escaping(expr),
        GeneralStmt::TableSet { table, key, val } => {
            expr_reads_buf_without_escaping(table)
                && expr_reads_buf_without_escaping(key)
                && expr_reads_buf_without_escaping(val)
        }
        GeneralStmt::MultiAssignCall { call, targets } => {
            expr_reads_buf_without_escaping(call)
                && !targets.iter().any(|t| matches!(t, GeneralAssignTarget::Buf))
        }
        GeneralStmt::If { cond, then_body, else_body } => {
            expr_reads_buf_without_escaping(cond)
                && stmts_keep_buf_unaliased(then_body)
                && stmts_keep_buf_unaliased(else_body)
        }
        GeneralStmt::While { cond, body } | GeneralStmt::RepeatUntil { body, cond } => {
            expr_reads_buf_without_escaping(cond) && stmts_keep_buf_unaliased(body)
        }
        GeneralStmt::ForRange { start, end, step, body, .. } => {
            expr_reads_buf_without_escaping(start)
                && expr_reads_buf_without_escaping(end)
                && expr_reads_buf_without_escaping(step)
                && stmts_keep_buf_unaliased(body)
        }
        GeneralStmt::ForIn { iter_arg, body, .. } => {
            expr_reads_buf_without_escaping(iter_arg) && stmts_keep_buf_unaliased(body)
        }
        GeneralStmt::Return(rets) => {
            (rets.len() == 1 && matches!(rets[0], GeneralExpr::GetBuf))
                || rets.iter().all(expr_reads_buf_without_escaping)
        }
        GeneralStmt::TailCall { callee, args } => {
            expr_reads_buf_without_escaping(callee)
                && args.iter().all(expr_reads_buf_without_escaping)
        }
        GeneralStmt::IfPreambleNotHydrated(body) => stmts_keep_buf_unaliased(body),
        _ => true,
    })
}

pub(in super::super) fn buf_is_unaliased_in_main(
    func_ir: &GeneralFuncIr,
    has_active_subs: bool,
) -> bool {
    !has_active_subs && stmts_keep_buf_unaliased(&func_ir.stmts)
}

fn emit_inline_buf_patch_packed(
    b: &mut FunctionBuilder<'_>,
    st: &GenClifState<'_>,
    pos_v: Value,
    val_v: Value,
    mode: u64,
) {
    let width: i64 = if mode <= 1 { 2 } else { 4 };
    let big_endian = mode == 0 || mode == 2;
    let is_direct_byte = b.ins().uload8(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::DIRECT_HOST_BUF_VIEW_OFFSET,
    );
    let is_direct = b.ins().icmp_imm_s(IntCC::NotEqual, is_direct_byte, 0);
    let cur_dyn = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::CURRENT_BUF_DYN_OFFSET,
    );
    let dyn_hi = b.ins().sshr_imm_u(cur_dyn, 32);
    let is_str = b.ins().icmp_imm_s(IntCC::Equal, dyn_hi, STR_TAG_HI_S);
    let direct_str = b.ins().band(is_direct, is_str);
    let one_dyn = b.ins().iconst(types::I64, encode_inline_int(1) as i64);
    let idx0 = b.ins().isub(pos_v, one_dyn);
    let idx_hi = b.ins().ushr_imm_u(idx0, 46);
    let idx_ok = b.ins().icmp_imm_s(IntCC::Equal, idx_hi, 0);
    let val_ok = emit_is_int48(b, val_v);
    let m1 = b.ins().band(direct_str, idx_ok);
    let pre = b.ins().band(m1, val_ok);

    let (len_b, write_b, mark_b, slow_b, done_b) =
        (b.create_block(), b.create_block(), b.create_block(), b.create_block(), b.create_block());
    b.ins().brif(pre, len_b, &[], slow_b, &[]);

    b.switch_to_block(len_b);
    let blen = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::BUF_LEN_OFFSET,
    );
    let end = b.ins().iadd_imm_s(idx0, width);
    let in_b = b.ins().icmp(IntCC::UnsignedLessThanOrEqual, end, blen);
    b.ins().brif(in_b, write_b, &[], slow_b, &[]);

    b.switch_to_block(write_b);
    let bptr = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::BUF_PTR_OFFSET,
    );
    let addr = b.ins().iadd(bptr, idx0);
    let mf = MemFlagsData::new().with_notrap();
    let need_swap = big_endian == cfg!(target_endian = "little");
    let changed = if width == 2 {
        let narrow = b.ins().ireduce(types::I16, val_v);
        let enc = if need_swap { b.ins().bswap(narrow) } else { narrow };
        let old = b.ins().load(types::I16, mf, addr, 0);
        b.ins().store(mf, enc, addr, 0);
        b.ins().icmp(IntCC::NotEqual, old, enc)
    } else {
        let narrow = b.ins().ireduce(types::I32, val_v);
        let enc = if need_swap { b.ins().bswap(narrow) } else { narrow };
        let old = b.ins().load(types::I32, mf, addr, 0);
        b.ins().store(mf, enc, addr, 0);
        b.ins().icmp(IntCC::NotEqual, old, enc)
    };
    b.ins().brif(changed, mark_b, &[], done_b, &[]);

    b.switch_to_block(mark_b);
    let one = b.ins().iconst(types::I64, 1);
    b.ins().store(MemFlagsData::trusted(), one, st.ctx_ptr, JitMutatorContext::MUTATED_OFFSET);
    b.ins().jump(done_b, &[]);

    b.switch_to_block(slow_b);
    let mode_v = b.ins().iconst(types::I64, mode as i64);
    emit_call_void(
        b,
        st.call_conv,
        jit_gen_buf_patch_packed_inplace as *const () as usize,
        &[st.ctx_ptr, pos_v, val_v, mode_v],
    );
    check_abort_status(b, st);
    b.ins().jump(done_b, &[]);

    b.switch_to_block(done_b);
}

fn emit_inline_buf_xor_u8(
    b: &mut FunctionBuilder<'_>,
    st: &GenClifState<'_>,
    pos_v: Value,
    mask_v: Value,
) {
    let is_direct_byte = b.ins().uload8(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::DIRECT_HOST_BUF_VIEW_OFFSET,
    );
    let is_direct = b.ins().icmp_imm_s(IntCC::NotEqual, is_direct_byte, 0);
    let cur_dyn = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::CURRENT_BUF_DYN_OFFSET,
    );
    let dyn_hi = b.ins().sshr_imm_u(cur_dyn, 32);
    let is_str = b.ins().icmp_imm_s(IntCC::Equal, dyn_hi, STR_TAG_HI_S);
    let direct_str = b.ins().band(is_direct, is_str);
    let one_dyn = b.ins().iconst(types::I64, encode_inline_int(1) as i64);
    let idx0 = b.ins().isub(pos_v, one_dyn);
    let idx_hi = b.ins().ushr_imm_u(idx0, 46);
    let idx_ok = b.ins().icmp_imm_s(IntCC::Equal, idx_hi, 0);
    let mask_ok = emit_is_int48(b, mask_v);
    let m1 = b.ins().band(direct_str, idx_ok);
    let pre = b.ins().band(m1, mask_ok);

    let (len_b, xor_b, mark_b, slow_b, done_b) =
        (b.create_block(), b.create_block(), b.create_block(), b.create_block(), b.create_block());
    b.ins().brif(pre, len_b, &[], slow_b, &[]);

    b.switch_to_block(len_b);
    let blen = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::BUF_LEN_OFFSET,
    );
    let non_empty = b.ins().icmp_imm_s(IntCC::UnsignedGreaterThan, blen, 0);
    b.ins().brif(non_empty, xor_b, &[], done_b, &[]);

    b.switch_to_block(xor_b);
    let mask8 = b.ins().band_imm_u(mask_v, 0xFF);
    let nz = b.ins().icmp_imm_s(IntCC::NotEqual, mask8, 0);
    let in_b = b.ins().icmp(IntCC::UnsignedLessThan, idx0, blen);
    let rem_b = b.create_block();
    let addr_b = b.create_block();
    b.append_block_param(addr_b, types::I64);
    b.ins().brif(in_b, addr_b, &[BlockArg::Value(idx0)], rem_b, &[]);

    b.switch_to_block(rem_b);
    let wrapped = b.ins().urem(idx0, blen);
    b.ins().jump(addr_b, &[BlockArg::Value(wrapped)]);

    b.switch_to_block(addr_b);
    let eff_idx = b.block_params(addr_b)[0];
    let bptr = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::BUF_PTR_OFFSET,
    );
    let addr = b.ins().iadd(bptr, eff_idx);
    let mf = MemFlagsData::new().with_notrap();
    let old_b = b.ins().uload8(types::I64, mf, addr, 0);
    let new_b = b.ins().bxor(old_b, mask8);
    b.ins().istore8(mf, new_b, addr, 0);
    b.ins().brif(nz, mark_b, &[], done_b, &[]);

    b.switch_to_block(mark_b);
    let one = b.ins().iconst(types::I64, 1);
    b.ins().store(MemFlagsData::trusted(), one, st.ctx_ptr, JitMutatorContext::MUTATED_OFFSET);
    b.ins().jump(done_b, &[]);

    b.switch_to_block(slow_b);
    emit_call_void(
        b,
        st.call_conv,
        jit_gen_buf_xor_u8_inplace as *const () as usize,
        &[st.ctx_ptr, pos_v, mask_v],
    );
    check_abort_status(b, st);
    b.ins().jump(done_b, &[]);

    b.switch_to_block(done_b);
}

pub(in super::super) fn try_emit_fast_buf_return(
    b: &mut FunctionBuilder<'_>,
    st: &GenClifState<'_>,
    exprs: &[GeneralExpr],
) -> bool {
    if !st.unaliased_buf || exprs.len() != 1 || !matches!(exprs[0], GeneralExpr::GetBuf) {
        return false;
    }
    let is_direct_byte = b.ins().uload8(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::DIRECT_HOST_BUF_VIEW_OFFSET,
    );
    let is_direct = b.ins().icmp_imm_s(IntCC::NotEqual, is_direct_byte, 0);
    let cur_dyn = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::CURRENT_BUF_DYN_OFFSET,
    );
    let dyn_hi = b.ins().sshr_imm_u(cur_dyn, 32);
    let is_str = b.ins().icmp_imm_s(IntCC::Equal, dyn_hi, STR_TAG_HI_S);
    let fast_ok = b.ins().band(is_direct, is_str);
    let (fast_ret_b, slow_ret_b) = (b.create_block(), b.create_block());
    b.ins().brif(fast_ok, fast_ret_b, &[], slow_ret_b, &[]);

    b.switch_to_block(fast_ret_b);
    let cur_mut = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::MUTATED_OFFSET,
    );
    b.ins().jump(st.return_block, &[BlockArg::Value(cur_mut)]);

    b.switch_to_block(slow_ret_b);
    false
}

pub(in super::super) fn lower_assign_buf_stmt(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    expr: &GeneralExpr,
) -> Result<(), JitMutatorError> {
    let cc = st.call_conv;
    if st.unaliased_buf {
        if let GeneralExpr::BuiltinCall { name, args } = expr {
            let tail_multi = args.last().is_some_and(|e| {
                matches!(
                    e,
                    GeneralExpr::VarargFirst
                        | GeneralExpr::Call { .. }
                        | GeneralExpr::BuiltinCall { .. }
                )
            });
            if matches!(args.first(), Some(GeneralExpr::GetBuf)) {
                if GeneralBuiltin::from_name(name) == Some(GeneralBuiltin::LuaflPatch)
                    && args.len() == 3
                {
                    if let Some((mode, val_opt)) = match_packed_patch_call(&args[2]) {
                        let (pos_v, val_v) = match val_opt {
                            Some(ve) => super::super::codegen::vm_link::lower_expr_pair_rooted(
                                b, st, &args[1], ve,
                            )?,
                            None => (
                                lower_expr(b, st, &args[1])?,
                                b.ins().iconst(types::I64, DYN_NIL as i64),
                            ),
                        };
                        emit_inline_buf_patch_packed(b, st, pos_v, val_v, mode);
                        return Ok(());
                    }
                }
                if !tail_multi
                    && GeneralBuiltin::from_name(name) == Some(GeneralBuiltin::LuaflXorU8)
                    && args.len() == 3
                {
                    let (pos_v, mask_v) = super::super::codegen::vm_link::lower_expr_pair_rooted(
                        b, st, &args[1], &args[2],
                    )?;
                    emit_inline_buf_xor_u8(b, st, pos_v, mask_v);
                    return Ok(());
                }
            }
        }
    }
    let val = lower_expr(b, st, expr)?;
    emit_call_void(b, cc, jit_gen_set_buf as *const () as usize, &[st.ctx_ptr, val]);
    Ok(())
}
