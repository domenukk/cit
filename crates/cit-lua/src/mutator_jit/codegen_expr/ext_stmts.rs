//! Extended `DynBytes`, `IntList`, persistent state, and in-place bit-patch Cranelift statement emitters.

use cranelift_codegen::ir::{types, InstBuilder};
use cranelift_frontend::FunctionBuilder;

use super::lower_expr;
use crate::jit::mutator_jit::codegen::{
    emit_indirect_call_ret_i64, flush_ctx_vars_before_host_call, MutatorClifState,
};
use crate::jit::mutator_jit::JitMutatorError;

pub(in crate::mutator_jit) fn lower_ext_dyn_stmt(
    b: &mut FunctionBuilder<'_>,
    st: &mut MutatorClifState,
    stmt: &crate::jit::mutator_jit::MutatorStmt,
) -> Result<(), JitMutatorError> {
    use crate::jit::mutator_jit::codegen::{emit_indirect_call, reload_seed_from_ctx};
    use crate::jit::mutator_jit::host_helpers::{
        jit_host_int_list_clear, jit_host_int_list_push, jit_host_int_list_set1,
    };
    use crate::jit::mutator_jit::MutatorStmt;
    let call_conv = st.call_conv;
    match stmt {
        MutatorStmt::IntListClear { list_id } => {
            let l_arg = b.ins().iconst(types::I64, i64::from(*list_id));
            emit_indirect_call(
                b,
                call_conv,
                jit_host_int_list_clear as *const () as usize,
                &[st.ctx_ptr, l_arg],
            );
        }
        MutatorStmt::IntListPush { list_id, value } => {
            let val = lower_expr(b, st, value)?;
            let l_arg = b.ins().iconst(types::I64, i64::from(*list_id));
            emit_indirect_call(
                b,
                call_conv,
                jit_host_int_list_push as *const () as usize,
                &[st.ctx_ptr, l_arg, val],
            );
        }
        MutatorStmt::IntListSet1 { list_id, idx_1based, val } => {
            let idx_v = lower_expr(b, st, idx_1based)?;
            let val_v = lower_expr(b, st, val)?;
            let l_arg = b.ins().iconst(types::I64, i64::from(*list_id));
            emit_indirect_call(
                b,
                call_conv,
                jit_host_int_list_set1 as *const () as usize,
                &[st.ctx_ptr, l_arg, idx_v, val_v],
            );
        }
        MutatorStmt::DynBytesHavocRange1 { dst_slot, src_slot, rounds, start, end } => {
            let r_val = lower_expr(b, st, rounds)?;
            let s_val = lower_expr(b, st, start)?;
            let e_val = lower_expr(b, st, end)?;
            flush_ctx_vars_before_host_call(b, st);
            let src_plus_1 = src_slot.map_or(0u64, |idx| u64::from(idx) + 1);
            let low_slots = ((src_plus_1 & 0xFFFF) << 16) | (u64::from(*dst_slot) & 0xFFFF);
            let low_const = b.ins().iconst(types::I64, low_slots as i64);
            let min_r = b.ins().iconst(types::I64, 1);
            let max_r = b.ins().iconst(types::I64, i64::from(i32::MAX));
            let r_lo = b.ins().smax(r_val, min_r);
            let r_clamped = b.ins().smin(r_lo, max_r);
            let r_shifted = b.ins().ishl_imm_u(r_clamped, 32);
            let packed = b.ins().bor(r_shifted, low_const);
            emit_indirect_call(
                b,
                call_conv,
                crate::jit::mutator_jit::lua_module_loader::jit_host_dyn_havoc_range as *const ()
                    as usize,
                &[st.ctx_ptr, packed, s_val, e_val],
            );
            reload_seed_from_ctx(b, st);
        }
        MutatorStmt::DynBytesKraftLengths { dst_slot, src_slot, max_bits } => {
            let mb_val = lower_expr(b, st, max_bits)?;
            flush_ctx_vars_before_host_call(b, st);
            let src_plus_1 = src_slot.map_or(0u64, |idx| u64::from(idx) + 1);
            let packed = (src_plus_1 << 32) | (u64::from(*dst_slot) & 0xFFFF_FFFF);
            let p_arg = b.ins().iconst(types::I64, packed as i64);
            emit_indirect_call(
                b,
                call_conv,
                crate::jit::mutator_jit::lua_module_loader::jit_host_dyn_kraft_lengths as *const ()
                    as usize,
                &[st.ctx_ptr, p_arg, mb_val],
            );
        }
        MutatorStmt::StateSetBytes { op, key_const_idx, src_slot } => {
            flush_ctx_vars_before_host_call(b, st);
            let packed_op_key = ((u64::from(*op)) << 32) | u64::from(*key_const_idx);
            let op_arg = b.ins().iconst(types::I64, packed_op_key as i64);
            let src_u64 = src_slot.map_or(u64::MAX, u64::from);
            let src_arg = b.ins().iconst(types::I64, src_u64 as i64);
            emit_indirect_call(
                b,
                call_conv,
                crate::jit::mutator_jit::lua_module_loader::jit_host_state_set_bytes as *const ()
                    as usize,
                &[st.ctx_ptr, op_arg, src_arg],
            );
        }
        other => lower_state_or_bit_ext_stmt(b, st, other)?,
    }
    Ok(())
}

fn lower_state_or_bit_ext_stmt(
    b: &mut FunctionBuilder<'_>,
    st: &mut MutatorClifState,
    stmt: &crate::jit::mutator_jit::MutatorStmt,
) -> Result<(), JitMutatorError> {
    use crate::jit::mutator_jit::codegen::emit_indirect_call;
    use crate::jit::mutator_jit::MutatorStmt;
    let call_conv = st.call_conv;
    match stmt {
        MutatorStmt::StateGetBytes { op, key_const_idx, default_slot, dst_slot } => {
            flush_ctx_vars_before_host_call(b, st);
            let packed_op_key = ((u64::from(*op)) << 32) | u64::from(*key_const_idx);
            let op_arg = b.ins().iconst(types::I64, packed_op_key as i64);
            let def_plus_1 = default_slot.map_or(0u64, |s| u64::from(s) + 1);
            let packed_dst_def = ((u64::from(*dst_slot)) << 32) | (def_plus_1 & 0xFFFF_FFFF);
            let dd_arg = b.ins().iconst(types::I64, packed_dst_def as i64);
            emit_indirect_call(
                b,
                call_conv,
                crate::jit::mutator_jit::lua_module_loader::jit_host_state_get_bytes as *const ()
                    as usize,
                &[st.ctx_ptr, op_arg, dd_arg],
            );
        }
        MutatorStmt::BitPatchBuf { bit_offset, bit_width, value } => {
            let off_v = lower_expr(b, st, bit_offset)?;
            let width_v = lower_expr(b, st, bit_width)?;
            let val_v = lower_expr(b, st, value)?;
            let ptr = b.use_var(st.buf_ptr_var);
            let len = b.use_var(st.buf_len_var);
            let changed = emit_indirect_call_ret_i64(
                b,
                call_conv,
                crate::jit::mutator_jit::lua_module_loader::jit_host_bit_patch_buf as *const ()
                    as usize,
                &[ptr, len, off_v, width_v, val_v],
            );
            let cur_mut = b.use_var(st.mutated_var);
            let next_mut = b.ins().bor(cur_mut, changed);
            b.def_var(st.mutated_var, next_mut);
        }
        MutatorStmt::DynBytesAppendLeb128 { slot, value } => {
            let val_v = lower_expr(b, st, value)?;
            let s_arg = b.ins().iconst(types::I64, i64::from(*slot));
            emit_indirect_call(
                b,
                call_conv,
                crate::jit::mutator_jit::lua_module_loader::jit_host_dyn_append_leb128 as *const ()
                    as usize,
                &[st.ctx_ptr, s_arg, val_v],
            );
        }
        _ => {}
    }
    Ok(())
}
