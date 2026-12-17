//! Expression, operator, condition-fusion, and direct sub-function call Cranelift lowering
//! for [`super::codegen`].

mod buf_inplace;
mod inline_builtins;
mod loop_analysis;

pub(super) use self::buf_inplace::{
    buf_is_unaliased_in_main, lower_assign_buf_stmt, try_emit_fast_buf_return,
};
pub(super) use self::inline_builtins::emit_env_clean_i8;
pub(super) use self::loop_analysis::{
    collect_int_elem_tables, collect_nonneg_small_int_vars, expr_is_nonneg_small_int,
    expr_max_unboxed_int, find_hoistable_loop_table, lower_fast_int_for_range,
};

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    types, Block as ClifBlock, BlockArg, InstBuilder, MemFlagsData, Value,
};
use cranelift_frontend::FunctionBuilder;

use self::buf_inplace::try_lower_fused_patch_packed;
use self::inline_builtins::{
    emit_inline_len, emit_inline_neg_or_bnot, try_emit_inline_fast_builtin,
    try_emit_inline_type_cmp_i8,
};
use self::loop_analysis::expr_max_unboxed_int_with_hoisted;
use super::codegen::float_ssa::try_emit_f64_cmp_i8;
use super::codegen::{
    check_abort_status, emit_bool_from_i8, emit_call_ret, emit_call_void,
    emit_inline_or_host_add_sub, emit_inline_or_host_bitop, emit_inline_or_host_cmp,
    emit_is_truthy, emit_push_call_args, emit_tag_nonneg_int48, lower_expr, GenClifState,
};
use super::codegen_ops::{
    emit_inline_or_host_map_get_const_str, emit_inline_or_host_map_set_const_str,
    emit_inline_or_host_table_get, emit_inline_or_host_table_set, try_emit_fast_eq_i8,
    try_lower_setmetatable_fast,
};
use super::fast_types::CLOSURE_TAG_HI_S;
use super::metatables::{jit_gen_bit_patch_fast, jit_gen_table_append_one};
use super::runtime::{
    jit_gen_arith, jit_gen_buf_get, jit_gen_buf_set_byte, jit_gen_call, jit_gen_call_reg,
    jit_gen_get_multi_ret, jit_gen_table_set,
};
use super::runtime_builtins::{jit_gen_builtin_call, jit_gen_builtin_call_reg, GeneralBuiltin};
use super::runtime_strings::{jit_gen_crc32_fast, jit_gen_splice_fast, jit_gen_xor_u8_fast};
use super::{
    encode_inline_int, GeneralExpr, DYN_FALSE, DYN_NIL, DYN_TRUE, INT48_PAYLOAD_MASK,
    INT48_PREFIX_VAL,
};
use crate::jit::mutator_jit::codegen::import_i64_sig;
use crate::jit::mutator_jit::lua_parser::LuaTok;
use crate::jit::mutator_jit::{JitMutatorContext, JitMutatorError};

fn try_emit_direct_fast_leaf(
    b: &mut FunctionBuilder<'_>,
    st: &GenClifState<'_>,
    builtin: GeneralBuiltin,
    argc: usize,
    (a0, a1, a2, a3): (Value, Value, Value, Value),
) -> Option<Value> {
    use super::grammar_codecs::{
        jit_gen_extract_idents_fast, jit_gen_grammar_expand_fast, jit_gen_lex_fast,
        jit_gen_pick_fast, jit_gen_remap_idents_fast,
    };
    let cc = st.call_conv;
    match (builtin, argc) {
        (GeneralBuiltin::LuaflCrc32, 1..=3) => Some(emit_call_ret(
            b,
            cc,
            jit_gen_crc32_fast as *const () as usize,
            &[st.ctx_ptr, a0, a1, a2],
        )),
        (GeneralBuiltin::LuaflXorU8, 3) => {
            let res = emit_call_ret(
                b,
                cc,
                jit_gen_xor_u8_fast as *const () as usize,
                &[st.ctx_ptr, a0, a1, a2],
            );
            check_abort_status(b, st);
            Some(res)
        }
        (GeneralBuiltin::LuaflSplice, 4) => {
            let res = emit_call_ret(
                b,
                cc,
                jit_gen_splice_fast as *const () as usize,
                &[st.ctx_ptr, a0, a1, a2, a3],
            );
            check_abort_status(b, st);
            Some(res)
        }
        (GeneralBuiltin::LuaflBitPatch, 4) => {
            let res = emit_call_ret(
                b,
                cc,
                jit_gen_bit_patch_fast as *const () as usize,
                &[st.ctx_ptr, a0, a1, a2, a3],
            );
            check_abort_status(b, st);
            Some(res)
        }
        (GeneralBuiltin::LuaflPick, 1) => {
            Some(emit_call_ret(b, cc, jit_gen_pick_fast as *const () as usize, &[st.ctx_ptr, a0]))
        }
        (GeneralBuiltin::LuaflLex, 1..=3) => {
            let res = emit_call_ret(
                b,
                cc,
                jit_gen_lex_fast as *const () as usize,
                &[st.ctx_ptr, a0, a1, a2],
            );
            check_abort_status(b, st);
            Some(res)
        }
        (GeneralBuiltin::LuaflExtractIdents, 1..=4) => {
            let res = emit_call_ret(
                b,
                cc,
                jit_gen_extract_idents_fast as *const () as usize,
                &[st.ctx_ptr, a0, a1, a2, a3],
            );
            check_abort_status(b, st);
            Some(res)
        }
        (GeneralBuiltin::LuaflGrammarExpand, 2..=4) => {
            let res = emit_call_ret(
                b,
                cc,
                jit_gen_grammar_expand_fast as *const () as usize,
                &[st.ctx_ptr, a0, a1, a2, a3],
            );
            check_abort_status(b, st);
            Some(res)
        }
        (GeneralBuiltin::LuaflRemapIdents, 3..=4) => {
            let res = emit_call_ret(
                b,
                cc,
                jit_gen_remap_idents_fast as *const () as usize,
                &[st.ctx_ptr, a0, a1, a2, a3],
            );
            check_abort_status(b, st);
            Some(res)
        }
        _ => None,
    }
}

fn try_emit_direct_stream_leaf(
    b: &mut FunctionBuilder<'_>,
    st: &GenClifState<'_>,
    builtin: GeneralBuiltin,
    argc: usize,
    (a0, a1, a2, a3): (Value, Value, Value, Value),
) -> Option<Value> {
    if let Some(g) = try_emit_direct_fast_leaf(b, st, builtin, argc, (a0, a1, a2, a3)) {
        return Some(g);
    }
    use super::stream_codecs::{
        jit_gen_bw_align_fast, jit_gen_bw_finish_fast, jit_gen_bw_new_fast, jit_gen_bw_write_fast,
        jit_gen_w_begin_chunk_fast, jit_gen_w_bytes_fast, jit_gen_w_end_chunk_fast,
        jit_gen_w_finish_fast, jit_gen_w_new_fast,
    };
    let cc = st.call_conv;
    match (builtin, argc) {
        (GeneralBuiltin::LuaflBwNew, 0 | 1) => {
            Some(emit_call_ret(b, cc, jit_gen_bw_new_fast as *const () as usize, &[st.ctx_ptr, a0]))
        }
        (GeneralBuiltin::LuaflBwWrite, 3) => Some(emit_call_ret(
            b,
            cc,
            jit_gen_bw_write_fast as *const () as usize,
            &[st.ctx_ptr, a0, a1, a2],
        )),
        (GeneralBuiltin::LuaflBwAlign, 1 | 2) => Some(emit_call_ret(
            b,
            cc,
            jit_gen_bw_align_fast as *const () as usize,
            &[st.ctx_ptr, a0, a1],
        )),
        (GeneralBuiltin::LuaflBwFinish, 1) => {
            let res = emit_call_ret(
                b,
                cc,
                jit_gen_bw_finish_fast as *const () as usize,
                &[st.ctx_ptr, a0],
            );
            check_abort_status(b, st);
            Some(res)
        }
        (GeneralBuiltin::LuaflWNew, 0) => {
            Some(emit_call_ret(b, cc, jit_gen_w_new_fast as *const () as usize, &[st.ctx_ptr]))
        }
        (GeneralBuiltin::LuaflWBytes, 1 | 2) => Some(emit_call_ret(
            b,
            cc,
            jit_gen_w_bytes_fast as *const () as usize,
            &[st.ctx_ptr, a0, a1],
        )),
        (GeneralBuiltin::LuaflWBeginChunk, 1..=3) => Some(emit_call_ret(
            b,
            cc,
            jit_gen_w_begin_chunk_fast as *const () as usize,
            &[st.ctx_ptr, a0, a1, a2],
        )),
        (GeneralBuiltin::LuaflWEndChunk, 1..=4) => Some(emit_call_ret(
            b,
            cc,
            jit_gen_w_end_chunk_fast as *const () as usize,
            &[st.ctx_ptr, a0, a1, a2, a3],
        )),
        (GeneralBuiltin::LuaflWFinish, 1) => {
            let res = emit_call_ret(
                b,
                cc,
                jit_gen_w_finish_fast as *const () as usize,
                &[st.ctx_ptr, a0],
            );
            check_abort_status(b, st);
            Some(res)
        }
        _ => None,
    }
}

const fn is_infallible_reg_builtin(builtin: GeneralBuiltin) -> bool {
    matches!(
        builtin,
        GeneralBuiltin::LuaflPick
            | GeneralBuiltin::LuaflCrc32
            | GeneralBuiltin::LuaflAdler32
            | GeneralBuiltin::LuaflDonorCount
            | GeneralBuiltin::LuaflRandBelow
            | GeneralBuiltin::LuaflBwBitLen
            | GeneralBuiltin::LuaflWLen
    )
}

/// Maximum direct inline Lua call nesting depth (`MAX_LUA_CALL_DEPTH` in `general/mod.rs`).
const MAX_INLINE_CALL_DEPTH: i64 = super::MAX_LUA_CALL_DEPTH as i64;

/// Lower a condition expression directly to a Cranelift `I8` (`0` or `1`) predicate, fusing
/// `not`, `== nil`/`~= nil`/`== bool`, `s == "const"`, `type(x) == "lit"`, `f64` `fcmp`, and
/// unboxed-int comparisons directly into the branch without boxing `DYN_TRUE`/`DYN_FALSE`.
pub(super) fn lower_cond_as_i8(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    cond: &GeneralExpr,
) -> Result<Value, JitMutatorError> {
    match cond {
        GeneralExpr::Nil | GeneralExpr::Bool(false) => Ok(b.ins().iconst(types::I8, 0)),
        GeneralExpr::Bool(true)
        | GeneralExpr::Int(_)
        | GeneralExpr::FloatBits(_)
        | GeneralExpr::ConstStr(_) => Ok(b.ins().iconst(types::I8, 1)),
        GeneralExpr::Unary { op: LuaTok::KwNot, expr: inner } => {
            let v = lower_cond_as_i8(b, st, inner)?;
            Ok(b.ins().icmp_imm_s(IntCC::Equal, v, 0))
        }
        GeneralExpr::Binary { op, lhs, rhs } => {
            if let Some(c) = try_lower_cmp_as_i8(b, st, op, lhs, rhs)? {
                return Ok(c);
            }
            let v = lower_expr(b, st, cond)?;
            Ok(emit_is_truthy(b, v))
        }
        _ => {
            if expr_has_no_call_side_effects(cond)
                && (super::codegen::float_ssa::is_f64_expr(
                    cond,
                    &st.is_f64_var,
                    &st.nonneg_int_vars,
                ) || super::codegen::int_ssa::is_i64_expr(
                    cond,
                    &st.is_i64_var,
                    &st.nonneg_int_vars,
                ))
            {
                return Ok(b.ins().iconst(types::I8, 1));
            }
            let v = lower_expr(b, st, cond)?;
            Ok(emit_is_truthy(b, v))
        }
    }
}

fn expr_has_no_call_side_effects(expr: &GeneralExpr) -> bool {
    match expr {
        GeneralExpr::Nil
        | GeneralExpr::Bool(_)
        | GeneralExpr::Int(_)
        | GeneralExpr::FloatBits(_)
        | GeneralExpr::ConstStr(_)
        | GeneralExpr::Var(_)
        | GeneralExpr::Upval(_)
        | GeneralExpr::GetMaxSize => true,
        GeneralExpr::SingleVal(inner) | GeneralExpr::Unary { expr: inner, .. } => {
            expr_has_no_call_side_effects(inner)
        }
        GeneralExpr::Binary { lhs, rhs, .. } => {
            expr_has_no_call_side_effects(lhs) && expr_has_no_call_side_effects(rhs)
        }
        _ => false,
    }
}

fn try_lower_cmp_as_i8(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    op: &LuaTok,
    lhs: &GeneralExpr,
    rhs: &GeneralExpr,
) -> Result<Option<Value>, JitMutatorError> {
    if matches!(op, LuaTok::EqEq | LuaTok::TildeEq) {
        let is_neq = *op == LuaTok::TildeEq;
        if let Some(c) = try_emit_inline_type_cmp_i8(b, st, is_neq, lhs, rhs)? {
            return Ok(Some(c));
        }
        if let Some(c) = try_emit_fast_eq_i8(b, st, is_neq, lhs, rhs)? {
            return Ok(Some(c));
        }
    }
    if let Some(c) = try_emit_f64_cmp_i8(b, st, op, lhs, rhs)? {
        return Ok(Some(c));
    }
    if let Some(c) = super::codegen::int_ssa::try_emit_i64_cmp_i8(b, st, op, lhs, rhs)? {
        return Ok(Some(c));
    }
    let Some(cmp_code) = cmp_op_code(op) else {
        return Ok(None);
    };
    let op_diag = st.pending_diag;
    let lv = lower_expr(b, st, lhs)?;
    let root_flag = (super::codegen::vm_link::expr_may_gc_in(rhs, st)
        && super::codegen::loops::expr_may_be_unrooted_gc_val(lhs))
    .then(|| super::codegen::loops::emit_temp_root_push_if_heap(b, st, lv));
    let rv = lower_expr(b, st, rhs)?;
    if let Some(flag) = root_flag {
        super::codegen::loops::emit_temp_root_pop_if(b, st, flag);
    }
    st.pending_diag = op_diag;
    Ok(Some(super::codegen_ops::emit_inline_or_host_cmp_i8(b, st, lv, rv, cmp_code)))
}

fn cmp_op_code(op: &LuaTok) -> Option<i64> {
    match op {
        LuaTok::EqEq => Some(0),
        LuaTok::TildeEq => Some(1),
        LuaTok::Lt => Some(2),
        LuaTok::LtEq => Some(3),
        LuaTok::Gt => Some(4),
        LuaTok::GtEq => Some(5),
        _ => None,
    }
}

pub(super) fn lower_op_or_call_expr(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    expr: &GeneralExpr,
) -> Result<Value, JitMutatorError> {
    let cc = st.call_conv;
    match expr {
        GeneralExpr::Unary { op, expr: inner } => lower_unary_expr(b, st, op, inner),
        GeneralExpr::Binary { op, lhs, rhs } => lower_binary(b, st, op, lhs, rhs),
        GeneralExpr::Call { callee, args } => lower_call_expr(b, st, callee, args),
        GeneralExpr::BuiltinCall { name, args } => lower_builtin_call_expr(b, st, name, args),
        GeneralExpr::GetMultiRet(idx) => {
            let i_arg = b.ins().iconst(types::I64, i64::from(*idx));
            Ok(emit_call_ret(
                b,
                cc,
                jit_gen_get_multi_ret as *const () as usize,
                &[st.ctx_ptr, i_arg],
            ))
        }
        _ => unreachable!(),
    }
}

/// Emit direct inline `call_indirect` for `<= 3`-arg plain non-vararg Lua sub-functions,
/// falling back to `jit_gen_call_reg` for captured closures, varargs, builtins, and `__call`.
fn lower_call_expr(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    callee: &GeneralExpr,
    args: &[GeneralExpr],
) -> Result<Value, JitMutatorError> {
    let cc = st.call_conv;
    let call_diag = st.pending_diag;
    let fn_val = lower_expr(b, st, callee)?;
    let args_may_gc = args.iter().any(super::codegen::loops::expr_may_gc);
    let tail_multi = args.last().is_some_and(|e| {
        matches!(
            e,
            GeneralExpr::VarargFirst | GeneralExpr::Call { .. } | GeneralExpr::BuiltinCall { .. }
        )
    });
    if args.len() > 3 || tail_multi {
        let fn_flag = args_may_gc.then(|| {
            super::codegen::vm_link::emit_temp_root_push_if_collectable_callee(b, st, fn_val)
        });
        let n_arg = emit_push_call_args(b, st, args)?;
        if let Some(flag) = fn_flag {
            super::codegen::vm_link::emit_temp_root_pop_if(b, st, flag);
        }
        st.pending_diag = call_diag;
        st.flush_pending_diag(b);
        let res =
            emit_call_ret(b, cc, jit_gen_call as *const () as usize, &[st.ctx_ptr, fn_val, n_arg]);
        check_abort_status(b, st);
        super::codegen::vm_link::emit_reload_if_setlocal_mutated(
            b,
            st.gc_shadow_slot,
            &st.gc_var_slots,
            &st.script_vars,
        );
        return Ok(res);
    }

    let nil = b.ins().iconst(types::I64, DYN_NIL as i64);
    let mut root_flags = Vec::new();
    if args_may_gc {
        root_flags.push(super::codegen::vm_link::emit_temp_root_push_if_collectable_callee(
            b, st, fn_val,
        ));
    }
    let mut reg_vals = [nil; 3];
    for (idx, a) in args.iter().enumerate() {
        reg_vals[idx] = lower_expr(b, st, a)?;
        let later_may_gc = args[(idx + 1)..].iter().any(super::codegen::loops::expr_may_gc);
        if later_may_gc && super::codegen::vm_link::expr_may_be_unrooted_gc_val(a) {
            root_flags.push(super::codegen::vm_link::emit_temp_root_push_if_heap(
                b,
                st,
                reg_vals[idx],
            ));
        }
    }
    for flag in root_flags.into_iter().rev() {
        super::codegen::vm_link::emit_temp_root_pop_if(b, st, flag);
    }
    let [a0, a1, a2] = reg_vals;
    st.pending_diag = call_diag;
    let n_arg = b.ins().iconst(types::I64, args.len() as i64);

    let tag_hi = b.ins().sshr_imm_u(fn_val, 32);
    let cid = b.ins().band_imm_u(fn_val, 0xFFFF_FFFF);
    let is_cls = b.ins().icmp_imm_s(IntCC::Equal, tag_hi, CLOSURE_TAG_HI_S);
    let sub_cnt = b.ins().uload32(
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::SUB_FUNC_COUNT_OFFSET,
    );
    let in_cnt = b.ins().icmp(IntCC::UnsignedLessThan, cid, sub_cnt);
    let hmask = b.ins().uload8(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::HOOK_MASK_OFFSET,
    );
    let no_hook = b.ins().icmp_imm_s(IntCC::Equal, hmask, 0);
    let pre0 = b.ins().band(is_cls, in_cnt);
    let pre = b.ins().band(pre0, no_hook);

    let (chk_b, fast_b, slow_b, merge_b) =
        (b.create_block(), b.create_block(), b.create_block(), b.create_block());
    b.append_block_param(merge_b, types::I64);
    b.ins().brif(pre, chk_b, &[], slow_b, &[]);

    emit_fast_sub_func_call(b, st, cid, [a0, a1, a2], n_arg, (chk_b, fast_b, slow_b, merge_b));

    b.switch_to_block(slow_b);
    st.flush_pending_diag(b);
    let slow_res = emit_call_ret(
        b,
        cc,
        jit_gen_call_reg as *const () as usize,
        &[st.ctx_ptr, fn_val, n_arg, a0, a1, a2],
    );
    check_abort_status(b, st);
    b.ins().jump(merge_b, &[BlockArg::Value(slow_res)]);

    b.switch_to_block(merge_b);
    let call_ret = b.block_params(merge_b)[0];
    super::codegen::vm_link::emit_reload_if_setlocal_mutated(
        b,
        st.gc_shadow_slot,
        &st.gc_var_slots,
        &st.script_vars,
    );
    Ok(call_ret)
}

fn emit_check_can_fast_sub_func(
    b: &mut FunctionBuilder<'_>,
    st: &GenClifState<'_>,
    cid: Value,
    chk_b: ClifBlock,
    slow_b: ClifBlock,
) -> Value {
    let (mask_b, vec_b, vec_load_b, done_b) =
        (b.create_block(), b.create_block(), b.create_block(), b.create_block());
    b.append_block_param(done_b, types::I8);
    b.switch_to_block(chk_b);
    let lt64 = b.ins().icmp_imm_s(IntCC::UnsignedLessThan, cid, 64);
    b.ins().brif(lt64, mask_b, &[], vec_b, &[]);

    b.switch_to_block(mask_b);
    let slow_mask = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::SLOW_CALL_FUNC_MASK_OFFSET,
    );
    let shifted = b.ins().ushr(slow_mask, cid);
    let slow_bit = b.ins().band_imm_u(shifted, 1);
    let mask_ok = b.ins().icmp_imm_s(IntCC::Equal, slow_bit, 0);
    b.ins().jump(done_b, &[BlockArg::Value(mask_ok)]);

    b.switch_to_block(vec_b);
    let slow_ptr = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::SLOW_CALL_SUBFUNCS_PTR_OFFSET,
    );
    let ptr_nonnull = b.ins().icmp_imm_s(IntCC::NotEqual, slow_ptr, 0);
    b.ins().brif(ptr_nonnull, vec_load_b, &[], slow_b, &[]);

    b.switch_to_block(vec_load_b);
    let flag_addr = b.ins().iadd(slow_ptr, cid);
    let flag = b.ins().uload8(types::I64, MemFlagsData::trusted(), flag_addr, 0);
    let vec_ok = b.ins().icmp_imm_s(IntCC::Equal, flag, 0);
    b.ins().jump(done_b, &[BlockArg::Value(vec_ok)]);

    b.switch_to_block(done_b);
    b.block_params(done_b)[0]
}

fn emit_inline_frame_trace_enter(
    b: &mut FunctionBuilder<'_>,
    st: &GenClifState<'_>,
    cid: Value,
    depth: Value,
) -> Value {
    let prev_line = b.ins().uload32(
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::CURRENT_LINE_OFFSET,
    );
    let ft_ptr = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::FRAME_TRACE_PTR_OFFSET,
    );
    let ft_ok = b.ins().icmp_imm_s(IntCC::NotEqual, ft_ptr, 0);
    let (ft_rec_b, ft_call_b) = (b.create_block(), b.create_block());
    b.ins().brif(ft_ok, ft_rec_b, &[], ft_call_b, &[]);

    b.switch_to_block(ft_rec_b);
    let has_caller = b.ins().icmp_imm_s(IntCC::NotEqual, depth, 0);
    let zero_u64 = b.ins().iconst(types::I64, 0);
    let dec_depth = b.ins().iadd_imm_s(depth, -1);
    let caller_idx = b.ins().select(has_caller, dec_depth, zero_u64);
    let caller_off = b.ins().ishl_imm_u(caller_idx, 3);
    let caller_slot = b.ins().iadd(ft_ptr, caller_off);
    b.ins().istore32(MemFlagsData::trusted(), prev_line, caller_slot, 4);
    let callee_off = b.ins().ishl_imm_u(depth, 3);
    let callee_slot = b.ins().iadd(ft_ptr, callee_off);
    b.ins().store(MemFlagsData::trusted(), cid, callee_slot, 0);
    let fd_ptr = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::FRAME_DIAG_PTR_OFFSET,
    );
    let fd_off = b.ins().ishl_imm_u(depth, 2);
    let fd_slot = b.ins().iadd(fd_ptr, fd_off);
    let diag_lo = b.ins().iconst(types::I64, (st.pending_diag.unwrap_or(0) & 0xFFFF_FFFF) as i64);
    b.ins().istore32(MemFlagsData::trusted(), diag_lo, fd_slot, 0);
    b.ins().istore32(
        MemFlagsData::trusted(),
        zero_u64,
        st.ctx_ptr,
        JitMutatorContext::CURRENT_LINE_OFFSET,
    );
    b.ins().jump(ft_call_b, &[]);

    b.switch_to_block(ft_call_b);
    prev_line
}

fn emit_fast_sub_func_call(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    cid: Value,
    reg_args: [Value; 3],
    n_arg: Value,
    blocks: (ClifBlock, ClifBlock, ClifBlock, ClifBlock),
) {
    let (chk_b, fast_b, slow_b, merge_b) = blocks;
    let [a0, a1, a2] = reg_args;
    let can_fast = emit_check_can_fast_sub_func(b, st, cid, chk_b, slow_b);
    let depth =
        b.ins().uload32(MemFlagsData::trusted(), st.ctx_ptr, JitMutatorContext::CALL_DEPTH_OFFSET);
    let depth_ok = b.ins().icmp_imm_s(IntCC::UnsignedLessThan, depth, MAX_INLINE_CALL_DEPTH);
    let fuel = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::FUEL_OFFSET,
    );
    let next_fuel = b.ins().iadd_imm_s(fuel, -1);
    let fuel_ok = b.ins().icmp_imm_s(IntCC::SignedGreaterThan, next_fuel, 0);
    let ptrs = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::SUB_FUNC_PTRS_PTR_OFFSET,
    );
    let tmp_3 = b.ins().ishl_imm_u(cid, 3);
    let tmp_4 = b.ins().iadd(ptrs, tmp_3);
    let fn_ptr = b.ins().load(types::I64, MemFlagsData::trusted(), tmp_4, 0);
    // Reject both null (0) and `INTERP_SUBFUNC_BIT` (bit 63 set => signed negative).
    let ptr_ok = b.ins().icmp_imm_s(IntCC::SignedGreaterThan, fn_ptr, 0);
    let tmp_5 = b.ins().band(fuel_ok, ptr_ok);
    let tmp_6 = b.ins().band(can_fast, depth_ok);
    let all_ok = b.ins().band(tmp_6, tmp_5);
    b.ins().brif(all_ok, fast_b, &[], slow_b, &[]);

    b.switch_to_block(fast_b);
    b.ins().store(MemFlagsData::trusted(), next_fuel, st.ctx_ptr, JitMutatorContext::FUEL_OFFSET);
    let prev_line = emit_inline_frame_trace_enter(b, st, cid, depth);
    let inc_d = b.ins().iadd_imm_s(depth, 1);
    b.ins().istore32(
        MemFlagsData::trusted(),
        inc_d,
        st.ctx_ptr,
        JitMutatorContext::CALL_DEPTH_OFFSET,
    );
    let zero_base = b.ins().iconst(types::I64, 0);
    let sig_ref = import_i64_sig(b, st.call_conv, 6, true);
    let inst = b.ins().call_indirect(sig_ref, fn_ptr, &[st.ctx_ptr, a0, a1, a2, zero_base, n_arg]);
    let fast_res = b.inst_results(inst)[0];
    b.ins().istore32(
        MemFlagsData::trusted(),
        depth,
        st.ctx_ptr,
        JitMutatorContext::CALL_DEPTH_OFFSET,
    );
    b.ins().istore32(
        MemFlagsData::trusted(),
        prev_line,
        st.ctx_ptr,
        JitMutatorContext::CURRENT_LINE_OFFSET,
    );
    check_abort_status(b, st);
    b.ins().jump(merge_b, &[BlockArg::Value(fast_res)]);
}

fn lower_unary_expr(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    op: &LuaTok,
    inner: &GeneralExpr,
) -> Result<Value, JitMutatorError> {
    match op {
        LuaTok::KwNot => {
            let is_t = lower_cond_as_i8(b, st, inner)?;
            let f_val = b.ins().iconst(types::I64, DYN_FALSE as i64);
            let t_val = b.ins().iconst(types::I64, DYN_TRUE as i64);
            Ok(b.ins().select(is_t, f_val, t_val))
        }
        LuaTok::Hash => {
            let u_diag = st.pending_diag;
            let v = lower_expr(b, st, inner)?;
            st.pending_diag = u_diag;
            Ok(emit_inline_len(b, st, v))
        }
        LuaTok::Minus => {
            let u_diag = st.pending_diag;
            let v = lower_expr(b, st, inner)?;
            st.pending_diag = u_diag;
            Ok(emit_inline_neg_or_bnot(b, st, v, true))
        }
        LuaTok::Tilde => {
            let u_diag = st.pending_diag;
            let v = lower_expr(b, st, inner)?;
            st.pending_diag = u_diag;
            Ok(emit_inline_neg_or_bnot(b, st, v, false))
        }
        other => {
            Err(JitMutatorError::UnsupportedConstruct(format!("unsupported unary op {other:?}")))
        }
    }
}

fn lower_builtin_call_expr(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    name: &str,
    args: &[GeneralExpr],
) -> Result<Value, JitMutatorError> {
    let cc = st.call_conv;
    let Some(builtin) = GeneralBuiltin::from_name(name) else {
        return Err(JitMutatorError::UnsupportedConstruct(format!("unknown builtin '{name}'")));
    };
    if builtin == GeneralBuiltin::HostFnVal && args.len() == 1 {
        if let GeneralExpr::Int(id) = args[0] {
            super::codegen::emit_clear_multi_rets_flag(b, st);
            let tagged = super::make_tagged(
                super::KIND_CLOSURE,
                super::fast_types::HOST_CLOSURE_BIT | (id as u32),
            );
            return Ok(b.ins().iconst(types::I64, tagged as i64));
        }
    }
    if builtin == GeneralBuiltin::Setmetatable {
        if let Some(fast) = try_lower_setmetatable_fast(b, st, args)? {
            return Ok(fast);
        }
    }
    if builtin == GeneralBuiltin::LuaflPatch {
        if let Some(fused) = try_lower_fused_patch_packed(b, st, args)? {
            return Ok(fused);
        }
    }
    let tail_multi = args.last().is_some_and(|e| {
        matches!(
            e,
            GeneralExpr::VarargFirst | GeneralExpr::Call { .. } | GeneralExpr::BuiltinCall { .. }
        )
    });
    if args.len() <= 4
        && !tail_multi
        && !matches!(builtin, GeneralBuiltin::Pcall | GeneralBuiltin::Xpcall)
    {
        if let Some(inlined) = try_emit_inline_fast_builtin(b, st, builtin, args)? {
            return Ok(inlined);
        }
        let b_diag = st.pending_diag;
        let nil = b.ins().iconst(types::I64, DYN_NIL as i64);
        let vals = super::codegen::vm_link::lower_expr_slice_rooted(b, st, args)?;
        let a0 = vals.first().copied().unwrap_or(nil);
        let a1 = vals.get(1).copied().unwrap_or(nil);
        let a2 = vals.get(2).copied().unwrap_or(nil);
        let a3 = vals.get(3).copied().unwrap_or(nil);
        st.pending_diag = b_diag;
        if let Some(leaf) =
            try_emit_direct_stream_leaf(b, st, builtin, args.len(), (a0, a1, a2, a3))
        {
            return Ok(leaf);
        }
        st.flush_pending_diag(b);
        let packed = ((args.len() as i64) << 32) | (builtin as u32 as i64);
        let p_arg = b.ins().iconst(types::I64, packed);
        let res = emit_call_ret(
            b,
            cc,
            jit_gen_builtin_call_reg as *const () as usize,
            &[st.ctx_ptr, p_arg, a0, a1, a2, a3],
        );
        if !is_infallible_reg_builtin(builtin) {
            check_abort_status(b, st);
            super::codegen::vm_link::emit_reload_if_setlocal_mutated(
                b,
                st.gc_shadow_slot,
                &st.gc_var_slots,
                &st.script_vars,
            );
        }
        return Ok(res);
    }
    let b_diag = st.pending_diag;
    let n_arg = emit_push_call_args(b, st, args)?;
    st.pending_diag = b_diag;
    st.flush_pending_diag(b);
    let b_id = b.ins().iconst(types::I64, builtin as u32 as i64);
    let res = emit_call_ret(
        b,
        cc,
        jit_gen_builtin_call as *const () as usize,
        &[st.ctx_ptr, b_id, n_arg],
    );
    check_abort_status(b, st);
    super::codegen::vm_link::emit_reload_if_setlocal_mutated(
        b,
        st.gc_shadow_slot,
        &st.gc_var_slots,
        &st.script_vars,
    );
    Ok(res)
}

fn lower_short_circuit_logical(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    op: &LuaTok,
    lhs: &GeneralExpr,
    rhs: &GeneralExpr,
) -> Result<Value, JitMutatorError> {
    let lv = lower_expr(b, st, lhs)?;
    let is_t = emit_is_truthy(b, lv);
    let (rhs_b, short_b, merge_b) = (b.create_block(), b.create_block(), b.create_block());
    b.append_block_param(merge_b, types::I64);
    if *op == LuaTok::KwAnd {
        b.ins().brif(is_t, rhs_b, &[], short_b, &[]);
    } else {
        b.ins().brif(is_t, short_b, &[], rhs_b, &[]);
    }
    b.switch_to_block(short_b);
    b.ins().jump(merge_b, &[BlockArg::Value(lv)]);
    b.switch_to_block(rhs_b);
    let rv = lower_expr(b, st, rhs)?;
    b.ins().jump(merge_b, &[BlockArg::Value(rv)]);
    b.switch_to_block(merge_b);
    Ok(b.block_params(merge_b)[0])
}

fn try_lower_fast_int_binary(
    b: &mut FunctionBuilder<'_>,
    op: &LuaTok,
    lv: Value,
    rv: Value,
) -> Option<Value> {
    match op {
        LuaTok::Plus => {
            let prefix = b.ins().iconst(types::I64, INT48_PREFIX_VAL as i64);
            let sum = b.ins().iadd(lv, rv);
            Some(b.ins().isub(sum, prefix))
        }
        LuaTok::Star => {
            let mask = b.ins().iconst(types::I64, INT48_PAYLOAD_MASK as i64);
            let l_raw = b.ins().band(lv, mask);
            let r_raw = b.ins().band(rv, mask);
            let prod = b.ins().imul(l_raw, r_raw);
            Some(emit_tag_nonneg_int48(b, prod))
        }
        LuaTok::Amp => Some(b.ins().band(lv, rv)),
        LuaTok::Pipe => Some(b.ins().bor(lv, rv)),
        LuaTok::Tilde => {
            let x = b.ins().bxor(lv, rv);
            Some(emit_tag_nonneg_int48(b, x))
        }
        _ => None,
    }
}

fn lower_binary(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    op: &LuaTok,
    lhs: &GeneralExpr,
    rhs: &GeneralExpr,
) -> Result<Value, JitMutatorError> {
    if *op == LuaTok::KwAnd || *op == LuaTok::KwOr {
        return lower_short_circuit_logical(b, st, op, lhs, rhs);
    }
    if *op == LuaTok::Concat {
        return super::codegen_ops::lower_concat_chain(b, st, lhs, rhs);
    }
    if matches!(op, LuaTok::EqEq | LuaTok::TildeEq) {
        let is_neq = *op == LuaTok::TildeEq;
        if let Some(c) = try_emit_inline_type_cmp_i8(b, st, is_neq, lhs, rhs)? {
            return Ok(emit_bool_from_i8(b, c));
        }
        if let Some(c) = try_emit_fast_eq_i8(b, st, is_neq, lhs, rhs)? {
            return Ok(emit_bool_from_i8(b, c));
        }
    }
    if let Some(c) = try_emit_f64_cmp_i8(b, st, op, lhs, rhs)? {
        return Ok(emit_bool_from_i8(b, c));
    }
    if let Some(c) = super::codegen::int_ssa::try_emit_i64_cmp_i8(b, st, op, lhs, rhs)? {
        return Ok(emit_bool_from_i8(b, c));
    }

    let op_diag = st.pending_diag;
    if let Some(fbits) = super::codegen::float_ssa::try_lower_f64_binary_bits(b, st, op, lhs, rhs)?
    {
        return Ok(fbits);
    }
    let lv = lower_expr(b, st, lhs)?;
    let root_flag = (super::codegen::vm_link::expr_may_gc_in(rhs, st)
        && super::codegen::loops::expr_may_be_unrooted_gc_val(lhs))
    .then(|| super::codegen::loops::emit_temp_root_push_if_heap(b, st, lv));
    let rv = lower_expr(b, st, rhs)?;
    if let Some(flag) = root_flag {
        super::codegen::loops::emit_temp_root_pop_if(b, st, flag);
    }
    st.pending_diag = op_diag;
    let hoisted_int_get = st.hoisted_table_arr.and_then(|(tv, kv, _)| {
        st.int_elem_tables.get(tv as usize).copied().unwrap_or(false).then_some((tv, kv))
    });
    let res_fast_int = expr_max_unboxed_int_with_hoisted(
        &GeneralExpr::Binary {
            op: op.clone(),
            lhs: Box::new(lhs.clone()),
            rhs: Box::new(rhs.clone()),
        },
        &st.nonneg_int_vars,
        hoisted_int_get,
        0,
    )
    .is_some();
    if res_fast_int {
        if let Some(fast) = try_lower_fast_int_binary(b, op, lv, rv) {
            return Ok(fast);
        }
    }
    if let Some(code) = match op {
        LuaTok::Plus => Some(0),
        LuaTok::Minus => Some(1),
        LuaTok::Star => Some(2),
        LuaTok::Slash => Some(3),
        _ => None,
    } {
        let prefer_f64 =
            matches!(lhs, GeneralExpr::FloatBits(_)) || matches!(rhs, GeneralExpr::FloatBits(_));
        return Ok(emit_inline_or_host_add_sub(b, st, lv, rv, code, prefer_f64));
    }
    if let Some(arith_code) = match op {
        LuaTok::FloorDiv => Some(4),
        LuaTok::Percent => Some(5),
        LuaTok::Caret => Some(6),
        _ => None,
    } {
        return Ok(emit_binary_divmod_or_pow(b, st, lv, rv, rhs, arith_code));
    }
    if let Some(bit_code) = match op {
        LuaTok::Amp => Some(0),
        LuaTok::Pipe => Some(1),
        LuaTok::Tilde => Some(2),
        LuaTok::Shl => Some(3),
        LuaTok::Shr => Some(4),
        _ => None,
    } {
        return Ok(emit_inline_or_host_bitop(b, st, lv, rv, bit_code));
    }
    if let Some(cmp_code) = cmp_op_code(op) {
        return Ok(emit_inline_or_host_cmp(b, st, lv, rv, cmp_code));
    }
    Err(JitMutatorError::UnsupportedConstruct(format!("unsupported binary operator {op:?}")))
}

fn emit_binary_divmod_or_pow(
    b: &mut FunctionBuilder<'_>,
    st: &GenClifState<'_>,
    lv: Value,
    rv: Value,
    rhs: &GeneralExpr,
    arith_code: i64,
) -> Value {
    if (arith_code == 4 || arith_code == 5)
        && matches!(rhs, GeneralExpr::Int(d) if *d >= 1 && (*d as u64) < (1u64 << 47))
    {
        if let GeneralExpr::Int(d) = rhs {
            return super::codegen_ops::emit_inline_or_host_divmod_const(
                b, st, lv, rv, *d, arith_code,
            );
        }
    }
    st.flush_pending_diag(b);
    let c_arg = b.ins().iconst(types::I64, arith_code);
    let res = emit_call_ret(
        b,
        st.call_conv,
        jit_gen_arith as *const () as usize,
        &[st.ctx_ptr, c_arg, lv, rv],
    );
    check_abort_status(b, st);
    res
}

pub(super) fn lower_table_get_expr(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    table: &GeneralExpr,
    key: &GeneralExpr,
) -> Result<Value, JitMutatorError> {
    if matches!(table, GeneralExpr::GetBuf) {
        let kv = lower_expr(b, st, key)?;
        let res = emit_call_ret(
            b,
            st.call_conv,
            jit_gen_buf_get as *const () as usize,
            &[st.ctx_ptr, kv],
        );
        check_abort_status(b, st);
        return Ok(res);
    }
    if let Some((h_tvar, h_kvar, arr_ptr)) = st.hoisted_table_arr {
        if matches!(
            (table, key),
            (GeneralExpr::Var(tv), GeneralExpr::Var(kv)) if *tv == h_tvar && *kv == h_kvar
        ) {
            let kv = b.use_var(st.script_vars[h_kvar as usize]);
            let one_dyn = b.ins().iconst(types::I64, encode_inline_int(1) as i64);
            let idx0 = b.ins().isub(kv, one_dyn);
            let tmp_7 = b.ins().ishl_imm_u(idx0, 3);
            let elem_addr = b.ins().iadd(arr_ptr, tmp_7);
            return Ok(b.ins().load(types::I64, MemFlagsData::trusted(), elem_addr, 0));
        }
    }
    let get_diag = st.pending_diag;
    if let GeneralExpr::ConstStr(sid) = key {
        let tv = lower_expr(b, st, table)?;
        st.pending_diag = get_diag;
        return Ok(emit_inline_or_host_map_get_const_str(b, st, tv, *sid));
    }
    let (tv, kv) = super::codegen::vm_link::lower_expr_pair_rooted(b, st, table, key)?;
    st.pending_diag = get_diag;
    Ok(emit_inline_or_host_table_get(b, st, tv, kv))
}

pub(super) fn lower_table_set_stmt(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    table: &GeneralExpr,
    key: &GeneralExpr,
    val: &GeneralExpr,
) -> Result<(), JitMutatorError> {
    if matches!(table, GeneralExpr::GetBuf) {
        let (kv, vv) = super::codegen::vm_link::lower_expr_pair_rooted(b, st, key, val)?;
        emit_call_void(
            b,
            st.call_conv,
            jit_gen_buf_set_byte as *const () as usize,
            &[st.ctx_ptr, kv, vv],
        );
        check_abort_status(b, st);
        return Ok(());
    }
    if let Some((h_tvar, h_kvar, arr_ptr)) = st.hoisted_table_arr {
        if matches!(
            (table, key),
            (GeneralExpr::Var(tv), GeneralExpr::Var(kv)) if *tv == h_tvar && *kv == h_kvar
        ) && expr_is_nonneg_small_int(val, &st.nonneg_int_vars)
        {
            let kv = b.use_var(st.script_vars[h_kvar as usize]);
            let vv = lower_expr(b, st, val)?;
            let one_dyn = b.ins().iconst(types::I64, encode_inline_int(1) as i64);
            let idx0 = b.ins().isub(kv, one_dyn);
            let tmp_8 = b.ins().ishl_imm_u(idx0, 3);
            let elem_addr = b.ins().iadd(arr_ptr, tmp_8);
            b.ins().store(MemFlagsData::trusted(), vv, elem_addr, 0);
            return Ok(());
        }
    }
    if let GeneralExpr::Binary { op: LuaTok::Plus, lhs, rhs } = key {
        let is_len_plus_1 = matches!(
            (&**lhs, &**rhs),
            (GeneralExpr::Unary { op: LuaTok::Hash, expr: inner }, GeneralExpr::Int(1))
            | (GeneralExpr::Int(1), GeneralExpr::Unary { op: LuaTok::Hash, expr: inner })
            if **inner == *table && matches!(table, GeneralExpr::Var(_) | GeneralExpr::Upval(_))
        );
        if is_len_plus_1 && !matches!(val, GeneralExpr::Nil) && !expr_may_call_or_mutate(val) {
            let (tv, vv) = super::codegen::vm_link::lower_expr_pair_rooted(b, st, table, val)?;
            emit_call_void(
                b,
                st.call_conv,
                jit_gen_table_append_one as *const () as usize,
                &[st.ctx_ptr, tv, vv],
            );
            check_abort_status(b, st);
            return Ok(());
        }
    }
    let set_diag = st.pending_diag;
    if let GeneralExpr::ConstStr(sid) = key {
        if !matches!(val, GeneralExpr::Nil) {
            let (tv, vv) = super::codegen::vm_link::lower_expr_pair_rooted(b, st, table, val)?;
            st.pending_diag = set_diag;
            emit_inline_or_host_map_set_const_str(b, st, tv, *sid, vv);
            return Ok(());
        }
    }
    let vals = super::codegen::vm_link::lower_expr_slice_rooted(
        b,
        st,
        &[table.clone(), key.clone(), val.clone()],
    )?;
    let (tv, kv, vv) = (vals[0], vals[1], vals[2]);
    st.pending_diag = set_diag;
    if matches!(key, GeneralExpr::ConstStr(_)) || matches!(val, GeneralExpr::Nil) {
        st.flush_pending_diag(b);
        emit_call_void(
            b,
            st.call_conv,
            jit_gen_table_set as *const () as usize,
            &[st.ctx_ptr, tv, kv, vv],
        );
        check_abort_status(b, st);
    } else {
        emit_inline_or_host_table_set(b, st, tv, kv, vv);
    }
    Ok(())
}

fn expr_may_call_or_mutate(expr: &GeneralExpr) -> bool {
    match expr {
        GeneralExpr::Call { .. } | GeneralExpr::BuiltinCall { .. } => true,
        GeneralExpr::SingleVal(inner) | GeneralExpr::Unary { expr: inner, .. } => {
            expr_may_call_or_mutate(inner)
        }
        GeneralExpr::Binary { lhs, rhs, .. } | GeneralExpr::TableGet { table: lhs, key: rhs } => {
            expr_may_call_or_mutate(lhs) || expr_may_call_or_mutate(rhs)
        }
        GeneralExpr::TableNew { array_items, map_items } => {
            array_items.iter().any(expr_may_call_or_mutate)
                || map_items
                    .iter()
                    .any(|(k, v)| expr_may_call_or_mutate(k) || expr_may_call_or_mutate(v))
        }
        _ => false,
    }
}
