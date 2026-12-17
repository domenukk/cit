//! Incremental Cranelift chunk linker for the stateful [`crate::lua::Lua`] VM and standalone
//! multi-argument [`crate::lua::LuaFunction`].

use std::collections::HashSet;

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    types, InstBuilder, MemFlagsData, StackSlot, StackSlotData, StackSlotKind, Value,
};
use cranelift_frontend::{FunctionBuilder, Variable};

use super::super::rebase::{
    collect_alloc_upval_cells, collect_program_frame_local_upvals, compute_proto_captured_upvals,
    filter_func_frame_local_upvals,
};
use super::{compile_single_func, validate, FuncCompileSpec, GeneralFuncIr, GeneralIrProgram};
use crate::jit::backend::ExecutableSlabSlot;
use crate::jit::mutator_jit::codegen::shared_cranelift_isa;
use crate::jit::mutator_jit::general::{GcShadowFrame, StaticTableTemplate, DYN_NIL};
use crate::jit::mutator_jit::{JitMutatorContext, JitMutatorError};

/// Allocate and push a stack-resident [`GcShadowFrame`] onto `ctx.gc_frame_head` for all boxed
/// local variables in a sub-function so mid-execution `collectgarbage()` sees every live local.
pub(super) fn setup_gc_shadow_frame(
    b: &mut FunctionBuilder<'_>,
    ctx_ptr: Value,
    skip: bool,
    proto_id: u32,
    is_f64_var: &[bool],
    is_i64_var: &[bool],
) -> (Option<StackSlot>, Vec<Option<u32>>) {
    let n_vars = is_f64_var.len();
    let mut gc_var_slots = vec![None; n_vars];
    if skip || n_vars == 0 {
        return (None, gc_var_slots);
    }
    let mut has_any = false;
    for (idx, (&is_f, &is_i)) in is_f64_var.iter().zip(is_i64_var.iter()).enumerate() {
        if !is_f && !is_i {
            gc_var_slots[idx] = Some(idx as u32);
            has_any = true;
        }
    }
    if !has_any {
        return (None, gc_var_slots);
    }
    let next_slot = n_vars as u32;
    let total_bytes = GcShadowFrame::HEADER_BYTES.saturating_add(next_slot.saturating_mul(8));
    let slot =
        b.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, total_bytes, 3));
    let prev = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        ctx_ptr,
        JitMutatorContext::GC_FRAME_HEAD_OFFSET,
    );
    b.ins().stack_store(types::I64, prev, slot, GcShadowFrame::PREV_OFFSET);
    let cnt = b.ins().iconst(types::I64, i64::from(next_slot));
    b.ins().stack_store(types::I64, cnt, slot, GcShadowFrame::COUNT_OFFSET);
    let slots_addr = b.ins().stack_addr(types::I64, slot, GcShadowFrame::HEADER_BYTES as i32);
    b.ins().stack_store(types::I64, slots_addr, slot, GcShadowFrame::SLOTS_PTR_OFFSET);
    let pid_v = b.ins().iconst(types::I32, proto_id as i64);
    b.ins().stack_store(types::I64, pid_v, slot, GcShadowFrame::PROTO_ID_OFFSET);
    let zero32 = b.ins().iconst(types::I32, 0);
    b.ins().stack_store(types::I64, zero32, slot, GcShadowFrame::FLAGS_OFFSET);
    let nil_val = b.ins().iconst(types::I64, DYN_NIL as i64);
    for s_idx in 0..next_slot {
        let off = (GcShadowFrame::HEADER_BYTES as i32) + (s_idx as i32) * 8;
        b.ins().stack_store(types::I64, nil_val, slot, off);
    }
    let frame_addr = b.ins().stack_addr(types::I64, slot, 0);
    b.ins().store(
        MemFlagsData::trusted(),
        frame_addr,
        ctx_ptr,
        JitMutatorContext::GC_FRAME_HEAD_OFFSET,
    );
    (Some(slot), gc_var_slots)
}

/// Reload boxed SSA locals if a callee or suspended-coroutine debugger called `debug.setlocal`.
pub(in super::super) fn emit_reload_if_setlocal_mutated(
    b: &mut FunctionBuilder<'_>,
    shadow_slot: Option<StackSlot>,
    gc_var_slots: &[Option<u32>],
    script_vars: &[Variable],
) {
    let Some(slot) = shadow_slot else {
        return;
    };
    let flags = b.ins().stack_load(types::I64, types::I32, slot, GcShadowFrame::FLAGS_OFFSET);
    let dirty = b.ins().band_imm_u(
        flags,
        i64::from(crate::jit::mutator_jit::general::vm_meta::GC_SHADOW_FLAG_MUTATED),
    );
    let is_dirty = b.ins().icmp_imm_s(IntCC::NotEqual, dirty, 0);
    let (reload_b, cont_b) = (b.create_block(), b.create_block());
    b.ins().brif(is_dirty, reload_b, &[], cont_b, &[]);
    b.switch_to_block(reload_b);
    let zero32 = b.ins().iconst(types::I32, 0);
    b.ins().stack_store(types::I64, zero32, slot, GcShadowFrame::FLAGS_OFFSET);
    for (var_id, slot_opt) in gc_var_slots.iter().enumerate() {
        if let Some(s_idx) = *slot_opt {
            let off = (GcShadowFrame::HEADER_BYTES as i32) + (s_idx as i32) * 8;
            let v = b.ins().stack_load(types::I64, types::I64, slot, off);
            b.def_var(script_vars[var_id], v);
        }
    }
    b.ins().jump(cont_b, &[]);
    b.switch_to_block(cont_b);
}

/// Pop the active [`GcShadowFrame`] from `ctx.gc_frame_head` on function return or abort.
#[inline]
pub(super) fn pop_gc_shadow_frame(
    b: &mut FunctionBuilder<'_>,
    ctx_ptr: Value,
    shadow_slot: Option<StackSlot>,
) {
    let Some(slot) = shadow_slot else {
        return;
    };
    let prev = b.ins().stack_load(types::I64, types::I64, slot, GcShadowFrame::PREV_OFFSET);
    b.ins().store(MemFlagsData::trusted(), prev, ctx_ptr, JitMutatorContext::GC_FRAME_HEAD_OFFSET);
}

/// Compiled sub-function batch produced by [`compile_rebased_sub_funcs`].
pub(crate) struct CompiledSubFuncBatch {
    /// Owned W^X executable slab slots parallel to `ir.sub_funcs` (`None` for pruned empty stubs).
    pub(crate) slots: Vec<Option<ExecutableSlabSlot>>,
    /// Native `extern "C" fn(*mut JitMutatorContext, u64, u64, u64, u64, u64) -> u64` entry
    /// addresses for `ir.sub_funcs` (`0` for pruned empty stubs).
    pub(crate) fn_ptrs: Vec<usize>,
    /// Per-sub-function `is_vararg` flag.
    pub(crate) is_vararg: Vec<bool>,
    /// Per-sub-function `slow_call` flag (`is_vararg || !local_upvals.is_empty() || !param_upvals.is_empty()`).
    pub(crate) is_slow_call: Vec<bool>,
    /// Minimal dynamic upvalue IDs captured by each sub-function.
    pub(crate) captured_upvals: Vec<Vec<u32>>,
}

/// Validate and compile all active `ir.sub_funcs` in a single batched W^X slab publication.
pub(crate) fn compile_rebased_sub_funcs(
    ir: &GeneralIrProgram,
    arena_consts: &[Vec<u8>],
    dedup_const_str_count: usize,
    static_tables: &mut Vec<StaticTableTemplate>,
    proto_base: u32,
    chunk_upval_base: Option<u32>,
) -> Result<CompiledSubFuncBatch, JitMutatorError> {
    validate::validate_general_program_rebased(ir, arena_consts.len(), proto_base)?;
    let isa = shared_cranelift_isa()?;
    let call_conv = isa.default_call_conv();

    let mut frame_local_upvals = collect_program_frame_local_upvals(ir);
    if let Some(ub) = chunk_upval_base {
        frame_local_upvals.extend(ub..ir.num_upvalues);
    }
    let captured_upvals =
        compute_proto_captured_upvals(&ir.sub_funcs, &frame_local_upvals, proto_base);
    let proto_needs_env: Vec<bool> = captured_upvals.iter().map(|v| !v.is_empty()).collect();

    let mut compiled_blobs: Vec<(usize, Vec<u8>)> = Vec::with_capacity(ir.sub_funcs.len());
    let mut is_vararg = Vec::with_capacity(ir.sub_funcs.len());
    let mut is_slow_call = Vec::with_capacity(ir.sub_funcs.len());

    for (idx, sub_fn) in ir.sub_funcs.iter().enumerate() {
        is_vararg.push(sub_fn.is_vararg);
        is_slow_call.push(
            sub_fn.is_vararg
                || !sub_fn.local_upvals.is_empty()
                || !sub_fn.param_upvals.is_empty()
                || super::super::stmts_have_tail_call(&sub_fn.stmts),
        );
        let is_empty_stub = sub_fn.stmts.is_empty()
            && sub_fn.local_upvals.is_empty()
            && sub_fn.param_upvals.is_empty();
        if is_empty_stub {
            continue;
        }
        let (sub_local, _) = filter_func_frame_local_upvals(sub_fn, &frame_local_upvals);
        let spec = FuncCompileSpec {
            func_ir: sub_fn,
            num_upvalues: ir.num_upvalues,
            frame_local_upvals: &sub_local,
            inline_consts: Some(arena_consts),
            dedup_inline_const_count: dedup_const_str_count.min(arena_consts.len()),
            proto_base,
            proto_needs_env: &proto_needs_env,
            is_main: false,
            has_active_subs: true,
            func_idx: proto_base.saturating_add(idx as u32).saturating_add(1),
        };
        let code = compile_single_func(isa.as_ref(), call_conv, &spec, Some(static_tables))?;
        compiled_blobs.push((idx, code));
    }

    let mut fn_ptrs = vec![0usize; ir.sub_funcs.len()];
    let mut slots: Vec<Option<ExecutableSlabSlot>> =
        (0..ir.sub_funcs.len()).map(|_| None).collect();
    if compiled_blobs.is_empty() {
        return Ok(CompiledSubFuncBatch {
            slots,
            fn_ptrs,
            is_vararg,
            is_slow_call,
            captured_upvals,
        });
    }
    let slices: Vec<&[u8]> = compiled_blobs.iter().map(|(_, b)| b.as_slice()).collect();
    let published = ExecutableSlabSlot::new_batch(&slices)
        .map_err(|e| JitMutatorError::CodegenError(e.to_string()))?;
    for ((idx, _), slot) in compiled_blobs.into_iter().zip(published) {
        fn_ptrs[idx] = slot.as_ptr() as usize;
        slots[idx] = Some(slot);
    }
    Ok(CompiledSubFuncBatch { slots, fn_ptrs, is_vararg, is_slow_call, captured_upvals })
}

/// Compile a single Tier-0 interpreted sub-function on-demand when its invocation counter crosses
/// `LuaConfig::jit_threshold`, publishing it into its own W^X [`ExecutableSlabSlot`].
pub(crate) fn compile_single_promoted_sub_func(
    sub_fn: &GeneralFuncIr,
    num_upvalues: u32,
    captured_upvals: &[u32],
    arena_consts: &[Vec<u8>],
    dedup_const_str_count: usize,
    static_tables: &mut Vec<StaticTableTemplate>,
    global_proto_id: u32,
) -> Result<ExecutableSlabSlot, JitMutatorError> {
    super::super::validate::validate_single_func_ir(
        sub_fn,
        num_upvalues,
        arena_consts.len().max(dedup_const_str_count),
        0,
        usize::MAX / 2,
        false,
    )?;
    let isa = shared_cranelift_isa()?;
    let call_conv = isa.default_call_conv();
    let mut frame_local: HashSet<u32> = captured_upvals
        .iter()
        .copied()
        .chain(sub_fn.local_upvals.iter().copied())
        .chain(sub_fn.param_upvals.iter().map(|&(_, u)| u))
        .collect();
    collect_alloc_upval_cells(&sub_fn.stmts, &mut frame_local);
    let spec = FuncCompileSpec {
        func_ir: sub_fn,
        num_upvalues,
        frame_local_upvals: &frame_local,
        inline_consts: Some(arena_consts),
        dedup_inline_const_count: dedup_const_str_count.min(arena_consts.len()),
        proto_base: 0,
        proto_needs_env: &[],
        is_main: false,
        has_active_subs: true,
        func_idx: global_proto_id.saturating_add(1),
    };
    let code = compile_single_func(isa.as_ref(), call_conv, &spec, Some(static_tables))?;
    ExecutableSlabSlot::new(&code).map_err(|e| JitMutatorError::CodegenError(e.to_string()))
}

fn lower_main_return_stmt(
    b: &mut FunctionBuilder<'_>,
    st: &mut super::GenClifState<'_>,
    exprs: &[super::super::GeneralExpr],
) -> Result<(), JitMutatorError> {
    use super::super::GeneralExpr;
    use cranelift_codegen::ir::BlockArg;
    let cc = st.call_conv;
    let Some(first) = exprs.first() else {
        let nil_v = b.ins().iconst(types::I64, super::super::DYN_NIL as i64);
        super::emit_call_void(
            b,
            cc,
            super::super::runtime::jit_gen_set_buf as *const () as usize,
            &[st.ctx_ptr, nil_v],
        );
        let z = b.ins().iconst(types::I64, 0);
        b.ins().jump(st.return_block, &[BlockArg::Value(z)]);
        return Ok(());
    };
    if matches!(first, GeneralExpr::Nil) {
        let nil_v = b.ins().iconst(types::I64, super::super::DYN_NIL as i64);
        super::emit_call_void(
            b,
            cc,
            super::super::runtime::jit_gen_set_buf as *const () as usize,
            &[st.ctx_ptr, nil_v],
        );
        let z = b.ins().iconst(types::I64, 0);
        b.ins().jump(st.return_block, &[BlockArg::Value(z)]);
        return Ok(());
    }
    let _ = super::super::codegen_expr::try_emit_fast_buf_return(b, st, exprs);
    let mut direct_w_ret = false;
    if exprs.len() == 1 {
        if let GeneralExpr::BuiltinCall { name, args } = first {
            if args.len() == 1
                && !matches!(
                    args[0],
                    GeneralExpr::VarargFirst
                        | GeneralExpr::Call { .. }
                        | GeneralExpr::BuiltinCall { .. }
                )
                && super::super::runtime_builtins::GeneralBuiltin::from_name(name)
                    == Some(super::super::runtime_builtins::GeneralBuiltin::LuaflWFinish)
            {
                let id_v = super::lower_expr(b, st, &args[0])?;
                super::emit_call_void(
                    b,
                    cc,
                    super::super::stream_codecs::jit_gen_w_finish_to_buf_fast as *const () as usize,
                    &[st.ctx_ptr, id_v],
                );
                direct_w_ret = true;
            }
        }
    }
    if !direct_w_ret {
        let v = super::lower_expr(b, st, first)?;
        super::emit_call_void(
            b,
            cc,
            super::super::runtime::jit_gen_set_buf as *const () as usize,
            &[st.ctx_ptr, v],
        );
        if let Some(second) = exprs.get(1) {
            let ir_v = super::lower_expr(b, st, second)?;
            super::emit_call_void(
                b,
                cc,
                super::super::stream_codecs::jit_gen_set_ir_return as *const () as usize,
                &[st.ctx_ptr, ir_v],
            );
        }
    }
    let cur_mut = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::MUTATED_OFFSET,
    );
    b.ins().jump(st.return_block, &[BlockArg::Value(cur_mut)]);
    Ok(())
}

pub(super) fn lower_return_stmt(
    b: &mut FunctionBuilder<'_>,
    st: &mut super::GenClifState<'_>,
    exprs: &[super::super::GeneralExpr],
) -> Result<(), JitMutatorError> {
    use super::super::GeneralExpr;
    use cranelift_codegen::ir::BlockArg;
    let cc = st.call_conv;
    if st.is_main {
        lower_main_return_stmt(b, st, exprs)?;
    } else if exprs.is_empty() {
        super::emit_zero_multi_rets_flag(b, st);
        let nil = b.ins().iconst(types::I64, DYN_NIL as i64);
        b.ins().jump(st.return_block, &[BlockArg::Value(nil)]);
    } else {
        let last_is_multi = exprs.last().is_some_and(|e| {
            matches!(
                e,
                GeneralExpr::Call { .. }
                    | GeneralExpr::BuiltinCall { .. }
                    | GeneralExpr::VarargFirst
            )
        });
        if exprs.len() == 1 {
            let v0 = super::lower_expr(b, st, &exprs[0])?;
            if !last_is_multi {
                super::emit_clear_multi_rets_flag(b, st);
            }
            b.ins().jump(st.return_block, &[BlockArg::Value(v0)]);
        } else {
            let vals = lower_expr_slice_rooted(b, st, exprs)?;
            if last_is_multi {
                for &v in vals.iter().skip(1).rev() {
                    super::emit_call_void(
                        b,
                        cc,
                        super::super::runtime::jit_gen_prepend_multi_ret as *const () as usize,
                        &[st.ctx_ptr, v],
                    );
                }
            } else {
                for (i, &v) in vals.iter().skip(1).enumerate() {
                    let clear = b.ins().iconst(types::I64, i64::from(i == 0));
                    super::emit_call_void(
                        b,
                        cc,
                        super::super::runtime::jit_gen_push_multi_ret as *const () as usize,
                        &[st.ctx_ptr, clear, v],
                    );
                }
            }
            b.ins().jump(st.return_block, &[BlockArg::Value(vals[0])]);
        }
    }
    let next_b = b.create_block();
    b.switch_to_block(next_b);
    Ok(())
}

pub(super) fn lower_tail_call_stmt(
    b: &mut FunctionBuilder<'_>,
    st: &mut super::GenClifState<'_>,
    callee: &super::super::GeneralExpr,
    args: &[super::super::GeneralExpr],
) -> Result<(), JitMutatorError> {
    use super::super::GeneralExpr;
    use cranelift_codegen::ir::BlockArg;
    if st.is_main {
        return lower_return_stmt(
            b,
            st,
            &[GeneralExpr::Call { callee: Box::new(callee.clone()), args: args.to_vec() }],
        );
    }
    let cc = st.call_conv;
    let fn_val = super::lower_expr(b, st, callee)?;
    let args_may_gc = args.iter().any(expr_may_gc);
    let tail_multi = args.last().is_some_and(|e| {
        matches!(
            e,
            GeneralExpr::VarargFirst | GeneralExpr::Call { .. } | GeneralExpr::BuiltinCall { .. }
        )
    });
    if args.len() <= 3 && !tail_multi {
        let root_fn = (args_may_gc && expr_may_be_unrooted_gc_val(callee))
            .then(|| emit_temp_root_push_if_heap(b, st, fn_val));
        let eval_args = lower_expr_slice_rooted(b, st, args)?;
        if let Some(flag) = root_fn {
            emit_temp_root_pop_if(b, st, flag);
        }
        let nil = b.ins().iconst(types::I64, DYN_NIL as i64);
        let a0 = eval_args.first().copied().unwrap_or(nil);
        let a1 = eval_args.get(1).copied().unwrap_or(nil);
        let a2 = eval_args.get(2).copied().unwrap_or(nil);
        let n_arg = b.ins().iconst(types::I64, args.len() as i64);
        super::emit_call_void(
            b,
            cc,
            super::super::runtime::jit_gen_prepare_tail_call_reg as *const () as usize,
            &[st.ctx_ptr, fn_val, n_arg, a0, a1, a2],
        );
    } else {
        let root_fn = (args_may_gc && expr_may_be_unrooted_gc_val(callee))
            .then(|| emit_temp_root_push_if_heap(b, st, fn_val));
        let n_arg = super::emit_push_call_args(b, st, args)?;
        if let Some(flag) = root_fn {
            emit_temp_root_pop_if(b, st, flag);
        }
        super::emit_call_void(
            b,
            cc,
            super::super::runtime::jit_gen_prepare_tail_call as *const () as usize,
            &[st.ctx_ptr, fn_val, n_arg],
        );
    }
    let nil = b.ins().iconst(types::I64, DYN_NIL as i64);
    b.ins().jump(st.return_block, &[BlockArg::Value(nil)]);
    let next_b = b.create_block();
    b.switch_to_block(next_b);
    Ok(())
}

use super::super::fast_types::{GC_TAG_RANGE_LEN, GC_TAG_RANGE_START};

const _: () = {
    use super::super::{
        make_tagged, DYN_FALSE, DYN_TRUE, INT48_PREFIX_VAL, KIND_STR, KIND_USERDATA,
    };
    assert!(DYN_NIL.wrapping_sub(GC_TAG_RANGE_START) >= GC_TAG_RANGE_LEN);
    assert!(DYN_FALSE.wrapping_sub(GC_TAG_RANGE_START) >= GC_TAG_RANGE_LEN);
    assert!(DYN_TRUE.wrapping_sub(GC_TAG_RANGE_START) >= GC_TAG_RANGE_LEN);
    assert!(INT48_PREFIX_VAL.wrapping_sub(GC_TAG_RANGE_START) >= GC_TAG_RANGE_LEN);
    assert!(make_tagged(KIND_STR, 0).wrapping_sub(GC_TAG_RANGE_START) < GC_TAG_RANGE_LEN);
    assert!(
        make_tagged(KIND_USERDATA, u32::MAX).wrapping_sub(GC_TAG_RANGE_START) < GC_TAG_RANGE_LEN
    );
};

/// Returns `true` if evaluating `expr` can trigger an in-place garbage collection cycle.
#[inline]
pub(in super::super) fn expr_may_gc(expr: &super::super::GeneralExpr) -> bool {
    super::super::expr_may_gc(expr)
}

/// Returns `false` when `expr` statically evaluates to a non-GC scalar or pinned constant string.
#[inline]
pub(in super::super) fn expr_may_be_unrooted_gc_val(expr: &super::super::GeneralExpr) -> bool {
    use super::super::GeneralExpr;
    match expr {
        GeneralExpr::Nil
        | GeneralExpr::Bool(_)
        | GeneralExpr::FloatBits(_)
        | GeneralExpr::ConstStr(_)
        | GeneralExpr::GetMaxSize => false,
        GeneralExpr::Int(i) => !super::super::fits_inline_int(*i),
        GeneralExpr::SingleVal(inner) => expr_may_be_unrooted_gc_val(inner),
        _ => true,
    }
}

#[inline]
pub(in super::super) fn emit_temp_root_push(
    b: &mut FunctionBuilder<'_>,
    st: &super::GenClifState<'_>,
    val: Value,
) {
    super::emit_call_void(
        b,
        st.call_conv,
        super::super::runtime::jit_gen_temp_root_push as *const () as usize,
        &[st.ctx_ptr, val],
    );
}

/// Push `val` onto `c_temp_args` only when `val` carries a collectable GC-managed tag, skipping
/// all scalars (`f64`, `int48`, `nil`, `bool`) and static non-collectable builtin/host closures
/// (`BUILTIN_CLOSURE_BIT | HOST_CLOSURE_BIT`). All Lua closures (`CLOSURE_INST_BIT`, bare dynamic
/// `proto_id`, `CORO_WRAP_BIT`, `ITER_CLOSURE_BIT`, `IO_LINES_CLOSURE_BIT`) remain rooted.
#[inline]
pub(in super::super) fn emit_temp_root_push_if_collectable_callee(
    b: &mut FunctionBuilder<'_>,
    st: &super::GenClifState<'_>,
    val: Value,
) -> Value {
    use super::super::fast_types::{BUILTIN_CLOSURE_BIT, CLOSURE_TAG_HI_S, HOST_CLOSURE_BIT};
    use cranelift_codegen::ir::condcodes::IntCC;
    const NON_COLLECTABLE_CLOSURE_BITS: i64 = (BUILTIN_CLOSURE_BIT | HOST_CLOSURE_BIT) as i64;
    let start = b.ins().iconst(types::I64, GC_TAG_RANGE_START as i64);
    let span = b.ins().iconst(types::I64, GC_TAG_RANGE_LEN as i64);
    let off = b.ins().isub(val, start);
    let is_heap = b.ins().icmp(IntCC::UnsignedLessThan, off, span);
    let tag_hi = b.ins().sshr_imm_u(val, 32);
    let is_cls = b.ins().icmp_imm_s(IntCC::Equal, tag_hi, CLOSURE_TAG_HI_S);
    let static_bits = b.ins().band_imm_u(val, NON_COLLECTABLE_CLOSURE_BITS);
    let is_non_collectable = b.ins().icmp_imm_s(IntCC::NotEqual, static_bits, 0);
    let skip_static = b.ins().band(is_cls, is_non_collectable);
    let one_i8 = b.ins().iconst(types::I8, 1);
    let not_skip = b.ins().bxor(skip_static, one_i8);
    let needs_push = b.ins().band(is_heap, not_skip);
    let (push_b, done_b) = (b.create_block(), b.create_block());
    b.ins().brif(needs_push, push_b, &[], done_b, &[]);
    b.switch_to_block(push_b);
    emit_temp_root_push(b, st, val);
    b.ins().jump(done_b, &[]);
    b.switch_to_block(done_b);
    needs_push
}

/// Push `val` onto `c_temp_args` only when `val` carries a GC-managed heap tag (skipping FFI for
/// all `f64`, `int48`, `nil`, and `bool` values), returning the `I8` predicate for pairing with
/// [`emit_temp_root_pop_if`].
#[inline]
pub(in super::super) fn emit_temp_root_push_if_heap(
    b: &mut FunctionBuilder<'_>,
    st: &super::GenClifState<'_>,
    val: Value,
) -> Value {
    use cranelift_codegen::ir::condcodes::IntCC;
    let start = b.ins().iconst(types::I64, GC_TAG_RANGE_START as i64);
    let span = b.ins().iconst(types::I64, GC_TAG_RANGE_LEN as i64);
    let off = b.ins().isub(val, start);
    let is_heap = b.ins().icmp(IntCC::UnsignedLessThan, off, span);
    let (push_b, done_b) = (b.create_block(), b.create_block());
    b.ins().brif(is_heap, push_b, &[], done_b, &[]);
    b.switch_to_block(push_b);
    emit_temp_root_push(b, st, val);
    b.ins().jump(done_b, &[]);
    b.switch_to_block(done_b);
    is_heap
}

/// Pop 1 temporary GC root iff `pushed_flag` returned by [`emit_temp_root_push_if_heap`] is nonzero.
#[inline]
pub(in super::super) fn emit_temp_root_pop_if(
    b: &mut FunctionBuilder<'_>,
    st: &super::GenClifState<'_>,
    pushed_flag: Value,
) {
    let (pop_b, done_b) = (b.create_block(), b.create_block());
    b.ins().brif(pushed_flag, pop_b, &[], done_b, &[]);
    b.switch_to_block(pop_b);
    emit_temp_root_pop(b, st, 1);
    b.ins().jump(done_b, &[]);
    b.switch_to_block(done_b);
}

/// Returns `true` if `expr` is guaranteed to evaluate to an exact integer (`i64`) with zero
/// metamethod dispatch and zero GC allocations in `st` (safe for bitwise ops `~ & | << >>`).
fn expr_is_known_int_no_gc(expr: &super::super::GeneralExpr, st: &super::GenClifState<'_>) -> bool {
    use super::super::GeneralExpr;
    use crate::jit::mutator_jit::lua_parser::LuaTok;
    match expr {
        GeneralExpr::Int(_) | GeneralExpr::GetMaxSize => true,
        GeneralExpr::Var(v) => {
            let idx = *v as usize;
            st.is_i64_var.get(idx).copied().unwrap_or(false)
                || st.nonneg_int_vars.get(idx).is_some_and(Option::is_some)
        }
        GeneralExpr::SingleVal(inner) => expr_is_known_int_no_gc(inner, st),
        GeneralExpr::Unary { op: LuaTok::Minus | LuaTok::Tilde, expr: inner } => {
            expr_is_known_int_no_gc(inner, st)
        }
        GeneralExpr::Binary {
            op:
                LuaTok::Plus
                | LuaTok::Minus
                | LuaTok::Star
                | LuaTok::FloorDiv
                | LuaTok::Percent
                | LuaTok::Amp
                | LuaTok::Pipe
                | LuaTok::Tilde
                | LuaTok::Shl
                | LuaTok::Shr,
            lhs,
            rhs,
        } => expr_is_known_int_no_gc(lhs, st) && expr_is_known_int_no_gc(rhs, st),
        _ => false,
    }
}

/// Returns `true` if `expr` is guaranteed to evaluate to a primitive number (`i64`/`f64`) with
/// zero metamethod dispatch and zero GC allocations in `st`.
fn expr_is_known_numeric_no_gc(
    expr: &super::super::GeneralExpr,
    st: &super::GenClifState<'_>,
) -> bool {
    use super::super::GeneralExpr;
    use crate::jit::mutator_jit::lua_parser::LuaTok;
    match expr {
        GeneralExpr::Int(_) | GeneralExpr::FloatBits(_) | GeneralExpr::GetMaxSize => true,
        GeneralExpr::Var(v) => {
            let idx = *v as usize;
            st.is_f64_var.get(idx).copied().unwrap_or(false)
                || st.is_i64_var.get(idx).copied().unwrap_or(false)
                || st.nonneg_int_vars.get(idx).is_some_and(Option::is_some)
        }
        GeneralExpr::SingleVal(inner) => expr_is_known_numeric_no_gc(inner, st),
        GeneralExpr::Unary { op: LuaTok::Minus, expr: inner } => {
            expr_is_known_numeric_no_gc(inner, st)
        }
        GeneralExpr::Unary { op: LuaTok::Tilde, expr: inner } => expr_is_known_int_no_gc(inner, st),
        GeneralExpr::Binary {
            op:
                LuaTok::Plus
                | LuaTok::Minus
                | LuaTok::Star
                | LuaTok::Slash
                | LuaTok::FloorDiv
                | LuaTok::Percent
                | LuaTok::Caret,
            lhs,
            rhs,
        } => expr_is_known_numeric_no_gc(lhs, st) && expr_is_known_numeric_no_gc(rhs, st),
        GeneralExpr::Binary {
            op: LuaTok::Amp | LuaTok::Pipe | LuaTok::Tilde | LuaTok::Shl | LuaTok::Shr,
            lhs,
            rhs,
        } => expr_is_known_int_no_gc(lhs, st) && expr_is_known_int_no_gc(rhs, st),
        _ => false,
    }
}

/// Refined GC-possibility check using Cranelift SSA scalar/numeric variable facts from `st`.
pub(in super::super) fn expr_may_gc_in(
    expr: &super::super::GeneralExpr,
    st: &super::GenClifState<'_>,
) -> bool {
    use super::super::GeneralExpr;
    use crate::jit::mutator_jit::lua_parser::LuaTok;
    if expr_is_known_numeric_no_gc(expr, st) {
        return false;
    }
    match expr {
        GeneralExpr::SingleVal(inner) => expr_may_gc_in(inner, st),
        GeneralExpr::Unary { op: LuaTok::KwNot, expr: inner } => expr_may_gc_in(inner, st),
        GeneralExpr::Binary { op: LuaTok::KwAnd | LuaTok::KwOr, lhs, rhs } => {
            expr_may_gc_in(lhs, st) || expr_may_gc_in(rhs, st)
        }
        GeneralExpr::Binary {
            op:
                LuaTok::EqEq | LuaTok::TildeEq | LuaTok::Lt | LuaTok::LtEq | LuaTok::Gt | LuaTok::GtEq,
            lhs,
            rhs,
        } if expr_is_known_numeric_no_gc(lhs, st) && expr_is_known_numeric_no_gc(rhs, st) => false,
        _ => expr_may_gc(expr),
    }
}

/// Returns `true` when `expr` is already guaranteed GC-safe across sibling evaluation without
/// pushing a temporary root: either a non-GC scalar/pinned constant, an unboxed `i64`/`f64`
/// local, or a local `Var(v)` mirrored in the active `GcShadowFrame` (any `debug.setlocal`
/// overwrite — same-frame or parent-frame — pins the displaced old value in
/// `arena.gc_state.setlocal_pinned_old` until that frame exits).
#[inline]
pub(in super::super) fn expr_is_already_rooted_in(
    expr: &super::super::GeneralExpr,
    st: &super::GenClifState<'_>,
) -> bool {
    use super::super::GeneralExpr;
    if !expr_may_be_unrooted_gc_val(expr) {
        return true;
    }
    match expr {
        GeneralExpr::SingleVal(inner) => expr_is_already_rooted_in(inner, st),
        GeneralExpr::Var(v) => {
            let idx = *v as usize;
            st.is_i64_var.get(idx).copied().unwrap_or(false)
                || st.is_f64_var.get(idx).copied().unwrap_or(false)
                || st.gc_var_slots.get(idx).is_some_and(Option::is_some)
        }
        _ => false,
    }
}

/// Evaluate `exprs` left-to-right while rooting any earlier GC-managed intermediate values across
/// subsequent GC-capable sibling expressions.
pub(in super::super) fn lower_expr_refs_rooted(
    b: &mut FunctionBuilder<'_>,
    st: &mut super::GenClifState<'_>,
    exprs: &[&super::super::GeneralExpr],
) -> Result<Vec<Value>, JitMutatorError> {
    let mut vals = Vec::with_capacity(exprs.len());
    let mut root_flags = Vec::new();
    for (idx, &e) in exprs.iter().enumerate() {
        let v = super::lower_expr(b, st, e)?;
        let later_may_gc = exprs[(idx + 1)..].iter().any(|&later| expr_may_gc_in(later, st));
        if later_may_gc && !expr_is_already_rooted_in(e, st) {
            root_flags.push(emit_temp_root_push_if_heap(b, st, v));
        }
        vals.push(v);
    }
    for flag in root_flags.into_iter().rev() {
        emit_temp_root_pop_if(b, st, flag);
    }
    Ok(vals)
}

/// Evaluate `exprs` left-to-right while rooting any earlier GC-managed intermediate values across
/// subsequent GC-capable sibling expressions.
pub(in super::super) fn lower_expr_slice_rooted(
    b: &mut FunctionBuilder<'_>,
    st: &mut super::GenClifState<'_>,
    exprs: &[super::super::GeneralExpr],
) -> Result<Vec<Value>, JitMutatorError> {
    let refs: Vec<&super::super::GeneralExpr> = exprs.iter().collect();
    lower_expr_refs_rooted(b, st, &refs)
}

/// Evaluate `(first, second)` left-to-right, rooting `first` across `second` when needed.
#[inline]
pub(in super::super) fn lower_expr_pair_rooted(
    b: &mut FunctionBuilder<'_>,
    st: &mut super::GenClifState<'_>,
    first: &super::super::GeneralExpr,
    second: &super::super::GeneralExpr,
) -> Result<(Value, Value), JitMutatorError> {
    let v0 = super::lower_expr(b, st, first)?;
    let flag = (expr_may_gc_in(second, st) && !expr_is_already_rooted_in(first, st))
        .then(|| emit_temp_root_push_if_heap(b, st, v0));
    let v1 = super::lower_expr(b, st, second)?;
    if let Some(f) = flag {
        emit_temp_root_pop_if(b, st, f);
    }
    Ok((v0, v1))
}

#[inline]
pub(in super::super) fn emit_temp_root_pop(
    b: &mut FunctionBuilder<'_>,
    st: &super::GenClifState<'_>,
    count: usize,
) {
    if count > 0 {
        let c = b.ins().iconst(types::I64, count as i64);
        super::emit_call_void(
            b,
            st.call_conv,
            super::super::runtime::jit_gen_temp_root_pop as *const () as usize,
            &[st.ctx_ptr, c],
        );
    }
}
