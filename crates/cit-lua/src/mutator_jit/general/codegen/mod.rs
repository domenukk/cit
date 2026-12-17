//! Multi-function Cranelift native code generator for `boajit::jit::mutator_jit::general`.

mod fast_self_rec;
pub(super) mod float_ssa;
pub(super) mod int_ssa;
pub(super) mod loops;
mod str_builder;
mod table_loop_fast;
pub(crate) mod vm_link;

use super::validate;

pub(super) use self::loops::{
    emit_both_int48, emit_fits_int48, emit_is_int48, emit_push_call_args, emit_tag_int48,
    emit_tag_nonneg_int48, emit_unbox_int48, lower_expr, lower_forprep_with_vals,
};
use self::loops::{lower_for_in, lower_for_range};

use std::collections::HashSet;

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    types, AbiParam, Block as ClifBlock, BlockArg, InstBuilder, MemFlagsData, Signature, StackSlot,
    Value,
};
use cranelift_codegen::isa::CallConv;
use cranelift_frontend::{FunctionBuilder, Variable};

use super::metatables::{
    jit_gen_alloc_local_upval, jit_gen_bit_patch_fast, jit_gen_close_var,
    jit_gen_unwind_upval_trail,
};
use super::runtime::{
    jit_gen_get_arg, jit_gen_get_multi_ret, jit_gen_set_buf, jit_gen_upval_get, jit_gen_upval_set,
};
use super::{
    GeneralAssignTarget, GeneralExpr, GeneralFuncIr, GeneralIrProgram, GeneralStmt, DYN_FALSE,
    DYN_NIL, DYN_TRUE, FALSY_CLEAR_BIT32_MASK,
};
use crate::jit::backend::ExecutableSlabSlot;
use crate::jit::mutator_jit::codegen::{
    compile_clif_function_with_scratch, import_i64_sig, shared_cranelift_isa,
};
use crate::jit::mutator_jit::{
    CompiledJitMutator, JitMutatorContext, JitMutatorError, JIT_STATUS_TIMEOUT,
};

pub(super) use super::codegen_ops::{
    emit_inline_or_host_add_sub, emit_inline_or_host_bitop, emit_inline_or_host_cmp,
};

type PublishedProgramSlots = (ExecutableSlabSlot, Vec<Option<ExecutableSlabSlot>>, Vec<usize>);

struct FuncCompileSpec<'a> {
    func_ir: &'a GeneralFuncIr,
    num_upvalues: u32,
    frame_local_upvals: &'a HashSet<u32>,
    inline_consts: Option<&'a [Vec<u8>]>,
    dedup_inline_const_count: usize,
    proto_base: u32,
    proto_needs_env: &'a [bool],
    is_main: bool,
    has_active_subs: bool,
    func_idx: u32,
}

pub(super) struct GenClifState<'a> {
    pub(super) ctx_ptr: Value,
    pub(super) num_params: u32,
    pub(super) num_upvalues: u32,
    pub(super) is_main: bool,
    pub(super) unaliased_buf: bool,
    pub(super) inline_consts: Option<&'a [Vec<u8>]>,
    pub(super) dedup_inline_const_count: usize,
    pub(super) static_tables: Option<&'a mut Vec<super::StaticTableTemplate>>,
    pub(super) proto_base: u32,
    pub(super) proto_needs_env: &'a [bool],
    pub(super) frame_local_upvals: HashSet<u32>,
    pub(super) script_vars: Vec<Variable>,
    pub(super) is_f64_var: Vec<bool>,
    pub(super) f64_vars: Vec<Option<Variable>>,
    pub(super) is_i64_var: Vec<bool>,
    pub(super) i64_vars: Vec<Option<Variable>>,
    pub(super) loop_str_builders: Vec<Option<Variable>>,
    pub(super) gc_shadow_slot: Option<StackSlot>,
    pub(super) gc_var_slots: Vec<Option<u32>>,
    pub(super) trail_mark: Option<Value>,
    pub(super) nonneg_int_vars: Vec<Option<u64>>,
    pub(super) int_elem_tables: Vec<bool>,
    pub(super) hoisted_table_arr: Option<(u32, u32, Value)>,
    pub(super) pending_diag: Option<u64>,
    pub(super) label_blocks: Vec<ClifBlock>,
    pub(super) label_defined: Vec<bool>,
    pub(super) loop_exit_stack: Vec<ClifBlock>,
    pub(super) return_block: ClifBlock,
    pub(super) abort_block: ClifBlock,
    pub(super) call_conv: CallConv,
}

impl GenClifState<'_> {
    pub(super) fn read_var_boxed(&self, b: &mut FunctionBuilder<'_>, var_id: u32) -> Value {
        if let Some(fv) = self.f64_vars.get(var_id as usize).copied().flatten() {
            let fval = b.use_var(fv);
            float_ssa::emit_box_f64(b, fval)
        } else if let Some(iv) = self.i64_vars.get(var_id as usize).copied().flatten() {
            let ival = b.use_var(iv);
            loops::emit_box_int_fast(b, self, ival)
        } else {
            b.use_var(self.script_vars[var_id as usize])
        }
    }

    pub(super) fn write_var_boxed(&self, b: &mut FunctionBuilder<'_>, var_id: u32, val: Value) {
        b.def_var(self.script_vars[var_id as usize], val);
        if let Some(slot) = self.gc_shadow_slot {
            if let Some(s_idx) = self.gc_var_slots.get(var_id as usize).copied().flatten() {
                let off = (super::GcShadowFrame::HEADER_BYTES as i32) + (s_idx as i32) * 8;
                b.ins().stack_store(types::I64, val, slot, off);
            }
        }
    }

    pub(super) fn clear_var_gc_slot(&self, b: &mut FunctionBuilder<'_>, var_id: u32) {
        if let Some(slot) = self.gc_shadow_slot {
            if let Some(s_idx) = self.gc_var_slots.get(var_id as usize).copied().flatten() {
                let nil = b.ins().iconst(types::I64, DYN_NIL as i64);
                let off = (super::GcShadowFrame::HEADER_BYTES as i32) + (s_idx as i32) * 8;
                b.ins().stack_store(types::I64, nil, slot, off);
            }
        }
    }

    #[inline]
    pub(super) fn flush_pending_diag(&self, b: &mut FunctionBuilder<'_>) {
        if let Some(hint) = self.pending_diag {
            let hv = b.ins().iconst(types::I64, hint as i64);
            b.ins().store(
                MemFlagsData::trusted(),
                hv,
                self.ctx_ptr,
                JitMutatorContext::DIAG_HINT_OFFSET,
            );
        }
    }
}

/// Compile a validated [`GeneralIrProgram`] to reloc-free native machine code via Cranelift,
/// publishing `main_func` and any uncached `sub_funcs` in a single batched W^X transaction.
pub fn compile_general_to_cranelift(
    ir: GeneralIrProgram,
) -> Result<CompiledJitMutator, JitMutatorError> {
    validate::validate_general_program(&ir)?;
    let isa = shared_cranelift_isa()?;
    let call_conv = isa.default_call_conv();
    let frame_local_upvals = super::rebase::collect_program_frame_local_upvals(&ir);
    let captured_upvals =
        super::rebase::compute_proto_captured_upvals(&ir.sub_funcs, &frame_local_upvals, 0);
    let proto_needs_env: Vec<bool> = captured_upvals.iter().map(|v| !v.is_empty()).collect();
    let has_active_subs = ir.sub_funcs.iter().any(|sf| {
        !(sf.stmts.is_empty() && sf.local_upvals.is_empty() && sf.param_upvals.is_empty())
    });
    let mut static_tables: Vec<super::StaticTableTemplate> = Vec::new();
    let main_spec = FuncCompileSpec {
        func_ir: &ir.main_func,
        num_upvalues: ir.num_upvalues,
        frame_local_upvals: &frame_local_upvals,
        inline_consts: Some(&ir.constants),
        dedup_inline_const_count: ir.constants.len(),
        proto_base: 0,
        proto_needs_env: &proto_needs_env,
        is_main: true,
        has_active_subs,
        func_idx: 0,
    };
    let unaliased_buf =
        super::codegen_expr::buf_is_unaliased_in_main(&ir.main_func, has_active_subs);
    let main_bytes =
        compile_single_func(isa.as_ref(), call_conv, &main_spec, Some(&mut static_tables))?;
    let main_len = main_bytes.len();
    let (main_slot, sub_slots, sub_func_ptrs) =
        publish_program_slots(isa.as_ref(), call_conv, &main_bytes, &ir, &frame_local_upvals)?;
    // SAFETY: `main_slot` and `sub_func_ptrs` were emitted by Cranelift for `ir` and are kept live by `sub_slots`.
    Ok(unsafe {
        CompiledJitMutator::from_general_published_slots(
            main_slot,
            (main_len, unaliased_buf),
            ir,
            static_tables,
            sub_slots,
            sub_func_ptrs,
        )
    })
}

fn compile_sub_bytes(
    isa: &dyn cranelift_codegen::isa::TargetIsa,
    call_conv: CallConv,
    sub_fn: &GeneralFuncIr,
    num_upvalues: u32,
    sub_local: &HashSet<u32>,
    idx: usize,
) -> Result<Vec<u8>, JitMutatorError> {
    let spec = FuncCompileSpec {
        func_ir: sub_fn,
        num_upvalues,
        frame_local_upvals: sub_local,
        inline_consts: None,
        dedup_inline_const_count: 0,
        proto_base: 0,
        proto_needs_env: &[],
        is_main: false,
        has_active_subs: true,
        func_idx: (idx + 1) as u32,
    };
    compile_single_func(isa, call_conv, &spec, None)
}

fn publish_program_slots(
    isa: &dyn cranelift_codegen::isa::TargetIsa,
    call_conv: CallConv,
    main_bytes: &[u8],
    ir: &GeneralIrProgram,
    frame_local_upvals: &HashSet<u32>,
) -> Result<PublishedProgramSlots, JitMutatorError> {
    let capture = crate::jit::mutator_jit::jit_profile::is_jit_profile_capture_active();
    let active: Vec<usize> = ir
        .sub_funcs
        .iter()
        .enumerate()
        .filter(|(_, sf)| {
            !(sf.stmts.is_empty() && sf.local_upvals.is_empty() && sf.param_upvals.is_empty())
        })
        .map(|(i, _)| i)
        .collect();
    let mut sub_slots: Vec<Option<ExecutableSlabSlot>> = vec![None; ir.sub_funcs.len()];
    let mut sub_ptrs = vec![0usize; ir.sub_funcs.len()];

    if !capture && active.len() <= 3 {
        for idx in active {
            let sub_fn = &ir.sub_funcs[idx];
            let (sub_local, sub_sorted) =
                super::codegen_ops::filter_func_frame_local_upvals(sub_fn, frame_local_upvals);
            let sub_slot = crate::jit::mutator_jit::cache::get_or_compile_sub_func_slot(
                sub_fn,
                &sub_sorted,
                || compile_sub_bytes(isa, call_conv, sub_fn, ir.num_upvalues, &sub_local, idx),
            )?;
            sub_ptrs[idx] = sub_slot.as_ptr() as usize;
            sub_slots[idx] = Some(sub_slot);
        }
        let main_slot = ExecutableSlabSlot::new(main_bytes)
            .map_err(|e| JitMutatorError::CodegenError(e.to_string()))?;
        return Ok((main_slot, sub_slots, sub_ptrs));
    }

    struct PendingSubFunc {
        idx: usize,
        sub_sorted: Vec<u32>,
        hash: Option<([u8; 32], u64)>,
        code: Vec<u8>,
    }
    let mut pending: Vec<PendingSubFunc> = Vec::with_capacity(active.len());
    for idx in active {
        let sub_fn = &ir.sub_funcs[idx];
        let (sub_local, sub_sorted) =
            super::codegen_ops::filter_func_frame_local_upvals(sub_fn, frame_local_upvals);
        let hash = if !capture {
            let (digest, hash64) =
                crate::jit::mutator_jit::cache::hash_sub_func_key(sub_fn, &sub_sorted);
            if let Some(hit) = crate::jit::mutator_jit::cache::lookup_sub_func_slot_hashed(
                digest,
                hash64,
                sub_fn,
                &sub_sorted,
            ) {
                sub_ptrs[idx] = hit.as_ptr() as usize;
                sub_slots[idx] = Some(hit);
                continue;
            }
            Some((digest, hash64))
        } else {
            None
        };
        let code = compile_sub_bytes(isa, call_conv, sub_fn, ir.num_upvalues, &sub_local, idx)?;
        pending.push(PendingSubFunc { idx, sub_sorted, hash, code });
    }

    let mut slices: Vec<&[u8]> = Vec::with_capacity(1 + pending.len());
    slices.push(main_bytes);
    for item in &pending {
        slices.push(item.code.as_slice());
    }
    let mut published = ExecutableSlabSlot::new_batch(&slices)
        .map_err(|e| JitMutatorError::CodegenError(e.to_string()))?
        .into_iter();
    let main_slot = published
        .next()
        .ok_or_else(|| JitMutatorError::CodegenError("empty batch publish".to_string()))?;
    for (item, slot) in pending.into_iter().zip(published) {
        let final_slot = if let Some((digest, hash64)) = item.hash {
            crate::jit::mutator_jit::cache::insert_sub_func_slot_hashed(
                digest,
                hash64,
                &ir.sub_funcs[item.idx],
                &item.sub_sorted,
                slot,
            )
        } else {
            slot
        };
        sub_ptrs[item.idx] = final_slot.as_ptr() as usize;
        sub_slots[item.idx] = Some(final_slot);
    }
    Ok((main_slot, sub_slots, sub_ptrs))
}

fn compile_single_func(
    isa: &dyn cranelift_codegen::isa::TargetIsa,
    call_conv: CallConv,
    spec: &FuncCompileSpec<'_>,
    static_tables: Option<&mut Vec<super::StaticTableTemplate>>,
) -> Result<Vec<u8>, JitMutatorError> {
    if !spec.is_main {
        if let Some(bytes) = fast_self_rec::try_compile_fast_self_rec_sub(isa, call_conv, spec)? {
            return Ok(bytes);
        }
    }
    let mut sig = Signature::new(call_conv);
    sig.params.push(AbiParam::new(types::I64));
    if !spec.is_main {
        for _ in 0..5 {
            sig.params.push(AbiParam::new(types::I64));
        }
    }
    sig.returns.push(AbiParam::new(types::I64));

    compile_clif_function_with_scratch(isa, spec.func_idx, sig, |builder| {
        build_func_body(builder, spec, call_conv, static_tables)
    })
}

fn declare_func_clif_vars(
    b: &mut FunctionBuilder<'_>,
    is_f64_var: &[bool],
    is_i64_var: &[bool],
) -> (Vec<Variable>, Vec<Option<Variable>>, Vec<Option<Variable>>) {
    let nil_val = b.ins().iconst(types::I64, DYN_NIL as i64);
    let zero_i64 = b.ins().iconst(types::I64, 0);
    let zero_f64 = b.ins().f64const(0.0);
    let n_vars = is_f64_var.len();
    let mut script_vars = Vec::with_capacity(n_vars);
    let mut f64_vars = Vec::with_capacity(n_vars);
    let mut i64_vars = Vec::with_capacity(n_vars);
    for (&promote_f64, &promote_i64) in is_f64_var.iter().zip(is_i64_var.iter()) {
        let v = b.declare_var(types::I64);
        b.def_var(v, nil_val);
        script_vars.push(v);
        if promote_f64 {
            let fv = b.declare_var(types::F64);
            b.def_var(fv, zero_f64);
            f64_vars.push(Some(fv));
            i64_vars.push(None);
        } else if promote_i64 {
            let iv = b.declare_var(types::I64);
            b.def_var(iv, zero_i64);
            f64_vars.push(None);
            i64_vars.push(Some(iv));
        } else {
            f64_vars.push(None);
            i64_vars.push(None);
        }
    }
    (script_vars, f64_vars, i64_vars)
}

fn build_func_body(
    b: &mut FunctionBuilder<'_>,
    spec: &FuncCompileSpec<'_>,
    call_conv: CallConv,
    static_tables: Option<&mut Vec<super::StaticTableTemplate>>,
) -> Result<(), JitMutatorError> {
    let entry_block = b.create_block();
    b.append_block_params_for_function_params(entry_block);
    build_func_body_from_entry(b, spec, call_conv, static_tables, entry_block)
}

fn build_func_body_from_entry(
    b: &mut FunctionBuilder<'_>,
    spec: &FuncCompileSpec<'_>,
    call_conv: CallConv,
    static_tables: Option<&mut Vec<super::StaticTableTemplate>>,
    entry_block: ClifBlock,
) -> Result<(), JitMutatorError> {
    let func_ir = spec.func_ir;
    let return_block = b.create_block();
    let abort_block = b.create_block();
    b.append_block_param(return_block, types::I64);
    b.append_block_param(abort_block, types::I64);
    b.switch_to_block(entry_block);

    let params = b.block_params(entry_block).to_vec();
    let ctx_ptr = params[0];
    let nonneg_int_vars = super::codegen_expr::collect_nonneg_small_int_vars(func_ir);
    let int_elem_tables = super::codegen_expr::collect_int_elem_tables(func_ir, &nonneg_int_vars);
    let is_f64_var = float_ssa::collect_unboxed_f64_vars(func_ir, &nonneg_int_vars);
    let is_i64_var = int_ssa::collect_unboxed_i64_vars(func_ir, &is_f64_var, &nonneg_int_vars);
    let n_vars = func_ir.num_vars as usize;
    let (script_vars, f64_vars, i64_vars) = declare_func_clif_vars(b, &is_f64_var, &is_i64_var);

    let label_blocks: Vec<ClifBlock> = (0..func_ir.num_labels).map(|_| b.create_block()).collect();
    let label_defined = vec![false; func_ir.num_labels as usize];
    let mut func_local_upvals = HashSet::new();
    super::rebase::collect_alloc_upval_cells(&func_ir.stmts, &mut func_local_upvals);
    let trail_mark =
        (!func_ir.local_upvals.is_empty() || !func_local_upvals.is_empty()).then(|| {
            b.ins().uload32(
                MemFlagsData::trusted(),
                ctx_ptr,
                JitMutatorContext::UPVAL_TRAIL_LEN_OFFSET,
            )
        });
    let unaliased_buf = spec.is_main
        && super::codegen_expr::buf_is_unaliased_in_main(func_ir, spec.has_active_subs);
    let needs_gc_shadow = super::stmts_can_gc_or_call(&func_ir.stmts);
    let global_pid = if spec.is_main { u32::MAX } else { spec.func_idx.saturating_sub(1) };
    let (gc_shadow_slot, gc_var_slots) = vm_link::setup_gc_shadow_frame(
        b,
        ctx_ptr,
        !needs_gc_shadow,
        global_pid,
        &is_f64_var,
        &is_i64_var,
    );
    let mut st = GenClifState {
        ctx_ptr,
        num_params: func_ir.num_params,
        num_upvalues: spec.num_upvalues,
        is_main: spec.is_main,
        unaliased_buf,
        inline_consts: spec.inline_consts,
        dedup_inline_const_count: spec.dedup_inline_const_count,
        static_tables,
        proto_base: spec.proto_base,
        proto_needs_env: spec.proto_needs_env,
        frame_local_upvals: spec.frame_local_upvals.clone(),
        script_vars,
        is_f64_var,
        f64_vars,
        is_i64_var,
        i64_vars,
        loop_str_builders: vec![None; n_vars],
        gc_shadow_slot,
        gc_var_slots,
        trail_mark,
        nonneg_int_vars,
        int_elem_tables,
        hoisted_table_arr: None,
        pending_diag: None,
        label_blocks,
        label_defined,
        loop_exit_stack: Vec::new(),
        return_block,
        abort_block,
        call_conv,
    };
    if !spec.is_main {
        init_subfunc_params(b, &st, func_ir, &params);
    }
    for stmt in &func_ir.stmts {
        lower_stmt(b, &mut st, stmt)?;
    }
    finish_func_epilogue(b, &st, spec.is_main);
    Ok(())
}

fn init_subfunc_params(
    b: &mut FunctionBuilder<'_>,
    st: &GenClifState<'_>,
    func_ir: &GeneralFuncIr,
    entry_params: &[Value],
) {
    let cc = st.call_conv;
    let ctx_ptr = entry_params[0];
    let (args_base_val, nargs_val) = (entry_params[4], entry_params[5]);
    let get_arg_addr = jit_gen_get_arg as *const () as usize;
    let alloc_upval_addr = jit_gen_alloc_local_upval as *const () as usize;
    let set_upval_addr = jit_gen_upval_set as *const () as usize;
    for &u_id in &func_ir.local_upvals {
        let u_const = b.ins().iconst(types::I64, i64::from(u_id));
        emit_call_void(b, cc, alloc_upval_addr, &[ctx_ptr, u_const]);
        check_abort_status(b, st);
    }
    for (p_idx, &var_id) in func_ir.param_vars.iter().enumerate() {
        let arg_val = if p_idx < 3 {
            entry_params[1 + p_idx]
        } else {
            let p_const = b.ins().iconst(types::I64, p_idx as i64);
            emit_call_ret(b, cc, get_arg_addr, &[ctx_ptr, args_base_val, nargs_val, p_const])
        };
        st.write_var_boxed(b, var_id, arg_val);
    }
    for &(p_var, upval_id) in &func_ir.param_upvals {
        let val = b.use_var(st.script_vars[p_var as usize]);
        let u_const = b.ins().iconst(types::I64, i64::from(upval_id));
        emit_call_void(b, cc, set_upval_addr, &[ctx_ptr, u_const, val]);
    }
}

fn finish_func_epilogue(b: &mut FunctionBuilder<'_>, st: &GenClifState<'_>, is_main: bool) {
    if is_main {
        let final_mut = b.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            st.ctx_ptr,
            JitMutatorContext::MUTATED_OFFSET,
        );
        b.ins().jump(st.return_block, &[BlockArg::Value(final_mut)]);
    } else {
        emit_zero_multi_rets_flag(b, st);
        let nil = b.ins().iconst(types::I64, DYN_NIL as i64);
        b.ins().jump(st.return_block, &[BlockArg::Value(nil)]);
    }
    for (idx, &lbl_b) in st.label_blocks.iter().enumerate() {
        if !st.label_defined[idx] {
            b.switch_to_block(lbl_b);
            let nil = b.ins().iconst(types::I64, DYN_NIL as i64);
            b.ins().jump(st.return_block, &[BlockArg::Value(nil)]);
        }
    }
    b.switch_to_block(st.return_block);
    let ret_val = b.block_params(st.return_block)[0];
    vm_link::pop_gc_shadow_frame(b, st.ctx_ptr, st.gc_shadow_slot);
    emit_unwind_trail_if_needed(b, st);
    if is_main {
        b.ins().store(
            MemFlagsData::trusted(),
            ret_val,
            st.ctx_ptr,
            JitMutatorContext::STATUS_OFFSET,
        );
    }
    b.ins().return_(&[ret_val]);
    b.switch_to_block(st.abort_block);
    let abort_val = b.block_params(st.abort_block)[0];
    vm_link::pop_gc_shadow_frame(b, st.ctx_ptr, st.gc_shadow_slot);
    emit_unwind_trail_if_needed(b, st);
    b.ins().return_(&[abort_val]);
}

fn emit_unwind_trail_if_needed(b: &mut FunctionBuilder<'_>, st: &GenClifState<'_>) {
    let Some(mark) = st.trail_mark else {
        return;
    };
    let cur = b.ins().uload32(
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::UPVAL_TRAIL_LEN_OFFSET,
    );
    let grew = b.ins().icmp(IntCC::UnsignedGreaterThan, cur, mark);
    let (unwind_b, done_b) = (b.create_block(), b.create_block());
    b.ins().brif(grew, unwind_b, &[], done_b, &[]);
    b.switch_to_block(unwind_b);
    let unwind_addr = jit_gen_unwind_upval_trail as *const () as usize;
    emit_call_void(b, st.call_conv, unwind_addr, &[st.ctx_ptr, mark]);
    b.ins().jump(done_b, &[]);
    b.switch_to_block(done_b);
}

#[inline]
pub(super) fn emit_clear_multi_rets_flag(b: &mut FunctionBuilder<'_>, st: &GenClifState<'_>) {
    let one_state = b.ins().iconst(types::I64, i64::from(super::MULTI_RET_ONE));
    b.ins().istore8(
        MemFlagsData::trusted(),
        one_state,
        st.ctx_ptr,
        JitMutatorContext::MULTI_RETS_DIRTY_OFFSET,
    );
}

#[inline]
pub(super) fn emit_zero_multi_rets_flag(b: &mut FunctionBuilder<'_>, st: &GenClifState<'_>) {
    let zero_state = b.ins().iconst(types::I64, i64::from(super::MULTI_RET_ZERO));
    b.ins().istore8(
        MemFlagsData::trusted(),
        zero_state,
        st.ctx_ptr,
        JitMutatorContext::MULTI_RETS_DIRTY_OFFSET,
    );
}

pub(super) fn emit_call_void(
    b: &mut FunctionBuilder<'_>,
    call_conv: CallConv,
    fn_addr: usize,
    args: &[Value],
) {
    let sig_ref = import_i64_sig(b, call_conv, args.len(), false);
    let callee = b.ins().iconst(types::I64, fn_addr as i64);
    b.ins().call_indirect(sig_ref, callee, args);
}

pub(super) fn emit_call_ret(
    b: &mut FunctionBuilder<'_>,
    call_conv: CallConv,
    fn_addr: usize,
    args: &[Value],
) -> Value {
    let sig_ref = import_i64_sig(b, call_conv, args.len(), true);
    let callee = b.ins().iconst(types::I64, fn_addr as i64);
    let inst = b.ins().call_indirect(sig_ref, callee, args);
    b.inst_results(inst)[0]
}

pub(super) fn check_abort_status(b: &mut FunctionBuilder<'_>, st: &GenClifState<'_>) {
    let status = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::STATUS_OFFSET,
    );
    let has_err = b.ins().icmp_imm_s(IntCC::NotEqual, status, 0);
    let cont_b = b.create_block();
    let ret_arg = if st.is_main { status } else { b.ins().iconst(types::I64, DYN_NIL as i64) };
    b.ins().brif(has_err, st.abort_block, &[BlockArg::Value(ret_arg)], cont_b, &[]);
    b.switch_to_block(cont_b);
}

pub(super) fn emit_is_truthy(b: &mut FunctionBuilder<'_>, val: Value) -> Value {
    let masked = b.ins().band_imm_u(val, FALSY_CLEAR_BIT32_MASK);
    let nil_const = b.ins().iconst(types::I64, DYN_NIL as i64);
    b.ins().icmp(IntCC::NotEqual, masked, nil_const)
}

pub(super) fn emit_bool_from_i8(b: &mut FunctionBuilder<'_>, cond: Value) -> Value {
    let t_val = b.ins().iconst(types::I64, DYN_TRUE as i64);
    let f_val = b.ins().iconst(types::I64, DYN_FALSE as i64);
    b.ins().select(cond, t_val, f_val)
}

pub(super) fn emit_fuel_check_n(b: &mut FunctionBuilder<'_>, st: &GenClifState<'_>, cost: i64) {
    let fuel = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::FUEL_OFFSET,
    );
    let next_fuel = b.ins().iadd_imm_s(fuel, -cost);
    b.ins().store(MemFlagsData::trusted(), next_fuel, st.ctx_ptr, JitMutatorContext::FUEL_OFFSET);
    let ok = b.ins().icmp_imm_s(IntCC::SignedGreaterThan, next_fuel, 0);
    let (cont_b, to_b) = (b.create_block(), b.create_block());
    b.ins().brif(ok, cont_b, &[], to_b, &[]);
    b.switch_to_block(to_b);
    let to_status = b.ins().iconst(types::I64, JIT_STATUS_TIMEOUT as i64);
    b.ins().store(MemFlagsData::trusted(), to_status, st.ctx_ptr, JitMutatorContext::STATUS_OFFSET);
    b.ins().jump(st.abort_block, &[BlockArg::Value(to_status)]);
    b.switch_to_block(cont_b);
    if !st.is_main && cost == 1 {
        let hmask = b.ins().uload8(
            types::I64,
            MemFlagsData::trusted(),
            st.ctx_ptr,
            JitMutatorContext::HOOK_MASK_OFFSET,
        );
        let cbit = b
            .ins()
            .band_imm_u(hmask, i64::from(super::runtime_builtins::debug_hooks::HOOK_MASK_COUNT));
        let has_cnt = b.ins().icmp_imm_s(IntCC::NotEqual, cbit, 0);
        let (cnt_b, post_cnt_b) = (b.create_block(), b.create_block());
        b.ins().brif(has_cnt, cnt_b, &[], post_cnt_b, &[]);
        b.switch_to_block(cnt_b);
        let tick_addr =
            super::runtime_builtins::debug_hooks::jit_gen_tick_count_hook as *const () as usize;
        emit_call_void(b, st.call_conv, tick_addr, &[st.ctx_ptr]);
        check_abort_status(b, st);
        b.ins().jump(post_cnt_b, &[]);
        b.switch_to_block(post_cnt_b);

        let low = b.ins().band_imm_u(next_fuel, 0xFFF);
        let run_gc = b.ins().icmp_imm_s(IntCC::Equal, low, 0);
        let (gc_b, done_b) = (b.create_block(), b.create_block());
        b.ins().brif(run_gc, gc_b, &[], done_b, &[]);
        b.switch_to_block(gc_b);
        let gc_addr = super::runtime_builtins::debug_gc::jit_gen_gc_safepoint as *const () as usize;
        emit_call_void(b, st.call_conv, gc_addr, &[st.ctx_ptr]);
        check_abort_status(b, st);
        b.ins().jump(done_b, &[]);
        b.switch_to_block(done_b);
    }
}

pub(super) fn emit_fuel_check_val(b: &mut FunctionBuilder<'_>, st: &GenClifState<'_>, cost: Value) {
    let fuel = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::FUEL_OFFSET,
    );
    let one = b.ins().iconst(types::I64, 1);
    let gt_one = b.ins().icmp_imm_s(IntCC::SignedGreaterThan, cost, 1);
    let eff_cost = b.ins().select(gt_one, cost, one);
    let next_fuel = b.ins().isub(fuel, eff_cost);
    b.ins().store(MemFlagsData::trusted(), next_fuel, st.ctx_ptr, JitMutatorContext::FUEL_OFFSET);
    let ok = b.ins().icmp_imm_s(IntCC::SignedGreaterThan, next_fuel, 0);
    let (cont_b, to_b) = (b.create_block(), b.create_block());
    b.ins().brif(ok, cont_b, &[], to_b, &[]);
    b.switch_to_block(to_b);
    let to_status = b.ins().iconst(types::I64, JIT_STATUS_TIMEOUT as i64);
    b.ins().store(MemFlagsData::trusted(), to_status, st.ctx_ptr, JitMutatorContext::STATUS_OFFSET);
    b.ins().jump(st.abort_block, &[BlockArg::Value(to_status)]);
    b.switch_to_block(cont_b);
}

pub(super) fn emit_fuel_check(b: &mut FunctionBuilder<'_>, st: &GenClifState<'_>) {
    emit_fuel_check_n(b, st, 1);
}

fn emit_upval_addr(b: &mut FunctionBuilder<'_>, st: &GenClifState<'_>, u: u32) -> Value {
    let base = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::UPVALUES_PTR_OFFSET,
    );
    if !st.frame_local_upvals.contains(&u) {
        return b.ins().iadd_imm_s(base, (u as i64) * 8);
    }
    let remap = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::UPVAL_REMAP_PTR_OFFSET,
    );
    let cell = b.ins().uload32(MemFlagsData::trusted(), remap, (u as i32) * 4);
    let off = b.ins().ishl_imm_u(cell, 3);
    b.ins().iadd(base, off)
}

pub(super) fn emit_upval_load(b: &mut FunctionBuilder<'_>, st: &GenClifState<'_>, u: u32) -> Value {
    if u < st.num_upvalues && u < 1024 {
        let addr = emit_upval_addr(b, st, u);
        return b.ins().load(types::I64, MemFlagsData::trusted(), addr, 0);
    }
    let u_arg = b.ins().iconst(types::I64, i64::from(u));
    emit_call_ret(b, st.call_conv, jit_gen_upval_get as *const () as usize, &[st.ctx_ptr, u_arg])
}

fn emit_upval_store(b: &mut FunctionBuilder<'_>, st: &GenClifState<'_>, u: u32, val: Value) {
    if u < st.num_upvalues && u < 1024 {
        let addr = emit_upval_addr(b, st, u);
        b.ins().store(MemFlagsData::trusted(), val, addr, 0);
        return;
    }
    let u_arg = b.ins().iconst(types::I64, i64::from(u));
    emit_call_void(
        b,
        st.call_conv,
        jit_gen_upval_set as *const () as usize,
        &[st.ctx_ptr, u_arg, val],
    );
}

pub(super) fn lower_stmt(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    stmt: &GeneralStmt,
) -> Result<(), JitMutatorError> {
    let cc = st.call_conv;
    match stmt {
        GeneralStmt::AssignVar { var, expr } => {
            if let Some(fv) = st.f64_vars[*var as usize] {
                let fval = float_ssa::lower_f64_expr(b, st, expr)?;
                b.def_var(fv, fval);
            } else if let Some(iv) = st.i64_vars[*var as usize] {
                let ival = int_ssa::lower_i64_expr(b, st, expr)?;
                b.def_var(iv, ival);
            } else {
                if let Some(owned_var) = st.loop_str_builders[*var as usize] {
                    if str_builder::try_emit_inplace_concat_assign(b, st, *var, owned_var, expr)? {
                        return Ok(());
                    }
                }
                let val = lower_expr(b, st, expr)?;
                st.write_var_boxed(b, *var, val);
            }
        }
        GeneralStmt::AssignUpval { upval, expr } => {
            let val = lower_expr(b, st, expr)?;
            emit_upval_store(b, st, *upval, val);
        }
        GeneralStmt::AllocUpvalCell(upval) => {
            let u_arg = b.ins().iconst(types::I64, i64::from(*upval));
            emit_call_void(
                b,
                cc,
                jit_gen_alloc_local_upval as *const () as usize,
                &[st.ctx_ptr, u_arg],
            );
            check_abort_status(b, st);
        }
        GeneralStmt::AssignBuf { expr } => {
            super::codegen_expr::lower_assign_buf_stmt(b, st, expr)?;
        }
        GeneralStmt::TableSet { table, key, val } => {
            super::codegen_expr::lower_table_set_stmt(b, st, table, key, val)?;
        }
        GeneralStmt::MultiAssignCall { call, targets } => {
            lower_multi_assign_stmt(b, st, call, targets)?;
        }
        GeneralStmt::ExprStmt(expr) => {
            if matches!(expr, GeneralExpr::BuiltinCall { .. })
                || (!float_ssa::is_f64_expr(expr, &st.is_f64_var, &st.nonneg_int_vars)
                    && !int_ssa::is_i64_expr(expr, &st.is_i64_var, &st.nonneg_int_vars))
            {
                let _ = lower_expr(b, st, expr)?;
            }
        }
        GeneralStmt::If { cond, then_body, else_body } => {
            let is_true = super::codegen_expr::lower_cond_as_i8(b, st, cond)?;
            let (then_b, else_b, merge_b) = (b.create_block(), b.create_block(), b.create_block());
            b.ins().brif(is_true, then_b, &[], else_b, &[]);
            for (blk, stmts) in [(then_b, then_body), (else_b, else_body)] {
                b.switch_to_block(blk);
                for s in stmts {
                    lower_stmt(b, st, s)?;
                }
                b.ins().jump(merge_b, &[]);
            }
            b.switch_to_block(merge_b);
        }
        GeneralStmt::While { cond, body } => {
            str_builder::with_loop_str_builders(b, st, Some(cond), &[], body, |b, st| {
                lower_while_stmt(b, st, cond, body)
            })?;
        }
        GeneralStmt::RepeatUntil { body, cond } => {
            str_builder::with_loop_str_builders(b, st, Some(cond), &[], body, |b, st| {
                lower_repeat_until_stmt(b, st, body, cond)
            })?;
        }
        GeneralStmt::ForRange { loop_var, start, end, step, body } => {
            str_builder::with_loop_str_builders(b, st, None, &[*loop_var], body, |b, st| {
                lower_for_range(b, st, *loop_var, start, end, step, body)
            })?;
        }
        GeneralStmt::ForIn { key_var, val_vars, closer_var, iter_kind, iter_arg, body } => {
            let mut disq = Vec::with_capacity(2 + val_vars.len());
            disq.push(*key_var);
            if let Some(cv) = *closer_var {
                disq.push(cv);
            }
            disq.extend_from_slice(val_vars);
            str_builder::with_loop_str_builders(b, st, None, &disq, body, |b, st| {
                lower_for_in(b, st, (*key_var, val_vars, *closer_var), *iter_kind, iter_arg, body)
            })?;
        }
        other => lower_jump_or_return_stmt(b, st, other)?,
    }
    Ok(())
}

fn lower_multi_assign_stmt(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    call: &GeneralExpr,
    targets: &[GeneralAssignTarget],
) -> Result<(), JitMutatorError> {
    let cc = st.call_conv;
    if targets.len() == 2 {
        if let GeneralExpr::BuiltinCall { name, args } = call {
            if name == "luafl.bit_patch"
                && args.len() == 4
                && !matches!(
                    args[3],
                    GeneralExpr::VarargFirst
                        | GeneralExpr::Call { .. }
                        | GeneralExpr::BuiltinCall { .. }
                )
            {
                let vals = vm_link::lower_expr_slice_rooted(b, st, args)?;
                let (a0, a1, a2, a3) = (vals[0], vals[1], vals[2], vals[3]);
                let v0 = emit_call_ret(
                    b,
                    cc,
                    jit_gen_bit_patch_fast as *const () as usize,
                    &[st.ctx_ptr, a0, a1, a2, a3],
                );
                check_abort_status(b, st);
                let v1 = emit_inline_or_host_add_sub(b, st, a1, a2, 0, false);
                assign_to_target(b, st, &targets[0], v0);
                assign_to_target(b, st, &targets[1], v1);
                return Ok(());
            }
        }
    }
    let first_val = lower_expr(b, st, call)?;
    for (idx, target) in targets.iter().enumerate() {
        let val = if idx == 0 {
            first_val
        } else {
            let m_idx = b.ins().iconst(types::I64, (idx - 1) as i64);
            emit_call_ret(b, cc, jit_gen_get_multi_ret as *const () as usize, &[st.ctx_ptr, m_idx])
        };
        assign_to_target(b, st, target, val);
    }
    Ok(())
}

fn lower_while_stmt(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    cond: &GeneralExpr,
    body: &[GeneralStmt],
) -> Result<(), JitMutatorError> {
    let (hdr_b, body_b, exit_b) = (b.create_block(), b.create_block(), b.create_block());
    if !table_loop_fast::try_emit_fast_stride_fill_while(b, st, cond, body, (hdr_b, exit_b)) {
        b.ins().jump(hdr_b, &[]);
    }
    b.switch_to_block(hdr_b);
    emit_fuel_check(b, st);
    let is_true = super::codegen_expr::lower_cond_as_i8(b, st, cond)?;
    b.ins().brif(is_true, body_b, &[], exit_b, &[]);
    b.switch_to_block(body_b);
    st.loop_exit_stack.push(exit_b);
    for s in body {
        lower_stmt(b, st, s)?;
    }
    st.loop_exit_stack.pop();
    b.ins().jump(hdr_b, &[]);
    b.switch_to_block(exit_b);
    Ok(())
}

fn lower_repeat_until_stmt(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    body: &[GeneralStmt],
    cond: &GeneralExpr,
) -> Result<(), JitMutatorError> {
    let (hdr_b, exit_b) = (b.create_block(), b.create_block());
    b.ins().jump(hdr_b, &[]);
    b.switch_to_block(hdr_b);
    emit_fuel_check(b, st);
    st.loop_exit_stack.push(exit_b);
    for s in body {
        lower_stmt(b, st, s)?;
    }
    st.loop_exit_stack.pop();
    let is_true = super::codegen_expr::lower_cond_as_i8(b, st, cond)?;
    b.ins().brif(is_true, exit_b, &[], hdr_b, &[]);
    b.switch_to_block(exit_b);
    Ok(())
}

fn lower_set_line_stmt(b: &mut FunctionBuilder<'_>, st: &GenClifState<'_>, line: u32) {
    let cc = st.call_conv;
    let ln = b.ins().iconst(types::I64, i64::from(line));
    b.ins().istore32(
        MemFlagsData::trusted(),
        ln,
        st.ctx_ptr,
        JitMutatorContext::CURRENT_LINE_OFFSET,
    );
    if !st.is_main {
        let hm = b.ins().uload8(
            types::I64,
            MemFlagsData::trusted(),
            st.ctx_ptr,
            JitMutatorContext::HOOK_MASK_OFFSET,
        );
        let lbit = b.ins().band_imm_u(
            hm,
            i64::from(
                super::runtime_builtins::debug_hooks::HOOK_MASK_LINE
                    | super::runtime_builtins::debug_hooks::HOOK_MASK_COUNT,
            ),
        );
        let need_hk = b.ins().icmp_imm_s(IntCC::NotEqual, lbit, 0);
        let (hk_b, cont_b) = (b.create_block(), b.create_block());
        b.ins().brif(need_hk, hk_b, &[], cont_b, &[]);
        b.switch_to_block(hk_b);
        let hk_addr = super::runtime_builtins::debug_hooks::jit_gen_line_hook as *const () as usize;
        emit_call_void(b, cc, hk_addr, &[st.ctx_ptr, ln]);
        check_abort_status(b, st);
        vm_link::emit_reload_if_setlocal_mutated(
            b,
            st.gc_shadow_slot,
            &st.gc_var_slots,
            &st.script_vars,
        );
        b.ins().jump(cont_b, &[]);
        b.switch_to_block(cont_b);
    }
}

fn lower_jump_or_return_stmt(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    stmt: &GeneralStmt,
) -> Result<(), JitMutatorError> {
    let cc = st.call_conv;
    match stmt {
        GeneralStmt::Break => {
            if let Some(&exit_b) = st.loop_exit_stack.last() {
                b.ins().jump(exit_b, &[]);
                let next_b = b.create_block();
                b.switch_to_block(next_b);
            }
        }
        GeneralStmt::Goto(lbl_id) => {
            if let Some(&lbl_b) = st.label_blocks.get(*lbl_id as usize) {
                emit_fuel_check(b, st);
                b.ins().jump(lbl_b, &[]);
                let next_b = b.create_block();
                b.switch_to_block(next_b);
            }
        }
        GeneralStmt::Label(lbl_id) => {
            if let Some(&lbl_b) = st.label_blocks.get(*lbl_id as usize) {
                if st.label_defined[*lbl_id as usize] {
                    return Err(JitMutatorError::CodegenError(format!(
                        "duplicate label id {lbl_id} in function IR"
                    )));
                }
                st.label_defined[*lbl_id as usize] = true;
                b.ins().jump(lbl_b, &[]);
                b.switch_to_block(lbl_b);
            }
        }
        GeneralStmt::CloseVar(var_id) => {
            let val = st.read_var_boxed(b, *var_id);
            let nil = b.ins().iconst(types::I64, DYN_NIL as i64);
            emit_call_void(b, cc, jit_gen_close_var as *const () as usize, &[st.ctx_ptr, val, nil]);
            if st.f64_vars[*var_id as usize].is_none() && st.i64_vars[*var_id as usize].is_none() {
                st.write_var_boxed(b, *var_id, nil);
            }
            check_abort_status(b, st);
        }
        GeneralStmt::ClearVar(var_id) => {
            st.clear_var_gc_slot(b, *var_id);
        }
        GeneralStmt::SetLine(line) => lower_set_line_stmt(b, st, *line),
        GeneralStmt::SetDiag(hint) => {
            st.pending_diag = Some(*hint);
        }
        GeneralStmt::IfPreambleNotHydrated(init_stmts) => {
            let hydrated = b.ins().uload8(
                types::I64,
                MemFlagsData::trusted(),
                st.ctx_ptr,
                JitMutatorContext::PREAMBLE_HYDRATED_OFFSET,
            );
            let is_zero = b.ins().icmp_imm_s(IntCC::Equal, hydrated, 0);
            let (init_b, merge_b) = (b.create_block(), b.create_block());
            b.ins().brif(is_zero, init_b, &[], merge_b, &[]);
            b.switch_to_block(init_b);
            for s in init_stmts {
                lower_stmt(b, st, s)?;
            }
            let fin_addr = crate::jit::mutator_jit::state_store::jit_gen_finish_preamble_init
                as *const () as usize;
            emit_call_void(b, cc, fin_addr, &[st.ctx_ptr]);
            check_abort_status(b, st);
            b.ins().jump(merge_b, &[]);
            b.switch_to_block(merge_b);
        }
        GeneralStmt::Return(exprs) => vm_link::lower_return_stmt(b, st, exprs)?,
        GeneralStmt::TailCall { callee, args } => {
            vm_link::lower_tail_call_stmt(b, st, callee, args)?
        }
        _ => {}
    }
    Ok(())
}

fn assign_to_target(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    target: &GeneralAssignTarget,
    val: Value,
) {
    let cc = st.call_conv;
    match target {
        GeneralAssignTarget::Var(v) => st.write_var_boxed(b, *v, val),
        GeneralAssignTarget::Upval(u) => emit_upval_store(b, st, *u, val),
        GeneralAssignTarget::Buf => {
            emit_call_void(b, cc, jit_gen_set_buf as *const () as usize, &[st.ctx_ptr, val]);
        }
        GeneralAssignTarget::TableField { table_var, key_var } => {
            let tv = st.read_var_boxed(b, *table_var);
            let kv = st.read_var_boxed(b, *key_var);
            super::codegen_ops::emit_inline_or_host_table_set(b, st, tv, kv, val);
        }
        GeneralAssignTarget::Discard => {}
    }
}
