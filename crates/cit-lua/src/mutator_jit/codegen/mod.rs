//! Cranelift SSA IR builder for `boajit::jit::mutator_jit`.

mod loops;
mod verify;

pub use verify::verify_ir_program;

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    types, AbiParam, Block as ClifBlock, BlockArg, InstBuilder, MemFlagsData, Signature,
    UserFuncName, Value,
};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_codegen::Context;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};

use super::codegen_expr::{emit_in_place_byte_write, emit_in_place_int_write, lower_expr};
use super::host_helpers::{
    jit_host_append_const, jit_host_append_donor_slice, jit_host_append_dyn,
    jit_host_append_packed_int, jit_host_append_rand_bytes, jit_host_append_snippet,
    jit_host_clamp_max_size, jit_host_dyn_append_buf_sub1, jit_host_dyn_append_byte,
    jit_host_dyn_append_const, jit_host_dyn_append_donor_slice, jit_host_dyn_append_dyn,
    jit_host_dyn_append_dyn_sub1, jit_host_dyn_append_int_dec, jit_host_dyn_append_pool_item,
    jit_host_dyn_append_quoted, jit_host_dyn_append_rand_bytes, jit_host_dyn_append_tuple_item,
    jit_host_dyn_clear, jit_host_dyn_gsub_plain, jit_host_dyn_patch_from_buf,
    jit_host_dyn_splice_from_buf, jit_host_patch_const, jit_host_patch_dyn,
    jit_host_patch_rand_bytes, jit_host_set_const, jit_host_set_dyn, jit_host_slice_buf,
    jit_host_splice_const, jit_host_splice_donor, jit_host_splice_dyn,
};
use super::range_analysis::{
    compute_var_intervals, expr_buf_rel_hi, extract_early_return_min_buf_len,
    is_0based_byte_in_bounds, is_1based_span_in_bounds, join_buf_rel_hi, stmts_may_shrink_buf,
    IntInterval,
};
use super::{
    CompiledJitMutator, JitMutatorContext, JitMutatorError, MutatorExpr, MutatorIrProgram,
    MutatorStmt, JIT_STATUS_MUTATED, JIT_STATUS_RUNTIME_ERROR, JIT_STATUS_SKIPPED,
    JIT_STATUS_TIMEOUT,
};

pub(super) struct MutatorClifState {
    pub(super) ctx_ptr: Value,
    pub(super) buf_ptr_var: Variable,
    pub(super) buf_len_var: Variable,
    pub(super) max_size_var: Variable,
    pub(super) seed_var: Variable,
    pub(super) fuel_var: Variable,
    pub(super) mutated_var: Variable,
    pub(super) script_vars: Vec<Variable>,
    pub(super) var_intervals: Vec<IntInterval>,
    pub(super) buf_rel_hi: Vec<Option<i64>>,
    pub(super) min_buf_len: i64,
    pub(super) next_clif_var: u32,
    pub(super) loop_exit_stack: Vec<ClifBlock>,
    pub(super) loop_continue_stack: Vec<ClifBlock>,
    pub(super) return_block: ClifBlock,
    pub(super) timeout_block: ClifBlock,
    pub(super) error_block: ClifBlock,
    pub(super) call_conv: cranelift_codegen::isa::CallConv,
}

impl MutatorClifState {
    pub(super) fn alloc_temp_var(&mut self, b: &mut FunctionBuilder<'_>) -> Variable {
        self.next_clif_var = self.next_clif_var.saturating_add(1);
        b.declare_var(types::I64)
    }
}

/// Cranelift setting controlling inline stack-clash probing.
const CRANELIFT_ENABLE_PROBESTACK_FLAG: &str = "enable_probestack";
const CRANELIFT_PROBESTACK_STRATEGY_FLAG: &str = "probestack_strategy";
const CRANELIFT_PROBESTACK_INLINE: &str = "inline";
/// Cranelift setting controlling the full IR verifier pass on every compile.
const CRANELIFT_ENABLE_VERIFIER_FLAG: &str = "enable_verifier";
/// Verify IR in debug/test builds only; release mutator compiles skip the (default-on) verifier.
const CRANELIFT_VERIFIER_SETTING: &str =
    if cfg!(any(debug_assertions, test)) { "true" } else { "false" };

static SHARED_HOST_ISA: std::sync::LazyLock<
    Result<std::sync::Arc<dyn cranelift_codegen::isa::TargetIsa>, String>,
> = std::sync::LazyLock::new(|| {
    let mut flag_builder = settings::builder();
    flag_builder.set("opt_level", "speed").map_err(|e| e.to_string())?;
    flag_builder.set("is_pic", "false").map_err(|e| e.to_string())?;
    flag_builder.set(CRANELIFT_ENABLE_PROBESTACK_FLAG, "true").map_err(|e| e.to_string())?;
    flag_builder
        .set(CRANELIFT_PROBESTACK_STRATEGY_FLAG, CRANELIFT_PROBESTACK_INLINE)
        .map_err(|e| e.to_string())?;
    flag_builder.set("use_colocated_libcalls", "false").map_err(|e| e.to_string())?;
    flag_builder
        .set(CRANELIFT_ENABLE_VERIFIER_FLAG, CRANELIFT_VERIFIER_SETTING)
        .map_err(|e| e.to_string())?;
    // `cranelift_native::builder()` performs runtime host CPU feature discovery across
    // `x86_64` (SSE4.1/4.2, AVX/AVX2, FMA, BMI1/BMI2, POPCNT, LZCNT, AVX-512),
    // `aarch64` (LSE, PAuth, FP16, dotprod, i8mm), `riscv64` (AT_HWCAP + `/proc/cpuinfo`),
    // and `s390x` (STFLE).
    let isa_builder = cranelift_native::builder().map_err(|e| e.to_string())?;
    isa_builder.finish(settings::Flags::new(flag_builder)).map_err(|e| e.to_string())
});

pub(super) fn shared_cranelift_isa(
) -> Result<&'static std::sync::Arc<dyn cranelift_codegen::isa::TargetIsa>, JitMutatorError> {
    SHARED_HOST_ISA.as_ref().map_err(|e| JitMutatorError::CodegenError(e.clone()))
}

struct ClifBuilderResetGuard<'a> {
    ctx: &'a mut FunctionBuilderContext,
    completed: bool,
}

impl ClifBuilderResetGuard<'_> {
    #[inline]
    fn mark_completed(&mut self) {
        self.completed = true;
    }
}

impl Drop for ClifBuilderResetGuard<'_> {
    fn drop(&mut self) {
        if !self.completed {
            *self.ctx = FunctionBuilderContext::new();
        }
    }
}

thread_local! {
    static CLIF_COMPILE_SCRATCH: std::cell::RefCell<(FunctionBuilderContext, Context)> =
        std::cell::RefCell::new((FunctionBuilderContext::new(), Context::new()));
}

pub(super) fn compile_clif_function_with_scratch<F>(
    isa: &dyn cranelift_codegen::isa::TargetIsa,
    func_idx: u32,
    sig: Signature,
    build_fn: F,
) -> Result<Vec<u8>, JitMutatorError>
where
    F: FnOnce(&mut FunctionBuilder<'_>) -> Result<(), JitMutatorError>,
{
    crate::jit::with_compile_stack(|| {
        CLIF_COMPILE_SCRATCH.with(|cell| {
            let mut guard = cell.borrow_mut();
            let (fn_builder_ctx, clif_ctx) = &mut *guard;
            clif_ctx.clear();
            clif_ctx.func.name = UserFuncName::user(0, func_idx);
            clif_ctx.func.signature = sig;
            {
                let mut reset_guard =
                    ClifBuilderResetGuard { ctx: fn_builder_ctx, completed: false };
                let mut builder = FunctionBuilder::new(&mut clif_ctx.func, reset_guard.ctx);
                build_fn(&mut builder)?;
                builder.seal_all_blocks();
                builder.finalize(isa.frontend_config());
                reset_guard.mark_completed();
            }
            super::jit_profile::compile_clif_with_optional_capture(clif_ctx, isa, func_idx)
        })
    })
}

/// Compile a [`MutatorIrProgram`] to native host machine code via Cranelift and publish to W^X RX memory.
pub fn compile_ir_to_cranelift(
    ir: MutatorIrProgram,
) -> Result<CompiledJitMutator, JitMutatorError> {
    verify::verify_ir_program(&ir)?;
    let isa = shared_cranelift_isa()?;
    let call_conv = isa.default_call_conv();
    let mut sig = Signature::new(call_conv);
    sig.params.push(AbiParam::new(types::I64));
    sig.returns.push(AbiParam::new(types::I64));

    let code_bytes = compile_clif_function_with_scratch(isa.as_ref(), 1, sig, |builder| {
        build_cranelift_body(builder, &ir, call_conv)
    })?;
    // SAFETY: `code_bytes` was emitted by Cranelift for `ir` with the `JitEntry` ABI.
    unsafe { CompiledJitMutator::from_emitted_bytes(&code_bytes, ir) }
}

fn build_cranelift_body(
    b: &mut FunctionBuilder<'_>,
    ir: &MutatorIrProgram,
    call_conv: cranelift_codegen::isa::CallConv,
) -> Result<(), JitMutatorError> {
    let entry_block = b.create_block();
    let return_block = b.create_block();
    let timeout_block = b.create_block();
    let error_block = b.create_block();

    b.append_block_params_for_function_params(entry_block);
    b.append_block_param(return_block, types::I64);
    b.append_block_param(error_block, types::I64);
    b.switch_to_block(entry_block);

    let ctx_ptr = b.block_params(entry_block)[0];
    let buf_ptr_var = b.declare_var(types::I64);
    let buf_len_var = b.declare_var(types::I64);
    let max_size_var = b.declare_var(types::I64);
    let seed_var = b.declare_var(types::I64);
    let fuel_var = b.declare_var(types::I64);
    let mutated_var = b.declare_var(types::I64);

    let mut script_vars = Vec::with_capacity(ir.num_vars as usize);
    for _ in 0..ir.num_vars {
        let v = b.declare_var(types::I64);
        let zero = b.ins().iconst(types::I64, 0);
        b.def_var(v, zero);
        script_vars.push(v);
    }

    let init_buf_ptr = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        ctx_ptr,
        JitMutatorContext::BUF_PTR_OFFSET,
    );
    let init_buf_len = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        ctx_ptr,
        JitMutatorContext::BUF_LEN_OFFSET,
    );
    let init_max_size = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        ctx_ptr,
        JitMutatorContext::MAX_SIZE_OFFSET,
    );
    let init_seed =
        b.ins().load(types::I64, MemFlagsData::trusted(), ctx_ptr, JitMutatorContext::SEED_OFFSET);
    let init_fuel =
        b.ins().load(types::I64, MemFlagsData::trusted(), ctx_ptr, JitMutatorContext::FUEL_OFFSET);
    let zero = b.ins().iconst(types::I64, 0);

    b.def_var(buf_ptr_var, init_buf_ptr);
    b.def_var(buf_len_var, init_buf_len);
    b.def_var(max_size_var, init_max_size);
    b.def_var(seed_var, init_seed);
    b.def_var(fuel_var, init_fuel);
    b.def_var(mutated_var, zero);

    let var_intervals = compute_var_intervals(&ir.stmts, ir.num_vars);
    let buf_rel_hi = vec![None; ir.num_vars as usize];
    let mut st = MutatorClifState {
        ctx_ptr,
        buf_ptr_var,
        buf_len_var,
        max_size_var,
        seed_var,
        fuel_var,
        mutated_var,
        script_vars,
        var_intervals,
        buf_rel_hi,
        min_buf_len: 0,
        next_clif_var: 6 + ir.num_vars,
        loop_exit_stack: Vec::new(),
        loop_continue_stack: Vec::new(),
        return_block,
        timeout_block,
        error_block,
        call_conv,
    };

    for stmt in &ir.stmts {
        lower_stmt(b, &mut st, stmt)?;
    }

    let final_mut = b.use_var(st.mutated_var);
    b.ins().jump(st.return_block, &[BlockArg::Value(final_mut)]);

    emit_epilogue_blocks(b, &st);
    Ok(())
}

fn emit_epilogue_blocks(b: &mut FunctionBuilder<'_>, st: &MutatorClifState) {
    b.switch_to_block(st.return_block);
    let status_val = b.block_params(st.return_block)[0];
    let final_seed = b.use_var(st.seed_var);
    let final_fuel = b.use_var(st.fuel_var);
    let final_mut = b.use_var(st.mutated_var);
    b.ins().store(MemFlagsData::trusted(), final_seed, st.ctx_ptr, JitMutatorContext::SEED_OFFSET);
    b.ins().store(MemFlagsData::trusted(), final_fuel, st.ctx_ptr, JitMutatorContext::FUEL_OFFSET);
    b.ins().store(
        MemFlagsData::trusted(),
        final_mut,
        st.ctx_ptr,
        JitMutatorContext::MUTATED_OFFSET,
    );
    b.ins().store(
        MemFlagsData::trusted(),
        status_val,
        st.ctx_ptr,
        JitMutatorContext::STATUS_OFFSET,
    );
    b.ins().return_(&[status_val]);

    b.switch_to_block(st.timeout_block);
    let to_seed = b.use_var(st.seed_var);
    let zero_fuel = b.ins().iconst(types::I64, 0);
    let to_status = b.ins().iconst(types::I64, JIT_STATUS_TIMEOUT as i64);
    b.ins().store(MemFlagsData::trusted(), to_seed, st.ctx_ptr, JitMutatorContext::SEED_OFFSET);
    b.ins().store(MemFlagsData::trusted(), zero_fuel, st.ctx_ptr, JitMutatorContext::FUEL_OFFSET);
    b.ins().store(MemFlagsData::trusted(), to_status, st.ctx_ptr, JitMutatorContext::STATUS_OFFSET);
    b.ins().return_(&[to_status]);

    b.switch_to_block(st.error_block);
    let err_code = b.block_params(st.error_block)[0];
    let err_seed = b.use_var(st.seed_var);
    let err_status = b.ins().iconst(types::I64, JIT_STATUS_RUNTIME_ERROR as i64);
    b.ins().store(MemFlagsData::trusted(), err_seed, st.ctx_ptr, JitMutatorContext::SEED_OFFSET);
    b.ins().store(
        MemFlagsData::trusted(),
        err_code,
        st.ctx_ptr,
        JitMutatorContext::ERROR_CODE_OFFSET,
    );
    b.ins().store(
        MemFlagsData::trusted(),
        err_status,
        st.ctx_ptr,
        JitMutatorContext::STATUS_OFFSET,
    );
    b.ins().return_(&[err_status]);
}

pub(super) fn reload_ctx_buffer_vars(b: &mut FunctionBuilder<'_>, st: &MutatorClifState) {
    let new_ptr = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::BUF_PTR_OFFSET,
    );
    let new_len = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::BUF_LEN_OFFSET,
    );
    let new_mut = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::MUTATED_OFFSET,
    );
    b.def_var(st.buf_ptr_var, new_ptr);
    b.def_var(st.buf_len_var, new_len);
    b.def_var(st.mutated_var, new_mut);
}

pub(super) fn flush_ctx_vars_before_host_call(b: &mut FunctionBuilder<'_>, st: &MutatorClifState) {
    let cur_ptr = b.use_var(st.buf_ptr_var);
    let cur_len = b.use_var(st.buf_len_var);
    let cur_seed = b.use_var(st.seed_var);
    let cur_mut = b.use_var(st.mutated_var);
    b.ins().store(MemFlagsData::trusted(), cur_ptr, st.ctx_ptr, JitMutatorContext::BUF_PTR_OFFSET);
    b.ins().store(MemFlagsData::trusted(), cur_len, st.ctx_ptr, JitMutatorContext::BUF_LEN_OFFSET);
    b.ins().store(MemFlagsData::trusted(), cur_seed, st.ctx_ptr, JitMutatorContext::SEED_OFFSET);
    b.ins().store(MemFlagsData::trusted(), cur_mut, st.ctx_ptr, JitMutatorContext::MUTATED_OFFSET);
}

pub(super) fn reload_seed_from_ctx(b: &mut FunctionBuilder<'_>, st: &MutatorClifState) {
    let s = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        st.ctx_ptr,
        JitMutatorContext::SEED_OFFSET,
    );
    b.def_var(st.seed_var, s);
}

pub(super) fn import_i64_sig(
    b: &mut FunctionBuilder<'_>,
    call_conv: cranelift_codegen::isa::CallConv,
    arity: usize,
    has_ret: bool,
) -> cranelift_codegen::ir::SigRef {
    let ret_len = usize::from(has_ret);
    for (sig_ref, existing) in b.func.dfg.signatures.iter() {
        if existing.call_conv == call_conv
            && existing.params.len() == arity
            && existing.returns.len() == ret_len
        {
            return sig_ref;
        }
    }
    let mut sig = Signature::new(call_conv);
    for _ in 0..arity {
        sig.params.push(AbiParam::new(types::I64));
    }
    if has_ret {
        sig.returns.push(AbiParam::new(types::I64));
    }
    b.import_signature(sig)
}

pub(super) fn emit_indirect_call(
    b: &mut FunctionBuilder<'_>,
    call_conv: cranelift_codegen::isa::CallConv,
    fn_addr: usize,
    args: &[Value],
) {
    let sig_ref = import_i64_sig(b, call_conv, args.len(), false);
    let callee = b.ins().iconst(types::I64, fn_addr as i64);
    b.ins().call_indirect(sig_ref, callee, args);
}

pub(super) fn emit_indirect_call_ret_i64(
    b: &mut FunctionBuilder<'_>,
    call_conv: cranelift_codegen::isa::CallConv,
    fn_addr: usize,
    args: &[Value],
) -> Value {
    let sig_ref = import_i64_sig(b, call_conv, args.len(), true);
    let callee = b.ins().iconst(types::I64, fn_addr as i64);
    let inst = b.ins().call_indirect(sig_ref, callee, args);
    b.inst_results(inst)[0]
}

pub(super) fn lower_stmt(
    b: &mut FunctionBuilder<'_>,
    st: &mut MutatorClifState,
    stmt: &MutatorStmt,
) -> Result<(), JitMutatorError> {
    match stmt {
        MutatorStmt::AssignVar { var, expr } => {
            let rel_hi = expr_buf_rel_hi(expr, &st.buf_rel_hi, &st.var_intervals);
            let val = lower_expr(b, st, expr)?;
            let v = *st.script_vars.get(*var as usize).ok_or_else(|| {
                JitMutatorError::CodegenError(format!("unknown script var {var}"))
            })?;
            b.def_var(v, val);
            if let Some(slot) = st.buf_rel_hi.get_mut(*var as usize) {
                *slot = rel_hi;
            }
        }
        MutatorStmt::If { cond, then_body, else_body } => {
            let guard_min = extract_early_return_min_buf_len(
                cond,
                then_body,
                else_body,
                &st.buf_rel_hi,
                &st.var_intervals,
            );
            let prev_min = st.min_buf_len;
            let prev_rel = st.buf_rel_hi.clone();
            let cval = lower_expr(b, st, cond)?;
            let (then_b, else_b, merge_b) = (b.create_block(), b.create_block(), b.create_block());
            let is_nonzero = b.ins().icmp_imm_s(IntCC::NotEqual, cval, 0);
            b.ins().brif(is_nonzero, then_b, &[], else_b, &[]);
            b.switch_to_block(then_b);
            for s in then_body {
                lower_stmt(b, st, s)?;
            }
            let then_rel = st.buf_rel_hi.clone();
            b.ins().jump(merge_b, &[]);
            b.switch_to_block(else_b);
            st.min_buf_len = prev_min;
            st.buf_rel_hi = prev_rel;
            for s in else_body {
                lower_stmt(b, st, s)?;
            }
            let else_rel = st.buf_rel_hi.clone();
            b.ins().jump(merge_b, &[]);
            b.switch_to_block(merge_b);
            if let Some(m) = guard_min {
                st.min_buf_len = prev_min.max(m);
                st.buf_rel_hi = else_rel;
            } else if stmts_may_shrink_buf(then_body) || stmts_may_shrink_buf(else_body) {
                st.min_buf_len = 0;
                st.buf_rel_hi.fill(None);
            } else {
                st.min_buf_len = prev_min;
                st.buf_rel_hi = join_buf_rel_hi(&then_rel, &else_rel);
            }
        }
        MutatorStmt::While { cond, body } => {
            loops::lower_while_stmt(b, st, cond, body)?;
        }
        MutatorStmt::RepeatUntil { body, cond } => {
            loops::lower_repeat_until_stmt(b, st, body, cond)?;
        }
        MutatorStmt::ForRange { var, start, end, step, body } => {
            loops::lower_for_range_stmt(b, st, *var, (start, end, step), body)?;
        }
        MutatorStmt::Break => {
            let Some(&exit_b) = st.loop_exit_stack.last() else {
                return Err(JitMutatorError::UnsupportedConstruct(String::from(
                    "break statement outside loop",
                )));
            };
            b.ins().jump(exit_b, &[]);
            let next_b = b.create_block();
            b.switch_to_block(next_b);
        }
        MutatorStmt::Continue => {
            let Some(&cont_b) = st.loop_continue_stack.last() else {
                return Err(JitMutatorError::UnsupportedConstruct(String::from(
                    "continue statement outside loop",
                )));
            };
            b.ins().jump(cont_b, &[]);
            let next_b = b.create_block();
            b.switch_to_block(next_b);
        }
        other => {
            lower_buffer_stmt(b, st, other)?;
            if stmts_may_shrink_buf(core::slice::from_ref(other)) {
                st.min_buf_len = 0;
                st.buf_rel_hi.fill(None);
            }
        }
    }
    Ok(())
}

fn emit_byte_stmt(
    b: &mut FunctionBuilder<'_>,
    st: &mut MutatorClifState,
    index: &MutatorExpr,
    rhs: &MutatorExpr,
    is_1based: bool,
    is_xor: bool,
) -> Result<(), JitMutatorError> {
    let proven = if is_1based {
        is_1based_span_in_bounds(st.min_buf_len, &st.var_intervals, &st.buf_rel_hi, index, 1)
    } else {
        is_0based_byte_in_bounds(st.min_buf_len, &st.var_intervals, &st.buf_rel_hi, index)
    };
    let raw_idx = lower_expr(b, st, index)?;
    let idx0 = if is_1based { b.ins().iadd_imm_s(raw_idx, -1) } else { raw_idx };
    let rhs_val = lower_expr(b, st, rhs)?;
    emit_in_place_byte_write(b, st, idx0, rhs_val, is_xor, proven);
    Ok(())
}

fn lower_buffer_stmt(
    b: &mut FunctionBuilder<'_>,
    st: &mut MutatorClifState,
    stmt: &MutatorStmt,
) -> Result<(), JitMutatorError> {
    let call_conv = st.call_conv;
    match stmt {
        MutatorStmt::SetByte0 { index, value } => {
            emit_byte_stmt(b, st, index, value, false, false)?
        }
        MutatorStmt::SetByte1 { index, value } => emit_byte_stmt(b, st, index, value, true, false)?,
        MutatorStmt::XorByte0 { index, mask } => emit_byte_stmt(b, st, index, mask, false, true)?,
        MutatorStmt::XorByte1 { index, mask } => emit_byte_stmt(b, st, index, mask, true, true)?,
        MutatorStmt::WriteU16Be1 { offset, value }
        | MutatorStmt::WriteU16Le1 { offset, value }
        | MutatorStmt::WriteU32Be1 { offset, value }
        | MutatorStmt::WriteU32Le1 { offset, value } => {
            let (width, big_endian) = match stmt {
                MutatorStmt::WriteU16Be1 { .. } => (2, true),
                MutatorStmt::WriteU16Le1 { .. } => (2, false),
                MutatorStmt::WriteU32Be1 { .. } => (4, true),
                _ => (4, false),
            };
            let proven = is_1based_span_in_bounds(
                st.min_buf_len,
                &st.var_intervals,
                &st.buf_rel_hi,
                offset,
                width,
            );
            let off = lower_expr(b, st, offset)?;
            let val = lower_expr(b, st, value)?;
            emit_in_place_int_write(b, st, off, val, width, big_endian, proven);
            if !proven {
                st.min_buf_len = 0;
                st.buf_rel_hi.fill(None);
            }
        }
        MutatorStmt::AppendByte { value } => {
            emit_append_packed_int(b, st, value, 1)?;
        }
        MutatorStmt::AppendU16Be { value } => {
            emit_append_packed_int(b, st, value, 2)?;
        }
        MutatorStmt::AppendU16Le { value } => {
            emit_append_packed_int(b, st, value, 3)?;
        }
        MutatorStmt::AppendU32Be { value } => {
            emit_append_packed_int(b, st, value, 4)?;
        }
        MutatorStmt::AppendU32Le { value } => {
            emit_append_packed_int(b, st, value, 5)?;
        }
        MutatorStmt::AppendRandBytes { len } => {
            let lval = lower_expr(b, st, len)?;
            flush_ctx_vars_before_host_call(b, st);
            emit_indirect_call(
                b,
                call_conv,
                jit_host_append_rand_bytes as *const () as usize,
                &[st.ctx_ptr, lval],
            );
            reload_seed_from_ctx(b, st);
            reload_ctx_buffer_vars(b, st);
        }
        MutatorStmt::AppendDonorSlice { max_len } => {
            let mval = lower_expr(b, st, max_len)?;
            flush_ctx_vars_before_host_call(b, st);
            emit_indirect_call(
                b,
                call_conv,
                jit_host_append_donor_slice as *const () as usize,
                &[st.ctx_ptr, mval],
            );
            reload_seed_from_ctx(b, st);
            reload_ctx_buffer_vars(b, st);
        }
        MutatorStmt::SliceBuf1 { start, end } => {
            let sval = lower_expr(b, st, start)?;
            let eval = lower_expr(b, st, end)?;
            flush_ctx_vars_before_host_call(b, st);
            emit_indirect_call(
                b,
                call_conv,
                jit_host_slice_buf as *const () as usize,
                &[st.ctx_ptr, sval, eval],
            );
            reload_ctx_buffer_vars(b, st);
        }
        other => lower_const_or_return_stmt(b, st, other)?,
    }
    Ok(())
}

fn lower_const_or_return_stmt(
    b: &mut FunctionBuilder<'_>,
    st: &mut MutatorClifState,
    stmt: &MutatorStmt,
) -> Result<(), JitMutatorError> {
    let call_conv = st.call_conv;
    match stmt {
        MutatorStmt::SetConstBytes { const_idx } => {
            flush_ctx_vars_before_host_call(b, st);
            let c_arg = b.ins().iconst(types::I64, i64::from(*const_idx));
            emit_indirect_call(
                b,
                call_conv,
                jit_host_set_const as *const () as usize,
                &[st.ctx_ptr, c_arg],
            );
            reload_ctx_buffer_vars(b, st);
        }
        MutatorStmt::AppendConstBytes { const_idx } => {
            flush_ctx_vars_before_host_call(b, st);
            let c_arg = b.ins().iconst(types::I64, i64::from(*const_idx));
            emit_indirect_call(
                b,
                call_conv,
                jit_host_append_const as *const () as usize,
                &[st.ctx_ptr, c_arg],
            );
            reload_ctx_buffer_vars(b, st);
        }
        MutatorStmt::PatchConst { offset, const_idx } => {
            let off_val = lower_expr(b, st, offset)?;
            flush_ctx_vars_before_host_call(b, st);
            let c_arg = b.ins().iconst(types::I64, i64::from(*const_idx));
            emit_indirect_call(
                b,
                call_conv,
                jit_host_patch_const as *const () as usize,
                &[st.ctx_ptr, off_val, c_arg],
            );
            reload_ctx_buffer_vars(b, st);
        }
        MutatorStmt::PatchRandBytes { offset, len } => {
            let off_val = lower_expr(b, st, offset)?;
            let len_val = lower_expr(b, st, len)?;
            flush_ctx_vars_before_host_call(b, st);
            emit_indirect_call(
                b,
                call_conv,
                jit_host_patch_rand_bytes as *const () as usize,
                &[st.ctx_ptr, off_val, len_val],
            );
            reload_seed_from_ctx(b, st);
            reload_ctx_buffer_vars(b, st);
        }
        MutatorStmt::SpliceConst { offset, delete_len, const_idx } => {
            let off_val = lower_expr(b, st, offset)?;
            let del_val = lower_expr(b, st, delete_len)?;
            flush_ctx_vars_before_host_call(b, st);
            let c_arg = b.ins().iconst(types::I64, i64::from(*const_idx));
            emit_indirect_call(
                b,
                call_conv,
                jit_host_splice_const as *const () as usize,
                &[st.ctx_ptr, off_val, del_val, c_arg],
            );
            reload_ctx_buffer_vars(b, st);
        }
        MutatorStmt::SpliceDonor { offset, delete_len, max_len } => {
            let off_val = lower_expr(b, st, offset)?;
            let del_val = lower_expr(b, st, delete_len)?;
            let max_val = lower_expr(b, st, max_len)?;
            flush_ctx_vars_before_host_call(b, st);
            emit_indirect_call(
                b,
                call_conv,
                jit_host_splice_donor as *const () as usize,
                &[st.ctx_ptr, off_val, del_val, max_val],
            );
            reload_seed_from_ctx(b, st);
            reload_ctx_buffer_vars(b, st);
        }
        MutatorStmt::AppendSnippetFromPool {
            pool_idx,
            choice_expr,
            max_append_threshold,
            fallback_prefix_len,
        } => {
            let choice_val = lower_expr(b, st, choice_expr)?;
            flush_ctx_vars_before_host_call(b, st);
            let p_arg = b.ins().iconst(types::I64, i64::from(*pool_idx));
            let packed = ((*max_append_threshold as u64) << 32)
                | ((*fallback_prefix_len as u64) & 0xffff_ffff);
            let b_arg = b.ins().iconst(types::I64, packed as i64);
            emit_indirect_call(
                b,
                call_conv,
                jit_host_append_snippet as *const () as usize,
                &[st.ctx_ptr, p_arg, choice_val, b_arg],
            );
            reload_ctx_buffer_vars(b, st);
        }
        other => lower_return_or_dyn_stmt(b, st, other)?,
    }
    Ok(())
}

fn lower_return_or_dyn_stmt(
    b: &mut FunctionBuilder<'_>,
    st: &mut MutatorClifState,
    stmt: &MutatorStmt,
) -> Result<(), JitMutatorError> {
    match stmt {
        MutatorStmt::ClampMaxSize => {
            flush_ctx_vars_before_host_call(b, st);
            emit_indirect_call(
                b,
                st.call_conv,
                jit_host_clamp_max_size as *const () as usize,
                &[st.ctx_ptr],
            );
            reload_ctx_buffer_vars(b, st);
        }
        MutatorStmt::ReturnCurrent => {
            let cur_mut = b.use_var(st.mutated_var);
            b.ins().jump(st.return_block, &[BlockArg::Value(cur_mut)]);
            let next_b = b.create_block();
            b.switch_to_block(next_b);
        }
        MutatorStmt::ReturnMutated => {
            let one = b.ins().iconst(types::I64, JIT_STATUS_MUTATED as i64);
            b.ins().jump(st.return_block, &[BlockArg::Value(one)]);
            let next_b = b.create_block();
            b.switch_to_block(next_b);
        }
        MutatorStmt::ReturnSkipped => {
            let zero = b.ins().iconst(types::I64, JIT_STATUS_SKIPPED as i64);
            b.def_var(st.mutated_var, zero);
            b.ins().jump(st.return_block, &[BlockArg::Value(zero)]);
            let next_b = b.create_block();
            b.switch_to_block(next_b);
        }
        MutatorStmt::RaiseError { error_idx } => {
            let e_code = b.ins().iconst(types::I64, i64::from(*error_idx));
            b.ins().jump(st.error_block, &[BlockArg::Value(e_code)]);
            let next_b = b.create_block();
            b.switch_to_block(next_b);
        }
        other => lower_dyn_stmt(b, st, other)?,
    }
    Ok(())
}

fn lower_dyn_stmt(
    b: &mut FunctionBuilder<'_>,
    st: &mut MutatorClifState,
    stmt: &MutatorStmt,
) -> Result<(), JitMutatorError> {
    let call_conv = st.call_conv;
    match stmt {
        MutatorStmt::DynBytesClear { slot } => {
            let s_arg = b.ins().iconst(types::I64, i64::from(*slot));
            emit_indirect_call(
                b,
                call_conv,
                jit_host_dyn_clear as *const () as usize,
                &[st.ctx_ptr, s_arg],
            );
        }
        MutatorStmt::DynBytesAppendConst { slot, const_idx } => {
            let s_arg = b.ins().iconst(types::I64, i64::from(*slot));
            let c_arg = b.ins().iconst(types::I64, i64::from(*const_idx));
            emit_indirect_call(
                b,
                call_conv,
                jit_host_dyn_append_const as *const () as usize,
                &[st.ctx_ptr, s_arg, c_arg],
            );
        }
        MutatorStmt::DynBytesAppendDyn { dst_slot, src_slot } => {
            let d_arg = b.ins().iconst(types::I64, i64::from(*dst_slot));
            let s_arg = b.ins().iconst(types::I64, i64::from(*src_slot));
            emit_indirect_call(
                b,
                call_conv,
                jit_host_dyn_append_dyn as *const () as usize,
                &[st.ctx_ptr, d_arg, s_arg],
            );
        }
        MutatorStmt::DynBytesAppendByte { slot, value } => {
            let val = lower_expr(b, st, value)?;
            let s_arg = b.ins().iconst(types::I64, i64::from(*slot));
            emit_indirect_call(
                b,
                call_conv,
                jit_host_dyn_append_byte as *const () as usize,
                &[st.ctx_ptr, s_arg, val],
            );
        }
        MutatorStmt::DynBytesAppendIntDec { slot, value } => {
            let val = lower_expr(b, st, value)?;
            let s_arg = b.ins().iconst(types::I64, i64::from(*slot));
            emit_indirect_call(
                b,
                call_conv,
                jit_host_dyn_append_int_dec as *const () as usize,
                &[st.ctx_ptr, s_arg, val],
            );
        }
        MutatorStmt::DynBytesAppendPoolItem { slot, pool_idx, index_1based } => {
            let idx_val = lower_expr(b, st, index_1based)?;
            let s_arg = b.ins().iconst(types::I64, i64::from(*slot));
            let p_arg = b.ins().iconst(types::I64, i64::from(*pool_idx));
            emit_indirect_call(
                b,
                call_conv,
                jit_host_dyn_append_pool_item as *const () as usize,
                &[st.ctx_ptr, s_arg, p_arg, idx_val],
            );
        }
        MutatorStmt::DynBytesAppendTupleItem { dst_slot, base_slot, len, index_1based } => {
            let idx_val = lower_expr(b, st, index_1based)?;
            let d_arg = b.ins().iconst(types::I64, i64::from(*dst_slot));
            let packed = ((u64::from(*base_slot)) << 32) | (u64::from(*len) & 0xffff_ffff);
            let p_arg = b.ins().iconst(types::I64, packed as i64);
            emit_indirect_call(
                b,
                call_conv,
                jit_host_dyn_append_tuple_item as *const () as usize,
                &[st.ctx_ptr, d_arg, p_arg, idx_val],
            );
        }
        other => lower_dyn_sub_or_patch_stmt(b, st, other)?,
    }
    Ok(())
}

fn lower_dyn_sub_or_patch_stmt(
    b: &mut FunctionBuilder<'_>,
    st: &mut MutatorClifState,
    stmt: &MutatorStmt,
) -> Result<(), JitMutatorError> {
    let call_conv = st.call_conv;
    match stmt {
        MutatorStmt::DynBytesAppendDonorSlice { slot, max_len } => {
            let mval = lower_expr(b, st, max_len)?;
            flush_ctx_vars_before_host_call(b, st);
            let s_arg = b.ins().iconst(types::I64, i64::from(*slot));
            emit_indirect_call(
                b,
                call_conv,
                jit_host_dyn_append_donor_slice as *const () as usize,
                &[st.ctx_ptr, s_arg, mval],
            );
            reload_seed_from_ctx(b, st);
        }
        MutatorStmt::DynBytesAppendRandBytes { slot, len } => {
            let lval = lower_expr(b, st, len)?;
            flush_ctx_vars_before_host_call(b, st);
            let s_arg = b.ins().iconst(types::I64, i64::from(*slot));
            emit_indirect_call(
                b,
                call_conv,
                jit_host_dyn_append_rand_bytes as *const () as usize,
                &[st.ctx_ptr, s_arg, lval],
            );
            reload_seed_from_ctx(b, st);
        }
        MutatorStmt::DynBytesAppendBufSub1 { slot, start, end } => {
            let sval = lower_expr(b, st, start)?;
            let eval = lower_expr(b, st, end)?;
            flush_ctx_vars_before_host_call(b, st);
            let s_arg = b.ins().iconst(types::I64, i64::from(*slot));
            emit_indirect_call(
                b,
                call_conv,
                jit_host_dyn_append_buf_sub1 as *const () as usize,
                &[st.ctx_ptr, s_arg, sval, eval],
            );
        }
        MutatorStmt::DynBytesAppendDynSub1 { dst_slot, src_slot, start, end } => {
            let sval = lower_expr(b, st, start)?;
            let eval = lower_expr(b, st, end)?;
            let packed = ((u64::from(*dst_slot)) << 32) | (u64::from(*src_slot) & 0xffff_ffff);
            let p_arg = b.ins().iconst(types::I64, packed as i64);
            emit_indirect_call(
                b,
                call_conv,
                jit_host_dyn_append_dyn_sub1 as *const () as usize,
                &[st.ctx_ptr, p_arg, sval, eval],
            );
        }
        MutatorStmt::DynBytesAppendQuoted { dst_slot, src_slot } => {
            let d_arg = b.ins().iconst(types::I64, i64::from(*dst_slot));
            let s_arg = b.ins().iconst(types::I64, i64::from(*src_slot));
            emit_indirect_call(
                b,
                call_conv,
                jit_host_dyn_append_quoted as *const () as usize,
                &[st.ctx_ptr, d_arg, s_arg],
            );
        }
        MutatorStmt::DynBytesGsubPlain { dst_slot, src_slot, needle_slot, repl_slot } => {
            let d_arg = b.ins().iconst(types::I64, i64::from(*dst_slot));
            let s_arg = b.ins().iconst(types::I64, i64::from(*src_slot));
            let packed = ((u64::from(*needle_slot)) << 32) | (u64::from(*repl_slot) & 0xffff_ffff);
            let p_arg = b.ins().iconst(types::I64, packed as i64);
            emit_indirect_call(
                b,
                call_conv,
                jit_host_dyn_gsub_plain as *const () as usize,
                &[st.ctx_ptr, d_arg, s_arg, p_arg],
            );
        }
        other => lower_dyn_buf_or_list_stmt(b, st, other)?,
    }
    Ok(())
}

fn lower_dyn_buf_or_list_stmt(
    b: &mut FunctionBuilder<'_>,
    st: &mut MutatorClifState,
    stmt: &MutatorStmt,
) -> Result<(), JitMutatorError> {
    let call_conv = st.call_conv;
    match stmt {
        MutatorStmt::DynBytesPatchFromBuf { dst_slot, offset, rep_slot } => {
            let off_val = lower_expr(b, st, offset)?;
            flush_ctx_vars_before_host_call(b, st);
            let packed = ((u64::from(*dst_slot)) << 32) | (u64::from(*rep_slot) & 0xffff_ffff);
            let p_arg = b.ins().iconst(types::I64, packed as i64);
            emit_indirect_call(
                b,
                call_conv,
                jit_host_dyn_patch_from_buf as *const () as usize,
                &[st.ctx_ptr, p_arg, off_val],
            );
        }
        MutatorStmt::DynBytesSpliceFromBuf { dst_slot, offset, delete_len, rep_slot } => {
            let off_val = lower_expr(b, st, offset)?;
            let del_val = lower_expr(b, st, delete_len)?;
            flush_ctx_vars_before_host_call(b, st);
            let packed = ((u64::from(*dst_slot)) << 32) | (u64::from(*rep_slot) & 0xffff_ffff);
            let p_arg = b.ins().iconst(types::I64, packed as i64);
            emit_indirect_call(
                b,
                call_conv,
                jit_host_dyn_splice_from_buf as *const () as usize,
                &[st.ctx_ptr, p_arg, off_val, del_val],
            );
        }
        MutatorStmt::SetDynBytes { slot } => {
            flush_ctx_vars_before_host_call(b, st);
            let s_arg = b.ins().iconst(types::I64, i64::from(*slot));
            emit_indirect_call(
                b,
                call_conv,
                jit_host_set_dyn as *const () as usize,
                &[st.ctx_ptr, s_arg],
            );
            reload_ctx_buffer_vars(b, st);
        }
        MutatorStmt::AppendDynBytes { slot } => {
            flush_ctx_vars_before_host_call(b, st);
            let s_arg = b.ins().iconst(types::I64, i64::from(*slot));
            emit_indirect_call(
                b,
                call_conv,
                jit_host_append_dyn as *const () as usize,
                &[st.ctx_ptr, s_arg],
            );
            reload_ctx_buffer_vars(b, st);
        }
        MutatorStmt::PatchDynBytes { offset, slot } => {
            let off_val = lower_expr(b, st, offset)?;
            flush_ctx_vars_before_host_call(b, st);
            let s_arg = b.ins().iconst(types::I64, i64::from(*slot));
            emit_indirect_call(
                b,
                call_conv,
                jit_host_patch_dyn as *const () as usize,
                &[st.ctx_ptr, off_val, s_arg],
            );
            reload_ctx_buffer_vars(b, st);
        }
        MutatorStmt::SpliceDynBytes { offset, delete_len, slot } => {
            let off_val = lower_expr(b, st, offset)?;
            let del_val = lower_expr(b, st, delete_len)?;
            flush_ctx_vars_before_host_call(b, st);
            let s_arg = b.ins().iconst(types::I64, i64::from(*slot));
            emit_indirect_call(
                b,
                call_conv,
                jit_host_splice_dyn as *const () as usize,
                &[st.ctx_ptr, off_val, del_val, s_arg],
            );
            reload_ctx_buffer_vars(b, st);
        }
        other => super::codegen_expr::lower_ext_dyn_stmt(b, st, other)?,
    }
    Ok(())
}

fn emit_append_packed_int(
    b: &mut FunctionBuilder<'_>,
    st: &mut MutatorClifState,
    value: &MutatorExpr,
    mode: u64,
) -> Result<(), JitMutatorError> {
    let val = lower_expr(b, st, value)?;
    flush_ctx_vars_before_host_call(b, st);
    let m_arg = b.ins().iconst(types::I64, mode as i64);
    emit_indirect_call(
        b,
        st.call_conv,
        jit_host_append_packed_int as *const () as usize,
        &[st.ctx_ptr, val, m_arg],
    );
    reload_ctx_buffer_vars(b, st);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_compile_does_not_poison_thread_local_clif_builder_context() {
        let isa = shared_cranelift_isa().expect("shared ISA available");
        let call_conv = isa.default_call_conv();
        let mut sig = Signature::new(call_conv);
        sig.params.push(AbiParam::new(types::I64));
        sig.returns.push(AbiParam::new(types::I64));

        // 1. Trigger an early error mid-lowering after mutating FunctionBuilderContext.
        let err_res = compile_clif_function_with_scratch(isa.as_ref(), 99, sig.clone(), |b| {
            let blk = b.create_block();
            b.append_block_params_for_function_params(blk);
            b.switch_to_block(blk);
            let v = b.declare_var(types::I64);
            let p0 = b.block_params(blk)[0];
            b.def_var(v, p0);
            Err(JitMutatorError::UnsupportedConstruct(String::from("simulated mid-builder error")))
        });
        assert!(err_res.is_err());

        // 2. Immediately compile a valid function on the same thread: must succeed without
        //    panicking on `assertion failed: func_ctx.is_empty()`.
        let ok_bytes = compile_clif_function_with_scratch(isa.as_ref(), 100, sig, |b| {
            let blk = b.create_block();
            b.append_block_params_for_function_params(blk);
            b.switch_to_block(blk);
            let c = b.ins().iconst(types::I64, 7);
            b.ins().return_(&[c]);
            Ok(())
        })
        .expect("subsequent compile on same thread must succeed");
        assert!(!ok_bytes.is_empty());
    }

    #[test]
    fn shared_host_isa_discovers_native_cpu_features() {
        let isa = shared_cranelift_isa().expect("shared host ISA available");
        let flags = isa.isa_flags();
        let has_flag = |name: &str| flags.iter().find(|f| f.name == name).and_then(|f| f.as_bool());
        #[cfg(target_arch = "x86_64")]
        {
            for (flag, detected) in [
                ("has_sse41", std::is_x86_feature_detected!("sse4.1")),
                ("has_sse42", std::is_x86_feature_detected!("sse4.2")),
                ("has_avx", std::is_x86_feature_detected!("avx")),
                ("has_avx2", std::is_x86_feature_detected!("avx2")),
                ("has_fma", std::is_x86_feature_detected!("fma")),
                ("has_bmi1", std::is_x86_feature_detected!("bmi1")),
                ("has_bmi2", std::is_x86_feature_detected!("bmi2")),
                ("has_popcnt", std::is_x86_feature_detected!("popcnt")),
                ("has_lzcnt", std::is_x86_feature_detected!("lzcnt")),
            ] {
                assert_eq!(has_flag(flag), Some(detected), "ISA flag {flag} mismatch");
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            assert_eq!(
                has_flag("has_lse"),
                Some(std::arch::is_aarch64_feature_detected!("lse")),
                "ISA flag has_lse mismatch"
            );
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let _ = has_flag;
        assert_eq!(isa.pointer_bits(), 64);
    }
}
