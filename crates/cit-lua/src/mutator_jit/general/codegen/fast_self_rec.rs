//! Unboxed 64-bit integer self-recursive fast-path compilation for Tier-B Cranelift sub-functions.
//!
//! For any non-vararg, label-free Lua sub-function (`1..=3` parameters, zero local/param upvalue
//! cells) whose body contains only pure 64-bit integer operations, `if` branches, single-value
//! `return`s, and recursive calls through a single upvalue `self_uv`, this pass emits a
//! position-independent two-function blob in a single `Vec<u8>`:
//!
//! 1. **Boxed entry wrapper** (offset `0`, standard 6-arg Lua sub-function ABI): verifies
//!    `hook_mask == 0`, `nargs >= param_count`, all params are inline `int48`, active
//!    `frame_trace[call_depth - 1]` identifies a bare Lua proto `cur_pid`, and
//!    `upvalues[upval_remap[self_uv]] == make_tagged(KIND_CLOSURE, cur_pid)`. When all checks
//!    pass, unboxes params and executes a direct PC-relative call to the unboxed body without
//!    touching `GcShadowFrame`, `frame_trace`, or `multi_rets_dirty` per recursive call; otherwise
//!    falls through to the exact standard boxed sub-function body.
//! 2. **Unboxed recursive kernel** (16-byte-aligned offset `fast_off`, signature
//!    `(ctx_ptr: i64, p0: i64, ..., depth: i64) -> i64`): executes direct PC-relative self-calls
//!    patched via `cit::reloc`, enforcing identical `MAX_LUA_CALL_DEPTH` (`512`) and `ctx.fuel`
//!    limits and reconstructing `frame_trace` on cold abort.

use std::collections::{HashMap, HashSet};

use cranelift_codegen::binemit::Reloc;
use cranelift_codegen::control::ControlPlane;
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    types, AbiParam, Block as ClifBlock, BlockArg, ExtFuncData, ExternalName, FuncRef, InstBuilder,
    MemFlagsData, Signature, UserExternalName, UserFuncName, Value,
};
use cranelift_codegen::isa::{CallConv, TargetIsa};
use cranelift_codegen::{Context, RelocTarget};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};

use super::super::fast_types::{CLOSURE_TAG_HI_S, MULTI_RET_ONE};
use super::super::runtime::{ctx_and_arena, raise_dynamic_error};
use super::super::vm_meta::{
    FRAME_TAG_BUILTIN_BIT, FRAME_TAG_LUA_FLAGS_MASK, FRAME_TAG_MAIN_CHUNK,
};
use super::super::{GeneralExpr, GeneralFuncIr, GeneralStmt, MAX_LUA_CALL_DEPTH};
use super::int_ssa::{emit_lua_pos_const_divmod, emit_lua_shift};
use super::loops::{emit_is_int48, emit_unbox_int48};
use super::{emit_call_void, FuncCompileSpec};
use crate::jit::mutator_jit::lua_parser::LuaTok;
use crate::jit::mutator_jit::{JitMutatorContext, JitMutatorError, JIT_STATUS_TIMEOUT};

const FAST_KERNEL_EXT_INDEX: u32 = 1;
const CODE_ALIGN_BYTES: usize = 16;
const STACK_OVERFLOW_MSG: &str = "C stack overflow (max recursion depth 512)";

use super::super::self_rec_analysis::{analyze_fast_i64_self_rec, SelfRecPlan};

/// Cold abort handler invoked from an unboxed self-recursive kernel when `depth >= MAX_LUA_CALL_DEPTH`
/// (`is_overflow != 0`) or `ctx.fuel` reaches zero (`is_overflow == 0`).
pub(crate) extern "C" fn jit_gen_abort_fast_self_rec(
    ctx_ptr: *mut JitMutatorContext,
    is_overflow: u64,
    depth: u64,
) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return;
    };
    let base_depth = ctx.call_depth as usize;
    let target_depth = (depth as usize).min(MAX_LUA_CALL_DEPTH + 1);
    if base_depth > 0 && base_depth <= arena.frame_trace.len() {
        let raw_tag = (arena.frame_trace[base_depth - 1] & 0xFFFF_FFFF) as u32;
        let cur_tag = u64::from(if raw_tag == FRAME_TAG_MAIN_CHUNK {
            raw_tag
        } else {
            raw_tag & !FRAME_TAG_LUA_FLAGS_MASK
        });
        arena.ensure_frame_trace();
        let fill_end = target_depth.min(arena.frame_trace.len());
        for slot in &mut arena.frame_trace[base_depth..fill_end] {
            *slot = cur_tag;
        }
        ctx.call_depth = fill_end as u32;
        arena.call_depth = fill_end;
    }
    if is_overflow != 0 {
        let _ = raise_dynamic_error(ctx, arena, STACK_OVERFLOW_MSG);
    } else {
        ctx.fuel = 0;
        ctx.status = JIT_STATUS_TIMEOUT;
    }
    // Restore the caller's entry call depth so `pcall(f, ...)` (which decrements `call_depth` by
    // 1 on return from `exec_call_trampoline_opts`) never leaks the synthesized fast-kernel depth.
    ctx.call_depth = base_depth as u32;
    arena.call_depth = base_depth;
}

/// Attempts to compile a sub-function into a two-entry position-independent blob (wrapper +
/// unboxed PC-relative `i64` recursive kernel). Returns `Ok(None)` if ineligible or unsupported.
pub(super) fn try_compile_fast_self_rec_sub(
    isa: &dyn TargetIsa,
    call_conv: CallConv,
    spec: &FuncCompileSpec<'_>,
) -> Result<Option<Vec<u8>>, JitMutatorError> {
    if spec.is_main
        || crate::jit::mutator_jit::jit_profile::is_jit_profile_capture_active()
        || !cfg!(any(target_arch = "x86_64", target_arch = "aarch64", target_arch = "riscv64"))
    {
        return Ok(None);
    }
    let Some(plan) = analyze_fast_i64_self_rec(spec.func_ir) else {
        return Ok(None);
    };
    let fast_sig = build_fast_kernel_sig(call_conv, plan.param_count);
    let (wrapper_bytes, wrapper_relocs) =
        compile_with_user_relocs(isa, spec.func_idx, build_sub_sig(call_conv), |b| {
            build_guarded_wrapper(b, spec, call_conv, &plan, fast_sig.clone())
        })?;
    let (fast_bytes, fast_relocs) = compile_with_user_relocs(
        isa,
        spec.func_idx.wrapping_add(0x4000_0000),
        fast_sig.clone(),
        |b| build_fast_kernel(b, spec.func_ir, call_conv, &plan, fast_sig),
    )?;

    let fast_off = (wrapper_bytes.len() + (CODE_ALIGN_BYTES - 1)) & !(CODE_ALIGN_BYTES - 1);
    let mut combined = Vec::with_capacity(fast_off + fast_bytes.len());
    combined.extend_from_slice(&wrapper_bytes);
    combined.resize(fast_off, 0);
    combined.extend_from_slice(&fast_bytes);

    if !patch_kernel_relocs(&mut combined, 0, &wrapper_relocs, fast_off)
        || !patch_kernel_relocs(&mut combined, fast_off, &fast_relocs, fast_off)
    {
        return Ok(None);
    }
    Ok(Some(combined))
}

fn build_sub_sig(call_conv: CallConv) -> Signature {
    let mut sig = Signature::new(call_conv);
    for _ in 0..6 {
        sig.params.push(AbiParam::new(types::I64));
    }
    sig.returns.push(AbiParam::new(types::I64));
    sig
}

fn build_fast_kernel_sig(call_conv: CallConv, param_count: usize) -> Signature {
    let mut sig = Signature::new(call_conv);
    // `(ctx_ptr, p0, [p1, [p2]], depth) -> i64`
    for _ in 0..(param_count + 2) {
        sig.params.push(AbiParam::new(types::I64));
    }
    sig.returns.push(AbiParam::new(types::I64));
    sig
}

struct CapturedReloc {
    offset: usize,
    kind: Reloc,
    addend: i64,
}

fn compile_with_user_relocs<F>(
    isa: &dyn TargetIsa,
    func_idx: u32,
    sig: Signature,
    build_fn: F,
) -> Result<(Vec<u8>, Vec<CapturedReloc>), JitMutatorError>
where
    F: FnOnce(&mut FunctionBuilder<'_>) -> Result<(), JitMutatorError>,
{
    crate::jit::with_compile_stack(|| {
        let mut fb_ctx = FunctionBuilderContext::new();
        let mut clif_ctx = Context::new();
        clif_ctx.func.name = UserFuncName::user(0, func_idx);
        clif_ctx.func.signature = sig;
        {
            let mut b = FunctionBuilder::new(&mut clif_ctx.func, &mut fb_ctx);
            build_fn(&mut b)?;
            b.seal_all_blocks();
            b.finalize(isa.frontend_config());
        }
        let mut ctrl = ControlPlane::default();
        clif_ctx
            .compile(isa, &mut ctrl)
            .map_err(|e| JitMutatorError::CodegenError(format!("{e:?}")))?;
        let compiled = clif_ctx.compiled_code().ok_or_else(|| {
            JitMutatorError::CodegenError(String::from("Cranelift produced no compiled buffer"))
        })?;
        let mut relocs = Vec::with_capacity(compiled.buffer.relocs().len());
        for r in compiled.buffer.relocs() {
            let is_fast_target = matches!(
                r.target,
                RelocTarget::ExternalName(ExternalName::User(uref))
                    if clif_ctx.func.params.user_named_funcs().get(uref)
                        == Some(&UserExternalName { namespace: 0, index: FAST_KERNEL_EXT_INDEX })
            );
            if !is_fast_target {
                return Err(JitMutatorError::CodegenError(String::from(
                    "unexpected relocation in fast self-recursive kernel",
                )));
            }
            relocs.push(CapturedReloc {
                offset: r.offset as usize,
                kind: r.kind,
                addend: r.addend,
            });
        }
        Ok((compiled.code_buffer().to_vec(), relocs))
    })
}

fn patch_kernel_relocs(
    buf: &mut [u8],
    base_off: usize,
    relocs: &[CapturedReloc],
    target_off: usize,
) -> bool {
    for r in relocs {
        let site = base_off + r.offset;
        let ok = match r.kind {
            #[cfg(target_arch = "x86_64")]
            Reloc::X86CallPCRel4 => {
                // `slot_rx_addr` is `0` because `buf` is indexed from offset 0 (`pc = 0 + site`).
                r.addend == -4 && cit::reloc::patch_x86_64_rel32(buf, site, 0, target_off).is_ok()
            }
            #[cfg(target_arch = "aarch64")]
            Reloc::Arm64Call => {
                r.addend == 0
                    && cit::reloc::patch_aarch64_branch26(buf, site, 0, target_off).is_ok()
            }
            #[cfg(target_arch = "riscv64")]
            Reloc::RiscvCallPlt => {
                // `RiscvCallPlt` is emitted on an 8-byte `AUIPC ra, hi20; JALR ra, lo12(ra)` pair;
                // `JALR` uses the same I-type `imm[11:0]` bit layout as `ADDI`.
                r.addend == 0
                    && cit::reloc::patch_riscv64_auipc_addi(buf, site, 0, target_off).is_ok()
            }
            _ => false,
        };
        if !ok {
            return false;
        }
    }
    true
}

fn import_fast_kernel_ref(b: &mut FunctionBuilder<'_>, fast_sig: Signature) -> FuncRef {
    let sig_ref = b.import_signature(fast_sig);
    let uref = b.func.declare_imported_user_function(UserExternalName {
        namespace: 0,
        index: FAST_KERNEL_EXT_INDEX,
    });
    b.import_function(ExtFuncData {
        name: ExternalName::User(uref),
        signature: sig_ref,
        colocated: true,
        patchable: false,
    })
}

fn emit_wrapper_pre_guard(
    b: &mut FunctionBuilder<'_>,
    params: &[Value],
    plan: &SelfRecPlan,
) -> (Value, Value, Value, Value, Value) {
    let (ctx_ptr, nargs) = (params[0], params[5]);
    let hm = b.ins().uload8(
        types::I64,
        MemFlagsData::trusted(),
        ctx_ptr,
        JitMutatorContext::HOOK_MASK_OFFSET,
    );
    let no_hk = b.ins().icmp_imm_s(IntCC::Equal, hm, 0);
    let enough_args =
        b.ins().icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, nargs, plan.param_count as i64);
    let mut ok = b.ins().band(no_hk, enough_args);
    for i in 0..plan.param_count {
        let is_i = emit_is_int48(b, params[1 + i]);
        ok = b.ins().band(ok, is_i);
    }
    let remap_ptr = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        ctx_ptr,
        JitMutatorContext::UPVAL_REMAP_PTR_OFFSET,
    );
    let upvals_ptr = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        ctx_ptr,
        JitMutatorContext::UPVALUES_PTR_OFFSET,
    );
    let trace_ptr = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        ctx_ptr,
        JitMutatorContext::FRAME_TRACE_PTR_OFFSET,
    );
    let depth =
        b.ins().uload32(MemFlagsData::trusted(), ctx_ptr, JitMutatorContext::CALL_DEPTH_OFFSET);
    let has_remap = b.ins().icmp_imm_s(IntCC::NotEqual, remap_ptr, 0);
    let has_upvals = b.ins().icmp_imm_s(IntCC::NotEqual, upvals_ptr, 0);
    let has_trace = b.ins().icmp_imm_s(IntCC::NotEqual, trace_ptr, 0);
    let has_ut = b.ins().band(has_upvals, has_trace);
    let has_ptrs = b.ins().band(has_remap, has_ut);
    let depth_gt0 = b.ins().icmp_imm_s(IntCC::UnsignedGreaterThan, depth, 0);
    let depth_lt = b.ins().icmp_imm_s(IntCC::UnsignedLessThan, depth, MAX_LUA_CALL_DEPTH as i64);
    let depth_ok = b.ins().band(depth_gt0, depth_lt);
    let pd_ok = b.ins().band(has_ptrs, depth_ok);
    let pre_ok = b.ins().band(ok, pd_ok);
    (pre_ok, remap_ptr, upvals_ptr, trace_ptr, depth)
}

fn build_guarded_wrapper(
    b: &mut FunctionBuilder<'_>,
    spec: &FuncCompileSpec<'_>,
    call_conv: CallConv,
    plan: &SelfRecPlan,
    fast_sig: Signature,
) -> Result<(), JitMutatorError> {
    let guard_entry = b.create_block();
    b.append_block_params_for_function_params(guard_entry);
    let fast_call_b = b.create_block();
    let slow_entry = b.create_block();
    b.set_cold_block(slow_entry);
    for _ in 0..6 {
        b.append_block_param(slow_entry, types::I64);
    }

    b.switch_to_block(guard_entry);
    let params = b.block_params(guard_entry).to_vec();
    let ctx_ptr = params[0];
    let (pre_ok, remap_ptr, upvals_ptr, trace_ptr, depth) =
        emit_wrapper_pre_guard(b, &params, plan);
    let slow_args: Vec<BlockArg> = params.iter().copied().map(BlockArg::Value).collect();
    let ptr_chk_b = b.create_block();
    b.ins().brif(pre_ok, ptr_chk_b, &[], slow_entry, &slow_args);

    b.switch_to_block(ptr_chk_b);
    let prev_idx = b.ins().iadd_imm_s(depth, -1);
    let prev_off = b.ins().ishl_imm_u(prev_idx, 3);
    let trace_addr = b.ins().iadd(trace_ptr, prev_off);
    let cur_tag = b.ins().uload32(MemFlagsData::trusted(), trace_addr, 0);
    let builtin_bit = b.ins().band_imm_u(cur_tag, i64::from(FRAME_TAG_BUILTIN_BIT));
    let not_builtin = b.ins().icmp_imm_s(IntCC::Equal, builtin_bit, 0);
    let not_main = b.ins().icmp_imm_s(IntCC::NotEqual, cur_tag, i64::from(FRAME_TAG_MAIN_CHUNK));
    let cur_pid = b.ins().band_imm_u(cur_tag, i64::from(!FRAME_TAG_LUA_FLAGS_MASK));
    let hi = b.ins().iconst(types::I64, CLOSURE_TAG_HI_S << 32);
    let expected_cls = b.ins().bor(hi, cur_pid);
    let cell_idx = b.ins().uload32(
        MemFlagsData::trusted(),
        remap_ptr,
        (plan.self_uv as i32).saturating_mul(4),
    );
    let cell_off = b.ins().ishl_imm_u(cell_idx, 3);
    let uv_addr = b.ins().iadd(upvals_ptr, cell_off);
    let uv_val = b.ins().load(types::I64, MemFlagsData::trusted(), uv_addr, 0);
    let same_self = b.ins().icmp(IntCC::Equal, uv_val, expected_cls);
    let tag_ok = b.ins().band(not_builtin, not_main);
    let all_ok = b.ins().band(same_self, tag_ok);
    b.ins().brif(all_ok, fast_call_b, &[], slow_entry, &slow_args);

    b.switch_to_block(fast_call_b);
    let fref = import_fast_kernel_ref(b, fast_sig);
    let mut call_args = Vec::with_capacity(plan.param_count + 2);
    call_args.push(ctx_ptr);
    for i in 0..plan.param_count {
        call_args.push(emit_unbox_int48(b, params[1 + i]));
    }
    call_args.push(depth);
    let call = b.ins().call(fref, &call_args);
    let raw_res = b.inst_results(call)[0];
    let st_val =
        b.ins().uload32(MemFlagsData::trusted(), ctx_ptr, JitMutatorContext::STATUS_OFFSET);
    let ok_ret_b = b.create_block();
    let err_ret_b = b.create_block();
    b.set_cold_block(err_ret_b);
    let is_err = b.ins().icmp_imm_s(IntCC::NotEqual, st_val, 0);
    b.ins().brif(is_err, err_ret_b, &[], ok_ret_b, &[]);

    b.switch_to_block(err_ret_b);
    let nil_v = b.ins().iconst(types::I64, super::super::DYN_NIL as i64);
    b.ins().return_(&[nil_v]);

    b.switch_to_block(ok_ret_b);
    let boxed = emit_box_int_direct(b, call_conv, ctx_ptr, raw_res);
    let one_ret = b.ins().iconst(types::I8, i64::from(MULTI_RET_ONE));
    b.ins().store(
        MemFlagsData::trusted(),
        one_ret,
        ctx_ptr,
        JitMutatorContext::MULTI_RETS_DIRTY_OFFSET,
    );
    b.ins().return_(&[boxed]);

    b.switch_to_block(slow_entry);
    super::build_func_body_from_entry(b, spec, call_conv, None, slow_entry)
}

fn emit_box_int_direct(
    b: &mut FunctionBuilder<'_>,
    call_conv: CallConv,
    ctx_ptr: Value,
    raw: Value,
) -> Value {
    let shl = b.ins().ishl_imm_u(raw, 16);
    let sext = b.ins().sshr_imm_u(shl, 16);
    let fits = b.ins().icmp(IntCC::Equal, raw, sext);
    let (fast_b, slow_b, merge_b) = (b.create_block(), b.create_block(), b.create_block());
    b.set_cold_block(slow_b);
    b.append_block_param(merge_b, types::I64);
    b.ins().brif(fits, fast_b, &[], slow_b, &[]);
    b.switch_to_block(fast_b);
    let mask = b.ins().iconst(types::I64, super::super::INT48_PAYLOAD_MASK as i64);
    let pref = b.ins().iconst(types::I64, super::super::INT48_PREFIX_VAL as i64);
    let masked = b.ins().band(raw, mask);
    let tagged = b.ins().bor(pref, masked);
    b.ins().jump(merge_b, &[BlockArg::Value(tagged)]);
    b.switch_to_block(slow_b);
    let boxed = super::emit_call_ret(
        b,
        call_conv,
        super::super::runtime::jit_gen_box_int as *const () as usize,
        &[ctx_ptr, raw],
    );
    b.ins().jump(merge_b, &[BlockArg::Value(boxed)]);
    b.switch_to_block(merge_b);
    b.block_params(merge_b)[0]
}

struct KernelEmitCtx {
    ctx_ptr: Value,
    depth: Value,
    next_depth: Option<Value>,
    self_ref: FuncRef,
    vars: HashMap<u32, Variable>,
    overflow_b: ClifBlock,
    timeout_b: ClifBlock,
    abort_ret_b: ClifBlock,
    callee_alias_vars: HashSet<u32>,
}

fn build_fast_kernel(
    b: &mut FunctionBuilder<'_>,
    func_ir: &GeneralFuncIr,
    call_conv: CallConv,
    plan: &SelfRecPlan,
    fast_sig: Signature,
) -> Result<(), JitMutatorError> {
    let entry = b.create_block();
    b.append_block_params_for_function_params(entry);
    let overflow_b = b.create_block();
    let timeout_b = b.create_block();
    let abort_ret_b = b.create_block();
    b.set_cold_block(overflow_b);
    b.set_cold_block(timeout_b);
    b.set_cold_block(abort_ret_b);

    b.switch_to_block(entry);
    let params = b.block_params(entry).to_vec();
    let ctx_ptr = params[0];
    let depth = params[plan.param_count + 1];
    let self_ref = import_fast_kernel_ref(b, fast_sig);
    let zero = b.ins().iconst(types::I64, 0);
    let mut vars = HashMap::with_capacity(func_ir.num_vars as usize);
    for v in 0..func_ir.num_vars {
        if !plan.callee_alias_vars.contains(&v) {
            let cv = b.declare_var(types::I64);
            b.def_var(cv, zero);
            vars.insert(v, cv);
        }
    }
    for (idx, &pv) in func_ir.param_vars.iter().enumerate() {
        if let Some(&cv) = vars.get(&pv) {
            b.def_var(cv, params[1 + idx]);
        }
    }

    let mut kctx = KernelEmitCtx {
        ctx_ptr,
        depth,
        next_depth: None,
        self_ref,
        vars,
        overflow_b,
        timeout_b,
        abort_ret_b,
        callee_alias_vars: plan.callee_alias_vars.clone(),
    };
    let ended = emit_kernel_stmts(b, &mut kctx, &func_ir.stmts)?;
    if !ended {
        b.ins().return_(&[zero]);
    }

    b.switch_to_block(overflow_b);
    let one = b.ins().iconst(types::I64, 1);
    emit_call_void(
        b,
        call_conv,
        jit_gen_abort_fast_self_rec as *const () as usize,
        &[ctx_ptr, one, depth],
    );
    let z1 = b.ins().iconst(types::I64, 0);
    b.ins().return_(&[z1]);

    b.switch_to_block(timeout_b);
    let z_flag = b.ins().iconst(types::I64, 0);
    emit_call_void(
        b,
        call_conv,
        jit_gen_abort_fast_self_rec as *const () as usize,
        &[ctx_ptr, z_flag, depth],
    );
    let z2 = b.ins().iconst(types::I64, 0);
    b.ins().return_(&[z2]);

    b.switch_to_block(abort_ret_b);
    let z3 = b.ins().iconst(types::I64, 0);
    b.ins().return_(&[z3]);
    Ok(())
}

fn emit_kernel_stmts(
    b: &mut FunctionBuilder<'_>,
    kctx: &mut KernelEmitCtx,
    stmts: &[GeneralStmt],
) -> Result<bool, JitMutatorError> {
    for stmt in stmts {
        if stmt.is_meta() {
            continue;
        }
        match stmt {
            GeneralStmt::AssignVar { var, expr } => {
                if kctx.callee_alias_vars.contains(var) {
                    continue;
                }
                let v = emit_kernel_expr(b, kctx, expr)?;
                if let Some(&cv) = kctx.vars.get(var) {
                    b.def_var(cv, v);
                }
            }
            GeneralStmt::If { cond, then_body, else_body } => {
                let c = emit_kernel_cond(b, kctx, cond)?;
                let (then_b, else_b) = (b.create_block(), b.create_block());
                let saved_next_depth = kctx.next_depth;
                b.ins().brif(c, then_b, &[], else_b, &[]);
                b.switch_to_block(then_b);
                let t_end = emit_kernel_stmts(b, kctx, then_body)?;
                let then_tail = b.current_block();
                kctx.next_depth = saved_next_depth;
                b.switch_to_block(else_b);
                let e_end = emit_kernel_stmts(b, kctx, else_body)?;
                let else_tail = b.current_block();
                if t_end && e_end {
                    return Ok(true);
                }
                let merge_b = b.create_block();
                if !t_end {
                    if let Some(tb) = then_tail {
                        b.switch_to_block(tb);
                        b.ins().jump(merge_b, &[]);
                    }
                }
                if !e_end {
                    if let Some(eb) = else_tail {
                        b.switch_to_block(eb);
                        b.ins().jump(merge_b, &[]);
                    }
                }
                b.switch_to_block(merge_b);
                kctx.next_depth = saved_next_depth;
            }
            GeneralStmt::Return(exprs) => {
                let v = emit_kernel_expr(b, kctx, &exprs[0])?;
                b.ins().return_(&[v]);
                return Ok(true);
            }
            _ => {
                return Err(JitMutatorError::CodegenError(String::from(
                    "unexpected stmt in fast self-rec kernel",
                )));
            }
        }
    }
    Ok(false)
}

fn emit_kernel_expr(
    b: &mut FunctionBuilder<'_>,
    kctx: &mut KernelEmitCtx,
    expr: &GeneralExpr,
) -> Result<Value, JitMutatorError> {
    match expr {
        GeneralExpr::Int(i) => Ok(b.ins().iconst(types::I64, *i)),
        GeneralExpr::Var(v) => Ok(b.use_var(kctx.vars[v])),
        GeneralExpr::SingleVal(inner) => emit_kernel_expr(b, kctx, inner),
        GeneralExpr::Unary { op: LuaTok::Minus, expr: inner } => {
            let v = emit_kernel_expr(b, kctx, inner)?;
            Ok(b.ins().ineg(v))
        }
        GeneralExpr::Unary { op: LuaTok::Tilde, expr: inner } => {
            let v = emit_kernel_expr(b, kctx, inner)?;
            Ok(b.ins().bnot(v))
        }
        GeneralExpr::Binary { op, lhs, rhs } => {
            let lv = emit_kernel_expr(b, kctx, lhs)?;
            if matches!(op, LuaTok::FloorDiv | LuaTok::Percent) {
                let GeneralExpr::Int(d) = **rhs else {
                    return Err(JitMutatorError::CodegenError(String::from("non-const divmod")));
                };
                return Ok(emit_lua_pos_const_divmod(b, lv, d, *op == LuaTok::Percent));
            }
            let rv = emit_kernel_expr(b, kctx, rhs)?;
            Ok(match op {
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
                        "unexpected binop in fast self-rec kernel",
                    )));
                }
            })
        }
        GeneralExpr::Call { args, .. } => emit_kernel_self_call(b, kctx, args),
        _ => Err(JitMutatorError::CodegenError(String::from(
            "unexpected expr in fast self-rec kernel",
        ))),
    }
}

fn emit_kernel_self_call(
    b: &mut FunctionBuilder<'_>,
    kctx: &mut KernelEmitCtx,
    args: &[GeneralExpr],
) -> Result<Value, JitMutatorError> {
    let mut call_args = Vec::with_capacity(args.len() + 2);
    call_args.push(kctx.ctx_ptr);
    for a in args {
        call_args.push(emit_kernel_expr(b, kctx, a)?);
    }
    let next_d = if let Some(nd) = kctx.next_depth {
        nd
    } else {
        let too_deep = b.ins().icmp_imm_s(
            IntCC::UnsignedGreaterThanOrEqual,
            kctx.depth,
            MAX_LUA_CALL_DEPTH as i64,
        );
        let d_ok_b = b.create_block();
        b.ins().brif(too_deep, kctx.overflow_b, &[], d_ok_b, &[]);
        b.switch_to_block(d_ok_b);
        let nd = b.ins().iadd_imm_s(kctx.depth, 1);
        kctx.next_depth = Some(nd);
        nd
    };
    let fuel = b.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        kctx.ctx_ptr,
        JitMutatorContext::FUEL_OFFSET,
    );
    let next_fuel = b.ins().iadd_imm_s(fuel, -1);
    let out_of_fuel = b.ins().icmp_imm_s(IntCC::SignedLessThanOrEqual, next_fuel, 0);
    let f_ok_b = b.create_block();
    b.ins().brif(out_of_fuel, kctx.timeout_b, &[], f_ok_b, &[]);
    b.switch_to_block(f_ok_b);
    b.ins().store(MemFlagsData::trusted(), next_fuel, kctx.ctx_ptr, JitMutatorContext::FUEL_OFFSET);

    call_args.push(next_d);
    let call = b.ins().call(kctx.self_ref, &call_args);
    let res = b.inst_results(call)[0];
    let st =
        b.ins().uload32(MemFlagsData::trusted(), kctx.ctx_ptr, JitMutatorContext::STATUS_OFFSET);
    let is_err = b.ins().icmp_imm_s(IntCC::NotEqual, st, 0);
    let cont_b = b.create_block();
    b.ins().brif(is_err, kctx.abort_ret_b, &[], cont_b, &[]);
    b.switch_to_block(cont_b);
    Ok(res)
}

fn emit_kernel_cond(
    b: &mut FunctionBuilder<'_>,
    kctx: &mut KernelEmitCtx,
    expr: &GeneralExpr,
) -> Result<Value, JitMutatorError> {
    match expr {
        GeneralExpr::SingleVal(inner) => emit_kernel_cond(b, kctx, inner),
        GeneralExpr::Unary { op: LuaTok::KwNot, expr: inner } => {
            let v = emit_kernel_cond(b, kctx, inner)?;
            let one = b.ins().iconst(types::I8, 1);
            Ok(b.ins().bxor(v, one))
        }
        GeneralExpr::Binary { op: LuaTok::KwAnd, lhs, rhs } => {
            let l = emit_kernel_cond(b, kctx, lhs)?;
            let saved_nd = kctx.next_depth;
            let (rhs_b, merge_b) = (b.create_block(), b.create_block());
            b.append_block_param(merge_b, types::I8);
            let f_val = b.ins().iconst(types::I8, 0);
            b.ins().brif(l, rhs_b, &[], merge_b, &[BlockArg::Value(f_val)]);
            b.switch_to_block(rhs_b);
            let r = emit_kernel_cond(b, kctx, rhs)?;
            b.ins().jump(merge_b, &[BlockArg::Value(r)]);
            b.switch_to_block(merge_b);
            kctx.next_depth = saved_nd;
            Ok(b.block_params(merge_b)[0])
        }
        GeneralExpr::Binary { op: LuaTok::KwOr, lhs, rhs } => {
            let l = emit_kernel_cond(b, kctx, lhs)?;
            let saved_nd = kctx.next_depth;
            let (rhs_b, merge_b) = (b.create_block(), b.create_block());
            b.append_block_param(merge_b, types::I8);
            let t_val = b.ins().iconst(types::I8, 1);
            b.ins().brif(l, merge_b, &[BlockArg::Value(t_val)], rhs_b, &[]);
            b.switch_to_block(rhs_b);
            let r = emit_kernel_cond(b, kctx, rhs)?;
            b.ins().jump(merge_b, &[BlockArg::Value(r)]);
            b.switch_to_block(merge_b);
            kctx.next_depth = saved_nd;
            Ok(b.block_params(merge_b)[0])
        }
        GeneralExpr::Binary { op, lhs, rhs } => {
            let lv = emit_kernel_expr(b, kctx, lhs)?;
            let rv = emit_kernel_expr(b, kctx, rhs)?;
            let cc = match op {
                LuaTok::Lt => IntCC::SignedLessThan,
                LuaTok::LtEq => IntCC::SignedLessThanOrEqual,
                LuaTok::Gt => IntCC::SignedGreaterThan,
                LuaTok::GtEq => IntCC::SignedGreaterThanOrEqual,
                LuaTok::EqEq => IntCC::Equal,
                LuaTok::TildeEq => IntCC::NotEqual,
                _ => {
                    return Err(JitMutatorError::CodegenError(String::from(
                        "unexpected cmp in fast self-rec kernel",
                    )));
                }
            };
            Ok(b.ins().icmp(cc, lv, rv))
        }
        _ => Err(JitMutatorError::CodegenError(String::from(
            "unexpected cond in fast self-rec kernel",
        ))),
    }
}
