//! Function call dispatch, `pcall`, upvalue/vararg/multiret accessors, ISO Lua 5.4 numeric `for`
//! preparation, string-library metatable lookup, and `buf[i]` helpers for [`super`].

use super::super::coroutines::{resume_coroutine_by_id, CORO_WRAP_BIT};
use super::super::fast_types::{
    BUILTIN_CLOSURE_BIT, HOST_CLOSURE_BIT, MULTI_RET_MANY, MULTI_RET_ONE, MULTI_RET_ZERO,
};
use super::super::metatables::{
    jit_gen_iter_next, resolve_call_metamethod_chain, unwind_tbc_stack, unwind_upval_trail,
    CLOSURE_INST_BIT,
};
use super::super::runtime_builtins::{
    jit_gen_builtin_call_direct, jit_gen_builtin_call_direct_reg, GeneralBuiltin,
};
use super::super::utf8_lib::ITER_CLOSURE_BIT;
use super::super::{
    decode_tag, pack_frame_entry, unpack_frame_entry, GeneralHostArena, DYN_FALSE, DYN_NIL,
    DYN_TRUE, FRAME_TAG_BUILTIN_BIT, FRAME_TAG_HOST_BIT, KIND_CLOSURE, MAX_LUA_CALL_DEPTH,
};
use super::call_helpers::take_caught_error_val;
use super::{ctx_and_arena, raise_dynamic_error};
use crate::jit::mutator_jit::{JitMutatorContext, JIT_STATUS_RUNTIME_ERROR, JIT_STATUS_TIMEOUT};

/// Stack buffer capacity for popping call arguments without heap allocation on host/coro dispatch.
const INLINE_DISPATCH_ARG_CAP: usize = 16;

enum PoppedCallArgs {
    Inline { buf: [u64; INLINE_DISPATCH_ARG_CAP], len: usize },
    Heap(Vec<u64>),
}

impl PoppedCallArgs {
    #[inline]
    fn pop_from(arena: &mut GeneralHostArena, args_base: usize) -> Self {
        let len = arena.call_args.len().saturating_sub(args_base);
        if len <= INLINE_DISPATCH_ARG_CAP {
            let mut buf = [0u64; INLINE_DISPATCH_ARG_CAP];
            buf[..len].copy_from_slice(&arena.call_args[args_base..]);
            arena.call_args.truncate(args_base);
            Self::Inline { buf, len }
        } else {
            Self::Heap(arena.call_args.split_off(args_base))
        }
    }

    #[inline]
    fn as_slice(&self) -> &[u64] {
        match self {
            Self::Inline { buf, len } => &buf[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }
}

pub(super) const SPECIAL_CLOSURE_BITS: u32 = CORO_WRAP_BIT
    | ITER_CLOSURE_BIT
    | BUILTIN_CLOSURE_BIT
    | HOST_CLOSURE_BIT
    | super::super::runtime_builtins::io_lib::IO_LINES_CLOSURE_BIT;
const STACK_OVERFLOW_ERR: &str = "C stack overflow (max recursion depth 512)";

/// Prepare a proper tail call (`GeneralStmt::TailCall`) with `nargs` stack args on `arena.call_args`.
pub(crate) extern "C" fn jit_gen_prepare_tail_call(
    ctx_ptr: *mut JitMutatorContext,
    callee: u64,
    nargs: u64,
) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return;
    };
    let n = (nargs as usize).min(arena.call_args.len());
    let base = arena.call_args.len() - n;
    arena.tail_call = super::super::TailCallState {
        callee,
        args_base: base,
        nargs: n,
        reg_args: [DYN_NIL; 3],
        is_reg: false,
    };
    ctx.tail_call_pending = 1;
}

/// Fast register-passing tail-call preparation (`0..=3` args) avoiding `arena.call_args` traffic.
pub(crate) extern "C" fn jit_gen_prepare_tail_call_reg(
    ctx_ptr: *mut JitMutatorContext,
    callee: u64,
    nargs: u64,
    a0: u64,
    a1: u64,
    a2: u64,
) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return;
    };
    arena.tail_call = super::super::TailCallState {
        callee,
        args_base: 0,
        nargs: (nargs as usize).min(3),
        reg_args: [a0, a1, a2],
        is_reg: true,
    };
    ctx.tail_call_pending = 1;
}

/// Execute a pending tail call left by a top-level interpreted chunk body.
pub(crate) fn dispatch_pending_tail_call(ctx_ptr: *mut JitMutatorContext) -> u64 {
    let tc = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        if ctx.tail_call_pending == 0 || ctx.status != 0 {
            ctx.tail_call_pending = 0;
            return DYN_NIL;
        }
        ctx.tail_call_pending = 0;
        arena.tail_call
    };
    if tc.is_reg {
        jit_gen_call_reg(
            ctx_ptr,
            tc.callee,
            tc.nargs as u64,
            tc.reg_args[0],
            tc.reg_args[1],
            tc.reg_args[2],
        )
    } else {
        jit_gen_call(ctx_ptr, tc.callee, tc.nargs as u64)
    }
}

pub(super) enum TrampolineCall {
    Reg { callee: u64, nargs: usize, reg_args: [u64; 3] },
    Stack { callee: u64, nargs: usize },
}

enum TrampolineStep {
    Done(u64),
    Invoke { fn_ptr: usize, reg_args: [u64; 3], args_base: u64, nargs: u64, pushed_vararg: bool },
    SpecialStack { payload: u32, nargs: usize },
    SpecialReg { payload: u32, nargs: usize, reg_args: [u64; 3] },
}

fn dispatch_special_body(
    ctx_ptr: *mut JitMutatorContext,
    payload: u32,
    args_base: usize,
    nargs: usize,
    reg_args: Option<[u64; 3]>,
) -> u64 {
    if (payload & CORO_WRAP_BIT) != 0 {
        let co_id = payload & !CORO_WRAP_BIT;
        // Undo the trampoline's +1 depth since `resume_coroutine_by_id` tracks its own depth.
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        let wrap_args = unsafe { ctx_and_arena(ctx_ptr) }.map(|(ctx, _, arena)| {
            ctx.call_depth = ctx.call_depth.saturating_sub(1);
            arena.call_depth = ctx.call_depth as usize;
            if reg_args.is_none() {
                Some(PoppedCallArgs::pop_from(arena, args_base))
            } else {
                None
            }
        });
        let res = match (reg_args, wrap_args.flatten()) {
            (Some(r), _) => resume_coroutine_by_id(ctx_ptr, co_id, &r[..nargs.min(3)], true),
            (None, Some(popped)) => resume_coroutine_by_id(ctx_ptr, co_id, popped.as_slice(), true),
            (None, None) => DYN_NIL,
        };
        // Restore trampoline depth so the shared epilogue decrements cleanly by 1.
        // SAFETY: `ctx_ptr` remains valid after coroutine resume returns.
        if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
            ctx.call_depth += 1;
            arena.call_depth = ctx.call_depth as usize;
        }
        return res;
    }
    if (payload & super::super::runtime_builtins::io_lib::IO_LINES_CLOSURE_BIT) != 0 {
        let idx = payload & !super::super::runtime_builtins::io_lib::IO_LINES_CLOSURE_BIT;
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        if let Some((_, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
            arena.call_args.truncate(args_base);
        }
        return super::super::runtime_builtins::io_lib::eval_io_lines_next(ctx_ptr, idx);
    }
    if (payload & ITER_CLOSURE_BIT) != 0 {
        let iter_id = u64::from(payload & !ITER_CLOSURE_BIT);
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        if let Some((_, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
            arena.call_args.truncate(args_base);
        }
        return jit_gen_iter_next(ctx_ptr, iter_id);
    }
    if (payload & BUILTIN_CLOSURE_BIT) != 0 {
        let bid = u64::from(payload & !BUILTIN_CLOSURE_BIT);
        if let Some(r) = reg_args {
            if bid != GeneralBuiltin::Pcall as u64 && bid != GeneralBuiltin::Xpcall as u64 {
                let packed = ((nargs.min(3) as u64) << 32) | bid;
                return jit_gen_builtin_call_direct_reg(
                    ctx_ptr,
                    packed,
                    [r[0], r[1], r[2], DYN_NIL],
                );
            }
            // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
            if let Some((_, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
                arena.call_args.extend_from_slice(&r[..nargs.min(3)]);
            }
        }
        return jit_gen_builtin_call_direct(ctx_ptr, bid, nargs as u64);
    }
    let fn_id = payload & !HOST_CLOSURE_BIT;
    if let Some(r) = reg_args {
        crate::lua::host::invoke_host_callback(ctx_ptr, fn_id, &r[..nargs.min(3)])
    } else {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        let Some(host_args) = (unsafe { ctx_and_arena(ctx_ptr) })
            .map(|(_, _, a)| PoppedCallArgs::pop_from(a, args_base))
        else {
            return DYN_NIL;
        };
        crate::lua::host::invoke_host_callback(ctx_ptr, fn_id, host_args.as_slice())
    }
}

#[cold]
fn raise_non_callable_error(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    callee: u64,
    pending_mm: Option<&'static str>,
    call_diag: u64,
    caller_line: u32,
) -> TrampolineStep {
    let ty = super::dyn_val_diag_type_name(arena, callee);
    let sfx = match pending_mm {
        Some(mm) => format!(" (metamethod '{mm}')"),
        None => super::format_diag_suffix(arena, call_diag as u32),
    };
    let msg = format!("attempt to call a {ty} value{sfx}");
    let saved_depth = ctx.call_depth;
    ctx.call_depth = saved_depth.saturating_sub(1);
    arena.call_depth = ctx.call_depth as usize;
    ctx.current_line = caller_line;
    let out = raise_dynamic_error(ctx, arena, msg);
    ctx.call_depth = saved_depth;
    arena.call_depth = saved_depth as usize;
    TrampolineStep::Done(out)
}

fn prepare_special_closure_step(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    callee: u64,
    raw_cid: u32,
    (call_diag, pending_mm): (u64, Option<&'static str>),
    call_spec: (usize, bool, [u64; 3]),
) -> TrampolineStep {
    let (n, is_reg, reg_args) = call_spec;
    let idx = (ctx.call_depth as usize).saturating_sub(1);
    let is_hk = core::mem::take(&mut arena.gc_state.next_call_is_hook);
    let is_fi = core::mem::take(&mut arena.gc_state.next_call_is_for_iter);
    if idx < arena.frame_trace.len() {
        let tag = if (raw_cid & BUILTIN_CLOSURE_BIT) != 0 {
            FRAME_TAG_BUILTIN_BIT | (raw_cid & !BUILTIN_CLOSURE_BIT)
        } else if (raw_cid & HOST_CLOSURE_BIT) != 0 {
            FRAME_TAG_HOST_BIT | (raw_cid & !HOST_CLOSURE_BIT)
        } else {
            FRAME_TAG_BUILTIN_BIT
        };
        arena.frame_trace[idx] = pack_frame_entry(tag, 0);
    }
    if idx < arena.frame_meta.len() {
        let is_tail = arena.frame_meta[idx].is_tail;
        arena.frame_meta[idx] = super::super::vm_meta::FrameCallMeta {
            func_val: callee,
            call_diag: (call_diag & 0xFFFF_FFFF) as u32,
            mm_name: pending_mm,
            is_tail,
            is_hook: is_hk,
            is_for_iter: is_fi,
            vararg_idx: u32::MAX,
            stmt_line_hint: 0,
        };
    }
    ctx.current_line = 0;
    if is_reg {
        TrampolineStep::SpecialReg { payload: raw_cid, nargs: n, reg_args }
    } else {
        TrampolineStep::SpecialStack { payload: raw_cid, nargs: n }
    }
}

fn prepare_lua_frame_args(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    proto_id: u32,
    (callee, call_diag, pending_mm): (u64, u64, Option<&'static str>),
    (orig_args_base, n, is_reg, reg_args): (usize, usize, bool, [u64; 3]),
) -> ([u64; 3], bool) {
    let is_close_mm = core::mem::take(&mut arena.gc_state.next_call_is_close_mm);
    let is_hk = core::mem::take(&mut arena.gc_state.next_call_is_hook);
    let is_fi = core::mem::take(&mut arena.gc_state.next_call_is_for_iter);
    let frame_idx = (ctx.call_depth as usize).saturating_sub(1);
    let prev_tail = arena.frame_meta.get(frame_idx).is_some_and(|m| m.is_tail);
    if frame_idx < arena.frame_trace.len() {
        let mut tag = proto_id;
        if is_close_mm {
            tag |= super::super::vm_meta::FRAME_TAG_MM_CLOSE_BIT;
        }
        if prev_tail {
            tag |= super::super::vm_meta::FRAME_TAG_TAIL_BIT;
        }
        arena.frame_trace[frame_idx] = pack_frame_entry(tag, 0);
    }
    ctx.current_line = 0;
    let is_va = if proto_id < 64 {
        (arena.vararg_func_mask & (1u64 << proto_id)) != 0
    } else {
        arena.vararg_subfuncs.get(proto_id as usize).copied().unwrap_or(true)
    };
    let (eff_reg, pushed_va) = if is_reg {
        if is_va {
            arena.call_args.truncate(orig_args_base);
            arena.call_args.extend_from_slice(&reg_args[..n.min(3)]);
            arena.vararg_stack.push((orig_args_base, n.min(3)));
            (reg_args, true)
        } else {
            (reg_args, false)
        }
    } else {
        arena.vararg_stack.push((orig_args_base, n));
        let sl = &arena.call_args[orig_args_base..];
        (
            [
                sl.first().copied().unwrap_or(DYN_NIL),
                sl.get(1).copied().unwrap_or(DYN_NIL),
                sl.get(2).copied().unwrap_or(DYN_NIL),
            ],
            true,
        )
    };
    if frame_idx < arena.frame_meta.len() {
        let nparams = arena
            .proto_debug_info
            .get(proto_id as usize)
            .and_then(|d| d.func_ir.as_ref())
            .map_or(0, |ir| ir.num_params);
        arena.frame_meta[frame_idx] = super::super::vm_meta::FrameCallMeta {
            func_val: callee,
            call_diag: if prev_tail { 0 } else { (call_diag & 0xFFFF_FFFF) as u32 },
            mm_name: pending_mm,
            is_tail: prev_tail,
            is_hook: is_hk,
            is_for_iter: is_fi,
            vararg_idx: if pushed_va { (arena.vararg_stack.len() - 1) as u32 } else { u32::MAX },
            stmt_line_hint: nparams,
        };
    }
    (eff_reg, pushed_va)
}

#[inline(never)]
fn prepare_trampoline_step(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    cur: TrampolineCall,
    orig_args_base: usize,
    caller_line: u32,
) -> TrampolineStep {
    ctx.fuel -= 1;
    if ctx.fuel <= 0 {
        ctx.status = JIT_STATUS_TIMEOUT;
        return TrampolineStep::Done(DYN_NIL);
    }
    let pending_mm = arena.gc_state.pending_mm_name.take();
    let call_diag = ctx.diag_hint;
    let (callee, n, is_reg, reg_args) = match cur {
        TrampolineCall::Reg { callee, nargs, reg_args } => (callee, nargs, true, reg_args),
        TrampolineCall::Stack { callee, nargs } => (callee, nargs, false, [DYN_NIL; 3]),
    };
    let (callee, n, is_reg) = if matches!(decode_tag(callee), Some((KIND_CLOSURE, _))) {
        (callee, n, is_reg)
    } else {
        if is_reg {
            arena.call_args.truncate(orig_args_base);
            arena.call_args.extend_from_slice(&reg_args[..n.min(3)]);
        }
        let Some((resolved, eff_n)) =
            resolve_call_metamethod_chain(ctx, arena, callee, n, orig_args_base)
        else {
            return TrampolineStep::Done(DYN_NIL);
        };
        (resolved, eff_n, false)
    };
    let Some((KIND_CLOSURE, raw_cid)) = decode_tag(callee) else {
        return raise_non_callable_error(ctx, arena, callee, pending_mm, call_diag, caller_line);
    };
    if raw_cid == super::super::vm_meta::FRAME_TAG_MAIN_CHUNK {
        arena.call_args.truncate(orig_args_base);
        let out = raise_dynamic_error(ctx, arena, "cannot call main chunk sentinel");
        return TrampolineStep::Done(out);
    }
    if (raw_cid & SPECIAL_CLOSURE_BITS) != 0 {
        return prepare_special_closure_step(
            ctx,
            arena,
            callee,
            raw_cid,
            (call_diag, pending_mm),
            (n, is_reg, reg_args),
        );
    }
    ctx.diag_hint = 0;
    let Some(proto_id) = bind_closure_upvals(arena, raw_cid) else {
        return TrampolineStep::Done(DYN_NIL);
    };
    let Some(&fn_ptr) = arena.sub_func_ptrs.get(proto_id as usize).filter(|&&p| p != 0) else {
        arena.multi_rets.clear();
        ctx.multi_rets_dirty = MULTI_RET_ZERO;
        return TrampolineStep::Done(DYN_NIL);
    };
    let (eff_reg, pushed_va) = prepare_lua_frame_args(
        ctx,
        arena,
        proto_id,
        (callee, call_diag, pending_mm),
        (orig_args_base, n, is_reg, reg_args),
    );
    if !is_reg || ctx.tables_ptr.is_null() || !arena.upval_trail.is_empty() {
        ctx.sync_arena_descriptors(arena);
    }
    TrampolineStep::Invoke {
        fn_ptr,
        reg_args: eff_reg,
        args_base: orig_args_base as u64,
        nargs: n as u64,
        pushed_vararg: pushed_va,
    }
}

#[inline(never)]
#[cold]
fn try_invoke_under_line_hook(
    ctx_ptr: *mut JitMutatorContext,
    fn_ptr: usize,
    reg_args: [u64; 3],
    args_base: u64,
    nargs: u64,
) -> Option<u64> {
    if (fn_ptr & super::super::interp::INTERP_SUBFUNC_BIT) != 0 {
        return None;
    }
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let func_ir = unsafe { ctx_and_arena(ctx_ptr) }.and_then(|(ctx, _, arena)| {
        let mask = super::super::runtime_builtins::debug_hooks::active_hook_mask(arena);
        if (mask
            & (super::super::runtime_builtins::debug_hooks::HOOK_MASK_LINE
                | super::super::runtime_builtins::debug_hooks::HOOK_MASK_COUNT
                | super::super::runtime_builtins::debug_hooks::HOOK_MASK_RET))
            == 0
        {
            return None;
        }
        let fidx = (ctx.call_depth as usize).saturating_sub(1);
        let (tag, _) = unpack_frame_entry(*arena.frame_trace.get(fidx)?);
        let pid = tag & !super::super::vm_meta::FRAME_TAG_LUA_FLAGS_MASK;
        arena.proto_debug_info.get(pid as usize)?.func_ir.clone()
    })?;
    Some(super::super::interp::eval_func_ir_body(ctx_ptr, &func_ir, reg_args, args_base, nargs))
}

#[cold]
fn fire_lua_entry_hooks(
    ctx_ptr: *mut JitMutatorContext,
    reg_args: [u64; 3],
    args_base: usize,
    nargs: usize,
) {
    use super::super::runtime_builtins::debug_hooks::{
        fire_debug_hook_with_transfer, HOOK_MASK_CALL, HOOK_MASK_LINE,
    };
    let info = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return;
        };
        let fidx = (ctx.call_depth as usize).saturating_sub(1);
        let meta = arena.frame_meta.get(fidx).copied().unwrap_or_default();
        let (tag, _) =
            arena.frame_trace.get(fidx).copied().map(unpack_frame_entry).unwrap_or((0, 0));
        let pid = tag & !super::super::vm_meta::FRAME_TAG_LUA_FLAGS_MASK;
        let is_stripped = arena.proto_debug_info.get(pid as usize).is_some_and(|d| d.is_stripped);
        let nparams = (meta.stmt_line_hint as usize).min(nargs.max(256)).min(16_384);
        let mut params = Vec::with_capacity(nparams.min(256));
        for i in 0..nparams {
            let v = if i >= nargs {
                DYN_NIL
            } else if let Some(&rv) = reg_args.get(i) {
                rv
            } else {
                arena.call_args.get(args_base + i).copied().unwrap_or(DYN_NIL)
            };
            params.push(v);
        }
        let saved_temp_roots = arena.gc_state.c_temp_args.len();
        for &rv in &reg_args[..nargs.min(3)] {
            arena.gc_state.c_temp_args.push(rv);
        }
        (ctx.hook_mask, meta.is_tail, is_stripped, params, saved_temp_roots)
    };
    let (hmask, is_tail, is_stripped, params, saved_temp_roots) = info;
    if (hmask & HOOK_MASK_CALL) != 0 {
        let ev: &[u8] = if is_tail { b"tail call" } else { b"call" };
        let ft = if params.is_empty() { 0 } else { 1 };
        fire_debug_hook_with_transfer(ctx_ptr, HOOK_MASK_CALL, ev, None, ft, &params);
    }
    // SAFETY: `ctx_ptr` remains valid; Lua 5.4 fires one `nil` line hook on stripped entry.
    let hm2 =
        unsafe { ctx_ptr.as_ref().map_or(0, |c| if c.status == 0 { c.hook_mask } else { 0 }) };
    if is_stripped && (hm2 & HOOK_MASK_LINE) != 0 {
        fire_debug_hook_with_transfer(ctx_ptr, HOOK_MASK_LINE, b"line", Some(None), 0, &[]);
    }
    // SAFETY: `ctx_ptr` remains valid after hooks; release temporary register-arg GC roots.
    if let Some((_, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
        arena.gc_state.c_temp_args.truncate(saved_temp_roots);
    }
}

fn dispatch_special_with_hooks(
    ctx_ptr: *mut JitMutatorContext,
    payload: u32,
    orig_args_base: usize,
    nargs: usize,
    reg_args: Option<[u64; 3]>,
) -> u64 {
    use super::super::runtime_builtins::debug_hooks::{
        fire_debug_hook_with_transfer, fire_return_hook, HOOK_MASK_CALL, HOOK_MASK_RET,
    };
    {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        if arena.c_call_depth >= super::super::MAX_C_CALL_DEPTH {
            arena.call_args.truncate(orig_args_base);
            return raise_dynamic_error(ctx, arena, STACK_OVERFLOW_ERR);
        }
        arena.c_call_depth += 1;
    }
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let hmask = unsafe { ctx_ptr.as_ref().map_or(0, |c| c.hook_mask) };
    if (hmask & HOOK_MASK_CALL) != 0 {
        let (is_tail, call_vals) = {
            // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
            unsafe { ctx_and_arena(ctx_ptr) }
                .map(|(ctx, _, arena)| {
                    let fidx = (ctx.call_depth as usize).saturating_sub(1);
                    let tail = arena.frame_meta.get(fidx).is_some_and(|m| m.is_tail);
                    let vals = match reg_args {
                        Some(r) => r[..nargs.min(3)].to_vec(),
                        None => arena.call_args[orig_args_base..].to_vec(),
                    };
                    (tail, vals)
                })
                .unwrap_or((false, Vec::new()))
        };
        let ev: &[u8] = if is_tail { b"tail call" } else { b"call" };
        let ft = if call_vals.is_empty() { 0 } else { 1 };
        fire_debug_hook_with_transfer(ctx_ptr, HOOK_MASK_CALL, ev, None, ft, &call_vals);
        // SAFETY: Abort special call before invoking body if the `"call"` hook raised an error.
        if unsafe { ctx_ptr.as_ref().is_some_and(|c| c.status != 0) } {
            // SAFETY: `ctx_ptr` remains valid while cleaning up aborted call args/depth.
            if let Some((_, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
                arena.call_args.truncate(orig_args_base);
                arena.c_call_depth = arena.c_call_depth.saturating_sub(1);
            }
            return DYN_NIL;
        }
    }
    let v = dispatch_special_body(ctx_ptr, payload, orig_args_base, nargs, reg_args);
    // SAFETY: `ctx_ptr` remains valid after special call.
    if let Some((_, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
        arena.c_call_depth = arena.c_call_depth.saturating_sub(1);
    }
    // SAFETY: `ctx_ptr` remains valid after special call.
    if unsafe { ctx_ptr.as_ref().is_some_and(|c| (c.hook_mask & HOOK_MASK_RET) != 0) } {
        fire_return_hook(ctx_ptr, v, 1);
    }
    v
}

fn record_active_frame_line(ctx: &JitMutatorContext, arena: &mut GeneralHostArena, line: u32) {
    if ctx.call_depth > 0 {
        let idx = (ctx.call_depth - 1) as usize;
        if idx < arena.frame_trace.len() {
            let (ctag, _) = unpack_frame_entry(arena.frame_trace[idx]);
            arena.frame_trace[idx] = pack_frame_entry(ctag, line);
        }
    }
}

pub(super) fn consume_pending_tail_call(
    arena: &mut GeneralHostArena,
    orig_args_base: usize,
) -> TrampolineCall {
    let tc = arena.tail_call;
    if tc.is_reg {
        arena.call_args.truncate(orig_args_base);
        TrampolineCall::Reg { callee: tc.callee, nargs: tc.nargs, reg_args: tc.reg_args }
    } else {
        let end = tc.args_base.saturating_add(tc.nargs).min(arena.call_args.len());
        let actual_n = end.saturating_sub(tc.args_base);
        if tc.args_base != orig_args_base && actual_n > 0 {
            if orig_args_base.saturating_add(actual_n) > arena.call_args.len() {
                arena.call_args.resize(orig_args_base.saturating_add(actual_n), DYN_NIL);
            }
            arena.call_args.copy_within(tc.args_base..end, orig_args_base);
        }
        arena.call_args.truncate(orig_args_base + actual_n);
        TrampolineCall::Stack { callee: tc.callee, nargs: actual_n }
    }
}

#[inline(always)]
pub(super) fn exec_call_trampoline(
    ctx_ptr: *mut JitMutatorContext,
    initial: TrampolineCall,
    orig_args_base: usize,
) -> u64 {
    exec_call_trampoline_opts(ctx_ptr, initial, orig_args_base, false)
}

#[cfg(feature = "jit")]
#[inline(always)]
pub(super) fn exec_call_trampoline_tail(
    ctx_ptr: *mut JitMutatorContext,
    initial: TrampolineCall,
    orig_args_base: usize,
) -> u64 {
    exec_call_trampoline_opts(ctx_ptr, initial, orig_args_base, true)
}

#[inline(always)]
fn invoke_trampoline_lua_frame(
    ctx_ptr: *mut JitMutatorContext,
    fn_ptr: usize,
    reg_args: [u64; 3],
    args_base: u64,
    nargs: u64,
) -> (u64, bool, usize) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let saved_temp_roots =
        unsafe { ctx_and_arena(ctx_ptr) }.map_or(0, |(_, _, a)| a.gc_state.c_temp_args.len());
    // SAFETY: `ctx_ptr` remains valid to inspect `hook_mask`.
    let hmask = unsafe { ctx_ptr.as_ref().map_or(0, |c| c.hook_mask) };
    if (hmask
        & (super::super::runtime_builtins::debug_hooks::HOOK_MASK_CALL
            | super::super::runtime_builtins::debug_hooks::HOOK_MASK_LINE))
        != 0
    {
        fire_lua_entry_hooks(ctx_ptr, reg_args, args_base as usize, nargs as usize);
    }
    // SAFETY: `ctx_ptr` remains valid after entry hook; skip callee if hook errored!
    let (aborted_in_hook, hm_body) =
        unsafe { ctx_ptr.as_ref().map_or((true, 0), |c| (c.status != 0, c.hook_mask)) };
    let is_interp_ptr = (fn_ptr & super::super::interp::INTERP_SUBFUNC_BIT) != 0;
    let (ret, ran_in_interp) = if aborted_in_hook {
        (DYN_NIL, true)
    } else if !is_interp_ptr
        && (hm_body
            & (super::super::runtime_builtins::debug_hooks::HOOK_MASK_LINE
                | super::super::runtime_builtins::debug_hooks::HOOK_MASK_COUNT
                | super::super::runtime_builtins::debug_hooks::HOOK_MASK_RET))
            != 0
    {
        match try_invoke_under_line_hook(ctx_ptr, fn_ptr, reg_args, args_base, nargs) {
            Some(v) => (v, true),
            None => (
                invoke_sub_func_ptr(
                    fn_ptr,
                    ctx_ptr,
                    reg_args[0],
                    reg_args[1],
                    reg_args[2],
                    args_base,
                    nargs,
                ),
                false,
            ),
        }
    } else {
        (
            invoke_sub_func_ptr(
                fn_ptr,
                ctx_ptr,
                reg_args[0],
                reg_args[1],
                reg_args[2],
                args_base,
                nargs,
            ),
            is_interp_ptr,
        )
    };
    (ret, ran_in_interp, saved_temp_roots)
}

fn exec_call_trampoline_opts(
    ctx_ptr: *mut JitMutatorContext,
    initial: TrampolineCall,
    orig_args_base: usize,
    initial_is_tail: bool,
) -> u64 {
    let (outer_trail_base, prev_line) = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        if (ctx.call_depth as usize) >= MAX_LUA_CALL_DEPTH {
            arena.call_args.truncate(orig_args_base);
            return raise_dynamic_error(ctx, arena, STACK_OVERFLOW_ERR);
        }
        arena.ensure_frame_trace();
        let saved_line = ctx.current_line;
        record_active_frame_line(ctx, arena, saved_line);
        ctx.call_depth += 1;
        arena.call_depth = ctx.call_depth as usize;
        let fidx = (ctx.call_depth as usize).saturating_sub(1);
        if fidx < arena.frame_meta.len() {
            arena.frame_meta[fidx] = super::super::vm_meta::FrameCallMeta {
                is_tail: initial_is_tail,
                ..Default::default()
            };
        }
        (arena.upval_trail.len(), saved_line)
    };

    let mut cur = initial;
    let mut active_caller_line = prev_line;
    let final_ret = loop {
        let step = {
            // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
            let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
                break DYN_NIL;
            };
            prepare_trampoline_step(ctx, arena, cur, orig_args_base, active_caller_line)
        };
        match step {
            TrampolineStep::Done(v) => break v,
            TrampolineStep::SpecialStack { payload, nargs } => {
                break dispatch_special_with_hooks(ctx_ptr, payload, orig_args_base, nargs, None);
            }
            TrampolineStep::SpecialReg { payload, nargs, reg_args } => {
                break dispatch_special_with_hooks(
                    ctx_ptr,
                    payload,
                    orig_args_base,
                    nargs,
                    Some(reg_args),
                );
            }
            TrampolineStep::Invoke { fn_ptr, reg_args, args_base, nargs, pushed_vararg } => {
                let (ret, ran_in_interp, saved_temp_roots) =
                    invoke_trampoline_lua_frame(ctx_ptr, fn_ptr, reg_args, args_base, nargs);
                // SAFETY: `ctx_ptr` remains valid on the active JIT call frame.
                let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
                    break ret;
                };
                if arena.gc_state.c_temp_args.len() > saved_temp_roots {
                    arena.gc_state.c_temp_args.truncate(saved_temp_roots);
                }
                unwind_upval_trail(arena, outer_trail_base);
                if pushed_vararg {
                    arena.vararg_stack.pop();
                }
                if ctx.tail_call_pending != 0 && ctx.status == 0 {
                    ctx.tail_call_pending = 0;
                    active_caller_line = ctx.current_line;
                    let fidx = (ctx.call_depth as usize).saturating_sub(1);
                    if fidx < arena.frame_meta.len() {
                        arena.frame_meta[fidx] = super::super::vm_meta::FrameCallMeta {
                            is_tail: true,
                            ..Default::default()
                        };
                    }
                    cur = consume_pending_tail_call(arena, orig_args_base);
                    continue;
                }
                if !ran_in_interp
                    && (ctx.hook_mask & super::super::runtime_builtins::debug_hooks::HOOK_MASK_RET)
                        != 0
                {
                    super::super::runtime_builtins::debug_hooks::fire_return_hook(ctx_ptr, ret, 1);
                }
                break ret;
            }
        }
    };

    // SAFETY: `ctx_ptr` remains valid on the active JIT call frame.
    if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
        finish_trampoline_call_frame(ctx, arena, outer_trail_base, orig_args_base, prev_line);
    }
    final_ret
}

#[inline(never)]
fn finish_trampoline_call_frame(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    outer_trail_base: usize,
    orig_args_base: usize,
    prev_line: u32,
) {
    unwind_upval_trail(arena, outer_trail_base);
    ctx.call_depth = ctx.call_depth.saturating_sub(1);
    let popped_idx = ctx.call_depth as usize;
    if popped_idx < arena.frame_meta.len() {
        arena.frame_meta[popped_idx] = super::super::vm_meta::FrameCallMeta::default();
    }
    if popped_idx < arena.frame_call_diag.len() {
        arena.frame_call_diag[popped_idx] = 0;
    }
    arena.call_depth = popped_idx;
    ctx.current_line = prev_line;
    ctx.diag_hint = 0;
    arena.gc_state.pending_mm_name = None;
    ctx.tail_call_pending = 0;
    arena.call_args.truncate(orig_args_base);
    ctx.sync_arena_descriptors(arena);
    ctx.check_arena_oom(arena);
}

/// Invoke a compiled Lua closure `callee` with `nargs` arguments already pushed onto `arena.call_args`.
pub(crate) extern "C" fn jit_gen_call(
    ctx_ptr: *mut JitMutatorContext,
    callee: u64,
    nargs: u64,
) -> u64 {
    let (init_n, args_base) = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        let Some((_, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        let n = (nargs as usize).min(arena.call_args.len());
        (n, arena.call_args.len() - n)
    };
    exec_call_trampoline(ctx_ptr, TrampolineCall::Stack { callee, nargs: init_n }, args_base)
}

#[inline]
fn invoke_sub_func_ptr(
    fn_ptr: usize,
    ctx_ptr: *mut JitMutatorContext,
    a0: u64,
    a1: u64,
    a2: u64,
    args_base: u64,
    nargs: u64,
) -> u64 {
    if (fn_ptr & super::super::interp::INTERP_SUBFUNC_BIT) != 0 {
        let idx = fn_ptr & !super::super::interp::INTERP_SUBFUNC_BIT;
        return super::super::interp::eval_interpreted_subfunc(
            ctx_ptr, idx, a0, a1, a2, args_base, nargs,
        );
    }
    // SAFETY: `fn_ptr` is a verified native Cranelift or WebAssembly table entry owned by the
    // active `CompiledJitMutator` / `Lua` VM.
    let sub_fn: extern "C" fn(*mut JitMutatorContext, u64, u64, u64, u64, u64) -> u64 =
        unsafe { core::mem::transmute(fn_ptr) };
    sub_fn(ctx_ptr, a0, a1, a2, args_base, nargs)
}

#[inline]
fn bind_closure_upvals(arena: &mut GeneralHostArena, raw_cid: u32) -> Option<u32> {
    if (raw_cid & CLOSURE_INST_BIT) == 0 {
        return Some(raw_cid);
    }
    let cl_idx = (raw_cid & !CLOSURE_INST_BIT) as usize;
    let cl = arena.closures.get(cl_idx)?;
    let pid = cl.proto_id;
    for &(u, target_cell) in &cl.upvals {
        if let Some(slot) = arena.upval_remap.get_mut(u as usize) {
            if *slot != target_cell {
                arena.upval_trail.push((u, *slot));
                *slot = target_cell;
            }
        }
    }
    Some(pid)
}

/// Fast register-passing call helper for `0..=3` arguments (`(a0, a1, a2)` in registers).
pub(crate) extern "C" fn jit_gen_call_reg(
    ctx_ptr: *mut JitMutatorContext,
    callee: u64,
    nargs: u64,
    a0: u64,
    a1: u64,
    a2: u64,
) -> u64 {
    #[cfg(feature = "jit")]
    if let Some(fast_ret) =
        super::fast_call::try_fast_captured_closure_call(ctx_ptr, callee, nargs, [a0, a1, a2])
    {
        return fast_ret;
    }
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some(orig_args_base) =
        (unsafe { ctx_and_arena(ctx_ptr) }).map(|(_, _, a)| a.call_args.len())
    else {
        return DYN_NIL;
    };
    exec_call_trampoline(
        ctx_ptr,
        TrampolineCall::Reg { callee, nargs: (nargs as usize).min(3), reg_args: [a0, a1, a2] },
        orig_args_base,
    )
}

/// Push a C/builtin frame onto `arena.frame_trace` for `debug.traceback`/`debug.getinfo`,
/// returning `(saved_caller_line, pushed)`.
pub(crate) fn push_c_frame(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    frame_tag: u32,
) -> (u32, bool) {
    arena.ensure_frame_trace();
    let saved_line = ctx.current_line;
    if (ctx.call_depth as usize) >= MAX_LUA_CALL_DEPTH {
        return (saved_line, false);
    }
    if ctx.call_depth > 0 {
        let cidx = (ctx.call_depth - 1) as usize;
        let (ctag, _) = unpack_frame_entry(arena.frame_trace[cidx]);
        arena.frame_trace[cidx] = pack_frame_entry(ctag, saved_line);
    }
    let pidx = ctx.call_depth as usize;
    arena.frame_trace[pidx] = pack_frame_entry(frame_tag, 0);
    if pidx < arena.frame_meta.len() {
        arena.frame_meta[pidx] = super::super::vm_meta::FrameCallMeta::default();
    }
    if pidx < arena.frame_call_diag.len() {
        arena.frame_call_diag[pidx] = 0;
    }
    ctx.call_depth += 1;
    arena.call_depth = ctx.call_depth as usize;
    ctx.current_line = 0;
    (saved_line, true)
}

/// Restore `ctx.call_depth` and `ctx.current_line` after a [`push_c_frame`] call.
#[inline]
pub(crate) fn pop_c_frame(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    saved_line: u32,
    pushed: bool,
) {
    if pushed {
        ctx.call_depth = ctx.call_depth.saturating_sub(1);
        let popped = ctx.call_depth as usize;
        if popped < arena.frame_meta.len() {
            arena.frame_meta[popped] = super::super::vm_meta::FrameCallMeta::default();
        }
        if popped < arena.frame_call_diag.len() {
            arena.frame_call_diag[popped] = 0;
        }
        arena.call_depth = popped;
        ctx.current_line = saved_line;
    }
}

/// Protected call `pcall(fn, ...)`: preserves arbitrary error values (`error({code=1})`)
/// and unwinds open `<close>` variables in reverse LIFO order on runtime errors.
pub(crate) extern "C" fn jit_gen_pcall(
    ctx_ptr: *mut JitMutatorContext,
    callee: u64,
    nargs: u64,
) -> u64 {
    let _pin_guard = super::super::runtime_builtins::TempArgsPinGuard::pin(ctx_ptr, &[callee]);
    let (tbc_base, ret_base, temp_root_base, prev_line, pushed_frame) = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_FALSE;
        };
        let (saved_line, pushed) =
            push_c_frame(ctx, arena, FRAME_TAG_BUILTIN_BIT | (GeneralBuiltin::Pcall as u32));
        (
            arena.tbc_stack.len(),
            arena.saved_ret_frames.len(),
            arena.gc_state.c_temp_args.len(),
            saved_line,
            pushed,
        )
    };
    let res = jit_gen_call(ctx_ptr, callee, nargs);
    let err_to_unwind = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_FALSE;
        };
        if arena.gc_state.c_temp_args.len() > temp_root_base {
            arena.gc_state.c_temp_args.truncate(temp_root_base);
        }
        ctx.check_arena_oom(arena);
        if ctx.status == JIT_STATUS_RUNTIME_ERROR {
            arena.saved_ret_frames.truncate(ret_base);
            ctx.status = 0;
            ctx.error_code = 0;
            arena.oom_raised = false;
            let err_val = take_caught_error_val(arena, b"pcall runtime error");
            arena.error_call_frames.clear();
            Some(err_val)
        } else if ctx.status == JIT_STATUS_TIMEOUT {
            arena.tbc_stack.truncate(tbc_base);
            arena.saved_ret_frames.truncate(ret_base);
            pop_c_frame(ctx, arena, prev_line, pushed_frame);
            ctx.multi_rets_dirty = MULTI_RET_ONE;
            return DYN_FALSE;
        } else {
            arena.error_call_frames.clear();
            pop_c_frame(ctx, arena, prev_line, pushed_frame);
            match ctx.multi_rets_dirty {
                MULTI_RET_ZERO => {
                    arena.multi_rets.clear();
                    ctx.multi_rets_dirty = MULTI_RET_ONE;
                }
                MULTI_RET_ONE => {
                    arena.multi_rets.clear();
                    arena.multi_rets.push(res);
                    ctx.multi_rets_dirty = MULTI_RET_MANY;
                }
                _ => {
                    arena.multi_rets.insert(0, res);
                    ctx.multi_rets_dirty = MULTI_RET_MANY;
                }
            }
            None
        }
    };
    let Some(err_val) = err_to_unwind else {
        return DYN_TRUE;
    };
    let (_, final_err) = unwind_tbc_stack(ctx_ptr, tbc_base, err_val, true);
    // SAFETY: `ctx_ptr` remains valid after TBC unwinding.
    if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
        pop_c_frame(ctx, arena, prev_line, pushed_frame);
        arena.error_call_frames.clear();
        if ctx.status == JIT_STATUS_TIMEOUT {
            ctx.multi_rets_dirty = MULTI_RET_ONE;
            return DYN_FALSE;
        }
        arena.multi_rets.clear();
        arena.multi_rets.push(final_err);
        ctx.multi_rets_dirty = 1;
        ctx.sync_arena_descriptors(arena);
    }
    DYN_FALSE
}

/// Read the first vararg (`...`) in the current vararg function frame.
pub(crate) extern "C" fn jit_gen_vararg_first(
    ctx_ptr: *mut JitMutatorContext,
    num_fixed_params: u64,
) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    arena.multi_rets.clear();
    let Some(&(base, len)) = arena.vararg_stack.last() else {
        ctx.multi_rets_dirty = MULTI_RET_ZERO;
        return DYN_NIL;
    };
    let start = num_fixed_params as usize;
    if start >= len {
        ctx.multi_rets_dirty = MULTI_RET_ZERO;
        return DYN_NIL;
    }
    ctx.multi_rets_dirty = MULTI_RET_ONE;
    if start + 1 < len {
        let end = (base + len).min(arena.call_args.len());
        let tail_start = (base + start + 1).min(end);
        if tail_start < end {
            arena.multi_rets.extend_from_slice(&arena.call_args[tail_start..end]);
            ctx.multi_rets_dirty = MULTI_RET_MANY;
        }
    }
    arena.call_args.get(base + start).copied().unwrap_or(DYN_NIL)
}

/// Prepend `val` at index `0` of `arena.multi_rets` (used when returning `a, b, f()`).
pub(crate) extern "C" fn jit_gen_prepend_multi_ret(ctx_ptr: *mut JitMutatorContext, val: u64) {
    // SAFETY: `ctx_ptr` remains valid on the active JIT call frame.
    if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
        if ctx.multi_rets_dirty == MULTI_RET_ZERO {
            arena.multi_rets.clear();
            ctx.multi_rets_dirty = MULTI_RET_ONE;
            return;
        }
        if ctx.multi_rets_dirty != MULTI_RET_MANY {
            arena.multi_rets.clear();
        }
        arena.multi_rets.insert(0, val);
        ctx.multi_rets_dirty = MULTI_RET_MANY;
    }
}
