//! Lua 5.4 stackful coroutines (`cit_lua::mutator_jit::general::coroutines`).
//!
//! Implements `coroutine.create`, `coroutine.resume`, `coroutine.yield`, `coroutine.wrap`,
//! `coroutine.status`, `coroutine.isyieldable`, `coroutine.running`, and `coroutine.close`
//! atop pooled 4 MiB Unix / 2 MiB Windows guard-page-backed native fibers across `x86_64`, `aarch64`, and `riscv64`
//! Unix/Windows, with a clean runtime error fallback on other 64-bit targets (see
//! `coroutines::arch`).

mod arch;

use self::arch::{
    enter_new_fiber, swap_fiber_regs, CORO_FIBERS_SUPPORTED, CORO_UNSUPPORTED_ARCH_ERR,
};
pub use self::arch::{CoroFiberStack, FiberRegs};
use super::metatables::unwind_tbc_stack;
use super::runtime::{
    ctx_and_arena, dyn_val_type_name, jit_gen_call, jit_gen_call_reg, raise_dynamic_error,
    take_caught_error_val,
};
use super::{
    decode_tag, make_tagged, GeneralHostArena, SavedRetFrame, TbcEntry, DYN_FALSE, DYN_NIL,
    DYN_TRUE, KIND_CLOSURE, KIND_THREAD, MAX_LUA_CALL_DEPTH, MULTI_RET_MANY, MULTI_RET_ONE,
    MULTI_RET_ZERO,
};
use crate::jit::mutator_jit::{JitMutatorContext, JIT_STATUS_RUNTIME_ERROR, JIT_STATUS_TIMEOUT};

/// High payload bit in a `KIND_CLOSURE` value marking a `coroutine.wrap` callable wrapper.
pub const CORO_WRAP_BIT: u32 = 0x8000_0000;
/// Sentinel `KIND_THREAD` payload representing the VM's main thread (`coroutine.running()`).
pub(crate) const MAIN_THREAD_ID: u32 = u32::MAX;
/// Maximum number of coroutines per execution arena in stateless mutator mode.
const MAX_COROUTINES: usize = 64;
/// Maximum number of coroutines per execution arena in stateful `Lua` VM mode.
const MAX_COROUTINES_VM: usize = 2_048;

/// Lifecycle state of a [`JitCoroutine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CoroutineStatus {
    #[default]
    Suspended,
    Running,
    Normal,
    Dead,
}

/// Pooled native stackful Lua coroutine state.
#[derive(Debug, Default)]
pub struct JitCoroutine {
    pub alive: bool,
    pub func: u64,
    pub status: CoroutineStatus,
    pub started: bool,
    pub force_unwind: bool,
    pub caller_coro: Option<u32>,
    pub entry_base_depth: usize,
    pub saved_rel_call_depth: usize,
    pub caller_call_depth: usize,
    pub saved_c_call_depth: u32,
    pub error_val: Option<u64>,
    pub caller_regs: FiberRegs,
    pub coro_regs: FiberRegs,
    pub stack: CoroFiberStack,
    pub transfer_vals: Vec<u64>,
    pub saved_call_args: Vec<u64>,
    pub saved_c_temp_args: Vec<u64>,
    pub saved_vararg_stack: Vec<(usize, usize)>,
    pub saved_upval_remap: Vec<u32>,
    pub saved_upval_trail: Vec<(u32, u32)>,
    pub saved_fast_bound_upval_depth: u32,
    pub saved_tbc_stack: Vec<TbcEntry>,
    pub saved_ret_frames: Vec<SavedRetFrame>,
    pub saved_gc_frame_head: usize,
    pub saved_frame_trace: Vec<u64>,
    pub saved_frame_diag: Vec<u32>,
    pub saved_frame_meta: Vec<super::vm_meta::FrameCallMeta>,
    pub error_frames: Vec<super::ResolvedFrame>,
    pub saved_current_line: u32,
    pub saved_diag_hint: u64,
    pub non_yieldable_depth: u32,
    pub hook_fn: u64,
    pub hook_mask: u8,
    pub hook_count: i64,
    pub saved_hook_countdown: i32,
    pub saved_in_hook: bool,
    pub saved_next_call_is_hook: bool,
    pub saved_hook_ftransfer: u32,
    pub saved_hook_ntransfer: u32,
    pub saved_hook_transfer_vals: Vec<u64>,
}

/// Locates the [`JitCoroutine`] slot whose `saved_*` fields currently hold the paused execution
/// state of `thread_opt` together with its active call depth, or returns `None` if `thread_opt`
/// is the currently running thread (whose live state is in `arena`/`ctx`) or is dead/invalid.
///
/// Handles all three Lua thread roles consistently:
/// - Currently running thread (`None`, `running_coro`, or `MAIN_THREAD_ID` when at main) -> `None`
/// - `Normal` ancestor thread (including `MAIN_THREAD_ID` while inside a coroutine) -> child
///   coroutine `C` whose `C.caller_coro` points to that ancestor, with depth `C.caller_call_depth`
/// - `Suspended` coroutine `S` -> `(S, S.saved_rel_call_depth)`
pub(crate) fn find_saved_thread_holder(
    arena: &GeneralHostArena,
    thread_opt: Option<u32>,
) -> Option<(usize, usize)> {
    let tid = thread_opt?;
    if (tid == MAIN_THREAD_ID && arena.running_coro.is_none()) || arena.running_coro == Some(tid) {
        return None;
    }
    let want_caller = if tid == MAIN_THREAD_ID { None } else { Some(tid) };
    let mut cur = arena.running_coro;
    let mut hops = 0usize;
    while let Some(cid) = cur {
        if hops >= super::MAX_LUA_CALL_DEPTH {
            break;
        }
        let co = arena.coroutines.get(cid as usize)?;
        if co.caller_coro == want_caller {
            return Some((cid as usize, co.caller_call_depth));
        }
        cur = co.caller_coro;
        hops += 1;
    }
    if tid == MAIN_THREAD_ID {
        return None;
    }
    let co = arena.coroutines.get(tid as usize)?;
    if co.alive && co.status == CoroutineStatus::Suspended {
        Some((tid as usize, co.saved_rel_call_depth))
    } else {
        None
    }
}

/// Returns `true` iff `thread_opt` refers to the currently executing thread (live in `arena`/`ctx`).
#[inline]
pub(crate) fn is_running_thread(arena: &GeneralHostArena, thread_opt: Option<u32>) -> bool {
    match thread_opt {
        None => true,
        Some(MAIN_THREAD_ID) => arena.running_coro.is_none(),
        Some(tid) => arena.running_coro == Some(tid),
    }
}

/// Increment or decrement `non_yieldable_depth` on the currently running coroutine (if any)
/// to enforce Lua 5.4 §4.6 C-call yield boundaries (e.g. `table.sort` comparators).
pub(crate) fn adjust_running_coro_non_yieldable(ctx_ptr: *mut JitMutatorContext, delta: i32) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    if let Some((_, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
        if let Some(cid) = arena.running_coro {
            if let Some(co) = arena.coroutines.get_mut(cid as usize) {
                if delta > 0 {
                    co.non_yieldable_depth = co.non_yieldable_depth.saturating_add(delta as u32);
                } else {
                    co.non_yieldable_depth = co.non_yieldable_depth.saturating_sub((-delta) as u32);
                }
            }
        }
    }
}

fn swap_coro_execution_state(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    cid: usize,
) {
    let co = &mut arena.coroutines[cid];
    core::mem::swap(&mut arena.call_args, &mut co.saved_call_args);
    core::mem::swap(&mut arena.gc_state.c_temp_args, &mut co.saved_c_temp_args);
    core::mem::swap(&mut arena.vararg_stack, &mut co.saved_vararg_stack);
    core::mem::swap(&mut arena.upval_remap, &mut co.saved_upval_remap);
    core::mem::swap(&mut arena.upval_trail, &mut co.saved_upval_trail);
    core::mem::swap(&mut arena.fast_bound_upval_depth, &mut co.saved_fast_bound_upval_depth);
    core::mem::swap(&mut arena.c_call_depth, &mut co.saved_c_call_depth);
    core::mem::swap(&mut arena.tbc_stack, &mut co.saved_tbc_stack);
    core::mem::swap(&mut arena.saved_ret_frames, &mut co.saved_ret_frames);
    core::mem::swap(&mut arena.frame_trace, &mut co.saved_frame_trace);
    core::mem::swap(&mut arena.frame_call_diag, &mut co.saved_frame_diag);
    core::mem::swap(&mut arena.frame_meta, &mut co.saved_frame_meta);
    core::mem::swap(&mut ctx.current_line, &mut co.saved_current_line);
    core::mem::swap(&mut ctx.diag_hint, &mut co.saved_diag_hint);
    core::mem::swap(&mut ctx.hook_countdown, &mut co.saved_hook_countdown);
    core::mem::swap(&mut arena.gc_state.in_hook, &mut co.saved_in_hook);
    core::mem::swap(&mut arena.gc_state.next_call_is_hook, &mut co.saved_next_call_is_hook);
    core::mem::swap(&mut arena.gc_state.hook_ftransfer, &mut co.saved_hook_ftransfer);
    core::mem::swap(&mut arena.gc_state.hook_ntransfer, &mut co.saved_hook_ntransfer);
    core::mem::swap(&mut arena.gc_state.hook_transfer_vals, &mut co.saved_hook_transfer_vals);
    let cur_head = ctx.gc_frame_head as usize;
    ctx.gc_frame_head = co.saved_gc_frame_head as *const super::GcShadowFrame;
    co.saved_gc_frame_head = cur_head;
    ctx.hook_mask = super::runtime_builtins::debug_hooks::active_hook_mask(arena);
}

pub(super) unsafe fn coro_fiber_body(ctx_ptr: *mut JitMutatorContext, co_id_u64: u64) -> ! {
    let co_id = co_id_u64 as usize;
    let Some((func, nargs, a0, a1, a2)) = (|| {
        // SAFETY: `ctx_ptr` points to the active main-frame `JitMutatorContext` and `GeneralHostArena`.
        let (_, _, arena) = unsafe { ctx_and_arena(ctx_ptr) }?;
        let co = arena.coroutines.get_mut(co_id)?;
        let func = co.func;
        let n = co.transfer_vals.len();
        let a0 = co.transfer_vals.first().copied().unwrap_or(DYN_NIL);
        let a1 = co.transfer_vals.get(1).copied().unwrap_or(DYN_NIL);
        let a2 = co.transfer_vals.get(2).copied().unwrap_or(DYN_NIL);
        if n > 3 {
            arena.call_args.extend_from_slice(&co.transfer_vals);
        }
        co.transfer_vals.clear();
        Some((func, n as u64, a0, a1, a2))
    })() else {
        std::process::abort();
    };

    let first_ret = if nargs <= 3 {
        jit_gen_call_reg(ctx_ptr, func, nargs, a0, a1, a2)
    } else {
        jit_gen_call(ctx_ptr, func, nargs)
    };

    // Unwind any remaining open `<close>` variables on this coroutine fiber if it errored.
    let err_to_unwind = {
        // SAFETY: `ctx_ptr` remains valid when the coroutine entry closure finishes on its fiber stack.
        unsafe { ctx_and_arena(ctx_ptr) }.and_then(|(ctx, _, arena)| {
            if ctx.status == JIT_STATUS_RUNTIME_ERROR && !arena.tbc_stack.is_empty() {
                ctx.status = 0;
                ctx.error_code = 0;
                arena.oom_raised = false;
                Some(take_caught_error_val(arena, b"coroutine runtime error"))
            } else {
                None
            }
        })
    };
    if let Some(ev) = err_to_unwind {
        let (_, final_err) = unwind_tbc_stack(ctx_ptr, 0, ev, true);
        // SAFETY: `ctx_ptr` remains valid after TBC unwinding on this fiber stack.
        if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
            if ctx.status != JIT_STATUS_TIMEOUT {
                let msg = String::from_utf8_lossy(&super::runtime::format_dyn_val_bytes(
                    arena, final_err,
                ))
                .into_owned();
                arena.dynamic_error = msg;
                arena.dynamic_error_val = Some(final_err);
                ctx.error_code = super::DYNAMIC_ERROR_CODE_SENTINEL;
                ctx.status = JIT_STATUS_RUNTIME_ERROR;
            }
        }
    }

    let Some((save_ptr, load_ptr)) = (|| {
        // SAFETY: `ctx_ptr` remains valid when the coroutine entry closure finishes on its fiber stack.
        let (ctx, _, arena) = unsafe { ctx_and_arena(ctx_ptr) }?;
        arena.gc_state.c_temp_args.clear();
        if arena.coroutines.get(co_id).is_some_and(|c| c.force_unwind) {
            ctx.status = 0;
            let co = arena.coroutines.get_mut(co_id)?;
            co.force_unwind = false;
            co.started = false;
            co.status = CoroutineStatus::Dead;
            co.transfer_vals.clear();
            return Some((&raw mut co.coro_regs, &raw const co.caller_regs));
        }
        let saved_err_frames = if ctx.status == JIT_STATUS_RUNTIME_ERROR {
            core::mem::take(&mut arena.error_call_frames)
        } else {
            Vec::new()
        };
        let co = arena.coroutines.get_mut(co_id)?;
        co.error_frames = saved_err_frames;
        co.transfer_vals.clear();
        match ctx.multi_rets_dirty {
            MULTI_RET_ZERO => {}
            MULTI_RET_MANY => {
                co.transfer_vals.push(first_ret);
                co.transfer_vals.extend_from_slice(&arena.multi_rets);
            }
            _ => {
                co.transfer_vals.push(first_ret);
            }
        }
        arena.multi_rets.clear();
        ctx.multi_rets_dirty = MULTI_RET_ONE;
        co.status = CoroutineStatus::Dead;
        Some((&raw mut co.coro_regs, &raw const co.caller_regs))
    })() else {
        std::process::abort();
    };
    // SAFETY: `save_ptr` and `load_ptr` belong to `arena.coroutines[co_id]` and restore the caller stack.
    unsafe {
        swap_fiber_regs(save_ptr, load_ptr);
    }
    // Dead coroutines are never re-entered; abort fail-closed rather than returning off fiber stack top.
    std::process::abort();
}

fn pop_free_coro_slot(arena: &mut GeneralHostArena) -> Option<usize> {
    while let Some(cid) = arena.free_coro_slots.pop() {
        let idx = cid as usize;
        if idx < arena.coroutines_len && !arena.coroutines[idx].alive {
            return Some(idx);
        }
    }
    None
}

fn init_or_push_coro_slot(
    arena: &mut GeneralHostArena,
    idx: usize,
    f: u64,
    base_remap: Vec<u32>,
) -> bool {
    if idx >= arena.coroutines.len() {
        arena.coroutines.push(JitCoroutine {
            alive: true,
            func: f,
            status: CoroutineStatus::Suspended,
            started: false,
            force_unwind: false,
            caller_coro: None,
            entry_base_depth: 0,
            saved_rel_call_depth: 0,
            caller_call_depth: 0,
            saved_c_call_depth: 0,
            error_val: None,
            caller_regs: FiberRegs::default(),
            coro_regs: FiberRegs::default(),
            stack: CoroFiberStack::default(),
            transfer_vals: Vec::with_capacity(8),
            saved_call_args: Vec::with_capacity(16),
            saved_c_temp_args: Vec::new(),
            saved_vararg_stack: Vec::with_capacity(4),
            saved_upval_remap: base_remap,
            saved_upval_trail: Vec::with_capacity(8),
            saved_fast_bound_upval_depth: 0,
            saved_tbc_stack: Vec::new(),
            saved_ret_frames: Vec::new(),
            saved_gc_frame_head: 0,
            saved_frame_trace: vec![0; super::FRAME_TRACE_CAPACITY],
            saved_frame_diag: vec![0; super::FRAME_TRACE_CAPACITY],
            saved_frame_meta: vec![
                super::vm_meta::FrameCallMeta::default();
                super::FRAME_TRACE_CAPACITY
            ],
            error_frames: Vec::new(),
            saved_current_line: 0,
            saved_diag_hint: 0,
            non_yieldable_depth: 0,
            hook_fn: DYN_NIL,
            hook_mask: 0,
            hook_count: 0,
            saved_hook_countdown: 0,
            saved_in_hook: false,
            saved_next_call_is_hook: false,
            saved_hook_ftransfer: 0,
            saved_hook_ntransfer: 0,
            saved_hook_transfer_vals: Vec::new(),
        });
        return true;
    }
    reset_coro_slot(&mut arena.coroutines[idx], f, base_remap);
    true
}

fn reset_coro_slot(co: &mut JitCoroutine, f: u64, base_remap: Vec<u32>) {
    co.alive = true;
    co.func = f;
    co.status = CoroutineStatus::Suspended;
    co.started = false;
    co.force_unwind = false;
    co.caller_coro = None;
    co.entry_base_depth = 0;
    co.saved_rel_call_depth = 0;
    co.caller_call_depth = 0;
    co.saved_c_call_depth = 0;
    co.error_val = None;
    co.caller_regs = FiberRegs::default();
    co.coro_regs = FiberRegs::default();
    co.transfer_vals.clear();
    co.saved_call_args.clear();
    co.saved_c_temp_args.clear();
    co.saved_vararg_stack.clear();
    co.saved_upval_remap = base_remap;
    co.saved_upval_trail.clear();
    co.saved_fast_bound_upval_depth = 0;
    co.saved_tbc_stack.clear();
    co.saved_ret_frames.clear();
    co.saved_gc_frame_head = 0;
    co.non_yieldable_depth = 0;
    co.hook_fn = DYN_NIL;
    co.hook_mask = 0;
    co.hook_count = 0;
    co.saved_hook_countdown = 0;
    co.saved_in_hook = false;
    co.saved_next_call_is_hook = false;
    co.saved_hook_ftransfer = 0;
    co.saved_hook_ntransfer = 0;
    co.saved_hook_transfer_vals.clear();
    if co.saved_frame_trace.len() < super::FRAME_TRACE_CAPACITY {
        co.saved_frame_trace.resize(super::FRAME_TRACE_CAPACITY, 0);
    } else {
        co.saved_frame_trace.fill(0);
    }
    if co.saved_frame_diag.len() < super::FRAME_TRACE_CAPACITY {
        co.saved_frame_diag.resize(super::FRAME_TRACE_CAPACITY, 0);
    } else {
        co.saved_frame_diag.fill(0);
    }
    if co.saved_frame_meta.len() < super::FRAME_TRACE_CAPACITY {
        co.saved_frame_meta
            .resize(super::FRAME_TRACE_CAPACITY, super::vm_meta::FrameCallMeta::default());
    } else {
        co.saved_frame_meta.fill(super::vm_meta::FrameCallMeta::default());
    }
    co.error_frames.clear();
    co.saved_current_line = 0;
    co.saved_diag_hint = 0;
}

/// Allocate a new suspended coroutine in `arena.coroutines`.
pub(crate) fn eval_coroutine_create(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    let f = args.first().copied().unwrap_or(DYN_NIL);
    let needs_gc = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this call.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        if !CORO_FIBERS_SUPPORTED {
            return raise_dynamic_error(ctx, arena, CORO_UNSUPPORTED_ARCH_ERR);
        }
        if !matches!(decode_tag(f), Some((KIND_CLOSURE, _))) {
            return raise_dynamic_error(
                ctx,
                arena,
                "bad argument #1 to 'coroutine.create' (function expected)",
            );
        }
        let max_coros = if arena.is_vm_mode { MAX_COROUTINES_VM } else { MAX_COROUTINES };
        arena.free_coro_slots.is_empty()
            && arena.coroutines_len >= max_coros
            && !arena.gc_state.in_finalizer
    };
    if needs_gc {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this call.
        if let Some((_, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
            arena.gc_state.c_temp_args.push(f);
        }
        let to_fin = crate::lua::vm::gc::collect_garbage_in_place_ctx(ctx_ptr);
        super::runtime_builtins::debug_gc::run_finalizers_in_vm(ctx_ptr, to_fin);
        // SAFETY: `ctx_ptr` remains valid after GC finalization.
        if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
            let _ = arena.gc_state.c_temp_args.pop();
            if ctx.status != 0 {
                return DYN_NIL;
            }
        }
    }
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this call.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let max_coros = if arena.is_vm_mode { MAX_COROUTINES_VM } else { MAX_COROUTINES };
    let (idx, reused) = if let Some(free_idx) = pop_free_coro_slot(arena) {
        (free_idx, true)
    } else {
        if arena.coroutines_len >= max_coros {
            return raise_dynamic_error(ctx, arena, "too many coroutines in arena");
        }
        (arena.coroutines_len, false)
    };
    let mut base_remap = arena.upval_remap.clone();
    for &(uv_id, prev_cell) in arena.upval_trail.iter().rev() {
        if let Some(slot) = base_remap.get_mut(uv_id as usize) {
            *slot = prev_cell;
        }
    }
    if !init_or_push_coro_slot(arena, idx, f, base_remap) {
        return raise_dynamic_error(ctx, arena, "failed to allocate coroutine fiber stack");
    }
    if !reused {
        arena.coroutines_len = idx + 1;
    }
    make_tagged(KIND_THREAD, idx as u32)
}

/// Evaluate `coroutine.wrap(f)`, returning a callable closure wrapper.
pub(crate) fn eval_coroutine_wrap(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    let thread_val = eval_coroutine_create(ctx_ptr, args);
    if let Some((KIND_THREAD, co_id)) = decode_tag(thread_val) {
        make_tagged(KIND_CLOSURE, CORO_WRAP_BIT | co_id)
    } else {
        DYN_NIL
    }
}

/// Resume coroutine `co_id` with `resume_args`.
pub(crate) fn resume_coroutine_by_id(
    ctx_ptr: *mut JitMutatorContext,
    co_id: u32,
    resume_args: &[u64],
    is_wrap: bool,
) -> u64 {
    let (launch_opt, caller_regs_ptr, coro_regs_ptr, caller_depth) = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this call.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_FALSE;
        };
        if !CORO_FIBERS_SUPPORTED {
            return raise_dynamic_error(ctx, arena, CORO_UNSUPPORTED_ARCH_ERR);
        }
        let cid = co_id as usize;
        if co_id == MAIN_THREAD_ID
            || cid >= arena.coroutines_len
            || !arena.coroutines[cid].alive
            || arena.coroutines[cid].status != CoroutineStatus::Suspended
        {
            let is_dead = co_id != MAIN_THREAD_ID
                && (cid >= arena.coroutines_len
                    || !arena.coroutines[cid].alive
                    || arena.coroutines[cid].status == CoroutineStatus::Dead);
            let msg: &[u8] = if is_dead {
                b"cannot resume dead coroutine"
            } else {
                b"cannot resume non-suspended coroutine"
            };
            if is_wrap {
                return raise_dynamic_error(ctx, arena, String::from_utf8_lossy(msg).into_owned());
            }
            let err = arena.alloc_bytes(msg);
            arena.multi_rets.clear();
            arena.multi_rets.push(err);
            ctx.multi_rets_dirty = 1;
            ctx.sync_arena_descriptors(arena);
            ctx.check_arena_oom(arena);
            return DYN_FALSE;
        }
        let caller_depth = ctx.call_depth as usize;
        let prev_running = arena.running_coro;
        let parent_total_depth = prev_running
            .and_then(|pid| arena.coroutines.get(pid as usize))
            .map_or(caller_depth, |p| p.entry_base_depth.saturating_add(caller_depth));
        let resumed_rel = arena.coroutines[cid].saved_rel_call_depth;
        if parent_total_depth.saturating_add(1).saturating_add(resumed_rel) > MAX_LUA_CALL_DEPTH {
            return raise_dynamic_error(ctx, arena, "C stack overflow (max recursion depth 512)");
        }
        if !arena.coroutines[cid].started && !arena.coroutines[cid].stack.ensure_allocated() {
            return raise_dynamic_error(ctx, arena, "not enough memory for coroutine fiber stack");
        }
        if let Some(prev_id) = prev_running {
            arena.coroutines[prev_id as usize].status = CoroutineStatus::Normal;
        }
        arena.running_coro = Some(co_id);
        let entry_base = parent_total_depth.saturating_add(1);
        ctx.call_depth = resumed_rel as u32;
        arena.call_depth = resumed_rel;

        let co = &mut arena.coroutines[cid];
        if co.saved_upval_remap.len() < arena.upval_remap.len() {
            co.saved_upval_remap
                .extend_from_slice(&arena.upval_remap[co.saved_upval_remap.len()..]);
        }
        co.caller_coro = prev_running;
        co.caller_call_depth = caller_depth;
        co.entry_base_depth = entry_base;
        co.status = CoroutineStatus::Running;
        co.transfer_vals.clear();
        co.transfer_vals.extend_from_slice(resume_args);
        let started = co.started;
        co.started = true;
        let launch_info = if !started { Some(co.stack.prepare_launch()) } else { None };
        swap_coro_execution_state(ctx, arena, cid);
        arena.ensure_frame_trace();
        ctx.sync_arena_descriptors(arena);
        let co_after = &mut arena.coroutines[cid];
        let caller_r = &raw mut co_after.caller_regs;
        let coro_r = &raw const co_after.coro_regs;
        (launch_info, caller_r, coro_r, caller_depth)
    };

    // SAFETY: `caller_regs_ptr`, `coro_regs_ptr`, and `launch` belong to validated `arena.coroutines[co_id]`.
    unsafe {
        if let Some(launch) = launch_opt {
            enter_new_fiber(caller_regs_ptr, launch, ctx_ptr, u64::from(co_id));
        } else {
            swap_fiber_regs(caller_regs_ptr, coro_regs_ptr);
        }
    }

    finish_coroutine_resume(ctx_ptr, co_id, is_wrap, caller_depth)
}

fn finish_coroutine_resume(
    ctx_ptr: *mut JitMutatorContext,
    co_id: u32,
    is_wrap: bool,
    caller_depth: usize,
) -> u64 {
    // SAFETY: Control returned to the caller stack where `ctx_ptr` remains live.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_FALSE;
    };
    let cid = co_id as usize;
    let post_coro_depth = ctx.call_depth as usize;
    let prev_caller = arena.coroutines[cid].caller_coro.take();
    arena.running_coro = prev_caller;
    if let Some(prev_id) = prev_caller {
        arena.coroutines[prev_id as usize].status = CoroutineStatus::Running;
    }
    let stack_corrupted = {
        let co = &mut arena.coroutines[cid];
        co.saved_rel_call_depth =
            if co.status == CoroutineStatus::Suspended { post_coro_depth } else { 0 };
        let corrupt = !co.stack.canary_intact();
        swap_coro_execution_state(ctx, arena, cid);
        let caller_remap_len = arena.upval_remap.len();
        let coro_remap = &arena.coroutines[cid].saved_upval_remap;
        if coro_remap.len() > caller_remap_len {
            arena.upval_remap.extend_from_slice(&coro_remap[caller_remap_len..]);
        }
        if arena.coroutines[cid].status == CoroutineStatus::Dead {
            arena.coroutines[cid].saved_call_args.clear();
        }
        corrupt
    };
    ctx.call_depth = caller_depth as u32;
    arena.call_depth = caller_depth;
    ctx.sync_arena_descriptors(arena);

    if stack_corrupted {
        arena.coroutines[cid].status = CoroutineStatus::Dead;
        arena.coroutines[cid].saved_rel_call_depth = 0;
        return raise_dynamic_error(ctx, arena, "coroutine fiber stack overflow detected");
    }
    ctx.check_arena_oom(arena);
    if ctx.status == JIT_STATUS_RUNTIME_ERROR {
        arena.coroutines[cid].status = CoroutineStatus::Dead;
        arena.coroutines[cid].saved_rel_call_depth = 0;
        if is_wrap {
            let err_val = arena.dynamic_error_val.unwrap_or_else(|| {
                if arena.dynamic_error.is_empty() {
                    arena.alloc_bytes(b"coroutine runtime error")
                } else {
                    let bytes = arena.dynamic_error.as_bytes().to_vec();
                    arena.alloc_owned_bytes(bytes)
                }
            });
            arena.coroutines[cid].error_val = Some(err_val);
            ctx.sync_arena_descriptors(arena);
            return DYN_NIL;
        }
        ctx.status = 0;
        ctx.error_code = 0;
        arena.oom_raised = false;
        let err_val = take_caught_error_val(arena, b"coroutine runtime error");
        arena.coroutines[cid].error_val = Some(err_val);
        arena.multi_rets.clear();
        arena.multi_rets.push(err_val);
        ctx.multi_rets_dirty = 1;
        ctx.sync_arena_descriptors(arena);
        return DYN_FALSE;
    }
    if ctx.status == JIT_STATUS_TIMEOUT {
        arena.coroutines[cid].status = CoroutineStatus::Dead;
        arena.coroutines[cid].saved_rel_call_depth = 0;
        return DYN_FALSE;
    }

    arena.multi_rets.clear();
    let tv = &mut arena.coroutines[cid].transfer_vals;
    let out = if is_wrap {
        if tv.is_empty() {
            ctx.multi_rets_dirty = MULTI_RET_ZERO;
            return DYN_NIL;
        }
        let first = tv[0];
        if tv.len() > 1 {
            arena.multi_rets.extend_from_slice(&tv[1..]);
        }
        tv.clear();
        ctx.multi_rets_dirty =
            if arena.multi_rets.is_empty() { MULTI_RET_ONE } else { MULTI_RET_MANY };
        return first;
    } else {
        arena.multi_rets.extend_from_slice(tv);
        tv.clear();
        DYN_TRUE
    };
    ctx.multi_rets_dirty = if arena.multi_rets.is_empty() { MULTI_RET_ONE } else { MULTI_RET_MANY };
    out
}

/// Evaluate `coroutine.resume(co, ...)`.
pub(crate) fn eval_coroutine_resume(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    if !CORO_FIBERS_SUPPORTED {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this call.
        if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
            return raise_dynamic_error(ctx, arena, CORO_UNSUPPORTED_ARCH_ERR);
        }
        return DYN_FALSE;
    }
    let co_val = args.first().copied().unwrap_or(DYN_NIL);
    let Some((KIND_THREAD, co_id)) = decode_tag(co_val) else {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this call.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_FALSE;
        };
        return raise_dynamic_error(
            ctx,
            arena,
            "bad argument #1 to 'coroutine.resume' (thread expected)",
        );
    };
    let rest = if args.len() > 1 { &args[1..] } else { &[] };
    resume_coroutine_by_id(ctx_ptr, co_id, rest, false)
}

/// Evaluate `coroutine.yield(...)`.
pub(crate) fn eval_coroutine_yield(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    let yield_tag = super::FRAME_TAG_BUILTIN_BIT
        | (super::runtime_builtins::GeneralBuiltin::CoroutineYield as u32);
    let (co_id, save_ptr, load_ptr, saved_line, pushed_frame) = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this call.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        if !CORO_FIBERS_SUPPORTED {
            return raise_dynamic_error(ctx, arena, CORO_UNSUPPORTED_ARCH_ERR);
        }
        let Some(cid) = arena.running_coro else {
            return raise_dynamic_error(ctx, arena, "attempt to yield from outside a coroutine");
        };
        if arena.coroutines[cid as usize].non_yieldable_depth > 0 {
            return raise_dynamic_error(ctx, arena, "attempt to yield across a C-call boundary");
        }
        let already_top = ctx.call_depth > 0
            && arena
                .frame_trace
                .get((ctx.call_depth - 1) as usize)
                .is_some_and(|&w| super::vm_meta::unpack_frame_entry(w).0 == yield_tag);
        let (sl, pf) = if already_top {
            (ctx.current_line, false)
        } else {
            super::runtime::push_c_frame(ctx, arena, yield_tag)
        };
        let co = &mut arena.coroutines[cid as usize];
        co.status = CoroutineStatus::Suspended;
        co.transfer_vals.clear();
        co.transfer_vals.extend_from_slice(args);
        let save_p = &raw mut co.coro_regs;
        let load_p = &raw const co.caller_regs;
        (cid as usize, save_p, load_p, sl, pf)
    };

    // SAFETY: `save_ptr` and `load_ptr` belong to the running coroutine and its active caller stack.
    unsafe {
        swap_fiber_regs(save_ptr, load_ptr);
    }

    // SAFETY: Resumed by `resume_coroutine_by_id` or `unwind_suspended_coroutine` under a live `ctx_ptr`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    super::runtime::pop_c_frame(ctx, arena, saved_line, pushed_frame);
    if arena.coroutines[co_id].force_unwind {
        arena.tbc_stack.clear();
        ctx.status = JIT_STATUS_TIMEOUT;
        ctx.multi_rets_dirty = MULTI_RET_ZERO;
        ctx.sync_arena_descriptors(arena);
        return DYN_NIL;
    }
    arena.multi_rets.clear();
    let tv = &mut arena.coroutines[co_id].transfer_vals;
    if tv.is_empty() {
        ctx.multi_rets_dirty = MULTI_RET_ZERO;
        ctx.sync_arena_descriptors(arena);
        return DYN_NIL;
    }
    let first = tv[0];
    if tv.len() > 1 {
        arena.multi_rets.extend_from_slice(&tv[1..]);
    }
    tv.clear();
    ctx.multi_rets_dirty = if arena.multi_rets.is_empty() { MULTI_RET_ONE } else { MULTI_RET_MANY };
    ctx.sync_arena_descriptors(arena);
    first
}

/// Evaluate `coroutine.status(co)`.
pub(crate) fn eval_coroutine_status(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    args: &[u64],
) -> u64 {
    let co_val = args.first().copied().unwrap_or(DYN_NIL);
    let Some((KIND_THREAD, co_id)) = decode_tag(co_val) else {
        return raise_dynamic_error(
            ctx,
            arena,
            "bad argument #1 to 'coroutine.status' (thread expected)",
        );
    };
    let status = if co_id == MAIN_THREAD_ID {
        if arena.running_coro.is_none() {
            CoroutineStatus::Running
        } else {
            CoroutineStatus::Normal
        }
    } else if (co_id as usize) < arena.coroutines_len && arena.coroutines[co_id as usize].alive {
        arena.coroutines[co_id as usize].status
    } else {
        CoroutineStatus::Dead
    };
    let s: &[u8] = match status {
        CoroutineStatus::Suspended => b"suspended",
        CoroutineStatus::Running => b"running",
        CoroutineStatus::Normal => b"normal",
        CoroutineStatus::Dead => b"dead",
    };
    arena.alloc_bytes(s)
}

/// Evaluate `coroutine.isyieldable([co])`, raising a Lua 5.4 type error on non-thread arguments.
pub(crate) fn eval_coroutine_isyieldable(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    args: &[u64],
) -> u64 {
    if let Some(&co_val) = args.first() {
        if let Some((KIND_THREAD, co_id)) = decode_tag(co_val) {
            if co_id == MAIN_THREAD_ID {
                return DYN_FALSE;
            }
            let ny = arena.coroutines.get(co_id as usize).map_or(0, |c| c.non_yieldable_depth);
            return if ny == 0 { DYN_TRUE } else { DYN_FALSE };
        }
        let msg = format!(
            "bad argument #1 to 'coroutine.isyieldable' (thread expected, got {})",
            dyn_val_type_name(arena, co_val)
        );
        return raise_dynamic_error(ctx, arena, msg);
    }
    if let Some(cid) = arena.running_coro {
        if arena.coroutines.get(cid as usize).is_some_and(|c| c.non_yieldable_depth == 0) {
            DYN_TRUE
        } else {
            DYN_FALSE
        }
    } else {
        DYN_FALSE
    }
}

/// Evaluate `coroutine.running()`.
pub(crate) fn eval_coroutine_running(arena: &mut GeneralHostArena) -> u64 {
    arena.multi_rets.clear();
    if let Some(cid) = arena.running_coro {
        arena.multi_rets.push(DYN_FALSE);
        make_tagged(KIND_THREAD, cid)
    } else {
        arena.multi_rets.push(DYN_TRUE);
        make_tagged(KIND_THREAD, MAIN_THREAD_ID)
    }
}

/// Cleanly unwind the native stack frames of a `Suspended` coroutine `cid` that was already
/// started (`co.started == true`), running normal Rust `Drop`s across every `interp`/`pcall`/JIT
/// frame on `co.stack` without panicking across `extern "C"` boundaries.
pub(crate) fn unwind_suspended_coroutine(ctx_ptr: *mut JitMutatorContext, cid: usize) {
    if !CORO_FIBERS_SUPPORTED {
        return;
    }
    let saved_state = {
        // SAFETY: `ctx_ptr` points to the live `JitMutatorContext`.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return;
        };
        if cid >= arena.coroutines_len
            || !arena.coroutines[cid].alive
            || !arena.coroutines[cid].started
            || arena.coroutines[cid].status != CoroutineStatus::Suspended
        {
            return;
        }
        let prev_running = arena.running_coro;
        if let Some(prev_id) = prev_running {
            arena.coroutines[prev_id as usize].status = CoroutineStatus::Normal;
        }
        let saved = (
            prev_running,
            ctx.call_depth,
            arena.call_depth,
            ctx.status,
            ctx.error_code,
            ctx.fuel,
            ctx.multi_rets_dirty,
            core::mem::take(&mut arena.multi_rets),
        );
        arena.running_coro = Some(cid as u32);
        let resumed_rel = arena.coroutines[cid].saved_rel_call_depth;
        ctx.call_depth = resumed_rel as u32;
        arena.call_depth = resumed_rel;
        ctx.status = 0;
        ctx.error_code = 0;
        ctx.fuel = 1_000_000;
        let co = &mut arena.coroutines[cid];
        co.force_unwind = true;
        co.status = CoroutineStatus::Running;
        co.caller_coro = prev_running;
        co.caller_call_depth = saved.1 as usize;
        swap_coro_execution_state(ctx, arena, cid);
        arena.ensure_frame_trace();
        ctx.sync_arena_descriptors(arena);
        let co_after = &mut arena.coroutines[cid];
        let caller_r = &raw mut co_after.caller_regs;
        let coro_r = &raw const co_after.coro_regs;
        (caller_r, coro_r, saved)
    };
    let (caller_regs_ptr, coro_regs_ptr, saved) = saved_state;
    // SAFETY: `caller_regs_ptr` and `coro_regs_ptr` belong to `arena.coroutines[cid]`.
    unsafe {
        swap_fiber_regs(caller_regs_ptr, coro_regs_ptr);
    }
    // SAFETY: Control returned from `coro_fiber_body` to the caller stack with `ctx_ptr` live.
    if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
        let (prev_running, c_depth, a_depth, st, ec, fuel, dirty, mrets) = saved;
        arena.running_coro = prev_running;
        if let Some(prev_id) = prev_running {
            arena.coroutines[prev_id as usize].status = CoroutineStatus::Running;
        }
        swap_coro_execution_state(ctx, arena, cid);
        let caller_remap_len = arena.upval_remap.len();
        let co = &mut arena.coroutines[cid];
        if co.saved_upval_remap.len() > caller_remap_len {
            arena.upval_remap.extend_from_slice(&co.saved_upval_remap[caller_remap_len..]);
        }
        co.force_unwind = false;
        co.started = false;
        co.status = CoroutineStatus::Dead;
        co.caller_coro = None;
        co.saved_rel_call_depth = 0;
        co.caller_call_depth = 0;
        co.saved_call_args.clear();
        co.saved_c_temp_args.clear();
        co.saved_vararg_stack.clear();
        co.saved_upval_trail.clear();
        co.saved_fast_bound_upval_depth = 0;
        co.saved_ret_frames.clear();
        co.saved_gc_frame_head = 0;
        ctx.call_depth = c_depth;
        arena.call_depth = a_depth;
        ctx.status = st;
        ctx.error_code = ec;
        ctx.fuel = fuel;
        ctx.multi_rets_dirty = dirty;
        arena.multi_rets = mrets;
        ctx.sync_arena_descriptors(arena);
    }
}

/// Unwind all live `Suspended` coroutine fibers in `arena` before tearing down or resetting the VM.
pub(crate) fn unwind_all_suspended_coroutines(ctx_ptr: *mut JitMutatorContext) {
    // SAFETY: `ctx_ptr` points to the live `JitMutatorContext`.
    let count = unsafe { ctx_and_arena(ctx_ptr) }.map_or(0, |(_, _, a)| a.coroutines_len);
    for cid in 0..count {
        unwind_suspended_coroutine(ctx_ptr, cid);
    }
}

/// Evaluate `coroutine.close(co)`, closing any open `<close>` variables on a suspended coroutine
/// in reverse LIFO order and returning `(false, err)` on an errored dead coroutine or close error.
pub(crate) fn eval_coroutine_close(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    enum ClosePlan {
        Done(u64),
        CloseSuspended { cid: usize, tbc: Vec<TbcEntry> },
    }
    let plan = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this call.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_FALSE;
        };
        let co_val = args.first().copied().unwrap_or(DYN_NIL);
        let Some((KIND_THREAD, co_id)) = decode_tag(co_val) else {
            let msg = format!(
                "bad argument #1 to 'coroutine.close' (thread expected, got {})",
                dyn_val_type_name(arena, co_val)
            );
            return raise_dynamic_error(ctx, arena, msg);
        };
        if co_id == MAIN_THREAD_ID {
            let msg = if arena.running_coro.is_none() {
                "cannot close a running coroutine"
            } else {
                "cannot close a normal coroutine"
            };
            return raise_dynamic_error(ctx, arena, msg);
        }
        let cid = co_id as usize;
        if cid >= arena.coroutines_len || !arena.coroutines[cid].alive {
            return DYN_TRUE;
        }
        let co = &mut arena.coroutines[cid];
        match co.status {
            CoroutineStatus::Suspended => {
                co.error_val = None;
                co.transfer_vals.clear();
                let tbc = core::mem::take(&mut co.saved_tbc_stack);
                ClosePlan::CloseSuspended { cid, tbc }
            }
            CoroutineStatus::Dead => {
                co.saved_rel_call_depth = 0;
                if let Some(err_val) = co.error_val.take() {
                    arena.multi_rets.clear();
                    arena.multi_rets.push(err_val);
                    ctx.multi_rets_dirty = 1;
                    ClosePlan::Done(DYN_FALSE)
                } else {
                    ClosePlan::Done(DYN_TRUE)
                }
            }
            CoroutineStatus::Running => {
                ClosePlan::Done(raise_dynamic_error(ctx, arena, "cannot close a running coroutine"))
            }
            CoroutineStatus::Normal => {
                ClosePlan::Done(raise_dynamic_error(ctx, arena, "cannot close a normal coroutine"))
            }
        }
    };
    let ClosePlan::CloseSuspended { cid: closing_cid, tbc } = plan else {
        let ClosePlan::Done(v) = plan else { unreachable!() };
        return v;
    };
    unwind_suspended_coroutine(ctx_ptr, closing_cid);
    if tbc.is_empty() {
        // SAFETY: `ctx_ptr` remains valid after fiber unwind.
        if let Some((_, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
            let co = &mut arena.coroutines[closing_cid];
            co.status = CoroutineStatus::Dead;
            co.saved_rel_call_depth = 0;
        }
        return DYN_TRUE;
    }
    let tbc_base = {
        // SAFETY: `ctx_ptr` remains valid after fiber unwind.
        let Some((_, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_FALSE;
        };
        let co = &mut arena.coroutines[closing_cid];
        co.status = CoroutineStatus::Running;
        let base = arena.tbc_stack.len();
        arena.tbc_stack.extend(tbc);
        base
    };
    adjust_running_coro_non_yieldable(ctx_ptr, 1);
    let (had_err, err_val) = unwind_tbc_stack(ctx_ptr, tbc_base, DYN_NIL, false);
    adjust_running_coro_non_yieldable(ctx_ptr, -1);
    // SAFETY: `ctx_ptr` remains valid after TBC unwinding.
    if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
        if let Some(co) = arena.coroutines.get_mut(closing_cid) {
            co.status = CoroutineStatus::Dead;
        }
        if ctx.status == JIT_STATUS_TIMEOUT {
            return DYN_FALSE;
        }
        if had_err {
            arena.multi_rets.clear();
            arena.multi_rets.push(err_val);
            ctx.multi_rets_dirty = 1;
            ctx.sync_arena_descriptors(arena);
            return DYN_FALSE;
        }
        arena.multi_rets.clear();
        ctx.multi_rets_dirty = MULTI_RET_ONE;
        ctx.sync_arena_descriptors(arena);
    }
    DYN_TRUE
}

/// Format a `KIND_THREAD` value for `tostring`.
pub(crate) fn format_thread_bytes(co_id: u32, out: &mut Vec<u8>) {
    use std::io::Write;
    let _ = write!(out, "thread: 0x{co_id:x}");
}
