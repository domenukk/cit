//! Zero-overhead-when-inactive ISO Lua 5.4 §6.10 `debug.sethook` and `debug.gethook` supporting
//! `"call"`, `"tail call"`, `"return"`, `"line"`, and `"count"` hooks, per-coroutine hook masks,
//! `ftransfer`/`ntransfer` inspection, and the weak-keyed `_HOOKKEY` registry table.

use super::super::coroutines::MAIN_THREAD_ID;
use super::super::runtime::{
    ctx_and_arena, dyn_val_diag_type_name, format_bad_arg_error, format_dyn_val_bytes,
    is_string_or_number, jit_gen_call_reg, raise_dynamic_error,
};
use super::super::{
    decode_tag, make_tagged, GeneralHostArena, DYN_NIL, KIND_CLOSURE, KIND_THREAD, MULTI_RET_MANY,
    MULTI_RET_ONE, MULTI_RET_ZERO,
};
use super::debug_locals::ensure_debug_registry;
use super::table_meta::opt_integer_arg;
use crate::jit::mutator_jit::JitMutatorContext;

/// Bitmask bit for Lua `"call"` / `"tail call"` debug hook (`'c'`).
pub(crate) const HOOK_MASK_CALL: u8 = 1 << 0;
/// Bitmask bit for Lua `"return"` debug hook (`'r'`).
pub(crate) const HOOK_MASK_RET: u8 = 1 << 1;
/// Bitmask bit for Lua `"line"` debug hook (`'l'`).
pub(crate) const HOOK_MASK_LINE: u8 = 1 << 2;
/// Bitmask bit for Lua `"count"` debug hook (`count > 0`).
pub(crate) const HOOK_MASK_COUNT: u8 = 1 << 3;

/// Return the currently active hook bitmask (`0` when disabled or already inside a hook callback).
#[inline]
#[must_use]
pub(crate) fn active_hook_mask(arena: &GeneralHostArena) -> u8 {
    if arena.gc_state.in_hook {
        return 0;
    }
    if let Some(cid) = arena.running_coro {
        arena.coroutines.get(cid as usize).map_or(0, |c| c.hook_mask)
    } else {
        arena.gc_state.hook_mask
    }
}

/// Return the configured count-hook interval for the active thread.
#[inline]
#[must_use]
pub(crate) fn active_hook_count(arena: &GeneralHostArena) -> i32 {
    let raw = if let Some(cid) = arena.running_coro {
        arena.coroutines.get(cid as usize).map_or(0, |c| c.hook_count)
    } else {
        arena.gc_state.hook_count
    };
    raw.clamp(0, i64::from(i32::MAX)) as i32
}

/// Fire the active debug hook for `(mask_bit, event_name, line_opt)` with optional `(ftransfer, vals)`.
#[inline(never)]
#[cold]
pub(crate) fn fire_debug_hook_with_transfer(
    ctx_ptr: *mut JitMutatorContext,
    mask_bit: u8,
    event_name: &[u8],
    line_opt: Option<Option<u32>>,
    ftransfer: u32,
    transfer: &[u64],
) {
    let saved = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return;
        };
        if ctx.status != 0 || arena.gc_state.in_hook {
            return;
        }
        let (hook_fn, mask) = if let Some(cid) = arena.running_coro {
            arena.coroutines.get(cid as usize).map_or((DYN_NIL, 0), |c| (c.hook_fn, c.hook_mask))
        } else {
            (arena.gc_state.hook_fn, arena.gc_state.hook_mask)
        };
        if (mask & mask_bit) == 0 || hook_fn == DYN_NIL {
            return;
        }
        arena.gc_state.in_hook = true;
        arena.gc_state.next_call_is_hook = true;
        ctx.hook_mask = 0;
        let prev_ft = arena.gc_state.hook_ftransfer;
        let prev_nt = arena.gc_state.hook_ntransfer;
        let prev_tv = core::mem::replace(&mut arena.gc_state.hook_transfer_vals, transfer.to_vec());
        arena.gc_state.hook_ftransfer = ftransfer;
        arena.gc_state.hook_ntransfer = transfer.len() as u32;
        let saved_dirty = ctx.multi_rets_dirty;
        let saved_rets = core::mem::take(&mut arena.multi_rets);
        arena.saved_ret_frames.push(super::super::SavedRetFrame {
            dirty: saved_dirty,
            first: DYN_NIL,
            extra: saved_rets,
        });
        let saved_line = ctx.current_line;
        if let Some(Some(ln)) = line_opt {
            ctx.current_line = ln;
        }
        let ev_val = arena.alloc_bytes(event_name);
        let (line_val, nargs) = match line_opt {
            Some(Some(ln)) => (arena.alloc_int(i64::from(ln)), 2u64),
            Some(None) => (DYN_NIL, 2u64),
            None => (DYN_NIL, 1u64),
        };
        (hook_fn, ev_val, line_val, nargs, saved_line, (prev_ft, prev_nt, prev_tv))
    };
    let (hook_fn, ev_val, line_val, nargs, saved_line, prev_tr) = saved;
    let _ = jit_gen_call_reg(ctx_ptr, hook_fn, nargs, ev_val, line_val, DYN_NIL);
    // SAFETY: `ctx_ptr` remains valid after invoking the debug hook callback.
    if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
        arena.gc_state.in_hook = false;
        arena.gc_state.next_call_is_hook = false;
        arena.gc_state.hook_ftransfer = prev_tr.0;
        arena.gc_state.hook_ntransfer = prev_tr.1;
        arena.gc_state.hook_transfer_vals = prev_tr.2;
        ctx.current_line = saved_line;
        ctx.hook_mask = active_hook_mask(arena);
        if let Some(rf) = arena.saved_ret_frames.pop() {
            if ctx.status == 0 {
                arena.multi_rets = rf.extra;
                ctx.multi_rets_dirty = rf.dirty;
            }
        }
    }
}

/// Fire a hook without parameter/return transfer registers.
#[inline(never)]
#[cold]
pub(crate) fn fire_debug_hook(
    ctx_ptr: *mut JitMutatorContext,
    mask_bit: u8,
    event_name: &[u8],
    line_opt: Option<u32>,
) {
    fire_debug_hook_with_transfer(ctx_ptr, mask_bit, event_name, line_opt.map(Some), 0, &[]);
}

/// Fire `"return"` hook capturing the frame's live return values `(first_ret + multi_rets)`.
#[inline(never)]
#[cold]
pub(crate) fn fire_return_hook(ctx_ptr: *mut JitMutatorContext, first_ret: u64, ftransfer: u32) {
    let rets = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return;
        };
        if ctx.status != 0 || (ctx.hook_mask & HOOK_MASK_RET) == 0 {
            return;
        }
        match ctx.multi_rets_dirty {
            MULTI_RET_ZERO => Vec::new(),
            MULTI_RET_MANY => {
                let mut v = Vec::with_capacity(1 + arena.multi_rets.len());
                v.push(first_ret);
                v.extend_from_slice(&arena.multi_rets);
                v
            }
            _ => vec![first_ret],
        }
    };
    let ft = if rets.is_empty() { 0 } else { ftransfer.max(1) };
    fire_debug_hook_with_transfer(ctx_ptr, HOOK_MASK_RET, b"return", None, ft, &rets);
}

/// Tick the `"count"` debug hook by 1 VM step, firing `"count"` whenever `hook_countdown` hits 0.
#[inline(never)]
#[cold]
pub(crate) extern "C" fn jit_gen_tick_count_hook(ctx_ptr: *mut JitMutatorContext) {
    let should_fire = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return;
        };
        if ctx.status != 0 || (ctx.hook_mask & HOOK_MASK_COUNT) == 0 {
            return;
        }
        ctx.hook_countdown -= 1;
        if ctx.hook_countdown <= 0 {
            ctx.hook_countdown = active_hook_count(arena).max(1);
            true
        } else {
            false
        }
    };
    if should_fire {
        fire_debug_hook(ctx_ptr, HOOK_MASK_COUNT, b"count", None);
    }
}

/// Tick the `"count"` debug hook 4 times for `FORPREP` setup (`init`, `limit`, `step`, `FORPREP`).
#[inline(never)]
#[cold]
pub(crate) extern "C" fn jit_gen_tick_count_hook_forprep(ctx_ptr: *mut JitMutatorContext) {
    for _ in 0..4 {
        jit_gen_tick_count_hook(ctx_ptr);
    }
}

/// Cold Cranelift/Wasm helper firing `"line"` (and ticking `"count"`) on `GeneralStmt::SetLine`.
#[cfg(feature = "jit")]
#[inline(never)]
#[cold]
pub(crate) extern "C" fn jit_gen_line_hook(ctx_ptr: *mut JitMutatorContext, line: u64) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let mask = unsafe { ctx_ptr.as_ref().map_or(0, |c| c.hook_mask) };
    if (mask & HOOK_MASK_COUNT) != 0 {
        jit_gen_tick_count_hook(ctx_ptr);
    }
    // SAFETY: `ctx_ptr` remains valid after optional count hook.
    let mask2 =
        unsafe { ctx_ptr.as_ref().map_or(0, |c| if c.status == 0 { c.hook_mask } else { 0 }) };
    if (mask2 & HOOK_MASK_LINE) != 0 && line > 0 {
        fire_debug_hook(ctx_ptr, HOOK_MASK_LINE, b"line", Some(line as u32));
    }
}

/// Invoke a syntactic C builtin with Lua 5.4 call/return debug hooks and `ftransfer`/`ntransfer`.
#[inline(never)]
#[cold]
pub(crate) fn run_hooked_c_builtin(
    ctx_ptr: *mut JitMutatorContext,
    builtin_id: u64,
    args: &[u64],
    body: impl FnOnce(*mut JitMutatorContext) -> u64,
) -> u64 {
    let ftag = super::super::FRAME_TAG_BUILTIN_BIT | (builtin_id as u32);
    let fval = make_tagged(
        KIND_CLOSURE,
        super::super::fast_types::BUILTIN_CLOSURE_BIT | (builtin_id as u32),
    );
    let (saved_line, pushed) = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        let (sl, p) = super::super::runtime::push_c_frame(ctx, arena, ftag);
        if p {
            let fidx = (ctx.call_depth as usize).saturating_sub(1);
            if fidx < arena.frame_meta.len() {
                arena.frame_meta[fidx] =
                    super::super::vm_meta::FrameCallMeta { func_val: fval, ..Default::default() };
            }
        }
        (sl, p)
    };
    let ft = if args.is_empty() { 0 } else { 1 };
    fire_debug_hook_with_transfer(ctx_ptr, HOOK_MASK_CALL, b"call", None, ft, args);
    // SAFETY: Do not invoke builtin body if `"call"` hook raised an error.
    let hook_aborted = unsafe { ctx_ptr.as_ref().is_some_and(|c| c.status != 0) };
    let out = if hook_aborted { DYN_NIL } else { body(ctx_ptr) };
    // SAFETY: `ctx_ptr` remains valid after builtin body.
    if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
        if !arena.multi_rets.is_empty() {
            ctx.multi_rets_dirty = MULTI_RET_MANY;
        } else if ctx.multi_rets_dirty != MULTI_RET_ZERO {
            ctx.multi_rets_dirty = MULTI_RET_ONE;
        }
    }
    // SAFETY: `ctx_ptr` remains valid for optional `"return"` hook (including return from `sethook`).
    if unsafe { ctx_ptr.as_ref().is_some_and(|c| (c.hook_mask & HOOK_MASK_RET) != 0) } {
        fire_return_hook(ctx_ptr, out, 1);
    }
    // SAFETY: `ctx_ptr` remains valid to pop C frame.
    if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
        super::super::runtime::pop_c_frame(ctx, arena, saved_line, pushed);
        ctx.sync_arena_descriptors(arena);
        ctx.check_arena_oom(arena);
    }
    out
}

/// Evaluate ISO Lua 5.4 §6.10 `debug.sethook([thread,] hook, mask [, count])`.
pub(crate) fn eval_debug_sethook(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let (thread_opt, base) = match args.first().and_then(|&v| decode_tag(v)) {
        Some((KIND_THREAD, tid)) => (Some(tid), 1usize),
        _ => (None, 0usize),
    };
    let hook_arg = args.get(base).copied().unwrap_or(DYN_NIL);
    let (new_fn, new_mask, new_count) = if hook_arg == DYN_NIL {
        (DYN_NIL, 0u8, 0i64)
    } else {
        if !matches!(decode_tag(hook_arg), Some((KIND_CLOSURE, _))) {
            let got = dyn_val_diag_type_name(arena, hook_arg);
            let msg = format_bad_arg_error(
                ctx,
                arena,
                base,
                "sethook",
                &format!("function expected, got {got}"),
            );
            return raise_dynamic_error(ctx, arena, msg);
        }
        let mask_val = args.get(base + 1).copied().unwrap_or(DYN_NIL);
        if !is_string_or_number(arena, mask_val) {
            let got = dyn_val_diag_type_name(arena, mask_val);
            let msg = format_bad_arg_error(
                ctx,
                arena,
                base + 1,
                "sethook",
                &format!("string expected, got {got}"),
            );
            return raise_dynamic_error(ctx, arena, msg);
        }
        let mask_bytes = format_dyn_val_bytes(arena, mask_val);
        let Some(count) = opt_integer_arg(ctx, arena, args, base + 2, 0, "sethook") else {
            return DYN_NIL;
        };
        let mut mask = 0u8;
        for &b in &mask_bytes {
            match b {
                b'c' => mask |= HOOK_MASK_CALL,
                b'r' => mask |= HOOK_MASK_RET,
                b'l' => mask |= HOOK_MASK_LINE,
                _ => {}
            }
        }
        if count > 0 {
            mask |= HOOK_MASK_COUNT;
        }
        (hook_arg, mask, count.max(0))
    };
    let eff_tid = match thread_opt {
        Some(tid) => tid,
        None => arena.running_coro.unwrap_or(MAIN_THREAD_ID),
    };
    let (_, hk_id) = ensure_debug_registry(arena);
    if let Some(tkey) =
        super::super::runtime::val_to_table_key(arena, make_tagged(KIND_THREAD, eff_tid))
    {
        arena.table_map_set(hk_id, tkey, new_fn);
        arena.sync_table_header(hk_id);
    }

    let cd = new_count.clamp(0, i64::from(i32::MAX)) as i32;
    if eff_tid != MAIN_THREAD_ID {
        if let Some(co) = arena.coroutines.get_mut(eff_tid as usize) {
            co.hook_fn = new_fn;
            co.hook_mask = new_mask;
            co.hook_count = new_count;
            co.saved_hook_countdown = cd;
        }
    } else {
        arena.gc_state.hook_fn = new_fn;
        arena.gc_state.hook_mask = new_mask;
        arena.gc_state.hook_count = new_count;
    }
    let active_tid = arena.running_coro.unwrap_or(MAIN_THREAD_ID);
    if eff_tid == active_tid {
        ctx.hook_countdown = cd;
    }
    ctx.hook_mask = active_hook_mask(arena);
    ctx.multi_rets_dirty = MULTI_RET_ZERO;
    DYN_NIL
}

/// Evaluate ISO Lua 5.4 §6.10 `debug.gethook([thread])`.
pub(crate) fn eval_debug_gethook(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let thread_opt = match args.first().and_then(|&v| decode_tag(v)) {
        Some((KIND_THREAD, tid)) => Some(tid),
        _ => None,
    };
    let eff_tid = thread_opt.unwrap_or_else(|| arena.running_coro.unwrap_or(MAIN_THREAD_ID));
    let (hook_fn, mask, count) = if eff_tid != MAIN_THREAD_ID {
        arena
            .coroutines
            .get(eff_tid as usize)
            .map_or((DYN_NIL, 0, 0), |c| (c.hook_fn, c.hook_mask, c.hook_count))
    } else {
        (arena.gc_state.hook_fn, arena.gc_state.hook_mask, arena.gc_state.hook_count)
    };
    if hook_fn == DYN_NIL {
        ctx.multi_rets_dirty = MULTI_RET_ONE;
        return DYN_NIL;
    }
    let mut mstr = Vec::with_capacity(3);
    if (mask & HOOK_MASK_CALL) != 0 {
        mstr.push(b'c');
    }
    if (mask & HOOK_MASK_RET) != 0 {
        mstr.push(b'r');
    }
    if (mask & HOOK_MASK_LINE) != 0 {
        mstr.push(b'l');
    }
    let mval = arena.alloc_bytes(&mstr);
    let cval = arena.alloc_int(count);
    arena.multi_rets.clear();
    arena.multi_rets.push(mval);
    arena.multi_rets.push(cval);
    ctx.multi_rets_dirty = MULTI_RET_MANY;
    hook_fn
}
