//! Lua 5.4 §3.3.8 to-be-closed (`<close>`) variable registration, LIFO normal closing,
//! error unwinding across `pcall`/`xpcall`/coroutines, and multi-return preservation.

use super::super::runtime::{
    ctx_and_arena, dyn_val_type_name, raise_dynamic_error, take_caught_error_val,
};
use super::super::{
    decode_tag, is_truthy, GeneralHostArena, SavedRetFrame, TbcEntry, DYN_NIL, KIND_CLOSURE,
    KIND_TABLE, KIND_USERDATA, MULTI_RET_MANY, MULTI_RET_ONE, MULTI_RET_ZERO,
};
use super::{get_metamethod, invoke_metamethod};
use crate::jit::mutator_jit::{JitMutatorContext, JIT_STATUS_RUNTIME_ERROR, JIT_STATUS_TIMEOUT};

/// Return `true` if `val` is a function/closure or a table/userdata carrying a `__call` metamethod.
#[inline]
pub(crate) fn is_callable_val(arena: &GeneralHostArena, val: u64) -> bool {
    match decode_tag(val) {
        Some((KIND_CLOSURE, _)) => true,
        Some((KIND_TABLE | KIND_USERDATA, _)) => get_metamethod(arena, val, b"__call").is_some(),
        _ => get_metamethod(arena, val, b"__call").is_some(),
    }
}

/// Validate and push a `<close>` variable onto `arena.tbc_stack` at declaration time (`__cit.tbc_mark`).
pub(crate) fn eval_tbc_mark(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    args: &[u64],
) -> u64 {
    let val = args.first().copied().unwrap_or(DYN_NIL);
    if !is_truthy(val) {
        return DYN_NIL;
    }
    if get_metamethod(arena, val, b"__close").is_none() {
        let name = args
            .get(1)
            .and_then(|&v| arena.get_bytes(v))
            .and_then(|b| core::str::from_utf8(b).ok())
            .unwrap_or("?");
        return raise_dynamic_error(
            ctx,
            arena,
            format!("variable '{name}' got a non-closable value"),
        );
    }
    if arena.tbc_stack.len() >= arena.max_arena_items() {
        return raise_dynamic_error(ctx, arena, "not enough memory");
    }
    arena.tbc_stack.push(TbcEntry { val });
    DYN_NIL
}

/// Close a `<close>` variable on normal scope exit, `break`, `goto`, or `return`.
///
/// Pops the variable from `arena.tbc_stack` BEFORE invoking `__close(val, err)` so an error
/// inside `__close` never double-closes this variable while still unwinding outer open variables.
pub(crate) extern "C" fn jit_gen_close_var(
    ctx_ptr: *mut JitMutatorContext,
    val: u64,
    err_val: u64,
) {
    if !is_truthy(val) {
        return;
    }
    let mm_opt = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return;
        };
        if let Some(pos) = arena.tbc_stack.iter().rposition(|e| e.val == val) {
            arena.tbc_stack.remove(pos);
        }
        let Some(mm) = get_metamethod(arena, val, b"__close") else {
            let _ =
                raise_dynamic_error(ctx, arena, "attempt to call a nil value (metamethod 'close')");
            return;
        };
        if !is_callable_val(arena, mm) {
            let ty = dyn_val_type_name(arena, mm);
            let _ = raise_dynamic_error(
                ctx,
                arena,
                format!("attempt to call a {ty} value (metamethod 'close')"),
            );
            return;
        }
        Some(mm)
    };
    if let Some(mm) = mm_opt {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        if let Some((_, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
            arena.gc_state.next_call_is_close_mm = true;
        }
        let _ = invoke_metamethod(ctx_ptr, mm, &[val, err_val]);
        // SAFETY: `ctx_ptr` remains valid after `invoke_metamethod`.
        if let Some((_, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
            arena.gc_state.next_call_is_close_mm = false;
        }
    }
}

/// Unwind all open to-be-closed entries above `tbc_base` in strict reverse LIFO order.
///
/// Passes `err_val` (`DYN_NIL` for `coroutine.close` on a non-errored coroutine) to each
/// `__close(obj, err_obj)`. If any `__close` raises a new runtime error, catches it, replaces
/// `err_val`, and continues closing the remaining entries down to `tbc_base`.
///
/// Returns `(had_error, final_err_val)` (or `(true, err_val)` with `ctx.status == JIT_STATUS_TIMEOUT`
/// if instruction fuel runs out).
pub(crate) fn unwind_tbc_stack(
    ctx_ptr: *mut JitMutatorContext,
    tbc_base: usize,
    err_val: u64,
    had_err: bool,
) -> (bool, u64) {
    unwind_tbc_stack_with_msgh(ctx_ptr, tbc_base, err_val, had_err, None)
}

enum NextTbcAction {
    Done(bool, u64),
    SyncErr { err: u64, needs_msgh: bool },
    Invoke { obj: u64, mm: u64 },
}

fn pop_next_tbc_action(
    ctx_ptr: *mut JitMutatorContext,
    tbc_base: usize,
    cur_err: u64,
    had_err: bool,
    has_msgh: bool,
) -> NextTbcAction {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return NextTbcAction::Done(had_err, cur_err);
    };
    if ctx.status == JIT_STATUS_TIMEOUT {
        arena.tbc_stack.truncate(tbc_base);
        return NextTbcAction::Done(true, cur_err);
    }
    if arena.tbc_stack.len() <= tbc_base {
        return NextTbcAction::Done(had_err, cur_err);
    }
    let Some(entry) = arena.tbc_stack.pop() else {
        return NextTbcAction::Done(had_err, cur_err);
    };
    match get_metamethod(arena, entry.val, b"__close") {
        None => {
            let err =
                arena.alloc_caught_error_bytes(b"attempt to call a nil value (metamethod 'close')");
            NextTbcAction::SyncErr { err, needs_msgh: has_msgh }
        }
        Some(mm_val) if !is_callable_val(arena, mm_val) => {
            let msg = format!(
                "attempt to call a {} value (metamethod 'close')",
                dyn_val_type_name(arena, mm_val)
            );
            let err = arena.alloc_caught_error_bytes(msg.as_bytes());
            NextTbcAction::SyncErr { err, needs_msgh: has_msgh }
        }
        Some(mm_val) => NextTbcAction::Invoke { obj: entry.val, mm: mm_val },
    }
}

/// Unwind all open `<close>` entries above `tbc_base` in reverse LIFO order, optionally running
/// `xpcall`'s `msgh` on any error raised by a `__close` metamethod before passing it to outer
/// `<close>` handlers (matching PUC-Rio Lua 5.4 `luaD_closeprotected` while `L->errfunc` is active).
pub(crate) fn unwind_tbc_stack_with_msgh(
    ctx_ptr: *mut JitMutatorContext,
    tbc_base: usize,
    mut err_val: u64,
    mut had_err: bool,
    msgh_opt: Option<u64>,
) -> (bool, u64) {
    loop {
        let (obj, mm) =
            match pop_next_tbc_action(ctx_ptr, tbc_base, err_val, had_err, msgh_opt.is_some()) {
                NextTbcAction::Done(h, e) => return (h, e),
                NextTbcAction::SyncErr { err, needs_msgh } => {
                    had_err = true;
                    if let Some(msgh) = msgh_opt.filter(|_| needs_msgh) {
                        let Some(wrapped) = super::super::utf8_lib::invoke_xpcall_msgh_once(
                            ctx_ptr, msgh, err, None,
                        ) else {
                            // SAFETY: `ctx_ptr` remains valid after `msgh` timeout.
                            if let Some((_, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
                                arena.tbc_stack.truncate(tbc_base);
                            }
                            return (true, err_val);
                        };
                        err_val = wrapped;
                    } else {
                        err_val = err;
                    }
                    continue;
                }
                NextTbcAction::Invoke { obj, mm } => (obj, mm),
            };
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        let pin_base = unsafe { ctx_and_arena(ctx_ptr) }.map(|(_, _, arena)| {
            arena.gc_state.next_call_is_close_mm = true;
            let base = arena.gc_state.c_temp_args.len();
            arena.gc_state.c_temp_args.push(err_val);
            arena.gc_state.c_temp_args.push(obj);
            base
        });
        // Per PUC-Rio Lua 5.4 (`ldo.c:689`, `locals.lua:964-981`), `<close>` metamethods invoked
        // during `pcall`/`xpcall` unwinding remain yieldable when running inside a yieldable
        // coroutine (`coroutine.close` already runs outside the target coroutine's fiber).
        let _ = invoke_metamethod(ctx_ptr, mm, &[obj, err_val]);
        // SAFETY: `ctx_ptr` remains valid after `__close` invocation returns.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return (had_err, err_val);
        };
        if let Some(base) = pin_base {
            if let Some(&pinned_err) = arena.gc_state.c_temp_args.get(base) {
                err_val = pinned_err;
            }
            arena.gc_state.c_temp_args.truncate(base);
        }
        arena.gc_state.next_call_is_close_mm = false;
        if ctx.status == JIT_STATUS_TIMEOUT {
            arena.tbc_stack.truncate(tbc_base);
            return (true, err_val);
        }
        if ctx.status == JIT_STATUS_RUNTIME_ERROR {
            ctx.status = 0;
            ctx.error_code = 0;
            arena.oom_raised = false;
            let caught = take_caught_error_val(arena, b"error in __close");
            had_err = true;
            ctx.sync_arena_descriptors(arena);
            if let Some(msgh) = msgh_opt {
                let Some(wrapped) =
                    super::super::utf8_lib::invoke_xpcall_msgh_once(ctx_ptr, msgh, caught, None)
                else {
                    // SAFETY: `ctx_ptr` remains valid after `msgh` timeout.
                    if let Some((_, _, a)) = unsafe { ctx_and_arena(ctx_ptr) } {
                        a.tbc_stack.truncate(tbc_base);
                    }
                    return (true, err_val);
                };
                err_val = wrapped;
            } else {
                err_val = caught;
            }
        }
    }
}

/// Save active `(multi_rets_dirty, first_val, multi_rets)` onto `arena.saved_ret_frames`
/// before running `<close>` handlers on `return` (`__cit.save_rets(first_val)`).
pub(crate) fn eval_save_rets(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    args: &[u64],
) -> u64 {
    let first = args.first().copied().unwrap_or(DYN_NIL);
    let dirty = ctx.multi_rets_dirty;
    let extra = if dirty == MULTI_RET_MANY {
        core::mem::take(&mut arena.multi_rets)
    } else {
        arena.multi_rets.clear();
        Vec::new()
    };
    ctx.multi_rets_dirty = MULTI_RET_ONE;
    let extra_bytes = extra.len().saturating_mul(core::mem::size_of::<u64>());
    if arena.saved_ret_frames.len() >= arena.max_arena_items()
        || !arena.charge_total_bytes(extra_bytes)
    {
        return raise_dynamic_error(ctx, arena, "not enough memory");
    }
    arena.saved_ret_frames.push(SavedRetFrame { dirty, first, extra });
    DYN_NIL
}

/// Restore the top [`SavedRetFrame`] from `arena.saved_ret_frames` right before returning
/// (`__cit.restore_rets()`).
pub(crate) fn eval_restore_rets(ctx: &mut JitMutatorContext, arena: &mut GeneralHostArena) -> u64 {
    let Some(frame) = arena.saved_ret_frames.pop() else {
        arena.multi_rets.clear();
        ctx.multi_rets_dirty = MULTI_RET_ZERO;
        return DYN_NIL;
    };
    arena.release_total_bytes(frame.extra.len().saturating_mul(core::mem::size_of::<u64>()));
    arena.multi_rets = frame.extra;
    ctx.multi_rets_dirty = frame.dirty;
    frame.first
}
