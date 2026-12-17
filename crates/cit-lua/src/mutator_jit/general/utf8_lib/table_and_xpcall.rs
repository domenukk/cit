//! `table.{pack, move}`, `xpcall`, `pairs`/`ipairs`, and vararg/multiret table helpers.

use super::super::metatables::get_metamethod;
use super::super::runtime::{
    coerce_to_int, ctx_and_arena, jit_gen_call, jit_gen_table_get, jit_gen_table_set, pop_c_frame,
    push_c_frame, raise_dynamic_error, take_caught_error_val, update_ctx_table_cache,
};
use super::super::runtime_builtins::GeneralBuiltin;
use super::super::{
    decode_tag, make_tagged, GeneralHostArena, JitTableKey, DYN_FALSE, DYN_NIL, DYN_TRUE,
    FRAME_TAG_BUILTIN_BIT, KIND_CLOSURE, KIND_TABLE, MULTI_RET_MANY, MULTI_RET_ONE, MULTI_RET_ZERO,
};
use crate::jit::mutator_jit::{JitMutatorContext, JIT_STATUS_RUNTIME_ERROR, JIT_STATUS_TIMEOUT};

/// Evaluate `table.pack(...)`.
pub(crate) fn eval_table_pack(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    args: &[u64],
) -> u64 {
    let array_bytes = args.len().saturating_mul(core::mem::size_of::<u64>());
    if !arena.charge_total_bytes(array_bytes) {
        return raise_dynamic_error(ctx, arena, "not enough memory");
    }
    let (tid, tagged) = arena.alloc_table();
    if tagged == DYN_NIL {
        arena.release_total_bytes(array_bytes);
        return DYN_NIL;
    }
    let n_str_val = arena.alloc_bytes(b"n");
    let n_str_id = decode_tag(n_str_val).map_or(0, |(_, id)| id);
    let n_val = arena.alloc_int(args.len() as i64);
    if let Some(tbl) = arena.tables.get_mut(tid as usize) {
        tbl.array.extend_from_slice(args);
    }
    arena.recompute_table_dense_len(tid);
    arena.table_map_set(tid, JitTableKey::Str(n_str_id), n_val);
    arena.sync_table_header(tid);
    ctx.sync_arena_descriptors(arena);
    update_ctx_table_cache(ctx, arena, tid);
    tagged
}

fn validate_table_move_args(
    ctx_ptr: *mut JitMutatorContext,
    args: &[u64],
) -> Option<(u64, i64, i64, i64, u64)> {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let (ctx, _, arena) = (unsafe { ctx_and_arena(ctx_ptr) })?;
    let Some(f) = args.get(1).and_then(|&v| coerce_to_int(arena, v)) else {
        let _ = raise_dynamic_error(
            ctx,
            arena,
            "bad argument #2 to 'move' (number has no integer representation)",
        );
        return None;
    };
    let Some(e) = args.get(2).and_then(|&v| coerce_to_int(arena, v)) else {
        let _ = raise_dynamic_error(
            ctx,
            arena,
            "bad argument #3 to 'move' (number has no integer representation)",
        );
        return None;
    };
    let Some(t) = args.get(3).and_then(|&v| coerce_to_int(arena, v)) else {
        let _ = raise_dynamic_error(
            ctx,
            arena,
            "bad argument #4 to 'move' (number has no integer representation)",
        );
        return None;
    };
    let a1 = super::super::runtime_builtins::table_meta::validate_table_like_arg_at(
        ctx,
        arena,
        args,
        0,
        "move",
        super::super::runtime_builtins::table_meta::TAB_R,
    )?;
    let a2 = match args.get(4).copied().filter(|&v| v != DYN_NIL) {
        None => super::super::runtime_builtins::table_meta::validate_table_like_arg_at(
            ctx,
            arena,
            args,
            0,
            "move",
            super::super::runtime_builtins::table_meta::TAB_W,
        )?,
        Some(_) => super::super::runtime_builtins::table_meta::validate_table_like_arg_at(
            ctx,
            arena,
            args,
            4,
            "move",
            super::super::runtime_builtins::table_meta::TAB_W,
        )?,
    };
    Some((a1, f, e, t, a2))
}

/// Evaluate `table.move(a1, f, e, t [, a2])` with ISO Lua 5.4 bounds, overlap, and metamethod parity.
pub(crate) fn eval_table_move(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    let Some((a1, f, e, t, a2)) = validate_table_move_args(ctx_ptr, args) else {
        return DYN_NIL;
    };
    if e >= f {
        let span_u = i128::from(e) - i128::from(f);
        if span_u >= i128::from(i64::MAX) {
            // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
            if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
                return raise_dynamic_error(ctx, arena, "too many elements to move");
            }
            return DYN_NIL;
        }
        if i128::from(t) + span_u > i128::from(i64::MAX) {
            // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
            if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
                return raise_dynamic_error(
                    ctx,
                    arena,
                    "bad argument #4 to 'move' (destination wrap around)",
                );
            }
            return DYN_NIL;
        }
        let max_off = span_u as u64;
        super::super::coroutines::adjust_running_coro_non_yieldable(ctx_ptr, 1);
        let eq_res =
            a1 == a2 || super::super::metatables::try_eq_metamethod(ctx_ptr, a1, a2) == Some(true);
        super::super::coroutines::adjust_running_coro_non_yieldable(ctx_ptr, -1);
        let same_tbl = eq_res;
        // SAFETY: `ctx_ptr` remains valid after optional `__eq` metamethod check.
        if unsafe { ctx_and_arena(ctx_ptr) }.is_some_and(|(ctx, _, _)| ctx.status != 0) {
            return DYN_NIL;
        }
        let move_backward = same_tbl && t > f && t <= e;
        let mut step = 0u64;
        loop {
            let off = (if move_backward { max_off - step } else { step }) as i64;
            let (src_k, dst_k) = {
                // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
                let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
                    return a2;
                };
                if ctx.status != 0 {
                    return DYN_NIL;
                }
                ctx.fuel -= 1;
                if ctx.fuel <= 0 {
                    ctx.status = JIT_STATUS_TIMEOUT;
                    return DYN_NIL;
                }
                (arena.alloc_int(f.wrapping_add(off)), arena.alloc_int(t.wrapping_add(off)))
            };
            let _key_pin =
                super::super::runtime_builtins::TempArgsPinGuard::pin(ctx_ptr, &[src_k, dst_k]);
            super::super::coroutines::adjust_running_coro_non_yieldable(ctx_ptr, 1);
            let v = jit_gen_table_get(ctx_ptr, a1, src_k);
            super::super::coroutines::adjust_running_coro_non_yieldable(ctx_ptr, -1);
            // SAFETY: `ctx_ptr` remains valid across `jit_gen_table_get` on the same JIT frame.
            if unsafe { ctx_and_arena(ctx_ptr) }.is_some_and(|(ctx, _, _)| ctx.status != 0) {
                return DYN_NIL;
            }
            let _val_pin = super::super::runtime_builtins::TempArgsPinGuard::pin(ctx_ptr, &[v]);
            super::super::coroutines::adjust_running_coro_non_yieldable(ctx_ptr, 1);
            jit_gen_table_set(ctx_ptr, a2, dst_k, v);
            super::super::coroutines::adjust_running_coro_non_yieldable(ctx_ptr, -1);
            // SAFETY: `ctx_ptr` remains valid across `jit_gen_table_set` on the same JIT frame.
            if unsafe { ctx_and_arena(ctx_ptr) }.is_some_and(|(ctx, _, _)| ctx.status != 0) {
                return DYN_NIL;
            }
            if step == max_off {
                break;
            }
            step += 1;
        }
    }
    a2
}

/// Evaluate `xpcall(f, msgh, arg1, ...)` preserving non-string errors, unwinding `<close>`
/// variables in reverse LIFO order, and honoring `__call` on `msgh`.
pub(crate) fn exec_xpcall(ctx_ptr: *mut JitMutatorContext, nargs: u64) -> u64 {
    let (callee, msgh, call_nargs) = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_FALSE;
        };
        let n = (nargs as usize).min(arena.call_args.len());
        if n < 2 {
            let base = arena.call_args.len() - n;
            arena.call_args.truncate(base);
            ctx.multi_rets_dirty = 0;
            return raise_dynamic_error(
                ctx,
                arena,
                "bad argument #2 to 'xpcall' (function expected, got no value)",
            );
        }
        let base = arena.call_args.len() - n;
        let callee = arena.call_args[base];
        let msgh = arena.call_args[base + 1];
        if !matches!(decode_tag(msgh), Some((KIND_CLOSURE, _))) {
            arena.call_args.truncate(base);
            ctx.multi_rets_dirty = 0;
            let got = super::super::runtime::dyn_val_type_name(arena, msgh);
            return raise_dynamic_error(
                ctx,
                arena,
                format!("bad argument #2 to 'xpcall' (function expected, got {got})"),
            );
        }
        let new_len = arena.call_args.len() - 2;
        arena.call_args.copy_within(base + 2.., base);
        arena.call_args.truncate(new_len);
        (callee, msgh, (n - 2) as u64)
    };
    let _pin_guard =
        super::super::runtime_builtins::TempArgsPinGuard::pin(ctx_ptr, &[callee, msgh]);
    let (tbc_base, ret_base, temp_root_base, prev_line, pushed_frame) = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_FALSE;
        };
        let (sl, pf) =
            push_c_frame(ctx, arena, FRAME_TAG_BUILTIN_BIT | (GeneralBuiltin::Xpcall as u32));
        (
            arena.tbc_stack.len(),
            arena.saved_ret_frames.len(),
            arena.gc_state.c_temp_args.len(),
            sl,
            pf,
        )
    };
    let res = jit_gen_call(ctx_ptr, callee, call_nargs);
    let err_info = {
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
            let ev = take_caught_error_val(arena, b"xpcall runtime error");
            let frames = core::mem::take(&mut arena.error_call_frames);
            ctx.sync_arena_descriptors(arena);
            Some((ev, frames))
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
    let Some((err_val, saved_frames)) = err_info else {
        return DYN_TRUE;
    };
    finish_xpcall_error(ctx_ptr, msgh, err_val, saved_frames, tbc_base, prev_line, pushed_frame)
}

pub(crate) fn invoke_xpcall_msgh_once(
    ctx_ptr: *mut JitMutatorContext,
    msgh: u64,
    err_in: u64,
    frames_opt: Option<Vec<super::super::ResolvedFrame>>,
) -> Option<u64> {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
        if ctx.status == JIT_STATUS_TIMEOUT {
            return None;
        }
        if let Some(frames) = frames_opt {
            if arena.error_call_frames.is_empty() {
                arena.error_call_frames = frames;
            }
        }
        arena.call_args.push(err_in);
    }
    super::super::coroutines::adjust_running_coro_non_yieldable(ctx_ptr, 1);
    let h_res = jit_gen_call(ctx_ptr, msgh, 1);
    super::super::coroutines::adjust_running_coro_non_yieldable(ctx_ptr, -1);
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let (ctx, _, arena) = unsafe { ctx_and_arena(ctx_ptr) }?;
    arena.error_call_frames.clear();
    ctx.check_arena_oom(arena);
    if ctx.status == JIT_STATUS_RUNTIME_ERROR {
        ctx.status = 0;
        ctx.error_code = 0;
        arena.oom_raised = false;
        arena.dynamic_error.clear();
        arena.dynamic_error_val = None;
        Some(arena.alloc_bytes(b"error in error handling"))
    } else if ctx.status == JIT_STATUS_TIMEOUT {
        None
    } else {
        Some(h_res)
    }
}

fn finish_xpcall_error(
    ctx_ptr: *mut JitMutatorContext,
    msgh: u64,
    err_val: u64,
    saved_frames: Vec<super::super::ResolvedFrame>,
    tbc_base: usize,
    prev_line: u32,
    pushed_frame: bool,
) -> u64 {
    let Some(mut handled_err) = invoke_xpcall_msgh_once(ctx_ptr, msgh, err_val, Some(saved_frames))
    else {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
            arena.tbc_stack.truncate(tbc_base);
            pop_c_frame(ctx, arena, prev_line, pushed_frame);
            ctx.multi_rets_dirty = 0;
        }
        return DYN_FALSE;
    };
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let has_tbc = unsafe { ctx_and_arena(ctx_ptr) }
        .is_some_and(|(_, _, arena)| arena.tbc_stack.len() > tbc_base);
    if has_tbc {
        let (_had_err, final_handled) = super::super::metatables::unwind_tbc_stack_with_msgh(
            ctx_ptr,
            tbc_base,
            handled_err,
            false,
            Some(msgh),
        );
        // SAFETY: `ctx_ptr` remains valid after TBC unwinding.
        let timed_out = unsafe { ctx_and_arena(ctx_ptr) }
            .is_some_and(|(c, _, _)| c.status == JIT_STATUS_TIMEOUT);
        if timed_out {
            // SAFETY: `ctx_ptr` remains valid after TBC timeout.
            if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
                pop_c_frame(ctx, arena, prev_line, pushed_frame);
                ctx.multi_rets_dirty = 0;
            }
            return DYN_FALSE;
        }
        handled_err = final_handled;
    }
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
        pop_c_frame(ctx, arena, prev_line, pushed_frame);
        arena.error_call_frames.clear();
        if ctx.status == JIT_STATUS_TIMEOUT {
            ctx.multi_rets_dirty = 0;
            return DYN_FALSE;
        }
        arena.multi_rets.clear();
        arena.multi_rets.push(handled_err);
        ctx.multi_rets_dirty = 1;
        ctx.sync_arena_descriptors(arena);
    }
    DYN_FALSE
}

/// Evaluate `pairs(t)` when called as a first-class expression, honoring `__pairs`.
pub(crate) fn eval_pairs_builtin(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    let Some(&t_val) = args.first() else {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
            return raise_dynamic_error(ctx, arena, "bad argument #1 to 'pairs' (value expected)");
        }
        return DYN_NIL;
    };
    let mm_opt = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        let Some((_, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        get_metamethod(arena, t_val, b"__pairs")
    };
    if let Some(mm) = mm_opt {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        if let Some((_, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
            arena.call_args.push(t_val);
        }
        let first = jit_gen_call(ctx_ptr, mm, 1);
        // SAFETY: `ctx_ptr` remains valid after `__pairs` call; adjust to 3 values per PUC-Rio Lua 5.4.8 `luaB_pairs`.
        if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
            if ctx.status == 0 {
                if ctx.multi_rets_dirty == MULTI_RET_ZERO {
                    arena.multi_rets.clear();
                    arena.multi_rets.extend_from_slice(&[DYN_NIL, DYN_NIL]);
                } else {
                    arena.multi_rets.truncate(2);
                    while arena.multi_rets.len() < 2 {
                        arena.multi_rets.push(DYN_NIL);
                    }
                }
                ctx.multi_rets_dirty = MULTI_RET_MANY;
                return first;
            }
        }
        return first;
    }
    // Stateless `(next, arg1, nil)` matching PUC-Rio Lua 5.4 `luaB_pairs` (`luaL_checkany(L, 1)`).
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
        arena.multi_rets.clear();
        arena.multi_rets.push(t_val);
        arena.multi_rets.push(DYN_NIL);
        ctx.multi_rets_dirty = MULTI_RET_MANY;
    }
    make_tagged(
        KIND_CLOSURE,
        super::super::fast_types::BUILTIN_CLOSURE_BIT | (GeneralBuiltin::Next as u32),
    )
}

/// Evaluate `ipairs(t)` when called as a first-class expression.
pub(crate) fn eval_ipairs_builtin(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    let Some(&t_val) = args.first() else {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
            return raise_dynamic_error(ctx, arena, "bad argument #1 to 'ipairs' (value expected)");
        }
        return DYN_NIL;
    };
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
        arena.multi_rets.clear();
        arena.multi_rets.push(t_val);
        let zero = arena.alloc_int(0);
        arena.multi_rets.push(zero);
        ctx.multi_rets_dirty = 1;
    }
    make_tagged(
        KIND_CLOSURE,
        super::super::fast_types::BUILTIN_CLOSURE_BIT
            | (super::super::runtime_builtins::GeneralBuiltin::IpairsAux as u32),
    )
}

/// Stateless Lua 5.4 §6.1 `ipairs` iterator helper (`i = i + 1` wrapping modulo `2^64`).
pub(crate) fn eval_ipairs_aux(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    let (t_val, next_i_val) = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        let Some(&tv) = args.first() else {
            return raise_dynamic_error(
                ctx,
                arena,
                "bad argument #1 to 'ipairsaux' (value expected)",
            );
        };
        let Some(cur_i) = args.get(1).copied().and_then(|v| coerce_to_int(arena, v)) else {
            return raise_dynamic_error(
                ctx,
                arena,
                "bad argument #2 to 'ipairsaux' (number expected)",
            );
        };
        let next_i = cur_i.wrapping_add(1);
        (tv, arena.alloc_int(next_i))
    };
    let val = jit_gen_table_get(ctx_ptr, t_val, next_i_val);
    // SAFETY: `ctx_ptr` remains valid after `jit_gen_table_get`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    if ctx.status != 0 || val == DYN_NIL {
        arena.multi_rets.clear();
        ctx.multi_rets_dirty = super::super::MULTI_RET_ONE;
        return DYN_NIL;
    }
    arena.multi_rets.clear();
    arena.multi_rets.push(val);
    ctx.multi_rets_dirty = MULTI_RET_MANY;
    next_i_val
}

/// Append all varargs from the current frame onto table `tbl` starting at 1-based index `start_idx`.
pub(crate) extern "C" fn jit_gen_table_append_varargs(
    ctx_ptr: *mut JitMutatorContext,
    tbl: u64,
    start_idx_1based: u64,
    num_fixed_params: u64,
) {
    let vals: Vec<u64> = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        let Some((_, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return;
        };
        let Some(&(base, len)) = arena.vararg_stack.last() else {
            return;
        };
        let start = num_fixed_params as usize;
        if start >= len {
            return;
        }
        arena.call_args[base + start..base + len].to_vec()
    };
    for (off, v) in vals.into_iter().enumerate() {
        let k = super::super::runtime::jit_gen_box_int(
            ctx_ptr,
            (start_idx_1based as i64).wrapping_add(off as i64),
        );
        jit_gen_table_set(ctx_ptr, tbl, k, v);
    }
}

/// Append `first_val` plus live values in `arena.multi_rets` onto `tbl` starting at `start_idx`.
pub(crate) extern "C" fn jit_gen_table_append_multirets(
    ctx_ptr: *mut JitMutatorContext,
    tbl: u64,
    start_idx_1based: u64,
    first_val: u64,
) {
    let (is_zero, extras): (bool, Vec<u64>) = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return;
        };
        let state = ctx.multi_rets_dirty;
        ctx.multi_rets_dirty = MULTI_RET_ONE;
        match state {
            MULTI_RET_ZERO => {
                arena.multi_rets.clear();
                (true, Vec::new())
            }
            MULTI_RET_MANY => (false, core::mem::take(&mut arena.multi_rets)),
            _ => {
                arena.multi_rets.clear();
                (false, Vec::new())
            }
        }
    };
    if is_zero {
        return;
    }
    let k0 = super::super::runtime::jit_gen_box_int(ctx_ptr, start_idx_1based as i64);
    jit_gen_table_set(ctx_ptr, tbl, k0, first_val);
    for (off, v) in extras.into_iter().enumerate() {
        let k = super::super::runtime::jit_gen_box_int(
            ctx_ptr,
            (start_idx_1based as i64).wrapping_add((off + 1) as i64),
        );
        jit_gen_table_set(ctx_ptr, tbl, k, v);
    }
}

/// Push all varargs of the current frame onto `arena.call_args`, returning the count pushed.
pub(crate) extern "C" fn jit_gen_push_varargs(
    ctx_ptr: *mut JitMutatorContext,
    num_fixed_params: u64,
) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((_, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return 0;
    };
    let Some(&(base, len)) = arena.vararg_stack.last() else {
        return 0;
    };
    let start = num_fixed_params as usize;
    if start >= len {
        return 0;
    }
    let count = len - start;
    for k in start..len {
        let v = arena.call_args[base + k];
        arena.call_args.push(v);
    }
    count as u64
}

/// Push `first_val` and live values in `arena.multi_rets` onto `arena.call_args`.
pub(crate) extern "C" fn jit_gen_push_multirets(
    ctx_ptr: *mut JitMutatorContext,
    first_val: u64,
) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return 0;
    };
    let state = ctx.multi_rets_dirty;
    ctx.multi_rets_dirty = MULTI_RET_ONE;
    match state {
        MULTI_RET_ZERO => {
            arena.multi_rets.clear();
            0
        }
        MULTI_RET_MANY => {
            arena.call_args.push(first_val);
            let count = 1 + arena.multi_rets.len();
            arena.call_args.extend_from_slice(&arena.multi_rets);
            arena.multi_rets.clear();
            count as u64
        }
        _ => {
            arena.call_args.push(first_val);
            1
        }
    }
}

/// If a `:method` call in `STRING_METHODS` is invoked on a user `KIND_TABLE` (not `buf`),
/// check if that table has a callable field for `builtin_id` and dispatch it.
pub(crate) fn try_table_string_method_override(
    ctx_ptr: *mut JitMutatorContext,
    builtin_id: u64,
    args: &[u64],
) -> Option<u64> {
    use super::super::runtime_builtins::GeneralBuiltin;
    let mname: &[u8] = match builtin_id {
        x if x == GeneralBuiltin::StringLen as u64 => b"len",
        x if x == GeneralBuiltin::StringByte as u64 => b"byte",
        x if x == GeneralBuiltin::StringSub as u64 => b"sub",
        x if x == GeneralBuiltin::StringRep as u64 => b"rep",
        x if x == GeneralBuiltin::StringReverse as u64 => b"reverse",
        x if x == GeneralBuiltin::StringUpper as u64 => b"upper",
        x if x == GeneralBuiltin::StringLower as u64 => b"lower",
        x if x == GeneralBuiltin::StringFormat as u64 => b"format",
        x if x == GeneralBuiltin::StringFind as u64 => b"find",
        x if x == GeneralBuiltin::StringGsub as u64 => b"gsub",
        x if x == GeneralBuiltin::StringMatch as u64 => b"match",
        x if x == GeneralBuiltin::StringGmatch as u64 => b"gmatch",
        x if x == GeneralBuiltin::StringChar as u64 => b"char",
        x if x == GeneralBuiltin::StringDump as u64 => b"dump",
        x if x == GeneralBuiltin::StringPack as u64 => b"pack",
        x if x == GeneralBuiltin::StringPacksize as u64 => b"packsize",
        x if x == GeneralBuiltin::StringUnpack as u64 => b"unpack",
        _ => return None,
    };
    let (saved_diag, fn_val) = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        let (ctx, _, arena) = unsafe { ctx_and_arena(ctx_ptr) }?;
        let sd = ctx.diag_hint;
        let key = arena.alloc_bytes(mname);
        ctx.sync_arena_descriptors(arena);
        (sd, jit_gen_table_get(ctx_ptr, args[0], key))
    };
    let self_builtin = super::super::make_tagged(
        super::super::KIND_CLOSURE,
        super::super::fast_types::BUILTIN_CLOSURE_BIT | (builtin_id as u32),
    );
    if fn_val == DYN_NIL || fn_val == self_builtin {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        if let Some(ctx) = unsafe { ctx_ptr.as_mut() } {
            ctx.diag_hint = saved_diag;
        }
        return None;
    }
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
        ctx.diag_hint = saved_diag;
        ctx.sync_arena_descriptors(arena);
        arena.call_args.extend_from_slice(args);
    }
    Some(jit_gen_call(ctx_ptr, fn_val, args.len() as u64))
}

/// Evaluate Lua 5.4 §6.1 `select(index, ...)`.
pub(crate) fn eval_select_builtin(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    args: &[u64],
) -> u64 {
    let first = args.first().copied().unwrap_or(DYN_NIL);
    if arena.get_bytes(first).is_some_and(|s| s.first() == Some(&b'#')) {
        return arena.alloc_int(args.len().saturating_sub(1) as i64);
    }
    let Some(idx) = coerce_to_int(arena, first) else {
        return raise_dynamic_error(ctx, arena, "bad argument #1 to 'select' (number expected)");
    };
    let rest = &args[1..];
    let eff = if idx < 0 { (rest.len() as i64) + idx + 1 } else { idx };
    if eff < 1 {
        return raise_dynamic_error(ctx, arena, "bad argument #1 to 'select' (index out of range)");
    }
    let Some(seq) = crate::lua::seq_index::LuaSeqIndex::from_1based(eff) else {
        ctx.multi_rets_dirty = MULTI_RET_ZERO;
        return DYN_NIL;
    };
    let start = seq.zero_based();
    if start >= rest.len() {
        ctx.multi_rets_dirty = MULTI_RET_ZERO;
        return DYN_NIL;
    }
    for &extra in &rest[(start + 1)..] {
        arena.multi_rets.push(extra);
    }
    rest[start]
}

/// Evaluate Lua 5.4 §6.1 `next(table [, index])` honoring array high-water marks and soft tombstones.
pub(crate) fn eval_next_builtin(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    args: &[u64],
) -> u64 {
    use super::super::runtime::{dyn_val_type_name, table_key_to_val, val_to_table_key};
    let tbl_val = args.first().copied().unwrap_or(DYN_NIL);
    let prev_key = args.get(1).copied().unwrap_or(DYN_NIL);
    let Some((KIND_TABLE, tid)) = decode_tag(tbl_val) else {
        let msg = format!(
            "bad argument #1 to 'next' (table expected, got {})",
            dyn_val_type_name(arena, tbl_val)
        );
        return raise_dynamic_error(ctx, arena, msg);
    };
    if (tid as usize) >= arena.tables_len {
        return DYN_NIL;
    }
    let first_live_map = |tbl: &super::super::JitTable, start: usize| {
        tbl.map.get(start..).and_then(|slice| {
            slice
                .iter()
                .find(|e| e.val != DYN_NIL && e.key != super::super::TOMBSTONE_KEY)
                .map(|e| (Err(arena.decode_map_key(e.key)), e.val))
        })
    };
    let next_pair: Option<(Result<i64, JitTableKey>, u64)> = if prev_key == DYN_NIL {
        let tbl = &arena.tables[tid as usize];
        tbl.array
            .iter()
            .enumerate()
            .find(|&(_, &v)| v != DYN_NIL)
            .map(|(i, &v)| (Ok((i + 1) as i64), v))
            .or_else(|| first_live_map(tbl, 0))
    } else {
        let Some(tk) = val_to_table_key(arena, prev_key) else {
            return raise_dynamic_error(ctx, arena, "invalid key to 'next'");
        };
        let valid_arr_len =
            (arena.table_dense_len(tid).max(arena.tables[tid as usize].array_high_water) as usize)
                .min(arena.tables[tid as usize].array.len());
        let tbl = &arena.tables[tid as usize];
        if let JitTableKey::Int(idx) = tk {
            if let Some(start) = crate::lua::seq_index::LuaSeqIndex::from_1based(idx)
                .filter(|s| {
                    let u = s.zero_based();
                    u < tbl.array.len() && (u < valid_arr_len || tbl.array[u] != DYN_NIL)
                })
                .and_then(|s| s.one_based_usize())
            {
                tbl.array[start..]
                    .iter()
                    .enumerate()
                    .find(|&(_, &v)| v != DYN_NIL)
                    .map(|(off, &v)| (Ok((start + off + 1) as i64), v))
                    .or_else(|| first_live_map(tbl, 0))
            } else {
                let Some(pos) = arena.table_map_find_pos(tid, tk) else {
                    return raise_dynamic_error(ctx, arena, "invalid key to 'next'");
                };
                first_live_map(tbl, pos + 1)
            }
        } else {
            let Some(pos) = arena.table_map_find_pos(tid, tk) else {
                return raise_dynamic_error(ctx, arena, "invalid key to 'next'");
            };
            first_live_map(tbl, pos + 1)
        }
    };
    let Some((key_or_idx, val)) = next_pair else {
        return DYN_NIL;
    };
    arena.multi_rets.push(val);
    match key_or_idx {
        Ok(idx) => arena.alloc_int(idx),
        Err(k) => table_key_to_val(arena, &k),
    }
}
