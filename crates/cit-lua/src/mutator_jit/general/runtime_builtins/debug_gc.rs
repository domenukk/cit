//! Safe Lua 5.4 `warn`, `collectgarbage`, `__gc` finalizer execution, and safe `debug.*`
//! (`getmetatable`, `setmetatable`, `traceback`, `getinfo`) runtime helpers.

use super::super::fast_types::{BUILTIN_CLOSURE_BIT, HOST_CLOSURE_BIT, TBL_FLAG_READONLY};
use super::super::metatables::{
    ensure_string_metatable, get_metamethod, get_metatable_id, invoke_metamethod,
    maybe_register_finalizable_table, raw_table_get_by_bytes,
};
use super::super::runtime::{
    coerce_to_int, ctx_and_arena, dyn_val_type_name, format_dyn_val_bytes, is_string_or_number,
    raise_dynamic_error,
};
use super::super::vm_meta::{GcMode, FRAME_TAG_MAIN_CHUNK};
use super::super::{
    decode_dyn, decode_tag, make_tagged, DecodedDynVal, GeneralHostArena, DYN_FALSE, DYN_NIL,
    DYN_TRUE, KIND_BOOL, KIND_CLOSURE, KIND_NIL, KIND_STR, KIND_TABLE, KIND_THREAD, KIND_USERDATA,
    MULTI_RET_ZERO,
};
use super::table_meta::{check_string_arg, opt_integer_arg};
use crate::jit::mutator_jit::JitMutatorContext;
use crate::lua::host::LuaHostRegistry;
use crate::lua::vm::gc::collect_garbage_in_place_ctx;

/// Deliver a Lua 5.4 warning string to the host warning sink when warnings are enabled.
pub(crate) fn emit_lua_warning(ctx_ptr: *mut JitMutatorContext, msg: &str) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this invocation.
    let sink_opt = unsafe { ctx_and_arena(ctx_ptr) }.and_then(|(_, host, arena)| {
        if !arena.gc_state.warnings_enabled {
            return None;
        }
        host.host_registry.and_then(LuaHostRegistry::warn_sink).cloned()
    });
    if let Some(sink) = sink_opt {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| sink(msg)));
    }
}

/// Evaluate ISO Lua 5.4 §6.1 `warn(msg1, ...)` with `@on` / `@off` control messages.
pub(crate) fn eval_warn_builtin(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    let msg_opt = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this invocation.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        if args.is_empty() {
            return raise_dynamic_error(
                ctx,
                arena,
                "bad argument #1 to 'warn' (string expected, got no value)",
            );
        }
        let max_warn_bytes = arena.max_str_bytes();
        let mut combined = Vec::new();
        for (idx, &arg) in args.iter().enumerate() {
            if !is_string_or_number(arena, arg) {
                let arg_no = idx + 1;
                let got = dyn_val_type_name(arena, arg);
                return raise_dynamic_error(
                    ctx,
                    arena,
                    format!("bad argument #{arg_no} to 'warn' (string expected, got {got})"),
                );
            }
            let piece = format_dyn_val_bytes(arena, arg);
            if combined.len().saturating_add(piece.len()) > max_warn_bytes {
                return raise_dynamic_error(ctx, arena, "not enough memory");
            }
            combined.extend_from_slice(&piece);
        }
        ctx.multi_rets_dirty = MULTI_RET_ZERO;
        if args.len() == 1 && combined.starts_with(b"@") {
            if combined == b"@on" {
                arena.gc_state.warnings_enabled = true;
            } else if combined == b"@off" {
                arena.gc_state.warnings_enabled = false;
            }
            None
        } else {
            Some(String::from_utf8_lossy(&combined).into_owned())
        }
    };
    if let Some(msg) = msg_opt {
        emit_lua_warning(ctx_ptr, &msg);
    }
    DYN_NIL
}

/// Execute `__gc` finalizers for a reverse-ordered batch of resurrected objects.
///
/// Errors thrown inside `__gc` are converted into Lua warnings (`"error in __gc metamethod (...)"`)
/// without aborting remaining finalizers or corrupting caller error state.
pub(crate) fn run_finalizers_in_vm(ctx_ptr: *mut JitMutatorContext, to_finalize: Vec<u64>) {
    if to_finalize.is_empty() {
        return;
    }
    let saved = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return;
        };
        if arena.gc_state.in_finalizer {
            // Re-queue in original registration order for the outer GC cycle.
            for &obj in to_finalize.iter().rev() {
                arena.finalizable_objs.push(obj);
            }
            return;
        }
        arena.gc_state.in_finalizer = true;
        let s = (
            ctx.status,
            ctx.error_code,
            ctx.multi_rets_dirty,
            core::mem::take(&mut arena.dynamic_error),
            arena.dynamic_error_val.take(),
            core::mem::take(&mut arena.multi_rets),
        );
        ctx.status = 0;
        ctx.error_code = 0;
        ctx.multi_rets_dirty = 0;
        s
    };
    super::super::coroutines::adjust_running_coro_non_yieldable(ctx_ptr, 1);

    let mut timed_out = false;
    for obj in to_finalize {
        let mm_opt = {
            // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
            let Some((_, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
                break;
            };
            let mm = get_metamethod(arena, obj, b"__gc");
            if mm.is_some() {
                arena.gc_state.pending_mm_name = Some("__gc");
            }
            mm
        };
        let Some(mm) = mm_opt else {
            continue;
        };
        let _ = invoke_metamethod(ctx_ptr, mm, &[obj]);
        let err_warn = {
            // SAFETY: `ctx_ptr` remains valid after finalizer call.
            let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
                break;
            };
            if ctx.status == crate::jit::mutator_jit::JIT_STATUS_TIMEOUT {
                timed_out = true;
                arena.multi_rets.clear();
                ctx.multi_rets_dirty = 0;
                break;
            }
            let w = if ctx.status != 0 {
                let detail = if !arena.dynamic_error.is_empty() {
                    arena.dynamic_error.clone()
                } else {
                    String::from("runtime error")
                };
                ctx.status = 0;
                ctx.error_code = 0;
                arena.dynamic_error.clear();
                arena.dynamic_error_val = None;
                Some(format!("error in __gc metamethod ({detail})"))
            } else {
                None
            };
            arena.multi_rets.clear();
            ctx.multi_rets_dirty = 0;
            w
        };
        if let Some(warn_msg) = err_warn {
            emit_lua_warning(ctx_ptr, &warn_msg);
        }
    }

    super::super::coroutines::adjust_running_coro_non_yieldable(ctx_ptr, -1);
    // SAFETY: `ctx_ptr` remains live; restore saved caller status and return buffers.
    if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
        let (st, ec, dirty, dyn_err, dyn_val, mrets) = saved;
        ctx.status = if timed_out { crate::jit::mutator_jit::JIT_STATUS_TIMEOUT } else { st };
        ctx.error_code = if timed_out { 0 } else { ec };
        ctx.multi_rets_dirty = dirty;
        arena.dynamic_error = dyn_err;
        arena.dynamic_error_val = dyn_val;
        arena.multi_rets = mrets;
        arena.gc_state.in_finalizer = false;
        ctx.sync_arena_descriptors(arena);
    }
}

/// Estimate currently live arena memory usage in KiB for `collectgarbage("count")`.
fn estimate_arena_memory_kb(arena: &GeneralHostArena) -> f64 {
    let mut bytes = 0usize;
    for s in &arena.strings[..arena.strings_len] {
        bytes = bytes.saturating_add(s.len());
    }
    for tbl in &arena.tables[..arena.tables_len] {
        if (tbl.flags & super::super::fast_types::TBL_FLAG_SWEPT) == 0 {
            bytes = bytes
                .saturating_add(tbl.array.len().saturating_mul(8))
                .saturating_add(tbl.map.len().saturating_mul(16))
                .saturating_add(64);
        }
    }
    bytes = bytes
        .saturating_add(arena.boxed_ints.len().saturating_mul(8))
        .saturating_add(arena.closures.len().saturating_mul(32))
        .saturating_add(arena.upvalues.len().saturating_mul(8))
        .saturating_add(arena.userdata.iter().filter(|u| u.alive).count().saturating_mul(48));
    (bytes as f64) / 1024.0
}

fn eval_collectgarbage_mode_or_param(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    opt_bytes: &[u8],
    args: &[u64],
) -> u64 {
    match opt_bytes {
        b"incremental" | b"generational" => {
            let prev = arena.gc_state.mode.as_bytes();
            let new_mode = if opt_bytes == b"generational" {
                GcMode::Generational
            } else {
                GcMode::Incremental
            };
            let Some(p) =
                opt_integer_arg(ctx, arena, args, 1, arena.gc_state.pause, "collectgarbage")
            else {
                return DYN_NIL;
            };
            let Some(m) =
                opt_integer_arg(ctx, arena, args, 2, arena.gc_state.stepmul, "collectgarbage")
            else {
                return DYN_NIL;
            };
            let Some(s) =
                opt_integer_arg(ctx, arena, args, 3, arena.gc_state.stepsize, "collectgarbage")
            else {
                return DYN_NIL;
            };
            arena.gc_state.pause = p;
            arena.gc_state.stepmul = m;
            arena.gc_state.stepsize = s;
            arena.gc_state.mode = new_mode;
            arena.alloc_bytes(prev)
        }
        b"setpause" => {
            let prev = arena.gc_state.pause;
            let Some(new_v) = opt_integer_arg(ctx, arena, args, 1, prev, "collectgarbage") else {
                return DYN_NIL;
            };
            arena.gc_state.pause = new_v;
            arena.alloc_int(prev)
        }
        b"setstepmul" => {
            let prev = arena.gc_state.stepmul;
            let Some(new_v) = opt_integer_arg(ctx, arena, args, 1, prev, "collectgarbage") else {
                return DYN_NIL;
            };
            arena.gc_state.stepmul = new_v;
            arena.alloc_int(prev)
        }
        _ => {
            let opt = String::from_utf8_lossy(opt_bytes);
            raise_dynamic_error(
                ctx,
                arena,
                format!("bad argument #1 to 'collectgarbage' (invalid option '{opt}')"),
            )
        }
    }
}

#[inline]
fn update_auto_gc_watermarks(arena: &mut GeneralHostArena) {
    let total =
        arena.strings_len.saturating_add(arena.tables_len).saturating_add(arena.closures.len());
    let step = ((arena.gc_state.pause.clamp(50, 400) as usize) * 32).max(4_096);
    arena.gc_state.next_auto_gc_items = total.saturating_add(step);
    let live_kb = estimate_arena_memory_kb(arena).ceil() as usize;
    let pause_pct = arena.gc_state.pause.clamp(50, 400) as usize;
    arena.gc_state.next_auto_gc_kb = ((live_kb.saturating_mul(pause_pct)) / 100).max(live_kb + 8);
}

/// Periodic loop-backedge safepoint running automatic in-place mark-sweep GC in `Lua` VM mode
/// once cumulative arena allocations or live KiB cross configured GC watermarks.
pub(crate) extern "C" fn jit_gen_gc_safepoint(ctx_ptr: *mut JitMutatorContext) {
    let should_run = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` at a loop safepoint where
        // every live Lua value is stored in a rooted shadow frame, upvalue, table, or global.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return;
        };
        if !arena.is_vm_mode
            || !arena.gc_state.running
            || arena.gc_state.in_finalizer
            || ctx.status != 0
        {
            false
        } else {
            let total = arena
                .strings_len
                .saturating_add(arena.tables_len)
                .saturating_add(arena.closures.len());
            let cur_kb = estimate_arena_memory_kb(arena).ceil() as usize;
            total >= arena.gc_state.next_auto_gc_items || cur_kb >= arena.gc_state.next_auto_gc_kb
        }
    };
    if !should_run {
        return;
    }
    let to_fin = collect_garbage_in_place_ctx(ctx_ptr);
    // SAFETY: `ctx_ptr` remains valid after non-moving GC.
    if let Some((_, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
        update_auto_gc_watermarks(arena);
    }
    run_finalizers_in_vm(ctx_ptr, to_fin);
}

/// Evaluate ISO Lua 5.4 §6.1 `collectgarbage([opt [, ...]])`.
pub(crate) fn eval_collectgarbage_builtin(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    let opt_bytes = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        match args.first().copied() {
            None => b"collect".to_vec(),
            Some(v) if v == DYN_NIL => b"collect".to_vec(),
            Some(_) => {
                let Some(ov) = check_string_arg(ctx, arena, args, 0, "collectgarbage") else {
                    return DYN_NIL;
                };
                format_dyn_val_bytes(arena, ov)
            }
        }
    };
    if opt_bytes.as_slice() == b"collect" {
        let in_fin = {
            // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
            let Some((_, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
                return DYN_NIL;
            };
            arena.gc_state.step_accum_kb = 0;
            arena.gc_state.in_finalizer
        };
        if in_fin {
            return DYN_NIL;
        }
        let to_fin = collect_garbage_in_place_ctx(ctx_ptr);
        // SAFETY: `ctx_ptr` remains valid after non-moving GC.
        if let Some((_, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
            update_auto_gc_watermarks(arena);
        }
        run_finalizers_in_vm(ctx_ptr, to_fin);
        // SAFETY: `ctx_ptr` remains valid after finalization.
        let Some((_, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        return arena.alloc_int(0);
    }
    if opt_bytes.as_slice() == b"step" {
        return eval_collectgarbage_step(ctx_ptr, args);
    }
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    match opt_bytes.as_slice() {
        b"count" => arena.alloc_float(estimate_arena_memory_kb(arena)),
        b"stop" => {
            arena.gc_state.running = false;
            arena.alloc_int(0)
        }
        b"restart" => {
            arena.gc_state.running = true;
            let live_kb = estimate_arena_memory_kb(arena).ceil() as usize;
            arena.gc_state.next_auto_gc_kb = arena.gc_state.next_auto_gc_kb.min(live_kb.max(16));
            arena.alloc_int(0)
        }
        b"isrunning" => {
            if arena.gc_state.running {
                DYN_TRUE
            } else {
                DYN_FALSE
            }
        }
        _ => eval_collectgarbage_mode_or_param(ctx, arena, &opt_bytes, args),
    }
}

fn eval_collectgarbage_step(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    let should_collect = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        let has_explicit_siz = args.get(1).copied().is_some_and(|v| v != DYN_NIL);
        let Some(siz) = opt_integer_arg(ctx, arena, args, 1, 0, "collectgarbage") else {
            return DYN_NIL;
        };
        if arena.gc_state.in_finalizer {
            return DYN_FALSE;
        }
        let target_kb = (estimate_arena_memory_kb(arena).ceil() as usize).max(32);
        let work_kb = if !has_explicit_siz
            || arena.gc_state.mode == super::super::vm_meta::GcMode::Generational
        {
            target_kb
        } else if siz <= 0 {
            let shift = arena.gc_state.stepsize.clamp(0, 30) as u32;
            (1usize << shift).div_ceil(1024).max(1)
        } else {
            usize::try_from(siz).unwrap_or(usize::MAX).max(1)
        };
        arena.gc_state.step_accum_kb = arena.gc_state.step_accum_kb.saturating_add(work_kb);
        if arena.gc_state.step_accum_kb >= target_kb {
            arena.gc_state.step_accum_kb = 0;
            true
        } else {
            false
        }
    };
    if !should_collect {
        return DYN_FALSE;
    }
    let to_fin = collect_garbage_in_place_ctx(ctx_ptr);
    // SAFETY: `ctx_ptr` remains valid after non-moving GC.
    if let Some((_, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
        update_auto_gc_watermarks(arena);
    }
    run_finalizers_in_vm(ctx_ptr, to_fin);
    DYN_TRUE
}

/// Evaluate `debug.getmetatable(value)` ignoring `__metatable` protection for any Lua type.
pub(crate) fn eval_debug_getmetatable(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let Some(&v) = args.first() else {
        return raise_dynamic_error(
            ctx,
            arena,
            "bad argument #1 to 'getmetatable' (value expected)",
        );
    };
    let mt_id = if matches!(decode_tag(v), Some((KIND_STR, _))) {
        ensure_string_metatable(ctx, arena)
    } else {
        get_metatable_id(arena, v)
    };
    mt_id.map_or(DYN_NIL, |id| make_tagged(KIND_TABLE, id))
}

/// Evaluate `debug.setmetatable(value, table)` for tables, userdata, strings, and primitive types.
pub(crate) fn eval_debug_setmetatable(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let Some(&v) = args.first() else {
        return raise_dynamic_error(
            ctx,
            arena,
            "bad argument #1 to 'setmetatable' (value expected)",
        );
    };
    let Some(&mt_v) = args.get(1) else {
        return raise_dynamic_error(
            ctx,
            arena,
            "bad argument #2 to 'setmetatable' (nil or table expected)",
        );
    };
    let new_mt = if mt_v == DYN_NIL {
        None
    } else if let Some((KIND_TABLE, mt_id)) = decode_tag(mt_v) {
        if (mt_id as usize) >= arena.tables_len {
            return raise_dynamic_error(
                ctx,
                arena,
                "bad argument #2 to 'setmetatable' (nil or table expected)",
            );
        }
        arena.mark_table_as_metatable(mt_id);
        Some(mt_id)
    } else {
        let got = dyn_val_type_name(arena, mt_v);
        return raise_dynamic_error(
            ctx,
            arena,
            format!("bad argument #2 to 'setmetatable' (nil or table expected, got {got})"),
        );
    };
    match decode_dyn(v) {
        DecodedDynVal::Tag(KIND_TABLE, tid) => {
            if let Some(tbl) = arena.tables.get_mut(tid as usize) {
                if (tbl.flags & TBL_FLAG_READONLY) != 0 {
                    return raise_dynamic_error(ctx, arena, "attempt to modify a read-only table");
                }
                tbl.metatable = new_mt;
                arena.sync_table_header(tid);
                if let Some(mt_id) = new_mt {
                    maybe_register_finalizable_table(arena, tid, mt_id);
                }
            }
        }
        DecodedDynVal::Tag(KIND_USERDATA, uid) => {
            if (uid & super::super::fast_types::LIGHT_USERDATA_BIT) != 0 {
                arena.type_metatables[5] = new_mt;
            } else {
                let has_gc = new_mt
                    .is_some_and(|mt_id| raw_table_get_by_bytes(arena, mt_id, b"__gc") != DYN_NIL);
                let mut push_fin = false;
                if let Some(ud) = arena.userdata.get_mut(uid as usize) {
                    if ud.alive {
                        ud.metatable = new_mt;
                        if has_gc && !ud.finalizable {
                            ud.finalizable = true;
                            push_fin = true;
                        }
                    }
                }
                if push_fin {
                    arena.finalizable_objs.push(v);
                }
            }
        }
        DecodedDynVal::Tag(KIND_STR, _) => {
            arena.string_metatable_id = new_mt;
            arena.gc_state.string_metatable_explicit = true;
        }
        DecodedDynVal::Tag(KIND_NIL, _) => arena.type_metatables[0] = new_mt,
        DecodedDynVal::Tag(KIND_BOOL, _) => arena.type_metatables[1] = new_mt,
        DecodedDynVal::Int48(_) | DecodedDynVal::Float(_) => arena.type_metatables[2] = new_mt,
        DecodedDynVal::Tag(super::super::KIND_BOXED_INT, _) => arena.type_metatables[2] = new_mt,
        DecodedDynVal::Tag(KIND_CLOSURE, _) => arena.type_metatables[3] = new_mt,
        DecodedDynVal::Tag(KIND_THREAD, _) => arena.type_metatables[4] = new_mt,
        DecodedDynVal::Tag(_, _) => {}
    }
    v
}

/// Evaluate ISO Lua 5.4 §6.10 `debug.upvalueid(f, n)`, returning a unique lightuserdata token
/// identifying the `n`-th (1-based) upvalue cell of closure `f`, or `nil` if out of range.
pub(crate) fn eval_debug_upvalueid(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let f_val = args.first().copied().unwrap_or(DYN_NIL);
    let Some((KIND_CLOSURE, payload)) = decode_tag(f_val) else {
        let got = dyn_val_type_name(arena, f_val);
        return raise_dynamic_error(
            ctx,
            arena,
            format!("bad argument #1 to 'upvalueid' (function expected, got {got})"),
        );
    };
    let Some(n) = args.get(1).copied().and_then(|v| coerce_to_int(arena, v)) else {
        let got = dyn_val_type_name(arena, args.get(1).copied().unwrap_or(DYN_NIL));
        return raise_dynamic_error(
            ctx,
            arena,
            format!("bad argument #2 to 'upvalueid' (number expected, got {got})"),
        );
    };
    if n < 1 {
        return DYN_NIL;
    }
    let Ok(idx) = usize::try_from(n - 1) else {
        return DYN_NIL;
    };
    let light_bit = super::super::fast_types::LIGHT_USERDATA_BIT;
    if payload == FRAME_TAG_MAIN_CHUNK {
        return if n == 1 { make_tagged(KIND_USERDATA, light_bit | 0x2000_0000) } else { DYN_NIL };
    }
    if (payload & super::super::metatables::CLOSURE_INST_BIT) != 0 {
        let cid = (payload & !super::super::metatables::CLOSURE_INST_BIT) as usize;
        let Some(&(_, cell_id)) = arena.closures.get(cid).and_then(|c| c.upvals.get(idx)) else {
            return DYN_NIL;
        };
        return make_tagged(KIND_USERDATA, light_bit | (cell_id & 0x3FFF_FFFF));
    }
    if (payload & super::super::utf8_lib::ITER_CLOSURE_BIT) != 0 {
        let iid = payload & !super::super::utf8_lib::ITER_CLOSURE_BIT;
        if n <= 3 {
            return make_tagged(
                KIND_USERDATA,
                light_bit | 0x4000_0000 | ((iid & 0x07FF_FFFF) << 2) | (n as u32),
            );
        }
        return DYN_NIL;
    }
    if (payload & super::io_lib::IO_LINES_CLOSURE_BIT) != 0 {
        let lid = payload & !super::io_lib::IO_LINES_CLOSURE_BIT;
        if n <= 3 {
            return make_tagged(
                KIND_USERDATA,
                light_bit | 0x6000_0000 | ((lid & 0x07FF_FFFF) << 2) | (n as u32),
            );
        }
        return DYN_NIL;
    }
    let special = super::super::fast_types::BUILTIN_CLOSURE_BIT
        | super::super::fast_types::HOST_CLOSURE_BIT
        | super::super::coroutines::CORO_WRAP_BIT;
    if (payload & special) == 0 {
        let pid = payload as usize;
        if let Some(&u) = arena.proto_captured_upvals.get(pid).and_then(|v| v.get(idx)) {
            let cell_id = arena.upval_remap.get(u as usize).copied().unwrap_or(u);
            return make_tagged(KIND_USERDATA, light_bit | (cell_id & 0x3FFF_FFFF));
        }
        if idx == 0 {
            let ir_opt =
                arena.proto_debug_info.get(pid).and_then(|d| d.func_ir.as_ref()).or_else(|| {
                    let fp = *arena.sub_func_ptrs.get(pid)?;
                    ((fp & super::super::interp::INTERP_SUBFUNC_BIT) != 0)
                        .then(|| {
                            arena
                                .interp_sub_funcs
                                .get(fp & !super::super::interp::INTERP_SUBFUNC_BIT)
                        })
                        .flatten()
                });
            if let Some(ir) = ir_opt {
                if let Some(cell_id) = find_first_env_or_upval_cell(arena, &ir.stmts) {
                    return make_tagged(KIND_USERDATA, light_bit | (cell_id & 0x3FFF_FFFF));
                }
            }
        }
    }
    DYN_NIL
}

fn find_first_env_or_upval_cell(
    arena: &GeneralHostArena,
    stmts: &[super::super::GeneralStmt],
) -> Option<u32> {
    use super::super::{GeneralExpr, GeneralStmt};
    fn in_expr(arena: &GeneralHostArena, e: &GeneralExpr) -> Option<u32> {
        match e {
            GeneralExpr::Upval(u) => {
                Some(arena.upval_remap.get(*u as usize).copied().unwrap_or(*u))
            }
            GeneralExpr::GetGlobalEnv => Some(0x2000_0000),
            GeneralExpr::SingleVal(i) | GeneralExpr::Unary { expr: i, .. } => in_expr(arena, i),
            GeneralExpr::Binary { lhs, rhs, .. }
            | GeneralExpr::TableGet { table: lhs, key: rhs } => {
                in_expr(arena, lhs).or_else(|| in_expr(arena, rhs))
            }
            GeneralExpr::TableNew { array_items, map_items } => {
                array_items.iter().find_map(|x| in_expr(arena, x)).or_else(|| {
                    map_items
                        .iter()
                        .find_map(|(k, v)| in_expr(arena, k).or_else(|| in_expr(arena, v)))
                })
            }
            GeneralExpr::Call { callee, args } => {
                in_expr(arena, callee).or_else(|| args.iter().find_map(|a| in_expr(arena, a)))
            }
            GeneralExpr::BuiltinCall { args, .. } => args.iter().find_map(|a| in_expr(arena, a)),
            _ => None,
        }
    }
    for s in stmts {
        let hit = match s {
            GeneralStmt::AssignVar { expr, .. }
            | GeneralStmt::AssignBuf { expr }
            | GeneralStmt::ExprStmt(expr) => in_expr(arena, expr),
            GeneralStmt::AssignUpval { upval, .. } => {
                Some(arena.upval_remap.get(*upval as usize).copied().unwrap_or(*upval))
            }
            GeneralStmt::TableSet { table, key, val } => in_expr(arena, table)
                .or_else(|| in_expr(arena, key))
                .or_else(|| in_expr(arena, val)),
            GeneralStmt::Return(es) => es.iter().find_map(|e| in_expr(arena, e)),
            GeneralStmt::TailCall { callee, args } => {
                in_expr(arena, callee).or_else(|| args.iter().find_map(|a| in_expr(arena, a)))
            }
            GeneralStmt::If { cond, then_body, else_body } => in_expr(arena, cond)
                .or_else(|| find_first_env_or_upval_cell(arena, then_body))
                .or_else(|| find_first_env_or_upval_cell(arena, else_body)),
            GeneralStmt::While { cond, body } | GeneralStmt::RepeatUntil { body, cond } => {
                in_expr(arena, cond).or_else(|| find_first_env_or_upval_cell(arena, body))
            }
            _ => None,
        };
        if hit.is_some() {
            return hit;
        }
    }
    None
}

#[derive(Clone, Copy)]
enum UpvalJoinTarget {
    Closure(usize, usize),
    ProtoUpval(u32),
}

fn resolve_lua_closure_upval_cell(
    arena: &GeneralHostArena,
    payload: u32,
    idx: usize,
) -> Option<(u32, u32)> {
    if (payload & super::super::metatables::CLOSURE_INST_BIT) != 0 {
        let cid = (payload & !super::super::metatables::CLOSURE_INST_BIT) as usize;
        return arena
            .closures
            .get(cid)
            .and_then(|c| c.upvals.get(idx).map(|&(_, cell)| (c.proto_id, cell)));
    }
    let special = BUILTIN_CLOSURE_BIT
        | HOST_CLOSURE_BIT
        | super::super::utf8_lib::ITER_CLOSURE_BIT
        | super::super::coroutines::CORO_WRAP_BIT
        | super::io_lib::IO_LINES_CLOSURE_BIT;
    if (payload & special) != 0 {
        return None;
    }
    let pid = payload;
    let &u = arena.proto_captured_upvals.get(pid as usize).and_then(|v| v.get(idx))?;
    let cell_id = arena.upval_remap.get(u as usize).copied()?;
    Some((pid, cell_id))
}

/// Evaluate ISO Lua 5.4 §6.10 `debug.upvaluejoin(f1, n1, f2, n2)`, making the `n1`-th upvalue of
/// Lua closure `f1` refer to the same cell as the `n2`-th upvalue of Lua closure `f2`.
pub(crate) fn eval_debug_upvaluejoin(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let Some(t1) = check_lua_closure_upval_arg(ctx, arena, args, 0, 1) else {
        return DYN_NIL;
    };
    let Some(t2) = check_lua_closure_upval_arg(ctx, arena, args, 2, 3) else {
        return DYN_NIL;
    };
    let src_cell = match t2 {
        UpvalJoinTarget::Closure(c2, i2) => arena.closures[c2].upvals[i2].1,
        UpvalJoinTarget::ProtoUpval(u2) => {
            let Some(&cell) = arena.upval_remap.get(u2 as usize) else {
                return DYN_NIL;
            };
            cell
        }
    };
    match t1 {
        UpvalJoinTarget::Closure(c1, i1) => {
            arena.closures[c1].upvals[i1].1 = src_cell;
        }
        UpvalJoinTarget::ProtoUpval(u1) => {
            let idx = u1 as usize;
            if idx >= arena.upval_remap.len() {
                let start = arena.upval_remap.len() as u32;
                arena.upval_remap.extend(start..=u1);
            }
            arena.upval_remap[idx] = src_cell;
            ctx.sync_arena_descriptors(arena);
        }
    }
    DYN_NIL
}

/// Evaluate ISO Lua 5.4 §6.10 `debug.getupvalue(f, up)`, returning `(name, value)` or `nil`.
pub(crate) fn eval_debug_getupvalue(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let f_val = args.first().copied().unwrap_or(DYN_NIL);
    let Some((KIND_CLOSURE, payload)) = decode_tag(f_val) else {
        let got = dyn_val_type_name(arena, f_val);
        return raise_dynamic_error(
            ctx,
            arena,
            format!("bad argument #1 to 'getupvalue' (function expected, got {got})"),
        );
    };
    let Some(n) = args.get(1).copied().and_then(|v| coerce_to_int(arena, v)) else {
        let got = dyn_val_type_name(arena, args.get(1).copied().unwrap_or(DYN_NIL));
        return raise_dynamic_error(
            ctx,
            arena,
            format!("bad argument #2 to 'getupvalue' (number expected, got {got})"),
        );
    };
    if n < 1 {
        return DYN_NIL;
    }
    if payload == FRAME_TAG_MAIN_CHUNK {
        if n == 1 {
            let name_v = arena.alloc_bytes(b"_ENV");
            let gval = arena.global_env_table_id.map_or(DYN_NIL, |id| make_tagged(KIND_TABLE, id));
            arena.multi_rets.clear();
            arena.multi_rets.push(gval);
            ctx.multi_rets_dirty = super::super::MULTI_RET_MANY;
            return name_v;
        }
        return DYN_NIL;
    }
    if (payload & (super::super::utf8_lib::ITER_CLOSURE_BIT | super::io_lib::IO_LINES_CLOSURE_BIT))
        != 0
    {
        if n <= 3 {
            let empty = arena.alloc_bytes(b"");
            arena.multi_rets.clear();
            arena.multi_rets.push(DYN_NIL);
            ctx.multi_rets_dirty = super::super::MULTI_RET_MANY;
            return empty;
        }
        return DYN_NIL;
    }
    let Ok(idx) = usize::try_from(n - 1) else {
        return DYN_NIL;
    };
    if let Some((pid, cell_id)) = resolve_lua_closure_upval_cell(arena, payload, idx) {
        let name_bytes = arena
            .proto_debug_info
            .get(pid as usize)
            .map(|d| {
                if d.is_stripped {
                    b"(no name)".to_vec()
                } else {
                    d.upval_names.get(idx).map(|s| s.as_bytes().to_vec()).unwrap_or_default()
                }
            })
            .unwrap_or_default();
        let val = arena.upvalues.get(cell_id as usize).copied().unwrap_or(DYN_NIL);
        let name_val = arena.alloc_bytes(&name_bytes);
        arena.multi_rets.clear();
        arena.multi_rets.push(val);
        ctx.multi_rets_dirty = super::super::MULTI_RET_MANY;
        return name_val;
    }
    if (payload & super::super::metatables::CLOSURE_INST_BIT) == 0
        && n == 1
        && arena.proto_debug_info.get(payload as usize).is_some_and(|d| d.is_main)
    {
        let di_strip = arena.proto_debug_info[payload as usize].is_stripped;
        let name_v = arena.alloc_bytes(if di_strip { b"(no name)" } else { b"_ENV" });
        let gval = arena.global_env_table_id.map_or(DYN_NIL, |id| make_tagged(KIND_TABLE, id));
        arena.multi_rets.clear();
        arena.multi_rets.push(gval);
        ctx.multi_rets_dirty = super::super::MULTI_RET_MANY;
        return name_v;
    }
    DYN_NIL
}

/// Evaluate ISO Lua 5.4 §6.10 `debug.setupvalue(f, up, value)`, updating the cell and returning `name`.
pub(crate) fn eval_debug_setupvalue(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    if args.len() < 3 {
        return raise_dynamic_error(ctx, arena, "bad argument #3 to 'setupvalue' (value expected)");
    }
    let f_val = args[0];
    let Some((KIND_CLOSURE, payload)) = decode_tag(f_val) else {
        let got = dyn_val_type_name(arena, f_val);
        return raise_dynamic_error(
            ctx,
            arena,
            format!("bad argument #1 to 'setupvalue' (function expected, got {got})"),
        );
    };
    let Some(n) = coerce_to_int(arena, args[1]) else {
        let got = dyn_val_type_name(arena, args[1]);
        return raise_dynamic_error(
            ctx,
            arena,
            format!("bad argument #2 to 'setupvalue' (number expected, got {got})"),
        );
    };
    if n < 1 || payload == FRAME_TAG_MAIN_CHUNK {
        return DYN_NIL;
    }
    let Ok(idx) = usize::try_from(n - 1) else {
        return DYN_NIL;
    };
    let Some((pid, cell_id)) = resolve_lua_closure_upval_cell(arena, payload, idx) else {
        return DYN_NIL;
    };
    if let Some(slot) = arena.upvalues.get_mut(cell_id as usize) {
        *slot = args[2];
    }
    let name_bytes = arena
        .proto_debug_info
        .get(pid as usize)
        .map(|d| {
            if d.is_stripped {
                b"(no name)".to_vec()
            } else {
                d.upval_names.get(idx).map(|s| s.as_bytes().to_vec()).unwrap_or_default()
            }
        })
        .unwrap_or_default();
    arena.alloc_bytes(&name_bytes)
}

fn check_lua_closure_upval_arg(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    args: &[u64],
    f_pos: usize,
    n_pos: usize,
) -> Option<UpvalJoinTarget> {
    let f_val = args.get(f_pos).copied().unwrap_or(DYN_NIL);
    let arg_no = f_pos + 1;
    let Some((KIND_CLOSURE, payload)) = decode_tag(f_val) else {
        let got = dyn_val_type_name(arena, f_val);
        let _ = raise_dynamic_error(
            ctx,
            arena,
            format!("bad argument #{arg_no} to 'upvaluejoin' (function expected, got {got})"),
        );
        return None;
    };
    if (payload
        & (BUILTIN_CLOSURE_BIT
            | HOST_CLOSURE_BIT
            | super::super::utf8_lib::ITER_CLOSURE_BIT
            | super::super::coroutines::CORO_WRAP_BIT
            | super::io_lib::IO_LINES_CLOSURE_BIT))
        != 0
    {
        let _ = raise_dynamic_error(
            ctx,
            arena,
            format!("bad argument #{arg_no} to 'upvaluejoin' (Lua function expected)"),
        );
        return None;
    };
    let Some(n) = args.get(n_pos).copied().and_then(|v| coerce_to_int(arena, v)) else {
        let n_arg_no = n_pos + 1;
        let got = dyn_val_type_name(arena, args.get(n_pos).copied().unwrap_or(DYN_NIL));
        let _ = raise_dynamic_error(
            ctx,
            arena,
            format!("bad argument #{n_arg_no} to 'upvaluejoin' (number expected, got {got})"),
        );
        return None;
    };
    let idx_opt = (n >= 1).then(|| usize::try_from(n - 1).ok()).flatten();
    if let Some(idx) = idx_opt {
        if (payload & super::super::metatables::CLOSURE_INST_BIT) != 0 {
            let cid = (payload & !super::super::metatables::CLOSURE_INST_BIT) as usize;
            if arena.closures.get(cid).is_some_and(|c| idx < c.upvals.len()) {
                return Some(UpvalJoinTarget::Closure(cid, idx));
            }
        } else if let Some(&u) =
            arena.proto_captured_upvals.get(payload as usize).and_then(|v| v.get(idx))
        {
            return Some(UpvalJoinTarget::ProtoUpval(u));
        }
    }
    let _ = raise_dynamic_error(
        ctx,
        arena,
        format!("bad argument #{} to 'upvaluejoin' (invalid upvalue index)", n_pos + 1),
    );
    None
}

/// Evaluate ISO Lua 5.4 §6.10 `debug.getuservalue(u [, n])`.
pub(crate) fn eval_debug_getuservalue(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let u_val = args.first().copied().unwrap_or(DYN_NIL);
    let n = match args.get(1).copied() {
        None | Some(DYN_NIL) => 1i64,
        Some(v) => match coerce_to_int(arena, v) {
            Some(i) => i,
            None => {
                let got = super::super::runtime::dyn_val_diag_type_name(arena, v);
                let msg = format!("bad argument #2 to 'getuservalue' (number expected, got {got})");
                return raise_dynamic_error(ctx, arena, msg);
            }
        },
    };
    let Some((super::super::KIND_USERDATA, uid)) = decode_tag(u_val) else {
        return DYN_NIL;
    };
    if (uid & super::super::fast_types::LIGHT_USERDATA_BIT) != 0 || n != 1 {
        return DYN_NIL;
    }
    let Some(ud) = arena.userdata.get(uid as usize).filter(|u| u.alive) else {
        return DYN_NIL;
    };
    if ud.metatable.is_some() && ud.metatable == arena.io_state.as_ref().map(|s| s.file_mt_id) {
        return DYN_NIL;
    }
    arena.multi_rets.clear();
    arena.multi_rets.push(DYN_TRUE);
    ctx.multi_rets_dirty = super::super::MULTI_RET_MANY;
    ud.user_value
}

/// Evaluate ISO Lua 5.4 §6.10 `debug.setuservalue(udata, value [, n])`, rejecting light userdata.
pub(crate) fn eval_debug_setuservalue(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let u_val = args.first().copied().unwrap_or(DYN_NIL);
    let Some((super::super::KIND_USERDATA, uid)) = decode_tag(u_val) else {
        let got = if args.is_empty() {
            std::borrow::Cow::Borrowed("no value")
        } else {
            super::super::runtime::dyn_val_diag_type_name(arena, u_val)
        };
        let msg = format!("bad argument #1 to 'setuservalue' (userdata expected, got {got})");
        return raise_dynamic_error(ctx, arena, msg);
    };
    if (uid & super::super::fast_types::LIGHT_USERDATA_BIT) != 0 {
        return raise_dynamic_error(
            ctx,
            arena,
            "bad argument #1 to 'setuservalue' (full userdata expected, got light userdata)",
        );
    }
    let Some(&val) = args.get(1) else {
        return raise_dynamic_error(
            ctx,
            arena,
            "bad argument #2 to 'setuservalue' (value expected)",
        );
    };
    let n = match args.get(2).copied() {
        None | Some(DYN_NIL) => 1i64,
        Some(v) => match coerce_to_int(arena, v) {
            Some(i) => i,
            None => {
                let got = super::super::runtime::dyn_val_diag_type_name(arena, v);
                let msg = format!("bad argument #3 to 'setuservalue' (number expected, got {got})");
                return raise_dynamic_error(ctx, arena, msg);
            }
        },
    };
    if n != 1 {
        return DYN_NIL;
    }
    let file_mt = arena.io_state.as_ref().map(|s| s.file_mt_id);
    if let Some(ud) = arena.userdata.get_mut(uid as usize).filter(|u| u.alive) {
        if ud.metatable.is_some() && ud.metatable == file_mt {
            return DYN_NIL;
        }
        ud.user_value = val;
        return u_val;
    }
    DYN_NIL
}
