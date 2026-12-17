//! ISO Lua 5.4 §6.10 `debug.getlocal`, `debug.setlocal`, and `debug.getregistry` (including
//! weak-keyed `_HOOKKEY`, active & suspended coroutine frame inspection, varargs, temporaries,
//! generic-`for` state slots, and hook parameter/return transfer windows).

use super::super::coroutines::{find_saved_thread_holder, is_running_thread, CORO_WRAP_BIT};
use super::super::fast_types::{
    BUILTIN_CLOSURE_BIT, HOST_CLOSURE_BIT, MULTI_RET_MANY, MULTI_RET_ONE,
};
use super::super::ir::{DebugLocalSlot, GeneralFuncIr};
use super::super::metatables::{raw_table_get_by_bytes, CLOSURE_INST_BIT};
use super::super::runtime::{ctx_and_arena, format_bad_arg_error, raise_dynamic_error};
use super::super::utf8_lib::ITER_CLOSURE_BIT;
use super::super::vm_meta::{
    unpack_frame_entry, FrameCallMeta, GcShadowFrame, FRAME_TAG_BUILTIN_BIT,
    FRAME_TAG_LUA_FLAGS_MASK, FRAME_TAG_MAIN_CHUNK, GC_SHADOW_FLAG_MUTATED,
};
use super::super::{
    decode_tag, make_tagged, GeneralHostArena, JitTableKey, DYN_NIL, KIND_CLOSURE, KIND_STR,
    KIND_TABLE, KIND_THREAD,
};
use super::io_lib::IO_LINES_CLOSURE_BIT;
use super::table_meta::check_integer_arg;
use crate::jit::mutator_jit::JitMutatorContext;

/// Ensure the per-VM debug registry table and its weak-keyed `_HOOKKEY` subtable exist.
pub(crate) fn ensure_debug_registry(arena: &mut GeneralHostArena) -> (u32, u32) {
    if let Some(reg_id) = arena.debug_registry_id {
        if (reg_id as usize) < arena.tables_len {
            if let Some((KIND_TABLE, hk_id)) =
                decode_tag(raw_table_get_by_bytes(arena, reg_id, b"_HOOKKEY"))
            {
                return (reg_id, hk_id);
            }
            let (hk_id, hk_val) = arena.alloc_table();
            let (mt_id, _) = arena.alloc_table();
            let mode_k = arena.alloc_bytes(b"__mode");
            let mode_v = arena.alloc_bytes(b"k");
            if let Some((KIND_STR, sid)) = decode_tag(mode_k) {
                arena.table_map_set(mt_id, JitTableKey::Str(sid), mode_v);
            }
            arena.mark_table_as_metatable(mt_id);
            if let Some(hk_tbl) = arena.tables.get_mut(hk_id as usize) {
                hk_tbl.metatable = Some(mt_id);
            }
            let hk_k = arena.alloc_bytes(b"_HOOKKEY");
            if let Some((KIND_STR, sid)) = decode_tag(hk_k) {
                arena.table_map_set(reg_id, JitTableKey::Str(sid), hk_val);
            }
            arena.sync_table_header(mt_id);
            arena.sync_table_header(hk_id);
            arena.sync_table_header(reg_id);
            return (reg_id, hk_id);
        }
    }
    let (reg_id, _) = arena.alloc_table();
    let (hk_id, hk_val) = arena.alloc_table();
    let (mt_id, _) = arena.alloc_table();
    let mode_k = arena.alloc_bytes(b"__mode");
    let mode_v = arena.alloc_bytes(b"k");
    if let Some((KIND_STR, sid)) = decode_tag(mode_k) {
        arena.table_map_set(mt_id, JitTableKey::Str(sid), mode_v);
    }
    arena.mark_table_as_metatable(mt_id);
    if let Some(hk_tbl) = arena.tables.get_mut(hk_id as usize) {
        hk_tbl.metatable = Some(mt_id);
    }
    let hk_k = arena.alloc_bytes(b"_HOOKKEY");
    if let Some((KIND_STR, sid)) = decode_tag(hk_k) {
        arena.table_map_set(reg_id, JitTableKey::Str(sid), hk_val);
    }
    arena.sync_table_header(mt_id);
    arena.sync_table_header(hk_id);
    arena.sync_table_header(reg_id);
    arena.debug_registry_id = Some(reg_id);
    (reg_id, hk_id)
}

/// Evaluate ISO Lua 5.4 §6.10 `debug.getregistry()`.
pub(crate) fn eval_debug_getregistry(ctx_ptr: *mut JitMutatorContext, _args: &[u64]) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let (reg_id, _) = ensure_debug_registry(arena);
    ctx.multi_rets_dirty = MULTI_RET_ONE;
    make_tagged(KIND_TABLE, reg_id)
}

fn eval_func_param_name(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    payload: u32,
    idx: i64,
) -> u64 {
    ctx.multi_rets_dirty = MULTI_RET_ONE;
    if idx < 1
        || payload == FRAME_TAG_MAIN_CHUNK
        || (payload
            & (BUILTIN_CLOSURE_BIT
                | HOST_CLOSURE_BIT
                | ITER_CLOSURE_BIT
                | IO_LINES_CLOSURE_BIT
                | CORO_WRAP_BIT))
            != 0
    {
        return DYN_NIL;
    }
    let pid = if (payload & CLOSURE_INST_BIT) != 0 {
        let Some(cl) = arena.closures.get((payload & !CLOSURE_INST_BIT) as usize) else {
            return DYN_NIL;
        };
        cl.proto_id
    } else {
        payload
    };
    let Some(di) = arena.proto_debug_info.get(pid as usize) else {
        return DYN_NIL;
    };
    if di.is_stripped {
        return DYN_NIL;
    }
    let Some(ir) = di.func_ir.as_ref() else {
        return DYN_NIL;
    };
    let Ok(param_idx) = usize::try_from(idx - 1) else {
        return DYN_NIL;
    };
    let Some(pname) = ir.param_names.get(param_idx).cloned() else {
        return DYN_NIL;
    };
    arena.alloc_bytes(pname.as_bytes())
}

fn find_shadow_frame_for_proto(
    head: *const GcShadowFrame,
    proto_id: u32,
    skip_same_proto: usize,
) -> Option<*mut GcShadowFrame> {
    let mut cur = head;
    let mut seen = 0usize;
    let mut guard = 0usize;
    while !cur.is_null() && guard < 4_096 {
        // SAFETY: `cur` walks live stack/fiber-allocated `GcShadowFrame` nodes.
        let hdr = unsafe { *cur };
        if hdr.proto_id == proto_id {
            if seen == skip_same_proto {
                return Some(cur.cast_mut());
            }
            seen += 1;
        }
        cur = hdr.prev;
        guard += 1;
    }
    None
}

fn lookup_frame_in_trace(
    trace: &[u64],
    metas: &[FrameCallMeta],
    depth: usize,
    top_line: u32,
    gc_head: *const GcShadowFrame,
    idx_from_top: usize,
) -> Option<(u32, u32, FrameCallMeta, Option<*mut GcShadowFrame>)> {
    let d = depth.min(trace.len());
    if idx_from_top >= d {
        return None;
    }
    let target_pos = d - 1 - idx_from_top;
    let (tag, saved_ln) = unpack_frame_entry(trace[target_pos]);
    let line = if target_pos + 1 == d && top_line != 0 { top_line } else { saved_ln };
    let meta = metas.get(target_pos).copied().unwrap_or_default();
    if (tag & FRAME_TAG_BUILTIN_BIT) != 0 {
        return Some((tag, line, meta, None));
    }
    let pid = if tag == FRAME_TAG_MAIN_CHUNK { tag } else { tag & !FRAME_TAG_LUA_FLAGS_MASK };
    // Count newer activations of the same `proto_id` above `target_pos`.
    let mut newer_same = 0usize;
    for &w in &trace[(target_pos + 1)..d] {
        let (wt, _) = unpack_frame_entry(w);
        if (wt & FRAME_TAG_BUILTIN_BIT) == 0 {
            let wp = if wt == FRAME_TAG_MAIN_CHUNK { wt } else { wt & !FRAME_TAG_LUA_FLAGS_MASK };
            if wp == pid {
                newer_same += 1;
            }
        }
    }
    let sf = find_shadow_frame_for_proto(gc_head, pid, newer_same);
    Some((tag, line, meta, sf))
}

enum ResolvedLocalRef {
    ShadowSlot { name: String, frame_ptr: *mut GcShadowFrame, var_id: usize },
    UpvalCell { name: String, cell_id: usize },
    ReadOnly { name: String, val: u64 },
}

fn collect_visible_locals(
    func_ir: &GeneralFuncIr,
    is_stripped: bool,
    line: u32,
    shadow_ptr: Option<*mut GcShadowFrame>,
    upval_remap: &[u32],
) -> Vec<ResolvedLocalRef> {
    let mut out = Vec::new();
    let mut claimed_vars = vec![false; func_ir.num_vars as usize];
    for ld in &func_ir.local_debug {
        // Parameters (`start_line == 0`) are always visible; block locals match `line` when known.
        let is_pending_temp = line > 0 && ld.start_line == line.saturating_add(1);
        let active = if ld.start_line == 0 {
            true
        } else if line == 0 {
            ld.end_line == u32::MAX
        } else {
            (line >= ld.start_line && line <= ld.end_line) || is_pending_temp
        };
        if !active {
            continue;
        }
        let disp_name = if is_stripped || is_pending_temp {
            String::from("(temporary)")
        } else {
            ld.name.clone()
        };
        match ld.slot {
            DebugLocalSlot::Var(v) => {
                if let Some(c) = claimed_vars.get_mut(v as usize) {
                    *c = true;
                }
                if let Some(fp) = shadow_ptr {
                    out.push(ResolvedLocalRef::ShadowSlot {
                        name: disp_name,
                        frame_ptr: fp,
                        var_id: v as usize,
                    });
                } else {
                    out.push(ResolvedLocalRef::ReadOnly { name: disp_name, val: DYN_NIL });
                }
            }
            DebugLocalSlot::Upval(u) => {
                if let Some(&(pv, _)) = func_ir.param_upvals.iter().find(|&&(_, pu)| pu == u) {
                    if let Some(c) = claimed_vars.get_mut(pv as usize) {
                        *c = true;
                    }
                }
                if let Some(&cell) = upval_remap.get(u as usize) {
                    out.push(ResolvedLocalRef::UpvalCell {
                        name: disp_name,
                        cell_id: cell as usize,
                    });
                }
            }
            DebugLocalSlot::NilState => {
                out.push(ResolvedLocalRef::ReadOnly { name: disp_name, val: DYN_NIL });
            }
        }
    }
    // Also expose live non-nil expression temporaries (e.g. `(a + 1)` while evaluating `f()`).
    if let Some(fp) = shadow_ptr {
        // SAFETY: `fp` points to a live stack/fiber `GcShadowFrame`.
        let hdr = unsafe { *fp };
        if !hdr.slots_ptr.is_null() {
            for (v, &claimed) in claimed_vars.iter().enumerate() {
                if !claimed && v < hdr.count {
                    // SAFETY: `v < hdr.count` is in-bounds of `hdr.slots_ptr`.
                    let cur_v = unsafe { *hdr.slots_ptr.add(v) };
                    if cur_v != DYN_NIL {
                        out.push(ResolvedLocalRef::ShadowSlot {
                            name: String::from("(temporary)"),
                            frame_ptr: fp,
                            var_id: v,
                        });
                    }
                }
            }
        }
    }
    out
}

fn access_vararg_slot(
    arena: &mut GeneralHostArena,
    thread_opt: Option<u32>,
    meta: FrameCallMeta,
    is_vararg: bool,
    neg_k: usize,
    new_val: Option<u64>,
) -> Option<u64> {
    if !is_vararg || neg_k == 0 || meta.vararg_idx == u32::MAX {
        return None;
    }
    let holder = find_saved_thread_holder(arena, thread_opt);
    let (base, total, nparams) = if let Some((cid, _)) = holder {
        let co = arena.coroutines.get(cid)?;
        let &(b, t) = co.saved_vararg_stack.get(meta.vararg_idx as usize)?;
        (b, t, meta.stmt_line_hint as usize)
    } else if is_running_thread(arena, thread_opt) {
        let &(b, t) = arena.vararg_stack.get(meta.vararg_idx as usize)?;
        (b, t, meta.stmt_line_hint as usize)
    } else {
        return None;
    };
    let extra = total.saturating_sub(nparams);
    if neg_k > extra {
        return None;
    }
    let pos = base + nparams + (neg_k - 1);
    if let Some((cid, _)) = holder {
        let slot = arena.coroutines.get_mut(cid)?.saved_call_args.get_mut(pos)?;
        if let Some(nv) = new_val {
            *slot = nv;
        }
        Some(*slot)
    } else {
        let slot = arena.call_args.get_mut(pos)?;
        if let Some(nv) = new_val {
            *slot = nv;
        }
        Some(*slot)
    }
}

fn eval_get_or_set_local(ctx_ptr: *mut JitMutatorContext, args: &[u64], is_set: bool) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let fname = if is_set { "setlocal" } else { "getlocal" };
    let (thread_opt, base) = match args.first().and_then(|&v| decode_tag(v)) {
        Some((KIND_THREAD, tid)) => (Some(tid), 1usize),
        _ => (None, 0usize),
    };
    if !is_set {
        if let Some((KIND_CLOSURE, payload)) = args.get(base).and_then(|&v| decode_tag(v)) {
            let Some(idx) = check_integer_arg(ctx, arena, args, base + 1, fname) else {
                return DYN_NIL;
            };
            return eval_func_param_name(ctx, arena, payload, idx);
        }
    }
    let Some(level) = check_integer_arg(ctx, arena, args, base, fname) else {
        return DYN_NIL;
    };
    let Some(local_idx) = check_integer_arg(ctx, arena, args, base + 1, fname) else {
        return DYN_NIL;
    };
    let new_val = if is_set {
        let Some(&nv) = args.get(base + 2) else {
            let msg = format_bad_arg_error(ctx, arena, base + 2, fname, "value expected");
            return raise_dynamic_error(ctx, arena, msg);
        };
        Some(nv)
    } else {
        None
    };
    let Ok(level_usize) = usize::try_from(level) else {
        let msg = format_bad_arg_error(ctx, arena, base, fname, "level out of range");
        return raise_dynamic_error(ctx, arena, msg);
    };
    if level_usize == 0 && is_running_thread(arena, thread_opt) {
        return eval_level_zero_c_temp(ctx, arena, args, local_idx, new_val);
    }
    access_stack_level_local(ctx, arena, (thread_opt, base, fname), level_usize, local_idx, new_val)
}

fn eval_level_zero_c_temp(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    args: &[u64],
    local_idx: i64,
    new_val: Option<u64>,
) -> u64 {
    let Some(&val) =
        local_idx.checked_sub(1).and_then(|i| usize::try_from(i).ok()).and_then(|u| args.get(u))
    else {
        ctx.multi_rets_dirty = MULTI_RET_ONE;
        return DYN_NIL;
    };
    let name_v = arena.alloc_bytes(b"(C temporary)");
    if new_val.is_some() {
        ctx.multi_rets_dirty = MULTI_RET_ONE;
        return name_v;
    }
    arena.multi_rets.clear();
    arena.multi_rets.push(val);
    ctx.multi_rets_dirty = MULTI_RET_MANY;
    name_v
}

fn resolve_thread_frame(
    ctx: &JitMutatorContext,
    arena: &GeneralHostArena,
    thread_opt: Option<u32>,
    level: usize,
) -> Option<(u32, u32, FrameCallMeta, Option<*mut GcShadowFrame>, bool)> {
    if !is_running_thread(arena, thread_opt) {
        let (holder_cid, saved_depth) = find_saved_thread_holder(arena, thread_opt)?;
        let co = arena.coroutines.get(holder_cid)?;
        let mut d = saved_depth.min(co.saved_frame_trace.len());
        // If suspended inside `coroutine.yield` C frame, `level == 1` is its Lua caller.
        if d > 0 {
            let (top_tag, _) = unpack_frame_entry(co.saved_frame_trace[d - 1]);
            if top_tag == (FRAME_TAG_BUILTIN_BIT | (super::GeneralBuiltin::CoroutineYield as u32)) {
                if level == 0 {
                    return Some((top_tag, 0, FrameCallMeta::default(), None, false));
                }
                d -= 1;
            }
        }
        if level == 0 {
            return None;
        }
        let (t, l, m, sf) = lookup_frame_in_trace(
            &co.saved_frame_trace,
            &co.saved_frame_meta,
            d,
            co.saved_current_line,
            co.saved_gc_frame_head as *const GcShadowFrame,
            level - 1,
        )?;
        return Some((t, l, m, sf, false));
    }
    let mut d = (ctx.call_depth as usize).min(arena.frame_trace.len());
    // Skip `getlocal`/`setlocal` itself if pushed onto `frame_trace`.
    if d > 0 {
        let (top_tag, _) = unpack_frame_entry(arena.frame_trace[d - 1]);
        let gl = FRAME_TAG_BUILTIN_BIT | (super::GeneralBuiltin::DebugGetlocal as u32);
        let sl = FRAME_TAG_BUILTIN_BIT | (super::GeneralBuiltin::DebugSetlocal as u32);
        if top_tag == gl || top_tag == sl {
            d -= 1;
        }
    }
    let idx_from_top = level.checked_sub(1)?;
    let (t, l, m, sf) = lookup_frame_in_trace(
        &arena.frame_trace,
        &arena.frame_meta,
        d,
        ctx.current_line,
        ctx.gc_frame_head,
        idx_from_top,
    )?;
    // When running directly inside a debug hook (at `d - 1`), `idx_from_top == 1` (`level == 2`)
    // is the hooked frame whose `ftransfer..ftransfer+ntransfer-1` values are active!
    let is_hooked_target =
        arena.gc_state.in_hook && idx_from_top == 1 && arena.gc_state.hook_ntransfer > 0;
    Some((t, l, m, sf, is_hooked_target))
}

fn access_stack_level_local(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    (thread_opt, base, fname): (Option<u32>, usize, &str),
    level: usize,
    local_idx: i64,
    new_val: Option<u64>,
) -> u64 {
    let Some((tag, line, meta, sf, is_hooked)) =
        resolve_thread_frame(ctx, arena, thread_opt, level)
    else {
        let msg = format_bad_arg_error(ctx, arena, base, fname, "level out of range");
        return raise_dynamic_error(ctx, arena, msg);
    };
    // Check hook parameter/return transfer window (`debug.getinfo(2, "r")` `ftransfer`/`ntransfer`).
    if is_hooked && local_idx >= 1 && new_val.is_none() {
        let ft = arena.gc_state.hook_ftransfer as i64;
        let nt = arena.gc_state.hook_ntransfer as i64;
        if local_idx >= ft && local_idx < ft + nt {
            let tv = arena
                .gc_state
                .hook_transfer_vals
                .get((local_idx - ft) as usize)
                .copied()
                .unwrap_or(DYN_NIL);
            let nv = arena.alloc_bytes(b"(temporary)");
            arena.multi_rets.clear();
            arena.multi_rets.push(tv);
            ctx.multi_rets_dirty = MULTI_RET_MANY;
            return nv;
        }
    }
    if (tag & FRAME_TAG_BUILTIN_BIT) != 0 || local_idx == 0 {
        ctx.multi_rets_dirty = MULTI_RET_ONE;
        return DYN_NIL;
    }
    let pid = if tag == FRAME_TAG_MAIN_CHUNK { tag } else { tag & !FRAME_TAG_LUA_FLAGS_MASK };
    let di_opt = if pid == FRAME_TAG_MAIN_CHUNK {
        arena.active_chunk_debug.clone()
    } else {
        arena.proto_debug_info.get(pid as usize).cloned()
    };
    let Some(di) = di_opt else {
        ctx.multi_rets_dirty = MULTI_RET_ONE;
        return DYN_NIL;
    };
    let Some(func_ir) = di.func_ir else {
        ctx.multi_rets_dirty = MULTI_RET_ONE;
        return DYN_NIL;
    };
    if local_idx < 0 {
        let Ok(neg_k) = usize::try_from(local_idx.unsigned_abs()) else {
            ctx.multi_rets_dirty = MULTI_RET_ONE;
            return DYN_NIL;
        };
        let Some(v) =
            access_vararg_slot(arena, thread_opt, meta, func_ir.is_vararg, neg_k, new_val)
        else {
            ctx.multi_rets_dirty = MULTI_RET_ONE;
            return DYN_NIL;
        };
        let nv = arena.alloc_bytes(b"(vararg)");
        if new_val.is_none() {
            arena.multi_rets.clear();
            arena.multi_rets.push(v);
            ctx.multi_rets_dirty = MULTI_RET_MANY;
        } else {
            ctx.multi_rets_dirty = MULTI_RET_ONE;
        }
        return nv;
    }
    let holder = find_saved_thread_holder(arena, thread_opt);
    let locals = {
        let remap = match holder.and_then(|(cid, _)| arena.coroutines.get(cid)) {
            Some(co) => co.saved_upval_remap.as_slice(),
            None => arena.upval_remap.as_slice(),
        };
        collect_visible_locals(&func_ir, di.is_stripped, line, sf, remap)
    };
    let Some(entry) = usize::try_from(local_idx - 1).ok().and_then(|u| locals.get(u)) else {
        ctx.multi_rets_dirty = MULTI_RET_ONE;
        return DYN_NIL;
    };
    apply_local_entry(ctx, arena, entry, new_val)
}

fn apply_local_entry(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    entry: &ResolvedLocalRef,
    new_val: Option<u64>,
) -> u64 {
    let (name, val) = match entry {
        ResolvedLocalRef::ShadowSlot { name, frame_ptr, var_id } => {
            // SAFETY: `frame_ptr` points to a live stack/fiber `GcShadowFrame`.
            let hdr = unsafe { &mut **frame_ptr };
            let cur = if !hdr.slots_ptr.is_null() && *var_id < hdr.count {
                // SAFETY: `*var_id < hdr.count` verified above.
                unsafe {
                    let slot = hdr.slots_ptr.add(*var_id);
                    if let Some(nv) = new_val {
                        let old_val = *slot;
                        let frame_addr = (*frame_ptr) as usize;
                        let max_pins = arena.max_arena_items();
                        if old_val != nv
                            && old_val.wrapping_sub(super::super::fast_types::GC_TAG_RANGE_START)
                                < super::super::fast_types::GC_TAG_RANGE_LEN
                            && !arena.gc_state.setlocal_pinned_old.contains(&(frame_addr, old_val))
                        {
                            if arena.gc_state.setlocal_pinned_old.len() >= max_pins {
                                return raise_dynamic_error(ctx, arena, "not enough memory");
                            }
                            arena.gc_state.setlocal_pinned_old.push((frame_addr, old_val));
                        }
                        *slot = nv;
                        hdr.flags |= GC_SHADOW_FLAG_MUTATED;
                    }
                    *slot
                }
            } else {
                DYN_NIL
            };
            (name.as_str(), cur)
        }
        ResolvedLocalRef::UpvalCell { name, cell_id } => {
            let cur = if let Some(slot) = arena.upvalues.get_mut(*cell_id) {
                if let Some(nv) = new_val {
                    *slot = nv;
                }
                *slot
            } else {
                DYN_NIL
            };
            (name.as_str(), cur)
        }
        ResolvedLocalRef::ReadOnly { name, val } => (name.as_str(), *val),
    };
    let name_v = arena.alloc_bytes(name.as_bytes());
    if new_val.is_none() {
        arena.multi_rets.clear();
        arena.multi_rets.push(val);
        ctx.multi_rets_dirty = MULTI_RET_MANY;
    } else {
        ctx.multi_rets_dirty = MULTI_RET_ONE;
    }
    name_v
}

/// Evaluate ISO Lua 5.4 §6.10 `debug.getlocal([thread,] f, local)`.
pub(crate) fn eval_debug_getlocal(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    eval_get_or_set_local(ctx_ptr, args, false)
}

/// Evaluate ISO Lua 5.4 §6.10 `debug.setlocal([thread,] level, local, value)`.
pub(crate) fn eval_debug_setlocal(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    eval_get_or_set_local(ctx_ptr, args, true)
}
