//! Constant-string deduplication, ephemeral allocation rewind, and root-tracing mark-compact GC
//! with Lua 5.4 weak tables (`__mode`) and `__gc` finalizers for the stateful [`super::Lua`] VM.

mod mark_weak;

pub(crate) use self::mark_weak::collect_garbage_in_place_ctx;

use std::collections::{HashMap, HashSet};

use self::mark_weak::{sweep_dead_userdata, MarkSets};
use crate::jit::mutator_jit::general::coroutines::{CoroutineStatus, CORO_WRAP_BIT};
use crate::jit::mutator_jit::general::fast_types::{
    BUILTIN_CLOSURE_BIT, HOST_CLOSURE_BIT, TBL_FLAG_IS_METATABLE,
};
use crate::jit::mutator_jit::general::metatables::CLOSURE_INST_BIT;
use crate::jit::mutator_jit::general::utf8_lib::ITER_CLOSURE_BIT;
use crate::jit::mutator_jit::general::{
    decode_dyn, make_tagged, DecodedDynVal, GeneralHostArena, JitIterState, JitStrDesc, DYN_NIL,
    KIND_BOXED_INT, KIND_CLOSURE, KIND_STR, KIND_TABLE, KIND_THREAD, TOMBSTONE_KEY,
};
use crate::jit::mutator_jit::JitMutatorError;

/// Return `true` when any coroutine has a live suspended native stack frame (whose CPU registers
/// or stack slots may hold un-rooted `DynVal` handles).
pub(super) fn has_live_suspended_fiber(arena: &GeneralHostArena) -> bool {
    arena.running_coro.is_some()
        || arena.coroutines[..arena.coroutines_len]
            .iter()
            .any(|co| co.started && co.status != CoroutineStatus::Dead)
}

/// Intern `bytes` into `arena`'s deduplicated constant prefix (`0..arena.dedup_const_str_count`),
/// relocating any live non-pinned dynamic string sitting at the boundary so every compiled
/// `ConstStr(sid)` remains pinned and never overwritten even after suspended coroutines finish.
pub(super) fn intern_vm_const_str(
    arena: &mut GeneralHostArena,
    intern_map: &mut HashMap<Vec<u8>, u32>,
    pinned_sids: &mut HashSet<u32>,
    bytes: &[u8],
) -> Result<u32, JitMutatorError> {
    if let Some(&existing) = intern_map.get(bytes) {
        pinned_sids.insert(existing);
        return Ok(existing);
    }
    if arena.strings_len >= arena.max_arena_items() {
        return Err(JitMutatorError::CodegenError(String::from(
            "VM constant string pool exceeded maximum arena capacity",
        )));
    }
    let can_relocate = !has_live_suspended_fiber(arena);
    if can_relocate {
        while arena.dedup_const_str_count < arena.strings_len
            && pinned_sids.contains(&(arena.dedup_const_str_count as u32))
        {
            arena.dedup_const_str_count += 1;
        }
    }
    let boundary_is_dyn_proto_const = arena.dedup_const_str_count < arena.strings_len
        && arena
            .dynamic_proto_const_sids
            .iter()
            .any(|sids| sids.contains(&(arena.dedup_const_str_count as u32)));
    let new_sid = if arena.dedup_const_str_count == arena.strings_len {
        let sid = push_arena_string(arena, bytes);
        arena.dedup_const_str_count = arena.strings_len;
        arena.const_str_count = arena.strings_len;
        arena.clear_short_str_intern();
        arena.sync_const_str_hashes();
        arena.dyn_str_hashes.clear();
        arena.dyn_str_hashes_dirty_end = 0;
        sid
    } else if can_relocate && !boundary_is_dyn_proto_const {
        let boundary = arena.dedup_const_str_count;
        let was_free = if let Some(pos) =
            arena.free_str_slots.iter().position(|&s| (s as usize) == boundary)
        {
            arena.remove_free_str_slot_at(pos);
            true
        } else {
            false
        };
        if was_free {
            write_arena_string_slot(arena, boundary, bytes);
        } else {
            let moved_bytes = arena.strings[boundary].clone();
            let moved_to = push_arena_string(arena, &moved_bytes);
            write_arena_string_slot(arena, boundary, bytes);
            rewrite_single_str_id(arena, boundary as u32, moved_to);
        }
        arena.dedup_const_str_count = boundary + 1;
        arena.const_str_count = arena.strings_len;
        arena.const_str_hashes.truncate(boundary);
        arena.const_str_lookup.clear();
        arena.clear_short_str_intern();
        arena.single_byte_vals.fill(0);
        arena.grammar_scratch.invalidate_interns();
        arena.sync_const_str_hashes();
        arena.dyn_str_hashes.clear();
        arena.dyn_str_hashes_dirty_end = 0;
        arena.bump_desc_epoch();
        boundary as u32
    } else {
        let sid = push_arena_string(arena, bytes);
        arena.const_str_count = arena.strings_len;
        arena.clear_short_str_intern();
        arena.sync_const_str_hashes();
        arena.dyn_str_hashes.clear();
        arena.dyn_str_hashes_dirty_end = 0;
        sid
    };
    intern_map.insert(bytes.to_vec(), new_sid);
    pinned_sids.insert(new_sid);
    Ok(new_sid)
}

fn push_arena_string(arena: &mut GeneralHostArena, bytes: &[u8]) -> u32 {
    let idx = arena.strings_len;
    if idx < arena.strings.len() {
        write_arena_string_slot(arena, idx, bytes);
    } else {
        let owned = bytes.to_vec();
        let desc = JitStrDesc { ptr: owned.as_ptr(), len: owned.len() };
        arena.strings.push(owned);
        arena.str_descs.push(desc);
    }
    arena.strings_len = idx + 1;
    idx as u32
}

fn write_arena_string_slot(arena: &mut GeneralHostArena, idx: usize, bytes: &[u8]) {
    let slot = &mut arena.strings[idx];
    slot.clear();
    slot.extend_from_slice(bytes);
    arena.str_descs[idx] = JitStrDesc { ptr: slot.as_ptr(), len: slot.len() };
}

fn rewrite_val_slice(slice: &mut [u64], from_val: u64, to_val: u64) {
    for v in slice {
        if *v == from_val {
            *v = to_val;
        }
    }
}

fn rewrite_coros_str_id(arena: &mut GeneralHostArena, from_val: u64, to_val: u64) {
    for co in &mut arena.coroutines[..arena.coroutines_len] {
        if co.func == from_val {
            co.func = to_val;
        }
        if co.hook_fn == from_val {
            co.hook_fn = to_val;
        }
        if co.error_val == Some(from_val) {
            co.error_val = Some(to_val);
        }
        rewrite_val_slice(&mut co.transfer_vals, from_val, to_val);
        rewrite_val_slice(&mut co.saved_call_args, from_val, to_val);
        rewrite_val_slice(&mut co.saved_c_temp_args, from_val, to_val);
        rewrite_val_slice(&mut co.saved_hook_transfer_vals, from_val, to_val);
        for fm in &mut co.saved_frame_meta {
            if fm.func_val == from_val {
                fm.func_val = to_val;
            }
        }
        for rf in &mut co.saved_ret_frames {
            if rf.first == from_val {
                rf.first = to_val;
            }
            rewrite_val_slice(&mut rf.extra, from_val, to_val);
        }
        for entry in &mut co.saved_tbc_stack {
            if entry.val == from_val {
                entry.val = to_val;
            }
        }
    }
}

fn rewrite_single_str_id(arena: &mut GeneralHostArena, from_sid: u32, to_sid: u32) {
    let from_val = make_tagged(KIND_STR, from_sid);
    let to_val = make_tagged(KIND_STR, to_sid);
    rewrite_val_slice(&mut arena.upvalues, from_val, to_val);
    rewrite_val_slice(&mut arena.host_handles, from_val, to_val);
    if arena.gc_state.hook_fn == from_val {
        arena.gc_state.hook_fn = to_val;
    }
    rewrite_val_slice(&mut arena.gc_state.hook_transfer_vals, from_val, to_val);
    rewrite_val_slice(&mut arena.gc_state.c_temp_args, from_val, to_val);
    for (_, val) in &mut arena.gc_state.setlocal_pinned_old {
        if *val == from_val {
            *val = to_val;
        }
    }
    let fdepth = arena.call_depth.min(arena.frame_meta.len());
    for fm in &mut arena.frame_meta[..fdepth] {
        if fm.func_val == from_val {
            fm.func_val = to_val;
        }
    }
    for rf in &mut arena.saved_ret_frames {
        if rf.first == from_val {
            rf.first = to_val;
        }
        rewrite_val_slice(&mut rf.extra, from_val, to_val);
    }
    rewrite_val_slice(&mut arena.finalizable_objs, from_val, to_val);
    for ud in &mut arena.userdata {
        if ud.alive && ud.user_value == from_val {
            ud.user_value = to_val;
        }
    }
    if let Some(ref mut io_st) = arena.io_state {
        for it in &mut io_st.line_iters {
            if it.alive {
                rewrite_val_slice(&mut it.formats, from_val, to_val);
            }
        }
    }
    for entry in &mut arena.tbc_stack {
        if entry.val == from_val {
            entry.val = to_val;
        }
    }
    rewrite_coros_str_id(arena, from_val, to_val);
    rewrite_iters_and_scalars_str_id(arena, from_sid, to_sid, from_val, to_val);
    let tcount = arena.tables_len;
    for tid in 0..tcount {
        let mut key_changed = false;
        let tbl = &mut arena.tables[tid];
        if tbl.mm_index == from_val {
            tbl.mm_index = to_val;
        }
        rewrite_val_slice(&mut tbl.mm_arith, from_val, to_val);
        rewrite_val_slice(&mut tbl.array, from_val, to_val);
        for entry in &mut tbl.map {
            if entry.key == from_val {
                entry.key = to_val;
                key_changed = true;
            }
            if entry.val == from_val {
                entry.val = to_val;
            }
        }
        if key_changed {
            arena.rebuild_table_map_index(tid as u32);
            arena.refresh_table_mm_cache(tid as u32);
        }
    }
}

fn rewrite_iters_and_scalars_str_id(
    arena: &mut GeneralHostArena,
    from_sid: u32,
    to_sid: u32,
    from_val: u64,
    to_val: u64,
) {
    for iter in &mut arena.iters {
        match iter {
            JitIterState::Free | JitIterState::Table { .. } => {}
            JitIterState::Gmatch { str_id, pat_id, .. } => {
                if *str_id == from_sid {
                    *str_id = to_sid;
                }
                if *pat_id == from_sid {
                    *pat_id = to_sid;
                }
            }
            JitIterState::CustomPairs { iter_fn, state, ctrl_var, .. } => {
                if *iter_fn == from_val {
                    *iter_fn = to_val;
                }
                if *state == from_val {
                    *state = to_val;
                }
                if *ctrl_var == from_val {
                    *ctrl_var = to_val;
                }
            }
        }
    }
    if arena.dynamic_error_val == Some(from_val) {
        arena.dynamic_error_val = Some(to_val);
    }
    if arena.last_return_val == from_val {
        arena.last_return_val = to_val;
    }
    if arena.custom_input_val == Some(from_val) {
        arena.custom_input_val = Some(to_val);
    }
}

/// Freeze any surviving strings as immutable after a VM call so future in-place string-builder
/// loops never overwrite a string stored in `_G`, a table, or an upvalue.
const MAX_RETAINED_FMT_SCRATCH_CAP: usize = 64 * 1024;

pub(super) fn freeze_live_strings(arena: &mut GeneralHostArena) {
    let strs_dirty = arena.const_str_count != arena.strings_len
        || arena.const_str_hashes.len() != arena.strings_len
        || arena.free_str_dirty;
    arena.const_str_count = arena.strings_len;
    if strs_dirty {
        arena.sync_const_str_hashes();
    }
    if arena.dyn_str_hashes_dirty_end > 0 || !arena.dyn_str_hashes.is_empty() {
        arena.dyn_str_hashes.clear();
        arena.dyn_str_hashes_dirty_end = 0;
    }
    if !arena.call_args.is_empty() {
        arena.call_args.clear();
    }
    if !arena.vararg_stack.is_empty() {
        arena.vararg_stack.clear();
    }
    if !arena.multi_rets.is_empty() {
        arena.multi_rets.clear();
    }
    arena.call_depth = 0;
    if arena.running_coro.is_none() {
        if !arena.gc_state.c_temp_args.is_empty() {
            arena.gc_state.c_temp_args.clear();
        }
        if !arena.wasm_frame_roots.is_empty() {
            arena.wasm_frame_roots.clear();
        }
        if !arena.gc_state.setlocal_pinned_old.is_empty() {
            let has_suspended = arena.coroutines.iter().any(|c| {
                c.started
                    && c.status
                        != crate::jit::mutator_jit::general::coroutines::CoroutineStatus::Dead
                    && c.saved_gc_frame_head != 0
            });
            if !has_suspended {
                arena.gc_state.setlocal_pinned_old.clear();
            }
        }
    }
    if !arena.dynamic_error.is_empty() {
        arena.dynamic_error.clear();
    }
    arena.dynamic_error_val = None;
    arena.oom_raised = false;
    if arena.fmt_scratch.capacity() > MAX_RETAINED_FMT_SCRATCH_CAP {
        arena.fmt_scratch.clear();
        arena.fmt_scratch.shrink_to(MAX_RETAINED_FMT_SCRATCH_CAP);
    }
}

/// Estimate total live heap memory owned by `arena`.
pub(crate) fn estimate_arena_bytes(arena: &GeneralHostArena) -> usize {
    let str_bytes: usize =
        arena.strings[..arena.strings_len].iter().map(|s| s.len().saturating_add(24)).sum();
    let tbl_bytes: usize = arena.tables[..arena.tables_len]
        .iter()
        .map(|t| t.array.len().saturating_mul(8) + t.map.len().saturating_mul(16) + 96)
        .sum();
    let cls_bytes = arena.closures.len().saturating_mul(48);
    let upv_bytes = arena.upvalues.len().saturating_mul(8);
    let num_bytes = arena.boxed_ints.len().saturating_mul(8);
    let iter_bytes = arena.iters.len().saturating_mul(32);
    let ud_bytes = arena.userdata.iter().filter(|u| u.alive).count().saturating_mul(64);
    str_bytes
        .saturating_add(tbl_bytes)
        .saturating_add(cls_bytes)
        .saturating_add(upv_bytes)
        .saturating_add(num_bytes)
        .saturating_add(iter_bytes)
        .saturating_add(ud_bytes)
}

struct RemapTables {
    str_map: Vec<u32>,
    tbl_map: Vec<u32>,
    cls_map: Vec<u32>,
    int_map: Vec<u32>,
    coro_map: Vec<u32>,
    iter_map: Vec<u32>,
}

impl RemapTables {
    fn remap_val(&self, val: u64) -> u64 {
        let DecodedDynVal::Tag(kind, payload) = decode_dyn(val) else {
            return val;
        };
        match kind {
            KIND_STR => make_tagged(KIND_STR, self.str_map[payload as usize]),
            KIND_BOXED_INT => make_tagged(KIND_BOXED_INT, self.int_map[payload as usize]),
            KIND_TABLE => make_tagged(KIND_TABLE, self.tbl_map[payload as usize]),
            KIND_CLOSURE => {
                if payload == crate::jit::mutator_jit::general::vm_meta::FRAME_TAG_MAIN_CHUNK {
                    val
                } else if (payload & CORO_WRAP_BIT) != 0 {
                    let cid = payload & !CORO_WRAP_BIT;
                    make_tagged(KIND_CLOSURE, CORO_WRAP_BIT | self.coro_map[cid as usize])
                } else if (payload & ITER_CLOSURE_BIT) != 0 {
                    let iter_id = payload & !ITER_CLOSURE_BIT;
                    make_tagged(KIND_CLOSURE, ITER_CLOSURE_BIT | self.iter_map[iter_id as usize])
                } else if (payload & (BUILTIN_CLOSURE_BIT | HOST_CLOSURE_BIT)) == 0
                    && (payload & CLOSURE_INST_BIT) != 0
                {
                    let idx = payload & !CLOSURE_INST_BIT;
                    make_tagged(KIND_CLOSURE, CLOSURE_INST_BIT | self.cls_map[idx as usize])
                } else {
                    val
                }
            }
            KIND_THREAD => {
                if payload == crate::jit::mutator_jit::general::coroutines::MAIN_THREAD_ID {
                    val
                } else {
                    make_tagged(KIND_THREAD, self.coro_map[payload as usize])
                }
            }
            _ => val,
        }
    }
}

fn build_dense_remap(marks: &[bool]) -> (Vec<u32>, usize) {
    let mut map = vec![u32::MAX; marks.len()];
    let mut next = 0u32;
    for (i, &live) in marks.iter().enumerate() {
        if live {
            map[i] = next;
            next += 1;
        }
    }
    (map, next as usize)
}

fn build_str_remap_with_pins(
    marks: &[bool],
    dedup: usize,
    pinned_sids: &HashSet<u32>,
) -> (Vec<u32>, usize, usize) {
    let mut map = vec![u32::MAX; marks.len()];
    let mut max_len = dedup.min(marks.len());
    for (i, slot) in map.iter_mut().enumerate().take(dedup.min(marks.len())) {
        *slot = i as u32;
    }
    for &psid in pinned_sids {
        let idx = psid as usize;
        if idx < marks.len() {
            map[idx] = psid;
            max_len = max_len.max(idx + 1);
        }
    }
    let mut dst = dedup;
    for (src, &live) in marks.iter().enumerate().skip(dedup) {
        if !live || pinned_sids.contains(&(src as u32)) {
            continue;
        }
        while dst < marks.len() && pinned_sids.contains(&(dst as u32)) {
            dst += 1;
        }
        map[src] = dst as u32;
        dst += 1;
        max_len = max_len.max(dst);
    }
    (map, max_len, dst)
}

/// Result of a full between-call mark-compact GC cycle: `(live_protos, remapped_to_finalize)`.
pub(super) struct GcCompactOutcome {
    pub(super) live_protos: Vec<bool>,
    pub(super) to_finalize: Vec<u64>,
}

/// Run a full root-tracing mark-compact collection on `arena`, reclaiming unreachable dynamic
/// strings, tables (including reference cycles and weak-table entries), userdata, closures,
/// boxed integers, iterators, and dead coroutines while returning resurrected `__gc` objects.
pub(super) fn collect_garbage(
    arena: &mut GeneralHostArena,
    pinned_sids: &HashSet<u32>,
    pinned_chunk_protos: &HashSet<u32>,
    proto_children: &[Vec<u32>],
    host_mod_tables: &mut HashMap<String, u32>,
) -> Option<GcCompactOutcome> {
    if has_live_suspended_fiber(arena) || arena.gc_state.in_finalizer {
        return None;
    }
    // Between top-level calls with no suspended coroutines, no stack `GcShadowFrame` is live,
    // so displaced `debug.setlocal` pins can be cleared before root marking.
    arena.gc_state.setlocal_pinned_old.clear();
    let mut marks = MarkSets::new(arena, pinned_sids, pinned_chunk_protos);
    marks.mark_common_roots(arena, Some(host_mod_tables));
    marks.trace_to_fixpoint(arena, proto_children);
    let mut to_finalize = marks.finalize_and_clear_weak(arena, proto_children);

    let mut effective_pinned: Option<HashSet<u32>> = None;
    for (pid, sids) in arena.dynamic_proto_const_sids.iter().enumerate() {
        if !sids.is_empty() && marks.protos.get(pid).copied().unwrap_or(false) {
            let set = effective_pinned.get_or_insert_with(|| pinned_sids.clone());
            set.extend(sids.iter().copied());
        }
    }
    let active_pinned = effective_pinned.as_ref().unwrap_or(pinned_sids);
    let has_pinned_above_dedup =
        active_pinned.iter().any(|&sid| (sid as usize) >= arena.dedup_const_str_count);

    let (str_map, new_str_len, compact_dst_end) = if has_pinned_above_dedup {
        build_str_remap_with_pins(&marks.strings, arena.dedup_const_str_count, active_pinned)
    } else {
        let (m, n) = build_dense_remap(&marks.strings);
        (m, n, n)
    };
    let (tbl_map, new_tbl_len) = build_dense_remap(&marks.tables);
    let (cls_map, new_cls_len) = build_dense_remap(&marks.closures);
    let (int_map, new_int_len) = build_dense_remap(&marks.boxed_ints);
    let (coro_map, new_coro_len) = build_dense_remap(&marks.coroutines);
    let (iter_map, new_iter_len) = build_dense_remap(&marks.iters);

    compact_primitives(
        arena,
        &marks,
        active_pinned,
        &str_map,
        (new_str_len, compact_dst_end, new_int_len),
    );
    let remap = RemapTables { str_map, tbl_map, cls_map, int_map, coro_map, iter_map };
    compact_objects_and_roots(
        arena,
        &marks,
        &remap,
        (new_tbl_len, new_cls_len, new_coro_len, new_iter_len),
        host_mod_tables,
    );
    for obj in &mut to_finalize {
        *obj = remap.remap_val(*obj);
    }
    arena.gc_state.needs_compact = false;
    arena.gc_state.step_accum_kb = 0;
    freeze_live_strings(arena);
    let live_bytes = estimate_arena_bytes(arena);
    let reclaimed = arena.total_allocated_bytes.saturating_sub(live_bytes);
    arena.release_total_bytes(reclaimed);
    Some(GcCompactOutcome { live_protos: marks.protos, to_finalize })
}

fn compact_primitives(
    arena: &mut GeneralHostArena,
    marks: &MarkSets,
    pinned_sids: &HashSet<u32>,
    str_map: &[u32],
    lens: (usize, usize, usize),
) {
    let (new_str_len, compact_dst_end, new_int_len) = lens;
    let old_str_len = arena.strings_len;
    let dedup = arena.dedup_const_str_count;
    for (src, &live) in marks.strings.iter().enumerate().take(old_str_len).skip(dedup) {
        if !live || pinned_sids.contains(&(src as u32)) {
            continue;
        }
        let dst = str_map[src] as usize;
        if dst != src {
            arena.strings.swap(dst, src);
        }
        let slot = &arena.strings[dst];
        arena.str_descs[dst] = JitStrDesc { ptr: slot.as_ptr(), len: slot.len() };
    }
    arena.clear_free_str_slots();
    for idx in compact_dst_end..new_str_len {
        if !pinned_sids.contains(&(idx as u32)) {
            let slot = &mut arena.strings[idx];
            slot.clear();
            slot.shrink_to(256);
            arena.str_descs[idx] = JitStrDesc { ptr: slot.as_ptr(), len: 0 };
            arena.push_free_str_slot(idx as u32);
        }
    }
    for slot in &mut arena.strings[new_str_len..old_str_len] {
        slot.clear();
        slot.shrink_to(256);
    }
    arena.strings_len = new_str_len;
    arena.const_str_hashes.truncate(dedup);
    arena.const_str_lookup.clear();
    arena.clear_short_str_intern();
    arena.single_byte_vals.fill(0);
    arena.grammar_scratch.invalidate_interns();
    arena.bump_desc_epoch();

    let mut dst_i = 0usize;
    for (src, &live) in marks.boxed_ints.iter().enumerate() {
        if live {
            arena.boxed_ints[dst_i] = arena.boxed_ints[src];
            dst_i += 1;
        }
    }
    arena.boxed_ints.truncate(new_int_len);
    arena.boxed_int_arg_slots = [u32::MAX; 3];
    arena.boxed_int_arg_cursor = 0;
}

fn compact_objects_and_roots(
    arena: &mut GeneralHostArena,
    marks: &MarkSets,
    remap: &RemapTables,
    lens: (usize, usize, usize, usize),
    host_mod_tables: &mut HashMap<String, u32>,
) {
    let (new_tbl_len, new_cls_len, new_coro_len, new_iter_len) = lens;
    let mut dst_c = 0usize;
    for (src, &live) in marks.closures.iter().enumerate() {
        if live {
            if dst_c != src {
                arena.closures.swap(dst_c, src);
            }
            dst_c += 1;
        }
    }
    arena.closures.truncate(new_cls_len);

    let mut dst_co = 0usize;
    for (src, &live) in marks.coroutines.iter().enumerate() {
        if live {
            if dst_co != src {
                arena.coroutines.swap(dst_co, src);
            }
            let co = &mut arena.coroutines[dst_co];
            co.func = remap.remap_val(co.func);
            co.caller_coro = co.caller_coro.map(|p| remap.coro_map[p as usize]);
            co.error_val = co.error_val.map(|v| remap.remap_val(v));
            for tv in &mut co.transfer_vals {
                *tv = remap.remap_val(*tv);
            }
            for ca in &mut co.saved_call_args {
                *ca = remap.remap_val(*ca);
            }
            for ta in &mut co.saved_c_temp_args {
                *ta = remap.remap_val(*ta);
            }
            co.hook_fn = remap.remap_val(co.hook_fn);
            for htv in &mut co.saved_hook_transfer_vals {
                *htv = remap.remap_val(*htv);
            }
            for fm in &mut co.saved_frame_meta {
                if fm.func_val != 0 && fm.func_val != DYN_NIL {
                    fm.func_val = remap.remap_val(fm.func_val);
                }
            }
            for entry in &mut co.saved_tbc_stack {
                entry.val = remap.remap_val(entry.val);
            }
            for rf in &mut co.saved_ret_frames {
                rf.first = remap.remap_val(rf.first);
                for v in &mut rf.extra {
                    *v = remap.remap_val(*v);
                }
            }
            dst_co += 1;
        }
    }
    arena.coroutines_len = new_coro_len;
    arena.free_coro_slots.clear();

    sweep_dead_userdata(arena, &marks.userdata);
    self::mark_weak::sweep_dead_line_iters(arena, &marks.line_iters);
    for ud in &mut arena.userdata {
        if ud.alive {
            ud.metatable = ud.metatable.map(|mt| remap.tbl_map[mt as usize]);
            ud.user_value = remap.remap_val(ud.user_value);
        }
    }

    compact_iters(arena, marks, remap, new_iter_len);
    for (idx, uv) in arena.upvalues.iter_mut().enumerate() {
        *uv = if marks.upvalues[idx] { remap.remap_val(*uv) } else { DYN_NIL };
    }
    compact_tables(arena, marks, remap, new_tbl_len);
    remap_arena_root_slots(arena, remap, host_mod_tables);
}

fn remap_arena_root_slots(
    arena: &mut GeneralHostArena,
    remap: &RemapTables,
    host_mod_tables: &mut HashMap<String, u32>,
) {
    arena.global_env_table_id = arena.global_env_table_id.map(|id| remap.tbl_map[id as usize]);
    for slot in &mut arena.stdlib_tables {
        *slot = slot.map(|id| remap.tbl_map[id as usize]);
    }
    arena.string_metatable_id = arena.string_metatable_id.map(|id| remap.tbl_map[id as usize]);
    for slot in &mut arena.type_metatables {
        *slot = slot.map(|id| remap.tbl_map[id as usize]);
    }
    if let Some(ref mut vm) = arena.vm_modules {
        vm.package_table_id = vm.package_table_id.map(|id| remap.tbl_map[id as usize]);
        vm.package_loaded_id = vm.package_loaded_id.map(|id| remap.tbl_map[id as usize]);
        vm.package_preload_id = vm.package_preload_id.map(|id| remap.tbl_map[id as usize]);
        vm.package_searchers_id = vm.package_searchers_id.map(|id| remap.tbl_map[id as usize]);
    }
    arena.debug_registry_id = arena.debug_registry_id.map(|id| remap.tbl_map[id as usize]);
    if let Some(ref mut io_st) = arena.io_state {
        io_st.file_mt_id = remap.tbl_map[io_st.file_mt_id as usize];
        io_st.io_table_id = io_st.io_table_id.map(|id| remap.tbl_map[id as usize]);
        io_st.stdin_val = remap.remap_val(io_st.stdin_val);
        io_st.stdout_val = remap.remap_val(io_st.stdout_val);
        io_st.stderr_val = remap.remap_val(io_st.stderr_val);
        io_st.default_input = remap.remap_val(io_st.default_input);
        io_st.default_output = remap.remap_val(io_st.default_output);
        for it in &mut io_st.line_iters {
            if it.alive {
                it.file_val = remap.remap_val(it.file_val);
                for fv in &mut it.formats {
                    *fv = remap.remap_val(*fv);
                }
            }
        }
    }
    for slot in &mut arena.host_module_tables {
        *slot = slot.map(|id| remap.tbl_map[id as usize]);
    }
    for tid in host_mod_tables.values_mut() {
        *tid = remap.tbl_map[*tid as usize];
    }
    for tid in &mut arena.vm_host_mod_tids {
        *tid = remap.tbl_map[*tid as usize];
    }
    for root in &mut arena.wasm_frame_roots {
        *root = remap.remap_val(*root);
    }
    for hv in &mut arena.host_handles {
        if *hv != DYN_NIL {
            *hv = remap.remap_val(*hv);
        }
    }
    for obj in &mut arena.finalizable_objs {
        *obj = remap.remap_val(*obj);
    }
    arena.gc_state.hook_fn = remap.remap_val(arena.gc_state.hook_fn);
    for tv in &mut arena.gc_state.hook_transfer_vals {
        *tv = remap.remap_val(*tv);
    }
    for ca in &mut arena.gc_state.c_temp_args {
        *ca = remap.remap_val(*ca);
    }
    for (_, val) in &mut arena.gc_state.setlocal_pinned_old {
        *val = remap.remap_val(*val);
    }
    let fdepth = arena.call_depth.min(arena.frame_meta.len());
    for fm in &mut arena.frame_meta[..fdepth] {
        if fm.func_val != 0 && fm.func_val != DYN_NIL {
            fm.func_val = remap.remap_val(fm.func_val);
        }
    }
    for entry in &mut arena.tbc_stack {
        entry.val = remap.remap_val(entry.val);
    }
    for rf in &mut arena.saved_ret_frames {
        rf.first = remap.remap_val(rf.first);
        for v in &mut rf.extra {
            *v = remap.remap_val(*v);
        }
    }
}

fn compact_iters(
    arena: &mut GeneralHostArena,
    marks: &MarkSets,
    remap: &RemapTables,
    new_iter_len: usize,
) {
    let mut dst_it = 0usize;
    for (src, &live) in marks.iters.iter().enumerate() {
        if live {
            if dst_it != src {
                arena.iters.swap(dst_it, src);
            }
            match &mut arena.iters[dst_it] {
                JitIterState::Free => {}
                JitIterState::Table { table_id, .. } => {
                    if *table_id != u32::MAX {
                        *table_id = remap.tbl_map[*table_id as usize];
                    }
                }
                JitIterState::Gmatch { str_id, pat_id, .. } => {
                    *str_id = remap.str_map[*str_id as usize];
                    *pat_id = remap.str_map[*pat_id as usize];
                }
                JitIterState::CustomPairs { iter_fn, state, ctrl_var, .. } => {
                    *iter_fn = remap.remap_val(*iter_fn);
                    *state = remap.remap_val(*state);
                    *ctrl_var = remap.remap_val(*ctrl_var);
                }
            }
            dst_it += 1;
        }
    }
    arena.iters.truncate(new_iter_len);
    arena.free_iter_slots.clear();
}

fn compact_tables(
    arena: &mut GeneralHostArena,
    marks: &MarkSets,
    remap: &RemapTables,
    new_tbl_len: usize,
) {
    let mut active_iter_tables = HashSet::new();
    for iter in &arena.iters {
        if let JitIterState::Table { table_id, .. } = *iter {
            if table_id != u32::MAX {
                active_iter_tables.insert(table_id);
            }
        }
    }
    let mut dst_t = 0usize;
    for (src, &live) in marks.tables.iter().enumerate().take(arena.tables_len) {
        if live {
            if dst_t != src {
                arena.tables.swap(dst_t, src);
                if dst_t < arena.table_headers.len() && src < arena.table_headers.len() {
                    arena.table_headers.swap(dst_t, src);
                }
            }
            let tbl = &mut arena.tables[dst_t];
            tbl.metatable = tbl.metatable.map(|mt| remap.tbl_map[mt as usize]);
            tbl.mm_index = remap.remap_val(tbl.mm_index);
            for slot in &mut tbl.mm_arith {
                *slot = remap.remap_val(*slot);
            }
            for elem in &mut tbl.array {
                *elem = remap.remap_val(*elem);
            }
            if active_iter_tables.contains(&(dst_t as u32)) {
                let mut dead = 0u32;
                for entry in &mut tbl.map {
                    if entry.val != DYN_NIL && entry.key != TOMBSTONE_KEY {
                        entry.key = remap.remap_val(entry.key);
                        entry.val = remap.remap_val(entry.val);
                    } else {
                        entry.key = TOMBSTONE_KEY;
                        entry.val = DYN_NIL;
                        dead = dead.saturating_add(1);
                    }
                }
                tbl.tombstones = dead;
            } else {
                for entry in &mut tbl.map {
                    if entry.val != DYN_NIL && entry.key != TOMBSTONE_KEY {
                        entry.key = remap.remap_val(entry.key);
                        entry.val = remap.remap_val(entry.val);
                    }
                }
                tbl.map.retain(|e| e.val != DYN_NIL && e.key != TOMBSTONE_KEY);
                tbl.tombstones = 0;
            }
            dst_t += 1;
        }
    }
    for tid in new_tbl_len..arena.tables_len {
        let slot = &mut arena.tables[tid];
        slot.array.clear();
        slot.map.clear();
        slot.map_index.clear();
        slot.has_sparse_tail = false;
        slot.array_high_water = 0;
        slot.metatable = None;
        slot.mm_index = DYN_NIL;
        slot.mm_arith = [DYN_NIL; 7];
        slot.has_protected_mt = false;
        slot.flags = 0;
        slot.has_dyn_str_key = false;
        slot.has_int_map_keys = false;
        slot.tombstones = 0;
        slot.map_version = 0;
        if let Some(hdr) = arena.table_headers.get_mut(tid) {
            hdr.array_dense_len = 0;
            hdr.array_len = 0;
        }
    }
    arena.tables_len = new_tbl_len;
    for tid in 0..new_tbl_len {
        let is_mt = (arena.tables[tid].flags & TBL_FLAG_IS_METATABLE) != 0;
        arena.rebuild_table_map_index(tid as u32);
        arena.refresh_table_mm_cache(tid as u32);
        if is_mt {
            arena.mark_table_as_metatable(tid as u32);
        }
        arena.sync_table_header(tid as u32);
    }
}
