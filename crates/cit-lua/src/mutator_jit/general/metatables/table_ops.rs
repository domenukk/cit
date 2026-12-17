//! Fast table-constructor, array-append, multi-concat, closure/upvalue, generic-`for`, and
//! copy-on-write `bit_patch` runtime helpers for [`super`].

use super::super::fast_types::ENV_DIRTY_BASE;
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
use super::super::fast_types::{INVALID_CACHE_TAG, TBL_FLAG_READONLY};
#[cfg(feature = "jit")]
use super::super::runtime::update_ctx_table_cache;
use super::super::runtime::{ctx_and_arena, raise_dynamic_error, table_key_to_val};
use super::super::runtime_builtins::env_and_loader::{
    invoke_overridden_builtin, lookup_overridden_builtin, seed_package_into_global_env,
};
use super::super::runtime_builtins::GeneralBuiltin;
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
use super::super::table_index::record_ctx_map_slot_hint;
use super::super::utf8_lib::step_special_iter;
use super::super::{
    decode_tag, make_tagged, GeneralHostArena, JitClosure, JitIterState, DYN_NIL, KIND_CLOSURE,
    KIND_TABLE,
};
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
use super::super::{JitTableKey, KIND_STR};
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
use super::jit_gen_setmetatable;
use super::{get_metamethod, invoke_metamethod, CLOSURE_INST_BIT};
use crate::jit::mutator_jit::JitMutatorContext;

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
#[inline]
fn populate_const_str_record(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    pairs: &[(u32, u64)],
) -> u64 {
    let (tid, tagged) = arena.alloc_table();
    if tagged == DYN_NIL {
        ctx.check_arena_oom(arena);
        return DYN_NIL;
    }
    for &(sid, val) in pairs {
        if val != DYN_NIL {
            let (pos_opt, _) = arena.table_map_set_with_pos(tid, JitTableKey::Str(sid), val);
            arena.update_table_mm_cache(tid, sid, val);
            if let Some(pos) = pos_opt {
                record_ctx_map_slot_hint(ctx, sid, pos);
            }
        }
    }
    arena.sync_table_header(tid);
    ctx.sync_arena_descriptors(arena);
    ctx.check_arena_oom(arena);
    tagged
}

/// Instantiate a pre-lowered [`super::super::StaticTableTemplate`] tree into `arena` in one call.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) extern "C" fn jit_gen_static_table_new(
    ctx_ptr: *mut JitMutatorContext,
    template_id: u64,
) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, arena)) = (unsafe { super::super::runtime::ctx_and_arena_fast(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let out = instantiate_static_template(ctx, arena, template_id as usize);
    ctx.sync_arena_descriptors(arena);
    ctx.check_arena_oom(arena);
    out
}

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
fn eval_static_const_val(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    v: super::super::StaticConstVal,
) -> u64 {
    use super::super::StaticConstVal;
    match v {
        StaticConstVal::Nil => DYN_NIL,
        StaticConstVal::Bool(b) => {
            if b {
                super::super::DYN_TRUE
            } else {
                super::super::DYN_FALSE
            }
        }
        StaticConstVal::Int(i) => arena.alloc_int(i),
        StaticConstVal::FloatBits(bits) => arena.alloc_float(f64::from_bits(bits)),
        StaticConstVal::Str(sid) => make_tagged(KIND_STR, sid),
        StaticConstVal::Table(sub_id) => instantiate_static_template(ctx, arena, sub_id as usize),
    }
}

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
fn instantiate_static_template(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    tmpl_idx: usize,
) -> u64 {
    let Some(tmpl) = arena.static_tables.get(tmpl_idx).cloned() else {
        return DYN_NIL;
    };
    let mut arr_vals = Vec::with_capacity(tmpl.array.len());
    for item in tmpl.array {
        arr_vals.push(eval_static_const_val(ctx, arena, item));
    }
    let mut map_vals = Vec::with_capacity(tmpl.map.len());
    for (k, v) in tmpl.map {
        let kv = eval_static_const_val(ctx, arena, k);
        let vv = eval_static_const_val(ctx, arena, v);
        if vv != DYN_NIL {
            if let Some(tkey) = super::super::runtime::val_to_table_key(arena, kv) {
                map_vals.push((tkey, vv));
            }
        }
    }
    let (tid, tagged) = arena.alloc_table();
    if tagged == DYN_NIL {
        return DYN_NIL;
    }
    push_ctor_array_vals(arena, tid, &arr_vals);
    for (tkey, vv) in map_vals {
        let (pos_opt, _) = arena.table_map_set_with_pos(tid, tkey, vv);
        if let JitTableKey::Str(sid) = tkey {
            arena.update_table_mm_cache(tid, sid, vv);
            if let Some(pos) = pos_opt {
                if (sid as usize) < arena.dedup_const_str_count {
                    record_ctx_map_slot_hint(ctx, sid, pos);
                }
            }
        }
    }
    arena.sync_table_header(tid);
    update_ctx_table_cache(ctx, arena, tid);
    tagged
}

/// Allocate a 1-field `ConstStr` map table `{ [sid] = v1 }` in one call.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) extern "C" fn jit_gen_table_new_map1(
    ctx_ptr: *mut JitMutatorContext,
    sid: u64,
    v1: u64,
) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    populate_const_str_record(ctx, arena, &[(sid as u32, v1)])
}

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
fn push_ctor_array_vals(arena: &mut GeneralHostArena, tid: u32, vals: &[u64]) {
    let cur_len = arena.tables[tid as usize].array.len();
    let target = cur_len.saturating_add(vals.len());
    if arena.reserve_table_array_len(tid, target, target).is_none() {
        return;
    }
    let tbl = &mut arena.tables[tid as usize];
    tbl.array.reserve(vals.len());
    let mut dense = 0u32;
    let mut last_non_nil = 0u32;
    let mut all_non_nil = true;
    let mut has_sparse_tail = false;
    for (idx, &v) in vals.iter().enumerate() {
        tbl.array.push(v);
        if v != DYN_NIL {
            last_non_nil = (idx + 1).min(u32::MAX as usize) as u32;
        }
        if all_non_nil {
            if v != DYN_NIL {
                dense += 1;
            } else {
                all_non_nil = false;
            }
        } else if v != DYN_NIL {
            has_sparse_tail = true;
        }
    }
    tbl.has_sparse_tail = has_sparse_tail;
    tbl.array_high_water = last_non_nil;
    arena.set_table_dense_len(tid, dense);
}

/// Allocate a 1..=4-element array table `{ v0, ... }` in one call (`count` in `1..=4`).
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) extern "C" fn jit_gen_table_new_arr_small(
    ctx_ptr: *mut JitMutatorContext,
    count: u64,
    v0: u64,
    v1: u64,
    v2: u64,
    v3: u64,
) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let (tid, tagged) = arena.alloc_table();
    if tagged == DYN_NIL {
        ctx.check_arena_oom(arena);
        return DYN_NIL;
    }
    let all = [v0, v1, v2, v3];
    let n = (count as usize).min(4);
    push_ctor_array_vals(arena, tid, &all[..n]);
    arena.sync_table_header(tid);
    update_ctx_table_cache(ctx, arena, tid);
    ctx.sync_arena_descriptors(arena);
    tagged
}

/// Allocate a hybrid table `{ [sid] = mv, v0, ... }` (`packed = sid | (arr_cnt << 32)`, `arr_cnt` in `1..=3`).
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) extern "C" fn jit_gen_table_new_arr_map1(
    ctx_ptr: *mut JitMutatorContext,
    packed_sid_cnt: u64,
    mv: u64,
    v0: u64,
    v1: u64,
    v2: u64,
) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let (tid, tagged) = arena.alloc_table();
    if tagged == DYN_NIL {
        ctx.check_arena_oom(arena);
        return DYN_NIL;
    }
    let sid = packed_sid_cnt as u32;
    let cnt = ((packed_sid_cnt >> 32) as usize).min(3);
    let all = [v0, v1, v2];
    push_ctor_array_vals(arena, tid, &all[..cnt]);
    if mv != DYN_NIL {
        let (pos_opt, _) = arena.table_map_set_with_pos(tid, JitTableKey::Str(sid), mv);
        arena.update_table_mm_cache(tid, sid, mv);
        if let Some(pos) = pos_opt {
            record_ctx_map_slot_hint(ctx, sid, pos);
        }
    }
    arena.sync_table_header(tid);
    ctx.sync_arena_descriptors(arena);
    ctx.check_arena_oom(arena);
    tagged
}

/// Allocate a 2-field map table `{ [k1] = v1, [k2] = v2 }` with constant string keys in one call.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) extern "C" fn jit_gen_table_new_map2(
    ctx_ptr: *mut JitMutatorContext,
    k1: u64,
    v1: u64,
    k2: u64,
    v2: u64,
) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let s1 = decode_tag(k1).and_then(|(k, s)| (k == KIND_STR).then_some(s));
    let s2 = decode_tag(k2).and_then(|(k, s)| (k == KIND_STR).then_some(s));
    match (s1, s2) {
        (Some(a), Some(b)) => populate_const_str_record(ctx, arena, &[(a, v1), (b, v2)]),
        (Some(a), None) => populate_const_str_record(ctx, arena, &[(a, v1)]),
        (None, Some(b)) => populate_const_str_record(ctx, arena, &[(b, v2)]),
        (None, None) => populate_const_str_record(ctx, arena, &[]),
    }
}

/// Allocate a 3-field `ConstStr` map table (`packed_s12 = s1 | (s2 << 32)`) in one call.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) extern "C" fn jit_gen_table_new_map3(
    ctx_ptr: *mut JitMutatorContext,
    packed_s12: u64,
    s3: u64,
    v1: u64,
    v2: u64,
    v3: u64,
) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let (s1, s2, s3u) = (packed_s12 as u32, (packed_s12 >> 32) as u32, s3 as u32);
    populate_const_str_record(ctx, arena, &[(s1, v1), (s2, v2), (s3u, v3)])
}

/// Allocate a 4-field `ConstStr` map table (`packed_s12`, `packed_s34`) in one call.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) extern "C" fn jit_gen_table_new_map4(
    ctx_ptr: *mut JitMutatorContext,
    packed_s12: u64,
    packed_s34: u64,
    v1: u64,
    v2: u64,
    v3: u64,
    v4: u64,
) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let (s1, s2) = (packed_s12 as u32, (packed_s12 >> 32) as u32);
    let (s3, s4) = (packed_s34 as u32, (packed_s34 >> 32) as u32);
    populate_const_str_record(ctx, arena, &[(s1, v1), (s2, v2), (s3, v3), (s4, v4)])
}

/// Allocate a 2-field map table `{ [k1] = v1, [k2] = v2 }` and attach `mt_val` in one call.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) extern "C" fn jit_gen_table_new_map2_mt(
    ctx_ptr: *mut JitMutatorContext,
    k1: u64,
    v1: u64,
    k2: u64,
    v2: u64,
    mt_val: u64,
) -> u64 {
    let tagged = jit_gen_table_new_map2(ctx_ptr, k1, v1, k2, v2);
    if mt_val == DYN_NIL || tagged == DYN_NIL {
        return tagged;
    }
    if let (Some((KIND_TABLE, tid)), Some((KIND_TABLE, mt_id))) =
        (decode_tag(tagged), decode_tag(mt_val))
    {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
            if (tid as usize) < arena.tables_len && (mt_id as usize) < arena.tables_len {
                arena.mark_table_as_metatable(mt_id);
                arena.tables[tid as usize].metatable = Some(mt_id);
                super::maybe_register_finalizable_table(arena, tid, mt_id);
                arena.sync_table_header(tid);
                ctx.sync_arena_descriptors(arena);
                return tagged;
            }
        }
    }
    jit_gen_setmetatable(ctx_ptr, tagged, mt_val)
}

/// Allocate a fresh upvalue cell in `arena.upvalues` for frame- or loop-local upvalue `upval_id`.
pub(crate) extern "C" fn jit_gen_alloc_local_upval(ctx_ptr: *mut JitMutatorContext, upval_id: u64) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return;
    };
    if arena.upvalues.len() >= arena.max_arena_upvalues() || arena.oom_raised {
        arena.raise_arena_oom();
        ctx.check_arena_oom(arena);
        return;
    }
    let new_cell = arena.upvalues.len() as u32;
    arena.upvalues.push(DYN_NIL);
    if let Some(slot) = arena.upval_remap.get_mut(upval_id as usize) {
        arena.upval_trail.push((upval_id as u32, *slot));
        *slot = new_cell;
    }
    ctx.sync_arena_descriptors(arena);
}

/// Instantiate a Lua closure for `proto_id`, snapshotting only the dynamic upvalues captured by
/// `proto_id` (returning a raw `KIND_CLOSURE(proto_id)` with zero `CLOSURE_INST_BIT` whenever no
/// dynamic local upvalue cells are captured).
pub(crate) extern "C" fn jit_gen_closure_new(
    ctx_ptr: *mut JitMutatorContext,
    proto_id: u64,
) -> u64 {
    let pid = proto_id as u32;
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return make_tagged(KIND_CLOSURE, pid);
    };
    let has_vm_upvals = arena.is_vm_mode
        && arena.proto_captured_upvals.get(pid as usize).is_some_and(|u| !u.is_empty());
    if !has_vm_upvals && arena.upval_trail.is_empty() && arena.fast_bound_upval_depth == 0 {
        return make_tagged(KIND_CLOSURE, pid);
    }
    let upvals: Vec<(u32, u32)> = match arena.proto_captured_upvals.get(pid as usize) {
        Some(req) if req.is_empty() => return make_tagged(KIND_CLOSURE, pid),
        Some(req) => req
            .iter()
            .filter_map(|&u| arena.upval_remap.get(u as usize).map(|&cell| (u, cell)))
            .collect(),
        None => arena.upval_remap.iter().enumerate().map(|(u, &cell)| (u as u32, cell)).collect(),
    };
    if upvals.is_empty() {
        return make_tagged(KIND_CLOSURE, pid);
    }
    if arena.closures.len() >= arena.max_arena_items() || arena.oom_raised {
        arena.raise_arena_oom();
        ctx.check_arena_oom(arena);
        return DYN_NIL;
    }
    let idx = arena.closures.len() as u32;
    arena.closures.push(JitClosure { proto_id: pid, upvals });
    make_tagged(KIND_CLOSURE, CLOSURE_INST_BIT | idx)
}

fn register_for_in_closer(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    closer: u64,
) -> bool {
    if !super::super::is_truthy(closer) {
        ctx.last_iter_closer = DYN_NIL;
        return true;
    }
    if get_metamethod(arena, closer, b"__close").is_none() {
        ctx.last_iter_closer = DYN_NIL;
        let _ = raise_dynamic_error(ctx, arena, "variable '(for state)' got a non-closable value");
        return false;
    }
    arena.tbc_stack.push(super::super::TbcEntry { val: closer });
    ctx.last_iter_closer = closer;
    true
}

fn alloc_custom_iter_from_multi_rets(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    iter_fn: u64,
    auto_free: bool,
) -> u64 {
    let (state, ctrl_var, closer) = if ctx.multi_rets_dirty == super::super::MULTI_RET_MANY {
        (
            arena.multi_rets.first().copied().unwrap_or(DYN_NIL),
            arena.multi_rets.get(1).copied().unwrap_or(DYN_NIL),
            arena.multi_rets.get(2).copied().unwrap_or(DYN_NIL),
        )
    } else {
        (DYN_NIL, DYN_NIL, DYN_NIL)
    };
    arena.multi_rets.clear();
    ctx.multi_rets_dirty = 0;
    if auto_free && !register_for_in_closer(ctx, arena, closer) {
        return u64::MAX;
    }
    let Some(iter_id) =
        arena.alloc_iter_slot(JitIterState::CustomPairs { iter_fn, state, ctrl_var, auto_free })
    else {
        ctx.check_arena_oom(arena);
        return u64::MAX;
    };
    u64::from(iter_id)
}

/// Initialize a generic `for` iterator (`0` = loop `pairs`, `1` = loop `ipairs`, `2` = loop custom,
/// `3` = first-class `pairs()`, `4` = first-class `ipairs()`).
pub(crate) extern "C" fn jit_gen_iter_init(
    ctx_ptr: *mut JitMutatorContext,
    table: u64,
    kind: u64,
) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    if let Some(ctx) = unsafe { ctx_ptr.as_mut() } {
        ctx.last_iter_closer = DYN_NIL;
    }
    if kind == 2 {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return u64::MAX;
        };
        if let Some((KIND_CLOSURE, payload)) = decode_tag(table) {
            if (payload & super::super::utf8_lib::ITER_CLOSURE_BIT) != 0 {
                let closer = if ctx.multi_rets_dirty == super::super::MULTI_RET_MANY {
                    arena.multi_rets.get(2).copied().unwrap_or(DYN_NIL)
                } else {
                    DYN_NIL
                };
                arena.multi_rets.clear();
                ctx.multi_rets_dirty = 0;
                if !register_for_in_closer(ctx, arena, closer) {
                    return u64::MAX;
                }
                return u64::from(payload & !super::super::utf8_lib::ITER_CLOSURE_BIT);
            }
        }
        return alloc_custom_iter_from_multi_rets(ctx, arena, table, true);
    }
    let auto_free = kind < 3;
    let is_ipairs = kind == 1 || kind == 4;
    // Syntactic `for ... in pairs(t)` / `ipairs(t)` must honor `_G.pairs` / `_G.ipairs` overrides.
    if kind == 0 || kind == 1 {
        let builtin = if is_ipairs { GeneralBuiltin::Ipairs } else { GeneralBuiltin::Pairs };
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        let override_opt = unsafe { ctx_and_arena(ctx_ptr) }.and_then(|(_, _, a)| {
            ((a.env_dirty_mask & ENV_DIRTY_BASE) != 0)
                .then(|| lookup_overridden_builtin(a, builtin as u64))
                .flatten()
        });
        if let Some(ov) = override_opt {
            let iter_fn = invoke_overridden_builtin(ctx_ptr, ov, &[table]);
            // SAFETY: `ctx_ptr` remains valid after custom iterator override invocation.
            let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
                return u64::MAX;
            };
            if ctx.status != 0 {
                return u64::MAX;
            }
            return alloc_custom_iter_from_multi_rets(ctx, arena, iter_fn, true);
        }
    }
    if !is_ipairs {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        let mm_opt = unsafe { ctx_and_arena(ctx_ptr) }
            .and_then(|(_, _, a)| get_metamethod(a, table, b"__pairs"));
        if let Some(mm) = mm_opt {
            let iter_fn = invoke_metamethod(ctx_ptr, mm, &[table]);
            // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
            let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
                return u64::MAX;
            };
            return alloc_custom_iter_from_multi_rets(ctx, arena, iter_fn, auto_free);
        }
    }
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return u64::MAX;
    };
    arena.multi_rets.clear();
    ctx.multi_rets_dirty = 0;
    let Some((KIND_TABLE, tid)) = decode_tag(table) else {
        let _ =
            raise_dynamic_error(ctx, arena, "bad argument #1 to 'for iterator' (table expected)");
        return u64::MAX;
    };
    let Some(iter_id) = arena.alloc_iter_slot(JitIterState::Table {
        table_id: tid,
        is_ipairs,
        array_idx: 0,
        map_idx: 0,
        auto_free,
    }) else {
        ctx.check_arena_oom(arena);
        return u64::MAX;
    };
    u64::from(iter_id)
}

/// Release a loop-owned iterator slot when exiting a `for ... in` loop (normal exit or `break`).
pub(crate) extern "C" fn jit_gen_iter_release(ctx_ptr: *mut JitMutatorContext, iter_id: u64) {
    if iter_id == u64::MAX {
        return;
    }
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    if let Some((_, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
        arena.release_loop_iter_slot(iter_id as usize);
    }
}

/// Advance generic `for` iterator `iter_id`, returning `key` in `RAX` (or `DYN_NIL` when exhausted).
pub(crate) extern "C" fn jit_gen_iter_next(ctx_ptr: *mut JitMutatorContext, iter_id: u64) -> u64 {
    let custom_pairs_opt = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        let Some(st) = arena.iters.get(iter_id as usize).cloned() else {
            ctx.multi_rets_dirty = 0;
            return DYN_NIL;
        };
        match st {
            JitIterState::Free => {
                ctx.multi_rets_dirty = 0;
                return DYN_NIL;
            }
            JitIterState::CustomPairs { iter_fn, state, ctrl_var, .. } => {
                arena.gc_state.next_call_is_for_iter = true;
                Some((iter_fn, state, ctrl_var))
            }
            JitIterState::Gmatch { .. } => {
                let r = step_special_iter(ctx, arena, iter_id as usize);
                ctx.multi_rets_dirty = u8::from(!arena.multi_rets.is_empty());
                ctx.sync_arena_descriptors(arena);
                ctx.check_arena_oom(arena);
                return r;
            }
            JitIterState::Table { .. } => None,
        }
    };
    if let Some((iter_fn, state, ctrl_var)) = custom_pairs_opt {
        let next_k = invoke_metamethod(ctx_ptr, iter_fn, &[state, ctrl_var]);
        // SAFETY: `ctx_ptr` remains valid after custom iterator invocation on the active frame.
        if let Some((_, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
            if next_k == DYN_NIL {
                arena.release_loop_iter_slot(iter_id as usize);
            } else if let Some(JitIterState::CustomPairs { ctrl_var: cv_mut, .. }) =
                arena.iters.get_mut(iter_id as usize)
            {
                *cv_mut = next_k;
            }
        }
        return next_k;
    }
    step_table_iter(ctx_ptr, iter_id as usize)
}

fn step_table_iter(ctx_ptr: *mut JitMutatorContext, idx: usize) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let Some(JitIterState::Table { table_id, is_ipairs, array_idx, map_idx, auto_free }) =
        arena.iters.get(idx).cloned()
    else {
        ctx.multi_rets_dirty = 0;
        return DYN_NIL;
    };
    let Some(tbl) = arena.tables.get(table_id as usize) else {
        if auto_free {
            arena.release_loop_iter_slot(idx);
        }
        ctx.multi_rets_dirty = 0;
        return DYN_NIL;
    };
    if is_ipairs {
        if let Some(&v) = tbl.array.get(array_idx).filter(|&&v| v != DYN_NIL) {
            if let Some(JitIterState::Table { array_idx: ai, .. }) = arena.iters.get_mut(idx) {
                *ai = array_idx + 1;
            }
            arena.multi_rets.clear();
            arena.multi_rets.push(v);
            ctx.multi_rets_dirty = 1;
            return arena.alloc_int((array_idx + 1) as i64);
        }
        if auto_free {
            arena.release_loop_iter_slot(idx);
        } else if let Some(JitIterState::Table { table_id: tid_mut, .. }) = arena.iters.get_mut(idx)
        {
            *tid_mut = u32::MAX;
        }
        ctx.multi_rets_dirty = 0;
        return DYN_NIL;
    }
    let mut ai = array_idx;
    while ai < tbl.array.len() {
        let v = tbl.array[ai];
        ai += 1;
        if v != DYN_NIL {
            if let Some(JitIterState::Table { array_idx: a_mut, .. }) = arena.iters.get_mut(idx) {
                *a_mut = ai;
            }
            arena.multi_rets.clear();
            arena.multi_rets.push(v);
            ctx.multi_rets_dirty = 1;
            return arena.alloc_int(ai as i64);
        }
    }
    let mut mi = map_idx;
    while mi < tbl.map.len() {
        let entry = tbl.map[mi];
        mi += 1;
        if entry.val == DYN_NIL || entry.key == super::super::TOMBSTONE_KEY {
            continue;
        }
        if let Some(JitIterState::Table { array_idx: a_mut, map_idx: m_mut, .. }) =
            arena.iters.get_mut(idx)
        {
            *a_mut = ai;
            *m_mut = mi;
        }
        let tk = arena.decode_map_key(entry.key);
        arena.multi_rets.clear();
        arena.multi_rets.push(entry.val);
        ctx.multi_rets_dirty = 1;
        let k_out = table_key_to_val(arena, &tk);
        ctx.sync_arena_descriptors(arena);
        ctx.check_arena_oom(arena);
        return k_out;
    }
    if auto_free {
        arena.release_loop_iter_slot(idx);
    } else if let Some(JitIterState::Table { table_id: tid_mut, .. }) = arena.iters.get_mut(idx) {
        *tid_mut = u32::MAX;
    }
    ctx.multi_rets_dirty = 0;
    DYN_NIL
}

/// Pre-size `table.array` to `len` (`1..=256`) and refresh inline descriptors before a dense loop.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) extern "C" fn jit_gen_table_prealloc_array(
    ctx_ptr: *mut JitMutatorContext,
    table: u64,
    len: i64,
) {
    if !(1..=256).contains(&len) {
        return;
    }
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return;
    };
    let Some((KIND_TABLE, tid)) = decode_tag(table) else {
        return;
    };
    if (tid as usize) >= arena.tables_len {
        return;
    }
    let need = len as usize;
    let cur_dense = arena.table_dense_len(tid) as usize;
    let can_grow = {
        let tbl = &arena.tables[tid as usize];
        (tbl.flags & super::super::fast_types::TBL_FLAG_READONLY) == 0
            && !tbl.has_int_map_keys
            && tbl.metatable.is_none()
            && tbl.array.len() < need
    };
    let grew = if can_grow && arena.reserve_table_array_len(tid, need, need).is_some() {
        let tbl = &mut arena.tables[tid as usize];
        let was_dense = cur_dense == tbl.array.len();
        tbl.array.resize(need, super::super::encode_inline_int(0));
        if was_dense {
            tbl.has_sparse_tail = false;
            arena.set_table_dense_len(tid, need as u32);
        } else {
            arena.recompute_table_dense_len(tid);
        }
        true
    } else {
        if arena.oom_raised {
            ctx.check_arena_oom(arena);
        }
        false
    };
    if grew {
        arena.mark_table_mutated(tid);
        arena.sync_table_header(tid);
    }
    update_ctx_table_cache(ctx, arena, tid);
}

/// Maximum array length pre-reserved with `DYN_NIL` slots before a counted table loop.
#[cfg(feature = "jit")]
const MAX_RESERVE_NIL_ARRAY_LEN: i64 = 65_536;

/// Pre-reserve `len` `DYN_NIL` slots in `table.array` when `table` is a mutable, metatable-free
/// table with no hash integer keys. Does not alter observable Lua contents or `array_dense_len`;
/// when `mark_sparse_tail != 0`, sets `has_sparse_tail = true` so inline stride-fill loops can
/// store beyond `array_dense_len` without FFI fallback.
#[cfg(feature = "jit")]
pub(crate) extern "C" fn jit_gen_table_reserve_nil_array(
    ctx_ptr: *mut JitMutatorContext,
    table: u64,
    len: i64,
    mark_sparse_tail: u64,
) {
    if !(1..=MAX_RESERVE_NIL_ARRAY_LEN).contains(&len) {
        return;
    }
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return;
    };
    if arena.oom_raised || ctx.fuel <= 0 || len >= ctx.fuel {
        return;
    }
    let Some((KIND_TABLE, tid)) = decode_tag(table) else {
        return;
    };
    if (tid as usize) >= arena.tables_len {
        return;
    }
    let need = len as usize;
    if need > arena.max_arena_items() {
        return;
    }
    let max_free_slots = arena.remaining_total_bytes() >> 3;
    let changed = {
        let tbl = &mut arena.tables[tid as usize];
        let blocked = (tbl.flags
            & ((super::super::fast_types::TBL_FAST_WRITE_BLOCK_MASK as u32)
                | super::super::fast_types::TBL_FLAG_SWEPT))
            != 0;
        if !blocked && !tbl.has_int_map_keys && tbl.metatable.is_none() {
            let mut did = false;
            if tbl.array.len() < need {
                if need - tbl.array.len() > max_free_slots {
                    return;
                }
                if arena.reserve_table_array_len(tid, need, need).is_some() {
                    arena.tables[tid as usize].array.resize(need, DYN_NIL);
                    did = true;
                } else {
                    ctx.check_arena_oom(arena);
                    return;
                }
            }
            let tbl = &mut arena.tables[tid as usize];
            if mark_sparse_tail != 0 && !tbl.has_sparse_tail {
                tbl.has_sparse_tail = true;
                did = true;
            }
            did
        } else {
            false
        }
    };
    if changed {
        arena.sync_table_header(tid);
        ctx.sync_arena_descriptors(arena);
    }
    update_ctx_table_cache(ctx, arena, tid);
}

/// Return the `_G` / `_ENV` global environment table for the current execution.
pub(crate) extern "C" fn jit_gen_get_global_env(ctx_ptr: *mut JitMutatorContext) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, host, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    if let Some(gid) = arena.global_env_table_id {
        return make_tagged(KIND_TABLE, gid);
    }
    let (gid, tagged) = arena.alloc_table();
    if tagged != DYN_NIL {
        arena.global_env_table_id = Some(gid);
        crate::lua::host::seed_core_into_global_env(ctx, arena, gid);
        if arena.is_vm_mode && arena.vm_modules.is_none() {
            seed_package_into_global_env(arena, gid, None, std::collections::BTreeMap::new());
        }
        if let Some(reg) = host.host_registry {
            crate::lua::host::seed_host_bindings_into_global_env(ctx, arena, reg, gid);
        }
    }
    ctx.sync_arena_descriptors(arena);
    ctx.check_arena_oom(arena);
    tagged
}

/// Allocate a new [`super::super::JitTable`] with `cap` pre-reserved array capacity.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) extern "C" fn jit_gen_table_new_with_cap(
    ctx_ptr: *mut JitMutatorContext,
    cap: u64,
) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let (tid, tagged) = arena.alloc_table();
    if tagged == DYN_NIL {
        ctx.check_arena_oom(arena);
        return DYN_NIL;
    }
    let reserve_n = (cap as usize).min(arena.max_arena_items());
    if let Some(tbl) = arena.tables.get_mut(tid as usize) {
        if tbl.array.capacity() < reserve_n {
            tbl.array.reserve(reserve_n - tbl.array.len());
        }
    }
    arena.sync_table_header(tid);
    update_ctx_table_cache(ctx, arena, tid);
    ctx.sync_arena_descriptors(arena);
    tagged
}

/// Bulk-push 4 array elements `(v0, v1, v2, v3)` starting at 1-based `base_1based` onto table `t_val`.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) extern "C" fn jit_gen_table_push4(
    ctx_ptr: *mut JitMutatorContext,
    t_val: u64,
    base_1based: i64,
    v0: u64,
    v1: u64,
    v2: u64,
    v3: u64,
) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return;
    };
    let Some((KIND_TABLE, tid)) = decode_tag(t_val) else {
        return;
    };
    if (tid as usize) >= arena.tables_len {
        return;
    }
    if (arena.tables[tid as usize].flags & super::super::fast_types::TBL_FLAG_READONLY) != 0 {
        let _ = raise_dynamic_error(ctx, arena, "attempt to modify a read-only table");
        return;
    }
    let max_items = arena.max_arena_items();
    let cur_dense = arena.table_dense_len(tid) as usize;
    let fast_pushed = {
        let tbl = &mut arena.tables[tid as usize];
        let base0_matches = crate::lua::seq_index::LuaSeqIndex::from_1based(base_1based)
            .is_some_and(|s| s.zero_based() == tbl.array.len());
        if base0_matches
            && !tbl.has_int_map_keys
            && tbl.array.len() + 4 <= max_items
            && v0 != DYN_NIL
            && v1 != DYN_NIL
            && v2 != DYN_NIL
            && v3 != DYN_NIL
        {
            let was_dense = cur_dense == tbl.array.len();
            tbl.array.extend_from_slice(&[v0, v1, v2, v3]);
            let new_len = tbl.array.len() as u32;
            tbl.array_high_water = tbl.array_high_water.max(new_len);
            if was_dense {
                arena.set_table_dense_len(tid, new_len);
            } else {
                tbl.has_sparse_tail = true;
            }
            true
        } else {
            false
        }
    };
    if fast_pushed {
        arena.mark_table_mutated(tid);
        arena.sync_table_header(tid);
        let tbl = &arena.tables[tid as usize];
        if tbl.metatable.is_none() {
            ctx.last_table_tag = t_val;
            ctx.last_table_array_ptr = tbl.array.as_ptr();
            ctx.last_table_array_len = arena.table_dense_len(tid) as usize;
        }
        return;
    }
    for (off, v) in [v0, v1, v2, v3].into_iter().enumerate() {
        let key_dyn = arena.alloc_int(base_1based + (off as i64));
        super::super::runtime::raw_table_set_val(ctx, arena, tid, key_dyn, v);
    }
}

/// Fast path for `t[#t + 1] = val` 1-based array append, supporting hybrid array+record tables.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) extern "C" fn jit_gen_table_append_one(
    ctx_ptr: *mut JitMutatorContext,
    t_val: u64,
    val: u64,
) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return;
    };
    if let Some((KIND_TABLE, tid)) = decode_tag(t_val) {
        if (tid as usize) < arena.tables_len
            && (arena.tables[tid as usize].flags & TBL_FLAG_READONLY) != 0
        {
            let _ = raise_dynamic_error(ctx, arena, "attempt to modify a read-only table");
            return;
        }
        if (tid as usize) < arena.tables_len && arena.tables[tid as usize].metatable.is_none() {
            let max_items = arena.max_arena_items();
            let cur_dense = arena.table_dense_len(tid) as usize;
            let fast_ok = {
                let tbl = &mut arena.tables[tid as usize];
                if val != DYN_NIL && !tbl.has_int_map_keys && !tbl.has_sparse_tail {
                    if cur_dense < tbl.array.len() {
                        tbl.array[cur_dense] = val;
                        arena.set_table_dense_len(tid, (cur_dense + 1) as u32);
                        true
                    } else if tbl.array.len() < max_items {
                        let cur_len = tbl.array.len();
                        let doubled = if cur_len == 0 {
                            super::super::fast_types::INITIAL_ARRAY_GROW_LEN
                        } else {
                            cur_len.saturating_mul(2)
                        };
                        let desired = doubled.min(max_items).max(cur_dense + 1);
                        let Some(new_len) =
                            arena.reserve_table_array_len(tid, cur_dense + 1, desired)
                        else {
                            ctx.check_arena_oom(arena);
                            return;
                        };
                        let tbl = &mut arena.tables[tid as usize];
                        tbl.array.resize(new_len, DYN_NIL);
                        tbl.array[cur_dense] = val;
                        arena.set_table_dense_len(tid, (cur_dense + 1) as u32);
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            };
            if fast_ok {
                arena.mark_table_mutated(tid);
                arena.sync_table_header(tid);
                if ctx.last_table_tag == t_val || ctx.last_table_tag == INVALID_CACHE_TAG {
                    let tbl = &arena.tables[tid as usize];
                    ctx.last_table_tag = t_val;
                    ctx.last_table_array_ptr = tbl.array.as_ptr();
                    ctx.last_table_array_len = arena.table_dense_len(tid) as usize;
                }
                return;
            }
            let next_k = arena.alloc_int(arena.table_border_len(tid) + 1);
            super::super::runtime::raw_table_set_val(ctx, arena, tid, next_k, val);
            return;
        }
    }
    let len_v = super::super::runtime::jit_gen_unary(ctx_ptr, 2, t_val);
    let key_v =
        super::super::runtime::jit_gen_arith(ctx_ptr, 0, len_v, super::super::encode_inline_int(1));
    super::super::runtime::jit_gen_table_set(ctx_ptr, t_val, key_v, val);
}

/// Direct leaf helper for `luafl.bit_patch(buf, bit_off, bit_width, val)`.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) extern "C" fn jit_gen_bit_patch_fast(
    ctx_ptr: *mut JitMutatorContext,
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let get_i = |a: &GeneralHostArena, v: u64| {
        super::super::decode_inline_int(v)
            .unwrap_or_else(|| super::super::runtime::coerce_to_int(a, v).unwrap_or(0))
    };
    let (bit_off, bit_width, val) = (get_i(arena, a1), get_i(arena, a2), get_i(arena, a3));
    let next_v = arena.alloc_int(bit_off.wrapping_add(bit_width));
    arena.multi_rets.clear();
    arena.multi_rets.push(next_v);
    ctx.multi_rets_dirty = 1;
    if let Some((KIND_STR, idx)) = decode_tag(a0) {
        let s_idx = idx as usize;
        if s_idx < arena.strings_len && !arena.oom_raised {
            let new_idx = arena.strings_len;
            if new_idx < arena.strings.len() && new_idx < arena.max_arena_items() && s_idx < new_idx
            {
                arena.strings_len = new_idx + 1;
                {
                    let (left, right) = arena.strings.split_at_mut(new_idx);
                    right[0].clear();
                    right[0].extend_from_slice(&left[s_idx]);
                    let _ = crate::jit::mutator_jit::lua_module_loader::lua_bit_patch_slice(
                        &mut right[0],
                        bit_off,
                        bit_width,
                        val,
                    );
                }
                arena.sync_str_desc(new_idx);
                ctx.sync_arena_descriptors(arena);
                return make_tagged(KIND_STR, new_idx as u32);
            }
        }
    }
    let mut s = super::super::runtime::format_dyn_val_bytes(arena, a0);
    let _ = crate::jit::mutator_jit::lua_module_loader::lua_bit_patch_slice(
        &mut s, bit_off, bit_width, val,
    );
    let res = arena.alloc_owned_bytes(s);
    ctx.sync_arena_descriptors(arena);
    ctx.check_arena_oom(arena);
    res
}

#[inline]
pub(crate) fn unwind_upval_trail(arena: &mut GeneralHostArena, trail_base: usize) {
    while arena.upval_trail.len() > trail_base {
        if let Some((uid, old_cell)) = arena.upval_trail.pop() {
            if let Some(slot) = arena.upval_remap.get_mut(uid as usize) {
                *slot = old_cell;
            }
        }
    }
}

/// Fast leaf helper unwinding open frame/loop upvalue cells back to `trail_mark` on sub-function exit.
pub(crate) extern "C" fn jit_gen_unwind_upval_trail(
    ctx_ptr: *mut JitMutatorContext,
    trail_mark: u64,
) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, arena)) = (unsafe { super::super::runtime::ctx_and_arena_fast(ctx_ptr) }) else {
        return;
    };
    unwind_upval_trail(arena, trail_mark as usize);
    ctx.upval_trail_len = arena.upval_trail.len().min(u32::MAX as usize) as u32;
    ctx.upval_remap_ptr = arena.upval_remap.as_ptr();
}
