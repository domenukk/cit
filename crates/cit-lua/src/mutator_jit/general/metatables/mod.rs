//! Lua 5.4 Metatable and Metamethod dispatch (`boajit::jit::mutator_jit::general::metatables`).
//!
//! Supports `setmetatable`, `getmetatable` (including `__metatable` protection), `__index`
//! (table and function chains), `__newindex` (table and function chains), `__call`, `__tostring`,
//! `__name`, `__len`, `__unm`, `__bnot`, arithmetic (`__add`..`__pow`), bitwise (`__band`..`__shr`),
//! `__concat`, comparisons (`__eq`, `__lt`, `__le`), `__pairs`, and `<close>` (`__close`).

mod concat_ops;
mod table_ops;
mod tbc;

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) use self::concat_ops::{
    jit_gen_concat2_inplace, jit_gen_concat3, jit_gen_concat4, jit_gen_concat_inplace,
};
pub(crate) use self::concat_ops::{try_concat_strs_single_copy, SingleCopyConcat};
#[cfg(feature = "jit")]
pub(crate) use self::table_ops::jit_gen_table_reserve_nil_array;
pub(crate) use self::table_ops::{
    jit_gen_alloc_local_upval, jit_gen_closure_new, jit_gen_get_global_env, jit_gen_iter_init,
    jit_gen_iter_next, jit_gen_iter_release, jit_gen_unwind_upval_trail, unwind_upval_trail,
};
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) use self::table_ops::{
    jit_gen_bit_patch_fast, jit_gen_static_table_new, jit_gen_table_append_one,
    jit_gen_table_new_arr_map1, jit_gen_table_new_arr_small, jit_gen_table_new_map1,
    jit_gen_table_new_map2, jit_gen_table_new_map2_mt, jit_gen_table_new_map3,
    jit_gen_table_new_map4, jit_gen_table_new_with_cap, jit_gen_table_prealloc_array,
    jit_gen_table_push4,
};
pub(crate) use self::tbc::{
    eval_restore_rets, eval_save_rets, eval_tbc_mark, jit_gen_close_var, unwind_tbc_stack,
    unwind_tbc_stack_with_msgh,
};

use super::fast_types::{TBL_FLAG_FINALIZABLE, TBL_FLAG_READONLY};
use super::runtime::{
    ctx_and_arena, jit_gen_call, jit_gen_call_reg, raise_dynamic_error, update_ctx_table_cache,
    val_to_table_key,
};
use super::{
    decode_dyn, decode_tag, is_truthy, make_tagged, DecodedDynVal, GeneralHostArena, JitTableKey,
    DYN_NIL, KIND_BOOL, KIND_BOXED_INT, KIND_CLOSURE, KIND_NIL, KIND_STR, KIND_TABLE, KIND_THREAD,
    KIND_USERDATA,
};
use crate::jit::mutator_jit::{HostBufferContext, JitMutatorContext};

/// Maximum metatable `__index` / `__newindex` / `__call` delegation depth before raising an error.
pub const MAX_META_DEPTH: usize = 2_000;

/// High payload bit in `KIND_CLOSURE` indicating an allocated `JitClosure` in `arena.closures`.
pub const CLOSURE_INST_BIT: u32 = 0x2000_0000;

/// Standard library namespace index for `string` (`crate::lua::host::stdlib_namespace_id("string")`).
const STDLIB_STRING_NS_ID: u32 = 0;

/// Perform a raw lookup of byte-string key `key_bytes` in table `tid` without allocating.
#[inline]
#[must_use]
pub fn raw_table_get_by_bytes(arena: &GeneralHostArena, tid: u32, key_bytes: &[u8]) -> u64 {
    if (tid as usize) >= arena.tables_len {
        return DYN_NIL;
    }
    arena.table_map_get_by_bytes(tid, key_bytes)
}

/// Perform a raw lookup of `DynVal` `key` in table `tid` without invoking `__index`.
#[inline]
#[must_use]
pub(crate) fn raw_table_get_val(
    arena: &mut GeneralHostArena,
    _host: &HostBufferContext<'_>,
    tid: u32,
    key: u64,
) -> u64 {
    if (tid as usize) >= arena.tables_len {
        return DYN_NIL;
    }
    let Some(tkey) = val_to_table_key(arena, key) else {
        return DYN_NIL;
    };
    if let JitTableKey::Int(idx) = tkey {
        return arena.table_get_int_key(tid, idx);
    }
    arena.table_map_get(tid, tkey)
}

/// Return the metatable ID attached to `val`, if any (covering tables, userdata, strings,
/// and per-type primitive metatables installed via `debug.setmetatable`).
#[inline]
#[must_use]
pub fn get_metatable_id(arena: &GeneralHostArena, val: u64) -> Option<u32> {
    let mt = match decode_dyn(val) {
        DecodedDynVal::Float(_) | DecodedDynVal::Int48(_) => arena.type_metatables[2],
        DecodedDynVal::Tag(KIND_TABLE, tid) => {
            if (tid as usize) >= arena.tables_len {
                return None;
            }
            arena.tables.get(tid as usize).and_then(|t| t.metatable)
        }
        DecodedDynVal::Tag(KIND_USERDATA, uid) => {
            if (uid & super::fast_types::LIGHT_USERDATA_BIT) != 0 {
                arena.type_metatables[5]
            } else {
                arena.userdata.get(uid as usize).filter(|u| u.alive).and_then(|u| u.metatable)
            }
        }
        DecodedDynVal::Tag(KIND_STR, _) => arena.string_metatable_id,
        DecodedDynVal::Tag(KIND_NIL, _) => arena.type_metatables[0],
        DecodedDynVal::Tag(KIND_BOOL, _) => arena.type_metatables[1],
        DecodedDynVal::Tag(KIND_BOXED_INT, _) => arena.type_metatables[2],
        DecodedDynVal::Tag(KIND_CLOSURE, _) => arena.type_metatables[3],
        DecodedDynVal::Tag(KIND_THREAD, _) => arena.type_metatables[4],
        DecodedDynVal::Tag(_, _) => None,
    };
    mt.filter(|&id| (id as usize) < arena.tables_len)
}

/// Register `tid` in `arena.finalizable_objs` if its metatable `mt_id` carries a non-nil `__gc`
/// key and `tid` was not previously marked finalizable (Lua 5.4 §2.5.3).
#[inline]
pub(crate) fn maybe_register_finalizable_table(arena: &mut GeneralHostArena, tid: u32, mt_id: u32) {
    if (tid as usize) >= arena.tables_len {
        return;
    }
    if (arena.tables[tid as usize].flags & TBL_FLAG_FINALIZABLE) != 0 {
        return;
    }
    if raw_table_get_by_bytes(arena, mt_id, b"__gc") != DYN_NIL {
        arena.tables[tid as usize].flags |= TBL_FLAG_FINALIZABLE;
        arena.finalizable_objs.push(make_tagged(KIND_TABLE, tid));
    }
}

/// Ensure the Lua 5.4 string metatable `{ __index = string }` exists in `arena`
/// unless explicitly replaced/cleared via `debug.setmetatable`.
pub(crate) fn ensure_string_metatable(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
) -> Option<u32> {
    if arena.gc_state.string_metatable_explicit {
        return arena.string_metatable_id.filter(|&mt| (mt as usize) < arena.tables_len);
    }
    if let Some(mt_id) = arena.string_metatable_id {
        if (mt_id as usize) < arena.tables_len {
            return Some(mt_id);
        }
    }
    let string_tbl =
        crate::lua::host::ensure_stdlib_namespace_table(ctx, arena, STDLIB_STRING_NS_ID);
    if string_tbl == DYN_NIL {
        return None;
    }
    let (mt_id, mt_val) = arena.alloc_table();
    if mt_val == DYN_NIL {
        ctx.check_arena_oom(arena);
        return None;
    }
    let idx_key = arena.alloc_bytes(b"__index");
    if let Some((KIND_STR, sid)) = decode_tag(idx_key) {
        arena.table_map_set(mt_id, JitTableKey::Str(sid), string_tbl);
        arena.update_table_mm_cache(mt_id, sid, string_tbl);
    }
    const STRING_ARITH_MMS: [(&[u8], super::runtime_builtins::GeneralBuiltin); 8] = [
        (b"__add", super::runtime_builtins::GeneralBuiltin::StringArithAdd),
        (b"__sub", super::runtime_builtins::GeneralBuiltin::StringArithSub),
        (b"__mul", super::runtime_builtins::GeneralBuiltin::StringArithMul),
        (b"__div", super::runtime_builtins::GeneralBuiltin::StringArithDiv),
        (b"__idiv", super::runtime_builtins::GeneralBuiltin::StringArithIdiv),
        (b"__mod", super::runtime_builtins::GeneralBuiltin::StringArithMod),
        (b"__pow", super::runtime_builtins::GeneralBuiltin::StringArithPow),
        (b"__unm", super::runtime_builtins::GeneralBuiltin::StringArithUnm),
    ];
    for &(mm_name, builtin) in &STRING_ARITH_MMS {
        let k = arena.alloc_bytes(mm_name);
        if let Some((KIND_STR, sid)) = decode_tag(k) {
            let fn_val = make_tagged(
                KIND_CLOSURE,
                super::fast_types::BUILTIN_CLOSURE_BIT | (builtin as u32),
            );
            arena.table_map_set(mt_id, JitTableKey::Str(sid), fn_val);
            arena.update_table_mm_cache(mt_id, sid, fn_val);
        }
    }
    if !arena.is_vm_mode {
        arena.tables[mt_id as usize].flags |= TBL_FLAG_READONLY;
    }
    arena.mark_table_as_metatable(mt_id);
    arena.sync_table_header(mt_id);
    arena.string_metatable_id = Some(mt_id);
    ctx.sync_arena_descriptors(arena);
    ctx.check_arena_oom(arena);
    Some(mt_id)
}

/// Look up metamethod `mm_name` on `val`'s metatable.
#[inline]
#[must_use]
pub fn get_metamethod(arena: &GeneralHostArena, val: u64, mm_name: &[u8]) -> Option<u64> {
    let mt_id = get_metatable_id(arena, val)?;
    let mm = raw_table_get_by_bytes(arena, mt_id, mm_name);
    if mm == DYN_NIL {
        None
    } else {
        Some(mm)
    }
}

/// Look up a binary metamethod `mm_name` on `lhs`, falling back to `rhs`.
#[inline]
#[must_use]
pub fn get_binary_metamethod(
    arena: &GeneralHostArena,
    lhs: u64,
    rhs: u64,
    mm_name: &[u8],
) -> Option<u64> {
    get_metamethod(arena, lhs, mm_name).or_else(|| get_metamethod(arena, rhs, mm_name))
}

/// Invoke metamethod `mm` with `args` through `jit_gen_call_reg` (or `jit_gen_call` if `> 3` args).
pub(crate) fn invoke_metamethod(ctx_ptr: *mut JitMutatorContext, mm: u64, args: &[u64]) -> u64 {
    if args.len() <= 3 {
        let a0 = args.first().copied().unwrap_or(DYN_NIL);
        let a1 = args.get(1).copied().unwrap_or(DYN_NIL);
        let a2 = args.get(2).copied().unwrap_or(DYN_NIL);
        return jit_gen_call_reg(ctx_ptr, mm, args.len() as u64, a0, a1, a2);
    }
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    if let Some((_, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
        arena.call_args.extend_from_slice(args);
    }
    jit_gen_call(ctx_ptr, mm, args.len() as u64)
}

/// Invoke metamethod `mm` recording its short Lua event name (e.g. `"add"`, `"lt"`) for error
/// diagnostics if `mm` is not callable.
pub(crate) fn invoke_metamethod_named(
    ctx_ptr: *mut JitMutatorContext,
    mm: u64,
    mm_short: &'static str,
    args: &[u64],
) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    if let Some((_, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
        arena.gc_state.pending_mm_name = Some(mm_short);
    }
    invoke_metamethod(ctx_ptr, mm, args)
}

/// Evaluate `setmetatable(t, mt)`.
pub(crate) fn eval_setmetatable(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    let t_val = args.first().copied().unwrap_or(DYN_NIL);
    let mt_val = args.get(1).copied().unwrap_or(DYN_NIL);
    jit_gen_setmetatable(ctx_ptr, t_val, mt_val)
}

/// Direct 2-argument `extern "C"` helper for `setmetatable(t_val, mt_val)`.
pub(crate) extern "C" fn jit_gen_setmetatable(
    ctx_ptr: *mut JitMutatorContext,
    t_val: u64,
    mt_val: u64,
) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    arena.multi_rets.clear();
    ctx.multi_rets_dirty = 0;
    let Some((KIND_TABLE, tid)) = decode_tag(t_val) else {
        return raise_dynamic_error(
            ctx,
            arena,
            "bad argument #1 to 'setmetatable' (table expected)",
        );
    };
    if let Some(tbl) = arena.tables.get(tid as usize) {
        if let Some(old_mt) = tbl.metatable {
            if raw_table_get_by_bytes(arena, old_mt, b"__metatable") != DYN_NIL {
                return raise_dynamic_error(ctx, arena, "cannot change a protected metatable");
            }
        }
        if (tbl.flags & TBL_FLAG_READONLY) != 0 {
            return raise_dynamic_error(ctx, arena, "attempt to modify a read-only table");
        }
    }
    let new_mt = if mt_val == DYN_NIL {
        None
    } else if let Some((KIND_TABLE, mt_id)) = decode_tag(mt_val) {
        if (mt_id as usize) >= arena.tables_len {
            return raise_dynamic_error(
                ctx,
                arena,
                "bad argument #2 to 'setmetatable' (nil or table expected)",
            );
        }
        arena.refresh_table_mm_cache(mt_id);
        arena.mark_table_as_metatable(mt_id);
        Some(mt_id)
    } else {
        return raise_dynamic_error(
            ctx,
            arena,
            "bad argument #2 to 'setmetatable' (nil or table expected)",
        );
    };
    if (tid as usize) < arena.tables_len {
        arena.mark_table_mutated(tid);
        arena.tables[tid as usize].metatable = new_mt;
        if let Some(mt_id) = new_mt {
            maybe_register_finalizable_table(arena, tid, mt_id);
        }
        arena.sync_table_header(tid);
        if !arena.tables[tid as usize].array.is_empty() || ctx.last_table_tag == t_val {
            update_ctx_table_cache(ctx, arena, tid);
        }
        ctx.sync_arena_descriptors(arena);
    }
    t_val
}

/// Evaluate `getmetatable(obj)` (respecting `__metatable` protection and Lua 5.4 string metatable).
pub(crate) fn eval_getmetatable(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    args: &[u64],
) -> u64 {
    let obj = args.first().copied().unwrap_or(DYN_NIL);
    let mt_id = if matches!(decode_tag(obj), Some((KIND_STR, _))) {
        ensure_string_metatable(ctx, arena)
    } else {
        get_metatable_id(arena, obj)
    };
    let Some(mt_id) = mt_id else {
        return DYN_NIL;
    };
    let protected = raw_table_get_by_bytes(arena, mt_id, b"__metatable");
    if protected != DYN_NIL {
        protected
    } else {
        make_tagged(KIND_TABLE, mt_id)
    }
}

/// Resolve `__index` chain when raw table lookup on `orig_table` returned `nil`.
pub(crate) fn resolve_meta_index(
    ctx_ptr: *mut JitMutatorContext,
    orig_table: u64,
    start_mt_id: u32,
    key: u64,
) -> u64 {
    let mut cur_table = orig_table;
    let mut cur_mt_id = start_mt_id;
    for _ in 0..MAX_META_DEPTH {
        let mm = {
            // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
            let Some((_, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
                return DYN_NIL;
            };
            arena.tables.get(cur_mt_id as usize).map_or(DYN_NIL, |t| t.mm_index)
        };
        if mm == DYN_NIL {
            if matches!(decode_tag(cur_table), Some((KIND_TABLE, _))) {
                return DYN_NIL;
            }
            // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
            if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
                return super::runtime::raise_index_error(ctx, arena, cur_table);
            }
            return DYN_NIL;
        }
        if let Some((KIND_TABLE, next_tid)) = decode_tag(mm) {
            let (raw_val, next_mt) = {
                // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
                let Some((_, host, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
                    return DYN_NIL;
                };
                let v = raw_table_get_val(arena, host, next_tid, key);
                let mt = arena.tables.get(next_tid as usize).and_then(|t| t.metatable);
                (v, mt)
            };
            if raw_val != DYN_NIL {
                return raw_val;
            }
            if let Some(mt_id) = next_mt {
                cur_table = mm;
                cur_mt_id = mt_id;
                continue;
            }
            return DYN_NIL;
        }
        if matches!(decode_tag(mm), Some((KIND_CLOSURE, _))) {
            return invoke_metamethod_named(ctx_ptr, mm, "index", &[cur_table, key]);
        }
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        ctx.diag_hint = 0;
        if let Some(next_mt) = get_metatable_id(arena, mm) {
            cur_table = mm;
            cur_mt_id = next_mt;
            continue;
        }
        let ty = super::runtime::dyn_val_diag_type_name(arena, mm);
        let msg = format!("attempt to index a {ty} value");
        return raise_dynamic_error(ctx, arena, msg);
    }
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
        return raise_dynamic_error(ctx, arena, "'__index' chain too long; possible loop");
    }
    DYN_NIL
}

/// Check whether `table[key] = val` should be intercepted by `__newindex`.
pub(crate) fn resolve_meta_newindex_target(
    ctx_ptr: *mut JitMutatorContext,
    orig_tid: u32,
    key: u64,
    val: u64,
) -> Option<u32> {
    let mut cur_tid = orig_tid;
    for _ in 0..MAX_META_DEPTH {
        let mm = {
            // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
            let (_, host, arena) = (unsafe { ctx_and_arena(ctx_ptr) })?;
            let existing = raw_table_get_val(arena, host, cur_tid, key);
            if existing != DYN_NIL {
                return Some(cur_tid);
            }
            let Some(mt_id) = arena.tables.get(cur_tid as usize).and_then(|t| t.metatable) else {
                return Some(cur_tid);
            };
            raw_table_get_by_bytes(arena, mt_id, b"__newindex")
        };
        if mm == DYN_NIL {
            return Some(cur_tid);
        }
        if let Some((KIND_TABLE, next_tid)) = decode_tag(mm) {
            cur_tid = next_tid;
            continue;
        }
        if matches!(decode_tag(mm), Some((KIND_CLOSURE, _))) {
            let recv = make_tagged(KIND_TABLE, cur_tid);
            let _ = invoke_metamethod_named(ctx_ptr, mm, "newindex", &[recv, key, val]);
            return None;
        }
        // Non-table, non-closure `__newindex` delegate (e.g. userdata with its own `__newindex`).
        let sub_mt = {
            // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
            let (_, _, arena) = (unsafe { ctx_and_arena(ctx_ptr) })?;
            get_metatable_id(arena, mm)
        };
        if let Some(next_mt) = sub_mt {
            if let Ok(res) = resolve_non_table_newindex(ctx_ptr, mm, next_mt, key, val) {
                return res;
            }
        }
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        let (ctx, _, arena) = unsafe { ctx_and_arena(ctx_ptr) }?;
        ctx.diag_hint = 0;
        let ty = super::runtime::dyn_val_diag_type_name(arena, mm);
        let msg = format!("attempt to index a {ty} value");
        let _ = raise_dynamic_error(ctx, arena, msg);
        return None;
    }
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
        let _ = raise_dynamic_error(ctx, arena, "'__newindex' chain too long; possible loop");
    }
    None
}

/// Dispatch `obj[key] = val` for a non-table value (such as `KIND_USERDATA`) with metatable `mt_id`.
/// Returns `Ok(Some(target_tid))` if `__newindex` delegates to a table, `Ok(None)` if a `__newindex`
/// function handled the write, or `Err(())` if no `__newindex` metamethod is installed.
pub(crate) fn resolve_non_table_newindex(
    ctx_ptr: *mut JitMutatorContext,
    obj: u64,
    mt_id: u32,
    key: u64,
    val: u64,
) -> Result<Option<u32>, ()> {
    let mut cur_obj = obj;
    let mut cur_mt = mt_id;
    for _ in 0..MAX_META_DEPTH {
        let mm = {
            // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
            let Some((_, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
                return Ok(None);
            };
            raw_table_get_by_bytes(arena, cur_mt, b"__newindex")
        };
        if mm == DYN_NIL {
            return Err(());
        }
        if let Some((KIND_TABLE, next_tid)) = decode_tag(mm) {
            return Ok(resolve_meta_newindex_target(ctx_ptr, next_tid, key, val));
        }
        if matches!(decode_tag(mm), Some((KIND_CLOSURE, _))) {
            let _ = invoke_metamethod_named(ctx_ptr, mm, "newindex", &[cur_obj, key, val]);
            return Ok(None);
        }
        let next_mt = {
            // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
            let Some((_, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
                return Ok(None);
            };
            get_metatable_id(arena, mm)
        };
        if let Some(nmt) = next_mt {
            cur_obj = mm;
            cur_mt = nmt;
            continue;
        }
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
            ctx.diag_hint = 0;
            let ty = super::runtime::dyn_val_diag_type_name(arena, mm);
            let _ = raise_dynamic_error(ctx, arena, format!("attempt to index a {ty} value"));
        }
        return Ok(None);
    }
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
        let _ = raise_dynamic_error(ctx, arena, "'__newindex' chain too long; possible loop");
    }
    Ok(None)
}

/// Try invoking a binary arithmetic metamethod (`__add`..`__pow`).
pub(crate) fn try_arith_metamethod(
    ctx_ptr: *mut JitMutatorContext,
    op_code: u64,
    lhs: u64,
    rhs: u64,
) -> Option<u64> {
    let idx = op_code as usize;
    if idx >= 7 {
        return None;
    }
    let mm = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        let (_, _, arena) = unsafe { ctx_and_arena(ctx_ptr) }?;
        let m1 = get_metatable_id(arena, lhs)
            .and_then(|mt| arena.tables.get(mt as usize))
            .map_or(DYN_NIL, |t| t.mm_arith[idx]);
        if m1 != DYN_NIL {
            m1
        } else {
            let m2 = get_metatable_id(arena, rhs)
                .and_then(|mt| arena.tables.get(mt as usize))
                .map_or(DYN_NIL, |t| t.mm_arith[idx]);
            if m2 != DYN_NIL {
                m2
            } else {
                return None;
            }
        }
    };
    const ARITH_MM_NAMES: [&str; 7] = ["add", "sub", "mul", "div", "idiv", "mod", "pow"];
    Some(invoke_metamethod_named(ctx_ptr, mm, ARITH_MM_NAMES[idx], &[lhs, rhs]))
}

/// Try invoking a binary bitwise metamethod (`__band`..`__shr`).
pub(crate) fn try_bitop_metamethod(
    ctx_ptr: *mut JitMutatorContext,
    op_code: u64,
    lhs: u64,
    rhs: u64,
) -> Option<u64> {
    let (mm_name, mm_short): (&[u8], &str) = match op_code {
        0 => (b"__band", "band"),
        1 => (b"__bor", "bor"),
        2 => (b"__bxor", "bxor"),
        3 => (b"__shl", "shl"),
        4 => (b"__shr", "shr"),
        _ => return None,
    };
    let mm = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        let (_, _, arena) = unsafe { ctx_and_arena(ctx_ptr) }?;
        get_binary_metamethod(arena, lhs, rhs, mm_name)?
    };
    Some(invoke_metamethod_named(ctx_ptr, mm, mm_short, &[lhs, rhs]))
}

/// Try invoking a unary metamethod (`__unm`, `__bnot`, `__len`).
pub(crate) fn try_unary_metamethod(
    ctx_ptr: *mut JitMutatorContext,
    op_code: u64,
    val: u64,
) -> Option<u64> {
    let (mm_name, mm_short): (&[u8], &str) = match op_code {
        0 => (b"__unm", "unm"),
        1 => (b"__bnot", "bnot"),
        2 => (b"__len", "len"),
        _ => return None,
    };
    let mm = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        let (_, _, arena) = unsafe { ctx_and_arena(ctx_ptr) }?;
        get_metamethod(arena, val, mm_name)?
    };
    Some(invoke_metamethod_named(ctx_ptr, mm, mm_short, &[val, val]))
}

/// Try invoking `__concat` when either operand is not a primitive string or number.
pub(crate) fn try_concat_metamethod(
    ctx_ptr: *mut JitMutatorContext,
    lhs: u64,
    rhs: u64,
) -> Option<u64> {
    let mm = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        let (_, _, arena) = unsafe { ctx_and_arena(ctx_ptr) }?;
        let lhs_prim = arena.get_bytes(lhs).is_some()
            || arena.get_int(lhs).is_some()
            || arena.get_float(lhs).is_some();
        let rhs_prim = arena.get_bytes(rhs).is_some()
            || arena.get_int(rhs).is_some()
            || arena.get_float(rhs).is_some();
        if lhs_prim && rhs_prim {
            return None;
        }
        get_binary_metamethod(arena, lhs, rhs, b"__concat")?
    };
    Some(invoke_metamethod_named(ctx_ptr, mm, "concat", &[lhs, rhs]))
}

/// Try invoking `__eq` when comparing two distinct tables or two distinct userdata.
pub(crate) fn try_eq_metamethod(
    ctx_ptr: *mut JitMutatorContext,
    lhs: u64,
    rhs: u64,
) -> Option<bool> {
    if lhs == rhs {
        return None;
    }
    let mm = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        let (_, _, arena) = unsafe { ctx_and_arena(ctx_ptr) }?;
        let same_eq_kind = match (decode_tag(lhs), decode_tag(rhs)) {
            (Some((KIND_TABLE, _)), Some((KIND_TABLE, _))) => true,
            (Some((KIND_USERDATA, u1)), Some((KIND_USERDATA, u2))) => {
                ((u1 | u2) & super::fast_types::LIGHT_USERDATA_BIT) == 0
            }
            _ => false,
        };
        if !same_eq_kind {
            return None;
        }
        get_binary_metamethod(arena, lhs, rhs, b"__eq")?
    };
    let res = invoke_metamethod_named(ctx_ptr, mm, "eq", &[lhs, rhs]);
    Some(is_truthy(res))
}

/// Try invoking `__lt` or `__le` relational metamethods (`2=Lt, 3=Le, 4=Gt, 5=Ge`).
pub(crate) fn try_order_metamethod(
    ctx_ptr: *mut JitMutatorContext,
    op_code: u64,
    lhs: u64,
    rhs: u64,
) -> Option<bool> {
    let (a, b, is_le) = match op_code {
        2 => (lhs, rhs, false),
        3 => (lhs, rhs, true),
        4 => (rhs, lhs, false),
        5 => (rhs, lhs, true),
        _ => return None,
    };
    if is_le {
        let le_mm = {
            // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
            let (_, _, arena) = unsafe { ctx_and_arena(ctx_ptr) }?;
            get_binary_metamethod(arena, a, b, b"__le")
        };
        if let Some(mm) = le_mm {
            let res = invoke_metamethod_named(ctx_ptr, mm, "le", &[a, b]);
            return Some(is_truthy(res));
        }
        let lt_mm = {
            // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
            let (_, _, arena) = unsafe { ctx_and_arena(ctx_ptr) }?;
            if !arena.gc_state.compat_lt_le {
                return None;
            }
            get_binary_metamethod(arena, b, a, b"__lt")?
        };
        let res = invoke_metamethod_named(ctx_ptr, lt_mm, "lt", &[b, a]);
        return Some(!is_truthy(res));
    }
    let lt_mm = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        let (_, _, arena) = unsafe { ctx_and_arena(ctx_ptr) }?;
        get_binary_metamethod(arena, a, b, b"__lt")?
    };
    let res = invoke_metamethod_named(ctx_ptr, lt_mm, "lt", &[a, b]);
    Some(is_truthy(res))
}

/// Evaluate `tostring(v)` honoring `__tostring` and `__name` metamethods.
pub(crate) fn eval_tostring_with_meta(ctx_ptr: *mut JitMutatorContext, val: u64) -> u64 {
    let mm_opt = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        let mm = get_metamethod(arena, val, b"__tostring");
        if mm.is_none() {
            if matches!(decode_tag(val), Some((KIND_STR, _))) {
                return val;
            }
            if let Some(i) = super::decode_inline_int(val) {
                let res = arena.alloc_str_with(|slot| super::runtime::format_i64_into(i, slot));
                ctx.sync_arena_descriptors(arena);
                ctx.check_arena_oom(arena);
                return res;
            }
        }
        mm
    };
    if let Some(mm) = mm_opt {
        super::coroutines::adjust_running_coro_non_yieldable(ctx_ptr, 1);
        let res = invoke_metamethod(ctx_ptr, mm, &[val]);
        super::coroutines::adjust_running_coro_non_yieldable(ctx_ptr, -1);
        // SAFETY: `ctx_ptr` remains valid after `invoke_metamethod`.
        if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
            if ctx.status != 0 {
                return res;
            }
            if matches!(decode_tag(res), Some((KIND_STR, _))) {
                return res;
            }
            if super::runtime::is_string_or_number(arena, res) {
                let b = super::runtime::format_dyn_val_bytes(arena, res);
                let out = arena.alloc_owned_bytes(b);
                ctx.sync_arena_descriptors(arena);
                ctx.check_arena_oom(arena);
                return out;
            }
            return raise_dynamic_error(ctx, arena, "'__tostring' must return a string");
        }
        return res;
    }
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    arena.multi_rets.clear();
    ctx.multi_rets_dirty = 0;
    if let Some((KIND_TABLE | KIND_USERDATA | KIND_CLOSURE | KIND_THREAD, obj_id)) = decode_tag(val)
    {
        if let Some(name_val) = get_metamethod(arena, val, b"__name") {
            if let Some((KIND_STR, sid)) = decode_tag(name_val) {
                if let Some(name_bytes) = arena.try_str_bytes(sid) {
                    let mut out = Vec::with_capacity(name_bytes.len() + 16);
                    out.extend_from_slice(name_bytes);
                    use std::io::Write;
                    let _ = write!(out, ": 0x{obj_id:x}");
                    let res = arena.alloc_owned_bytes(out);
                    ctx.sync_arena_descriptors(arena);
                    ctx.check_arena_oom(arena);
                    return res;
                }
            }
        }
    }
    let mut scratch = core::mem::take(&mut arena.fmt_scratch);
    scratch.clear();
    super::runtime::append_dyn_val_bytes(arena, val, &mut scratch);
    let res = arena.alloc_bytes(&scratch);
    arena.fmt_scratch = scratch;
    ctx.sync_arena_descriptors(arena);
    ctx.check_arena_oom(arena);
    res
}

pub(crate) fn resolve_call_metamethod_chain(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    mut callee: u64,
    mut n: usize,
    args_base: usize,
) -> Option<(u64, usize)> {
    let mut inline_receivers = [DYN_NIL; 16];
    let mut overflow_receivers: Vec<u64> = Vec::new();
    let mut depth = 0usize;
    while !matches!(decode_tag(callee), Some((KIND_CLOSURE, _))) {
        let Some(mm) = get_metamethod(arena, callee, b"__call") else {
            break;
        };
        if depth >= MAX_META_DEPTH {
            arena.call_args.truncate(args_base);
            let _ = raise_dynamic_error(ctx, arena, "__call chain too long; possible loop");
            return None;
        }
        if depth < inline_receivers.len() {
            inline_receivers[depth] = callee;
        } else {
            if overflow_receivers.is_empty() {
                overflow_receivers.reserve(32);
                overflow_receivers.extend_from_slice(&inline_receivers);
            }
            overflow_receivers.push(callee);
        }
        depth += 1;
        callee = mm;
    }
    let receivers: &[u64] = if overflow_receivers.is_empty() {
        &inline_receivers[..depth]
    } else {
        &overflow_receivers
    };
    if depth > 0 {
        if arena.call_args.len().saturating_add(depth) > arena.max_arena_items() {
            arena.call_args.truncate(args_base);
            arena.raise_arena_oom();
            ctx.check_arena_oom(arena);
            return None;
        }
        // Insert receivers in reverse traversal order so the outermost table is closest to original args.
        let old_len = arena.call_args.len();
        arena.call_args.resize(old_len + depth, DYN_NIL);
        arena.call_args.copy_within(args_base..old_len, args_base + depth);
        for i in 0..depth {
            arena.call_args[args_base + i] = receivers[depth - 1 - i];
        }
        n += depth;
    }
    Some((callee, n))
}
