//! Fused 3-/4-way `..` concatenation and amortized $O(1)$ loop-local in-place string builders.

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
use super::super::fast_types::INVALID_CACHE_TAG;
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
use super::super::runtime::{ctx_and_arena, raise_dynamic_error};
use super::super::{decode_tag, make_tagged, GeneralHostArena, KIND_STR};
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
use super::super::{DYN_NIL, ERR_RESULTING_STRING_TOO_LARGE};
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
use super::get_metamethod;
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
use crate::jit::mutator_jit::JitMutatorContext;

pub(crate) enum SingleCopyConcat {
    Ok(u64),
    Fallback,
    TooLarge,
    Oom,
}

pub(crate) fn try_concat_strs_single_copy(
    arena: &mut GeneralHostArena,
    vals: &[u64],
) -> SingleCopyConcat {
    let idx = arena.strings_len;
    if idx >= arena.strings.len() || idx >= arena.max_arena_items() || arena.oom_raised {
        return SingleCopyConcat::Fallback;
    }
    let mut ids = [0usize; 4];
    let mut total_len = 0usize;
    for (slot, &v) in ids.iter_mut().zip(vals.iter()) {
        let Some((KIND_STR, sid)) = decode_tag(v) else {
            return SingleCopyConcat::Fallback;
        };
        let u = sid as usize;
        if u >= idx {
            return SingleCopyConcat::Fallback;
        }
        *slot = u;
        total_len = total_len.saturating_add(arena.strings[u].len());
    }
    let max_bytes = arena.max_str_bytes();
    if arena.is_vm_mode && total_len > max_bytes {
        return SingleCopyConcat::TooLarge;
    }
    if total_len == 0 && arena.strings.first().is_some_and(Vec::is_empty) {
        return SingleCopyConcat::Ok(make_tagged(KIND_STR, 0));
    }
    let capped = total_len.min(max_bytes);
    if !arena.charge_total_bytes(capped) {
        return SingleCopyConcat::Oom;
    }
    arena.strings_len = idx + 1;
    {
        let (left, right) = arena.strings.split_at_mut(idx);
        let out = &mut right[0];
        out.clear();
        if out.capacity() < capped {
            out.reserve(capped);
        }
        for &u in &ids[..vals.len()] {
            let avail = max_bytes.saturating_sub(out.len());
            if avail == 0 {
                break;
            }
            let s = &left[u];
            out.extend_from_slice(&s[..s.len().min(avail)]);
        }
    }
    arena.sync_str_desc(idx);
    if capped <= super::super::short_str_intern::MAX_SHORT_STR_LEN {
        if let Some(interned) = arena.try_intern_fresh_short_str_slot(idx as u32) {
            return SingleCopyConcat::Ok(interned);
        }
    }
    SingleCopyConcat::Ok(make_tagged(KIND_STR, idx as u32))
}

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
fn concat_multi_slow(ctx_ptr: *mut JitMutatorContext, vals: &[u64]) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    match try_concat_strs_single_copy(arena, vals) {
        SingleCopyConcat::Ok(fast) => {
            ctx.sync_arena_descriptors(arena);
            return fast;
        }
        SingleCopyConcat::TooLarge => {
            return raise_dynamic_error(ctx, arena, ERR_RESULTING_STRING_TOO_LARGE);
        }
        SingleCopyConcat::Oom => {
            ctx.check_arena_oom(arena);
            return make_tagged(KIND_STR, 0);
        }
        SingleCopyConcat::Fallback => {}
    }
    for &v in vals {
        if !super::super::runtime::is_string_or_number(arena, v) {
            let ty = super::super::runtime::dyn_val_type_name(arena, v);
            return raise_dynamic_error(ctx, arena, format!("attempt to concatenate a {ty} value"));
        }
    }
    let max_bytes = arena.max_str_bytes();
    let is_vm = arena.is_vm_mode;
    let mut scratch = core::mem::take(&mut arena.fmt_scratch);
    scratch.clear();
    for &v in vals {
        if is_vm {
            super::super::runtime::append_dyn_val_bytes(arena, v, &mut scratch);
            if scratch.len() > max_bytes {
                scratch.clear();
                arena.fmt_scratch = scratch;
                return raise_dynamic_error(ctx, arena, ERR_RESULTING_STRING_TOO_LARGE);
            }
        } else if scratch.len() < max_bytes {
            super::super::runtime::append_dyn_val_bytes(arena, v, &mut scratch);
            if scratch.len() > max_bytes {
                scratch.truncate(max_bytes);
            }
        }
    }
    let res = arena.alloc_bytes(&scratch);
    arena.fmt_scratch = scratch;
    ctx.sync_arena_descriptors(arena);
    ctx.check_arena_oom(arena);
    res
}

/// Concatenate 3 values (`a .. b .. c`) into a single `KIND_STR` in `arena.strings`.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) extern "C" fn jit_gen_concat3(
    ctx_ptr: *mut JitMutatorContext,
    a: u64,
    b: u64,
    c: u64,
) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let has_mm = unsafe { ctx_and_arena(ctx_ptr) }.is_some_and(|(_, _, arena)| {
        [a, b, c].into_iter().any(|v| get_metamethod(arena, v, b"__concat").is_some())
    });
    if has_mm {
        let bc = super::super::runtime::jit_gen_concat(ctx_ptr, b, c);
        // SAFETY: `ctx_ptr` remains valid after `jit_gen_concat` on the active JIT call frame.
        if unsafe { ctx_and_arena(ctx_ptr) }.is_some_and(|(ctx, _, _)| ctx.error_code != 0) {
            return DYN_NIL;
        }
        return super::super::runtime::jit_gen_concat(ctx_ptr, a, bc);
    }
    concat_multi_slow(ctx_ptr, &[a, b, c])
}

/// Concatenate 4 values (`a .. b .. c .. d`) into a single `KIND_STR` in `arena.strings`.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) extern "C" fn jit_gen_concat4(
    ctx_ptr: *mut JitMutatorContext,
    a: u64,
    b: u64,
    c: u64,
    d: u64,
) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let has_mm = unsafe { ctx_and_arena(ctx_ptr) }.is_some_and(|(_, _, arena)| {
        [a, b, c, d].into_iter().any(|v| get_metamethod(arena, v, b"__concat").is_some())
    });
    if has_mm {
        let cd = super::super::runtime::jit_gen_concat(ctx_ptr, c, d);
        // SAFETY: `ctx_ptr` remains valid after `jit_gen_concat` on the active JIT call frame.
        if unsafe { ctx_and_arena(ctx_ptr) }.is_some_and(|(ctx, _, _)| ctx.error_code != 0) {
            return DYN_NIL;
        }
        let bcd = super::super::runtime::jit_gen_concat(ctx_ptr, b, cd);
        // SAFETY: `ctx_ptr` remains valid after `jit_gen_concat` on the active JIT call frame.
        if unsafe { ctx_and_arena(ctx_ptr) }.is_some_and(|(ctx, _, _)| ctx.error_code != 0) {
            return DYN_NIL;
        }
        return super::super::runtime::jit_gen_concat(ctx_ptr, a, bcd);
    }
    concat_multi_slow(ctx_ptr, &[a, b, c, d])
}

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
const MIN_BUILDER_INIT_CAP: usize = 256;

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
#[inline]
fn append_prim_to_owned_str(arena: &mut GeneralHostArena, lsid: usize, rhs: u64) -> bool {
    let max_bytes = arena.max_str_bytes();
    let is_vm = arena.is_vm_mode;
    let cur_len = arena.strings[lsid].len();
    let avail = max_bytes.saturating_sub(cur_len);
    if let Some((KIND_STR, rsid)) = decode_tag(rhs) {
        let r = rsid as usize;
        if r >= arena.strings_len {
            return true;
        }
        let add_len = arena.strings[r].len();
        if is_vm && cur_len.saturating_add(add_len) > max_bytes {
            return false;
        }
        if avail == 0 {
            return true;
        }
        let delta = add_len.min(avail);
        if !arena.charge_total_bytes(delta) {
            return false;
        }
        if r == lsid {
            arena.strings[lsid].extend_from_within(..delta);
        } else if r < lsid {
            let (left, right) = arena.strings.split_at_mut(lsid);
            let src = &left[r];
            right[0].extend_from_slice(&src[..delta]);
        } else {
            let (left, right) = arena.strings.split_at_mut(r);
            let src = &right[0];
            left[lsid].extend_from_slice(&src[..delta]);
        }
    } else if let Some(i) = super::super::decode_inline_int(rhs) {
        super::super::runtime::format_i64_into(i, &mut arena.strings[lsid]);
        if arena.strings[lsid].len() > max_bytes {
            if is_vm {
                arena.strings[lsid].truncate(cur_len);
                return false;
            }
            arena.strings[lsid].truncate(max_bytes);
        }
        let delta = arena.strings[lsid].len().saturating_sub(cur_len);
        if !arena.charge_total_bytes(delta) {
            arena.strings[lsid].truncate(cur_len);
            return false;
        }
    } else {
        let mut scratch = core::mem::take(&mut arena.fmt_scratch);
        scratch.clear();
        super::super::runtime::append_dyn_val_bytes(arena, rhs, &mut scratch);
        if is_vm && cur_len.saturating_add(scratch.len()) > max_bytes {
            arena.fmt_scratch = scratch;
            return false;
        }
        let delta = scratch.len().min(avail);
        if !arena.charge_total_bytes(delta) {
            arena.fmt_scratch = scratch;
            return false;
        }
        if delta > 0 {
            arena.strings[lsid].extend_from_slice(&scratch[..delta]);
        }
        arena.fmt_scratch = scratch;
    }
    true
}

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
fn concat_prims_into_owned_builder(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    lhs: u64,
    rhs_items: &[u64],
    owned_tag: u64,
) -> u64 {
    if lhs == owned_tag && owned_tag != INVALID_CACHE_TAG {
        let lsid = (owned_tag & 0xFFFF_FFFF) as usize;
        if lsid >= arena.const_str_count && lsid < arena.strings_len {
            let rel = lsid - arena.const_str_count;
            if rel < arena.dyn_str_hashes.len() {
                arena.dyn_str_hashes[rel] = 0;
            }
            for &rhs in rhs_items {
                if !append_prim_to_owned_str(arena, lsid, rhs) {
                    arena.sync_str_desc(lsid);
                    ctx.clear_active_builder();
                    ctx.last_inplace_owned_tag = INVALID_CACHE_TAG;
                    if arena.oom_raised {
                        ctx.check_arena_oom(arena);
                        return make_tagged(KIND_STR, 0);
                    }
                    return raise_dynamic_error(ctx, arena, ERR_RESULTING_STRING_TOO_LARGE);
                }
            }
            arena.sync_str_desc(lsid);
            ctx.strings_ptr = arena.str_descs.as_ptr();
            ctx.last_inplace_owned_tag = owned_tag;
            ctx.set_active_builder(arena, lsid, owned_tag);
            return owned_tag;
        }
    }
    let (new_sid, _) = arena.alloc_empty_str_slot();
    if arena.oom_raised {
        ctx.last_inplace_owned_tag = INVALID_CACHE_TAG;
        ctx.clear_active_builder();
        ctx.sync_arena_descriptors(arena);
        ctx.check_arena_oom(arena);
        return make_tagged(KIND_STR, 0);
    }
    if let Some(slot) = arena.strings.get_mut(new_sid as usize) {
        if slot.capacity() < MIN_BUILDER_INIT_CAP {
            slot.reserve(MIN_BUILDER_INIT_CAP - slot.capacity());
        }
    }
    let lsid = new_sid as usize;
    if !append_prim_to_owned_str(arena, lsid, lhs)
        || rhs_items.iter().any(|&rhs| !append_prim_to_owned_str(arena, lsid, rhs))
    {
        let written = arena.strings[lsid].len();
        arena.strings[lsid].clear();
        arena.release_total_bytes(written);
        arena.sync_str_desc(lsid);
        ctx.clear_active_builder();
        ctx.last_inplace_owned_tag = INVALID_CACHE_TAG;
        if arena.oom_raised {
            ctx.check_arena_oom(arena);
            return make_tagged(KIND_STR, 0);
        }
        return raise_dynamic_error(ctx, arena, ERR_RESULTING_STRING_TOO_LARGE);
    }
    let new_tag = arena.finish_str_slot_precharged(new_sid);
    ctx.sync_arena_descriptors(arena);
    ctx.last_inplace_owned_tag = new_tag;
    ctx.set_active_builder(arena, lsid, new_tag);
    new_tag
}

/// Amortized $O(1)$ in-place `s = s .. rhs` for provably unaliased loop-local string accumulators.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) extern "C" fn jit_gen_concat_inplace(
    ctx_ptr: *mut JitMutatorContext,
    lhs: u64,
    rhs: u64,
    owned_tag: u64,
) -> u64 {
    {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        let Some((ctx, arena)) = (unsafe { super::super::runtime::ctx_and_arena_fast(ctx_ptr) })
        else {
            return DYN_NIL;
        };
        if super::super::runtime::is_string_or_number(arena, lhs)
            && super::super::runtime::is_string_or_number(arena, rhs)
        {
            return concat_prims_into_owned_builder(ctx, arena, lhs, &[rhs], owned_tag);
        }
        ctx.last_inplace_owned_tag = INVALID_CACHE_TAG;
        ctx.clear_active_builder();
    }
    let res = super::super::runtime::jit_gen_concat(ctx_ptr, lhs, rhs);
    // SAFETY: `ctx_ptr` remains valid after `jit_gen_concat` on the active JIT call frame.
    if let Some((ctx, _)) = unsafe { super::super::runtime::ctx_and_arena_fast(ctx_ptr) } {
        ctx.last_inplace_owned_tag = INVALID_CACHE_TAG;
        ctx.clear_active_builder();
    }
    res
}

/// Amortized $O(1)$ in-place `s = s .. a .. b` for provably unaliased loop-local string accumulators.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) extern "C" fn jit_gen_concat2_inplace(
    ctx_ptr: *mut JitMutatorContext,
    lhs: u64,
    a: u64,
    b: u64,
    owned_tag: u64,
) -> u64 {
    {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        let Some((ctx, arena)) = (unsafe { super::super::runtime::ctx_and_arena_fast(ctx_ptr) })
        else {
            return DYN_NIL;
        };
        if super::super::runtime::is_string_or_number(arena, lhs)
            && super::super::runtime::is_string_or_number(arena, a)
            && super::super::runtime::is_string_or_number(arena, b)
        {
            return concat_prims_into_owned_builder(ctx, arena, lhs, &[a, b], owned_tag);
        }
        ctx.last_inplace_owned_tag = INVALID_CACHE_TAG;
        ctx.clear_active_builder();
    }
    let ab = super::super::runtime::jit_gen_concat(ctx_ptr, a, b);
    // SAFETY: `ctx_ptr` remains valid after `jit_gen_concat` on the active JIT call frame.
    if unsafe { super::super::runtime::ctx_and_arena_fast(ctx_ptr) }
        .is_some_and(|(ctx, _)| ctx.status != 0)
    {
        return DYN_NIL;
    }
    let res = super::super::runtime::jit_gen_concat(ctx_ptr, lhs, ab);
    // SAFETY: `ctx_ptr` remains valid after `jit_gen_concat` on the active JIT call frame.
    if let Some((ctx, _)) = unsafe { super::super::runtime::ctx_and_arena_fast(ctx_ptr) } {
        ctx.last_inplace_owned_tag = INVALID_CACHE_TAG;
        ctx.clear_active_builder();
    }
    res
}
