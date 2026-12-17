//! Pattern-search (`jit_host_buf_find`), `DynBytes`, and integer-list `extern "C"` host helpers.

use super::{
    append_bytes_to_buf_bounded, ctx_and_host_mut, format_i64_decimal, get_dst_and_src_dyn,
    next_splitmix_u64, patch_slice_into_buf, resolve_ctx_buf_slice, resolve_lua_sub_bounds,
    sample_donor_slice, set_buf_from_slice, splice_slice_into_buf, write_patched_buf_to_dyn,
    write_spliced_buf_to_dyn, MAX_JIT_RAND_BYTES,
};
use crate::jit::mutator_jit::{HostBufferContext, JitMutatorContext};

thread_local! {
    static LAST_LEB128_NEXT_OFF: core::cell::Cell<i64> = const { core::cell::Cell::new(1) };
}

fn write_buf_find_captures(
    host: &mut HostBufferContext<'_>,
    ctx_buf: &[u8],
    haystack_is_dyn: bool,
    haystack_slot: usize,
    cap_slot: usize,
    cap_count: usize,
    caps: &[Option<(usize, usize)>],
) {
    let overlap_k = if haystack_is_dyn
        && haystack_slot >= cap_slot
        && haystack_slot < cap_slot.saturating_add(cap_count)
    {
        Some(haystack_slot - cap_slot)
    } else {
        None
    };
    for (k, &cap) in caps.iter().enumerate().take(cap_count) {
        if Some(k) == overlap_k {
            continue;
        }
        crate::jit::mutator_jit::lua_guard_fold::store_find_capture(
            host,
            ctx_buf,
            haystack_is_dyn,
            haystack_slot,
            cap_slot + k,
            cap,
        );
    }
    if let Some(k) = overlap_k {
        if let Some(&cap) = caps.get(k) {
            crate::jit::mutator_jit::lua_guard_fold::store_find_capture(
                host,
                ctx_buf,
                haystack_is_dyn,
                haystack_slot,
                cap_slot + k,
                cap,
            );
        }
    }
}

/// Reloc-free `extern "C"` helper: run Lua 5.4 `string.find(buf, pat, init, plain)`, returning
/// `((start_1based as i64) << 32) | ((end_1based as u32) as i64)` (or `0` when not found), and
/// optionally writing the first capture into `host.dyn_bytes[cap_slot]`.
pub(crate) extern "C" fn jit_host_buf_find(
    ctx_ptr: *mut JitMutatorContext,
    packed_needle: u64,
    init_1based: i64,
    packed_flags: u64,
) -> i64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` and `HostBufferContext` for this call.
    let Some((ctx, host)) = (unsafe { ctx_and_host_mut(ctx_ptr) }) else {
        return 0;
    };
    let needle_is_dyn = (packed_needle >> 32) != 0;
    let raw_needle_idx = (packed_needle & 0xffff_ffff) as u32;
    let (mode, needle_idx) = (raw_needle_idx >> 24, (raw_needle_idx & 0x00ff_ffff) as usize);
    let (plain, has_cap) = ((packed_flags & 1) != 0, ((packed_flags >> 1) & 1) != 0);
    let haystack_is_dyn = ((packed_flags >> 2) & 1) != 0;
    let haystack_slot = ((packed_flags >> 3) & 0x1fff_ffff) as usize;
    let raw_cap = (packed_flags >> 32) as u32;
    let cap_slot = (raw_cap & 0xffff) as usize;
    let cap_count =
        ((raw_cap >> 16) as usize).clamp(1, crate::jit::mutator_jit::lua_pattern::MAX_PATTERN_CAPS);

    let found: Option<crate::jit::mutator_jit::lua_pattern::LuaMultiFindSpan> = {
        let haystack: &[u8] = if haystack_is_dyn {
            let Some(h) = host.dyn_bytes.get(haystack_slot) else {
                return 0;
            };
            h.as_slice()
        } else {
            // SAFETY: `ctx.buf_ptr[..ctx.buf_len]` references the live caller input buffer for this call.
            unsafe { resolve_ctx_buf_slice(ctx.buf_ptr.cast_const(), ctx.buf_len) }
        };
        match mode {
            crate::jit::mutator_jit::lua_intrinsics::FIND_MODE_BIT_READ => {
                return crate::jit::mutator_jit::lua_intrinsics::lua_bit_read(
                    haystack,
                    init_1based >> 16,
                    init_1based & 0xffff,
                );
            }
            crate::jit::mutator_jit::lua_intrinsics::FIND_MODE_U64_LEB128_VAL => {
                let (val, next_off) =
                    crate::jit::mutator_jit::lua_intrinsics::lua_u64_leb128(haystack, init_1based);
                LAST_LEB128_NEXT_OFF.with(|c| c.set(next_off));
                return val;
            }
            crate::jit::mutator_jit::lua_intrinsics::FIND_MODE_U64_LEB128_NEXT => {
                return crate::jit::mutator_jit::lua_intrinsics::lua_u64_leb128(
                    haystack,
                    init_1based,
                )
                .1;
            }
            crate::jit::mutator_jit::lua_intrinsics::FIND_MODE_U64_LEB128_LAST_NEXT => {
                return LAST_LEB128_NEXT_OFF.with(core::cell::Cell::get);
            }
            _ => exec_buf_find_pattern(
                haystack,
                host,
                &mut ctx.seed,
                (mode, needle_is_dyn, needle_idx),
                init_1based,
                plain,
            ),
        }
    };

    if let Some((start_1based, end_1based, caps)) = found {
        if has_cap {
            // SAFETY: `ctx.buf_ptr[..ctx.buf_len]` references the live caller input buffer for this call.
            let ctx_buf = unsafe { resolve_ctx_buf_slice(ctx.buf_ptr.cast_const(), ctx.buf_len) };
            write_buf_find_captures(
                host,
                ctx_buf,
                haystack_is_dyn,
                haystack_slot,
                cap_slot,
                cap_count,
                &caps,
            );
        }
        ((start_1based as i64) << 32) | i64::from(end_1based as u32)
    } else {
        if has_cap {
            for dst in host.dyn_bytes.iter_mut().skip(cap_slot).take(cap_count) {
                dst.clear();
            }
        }
        0
    }
}

fn exec_buf_find_pattern(
    haystack: &[u8],
    host: &HostBufferContext<'_>,
    seed: &mut u64,
    (mode, needle_is_dyn, needle_idx): (u32, bool, usize),
    init_1based: i64,
    plain: bool,
) -> Option<crate::jit::mutator_jit::lua_pattern::LuaMultiFindSpan> {
    match mode {
        crate::jit::mutator_jit::lua_intrinsics::FIND_MODE_BALANCED => {
            crate::jit::mutator_jit::lua_intrinsics::lua_find_balanced(
                haystack,
                ((needle_idx >> 8) & 0xff) as u8,
                (needle_idx & 0xff) as u8,
                plain.then_some(init_1based),
                seed,
            )
            .map(|(s, e, c0)| {
                let mut caps = [None; crate::jit::mutator_jit::lua_pattern::MAX_PATTERN_CAPS];
                caps[0] = c0;
                (s, e, caps)
            })
        }
        crate::jit::mutator_jit::lua_intrinsics::FIND_MODE_TOP_LEVEL => {
            crate::jit::mutator_jit::lua_intrinsics::lua_find_top_level(
                haystack,
                (needle_idx & 0xff) as u8,
                plain.then_some(init_1based),
                seed,
            )
            .map(|pos| (pos, pos, [None; crate::jit::mutator_jit::lua_pattern::MAX_PATTERN_CAPS]))
        }
        _ => {
            let pat = if needle_is_dyn {
                host.dyn_bytes.get(needle_idx)
            } else {
                host.constants.get(needle_idx)
            }?
            .as_slice();
            if mode == crate::jit::mutator_jit::lua_intrinsics::FIND_MODE_RANDOM {
                crate::jit::mutator_jit::lua_intrinsics::lua_find_random_multi(
                    haystack,
                    pat,
                    init_1based,
                    plain,
                    seed,
                )
            } else if mode == crate::jit::mutator_jit::lua_intrinsics::FIND_MODE_RANDOM_SLICE {
                let (s1, e1) = (i64::from(init_1based as i32), init_1based >> 32);
                crate::jit::mutator_jit::lua_intrinsics::lua_find_random_multi_in_range(
                    haystack,
                    pat,
                    s1,
                    Some(e1),
                    plain,
                    seed,
                )
            } else {
                crate::jit::mutator_jit::lua_pattern::lua_str_find_multi(
                    haystack,
                    pat,
                    init_1based,
                    plain,
                )
            }
        }
    }
}

/// Reloc-free `extern "C"` helper: clear `host.dyn_bytes[slot]`.
pub(crate) extern "C" fn jit_host_dyn_clear(ctx_ptr: *mut JitMutatorContext, slot: u64) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` and `HostBufferContext` for this call.
    let Some((_, host)) = (unsafe { ctx_and_host_mut(ctx_ptr) }) else {
        return;
    };
    if let Some(dst) = host.dyn_bytes.get_mut(slot as usize) {
        dst.clear();
    }
}

/// Reloc-free `extern "C"` helper: append `host.constants[const_idx]` to `host.dyn_bytes[slot]`.
pub(crate) extern "C" fn jit_host_dyn_append_const(
    ctx_ptr: *mut JitMutatorContext,
    slot: u64,
    const_idx: u64,
) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` and `HostBufferContext` for this call.
    let Some((_, host)) = (unsafe { ctx_and_host_mut(ctx_ptr) }) else {
        return;
    };
    if let (Some(src), Some(dst)) =
        (host.constants.get(const_idx as usize), host.dyn_bytes.get_mut(slot as usize))
    {
        let avail = MAX_JIT_RAND_BYTES.saturating_sub(dst.len());
        dst.extend_from_slice(&src[..src.len().min(avail)]);
    }
}

/// Reloc-free `extern "C"` helper: append `host.dyn_bytes[src_slot]` to `host.dyn_bytes[dst_slot]`.
pub(crate) extern "C" fn jit_host_dyn_append_dyn(
    ctx_ptr: *mut JitMutatorContext,
    dst_slot: u64,
    src_slot: u64,
) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` and `HostBufferContext` for this call.
    let Some((_, host)) = (unsafe { ctx_and_host_mut(ctx_ptr) }) else {
        return;
    };
    let dst = dst_slot as usize;
    let src = src_slot as usize;
    if dst == src {
        if let Some(vec) = host.dyn_bytes.get_mut(dst) {
            let len = vec.len();
            let avail = MAX_JIT_RAND_BYTES.saturating_sub(len);
            let take = len.min(avail);
            if take > 0 {
                vec.extend_from_within(..take);
            }
        }
    } else if let Some((dst_vec, src_slice)) = get_dst_and_src_dyn(host.dyn_bytes, dst, src) {
        let avail = MAX_JIT_RAND_BYTES.saturating_sub(dst_vec.len());
        dst_vec.extend_from_slice(&src_slice[..src_slice.len().min(avail)]);
    }
}

/// Reloc-free `extern "C"` helper: append a single byte `val & 0xFF` to `host.dyn_bytes[slot]`.
pub(crate) extern "C" fn jit_host_dyn_append_byte(
    ctx_ptr: *mut JitMutatorContext,
    slot: u64,
    val: i64,
) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` and `HostBufferContext` for this call.
    let Some((_, host)) = (unsafe { ctx_and_host_mut(ctx_ptr) }) else {
        return;
    };
    if let Some(dst) = host.dyn_bytes.get_mut(slot as usize) {
        if dst.len() < MAX_JIT_RAND_BYTES {
            dst.push((val & 0xff) as u8);
        }
    }
}

/// Reloc-free `extern "C"` helper: format `val` as base-10 ASCII and append to `host.dyn_bytes[slot]`.
pub(crate) extern "C" fn jit_host_dyn_append_int_dec(
    ctx_ptr: *mut JitMutatorContext,
    slot: u64,
    val: i64,
) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` and `HostBufferContext` for this call.
    let Some((_, host)) = (unsafe { ctx_and_host_mut(ctx_ptr) }) else {
        return;
    };
    if let Some(dst) = host.dyn_bytes.get_mut(slot as usize) {
        let mut num_buf = [0u8; 24];
        let s = format_i64_decimal(val, &mut num_buf);
        let avail = MAX_JIT_RAND_BYTES.saturating_sub(dst.len());
        dst.extend_from_slice(&s[..s.len().min(avail)]);
    }
}

/// Reloc-free `extern "C"` helper: append `host.snippet_pools[pool_idx][idx_1based - 1]` to `host.dyn_bytes[slot]`.
pub(crate) extern "C" fn jit_host_dyn_append_pool_item(
    ctx_ptr: *mut JitMutatorContext,
    slot: u64,
    pool_idx: u64,
    idx_1based: i64,
) {
    if idx_1based < 1 {
        return;
    }
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` and `HostBufferContext` for this call.
    let Some((_, host)) = (unsafe { ctx_and_host_mut(ctx_ptr) }) else {
        return;
    };
    let item_opt =
        host.snippet_pools.get(pool_idx as usize).and_then(|p| p.get((idx_1based - 1) as usize));
    if let (Some(item), Some(dst)) = (item_opt, host.dyn_bytes.get_mut(slot as usize)) {
        let avail = MAX_JIT_RAND_BYTES.saturating_sub(dst.len());
        dst.extend_from_slice(&item[..item.len().min(avail)]);
    }
}

/// Reloc-free `extern "C"` helper: append `host.dyn_bytes[base_slot + idx_1based - 1]` to `host.dyn_bytes[dst_slot]`.
pub(crate) extern "C" fn jit_host_dyn_append_tuple_item(
    ctx_ptr: *mut JitMutatorContext,
    dst_slot: u64,
    packed_base_len: u64,
    idx_1based: i64,
) {
    let base_slot = (packed_base_len >> 32) as usize;
    let len = (packed_base_len & 0xffff_ffff) as usize;
    if idx_1based < 1 || (idx_1based as usize) > len {
        return;
    }
    let src_slot = base_slot + (idx_1based as usize) - 1;
    jit_host_dyn_append_dyn(ctx_ptr, dst_slot, src_slot as u64);
}

/// Reloc-free `extern "C"` helper: sample a donor slice of up to `max_len` bytes and append to `host.dyn_bytes[slot]`.
pub(crate) extern "C" fn jit_host_dyn_append_donor_slice(
    ctx_ptr: *mut JitMutatorContext,
    slot: u64,
    max_len: i64,
) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` and `HostBufferContext` for this call.
    let Some((ctx, host)) = (unsafe { ctx_and_host_mut(ctx_ptr) }) else {
        return;
    };
    let slice = sample_donor_slice(&mut ctx.seed, host.donors, max_len);
    if !slice.is_empty() {
        if let Some(dst) = host.dyn_bytes.get_mut(slot as usize) {
            let avail = MAX_JIT_RAND_BYTES.saturating_sub(dst.len());
            dst.extend_from_slice(&slice[..slice.len().min(avail)]);
        }
    }
}

/// Reloc-free `extern "C"` helper: append `len` pseudo-random bytes to `host.dyn_bytes[slot]`.
pub(crate) extern "C" fn jit_host_dyn_append_rand_bytes(
    ctx_ptr: *mut JitMutatorContext,
    slot: u64,
    len: i64,
) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` and `HostBufferContext` for this call.
    let Some((ctx, host)) = (unsafe { ctx_and_host_mut(ctx_ptr) }) else {
        return;
    };
    let Some(dst) = host.dyn_bytes.get_mut(slot as usize) else {
        return;
    };
    let avail = MAX_JIT_RAND_BYTES.saturating_sub(dst.len());
    let req = (len.max(0) as usize).min(MAX_JIT_RAND_BYTES).min(avail);
    if req == 0 {
        return;
    }
    let old_len = dst.len();
    dst.resize(old_len + req, 0);
    for chunk in dst[old_len..].chunks_mut(8) {
        let bytes = next_splitmix_u64(&mut ctx.seed).to_le_bytes();
        let copy_len = chunk.len().min(8);
        chunk[..copy_len].copy_from_slice(&bytes[..copy_len]);
    }
}

/// Reloc-free `extern "C"` helper: append `string.sub(buf, start_1based, end_1based)` to `host.dyn_bytes[slot]`.
pub(crate) extern "C" fn jit_host_dyn_append_buf_sub1(
    ctx_ptr: *mut JitMutatorContext,
    slot: u64,
    start_1based: i64,
    end_1based: i64,
) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` and `HostBufferContext` for this call.
    let Some((ctx, host)) = (unsafe { ctx_and_host_mut(ctx_ptr) }) else {
        return;
    };
    // SAFETY: `ctx.buf_ptr[..ctx.buf_len]` references the live caller input buffer for this call.
    let buf_slice = unsafe { resolve_ctx_buf_slice(ctx.buf_ptr.cast_const(), ctx.buf_len) };
    let (s, e) = resolve_lua_sub_bounds(buf_slice.len(), start_1based, end_1based);
    if s < e {
        if let Some(dst) = host.dyn_bytes.get_mut(slot as usize) {
            let slice = &buf_slice[s..e];
            let avail = MAX_JIT_RAND_BYTES.saturating_sub(dst.len());
            dst.extend_from_slice(&slice[..slice.len().min(avail)]);
        }
    }
}

/// Reloc-free `extern "C"` helper: append `string.sub(dyn_bytes[src_slot], start_1based, end_1based)` to `dyn_bytes[dst_slot]`.
pub(crate) extern "C" fn jit_host_dyn_append_dyn_sub1(
    ctx_ptr: *mut JitMutatorContext,
    packed_slots: u64,
    start_1based: i64,
    end_1based: i64,
) {
    let dst_slot = (packed_slots >> 32) as usize;
    let src_slot = (packed_slots & 0xffff_ffff) as usize;
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` and `HostBufferContext` for this call.
    let Some((_, host)) = (unsafe { ctx_and_host_mut(ctx_ptr) }) else {
        return;
    };
    if dst_slot == src_slot {
        if let Some(dst) = host.dyn_bytes.get_mut(dst_slot) {
            let (s, e) = resolve_lua_sub_bounds(dst.len(), start_1based, end_1based);
            if s < e {
                let avail = MAX_JIT_RAND_BYTES.saturating_sub(dst.len());
                let take = (e - s).min(avail);
                if take > 0 {
                    dst.extend_from_within(s..s + take);
                }
            }
        }
    } else if let Some((dst, src)) = get_dst_and_src_dyn(host.dyn_bytes, dst_slot, src_slot) {
        let (s, e) = resolve_lua_sub_bounds(src.len(), start_1based, end_1based);
        if s < e {
            let sub = &src[s..e];
            let avail = MAX_JIT_RAND_BYTES.saturating_sub(dst.len());
            dst.extend_from_slice(&sub[..sub.len().min(avail)]);
        }
    }
}

/// Reloc-free `extern "C"` helper: append `string.format("%q", dyn_bytes[src_slot])` to `dyn_bytes[dst_slot]`.
pub(crate) extern "C" fn jit_host_dyn_append_quoted(
    ctx_ptr: *mut JitMutatorContext,
    dst_slot: u64,
    src_slot: u64,
) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` and `HostBufferContext` for this call.
    let Some((_, host)) = (unsafe { ctx_and_host_mut(ctx_ptr) }) else {
        return;
    };
    let (dst_idx, src_idx) = (dst_slot as usize, src_slot as usize);
    if let Some((dst, src)) = get_dst_and_src_dyn(host.dyn_bytes, dst_idx, src_idx) {
        if crate::jit::mutator_jit::lua_pattern::lua_quote_bytes_checked(
            src,
            dst,
            MAX_JIT_RAND_BYTES,
        )
        .is_err()
        {
            dst.truncate(MAX_JIT_RAND_BYTES);
        }
    } else if let Some(src) = host.dyn_bytes.get(src_idx).cloned() {
        if let Some(dst) = host.dyn_bytes.get_mut(dst_idx) {
            if crate::jit::mutator_jit::lua_pattern::lua_quote_bytes_checked(
                &src,
                dst,
                MAX_JIT_RAND_BYTES,
            )
            .is_err()
            {
                dst.truncate(MAX_JIT_RAND_BYTES);
            }
        }
    }
}

/// Reloc-free `extern "C"` helper: evaluate `string.gsub(src, needle, repl)` into `dyn_bytes[dst_slot]`.
pub(crate) extern "C" fn jit_host_dyn_gsub_plain(
    ctx_ptr: *mut JitMutatorContext,
    dst_slot: u64,
    src_slot: u64,
    packed_needle_repl: u64,
) {
    let (needle_slot, repl_slot) =
        ((packed_needle_repl >> 32) as usize, (packed_needle_repl & 0xffff_ffff) as usize);
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` and `HostBufferContext` for this call.
    let Some((_, host)) = (unsafe { ctx_and_host_mut(ctx_ptr) }) else {
        return;
    };
    let (dst_idx, src_idx, len) = (dst_slot as usize, src_slot as usize, host.dyn_bytes.len());
    if dst_idx != src_idx
        && dst_idx != needle_slot
        && dst_idx != repl_slot
        && dst_idx.max(src_idx).max(needle_slot).max(repl_slot) < len
    {
        let mut out = core::mem::take(&mut host.dyn_bytes[dst_idx]);
        let (src, needle, repl) =
            (&host.dyn_bytes[src_idx], &host.dyn_bytes[needle_slot], &host.dyn_bytes[repl_slot]);
        crate::jit::mutator_jit::lua_pattern::lua_gsub_plain_into(
            src,
            needle,
            repl,
            MAX_JIT_RAND_BYTES,
            &mut out,
        );
        host.dyn_bytes[dst_idx] = out;
        return;
    }
    let (Some(src), Some(needle), Some(repl)) = (
        host.dyn_bytes.get(src_idx).cloned(),
        host.dyn_bytes.get(needle_slot).cloned(),
        host.dyn_bytes.get(repl_slot).cloned(),
    ) else {
        return;
    };
    if let Some(dst) = host.dyn_bytes.get_mut(dst_idx) {
        crate::jit::mutator_jit::lua_pattern::lua_gsub_plain_into(
            &src,
            &needle,
            &repl,
            MAX_JIT_RAND_BYTES,
            dst,
        );
    }
}

/// Reloc-free `extern "C"` helper: evaluate `luafl.patch(buf, offset, dyn_bytes[rep_slot])` into `dyn_bytes[dst_slot]`.
pub(crate) extern "C" fn jit_host_dyn_patch_from_buf(
    ctx_ptr: *mut JitMutatorContext,
    packed_dst_rep: u64,
    offset: i64,
) {
    let (dst_slot, rep_slot) =
        ((packed_dst_rep >> 32) as usize, (packed_dst_rep & 0xffff_ffff) as usize);
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` and `HostBufferContext` for this call.
    let Some((ctx, host)) = (unsafe { ctx_and_host_mut(ctx_ptr) }) else {
        return;
    };
    // SAFETY: `ctx.buf_ptr[..ctx.buf_len]` references the live caller input buffer for this call.
    let buf = unsafe { resolve_ctx_buf_slice(ctx.buf_ptr.cast_const(), ctx.buf_len) };
    let start = if offset <= 1 { 0 } else { (offset as usize).saturating_sub(1).min(buf.len()) };
    if let Some((dst, rep)) = get_dst_and_src_dyn(host.dyn_bytes, dst_slot, rep_slot) {
        write_patched_buf_to_dyn(dst, buf, start, rep);
    } else if let Some(rep) = host.dyn_bytes.get(rep_slot).cloned() {
        if let Some(dst) = host.dyn_bytes.get_mut(dst_slot) {
            write_patched_buf_to_dyn(dst, buf, start, &rep);
        }
    }
}

/// Reloc-free `extern "C"` helper: evaluate `luafl.splice(buf, offset, del_len, dyn_bytes[rep_slot])` into `dyn_bytes[dst_slot]`.
pub(crate) extern "C" fn jit_host_dyn_splice_from_buf(
    ctx_ptr: *mut JitMutatorContext,
    packed_dst_rep: u64,
    offset: i64,
    del_len: i64,
) {
    let (dst_slot, rep_slot) =
        ((packed_dst_rep >> 32) as usize, (packed_dst_rep & 0xffff_ffff) as usize);
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` and `HostBufferContext` for this call.
    let Some((ctx, host)) = (unsafe { ctx_and_host_mut(ctx_ptr) }) else {
        return;
    };
    // SAFETY: `ctx.buf_ptr[..ctx.buf_len]` references the live caller input buffer for this call.
    let buf = unsafe { resolve_ctx_buf_slice(ctx.buf_ptr.cast_const(), ctx.buf_len) };
    let start = if offset <= 1 { 0 } else { (offset as usize).saturating_sub(1).min(buf.len()) };
    let del = (del_len.max(0) as usize).min(buf.len().saturating_sub(start));
    let (del_end, tail_len) =
        (start.saturating_add(del), buf.len().saturating_sub(start.saturating_add(del)));
    if let Some((dst, rep)) = get_dst_and_src_dyn(host.dyn_bytes, dst_slot, rep_slot) {
        write_spliced_buf_to_dyn(dst, buf, start, del_end, tail_len, rep);
    } else if let Some(rep) = host.dyn_bytes.get(rep_slot).cloned() {
        if let Some(dst) = host.dyn_bytes.get_mut(dst_slot) {
            write_spliced_buf_to_dyn(dst, buf, start, del_end, tail_len, &rep);
        }
    }
}

/// Reloc-free `extern "C"` helper: replace `host.buf` with `host.dyn_bytes[slot]`.
pub(crate) extern "C" fn jit_host_set_dyn(ctx_ptr: *mut JitMutatorContext, slot: u64) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` and `HostBufferContext` for this call.
    if let Some((ctx, host)) = unsafe { ctx_and_host_mut(ctx_ptr) } {
        if let Some(src) = host.dyn_bytes.get(slot as usize) {
            set_buf_from_slice(ctx, host.buf, src);
        }
    }
}

/// Reloc-free `extern "C"` helper: append `host.dyn_bytes[slot]` to `host.buf`.
pub(crate) extern "C" fn jit_host_append_dyn(ctx_ptr: *mut JitMutatorContext, slot: u64) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` and `HostBufferContext` for this call.
    if let Some((ctx, host)) = unsafe { ctx_and_host_mut(ctx_ptr) } {
        if let Some(src) = host.dyn_bytes.get(slot as usize) {
            append_bytes_to_buf_bounded(ctx, host.buf, src);
        }
    }
}

/// Reloc-free `extern "C"` helper: patch `host.dyn_bytes[slot]` into `host.buf` at 1-based `offset`.
pub(crate) extern "C" fn jit_host_patch_dyn(
    ctx_ptr: *mut JitMutatorContext,
    offset: i64,
    slot: u64,
) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` and `HostBufferContext` for this call.
    if let Some((ctx, host)) = unsafe { ctx_and_host_mut(ctx_ptr) } {
        if let Some(rep) = host.dyn_bytes.get(slot as usize) {
            patch_slice_into_buf(ctx, host.buf, offset, rep);
        }
    }
}

/// Reloc-free `extern "C"` helper: splice `host.dyn_bytes[slot]` into `host.buf` at 1-based `offset`.
pub(crate) extern "C" fn jit_host_splice_dyn(
    ctx_ptr: *mut JitMutatorContext,
    offset: i64,
    del_len: i64,
    slot: u64,
) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` and `HostBufferContext` for this call.
    if let Some((ctx, host)) = unsafe { ctx_and_host_mut(ctx_ptr) } {
        if let Some(rep) = host.dyn_bytes.get(slot as usize) {
            splice_slice_into_buf(ctx, host.buf, offset, del_len, rep);
        }
    }
}
