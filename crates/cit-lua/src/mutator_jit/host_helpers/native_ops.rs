//! Native Tier-A Cranelift `extern "C"` host intrinsics (`cit_lua::mutator_jit::host_helpers::native_ops`).

use super::{
    jit_host_adler32_range, jit_host_crc32_range, next_splitmix_u64, parse_tier_a_tonumber_bytes,
    resolve_lua_sub_bounds, sample_donor_slice, MAX_JIT_RAND_BYTES,
};
use crate::jit::mutator_jit::{HostBufferContext, JitMutatorContext};

#[inline]
pub(crate) unsafe fn ctx_and_host_mut<'a>(
    ctx_ptr: *mut JitMutatorContext,
) -> Option<(&'a mut JitMutatorContext, &'a mut HostBufferContext<'a>)> {
    // SAFETY: Caller guarantees `ctx_ptr` and `ctx.host_ptr` point to disjoint stack structs for this call.
    unsafe {
        let ctx = ctx_ptr.as_mut()?;
        let host = ctx.host_ptr.cast::<HostBufferContext<'a>>().as_mut()?;
        Some((ctx, host))
    }
}

#[inline]
pub(crate) unsafe fn ctx_and_host_ref<'a>(
    ctx_ptr: *mut JitMutatorContext,
) -> Option<(&'a JitMutatorContext, &'a HostBufferContext<'a>)> {
    // SAFETY: Caller guarantees `ctx_ptr` and `ctx.host_ptr` point to live stack structs for this call.
    unsafe {
        let ctx = ctx_ptr.as_ref()?;
        let host = ctx.host_ptr.cast::<HostBufferContext<'a>>().as_ref()?;
        Some((ctx, host))
    }
}

/// Reloc-free `extern "C"` helper: compute IEEE 802.3 CRC32 over `host.dyn_bytes[slot][start..=end]`.
pub(crate) extern "C" fn jit_host_dyn_crc32_range(
    ctx_ptr: *mut JitMutatorContext,
    slot: i64,
    start_1based: i64,
    end_1based: i64,
) -> i64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` and `HostBufferContext` for this call.
    let Some((_, host)) = (unsafe { ctx_and_host_ref(ctx_ptr) }) else {
        return 0;
    };
    let Some(bytes) = host.dyn_bytes.get(slot as usize) else {
        return 0;
    };
    jit_host_crc32_range(bytes.as_ptr(), bytes.len(), start_1based, end_1based)
}

/// Reloc-free `extern "C"` helper: compute RFC 1950 Adler-32 over `host.dyn_bytes[slot][start..=end]`.
pub(crate) extern "C" fn jit_host_dyn_adler32_range(
    ctx_ptr: *mut JitMutatorContext,
    slot: i64,
    start_1based: i64,
    end_1based: i64,
) -> i64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` and `HostBufferContext` for this call.
    let Some((_, host)) = (unsafe { ctx_and_host_ref(ctx_ptr) }) else {
        return 1;
    };
    let Some(bytes) = host.dyn_bytes.get(slot as usize) else {
        return 1;
    };
    jit_host_adler32_range(bytes.as_ptr(), bytes.len(), start_1based, end_1based)
}

#[inline]
pub(crate) fn set_buf_from_slice(ctx: &mut JitMutatorContext, buf: &mut Vec<u8>, src: &[u8]) {
    let take_len = src.len().min(ctx.max_size);
    if buf.as_slice() != &src[..take_len] {
        buf.clear();
        buf.extend_from_slice(&src[..take_len]);
        ctx.mutated = 1;
    }
    ctx.buf_len = buf.len();
    ctx.buf_ptr = buf.as_mut_ptr();
}

#[inline]
pub(crate) fn patch_slice_into_buf(
    ctx: &mut JitMutatorContext,
    buf: &mut Vec<u8>,
    offset: i64,
    rep: &[u8],
) {
    let start = if offset <= 1 { 0 } else { (offset as usize).saturating_sub(1).min(buf.len()) };
    let end = start.saturating_add(rep.len());
    let prev_len = buf.len();
    let target_end = end.min(ctx.max_size);
    if target_end > prev_len {
        buf.resize(target_end, 0);
    }
    let copy_end = end.min(buf.len());
    let copy_len = copy_end.saturating_sub(start);
    if copy_len > 0 && (buf.len() != prev_len || buf[start..copy_end] != rep[..copy_len]) {
        buf[start..copy_end].copy_from_slice(&rep[..copy_len]);
        ctx.mutated = 1;
    }
    ctx.buf_len = buf.len();
    ctx.buf_ptr = buf.as_mut_ptr();
}

#[inline]
pub(crate) fn splice_slice_into_buf(
    ctx: &mut JitMutatorContext,
    buf: &mut Vec<u8>,
    offset: i64,
    del_len: i64,
    rep: &[u8],
) {
    let start = if offset <= 1 { 0 } else { (offset as usize).saturating_sub(1).min(buf.len()) };
    let del = (del_len.max(0) as usize).min(buf.len().saturating_sub(start));
    let del_end = start.saturating_add(del);
    let max_total = ctx.max_size.min(MAX_JIT_RAND_BYTES);
    let rep_slice = &rep[..rep.len().min(max_total.saturating_sub(start))];
    if del == rep_slice.len() && buf.len() <= max_total {
        if &buf[start..del_end] != rep_slice {
            buf[start..del_end].copy_from_slice(rep_slice);
            ctx.mutated = 1;
        }
    } else {
        buf.splice(start..del_end, rep_slice.iter().copied());
        if buf.len() > max_total {
            buf.truncate(max_total);
        }
        ctx.mutated = 1;
    }
    ctx.buf_len = buf.len();
    ctx.buf_ptr = buf.as_mut_ptr();
}

#[inline]
pub(crate) fn write_patched_buf_to_dyn(dst: &mut Vec<u8>, buf: &[u8], start: usize, rep: &[u8]) {
    let end = start.saturating_add(rep.len());
    let total_len = buf.len().max(end).min(MAX_JIT_RAND_BYTES);
    dst.clear();
    dst.reserve(total_len);
    dst.extend_from_slice(&buf[..start.min(total_len)]);
    let avail = total_len.saturating_sub(dst.len());
    dst.extend_from_slice(&rep[..rep.len().min(avail)]);
    if end < buf.len() && dst.len() < total_len {
        let tail_avail = total_len.saturating_sub(dst.len());
        dst.extend_from_slice(&buf[end..end + (buf.len() - end).min(tail_avail)]);
    }
}

#[inline]
pub(crate) fn write_spliced_buf_to_dyn(
    dst: &mut Vec<u8>,
    buf: &[u8],
    start: usize,
    del_end: usize,
    tail_len: usize,
    rep: &[u8],
) {
    let total_len =
        start.saturating_add(rep.len()).saturating_add(tail_len).min(MAX_JIT_RAND_BYTES);
    dst.clear();
    dst.reserve(total_len);
    dst.extend_from_slice(&buf[..start.min(total_len)]);
    let avail = total_len.saturating_sub(dst.len());
    dst.extend_from_slice(&rep[..rep.len().min(avail)]);
    let tail_avail = total_len.saturating_sub(dst.len());
    if tail_avail > 0 && del_end < buf.len() {
        dst.extend_from_slice(&buf[del_end..del_end + tail_len.min(tail_avail)]);
    }
}

/// Reloc-free `extern "C"` helper: replace `host.buf` with `constants[const_idx]`.
pub(crate) extern "C" fn jit_host_set_const(ctx_ptr: *mut JitMutatorContext, const_idx: u64) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` and `HostBufferContext` for this call.
    if let Some((ctx, host)) = unsafe { ctx_and_host_mut(ctx_ptr) } {
        if let Some(src) = host.constants.get(const_idx as usize) {
            set_buf_from_slice(ctx, host.buf, src);
        }
    }
}

/// Reloc-free `extern "C"` helper: append `constants[const_idx]` to `host.buf`.
pub(crate) extern "C" fn jit_host_append_const(ctx_ptr: *mut JitMutatorContext, const_idx: u64) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` and `HostBufferContext` for this call.
    if let Some((ctx, host)) = unsafe { ctx_and_host_mut(ctx_ptr) } {
        if let Some(src) = host.constants.get(const_idx as usize) {
            append_bytes_to_buf_bounded(ctx, host.buf, src);
        }
    }
}

/// Reloc-free `extern "C"` helper: append a packed integer (`width` in `{1, 2, 4}`, `is_be` in `{0, 1}`).
pub(crate) extern "C" fn jit_host_append_packed_int(
    ctx_ptr: *mut JitMutatorContext,
    val: i64,
    packed_mode: u64,
) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` and `HostBufferContext` for this call.
    let Some((ctx, host)) = (unsafe { ctx_and_host_mut(ctx_ptr) }) else {
        return;
    };
    match packed_mode {
        1 => append_bytes_to_buf_bounded(ctx, host.buf, &[(val & 0xff) as u8]),
        2 => append_bytes_to_buf_bounded(ctx, host.buf, &(val as u16).to_be_bytes()),
        3 => append_bytes_to_buf_bounded(ctx, host.buf, &(val as u16).to_le_bytes()),
        4 => append_bytes_to_buf_bounded(ctx, host.buf, &(val as u32).to_be_bytes()),
        5 => append_bytes_to_buf_bounded(ctx, host.buf, &(val as u32).to_le_bytes()),
        _ => {}
    }
}

/// Reloc-free `extern "C"` helper: patch a packed integer at 1-based `offset` into `host.buf`
/// when `offset + width - 1 > host.buf.len()` (extending `host.buf` up to `ctx.max_size`).
pub(crate) extern "C" fn jit_host_patch_packed_int(
    ctx_ptr: *mut JitMutatorContext,
    offset: i64,
    val: i64,
    packed_mode: u64,
) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` and `HostBufferContext` for this call.
    let Some((ctx, host)) = (unsafe { ctx_and_host_mut(ctx_ptr) }) else {
        return;
    };
    if host.is_slice_backed {
        return;
    }
    match packed_mode {
        2 => patch_slice_into_buf(ctx, host.buf, offset, &(val as u16).to_be_bytes()),
        3 => patch_slice_into_buf(ctx, host.buf, offset, &(val as u16).to_le_bytes()),
        4 => patch_slice_into_buf(ctx, host.buf, offset, &(val as u32).to_be_bytes()),
        5 => patch_slice_into_buf(ctx, host.buf, offset, &(val as u32).to_le_bytes()),
        _ => {}
    }
}

/// Reloc-free `extern "C"` helper: append `len` pseudo-random bytes to `host.buf`.
pub(crate) extern "C" fn jit_host_append_rand_bytes(ctx_ptr: *mut JitMutatorContext, len: i64) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` and `HostBufferContext` for this call.
    let Some((ctx, host)) = (unsafe { ctx_and_host_mut(ctx_ptr) }) else {
        return;
    };
    let req = (len.max(0) as usize)
        .min(MAX_JIT_RAND_BYTES)
        .min(ctx.max_size.saturating_sub(host.buf.len()));
    if req == 0 {
        return;
    }
    let old_len = host.buf.len();
    host.buf.resize(old_len + req, 0);
    for chunk in host.buf[old_len..].chunks_mut(8) {
        let bytes = next_splitmix_u64(&mut ctx.seed).to_le_bytes();
        chunk.copy_from_slice(&bytes[..chunk.len().min(8)]);
    }
    ctx.mutated = 1;
    ctx.buf_len = host.buf.len();
    ctx.buf_ptr = host.buf.as_mut_ptr();
}

/// Reloc-free `extern "C"` helper: append a random donor slice of up to `max_len` bytes.
pub(crate) extern "C" fn jit_host_append_donor_slice(
    ctx_ptr: *mut JitMutatorContext,
    max_len: i64,
) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` and `HostBufferContext` for this call.
    if let Some((ctx, host)) = unsafe { ctx_and_host_mut(ctx_ptr) } {
        let slice = sample_donor_slice(&mut ctx.seed, host.donors, max_len);
        append_bytes_to_buf_bounded(ctx, host.buf, slice);
    }
}

/// Reloc-free `extern "C"` helper: slice `host.buf` in-place to 1-based `[start, end]`.
pub(crate) extern "C" fn jit_host_slice_buf(
    ctx_ptr: *mut JitMutatorContext,
    start_1based: i64,
    end_1based: i64,
) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` and `HostBufferContext` for this call.
    let Some((ctx, host)) = (unsafe { ctx_and_host_mut(ctx_ptr) }) else {
        return;
    };
    let (s, e) = resolve_lua_sub_bounds(host.buf.len(), start_1based, end_1based);
    if s == 0 && e == host.buf.len() {
        return;
    }
    let new_len = e.saturating_sub(s);
    if s > 0 && new_len > 0 {
        host.buf.copy_within(s..e, 0);
    }
    host.buf.truncate(new_len);
    ctx.mutated = 1;
    ctx.buf_len = host.buf.len();
    ctx.buf_ptr = host.buf.as_mut_ptr();
}

/// Reloc-free `extern "C"` helper: overwrite `constants[const_idx]` at 1-based `offset`.
pub(crate) extern "C" fn jit_host_patch_const(
    ctx_ptr: *mut JitMutatorContext,
    offset: i64,
    const_idx: u64,
) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` and `HostBufferContext` for this call.
    let Some((ctx, host)) = (unsafe { ctx_and_host_mut(ctx_ptr) }) else {
        return;
    };
    if let Some(rep) = host.constants.get(const_idx as usize) {
        patch_slice_into_buf(ctx, host.buf, offset, rep);
    }
}

/// Reloc-free `extern "C"` helper: overwrite `len` pseudo-random bytes at 1-based `offset`.
pub(crate) extern "C" fn jit_host_patch_rand_bytes(
    ctx_ptr: *mut JitMutatorContext,
    offset: i64,
    len: i64,
) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` and `HostBufferContext` for this call.
    let Some((ctx, host)) = (unsafe { ctx_and_host_mut(ctx_ptr) }) else {
        return;
    };
    let req = (len.max(0) as usize).min(MAX_JIT_RAND_BYTES);
    if req == 0 {
        return;
    }
    let start =
        if offset <= 1 { 0 } else { (offset as usize).saturating_sub(1).min(host.buf.len()) };
    let prev_len = host.buf.len();
    let end = start.saturating_add(req).min(ctx.max_size);
    if end > prev_len {
        host.buf.resize(end, 0);
    }
    if start < end {
        let mut changed = end != prev_len;
        for chunk in host.buf[start..end].chunks_mut(8) {
            let bytes = next_splitmix_u64(&mut ctx.seed).to_le_bytes();
            let copy_len = chunk.len().min(8);
            if chunk[..copy_len] != bytes[..copy_len] {
                chunk[..copy_len].copy_from_slice(&bytes[..copy_len]);
                changed = true;
            }
        }
        if changed {
            ctx.mutated = 1;
        }
    }
    ctx.buf_len = host.buf.len();
    ctx.buf_ptr = host.buf.as_mut_ptr();
}

/// Reloc-free `extern "C"` helper: splice `constants[const_idx]` at 1-based `offset`, deleting `del_len`.
pub(crate) extern "C" fn jit_host_splice_const(
    ctx_ptr: *mut JitMutatorContext,
    offset: i64,
    del_len: i64,
    const_idx: u64,
) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` and `HostBufferContext` for this call.
    let Some((ctx, host)) = (unsafe { ctx_and_host_mut(ctx_ptr) }) else {
        return;
    };
    if let Some(rep) = host.constants.get(const_idx as usize) {
        splice_slice_into_buf(ctx, host.buf, offset, del_len, rep);
    }
}

/// Reloc-free `extern "C"` helper: splice a random donor slice of up to `max_len` bytes at `offset`.
pub(crate) extern "C" fn jit_host_splice_donor(
    ctx_ptr: *mut JitMutatorContext,
    offset: i64,
    del_len: i64,
    max_len: i64,
) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` and `HostBufferContext` for this call.
    let Some((ctx, host)) = (unsafe { ctx_and_host_mut(ctx_ptr) }) else {
        return;
    };
    let slice = sample_donor_slice(&mut ctx.seed, host.donors, max_len);
    splice_slice_into_buf(ctx, host.buf, offset, del_len, slice);
}

/// Reloc-free `extern "C"` helper: append/prepend snippet from `snippet_pools[pool_idx]`.
pub(crate) extern "C" fn jit_host_append_snippet(
    ctx_ptr: *mut JitMutatorContext,
    pool_idx: u64,
    choice: i64,
    packed_bounds: u64,
) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` and `HostBufferContext` for this call.
    let Some((ctx, host)) = (unsafe { ctx_and_host_mut(ctx_ptr) }) else {
        return;
    };
    let Some(pool) = host.snippet_pools.get(pool_idx as usize) else {
        return;
    };
    if pool.is_empty() {
        return;
    }
    let idx = (choice.max(0) as usize) % pool.len();
    let chosen = &pool[idx];
    let max_append = (packed_bounds >> 32) as usize;
    let fallback_prefix = (packed_bounds & 0xffff_ffff) as usize;

    if host.buf.len() < max_append {
        host.buf.extend_from_slice(chosen);
    } else {
        let keep = fallback_prefix.min(host.buf.len());
        let mut next = Vec::with_capacity(chosen.len().saturating_add(keep));
        next.extend_from_slice(chosen);
        next.extend_from_slice(&host.buf[..keep]);
        *host.buf = next;
    }
    if host.buf.len() > ctx.max_size {
        host.buf.truncate(ctx.max_size);
    }
    ctx.mutated = 1;
    ctx.buf_len = host.buf.len();
    ctx.buf_ptr = host.buf.as_mut_ptr();
}

/// Reloc-free `extern "C"` helper: clamp `host.buf` to `ctx.max_size`.
pub(crate) extern "C" fn jit_host_clamp_max_size(ctx_ptr: *mut JitMutatorContext) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this call.
    let Some(ctx) = (unsafe { ctx_ptr.as_mut() }) else {
        return;
    };
    if ctx.buf_len > ctx.max_size {
        // SAFETY: `ctx.host_ptr` points to the live stack `HostBufferContext` for this call.
        if let Some(host) = unsafe { ctx.host_ptr.cast::<HostBufferContext<'_>>().as_mut() } {
            if !host.is_slice_backed {
                host.buf.truncate(ctx.max_size);
                ctx.buf_ptr = host.buf.as_mut_ptr();
            }
        }
        ctx.buf_len = ctx.max_size;
    }
}

#[inline]
pub(crate) fn append_bytes_to_buf_bounded(
    ctx: &mut JitMutatorContext,
    buf: &mut Vec<u8>,
    src: &[u8],
) {
    if src.is_empty() || buf.len() >= ctx.max_size {
        return;
    }
    let avail = ctx.max_size.saturating_sub(buf.len());
    let take_len = src.len().min(avail);
    if take_len > 0 {
        buf.extend_from_slice(&src[..take_len]);
        ctx.mutated = 1;
        ctx.buf_len = buf.len();
        ctx.buf_ptr = buf.as_mut_ptr();
    }
}

#[inline]
pub(crate) fn get_dst_and_src_dyn(
    dyn_bytes: &mut [Vec<u8>],
    dst_slot: usize,
    src_slot: usize,
) -> Option<(&mut Vec<u8>, &[u8])> {
    if dst_slot == src_slot || dst_slot >= dyn_bytes.len() || src_slot >= dyn_bytes.len() {
        return None;
    }
    if dst_slot < src_slot {
        let (left, right) = dyn_bytes.split_at_mut(src_slot);
        Some((&mut left[dst_slot], right[0].as_slice()))
    } else {
        let (left, right) = dyn_bytes.split_at_mut(dst_slot);
        Some((&mut right[0], left[src_slot].as_slice()))
    }
}

#[inline]
pub(crate) fn format_i64_decimal(val: i64, buf: &mut [u8; 24]) -> &[u8] {
    let neg = val < 0;
    let mut mag: u64 = val.unsigned_abs();
    let mut pos = buf.len();
    loop {
        pos -= 1;
        buf[pos] = b'0' + (mag % 10) as u8;
        mag /= 10;
        if mag == 0 {
            break;
        }
    }
    if neg {
        pos -= 1;
        buf[pos] = b'-';
    }
    &buf[pos..]
}

/// Reloc-free `extern "C"` helper: return the current byte length of `host.dyn_bytes[slot]`.
pub(crate) extern "C" fn jit_host_dyn_len(ctx_ptr: *mut JitMutatorContext, slot: u64) -> i64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` and `HostBufferContext` for this call.
    let Some((_, host)) = (unsafe { ctx_and_host_ref(ctx_ptr) }) else {
        return 0;
    };
    host.dyn_bytes.get(slot as usize).map_or(0, |b| b.len() as i64)
}

/// Reloc-free `extern "C"` helper: read 1-based byte from `host.dyn_bytes[slot]`, compare
/// `host.dyn_bytes[slot & 0x7FFF_FFFF] == host.constants[idx_1based]` when `(slot & 0x8000_0000) != 0`,
/// or parse `tonumber(host.dyn_bytes[slot])` when `idx_1based == i64::MIN` (`i64::MIN + 1` for validity check).
pub(crate) extern "C" fn jit_host_dyn_get_byte1(
    ctx_ptr: *mut JitMutatorContext,
    slot: u64,
    idx_1based: i64,
) -> i64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` and `HostBufferContext` for this call.
    let Some((_, host)) = (unsafe { ctx_and_host_ref(ctx_ptr) }) else {
        return 0;
    };
    let real_slot = (slot & 0x7fff_ffff) as usize;
    let Some(bytes) = host.dyn_bytes.get(real_slot) else {
        return 0;
    };
    if (slot & 0x8000_0000) != 0 {
        let Some(c_bytes) = host.constants.get(idx_1based as usize) else {
            return 0;
        };
        return i64::from(bytes.as_slice() == c_bytes.as_slice());
    }
    if idx_1based == i64::MIN {
        return parse_tier_a_tonumber_bytes(bytes).unwrap_or(0);
    }
    if idx_1based == i64::MIN + 1 {
        return i64::from(super::is_lua_valid_number_bytes(bytes));
    }
    let len = bytes.len() as i64;
    let eff = if idx_1based < 0 { len + idx_1based + 1 } else { idx_1based };
    if eff >= 1 && eff <= len {
        i64::from(bytes[(eff - 1) as usize])
    } else {
        0
    }
}

#[inline]
pub(crate) unsafe fn resolve_ctx_buf_slice<'a>(buf_ptr: *const u8, buf_len: usize) -> &'a [u8] {
    if buf_ptr.is_null() || buf_len == 0 {
        &[]
    } else {
        // SAFETY: `buf_ptr` points to `buf_len` live bytes without touching `host.buf`'s tag.
        unsafe { core::slice::from_raw_parts(buf_ptr, buf_len) }
    }
}
