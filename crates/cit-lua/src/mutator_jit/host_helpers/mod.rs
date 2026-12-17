//! Reloc-free `extern "C"` host intrinsics invoked by native Cranelift and WebAssembly mutators.

#[cfg(feature = "jit")]
use super::{HostBufferContext, JitMutatorContext};
use super::{SPLITMIX_GAMMA, SPLITMIX_MUL1, SPLITMIX_MUL2};

/// Maximum random byte count materialized by `luafl.rand_bytes` in Tier-A mutators.
pub(crate) const MAX_JIT_RAND_BYTES: usize = 65_536;

#[cfg(feature = "jit")]
#[inline]
unsafe fn ctx_and_host_ref_portable<'a>(
    ctx_ptr: *mut JitMutatorContext,
) -> Option<(&'a JitMutatorContext, &'a HostBufferContext<'a>)> {
    // SAFETY: Caller guarantees `ctx_ptr` points to a live stack `JitMutatorContext`.
    let ctx = unsafe { ctx_ptr.as_ref()? };
    // SAFETY: `ctx.host_ptr` points to the live `HostBufferContext` for this invocation.
    let host = unsafe { ctx.host_ptr.cast::<HostBufferContext<'a>>().as_ref()? };
    Some((ctx, host))
}

#[cfg(feature = "jit")]
#[inline]
unsafe fn ctx_and_host_mut_portable<'a>(
    ctx_ptr: *mut JitMutatorContext,
) -> Option<(&'a mut JitMutatorContext, &'a mut HostBufferContext<'a>)> {
    // SAFETY: Caller guarantees `ctx_ptr` points to a live stack `JitMutatorContext`.
    let ctx = unsafe { ctx_ptr.as_mut()? };
    // SAFETY: `ctx.host_ptr` points to the live `HostBufferContext` for this invocation.
    let host = unsafe { ctx.host_ptr.cast::<HostBufferContext<'a>>().as_mut()? };
    Some((ctx, host))
}

/// Reloc-free `extern "C"` helper: return `host.dyn_int_lists[list_id].len()`.
#[cfg(feature = "jit")]
pub(crate) extern "C" fn jit_host_int_list_len(
    ctx_ptr: *mut JitMutatorContext,
    list_id: u64,
) -> i64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` and `HostBufferContext`.
    let Some((_, host)) = (unsafe { ctx_and_host_ref_portable(ctx_ptr) }) else {
        return 0;
    };
    host.dyn_int_lists.get(list_id as usize).map_or(0, |l| l.len() as i64)
}

/// Reloc-free `extern "C"` helper: read 1-based element from `host.dyn_int_lists[list_id]`.
#[cfg(feature = "jit")]
pub(crate) extern "C" fn jit_host_int_list_get1(
    ctx_ptr: *mut JitMutatorContext,
    list_id: u64,
    idx_1based: i64,
) -> i64 {
    if idx_1based < 1 {
        return 0;
    }
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` and `HostBufferContext`.
    let Some((_, host)) = (unsafe { ctx_and_host_ref_portable(ctx_ptr) }) else {
        return 0;
    };
    host.dyn_int_lists
        .get(list_id as usize)
        .and_then(|l| l.get((idx_1based - 1) as usize))
        .copied()
        .unwrap_or(0)
}

/// Reloc-free `extern "C"` helper: clear `host.dyn_int_lists[list_id]`.
#[cfg(feature = "jit")]
pub(crate) extern "C" fn jit_host_int_list_clear(ctx_ptr: *mut JitMutatorContext, list_id: u64) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` and `HostBufferContext`.
    let Some((_, host)) = (unsafe { ctx_and_host_mut_portable(ctx_ptr) }) else {
        return;
    };
    if let Some(list) = host.dyn_int_lists.get_mut(list_id as usize) {
        list.clear();
    }
}

/// Reloc-free `extern "C"` helper: push `val` onto `host.dyn_int_lists[list_id]`.
#[cfg(feature = "jit")]
pub(crate) extern "C" fn jit_host_int_list_push(
    ctx_ptr: *mut JitMutatorContext,
    list_id: u64,
    val: i64,
) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` and `HostBufferContext`.
    let Some((_, host)) = (unsafe { ctx_and_host_mut_portable(ctx_ptr) }) else {
        return;
    };
    if let Some(list) = host.dyn_int_lists.get_mut(list_id as usize) {
        if list.len() < MAX_JIT_RAND_BYTES {
            list.push(val);
        }
    }
}

/// Reloc-free `extern "C"` helper: write `val` into 1-based slot `idx_1based` of
/// `host.dyn_int_lists[list_id]` (`1..=len` overwrites in-place; `len + 1` appends).
#[cfg(feature = "jit")]
pub(crate) extern "C" fn jit_host_int_list_set1(
    ctx_ptr: *mut JitMutatorContext,
    list_id: u64,
    idx_1based: i64,
    val: i64,
) {
    if idx_1based < 1 {
        return;
    }
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` and `HostBufferContext`.
    let Some((_, host)) = (unsafe { ctx_and_host_mut_portable(ctx_ptr) }) else {
        return;
    };
    if let Some(list) = host.dyn_int_lists.get_mut(list_id as usize) {
        let u_idx = (idx_1based - 1) as usize;
        if u_idx < list.len() {
            list[u_idx] = val;
        } else if u_idx == list.len() && list.len() < MAX_JIT_RAND_BYTES {
            list.push(val);
        }
    }
}

#[inline]
pub(super) fn next_splitmix_u64(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_add(SPLITMIX_GAMMA);
    let mut z = *seed;
    z = (z ^ (z >> 30)).wrapping_mul(SPLITMIX_MUL1);
    z = (z ^ (z >> 27)).wrapping_mul(SPLITMIX_MUL2);
    z ^ (z >> 31)
}

#[inline]
pub(super) fn rand_below_usize(seed: &mut u64, bound: usize) -> usize {
    if bound <= 1 {
        0
    } else {
        (next_splitmix_u64(seed) % (bound as u64)) as usize
    }
}

/// Resolve Lua 1-based inclusive `[start_1based, end_1based]` (supporting negative indices) into `0..=len`.
#[inline]
pub fn resolve_lua_sub_bounds(len: usize, start_1based: i64, end_1based: i64) -> (usize, usize) {
    let n = len as i64;
    let s = if start_1based < 0 { (n + start_1based + 1).max(1) } else { start_1based.max(1) };
    let e = if end_1based < 0 { (n + end_1based + 1).min(n) } else { end_1based.min(n) };
    if s > e || e <= 0 {
        (0, 0)
    } else {
        ((s - 1) as usize, e as usize)
    }
}

/// Reloc-free `extern "C"` helper: compute IEEE 802.3 CRC32 over `buf[start..=end]` (1-based)
/// directly from register arguments `(buf_ptr, buf_len, start_1based, end_1based)`.
pub(crate) extern "C" fn jit_host_crc32_range(
    buf_ptr: *const u8,
    buf_len: usize,
    start_1based: i64,
    end_1based: i64,
) -> i64 {
    if buf_ptr.is_null() || buf_len == 0 {
        return 0;
    }
    // SAFETY: `buf_ptr` is non-null and points to `buf_len` initialized bytes in the caller buffer.
    let bytes = unsafe { core::slice::from_raw_parts(buf_ptr, buf_len) };
    let (s, e) = resolve_lua_sub_bounds(bytes.len(), start_1based, end_1based);
    i64::from(crc32fast::hash(&bytes[s..e]))
}

/// Reloc-free `extern "C"` helper: compute RFC 1950 Adler-32 over `buf[start..=end]` (1-based)
/// using AVX2/NEON SIMD or portable SWAR accumulation over NMAX=5552 chunks.
pub(crate) extern "C" fn jit_host_adler32_range(
    buf_ptr: *const u8,
    buf_len: usize,
    start_1based: i64,
    end_1based: i64,
) -> i64 {
    if buf_ptr.is_null() || buf_len == 0 {
        return 1;
    }
    // SAFETY: `buf_ptr` is non-null and points to `buf_len` initialized bytes in the caller buffer.
    let bytes = unsafe { core::slice::from_raw_parts(buf_ptr, buf_len) };
    let (s, e) = resolve_lua_sub_bounds(bytes.len(), start_1based, end_1based);
    super::lua_pattern_ext::adler32_slice_simd(&bytes[s..e])
}

#[inline]
pub(crate) fn sample_donor_slice<'a>(
    seed: &mut u64,
    donors: &'a [Vec<u8>],
    max_len: i64,
) -> &'a [u8] {
    let cap = max_len.max(0) as usize;
    if cap == 0 || donors.is_empty() {
        return &[];
    }
    let d_idx = rand_below_usize(seed, donors.len());
    let donor = &donors[d_idx];
    if donor.is_empty() {
        return &[];
    }
    let bound_len = cap.min(donor.len());
    let slice_len =
        if bound_len <= 1 { 1 } else { rand_below_usize(seed, bound_len).saturating_add(1) };
    let max_start = donor.len().saturating_sub(slice_len);
    let start =
        if max_start == 0 { 0 } else { rand_below_usize(seed, max_start.saturating_add(1)) };
    &donor[start..start + slice_len]
}

pub(crate) fn parse_tier_a_tonumber_bytes(bytes: &[u8]) -> Option<i64> {
    let s = core::str::from_utf8(bytes).ok()?;
    super::general::parse_lua_int_str(s)
}

pub(crate) fn is_lua_valid_number_bytes(bytes: &[u8]) -> bool {
    let Ok(s) = core::str::from_utf8(bytes) else {
        return false;
    };
    super::general::parse_lua_int_str(s).is_some()
        || super::general::parse_lua_float_str(s).is_some()
}

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
mod dyn_ops;
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
mod native_ops;

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) use self::dyn_ops::*;
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) use self::native_ops::*;
