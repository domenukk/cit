//! Bitstream intrinsics (`lua_bit_read`, `lua_bit_patch_slice`, `lua_pack_leb128_into`,
//! `lua_u64_leb128`), host callback hooks (`register_host_fuzzer_hooks`), and compile-time
//! `require("<mod_name>")` module expansion (`boajit::jit::mutator_jit::lua_module_loader`).

mod free_alias;
mod lower_state_fmt;
mod require_expander;

use std::sync::atomic::{AtomicPtr, Ordering};

pub use require_expander::{
    check_lua_source_bytes_size, check_lua_source_size, expand_lua_requires,
    is_safe_lua_module_name, MAX_EXPANDED_SOURCE_BYTES,
};

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
const MAX_STACK_KRAFT_SCRATCH_BYTES: usize = 320;
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
const MAX_DYN_LEB128_BUF_BYTES: usize = 65_536;
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
const LEB128_MAX_ENCODED_BYTES: usize = 10;
const MAX_BIT_FIELD_WIDTH: i64 = 64;
const WORD_BYTES_U64: usize = 8;
const WORD_BYTES_U128: usize = 16;

/// Host callback signature for fuzzer-specific byte havoc (`havoc(bytes, seed, rounds, start_1based, end_1based, max_size, donors)`).
pub type HostHavocRangeFn = fn(&mut Vec<u8>, &mut u64, i64, i64, i64, usize, &[Vec<u8>]) -> bool;

/// Host callback signature for fuzzer-specific Huffman Kraft length repair (`kraft_lengths(lengths_in, max_bits, out)`).
pub type HostKraftLengthsFn = fn(&[u8], i64, &mut Vec<u8>);

static HOST_HAVOC_HOOK: AtomicPtr<()> = AtomicPtr::new(core::ptr::null_mut());
static HOST_KRAFT_HOOK: AtomicPtr<()> = AtomicPtr::new(core::ptr::null_mut());

/// Register host fuzzer extension hooks (`havoc` and `kraft_lengths`) for `boajit` / `luafl` host intrinsics.
pub fn register_host_fuzzer_hooks(havoc_fn: HostHavocRangeFn, kraft_fn: HostKraftLengthsFn) {
    HOST_HAVOC_HOOK.store(havoc_fn as *mut (), Ordering::Release);
    HOST_KRAFT_HOOK.store(kraft_fn as *mut (), Ordering::Release);
}

/// Invoke the registered host `havoc` hook if present; returns `false` if no host hook is registered.
#[inline]
pub fn dispatch_host_havoc_range(
    bytes: &mut Vec<u8>,
    seed: &mut u64,
    rounds: i64,
    start_1based: i64,
    end_1based: i64,
    max_size: usize,
    donors: &[Vec<u8>],
) -> bool {
    let ptr = HOST_HAVOC_HOOK.load(Ordering::Acquire);
    if ptr.is_null() {
        return false;
    }
    // SAFETY: Non-null `HOST_HAVOC_HOOK` was stored from a valid `HostHavocRangeFn` in `register_host_fuzzer_hooks`.
    let f: HostHavocRangeFn = unsafe { core::mem::transmute::<*mut (), HostHavocRangeFn>(ptr) };
    f(bytes, seed, rounds, start_1based, end_1based, max_size, donors)
}

/// Invoke the registered host `kraft_lengths` hook if present; copies `lengths_in` unchanged if no hook is registered.
#[inline]
pub fn dispatch_host_kraft_lengths(lengths_in: &[u8], max_bits_raw: i64, out: &mut Vec<u8>) {
    let ptr = HOST_KRAFT_HOOK.load(Ordering::Acquire);
    if ptr.is_null() {
        out.clear();
        out.extend_from_slice(lengths_in);
        return;
    }
    // SAFETY: Non-null `HOST_KRAFT_HOOK` was stored from a valid `HostKraftLengthsFn` in `register_host_fuzzer_hooks`.
    let f: HostKraftLengthsFn = unsafe { core::mem::transmute::<*mut (), HostKraftLengthsFn>(ptr) };
    f(lengths_in, max_bits_raw, out);
}

/// Reloc-free `extern "C"` helper: evaluate `boajit.havoc` / `luafl.havoc(src, rounds, start_1based, end_1based)`
/// into `host.dyn_bytes[dst_slot]`.
///
/// `packed_slots_and_rounds` encodes `(rounds_u32 << 32) | ((src_slot_plus_1 & 0xFFFF) << 16) | (dst_slot & 0xFFFF)`.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) extern "C" fn jit_host_dyn_havoc_range(
    ctx_ptr: *mut super::JitMutatorContext,
    packed_slots_and_rounds: u64,
    start_1based: i64,
    end_1based: i64,
) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` and `HostBufferContext` for this call.
    let Some((ctx, host)) = (unsafe { super::host_helpers::ctx_and_host_mut(ctx_ptr) }) else {
        return;
    };
    let dst_slot = (packed_slots_and_rounds & 0xFFFF) as usize;
    let src_plus_1 = ((packed_slots_and_rounds >> 16) & 0xFFFF) as usize;
    let rounds = ((packed_slots_and_rounds >> 32) as i32).max(1) as i64;
    if dst_slot >= host.dyn_bytes.len() {
        return;
    }
    let mut working = core::mem::take(&mut host.dyn_bytes[dst_slot]);
    if src_plus_1 == 0 {
        working.clear();
        // SAFETY: `ctx.buf_ptr[..ctx.buf_len]` references the live caller input buffer for this call.
        let src = unsafe {
            super::host_helpers::resolve_ctx_buf_slice(ctx.buf_ptr.cast_const(), ctx.buf_len)
        };
        working.extend_from_slice(src);
    } else if src_plus_1 - 1 != dst_slot {
        working.clear();
        if let Some(s) = host.dyn_bytes.get(src_plus_1 - 1) {
            working.extend_from_slice(s);
        }
    }
    dispatch_host_havoc_range(
        &mut working,
        &mut ctx.seed,
        rounds,
        start_1based,
        end_1based,
        ctx.max_size,
        host.donors,
    );
    host.dyn_bytes[dst_slot] = working;
}

/// Reloc-free `extern "C"` helper: evaluate `boajit.kraft_lengths` / `luafl.kraft_lengths(src, max_bits)` into `host.dyn_bytes[dst_slot]`.
///
/// `packed_slots` encodes `((src_slot_plus_1 as u64) << 32) | (dst_slot as u64)`.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) extern "C" fn jit_host_dyn_kraft_lengths(
    ctx_ptr: *mut super::JitMutatorContext,
    packed_slots: u64,
    max_bits: i64,
) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` and `HostBufferContext` for this call.
    let Some((ctx, host)) = (unsafe { super::host_helpers::ctx_and_host_mut(ctx_ptr) }) else {
        return;
    };
    let dst_slot = (packed_slots & 0xFFFF_FFFF) as usize;
    let src_plus_1 = (packed_slots >> 32) as usize;
    if dst_slot >= host.dyn_bytes.len() {
        return;
    }
    let mut out = core::mem::take(&mut host.dyn_bytes[dst_slot]);
    if src_plus_1 == 0 {
        // SAFETY: `ctx.buf_ptr[..ctx.buf_len]` references the live caller input buffer for this call.
        let src = unsafe {
            super::host_helpers::resolve_ctx_buf_slice(ctx.buf_ptr.cast_const(), ctx.buf_len)
        };
        dispatch_host_kraft_lengths(src, max_bits, &mut out);
    } else if src_plus_1 - 1 == dst_slot {
        let mut scratch = [0u8; MAX_STACK_KRAFT_SCRATCH_BYTES];
        if out.len() <= scratch.len() {
            let copy_len = out.len();
            scratch[..copy_len].copy_from_slice(&out);
            dispatch_host_kraft_lengths(&scratch[..copy_len], max_bits, &mut out);
        } else {
            let copy_vec = out.clone();
            dispatch_host_kraft_lengths(&copy_vec, max_bits, &mut out);
        }
    } else {
        let src_slice = host.dyn_bytes.get(src_plus_1 - 1).map_or(&[][..], Vec::as_slice);
        dispatch_host_kraft_lengths(src_slice, max_bits, &mut out);
    }
    host.dyn_bytes[dst_slot] = out;
}

/// Reloc-free `extern "C"` helper: store `host.dyn_bytes[src_slot]` (or `host.buf` if `src_slot == u64::MAX`)
/// into `testcase_state` or `cross_call_state` under constant key `key_const_idx`.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) extern "C" fn jit_host_state_set_bytes(
    ctx_ptr: *mut super::JitMutatorContext,
    packed_op_key: u64,
    src_slot: u64,
) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` and `HostBufferContext` for this call.
    let Some((ctx, host)) = (unsafe { super::host_helpers::ctx_and_host_mut(ctx_ptr) }) else {
        return;
    };
    let op = (packed_op_key >> 32) as u8;
    let key_idx = (packed_op_key & 0xFFFF_FFFF) as usize;
    let Some(key_bytes) = host.constants.get(key_idx) else {
        return;
    };
    let src_slice: &[u8] = if src_slot == u64::MAX {
        // SAFETY: `ctx.buf_ptr[..ctx.buf_len]` references the live caller input buffer for this call.
        unsafe { super::host_helpers::resolve_ctx_buf_slice(ctx.buf_ptr.cast_const(), ctx.buf_len) }
    } else if let Some(s) = host.dyn_bytes.get(src_slot as usize) {
        s.as_slice()
    } else {
        &[]
    };
    let is_tc = op == super::state_store::STATE_OP_TC_SET;
    let state_opt = if is_tc {
        host.testcase_state.as_deref_mut()
    } else {
        host.cross_call_state.as_deref_mut()
    };
    if let Some(state_map) = state_opt {
        state_map.set_bytes_slice(key_bytes, src_slice);
    }
}

/// Reloc-free `extern "C"` helper: load byte string at `key_const_idx` from `testcase_state`
/// or `cross_call_state` into `host.dyn_bytes[dst_slot]`, falling back to `default_slot` when absent.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) extern "C" fn jit_host_state_get_bytes(
    ctx_ptr: *mut super::JitMutatorContext,
    packed_op_key: u64,
    packed_dst_def: u64,
) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` and `HostBufferContext` for this call.
    let Some((_, host)) = (unsafe { super::host_helpers::ctx_and_host_mut(ctx_ptr) }) else {
        return;
    };
    let op = (packed_op_key >> 32) as u8;
    let key_idx = (packed_op_key & 0xFFFF_FFFF) as usize;
    let dst_slot = (packed_dst_def >> 32) as usize;
    let def_plus_1 = (packed_dst_def & 0xFFFF_FFFF) as usize;
    let is_tc = op == super::state_store::STATE_OP_TC_GET;
    let matched = if let Some(key_bytes) = host.constants.get(key_idx) {
        let state_map_opt =
            if is_tc { host.testcase_state.as_deref() } else { host.cross_call_state.as_deref() };
        match state_map_opt.and_then(|m| m.get(key_bytes)) {
            Some(super::JitPersistentVal::Bytes(b)) => {
                if let Some(dst) = host.dyn_bytes.get_mut(dst_slot) {
                    dst.clear();
                    dst.extend_from_slice(b);
                }
                true
            }
            Some(super::JitPersistentVal::Int(i)) => {
                let val = *i;
                if let Some(dst) = host.dyn_bytes.get_mut(dst_slot) {
                    dst.clear();
                    super::general::runtime::format_i64_into(val, dst);
                }
                true
            }
            _ => false,
        }
    } else {
        false
    };
    if matched {
        return;
    }
    if def_plus_1 > 0 && def_plus_1 - 1 != dst_slot {
        if let Some((dst, src)) =
            super::host_helpers::get_dst_and_src_dyn(host.dyn_bytes, dst_slot, def_plus_1 - 1)
        {
            dst.clear();
            dst.extend_from_slice(src);
        }
    } else if def_plus_1 == 0 {
        if let Some(dst) = host.dyn_bytes.get_mut(dst_slot) {
            dst.clear();
        }
    }
}

/// Read `1..=64` bits LSB-first starting at 0-based `bit_offset` in `bytes` in O(1) word operations.
#[must_use]
pub fn lua_bit_read(bytes: &[u8], bit_offset: i64, bit_width: i64) -> i64 {
    let width = bit_width.clamp(0, MAX_BIT_FIELD_WIDTH) as usize;
    let total_bits = bytes.len().saturating_mul(8);
    let Some(start_bit) = crate::lua::seq_index::LuaSeqIndex::from_0based(bit_offset)
        .map(|s| s.zero_based())
        .filter(|&b| b < total_bits)
    else {
        return 0;
    };
    if width == 0 {
        return 0;
    }
    let avail_width = width.min(total_bits - start_bit);
    let (byte_idx, bit_in_byte) = (start_bit >> 3, start_bit & 7);
    let mask = if avail_width == 64 { u64::MAX } else { (1u64 << avail_width) - 1 };
    if byte_idx + WORD_BYTES_U64 <= bytes.len() && bit_in_byte + avail_width <= 64 {
        let mut raw = [0u8; WORD_BYTES_U64];
        raw.copy_from_slice(&bytes[byte_idx..byte_idx + WORD_BYTES_U64]);
        return ((u64::from_le_bytes(raw) >> bit_in_byte) & mask) as i64;
    }
    let span_bytes = (bit_in_byte + avail_width).div_ceil(8);
    let mut buf16 = [0u8; WORD_BYTES_U128];
    buf16[..span_bytes].copy_from_slice(&bytes[byte_idx..byte_idx + span_bytes]);
    (((u128::from_le_bytes(buf16) >> bit_in_byte) as u64) & mask) as i64
}

/// Patch `1..=64` bits LSB-first starting at 0-based `bit_offset` in `bytes` with `val` in O(1) word operations.
pub fn lua_bit_patch_slice(bytes: &mut [u8], bit_offset: i64, bit_width: i64, val: i64) -> bool {
    let width = bit_width.clamp(0, MAX_BIT_FIELD_WIDTH) as usize;
    let total_bits = bytes.len().saturating_mul(8);
    let Some(start_bit) = crate::lua::seq_index::LuaSeqIndex::from_0based(bit_offset)
        .map(|s| s.zero_based())
        .filter(|&b| b < total_bits)
    else {
        return false;
    };
    if width == 0 {
        return false;
    }
    let avail_width = width.min(total_bits - start_bit);
    let (byte_idx, bit_in_byte) = (start_bit >> 3, start_bit & 7);
    if byte_idx + WORD_BYTES_U64 <= bytes.len() && bit_in_byte + avail_width <= 64 {
        let mut raw = [0u8; WORD_BYTES_U64];
        raw.copy_from_slice(&bytes[byte_idx..byte_idx + WORD_BYTES_U64]);
        let old_word = u64::from_le_bytes(raw);
        let base_mask = if avail_width == 64 { u64::MAX } else { (1u64 << avail_width) - 1 };
        let field_mask = base_mask << bit_in_byte;
        let new_word = (old_word & !field_mask) | (((val as u64) << bit_in_byte) & field_mask);
        if new_word == old_word {
            return false;
        }
        bytes[byte_idx..byte_idx + WORD_BYTES_U64].copy_from_slice(&new_word.to_le_bytes());
        return true;
    }
    let span_bytes = (bit_in_byte + avail_width).div_ceil(8);
    let mut buf16 = [0u8; WORD_BYTES_U128];
    buf16[..span_bytes].copy_from_slice(&bytes[byte_idx..byte_idx + span_bytes]);
    let old_word = u128::from_le_bytes(buf16);
    let field_mask = ((1u128 << avail_width) - 1) << bit_in_byte;
    let new_word =
        (old_word & !field_mask) | ((((val as u64) as u128) << bit_in_byte) & field_mask);
    if new_word == old_word {
        return false;
    }
    bytes[byte_idx..byte_idx + span_bytes].copy_from_slice(&new_word.to_le_bytes()[..span_bytes]);
    true
}

/// Reloc-free `extern "C"` leaf helper: patch `bit_width` bits at `bit_offset` in `buf_ptr[..buf_len]`
/// in-place, returning `1` if any byte changed and `0` otherwise.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) extern "C" fn jit_host_bit_patch_buf(
    buf_ptr: *mut u8,
    buf_len: usize,
    bit_offset: i64,
    bit_width: i64,
    val: i64,
) -> i64 {
    if buf_ptr.is_null() || buf_len == 0 {
        return 0;
    }
    // SAFETY: `buf_ptr` is non-null and points to `buf_len` mutable bytes in the caller's testcase buffer.
    let slice = unsafe { core::slice::from_raw_parts_mut(buf_ptr, buf_len) };
    i64::from(lua_bit_patch_slice(slice, bit_offset, bit_width, val))
}

/// Reloc-free `extern "C"` helper: append unsigned LEB128 encoding of `val` into `host.dyn_bytes[slot]`.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) extern "C" fn jit_host_dyn_append_leb128(
    ctx_ptr: *mut super::JitMutatorContext,
    slot: u64,
    val: i64,
) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` and `HostBufferContext` for this call.
    let Some((_, host)) = (unsafe { super::host_helpers::ctx_and_host_mut(ctx_ptr) }) else {
        return;
    };
    if let Some(dst) = host.dyn_bytes.get_mut(slot as usize) {
        if dst.len() + LEB128_MAX_ENCODED_BYTES <= MAX_DYN_LEB128_BUF_BYTES {
            lua_pack_leb128_into(val, dst);
        }
    }
}

/// Encode `val as u64` as unsigned LEB128 (1..=10 bytes) and append to `out`.
pub fn lua_pack_leb128_into(val: i64, out: &mut Vec<u8>) {
    let mut u = val as u64;
    loop {
        let mut byte = (u & 0x7f) as u8;
        u >>= 7;
        if u != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if u == 0 {
            break;
        }
    }
}

/// Decode an unsigned LEB128 integer at 1-based `offset_1based` in `bytes`.
/// Returns `(decoded_value, next_offset_1based)`.
#[must_use]
pub fn lua_u64_leb128(bytes: &[u8], offset_1based: i64) -> (i64, i64) {
    let eff_off = if offset_1based < 0 {
        (bytes.len() as i64).saturating_add(offset_1based).saturating_add(1).max(1)
    } else {
        offset_1based.max(1)
    };
    let Some(start0) = crate::lua::seq_index::LuaSeqIndex::from_1based(eff_off)
        .map(|s| s.zero_based())
        .filter(|&s| s < bytes.len())
    else {
        return (0, eff_off);
    };
    let mut result: u64 = 0;
    let mut shift: u32 = 0;
    let mut idx = start0;
    while idx < bytes.len() && shift < 64 {
        let b = bytes[idx];
        idx += 1;
        result |= u64::from(b & 0x7f) << shift;
        if (b & 0x80) == 0 {
            break;
        }
        shift += 7;
    }
    (result as i64, (idx + 1) as i64)
}
