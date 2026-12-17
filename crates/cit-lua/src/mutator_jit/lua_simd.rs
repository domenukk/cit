//! Architecture-dispatched SIMD (`x86_64` AVX2, `aarch64` NEON) and portable 64-bit SWAR
//! byte scanning and Adler-32 helpers for [`super::lua_pattern`] and [`super::lua_pattern_ext`].

#[cfg(any(target_arch = "x86_64", all(target_arch = "aarch64", target_feature = "neon")))]
use core::ops::ControlFlow;

use super::lua_pattern::AsciiCharSet;

pub(crate) const MOD_ADLER: u32 = 65_521;
const ADLER_NMAX: usize = 5_552;
const ADLER_SCALAR_BLOCK: usize = 16;
const ADLER_WEIGHTS_16: [u32; ADLER_SCALAR_BLOCK] =
    [16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1];
const SWAR_CHUNK_BYTES: usize = core::mem::size_of::<u64>();
#[cfg(any(test, target_endian = "little"))]
const SWAR_LO_BITS: u64 = 0x0101_0101_0101_0101;
#[cfg(any(test, target_endian = "big"))]
const SWAR_LOW7_BITS: u64 = 0x7F7F_7F7F_7F7F_7F7F;
const SWAR_HI_BITS: u64 = 0x8080_8080_8080_8080;
#[cfg(target_arch = "x86_64")]
const AVX2_CHUNK_BYTES: usize = 32;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
const NEON_CHUNK_BYTES: usize = 16;

#[inline]
const fn swar_splat(b: u8) -> u64 {
    u64::from_ne_bytes([b; SWAR_CHUNK_BYTES])
}

#[cfg(any(test, target_endian = "little"))]
#[inline]
const fn swar_has_zero_le(x: u64) -> u64 {
    x.wrapping_sub(SWAR_LO_BITS) & !x & SWAR_HI_BITS
}

#[cfg(any(test, target_endian = "big"))]
#[inline]
const fn swar_has_zero_be(x: u64) -> u64 {
    !(((x & SWAR_LOW7_BITS).wrapping_add(SWAR_LOW7_BITS)) | x) & SWAR_HI_BITS
}

#[inline]
const fn swar_eq_mask(word: u64, splatted: u64) -> u64 {
    let x = word ^ splatted;
    #[cfg(target_endian = "little")]
    {
        swar_has_zero_le(x)
    }
    #[cfg(target_endian = "big")]
    {
        swar_has_zero_be(x)
    }
}

#[inline]
const fn swar_first_match_lane(mask: u64) -> usize {
    #[cfg(target_endian = "little")]
    {
        (mask.trailing_zeros() / 8) as usize
    }
    #[cfg(target_endian = "big")]
    {
        (mask.leading_zeros() / 8) as usize
    }
}

/// Portable, endian-independent 64-bit SWAR scanner advancing `i` to the next `open_b`, `close_b`,
/// or quote (`'`/`"` when `skip_quotes`), or `haystack.len()`.
#[inline]
pub(crate) fn advance_to_balanced_special_swar(
    haystack: &[u8],
    mut i: usize,
    open_b: u8,
    close_b: u8,
    skip_quotes: bool,
) -> usize {
    let v_open = swar_splat(open_b);
    let v_close = swar_splat(close_b);
    let v_sq = swar_splat(b'\'');
    let v_dq = swar_splat(b'"');
    if let Some(rest) = haystack.get(i..) {
        let (chunks, _) = rest.as_chunks::<SWAR_CHUNK_BYTES>();
        for &chunk in chunks {
            let word = u64::from_ne_bytes(chunk);
            let mut mask = swar_eq_mask(word, v_open) | swar_eq_mask(word, v_close);
            if skip_quotes {
                mask |= swar_eq_mask(word, v_sq) | swar_eq_mask(word, v_dq);
            }
            if mask != 0 {
                return i + swar_first_match_lane(mask);
            }
            i += SWAR_CHUNK_BYTES;
        }
    }
    while i < haystack.len() {
        let b = haystack[i];
        if b == open_b || b == close_b || (skip_quotes && (b == b'\'' || b == b'"')) {
            return i;
        }
        i += 1;
    }
    i
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn advance_to_balanced_special_avx2(
    haystack: &[u8],
    mut i: usize,
    open_b: u8,
    close_b: u8,
    skip_quotes: bool,
) -> ControlFlow<usize, usize> {
    use core::arch::x86_64::*;
    let v_open = _mm256_set1_epi8(open_b as i8);
    let v_close = _mm256_set1_epi8(close_b as i8);
    let v_sq = _mm256_set1_epi8(b'\'' as i8);
    let v_dq = _mm256_set1_epi8(b'"' as i8);
    while i + AVX2_CHUNK_BYTES <= haystack.len() {
        // SAFETY: Loop guard ensures `i + 32 <= haystack.len()` for unaligned 256-bit load.
        let v = unsafe { _mm256_loadu_si256(haystack.as_ptr().add(i).cast()) };
        let mut hit = _mm256_or_si256(_mm256_cmpeq_epi8(v, v_open), _mm256_cmpeq_epi8(v, v_close));
        if skip_quotes {
            let q_hit = _mm256_or_si256(_mm256_cmpeq_epi8(v, v_sq), _mm256_cmpeq_epi8(v, v_dq));
            hit = _mm256_or_si256(hit, q_hit);
        }
        let mask = _mm256_movemask_epi8(hit) as u32;
        if mask != 0 {
            return ControlFlow::Break(i + mask.trailing_zeros() as usize);
        }
        i += AVX2_CHUNK_BYTES;
    }
    ControlFlow::Continue(i)
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
unsafe fn advance_to_balanced_special_neon(
    haystack: &[u8],
    mut i: usize,
    open_b: u8,
    close_b: u8,
    skip_quotes: bool,
) -> ControlFlow<usize, usize> {
    use core::arch::aarch64::*;
    // SAFETY: `target_feature = "neon"` is enabled and loop guard bounds `i + 16 <= haystack.len()`.
    unsafe {
        let v_open = vdupq_n_u8(open_b);
        let v_close = vdupq_n_u8(close_b);
        let v_sq = vdupq_n_u8(b'\'');
        let v_dq = vdupq_n_u8(b'"');
        while i + NEON_CHUNK_BYTES <= haystack.len() {
            let v = vld1q_u8(haystack.as_ptr().add(i));
            let mut hit = vorrq_u8(vceqq_u8(v, v_open), vceqq_u8(v, v_close));
            if skip_quotes {
                hit = vorrq_u8(hit, vorrq_u8(vceqq_u8(v, v_sq), vceqq_u8(v, v_dq)));
            }
            if vmaxvq_u8(hit) != 0 {
                let mut lanes = [0u8; 16];
                vst1q_u8(lanes.as_mut_ptr(), hit);
                let bits = u128::from_le_bytes(lanes);
                return ControlFlow::Break(i + (bits.trailing_zeros() / 8) as usize);
            }
            i += NEON_CHUNK_BYTES;
        }
    }
    ControlFlow::Continue(i)
}

/// Advance `i` to the next `open_b`, `close_b`, or quote (`'`/`"` when `skip_quotes`), or `haystack.len()`.
#[inline]
pub(crate) fn advance_to_balanced_special_simd(
    haystack: &[u8],
    i: usize,
    open_b: u8,
    close_b: u8,
    skip_quotes: bool,
) -> usize {
    #[cfg(target_arch = "x86_64")]
    let i = if i + AVX2_CHUNK_BYTES <= haystack.len() && std::is_x86_feature_detected!("avx2") {
        // SAFETY: Runtime check verified AVX2 support on this CPU.
        match unsafe { advance_to_balanced_special_avx2(haystack, i, open_b, close_b, skip_quotes) }
        {
            ControlFlow::Break(found) => return found,
            ControlFlow::Continue(next) => next,
        }
    } else {
        i
    };
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    let i = if i + NEON_CHUNK_BYTES <= haystack.len() {
        // SAFETY: Target has NEON enabled at compile time.
        match unsafe { advance_to_balanced_special_neon(haystack, i, open_b, close_b, skip_quotes) }
        {
            ControlFlow::Break(found) => return found,
            ControlFlow::Continue(next) => next,
        }
    } else {
        i
    };
    advance_to_balanced_special_swar(haystack, i, open_b, close_b, skip_quotes)
}

/// Portable, endian-independent 64-bit SWAR scanner advancing `i` to the next `sep_b`, `()`,
/// `[]`, `{}`, `'`, or `"`, or `haystack.len()`.
#[inline]
pub(crate) fn advance_to_top_level_special_swar(haystack: &[u8], mut i: usize, sep_b: u8) -> usize {
    let v_sep = swar_splat(sep_b);
    let (v_lp, v_rp) = (swar_splat(b'('), swar_splat(b')'));
    let (v_lb, v_rb) = (swar_splat(b'['), swar_splat(b']'));
    let (v_lbr, v_rbr) = (swar_splat(b'{'), swar_splat(b'}'));
    let (v_sq, v_dq) = (swar_splat(b'\''), swar_splat(b'"'));
    if let Some(rest) = haystack.get(i..) {
        let (chunks, _) = rest.as_chunks::<SWAR_CHUNK_BYTES>();
        for &chunk in chunks {
            let word = u64::from_ne_bytes(chunk);
            let mask = swar_eq_mask(word, v_sep)
                | swar_eq_mask(word, v_lp)
                | swar_eq_mask(word, v_rp)
                | swar_eq_mask(word, v_lb)
                | swar_eq_mask(word, v_rb)
                | swar_eq_mask(word, v_lbr)
                | swar_eq_mask(word, v_rbr)
                | swar_eq_mask(word, v_sq)
                | swar_eq_mask(word, v_dq);
            if mask != 0 {
                return i + swar_first_match_lane(mask);
            }
            i += SWAR_CHUNK_BYTES;
        }
    }
    while i < haystack.len() {
        let b = haystack[i];
        if b == sep_b || matches!(b, b'(' | b')' | b'[' | b']' | b'{' | b'}' | b'\'' | b'"') {
            return i;
        }
        i += 1;
    }
    i
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn advance_to_top_level_special_avx2(
    haystack: &[u8],
    mut i: usize,
    sep_b: u8,
) -> ControlFlow<usize, usize> {
    use core::arch::x86_64::*;
    let v_sep = _mm256_set1_epi8(sep_b as i8);
    let v_lp = _mm256_set1_epi8(b'(' as i8);
    let v_rp = _mm256_set1_epi8(b')' as i8);
    let v_lb = _mm256_set1_epi8(b'[' as i8);
    let v_rb = _mm256_set1_epi8(b']' as i8);
    let v_lbr = _mm256_set1_epi8(b'{' as i8);
    let v_rbr = _mm256_set1_epi8(b'}' as i8);
    let v_sq = _mm256_set1_epi8(b'\'' as i8);
    let v_dq = _mm256_set1_epi8(b'"' as i8);
    while i + AVX2_CHUNK_BYTES <= haystack.len() {
        // SAFETY: Loop guard ensures `i + 32 <= haystack.len()` for unaligned 256-bit load.
        let v = unsafe { _mm256_loadu_si256(haystack.as_ptr().add(i).cast()) };
        let m_paren = _mm256_or_si256(_mm256_cmpeq_epi8(v, v_lp), _mm256_cmpeq_epi8(v, v_rp));
        let m_brack = _mm256_or_si256(_mm256_cmpeq_epi8(v, v_lb), _mm256_cmpeq_epi8(v, v_rb));
        let m_brace = _mm256_or_si256(_mm256_cmpeq_epi8(v, v_lbr), _mm256_cmpeq_epi8(v, v_rbr));
        let m_quote = _mm256_or_si256(_mm256_cmpeq_epi8(v, v_sq), _mm256_cmpeq_epi8(v, v_dq));
        let hit = _mm256_or_si256(
            _mm256_or_si256(m_paren, m_brack),
            _mm256_or_si256(_mm256_or_si256(m_brace, m_quote), _mm256_cmpeq_epi8(v, v_sep)),
        );
        let mask = _mm256_movemask_epi8(hit) as u32;
        if mask != 0 {
            return ControlFlow::Break(i + mask.trailing_zeros() as usize);
        }
        i += AVX2_CHUNK_BYTES;
    }
    ControlFlow::Continue(i)
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
unsafe fn advance_to_top_level_special_neon(
    haystack: &[u8],
    mut i: usize,
    sep_b: u8,
) -> ControlFlow<usize, usize> {
    use core::arch::aarch64::*;
    // SAFETY: `target_feature = "neon"` is enabled and loop guard bounds `i + 16 <= haystack.len()`.
    unsafe {
        let v_sep = vdupq_n_u8(sep_b);
        let (v_lp, v_rp) = (vdupq_n_u8(b'('), vdupq_n_u8(b')'));
        let (v_lb, v_rb) = (vdupq_n_u8(b'['), vdupq_n_u8(b']'));
        let (v_lbr, v_rbr) = (vdupq_n_u8(b'{'), vdupq_n_u8(b'}'));
        let (v_sq, v_dq) = (vdupq_n_u8(b'\''), vdupq_n_u8(b'"'));
        while i + NEON_CHUNK_BYTES <= haystack.len() {
            let v = vld1q_u8(haystack.as_ptr().add(i));
            let m_paren = vorrq_u8(vceqq_u8(v, v_lp), vceqq_u8(v, v_rp));
            let m_brack = vorrq_u8(vceqq_u8(v, v_lb), vceqq_u8(v, v_rb));
            let m_brace = vorrq_u8(vceqq_u8(v, v_lbr), vceqq_u8(v, v_rbr));
            let m_quote = vorrq_u8(vceqq_u8(v, v_sq), vceqq_u8(v, v_dq));
            let hit = vorrq_u8(
                vorrq_u8(m_paren, m_brack),
                vorrq_u8(vorrq_u8(m_brace, m_quote), vceqq_u8(v, v_sep)),
            );
            if vmaxvq_u8(hit) != 0 {
                let mut lanes = [0u8; 16];
                vst1q_u8(lanes.as_mut_ptr(), hit);
                let bits = u128::from_le_bytes(lanes);
                return ControlFlow::Break(i + (bits.trailing_zeros() / 8) as usize);
            }
            i += NEON_CHUNK_BYTES;
        }
    }
    ControlFlow::Continue(i)
}

/// Advance `i` to the next `sep_b`, `()`, `[]`, `{}`, `'`, or `"`, or `haystack.len()`.
#[inline]
pub(crate) fn advance_to_top_level_special_simd(haystack: &[u8], i: usize, sep_b: u8) -> usize {
    #[cfg(target_arch = "x86_64")]
    let i = if i + AVX2_CHUNK_BYTES <= haystack.len() && std::is_x86_feature_detected!("avx2") {
        // SAFETY: Runtime check verified AVX2 support on this CPU.
        match unsafe { advance_to_top_level_special_avx2(haystack, i, sep_b) } {
            ControlFlow::Break(found) => return found,
            ControlFlow::Continue(next) => next,
        }
    } else {
        i
    };
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    let i = if i + NEON_CHUNK_BYTES <= haystack.len() {
        // SAFETY: Target has NEON enabled at compile time.
        match unsafe { advance_to_top_level_special_neon(haystack, i, sep_b) } {
            ControlFlow::Break(found) => return found,
            ControlFlow::Continue(next) => next,
        }
    } else {
        i
    };
    advance_to_top_level_special_swar(haystack, i, sep_b)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn adler32_chunk_avx2(chunk: &[u8], s1: &mut u32, s2: &mut u32) {
    use core::arch::x86_64::*;
    let blocks = chunk.len() / AVX2_CHUNK_BYTES;
    if blocks > 0 {
        let zero = _mm256_setzero_si256();
        let ones_16 = _mm256_set1_epi16(1);
        let weights = _mm256_setr_epi8(
            32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11,
            10, 9, 8, 7, 6, 5, 4, 3, 2, 1,
        );
        let mut v_sad = _mm256_setzero_si256();
        let mut v_s1_prefix = _mm256_setzero_si256();
        let mut v_s2 = _mm256_setzero_si256();
        let base_ptr = chunk.as_ptr();
        for b_idx in 0..blocks {
            // SAFETY: `b_idx < chunk.len() / 32`, so `b_idx * 32 + 32 <= chunk.len()`.
            let v = unsafe { _mm256_loadu_si256(base_ptr.add(b_idx * AVX2_CHUNK_BYTES).cast()) };
            v_s1_prefix = _mm256_add_epi32(v_s1_prefix, v_sad);
            let sad = _mm256_sad_epu8(v, zero);
            v_sad = _mm256_add_epi32(v_sad, sad);
            let weighted = _mm256_madd_epi16(_mm256_maddubs_epi16(v, weights), ones_16);
            v_s2 = _mm256_add_epi32(v_s2, weighted);
        }
        // SAFETY: `__m256i` is a 32-byte POD vector bit-compatible with `[u64; 4]`.
        let sad_lanes: [u64; 4] = unsafe { core::mem::transmute(v_sad) };
        // SAFETY: `__m256i` is a 32-byte POD vector bit-compatible with `[u64; 4]`.
        let prefix_lanes: [u64; 4] = unsafe { core::mem::transmute(v_s1_prefix) };
        // SAFETY: `__m256i` is a 32-byte POD vector bit-compatible with `[u32; 8]`.
        let s2_lanes: [u32; 8] = unsafe { core::mem::transmute(v_s2) };
        let sum_bytes = (sad_lanes[0] + sad_lanes[1] + sad_lanes[2] + sad_lanes[3]) as u32;
        let sum_prefix =
            (prefix_lanes[0] + prefix_lanes[1] + prefix_lanes[2] + prefix_lanes[3]) as u32;
        let sum_weighted = s2_lanes.iter().copied().fold(0u32, u32::wrapping_add);
        *s2 = s2
            .wrapping_add((blocks as u32) * (AVX2_CHUNK_BYTES as u32) * (*s1))
            .wrapping_add(sum_prefix * (AVX2_CHUNK_BYTES as u32))
            .wrapping_add(sum_weighted);
        *s1 = s1.wrapping_add(sum_bytes);
    }
    for &b in &chunk[blocks * AVX2_CHUNK_BYTES..] {
        *s1 += u32::from(b);
        *s2 += *s1;
    }
    *s1 %= MOD_ADLER;
    *s2 %= MOD_ADLER;
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
unsafe fn adler32_chunk_neon(chunk: &[u8], s1: &mut u32, s2: &mut u32) {
    use core::arch::aarch64::*;
    let blocks = chunk.len() / NEON_CHUNK_BYTES;
    if blocks > 0 {
        // SAFETY: `target_feature = "neon"` is enabled and `b_idx * 16 + 16 <= chunk.len()`.
        unsafe {
            let weights: [u8; 16] = [16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1];
            let w_vec = vld1q_u8(weights.as_ptr());
            let mut v_sum = vdupq_n_u32(0);
            let mut v_prefix = vdupq_n_u32(0);
            let mut v_weighted = vdupq_n_u32(0);
            let base_ptr = chunk.as_ptr();
            for b_idx in 0..blocks {
                let v = vld1q_u8(base_ptr.add(b_idx * NEON_CHUNK_BYTES));
                v_prefix = vaddq_u32(v_prefix, v_sum);
                v_sum = vpadalq_u16(v_sum, vpaddlq_u8(v));
                let prod_lo = vmull_u8(vget_low_u8(v), vget_low_u8(w_vec));
                let prod_hi = vmull_high_u8(v, w_vec);
                v_weighted = vpadalq_u16(v_weighted, prod_lo);
                v_weighted = vpadalq_u16(v_weighted, prod_hi);
            }
            let sum_bytes = vaddvq_u32(v_sum);
            let sum_prefix = vaddvq_u32(v_prefix);
            let sum_weighted = vaddvq_u32(v_weighted);
            *s2 = s2
                .wrapping_add((blocks as u32) * (NEON_CHUNK_BYTES as u32) * (*s1))
                .wrapping_add(sum_prefix * (NEON_CHUNK_BYTES as u32))
                .wrapping_add(sum_weighted);
            *s1 = s1.wrapping_add(sum_bytes);
        }
    }
    for &b in &chunk[blocks * NEON_CHUNK_BYTES..] {
        *s1 += u32::from(b);
        *s2 += *s1;
    }
    *s1 %= MOD_ADLER;
    *s2 %= MOD_ADLER;
}

/// Compute RFC 1950 Adler-32 over `bytes` using 16-byte unrolled blocks (`ADLER_NMAX = 5552`)
/// for clean auto-vectorization and scalar ILP on non-AVX2/non-NEON CPUs.
#[inline]
fn adler32_slice_scalar(bytes: &[u8]) -> i64 {
    let mut s1: u32 = 1;
    let mut s2: u32 = 0;
    for chunk in bytes.chunks(ADLER_NMAX) {
        let (blocks, tail) = chunk.as_chunks::<ADLER_SCALAR_BLOCK>();
        for block in blocks {
            let mut sum: u32 = 0;
            let mut weighted: u32 = 0;
            for group in 0..4 {
                let base = group * 4;
                let b0 = u32::from(block[base]);
                let b1 = u32::from(block[base + 1]);
                let b2 = u32::from(block[base + 2]);
                let b3 = u32::from(block[base + 3]);
                sum += b0 + b1 + b2 + b3;
                weighted += b0 * ADLER_WEIGHTS_16[base]
                    + b1 * ADLER_WEIGHTS_16[base + 1]
                    + b2 * ADLER_WEIGHTS_16[base + 2]
                    + b3 * ADLER_WEIGHTS_16[base + 3];
            }
            s2 += s1 * (ADLER_SCALAR_BLOCK as u32) + weighted;
            s1 += sum;
        }
        for &b in tail {
            s1 += u32::from(b);
            s2 += s1;
        }
        s1 %= MOD_ADLER;
        s2 %= MOD_ADLER;
    }
    i64::from((s2 << 16) | s1)
}

/// Compute RFC 1950 Adler-32 over `bytes`, using AVX2 (`x86_64`) or NEON (`aarch64`+`neon`) vector accumulation.
#[inline]
#[must_use]
pub(crate) fn adler32_slice_simd(bytes: &[u8]) -> i64 {
    #[cfg(target_arch = "x86_64")]
    {
        if bytes.len() >= AVX2_CHUNK_BYTES && std::is_x86_feature_detected!("avx2") {
            let mut s1: u32 = 1;
            let mut s2: u32 = 0;
            for chunk in bytes.chunks(ADLER_NMAX) {
                // SAFETY: Runtime check verified AVX2 support on this CPU.
                unsafe { adler32_chunk_avx2(chunk, &mut s1, &mut s2) };
            }
            return i64::from((s2 << 16) | s1);
        }
        adler32_slice_scalar(bytes)
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if bytes.len() >= NEON_CHUNK_BYTES {
            let mut s1: u32 = 1;
            let mut s2: u32 = 0;
            for chunk in bytes.chunks(ADLER_NMAX) {
                // SAFETY: Target has NEON enabled at compile time.
                unsafe { adler32_chunk_neon(chunk, &mut s1, &mut s2) };
            }
            return i64::from((s2 << 16) | s1);
        }
        adler32_slice_scalar(bytes)
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_feature = "neon")
    )))]
    {
        adler32_slice_scalar(bytes)
    }
}

impl AsciiCharSet {
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn find_first_avx2(&self, bytes: &[u8]) -> Option<usize> {
        use core::arch::x86_64::*;
        // SAFETY: `self.lut_lo` is a 16-byte `[u8; 16]` array valid for unaligned 128-bit load.
        let lo_128 = unsafe { _mm_loadu_si128(self.lut_lo.as_ptr().cast()) };
        // SAFETY: `self.lut_hi` is a 16-byte `[u8; 16]` array valid for unaligned 128-bit load.
        let hi_128 = unsafe { _mm_loadu_si128(self.lut_hi.as_ptr().cast()) };
        let lut_lo = _mm256_broadcastsi128_si256(lo_128);
        let lut_hi = _mm256_broadcastsi128_si256(hi_128);
        let bit_lut = _mm256_setr_epi8(
            1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64,
            -128, 1, 2, 4, 8, 16, 32, 64, -128,
        );
        let low_mask = _mm256_set1_epi8(0x0F);
        let mut off = 0usize;
        while off + AVX2_CHUNK_BYTES <= bytes.len() {
            // SAFETY: Loop guard ensures `off + 32 <= bytes.len()` for unaligned 256-bit load.
            let v = unsafe { _mm256_loadu_si256(bytes.as_ptr().add(off).cast()) };
            let lo = _mm256_and_si256(v, low_mask);
            let hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), low_mask);
            let row = _mm256_blendv_epi8(
                _mm256_shuffle_epi8(lut_lo, lo),
                _mm256_shuffle_epi8(lut_hi, lo),
                v,
            );
            let bit = _mm256_shuffle_epi8(bit_lut, hi);
            let matched = _mm256_cmpeq_epi8(_mm256_and_si256(row, bit), bit);
            let mask = _mm256_movemask_epi8(matched) as u32;
            if mask != 0 {
                return Some(off + mask.trailing_zeros() as usize);
            }
            off += AVX2_CHUNK_BYTES;
        }
        bytes[off..].iter().position(|&b| self.contains(b)).map(|p| off + p)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn count_prefix_avx2(&self, bytes: &[u8]) -> usize {
        use core::arch::x86_64::*;
        // SAFETY: `self.lut_lo` is a 16-byte `[u8; 16]` array valid for unaligned 128-bit load.
        let lo_128 = unsafe { _mm_loadu_si128(self.lut_lo.as_ptr().cast()) };
        // SAFETY: `self.lut_hi` is a 16-byte `[u8; 16]` array valid for unaligned 128-bit load.
        let hi_128 = unsafe { _mm_loadu_si128(self.lut_hi.as_ptr().cast()) };
        let lut_lo = _mm256_broadcastsi128_si256(lo_128);
        let lut_hi = _mm256_broadcastsi128_si256(hi_128);
        let bit_lut = _mm256_setr_epi8(
            1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64,
            -128, 1, 2, 4, 8, 16, 32, 64, -128,
        );
        let low_mask = _mm256_set1_epi8(0x0F);
        let mut off = 0usize;
        while off + AVX2_CHUNK_BYTES <= bytes.len() {
            // SAFETY: Loop guard ensures `off + 32 <= bytes.len()` for unaligned 256-bit load.
            let v = unsafe { _mm256_loadu_si256(bytes.as_ptr().add(off).cast()) };
            let lo = _mm256_and_si256(v, low_mask);
            let hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), low_mask);
            let row = _mm256_blendv_epi8(
                _mm256_shuffle_epi8(lut_lo, lo),
                _mm256_shuffle_epi8(lut_hi, lo),
                v,
            );
            let bit = _mm256_shuffle_epi8(bit_lut, hi);
            let matched = _mm256_cmpeq_epi8(_mm256_and_si256(row, bit), bit);
            let mask = _mm256_movemask_epi8(matched) as u32;
            if mask != u32::MAX {
                return off + (!mask).trailing_zeros() as usize;
            }
            off += AVX2_CHUNK_BYTES;
        }
        off + bytes[off..].iter().take_while(|&&b| self.contains(b)).count()
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    unsafe fn find_first_neon(&self, bytes: &[u8]) -> Option<usize> {
        use core::arch::aarch64::*;
        let bit_arr: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        let mut off = 0usize;
        // SAFETY: `target_feature = "neon"` is enabled and loop guard bounds `off + 16 <= bytes.len()`.
        unsafe {
            let lut_lo = vld1q_u8(self.lut_lo.as_ptr());
            let lut_hi = vld1q_u8(self.lut_hi.as_ptr());
            let bit_lut = vld1q_u8(bit_arr.as_ptr());
            let low_mask = vdupq_n_u8(0x0F);
            let high_thresh = vdupq_n_u8(0x80);
            while off + NEON_CHUNK_BYTES <= bytes.len() {
                let v = vld1q_u8(bytes.as_ptr().add(off));
                let lo = vandq_u8(v, low_mask);
                let hi = vshrq_n_u8(v, 4);
                let row = vbslq_u8(
                    vcgeq_u8(v, high_thresh),
                    vqtbl1q_u8(lut_hi, lo),
                    vqtbl1q_u8(lut_lo, lo),
                );
                let matched = vtstq_u8(row, vqtbl1q_u8(bit_lut, hi));
                if vmaxvq_u8(matched) != 0 {
                    let mut lanes = [0u8; 16];
                    vst1q_u8(lanes.as_mut_ptr(), matched);
                    let bits = u128::from_le_bytes(lanes);
                    return Some(off + (bits.trailing_zeros() / 8) as usize);
                }
                off += NEON_CHUNK_BYTES;
            }
        }
        bytes[off..].iter().position(|&b| self.contains(b)).map(|p| off + p)
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    unsafe fn count_prefix_neon(&self, bytes: &[u8]) -> usize {
        use core::arch::aarch64::*;
        let bit_arr: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        let mut off = 0usize;
        // SAFETY: `target_feature = "neon"` is enabled and loop guard bounds `off + 16 <= bytes.len()`.
        unsafe {
            let lut_lo = vld1q_u8(self.lut_lo.as_ptr());
            let lut_hi = vld1q_u8(self.lut_hi.as_ptr());
            let bit_lut = vld1q_u8(bit_arr.as_ptr());
            let low_mask = vdupq_n_u8(0x0F);
            let high_thresh = vdupq_n_u8(0x80);
            while off + NEON_CHUNK_BYTES <= bytes.len() {
                let v = vld1q_u8(bytes.as_ptr().add(off));
                let lo = vandq_u8(v, low_mask);
                let hi = vshrq_n_u8(v, 4);
                let row = vbslq_u8(
                    vcgeq_u8(v, high_thresh),
                    vqtbl1q_u8(lut_hi, lo),
                    vqtbl1q_u8(lut_lo, lo),
                );
                let matched = vtstq_u8(row, vqtbl1q_u8(bit_lut, hi));
                if vminvq_u8(matched) != 0xFF {
                    let mut lanes = [0u8; 16];
                    vst1q_u8(lanes.as_mut_ptr(), matched);
                    let bits = u128::from_le_bytes(lanes);
                    return off + ((!bits).trailing_zeros() / 8) as usize;
                }
                off += NEON_CHUNK_BYTES;
            }
        }
        off + bytes[off..].iter().take_while(|&&b| self.contains(b)).count()
    }

    /// Find the first byte in `bytes` that belongs to this character set, using AVX2 (`x86_64`) or NEON (`aarch64`+`neon`).
    #[inline]
    pub(crate) fn find_first_in(&self, bytes: &[u8]) -> Option<usize> {
        #[cfg(target_arch = "x86_64")]
        {
            if bytes.len() >= AVX2_CHUNK_BYTES && std::is_x86_feature_detected!("avx2") {
                // SAFETY: Runtime check verified AVX2 support on this CPU.
                return unsafe { self.find_first_avx2(bytes) };
            }
            bytes.iter().position(|&b| self.contains(b))
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            if bytes.len() >= NEON_CHUNK_BYTES {
                // SAFETY: Target has NEON enabled at compile time.
                return unsafe { self.find_first_neon(bytes) };
            }
            bytes.iter().position(|&b| self.contains(b))
        }
        #[cfg(not(any(
            target_arch = "x86_64",
            all(target_arch = "aarch64", target_feature = "neon")
        )))]
        {
            bytes.iter().position(|&b| self.contains(b))
        }
    }

    /// Count leading bytes in `bytes` belonging to this character set, using AVX2 (`x86_64`) or NEON (`aarch64`+`neon`).
    #[inline]
    pub(crate) fn count_matching_prefix(&self, bytes: &[u8]) -> usize {
        #[cfg(target_arch = "x86_64")]
        {
            if bytes.len() >= AVX2_CHUNK_BYTES && std::is_x86_feature_detected!("avx2") {
                // SAFETY: Runtime check verified AVX2 support on this CPU.
                return unsafe { self.count_prefix_avx2(bytes) };
            }
            bytes.iter().take_while(|&&b| self.contains(b)).count()
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            if bytes.len() >= NEON_CHUNK_BYTES {
                // SAFETY: Target has NEON enabled at compile time.
                return unsafe { self.count_prefix_neon(bytes) };
            }
            bytes.iter().take_while(|&&b| self.contains(b)).count()
        }
        #[cfg(not(any(
            target_arch = "x86_64",
            all(target_arch = "aarch64", target_feature = "neon")
        )))]
        {
            bytes.iter().take_while(|&&b| self.contains(b)).count()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scalar_adler32(bytes: &[u8]) -> i64 {
        let mut s1: u32 = 1;
        let mut s2: u32 = 0;
        for &b in bytes {
            s1 = (s1 + u32::from(b)) % MOD_ADLER;
            s2 = (s2 + s1) % MOD_ADLER;
        }
        i64::from((s2 << 16) | s1)
    }

    fn ref_balanced_special(
        haystack: &[u8],
        mut i: usize,
        open_b: u8,
        close_b: u8,
        skip_quotes: bool,
    ) -> usize {
        while i < haystack.len() {
            let b = haystack[i];
            if b == open_b || b == close_b || (skip_quotes && (b == b'\'' || b == b'"')) {
                return i;
            }
            i += 1;
        }
        i
    }

    fn ref_top_level_special(haystack: &[u8], mut i: usize, sep_b: u8) -> usize {
        while i < haystack.len() {
            let b = haystack[i];
            if b == sep_b || matches!(b, b'(' | b')' | b'[' | b']' | b'{' | b'}' | b'\'' | b'"') {
                return i;
            }
            i += 1;
        }
        i
    }

    #[test]
    fn test_simd_scanners_and_adler32_parity_across_chunk_and_nmax_boundaries() {
        let mut payload = Vec::with_capacity(6000);
        for idx in 0..6000usize {
            payload.push(((idx.wrapping_mul(131).wrapping_add(17)) & 0xFF) as u8);
        }
        for len in [0, 1, 15, 16, 17, 31, 32, 33, 97, 5551, 5552, 5553, 6000] {
            let expected = scalar_adler32(&payload[..len]);
            assert_eq!(adler32_slice_simd(&payload[..len]), expected);
            assert_eq!(adler32_slice_scalar(&payload[..len]), expected);
        }
        let max_bytes = vec![0xFFu8; ADLER_NMAX * 2 + 17];
        for len in [ADLER_NMAX - 1, ADLER_NMAX, ADLER_NMAX + 1, ADLER_NMAX * 2 + 17] {
            let expected = scalar_adler32(&max_bytes[..len]);
            assert_eq!(adler32_slice_simd(&max_bytes[..len]), expected);
            assert_eq!(adler32_slice_scalar(&max_bytes[..len]), expected);
        }

        let mut cs_bits = [0u64; 4];
        cs_bits[0] = 0x03FF_0000_0000_0000; // '0'..'9'
        cs_bits[2] = 1u64 << 37; // byte 0xA5 (high bit >= 0x80)
        let cs = AsciiCharSet::from_bits(cs_bits);

        let mut text = vec![b'a'; 96];
        text[53] = 0xA5;
        assert_eq!(cs.find_first_in(&text), Some(53));
        text[29] = b'7';
        assert_eq!(cs.find_first_in(&text), Some(29));

        let mut digits = vec![b'9'; 75];
        digits[40] = 0xA5;
        digits.extend_from_slice(b"xyz");
        assert_eq!(cs.count_matching_prefix(&digits), 75);

        let mut bal = vec![b'x'; 80];
        bal[67] = b'"';
        bal[71] = b')';
        assert_eq!(advance_to_balanced_special_simd(&bal, 0, b'(', b')', true), 67);
        assert_eq!(advance_to_balanced_special_simd(&bal, 0, b'(', b')', false), 71);
        assert_eq!(advance_to_balanced_special_simd(&bal[..64], 0, b'(', b')', true), 64);
        assert_eq!(advance_to_balanced_special_simd(&bal[..15], 0, b'(', b')', true), 15);

        let mut top = vec![b'z'; 80];
        top[67] = b'{';
        top[73] = b',';
        assert_eq!(advance_to_top_level_special_simd(&top, 0, b','), 67);
        assert_eq!(advance_to_top_level_special_simd(&top, 68, b','), 73);
        assert_eq!(advance_to_top_level_special_simd(&top, 74, b','), 80);
    }

    #[test]
    fn test_swar_balanced_special_parity_across_lengths_and_delimiters() {
        let pairs =
            [(b'(', b')'), (b'[', b']'), (b'{', b'}'), (b'<', b'>'), (b'"', b'"'), (b'\\', b';')];
        for len in 0..=100usize {
            let base = vec![b'a'; len];
            for &(open_b, close_b) in &pairs {
                for skip_quotes in [false, true] {
                    let expected = ref_balanced_special(&base, 0, open_b, close_b, skip_quotes);
                    assert_eq!(
                        advance_to_balanced_special_swar(&base, 0, open_b, close_b, skip_quotes),
                        expected
                    );
                    assert_eq!(
                        advance_to_balanced_special_simd(&base, 0, open_b, close_b, skip_quotes),
                        expected
                    );
                    if len == 0 {
                        continue;
                    }
                    let targets = [open_b, close_b, b'\'', b'"', b'\\', open_b.wrapping_add(1)];
                    for (t_idx, &tok) in targets.iter().enumerate() {
                        let mut buf = base.clone();
                        let pos = (len * 3 + t_idx * 7) % len;
                        buf[pos] = tok;
                        if pos > 0 && (tok == b'\'' || tok == b'"') {
                            buf[pos - 1] = b'\\';
                        }
                        for start in [0, pos.saturating_sub(1), pos, len] {
                            let exp =
                                ref_balanced_special(&buf, start, open_b, close_b, skip_quotes);
                            assert_eq!(
                                advance_to_balanced_special_swar(
                                    &buf,
                                    start,
                                    open_b,
                                    close_b,
                                    skip_quotes
                                ),
                                exp,
                                "SWAR mismatch len={len} start={start} pos={pos} tok={tok:#x}"
                            );
                            assert_eq!(
                                advance_to_balanced_special_simd(
                                    &buf,
                                    start,
                                    open_b,
                                    close_b,
                                    skip_quotes
                                ),
                                exp,
                                "SIMD mismatch len={len} start={start} pos={pos} tok={tok:#x}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_swar_top_level_special_parity_across_lengths_and_delimiters() {
        let seps = [b',', b';', b':', b'\\', 0xFF];
        let specials = *b"()[]{}'\"\\";
        for len in 0..=100usize {
            let base = vec![b'k'; len];
            for &sep_b in &seps {
                let exp_empty = ref_top_level_special(&base, 0, sep_b);
                assert_eq!(advance_to_top_level_special_swar(&base, 0, sep_b), exp_empty);
                assert_eq!(advance_to_top_level_special_simd(&base, 0, sep_b), exp_empty);
                if len == 0 {
                    continue;
                }
                for (s_idx, &tok) in specials.iter().chain(core::iter::once(&sep_b)).enumerate() {
                    let mut buf = base.clone();
                    let pos = (len * 5 + s_idx * 11) % len;
                    buf[pos] = tok;
                    if pos > 0 && (tok == b'\'' || tok == b'"') {
                        buf[pos - 1] = b'\\';
                    }
                    for start in [0, pos.saturating_sub(9), pos.saturating_sub(1), pos, len] {
                        let exp = ref_top_level_special(&buf, start, sep_b);
                        assert_eq!(
                            advance_to_top_level_special_swar(&buf, start, sep_b),
                            exp,
                            "SWAR top-level mismatch len={len} start={start} pos={pos} tok={tok:#x}"
                        );
                        assert_eq!(
                            advance_to_top_level_special_simd(&buf, start, sep_b),
                            exp,
                            "SIMD top-level mismatch len={len} start={start} pos={pos} tok={tok:#x}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_swar_endian_masks_handle_adjacent_borrow_lanes() {
        for target in [0x00u8, b'(', b')', b'"', b'\'', b'\\', 0x7F, 0x80, 0xFE, 0xFF] {
            let splat = swar_splat(target);
            let filler = target.wrapping_add(1);
            for lane in 0..SWAR_CHUNK_BYTES {
                let mut bytes = [filler; SWAR_CHUNK_BYTES];
                bytes[lane] = target;
                let le_mask = swar_has_zero_le(u64::from_le_bytes(bytes) ^ splat);
                assert_ne!(le_mask, 0);
                assert_eq!((le_mask.trailing_zeros() / 8) as usize, lane);
                let be_mask = swar_has_zero_be(u64::from_be_bytes(bytes) ^ splat);
                assert_ne!(be_mask, 0);
                assert_eq!((be_mask.leading_zeros() / 8) as usize, lane);
            }
            let none = [filler; SWAR_CHUNK_BYTES];
            assert_eq!(swar_has_zero_le(u64::from_le_bytes(none) ^ splat), 0);
            assert_eq!(swar_has_zero_be(u64::from_be_bytes(none) ^ splat), 0);
        }
    }
}
