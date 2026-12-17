//! Target-agnostic growable `BitWriter`, `BitReader`, nested-scope `ByteWriter`, bounded
//! lossless DEFLATE/zlib codecs (`miniz_oxide`), and per-seed structured `ir` / `donor_ir`
//! runtime intrinsics for `boajit::jit::mutator_jit::general`.

mod dispatch;
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
mod fast_ffi;

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) use self::fast_ffi::{
    jit_gen_bw_align_fast, jit_gen_bw_finish_fast, jit_gen_bw_new_fast, jit_gen_bw_write_fast,
    jit_gen_set_ir_return, jit_gen_w_begin_chunk_fast, jit_gen_w_bytes_fast,
    jit_gen_w_end_chunk_fast, jit_gen_w_finish_fast, jit_gen_w_finish_to_buf_fast,
    jit_gen_w_new_fast,
};

use std::cell::Cell;

use crate::jit::mutator_jit::lua_module_loader::lua_pack_leb128_into;
use crate::jit::mutator_jit::state_store::JitPersistentVal;

/// Reserved per-testcase `tc_state` key storing a seed's opaque structured Lua IR table.
pub const RESERVED_TC_IR_KEY: &[u8] = b"__luafl_ir";
/// Reserved per-testcase `tc_state` key storing the FNV-1a 64-bit hash of `buf` when `ir` was synced.
pub const RESERVED_TC_IR_HASH_KEY: &[u8] = b"__luafl_ir_fnv";
/// Hard cap on growable `BitWriter` / `ByteWriter` / decompressed stream outputs (`256 KiB`).
pub const MAX_STREAM_BUF_BYTES: usize = 262_144;
/// Default `max_out` byte limit for `inflate_raw` / `zlib_decompress` when omitted (`64 KiB`).
pub const DEFAULT_INFLATE_MAX_BYTES: usize = 65_536;
/// Maximum stream handles allocated within a single mutation call.
pub const MAX_ACTIVE_STREAMS_PER_CALL: usize = 64;
/// Maximum stream handle slots retained across arena resets.
const MAX_RETAINED_STREAM_SLOTS: usize = 8;
/// Maximum byte capacity retained per pooled stream buffer across arena resets (`16 KiB`).
const MAX_RETAINED_STREAM_BUF_CAP: usize = 16_384;
/// Maximum nested chunk scopes open simultaneously on a single [`ByteWriterBuf`].
const MAX_NESTED_CHUNK_SCOPES: usize = 64;

thread_local! {
    static ACTIVE_DONOR_IRS: Cell<(*const JitPersistentVal, usize)> =
        const { Cell::new((core::ptr::null(), 0)) };
}

struct DonorIrsResetGuard {
    prev: (*const JitPersistentVal, usize),
}

impl Drop for DonorIrsResetGuard {
    fn drop(&mut self) {
        ACTIVE_DONOR_IRS.with(|c| c.set(self.prev));
    }
}

/// Bind `donor_irs` for the duration of `f` so `luafl.donor_ir()` and `luafl.donor_ir_count()`
/// can sample structured corpus IR tables with zero cloning on entry.
pub fn with_donor_irs_scope<R>(donor_irs: &[JitPersistentVal], f: impl FnOnce() -> R) -> R {
    let prev = ACTIVE_DONOR_IRS.with(|c| {
        let old = c.get();
        c.set((donor_irs.as_ptr(), donor_irs.len()));
        old
    });
    let guard = DonorIrsResetGuard { prev };
    let out = f();
    core::hint::black_box(&guard);
    out
}

fn with_active_donor_irs<R>(f: impl FnOnce(&[JitPersistentVal]) -> R) -> R {
    ACTIVE_DONOR_IRS.with(|c| {
        let (ptr, len) = c.get();
        if ptr.is_null() || len == 0 {
            f(&[])
        } else {
            // SAFETY: `ptr` and `len` are scoped by `DonorIrsResetGuard` on the current thread stack.
            let slice = unsafe { core::slice::from_raw_parts(ptr, len) };
            f(slice)
        }
    })
}

/// Compute deterministic 64-bit FNV-1a hash (returned as `i64`) over `bytes`.
#[inline]
#[must_use]
pub fn fnv1a_64_bytes(bytes: &[u8]) -> i64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash as i64
}

/// Compute RFC 1950 Adler-32 checksum over `data`.
#[must_use]
pub fn compute_adler32(data: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65_521;
    const ADLER_NMAX: usize = 5_552;
    let mut s1: u32 = 1;
    let mut s2: u32 = 0;
    for chunk in data.chunks(ADLER_NMAX) {
        for &byte in chunk {
            s1 += u32::from(byte);
            s2 += s1;
        }
        s1 %= MOD_ADLER;
        s2 %= MOD_ADLER;
    }
    (s2 << 16) | s1
}

/// Growable LSB-first or MSB-first bitstream writer shared between Cranelift JIT and `mlua`,
/// using a 64-bit word accumulator (`bit_buf`, `bit_count`) to flush whole 32-bit words.
#[derive(Debug, Clone, Default)]
pub struct BitWriterBuf {
    pub bytes: Vec<u8>,
    pub bit_len: usize,
    pub msb_first: bool,
    flushed_bytes: usize,
    bit_buf: u64,
    bit_count: u32,
}

impl BitWriterBuf {
    #[must_use]
    pub fn new(msb_first: bool) -> Self {
        Self {
            bytes: Vec::with_capacity(64),
            bit_len: 0,
            msb_first,
            flushed_bytes: 0,
            bit_buf: 0,
            bit_count: 0,
        }
    }

    pub fn reset(&mut self, msb_first: bool) {
        self.bytes.clear();
        self.bit_len = 0;
        self.msb_first = msb_first;
        self.flushed_bytes = 0;
        self.bit_buf = 0;
        self.bit_count = 0;
    }

    #[inline]
    fn append_bits_accum(&mut self, val: u64, eff_w: usize) {
        let w = eff_w as u32;
        let masked = if w == 64 { val } else { val & ((1u64 << w) - 1) };
        if self.msb_first {
            self.bit_buf |= masked << (64 - self.bit_count - w);
        } else {
            self.bit_buf |= masked << self.bit_count;
        }
        self.bit_count += w;
        self.bit_len += eff_w;
        if self.bit_count == 64 {
            if self.bytes.len() != self.flushed_bytes {
                self.bytes.truncate(self.flushed_bytes);
            }
            let word_bytes = if self.msb_first {
                self.bit_buf.to_be_bytes()
            } else {
                self.bit_buf.to_le_bytes()
            };
            self.bytes.extend_from_slice(&word_bytes);
            self.flushed_bytes += 8;
            self.bit_buf = 0;
            self.bit_count = 0;
        }
    }

    #[inline]
    pub(crate) fn flush_pending_tail(&mut self) {
        self.bytes.truncate(self.flushed_bytes);
        if self.bit_count > 0 {
            let tail_n = (self.bit_count as usize).div_ceil(8);
            let wb = if self.msb_first {
                self.bit_buf.to_be_bytes()
            } else {
                self.bit_buf.to_le_bytes()
            };
            self.bytes.extend_from_slice(&wb[..tail_n]);
        }
    }

    #[inline]
    pub(crate) fn write_bits_fast(&mut self, val: u64, width: usize) -> usize {
        let w = width.min(64);
        let max_bits = MAX_STREAM_BUF_BYTES * 8;
        if w == 0 || self.bit_len >= max_bits {
            return self.bit_len;
        }
        let eff_w = w.min(max_bits - self.bit_len);
        let free_bits = (64 - self.bit_count) as usize;
        if eff_w <= free_bits {
            self.append_bits_accum(val, eff_w);
        } else {
            let rem_w = eff_w - free_bits;
            if self.msb_first {
                self.append_bits_accum(val >> rem_w, free_bits);
                self.append_bits_accum(val, rem_w);
            } else {
                self.append_bits_accum(val, free_bits);
                self.append_bits_accum(val >> free_bits, rem_w);
            }
        }
        self.bit_len
    }

    /// Append `width` (`0..=64`) bits of `val`, growing `bytes` automatically up to [`MAX_STREAM_BUF_BYTES`].
    #[inline]
    pub fn write_bits(&mut self, val: u64, width: usize) -> usize {
        let len = self.write_bits_fast(val, width);
        self.flush_pending_tail();
        len
    }

    /// Pad any partial byte with `0` or `1` bits up to the next 8-bit boundary.
    pub fn align(&mut self, fill_one: bool) -> usize {
        let rem = self.bit_len & 7;
        if rem != 0 {
            let pad = 8 - rem;
            let fill = if fill_one { u64::MAX } else { 0 };
            self.write_bits_fast(fill, pad);
        }
        self.flush_pending_tail();
        let whole_tail = (self.bit_count >> 3) as usize;
        self.flushed_bytes += whole_tail;
        self.bit_buf = 0;
        self.bit_count = 0;
        self.bit_len
    }

    /// Align to the next byte boundary (with zero bits) and append raw `data` bytes.
    pub fn write_bytes(&mut self, data: &[u8]) -> usize {
        self.align(false);
        let cur_bytes = self.flushed_bytes;
        let avail = MAX_STREAM_BUF_BYTES.saturating_sub(cur_bytes);
        let take = data.len().min(avail);
        self.bytes.truncate(cur_bytes);
        self.bytes.extend_from_slice(&data[..take]);
        self.flushed_bytes = self.bytes.len();
        self.bit_len = self.flushed_bytes * 8;
        self.bit_len
    }

    #[must_use]
    pub fn finish_bytes(&self) -> &[u8] {
        let n = self.bit_len.div_ceil(8).min(self.bytes.len());
        &self.bytes[..n]
    }
}

/// Stateful LSB-first or MSB-first bitstream reader shared between Cranelift JIT and `mlua`.
#[derive(Debug, Clone, Default)]
pub struct BitReaderBuf {
    pub bytes: Vec<u8>,
    pub bit_pos: usize,
    pub msb_first: bool,
}

impl BitReaderBuf {
    pub fn init_from(&mut self, data: &[u8], msb_first: bool, start_byte_1based: i64) {
        self.bytes.clear();
        self.bytes.extend_from_slice(data);
        let start0 = if start_byte_1based <= 1 {
            0
        } else {
            (start_byte_1based as usize).saturating_sub(1).min(data.len())
        };
        self.bit_pos = start0 * 8;
        self.msb_first = msb_first;
    }

    #[must_use]
    pub fn rem_bits(&self) -> usize {
        (self.bytes.len() * 8).saturating_sub(self.bit_pos)
    }

    #[must_use]
    pub fn peek_bits(&self, width: usize) -> Option<i64> {
        let w = width.min(64);
        if w == 0 {
            return Some(0);
        }
        if self.rem_bits() < w {
            return None;
        }
        let byte_idx = self.bit_pos >> 3;
        let bit_off = self.bit_pos & 7;
        let rem = &self.bytes[byte_idx..];
        let out = if bit_off + w <= 64 {
            let mut tmp = [0u8; 8];
            if rem.len() >= 8 {
                tmp.copy_from_slice(&rem[..8]);
            } else {
                tmp[..rem.len()].copy_from_slice(rem);
            }
            if self.msb_first {
                (u64::from_be_bytes(tmp) << bit_off) >> (64 - w)
            } else {
                let shifted = u64::from_le_bytes(tmp) >> bit_off;
                let mask = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };
                shifted & mask
            }
        } else {
            let mut tmp = [0u8; 8];
            tmp.copy_from_slice(&rem[..8]);
            let tail = rem[8];
            let hi_w = 64 - bit_off;
            let lo_w = w - hi_w;
            if self.msb_first {
                let first = u64::from_be_bytes(tmp) << bit_off;
                let shifted_first = if w == 64 { first } else { first >> (64 - w) };
                shifted_first | u64::from(tail >> (8 - lo_w))
            } else {
                let first = u64::from_le_bytes(tmp) >> bit_off;
                let lo_mask = (1u8 << lo_w) - 1;
                first | (u64::from(tail & lo_mask) << hi_w)
            }
        };
        Some(out as i64)
    }

    pub fn read_bits(&mut self, width: usize) -> Option<i64> {
        let w = width.min(64);
        let val = self.peek_bits(w)?;
        self.bit_pos += w;
        Some(val)
    }

    pub fn align(&mut self) -> usize {
        self.bit_pos = self.bit_pos.next_multiple_of(8).min(self.bytes.len() * 8);
        self.bit_pos
    }
}

/// Framing length field encoding for [`ByteWriterBuf::begin_chunk`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChunkLenKind {
    U8,
    U16Le,
    U16Be,
    U24Le,
    U24Be,
    U32Le,
    U32Be,
    Leb128,
    /// PNG-style `[u32_be(payload_len)][tag][payload]`.
    U32BePreTag,
    /// ISO-BMFF / MP4 box `[u32_be(header_len + payload_len)][tag][payload]`.
    U32BeBox,
}

impl ChunkLenKind {
    #[must_use]
    pub fn from_tag_bytes(b: &[u8]) -> Option<Self> {
        Some(match b {
            b"u8" => Self::U8,
            b"u16_le" | b"u16le" => Self::U16Le,
            b"u16_be" | b"u16be" => Self::U16Be,
            b"u24_le" | b"u24le" => Self::U24Le,
            b"u24_be" | b"u24be" => Self::U24Be,
            b"u32_le" | b"u32le" => Self::U32Le,
            b"u32_be" | b"u32be" => Self::U32Be,
            b"leb128" | b"uleb128" | b"varint" => Self::Leb128,
            b"u32_be_pre_tag" | b"png" => Self::U32BePreTag,
            b"u32_be_box" | b"box" => Self::U32BeBox,
            _ => return None,
        })
    }

    const fn fixed_placeholder_width(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::U16Le | Self::U16Be => 2,
            Self::U24Le | Self::U24Be => 3,
            Self::U32Le | Self::U32Be | Self::U32BePreTag | Self::U32BeBox => 4,
            Self::Leb128 => 0,
        }
    }
}

/// Optional trailer checksum appended by [`ByteWriterBuf::end_chunk`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChunkTrailerChecksum {
    None,
    Crc32Le,
    Crc32Be,
    Crc32TagLe,
    Crc32TagBe,
    Adler32Le,
    Adler32Be,
}

impl ChunkTrailerChecksum {
    #[must_use]
    pub fn from_tag_bytes(b: &[u8]) -> Self {
        match b {
            b"crc32_le" => Self::Crc32Le,
            b"crc32_be" | b"crc32" => Self::Crc32Be,
            b"crc32_tag_le" => Self::Crc32TagLe,
            b"crc32_tag_be" => Self::Crc32TagBe,
            b"adler32_le" => Self::Adler32Le,
            b"adler32_be" | b"adler32" => Self::Adler32Be,
            _ => Self::None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct ChunkScopeEntry {
    scope_id: i64,
    box_start: usize,
    tag_start: usize,
    len_offset: usize,
    payload_start: usize,
    kind: ChunkLenKind,
}

/// Growable binary packet/container builder with nested chunk length & checksum backpatching.
#[derive(Debug, Clone, Default)]
pub struct ByteWriterBuf {
    pub bytes: Vec<u8>,
    scopes: Vec<ChunkScopeEntry>,
    next_scope_id: i64,
}

impl ByteWriterBuf {
    #[must_use]
    pub fn new() -> Self {
        Self { bytes: Vec::with_capacity(128), scopes: Vec::new(), next_scope_id: 1 }
    }

    pub fn reset(&mut self) {
        self.bytes.clear();
        self.scopes.clear();
        self.next_scope_id = 1;
    }

    pub fn write_bytes(&mut self, data: &[u8]) -> usize {
        let avail = MAX_STREAM_BUF_BYTES.saturating_sub(self.bytes.len());
        let take = data.len().min(avail);
        self.bytes.extend_from_slice(&data[..take]);
        self.bytes.len()
    }

    pub fn write_u64(&mut self, val: i64, big_endian: bool) -> usize {
        let b = if big_endian { (val as u64).to_be_bytes() } else { (val as u64).to_le_bytes() };
        self.write_bytes(&b)
    }

    pub fn write_int(&mut self, val: i64, kind: ChunkLenKind) -> usize {
        let u = val as u64;
        match kind {
            ChunkLenKind::U8 => self.write_bytes(&[(u & 0xff) as u8]),
            ChunkLenKind::U16Le => self.write_bytes(&(u as u16).to_le_bytes()),
            ChunkLenKind::U16Be => self.write_bytes(&(u as u16).to_be_bytes()),
            ChunkLenKind::U24Le => self.write_bytes(&[
                (u & 0xff) as u8,
                ((u >> 8) & 0xff) as u8,
                ((u >> 16) & 0xff) as u8,
            ]),
            ChunkLenKind::U24Be => self.write_bytes(&[
                ((u >> 16) & 0xff) as u8,
                ((u >> 8) & 0xff) as u8,
                (u & 0xff) as u8,
            ]),
            ChunkLenKind::U32Le => self.write_bytes(&(u as u32).to_le_bytes()),
            ChunkLenKind::U32Be | ChunkLenKind::U32BePreTag | ChunkLenKind::U32BeBox => {
                self.write_bytes(&(u as u32).to_be_bytes())
            }
            ChunkLenKind::Leb128 => {
                if self.bytes.len() + 10 <= MAX_STREAM_BUF_BYTES {
                    lua_pack_leb128_into(val, &mut self.bytes);
                }
                self.bytes.len()
            }
        }
    }

    pub fn begin_chunk(&mut self, tag: &[u8], kind: ChunkLenKind) -> i64 {
        if self.scopes.len() >= MAX_NESTED_CHUNK_SCOPES {
            return 0;
        }
        let scope_id = self.next_scope_id;
        self.next_scope_id = self.next_scope_id.saturating_add(1);
        let box_start = self.bytes.len();
        let width = kind.fixed_placeholder_width();
        let (tag_start, len_offset, payload_start) =
            if matches!(kind, ChunkLenKind::U32BePreTag | ChunkLenKind::U32BeBox) {
                let lo = self.bytes.len();
                self.write_bytes(&[0u8; 4]);
                let ts = self.bytes.len();
                self.write_bytes(tag);
                (ts, lo, self.bytes.len())
            } else {
                let ts = self.bytes.len();
                self.write_bytes(tag);
                let lo = self.bytes.len();
                if width > 0 {
                    let zeros = [0u8; 4];
                    self.write_bytes(&zeros[..width]);
                }
                (ts, lo, self.bytes.len())
            };
        self.scopes.push(ChunkScopeEntry {
            scope_id,
            box_start,
            tag_start,
            len_offset,
            payload_start,
            kind,
        });
        scope_id
    }

    fn pop_chunk_scope_entry(&mut self, scope_id_opt: Option<i64>) -> Option<ChunkScopeEntry> {
        if self
            .scopes
            .last()
            .is_some_and(|s| scope_id_opt.is_none_or(|id| id <= 0 || s.scope_id == id))
        {
            return self.scopes.pop();
        }
        let id = scope_id_opt.filter(|&id| id > 0)?;
        let idx = self.scopes.iter().rposition(|s| s.scope_id == id)?;
        Some(self.scopes.remove(idx))
    }

    pub fn end_chunk(
        &mut self,
        scope_id_opt: Option<i64>,
        align_pad: usize,
        checksum: ChunkTrailerChecksum,
    ) -> i64 {
        let Some(entry) = self.pop_chunk_scope_entry(scope_id_opt) else {
            return 0;
        };
        let payload_end = self.bytes.len();
        let payload_len = payload_end.saturating_sub(entry.payload_start);
        let mut leb_shift = 0usize;
        match entry.kind {
            ChunkLenKind::U8 if entry.len_offset < self.bytes.len() => {
                self.bytes[entry.len_offset] = (payload_len & 0xff) as u8;
            }
            ChunkLenKind::U16Le if entry.len_offset + 2 <= self.bytes.len() => {
                self.bytes[entry.len_offset..entry.len_offset + 2]
                    .copy_from_slice(&(payload_len as u16).to_le_bytes());
            }
            ChunkLenKind::U16Be if entry.len_offset + 2 <= self.bytes.len() => {
                self.bytes[entry.len_offset..entry.len_offset + 2]
                    .copy_from_slice(&(payload_len as u16).to_be_bytes());
            }
            ChunkLenKind::U24Le if entry.len_offset + 3 <= self.bytes.len() => {
                let u = payload_len as u32;
                self.bytes[entry.len_offset..entry.len_offset + 3].copy_from_slice(&[
                    (u & 0xff) as u8,
                    ((u >> 8) & 0xff) as u8,
                    ((u >> 16) & 0xff) as u8,
                ]);
            }
            ChunkLenKind::U24Be if entry.len_offset + 3 <= self.bytes.len() => {
                let u = payload_len as u32;
                self.bytes[entry.len_offset..entry.len_offset + 3].copy_from_slice(&[
                    ((u >> 16) & 0xff) as u8,
                    ((u >> 8) & 0xff) as u8,
                    (u & 0xff) as u8,
                ]);
            }
            ChunkLenKind::U32Le if entry.len_offset + 4 <= self.bytes.len() => {
                self.bytes[entry.len_offset..entry.len_offset + 4]
                    .copy_from_slice(&(payload_len as u32).to_le_bytes());
            }
            ChunkLenKind::U32Be | ChunkLenKind::U32BePreTag
                if entry.len_offset + 4 <= self.bytes.len() =>
            {
                self.bytes[entry.len_offset..entry.len_offset + 4]
                    .copy_from_slice(&(payload_len as u32).to_be_bytes());
            }
            ChunkLenKind::U32BeBox if entry.len_offset + 4 <= self.bytes.len() => {
                let total_box = payload_end.saturating_sub(entry.box_start) as u32;
                self.bytes[entry.len_offset..entry.len_offset + 4]
                    .copy_from_slice(&total_box.to_be_bytes());
            }
            ChunkLenKind::Leb128 if entry.len_offset <= self.bytes.len() => {
                let mut leb = Vec::with_capacity(5);
                lua_pack_leb128_into(payload_len as i64, &mut leb);
                if self.bytes.len() + leb.len() <= MAX_STREAM_BUF_BYTES {
                    leb_shift = leb.len();
                    let splice_at = entry.len_offset;
                    let closed_id = entry.scope_id;
                    self.bytes.splice(splice_at..splice_at, leb);
                    let shift_off = |off: &mut usize, other_id: i64| {
                        if *off > splice_at || (*off == splice_at && other_id > closed_id) {
                            *off += leb_shift;
                        }
                    };
                    for other in &mut self.scopes {
                        let oid = other.scope_id;
                        shift_off(&mut other.box_start, oid);
                        shift_off(&mut other.tag_start, oid);
                        shift_off(&mut other.len_offset, oid);
                        shift_off(&mut other.payload_start, oid);
                    }
                }
            }
            _ => {}
        }
        let csum_start = match checksum {
            ChunkTrailerChecksum::Crc32TagLe | ChunkTrailerChecksum::Crc32TagBe => {
                if entry.tag_start > entry.len_offset {
                    entry.tag_start + leb_shift
                } else {
                    entry.tag_start
                }
            }
            _ => entry.payload_start + leb_shift,
        };
        let csum_end = (payload_end + leb_shift).min(self.bytes.len());
        self.append_trailer_checksum(checksum, csum_start.min(csum_end), csum_end);
        if matches!(align_pad, 2 | 4 | 8) && !payload_len.is_multiple_of(align_pad) {
            let pad = align_pad - (payload_len % align_pad);
            let zeros = [0u8; 8];
            self.write_bytes(&zeros[..pad]);
        }
        payload_len as i64
    }

    fn append_trailer_checksum(&mut self, kind: ChunkTrailerChecksum, start: usize, end: usize) {
        match kind {
            ChunkTrailerChecksum::None => {}
            ChunkTrailerChecksum::Crc32Le | ChunkTrailerChecksum::Crc32TagLe => {
                let c = crc32fast::hash(&self.bytes[start..end]);
                self.write_bytes(&c.to_le_bytes());
            }
            ChunkTrailerChecksum::Crc32Be | ChunkTrailerChecksum::Crc32TagBe => {
                let c = crc32fast::hash(&self.bytes[start..end]);
                self.write_bytes(&c.to_be_bytes());
            }
            ChunkTrailerChecksum::Adler32Le => {
                let a = compute_adler32(&self.bytes[start..end]);
                self.write_bytes(&a.to_le_bytes());
            }
            ChunkTrailerChecksum::Adler32Be => {
                let a = compute_adler32(&self.bytes[start..end]);
                self.write_bytes(&a.to_be_bytes());
            }
        }
    }
}

/// Bounded RFC 1951 raw DEFLATE compression (`level` in `0..=10`, default `6`).
#[must_use]
pub fn deflate_raw_bounded(input: &[u8], level_opt: Option<i64>) -> Vec<u8> {
    let lvl = level_opt.unwrap_or(6).clamp(0, 10) as u8;
    let slice = &input[..input.len().min(MAX_STREAM_BUF_BYTES)];
    miniz_oxide::deflate::compress_to_vec(slice, lvl)
}

fn tinfl_status_tag(status: miniz_oxide::inflate::TINFLStatus) -> &'static [u8] {
    use miniz_oxide::inflate::TINFLStatus;
    match status {
        TINFLStatus::Adler32Mismatch => b"adler32_mismatch",
        TINFLStatus::HasMoreOutput => b"limit_exceeded",
        TINFLStatus::FailedCannotMakeProgress | TINFLStatus::NeedsMoreInput => b"truncated",
        _ => b"invalid_data",
    }
}

/// Bounded RFC 1951 raw INFLATE decompression (`max_out` capped at [`MAX_STREAM_BUF_BYTES`]).
pub fn inflate_raw_bounded(
    input: &[u8],
    max_out_opt: Option<i64>,
) -> Result<Vec<u8>, &'static [u8]> {
    let limit = max_out_opt
        .unwrap_or(DEFAULT_INFLATE_MAX_BYTES as i64)
        .clamp(1, MAX_STREAM_BUF_BYTES as i64) as usize;
    miniz_oxide::inflate::decompress_to_vec_with_limit(input, limit)
        .map_err(|err| tinfl_status_tag(err.status))
}

/// Bounded RFC 1950 zlib compression (`level` in `0..=10`, default `6`).
#[must_use]
pub fn zlib_compress_bounded(input: &[u8], level_opt: Option<i64>) -> Vec<u8> {
    let lvl = level_opt.unwrap_or(6).clamp(0, 10) as u8;
    let slice = &input[..input.len().min(MAX_STREAM_BUF_BYTES)];
    miniz_oxide::deflate::compress_to_vec_zlib(slice, lvl)
}

/// Bounded RFC 1950 zlib decompression (`max_out` capped at [`MAX_STREAM_BUF_BYTES`]).
pub fn zlib_decompress_bounded(
    input: &[u8],
    max_out_opt: Option<i64>,
) -> Result<Vec<u8>, &'static [u8]> {
    let limit = max_out_opt
        .unwrap_or(DEFAULT_INFLATE_MAX_BYTES as i64)
        .clamp(1, MAX_STREAM_BUF_BYTES as i64) as usize;
    miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(input, limit)
        .map_err(|err| tinfl_status_tag(err.status))
}

/// Per-arena pooled stream state cleared in $O(1)$ on [`super::GeneralHostArena::reset_with_constants`].
#[derive(Debug, Default)]
pub struct StreamArenaState {
    pub bit_writers: Vec<BitWriterBuf>,
    pub bw_len: usize,
    pub bit_readers: Vec<BitReaderBuf>,
    pub br_len: usize,
    pub byte_writers: Vec<ByteWriterBuf>,
    pub w_len: usize,
    pub ir_updated_this_call: bool,
    pub last_buf_fnv1a: Option<i64>,
}

impl StreamArenaState {
    pub fn reset(&mut self) {
        self.bit_writers.truncate(MAX_RETAINED_STREAM_SLOTS);
        let bw_take = self.bw_len.min(self.bit_writers.len());
        for bw in &mut self.bit_writers[..bw_take] {
            if bw.bytes.capacity() > MAX_RETAINED_STREAM_BUF_CAP * 2 {
                bw.bytes.clear();
                bw.bytes.shrink_to(MAX_RETAINED_STREAM_BUF_CAP);
            }
        }
        self.bw_len = 0;

        self.bit_readers.truncate(MAX_RETAINED_STREAM_SLOTS);
        let br_take = self.br_len.min(self.bit_readers.len());
        for br in &mut self.bit_readers[..br_take] {
            if br.bytes.capacity() > MAX_RETAINED_STREAM_BUF_CAP * 2 {
                br.bytes.clear();
                br.bytes.shrink_to(MAX_RETAINED_STREAM_BUF_CAP);
            }
        }
        self.br_len = 0;

        self.byte_writers.truncate(MAX_RETAINED_STREAM_SLOTS);
        let w_take = self.w_len.min(self.byte_writers.len());
        for w in &mut self.byte_writers[..w_take] {
            if w.bytes.capacity() > MAX_RETAINED_STREAM_BUF_CAP * 2 {
                w.bytes.clear();
                w.bytes.shrink_to(MAX_RETAINED_STREAM_BUF_CAP);
            }
            w.scopes.clear();
        }
        self.w_len = 0;
        self.ir_updated_this_call = false;
        self.last_buf_fnv1a = None;
    }

    pub(super) fn alloc_bw(&mut self, msb_first: bool) -> i64 {
        let idx = self.bw_len.min(MAX_ACTIVE_STREAMS_PER_CALL - 1);
        if idx >= self.bit_writers.len() {
            self.bit_writers.push(BitWriterBuf::new(msb_first));
        } else {
            self.bit_writers[idx].reset(msb_first);
        }
        self.bw_len = (idx + 1).min(MAX_ACTIVE_STREAMS_PER_CALL);
        idx as i64
    }

    fn alloc_br(&mut self, data: &[u8], msb_first: bool, start_1based: i64) -> i64 {
        let idx = self.br_len.min(MAX_ACTIVE_STREAMS_PER_CALL - 1);
        if idx >= self.bit_readers.len() {
            let mut br = BitReaderBuf::default();
            br.init_from(data, msb_first, start_1based);
            self.bit_readers.push(br);
        } else {
            self.bit_readers[idx].init_from(data, msb_first, start_1based);
        }
        self.br_len = (idx + 1).min(MAX_ACTIVE_STREAMS_PER_CALL);
        idx as i64
    }

    pub(super) fn alloc_w(&mut self) -> i64 {
        let idx = self.w_len.min(MAX_ACTIVE_STREAMS_PER_CALL - 1);
        if idx >= self.byte_writers.len() {
            self.byte_writers.push(ByteWriterBuf::new());
        } else {
            self.byte_writers[idx].reset();
        }
        self.w_len = (idx + 1).min(MAX_ACTIVE_STREAMS_PER_CALL);
        idx as i64
    }
}

pub(crate) use self::dispatch::dispatch_stream_or_codec_builtin;
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
use self::dispatch::{eval_byte_writer_chunk_op, parse_msb_flag};
