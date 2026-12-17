//! Compact `#[repr(C)]` table map entries, inline-IC descriptor structs, and arena sync helpers
//! for [`super::GeneralHostArena`].

use super::{
    GeneralHostArena, JitTableKey, DYN_FALSE, DYN_NIL, DYN_TRUE, INT48_PREFIX_VAL, KIND_BOOL,
    KIND_BOXED_INT, KIND_CLOSURE, KIND_STR, KIND_TABLE, KIND_THREAD, KIND_USERDATA, TAG_PREFIX_VAL,
};

/// Sentinel `DynVal` tag (`0xFFFF_FFFF_FFFF_FFFF`) guaranteed never to equal any live Lua value.
pub const INVALID_CACHE_TAG: u64 = 0xFFFF_FFFF_FFFF_FFFF;
/// `JitMutatorContext::multi_rets_dirty` state: exactly 1 return value (primary word only).
pub const MULTI_RET_ONE: u8 = 0;
/// `JitMutatorContext::multi_rets_dirty` state: `1 + arena.multi_rets.len()` return values.
pub const MULTI_RET_MANY: u8 = 1;
/// `JitMutatorContext::multi_rets_dirty` state: 0 return values (`DYN_NIL` for 1-value adjustment).
pub const MULTI_RET_ZERO: u8 = 2;

/// Exact IEEE-754 `f64` value `+2^63` (`9_223_372_036_854_775_808.0`), the exclusive upper bound
/// for lossless `f64 -> i64` conversion.
pub const TWO_POW_63_F64: f64 = 9_223_372_036_854_775_808.0;

/// High 32-bit tag word (`v >> 32`) for `KIND_BOOL`.
pub const BOOL_TAG_HI: i64 = ((TAG_PREFIX_VAL >> 32) | (KIND_BOOL as u64)) as i64;
/// High 32-bit tag word (`v >> 32`) for `KIND_BOXED_INT`.
pub const BOXED_INT_TAG_HI: i64 = ((TAG_PREFIX_VAL >> 32) | (KIND_BOXED_INT as u64)) as i64;
/// High 32-bit tag word (`v >> 32`) for `KIND_STR`.
pub const STR_TAG_HI: i64 = ((TAG_PREFIX_VAL >> 32) | (KIND_STR as u64)) as i64;
/// High 32-bit tag word (`v >> 32`) for `KIND_TABLE`.
pub const TABLE_TAG_HI: i64 = ((TAG_PREFIX_VAL >> 32) | (KIND_TABLE as u64)) as i64;
/// High 32-bit tag word (`v >> 32`) for `KIND_CLOSURE`.
pub const CLOSURE_TAG_HI: i64 = ((TAG_PREFIX_VAL >> 32) | (KIND_CLOSURE as u64)) as i64;
/// High 32-bit tag word (`v >> 32`) for `KIND_THREAD`.
pub const THREAD_TAG_HI: i64 = ((TAG_PREFIX_VAL >> 32) | (KIND_THREAD as u64)) as i64;
/// High 32-bit tag word (`v >> 32`) for `KIND_USERDATA`.
pub const USERDATA_TAG_HI: i64 = ((TAG_PREFIX_VAL >> 32) | (KIND_USERDATA as u64)) as i64;
/// Sign-extended high 16-bit tag word (`(v as i64) >> 48`) for inline `int48` (`-6`).
pub const INT48_TAG_HI_S: i64 = (INT48_PREFIX_VAL as i64) >> 48;
/// Sign-extended high 32-bit tag word (`(v as i64) >> 32`) for `KIND_BOOL` (fits x86-64 `simm32`).
pub const BOOL_TAG_HI_S: i64 = ((TAG_PREFIX_VAL as i64) >> 32) | (KIND_BOOL as i64);
/// Sign-extended high 32-bit tag word (`(v as i64) >> 32`) for `KIND_BOXED_INT`.
pub const BOXED_INT_TAG_HI_S: i64 = ((TAG_PREFIX_VAL as i64) >> 32) | (KIND_BOXED_INT as i64);
/// Sign-extended high 32-bit tag word (`(v as i64) >> 32`) for `KIND_STR`.
pub const STR_TAG_HI_S: i64 = ((TAG_PREFIX_VAL as i64) >> 32) | (KIND_STR as i64);
/// Sign-extended high 32-bit tag word (`(v as i64) >> 32`) for `KIND_TABLE`.
pub const TABLE_TAG_HI_S: i64 = ((TAG_PREFIX_VAL as i64) >> 32) | (KIND_TABLE as i64);
/// Sign-extended high 32-bit tag word (`(v as i64) >> 32`) for `KIND_CLOSURE`.
pub const CLOSURE_TAG_HI_S: i64 = ((TAG_PREFIX_VAL as i64) >> 32) | (KIND_CLOSURE as i64);
/// Sign-extended high 32-bit tag word (`(v as i64) >> 32`) for `KIND_THREAD`.
pub const THREAD_TAG_HI_S: i64 = ((TAG_PREFIX_VAL as i64) >> 32) | (KIND_THREAD as i64);
/// Sign-extended high 32-bit tag word (`(v as i64) >> 32`) for `KIND_USERDATA`.
pub const USERDATA_TAG_HI_S: i64 = ((TAG_PREFIX_VAL as i64) >> 32) | (KIND_USERDATA as i64);
/// Lowest NaN-boxed `DynVal` tag representing a GC-managed heap value (`KIND_BOXED_INT`).
pub(crate) const GC_TAG_RANGE_START: u64 = super::make_tagged(KIND_BOXED_INT, 0);
/// Span `[KIND_BOXED_INT..INT48_PREFIX_VAL)` covering all GC-managed `TAG_PREFIX_VAL` tags.
pub(crate) const GC_TAG_RANGE_LEN: u64 = super::INT48_PREFIX_VAL - GC_TAG_RANGE_START;

/// Mask clearing both the sign bit (63) and the IEEE-754 quiet-NaN bit (51) so quiet and signaling
/// NaN payloads share the same canonicalization range check.
pub(crate) const NAN_PAYLOAD_ABS_MASK: u64 = !((1u64 << 63) | (1u64 << 51));

/// Payload-magnitude threshold (`0x7FF1_0000_0000_0000`) above which exotic quiet
/// (`0x7FF9..=0x7FFF`) and signaling (`0x7FF1..=0x7FF7`) payload NaNs are canonicalized to
/// [`super::CANON_NAN_BITS`] so neither unary negation (`^ (1 << 63)`) nor FP quietening
/// (`| (1 << 51)`) can collide with tags.
pub(crate) const NAN_ABS_TAG_START: u64 = super::NAN_TAG_START & NAN_PAYLOAD_ABS_MASK;

/// Exhaustively decoded 64-bit IEEE-754 NaN-boxed `DynVal` classification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DecodedDynVal {
    /// Inline IEEE-754 binary64 float (`v < NAN_TAG_START`).
    Float(f64),
    /// Inline 48-bit signed integer (`0xFFFA_xxxx_xxxx_xxxx`).
    Int48(i64),
    /// Structured heap or singleton tag (`0xFFF9_kkkk_pppp_pppp`).
    Tag(u16, u32),
}

/// Return `true` if `v` encodes an inline IEEE-754 `f64` (`v < NAN_TAG_START`).
#[inline]
#[must_use]
pub const fn is_float(v: u64) -> bool {
    v < super::NAN_TAG_START
}

/// Encode an `f64` as a 64-bit NaN-boxed `DynVal`, canonicalizing only exotic quiet or signaling
/// payload NaNs with `(bits & NAN_PAYLOAD_ABS_MASK) >= NAN_ABS_TAG_START` to
/// [`super::CANON_NAN_BITS`].
#[inline]
#[must_use]
pub fn encode_f64(f: f64) -> u64 {
    let bits = f.to_bits();
    if (bits & NAN_PAYLOAD_ABS_MASK) >= NAN_ABS_TAG_START {
        super::CANON_NAN_BITS
    } else {
        bits
    }
}

/// Decode an inline IEEE-754 `f64` from `v`, returning `None` for integers and tagged values.
#[inline]
#[must_use]
pub fn decode_f64(v: u64) -> Option<f64> {
    if is_float(v) {
        Some(f64::from_bits(v))
    } else {
        None
    }
}

/// Return `true` if `i` fits in a 48-bit inline signed integer (`INT48_MIN..=INT48_MAX`).
#[inline]
#[must_use]
pub const fn fits_inline_int(i: i64) -> bool {
    i >= super::INT48_MIN && i <= super::INT48_MAX
}

/// Pack an inline 48-bit signed integer (`INT48_MIN..=INT48_MAX`) into a 64-bit `DynVal`.
#[inline]
#[must_use]
pub const fn encode_inline_int(i: i64) -> u64 {
    debug_assert!(fits_inline_int(i));
    super::INT48_PREFIX_VAL | ((i as u64) & super::INT48_PAYLOAD_MASK)
}

/// Return `true` if `v` is an inline 48-bit signed integer (`0xFFFA_xxxx_xxxx_xxxx`).
#[inline]
#[must_use]
pub const fn is_unboxed_int(v: u64) -> bool {
    (v & super::INT48_PREFIX_MASK) == super::INT48_PREFIX_VAL
}

/// Sign-extend the 48-bit signed integer payload of a verified inline-int `DynVal`.
#[inline]
#[must_use]
pub const fn decode_inline_int_unchecked(v: u64) -> i64 {
    ((v as i64) << 16) >> 16
}

/// Decode an inline 48-bit signed integer from `v`, returning `None` for floats and tagged values.
#[inline]
#[must_use]
pub const fn decode_inline_int(v: u64) -> Option<i64> {
    if is_unboxed_int(v) {
        Some(decode_inline_int_unchecked(v))
    } else {
        None
    }
}

/// Pack a `(kind, payload)` pair into a 64-bit structured/singleton tagged `DynVal`.
#[inline]
#[must_use]
pub const fn make_tagged(kind: u16, payload: u32) -> u64 {
    TAG_PREFIX_VAL | ((kind as u64) << 32) | (payload as u64)
}

/// Extract `Some((kind, payload))` if `v` carries `TAG_PREFIX_VAL`, or `None` for floats and ints.
#[inline]
#[must_use]
pub const fn decode_tag(v: u64) -> Option<(u16, u32)> {
    if (v & super::TAG_PREFIX_MASK) == TAG_PREFIX_VAL {
        Some((((v >> 32) & 0xFFFF) as u16, (v & 0xFFFF_FFFF) as u32))
    } else {
        None
    }
}

/// Return `true` if `v` is truthy under Lua 5.4 rules (`v != nil && v != false`).
#[inline]
#[must_use]
pub const fn is_truthy(v: u64) -> bool {
    (v & (super::FALSY_CLEAR_BIT32_MASK as u64)) != DYN_NIL
}

/// Exhaustively decode any 64-bit `DynVal` into [`DecodedDynVal`].
#[inline]
#[must_use]
pub fn decode_dyn(v: u64) -> DecodedDynVal {
    if is_float(v) {
        DecodedDynVal::Float(f64::from_bits(v))
    } else if is_unboxed_int(v) {
        DecodedDynVal::Int48(decode_inline_int_unchecked(v))
    } else if let Some((kind, payload)) = decode_tag(v) {
        DecodedDynVal::Tag(kind, payload)
    } else {
        DecodedDynVal::Tag(u16::MAX, 0)
    }
}

/// High payload bit in `KIND_CLOSURE` encoding a direct first-class stdlib builtin (`GeneralBuiltin`).
pub const BUILTIN_CLOSURE_BIT: u32 = 0x1000_0000;
/// High payload bit in `KIND_CLOSURE` encoding a custom embedder callback in [`crate::lua::LuaHostRegistry`].
pub const HOST_CLOSURE_BIT: u32 = 0x0800_0000;
/// Maximum byte length allowed for a dynamically concatenated or repeated Lua string in mutator mode (`256 KiB`).
pub const MAX_DYN_STR_BYTES: usize = 262_144;
/// Default maximum arena items in general-purpose [`crate::lua::Lua`] VM mode (`1,048,576`).
pub const DEFAULT_VM_MAX_ARENA_ITEMS: usize = 1_048_576;
/// Default maximum byte length of a single Lua string in [`crate::lua::Lua`] VM mode (`64 MiB`).
pub const DEFAULT_VM_MAX_STRING_BYTES: usize = 64 * 1024 * 1024;
/// Canonical Lua 5.4 runtime error raised when a string operation exceeds the configured byte limit.
pub const ERR_RESULTING_STRING_TOO_LARGE: &str = "resulting string too large";
/// Number of first-class standard library namespace tables
/// (`string`, `table`, `math`, `utf8`, `bit32`, `coroutine`, `package`, `os`, `debug`).
pub const STDLIB_NAMESPACE_COUNT: usize = 9;

/// Bitmask bit in `env_dirty_mask` set when any base global builtin in `_G` was overwritten.
pub const ENV_DIRTY_BASE: u32 = 1 << 0;
/// Bitmask bit in `env_dirty_mask` set when `string` or `string.*` was mutated.
pub const ENV_DIRTY_STRING: u32 = 1 << 1;
/// Bitmask bit in `env_dirty_mask` set when `table` or `table.*` was mutated.
pub const ENV_DIRTY_TABLE: u32 = 1 << 2;
/// Bitmask bit in `env_dirty_mask` set when `math` or `math.*` was mutated.
pub const ENV_DIRTY_MATH: u32 = 1 << 3;
/// Bitmask bit in `env_dirty_mask` set when `utf8` or `utf8.*` was mutated.
pub const ENV_DIRTY_UTF8: u32 = 1 << 4;
/// Bitmask bit in `env_dirty_mask` set when `bit32` or `bit32.*` was mutated.
pub const ENV_DIRTY_BIT32: u32 = 1 << 5;
/// Bitmask bit in `env_dirty_mask` set when `coroutine` or `coroutine.*` was mutated.
pub const ENV_DIRTY_COROUTINE: u32 = 1 << 6;
/// Bitmask bit in `env_dirty_mask` set when `package` or `package.*` was mutated.
pub const ENV_DIRTY_PACKAGE: u32 = 1 << 7;
/// Bitmask bit in `env_dirty_mask` set when `os` or `os.*` was mutated.
pub const ENV_DIRTY_OS: u32 = 1 << 8;
/// Bitmask bit in `env_dirty_mask` set when `debug` or `debug.*` was mutated.
pub const ENV_DIRTY_DEBUG: u32 = 1 << 9;
/// Bitmask bit in `env_dirty_mask` set when `io` or `io.*` was mutated.
pub const ENV_DIRTY_IO: u32 = 1 << 10;

/// Pending proper tail-call trampoline state stored on [`GeneralHostArena`].
#[derive(Debug, Default, Clone, Copy)]
pub struct TailCallState {
    pub callee: u64,
    pub args_base: usize,
    pub nargs: usize,
    pub reg_args: [u64; 3],
    pub is_reg: bool,
}

/// Number of direct-mapped constant-string map-slot hints kept on `JitMutatorContext` (power of 2).
pub const MAP_SLOT_HINTS_LEN: usize = 64;
/// Index mask (`MAP_SLOT_HINTS_LEN - 1`) for `JitMutatorContext::map_slot_hints`.
pub const MAP_SLOT_HINTS_MASK: usize = MAP_SLOT_HINTS_LEN - 1;

/// Set when a table is attached as another table's metatable (so `__*` writes refresh mm caches).
pub const TBL_FLAG_IS_METATABLE: u32 = 1 << 0;
/// Set when the next write to this table must transition it to `TBL_FLAG_DIRTY` via the slow path.
pub const TBL_FLAG_TRACK_DIRTY: u32 = 1 << 1;
/// Set once a hydrated persistent table has been mutated during the current call.
pub const TBL_FLAG_DIRTY: u32 = 1 << 2;
/// Set when `metatable.is_some()`.
pub const TBL_FLAG_HAS_METATABLE: u32 = 1 << 3;
/// Set when `metatable.is_none()` and `array` has zero holes (`#t == array_dense_len`).
pub const TBL_FLAG_DENSE_BORDER: u32 = 1 << 4;
/// Set on tables produced by persistent-state hydration so clean read-only tables skip re-export.
pub const TBL_FLAG_WAS_HYDRATED: u32 = 1 << 5;
/// Set on read-only host-module and stdlib namespace tables so all Lua mutations raise an error.
pub const TBL_FLAG_READONLY: u32 = 1 << 6;
/// Set when `tbl.tombstones > 0` so inline zero-call map writes defer to slow path (decrementing
/// tombstone count and honoring `__newindex` on logically-absent keys).
pub const TBL_FLAG_HAS_TOMBSTONES: u32 = 1 << 7;
/// Set on `_G` and mutable per-VM stdlib tables so writes route through slow path and update `env_dirty_mask`.
pub const TBL_FLAG_ENV_WATCH: u32 = 1 << 8;
/// Set when a table has been registered in `arena.finalizable_objs` for Lua 5.4 `__gc` finalization.
pub const TBL_FLAG_FINALIZABLE: u32 = 1 << 9;
/// Set on dead tables swept in-place by `collect_garbage_in_place` so `collectgarbage("count")` excludes them.
pub const TBL_FLAG_SWEPT: u32 = 1 << 10;
/// Set when `metatable.is_none()` and `tbl.has_sparse_tail == true` (allowing inline sparse-hole writes).
pub const TBL_FLAG_HAS_SPARSE_TAIL: u32 = 1 << 11;
/// High payload bit in `KIND_USERDATA` marking a lightuserdata identity token (e.g. `debug.upvalueid`).
pub const LIGHT_USERDATA_BIT: u32 = 0x8000_0000;
/// Bitmask blocking inline zero-call map writes (`IS_METATABLE | TRACK_DIRTY | READONLY | HAS_TOMBSTONES | ENV_WATCH`).
pub const TBL_FAST_WRITE_BLOCK_MASK: i64 = (TBL_FLAG_IS_METATABLE
    | TBL_FLAG_TRACK_DIRTY
    | TBL_FLAG_READONLY
    | TBL_FLAG_HAS_TOMBSTONES
    | TBL_FLAG_ENV_WATCH) as i64;

/// Maximum upvalues/items multiplier before raising arena OOM on upvalue cell growth.
pub const MAX_ARENA_UPVALUES: usize = super::MAX_ARENA_ITEMS * 4;

/// Compact 16-byte `(key, val)` pair stored in [`super::JitTable::map`], using canonical `DynVal` keys.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JitMapEntry {
    pub key: u64,
    pub val: u64,
}

impl JitMapEntry {
    pub const KEY_OFFSET: i32 = core::mem::offset_of!(Self, key) as i32;
    pub const VAL_OFFSET: i32 = core::mem::offset_of!(Self, val) as i32;
    pub const SIZE_SHIFT: i64 = 4;
}

const _: () = assert!(core::mem::size_of::<JitMapEntry>() == 16);

/// Compact 32-byte inline-IC descriptor mirrored in [`GeneralHostArena::table_headers`].
///
/// `array_dense_len` is the Single Source of Truth for a table's 1-based non-nil array prefix
/// length so JIT inline sequential appends can increment it without drifting from `JitTable`.
#[repr(C, align(32))]
#[derive(Debug, Clone, Copy)]
pub struct JitTableFast {
    pub map_ptr: *mut JitMapEntry,
    pub map_len: u32,
    pub array_dense_len: u32,
    pub array_ptr: *mut u64,
    pub flags: u32,
    pub array_len: u32,
}

impl Default for JitTableFast {
    fn default() -> Self {
        Self {
            map_ptr: core::ptr::null_mut(),
            map_len: 0,
            array_dense_len: 0,
            array_ptr: core::ptr::null_mut(),
            flags: TBL_FLAG_DENSE_BORDER,
            array_len: 0,
        }
    }
}

impl JitTableFast {
    pub const MAP_PTR_OFFSET: i32 = core::mem::offset_of!(Self, map_ptr) as i32;
    pub const MAP_LEN_OFFSET: i32 = core::mem::offset_of!(Self, map_len) as i32;
    pub const ARRAY_DENSE_LEN_OFFSET: i32 = core::mem::offset_of!(Self, array_dense_len) as i32;
    pub const ARRAY_PTR_OFFSET: i32 = core::mem::offset_of!(Self, array_ptr) as i32;
    pub const FLAGS_OFFSET: i32 = core::mem::offset_of!(Self, flags) as i32;
    pub const ARRAY_LEN_OFFSET: i32 = core::mem::offset_of!(Self, array_len) as i32;
    pub const SIZE_SHIFT: i64 = 5;
}

const _: () = assert!(core::mem::size_of::<JitTableFast>() == 32);

/// Compact 16-byte `(ptr, len)` byte-string descriptor mirrored in [`GeneralHostArena::str_descs`].
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct JitStrDesc {
    pub ptr: *const u8,
    pub len: usize,
}

impl Default for JitStrDesc {
    fn default() -> Self {
        Self { ptr: core::ptr::null(), len: 0 }
    }
}

impl JitStrDesc {
    pub const PTR_OFFSET: i32 = core::mem::offset_of!(Self, ptr) as i32;
    pub const LEN_OFFSET: i32 = core::mem::offset_of!(Self, len) as i32;
    pub const SIZE_SHIFT: i64 = if core::mem::size_of::<usize>() == 8 { 4 } else { 3 };
}

const _: () = assert!(core::mem::size_of::<JitStrDesc>() == 2 * core::mem::size_of::<usize>());

/// Convert an `f64` to an exact `i64` if finite, integral (`fract() == 0.0`), and in `[-2^63, 2^63)`.
#[inline]
#[must_use]
pub fn exact_f64_to_i64(f: f64) -> Option<i64> {
    if f.is_finite() && f.fract() == 0.0 && f >= (i64::MIN as f64) && f < TWO_POW_63_F64 {
        Some(f as i64)
    } else {
        None
    }
}

/// Initial non-empty array allocation size (in slots) on sequential or sparse table growth,
/// matching Rust `Vec<u64>`'s default first allocation capacity.
pub const INITIAL_ARRAY_GROW_LEN: usize = 4;

impl GeneralHostArena {
    /// Read the authoritative 1-based non-nil prefix length (`#t` border) for table `tid`.
    #[inline]
    #[must_use]
    pub fn table_dense_len(&self, tid: u32) -> u32 {
        self.table_headers.get(tid as usize).map_or(0, |h| h.array_dense_len)
    }

    /// Read the Lua `#t` border length for table `tid` as `i64` in $O(1)$.
    #[inline]
    #[must_use]
    pub fn table_border_len(&self, tid: u32) -> i64 {
        i64::from(self.table_dense_len(tid))
    }

    /// Update the authoritative non-nil prefix length for table `tid`.
    #[inline]
    pub fn set_table_dense_len(&mut self, tid: u32, dlen: u32) {
        let idx = tid as usize;
        if idx >= self.table_headers.len() {
            self.table_headers.resize(idx + 1, JitTableFast::default());
        }
        self.table_headers[idx].array_dense_len = dlen;
        if dlen > 0 {
            if let Some(tbl) = self.tables.get_mut(idx) {
                tbl.array_high_water = tbl.array_high_water.max(dlen);
            }
        }
    }

    /// Recompute `table_headers[tid].array_dense_len` and `tbl.has_sparse_tail` after a
    /// structural array modification.
    #[inline]
    pub fn recompute_table_dense_len(&mut self, tid: u32) {
        let idx = tid as usize;
        let Some(tbl) = self.tables.get_mut(idx) else {
            return;
        };
        let n = tbl.array.iter().take_while(|&&v| v != DYN_NIL).count();
        tbl.has_sparse_tail = tbl.array[n..].iter().any(|&v| v != DYN_NIL);
        let last_non_nil = tbl.array.iter().rposition(|&v| v != DYN_NIL).map_or(0, |i| i + 1);
        tbl.array_high_water = tbl.array_high_water.max(last_non_nil.min(u32::MAX as usize) as u32);
        let dlen = n.min(u32::MAX as usize) as u32;
        self.set_table_dense_len(tid, dlen);
    }

    /// Write `tables[tid].array[u_idx] = val` while preserving `array_high_water` for `next()`
    /// across deleted dense or sparse array slots without inflating unused pre-grown capacity.
    #[inline]
    pub fn write_table_array_elem(&mut self, tid: u32, u_idx: usize, val: u64) {
        let cur_dlen = self.table_dense_len(tid);
        if let Some(tbl) = self.tables.get_mut(tid as usize) {
            let prev = tbl.array[u_idx];
            if prev != DYN_NIL || val != DYN_NIL {
                let pos1 = (u_idx + 1).min(u32::MAX as usize) as u32;
                tbl.array_high_water = tbl.array_high_water.max(cur_dlen).max(pos1);
            } else {
                tbl.array_high_water = tbl.array_high_water.max(cur_dlen);
            }
            tbl.array[u_idx] = val;
        }
        self.update_table_dense_len_on_write(tid, u_idx, val);
    }

    /// Update `table_headers[tid].array_dense_len` and `tbl.has_sparse_tail` in amortized $O(1)$
    /// after writing `tables[tid].array[u_idx] = val`.
    #[inline]
    pub fn update_table_dense_len_on_write(&mut self, tid: u32, u_idx: usize, val: u64) {
        let idx = tid as usize;
        let cur = self.table_dense_len(tid) as usize;
        let Some(tbl) = self.tables.get_mut(idx) else {
            return;
        };
        if val != DYN_NIL {
            let pos1 = (u_idx + 1).min(u32::MAX as usize) as u32;
            tbl.array_high_water = tbl.array_high_water.max(pos1);
        }
        if val == DYN_NIL {
            if u_idx < cur {
                if u_idx + 1 < cur {
                    tbl.has_sparse_tail = true;
                }
                self.set_table_dense_len(tid, u_idx as u32);
            }
        } else if u_idx == cur {
            if !tbl.has_sparse_tail {
                let next = (cur + 1).min(u32::MAX as usize) as u32;
                self.set_table_dense_len(tid, next);
            } else {
                let mut d = cur + 1;
                while d < tbl.array.len() && tbl.array[d] != DYN_NIL {
                    d += 1;
                }
                if d == tbl.array.len() {
                    tbl.has_sparse_tail = false;
                }
                self.set_table_dense_len(tid, d.min(u32::MAX as usize) as u32);
            }
        } else if u_idx > cur {
            tbl.has_sparse_tail = true;
        }
    }
    /// Active maximum arena object cap (`MAX_ARENA_ITEMS` in mutator mode; `LuaConfig::max_arena_items` in VM mode).
    #[inline]
    #[must_use]
    pub const fn max_arena_items(&self) -> usize {
        if self.max_items == 0 {
            super::MAX_ARENA_ITEMS
        } else {
            self.max_items
        }
    }

    /// Active maximum upvalue cells cap (`4 * max_arena_items()`).
    #[inline]
    #[must_use]
    pub const fn max_arena_upvalues(&self) -> usize {
        self.max_arena_items().saturating_mul(4)
    }

    /// Active maximum single-string byte length (`MAX_DYN_STR_BYTES` in mutator mode; `LuaConfig::max_string_bytes` in VM mode).
    #[inline]
    #[must_use]
    pub const fn max_str_bytes(&self) -> usize {
        if self.max_string_bytes == 0 {
            MAX_DYN_STR_BYTES
        } else {
            self.max_string_bytes
        }
    }

    /// Allocate an iterator slot in `self.iters`, reusing freed slots from `self.free_iter_slots` first.
    #[inline]
    pub fn alloc_iter_slot(&mut self, state: super::JitIterState) -> Option<u32> {
        while let Some(reused) = self.free_iter_slots.pop() {
            let idx = reused as usize;
            if let Some(slot) = self.iters.get_mut(idx) {
                if matches!(slot, super::JitIterState::Free) {
                    *slot = state;
                    return Some(reused);
                }
            }
        }
        if self.iters.len() >= self.max_arena_items() {
            self.raise_arena_oom();
            return None;
        }
        let id = self.iters.len() as u32;
        self.iters.push(state);
        Some(id)
    }

    /// Recycle a loop-owned iterator slot (`auto_free == true`) into `self.free_iter_slots`.
    #[inline]
    pub fn release_loop_iter_slot(&mut self, idx: usize) {
        let can_free = matches!(
            self.iters.get(idx),
            Some(
                super::JitIterState::Table { auto_free: true, .. }
                    | super::JitIterState::CustomPairs { auto_free: true, .. }
            )
        );
        if can_free {
            self.iters[idx] = super::JitIterState::Free;
            self.free_iter_slots.push(idx as u32);
        }
    }

    /// Record an arena capacity exhaustion without overwriting any live arena slot.
    #[cold]
    #[inline(never)]
    pub fn raise_arena_oom(&mut self) {
        if !self.oom_raised {
            self.oom_raised = true;
            self.dynamic_error_val = None;
            self.dynamic_error.clear();
            self.dynamic_error.push_str("not enough memory");
        }
    }

    /// Allocate an error message string for `pcall`/`xpcall`/`coroutine.close` with a tiny 16-slot
    /// emergency reserve above `max_arena_items()` so catching `"not enough memory"` itself succeeds.
    pub fn alloc_caught_error_bytes(&mut self, msg: &[u8]) -> u64 {
        let idx = self.strings_len;
        if idx >= self.max_arena_items().saturating_add(16) {
            return make_tagged(KIND_STR, 0);
        }
        self.strings_len = idx + 1;
        if idx >= self.strings.len() {
            self.strings.push(msg.to_vec());
        } else {
            self.strings[idx].clear();
            self.strings[idx].extend_from_slice(msg);
        }
        self.sync_str_desc(idx);
        make_tagged(KIND_STR, idx as u32)
    }

    /// Synchronize `self.str_descs[sid]` with `self.strings[sid]`.
    #[inline]
    pub fn sync_str_desc(&mut self, sid: usize) {
        if self.direct_host_buf_view && self.current_buf_str_id == Some(sid as u32) {
            return;
        }
        let Some(s) = self.strings.get(sid) else {
            return;
        };
        let desc = JitStrDesc { ptr: s.as_ptr(), len: s.len() };
        if sid >= self.str_descs.len() {
            self.str_descs.resize(sid + 1, JitStrDesc::default());
        }
        self.str_descs[sid] = desc;
    }

    /// Return `true` when `delta` additional bytes fit within `self.max_total_bytes` (`0` = cap off).
    #[inline]
    #[must_use]
    pub const fn can_reserve_total_bytes(&self, delta: usize) -> bool {
        if self.max_total_bytes == 0 {
            return true;
        }
        match self.total_allocated_bytes.checked_add(delta) {
            Some(next) => next <= self.max_total_bytes,
            None => false,
        }
    }

    /// Charge `delta` allocated bytes against `self.max_total_bytes`, raising arena OOM if exceeded.
    #[inline]
    pub fn charge_total_bytes(&mut self, delta: usize) -> bool {
        if self.max_total_bytes == 0 || delta == 0 {
            return !self.oom_raised;
        }
        match self.total_allocated_bytes.checked_add(delta) {
            Some(next) if next <= self.max_total_bytes => {
                self.total_allocated_bytes = next;
                true
            }
            _ => {
                self.raise_arena_oom();
                false
            }
        }
    }

    /// Reclaim `delta` freed bytes from `self.total_allocated_bytes` (e.g. during GC sweep).
    #[inline]
    pub fn release_total_bytes(&mut self, delta: usize) {
        self.total_allocated_bytes = self.total_allocated_bytes.saturating_sub(delta);
    }

    /// Remaining byte headroom under `self.max_total_bytes` (`usize::MAX` when cap is disabled).
    #[inline]
    #[must_use]
    pub const fn remaining_total_bytes(&self) -> usize {
        if self.max_total_bytes == 0 {
            usize::MAX
        } else {
            self.max_total_bytes.saturating_sub(self.total_allocated_bytes)
        }
    }

    /// Compute a budget-aware grown table array length and charge `8` bytes per newly added slot.
    ///
    /// Returns `Some(granted_len)` (`>= required_len`) on success, or `None` after raising arena OOM.
    #[inline]
    pub fn reserve_table_array_len(
        &mut self,
        tid: u32,
        required_len: usize,
        desired_len: usize,
    ) -> Option<usize> {
        let cur_len = self.tables.get(tid as usize).map_or(0, |t| t.array.len());
        let target = desired_len.max(required_len);
        if target <= cur_len {
            return Some(cur_len);
        }
        if self.max_total_bytes == 0 {
            return (!self.oom_raised).then_some(target);
        }
        let max_add_slots = self.remaining_total_bytes() >> 3;
        let min_add = required_len.saturating_sub(cur_len);
        if min_add > max_add_slots {
            self.raise_arena_oom();
            return None;
        }
        let add_slots = target.saturating_sub(cur_len).min(max_add_slots);
        let charge = add_slots.saturating_mul(8);
        self.charge_total_bytes(charge).then_some(cur_len + add_slots)
    }

    /// Charge `16` bytes for appending one hash entry (`JitMapEntry`) to a Lua table map.
    #[inline]
    pub fn charge_table_map_slot(&mut self) -> bool {
        self.charge_total_bytes(16)
    }

    /// Finalize a pre-charged string slot without double-counting its bytes.
    #[inline]
    pub(super) fn finish_str_slot_precharged(&mut self, sid: u32) -> u64 {
        if !self.oom_raised {
            self.sync_str_desc(sid as usize);
        }
        make_tagged(KIND_STR, sid)
    }

    /// Finalize a string slot populated via `alloc_empty_str_slot` and return its tagged `DynVal`.
    #[inline]
    pub fn finish_str_slot(&mut self, sid: u32) -> u64 {
        if !self.oom_raised {
            let len = self.strings.get(sid as usize).map_or(0, Vec::len);
            if !self.charge_total_bytes(len) {
                if let Some(s) = self.strings.get_mut(sid as usize) {
                    s.clear();
                    s.shrink_to_fit();
                }
                return make_tagged(KIND_STR, 0);
            }
            self.sync_str_desc(sid as usize);
        }
        make_tagged(KIND_STR, sid)
    }

    /// Allocate and populate a byte-string slot via `f`, keeping `str_descs` synchronized.
    #[inline]
    pub fn alloc_str_with(&mut self, f: impl FnOnce(&mut Vec<u8>)) -> u64 {
        let (sid, slot) = self.alloc_immutable_str_slot();
        f(slot);
        let written_len = slot.len();
        let is_empty = written_len == 0;
        if self.oom_raised {
            self.oom_str_sink.clear();
            return make_tagged(KIND_STR, 0);
        }
        if is_empty && sid != 0 && self.strings.first().is_some_and(Vec::is_empty) {
            if (sid as usize) + 1 == self.strings_len {
                self.strings_len = sid as usize;
            } else {
                self.push_free_str_slot(sid);
            }
            return make_tagged(KIND_STR, 0);
        }
        if !self.charge_total_bytes(written_len) {
            if let Some(s) = self.strings.get_mut(sid as usize) {
                s.clear();
                s.shrink_to_fit();
            }
            return make_tagged(KIND_STR, 0);
        }
        self.sync_str_desc(sid as usize);
        if let Some(interned) = self.try_intern_fresh_short_str_slot(sid) {
            return interned;
        }
        make_tagged(KIND_STR, sid)
    }

    /// Synchronize `self.table_headers[tid]` with the current state of `self.tables[tid]`.
    #[inline]
    pub fn sync_table_header(&mut self, tid: u32) {
        let idx = tid as usize;
        let cur_dense = self.table_headers.get(idx).map_or(0, |h| h.array_dense_len);
        let Some(tbl) = self.tables.get_mut(idx) else {
            return;
        };
        let mut flags = tbl.flags
            & !(TBL_FLAG_HAS_METATABLE
                | TBL_FLAG_DENSE_BORDER
                | TBL_FLAG_HAS_TOMBSTONES
                | TBL_FLAG_HAS_SPARSE_TAIL);
        if tbl.tombstones > 0 {
            flags |= TBL_FLAG_HAS_TOMBSTONES;
        }
        if tbl.metatable.is_some() {
            flags |= TBL_FLAG_HAS_METATABLE;
        } else {
            if tbl.has_sparse_tail {
                flags |= TBL_FLAG_HAS_SPARSE_TAIL;
            } else if !tbl.has_int_map_keys {
                flags |= TBL_FLAG_DENSE_BORDER;
            }
        }
        tbl.flags = flags;
        let array_len = tbl.array.len().min(u32::MAX as usize) as u32;
        let hdr = JitTableFast {
            map_ptr: tbl.map.as_mut_ptr(),
            map_len: tbl.map.len().min(u32::MAX as usize) as u32,
            array_dense_len: cur_dense.min(array_len),
            array_ptr: tbl.array.as_mut_ptr(),
            flags,
            array_len,
        };
        if idx >= self.table_headers.len() {
            self.table_headers.resize(idx + 1, JitTableFast::default());
        }
        self.table_headers[idx] = hdr;
    }

    /// Mark table `tid` as mutated, transitioning `TBL_FLAG_TRACK_DIRTY -> TBL_FLAG_DIRTY`.
    #[inline]
    pub fn mark_table_mutated(&mut self, tid: u32) {
        let idx = tid as usize;
        if let Some(tbl) = self.tables.get_mut(idx) {
            if (tbl.flags & TBL_FLAG_TRACK_DIRTY) != 0 {
                tbl.flags = (tbl.flags & !TBL_FLAG_TRACK_DIRTY) | TBL_FLAG_DIRTY;
                if let Some(hdr) = self.table_headers.get_mut(idx) {
                    hdr.flags = tbl.flags;
                }
            }
        }
    }

    /// Rebuild cached metatable slots (`mm_index`, `mm_arith`, `has_protected_mt`) for `tid`
    /// directly from `self.tables[tid].map`.
    pub fn refresh_table_mm_cache(&mut self, tid: u32) {
        let idx = tid as usize;
        if idx >= self.tables.len() {
            return;
        }
        let mut mm_index = DYN_NIL;
        let mut mm_arith = [DYN_NIL; 7];
        let mut has_protected_mt = false;
        for entry in &self.tables[idx].map {
            if entry.val == DYN_NIL {
                continue;
            }
            let Some((KIND_STR, sid)) = decode_tag(entry.key) else {
                continue;
            };
            let Some(key_bytes) = self.strings.get(sid as usize).map(Vec::as_slice) else {
                continue;
            };
            if !key_bytes.starts_with(b"__") {
                continue;
            }
            match key_bytes {
                b"__index" => mm_index = entry.val,
                b"__add" => mm_arith[0] = entry.val,
                b"__sub" => mm_arith[1] = entry.val,
                b"__mul" => mm_arith[2] = entry.val,
                b"__div" => mm_arith[3] = entry.val,
                b"__idiv" => mm_arith[4] = entry.val,
                b"__mod" => mm_arith[5] = entry.val,
                b"__pow" => mm_arith[6] = entry.val,
                b"__metatable" => has_protected_mt = true,
                _ => {}
            }
        }
        let tbl = &mut self.tables[idx];
        tbl.mm_index = mm_index;
        tbl.mm_arith = mm_arith;
        tbl.has_protected_mt = has_protected_mt;
    }

    /// Mark table `mt_id` as being used as a metatable so inline map writes defer to the slow path
    /// and its cached `mm_index` / `mm_arith` slots are refreshed from its current map entries.
    #[inline]
    pub fn mark_table_as_metatable(&mut self, mt_id: u32) {
        let idx = mt_id as usize;
        let needs_mark =
            self.tables.get(idx).is_some_and(|tbl| (tbl.flags & TBL_FLAG_IS_METATABLE) == 0);
        if needs_mark {
            self.refresh_table_mm_cache(mt_id);
            let tbl = &mut self.tables[idx];
            tbl.flags |= TBL_FLAG_IS_METATABLE;
            if let Some(hdr) = self.table_headers.get_mut(idx) {
                hdr.flags = tbl.flags;
            }
        }
    }

    /// Enable write-barrier dirty tracking on a hydrated persistent table.
    #[inline]
    pub fn arm_table_dirty_tracking(&mut self, tid: u32) {
        let idx = tid as usize;
        if let Some(tbl) = self.tables.get_mut(idx) {
            tbl.flags =
                (tbl.flags | TBL_FLAG_TRACK_DIRTY | TBL_FLAG_WAS_HYDRATED) & !TBL_FLAG_DIRTY;
            if let Some(hdr) = self.table_headers.get_mut(idx) {
                hdr.flags = tbl.flags;
            }
        }
    }

    /// Return `true` if `root_val` is a table that was freshly allocated or mutated since hydration.
    #[must_use]
    pub fn is_hydrated_table_dirty(&self, root_val: u64) -> bool {
        let Some((KIND_TABLE, root_tid)) = decode_tag(root_val) else {
            return false;
        };
        let mut stack = [0u32; 64];
        let mut heap_stack: Vec<u32> = Vec::new();
        let mut visited: rustc_hash::FxHashSet<u32> = rustc_hash::FxHashSet::default();
        stack[0] = root_tid;
        let mut sp = 1usize;
        while sp > 0 || !heap_stack.is_empty() {
            let tid = if let Some(h) = heap_stack.pop() {
                h
            } else {
                sp -= 1;
                stack[sp]
            };
            if !visited.insert(tid) {
                continue;
            }
            if visited.len() > 4_096 {
                return true;
            }
            let Some(tbl) = self.tables.get(tid as usize) else {
                return true;
            };
            if (tbl.flags & TBL_FLAG_WAS_HYDRATED) == 0 || (tbl.flags & TBL_FLAG_DIRTY) != 0 {
                return true;
            }
            for &elem in tbl.array.iter().chain(tbl.map.iter().map(|e| &e.val)) {
                if let Some((KIND_TABLE, child)) = decode_tag(elem) {
                    if sp < stack.len() {
                        stack[sp] = child;
                        sp += 1;
                    } else {
                        heap_stack.push(child);
                    }
                }
            }
        }
        false
    }

    /// Encode a canonical [`JitTableKey`] into its compact 64-bit `DynVal` form for [`JitMapEntry::key`].
    #[inline]
    pub fn encode_map_key(&mut self, tkey: JitTableKey) -> u64 {
        match tkey {
            JitTableKey::Int(i) => self.alloc_int(i),
            JitTableKey::Str(sid) => make_tagged(KIND_STR, sid),
            JitTableKey::Bool(b) => {
                if b {
                    DYN_TRUE
                } else {
                    DYN_FALSE
                }
            }
            JitTableKey::FloatBits(bits) => encode_f64(f64::from_bits(bits)),
            JitTableKey::Table(id) => make_tagged(KIND_TABLE, id),
            JitTableKey::Closure(id) => make_tagged(KIND_CLOSURE, id),
            JitTableKey::Thread(id) => make_tagged(KIND_THREAD, id),
            JitTableKey::UserData(id) => make_tagged(KIND_USERDATA, id),
        }
    }

    /// Decode a canonical `JitMapEntry::key` `DynVal` back into a borrowed [`JitTableKey`].
    #[inline]
    #[must_use]
    pub fn decode_map_key(&self, key_dyn: u64) -> JitTableKey {
        match decode_dyn(key_dyn) {
            DecodedDynVal::Int48(i) => JitTableKey::Int(i),
            DecodedDynVal::Float(f) => {
                JitTableKey::FloatBits(if f == 0.0 { 0.0f64.to_bits() } else { f.to_bits() })
            }
            DecodedDynVal::Tag(KIND_STR, sid) => JitTableKey::Str(sid),
            DecodedDynVal::Tag(KIND_BOOL, b) => JitTableKey::Bool(b != 0),
            DecodedDynVal::Tag(KIND_BOXED_INT, idx) => {
                JitTableKey::Int(self.boxed_ints.get(idx as usize).copied().unwrap_or(0))
            }
            DecodedDynVal::Tag(KIND_TABLE, id) => JitTableKey::Table(id),
            DecodedDynVal::Tag(KIND_CLOSURE, id) => JitTableKey::Closure(id),
            DecodedDynVal::Tag(KIND_THREAD, id) => JitTableKey::Thread(id),
            DecodedDynVal::Tag(KIND_USERDATA, id) => JitTableKey::UserData(id),
            DecodedDynVal::Tag(_, _) => JitTableKey::Int(0),
        }
    }
}
