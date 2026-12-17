//! Checked 1-based and 0-based Lua sequence index conversion (`i64` -> `usize`).
//!
//! Eliminates unchecked `i64 as usize` casts that silently truncate 64-bit Lua integer keys
//! (such as `1 << 32` or `(1 << 32) + 1`) on 32-bit targets like `wasm32`.

/// Validated zero-based host slice index converted from a 64-bit Lua integer without truncation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LuaSeqIndex(usize);

impl LuaSeqIndex {
    /// Convert a 1-based Lua integer index (`idx >= 1`) into a zero-based [`LuaSeqIndex`],
    /// returning `None` if `idx < 1` or `idx - 1 > usize::MAX`.
    #[inline]
    #[must_use]
    pub fn from_1based(idx: i64) -> Option<Self> {
        Self::from_1based_for_width(idx, usize::BITS)
    }

    /// Convert a 1-based Lua integer index against an explicit pointer bit-width (`32` or `64`),
    /// returning `None` if `idx < 1` or `idx` exceeds the target `usize::MAX` (guaranteeing that
    /// both `zero_based()` and `one_based_usize()` fit without truncation or overflow).
    #[inline]
    #[must_use]
    pub fn from_1based_for_width(idx: i64, ptr_bits: u32) -> Option<Self> {
        let zero = idx.checked_sub(1)?;
        let u = u64::try_from(zero).ok()?;
        let max_zero = if ptr_bits < 64 { (1u64 << ptr_bits) - 2 } else { u64::MAX - 1 };
        if u > max_zero {
            return None;
        }
        usize::try_from(u).ok().map(Self)
    }

    /// Convert a 0-based non-negative Lua integer offset (`idx >= 0`) into a [`LuaSeqIndex`],
    /// returning `None` if `idx < 0` or `idx > usize::MAX`.
    #[inline]
    #[must_use]
    pub fn from_0based(idx: i64) -> Option<Self> {
        Self::from_0based_for_width(idx, usize::BITS)
    }

    /// Convert a 0-based Lua integer offset against an explicit pointer bit-width (`32` or `64`),
    /// returning `None` if `idx < 0` or `idx` exceeds the target `usize::MAX`.
    #[inline]
    #[must_use]
    pub fn from_0based_for_width(idx: i64, ptr_bits: u32) -> Option<Self> {
        let u = u64::try_from(idx).ok()?;
        let max_for_width = if ptr_bits < 64 { (1u64 << ptr_bits) - 1 } else { u64::MAX };
        if u > max_for_width {
            return None;
        }
        usize::try_from(u).ok().map(Self)
    }

    /// Return the validated 0-based `usize` slice index (`idx - 1` for 1-based inputs).
    #[inline]
    #[must_use]
    pub const fn zero_based(self) -> usize {
        self.0
    }

    /// Return the 1-based `usize` index (`self.0 + 1`), or `None` if `self.0 == usize::MAX`.
    #[inline]
    #[must_use]
    pub const fn one_based_usize(self) -> Option<usize> {
        self.0.checked_add(1)
    }
}
