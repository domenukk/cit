//! 64-bit ABA-immune Code Pointer Table (`CodePointerHandle64`, `RT-05`).
//!
//! Layout (`64` bits):
//! ```text
//! [63 .. 32]      [31 .. 4]           [3 .. 0]
//! 32-bit index    28-bit generation   4-bit FunctionKind
//! ```
//!
//! With a 28-bit generation counter (`268,435,455` revocations per index) paired with a FIFO
//! `VecDeque<u32>` free queue, hot slot churn spreads evenly across free slots without premature
//! generation retirement, and [`CodePointerTable64::try_register_code_typed`] fails cleanly
//! instead of panicking when capacity is exhausted.

use core::ptr;

use rust_alloc::collections::VecDeque;
use rust_alloc::vec::Vec;

use crate::sandbox::{CptError, FunctionKind};

const KIND_BITS_64: u32 = 4;
const GEN_BITS_64: u32 = 28;
const INDEX_SHIFT_64: u32 = KIND_BITS_64 + GEN_BITS_64;
const KIND_MASK_64: u64 = (1_u64 << KIND_BITS_64) - 1;
const GEN_MASK_64: u32 = (1_u32 << GEN_BITS_64) - 1;
const TAG_AND_GEN_MASK_64: u64 = (1_u64 << INDEX_SHIFT_64) - 1;
const INVALID_PACKED_TAG_GEN_64: u64 = u64::MAX;

/// Maximum 28-bit generation value before an index permanently retires (`268,435,455`).
pub const MAX_GEN_64: u32 = GEN_MASK_64;

/// Opaque 64-bit forward-edge CFI handle (`32b idx | 28b gen | 4b kind`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CodePointerHandle64(pub u64);

impl CodePointerHandle64 {
    #[inline]
    #[must_use]
    const fn with_gen(index: u32, generation: u32, kind: FunctionKind) -> Self {
        let idx_bits = (index as u64) << INDEX_SHIFT_64;
        let gen_bits = ((generation & GEN_MASK_64) as u64) << KIND_BITS_64;
        let kind_bits = (kind as u64) & KIND_MASK_64;
        Self(idx_bits | gen_bits | kind_bits)
    }

    /// Returns the raw 64-bit encoded handle value.
    #[inline]
    #[must_use]
    pub const fn as_raw(self) -> u64 {
        self.0
    }

    /// Extracts the 32-bit table index.
    #[inline]
    #[must_use]
    pub const fn index(self) -> u32 {
        (self.0 >> INDEX_SHIFT_64) as u32
    }

    /// Extracts the 28-bit ABA-prevention generation counter.
    #[inline]
    #[must_use]
    pub const fn generation(self) -> u32 {
        ((self.0 >> KIND_BITS_64) as u32) & GEN_MASK_64
    }

    /// Extracts the 4-bit [`FunctionKind`] CFI tag.
    #[inline]
    #[must_use]
    pub const fn kind(self) -> FunctionKind {
        FunctionKind::from_raw_u32((self.0 & KIND_MASK_64) as u32)
    }
}

#[inline]
const fn pack_tag_and_gen_64(generation: u32, kind: FunctionKind) -> u64 {
    (((generation & GEN_MASK_64) as u64) << KIND_BITS_64) | ((kind as u64) & KIND_MASK_64)
}

#[derive(Debug)]
struct CptEntry64 {
    ptr: *const u8,
    packed_tag_gen: u64,
    generation: u32,
}

/// Out-of-heap 64-bit Code Pointer Table using FIFO slot recycling (`VecDeque<u32>`) and 28-bit
/// monotonic generation counters.
#[derive(Debug)]
pub struct CodePointerTable64 {
    table: Vec<CptEntry64>,
    free_indices: VecDeque<u32>,
    retired_count: usize,
    max_capacity: usize,
}

// SAFETY: `CodePointerTable64` stores immutable entry pointers and requires `&mut self` for all
// mutation (registration, revocation, and post-quiescence reset).
unsafe impl Send for CodePointerTable64 {}
// SAFETY: Shared `&CodePointerTable64` lookups only read entry fields and return `*const u8`.
unsafe impl Sync for CodePointerTable64 {}

impl CodePointerTable64 {
    /// Creates a new [`CodePointerTable64`] allowing up to `capacity` simultaneously live handles.
    ///
    /// Index `0` is permanently reserved as a null/invalid sentinel slot.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        let mut table = Vec::with_capacity(capacity.saturating_add(1).clamp(16, 1024));
        table.push(CptEntry64 {
            ptr: ptr::null(),
            packed_tag_gen: INVALID_PACKED_TAG_GEN_64,
            generation: 0,
        });
        Self { table, free_indices: VecDeque::new(), retired_count: 0, max_capacity: capacity }
    }

    /// Fallibly registers `code_ptr` with an explicit [`FunctionKind`], returning
    /// [`CodePointerHandle64`] without panicking if the table is full or `kind` is invalid.
    ///
    /// # Errors
    /// Returns [`CptError::InvalidKind`], [`CptError::CapacityExhausted`], or
    /// [`CptError::IndexOverflow`].
    pub fn try_register_code_typed(
        &mut self,
        code_ptr: *const u8,
        kind: FunctionKind,
    ) -> Result<CodePointerHandle64, CptError> {
        if !kind.is_valid() {
            return Err(CptError::InvalidKind);
        }
        if self.len() >= self.max_capacity {
            return Err(CptError::CapacityExhausted { capacity: self.max_capacity });
        }
        if let Some(reused_idx) = self.free_indices.pop_front() {
            let entry = &mut self.table[reused_idx as usize];
            entry.ptr = code_ptr;
            entry.packed_tag_gen = pack_tag_and_gen_64(entry.generation, kind);
            return Ok(CodePointerHandle64::with_gen(reused_idx, entry.generation, kind));
        }
        let raw_index = u32::try_from(self.table.len()).map_err(|_| CptError::IndexOverflow)?;
        self.table.push(CptEntry64 {
            ptr: code_ptr,
            packed_tag_gen: pack_tag_and_gen_64(0, kind),
            generation: 0,
        });
        Ok(CodePointerHandle64::with_gen(raw_index, 0, kind))
    }

    /// Revokes an active [`CodePointerHandle64`], incrementing its 28-bit generation and pushing
    /// the slot onto the **back** of the FIFO free queue (or permanently retiring at
    /// [`MAX_GEN_64`]).
    pub fn revoke_handle(&mut self, handle: CodePointerHandle64) -> bool {
        if handle.kind() == FunctionKind::Invalid {
            return false;
        }
        let idx = handle.index() as usize;
        let tag_gen = handle.0 & TAG_AND_GEN_MASK_64;
        if let Some(entry) = self.table.get_mut(idx) {
            if entry.packed_tag_gen == tag_gen {
                entry.ptr = ptr::null();
                entry.packed_tag_gen = INVALID_PACKED_TAG_GEN_64;
                if entry.generation < MAX_GEN_64 {
                    entry.generation += 1;
                    self.free_indices.push_back(idx as u32);
                } else {
                    self.retired_count += 1;
                }
                return true;
            }
        }
        false
    }

    /// Resolves `handle` without filtering by [`FunctionKind`] (still rejects `Invalid` and stale
    /// generations).
    #[inline]
    #[must_use]
    pub fn get_code_ptr(&self, handle: CodePointerHandle64) -> Option<*const u8> {
        let tag_gen = handle.0 & TAG_AND_GEN_MASK_64;
        let entry = self.table.get(handle.index() as usize)?;
        (entry.packed_tag_gen == tag_gen).then_some(entry.ptr)
    }

    /// Type-checked $O(1)$ forward-edge CFI resolution against `expected_kind` and 28-bit
    /// generation.
    #[inline]
    #[must_use]
    pub fn get_code_ptr_typed(
        &self,
        handle: CodePointerHandle64,
        expected_kind: FunctionKind,
    ) -> Option<*const u8> {
        if expected_kind == FunctionKind::Invalid {
            return None;
        }
        let tag_gen = handle.0 & TAG_AND_GEN_MASK_64;
        if (tag_gen & KIND_MASK_64) != (expected_kind as u64) {
            return None;
        }
        let entry = self.table.get(handle.index() as usize)?;
        (entry.packed_tag_gen == tag_gen).then_some(entry.ptr)
    }

    /// Returns the count of live registered handles.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.table
            .len()
            .saturating_sub(1)
            .saturating_sub(self.free_indices.len())
            .saturating_sub(self.retired_count)
    }

    /// Returns `true` when zero handles are active.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the number of slots permanently retired after reaching [`MAX_GEN_64`].
    #[inline]
    #[must_use]
    pub const fn retired_count(&self) -> usize {
        self.retired_count
    }

    /// Returns the configured maximum simultaneously live handle count.
    #[inline]
    #[must_use]
    pub const fn max_capacity(&self) -> usize {
        self.max_capacity
    }

    /// Returns the total backing table rows (including sentinel slot `0`).
    #[inline]
    #[must_use]
    pub fn table_len(&self) -> usize {
        self.table.len()
    }

    /// Revokes every currently active handle and pushes still-recyclable indices to the FIFO queue
    /// (suitable after a stop-the-world QSBR grace period during `code_cache_flush`).
    pub fn revoke_all(&mut self) -> usize {
        let mut revoked = 0_usize;
        for (idx, entry) in self.table.iter_mut().enumerate().skip(1) {
            if entry.packed_tag_gen != INVALID_PACKED_TAG_GEN_64 {
                entry.ptr = ptr::null();
                entry.packed_tag_gen = INVALID_PACKED_TAG_GEN_64;
                if entry.generation < MAX_GEN_64 {
                    entry.generation += 1;
                    self.free_indices.push_back(idx as u32);
                } else {
                    self.retired_count += 1;
                }
                revoked += 1;
            }
        }
        revoked
    }
}

#[cfg(test)]
mod tests {
    use core::ptr::without_provenance;

    use super::*;

    #[test]
    fn handle64_bit_layout_roundtrips_index_gen_and_kind() {
        let h = CodePointerHandle64::with_gen(u32::MAX, MAX_GEN_64, FunctionKind::User7);
        assert_eq!(h.index(), u32::MAX);
        assert_eq!(h.generation(), MAX_GEN_64);
        assert_eq!(h.kind(), FunctionKind::User7);
        assert_eq!(h.as_raw() & 0xF, FunctionKind::User7 as u64);
        assert_eq!((h.as_raw() >> 4) & u64::from(MAX_GEN_64), u64::from(MAX_GEN_64));
        assert_eq!(h.as_raw() >> 32, u64::from(u32::MAX));
    }

    #[test]
    fn cpt64_fifo_recycling_and_fallible_errors() {
        let mut cpt = CodePointerTable64::new(4);
        let p = without_provenance::<u8>(0x1000);
        assert_eq!(
            cpt.try_register_code_typed(p, FunctionKind::Invalid),
            Err(CptError::InvalidKind)
        );

        let h1 = cpt.try_register_code_typed(p, FunctionKind::JitEntry).expect("h1");
        let h2 = cpt.try_register_code_typed(p, FunctionKind::OsrEntry).expect("h2");
        let h3 = cpt.try_register_code_typed(p, FunctionKind::TierVariant).expect("h3");
        let h4 = cpt.try_register_code_typed(p, FunctionKind::User0).expect("h4");
        assert_eq!(
            cpt.try_register_code_typed(p, FunctionKind::JitEntry),
            Err(CptError::CapacityExhausted { capacity: 4 })
        );

        assert!(cpt.revoke_handle(h1));
        assert!(cpt.revoke_handle(h2));
        // FIFO: h1's index (1) must be recycled BEFORE h2's index (2).
        let r1 = cpt.try_register_code_typed(p, FunctionKind::JitEntry).expect("r1");
        let r2 = cpt.try_register_code_typed(p, FunctionKind::JitEntry).expect("r2");
        assert_eq!(r1.index(), h1.index());
        assert_eq!(r1.generation(), 1);
        assert_eq!(r2.index(), h2.index());
        assert_eq!(r2.generation(), 1);
        assert_eq!(cpt.get_code_ptr_typed(h1, FunctionKind::JitEntry), None);
        assert_eq!(cpt.get_code_ptr_typed(r1, FunctionKind::OsrEntry), None);
        assert_eq!(cpt.get_code_ptr_typed(r1, FunctionKind::JitEntry), Some(p));
        assert_eq!(cpt.get_code_ptr_typed(h3, FunctionKind::TierVariant), Some(p));
        assert_eq!(cpt.get_code_ptr_typed(h4, FunctionKind::User0), Some(p));

        // 12,000 hot churn cycles across 4 slots: zero retirement under 28-bit gen + FIFO.
        let mut live = VecDeque::from([r1, r2, h3, h4]);
        for step in 0_usize..12_000 {
            let old = live.pop_front().expect("live");
            assert!(cpt.revoke_handle(old));
            let ptr = without_provenance::<u8>(0x2000 + step * 8);
            let next = cpt.try_register_code_typed(ptr, FunctionKind::JitEntry).expect("next");
            assert_eq!(cpt.get_code_ptr(old), None);
            assert_eq!(cpt.get_code_ptr_typed(next, FunctionKind::JitEntry), Some(ptr));
            live.push_back(next);
        }
        assert_eq!(cpt.retired_count(), 0);
        assert_eq!(cpt.table_len(), 5);
        assert_eq!(cpt.revoke_all(), 4);
        assert!(cpt.is_empty());
    }
}
