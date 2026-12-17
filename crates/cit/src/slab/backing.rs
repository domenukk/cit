//! Reference-counted slab backing storage, per-slab staging guards, lock-free atomic CPT mirror,
//! and coalescing free-range management for [`super::JitPageArena`].

use core::ffi::c_void;
use core::ptr;
use core::slice;
use core::sync::atomic::{fence, AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};

use rust_alloc::boxed::Box;
use rust_alloc::sync::Arc;
use rust_alloc::vec::Vec;

use super::os_map::{
    flush_icache_after_seal, flush_icache_before_seal, map_slab_views, open_rw_for_write,
    page_span_for_range, release_rw_staging_ptes, release_rw_staging_range, slot_alignment,
    supports_persistent_rw, unmap_rw_view_only, unmap_slab_views, MappedSlabViews, RwStagingGuard,
};
use super::va_window::{VaSlabLease, VaWindow};
use super::{
    checked_align_up, fill_trap_bytes, ArenaBudgetTracker, BatchSlotLayout, BatchSlotSpec,
    RecycledSlab, ReleasedSlotItem, SLOT_ALIGN,
};
use crate::alloc::{AllocError, InitError};
use crate::ffi;
use crate::sandbox::{CodePointerHandle, CodePointerTable, FunctionKind};
use crate::sync::{cit_warn, Mutex};

/// Unwind- and error-safe RAII guard over an open RW staging window (`self.staging_lock` held).
///
/// If dropped without calling [`Self::commit`] (whether because user `init` returned `Err` or
/// panicked), automatically overwrites `[base_offset, base_offset + total_aligned)` with
/// architectural trap bytes, flushes instruction caches, and seals W^X inside the existing open
/// RW window with zero duplicate `mprotect` toggles.
struct StagingScrubGuard<'a> {
    slab: &'a SlabBacking,
    base_offset: usize,
    total_aligned: usize,
    rw_guard: Option<RwStagingGuard>,
    committed: bool,
}

impl<'a> StagingScrubGuard<'a> {
    #[inline]
    fn new(
        slab: &'a SlabBacking,
        base_offset: usize,
        total_aligned: usize,
        rw_guard: Option<RwStagingGuard>,
    ) -> Self {
        Self { slab, base_offset, total_aligned, rw_guard, committed: false }
    }

    #[inline]
    fn flush_and_seal(&mut self) {
        // SAFETY: `[base_offset, base_offset + total_aligned)` lies inside `self.slab` under
        // `staging_lock`; dual-VA targets flush before dropping `rw_guard`, single-VA after.
        unsafe {
            let rw_base = self.slab.rw_ptr.cast::<u8>().add(self.base_offset).cast_const();
            let rx_base = self.slab.rx_ptr.cast::<u8>().add(self.base_offset).cast_const();
            flush_icache_before_seal(rw_base, rx_base, self.total_aligned);
            drop(self.rw_guard.take());
            flush_icache_after_seal(rx_base, self.total_aligned);
        }
        if self.slab.should_release_rw_after_patch() {
            let (run_off, run_len) = page_span_for_range(
                self.slab.capacity,
                self.base_offset,
                self.total_aligned,
                ffi::page_size(),
            );
            let _advised = self.slab.release_rw_staging_range_locked(run_off, run_len);
        }
    }

    #[inline]
    fn commit(mut self) {
        self.committed = true;
        self.flush_and_seal();
    }
}

impl Drop for StagingScrubGuard<'_> {
    fn drop(&mut self) {
        if !self.committed {
            // SAFETY: `self.rw_guard` is still open RW and `[base_offset, base_offset +
            // total_aligned)` is exclusively reserved and disjoint from all live slots.
            unsafe {
                let dst = self.slab.rw_ptr.cast::<u8>().add(self.base_offset);
                let slice = slice::from_raw_parts_mut(dst, self.total_aligned);
                fill_trap_bytes(slice, self.base_offset);
            }
            self.flush_and_seal();
        }
    }
}

/// Lock-free chunked atomic CPT mirror sizing chunks lazily (`64` handles / `512 B` per chunk):
/// cold slabs allocate zero chunks (saving `~7.5 KiB` per 64 KiB slab), and handles beyond
/// `1,025` resolve wholly lock-free with zero `Mutex<CodePointerTable>` fallback.
const FAST_CPT_CHUNK_LEN: usize = 64;
const FAST_CPT_CHUNK_SHIFT: u32 = FAST_CPT_CHUNK_LEN.trailing_zeros();
const FAST_CPT_CHUNK_MASK: usize = FAST_CPT_CHUNK_LEN - 1;
const SLOT_ALIGN_SHIFT: u32 = SLOT_ALIGN.trailing_zeros();
/// Empty/revoked sentinel for `fast_cpt` entries; valid handles always have `kind != Invalid`
/// (`low 4 bits != 0xF`), so no valid packed entry can ever equal `u64::MAX`.
const EMPTY_FAST_CPT_ENTRY: u64 = u64::MAX;
const HANDLE_KIND_MASK: u32 = 0xF;

type FastCptChunk = [AtomicU64; FAST_CPT_CHUNK_LEN];

#[derive(Debug)]
pub(super) struct ChunkedFastCpt {
    chunks: Box<[AtomicPtr<FastCptChunk>]>,
    alloc_chunks: AtomicUsize,
}

impl ChunkedFastCpt {
    pub(super) fn new(max_entries: usize) -> Self {
        let num_chunks = max_entries.max(1).div_ceil(FAST_CPT_CHUNK_LEN);
        let mut dir = Vec::with_capacity(num_chunks);
        dir.resize_with(num_chunks, || AtomicPtr::new(ptr::null_mut()));
        Self { chunks: dir.into_boxed_slice(), alloc_chunks: AtomicUsize::new(0) }
    }

    fn get_or_alloc_chunk(&self, chunk_idx: usize) -> Option<&FastCptChunk> {
        let slot = self.chunks.get(chunk_idx)?;
        let existing = slot.load(Ordering::Acquire);
        if !existing.is_null() {
            // SAFETY: non-null pointers stored in `self.chunks` point to leaked `Box<FastCptChunk>`
            // allocations kept alive until `ChunkedFastCpt::drop`.
            return Some(unsafe { &*existing });
        }
        let fresh =
            Box::into_raw(Box::new(core::array::from_fn(|_| AtomicU64::new(EMPTY_FAST_CPT_ENTRY))));
        match slot.compare_exchange(ptr::null_mut(), fresh, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => {
                self.alloc_chunks.fetch_add(1, Ordering::Relaxed);
                // SAFETY: `fresh` was just published as the unique pointer in `slot`.
                Some(unsafe { &*fresh })
            }
            Err(winner) => {
                // SAFETY: `fresh` lost the race and is unaliased; reclaim it immediately.
                unsafe { drop(Box::from_raw(fresh)) };
                // SAFETY: `winner` is non-null and kept alive until `ChunkedFastCpt::drop`.
                Some(unsafe { &*winner })
            }
        }
    }

    #[inline]
    pub(super) fn load(&self, idx: usize) -> Option<u64> {
        let slot = self.chunks.get(idx >> FAST_CPT_CHUNK_SHIFT)?;
        let chunk_ptr = slot.load(Ordering::Acquire);
        if chunk_ptr.is_null() {
            return Some(EMPTY_FAST_CPT_ENTRY);
        }
        // SAFETY: non-null pointers in `self.chunks` stay live until `ChunkedFastCpt::drop`.
        let chunk = unsafe { &*chunk_ptr };
        chunk.get(idx & FAST_CPT_CHUNK_MASK).map(|a| a.load(Ordering::Acquire))
    }

    #[inline]
    pub(super) fn store(&self, idx: usize, val: u64) -> bool {
        let Some(chunk) = self.get_or_alloc_chunk(idx >> FAST_CPT_CHUNK_SHIFT) else {
            return false;
        };
        if let Some(entry) = chunk.get(idx & FAST_CPT_CHUNK_MASK) {
            entry.store(val, Ordering::Release);
            true
        } else {
            false
        }
    }

    #[inline]
    pub(super) fn clear(&self, idx: usize) {
        let Some(slot) = self.chunks.get(idx >> FAST_CPT_CHUNK_SHIFT) else {
            return;
        };
        let chunk_ptr = slot.load(Ordering::Acquire);
        if chunk_ptr.is_null() {
            return;
        }
        // SAFETY: non-null pointers in `self.chunks` stay live until `ChunkedFastCpt::drop`.
        let chunk = unsafe { &*chunk_ptr };
        if let Some(entry) = chunk.get(idx & FAST_CPT_CHUNK_MASK) {
            entry.store(EMPTY_FAST_CPT_ENTRY, Ordering::Release);
        }
    }

    #[cfg(test)]
    pub(super) fn allocated_entries(&self) -> usize {
        self.alloc_chunks.load(Ordering::Acquire).saturating_mul(FAST_CPT_CHUNK_LEN)
    }

    #[cfg(test)]
    fn byte_size(&self) -> usize {
        std::mem::size_of_val(self.chunks.as_ref()).saturating_add(
            self.alloc_chunks
                .load(Ordering::Acquire)
                .saturating_mul(std::mem::size_of::<FastCptChunk>()),
        )
    }
}

impl Drop for ChunkedFastCpt {
    fn drop(&mut self) {
        for slot in self.chunks.iter() {
            let raw = slot.load(Ordering::Relaxed);
            if !raw.is_null() {
                // SAFETY: each non-null pointer originated from `Box::into_raw` and `&mut self`
                // guarantees exclusive ownership during drop.
                unsafe { drop(Box::from_raw(raw)) };
            }
        }
    }
}

#[derive(Debug)]
enum FastCptStorage {
    TinyPair([AtomicU64; 2]),
    Chunked(ChunkedFastCpt),
}

impl FastCptStorage {
    #[inline]
    fn load(&self, idx: usize) -> Option<u64> {
        match self {
            Self::TinyPair(pair) => pair.get(idx).map(|a| a.load(Ordering::Acquire)),
            Self::Chunked(table) => table.load(idx),
        }
    }

    #[inline]
    fn store(&self, idx: usize, val: u64) -> bool {
        match self {
            Self::TinyPair(pair) => {
                if let Some(entry) = pair.get(idx) {
                    entry.store(val, Ordering::Release);
                    true
                } else {
                    false
                }
            }
            Self::Chunked(table) => table.store(idx, val),
        }
    }

    #[inline]
    fn clear(&self, idx: usize) {
        match self {
            Self::TinyPair(pair) => {
                if let Some(entry) = pair.get(idx) {
                    entry.store(EMPTY_FAST_CPT_ENTRY, Ordering::Release);
                }
            }
            Self::Chunked(table) => table.clear(idx),
        }
    }

    #[cfg(test)]
    fn allocated_entries(&self) -> usize {
        match self {
            Self::TinyPair(pair) => pair.len(),
            Self::Chunked(table) => table.allocated_entries(),
        }
    }

    #[cfg(test)]
    fn byte_size(&self) -> usize {
        match self {
            Self::TinyPair(pair) => std::mem::size_of_val(pair),
            Self::Chunked(table) => table.byte_size(),
        }
    }
}

pub(super) type WrittenBatchSlot = (*const u8, CodePointerHandle, usize, usize);

#[inline]
pub(super) fn pack_fast_cpt_entry(
    rx_base: *const u8,
    ptr: *const u8,
    handle: CodePointerHandle,
) -> Option<u64> {
    let offset = ptr.addr().checked_sub(rx_base.addr())?;
    if !offset.is_multiple_of(SLOT_ALIGN) {
        return None;
    }
    let Ok(units) = u32::try_from(offset >> SLOT_ALIGN_SHIFT) else {
        return None;
    };
    let packed = (u64::from(units) << 32) | u64::from(handle.as_raw());
    (packed != EMPTY_FAST_CPT_ENTRY).then_some(packed)
}

#[inline]
pub(super) fn unpack_fast_cpt_entry(
    rx_base: *const u8,
    packed: u64,
    handle: CodePointerHandle,
) -> Option<*const u8> {
    if packed == EMPTY_FAST_CPT_ENTRY || (packed as u32) != handle.as_raw() {
        return None;
    }
    let byte_offset = ((packed >> 32) as usize) << SLOT_ALIGN_SHIFT;
    Some(rx_base.wrapping_add(byte_offset))
}

/// Shared reference-counted backing slab managed by [`super::JitPageArena`].
#[derive(Debug)]
pub(super) struct SlabBacking {
    pub(super) rx_ptr: *mut c_void,
    pub(super) rw_ptr: *mut c_void,
    rw_unmap_base: *mut c_void,
    span_base: *mut c_void,
    span_total: usize,
    pub(super) capacity: usize,
    pub(super) persistent_rw: bool,
    single_slot: bool,
    va_lease: Option<VaSlabLease>,
    max_cpt_entries: usize,
    pub(super) pending_cpt: AtomicUsize,
    max_free_bytes: AtomicUsize,
    pub(super) poisoned: AtomicBool,
    pub(super) sealed_cursor: AtomicBool,
    pub(super) xmc_rx_range_slot: AtomicUsize,
    pub(super) staging_lock: Mutex<()>,
    pub(super) cpt: Mutex<CodePointerTable>,
    fast_cpt: FastCptStorage,
    free_ranges: Mutex<Vec<(usize, usize)>>,
    budget: Option<Arc<ArenaBudgetTracker>>,
}

// SAFETY: `SlabBacking` pointers are immutable after construction; staging writes/scrubs are
// serialized per-slab by `staging_lock` on disjoint 64-byte aligned slot ranges, and `rx_ptr`
// remains read+exec for the lifetime of the `Arc<SlabBacking>`.
unsafe impl Send for SlabBacking {}
// SAFETY: Shared references synchronize staging, CPT, and free-list state through internal mutexes.
unsafe impl Sync for SlabBacking {}

impl SlabBacking {
    pub(super) fn new_tracked(
        capacity: usize,
        budget: Option<Arc<ArenaBudgetTracker>>,
        persistent_rw: bool,
    ) -> Result<Self, AllocError> {
        let effective_persistent = persistent_rw && supports_persistent_rw();
        let views = map_slab_views(capacity, effective_persistent)?;
        Ok(Self::from_views(views, capacity, budget, false, effective_persistent, None))
    }

    pub(super) fn new_in_window(
        window: &Arc<VaWindow>,
        budget: Option<Arc<ArenaBudgetTracker>>,
        persistent_rw: bool,
    ) -> Result<Self, AllocError> {
        let effective_persistent = persistent_rw && supports_persistent_rw();
        let (views, lease) = window.map_next_slab(effective_persistent)?;
        let capacity = window.info().slab_capacity;
        Ok(Self::from_views(views, capacity, budget, false, effective_persistent, Some(lease)))
    }

    pub(super) fn new_single_slot_tracked(
        capacity: usize,
        budget: Option<Arc<ArenaBudgetTracker>>,
        persistent_rw: bool,
    ) -> Result<Self, AllocError> {
        let effective_persistent = persistent_rw && supports_persistent_rw();
        let views = map_slab_views(capacity, effective_persistent)?;
        Ok(Self::from_views(views, capacity, budget, true, effective_persistent, None))
    }

    pub(super) fn from_recycled(
        recycled: RecycledSlab,
        budget: Option<Arc<ArenaBudgetTracker>>,
    ) -> Self {
        let (views, capacity, persistent_rw, va_lease) = recycled.into_parts();
        Self::build_with_accounting(views, capacity, budget, false, persistent_rw, va_lease, false)
    }

    fn from_views(
        views: MappedSlabViews,
        capacity: usize,
        budget: Option<Arc<ArenaBudgetTracker>>,
        single_slot: bool,
        persistent_rw: bool,
        va_lease: Option<VaSlabLease>,
    ) -> Self {
        Self::build_with_accounting(
            views,
            capacity,
            budget,
            single_slot,
            persistent_rw,
            va_lease,
            true,
        )
    }

    fn build_with_accounting(
        views: MappedSlabViews,
        capacity: usize,
        budget: Option<Arc<ArenaBudgetTracker>>,
        single_slot: bool,
        persistent_rw: bool,
        va_lease: Option<VaSlabLease>,
        increment_budget: bool,
    ) -> Self {
        let (cpt_capacity, max_cpt_entries, fast_cpt) = if single_slot {
            (
                1,
                2,
                FastCptStorage::TinyPair([
                    AtomicU64::new(EMPTY_FAST_CPT_ENTRY),
                    AtomicU64::new(EMPTY_FAST_CPT_ENTRY),
                ]),
            )
        } else {
            let max_slots = (capacity / slot_alignment()).max(16);
            let max_cpt = max_slots.saturating_mul(4);
            (
                max_slots,
                max_cpt,
                FastCptStorage::Chunked(ChunkedFastCpt::new(max_cpt.saturating_add(1))),
            )
        };
        if increment_budget {
            if let Some(tracker) = &budget {
                tracker.live_slabs.fetch_add(1, Ordering::Relaxed);
                tracker.live_bytes.fetch_add(capacity, Ordering::Relaxed);
            }
        }
        Self {
            rx_ptr: views.rx_ptr,
            rw_ptr: views.rw_ptr,
            rw_unmap_base: views.rw_unmap_base,
            span_base: views.span_base,
            span_total: views.span_total,
            capacity,
            persistent_rw,
            single_slot,
            va_lease,
            max_cpt_entries,
            pending_cpt: AtomicUsize::new(0),
            max_free_bytes: AtomicUsize::new(0),
            poisoned: AtomicBool::new(false),
            sealed_cursor: AtomicBool::new(false),
            xmc_rx_range_slot: AtomicUsize::new(usize::MAX),
            staging_lock: Mutex::new(()),
            cpt: Mutex::new(CodePointerTable::new(cpt_capacity)),
            fast_cpt,
            free_ranges: Mutex::new(Vec::new()),
            budget,
        }
    }

    #[inline]
    pub(super) fn slab_id(&self) -> Option<u32> {
        self.va_lease.as_ref().map(VaSlabLease::slab_id)
    }

    #[inline]
    pub(super) const fn span_total_bytes(&self) -> usize {
        self.span_total
    }

    pub(super) fn mark_cursor_sealed(&self) {
        self.sealed_cursor.store(true, Ordering::Release);
    }

    pub(super) fn should_release_rw_after_patch(&self) -> bool {
        self.sealed_cursor.load(Ordering::Acquire)
            && self
                .budget
                .as_ref()
                .is_some_and(|b| b.auto_release_retired_rw_ptes.load(Ordering::Acquire))
    }

    /// Zaps page-table entries for a page-aligned sub-range of this slab's non-executable
    /// `DualVa` `rw_ptr` staging view while the caller already holds `staging_lock`.
    pub(super) fn release_rw_staging_range_locked(&self, run_off: usize, run_len: usize) -> usize {
        // SAFETY: caller holds `self.staging_lock` and guarantees `[run_off, run_off + run_len)`
        // is page-aligned inside `self.capacity` on this slab's live `DualVa` `rw_ptr` view.
        unsafe {
            release_rw_staging_range(self.rx_ptr, self.rw_ptr, run_off, run_len, self.capacity)
        }
    }

    /// Zaps page-table entries for this slab's non-executable `DualVa` `rw_ptr` staging view under
    /// `staging_lock` (preserving `shmem` backing pages and `rx_ptr` PTEs).
    pub(super) fn release_rw_staging_ptes(&self) -> usize {
        let _staging = self.staging_lock.lock();
        // SAFETY: `self.staging_lock` is held and `[self.rw_ptr, self.rw_ptr + self.capacity)` is
        // this slab's live page-aligned `MAP_SHARED` `memfd` staging view on `DualVa` Linux/Android.
        unsafe { release_rw_staging_ptes(self.rx_ptr, self.rw_ptr, self.capacity) }
    }

    /// Revokes `handle` from CPT + `fast_cpt` immediately without scrubbing code bytes (used by
    /// `QsbrDomain::retire_slot` so indirect branches fail closed before the grace period finishes).
    pub(super) fn revoke_handle_only(&self, handle: CodePointerHandle) -> bool {
        let mut cpt = self.cpt.lock();
        if cpt.revoke_handle(handle) {
            self.clear_fast_cpt(handle);
            true
        } else {
            false
        }
    }

    /// Reads an aligned 32-bit word at `abs_off` with `Acquire` ordering.
    ///
    /// Reads directly from the permanently readable `self.rx_ptr` mapping under
    /// `self.staging_lock` so `PROT_EXEC` is never stripped on single-VA targets, `StrictSeal`
    /// slabs incur zero `mprotect`/`VirtualProtect` syscalls, and `DualVa` slabs fault in zero
    /// `rw_ptr` staging PTEs.
    #[inline]
    pub(super) fn read_u32_atomic(&self, abs_off: usize) -> Option<u32> {
        let end = abs_off.checked_add(4)?;
        if end > self.capacity || (abs_off & 3) != 0 {
            return None;
        }
        let _staging = self.staging_lock.lock();
        // SAFETY: `abs_off` is 4-byte aligned within `self.capacity`, `self.rx_ptr` is permanently
        // mapped readable (`PROT_READ | PROT_EXEC` / `PAGE_EXECUTE_READ`), and `self.staging_lock`
        // serializes against all writers and cache flushes on this slab.
        let raw = unsafe {
            let ptr = self.rx_ptr.cast::<u8>().add(abs_off).cast::<u32>().cast_const();
            ptr.read_volatile()
        };
        fence(Ordering::Acquire);
        Some(u32::from_le(raw))
    }

    #[inline]
    pub(super) fn rx_addr_at(&self, offset: usize) -> *const u8 {
        debug_assert!(offset <= self.capacity);
        // SAFETY: `offset <= self.capacity` lies inside the immutable `self.rx_ptr` mapping.
        unsafe { self.rx_ptr.cast::<u8>().add(offset).cast_const() }
    }

    #[inline]
    pub(super) fn can_skip_cross_core_sync(
        &self,
        explicit_qsbr: Option<&crate::qsbr::QsbrDomain>,
    ) -> bool {
        self.budget.as_ref().is_some_and(|b| b.can_skip_cross_core_sync(explicit_qsbr))
    }

    #[cfg(test)]
    pub(super) fn fast_cpt_len(&self) -> usize {
        self.fast_cpt.allocated_entries()
    }

    #[cfg(test)]
    pub(super) fn fast_cpt_byte_size(&self) -> usize {
        self.fast_cpt.byte_size()
    }

    #[cfg(test)]
    pub(super) fn max_free_bytes(&self) -> usize {
        self.max_free_bytes.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub(super) fn insert_coalesced_for_test(
        ranges: &mut Vec<(usize, usize)>,
        off: usize,
        len: usize,
    ) {
        Self::insert_coalesced_range_locked(ranges, off, len);
    }

    #[inline]
    fn recompute_max_free_locked(&self, ranges: &[(usize, usize)]) {
        let max_len = ranges.iter().map(|&(_, len)| len).max().unwrap_or(0);
        self.max_free_bytes.store(max_len, Ordering::Release);
    }

    #[inline]
    fn publish_fast_cpt(&self, handle: CodePointerHandle, ptr: *const u8) {
        if let Some(packed) =
            pack_fast_cpt_entry(self.rx_ptr.cast::<u8>().cast_const(), ptr, handle)
        {
            let _stored = self.fast_cpt.store(handle.index() as usize, packed);
        }
    }

    #[inline]
    fn clear_fast_cpt(&self, handle: CodePointerHandle) {
        self.fast_cpt.clear(handle.index() as usize);
    }

    /// Lock-free forward-edge CFI + ABA generation resolution against this slab's chunked atomic
    /// mirror (tear-free `AtomicU64` packing `offset_units` and `raw_handle`).
    #[inline]
    pub(super) fn resolve_fast(
        &self,
        handle: CodePointerHandle,
        expected_kind: FunctionKind,
    ) -> Option<*const u8> {
        if expected_kind == FunctionKind::Invalid
            || (handle.0 & HANDLE_KIND_MASK) != (expected_kind as u32)
        {
            return None;
        }
        let idx = handle.index() as usize;
        if let Some(packed) = self.fast_cpt.load(idx) {
            return unpack_fast_cpt_entry(self.rx_ptr.cast::<u8>().cast_const(), packed, handle);
        }
        self.cpt.lock().get_code_ptr_typed(handle, expected_kind)
    }

    #[inline]
    pub(super) fn try_reserve_cpt(&self, count: usize) -> bool {
        if self.poisoned.load(Ordering::Acquire) {
            return false;
        }
        let cpt = self.cpt.lock();
        let in_flight = self.pending_cpt.load(Ordering::Acquire);
        let Some(total_needed) = in_flight.checked_add(count) else {
            return false;
        };
        if !cpt.can_register_n_within(total_needed, self.max_cpt_entries) {
            return false;
        }
        self.pending_cpt.fetch_add(count, Ordering::AcqRel);
        true
    }

    pub(super) fn try_take_free_range(
        &self,
        aligned_len: usize,
        slot_count: usize,
    ) -> Option<usize> {
        if self.max_free_bytes.load(Ordering::Acquire) < aligned_len
            || self.poisoned.load(Ordering::Acquire)
        {
            return None;
        }
        if !self.try_reserve_cpt(slot_count) {
            return None;
        }
        let mut ranges = self.free_ranges.lock();
        let Some(pos) = ranges.iter().position(|&(_, len)| len >= aligned_len) else {
            drop(ranges);
            self.pending_cpt.fetch_sub(slot_count, Ordering::AcqRel);
            return None;
        };
        let (off, len) = ranges[pos];
        if len == aligned_len {
            ranges.remove(pos);
        } else {
            ranges[pos] = (off + aligned_len, len - aligned_len);
        }
        self.recompute_max_free_locked(&ranges);
        Some(off)
    }

    fn insert_coalesced_range_locked(ranges: &mut Vec<(usize, usize)>, off: usize, len: usize) {
        let idx = ranges.partition_point(|&(o, _)| o < off);
        let merge_left = idx > 0 && ranges[idx - 1].0 + ranges[idx - 1].1 == off;
        let merge_right = idx < ranges.len() && off + len == ranges[idx].0;
        match (merge_left, merge_right) {
            (true, true) => {
                let right_len = ranges[idx].1;
                ranges[idx - 1].1 += len + right_len;
                ranges.remove(idx);
            }
            (true, false) => {
                ranges[idx - 1].1 += len;
            }
            (false, true) => {
                ranges[idx].0 = off;
                ranges[idx].1 += len;
            }
            (false, false) => {
                ranges.insert(idx, (off, len));
            }
        }
    }

    pub(super) fn insert_coalesced_free_range(&self, slot_offset: usize, aligned_len: usize) {
        if aligned_len == 0 || self.poisoned.load(Ordering::Acquire) {
            return;
        }
        let mut ranges = self.free_ranges.lock();
        Self::insert_coalesced_range_locked(&mut ranges, slot_offset, aligned_len);
        self.recompute_max_free_locked(&ranges);
    }

    pub(super) fn try_reclaim_trailing_free(&self, bump_offset: &mut usize) -> bool {
        if *bump_offset == 0
            || self.max_free_bytes.load(Ordering::Acquire) == 0
            || self.poisoned.load(Ordering::Acquire)
        {
            return false;
        }
        let mut ranges = self.free_ranges.lock();
        if let Some(&(off, len)) = ranges.last() {
            if off.saturating_add(len) == *bump_offset {
                ranges.pop();
                self.recompute_max_free_locked(&ranges);
                *bump_offset = off;
                return true;
            }
        }
        false
    }

    pub(super) fn release_slot(
        &self,
        slot_offset: usize,
        aligned_len: usize,
        handle: CodePointerHandle,
    ) {
        {
            let mut cpt = self.cpt.lock();
            if cpt.revoke_handle(handle) {
                self.clear_fast_cpt(handle);
            }
        }
        let scrubbed_ok = {
            let _staging = self.staging_lock.lock();
            self.scrub_slot_runs(&[(slot_offset, aligned_len)])
        };
        match scrubbed_ok {
            Ok(()) => self.insert_coalesced_free_range(slot_offset, aligned_len),
            Err(err) => {
                self.poisoned.store(true, Ordering::Release);
                cit_warn!("cit: quarantining slab slot after scrub failure: {err}");
            }
        }
    }

    pub(super) fn release_slots_batched(&self, items: &mut [ReleasedSlotItem]) {
        if items.is_empty() {
            return;
        }
        {
            let mut cpt = self.cpt.lock();
            for &(_, _, handle) in items.iter() {
                if cpt.revoke_handle(handle) {
                    self.clear_fast_cpt(handle);
                }
            }
        }
        items.sort_unstable_by_key(|&(off, _, _)| off);
        let mut runs: Vec<(usize, usize)> = Vec::with_capacity(items.len());
        for &(off, len, _) in items.iter() {
            if len == 0 {
                continue;
            }
            if let Some(last) = runs.last_mut() {
                if last.0 + last.1 == off {
                    last.1 += len;
                    continue;
                }
            }
            runs.push((off, len));
        }
        if runs.is_empty() {
            return;
        }
        let scrubbed_ok = {
            let _staging = self.staging_lock.lock();
            self.scrub_slot_runs(&runs)
        };
        match scrubbed_ok {
            Ok(()) => {
                if self.poisoned.load(Ordering::Acquire) {
                    return;
                }
                let mut free_ranges = self.free_ranges.lock();
                for &(off, len) in &runs {
                    Self::insert_coalesced_range_locked(&mut free_ranges, off, len);
                }
                self.recompute_max_free_locked(&free_ranges);
            }
            Err(err) => {
                self.poisoned.store(true, Ordering::Release);
                cit_warn!("cit: quarantining slab after batched scrub failure: {err}");
            }
        }
    }

    fn scrub_committed_range_on_error(&self, base_offset: usize, total_aligned: usize) {
        let scrubbed = {
            let _staging = self.staging_lock.lock();
            self.scrub_slot_runs(&[(base_offset, total_aligned)])
        };
        if let Err(err) = scrubbed {
            self.poisoned.store(true, Ordering::Release);
            cit_warn!("cit: quarantining slab after post-commit rollback scrub failure: {err}");
        }
    }

    pub(super) fn write_single_init<E, F>(
        &self,
        base_offset: usize,
        len: usize,
        aligned_len: usize,
        kind: FunctionKind,
        init: F,
    ) -> Result<(*const u8, CodePointerHandle), InitError<E>>
    where
        F: FnOnce(&mut [u8], *const u8) -> Result<(), E>,
    {
        if !kind.is_valid() {
            return Err(InitError::Alloc(AllocError::Unsupported(
                "cannot register slab slot with FunctionKind::Invalid",
            )));
        }
        assert!(
            base_offset.saturating_add(aligned_len) <= self.capacity,
            "slab single write out of bounds: offset={base_offset}, len={aligned_len}, cap={}",
            self.capacity
        );
        let exec_ptr = self.rx_addr_at(base_offset);
        {
            let _staging = self.staging_lock.lock();
            // SAFETY: `self.staging_lock` is held and `self.rx_ptr`/`rw_ptr` cover `self.capacity`.
            let rw_guard = unsafe {
                open_rw_for_write(
                    self.rx_ptr,
                    self.rw_ptr,
                    self.capacity,
                    base_offset,
                    aligned_len,
                    self.persistent_rw,
                )?
            };
            let scrub_guard = StagingScrubGuard::new(self, base_offset, aligned_len, rw_guard);
            // SAFETY: `base_offset + aligned_len <= self.capacity`, disjoint from all live slots,
            // and exclusively writable under `self.staging_lock` + `scrub_guard`.
            unsafe {
                let dst = self.rw_ptr.cast::<u8>().add(base_offset);
                if aligned_len > len {
                    let tail = slice::from_raw_parts_mut(dst.add(len), aligned_len - len);
                    fill_trap_bytes(tail, base_offset + len);
                }
                let rw_slice = slice::from_raw_parts_mut(dst, len);
                if let Err(err) = init(rw_slice, exec_ptr) {
                    return Err(InitError::Init(err));
                }
            }
            scrub_guard.commit();
        }
        let mut cpt = self.cpt.lock();
        if !cpt.can_register_within(self.max_cpt_entries) {
            drop(cpt);
            self.scrub_committed_range_on_error(base_offset, aligned_len);
            return Err(InitError::Alloc(AllocError::Unsupported("slab CPT capacity exhausted")));
        }
        let Ok(handle) = cpt.try_register_code_typed(exec_ptr, kind) else {
            drop(cpt);
            self.scrub_committed_range_on_error(base_offset, aligned_len);
            return Err(InitError::Alloc(AllocError::Unsupported("slab CPT registration failed")));
        };
        let Some(verified_ptr) = cpt.get_code_ptr_typed(handle, kind) else {
            if !cpt.revoke_handle(handle) {
                cit_warn!(
                    "cit: failed to revoke unverified single-slot CPT handle {:#x}",
                    handle.as_raw()
                );
            }
            drop(cpt);
            self.scrub_committed_range_on_error(base_offset, aligned_len);
            return Err(InitError::Alloc(AllocError::Unsupported(
                "CPT failed to resolve registered slab handle",
            )));
        };
        self.publish_fast_cpt(handle, verified_ptr);
        Ok((verified_ptr, handle))
    }

    pub(super) fn write_batch_init<E, F>(
        &self,
        base_offset: usize,
        total_aligned: usize,
        specs: &[BatchSlotSpec],
        layout: &[BatchSlotLayout],
        first_global_idx: usize,
        init: &mut F,
    ) -> Result<Vec<WrittenBatchSlot>, InitError<E>>
    where
        F: FnMut(usize, &mut [u8], &[BatchSlotLayout]) -> Result<(), E>,
    {
        assert!(
            base_offset.saturating_add(total_aligned) <= self.capacity,
            "slab write out of bounds: offset={base_offset}, len={total_aligned}, cap={}",
            self.capacity
        );
        {
            let _staging = self.staging_lock.lock();
            // SAFETY: `self.staging_lock` is held and views cover `self.capacity`.
            let rw_guard = unsafe {
                open_rw_for_write(
                    self.rx_ptr,
                    self.rw_ptr,
                    self.capacity,
                    base_offset,
                    total_aligned,
                    self.persistent_rw,
                )?
            };
            let scrub_guard = StagingScrubGuard::new(self, base_offset, total_aligned, rw_guard);
            let slot_align = slot_alignment();
            let mut cursor = base_offset;
            for (local_idx, spec) in specs.iter().enumerate() {
                let slot_aligned = checked_align_up(spec.len, slot_align).ok_or(
                    InitError::Alloc(AllocError::Unsupported("slab slot length overflow")),
                )?;
                // SAFETY: `cursor + slot_aligned <= base_offset + total_aligned <= self.capacity`,
                // disjoint from all live slots, and writable under `scrub_guard`.
                unsafe {
                    let dst = self.rw_ptr.cast::<u8>().add(cursor);
                    if slot_aligned > spec.len {
                        let tail =
                            slice::from_raw_parts_mut(dst.add(spec.len), slot_aligned - spec.len);
                        fill_trap_bytes(tail, cursor + spec.len);
                    }
                    let rw_slice = slice::from_raw_parts_mut(dst, spec.len);
                    if let Err(err) = init(first_global_idx + local_idx, rw_slice, layout) {
                        return Err(InitError::Init(err));
                    }
                }
                cursor += slot_aligned;
            }
            debug_assert_eq!(cursor, base_offset + total_aligned);
            scrub_guard.commit();
        }
        match self.register_batch_handles(base_offset, specs) {
            Ok(items) => Ok(items),
            Err(err) => {
                self.scrub_committed_range_on_error(base_offset, total_aligned);
                Err(InitError::Alloc(err))
            }
        }
    }

    fn register_batch_handles(
        &self,
        base_offset: usize,
        specs: &[BatchSlotSpec],
    ) -> Result<Vec<WrittenBatchSlot>, AllocError> {
        let mut out = Vec::with_capacity(specs.len());
        let mut cpt = self.cpt.lock();
        if !cpt.can_register_n_within(specs.len(), self.max_cpt_entries) {
            return Err(AllocError::Unsupported("slab CPT capacity exhausted"));
        }
        let slot_align = slot_alignment();
        let mut cursor = base_offset;
        for spec in specs {
            let slot_aligned = checked_align_up(spec.len, slot_align)
                .ok_or(AllocError::Unsupported("slab slot length overflow"))?;
            let exec_ptr = self.rx_addr_at(cursor);
            let Ok(handle) = cpt.try_register_code_typed(exec_ptr, spec.kind) else {
                for &(_, h, _, _) in &out {
                    if cpt.revoke_handle(h) {
                        self.clear_fast_cpt(h);
                    }
                }
                return Err(AllocError::Unsupported("slab CPT registration failed"));
            };
            self.publish_fast_cpt(handle, exec_ptr);
            out.push((exec_ptr, handle, cursor, slot_aligned));
            cursor += slot_aligned;
        }
        Ok(out)
    }
}

impl Drop for SlabBacking {
    fn drop(&mut self) {
        let rx_slot = self.xmc_rx_range_slot.swap(usize::MAX, Ordering::AcqRel);
        if rx_slot != usize::MAX {
            crate::chaining::xmc_int3::unregister_xmc_rx_range(rx_slot);
        }
        if !self.single_slot && !self.poisoned.load(Ordering::Acquire) {
            if let Some(tracker) = &self.budget {
                let views = MappedSlabViews {
                    rx_ptr: self.rx_ptr,
                    rw_ptr: self.rw_ptr,
                    rw_unmap_base: self.rw_unmap_base,
                    span_base: self.span_base,
                    span_total: self.span_total,
                };
                let recycled = RecycledSlab::from_views(
                    views,
                    self.capacity,
                    self.persistent_rw,
                    self.va_lease.take(),
                );
                match tracker.try_recycle_slab(recycled) {
                    Ok(()) => return,
                    Err(excess) => {
                        tracker.live_slabs.fetch_sub(1, Ordering::Relaxed);
                        tracker.live_bytes.fetch_sub(self.capacity, Ordering::Relaxed);
                        drop(excess);
                        return;
                    }
                }
            }
        }
        if let Some(tracker) = &self.budget {
            tracker.live_slabs.fetch_sub(1, Ordering::Relaxed);
            tracker.live_bytes.fetch_sub(self.capacity, Ordering::Relaxed);
        }
        if self.va_lease.as_ref().is_some_and(VaSlabLease::is_contiguous_fixed) {
            // SAFETY: runs once on final drop; `self.va_lease` drops immediately after and
            // atomically restores `PROT_NONE` over `rx_ptr` without punching a VA-window hole.
            unsafe {
                unmap_rw_view_only(self.rx_ptr, self.rw_ptr, self.capacity);
            }
        } else {
            // SAFETY: runs once when the final `Arc<SlabBacking>` drops.
            unsafe {
                unmap_slab_views(
                    self.rx_ptr,
                    self.rw_ptr,
                    self.rw_unmap_base,
                    self.span_base,
                    self.span_total,
                    self.capacity,
                );
            }
        }
    }
}
