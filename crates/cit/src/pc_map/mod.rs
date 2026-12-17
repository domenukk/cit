//! Compact two-level lock-free, async-signal-safe host-PC trap/deopt side-table (`RT-04`).
//!
//! Maps a raw executable host instruction address inside a contiguous power-of-two-strided
//! `JitPageArena` window back to `(guest_pc, pcode_sub_idx, insns_retired_in_passage,
//! live_reg_flush_id)` using `slab_stride.trailing_zeros()` rather than a hard-coded `>> 16`
//! shift (which mis-indexed 72/96/192 KiB guarded slabs).
//!
//! Readers ([`HostPcMap::lookup`]) execute with **zero locks** via a single `Acquire`
//! `AtomicPtr` snapshot load so `SIGSEGV`/`SIGILL` trap handlers can never deadlock against a
//! writer thread. Writers clone-on-write and retire superseded snapshots either through an
//! attached [`QsbrDomain`] (`defer`) or into a retained list freed on [`Drop`] (or explicit
//! [`HostPcMap::reclaim_retired_via_qsbr`]), ensuring strict-provenance soundness under Miri.

#[cfg(test)]
mod tests;

use core::ptr;
use core::sync::atomic::{AtomicPtr, Ordering};

use rust_alloc::boxed::Box;
use rust_alloc::sync::Arc;
use rust_alloc::vec::Vec;
use thiserror::Error;

use crate::sync::{cit_warn, Mutex, MutexGuard};

use crate::qsbr::QsbrDomain;

const INLINE_RECOVERY_CAP: usize = 4;
const EMPTY_RECOVERY_SITE: RecoverySite = RecoverySite { fault_off: 0, cold_stub_off: 0 };

/// Computes the strict power-of-two virtual-address stride enclosing `[guard | capacity | guard]`.
///
/// For the standard `64 KiB` slab body (`SLAB_SIZE`):
/// - `4 KiB` host pages (`72 KiB` guarded span) → `128 KiB` (`1 << 17`, shift `17`).
/// - `16 KiB` host pages (`96 KiB` guarded span) → `128 KiB` (`1 << 17`, shift `17`).
/// - `64 KiB` host pages (`192 KiB` guarded span) → `256 KiB` (`1 << 18`, shift `18`).
#[inline]
#[must_use]
pub const fn slab_va_stride(capacity: usize, page_size: usize) -> Option<usize> {
    if capacity == 0 || page_size == 0 || !page_size.is_power_of_two() {
        return None;
    }
    let Some(guards) = page_size.checked_mul(2) else {
        return None;
    };
    let Some(guarded) = capacity.checked_add(guards) else {
        return None;
    };
    guarded.checked_next_power_of_two()
}

/// Compact guest-state recovery record for a trapping or bailing host PC inside a compiled slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TrapSiteRecord {
    /// Exclusive byte offset from the start of the compiled slot (`native_off < native_end_off`).
    pub native_end_off: u32,
    /// Guest architectural PC associated with this host instruction range.
    pub guest_pc: u64,
    /// Exact P-code op index inside multi-op instructions (e.g. `LDMIA`, `REP MOVSB`).
    pub pcode_sub_idx: u16,
    /// Retired guest instructions credited before this trap point.
    pub insns_retired_in_passage: u16,
    /// Index into the passage's cold register-materialization descriptor table.
    pub live_reg_flush_id: u16,
}

/// Exact-PC `SIGSEGV`/`SIGBUS` recovery redirect entry for a single fast-mem instruction inside a
/// compiled slot (`J7`).
///
/// Entries must be sorted strictly ascending by [`Self::fault_off`], with both `fault_off < slot_len`
/// and `0 < cold_stub_off < slot_len`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RecoverySite {
    /// Exact byte offset from the start of the compiled slot of the faulting fast-mem instruction.
    pub fault_off: u32,
    /// Non-zero byte offset from the start of the compiled slot of the per-memop cold recovery stub.
    pub cold_stub_off: u32,
}

/// Borrowed descriptor for one compiled slot submitted to
/// [`HostPcMap::insert_batch_with_recovery`].
#[derive(Debug, Clone, Copy)]
pub struct BatchPcEntry<'a> {
    /// Starting executable host virtual address of the compiled slot.
    pub slot_rx_addr: usize,
    /// Byte length of the compiled slot (must be `>= 1` and stay within a single slab body).
    pub slot_len: usize,
    /// Trap-site records sorted strictly ascending by [`TrapSiteRecord::native_end_off`].
    pub sites: &'a [TrapSiteRecord],
    /// Exact-PC recovery redirect entries sorted strictly ascending by [`RecoverySite::fault_off`].
    pub recovery_sites: &'a [RecoverySite],
}

/// Errors produced when configuring or updating a [`HostPcMap`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum PcMapError {
    /// Slab stride must be a non-zero power of two enclosing leading guard + body + trailing guard.
    #[error("invalid slab VA stride {stride} for guard {guard_len} and capacity {slab_capacity}")]
    InvalidStride {
        /// Supplied stride in bytes.
        stride: usize,
        /// Guard page size in bytes.
        guard_len: usize,
        /// Executable slab body capacity in bytes.
        slab_capacity: usize,
    },
    /// Window extent `max_slabs * slab_stride` overflowed `usize` or exceeded address space.
    #[error(
        "VA window extent overflow (base={window_base:#x}, stride={stride}, slabs={max_slabs})"
    )]
    WindowOverflow {
        /// Base address of the contiguous VA window.
        window_base: usize,
        /// Stride per slab in bytes.
        stride: usize,
        /// Maximum slab count in the window.
        max_slabs: usize,
    },
    /// Slot address falls outside the mapped executable body of any slab (including guard pages).
    #[error("slot range [{addr:#x}, +{len}) lies outside any executable slab body")]
    OutOfWindow {
        /// Slot starting host address.
        addr: usize,
        /// Slot byte length.
        len: usize,
    },
    /// Trap-site records were not strictly increasing by `native_end_off` or exceeded `slot_len`.
    #[error("trap-site records must have strictly increasing native_end_off within slot_len")]
    InvalidSiteOrder,
    /// Recovery-site records were not strictly increasing by `fault_off`, had `cold_stub_off == 0`,
    /// or exceeded `slot_len`.
    #[error("recovery-site records must have strictly increasing fault_off and non-zero cold_stub_off within slot_len")]
    InvalidRecoverySite,
    /// Slot range overlaps an existing registered slot in the same slab.
    #[error("slot range [{start}, {end}) overlaps an existing slab PC-map entry")]
    OverlappingSlot {
        /// Start byte offset inside the slab body.
        start: u32,
        /// Exclusive end byte offset inside the slab body.
        end: u32,
    },
}

#[derive(Debug, Clone)]
enum SitesStorage {
    Empty,
    One(TrapSiteRecord),
    Many(Arc<[TrapSiteRecord]>),
}

impl SitesStorage {
    fn from_slice(src: &[TrapSiteRecord]) -> Self {
        match src {
            [] => Self::Empty,
            [one] => Self::One(*one),
            many => Self::Many(Arc::from(many)),
        }
    }

    fn from_vec(mut v: Vec<TrapSiteRecord>) -> Self {
        match v.len() {
            0 => Self::Empty,
            1 => v.pop().map_or(Self::Empty, Self::One),
            _ => Self::Many(Arc::from(v)),
        }
    }

    #[inline]
    fn as_slice(&self) -> &[TrapSiteRecord] {
        match self {
            Self::Empty => &[],
            Self::One(one) => core::slice::from_ref(one),
            Self::Many(arc) => arc,
        }
    }
}

#[derive(Debug, Clone)]
enum RecoveryStorage {
    Empty,
    Inline { len: u8, sites: [RecoverySite; INLINE_RECOVERY_CAP] },
    Many(Arc<[RecoverySite]>),
}

impl RecoveryStorage {
    fn from_slice(src: &[RecoverySite]) -> Self {
        if src.is_empty() {
            Self::Empty
        } else if src.len() <= INLINE_RECOVERY_CAP {
            let mut sites = [EMPTY_RECOVERY_SITE; INLINE_RECOVERY_CAP];
            sites[..src.len()].copy_from_slice(src);
            Self::Inline { len: src.len() as u8, sites }
        } else {
            Self::Many(Arc::from(src))
        }
    }

    fn from_vec(v: Vec<RecoverySite>) -> Self {
        Self::from_slice(&v)
    }

    #[inline]
    fn as_slice(&self) -> &[RecoverySite] {
        match self {
            Self::Empty => &[],
            Self::Inline { len, sites } => &sites[..usize::from(*len)],
            Self::Many(arc) => arc,
        }
    }
}

#[derive(Debug, Clone)]
struct SlabPcEntry {
    slot_start_off: u32,
    slot_end_off: u32,
    sites: SitesStorage,
    recovery_sites: RecoveryStorage,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PendingSlotRemoval {
    slab_id: usize,
    start_off: u32,
}

#[derive(Debug)]
struct SlabSnapshot {
    entries: Box<[SlabPcEntry]>,
}

/// `Send`-safe owner wrapper around a retired `Box<SlabSnapshot>` raw pointer for QSBR reclamation.
struct RetiredSnapshot(*mut SlabSnapshot);

// SAFETY: Once swapped out of `AtomicSlabDir::snapshot`, a `SlabSnapshot` is immutable and no
// longer reachable by new readers; freeing it once no pre-existing reader remains is sound across
// any thread because `SlabPcEntry` is `Send + Sync`.
unsafe impl Send for RetiredSnapshot {}

impl Drop for RetiredSnapshot {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` came from `Box::into_raw(Box::new(SlabSnapshot { .. }))` and is
            // dropped strictly once after all possible readers have departed.
            let owned = unsafe { Box::from_raw(self.0) };
            drop(owned);
        }
    }
}

impl core::fmt::Debug for RetiredSnapshot {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_tuple("RetiredSnapshot").field(&self.0.addr()).finish()
    }
}

#[repr(align(64))]
#[derive(Debug)]
struct AtomicSlabDir {
    snapshot: AtomicPtr<SlabSnapshot>,
    write_lock: Mutex<()>,
}

impl AtomicSlabDir {
    fn new() -> Self {
        Self { snapshot: AtomicPtr::new(ptr::null_mut()), write_lock: Mutex::new(()) }
    }

    /// Reads the current immutable entry slice while the caller holds `self.write_lock`.
    #[inline]
    fn snapshot_slice_locked<'a>(&self, _guard: &'a MutexGuard<'_, ()>) -> &'a [SlabPcEntry] {
        let cur_ptr = self.snapshot.load(Ordering::Acquire);
        if cur_ptr.is_null() {
            &[]
        } else {
            // SAFETY: `_guard` holds `self.write_lock`, preventing concurrent replacement or
            // reclamation of `cur_ptr` for lifetime `'a`.
            unsafe { &(*cur_ptr).entries }
        }
    }
}

#[repr(C, align(64))]
#[derive(Debug)]
struct HostPcMapInner {
    window_base: usize,
    window_len: usize,
    stride_mask: usize,
    slabs: Box<[AtomicSlabDir]>,
    guard_len: u32,
    slab_capacity: u32,
    stride_shift: u32,
    slab_stride: usize,
    qsbr: Mutex<Option<QsbrDomain>>,
    retired: Mutex<Vec<RetiredSnapshot>>,
}

impl HostPcMapInner {
    fn retire_ptr(&self, old_ptr: *mut SlabSnapshot) {
        if old_ptr.is_null() {
            return;
        }
        let retired = RetiredSnapshot(old_ptr);
        let qsbr_guard = self.qsbr.lock();
        if let Some(qsbr) = qsbr_guard.as_ref().cloned() {
            drop(qsbr_guard);
            let safe_epoch = qsbr.retire_value(retired);
            debug_assert!(safe_epoch > 0, "QSBR retirement epoch must be positive");
        } else {
            // Hold `self.qsbr` across the push into `self.retired` so a concurrent `attach_qsbr`
            // cannot set `Some(qsbr)` and drain `self.retired` before this snapshot lands there.
            self.retired.lock().push(retired);
        }
    }
}

impl Drop for HostPcMapInner {
    fn drop(&mut self) {
        for slab in &self.slabs {
            let ptr = slab.snapshot.swap(ptr::null_mut(), Ordering::AcqRel);
            if !ptr.is_null() {
                // SAFETY: `self` is uniquely owned inside `Drop`; no concurrent reader can hold a
                // reference to any slab snapshot.
                let owned = unsafe { Box::from_raw(ptr) };
                drop(owned);
            }
        }
        self.retired.lock().clear();
    }
}

/// Two-level, lock-free, async-signal-safe per-slab directory mapping raw host RX addresses to
/// [`TrapSiteRecord`]s.
///
/// Cheaply cloneable (`Arc`-backed) so deferred QSBR flush callbacks always retain access to the
/// map without requiring non-`'static` borrows. Both the header and every per-slab atomic slot are
/// 64-byte cache-line aligned to eliminate false sharing across MTTCG workers.
#[repr(align(64))]
#[derive(Debug, Clone)]
pub struct HostPcMap {
    inner: Arc<HostPcMapInner>,
}

impl HostPcMap {
    /// Creates a new [`HostPcMap`] covering `max_slabs` power-of-two-strided slabs starting at
    /// `window_base`.
    ///
    /// # Errors
    /// Returns [`PcMapError::InvalidStride`] or [`PcMapError::WindowOverflow`] on invalid geometry.
    pub fn new(
        window_base: usize,
        slab_stride: usize,
        max_slabs: usize,
        guard_len: usize,
        slab_capacity: usize,
    ) -> Result<Self, PcMapError> {
        let min_span = guard_len
            .checked_mul(2)
            .and_then(|g| g.checked_add(slab_capacity))
            .ok_or(PcMapError::InvalidStride { stride: slab_stride, guard_len, slab_capacity })?;
        let Ok(guard_len_u32) = u32::try_from(guard_len) else {
            return Err(PcMapError::InvalidStride {
                stride: slab_stride,
                guard_len,
                slab_capacity,
            });
        };
        let Ok(slab_capacity_u32) = u32::try_from(slab_capacity) else {
            return Err(PcMapError::InvalidStride {
                stride: slab_stride,
                guard_len,
                slab_capacity,
            });
        };
        if slab_capacity == 0 || !slab_stride.is_power_of_two() || slab_stride < min_span {
            return Err(PcMapError::InvalidStride {
                stride: slab_stride,
                guard_len,
                slab_capacity,
            });
        }
        let total = slab_stride.checked_mul(max_slabs).ok_or(PcMapError::WindowOverflow {
            window_base,
            stride: slab_stride,
            max_slabs,
        })?;
        let _window_end = window_base.checked_add(total).ok_or(PcMapError::WindowOverflow {
            window_base,
            stride: slab_stride,
            max_slabs,
        })?;
        let mut slabs = Vec::with_capacity(max_slabs);
        slabs.resize_with(max_slabs, AtomicSlabDir::new);
        Ok(Self {
            inner: Arc::new(HostPcMapInner {
                window_base,
                window_len: total,
                stride_mask: slab_stride - 1,
                slabs: slabs.into_boxed_slice(),
                guard_len: guard_len_u32,
                slab_capacity: slab_capacity_u32,
                stride_shift: slab_stride.trailing_zeros(),
                slab_stride,
                qsbr: Mutex::new(None),
                retired: Mutex::new(Vec::new()),
            }),
        })
    }

    /// Creates a new [`HostPcMap`] bound to `qsbr` so replaced slab snapshots are reclaimed
    /// automatically once all pinned MTTCG workers complete a quiescent state.
    ///
    /// # Errors
    /// Returns [`PcMapError::InvalidStride`] or [`PcMapError::WindowOverflow`] on invalid geometry.
    pub fn with_qsbr(
        window_base: usize,
        slab_stride: usize,
        max_slabs: usize,
        guard_len: usize,
        slab_capacity: usize,
        qsbr: QsbrDomain,
    ) -> Result<Self, PcMapError> {
        let map = Self::new(window_base, slab_stride, max_slabs, guard_len, slab_capacity)?;
        map.attach_qsbr(qsbr);
        Ok(map)
    }

    /// Attaches a [`QsbrDomain`] for automatic deferred reclamation of superseded slab snapshots
    /// and transfers any previously accumulated retired snapshots into `qsbr`.
    pub fn attach_qsbr(&self, qsbr: QsbrDomain) {
        let mut slot = self.inner.qsbr.lock();
        if let Some(existing) = slot.as_ref() {
            if !existing.same_domain(&qsbr) {
                cit_warn!(
                    "cit: ignoring attempt to replace HostPcMap's attached QsbrDomain with a different domain"
                );
                return;
            }
        } else {
            *slot = Some(qsbr.clone());
        }
        drop(slot);
        let drained: Vec<RetiredSnapshot> = core::mem::take(&mut *self.inner.retired.lock());
        if !drained.is_empty() {
            let safe_epoch = qsbr.retire_value(drained);
            debug_assert!(safe_epoch > 0, "QSBR retirement epoch must be positive");
        }
    }

    /// Moves any retained unattached snapshots into `qsbr` for post-grace-period reclamation,
    /// returning how many snapshots were scheduled.
    pub fn reclaim_retired_via_qsbr(&self, qsbr: &QsbrDomain) -> usize {
        if let Some(existing) = self.inner.qsbr.lock().as_ref() {
            if !existing.same_domain(qsbr) {
                cit_warn!("cit: refusing to reclaim HostPcMap snapshots via a foreign QsbrDomain");
                return 0;
            }
        }
        let drained: Vec<RetiredSnapshot> = core::mem::take(&mut *self.inner.retired.lock());
        let count = drained.len();
        if count > 0 {
            let safe_epoch = qsbr.retire_value(drained);
            debug_assert!(safe_epoch > 0, "QSBR retirement epoch must be positive");
        }
        count
    }

    /// Returns the number of replaced snapshots awaiting reclamation (when no `QsbrDomain` is
    /// attached).
    #[must_use]
    pub fn retired_snapshot_count(&self) -> usize {
        self.inner.retired.lock().len()
    }

    /// Returns the power-of-two virtual-address stride in bytes (`128 KiB` on 4K/16K, `256 KiB` on
    /// 64K hosts for standard `64 KiB` slabs).
    #[inline]
    #[must_use]
    pub fn slab_stride(&self) -> usize {
        self.inner.slab_stride
    }

    /// Returns `slab_stride.trailing_zeros()` used for $O(1)$ slab-index shifting.
    #[inline]
    #[must_use]
    pub fn stride_shift(&self) -> u32 {
        self.inner.stride_shift
    }

    /// Resolves `host_rx_addr` to `(slab_id, offset_in_slab_body)` iff it lies inside the
    /// executable body `[guard_len, guard_len + slab_capacity)` of a valid slab.
    #[inline]
    #[must_use]
    pub fn slab_index_for_addr(&self, host_rx_addr: usize) -> Option<(usize, u32)> {
        let inner = &*self.inner;
        let rel = host_rx_addr.wrapping_sub(inner.window_base);
        if rel >= inner.window_len {
            return None;
        }
        let slab_id = rel >> inner.stride_shift;
        let in_stride = rel & inner.stride_mask;
        let body_off = in_stride.wrapping_sub(inner.guard_len as usize);
        if body_off >= inner.slab_capacity as usize {
            return None;
        }
        // `HostPcMap::new` enforces `slab_capacity <= u32::MAX as usize`.
        Some((slab_id, body_off as u32))
    }

    /// Registers a single [`TrapSiteRecord`] covering `[slot_rx_addr, slot_rx_addr + slot_len)`
    /// inline inside the slab directory with zero per-entry `Vec` or `Box` heap allocation.
    ///
    /// # Errors
    /// Returns [`PcMapError`] if the slot falls outside a single executable slab body, overlaps an
    /// existing slot, or `site.native_end_off` is zero / exceeds `slot_len`.
    pub fn insert_single_site(
        &self,
        slot_rx_addr: usize,
        slot_len: usize,
        site: TrapSiteRecord,
    ) -> Result<(), PcMapError> {
        self.insert_entry_storage(
            slot_rx_addr,
            slot_len,
            SitesStorage::One(site),
            RecoveryStorage::Empty,
        )
    }

    /// Registers sorted trap-site metadata for a compiled slot at `[slot_rx_addr, slot_rx_addr +
    /// slot_len)` via lock-free snapshot swap.
    ///
    /// # Errors
    /// Returns [`PcMapError`] if the slot falls outside a single executable slab body, overlaps an
    /// existing slot, or contains unsorted/out-of-bounds [`TrapSiteRecord`]s.
    pub fn insert_slot(
        &self,
        slot_rx_addr: usize,
        slot_len: usize,
        sites: Vec<TrapSiteRecord>,
    ) -> Result<(), PcMapError> {
        self.insert_entry_storage(
            slot_rx_addr,
            slot_len,
            SitesStorage::from_vec(sites),
            RecoveryStorage::Empty,
        )
    }

    /// Registers sorted trap-site metadata and exact-PC [`RecoverySite`] redirects for a compiled
    /// slot at `[slot_rx_addr, slot_rx_addr + slot_len)` via lock-free snapshot swap.
    ///
    /// Slots with `1..=4` recovery sites are stored inline without allocating an
    /// `Arc<[RecoverySite]>`.
    ///
    /// # Errors
    /// Returns [`PcMapError`] if the slot falls outside a single executable slab body, overlaps an
    /// existing slot, or contains invalid/unsorted [`TrapSiteRecord`] or [`RecoverySite`] entries.
    pub fn insert_slot_with_recovery(
        &self,
        slot_rx_addr: usize,
        slot_len: usize,
        sites: Vec<TrapSiteRecord>,
        recovery_sites: Vec<RecoverySite>,
    ) -> Result<(), PcMapError> {
        self.insert_entry_storage(
            slot_rx_addr,
            slot_len,
            SitesStorage::from_vec(sites),
            RecoveryStorage::from_vec(recovery_sites),
        )
    }

    /// Registers a batch of compiled slots (each with optional trap sites and exact-PC
    /// [`RecoverySite`] redirects), grouping by slab so each touched slab executes **exactly one**
    /// clone-on-write snapshot copy and atomic swap.
    ///
    /// All entries are validated for window bounds, site ordering, intra-batch overlaps, and
    /// overlaps against existing registered entries across all touched slabs before any snapshot is
    /// replaced (all-or-nothing on error).
    ///
    /// # Errors
    /// Returns the first [`PcMapError`] detected, leaving all slab snapshots unchanged.
    pub fn insert_batch_with_recovery(
        &self,
        entries: &[BatchPcEntry<'_>],
    ) -> Result<(), PcMapError> {
        if entries.is_empty() {
            return Ok(());
        }
        let mut prepared: Vec<(usize, SlabPcEntry)> = Vec::with_capacity(entries.len());
        for item in entries {
            let (slab_id, start_off, end_off, slot_len_u32) =
                self.validate_slot_bounds(item.slot_rx_addr, item.slot_len)?;
            validate_sites(item.sites, slot_len_u32)?;
            validate_recovery_sites(item.recovery_sites, slot_len_u32)?;
            prepared.push((
                slab_id,
                SlabPcEntry {
                    slot_start_off: start_off,
                    slot_end_off: end_off,
                    sites: SitesStorage::from_slice(item.sites),
                    recovery_sites: RecoveryStorage::from_slice(item.recovery_sites),
                },
            ));
        }
        prepared.sort_unstable_by_key(|(slab_id, entry)| (*slab_id, entry.slot_start_off));
        for pair in prepared.windows(2) {
            if pair[0].0 == pair[1].0 && pair[0].1.slot_end_off > pair[1].1.slot_start_off {
                return Err(PcMapError::OverlappingSlot {
                    start: pair[1].1.slot_start_off,
                    end: pair[1].1.slot_end_off,
                });
            }
        }
        let first_slab = prepared[0].0;
        let last_slab = prepared[prepared.len() - 1].0;
        if first_slab == last_slab {
            return self.commit_single_slab_batch(first_slab, prepared);
        }
        self.commit_multi_slab_batch(prepared)
    }

    fn validate_slot_bounds(
        &self,
        slot_rx_addr: usize,
        slot_len: usize,
    ) -> Result<(usize, u32, u32, u32), PcMapError> {
        if slot_len == 0 {
            return Err(PcMapError::OutOfWindow { addr: slot_rx_addr, len: slot_len });
        }
        let Some((slab_id, start_off)) = self.slab_index_for_addr(slot_rx_addr) else {
            return Err(PcMapError::OutOfWindow { addr: slot_rx_addr, len: slot_len });
        };
        if slab_id >= self.inner.slabs.len() {
            return Err(PcMapError::OutOfWindow { addr: slot_rx_addr, len: slot_len });
        }
        let end_usize = (start_off as usize)
            .checked_add(slot_len)
            .ok_or(PcMapError::OutOfWindow { addr: slot_rx_addr, len: slot_len })?;
        if end_usize > self.inner.slab_capacity as usize {
            return Err(PcMapError::OutOfWindow { addr: slot_rx_addr, len: slot_len });
        }
        let slot_len_u32 = u32::try_from(slot_len)
            .map_err(|_| PcMapError::OutOfWindow { addr: slot_rx_addr, len: slot_len })?;
        Ok((slab_id, start_off, start_off + slot_len_u32, slot_len_u32))
    }

    fn commit_single_slab_batch(
        &self,
        slab_id: usize,
        prepared: Vec<(usize, SlabPcEntry)>,
    ) -> Result<(), PcMapError> {
        let slab_dir = &self.inner.slabs[slab_id];
        let guard = slab_dir.write_lock.lock();
        let cur_slice = slab_dir.snapshot_slice_locked(&guard);
        check_sorted_no_overlap(cur_slice, &prepared)?;
        let merged = merge_sorted_entries(cur_slice, prepared.into_iter().map(|(_, e)| e));
        let new_ptr = Box::into_raw(Box::new(SlabSnapshot { entries: merged }));
        let old_ptr = slab_dir.snapshot.swap(new_ptr, Ordering::AcqRel);
        self.inner.retire_ptr(old_ptr);
        Ok(())
    }

    fn commit_multi_slab_batch(
        &self,
        prepared: Vec<(usize, SlabPcEntry)>,
    ) -> Result<(), PcMapError> {
        let mut groups: Vec<(usize, usize, MutexGuard<'_, ()>)> = Vec::new();
        let mut idx = 0_usize;
        // Acquire per-slab `write_lock`s in strictly ascending `slab_id` order (deadlock-free) and
        // reject any overlap before publishing any snapshot.
        while idx < prepared.len() {
            let slab_id = prepared[idx].0;
            let start = idx;
            while idx < prepared.len() && prepared[idx].0 == slab_id {
                idx += 1;
            }
            let slab_dir = &self.inner.slabs[slab_id];
            let guard = slab_dir.write_lock.lock();
            let cur_slice = slab_dir.snapshot_slice_locked(&guard);
            check_sorted_no_overlap(cur_slice, &prepared[start..idx])?;
            groups.push((slab_id, idx - start, guard));
        }
        let mut iter = prepared.into_iter();
        for (slab_id, count, guard) in groups {
            let slab_dir = &self.inner.slabs[slab_id];
            let cur_slice = slab_dir.snapshot_slice_locked(&guard);
            let merged = merge_sorted_entries(cur_slice, iter.by_ref().take(count).map(|(_, e)| e));
            let new_ptr = Box::into_raw(Box::new(SlabSnapshot { entries: merged }));
            let old_ptr = slab_dir.snapshot.swap(new_ptr, Ordering::AcqRel);
            self.inner.retire_ptr(old_ptr);
        }
        Ok(())
    }

    fn insert_entry_storage(
        &self,
        slot_rx_addr: usize,
        slot_len: usize,
        sites: SitesStorage,
        recovery_sites: RecoveryStorage,
    ) -> Result<(), PcMapError> {
        let (slab_id, start_off, end_off, slot_len_u32) =
            self.validate_slot_bounds(slot_rx_addr, slot_len)?;
        validate_sites(sites.as_slice(), slot_len_u32)?;
        validate_recovery_sites(recovery_sites.as_slice(), slot_len_u32)?;

        let slab_dir = &self.inner.slabs[slab_id];
        let guard = slab_dir.write_lock.lock();
        let cur_slice = slab_dir.snapshot_slice_locked(&guard);
        let pos = cur_slice.partition_point(|e| e.slot_start_off < start_off);
        if pos > 0 && cur_slice[pos - 1].slot_end_off > start_off {
            return Err(PcMapError::OverlappingSlot { start: start_off, end: end_off });
        }
        if pos < cur_slice.len() && cur_slice[pos].slot_start_off < end_off {
            return Err(PcMapError::OverlappingSlot { start: start_off, end: end_off });
        }
        let mut next = Vec::with_capacity(cur_slice.len() + 1);
        next.extend_from_slice(&cur_slice[..pos]);
        next.push(SlabPcEntry {
            slot_start_off: start_off,
            slot_end_off: end_off,
            sites,
            recovery_sites,
        });
        next.extend_from_slice(&cur_slice[pos..]);
        let new_ptr = Box::into_raw(Box::new(SlabSnapshot { entries: next.into_boxed_slice() }));
        let old_ptr = slab_dir.snapshot.swap(new_ptr, Ordering::AcqRel);
        self.inner.retire_ptr(old_ptr);
        Ok(())
    }

    /// Removes trap-site metadata for the slot starting at `slot_rx_addr` via snapshot swap.
    pub fn remove_slot(&self, slot_rx_addr: usize) -> bool {
        let Some((slab_id, start_off)) = self.slab_index_for_addr(slot_rx_addr) else {
            return false;
        };
        let Some(slab_dir) = self.inner.slabs.get(slab_id) else {
            return false;
        };
        let guard = slab_dir.write_lock.lock();
        let cur_slice = slab_dir.snapshot_slice_locked(&guard);
        if cur_slice.is_empty() {
            return false;
        }
        let Ok(idx) = cur_slice.binary_search_by_key(&start_off, |e| e.slot_start_off) else {
            return false;
        };
        let new_ptr = if cur_slice.len() == 1 {
            ptr::null_mut()
        } else {
            let mut next = Vec::with_capacity(cur_slice.len() - 1);
            next.extend_from_slice(&cur_slice[..idx]);
            next.extend_from_slice(&cur_slice[idx + 1..]);
            Box::into_raw(Box::new(SlabSnapshot { entries: next.into_boxed_slice() }))
        };
        let old_ptr = slab_dir.snapshot.swap(new_ptr, Ordering::AcqRel);
        self.inner.retire_ptr(old_ptr);
        true
    }

    /// Removes trap-site metadata for a batch of slot start addresses, grouping by slab so each
    /// touched slab performs at most one snapshot swap and retirement.
    ///
    /// Returns the number of registered slots actually removed.
    pub fn remove_slots(&self, addrs: &[usize]) -> usize {
        if addrs.is_empty() {
            return 0;
        }
        if addrs.len() == 1 {
            return usize::from(self.remove_slot(addrs[0]));
        }
        let mut pending = Vec::with_capacity(addrs.len());
        for &addr in addrs {
            if let Some((slab_id, start_off)) = self.slab_index_for_addr(addr) {
                pending.push(PendingSlotRemoval { slab_id, start_off });
            }
        }
        if pending.is_empty() {
            return 0;
        }
        pending.sort_unstable_by(|a, b| {
            a.slab_id.cmp(&b.slab_id).then_with(|| a.start_off.cmp(&b.start_off))
        });
        pending.dedup();

        let mut removed_total = 0_usize;
        let mut group_start = 0_usize;
        while group_start < pending.len() {
            let slab_id = pending[group_start].slab_id;
            let mut group_end = group_start + 1;
            while group_end < pending.len() && pending[group_end].slab_id == slab_id {
                group_end += 1;
            }
            removed_total += self.remove_slab_group(slab_id, &pending[group_start..group_end]);
            group_start = group_end;
        }
        removed_total
    }

    fn remove_slab_group(&self, slab_id: usize, group: &[PendingSlotRemoval]) -> usize {
        let Some(slab_dir) = self.inner.slabs.get(slab_id) else {
            return 0;
        };
        let guard = slab_dir.write_lock.lock();
        let cur_slice = slab_dir.snapshot_slice_locked(&guard);
        let matched = count_matching_slots(cur_slice, group);
        if matched == 0 {
            return 0;
        }
        let new_ptr = if matched == cur_slice.len() {
            ptr::null_mut()
        } else {
            let mut next = Vec::with_capacity(cur_slice.len() - matched);
            let mut gi = 0_usize;
            for entry in cur_slice {
                while gi < group.len() && group[gi].start_off < entry.slot_start_off {
                    gi += 1;
                }
                if gi < group.len() && group[gi].start_off == entry.slot_start_off {
                    gi += 1;
                } else {
                    next.push(entry.clone());
                }
            }
            Box::into_raw(Box::new(SlabSnapshot { entries: next.into_boxed_slice() }))
        };
        let old_ptr = slab_dir.snapshot.swap(new_ptr, Ordering::AcqRel);
        self.inner.retire_ptr(old_ptr);
        matched
    }

    /// Removes trap-site metadata for any registered slot overlapping
    /// `[slot_rx_addr, slot_rx_addr + slot_len.max(1))` within the same slab via snapshot swap,
    /// returning the number of removed [`TrapSiteRecord`] slot spans.
    pub fn remove_overlapping_slots(&self, slot_rx_addr: usize, slot_len: usize) -> usize {
        let Some((slab_id, start_off)) = self.slab_index_for_addr(slot_rx_addr) else {
            return 0;
        };
        let Some(slab_dir) = self.inner.slabs.get(slab_id) else {
            return 0;
        };
        let eff_len = u32::try_from(slot_len.max(1)).unwrap_or(u32::MAX);
        let end_off = start_off.saturating_add(eff_len).min(self.inner.slab_capacity);

        let guard = slab_dir.write_lock.lock();
        let cur_slice = slab_dir.snapshot_slice_locked(&guard);
        if !cur_slice
            .iter()
            .any(|entry| entry.slot_start_off < end_off && entry.slot_end_off > start_off)
        {
            return 0;
        }
        let mut next = Vec::with_capacity(cur_slice.len());
        let mut removed = 0_usize;
        for entry in cur_slice {
            if entry.slot_start_off < end_off && entry.slot_end_off > start_off {
                removed += 1;
            } else {
                next.push(entry.clone());
            }
        }
        let new_ptr = if next.is_empty() {
            ptr::null_mut()
        } else {
            Box::into_raw(Box::new(SlabSnapshot { entries: next.into_boxed_slice() }))
        };
        let old_ptr = slab_dir.snapshot.swap(new_ptr, Ordering::AcqRel);
        self.inner.retire_ptr(old_ptr);
        removed
    }

    /// Wait-free, async-signal-safe lookup of the [`TrapSiteRecord`] covering `host_rx_addr` in
    /// $O(1)$ slab shift + $O(\log S)$ slot search + $O(\log K)$ site search with **zero locks**.
    ///
    /// When a [`QsbrDomain`] is attached via [`Self::with_qsbr`] or [`Self::attach_qsbr`], callers
    /// on concurrent threads must hold an active [`crate::QsbrWorkerGuard`] pin for the duration
    /// of this lookup (which guarantees the loaded snapshot stays live throughout the read).
    #[inline]
    #[must_use]
    pub fn lookup(&self, host_rx_addr: usize) -> Option<TrapSiteRecord> {
        let (slab_id, body_off) = self.slab_index_for_addr(host_rx_addr)?;
        let ptr = self.inner.slabs.get(slab_id)?.snapshot.load(Ordering::Acquire);
        if ptr.is_null() {
            return None;
        }
        // SAFETY: `ptr` was published with `AcqRel` from `Box::into_raw(SlabSnapshot)` and is
        // immutable once published. Its lifetime is guaranteed either by the caller's active QSBR
        // worker pin (when attached) or until `HostPcMapInner::drop` (when unattached).
        let dir = unsafe { &(*ptr).entries };
        let idx = dir.partition_point(|e| e.slot_start_off <= body_off).checked_sub(1)?;
        let entry = dir.get(idx)?;
        if body_off >= entry.slot_end_off {
            return None;
        }
        let rel_off = body_off - entry.slot_start_off;
        let sites = entry.sites.as_slice();
        let site_idx = sites.partition_point(|s| s.native_end_off <= rel_off);
        sites.get(site_idx).copied()
    }

    /// Wait-free, async-signal-safe exact-PC lookup returning the absolute host RX address
    /// `slot_rx_base + cold_stub_off` iff `host_rx_addr` matches a registered [`RecoverySite`]
    /// `fault_off` **exactly** (never matches neighboring non-memop instructions).
    ///
    /// Callers on concurrent threads must hold an active [`crate::QsbrWorkerGuard`] pin when a
    /// [`QsbrDomain`] is attached.
    #[inline]
    #[must_use]
    pub fn lookup_recovery(&self, host_rx_addr: usize) -> Option<usize> {
        let (slab_id, body_off) = self.slab_index_for_addr(host_rx_addr)?;
        let ptr = self.inner.slabs.get(slab_id)?.snapshot.load(Ordering::Acquire);
        if ptr.is_null() {
            return None;
        }
        // SAFETY: `ptr` was published with `AcqRel` from `Box::into_raw(SlabSnapshot)` and is
        // immutable once published. Its lifetime is guaranteed either by the caller's active QSBR
        // worker pin (when attached) or until `HostPcMapInner::drop` (when unattached).
        let dir = unsafe { &(*ptr).entries };
        let idx = dir.partition_point(|e| e.slot_start_off <= body_off).checked_sub(1)?;
        let entry = dir.get(idx)?;
        if body_off >= entry.slot_end_off {
            return None;
        }
        let rel_off = body_off - entry.slot_start_off;
        let rec_sites = entry.recovery_sites.as_slice();
        let Ok(site_idx) = rec_sites.binary_search_by_key(&rel_off, |s| s.fault_off) else {
            return None;
        };
        let site = rec_sites.get(site_idx)?;
        let slot_rx_base = host_rx_addr.checked_sub(rel_off as usize)?;
        slot_rx_base.checked_add(site.cold_stub_off as usize)
    }

    /// Clears all per-slab entries (used during stop-the-world code-cache flushes).
    pub fn clear_all(&self) {
        for slab in &self.inner.slabs {
            let _guard = slab.write_lock.lock();
            let old_ptr = slab.snapshot.swap(ptr::null_mut(), Ordering::AcqRel);
            self.inner.retire_ptr(old_ptr);
        }
    }

    /// Clears all entries belonging to `slab_id` if in range.
    pub fn clear_slab(&self, slab_id: usize) {
        if let Some(slab) = self.inner.slabs.get(slab_id) {
            let _guard = slab.write_lock.lock();
            let old_ptr = slab.snapshot.swap(ptr::null_mut(), Ordering::AcqRel);
            self.inner.retire_ptr(old_ptr);
        }
    }
}

fn check_sorted_no_overlap(
    existing: &[SlabPcEntry],
    incoming: &[(usize, SlabPcEntry)],
) -> Result<(), PcMapError> {
    let mut ei = 0_usize;
    let mut ii = 0_usize;
    while ei < existing.len() && ii < incoming.len() {
        let ex = &existing[ei];
        let inc = &incoming[ii].1;
        if ex.slot_end_off <= inc.slot_start_off {
            ei += 1;
        } else if inc.slot_end_off <= ex.slot_start_off {
            ii += 1;
        } else {
            return Err(PcMapError::OverlappingSlot {
                start: inc.slot_start_off,
                end: inc.slot_end_off,
            });
        }
    }
    Ok(())
}

fn merge_sorted_entries(
    existing: &[SlabPcEntry],
    incoming: impl ExactSizeIterator<Item = SlabPcEntry>,
) -> Box<[SlabPcEntry]> {
    let mut merged = Vec::with_capacity(existing.len() + incoming.len());
    let mut ei = 0_usize;
    for inc in incoming {
        while ei < existing.len() && existing[ei].slot_start_off < inc.slot_start_off {
            merged.push(existing[ei].clone());
            ei += 1;
        }
        merged.push(inc);
    }
    merged.extend_from_slice(&existing[ei..]);
    merged.into_boxed_slice()
}

fn count_matching_slots(cur_slice: &[SlabPcEntry], group: &[PendingSlotRemoval]) -> usize {
    let mut matched = 0_usize;
    let mut ei = 0_usize;
    let mut gi = 0_usize;
    while ei < cur_slice.len() && gi < group.len() {
        match cur_slice[ei].slot_start_off.cmp(&group[gi].start_off) {
            core::cmp::Ordering::Less => ei += 1,
            core::cmp::Ordering::Greater => gi += 1,
            core::cmp::Ordering::Equal => {
                matched += 1;
                ei += 1;
                gi += 1;
            }
        }
    }
    matched
}

fn validate_sites(sites: &[TrapSiteRecord], slot_len: u32) -> Result<(), PcMapError> {
    let mut prev_end = 0_u32;
    for site in sites {
        if site.native_end_off <= prev_end || site.native_end_off > slot_len {
            return Err(PcMapError::InvalidSiteOrder);
        }
        prev_end = site.native_end_off;
    }
    Ok(())
}

fn validate_recovery_sites(sites: &[RecoverySite], slot_len: u32) -> Result<(), PcMapError> {
    let mut prev_fault: Option<u32> = None;
    for site in sites {
        if site.cold_stub_off == 0
            || site.cold_stub_off == site.fault_off
            || site.cold_stub_off >= slot_len
            || site.fault_off >= slot_len
        {
            return Err(PcMapError::InvalidRecoverySite);
        }
        if prev_fault.is_some_and(|prev| site.fault_off <= prev) {
            return Err(PcMapError::InvalidRecoverySite);
        }
        prev_fault = Some(site.fault_off);
    }
    Ok(())
}
