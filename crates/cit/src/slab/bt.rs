//! Binary-translation extensions on [`JitPageArena`] and [`ExecutableSlabSlot`]:
//! - Contiguous power-of-two-strided VA windows (`with_va_window`, `RT-04`)
//! - Atomic W^X-preserving live branch patching (`patch_branch_atomic`, `RT-03`, `RT-13`)
//! - QSBR-coordinated stop-the-world `code_cache_flush()` (`RT-05`)

use core::convert::Infallible;
use core::hash::Hash;
use core::sync::atomic::{fence, Ordering};
use core::time::Duration;

use rust_alloc::sync::Arc;
use rust_alloc::vec::Vec;

use super::va_window::VaWindow;
use super::{
    checked_align_up, slot_alignment, ArenaBudgetTracker, ArenaState, ExecutableSlabSlot,
    JitPageArena, ReservePolicy, ReservedPooledSpan, SlotLease, SLAB_SIZE,
};
use crate::alloc::{AllocError, InitError};
use crate::chaining::{BranchPatchKind, ChainError, ReverseChainList, UnchainReport, WxPatchMode};
use crate::ffi::{self, SyncCoreOutcome};
use crate::pc_map::{HostPcMap, PcMapError};
use crate::qsbr::{current_thread_tag, QsbrDomain, QsbrTimeout};
use crate::sandbox::FunctionKind;
use crate::sync::{cit_warn, Mutex};

pub use super::va_window::{VaWindowInfo, DEFAULT_FLUSH_HIGH_WATER_BPS};

/// Placement tier guiding [`JitPageArena`] active-slab colocation for L1i and iTLB locality.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum SlabPoolClass {
    /// Hot/optimizing-tier code (e.g. Tier-2 loops and superblocks).
    ///
    /// Allocates from a dedicated active bump slab separate from [`Self::Cold`] and skips
    /// fragmented `retired_slabs` holes so hot regions stay contiguous in L1i and iTLB pages.
    Hot,
    /// Default/cold/baseline code (e.g. Tier-1 blocks, one-shot stubs, and cold helpers).
    ///
    /// Reuses freed spans in both the cold active slab and retired slabs before mapping a new OS
    /// slab.
    #[default]
    Cold,
}

/// Summary returned by [`JitPageArena::code_cache_flush`] and its bounded-timeout variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlushReport {
    /// Number of caller-supplied [`ExecutableSlabSlot`]s revoked and scheduled for drop.
    pub slots_retired: usize,
    /// Number of deferred QSBR reclamation callbacks executed during the flush grace period.
    pub reclaimed_tasks: usize,
    /// VA-window occupancy in basis points (`0..=10_000`) immediately before flushing (`0` if
    /// unwindowed).
    pub occupancy_bps_before: u32,
    /// VA-window occupancy in basis points (`0..=10_000`) immediately after flushing (`0` if
    /// unwindowed).
    pub occupancy_bps_after: u32,
    /// Number of OS slabs still alive after the flush (`0` if no external slot clones survived).
    pub live_slabs_after: usize,
}

impl ExecutableSlabSlot {
    /// Atomically patches a single 4-byte aligned exit branch site inside this live slot without
    /// ever creating an RWX mapping (`RT-03`, `RT-13`), flushing instruction caches and issuing
    /// Linux `membarrier(PRIVATE_EXPEDITED_SYNC_CORE)` whenever more than one reader thread could
    /// observe the slot (automatically eliding the cross-CPU `membarrier` syscall on single-worker
    /// isolated arenas/QSBR domains).
    ///
    /// # Errors
    /// Returns [`ChainError`] if `patch_offset + 4 > self.len()`, the patch site or target lacks
    /// mandatory 4-byte alignment, the displacement overflows architecture reach, or OS page
    /// protection fails in [`WxPatchMode::StrictSeal`].
    pub fn patch_branch_atomic(
        &self,
        patch_offset: usize,
        kind: BranchPatchKind,
        target_rx_addr: usize,
    ) -> Result<SyncCoreOutcome, ChainError> {
        let req = [(self.lease.slot_offset, self.lease.len, patch_offset, kind, target_rx_addr)];
        self.lease.slab.patch_branches_group_no_membarrier(&req)?;
        let can_skip = self.can_skip_cross_core_sync(None);
        // SAFETY: I-cache maintenance already ran inside `patch_branches_group_no_membarrier`.
        unsafe { ffi::sync_core_if_multi_worker(None, can_skip) }.map_err(ChainError::CoreSync)
    }

    /// Variant of [`Self::patch_branch_atomic`] consulting an explicit [`QsbrDomain`] to determine
    /// whether cross-CPU `membarrier(PRIVATE_EXPEDITED_SYNC_CORE)` can be elided.
    ///
    /// # Errors
    /// Same validation and W^X errors as [`Self::patch_branch_atomic`].
    pub fn patch_branch_atomic_with_qsbr(
        &self,
        patch_offset: usize,
        kind: BranchPatchKind,
        target_rx_addr: usize,
        qsbr: &QsbrDomain,
    ) -> Result<SyncCoreOutcome, ChainError> {
        let req = [(self.lease.slot_offset, self.lease.len, patch_offset, kind, target_rx_addr)];
        self.lease.slab.patch_branches_group_no_membarrier(&req)?;
        let can_skip = self.can_skip_cross_core_sync(Some(qsbr));
        // SAFETY: I-cache maintenance already ran inside `patch_branches_group_no_membarrier`.
        unsafe { ffi::sync_core_if_multi_worker(None, can_skip) }.map_err(ChainError::CoreSync)
    }

    /// Reads an aligned little-endian `u32` at `offset` inside this slot with `Acquire` ordering
    /// (data-race-free counterpart to [`Self::patch_branch_atomic`]).
    #[inline]
    #[must_use]
    pub fn read_u32_atomic(&self, offset: usize) -> Option<u32> {
        if offset.checked_add(4).is_none_or(|end| end > self.lease.len) {
            return None;
        }
        self.lease.slab.read_u32_atomic(self.lease.slot_offset.checked_add(offset)?)
    }

    /// Immediately revokes this slot's forward-edge CFI handle in CPT + `fast_cpt` *without*
    /// trap-scrubbing the code bytes (used before queuing the slot into [`QsbrDomain`]).
    pub fn revoke_handle_only(&self) -> bool {
        self.lease.slab.revoke_handle_only(self.lease.handle)
    }

    /// Returns the slab index inside the owning contiguous VA window, or `None` if allocated from
    /// an unwindowed arena.
    #[inline]
    #[must_use]
    pub fn slab_id(&self) -> Option<u32> {
        self.lease.slab.slab_id()
    }

    /// Returns the total power-of-two virtual-address span backing this slot's slab (including
    /// leading/trailing guard pages and power-of-two tail padding).
    #[inline]
    #[must_use]
    pub fn slab_va_stride_bytes(&self) -> usize {
        self.lease.slab.span_total_bytes()
    }

    #[inline]
    pub(crate) fn slab_identity(&self) -> usize {
        Arc::as_ptr(&self.lease.slab).addr()
    }

    #[inline]
    pub(crate) fn slot_offset(&self) -> usize {
        self.lease.slot_offset
    }

    pub(crate) fn patch_slab_group_no_membarrier(
        &self,
        reqs: &[(usize, usize, usize, BranchPatchKind, usize)],
    ) -> Result<(), ChainError> {
        self.lease.slab.patch_branches_group_no_membarrier(reqs)
    }

    pub(crate) fn patch_hook_word_atomic(
        &self,
        patch_offset: usize,
        kind: crate::chaining::HookSiteKind,
        word_le: u64,
        qsbr: Option<&QsbrDomain>,
    ) -> Result<ffi::SyncCoreOutcome, ChainError> {
        let can_skip = self.lease.slab.can_skip_cross_core_sync(qsbr);
        self.lease.slab.patch_hook_word_synced(
            (self.lease.slot_offset, self.lease.len, patch_offset),
            kind,
            word_le,
            can_skip,
        )
    }

    #[inline]
    pub(crate) fn can_skip_cross_core_sync(&self, explicit_qsbr: Option<&QsbrDomain>) -> bool {
        self.lease.slab.can_skip_cross_core_sync(explicit_qsbr)
    }
}

impl JitPageArena {
    /// Associates this isolated arena with `qsbr` so [`ExecutableSlabSlot::patch_branch_atomic`]
    /// and [`crate::patch_branches_batched`] query `qsbr`'s exact reader-thread count directly
    /// (allowing independent single-worker arenas in a multi-tenant process to elide cross-CPU
    /// `membarrier(SYNC_CORE)` IPIs).
    pub fn attach_qsbr(&self, qsbr: &QsbrDomain) {
        if let Err(rejected) = self.budget.attached_qsbr.set(qsbr.clone()) {
            if self.budget.attached_qsbr.get().is_some_and(|cur| !cur.same_domain(&rejected)) {
                self.budget.ever_multi_thread.store(true, Ordering::SeqCst);
                cit_warn!(
                    "cit: ignoring attempt to attach a different QsbrDomain to arena; latching multi-thread mode"
                );
            }
        }
    }

    /// Certifies that this isolated arena has at most one OS thread executing its compiled code at
    /// any instant, allowing live branch patches and unchains to bypass the process-wide
    /// [`crate::is_process_single_threaded`] guard and elide `membarrier(PRIVATE_EXPEDITED_SYNC_CORE)`
    /// IPIs when non-executing background threads (e.g. async compiler workers) exist in the process.
    ///
    /// This is a fail-closed no-op on [`JitPageArena::global`] (`owner_thread_tag == 0`) and on any
    /// arena that has already observed un-rebound multi-thread access. Attached and explicit
    /// [`QsbrDomain`] checks remain enforced, so registering more than one QSBR worker (e.g. for
    /// MTTCG) automatically re-enables `membarrier(SYNC_CORE)`.
    ///
    /// # Safety
    /// The caller must guarantee that:
    /// 1. At most one OS thread executes machine code from this arena (via any
    ///    [`ExecutableSlabSlot`] or derived raw `rx_ptr`) at any instant.
    /// 2. Across any `&mut` cross-thread ownership handoff, the previous thread has ceased executing
    ///    code from this arena (with happens-before synchronization) and the new thread calls
    ///    [`Self::bind_single_executor_thread`] before allocating, patching, or executing code.
    pub unsafe fn certify_single_executor_owner(&self) {
        if self.budget.owner_thread_tag.load(Ordering::Acquire) == 0
            || self.budget.ever_multi_thread.load(Ordering::Acquire)
        {
            return;
        }
        self.budget.single_executor_certified.store(true, Ordering::Release);
    }

    /// Rebinds a [`Self::certify_single_executor_owner`]-certified isolated arena's owner thread
    /// tag to the calling OS thread after an exclusive (`&mut`) cross-thread handoff.
    ///
    /// Acts as a no-op when the arena is uncertified, global (`owner_thread_tag == 0`), already
    /// latched multi-threaded, already owned by the calling thread, or has an attached
    /// [`QsbrDomain`] with `online_worker_count() != 0`. Issues a [`Ordering::SeqCst`] fence when
    /// ownership transfers to a different thread; if a concurrent rebind races with this call, the
    /// arena fails closed by latching multi-thread mode permanently.
    pub fn bind_single_executor_thread(&self) {
        if !self.budget.single_executor_certified.load(Ordering::Acquire)
            || self.budget.ever_multi_thread.load(Ordering::Acquire)
        {
            return;
        }
        if self.budget.attached_qsbr.get().is_some_and(|q| q.online_worker_count() != 0) {
            return;
        }
        let cur_tid = current_thread_tag();
        let prev_tid = self.budget.owner_thread_tag.load(Ordering::Acquire);
        if prev_tid == 0 || prev_tid == cur_tid {
            return;
        }
        if self
            .budget
            .owner_thread_tag
            .compare_exchange(prev_tid, cur_tid, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            fence(Ordering::SeqCst);
            ffi::serialize_local_instruction_stream();
        } else {
            self.budget.ever_multi_thread.store(true, Ordering::SeqCst);
        }
    }

    /// Enables or disables automatic `MADV_DONTNEED` release of `DualVa` non-executable `rw_ptr`
    /// staging PTEs whenever an active slab retires or a standalone oversized slab finishes
    /// publication (default `false`).
    ///
    /// On Linux and Android, this halves steady-state `RssShmem` / `VmRSS` for retired `memfd`
    /// slabs (in both [`WxPatchMode::PersistentRw`] and [`WxPatchMode::StrictSeal`]) at the cost
    /// of one `madvise` per retired slab and a minor page fault only if a retired slab is later
    /// patched or reused.
    #[inline]
    pub fn set_release_retired_rw_ptes(&self, enabled: bool) {
        self.budget.auto_release_retired_rw_ptes.store(enabled, Ordering::Release);
    }

    /// Returns whether automatic `rw_ptr` staging PTE release on slab retirement is enabled.
    #[inline]
    #[must_use]
    pub fn release_retired_rw_ptes_enabled(&self) -> bool {
        self.budget.auto_release_retired_rw_ptes.load(Ordering::Acquire)
    }

    /// Releases non-executable `rw_ptr` staging page-table entries (`MADV_DONTNEED`) across all
    /// currently tracked live `DualVa` slabs (active hot/cold cursors and non-expired retired
    /// slabs) on Linux and Android, returning the total byte length advised (`0` on other targets).
    ///
    /// Underlying `MAP_SHARED` `memfd` (`shmem`) backing pages and executable `rx_ptr` PTEs remain
    /// untouched in both [`WxPatchMode::PersistentRw`] and [`WxPatchMode::StrictSeal`]. Subsequent
    /// writes or atomic branch patches transparently re-fault only the touched page.
    pub fn release_rw_staging_ptes(&self) -> usize {
        let slabs = {
            let mut st = self.state.lock();
            let mut live = Vec::with_capacity(st.retired_slabs.len().saturating_add(2));
            if let Some(s) = &st.hot.slab {
                live.push(Arc::clone(s));
            }
            if let Some(s) = &st.cold.slab {
                live.push(Arc::clone(s));
            }
            let mut idx = 0;
            while idx < st.retired_slabs.len() {
                if let Some(s) = st.retired_slabs[idx].upgrade() {
                    live.push(s);
                    idx += 1;
                } else {
                    st.retired_slabs.swap_remove(idx);
                }
            }
            live
        };
        slabs.into_iter().map(|slab| slab.release_rw_staging_ptes()).sum()
    }

    /// Creates an isolated [`JitPageArena`] with a configurable [`WxPatchMode`] (`StrictSeal` vs
    /// `PersistentRw` on `DualVa`).
    #[must_use]
    pub fn with_max_bytes_and_mode(max_bytes: usize, patch_mode: WxPatchMode) -> Self {
        Self {
            state: Mutex::new(ArenaState::new()),
            max_bytes,
            budget: Arc::new(ArenaBudgetTracker::default()),
            va_window: None,
            patch_mode,
        }
    }

    /// Reserves a bounded contiguous `PROT_NONE` VA window (`window_bytes`, e.g. `128 MiB` on
    /// AArch64 for `±128 MiB` `B`/`BL` direct reach, `<= 2 GiB` on x86_64) backing power-of-two-
    /// strided `DualVa` W^X slabs (`0` RWX mappings, [`WxPatchMode::StrictSeal`] default).
    ///
    /// # Errors
    /// Returns [`AllocError`] if `window_bytes` cannot hold at least one guarded power-of-two slab
    /// stride or OS reservation fails.
    pub fn with_va_window(window_bytes: usize) -> Result<Self, AllocError> {
        Self::with_va_window_mode(window_bytes, WxPatchMode::StrictSeal)
    }

    /// Variant of [`Self::with_va_window`] selecting [`WxPatchMode::StrictSeal`] (`--strict-wx`)
    /// or [`WxPatchMode::PersistentRw`] (keeps disjoint non-exec `rw_ptr` writable on `DualVa` to
    /// eliminate per-patch `mprotect` shootdowns while maintaining `0` RWX mappings).
    ///
    /// # Errors
    /// Returns [`AllocError`] if `window_bytes` is smaller than one slab stride or OS mapping fails.
    pub fn with_va_window_mode(
        window_bytes: usize,
        patch_mode: WxPatchMode,
    ) -> Result<Self, AllocError> {
        let slab_cap = SLAB_SIZE.max(ffi::page_size());
        Self::with_va_window_slab_size_and_mode(window_bytes, slab_cap, patch_mode)
    }

    /// Reserves a bounded contiguous `PROT_NONE` VA window with a custom per-slab executable body
    /// capacity `slab_cap` (for example `256 KiB`, `1 MiB`, or `2 MiB`), using
    /// [`WxPatchMode::StrictSeal`].
    ///
    /// `slab_cap` must be a positive multiple of the runtime OS page size and fit inside `u32`.
    /// Allows compiled regions larger than the default `64 KiB` [`SLAB_SIZE`] to live directly
    /// inside the contiguous VA window and cuts [`HostPcMap`] slab directory count proportionally.
    ///
    /// # Errors
    /// Returns [`AllocError`] if `slab_cap` is zero, not page-aligned, exceeds `u32::MAX`, if
    /// `window_bytes` cannot fit at least one power-of-two guarded stride, or if OS mapping fails.
    pub fn with_va_window_slab_size(
        window_bytes: usize,
        slab_cap: usize,
    ) -> Result<Self, AllocError> {
        Self::with_va_window_slab_size_and_mode(window_bytes, slab_cap, WxPatchMode::StrictSeal)
    }

    /// Variant of [`Self::with_va_window_slab_size`] also selecting [`WxPatchMode`].
    ///
    /// # Errors
    /// Same validation and OS mapping errors as [`Self::with_va_window_slab_size`].
    pub fn with_va_window_slab_size_and_mode(
        window_bytes: usize,
        slab_cap: usize,
        patch_mode: WxPatchMode,
    ) -> Result<Self, AllocError> {
        let window = VaWindow::reserve(window_bytes, slab_cap)?;
        let info = window.info();
        let max_bytes = info.max_slabs.saturating_mul(info.slab_capacity);
        Ok(Self {
            state: Mutex::new(ArenaState::new()),
            max_bytes,
            budget: Arc::new(ArenaBudgetTracker::default()),
            va_window: Some(window),
            patch_mode,
        })
    }

    /// Allocates and publishes `code` as [`FunctionKind::JitEntry`] inside the selected
    /// [`SlabPoolClass`] (`Hot` vs `Cold`).
    ///
    /// # Errors
    /// Returns [`AllocError`] if `code` is empty, budget is exceeded, or OS mapping fails.
    pub fn alloc_exec_in_class(
        &self,
        code: &[u8],
        class: SlabPoolClass,
    ) -> Result<ExecutableSlabSlot, AllocError> {
        self.alloc_exec_typed_in_class(code, FunctionKind::JitEntry, class)
    }

    /// Allocates and publishes `code` with an explicit forward-edge CFI `kind` inside `class`.
    ///
    /// # Errors
    /// Returns [`AllocError`] if `code` is empty, `kind` is invalid, budget is exceeded, or OS
    /// mapping fails.
    pub fn alloc_exec_typed_in_class(
        &self,
        code: &[u8],
        kind: FunctionKind,
        class: SlabPoolClass,
    ) -> Result<ExecutableSlabSlot, AllocError> {
        self.alloc_exec_with_class(code.len(), kind, class, |dst, _| dst.copy_from_slice(code))
    }

    /// Reserves a `len`-byte executable slot with `kind` inside `class` and invokes infallible
    /// `init(rw_buf, rx_ptr)` before sealing W^X and flushing instruction caches.
    ///
    /// # Errors
    /// Returns [`AllocError`] if `len == 0`, `kind` is invalid, budget is exceeded, or OS mapping
    /// fails.
    pub fn alloc_exec_with_class<F>(
        &self,
        len: usize,
        kind: FunctionKind,
        class: SlabPoolClass,
        init: F,
    ) -> Result<ExecutableSlabSlot, AllocError>
    where
        F: FnOnce(&mut [u8], *const u8),
    {
        match self.try_alloc_exec_with_class::<Infallible, _>(len, kind, class, |dst, rx| {
            init(dst, rx);
            Ok(())
        }) {
            Ok(slot) => Ok(slot),
            Err(InitError::Alloc(e)) => Err(e),
            Err(InitError::Init(never)) => match never {},
        }
    }

    /// Variant of [`Self::try_alloc_exec_with`] selecting a [`SlabPoolClass`] (`Hot` vs `Cold`) to
    /// colocate hot loops in dedicated contiguous bump slabs.
    ///
    /// # Errors
    /// Returns [`InitError::Alloc`] on allocator/budget failure or [`InitError::Init`] if `init`
    /// fails (after scrubbing and reclaiming the reserved slot).
    pub fn try_alloc_exec_with_class<E, F>(
        &self,
        len: usize,
        kind: FunctionKind,
        class: SlabPoolClass,
        init: F,
    ) -> Result<ExecutableSlabSlot, InitError<E>>
    where
        F: FnOnce(&mut [u8], *const u8) -> Result<(), E>,
    {
        if len == 0 {
            return Err(InitError::Alloc(AllocError::ZeroLen));
        }
        self.budget.observe_caller_thread();
        if !kind.is_valid() {
            return Err(InitError::Alloc(AllocError::Unsupported(
                "cannot allocate slab slot with FunctionKind::Invalid",
            )));
        }
        let aligned_len = checked_align_up(len, slot_alignment())
            .ok_or(InitError::Alloc(AllocError::Unsupported("slab slot length overflow")))?;
        let std_slab_cap = self.pooled_slab_capacity();
        if aligned_len > std_slab_cap {
            let (slab, large_cap) = self.alloc_oversized_slab(aligned_len)?;
            let (entry, handle) = slab.write_single_init(0, len, aligned_len, kind, init)?;
            if self.budget.auto_release_retired_rw_ptes.load(Ordering::Acquire) {
                slab.mark_cursor_sealed();
                slab.release_rw_staging_ptes();
            }
            return Ok(ExecutableSlabSlot {
                lease: Arc::new(SlotLease {
                    entry,
                    handle,
                    slot_offset: 0,
                    len,
                    aligned_len,
                    capacity: large_cap,
                    reclaim_on_drop: false,
                    slab,
                }),
            });
        }
        let policy = ReservePolicy {
            std_slab_cap,
            max_bytes: self.max_bytes,
            budget: &self.budget,
            va_window: self.va_window.as_ref(),
            persistent_rw: matches!(self.patch_mode, WxPatchMode::PersistentRw),
            class,
        };
        let reserved = self.state.lock().reserve_contiguous_span(aligned_len, 1, &policy)?;
        let base_offset = reserved.offset;
        let span = ReservedPooledSpan::new(reserved.slab, base_offset, aligned_len, 1);
        if let Some(prev) = reserved.retired {
            prev.mark_cursor_sealed();
            prev.release_rw_staging_ptes();
        }
        let (entry, handle) =
            span.slab()?.write_single_init(base_offset, len, aligned_len, kind, init)?;
        let slab = span.disarm()?;
        let capacity = slab.capacity;
        Ok(ExecutableSlabSlot {
            lease: Arc::new(SlotLease {
                entry,
                handle,
                slot_offset: base_offset,
                len,
                aligned_len,
                capacity,
                reclaim_on_drop: true,
                slab,
            }),
        })
    }

    /// Returns the configured [`WxPatchMode`] for slabs allocated from this arena.
    #[inline]
    #[must_use]
    pub const fn wx_patch_mode(&self) -> WxPatchMode {
        self.patch_mode
    }

    /// Returns contiguous VA window geometry metadata if constructed via [`Self::with_va_window`].
    #[inline]
    #[must_use]
    pub fn window_info(&self) -> Option<VaWindowInfo> {
        self.va_window.as_ref().map(|w| w.info())
    }

    /// Constructs a [`HostPcMap`] aligned to this arena's contiguous VA window stride and guards.
    ///
    /// Returns `None` if this arena has no contiguous VA window (including the portable standalone
    /// slab-pool fallback on Windows and Apple Silicon `MAP_JIT`).
    ///
    /// # Errors
    /// Propagates [`PcMapError`] if window geometry cannot initialize a map.
    pub fn create_pc_map(&self) -> Option<Result<HostPcMap, PcMapError>> {
        self.va_window.as_ref().filter(|w| w.is_contiguous()).map(|w| w.create_pc_map())
    }

    /// Returns the number of currently allocated slabs inside the contiguous VA window (`0` when
    /// unwindowed).
    #[inline]
    #[must_use]
    pub fn window_allocated_slabs(&self) -> usize {
        self.va_window.as_ref().map_or(0, |w| w.allocated_slabs())
    }

    /// Returns current contiguous VA-window occupancy in basis points (`0..=10_000`, e.g. `9_000`
    /// = `90.00%`; `0` for unwindowed arenas).
    #[inline]
    #[must_use]
    pub fn window_occupancy_bps(&self) -> u32 {
        self.va_window.as_ref().map_or(0, |w| w.occupancy_bps())
    }

    /// Returns `true` when window occupancy meets or exceeds `high_water_bps` (for example
    /// [`DEFAULT_FLUSH_HIGH_WATER_BPS`] = `9_000` for 90%).
    #[inline]
    #[must_use]
    pub fn needs_flush(&self, high_water_bps: u32) -> bool {
        self.va_window.as_ref().is_some_and(|w| w.occupancy_bps() >= high_water_bps)
    }

    /// Performs a stop-the-world / QSBR-coordinated code-cache flush (`RT-05`):
    /// 1. Immediately revokes CPT handles on `slots_to_retire`.
    /// 2. Detaches the arena's active & retired slab references.
    /// 3. Waits for a full QSBR grace period (`qsbr.wait_for_grace_period()`) while keeping
    ///    `slots_to_retire` unscrubbed and `pc_map` entries intact for any online vCPU.
    /// 4. Removes **only** the retired slot addresses from `pc_map` *after* the grace period and
    ///    *before* dropping/recycling the backing slabs (preserving concurrent new allocations and
    ///    avoiding VA-reuse ABA races).
    pub fn code_cache_flush(
        &self,
        slots_to_retire: Vec<ExecutableSlabSlot>,
        qsbr: &QsbrDomain,
        pc_map: Option<&HostPcMap>,
    ) -> FlushReport {
        self.attach_qsbr(qsbr);
        let staged = self.prepare_flush(slots_to_retire);
        let reclaimed_tasks = qsbr.wait_for_grace_period();
        self.complete_flush(staged, pc_map, reclaimed_tasks)
    }

    /// Bounded-timeout variant of [`Self::code_cache_flush`].
    ///
    /// On [`QsbrTimeout`], `pc_map` entries remain intact for still-online workers and both the
    /// retired slots and a cloned `pc_map` handle remain safely deferred inside `qsbr` until a
    /// subsequent grace period completes and evicts them automatically.
    ///
    /// # Errors
    /// Returns [`QsbrTimeout`] if an online worker stays pinned beyond `timeout`.
    pub fn code_cache_flush_timeout(
        &self,
        slots_to_retire: Vec<ExecutableSlabSlot>,
        qsbr: &QsbrDomain,
        pc_map: Option<&HostPcMap>,
        timeout: Duration,
    ) -> Result<FlushReport, QsbrTimeout> {
        self.attach_qsbr(qsbr);
        let staged = self.prepare_flush(slots_to_retire);
        match qsbr.wait_for_grace_period_timeout(timeout) {
            Ok(reclaimed_tasks) => Ok(self.complete_flush(staged, pc_map, reclaimed_tasks)),
            Err(timeout_err) => {
                // `HostPcMap` is `Arc`-backed and cheaply cloneable, so recycled slabs NEVER leak
                // stale PC-map entries even when the grace period finishes after `timeout`.
                defer_staged_flush(staged, pc_map.cloned().map(Arc::new), qsbr);
                Err(timeout_err)
            }
        }
    }

    /// Bounded-timeout flush accepting a shared `Arc<HostPcMap>` so even if [`QsbrTimeout`] fires,
    /// the deferred QSBR callback removes the exact retired slot addresses **strictly after** the
    /// grace period finishes and **strictly before** releasing the backing slabs.
    ///
    /// # Errors
    /// Returns [`QsbrTimeout`] if an online worker stays pinned beyond `timeout`.
    pub fn code_cache_flush_shared_pc_map(
        &self,
        slots_to_retire: Vec<ExecutableSlabSlot>,
        qsbr: &QsbrDomain,
        pc_map: Option<Arc<HostPcMap>>,
        timeout: Duration,
    ) -> Result<FlushReport, QsbrTimeout> {
        self.attach_qsbr(qsbr);
        let staged = self.prepare_flush(slots_to_retire);
        match qsbr.wait_for_grace_period_timeout(timeout) {
            Ok(reclaimed_tasks) => {
                Ok(self.complete_flush(staged, pc_map.as_deref(), reclaimed_tasks))
            }
            Err(timeout_err) => {
                defer_staged_flush(staged, pc_map, qsbr);
                Err(timeout_err)
            }
        }
    }

    /// Convenience wrapper that unchains every tracked incoming edge in `chains` *before* calling
    /// [`Self::code_cache_flush`].
    ///
    /// On unchain failure, revokes forward-edge CPT handles and quarantines `slots_to_retire`
    /// inside `chains` (unscrubbed, unrecycled) rather than synchronously dropping and
    /// trap-scrubbing them while unpatched incoming edges remain active (`RT-03`).
    ///
    /// # Errors
    /// Propagates any [`ChainError`] from [`ReverseChainList::unchain_all`].
    pub fn code_cache_flush_chained<K: Eq + Hash + Clone>(
        &self,
        chains: &ReverseChainList<K>,
        slots_to_retire: Vec<ExecutableSlabSlot>,
        qsbr: &QsbrDomain,
        pc_map: Option<&HostPcMap>,
    ) -> Result<(UnchainReport, FlushReport), ChainError> {
        self.attach_qsbr(qsbr);
        let unchain = match chains.unchain_all_with_qsbr(Some(qsbr)) {
            Ok(report) => report,
            Err(err) => {
                chains.quarantine_slots(slots_to_retire);
                return Err(err);
            }
        };
        let flush = self.code_cache_flush(slots_to_retire, qsbr, pc_map);
        Ok((unchain, flush))
    }

    fn prepare_flush(&self, slots_to_retire: Vec<ExecutableSlabSlot>) -> StagedFlush {
        let occ_before = self.window_occupancy_bps();
        let retired_addrs = slots_to_retire.iter().map(|slot| slot.as_ptr().addr()).collect();
        for slot in &slots_to_retire {
            slot.revoke_handle_only();
        }
        let detached_active = {
            let mut st = self.state.lock();
            st.retired_slabs.clear();
            [st.cold.take(), st.hot.take()]
        };
        self.budget.drain_free_pool();
        StagedFlush {
            occ_before,
            retired_addrs,
            slots_to_retire,
            detached_active,
            budget: Arc::clone(&self.budget),
        }
    }

    fn complete_flush(
        &self,
        staged: StagedFlush,
        pc_map: Option<&HostPcMap>,
        reclaimed_tasks: usize,
    ) -> FlushReport {
        let slots_retired = staged.slots_to_retire.len();
        if let Some(map) = pc_map {
            map.remove_slots(&staged.retired_addrs);
        }
        ExecutableSlabSlot::drop_batch(staged.slots_to_retire);
        drop(staged.detached_active);
        staged.budget.drain_free_pool();
        FlushReport {
            slots_retired,
            reclaimed_tasks,
            occupancy_bps_before: staged.occ_before,
            occupancy_bps_after: self.window_occupancy_bps(),
            live_slabs_after: self.budget.live_slabs.load(Ordering::Acquire),
        }
    }
}

struct StagedFlush {
    occ_before: u32,
    retired_addrs: Vec<usize>,
    slots_to_retire: Vec<ExecutableSlabSlot>,
    detached_active: [Option<Arc<super::backing::SlabBacking>>; 2],
    budget: Arc<super::ArenaBudgetTracker>,
}

fn defer_staged_flush(staged: StagedFlush, pc_map: Option<Arc<HostPcMap>>, qsbr: &QsbrDomain) {
    if staged.slots_to_retire.is_empty() && staged.detached_active.iter().all(Option::is_none) {
        staged.budget.drain_free_pool();
        return;
    }
    qsbr.retire(move || {
        if let Some(map) = pc_map {
            map.remove_slots(&staged.retired_addrs);
        }
        ExecutableSlabSlot::drop_batch(staged.slots_to_retire);
        drop(staged.detached_active);
        staged.budget.drain_free_pool();
    });
}
