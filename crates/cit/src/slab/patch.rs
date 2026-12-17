//! Zero-allocation-fast-path live branch patching, in-place page-run coalescing, and disjoint
//! trap-scrubbing on [`super::backing::SlabBacking`].

use core::ptr;
use core::slice;
use core::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, Ordering};

use rust_alloc::vec::Vec;

use super::backing::SlabBacking;
use super::fill_trap_bytes;
use super::os_map::{
    active_staging_model, flush_icache_after_seal, flush_icache_before_seal, open_rw_for_write,
    page_span_for_range, SlabStagingModel,
};
use crate::alloc::AllocError;
use crate::chaining::{
    encode_atomic_branch_word, xmc_int3, BranchPatchKind, ChainError, HookSiteKind, RawPatchTuple,
    STACK_PATCH_BATCH_CAP,
};
use crate::ffi::{self, SyncCoreOutcome};

#[derive(Clone, Copy)]
struct PreparedPatch {
    abs_off: usize,
    site_rx: usize,
    target_addr: usize,
    pre_word_le: u32,
    kind: BranchPatchKind,
}

impl PreparedPatch {
    const EMPTY: Self = Self {
        abs_off: 0,
        site_rx: 0,
        target_addr: 0,
        pre_word_le: 0,
        kind: BranchPatchKind::X86Rel32,
    };
}

impl SlabBacking {
    /// Validates and atomically patches a group of branch sites residing in this slab under a
    /// single `staging_lock` and coalesced per-page `mprotect` runs (`0` `mprotect`s when
    /// `persistent_rw` is active on `DualVa`).
    ///
    /// Uses stack-allocated buffers with zero heap allocations when
    /// `reqs.len() <= STACK_PATCH_BATCH_CAP` (`16`). Rejects single-VA slabs cleanly (callers must
    /// use [`crate::ChainTargetTable`] indirect chaining rather than stripping `PROT_EXEC` on live
    /// code). Caller issues `sync_core_if_multi_worker` afterward.
    pub(super) fn patch_branches_group_no_membarrier(
        &self,
        reqs: &[RawPatchTuple],
    ) -> Result<(), ChainError> {
        if matches!(active_staging_model(), SlabStagingModel::SingleVaStrictMprotect)
            || ptr::eq(self.rx_ptr, self.rw_ptr)
        {
            return Err(ChainError::Alloc(AllocError::Unsupported(
                "live direct branch patching is unsupported under SingleVaStrictMprotect; \
                 use ChainTargetTable indirect chaining",
            )));
        }
        if reqs.is_empty() {
            return Ok(());
        }
        let page = ffi::page_size();
        let _staging = self.staging_lock.lock();
        if reqs.len() <= STACK_PATCH_BATCH_CAP {
            let n = reqs.len();
            let mut prep_buf = [PreparedPatch::EMPTY; STACK_PATCH_BATCH_CAP];
            let mut run_buf = [(0_usize, 0_usize); STACK_PATCH_BATCH_CAP];
            for (idx, &req) in reqs.iter().enumerate() {
                let item = self.prepare_patch_req(req)?;
                run_buf[idx] = page_span_for_range(self.capacity, item.abs_off, 4, page);
                prep_buf[idx] = item;
            }
            let coalesced = Self::coalesce_runs_in_place(&mut run_buf[..n]);
            self.apply_prepared_patches_locked(&prep_buf[..n], coalesced)
        } else {
            let mut prepared = Vec::with_capacity(reqs.len());
            let mut run_buf = Vec::with_capacity(reqs.len());
            for &req in reqs {
                let item = self.prepare_patch_req(req)?;
                run_buf.push(page_span_for_range(self.capacity, item.abs_off, 4, page));
                prepared.push(item);
            }
            let coalesced = Self::coalesce_runs_in_place(&mut run_buf);
            self.apply_prepared_patches_locked(&prepared, coalesced)
        }
    }

    #[inline]
    fn prepare_patch_req(&self, req: RawPatchTuple) -> Result<PreparedPatch, ChainError> {
        let (slot_off, slot_len, patch_off, kind, target_addr) = req;
        if patch_off.checked_add(4).is_none_or(|end| end > slot_len) {
            return Err(ChainError::OutOfBounds { offset: patch_off, slot_len });
        }
        let abs_off = slot_off
            .checked_add(patch_off)
            .ok_or(ChainError::OutOfBounds { offset: patch_off, slot_len })?;
        if abs_off.checked_add(4).is_none_or(|end| end > self.capacity) {
            return Err(ChainError::OutOfBounds { offset: patch_off, slot_len });
        }
        let site_rx = self.rx_ptr.addr().wrapping_add(abs_off);
        // Validate alignment and signed reach before opening RW or reading/mutating memory.
        let pre_word_le = encode_atomic_branch_word(kind, site_rx, target_addr, 0)?;
        Ok(PreparedPatch { abs_off, site_rx, target_addr, pre_word_le, kind })
    }

    fn apply_prepared_patches_locked(
        &self,
        prepared: &[PreparedPatch],
        coalesced: &[(usize, usize)],
    ) -> Result<(), ChainError> {
        for &(run_off, run_len) in coalesced {
            // SAFETY: `self.staging_lock` is held; `[run_off, run_off + run_len)` is page-aligned
            // and contained within `self.capacity`.
            let rw_guard = unsafe {
                open_rw_for_write(
                    self.rx_ptr,
                    self.rw_ptr,
                    self.capacity,
                    run_off,
                    run_len,
                    self.persistent_rw,
                )?
            };
            let run_end = run_off + run_len;
            let mut dirty_range: Option<(usize, usize)> = None;
            for item in prepared {
                if item.abs_off >= run_off && item.abs_off < run_end {
                    // SAFETY: `item.abs_off` is verified 4-byte aligned inside `run_off..run_end`
                    // within `self.capacity`.
                    let dst_u8 = unsafe { self.rw_ptr.cast::<u8>().add(item.abs_off) };
                    let dst = dst_u8.cast::<u32>();
                    // SAFETY: `dst` points to a valid, 4-byte-aligned, writable word in `rw_ptr`
                    // under `self.staging_lock`.
                    let atomic = unsafe { AtomicU32::from_ptr(dst) };
                    let word_le = match item.kind {
                        BranchPatchKind::X86Rel32 | BranchPatchKind::X86JccRel32 => {
                            item.pre_word_le
                        }
                        BranchPatchKind::Aarch64Branch26 => {
                            let existing = u32::from_le(atomic.load(Ordering::Relaxed));
                            encode_atomic_branch_word(
                                item.kind,
                                item.site_rx,
                                item.target_addr,
                                existing,
                            )?
                        }
                    };
                    atomic.store(word_le, Ordering::Release);
                    let item_end = item.abs_off.saturating_add(core::mem::size_of::<u32>());
                    dirty_range = Some(match dirty_range {
                        Some((start, end)) => (start.min(item.abs_off), end.max(item_end)),
                        None => (item.abs_off, item_end),
                    });
                }
            }
            if let Some((dirty_off, dirty_end)) = dirty_range {
                let dirty_len = dirty_end.saturating_sub(dirty_off);
                // SAFETY: `dirty_off..dirty_end` lies inside the live `rw_ptr` mapping.
                let rw = unsafe { self.rw_ptr.cast::<u8>().add(dirty_off) }.cast_const();
                // SAFETY: `dirty_off..dirty_end` lies inside the live `rx_ptr` mapping.
                let rx = unsafe { self.rx_ptr.cast::<u8>().add(dirty_off) }.cast_const();
                // SAFETY: `[dirty_off, dirty_off + dirty_len)` lies inside both live slab mappings.
                unsafe { flush_icache_before_seal(rw, rx, dirty_len) };
                drop(rw_guard);
                // SAFETY: `[dirty_off, dirty_off + dirty_len)` lies inside the live `rx_ptr` mapping.
                unsafe { flush_icache_after_seal(rx, dirty_len) };
            } else {
                drop(rw_guard);
            }
            if self.should_release_rw_after_patch() {
                let _advised = self.release_rw_staging_range_locked(run_off, run_len);
            }
        }
        Ok(())
    }

    /// Validates and patches one aligned W^X hook/breakpoint site (`u64` on `x86_64`, `u32` on
    /// `aarch64`) under `staging_lock` with zero `PROT_EXEC` teardown on `DualVa` slabs.
    ///
    /// On multi-threaded `x86_64` (`!can_skip_cross_core`), executes the Intel SDM Vol. 3A §8.1.3
    /// 3-barrier `INT3` cross-modifying-code protocol via [`xmc_int3::run_x86_xmc_protocol`].
    pub(super) fn patch_hook_word_synced(
        &self,
        (slot_off, slot_len, patch_off): (usize, usize, usize),
        kind: HookSiteKind,
        word_le: u64,
        can_skip_cross_core: bool,
    ) -> Result<SyncCoreOutcome, ChainError> {
        let (abs_off, site_rx, width) =
            self.validate_hook_patch_site(slot_off, slot_len, patch_off, kind)?;
        if matches!(kind, HookSiteKind::X86CallRel32Qword) && !can_skip_cross_core {
            return self.patch_x86_hook_word_xmc(abs_off, site_rx, word_le);
        }
        let (run_off, run_len) =
            page_span_for_range(self.capacity, abs_off, width, ffi::page_size());
        let _staging = self.staging_lock.lock();
        // SAFETY: `self.staging_lock` is held and `[run_off, run_off + run_len)` is page-aligned
        // inside `self.capacity`.
        let rw_guard = unsafe {
            open_rw_for_write(
                self.rx_ptr,
                self.rw_ptr,
                self.capacity,
                run_off,
                run_len,
                self.persistent_rw,
            )?
        };
        // SAFETY: `abs_off` is verified `width`-byte aligned inside `run_off..run_off + run_len`.
        let dst_u8 = unsafe { self.rw_ptr.cast::<u8>().add(abs_off) };
        match kind {
            HookSiteKind::X86CallRel32Qword => {
                // SAFETY: `dst_u8` is 8-byte aligned and writable inside `rw_ptr`.
                let atomic = unsafe { AtomicU64::from_ptr(dst_u8.cast::<u64>()) };
                atomic.store(word_le, Ordering::Release);
            }
            HookSiteKind::Aarch64BlImm26 => {
                // SAFETY: `dst_u8` is 4-byte aligned and writable inside `rw_ptr`.
                let atomic = unsafe { AtomicU32::from_ptr(dst_u8.cast::<u32>()) };
                atomic.store(word_le as u32, Ordering::Release);
            }
        }
        // SAFETY: `abs_off..abs_off + width` lies inside live `rw_ptr` and `rx_ptr`.
        let rw = unsafe { self.rw_ptr.cast::<u8>().add(abs_off) }.cast_const();
        // SAFETY: `abs_off..abs_off + width` lies inside live `rx_ptr`.
        let rx = unsafe { self.rx_ptr.cast::<u8>().add(abs_off) }.cast_const();
        // SAFETY: `[abs_off, abs_off + width)` lies inside both live slab mappings.
        unsafe { flush_icache_before_seal(rw, rx, width) };
        drop(rw_guard);
        // SAFETY: `[abs_off, abs_off + width)` lies inside the live `rx_ptr` mapping.
        unsafe { flush_icache_after_seal(rx, width) };
        if self.should_release_rw_after_patch() {
            let _advised = self.release_rw_staging_range_locked(run_off, run_len);
        }
        // SAFETY: I-cache maintenance already completed above before sealing.
        unsafe { ffi::sync_core_if_multi_worker(None, can_skip_cross_core) }
            .map_err(ChainError::CoreSync)
    }

    fn validate_hook_patch_site(
        &self,
        slot_off: usize,
        slot_len: usize,
        patch_off: usize,
        kind: HookSiteKind,
    ) -> Result<(usize, usize, usize), ChainError> {
        if matches!(active_staging_model(), SlabStagingModel::SingleVaStrictMprotect)
            || ptr::eq(self.rx_ptr, self.rw_ptr)
        {
            return Err(ChainError::Alloc(AllocError::Unsupported(
                "live hook-site patching is unsupported under SingleVaStrictMprotect",
            )));
        }
        let width = kind.word_bytes();
        let align_mask = width - 1;
        if patch_off.checked_add(width).is_none_or(|end| end > slot_len) {
            return Err(ChainError::OutOfBounds { offset: patch_off, slot_len });
        }
        let abs_off = slot_off
            .checked_add(patch_off)
            .ok_or(ChainError::OutOfBounds { offset: patch_off, slot_len })?;
        if abs_off.checked_add(width).is_none_or(|end| end > self.capacity) {
            return Err(ChainError::OutOfBounds { offset: patch_off, slot_len });
        }
        let site_rx = self.rx_ptr.addr().wrapping_add(abs_off);
        if (site_rx & align_mask) != 0 {
            return Err(ChainError::UnalignedSite { site_addr: site_rx, target_addr: 0 });
        }
        Ok((abs_off, site_rx, width))
    }

    fn patch_x86_hook_word_xmc(
        &self,
        abs_off: usize,
        site_rx: usize,
        new_word_le: u64,
    ) -> Result<SyncCoreOutcome, ChainError> {
        xmc_int3::ensure_sigtrap_handler_available()?;
        let width = xmc_int3::X86_HOOK_WORD_BYTES;
        let (run_off, run_len) =
            page_span_for_range(self.capacity, abs_off, width, ffi::page_size());
        let _staging = self.staging_lock.lock();
        if self.xmc_rx_range_slot.load(Ordering::Acquire) == usize::MAX {
            let rx_start = self.rx_ptr.addr();
            let rx_end = rx_start.saturating_add(self.capacity);
            let slot_idx = xmc_int3::register_xmc_rx_range(rx_start, rx_end)?;
            self.xmc_rx_range_slot.store(slot_idx, Ordering::Release);
        }
        // SAFETY: `abs_off` is 8-byte aligned inside permanently readable `rx_ptr` under `staging_lock`.
        let old_word_le = unsafe {
            let ptr = self.rx_ptr.cast::<u8>().add(abs_off).cast::<u64>().cast_const();
            u64::from_le(ptr.read_volatile())
        };
        // SAFETY: `self.staging_lock` is held and `[run_off, run_off + run_len)` is page-aligned
        // inside `self.capacity`.
        let rw_guard = unsafe {
            open_rw_for_write(
                self.rx_ptr,
                self.rw_ptr,
                self.capacity,
                run_off,
                run_len,
                self.persistent_rw,
            )?
        };
        // SAFETY: `abs_off..abs_off + 8` lies inside the live writable `rw_ptr` mapping.
        let dst_u8 = unsafe { self.rw_ptr.cast::<u8>().add(abs_off) };
        // SAFETY: `abs_off..abs_off + 8` lies inside the live `rx_ptr` mapping.
        let rx_u8 = unsafe { self.rx_ptr.cast::<u8>().add(abs_off) }.cast_const();
        // SAFETY: `dst_u8` points to 8 valid writable bytes inside `rw_ptr` under `staging_lock`.
        let bytes: &[AtomicU8; xmc_int3::X86_HOOK_WORD_BYTES] =
            unsafe { &*dst_u8.cast::<[AtomicU8; xmc_int3::X86_HOOK_WORD_BYTES]>() };
        let result = xmc_int3::run_x86_xmc_protocol(
            bytes,
            site_rx,
            old_word_le,
            new_word_le,
            |len| {
                // SAFETY: `[abs_off, abs_off + len)` lies inside both live slab mappings.
                unsafe { flush_icache_before_seal(dst_u8.cast_const(), rx_u8, len) };
            },
            || {
                // SAFETY: range flush already ran immediately prior to each XMC barrier.
                unsafe { ffi::sync_core_all_threads(None) }
            },
        );
        drop(rw_guard);
        // SAFETY: `[abs_off, abs_off + width)` lies inside the live `rx_ptr` mapping.
        unsafe { flush_icache_after_seal(rx_u8, width) };
        if self.should_release_rw_after_patch() {
            let _advised = self.release_rw_staging_range_locked(run_off, run_len);
        }
        result
    }

    /// Filters out zero-length spans, sorts by offset, and merges adjacent or overlapping
    /// `(offset, len)` ranges in place with zero heap allocation.
    pub(super) fn coalesce_runs_in_place(buf: &mut [(usize, usize)]) -> &[(usize, usize)] {
        let mut valid = 0_usize;
        for i in 0..buf.len() {
            if buf[i].1 > 0 {
                buf[valid] = buf[i];
                valid += 1;
            }
        }
        if valid <= 1 {
            return &buf[..valid];
        }
        let active = &mut buf[..valid];
        active.sort_unstable_by_key(|&(off, _)| off);
        let mut write = 0_usize;
        for read in 1..active.len() {
            let (off, len) = active[read];
            let last_end = active[write].0.saturating_add(active[write].1);
            if last_end >= off {
                let new_end = last_end.max(off.saturating_add(len));
                active[write].1 = new_end - active[write].0;
            } else {
                write += 1;
                active[write] = (off, len);
            }
        }
        &active[..=write]
    }

    pub(super) fn coalesce_contiguous_runs(runs: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut buf = runs.to_vec();
        let len = Self::coalesce_runs_in_place(&mut buf).len();
        buf.truncate(len);
        buf
    }

    pub(super) fn scrub_slot_runs(&self, runs: &[(usize, usize)]) -> Result<(), AllocError> {
        // Open RW protection per disjoint coalesced run so intervening live pages are never
        // toggled on single-VA strict-`mprotect` targets; on `DualVa` without `persistent_rw`,
        // coalesce adjacent OS pages of the non-executable RW view while scrubbing only the exact
        // freed byte runs.
        if Self::runs_are_sorted_disjoint(runs) {
            return self.scrub_normalized_runs_locked(runs);
        }
        if runs.len() <= STACK_PATCH_BATCH_CAP {
            let mut buf = [(0_usize, 0_usize); STACK_PATCH_BATCH_CAP];
            buf[..runs.len()].copy_from_slice(runs);
            let coalesced = Self::coalesce_runs_in_place(&mut buf[..runs.len()]);
            self.scrub_normalized_runs_locked(coalesced)
        } else {
            let coalesced = Self::coalesce_contiguous_runs(runs);
            self.scrub_normalized_runs_locked(&coalesced)
        }
    }

    #[inline]
    fn runs_are_sorted_disjoint(runs: &[(usize, usize)]) -> bool {
        let mut prev_end: Option<usize> = None;
        for &(off, len) in runs {
            if len == 0 {
                return false;
            }
            if prev_end.is_some_and(|pe| off <= pe) {
                return false;
            }
            prev_end = Some(off.saturating_add(len));
        }
        true
    }

    fn scrub_normalized_runs_locked(&self, coalesced: &[(usize, usize)]) -> Result<(), AllocError> {
        if coalesced.is_empty() {
            return Ok(());
        }
        if matches!(active_staging_model(), SlabStagingModel::DualVa)
            && !self.persistent_rw
            && coalesced.len() > 1
        {
            return self.scrub_dual_va_coalesced_pages_locked(coalesced);
        }
        self.scrub_coalesced_runs_locked(coalesced)
    }

    /// Coalesces OS page spans for `open_rw_for_write` strictly on [`SlabStagingModel::DualVa`]
    /// (where toggling non-executable `rw_ptr` never alters `rx_ptr`) while scrubbing strictly the
    /// exact freed byte runs inside each opened page span.
    fn scrub_dual_va_coalesced_pages_locked(
        &self,
        normalized: &[(usize, usize)],
    ) -> Result<(), AllocError> {
        debug_assert!(matches!(active_staging_model(), SlabStagingModel::DualVa));
        let page = ffi::page_size();
        let mut i = 0_usize;
        while i < normalized.len() {
            let (first_off, first_len) = normalized[i];
            assert!(
                first_off.saturating_add(first_len) <= self.capacity,
                "slab scrub out of bounds: offset={first_off}, len={first_len}, cap={}",
                self.capacity
            );
            let (span_start, first_span_len) =
                page_span_for_range(self.capacity, first_off, first_len, page);
            let mut span_end = span_start + first_span_len;
            let mut j = i + 1;
            while j < normalized.len() {
                let (next_off, next_len) = normalized[j];
                assert!(
                    next_off.saturating_add(next_len) <= self.capacity,
                    "slab scrub out of bounds: offset={next_off}, len={next_len}, cap={}",
                    self.capacity
                );
                let (next_start, next_span_len) =
                    page_span_for_range(self.capacity, next_off, next_len, page);
                if next_start <= span_end {
                    span_end = span_end.max(next_start + next_span_len);
                    j += 1;
                } else {
                    break;
                }
            }
            let span_len = span_end - span_start;
            // SAFETY: `self.staging_lock` held; DualVa `rw_ptr` is disjoint non-executable;
            // only exact freed runs `normalized[i..j]` are written inside `[span_start, span_end)`.
            let rw_guard = unsafe {
                open_rw_for_write(
                    self.rx_ptr,
                    self.rw_ptr,
                    self.capacity,
                    span_start,
                    span_len,
                    false,
                )?
            };
            for &(off, len) in &normalized[i..j] {
                // SAFETY: `[off, off + len)` is a freed run contained inside `[span_start, span_end)`.
                unsafe {
                    let dst = self.rw_ptr.cast::<u8>().add(off);
                    let rx = self.rx_ptr.cast::<u8>().add(off).cast_const();
                    let slice = slice::from_raw_parts_mut(dst, len);
                    fill_trap_bytes(slice, off);
                    flush_icache_before_seal(dst.cast_const(), rx, len);
                }
            }
            drop(rw_guard);
            for &(off, len) in &normalized[i..j] {
                // SAFETY: `[off, off + len)` lies inside `self.rx_ptr`.
                unsafe {
                    let rx = self.rx_ptr.cast::<u8>().add(off).cast_const();
                    flush_icache_after_seal(rx, len);
                }
            }
            if self.should_release_rw_after_patch() {
                let _advised = self.release_rw_staging_range_locked(span_start, span_len);
            }
            i = j;
        }
        Ok(())
    }

    fn scrub_coalesced_runs_locked(&self, coalesced: &[(usize, usize)]) -> Result<(), AllocError> {
        for &(off, len) in coalesced {
            assert!(
                off.saturating_add(len) <= self.capacity,
                "slab scrub out of bounds: offset={off}, len={len}, cap={}",
                self.capacity
            );
            // SAFETY: `self.staging_lock` is held by callers, views are valid for `self.capacity`,
            // and `[off, off + len)` covers only this disjoint freed run.
            let rw_guard = unsafe {
                open_rw_for_write(
                    self.rx_ptr,
                    self.rw_ptr,
                    self.capacity,
                    off,
                    len,
                    self.persistent_rw,
                )?
            };
            // SAFETY: `off + len <= self.capacity` inside the live `rw_ptr` mapping.
            let dst = unsafe { self.rw_ptr.cast::<u8>().add(off) };
            // SAFETY: `off + len <= self.capacity` inside the live `rx_ptr` mapping.
            let rx = unsafe { self.rx_ptr.cast::<u8>().add(off) }.cast_const();
            // SAFETY: `[off, off + len)` is disjoint from all live slots and exclusively writable
            // under `self.staging_lock` and `rw_guard`.
            let slice = unsafe { slice::from_raw_parts_mut(dst, len) };
            fill_trap_bytes(slice, off);
            // SAFETY: `[off, off + len)` lies inside both live slab mappings.
            unsafe { flush_icache_before_seal(dst.cast_const(), rx, len) };
            drop(rw_guard);
            // SAFETY: `[off, off + len)` lies inside the live `rx_ptr` mapping.
            unsafe { flush_icache_after_seal(rx, len) };
        }
        self.release_rw_for_runs_locked(coalesced);
        Ok(())
    }

    fn release_rw_for_runs_locked(&self, normalized: &[(usize, usize)]) {
        if !self.should_release_rw_after_patch() || normalized.is_empty() {
            return;
        }
        let page = ffi::page_size();
        let mut i = 0_usize;
        while i < normalized.len() {
            let (first_off, first_len) = normalized[i];
            let (span_start, first_span_len) =
                page_span_for_range(self.capacity, first_off, first_len, page);
            let mut span_end = span_start + first_span_len;
            let mut j = i + 1;
            while j < normalized.len() {
                let (next_off, next_len) = normalized[j];
                let (next_start, next_span_len) =
                    page_span_for_range(self.capacity, next_off, next_len, page);
                if next_start <= span_end {
                    span_end = span_end.max(next_start + next_span_len);
                    j += 1;
                } else {
                    break;
                }
            }
            let _advised = self.release_rw_staging_range_locked(span_start, span_end - span_start);
            i = j;
        }
    }
}
