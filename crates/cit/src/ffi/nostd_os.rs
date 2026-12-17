//! `#![no_std]` bare-metal implementation of `cit`'s internal `ffi` surface, delegating to
//! [`crate::platform::BareMetalExecOps`].

use core::ffi::c_void;
use core::sync::atomic::{fence, AtomicU64, Ordering};

use crate::alloc::{AllocError, OsError};
use crate::platform::{bare_metal_exec_ops, require_bare_metal_exec_ops, PageProt};

const FALLBACK_PAGE_SIZE: usize = 4096;

static SYNC_CORE_BARRIER_COUNT: AtomicU64 = AtomicU64::new(0);
static SINGLE_WORKER_SYNC_SKIP_COUNT: AtomicU64 = AtomicU64::new(0);

pub use super::{SyncCoreError, SyncCoreOutcome};

/// Returns the active bare-metal OS page size (defaults to `4096` before ops registration).
#[inline]
#[must_use]
pub fn page_size() -> usize {
    bare_metal_exec_ops().map_or(FALLBACK_PAGE_SIZE, |ops| {
        let sz = (ops.page_size)();
        if sz > 0 && sz.is_power_of_two() {
            sz
        } else {
            FALLBACK_PAGE_SIZE
        }
    })
}

/// Returns `true` strictly when a bare-metal backend is registered, reports single-threaded /
/// single-CPU execution, and has never observed multi-thread activity in this runtime.
#[inline]
#[must_use]
pub fn is_process_single_threaded() -> bool {
    if crate::qsbr::process_ever_multi_thread() {
        return false;
    }
    let Some(ops) = bare_metal_exec_ops() else {
        return false;
    };
    let single = (ops.is_single_threaded)();
    if !single {
        crate::qsbr::latch_process_multi_thread();
    }
    single
}

/// Number of cross-core sync barriers executed on this bare-metal runtime.
#[inline]
#[must_use]
pub fn membarrier_sync_core_count() -> u64 {
    SYNC_CORE_BARRIER_COUNT.load(Ordering::Relaxed)
}

/// Number of cross-core sync barriers elided in single-worker mode.
#[inline]
#[must_use]
pub fn single_worker_sync_skip_count() -> u64 {
    SINGLE_WORKER_SYNC_SKIP_COUNT.load(Ordering::Relaxed)
}

/// Issues a runtime-wide core-serializing barrier after patching or unchaining live JIT code.
///
/// When `range` is `Some((rw_ptr, rx_ptr, len))`, always executes [`flush_icache_dual_va`] prior
/// to invoking [`crate::BareMetalExecOps::sync_core`].
///
/// # Errors
/// Returns [`SyncCoreError::UnsupportedPlatform`] when the runtime is not strictly single-threaded
/// and [`crate::BareMetalExecOps::sync_core`] is unavailable or returns `false`.
///
/// # Safety
/// If `range` is `Some((rw_ptr, rx_ptr, len))`, both ranges must be live mapped views referencing
/// the same backing bytes at the time of the call.
#[inline]
pub unsafe fn sync_core_all_threads(
    range: Option<(*const u8, *const u8, usize)>,
) -> Result<SyncCoreOutcome, SyncCoreError> {
    if let Some((rw_ptr, rx_ptr, len)) = range {
        // SAFETY: Forwarded directly from caller's live-mapping contract.
        unsafe {
            flush_icache_dual_va(rw_ptr, rx_ptr, len);
        }
    }
    if let Some(ops) = bare_metal_exec_ops() {
        if (ops.sync_core)() {
            SYNC_CORE_BARRIER_COUNT.fetch_add(1, Ordering::Relaxed);
            return Ok(SyncCoreOutcome::Membarrier);
        }
    }
    fence(Ordering::SeqCst);
    if is_process_single_threaded() {
        super::serialize_local_instruction_stream();
        Ok(SyncCoreOutcome::SingleWorkerSkip)
    } else {
        Err(SyncCoreError::UnsupportedPlatform)
    }
}

/// Executes a cross-core instruction-stream sync barrier unless `can_skip_cross_core` is true,
/// always performing [`flush_icache_dual_va`] when `range` is `Some(...)`.
///
/// # Errors
/// Propagates [`SyncCoreError`] if cross-core serialization is required and fails or is
/// unavailable on a multi-threaded bare-metal runtime.
///
/// # Safety
/// Same live-mapping contract on `range` as [`sync_core_all_threads`].
#[inline]
pub unsafe fn sync_core_if_multi_worker(
    range: Option<(*const u8, *const u8, usize)>,
    can_skip_cross_core: bool,
) -> Result<SyncCoreOutcome, SyncCoreError> {
    if let Some((rw_ptr, rx_ptr, len)) = range {
        // SAFETY: Forwarded directly from caller's live-mapping contract.
        unsafe {
            flush_icache_dual_va(rw_ptr, rx_ptr, len);
        }
    }
    if can_skip_cross_core {
        fence(Ordering::SeqCst);
        SINGLE_WORKER_SYNC_SKIP_COUNT.fetch_add(1, Ordering::Relaxed);
        return Ok(SyncCoreOutcome::SingleWorkerSkip);
    }
    // SAFETY: `range` was already flushed above, so pass `None` to avoid a duplicate flush.
    unsafe { sync_core_all_threads(None) }
}

/// Performs D/I-cache maintenance for writable view `[rw_ptr, rw_ptr + len)` and executable view
/// `[rx_ptr, rx_ptr + len)` via the registered bare-metal hook.
///
/// # Safety
/// Both `[rw_ptr, rw_ptr + len)` and `[rx_ptr, rx_ptr + len)` must be live mapped ranges
/// referencing the same physical code bytes (`rw_ptr == rx_ptr` on single-VA targets).
#[inline]
pub unsafe fn flush_icache_dual_va(rw_ptr: *const u8, rx_ptr: *const u8, len: usize) {
    if len == 0 {
        return;
    }
    fence(Ordering::SeqCst);
    if let Some(ops) = bare_metal_exec_ops() {
        // SAFETY: Forwarded from caller's live-mapping contract.
        unsafe { (ops.flush_icache)(rw_ptr, rx_ptr, len) };
    }
}

/// Allocates `len` page-aligned bytes with strict W^X protection `prot` via `BareMetalExecOps`,
/// validating page alignment fail-closed.
///
/// # Safety
/// Caller owns the returned mapping until released via [`free_pages`].
pub(crate) unsafe fn alloc_pages(
    label: &'static str,
    len: usize,
    prot: PageProt,
) -> Result<*mut c_void, AllocError> {
    let ops = require_bare_metal_exec_ops()?;
    let page = page_size();
    // SAFETY: Caller passes page-aligned non-zero `len`.
    let ptr = unsafe { (ops.alloc_pages)(len, prot) };
    if ptr.is_null() {
        return Err(AllocError::Mmap(label, OsError::ENOMEM));
    }
    if (ptr.addr() & (page - 1)) != 0 {
        // SAFETY: Reclaims the malformed pointer returned by `ops.alloc_pages` before failing closed.
        let rc = unsafe { (ops.free_pages)(ptr, len) };
        if rc != 0 {
            crate::sync::cit_warn!(
                "cit: free_pages({label}) after unaligned alloc failed: errno={rc}"
            );
        }
        return Err(AllocError::Unsupported(
            "BareMetalExecOps::alloc_pages returned a non-page-aligned pointer",
        ));
    }
    Ok(ptr)
}

/// Allocates a disjoint non-executable writable virtual-address alias of `[rx_ptr, rx_ptr + len)`
/// via [`crate::BareMetalDualVaOps`], validating page alignment and non-overlap fail-closed.
///
/// # Safety
/// `[rx_ptr, rx_ptr + len)` must be a live primary mapping obtained from [`alloc_pages`]; caller
/// owns the returned alias until released via [`free_rw_alias`].
pub(crate) unsafe fn alloc_rw_alias(
    label: &'static str,
    rx_ptr: *mut c_void,
    len: usize,
    prot: PageProt,
) -> Result<*mut c_void, AllocError> {
    if prot.is_executable() {
        return Err(AllocError::Unsupported(
            "BareMetalDualVaOps::alloc_rw_alias must never request executable PageProt",
        ));
    }
    let ops = require_bare_metal_exec_ops()?;
    let dual = ops.dual_va.ok_or(AllocError::Unsupported(
        "BareMetalExecOps::dual_va is not configured on this bare-metal backend",
    ))?;
    let page = page_size();
    // SAFETY: Forwarded from caller's live `[rx_ptr, rx_ptr + len)` primary mapping contract.
    let rw_ptr = unsafe { (dual.alloc_rw_alias)(rx_ptr, len, prot) };
    if rw_ptr.is_null() {
        return Err(AllocError::Mmap(label, OsError::ENOMEM));
    }
    let rx_addr = rx_ptr.addr();
    let rw_addr = rw_ptr.addr();
    let unaligned = (rw_addr & (page - 1)) != 0;
    let overlaps = rw_addr < rx_addr.saturating_add(len) && rx_addr < rw_addr.saturating_add(len);
    if unaligned || overlaps {
        // SAFETY: Reclaims the invalid alias mapping before failing closed.
        let rc = unsafe { (dual.free_rw_alias)(rw_ptr, len) };
        if rc != 0 {
            crate::sync::cit_warn!(
                "cit: free_rw_alias({label}) after invalid alias failed: errno={rc}"
            );
        }
        return Err(AllocError::Unsupported(
            "BareMetalDualVaOps::alloc_rw_alias returned an unaligned or overlapping pointer",
        ));
    }
    Ok(rw_ptr)
}

/// Updates strict W^X protection on `[ptr, ptr + len)` via `BareMetalExecOps`.
///
/// # Safety
/// `[ptr, ptr + len)` must be a live page-aligned mapping obtained from [`alloc_pages`] or
/// [`alloc_rw_alias`].
pub(crate) unsafe fn protect_pages(
    label: &'static str,
    ptr: *mut c_void,
    len: usize,
    prot: PageProt,
) -> Result<(), AllocError> {
    let ops = require_bare_metal_exec_ops()?;
    // SAFETY: Forwarded from caller's live page-aligned mapping contract.
    let rc = unsafe { (ops.protect_pages)(ptr, len, prot) };
    if rc != 0 {
        return Err(AllocError::Mmap(label, OsError::from_raw_os_error(rc)));
    }
    Ok(())
}

/// Releases `[ptr, ptr + len)` back to the bare-metal page backend.
///
/// # Safety
/// `[ptr, ptr + len)` must have been allocated via [`alloc_pages`] and freed at most once.
pub(crate) unsafe fn free_pages(label: &'static str, ptr: *mut c_void, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    if let Some(ops) = bare_metal_exec_ops() {
        // SAFETY: Forwarded from caller's exclusive ownership contract.
        let rc = unsafe { (ops.free_pages)(ptr, len) };
        if rc != 0 {
            crate::sync::cit_warn!("cit: free_pages({label}) failed: errno={rc}");
        }
    }
}

/// Releases a dual-VA non-executable alias `[rw_ptr, rw_ptr + len)` via
/// [`crate::BareMetalDualVaOps::free_rw_alias`].
///
/// # Safety
/// `[rw_ptr, rw_ptr + len)` must have been allocated via [`alloc_rw_alias`] and freed at most once.
pub(crate) unsafe fn free_rw_alias(label: &'static str, rw_ptr: *mut c_void, len: usize) {
    if rw_ptr.is_null() || len == 0 {
        return;
    }
    if let Some(ops) = bare_metal_exec_ops() {
        if let Some(dual) = ops.dual_va {
            // SAFETY: Forwarded from caller's exclusive alias-ownership contract.
            let rc = unsafe { (dual.free_rw_alias)(rw_ptr, len) };
            if rc != 0 {
                crate::sync::cit_warn!("cit: free_rw_alias({label}) failed: errno={rc}");
            }
        }
    }
}

/// Invokes the optional bare-metal physical-page decommit hook on a sealed `PageProt::None` range.
///
/// # Safety
/// `[ptr, ptr + len)` must be a page-aligned range already sealed to [`PageProt::None`] inside a
/// live contiguous VA window reservation.
pub(crate) unsafe fn decommit_pages(label: &'static str, ptr: *mut c_void, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    if let Some(ops) = bare_metal_exec_ops() {
        if let Some(decommit) = ops.decommit_pages {
            // SAFETY: Forwarded from caller's sealed VA-window slot contract.
            let rc = unsafe { decommit(ptr, len) };
            if rc != 0 {
                crate::sync::cit_warn!("cit: decommit_pages({label}) failed: errno={rc}");
            }
        }
    }
}
