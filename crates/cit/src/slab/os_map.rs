//! OS virtual-memory mapping, W^X staging guards, and dual-VA vs. single-VA cache-flush
//! primitives backing [`super::backing::SlabBacking`].

use core::ffi::c_void;
#[cfg(feature = "std")]
use core::ptr;
#[cfg(feature = "std")]
use std::io;

use super::checked_align_up;
use super::SLOT_ALIGN;
use crate::alloc::AllocError;
use crate::ffi;
#[cfg(not(feature = "std"))]
use crate::platform::PageProt;
#[cfg(not(all(feature = "std", target_os = "macos", target_arch = "aarch64")))]
use crate::sync::cit_fatal;
#[cfg(feature = "std")]
use crate::sync::cit_warn;

/// Compile-time W^X staging model selected for [`super::backing::SlabBacking`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SlabStagingModel {
    /// Disjoint RW staging and RX execution virtual addresses (`linux`, `android`, `freebsd`,
    /// `windows`): toggling protection on `rw_ptr` never alters `rx_ptr`.
    DualVa,
    /// Apple Silicon `MAP_JIT` with hardware per-thread APRR write/execute switching
    /// (`aarch64-apple-darwin`): write mode affects only the calling thread.
    PerThreadAprr,
    /// Single shared virtual address (`rw_ptr == rx_ptr`) toggled process-wide via `mprotect`
    /// (`x86_64-apple-darwin`, `openbsd`, `netbsd`, `dragonfly`, `illumos`, `solaris`).
    /// Independent slots are aligned to whole OS pages so toggling one slot never revokes
    /// `PROT_EXEC` on a live sibling slot running concurrently on another thread.
    SingleVaStrictMprotect,
}

impl SlabStagingModel {
    /// Returns the compile-time W^X staging model active for the current compilation target.
    #[inline]
    #[must_use]
    pub(super) const fn for_current_target() -> Self {
        if cfg!(all(
            feature = "std",
            any(
                target_os = "linux",
                target_os = "android",
                target_os = "freebsd",
                target_os = "windows"
            )
        )) {
            Self::DualVa
        } else if cfg!(all(feature = "std", target_os = "macos", target_arch = "aarch64")) {
            Self::PerThreadAprr
        } else {
            Self::SingleVaStrictMprotect
        }
    }

    /// Returns the required slot alignment in bytes for this staging model given `page_size`.
    #[inline]
    #[must_use]
    pub(super) const fn slot_alignment_for_page_size(self, page_size: usize) -> usize {
        match self {
            Self::DualVa | Self::PerThreadAprr => SLOT_ALIGN,
            Self::SingleVaStrictMprotect => {
                if page_size > SLOT_ALIGN {
                    page_size
                } else {
                    SLOT_ALIGN
                }
            }
        }
    }
}

/// Active compile-time W^X staging model for `std` targets (and default fallback).
pub(super) const ACTIVE_STAGING_MODEL: SlabStagingModel = SlabStagingModel::for_current_target();

/// Returns the active W^X staging model (`const` zero-branch on `std`, capability-driven on
/// `#![no_std]` depending on [`crate::BareMetalExecOps::dual_va`]).
#[inline]
#[must_use]
pub(super) fn active_staging_model() -> SlabStagingModel {
    #[cfg(feature = "std")]
    {
        ACTIVE_STAGING_MODEL
    }
    #[cfg(not(feature = "std"))]
    {
        if crate::platform::bare_metal_supports_dual_va() {
            SlabStagingModel::DualVa
        } else {
            ACTIVE_STAGING_MODEL
        }
    }
}

/// Returns the slot alignment in bytes enforced by [`super::JitPageArena`]: [`SLOT_ALIGN`] (`64`)
/// on [`SlabStagingModel::DualVa`] and [`SlabStagingModel::PerThreadAprr`], and
/// `ffi::page_size().max(SLOT_ALIGN)` on [`SlabStagingModel::SingleVaStrictMprotect`].
#[inline]
#[must_use]
pub(super) fn slot_alignment() -> usize {
    let model = active_staging_model();
    match model {
        SlabStagingModel::DualVa | SlabStagingModel::PerThreadAprr => SLOT_ALIGN,
        SlabStagingModel::SingleVaStrictMprotect => {
            model.slot_alignment_for_page_size(ffi::page_size())
        }
    }
}

/// Computes the page-aligned `(page_start, page_len)` span covering `[slot_offset, slot_offset +
/// span_len)` clamped to `capacity`.
#[inline]
#[must_use]
pub(super) fn page_span_for_range(
    capacity: usize,
    slot_offset: usize,
    span_len: usize,
    page_size: usize,
) -> (usize, usize) {
    debug_assert!(page_size.is_power_of_two());
    let page_start = slot_offset & !(page_size - 1);
    let end_unaligned = slot_offset.saturating_add(span_len);
    let page_end = checked_align_up(end_unaligned, page_size).map_or(capacity, |v| v.min(capacity));
    let page_len = page_end.saturating_sub(page_start).max(page_size);
    (page_start, page_len)
}

/// Raw OS mappings returned by [`map_slab_views`] for a freshly allocated slab.
pub(super) struct MappedSlabViews {
    pub(super) rx_ptr: *mut c_void,
    pub(super) rw_ptr: *mut c_void,
    pub(super) rw_unmap_base: *mut c_void,
    pub(super) span_base: *mut c_void,
    pub(super) span_total: usize,
}

/// Restores the non-writable resting protection on a staging range (`PROT_NONE` / `PAGE_NOACCESS`
/// on dual-mapped OSes, `PROT_READ | PROT_EXEC` on single-VA strict-`mprotect` Unixes and
/// `#![no_std]` bare-metal targets), aborting fail-closed if the kernel refuses to remove write
/// permission.
#[cfg(not(all(feature = "std", target_os = "macos", target_arch = "aarch64")))]
#[inline]
unsafe fn restore_staging_prot_or_abort(page_rw_ptr: *mut c_void, page_len: usize) {
    #[cfg(all(
        feature = "std",
        any(target_os = "linux", target_os = "android", target_os = "freebsd")
    ))]
    // SAFETY: caller guarantees `[page_rw_ptr, page_rw_ptr + page_len)` is a valid page-aligned
    // sub-range of this slab's private `rw_ptr` mapping under `staging_lock`.
    let ok = unsafe { ffi::mprotect(page_rw_ptr, page_len, ffi::PROT_NONE) == 0 };
    #[cfg(all(
        feature = "std",
        any(
            all(target_os = "macos", target_arch = "x86_64"),
            target_os = "openbsd",
            target_os = "netbsd",
            target_os = "dragonfly",
            target_os = "illumos",
            target_os = "solaris"
        )
    ))]
    // SAFETY: caller guarantees `[page_rw_ptr, page_rw_ptr + page_len)` is a valid page-aligned
    // sub-range of this slab's single-VA mapping under `staging_lock`.
    let ok = unsafe { ffi::mprotect(page_rw_ptr, page_len, ffi::PROT_READ | ffi::PROT_EXEC) == 0 };
    #[cfg(all(feature = "std", target_os = "windows"))]
    // SAFETY: caller guarantees `[page_rw_ptr, page_rw_ptr + page_len)` lies inside `rw_ptr`.
    let ok = unsafe {
        let mut old_prot: u32 = 0;
        ffi::VirtualProtect(page_rw_ptr, page_len, ffi::PAGE_NOACCESS, &raw mut old_prot) != 0
    };
    #[cfg(feature = "std")]
    if !ok {
        cit_fatal!(
            "cit: fatal W^X invariant failure restoring resting protection on staging slab: {}",
            io::Error::last_os_error()
        );
    }
    #[cfg(not(feature = "std"))]
    {
        let resting_prot = match active_staging_model() {
            SlabStagingModel::DualVa => PageProt::None,
            SlabStagingModel::PerThreadAprr | SlabStagingModel::SingleVaStrictMprotect => {
                PageProt::ReadExec
            }
        };
        // SAFETY: caller guarantees `[page_rw_ptr, page_rw_ptr + page_len)` is a valid
        // page-aligned sub-range of this slab's staging mapping under `staging_lock`.
        let res = unsafe {
            ffi::protect_pages(
                "slab staging restore resting prot",
                page_rw_ptr,
                page_len,
                resting_prot,
            )
        };
        if let Err(err) = res {
            cit_fatal!(
                "cit: fatal W^X invariant failure restoring resting protection on staging slab: {err}"
            );
        }
    }
}

/// RAII guard restoring non-writable protection when an open slab staging window exits.
#[cfg(not(all(feature = "std", target_os = "macos", target_arch = "aarch64")))]
pub(super) struct RwStagingGuard {
    ptr: *mut c_void,
    len: usize,
}

#[cfg(not(all(feature = "std", target_os = "macos", target_arch = "aarch64")))]
impl Drop for RwStagingGuard {
    fn drop(&mut self) {
        // SAFETY: `self.ptr..self.ptr+self.len` was opened RW by `open_rw_pages`.
        unsafe {
            restore_staging_prot_or_abort(self.ptr, self.len);
        }
    }
}

/// RAII guard restoring per-thread `MAP_JIT` execute protection on Apple Silicon macOS.
#[cfg(all(feature = "std", target_os = "macos", target_arch = "aarch64"))]
pub(super) struct RwStagingGuard;

#[cfg(all(feature = "std", target_os = "macos", target_arch = "aarch64"))]
impl Drop for RwStagingGuard {
    fn drop(&mut self) {
        // SAFETY: restores execute-only thread permission on the current thread's `MAP_JIT` APRR state.
        unsafe {
            ffi::pthread_jit_write_protect_np(1);
        }
    }
}

/// Flushes D/I-caches before sealing `rw_ptr` on dual-VA targets (`rw_ptr` is about to become
/// `PROT_NONE`/`PAGE_NOACCESS`); no-op on single-VA targets (which flush after restoring `RX`).
///
/// # Safety
/// Both `[rw_ptr, rw_ptr + len)` and `[rx_ptr, rx_ptr + len)` must be live mapped ranges.
#[inline]
pub(super) unsafe fn flush_icache_before_seal(rw_ptr: *const u8, rx_ptr: *const u8, len: usize) {
    if matches!(active_staging_model(), SlabStagingModel::DualVa) {
        // SAFETY: forwarded from caller's live-mapping contract (`rw_ptr` is still readable/writable
        // before sealing back to `PROT_NONE` / `PageProt::None`).
        unsafe {
            ffi::flush_icache_dual_va(rw_ptr, rx_ptr, len);
        }
    }
}

/// Flushes I-caches after sealing `rx_ptr` back to executable on single-VA targets; no-op on
/// dual-VA targets (which already flushed before dropping `RwStagingGuard`).
///
/// # Safety
/// `[rx_ptr, rx_ptr + len)` must be a live readable/executable mapping.
#[inline]
pub(super) unsafe fn flush_icache_after_seal(rx_ptr: *const u8, len: usize) {
    if !matches!(active_staging_model(), SlabStagingModel::DualVa) {
        // SAFETY: forwarded from caller's live-mapping contract (`rx_ptr` is now `PROT_READ | PROT_EXEC`).
        unsafe {
            ffi::flush_icache_dual_va(rx_ptr, rx_ptr, len);
        }
    }
}

/// Temporarily opens `[slot_offset, slot_offset + span_len)` as writable (`PROT_READ | PROT_WRITE`
/// or `PAGE_READWRITE`, or per-thread `MAP_JIT` write mode on Apple Silicon).
///
/// # Safety
/// Caller must hold the owning slab's `staging_lock` and guarantee `rx_ptr`/`rw_ptr` are valid
/// `capacity`-byte slab views.
#[cfg(not(all(feature = "std", target_os = "macos", target_arch = "aarch64")))]
pub(super) unsafe fn open_rw_pages(
    rx_ptr: *mut c_void,
    rw_ptr: *mut c_void,
    capacity: usize,
    slot_offset: usize,
    span_len: usize,
) -> Result<RwStagingGuard, AllocError> {
    let model = active_staging_model();
    match model {
        SlabStagingModel::DualVa => debug_assert_ne!(rw_ptr, rx_ptr),
        SlabStagingModel::PerThreadAprr => {}
        SlabStagingModel::SingleVaStrictMprotect => debug_assert_eq!(rw_ptr, rx_ptr),
    }
    let page = ffi::page_size();
    if matches!(model, SlabStagingModel::SingleVaStrictMprotect) {
        debug_assert!(
            slot_offset.is_multiple_of(page) && span_len.is_multiple_of(page),
            "single-VA strict-mprotect staging must operate on whole isolated OS pages"
        );
    }
    let (page_start, page_len) = page_span_for_range(capacity, slot_offset, span_len, page);
    // SAFETY: `page_start + page_len <= capacity` lies inside the slab mapping under `staging_lock`.
    let page_rw_ptr = unsafe { rw_ptr.cast::<u8>().add(page_start).cast::<c_void>() };
    #[cfg(all(feature = "std", unix))]
    // SAFETY: enables RW only on the touched pages (never RWX).
    let ok = unsafe { ffi::mprotect(page_rw_ptr, page_len, ffi::PROT_READ | ffi::PROT_WRITE) == 0 };
    #[cfg(all(feature = "std", target_os = "windows"))]
    // SAFETY: enables RW only on the touched pages of the non-executable staging view.
    let ok = unsafe {
        let mut old_prot: u32 = 0;
        ffi::VirtualProtect(page_rw_ptr, page_len, ffi::PAGE_READWRITE, &raw mut old_prot) != 0
    };
    #[cfg(feature = "std")]
    if !ok {
        return Err(AllocError::Mmap(
            "slab staging protect(READWRITE)",
            io::Error::last_os_error(),
        ));
    }
    #[cfg(not(feature = "std"))]
    // SAFETY: enables RW only on the touched pages via `BareMetalExecOps` (never RWX).
    unsafe {
        ffi::protect_pages(
            "slab staging protect(READWRITE)",
            page_rw_ptr,
            page_len,
            PageProt::ReadWrite,
        )?;
    }
    Ok(RwStagingGuard { ptr: page_rw_ptr, len: page_len })
}

#[cfg(all(feature = "std", target_os = "macos", target_arch = "aarch64"))]
pub(super) unsafe fn open_rw_pages(
    _rx_ptr: *mut c_void,
    _rw_ptr: *mut c_void,
    _capacity: usize,
    _slot_offset: usize,
    _span_len: usize,
) -> Result<RwStagingGuard, AllocError> {
    // SAFETY: disables execute and enables write on the current thread's `MAP_JIT` view.
    unsafe {
        ffi::pthread_jit_write_protect_np(0);
    }
    Ok(RwStagingGuard)
}

/// Allocates OS-backed or bare-metal W^X executable/staging views for a `capacity`-byte slab using
/// a strict power-of-two guarded VA stride (`128 KiB` on 4K/16K hosts, `256 KiB` on 64K hosts for
/// `64 KiB` slabs, `RT-04`).
#[cfg(any(
    not(feature = "std"),
    target_os = "linux",
    target_os = "android",
    target_os = "freebsd",
    target_os = "windows"
))]
pub(super) fn map_slab_views(
    capacity: usize,
    persistent_rw: bool,
) -> Result<MappedSlabViews, AllocError> {
    let guard_len = ffi::page_size();
    if capacity == 0 || capacity > i64::MAX as usize || !capacity.is_multiple_of(guard_len) {
        return Err(AllocError::Unsupported(
            "slab capacity must be a positive multiple of OS page size",
        ));
    }
    let span_total = crate::pc_map::slab_va_stride(capacity, guard_len)
        .ok_or(AllocError::Unsupported("slab guarded span length overflow"))?;

    #[cfg(not(feature = "std"))]
    // SAFETY: allocates `[PageProt::None | PageProt::ReadExec | PageProt::None]` (plus optional
    // disjoint non-executable RW alias) via `BareMetalExecOps`.
    unsafe {
        map_nostd_wx_slab(capacity, guard_len, span_total, persistent_rw)
    }

    #[cfg(all(
        feature = "std",
        any(target_os = "linux", target_os = "android", target_os = "freebsd")
    ))]
    // SAFETY: raw fd and mappings are checked immediately and released on any failure path.
    unsafe {
        let fd = ffi::create_anon_fd(c"cit-jit-slab".as_ptr());
        if fd < 0 {
            return Err(AllocError::Memfd(io::Error::last_os_error()));
        }
        if ffi::ftruncate(fd, capacity as ffi::OffT) != 0 {
            let err = io::Error::last_os_error();
            close_fd_logged(fd);
            return Err(AllocError::Ftruncate(err));
        }
        map_dual_views_and_close_fd(fd, capacity, guard_len, span_total, persistent_rw)
    }

    #[cfg(all(feature = "std", target_os = "windows"))]
    // SAFETY: maps disjoint `[NOACCESS|RX|NOACCESS]` and staging section views (never RWX).
    unsafe {
        map_windows_dual_views(capacity, guard_len, span_total, persistent_rw)
    }
}

#[cfg(all(
    feature = "std",
    not(any(
        target_os = "linux",
        target_os = "android",
        target_os = "freebsd",
        target_os = "windows"
    ))
))]
pub(super) fn map_slab_views(
    capacity: usize,
    _persistent_rw: bool,
) -> Result<MappedSlabViews, AllocError> {
    let guard_len = ffi::page_size();
    if capacity == 0 || capacity > i64::MAX as usize || !capacity.is_multiple_of(guard_len) {
        return Err(AllocError::Unsupported(
            "slab capacity must be a positive multiple of OS page size",
        ));
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    // SAFETY: maps a standalone `MAP_JIT` slab (XNU rejects `MAP_JIT | MAP_FIXED`).
    unsafe {
        map_macos_jit_slab(capacity)
    }
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    // SAFETY: maps `[PROT_NONE | RX | PROT_NONE]` with strict `mprotect` W^X.
    unsafe {
        let span_total = crate::pc_map::slab_va_stride(capacity, guard_len)
            .ok_or(AllocError::Unsupported("slab guarded span length overflow"))?;
        map_mprotect_wx_slab(capacity, guard_len, span_total)
    }
}

#[cfg(not(feature = "std"))]
unsafe fn map_nostd_wx_slab(
    capacity: usize,
    guard_len: usize,
    span_total: usize,
    persistent_rw: bool,
) -> Result<MappedSlabViews, AllocError> {
    // SAFETY: reserves `[guard | body | guard]` with `PageProt::None`; never RWX.
    let span_base = unsafe { ffi::alloc_pages("slab guarded span", span_total, PageProt::None)? };
    // SAFETY: `guard_len + capacity < span_total` lies inside the freshly allocated span.
    let rx_ptr = unsafe { span_base.cast::<u8>().add(guard_len).cast::<c_void>() };
    // SAFETY: promotes only the inner slab body to `PageProt::ReadExec`, keeping flanking
    // guard pages `PageProt::None`.
    let rx_res =
        unsafe { ffi::protect_pages("slab RX protect", rx_ptr, capacity, PageProt::ReadExec) };
    if let Err(err) = rx_res {
        // SAFETY: releases reservation on failure.
        unsafe { ffi::free_pages("slab guarded span", span_base, span_total) };
        return Err(err);
    }
    if crate::platform::bare_metal_supports_dual_va() {
        let rw_prot = if persistent_rw { PageProt::ReadWrite } else { PageProt::None };
        // SAFETY: maps a disjoint non-executable RW staging alias over `rx_ptr`'s physical frames.
        let alias_res =
            unsafe { ffi::alloc_rw_alias("slab RW staging view", rx_ptr, capacity, rw_prot) };
        let rw_ptr = match alias_res {
            Ok(ptr) => ptr,
            Err(err) => {
                // SAFETY: releases primary `[guard | rx | guard]` span on alias failure.
                unsafe { ffi::free_pages("slab guarded span", span_base, span_total) };
                return Err(err);
            }
        };
        return Ok(MappedSlabViews {
            rx_ptr,
            rw_ptr,
            rw_unmap_base: rw_ptr,
            span_base,
            span_total,
        });
    }
    Ok(MappedSlabViews { rx_ptr, rw_ptr: rx_ptr, rw_unmap_base: rx_ptr, span_base, span_total })
}

#[cfg(all(
    feature = "std",
    any(target_os = "linux", target_os = "android", target_os = "freebsd")
))]
unsafe fn close_fd_logged(fd: i32) {
    // SAFETY: caller transfers ownership of an open anonymous memfd.
    if unsafe { ffi::close(fd) } != 0 {
        cit_warn!("cit: close(slab memfd) failed: {}", io::Error::last_os_error());
    }
}

#[cfg(all(feature = "std", unix))]
unsafe fn munmap_logged(ptr: *mut c_void, len: usize, label: &str) {
    // SAFETY: caller guarantees `[ptr, ptr + len)` is an exclusively owned live `mmap` region.
    if unsafe { ffi::munmap(ptr, len) } != 0 {
        cit_warn!("cit: munmap of {label} failed: {}", io::Error::last_os_error());
    }
}

#[cfg(all(feature = "std", target_os = "windows"))]
unsafe fn close_handle_logged(handle: ffi::WinHandle, label: &str) {
    // SAFETY: caller transfers ownership of a valid open Windows handle.
    if unsafe { ffi::CloseHandle(handle) } == 0 {
        cit_warn!("cit: CloseHandle({label}) failed: {}", io::Error::last_os_error());
    }
}

#[cfg(all(feature = "std", target_os = "windows"))]
unsafe fn unmap_view_logged(base: *const c_void, label: &str) {
    // SAFETY: caller guarantees `base` is an exclusively owned view from `MapViewOfFile`.
    if unsafe { ffi::UnmapViewOfFile(base) } == 0 {
        cit_warn!("cit: UnmapViewOfFile({label}) failed: {}", io::Error::last_os_error());
    }
}

#[cfg(all(
    feature = "std",
    any(target_os = "linux", target_os = "android", target_os = "freebsd")
))]
unsafe fn map_dual_views_and_close_fd(
    fd: i32,
    capacity: usize,
    guard_len: usize,
    span_total: usize,
    persistent_rw: bool,
) -> Result<MappedSlabViews, AllocError> {
    // SAFETY: reserves anonymous `PROT_NONE` VA span; `fd` closed on failure.
    let span_base = unsafe {
        ffi::mmap(
            ptr::null_mut(),
            span_total,
            ffi::PROT_NONE,
            ffi::MAP_PRIVATE | ffi::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    if span_base == ffi::MAP_FAILED {
        let err = io::Error::last_os_error();
        // SAFETY: `fd` is owned and open.
        unsafe { close_fd_logged(fd) };
        return Err(AllocError::Mmap("slab guarded span", err));
    }

    // SAFETY: `guard_len < span_total` lies inside the freshly mapped reservation.
    let rx_target = unsafe { span_base.cast::<u8>().add(guard_len).cast::<c_void>() };
    // SAFETY: `rx_target` lies `guard_len` inside `[span_base, span_base + span_total)`.
    let rx_ptr = unsafe {
        ffi::mmap(
            rx_target,
            capacity,
            ffi::PROT_READ | ffi::PROT_EXEC,
            ffi::MAP_SHARED | ffi::MAP_FIXED,
            fd,
            0,
        )
    };
    if rx_ptr == ffi::MAP_FAILED {
        let err = io::Error::last_os_error();
        // SAFETY: `[span_base, span_base + span_total)` is our exclusively owned reservation.
        unsafe { munmap_logged(span_base, span_total, "slab guarded span") };
        // SAFETY: `fd` is owned and open.
        unsafe { close_fd_logged(fd) };
        return Err(AllocError::Mmap("slab RX view", err));
    }

    let rw_prot = if persistent_rw { ffi::PROT_READ | ffi::PROT_WRITE } else { ffi::PROT_NONE };
    // SAFETY: creates separate non-executable staging view (never PROT_EXEC).
    let rw_ptr = unsafe { ffi::mmap(ptr::null_mut(), capacity, rw_prot, ffi::MAP_SHARED, fd, 0) };
    let rw_err = (rw_ptr == ffi::MAP_FAILED).then(io::Error::last_os_error);
    // SAFETY: mappings retain kernel file references after `fd` is closed.
    unsafe { close_fd_logged(fd) };
    if let Some(err) = rw_err {
        // SAFETY: unmaps `[guard | rx | guard]` on failure.
        unsafe { munmap_logged(span_base, span_total, "slab guarded span") };
        return Err(AllocError::Mmap("slab RW staging view", err));
    }

    Ok(MappedSlabViews { rx_ptr, rw_ptr, rw_unmap_base: rw_ptr, span_base, span_total })
}

#[cfg(all(feature = "std", target_os = "macos", target_arch = "aarch64"))]
unsafe fn map_macos_jit_slab(capacity: usize) -> Result<MappedSlabViews, AllocError> {
    // SAFETY: XNU rejects `MAP_JIT | MAP_FIXED` with `EINVAL`, so Apple Silicon `MAP_JIT`
    // slabs are allocated directly at a kernel-chosen address with per-thread APRR W^X.
    let rx_ptr = unsafe {
        ffi::mmap(
            ptr::null_mut(),
            capacity,
            ffi::PROT_READ | ffi::PROT_WRITE | ffi::PROT_EXEC,
            ffi::MAP_PRIVATE | ffi::MAP_ANONYMOUS | ffi::MAP_JIT,
            -1,
            0,
        )
    };
    if rx_ptr == ffi::MAP_FAILED {
        return Err(AllocError::Mmap("slab MAP_JIT view", io::Error::last_os_error()));
    }
    Ok(MappedSlabViews {
        rx_ptr,
        rw_ptr: rx_ptr,
        rw_unmap_base: rx_ptr,
        span_base: rx_ptr,
        span_total: capacity,
    })
}

#[cfg(all(
    feature = "std",
    any(
        all(target_os = "macos", target_arch = "x86_64"),
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly",
        target_os = "illumos",
        target_os = "solaris"
    )
))]
unsafe fn map_mprotect_wx_slab(
    capacity: usize,
    guard_len: usize,
    span_total: usize,
) -> Result<MappedSlabViews, AllocError> {
    // SAFETY: reserves anonymous `PROT_NONE` `[guard | body | guard]` span; never RWX.
    let span_base = unsafe {
        ffi::mmap(
            ptr::null_mut(),
            span_total,
            ffi::PROT_NONE,
            ffi::MAP_PRIVATE | ffi::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    if span_base == ffi::MAP_FAILED {
        return Err(AllocError::Mmap("slab guarded span", io::Error::last_os_error()));
    }
    // SAFETY: `guard_len + capacity < span_total` lies inside the freshly mapped span.
    let rx_ptr = unsafe { span_base.cast::<u8>().add(guard_len).cast::<c_void>() };
    // SAFETY: promotes only the inner slab body to `PROT_READ | PROT_EXEC`, keeping flanking
    // pages `PROT_NONE` and never granting simultaneous write+execute permission.
    if unsafe { ffi::mprotect(rx_ptr, capacity, ffi::PROT_READ | ffi::PROT_EXEC) } != 0 {
        let err = io::Error::last_os_error();
        // SAFETY: unmaps reservation on failure.
        unsafe { munmap_logged(span_base, span_total, "slab guarded span") };
        return Err(AllocError::Mmap("slab RX mprotect", err));
    }
    Ok(MappedSlabViews { rx_ptr, rw_ptr: rx_ptr, rw_unmap_base: rx_ptr, span_base, span_total })
}

#[cfg(all(feature = "std", target_os = "windows"))]
unsafe fn map_windows_dual_views(
    capacity: usize,
    guard_len: usize,
    span_total: usize,
    persistent_rw: bool,
) -> Result<MappedSlabViews, AllocError> {
    let size_u64 = span_total as u64;
    let hi = (size_u64 >> 32) as u32;
    let lo = size_u64 as u32;
    // SAFETY: creates an anonymous pagefile-backed section (no VA page is mapped RWX).
    let section = unsafe {
        ffi::CreateFileMappingW(
            ffi::INVALID_HANDLE_VALUE,
            ptr::null_mut(),
            ffi::PAGE_EXECUTE_READWRITE_SECTION_CAP,
            hi,
            lo,
            ptr::null(),
        )
    };
    if section.is_null() {
        return Err(AllocError::Memfd(io::Error::last_os_error()));
    }
    // SAFETY: maps view 1 strictly read+exec (`PAGE_EXECUTE_READ`), never writable.
    let span_base = unsafe {
        ffi::MapViewOfFile(section, ffi::FILE_MAP_READ | ffi::FILE_MAP_EXECUTE, 0, 0, span_total)
    };
    if span_base.is_null() {
        let err = io::Error::last_os_error();
        // SAFETY: closes our section handle on error.
        unsafe { close_handle_logged(section, "slab section") };
        return Err(AllocError::Mmap("slab RX section view", err));
    }
    // SAFETY: maps view 2 at a distinct VA strictly read+write (never executable).
    let rw_unmap_base = unsafe {
        ffi::MapViewOfFile(section, ffi::FILE_MAP_READ | ffi::FILE_MAP_WRITE, 0, 0, span_total)
    };
    let rw_err = rw_unmap_base.is_null().then(io::Error::last_os_error);
    // SAFETY: views retain kernel section references after `section` handle closes.
    unsafe { close_handle_logged(section, "slab section") };
    if let Some(err) = rw_err {
        // SAFETY: unmaps RX view on failure.
        unsafe { unmap_view_logged(span_base.cast_const(), "slab RX section view") };
        return Err(AllocError::Mmap("slab RW staging section view", err));
    }
    let mut old: u32 = 0;
    // SAFETY: `guard_len + capacity < span_total` lies inside `span_base`.
    let tail_guard = unsafe { span_base.cast::<u8>().add(guard_len + capacity).cast::<c_void>() };
    let tail_len = span_total.saturating_sub(guard_len + capacity);
    // SAFETY: locks leading/trailing RX guards (and RW staging view in `StrictSeal` mode).
    let guards_ok = unsafe {
        let rx_ok = ffi::VirtualProtect(span_base, guard_len, ffi::PAGE_NOACCESS, &raw mut old)
            != 0
            && ffi::VirtualProtect(tail_guard, tail_len, ffi::PAGE_NOACCESS, &raw mut old) != 0;
        let rw_ok = if persistent_rw {
            let rw_tail = rw_unmap_base.cast::<u8>().add(guard_len + capacity).cast::<c_void>();
            ffi::VirtualProtect(rw_unmap_base, guard_len, ffi::PAGE_NOACCESS, &raw mut old) != 0
                && ffi::VirtualProtect(rw_tail, tail_len, ffi::PAGE_NOACCESS, &raw mut old) != 0
        } else {
            ffi::VirtualProtect(rw_unmap_base, span_total, ffi::PAGE_NOACCESS, &raw mut old) != 0
        };
        rx_ok && rw_ok
    };
    if !guards_ok {
        let err = io::Error::last_os_error();
        // SAFETY: unmaps RW staging section view on failure.
        unsafe { unmap_view_logged(rw_unmap_base.cast_const(), "slab RW section view") };
        // SAFETY: unmaps RX section view on failure.
        unsafe { unmap_view_logged(span_base.cast_const(), "slab RX section view") };
        return Err(AllocError::Mmap("slab PAGE_NOACCESS guard protection", err));
    }
    // SAFETY: `guard_len < span_total` lies inside both mapped views.
    let rx_ptr = unsafe { span_base.cast::<u8>().add(guard_len).cast::<c_void>() };
    // SAFETY: `guard_len < span_total` lies inside `rw_unmap_base`.
    let rw_ptr = unsafe { rw_unmap_base.cast::<u8>().add(guard_len).cast::<c_void>() };
    Ok(MappedSlabViews { rx_ptr, rw_ptr, rw_unmap_base, span_base, span_total })
}

/// Returns `true` when `DualVa` persistent non-exec `rw_ptr` mode is active on this target.
#[inline]
#[must_use]
pub(super) fn supports_persistent_rw() -> bool {
    matches!(active_staging_model(), SlabStagingModel::DualVa)
}

/// Opens `[slot_offset, slot_offset + span_len)` writable unless `persistent_rw` keeps the
/// disjoint non-executable `DualVa` staging mapping permanently `PROT_READ | PROT_WRITE`.
///
/// # Safety
/// Same invariants as [`open_rw_pages`].
pub(super) unsafe fn open_rw_for_write(
    rx_ptr: *mut c_void,
    rw_ptr: *mut c_void,
    capacity: usize,
    slot_offset: usize,
    span_len: usize,
    persistent_rw: bool,
) -> Result<Option<RwStagingGuard>, AllocError> {
    if persistent_rw && supports_persistent_rw() {
        return Ok(None);
    }
    // SAFETY: forwarded from caller's live-mapping and `staging_lock` contract.
    unsafe { open_rw_pages(rx_ptr, rw_ptr, capacity, slot_offset, span_len).map(Some) }
}

/// Advises the OS to zap page-table entries for a `DualVa` slab's disjoint `MAP_SHARED` `rw_ptr`
/// staging view without discarding `shmem` backing pages or `rx_ptr` PTEs.
///
/// On Linux and Android, `memfd`-backed `DualVa` slabs charge both `rw_ptr` and `rx_ptr` PTEs to
/// `MM_SHMEMPAGES` (`RssShmem` / `VmRSS`), including `_PAGE_PROTNONE` PTEs retained after
/// `mprotect(PROT_NONE)` in `StrictSeal` mode. Calling `madvise(rw_ptr, capacity, MADV_DONTNEED)`
/// drops the `rw_ptr` PTEs back to `1x` RSS while leaving the VMA, `shmem` bytes, and `rx_ptr`
/// intact. Returns `capacity` on success, or `0` on failure or unsupported targets.
///
/// # Safety
/// The caller must hold the slab's `staging_lock` (ensuring prior writes and
/// [`flush_icache_before_seal`] have completed and no concurrent staging access runs), and
/// `[rw_ptr, rw_ptr + capacity)` must be a live, page-aligned `MAP_SHARED` `memfd` mapping owned by
/// the slab and distinct from `rx_ptr` (never `MAP_PRIVATE | MAP_ANONYMOUS`).
pub(super) unsafe fn release_rw_staging_ptes(
    rx_ptr: *mut c_void,
    rw_ptr: *mut c_void,
    capacity: usize,
) -> usize {
    // SAFETY: caller guarantees `[rw_ptr, rw_ptr + capacity)` is a live page-aligned `MAP_SHARED`
    // `memfd` staging view distinct from `rx_ptr` under `staging_lock`.
    unsafe { release_rw_staging_range(rx_ptr, rw_ptr, 0, capacity, capacity) }
}

/// Advises the OS to zap page-table entries for a single page-aligned sub-range
/// `[run_off, run_off + run_len)` of a `DualVa` slab's disjoint `MAP_SHARED` `rw_ptr` staging view.
///
/// # Safety
/// The caller must hold the slab's `staging_lock`, `[rw_ptr, rw_ptr + capacity)` must be a live,
/// page-aligned `MAP_SHARED` `memfd` mapping distinct from `rx_ptr`, and `run_off` / `run_len`
/// must be page-aligned with `run_off + run_len <= capacity`.
pub(super) unsafe fn release_rw_staging_range(
    rx_ptr: *mut c_void,
    rw_ptr: *mut c_void,
    run_off: usize,
    run_len: usize,
    capacity: usize,
) -> usize {
    #[cfg(all(feature = "std", not(miri), any(target_os = "linux", target_os = "android")))]
    {
        if !matches!(active_staging_model(), SlabStagingModel::DualVa)
            || rw_ptr.is_null()
            || rw_ptr == rx_ptr
            || run_len == 0
            || run_off.checked_add(run_len).is_none_or(|end| end > capacity)
        {
            return 0;
        }
        // SAFETY: caller holds `staging_lock` and guarantees `[rw_ptr + run_off, +run_len)` is a
        // live page-aligned `MAP_SHARED` `memfd` staging view distinct from `rx_ptr`.
        let ptr = unsafe { rw_ptr.cast::<u8>().add(run_off).cast::<c_void>() };
        // SAFETY: validated bounds within `capacity` and page alignment guaranteed by caller.
        let rc = unsafe { ffi::madvise(ptr, run_len, ffi::MADV_DONTNEED) };
        if rc == 0 {
            run_len
        } else {
            cit_warn!(
                "cit: madvise(MADV_DONTNEED) on RW staging view failed: {}",
                io::Error::last_os_error()
            );
            0
        }
    }
    #[cfg(not(all(feature = "std", not(miri), any(target_os = "linux", target_os = "android"))))]
    {
        let _unused = (rx_ptr, rw_ptr, run_off, run_len, capacity);
        0
    }
}

/// Unmaps only the separate non-executable `rw_ptr` view of a VA-windowed slab (the RX range is
/// atomically restored to `PROT_NONE` by [`super::va_window::VaSlabLease`]).
///
/// # Safety
/// Must be called once on final `SlabBacking` drop for a windowed slab.
pub(super) unsafe fn unmap_rw_view_only(rx_ptr: *mut c_void, rw_ptr: *mut c_void, capacity: usize) {
    #[cfg(all(feature = "std", unix))]
    if !rw_ptr.is_null() && rw_ptr != rx_ptr && capacity > 0 {
        // SAFETY: `rw_ptr` is a distinct non-executable mapping owned solely by this slab.
        unsafe { munmap_logged(rw_ptr, capacity, "slab RW view") };
    }
    #[cfg(not(feature = "std"))]
    if !rw_ptr.is_null() && rw_ptr != rx_ptr && capacity > 0 {
        // SAFETY: `rw_ptr` is a distinct non-executable alias returned by `alloc_rw_alias`.
        unsafe { ffi::free_rw_alias("slab RW view", rw_ptr, capacity) };
    }
    #[cfg(all(feature = "std", not(unix)))]
    let _unused = (rx_ptr, rw_ptr, capacity);
}

/// Releases all OS mappings associated with a [`super::backing::SlabBacking`] on final drop.
///
/// # Safety
/// Must be called exactly once when no references to the slab mappings remain.
pub(super) unsafe fn unmap_slab_views(
    rx_ptr: *mut c_void,
    rw_ptr: *mut c_void,
    rw_unmap_base: *mut c_void,
    span_base: *mut c_void,
    span_total: usize,
    capacity: usize,
) {
    #[cfg(all(feature = "std", unix))]
    {
        let _unused = rw_unmap_base;
        if !rw_ptr.is_null() && rw_ptr != rx_ptr && capacity > 0 {
            // SAFETY: runs once on final drop; `rw_ptr` is the distinct staging mapping.
            unsafe { munmap_logged(rw_ptr, capacity, "slab RW view") };
        }
        if !span_base.is_null() && span_total > 0 {
            // SAFETY: runs once on final drop; `span_base` is the `[guard | rx | guard]` span.
            unsafe { munmap_logged(span_base, span_total, "slab guarded span") };
        }
    }
    #[cfg(all(feature = "std", target_os = "windows"))]
    {
        let _unused = (rx_ptr, rw_ptr, capacity);
        if !rw_unmap_base.is_null() && span_total > 0 {
            // SAFETY: runs once on final drop; `rw_unmap_base` is the disjoint RW section view.
            unsafe { unmap_view_logged(rw_unmap_base.cast_const(), "slab RW section view") };
        }
        if !span_base.is_null() && span_total > 0 {
            // SAFETY: runs once on final drop; `span_base` is the disjoint RX section view.
            unsafe { unmap_view_logged(span_base.cast_const(), "slab RX section view") };
        }
    }
    #[cfg(not(feature = "std"))]
    {
        let _unused = rw_unmap_base;
        if !rw_ptr.is_null() && rw_ptr != rx_ptr && capacity > 0 {
            // SAFETY: runs once on final drop; `rw_ptr` is the distinct RW alias view.
            unsafe { ffi::free_rw_alias("slab RW view", rw_ptr, capacity) };
        }
        if !span_base.is_null() && span_total > 0 {
            // SAFETY: runs once on final drop; `span_base` is the `[guard | rx | guard]` span.
            unsafe { ffi::free_pages("slab guarded span", span_base, span_total) };
        }
    }
}
