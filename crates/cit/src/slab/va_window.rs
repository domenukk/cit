//! Contiguous power-of-two-strided virtual-address arena window (`RT-04`).
//!
//! Reserves a single contiguous `PROT_NONE` VA region once (`JitPageArena::with_va_window`),
//! e.g. `128 MiB` on AArch64 (`±128 MiB` direct `B`/`BL` reach) or `<= 2 GiB` on x86_64
//! (`±2 GiB` `JMP rel32` reach), carving each slab at a strict power-of-two stride
//! (`128 KiB` on 4K/16K hosts, `256 KiB` on 64K hosts for `64 KiB` slabs).
//!
//! When a windowed slab drops, its RX body is atomically replaced with `PROT_NONE` via
//! `MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED` rather than `munmap`, keeping the contiguous VA
//! reservation intact against ASLR interference while releasing physical pages back to the OS.

use core::ffi::c_void;
#[cfg(feature = "std")]
use core::ptr;
#[cfg(all(feature = "std", unix, not(all(target_os = "macos", target_arch = "aarch64"))))]
use std::io;

use rust_alloc::collections::VecDeque;
use rust_alloc::sync::Arc;

use super::os_map::MappedSlabViews;
use crate::alloc::AllocError;
use crate::ffi;
use crate::pc_map::{slab_va_stride, HostPcMap, PcMapError};
#[cfg(not(feature = "std"))]
use crate::platform::PageProt;
#[cfg(any(
    not(feature = "std"),
    all(unix, not(all(target_os = "macos", target_arch = "aarch64")))
))]
use crate::sync::cit_fatal;
#[cfg(all(feature = "std", unix, not(all(target_os = "macos", target_arch = "aarch64"))))]
use crate::sync::cit_warn;
use crate::sync::Mutex;

/// Default VA-window occupancy high-water mark triggering `code_cache_flush()` (`90%` = `9,000` bps).
pub const DEFAULT_FLUSH_HIGH_WATER_BPS: u32 = 9_000;

/// Immutable geometry metadata describing a [`JitPageArena`](super::JitPageArena)'s contiguous VA
/// window, ready to configure a matching [`HostPcMap`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VaWindowInfo {
    /// Base virtual address of the reserved `PROT_NONE` window.
    pub base_addr: usize,
    /// Total reserved virtual address span (`max_slabs * slab_stride`).
    pub total_bytes: usize,
    /// Leading guard page length before each slab's executable body.
    pub guard_len: usize,
    /// Executable body byte length of each pooled slab (e.g. `64 KiB`).
    pub slab_capacity: usize,
    /// Strict power-of-two stride between consecutive slab bases (`128 KiB` or `256 KiB`).
    pub slab_stride: usize,
    /// Shift count `slab_stride.trailing_zeros()` for $O(1)$ `HostPcMap` indexing.
    pub stride_shift: u32,
    /// Maximum number of concurrent slabs that fit inside this window.
    pub max_slabs: usize,
}

#[derive(Debug)]
struct VaWindowSlots {
    next_slab_id: u32,
    free_ids: VecDeque<u32>,
    allocated_slabs: usize,
}

/// Shared contiguous `PROT_NONE` VA reservation holding power-of-two-strided executable slabs.
#[derive(Debug)]
pub(super) struct VaWindow {
    base: *mut c_void,
    info: VaWindowInfo,
    slots: Mutex<VaWindowSlots>,
}

// SAFETY: `base` points to a kernel-reserved VA window whose sub-ranges are exclusively leased
// through `slots: Mutex<VaWindowSlots>` and released once the final `Arc<VaWindow>` drops.
unsafe impl Send for VaWindow {}
// SAFETY: All interior slab-slot state is synchronized by `self.slots`.
unsafe impl Sync for VaWindow {}

/// RAII lease tying a mapped windowed slab back to its owning [`VaWindow`] slot.
#[derive(Debug)]
pub(super) struct VaSlabLease {
    window: Arc<VaWindow>,
    slab_id: u32,
    rx_ptr: *mut c_void,
}

// SAFETY: `rx_ptr` lies strictly inside `window`'s reserved range and is exclusively owned by this
// lease until drop.
unsafe impl Send for VaSlabLease {}
// SAFETY: `VaSlabLease` exposes no unsynchronized interior mutation.
unsafe impl Sync for VaSlabLease {}

impl VaSlabLease {
    #[inline]
    pub(super) const fn slab_id(&self) -> u32 {
        self.slab_id
    }

    /// Returns `true` when the leased RX view lives inside a contiguous `MAP_FIXED` reservation
    /// (sealed back to `PROT_NONE` on drop); returns `false` on portable slab-pool fallbacks
    /// (macOS ARM64 / Windows) where `SlabBacking::drop` unmaps the standalone slab directly.
    #[inline]
    pub(super) fn is_contiguous_fixed(&self) -> bool {
        !self.window.base.is_null()
    }
}

impl Drop for VaSlabLease {
    fn drop(&mut self) {
        self.window.release_slab_slot(self.slab_id, self.rx_ptr);
    }
}

impl VaWindow {
    /// Reserves a contiguous `PROT_NONE` VA window sized to fit `window_bytes / slab_stride`
    /// power-of-two-strided guarded slabs.
    pub(super) fn reserve(
        window_bytes: usize,
        slab_capacity: usize,
    ) -> Result<Arc<Self>, AllocError> {
        let guard_len = ffi::page_size();
        if slab_capacity == 0 || !slab_capacity.is_multiple_of(guard_len) {
            return Err(AllocError::Unsupported(
                "VA window slab capacity must be a positive multiple of OS page size",
            ));
        }
        if u32::try_from(slab_capacity).is_err() {
            return Err(AllocError::Unsupported("VA window slab capacity exceeds u32::MAX"));
        }
        let slab_stride = slab_va_stride(slab_capacity, guard_len)
            .ok_or(AllocError::Unsupported("slab VA stride overflow"))?;
        let max_slabs = window_bytes / slab_stride;
        if max_slabs == 0 {
            return Err(AllocError::Unsupported(
                "VA window bytes must fit at least one power-of-two guarded slab stride",
            ));
        }
        if u32::try_from(max_slabs).is_err() {
            return Err(AllocError::Unsupported("VA window slab count exceeds u32::MAX"));
        }
        let total_bytes = max_slabs
            .checked_mul(slab_stride)
            .ok_or(AllocError::Unsupported("VA window byte extent overflow"))?;

        #[cfg(all(feature = "std", unix, not(all(target_os = "macos", target_arch = "aarch64"))))]
        let base = {
            // SAFETY: reserves an anonymous `PROT_NONE` virtual address window (zero RSS, no RWX).
            let ptr = unsafe {
                ffi::mmap(
                    ptr::null_mut(),
                    total_bytes,
                    ffi::PROT_NONE,
                    ffi::MAP_PRIVATE | ffi::MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            if ptr == ffi::MAP_FAILED {
                return Err(AllocError::Mmap("contiguous VA window", io::Error::last_os_error()));
            }
            ptr
        };

        #[cfg(not(feature = "std"))]
        // SAFETY: reserves a contiguous `PageProt::None` VA window via `BareMetalExecOps`.
        let base =
            unsafe { ffi::alloc_pages("contiguous VA window", total_bytes, PageProt::None)? };

        #[cfg(all(
            feature = "std",
            any(target_os = "windows", all(target_os = "macos", target_arch = "aarch64"))
        ))]
        let base: *mut c_void = {
            // Portable slab-pool fallback: `MAP_FIXED` over `MAP_JIT` (Apple Silicon) and
            // arbitrary sub-range remapping inside a single reservation (Windows) are unsupported,
            // so `VaWindow` tracks slab budgets and occupancy with a null base and leases
            // standalone W^X slabs via `map_slab_views` (0 RWX mappings).
            ptr::null_mut()
        };

        let info = VaWindowInfo {
            base_addr: base.addr(),
            total_bytes,
            guard_len,
            slab_capacity,
            slab_stride,
            stride_shift: slab_stride.trailing_zeros(),
            max_slabs,
        };
        Ok(Arc::new(Self {
            base,
            info,
            slots: Mutex::new(VaWindowSlots {
                next_slab_id: 0,
                free_ids: VecDeque::new(),
                allocated_slabs: 0,
            }),
        }))
    }

    #[inline]
    pub(super) const fn info(&self) -> VaWindowInfo {
        self.info
    }

    /// Returns `true` when slabs are mapped inside a single contiguous `MAP_FIXED` VA reservation
    /// (returns `false` on the portable standalone-slab fallback on Windows and Apple Silicon).
    #[inline]
    pub(super) fn is_contiguous(&self) -> bool {
        !self.base.is_null()
    }

    /// Returns current allocated slab count inside the contiguous VA window.
    #[inline]
    pub(super) fn allocated_slabs(&self) -> usize {
        self.slots.lock().allocated_slabs
    }

    /// Returns window occupancy in basis points (`0..=10_000`, where `9_000 == 90.00%`).
    #[inline]
    pub(super) fn occupancy_bps(&self) -> u32 {
        let allocated = self.slots.lock().allocated_slabs;
        let max_slabs = self.info.max_slabs;
        if max_slabs == 0 {
            return 10_000;
        }
        let scaled = (allocated as u128).saturating_mul(10_000) / (max_slabs as u128);
        scaled.min(10_000) as u32
    }

    /// Constructs a [`HostPcMap`] configured with this window's exact base, power-of-two stride,
    /// guard size, and slab capacity.
    pub(super) fn create_pc_map(&self) -> Result<HostPcMap, PcMapError> {
        HostPcMap::new(
            self.info.base_addr,
            self.info.slab_stride,
            self.info.max_slabs,
            self.info.guard_len,
            self.info.slab_capacity,
        )
    }

    fn take_slab_id(&self) -> Result<u32, AllocError> {
        let mut guard = self.slots.lock();
        if let Some(id) = guard.free_ids.pop_front() {
            guard.allocated_slabs += 1;
            return Ok(id);
        }
        let next = guard.next_slab_id as usize;
        if next >= self.info.max_slabs {
            return Err(AllocError::BudgetExceeded {
                requested: self.info.slab_capacity,
                live: guard.allocated_slabs.saturating_mul(self.info.slab_capacity),
                limit: self.info.max_slabs.saturating_mul(self.info.slab_capacity),
            });
        }
        let id = guard.next_slab_id;
        guard.next_slab_id += 1;
        guard.allocated_slabs += 1;
        Ok(id)
    }

    fn return_unused_slab_id(&self, slab_id: u32) {
        let mut guard = self.slots.lock();
        guard.allocated_slabs = guard.allocated_slabs.saturating_sub(1);
        guard.free_ids.push_back(slab_id);
    }

    /// Maps one guarded slab inside this contiguous VA window (`0` RWX mappings).
    pub(super) fn map_next_slab(
        self: &Arc<Self>,
        persistent_rw: bool,
    ) -> Result<(MappedSlabViews, VaSlabLease), AllocError> {
        let slab_id = self.take_slab_id()?;
        let mapped = if self.base.is_null() {
            super::os_map::map_slab_views(self.info.slab_capacity, persistent_rw)
        } else {
            let slot_offset = (slab_id as usize) * self.info.slab_stride;
            // SAFETY: `slot_offset + slab_stride <= total_bytes` inside the live `self.base` window.
            let slot_base = unsafe { self.base.cast::<u8>().add(slot_offset).cast::<c_void>() };
            // SAFETY: `guard_len + slab_capacity < slab_stride` lies strictly inside `slot_base`.
            let rx_target =
                unsafe { slot_base.cast::<u8>().add(self.info.guard_len).cast::<c_void>() };
            map_window_slot(
                slot_base,
                rx_target,
                self.info.slab_capacity,
                self.info.slab_stride,
                persistent_rw,
            )
        };
        match mapped {
            Ok(views) => {
                let lease = VaSlabLease { window: Arc::clone(self), slab_id, rx_ptr: views.rx_ptr };
                Ok((views, lease))
            }
            Err(err) => {
                self.return_unused_slab_id(slab_id);
                Err(err)
            }
        }
    }

    fn release_slab_slot(&self, slab_id: u32, rx_ptr: *mut c_void) {
        #[cfg(all(feature = "std", unix, not(all(target_os = "macos", target_arch = "aarch64"))))]
        if !self.base.is_null() {
            // SAFETY: atomically replaces `[rx_ptr, rx_ptr + slab_capacity)` with `PROT_NONE`
            // anonymous pages, dropping memfd backing pages without punching a hole in the VA
            // reservation.
            let res = unsafe {
                ffi::mmap(
                    rx_ptr,
                    self.info.slab_capacity,
                    ffi::PROT_NONE,
                    ffi::MAP_PRIVATE | ffi::MAP_ANONYMOUS | ffi::MAP_FIXED,
                    -1,
                    0,
                )
            };
            if res == ffi::MAP_FAILED {
                cit_fatal!(
                    "cit: fatal failure sealing released VA-window slab {slab_id}: {}",
                    io::Error::last_os_error()
                );
            }
        }
        #[cfg(not(feature = "std"))]
        if !self.base.is_null() {
            // SAFETY: seals `[rx_ptr, rx_ptr + slab_capacity)` back to `PageProt::None` inside
            // the live contiguous VA reservation, then optionally decommits physical pages.
            let seal_res = unsafe {
                ffi::protect_pages(
                    "release VA-window slab",
                    rx_ptr,
                    self.info.slab_capacity,
                    PageProt::None,
                )
            };
            if let Err(err) = seal_res {
                cit_fatal!("cit: fatal failure sealing released VA-window slab {slab_id}: {err}");
            }
            // SAFETY: `rx_ptr..rx_ptr+slab_capacity` is already sealed `PageProt::None`.
            unsafe {
                ffi::decommit_pages("release VA-window slab", rx_ptr, self.info.slab_capacity);
            }
        }
        #[cfg(all(
            feature = "std",
            any(target_os = "windows", all(target_os = "macos", target_arch = "aarch64"))
        ))]
        let _unused_rx = rx_ptr;
        self.return_unused_slab_id(slab_id);
    }
}

impl Drop for VaWindow {
    fn drop(&mut self) {
        #[cfg(all(feature = "std", unix, not(all(target_os = "macos", target_arch = "aarch64"))))]
        if !self.base.is_null() && self.info.total_bytes > 0 {
            // SAFETY: invoked once after every `VaSlabLease` and `JitPageArena` clone has dropped.
            if unsafe { ffi::munmap(self.base, self.info.total_bytes) } != 0 {
                cit_warn!(
                    "cit: munmap of contiguous VA window failed: {}",
                    io::Error::last_os_error()
                );
            }
        }
        #[cfg(not(feature = "std"))]
        if !self.base.is_null() && self.info.total_bytes > 0 {
            // SAFETY: invoked once after every `VaSlabLease` and `JitPageArena` clone has dropped.
            unsafe { ffi::free_pages("contiguous VA window", self.base, self.info.total_bytes) };
        }
    }
}

#[cfg(all(
    feature = "std",
    any(target_os = "linux", target_os = "android", target_os = "freebsd")
))]
fn close_fd_logged(fd: i32) {
    // SAFETY: caller transfers ownership of an open anonymous memfd.
    if unsafe { ffi::close(fd) } != 0 {
        cit_warn!("cit: close(memfd) failed: {}", io::Error::last_os_error());
    }
}

#[cfg(all(
    feature = "std",
    any(target_os = "linux", target_os = "android", target_os = "freebsd")
))]
fn seal_window_rx_slot(rx_target: *mut c_void, capacity: usize, reason: &str) {
    // SAFETY: restores `PROT_NONE` over `rx_target` so a failed `MAP_FIXED` or RW staging map
    // cannot leave an unreserved VA hole inside the `VaWindow`.
    let seal = unsafe {
        ffi::mmap(
            rx_target,
            capacity,
            ffi::PROT_NONE,
            ffi::MAP_PRIVATE | ffi::MAP_ANONYMOUS | ffi::MAP_FIXED,
            -1,
            0,
        )
    };
    if seal == ffi::MAP_FAILED {
        cit_fatal!(
            "cit: fatal failure sealing window RX slot after {reason}: {}",
            io::Error::last_os_error()
        );
    }
}

#[cfg(all(
    feature = "std",
    any(target_os = "linux", target_os = "android", target_os = "freebsd")
))]
fn map_window_slot(
    slot_base: *mut c_void,
    rx_target: *mut c_void,
    capacity: usize,
    slab_stride: usize,
    persistent_rw: bool,
) -> Result<MappedSlabViews, AllocError> {
    // SAFETY: `create_anon_fd` receives a valid NUL-terminated static literal; checked before use.
    let fd = unsafe { ffi::create_anon_fd(c"cit-jit-win-slab".as_ptr()) };
    if fd < 0 {
        return Err(AllocError::Memfd(io::Error::last_os_error()));
    }
    // SAFETY: `fd` is an open anonymous memfd owned by this call.
    if unsafe { ffi::ftruncate(fd, capacity as ffi::OffT) } != 0 {
        let err = io::Error::last_os_error();
        close_fd_logged(fd);
        return Err(AllocError::Ftruncate(err));
    }
    // SAFETY: `rx_target` is exclusively reserved inside `VaWindow` and flanked by `PROT_NONE`
    // guard pages; mapped `PROT_READ | PROT_EXEC` (never writable).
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
        close_fd_logged(fd);
        seal_window_rx_slot(rx_target, capacity, "RX MAP_FIXED failure");
        return Err(AllocError::Mmap("window slab RX view", err));
    }
    let rw_prot = if persistent_rw { ffi::PROT_READ | ffi::PROT_WRITE } else { ffi::PROT_NONE };
    // SAFETY: maps separate non-executable staging view outside the RX window (never PROT_EXEC).
    let rw_ptr = unsafe { ffi::mmap(ptr::null_mut(), capacity, rw_prot, ffi::MAP_SHARED, fd, 0) };
    let rw_err = (rw_ptr == ffi::MAP_FAILED).then(io::Error::last_os_error);
    close_fd_logged(fd);
    if let Some(err) = rw_err {
        seal_window_rx_slot(rx_target, capacity, "RW failure");
        return Err(AllocError::Mmap("window slab RW staging view", err));
    }
    Ok(MappedSlabViews {
        rx_ptr,
        rw_ptr,
        rw_unmap_base: rw_ptr,
        span_base: slot_base,
        span_total: slab_stride,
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
fn map_window_slot(
    slot_base: *mut c_void,
    rx_target: *mut c_void,
    capacity: usize,
    slab_stride: usize,
    _persistent_rw: bool,
) -> Result<MappedSlabViews, AllocError> {
    // SAFETY: promotes only the inner slab body inside the reserved window to `PROT_READ |
    // PROT_EXEC`, keeping flanking guard pages `PROT_NONE` and never RWX.
    if unsafe { ffi::mprotect(rx_target, capacity, ffi::PROT_READ | ffi::PROT_EXEC) } != 0 {
        return Err(AllocError::Mmap("window slab RX mprotect", io::Error::last_os_error()));
    }
    Ok(MappedSlabViews {
        rx_ptr: rx_target,
        rw_ptr: rx_target,
        rw_unmap_base: rx_target,
        span_base: slot_base,
        span_total: slab_stride,
    })
}

#[cfg(not(feature = "std"))]
fn map_window_slot(
    slot_base: *mut c_void,
    rx_target: *mut c_void,
    capacity: usize,
    slab_stride: usize,
    persistent_rw: bool,
) -> Result<MappedSlabViews, AllocError> {
    // SAFETY: promotes only the inner slab body inside the reserved window to `PageProt::ReadExec`,
    // keeping flanking guard pages `PageProt::None` and never RWX.
    unsafe {
        ffi::protect_pages("window slab RX protect", rx_target, capacity, PageProt::ReadExec)?
    };
    if crate::platform::bare_metal_supports_dual_va() {
        let rw_prot = if persistent_rw { PageProt::ReadWrite } else { PageProt::None };
        // SAFETY: maps a disjoint non-executable RW staging alias over `rx_target`.
        let alias_res = unsafe {
            ffi::alloc_rw_alias("window slab RW staging view", rx_target, capacity, rw_prot)
        };
        let rw_ptr = match alias_res {
            Ok(ptr) => ptr,
            Err(err) => {
                // SAFETY: seals `rx_target` back to `PageProt::None` without punching a VA hole.
                let seal_res = unsafe {
                    ffi::protect_pages(
                        "window slab RX rollback seal",
                        rx_target,
                        capacity,
                        PageProt::None,
                    )
                };
                if let Err(seal_err) = seal_res {
                    cit_fatal!(
                        "cit: fatal failure sealing window RX slot after RW alias failure: {seal_err}"
                    );
                }
                return Err(err);
            }
        };
        return Ok(MappedSlabViews {
            rx_ptr: rx_target,
            rw_ptr,
            rw_unmap_base: rw_ptr,
            span_base: slot_base,
            span_total: slab_stride,
        });
    }
    Ok(MappedSlabViews {
        rx_ptr: rx_target,
        rw_ptr: rx_target,
        rw_unmap_base: rx_target,
        span_base: slot_base,
        span_total: slab_stride,
    })
}

#[cfg(all(
    feature = "std",
    any(target_os = "windows", all(target_os = "macos", target_arch = "aarch64"))
))]
fn map_window_slot(
    _slot_base: *mut c_void,
    _rx_target: *mut c_void,
    _capacity: usize,
    _slab_stride: usize,
    _persistent_rw: bool,
) -> Result<MappedSlabViews, AllocError> {
    Err(AllocError::Unsupported("contiguous MAP_FIXED VA window is unsupported on this target"))
}
