//! Pluggable bare-metal `#![no_std]` W^X executable-memory and timing backend (`cit::platform`).
//!
//! When `cit` is compiled with `--no-default-features` (`#![no_std]` + `alloc`), an embedding
//! kernel, RTOS, or bare-metal hypervisor runtime registers a static [`BareMetalExecOps`] table
//! once during boot via [`register_bare_metal_exec_ops`]. All `cit` slab pools
//! ([`crate::JitPageArena`]), standalone allocators ([`crate::MemfdExecAllocator`]), branch
//! chaining, and QSBR timing then execute directly against hardware W^X page tables with zero
//! `std` dependency.
//!
//! - **Minimal 4-hook single-VA integration**: Use [`BareMetalExecOps::minimal`] when the target
//!   kernel/MPU exposes single-VA `alloc_pages` + `protect_pages` + `free_pages`. Slots are
//!   automatically isolated to whole hardware pages (`page_size().max(64)`).
//! - **Full dual-VA sub-page & live branch-chaining integration**: Attach [`BareMetalDualVaOps`]
//!   via [`BareMetalExecOps::with_dual_va`] when the kernel/MMU can map a disjoint non-executable
//!   writable alias over the same physical frames as an `RX` slab, unlocking `64`-byte sub-page
//!   slot packing (`1,024` slots per `64 KiB` slab) and atomic direct branch patching.

use core::ffi::c_void;
use core::fmt;

use crate::alloc::AllocError;
use crate::sync::OnceLock;

/// Strict W^X page protection requested by `cit`'s bare-metal page backend.
///
/// Writable-and-executable (`RWX`) is intentionally unrepresentable in this enum.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PageProt {
    /// Guard / inaccessible page (`PROT_NONE`).
    None = 0,
    /// Read-only non-executable data page (`PROT_READ`).
    ReadOnly = 1,
    /// Writable non-executable staging page (`PROT_READ | PROT_WRITE`).
    ReadWrite = 2,
    /// Executable non-writable code page (`PROT_READ | PROT_EXEC`).
    ReadExec = 3,
}

impl PageProt {
    /// Converts to standard POSIX `PROT_*` bitmask (`0`, `1`, `3`, or `5` — never `7`).
    #[inline]
    #[must_use]
    pub const fn to_posix_bits(self) -> i32 {
        match self {
            Self::None => 0x0,
            Self::ReadOnly => 0x1,
            Self::ReadWrite => 0x1 | 0x2,
            Self::ReadExec => 0x1 | 0x4,
        }
    }

    /// Returns `true` if this protection grants write access (`PageProt::ReadWrite`).
    #[inline]
    #[must_use]
    pub const fn is_writable(self) -> bool {
        matches!(self, Self::ReadWrite)
    }

    /// Returns `true` if this protection grants instruction-fetch access (`PageProt::ReadExec`).
    #[inline]
    #[must_use]
    pub const fn is_executable(self) -> bool {
        matches!(self, Self::ReadExec)
    }
}

/// Optional dual-VA W^X aliasing hooks for bare-metal kernels and hypervisors with MMU page tables.
///
/// Supplying [`BareMetalDualVaOps`] upgrades `#![no_std]` [`crate::JitPageArena`] from single-VA
/// page-isolated `protect_pages` staging to `64`-byte sub-page slot packing and unlocks live
/// atomic direct branch chaining (`patch_branch_atomic` / [`crate::ReverseChainList`]).
#[derive(Clone, Copy)]
pub struct BareMetalDualVaOps {
    /// Maps a disjoint non-executable virtual-address alias (`PageProt::None` or
    /// `PageProt::ReadWrite`, never `PageProt::ReadExec`) of `len` page-aligned bytes backed by
    /// the exact same physical frames as `[rx_ptr, rx_ptr + len)`.
    ///
    /// Returns a `page_size()`-aligned base pointer disjoint from `[rx_ptr, rx_ptr + len)`, or
    /// null on failure.
    pub alloc_rw_alias: unsafe fn(rx_ptr: *mut c_void, len: usize, prot: PageProt) -> *mut c_void,
    /// Unmaps `[rw_ptr, rw_ptr + len)` previously returned by `alloc_rw_alias` without freeing the
    /// underlying physical frames still owned by the primary `rx_ptr` mapping.
    ///
    /// Returns `0` on success or a non-zero error code on failure.
    pub free_rw_alias: unsafe fn(rw_ptr: *mut c_void, len: usize) -> i32,
}

impl fmt::Debug for BareMetalDualVaOps {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BareMetalDualVaOps").finish_non_exhaustive()
    }
}

/// Static function-pointer table supplying bare-metal W^X virtual memory, instruction-cache
/// maintenance, cross-core synchronization, and monotonic timing to `#![no_std]` `cit`.
#[derive(Clone, Copy)]
pub struct BareMetalExecOps {
    /// Returns the hardware page size in bytes (must be a non-zero power of two, e.g. `4096`).
    pub page_size: fn() -> usize,
    /// Reserves and maps `len` page-aligned bytes with initial strict W^X protection `prot`.
    /// Returns a `page_size()`-aligned non-null base pointer or null on failure.
    pub alloc_pages: unsafe fn(len: usize, prot: PageProt) -> *mut c_void,
    /// Transitions `[ptr, ptr + len)` (page-aligned) to strict W^X protection `prot`.
    /// Returns `0` on success or a non-zero error code on failure.
    pub protect_pages: unsafe fn(ptr: *mut c_void, len: usize, prot: PageProt) -> i32,
    /// Releases `[ptr, ptr + len)` previously returned by `alloc_pages`.
    /// Returns `0` on success or a non-zero error code on failure.
    pub free_pages: unsafe fn(ptr: *mut c_void, len: usize) -> i32,
    /// Optional dual-VA W^X aliasing hooks enabling `64`-byte sub-page packing and live direct
    /// branch patching on bare-metal MMU kernels.
    pub dual_va: Option<BareMetalDualVaOps>,
    /// Optional physical-frame decommit hook invoked after sealing a released contiguous
    /// VA-window slab back to [`PageProt::None`], reclaiming physical RAM without punching a hole
    /// in the virtual address reservation.
    pub decommit_pages: Option<unsafe fn(ptr: *mut c_void, len: usize) -> i32>,
    /// Performs architecture-specific D/I-cache maintenance over writable view
    /// `[rw_ptr, rw_ptr + len)` and executable view `[rx_ptr, rx_ptr + len)` (`rw_ptr == rx_ptr`
    /// on single-VA targets). Defaults to [`default_arch_flush_icache`] in [`Self::minimal`].
    pub flush_icache: unsafe fn(rw_ptr: *const u8, rx_ptr: *const u8, len: usize),
    /// Performs a cross-core instruction-stream serialization barrier (e.g. SMP IPI shootdown).
    /// Returns `true` if a cross-core barrier executed, or `false` if unavailable/fallback fence.
    pub sync_core: fn() -> bool,
    /// Returns monotonic elapsed nanoseconds (for QSBR timeouts and compilation telemetry).
    pub monotonic_nanos: fn() -> u64,
    /// Cooperative CPU/thread yield hook called while spinning on contended locks or QSBR waits.
    pub yield_now: fn(),
    /// Returns a non-zero tag uniquely identifying the current hardware thread / CPU (`>= 1`), or
    /// `0` when unknown (fail-closed sentinel that disables cross-core barrier elision).
    pub current_thread_tag: fn() -> u64,
    /// Returns `true` strictly when only a single CPU/worker thread can ever observe JIT code
    /// (enabling single-worker cross-core barrier elision). Fails closed (`false`) by default.
    pub is_single_threaded: fn() -> bool,
    /// Optional non-fatal diagnostic sink for bare-metal warnings (e.g. UART / serial console).
    pub log_warn: Option<fn(fmt::Arguments<'_>)>,
}

const fn default_sync_core() -> bool {
    false
}

const fn default_monotonic_nanos() -> u64 {
    0
}

fn default_yield_now() {
    core::hint::spin_loop();
}

const fn default_current_thread_tag() -> u64 {
    0
}

const fn default_is_single_threaded() -> bool {
    false
}

impl BareMetalExecOps {
    /// Constructs a minimal, fail-closed [`BareMetalExecOps`] table from the 4 mandatory page-table
    /// primitives, pre-configured with [`default_arch_flush_icache`] and conservative SMP defaults
    /// (`dual_va = None`, `current_thread_tag = 0`, `is_single_threaded = false`).
    #[inline]
    #[must_use]
    pub const fn minimal(
        page_size: fn() -> usize,
        alloc_pages: unsafe fn(len: usize, prot: PageProt) -> *mut c_void,
        protect_pages: unsafe fn(ptr: *mut c_void, len: usize, prot: PageProt) -> i32,
        free_pages: unsafe fn(ptr: *mut c_void, len: usize) -> i32,
    ) -> Self {
        Self {
            page_size,
            alloc_pages,
            protect_pages,
            free_pages,
            dual_va: None,
            decommit_pages: None,
            flush_icache: default_arch_flush_icache,
            sync_core: default_sync_core,
            monotonic_nanos: default_monotonic_nanos,
            yield_now: default_yield_now,
            current_thread_tag: default_current_thread_tag,
            is_single_threaded: default_is_single_threaded,
            log_warn: None,
        }
    }

    /// Enables dual-VA W^X aliasing (`64`-byte sub-page slots and live direct branch chaining).
    #[inline]
    #[must_use]
    pub const fn with_dual_va(mut self, dual_va: BareMetalDualVaOps) -> Self {
        self.dual_va = Some(dual_va);
        self
    }

    /// Attaches an optional physical-page decommit hook for released VA-window slabs.
    #[inline]
    #[must_use]
    pub const fn with_decommit_pages(
        mut self,
        decommit_pages: unsafe fn(ptr: *mut c_void, len: usize) -> i32,
    ) -> Self {
        self.decommit_pages = Some(decommit_pages);
        self
    }

    /// Overrides the instruction-cache maintenance hook.
    #[inline]
    #[must_use]
    pub const fn with_flush_icache(
        mut self,
        flush_icache: unsafe fn(rw_ptr: *const u8, rx_ptr: *const u8, len: usize),
    ) -> Self {
        self.flush_icache = flush_icache;
        self
    }

    /// Configures SMP cross-core serialization and thread-identity hooks.
    #[inline]
    #[must_use]
    pub const fn with_smp_hooks(
        mut self,
        sync_core: fn() -> bool,
        current_thread_tag: fn() -> u64,
        is_single_threaded: fn() -> bool,
    ) -> Self {
        self.sync_core = sync_core;
        self.current_thread_tag = current_thread_tag;
        self.is_single_threaded = is_single_threaded;
        self
    }

    /// Configures monotonic nanosecond timing and cooperative spin-wait yielding.
    #[inline]
    #[must_use]
    pub const fn with_timing(mut self, monotonic_nanos: fn() -> u64, yield_now: fn()) -> Self {
        self.monotonic_nanos = monotonic_nanos;
        self.yield_now = yield_now;
        self
    }

    /// Attaches a non-fatal warning sink (e.g. serial console logger).
    #[inline]
    #[must_use]
    pub const fn with_log_warn(mut self, log_warn: fn(fmt::Arguments<'_>)) -> Self {
        self.log_warn = Some(log_warn);
        self
    }
}

impl fmt::Debug for BareMetalExecOps {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BareMetalExecOps")
            .field("has_dual_va", &self.dual_va.is_some())
            .field("has_decommit_pages", &self.decommit_pages.is_some())
            .field("has_log_warn", &self.log_warn.is_some())
            .finish_non_exhaustive()
    }
}

#[cfg(any(test, target_arch = "aarch64"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Aarch64CtrCacheInfo {
    d_line: usize,
    i_line: usize,
    idc: bool,
    dic: bool,
}

#[cfg(any(test, target_arch = "aarch64"))]
#[inline]
const fn decode_aarch64_ctr_el0(ctr_el0: u64) -> Aarch64CtrCacheInfo {
    const MIN_CACHE_LINE: usize = 16;
    let dmin_shift = ((ctr_el0 >> 16) & 0xF) as u32;
    let imin_shift = (ctr_el0 & 0xF) as u32;
    let raw_d = 4_usize << dmin_shift;
    let raw_i = 4_usize << imin_shift;
    Aarch64CtrCacheInfo {
        d_line: if raw_d < MIN_CACHE_LINE { MIN_CACHE_LINE } else { raw_d },
        i_line: if raw_i < MIN_CACHE_LINE { MIN_CACHE_LINE } else { raw_i },
        idc: ((ctr_el0 >> 28) & 1) != 0,
        dic: ((ctr_el0 >> 29) & 1) != 0,
    }
}

/// Architecture-native `#![no_std]` D/I-cache maintenance helper suitable for
/// [`BareMetalExecOps::flush_icache`] across `x86_64`, `aarch64` (`CTR_EL0`-aware dual-VA
/// `dc cvau` + `ic ivau` + `dsb ish` + `isb`), `riscv64` (`fence.i`), and `s390x` (`bcr 14, 0`).
///
/// # Safety
/// When `len > 0`, both `[rw_ptr, rw_ptr + len)` and `[rx_ptr, rx_ptr + len)` must be live mapped
/// virtual address ranges referencing the same underlying physical code bytes (`rw_ptr == rx_ptr`
/// is permitted on single-VA mappings once readable).
pub unsafe fn default_arch_flush_icache(rw_ptr: *const u8, rx_ptr: *const u8, len: usize) {
    if len == 0 {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        use core::sync::atomic::{AtomicU64, Ordering};
        const UNINIT_CTR: u64 = u64::MAX;
        static CACHED_CTR_EL0: AtomicU64 = AtomicU64::new(UNINIT_CTR);

        let mut ctr = CACHED_CTR_EL0.load(Ordering::Relaxed);
        if ctr == UNINIT_CTR {
            // SAFETY: `CTR_EL0` is an architectural cache-geometry register readable from EL0..EL3.
            unsafe {
                core::arch::asm!("mrs {v}, ctr_el0", v = out(reg) ctr, options(nomem, nostack, preserves_flags));
            }
            if ctr != UNINIT_CTR {
                CACHED_CTR_EL0.store(ctr, Ordering::Relaxed);
            }
        }
        let info = decode_aarch64_ctr_el0(ctr);
        // SAFETY: Caller guarantees `[rw_ptr, rw_ptr + len)` and `[rx_ptr, rx_ptr + len)` are live
        // mapped views of the same physical code pages; cache-line rounding stays within those pages.
        unsafe {
            if !info.idc {
                let d_line = info.d_line;
                let rw_aligned = rw_ptr.addr() & !(d_line - 1);
                let rw_span = (rw_ptr.addr() - rw_aligned).saturating_add(len);
                for i in 0..rw_span.div_ceil(d_line) {
                    let addr = rw_aligned.wrapping_add(i * d_line);
                    core::arch::asm!("dc cvau, {a}", a = in(reg) addr, options(nostack, preserves_flags));
                }
            }
            core::arch::asm!("dsb ish", options(nostack, preserves_flags));
            if !info.dic {
                let i_line = info.i_line;
                let rx_aligned = rx_ptr.addr() & !(i_line - 1);
                let rx_span = (rx_ptr.addr() - rx_aligned).saturating_add(len);
                for i in 0..rx_span.div_ceil(i_line) {
                    let addr = rx_aligned.wrapping_add(i * i_line);
                    core::arch::asm!("ic ivau, {a}", a = in(reg) addr, options(nostack, preserves_flags));
                }
            }
            core::arch::asm!("dsb ish", options(nostack, preserves_flags));
            core::arch::asm!("isb", options(nostack, preserves_flags));
        }
    }
    #[cfg(target_arch = "riscv64")]
    {
        let _ = (rw_ptr, rx_ptr);
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        // SAFETY: `fence.i` orders prior stores to instruction memory before fetch on this hart.
        unsafe {
            core::arch::asm!("fence.i", options(nostack, preserves_flags));
        }
    }
    #[cfg(target_arch = "s390x")]
    {
        let _ = (rw_ptr, rx_ptr);
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        // SAFETY: `bcr 14, 0` performs architectural instruction-stream serialization on s390x.
        unsafe {
            core::arch::asm!("bcr 14, 0", options(nostack, preserves_flags));
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "riscv64", target_arch = "s390x")))]
    {
        let _ = (rw_ptr, rx_ptr);
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
    }
}

static BARE_METAL_OPS: OnceLock<&'static BareMetalExecOps> = OnceLock::new();

/// Registers the process/kernel-wide [`BareMetalExecOps`] table used by `#![no_std]` `cit`.
///
/// May be called at most once; subsequent registrations fail closed with [`AllocError::Unsupported`].
///
/// # Safety
/// The caller must guarantee that the hooks in `ops` uphold `cit`'s virtual-memory and concurrency
/// invariants for the lifetime of the program:
/// - `page_size()` consistently returns the same non-zero power-of-two hardware page granularity.
/// - `alloc_pages(len, prot)` returns either null or a `page_size()`-aligned base pointer to at
///   least `len` bytes of freshly mapped, non-aliasing virtual memory with exact W^X protection
///   `prot` (never simultaneously writable and executable) that remains valid until `free_pages`.
/// - `protect_pages(ptr, len, prot)` atomically transitions `[ptr, ptr + len)` to `prot` (removing
///   write permission before returning `0` on `PageProt::ReadExec` / `PageProt::None`, including
///   any required TLB shootdowns).
/// - If `dual_va` is `Some`, `alloc_rw_alias(rx_ptr, len, prot)` returns either null or a
///   `page_size()`-aligned non-executable virtual address range disjoint from `[rx_ptr, rx_ptr + len)`
///   backed by the exact same physical frames, and `free_rw_alias` unmaps only that alias view.
/// - If `is_single_threaded()` returns `true` or `current_thread_tag()` returns a non-zero ID,
///   those values accurately reflect hardware execution threads so cross-core barriers are never
///   unsafely elided on SMP systems.
///
/// # Errors
/// Returns [`AllocError::Unsupported`] if `ops.page_size()` is not a non-zero power of two or if
/// a backend has already been registered.
pub unsafe fn register_bare_metal_exec_ops(
    ops: &'static BareMetalExecOps,
) -> Result<(), AllocError> {
    let page = (ops.page_size)();
    if page == 0 || !page.is_power_of_two() {
        return Err(AllocError::Unsupported(
            "BareMetalExecOps::page_size must return a non-zero power of two",
        ));
    }
    BARE_METAL_OPS
        .set(ops)
        .map_err(|_| AllocError::Unsupported("BareMetalExecOps backend is already registered"))
}

/// Returns the registered [`BareMetalExecOps`] table, if any.
#[inline]
#[must_use]
pub fn bare_metal_exec_ops() -> Option<&'static BareMetalExecOps> {
    #[cfg(all(test, not(feature = "std"), unix, not(target_family = "wasm")))]
    unit_test_backend::ensure_registered();
    BARE_METAL_OPS.get().copied()
}

/// Returns the registered [`BareMetalExecOps`] table or [`AllocError::Unsupported`] if unset.
#[cfg(all(not(feature = "std"), not(target_family = "wasm")))]
#[inline]
pub(crate) fn require_bare_metal_exec_ops() -> Result<&'static BareMetalExecOps, AllocError> {
    bare_metal_exec_ops().ok_or(AllocError::Unsupported(
        "no BareMetalExecOps registered; call cit::register_bare_metal_exec_ops during kernel init",
    ))
}

#[cfg(all(not(feature = "std"), not(target_family = "wasm")))]
#[inline]
pub(crate) fn bare_metal_supports_dual_va() -> bool {
    bare_metal_exec_ops().is_some_and(|ops| ops.dual_va.is_some())
}

#[cfg(not(feature = "std"))]
#[inline]
pub(crate) fn monotonic_nanos() -> u64 {
    bare_metal_exec_ops().map_or(0, |ops| (ops.monotonic_nanos)())
}

#[cfg(not(feature = "std"))]
#[inline]
pub(crate) fn yield_now() {
    if let Some(ops) = bare_metal_exec_ops() {
        (ops.yield_now)();
    } else {
        core::hint::spin_loop();
    }
}

#[cfg(not(feature = "std"))]
#[inline]
pub(crate) fn current_thread_tag() -> u64 {
    bare_metal_exec_ops().map_or(0, |ops| (ops.current_thread_tag)())
}

#[cfg(not(feature = "std"))]
#[inline]
pub(crate) fn emit_warn(args: fmt::Arguments<'_>) {
    if let Some(ops) = bare_metal_exec_ops() {
        if let Some(logger) = ops.log_warn {
            logger(args);
        }
    }
}

#[cfg(all(test, not(feature = "std"), unix, not(target_family = "wasm")))]
mod unit_test_backend {
    use core::ffi::c_void;
    use core::ptr;
    use core::sync::atomic::{AtomicU64, Ordering};
    #[cfg(any(target_os = "linux", target_os = "android"))]
    use std::sync::Mutex as StdMutex;
    use std::sync::OnceLock as StdOnceLock;
    use std::time::Instant;
    #[cfg(any(target_os = "linux", target_os = "android"))]
    use std::vec::Vec;

    #[cfg(any(target_os = "linux", target_os = "android"))]
    use super::BareMetalDualVaOps;
    use super::{
        default_arch_flush_icache, register_bare_metal_exec_ops, BareMetalExecOps, PageProt,
        BARE_METAL_OPS,
    };

    #[cfg(any(target_os = "linux", target_os = "android"))]
    const MAP_SHARED: i32 = 0x01;
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    const MAP_PRIVATE: i32 = 0x02;
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    const MAP_ANONYMOUS: i32 = 0x1000;
    const MAP_FAILED: *mut c_void = usize::MAX as *mut c_void;

    #[cfg(any(target_os = "linux", target_os = "android"))]
    const SC_PAGESIZE: i32 = 30;
    #[cfg(target_os = "macos")]
    const SC_PAGESIZE: i32 = 29;
    #[cfg(not(any(target_os = "linux", target_os = "android", target_os = "macos")))]
    const SC_PAGESIZE: i32 = 47;

    #[cfg(all(any(target_os = "linux", target_os = "android"), target_arch = "x86_64"))]
    const SYS_MEMFD_CREATE: isize = 319;
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        any(target_arch = "aarch64", target_arch = "riscv64")
    ))]
    const SYS_MEMFD_CREATE: isize = 279;
    #[cfg(all(any(target_os = "linux", target_os = "android"), target_arch = "s390x"))]
    const SYS_MEMFD_CREATE: isize = 350;

    unsafe extern "C" {
        fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: isize,
        ) -> *mut c_void;
        fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
        fn sysconf(name: i32) -> isize;
        #[cfg(any(target_os = "linux", target_os = "android"))]
        fn syscall(num: isize, ...) -> isize;
        #[cfg(any(target_os = "linux", target_os = "android"))]
        fn ftruncate(fd: i32, length: i64) -> i32;
        #[cfg(any(target_os = "linux", target_os = "android"))]
        fn close(fd: i32) -> i32;
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    struct RegionRecord {
        base: usize,
        len: usize,
        fd: i32,
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    static REGIONS: StdOnceLock<StdMutex<Vec<RegionRecord>>> = StdOnceLock::new();
    static START_INSTANT: StdOnceLock<Instant> = StdOnceLock::new();
    static NEXT_TEST_TID: AtomicU64 = AtomicU64::new(1);

    fn test_page_size() -> usize {
        // SAFETY: `sysconf(_SC_PAGESIZE)` is a thread-safe POSIX query.
        let rc = unsafe { sysconf(SC_PAGESIZE) };
        if rc > 0 && (rc as usize).is_power_of_two() {
            rc as usize
        } else {
            4096
        }
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    unsafe fn test_alloc_pages(len: usize, prot: PageProt) -> *mut c_void {
        // SAFETY: Creates an anonymous memfd of `len` bytes and maps it `MAP_SHARED` so
        // `test_alloc_rw_alias` can map disjoint writable aliases over the exact same pages.
        unsafe {
            let fd = syscall(SYS_MEMFD_CREATE, c"cit-nostd-ut".as_ptr(), 0usize) as i32;
            if fd < 0 {
                return ptr::null_mut();
            }
            if ftruncate(fd, len as i64) != 0 {
                let _ = close(fd);
                return ptr::null_mut();
            }
            let ptr = mmap(ptr::null_mut(), len, prot.to_posix_bits(), MAP_SHARED, fd, 0);
            if ptr == MAP_FAILED {
                let _ = close(fd);
                return ptr::null_mut();
            }
            let table = REGIONS.get_or_init(|| StdMutex::new(Vec::new()));
            table.lock().expect("regions lock").push(RegionRecord { base: ptr.addr(), len, fd });
            ptr
        }
    }

    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    unsafe fn test_alloc_pages(len: usize, prot: PageProt) -> *mut c_void {
        // SAFETY: Anonymous private mapping with strict W^X `prot.to_posix_bits()`.
        let ptr = unsafe {
            mmap(ptr::null_mut(), len, prot.to_posix_bits(), MAP_PRIVATE | MAP_ANONYMOUS, -1, 0)
        };
        if ptr == MAP_FAILED {
            ptr::null_mut()
        } else {
            ptr
        }
    }

    unsafe fn test_protect_pages(ptr: *mut c_void, len: usize, prot: PageProt) -> i32 {
        // SAFETY: Caller passes page-aligned sub-range of a live mapping.
        unsafe { mprotect(ptr, len, prot.to_posix_bits()) }
    }

    unsafe fn test_free_pages(ptr: *mut c_void, len: usize) -> i32 {
        #[cfg(any(target_os = "linux", target_os = "android"))]
        if let Some(table) = REGIONS.get() {
            let mut guard = table.lock().expect("regions lock");
            if let Some(idx) = guard.iter().position(|r| r.base == ptr.addr() && r.len == len) {
                let rec = guard.swap_remove(idx);
                drop(guard);
                // SAFETY: `rec.fd` is exclusively owned by this primary mapping record.
                unsafe {
                    let _ = close(rec.fd);
                }
            }
        }
        // SAFETY: Caller passes owned mapping from `test_alloc_pages`.
        unsafe { munmap(ptr, len) }
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    unsafe fn test_alloc_rw_alias(rx_ptr: *mut c_void, len: usize, prot: PageProt) -> *mut c_void {
        if prot.is_executable() {
            return ptr::null_mut();
        }
        let Some(table) = REGIONS.get() else {
            return ptr::null_mut();
        };
        let rx_addr = rx_ptr.addr();
        let found = {
            let guard = table.lock().expect("regions lock");
            guard
                .iter()
                .find(|r| {
                    rx_addr >= r.base && rx_addr.saturating_add(len) <= r.base.saturating_add(r.len)
                })
                .map(|r| (r.fd, (rx_addr - r.base) as isize))
        };
        let Some((fd, offset)) = found else {
            return ptr::null_mut();
        };
        // SAFETY: Maps a disjoint `MAP_SHARED` non-executable alias over `fd` at `offset`.
        let rw =
            unsafe { mmap(ptr::null_mut(), len, prot.to_posix_bits(), MAP_SHARED, fd, offset) };
        if rw == MAP_FAILED {
            ptr::null_mut()
        } else {
            rw
        }
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    unsafe fn test_free_rw_alias(rw_ptr: *mut c_void, len: usize) -> i32 {
        // SAFETY: `rw_ptr` is a separate `mmap` view returned by `test_alloc_rw_alias`.
        unsafe { munmap(rw_ptr, len) }
    }

    fn test_sync_core() -> bool {
        true
    }

    fn test_monotonic_nanos() -> u64 {
        let base = START_INSTANT.get_or_init(Instant::now);
        u64::try_from(base.elapsed().as_nanos()).unwrap_or(u64::MAX)
    }

    fn test_yield_now() {
        std::thread::yield_now();
    }

    fn test_current_thread_tag() -> u64 {
        std::thread_local! {
            static TAG: u64 = NEXT_TEST_TID.fetch_add(1, Ordering::Relaxed);
        }
        TAG.with(|&t| t)
    }

    fn test_is_single_threaded() -> bool {
        NEXT_TEST_TID.load(Ordering::Acquire) <= 2
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    static UNIT_TEST_OPS: BareMetalExecOps = BareMetalExecOps::minimal(
        test_page_size,
        test_alloc_pages,
        test_protect_pages,
        test_free_pages,
    )
    .with_dual_va(BareMetalDualVaOps {
        alloc_rw_alias: test_alloc_rw_alias,
        free_rw_alias: test_free_rw_alias,
    })
    .with_flush_icache(default_arch_flush_icache)
    .with_smp_hooks(test_sync_core, test_current_thread_tag, test_is_single_threaded)
    .with_timing(test_monotonic_nanos, test_yield_now);

    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    static UNIT_TEST_OPS: BareMetalExecOps = BareMetalExecOps::minimal(
        test_page_size,
        test_alloc_pages,
        test_protect_pages,
        test_free_pages,
    )
    .with_flush_icache(default_arch_flush_icache)
    .with_smp_hooks(test_sync_core, test_current_thread_tag, test_is_single_threaded)
    .with_timing(test_monotonic_nanos, test_yield_now);

    pub(super) fn ensure_registered() {
        if BARE_METAL_OPS.get().is_none() {
            // SAFETY: `UNIT_TEST_OPS` delegates to page-aligned POSIX `mmap`/`mprotect`/`munmap`
            // with per-thread TLS tags and strict non-RWX `PageProt` mappings.
            let _ = unsafe { register_bare_metal_exec_ops(&UNIT_TEST_OPS) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{decode_aarch64_ctr_el0, Aarch64CtrCacheInfo, BareMetalExecOps, PageProt};
    use core::ffi::c_void;
    use core::ptr;

    fn dummy_page_size() -> usize {
        panic!("Debug::fmt must never invoke BareMetalExecOps::page_size()")
    }

    unsafe fn dummy_alloc(_len: usize, _prot: PageProt) -> *mut c_void {
        ptr::null_mut()
    }

    unsafe fn dummy_protect(_ptr: *mut c_void, _len: usize, _prot: PageProt) -> i32 {
        -1
    }

    unsafe fn dummy_free(_ptr: *mut c_void, _len: usize) -> i32 {
        0
    }

    #[test]
    fn minimal_builder_defaults_are_fail_closed_and_debug_is_side_effect_free() {
        let ops =
            BareMetalExecOps::minimal(dummy_page_size, dummy_alloc, dummy_protect, dummy_free);
        assert!(ops.dual_va.is_none());
        assert!(ops.decommit_pages.is_none());
        assert!(ops.log_warn.is_none());
        assert!(!(ops.sync_core)());
        assert_eq!((ops.current_thread_tag)(), 0, "default thread tag must be 0 unknown sentinel");
        assert!(!(ops.is_single_threaded)(), "default single-threaded probe must fail closed");

        // `fmt::Debug` must not call `dummy_page_size()` (which panics).
        let formatted = rust_alloc::format!("{ops:?}");
        assert!(formatted.contains("BareMetalExecOps"));
        assert!(formatted.contains("has_dual_va: false"));

        assert!(!PageProt::None.is_writable() && !PageProt::None.is_executable());
        assert!(!PageProt::ReadOnly.is_writable() && !PageProt::ReadOnly.is_executable());
        assert!(PageProt::ReadWrite.is_writable() && !PageProt::ReadWrite.is_executable());
        assert!(!PageProt::ReadExec.is_writable() && PageProt::ReadExec.is_executable());
    }

    #[test]
    fn decode_aarch64_ctr_el0_matches_arm_architecture_spec() {
        assert_eq!(
            decode_aarch64_ctr_el0((4u64 << 16) | 4u64),
            Aarch64CtrCacheInfo { d_line: 64, i_line: 64, idc: false, dic: false }
        );
        assert_eq!(
            decode_aarch64_ctr_el0((1u64 << 29) | (1u64 << 28) | 1u64),
            Aarch64CtrCacheInfo { d_line: 16, i_line: 16, idc: true, dic: true }
        );
    }
}
