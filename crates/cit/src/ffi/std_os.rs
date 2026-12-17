//! Minimal raw OS FFI for W^X executable memory management across 64-bit targets.
//!
//! Declares only the handful of OS primitives required by [`crate::alloc`] and [`crate::slab`]
//! without taking external `libc` or `windows-sys` crate dependencies across all four Cranelift
//! 64-bit CPUs (`x86_64`, `aarch64`, `riscv64`, `s390x`):
//! - **Linux, Android, and FreeBSD**: anonymous in-memory file (`memfd_create`, with `MFD_EXEC`
//!   auto-probing on Linux 6.3+) + dual `mmap` so executable (`PROT_READ | PROT_EXEC`) and staging
//!   (`PROT_READ | PROT_WRITE`) views occupy distinct virtual addresses and no page is ever
//!   simultaneously writable and executable.
//! - **macOS**: Apple Silicon (`aarch64`) uses `MAP_JIT` with per-thread hardware W^X
//!   enforcement via `pthread_jit_write_protect_np` and `sys_icache_invalidate`; Intel
//!   (`x86_64`) uses strict `mprotect` W^X (`PROT_READ | PROT_WRITE` ↔ `PROT_READ | PROT_EXEC`)
//!   flanked by `PROT_NONE` guard pages.
//! - **OpenBSD, NetBSD, DragonFly, illumos, and Solaris**: strict `mprotect` W^X
//!   (`PROT_READ | PROT_WRITE` ↔ `PROT_READ | PROT_EXEC`) flanked by `PROT_NONE` guard pages.
//! - **Windows (`x86_64` and `aarch64`)**: anonymous pagefile-backed section
//!   (`CreateFileMappingW`) with disjoint `PAGE_EXECUTE_READ` and `PAGE_NOACCESS`/`PAGE_READWRITE`
//!   views flanked by `PAGE_NOACCESS` placeholder guards, plus `VirtualAlloc` + `VirtualProtect` +
//!   `FlushInstructionCache` for standalone guarded code buffers.

#[cfg(not(target_pointer_width = "64"))]
compile_error!("cit requires a 64-bit target architecture (target_pointer_width = \"64\")");

#[cfg(not(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x"
)))]
compile_error!("cit requires target_arch = \"x86_64\", \"aarch64\", \"riscv64\", or \"s390x\"");

#[cfg(not(any(
    target_os = "linux",
    target_os = "android",
    target_os = "freebsd",
    target_os = "macos",
    target_os = "openbsd",
    target_os = "netbsd",
    target_os = "dragonfly",
    target_os = "illumos",
    target_os = "solaris",
    target_os = "windows"
)))]
compile_error!(
    "cit requires target_os = \"linux\", \"android\", \"freebsd\", \"macos\", \"openbsd\", \
     \"netbsd\", \"dragonfly\", \"illumos\", \"solaris\", or \"windows\""
);

use std::os::raw::c_void;

#[cfg(unix)]
use std::os::raw::{c_int, c_long};

#[cfg(any(target_os = "linux", target_os = "android", target_os = "freebsd"))]
use std::os::raw::{c_char, c_uint};

/// C `size_t` (byte counts passed to OS virtual-memory routines).
pub type SizeT = usize;
/// C `off_t` (64-bit file offsets/lengths for `ftruncate` and `mmap`).
pub type OffT = i64;

/// Pages may not be accessed (`PROT_NONE`).
#[cfg(unix)]
pub const PROT_NONE: c_int = 0x0;
/// Pages may be read (`PROT_READ`).
#[cfg(unix)]
pub const PROT_READ: c_int = 0x1;
/// Pages may be written (`PROT_WRITE`).
#[cfg(unix)]
pub const PROT_WRITE: c_int = 0x2;
/// Pages may be executed (`PROT_EXEC`).
#[cfg(unix)]
pub const PROT_EXEC: c_int = 0x4;

/// Share mapping updates across aliases (`MAP_SHARED`).
#[cfg(unix)]
pub const MAP_SHARED: c_int = 0x01;
/// Private copy-on-write mapping (`MAP_PRIVATE`).
#[cfg(unix)]
pub const MAP_PRIVATE: c_int = 0x02;
/// Overlay mapping at the exact requested page-aligned address (`MAP_FIXED`).
#[cfg(unix)]
pub const MAP_FIXED: c_int = 0x10;

/// Anonymous mapping not backed by any file (`MAP_ANONYMOUS` on Linux/Android).
#[cfg(any(target_os = "linux", target_os = "android"))]
pub const MAP_ANONYMOUS: c_int = 0x20;
/// Anonymous mapping not backed by any file (`MAP_ANON` on BSDs and macOS).
#[cfg(any(
    target_os = "freebsd",
    target_os = "macos",
    target_os = "openbsd",
    target_os = "netbsd",
    target_os = "dragonfly"
))]
pub const MAP_ANONYMOUS: c_int = 0x1000;
/// Anonymous mapping not backed by any file (`MAP_ANON` on illumos/Solaris).
#[cfg(any(target_os = "illumos", target_os = "solaris"))]
pub const MAP_ANONYMOUS: c_int = 0x0100;

/// macOS hardened-runtime JIT mapping flag (`MAP_JIT`).
#[cfg(target_os = "macos")]
pub const MAP_JIT: c_int = 0x0800;

/// Sentinel returned by `mmap` on failure (`(void *)-1`).
#[cfg(unix)]
pub const MAP_FAILED: *mut c_void = usize::MAX as *mut c_void;

/// `sysconf` selector for the OS base page size (`_SC_PAGESIZE`).
#[cfg(target_os = "linux")]
pub const _SC_PAGESIZE: c_int = 30;
/// `sysconf` selector for the OS base page size (`_SC_PAGESIZE` on Bionic).
#[cfg(target_os = "android")]
pub const _SC_PAGESIZE: c_int = 39;
/// `sysconf` selector for the OS base page size (`_SC_PAGESIZE` on FreeBSD).
#[cfg(target_os = "freebsd")]
pub const _SC_PAGESIZE: c_int = 47;
/// `sysconf` selector for the OS base page size (`_SC_PAGESIZE` on macOS).
#[cfg(target_os = "macos")]
pub const _SC_PAGESIZE: c_int = 29;

/// Set close-on-exec on the anonymous file descriptor (`MFD_CLOEXEC`).
#[cfg(any(target_os = "linux", target_os = "android", target_os = "freebsd"))]
pub const MFD_CLOEXEC: c_uint = 0x0001;

/// Explicitly mark an anonymous memfd as executable (`MFD_EXEC`, Linux 6.3+ `vm.memfd_noexec=1`).
#[cfg(target_os = "linux")]
pub const MFD_EXEC: c_uint = 0x0010;

/// Refuse to follow trailing symbolic links during `open(2)` (`O_NOFOLLOW` on Linux/Android
/// `aarch64`, matching `arch/arm64/include/uapi/asm/fcntl.h`).
#[cfg(all(any(target_os = "linux", target_os = "android"), target_arch = "aarch64"))]
pub const O_NOFOLLOW: c_int = 0o100_000;
/// Refuse to follow trailing symbolic links during `open(2)` (`O_NOFOLLOW` on Linux/Android
/// `x86_64`/`riscv64`/`s390x`, matching `include/uapi/asm-generic/fcntl.h`).
#[cfg(all(
    any(target_os = "linux", target_os = "android"),
    any(target_arch = "x86_64", target_arch = "riscv64", target_arch = "s390x")
))]
pub const O_NOFOLLOW: c_int = 0o400_000;
/// Non-blocking file open flag (`O_NONBLOCK` on Linux/Android `x86_64`/`aarch64`/`riscv64`/`s390x`,
/// preventing `open(O_WRONLY)` from blocking on pre-created FIFOs).
#[cfg(any(target_os = "linux", target_os = "android"))]
pub const O_NONBLOCK: c_int = 0o4_000;

#[cfg(all(target_os = "android", target_arch = "x86_64"))]
const SYS_MEMFD_CREATE: c_long = 319;
#[cfg(all(target_os = "android", any(target_arch = "aarch64", target_arch = "riscv64")))]
const SYS_MEMFD_CREATE: c_long = 279;

#[cfg(all(target_arch = "riscv64", any(target_os = "linux", target_os = "android")))]
const SYS_RISCV_FLUSH_ICACHE: c_long = 259;

/// Linux `membarrier(2)` syscall number (`arch/x86/entry/syscalls/syscall_64.tbl`: `324`).
#[cfg(all(target_arch = "x86_64", any(target_os = "linux", target_os = "android")))]
const SYS_MEMBARRIER: c_long = 324;
/// Linux `membarrier(2)` syscall number (`include/uapi/asm-generic/unistd.h`: `283`).
#[cfg(all(
    any(target_arch = "aarch64", target_arch = "riscv64"),
    any(target_os = "linux", target_os = "android")
))]
const SYS_MEMBARRIER: c_long = 283;
/// Linux `membarrier(2)` syscall number (`arch/s390/kernel/syscalls/syscall.tbl`: `356`).
#[cfg(all(target_arch = "s390x", any(target_os = "linux", target_os = "android")))]
const SYS_MEMBARRIER: c_long = 356;

/// `MEMBARRIER_CMD_PRIVATE_EXPEDITED_SYNC_CORE` (`1 << 5`, `include/uapi/linux/membarrier.h`).
#[cfg(any(target_os = "linux", target_os = "android"))]
pub const MEMBARRIER_CMD_PRIVATE_EXPEDITED_SYNC_CORE: c_int = 1 << 5;
/// `MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED_SYNC_CORE` (`1 << 6`, `include/uapi/linux/membarrier.h`).
#[cfg(any(target_os = "linux", target_os = "android"))]
pub const MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED_SYNC_CORE: c_int = 1 << 6;
/// `MADV_DONTNEED` (`4`, `include/uapi/asm-generic/mman-common.h`).
///
/// On `MAP_SHARED` `memfd` (`shmem`) mappings this zaps only the target VMA's page-table entries
/// without discarding underlying backing pages or affecting sibling mappings.
#[cfg(any(target_os = "linux", target_os = "android"))]
pub const MADV_DONTNEED: c_int = 4;

#[cfg(unix)]
extern "C" {
    /// Create an anonymous RAM-backed file descriptor (`memfd_create` on Linux/FreeBSD).
    #[cfg(any(target_os = "linux", target_os = "freebsd"))]
    pub fn memfd_create(name: *const c_char, flags: c_uint) -> c_int;

    /// Invoke a raw kernel system call (Linux/Android `SYS_membarrier`, Android
    /// `SYS_memfd_create`, RISC-V Linux/Android `SYS_riscv_flush_icache`).
    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn syscall(num: c_long, ...) -> c_long;

    /// Set the byte length of `fd`.
    pub fn ftruncate(fd: c_int, length: OffT) -> c_int;

    /// Map `length` bytes into the calling process's virtual address space.
    pub fn mmap(
        addr: *mut c_void,
        length: SizeT,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: OffT,
    ) -> *mut c_void;

    /// Update memory protection flags on `[addr, addr + length)`.
    pub fn mprotect(addr: *mut c_void, length: SizeT, prot: c_int) -> c_int;

    /// Give the kernel memory-usage advice for `[addr, addr + length)`.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    pub fn madvise(addr: *mut c_void, length: SizeT, advice: c_int) -> c_int;

    /// Unmap `[addr, addr + length)` from the calling process's address space.
    pub fn munmap(addr: *mut c_void, length: SizeT) -> c_int;

    /// Close file descriptor `fd`.
    pub fn close(fd: c_int) -> c_int;

    /// Query the calling process's effective user ID (`geteuid(2)`).
    #[cfg(any(target_os = "linux", target_os = "android"))]
    pub fn geteuid() -> u32;

    /// Query runtime system configuration value `name`.
    pub fn sysconf(name: c_int) -> c_long;

    /// Query the OS base page size directly on BSDs and illumos/Solaris.
    #[cfg(any(
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly",
        target_os = "illumos",
        target_os = "solaris"
    ))]
    pub fn getpagesize() -> c_int;

    /// Toggle per-thread `MAP_JIT` write protection on Apple Silicon macOS
    /// (`0` = writable, `1` = executable).
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub fn pthread_jit_write_protect_np(enabled: c_int);

    /// Invalidate the instruction cache for `[start, start + len)` on Apple Silicon macOS.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub fn sys_icache_invalidate(start: *mut c_void, len: SizeT);
}

// ============================================================================
// Windows 64-bit (`x86_64` & `aarch64`) Win32 W^X Primitives
// ============================================================================

/// Win32 `HANDLE` pointer.
#[cfg(target_os = "windows")]
pub type WinHandle = *mut c_void;

/// Win32 `INVALID_HANDLE_VALUE` (`(HANDLE)(LONG_PTR)-1`, selects the system paging file).
#[cfg(target_os = "windows")]
pub const INVALID_HANDLE_VALUE: WinHandle = usize::MAX as WinHandle;

/// Win32 `MEM_COMMIT` (`0x1000`).
#[cfg(target_os = "windows")]
pub const MEM_COMMIT: u32 = 0x0000_1000;
/// Win32 `MEM_RESERVE` (`0x2000`).
#[cfg(target_os = "windows")]
pub const MEM_RESERVE: u32 = 0x0000_2000;
/// Win32 `MEM_RELEASE` (`0x8000`).
#[cfg(target_os = "windows")]
pub const MEM_RELEASE: u32 = 0x0000_8000;

/// Win32 `PAGE_NOACCESS` (`0x01`).
#[cfg(target_os = "windows")]
pub const PAGE_NOACCESS: u32 = 0x01;
/// Win32 `PAGE_READWRITE` (`0x04`).
#[cfg(target_os = "windows")]
pub const PAGE_READWRITE: u32 = 0x04;
/// Win32 `PAGE_EXECUTE_READ` (`0x20`).
#[cfg(target_os = "windows")]
pub const PAGE_EXECUTE_READ: u32 = 0x20;
/// Win32 `PAGE_EXECUTE_READWRITE` (`0x40` — used ONLY as the maximum section-object capability
/// in `CreateFileMappingW`, NEVER mapped into any single virtual view).
#[cfg(target_os = "windows")]
pub const PAGE_EXECUTE_READWRITE_SECTION_CAP: u32 = 0x40;

/// Win32 `FILE_MAP_WRITE` (`0x02`, implies read+write view without execute).
#[cfg(target_os = "windows")]
pub const FILE_MAP_WRITE: u32 = 0x0002;
/// Win32 `FILE_MAP_READ` (`0x04`).
#[cfg(target_os = "windows")]
pub const FILE_MAP_READ: u32 = 0x0004;
/// Win32 `FILE_MAP_EXECUTE` (`0x20`).
#[cfg(target_os = "windows")]
pub const FILE_MAP_EXECUTE: u32 = 0x0020;

/// Win32 `SYSTEM_INFO` layout on 64-bit Windows (`GetSystemInfo`).
#[cfg(target_os = "windows")]
#[repr(C)]
pub struct SystemInfo {
    /// Processor architecture and reserved header word.
    pub oem_id: u32,
    /// Base virtual-memory page size in bytes (`dwPageSize`).
    pub page_size: u32,
    /// Lowest accessible user-mode address.
    pub min_app_addr: *mut c_void,
    /// Highest accessible user-mode address.
    pub max_app_addr: *mut c_void,
    /// Active processor affinity mask.
    pub active_processor_mask: usize,
    /// Logical processor count.
    pub number_of_processors: u32,
    /// Legacy processor type.
    pub processor_type: u32,
    /// Virtual-memory reservation alignment granularity (`dwAllocationGranularity`, 64 KiB).
    pub allocation_granularity: u32,
    /// Architecture-specific processor level.
    pub processor_level: u16,
    /// Architecture-specific processor revision.
    pub processor_revision: u16,
}

#[cfg(target_os = "windows")]
#[link(name = "kernel32")]
extern "system" {
    /// Query host page size and allocation granularity.
    pub fn GetSystemInfo(info: *mut SystemInfo);
    /// Return pseudo-handle for the calling process.
    pub fn GetCurrentProcess() -> WinHandle;
    /// Reserve or commit virtual address pages.
    pub fn VirtualAlloc(
        addr: *mut c_void,
        size: SizeT,
        alloc_type: u32,
        protect: u32,
    ) -> *mut c_void;
    /// Update page protection flags on `[addr, addr + size)`.
    pub fn VirtualProtect(
        addr: *mut c_void,
        size: SizeT,
        new_protect: u32,
        old_protect: *mut u32,
    ) -> i32;
    /// Release or decommit virtual address pages.
    pub fn VirtualFree(addr: *mut c_void, size: SizeT, free_type: u32) -> i32;
    /// Flush instruction cache lines for `[base_addr, base_addr + size)`.
    pub fn FlushInstructionCache(process: WinHandle, base_addr: *const c_void, size: SizeT) -> i32;
    /// Issue an inter-processor barrier across all processors running threads of this process.
    pub fn FlushProcessWriteBuffers();
    /// Create an anonymous pagefile-backed section object when `file == INVALID_HANDLE_VALUE`.
    pub fn CreateFileMappingW(
        file: WinHandle,
        attrs: *mut c_void,
        protect: u32,
        max_size_high: u32,
        max_size_low: u32,
        name: *const u16,
    ) -> WinHandle;
    /// Map a view of a section object into the calling process with independent page protection.
    pub fn MapViewOfFile(
        mapping: WinHandle,
        desired_access: u32,
        offset_high: u32,
        offset_low: u32,
        bytes_to_map: SizeT,
    ) -> *mut c_void;
    /// Unmap a section view created by `MapViewOfFile`.
    pub fn UnmapViewOfFile(base_addr: *const c_void) -> i32;
    /// Close an open Win32 kernel handle.
    pub fn CloseHandle(object: WinHandle) -> i32;
}

/// Create an anonymous close-on-exec in-memory file descriptor.
///
/// On Linux 6.3+, probes `MFD_CLOEXEC | MFD_EXEC` (satisfying `vm.memfd_noexec=1` kernels) and
/// caches fallback to `MFD_CLOEXEC` on pre-6.3 kernels that return `EINVAL`.
///
/// # Safety
/// `name` must be a valid pointer to a NUL-terminated C string.
#[cfg(any(target_os = "linux", target_os = "android", target_os = "freebsd"))]
#[inline]
pub unsafe fn create_anon_fd(name: *const c_char) -> c_int {
    #[cfg(target_os = "linux")]
    {
        use std::sync::atomic::{AtomicBool, Ordering};
        static MFD_EXEC_SUPPORTED: AtomicBool = AtomicBool::new(true);

        if MFD_EXEC_SUPPORTED.load(Ordering::Relaxed) {
            // SAFETY: caller guarantees `name` is a valid NUL-terminated C string.
            let fd = unsafe { memfd_create(name, MFD_CLOEXEC | MFD_EXEC) };
            if fd >= 0 {
                return fd;
            }
            if std::io::Error::last_os_error().kind() != std::io::ErrorKind::InvalidInput {
                return fd;
            }
            MFD_EXEC_SUPPORTED.store(false, Ordering::Relaxed);
        }
        // SAFETY: caller guarantees `name` is a valid NUL-terminated C string.
        unsafe { memfd_create(name, MFD_CLOEXEC) }
    }
    #[cfg(target_os = "freebsd")]
    {
        // SAFETY: caller guarantees `name` is a valid NUL-terminated C string.
        unsafe { memfd_create(name, MFD_CLOEXEC) }
    }
    #[cfg(target_os = "android")]
    {
        // SAFETY: `SYS_memfd_create(const char *name, unsigned int flags)` takes `name` and flags.
        let rc = unsafe { syscall(SYS_MEMFD_CREATE, name, MFD_CLOEXEC) };
        if rc < 0 {
            -1
        } else {
            rc as c_int
        }
    }
}

#[cfg(any(
    test,
    all(target_arch = "aarch64", not(any(target_os = "macos", target_os = "windows")))
))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Aarch64CacheInfo {
    d_line: usize,
    i_line: usize,
    idc: bool,
    dic: bool,
}

#[cfg(any(
    test,
    all(target_arch = "aarch64", not(any(target_os = "macos", target_os = "windows")))
))]
const fn decode_ctr_el0(ctr: u64) -> Aarch64CacheInfo {
    const MIN_CACHE_LINE: usize = 16;
    const LINE_FIELD_MASK: u64 = 0xf;
    const DMINLINE_SHIFT: u32 = 16;
    const IDC_BIT_SHIFT: u32 = 28;
    const DIC_BIT_SHIFT: u32 = 29;
    const WORD_BYTES: usize = 4;

    let d_exp = ((ctr >> DMINLINE_SHIFT) & LINE_FIELD_MASK) as u32;
    let i_exp = (ctr & LINE_FIELD_MASK) as u32;
    let d_raw = WORD_BYTES << d_exp;
    let i_raw = WORD_BYTES << i_exp;
    let d_line = if d_raw < MIN_CACHE_LINE { MIN_CACHE_LINE } else { d_raw };
    let i_line = if i_raw < MIN_CACHE_LINE { MIN_CACHE_LINE } else { i_raw };
    let idc = ((ctr >> IDC_BIT_SHIFT) & 1) != 0;
    let dic = ((ctr >> DIC_BIT_SHIFT) & 1) != 0;
    Aarch64CacheInfo { d_line, i_line, idc, dic }
}

#[cfg(all(target_arch = "aarch64", not(any(target_os = "macos", target_os = "windows"))))]
#[inline]
fn aarch64_cache_info() -> Aarch64CacheInfo {
    static CACHE_INFO: std::sync::OnceLock<Aarch64CacheInfo> = std::sync::OnceLock::new();
    *CACHE_INFO.get_or_init(|| {
        let ctr: u64;
        // SAFETY: `CTR_EL0` is an architectural EL0-readable cache-type register on AArch64
        // Unix kernels (trapped and sanitized across heterogeneous cores when necessary).
        unsafe {
            core::arch::asm!(
                "mrs {0}, ctr_el0",
                out(reg) ctr,
                options(nomem, nostack, preserves_flags),
            );
        }
        decode_ctr_el0(ctr)
    })
}

/// Synchronize data and instruction caches across a freshly written W^X region of `len` bytes.
///
/// On dual-mapped targets, cleans D-cache lines via `rw_ptr` (while `rw_ptr` is still mapped
/// readable/writable) and invalidates I-cache lines via `rx_ptr` before emitting completion
/// barriers. Supports `x86_64`, `aarch64`, `riscv64`, and `s390x`.
///
/// # Safety
/// Both `[rw_ptr, rw_ptr + len)` and `[rx_ptr, rx_ptr + len)` must be valid mapped ranges
/// referencing the same backing bytes at the time of the call.
#[inline]
#[cfg(target_os = "windows")]
pub unsafe fn flush_icache_dual_va(_rw_ptr: *const u8, rx_ptr: *const u8, len: usize) {
    if len == 0 {
        return;
    }
    // SAFETY: caller guarantees `[rx_ptr, rx_ptr + len)` is a live executable mapping in self.
    unsafe { flush_icache_windows(rx_ptr, len) };
}

#[cfg(all(target_arch = "x86_64", not(target_os = "windows")))]
pub unsafe fn flush_icache_dual_va(_rw_ptr: *const u8, _rx_ptr: *const u8, len: usize) {
    if len == 0 {
        return;
    }
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
}

#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
pub unsafe fn flush_icache_dual_va(_rw_ptr: *const u8, rx_ptr: *const u8, len: usize) {
    if len == 0 {
        return;
    }
    // SAFETY: caller guarantees `[rx_ptr, rx_ptr + len)` is a valid `MAP_JIT` range.
    unsafe {
        sys_icache_invalidate(rx_ptr.cast_mut().cast::<c_void>(), len);
        core::arch::asm!("isb", options(nostack, preserves_flags));
    }
}

#[cfg(all(target_arch = "aarch64", not(any(target_os = "macos", target_os = "windows"))))]
pub unsafe fn flush_icache_dual_va(rw_ptr: *const u8, rx_ptr: *const u8, len: usize) {
    if len == 0 {
        return;
    }
    let info = aarch64_cache_info();
    // SAFETY: caller guarantees `[rw_ptr, rw_ptr + len)` and `[rx_ptr, rx_ptr + len)` are
    // mapped and alias the same physical code pages; cache-line alignment stays within those pages.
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

#[cfg(all(target_arch = "riscv64", any(target_os = "linux", target_os = "android")))]
pub unsafe fn flush_icache_dual_va(_rw_ptr: *const u8, rx_ptr: *const u8, len: usize) {
    if len == 0 {
        return;
    }
    let end_ptr = rx_ptr.wrapping_add(len).cast::<c_void>();
    // SAFETY: `SYS_riscv_flush_icache(start, end, 0)` synchronizes I-caches across all harts
    // for `[rx_ptr, rx_ptr + len)`, followed by a local `fence.i`.
    unsafe {
        if syscall(SYS_RISCV_FLUSH_ICACHE, rx_ptr.cast::<c_void>(), end_ptr, 0 as c_long) != 0 {
            eprintln!("cit: SYS_riscv_flush_icache failed: {}", std::io::Error::last_os_error());
        }
        core::arch::asm!("fence.i", options(nostack, preserves_flags));
    }
}

#[cfg(all(
    target_arch = "riscv64",
    not(any(target_os = "linux", target_os = "android", target_os = "windows"))
))]
pub unsafe fn flush_icache_dual_va(_rw_ptr: *const u8, _rx_ptr: *const u8, len: usize) {
    if len == 0 {
        return;
    }
    // SAFETY: `fence.i` orders prior code writes before instruction fetch on the current hart.
    unsafe { core::arch::asm!("fence.i", options(nostack, preserves_flags)) };
}

#[cfg(all(target_arch = "s390x", not(target_os = "windows")))]
pub unsafe fn flush_icache_dual_va(_rw_ptr: *const u8, _rx_ptr: *const u8, len: usize) {
    if len == 0 {
        return;
    }
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    // SAFETY: `bcr 14, 0` performs fast instruction-stream serialization on z/Architecture.
    unsafe { core::arch::asm!("bcr 14, 0", options(nostack, preserves_flags)) };
}

#[cfg(target_os = "windows")]
unsafe fn flush_icache_windows(rx_ptr: *const u8, len: usize) {
    // SAFETY: caller guarantees `[rx_ptr, rx_ptr + len)` is a live executable mapping in self.
    unsafe {
        if FlushInstructionCache(GetCurrentProcess(), rx_ptr.cast::<c_void>(), len) == 0 {
            eprintln!("cit: FlushInstructionCache failed: {}", std::io::Error::last_os_error());
        }
        #[cfg(target_arch = "aarch64")]
        core::arch::asm!("isb", options(nostack, preserves_flags));
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
use std::sync::atomic::AtomicI32;
use std::sync::atomic::{AtomicU64, Ordering};

static MEMBARRIER_SYNC_CORE_COUNT: AtomicU64 = AtomicU64::new(0);
static SINGLE_WORKER_SYNC_SKIP_COUNT: AtomicU64 = AtomicU64::new(0);
#[cfg(any(target_os = "linux", target_os = "android"))]
static MEMBARRIER_RUNTIME_ERRNO: AtomicI32 = AtomicI32::new(0);

#[cfg(any(target_os = "linux", target_os = "android"))]
const LINUX_EPERM: i32 = 1;
#[cfg(any(target_os = "linux", target_os = "android"))]
const LINUX_EINTR: i32 = 4;
#[cfg(any(target_os = "linux", target_os = "android"))]
const LINUX_EINVAL: i32 = 22;
#[cfg(any(target_os = "linux", target_os = "android"))]
const LINUX_ENOSYS: i32 = 38;

pub use super::{SyncCoreError, SyncCoreOutcome};

/// Returns the cumulative count of `membarrier(PRIVATE_EXPEDITED_SYNC_CORE)` syscalls issued by
/// this process.
#[inline]
#[must_use]
pub fn membarrier_sync_core_count() -> u64 {
    MEMBARRIER_SYNC_CORE_COUNT.load(Ordering::Relaxed)
}

/// Returns the cumulative count of branch-patch core-sync barriers elided via the single-worker
/// QSBR / isolated-arena fast path.
#[inline]
#[must_use]
pub fn single_worker_sync_skip_count() -> u64 {
    SINGLE_WORKER_SYNC_SKIP_COUNT.load(Ordering::Relaxed)
}

use super::serialize_local_instruction_stream;

/// Resolves a failed cross-core sync probe: single-threaded processes are genuinely complete with
/// a local `SeqCst` fence + serializing instruction, while multi-threaded processes fail loudly.
#[cfg(any(test, not(target_os = "windows")))]
#[inline]
fn resolve_cross_core_sync_failure(
    single_threaded: bool,
    err: SyncCoreError,
) -> Result<SyncCoreOutcome, SyncCoreError> {
    if single_threaded {
        std::sync::atomic::fence(Ordering::SeqCst);
        serialize_local_instruction_stream();
        SINGLE_WORKER_SYNC_SKIP_COUNT.fetch_add(1, Ordering::Relaxed);
        return Ok(SyncCoreOutcome::SingleWorkerSkip);
    }
    Err(err)
}

/// Returns `true` strictly when the OS process has only a single thread of execution (and has
/// never spawned an additional thread on glibc/QSBR), ensuring no unregistered reader thread can
/// concurrently execute a shared [`crate::ExecutableSlabSlot`] or raw `rx_ptr` on another CPU core.
#[inline]
#[must_use]
pub fn is_process_single_threaded() -> bool {
    #[cfg(miri)]
    {
        false
    }
    #[cfg(all(not(miri), target_os = "linux", target_env = "gnu"))]
    {
        unsafe extern "C" {
            static __libc_single_threaded: u8;
        }
        if crate::qsbr::process_ever_multi_thread() {
            return false;
        }
        // SAFETY: `__libc_single_threaded` is a standard `char` flag exported by glibc >= 2.32
        // (`<sys/single_threaded.h>`), initialized to `1` and set to `0` by `pthread_create`
        // strictly before spawning the first additional thread. `read_volatile` avoids creating a
        // Rust shared reference to C-managed memory.
        let single = unsafe { core::ptr::read_volatile(&raw const __libc_single_threaded) } != 0;
        if !single {
            crate::qsbr::latch_process_multi_thread();
        }
        single
    }
    #[cfg(all(not(miri), target_os = "linux", not(target_env = "gnu")))]
    {
        use std::os::unix::fs::MetadataExt as _;
        const PROC_SELF_TASK_DIR: &str = "/proc/self/task";
        const SINGLE_THREAD_TASK_NLINK: u64 = 3;
        if crate::qsbr::process_ever_multi_thread() {
            return false;
        }
        // Note: caching a positive (`true`) result across calls would be unsound because musl
        // exposes no public `__libc_single_threaded` flag and a foreign OS thread can spawn at
        // any moment (`single_executor_cert.rs` verifies immediate detection). Once multi-threaded,
        // `latch_process_multi_thread()` makes all future calls an O(1) atomic load.
        let single = std::fs::metadata(PROC_SELF_TASK_DIR)
            .is_ok_and(|m| m.nlink() == SINGLE_THREAD_TASK_NLINK);
        if !single {
            crate::qsbr::latch_process_multi_thread();
        }
        single
    }
    #[cfg(all(not(miri), not(target_os = "linux")))]
    {
        false
    }
}

/// Registers the calling process once for Linux
/// `MEMBARRIER_CMD_PRIVATE_EXPEDITED_SYNC_CORE`, retrying on `EINTR` and recording any OS error.
///
/// # Errors
/// Returns [`SyncCoreError::MembarrierUnavailable`] when registration fails or the platform does
/// not implement Linux `membarrier(2)`.
pub fn register_private_expedited_sync_core_checked() -> Result<(), SyncCoreError> {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        static REGISTERED: std::sync::OnceLock<Result<(), Option<i32>>> =
            std::sync::OnceLock::new();
        let res = *REGISTERED.get_or_init(|| loop {
            // SAFETY: `membarrier(cmd, flags, cpu_id)` takes scalar integers with zero pointer
            // operands and has no memory preconditions.
            let rc = unsafe {
                syscall(
                    SYS_MEMBARRIER,
                    c_long::from(MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED_SYNC_CORE),
                    0 as c_long,
                    0 as c_long,
                )
            };
            if rc == 0 {
                return Ok(());
            }
            let err = std::io::Error::last_os_error();
            let raw = err.raw_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted || raw == Some(LINUX_EINTR) {
                continue;
            }
            return Err(raw);
        });
        res.map_err(|raw_errno| SyncCoreError::MembarrierUnavailable { raw_errno })
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    {
        Err(SyncCoreError::UnsupportedPlatform)
    }
}

/// Registers the calling process once for Linux
/// `MEMBARRIER_CMD_PRIVATE_EXPEDITED_SYNC_CORE`, returning `true` if supported by the kernel.
#[must_use]
pub fn register_private_expedited_sync_core() -> bool {
    register_private_expedited_sync_core_checked().is_ok()
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn invoke_membarrier_sync_core() -> Result<(), SyncCoreError> {
    use std::io::ErrorKind;
    let cached_err = MEMBARRIER_RUNTIME_ERRNO.load(Ordering::Acquire);
    if cached_err != 0 {
        return Err(SyncCoreError::MembarrierFailed { raw_errno: Some(cached_err) });
    }
    register_private_expedited_sync_core_checked()?;
    loop {
        // SAFETY: `membarrier(PRIVATE_EXPEDITED_SYNC_CORE, 0, 0)` takes only scalar integers.
        let rc = unsafe {
            syscall(
                SYS_MEMBARRIER,
                c_long::from(MEMBARRIER_CMD_PRIVATE_EXPEDITED_SYNC_CORE),
                0 as c_long,
                0 as c_long,
            )
        };
        if rc == 0 {
            MEMBARRIER_SYNC_CORE_COUNT.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }
        let err = std::io::Error::last_os_error();
        let raw = err.raw_os_error();
        if err.kind() == ErrorKind::Interrupted || raw == Some(LINUX_EINTR) {
            continue;
        }
        if matches!(raw, Some(LINUX_EPERM | LINUX_EINVAL | LINUX_ENOSYS))
            || matches!(
                err.kind(),
                ErrorKind::PermissionDenied | ErrorKind::InvalidInput | ErrorKind::Unsupported
            )
        {
            if let Some(code) = raw {
                if code != 0 {
                    MEMBARRIER_RUNTIME_ERRNO.store(code, Ordering::Release);
                }
            }
        }
        return Err(SyncCoreError::MembarrierFailed { raw_errno: raw });
    }
}

/// Issues a process-wide core-serializing barrier after patching or unchaining live JIT code.
///
/// When `range` is `Some((rw_ptr, rx_ptr, len))`, **always** executes
/// [`flush_icache_dual_va`] *before* issuing `membarrier(PRIVATE_EXPEDITED_SYNC_CORE)` so
/// architectures with non-coherent instruction caches (e.g. AArch64 `IDC=0`/`DIC=0`) complete
/// D-cache clean + I-cache invalidation prior to peer-thread core serialization.
///
/// Never silently degrades to a local-only fence when multiple threads exist in the process.
///
/// # Errors
/// Returns [`SyncCoreError`] when the process is multi-threaded and OS cross-core serialization
/// fails or is unsupported.
///
/// # Safety
/// If `range` is `Some((rw_ptr, rx_ptr, len))`, both ranges must be live mapped views referencing
/// the same backing bytes at the time of the call.
pub unsafe fn sync_core_all_threads(
    range: Option<(*const u8, *const u8, usize)>,
) -> Result<SyncCoreOutcome, SyncCoreError> {
    if let Some((rw_ptr, rx_ptr, len)) = range {
        // SAFETY: forwarded directly from caller's live-mapping contract; must precede
        // `membarrier(SYNC_CORE)` for AArch64 `IDC=0`/`DIC=0` instruction-cache coherency.
        unsafe {
            flush_icache_dual_va(rw_ptr, rx_ptr, len);
        }
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        match invoke_membarrier_sync_core() {
            Ok(()) => Ok(SyncCoreOutcome::Membarrier),
            Err(err) => resolve_cross_core_sync_failure(is_process_single_threaded(), err),
        }
    }
    #[cfg(target_os = "windows")]
    {
        // SAFETY: `FlushProcessWriteBuffers` takes no parameters and generates an IPI across all
        // logical processors executing threads of the current process.
        unsafe { FlushProcessWriteBuffers() };
        std::sync::atomic::fence(Ordering::SeqCst);
        serialize_local_instruction_stream();
        MEMBARRIER_SYNC_CORE_COUNT.fetch_add(1, Ordering::Relaxed);
        Ok(SyncCoreOutcome::Membarrier)
    }
    #[cfg(not(any(target_os = "linux", target_os = "android", target_os = "windows")))]
    {
        resolve_cross_core_sync_failure(
            is_process_single_threaded(),
            SyncCoreError::UnsupportedPlatform,
        )
    }
}

/// Conditional core-serialization helper: **always** runs [`flush_icache_dual_va`] when `range`
/// is `Some(...)` (preserving AArch64 `IDC=0`/`DIC=0` local & inner-shareable I-cache coherency),
/// then skips the cross-CPU `membarrier(PRIVATE_EXPEDITED_SYNC_CORE)` syscall when
/// `can_skip_cross_core` certifies that at most one worker thread owns/reads the target code.
///
/// # Errors
/// Propagates [`SyncCoreError`] if cross-core serialization is required and fails or is
/// unsupported.
///
/// # Safety
/// Same live-mapping contract on `range` as [`sync_core_all_threads`].
#[inline]
pub unsafe fn sync_core_if_multi_worker(
    range: Option<(*const u8, *const u8, usize)>,
    can_skip_cross_core: bool,
) -> Result<SyncCoreOutcome, SyncCoreError> {
    if let Some((rw_ptr, rx_ptr, len)) = range {
        // SAFETY: forwarded directly from caller's live-mapping contract; always precedes any
        // cross-thread serialization or single-worker fence.
        unsafe {
            flush_icache_dual_va(rw_ptr, rx_ptr, len);
        }
    }
    if can_skip_cross_core {
        std::sync::atomic::fence(Ordering::SeqCst);
        serialize_local_instruction_stream();
        SINGLE_WORKER_SYNC_SKIP_COUNT.fetch_add(1, Ordering::Relaxed);
        return Ok(SyncCoreOutcome::SingleWorkerSkip);
    }
    // SAFETY: `range` was already flushed above, so pass `None` to avoid a duplicate flush.
    unsafe { sync_core_all_threads(None) }
}

/// Linux glibc `x86_64` raw `SIGTRAP` / `ucontext_t` FFI supporting the Intel SDM Vol. 3A §8.1.3
/// `INT3`-synchronized cross-modifying-code protocol in `crate::chaining::xmc_int3`.
#[cfg(all(not(miri), target_os = "linux", target_env = "gnu", target_arch = "x86_64"))]
pub(crate) mod linux_x86_sigtrap {
    use std::os::raw::{c_int, c_long};

    /// Signal number for breakpoint/trace trap (`SIGTRAP`).
    pub(crate) const SIGTRAP: c_int = 5;
    /// Pass 3-argument `sa_sigaction(sig, siginfo_t*, ucontext_t*)`.
    pub(crate) const SA_SIGINFO: c_int = 0x4;
    /// Execute signal handler on alternate signal stack when configured.
    pub(crate) const SA_ONSTACK: c_int = 0x0800_0000;
    /// Restart interrupted slow syscalls across trap delivery.
    pub(crate) const SA_RESTART: c_int = 0x1000_0000;
    /// Default signal disposition (`SIG_DFL`).
    pub(crate) const SIG_DFL: usize = 0;
    /// Ignore signal disposition (`SIG_IGN`).
    pub(crate) const SIG_IGN: usize = 1;
    /// `siginfo_t::si_code` emitted by x86-64 `0xCC` (`int3`).
    pub(crate) const SI_KERNEL: c_int = 128;
    /// `siginfo_t::si_code` for hardware breakpoint trap (`TRAP_BRKPT`).
    pub(crate) const TRAP_BRKPT: c_int = 1;
    /// `ucontext_t::uc_mcontext.gregs` index for `RSP`.
    pub(crate) const REG_RSP: usize = 15;
    /// `ucontext_t::uc_mcontext.gregs` index for `RIP`.
    pub(crate) const REG_RIP: usize = 16;

    const SYS_WRITE: c_long = 1;
    const SYS_GETPID: c_long = 39;
    const SYS_GETTID: c_long = 186;
    const SYS_TGKILL: c_long = 234;
    const STDERR_FD: c_long = 2;
    const SIGACTION_SIZE_BYTES: usize = 152;
    const SIGACTION_FLAGS_OFFSET: usize = 136;
    const SIGACTION_RESTORER_OFFSET: usize = 144;
    const UCONTEXT_GREGS_OFFSET: usize = 40;
    const UCONTEXT_NGREG: usize = 23;
    const SIGINFO_CODE_OFFSET: usize = 8;

    /// Linux glibc `x86_64` `struct sigaction` ABI layout (152 bytes).
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct SigAction {
        pub(crate) sa_sigaction: usize,
        pub(crate) sa_mask: [u64; 16],
        pub(crate) sa_flags: c_int,
        pub(crate) _pad: c_int,
        pub(crate) sa_restorer: usize,
    }

    impl SigAction {
        /// Zero-initialized `struct sigaction` suitable for `sigaction(2)`.
        pub(crate) const ZEROED: Self =
            Self { sa_sigaction: 0, sa_mask: [0; 16], sa_flags: 0, _pad: 0, sa_restorer: 0 };
    }

    /// Leading fields of Linux `siginfo_t` exposing `si_code`.
    #[repr(C)]
    pub(crate) struct SigInfoHeader {
        pub(crate) si_signo: c_int,
        pub(crate) si_errno: c_int,
        pub(crate) si_code: c_int,
    }

    /// Leading fields of Linux `x86_64` `ucontext_t` exposing `uc_mcontext.gregs`.
    #[repr(C)]
    pub(crate) struct UContextX86_64 {
        _prefix: [u8; UCONTEXT_GREGS_OFFSET],
        pub(crate) gregs: [u64; UCONTEXT_NGREG],
    }

    const _: () = assert!(core::mem::size_of::<SigAction>() == SIGACTION_SIZE_BYTES);
    const _: () = assert!(core::mem::offset_of!(SigAction, sa_flags) == SIGACTION_FLAGS_OFFSET);
    const _: () =
        assert!(core::mem::offset_of!(SigAction, sa_restorer) == SIGACTION_RESTORER_OFFSET);
    const _: () = assert!(core::mem::offset_of!(UContextX86_64, gregs) == UCONTEXT_GREGS_OFFSET);
    const _: () = assert!(core::mem::offset_of!(SigInfoHeader, si_code) == SIGINFO_CODE_OFFSET);

    extern "C" {
        /// POSIX `sigaction(2)` syscall wrapper.
        pub(crate) fn sigaction(sig: c_int, act: *const SigAction, oldact: *mut SigAction)
            -> c_int;
    }

    static SIGNAL_STDERR_WRITE_FAILURES: std::sync::atomic::AtomicU64 =
        std::sync::atomic::AtomicU64::new(0);

    /// Async-signal-safe write to stderr (`write(2)`), bypassing Rust stdio locks and panics.
    pub(crate) fn write_stderr_signal_safe(msg: &[u8]) {
        // SAFETY: `msg` is a valid immutable byte slice and `write(2)` is async-signal-safe.
        let rc = unsafe {
            super::syscall(
                SYS_WRITE,
                STDERR_FD,
                msg.as_ptr().cast::<std::os::raw::c_void>(),
                msg.len(),
            )
        };
        if rc < 0 {
            SIGNAL_STDERR_WRITE_FAILURES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Delivers `SIGTRAP` to the calling thread after restoring `SIG_DFL`.
    pub(crate) unsafe fn tgkill_self_sigtrap() {
        const ERR_TGKILL: &[u8] = b"cit: tgkill(SIGTRAP) failed during signal chaining\n";
        // SAFETY: `getpid`, `gettid`, and `tgkill` take only scalar integer arguments.
        let rc = unsafe {
            let pid = super::syscall(SYS_GETPID);
            let tid = super::syscall(SYS_GETTID);
            super::syscall(SYS_TGKILL, pid, tid, c_long::from(SIGTRAP))
        };
        if rc != 0 {
            write_stderr_signal_safe(ERR_TGKILL);
        }
    }
}

/// Returns the calling process's effective user ID (`geteuid(2)`).
#[cfg(any(target_os = "linux", target_os = "android"))]
#[inline]
#[must_use]
pub fn current_euid() -> u32 {
    // SAFETY: `geteuid(2)` is always successful, thread-safe, and has no memory preconditions.
    unsafe { geteuid() }
}

/// Returns the OS base page size (queried once from the kernel and cached).
///
/// Guarantees a non-zero power of two (defaulting to `4096` if the OS query reports an unexpected
/// value). Supports `4 KiB`, `16 KiB` (Apple Silicon / AArch64), and `64 KiB` (AArch64) pages.
#[must_use]
pub fn page_size() -> usize {
    const FALLBACK_PAGE_SIZE: usize = 4096;
    static PAGE_SIZE_CACHE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *PAGE_SIZE_CACHE.get_or_init(|| {
        #[cfg(any(
            target_os = "linux",
            target_os = "android",
            target_os = "freebsd",
            target_os = "macos"
        ))]
        {
            // SAFETY: `sysconf(_SC_PAGESIZE)` is a thread-safe, side-effect-free OS query.
            let raw = unsafe { sysconf(_SC_PAGESIZE) };
            if raw > 0 {
                let sz = raw as usize;
                if sz.is_power_of_two() {
                    return sz;
                }
            }
        }
        #[cfg(any(
            target_os = "openbsd",
            target_os = "netbsd",
            target_os = "dragonfly",
            target_os = "illumos",
            target_os = "solaris"
        ))]
        {
            // SAFETY: `getpagesize()` is a thread-safe, side-effect-free OS query.
            let raw = unsafe { getpagesize() };
            if raw > 0 {
                let sz = raw as usize;
                if sz.is_power_of_two() {
                    return sz;
                }
            }
        }
        #[cfg(target_os = "windows")]
        {
            let mut info = core::mem::MaybeUninit::<SystemInfo>::zeroed();
            // SAFETY: `info` points to valid writable `SystemInfo` storage initialized by kernel32.
            unsafe {
                GetSystemInfo(info.as_mut_ptr());
                let sz = info.assume_init().page_size as usize;
                if sz > 0 && sz.is_power_of_two() {
                    return sz;
                }
            }
        }
        FALLBACK_PAGE_SIZE
    })
}

#[cfg(test)]
mod tests {
    use super::{decode_ctr_el0, Aarch64CacheInfo};

    #[test]
    fn decode_ctr_el0_extracts_line_sizes_clamps_minimum_and_reads_idc_dic() {
        // DminLine=4 (64B), IminLine=4 (64B), IDC=0, DIC=0 (typical Cortex-A55/A76).
        let standard = (4u64 << 16) | 4u64;
        assert_eq!(
            decode_ctr_el0(standard),
            Aarch64CacheInfo { d_line: 64, i_line: 64, idc: false, dic: false }
        );

        // DminLine=0 (4B -> clamped to 16B), IminLine=1 (8B -> clamped to 16B), IDC=1, DIC=1.
        let clamped = (1u64 << 29) | (1u64 << 28) | 1u64;
        assert_eq!(
            decode_ctr_el0(clamped),
            Aarch64CacheInfo { d_line: 16, i_line: 16, idc: true, dic: true }
        );

        // Asymmetric: DminLine=5 (128B), IminLine=3 (32B), IDC=1, DIC=0.
        let asym = (1u64 << 28) | (5u64 << 16) | 3u64;
        assert_eq!(
            decode_ctr_el0(asym),
            Aarch64CacheInfo { d_line: 128, i_line: 32, idc: true, dic: false }
        );
    }

    #[cfg(all(target_os = "linux", not(miri)))]
    #[test]
    fn linux_create_anon_fd_succeeds_with_mfd_exec_probe_or_fallback() {
        for _ in 0..2 {
            // SAFETY: literal C string is valid and NUL-terminated; returned fd is closed.
            let fd = unsafe { super::create_anon_fd(c"cit-mfd-exec-test".as_ptr()) };
            assert!(fd >= 0, "create_anon_fd must succeed on Linux");
            // SAFETY: `fd` was just returned by `create_anon_fd`.
            assert_eq!(unsafe { super::close(fd) }, 0);
        }
    }

    #[test]
    fn resolve_cross_core_sync_failure_never_silently_degrades_when_multi_threaded() {
        use super::{resolve_cross_core_sync_failure, SyncCoreError, SyncCoreOutcome};

        let err = SyncCoreError::MembarrierFailed { raw_errno: Some(38) };
        assert_eq!(
            resolve_cross_core_sync_failure(true, err),
            Ok(SyncCoreOutcome::SingleWorkerSkip)
        );
        assert_eq!(resolve_cross_core_sync_failure(false, err), Err(err));
        assert_eq!(
            resolve_cross_core_sync_failure(false, SyncCoreError::UnsupportedPlatform),
            Err(SyncCoreError::UnsupportedPlatform)
        );
    }

    #[test]
    fn riscv64_and_s390x_icache_maintenance_sequences_present() {
        const SRC: &str = include_str!("std_os.rs");
        let prod = SRC.split("#[cfg(test)]").next().unwrap_or(SRC);
        assert!(prod.contains("SYS_RISCV_FLUSH_ICACHE: c_long = 259"));
        let start = prod
            .find("pub unsafe fn flush_icache_dual_va")
            .expect("flush_icache_dual_va must exist");
        let tail = &prod[start..];
        let end = tail
            .find("#[cfg(target_os = \"windows\")]\nunsafe fn flush_icache_windows")
            .expect("flush_icache_dual_va section must end before flush_icache_windows");
        let body = &tail[..end];
        let sys_pos = body.find("SYS_RISCV_FLUSH_ICACHE").expect("riscv64 Linux syscall flush");
        let fence_pos =
            body[sys_pos..].find("\"fence.i\"").expect("riscv64 fence.i after flush syscall");
        assert!(fence_pos > 0);
        assert!(body.contains("\"bcr 14, 0\""), "s390x fast serialization bcr 14, 0 required");
    }
}
