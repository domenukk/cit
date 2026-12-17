//! Native 64-bit OS W^X executable-memory allocator (`MemfdExecAllocator`, `CodeBuf`, `ExecAllocator`).

use core::ffi::c_void;
use core::ptr;
use core::slice;
#[cfg(feature = "std")]
use std::io;

use rust_alloc::boxed::Box;
use rust_alloc::sync::Arc;
use rust_alloc::vec::Vec;

use super::{AllocError, AllocParams, CodeRegistrar, CptRegistrar, Placement};
use crate::ffi;
#[cfg(not(feature = "std"))]
use crate::platform::PageProt;
use crate::sandbox::{CodePointerHandle, CodePointerTable, FunctionKind};
use crate::slab::fill_trap_bytes;
#[cfg(feature = "std")]
use crate::sync::cit_warn;
use crate::sync::Mutex;

/// A writable RW alias of a pending code allocation. Bytes are written here during
/// emission; [`ExecAllocator::finalize`] turns it into an executable RX view.
///
/// If a `CodeBuf` is dropped WITHOUT being finalized (an error/abandon path), its
/// `Drop` releases the RW mapping and the backing memfd.
pub struct CodeBuf {
    fd: i32,
    rw: *mut u8,
    /// Requested length (bytes actually used).
    len: usize,
    /// Page-rounded mapping length.
    map_len: usize,
    /// Whether guard pages were requested for this allocation.
    guard_pages: bool,
}

impl CodeBuf {
    /// The writable code buffer (exactly `len` bytes) to emit into.
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `rw` is a valid RW mapping of at least `len` bytes for this
        // CodeBuf's lifetime (established in `alloc`, released only in Drop or
        // consumed by `finalize`).
        unsafe { slice::from_raw_parts_mut(self.rw, self.len) }
    }

    /// The number of usable bytes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the buffer is empty (never true: `alloc` rejects zero length).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for CodeBuf {
    fn drop(&mut self) {
        #[cfg(all(feature = "std", unix))]
        // SAFETY: `rw` (and `fd` when `>= 0`) are live OS resources owned solely by this `CodeBuf`.
        unsafe {
            if ffi::munmap(self.rw.cast::<c_void>(), self.map_len) != 0 {
                cit_warn!("cit: munmap(RW staging alias) failed: {}", io::Error::last_os_error());
            }
            if self.fd >= 0 && ffi::close(self.fd) != 0 {
                cit_warn!("cit: close(anon fd) failed: {}", io::Error::last_os_error());
            }
        }
        #[cfg(all(feature = "std", target_os = "windows"))]
        // SAFETY: `rw` was allocated with `VirtualAlloc` and owned solely by this `CodeBuf`.
        unsafe {
            if ffi::VirtualFree(self.rw.cast::<c_void>(), 0, ffi::MEM_RELEASE) == 0 {
                cit_warn!("cit: VirtualFree(RW staging) failed: {}", io::Error::last_os_error());
            }
        }
        #[cfg(not(feature = "std"))]
        // SAFETY: `rw` was allocated via `ffi::alloc_pages` and owned solely by this `CodeBuf`.
        unsafe {
            let _ = self.fd;
            ffi::free_pages("RW staging buffer", self.rw.cast::<c_void>(), self.map_len);
        }
    }
}

/// The executable-memory allocation contract.
///
/// Implementors are the ONLY code allowed to create executable pages; backends
/// emit bytes and go through this trait to publish and run them.
pub trait ExecAllocator {
    /// Reserve `len` bytes and return a WRITABLE (RW, non-executable) alias.
    ///
    /// # Errors
    /// Returns [`AllocError`] on syscall failure, zero length, or an unsupported
    /// hardening request in `params`.
    fn alloc(&mut self, len: usize, params: &AllocParams) -> Result<CodeBuf, AllocError>;

    /// Publish `buf`: expose a *separate* RX view, run [`Self::finalize_code`],
    /// drop the RW alias, and register the RX entry, returning its CPT handle.
    ///
    /// # Errors
    /// Returns [`AllocError`] if mapping the RX view fails.
    fn finalize(&mut self, buf: CodeBuf) -> Result<CodePointerHandle, AllocError>;

    /// Mandatory instruction-cache maintenance hook, ALWAYS invoked by
    /// [`Self::finalize`] before the code can run. `rw`/`rx` are the two aliases
    /// of the same physical bytes; `len` is the code length.
    ///
    /// `x86_64`: full fence; `aarch64`: clean-dcache / invalidate-icache / `isb`;
    /// `riscv64`: `SYS_riscv_flush_icache` + `fence.i`; `s390x`: `SeqCst` + `bcr 14, 0`.
    ///
    /// # Safety
    /// `rw` and `rx` must be the live writable and executable aliases of the SAME
    /// freshly published code region, each valid for `len` bytes. On arches that
    /// perform cache maintenance (`aarch64`, `riscv64`) the whole `rx..rx+len` range
    /// is walked, so `rx` must be a readable/executable mapping for that entire span.
    /// Passing dangling, unmapped, or mismatched-length pointers is undefined behavior.
    unsafe fn finalize_code(&mut self, rw: *const u8, rx: *const u8, len: usize);
}

/// Releases a finalized executable mapping (`[guard | rx | guard]` or unguarded `rx`) back to the OS.
///
/// # Safety
/// The mapping must have been allocated by `MemfdExecAllocator::finalize_*`, have no remaining
/// live callers, and be released at most once.
unsafe fn unmap_exec_mapping(rx: *mut c_void, map_len: usize, span: Option<(*mut c_void, usize)>) {
    #[cfg(all(feature = "std", unix))]
    // SAFETY: caller guarantees this mapping is owned and unmapped once.
    unsafe {
        match span {
            Some((base, total)) => {
                if ffi::munmap(base, total) != 0 {
                    cit_warn!(
                        "cit: munmap(guarded span {:p}, len {}) failed: {}",
                        base,
                        total,
                        io::Error::last_os_error()
                    );
                }
            }
            None => {
                if ffi::munmap(rx, map_len) != 0 {
                    cit_warn!("cit: munmap(RX view) failed: {}", io::Error::last_os_error());
                }
            }
        }
    }
    #[cfg(all(feature = "std", target_os = "windows"))]
    // SAFETY: `free_base` is the `VirtualAlloc` reservation root released once.
    unsafe {
        let free_base = span.map_or(rx, |(base, _)| base);
        if ffi::VirtualFree(free_base, 0, ffi::MEM_RELEASE) == 0 {
            cit_warn!(
                "cit: VirtualFree(RX mapping {:p}) failed: {}",
                free_base,
                io::Error::last_os_error()
            );
        }
    }
    #[cfg(not(feature = "std"))]
    // SAFETY: caller guarantees this mapping came from `ffi::alloc_pages` and is released once.
    unsafe {
        let (free_base, free_len) = span.unwrap_or((rx, map_len));
        ffi::free_pages("RX mapping", free_base, free_len);
    }
}

/// RAII guard owning an uncommitted executable mapping (`[guard | rx | guard]` or unguarded `rx`)
/// until CPT registration succeeds and the entry is pushed into `MemfdExecAllocator::live`.
struct MappedExecGuard {
    rx: *mut c_void,
    map_len: usize,
    span: Option<(*mut c_void, usize)>,
    armed: bool,
}

impl MappedExecGuard {
    #[inline]
    fn new(rx: *mut c_void, map_len: usize, span: Option<(*mut c_void, usize)>) -> Self {
        Self { rx, map_len, span, armed: true }
    }

    #[inline]
    fn rx_const(&self) -> *const u8 {
        self.rx.cast::<u8>().cast_const()
    }

    #[inline]
    fn into_live_entry(mut self, handle: CodePointerHandle) -> LiveMapping {
        self.armed = false;
        LiveMapping { handle, rx: self.rx, map_len: self.map_len, span: self.span }
    }
}

impl Drop for MappedExecGuard {
    fn drop(&mut self) {
        if self.armed {
            // SAFETY: this guard exclusively owns the uncommitted executable mapping.
            unsafe {
                unmap_exec_mapping(self.rx, self.map_len, self.span);
            }
        }
    }
}

/// A live RX mapping tracked for cleanup and CPT handle revocation at allocator drop.
pub(super) struct LiveMapping {
    pub(super) handle: CodePointerHandle,
    pub(super) rx: *mut c_void,
    pub(super) map_len: usize,
    /// When guard pages flank the RX view, holds the contiguous `[guard | rx | guard]`
    /// reservation released in a single `munmap` at drop; `None` when unguarded.
    pub(super) span: Option<(*mut c_void, usize)>,
}

/// memfd-backed W^X dual-mapping allocator (see module docs).
pub struct MemfdExecAllocator {
    registrar: Box<dyn CodeRegistrar>,
    pub(super) page_size: usize,
    finalize_code_calls: usize,
    pub(super) live: Vec<LiveMapping>,
    /// Whether all new allocations get guard pages. Set by M5; defaults to true.
    guard_pages: bool,
}

impl MemfdExecAllocator {
    /// Creates an allocator that registers finalized code through `registrar`.
    /// Guard pages default to **enabled** (M5 hardening).
    #[must_use]
    pub fn new(registrar: Box<dyn CodeRegistrar>) -> Self {
        Self {
            registrar,
            page_size: ffi::page_size(),
            finalize_code_calls: 0,
            live: Vec::new(),
            guard_pages: true,
        }
    }

    /// Convenience constructor registering into the given [`CodePointerTable`] via
    /// the default [`CptRegistrar`] ([`FunctionKind::JitEntry`]).
    #[must_use]
    pub fn with_cpt(cpt: Arc<Mutex<CodePointerTable>>) -> Self {
        Self::new(Box::new(CptRegistrar::new(cpt)))
    }

    /// Convenience constructor registering every finalized buffer with an explicit forward-edge
    /// CFI [`FunctionKind`].
    ///
    /// # Panics
    /// Panics if `kind == FunctionKind::Invalid`.
    #[must_use]
    pub fn with_cpt_and_kind(cpt: Arc<Mutex<CodePointerTable>>, kind: FunctionKind) -> Self {
        Self::new(Box::new(CptRegistrar::with_kind(cpt, kind)))
    }

    /// Number of times [`ExecAllocator::finalize_code`] has run — one per publish.
    #[must_use]
    pub const fn finalize_code_calls(&self) -> usize {
        self.finalize_code_calls
    }

    /// Number of currently live W^X mappings owned by this allocator.
    #[must_use]
    pub fn live_count(&self) -> usize {
        self.live.len()
    }

    /// Total executable page bytes currently mapped by this allocator (excluding guard pages).
    #[must_use]
    pub fn mapped_bytes(&self) -> usize {
        self.live.iter().map(|m| m.map_len).sum()
    }

    /// Whether guard pages are enabled for this allocator.
    #[must_use]
    pub fn guard_pages_enabled(&self) -> bool {
        self.guard_pages
    }

    /// Configure whether guard pages are enabled by default for allocations on this allocator.
    #[must_use]
    pub const fn with_guard_pages(mut self, enabled: bool) -> Self {
        self.guard_pages = enabled;
        self
    }

    fn round_up_to_page(&self, len: usize) -> Result<usize, AllocError> {
        let p = self.page_size;
        let map_len = len
            .checked_next_multiple_of(p)
            .ok_or(AllocError::Unsupported("code buffer length overflow"))?;
        if map_len > i64::MAX as usize {
            return Err(AllocError::Unsupported("code buffer length exceeds off_t"));
        }
        Ok(map_len)
    }

    /// Reserves a single contiguous `PROT_NONE` span large enough to hold a
    /// leading guard page, the `map_len`-byte RX view, and a trailing guard page.
    /// Returns `(base, total_len)`.
    ///
    /// # Safety
    /// Calls `mmap` / `VirtualAlloc` with `PROT_NONE` / `PAGE_NOACCESS`; every page in the
    /// returned span traps on any access until the caller overlays the executable view.
    #[cfg(not(all(feature = "std", target_os = "macos", target_arch = "aarch64")))]
    unsafe fn reserve_guarded_span(
        &self,
        map_len: usize,
    ) -> Result<(*mut c_void, usize), AllocError> {
        let guard_len = self.page_size;
        let total = guard_len
            .checked_mul(2)
            .and_then(|guards| guards.checked_add(map_len))
            .ok_or(AllocError::Unsupported("guarded span length overflow"))?;
        #[cfg(all(feature = "std", unix))]
        {
            // SAFETY: reserves anonymous `PROT_NONE` VA span.
            let base = unsafe {
                ffi::mmap(
                    ptr::null_mut(),
                    total,
                    ffi::PROT_NONE,
                    ffi::MAP_PRIVATE | ffi::MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            if base == ffi::MAP_FAILED {
                return Err(AllocError::Mmap(
                    "guarded span reservation",
                    io::Error::last_os_error(),
                ));
            }
            Ok((base, total))
        }
        #[cfg(all(feature = "std", target_os = "windows"))]
        {
            // SAFETY: reserves contiguous `PAGE_NOACCESS` VA span for `[guard | rx | guard]`.
            let base = unsafe {
                ffi::VirtualAlloc(ptr::null_mut(), total, ffi::MEM_RESERVE, ffi::PAGE_NOACCESS)
            };
            if base.is_null() {
                return Err(AllocError::Mmap(
                    "guarded span reservation",
                    io::Error::last_os_error(),
                ));
            }
            Ok((base, total))
        }
        #[cfg(not(feature = "std"))]
        {
            // SAFETY: reserves contiguous `PageProt::None` VA span for `[guard | rx | guard]`.
            let base =
                unsafe { ffi::alloc_pages("guarded span reservation", total, PageProt::None)? };
            Ok((base, total))
        }
    }

    fn register_and_commit(
        &mut self,
        guard: MappedExecGuard,
        len: usize,
    ) -> Result<CodePointerHandle, AllocError> {
        self.live.reserve(1);
        let handle = self.registrar.try_register(guard.rx_const(), len)?;
        self.live.push(guard.into_live_entry(handle));
        Ok(handle)
    }

    #[cfg(not(feature = "std"))]
    fn finalize_nostd(&mut self, buf: CodeBuf) -> Result<CodePointerHandle, AllocError> {
        let map_len = buf.map_len;
        let rw = buf.rw;
        let len = buf.len;
        let guard_len = self.page_size;
        // SAFETY: allocates guarded or unguarded pages strictly W^X (`ReadWrite -> ReadExec`),
        // copies `len` bytes + trap tail, flushes instruction caches, frees temporary RW staging,
        // and disarms `exec_guard` only after CPT registration succeeds.
        unsafe {
            let (rx, reserved) = if buf.guard_pages {
                let (base, total) = self.reserve_guarded_span(map_len)?;
                let mid = base.cast::<u8>().add(guard_len).cast::<c_void>();
                if let Err(err) =
                    ffi::protect_pages("guarded RX staging", mid, map_len, PageProt::ReadWrite)
                {
                    ffi::free_pages("guarded span reservation", base, total);
                    drop(buf);
                    return Err(err);
                }
                (mid, Some((base, total)))
            } else {
                let page = ffi::alloc_pages("RX staging", map_len, PageProt::ReadWrite)?;
                (page, None)
            };
            let exec_guard = MappedExecGuard::new(rx, map_len, reserved);
            ptr::copy_nonoverlapping(rw.cast_const(), rx.cast::<u8>(), len);
            if map_len > len {
                let tail = slice::from_raw_parts_mut(rx.cast::<u8>().add(len), map_len - len);
                fill_trap_bytes(tail, len);
            }
            if let Err(err) =
                ffi::protect_pages("protect(PageProt::ReadExec)", rx, map_len, PageProt::ReadExec)
            {
                drop(exec_guard);
                drop(buf);
                return Err(err);
            }
            let rx_u8 = exec_guard.rx_const();
            self.finalize_code(rx_u8, rx_u8, map_len);
            drop(buf);
            self.register_and_commit(exec_guard, len)
        }
    }

    #[cfg(all(
        feature = "std",
        any(target_os = "linux", target_os = "android", target_os = "freebsd")
    ))]
    fn finalize_unix(&mut self, buf: CodeBuf) -> Result<CodePointerHandle, AllocError> {
        let map_len = buf.map_len;
        let rw = buf.rw;
        let fd = buf.fd;
        let len = buf.len;
        let guard_len = self.page_size;
        // SAFETY: `buf` owns a live `map_len` staging mapping and `fd`; `exec_guard` owns the
        // finalized RX span until `register_and_commit` succeeds so error/unwind paths never leak.
        unsafe {
            if map_len > len {
                let tail = slice::from_raw_parts_mut(rw.add(len), map_len - len);
                fill_trap_bytes(tail, len);
            }
            let reserved =
                if buf.guard_pages { Some(self.reserve_guarded_span(map_len)?) } else { None };
            let rx = match reserved {
                Some((base, _total)) => {
                    let mid = base.cast::<u8>().add(guard_len).cast::<c_void>();
                    ffi::mmap(
                        mid,
                        map_len,
                        ffi::PROT_READ | ffi::PROT_EXEC,
                        ffi::MAP_SHARED | ffi::MAP_FIXED,
                        fd,
                        0,
                    )
                }
                None => ffi::mmap(
                    ptr::null_mut(),
                    map_len,
                    ffi::PROT_READ | ffi::PROT_EXEC,
                    ffi::MAP_SHARED,
                    fd,
                    0,
                ),
            };
            if rx == ffi::MAP_FAILED {
                let e = io::Error::last_os_error();
                if let Some((base, total)) = reserved {
                    if ffi::munmap(base, total) != 0 {
                        cit_warn!(
                            "cit: munmap(guarded span) after RX map failure failed: {}",
                            io::Error::last_os_error()
                        );
                    }
                }
                drop(buf);
                return Err(AllocError::Mmap("RX view", e));
            }
            let exec_guard = MappedExecGuard::new(rx, map_len, reserved);
            self.finalize_code(rw.cast_const(), exec_guard.rx_const(), map_len);
            drop(buf);
            self.register_and_commit(exec_guard, len)
        }
    }

    #[cfg(all(feature = "std", target_os = "macos", target_arch = "aarch64"))]
    fn finalize_unix(&mut self, buf: CodeBuf) -> Result<CodePointerHandle, AllocError> {
        let map_len = buf.map_len;
        let rw = buf.rw;
        let len = buf.len;
        // XNU rejects `MAP_JIT | MAP_FIXED` with `EINVAL`, so Apple Silicon `MAP_JIT` regions
        // are allocated directly with `ptr::null_mut()` and no overlapping `PROT_NONE` span.
        // SAFETY: allocates a standalone Apple Silicon `MAP_JIT` region (per-thread APRR W^X),
        // copies `len` bytes + trap tail under write-enable, re-enables execute, flushes I-cache,
        // frees temporary RW staging, and disarms `exec_guard` only after CPT registration succeeds.
        unsafe {
            let rx = ffi::mmap(
                ptr::null_mut(),
                map_len,
                ffi::PROT_READ | ffi::PROT_WRITE | ffi::PROT_EXEC,
                ffi::MAP_PRIVATE | ffi::MAP_ANONYMOUS | ffi::MAP_JIT,
                -1,
                0,
            );
            if rx == ffi::MAP_FAILED {
                let e = io::Error::last_os_error();
                drop(buf);
                return Err(AllocError::Mmap("RX view", e));
            }
            let exec_guard = MappedExecGuard::new(rx, map_len, None);
            ffi::pthread_jit_write_protect_np(0);
            ptr::copy_nonoverlapping(rw.cast_const(), rx.cast::<u8>(), len);
            if map_len > len {
                let tail = slice::from_raw_parts_mut(rx.cast::<u8>().add(len), map_len - len);
                fill_trap_bytes(tail, len);
            }
            ffi::pthread_jit_write_protect_np(1);

            let rx_u8 = exec_guard.rx_const();
            self.finalize_code(rx_u8, rx_u8, map_len);
            drop(buf);
            self.register_and_commit(exec_guard, len)
        }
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
    fn finalize_unix(&mut self, buf: CodeBuf) -> Result<CodePointerHandle, AllocError> {
        let map_len = buf.map_len;
        let rw = buf.rw;
        let len = buf.len;
        let guard_len = self.page_size;
        // SAFETY: enforces strict W^X by mapping `PROT_READ | PROT_WRITE` (never RWX), copying
        // `len` bytes + trap tail, transitioning to `PROT_READ | PROT_EXEC` via `mprotect`,
        // flushing caches on the RX mapping itself, and disarming `exec_guard` only after CPT commit.
        unsafe {
            let reserved =
                if buf.guard_pages { Some(self.reserve_guarded_span(map_len)?) } else { None };
            let rx = match reserved {
                Some((base, _total)) => {
                    let mid = base.cast::<u8>().add(guard_len).cast::<c_void>();
                    ffi::mmap(
                        mid,
                        map_len,
                        ffi::PROT_READ | ffi::PROT_WRITE,
                        ffi::MAP_PRIVATE | ffi::MAP_ANONYMOUS | ffi::MAP_FIXED,
                        -1,
                        0,
                    )
                }
                None => ffi::mmap(
                    ptr::null_mut(),
                    map_len,
                    ffi::PROT_READ | ffi::PROT_WRITE,
                    ffi::MAP_PRIVATE | ffi::MAP_ANONYMOUS,
                    -1,
                    0,
                ),
            };
            if rx == ffi::MAP_FAILED {
                let e = io::Error::last_os_error();
                if let Some((base, total)) = reserved {
                    if ffi::munmap(base, total) != 0 {
                        cit_warn!(
                            "cit: munmap(guarded span) after RW map failure failed: {}",
                            io::Error::last_os_error()
                        );
                    }
                }
                drop(buf);
                return Err(AllocError::Mmap("RX view", e));
            }
            let exec_guard = MappedExecGuard::new(rx, map_len, reserved);
            ptr::copy_nonoverlapping(rw.cast_const(), rx.cast::<u8>(), len);
            if map_len > len {
                let tail = slice::from_raw_parts_mut(rx.cast::<u8>().add(len), map_len - len);
                fill_trap_bytes(tail, len);
            }
            if ffi::mprotect(rx, map_len, ffi::PROT_READ | ffi::PROT_EXEC) != 0 {
                let e = io::Error::last_os_error();
                drop(exec_guard);
                drop(buf);
                return Err(AllocError::Mmap("mprotect(PROT_READ|PROT_EXEC)", e));
            }

            let rx_u8 = exec_guard.rx_const();
            self.finalize_code(rx_u8, rx_u8, map_len);
            drop(buf);
            self.register_and_commit(exec_guard, len)
        }
    }

    #[cfg(all(feature = "std", target_os = "windows"))]
    fn finalize_windows(&mut self, buf: CodeBuf) -> Result<CodePointerHandle, AllocError> {
        let map_len = buf.map_len;
        let rw = buf.rw;
        let len = buf.len;
        let guard_len = self.page_size;
        // SAFETY: commits strictly `PAGE_READWRITE`, copies `len` bytes + trap tail, transitions
        // strictly to `PAGE_EXECUTE_READ` (never RWX), flushes I-cache, and disarms `exec_guard`
        // only after CPT registration succeeds.
        unsafe {
            let reserved =
                if buf.guard_pages { Some(self.reserve_guarded_span(map_len)?) } else { None };
            let rx = match reserved {
                Some((base, _total)) => {
                    let mid = base.cast::<u8>().add(guard_len).cast::<c_void>();
                    ffi::VirtualAlloc(mid, map_len, ffi::MEM_COMMIT, ffi::PAGE_READWRITE)
                }
                None => ffi::VirtualAlloc(
                    ptr::null_mut(),
                    map_len,
                    ffi::MEM_RESERVE | ffi::MEM_COMMIT,
                    ffi::PAGE_READWRITE,
                ),
            };
            if rx.is_null() {
                let e = io::Error::last_os_error();
                if let Some((base, _total)) = reserved {
                    if ffi::VirtualFree(base, 0, ffi::MEM_RELEASE) == 0 {
                        cit_warn!(
                            "cit: VirtualFree cleanup failed: {}",
                            io::Error::last_os_error()
                        );
                    }
                }
                drop(buf);
                return Err(AllocError::Mmap("RX commit", e));
            }
            let exec_guard = MappedExecGuard::new(rx, map_len, reserved);
            ptr::copy_nonoverlapping(rw.cast_const(), rx.cast::<u8>(), len);
            if map_len > len {
                let tail = slice::from_raw_parts_mut(rx.cast::<u8>().add(len), map_len - len);
                fill_trap_bytes(tail, len);
            }
            let mut old_prot: u32 = 0;
            if ffi::VirtualProtect(rx, map_len, ffi::PAGE_EXECUTE_READ, &raw mut old_prot) == 0 {
                let e = io::Error::last_os_error();
                drop(exec_guard);
                drop(buf);
                return Err(AllocError::Mmap("VirtualProtect(PAGE_EXECUTE_READ)", e));
            }
            let rx_u8 = exec_guard.rx_const();
            self.finalize_code(rx_u8, rx_u8, map_len);
            drop(buf);
            self.register_and_commit(exec_guard, len)
        }
    }
    #[cfg(not(feature = "std"))]
    fn alloc_staging(len: usize, map_len: usize, guard_pages: bool) -> Result<CodeBuf, AllocError> {
        // SAFETY: allocates a non-executable `PageProt::ReadWrite` staging buffer via `BareMetalExecOps`.
        unsafe {
            let rw = ffi::alloc_pages("RW staging buffer", map_len, PageProt::ReadWrite)?;
            Ok(CodeBuf { fd: -1, rw: rw.cast::<u8>(), len, map_len, guard_pages })
        }
    }

    #[cfg(all(
        feature = "std",
        any(target_os = "linux", target_os = "android", target_os = "freebsd")
    ))]
    fn alloc_staging(len: usize, map_len: usize, guard_pages: bool) -> Result<CodeBuf, AllocError> {
        // SAFETY: raw fd and `mmap` return values are validated immediately and cleaned up on error.
        unsafe {
            let fd = ffi::create_anon_fd(c"cit-jit".as_ptr());
            if fd < 0 {
                return Err(AllocError::Memfd(io::Error::last_os_error()));
            }
            if ffi::ftruncate(fd, map_len as ffi::OffT) != 0 {
                let e = io::Error::last_os_error();
                if ffi::close(fd) != 0 {
                    cit_warn!("cit: close(memfd) cleanup failed: {}", io::Error::last_os_error());
                }
                return Err(AllocError::Ftruncate(e));
            }
            let rw = ffi::mmap(
                ptr::null_mut(),
                map_len,
                ffi::PROT_READ | ffi::PROT_WRITE,
                ffi::MAP_SHARED,
                fd,
                0,
            );
            if rw == ffi::MAP_FAILED {
                let e = io::Error::last_os_error();
                if ffi::close(fd) != 0 {
                    cit_warn!("cit: close(memfd) cleanup failed: {}", io::Error::last_os_error());
                }
                return Err(AllocError::Mmap("RW alias", e));
            }
            Ok(CodeBuf { fd, rw: rw.cast::<u8>(), len, map_len, guard_pages })
        }
    }

    #[cfg(all(
        feature = "std",
        any(
            target_os = "macos",
            target_os = "openbsd",
            target_os = "netbsd",
            target_os = "dragonfly",
            target_os = "illumos",
            target_os = "solaris"
        )
    ))]
    fn alloc_staging(len: usize, map_len: usize, guard_pages: bool) -> Result<CodeBuf, AllocError> {
        // SAFETY: allocates a private non-executable staging buffer finalized via `MAP_JIT`
        // (Apple Silicon) or strict `mprotect` W^X (Intel macOS, BSDs, illumos/Solaris).
        unsafe {
            let rw = ffi::mmap(
                ptr::null_mut(),
                map_len,
                ffi::PROT_READ | ffi::PROT_WRITE,
                ffi::MAP_PRIVATE | ffi::MAP_ANONYMOUS,
                -1,
                0,
            );
            if rw == ffi::MAP_FAILED {
                return Err(AllocError::Mmap("RW staging buffer", io::Error::last_os_error()));
            }
            Ok(CodeBuf { fd: -1, rw: rw.cast::<u8>(), len, map_len, guard_pages })
        }
    }

    #[cfg(all(feature = "std", target_os = "windows"))]
    fn alloc_staging(len: usize, map_len: usize, guard_pages: bool) -> Result<CodeBuf, AllocError> {
        // SAFETY: allocates a non-executable `PAGE_READWRITE` staging buffer released at finalize/drop.
        unsafe {
            let rw = ffi::VirtualAlloc(
                ptr::null_mut(),
                map_len,
                ffi::MEM_RESERVE | ffi::MEM_COMMIT,
                ffi::PAGE_READWRITE,
            );
            if rw.is_null() {
                return Err(AllocError::Mmap("RW staging buffer", io::Error::last_os_error()));
            }
            Ok(CodeBuf { fd: -1, rw: rw.cast::<u8>(), len, map_len, guard_pages })
        }
    }
}

impl ExecAllocator for MemfdExecAllocator {
    fn alloc(&mut self, len: usize, params: &AllocParams) -> Result<CodeBuf, AllocError> {
        if len == 0 {
            return Err(AllocError::ZeroLen);
        }
        if params.placement != Placement::Anywhere {
            return Err(AllocError::Unsupported("constrained sandbox placement"));
        }
        let map_len = self.round_up_to_page(len)?;
        Self::alloc_staging(len, map_len, self.guard_pages || params.guard_pages)
    }

    fn finalize(&mut self, buf: CodeBuf) -> Result<CodePointerHandle, AllocError> {
        #[cfg(not(feature = "std"))]
        {
            self.finalize_nostd(buf)
        }
        #[cfg(all(feature = "std", unix))]
        {
            self.finalize_unix(buf)
        }
        #[cfg(all(feature = "std", target_os = "windows"))]
        {
            self.finalize_windows(buf)
        }
    }

    unsafe fn finalize_code(&mut self, rw: *const u8, rx: *const u8, len: usize) {
        self.finalize_code_calls += 1;
        // SAFETY: forwarded from `ExecAllocator::finalize_code` contract — both `rw` and `rx`
        // are live `len`-byte views of the freshly emitted machine code.
        unsafe {
            ffi::flush_icache_dual_va(rw, rx, len);
        }
    }
}

impl Drop for MemfdExecAllocator {
    fn drop(&mut self) {
        // Revoke every registered CPT handle BEFORE unmapping its executable pages so no
        // concurrent or subsequent table lookup can resolve a freed code pointer.
        for m in &self.live {
            self.registrar.revoke(m.handle);
            // SAFETY: each mapping came from a successful `finalize_*` and is unmapped once.
            unsafe {
                unmap_exec_mapping(m.rx, m.map_len, m.span);
            }
        }
    }
}
