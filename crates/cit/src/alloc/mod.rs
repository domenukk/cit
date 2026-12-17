//! Executable-memory allocation contracts, error types, CFI registrars, and the standalone
//! native 64-bit W^X allocator ([`MemfdExecAllocator`]).
//!
//! Error types ([`AllocError`], [`InitError`]), allocation knobs ([`AllocParams`], [`Placement`]),
//! and registrar traits ([`CodeRegistrar`], [`CptRegistrar`]) are available on every target
//! (including `wasm32`). On 64-bit native platforms, this module additionally exposes
//! [`MemfdExecAllocator`], [`CodeBuf`], and [`ExecAllocator`] implementing strict dual-mapped W^X.

#[cfg(not(target_family = "wasm"))]
mod native;
#[cfg(all(test, feature = "std", not(target_family = "wasm")))]
mod tests;

#[cfg(not(target_family = "wasm"))]
pub use self::native::{CodeBuf, ExecAllocator, MemfdExecAllocator};

use rust_alloc::string::String;
use rust_alloc::sync::Arc;

use crate::sandbox::{CodePointerHandle, CodePointerTable, FunctionKind};
use crate::sync::Mutex;

/// OS error payload carried by [`AllocError`]: `std::io::Error` when `feature = "std"` is enabled,
/// or a lightweight `Copy` errno wrapper in `#![no_std]` builds.
#[cfg(feature = "std")]
pub type OsError = std::io::Error;

/// Lightweight `#![no_std]` OS error code carried by [`AllocError`].
#[cfg(not(feature = "std"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct OsError(pub i32);

#[cfg(not(feature = "std"))]
impl OsError {
    /// Out-of-memory / allocation refused (`-ENOMEM`).
    pub const ENOMEM: Self = Self(-12);
    /// Invalid argument or unaligned page mapping (`-EINVAL`).
    pub const EINVAL: Self = Self(-22);

    /// Creates a new [`OsError`] from a raw platform integer error code (API parity with
    /// `std::io::Error::from_raw_os_error`).
    #[inline]
    #[must_use]
    pub const fn from_raw_os_error(code: i32) -> Self {
        Self(code)
    }

    /// Returns the raw platform integer error code (API parity with
    /// `std::io::Error::raw_os_error`).
    #[inline]
    #[must_use]
    pub const fn raw_os_error(&self) -> Option<i32> {
        Some(self.0)
    }
}

#[cfg(not(feature = "std"))]
impl core::fmt::Display for OsError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "os error {}", self.0)
    }
}

#[cfg(not(feature = "std"))]
impl core::error::Error for OsError {}

/// Why an executable-memory or dynamic WebAssembly JIT allocation failed.
#[derive(Debug, thiserror::Error)]
pub enum AllocError {
    /// A zero-length function or empty module was requested.
    #[error("cannot allocate a zero-length code buffer")]
    ZeroLen,
    /// `memfd_create` failed.
    #[error("memfd_create failed: {0}")]
    Memfd(OsError),
    /// `ftruncate` of the memfd failed.
    #[error("ftruncate failed: {0}")]
    Ftruncate(OsError),
    /// An `mmap` / bare-metal page mapping call failed (the `&str` names which mapping).
    #[error("mmap({0}) failed: {1}")]
    Mmap(&'static str, OsError),
    /// A hardening or target capability was requested that this allocator cannot honor.
    #[error("unsupported allocation request: {0}")]
    Unsupported(&'static str),
    /// Allocation would exceed the owning executable arena's configured byte budget.
    #[error(
        "executable memory budget exceeded (requested {requested} B, live {live} B, limit {limit} B)"
    )]
    BudgetExceeded {
        /// Additional bytes requested.
        requested: usize,
        /// Bytes currently live in the arena before this request.
        live: usize,
        /// Configured maximum bytes for the arena.
        limit: usize,
    },
    /// Dynamic WebAssembly JIT module compilation or linking failed in the host engine.
    #[error("WebAssembly JIT compilation failed: {0}")]
    WasmCompile(String),
}

/// Error returned by fallible in-place slab initializers.
#[derive(Debug, thiserror::Error)]
pub enum InitError<E> {
    /// Executable-memory reservation, staging protection, or CFI registration failed.
    #[error(transparent)]
    Alloc(#[from] AllocError),
    /// The caller-supplied code-emission or relocation callback returned an error (the reserved
    /// slab span was scrubbed with trap bytes and reclaimed before returning).
    #[error("code initializer failed: {0}")]
    Init(E),
}

/// Where a code allocation may be placed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Placement {
    /// No placement constraint.
    #[default]
    Anywhere,
    /// Must live inside an OOB sandbox reservation (fails closed when unsupported).
    WithinSandbox,
}

/// Allocation-time knobs threaded through executable allocators.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct AllocParams {
    /// Request untouchable guard pages around the allocation.
    pub guard_pages: bool,
    /// Placement constraint (honors [`Placement::Anywhere`]; fails closed on others).
    pub placement: Placement,
}

impl AllocParams {
    /// Default allocation parameters.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Construct [`AllocParams`] with explicit `guard_pages` and `placement`.
    #[must_use]
    pub const fn with_options(guard_pages: bool, placement: Placement) -> Self {
        Self { guard_pages, placement }
    }
}

/// Sink that records a finalized executable code pointer and returns its CPT handle.
pub trait CodeRegistrar {
    /// Fallibly registers the executable entry at `rx` (length `len`), returning
    /// [`AllocError`] instead of panicking when registrar capacity is exhausted.
    ///
    /// # Errors
    /// Returns [`AllocError`] if the registrar cannot accept another entry.
    fn try_register(&self, rx: *const u8, len: usize) -> Result<CodePointerHandle, AllocError>;

    /// Revoke `handle` before its backing executable mapping is unmapped.
    fn revoke(&self, _handle: CodePointerHandle) {}
}

/// Default [`CodeRegistrar`]: registers the RX pointer into a [`CodePointerTable`].
pub struct CptRegistrar {
    cpt: Arc<Mutex<CodePointerTable>>,
    kind: FunctionKind,
}

impl CptRegistrar {
    /// Wraps a shared [`CodePointerTable`], registering entries as [`FunctionKind::JitEntry`].
    #[must_use]
    pub fn new(cpt: Arc<Mutex<CodePointerTable>>) -> Self {
        Self { cpt, kind: FunctionKind::JitEntry }
    }

    /// Wraps a shared [`CodePointerTable`], registering every finalized entry with `kind`.
    ///
    /// # Panics
    /// Panics if `kind == FunctionKind::Invalid`.
    #[must_use]
    pub fn with_kind(cpt: Arc<Mutex<CodePointerTable>>, kind: FunctionKind) -> Self {
        assert!(kind.is_valid(), "CptRegistrar::with_kind rejects FunctionKind::Invalid");
        Self { cpt, kind }
    }
}

impl CodeRegistrar for CptRegistrar {
    fn try_register(&self, rx: *const u8, _len: usize) -> Result<CodePointerHandle, AllocError> {
        if !self.kind.is_valid() {
            return Err(AllocError::Unsupported(
                "cannot register CodePointerHandle with FunctionKind::Invalid",
            ));
        }
        let mut cpt = self.cpt.lock();
        cpt.try_register_code_typed(rx, self.kind)
            .map_err(|_err| AllocError::Unsupported("CodePointerTable capacity exhausted"))
    }

    fn revoke(&self, handle: CodePointerHandle) {
        if !self.cpt.lock().revoke_handle(handle) {
            debug_assert!(handle.as_raw() != 0, "revoked unknown CodePointerHandle");
        }
    }
}
