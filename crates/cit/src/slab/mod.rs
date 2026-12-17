//! Sub-page W^X executable slab pooling (`JitPageArena` and `ExecutableSlabSlot`).
//!
//! Pools compiled machine code into reference-counted `64 KiB` (or OS page-size if larger)
//! slabs with `64`-byte cache-line slot alignment, flanked by contiguous hardware `PROT_NONE`
//! (`PAGE_NOACCESS` on Windows) guard pages and protected by ABA-immune
//! [`CodePointerTable`](crate::CodePointerTable) forward-edge CFI handles.
//!
//! ## Frontend Capabilities
//!
//! - **Simple publication**: [`ExecutableSlabSlot::new`], [`ExecutableSlabSlot::new_typed`], and
//!   [`ExecutableSlabSlot::new_batch`] for relocation-free buffers.
//! - **In-place relocation & direct cross-function linking**: [`ExecutableSlabSlot::try_new_with`]
//!   and [`ExecutableSlabSlot::try_new_batch_with`] reserve final executable addresses (`rx_ptr`)
//!   up front and pass every sibling slot's [`BatchSlotLayout`] to the caller's emission callback
//!   before sealing W^X and flushing instruction caches (pair with [`crate::reloc`]).
//! - **Per-isolate memory budgets**: [`JitPageArena::with_max_bytes`] caps live W^X slab memory for
//!   sandboxed or multi-tenant runtimes, observable via [`JitPageArena::stats`].
//! - **Disassembly & profiling**: [`ExecutableSlabSlot::as_bytes`],
//!   [`ExecutableSlabSlot::addr_range`], and `ExecutableSlabSlot::register_perf_symbol` (`std`).

use core::convert::Infallible;
use core::ffi::c_void;
use core::mem::ManuallyDrop;
use core::ops::Range;
use core::ptr;
use core::slice;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
#[cfg(feature = "std")]
use std::io;

use rust_alloc::sync::{Arc, Weak};
use rust_alloc::vec;
use rust_alloc::vec::Vec;

use crate::alloc::{AllocError, InitError};
use crate::ffi;
#[cfg(feature = "std")]
use crate::perf_map::register_perf_map_symbol;
use crate::qsbr::{current_thread_tag, process_can_skip_unattached_sync, QsbrDomain};
use crate::sandbox::{CodePointerHandle, FunctionKind};
use crate::sync::{Mutex, OnceLock};

/// Default base page unit (`4 KiB`) used to define [`SLAB_SIZE`].
/// Runtime OS page granularity is always queried via `cit::ffi::page_size()` (`4K`/`16K`/`64K`).
pub const PAGE_SIZE: usize = 4096;
/// Default sub-page arena slab size in bytes (`64 KiB = 16 * 4096`).
pub const SLAB_SIZE: usize = 16 * PAGE_SIZE;
/// Minimum machine-code cache-line alignment inside a slab (`64` bytes).
///
/// On single-VA strict-`mprotect` targets (Intel macOS `x86_64`, OpenBSD, NetBSD, DragonFly,
/// illumos, Solaris), [`JitPageArena`] promotes per-slot alignment to `ffi::page_size()` so
/// independent live slots never share an OS page whose `PROT_EXEC` permission could be toggled
/// by another thread.
pub const SLOT_ALIGN: usize = 64;

#[cfg(target_arch = "x86_64")]
const TRAP_PAD_BYTE: u8 = 0xCC; // `int3`
#[cfg(target_arch = "aarch64")]
const TRAP_PAD_BYTE: u8 = 0x00; // `udf #0` (`0x0000_0000`; `brk #0` = `0xD420_0000`)
#[cfg(any(test, target_arch = "riscv64"))]
const RISCV64_EBREAK_BYTES: [u8; 4] = 0x0010_0073_u32.to_le_bytes(); // `ebreak`
#[cfg(any(test, target_arch = "riscv64"))]
const RISCV64_UNIMP_BYTE: u8 = 0x00; // `c.unimp` / `unimp` (`0x0000_0000`)
#[cfg(target_arch = "s390x")]
const TRAP_PAD_BYTE: u8 = 0x00; // illegal `0x0000` opcode trap

/// Fills `dst` (starting at byte offset `base_offset` inside a 4-byte-aligned code region)
/// with 4-byte aligned `word` trap instructions, padding any unaligned leading/trailing edge
/// bytes with `pad_byte`.
#[cfg(any(test, target_arch = "riscv64"))]
#[inline]
pub(crate) fn fill_aligned_word_trap(
    dst: &mut [u8],
    base_offset: usize,
    word: [u8; 4],
    pad_byte: u8,
) {
    let lead = ((4 - (base_offset & 3)) & 3).min(dst.len());
    dst[..lead].fill(pad_byte);
    let (chunks, remainder) = dst[lead..].as_chunks_mut::<4>();
    chunks.fill(word);
    remainder.fill(pad_byte);
}

/// Fills `dst` (positioned at `base_offset` inside a page/slab) with the host architecture's
/// trap instruction encoding (`x86_64` `0xCC` `int3`, `aarch64` `0x0000_0000` `udf #0`,
/// `riscv64` 4-byte aligned `0x0010_0073` `ebreak` with `0x00` `unimp` alignment padding,
/// `s390x` `0x0000` illegal trap).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", target_arch = "s390x"))]
#[inline]
pub(crate) fn fill_trap_bytes(dst: &mut [u8], _base_offset: usize) {
    dst.fill(TRAP_PAD_BYTE);
}

#[cfg(target_arch = "riscv64")]
#[inline]
pub(crate) fn fill_trap_bytes(dst: &mut [u8], base_offset: usize) {
    fill_aligned_word_trap(dst, base_offset, RISCV64_EBREAK_BYTES, RISCV64_UNIMP_BYTE);
}

/// Verifies that every byte in `buf` (at `base_offset`) matches [`fill_trap_bytes`].
#[cfg(test)]
pub(crate) fn is_trap_scrubbed(buf: &[u8], base_offset: usize) -> bool {
    let mut expected = vec![0u8; buf.len()];
    fill_trap_bytes(&mut expected, base_offset);
    buf == expected.as_slice()
}

/// Rounds `val` up to the next multiple of power-of-two `align`, returning `None` if `align` is
/// not a power of two or if rounding overflows `usize`.
#[inline]
#[must_use]
pub const fn checked_align_up(val: usize, align: usize) -> Option<usize> {
    if !align.is_power_of_two() {
        return None;
    }
    match val.checked_add(align - 1) {
        Some(v) => Some(v & !(align - 1)),
        None => None,
    }
}

mod batch;

pub use batch::{BatchSlotLayout, BatchSlotSpec};

/// Snapshot of slab allocation and live executable-memory usage for a [`JitPageArena`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArenaStats {
    /// Cumulative number of OS slabs created by this arena since construction.
    pub total_slab_allocations: usize,
    /// Number of OS slabs still held alive by the arena or outstanding [`ExecutableSlabSlot`]s.
    pub live_slabs: usize,
    /// Total executable-body bytes mapped across all currently live slabs (excluding guard pages).
    pub live_slab_bytes: usize,
    /// Configured maximum live slab bytes (`usize::MAX` when unbounded).
    pub max_bytes: usize,
}

/// Maximum number of empty trap-scrubbed slabs retained in an arena's reuse pool.
pub(super) const MAX_FREE_SLABS: usize = 8;

/// Unreferenced, non-poisoned slab mappings parked in [`ArenaBudgetTracker::free_pool`] for reuse
/// without repeating `memfd_create`/`mmap`/`munmap` syscalls.
#[derive(Debug)]
pub(super) struct RecycledSlab {
    rx_ptr: *mut c_void,
    rw_ptr: *mut c_void,
    rw_unmap_base: *mut c_void,
    span_base: *mut c_void,
    span_total: usize,
    capacity: usize,
    persistent_rw: bool,
    va_lease: Option<va_window::VaSlabLease>,
}

// SAFETY: `RecycledSlab` exclusively owns unreferenced slab views with zero live slot leases or
// `SlabBacking` handles remaining.
unsafe impl Send for RecycledSlab {}

impl RecycledSlab {
    fn from_views(
        views: os_map::MappedSlabViews,
        capacity: usize,
        persistent_rw: bool,
        va_lease: Option<va_window::VaSlabLease>,
    ) -> Self {
        Self {
            rx_ptr: views.rx_ptr,
            rw_ptr: views.rw_ptr,
            rw_unmap_base: views.rw_unmap_base,
            span_base: views.span_base,
            span_total: views.span_total,
            capacity,
            persistent_rw,
            va_lease,
        }
    }

    fn into_parts(
        mut self,
    ) -> (os_map::MappedSlabViews, usize, bool, Option<va_window::VaSlabLease>) {
        let views = os_map::MappedSlabViews {
            rx_ptr: self.rx_ptr,
            rw_ptr: self.rw_ptr,
            rw_unmap_base: self.rw_unmap_base,
            span_base: self.span_base,
            span_total: self.span_total,
        };
        let capacity = self.capacity;
        let persistent_rw = self.persistent_rw;
        let va_lease = self.va_lease.take();
        self.rx_ptr = ptr::null_mut();
        (views, capacity, persistent_rw, va_lease)
    }
}

impl Drop for RecycledSlab {
    fn drop(&mut self) {
        if self.rx_ptr.is_null() {
            return;
        }
        if self.va_lease.as_ref().is_some_and(va_window::VaSlabLease::is_contiguous_fixed) {
            // SAFETY: `RecycledSlab` exclusively owns these views; `self.va_lease` drops right
            // after and restores `PROT_NONE` over `rx_ptr`.
            unsafe {
                os_map::unmap_rw_view_only(self.rx_ptr, self.rw_ptr, self.capacity);
            }
        } else {
            // SAFETY: `RecycledSlab` exclusively owns these standalone views.
            unsafe {
                os_map::unmap_slab_views(
                    self.rx_ptr,
                    self.rw_ptr,
                    self.rw_unmap_base,
                    self.span_base,
                    self.span_total,
                    self.capacity,
                );
            }
        }
        self.rx_ptr = ptr::null_mut();
    }
}

#[derive(Debug)]
pub(super) struct ArenaBudgetTracker {
    pub(super) live_slabs: AtomicUsize,
    pub(super) live_bytes: AtomicUsize,
    pub(super) owner_thread_tag: AtomicU64,
    pub(super) ever_multi_thread: AtomicBool,
    pub(super) single_executor_certified: AtomicBool,
    pub(super) auto_release_retired_rw_ptes: AtomicBool,
    pub(super) attached_qsbr: OnceLock<QsbrDomain>,
    free_pool: Mutex<Vec<RecycledSlab>>,
}

impl Default for ArenaBudgetTracker {
    fn default() -> Self {
        Self::new_isolated()
    }
}

impl Drop for ArenaBudgetTracker {
    fn drop(&mut self) {
        self.drain_free_pool();
    }
}

impl ArenaBudgetTracker {
    #[inline]
    pub(super) fn new_isolated() -> Self {
        Self {
            live_slabs: AtomicUsize::new(0),
            live_bytes: AtomicUsize::new(0),
            owner_thread_tag: AtomicU64::new(current_thread_tag()),
            ever_multi_thread: AtomicBool::new(false),
            single_executor_certified: AtomicBool::new(false),
            auto_release_retired_rw_ptes: AtomicBool::new(false),
            attached_qsbr: OnceLock::new(),
            free_pool: Mutex::new(Vec::new()),
        }
    }

    #[inline]
    pub(super) fn new_global() -> Self {
        Self {
            live_slabs: AtomicUsize::new(0),
            live_bytes: AtomicUsize::new(0),
            owner_thread_tag: AtomicU64::new(0),
            ever_multi_thread: AtomicBool::new(true),
            single_executor_certified: AtomicBool::new(false),
            auto_release_retired_rw_ptes: AtomicBool::new(false),
            attached_qsbr: OnceLock::new(),
            free_pool: Mutex::new(Vec::new()),
        }
    }

    pub(super) fn try_recycle_slab(&self, slab: RecycledSlab) -> Result<(), RecycledSlab> {
        let mut pool = self.free_pool.lock();
        if pool.len() < MAX_FREE_SLABS {
            pool.push(slab);
            Ok(())
        } else {
            Err(slab)
        }
    }

    pub(super) fn take_free_slab(
        &self,
        capacity: usize,
        persistent_rw: bool,
        use_va_window: bool,
    ) -> Option<RecycledSlab> {
        let mut pool = self.free_pool.lock();
        let pos = pool.iter().position(|s| {
            s.capacity == capacity
                && s.persistent_rw == persistent_rw
                && s.va_lease.is_some() == use_va_window
        })?;
        Some(pool.swap_remove(pos))
    }

    pub(super) fn drain_free_pool(&self) {
        let drained = {
            let mut pool = self.free_pool.lock();
            core::mem::take(&mut *pool)
        };
        for slab in drained {
            self.live_slabs.fetch_sub(1, Ordering::Relaxed);
            self.live_bytes.fetch_sub(slab.capacity, Ordering::Relaxed);
            drop(slab);
        }
    }

    #[cfg(test)]
    pub(super) fn free_pool_len(&self) -> usize {
        self.free_pool.lock().len()
    }

    #[inline]
    pub(super) fn observe_caller_thread(&self) {
        if !self.ever_multi_thread.load(Ordering::Acquire)
            && self.owner_thread_tag.load(Ordering::Acquire) != current_thread_tag()
        {
            self.ever_multi_thread.store(true, Ordering::SeqCst);
        }
    }

    #[inline]
    pub(super) fn can_skip_cross_core_sync(&self, explicit_qsbr: Option<&QsbrDomain>) -> bool {
        // 1. Arena-level invariant FIRST (`P1-2`): `JitPageArena::global()` (`owner_thread_tag == 0`,
        //    `ever_multi_thread == true`) or any arena touched from >1 thread without a certified
        //    `bind_single_executor_thread` handoff MUST NEVER skip, even when an explicit 1-worker
        //    `QsbrDomain` is passed.
        if self.ever_multi_thread.load(Ordering::Acquire) {
            return false;
        }
        let owner = self.owner_thread_tag.load(Ordering::Acquire);
        if owner == 0 || owner != current_thread_tag() {
            self.ever_multi_thread.store(true, Ordering::SeqCst);
            return false;
        }
        let certified = self.single_executor_certified.load(Ordering::Acquire);
        // 2. Process-level single-OS-thread check (`P1-1`): prevents unregistered reader threads
        //    executing a cloned `ExecutableSlabSlot` or raw `rx_ptr` from missing `SYNC_CORE`.
        //    Bypassed strictly when the caller opted in via `certify_single_executor_owner`.
        if !certified && !ffi::is_process_single_threaded() {
            return false;
        }
        // 3. Both attached and explicit `QsbrDomain`s (if any) must also certify <= 1 worker, so
        //    registering >1 QSBR vCPU workers for MTTCG automatically forces `membarrier(SYNC_CORE)`.
        if let Some(attached) = self.attached_qsbr.get() {
            if !attached.can_skip_cross_core_sync() {
                return false;
            }
        }
        if let Some(q) = explicit_qsbr {
            if !q.can_skip_cross_core_sync() {
                return false;
            }
        }
        if certified {
            return true;
        }
        process_can_skip_unattached_sync(owner)
    }
}

mod backing;
mod bt;
mod os_map;
mod patch;
mod va_window;
use backing::SlabBacking;
pub use bt::{FlushReport, SlabPoolClass, VaWindowInfo, DEFAULT_FLUSH_HIGH_WATER_BPS};
use os_map::slot_alignment;
use va_window::VaWindow;

type ReleasedSlotItem = (usize, usize, CodePointerHandle);

#[derive(Debug)]
struct SlotLease {
    entry: *const u8,
    handle: CodePointerHandle,
    slot_offset: usize,
    len: usize,
    aligned_len: usize,
    capacity: usize,
    reclaim_on_drop: bool,
    slab: Arc<SlabBacking>,
}

// SAFETY: `entry` points to an immutable W^X RX slot kept alive by `slab: Arc<SlabBacking>`.
unsafe impl Send for SlotLease {}
// SAFETY: `SlotLease` is completely immutable until the final `Arc<SlotLease>` drops.
unsafe impl Sync for SlotLease {}

impl Drop for SlotLease {
    fn drop(&mut self) {
        if self.reclaim_on_drop {
            self.slab.release_slot(self.slot_offset, self.aligned_len, self.handle);
        }
    }
}

/// An immutable, reference-counted executable slot inside a [`JitPageArena`] slab.
///
/// Cloning an [`ExecutableSlabSlot`] is an $O(1)$ atomic reference-count increment that keeps
/// the underlying W^X mapping and forward-edge CFI [`CodePointerHandle`] alive. When the final
/// clone drops, the handle is revoked and the slot bytes are scrubbed with architectural trap
/// instructions before recycling.
#[derive(Debug, Clone)]
pub struct ExecutableSlabSlot {
    lease: Arc<SlotLease>,
}

impl ExecutableSlabSlot {
    /// Allocates a `64`-byte aligned slot in [`JitPageArena::global`] and publishes `code` as
    /// [`FunctionKind::JitEntry`].
    ///
    /// # Errors
    /// Returns [`AllocError`] if `code` is empty or OS mapping/protection fails.
    pub fn new(code: &[u8]) -> Result<Self, AllocError> {
        JitPageArena::global().alloc_exec(code)
    }

    /// Allocates a `64`-byte aligned slot in [`JitPageArena::global`] and publishes `code` with an
    /// explicit forward-edge CFI `kind` (for example [`FunctionKind::IcHandler`],
    /// [`FunctionKind::ClosureEntry`], or [`FunctionKind::user`]).
    ///
    /// # Errors
    /// Returns [`AllocError`] if `code` is empty, `kind` is invalid, or OS mapping fails.
    pub fn new_typed(code: &[u8], kind: FunctionKind) -> Result<Self, AllocError> {
        JitPageArena::global().alloc_exec_typed(code, kind)
    }

    /// Reserves a `len`-byte slot in [`JitPageArena::global`] and invokes `init(rw_buf, rx_ptr)`
    /// to emit machine code and patch PC-relative relocations directly before sealing W^X.
    ///
    /// # Errors
    /// Returns [`AllocError`] if `len == 0`, `kind` is invalid, or OS mapping fails.
    pub fn new_with<F>(len: usize, kind: FunctionKind, init: F) -> Result<Self, AllocError>
    where
        F: FnOnce(&mut [u8], *const u8),
    {
        JitPageArena::global().alloc_exec_with(len, kind, init)
    }

    /// Fallible variant of [`ExecutableSlabSlot::new_with`]; if `init` returns `Err(e)` (for
    /// example a [`RelocError`](crate::RelocError)), the slot is scrubbed with trap instructions
    /// and reclaimed cleanly.
    ///
    /// # Errors
    /// Returns [`InitError::Alloc`] on allocator failure or [`InitError::Init`] if `init` fails.
    pub fn try_new_with<E, F>(len: usize, kind: FunctionKind, init: F) -> Result<Self, InitError<E>>
    where
        F: FnOnce(&mut [u8], *const u8) -> Result<(), E>,
    {
        JitPageArena::global().try_alloc_exec_with(len, kind, init)
    }

    /// Publishes multiple machine-code buffers into [`JitPageArena::global`] in a single batched
    /// W^X transaction (minimizing `mprotect` syscalls and instruction-cache flushes).
    ///
    /// # Errors
    /// Returns [`AllocError`] if any slice in `codes` is empty or OS mapping/protection fails.
    pub fn new_batch(codes: &[&[u8]]) -> Result<Vec<Self>, AllocError> {
        JitPageArena::global().alloc_exec_batch(codes)
    }

    /// Reserves all functions in `specs` inside [`JitPageArena::global`] and invokes
    /// `init(func_idx, rw_buf, all_layouts)` with the final executable address of every sibling
    /// slot so mutually recursive functions can patch direct PC-relative calls before W^X seal.
    ///
    /// # Errors
    /// Returns [`AllocError`] if any spec has `len == 0`, invalid `kind`, or OS mapping fails.
    pub fn new_batch_with<F>(specs: &[BatchSlotSpec], init: F) -> Result<Vec<Self>, AllocError>
    where
        F: FnMut(usize, &mut [u8], &[BatchSlotLayout]),
    {
        JitPageArena::global().alloc_exec_batch_with(specs, init)
    }

    /// Fallible variant of [`ExecutableSlabSlot::new_batch_with`]; if any `init` call returns
    /// `Err(e)`, all reserved spans are trap-scrubbed and reclaimed without leaking executable
    /// handles.
    ///
    /// # Errors
    /// Returns [`InitError::Alloc`] on allocator failure or [`InitError::Init`] if `init` fails.
    pub fn try_new_batch_with<E, F>(
        specs: &[BatchSlotSpec],
        init: F,
    ) -> Result<Vec<Self>, InitError<E>>
    where
        F: FnMut(usize, &mut [u8], &[BatchSlotLayout]) -> Result<(), E>,
    {
        JitPageArena::global().try_alloc_exec_batch_with(specs, init)
    }

    /// Reclaims a batch of [`ExecutableSlabSlot`]s, coalescing uniquely-owned slots sharing a
    /// slab into a single CPT lock, `mprotect(RW)` + `mprotect(PROT_NONE)` pair, trap scrub, and
    /// free-range coalescing pass while leaving any live intervening slots untouched.
    pub fn drop_batch(slots: Vec<Self>) {
        if slots.len() <= 1 {
            drop(slots);
            return;
        }
        let mut entries: Vec<(usize, Arc<SlabBacking>, ReleasedSlotItem)> =
            Vec::with_capacity(slots.len());
        for slot in slots {
            let Ok(lease) = Arc::try_unwrap(slot.lease) else {
                continue;
            };
            if !lease.reclaim_on_drop {
                continue;
            }
            let manual = ManuallyDrop::new(lease);
            // SAFETY: `manual` is uniquely owned and never accessed again after `ptr::read` of
            // `manual.slab`; `reclaim_on_drop` was consumed into `entries` without running `Drop`.
            let slab = unsafe { ptr::read(&raw const manual.slab) };
            let key = Arc::as_ptr(&slab).addr();
            let item = (manual.slot_offset, manual.aligned_len, manual.handle);
            entries.push((key, slab, item));
        }
        if entries.is_empty() {
            return;
        }
        entries.sort_unstable_by_key(|&(key, _, _)| key);
        let mut iter = entries.into_iter();
        if let Some((mut cur_key, mut cur_slab, first_item)) = iter.next() {
            let mut batch: Vec<ReleasedSlotItem> = vec![first_item];
            for (key, slab, item) in iter {
                if key == cur_key {
                    batch.push(item);
                    drop(slab);
                } else {
                    cur_slab.release_slots_batched(&mut batch);
                    batch.clear();
                    cur_key = key;
                    cur_slab = slab;
                    batch.push(item);
                }
            }
            cur_slab.release_slots_batched(&mut batch);
        }
    }

    /// Returns the verified executable entry pointer (`PROT_READ | PROT_EXEC`), valid for the
    /// lifetime of this [`ExecutableSlabSlot`] (and any clones of it).
    #[inline]
    #[must_use]
    pub fn as_ptr(&self) -> *const u8 {
        self.lease.entry
    }

    /// Returns an immutable view of the published machine-code bytes (`len()` bytes) for
    /// disassemblers, debuggers, and code-emission tests.
    #[inline]
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: `lease.entry` is permanently mapped `PROT_READ | PROT_EXEC` and never mutated
        // until the final `Arc<SlotLease>` drops, outliving `&self`.
        unsafe { slice::from_raw_parts(self.lease.entry, self.lease.len) }
    }

    /// Returns the half-open virtual address range `start..end` covered by the unpadded code,
    /// suitable for stack-frame PC symbolization and profiler address tables.
    #[inline]
    #[must_use]
    pub fn addr_range(&self) -> Range<usize> {
        let start = self.lease.entry.addr();
        start..start.saturating_add(self.lease.len)
    }

    /// Registers this slot under `name` in `/tmp/perf-<pid>.map` on Linux (or Android's temp dir
    /// for `simpleperf`) so `perf`, `simpleperf`, and `samply` resolve samples inside this
    /// function (no-op on other platforms).
    ///
    /// # Errors
    /// Returns any [`io::Error`] encountered writing the perf map file on Linux or Android.
    #[cfg(feature = "std")]
    pub fn register_perf_symbol(&self, name: &str) -> io::Result<()> {
        register_perf_map_symbol(self.lease.entry, self.lease.len, name)
    }

    /// Returns the forward-edge CFI [`FunctionKind`] registered for this slot.
    #[inline]
    #[must_use]
    pub fn kind(&self) -> FunctionKind {
        self.lease.handle.kind()
    }

    /// Re-verifies this slot's [`CodePointerHandle`] against its owning slab's lock-free atomic
    /// CFI table (using this slot's registered [`kind`](Self::kind)) and returns the pointer.
    #[inline]
    #[must_use]
    pub fn resolve_verified(&self) -> Option<*const u8> {
        self.lease.slab.resolve_fast(self.lease.handle, self.lease.handle.kind())
    }

    /// Re-verifies this slot's [`CodePointerHandle`] against an explicit `expected_kind`,
    /// returning `None` if the slot was registered with a different [`FunctionKind`].
    #[inline]
    #[must_use]
    pub fn resolve_verified_typed(&self, expected_kind: FunctionKind) -> Option<*const u8> {
        self.lease.slab.resolve_fast(self.lease.handle, expected_kind)
    }

    /// Returns the slab-scoped forward-edge CFI [`CodePointerHandle`].
    #[inline]
    #[must_use]
    pub fn handle(&self) -> CodePointerHandle {
        self.lease.handle
    }

    /// Returns the unpadded machine-code length in bytes.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.lease.len
    }

    /// Returns `true` if the machine-code length is zero (never true for allocated slots).
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.lease.len == 0
    }

    /// Returns the `64`-byte aligned slot footprint inside the backing slab.
    #[inline]
    #[must_use]
    pub fn footprint_bytes(&self) -> usize {
        self.lease.aligned_len
    }

    /// Returns the total byte capacity of the backing slab (`64 KiB` for standard slabs).
    #[inline]
    #[must_use]
    pub fn slab_capacity_bytes(&self) -> usize {
        self.lease.capacity
    }
}

#[derive(Debug, Default)]
struct ActiveSlabCursor {
    slab: Option<Arc<SlabBacking>>,
    offset: usize,
}

impl ActiveSlabCursor {
    fn retire_into(
        &mut self,
        retired_slabs: &mut Vec<Weak<SlabBacking>>,
    ) -> Option<Arc<SlabBacking>> {
        let mut live_retired = None;
        if let Some(prev) = self.slab.take() {
            if !prev.poisoned.load(Ordering::Acquire) && Arc::strong_count(&prev) > 1 {
                if self.offset < prev.capacity {
                    prev.insert_coalesced_free_range(self.offset, prev.capacity - self.offset);
                }
                retired_slabs.push(Arc::downgrade(&prev));
                live_retired = Some(prev);
            }
        }
        self.offset = 0;
        live_retired
    }

    #[inline]
    fn take(&mut self) -> Option<Arc<SlabBacking>> {
        self.offset = 0;
        self.slab.take()
    }
}

#[derive(Debug, Default)]
struct ArenaState {
    cold: ActiveSlabCursor,
    hot: ActiveSlabCursor,
    retired_slabs: Vec<Weak<SlabBacking>>,
    total_slab_allocations: usize,
}

struct ReservePolicy<'a> {
    std_slab_cap: usize,
    max_bytes: usize,
    budget: &'a Arc<ArenaBudgetTracker>,
    va_window: Option<&'a Arc<VaWindow>>,
    persistent_rw: bool,
    class: SlabPoolClass,
}

struct ReservedSpan {
    slab: Arc<SlabBacking>,
    offset: usize,
    retired: Option<Arc<SlabBacking>>,
}

impl ArenaState {
    #[inline]
    fn new() -> Self {
        Self::default()
    }

    fn check_budget(
        requested: usize,
        max_bytes: usize,
        tracker: &ArenaBudgetTracker,
    ) -> Result<(), AllocError> {
        if max_bytes == usize::MAX {
            return Ok(());
        }
        let live = tracker.live_bytes.load(Ordering::Relaxed);
        if live.saturating_add(requested) > max_bytes {
            return Err(AllocError::BudgetExceeded { requested, live, limit: max_bytes });
        }
        Ok(())
    }

    fn try_reuse_pooled_span(
        &mut self,
        total_aligned: usize,
        slot_count: usize,
        class: SlabPoolClass,
    ) -> Option<(Arc<SlabBacking>, usize)> {
        let cursor = match class {
            SlabPoolClass::Hot => &self.hot,
            SlabPoolClass::Cold => &self.cold,
        };
        if let Some(active) = &cursor.slab {
            if let Some(off) = active.try_take_free_range(total_aligned, slot_count) {
                return Some((Arc::clone(active), off));
            }
        }
        // Keep `Hot` blocks densely packed on contiguous bump slabs instead of scattering them
        // across fragmented holes inside previously retired slabs.
        if class == SlabPoolClass::Hot {
            return None;
        }
        let mut idx = 0;
        while idx < self.retired_slabs.len() {
            let Some(slab) = self.retired_slabs[idx].upgrade() else {
                self.retired_slabs.swap_remove(idx);
                continue;
            };
            if slab.poisoned.load(Ordering::Acquire) {
                self.retired_slabs.swap_remove(idx);
                continue;
            }
            if let Some(off) = slab.try_take_free_range(total_aligned, slot_count) {
                return Some((slab, off));
            }
            idx += 1;
        }
        None
    }

    fn take_or_alloc_slab(
        other: &mut ActiveSlabCursor,
        policy: &ReservePolicy<'_>,
    ) -> Result<(Arc<SlabBacking>, bool), AllocError> {
        let effective_persistent = policy.persistent_rw && os_map::supports_persistent_rw();
        let use_va_window = policy.va_window.is_some();
        if let Some(pooled) =
            policy.budget.take_free_slab(policy.std_slab_cap, effective_persistent, use_va_window)
        {
            return Ok((
                Arc::new(SlabBacking::from_recycled(pooled, Some(Arc::clone(policy.budget)))),
                false,
            ));
        }
        let under_pressure =
            Self::check_budget(policy.std_slab_cap, policy.max_bytes, policy.budget).is_err()
                || policy.va_window.is_some_and(|w| w.allocated_slabs() >= w.info().max_slabs);
        if under_pressure && other.slab.as_ref().is_some_and(|s| Arc::strong_count(s) == 1) {
            drop(other.take());
        }
        if let Some(pooled) =
            policy.budget.take_free_slab(policy.std_slab_cap, effective_persistent, use_va_window)
        {
            return Ok((
                Arc::new(SlabBacking::from_recycled(pooled, Some(Arc::clone(policy.budget)))),
                false,
            ));
        }
        if under_pressure {
            policy.budget.drain_free_pool();
        }
        Self::check_budget(policy.std_slab_cap, policy.max_bytes, policy.budget)?;
        let backing = if let Some(window) = policy.va_window {
            SlabBacking::new_in_window(
                window,
                Some(Arc::clone(policy.budget)),
                policy.persistent_rw,
            )?
        } else {
            SlabBacking::new_tracked(
                policy.std_slab_cap,
                Some(Arc::clone(policy.budget)),
                policy.persistent_rw,
            )?
        };
        Ok((Arc::new(backing), true))
    }

    fn reserve_contiguous_span(
        &mut self,
        total_aligned: usize,
        slot_count: usize,
        policy: &ReservePolicy<'_>,
    ) -> Result<ReservedSpan, AllocError> {
        if let Some((slab, offset)) =
            self.try_reuse_pooled_span(total_aligned, slot_count, policy.class)
        {
            return Ok(ReservedSpan { slab, offset, retired: None });
        }
        let (cursor, other, retired_slabs, total_allocs) = match policy.class {
            SlabPoolClass::Hot => (
                &mut self.hot,
                &mut self.cold,
                &mut self.retired_slabs,
                &mut self.total_slab_allocations,
            ),
            SlabPoolClass::Cold => (
                &mut self.cold,
                &mut self.hot,
                &mut self.retired_slabs,
                &mut self.total_slab_allocations,
            ),
        };
        let needs_new_slab = match &cursor.slab {
            Some(slab) => {
                let fits = cursor.offset.saturating_add(total_aligned) <= slab.capacity
                    || (total_aligned <= slab.capacity
                        && slab.try_reclaim_trailing_free(&mut cursor.offset)
                        && cursor.offset.saturating_add(total_aligned) <= slab.capacity);
                !(fits && slab.try_reserve_cpt(slot_count))
            }
            None => true,
        };
        let mut retired = None;
        if needs_new_slab {
            // If the active slab has zero outstanding external leases, drop it before checking the
            // byte budget so sequential compile/drop workloads recycle cleanly inside tight caps.
            let prev = cursor.retire_into(retired_slabs);
            if policy.budget.auto_release_retired_rw_ptes.load(Ordering::Acquire) {
                retired = prev;
            } else {
                drop(prev);
            }
            let (new_slab, allocated_fresh) = Self::take_or_alloc_slab(other, policy)?;
            if !new_slab.try_reserve_cpt(slot_count) {
                return Err(AllocError::Unsupported("new slab CPT capacity smaller than batch"));
            }
            cursor.slab = Some(new_slab);
            cursor.offset = 0;
            if allocated_fresh {
                *total_allocs += 1;
            }
        }
        let slab_offset = cursor.offset;
        let slab = Arc::clone(
            cursor
                .slab
                .as_ref()
                .ok_or(AllocError::Unsupported("active slab missing after allocation"))?,
        );
        cursor.offset = slab_offset + total_aligned;
        Ok(ReservedSpan { slab, offset: slab_offset, retired })
    }
}

/// RAII guard owning a reserved pooled slab span and its `pending_cpt` reservation.
///
/// On normal publication, call [`Self::disarm`] to consume the `Arc<SlabBacking>` and release
/// `pending_cpt`. If dropped while still armed (on initializer error, CPT failure, or panic
/// unwind), automatically releases `pending_cpt` and returns the span to the slab's coalescing
/// free list (trap-scrubbing is already performed inside `SlabBacking::write_*_init`).
struct ReservedPooledSpan {
    slab: Option<Arc<SlabBacking>>,
    base_offset: usize,
    total_aligned: usize,
    pending_cpt_count: usize,
}

impl ReservedPooledSpan {
    fn new(
        slab: Arc<SlabBacking>,
        base_offset: usize,
        total_aligned: usize,
        pending_cpt_count: usize,
    ) -> Self {
        Self { slab: Some(slab), base_offset, total_aligned, pending_cpt_count }
    }

    #[inline]
    fn slab(&self) -> Result<&SlabBacking, AllocError> {
        self.slab.as_deref().ok_or(AllocError::Unsupported("reserved pooled span missing slab"))
    }

    fn disarm(mut self) -> Result<Arc<SlabBacking>, AllocError> {
        let slab = self
            .slab
            .take()
            .ok_or(AllocError::Unsupported("reserved pooled span already disarmed"))?;
        slab.pending_cpt.fetch_sub(self.pending_cpt_count, Ordering::AcqRel);
        Ok(slab)
    }
}

impl Drop for ReservedPooledSpan {
    fn drop(&mut self) {
        if let Some(slab) = self.slab.take() {
            slab.pending_cpt.fetch_sub(self.pending_cpt_count, Ordering::AcqRel);
            slab.insert_coalesced_free_range(self.base_offset, self.total_aligned);
        }
    }
}

/// Thread-safe sub-page pooling allocator (`64 KiB` slabs, `64`-byte slot alignment) for
/// executable JIT machine code, usable either globally ([`JitPageArena::global`]) or per VM
/// isolate ([`JitPageArena::new`], [`JitPageArena::with_max_bytes`]).
#[derive(Debug)]
pub struct JitPageArena {
    state: Mutex<ArenaState>,
    max_bytes: usize,
    budget: Arc<ArenaBudgetTracker>,
    va_window: Option<Arc<VaWindow>>,
    patch_mode: crate::chaining::WxPatchMode,
}

static GLOBAL_ARENA: OnceLock<JitPageArena> = OnceLock::new();

impl Default for JitPageArena {
    fn default() -> Self {
        Self::new()
    }
}

impl JitPageArena {
    /// Creates a new empty [`JitPageArena`] with no upper slab byte cap.
    #[must_use]
    pub fn new() -> Self {
        Self::with_max_bytes(usize::MAX)
    }

    /// Creates a new isolated [`JitPageArena`] capping simultaneously live slab memory to
    /// `max_bytes` (failing closed with [`AllocError::BudgetExceeded`] when exceeded).
    #[must_use]
    pub fn with_max_bytes(max_bytes: usize) -> Self {
        Self::with_max_bytes_and_mode(max_bytes, crate::chaining::WxPatchMode::StrictSeal)
    }

    /// Returns the process-wide global [`JitPageArena`].
    #[must_use]
    pub fn global() -> &'static Self {
        GLOBAL_ARENA.get_or_init(|| Self {
            state: Mutex::new(ArenaState::new()),
            max_bytes: usize::MAX,
            budget: Arc::new(ArenaBudgetTracker::new_global()),
            va_window: None,
            patch_mode: crate::chaining::WxPatchMode::StrictSeal,
        })
    }

    #[inline]
    pub(super) fn pooled_slab_capacity(&self) -> usize {
        self.va_window
            .as_ref()
            .map_or_else(|| SLAB_SIZE.max(ffi::page_size()), |w| w.info().slab_capacity)
    }

    /// Returns the total number of OS slabs allocated by this arena so far.
    #[must_use]
    pub fn total_slab_allocations(&self) -> usize {
        self.state.lock().total_slab_allocations
    }

    /// Returns a snapshot of cumulative and currently live slab counts and mapped bytes.
    #[must_use]
    pub fn stats(&self) -> ArenaStats {
        ArenaStats {
            total_slab_allocations: self.state.lock().total_slab_allocations,
            live_slabs: self.budget.live_slabs.load(Ordering::Relaxed),
            live_slab_bytes: self.budget.live_bytes.load(Ordering::Relaxed),
            max_bytes: self.max_bytes,
        }
    }

    /// Releases the arena's handles to its active hot/cold slabs so unused isolate memory returns
    /// to the OS as soon as all issued [`ExecutableSlabSlot`]s drop.
    pub fn release_unused_slabs(&self) {
        let (cold, hot) = {
            let mut st = self.state.lock();
            let st = &mut *st;
            let cold = st.cold.retire_into(&mut st.retired_slabs);
            let hot = st.hot.retire_into(&mut st.retired_slabs);
            st.retired_slabs.retain(|w| w.strong_count() > 0);
            (cold, hot)
        };
        if self.budget.auto_release_retired_rw_ptes.load(Ordering::Acquire) {
            for slab in [cold, hot].into_iter().flatten() {
                slab.mark_cursor_sealed();
                slab.release_rw_staging_ptes();
            }
        } else {
            drop((cold, hot));
        }
        self.budget.drain_free_pool();
    }

    fn alloc_oversized_slab(
        &self,
        aligned_len: usize,
    ) -> Result<(Arc<SlabBacking>, usize), AllocError> {
        if self.va_window.is_some() {
            return Err(AllocError::Unsupported(
                "oversized slot exceeds contiguous VA window slab capacity",
            ));
        }
        let page = ffi::page_size();
        let large_cap = checked_align_up(aligned_len, page)
            .ok_or(AllocError::Unsupported("slab page alignment overflow"))?;
        let mut st = self.state.lock();
        if ArenaState::check_budget(large_cap, self.max_bytes, &self.budget).is_err() {
            self.budget.drain_free_pool();
        }
        ArenaState::check_budget(large_cap, self.max_bytes, &self.budget)?;
        let persistent_rw = matches!(self.patch_mode, crate::chaining::WxPatchMode::PersistentRw);
        let slab = Arc::new(SlabBacking::new_single_slot_tracked(
            large_cap,
            Some(Arc::clone(&self.budget)),
            persistent_rw,
        )?);
        st.total_slab_allocations += 1;
        Ok((slab, large_cap))
    }

    /// Allocates a `64`-byte aligned executable slot and publishes `code` as
    /// [`FunctionKind::JitEntry`].
    ///
    /// # Errors
    /// Returns [`AllocError`] if `code` is empty, budget is exceeded, or OS mapping fails.
    pub fn alloc_exec(&self, code: &[u8]) -> Result<ExecutableSlabSlot, AllocError> {
        self.alloc_exec_typed(code, FunctionKind::JitEntry)
    }

    /// Allocates a `64`-byte aligned executable slot and publishes `code` with an explicit
    /// forward-edge CFI `kind`.
    ///
    /// # Errors
    /// Returns [`AllocError`] if `code` is empty, `kind` is invalid, budget is exceeded, or OS
    /// mapping fails.
    pub fn alloc_exec_typed(
        &self,
        code: &[u8],
        kind: FunctionKind,
    ) -> Result<ExecutableSlabSlot, AllocError> {
        self.alloc_exec_with(code.len(), kind, |dst, _| dst.copy_from_slice(code))
    }

    /// Reserves a `len`-byte executable slot with `kind` and invokes infallible
    /// `init(rw_buf, rx_ptr)` before sealing W^X and flushing instruction caches.
    ///
    /// # Errors
    /// Returns [`AllocError`] if `len == 0`, `kind` is invalid, budget is exceeded, or OS mapping
    /// fails.
    pub fn alloc_exec_with<F>(
        &self,
        len: usize,
        kind: FunctionKind,
        init: F,
    ) -> Result<ExecutableSlabSlot, AllocError>
    where
        F: FnOnce(&mut [u8], *const u8),
    {
        match self.try_alloc_exec_with::<Infallible, _>(len, kind, |dst, rx| {
            init(dst, rx);
            Ok(())
        }) {
            Ok(slot) => Ok(slot),
            Err(InitError::Alloc(e)) => Err(e),
            Err(InitError::Init(never)) => match never {},
        }
    }

    /// Reserves a `len`-byte executable slot with `kind` and runs fallible `init(rw_buf, rx_ptr)`
    /// to emit machine code and apply relocations in place before W^X seal.
    ///
    /// # Errors
    /// Returns [`InitError::Alloc`] on allocator/budget failure or [`InitError::Init`] if `init`
    /// fails (after scrubbing and reclaiming the reserved slot).
    pub fn try_alloc_exec_with<E, F>(
        &self,
        len: usize,
        kind: FunctionKind,
        init: F,
    ) -> Result<ExecutableSlabSlot, InitError<E>>
    where
        F: FnOnce(&mut [u8], *const u8) -> Result<(), E>,
    {
        self.try_alloc_exec_with_class(len, kind, SlabPoolClass::Cold, init)
    }
}

#[cfg(test)]
mod tests;
