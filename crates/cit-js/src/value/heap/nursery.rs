//! Thread-local Eden bump-pointer nursery allocator (`value::heap::nursery`).

use super::*;

/// Layout-fixed state for thread-local bump-pointer nursery allocation.
///
/// At offset 0 is `current` (`u64`), at offset 8 is `remaining` (`u64`). Placing them
/// in a `#[repr(C)]` struct pinned in heap memory allows JIT machine code fast-paths
/// to check capacity and bump `current` in <5 machine instructions (`mov`, `sub`,
/// `jb`, `add`).
#[derive(Debug)]
#[repr(C)]
pub struct NurseryState {
    /// Pointer to next available byte in current nursery chunk (`*mut u8` as `u64`).
    pub current: u64,
    /// Bytes remaining in current nursery chunk (`u64`).
    pub remaining: u64,
    /// Number of fast-path nursery allocations served (`u64`).
    pub fast_alloc_count: u64,
    /// Total bytes allocated via fast-path nursery (`u64`).
    pub fast_alloc_bytes: u64,
}

const _: () = {
    assert!(core::mem::offset_of!(NurseryState, current) == 0);
    assert!(core::mem::offset_of!(NurseryState, remaining) == 8);
    assert!(core::mem::offset_of!(NurseryState, fast_alloc_count) == 16);
    assert!(core::mem::offset_of!(NurseryState, fast_alloc_bytes) == 24);
    assert!(core::mem::size_of::<NurseryState>() == 32);
};

/// Default capacity for thread-local bump nursery (2 MiB).
pub const DEFAULT_NURSERY_CAPACITY: usize = 2 * 1024 * 1024;

/// Maximum inline slot count eligible for the Tier-2 bump-pointer nursery fast path (`256 KiB`).
/// Larger allocations route through `boajit_rt_alloc` so `count * 16` and `u32` header fields
/// never overflow and a single allocation never exhausts the entire Eden chunk.
pub const MAX_FAST_NURSERY_SLOTS: usize = 16_384;

/// Thread-local bump-pointer nursery allocator.
pub struct BumpNursery {
    /// Heap-allocated `NurseryState` stored as a raw pointer (never a `Box` unique reference)
    /// so JIT machine code may update bump fields in place without Rust aliasing UB.
    state_ptr: *mut NurseryState,
    /// Start byte address of chunk buffer.
    chunk_start: u64,
    /// Total capacity of chunk buffer in bytes.
    chunk_capacity: usize,
    /// Raw allocation pointer for layout cleanup on drop.
    raw_ptr: *mut u8,
}

impl BumpNursery {
    /// Creates a new nursery with specified chunk size.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(4096);
        let layout =
            std::alloc::Layout::from_size_align(cap, 16).expect("valid nursery chunk alignment");
        // SAFETY: allocation layout is verified non-zero and aligned to 16.
        let raw_ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!raw_ptr.is_null(), "cit-js: nursery allocation OOM");
        let chunk_start = raw_ptr.expose_provenance() as u64;
        let state_ptr = Box::into_raw(Box::new(NurseryState {
            current: chunk_start,
            remaining: cap as u64,
            fast_alloc_count: 0,
            fast_alloc_bytes: 0,
        }));
        Self { state_ptr, chunk_start, chunk_capacity: cap, raw_ptr }
    }

    /// Stable memory address (`*mut NurseryState`) loaded by JIT generated code.
    #[must_use]
    pub fn state_ptr(&self) -> u64 {
        self.state_ptr.expose_provenance() as u64
    }

    /// Strict-provenance pointer to this nursery's [`NurseryState`].
    #[cfg(test)]
    #[must_use]
    pub(crate) fn state_raw_ptr(&self) -> *const NurseryState {
        self.state_ptr.cast_const()
    }

    #[inline]
    fn read_current(&self) -> u64 {
        // SAFETY: `state_ptr` points to this nursery's live `NurseryState` allocation.
        unsafe { core::ptr::addr_of!((*self.state_ptr).current).read() }
    }

    #[inline]
    fn read_remaining(&self) -> u64 {
        // SAFETY: `state_ptr` points to this nursery's live `NurseryState` allocation.
        unsafe { core::ptr::addr_of!((*self.state_ptr).remaining).read() }
    }

    #[inline]
    fn read_metrics(&self) -> (usize, usize) {
        // SAFETY: `state_ptr` points to this nursery's live `NurseryState` allocation.
        unsafe {
            let count = core::ptr::addr_of!((*self.state_ptr).fast_alloc_count).read();
            let bytes = core::ptr::addr_of!((*self.state_ptr).fast_alloc_bytes).read();
            (count as usize, bytes as usize)
        }
    }

    #[inline]
    fn advance_bump(&self, total_size: u64) -> Option<u64> {
        let remaining = self.read_remaining();
        if remaining < total_size {
            return None;
        }
        let cur = self.read_current();
        // SAFETY: `state_ptr` points to this thread's live `NurseryState` allocation;
        // raw field writes avoid forming a unique `&mut NurseryState` reference.
        unsafe {
            core::ptr::addr_of_mut!((*self.state_ptr).remaining).write(remaining - total_size);
            core::ptr::addr_of_mut!((*self.state_ptr).current).write(cur + total_size);
            let prev_count = core::ptr::addr_of!((*self.state_ptr).fast_alloc_count).read();
            let prev_bytes = core::ptr::addr_of!((*self.state_ptr).fast_alloc_bytes).read();
            core::ptr::addr_of_mut!((*self.state_ptr).fast_alloc_count).write(prev_count + 1);
            core::ptr::addr_of_mut!((*self.state_ptr).fast_alloc_bytes)
                .write(prev_bytes + total_size);
        }
        Some(cur)
    }

    /// Software fast-path allocation from nursery. Returns `Some(ObjHeader*)` if capacity exists.
    pub fn try_alloc(&mut self, count: usize, shape_id: u32) -> Option<*mut ObjHeader> {
        let count_u32 = u32::try_from(count).ok()?;
        let header_size = core::mem::size_of::<ObjHeader>(); // 24
        let slots_size = count.checked_mul(core::mem::size_of::<JitValue>())?; // count * 16
        let total_size = header_size.checked_add(slots_size)?;
        let cur = self.advance_bump(total_size as u64)?;
        let ptr = self.raw_ptr.with_addr(cur as usize).cast::<ObjHeader>();

        // SAFETY: `ptr` is an 8-byte aligned span inside the live nursery chunk with `count` slots.
        unsafe {
            let slots_base = ptr.byte_add(header_size).cast::<JitValue>();
            (*ptr).shape_id = shape_id;
            (*ptr).gc_mark = 0;
            (*ptr).len = count_u32;
            (*ptr).cap = count_u32;
            (*ptr).slots = slots_base.expose_provenance() as u64;
            for i in 0..count {
                *slots_base.add(i) = JitValue::undefined();
            }
        }
        Some(ptr)
    }

    /// Resets the bump pointer to chunk start in O(1) time.
    pub fn reset(&mut self) {
        if self.read_current() != self.chunk_start {
            // SAFETY: `state_ptr` points to this thread's live `NurseryState` allocation.
            unsafe {
                core::ptr::addr_of_mut!((*self.state_ptr).current).write(self.chunk_start);
                core::ptr::addr_of_mut!((*self.state_ptr).remaining)
                    .write(self.chunk_capacity as u64);
            }
        }
    }

    /// Checks whether `addr` points to an 8-byte-aligned live `ObjHeader` inside `[chunk_start, current)`.
    #[must_use]
    pub fn contains_live_header(&self, addr: u64) -> bool {
        if addr < self.chunk_start || (addr & 7) != 0 {
            return false;
        }
        let chunk_end = self.chunk_start.saturating_add(self.chunk_capacity as u64);
        let live_end = self.read_current().min(chunk_end);
        addr.checked_add(core::mem::size_of::<ObjHeader>() as u64)
            .is_some_and(|hdr_end| hdr_end <= live_end)
    }

    /// Checks whether `[start_addr, start_addr + byte_len)` lies within the live allocated Eden span.
    #[must_use]
    pub(super) fn contains_live_byte_span(&self, start_addr: u64, byte_len: usize) -> bool {
        if start_addr < self.chunk_start {
            return false;
        }
        let chunk_end = self.chunk_start.saturating_add(self.chunk_capacity as u64);
        let live_end = self.read_current().min(chunk_end);
        start_addr.checked_add(byte_len as u64).is_some_and(|end| end <= live_end)
    }

    /// Checks whether `addr` falls anywhere inside this nursery's backing chunk (live or reset).
    #[must_use]
    pub(super) fn contains_chunk_addr(&self, addr: u64) -> bool {
        addr >= self.chunk_start
            && addr < self.chunk_start.saturating_add(self.chunk_capacity as u64)
    }

    /// Resolves `addr` into a strict-provenance `*mut ObjHeader` iff it is a live nursery header.
    #[must_use]
    pub(crate) fn resolve_live_header(&self, addr: u64) -> Option<*mut ObjHeader> {
        self.contains_live_header(addr)
            .then(|| self.raw_ptr.with_addr(addr as usize).cast::<ObjHeader>())
    }

    /// Checks if a pointer resides within this thread nursery's live allocated region and is 8-byte aligned.
    #[must_use]
    pub fn contains(&self, ptr: *const ObjHeader) -> bool {
        self.contains_live_header(ptr.addr() as u64)
    }
}

impl Drop for BumpNursery {
    fn drop(&mut self) {
        // SAFETY: `state_ptr` was allocated via `Box::into_raw` in `BumpNursery::new`
        // and is uniquely owned by this `BumpNursery` upon drop.
        unsafe {
            drop(Box::from_raw(self.state_ptr));
        }
        let layout = std::alloc::Layout::from_size_align(self.chunk_capacity, 16)
            .expect("valid nursery chunk alignment");
        // SAFETY: `raw_ptr` was allocated with this exact layout in `BumpNursery::new`.
        unsafe {
            std::alloc::dealloc(self.raw_ptr, layout);
        }
    }
}

/// High-level bump-pointer nursery allocator for short-lived temporary objects and scope records.
pub struct Eden {
    nursery: BumpNursery,
}

impl Eden {
    /// Creates a new `Eden` nursery with specified capacity in bytes.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        Self { nursery: BumpNursery::new(capacity) }
    }

    /// Stable memory address (`*const NurseryState`) loaded by JIT generated code.
    #[must_use]
    pub fn state_ptr(&self) -> u64 {
        self.nursery.state_ptr()
    }

    /// Strict-provenance pointer to this Eden nursery's [`NurseryState`].
    #[cfg(test)]
    #[must_use]
    pub(crate) fn state_raw_ptr(&self) -> *const NurseryState {
        self.nursery.state_raw_ptr()
    }

    /// Fast bump allocation for standard heap objects/arrays.
    pub fn try_alloc(&mut self, count: usize, shape_id: u32) -> Option<*mut ObjHeader> {
        self.nursery.try_alloc(count, shape_id)
    }

    /// Fast bump allocation for a [`ContextRecord`] and its initialized `JitValue` slots.
    pub fn try_alloc_context(
        &mut self,
        parent: *mut ContextRecord,
        slot_count: usize,
    ) -> Option<*mut ContextRecord> {
        let slot_count_u32 = u32::try_from(slot_count).ok()?;
        let record_size = core::mem::size_of::<ContextRecord>();
        let slots_size = slot_count.checked_mul(core::mem::size_of::<JitValue>())?;
        let total_size = record_size.checked_add(slots_size)?;
        let cur = self.nursery.advance_bump(total_size as u64)?;
        let ptr = self.nursery.raw_ptr.with_addr(cur as usize).cast::<ContextRecord>();

        // SAFETY: `ptr` is an 8-byte aligned span inside the live nursery chunk.
        unsafe {
            let slots_base = ptr.byte_add(record_size).cast::<JitValue>();
            (*ptr).header.shape_id = CONTEXT_SHAPE_ID;
            (*ptr).header.gc_mark = 0;
            (*ptr).header.len = slot_count_u32;
            (*ptr).header.cap = slot_count_u32;
            (*ptr).header.slots = slots_base.expose_provenance() as u64;
            (*ptr).parent_context = parent;
            (*ptr).slot_count = slot_count_u32;
            (*ptr)._pad = 0;

            for i in 0..slot_count {
                *slots_base.add(i) = JitValue::undefined();
            }
        }
        Some(ptr)
    }

    /// Checks if a pointer resides within this thread nursery's live allocated region.
    #[must_use]
    pub fn contains(&self, ptr: *const ObjHeader) -> bool {
        self.nursery.contains(ptr)
    }

    /// Resets the bump pointer to chunk start in O(1) time.
    pub fn reset(&mut self) {
        self.nursery.reset();
    }
}

thread_local! {
    static THREAD_EDEN: RefCell<Eden> = RefCell::new(Eden::new(DEFAULT_NURSERY_CAPACITY));
}

/// Returns the stable memory address of current thread's [`NurseryState`].
#[must_use]
pub fn thread_eden_state_ptr() -> u64 {
    THREAD_EDEN.with(|e| e.borrow().state_ptr())
}

/// Software fast-path alloc for standard objects from thread-local Eden nursery.
#[must_use]
pub fn thread_eden_alloc(count: usize, shape_id: u32) -> Option<*mut ObjHeader> {
    THREAD_EDEN.with(|e| e.borrow_mut().try_alloc(count, shape_id))
}

/// Software fast-path alloc for `ContextRecord` from thread-local Eden nursery.
#[must_use]
pub fn thread_eden_alloc_context(
    parent: *mut ContextRecord,
    slot_count: usize,
) -> Option<*mut ContextRecord> {
    THREAD_EDEN.with(|e| e.borrow_mut().try_alloc_context(parent, slot_count))
}

/// Resets the current thread's Eden nursery, deferring cleanly if a `GcPinGuard` is active.
pub fn thread_eden_reset() {
    if gc_is_pinned() {
        gc_mark_deferred_collect();
        return;
    }
    THREAD_EDEN.with(|e| e.borrow_mut().reset());
}

/// Returns true iff `ptr` points to an 8-byte-aligned live `ObjHeader` inside the current thread's Eden nursery.
#[must_use]
pub fn is_eden_ptr(ptr: *const ObjHeader) -> bool {
    THREAD_EDEN.with(|e| e.borrow().contains(ptr))
}

/// Resolves `addr` into a strict-provenance `*mut ObjHeader` inside the current thread's Eden nursery.
#[must_use]
pub(crate) fn resolve_eden_live_ptr(addr: u64) -> Option<*mut ObjHeader> {
    if addr == 0 || (addr & 7) != 0 {
        return None;
    }
    THREAD_EDEN.with(|e| e.borrow().nursery.resolve_live_header(addr))
}

/// Returns true iff `[start_addr, start_addr + byte_len)` lies inside the current thread's live Eden region.
#[must_use]
pub(in crate::value) fn is_eden_live_byte_span(start_addr: u64, byte_len: usize) -> bool {
    THREAD_EDEN.with(|e| e.borrow().nursery.contains_live_byte_span(start_addr, byte_len))
}

/// Returns true iff `ptr` lies anywhere inside the current thread's Eden chunk (live or reset).
#[must_use]
pub(super) fn is_eden_chunk_ptr(ptr: *const ObjHeader) -> bool {
    THREAD_EDEN.with(|e| e.borrow().nursery.contains_chunk_addr(ptr.addr() as u64))
}

/// Returns nursery fast allocation metrics `(fast_alloc_count, fast_alloc_bytes)`.
#[must_use]
pub fn thread_eden_metrics() -> (usize, usize) {
    THREAD_EDEN.with(|e| e.borrow().nursery.read_metrics())
}

#[must_use]
pub fn thread_nursery_state_ptr() -> u64 {
    thread_eden_state_ptr()
}

#[must_use]
pub fn thread_nursery_alloc(count: usize, shape_id: u32) -> Option<*mut ObjHeader> {
    thread_eden_alloc(count, shape_id)
}

pub fn thread_nursery_reset() {
    thread_eden_reset();
}

#[must_use]
pub fn is_nursery_ptr(ptr: *const ObjHeader) -> bool {
    is_eden_ptr(ptr)
}

#[must_use]
pub fn thread_nursery_metrics() -> (usize, usize) {
    thread_eden_metrics()
}

/// Estimates the heap footprint (in bytes) of a live `GC_HEAP`-tracked [`ObjHeader`].
///
/// # Safety
/// `ptr` must point to a live, initialized [`ObjHeader`] registered in `GC_HEAP`.
#[inline]
pub(super) unsafe fn gc_object_byte_size(ptr: *const ObjHeader) -> usize {
    // SAFETY: Caller guarantees `ptr` points to a live initialized `ObjHeader`.
    let (shape_id, cap) = unsafe { ((*ptr).shape_id, (*ptr).cap as usize) };
    if let Some(kind) = TypedArrayKind::from_shape_id(shape_id) {
        core::mem::size_of::<ObjHeader>()
            .saturating_add(cap.saturating_mul(kind.elem_size_u8() as usize))
    } else {
        core::mem::size_of::<ObjHeader>()
            .saturating_add(cap.saturating_mul(core::mem::size_of::<JitValue>()))
    }
}

/// Records `ptr` as a live object on the thread-local GC heap.
pub(in crate::value) fn gc_register(ptr: *mut ObjHeader) {
    let inserted = GC_HEAP.with(|heap| heap.borrow_mut().insert(ptr));
    if inserted {
        // SAFETY: `ptr` was just allocated and initialized by its constructor before registration.
        let bytes = unsafe { gc_object_byte_size(ptr) };
        GC_HEAP_LIVE_BYTES.with(|b| b.set(b.get().saturating_add(bytes)));
    }
    GC_HEAP_NON_EMPTY.with(|f| f.set(true));
}

/// Removes `ptr` from the thread-local GC heap, returning whether it was present.
/// A `false` return means the pointer was already reclaimed — the guard that makes
/// freeing idempotent.
pub(super) fn gc_unregister(ptr: *mut ObjHeader) -> bool {
    let removed = GC_HEAP.with(|heap| {
        let mut h = heap.borrow_mut();
        let removed = h.remove(&ptr);
        GC_HEAP_NON_EMPTY.with(|f| f.set(!h.is_empty()));
        removed
    });
    if removed {
        // SAFETY: `ptr` was just removed from `GC_HEAP` and has not yet been freed.
        let bytes = unsafe { gc_object_byte_size(ptr) };
        GC_HEAP_LIVE_BYTES.with(|b| b.set(b.get().saturating_sub(bytes)));
    }
    removed
}

/// Number of live objects currently tracked on the thread-local GC heap. Read by
/// the allocation-budget OOM valve in [`boajit_rt_alloc`].
pub(super) fn gc_live_count() -> usize {
    GC_HEAP.with(|heap| heap.borrow().len())
}

/// Cumulative live heap bytes currently tracked on the thread-local GC heap.
pub(super) fn gc_live_bytes() -> usize {
    GC_HEAP_LIVE_BYTES.with(std::cell::Cell::get)
}
