//! Element-aligned raw byte buffer owned by GC-prefixed `TypedArray` heap objects.
//!
//! Uses `NonNull<u8>` + `std::alloc::alloc_zeroed` with alignment `>= kind.elem_size()` so
//! moving the descriptor into [`super::HeapObjectPrefix`] never retags a `Box<[u8]>` as `Unique`
//! and invalidates `ObjHeader.slots` under Stacked Borrows.

use std::alloc::Layout;

#[derive(Debug)]
pub(super) struct AlignedRawBuffer {
    ptr: core::ptr::NonNull<u8>,
    len: usize,
    align: usize,
}

// SAFETY: `AlignedRawBuffer` exclusively owns its heap allocation until GC drops `HeapObjectPrefix`.
unsafe impl Send for AlignedRawBuffer {}
// SAFETY: Shared read-only slices are safe to share across threads when not mutated.
unsafe impl Sync for AlignedRawBuffer {}

impl AlignedRawBuffer {
    pub(super) fn try_alloc_zeroed(byte_len: usize, align: usize) -> Option<Self> {
        let eff_align = align.max(1);
        let alloc_bytes = byte_len.max(eff_align.max(8));
        let layout = Layout::from_size_align(alloc_bytes, eff_align).ok()?;
        // SAFETY: `layout.size() >= 8` and `eff_align` is a power of two (`1, 2, 4, or 8`).
        let raw = unsafe { std::alloc::alloc_zeroed(layout) };
        let ptr = core::ptr::NonNull::new(raw)?;
        Some(Self { ptr, len: byte_len, align: eff_align })
    }

    #[inline]
    pub(super) fn as_mut_ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    #[inline]
    pub(super) fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr` points to `max(len, 1)` initialized bytes owned for `&self`.
        unsafe { core::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    #[inline]
    pub(super) fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `ptr` points to `max(len, 1)` initialized bytes exclusively owned for `&mut self`.
        unsafe { core::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for AlignedRawBuffer {
    fn drop(&mut self) {
        let alloc_bytes = self.len.max(self.align.max(8));
        if let Ok(layout) = Layout::from_size_align(alloc_bytes, self.align) {
            // SAFETY: `ptr` was allocated via `std::alloc::alloc_zeroed` with identical `layout`.
            unsafe { std::alloc::dealloc(self.ptr.as_ptr(), layout) };
        }
    }
}
