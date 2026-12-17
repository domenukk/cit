//! Batched multi-slot W^X slab reservation and cross-function relocation publication (`batch`).

use core::convert::Infallible;
use core::ops::Range;
use core::sync::atomic::Ordering;

use rust_alloc::sync::Arc;
use rust_alloc::vec;
use rust_alloc::vec::Vec;

use super::{
    checked_align_up, slot_alignment, ExecutableSlabSlot, JitPageArena, ReservePolicy,
    ReservedPooledSpan, SlabBacking, SlabPoolClass, SlotLease,
};
use crate::alloc::{AllocError, InitError};
use crate::sandbox::FunctionKind;

/// Requested size and forward-edge CFI [`FunctionKind`] for one function in a batched publication
/// ([`ExecutableSlabSlot::new_batch_with`], [`JitPageArena::try_alloc_exec_batch_with`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchSlotSpec {
    /// Unpadded machine-code byte length (must be `>= 1`).
    pub len: usize,
    /// Forward-edge CFI tag registered for this function (must satisfy [`FunctionKind::is_valid`]).
    pub kind: FunctionKind,
}

impl BatchSlotSpec {
    /// Creates a [`BatchSlotSpec`] of `len` bytes tagged with [`FunctionKind::JitEntry`].
    #[inline]
    #[must_use]
    pub const fn new(len: usize) -> Self {
        Self { len, kind: FunctionKind::JitEntry }
    }

    /// Creates a [`BatchSlotSpec`] of `len` bytes tagged with an explicit `kind`.
    #[inline]
    #[must_use]
    pub const fn typed(len: usize, kind: FunctionKind) -> Self {
        Self { len, kind }
    }
}

/// Pre-reserved executable address layout for one function in a batched slab publication, passed
/// to the emission callback so sibling functions can patch direct PC-relative calls to each other.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchSlotLayout {
    /// Final executable virtual address (`PROT_READ | PROT_EXEC`) of this slot.
    pub rx_ptr: *const u8,
    /// Unpadded machine-code byte length of this slot.
    pub len: usize,
    /// Forward-edge CFI [`FunctionKind`] assigned to this slot.
    pub kind: FunctionKind,
}

impl BatchSlotLayout {
    /// Returns the numeric virtual address of [`Self::rx_ptr`] for relocation arithmetic.
    #[inline]
    #[must_use]
    pub fn addr(&self) -> usize {
        self.rx_ptr.addr()
    }
}

enum ReservedBatchChunk {
    Pooled { span: ReservedPooledSpan, spec_range: Range<usize> },
    Oversized { slab: Arc<SlabBacking>, aligned_len: usize, large_cap: usize, spec_idx: usize },
}

struct ReservedBatch {
    chunks: Vec<ReservedBatchChunk>,
    layouts: Vec<BatchSlotLayout>,
    retired_slabs: Vec<Arc<SlabBacking>>,
}

fn validate_batch_specs(specs: &[BatchSlotSpec]) -> Result<(), AllocError> {
    for spec in specs {
        if spec.len == 0 {
            return Err(AllocError::ZeroLen);
        }
        if !spec.kind.is_valid() {
            return Err(AllocError::Unsupported(
                "cannot allocate batch slab slot with FunctionKind::Invalid",
            ));
        }
    }
    Ok(())
}

impl JitPageArena {
    /// Allocates and publishes `codes` in contiguous slab batches (`FunctionKind::JitEntry`) with
    /// one `mprotect` pair, cache flush, and CPT lock per slab.
    ///
    /// # Errors
    /// Returns [`AllocError`] if any slice in `codes` is empty, budget is exceeded, or OS mapping
    /// fails.
    pub fn alloc_exec_batch(&self, codes: &[&[u8]]) -> Result<Vec<ExecutableSlabSlot>, AllocError> {
        let specs: Vec<BatchSlotSpec> = codes.iter().map(|c| BatchSlotSpec::new(c.len())).collect();
        self.alloc_exec_batch_with(&specs, |idx, dst, _| dst.copy_from_slice(codes[idx]))
    }

    /// Infallible-callback variant of [`JitPageArena::try_alloc_exec_batch_with`].
    ///
    /// # Errors
    /// Returns [`AllocError`] on zero-length specs, invalid `kind`, budget limit, or OS error.
    pub fn alloc_exec_batch_with<F>(
        &self,
        specs: &[BatchSlotSpec],
        init: F,
    ) -> Result<Vec<ExecutableSlabSlot>, AllocError>
    where
        F: FnMut(usize, &mut [u8], &[BatchSlotLayout]),
    {
        self.alloc_exec_batch_with_class(specs, SlabPoolClass::Cold, init)
    }

    /// Infallible-callback variant of [`JitPageArena::try_alloc_exec_batch_with_class`] selecting a
    /// [`SlabPoolClass`] (`Hot` vs `Cold`).
    ///
    /// # Errors
    /// Returns [`AllocError`] on zero-length specs, invalid `kind`, budget limit, or OS error.
    pub fn alloc_exec_batch_with_class<F>(
        &self,
        specs: &[BatchSlotSpec],
        class: SlabPoolClass,
        mut init: F,
    ) -> Result<Vec<ExecutableSlabSlot>, AllocError>
    where
        F: FnMut(usize, &mut [u8], &[BatchSlotLayout]),
    {
        match self.try_alloc_exec_batch_with_class::<Infallible, _>(
            specs,
            class,
            |idx, dst, layout| {
                init(idx, dst, layout);
                Ok(())
            },
        ) {
            Ok(slots) => Ok(slots),
            Err(InitError::Alloc(e)) => Err(e),
            Err(InitError::Init(never)) => match never {},
        }
    }

    fn reserve_batch_chunks(
        &self,
        specs: &[BatchSlotSpec],
        std_slab_cap: usize,
        class: SlabPoolClass,
    ) -> Result<ReservedBatch, AllocError> {
        self.budget.observe_caller_thread();
        let slot_align = slot_alignment();
        let mut batch = ReservedBatch {
            chunks: Vec::new(),
            layouts: Vec::with_capacity(specs.len()),
            retired_slabs: Vec::new(),
        };
        let mut chunk_start = 0usize;
        let mut chunk_bytes = 0usize;

        let flush_pooled = |batch: &mut ReservedBatch,
                            range: Range<usize>,
                            bytes: usize|
         -> Result<(), AllocError> {
            let policy = ReservePolicy {
                std_slab_cap,
                max_bytes: self.max_bytes,
                budget: &self.budget,
                va_window: self.va_window.as_ref(),
                persistent_rw: matches!(
                    self.patch_mode,
                    crate::chaining::WxPatchMode::PersistentRw
                ),
                class,
            };
            let reserved =
                self.state.lock().reserve_contiguous_span(bytes, range.len(), &policy)?;
            if let Some(prev) = reserved.retired {
                batch.retired_slabs.push(prev);
            }
            let mut cursor = reserved.offset;
            for spec in &specs[range.clone()] {
                batch.layouts.push(BatchSlotLayout {
                    rx_ptr: reserved.slab.rx_addr_at(cursor),
                    len: spec.len,
                    kind: spec.kind,
                });
                let aligned = checked_align_up(spec.len, slot_align)
                    .ok_or(AllocError::Unsupported("slab slot length overflow"))?;
                cursor += aligned;
            }
            batch.chunks.push(ReservedBatchChunk::Pooled {
                span: ReservedPooledSpan::new(reserved.slab, reserved.offset, bytes, range.len()),
                spec_range: range,
            });
            Ok(())
        };

        for (idx, spec) in specs.iter().enumerate() {
            let aligned = checked_align_up(spec.len, slot_align)
                .ok_or(AllocError::Unsupported("slab slot length overflow"))?;
            if aligned > std_slab_cap {
                if chunk_start < idx {
                    flush_pooled(&mut batch, chunk_start..idx, chunk_bytes)?;
                }
                let (slab, large_cap) = self.alloc_oversized_slab(aligned)?;
                batch.layouts.push(BatchSlotLayout {
                    rx_ptr: slab.rx_addr_at(0),
                    len: spec.len,
                    kind: spec.kind,
                });
                batch.chunks.push(ReservedBatchChunk::Oversized {
                    slab,
                    aligned_len: aligned,
                    large_cap,
                    spec_idx: idx,
                });
                chunk_start = idx + 1;
                chunk_bytes = 0;
            } else if chunk_bytes + aligned > std_slab_cap {
                flush_pooled(&mut batch, chunk_start..idx, chunk_bytes)?;
                chunk_start = idx;
                chunk_bytes = aligned;
            } else {
                chunk_bytes += aligned;
            }
        }
        if chunk_start < specs.len() {
            flush_pooled(&mut batch, chunk_start..specs.len(), chunk_bytes)?;
        }
        Ok(batch)
    }

    /// Reserves all functions in `specs` up front and runs `init(idx, rw_buf, &all_layouts)` so
    /// every function in a compiled module can patch direct PC-relative calls and jump tables to
    /// any sibling function before W^X sealing and cache maintenance.
    ///
    /// # Errors
    /// Returns [`InitError::Alloc`] on allocator/budget failure or [`InitError::Init`] if `init`
    /// fails (revoking and trap-scrubbing all reserved slots in the batch).
    pub fn try_alloc_exec_batch_with<E, F>(
        &self,
        specs: &[BatchSlotSpec],
        init: F,
    ) -> Result<Vec<ExecutableSlabSlot>, InitError<E>>
    where
        F: FnMut(usize, &mut [u8], &[BatchSlotLayout]) -> Result<(), E>,
    {
        self.try_alloc_exec_batch_with_class(specs, SlabPoolClass::Cold, init)
    }

    /// Variant of [`Self::try_alloc_exec_batch_with`] allocating all pooled chunks inside the
    /// selected [`SlabPoolClass`] (`Hot` vs `Cold`).
    ///
    /// # Errors
    /// Returns [`InitError::Alloc`] on allocator/budget failure or [`InitError::Init`] if `init`
    /// fails (revoking and trap-scrubbing all reserved slots in the batch).
    pub fn try_alloc_exec_batch_with_class<E, F>(
        &self,
        specs: &[BatchSlotSpec],
        class: SlabPoolClass,
        mut init: F,
    ) -> Result<Vec<ExecutableSlabSlot>, InitError<E>>
    where
        F: FnMut(usize, &mut [u8], &[BatchSlotLayout]) -> Result<(), E>,
    {
        if specs.is_empty() {
            return Ok(Vec::new());
        }
        validate_batch_specs(specs).map_err(InitError::Alloc)?;
        if specs.len() == 1 {
            let s = specs[0];
            let slot = self.try_alloc_exec_with_class(s.len, s.kind, class, |dst, rx| {
                let single = [BatchSlotLayout { rx_ptr: rx, len: s.len, kind: s.kind }];
                init(0, dst, &single)
            })?;
            return Ok(vec![slot]);
        }
        let std_slab_cap = self.pooled_slab_capacity();
        let ReservedBatch { chunks, layouts, retired_slabs } =
            self.reserve_batch_chunks(specs, std_slab_cap, class)?;
        let auto_release = self.budget.auto_release_retired_rw_ptes.load(Ordering::Acquire);
        let mut out = Vec::with_capacity(specs.len());
        let mut iter = chunks.into_iter();
        for chunk in iter.by_ref() {
            let chunk_res = Self::publish_batch_chunk(
                chunk,
                specs,
                &layouts,
                auto_release,
                &mut init,
                &mut out,
            );
            if let Err(err) = chunk_res {
                drop(iter);
                drop(retired_slabs);
                ExecutableSlabSlot::drop_batch(out);
                return Err(err);
            }
        }
        // Release RW PTEs on retired slabs only after every batch chunk has finished `init`.
        for slab in retired_slabs {
            slab.mark_cursor_sealed();
            slab.release_rw_staging_ptes();
        }
        Ok(out)
    }

    fn publish_batch_chunk<E, F>(
        chunk: ReservedBatchChunk,
        specs: &[BatchSlotSpec],
        layouts: &[BatchSlotLayout],
        auto_release_rw_ptes: bool,
        init: &mut F,
        out: &mut Vec<ExecutableSlabSlot>,
    ) -> Result<(), InitError<E>>
    where
        F: FnMut(usize, &mut [u8], &[BatchSlotLayout]) -> Result<(), E>,
    {
        match chunk {
            ReservedBatchChunk::Pooled { span, spec_range } => {
                let sub = &specs[spec_range.clone()];
                let first_idx = spec_range.start;
                let written = span.slab().map_err(InitError::Alloc)?.write_batch_init(
                    span.base_offset,
                    span.total_aligned,
                    sub,
                    layouts,
                    first_idx,
                    init,
                )?;
                let slab = span.disarm().map_err(InitError::Alloc)?;
                let cap = slab.capacity;
                for ((entry, handle, slot_offset, aligned_len), spec) in
                    written.into_iter().zip(sub.iter())
                {
                    out.push(ExecutableSlabSlot {
                        lease: Arc::new(SlotLease {
                            entry,
                            handle,
                            slot_offset,
                            len: spec.len,
                            aligned_len,
                            capacity: cap,
                            reclaim_on_drop: true,
                            slab: Arc::clone(&slab),
                        }),
                    });
                }
                Ok(())
            }
            ReservedBatchChunk::Oversized { slab, aligned_len, large_cap, spec_idx } => {
                let spec = specs[spec_idx];
                let (entry, handle) =
                    slab.write_single_init(0, spec.len, aligned_len, spec.kind, |dst, _| {
                        init(spec_idx, dst, layouts)
                    })?;
                if auto_release_rw_ptes {
                    slab.mark_cursor_sealed();
                    slab.release_rw_staging_ptes();
                }
                out.push(ExecutableSlabSlot {
                    lease: Arc::new(SlotLease {
                        entry,
                        handle,
                        slot_offset: 0,
                        len: spec.len,
                        aligned_len,
                        capacity: large_cap,
                        reclaim_on_drop: false,
                        slab,
                    }),
                });
                Ok(())
            }
        }
    }
}
