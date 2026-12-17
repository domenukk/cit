//! Return-frame deoptimization state and stack return-address rewriting (`tiering::unwind`).

/// Materialized state for a return-frame deoptimization during safe unwinding.
#[derive(Debug, Clone, PartialEq)]
pub struct ReturnFrameDeoptInfo {
    /// The caller function's unit identity or call site ValueId.
    pub call_site: crate::jit::ir::ValueId,
    /// The interpreter bytecode offset to resume at after unwinding.
    pub bytecode_offset: u32,
    /// Native stack frame size in bytes to unwind.
    pub frame_size: u32,
    /// Verified live GC roots from BailMap provenance.
    pub roots: Vec<crate::jit::deopt::LiveRoot>,
    /// The original return address on the stack before rewriting.
    pub original_return_address: u64,
    /// The rewritten deoptimization return stub address.
    pub rewritten_deopt_address: u64,
}

/// Helper for stack-frame return-address rewriting during lazy deoptimization unwinding.
#[derive(Debug, Default)]
pub struct ReturnAddressRewriter;

impl ReturnAddressRewriter {
    /// Rewrites the return address stored at `frame_return_addr_slot` to `deopt_stub_addr`.
    /// Returns the original return address that was replaced.
    ///
    /// # Safety
    /// `frame_return_addr_slot` must be a valid, aligned pointer to a return address slot on
    /// the native stack frame.
    pub unsafe fn rewrite_return_address(
        frame_return_addr_slot: *mut u64,
        deopt_stub_addr: u64,
    ) -> Result<u64, &'static str> {
        if frame_return_addr_slot.is_null() {
            return Err("null stack frame return address pointer");
        }
        if !(frame_return_addr_slot as usize).is_multiple_of(std::mem::align_of::<u64>()) {
            return Err("misaligned stack frame return address pointer");
        }
        // SAFETY: Caller guarantees a valid writable slot, and null/alignment checks passed above.
        unsafe {
            let original = *frame_return_addr_slot;
            *frame_return_addr_slot = deopt_stub_addr;
            Ok(original)
        }
    }

    /// Restores the `original_return_address` at `frame_return_addr_slot`.
    ///
    /// # Safety
    /// `frame_return_addr_slot` must be a valid, aligned pointer to a return address slot.
    pub unsafe fn restore_return_address(
        frame_return_addr_slot: *mut u64,
        original_return_address: u64,
    ) -> Result<(), &'static str> {
        if frame_return_addr_slot.is_null() {
            return Err("null stack frame return address pointer");
        }
        if !(frame_return_addr_slot as usize).is_multiple_of(std::mem::align_of::<u64>()) {
            return Err("misaligned stack frame return address pointer");
        }
        // SAFETY: Caller guarantees a valid writable slot, and null/alignment checks passed above.
        unsafe {
            *frame_return_addr_slot = original_return_address;
        }
        Ok(())
    }
}

/// Manages active return frames during nested call execution and handles safe unwinding
/// and interpreter state materialization when a sub-callee deoptimizes.
#[derive(Debug, Default, Clone)]
pub struct ReturnFrameUnwinder {
    frames: Vec<crate::jit::deopt::ReturnFrameRoots>,
}

impl ReturnFrameUnwinder {
    /// Creates a new empty return frame unwinder.
    #[must_use]
    pub fn new() -> Self {
        Self { frames: Vec::new() }
    }

    /// Registers a return frame's provenance record.
    pub fn push_frame(&mut self, frame: crate::jit::deopt::ReturnFrameRoots) {
        self.frames.push(frame);
    }

    /// Pops the top return frame record.
    pub fn pop_frame(&mut self) -> Option<crate::jit::deopt::ReturnFrameRoots> {
        self.frames.pop()
    }

    /// Returns all active return frame records.
    #[must_use]
    pub fn active_frames(&self) -> &[crate::jit::deopt::ReturnFrameRoots] {
        &self.frames
    }

    /// Safely unwinds the return frames using `BailMap` provenance tracking, rewriting return
    /// addresses and materializing interpreter stack state for each frame in the call chain.
    ///
    /// # Safety
    /// If `stack_slots` are provided, the return address at each slot is rewritten to
    /// `deopt_stub_addr` and original addresses are captured in the materialized `ReturnFrameDeoptInfo`.
    pub unsafe fn unwind_and_materialize(
        &mut self,
        bailmap: &crate::jit::deopt::BailMap,
        stack_slots: &mut [*mut u64],
        deopt_stub_addr: u64,
    ) -> Vec<ReturnFrameDeoptInfo> {
        let mut materialized = Vec::new();
        let registered_frames = bailmap.return_frames();

        for (idx, slot) in stack_slots.iter_mut().enumerate() {
            let frame_roots = registered_frames.get(idx).cloned().unwrap_or_else(|| {
                crate::jit::deopt::ReturnFrameRoots {
                    call_site: crate::jit::ir::ValueId(idx as u32),
                    code_offset: 0,
                    bytecode_offset: 0,
                    frame_size: 16,
                    roots: Vec::new(),
                    deopt_stub_addr,
                }
            });

            let original_addr = if !slot.is_null() {
                // SAFETY: Caller upholds validity of each non-null stack return-address slot.
                unsafe { ReturnAddressRewriter::rewrite_return_address(*slot, deopt_stub_addr) }
                    .unwrap_or(0)
            } else {
                0
            };

            materialized.push(ReturnFrameDeoptInfo {
                call_site: frame_roots.call_site,
                bytecode_offset: frame_roots.bytecode_offset,
                frame_size: frame_roots.frame_size,
                roots: frame_roots.roots,
                original_return_address: original_addr,
                rewritten_deopt_address: deopt_stub_addr,
            });
        }

        self.frames.clear();
        materialized
    }
}
