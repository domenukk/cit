//! Live W^X-preserving branch chaining, inline direct-jump emitters, `ReverseChainList`, and
//! lock-free `ChainTargetTable` (`RT-03`, `RT-13`).
//!
//! Direct edges (`x86_64` 4-byte-aligned `JMP rel32` / `Jcc rel32` displacements and `aarch64`
//! `B`/`BL imm26`) are patched atomically via `AtomicU32::store(..., Ordering::Release)` over
//! `DualVa` non-exec `rw_ptr` views (either persistent RW or per-slab batched `mprotect` in
//! `--strict-wx` mode), followed by architectural I-cache flush and Linux
//! `membarrier(PRIVATE_EXPEDITED_SYNC_CORE)`.
//!
//! Indirect edges route through [`ChainTargetTable`] (`Box<[AtomicU64]>`) so chaining and
//! unchaining execute with **zero** `mprotect` TLB shootdowns on every platform.

mod hook_site;
mod reverse;
#[cfg(test)]
mod tests;
pub(crate) mod xmc_int3;

use core::sync::atomic::{AtomicU64, Ordering};

use rust_alloc::boxed::Box;
use rust_alloc::vec::Vec;
use thiserror::Error;

pub use self::hook_site::{
    disable_hook_site, emit_patchable_hook_site, enable_hook_site, encode_hook_site_disable,
    encode_hook_site_enable, HookSiteKind, PatchableHookSite, PATCHABLE_HOOK_SITE_MAX_BYTES,
};
pub use self::reverse::{
    DirectChainEdge, IndirectChainEdge, ReverseChainList, UnchainReport, UnchainedSources,
};
pub use self::xmc_int3::{active_xmc_site_count, xmc_traps_handled_count};
use crate::alloc::AllocError;
use crate::ffi::{self, SyncCoreError, SyncCoreOutcome};
use crate::qsbr::QsbrDomain;
use crate::reloc::RelocError;
use crate::slab::ExecutableSlabSlot;

const AARCH64_IMM26_MASK: u32 = (1 << 26) - 1;
const AARCH64_IMM26_MIN_WORDS: i32 = -(1 << 25);
const AARCH64_IMM26_MAX_WORDS: i32 = (1 << 25) - 1;
const AARCH64_B_OPCODE: u32 = 0x1400_0000;

const X86_NOP_1: [u8; 1] = [0x90];
const X86_NOP_2: [u8; 2] = [0x66, 0x90];
const X86_NOP_3: [u8; 3] = [0x0F, 0x1F, 0x00];
const X86_JMP_REL32_OPCODE: u8 = 0xE9;
const X86_TWO_BYTE_PREFIX: u8 = 0x0F;
const X86_JCC_REL32_BASE: u8 = 0x80;
const X86_COND_CODE_MAX: u8 = 0x0F;
const PATCH_WORD_BYTES: usize = 4;

/// Maximum byte length emitted by [`emit_patchable_x86_jmp_rel32`] (`0..=3` NOP bytes + `0xE9` +
/// 4-byte aligned `disp32`).
pub const PATCHABLE_X86_JMP_MAX_BYTES: usize = 8;

/// Maximum byte length emitted by [`emit_patchable_x86_jcc_rel32`] (`0..=3` NOP bytes +
/// `0x0F 0x8x` + 4-byte aligned `disp32`).
pub const PATCHABLE_X86_JCC_MAX_BYTES: usize = 9;

/// Exact byte length emitted by [`emit_patchable_aarch64_b`] (`B imm26`).
pub const PATCHABLE_AARCH64_B_BYTES: usize = 4;

/// Maximum byte length emitted by [`emit_patchable_direct_jump`] on the active host architecture
/// (`8` on `x86_64`, `4` on `aarch64`, `0` on unsupported architectures).
pub const PATCHABLE_DIRECT_JUMP_MAX_BYTES: usize = if cfg!(target_arch = "x86_64") {
    PATCHABLE_X86_JMP_MAX_BYTES
} else if cfg!(target_arch = "aarch64") {
    PATCHABLE_AARCH64_B_BYTES
} else {
    0
};

/// Maximum per-slab/batch request count handled entirely on the stack (zero heap allocation).
pub(crate) const STACK_PATCH_BATCH_CAP: usize = 16;

pub(crate) type RawPatchTuple = (usize, usize, usize, BranchPatchKind, usize);

/// Controls resting protection on the non-executable `rw_ptr` view of `DualVa` slabs (`RT-13`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum WxPatchMode {
    /// Strict W^X (`--strict-wx`): keep `rw_ptr` mapped `PROT_NONE` at rest, opening RW only for
    /// the duration of each publish, scrub, or per-slab batched branch patch.
    #[default]
    StrictSeal,
    /// Keep the separate non-executable `rw_ptr` mapped `PROT_READ | PROT_WRITE` on `DualVa`
    /// targets (`rx_ptr` stays `PROT_READ | PROT_EXEC`, `0` RWX mappings at all times) to avoid
    /// per-edge `mprotect` TLB shootdown storms during live MTTCG chaining.
    PersistentRw,
}

/// Supported tear-free 32-bit atomic branch patch formats (`RT-03`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BranchPatchKind {
    /// `x86_64` 4-byte signed `disp32` immediately after `0xE9` (`JMP rel32`).
    /// The displacement address `slot_rx_addr + patch_offset` **must** be 4-byte aligned so it
    /// never straddles a cache line under cross-modifying code (`XMC`).
    X86Rel32,
    /// `x86_64` 4-byte signed `disp32` immediately after a 2-byte near conditional jump opcode
    /// (`0x0F 0x80..=0x8F`, `Jcc rel32`). The displacement address `slot_rx_addr + patch_offset`
    /// **must** be 4-byte aligned so it never straddles a cache line under `XMC`.
    X86JccRel32,
    /// `aarch64` 4-byte `B` (`0x1400_0000`) or `BL` (`0x9400_0000`) instruction (`±128 MiB`).
    /// Preserves the top 6 opcode bits per ARMv8-A `CMODX` (§B2.2.5).
    Aarch64Branch26,
}

/// Descriptor returned by inline patchable branch emitters ([`emit_patchable_direct_jump`],
/// [`emit_patchable_x86_jmp_rel32`], [`emit_patchable_x86_jcc_rel32`],
/// [`emit_patchable_aarch64_b`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PatchableBranchSite {
    /// Byte offset from the start of `buf` to the naturally 4-byte-aligned 32-bit patch word.
    pub patch_offset: usize,
    /// Total number of bytes written into `buf` (including any alignment NOP prefix; always equal
    /// to `patch_offset + 4`).
    pub len: usize,
    /// Architecture patch format to supply to [`PendingBranchPatch`] / [`DirectChainEdge`].
    pub kind: BranchPatchKind,
}

/// Errors produced by live branch patching or reverse-chain unchaining.
#[derive(Debug, Error)]
pub enum ChainError {
    /// Patch range `[offset, offset + 4)` exceeds the compiled slot's published byte length.
    #[error("branch patch offset {offset} (+4) out of bounds for slot len {slot_len}")]
    OutOfBounds {
        /// Byte offset inside the slot.
        offset: usize,
        /// Unpadded slot byte length.
        slot_len: usize,
    },
    /// Patch site or target address violates mandatory natural 4-byte atomic alignment.
    #[error("unaligned atomic branch patch site {site_addr:#x} (target {target_addr:#x})")]
    UnalignedSite {
        /// Executable address of the 32-bit patch word.
        site_addr: usize,
        /// Executable target address.
        target_addr: usize,
    },
    /// Branch displacement exceeded architecture encoding reach (`±2 GiB` x86 / `±128 MiB` AArch64).
    #[error(transparent)]
    Reloc(#[from] RelocError),
    /// Underlying OS protection toggle failed during `--strict-wx` patching, or the requested
    /// direct-branch operation is unsupported.
    #[error(transparent)]
    Alloc(#[from] AllocError),
    /// Cross-core instruction-stream serialization failed or is unsupported on a multi-threaded
    /// process.
    #[error(transparent)]
    CoreSync(#[from] SyncCoreError),
}

/// Computes the little-endian 32-bit word to store atomically for `kind` at `site_rx_addr`.
///
/// For [`BranchPatchKind::Aarch64Branch26`], `existing_word` must contain the current host-order
/// 32-bit instruction so the top 6 opcode bits (`B` vs `BL`) are preserved.
///
/// # Errors
/// Returns [`ChainError::UnalignedSite`] or [`ChainError::Reloc`] without mutating memory.
pub fn encode_atomic_branch_word(
    kind: BranchPatchKind,
    site_rx_addr: usize,
    target_rx_addr: usize,
    existing_word: u32,
) -> Result<u32, ChainError> {
    match kind {
        BranchPatchKind::X86Rel32 | BranchPatchKind::X86JccRel32 => {
            if (site_rx_addr & 3) != 0 {
                return Err(ChainError::UnalignedSite {
                    site_addr: site_rx_addr,
                    target_addr: target_rx_addr,
                });
            }
            let next_pc = i128::from(site_rx_addr as u64) + PATCH_WORD_BYTES as i128;
            let delta = i128::from(target_rx_addr as u64) - next_pc;
            let reloc_kind = match kind {
                BranchPatchKind::X86JccRel32 => "x86_64 jcc rel32",
                _ => "x86_64 rel32",
            };
            let disp = i32::try_from(delta)
                .map_err(|_| RelocError::RangeOverflow { kind: reloc_kind, delta })?;
            Ok((disp as u32).to_le())
        }
        BranchPatchKind::Aarch64Branch26 => {
            if ((site_rx_addr | target_rx_addr) & 3) != 0 {
                return Err(ChainError::UnalignedSite {
                    site_addr: site_rx_addr,
                    target_addr: target_rx_addr,
                });
            }
            let delta = i128::from(target_rx_addr as u64) - i128::from(site_rx_addr as u64);
            let word_delta = delta >> 2;
            if word_delta < i128::from(AARCH64_IMM26_MIN_WORDS)
                || word_delta > i128::from(AARCH64_IMM26_MAX_WORDS)
            {
                return Err(ChainError::Reloc(RelocError::RangeOverflow {
                    kind: "aarch64 branch26",
                    delta,
                }));
            }
            let imm26 = (word_delta as i32 as u32) & AARCH64_IMM26_MASK;
            let patched = (existing_word & !AARCH64_IMM26_MASK) | imm26;
            Ok(patched.to_le())
        }
    }
}

#[inline]
const fn x86_disp32_pad_len(rx_addr: usize, opcode_len: usize) -> usize {
    (4 - (rx_addr.wrapping_add(opcode_len) & 3)) & 3
}

#[inline]
fn write_x86_nop_pad(buf: &mut [u8], pad: usize) {
    match pad {
        0 => {}
        1 => buf[..1].copy_from_slice(&X86_NOP_1),
        2 => buf[..2].copy_from_slice(&X86_NOP_2),
        3 => buf[..3].copy_from_slice(&X86_NOP_3),
        _ => unreachable!("4-byte alignment padding is always in 0..=3"),
    }
}

/// Returns the exact number of bytes [`emit_patchable_direct_jump`] writes when placed at
/// `rx_addr` on the active host architecture, or `None` when unsupported or unaligned (`aarch64`
/// requires 4-byte alignment).
#[inline]
#[must_use]
pub const fn patchable_direct_jump_len(rx_addr: usize) -> Option<usize> {
    if cfg!(target_arch = "x86_64") {
        Some(x86_disp32_pad_len(rx_addr, 1) + 1 + PATCH_WORD_BYTES)
    } else if cfg!(target_arch = "aarch64") {
        if (rx_addr & 3) == 0 {
            Some(PATCHABLE_AARCH64_B_BYTES)
        } else {
            None
        }
    } else {
        None
    }
}

/// Emits an inline `x86_64` `JMP rel32` (`0xE9 disp32`) into `buf` (mapped at final executable
/// address `rx_addr`), inserting `0..=3` canonical multi-byte NOP bytes so `disp32` is naturally
/// 4-byte aligned for tear-free atomic cross-modifying-code patching.
///
/// Leaves any bytes beyond `site.len` untouched, and does not mutate `buf` on error.
///
/// # Errors
/// Returns [`ChainError::OutOfBounds`] if `buf` cannot hold the aligned jump (at most
/// [`PATCHABLE_X86_JMP_MAX_BYTES`] bytes) or [`ChainError::Reloc`] if `fallback_rx` exceeds
/// signed 32-bit reach (`±2 GiB`).
pub fn emit_patchable_x86_jmp_rel32(
    buf: &mut [u8],
    rx_addr: usize,
    fallback_rx: usize,
) -> Result<PatchableBranchSite, ChainError> {
    let pad = x86_disp32_pad_len(rx_addr, 1);
    let patch_offset = pad + 1;
    let total = patch_offset + PATCH_WORD_BYTES;
    if buf.len() < total {
        return Err(ChainError::OutOfBounds { offset: patch_offset, slot_len: buf.len() });
    }
    let site_rx = rx_addr
        .checked_add(patch_offset)
        .ok_or(ChainError::OutOfBounds { offset: patch_offset, slot_len: buf.len() })?;
    let word_le = encode_atomic_branch_word(BranchPatchKind::X86Rel32, site_rx, fallback_rx, 0)?;
    write_x86_nop_pad(buf, pad);
    buf[pad] = X86_JMP_REL32_OPCODE;
    buf[patch_offset..total].copy_from_slice(&word_le.to_ne_bytes());
    Ok(PatchableBranchSite { patch_offset, len: total, kind: BranchPatchKind::X86Rel32 })
}

/// Emits an inline `x86_64` near conditional jump (`0x0F 0x80+cond_code disp32`) into `buf`
/// (mapped at final executable address `rx_addr`), inserting `0..=3` canonical multi-byte NOP bytes
/// so `disp32` is naturally 4-byte aligned for tear-free atomic patching with
/// [`BranchPatchKind::X86JccRel32`].
///
/// `cond_code` must be a standard x86 4-bit condition code in `0x00..=0x0F` (for example `0x04`
/// for `JE/JZ`, `0x05` for `JNE/JNZ`). Leaves bytes beyond `site.len` untouched, and does not
/// mutate `buf` on error.
///
/// # Errors
/// Returns [`ChainError::Alloc`] if `cond_code > 0x0F`, [`ChainError::OutOfBounds`] if `buf`
/// cannot hold the aligned instruction (at most [`PATCHABLE_X86_JCC_MAX_BYTES`] bytes), or
/// [`ChainError::Reloc`] if `fallback_rx` exceeds `±2 GiB`.
pub fn emit_patchable_x86_jcc_rel32(
    buf: &mut [u8],
    rx_addr: usize,
    cond_code: u8,
    fallback_rx: usize,
) -> Result<PatchableBranchSite, ChainError> {
    if cond_code > X86_COND_CODE_MAX {
        return Err(ChainError::Alloc(AllocError::Unsupported(
            "x86_64 Jcc condition code must be in 0x00..=0x0F",
        )));
    }
    let pad = x86_disp32_pad_len(rx_addr, 2);
    let patch_offset = pad + 2;
    let total = patch_offset + PATCH_WORD_BYTES;
    if buf.len() < total {
        return Err(ChainError::OutOfBounds { offset: patch_offset, slot_len: buf.len() });
    }
    let site_rx = rx_addr
        .checked_add(patch_offset)
        .ok_or(ChainError::OutOfBounds { offset: patch_offset, slot_len: buf.len() })?;
    let word_le = encode_atomic_branch_word(BranchPatchKind::X86JccRel32, site_rx, fallback_rx, 0)?;
    write_x86_nop_pad(buf, pad);
    buf[pad] = X86_TWO_BYTE_PREFIX;
    buf[pad + 1] = X86_JCC_REL32_BASE | cond_code;
    buf[patch_offset..total].copy_from_slice(&word_le.to_ne_bytes());
    Ok(PatchableBranchSite { patch_offset, len: total, kind: BranchPatchKind::X86JccRel32 })
}

/// Emits an inline `aarch64` unconditional `B imm26` (`0x1400_0000 | imm26`) into `buf` (mapped at
/// 4-byte-aligned executable address `rx_addr`) targeting `fallback_rx` within `±128 MiB`.
///
/// Leaves any bytes beyond [`PATCHABLE_AARCH64_B_BYTES`] untouched, and does not mutate `buf` on
/// error.
///
/// # Errors
/// Returns [`ChainError::OutOfBounds`] if `buf.len() < 4`, [`ChainError::UnalignedSite`] if
/// `rx_addr` or `fallback_rx` is not 4-byte aligned, or [`ChainError::Reloc`] if the offset
/// exceeds `±128 MiB`.
pub fn emit_patchable_aarch64_b(
    buf: &mut [u8],
    rx_addr: usize,
    fallback_rx: usize,
) -> Result<PatchableBranchSite, ChainError> {
    if buf.len() < PATCHABLE_AARCH64_B_BYTES {
        return Err(ChainError::OutOfBounds { offset: 0, slot_len: buf.len() });
    }
    let word_le = encode_atomic_branch_word(
        BranchPatchKind::Aarch64Branch26,
        rx_addr,
        fallback_rx,
        AARCH64_B_OPCODE,
    )?;
    buf[..PATCHABLE_AARCH64_B_BYTES].copy_from_slice(&word_le.to_ne_bytes());
    Ok(PatchableBranchSite {
        patch_offset: 0,
        len: PATCHABLE_AARCH64_B_BYTES,
        kind: BranchPatchKind::Aarch64Branch26,
    })
}

/// Emits an inline, atomically patchable unconditional direct jump targeting `fallback_rx` into
/// `buf` (whose start corresponds to final executable address `rx_addr`) for the active host CPU:
/// - `x86_64`: `0..=3` canonical NOP bytes + `0xE9` + 4-byte-aligned `disp32` (`±2 GiB`).
/// - `aarch64`: 4-byte `B imm26` (`±128 MiB`, matching a `128 MiB` contiguous VA window).
///
/// Allows JIT blocks to embed direct chained exits inline at block tails with zero separate
/// 64-byte stub slots or extra CPT handles.
///
/// # Errors
/// Returns [`ChainError`] if `buf` is too small, alignment or branch reach is violated, or the
/// host architecture lacks inline direct-branch patching.
pub fn emit_patchable_direct_jump(
    buf: &mut [u8],
    rx_addr: usize,
    fallback_rx: usize,
) -> Result<PatchableBranchSite, ChainError> {
    #[cfg(target_arch = "x86_64")]
    {
        emit_patchable_x86_jmp_rel32(buf, rx_addr, fallback_rx)
    }
    #[cfg(target_arch = "aarch64")]
    {
        emit_patchable_aarch64_b(buf, rx_addr, fallback_rx)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = (buf, rx_addr, fallback_rx);
        Err(ChainError::Alloc(AllocError::Unsupported(
            "inline direct branch patching is only supported on x86_64 and aarch64",
        )))
    }
}

/// Lock-free indirect exit-chaining table (`Box<[AtomicU64]>`, `RT-13`).
///
/// Emitted exits jump indirectly through a slot (`jmp qword ptr [rip + disp]` / `ldr + br`),
/// enabling tear-free cross-thread chaining and unchaining with **zero** `mprotect` shootdowns.
#[repr(align(64))]
#[derive(Debug)]
pub struct ChainTargetTable {
    entries: Box<[AtomicU64]>,
}

impl ChainTargetTable {
    /// Creates a table of `len` slots initialized to `default_stub_addr`.
    #[must_use]
    pub fn new(len: usize, default_stub_addr: u64) -> Self {
        let mut vec = Vec::with_capacity(len);
        vec.resize_with(len, || AtomicU64::new(default_stub_addr));
        Self { entries: vec.into_boxed_slice() }
    }

    /// Returns the number of target slots in this table.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if the table has zero slots.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns the immutable base pointer of the backing `AtomicU64` array for JIT relocation.
    #[inline]
    #[must_use]
    pub fn as_ptr(&self) -> *const AtomicU64 {
        self.entries.as_ptr()
    }

    /// Atomically reads slot `index` (`Ordering::Acquire`), returning `None` if out of bounds.
    #[inline]
    #[must_use]
    pub fn get(&self, index: usize) -> Option<u64> {
        self.entries.get(index).map(|slot| slot.load(Ordering::Acquire))
    }

    /// Atomically updates slot `index` to `target_addr` (`Ordering::Release`).
    /// Returns `false` if `index` is out of bounds.
    #[inline]
    pub fn set(&self, index: usize, target_addr: u64) -> bool {
        let Some(slot) = self.entries.get(index) else {
            return false;
        };
        slot.store(target_addr, Ordering::Release);
        true
    }

    /// Resets slot `index` back to `fallback_stub_addr` (`Ordering::Release`).
    #[inline]
    pub fn reset(&self, index: usize, fallback_stub_addr: u64) -> bool {
        self.set(index, fallback_stub_addr)
    }

    /// Resets every slot in the table back to `fallback_stub_addr` (`Ordering::Release`).
    pub fn reset_all(&self, fallback_stub_addr: u64) {
        for slot in &self.entries {
            slot.store(fallback_stub_addr, Ordering::Release);
        }
    }
}

/// One pending atomic direct-branch patch submitted to [`patch_branches_batched`].
#[derive(Debug, Clone)]
pub struct PendingBranchPatch {
    /// Compiled source slot containing the exit jump.
    pub source_slot: ExecutableSlabSlot,
    /// Byte offset inside `source_slot` of the 4-byte patch word (`disp32` or `B/BL` insn).
    pub patch_offset: usize,
    /// Architecture patch encoding (`X86Rel32`, `X86JccRel32`, or `Aarch64Branch26`).
    pub kind: BranchPatchKind,
    /// Destination executable virtual address.
    pub target_rx_addr: usize,
}

#[inline]
fn to_raw_patch(item: &PendingBranchPatch) -> RawPatchTuple {
    (
        item.source_slot.slot_offset(),
        item.source_slot.len(),
        item.patch_offset,
        item.kind,
        item.target_rx_addr,
    )
}

/// Submits a single-slab group of `count` patch tuples using a stack buffer when
/// `count <= STACK_PATCH_BATCH_CAP` (zero heap allocation).
#[inline]
pub(super) fn patch_slab_group_with<F>(
    slot: &ExecutableSlabSlot,
    count: usize,
    mut make_req: F,
) -> Result<(), ChainError>
where
    F: FnMut(usize) -> RawPatchTuple,
{
    if count <= STACK_PATCH_BATCH_CAP {
        let placeholder: RawPatchTuple = (0, 0, 0, BranchPatchKind::X86Rel32, 0);
        let mut buf = [placeholder; STACK_PATCH_BATCH_CAP];
        for (i, dst) in buf[..count].iter_mut().enumerate() {
            *dst = make_req(i);
        }
        slot.patch_slab_group_no_membarrier(&buf[..count])
    } else {
        let reqs: Vec<RawPatchTuple> = (0..count).map(&mut make_req).collect();
        slot.patch_slab_group_no_membarrier(&reqs)
    }
}

/// Zero-allocation fast path for patching a single live direct branch site, followed by at most
/// one process-wide [`ffi::sync_core_if_multi_worker`] barrier (automatically elided on
/// single-worker isolated arenas/QSBR domains).
///
/// # Errors
/// Returns [`ChainError`] if the site fails bounds, alignment, range, or OS-protection checks.
#[inline]
pub fn patch_branch_atomic_fast(patch: &PendingBranchPatch) -> Result<SyncCoreOutcome, ChainError> {
    patch_branch_atomic_fast_with_qsbr(patch, None)
}

#[inline]
fn patch_branch_atomic_fast_with_qsbr(
    patch: &PendingBranchPatch,
    qsbr: Option<&QsbrDomain>,
) -> Result<SyncCoreOutcome, ChainError> {
    let single = [to_raw_patch(patch)];
    patch.source_slot.patch_slab_group_no_membarrier(&single)?;
    let can_skip = patch.source_slot.can_skip_cross_core_sync(qsbr);
    // SAFETY: per-slab I-cache flush already ran inside `patch_slab_group_no_membarrier`.
    unsafe { ffi::sync_core_if_multi_worker(None, can_skip) }.map_err(ChainError::CoreSync)
}

/// Applies `patches` grouped by backing slab (at most one `staging_lock` and `mprotect` window per
/// slab in `StrictSeal` mode, zero `mprotect` in `PersistentRw` mode), issuing **at most one**
/// process-wide [`ffi::sync_core_if_multi_worker`] barrier once all words are written.
///
/// Uses zero-allocation stack fast paths for `patches.len() <= 16`.
///
/// # Errors
/// Returns the first [`ChainError`] encountered; validation runs before opening each slab's RW
/// mapping so malformed descriptors leave bytes untouched.
pub fn patch_branches_batched(
    patches: &[PendingBranchPatch],
) -> Result<SyncCoreOutcome, ChainError> {
    patch_branches_batched_with_qsbr(patches, None)
}

/// Variant of [`patch_branches_batched`] consulting an explicit [`QsbrDomain`] to determine
/// whether the single batch-wide `membarrier(PRIVATE_EXPEDITED_SYNC_CORE)` syscall can be elided.
///
/// # Errors
/// Same validation and W^X errors as [`patch_branches_batched`].
pub fn patch_branches_batched_with_qsbr(
    patches: &[PendingBranchPatch],
    qsbr: Option<&QsbrDomain>,
) -> Result<SyncCoreOutcome, ChainError> {
    match patches {
        [] => return Ok(SyncCoreOutcome::FallbackFence),
        [single] => return patch_branch_atomic_fast_with_qsbr(single, qsbr),
        _ => {}
    }
    if patches.len() <= STACK_PATCH_BATCH_CAP {
        let mut order = [0_usize; STACK_PATCH_BATCH_CAP];
        for (slot, val) in order[..patches.len()].iter_mut().enumerate() {
            *val = slot;
        }
        return apply_ordered_patches(patches, &mut order[..patches.len()], qsbr);
    }
    let mut order: Vec<usize> = (0..patches.len()).collect();
    apply_ordered_patches(patches, &mut order, qsbr)
}

fn apply_ordered_patches(
    patches: &[PendingBranchPatch],
    order: &mut [usize],
    qsbr: Option<&QsbrDomain>,
) -> Result<SyncCoreOutcome, ChainError> {
    order.sort_unstable_by_key(|&i| {
        (patches[i].source_slot.slab_identity(), patches[i].patch_offset)
    });
    let mut idx = 0_usize;
    let mut wrote_any = false;
    while idx < order.len() {
        let slab_key = patches[order[idx]].source_slot.slab_identity();
        let start = idx;
        while idx < order.len() && patches[order[idx]].source_slot.slab_identity() == slab_key {
            idx += 1;
        }
        let group = &order[start..idx];
        let res = patch_slab_group_with(&patches[group[0]].source_slot, group.len(), |i| {
            to_raw_patch(&patches[group[i]])
        });
        if let Err(err) = res {
            if wrote_any {
                let can_skip = order[..start]
                    .iter()
                    .all(|&i| patches[i].source_slot.can_skip_cross_core_sync(qsbr));
                // SAFETY: serialize any preceding slab(s) whose jump words were already published.
                if let Err(sync_err) = unsafe { ffi::sync_core_if_multi_worker(None, can_skip) } {
                    crate::sync::cit_warn!(
                        "cit: cross-core sync failed after partial batch patch: {sync_err}"
                    );
                }
            }
            return Err(err);
        }
        wrote_any = true;
    }
    let can_skip = patches.iter().all(|p| p.source_slot.can_skip_cross_core_sync(qsbr));
    // SAFETY: per-slab I-cache flushes already ran inside `patch_slab_group_no_membarrier`.
    unsafe { ffi::sync_core_if_multi_worker(None, can_skip) }.map_err(ChainError::CoreSync)
}
