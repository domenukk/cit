//! Immediate relocation patcher (M1b-2).
//!
//! A [`CodegenBackend`](super::CodegenBackend) emits position-independent bytes
//! with immediate slots left ZEROED and records a [`ResolvedHole`] for each. This
//! module applies those relocations, writing the concrete immediate into every
//! slot. [`publish`](super::publish) calls [`apply_fixups`] on the **writable RW
//! alias** *before* the allocator drops write access and exposes the RX view, so
//! patching never touches executable memory (W^X is preserved).
//!
//! The patch logic is deliberately **not** `cfg`-gated on the host architecture:
//! it is pure byte manipulation, so the AArch64 `MOVZ/MOVK` group patcher can be
//! unit-tested on an x86-64 host (real AArch64 *execution* arrives with the
//! cross-arch backend/qemu harness in a later sub-milestone).
//!
//! Only the *immediate* relocations of the IC-E [`Fixup`] vocabulary are applied
//! by [`apply_fixups`] ([`Fixup::X86AbsImm`], [`Fixup::AArch64MovwUabs`]). The
//! address-relative and CPT relocations (`Call26`/`Jump26`/`PcRel32`/`CptEntry`)
//! depend on final placement / symbol resolution owned by a later stage; passing
//! one to [`apply_fixups`] is a fail-closed [`PatchError::NotImmediate`] rather
//! than a silent no-op.
//!
//! The AArch64 `B`/`BL` **branch** relocations (`Jump26`/`Call26`) additionally
//! have standalone byte-level splice encoders here ([`patch_jump26`],
//! [`patch_call26`]) that take an already-computed PC-relative displacement. They
//! are deliberately NOT reachable from [`apply_fixups`] (which never knows final
//! addresses); the branch-placement stage (M1d) computes displacements and calls
//! them directly. Keeping them here lets their encoding be host-verified now.

use super::{Fixup, ImmSource, ResolvedHole};

/// Why an immediate relocation could not be applied. Fails **closed**: an
/// out-of-range slot, an over-wide immediate, or a non-immediate fixup is an error
/// rather than a silently mis-patched (or unpatched) instruction.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PatchError {
    /// The slot `[offset, offset+width)` does not fit within the code buffer.
    #[error("fixup slot [{offset}..+{width}] is out of bounds for {len}-byte code")]
    OutOfBounds {
        /// Byte offset of the slot.
        offset: u32,
        /// Width of the slot in bytes.
        width: u32,
        /// Length of the code buffer.
        len: usize,
    },
    /// A width-`w` x86 absolute-immediate slot cannot hold `value` (`value` has
    /// bits set above `8*w`).
    #[error("immediate {value:#x} does not fit in a {width}-byte absolute slot")]
    ImmTooWide {
        /// The immediate that overflowed.
        value: u64,
        /// The slot width in bytes.
        width: u8,
    },
    /// A `MOVZ/MOVK` group selector was not in `0..=3` (a 64-bit immediate has
    /// exactly four 16-bit lanes).
    #[error("AArch64 MOVW group {0} out of range (expected 0..=3)")]
    BadMovwGroup(u8),
    /// A chained hole source (`ImmSource::Hole`) was encountered. M1b-2 patches
    /// only compile-time constants; chained resolution is a later-stage concern.
    #[error("chained hole sources are not supported by the M1b-2 patcher")]
    ChainedHole,
    /// The fixup is an address-relative / CPT relocation resolved by a later stage,
    /// not an immediate this patcher can apply.
    #[error("fixup {0} is not an immediate relocation (resolved by a later stage)")]
    NotImmediate(&'static str),
    /// A `B`/`BL` branch displacement was not 4-byte aligned (AArch64 instructions
    /// are word-aligned, so a PC-relative target must be a multiple of 4).
    #[error("branch displacement {0} is not 4-byte aligned")]
    BranchMisaligned(i64),
    /// A `B`/`BL` branch displacement did not fit the signed 26-bit `imm26` field
    /// (`imm26 = disp >> 2`, i.e. a reach of ±128 MiB).
    #[error("branch displacement {0} out of range for imm26 (±128 MiB)")]
    BranchOutOfRange(i64),
    /// The word at the branch slot did not carry the expected `B`/`BL` opcode, so
    /// splicing an `imm26` into it would corrupt an unrelated instruction.
    #[error("word at offset {offset} is not the expected AArch64 branch opcode")]
    BranchOpcodeMismatch {
        /// Byte offset of the mis-typed slot.
        offset: u32,
    },
    /// A `MOVZ`/`MOVK` word's encoded `hw` shift-group did not match the `group`
    /// the fixup asked to patch. Patching would write the immediate into the wrong
    /// 16-bit lane, so this fails closed (Deliverable D `hw==group` guard).
    #[error("MOVW at offset {offset}: encoded hw {found} != fixup group {expected}")]
    MovwGroupMismatch {
        /// Byte offset of the mis-typed slot.
        offset: u32,
        /// The group the fixup asked to patch (== the required `hw`).
        expected: u8,
        /// The `hw` field actually encoded in the instruction word.
        found: u8,
    },
    /// The word at a `MOVW` fixup slot is not a wide-move (`MOVN`/`MOVZ`/`MOVK`)
    /// instruction, so splicing an `imm16` into it would corrupt an unrelated
    /// instruction (defense-in-depth family check).
    #[error("word at offset {offset} is not an AArch64 MOVZ/MOVK instruction")]
    NotMovwInstr {
        /// Byte offset of the mis-typed slot.
        offset: u32,
    },
    /// A conditional branch (`B.cond`/`CBZ`/`CBNZ`) displacement did not fit the
    /// signed 19-bit `imm19` field (`imm19 = disp >> 2`, a reach of ±1 MiB).
    #[error("conditional branch displacement {0} out of range for imm19 (±1 MiB)")]
    CondBranchOutOfRange(i64),
    /// The word at the conditional-branch slot did not carry a `B.cond`/`CBZ`/
    /// `CBNZ` opcode, so splicing an `imm19` into it would corrupt an unrelated
    /// instruction.
    #[error("word at offset {offset} is not an AArch64 conditional-branch opcode")]
    CondBranchOpcodeMismatch {
        /// Byte offset of the mis-typed slot.
        offset: u32,
    },
}

/// Applies every immediate relocation in `holes` to `code` in place.
///
/// `code` is the writable buffer holding the freshly copied emitted bytes; each
/// [`ResolvedHole::fixup`] names a slot within it (by absolute byte offset) and the
/// value to write. Idempotent for `ImmSource::Const` fixups.
///
/// # Errors
/// Returns [`PatchError`] if any slot is out of bounds, an immediate is too wide
/// for its slot, a `MOVW` group is invalid, or a fixup is not an immediate
/// relocation (fail-closed — the code is left partially patched only up to the
/// first error, and the caller discards the buffer).
pub fn apply_fixups(code: &mut [u8], holes: &[ResolvedHole]) -> Result<(), PatchError> {
    for hole in holes {
        apply_one(code, &hole.fixup)?;
    }
    Ok(())
}

/// Applies a single [`Fixup`] to `code`.
fn apply_one(code: &mut [u8], fixup: &Fixup) -> Result<(), PatchError> {
    match *fixup {
        Fixup::X86AbsImm { offset, width, src } => {
            let value = const_source(src)?;
            patch_x86_abs_imm(code, offset, width, value)
        }
        Fixup::AArch64MovwUabs { offset, group, src } => {
            let value = const_source(src)?;
            patch_aarch64_movw(code, offset, group, value)
        }
        Fixup::Call26 { .. } => Err(PatchError::NotImmediate("Call26")),
        Fixup::Jump26 { .. } => Err(PatchError::NotImmediate("Jump26")),
        Fixup::PcRel32 { .. } => Err(PatchError::NotImmediate("PcRel32")),
        Fixup::CptEntry { .. } => Err(PatchError::NotImmediate("CptEntry")),
    }
}

/// Extracts the compile-time constant an immediate fixup writes, rejecting the
/// chained-hole source M1b-2 does not resolve.
fn const_source(src: ImmSource) -> Result<u64, PatchError> {
    match src {
        ImmSource::Const(v) => Ok(v),
        ImmSource::Hole(_) => Err(PatchError::ChainedHole),
    }
}

/// Returns a mutable view of `code[offset .. offset+width]`, or an out-of-bounds
/// error. `width` is `usize` here so both x86 (`u8`) and AArch64 (fixed 4) callers
/// share the bounds check.
fn slot_mut(code: &mut [u8], offset: u32, width: usize) -> Result<&mut [u8], PatchError> {
    let start = offset as usize;
    let end = start.checked_add(width);
    match end {
        Some(end) if end <= code.len() => Ok(&mut code[start..end]),
        _ => Err(PatchError::OutOfBounds {
            offset,
            width: u32::try_from(width).unwrap_or(u32::MAX),
            len: code.len(),
        }),
    }
}

/// Writes `value` as a little-endian `width`-byte absolute immediate at `offset`
/// (x86-64 `mov`/`movabs` immediate slot). `width` must be `1..=8` and `value`
/// must fit in `width` bytes.
fn patch_x86_abs_imm(
    code: &mut [u8],
    offset: u32,
    width: u8,
    value: u64,
) -> Result<(), PatchError> {
    // Reject an immediate with bits set beyond the slot (a truncated write would
    // silently corrupt the constant). `width == 8` holds any u64.
    if width < 8 {
        let bits = u32::from(width) * 8;
        if value >> bits != 0 {
            return Err(PatchError::ImmTooWide { value, width });
        }
    }
    let slot = slot_mut(code, offset, width as usize)?;
    let le = value.to_le_bytes();
    slot.copy_from_slice(&le[..width as usize]);
    Ok(())
}

/// Patches the 16-bit lane `group` of a 64-bit immediate into the AArch64
/// `MOVZ`/`MOVK` instruction at `offset`.
///
/// The instruction is a little-endian 32-bit word whose `imm16` field occupies
/// bits `[20:5]`; this rewrites exactly that field, preserving the opcode, `hw`
/// group selector, and destination register the offline stencil encoded.
///
/// Fails **closed** if the word is not a wide-move instruction, or if its encoded
/// `hw` shift-group does not match `group`: either would splice the immediate into
/// the wrong instruction or the wrong 16-bit lane. This `hw==group` guard is what
/// makes the multi-hole const materialization scheme safe — a drift in the MOVK
/// order or the stencil's group table is caught here instead of silently writing
/// the wrong lane.
fn patch_aarch64_movw(
    code: &mut [u8],
    offset: u32,
    group: u8,
    value: u64,
) -> Result<(), PatchError> {
    if group > 3 {
        return Err(PatchError::BadMovwGroup(group));
    }
    let slot = slot_mut(code, offset, 4)?;
    let mut instr = u32::from_le_bytes([slot[0], slot[1], slot[2], slot[3]]);
    // Defense-in-depth: bits [28:23] == 0b100101 identify the wide-move family
    // (MOVN/MOVZ/MOVK). Anything else is not a MOVW slot.
    if (instr >> 23) & 0x3F != 0b10_0101 {
        return Err(PatchError::NotMovwInstr { offset });
    }
    // The encoded `hw` shift-group (bits [22:21]) MUST match the group the fixup
    // targets; otherwise the immediate would land in the wrong 16-bit lane.
    let hw = ((instr >> 21) & 0b11) as u8;
    if hw != group {
        return Err(PatchError::MovwGroupMismatch { offset, expected: group, found: hw });
    }
    let imm16 = u32::from(((value >> (u32::from(group) * 16)) & 0xFFFF) as u16);
    const IMM16_MASK: u32 = 0xFFFF << 5;
    instr = (instr & !IMM16_MASK) | (imm16 << 5);
    slot.copy_from_slice(&instr.to_le_bytes());
    Ok(())
}

/// AArch64 `B` (unconditional branch) opcode base: bits `[31:26] = 0b000101`.
const B_OPC: u32 = 0x1400_0000;
/// AArch64 `BL` (branch-with-link, i.e. a call) opcode base: bits `[31:26] = 0b100101`.
const BL_OPC: u32 = 0x9400_0000;
/// Mask of the `imm26` field spliced by the branch relocations (bits `[25:0]`).
const IMM26_MASK: u32 = 0x03FF_FFFF;
/// Mask of the opcode field a branch word is validated against (bits `[31:26]`).
const BRANCH_OPC_MASK: u32 = 0xFC00_0000;

/// Splices a 26-bit PC-relative displacement into an AArch64 `Jump26` (`B`) slot.
///
/// `disp` is the byte displacement `target - branch_site` (both absolute
/// addresses); the encoder writes `imm26 = disp >> 2` into bits `[25:0]` of the
/// word at `offset`, preserving the `B` opcode. This is the standalone
/// branch-relocation primitive the placement stage (M1d) drives once it knows the
/// final address of both the branch and its target; it is intentionally NOT
/// invoked by [`apply_fixups`].
///
/// # Errors
/// [`PatchError::BranchMisaligned`] if `disp` is not a multiple of 4;
/// [`PatchError::BranchOutOfRange`] if `disp >> 2` overflows the signed 26-bit
/// field (±128 MiB); [`PatchError::OutOfBounds`] if the 4-byte slot is off the end;
/// [`PatchError::BranchOpcodeMismatch`] if the slot is not a `B` word.
pub fn patch_jump26(code: &mut [u8], offset: u32, disp: i64) -> Result<(), PatchError> {
    splice_branch26(code, offset, B_OPC, disp)
}

/// Splices a 26-bit PC-relative displacement into an AArch64 `Call26` (`BL`) slot.
///
/// Identical to [`patch_jump26`] but validates/preserves the `BL` opcode. See that
/// function for the displacement convention and error taxonomy.
///
/// # Errors
/// Same as [`patch_jump26`], but [`PatchError::BranchOpcodeMismatch`] fires if the
/// slot is not a `BL` word.
pub fn patch_call26(code: &mut [u8], offset: u32, disp: i64) -> Result<(), PatchError> {
    splice_branch26(code, offset, BL_OPC, disp)
}

/// Shared `imm26` splice for [`patch_jump26`]/[`patch_call26`]. Validates the
/// displacement, confirms the slot really holds the `expected_opc` branch opcode
/// (so a stray splice cannot silently corrupt a non-branch word), then rewrites
/// only the `imm26` field.
fn splice_branch26(
    code: &mut [u8],
    offset: u32,
    expected_opc: u32,
    disp: i64,
) -> Result<(), PatchError> {
    if disp & 0b11 != 0 {
        return Err(PatchError::BranchMisaligned(disp));
    }
    let words = disp >> 2;
    // Signed 26-bit field: [-2^25, 2^25 - 1] words == ±128 MiB of byte reach.
    const MIN_WORDS: i64 = -(1 << 25);
    const MAX_WORDS: i64 = (1 << 25) - 1;
    if !(MIN_WORDS..=MAX_WORDS).contains(&words) {
        return Err(PatchError::BranchOutOfRange(disp));
    }
    let imm26 = (words as u32) & IMM26_MASK;
    let slot = slot_mut(code, offset, 4)?;
    let mut instr = u32::from_le_bytes([slot[0], slot[1], slot[2], slot[3]]);
    if instr & BRANCH_OPC_MASK != expected_opc {
        return Err(PatchError::BranchOpcodeMismatch { offset });
    }
    instr = (instr & !IMM26_MASK) | imm26;
    slot.copy_from_slice(&instr.to_le_bytes());
    Ok(())
}

/// Mask of the `imm19` field spliced by the conditional-branch relocation
/// (bits `[23:5]`), shared by `B.cond` and `CBZ`/`CBNZ` (same field position).
const IMM19_MASK: u32 = 0x7FFFF << 5;

/// Splices a 19-bit PC-relative displacement into an AArch64 conditional-branch
/// (`B.cond`) or compare-and-branch (`CBZ`/`CBNZ`) slot.
///
/// `disp` is the byte displacement `target - branch_site`; the encoder writes
/// `imm19 = disp >> 2` into bits `[23:5]` of the word at `offset`, preserving the
/// opcode, condition/`Rt`, and `op` bits. This is the conditional analogue of
/// [`patch_jump26`]: the aarch64 backend drives it in its branch-placement pass
/// once it knows the final address of the branch and its target. Both `B.cond`
/// and `CBZ`/`CBNZ` carry `imm19` in the same bit range, so one splicer serves
/// both; the opcode family is validated so a stray splice cannot corrupt an
/// unrelated word.
///
/// # Errors
/// [`PatchError::BranchMisaligned`] if `disp` is not a multiple of 4;
/// [`PatchError::CondBranchOutOfRange`] if `disp >> 2` overflows the signed
/// 19-bit field (±1 MiB); [`PatchError::OutOfBounds`] if the 4-byte slot is off
/// the end; [`PatchError::CondBranchOpcodeMismatch`] if the slot is not a
/// `B.cond`/`CBZ`/`CBNZ` word.
pub fn patch_bcond19(code: &mut [u8], offset: u32, disp: i64) -> Result<(), PatchError> {
    if disp & 0b11 != 0 {
        return Err(PatchError::BranchMisaligned(disp));
    }
    let words = disp >> 2;
    // Signed 19-bit field: [-2^18, 2^18 - 1] words == ±1 MiB of byte reach.
    const MIN_WORDS: i64 = -(1 << 18);
    const MAX_WORDS: i64 = (1 << 18) - 1;
    if !(MIN_WORDS..=MAX_WORDS).contains(&words) {
        return Err(PatchError::CondBranchOutOfRange(disp));
    }
    let imm19 = ((words as u32) & 0x7FFFF) << 5;
    let slot = slot_mut(code, offset, 4)?;
    let mut instr = u32::from_le_bytes([slot[0], slot[1], slot[2], slot[3]]);
    // `B.cond`: bits [31:24] == 0b01010100 and bit 4 == 0.
    let is_bcond = instr & 0xFF00_0010 == 0x5400_0000;
    // `CBZ`/`CBNZ`: bits [30:25] == 0b011010 (op at bit 24, sf at bit 31 vary).
    let is_cbz = instr & 0x7E00_0000 == 0x3400_0000;
    if !(is_bcond || is_cbz) {
        return Err(PatchError::CondBranchOpcodeMismatch { offset });
    }
    instr = (instr & !IMM19_MASK) | imm19;
    slot.copy_from_slice(&instr.to_le_bytes());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jit::ir::HoleRole;

    /// Wraps a `Fixup` in a `ResolvedHole` so `apply_fixups` can be exercised.
    fn hole(offset: u32, width: u32, fixup: Fixup) -> ResolvedHole {
        ResolvedHole { id: "imm", offset, width, role: HoleRole::Immediate, fixup }
    }

    #[test]
    fn x86_abs_imm_writes_little_endian_4_bytes() {
        // `mov eax, imm32` stencil: B8 00000000 C3, hole at offset 1 width 4.
        let mut code = vec![0xB8, 0, 0, 0, 0, 0xC3];
        apply_fixups(
            &mut code,
            &[hole(
                1,
                4,
                Fixup::X86AbsImm { offset: 1, width: 4, src: ImmSource::Const(0x1122_3344) },
            )],
        )
        .expect("patch");
        assert_eq!(code, [0xB8, 0x44, 0x33, 0x22, 0x11, 0xC3]);
    }

    #[test]
    fn x86_abs_imm_writes_negative_i32_pattern() {
        // -1 zero-extended to u64 is 0x0000_0000_FFFF_FFFF; 4 LE bytes are all 0xFF.
        let mut code = vec![0xB8, 0, 0, 0, 0, 0xC3];
        patch_x86_abs_imm(&mut code, 1, 4, u64::from((-1_i32) as u32)).expect("patch");
        assert_eq!(&code[1..5], &[0xFF, 0xFF, 0xFF, 0xFF]);
    }

    #[test]
    fn x86_abs_imm_writes_full_8_byte_immediate() {
        // `movabs rax, imm64`: 48 B8 <imm64> — hole at offset 2 width 8.
        let mut code = vec![0x48, 0xB8, 0, 0, 0, 0, 0, 0, 0, 0];
        patch_x86_abs_imm(&mut code, 2, 8, 0x0102_0304_0506_0708).expect("patch");
        assert_eq!(&code[2..10], &[0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01]);
    }

    #[test]
    fn x86_abs_imm_rejects_over_wide_immediate() {
        let mut code = vec![0u8; 6];
        let err = patch_x86_abs_imm(&mut code, 1, 4, 0x1_0000_0000).unwrap_err();
        assert_eq!(err, PatchError::ImmTooWide { value: 0x1_0000_0000, width: 4 });
    }

    #[test]
    fn x86_abs_imm_rejects_out_of_bounds_slot() {
        let mut code = vec![0u8; 4];
        let err = patch_x86_abs_imm(&mut code, 2, 4, 0).unwrap_err();
        assert_eq!(err, PatchError::OutOfBounds { offset: 2, width: 4, len: 4 });
    }

    #[test]
    fn aarch64_movw_patches_each_16_bit_group_in_place() {
        // MOVZ x0, #0 (D2800000) then three MOVK x0 group slots. Patch the full
        // 64-bit immediate 0xAAAA_BBBB_CCCC_DDDD across the four lanes and confirm
        // only the imm16 field changes (opcode/hw/Rd bits are preserved).
        let movz = 0xD280_0000u32; // MOVZ x0, #0, lsl 0
        let movk1 = 0xF2A0_0000u32; // MOVK x0, #0, lsl 16
        let movk2 = 0xF2C0_0000u32; // MOVK x0, #0, lsl 32
        let movk3 = 0xF2E0_0000u32; // MOVK x0, #0, lsl 48
        let mut code = Vec::new();
        for w in [movz, movk1, movk2, movk3] {
            code.extend_from_slice(&w.to_le_bytes());
        }
        let value = 0xAAAA_BBBB_CCCC_DDDDu64;
        apply_fixups(
            &mut code,
            &[
                hole(
                    0,
                    4,
                    Fixup::AArch64MovwUabs { offset: 0, group: 0, src: ImmSource::Const(value) },
                ),
                hole(
                    4,
                    4,
                    Fixup::AArch64MovwUabs { offset: 4, group: 1, src: ImmSource::Const(value) },
                ),
                hole(
                    8,
                    4,
                    Fixup::AArch64MovwUabs { offset: 8, group: 2, src: ImmSource::Const(value) },
                ),
                hole(
                    12,
                    4,
                    Fixup::AArch64MovwUabs { offset: 12, group: 3, src: ImmSource::Const(value) },
                ),
            ],
        )
        .expect("patch");

        let lanes = [0xDDDDu32, 0xCCCC, 0xBBBB, 0xAAAA];
        let bases = [movz, movk1, movk2, movk3];
        for (i, (base, lane)) in bases.iter().zip(lanes).enumerate() {
            let w = u32::from_le_bytes(code[i * 4..i * 4 + 4].try_into().unwrap());
            // imm16 field now carries the lane...
            assert_eq!((w >> 5) & 0xFFFF, lane, "group {i} imm16");
            // ...and every non-imm16 bit is unchanged from the stencil base.
            const IMM16_MASK: u32 = 0xFFFF << 5;
            assert_eq!(w & !IMM16_MASK, base & !IMM16_MASK, "group {i} preserved bits");
        }
    }

    #[test]
    fn aarch64_movw_rejects_bad_group() {
        let mut code = vec![0u8; 4];
        let err = patch_aarch64_movw(&mut code, 0, 4, 0).unwrap_err();
        assert_eq!(err, PatchError::BadMovwGroup(4));
    }

    #[test]
    fn chained_hole_source_is_rejected() {
        use crate::jit::backend::HoleId;
        let mut code = vec![0u8; 6];
        let err = apply_fixups(
            &mut code,
            &[hole(
                1,
                4,
                Fixup::X86AbsImm { offset: 1, width: 4, src: ImmSource::Hole(HoleId(0)) },
            )],
        )
        .unwrap_err();
        assert_eq!(err, PatchError::ChainedHole);
    }

    #[test]
    fn non_immediate_fixups_fail_closed() {
        use crate::jit::backend::FixupTarget;
        let mut code = vec![0u8; 8];
        let err = apply_fixups(
            &mut code,
            &[hole(0, 4, Fixup::PcRel32 { offset: 0, target: FixupTarget(0) })],
        )
        .unwrap_err();
        assert_eq!(err, PatchError::NotImmediate("PcRel32"));
    }

    /// Decodes the byte displacement an AArch64 branch word encodes: sign-extend
    /// `imm26` (bit 25) and multiply by 4. Inverse of the splice, used to prove a
    /// displacement survives the round-trip.
    fn decode_branch_disp(instr: u32) -> i64 {
        let imm26 = instr & IMM26_MASK;
        // Shift bit 25 up to bit 31, then arithmetic-shift back to sign-extend.
        let words = ((imm26 << 6) as i32) >> 6;
        i64::from(words) * 4
    }

    #[test]
    fn call26_round_trips_forward_and_backward_displacements() {
        // BL slot shipped with imm26 == 0. Splice a displacement, decode it back.
        for disp in [0_i64, 4, -4, 0x100, -0x100, 4 * 1_000_000, -4 * 1_000_000] {
            let mut code = BL_OPC.to_le_bytes().to_vec();
            patch_call26(&mut code, 0, disp).expect("splice BL");
            let w = u32::from_le_bytes(code[..4].try_into().unwrap());
            // Opcode preserved; imm26 decodes back to the exact displacement.
            assert_eq!(w & BRANCH_OPC_MASK, BL_OPC, "BL opcode preserved (disp {disp})");
            assert_eq!(decode_branch_disp(w), disp, "BL disp {disp} round-trips");
        }
    }

    #[test]
    fn jump26_round_trips_and_worked_example() {
        // Worked example: B from site 0x1000 to target 0x1010 -> disp +16 ->
        // imm26 = 16>>2 = 4, so the word is B_OPC | 4 = 0x14000004.
        let mut code = B_OPC.to_le_bytes().to_vec();
        patch_jump26(&mut code, 0, 0x10).expect("splice B");
        let w = u32::from_le_bytes(code[..4].try_into().unwrap());
        assert_eq!(w, 0x1400_0004, "B +16 encodes as 0x14000004");
        assert_eq!(decode_branch_disp(w), 0x10);

        // A backward branch: disp -8 -> imm26 = (-2) & 0x03FFFFFF = 0x03FFFFFE.
        let mut back = B_OPC.to_le_bytes().to_vec();
        patch_jump26(&mut back, 0, -8).expect("splice B back");
        let wb = u32::from_le_bytes(back[..4].try_into().unwrap());
        assert_eq!(wb, B_OPC | 0x03FF_FFFE, "B -8 sets imm26 = 0x03FFFFFE");
        assert_eq!(decode_branch_disp(wb), -8);
    }

    #[test]
    fn branch26_boundary_displacements_round_trip() {
        // The extreme in-range displacements (±128 MiB, 4-aligned).
        let max = ((1_i64 << 25) - 1) * 4; // +134_217_724
        let min = -(1_i64 << 25) * 4; // -134_217_728
        for disp in [max, min] {
            let mut code = B_OPC.to_le_bytes().to_vec();
            patch_jump26(&mut code, 0, disp).expect("splice boundary");
            let w = u32::from_le_bytes(code[..4].try_into().unwrap());
            assert_eq!(decode_branch_disp(w), disp, "boundary disp {disp}");
        }
    }

    #[test]
    fn branch26_rejects_out_of_range_and_misaligned() {
        let mut code = B_OPC.to_le_bytes().to_vec();
        // One word past the positive limit.
        let too_far = ((1_i64 << 25) - 1) * 4 + 4;
        assert_eq!(
            patch_jump26(&mut code, 0, too_far).unwrap_err(),
            PatchError::BranchOutOfRange(too_far)
        );
        // One word past the negative limit.
        let too_far_neg = -(1_i64 << 25) * 4 - 4;
        assert_eq!(
            patch_jump26(&mut code, 0, too_far_neg).unwrap_err(),
            PatchError::BranchOutOfRange(too_far_neg)
        );
        // Non-word-aligned displacement.
        assert_eq!(patch_jump26(&mut code, 0, 6).unwrap_err(), PatchError::BranchMisaligned(6));
    }

    #[test]
    fn branch26_rejects_wrong_opcode_and_oob() {
        // Splicing a BL displacement into a B word (or vice versa) must fail closed.
        let mut b_word = B_OPC.to_le_bytes().to_vec();
        assert_eq!(
            patch_call26(&mut b_word, 0, 4).unwrap_err(),
            PatchError::BranchOpcodeMismatch { offset: 0 }
        );
        // Slot running off the end of the buffer.
        let mut short = vec![0u8; 3];
        assert_eq!(
            patch_jump26(&mut short, 0, 0).unwrap_err(),
            PatchError::OutOfBounds { offset: 0, width: 4, len: 3 }
        );
    }

    #[test]
    fn aarch64_movw_rejects_group_hw_mismatch() {
        // A G0-encoded MOVZ x0 (hw=0) patched with a group-2 fixup must fail
        // closed: writing lane 2 into an hw=0 slot would corrupt the constant.
        let movz_g0 = 0xD280_0000u32; // MOVZ x0, #0, lsl 0 (hw=0)
        let mut code = movz_g0.to_le_bytes().to_vec();
        let err = patch_aarch64_movw(&mut code, 0, 2, 0xFFFF_FFFF_FFFF_FFFF).unwrap_err();
        assert_eq!(err, PatchError::MovwGroupMismatch { offset: 0, expected: 2, found: 0 });
        // The word is unchanged (fail-closed leaves the slot intact).
        assert_eq!(
            u32::from_le_bytes(code[..4].try_into().unwrap()),
            movz_g0,
            "rejected patch must not mutate the slot"
        );
    }

    #[test]
    fn aarch64_movw_rejects_non_movw_word() {
        // A `B` word is not a wide-move: the family check must reject it.
        let mut code = B_OPC.to_le_bytes().to_vec();
        let err = patch_aarch64_movw(&mut code, 0, 0, 0).unwrap_err();
        assert_eq!(err, PatchError::NotMovwInstr { offset: 0 });
    }

    /// Decodes the byte displacement an AArch64 `imm19` conditional branch encodes:
    /// sign-extend `imm19` (bit 18) and multiply by 4. Inverse of the splice.
    fn decode_cond_disp(instr: u32) -> i64 {
        let imm19 = (instr >> 5) & 0x7FFFF;
        // Shift bit 18 up to bit 31, then arithmetic-shift back to sign-extend.
        let words = ((imm19 << 13) as i32) >> 13;
        i64::from(words) * 4
    }

    #[test]
    fn bcond19_round_trips_for_bcond_and_cbz() {
        // B.EQ (cond=0) and CBZ w9 both carry imm19 in bits [23:5].
        let b_eq = 0x5400_0000u32; // B.EQ #0
        let cbz_w9 = 0x3400_0009u32; // CBZ w9, #0
        for base in [b_eq, cbz_w9] {
            for disp in [0_i64, 4, -4, 0x100, -0x100, 4 * 100_000, -4 * 100_000] {
                let mut code = base.to_le_bytes().to_vec();
                patch_bcond19(&mut code, 0, disp).expect("splice cond branch");
                let w = u32::from_le_bytes(code[..4].try_into().unwrap());
                // Opcode/condition/Rt bits preserved; only imm19 changed.
                assert_eq!(w & !IMM19_MASK, base & !IMM19_MASK, "preserved bits");
                assert_eq!(decode_cond_disp(w), disp, "disp {disp} round-trips");
            }
        }
    }

    #[test]
    fn bcond19_rejects_out_of_range_misaligned_and_wrong_opcode() {
        let mut code = 0x5400_0000u32.to_le_bytes().to_vec();
        // One word past the positive 19-bit limit (±1 MiB).
        let too_far = ((1_i64 << 18) - 1) * 4 + 4;
        assert_eq!(
            patch_bcond19(&mut code, 0, too_far).unwrap_err(),
            PatchError::CondBranchOutOfRange(too_far)
        );
        // Non-word-aligned displacement.
        assert_eq!(patch_bcond19(&mut code, 0, 6).unwrap_err(), PatchError::BranchMisaligned(6));
        // A plain `B` (imm26) word is NOT a conditional branch: fail closed.
        let mut b_word = B_OPC.to_le_bytes().to_vec();
        assert_eq!(
            patch_bcond19(&mut b_word, 0, 4).unwrap_err(),
            PatchError::CondBranchOpcodeMismatch { offset: 0 }
        );
    }
}
