//! Architecture-specific machine-code relocation patchers for JIT frontends (`cit::reloc`).
//!
//! Designed for use inside [`ExecutableSlabSlot::new_with`](crate::ExecutableSlabSlot::new_with),
//! [`ExecutableSlabSlot::new_batch_with`](crate::ExecutableSlabSlot::new_batch_with), and
//! [`CodeBuf::as_mut_slice`](crate::CodeBuf::as_mut_slice) while writing into a non-executable
//! staging buffer whose final executable address (`rx_ptr`) is already reserved.
//!
//! All patchers are pure safe Rust, check slice bounds and signed displacement ranges, and fail
//! closed with [`RelocError`] rather than silently truncating an out-of-range branch target.

const X86_REL32_WIDTH: usize = 4;
const AARCH64_INST_WIDTH: usize = 4;
const ABS64_WIDTH: usize = 8;

const AARCH64_IMM26_BITS: u32 = 26;
const AARCH64_IMM26_MASK: u32 = (1 << AARCH64_IMM26_BITS) - 1;
const AARCH64_IMM26_MIN_WORDS: i64 = -(1_i64 << (AARCH64_IMM26_BITS - 1));
const AARCH64_IMM26_MAX_WORDS: i64 = (1_i64 << (AARCH64_IMM26_BITS - 1)) - 1;

const AARCH64_IMM19_BITS: u32 = 19;
const AARCH64_IMM19_SHIFT: u32 = 5;
const AARCH64_IMM19_MASK: u32 = ((1 << AARCH64_IMM19_BITS) - 1) << AARCH64_IMM19_SHIFT;
const AARCH64_IMM19_MIN_WORDS: i64 = -(1_i64 << (AARCH64_IMM19_BITS - 1));
const AARCH64_IMM19_MAX_WORDS: i64 = (1_i64 << (AARCH64_IMM19_BITS - 1)) - 1;

const AARCH64_PAGE_SHIFT: u32 = 12;
const AARCH64_PAGE_MASK: u64 = !((1_u64 << AARCH64_PAGE_SHIFT) - 1);
const AARCH64_ADRP_IMM21_BITS: u32 = 21;
const AARCH64_ADRP_IMM21_MASK: u32 = (1 << AARCH64_ADRP_IMM21_BITS) - 1;
const AARCH64_ADRP_MIN_PAGES: i64 = -(1_i64 << (AARCH64_ADRP_IMM21_BITS - 1));
const AARCH64_ADRP_MAX_PAGES: i64 = (1_i64 << (AARCH64_ADRP_IMM21_BITS - 1)) - 1;
const AARCH64_ADRP_IMMLO_SHIFT: u32 = 29;
const AARCH64_ADRP_IMMLO_MASK: u32 = 0b11 << AARCH64_ADRP_IMMLO_SHIFT;
const AARCH64_ADRP_IMMHI_SHIFT: u32 = 5;
const AARCH64_ADRP_IMMHI_MASK: u32 = ((1 << 19) - 1) << AARCH64_ADRP_IMMHI_SHIFT;
const AARCH64_ADRP_IMM_MASK: u32 = AARCH64_ADRP_IMMLO_MASK | AARCH64_ADRP_IMMHI_MASK;

const AARCH64_IMM12_BITS: u32 = 12;
const AARCH64_IMM12_SHIFT: u32 = 10;
const AARCH64_IMM12_VALUE_MASK: u32 = (1 << AARCH64_IMM12_BITS) - 1;
const AARCH64_IMM12_MASK: u32 = AARCH64_IMM12_VALUE_MASK << AARCH64_IMM12_SHIFT;

const AARCH64_MOVZ_MOVK_64_COUNT: usize = 4;
const AARCH64_MOVZ_MOVK_64_WIDTH: usize = AARCH64_MOVZ_MOVK_64_COUNT * AARCH64_INST_WIDTH;
const AARCH64_MOV_IMM16_BITS: u32 = 16;
const AARCH64_MOV_IMM16_SHIFT: u32 = 5;
const AARCH64_MOV_IMM16_VALUE_MASK: u64 = (1 << AARCH64_MOV_IMM16_BITS) - 1;
const AARCH64_MOV_IMM16_MASK: u32 = ((1 << AARCH64_MOV_IMM16_BITS) - 1) << AARCH64_MOV_IMM16_SHIFT;

const RISCV_INST_WIDTH: usize = 4;
const RISCV_PAIR_WIDTH: usize = 2 * RISCV_INST_WIDTH;
const RISCV_JAL_MIN_BYTES: i64 = -(1_i64 << 20);
const RISCV_JAL_MAX_BYTES: i64 = (1_i64 << 20) - 2;
const RISCV_JAL_IMM_MASK: u32 = 0xFFFF_F000;
const RISCV_JAL_BIT20_SHIFT: u32 = 31;
const RISCV_JAL_BITS10_1_SHIFT: u32 = 21;
const RISCV_JAL_BITS10_1_MASK: u32 = 0x3FF;
const RISCV_JAL_BIT11_SHIFT: u32 = 20;
const RISCV_JAL_BITS19_12_SHIFT: u32 = 12;
const RISCV_JAL_BITS19_12_MASK: u32 = 0xFF;

const RISCV_HI20_MASK: u32 = 0xFFFF_F000;
const RISCV_HI20_VALUE_MASK: u32 = 0x000F_FFFF;
const RISCV_HI20_SHIFT: u32 = 12;
const RISCV_LO12_MASK: u32 = 0xFFF0_0000;
const RISCV_LO12_VALUE_MASK: u32 = 0x0000_0FFF;
const RISCV_LO12_SHIFT: u32 = 20;
const RISCV_LO12_SIGN_BIAS: i128 = 0x800;
const RISCV_AUIPC_ADDI_MIN_BYTES: i64 = -(1_i64 << 31) - 0x800;
const RISCV_AUIPC_ADDI_MAX_BYTES: i64 = (1_i64 << 31) - 0x801;

/// Error returned when a machine-code relocation cannot be encoded safely.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum RelocError {
    /// Patch range `[offset, offset + width)` lies outside the destination code buffer.
    #[error("relocation at offset {offset} (width {width}) exceeds buffer length {buf_len}")]
    OutOfBounds {
        /// Byte offset of the relocation site inside the code buffer.
        offset: usize,
        /// Byte width of the relocation field.
        width: usize,
        /// Total byte length of the code buffer.
        buf_len: usize,
    },
    /// Signed PC-relative displacement exceeds the instruction encoding's reach.
    #[error("PC-relative displacement {delta} exceeds {kind} range")]
    RangeOverflow {
        /// Relocation encoding name (for example `"x86_64 rel32"` or `"aarch64 imm26"`).
        kind: &'static str,
        /// Computed signed byte delta between target and relocation origin.
        delta: i128,
    },
    /// Instruction or branch target address is not aligned to the required ISA boundary.
    #[error("{kind} has unaligned address (pc=0x{pc:x}, target=0x{target:x})")]
    UnalignedAddress {
        /// Relocation encoding name.
        kind: &'static str,
        /// Address of the branch instruction.
        pc: usize,
        /// Target executable address.
        target: usize,
    },
}

#[inline]
fn get_patch_slice(code: &mut [u8], offset: usize, width: usize) -> Result<&mut [u8], RelocError> {
    let buf_len = code.len();
    let end =
        offset.checked_add(width).ok_or(RelocError::OutOfBounds { offset, width, buf_len })?;
    code.get_mut(offset..end).ok_or(RelocError::OutOfBounds { offset, width, buf_len })
}

/// Patches a 32-bit signed little-endian `x86_64` PC-relative displacement at `disp_offset`.
///
/// Computes `target_addr + addend - (slot_rx_addr + disp_offset)`. For standard `x86_64` `CALL
/// rel32` (`E8`), `JMP rel32` (`E9`), `Jcc rel32` (`0F 8x`), and RIP-relative `MOV`/`LEA`
/// operands — where the CPU measures displacement from the end of the 4-byte immediate — pass
/// `addend = -4` (matching Cranelift `Reloc::X86CallPCRel4` and `Reloc::X86PCRel4`).
///
/// # Errors
/// Returns [`RelocError::OutOfBounds`] if `disp_offset + 4 > code.len()` or
/// [`RelocError::RangeOverflow`] if the displacement does not fit in `i32`.
pub fn patch_x86_64_pcrel32(
    code: &mut [u8],
    disp_offset: usize,
    slot_rx_addr: usize,
    target_addr: usize,
    addend: i64,
) -> Result<(), RelocError> {
    let site_addr = i128::from(slot_rx_addr as u64) + i128::from(disp_offset as u64);
    let delta = i128::from(target_addr as u64) + i128::from(addend) - site_addr;
    let disp = i32::try_from(delta)
        .map_err(|_| RelocError::RangeOverflow { kind: "x86_64 pcrel32", delta })?;
    let dst = get_patch_slice(code, disp_offset, X86_REL32_WIDTH)?;
    dst.copy_from_slice(&disp.to_le_bytes());
    Ok(())
}

/// Convenience wrapper for `x86_64` `CALL rel32` / `JMP rel32` / RIP-relative 4-byte operands
/// measured relative to `disp_offset + 4` (`addend = -4`).
///
/// # Errors
/// Returns [`RelocError`] if out of bounds or beyond the `±2 GiB` signed 32-bit reach.
#[inline]
pub fn patch_x86_64_rel32(
    code: &mut [u8],
    disp_offset: usize,
    slot_rx_addr: usize,
    target_addr: usize,
) -> Result<(), RelocError> {
    patch_x86_64_pcrel32(code, disp_offset, slot_rx_addr, target_addr, -4)
}

/// Patches the 26-bit signed word displacement (`imm26`, `±128 MiB`) of an AArch64 `B` or `BL`
/// instruction at `inst_offset`, preserving the top 6 opcode bits (`0x1400_0000` for `B`,
/// `0x9400_0000` for `BL`). Matches Cranelift `Reloc::Arm64Call`.
///
/// # Errors
/// Returns [`RelocError`] if out of bounds, not 4-byte aligned, or outside `±128 MiB`.
pub fn patch_aarch64_branch26(
    code: &mut [u8],
    inst_offset: usize,
    slot_rx_addr: usize,
    target_addr: usize,
) -> Result<(), RelocError> {
    let pc = slot_rx_addr.wrapping_add(inst_offset);
    if (pc | target_addr) & 3 != 0 {
        return Err(RelocError::UnalignedAddress {
            kind: "aarch64 branch26",
            pc,
            target: target_addr,
        });
    }
    let delta = i128::from(target_addr as u64) - i128::from(pc as u64);
    let word_delta = delta >> 2;
    if word_delta < i128::from(AARCH64_IMM26_MIN_WORDS)
        || word_delta > i128::from(AARCH64_IMM26_MAX_WORDS)
    {
        return Err(RelocError::RangeOverflow { kind: "aarch64 branch26", delta });
    }
    let dst = get_patch_slice(code, inst_offset, AARCH64_INST_WIDTH)?;
    let orig = u32::from_le_bytes([dst[0], dst[1], dst[2], dst[3]]);
    let imm26 = (word_delta as i32 as u32) & AARCH64_IMM26_MASK;
    let patched = (orig & !AARCH64_IMM26_MASK) | imm26;
    dst.copy_from_slice(&patched.to_le_bytes());
    Ok(())
}

/// Patches the 19-bit signed word displacement (`imm19` in bits `[23:5]`, `±1 MiB`) of an AArch64
/// conditional branch (`B.cond`, `CBZ`, `CBNZ`) or PC-relative literal load (`LDR Wt/Xt, label`)
/// at `inst_offset`, preserving all opcode, register, and condition bits.
///
/// # Errors
/// Returns [`RelocError`] if out of bounds, not 4-byte aligned, or outside `±1 MiB`.
pub fn patch_aarch64_branch19(
    code: &mut [u8],
    inst_offset: usize,
    slot_rx_addr: usize,
    target_addr: usize,
) -> Result<(), RelocError> {
    let pc = slot_rx_addr.wrapping_add(inst_offset);
    if (pc | target_addr) & 3 != 0 {
        return Err(RelocError::UnalignedAddress {
            kind: "aarch64 branch19",
            pc,
            target: target_addr,
        });
    }
    let delta = i128::from(target_addr as u64) - i128::from(pc as u64);
    let word_delta = delta >> 2;
    if word_delta < i128::from(AARCH64_IMM19_MIN_WORDS)
        || word_delta > i128::from(AARCH64_IMM19_MAX_WORDS)
    {
        return Err(RelocError::RangeOverflow { kind: "aarch64 branch19", delta });
    }
    let dst = get_patch_slice(code, inst_offset, AARCH64_INST_WIDTH)?;
    let orig = u32::from_le_bytes([dst[0], dst[1], dst[2], dst[3]]);
    let imm19 = ((word_delta as i32 as u32) << AARCH64_IMM19_SHIFT) & AARCH64_IMM19_MASK;
    let patched = (orig & !AARCH64_IMM19_MASK) | imm19;
    dst.copy_from_slice(&patched.to_le_bytes());
    Ok(())
}

/// Patches the signed 21-bit 4 KiB page displacement (`immlo` in `[30:29]`, `immhi` in `[23:5]`,
/// `±4 GiB`) of an AArch64 `ADRP Xd, label` instruction at `offset`, preserving bit 31 (`op`),
/// opcode bits `[28:24]`, and destination register `Rd` (`[4:0]`).
///
/// Computes `Page(target_addr) - Page(base_addr + offset)` where `Page(x) = x & !0xFFF`, matching
/// ELF `R_AARCH64_ADR_PREL_PG_HI21`, Mach-O `ARM64_RELOC_PAGE21`, and Cranelift/LLVM `ADRP`
/// relocations. Pair with [`patch_aarch64_add_lo12`] to materialize full byte-granular addresses.
///
/// # Errors
/// Returns [`RelocError::OutOfBounds`] if `offset + 4 > buf.len()`,
/// [`RelocError::UnalignedAddress`] if `base_addr + offset` is not 4-byte aligned, or
/// [`RelocError::RangeOverflow`] if the page delta exceeds `[-4 GiB, +4 GiB - 4 KiB]`.
pub fn patch_aarch64_adrp(
    buf: &mut [u8],
    offset: usize,
    base_addr: usize,
    target_addr: usize,
) -> Result<(), RelocError> {
    let pc = base_addr.wrapping_add(offset);
    if pc & 3 != 0 {
        return Err(RelocError::UnalignedAddress { kind: "aarch64 adrp", pc, target: target_addr });
    }
    let pc_page = i128::from((pc as u64) & AARCH64_PAGE_MASK);
    let target_page = i128::from((target_addr as u64) & AARCH64_PAGE_MASK);
    let byte_delta = target_page - pc_page;
    let page_delta = byte_delta >> AARCH64_PAGE_SHIFT;
    if page_delta < i128::from(AARCH64_ADRP_MIN_PAGES)
        || page_delta > i128::from(AARCH64_ADRP_MAX_PAGES)
    {
        return Err(RelocError::RangeOverflow { kind: "aarch64 adrp", delta: byte_delta });
    }
    let dst = get_patch_slice(buf, offset, AARCH64_INST_WIDTH)?;
    let orig = u32::from_le_bytes([dst[0], dst[1], dst[2], dst[3]]);
    let imm21 = (page_delta as i32 as u32) & AARCH64_ADRP_IMM21_MASK;
    let immlo = (imm21 & 0b11) << AARCH64_ADRP_IMMLO_SHIFT;
    let immhi = ((imm21 >> 2) << AARCH64_ADRP_IMMHI_SHIFT) & AARCH64_ADRP_IMMHI_MASK;
    let patched = (orig & !AARCH64_ADRP_IMM_MASK) | immlo | immhi;
    dst.copy_from_slice(&patched.to_le_bytes());
    Ok(())
}

/// Patches the unsigned 12-bit page offset (`imm12` in bits `[21:10]`, `target_addr & 0xFFF`) of
/// an AArch64 `ADD Xd, Xn, #imm12` instruction at `offset`, preserving all opcode, shift, `Rn`,
/// and `Rd` bits.
///
/// Matches ELF `R_AARCH64_ADD_ABS_LO12_NC` and Mach-O `ARM64_RELOC_PAGEOFF12`. Pair with
/// [`patch_aarch64_adrp`] to form arbitrary PC-relative symbol addresses within `±4 GiB`.
///
/// # Errors
/// Returns [`RelocError::OutOfBounds`] if `offset + 4 > buf.len()`.
pub fn patch_aarch64_add_lo12(
    buf: &mut [u8],
    offset: usize,
    target_addr: usize,
) -> Result<(), RelocError> {
    let dst = get_patch_slice(buf, offset, AARCH64_INST_WIDTH)?;
    let orig = u32::from_le_bytes([dst[0], dst[1], dst[2], dst[3]]);
    let lo12 = ((target_addr as u32) & AARCH64_IMM12_VALUE_MASK) << AARCH64_IMM12_SHIFT;
    let patched = (orig & !AARCH64_IMM12_MASK) | lo12;
    dst.copy_from_slice(&patched.to_le_bytes());
    Ok(())
}

/// Patches a 4-instruction AArch64 `MOVZ`/`MOVK`/`MOVK`/`MOVK` sequence (`16` bytes starting at
/// `offset`) with the four 16-bit chunks of `target_addr` (`[15:0]`, `[31:16]`, `[47:32]`,
/// `[63:48]`), preserving each instruction's opcode (`sf`/`opc`), `hw` shift bits (`[22:21]`), and
/// destination register `Rd` (`[4:0]`).
///
/// Matches Cranelift/LLVM absolute 64-bit wide-immediate materialization (`MOVW_UABS_G0_NC`..`G3`).
///
/// # Errors
/// Returns [`RelocError::OutOfBounds`] if `offset + 16 > buf.len()` (without mutating `buf`).
pub fn patch_aarch64_movz_movk_64(
    buf: &mut [u8],
    offset: usize,
    target_addr: usize,
) -> Result<(), RelocError> {
    let dst = get_patch_slice(buf, offset, AARCH64_MOVZ_MOVK_64_WIDTH)?;
    let target = target_addr as u64;
    for i in 0..AARCH64_MOVZ_MOVK_64_COUNT {
        let off = i * AARCH64_INST_WIDTH;
        let orig = u32::from_le_bytes([dst[off], dst[off + 1], dst[off + 2], dst[off + 3]]);
        let imm16 = ((target >> (i * 16)) & AARCH64_MOV_IMM16_VALUE_MASK) as u32;
        let patched = (orig & !AARCH64_MOV_IMM16_MASK) | (imm16 << AARCH64_MOV_IMM16_SHIFT);
        dst[off..off + AARCH64_INST_WIDTH].copy_from_slice(&patched.to_le_bytes());
    }
    Ok(())
}

/// Patches a 64-bit little-endian absolute target address (`target_addr + addend`) at `offset`
/// (for `x86_64` `MOVABS r64, imm64`, AArch64 literal-pool veneers, and jump tables).
///
/// # Errors
/// Returns [`RelocError::OutOfBounds`] if `offset + 8 > code.len()`.
pub fn patch_abs64(
    code: &mut [u8],
    offset: usize,
    target_addr: usize,
    addend: i64,
) -> Result<(), RelocError> {
    let dst = get_patch_slice(code, offset, ABS64_WIDTH)?;
    let resolved = (target_addr as u64).wrapping_add(addend as u64);
    dst.copy_from_slice(&resolved.to_le_bytes());
    Ok(())
}

/// Patches the 21-bit signed even PC-relative displacement (`±1 MiB`, `imm[20|10:1|11|19:12]`
/// in bits `[31:12]`) of a RISC-V J-type `JAL rd, imm` instruction at `offset`, preserving `rd`
/// (`[11:7]`) and `opcode` (`[6:0]`).
///
/// Matches ELF `R_RISCV_JAL` and Cranelift RISC-V direct call/jump relocations.
///
/// # Errors
/// Returns [`RelocError::OutOfBounds`] if `offset + 4 > buf.len()`,
/// [`RelocError::UnalignedAddress`] if `base_addr + offset` or `target_addr` is odd (not 2-byte
/// aligned), or [`RelocError::RangeOverflow`] if the displacement lies outside
/// `[-1 MiB, +1 MiB - 2]`.
pub fn patch_riscv64_jal(
    buf: &mut [u8],
    offset: usize,
    base_addr: usize,
    target_addr: usize,
) -> Result<(), RelocError> {
    let pc = base_addr.wrapping_add(offset);
    if (pc | target_addr) & 1 != 0 {
        return Err(RelocError::UnalignedAddress { kind: "riscv64 jal", pc, target: target_addr });
    }
    let delta = i128::from(target_addr as u64) - i128::from(pc as u64);
    if delta < i128::from(RISCV_JAL_MIN_BYTES) || delta > i128::from(RISCV_JAL_MAX_BYTES) {
        return Err(RelocError::RangeOverflow { kind: "riscv64 jal", delta });
    }
    let dst = get_patch_slice(buf, offset, RISCV_INST_WIDTH)?;
    let orig = u32::from_le_bytes([dst[0], dst[1], dst[2], dst[3]]);
    let imm = (delta as i32) as u32;
    let bit20 = ((imm >> 20) & 1) << RISCV_JAL_BIT20_SHIFT;
    let bits10_1 = ((imm >> 1) & RISCV_JAL_BITS10_1_MASK) << RISCV_JAL_BITS10_1_SHIFT;
    let bit11 = ((imm >> 11) & 1) << RISCV_JAL_BIT11_SHIFT;
    let bits19_12 = ((imm >> 12) & RISCV_JAL_BITS19_12_MASK) << RISCV_JAL_BITS19_12_SHIFT;
    let encoded_imm = bit20 | bits10_1 | bit11 | bits19_12;
    let patched = (orig & !RISCV_JAL_IMM_MASK) | encoded_imm;
    dst.copy_from_slice(&patched.to_le_bytes());
    Ok(())
}

/// Patches a 2-instruction (`8`-byte) RISC-V PC-relative `AUIPC rd, hi20` + `ADDI rd2, rs1, lo12`
/// (or `AUIPC` + `JALR`/`LD` I-type) sequence starting at `offset` for `target_addr` relative to
/// `base_addr + offset`.
///
/// Compensates for 12-bit signed immediate sign extension in the second instruction (`hi20 =
/// (delta + 0x800) >> 12`, `lo12 = delta - (hi20 << 12)`) and preserves `AUIPC` bits `[11:0]`
/// (`rd`, `opcode`) and `ADDI` bits `[19:0]` (`rs1`, `funct3`, `rd`, `opcode`).
///
/// # Errors
/// Returns [`RelocError::OutOfBounds`] if `offset + 8 > buf.len()` (without mutating `buf`),
/// [`RelocError::UnalignedAddress`] if `base_addr + offset` is odd, or
/// [`RelocError::RangeOverflow`] if `target_addr - (base_addr + offset)` lies outside the exact
/// `AUIPC + ADDI` signed reach `[-0x8000_0800, +0x7FFF_F7FF]`.
pub fn patch_riscv64_auipc_addi(
    buf: &mut [u8],
    offset: usize,
    base_addr: usize,
    target_addr: usize,
) -> Result<(), RelocError> {
    let pc = base_addr.wrapping_add(offset);
    if pc & 1 != 0 {
        return Err(RelocError::UnalignedAddress {
            kind: "riscv64 auipc+addi",
            pc,
            target: target_addr,
        });
    }
    let delta = i128::from(target_addr as u64) - i128::from(pc as u64);
    if delta < i128::from(RISCV_AUIPC_ADDI_MIN_BYTES)
        || delta > i128::from(RISCV_AUIPC_ADDI_MAX_BYTES)
    {
        return Err(RelocError::RangeOverflow { kind: "riscv64 auipc+addi", delta });
    }
    let dst = get_patch_slice(buf, offset, RISCV_PAIR_WIDTH)?;
    let hi20 = (delta + RISCV_LO12_SIGN_BIAS) >> RISCV_HI20_SHIFT;
    let lo12 = delta - (hi20 << RISCV_HI20_SHIFT);

    let orig_auipc = u32::from_le_bytes([dst[0], dst[1], dst[2], dst[3]]);
    let hi_field = ((hi20 as i32 as u32) & RISCV_HI20_VALUE_MASK) << RISCV_HI20_SHIFT;
    let patched_auipc = (orig_auipc & !RISCV_HI20_MASK) | hi_field;

    let orig_addi = u32::from_le_bytes([dst[4], dst[5], dst[6], dst[7]]);
    let lo_field = ((lo12 as i32 as u32) & RISCV_LO12_VALUE_MASK) << RISCV_LO12_SHIFT;
    let patched_addi = (orig_addi & !RISCV_LO12_MASK) | lo_field;

    dst[0..RISCV_INST_WIDTH].copy_from_slice(&patched_auipc.to_le_bytes());
    dst[RISCV_INST_WIDTH..RISCV_PAIR_WIDTH].copy_from_slice(&patched_addi.to_le_bytes());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn x86_64_rel32_forward_backward_and_overflow() {
        let mut buf = [0xE8_u8, 0, 0, 0, 0, 0xC3];
        patch_x86_64_rel32(&mut buf, 1, 0x1000, 0x1040).expect("forward rel32");
        assert_eq!(i32::from_le_bytes([buf[1], buf[2], buf[3], buf[4]]), 0x3B);

        patch_x86_64_rel32(&mut buf, 1, 0x1040, 0x1000).expect("backward rel32");
        assert_eq!(i32::from_le_bytes([buf[1], buf[2], buf[3], buf[4]]), -0x45);

        let over = patch_x86_64_rel32(&mut buf, 1, 0x1000, 0x1_0000_1000);
        assert!(matches!(over, Err(RelocError::RangeOverflow { .. })));

        let oob = patch_x86_64_rel32(&mut buf, 4, 0x1000, 0x1010);
        assert!(matches!(oob, Err(RelocError::OutOfBounds { offset: 4, width: 4, buf_len: 6 })));
    }

    #[test]
    fn aarch64_branch26_branch19_and_abs64_roundtrip() {
        let mut code = 0x9400_0000_u32.to_le_bytes(); // BL #0
        patch_aarch64_branch26(&mut code, 0, 0x2000, 0x2080).expect("forward BL");
        let word = u32::from_le_bytes(code);
        assert_eq!(word >> 26, 0b100101, "BL opcode bits preserved");
        assert_eq!(word & AARCH64_IMM26_MASK, 32);

        patch_aarch64_branch26(&mut code, 0, 0x2080, 0x2000).expect("backward BL");
        let back = u32::from_le_bytes(code);
        assert_eq!(back >> 26, 0b100101);
        assert_eq!(back & AARCH64_IMM26_MASK, (-32_i32 as u32) & AARCH64_IMM26_MASK);

        assert!(matches!(
            patch_aarch64_branch26(&mut code, 0, 0x2000, 0x2002),
            Err(RelocError::UnalignedAddress { .. })
        ));
        assert!(matches!(
            patch_aarch64_branch26(&mut code, 0, 0x2000, 0x1000_2000),
            Err(RelocError::RangeOverflow { .. })
        ));

        let mut bcond = 0x5400_0000_u32.to_le_bytes(); // B.EQ #0
        patch_aarch64_branch19(&mut bcond, 0, 0x4000, 0x3FF0).expect("backward B.EQ");
        let bword = u32::from_le_bytes(bcond);
        assert_eq!(bword & 0xF, 0, "condition EQ preserved");
        assert_eq!((bword >> 5) & ((1 << 19) - 1), (-4_i32 as u32) & ((1 << 19) - 1));

        let mut abs = [0_u8; 10];
        patch_abs64(&mut abs, 2, 0xDEAD_BEEF_1000, 0x20).expect("abs64");
        assert_eq!(u64::from_le_bytes(abs[2..10].try_into().unwrap()), 0xDEAD_BEEF_1020);
    }

    #[test]
    fn aarch64_adrp_and_add_lo12_roundtrip_range_and_preservation() {
        // `ADRP X7, #0` (0x9000_0007) followed by `ADD X7, X7, #0` (0x9100_00E7).
        let adrp_template: u32 = 0x9000_0007;
        let add_template: u32 = 0x9100_00E7;
        let mut pair = [0_u8; 8];
        pair[0..4].copy_from_slice(&adrp_template.to_le_bytes());
        pair[4..8].copy_from_slice(&add_template.to_le_bytes());

        // Forward page delta (+5 pages) with unaligned byte target `0x1000_5ABC`.
        let base_addr = 0x1000_0004_usize;
        let target_addr = 0x1000_5ABC_usize;
        patch_aarch64_adrp(&mut pair, 0, base_addr, target_addr).expect("forward adrp");
        patch_aarch64_add_lo12(&mut pair, 4, target_addr).expect("add lo12");

        let adrp_word = u32::from_le_bytes(pair[0..4].try_into().unwrap());
        assert_eq!(adrp_word & !AARCH64_ADRP_IMM_MASK, adrp_template, "ADRP opcode/Rd preserved");
        let immlo = (adrp_word >> AARCH64_ADRP_IMMLO_SHIFT) & 0b11;
        let immhi = (adrp_word >> AARCH64_ADRP_IMMHI_SHIFT) & ((1 << 19) - 1);
        let raw_imm21 = (immhi << 2) | immlo;
        let signed_pages = ((raw_imm21 as i32) << 11) >> 11;
        assert_eq!(signed_pages, 5);

        let add_word = u32::from_le_bytes(pair[4..8].try_into().unwrap());
        assert_eq!(add_word & !AARCH64_IMM12_MASK, add_template, "ADD opcode/Rn/Rd preserved");
        let lo12 = (add_word >> AARCH64_IMM12_SHIFT) & AARCH64_IMM12_VALUE_MASK;
        assert_eq!(lo12, 0xABC);

        // Verify simulated execution reconstructs exact target address.
        let adrp_result = ((base_addr as u64) & AARCH64_PAGE_MASK)
            .wrapping_add(((signed_pages as i64) << AARCH64_PAGE_SHIFT) as u64);
        assert_eq!(adrp_result.wrapping_add(u64::from(lo12)), target_addr as u64);

        // Backward page delta (-1 page) and exact ±4 GiB range boundaries.
        patch_aarch64_adrp(&mut pair, 0, 0x2_0000_5000, 0x2_0000_4003).expect("backward -1 page");
        let neg_word = u32::from_le_bytes(pair[0..4].try_into().unwrap());
        let neg_imm21 = (((neg_word >> 5) & ((1 << 19) - 1)) << 2) | ((neg_word >> 29) & 0b11);
        assert_eq!(((neg_imm21 as i32) << 11) >> 11, -1);

        let pc_hi = 0x2_0000_0000_usize;
        patch_aarch64_adrp(&mut pair, 0, pc_hi, pc_hi + 0xFFFF_F000).expect("max +4GiB-4KiB");
        patch_aarch64_adrp(&mut pair, 0, pc_hi, pc_hi - 0x1_0000_0000).expect("min -4GiB");
        assert!(matches!(
            patch_aarch64_adrp(&mut pair, 0, pc_hi, pc_hi + 0x1_0000_0000),
            Err(RelocError::RangeOverflow { kind: "aarch64 adrp", .. })
        ));
        assert!(matches!(
            patch_aarch64_adrp(&mut pair, 0, pc_hi, pc_hi - 0x1_0000_1000),
            Err(RelocError::RangeOverflow { kind: "aarch64 adrp", .. })
        ));
        assert!(matches!(
            patch_aarch64_adrp(&mut pair, 0, 0x2002, 0x3000),
            Err(RelocError::UnalignedAddress { kind: "aarch64 adrp", .. })
        ));
        assert!(matches!(
            patch_aarch64_adrp(&mut pair, 8, 0x2000, 0x3000),
            Err(RelocError::OutOfBounds { offset: 8, width: 4, buf_len: 8 })
        ));
        assert!(matches!(
            patch_aarch64_add_lo12(&mut pair, 6, 0x3123),
            Err(RelocError::OutOfBounds { offset: 6, width: 4, buf_len: 8 })
        ));
    }

    #[test]
    fn aarch64_movz_movk_64_roundtrip_preservation_and_bounds() {
        // `movz x16, #0`; `movk x16, #0, lsl #16`; `movk x16, #0, lsl #32`; `movk x16, #0, lsl #48`
        let templates: [u32; 4] = [0xD280_0010, 0xF2A0_0010, 0xF2C0_0010, 0xF2E0_0010];
        let mut buf = [0_u8; 20];
        for (i, inst) in templates.iter().enumerate() {
            buf[4 + i * 4..8 + i * 4].copy_from_slice(&inst.to_le_bytes());
        }
        let target: usize = 0x1234_5678_9ABC_DEF1;
        patch_aarch64_movz_movk_64(&mut buf, 4, target).expect("patch movz/movk64");

        let mut reconstructed: u64 = 0;
        for (i, &tmpl) in templates.iter().enumerate() {
            let word = u32::from_le_bytes(buf[4 + i * 4..8 + i * 4].try_into().unwrap());
            assert_eq!(word & !AARCH64_MOV_IMM16_MASK, tmpl, "inst {i} opcode/hw/Rd preserved");
            let imm16 = u64::from((word >> AARCH64_MOV_IMM16_SHIFT) & 0xFFFF);
            reconstructed |= imm16 << (i * 16);
        }
        assert_eq!(reconstructed, target as u64);

        // Out-of-bounds must fail closed without mutating any byte.
        let mut short = [0xAA_u8; 15];
        assert!(matches!(
            patch_aarch64_movz_movk_64(&mut short, 0, target),
            Err(RelocError::OutOfBounds { offset: 0, width: 16, buf_len: 15 })
        ));
        assert!(short.iter().all(|&b| b == 0xAA));
    }

    fn decode_riscv64_jal_imm(word: u32) -> i32 {
        let bit20 = (word >> RISCV_JAL_BIT20_SHIFT) & 1;
        let bits10_1 = (word >> RISCV_JAL_BITS10_1_SHIFT) & RISCV_JAL_BITS10_1_MASK;
        let bit11 = (word >> RISCV_JAL_BIT11_SHIFT) & 1;
        let bits19_12 = (word >> RISCV_JAL_BITS19_12_SHIFT) & RISCV_JAL_BITS19_12_MASK;
        let raw21 = (bit20 << 20) | (bits19_12 << 12) | (bit11 << 11) | (bits10_1 << 1);
        ((raw21 as i32) << 11) >> 11
    }

    fn eval_riscv64_auipc_addi(pc: u64, auipc: u32, addi: u32) -> u64 {
        let hi = i64::from((auipc & RISCV_HI20_MASK) as i32);
        let lo = i64::from((addi as i32) >> RISCV_LO12_SHIFT);
        pc.wrapping_add(hi as u64).wrapping_add(lo as u64)
    }

    #[test]
    fn riscv64_jal_roundtrip_range_alignment_and_preservation() {
        // `jal ra, #0` (rd = x1, opcode = 0x6F => 0x0000_00EF).
        let jal_ra_template: u32 = 0x0000_00EF;
        let mut buf = [0_u8; 8];
        let base_addr = 0x1_0000_0000_usize;
        let offset = 4_usize;
        let pc = base_addr + offset;

        for delta in [
            0_i64,
            2,
            4,
            -2,
            -4,
            0x000A_BCDE,
            -0x000A_BCDE,
            RISCV_JAL_MAX_BYTES,
            RISCV_JAL_MIN_BYTES,
        ] {
            buf[offset..offset + 4].copy_from_slice(&jal_ra_template.to_le_bytes());
            let target = pc.wrapping_add_signed(delta as isize);
            patch_riscv64_jal(&mut buf, offset, base_addr, target).expect("valid jal delta");
            let word = u32::from_le_bytes(buf[offset..offset + 4].try_into().unwrap());
            assert_eq!(word & !RISCV_JAL_IMM_MASK, jal_ra_template, "rd/opcode preserved");
            assert_eq!(i64::from(decode_riscv64_jal_imm(word)), delta, "jal imm roundtrip");
        }

        // Out-of-range boundaries (+1 MiB and -1 MiB - 2) must fail closed.
        assert!(matches!(
            patch_riscv64_jal(&mut buf, offset, base_addr, pc + (1 << 20)),
            Err(RelocError::RangeOverflow { kind: "riscv64 jal", .. })
        ));
        assert!(matches!(
            patch_riscv64_jal(&mut buf, offset, base_addr, pc - (1 << 20) - 2),
            Err(RelocError::RangeOverflow { kind: "riscv64 jal", .. })
        ));
        // Odd PC or odd target fails with UnalignedAddress.
        assert!(matches!(
            patch_riscv64_jal(&mut buf, offset, base_addr, pc + 1),
            Err(RelocError::UnalignedAddress { kind: "riscv64 jal", .. })
        ));
        assert!(matches!(
            patch_riscv64_jal(&mut buf, 1, base_addr, pc + 4),
            Err(RelocError::UnalignedAddress { kind: "riscv64 jal", .. })
        ));
        // Out-of-bounds fails closed.
        assert!(matches!(
            patch_riscv64_jal(&mut buf, 6, base_addr, base_addr + 6),
            Err(RelocError::OutOfBounds { offset: 6, width: 4, buf_len: 8 })
        ));
    }

    #[test]
    fn riscv64_auipc_addi_roundtrip_sign_comp_range_alignment_and_preservation() {
        // `auipc t0, 0` (rd=x5, op=0x17 => 0x0000_0297)
        // `addi t0, t0, 0` (rd=x5, funct3=0, rs1=x5, op=0x13 => 0x0002_8293)
        let auipc_tmpl: u32 = 0x0000_0297;
        let addi_tmpl: u32 = 0x0002_8293;
        let base_addr = 0x2_0000_0000_usize;
        let offset = 4_usize;
        let pc = base_addr + offset;
        let mut buf = [0_u8; 16];

        // Include positive/negative lo12 sign-extension boundary transitions and exact extremes.
        for delta in [
            0_i64,
            1,
            -1,
            0x7FF,
            0x800,
            0xFFF,
            0x1800,
            -0x7FF,
            -0x800,
            -0x801,
            -0x1801,
            0x1234_5ABC,
            -0x1234_5ABC,
            RISCV_AUIPC_ADDI_MAX_BYTES,
            RISCV_AUIPC_ADDI_MIN_BYTES,
        ] {
            buf[offset..offset + 4].copy_from_slice(&auipc_tmpl.to_le_bytes());
            buf[offset + 4..offset + 8].copy_from_slice(&addi_tmpl.to_le_bytes());
            let target = pc.wrapping_add_signed(delta as isize);
            patch_riscv64_auipc_addi(&mut buf, offset, base_addr, target)
                .expect("valid auipc+addi delta");

            let auipc = u32::from_le_bytes(buf[offset..offset + 4].try_into().unwrap());
            let addi = u32::from_le_bytes(buf[offset + 4..offset + 8].try_into().unwrap());
            assert_eq!(auipc & !RISCV_HI20_MASK, auipc_tmpl, "auipc rd/opcode preserved");
            assert_eq!(addi & !RISCV_LO12_MASK, addi_tmpl, "addi rs1/funct3/rd/opcode preserved");
            assert_eq!(
                eval_riscv64_auipc_addi(pc as u64, auipc, addi),
                target as u64,
                "simulated auipc+addi must reconstruct exact target for delta={delta:#x}"
            );
        }

        // `+0x7FFF_F800` would overflow signed 20-bit hi20 after +0x800 sign-extension carry!
        assert!(matches!(
            patch_riscv64_auipc_addi(&mut buf, offset, base_addr, pc + 0x7FFF_F800),
            Err(RelocError::RangeOverflow { kind: "riscv64 auipc+addi", .. })
        ));
        assert!(matches!(
            patch_riscv64_auipc_addi(&mut buf, offset, base_addr, pc - 0x8000_0801),
            Err(RelocError::RangeOverflow { kind: "riscv64 auipc+addi", .. })
        ));
        // Odd PC fails closed; odd target is allowed (already covered by delta = 1/-1 above).
        assert!(matches!(
            patch_riscv64_auipc_addi(&mut buf, 1, base_addr, pc + 8),
            Err(RelocError::UnalignedAddress { kind: "riscv64 auipc+addi", .. })
        ));
        // Out-of-bounds fails closed without mutating any byte.
        let mut short = [0x55_u8; 7];
        assert!(matches!(
            patch_riscv64_auipc_addi(&mut short, 0, base_addr, base_addr + 0x100),
            Err(RelocError::OutOfBounds { offset: 0, width: 8, buf_len: 7 })
        ));
        assert!(short.iter().all(|&b| b == 0x55));
    }
}
