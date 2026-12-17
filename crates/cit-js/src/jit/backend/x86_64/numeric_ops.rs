//! x86-64 Tier-1 Copy-and-Patch numeric, bitwise, float64, comparison, and register
//! immediate/hole emitters (`boajit::jit::backend::x86_64::numeric_ops`).

use super::*;

pub(super) fn emit_ovf_arith(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
) -> Result<(), BackendError> {
    let mut op0 = node.operands()[0];
    let mut op1 = node.operands()[1];
    let is_comm = matches!(node.op, OpCode::AddI32Ovf | OpCode::MulI32Ovf);
    if is_comm && ctx.reg_cache.eax == Some(op1) && ctx.reg_cache.eax != Some(op0) {
        std::mem::swap(&mut op0, &mut op1);
    }
    if ctx.reg_cache.eax != Some(op0) {
        emit_load_r32(ctx.code, RAX, slot_disp(ctx.slot, op0)?);
    }
    if let Some(ConstValue::I32(imm)) = ctx.func.const_value(op1) {
        match node.op {
            OpCode::AddI32Ovf => {
                if (-128..=127).contains(&imm) {
                    ctx.code.extend_from_slice(&[0x83, 0xC0, imm as u8]);
                } else {
                    ctx.code.push(0x05);
                    ctx.code.extend_from_slice(&(imm as u32).to_le_bytes());
                }
            }
            OpCode::SubI32Ovf => {
                if (-128..=127).contains(&imm) {
                    ctx.code.extend_from_slice(&[0x83, 0xE8, imm as u8]);
                } else {
                    ctx.code.push(0x2D);
                    ctx.code.extend_from_slice(&(imm as u32).to_le_bytes());
                }
            }
            OpCode::MulI32Ovf => {
                if (-128..=127).contains(&imm) {
                    ctx.code.extend_from_slice(&[0x6B, 0xC0, imm as u8]);
                } else {
                    ctx.code.extend_from_slice(&[0x69, 0xC0]);
                    ctx.code.extend_from_slice(&(imm as u32).to_le_bytes());
                }
            }
            _ => unreachable!(),
        }
    } else if op0 == op1 {
        match node.op {
            OpCode::AddI32Ovf => ctx.code.extend_from_slice(&[0x01, 0xC0]),
            OpCode::SubI32Ovf => ctx.code.extend_from_slice(&[0x29, 0xC0]),
            OpCode::MulI32Ovf => ctx.code.extend_from_slice(&[0x0F, 0xAF, 0xC0]),
            _ => unreachable!(),
        }
    } else {
        let disp = slot_disp(ctx.slot, op1)?;
        match node.op {
            OpCode::AddI32Ovf => emit_rsp_mem(ctx.code, 0x03, RAX, disp),
            OpCode::SubI32Ovf => emit_rsp_mem(ctx.code, 0x2B, RAX, disp),
            OpCode::MulI32Ovf => emit_rsp_mem_2byte(ctx.code, 0x0F, 0xAF, RAX, disp),
            _ => unreachable!(),
        }
    }
    if !ctx.func.is_overflow_proven(iv) {
        let site = emit_jo_placeholder(ctx.code);
        ctx.record_bail(site, crate::jit::deopt::DeoptKind::Overflow);
    }
    if !ctx.can_elide_store(iv) {
        emit_store_r32(ctx.code, RAX, slot_disp(ctx.slot, iv)?);
    }
    ctx.reg_cache.eax = Some(iv);
    Ok(())
}

pub(super) fn emit_f64_arith(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
) -> Result<(), BackendError> {
    let opcode2 = match node.op {
        OpCode::AddF64 => 0x58,
        OpCode::MulF64 => 0x59,
        OpCode::SubF64 => 0x5C,
        OpCode::DivF64 => 0x5E,
        _ => unreachable!(),
    };
    let mut op0 = node.operands()[0];
    let mut op1 = node.operands()[1];
    let is_comm = matches!(node.op, OpCode::AddF64 | OpCode::MulF64);
    if is_comm && ctx.reg_cache.xmm0 == Some(op1) && ctx.reg_cache.xmm0 != Some(op0) {
        std::mem::swap(&mut op0, &mut op1);
    }
    if ctx.reg_cache.xmm0 != Some(op0) {
        emit_load_xmm(ctx.code, XMM0, slot_disp(ctx.slot, op0)?);
    }
    if op0 == op1 {
        ctx.code.push(0xF2);
        ctx.code.push(0x0F);
        ctx.code.push(opcode2);
        ctx.code.push(0xC0);
    } else {
        emit_rsp_mem_xmm(ctx.code, opcode2, XMM0, slot_disp(ctx.slot, op1)?);
    }
    if !ctx.can_elide_store(iv) {
        emit_store_xmm(ctx.code, XMM0, slot_disp(ctx.slot, iv)?);
    }
    ctx.reg_cache.xmm0 = Some(iv);
    Ok(())
}

pub(super) fn emit_mod_f64(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
) -> Result<(), BackendError> {
    const FMOD_CALL_FRAME: u32 = 8;
    if ctx.reg_cache.xmm0 != Some(node.operands()[0]) {
        emit_load_xmm(ctx.code, XMM0, slot_disp(ctx.slot, node.operands()[0])?);
    }
    emit_load_xmm(ctx.code, XMM1, slot_disp(ctx.slot, node.operands()[1])?);
    emit_sub_rsp_imm32(ctx.code, FMOD_CALL_FRAME);
    emit_movabs_rax_hole(
        ctx.code,
        ctx.holes,
        "fmod_rt_helper_addr",
        crate::value::boajit_rt_fmod as *const () as usize as u64,
    )?;
    emit_call_rax(ctx.code);
    emit_add_rsp_imm32(ctx.code, FMOD_CALL_FRAME);
    emit_store_xmm(ctx.code, XMM0, slot_disp(ctx.slot, iv)?);
    ctx.reg_cache.invalidate();
    ctx.reg_cache.xmm0 = Some(iv);
    Ok(())
}

pub(super) fn emit_math_unary_f64(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
) -> Result<(), BackendError> {
    const MATH_CALL_FRAME: u32 = 8;
    emit_load_r32(ctx.code, RDI, slot_disp(ctx.slot, node.operands()[0])?);
    if ctx.reg_cache.xmm0 != Some(node.operands()[1]) {
        emit_load_xmm(ctx.code, XMM0, slot_disp(ctx.slot, node.operands()[1])?);
    }
    emit_sub_rsp_imm32(ctx.code, MATH_CALL_FRAME);
    emit_movabs_rax_hole(
        ctx.code,
        ctx.holes,
        "math_unary_rt_helper_addr",
        crate::value::boajit_rt_math_unary as *const () as usize as u64,
    )?;
    emit_call_rax(ctx.code);
    emit_add_rsp_imm32(ctx.code, MATH_CALL_FRAME);
    emit_store_xmm(ctx.code, XMM0, slot_disp(ctx.slot, iv)?);
    ctx.reg_cache.invalidate();
    ctx.reg_cache.xmm0 = Some(iv);
    Ok(())
}

pub(super) fn emit_math_binary_f64(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
) -> Result<(), BackendError> {
    const MATH_CALL_FRAME: u32 = 8;
    emit_load_r32(ctx.code, RDI, slot_disp(ctx.slot, node.operands()[0])?);
    if ctx.reg_cache.xmm0 != Some(node.operands()[1]) {
        emit_load_xmm(ctx.code, XMM0, slot_disp(ctx.slot, node.operands()[1])?);
    }
    emit_load_xmm(ctx.code, XMM1, slot_disp(ctx.slot, node.operands()[2])?);
    emit_sub_rsp_imm32(ctx.code, MATH_CALL_FRAME);
    emit_movabs_rax_hole(
        ctx.code,
        ctx.holes,
        "math_binary_rt_helper_addr",
        crate::value::boajit_rt_math_binary as *const () as usize as u64,
    )?;
    emit_call_rax(ctx.code);
    emit_add_rsp_imm32(ctx.code, MATH_CALL_FRAME);
    emit_store_xmm(ctx.code, XMM0, slot_disp(ctx.slot, iv)?);
    ctx.reg_cache.invalidate();
    ctx.reg_cache.xmm0 = Some(iv);
    Ok(())
}

pub(super) fn emit_f64_to_int32(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
) -> Result<(), BackendError> {
    const F64_TO_INT32_CALL_FRAME: u32 = 8;
    if ctx.reg_cache.xmm0 != Some(node.operands()[0]) {
        emit_load_xmm(ctx.code, XMM0, slot_disp(ctx.slot, node.operands()[0])?);
    }
    ctx.code.extend_from_slice(&[0xF2, 0x48, 0x0F, 0x2C, 0xC0]);
    ctx.code.extend_from_slice(&[0x48, 0xBA, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80]);
    ctx.code.extend_from_slice(&[0x48, 0x39, 0xD0]);
    let jne_site = emit_jcc_placeholder(ctx.code, 0x85);
    emit_sub_rsp_imm32(ctx.code, F64_TO_INT32_CALL_FRAME);
    emit_movabs_rax_hole(
        ctx.code,
        ctx.holes,
        "f64_to_int32_rt_helper_addr",
        crate::value::boajit_rt_f64_to_int32 as *const () as usize as u64,
    )?;
    emit_call_rax(ctx.code);
    emit_add_rsp_imm32(ctx.code, F64_TO_INT32_CALL_FRAME);
    let done_pos = ctx.code.len();
    let disp = i32::try_from(done_pos as i64 - (jne_site as i64 + 4))
        .map_err(|_| BackendError::UnsupportedShape("jne displacement exceeds rel32"))?;
    ctx.code[jne_site..jne_site + 4].copy_from_slice(&disp.to_le_bytes());
    ctx.code.extend_from_slice(&[0x89, 0xC0]);
    if !ctx.can_elide_store(iv) {
        emit_store_r32(ctx.code, RAX, slot_disp(ctx.slot, iv)?);
    }
    ctx.reg_cache.invalidate();
    ctx.reg_cache.eax = Some(iv);
    Ok(())
}

pub(super) fn emit_to_number_val(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
) -> Result<(), BackendError> {
    use crate::value::ValueTag;
    let src_val = node.operands()[0];
    let src_disp = slot_disp(ctx.slot, src_val)?;
    match ctx.func.value_type(src_val) {
        IrType::I32 => {
            ctx.code.push(0xBF);
            ctx.code.extend_from_slice(&(ValueTag::I32 as u32).to_le_bytes());
            emit_load_r32(ctx.code, RSI, src_disp);
            ctx.code.extend_from_slice(&[0x48, 0x63, 0xF6]); // movsxd rsi, esi
        }
        IrType::Bool => {
            ctx.code.push(0xBF);
            ctx.code.extend_from_slice(&(ValueTag::Bool as u32).to_le_bytes());
            emit_load_r32(ctx.code, RSI, src_disp);
        }
        IrType::F64 => {
            emit_load_xmm(ctx.code, XMM0, src_disp);
            emit_store_xmm(ctx.code, XMM0, slot_disp(ctx.slot, iv)?);
            ctx.reg_cache.xmm0 = Some(iv);
            ctx.reg_cache.eax = None;
            return Ok(());
        }
        IrType::Val | IrType::Ptr(_) => {
            emit_load_r64(ctx.code, RSI, src_disp);
            ctx.code.extend_from_slice(&[0x48, 0x83, 0xFE, 0x01]); // cmp rsi, 1
            let jb_obj = emit_jcc_placeholder(ctx.code, 0x87); // ja -> bail (Object needs ToPrimitive)
            ctx.record_bail(jb_obj, crate::jit::deopt::DeoptKind::TypeGuard);
            ctx.code.extend_from_slice(&[0x89, 0xF7]); // mov edi, esi
        }
    }
    let live_values = ctx.live_sets.get(&iv.0).cloned().unwrap_or_default();
    let code_offset = u32::try_from(ctx.code.len())
        .map_err(|_| BackendError::UnsupportedShape("emitted code exceeds u32 offset range"))?;
    ctx.stackmaps.push(StackMapRecord { code_offset, live_values });
    const CALL_FRAME: u32 = 8;
    emit_sub_rsp_imm32(ctx.code, CALL_FRAME);
    emit_movabs_rax_hole(
        ctx.code,
        ctx.holes,
        "to_number_val_rt_helper_addr",
        crate::value::boajit_rt_to_number as *const () as usize as u64,
    )?;
    emit_call_rax(ctx.code);
    emit_add_rsp_imm32(ctx.code, CALL_FRAME);
    emit_store_xmm(ctx.code, XMM0, slot_disp(ctx.slot, iv)?);
    ctx.reg_cache.invalidate();
    ctx.reg_cache.xmm0 = Some(iv);
    Ok(())
}

pub(super) fn emit_neg_f64(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
) -> Result<(), BackendError> {
    if ctx.reg_cache.xmm0 != Some(node.operands()[0]) {
        emit_load_xmm(ctx.code, XMM0, slot_disp(ctx.slot, node.operands()[0])?);
    }
    emit_movabs_r11_imm64(ctx.code, 0x8000_0000_0000_0000);
    emit_movq_xmm1_r11(ctx.code);
    ctx.code.extend_from_slice(&[0x66, 0x0F, 0x57, 0xC1]);
    if !ctx.can_elide_store(iv) {
        emit_store_xmm(ctx.code, XMM0, slot_disp(ctx.slot, iv)?);
    }
    ctx.reg_cache.xmm0 = Some(iv);
    ctx.reg_cache.eax = None;
    Ok(())
}

pub(super) fn emit_abs_f64(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
) -> Result<(), BackendError> {
    if ctx.reg_cache.xmm0 != Some(node.operands()[0]) {
        emit_load_xmm(ctx.code, XMM0, slot_disp(ctx.slot, node.operands()[0])?);
    }
    emit_movabs_r11_imm64(ctx.code, 0x7FFF_FFFF_FFFF_FFFF);
    emit_movq_xmm1_r11(ctx.code);
    ctx.code.extend_from_slice(&[0x66, 0x0F, 0x54, 0xC1]);
    if !ctx.can_elide_store(iv) {
        emit_store_xmm(ctx.code, XMM0, slot_disp(ctx.slot, iv)?);
    }
    ctx.reg_cache.xmm0 = Some(iv);
    ctx.reg_cache.eax = None;
    Ok(())
}

pub(super) fn emit_fround_f64(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
) -> Result<(), BackendError> {
    if ctx.reg_cache.xmm0 != Some(node.operands()[0]) {
        emit_load_xmm(ctx.code, XMM0, slot_disp(ctx.slot, node.operands()[0])?);
    }
    ctx.code.extend_from_slice(&[0xF2, 0x0F, 0x5A, 0xC0, 0xF3, 0x0F, 0x5A, 0xC0]);
    if !ctx.can_elide_store(iv) {
        emit_store_xmm(ctx.code, XMM0, slot_disp(ctx.slot, iv)?);
    }
    ctx.reg_cache.xmm0 = Some(iv);
    ctx.reg_cache.eax = None;
    Ok(())
}

pub(super) fn emit_sqrt_f64(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
) -> Result<(), BackendError> {
    if ctx.reg_cache.xmm0 != Some(node.operands()[0]) {
        emit_load_xmm(ctx.code, XMM0, slot_disp(ctx.slot, node.operands()[0])?);
    }
    ctx.code.extend_from_slice(&[0xF2, 0x0F, 0x51, 0xC0]);
    if !ctx.can_elide_store(iv) {
        emit_store_xmm(ctx.code, XMM0, slot_disp(ctx.slot, iv)?);
    }
    ctx.reg_cache.xmm0 = Some(iv);
    ctx.reg_cache.eax = None;
    Ok(())
}

pub(super) fn emit_clz32(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
) -> Result<(), BackendError> {
    if ctx.reg_cache.eax != Some(node.operands()[0]) {
        emit_load_r32(ctx.code, RAX, slot_disp(ctx.slot, node.operands()[0])?);
    }
    ctx.code.extend_from_slice(&[
        0x85, 0xC0, // test eax, eax
        0x75, 0x07, // jnz +7 (non_zero)
        0xB8, 0x20, 0x00, 0x00, 0x00, // mov eax, 32
        0xEB, 0x06, // jmp +6 (done)
        0x0F, 0xBD, 0xC0, // bsr eax, eax
        0x83, 0xF0, 0x1F, // xor eax, 31
    ]);
    if !ctx.can_elide_store(iv) {
        emit_store_r32(ctx.code, RAX, slot_disp(ctx.slot, iv)?);
    }
    ctx.reg_cache.eax = Some(iv);
    Ok(())
}

pub(super) fn emit_not_bool(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
) -> Result<(), BackendError> {
    if ctx.reg_cache.eax != Some(node.operands()[0]) {
        emit_load_r32(ctx.code, RAX, slot_disp(ctx.slot, node.operands()[0])?);
    }
    ctx.code.extend_from_slice(&[0x83, 0xF0, 0x01]);
    if !ctx.can_elide_store(iv) {
        emit_store_r32(ctx.code, RAX, slot_disp(ctx.slot, iv)?);
    }
    ctx.reg_cache.eax = Some(iv);
    Ok(())
}

pub(super) fn emit_not_f64(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
) -> Result<(), BackendError> {
    if ctx.reg_cache.xmm0 != Some(node.operands()[0]) {
        emit_load_xmm(ctx.code, XMM0, slot_disp(ctx.slot, node.operands()[0])?);
    }
    ctx.code.extend_from_slice(&[0x0F, 0x57, 0xC9]);
    ctx.code.extend_from_slice(&[0x66, 0x0F, 0x2E, 0xC1]);
    ctx.code.extend_from_slice(&[0x0F, 0x94, 0xC0]);
    ctx.code.extend_from_slice(&[0x0F, 0xB6, 0xC0]);
    emit_store_r32(ctx.code, RAX, slot_disp(ctx.slot, iv)?);
    ctx.reg_cache.eax = Some(iv);
    ctx.reg_cache.xmm0 = None;
    Ok(())
}

pub(super) fn emit_is_null(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
) -> Result<(), BackendError> {
    let op0 = node.operands()[0];
    let dst_disp = slot_disp(ctx.slot, iv)?;
    if !matches!(ctx.func.value_type(op0), IrType::Val | IrType::Ptr(_)) {
        emit_xor_eax_eax(ctx.code);
        emit_store_r32(ctx.code, RAX, dst_disp);
        ctx.reg_cache.eax = Some(iv);
        return Ok(());
    }
    let src_disp = slot_disp(ctx.slot, op0)?;
    if ctx.reg_cache.eax == Some(op0) {
    } else if ctx.reg_cache.rdi == Some(op0) {
        emit_mov_r64_r64(ctx.code, RAX, RDI);
    } else {
        emit_load_r64(ctx.code, RAX, src_disp);
    }
    ctx.code.extend_from_slice(&[0x48, 0x83, 0xF8, 0x01]);
    ctx.code.extend_from_slice(&[0x0F, 0x94, 0xC0]);
    ctx.code.extend_from_slice(&[0x0F, 0xB6, 0xC0]);
    emit_store_r32(ctx.code, RAX, dst_disp);
    ctx.reg_cache.eax = Some(iv);
    Ok(())
}

pub(super) fn emit_is_undefined(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
) -> Result<(), BackendError> {
    let op0 = node.operands()[0];
    let dst_disp = slot_disp(ctx.slot, iv)?;
    if !matches!(ctx.func.value_type(op0), IrType::Val | IrType::Ptr(_)) {
        emit_xor_eax_eax(ctx.code);
        emit_store_r32(ctx.code, RAX, dst_disp);
        ctx.reg_cache.eax = Some(iv);
        return Ok(());
    }
    let src_disp = slot_disp(ctx.slot, op0)?;
    if ctx.reg_cache.eax == Some(op0) {
    } else if ctx.reg_cache.rdi == Some(op0) {
        emit_mov_r64_r64(ctx.code, RAX, RDI);
    } else {
        emit_load_r64(ctx.code, RAX, src_disp);
    }
    ctx.code.extend_from_slice(&[0x48, 0x85, 0xC0]);
    ctx.code.extend_from_slice(&[0x0F, 0x94, 0xC0]);
    ctx.code.extend_from_slice(&[0x0F, 0xB6, 0xC0]);
    emit_store_r32(ctx.code, RAX, dst_disp);
    ctx.reg_cache.eax = Some(iv);
    Ok(())
}

pub(super) fn emit_is_null_or_undefined(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
) -> Result<(), BackendError> {
    let op0 = node.operands()[0];
    let dst_disp = slot_disp(ctx.slot, iv)?;
    if !matches!(ctx.func.value_type(op0), IrType::Val | IrType::Ptr(_)) {
        emit_xor_eax_eax(ctx.code);
        emit_store_r32(ctx.code, RAX, dst_disp);
        ctx.reg_cache.eax = Some(iv);
        return Ok(());
    }
    let src_disp = slot_disp(ctx.slot, op0)?;
    if ctx.reg_cache.eax == Some(op0) {
    } else if ctx.reg_cache.rdi == Some(op0) {
        emit_mov_r64_r64(ctx.code, RAX, RDI);
    } else {
        emit_load_r64(ctx.code, RAX, src_disp);
    }
    ctx.code.extend_from_slice(&[0x48, 0x83, 0xF8, 0x01]);
    ctx.code.extend_from_slice(&[0x0F, 0x96, 0xC0]);
    ctx.code.extend_from_slice(&[0x0F, 0xB6, 0xC0]);
    emit_store_r32(ctx.code, RAX, dst_disp);
    ctx.reg_cache.eax = Some(iv);
    Ok(())
}

fn emit_cmp_f64_regs_to_dst(ctx: &mut InstEmitCtx, dst_disp: i32) -> Result<(), BackendError> {
    ctx.code.extend_from_slice(&[0x66, 0x0f, 0x2e, 0xc1]); // ucomisd xmm0, xmm1
    let jp_nan = emit_jcc_placeholder(ctx.code, 0x8a);
    let jne_f64 = emit_jcc_placeholder(ctx.code, 0x85);
    emit_mov_eax_imm32(ctx.code, 1);
    let jmp_done = emit_jmp_placeholder(ctx.code);
    let false_pos = ctx.code.len();
    patch_disp32(ctx.code, jp_nan, false_pos)?;
    patch_disp32(ctx.code, jne_f64, false_pos)?;
    emit_xor_eax_eax(ctx.code);
    let done_pos = ctx.code.len();
    patch_disp32(ctx.code, jmp_done, done_pos)?;
    emit_store_r32(ctx.code, RAX, dst_disp);
    Ok(())
}

pub(super) fn emit_cmp_strict_val(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
) -> Result<(), BackendError> {
    let lhs_disp = slot_disp(ctx.slot, node.operands()[0])?;
    let rhs_disp = slot_disp(ctx.slot, node.operands()[1])?;
    let dst_disp = slot_disp(ctx.slot, iv)?;
    let ty0 = ctx.func.value_type(node.operands()[0]);
    let ty1 = ctx.func.value_type(node.operands()[1]);

    if matches!((ty0, ty1), (IrType::Val | IrType::Ptr(_), IrType::Val | IrType::Ptr(_))) {
        emit_load_r64(ctx.code, RDI, lhs_disp);
        emit_load_r64(ctx.code, RSI, rhs_disp);
        emit_cmp_r64(ctx.code, RDI, RSI);
        let je_true = emit_jcc_placeholder(ctx.code, 0x84);
        emit_xor_eax_eax(ctx.code);
        let jmp_done = emit_jmp_placeholder(ctx.code);
        let true_pos = ctx.code.len();
        patch_disp32(ctx.code, je_true, true_pos)?;
        emit_mov_eax_imm32(ctx.code, 1);
        let done_pos = ctx.code.len();
        patch_disp32(ctx.code, jmp_done, done_pos)?;
        emit_store_r32(ctx.code, RAX, dst_disp);
    } else if matches!((ty0, ty1), (IrType::I32, IrType::I32) | (IrType::Bool, IrType::Bool)) {
        emit_load_r32(ctx.code, RDI, lhs_disp);
        emit_load_r32(ctx.code, RSI, rhs_disp);
        emit_cmp_r32(ctx.code, RDI, RSI);
        let je_true = emit_jcc_placeholder(ctx.code, 0x84);
        emit_xor_eax_eax(ctx.code);
        let jmp_done = emit_jmp_placeholder(ctx.code);
        let true_pos = ctx.code.len();
        patch_disp32(ctx.code, je_true, true_pos)?;
        emit_mov_eax_imm32(ctx.code, 1);
        let done_pos = ctx.code.len();
        patch_disp32(ctx.code, jmp_done, done_pos)?;
        emit_store_r32(ctx.code, RAX, dst_disp);
    } else if ty0 == IrType::F64 && ty1 == IrType::F64 {
        emit_load_xmm(ctx.code, XMM0, lhs_disp);
        emit_load_xmm(ctx.code, XMM1, rhs_disp);
        emit_cmp_f64_regs_to_dst(ctx, dst_disp)?;
    } else if ty0 == IrType::I32 && ty1 == IrType::F64 {
        emit_load_r32(ctx.code, RDI, lhs_disp);
        ctx.code.extend_from_slice(&[0xF2, 0x0F, 0x2A, 0xC7]); // cvtsi2sd xmm0, edi
        emit_load_xmm(ctx.code, XMM1, rhs_disp);
        emit_cmp_f64_regs_to_dst(ctx, dst_disp)?;
    } else if ty0 == IrType::F64 && ty1 == IrType::I32 {
        emit_load_xmm(ctx.code, XMM0, lhs_disp);
        emit_load_r32(ctx.code, RSI, rhs_disp);
        ctx.code.extend_from_slice(&[0xF2, 0x0F, 0x2A, 0xCE]); // cvtsi2sd xmm1, esi
        emit_cmp_f64_regs_to_dst(ctx, dst_disp)?;
    } else {
        emit_xor_eax_eax(ctx.code);
        emit_store_r32(ctx.code, RAX, dst_disp);
    }
    ctx.reg_cache.invalidate();
    ctx.reg_cache.eax = Some(iv);
    Ok(())
}

pub(super) fn emit_cmp_loose_val(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
) -> Result<(), BackendError> {
    let lhs_disp = slot_disp(ctx.slot, node.operands()[0])?;
    let rhs_disp = slot_disp(ctx.slot, node.operands()[1])?;
    let dst_disp = slot_disp(ctx.slot, iv)?;
    let ty0 = ctx.func.value_type(node.operands()[0]);
    let ty1 = ctx.func.value_type(node.operands()[1]);

    if matches!((ty0, ty1), (IrType::Val | IrType::Ptr(_), IrType::Val | IrType::Ptr(_))) {
        emit_load_r64(ctx.code, RDI, lhs_disp);
        emit_load_r64(ctx.code, RSI, rhs_disp);
        emit_cmp_r64(ctx.code, RDI, RSI);
        let je_true = emit_jcc_placeholder(ctx.code, 0x84);
        ctx.code.extend_from_slice(&[0x48, 0x83, 0xFF, 0x01]);
        let ja1_false = emit_jcc_placeholder(ctx.code, 0x87);
        ctx.code.extend_from_slice(&[0x48, 0x83, 0xFE, 0x01]);
        let ja2_false = emit_jcc_placeholder(ctx.code, 0x87);
        let true_pos = ctx.code.len();
        patch_disp32(ctx.code, je_true, true_pos)?;
        emit_mov_eax_imm32(ctx.code, 1);
        let jmp_done = emit_jmp_placeholder(ctx.code);
        let false_pos = ctx.code.len();
        patch_disp32(ctx.code, ja1_false, false_pos)?;
        patch_disp32(ctx.code, ja2_false, false_pos)?;
        emit_xor_eax_eax(ctx.code);
        let done_pos = ctx.code.len();
        patch_disp32(ctx.code, jmp_done, done_pos)?;
        emit_store_r32(ctx.code, RAX, dst_disp);
    } else if matches!(
        (ty0, ty1),
        (IrType::I32, IrType::I32)
            | (IrType::Bool, IrType::Bool)
            | (IrType::I32, IrType::Bool)
            | (IrType::Bool, IrType::I32)
    ) {
        emit_load_r32(ctx.code, RDI, lhs_disp);
        emit_load_r32(ctx.code, RSI, rhs_disp);
        emit_cmp_r32(ctx.code, RDI, RSI);
        let je_true = emit_jcc_placeholder(ctx.code, 0x84);
        emit_xor_eax_eax(ctx.code);
        let jmp_done = emit_jmp_placeholder(ctx.code);
        let true_pos = ctx.code.len();
        patch_disp32(ctx.code, je_true, true_pos)?;
        emit_mov_eax_imm32(ctx.code, 1);
        let done_pos = ctx.code.len();
        patch_disp32(ctx.code, jmp_done, done_pos)?;
        emit_store_r32(ctx.code, RAX, dst_disp);
    } else if ty0 == IrType::F64 && ty1 == IrType::F64 {
        emit_load_xmm(ctx.code, XMM0, lhs_disp);
        emit_load_xmm(ctx.code, XMM1, rhs_disp);
        emit_cmp_f64_regs_to_dst(ctx, dst_disp)?;
    } else if matches!(ty0, IrType::I32 | IrType::Bool) && ty1 == IrType::F64 {
        emit_load_r32(ctx.code, RDI, lhs_disp);
        ctx.code.extend_from_slice(&[0xF2, 0x0F, 0x2A, 0xC7]); // cvtsi2sd xmm0, edi
        emit_load_xmm(ctx.code, XMM1, rhs_disp);
        emit_cmp_f64_regs_to_dst(ctx, dst_disp)?;
    } else if ty0 == IrType::F64 && matches!(ty1, IrType::I32 | IrType::Bool) {
        emit_load_xmm(ctx.code, XMM0, lhs_disp);
        emit_load_r32(ctx.code, RSI, rhs_disp);
        ctx.code.extend_from_slice(&[0xF2, 0x0F, 0x2A, 0xCE]); // cvtsi2sd xmm1, esi
        emit_cmp_f64_regs_to_dst(ctx, dst_disp)?;
    } else {
        // Mixed Val vs scalar in loose equality may invoke coercion; bail cleanly.
        let site = emit_jmp_placeholder(ctx.code);
        ctx.record_bail(site, crate::jit::deopt::DeoptKind::TypeGuard);
    }
    ctx.reg_cache.invalidate();
    ctx.reg_cache.eax = Some(iv);
    Ok(())
}

pub(super) fn emit_cmp_f64(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
    key: &str,
) -> Result<(), BackendError> {
    let st = stencil(key).ok_or(BackendError::UnsupportedOp(node.op))?;
    let cop0 = node.operands()[0];
    if ctx.reg_cache.xmm0 != Some(cop0) {
        emit_load_xmm(ctx.code, XMM0, slot_disp(ctx.slot, cop0)?);
    }
    emit_load_xmm(ctx.code, XMM1, slot_disp(ctx.slot, node.operands()[1])?);
    ctx.code.extend_from_slice(&st.bytes[..st.ret_off]);
    if !ctx.can_elide_store(iv) {
        emit_store_r32(ctx.code, RAX, slot_disp(ctx.slot, iv)?);
    }
    ctx.reg_cache.eax = Some(iv);
    ctx.reg_cache.xmm0 = None;
    Ok(())
}

pub(super) fn patch_rel32_checked(
    code: &mut [u8],
    site: usize,
    target: usize,
) -> Result<(), BackendError> {
    patch_disp32(code, site, target)
}

pub(super) fn emit_cmp_i32(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
) -> Result<(), BackendError> {
    let op0 = node.operands()[0];
    let op1 = node.operands()[1];
    if ctx.reg_cache.eax != Some(op0) {
        emit_load_r32(ctx.code, RAX, slot_disp(ctx.slot, op0)?);
    }
    if let Some(ConstValue::I32(c)) = ctx.func.const_value(op1) {
        ctx.code.push(0x3D);
        ctx.code.extend_from_slice(&(c as u32).to_le_bytes());
    } else {
        let disp = slot_disp(ctx.slot, op1)?;
        emit_rsp_mem(ctx.code, 0x3B, RAX, disp);
    }
    let setcc = match node.op {
        OpCode::CmpEqI32 => 0x94,
        OpCode::CmpNeI32 => 0x95,
        OpCode::CmpLtI32 => 0x9C,
        OpCode::CmpLeI32 => 0x9E,
        OpCode::CmpGtI32 => 0x9F,
        OpCode::CmpGeI32 => 0x9D,
        _ => unreachable!(),
    };
    ctx.code.extend_from_slice(&[0x0F, setcc, 0xC0]);
    ctx.code.extend_from_slice(&[0x0F, 0xB6, 0xC0]);
    if !ctx.can_elide_store(iv) {
        emit_store_r32(ctx.code, RAX, slot_disp(ctx.slot, iv)?);
    }
    ctx.reg_cache.eax = Some(iv);
    Ok(())
}

fn emit_eax_imm32_or_imm8(code: &mut Vec<u8>, op8: (u8, u8), op32: u8, c: i32) {
    if (-128..=127).contains(&c) {
        code.extend_from_slice(&[op8.0, op8.1, c as u8]);
    } else {
        code.push(op32);
        code.extend_from_slice(&(c as u32).to_le_bytes());
    }
}

fn emit_i32_arith_const_rhs(code: &mut Vec<u8>, op: OpCode, c: i32) {
    match op {
        OpCode::AddI32 => emit_eax_imm32_or_imm8(code, (0x83, 0xC0), 0x05, c),
        OpCode::SubI32 => emit_eax_imm32_or_imm8(code, (0x83, 0xE8), 0x2D, c),
        OpCode::BitAndI32 => emit_eax_imm32_or_imm8(code, (0x83, 0xE0), 0x25, c),
        OpCode::BitOrI32 => emit_eax_imm32_or_imm8(code, (0x83, 0xC8), 0x0D, c),
        OpCode::BitXorI32 => emit_eax_imm32_or_imm8(code, (0x83, 0xF0), 0x35, c),
        OpCode::MulI32 => {
            if (-128..=127).contains(&c) {
                code.extend_from_slice(&[0x6B, 0xC0, c as u8]);
            } else {
                code.push(0x69);
                code.push(0xC0);
                code.extend_from_slice(&(c as u32).to_le_bytes());
            }
        }
        OpCode::ShlI32 => {
            code.extend_from_slice(&[0xC1, 0xE0, (c as u8) & 0x1F]);
        }
        OpCode::ShrI32 => {
            code.extend_from_slice(&[0xC1, 0xF8, (c as u8) & 0x1F]);
        }
        _ => unreachable!(),
    }
}

pub(super) fn emit_i32_arith(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
) -> Result<(), BackendError> {
    let mut op0 = node.operands()[0];
    let mut op1 = node.operands()[1];
    let is_comm = matches!(
        node.op,
        OpCode::AddI32 | OpCode::MulI32 | OpCode::BitAndI32 | OpCode::BitOrI32 | OpCode::BitXorI32
    );
    if is_comm && ctx.reg_cache.eax == Some(op1) && ctx.reg_cache.eax != Some(op0) {
        std::mem::swap(&mut op0, &mut op1);
    }
    if ctx.reg_cache.eax != Some(op0) {
        emit_load_r32(ctx.code, RAX, slot_disp(ctx.slot, op0)?);
    }
    if let Some(ConstValue::I32(c)) = ctx.func.const_value(op1) {
        emit_i32_arith_const_rhs(ctx.code, node.op, c);
    } else if node.op == OpCode::ShlI32 || node.op == OpCode::ShrI32 {
        emit_load_r32(ctx.code, RCX, slot_disp(ctx.slot, op1)?);
        ctx.reg_cache.invalidate_slot_reg(RCX);
        match node.op {
            OpCode::ShlI32 => ctx.code.extend_from_slice(&[0xD3, 0xE0]),
            OpCode::ShrI32 => ctx.code.extend_from_slice(&[0xD3, 0xF8]),
            _ => unreachable!(),
        }
    } else {
        let disp = slot_disp(ctx.slot, op1)?;
        match node.op {
            OpCode::AddI32 => emit_rsp_mem(ctx.code, 0x03, RAX, disp),
            OpCode::SubI32 => emit_rsp_mem(ctx.code, 0x2B, RAX, disp),
            OpCode::BitAndI32 => emit_rsp_mem(ctx.code, 0x23, RAX, disp),
            OpCode::BitOrI32 => emit_rsp_mem(ctx.code, 0x0B, RAX, disp),
            OpCode::BitXorI32 => emit_rsp_mem(ctx.code, 0x33, RAX, disp),
            OpCode::MulI32 => emit_rsp_mem_2byte(ctx.code, 0x0F, 0xAF, RAX, disp),
            _ => unreachable!(),
        }
    }
    if !ctx.can_elide_store(iv) {
        emit_store_r32(ctx.code, RAX, slot_disp(ctx.slot, iv)?);
    }
    ctx.reg_cache.eax = Some(iv);
    Ok(())
}

pub(super) fn emit_fallback_stencil(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
    key: &str,
) -> Result<(), BackendError> {
    let st = stencil(key).ok_or(BackendError::UnsupportedOp(node.op))?;
    let ops = node.operands();
    if ctx.reg_cache.eax == Some(ops[0]) {
        ctx.code.extend_from_slice(&[0x89, 0xC7]);
    } else if ctx.reg_cache.edi == Some(ops[0]) {
    } else {
        emit_load_r32(ctx.code, RDI, slot_disp(ctx.slot, ops[0])?);
    }
    if ops[1] == ops[0] {
        ctx.code.extend_from_slice(&[0x89, 0xFE]);
    } else if ctx.reg_cache.eax == Some(ops[1]) {
        ctx.code.extend_from_slice(&[0x89, 0xC6]);
    } else {
        emit_load_r32(ctx.code, RSI, slot_disp(ctx.slot, ops[1])?);
    }
    ctx.code.extend_from_slice(&st.bytes[..st.ret_off]);
    if !ctx.can_elide_store(iv) {
        emit_store_r32(ctx.code, RAX, slot_disp(ctx.slot, iv)?);
    }
    ctx.reg_cache.eax = Some(iv);
    ctx.reg_cache.edi = None;
    ctx.reg_cache.rdi = None;
    ctx.reg_cache.rsi_scaled = None;
    Ok(())
}

/// `jo rel32` (`0F 80 <disp32>`) with a zeroed, to-be-backpatched displacement.
/// Returns the byte offset of the 4-byte displacement slot. The displacement is
/// PC-relative to the END of the instruction (`slot + 4`).
pub(super) fn emit_jo_placeholder(code: &mut Vec<u8>) -> usize {
    code.push(0x0F);
    code.push(0x80);
    let disp_slot = code.len();
    code.extend_from_slice(&[0, 0, 0, 0]);
    disp_slot
}

pub(super) fn emit_mov_eax_imm32(code: &mut Vec<u8>, imm: u32) {
    code.push(0xB8); // mov eax, imm32 (0xB8 + reg=0)
    code.extend_from_slice(&imm.to_le_bytes());
}

/// `mov edx, imm32` (`0xBA id`): loads a 32-bit immediate into `EDX` (zero-
/// extended into RDX). Used to pass the `Alloc` shape_id in the third SysV
/// integer-argument register (`RDX`). No REX prefix: EDX is a legacy register and
/// the immediate is 32-bit (shape ids are `u32`).
pub(super) fn emit_mov_edx_imm32(code: &mut Vec<u8>, imm: u32) {
    code.push(0xBA); // mov edx, imm32 (0xB8 + reg=2)
    code.extend_from_slice(&imm.to_le_bytes());
}

/// `mov rax, imm64` (`REX.W 0xB8 + imm64`). Used by the bail trampoline to load
/// the out-of-band [`BAIL_SENTINEL`] into the 64-bit return register.
pub(super) fn emit_mov_rax_imm64(code: &mut Vec<u8>, imm: u64) {
    code.push(0x48); // REX.W
    code.push(0xB8); // mov rax, imm64
    code.extend_from_slice(&imm.to_le_bytes());
}

/// Emits `movabs rax, imm64` (`REX.W 0xB8 + imm64`) whose 8-byte immediate is left
/// ZEROED and recorded as a [`Fixup::X86AbsImm`] hole carrying `value` (a runtime
/// helper's absolute address). Like [`emit_const_stencil`], the slot is patched
/// onto the writable RW alias by [`publish`](super::super::publish)/[`apply_fixups`](super::super::patch::apply_fixups)
/// before the code is made executable, so no raw pointer is baked into the
/// position-independent RX bytes and the W^X invariant holds.
pub(super) fn emit_movabs_rax_hole(
    code: &mut Vec<u8>,
    holes: &mut Vec<ResolvedHole>,
    id: &'static str,
    value: u64,
) -> Result<(), BackendError> {
    code.push(0x48); // REX.W
    code.push(0xB8); // mov rax, imm64
    let slot = code.len();
    code.extend_from_slice(&[0u8; 8]);
    let offset = u32::try_from(slot)
        .map_err(|_| BackendError::UnsupportedShape("emitted code exceeds u32 offset range"))?;
    holes.push(ResolvedHole {
        id,
        offset,
        width: 8,
        role: HoleRole::Immediate,
        fixup: Fixup::X86AbsImm { offset, width: 8, src: ImmSource::Const(value) },
    });
    Ok(())
}

/// `xor eax, imm32` (`35 <id>`): the runtime unblinding step for a blinded 32-bit
/// constant. XOR is its own inverse, so `mov eax, (v ^ key); xor eax, key` leaves
/// the plaintext `v` in EAX at runtime without `v` ever appearing in the emitted
/// instruction stream (only the blinded value and the random key do).
pub(super) fn emit_xor_eax_imm32(code: &mut Vec<u8>, imm: u32) {
    code.push(0x35); // XOR eAX, imm32 (no ModRM)
    code.extend_from_slice(&imm.to_le_bytes());
}

/// `movabs r11, imm64` (`49 BB <imm64>`): loads the 64-bit blinding key into the
/// `r11` scratch register ahead of the 64-bit unblinding XOR. `r11` is
/// caller-saved and is never live across a self-contained const materialization
/// in this copy-and-patch backend, so clobbering it here is safe.
pub(super) fn emit_movabs_r11_imm64(code: &mut Vec<u8>, imm: u64) {
    code.push(0x49); // REX.W + REX.B (extends the B8 reg field to r8-15)
    code.push(0xBB); // mov r11, imm64 (0xB8 + reg=3)
    code.extend_from_slice(&imm.to_le_bytes());
}

/// `xor rax, r11` (`4C 31 D8`): the runtime unblinding step for a blinded 64-bit
/// constant materialized in `RAX`, using the key preloaded into `r11`.
pub(super) fn emit_xor_rax_r11(code: &mut Vec<u8>) {
    // REX.W+REX.R, opcode 31 /r (XOR r/m64, r64), ModRM mod=11 reg=r11 rm=rax.
    code.extend_from_slice(&[0x4C, 0x31, 0xD8]);
}

/// `movq xmm0, rax` (`66 48 0F 6E C0`): moves the now-unblinded 64-bit pattern
/// from `RAX` into `XMM0`, reproducing the tail of the committed `const_f64`
/// stencil so the blinded f64 path lands the value in the same place.
pub(super) fn emit_movq_xmm0_rax(code: &mut Vec<u8>) {
    code.extend_from_slice(&[0x66, 0x48, 0x0F, 0x6E, 0xC0]);
}

/// `movq xmm1, r11` (`66 49 0F 6E CB`): moves the 64-bit sign mask from `r11`
/// into `XMM1`, so the `NegF64` inline arm can `xorpd xmm0,xmm1` without a
/// RIP-relative data reference (W^X + empty reloc table preserved).
fn emit_movq_xmm1_r11(code: &mut Vec<u8>) {
    // 66 (opsize) + REX.W|REX.B (0x49, extends rm to r11) + 0F 6E (MOVD/MOVQ
    // xmm, r/m64) + ModRM C B (mod=11, reg=xmm1, rm=r11).
    code.extend_from_slice(&[0x66, 0x49, 0x0F, 0x6E, 0xCB]);
}

/// Emits `mov rdi, rsp` (`REX.W 0x89 0xE7`): sets the first integer-argument
/// register to the current stack pointer (the base of a reserved out-area).
pub(super) fn emit_mov_rdi_rsp(code: &mut Vec<u8>) {
    code.extend_from_slice(&[0x48, 0x89, 0xE7]);
}

/// Emits `call rax` (`0xFF 0xD0`): an indirect near call through RAX (the loaded
/// runtime-helper address).
pub(super) fn emit_call_rax(code: &mut Vec<u8>) {
    code.extend_from_slice(&[0xFF, 0xD0]);
}

/// Copies a constant stencil's BODY into `code` (leaving its immediate slot
/// zeroed) and records the [`ResolvedHole`] whose [`Fixup::X86AbsImm`] writes
/// `value` into that slot. The slot is patched onto the writable RW alias by
/// [`publish`](super::super::publish)/[`apply_fixups`](super::super::patch::apply_fixups) before the
/// code is made executable, so the emitted bytes stay position-independent and
/// no writable+executable page ever exists.
pub(super) fn emit_const_stencil(
    code: &mut Vec<u8>,
    holes: &mut Vec<ResolvedHole>,
    st: &Stencil,
    value: u64,
) -> Result<(), BackendError> {
    let sh = st
        .holes
        .first()
        .ok_or(BackendError::UnsupportedShape("constant stencil has no immediate hole"))?;
    let body_start = code.len();
    code.extend_from_slice(&st.bytes[..st.ret_off]);
    let slot = body_start + sh.offset as usize;
    let width = sh.width as usize;
    // The stencil ships this slot zeroed; zero defensively so the fixup always
    // writes into a clean immediate regardless of the committed bytes.
    code[slot..slot + width].fill(0);
    let offset = u32::try_from(slot)
        .map_err(|_| BackendError::UnsupportedShape("emitted code exceeds u32 offset range"))?;
    let width8 = u8::try_from(sh.width)
        .map_err(|_| BackendError::UnsupportedShape("immediate hole wider than 255 bytes"))?;
    holes.push(ResolvedHole {
        id: sh.id,
        offset,
        width: sh.width,
        role: HoleRole::Immediate,
        fixup: Fixup::X86AbsImm { offset, width: width8, src: ImmSource::Const(value) },
    });
    Ok(())
}
