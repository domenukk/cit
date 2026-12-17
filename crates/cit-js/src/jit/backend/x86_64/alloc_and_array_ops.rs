//! x86-64 Tier-1 Copy-and-Patch nursery/heap allocation and array/TypedArray
//! element load/store emitters (`boajit::jit::backend::x86_64::alloc_and_array_ops`).

use super::backend_impl::is_base_non_null_proven;
use super::numeric_ops::*;
use super::*;

pub(super) fn emit_gc_safepoint(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
) -> Result<(), BackendError> {
    let live_values = ctx.live_sets.get(&iv.0).cloned().unwrap_or_default();
    let code_offset = u32::try_from(ctx.code.len())
        .map_err(|_| BackendError::UnsupportedShape("emitted code exceeds u32 offset range"))?;
    ctx.stackmaps.push(StackMapRecord { code_offset, live_values });
    let src = slot_disp(ctx.slot, node.operands()[0])?;
    let dst = slot_disp(ctx.slot, iv)?;
    match ctx.func.value_type(iv) {
        IrType::I32 | IrType::Bool => {
            emit_load_r32(ctx.code, RAX, src);
            emit_store_r32(ctx.code, RAX, dst);
        }
        IrType::F64 => {
            emit_load_xmm(ctx.code, XMM0, src);
            emit_store_xmm(ctx.code, XMM0, dst);
        }
        IrType::Val | IrType::Ptr(_) => {
            emit_load_r64(ctx.code, RAX, src);
            emit_store_r64(ctx.code, RAX, dst);
        }
    }
    Ok(())
}

fn emit_alloc_fast_const(ctx: &mut InstEmitCtx, shape_id: u32, c: usize) -> usize {
    let total_size = (24 + c * 16) as u64;
    if total_size <= 127 {
        ctx.code.extend_from_slice(&[0x49, 0x83, 0x6B, 0x08, total_size as u8]);
    } else {
        ctx.code.extend_from_slice(&[0x49, 0x81, 0x6B, 0x08]);
        ctx.code.extend_from_slice(&(total_size as u32).to_le_bytes());
    }
    ctx.code.extend_from_slice(&[0x0F, 0x82, 0x00, 0x00, 0x00, 0x00]);
    let jb_site = ctx.code.len() - 4;

    if total_size <= 127 {
        ctx.code.extend_from_slice(&[0x49, 0x83, 0x03, total_size as u8]);
    } else {
        ctx.code.extend_from_slice(&[0x49, 0x81, 0x03]);
        ctx.code.extend_from_slice(&(total_size as u32).to_le_bytes());
    }

    ctx.code.extend_from_slice(&[0x49, 0x83, 0x43, 0x10, 0x01]);
    if total_size <= 127 {
        ctx.code.extend_from_slice(&[0x49, 0x83, 0x43, 0x18, total_size as u8]);
    } else {
        ctx.code.extend_from_slice(&[0x49, 0x81, 0x43, 0x18]);
        ctx.code.extend_from_slice(&(total_size as u32).to_le_bytes());
    }

    ctx.code.extend_from_slice(&[0xC7, 0x00]);
    ctx.code.extend_from_slice(&shape_id.to_le_bytes());
    ctx.code.extend_from_slice(&[0xC7, 0x40, 0x04, 0x00, 0x00, 0x00, 0x00]);
    ctx.code.extend_from_slice(&[0xC7, 0x40, 0x08]);
    ctx.code.extend_from_slice(&(c as u32).to_le_bytes());
    ctx.code.extend_from_slice(&[0xC7, 0x40, 0x0C]);
    ctx.code.extend_from_slice(&(c as u32).to_le_bytes());
    ctx.code.extend_from_slice(&[0x4C, 0x8D, 0x50, 0x18]);
    ctx.code.extend_from_slice(&[0x4C, 0x89, 0x50, 0x10]);

    if c <= 16 {
        ctx.code.extend_from_slice(&[0x66, 0x0F, 0xEF, 0xC0]);
        for i in 0..c {
            let disp = (i * 16) as i32;
            emit_store_xmm128_to_base(ctx.code, XMM0, R10, disp);
        }
    } else {
        ctx.code.extend_from_slice(&[0x48, 0xC7, 0xC1]);
        ctx.code.extend_from_slice(&(c as u32).to_le_bytes());
        ctx.code.extend_from_slice(&[0x48, 0x31, 0xD2]);
        ctx.code.extend_from_slice(&[0x49, 0x89, 0x12]);
        ctx.code.extend_from_slice(&[0x49, 0x89, 0x52, 0x08]);
        ctx.code.extend_from_slice(&[0x49, 0x83, 0xC2, 0x10]);
        ctx.code.extend_from_slice(&[0x48, 0xFF, 0xC9]);
        ctx.code.extend_from_slice(&[0x75, 0xF0]);
    }

    jb_site
}

const MAX_FAST_NURSERY_SLOTS: i32 = crate::value::MAX_FAST_NURSERY_SLOTS as i32;

fn emit_alloc_fast_dynamic(
    ctx: &mut InstEmitCtx,
    shape_id: u32,
    count_op: ValueId,
) -> Result<(usize, usize), BackendError> {
    emit_load_r32(ctx.code, RCX, slot_disp(ctx.slot, count_op)?);
    ctx.code.extend_from_slice(&[0x85, 0xC9]); // test ecx, ecx
    let js_neg = emit_jcc_placeholder(ctx.code, 0x88); // js -> bail
    ctx.record_bail(js_neg, crate::jit::deopt::DeoptKind::BoundsCheck);
    // Cap fast-path dynamic nursery allocation at MAX_FAST_NURSERY_SLOTS so `shl rcx, 4`
    // and 32-bit `edx` header len/cap can never overflow; larger counts route to `boajit_rt_alloc`.
    ctx.code.extend_from_slice(&[0x81, 0xF9]); // cmp ecx, MAX_FAST_NURSERY_SLOTS
    ctx.code.extend_from_slice(&(MAX_FAST_NURSERY_SLOTS as u32).to_le_bytes());
    let ja_slow_no_refund = emit_jcc_placeholder(ctx.code, 0x87); // ja -> direct slow path
    ctx.code.extend_from_slice(&[0x48, 0xC1, 0xE1, 0x04]);
    ctx.code.extend_from_slice(&[0x48, 0x83, 0xC1, 0x18]);

    ctx.code.extend_from_slice(&[0x49, 0x29, 0x4B, 0x08]); // sub [r11 + 8], rcx
    ctx.code.extend_from_slice(&[0x0F, 0x82, 0x00, 0x00, 0x00, 0x00]);
    let jb_site = ctx.code.len() - 4;

    ctx.code.extend_from_slice(&[0x49, 0x01, 0x0B]);

    ctx.code.extend_from_slice(&[0x49, 0x83, 0x43, 0x10, 0x01]);
    ctx.code.extend_from_slice(&[0x49, 0x01, 0x4B, 0x18]);

    ctx.code.extend_from_slice(&[0xC7, 0x00]);
    ctx.code.extend_from_slice(&shape_id.to_le_bytes());
    ctx.code.extend_from_slice(&[0xC7, 0x40, 0x04, 0x00, 0x00, 0x00, 0x00]);
    ctx.code.extend_from_slice(&[0x89, 0xCA]);
    ctx.code.extend_from_slice(&[0x83, 0xEA, 0x18]);
    ctx.code.extend_from_slice(&[0xC1, 0xEA, 0x04]);
    ctx.code.extend_from_slice(&[0x89, 0x50, 0x08]);
    ctx.code.extend_from_slice(&[0x89, 0x50, 0x0C]);
    ctx.code.extend_from_slice(&[0x4C, 0x8D, 0x50, 0x18]);
    ctx.code.extend_from_slice(&[0x4C, 0x89, 0x50, 0x10]);

    ctx.code.extend_from_slice(&[0x48, 0x89, 0xD1]);
    ctx.code.extend_from_slice(&[0x48, 0x85, 0xC9]);
    ctx.code.extend_from_slice(&[0x74, 0x13]);
    ctx.code.extend_from_slice(&[0x48, 0x31, 0xD2]);
    ctx.code.extend_from_slice(&[0x49, 0x89, 0x12]);
    ctx.code.extend_from_slice(&[0x49, 0x89, 0x52, 0x08]);
    ctx.code.extend_from_slice(&[0x49, 0x83, 0xC2, 0x10]);
    ctx.code.extend_from_slice(&[0x48, 0xFF, 0xC9]);
    ctx.code.extend_from_slice(&[0x75, 0xF0]);

    Ok((jb_site, ja_slow_no_refund))
}

pub(super) fn emit_alloc(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
) -> Result<(), BackendError> {
    use crate::jit::ir::ConstValue;
    let shape_id = ctx.func.alloc_shape_id(iv).unwrap_or(crate::jit::ir::ShapeId::ARRAY).as_u32();
    let count_op = node.operands()[0];
    let is_typed_array = crate::value::TypedArrayKind::from_shape_id(shape_id).is_some();
    let count_const = match ctx.func.const_value(count_op) {
        Some(ConstValue::I32(c)) if (0..=MAX_FAST_NURSERY_SLOTS).contains(&c) => Some(c as usize),
        _ => None,
    };

    ctx.reg_cache.invalidate();
    let mut jmp_done: Option<usize> = None;
    let mut ja_direct_slow: Option<usize> = None;
    if !is_typed_array {
        emit_sub_rsp_imm32(ctx.code, 8);
        emit_movabs_rax_hole(
            ctx.code,
            ctx.holes,
            "nursery_state_getter_addr",
            crate::jit::backend::cranelift::nursery_state_ptr_for_current_thread as *const ()
                as usize as u64,
        )?;
        emit_call_rax(ctx.code);
        emit_add_rsp_imm32(ctx.code, 8);
        ctx.code.extend_from_slice(&[0x49, 0x89, 0xC3]); // mov r11, rax

        ctx.code.extend_from_slice(&[0x49, 0x8B, 0x03]);

        let jb_slow = if let Some(c) = count_const {
            emit_alloc_fast_const(ctx, shape_id, c)
        } else {
            let (jb, ja) = emit_alloc_fast_dynamic(ctx, shape_id, count_op)?;
            ja_direct_slow = Some(ja);
            jb
        };

        emit_store_r64(ctx.code, RAX, slot_disp(ctx.slot, iv)?);
        jmp_done = Some(emit_jmp_placeholder(ctx.code));

        let slow_pos = ctx.code.len();
        patch_rel32_checked(ctx.code, jb_slow, slow_pos)?;

        if let Some(c) = count_const {
            let total_size = 24 + c * 16;
            if total_size <= 127 {
                ctx.code.extend_from_slice(&[0x49, 0x83, 0x43, 0x08, total_size as u8]);
            } else {
                ctx.code.extend_from_slice(&[0x49, 0x81, 0x43, 0x08]);
                ctx.code.extend_from_slice(&(total_size as u32).to_le_bytes());
            }
        } else {
            ctx.code.extend_from_slice(&[0x49, 0x01, 0x4B, 0x08]);
        }
    }

    if let Some(ja_site) = ja_direct_slow {
        let rt_pos = ctx.code.len();
        patch_rel32_checked(ctx.code, ja_site, rt_pos)?;
    }

    const ALLOC_CALL_FRAME: u32 = 24;
    emit_load_r32(ctx.code, RSI, slot_disp(ctx.slot, count_op)?);
    emit_sub_rsp_imm32(ctx.code, ALLOC_CALL_FRAME);
    emit_mov_rdi_rsp(ctx.code);
    emit_mov_edx_imm32(ctx.code, shape_id);
    emit_movabs_rax_hole(
        ctx.code,
        ctx.holes,
        "alloc_rt_helper_addr",
        crate::value::boajit_rt_alloc as *const () as usize as u64,
    )?;
    emit_call_rax(ctx.code);

    let code_offset = u32::try_from(ctx.code.len())
        .map_err(|_| BackendError::UnsupportedShape("emitted code exceeds u32 offset range"))?;
    let live_values = ctx.live_sets.get(&iv.0).cloned().unwrap_or_default();
    ctx.stackmaps.push(StackMapRecord { code_offset, live_values });

    emit_load_r64(ctx.code, RAX, JitValue::PAYLOAD_OFFSET as i32);
    emit_add_rsp_imm32(ctx.code, ALLOC_CALL_FRAME);
    emit_test_rax_rax(ctx.code);
    let site = emit_jcc_placeholder(ctx.code, 0x84);
    ctx.record_bail(site, crate::jit::deopt::DeoptKind::Overflow);
    emit_store_r64(ctx.code, RAX, slot_disp(ctx.slot, iv)?);

    if let Some(done_site) = jmp_done {
        let done_pos = ctx.code.len();
        patch_rel32_checked(ctx.code, done_site, done_pos)?;
    }
    ctx.reg_cache.invalidate();
    Ok(())
}

fn emit_load_tag_guard(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node_ty: IrType,
    expected_tag: Option<u32>,
    slots_reg: u8,
) -> Result<(), BackendError> {
    use crate::value::JitValue;
    if ctx.func.is_type_proven(iv) {
        return Ok(());
    }
    if matches!(node_ty, IrType::Val | IrType::Ptr(_)) {
        emit_load_r32_sib_disp8(
            ctx.code,
            RAX,
            slots_reg,
            RSI,
            SibScale::X1,
            JitValue::TAG_OFFSET as i8,
        );
        emit_cmp_eax_imm32(ctx.code, crate::value::ValueTag::Object as u32);
        let je_ok = emit_jcc_placeholder(ctx.code, 0x84);
        ctx.code.extend_from_slice(&[0x83, 0xF8, 0x01]);
        let site_bail = emit_jcc_placeholder(ctx.code, 0x87);
        ctx.record_bail(site_bail, crate::jit::deopt::DeoptKind::TypeGuard);
        let ok_pos = ctx.code.len();
        patch_disp32(ctx.code, je_ok, ok_pos)?;
    } else if let Some(tag) = expected_tag {
        emit_load_r32_sib_disp8(
            ctx.code,
            RAX,
            slots_reg,
            RSI,
            SibScale::X1,
            JitValue::TAG_OFFSET as i8,
        );
        if node_ty == IrType::I32 {
            emit_cmp_eax_imm32(ctx.code, crate::value::ValueTag::I32 as u32);
            let je_ok = emit_jcc_placeholder(ctx.code, 0x84);
            emit_cmp_eax_imm32(ctx.code, crate::value::ValueTag::Int as u32);
            let site = emit_jcc_placeholder(ctx.code, 0x85);
            ctx.record_bail(site, crate::jit::deopt::DeoptKind::TypeGuard);
            let ok_pos = ctx.code.len();
            patch_disp32(ctx.code, je_ok, ok_pos)?;
        } else {
            emit_cmp_eax_imm32(ctx.code, tag);
            let site = emit_jcc_placeholder(ctx.code, 0x85);
            ctx.record_bail(site, crate::jit::deopt::DeoptKind::TypeGuard);
        }
    }
    Ok(())
}

fn emit_load_payload_and_update_cache(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    load_base_val: ValueId,
    node_ty: IrType,
    slots_reg: u8,
    out: i32,
    elide: bool,
) {
    use crate::value::JitValue;
    match node_ty {
        IrType::I32 | IrType::Bool => {
            emit_load_r32_sib_disp8(
                ctx.code,
                RAX,
                slots_reg,
                RSI,
                SibScale::X1,
                JitValue::PAYLOAD_OFFSET as i8,
            );
            if !elide {
                emit_store_r32(ctx.code, RAX, out);
            }
        }
        IrType::F64 => {
            emit_load_xmm_sib_disp8(
                ctx.code,
                XMM0,
                slots_reg,
                RSI,
                SibScale::X1,
                JitValue::PAYLOAD_OFFSET as i8,
            );
            if !elide {
                emit_store_xmm(ctx.code, XMM0, out);
            }
        }
        IrType::Val | IrType::Ptr(_) => {
            emit_load_r32_sib_disp8(
                ctx.code,
                RDX,
                slots_reg,
                RSI,
                SibScale::X1,
                JitValue::TAG_OFFSET as i8,
            );
            emit_load_r64_sib_disp8(
                ctx.code,
                RAX,
                slots_reg,
                RSI,
                SibScale::X1,
                JitValue::PAYLOAD_OFFSET as i8,
            );
            ctx.code.extend_from_slice(&[0x83, 0xFA, 0x01]);
            ctx.code.extend_from_slice(&[0x48, 0x0F, 0x46, 0xC2]);
            if !elide {
                emit_store_r64(ctx.code, RAX, out);
            }
        }
    }
    ctx.reg_cache.set_slots_reg(load_base_val, slots_reg);
    match node_ty {
        IrType::I32 | IrType::Bool | IrType::Val | IrType::Ptr(_) => {
            ctx.reg_cache.eax = Some(iv);
            ctx.reg_cache.xmm0 = None;
        }
        IrType::F64 => {
            ctx.reg_cache.xmm0 = Some(iv);
            ctx.reg_cache.eax = None;
        }
    }
    ctx.reg_cache.edi = None;
    ctx.reg_cache.guarded_shape = None;
}

pub(super) fn emit_load(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
) -> Result<(), BackendError> {
    use crate::value::ObjHeader;
    let expected_tag = match node.ty {
        IrType::Val | IrType::Ptr(_) => None,
        other => Some(super::super::expected_value_tag(other)?),
    };
    debug_assert!(
        ObjHeader::SLOT_STRIDE.is_power_of_two(),
        "SLOT_STRIDE must be a power of two to scale the index by a shift"
    );
    let stride_shift = u8::try_from(ObjHeader::SLOT_STRIDE.trailing_zeros())
        .map_err(|_| BackendError::UnsupportedShape("SLOT_STRIDE shift exceeds u8"))?;
    let load_base_val = node.operands()[0];
    let load_idx_val = node.operands()[1];
    if !matches!(ctx.func.value_type(load_base_val), IrType::Val | IrType::Ptr(_)) {
        let site = emit_jmp_placeholder(ctx.code);
        ctx.record_bail(site, crate::jit::deopt::DeoptKind::ShapeMismatch);
        return Ok(());
    }
    let non_null_proven = is_base_non_null_proven(ctx.func, ctx.pins, load_base_val, iv);
    let shape_proven = ctx.func.is_shape_proven(iv);
    let slh = crate::jit::slh::is_enabled();
    let bounds_proven = ctx.func.is_bounds_proven(iv) && !slh;
    let slots_cached = ctx.reg_cache.get_slots_reg_for(load_base_val, ctx.pins, ctx.pin_reg_map);

    let need_rdi = !non_null_proven || !shape_proven || !bounds_proven;
    if need_rdi && ctx.reg_cache.rdi != Some(load_base_val) {
        emit_load_r64(ctx.code, RDI, slot_disp(ctx.slot, load_base_val)?);
        ctx.reg_cache.rdi = Some(load_base_val);
    }
    if !non_null_proven {
        emit_receiver_null_guard(ctx, RDI);
    }
    if !shape_proven {
        emit_load_r32_from_base(ctx.code, RAX, RDI, ObjHeader::SHAPE_ID_OFFSET as i32);
        emit_cmp_eax_imm32(ctx.code, crate::value::ARRAY_SHAPE_ID);
        let shape_site = emit_jcc_placeholder(ctx.code, 0x85);
        ctx.record_bail(shape_site, crate::jit::deopt::DeoptKind::ShapeMismatch);
        ctx.reg_cache.eax = None;
    }
    if ctx.reg_cache.rsi_scaled != Some((load_base_val, load_idx_val, stride_shift)) {
        if ctx.reg_cache.eax == Some(load_idx_val) {
            ctx.code.extend_from_slice(&[0x89, 0xC6]);
        } else {
            emit_load_r32(ctx.code, RSI, slot_disp(ctx.slot, load_idx_val)?);
        }
        if !bounds_proven {
            emit_load_r32_from_base(ctx.code, RAX, RDI, ObjHeader::LEN_OFFSET as i32);
            ctx.reg_cache.eax = None;
            emit_cmp_r32(ctx.code, RSI, RAX);
            let site = emit_jcc_placeholder(ctx.code, 0x83);
            ctx.record_bail(site, crate::jit::deopt::DeoptKind::BoundsCheck);
            if slh {
                emit_slh_index_mask(ctx.code, RSI, RAX);
            }
        }
        emit_shl_r64_imm(ctx.code, RSI, stride_shift);
        ctx.reg_cache.rsi_scaled = Some((load_base_val, load_idx_val, stride_shift));
    }
    let slots_reg = match slots_cached {
        Some(reg) => reg,
        None => {
            let reg = ctx.reg_cache.allocate_slots_reg_for(load_base_val);
            if ctx.reg_cache.rdi != Some(load_base_val) {
                emit_load_r64(ctx.code, RDI, slot_disp(ctx.slot, load_base_val)?);
                ctx.reg_cache.rdi = Some(load_base_val);
            }
            emit_load_r64_from_base(ctx.code, reg, RDI, ObjHeader::SLOTS_OFFSET as i32);
            ctx.reg_cache.set_slots_reg(load_base_val, reg);
            reg
        }
    };
    emit_load_tag_guard(ctx, iv, node.ty, expected_tag, slots_reg)?;
    let out = slot_disp(ctx.slot, iv)?;
    let elide = ctx.can_elide_store(iv);
    emit_load_payload_and_update_cache(ctx, iv, load_base_val, node.ty, slots_reg, out, elide);
    Ok(())
}

fn emit_load_raw_elem(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    kind: crate::value::TypedArrayKind,
    slots_reg: u8,
    out: i32,
    elide: bool,
) -> Result<(), BackendError> {
    use crate::value::TypedArrayKind;
    match kind {
        TypedArrayKind::Float64 => {
            emit_load_xmm_sib(ctx.code, XMM0, slots_reg, RSI, SibScale::X8);
            if !elide {
                emit_store_xmm(ctx.code, XMM0, out);
            }
            ctx.reg_cache.xmm0 = Some(iv);
            ctx.reg_cache.eax = None;
        }
        TypedArrayKind::Float32 => {
            emit_load_f32_as_f64_sib(ctx.code, slots_reg, RSI);
            if !elide {
                emit_store_xmm(ctx.code, XMM0, out);
            }
            ctx.reg_cache.xmm0 = Some(iv);
            ctx.reg_cache.eax = None;
        }
        TypedArrayKind::Uint32 => {
            emit_load_r32_sib(ctx.code, RAX, slots_reg, RSI, SibScale::X4);
            // `mov eax, [slots + rsi*4]` zero-extends into `rax`; `cvtsi2sd xmm0, rax` is exact `u32 -> f64`.
            ctx.code.extend_from_slice(&[0xF2, 0x48, 0x0F, 0x2A, 0xC0]);
            if !elide {
                emit_store_xmm(ctx.code, XMM0, out);
            }
            ctx.reg_cache.xmm0 = Some(iv);
            ctx.reg_cache.eax = None;
        }
        TypedArrayKind::Int32 => {
            emit_load_r32_sib(ctx.code, RAX, slots_reg, RSI, SibScale::X4);
            if !elide {
                emit_store_r32(ctx.code, RAX, out);
            }
            ctx.reg_cache.eax = Some(iv);
            ctx.reg_cache.xmm0 = None;
        }
        TypedArrayKind::Int16 => {
            emit_load_i16_sib(ctx.code, RAX, slots_reg, RSI, SibScale::X2);
            if !elide {
                emit_store_r32(ctx.code, RAX, out);
            }
            ctx.reg_cache.eax = Some(iv);
            ctx.reg_cache.xmm0 = None;
        }
        TypedArrayKind::Uint16 => {
            emit_load_u16_sib(ctx.code, RAX, slots_reg, RSI, SibScale::X2);
            if !elide {
                emit_store_r32(ctx.code, RAX, out);
            }
            ctx.reg_cache.eax = Some(iv);
            ctx.reg_cache.xmm0 = None;
        }
        TypedArrayKind::Int8 => {
            emit_load_i8_sib(ctx.code, RAX, slots_reg, RSI, SibScale::X1);
            if !elide {
                emit_store_r32(ctx.code, RAX, out);
            }
            ctx.reg_cache.eax = Some(iv);
            ctx.reg_cache.xmm0 = None;
        }
        TypedArrayKind::Uint8 | TypedArrayKind::Uint8Clamped => {
            emit_load_u8_sib(ctx.code, RAX, slots_reg, RSI, SibScale::X1);
            if !elide {
                emit_store_r32(ctx.code, RAX, out);
            }
            ctx.reg_cache.eax = Some(iv);
            ctx.reg_cache.xmm0 = None;
        }
    }
    Ok(())
}

pub(super) fn emit_load_raw(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
) -> Result<(), BackendError> {
    use crate::value::ObjHeader;
    let kind = ctx
        .func
        .load_raw_kind(iv)
        .ok_or(BackendError::UnsupportedShape("LoadRaw node has no TypedArrayKind metadata"))?;
    let raw_base_val = node.operands()[0];
    let raw_idx_val = node.operands()[1];
    if !matches!(ctx.func.value_type(raw_base_val), IrType::Val | IrType::Ptr(_)) {
        let site = emit_jmp_placeholder(ctx.code);
        ctx.record_bail(site, crate::jit::deopt::DeoptKind::ShapeMismatch);
        return Ok(());
    }
    let non_null_proven = is_base_non_null_proven(ctx.func, ctx.pins, raw_base_val, iv);
    let shape_proven = ctx.func.is_shape_proven(iv);
    let expected_shape_id = kind.shape_id();
    let slh = crate::jit::slh::is_enabled();
    let bounds_proven = ctx.func.is_bounds_proven(iv) && !slh;
    let slots_cached = ctx.reg_cache.get_slots_reg_for(raw_base_val, ctx.pins, ctx.pin_reg_map);

    let need_rdi = !non_null_proven || !shape_proven || !bounds_proven;
    if need_rdi && ctx.reg_cache.rdi != Some(raw_base_val) {
        emit_load_r64(ctx.code, RDI, slot_disp(ctx.slot, raw_base_val)?);
        ctx.reg_cache.rdi = Some(raw_base_val);
    }
    if !non_null_proven {
        emit_receiver_null_guard(ctx, RDI);
    }
    if !shape_proven {
        emit_load_r32_from_base(ctx.code, RAX, RDI, ObjHeader::SHAPE_ID_OFFSET as i32);
        emit_cmp_eax_imm32(ctx.code, expected_shape_id);
        let shape_site = emit_jcc_placeholder(ctx.code, 0x85);
        ctx.record_bail(shape_site, crate::jit::deopt::DeoptKind::ShapeMismatch);
        ctx.reg_cache.eax = None;
    }
    if ctx.reg_cache.eax == Some(raw_idx_val) {
        ctx.code.extend_from_slice(&[0x89, 0xC6]);
    } else {
        emit_load_r32(ctx.code, RSI, slot_disp(ctx.slot, raw_idx_val)?);
    }
    ctx.reg_cache.rsi_scaled = None;
    if !bounds_proven {
        emit_load_r32_from_base(ctx.code, RAX, RDI, ObjHeader::LEN_OFFSET as i32);
        ctx.reg_cache.eax = None;
        emit_cmp_r32(ctx.code, RSI, RAX);
        let site = emit_jcc_placeholder(ctx.code, 0x83);
        ctx.record_bail(site, crate::jit::deopt::DeoptKind::BoundsCheck);
        if slh {
            emit_slh_index_mask(ctx.code, RSI, RAX);
        }
    }
    let slots_reg = match slots_cached {
        Some(reg) => reg,
        None => {
            let reg = ctx.reg_cache.allocate_slots_reg_for(raw_base_val);
            if ctx.reg_cache.rdi != Some(raw_base_val) {
                emit_load_r64(ctx.code, RDI, slot_disp(ctx.slot, raw_base_val)?);
                ctx.reg_cache.rdi = Some(raw_base_val);
            }
            emit_load_r64_from_base(ctx.code, reg, RDI, ObjHeader::SLOTS_OFFSET as i32);
            ctx.reg_cache.set_slots_reg(raw_base_val, reg);
            reg
        }
    };
    let out = slot_disp(ctx.slot, iv)?;
    let elide = ctx.can_elide_store(iv);
    emit_load_raw_elem(ctx, iv, kind, slots_reg, out, elide)?;
    ctx.reg_cache.set_slots_reg(raw_base_val, slots_reg);
    ctx.reg_cache.edi = None;
    ctx.reg_cache.guarded_shape = None;
    Ok(())
}
pub(super) fn emit_array_len(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
) -> Result<(), BackendError> {
    use crate::value::ObjHeader;
    let len_base_val = node.operands()[0];
    if !matches!(ctx.func.value_type(len_base_val), IrType::Val | IrType::Ptr(_)) {
        let site = emit_jmp_placeholder(ctx.code);
        ctx.record_bail(site, crate::jit::deopt::DeoptKind::ShapeMismatch);
        return Ok(());
    }
    let non_null_proven = ctx.func.is_receiver_non_null_proven(iv);
    let shape_proven = ctx.func.is_shape_proven(iv);
    if ctx.reg_cache.rdi != Some(len_base_val) {
        emit_load_r64(ctx.code, RDI, slot_disp(ctx.slot, len_base_val)?);
        ctx.reg_cache.rdi = Some(len_base_val);
    }
    if !non_null_proven {
        emit_receiver_null_guard(ctx, RDI);
    }
    if !shape_proven {
        emit_load_r32_from_base(ctx.code, RAX, RDI, ObjHeader::SHAPE_ID_OFFSET as i32);
        emit_cmp_eax_imm32(ctx.code, crate::value::ARRAY_SHAPE_ID);
        let ok_arr_site = emit_jcc_placeholder(ctx.code, 0x84);
        emit_cmp_eax_imm32(ctx.code, crate::value::TYPED_ARRAY_MIN_SHAPE_ID);
        let site = emit_jcc_placeholder(ctx.code, 0x82);
        ctx.record_bail(site, crate::jit::deopt::DeoptKind::ShapeMismatch);
        let ok_pos = ctx.code.len();
        let disp = i32::try_from(ok_pos as i64 - (ok_arr_site as i64 + 4))
            .map_err(|_| BackendError::UnsupportedShape("je displacement exceeds rel32"))?;
        ctx.code[ok_arr_site..ok_arr_site + 4].copy_from_slice(&disp.to_le_bytes());
    }
    emit_load_r32_from_base(ctx.code, RAX, RDI, ObjHeader::LEN_OFFSET as i32);
    emit_store_r32(ctx.code, RAX, slot_disp(ctx.slot, iv)?);
    ctx.reg_cache.rdi = Some(len_base_val);
    ctx.reg_cache.eax = Some(iv);
    ctx.reg_cache.xmm0 = None;
    ctx.reg_cache.edi = None;
    Ok(())
}

fn emit_store_payload_and_tag(
    ctx: &mut InstEmitCtx,
    node: &crate::jit::ir::Node,
    expected_tag: Option<u32>,
    slots_reg: u8,
    bounds_clobbered_eax: bool,
) -> Result<(), BackendError> {
    use crate::value::JitValue;
    if let Some(tag_const) = expected_tag {
        emit_store_imm32_sib_disp8(
            ctx.code,
            slots_reg,
            RSI,
            SibScale::X1,
            JitValue::TAG_OFFSET as i8,
            tag_const,
        );
    }
    let store_base_val = node.operands()[0];
    let store_val = node.operands()[2];
    let val_disp = slot_disp(ctx.slot, store_val)?;
    match node.ty {
        IrType::I32 | IrType::Bool => {
            if bounds_clobbered_eax || ctx.reg_cache.eax != Some(store_val) {
                emit_load_r32(ctx.code, RAX, val_disp);
            }
            emit_store_r64_sib_disp8(
                ctx.code,
                RAX,
                slots_reg,
                RSI,
                SibScale::X1,
                JitValue::PAYLOAD_OFFSET as i8,
            );
        }
        IrType::F64 => {
            if ctx.reg_cache.xmm0 != Some(store_val) {
                emit_load_xmm(ctx.code, XMM0, val_disp);
            }
            emit_store_xmm_sib_disp8(
                ctx.code,
                XMM0,
                slots_reg,
                RSI,
                SibScale::X1,
                JitValue::PAYLOAD_OFFSET as i8,
            );
        }
        IrType::Val | IrType::Ptr(_) => {
            if bounds_clobbered_eax || ctx.reg_cache.eax != Some(store_val) {
                emit_load_r64(ctx.code, RAX, val_disp);
            }
            emit_store_r64_sib_disp8(
                ctx.code,
                RAX,
                slots_reg,
                RSI,
                SibScale::X1,
                JitValue::PAYLOAD_OFFSET as i8,
            );
            ctx.code.extend_from_slice(&[0x48, 0x83, 0xF8, 0x01]);
            emit_mov_edx_imm32(ctx.code, crate::value::ValueTag::Object as u32);
            ctx.code.extend_from_slice(&[0x0F, 0x46, 0xD0]);
            emit_store_r32_sib_disp8(
                ctx.code,
                RDX,
                slots_reg,
                RSI,
                SibScale::X1,
                JitValue::TAG_OFFSET as i8,
            );
        }
    }
    ctx.reg_cache.set_slots_reg(store_base_val, slots_reg);
    match node.ty {
        IrType::I32 | IrType::Bool => {
            ctx.reg_cache.eax = Some(store_val);
            ctx.reg_cache.xmm0 = None;
        }
        IrType::F64 => {
            ctx.reg_cache.xmm0 = Some(store_val);
            ctx.reg_cache.eax = None;
        }
        IrType::Val | IrType::Ptr(_) => {
            ctx.reg_cache.eax = None;
            ctx.reg_cache.xmm0 = None;
        }
    }
    ctx.reg_cache.edi = None;
    ctx.reg_cache.guarded_shape = None;
    Ok(())
}

pub(super) fn emit_store(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
) -> Result<(), BackendError> {
    use crate::value::ObjHeader;
    let expected_tag = match node.ty {
        IrType::Val | IrType::Ptr(_) => None,
        other => Some(super::super::expected_value_tag(other)?),
    };
    debug_assert!(
        ObjHeader::SLOT_STRIDE.is_power_of_two(),
        "SLOT_STRIDE must be a power of two to scale the index by a shift"
    );
    let stride_shift = u8::try_from(ObjHeader::SLOT_STRIDE.trailing_zeros())
        .map_err(|_| BackendError::UnsupportedShape("SLOT_STRIDE shift exceeds u8"))?;
    let store_base_val = node.operands()[0];
    let store_idx_val = node.operands()[1];
    if !matches!(ctx.func.value_type(store_base_val), IrType::Val | IrType::Ptr(_)) {
        let site = emit_jmp_placeholder(ctx.code);
        ctx.record_bail(site, crate::jit::deopt::DeoptKind::ShapeMismatch);
        return Ok(());
    }
    let slh = crate::jit::slh::is_enabled();
    let bounds_proven = ctx.func.is_bounds_proven(iv) && !slh;
    let shape_proven = ctx.func.is_shape_proven(iv);
    let non_null_proven = is_base_non_null_proven(ctx.func, ctx.pins, store_base_val, iv);
    let slots_cached = ctx.reg_cache.get_slots_reg_for(store_base_val, ctx.pins, ctx.pin_reg_map);

    let need_rdi = !non_null_proven || !shape_proven || !bounds_proven;
    if need_rdi && ctx.reg_cache.rdi != Some(store_base_val) {
        emit_load_r64(ctx.code, RDI, slot_disp(ctx.slot, store_base_val)?);
        ctx.reg_cache.rdi = Some(store_base_val);
    }
    if !non_null_proven {
        emit_receiver_null_guard(ctx, RDI);
    }
    if !shape_proven {
        emit_load_r32_from_base(ctx.code, RAX, RDI, ObjHeader::SHAPE_ID_OFFSET as i32);
        emit_cmp_eax_imm32(ctx.code, crate::value::ARRAY_SHAPE_ID);
        let shape_site = emit_jcc_placeholder(ctx.code, 0x85);
        ctx.record_bail(shape_site, crate::jit::deopt::DeoptKind::ShapeMismatch);
        ctx.reg_cache.eax = None;
    }
    if ctx.reg_cache.rsi_scaled != Some((store_base_val, store_idx_val, stride_shift)) {
        if ctx.reg_cache.eax == Some(store_idx_val) {
            ctx.code.extend_from_slice(&[0x89, 0xC6]);
        } else {
            emit_load_r32(ctx.code, RSI, slot_disp(ctx.slot, store_idx_val)?);
        }
        if !bounds_proven {
            emit_load_r32_from_base(ctx.code, RAX, RDI, ObjHeader::LEN_OFFSET as i32);
            ctx.reg_cache.eax = None;
            emit_cmp_r32(ctx.code, RSI, RAX);
            let site = emit_jcc_placeholder(ctx.code, 0x83);
            ctx.record_bail(site, crate::jit::deopt::DeoptKind::BoundsCheck);
            if slh {
                emit_slh_index_mask(ctx.code, RSI, RAX);
            }
        }
        emit_shl_r64_imm(ctx.code, RSI, stride_shift);
        ctx.reg_cache.rsi_scaled = Some((store_base_val, store_idx_val, stride_shift));
    }
    let slots_reg = match slots_cached {
        Some(reg) => reg,
        None => {
            let reg = ctx.reg_cache.allocate_slots_reg_for(store_base_val);
            if ctx.reg_cache.rdi != Some(store_base_val) {
                emit_load_r64(ctx.code, RDI, slot_disp(ctx.slot, store_base_val)?);
                ctx.reg_cache.rdi = Some(store_base_val);
            }
            emit_load_r64_from_base(ctx.code, reg, RDI, ObjHeader::SLOTS_OFFSET as i32);
            ctx.reg_cache.set_slots_reg(store_base_val, reg);
            reg
        }
    };
    emit_store_payload_and_tag(ctx, node, expected_tag, slots_reg, !bounds_proven || !shape_proven)
}

fn emit_store_raw_elem(
    ctx: &mut InstEmitCtx,
    kind: crate::value::TypedArrayKind,
    slots_reg: u8,
    store_val: ValueId,
    val_disp: i32,
    bounds_clobbered_eax: bool,
) -> Result<(), BackendError> {
    use crate::value::TypedArrayKind;
    let val_ty = ctx.func.value_type(store_val);
    match kind {
        TypedArrayKind::Float64 => {
            if val_ty != IrType::F64 {
                return Err(BackendError::UnsupportedShape("StoreRaw(Float64) requires F64 value"));
            }
            if ctx.reg_cache.xmm0 != Some(store_val) {
                emit_load_xmm(ctx.code, XMM0, val_disp);
            }
            emit_store_xmm_sib(ctx.code, XMM0, slots_reg, RSI, SibScale::X8);
        }
        TypedArrayKind::Float32 => {
            if val_ty != IrType::F64 {
                return Err(BackendError::UnsupportedShape("StoreRaw(Float32) requires F64 value"));
            }
            if ctx.reg_cache.xmm0 != Some(store_val) {
                emit_load_xmm(ctx.code, XMM0, val_disp);
            }
            emit_store_f64_as_f32_sib(ctx.code, slots_reg, RSI);
        }
        TypedArrayKind::Int32 | TypedArrayKind::Uint32 => {
            if val_ty != IrType::I32 {
                return Err(BackendError::UnsupportedShape("StoreRaw(4) requires I32 value"));
            }
            if bounds_clobbered_eax || ctx.reg_cache.eax != Some(store_val) {
                emit_load_r32(ctx.code, RAX, val_disp);
            }
            emit_store_r32_sib(ctx.code, RAX, slots_reg, RSI, SibScale::X4);
        }
        TypedArrayKind::Int16 | TypedArrayKind::Uint16 => {
            if val_ty != IrType::I32 {
                return Err(BackendError::UnsupportedShape("StoreRaw(2) requires I32 value"));
            }
            if bounds_clobbered_eax || ctx.reg_cache.eax != Some(store_val) {
                emit_load_r32(ctx.code, RAX, val_disp);
            }
            emit_store_u16_sib(ctx.code, RAX, slots_reg, RSI, SibScale::X2);
        }
        TypedArrayKind::Int8 | TypedArrayKind::Uint8 | TypedArrayKind::Uint8Clamped => {
            if val_ty != IrType::I32 {
                return Err(BackendError::UnsupportedShape("StoreRaw(1) requires I32 value"));
            }
            if bounds_clobbered_eax || ctx.reg_cache.eax != Some(store_val) {
                emit_load_r32(ctx.code, RAX, val_disp);
            }
            emit_store_u8_sib(ctx.code, RAX, slots_reg, RSI, SibScale::X1);
        }
    }
    Ok(())
}

pub(super) fn emit_store_raw(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
) -> Result<(), BackendError> {
    use crate::value::ObjHeader;
    let kind = ctx
        .func
        .store_raw_kind(iv)
        .ok_or(BackendError::UnsupportedShape("StoreRaw node has no TypedArrayKind metadata"))?;
    let raw_base_val = node.operands()[0];
    let raw_idx_val = node.operands()[1];
    if !matches!(ctx.func.value_type(raw_base_val), IrType::Val | IrType::Ptr(_)) {
        let site = emit_jmp_placeholder(ctx.code);
        ctx.record_bail(site, crate::jit::deopt::DeoptKind::ShapeMismatch);
        return Ok(());
    }
    let slh = crate::jit::slh::is_enabled();
    let bounds_proven = ctx.func.is_bounds_proven(iv) && !slh;
    let shape_proven = ctx.func.is_shape_proven(iv);
    let expected_shape_id = kind.shape_id();
    let non_null_proven = is_base_non_null_proven(ctx.func, ctx.pins, raw_base_val, iv);
    let slots_cached = ctx.reg_cache.get_slots_reg_for(raw_base_val, ctx.pins, ctx.pin_reg_map);

    let need_rdi = !non_null_proven || !shape_proven || !bounds_proven || slots_cached.is_none();
    if need_rdi && ctx.reg_cache.rdi != Some(raw_base_val) {
        emit_load_r64(ctx.code, RDI, slot_disp(ctx.slot, raw_base_val)?);
        ctx.reg_cache.rdi = Some(raw_base_val);
    }
    if !non_null_proven {
        emit_receiver_null_guard(ctx, RDI);
    }
    if !shape_proven {
        emit_load_r32_from_base(ctx.code, RAX, RDI, ObjHeader::SHAPE_ID_OFFSET as i32);
        emit_cmp_eax_imm32(ctx.code, expected_shape_id);
        let shape_site = emit_jcc_placeholder(ctx.code, 0x85);
        ctx.record_bail(shape_site, crate::jit::deopt::DeoptKind::ShapeMismatch);
        ctx.reg_cache.eax = None;
    }
    if ctx.reg_cache.eax == Some(raw_idx_val) {
        ctx.code.extend_from_slice(&[0x89, 0xC6]);
    } else {
        emit_load_r32(ctx.code, RSI, slot_disp(ctx.slot, raw_idx_val)?);
    }
    ctx.reg_cache.rsi_scaled = None;
    if !bounds_proven {
        emit_load_r32_from_base(ctx.code, RAX, RDI, ObjHeader::LEN_OFFSET as i32);
        ctx.reg_cache.eax = None;
        emit_cmp_r32(ctx.code, RSI, RAX);
        let site = emit_jcc_placeholder(ctx.code, 0x83);
        ctx.record_bail(site, crate::jit::deopt::DeoptKind::BoundsCheck);
        if slh {
            emit_slh_index_mask(ctx.code, RSI, RAX);
        }
    }
    let slots_reg = match slots_cached {
        Some(reg) => reg,
        None => {
            let reg = ctx.reg_cache.allocate_slots_reg_for(raw_base_val);
            if ctx.reg_cache.rdi != Some(raw_base_val) {
                emit_load_r64(ctx.code, RDI, slot_disp(ctx.slot, raw_base_val)?);
                ctx.reg_cache.rdi = Some(raw_base_val);
            }
            emit_load_r64_from_base(ctx.code, reg, RDI, ObjHeader::SLOTS_OFFSET as i32);
            ctx.reg_cache.set_slots_reg(raw_base_val, reg);
            reg
        }
    };
    let store_val = node.operands()[2];
    let val_disp = slot_disp(ctx.slot, store_val)?;
    emit_store_raw_elem(
        ctx,
        kind,
        slots_reg,
        store_val,
        val_disp,
        !bounds_proven || !shape_proven,
    )?;
    ctx.reg_cache.set_slots_reg(raw_base_val, slots_reg);
    ctx.reg_cache.eax = None;
    ctx.reg_cache.xmm0 = None;
    ctx.reg_cache.edi = None;
    ctx.reg_cache.guarded_shape = None;
    Ok(())
}
