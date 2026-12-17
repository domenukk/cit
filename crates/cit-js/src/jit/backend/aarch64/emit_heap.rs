use super::*;

const CSET_W0_EQ: u32 = 0x1A9F_17E0;
const CSET_W0_LS: u32 = 0x1A9F_87E0;
const MOV_X15_X14: u32 = 0xAA0E_03EF;

fn emit_boxed_slot_load(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node_ty: IrType,
    expected_tag: u32,
    out_off: i32,
) -> Result<(), BackendError> {
    use crate::value::JitValue;
    if !ctx.func.is_type_proven(iv) {
        emit_load_w_base(ctx.code, 14, 13, JitValue::TAG_OFFSET as i32)?;
        if node_ty == IrType::I32 {
            emit_cmp_w_imm(ctx.code, 14, crate::value::ValueTag::I32 as u32)?;
            let b_eq = emit_bcond_placeholder(ctx.code, COND_EQ);
            emit_cmp_w_imm(ctx.code, 14, crate::value::ValueTag::Int as u32)?;
            ctx.bail_sites.push(emit_bcond_placeholder(ctx.code, COND_NE));
            let ok_target = ctx.code.len();
            super::patch::patch_bcond19(ctx.code, b_eq as u32, ok_target as i64 - b_eq as i64)
                .map_err(|_| BackendError::UnsupportedShape("B.EQ displacement out of range"))?;
        } else if matches!(node_ty, IrType::Val | IrType::Ptr(_)) {
            emit_cmp_w_imm(ctx.code, 14, crate::value::ValueTag::Object as u32)?;
            let b_obj = emit_bcond_placeholder(ctx.code, COND_EQ);
            emit_cmp_w_imm(ctx.code, 14, crate::value::ValueTag::Null as u32)?;
            ctx.bail_sites.push(emit_bcond_placeholder(ctx.code, COND_HI));
            let ok_target = ctx.code.len();
            super::patch::patch_bcond19(ctx.code, b_obj as u32, ok_target as i64 - b_obj as i64)
                .map_err(|_| BackendError::UnsupportedShape("B.EQ displacement out of range"))?;
        } else {
            emit_cmp_w_imm(ctx.code, 14, expected_tag)?;
            ctx.bail_sites.push(emit_bcond_placeholder(ctx.code, COND_NE));
        }
    }
    match node_ty {
        IrType::I32 | IrType::Bool => {
            emit_load_w_base(ctx.code, 15, 13, JitValue::PAYLOAD_OFFSET as i32)?;
            emit_store_w(ctx.code, 15, out_off)?;
        }
        IrType::F64 => {
            emit_load_d_base(ctx.code, D16, 13, JitValue::PAYLOAD_OFFSET as i32)?;
            emit_store_d(ctx.code, D16, out_off)?;
        }
        IrType::Val | IrType::Ptr(_) => {
            emit_load_w_base(ctx.code, 14, 13, JitValue::TAG_OFFSET as i32)?;
            emit_load_x_base(ctx.code, 15, 13, JitValue::PAYLOAD_OFFSET as i32)?;
            emit_cmp_w_imm(ctx.code, 14, crate::value::ValueTag::Null as u32)?;
            let b_not_nullish = emit_bcond_placeholder(ctx.code, COND_HI);
            emit_u32(ctx.code, MOV_X15_X14);
            let done_pos = ctx.code.len();
            super::patch::patch_bcond19(
                ctx.code,
                b_not_nullish as u32,
                done_pos as i64 - b_not_nullish as i64,
            )
            .map_err(|_| BackendError::UnsupportedShape("B.HI displacement out of range"))?;
            emit_store_x(ctx.code, 15, out_off)?;
        }
    }
    Ok(())
}

fn emit_boxed_slot_store(
    ctx: &mut InstEmitCtx,
    node_ty: IrType,
    tag: u32,
    val_disp: i32,
) -> Result<(), BackendError> {
    use crate::value::{JitValue, ValueTag};
    if matches!(node_ty, IrType::Val | IrType::Ptr(_)) {
        emit_load_x(ctx.code, 15, val_disp)?;
        emit_cmp_x_imm(ctx.code, 15, ValueTag::Null as u32)?;
        let b_is_obj = emit_bcond_placeholder(ctx.code, COND_HI);
        emit_store_w_base(ctx.code, 15, 13, JitValue::TAG_OFFSET as i32)?;
        emit_movz_x(ctx.code, 14, 0, 0);
        emit_store_x_base(ctx.code, 14, 13, JitValue::PAYLOAD_OFFSET as i32)?;
        let b_done = emit_b_placeholder(ctx.code);
        let obj_pos = ctx.code.len();
        super::patch::patch_bcond19(ctx.code, b_is_obj as u32, obj_pos as i64 - b_is_obj as i64)
            .map_err(|_| BackendError::UnsupportedShape("B.HI displacement out of range"))?;
        emit_movz_x(ctx.code, 14, ValueTag::Object as u16, 0);
        emit_store_w_base(ctx.code, 14, 13, JitValue::TAG_OFFSET as i32)?;
        emit_store_x_base(ctx.code, 15, 13, JitValue::PAYLOAD_OFFSET as i32)?;
        let done_pos = ctx.code.len();
        super::patch::patch_jump26(ctx.code, b_done as u32, done_pos as i64 - b_done as i64)
            .map_err(|_| BackendError::UnsupportedShape("B displacement out of range"))?;
        return Ok(());
    }
    let tag16 = u16::try_from(tag)
        .map_err(|_| BackendError::UnsupportedShape("value tag exceeds MOVZ imm16"))?;
    emit_movz_x(ctx.code, 14, tag16, 0);
    emit_store_w_base(ctx.code, 14, 13, JitValue::TAG_OFFSET as i32)?;
    match node_ty {
        IrType::I32 | IrType::Bool => {
            emit_load_w(ctx.code, 15, val_disp)?;
            emit_store_x_base(ctx.code, 15, 13, JitValue::PAYLOAD_OFFSET as i32)?;
        }
        IrType::F64 => {
            emit_load_d(ctx.code, D16, val_disp)?;
            emit_store_d_base(ctx.code, D16, 13, JitValue::PAYLOAD_OFFSET as i32)?;
        }
        IrType::Val | IrType::Ptr(_) => {
            emit_load_x(ctx.code, 15, val_disp)?;
            emit_store_x_base(ctx.code, 15, 13, JitValue::PAYLOAD_OFFSET as i32)?;
        }
    }
    Ok(())
}

fn emit_unconditional_bail(ctx: &mut InstEmitCtx) -> Result<(), BackendError> {
    // `CMP wzr, #0; B.EQ bail` — always taken and compatible with `patch_bcond19`.
    emit_cmp_w_imm(ctx.code, 31, 0)?;
    ctx.bail_sites.push(emit_bcond_placeholder(ctx.code, COND_EQ));
    Ok(())
}

fn guard_receiver_is_heap_type(
    ctx: &mut InstEmitCtx,
    base_v: ValueId,
) -> Result<bool, BackendError> {
    if !matches!(ctx.func.value_type(base_v), IrType::Val | IrType::Ptr(_)) {
        emit_unconditional_bail(ctx)?;
        return Ok(false);
    }
    Ok(true)
}

pub(super) fn emit_is_null_or_undefined(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
) -> Result<(), BackendError> {
    let op0 = node.operands()[0];
    let dst_disp = slot_disp(ctx.slot, iv)?;
    if !matches!(ctx.func.value_type(op0), IrType::Val | IrType::Ptr(_)) {
        emit_mov_w_imm32(ctx.code, ARG_REGS[0], 0);
        emit_store_w(ctx.code, ARG_REGS[0], dst_disp)?;
        return Ok(());
    }
    let src_disp = slot_disp(ctx.slot, op0)?;
    emit_load_x(ctx.code, ARG_REGS[0], src_disp)?;
    emit_cmp_x_imm(ctx.code, ARG_REGS[0], crate::value::ValueTag::Null as u32)?;
    emit_u32(ctx.code, CSET_W0_LS);
    emit_store_w(ctx.code, ARG_REGS[0], dst_disp)?;
    Ok(())
}

pub(super) fn emit_cmp_strict_val(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
) -> Result<(), BackendError> {
    let op0 = node.operands()[0];
    let op1 = node.operands()[1];
    let lhs_disp = slot_disp(ctx.slot, op0)?;
    let rhs_disp = slot_disp(ctx.slot, op1)?;
    let dst_disp = slot_disp(ctx.slot, iv)?;
    let ty0 = ctx.func.value_type(op0);
    let ty1 = ctx.func.value_type(op1);

    if matches!((ty0, ty1), (IrType::Val | IrType::Ptr(_), IrType::Val | IrType::Ptr(_))) {
        emit_load_x(ctx.code, ARG_REGS[0], lhs_disp)?;
        emit_load_x(ctx.code, ARG_REGS[1], rhs_disp)?;
        emit_cmp_x_reg(ctx.code, ARG_REGS[0], ARG_REGS[1]);
        emit_u32(ctx.code, CSET_W0_EQ);
        emit_store_w(ctx.code, ARG_REGS[0], dst_disp)?;
    } else if (ty0 == IrType::I32 && ty1 == IrType::I32)
        || (ty0 == IrType::Bool && ty1 == IrType::Bool)
    {
        emit_load_w(ctx.code, ARG_REGS[0], lhs_disp)?;
        emit_load_w(ctx.code, ARG_REGS[1], rhs_disp)?;
        emit_cmp_w_reg(ctx.code, ARG_REGS[0], ARG_REGS[1]);
        emit_u32(ctx.code, CSET_W0_EQ);
        emit_store_w(ctx.code, ARG_REGS[0], dst_disp)?;
    } else if ty0 == IrType::F64 && ty1 == IrType::F64 {
        emit_cmp_f64(ctx, iv, node, "cmp_eq_f64")?;
    } else {
        emit_mov_w_imm32(ctx.code, ARG_REGS[0], 0);
        emit_store_w(ctx.code, ARG_REGS[0], dst_disp)?;
    }
    Ok(())
}

pub(super) fn emit_cmp_loose_val(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
) -> Result<(), BackendError> {
    let op0 = node.operands()[0];
    let op1 = node.operands()[1];
    let lhs_disp = slot_disp(ctx.slot, op0)?;
    let rhs_disp = slot_disp(ctx.slot, op1)?;
    let dst_disp = slot_disp(ctx.slot, iv)?;
    let ty0 = ctx.func.value_type(op0);
    let ty1 = ctx.func.value_type(op1);

    if matches!((ty0, ty1), (IrType::Val | IrType::Ptr(_), IrType::Val | IrType::Ptr(_))) {
        emit_load_x(ctx.code, ARG_REGS[0], lhs_disp)?;
        emit_load_x(ctx.code, ARG_REGS[1], rhs_disp)?;
        emit_cmp_x_reg(ctx.code, ARG_REGS[0], ARG_REGS[1]);
        let beq_true = emit_bcond_placeholder(ctx.code, COND_EQ);
        emit_cmp_x_imm(ctx.code, ARG_REGS[0], crate::value::ValueTag::Null as u32)?;
        let bhi_0 = emit_bcond_placeholder(ctx.code, COND_HI);
        emit_cmp_x_imm(ctx.code, ARG_REGS[1], crate::value::ValueTag::Null as u32)?;
        let bhi_1 = emit_bcond_placeholder(ctx.code, COND_HI);

        let true_pos = ctx.code.len();
        super::patch::patch_bcond19(ctx.code, beq_true as u32, true_pos as i64 - beq_true as i64)
            .map_err(|_| BackendError::UnsupportedShape("B.EQ displacement out of range"))?;
        emit_mov_w_imm32(ctx.code, ARG_REGS[0], 1);
        let b_end = emit_b_placeholder(ctx.code);

        let false_pos = ctx.code.len();
        super::patch::patch_bcond19(ctx.code, bhi_0 as u32, false_pos as i64 - bhi_0 as i64)
            .map_err(|_| BackendError::UnsupportedShape("B.HI displacement out of range"))?;
        super::patch::patch_bcond19(ctx.code, bhi_1 as u32, false_pos as i64 - bhi_1 as i64)
            .map_err(|_| BackendError::UnsupportedShape("B.HI displacement out of range"))?;
        emit_mov_w_imm32(ctx.code, ARG_REGS[0], 0);
        let end_pos = ctx.code.len();
        super::patch::patch_jump26(ctx.code, b_end as u32, end_pos as i64 - b_end as i64)
            .map_err(|_| BackendError::UnsupportedShape("B displacement out of range"))?;
        emit_store_w(ctx.code, ARG_REGS[0], dst_disp)?;
    } else if (ty0 == IrType::I32 && ty1 == IrType::I32)
        || (ty0 == IrType::Bool && ty1 == IrType::Bool)
    {
        emit_load_w(ctx.code, ARG_REGS[0], lhs_disp)?;
        emit_load_w(ctx.code, ARG_REGS[1], rhs_disp)?;
        emit_cmp_w_reg(ctx.code, ARG_REGS[0], ARG_REGS[1]);
        emit_u32(ctx.code, CSET_W0_EQ);
        emit_store_w(ctx.code, ARG_REGS[0], dst_disp)?;
    } else if ty0 == IrType::F64 && ty1 == IrType::F64 {
        emit_cmp_f64(ctx, iv, node, "cmp_eq_f64")?;
    } else {
        emit_mov_w_imm32(ctx.code, ARG_REGS[0], 0);
        emit_store_w(ctx.code, ARG_REGS[0], dst_disp)?;
    }
    Ok(())
}

pub(super) fn emit_cmp_f64(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
    key: &str,
) -> Result<(), BackendError> {
    let st = stencil(key).ok_or(BackendError::UnsupportedOp(node.op))?;
    let op0 = node.operands()[0];
    let op1 = node.operands()[1];
    if ctx.reg_cache.d0 != Some(op0) {
        emit_load_d(ctx.code, 0, slot_disp(ctx.slot, op0)?)?;
    }
    emit_load_d(ctx.code, 1, slot_disp(ctx.slot, op1)?)?;
    ctx.code.extend_from_slice(&st.bytes[..st.ret_off]);
    if !ctx.can_elide_store(iv) {
        emit_store_w(ctx.code, ARG_REGS[0], slot_disp(ctx.slot, iv)?)?;
    }
    ctx.reg_cache.w0 = Some(iv);
    ctx.reg_cache.d0 = None;
    Ok(())
}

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
            emit_load_w(ctx.code, W9, src)?;
            emit_store_w(ctx.code, W9, dst)?;
        }
        IrType::F64 => {
            emit_load_d(ctx.code, D16, src)?;
            emit_store_d(ctx.code, D16, dst)?;
        }
        IrType::Val | IrType::Ptr(_) => {
            emit_load_x(ctx.code, W9, src)?;
            emit_store_x(ctx.code, W9, dst)?;
        }
    }
    Ok(())
}

pub(super) fn emit_alloc(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
) -> Result<(), BackendError> {
    const ALLOC_CALL_AREA: u32 = 32;
    const LR_SAVE_DISP: i32 = 16;
    emit_load_w(ctx.code, ARG_REGS[1], slot_disp(ctx.slot, node.operands()[0])?)?;
    emit_frame_adjust(ctx.code, true, ALLOC_CALL_AREA)?;
    emit_store_x(ctx.code, LR, LR_SAVE_DISP)?;
    emit_mov_reg_sp(ctx.code, ARG_REGS[0]);
    emit_mov_w_imm32(
        ctx.code,
        ARG_REGS[2],
        ctx.func.alloc_shape_id(iv).unwrap_or(crate::jit::ir::ShapeId::ARRAY).as_u32(),
    );
    emit_movabs_reg_hole(
        ctx.code,
        ctx.holes,
        "alloc_rt_helper_addr",
        IP0,
        crate::value::boajit_rt_alloc as *const () as usize as u64,
    )?;
    emit_blr(ctx.code, IP0);
    let code_offset = u32::try_from(ctx.code.len())
        .map_err(|_| BackendError::UnsupportedShape("emitted code exceeds u32 offset range"))?;
    let live_values = ctx.live_sets.get(&iv.0).cloned().unwrap_or_default();
    ctx.stackmaps.push(StackMapRecord { code_offset, live_values });
    emit_load_x(ctx.code, W9, JitValue::PAYLOAD_OFFSET as i32)?;
    emit_load_x(ctx.code, LR, LR_SAVE_DISP)?;
    emit_frame_adjust(ctx.code, false, ALLOC_CALL_AREA)?;
    ctx.bail_sites.push(emit_cbz_x_placeholder(ctx.code, W9));
    emit_store_x(ctx.code, W9, slot_disp(ctx.slot, iv)?)?;
    Ok(())
}

pub(super) fn emit_load(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
) -> Result<(), BackendError> {
    use crate::value::ObjHeader;
    let tag = match node.ty {
        IrType::Val | IrType::Ptr(_) => crate::value::ValueTag::Object as u32,
        other => super::super::expected_value_tag(other)?,
    };
    debug_assert!(
        ObjHeader::SLOT_STRIDE.is_power_of_two(),
        "SLOT_STRIDE must be a power of two to scale the index by a shift"
    );
    let stride_shift = u8::try_from(ObjHeader::SLOT_STRIDE.trailing_zeros())
        .map_err(|_| BackendError::UnsupportedShape("SLOT_STRIDE shift exceeds u8"))?;
    let base_v = node.operands()[0];
    let idx_v = node.operands()[1];
    if !guard_receiver_is_heap_type(ctx, base_v)? {
        return Ok(());
    }
    if ctx.reg_cache.base != Some(base_v) {
        emit_load_x(ctx.code, 9, slot_disp(ctx.slot, base_v)?)?;
        ctx.reg_cache.base = Some(base_v);
        ctx.reg_cache.slots = None;
        ctx.reg_cache.elem = None;
    }
    emit_receiver_null_guard(ctx, W9)?;
    emit_load_w_base(ctx.code, 11, 9, ObjHeader::SHAPE_ID_OFFSET as i32)?;
    emit_cmp_w_imm(ctx.code, 11, crate::value::ARRAY_SHAPE_ID)?;
    ctx.bail_sites.push(emit_bcond_placeholder(ctx.code, COND_NE));
    if ctx.reg_cache.idx != Some(idx_v) {
        emit_load_w(ctx.code, 10, slot_disp(ctx.slot, idx_v)?)?;
        ctx.reg_cache.idx = Some(idx_v);
        ctx.reg_cache.elem = None;
    }
    if !ctx.func.is_bounds_proven(iv) {
        emit_load_w_base(ctx.code, 11, 9, ObjHeader::LEN_OFFSET as i32)?;
        emit_cmp_w_reg(ctx.code, 10, 11);
        ctx.bail_sites.push(emit_bcond_placeholder(ctx.code, COND_HS));
    }
    if ctx.reg_cache.slots != Some(base_v) {
        emit_load_x_base(ctx.code, 12, 9, ObjHeader::SLOTS_OFFSET as i32)?;
        ctx.reg_cache.slots = Some(base_v);
        ctx.reg_cache.elem = None;
    }
    let elem_key = (base_v, idx_v, stride_shift);
    if ctx.reg_cache.elem != Some(elem_key) {
        emit_add_x_shifted(ctx.code, 13, 12, 10, stride_shift);
        ctx.reg_cache.elem = Some(elem_key);
    }
    let out_off = slot_disp(ctx.slot, iv)?;
    emit_boxed_slot_load(ctx, iv, node.ty, tag, out_off)
}

pub(super) fn emit_load_raw(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
) -> Result<(), BackendError> {
    use crate::value::{ObjHeader, TypedArrayKind};
    let kind = ctx
        .func
        .load_raw_kind(iv)
        .ok_or(BackendError::UnsupportedShape("LoadRaw node has no TypedArrayKind metadata"))?;
    let elem_size = kind.elem_size_u8();
    let stride_shift = elem_size.trailing_zeros() as u8;
    let expected_shape_id = kind.shape_id();
    let base_v = node.operands()[0];
    let idx_v = node.operands()[1];
    if !guard_receiver_is_heap_type(ctx, base_v)? {
        return Ok(());
    }
    if ctx.reg_cache.base != Some(base_v) {
        emit_load_x(ctx.code, 9, slot_disp(ctx.slot, base_v)?)?;
        ctx.reg_cache.base = Some(base_v);
        ctx.reg_cache.slots = None;
        ctx.reg_cache.elem = None;
    }
    if ctx.reg_cache.idx != Some(idx_v) {
        emit_load_w(ctx.code, 10, slot_disp(ctx.slot, idx_v)?)?;
        ctx.reg_cache.idx = Some(idx_v);
        ctx.reg_cache.elem = None;
    }
    emit_receiver_null_guard(ctx, W9)?;
    if !ctx.func.is_shape_proven(iv) {
        emit_load_w_base(ctx.code, 11, 9, ObjHeader::SHAPE_ID_OFFSET as i32)?;
        emit_cmp_w_u32(ctx.code, 11, 14, expected_shape_id)?;
        ctx.bail_sites.push(emit_bcond_placeholder(ctx.code, COND_NE));
    }
    if !ctx.func.is_bounds_proven(iv) {
        emit_load_w_base(ctx.code, 11, 9, ObjHeader::LEN_OFFSET as i32)?;
        emit_cmp_w_reg(ctx.code, 10, 11);
        ctx.bail_sites.push(emit_bcond_placeholder(ctx.code, COND_HS));
    }
    if ctx.reg_cache.slots != Some(base_v) {
        emit_load_x_base(ctx.code, 12, 9, ObjHeader::SLOTS_OFFSET as i32)?;
        ctx.reg_cache.slots = Some(base_v);
        ctx.reg_cache.elem = None;
    }
    let elem_key = (base_v, idx_v, stride_shift);
    if ctx.reg_cache.elem != Some(elem_key) {
        emit_add_x_shifted(ctx.code, 13, 12, 10, stride_shift);
        ctx.reg_cache.elem = Some(elem_key);
    }
    match kind {
        TypedArrayKind::Float64 => {
            emit_load_d_base(ctx.code, D16, 13, 0)?;
            emit_store_d(ctx.code, D16, slot_disp(ctx.slot, iv)?)?;
        }
        TypedArrayKind::Float32 => {
            emit_load_s_base(ctx.code, D16, 13, 0)?;
            emit_fcvt_d_from_s(ctx.code, D16, D16);
            emit_store_d(ctx.code, D16, slot_disp(ctx.slot, iv)?)?;
        }
        TypedArrayKind::Uint32 => {
            emit_load_w_base(ctx.code, 15, 13, 0)?;
            emit_ucvtf_d_from_w(ctx.code, D16, 15);
            emit_store_d(ctx.code, D16, slot_disp(ctx.slot, iv)?)?;
        }
        TypedArrayKind::Int32 => {
            emit_load_w_base(ctx.code, 15, 13, 0)?;
            emit_store_w(ctx.code, 15, slot_disp(ctx.slot, iv)?)?;
        }
        TypedArrayKind::Int16 => {
            emit_load_sh_base(ctx.code, 15, 13, 0)?;
            emit_store_w(ctx.code, 15, slot_disp(ctx.slot, iv)?)?;
        }
        TypedArrayKind::Uint16 => {
            emit_load_h_base(ctx.code, 15, 13, 0)?;
            emit_store_w(ctx.code, 15, slot_disp(ctx.slot, iv)?)?;
        }
        TypedArrayKind::Int8 => {
            emit_load_sb_base(ctx.code, 15, 13, 0)?;
            emit_store_w(ctx.code, 15, slot_disp(ctx.slot, iv)?)?;
        }
        TypedArrayKind::Uint8 | TypedArrayKind::Uint8Clamped => {
            emit_load_b_base(ctx.code, 15, 13, 0)?;
            emit_store_w(ctx.code, 15, slot_disp(ctx.slot, iv)?)?;
        }
    }
    Ok(())
}

pub(super) fn emit_array_len(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
) -> Result<(), BackendError> {
    use crate::value::ObjHeader;
    let base_v = node.operands()[0];
    if !guard_receiver_is_heap_type(ctx, base_v)? {
        return Ok(());
    }
    emit_load_x(ctx.code, 9, slot_disp(ctx.slot, base_v)?)?;
    emit_receiver_null_guard(ctx, W9)?;
    emit_load_w_base(ctx.code, 10, 9, ObjHeader::SHAPE_ID_OFFSET as i32)?;
    emit_cmp_w_imm(ctx.code, 10, crate::value::ARRAY_SHAPE_ID)?;
    let ok_arr_site = emit_bcond_placeholder(ctx.code, COND_EQ);
    emit_cmp_w_u32(ctx.code, 10, 14, crate::value::TYPED_ARRAY_MIN_SHAPE_ID)?;
    ctx.bail_sites.push(emit_bcond_placeholder(ctx.code, COND_LO));
    let ok_pos = ctx.code.len();
    super::patch::patch_bcond19(ctx.code, ok_arr_site as u32, ok_pos as i64 - ok_arr_site as i64)
        .map_err(|_| BackendError::UnsupportedShape("B.EQ displacement out of range"))?;
    emit_load_w_base(ctx.code, 10, 9, ObjHeader::LEN_OFFSET as i32)?;
    emit_store_w(ctx.code, 10, slot_disp(ctx.slot, iv)?)?;
    Ok(())
}

fn emit_get_field_stub_body(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node_ty: IrType,
    expected_tag: u32,
    stub_slot_byte_offset: u32,
) -> Result<(), BackendError> {
    use crate::value::ObjHeader;
    emit_load_x_base(ctx.code, 12, 9, ObjHeader::SLOTS_OFFSET as i32)?;
    if stub_slot_byte_offset > 0 {
        emit_add_x_imm(ctx.code, 13, 12, stub_slot_byte_offset)?;
    } else {
        emit_u32(ctx.code, 0xAA0C_03ED);
    }

    let out_off = slot_disp(ctx.slot, iv)?;
    emit_boxed_slot_load(ctx, iv, node_ty, expected_tag, out_off)
}

pub(super) fn emit_get_field(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
) -> Result<(), BackendError> {
    use crate::value::ObjHeader;
    let meta = ctx
        .func
        .field_meta(iv)
        .ok_or(BackendError::UnsupportedShape("GetField node has no FieldMeta side-table entry"))?;
    let expected_tag = match node.ty {
        IrType::Val | IrType::Ptr(_) => crate::value::ValueTag::Object as u32,
        other => super::super::expected_value_tag(other)?,
    };
    let base_v = node.operands()[0];
    if !guard_receiver_is_heap_type(ctx, base_v)? {
        return Ok(());
    }
    emit_load_x(ctx.code, 9, slot_disp(ctx.slot, base_v)?)?;
    emit_receiver_null_guard(ctx, W9)?;
    emit_load_w_base(ctx.code, 10, 9, ObjHeader::SHAPE_ID_OFFSET as i32)?;
    let stubs = meta.stubs_for_type(node.ty);
    crate::jit::backend::validate_inline_field_stubs(&stubs)?;

    let mut end_placeholders = Vec::new();
    let num_stubs = stubs.len();

    for (i, stub) in stubs.iter().enumerate() {
        emit_cmp_w_imm(ctx.code, 10, stub.shape_id.as_u32())?;
        let stub_slot_byte_offset =
            crate::jit::backend::checked_field_slot_offset_u32(stub.slot_offset, 0)?;
        if i < num_stubs - 1 {
            let next_stub_site = emit_bcond_placeholder(ctx.code, COND_NE);
            emit_get_field_stub_body(ctx, iv, node.ty, expected_tag, stub_slot_byte_offset)?;
            end_placeholders.push(emit_b_placeholder(ctx.code));

            let target = ctx.code.len();
            let disp = i32::try_from(target as isize - next_stub_site as isize)
                .map_err(|_| BackendError::UnsupportedShape("bcond offset overflow"))?;
            super::patch::patch_bcond19(ctx.code, next_stub_site as u32, disp as i64)
                .map_err(|_| BackendError::UnsupportedShape("patch bcond failed"))?;
            emit_load_w_base(ctx.code, 10, 9, ObjHeader::SHAPE_ID_OFFSET as i32)?;
        } else {
            ctx.bail_sites.push(emit_bcond_placeholder(ctx.code, COND_NE));
            emit_get_field_stub_body(ctx, iv, node.ty, expected_tag, stub_slot_byte_offset)?;
        }
    }

    let target = ctx.code.len();
    for site in end_placeholders {
        let disp = i32::try_from(target as isize - site as isize)
            .map_err(|_| BackendError::UnsupportedShape("b offset overflow"))?;
        super::patch::patch_jump26(ctx.code, site as u32, disp as i64)
            .map_err(|_| BackendError::UnsupportedShape("patch jump26 failed"))?;
    }
    Ok(())
}

pub(super) fn emit_set_field(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
) -> Result<(), BackendError> {
    use crate::value::{ObjHeader, ValueTag};
    let meta = ctx
        .func
        .field_meta(iv)
        .ok_or(BackendError::UnsupportedShape("SetField node has no FieldMeta side-table entry"))?;
    let base_v = node.operands()[0];
    let val_op = node.operands()[1];
    if !guard_receiver_is_heap_type(ctx, base_v)? {
        return Ok(());
    }
    let val_ty = ctx.func.value_type(val_op);
    let tag = match val_ty {
        IrType::Val | IrType::Ptr(_) => ValueTag::Object as u32,
        other => super::super::expected_value_tag(other)?,
    };
    let stubs = meta.stubs_for_type(val_ty);
    crate::jit::backend::validate_inline_field_stubs(&stubs)?;
    let val_disp = slot_disp(ctx.slot, val_op)?;

    emit_load_x(ctx.code, 9, slot_disp(ctx.slot, base_v)?)?;
    emit_receiver_null_guard(ctx, W9)?;
    emit_load_w_base(ctx.code, 10, 9, ObjHeader::SHAPE_ID_OFFSET as i32)?;

    let mut end_placeholders = Vec::new();
    let num_stubs = stubs.len();
    for (i, stub) in stubs.iter().enumerate() {
        emit_cmp_w_imm(ctx.code, 10, stub.shape_id.as_u32())?;
        let slot_byte_offset =
            crate::jit::backend::checked_field_slot_offset_u32(stub.slot_offset, 0)?;
        if i < num_stubs - 1 {
            let next_stub_site = emit_bcond_placeholder(ctx.code, COND_NE);
            emit_load_x_base(ctx.code, 12, 9, ObjHeader::SLOTS_OFFSET as i32)?;
            if slot_byte_offset > 0 {
                emit_add_x_imm(ctx.code, 13, 12, slot_byte_offset)?;
            } else {
                emit_u32(ctx.code, 0xAA0C_03ED);
            }
            emit_boxed_slot_store(ctx, val_ty, tag, val_disp)?;
            end_placeholders.push(emit_b_placeholder(ctx.code));

            let target = ctx.code.len();
            let disp = i32::try_from(target as isize - next_stub_site as isize)
                .map_err(|_| BackendError::UnsupportedShape("bcond offset overflow"))?;
            super::patch::patch_bcond19(ctx.code, next_stub_site as u32, disp as i64)
                .map_err(|_| BackendError::UnsupportedShape("patch bcond failed"))?;
            emit_load_w_base(ctx.code, 10, 9, ObjHeader::SHAPE_ID_OFFSET as i32)?;
        } else {
            ctx.bail_sites.push(emit_bcond_placeholder(ctx.code, COND_NE));
            emit_load_x_base(ctx.code, 12, 9, ObjHeader::SLOTS_OFFSET as i32)?;
            if slot_byte_offset > 0 {
                emit_add_x_imm(ctx.code, 13, 12, slot_byte_offset)?;
            } else {
                emit_u32(ctx.code, 0xAA0C_03ED);
            }
            emit_boxed_slot_store(ctx, val_ty, tag, val_disp)?;
        }
    }

    let target = ctx.code.len();
    for site in end_placeholders {
        let disp = i32::try_from(target as isize - site as isize)
            .map_err(|_| BackendError::UnsupportedShape("b offset overflow"))?;
        super::patch::patch_jump26(ctx.code, site as u32, disp as i64)
            .map_err(|_| BackendError::UnsupportedShape("patch jump26 failed"))?;
    }
    Ok(())
}

pub(super) fn emit_store(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
) -> Result<(), BackendError> {
    use crate::value::ObjHeader;
    let base_v = node.operands()[0];
    let idx_v = node.operands()[1];
    let val_op = node.operands()[2];
    if !guard_receiver_is_heap_type(ctx, base_v)? {
        return Ok(());
    }
    let val_ty = ctx.func.value_type(val_op);
    let tag = match val_ty {
        IrType::Val | IrType::Ptr(_) => crate::value::ValueTag::Object as u32,
        other => super::super::expected_value_tag(other)?,
    };
    debug_assert!(
        ObjHeader::SLOT_STRIDE.is_power_of_two(),
        "SLOT_STRIDE must be a power of two to scale the index by a shift"
    );
    let stride_shift = u8::try_from(ObjHeader::SLOT_STRIDE.trailing_zeros())
        .map_err(|_| BackendError::UnsupportedShape("SLOT_STRIDE shift exceeds u8"))?;
    if ctx.reg_cache.base != Some(base_v) {
        emit_load_x(ctx.code, 9, slot_disp(ctx.slot, base_v)?)?;
        ctx.reg_cache.base = Some(base_v);
        ctx.reg_cache.slots = None;
        ctx.reg_cache.elem = None;
    }
    if ctx.reg_cache.idx != Some(idx_v) {
        emit_load_w(ctx.code, 10, slot_disp(ctx.slot, idx_v)?)?;
        ctx.reg_cache.idx = Some(idx_v);
        ctx.reg_cache.elem = None;
    }
    emit_receiver_null_guard(ctx, W9)?;
    if !ctx.func.is_shape_proven(iv) {
        emit_load_w_base(ctx.code, 11, 9, ObjHeader::SHAPE_ID_OFFSET as i32)?;
        emit_cmp_w_imm(ctx.code, 11, crate::value::ARRAY_SHAPE_ID)?;
        ctx.bail_sites.push(emit_bcond_placeholder(ctx.code, COND_NE));
    }
    if !ctx.func.is_bounds_proven(iv) {
        emit_load_w_base(ctx.code, 11, 9, ObjHeader::LEN_OFFSET as i32)?;
        emit_cmp_w_reg(ctx.code, 10, 11);
        ctx.bail_sites.push(emit_bcond_placeholder(ctx.code, COND_HS));
    }
    if ctx.reg_cache.slots != Some(base_v) {
        emit_load_x_base(ctx.code, 12, 9, ObjHeader::SLOTS_OFFSET as i32)?;
        ctx.reg_cache.slots = Some(base_v);
        ctx.reg_cache.elem = None;
    }
    let elem_key = (base_v, idx_v, stride_shift);
    if ctx.reg_cache.elem != Some(elem_key) {
        emit_add_x_shifted(ctx.code, 13, 12, 10, stride_shift);
        ctx.reg_cache.elem = Some(elem_key);
    }
    let val_disp = slot_disp(ctx.slot, val_op)?;
    emit_boxed_slot_store(ctx, val_ty, tag, val_disp)
}

pub(super) fn emit_store_raw(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
) -> Result<(), BackendError> {
    use crate::value::ObjHeader;
    let base_v = node.operands()[0];
    if !guard_receiver_is_heap_type(ctx, base_v)? {
        return Ok(());
    }
    use crate::value::TypedArrayKind;
    let kind = ctx
        .func
        .store_raw_kind(iv)
        .ok_or(BackendError::UnsupportedShape("StoreRaw node has no TypedArrayKind metadata"))?;
    let elem_size = kind.elem_size_u8();
    let stride_shift = elem_size.trailing_zeros() as u8;
    let expected_shape_id = kind.shape_id();
    emit_load_x(ctx.code, 9, slot_disp(ctx.slot, base_v)?)?;
    emit_receiver_null_guard(ctx, W9)?;
    if !ctx.func.is_shape_proven(iv) {
        emit_load_w_base(ctx.code, 11, 9, ObjHeader::SHAPE_ID_OFFSET as i32)?;
        emit_cmp_w_u32(ctx.code, 11, 14, expected_shape_id)?;
        ctx.bail_sites.push(emit_bcond_placeholder(ctx.code, COND_NE));
    }
    emit_load_w(ctx.code, 10, slot_disp(ctx.slot, node.operands()[1])?)?;
    if !ctx.func.is_bounds_proven(iv) {
        emit_load_w_base(ctx.code, 11, 9, ObjHeader::LEN_OFFSET as i32)?;
        emit_cmp_w_reg(ctx.code, 10, 11);
        ctx.bail_sites.push(emit_bcond_placeholder(ctx.code, COND_HS));
    }
    emit_load_x_base(ctx.code, 12, 9, ObjHeader::SLOTS_OFFSET as i32)?;
    emit_add_x_shifted(ctx.code, 13, 12, 10, stride_shift);
    let val_iv = node.operands()[2];
    let val_ty = ctx.func.value_type(val_iv);
    let val_disp = slot_disp(ctx.slot, val_iv)?;
    match kind {
        TypedArrayKind::Float64 => {
            if val_ty != IrType::F64 {
                return Err(BackendError::UnsupportedShape("StoreRaw(Float64) requires F64 value"));
            }
            emit_load_d(ctx.code, D16, val_disp)?;
            emit_store_d_base(ctx.code, D16, 13, 0)?;
        }
        TypedArrayKind::Float32 => {
            if val_ty != IrType::F64 {
                return Err(BackendError::UnsupportedShape("StoreRaw(Float32) requires F64 value"));
            }
            emit_load_d(ctx.code, D16, val_disp)?;
            emit_fcvt_s_from_d(ctx.code, D16, D16);
            emit_store_s_base(ctx.code, D16, 13, 0)?;
        }
        TypedArrayKind::Int32 | TypedArrayKind::Uint32 => {
            if val_ty != IrType::I32 {
                return Err(BackendError::UnsupportedShape("StoreRaw(4) requires I32 value"));
            }
            emit_load_w(ctx.code, 15, val_disp)?;
            emit_store_w_base(ctx.code, 15, 13, 0)?;
        }
        TypedArrayKind::Int16 | TypedArrayKind::Uint16 => {
            if val_ty != IrType::I32 {
                return Err(BackendError::UnsupportedShape("StoreRaw(2) requires I32 value"));
            }
            emit_load_w(ctx.code, 15, val_disp)?;
            emit_store_h_base(ctx.code, 15, 13, 0)?;
        }
        TypedArrayKind::Int8 | TypedArrayKind::Uint8 | TypedArrayKind::Uint8Clamped => {
            if val_ty != IrType::I32 {
                return Err(BackendError::UnsupportedShape("StoreRaw(1) requires I32 value"));
            }
            emit_load_w(ctx.code, 15, val_disp)?;
            emit_store_b_base(ctx.code, 15, 13, 0)?;
        }
    }
    Ok(())
}

fn emit_call_depth_enter(ctx: &mut InstEmitCtx) -> Result<(), BackendError> {
    let Some(bd) = ctx.budget_ptr_disp else {
        return Ok(());
    };
    emit_load_x(ctx.code, 9, bd)?;
    emit_load_w_base(ctx.code, 10, 9, crate::jit::exec_budget::ExecBudget::CALL_DEPTH_OFFSET)?;
    emit_cmp_w_imm(ctx.code, 10, crate::jit::exec_budget::MAX_NATIVE_CALL_DEPTH as u32)?;
    ctx.bail_sites.push(emit_bcond_placeholder(ctx.code, COND_HS));
    emit_add_w_imm(ctx.code, 10, 10, 1)?;
    emit_store_w_base(ctx.code, 10, 9, crate::jit::exec_budget::ExecBudget::CALL_DEPTH_OFFSET)?;
    Ok(())
}

fn emit_call_depth_exit(ctx: &mut InstEmitCtx) -> Result<(), BackendError> {
    let Some(bd) = ctx.budget_ptr_disp else {
        return Ok(());
    };
    emit_load_x(ctx.code, 9, bd)?;
    emit_load_w_base(ctx.code, 10, 9, crate::jit::exec_budget::ExecBudget::CALL_DEPTH_OFFSET)?;
    emit_sub_w_imm(ctx.code, 10, 10, 1)?;
    emit_store_w_base(ctx.code, 10, 9, crate::jit::exec_budget::ExecBudget::CALL_DEPTH_OFFSET)?;
    Ok(())
}

pub(super) fn emit_call_direct(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
) -> Result<(), BackendError> {
    let callee_ref = ctx
        .func
        .callee_ref(iv)
        .ok_or(BackendError::UnsupportedShape("CallDirect node missing its CalleeRef metadata"))?;
    let (callee_id, sig) = match callee_ref {
        CalleeRef::Direct { callee_id, sig } => (*callee_id, sig),
        CalleeRef::Indirect { .. } => {
            return Err(BackendError::UnsupportedShape("indirect call in call_direct handler"));
        }
    };
    let is_self_call = ctx.func.self_callee_id() == Some(callee_id);
    let callee_addr = if is_self_call {
        0
    } else {
        match ctx.func.callee_entry_addr(callee_id) {
            Some(addr) if addr != 0 => addr,
            _ => {
                return Err(BackendError::UnsupportedShape(
                    "CallDirect callee entry address is 0 or unassigned",
                ));
            }
        }
    };

    let args = node.operands();
    if args.len() != sig.params.len() {
        return Err(BackendError::UnsupportedShape(
            "CallDirect: operand count does not match callee signature",
        ));
    }
    if args.len() > ARG_REGS.len() {
        return Err(BackendError::UnsupportedShape(
            "CallDirect: too many args (AAPCS64 8 integer-arg-reg limit)",
        ));
    }
    emit_call_depth_enter(ctx)?;
    for (i, &arg_val) in args.iter().enumerate() {
        let arg_disp = slot_disp(ctx.slot, arg_val)?;
        match sig.params[i] {
            IrType::I32 | IrType::Bool => {
                emit_load_w(ctx.code, ARG_REGS[i], arg_disp)?;
            }
            IrType::F64 | IrType::Val | IrType::Ptr(_) => {
                emit_load_x(ctx.code, ARG_REGS[i], arg_disp)?;
            }
        }
    }

    const CALL_AREA: u32 = 16;
    const LR_SAVE_DISP: i32 = 0;
    emit_frame_adjust(ctx.code, true, CALL_AREA)?;
    emit_store_x(ctx.code, LR, LR_SAVE_DISP)?;
    if is_self_call {
        let call_site = ctx.code.len();
        let rel_bytes = 0i64
            - i64::try_from(call_site).map_err(|_| {
                BackendError::UnsupportedShape("emitted code exceeds i64 offset range")
            })?;
        emit_bl(ctx.code, rel_bytes)?;
    } else {
        emit_movabs_reg_hole(ctx.code, ctx.holes, "callee_entry_addr", IP0, callee_addr)?;
        emit_blr(ctx.code, IP0);
    }
    let code_offset = u32::try_from(ctx.code.len())
        .map_err(|_| BackendError::UnsupportedShape("emitted code exceeds u32 offset range"))?;
    let live_values = ctx.live_sets.get(&iv.0).cloned().unwrap_or_default();
    ctx.stackmaps.push(StackMapRecord { code_offset, live_values });
    emit_load_x(ctx.code, LR, LR_SAVE_DISP)?;
    emit_frame_adjust(ctx.code, false, CALL_AREA)?;
    emit_call_depth_exit(ctx)?;

    debug_assert_eq!(BAIL_SENTINEL, 1u64 << 63);
    emit_tst_x_bit63(ctx.code, ARG_REGS[0]);
    ctx.bail_sites.push(emit_bcond_placeholder(ctx.code, COND_NE));

    let out = slot_disp(ctx.slot, iv)?;
    match ctx.func.value_type(iv) {
        IrType::F64 => emit_store_x(ctx.code, ARG_REGS[1], out)?,
        IrType::I32 | IrType::Bool => emit_store_w(ctx.code, ARG_REGS[0], out)?,
        IrType::Val | IrType::Ptr(_) => emit_store_x(ctx.code, ARG_REGS[0], out)?,
    }
    Ok(())
}

pub(super) fn emit_fallback_stencil(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
    key: &str,
) -> Result<(), BackendError> {
    let st = stencil(key).ok_or(BackendError::UnsupportedOp(node.op))?;
    let op0 = node.operands()[0];
    let op1 = node.operands()[1];
    let is_comm = matches!(
        node.op,
        OpCode::AddI32 | OpCode::MulI32 | OpCode::BitAndI32 | OpCode::BitOrI32 | OpCode::BitXorI32
    );
    let (a, b) = if is_comm && ctx.reg_cache.w0 == Some(op1) && ctx.reg_cache.w0 != Some(op0) {
        (op1, op0)
    } else {
        (op0, op1)
    };
    if ctx.reg_cache.w0 != Some(a) {
        emit_load_w(ctx.code, ARG_REGS[0], slot_disp(ctx.slot, a)?)?;
    }
    emit_load_w(ctx.code, ARG_REGS[1], slot_disp(ctx.slot, b)?)?;
    ctx.code.extend_from_slice(&st.bytes[..st.ret_off]);
    if !ctx.can_elide_store(iv) {
        emit_store_w(ctx.code, ARG_REGS[0], slot_disp(ctx.slot, iv)?)?;
    }
    ctx.reg_cache.w0 = Some(iv);
    ctx.reg_cache.d0 = None;
    Ok(())
}
