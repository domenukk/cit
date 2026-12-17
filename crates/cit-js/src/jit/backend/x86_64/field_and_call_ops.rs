//! x86-64 Tier-1 Copy-and-Patch shape-guarded object property access (`GetField`/`SetField`),
//! direct/indirect calls, and async resolution (`boajit::jit::backend::x86_64::field_and_call_ops`).

use super::backend_impl::is_base_non_null_proven;
use super::numeric_ops::*;
use super::*;

fn emit_field_tag_guard(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node_ty: IrType,
    expected_tag: Option<u32>,
    slots_reg: u8,
    stub_slot_byte_offset: i32,
) -> Result<(), BackendError> {
    use crate::value::JitValue;
    if ctx.func.is_type_proven(iv) {
        return Ok(());
    }
    if matches!(node_ty, IrType::Val | IrType::Ptr(_)) {
        emit_load_r32_from_base(
            ctx.code,
            RAX,
            slots_reg,
            stub_slot_byte_offset + JitValue::TAG_OFFSET as i32,
        );
        emit_cmp_eax_imm32(ctx.code, crate::value::ValueTag::Object as u32);
        let je_ok = emit_jcc_placeholder(ctx.code, 0x84);
        ctx.code.extend_from_slice(&[0x83, 0xF8, 0x01]);
        let site_bail = emit_jcc_placeholder(ctx.code, 0x87);
        ctx.record_bail(site_bail, crate::jit::deopt::DeoptKind::TypeGuard);
        let ok_pos = ctx.code.len();
        return patch_disp32(ctx.code, je_ok, ok_pos);
    }
    let Some(tag) = expected_tag else {
        return Ok(());
    };
    emit_load_r32_from_base(
        ctx.code,
        RAX,
        slots_reg,
        stub_slot_byte_offset + JitValue::TAG_OFFSET as i32,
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
    Ok(())
}

fn emit_field_payload_load(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node_ty: IrType,
    slots_reg: u8,
    stub_slot_byte_offset: i32,
    elide: bool,
) -> Result<(), BackendError> {
    use crate::value::JitValue;
    let out = slot_disp(ctx.slot, iv)?;
    match node_ty {
        IrType::I32 | IrType::Bool => {
            emit_load_r32_from_base(
                ctx.code,
                RAX,
                slots_reg,
                stub_slot_byte_offset + JitValue::PAYLOAD_OFFSET as i32,
            );
            if !elide {
                emit_store_r32(ctx.code, RAX, out);
            }
        }
        IrType::F64 => {
            emit_load_xmm_from_base(
                ctx.code,
                XMM0,
                slots_reg,
                stub_slot_byte_offset + JitValue::PAYLOAD_OFFSET as i32,
            );
            if !elide {
                emit_store_xmm(ctx.code, XMM0, out);
            }
        }
        IrType::Val | IrType::Ptr(_) => {
            emit_load_r32_from_base(
                ctx.code,
                RDX,
                slots_reg,
                stub_slot_byte_offset + JitValue::TAG_OFFSET as i32,
            );
            emit_load_r64_from_base(
                ctx.code,
                RAX,
                slots_reg,
                stub_slot_byte_offset + JitValue::PAYLOAD_OFFSET as i32,
            );
            ctx.code.extend_from_slice(&[0x83, 0xFA, 0x01]);
            ctx.code.extend_from_slice(&[0x48, 0x0F, 0x46, 0xC2]);
            if !elide {
                emit_store_r64(ctx.code, RAX, out);
            }
        }
    }
    Ok(())
}

fn prepare_cnp_field_access(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    base_val: ValueId,
    node_ty: IrType,
    meta: &crate::jit::ir::FieldMeta,
) -> Result<(Vec<crate::jit::ic_guards::PicStub>, bool, u8), BackendError> {
    use crate::value::ObjHeader;
    let base_disp = slot_disp(ctx.slot, base_val)?;
    let is_monomorphic = meta.is_mono();
    let shape_proven = ctx.func.is_shape_proven(iv) && is_monomorphic;
    let stubs = meta.stubs_for_type(node_ty);
    let cached_in_block = is_monomorphic
        && ctx.reg_cache.guarded_shape == Some((base_val, stubs[0].shape_id.as_u32()));
    let already_guarded = cached_in_block || shape_proven;

    if ctx.reg_cache.rdi != Some(base_val) {
        emit_load_r64(ctx.code, RDI, base_disp);
        ctx.reg_cache.rdi = Some(base_val);
    }
    if !cached_in_block && !is_base_non_null_proven(ctx.func, ctx.pins, base_val, iv) {
        emit_receiver_null_guard(ctx, RDI);
    }
    if !already_guarded {
        emit_load_r32_from_base(ctx.code, RAX, RDI, ObjHeader::SHAPE_ID_OFFSET as i32);
    }

    let slots_reg = match ctx.reg_cache.get_slots_reg_for(base_val, ctx.pins, ctx.pin_reg_map) {
        Some(reg) => reg,
        None => {
            let reg = ctx.reg_cache.allocate_slots_reg_for(base_val);
            emit_load_r64_from_base(ctx.code, reg, RDI, ObjHeader::SLOTS_OFFSET as i32);
            ctx.reg_cache.set_slots_reg(base_val, reg);
            reg
        }
    };

    Ok((stubs, already_guarded, slots_reg))
}

fn update_get_field_reg_cache(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    base_val: ValueId,
    node_ty: IrType,
    slots_reg: u8,
    stubs: &[crate::jit::ic_guards::PicStub],
) {
    ctx.reg_cache.set_slots_reg(base_val, slots_reg);
    if stubs.len() == 1 {
        ctx.reg_cache.guarded_shape = Some((base_val, stubs[0].shape_id.as_u32()));
        match node_ty {
            IrType::I32 | IrType::Bool => {
                ctx.reg_cache.eax = Some(iv);
                ctx.reg_cache.xmm0 = None;
            }
            IrType::F64 => {
                ctx.reg_cache.xmm0 = Some(iv);
                ctx.reg_cache.eax = None;
            }
            _ => {
                ctx.reg_cache.eax = None;
                ctx.reg_cache.xmm0 = None;
            }
        }
    } else {
        ctx.reg_cache.eax = None;
        ctx.reg_cache.xmm0 = None;
    }
    ctx.reg_cache.edi = None;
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
        IrType::Val | IrType::Ptr(_) => None,
        other => Some(super::super::expected_value_tag(other)?),
    };
    let base_val = node.operands()[0];
    if !matches!(ctx.func.value_type(base_val), IrType::Val | IrType::Ptr(_)) {
        let site = emit_jmp_placeholder(ctx.code);
        ctx.record_bail(site, crate::jit::deopt::DeoptKind::ShapeMismatch);
        return Ok(());
    }
    let (stubs, already_guarded, slots_reg) =
        prepare_cnp_field_access(ctx, iv, base_val, node.ty, &meta)?;
    crate::jit::backend::validate_inline_field_stubs(&stubs)?;
    let is_monomorphic = stubs.len() == 1;
    let mut end_placeholders = Vec::new();
    let num_stubs = stubs.len();

    for (i, stub) in stubs.iter().enumerate() {
        if !already_guarded {
            emit_cmp_eax_imm32(ctx.code, stub.shape_id.as_u32());
        }
        let stub_slot_byte_offset =
            crate::jit::backend::checked_field_slot_offset_i32(stub.slot_offset, 0)?;
        if i < num_stubs - 1 {
            let next_stub_site = emit_jcc_placeholder(ctx.code, 0x85);
            emit_field_tag_guard(ctx, iv, node.ty, expected_tag, slots_reg, stub_slot_byte_offset)?;
            emit_field_payload_load(ctx, iv, node.ty, slots_reg, stub_slot_byte_offset, false)?;
            end_placeholders.push(emit_jmp_placeholder(ctx.code));

            let target = ctx.code.len();
            patch_disp32(ctx.code, next_stub_site, target)?;
            emit_load_r32_from_base(ctx.code, RAX, RDI, ObjHeader::SHAPE_ID_OFFSET as i32);
        } else {
            if !already_guarded {
                let site = emit_jcc_placeholder(ctx.code, 0x85);
                ctx.record_bail(site, crate::jit::deopt::DeoptKind::ShapeMismatch);
            }
            emit_field_tag_guard(ctx, iv, node.ty, expected_tag, slots_reg, stub_slot_byte_offset)?;
            let elide = is_monomorphic && ctx.can_elide_store(iv);
            emit_field_payload_load(ctx, iv, node.ty, slots_reg, stub_slot_byte_offset, elide)?;
        }
    }
    update_get_field_reg_cache(ctx, iv, base_val, node.ty, slots_reg, &stubs);

    let target = ctx.code.len();
    for site in end_placeholders {
        patch_disp32(ctx.code, site, target)?;
    }
    Ok(())
}

fn emit_field_payload_store(
    ctx: &mut InstEmitCtx,
    node_ty: IrType,
    val_op: ValueId,
    slots_reg: u8,
    stub_slot_byte_offset: i32,
    tag: u32,
    reuse_regs: (bool, bool),
) -> Result<(), BackendError> {
    use crate::value::JitValue;
    let (can_reuse_eax, can_reuse_xmm0) = reuse_regs;
    let val_disp = slot_disp(ctx.slot, val_op)?;
    match node_ty {
        IrType::I32 | IrType::Bool => {
            emit_store_imm32_to_base(
                ctx.code,
                slots_reg,
                stub_slot_byte_offset + JitValue::TAG_OFFSET as i32,
                tag,
            );
            if !(can_reuse_eax && ctx.reg_cache.eax == Some(val_op)) {
                emit_load_r32(ctx.code, RAX, val_disp);
            }
            emit_store_r64_to_base(
                ctx.code,
                RAX,
                slots_reg,
                stub_slot_byte_offset + JitValue::PAYLOAD_OFFSET as i32,
            );
        }
        IrType::F64 => {
            emit_store_imm32_to_base(
                ctx.code,
                slots_reg,
                stub_slot_byte_offset + JitValue::TAG_OFFSET as i32,
                tag,
            );
            if !(can_reuse_xmm0 && ctx.reg_cache.xmm0 == Some(val_op)) {
                emit_load_xmm(ctx.code, XMM0, val_disp);
            }
            emit_store_xmm_to_base(
                ctx.code,
                XMM0,
                slots_reg,
                stub_slot_byte_offset + JitValue::PAYLOAD_OFFSET as i32,
            );
        }
        IrType::Val | IrType::Ptr(_) => {
            emit_load_r64(ctx.code, RAX, val_disp);
            emit_store_r64_to_base(
                ctx.code,
                RAX,
                slots_reg,
                stub_slot_byte_offset + JitValue::PAYLOAD_OFFSET as i32,
            );
            ctx.code.extend_from_slice(&[0x48, 0x83, 0xF8, 0x01]);
            emit_mov_edx_imm32(ctx.code, crate::value::ValueTag::Object as u32);
            ctx.code.extend_from_slice(&[0x0F, 0x46, 0xD0]);
            emit_store_r32_to_base(
                ctx.code,
                RDX,
                slots_reg,
                stub_slot_byte_offset + JitValue::TAG_OFFSET as i32,
            );
        }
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
    let tag = match node.ty {
        IrType::Val | IrType::Ptr(_) => ValueTag::Object as u32,
        other => super::super::expected_value_tag(other)?,
    };

    let base_val = node.operands()[0];
    if !matches!(ctx.func.value_type(base_val), IrType::Val | IrType::Ptr(_)) {
        let site = emit_jmp_placeholder(ctx.code);
        ctx.record_bail(site, crate::jit::deopt::DeoptKind::ShapeMismatch);
        return Ok(());
    }
    let (stubs, already_guarded, slots_reg) =
        prepare_cnp_field_access(ctx, iv, base_val, node.ty, &meta)?;
    crate::jit::backend::validate_inline_field_stubs(&stubs)?;
    let is_monomorphic = stubs.len() == 1;
    let mut end_placeholders = Vec::new();
    let num_stubs = stubs.len();

    let val_op = node.operands()[1];
    for (i, stub) in stubs.iter().enumerate() {
        if !already_guarded {
            emit_cmp_eax_imm32(ctx.code, stub.shape_id.as_u32());
        }
        let stub_slot_byte_offset =
            crate::jit::backend::checked_field_slot_offset_i32(stub.slot_offset, 0)?;
        if i < num_stubs - 1 {
            let next_stub_site = emit_jcc_placeholder(ctx.code, 0x85);
            emit_field_payload_store(
                ctx,
                node.ty,
                val_op,
                slots_reg,
                stub_slot_byte_offset,
                tag,
                (false, false),
            )?;
            end_placeholders.push(emit_jmp_placeholder(ctx.code));

            let target = ctx.code.len();
            patch_disp32(ctx.code, next_stub_site, target)?;
            emit_load_r32_from_base(ctx.code, RAX, RDI, ObjHeader::SHAPE_ID_OFFSET as i32);
        } else {
            if !already_guarded {
                let site = emit_jcc_placeholder(ctx.code, 0x85);
                ctx.record_bail(site, crate::jit::deopt::DeoptKind::ShapeMismatch);
            }
            emit_field_payload_store(
                ctx,
                node.ty,
                val_op,
                slots_reg,
                stub_slot_byte_offset,
                tag,
                (already_guarded, true),
            )?;
        }
    }

    let target = ctx.code.len();
    for site in end_placeholders {
        patch_disp32(ctx.code, site, target)?;
    }
    ctx.reg_cache.set_slots_reg(base_val, slots_reg);
    if is_monomorphic {
        ctx.reg_cache.guarded_shape = Some((base_val, stubs[0].shape_id.as_u32()));
    }
    ctx.reg_cache.eax = None;
    ctx.reg_cache.xmm0 = None;
    ctx.reg_cache.edi = None;
    Ok(())
}

fn store_call_return_value(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node_ty: IrType,
) -> Result<(), BackendError> {
    ctx.reg_cache.invalidate();
    let out = slot_disp(ctx.slot, iv)?;
    match node_ty {
        IrType::I32 | IrType::Bool => {
            emit_store_r32(ctx.code, RAX, out);
            ctx.reg_cache.eax = Some(iv);
        }
        IrType::F64 => {
            emit_store_xmm(ctx.code, XMM0, out);
            ctx.reg_cache.xmm0 = Some(iv);
        }
        IrType::Val | IrType::Ptr(_) => {
            emit_store_r64(ctx.code, RAX, out);
            ctx.reg_cache.eax = Some(iv);
        }
    }
    Ok(())
}

fn emit_call_depth_enter(ctx: &mut InstEmitCtx) {
    let Some(bd) = ctx.budget_ptr_disp else {
        return;
    };
    emit_load_r64(ctx.code, R11, bd);
    emit_load_r32_from_base(
        ctx.code,
        RAX,
        R11,
        crate::jit::exec_budget::ExecBudget::CALL_DEPTH_OFFSET,
    );
    emit_cmp_eax_imm32(ctx.code, crate::jit::exec_budget::MAX_NATIVE_CALL_DEPTH as u32);
    let bail_site = emit_jcc_placeholder(ctx.code, 0x83); // jae bail (unsigned >=)
    ctx.record_bail(bail_site, crate::jit::deopt::DeoptKind::TypeGuard);
    ctx.code.extend_from_slice(&[0x83, 0xC0, 0x01]); // add eax, 1
    emit_store_r32_to_base(
        ctx.code,
        RAX,
        R11,
        crate::jit::exec_budget::ExecBudget::CALL_DEPTH_OFFSET,
    );
}

fn emit_call_depth_exit(ctx: &mut InstEmitCtx) {
    let Some(bd) = ctx.budget_ptr_disp else {
        return;
    };
    // Preserve RAX/XMM0 return value by using R11/R10 only.
    emit_load_r64(ctx.code, R11, bd);
    emit_load_r32_from_base(
        ctx.code,
        R10,
        R11,
        crate::jit::exec_budget::ExecBudget::CALL_DEPTH_OFFSET,
    );
    ctx.code.extend_from_slice(&[0x41, 0x83, 0xEA, 0x01]); // sub r10d, 1
    emit_store_r32_to_base(
        ctx.code,
        R10,
        R11,
        crate::jit::exec_budget::ExecBudget::CALL_DEPTH_OFFSET,
    );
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
            "CallDirect: too many args (P1: ≤6 scalar args, SysV limit)",
        ));
    }
    emit_call_depth_enter(ctx);
    for (i, &arg_val) in args.iter().enumerate() {
        let arg_disp = slot_disp(ctx.slot, arg_val)?;
        match sig.params[i] {
            IrType::I32 | IrType::Bool => emit_load_r32(ctx.code, ARG_REGS[i], arg_disp),
            IrType::F64 | IrType::Val | IrType::Ptr(_) => {
                emit_load_r64(ctx.code, ARG_REGS[i], arg_disp);
            }
        }
    }

    let live_values = ctx.live_sets.get(&iv.0).cloned().unwrap_or_default();
    let code_offset = u32::try_from(ctx.code.len())
        .map_err(|_| BackendError::UnsupportedShape("emitted code exceeds u32 offset range"))?;
    ctx.stackmaps.push(StackMapRecord { code_offset, live_values });

    const CALL_FRAME: u32 = 8;
    emit_sub_rsp_imm32(ctx.code, CALL_FRAME);

    if is_self_call {
        let call_site = ctx.code.len();
        ctx.code.push(0xE8);
        let rel = i32::try_from(0i128 - (call_site as i128 + 5)).map_err(|_| {
            BackendError::UnsupportedShape("x86_64 self-call rel32 displacement overflow")
        })?;
        ctx.code.extend_from_slice(&rel.to_le_bytes());
    } else {
        emit_movabs_rax_hole(ctx.code, ctx.holes, "callee_entry_addr", callee_addr)?;
        emit_call_rax(ctx.code);
    }
    emit_add_rsp_imm32(ctx.code, CALL_FRAME);
    emit_call_depth_exit(ctx);

    ctx.code.extend_from_slice(&[0x48, 0x85, 0xc0]);
    let bail_site = emit_jcc_placeholder(ctx.code, 0x88); // js -> caller bail stub
    ctx.record_bail(bail_site, crate::jit::deopt::DeoptKind::TypeGuard);

    store_call_return_value(ctx, iv, node.ty)
}

pub(super) fn emit_call_indirect(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
) -> Result<(), BackendError> {
    let callee_val = node.operands()[0];
    let _callee_disp = slot_disp(ctx.slot, callee_val)?;
    let mut resolved_addr = None;
    let raw_id =
        ctx.func.const_ptr(callee_val).or_else(|| match ctx.func.const_value(callee_val) {
            Some(ConstValue::F64(v)) => Some(v.to_bits()),
            _ => None,
        });
    if let Some(id_bits) = raw_id {
        let id = crate::jit::ir::CalleeId(id_bits);
        if let Some(addr) = ctx.func.callee_entry_addr(id).filter(|&a| a != 0) {
            resolved_addr = Some(addr);
        }
    }
    let Some(addr) = resolved_addr else {
        let site = emit_jmp_placeholder(ctx.code);
        ctx.record_bail(site, crate::jit::deopt::DeoptKind::TypeGuard);
        return Ok(());
    };
    emit_call_depth_enter(ctx);
    emit_movabs_rax_hole(ctx.code, ctx.holes, "callee_entry_addr", addr)?;

    let args = &node.operands()[1..];
    if args.len() > ARG_REGS.len() {
        return Err(BackendError::UnsupportedShape(
            "CallIndirect: too many args (P1: ≤6 scalar args, SysV limit)",
        ));
    }
    for (i, &arg_val) in args.iter().enumerate() {
        let arg_disp = slot_disp(ctx.slot, arg_val)?;
        emit_load_r64(ctx.code, ARG_REGS[i], arg_disp);
    }

    let live_values = ctx.live_sets.get(&iv.0).cloned().unwrap_or_default();
    let code_offset = u32::try_from(ctx.code.len())
        .map_err(|_| BackendError::UnsupportedShape("emitted code exceeds u32 offset range"))?;
    ctx.stackmaps.push(StackMapRecord { code_offset, live_values });

    const CALL_FRAME: u32 = 8;
    emit_sub_rsp_imm32(ctx.code, CALL_FRAME);
    emit_call_rax(ctx.code);
    emit_add_rsp_imm32(ctx.code, CALL_FRAME);
    emit_call_depth_exit(ctx);

    ctx.code.extend_from_slice(&[0x48, 0x85, 0xc0]);
    let site = emit_jcc_placeholder(ctx.code, 0x88);
    ctx.record_bail(site, crate::jit::deopt::DeoptKind::TypeGuard);

    ctx.reg_cache.invalidate();
    let out = slot_disp(ctx.slot, iv)?;
    match node.ty {
        IrType::I32 | IrType::Bool => {
            emit_store_r32(ctx.code, RAX, out);
            ctx.reg_cache.eax = Some(iv);
        }
        IrType::F64 => {
            emit_store_xmm(ctx.code, XMM0, out);
            ctx.reg_cache.xmm0 = Some(iv);
        }
        IrType::Val | IrType::Ptr(_) => {
            emit_store_r64(ctx.code, RAX, out);
            ctx.reg_cache.eax = Some(iv);
        }
    }
    Ok(())
}
pub(super) fn emit_async_resolve(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
) -> Result<(), BackendError> {
    let op0 = node.operands()[0];
    let ty = ctx.func.value_type(op0);
    match ty {
        IrType::F64 => {
            if ctx.reg_cache.xmm0 != Some(op0) {
                emit_load_xmm(ctx.code, XMM0, slot_disp(ctx.slot, op0)?);
            }
            if !ctx.can_elide_store(iv) {
                emit_store_xmm(ctx.code, XMM0, slot_disp(ctx.slot, iv)?);
            }
            ctx.reg_cache.xmm0 = Some(iv);
        }
        _ => {
            if ctx.reg_cache.eax != Some(op0) {
                emit_load_r32(ctx.code, RAX, slot_disp(ctx.slot, op0)?);
            }
            if !ctx.can_elide_store(iv) {
                emit_store_r32(ctx.code, RAX, slot_disp(ctx.slot, iv)?);
            }
            ctx.reg_cache.eax = Some(iv);
        }
    }
    Ok(())
}
