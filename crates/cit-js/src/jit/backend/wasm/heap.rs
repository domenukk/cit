//! Heap, array, `TypedArray`, and object-field (monomorphic + polymorphic PIC) WebAssembly 2.0
//! emission for `cit-js` (`cit_js::jit::backend::wasm::heap`).
//!
//! Uses direct shared-linear-memory loads/stores with immediate `MemArg` offset folding against
//! `cit-js`'s `#[repr(C)]` [`ObjHeader`] and [`JitValue`] layouts, honoring all verifier-discharged
//! bounds/shape/non-null/type proofs and bailing cleanly on any guard failure.

use cit::wasm::mem_arg;
use cit::wasm::wasm_encoder::{BlockType, Function, Instruction, ValType};

use super::helpers::WasmJsHelper;
use super::{emit_bail, WasmEmitCtx};
use crate::jit::backend::{expected_value_tag, BackendError};
use crate::jit::ir::{IrType, Node, OpCode, ValueId};
use crate::value::{JitValue, ObjHeader, ValueTag};

/// Minimum non-nullish linear-memory address for heap objects (`0 = undefined`, `1 = null`).
pub(super) const WASM_MIN_HEAP_PTR: i64 = 8;
const OBJ_HEADER_BYTES: u64 = core::mem::size_of::<ObjHeader>() as u64;
const OBJ_SHAPE_OFF: u64 = ObjHeader::SHAPE_ID_OFFSET as u64;
const OBJ_LEN_OFF: u64 = ObjHeader::LEN_OFFSET as u64;
const OBJ_SLOTS_OFF: u64 = ObjHeader::SLOTS_OFFSET as u64;
const JV_TAG_OFF: u64 = JitValue::TAG_OFFSET as u64;
const JV_PAYLOAD_OFF: u64 = JitValue::PAYLOAD_OFFSET as u64;
const SLOT_STRIDE_SHIFT: i32 = ObjHeader::SLOT_STRIDE.trailing_zeros() as i32;

/// Converts a verified non-null `i64` object pointer into `ctx.scratch_ptr_i32`.
fn emit_obj_ptr_i32(
    f: &mut Function,
    ctx: &WasmEmitCtx<'_>,
    base_iv: ValueId,
    inst_iv: ValueId,
) -> Result<u32, BackendError> {
    if !ctx.func.is_receiver_non_null_proven(inst_iv) && !ctx.func.is_value_non_null_proven(base_iv)
    {
        ctx.emit_val_get(f, base_iv)?;
        f.instruction(&Instruction::LocalTee(ctx.val_scratch_i64));
        f.instruction(&Instruction::I64Const(WASM_MIN_HEAP_PTR));
        f.instruction(&Instruction::I64LtU);
        f.instruction(&Instruction::LocalGet(ctx.val_scratch_i64));
        f.instruction(&Instruction::I64Const(u32::MAX as i64));
        f.instruction(&Instruction::I64GtU);
        f.instruction(&Instruction::I32Or);
        f.instruction(&Instruction::LocalGet(ctx.val_scratch_i64));
        f.instruction(&Instruction::I64Const(7));
        f.instruction(&Instruction::I64And);
        f.instruction(&Instruction::I64Const(0));
        f.instruction(&Instruction::I64Ne);
        f.instruction(&Instruction::I32Or);
        f.instruction(&Instruction::If(BlockType::Empty));
        emit_bail(f, ctx);
        f.instruction(&Instruction::End);
        f.instruction(&Instruction::LocalGet(ctx.val_scratch_i64));
    } else {
        ctx.emit_val_get(f, base_iv)?;
    }
    let ptr32 = ctx.scratch_ptr_i32;
    f.instruction(&Instruction::I32WrapI64);
    f.instruction(&Instruction::LocalSet(ptr32));
    Ok(ptr32)
}

fn emit_exact_shape_guard(
    f: &mut Function,
    ctx: &WasmEmitCtx<'_>,
    proven: bool,
    ptr32: u32,
    expected_shape: u32,
) {
    if proven {
        return;
    }
    f.instruction(&Instruction::LocalGet(ptr32));
    f.instruction(&Instruction::I32Load(mem_arg(OBJ_SHAPE_OFF, 2)));
    f.instruction(&Instruction::I32Const(expected_shape as i32));
    f.instruction(&Instruction::I32Ne);
    f.instruction(&Instruction::If(BlockType::Empty));
    emit_bail(f, ctx);
    f.instruction(&Instruction::End);
}

fn emit_bounds_guard(
    f: &mut Function,
    ctx: &WasmEmitCtx<'_>,
    inst_iv: ValueId,
    ptr32: u32,
    idx_iv: ValueId,
) -> Result<(), BackendError> {
    if ctx.func.is_bounds_proven(inst_iv) {
        return Ok(());
    }
    ctx.emit_val_get(f, idx_iv)?;
    f.instruction(&Instruction::LocalGet(ptr32));
    f.instruction(&Instruction::I32Load(mem_arg(OBJ_LEN_OFF, 2)));
    f.instruction(&Instruction::I32GeU);
    f.instruction(&Instruction::If(BlockType::Empty));
    emit_bail(f, ctx);
    f.instruction(&Instruction::End);
    Ok(())
}

fn emit_tag_guard_at(
    f: &mut Function,
    ctx: &WasmEmitCtx<'_>,
    node_ty: IrType,
    base_ptr: u32,
    base_off: u64,
) -> Result<(), BackendError> {
    f.instruction(&Instruction::LocalGet(base_ptr));
    f.instruction(&Instruction::I32Load(mem_arg(base_off + JV_TAG_OFF, 2)));
    match node_ty {
        IrType::Val | IrType::Ptr(_) => {
            let tag_tmp = ctx.val_scratch_i32;
            f.instruction(&Instruction::LocalTee(tag_tmp));
            f.instruction(&Instruction::I32Const(ValueTag::Object as i32));
            f.instruction(&Instruction::I32Ne);
            f.instruction(&Instruction::LocalGet(tag_tmp));
            f.instruction(&Instruction::I32Const(ValueTag::Null as i32));
            f.instruction(&Instruction::I32GtU);
            f.instruction(&Instruction::I32And);
        }
        IrType::I32 => {
            let tag_tmp = ctx.val_scratch_i32;
            f.instruction(&Instruction::LocalTee(tag_tmp));
            f.instruction(&Instruction::I32Const(ValueTag::I32 as i32));
            f.instruction(&Instruction::I32Ne);
            f.instruction(&Instruction::LocalGet(tag_tmp));
            f.instruction(&Instruction::I32Const(ValueTag::Int as i32));
            f.instruction(&Instruction::I32Ne);
            f.instruction(&Instruction::I32And);
        }
        other => {
            let expected = expected_value_tag(other)?;
            f.instruction(&Instruction::I32Const(expected as i32));
            f.instruction(&Instruction::I32Ne);
        }
    }
    f.instruction(&Instruction::If(BlockType::Empty));
    emit_bail(f, ctx);
    f.instruction(&Instruction::End);
    Ok(())
}

fn emit_load_slot_at(
    f: &mut Function,
    ctx: &WasmEmitCtx<'_>,
    base_ptr: u32,
    base_off: u64,
    node_ty: IrType,
    dst: u32,
) {
    f.instruction(&Instruction::LocalGet(base_ptr));
    match node_ty {
        IrType::I32 | IrType::Bool => {
            f.instruction(&Instruction::I32Load(mem_arg(base_off + JV_PAYLOAD_OFF, 2)));
        }
        IrType::F64 => {
            f.instruction(&Instruction::F64Load(mem_arg(base_off + JV_PAYLOAD_OFF, 3)));
        }
        IrType::Val | IrType::Ptr(_) => {
            // Normalize null/undefined slots to canonical `0` (undefined) / `1` (null).
            f.instruction(&Instruction::I32Load(mem_arg(base_off + JV_TAG_OFF, 2)));
            let tag_tmp = ctx.val_scratch_i32;
            f.instruction(&Instruction::LocalTee(tag_tmp));
            f.instruction(&Instruction::I32Const(ValueTag::Null as i32));
            f.instruction(&Instruction::I32LeU);
            f.instruction(&Instruction::If(BlockType::Result(ValType::I64)));
            f.instruction(&Instruction::LocalGet(tag_tmp));
            f.instruction(&Instruction::I64ExtendI32U);
            f.instruction(&Instruction::Else);
            f.instruction(&Instruction::LocalGet(base_ptr));
            f.instruction(&Instruction::I64Load(mem_arg(base_off + JV_PAYLOAD_OFF, 3)));
            f.instruction(&Instruction::End);
        }
    }
    f.instruction(&Instruction::LocalSet(dst));
}

fn emit_store_slot_at(
    f: &mut Function,
    ctx: &WasmEmitCtx<'_>,
    base_ptr: u32,
    base_off: u64,
    val_iv: ValueId,
) -> Result<(), BackendError> {
    let val_ty = ctx.func.value_type(val_iv);
    f.instruction(&Instruction::LocalGet(base_ptr));
    match val_ty {
        IrType::Val | IrType::Ptr(_) => {
            ctx.emit_val_get(f, val_iv)?;
            f.instruction(&Instruction::LocalTee(ctx.val_scratch_i64));
            f.instruction(&Instruction::I64Const(1));
            f.instruction(&Instruction::I64LeU);
            f.instruction(&Instruction::If(BlockType::Result(ValType::I32)));
            f.instruction(&Instruction::LocalGet(ctx.val_scratch_i64));
            f.instruction(&Instruction::I32WrapI64);
            f.instruction(&Instruction::Else);
            f.instruction(&Instruction::I32Const(ValueTag::Object as i32));
            f.instruction(&Instruction::End);
        }
        other => {
            let tag = expected_value_tag(other)?;
            f.instruction(&Instruction::I32Const(tag as i32));
        }
    }
    f.instruction(&Instruction::I32Store(mem_arg(base_off + JV_TAG_OFF, 2)));

    f.instruction(&Instruction::LocalGet(base_ptr));
    ctx.emit_val_get(f, val_iv)?;
    match val_ty {
        IrType::I32 | IrType::Bool => {
            f.instruction(&Instruction::I64ExtendI32U);
            f.instruction(&Instruction::I64Store(mem_arg(base_off + JV_PAYLOAD_OFF, 3)));
        }
        IrType::F64 => {
            f.instruction(&Instruction::F64Store(mem_arg(base_off + JV_PAYLOAD_OFF, 3)));
        }
        IrType::Val | IrType::Ptr(_) => {
            f.instruction(&Instruction::I64Store(mem_arg(base_off + JV_PAYLOAD_OFF, 3)));
        }
    }
    Ok(())
}

pub(super) fn emit_heap_op(
    f: &mut Function,
    ctx: &mut WasmEmitCtx<'_>,
    iv: ValueId,
    node: &Node,
) -> Result<(), BackendError> {
    match node.op {
        OpCode::Alloc => emit_alloc(f, ctx, iv, node),
        OpCode::ArrayLen => emit_array_len(f, ctx, iv, node),
        OpCode::Load => emit_load(f, ctx, iv, node),
        OpCode::Store => emit_store(f, ctx, iv, node),
        OpCode::LoadRaw => emit_load_raw(f, ctx, iv, node),
        OpCode::StoreRaw => emit_store_raw(f, ctx, iv, node),
        OpCode::GetField => emit_get_field(f, ctx, iv, node),
        OpCode::SetField => emit_set_field(f, ctx, iv, node),
        other => Err(BackendError::UnsupportedOp(other)),
    }
}

fn emit_alloc(
    f: &mut Function,
    ctx: &WasmEmitCtx<'_>,
    iv: ValueId,
    node: &Node,
) -> Result<(), BackendError> {
    let shape_id = ctx.func.alloc_shape_id(iv).unwrap_or(crate::jit::ir::ShapeId::ARRAY).as_u32();
    let dst = ctx.val_local(iv)?;
    ctx.emit_val_get(f, node.operands()[0])?;
    f.instruction(&Instruction::I32Const(shape_id as i32));
    f.instruction(&Instruction::Call(ctx.helper(WasmJsHelper::Alloc)?));
    f.instruction(&Instruction::LocalTee(dst));
    f.instruction(&Instruction::I64Eqz);
    f.instruction(&Instruction::If(BlockType::Empty));
    emit_bail(f, ctx);
    f.instruction(&Instruction::End);
    Ok(())
}

fn emit_array_len(
    f: &mut Function,
    ctx: &WasmEmitCtx<'_>,
    iv: ValueId,
    node: &Node,
) -> Result<(), BackendError> {
    let base_iv = node.operands()[0];
    if !matches!(ctx.func.value_type(base_iv), IrType::Val | IrType::Ptr(_)) {
        emit_bail(f, ctx);
        return Ok(());
    }
    let ptr32 = emit_obj_ptr_i32(f, ctx, base_iv, iv)?;
    if !ctx.func.is_shape_proven(iv) {
        let sh = ctx.val_scratch_i32;
        f.instruction(&Instruction::LocalGet(ptr32));
        f.instruction(&Instruction::I32Load(mem_arg(OBJ_SHAPE_OFF, 2)));
        f.instruction(&Instruction::LocalTee(sh));
        f.instruction(&Instruction::I32Const(crate::value::ARRAY_SHAPE_ID as i32));
        f.instruction(&Instruction::I32Ne);
        f.instruction(&Instruction::LocalGet(sh));
        f.instruction(&Instruction::I32Const(crate::value::TYPED_ARRAY_MIN_SHAPE_ID as i32));
        f.instruction(&Instruction::I32LtU);
        f.instruction(&Instruction::I32And);
        f.instruction(&Instruction::If(BlockType::Empty));
        emit_bail(f, ctx);
        f.instruction(&Instruction::End);
    }
    let dst = ctx.val_local(iv)?;
    f.instruction(&Instruction::LocalGet(ptr32));
    f.instruction(&Instruction::I32Load(mem_arg(OBJ_LEN_OFF, 2)));
    f.instruction(&Instruction::LocalSet(dst));
    Ok(())
}

fn emit_load(
    f: &mut Function,
    ctx: &WasmEmitCtx<'_>,
    iv: ValueId,
    node: &Node,
) -> Result<(), BackendError> {
    let base_iv = node.operands()[0];
    if !matches!(ctx.func.value_type(base_iv), IrType::Val | IrType::Ptr(_)) {
        emit_bail(f, ctx);
        return Ok(());
    }
    let ptr32 = emit_obj_ptr_i32(f, ctx, base_iv, iv)?;
    let idx_iv = node.operands()[1];
    emit_exact_shape_guard(f, ctx, ctx.func.is_shape_proven(iv), ptr32, 0);
    emit_bounds_guard(f, ctx, iv, ptr32, idx_iv)?;

    let elem_base = ctx.scratch_addr_i32;
    f.instruction(&Instruction::LocalGet(ptr32));
    ctx.emit_val_get(f, idx_iv)?;
    f.instruction(&Instruction::I32Const(SLOT_STRIDE_SHIFT));
    f.instruction(&Instruction::I32Shl);
    f.instruction(&Instruction::I32Add);
    f.instruction(&Instruction::LocalSet(elem_base));

    if !ctx.func.is_type_proven(iv) {
        emit_tag_guard_at(f, ctx, node.ty, elem_base, OBJ_HEADER_BYTES)?;
    }
    let dst = ctx.val_local(iv)?;
    emit_load_slot_at(f, ctx, elem_base, OBJ_HEADER_BYTES, node.ty, dst);
    Ok(())
}

fn emit_store(
    f: &mut Function,
    ctx: &WasmEmitCtx<'_>,
    iv: ValueId,
    node: &Node,
) -> Result<(), BackendError> {
    let base_iv = node.operands()[0];
    if !matches!(ctx.func.value_type(base_iv), IrType::Val | IrType::Ptr(_)) {
        emit_bail(f, ctx);
        return Ok(());
    }
    let ptr32 = emit_obj_ptr_i32(f, ctx, base_iv, iv)?;
    let idx_iv = node.operands()[1];
    let val_iv = node.operands()[2];
    emit_exact_shape_guard(f, ctx, ctx.func.is_shape_proven(iv), ptr32, 0);
    emit_bounds_guard(f, ctx, iv, ptr32, idx_iv)?;

    let elem_base = ctx.scratch_addr_i32;
    f.instruction(&Instruction::LocalGet(ptr32));
    ctx.emit_val_get(f, idx_iv)?;
    f.instruction(&Instruction::I32Const(SLOT_STRIDE_SHIFT));
    f.instruction(&Instruction::I32Shl);
    f.instruction(&Instruction::I32Add);
    f.instruction(&Instruction::LocalSet(elem_base));

    emit_store_slot_at(f, ctx, elem_base, OBJ_HEADER_BYTES, val_iv)
}

fn emit_raw_elem_addr(
    f: &mut Function,
    ctx: &WasmEmitCtx<'_>,
    ptr32: u32,
    idx_iv: ValueId,
    elem_size: u8,
) -> Result<u32, BackendError> {
    let addr = ctx.scratch_addr_i32;
    f.instruction(&Instruction::LocalGet(ptr32));
    f.instruction(&Instruction::I64Load(mem_arg(OBJ_SLOTS_OFF, 3)));
    f.instruction(&Instruction::LocalTee(ctx.val_scratch_i64));
    f.instruction(&Instruction::I64Eqz);
    f.instruction(&Instruction::LocalGet(ctx.val_scratch_i64));
    f.instruction(&Instruction::I64Const(u32::MAX as i64));
    f.instruction(&Instruction::I64GtU);
    f.instruction(&Instruction::I32Or);
    f.instruction(&Instruction::If(BlockType::Empty));
    emit_bail(f, ctx);
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::LocalGet(ctx.val_scratch_i64));
    f.instruction(&Instruction::I32WrapI64);
    ctx.emit_val_get(f, idx_iv)?;
    match elem_size {
        1 => {}
        2 => {
            f.instruction(&Instruction::I32Const(1));
            f.instruction(&Instruction::I32Shl);
        }
        4 => {
            f.instruction(&Instruction::I32Const(2));
            f.instruction(&Instruction::I32Shl);
        }
        8 => {
            f.instruction(&Instruction::I32Const(3));
            f.instruction(&Instruction::I32Shl);
        }
        _ => return Err(BackendError::UnsupportedShape("unsupported typed array elem_size")),
    }
    f.instruction(&Instruction::I32Add);
    f.instruction(&Instruction::LocalSet(addr));
    Ok(addr)
}

fn emit_load_raw(
    f: &mut Function,
    ctx: &WasmEmitCtx<'_>,
    iv: ValueId,
    node: &Node,
) -> Result<(), BackendError> {
    use crate::value::TypedArrayKind;
    let kind = ctx
        .func
        .load_raw_kind(iv)
        .ok_or(BackendError::UnsupportedShape("LoadRaw missing TypedArrayKind"))?;
    let elem_size = kind.elem_size_u8();
    let expected_shape = kind.shape_id();
    let base_iv = node.operands()[0];
    if !matches!(ctx.func.value_type(base_iv), IrType::Val | IrType::Ptr(_)) {
        emit_bail(f, ctx);
        return Ok(());
    }
    let ptr32 = emit_obj_ptr_i32(f, ctx, base_iv, iv)?;
    let idx_iv = node.operands()[1];
    emit_exact_shape_guard(f, ctx, ctx.func.is_shape_proven(iv), ptr32, expected_shape);
    emit_bounds_guard(f, ctx, iv, ptr32, idx_iv)?;
    let addr = emit_raw_elem_addr(f, ctx, ptr32, idx_iv, elem_size)?;

    let dst = ctx.val_local(iv)?;
    f.instruction(&Instruction::LocalGet(addr));
    match kind {
        TypedArrayKind::Float64 => {
            f.instruction(&Instruction::F64Load(mem_arg(0, 3)));
        }
        TypedArrayKind::Float32 => {
            f.instruction(&Instruction::F32Load(mem_arg(0, 2)));
            f.instruction(&Instruction::F64PromoteF32);
        }
        TypedArrayKind::Uint32 => {
            f.instruction(&Instruction::I32Load(mem_arg(0, 2)));
            f.instruction(&Instruction::F64ConvertI32U);
        }
        TypedArrayKind::Int32 => {
            f.instruction(&Instruction::I32Load(mem_arg(0, 2)));
        }
        TypedArrayKind::Int16 => {
            f.instruction(&Instruction::I32Load16S(mem_arg(0, 1)));
        }
        TypedArrayKind::Uint16 => {
            f.instruction(&Instruction::I32Load16U(mem_arg(0, 1)));
        }
        TypedArrayKind::Int8 => {
            f.instruction(&Instruction::I32Load8S(mem_arg(0, 0)));
        }
        TypedArrayKind::Uint8 | TypedArrayKind::Uint8Clamped => {
            f.instruction(&Instruction::I32Load8U(mem_arg(0, 0)));
        }
    }
    f.instruction(&Instruction::LocalSet(dst));
    Ok(())
}

fn emit_store_raw(
    f: &mut Function,
    ctx: &WasmEmitCtx<'_>,
    iv: ValueId,
    node: &Node,
) -> Result<(), BackendError> {
    use crate::value::TypedArrayKind;
    let kind = ctx
        .func
        .store_raw_kind(iv)
        .ok_or(BackendError::UnsupportedShape("StoreRaw missing TypedArrayKind"))?;
    let elem_size = kind.elem_size_u8();
    let expected_shape = kind.shape_id();
    let base_iv = node.operands()[0];
    if !matches!(ctx.func.value_type(base_iv), IrType::Val | IrType::Ptr(_)) {
        emit_bail(f, ctx);
        return Ok(());
    }
    let ptr32 = emit_obj_ptr_i32(f, ctx, base_iv, iv)?;
    let idx_iv = node.operands()[1];
    let val_iv = node.operands()[2];
    emit_exact_shape_guard(f, ctx, ctx.func.is_shape_proven(iv), ptr32, expected_shape);
    emit_bounds_guard(f, ctx, iv, ptr32, idx_iv)?;
    let addr = emit_raw_elem_addr(f, ctx, ptr32, idx_iv, elem_size)?;

    let val_ty = ctx.func.value_type(val_iv);
    f.instruction(&Instruction::LocalGet(addr));
    ctx.emit_val_get(f, val_iv)?;
    match kind {
        TypedArrayKind::Float64 => {
            if val_ty == IrType::I32 {
                f.instruction(&Instruction::F64ConvertI32S);
            } else if val_ty != IrType::F64 {
                return Err(BackendError::UnsupportedShape(
                    "StoreRaw(Float64) requires F64 or I32 value",
                ));
            }
            f.instruction(&Instruction::F64Store(mem_arg(0, 3)));
        }
        TypedArrayKind::Float32 => {
            if val_ty == IrType::I32 {
                f.instruction(&Instruction::F64ConvertI32S);
            } else if val_ty != IrType::F64 {
                return Err(BackendError::UnsupportedShape(
                    "StoreRaw(Float32) requires F64 or I32 value",
                ));
            }
            f.instruction(&Instruction::F32DemoteF64);
            f.instruction(&Instruction::F32Store(mem_arg(0, 2)));
        }
        TypedArrayKind::Int32 | TypedArrayKind::Uint32 => {
            if val_ty != IrType::I32 {
                return Err(BackendError::UnsupportedShape("StoreRaw(4) requires I32 value"));
            }
            f.instruction(&Instruction::I32Store(mem_arg(0, 2)));
        }
        TypedArrayKind::Int16 | TypedArrayKind::Uint16 => {
            if val_ty != IrType::I32 {
                return Err(BackendError::UnsupportedShape("StoreRaw(2) requires I32 value"));
            }
            f.instruction(&Instruction::I32Store16(mem_arg(0, 1)));
        }
        TypedArrayKind::Int8 | TypedArrayKind::Uint8 | TypedArrayKind::Uint8Clamped => {
            if val_ty != IrType::I32 {
                return Err(BackendError::UnsupportedShape("StoreRaw(1) requires I32 value"));
            }
            f.instruction(&Instruction::I32Store8(mem_arg(0, 0)));
        }
    }
    Ok(())
}

fn emit_get_field(
    f: &mut Function,
    ctx: &WasmEmitCtx<'_>,
    iv: ValueId,
    node: &Node,
) -> Result<(), BackendError> {
    let meta = ctx
        .func
        .field_meta(iv)
        .ok_or(BackendError::UnsupportedShape("GetField missing FieldMeta"))?;
    let base_iv = node.operands()[0];
    if !matches!(ctx.func.value_type(base_iv), IrType::Val | IrType::Ptr(_)) {
        emit_bail(f, ctx);
        return Ok(());
    }
    let ptr32 = emit_obj_ptr_i32(f, ctx, base_iv, iv)?;
    let dst = ctx.val_local(iv)?;
    let type_proven = ctx.func.is_type_proven(iv);

    crate::jit::backend::validate_inline_field_meta(&meta)?;
    match &meta {
        crate::jit::ir::FieldMeta::Poly(pic) => {
            let shape_local = ctx.scratch_addr_i32;
            f.instruction(&Instruction::LocalGet(ptr32));
            f.instruction(&Instruction::I32Load(mem_arg(OBJ_SHAPE_OFF, 2)));
            f.instruction(&Instruction::LocalSet(shape_local));
            f.instruction(&Instruction::Block(BlockType::Empty));
            for stub in &pic.stubs {
                let slot_off = u64::from(crate::jit::backend::checked_field_slot_offset_u32(
                    stub.slot_offset,
                    OBJ_HEADER_BYTES as usize,
                )?);
                f.instruction(&Instruction::LocalGet(shape_local));
                f.instruction(&Instruction::I32Const(stub.shape_id.as_u32() as i32));
                f.instruction(&Instruction::I32Eq);
                f.instruction(&Instruction::If(BlockType::Empty));
                if !type_proven {
                    emit_tag_guard_at(f, ctx, node.ty, ptr32, slot_off)?;
                }
                emit_load_slot_at(f, ctx, ptr32, slot_off, node.ty, dst);
                f.instruction(&Instruction::Br(1));
                f.instruction(&Instruction::End);
            }
            emit_bail(f, ctx);
            f.instruction(&Instruction::End);
            Ok(())
        }
        crate::jit::ir::FieldMeta::Mono { shape_id, slot_index } => {
            emit_exact_shape_guard(f, ctx, ctx.func.is_shape_proven(iv), ptr32, shape_id.as_u32());
            let slot_off = u64::from(crate::jit::backend::checked_field_slot_offset_u32(
                slot_index.as_u32() as usize,
                OBJ_HEADER_BYTES as usize,
            )?);
            if !type_proven {
                emit_tag_guard_at(f, ctx, node.ty, ptr32, slot_off)?;
            }
            emit_load_slot_at(f, ctx, ptr32, slot_off, node.ty, dst);
            Ok(())
        }
    }
}

fn emit_set_field(
    f: &mut Function,
    ctx: &WasmEmitCtx<'_>,
    iv: ValueId,
    node: &Node,
) -> Result<(), BackendError> {
    let meta = ctx
        .func
        .field_meta(iv)
        .ok_or(BackendError::UnsupportedShape("SetField missing FieldMeta"))?;
    let base_iv = node.operands()[0];
    if !matches!(ctx.func.value_type(base_iv), IrType::Val | IrType::Ptr(_)) {
        emit_bail(f, ctx);
        return Ok(());
    }
    let ptr32 = emit_obj_ptr_i32(f, ctx, base_iv, iv)?;
    let val_iv = node.operands()[1];

    crate::jit::backend::validate_inline_field_meta(&meta)?;
    match &meta {
        crate::jit::ir::FieldMeta::Poly(pic) => {
            let shape_local = ctx.scratch_addr_i32;
            f.instruction(&Instruction::LocalGet(ptr32));
            f.instruction(&Instruction::I32Load(mem_arg(OBJ_SHAPE_OFF, 2)));
            f.instruction(&Instruction::LocalSet(shape_local));
            f.instruction(&Instruction::Block(BlockType::Empty));
            for stub in &pic.stubs {
                let slot_off = u64::from(crate::jit::backend::checked_field_slot_offset_u32(
                    stub.slot_offset,
                    OBJ_HEADER_BYTES as usize,
                )?);
                f.instruction(&Instruction::LocalGet(shape_local));
                f.instruction(&Instruction::I32Const(stub.shape_id.as_u32() as i32));
                f.instruction(&Instruction::I32Eq);
                f.instruction(&Instruction::If(BlockType::Empty));
                emit_store_slot_at(f, ctx, ptr32, slot_off, val_iv)?;
                f.instruction(&Instruction::Br(1));
                f.instruction(&Instruction::End);
            }
            emit_bail(f, ctx);
            f.instruction(&Instruction::End);
            Ok(())
        }
        crate::jit::ir::FieldMeta::Mono { shape_id, slot_index } => {
            emit_exact_shape_guard(f, ctx, ctx.func.is_shape_proven(iv), ptr32, shape_id.as_u32());
            let slot_off = u64::from(crate::jit::backend::checked_field_slot_offset_u32(
                slot_index.as_u32() as usize,
                OBJ_HEADER_BYTES as usize,
            )?);
            emit_store_slot_at(f, ctx, ptr32, slot_off, val_iv)
        }
    }
}
