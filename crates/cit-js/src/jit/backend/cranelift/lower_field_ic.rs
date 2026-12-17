//! Inline-cache (IC) and polymorphic-IC (PIC) property access helpers for Cranelift Tier-2.

use super::*;

pub(super) fn prepare_clif_field_access(
    b: &mut FunctionBuilder,
    cache: &mut BlockCache,
    bail_block: &mut Option<ClifBlock>,
    func: &IrFunction,
    access: (ValueId, ValueId, Value),
    meta_and_ty: (&crate::jit::ir::FieldMeta, IrType),
) -> (Vec<crate::jit::ic_guards::PicStub>, bool, bool, Value) {
    use crate::value::ObjHeader;
    let (iv, _base_iv, obj_ptr) = access;
    let (meta, node_ty) = meta_and_ty;
    let shape_proven = func.is_shape_proven(iv);
    let non_null_proven = func.is_receiver_non_null_proven(iv);
    if !non_null_proven {
        lower_receiver_null_guard(b, obj_ptr, cache, bail_block);
    } else {
        cache.null_checked.insert(obj_ptr);
    }
    let stubs = meta.stubs_for_type(node_ty);

    let is_non_uniform_pic = stubs.len() > 1
        && !stubs
            .iter()
            .all(|s| s.slot_offset == stubs[0].slot_offset && s.elem_ty == stubs[0].elem_ty);
    let any_shape_cached =
        stubs.iter().any(|s| cache.shapes.contains(&(obj_ptr, s.shape_id.as_u32())));
    let shape_needed = (!shape_proven && !any_shape_cached) || is_non_uniform_pic;
    let shape_id = if shape_needed {
        if let Some(&cached_shape_id) = cache.shape_ids.get(&obj_ptr) {
            cached_shape_id
        } else {
            let loaded = b.ins().load(
                types::I32,
                MemFlagsData::trusted(),
                obj_ptr,
                ObjHeader::SHAPE_ID_OFFSET as i32,
            );
            cache.shape_ids.insert(obj_ptr, loaded);
            loaded
        }
    } else {
        b.ins().iconst(types::I32, 0)
    };
    (stubs, shape_proven, shape_needed, shape_id)
}

pub(super) fn get_or_load_obj_slots(
    b: &mut FunctionBuilder,
    cache: &mut BlockCache,
    obj_ptr: Value,
    ptr_ty: cranelift_codegen::ir::Type,
) -> Value {
    if let Some(&s) = cache.slots.get(&obj_ptr) {
        s
    } else {
        let s = b.ins().load(
            ptr_ty,
            MemFlagsData::trusted(),
            obj_ptr,
            crate::value::ObjHeader::SLOTS_OFFSET as i32,
        );
        cache.slots.insert(obj_ptr, s);
        s
    }
}

pub(super) fn emit_uniform_pic_shape_guard(
    b: &mut FunctionBuilder,
    cache: &mut BlockCache,
    obj_ptr: Value,
    shape_id: Value,
    stubs: &[crate::jit::ic_guards::PicStub],
    bail: ClifBlock,
) {
    let num_stubs = stubs.len();
    let mismatch = if num_stubs == 1 {
        b.ins().icmp_imm_s(IntCC::NotEqual, shape_id, i64::from(stubs[0].shape_id.as_u32()))
    } else {
        let mut shape_match =
            b.ins().icmp_imm_s(IntCC::Equal, shape_id, i64::from(stubs[0].shape_id.as_u32()));
        for s in &stubs[1..] {
            let m = b.ins().icmp_imm_s(IntCC::Equal, shape_id, i64::from(s.shape_id.as_u32()));
            shape_match = b.ins().bor(shape_match, m);
        }
        b.ins().icmp_imm_s(IntCC::Equal, shape_match, 0)
    };
    let hit_b = b.create_block();
    b.ins().brif(mismatch, bail, &[], hit_b, &[]);
    b.switch_to_block(hit_b);
    if num_stubs == 1 {
        cache.shapes.insert((obj_ptr, stubs[0].shape_id.as_u32()));
    }
}

pub(super) fn load_field_slot_payload(
    b: &mut FunctionBuilder,
    (node_ty, type_proven): (IrType, bool),
    ptr_ty: cranelift_codegen::ir::Type,
    mem_flags: MemFlagsData,
    slots: Value,
    stub_slot_byte_offset: i32,
) -> Value {
    use crate::value::JitValue;
    let clif_ty = match node_ty {
        IrType::I32 | IrType::Bool => types::I32,
        IrType::F64 => types::F64,
        IrType::Val | IrType::Ptr(_) => ptr_ty,
    };
    let payload = b.ins().load(
        clif_ty,
        mem_flags,
        slots,
        stub_slot_byte_offset + JitValue::PAYLOAD_OFFSET as i32,
    );
    if !type_proven && matches!(node_ty, IrType::Val | IrType::Ptr(_)) {
        let loaded_tag = b.ins().load(
            types::I32,
            mem_flags,
            slots,
            stub_slot_byte_offset + JitValue::TAG_OFFSET as i32,
        );
        let is_nullish = b.ins().icmp_imm_s(
            IntCC::UnsignedLessThanOrEqual,
            loaded_tag,
            crate::value::ValueTag::Null as i64,
        );
        let tag_u64 = b.ins().uextend(clif_ty, loaded_tag);
        return b.ins().select(is_nullish, tag_u64, payload);
    }
    payload
}

pub(super) fn lower_get_field_polymorphic(
    b: &mut FunctionBuilder,
    _cache: &mut BlockCache,
    obj_ptr: Value,
    shape_id: Value,
    spec: (IrType, Option<u32>, cranelift_codegen::ir::Type, ClifBlock),
    stubs: &[crate::jit::ic_guards::PicStub],
) -> Result<Value, BackendError> {
    use crate::value::JitValue;
    let (node_ty, expected_tag, ptr_ty, bail) = spec;
    let merge_b = b.create_block();
    let ret_clif_ty = match node_ty {
        IrType::I32 | IrType::Bool => types::I32,
        IrType::F64 => types::F64,
        IrType::Val | IrType::Ptr(_) => ptr_ty,
    };
    let phi_val = b.append_block_param(merge_b, ret_clif_ty);
    let num_stubs = stubs.len();

    for (i, stub) in stubs.iter().enumerate() {
        let is_match =
            b.ins().icmp_imm_s(IntCC::Equal, shape_id, i64::from(stub.shape_id.as_u32()));
        let next_stub_b = b.create_block();
        let hit_b = b.create_block();
        b.ins().brif(is_match, hit_b, &[], next_stub_b, &[]);

        b.switch_to_block(hit_b);
        let stub_slot_byte_offset = crate::jit::backend::checked_field_slot_offset_i32(
            stub.slot_offset,
            OBJ_HEADER_SIZE as usize,
        )?;
        if matches!(node_ty, IrType::Val | IrType::Ptr(_)) {
            let loaded_tag = b.ins().load(
                types::I32,
                MemFlagsData::new(),
                obj_ptr,
                stub_slot_byte_offset + JitValue::TAG_OFFSET as i32,
            );
            let is_obj =
                b.ins().icmp_imm_s(IntCC::Equal, loaded_tag, crate::value::ValueTag::Object as i64);
            let is_nullish = b.ins().icmp_imm_s(
                IntCC::UnsignedLessThanOrEqual,
                loaded_tag,
                crate::value::ValueTag::Null as i64,
            );
            let tag_ok = b.ins().bor(is_obj, is_nullish);
            let tag_ok_b = b.create_block();
            b.ins().brif(tag_ok, tag_ok_b, &[], bail, &[]);
            b.switch_to_block(tag_ok_b);
        } else if let Some(tag) = expected_tag {
            let loaded_tag = b.ins().load(
                types::I32,
                MemFlagsData::new(),
                obj_ptr,
                stub_slot_byte_offset + JitValue::TAG_OFFSET as i32,
            );
            let tag_match = if node_ty == IrType::I32 {
                let is_i32 = b.ins().icmp_imm_s(
                    IntCC::Equal,
                    loaded_tag,
                    crate::value::ValueTag::I32 as i64,
                );
                let is_int = b.ins().icmp_imm_s(
                    IntCC::Equal,
                    loaded_tag,
                    crate::value::ValueTag::Int as i64,
                );
                b.ins().bor(is_i32, is_int)
            } else {
                b.ins().icmp_imm_s(IntCC::Equal, loaded_tag, i64::from(tag))
            };
            let tag_ok_b = b.create_block();
            b.ins().brif(tag_match, tag_ok_b, &[], bail, &[]);
            b.switch_to_block(tag_ok_b);
        }

        let loaded_val = load_field_slot_payload(
            b,
            (node_ty, false),
            ptr_ty,
            MemFlagsData::new(),
            obj_ptr,
            stub_slot_byte_offset,
        );
        b.ins().jump(merge_b, &[BlockArg::Value(loaded_val)]);

        b.switch_to_block(next_stub_b);
        if i == num_stubs - 1 {
            b.ins().jump(bail, &[]);
        }
    }

    b.switch_to_block(merge_b);
    Ok(phi_val)
}
