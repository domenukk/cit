//! Closed-world whole-unit object field type propagation.

use super::sra_provenance::ProvenValShape;
use crate::jit::ir::{
    BlockId, CalleeId, CalleeRef, ConstValue, IrFunction, IrType, OpCode, ShapeId, Terminator,
    ValueId,
};
use std::collections::{HashMap, HashSet};

pub(super) fn normalize_slot_ty(ty: IrType) -> IrType {
    if matches!(ty, IrType::Ptr(_)) {
        IrType::Val
    } else {
        ty
    }
}

pub(super) fn is_plain_object_shape(shape_id: ShapeId) -> bool {
    shape_id != ShapeId::ARRAY
        && crate::value::TypedArrayKind::from_shape_id(shape_id.as_u32()).is_none()
        && shape_id.as_u32() != crate::value::CONTEXT_SHAPE_ID
}

pub(super) fn merge_slot_type_entry(
    slot_types: &mut HashMap<(ShapeId, u32), Option<IrType>>,
    key: (ShapeId, u32),
    ty: IrType,
) {
    slot_types
        .entry(key)
        .and_modify(|cur| {
            if *cur != Some(ty) {
                *cur = None;
            }
        })
        .or_insert(Some(ty));
}

pub(super) fn collect_func_object_slot_facts(
    func: &IrFunction,
    known_callees: &HashMap<CalleeId, IrFunction>,
    init_masks: &mut HashMap<ShapeId, u64>,
    slot_types: &mut HashMap<(ShapeId, u32), Option<IrType>>,
) -> bool {
    for b in func.blocks() {
        for &inst in &b.insts {
            let Some(node) = func.node(inst) else { continue };
            let ops = node.operands();
            match node.op {
                OpCode::CallIndirect | OpCode::DeleteProp | OpCode::CopyObjectProps => {
                    return false
                }
                OpCode::CallDirect => {
                    let ok = matches!(
                        func.callee_ref(inst),
                        Some(CalleeRef::Direct { callee_id, .. }) if known_callees.contains_key(callee_id)
                    );
                    if !ok {
                        return false;
                    }
                }
                OpCode::Alloc if !ops.is_empty() => {
                    let Some(shape_id) =
                        func.alloc_shape_id(inst).filter(|&s| is_plain_object_shape(s))
                    else {
                        continue;
                    };
                    let mask = match func.const_value(ops[0]) {
                        Some(ConstValue::I32(c)) if (0..=64).contains(&c) => {
                            super::sra_provenance::collect_plain_alloc_store_mask(
                                func, &b.insts, inst, c,
                            )
                        }
                        _ => 0,
                    };
                    init_masks.entry(shape_id).and_modify(|cur| *cur &= mask).or_insert(mask);
                }
                OpCode::Store | OpCode::StoreRaw if ops.len() >= 3 => {
                    let base = func.resolve_origin_alloc(ops[0]).unwrap_or(ops[0]);
                    match func.alloc_shape_id(base) {
                        Some(shape_id) if is_plain_object_shape(shape_id) => {
                            if node.op == OpCode::Store {
                                if let Some(ConstValue::I32(s)) = func.const_value(ops[1]) {
                                    if (0..64).contains(&s) {
                                        merge_slot_type_entry(
                                            slot_types,
                                            (shape_id, s as u32),
                                            normalize_slot_ty(node.ty),
                                        );
                                        continue;
                                    }
                                }
                            }
                            for k in 0..64u32 {
                                slot_types.insert((shape_id, k), None);
                            }
                        }
                        None => return false,
                        Some(_) => {}
                    }
                }
                OpCode::SetField if ops.len() == 2 => {
                    let Some(meta) = func.field_meta(inst) else { return false };
                    let w_ty = normalize_slot_ty(node.ty);
                    meta.for_each_target(|shape_id, slot_idx| {
                        merge_slot_type_entry(slot_types, (shape_id, slot_idx), w_ty);
                    });
                }
                _ => {}
            }
        }
    }
    true
}

pub(super) fn apply_closed_world_field_types(
    func: &mut IrFunction,
    init_masks: &HashMap<ShapeId, u64>,
    slot_types: &HashMap<(ShapeId, u32), Option<IrType>>,
) -> bool {
    let all_insts: Vec<ValueId> =
        func.blocks().iter().flat_map(|b| b.insts.iter().copied()).collect();
    let mut changed = false;
    for inst in all_insts {
        if func.is_type_proven(inst) || func.node(inst).map(|n| n.op) != Some(OpCode::GetField) {
            continue;
        }
        let Some(meta) = func.field_meta(inst) else { continue };
        let r_ty = normalize_slot_ty(func.value_type(inst));
        let ok = meta.all_targets(|shape_id, idx| {
            idx < 64
                && (init_masks.get(&shape_id).copied().unwrap_or(0) & (1u64 << idx)) != 0
                && slot_types.get(&(shape_id, idx)) == Some(&Some(r_ty))
        });
        if ok {
            if let Some(tok) = func.mint_slot_type_proven(inst, r_ty, false, false) {
                func.mark_type_proven(inst, tok);
                changed = true;
            }
        }
    }
    changed
}

/// Marks `OpCode::GetField` nodes across a closed-world `(main_func, callees)` unit as
/// `type_proven` when `main_func` takes zero heap entry parameters, no indirect calls
/// exist, every `OpCode::Alloc` of the target `ShapeId` initializes the slot in its defining
/// block, and 100% of writes to `(ShapeId, slot)` across the entire unit have the exact same
/// `IrType`.
pub fn propagate_closed_world_unit_field_types(
    main_func: &mut IrFunction,
    callees: &HashMap<CalleeId, IrFunction>,
) -> bool {
    if main_func.has_heap_entry_params() {
        return false;
    }
    let mut changed = false;
    if !callees.is_empty()
        && crate::jit::opt::sra_param_provenance::mark_main_homogeneous_array_loads(
            main_func, callees,
        )
    {
        changed = true;
    }
    let mut init_masks = HashMap::new();
    let mut slot_types = HashMap::new();
    if !collect_func_object_slot_facts(main_func, callees, &mut init_masks, &mut slot_types) {
        return changed;
    }
    for callee in callees.values() {
        if !collect_func_object_slot_facts(callee, callees, &mut init_masks, &mut slot_types) {
            return changed;
        }
    }
    apply_closed_world_field_types(main_func, &init_masks, &slot_types) || changed
}

/// Propagates closed-world `GetField` slot type provenance across both `lowered.func` and all
/// `lowered.callees` in a whole-script compilation unit.
pub fn propagate_whole_script_field_types(lowered: &mut crate::jit::ir_lower::LoweredScript) {
    if lowered.func.has_heap_entry_params() {
        return;
    }
    crate::jit::opt::sra_param_provenance::propagate_whole_script_param_provenance(lowered);
    let mut init_masks = HashMap::new();
    let mut slot_types = HashMap::new();
    if !collect_func_object_slot_facts(
        &lowered.func,
        &lowered.callees,
        &mut init_masks,
        &mut slot_types,
    ) {
        return;
    }
    for callee in lowered.callees.values() {
        if !collect_func_object_slot_facts(
            callee,
            &lowered.callees,
            &mut init_masks,
            &mut slot_types,
        ) {
            return;
        }
    }
    apply_closed_world_field_types(&mut lowered.func, &init_masks, &slot_types);
    for callee in lowered.callees.values_mut() {
        apply_closed_world_field_types(callee, &init_masks, &slot_types);
    }
}

pub(super) fn collect_single_pred_non_null_guarded_blocks(
    func: &IrFunction,
) -> HashSet<(BlockId, ValueId)> {
    let mut pred_counts: HashMap<BlockId, usize> = HashMap::new();
    for b in func.blocks() {
        match &b.term {
            Terminator::Jump { target, .. } => *pred_counts.entry(*target).or_insert(0) += 1,
            Terminator::Brif { then_block, else_block, .. } => {
                *pred_counts.entry(*then_block).or_insert(0) += 1;
                *pred_counts.entry(*else_block).or_insert(0) += 1;
            }
            _ => {}
        }
    }
    let mut guarded = HashSet::new();
    for b in func.blocks() {
        let Terminator::Brif { cond, then_block, else_block, .. } = &b.term else { continue };
        let Some(cn) = func.node(*cond) else { continue };
        if cn.op == OpCode::NotBool && cn.operands().len() == 1 {
            if let Some(in_n) = func.node(cn.operands()[0]) {
                if matches!(in_n.op, OpCode::IsNull | OpCode::IsNullOrUndefined)
                    && in_n.operands().len() == 1
                    && pred_counts.get(then_block) == Some(&1)
                {
                    guarded.insert((*then_block, in_n.operands()[0]));
                }
            }
        } else if matches!(cn.op, OpCode::IsNull | OpCode::IsNullOrUndefined)
            && cn.operands().len() == 1
            && pred_counts.get(else_block) == Some(&1)
        {
            guarded.insert((*else_block, cn.operands()[0]));
        }
    }
    guarded
}

pub(super) fn is_non_null_in_block(
    blk_id: BlockId,
    val: ValueId,
    guarded: &HashSet<(BlockId, ValueId)>,
    idom: &rustc_hash::FxHashMap<BlockId, BlockId>,
) -> bool {
    let mut cur = blk_id;
    for _ in 0..=idom.len() {
        if guarded.contains(&(cur, val)) {
            return true;
        }
        let Some(&parent) = idom.get(&cur) else { break };
        if parent == cur {
            break;
        }
        cur = parent;
    }
    false
}

pub(super) fn apply_proven_shape_and_non_null_marks(
    func: &mut IrFunction,
    proven: &HashMap<ValueId, ProvenValShape>,
) -> bool {
    let mut changed = false;
    for (&val_id, info) in proven {
        if !info.nullable && func.node(val_id).is_none() && !func.is_value_non_null_proven(val_id) {
            let tok = func.mint_non_nullish_from_provenance(val_id);
            func.mark_value_non_null_proven(val_id, tok);
            changed = true;
        }
    }
    let idom = crate::jit::opt::loops::compute_idom(func);
    let guarded = collect_single_pred_non_null_guarded_blocks(func);
    let block_insts: Vec<(BlockId, ValueId)> = func
        .blocks()
        .iter()
        .enumerate()
        .flat_map(|(bi, b)| b.insts.iter().copied().map(move |iv| (BlockId(bi as u32), iv)))
        .collect();
    for (blk_id, inst) in block_insts {
        let Some(node) = func.node(inst).cloned() else { continue };
        let ops = node.operands();
        if ops.is_empty() {
            continue;
        }
        let base = ops[0];
        let Some(base_info) = proven.get(&base) else { continue };
        let base_non_null =
            !base_info.nullable || is_non_null_in_block(blk_id, base, &guarded, &idom);
        match node.op {
            OpCode::GetField | OpCode::SetField => {
                if let Some((shape_id, _)) = func.field_meta(inst).and_then(|m| m.as_mono()) {
                    if base_info.shape_id == shape_id {
                        if !func.is_shape_proven(inst) {
                            func.mark_shape_proven_iv(inst);
                            changed = true;
                        }
                        if base_non_null && !func.is_receiver_non_null_proven(inst) {
                            func.mark_receiver_non_null_proven(inst);
                            changed = true;
                        }
                    }
                }
            }
            OpCode::Load | OpCode::Store if base_info.shape_id == ShapeId::ARRAY => {
                if !func.is_shape_proven(inst) {
                    func.mark_shape_proven_iv(inst);
                    changed = true;
                }
                if base_non_null && !func.is_receiver_non_null_proven(inst) {
                    func.mark_receiver_non_null_proven(inst);
                    changed = true;
                }
            }
            OpCode::ArrayLen
                if base_info.shape_id == ShapeId::ARRAY
                    || crate::value::TypedArrayKind::from_shape_id(base_info.shape_id.as_u32())
                        .is_some() =>
            {
                if !func.is_shape_proven(inst) {
                    func.mark_shape_proven_iv(inst);
                    changed = true;
                }
                if base_non_null && !func.is_receiver_non_null_proven(inst) {
                    func.mark_receiver_non_null_proven(inst);
                    changed = true;
                }
            }
            OpCode::LoadRaw
                if func
                    .load_raw_kind(inst)
                    .is_some_and(|k| ShapeId(k.shape_id()) == base_info.shape_id) =>
            {
                if !func.is_shape_proven(inst) {
                    func.mark_shape_proven_iv(inst);
                    changed = true;
                }
                if base_non_null && !func.is_receiver_non_null_proven(inst) {
                    func.mark_receiver_non_null_proven(inst);
                    changed = true;
                }
            }
            OpCode::StoreRaw
                if func
                    .store_raw_kind(inst)
                    .is_some_and(|k| ShapeId(k.shape_id()) == base_info.shape_id) =>
            {
                if !func.is_shape_proven(inst) {
                    func.mark_shape_proven_iv(inst);
                    changed = true;
                }
                if base_non_null && !func.is_receiver_non_null_proven(inst) {
                    func.mark_receiver_non_null_proven(inst);
                    changed = true;
                }
            }
            _ => {}
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use crate::differential::run_both;
    use crate::jit::ir::{
        CalleeId, CalleeRef, CalleeSig, FieldMeta, IrFunction, IrType, ShapeId, SlotIndex,
        Terminator,
    };
    use crate::jit::opt::sra::{CalleeEscapeSummary, CalleeParamEscape};
    use crate::jit::opt::sra_provenance::*;
    use std::collections::{HashMap, HashSet};

    #[test]
    fn mutating_callee_on_array_blocks_homogeneous_elem_shape_provenance() {
        let mut func = IrFunction::new();
        let b0 = func.entry();
        let c0 = func.push_const_i32(b0, 0);
        let c1 = func.push_const_i32(b0, 1);
        let c2 = func.push_const_i32(b0, 2);
        let c10 = func.push_const_i32(b0, 10);
        let c20 = func.push_const_i32(b0, 20);

        let obj_shape = ShapeId(77);
        let obj = func.push_alloc(b0, c2, obj_shape);
        func.build_checked_store(b0, obj, c0, c10, c2);
        func.build_checked_store(b0, obj, c1, c20, c2);

        let arr = func.push_alloc(b0, c1, ShapeId::ARRAY);
        func.build_checked_store(b0, arr, c0, obj, c1);

        let callee_id = CalleeId(9001);
        let sig = CalleeSig { params: vec![IrType::Val].into_boxed_slice(), ret: IrType::I32 };
        let _call = func
            .build_call_direct(b0, CalleeRef::Direct { callee_id, sig }, &[arr])
            .expect("valid call");

        let elem = func.build_checked_load(b0, arr, c0, c1, IrType::Val);
        let meta_b = FieldMeta::mono(obj_shape, SlotIndex(1));
        let read_b = func.build_guarded_field_load::<()>(b0, elem, IrType::I32, meta_b);
        func.set_terminator(b0, Terminator::Return { value: Some(read_b) });

        let mut summaries = HashMap::new();
        summaries.insert(
            callee_id,
            CalleeEscapeSummary {
                param_escapes: vec![CalleeParamEscape::MutatesNoEscape],
                slots_read: vec![HashSet::new()],
                is_read_only: false,
                direct_callees: HashSet::new(),
                has_indirect_call: false,
            },
        );
        propagate_heap_shape_and_non_null_provenance_with_callees(&mut func, &summaries);

        assert!(
            !func.is_type_proven(elem),
            "array passed to mutating callee must NOT mark Load(arr, 0) type-proven"
        );
        assert!(
            !func.is_shape_proven(read_b),
            "element loaded after mutating callee must NOT elide shape guard on slot 1"
        );

        // End-to-end differential parity when recursive (non-inlined) callee overwrites
        // `arr[0]` with a smaller 1-slot object or scalar and caller reads `arr[0].b`.
        let src_reshape = "function overwrite(a, n) { \
            if (n > 0) { return overwrite(a, n - 1); } \
            a[0] = { onlyOne: 99 }; \
            return 0; \
        } \
        var arr = [{ a: 10, b: 20 }]; \
        overwrite(arr, 2); \
        arr[0].b === undefined ? 1234 : -1";
        let out1 = run_both(src_reshape);
        assert!(out1.interp.is_value() && out1.equivalent, "out1={out1:?}");

        let src_scalar = "function overwriteScalar(a, n) { \
            if (n > 0) { return overwriteScalar(a, n - 1); } \
            a[0] = 7; \
            return 0; \
        } \
        var arr = [{ a: 10, b: 20 }]; \
        overwriteScalar(arr, 2); \
        arr[0] === 7 ? 5678 : -1";
        let out2 = run_both(src_scalar);
        assert!(out2.interp.is_value() && out2.equivalent, "out2={out2:?}");
    }

    #[test]
    fn nested_container_passed_to_mutating_callee_blocks_inner_array_provenance() {
        let mut func = IrFunction::new();
        let b0 = func.entry();
        let c0 = func.push_const_i32(b0, 0);
        let c1 = func.push_const_i32(b0, 1);
        let c2 = func.push_const_i32(b0, 2);
        let c10 = func.push_const_i32(b0, 10);
        let c20 = func.push_const_i32(b0, 20);

        let obj_shape = ShapeId(88);
        let obj = func.push_alloc(b0, c2, obj_shape);
        func.build_checked_store(b0, obj, c0, c10, c2);
        func.build_checked_store(b0, obj, c1, c20, c2);

        let inner_arr = func.push_alloc(b0, c1, ShapeId::ARRAY);
        func.build_checked_store(b0, inner_arr, c0, obj, c1);

        let outer_arr = func.push_alloc(b0, c1, ShapeId::ARRAY);
        func.build_checked_store(b0, outer_arr, c0, inner_arr, c1);

        let callee_id = CalleeId(9002);
        let sig = CalleeSig { params: vec![IrType::Val].into_boxed_slice(), ret: IrType::I32 };
        let _call = func
            .build_call_direct(b0, CalleeRef::Direct { callee_id, sig }, &[outer_arr])
            .expect("valid call");

        let elem = func.build_checked_load(b0, inner_arr, c0, c1, IrType::Val);
        let meta_b = FieldMeta::mono(obj_shape, SlotIndex(1));
        let read_b = func.build_guarded_field_load::<()>(b0, elem, IrType::I32, meta_b);
        func.set_terminator(b0, Terminator::Return { value: Some(read_b) });

        let mut summaries = HashMap::new();
        summaries.insert(
            callee_id,
            CalleeEscapeSummary {
                param_escapes: vec![CalleeParamEscape::MutatesNoEscape],
                slots_read: vec![HashSet::new()],
                is_read_only: false,
                direct_callees: HashSet::new(),
                has_indirect_call: false,
            },
        );
        propagate_heap_shape_and_non_null_provenance_with_callees(&mut func, &summaries);

        assert!(
            !func.is_type_proven(elem) && !func.is_shape_proven(read_b),
            "inner array stored in outer container passed to mutating callee must NOT infer element shape"
        );
    }

    #[test]
    fn escaping_array_blocks_tag_elision_on_store_and_load() {
        let src_float_then_load = "function putFloat(a, n) { \
            if (n > 0) { return putFloat(a, n - 1); } \
            a[0] = 3.5; \
            return 0; \
        } \
        var arr = [10]; \
        for (var i = 0; i < 2; i = i + 1) { \
            if (i === 1) { putFloat(arr, 2); } \
            else { arr[0] = 20; } \
        } \
        arr[0] + 1";
        let out_float = run_both(src_float_then_load);
        assert!(
            out_float.interp.is_value() && out_float.equivalent,
            "escaping I32 array overwritten with F64 by callee must retain Load tag guard: {out_float:?}"
        );

        let src_obj_then_i32_store = "function putObj(a, n) { \
            if (n > 0) { return putObj(a, n - 1); } \
            a[0] = { x: 99 }; \
            return 0; \
        } \
        var arr = [10]; \
        for (var i = 0; i < 3; i = i + 1) { \
            if (i === 1) { putObj(arr, 2); } \
            else { arr[0] = 42 + i; } \
        } \
        arr[0]";
        let out_obj = run_both(src_obj_then_i32_store);
        assert!(
            out_obj.interp.is_value() && out_obj.equivalent,
            "escaping I32 array overwritten with Object then I32 must write ValueTag::I32: {out_obj:?}"
        );
    }
}
