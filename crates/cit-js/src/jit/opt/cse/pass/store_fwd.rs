//! Memory partition epoch tracking and store-to-load forwarding for CSE.

use super::*;

pub(super) fn compute_array_elem_epoch(
    func: &IrFunction,
    raw_base: ValueId,
    base_id: u32,
    ik: &IndexKey,
    epochs: &FxHashMap<Partition, u64>,
) -> u64 {
    let mut ep = *epochs.get(&Partition::ArrayElem(base_id, ik.clone())).unwrap_or(&0)
        + *epochs.get(&Partition::ArrayAll(base_id)).unwrap_or(&0)
        + *epochs.get(&Partition::GlobalHeap).unwrap_or(&0);
    if matches!(ik, IndexKey::Var(_)) {
        ep += *epochs.get(&Partition::ArrayConstStores(base_id)).unwrap_or(&0);
    }
    if func.resolve_origin_alloc(raw_base).is_some() {
        ep += *epochs.get(&Partition::UnresolvedArrayElem(ik.clone())).unwrap_or(&0)
            + *epochs.get(&Partition::UnresolvedArrayAll).unwrap_or(&0);
        if matches!(ik, IndexKey::Var(_)) {
            ep += *epochs.get(&Partition::UnresolvedArrayConstStores).unwrap_or(&0);
        }
    } else {
        ep += *epochs.get(&Partition::AnyArrayElem(ik.clone())).unwrap_or(&0)
            + *epochs.get(&Partition::AnyArrayAll).unwrap_or(&0);
        if matches!(ik, IndexKey::Var(_)) {
            ep += *epochs.get(&Partition::AnyArrayConstStores).unwrap_or(&0);
        }
    }
    ep
}

pub(super) fn compute_field_epoch(
    func: &IrFunction,
    raw_base: ValueId,
    base_id: u32,
    shape_id: u32,
    slot_index: u32,
    epochs: &FxHashMap<Partition, u64>,
) -> u64 {
    let part = Partition::Field(base_id, shape_id, slot_index);
    let alias_part = if func.resolve_origin_alloc(raw_base).is_some() {
        Partition::UnresolvedProperty(shape_id, slot_index)
    } else {
        Partition::Property(shape_id, slot_index)
    };
    *epochs.get(&part).unwrap_or(&0)
        + *epochs.get(&alias_part).unwrap_or(&0)
        + *epochs.get(&Partition::GlobalHeap).unwrap_or(&0)
}

pub(super) fn compute_context_epoch(
    func: &IrFunction,
    raw_base: ValueId,
    base_id: u32,
    slot: u32,
    epochs: &FxHashMap<Partition, u64>,
) -> u64 {
    let part = Partition::Context(base_id, slot);
    let alias_part = if func.resolve_origin_alloc(raw_base).is_some() {
        Partition::UnresolvedContextSlot(slot)
    } else {
        Partition::ContextSlot(slot)
    };
    *epochs.get(&part).unwrap_or(&0)
        + *epochs.get(&alias_part).unwrap_or(&0)
        + *epochs.get(&Partition::GlobalHeap).unwrap_or(&0)
}

/// Records the value written by a Store/StoreRaw into the store-forwarding
/// scoped map AFTER invalidation. Called after `invalidate_store_fwd_for_write`
/// so the fresh value overwrites any stale entry at the same partition.
pub(super) fn record_store_value(
    func: &IrFunction,
    inst_id: ValueId,
    node: &Node,
    store_fwd: &mut [FxHashMap<Partition, (ValueId, u64)>],
    epochs: &FxHashMap<Partition, u64>,
) {
    match node.op {
        OpCode::Store | OpCode::StoreRaw => {
            if node.op == OpCode::StoreRaw
                && func.store_raw_kind(inst_id).is_none_or(|k| !k.is_lossless_roundtrip_store())
            {
                return;
            }
            let ops = node.operands();
            if ops.len() >= 3 {
                let base = canonical_base(func, ops[0]);
                let idx = ops[1];
                let val = ops[2];
                let ik = get_index_key(func, idx);
                let part = if node.op == OpCode::StoreRaw {
                    let Some(k) = func.store_raw_kind(inst_id) else { return };
                    Partition::RawArrayElem(base.0, k as u8, ik.clone())
                } else {
                    Partition::ArrayElem(base.0, ik.clone())
                };
                let ep = compute_array_elem_epoch(func, ops[0], base.0, &ik, epochs);
                if let Some(top) = store_fwd.last_mut() {
                    top.insert(part, (val, ep));
                    if node.op == OpCode::Store {
                        if let Some(shape_id) =
                            func.alloc_shape_id(base).filter(|s| *s != ShapeId::ARRAY)
                        {
                            if let Some(ConstValue::I32(slot)) = func.const_value(idx) {
                                if slot >= 0 {
                                    let fpart =
                                        Partition::Field(base.0, shape_id.as_u32(), slot as u32);
                                    let fep = compute_field_epoch(
                                        func,
                                        ops[0],
                                        base.0,
                                        shape_id.as_u32(),
                                        slot as u32,
                                        epochs,
                                    );
                                    top.insert(fpart, (val, fep));
                                }
                            }
                        }
                    }
                }
            }
        }
        OpCode::SetField => {
            let meta_opt = func.field_meta(inst_id).or_else(|| match &node.operands {
                Operands::SetField { meta, .. } => Some(meta.clone()),
                _ => None,
            });
            let Some((shape_id, slot_index)) = meta_opt.and_then(|m| m.as_mono()) else {
                return;
            };
            let ops = node.operands();
            if ops.len() >= 2 {
                let val = ops[1];
                let (shape_id, slot_index) = (shape_id.as_u32(), slot_index.as_u32());
                let base = canonical_base(func, ops[0]);
                let part = Partition::Field(base.0, shape_id, slot_index);
                let ep = compute_field_epoch(func, ops[0], base.0, shape_id, slot_index, epochs);
                if let Some(top) = store_fwd.last_mut() {
                    top.insert(part, (val, ep));
                }
            }
        }
        OpCode::StoreContextSlot => {
            let ops = node.operands();
            if ops.len() >= 3 {
                if let Some(ConstValue::I32(s)) = func.const_value(ops[1]) {
                    let base = canonical_base(func, ops[0]);
                    let slot = s as u32;
                    let part = Partition::Context(base.0, slot);
                    let val = ops[2];
                    let ep = compute_context_epoch(func, ops[0], base.0, slot, epochs);
                    if let Some(top) = store_fwd.last_mut() {
                        top.insert(part, (val, ep));
                    }
                }
            }
        }
        _ => {}
    }
}

/// Records the value read by a Load/LoadRaw/ArrayLen into the store-forwarding
/// scoped map so subsequent reads at the same partition within dominator scope
/// (and without intervening writes) can be forwarded.
pub(super) fn record_load_value(
    func: &IrFunction,
    inst_id: ValueId,
    node: &Node,
    store_fwd: &mut [FxHashMap<Partition, (ValueId, u64)>],
    epochs: &FxHashMap<Partition, u64>,
) {
    match node.op {
        OpCode::Load | OpCode::LoadRaw => {
            let ops = node.operands();
            if ops.len() >= 2 {
                let base = canonical_base(func, ops[0]);
                let idx = ops[1];
                let ik = get_index_key(func, idx);
                let part = if node.op == OpCode::LoadRaw {
                    let Some(k) = func.load_raw_kind(inst_id) else { return };
                    Partition::RawArrayElem(base.0, k as u8, ik.clone())
                } else {
                    Partition::ArrayElem(base.0, ik.clone())
                };
                let ep = compute_array_elem_epoch(func, ops[0], base.0, &ik, epochs);
                if let Some(top) = store_fwd.last_mut() {
                    top.insert(part, (inst_id, ep));
                }
            }
        }
        OpCode::GetField => {
            let meta_opt = func.field_meta(inst_id).or_else(|| match &node.operands {
                Operands::GetField { meta, .. } => Some(meta.clone()),
                _ => None,
            });
            let meta_part =
                meta_opt.and_then(|m| m.as_mono()).map(|(s, sl)| (s.as_u32(), sl.as_u32()));
            let ops = node.operands();
            if let (Some((shape_id, slot_index)), false) = (meta_part, ops.is_empty()) {
                let base = canonical_base(func, ops[0]);
                let part = Partition::Field(base.0, shape_id, slot_index);
                let ep = compute_field_epoch(func, ops[0], base.0, shape_id, slot_index, epochs);
                if let Some(top) = store_fwd.last_mut() {
                    top.insert(part, (inst_id, ep));
                }
            }
        }
        OpCode::LoadContextSlot => {
            let ops = node.operands();
            if ops.len() >= 2 {
                if let Some(ConstValue::I32(s)) = func.const_value(ops[1]) {
                    let base = canonical_base(func, ops[0]);
                    let slot = s as u32;
                    let part = Partition::Context(base.0, slot);
                    let ep = compute_context_epoch(func, ops[0], base.0, slot, epochs);
                    if let Some(top) = store_fwd.last_mut() {
                        top.insert(part, (inst_id, ep));
                    }
                }
            }
        }
        OpCode::ArrayLen => {
            let ops = node.operands();
            if !ops.is_empty() {
                let base = canonical_base(func, ops[0]);
                let part = Partition::ArrayLen(base.0);
                let ep = *epochs.get(&part).unwrap_or(&0)
                    + *epochs.get(&Partition::GlobalHeap).unwrap_or(&0);
                if let Some(top) = store_fwd.last_mut() {
                    top.insert(part, (inst_id, ep));
                }
            }
        }
        _ => {}
    }
}

pub(super) fn invalidate_set_field_store_fwd(
    func: &IrFunction,
    inst_id: ValueId,
    node: &Node,
    store_fwd: &mut [FxHashMap<Partition, (ValueId, u64)>],
) {
    let field_meta_opt = func.field_meta(inst_id).or_else(|| match &node.operands {
        Operands::SetField { meta, .. } => Some(meta.clone()),
        _ => None,
    });
    let ops = node.operands();
    if let (Some(meta), false) = (field_meta_opt, ops.is_empty()) {
        let store_base = ops[0];
        let mut targets: Vec<(u32, u32)> = Vec::new();
        meta.for_each_target(|s, sl| targets.push((s.as_u32(), sl)));
        for scope in store_fwd.iter_mut() {
            scope.retain(|part, _| match part {
                Partition::Field(b, s, sl) => {
                    if !targets.iter().any(|&(ts, tsl)| ts == *s && tsl == *sl) {
                        return true;
                    }
                    bases_provably_disjoint(func, ValueId(*b), store_base)
                }
                _ => true,
            });
        }
    } else if !ops.is_empty() {
        let store_base = ops[0];
        for scope in store_fwd.iter_mut() {
            scope.retain(|part, _| match part {
                Partition::Field(b, ..) => bases_provably_disjoint(func, ValueId(*b), store_base),
                _ => true,
            });
        }
    } else {
        for scope in store_fwd.iter_mut() {
            scope.retain(|part, _| !matches!(part, Partition::Field(..)));
        }
    }
}

fn invalidate_array_store_fwd(
    func: &IrFunction,
    inst_id: ValueId,
    node: &Node,
    store_fwd: &mut [FxHashMap<Partition, (ValueId, u64)>],
) {
    let ops = node.operands();
    let (store_base, store_idx) = if ops.len() >= 2 {
        (ops[0], ops[1])
    } else {
        for scope in store_fwd.iter_mut() {
            scope.clear();
        }
        return;
    };
    let store_ik = get_index_key(func, store_idx);
    let store_raw_kind_tag = if node.op == OpCode::StoreRaw {
        func.store_raw_kind(inst_id).map(|k| k as u8)
    } else {
        None
    };
    for scope in store_fwd.iter_mut() {
        scope.retain(|part, _| match part {
            Partition::ArrayElem(base, ik) => {
                if bases_provably_disjoint(func, ValueId(*base), store_base) {
                    return true;
                }
                if node.op == OpCode::StoreRaw {
                    return false;
                }
                match (&store_ik, ik) {
                    (IndexKey::Const(a), IndexKey::Const(b)) => a != b,
                    _ => false,
                }
            }
            Partition::RawArrayElem(base, k_tag, ik) => {
                if bases_provably_disjoint(func, ValueId(*base), store_base) {
                    return true;
                }
                if store_raw_kind_tag != Some(*k_tag) {
                    return false;
                }
                match (&store_ik, ik) {
                    (IndexKey::Const(a), IndexKey::Const(b)) => a != b,
                    _ => false,
                }
            }
            Partition::Field(base, field_shape, slot) => {
                if node.op == OpCode::StoreRaw {
                    return true;
                }
                if bases_provably_disjoint(func, ValueId(*base), store_base) {
                    return true;
                }
                // `OpCode::Store` enforces `shape_id == ShapeId::ARRAY` at runtime for
                // array/unresolved bases, so it can only alias a non-array `Field` when
                // `store_base` is a known allocation carrying that exact non-array shape.
                let may_match_shape = *field_shape == ShapeId::ARRAY.as_u32()
                    || func.alloc_shape_id(store_base) == Some(ShapeId(*field_shape));
                if !may_match_shape {
                    return true;
                }
                match &store_ik {
                    IndexKey::Const(a) if *a >= 0 => (*a as u32) != *slot,
                    _ => false,
                }
            }
            _ => true,
        });
    }
}

pub(super) fn invalidate_store_fwd_for_write(
    func: &IrFunction,
    inst_id: ValueId,
    node: &Node,
    store_fwd: &mut [FxHashMap<Partition, (ValueId, u64)>],
) {
    match node.op {
        OpCode::Store | OpCode::StoreRaw => {
            invalidate_array_store_fwd(func, inst_id, node, store_fwd);
        }
        OpCode::SetField => invalidate_set_field_store_fwd(func, inst_id, node, store_fwd),
        OpCode::Alloc => {}
        OpCode::StoreContextSlot => {
            let ops = node.operands();
            if ops.len() >= 2 {
                let store_base = ops[0];
                if let Some(ConstValue::I32(s)) = func.const_value(ops[1]) {
                    let target_slot = s as u32;
                    for scope in store_fwd.iter_mut() {
                        scope.retain(|part, _| match part {
                            Partition::Context(b, sl) => {
                                if *sl != target_slot {
                                    return true;
                                }
                                bases_provably_disjoint(func, ValueId(*b), store_base)
                            }
                            _ => true,
                        });
                    }
                } else {
                    for scope in store_fwd.iter_mut() {
                        scope.retain(|part, _| match part {
                            Partition::Context(b, ..) => {
                                bases_provably_disjoint(func, ValueId(*b), store_base)
                            }
                            _ => true,
                        });
                    }
                }
            } else {
                for scope in store_fwd.iter_mut() {
                    scope.retain(|part, _| !matches!(part, Partition::Context(..)));
                }
            }
        }
        _ => {
            for scope in store_fwd.iter_mut() {
                scope.clear();
            }
        }
    }
}

pub(super) fn try_store_load_forward(
    func: &IrFunction,
    inst_id: ValueId,
    node: &Node,
    store_fwd: &[FxHashMap<Partition, (ValueId, u64)>],
    epochs: &FxHashMap<Partition, u64>,
) -> Option<ValueId> {
    let ops = node.operands();
    let raw_base = ops.first().copied()?;
    let part = match node.op {
        OpCode::Load if ops.len() >= 2 => {
            let base = canonical_base(func, ops[0]);
            let ik = get_index_key(func, ops[1]);
            Partition::ArrayElem(base.0, ik)
        }
        OpCode::LoadRaw if ops.len() >= 2 => {
            let base = canonical_base(func, ops[0]);
            let ik = get_index_key(func, ops[1]);
            let k = func.load_raw_kind(inst_id)?;
            Partition::RawArrayElem(base.0, k as u8, ik)
        }
        OpCode::GetField => {
            let meta_opt = func.field_meta(inst_id).or_else(|| match &node.operands {
                Operands::GetField { meta, .. } => Some(meta.clone()),
                _ => None,
            });
            let (shape_id, slot_index) =
                meta_opt.and_then(|m| m.as_mono()).map(|(s, sl)| (s.as_u32(), sl.as_u32()))?;
            let base = canonical_base(func, raw_base);
            Partition::Field(base.0, shape_id, slot_index)
        }
        OpCode::ArrayLen => {
            let base = canonical_base(func, raw_base);
            Partition::ArrayLen(base.0)
        }
        OpCode::LoadContextSlot if ops.len() >= 2 => {
            if let Some(ConstValue::I32(s)) = func.const_value(ops[1]) {
                let base = canonical_base(func, ops[0]);
                Partition::Context(base.0, s as u32)
            } else {
                return None;
            }
        }
        _ => return None,
    };

    let current_ep = match &part {
        Partition::Field(base, shape_id, slot_index) => {
            compute_field_epoch(func, raw_base, *base, *shape_id, *slot_index, epochs)
        }
        Partition::Context(base, slot) => {
            compute_context_epoch(func, raw_base, *base, *slot, epochs)
        }
        Partition::ArrayElem(base, ik) | Partition::RawArrayElem(base, _, ik) => {
            compute_array_elem_epoch(func, raw_base, *base, ik, epochs)
        }
        _ => *epochs.get(&part).unwrap_or(&0) + *epochs.get(&Partition::GlobalHeap).unwrap_or(&0),
    };

    for scope in store_fwd.iter().rev() {
        if let Some(&(val, stored_ep)) = scope.get(&part) {
            if stored_ep == current_ep {
                if func.value_type(val) == func.value_type(inst_id) {
                    return Some(val);
                }
                return None;
            }
            return None;
        }
    }
    None
}

fn bump_epochs_for_array_store(
    func: &IrFunction,
    ops: &[ValueId],
    epochs: &mut FxHashMap<Partition, u64>,
) {
    let bump = |ep: &mut FxHashMap<Partition, u64>, p: Partition| {
        *ep.entry(p).or_default() += 1;
    };
    if ops.len() < 2 {
        bump(epochs, Partition::GlobalHeap);
        return;
    }
    let base = canonical_base(func, ops[0]);
    let is_unresolved = func.resolve_origin_alloc(ops[0]).is_none();
    let ik = get_index_key(func, ops[1]);
    bump(epochs, Partition::ArrayElem(base.0, ik.clone()));
    bump(epochs, Partition::AnyArrayElem(ik.clone()));
    if is_unresolved {
        bump(epochs, Partition::UnresolvedArrayElem(ik.clone()));
    }
    match ik {
        IndexKey::Var(_) => {
            bump(epochs, Partition::ArrayAll(base.0));
            bump(epochs, Partition::AnyArrayAll);
            if is_unresolved {
                bump(epochs, Partition::UnresolvedArrayAll);
            }
            if func.alloc_shape_id(base).is_some_and(|s| s != ShapeId::ARRAY) {
                bump(epochs, Partition::GlobalHeap);
            }
        }
        IndexKey::Const(slot) => {
            bump(epochs, Partition::ArrayConstStores(base.0));
            bump(epochs, Partition::AnyArrayConstStores);
            if is_unresolved {
                bump(epochs, Partition::UnresolvedArrayConstStores);
            }
            if slot >= 0 {
                if let Some(shape_id) = func.alloc_shape_id(base).filter(|s| *s != ShapeId::ARRAY) {
                    bump(epochs, Partition::Field(base.0, shape_id.as_u32(), slot as u32));
                    bump(epochs, Partition::Property(shape_id.as_u32(), slot as u32));
                }
            }
        }
    }
}

pub(super) fn bump_epochs_for_write(
    func: &IrFunction,
    inst_id: ValueId,
    node: &Node,
    epochs: &mut FxHashMap<Partition, u64>,
) {
    let bump = |ep: &mut FxHashMap<Partition, u64>, p: Partition| {
        *ep.entry(p).or_default() += 1;
    };

    match node.op {
        OpCode::SetField => {
            let field_meta_opt = func.field_meta(inst_id).or_else(|| match &node.operands {
                Operands::SetField { meta, .. } => Some(meta.clone()),
                _ => None,
            });
            let ops = node.operands();
            if let (Some(meta), false) = (field_meta_opt, ops.is_empty()) {
                let base = canonical_base(func, ops[0]);
                let is_unresolved = func.resolve_origin_alloc(ops[0]).is_none();
                meta.for_each_target(|shape_id, slot_index| {
                    let s = shape_id.as_u32();
                    bump(epochs, Partition::Field(base.0, s, slot_index));
                    bump(epochs, Partition::Property(s, slot_index));
                    if is_unresolved {
                        bump(epochs, Partition::UnresolvedProperty(s, slot_index));
                    }
                });
            } else {
                bump(epochs, Partition::GlobalHeap);
            }
        }
        OpCode::Store | OpCode::StoreRaw => {
            bump_epochs_for_array_store(func, node.operands(), epochs);
        }
        OpCode::StoreContextSlot => {
            let ops = node.operands();
            if ops.len() >= 2 {
                if let Some(ConstValue::I32(s)) = func.const_value(ops[1]) {
                    let base = canonical_base(func, ops[0]);
                    let slot = s as u32;
                    bump(epochs, Partition::Context(base.0, slot));
                    bump(epochs, Partition::ContextSlot(slot));
                    if func.resolve_origin_alloc(ops[0]).is_none() {
                        bump(epochs, Partition::UnresolvedContextSlot(slot));
                    }
                } else {
                    bump(epochs, Partition::GlobalHeap);
                }
            }
        }
        OpCode::Alloc => {
            // Fresh allocations do not mutate existing memory partitions.
        }
        _ => {
            bump(epochs, Partition::GlobalHeap);
        }
    }
}
