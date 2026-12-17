//! Whole-function heap shape and non-null provenance propagation across homogeneous
//! arrays, object fields, nullable linked structures, and null-guarded branch blocks.

use crate::jit::ir::{
    BlockId, CalleeId, CalleeRef, ConstValue, IrFunction, IrType, OpCode, ShapeId, Terminator,
    ValueId,
};
use crate::jit::opt::sra::{find_alloc_aliases, CalleeEscapeSummary, CalleeParamEscape};
use crate::jit::opt::sra_phi::collect_incoming_phi_edges;
use std::collections::{HashMap, HashSet};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct ProvenValShape {
    pub(super) shape_id: ShapeId,
    pub(super) nullable: bool,
    pub(super) elem_shape_id: Option<ShapeId>,
    elem_nullable: bool,
    nested_elem_shape_id: Option<ShapeId>,
    nested_elem_nullable: bool,
}

impl ProvenValShape {
    const fn plain(shape_id: ShapeId, nullable: bool) -> Self {
        Self {
            shape_id,
            nullable,
            elem_shape_id: None,
            elem_nullable: false,
            nested_elem_shape_id: None,
            nested_elem_nullable: false,
        }
    }
}

fn is_const_null_val(func: &IrFunction, v: ValueId) -> bool {
    func.node(v).is_some_and(|n| n.op == OpCode::ConstNull)
}

fn is_def_block_fully_init(func: &IrFunction, arr_id: ValueId, count: usize) -> bool {
    if !(1..=64).contains(&count) {
        return false;
    }
    let Some(blk) = func.blocks().iter().find(|b| b.insts().contains(&arr_id)) else {
        return false;
    };
    let target_mask = if count == 64 { !0u64 } else { (1u64 << count) - 1 };
    let mut mask = 0u64;
    let mut seen_alloc = false;
    for &iv in blk.insts() {
        if iv == arr_id {
            seen_alloc = true;
            continue;
        }
        if !seen_alloc {
            continue;
        }
        let Some(node) = func.node(iv) else { continue };
        let ops = node.operands();
        if node.op == OpCode::Store
            && ops.len() >= 3
            && (ops[0] == arr_id || func.resolve_origin_alloc(ops[0]) == Some(arr_id))
            && ops[1] != arr_id
            && ops[2] != arr_id
        {
            if let Some(ConstValue::I32(idx)) = func.const_value(ops[1]) {
                if idx >= 0 && (idx as usize) < count {
                    mask |= 1u64 << idx;
                }
            }
        } else if (crate::jit::ir::effect_of(node.op) >= crate::jit::ir::Effect::ReadsMem
            || ops.contains(&arr_id))
            && mask != target_mask
        {
            return false;
        }
    }
    mask == target_mask
}

fn is_self_array_load(func: &IrFunction, val_iv: ValueId, arr_id: ValueId) -> bool {
    let Some(node) = func.node(val_iv) else { return false };
    node.op == OpCode::Load
        && node.ty == IrType::Val
        && !node.operands().is_empty()
        && func.resolve_origin_alloc(node.operands()[0]).unwrap_or(node.operands()[0]) == arr_id
}

fn block_keeps_aliases_closed(
    func: &IrFunction,
    alloc_id: ValueId,
    b: &crate::jit::ir::Block,
    aliases: &HashSet<ValueId>,
    callee_summaries: &HashMap<CalleeId, CalleeEscapeSummary>,
) -> bool {
    if matches!(&b.term, Terminator::EntryBail { .. })
        && b.insts.iter().any(|&iv| {
            func.node(iv).is_some_and(|n| n.operands().iter().any(|op| aliases.contains(op)))
        })
    {
        return false;
    }
    if !crate::jit::opt::sra::block_terminator_keeps_aliases_closed(func, &b.term, aliases) {
        return false;
    }
    for &u_inst in &b.insts {
        if aliases.contains(&u_inst) {
            continue;
        }
        let Some(unode) = func.node(u_inst) else { continue };
        let ops = unode.operands();
        if !ops.iter().any(|op| aliases.contains(op)) {
            continue;
        }
        let ok = match unode.op {
            OpCode::Load | OpCode::LoadRaw => {
                ops.len() >= 2 && aliases.contains(&ops[0]) && !aliases.contains(&ops[1])
            }
            OpCode::GetField
            | OpCode::ArrayLen
            | OpCode::IsNull
            | OpCode::IsUndefined
            | OpCode::IsNullOrUndefined => ops.len() == 1 && aliases.contains(&ops[0]),
            OpCode::Store | OpCode::StoreRaw => {
                ops.len() >= 3
                    && !aliases.contains(&ops[1])
                    && ((aliases.contains(&ops[0])
                        && !aliases.contains(&ops[2])
                        && func.resolve_origin_alloc(ops[0]) == Some(alloc_id))
                        || (!aliases.contains(&ops[0]) && aliases.contains(&ops[2])))
            }
            OpCode::SetField => {
                ops.len() == 2
                    && ((aliases.contains(&ops[0])
                        && !aliases.contains(&ops[1])
                        && func.resolve_origin_alloc(ops[0]) == Some(alloc_id))
                        || (!aliases.contains(&ops[0]) && aliases.contains(&ops[1])))
            }
            OpCode::CallDirect => {
                matches!(func.callee_ref(u_inst), Some(CalleeRef::Direct { callee_id, .. })
                if callee_summaries.get(callee_id).is_some_and(|summary| {
                    ops.iter().enumerate().all(|(idx, op)| {
                        !aliases.contains(op)
                            || summary.param_escapes.get(idx)
                                == Some(&CalleeParamEscape::ReadOnlyNoEscape)
                    })
                }))
            }
            _ => false,
        };
        if !ok {
            return false;
        }
    }
    true
}

fn expand_container_aliases_closed(
    func: &IrFunction,
    alloc_id: ValueId,
    aliases: &mut HashSet<ValueId>,
    callee_summaries: &HashMap<CalleeId, CalleeEscapeSummary>,
    depth: usize,
) -> bool {
    let mut outer_alias_sets: Vec<HashSet<ValueId>> = Vec::new();
    let mut seen_outers: HashSet<ValueId> = HashSet::new();
    for b in func.blocks() {
        for &inst in &b.insts {
            let Some(node) = func.node(inst) else { continue };
            let ops = node.operands();
            let stored_in_container = (matches!(node.op, OpCode::Store | OpCode::StoreRaw)
                && ops.len() >= 3
                && aliases.contains(&ops[2]))
                || (node.op == OpCode::SetField && ops.len() == 2 && aliases.contains(&ops[1]));
            if !stored_in_container {
                continue;
            }
            let Some(outer) = func.resolve_origin_alloc(ops[0]) else {
                return false;
            };
            if outer == alloc_id || func.node(outer).is_none_or(|n| n.op != OpCode::Alloc) {
                return false;
            }
            if !seen_outers.insert(outer) {
                continue;
            }
            let Some(outer_aliases) =
                closed_world_alloc_aliases_depth(func, outer, callee_summaries, depth + 1)
            else {
                return false;
            };
            outer_alias_sets.push(outer_aliases);
        }
    }
    for outer_aliases in outer_alias_sets {
        for b in func.blocks() {
            for &inst in &b.insts {
                if !matches!(func.value_type(inst), IrType::Val | IrType::Ptr(_)) {
                    continue;
                }
                let Some(node) = func.node(inst) else { continue };
                let ops = node.operands();
                if !ops.is_empty()
                    && outer_aliases.contains(&ops[0])
                    && matches!(node.op, OpCode::Load | OpCode::LoadRaw | OpCode::GetField)
                {
                    aliases.extend(find_alloc_aliases(func, inst));
                }
            }
        }
    }
    true
}

fn closed_world_alloc_aliases_depth(
    func: &IrFunction,
    alloc_id: ValueId,
    callee_summaries: &HashMap<CalleeId, CalleeEscapeSummary>,
    depth: usize,
) -> Option<HashSet<ValueId>> {
    if depth > 3 || func.node(alloc_id).is_none_or(|n| n.op != OpCode::Alloc) {
        return None;
    }
    let mut aliases = find_alloc_aliases(func, alloc_id);
    for hop in 0..4 {
        let prev_len = aliases.len();
        if !expand_container_aliases_closed(func, alloc_id, &mut aliases, callee_summaries, depth) {
            return None;
        }
        if aliases.len() == prev_len {
            break;
        }
        if hop == 3 {
            return None;
        }
    }
    if func.entry_guards().iter().any(|g| aliases.contains(&g.value)) {
        return None;
    }
    func.blocks()
        .iter()
        .all(|b| block_keeps_aliases_closed(func, alloc_id, b, &aliases, callee_summaries))
        .then_some(aliases)
}

/// Returns `true` iff `alloc_id` is a local `OpCode::Alloc` whose element/field slots can never
/// be mutated outside `func`'s own direct `Store`/`StoreRaw`/`SetField` instructions (neither
/// escaping via return/bail/untracked-phi nor passed to any mutating or escaping callee).
#[must_use]
pub fn is_alloc_slots_closed_world(
    func: &IrFunction,
    alloc_id: ValueId,
    callee_summaries: &HashMap<CalleeId, CalleeEscapeSummary>,
) -> bool {
    closed_world_alloc_aliases_depth(func, alloc_id, callee_summaries, 0).is_some()
}

/// Collects the bitmask of slots (`< slot_count <= 64`) directly initialized via `Store` in
/// `block_insts` immediately after `alloc_inst`, stopping at any read, call, or escape of `alloc_inst`.
pub(super) fn collect_plain_alloc_store_mask(
    func: &IrFunction,
    block_insts: &[ValueId],
    alloc_inst: ValueId,
    slot_count: i32,
) -> u64 {
    let mut mask = 0u64;
    let mut seen = false;
    for &st in block_insts {
        if st == alloc_inst {
            seen = true;
            continue;
        }
        if !seen {
            continue;
        }
        let Some(sn) = func.node(st) else { continue };
        let sops = sn.operands();
        if sn.op == OpCode::Store
            && sops.len() >= 3
            && sops[0] == alloc_inst
            && sops[1] != alloc_inst
            && sops[2] != alloc_inst
        {
            if let Some(ConstValue::I32(s)) = func.const_value(sops[1]) {
                if s >= 0 && s < slot_count && s < 64 {
                    mask |= 1u64 << s;
                }
            }
        } else if sops.contains(&alloc_inst) {
            break;
        }
    }
    mask
}

#[derive(Clone, Copy, Default)]
struct ArrayElemShapeSummary {
    elem_shape_id: Option<ShapeId>,
    elem_nullable: bool,
    nested_elem_shape_id: Option<ShapeId>,
    nested_elem_nullable: bool,
}

fn compute_homogeneous_array_elem_shape(
    func: &IrFunction,
    arr_id: ValueId,
    count: usize,
    proven: &HashMap<ValueId, ProvenValShape>,
    closed_world: bool,
) -> Option<ArrayElemShapeSummary> {
    if count == 0 || !closed_world {
        return None;
    }
    let def_fully_init = is_def_block_fully_init(func, arr_id, count);
    if !def_fully_init {
        return None;
    }
    let mut init_mask: u64 = 0;
    let mut common_elem: Option<(ShapeId, Option<ShapeId>)> = None;
    let mut saw_null = false;
    let mut saw_nested_null = false;
    for b in func.blocks() {
        for &inst in &b.insts {
            let Some(node) = func.node(inst) else { continue };
            if !matches!(node.op, OpCode::Store | OpCode::StoreRaw) || node.operands().len() < 3 {
                continue;
            }
            let ops = node.operands();
            let base_origin = func.resolve_origin_alloc(ops[0]).unwrap_or(ops[0]);
            if base_origin != arr_id {
                if func.node(base_origin).is_none_or(|n| n.op != OpCode::Alloc) {
                    return None;
                }
                continue;
            }
            if is_const_null_val(func, ops[2]) {
                saw_null = true;
            } else if def_fully_init && is_self_array_load(func, ops[2], arr_id) {
                continue;
            } else {
                let val_info = proven.get(&ops[2])?;
                if val_info.nullable {
                    saw_null = true;
                }
                if val_info.elem_nullable {
                    saw_nested_null = true;
                }
                let pair = (val_info.shape_id, val_info.elem_shape_id);
                match common_elem {
                    None => common_elem = Some(pair),
                    Some(prev) if prev == pair => {}
                    Some(_) => return None,
                }
            }
            if let Some(ConstValue::I32(idx)) = func.const_value(ops[1]) {
                if idx >= 0 && (idx as usize) < count && (idx as usize) < 64 {
                    init_mask |= 1u64 << idx;
                }
            }
        }
    }
    let target_mask = if count >= 64 { !0u64 } else { (1u64 << count) - 1 };
    let (elem_s, nested_s) = (init_mask == target_mask).then_some(common_elem)??;
    Some(ArrayElemShapeSummary {
        elem_shape_id: Some(elem_s),
        elem_nullable: saw_null,
        nested_elem_shape_id: nested_s,
        nested_elem_nullable: saw_nested_null,
    })
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct FieldShapeSummary {
    shape_id: Option<ShapeId>,
    nullable: bool,
}

fn merge_field_shape_entry(
    slot_entry: &mut Option<FieldShapeSummary>,
    new_val: Option<FieldShapeSummary>,
) {
    let (Some(cur), Some(inc)) = (*slot_entry, new_val) else {
        *slot_entry = None;
        return;
    };
    let merged_null = cur.nullable || inc.nullable;
    match (cur.shape_id, inc.shape_id) {
        (None, other) | (other, None) => {
            *slot_entry = Some(FieldShapeSummary { shape_id: other, nullable: merged_null });
        }
        (Some(a), Some(b)) if a == b => {
            *slot_entry = Some(FieldShapeSummary { shape_id: Some(a), nullable: merged_null });
        }
        _ => *slot_entry = None,
    }
}

fn collect_alloc_init_mask(
    func: &IrFunction,
    block_insts: &[ValueId],
    pos: usize,
    alloc_inst: ValueId,
) -> u64 {
    let mut mask = 0u64;
    for &later in &block_insts[pos + 1..] {
        let Some(ln) = func.node(later) else { continue };
        let lops = ln.operands();
        if ln.op == OpCode::Store
            && lops.len() >= 3
            && lops[0] == alloc_inst
            && lops[1] != alloc_inst
            && lops[2] != alloc_inst
        {
            if let Some(ConstValue::I32(s)) = func.const_value(lops[1]) {
                if (0..64).contains(&s) {
                    mask |= 1u64 << (s as u32);
                }
            }
        } else if ln.op == OpCode::SetField
            && lops.len() == 2
            && lops[0] == alloc_inst
            && lops[1] != alloc_inst
        {
            if let Some((shape_id, slot_index)) = func.field_meta(later).and_then(|m| m.as_mono()) {
                let s = slot_index.as_u32();
                if func.alloc_shape_id(alloc_inst) == Some(shape_id) && s < 64 {
                    mask |= 1u64 << s;
                }
            }
        } else if lops.contains(&alloc_inst) {
            // Stop once the object is read, stored into another container, or passed to a call.
            break;
        }
    }
    mask
}

fn compute_proven_object_field_shapes(
    func: &IrFunction,
    proven: &HashMap<ValueId, ProvenValShape>,
) -> HashMap<(ShapeId, u32), (ShapeId, bool)> {
    if func.has_heap_entry_params() {
        return HashMap::new();
    }
    let mut init_masks: HashMap<ShapeId, u64> = HashMap::new();
    let mut poisoned_shapes: HashSet<ShapeId> = HashSet::new();
    let mut field_shapes: HashMap<(ShapeId, u32), Option<FieldShapeSummary>> = HashMap::new();
    for b in func.blocks() {
        for (pos, &inst) in b.insts.iter().enumerate() {
            let Some(node) = func.node(inst) else { continue };
            if matches!(
                node.op,
                OpCode::CallDirect
                    | OpCode::CallIndirect
                    | OpCode::DeleteProp
                    | OpCode::CopyObjectProps
                    | OpCode::StoreRaw
            ) {
                return HashMap::new();
            }
            if node.op == OpCode::Alloc {
                if let Some(sid) = func.alloc_shape_id(inst).filter(|&s| s != ShapeId::ARRAY) {
                    let mask = collect_alloc_init_mask(func, &b.insts, pos, inst);
                    init_masks.entry(sid).and_modify(|m| *m &= mask).or_insert(mask);
                }
                continue;
            }
            let ops = node.operands();
            if node.op == OpCode::Store && ops.len() >= 3 {
                let base = func.resolve_origin_alloc(ops[0]).unwrap_or(ops[0]);
                let Some(shape_id) = func.alloc_shape_id(base).filter(|&s| s != ShapeId::ARRAY)
                else {
                    // Store through an unresolved non-array base could mutate any object shape.
                    if func.alloc_shape_id(base) != Some(ShapeId::ARRAY) {
                        return HashMap::new();
                    }
                    continue;
                };
                if let Some(ConstValue::I32(slot)) = func.const_value(ops[1]) {
                    if slot >= 0 {
                        let key = (shape_id, slot as u32);
                        let val_shape = if is_const_null_val(func, ops[2]) {
                            Some(FieldShapeSummary { shape_id: None, nullable: true })
                        } else {
                            proven.get(&ops[2]).map(|p| FieldShapeSummary {
                                shape_id: Some(p.shape_id),
                                nullable: p.nullable,
                            })
                        };
                        field_shapes
                            .entry(key)
                            .and_modify(|e| merge_field_shape_entry(e, val_shape))
                            .or_insert(val_shape);
                    } else {
                        poisoned_shapes.insert(shape_id);
                    }
                } else {
                    poisoned_shapes.insert(shape_id);
                }
            } else if node.op == OpCode::SetField && ops.len() == 2 {
                if let Some(meta) = func.field_meta(inst) {
                    match meta {
                        crate::jit::ir::FieldMeta::Poly(pic) => {
                            for stub in &pic.stubs {
                                field_shapes.insert((stub.shape_id, stub.slot_offset as u32), None);
                            }
                        }
                        crate::jit::ir::FieldMeta::Mono { shape_id, slot_index } => {
                            let key = (shape_id, slot_index.as_u32());
                            let val_shape = if is_const_null_val(func, ops[1]) {
                                Some(FieldShapeSummary { shape_id: None, nullable: true })
                            } else {
                                proven.get(&ops[1]).map(|p| FieldShapeSummary {
                                    shape_id: Some(p.shape_id),
                                    nullable: p.nullable,
                                })
                            };
                            field_shapes
                                .entry(key)
                                .and_modify(|e| merge_field_shape_entry(e, val_shape))
                                .or_insert(val_shape);
                        }
                    }
                }
            }
        }
    }
    field_shapes
        .into_iter()
        .filter_map(|((sid, slot), v)| {
            if poisoned_shapes.contains(&sid) || slot >= 64 {
                return None;
            }
            let mask = init_masks.get(&sid).copied().unwrap_or(0);
            if (mask & (1u64 << slot)) == 0 {
                return None;
            }
            v.and_then(|fs| fs.shape_id.map(|s| ((sid, slot), (s, fs.nullable))))
        })
        .collect()
}

fn propagate_block_param_proven_shapes(
    func: &IrFunction,
    field_shapes: &HashMap<(ShapeId, u32), (ShapeId, bool)>,
    proven: &mut HashMap<ValueId, ProvenValShape>,
) {
    let num_blocks = func.blocks().len();
    for bi in 0..num_blocks {
        let join_b = BlockId(bi as u32);
        if join_b == func.entry() {
            continue;
        }
        let params = func.block(join_b).params.clone();
        for (p_idx, &p) in params.iter().enumerate() {
            if func.value_type(p) != IrType::Val {
                continue;
            }
            let incoming = collect_incoming_phi_edges(func, join_b, p_idx);
            if incoming.is_empty() {
                continue;
            }
            let mut common_shape: Option<ShapeId> = None;
            let mut any_null = false;
            let mut all_ok = true;
            for &(_, _, arg) in &incoming {
                if arg == p {
                    continue;
                }
                if is_const_null_val(func, arg) {
                    any_null = true;
                    continue;
                }
                let arg_shape = if let Some(info) = proven.get(&arg) {
                    Some((info.shape_id, info.nullable))
                } else if let Some(n) = func.node(arg) {
                    if n.op == OpCode::GetField && n.operands() == [p] {
                        func.field_meta(arg).and_then(|m| m.as_mono()).and_then(
                            |(shape_id, slot_index)| {
                                field_shapes.get(&(shape_id, slot_index.as_u32())).copied()
                            },
                        )
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some((s, is_null)) = arg_shape {
                    any_null |= is_null;
                    match common_shape {
                        None => common_shape = Some(s),
                        Some(prev) if prev == s => {}
                        Some(_) => {
                            all_ok = false;
                            break;
                        }
                    }
                } else {
                    all_ok = false;
                    break;
                }
            }
            if all_ok {
                if let Some(shape_id) = common_shape {
                    proven.insert(
                        p,
                        ProvenValShape {
                            shape_id,
                            nullable: any_null,
                            elem_shape_id: None,
                            elem_nullable: false,
                            nested_elem_shape_id: None,
                            nested_elem_nullable: false,
                        },
                    );
                }
            }
        }
    }
}

/// Propagates whole-function non-null and shape provenance across homogeneous array and object graphs.
pub fn propagate_heap_shape_and_non_null_provenance(func: &mut IrFunction) -> bool {
    propagate_heap_shape_and_non_null_provenance_with_callees(func, &HashMap::new())
}

/// Propagates whole-function non-null and shape provenance with inter-procedural callee escape summaries.
pub fn propagate_heap_shape_and_non_null_provenance_with_callees(
    func: &mut IrFunction,
    callee_summaries: &HashMap<CalleeId, CalleeEscapeSummary>,
) -> bool {
    let mut closed_world_cache: HashMap<ValueId, bool> = HashMap::new();
    let mut proven: HashMap<ValueId, ProvenValShape> = HashMap::new();
    for _pass in 0..4 {
        let prev_len = proven.len();
        let field_shapes = compute_proven_object_field_shapes(func, &proven);
        propagate_block_param_proven_shapes(func, &field_shapes, &mut proven);
        for b in func.blocks() {
            for &inst in &b.insts {
                let Some(node) = func.node(inst) else { continue };
                let ops = node.operands();
                match node.op {
                    OpCode::Alloc if !ops.is_empty() => {
                        let shape_id = func.alloc_shape_id(inst).unwrap_or(ShapeId::ARRAY);
                        let summary = if shape_id == ShapeId::ARRAY {
                            match func.const_value(ops[0]) {
                                Some(ConstValue::I32(c)) if (1..=64).contains(&c) => {
                                    let is_closed =
                                        *closed_world_cache.entry(inst).or_insert_with(|| {
                                            is_alloc_slots_closed_world(
                                                func,
                                                inst,
                                                callee_summaries,
                                            )
                                        });
                                    compute_homogeneous_array_elem_shape(
                                        func, inst, c as usize, &proven, is_closed,
                                    )
                                    .unwrap_or_default()
                                }
                                _ => ArrayElemShapeSummary::default(),
                            }
                        } else {
                            ArrayElemShapeSummary::default()
                        };
                        proven.insert(
                            inst,
                            ProvenValShape {
                                shape_id,
                                nullable: false,
                                elem_shape_id: summary.elem_shape_id,
                                elem_nullable: summary.elem_nullable,
                                nested_elem_shape_id: summary.nested_elem_shape_id,
                                nested_elem_nullable: summary.nested_elem_nullable,
                            },
                        );
                    }
                    OpCode::Load if ops.len() >= 2 && func.value_type(inst) == IrType::Val => {
                        let base = func.resolve_origin_alloc(ops[0]).unwrap_or(ops[0]);
                        if let Some(base_info) = proven.get(&base).or_else(|| proven.get(&ops[0])) {
                            if let Some(elem_shape) = base_info.elem_shape_id {
                                proven.insert(
                                    inst,
                                    ProvenValShape {
                                        shape_id: elem_shape,
                                        nullable: base_info.elem_nullable,
                                        elem_shape_id: base_info.nested_elem_shape_id,
                                        elem_nullable: base_info.nested_elem_nullable,
                                        nested_elem_shape_id: None,
                                        nested_elem_nullable: false,
                                    },
                                );
                            }
                        }
                    }
                    OpCode::GetField if ops.len() == 1 && func.value_type(inst) == IrType::Val => {
                        if let (Some(base_info), Some((shape_id, slot_index))) =
                            (proven.get(&ops[0]), func.field_meta(inst).and_then(|m| m.as_mono()))
                        {
                            if base_info.shape_id == shape_id {
                                if let Some(&(f_shape, f_nullable)) =
                                    field_shapes.get(&(shape_id, slot_index.as_u32()))
                                {
                                    proven.insert(inst, ProvenValShape::plain(f_shape, f_nullable));
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if proven.len() == prev_len && _pass >= 2 {
            break;
        }
    }
    let mut changed = apply_proven_shape_and_non_null_marks(func, &proven);
    let empty_callees = HashMap::new();
    if propagate_closed_world_unit_field_types(func, &empty_callees) {
        changed = true;
    }
    changed
}

use super::sra_field_types::*;
pub use super::sra_field_types::{
    propagate_closed_world_unit_field_types, propagate_whole_script_field_types,
};
