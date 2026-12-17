//! Join-block fresh-allocation phi scalarization (`try_scalarize_phi_allocs`).
//!
//! Scalarizes `BlockParam(Val)` join parameters whose incoming arguments across all
//! predecessor edges are freshly allocated, single-block-initialized `OpCode::Alloc`
//! objects and whose only uses are constant-slot `GetField` or `Load` reads.

use crate::jit::ir::{
    BlockId, ConstValue, IrFunction, IrType, OpCode, ShapeId, Terminator, ValueId,
};
use std::collections::{BTreeMap, HashMap, HashSet};

fn terminator_mentions_val(term: &Terminator, target_val: ValueId) -> bool {
    match term {
        Terminator::Jump { args, .. } => args.contains(&target_val),
        Terminator::Brif { cond, then_args, else_args, .. } => {
            *cond == target_val
                || then_args.contains(&target_val)
                || else_args.contains(&target_val)
        }
        Terminator::Return { value } => *value == Some(target_val),
        Terminator::EntryBail { .. } => false,
    }
}

type ReadSlotsAndInsts = (ShapeId, BTreeMap<u32, IrType>, Vec<(BlockId, ValueId, u32)>);

fn collect_phi_read_slots(func: &IrFunction, p: ValueId) -> Option<ReadSlotsAndInsts> {
    let num_blocks = func.blocks().len();
    let mut required_shape: Option<ShapeId> = None;
    let mut read_slots: BTreeMap<u32, IrType> = BTreeMap::new();
    let mut read_insts: Vec<(BlockId, ValueId, u32)> = Vec::new();
    for ubi in 0..num_blocks {
        let ub = BlockId(ubi as u32);
        let ublock = func.block(ub);
        if terminator_mentions_val(&ublock.term, p) {
            return None;
        }
        for &u_inst in &ublock.insts {
            let Some(unode) = func.node(u_inst) else {
                continue;
            };
            if !unode.operands().contains(&p) {
                continue;
            }
            let shape_and_slot = match unode.op {
                OpCode::GetField if unode.operands() == [p] => {
                    func.field_meta(u_inst).and_then(|m| m.as_mono()).map(|(sh, sl)| (sh, sl.0))
                }
                OpCode::Load if unode.operands().len() == 2 && unode.operands()[0] == p => {
                    match func.const_value(unode.operands()[1]) {
                        Some(ConstValue::I32(c)) if c >= 0 => Some((ShapeId::ARRAY, c as u32)),
                        _ => None,
                    }
                }
                _ => None,
            };
            let (shape, slot) = shape_and_slot?;
            match required_shape {
                None => required_shape = Some(shape),
                Some(prev) if prev == shape => {}
                Some(_) => return None,
            }
            let r_ty = func.value_type(u_inst);
            if let Some(&prev_ty) = read_slots.get(&slot) {
                if prev_ty != r_ty {
                    return None;
                }
            } else {
                read_slots.insert(slot, r_ty);
            }
            read_insts.push((ub, u_inst, slot));
        }
    }
    let shape = required_shape?;
    if read_slots.is_empty() {
        return None;
    }
    Some((shape, read_slots, read_insts))
}

pub(super) fn collect_incoming_phi_edges(
    func: &IrFunction,
    join_b: BlockId,
    param_idx: usize,
) -> Vec<(BlockId, u8, ValueId)> {
    let num_blocks = func.blocks().len();
    let mut incoming_edges: Vec<(BlockId, u8, ValueId)> = Vec::new();
    for pbi in 0..num_blocks {
        let pb = BlockId(pbi as u32);
        match &func.block(pb).term {
            Terminator::Jump { target, args } if *target == join_b => {
                if param_idx < args.len() {
                    incoming_edges.push((pb, 0, args[param_idx]));
                }
            }
            Terminator::Brif { then_block, then_args, else_block, else_args, .. } => {
                if *then_block == join_b && param_idx < then_args.len() {
                    incoming_edges.push((pb, 1, then_args[param_idx]));
                }
                if *else_block == join_b && param_idx < else_args.len() {
                    incoming_edges.push((pb, 2, else_args[param_idx]));
                }
            }
            _ => {}
        }
    }
    incoming_edges
}

fn count_terminator_mentions(term: &Terminator, target_val: ValueId) -> usize {
    match term {
        Terminator::Jump { args, .. } => args.iter().filter(|&&a| a == target_val).count(),
        Terminator::Brif { cond, then_args, else_args, .. } => {
            usize::from(*cond == target_val)
                + then_args.iter().filter(|&&a| a == target_val).count()
                + else_args.iter().filter(|&&a| a == target_val).count()
        }
        Terminator::Return { value } => usize::from(*value == Some(target_val)),
        Terminator::EntryBail { .. } => 0,
    }
}

fn extract_single_block_alloc_slots(
    func: &IrFunction,
    pred_b: BlockId,
    inc_val: ValueId,
    required_shape: ShapeId,
    read_slots: &BTreeMap<u32, IrType>,
) -> Option<HashMap<u32, ValueId>> {
    let inc_node = func.node(inc_val)?;
    if inc_node.op != OpCode::Alloc
        || func.alloc_shape_id(inc_val) != Some(required_shape)
        || !func.block(pred_b).insts.contains(&inc_val)
    {
        return None;
    }
    let num_slots = match inc_node.operands().first().and_then(|&op| func.const_value(op)) {
        Some(ConstValue::I32(c)) if c >= 0 => c as u32,
        _ => return None,
    };
    let num_blocks = func.blocks().len();
    let mut slot_map: HashMap<u32, ValueId> = HashMap::new();
    for ubi in 0..num_blocks {
        let ub = BlockId(ubi as u32);
        let term_uses = count_terminator_mentions(&func.block(ub).term, inc_val);
        let expected_term_uses = usize::from(ub == pred_b);
        if term_uses != expected_term_uses {
            return None;
        }
        for &u_inst in &func.block(ub).insts {
            if u_inst == inc_val {
                continue;
            }
            let Some(unode) = func.node(u_inst) else {
                continue;
            };
            if !unode.operands().contains(&inc_val) {
                continue;
            }
            if ub != pred_b {
                return None;
            }
            match unode.op {
                OpCode::Store
                    if unode.operands().len() == 3
                        && unode.operands()[0] == inc_val
                        && unode.operands()[1] != inc_val
                        && unode.operands()[2] != inc_val =>
                {
                    if let Some(ConstValue::I32(c)) = func.const_value(unode.operands()[1]) {
                        if c >= 0 && (c as u32) < num_slots {
                            slot_map.insert(c as u32, unode.operands()[2]);
                            continue;
                        }
                    }
                    return None;
                }
                OpCode::SetField
                    if unode.operands().len() == 2
                        && unode.operands()[0] == inc_val
                        && unode.operands()[1] != inc_val =>
                {
                    if let Some((sh, slot)) = func.field_meta(u_inst).and_then(|m| m.as_mono()) {
                        if sh == required_shape && slot.0 < num_slots {
                            slot_map.insert(slot.0, unode.operands()[1]);
                            continue;
                        }
                    }
                    return None;
                }
                _ => return None,
            }
        }
    }
    if !read_slots.iter().all(|(&s, &ty)| {
        s < num_slots && slot_map.get(&s).is_some_and(|&v| func.value_type(v) == ty)
    }) {
        return None;
    }
    Some(slot_map)
}

pub fn try_scalarize_phi_allocs(func: &mut IrFunction) -> bool {
    let num_blocks = func.blocks().len();
    for bi in 0..num_blocks {
        let join_b = BlockId(bi as u32);
        let params = func.block(join_b).params.clone();
        for (param_idx, &p) in params.iter().enumerate() {
            if func.value_type(p) != IrType::Val {
                continue;
            }
            let Some((required_shape, read_slots, read_insts)) = collect_phi_read_slots(func, p)
            else {
                continue;
            };
            let incoming_edges = collect_incoming_phi_edges(func, join_b, param_idx);
            if incoming_edges.len() < 2 {
                continue;
            }
            // Reject duplicate edges from the same predecessor block (e.g. `Brif` targeting
            // `join_b` on both arms) so terminator argument lists are never mutated twice.
            let mut seen_preds: HashSet<BlockId> = HashSet::new();
            if incoming_edges.iter().any(|(pred_b, _, _)| !seen_preds.insert(*pred_b)) {
                continue;
            }
            let mut edge_slot_vals: Vec<HashMap<u32, ValueId>> = Vec::new();
            let mut all_valid = true;
            let mut seen_allocs: HashSet<ValueId> = HashSet::new();
            for &(pred_b, _branch_kind, inc_val) in &incoming_edges {
                if !seen_allocs.insert(inc_val) {
                    all_valid = false;
                    break;
                }
                if let Some(slot_map) = extract_single_block_alloc_slots(
                    func,
                    pred_b,
                    inc_val,
                    required_shape,
                    &read_slots,
                ) {
                    edge_slot_vals.push(slot_map);
                } else {
                    all_valid = false;
                    break;
                }
            }
            if !all_valid {
                continue;
            }
            let dummy_val = func.get_or_create_const_null();
            let mut slot_params: HashMap<u32, ValueId> = HashMap::new();
            for (&slot, &slot_ty) in &read_slots {
                let new_p = func.add_block_param(join_b, slot_ty);
                slot_params.insert(slot, new_p);
            }
            for ((pred_b, branch_kind, _), slot_map) in
                incoming_edges.iter().zip(edge_slot_vals.iter())
            {
                let term = &mut func.block_mut(*pred_b).term;
                let target_args = match (term, *branch_kind) {
                    (Terminator::Jump { args, .. }, 0) => Some(args),
                    (Terminator::Brif { then_args, .. }, 1) => Some(then_args),
                    (Terminator::Brif { else_args, .. }, 2) => Some(else_args),
                    _ => None,
                };
                if let Some(args) = target_args {
                    args[param_idx] = dummy_val;
                    for &slot in read_slots.keys() {
                        args.push(slot_map[&slot]);
                    }
                }
            }
            for (ub, u_inst, slot) in read_insts {
                let new_p = slot_params[&slot];
                for rbi in 0..num_blocks {
                    func.replace_all_uses_in_block(BlockId(rbi as u32), u_inst, new_p);
                }
                func.remove_inst(ub, u_inst);
            }
            return true;
        }
    }
    false
}

fn is_base_in_non_escaping_containers(
    base: ValueId,
    non_esc_containers: &HashMap<ValueId, HashSet<ValueId>>,
) -> bool {
    non_esc_containers.values().any(|c_aliases| c_aliases.contains(&base))
}

fn is_inst_non_escaping_for_stack_alloc(
    func: &IrFunction,
    u_inst: ValueId,
    unode: &crate::jit::ir::Node,
    aliases: &HashSet<ValueId>,
    num_slots: u32,
    non_esc_containers: &HashMap<ValueId, HashSet<ValueId>>,
    callee_summaries: &HashMap<crate::jit::ir::CalleeId, crate::jit::opt::sra::CalleeEscapeSummary>,
) -> bool {
    let ops = unode.operands();
    match unode.op {
        OpCode::Load | OpCode::LoadRaw => {
            if ops.len() < 2 || !aliases.contains(&ops[0]) || aliases.contains(&ops[1]) {
                return false;
            }
            match func.const_value(ops[1]) {
                Some(ConstValue::I32(s)) => s >= 0 && (s as u32) < num_slots,
                _ => {
                    func.is_bounds_proven(u_inst)
                        || (unode.op == OpCode::Load
                            && !matches!(unode.ty, IrType::Val | IrType::Ptr(_)))
                }
            }
        }
        OpCode::Store | OpCode::StoreRaw => {
            if ops.len() < 3 || aliases.contains(&ops[1]) {
                return false;
            }
            if aliases.contains(&ops[2]) {
                return !aliases.contains(&ops[0])
                    && is_base_in_non_escaping_containers(ops[0], non_esc_containers);
            }
            if !aliases.contains(&ops[0]) {
                return false;
            }
            match func.const_value(ops[1]) {
                Some(ConstValue::I32(s)) => s >= 0 && (s as u32) < num_slots,
                _ => {
                    func.is_bounds_proven(u_inst)
                        || (unode.op == OpCode::Store
                            && !matches!(unode.ty, IrType::Val | IrType::Ptr(_)))
                }
            }
        }
        OpCode::GetField => {
            ops.len() == 1
                && aliases.contains(&ops[0])
                && func
                    .field_meta(u_inst)
                    .is_some_and(|m| m.all_targets(|_, slot| slot < num_slots))
        }
        OpCode::SetField => {
            if ops.len() != 2 {
                return false;
            }
            if aliases.contains(&ops[1]) {
                return !aliases.contains(&ops[0])
                    && is_base_in_non_escaping_containers(ops[0], non_esc_containers);
            }
            aliases.contains(&ops[0])
                && func
                    .field_meta(u_inst)
                    .is_some_and(|m| m.all_targets(|_, slot| slot < num_slots))
        }
        OpCode::ArrayLen | OpCode::IsNull | OpCode::IsUndefined | OpCode::IsNullOrUndefined => {
            ops.len() == 1 && aliases.contains(&ops[0])
        }
        OpCode::CallDirect => {
            let Some(crate::jit::ir::CalleeRef::Direct { callee_id, .. }) = func.callee_ref(u_inst)
            else {
                return false;
            };
            let Some(summary) = callee_summaries.get(callee_id) else {
                return false;
            };
            ops.iter().enumerate().all(|(idx, op)| {
                !aliases.contains(op)
                    || matches!(
                        summary.param_escapes.get(idx),
                        Some(
                            crate::jit::opt::sra::CalleeParamEscape::ReadOnlyNoEscape
                                | crate::jit::opt::sra::CalleeParamEscape::MutatesNoEscape
                        )
                    )
            })
        }
        _ => false,
    }
}

fn check_block_non_escaping_for_stack_alloc(
    func: &IrFunction,
    b: &crate::jit::ir::Block,
    aliases: &HashSet<ValueId>,
    num_slots: u32,
    non_esc_containers: &HashMap<ValueId, HashSet<ValueId>>,
    callee_summaries: &HashMap<crate::jit::ir::CalleeId, crate::jit::opt::sra::CalleeEscapeSummary>,
) -> bool {
    match &b.term {
        Terminator::EntryBail { .. } => {
            if b.insts.iter().any(|&iv| {
                func.node(iv).is_some_and(|n| n.operands().iter().any(|op| aliases.contains(op)))
            }) {
                return false;
            }
        }
        Terminator::Return { value: Some(v) } if aliases.contains(v) => return false,
        Terminator::Jump { target, args } => {
            let tb = func.block(*target);
            for (idx, a) in args.iter().enumerate() {
                if aliases.contains(a)
                    && (idx >= tb.params.len() || !aliases.contains(&tb.params[idx]))
                {
                    return false;
                }
            }
        }
        Terminator::Brif { cond, then_block, then_args, else_block, else_args } => {
            if aliases.contains(cond) {
                return false;
            }
            let (tb, eb) = (func.block(*then_block), func.block(*else_block));
            if then_args.iter().enumerate().any(|(i, a)| {
                aliases.contains(a) && (i >= tb.params.len() || !aliases.contains(&tb.params[i]))
            }) || else_args.iter().enumerate().any(|(i, a)| {
                aliases.contains(a) && (i >= eb.params.len() || !aliases.contains(&eb.params[i]))
            }) {
                return false;
            }
        }
        _ => {}
    }
    for &u_inst in &b.insts {
        if aliases.contains(&u_inst) {
            continue;
        }
        let Some(unode) = func.node(u_inst) else { continue };
        if unode.operands().iter().any(|op| aliases.contains(op))
            && !is_inst_non_escaping_for_stack_alloc(
                func,
                u_inst,
                unode,
                aliases,
                num_slots,
                non_esc_containers,
                callee_summaries,
            )
        {
            return false;
        }
    }
    true
}

fn expand_aliases_from_containers(
    func: &IrFunction,
    aliases: &mut HashSet<ValueId>,
    non_esc_containers: &HashMap<ValueId, HashSet<ValueId>>,
) -> bool {
    for _hop in 0..8 {
        let prev_len = aliases.len();
        let mut stored_containers: Vec<(ValueId, Option<u32>)> = Vec::new();
        for b in func.blocks() {
            for &inst in &b.insts {
                let Some(node) = func.node(inst) else { continue };
                let ops = node.operands();
                if matches!(node.op, OpCode::Store | OpCode::StoreRaw)
                    && ops.len() >= 3
                    && aliases.contains(&ops[2])
                {
                    let const_slot = match func.const_value(ops[1]) {
                        Some(ConstValue::I32(c)) if c >= 0 => Some(c as u32),
                        _ => None,
                    };
                    for (&c_id, c_aliases) in non_esc_containers {
                        if c_aliases.contains(&ops[0]) {
                            let is_obj = func.alloc_shape_id(c_id) != Some(ShapeId::ARRAY);
                            stored_containers.push((c_id, if is_obj { const_slot } else { None }));
                        }
                    }
                } else if node.op == OpCode::SetField && ops.len() == 2 && aliases.contains(&ops[1])
                {
                    let slot = func
                        .field_meta(inst)
                        .and_then(|m| m.as_mono())
                        .map(|(_, slot)| slot.as_u32());
                    for (&c_id, c_aliases) in non_esc_containers {
                        if c_aliases.contains(&ops[0]) {
                            stored_containers.push((c_id, slot));
                        }
                    }
                }
            }
        }
        for (c_id, req_slot) in stored_containers {
            let Some(c_aliases) = non_esc_containers.get(&c_id) else { continue };
            for b in func.blocks() {
                for &inst in &b.insts {
                    if !matches!(func.value_type(inst), IrType::Val | IrType::Ptr(_)) {
                        continue;
                    }
                    let Some(node) = func.node(inst) else { continue };
                    let ops = node.operands();
                    if ops.is_empty() || !c_aliases.contains(&ops[0]) {
                        continue;
                    }
                    let matches_read = match node.op {
                        OpCode::Load | OpCode::LoadRaw => match req_slot {
                            None => true,
                            Some(s) => match func.const_value(ops[1]) {
                                Some(ConstValue::I32(c)) => c >= 0 && (c as u32) == s,
                                _ => true,
                            },
                        },
                        OpCode::GetField => match req_slot {
                            None => true,
                            Some(s) => func
                                .field_meta(inst)
                                .and_then(|m| m.as_mono())
                                .is_none_or(|(_, slot)| slot.as_u32() == s),
                        },
                        _ => false,
                    };
                    if matches_read {
                        aliases.extend(crate::jit::opt::sra::find_alloc_aliases(func, inst));
                    }
                }
            }
        }
        if aliases.len() == prev_len {
            return true;
        }
    }
    false
}

fn func_may_reenter_self(
    func: &IrFunction,
    callee_summaries: &HashMap<crate::jit::ir::CalleeId, crate::jit::opt::sra::CalleeEscapeSummary>,
) -> bool {
    let Some(self_id) = func.self_callee_id() else {
        return false;
    };
    let mut visited = HashSet::new();
    let mut worklist = Vec::new();
    for b in func.blocks() {
        for &iv in &b.insts {
            if let Some(node) = func.node(iv) {
                if node.op == OpCode::CallIndirect {
                    return true;
                }
            }
            if let Some(crate::jit::ir::CalleeRef::Direct { callee_id, .. }) = func.callee_ref(iv) {
                if *callee_id == self_id {
                    return true;
                }
                if visited.insert(*callee_id) {
                    worklist.push(*callee_id);
                }
            }
        }
    }
    while let Some(cid) = worklist.pop() {
        let Some(summary) = callee_summaries.get(&cid) else {
            return true;
        };
        if summary.has_indirect_call || summary.direct_callees.contains(&self_id) {
            return true;
        }
        for &next_cid in &summary.direct_callees {
            if visited.insert(next_cid) {
                worklist.push(next_cid);
            }
        }
    }
    false
}

fn container_reaches_call(func: &IrFunction, aliases: &HashSet<ValueId>) -> bool {
    func.blocks().iter().any(|b| {
        b.insts.iter().any(|&iv| {
            func.node(iv).is_some_and(|n| {
                matches!(n.op, OpCode::CallDirect | OpCode::CallIndirect)
                    && n.operands().iter().any(|op| aliases.contains(op))
            })
        })
    })
}

type StackAllocCandidatesAndContainers =
    (Vec<(BlockId, ValueId, u32)>, HashMap<ValueId, HashSet<ValueId>>);

fn collect_stack_alloc_candidates_and_containers(
    func: &IrFunction,
) -> StackAllocCandidatesAndContainers {
    let mut cands = Vec::new();
    let mut non_esc_containers: HashMap<ValueId, HashSet<ValueId>> = HashMap::new();
    for (bi, blk) in func.blocks().iter().enumerate() {
        let def_b = BlockId(bi as u32);
        for &inst_id in &blk.insts {
            let Some(node) = func.node(inst_id) else { continue };
            if node.op != OpCode::Alloc || node.operands().is_empty() {
                continue;
            }
            // TypedArrays require HeapObjectPrefix::raw_bytes rather than inline boxed slots.
            if func
                .alloc_shape_id(inst_id)
                .is_some_and(|s| crate::value::TypedArrayKind::from_shape_id(s.as_u32()).is_some())
            {
                continue;
            }
            if let Some(ConstValue::I32(c)) = func.const_value(node.operands()[0]) {
                if (0..=64).contains(&c) {
                    if func.is_alloc_non_escaping(inst_id) {
                        let al = crate::jit::opt::sra::find_alloc_aliases(func, inst_id);
                        if !container_reaches_call(func, &al) {
                            non_esc_containers.insert(inst_id, al);
                        }
                    } else {
                        cands.push((def_b, inst_id, c as u32));
                    }
                }
            }
        }
    }
    let existing_ids: Vec<ValueId> = non_esc_containers.keys().copied().collect();
    for _ in 0..4 {
        let mut grew = false;
        for &cid in &existing_ids {
            let Some(mut al) = non_esc_containers.get(&cid).cloned() else { continue };
            let prev = al.len();
            let _ = expand_aliases_from_containers(func, &mut al, &non_esc_containers);
            if container_reaches_call(func, &al) {
                non_esc_containers.remove(&cid);
                grew = true;
            } else if al.len() != prev {
                grew = true;
                non_esc_containers.insert(cid, al);
            }
        }
        if !grew {
            break;
        }
    }
    (cands, non_esc_containers)
}

/// Marks non-escaping constant-sized entry `OpCode::Alloc` arrays (`<= 64` slots) that are
/// dynamically indexed (and thus cannot be scalar-replaced into registers) with
/// `func.mark_alloc_non_escaping(alloc_id)` so Tier-2 Cranelift stack-allocates them.
pub fn mark_non_escaping_stack_allocs(
    func: &mut IrFunction,
    callee_summaries: &HashMap<crate::jit::ir::CalleeId, crate::jit::opt::sra::CalleeEscapeSummary>,
) -> bool {
    if func_may_reenter_self(func, callee_summaries) {
        return false;
    }
    let idom = crate::jit::opt::loops::compute_idom(func);
    let loops = crate::jit::opt::loops::find_natural_loops(func, &idom);
    let entry = func.entry();
    if loops.iter().any(|nl| nl.blocks.contains(&entry)) {
        return false;
    }
    let (cands, mut non_esc_containers) = collect_stack_alloc_candidates_and_containers(func);
    let mut marked_any = false;
    let mut all_marked_stack_allocs: HashMap<ValueId, HashSet<ValueId>> =
        non_esc_containers.clone();
    /// Cumulative per-function stack-allocation ceiling to prevent stack-clash / overflow.
    const MAX_FUNC_STACK_ALLOC_BYTES: usize = 16 * 1024;
    let mut stack_bytes_used: usize = 0;
    let empty_containers: HashMap<ValueId, HashSet<ValueId>> = HashMap::new();
    for _pass in 0..4 {
        let mut pass_marked = false;
        for &(def_b, alloc_id, num_slots) in &cands {
            if func.is_alloc_non_escaping(alloc_id) {
                continue;
            }
            let alloc_bytes = core::mem::size_of::<crate::value::ObjHeader>().saturating_add(
                (num_slots as usize).saturating_mul(crate::value::ObjHeader::SLOT_STRIDE),
            );
            if stack_bytes_used.saturating_add(alloc_bytes) > MAX_FUNC_STACK_ALLOC_BYTES {
                continue;
            }
            let allowed_containers =
                if def_b == entry { &non_esc_containers } else { &empty_containers };
            let mut aliases = crate::jit::opt::sra::find_alloc_aliases(func, alloc_id);
            if !expand_aliases_from_containers(func, &mut aliases, allowed_containers) {
                continue;
            }
            if func.entry_guards().iter().any(|g| aliases.contains(&g.value)) {
                continue;
            }
            let crosses_loop_header = def_b != entry
                && loops
                    .iter()
                    .any(|nl| func.block(nl.header).params.iter().any(|p| aliases.contains(p)));
            if crosses_loop_header {
                continue;
            }
            let ok = func.blocks().iter().all(|b| {
                check_block_non_escaping_for_stack_alloc(
                    func,
                    b,
                    &aliases,
                    num_slots,
                    allowed_containers,
                    callee_summaries,
                )
            });
            if ok {
                stack_bytes_used = stack_bytes_used.saturating_add(alloc_bytes);
                func.mark_alloc_non_escaping(alloc_id);
                all_marked_stack_allocs.insert(alloc_id, aliases.clone());
                if !container_reaches_call(func, &aliases) {
                    non_esc_containers.insert(alloc_id, aliases);
                }
                marked_any = true;
                pass_marked = true;
            }
        }
        if !pass_marked {
            break;
        }
    }
    if eliminate_write_only_non_escaping_allocs(func, &all_marked_stack_allocs) {
        marked_any = true;
    }
    marked_any
}

fn is_array_origin_len_immutable(func: &IrFunction, origin: ValueId) -> bool {
    let aliases = crate::jit::opt::sra::find_alloc_aliases(func, origin);
    for b in func.blocks() {
        if !crate::jit::opt::sra::block_terminator_keeps_aliases_closed(func, &b.term, &aliases) {
            return false;
        }
        for &iv in &b.insts {
            if aliases.contains(&iv) {
                continue;
            }
            let Some(n) = func.node(iv) else { continue };
            let ops = n.operands();
            if !ops.iter().any(|o| aliases.contains(o)) {
                continue;
            }
            let safe = match n.op {
                OpCode::Load
                | OpCode::ArrayLen
                | OpCode::IsNull
                | OpCode::IsUndefined
                | OpCode::IsNullOrUndefined => ops.first().is_some_and(|b0| aliases.contains(b0)),
                OpCode::Store => {
                    ops.len() >= 3
                        && aliases.contains(&ops[0])
                        && !aliases.contains(&ops[1])
                        && !aliases.contains(&ops[2])
                }
                _ => false,
            };
            if !safe {
                return false;
            }
        }
    }
    true
}

fn fold_const_alloc_array_lens(func: &mut IrFunction) -> bool {
    let mut folded = false;
    let num_blocks = func.blocks().len();
    for bi in 0..num_blocks {
        let b_id = BlockId(bi as u32);
        let insts = func.block(b_id).insts.clone();
        for inst in insts {
            let const_len = func.node(inst).and_then(|n| {
                if n.op != OpCode::ArrayLen || n.operands().len() != 1 {
                    return None;
                }
                let origin = func.resolve_origin_alloc(n.operands()[0])?;
                if func.alloc_shape_id(origin) != Some(ShapeId::ARRAY)
                    || !is_array_origin_len_immutable(func, origin)
                {
                    return None;
                }
                let alloc_node = func.node(origin)?;
                if alloc_node.op != OpCode::Alloc || alloc_node.operands().is_empty() {
                    return None;
                }
                match func.const_value(alloc_node.operands()[0]) {
                    Some(ConstValue::I32(c)) if c >= 0 => Some(c),
                    _ => None,
                }
            });
            if let Some(c) = const_len {
                let c_val = func.get_or_create_const_i32(c);
                func.replace_all_uses(inst, c_val);
                func.remove_inst(b_id, inst);
                folded = true;
            }
        }
    }
    folded
}

fn is_alloc_strictly_write_only(
    func: &IrFunction,
    alloc_id: ValueId,
    aliases: &HashSet<ValueId>,
) -> bool {
    let Some(num_slots) = func
        .node(alloc_id)
        .and_then(|n| n.operands().first().and_then(|&op| func.const_value(op)))
        .and_then(|c| match c {
            ConstValue::I32(v) if v >= 0 => Some(v as u32),
            _ => None,
        })
    else {
        return false;
    };
    for b in func.blocks() {
        for &inst in &b.insts {
            if aliases.contains(&inst) {
                continue;
            }
            let Some(node) = func.node(inst) else { continue };
            let ops = node.operands();
            if !ops.iter().any(|op| aliases.contains(op)) {
                continue;
            }
            let is_pure_store_or_meta = match node.op {
                OpCode::Store | OpCode::StoreRaw => {
                    ops.len() >= 3
                        && aliases.contains(&ops[0])
                        && !aliases.contains(&ops[1])
                        && !aliases.contains(&ops[2])
                        && (func.is_bounds_proven(inst)
                            || matches!(
                                func.const_value(ops[1]),
                                Some(ConstValue::I32(c)) if c >= 0 && (c as u32) < num_slots
                            ))
                }
                OpCode::SetField => {
                    let alloc_shape = func.alloc_shape_id(alloc_id);
                    ops.len() == 2
                        && aliases.contains(&ops[0])
                        && !aliases.contains(&ops[1])
                        && alloc_shape.is_some_and(|sh| {
                            func.field_meta(inst)
                                .and_then(|m| m.resolve_slot_for_shape(sh))
                                .is_some_and(|slot| slot < num_slots)
                        })
                }
                OpCode::ArrayLen => {
                    ops.len() == 1
                        && aliases.contains(&ops[0])
                        && func.alloc_shape_id(alloc_id) == Some(ShapeId::ARRAY)
                }
                OpCode::IsNull | OpCode::IsUndefined | OpCode::IsNullOrUndefined => {
                    ops.len() == 1 && aliases.contains(&ops[0])
                }
                _ => false,
            };
            if !is_pure_store_or_meta {
                return false;
            }
        }
    }
    true
}

fn eliminate_write_only_non_escaping_allocs(
    func: &mut IrFunction,
    non_esc_containers: &HashMap<ValueId, HashSet<ValueId>>,
) -> bool {
    let mut folded_any = fold_const_alloc_array_lens(func);
    let mut dead_aliases: HashMap<ValueId, u32> = HashMap::new();
    for (&alloc_id, aliases) in non_esc_containers {
        if !aliases.is_empty()
            && func.value_type(alloc_id) == IrType::Val
            && aliases.iter().all(|&al| func.value_type(al) == IrType::Val)
            && is_alloc_strictly_write_only(func, alloc_id, aliases)
        {
            let slots = func
                .node(alloc_id)
                .and_then(|n| n.operands().first().and_then(|&op| func.const_value(op)))
                .and_then(|c| match c {
                    ConstValue::I32(v) if v >= 0 => Some(v as u32),
                    _ => None,
                })
                .unwrap_or(0);
            dead_aliases.insert(alloc_id, slots);
            for &al in aliases {
                dead_aliases.insert(al, slots);
            }
        }
    }
    if dead_aliases.is_empty() {
        return folded_any;
    }
    let dummy_ptr = func.get_or_create_const_null();
    let false_i32 = func.get_or_create_const_i32(0);
    let num_blocks = func.blocks().len();
    for bi in 0..num_blocks {
        let b_id = BlockId(bi as u32);
        let insts = func.block(b_id).insts.clone();
        for inst in insts {
            if dead_aliases.contains_key(&inst) {
                if func.node(inst).is_some_and(|n| n.op == OpCode::Alloc) {
                    func.remove_inst(b_id, inst);
                }
                continue;
            }
            let Some(node) = func.node(inst).cloned() else { continue };
            let Some(&base) = node.operands().first() else { continue };
            let Some(&slots) = dead_aliases.get(&base) else { continue };
            match node.op {
                OpCode::Store | OpCode::StoreRaw | OpCode::SetField => {
                    func.remove_inst(b_id, inst);
                }
                OpCode::ArrayLen => {
                    let c_len = func.get_or_create_const_i32(slots as i32);
                    func.replace_all_uses(inst, c_len);
                    func.remove_inst(b_id, inst);
                }
                OpCode::IsNull | OpCode::IsUndefined | OpCode::IsNullOrUndefined => {
                    func.replace_all_uses(inst, false_i32);
                    func.remove_inst(b_id, inst);
                }
                _ => {}
            }
        }
        for &a in dead_aliases.keys() {
            func.replace_all_uses_in_block(b_id, a, dummy_ptr);
        }
    }
    func.retain_preheader_bounds_guards(|g| !dead_aliases.contains_key(&g.base));
    folded_any = true;
    folded_any
}

fn is_alloc_readonly_outside_def_block(func: &IrFunction, alloc_id: ValueId) -> bool {
    if !crate::jit::opt::sra_provenance::is_alloc_slots_closed_world(
        func,
        alloc_id,
        &HashMap::new(),
    ) {
        return false;
    }
    let Some(def_b) = (0..func.blocks().len())
        .map(|i| BlockId(i as u32))
        .find(|&b| func.block(b).insts.contains(&alloc_id))
    else {
        return false;
    };
    let aliases = crate::jit::opt::sra::find_alloc_aliases(func, alloc_id);
    for (bi, b) in func.blocks().iter().enumerate() {
        let b_id = BlockId(bi as u32);
        for &inst in &b.insts {
            let Some(node) = func.node(inst) else { continue };
            let ops = node.operands();
            if matches!(node.op, OpCode::Store | OpCode::StoreRaw | OpCode::SetField)
                && ops.first().is_some_and(|base| aliases.contains(base))
            {
                if b_id != def_b {
                    return false;
                }
                if matches!(node.op, OpCode::Store | OpCode::StoreRaw)
                    && !matches!(func.const_value(ops[1]), Some(ConstValue::I32(c)) if c >= 0)
                {
                    return false;
                }
            }
        }
    }
    true
}

fn loop_reads_readonly_alloc_by_iv(
    func: &IrFunction,
    lp: &crate::jit::opt::loops::NaturalLoop,
) -> bool {
    for &b_id in &lp.blocks {
        for &inst in &func.block(b_id).insts {
            let Some(node) = func.node(inst) else { continue };
            if !matches!(node.op, OpCode::Load | OpCode::LoadRaw) || node.operands().len() < 2 {
                continue;
            }
            let (base, idx) = (node.operands()[0], node.operands()[1]);
            let is_iv =
                crate::jit::opt::loops::resolve_loop_param_alias(func, lp.header, &lp.blocks, idx)
                    .is_some();
            if !is_iv {
                continue;
            }
            if let Some(alloc_id) = func.resolve_origin_alloc(base) {
                if func.node(alloc_id).is_some_and(|n| n.op == OpCode::Alloc)
                    && is_alloc_readonly_outside_def_block(func, alloc_id)
                {
                    return true;
                }
            }
        }
    }
    false
}

/// Unrolls innermost constant-trip loops (`<= MAX_UNROLL_TRIP_COUNT`) whose body contains internal
/// branches and indexes a constant-initialized read-only array by the loop's induction variable,
/// enabling SRA and CSE to scalar-replace the read-only array into inline constants.
pub fn unroll_innermost_branchy_loops(func: &mut IrFunction) -> bool {
    if func.blocks().len() < 4 {
        return false;
    }
    let idom = crate::jit::opt::loops::compute_idom(func);
    let loops = crate::jit::opt::loops::find_natural_loops(func, &idom);
    for lp in &loops {
        if lp.blocks.len() < 3 {
            continue;
        }
        let has_inner =
            loops.iter().any(|o| o.header != lp.header && lp.blocks.contains(&o.header));
        if has_inner || !loop_reads_readonly_alloc_by_iv(func, lp) {
            continue;
        }
        if crate::jit::opt::loops::try_unroll_loop(func, lp, &idom) {
            return true;
        }
    }
    false
}

pub use crate::jit::opt::sra_provenance::{
    propagate_heap_shape_and_non_null_provenance,
    propagate_heap_shape_and_non_null_provenance_with_callees,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jit::ir_lower::lower_script_i32;

    #[test]
    fn test_eliminate_write_only_non_escaping_alloc_in_single_loop() {
        let mut lowered = lower_script_i32(
            "var scratch = [0, 0, 0, 0]; var acc = 0; \
             for (var i = 0; i < 4; i = i + 1) { scratch[i] = i + 1; acc = acc + i; } acc",
        )
        .expect("lower");
        crate::jit::opt::optimize_function(&mut lowered.func);
        let remaining_allocs_or_stores = lowered
            .func
            .blocks()
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter(|&&iv| {
                lowered.func.node(iv).is_some_and(|n| {
                    matches!(n.op, OpCode::Alloc | OpCode::Store | OpCode::StoreRaw)
                })
            })
            .count();
        assert_eq!(
            remaining_allocs_or_stores, 0,
            "write-only non-escaping array and all its stores in a single-loop function must be eliminated"
        );
    }

    #[test]
    fn test_unroll_readonly_array_iv_lookup_eliminates_alloc() {
        let mut lowered = lower_script_i32(
            "var weights = [10, 20, 30, 40]; var sum = 0; \
             for (var j = 0; j < 4; j = j + 1) { if (j >= 1) { sum = sum + weights[j]; } } sum",
        )
        .expect("lower");
        crate::jit::opt::optimize_function(&mut lowered.func);
        let remaining_allocs = lowered
            .func
            .blocks()
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter(|&&iv| lowered.func.node(iv).is_some_and(|n| n.op == OpCode::Alloc))
            .count();
        assert_eq!(
            remaining_allocs, 0,
            "I32 read-only array indexed by constant-trip loop IV must unroll and scalarize"
        );
    }

    #[test]
    fn test_callee_stack_alloc_and_write_only_dse() {
        let mut lowered = lower_script_i32(
            "var dead = [0, 0, 0, 0]; \
             var live = [1, 2, 3, 4]; \
             var s = 0; \
             for (var i = 0; i < 4; i = i + 1) { dead[i] = i + 1; live[i] = i * 2; } \
             for (var j = 0; j < 4; j = j + 1) { s = s + live[j]; } \
             s",
        )
        .expect("lower");
        lowered.func.set_self_callee_id(crate::jit::ir::CalleeId(42));
        assert!(lowered.func.self_callee_id().is_some());
        crate::jit::opt::optimize_function(&mut lowered.func);
        let alloc_ids: Vec<ValueId> = lowered
            .func
            .blocks()
            .iter()
            .flat_map(|b| b.insts.iter().copied())
            .filter(|&iv| lowered.func.node(iv).is_some_and(|n| n.op == OpCode::Alloc))
            .collect();
        assert_eq!(
            alloc_ids.len(),
            1,
            "write-only array `dead` in non-recursive callee must be eliminated, leaving only `live`"
        );
        assert!(
            lowered.func.is_alloc_non_escaping(alloc_ids[0]),
            "remaining `live` array in non-recursive callee must be marked non-escaping for stack allocation"
        );
    }
}
