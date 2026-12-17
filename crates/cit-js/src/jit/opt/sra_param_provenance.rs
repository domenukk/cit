//! Closed-world inter-procedural `(CalleeId, param_idx)` non-null, shape, array-length,
//! and homogeneous array-element type provenance propagation (`sra_param_provenance`).

use crate::jit::ir::{
    CalleeId, CalleeRef, ConstValue, IrFunction, IrType, OpCode, ShapeId, Terminator, ValueId,
};
use crate::jit::ir_lower::LoweredScript;
use crate::jit::opt::sra::find_alloc_aliases;
use std::collections::{HashMap, HashSet};

fn func_is_closed_world_calls(
    func: &IrFunction,
    known_callees: &HashMap<CalleeId, IrFunction>,
) -> bool {
    func.blocks().iter().all(|b| {
        b.insts.iter().all(|&iv| match func.node(iv).map(|n| n.op) {
            Some(OpCode::CallIndirect) => false,
            Some(OpCode::CallDirect) => matches!(
                func.callee_ref(iv),
                Some(CalleeRef::Direct { callee_id, .. }) if known_callees.contains_key(callee_id)
            ),
            _ => true,
        })
    })
}

fn is_plain_obj_shape(sid: ShapeId) -> bool {
    sid != ShapeId::ARRAY
        && crate::value::TypedArrayKind::from_shape_id(sid.as_u32()).is_none()
        && sid.as_u32() != crate::value::CONTEXT_SHAPE_ID
}

fn collect_init_slot_masks_in_func(func: &IrFunction, masks: &mut HashMap<ShapeId, u64>) {
    for b in func.blocks() {
        for &iv in &b.insts {
            let Some(node) = func.node(iv) else { continue };
            let ops = node.operands();
            if node.op != OpCode::Alloc || ops.is_empty() {
                continue;
            }
            let Some(sid) = func.alloc_shape_id(iv).filter(|&s| is_plain_obj_shape(s)) else {
                continue;
            };
            let mask = match func.const_value(ops[0]) {
                Some(ConstValue::I32(c)) if (0..=64).contains(&c) => {
                    super::sra_provenance::collect_plain_alloc_store_mask(func, &b.insts, iv, c)
                }
                _ => 0,
            };
            masks.entry(sid).and_modify(|cur| *cur &= mask).or_insert(mask);
        }
    }
}

fn compute_func_non_null_vals(
    func: &IrFunction,
    self_cid: Option<CalleeId>,
    param_non_null: &HashMap<(CalleeId, usize), bool>,
    non_null_fields: &HashSet<(ShapeId, u32)>,
) -> HashSet<ValueId> {
    let mut nn: HashSet<ValueId> = HashSet::new();
    if let Some(cid) = self_cid {
        for (idx, &p) in func.block(func.entry()).params.iter().enumerate() {
            if param_non_null.get(&(cid, idx)) == Some(&true) {
                nn.insert(p);
            }
        }
    }
    for _pass in 0..4 {
        let prev = nn.len();
        for (bi, blk) in func.blocks().iter().enumerate() {
            if bi != func.entry().0 as usize {
                for (p_idx, &p) in blk.params.iter().enumerate() {
                    if !matches!(func.value_type(p), IrType::Val | IrType::Ptr(_)) {
                        continue;
                    }
                    let edges = crate::jit::opt::sra_phi::collect_incoming_phi_edges(
                        func,
                        crate::jit::ir::BlockId(bi as u32),
                        p_idx,
                    );
                    if !edges.is_empty() && edges.iter().all(|&(_, _, a)| a == p || nn.contains(&a))
                    {
                        nn.insert(p);
                    }
                }
            }
            for &iv in &blk.insts {
                let Some(node) = func.node(iv) else { continue };
                let ops = node.operands();
                match node.op {
                    OpCode::Alloc | OpCode::CreateContext => {
                        nn.insert(iv);
                    }
                    OpCode::GetField
                        if ops.len() == 1 && matches!(node.ty, IrType::Val | IrType::Ptr(_)) =>
                    {
                        if !nn.contains(&ops[0]) {
                            continue;
                        }
                        if let Some(meta) = func.field_meta(iv) {
                            let all_ok = meta.all_targets(|shape_id, slot_idx| {
                                non_null_fields.contains(&(shape_id, slot_idx))
                            });
                            if all_ok {
                                nn.insert(iv);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if nn.len() == prev {
            break;
        }
    }
    nn
}

fn check_func_field_writes_non_null(
    func: &IrFunction,
    nn: &HashSet<ValueId>,
    bad_fields: &mut HashSet<(ShapeId, u32)>,
) -> bool {
    for b in func.blocks() {
        for &iv in &b.insts {
            let Some(node) = func.node(iv) else { continue };
            if matches!(
                node.op,
                OpCode::DeleteProp | OpCode::CopyObjectProps | OpCode::CallIndirect
            ) {
                return false;
            }
            let ops = node.operands();
            if node.op == OpCode::Store && ops.len() >= 3 {
                let base = func.resolve_origin_alloc(ops[0]).unwrap_or(ops[0]);
                match func.alloc_shape_id(base) {
                    Some(sid) if is_plain_obj_shape(sid) => {
                        if let Some(ConstValue::I32(s)) = func.const_value(ops[1]) {
                            if (0..64).contains(&s) {
                                if matches!(node.ty, IrType::Val | IrType::Ptr(_))
                                    && !nn.contains(&ops[2])
                                {
                                    bad_fields.insert((sid, s as u32));
                                }
                                continue;
                            }
                        }
                        for k in 0..64u32 {
                            bad_fields.insert((sid, k));
                        }
                    }
                    None => return false,
                    Some(_) => {}
                }
            } else if node.op == OpCode::SetField
                && ops.len() == 2
                && matches!(node.ty, IrType::Val | IrType::Ptr(_))
                && !nn.contains(&ops[1])
            {
                let Some(meta) = func.field_meta(iv) else { return false };
                meta.for_each_target(|shape_id, slot_idx| {
                    bad_fields.insert((shape_id, slot_idx));
                });
            }
        }
    }
    true
}

fn prune_non_null_fields(
    lowered: &LoweredScript,
    main_nn: &HashSet<ValueId>,
    callee_nns: &HashMap<CalleeId, HashSet<ValueId>>,
    non_null_fields: &mut HashSet<(ShapeId, u32)>,
) -> bool {
    let mut bad_fields = HashSet::new();
    let mut fields_sound =
        check_func_field_writes_non_null(&lowered.func, main_nn, &mut bad_fields);
    for (&cid, cf) in &lowered.callees {
        fields_sound &= check_func_field_writes_non_null(cf, &callee_nns[&cid], &mut bad_fields);
    }
    if !fields_sound {
        let had_any = !non_null_fields.is_empty();
        non_null_fields.clear();
        return had_any;
    }
    let mut changed = false;
    for bf in bad_fields {
        changed |= non_null_fields.remove(&bf);
    }
    changed
}

fn propagate_closed_world_non_null_params(lowered: &mut LoweredScript) {
    let mut init_masks: HashMap<ShapeId, u64> = HashMap::new();
    collect_init_slot_masks_in_func(&lowered.func, &mut init_masks);
    for cf in lowered.callees.values() {
        collect_init_slot_masks_in_func(cf, &mut init_masks);
    }
    let mut non_null_fields: HashSet<(ShapeId, u32)> = HashSet::new();
    for (&sid, &mask) in &init_masks {
        for slot in 0..64u32 {
            if (mask & (1u64 << slot)) != 0 {
                non_null_fields.insert((sid, slot));
            }
        }
    }
    let mut param_non_null: HashMap<(CalleeId, usize), bool> = HashMap::new();
    let mut has_ext_seed: HashSet<(CalleeId, usize)> = HashSet::new();
    for (&cid, cf) in &lowered.callees {
        for (idx, &p) in cf.block(cf.entry()).params.iter().enumerate() {
            if matches!(cf.value_type(p), IrType::Val | IrType::Ptr(_)) {
                param_non_null.insert((cid, idx), true);
            }
        }
    }
    let mut converged = false;
    for _iter in 0..16 {
        let mut changed = false;
        let main_nn =
            compute_func_non_null_vals(&lowered.func, None, &param_non_null, &non_null_fields);
        let mut callee_nns: HashMap<CalleeId, HashSet<ValueId>> = HashMap::new();
        for (&cid, cf) in &lowered.callees {
            callee_nns.insert(
                cid,
                compute_func_non_null_vals(cf, Some(cid), &param_non_null, &non_null_fields),
            );
        }
        changed |= prune_non_null_fields(lowered, &main_nn, &callee_nns, &mut non_null_fields);
        has_ext_seed.clear();
        let mut check_calls =
            |caller_cid: Option<CalleeId>, f: &IrFunction, nn: &HashSet<ValueId>| {
                for b in f.blocks() {
                    for &iv in &b.insts {
                        let Some(CalleeRef::Direct { callee_id, .. }) = f.callee_ref(iv) else {
                            continue;
                        };
                        let Some(node) = f.node(iv) else { continue };
                        for (idx, &arg) in node.operands().iter().enumerate() {
                            let Some(cur) = param_non_null.get_mut(&(*callee_id, idx)) else {
                                continue;
                            };
                            let is_self_passthrough = caller_cid == Some(*callee_id)
                                && f.block(f.entry()).params.get(idx) == Some(&arg);
                            if !is_self_passthrough {
                                has_ext_seed.insert((*callee_id, idx));
                            }
                            if *cur && !nn.contains(&arg) {
                                *cur = false;
                                changed = true;
                            }
                        }
                    }
                }
            };
        check_calls(None, &lowered.func, &main_nn);
        for (&cid, cf) in &lowered.callees {
            check_calls(Some(cid), cf, &callee_nns[&cid]);
        }
        if !changed {
            converged = true;
            break;
        }
    }
    if !converged {
        return;
    }
    for (&(cid, idx), &ok) in &param_non_null {
        if ok && has_ext_seed.contains(&(cid, idx)) {
            if let Some(cf) = lowered.callees.get_mut(&cid) {
                if let Some(&p) = cf.block(cf.entry()).params.get(idx) {
                    let tok = cf.mint_non_nullish_from_provenance(p);
                    cf.mark_value_non_null_proven(p, tok);
                }
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct ArrayAllocFact {
    origin_in_main: Option<ValueId>,
    shape_id: ShapeId,
    const_len: Option<u32>,
}

fn is_main_array_homogeneously_typed_across_callees(
    main_func: &IrFunction,
    alloc_id: ValueId,
    count: u32,
    callees: &HashMap<CalleeId, IrFunction>,
) -> Option<IrType> {
    if !(1..=64).contains(&count) {
        return None;
    }
    let def_blk = main_func.blocks().iter().find(|b| b.insts().contains(&alloc_id))?;
    let target_mask = if count == 64 { !0u64 } else { (1u64 << count) - 1 };
    let mut init_mask = 0u64;
    let mut common_ty: Option<IrType> = None;
    let mut seen_alloc = false;
    for &iv in def_blk.insts() {
        if iv == alloc_id {
            seen_alloc = true;
            continue;
        }
        if !seen_alloc {
            continue;
        }
        let Some(n) = main_func.node(iv) else { continue };
        let ops = n.operands();
        if n.op == OpCode::Store
            && ops.len() >= 3
            && ops[0] == alloc_id
            && ops[1] != alloc_id
            && ops[2] != alloc_id
        {
            if matches!(n.ty, IrType::Val | IrType::Ptr(_)) {
                return None;
            }
            match common_ty {
                None => common_ty = Some(n.ty),
                Some(prev) if prev == n.ty => {}
                _ => return None,
            }
            if let Some(ConstValue::I32(idx)) = main_func.const_value(ops[1]) {
                if idx >= 0 && (idx as u32) < count {
                    init_mask |= 1u64 << idx;
                }
            }
        } else if ops.contains(&alloc_id) {
            break;
        }
    }
    let elem_ty = (init_mask == target_mask).then_some(common_ty)??;
    let main_aliases = crate::jit::opt::find_may_aliases(main_func, alloc_id);
    for b in main_func.blocks() {
        if matches!(&b.term, Terminator::Return { value: Some(v) } if main_aliases.contains(v)) {
            return None;
        }
        for &iv in &b.insts {
            if main_aliases.contains(&iv) {
                continue;
            }
            let Some(n) = main_func.node(iv) else { continue };
            let ops = n.operands();
            if !ops.iter().any(|o| main_aliases.contains(o)) {
                continue;
            }
            match n.op {
                OpCode::Load
                | OpCode::ArrayLen
                | OpCode::IsNull
                | OpCode::IsUndefined
                | OpCode::IsNullOrUndefined => {
                    if ops.first().is_none_or(|b0| !main_aliases.contains(b0)) {
                        return None;
                    }
                }
                OpCode::Store => {
                    if ops.len() < 3
                        || !main_aliases.contains(&ops[0])
                        || main_aliases.contains(&ops[2])
                        || n.ty != elem_ty
                    {
                        return None;
                    }
                }
                OpCode::CallDirect => {
                    let Some(CalleeRef::Direct { callee_id, .. }) = main_func.callee_ref(iv) else {
                        return None;
                    };
                    let cf = callees.get(callee_id)?;
                    for (p_idx, &arg) in ops.iter().enumerate() {
                        if !main_aliases.contains(&arg) {
                            continue;
                        }
                        let &p = cf.block(cf.entry()).params.get(p_idx)?;
                        if !callee_keeps_array_param_homogeneous(cf, *callee_id, p_idx, p, elem_ty)
                        {
                            return None;
                        }
                    }
                }
                _ => return None,
            }
        }
    }
    Some(elem_ty)
}

fn callee_keeps_array_param_homogeneous(
    cf: &IrFunction,
    cid: CalleeId,
    p_idx: usize,
    param: ValueId,
    elem_ty: IrType,
) -> bool {
    let aliases = crate::jit::opt::find_may_aliases(cf, param);
    for b in cf.blocks() {
        if matches!(&b.term, Terminator::Return { value: Some(v) } if aliases.contains(v)) {
            return false;
        }
        for &iv in &b.insts {
            if let Some(n) = cf.node(iv) {
                if matches!(
                    n.op,
                    OpCode::CallIndirect
                        | OpCode::DeleteProp
                        | OpCode::CopyObjectProps
                        | OpCode::SliceArray
                ) {
                    return false;
                }
            }
            if aliases.contains(&iv) {
                continue;
            }
            let Some(n) = cf.node(iv) else { continue };
            let ops = n.operands();
            if !ops.iter().any(|o| aliases.contains(o)) {
                continue;
            }
            let ok = match n.op {
                OpCode::Load
                | OpCode::ArrayLen
                | OpCode::IsNull
                | OpCode::IsUndefined
                | OpCode::IsNullOrUndefined => ops.first().is_some_and(|b0| aliases.contains(b0)),
                OpCode::Store => {
                    ops.len() >= 3
                        && aliases.contains(&ops[0])
                        && !aliases.contains(&ops[2])
                        && n.ty == elem_ty
                }
                OpCode::CallDirect => {
                    matches!(cf.callee_ref(iv), Some(CalleeRef::Direct { callee_id, .. }) if *callee_id == cid)
                        && ops.iter().enumerate().all(|(i, a)| !aliases.contains(a) || i == p_idx)
                }
                _ => false,
            };
            if !ok {
                return false;
            }
        }
    }
    true
}

fn apply_callee_param_array_or_shape_fact(
    cf: &mut IrFunction,
    param_idx: usize,
    fact: ArrayAllocFact,
    homog_elem_ty: Option<IrType>,
) {
    let Some(&param) = cf.block(cf.entry()).params.get(param_idx) else {
        return;
    };
    let aliases = find_alloc_aliases(cf, param);
    let non_null = cf.is_value_non_null_proven(param);
    let const_len_iv = fact.const_len.map(|c| cf.get_or_create_const_i32(c as i32));
    let num_blocks = cf.blocks().len();
    for bi in 0..num_blocks {
        let b_id = crate::jit::ir::BlockId(bi as u32);
        let insts = cf.block(b_id).insts.clone();
        for iv in insts {
            let Some(node) = cf.node(iv).cloned() else { continue };
            let ops = node.operands();
            if ops.is_empty() || !aliases.contains(&ops[0]) {
                continue;
            }
            if fact.shape_id == ShapeId::ARRAY {
                match node.op {
                    OpCode::ArrayLen if ops.len() == 1 => {
                        if non_null {
                            if let Some(c_iv) = const_len_iv {
                                cf.replace_all_uses(iv, c_iv);
                                cf.remove_inst(b_id, iv);
                            } else {
                                cf.mark_shape_proven_iv(iv);
                                cf.mark_receiver_non_null_proven(iv);
                            }
                        }
                    }
                    OpCode::Load | OpCode::Store if non_null => {
                        cf.mark_shape_proven_iv(iv);
                        cf.mark_receiver_non_null_proven(iv);
                        if let Some(c_iv) = const_len_iv {
                            cf.set_mem_bounds_len(iv, c_iv);
                        }
                        if node.op == OpCode::Load && Some(node.ty) == homog_elem_ty {
                            if let Some(tok) = cf.mint_slot_type_proven(iv, node.ty, false, false) {
                                cf.mark_type_proven(iv, tok);
                            }
                        }
                    }
                    _ => {}
                }
            } else if is_plain_obj_shape(fact.shape_id)
                && matches!(node.op, OpCode::GetField | OpCode::SetField)
                && non_null
            {
                if let Some((shape_id, _)) = cf.field_meta(iv).and_then(|m| m.as_mono()) {
                    if shape_id == fact.shape_id {
                        cf.mark_shape_proven_iv(iv);
                        cf.mark_receiver_non_null_proven(iv);
                    }
                }
            }
        }
    }
}

pub(crate) fn mark_main_homogeneous_array_loads(
    main_func: &mut IrFunction,
    callees: &HashMap<CalleeId, IrFunction>,
) -> bool {
    let mut cands: Vec<(ValueId, u32)> = Vec::new();
    for b in main_func.blocks() {
        for &iv in &b.insts {
            let Some(n) = main_func.node(iv) else { continue };
            if n.op == OpCode::Alloc
                && !n.operands().is_empty()
                && main_func.alloc_shape_id(iv) == Some(ShapeId::ARRAY)
            {
                if let Some(ConstValue::I32(c)) = main_func.const_value(n.operands()[0]) {
                    if (1..=64).contains(&c) {
                        cands.push((iv, c as u32));
                    }
                }
            }
        }
    }
    let mut changed = false;
    for (orig, len) in cands {
        let Some(elem_ty) =
            is_main_array_homogeneously_typed_across_callees(main_func, orig, len, callees)
        else {
            continue;
        };
        let aliases = find_alloc_aliases(main_func, orig);
        let loads: Vec<ValueId> = main_func
            .blocks()
            .iter()
            .flat_map(|b| b.insts.iter().copied())
            .filter(|&iv| {
                !main_func.is_type_proven(iv)
                    && main_func.node(iv).is_some_and(|n| {
                        n.op == OpCode::Load
                            && n.ty == elem_ty
                            && n.operands().first().is_some_and(|b0| aliases.contains(b0))
                    })
            })
            .collect();
        for iv in loads {
            if let Some(tok) = main_func.mint_slot_type_proven(iv, elem_ty, false, false) {
                main_func.mark_type_proven(iv, tok);
                changed = true;
            }
        }
    }
    changed
}

/// Propagates closed-world `(CalleeId, param_idx)` non-null, shape, constant-array-length,
/// and homogeneous element-type provenance across `lowered.func` and `lowered.callees`.
pub fn propagate_whole_script_param_provenance(lowered: &mut LoweredScript) {
    if lowered.func.has_heap_entry_params()
        || lowered.callees.is_empty()
        || !func_is_closed_world_calls(&lowered.func, &lowered.callees)
        || !lowered.callees.values().all(|cf| func_is_closed_world_calls(cf, &lowered.callees))
    {
        return;
    }

    propagate_closed_world_non_null_params(lowered);

    let mut param_facts: HashMap<(CalleeId, usize), Option<ArrayAllocFact>> = HashMap::new();
    let mut seeded: HashSet<(CalleeId, usize)> = HashSet::new();
    let mut inspect_calls = |caller_cid: Option<CalleeId>, f: &IrFunction| {
        for b in f.blocks() {
            for &iv in &b.insts {
                let Some(CalleeRef::Direct { callee_id, .. }) = f.callee_ref(iv) else {
                    continue;
                };
                let Some(node) = f.node(iv) else { continue };
                for (idx, &arg) in node.operands().iter().enumerate() {
                    if caller_cid == Some(*callee_id)
                        && f.block(f.entry()).params.get(idx) == Some(&arg)
                    {
                        continue;
                    }
                    seeded.insert((*callee_id, idx));
                    let arg_fact = f.resolve_origin_alloc(arg).and_then(|orig| {
                        let an = f.node(orig)?;
                        if an.op != OpCode::Alloc || an.operands().is_empty() {
                            return None;
                        }
                        let sid = f.alloc_shape_id(orig)?;
                        let const_len = (sid == ShapeId::ARRAY)
                            .then(|| match f.const_value(an.operands()[0]) {
                                Some(ConstValue::I32(c)) if c >= 0 => Some(c as u32),
                                _ => None,
                            })
                            .flatten();
                        Some(ArrayAllocFact {
                            origin_in_main: caller_cid.is_none().then_some(orig),
                            shape_id: sid,
                            const_len,
                        })
                    });
                    param_facts
                        .entry((*callee_id, idx))
                        .and_modify(|cur| match (*cur, arg_fact) {
                            (Some(prev), Some(next)) if prev.shape_id == next.shape_id => {
                                *cur = Some(ArrayAllocFact {
                                    origin_in_main: if prev.origin_in_main == next.origin_in_main {
                                        prev.origin_in_main
                                    } else {
                                        None
                                    },
                                    shape_id: prev.shape_id,
                                    const_len: if prev.const_len == next.const_len {
                                        prev.const_len
                                    } else {
                                        None
                                    },
                                });
                            }
                            _ => *cur = None,
                        })
                        .or_insert(arg_fact);
                }
            }
        }
    };
    inspect_calls(None, &lowered.func);
    for (&cid, cf) in &lowered.callees {
        inspect_calls(Some(cid), cf);
    }

    let resolved: Vec<(CalleeId, usize, ArrayAllocFact, Option<IrType>)> = param_facts
        .into_iter()
        .filter_map(|((cid, idx), fact_opt)| {
            if !seeded.contains(&(cid, idx)) {
                return None;
            }
            let fact = fact_opt?;
            let homog = match (fact.origin_in_main, fact.const_len) {
                (Some(orig), Some(len)) if fact.shape_id == ShapeId::ARRAY => {
                    is_main_array_homogeneously_typed_across_callees(
                        &lowered.func,
                        orig,
                        len,
                        &lowered.callees,
                    )
                }
                _ => None,
            };
            Some((cid, idx, fact, homog))
        })
        .collect();

    for (cid, idx, fact, homog) in resolved {
        if let Some(cf) = lowered.callees.get_mut(&cid) {
            apply_callee_param_array_or_shape_fact(cf, idx, fact, homog);
        }
    }
    mark_main_homogeneous_array_loads(&mut lowered.func, &lowered.callees);
}
