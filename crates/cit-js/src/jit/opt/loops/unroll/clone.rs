//! Zero-trip and bounded constant-trip loop body cloning helpers.

use super::*;

pub(super) struct UnrollHeaderLayout {
    body_entry: BlockId,
    body_entry_args: Vec<ValueId>,
    exit_block: BlockId,
    exit_args: Vec<ValueId>,
    latches: Vec<BlockId>,
}

pub(super) fn check_unroll_single_exit_and_latches(
    func: &IrFunction,
    header: BlockId,
    loop_blocks: &HashSet<BlockId>,
) -> Option<UnrollHeaderLayout> {
    let (body_entry, body_entry_args, exit_block, exit_args) = match &func.block(header).term {
        Terminator::Brif { then_block, then_args, else_block, else_args, .. } => {
            if loop_blocks.contains(then_block) && !loop_blocks.contains(else_block) {
                (*then_block, then_args.clone(), *else_block, else_args.clone())
            } else if loop_blocks.contains(else_block) && !loop_blocks.contains(then_block) {
                (*else_block, else_args.clone(), *then_block, then_args.clone())
            } else {
                return None;
            }
        }
        _ => return None,
    };

    // Verify single-exit: no other block in loop_blocks exits the loop.
    for &b_id in loop_blocks {
        if b_id == header {
            continue;
        }
        let exits = match &func.block(b_id).term {
            Terminator::Jump { target, .. } => !loop_blocks.contains(target),
            Terminator::Brif { then_block, else_block, .. } => {
                !loop_blocks.contains(then_block) || !loop_blocks.contains(else_block)
            }
            Terminator::Return { .. } | Terminator::EntryBail { .. } => true,
        };
        if exits {
            return None;
        }
    }

    // Find latches (blocks with back-edges to header).
    let mut latches = Vec::new();
    for &b_id in loop_blocks {
        let has_edge = match &func.block(b_id).term {
            Terminator::Jump { target, .. } => *target == header,
            Terminator::Brif { then_block, else_block, .. } => {
                *then_block == header || *else_block == header
            }
            _ => false,
        };
        if has_edge {
            latches.push(b_id);
        }
    }
    if latches.is_empty() {
        return None;
    }

    Some(UnrollHeaderLayout { body_entry, body_entry_args, exit_block, exit_args, latches })
}

pub(super) fn unroll_zero_trip_loop(
    func: &mut IrFunction,
    header: BlockId,
    pre_header: BlockId,
    layout: &UnrollHeaderLayout,
    loop_blocks: &HashSet<BlockId>,
    header_params: &[ValueId],
    pre_header_args: &[ValueId],
) -> bool {
    let exit_block = layout.exit_block;
    let exit_args = &layout.exit_args;
    let mapped_exit_args: Vec<ValueId> = exit_args
        .iter()
        .map(|&arg| {
            if let Some(pos) = header_params.iter().position(|&p| p == arg) {
                pre_header_args[pos]
            } else {
                arg
            }
        })
        .collect();

    let pre_term = &mut func.block_mut(pre_header).term;
    match pre_term {
        Terminator::Jump { target, args } if *target == header => {
            *target = exit_block;
            *args = mapped_exit_args;
        }
        Terminator::Brif { then_block, then_args, else_block, else_args, .. } => {
            if *then_block == header {
                *then_block = exit_block;
                *then_args = mapped_exit_args;
            } else if *else_block == header {
                *else_block = exit_block;
                *else_args = mapped_exit_args;
            }
        }
        _ => return false,
    }
    // Remap uses of header parameters in exit_block and all downstream non-loop blocks
    // (skipping `pre_header` itself whose terminator was just rewritten to `mapped_exit_args`).
    for (pos, &p) in header_params.iter().enumerate() {
        let replacement = if let Some(exit_pos) = exit_args.iter().position(|&a| a == p) {
            if exit_pos < func.block(exit_block).params.len() {
                func.block(exit_block).params[exit_pos]
            } else if pos < pre_header_args.len() {
                pre_header_args[pos]
            } else {
                continue;
            }
        } else if pos < pre_header_args.len() {
            pre_header_args[pos]
        } else {
            continue;
        };
        if replacement != p {
            for bi in 0..func.blocks().len() {
                let b_id = BlockId(bi as u32);
                if b_id != pre_header && !loop_blocks.contains(&b_id) {
                    func.replace_all_uses_in_block(b_id, p, replacement);
                }
            }
        }
    }

    for &old_b in loop_blocks {
        let b = func.block_mut(old_b);
        b.insts.clear();
        b.params.clear();
        b.term = Terminator::Return { value: None };
    }
    func.retain_preheader_bounds_guards(|g| {
        g.preheader != pre_header && !loop_blocks.contains(&g.preheader)
    });
    true
}

pub(super) fn clone_inst_with_proven_flags(
    func: &mut IrFunction,
    target_block: BlockId,
    inst: ValueId,
    node: &crate::jit::ir::Node,
    val_map: &HashMap<ValueId, ValueId>,
) -> ValueId {
    let is_bounds_p = func.is_bounds_proven(inst);
    let is_type_p = func.is_type_proven(inst);
    let is_shape_p = func.is_shape_proven(inst);
    let is_recv_non_null_p = func.is_receiver_non_null_proven(inst);
    let new_inst = func.push_node(target_block, node, |v| *val_map.get(&v).unwrap_or(&v));
    if is_bounds_p
        && matches!(
            node.op,
            OpCode::Load
                | OpCode::Store
                | OpCode::LoadRaw
                | OpCode::StoreRaw
                | OpCode::GetField
                | OpCode::SetField
                | OpCode::ArrayLen
        )
    {
        func.mark_bounds_proven_iv(new_inst);
    }
    if is_type_p {
        if let Some(tok) = func.mint_slot_type_proven(new_inst, node.ty, false, false) {
            func.mark_type_proven(new_inst, tok);
        }
    }
    if is_shape_p {
        func.mark_shape_proven_iv(new_inst);
    }
    if is_recv_non_null_p {
        func.mark_receiver_non_null_proven(new_inst);
    }
    new_inst
}

pub(super) struct UnrollIterSpec<'a> {
    header: BlockId,
    body_entry: BlockId,
    body_entry_args: &'a [ValueId],
    exit_block: BlockId,
    exit_args: &'a [ValueId],
    latch_id: BlockId,
    latch_args: &'a [ValueId],
    header_params: &'a [ValueId],
    ivs: &'a [LoopInductionVariable],
    header_cond: Option<ValueId>,
    has_preheader_guards: bool,
    body_blocks_rpo: &'a [BlockId],
    iter_blocks: &'a [HashMap<BlockId, BlockId>],
    trip_count: u64,
}

pub(super) fn clone_unroll_iter_terminators(
    func: &mut IrFunction,
    spec: &UnrollIterSpec<'_>,
    k: u64,
    cur_bmap: &HashMap<BlockId, BlockId>,
    val_map: &HashMap<ValueId, ValueId>,
    cur_header_vals: &mut Vec<ValueId>,
    last_header_vals: &mut Vec<ValueId>,
) {
    for &b_id in spec.body_blocks_rpo {
        let cloned_b = cur_bmap[&b_id];
        if b_id == spec.latch_id {
            let next_header_vals: Vec<ValueId> =
                spec.latch_args.iter().map(|v| *val_map.get(v).unwrap_or(v)).collect();

            if k < spec.trip_count - 1 {
                let next_bmap = &spec.iter_blocks[(k + 1) as usize];
                let next_body_entry = next_bmap[&spec.body_entry];
                func.set_terminator(
                    cloned_b,
                    Terminator::Jump { target: next_body_entry, args: Vec::new() },
                );
                *cur_header_vals = next_header_vals;
            } else {
                *last_header_vals = next_header_vals.clone();
                // Final iteration: branch out to exit_block.
                let final_exit_args: Vec<ValueId> = spec
                    .exit_args
                    .iter()
                    .map(|v| {
                        if let Some(pos) = spec.header_params.iter().position(|&p| p == *v) {
                            if pos < next_header_vals.len() {
                                next_header_vals[pos]
                            } else {
                                *val_map.get(v).unwrap_or(v)
                            }
                        } else {
                            *val_map.get(v).unwrap_or(v)
                        }
                    })
                    .collect();

                func.set_terminator(
                    cloned_b,
                    Terminator::Jump { target: spec.exit_block, args: final_exit_args },
                );
            }
        } else {
            let term = func.block(b_id).term.clone();
            let new_term = match term {
                Terminator::Jump { target, args } => Terminator::Jump {
                    target: *cur_bmap.get(&target).unwrap_or(&target),
                    args: args.iter().map(|v| *val_map.get(v).unwrap_or(v)).collect(),
                },
                Terminator::Brif { cond, then_block, then_args, else_block, else_args } => {
                    Terminator::Brif {
                        cond: *val_map.get(&cond).unwrap_or(&cond),
                        then_block: *cur_bmap.get(&then_block).unwrap_or(&then_block),
                        then_args: then_args.iter().map(|v| *val_map.get(v).unwrap_or(v)).collect(),
                        else_block: *cur_bmap.get(&else_block).unwrap_or(&else_block),
                        else_args: else_args.iter().map(|v| *val_map.get(v).unwrap_or(v)).collect(),
                    }
                }
                Terminator::Return { value } => {
                    Terminator::Return { value: value.map(|v| *val_map.get(&v).unwrap_or(&v)) }
                }
                Terminator::EntryBail { guard } => Terminator::EntryBail { guard },
            };
            func.set_terminator(cloned_b, new_term);
        }
    }
}

pub(super) fn clone_unroll_iteration(
    func: &mut IrFunction,
    spec: &UnrollIterSpec<'_>,
    k: u64,
    cur_header_vals: &mut Vec<ValueId>,
    last_header_vals: &mut Vec<ValueId>,
) {
    let cur_bmap = &spec.iter_blocks[k as usize];
    let mut val_map: HashMap<ValueId, ValueId> = HashMap::new();

    // 1. Map header parameters to current iteration incoming values.
    for (idx, &p) in spec.header_params.iter().enumerate() {
        if idx < cur_header_vals.len() {
            val_map.insert(p, cur_header_vals[idx]);
        }
    }

    // 2. Map induction variables to immediate constants ONLY when `iv_init + k * step`
    //    does not overflow `i32` (preserving any `AddI32Ovf`/`SubI32Ovf` bail on overflow).
    for iv in spec.ivs {
        if let Some(ConstValue::I32(iv_init)) = resolve_const_value(func, iv.init_val) {
            if let Some(iter_val) = i32::try_from(k)
                .ok()
                .and_then(|ki| ki.checked_mul(iv.step))
                .and_then(|delta| iv_init.checked_add(delta))
            {
                let c_val = func.get_or_create_const_i32(iter_val);
                val_map.insert(iv.param, c_val);
            }
        }
    }

    // 3. Map body_entry parameters to their resolved values.
    let body_entry_params = func.block(spec.body_entry).params.clone();
    for (idx, &param) in body_entry_params.iter().enumerate() {
        if idx < spec.body_entry_args.len() {
            let incoming_arg = spec.body_entry_args[idx];
            let resolved = *val_map.get(&incoming_arg).unwrap_or(&incoming_arg);
            val_map.insert(param, resolved);
        }
    }

    let first_cloned_b = cur_bmap[&spec.body_entry];

    // 4. Clone any auxiliary calculations from lp.header into first_cloned_b, skipping ONLY
    //    the exact header branch condition `ValueId` (not arbitrary sibling comparisons).
    let header_insts = func.block(spec.header).insts.clone();
    for &inst in &header_insts {
        if let Some(node) = func.node(inst).cloned() {
            if node.op == OpCode::ConstI32 || node.op == OpCode::ConstF64 {
                val_map.insert(inst, inst);
            } else if Some(inst) != spec.header_cond {
                let new_inst =
                    clone_inst_with_proven_flags(func, first_cloned_b, inst, &node, &val_map);
                if spec.has_preheader_guards {
                    func.clear_bounds_proven(new_inst);
                }
                val_map.insert(inst, new_inst);
            }
        }
    }

    // 5. Add block parameters for internal non-entry blocks only.
    for &b_id in spec.body_blocks_rpo {
        let cloned_b = cur_bmap[&b_id];
        if b_id != spec.body_entry {
            let orig_params = func.block(b_id).params.clone();
            for &param in &orig_params {
                let param_ty = func.value_type(param);
                let new_param = func.add_block_param(cloned_b, param_ty);
                val_map.insert(param, new_param);
            }
        }
    }

    // 6. Clone instructions for all body blocks.
    for &b_id in spec.body_blocks_rpo {
        let cloned_b = cur_bmap[&b_id];
        let orig_insts = func.block(b_id).insts.clone();
        for &inst in &orig_insts {
            let node = func.node(inst).expect("node must exist").clone();
            let new_inst = clone_inst_with_proven_flags(func, cloned_b, inst, &node, &val_map);
            if spec.has_preheader_guards {
                func.clear_bounds_proven(new_inst);
            }
            val_map.insert(inst, new_inst);
        }
    }

    // 7. Clone terminators.
    clone_unroll_iter_terminators(
        func,
        spec,
        k,
        cur_bmap,
        &val_map,
        cur_header_vals,
        last_header_vals,
    );
}

pub(super) fn finalize_unrolled_loop(
    func: &mut IrFunction,
    pre_header: BlockId,
    spec: &UnrollIterSpec<'_>,
    loop_blocks: &HashSet<BlockId>,
    last_header_vals: &[ValueId],
) -> bool {
    let header = spec.header;
    let iter0_entry = spec.iter_blocks[0][&spec.body_entry];
    let exit_block = spec.exit_block;
    let header_params = spec.header_params;
    let exit_args = spec.exit_args;
    let pre_term = &mut func.block_mut(pre_header).term;
    match pre_term {
        Terminator::Jump { target, args } if *target == header => {
            *target = iter0_entry;
            args.clear();
        }
        Terminator::Brif { then_block, then_args, else_block, else_args, .. } => {
            if *then_block == header {
                *then_block = iter0_entry;
                then_args.clear();
            } else if *else_block == header {
                *else_block = iter0_entry;
                else_args.clear();
            }
        }
        _ => return false,
    }

    // Remap uses of header parameters in exit_block and all downstream non-loop blocks.
    for (pos, &p) in header_params.iter().enumerate() {
        let replacement = if let Some(exit_pos) = exit_args.iter().position(|&a| a == p) {
            if exit_pos < func.block(exit_block).params.len() {
                func.block(exit_block).params[exit_pos]
            } else if pos < last_header_vals.len() {
                last_header_vals[pos]
            } else {
                continue;
            }
        } else if pos < last_header_vals.len() {
            last_header_vals[pos]
        } else {
            continue;
        };
        if replacement != p {
            for bi in 0..func.blocks().len() {
                let b_id = BlockId(bi as u32);
                if !loop_blocks.contains(&b_id) {
                    func.replace_all_uses_in_block(b_id, p, replacement);
                }
            }
        }
    }

    // Clear old loop blocks so dead instructions/parameters never leak into other passes.
    for &old_b in loop_blocks {
        let b = func.block_mut(old_b);
        b.insts.clear();
        b.params.clear();
        b.term = Terminator::Return { value: None };
    }
    func.retain_preheader_bounds_guards(|g| {
        g.preheader != pre_header && !loop_blocks.contains(&g.preheader)
    });

    true
}

pub(super) fn check_unroll_budget_with_caps(
    func: &IrFunction,
    header: BlockId,
    body_entry: BlockId,
    loop_blocks: &HashSet<BlockId>,
    trip_count: u64,
    (max_loop_insts, max_total_insts): (usize, usize),
) -> bool {
    let mut body_blocks: HashSet<BlockId> = loop_blocks.clone();
    body_blocks.remove(&header);
    let body_acyclic = is_body_acyclic(func, body_entry, &body_blocks);
    let total_inst_count: usize =
        loop_blocks.iter().map(|&b_id| func.block(b_id).insts.len()).sum();
    if !body_acyclic && (trip_count > 8 || total_inst_count > max_loop_insts) {
        return false;
    }
    if trip_count > u64::from(MAX_UNROLL_TRIP_COUNT) || total_inst_count > max_loop_insts {
        return false;
    }
    (trip_count as usize).saturating_mul(total_inst_count) <= max_total_insts
}

pub(super) fn resolve_or_unify_loop_latch(
    func: &mut IrFunction,
    header: BlockId,
    loop_blocks: &mut HashSet<BlockId>,
    latches: &[BlockId],
) -> Option<(BlockId, Vec<ValueId>)> {
    if latches.len() == 1
        && matches!(&func.block(latches[0]).term, Terminator::Jump { target, .. } if *target == header)
    {
        let l_id = latches[0];
        let args = match &func.block(l_id).term {
            Terminator::Jump { target, args } if *target == header => args.clone(),
            _ => return None,
        };
        Some((l_id, args))
    } else {
        let unified_latch = unify_loop_latches(func, header, loop_blocks, latches);
        let args = func.block(unified_latch).params.clone();
        Some((unified_latch, args))
    }
}

pub(super) fn compute_unroll_body_rpo(
    func: &IrFunction,
    header: BlockId,
    body_entry: BlockId,
    loop_blocks: &HashSet<BlockId>,
) -> Option<Vec<BlockId>> {
    let mut body_blocks: HashSet<BlockId> = loop_blocks.clone();
    body_blocks.remove(&header);
    let body_entry_has_internal_preds =
        body_blocks.iter().any(|&b_id| match &func.block(b_id).term {
            Terminator::Jump { target, .. } => *target == body_entry,
            Terminator::Brif { then_block, else_block, .. } => {
                *then_block == body_entry || *else_block == body_entry
            }
            _ => false,
        });
    if body_entry_has_internal_preds {
        return None;
    }

    let body_blocks_rpo = compute_body_rpo(func, body_entry, &body_blocks);
    (body_blocks_rpo.len() == body_blocks.len()).then_some(body_blocks_rpo)
}

pub(super) fn find_const_trip_biv(
    func: &IrFunction,
    header: BlockId,
    pre_header: BlockId,
    loop_blocks: &HashSet<BlockId>,
) -> Option<(Vec<LoopInductionVariable>, LoopInductionVariable, u64)> {
    let ivs = analyze_loop_induction_variables(func, header, pre_header, loop_blocks);
    let (biv, init_i32, limit_i32) = ivs.iter().find_map(|iv| {
        if iv.scale == 1 && iv.offset == 0 {
            if let (Some(ConstValue::I32(init_i32)), Some(ConstValue::I32(limit_i32))) =
                (resolve_const_value(func, iv.init_val), resolve_const_value(func, iv.limit_val))
            {
                return Some((iv.clone(), init_i32, limit_i32));
            }
        }
        None
    })?;
    let trip_count = compute_trip_count(init_i32, biv.step, limit_i32, biv.cmp_op)?;
    Some((ivs, biv, u64::from(trip_count)))
}

pub(super) fn allocate_unroll_iter_blocks(
    func: &mut IrFunction,
    trip_count: u64,
    body_blocks_rpo: &[BlockId],
) -> Vec<HashMap<BlockId, BlockId>> {
    let mut iter_blocks: Vec<HashMap<BlockId, BlockId>> = Vec::with_capacity(trip_count as usize);
    for _ in 0..trip_count {
        let mut bmap = HashMap::new();
        for &b_id in body_blocks_rpo {
            bmap.insert(b_id, func.add_block());
        }
        iter_blocks.push(bmap);
    }
    iter_blocks
}

fn header_insts_escape_loop(
    func: &IrFunction,
    header: BlockId,
    loop_blocks: &HashSet<BlockId>,
    exit_args: &[ValueId],
) -> bool {
    let header_inst_set: HashSet<ValueId> = func.block(header).insts.iter().copied().collect();
    if header_inst_set.is_empty() {
        return false;
    }
    exit_args.iter().any(|v| header_inst_set.contains(v))
        || (0..func.blocks().len()).any(|bi| {
            let b_id = BlockId(bi as u32);
            if loop_blocks.contains(&b_id) {
                return false;
            }
            let b = func.block(b_id);
            b.insts.iter().any(|&iv| {
                func.node(iv)
                    .is_some_and(|n| n.operands().iter().any(|op| header_inst_set.contains(op)))
            }) || match &b.term {
                Terminator::Jump { args, .. } => args.iter().any(|a| header_inst_set.contains(a)),
                Terminator::Brif { cond, then_args, else_args, .. } => {
                    header_inst_set.contains(cond)
                        || then_args.iter().any(|a| header_inst_set.contains(a))
                        || else_args.iter().any(|a| header_inst_set.contains(a))
                }
                Terminator::Return { value } => value.is_some_and(|v| header_inst_set.contains(&v)),
                Terminator::EntryBail { .. } => false,
            }
        })
}

pub(super) fn try_unroll_loop_with_caps(
    func: &mut IrFunction,
    lp: &NaturalLoop,
    caps: (usize, usize),
) -> bool {
    let mut loop_blocks: HashSet<BlockId> = lp.blocks.clone();
    let Some(pre_header) = unique_out_of_loop_pred(func, lp.header, &loop_blocks) else {
        return false;
    };
    if loop_blocks.len() <= 1 {
        return false;
    }
    let Some(layout) = check_unroll_single_exit_and_latches(func, lp.header, &loop_blocks) else {
        return false;
    };

    // Analyze induction variables.
    let Some((ivs, biv, trip_count)) =
        find_const_trip_biv(func, lp.header, pre_header, &loop_blocks)
    else {
        return false;
    };

    // Check budget, preheader args, header-inst external escape, and body RPO BEFORE mutating
    // the CFG via `resolve_or_unify_loop_latch`.
    if !check_unroll_budget_with_caps(
        func,
        lp.header,
        layout.body_entry,
        &loop_blocks,
        trip_count,
        caps,
    ) {
        return false;
    }

    // Gather pre-header args to header.
    let Some(pre_header_args) =
        preheader_args_to_header(func, pre_header, lp.header).map(<[ValueId]>::to_vec)
    else {
        return false;
    };

    let header_params = func.block(lp.header).params.clone();
    if header_params.len() != pre_header_args.len() {
        return false;
    }

    // Reject unrolling if any non-param instruction in `lp.header` is used outside `loop_blocks`
    // (or in `exit_args`), since clearing `lp.header` would leave a dangling SSA reference.
    if header_insts_escape_loop(func, lp.header, &loop_blocks, &layout.exit_args) {
        return false;
    }
    if trip_count == 0 {
        return unroll_zero_trip_loop(
            func,
            lp.header,
            pre_header,
            &layout,
            &loop_blocks,
            &header_params,
            &pre_header_args,
        );
    }

    if compute_unroll_body_rpo(func, lp.header, layout.body_entry, &loop_blocks).is_none() {
        return false;
    }

    let Some((latch_id, latch_args)) =
        resolve_or_unify_loop_latch(func, lp.header, &mut loop_blocks, &layout.latches)
    else {
        return false;
    };
    let Some(body_blocks_rpo) =
        compute_unroll_body_rpo(func, lp.header, layout.body_entry, &loop_blocks)
    else {
        return false;
    };
    let _ = biv;
    let header_cond = match &func.block(lp.header).term {
        Terminator::Brif { cond, .. } => Some(*cond),
        _ => None,
    };
    let has_preheader_guards = func
        .preheader_bounds_guards()
        .iter()
        .any(|g| g.preheader == pre_header || loop_blocks.contains(&g.preheader));

    let iter_blocks = allocate_unroll_iter_blocks(func, trip_count, &body_blocks_rpo);
    let mut cur_header_vals = pre_header_args;
    let mut last_header_vals = Vec::new();
    let spec = UnrollIterSpec {
        header: lp.header,
        body_entry: layout.body_entry,
        body_entry_args: &layout.body_entry_args,
        exit_block: layout.exit_block,
        exit_args: &layout.exit_args,
        latch_id,
        latch_args: &latch_args,
        header_params: &header_params,
        ivs: &ivs,
        header_cond,
        has_preheader_guards,
        body_blocks_rpo: &body_blocks_rpo,
        iter_blocks: &iter_blocks,
        trip_count,
    };
    for k in 0..trip_count {
        clone_unroll_iteration(func, &spec, k, &mut cur_header_vals, &mut last_header_vals);
    }

    finalize_unrolled_loop(func, pre_header, &spec, &loop_blocks, &last_header_vals)
}

/// Attempts to fully unroll a constant-trip count natural loop.
///
/// Returns `true` if the loop was unrolled.
#[must_use]
pub fn try_unroll_loop(
    func: &mut IrFunction,
    lp: &NaturalLoop,
    _idom: &FxHashMap<BlockId, BlockId>,
) -> bool {
    try_unroll_loop_with_caps(func, lp, (96, MAX_UNROLL_TOTAL_INSTS))
}

pub(super) fn run_loop_unroll_impl(func: &mut IrFunction, inner_only: bool) -> bool {
    if func.blocks().len() < 2 {
        return false;
    }
    let mut total_changed = false;
    for _ in 0..32 {
        let idom = compute_idom(func);
        let mut loops = find_natural_loops(func, &idom);
        if loops.is_empty() {
            break;
        }
        loops.sort_by_key(|lp| lp.blocks.len());
        let mut pass_changed = false;
        for lp in &loops {
            if inner_only {
                let is_strict_inner = loops
                    .iter()
                    .any(|outer| outer.header != lp.header && outer.blocks.contains(&lp.header));
                let has_inner = loops
                    .iter()
                    .any(|child| child.header != lp.header && lp.blocks.contains(&child.header));
                let loop_insts: usize = lp.blocks.iter().map(|&b| func.block(b).insts.len()).sum();
                if !is_strict_inner || has_inner || lp.blocks.len() > 2 || loop_insts > 20 {
                    continue;
                }
            }
            if try_unroll_loop(func, lp, &idom) {
                pass_changed = true;
                total_changed = true;
                break;
            }
        }
        if !pass_changed {
            break;
        }
    }
    total_changed
}

/// Unrolls constant-trip count loops (`trip_count <= MAX_UNROLL_TRIP_COUNT`, innermost-first) in `func`.
pub fn run_loop_unroll(func: &mut IrFunction) -> bool {
    run_loop_unroll_impl(func, false)
}

/// Unrolls strictly nested inner constant-trip loops (`trip_count <= MAX_UNROLL_TRIP_COUNT`, innermost-first).
pub fn run_inner_loop_unroll(func: &mut IrFunction) -> bool {
    run_loop_unroll_impl(func, true)
}
