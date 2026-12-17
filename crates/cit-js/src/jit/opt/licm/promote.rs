use super::*;

struct LoadPromotionCandidate {
    base: ValueId,
    inv_idx: ValueId,
    elem_ty: IrType,
    raw_kind: Option<crate::value::TypedArrayKind>,
}

fn idx_values_match(func: &IrFunction, idx1: ValueId, idx2: ValueId) -> bool {
    if idx1 == idx2 {
        return true;
    }
    match (func.const_value(idx1), func.const_value(idx2)) {
        (Some(c1), Some(c2)) => c1 == c2,
        _ => false,
    }
}

fn collect_load_promotion_candidates(
    func: &IrFunction,
    pre_header: BlockId,
    loop_blocks: &HashSet<BlockId>,
    idom: &FxHashMap<BlockId, BlockId>,
) -> Vec<LoadPromotionCandidate> {
    let mut def_blocks = HashMap::new();
    for (bi, block) in func.blocks().iter().enumerate() {
        let b_id = BlockId(bi as u32);
        for &param in &block.params {
            def_blocks.insert(param, b_id);
        }
        for &inst in block.insts() {
            def_blocks.insert(inst, b_id);
        }
    }

    let dominates_pre_header = |val: ValueId| -> bool {
        if func.const_value(val).is_some() {
            return true;
        }
        if let Some(&def_b) = def_blocks.get(&val) {
            def_b == pre_header || dominates(def_b, pre_header, idom)
        } else {
            false
        }
    };

    let mut load_candidates: Vec<LoadPromotionCandidate> = Vec::new();
    for &b_id in loop_blocks {
        for &inst in func.block(b_id).insts() {
            let Some(node) = func.node(inst) else {
                continue;
            };
            let is_load = node.op == OpCode::Load;
            let is_load_raw = node.op == OpCode::LoadRaw;
            if !is_load && !is_load_raw {
                continue;
            }
            let ops = node.operands();
            if ops.len() < 2 {
                continue;
            }
            let base = ops[0];
            let idx = ops[1];
            if !dominates_pre_header(base) || !dominates_pre_header(idx) {
                continue;
            }
            if has_uses_outside_loop(func, inst, loop_blocks) {
                continue;
            }
            let elem_ty = func.value_type(inst);
            let raw_kind = match &node.operands {
                Operands::LoadRaw { kind, .. } => Some(*kind),
                _ => None,
            };
            let base_origin = func.resolve_origin_alloc(base).unwrap_or(base);
            if !load_candidates.iter().any(|c| {
                let b_match = c.base == base
                    || base_origin == func.resolve_origin_alloc(c.base).unwrap_or(c.base);
                b_match && idx_values_match(func, c.inv_idx, idx)
            }) {
                load_candidates.push(LoadPromotionCandidate {
                    base,
                    inv_idx: idx,
                    elem_ty,
                    raw_kind,
                });
            }
        }
    }
    load_candidates
}

fn collect_raw_loop_exit_edges(
    func: &IrFunction,
    loop_blocks: &HashSet<BlockId>,
) -> Vec<(BlockId, BlockId)> {
    let mut exit_edges: Vec<(BlockId, BlockId)> = Vec::new();
    for &b_id in loop_blocks {
        match &func.block(b_id).term {
            Terminator::Jump { target, .. } => {
                if !loop_blocks.contains(target) {
                    exit_edges.push((b_id, *target));
                }
            }
            Terminator::Brif { then_block, else_block, .. } => {
                if !loop_blocks.contains(then_block) {
                    exit_edges.push((b_id, *then_block));
                }
                if !loop_blocks.contains(else_block) {
                    exit_edges.push((b_id, *else_block));
                }
            }
            _ => {}
        }
    }
    exit_edges
}

fn is_exit_block_dedicated(
    func: &IrFunction,
    header: BlockId,
    exit_b: BlockId,
    loop_blocks: &HashSet<BlockId>,
    idom: &FxHashMap<BlockId, BlockId>,
) -> bool {
    dominates(header, exit_b, idom)
        && (0..func.blocks().len()).all(|bi| {
            let pred = BlockId(bi as u32);
            let targets_exit = match &func.block(pred).term {
                Terminator::Jump { target, .. } => *target == exit_b,
                Terminator::Brif { then_block, else_block, .. } => {
                    *then_block == exit_b || *else_block == exit_b
                }
                _ => false,
            };
            !targets_exit || loop_blocks.contains(&pred)
        })
}

fn split_single_loop_exit_edge(
    func: &mut IrFunction,
    from_b: BlockId,
    exit_b: BlockId,
) -> Option<BlockId> {
    let term = func.block(from_b).term.clone();
    match term {
        Terminator::Jump { target, args } if target == exit_b => {
            let split_b = func.add_block();
            func.block_mut(split_b).term = Terminator::Jump { target: exit_b, args };
            func.block_mut(from_b).term = Terminator::Jump { target: split_b, args: Vec::new() };
            Some(split_b)
        }
        Terminator::Brif { cond, then_block, then_args, else_block, else_args } => {
            if then_block == exit_b && else_block != exit_b {
                let split_b = func.add_block();
                func.block_mut(split_b).term = Terminator::Jump { target: exit_b, args: then_args };
                func.block_mut(from_b).term = Terminator::Brif {
                    cond,
                    then_block: split_b,
                    then_args: Vec::new(),
                    else_block,
                    else_args,
                };
                Some(split_b)
            } else if else_block == exit_b && then_block != exit_b {
                let split_b = func.add_block();
                func.block_mut(split_b).term = Terminator::Jump { target: exit_b, args: else_args };
                func.block_mut(from_b).term = Terminator::Brif {
                    cond,
                    then_block,
                    then_args,
                    else_block: split_b,
                    else_args: Vec::new(),
                };
                Some(split_b)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn find_exit_promoted_param(
    func: &IrFunction,
    header: BlockId,
    base: ValueId,
    base_origin: ValueId,
    inv_idx: ValueId,
    exit_edges: &[(BlockId, BlockId)],
) -> Option<ValueId> {
    let header_params_set: HashSet<ValueId> = func.block(header).params.iter().copied().collect();
    for &(_from_b, exit_block) in exit_edges {
        for &inst in func.block(exit_block).insts() {
            if let Some(node) = func.node(inst) {
                if matches!(node.op, OpCode::Store | OpCode::StoreRaw) {
                    let ops = node.operands();
                    if ops.len() >= 3 {
                        let st_base = ops[0];
                        let st_idx = ops[1];
                        let st_val = ops[2];
                        let st_base_origin = func.resolve_origin_alloc(st_base).unwrap_or(st_base);
                        if (st_base == base || base_origin == st_base_origin)
                            && idx_values_match(func, st_idx, inv_idx)
                            && header_params_set.contains(&st_val)
                        {
                            return Some(st_val);
                        }
                    }
                }
            }
        }
    }
    None
}

fn check_loop_stores_for_promotion(
    func: &IrFunction,
    header: BlockId,
    pre_header: BlockId,
    loop_blocks: &HashSet<BlockId>,
    cand: &LoadPromotionCandidate,
    base_origin: ValueId,
) -> Option<(bool, bool)> {
    let base = cand.base;
    let inv_idx = cand.inv_idx;
    let mut found_store_to_inv = false;
    let mut found_disjoint_store = false;
    let mut has_may_alias_load = false;

    for &b_id in loop_blocks {
        for &inst in func.block(b_id).insts() {
            let Some(node) = func.node(inst) else {
                continue;
            };
            if matches!(node.op, OpCode::Load | OpCode::LoadRaw) {
                let ops = node.operands();
                if ops.len() >= 2 {
                    let ld_base = ops[0];
                    let ld_idx = ops[1];
                    let ld_origin = func.resolve_origin_alloc(ld_base).unwrap_or(ld_base);
                    let same_base = ld_base == base
                        || base_origin == ld_origin
                        || !bases_provably_disjoint(func, base, ld_base);
                    if same_base {
                        if idx_values_match(func, ld_idx, inv_idx) {
                            let rk = func.load_raw_kind(inst);
                            if rk != cand.raw_kind || func.value_type(inst) != cand.elem_ty {
                                return None;
                            }
                        } else if !is_provably_disjoint(
                            func,
                            inv_idx,
                            ld_idx,
                            header,
                            pre_header,
                            loop_blocks,
                        ) {
                            has_may_alias_load = true;
                        }
                    }
                }
                continue;
            }
            if effect_of(node.op) < Effect::WritesMem {
                continue;
            }
            match node.op {
                OpCode::Store | OpCode::StoreRaw => {
                    let ops = node.operands();
                    if ops.len() < 3 {
                        return None;
                    }
                    let st_base = ops[0];
                    let st_idx = ops[1];
                    let st_base_origin = func.resolve_origin_alloc(st_base).unwrap_or(st_base);
                    if st_base != base && base_origin != st_base_origin {
                        if bases_provably_disjoint(func, base, st_base) {
                            continue;
                        }
                        return None;
                    }
                    if idx_values_match(func, st_idx, inv_idx) {
                        let rk = func.store_raw_kind(inst);
                        if rk != cand.raw_kind || func.value_type(ops[2]) != cand.elem_ty {
                            return None;
                        }
                        found_store_to_inv = true;
                    } else if is_provably_disjoint(
                        func,
                        inv_idx,
                        st_idx,
                        header,
                        pre_header,
                        loop_blocks,
                    ) {
                        found_disjoint_store = true;
                    } else {
                        return None;
                    }
                }
                OpCode::SetField
                | OpCode::Alloc
                | OpCode::CreateContext
                | OpCode::CreateClosure
                | OpCode::GcSafepoint => {}
                _ => return None,
            }
        }
    }
    if found_store_to_inv && has_may_alias_load {
        return None;
    }
    Some((found_store_to_inv, found_disjoint_store))
}

struct PromotedLoopState {
    header: BlockId,
    h_param: ValueId,
    h_param_idx: usize,
    is_already_promoted: bool,
    found_store_to_inv: bool,
    in_loop_preds: HashMap<BlockId, Vec<BlockId>>,
    merge_params: HashMap<BlockId, ValueId>,
    exit_params: HashMap<BlockId, ValueId>,
}

fn update_promoted_edge_args(
    target: BlockId,
    args: &mut Vec<ValueId>,
    curr_val: ValueId,
    state: &PromotedLoopState,
    val_at_entry: &mut HashMap<BlockId, ValueId>,
) -> bool {
    if target == state.header {
        if state.is_already_promoted {
            if state.found_store_to_inv && state.h_param_idx < args.len() {
                args[state.h_param_idx] = curr_val;
                return true;
            }
            false
        } else {
            args.push(curr_val);
            true
        }
    } else if state.merge_params.contains_key(&target) || state.exit_params.contains_key(&target) {
        args.push(curr_val);
        true
    } else {
        if state.in_loop_preds.get(&target).map_or(0, |p| p.len()) == 1 {
            val_at_entry.insert(target, curr_val);
        }
        false
    }
}

fn propagate_promoted_value_in_loop(
    func: &mut IrFunction,
    loop_blocks: &HashSet<BlockId>,
    base: ValueId,
    base_origin: ValueId,
    inv_idx: ValueId,
    state: &PromotedLoopState,
) {
    let mut visited = HashSet::new();
    let mut post_order = Vec::new();
    dfs_loop_rpo(func, state.header, loop_blocks, state.header, &mut visited, &mut post_order);
    post_order.reverse();
    let rpo = post_order;

    let mut val_at_entry: HashMap<BlockId, ValueId> = HashMap::new();
    val_at_entry.insert(state.header, state.h_param);
    for (&b_id, &p) in &state.merge_params {
        val_at_entry.insert(b_id, p);
    }

    for &b_id in &rpo {
        let mut curr_val = val_at_entry.get(&b_id).copied().unwrap_or(state.h_param);
        let insts = func.block(b_id).insts().to_vec();
        for inst in insts {
            let Some(node) = func.node(inst).cloned() else {
                continue;
            };
            let ops = node.operands();
            let same_base_idx = ops.len() >= 2
                && (ops[0] == base
                    || func.resolve_origin_alloc(ops[0]).unwrap_or(ops[0]) == base_origin)
                && idx_values_match(func, ops[1], inv_idx);

            if (node.op == OpCode::Load || node.op == OpCode::LoadRaw) && same_base_idx {
                for &lb in loop_blocks {
                    func.replace_all_uses_in_block(lb, inst, curr_val);
                }
                func.remove_inst(b_id, inst);
            } else if (node.op == OpCode::Store || node.op == OpCode::StoreRaw)
                && ops.len() >= 3
                && same_base_idx
            {
                curr_val = ops[2];
                if state.found_store_to_inv {
                    func.remove_inst(b_id, inst);
                }
            }
        }

        let term = func.block(b_id).term.clone();
        match term {
            Terminator::Jump { target, mut args } => {
                if update_promoted_edge_args(target, &mut args, curr_val, state, &mut val_at_entry)
                {
                    func.block_mut(b_id).term = Terminator::Jump { target, args };
                }
            }
            Terminator::Brif { cond, then_block, mut then_args, else_block, mut else_args } => {
                let _ = update_promoted_edge_args(
                    then_block,
                    &mut then_args,
                    curr_val,
                    state,
                    &mut val_at_entry,
                );
                let _ = update_promoted_edge_args(
                    else_block,
                    &mut else_args,
                    curr_val,
                    state,
                    &mut val_at_entry,
                );
                func.block_mut(b_id).term =
                    Terminator::Brif { cond, then_block, then_args, else_block, else_args };
            }
            _ => {}
        }
    }
}

fn emit_promoted_exit_writebacks(
    func: &mut IrFunction,
    cand: &LoadPromotionCandidate,
    base_origin: ValueId,
    len_val: ValueId,
    state: &PromotedLoopState,
    exit_edges: Vec<(BlockId, BlockId)>,
) {
    let h_param = state.h_param;
    let is_already_promoted = state.is_already_promoted;
    let found_store_to_inv = state.found_store_to_inv;
    let mut seen_exits = HashSet::new();
    for (_from_b, exit_block) in exit_edges {
        if !seen_exits.insert(exit_block) {
            continue;
        }
        let exit_val = state.exit_params.get(&exit_block).copied().unwrap_or(h_param);
        let mut writeback_st: Option<ValueId> = None;
        if !is_already_promoted && found_store_to_inv {
            let st = if let Some(kind) = cand.raw_kind {
                func.build_checked_store_raw(
                    exit_block,
                    cand.base,
                    cand.inv_idx,
                    exit_val,
                    len_val,
                    kind,
                )
            } else {
                func.build_checked_store(exit_block, cand.base, cand.inv_idx, exit_val, len_val)
            };
            if func.resolve_origin_alloc(cand.base).is_some() {
                func.mark_receiver_non_null_proven(st);
            }
            if let Some(last_inst) = func.block_mut(exit_block).insts.pop() {
                func.block_mut(exit_block).insts.insert(0, last_inst);
                writeback_st = Some(last_inst);
            }
        }

        let exit_insts = func.block(exit_block).insts().to_vec();
        for einst in exit_insts {
            if Some(einst) == writeback_st {
                continue;
            }
            let Some(enode) = func.node(einst).cloned() else {
                continue;
            };
            let ops = enode.operands();
            let is_exit_load = ((cand.raw_kind.is_some()
                && enode.op == OpCode::LoadRaw
                && func.load_raw_kind(einst) == cand.raw_kind)
                || (cand.raw_kind.is_none() && enode.op == OpCode::Load))
                && func.value_type(einst) == cand.elem_ty
                && ops.len() >= 2
                && (ops[0] == cand.base
                    || func.resolve_origin_alloc(ops[0]).unwrap_or(ops[0]) == base_origin)
                && idx_values_match(func, ops[1], cand.inv_idx);
            if is_exit_load {
                func.replace_all_uses(einst, exit_val);
                func.remove_inst(exit_block, einst);
            } else if crate::jit::ir::effect_of(enode.op) >= crate::jit::ir::Effect::WritesMem {
                // Stop forwarding across any intervening store, call, or GC effect in `exit_block`.
                break;
            }
        }
    }
}

fn prepare_promoted_loop_state(
    func: &mut IrFunction,
    pre_header: BlockId,
    header: BlockId,
    loop_blocks: &HashSet<BlockId>,
    cand: &LoadPromotionCandidate,
    len_val: ValueId,
    exit_params_and_edges: (Option<ValueId>, bool, &[(BlockId, BlockId)]),
) -> Option<PromotedLoopState> {
    let (exit_promoted_param, found_store_to_inv, exit_edges) = exit_params_and_edges;
    let is_already_promoted = exit_promoted_param.is_some();
    // Avoid losing in-loop store updates across multi-pred merges when already promoted.
    if is_already_promoted && found_store_to_inv {
        return None;
    }
    let h_param = if let Some(existing_hp) = exit_promoted_param {
        existing_hp
    } else {
        let ph_targets_header = match &func.block(pre_header).term {
            Terminator::Jump { target, .. } => *target == header,
            Terminator::Brif { then_block, else_block, .. } => {
                *then_block == header || *else_block == header
            }
            _ => false,
        };
        if !ph_targets_header {
            return None;
        }
        let v_init = if let Some(kind) = cand.raw_kind {
            func.build_checked_load_raw(
                pre_header,
                cand.base,
                cand.inv_idx,
                len_val,
                cand.elem_ty,
                kind,
            )
        } else {
            func.build_checked_load(pre_header, cand.base, cand.inv_idx, len_val, cand.elem_ty)
        };
        if func.resolve_origin_alloc(cand.base).is_some() {
            func.mark_receiver_non_null_proven(v_init);
        }
        push_term_arg_to_header(func, pre_header, header, v_init);
        func.add_block_param(header, cand.elem_ty)
    };
    let h_param_idx = func.block(header).params.iter().position(|&p| p == h_param)?;

    let mut in_loop_preds: HashMap<BlockId, Vec<BlockId>> = HashMap::new();
    for &b_id in loop_blocks {
        let succs = match &func.block(b_id).term {
            Terminator::Jump { target, .. } => vec![*target],
            Terminator::Brif { then_block, else_block, .. } => vec![*then_block, *else_block],
            _ => Vec::new(),
        };
        for succ in succs {
            if loop_blocks.contains(&succ) {
                in_loop_preds.entry(succ).or_default().push(b_id);
            }
        }
    }

    let mut merge_params: HashMap<BlockId, ValueId> = HashMap::new();
    if !is_already_promoted {
        for (&b_id, preds) in &in_loop_preds {
            if b_id != header && preds.len() >= 2 {
                let p = func.add_block_param(b_id, cand.elem_ty);
                merge_params.insert(b_id, p);
            }
        }
    }

    let mut exit_params: HashMap<BlockId, ValueId> = HashMap::new();
    if !is_already_promoted && found_store_to_inv {
        for &(_from_b, exit_b) in exit_edges {
            exit_params.entry(exit_b).or_insert_with(|| func.add_block_param(exit_b, cand.elem_ty));
        }
    }

    Some(PromotedLoopState {
        header,
        h_param,
        h_param_idx,
        is_already_promoted,
        found_store_to_inv,
        in_loop_preds,
        merge_params,
        exit_params,
    })
}

fn resolve_promoted_array_len(
    func: &mut IrFunction,
    pre_header: BlockId,
    loop_blocks: &HashSet<BlockId>,
    cand: &LoadPromotionCandidate,
) -> Option<ValueId> {
    if cand.raw_kind.is_some() {
        return func.blocks().iter().enumerate().find_map(|(bi, b)| {
            let bid = BlockId(bi as u32);
            if !loop_blocks.contains(&bid) {
                return None;
            }
            b.insts().iter().find_map(|&iv| {
                let n = func.node(iv)?;
                if n.op == OpCode::LoadRaw
                    && n.operands().first() == Some(&cand.base)
                    && idx_values_match(func, n.operands()[1], cand.inv_idx)
                {
                    let lv = func.load_len(iv)?;
                    let in_loop = loop_blocks.iter().any(|&lb| {
                        let blk = func.block(lb);
                        blk.params.contains(&lv) || blk.insts.contains(&lv)
                    });
                    (!in_loop).then_some(lv)
                } else {
                    None
                }
            })
        });
    }
    Some(
        func.block(pre_header)
            .insts()
            .iter()
            .find_map(|&inst| {
                let node = func.node(inst)?;
                (node.op == OpCode::ArrayLen
                    && !node.operands().is_empty()
                    && node.operands()[0] == cand.base)
                    .then_some(inst)
            })
            .unwrap_or_else(|| {
                func.push_unary(pre_header, PushableOp::ArrayLen, cand.base, IrType::I32)
            }),
    )
}

/// Loop Load-Store Promotion:
///
/// Promotes loop-invariant array element reads `arr[inv_idx]` (and writes to `arr[inv_idx]`)
/// across inner loops where all stores write either to `inv_idx` or provably disjoint indices.
/// Hoists the initial load to the loop preheader, introduces a loop-carried block parameter
/// on the header and merge blocks, and propagates the live SSA value along loop blocks.
pub fn promote_loop_carried_array_loads(
    func: &mut IrFunction,
    pre_header: BlockId,
    header: BlockId,
    loop_blocks: &HashSet<BlockId>,
    idom: &FxHashMap<BlockId, BlockId>,
) -> bool {
    let load_candidates = collect_load_promotion_candidates(func, pre_header, loop_blocks, idom);

    for cand in load_candidates {
        let mut exit_edges = collect_raw_loop_exit_edges(func, loop_blocks);
        if exit_edges.is_empty() {
            continue;
        }
        let all_dedicated = exit_edges.iter().all(|&(_from_b, exit_b)| {
            is_exit_block_dedicated(func, header, exit_b, loop_blocks, idom)
        });
        if !all_dedicated && exit_edges.len() != 1 {
            continue;
        }

        let base_origin = func.resolve_origin_alloc(cand.base).unwrap_or(cand.base);
        let exit_promoted_param = if all_dedicated {
            find_exit_promoted_param(
                func,
                header,
                cand.base,
                base_origin,
                cand.inv_idx,
                &exit_edges,
            )
        } else {
            None
        };
        let is_already_promoted = exit_promoted_param.is_some();

        let Some((found_store_to_inv, found_disjoint_store)) = check_loop_stores_for_promotion(
            func,
            header,
            pre_header,
            loop_blocks,
            &cand,
            base_origin,
        ) else {
            continue;
        };

        if !found_store_to_inv && !found_disjoint_store && !is_already_promoted {
            continue;
        }
        if cand.raw_kind.is_some_and(|k| !k.is_lossless_roundtrip_store()) && found_store_to_inv {
            continue;
        }
        // Only promote if `cand.base` is proven non-nullish or loop is guaranteed >= 1 trip
        // (never speculatively hoist/writeback on potentially zero-trip loops).
        let header_exits = exit_edges.iter().any(|&(from_b, _)| from_b == header);
        let may_zero_trip = header_exits
            && loop_always_enters_body(func, header, pre_header, loop_blocks).is_none();
        if may_zero_trip && found_store_to_inv && !is_already_promoted {
            continue;
        }
        if may_zero_trip && !func.is_value_non_null_proven(cand.base) {
            continue;
        }
        let Some(len_val) = resolve_promoted_array_len(func, pre_header, loop_blocks, &cand) else {
            continue;
        };
        if !all_dedicated {
            let (from_b, exit_b) = exit_edges[0];
            let Some(split_b) = split_single_loop_exit_edge(func, from_b, exit_b) else {
                continue;
            };
            exit_edges = vec![(from_b, split_b)];
        }

        let Some(state) = prepare_promoted_loop_state(
            func,
            pre_header,
            header,
            loop_blocks,
            &cand,
            len_val,
            (exit_promoted_param, found_store_to_inv, &exit_edges),
        ) else {
            continue;
        };
        propagate_promoted_value_in_loop(
            func,
            loop_blocks,
            cand.base,
            base_origin,
            cand.inv_idx,
            &state,
        );
        emit_promoted_exit_writebacks(func, &cand, base_origin, len_val, &state, exit_edges);
        return true;
    }

    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jit::ir_lower::lower_script_i32;

    #[test]
    fn test_licm_executes_on_for_loop_program() {
        let mut lowered = lower_script_i32(
            "var s = 0; var c = 10; for (var i = 0; i < 100; i = i + 1) { s = s + c; } s",
        )
        .unwrap();
        run_licm(&mut lowered.func);
        assert!(!lowered.func.blocks().is_empty());
    }

    #[test]
    fn test_licm_hoists_array_len_despite_element_stores() {
        let mut lowered = lower_script_i32(
            "var a = [1, 2, 3]; for (var i = 0; i < a.length; i = i + 1) { a[i] = i; } a.length",
        )
        .unwrap();
        run_licm(&mut lowered.func);
        // The ArrayLen should be hoisted out of the loop body into the pre-header.
        // Let me verify by checking that ArrayLen is not present inside loop body blocks.
        let idom = compute_idom(&lowered.func);
        let loops = find_natural_loops(&lowered.func, &idom);
        assert!(!loops.is_empty());
        for nl in &loops {
            let array_len_in_loop = nl.blocks.iter().any(|&b_id| {
                lowered
                    .func
                    .block(b_id)
                    .insts
                    .iter()
                    .any(|&id| lowered.func.node(id).is_some_and(|n| n.op == OpCode::ArrayLen))
            });
            assert!(
                !array_len_in_loop,
                "ArrayLen should be hoisted out of loop with non-conflicting element stores"
            );
        }
    }

    #[test]
    fn test_licm_splits_multi_predecessor_pre_header() {
        use crate::jit::ir::{IrType, PushableOp, Terminator};
        let mut func = IrFunction::new();
        let entry = func.entry();
        let b1 = func.add_block();
        let b2 = func.add_block();
        let header = func.add_block();
        let body = func.add_block();

        let cond = func.push_const_i32(entry, 1);
        func.set_terminator(
            entry,
            Terminator::Brif {
                cond,
                then_block: b1,
                then_args: vec![],
                else_block: b2,
                else_args: vec![],
            },
        );
        func.set_terminator(b1, Terminator::Jump { target: header, args: vec![] });
        func.set_terminator(b2, Terminator::Jump { target: header, args: vec![] });

        // Loop body jumps back to header; header branches to body or return
        let const_c = func.push_const_i32(header, 10);
        let invariant_add =
            func.push_inst(body, PushableOp::AddI32, vec![const_c, const_c], IrType::I32);
        let loop_cond = func.push_const_i32(header, 0);
        let ret_block = func.add_block();
        func.set_terminator(
            header,
            Terminator::Brif {
                cond: loop_cond,
                then_block: body,
                then_args: vec![],
                else_block: ret_block,
                else_args: vec![],
            },
        );
        func.set_terminator(body, Terminator::Jump { target: header, args: vec![] });
        func.set_terminator(ret_block, Terminator::Return { value: Some(invariant_add) });

        let initial_blocks_count = func.blocks().len();
        run_licm(&mut func);
        assert!(
            func.blocks().len() > initial_blocks_count,
            "synthetic pre-header block should be created for multi-predecessor loop"
        );
    }

    #[test]
    fn test_licm_hoists_get_field_despite_distinct_field_or_elem_stores() {
        use crate::jit::ir::{FieldMeta, IrType, ShapeId, SlotIndex, Terminator};
        let mut func = IrFunction::new();
        let entry = func.entry();
        let header = func.add_block();
        let body = func.add_block();
        let exit = func.add_block();

        let obj = func.push_const_i32(entry, 100);
        let arr = func.push_const_i32(entry, 200);
        let val = func.push_const_i32(entry, 42);
        let zero = func.push_const_i32(entry, 0);

        func.set_terminator(entry, Terminator::Jump { target: header, args: vec![] });

        let cond = func.push_const_i32(header, 1);
        func.set_terminator(
            header,
            Terminator::Brif {
                cond,
                then_block: body,
                then_args: vec![],
                else_block: exit,
                else_args: vec![],
            },
        );

        // In body: GetField for Key K1 (shape 1, slot 0)
        let meta_k1 = FieldMeta::mono(ShapeId(1), SlotIndex(0));
        let get_k1 = func.build_guarded_field_load::<()>(body, obj, IrType::I32, meta_k1);

        // Store to distinct field Key K2 (shape 1, slot 1)
        let meta_k2 = FieldMeta::mono(ShapeId(1), SlotIndex(1));
        func.build_guarded_field_store::<()>(body, obj, val, meta_k2);

        // Store to array element arr[0] = val
        let tok = func.mint_inbounds(arr, zero, val);
        func.build_store(body, arr, zero, val, tok);

        func.set_terminator(body, Terminator::Jump { target: header, args: vec![] });
        func.set_terminator(exit, Terminator::Return { value: Some(get_k1) });

        run_licm(&mut func);

        let idom = compute_idom(&func);
        let loops = find_natural_loops(&func, &idom);
        for nl in &loops {
            let get_field_in_loop = nl.blocks.iter().any(|&b_id| {
                func.block(b_id)
                    .insts
                    .iter()
                    .any(|&id| func.node(id).is_some_and(|n| n.op == OpCode::GetField))
            });
            assert!(
                !get_field_in_loop,
                "GetField for K1 should be hoisted out of loop despite store to K2 and array store"
            );
        }
    }

    #[test]
    fn test_licm_does_not_hoist_conditional_field_load() {
        use crate::jit::ir::{FieldMeta, IrType, ShapeId, SlotIndex, Terminator};
        let mut func = IrFunction::new();
        let entry = func.entry();
        let header = func.add_block();
        let branch_cond = func.add_block();
        let then_block = func.add_block();
        let latch = func.add_block();
        let exit = func.add_block();

        let obj = func.add_block_param(entry, IrType::Val);
        let cond = func.add_block_param(entry, IrType::Bool);
        let loop_cond = func.add_block_param(entry, IrType::Bool);

        func.set_terminator(entry, Terminator::Jump { target: header, args: vec![] });

        func.set_terminator(
            header,
            Terminator::Brif {
                cond: loop_cond,
                then_block: branch_cond,
                then_args: vec![],
                else_block: exit,
                else_args: vec![],
            },
        );

        func.set_terminator(
            branch_cond,
            Terminator::Brif {
                cond,
                then_block,
                then_args: vec![],
                else_block: latch,
                else_args: vec![],
            },
        );

        // Conditional field read inside then_block (which does not dominate exit or latch)
        let meta_k1 = FieldMeta::mono(ShapeId(1), SlotIndex(0));
        let _get_k1 = func.build_guarded_field_load::<()>(then_block, obj, IrType::I32, meta_k1);

        func.set_terminator(then_block, Terminator::Jump { target: latch, args: vec![] });

        func.set_terminator(latch, Terminator::Jump { target: header, args: vec![] });

        func.set_terminator(exit, Terminator::Return { value: None });

        run_licm(&mut func);

        // Verify GetField remained in then_block and was NOT hoisted to pre-header
        let in_then = func
            .block(then_block)
            .insts
            .iter()
            .any(|&id| func.node(id).is_some_and(|n| n.op == OpCode::GetField));
        assert!(in_then, "GetField inside conditional branch must NOT be hoisted by LICM");
    }

    #[test]
    fn test_licm_hoists_load_from_readonly_array() {
        use crate::jit::ir::{IrType, Terminator};
        let mut func = IrFunction::new();
        let entry = func.entry();
        let header = func.add_block();
        let body = func.add_block();
        let exit = func.add_block();

        // arr, idx and len are defined outside the loop (entry block params).
        let arr = func.add_block_param(entry, IrType::Val);
        let idx = func.add_block_param(entry, IrType::I32);
        let len = func.add_block_param(entry, IrType::I32);

        func.set_terminator(entry, Terminator::Jump { target: header, args: vec![] });

        let cond = func.push_const_i32(header, 1);
        func.set_terminator(
            header,
            Terminator::Brif {
                cond,
                then_block: body,
                then_args: vec![],
                else_block: exit,
                else_args: vec![],
            },
        );

        // Load a[idx] in the loop body — NO stores to arr anywhere in the loop.
        let tok = func.mint_inbounds(arr, idx, len);
        let _load = func.build_load(body, arr, idx, IrType::I32, tok);

        func.set_terminator(body, Terminator::Jump { target: header, args: vec![] });
        func.set_terminator(exit, Terminator::Return { value: None });

        run_licm(&mut func);

        // The Load should be hoisted out since arr has no stores in the loop.
        let idom = compute_idom(&func);
        let loops = find_natural_loops(&func, &idom);
        for nl in &loops {
            let load_in_loop = nl.blocks.iter().any(|&b_id| {
                func.block(b_id)
                    .insts
                    .iter()
                    .any(|&id| func.node(id).is_some_and(|n| n.op == OpCode::Load))
            });
            assert!(!load_in_loop, "Load from read-only array should be hoisted out of loop");
        }
    }

    #[test]
    fn test_promote_loop_carried_array_loads() {
        use crate::jit::opt::optimize_function;
        let src = include_str!("../../../../benches/js_suite/05_quicksort.js");
        let mut lowered = lower_script_i32(src).unwrap();
        optimize_function(&mut lowered.func);
        lowered
            .func
            .verify_ssa_integrity()
            .expect("SSA integrity check must pass after optimization");

        let idom = compute_idom(&lowered.func);
        let loops = find_natural_loops(&lowered.func, &idom);
        assert!(!loops.is_empty(), "optimized quicksort IR must contain natural loops");
    }
}
