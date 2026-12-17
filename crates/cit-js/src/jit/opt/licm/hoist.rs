//! Loop write profiling and loop-invariant instruction hoisting.

use super::*;

pub(super) struct LoopWriteProfile {
    write_partitions: Vec<Partition>,
    has_unknown_writes: bool,
    written_array_bases: HashSet<u32>,
}

pub(super) fn collect_loop_write_profile(
    func: &IrFunction,
    header: BlockId,
    loop_blocks: &HashSet<BlockId>,
    callee_summaries: &HashMap<crate::jit::ir::CalleeId, crate::jit::opt::sra::CalleeEscapeSummary>,
) -> LoopWriteProfile {
    let mut write_partitions: Vec<Partition> = Vec::new();
    let mut has_unknown_writes = false;
    let mut written_array_bases: HashSet<u32> = HashSet::new();
    for &b_id in loop_blocks {
        let block = func.block(b_id);
        for &inst_id in &block.insts {
            if let Some(node) = func.node(inst_id) {
                if effect_of(node.op) >= Effect::WritesMem {
                    match node.op {
                        OpCode::GcSafepoint
                        | OpCode::Alloc
                        | OpCode::CreateContext
                        | OpCode::CreateClosure => {}
                        OpCode::CallDirect
                            if crate::jit::opt::licm_fields::is_readonly_call(
                                node,
                                callee_summaries,
                            ) => {}
                        _ => {
                            if let Some(p) = get_write_partition(func, inst_id, node) {
                                // Track which array bases are written in the loop.
                                if let Partition::ArrayElem(base, _) = &p {
                                    written_array_bases.insert(*base);
                                }
                                write_partitions.push(p);
                            } else {
                                has_unknown_writes = true;
                            }
                        }
                    }
                }
            }
        }
    }

    // Also scan exit blocks for loop-promoted writebacks.
    let header_params_set: HashSet<ValueId> = func.block(header).params.iter().copied().collect();
    let mut exit_blocks: HashSet<BlockId> = HashSet::new();
    for &b_id in loop_blocks {
        match &func.block(b_id).term {
            Terminator::Jump { target, .. } if !loop_blocks.contains(target) => {
                exit_blocks.insert(*target);
            }
            Terminator::Brif { then_block, else_block, .. } => {
                if !loop_blocks.contains(then_block) {
                    exit_blocks.insert(*then_block);
                }
                if !loop_blocks.contains(else_block) {
                    exit_blocks.insert(*else_block);
                }
            }
            _ => {}
        }
    }
    for &eb_id in &exit_blocks {
        for &inst_id in &func.block(eb_id).insts {
            if let Some(node) = func.node(inst_id) {
                if matches!(node.op, OpCode::Store | OpCode::StoreRaw) {
                    let ops = node.operands();
                    if ops.len() >= 3 && header_params_set.contains(&ops[2]) {
                        if let Some(p) = get_write_partition(func, inst_id, node) {
                            if let Partition::ArrayElem(base, _) = &p {
                                written_array_bases.insert(*base);
                            }
                            write_partitions.push(p);
                        }
                    }
                }
            }
        }
    }

    LoopWriteProfile { write_partitions, has_unknown_writes, written_array_bases }
}

pub(super) fn can_hoist_loop_inst(
    func: &IrFunction,
    inst_id: ValueId,
    node: &crate::jit::ir::Node,
    loc: (BlockId, BlockId, Option<BlockId>, &HashSet<BlockId>, bool),
    writes: &LoopWriteProfile,
    callee_summaries: &HashMap<crate::jit::ir::CalleeId, crate::jit::opt::sra::CalleeEscapeSummary>,
) -> bool {
    let (b_id, header, guaranteed_entry_body, loop_blocks, dominates_latches) = loc;
    match effect_of(node.op) {
        Effect::Pure => match node.op {
            OpCode::AddI32Ovf | OpCode::SubI32Ovf | OpCode::MulI32Ovf => {
                func.is_overflow_proven(inst_id)
            }
            _ => true,
        },
        Effect::ReadsMem => {
            if !dominates_latches || writes.has_unknown_writes {
                return false;
            }
            // Never speculatively hoist a potentially-faulting memory read out of a
            // conditional/zero-trip body block unless it executes unconditionally on trip 0
            // or its runtime guards are already proven.
            let unconditionally_executes =
                b_id == header || guaranteed_entry_body.is_some_and(|eb| b_id == eb);
            if !unconditionally_executes {
                let safe_speculative = match node.op {
                    OpCode::Load => {
                        func.is_bounds_proven(inst_id)
                            && func.is_shape_proven(inst_id)
                            && func.is_receiver_non_null_proven(inst_id)
                            && func.is_type_proven(inst_id)
                    }
                    OpCode::LoadRaw => {
                        func.is_bounds_proven(inst_id)
                            && func.is_shape_proven(inst_id)
                            && func.is_receiver_non_null_proven(inst_id)
                    }
                    OpCode::GetField => {
                        func.is_shape_proven(inst_id)
                            && func.is_receiver_non_null_proven(inst_id)
                            && func.is_type_proven(inst_id)
                    }
                    OpCode::ArrayLen => {
                        func.is_shape_proven(inst_id) && func.is_receiver_non_null_proven(inst_id)
                    }
                    OpCode::LoadContextSlot => {
                        node.operands().first().is_some_and(|&b| func.is_value_non_null_proven(b))
                    }
                    _ => false,
                };
                if !safe_speculative {
                    return false;
                }
            }
            let Some(read_part) = get_read_partition(func, inst_id, node) else {
                return false;
            };
            let array_shape = crate::jit::ir::ShapeId::ARRAY.as_u32();
            let base_is_readonly = match &read_part {
                Partition::ArrayElem(base, _) | Partition::ArrayLen(base) => writes
                    .written_array_bases
                    .iter()
                    .all(|&wb| bases_provably_disjoint(func, ValueId(*base), ValueId(wb))),
                Partition::Field(_b1, s1, f1) => !writes.write_partitions.iter().any(|w| match w {
                    Partition::Field(_b2, s2, f2) => s1 == s2 && f1 == f2,
                    Partition::ArrayElem(b2, _) => {
                        *s1 == array_shape
                            || func
                                .resolve_origin_alloc(ValueId(*b2))
                                .and_then(|a| func.alloc_shape_id(a))
                                .is_some_and(|s| s.as_u32() == *s1)
                    }
                    Partition::ArrayLen(..) => false,
                    _ => true,
                }),
                _ => false,
            };
            base_is_readonly
                || !writes.write_partitions.iter().any(|w| partitions_conflict(func, w, &read_part))
        }
        Effect::WritesMem | Effect::MayGC => {
            if crate::jit::opt::licm_fields::is_readonly_call(node, callee_summaries) {
                dominates_latches
                    && !writes.has_unknown_writes
                    && writes.write_partitions.is_empty()
            } else if b_id == header && node.op == OpCode::Alloc {
                crate::jit::opt::licm_fields::can_hoist_header_alloc(
                    func,
                    inst_id,
                    header,
                    loop_blocks,
                )
            } else {
                false
            }
        }
    }
}

pub(super) fn hoist_invariants_for_loop(
    func: &mut IrFunction,
    pre_header: BlockId,
    header: BlockId,
    loop_blocks: &HashSet<BlockId>,
    idom: &FxHashMap<BlockId, BlockId>,
    callee_summaries: &HashMap<crate::jit::ir::CalleeId, crate::jit::opt::sra::CalleeEscapeSummary>,
) -> bool {
    let mut hoisted_any = false;
    let mut latches: HashSet<BlockId> = HashSet::new();
    for &b_id in loop_blocks {
        let b = func.block(b_id);
        let targets = match &b.term {
            crate::jit::ir::Terminator::Jump { target, .. } => vec![*target],
            crate::jit::ir::Terminator::Brif { then_block, else_block, .. } => {
                vec![*then_block, *else_block]
            }
            crate::jit::ir::Terminator::Return { .. }
            | crate::jit::ir::Terminator::EntryBail { .. } => Vec::new(),
        };
        if targets.contains(&header) {
            latches.insert(b_id);
        }
    }

    let writes = collect_loop_write_profile(func, header, loop_blocks, callee_summaries);
    let guaranteed_entry_body = loop_always_enters_body(func, header, pre_header, loop_blocks);

    let mut invariant_vals: HashSet<ValueId> = HashSet::new();
    for i in 0..func.blocks().len() {
        let b_id = BlockId(i as u32);
        if !loop_blocks.contains(&b_id) {
            let b = func.block(b_id);
            for &p in &b.params {
                invariant_vals.insert(p);
            }
            for &inst_id in &b.insts {
                invariant_vals.insert(inst_id);
            }
        }
    }

    let inv_header_params =
        find_invariant_header_params(func, header, pre_header, loop_blocks, &invariant_vals);
    for &p in inv_header_params.keys() {
        invariant_vals.insert(p);
    }

    let mut loop_blocks_list: Vec<BlockId> = loop_blocks.iter().copied().collect();
    loop_blocks_list.sort_by_key(|id| id.0);

    let mut changed = true;
    while changed {
        changed = false;
        for &b_id in &loop_blocks_list {
            let insts = func.block(b_id).insts.clone();
            for inst_id in insts {
                if invariant_vals.contains(&inst_id) {
                    continue;
                }
                let Some(node) = func.node(inst_id).cloned() else {
                    continue;
                };
                let all_ops_invariant = node.operands().iter().all(|&op_val| {
                    invariant_vals.contains(&op_val) || func.const_value(op_val).is_some()
                }) && node.operands.load_len().is_none_or(|lv| {
                    invariant_vals.contains(&lv) || func.const_value(lv).is_some()
                });
                if !all_ops_invariant {
                    continue;
                }
                let dominates_latches =
                    latches.is_empty() || latches.iter().all(|&latch| dominates(b_id, latch, idom));
                if can_hoist_loop_inst(
                    func,
                    inst_id,
                    &node,
                    (b_id, header, guaranteed_entry_body, loop_blocks, dominates_latches),
                    &writes,
                    callee_summaries,
                ) {
                    for &op_val in node.operands() {
                        if let Some(&init_val) = inv_header_params.get(&op_val) {
                            func.replace_node_operand(inst_id, op_val, init_val);
                        }
                    }
                    if let Some(lv) = node.operands.load_len() {
                        if let Some(&init_val) = inv_header_params.get(&lv) {
                            func.replace_node_operand(inst_id, lv, init_val);
                        }
                    }
                    func.remove_inst(b_id, inst_id);
                    func.block_mut(pre_header).insts.push(inst_id);
                    invariant_vals.insert(inst_id);
                    changed = true;
                    hoisted_any = true;
                }
            }
        }
    }
    hoisted_any
}

pub(super) struct BivInfo {
    header_param_idx: usize,
    init_val: ValueId,
    step: i32,
}

pub(super) struct SrCandidate {
    mul_inst: ValueId,
    mul_block: BlockId,
    biv_idx: usize,
    multiplier: i32,
}

pub(super) fn compute_sr_latch_step(
    func: &IrFunction,
    header: BlockId,
    loop_blocks: &HashSet<BlockId>,
    latches: &[BlockId],
    pidx: usize,
    hparam: ValueId,
) -> Option<i32> {
    let mut step_val: Option<i32> = None;
    for &latch in latches {
        let mut edge_arg_slices: Vec<&[ValueId]> = Vec::new();
        match &func.block(latch).term {
            crate::jit::ir::Terminator::Jump { target, args } if *target == header => {
                edge_arg_slices.push(args.as_slice());
            }
            crate::jit::ir::Terminator::Brif {
                then_block,
                then_args,
                else_block,
                else_args,
                ..
            } => {
                if *then_block == header {
                    edge_arg_slices.push(then_args.as_slice());
                }
                if *else_block == header {
                    edge_arg_slices.push(else_args.as_slice());
                }
            }
            _ => return None,
        }
        if edge_arg_slices.is_empty() {
            return None;
        }
        for latch_args in edge_arg_slices {
            let &back_arg = latch_args.get(pidx)?;
            let (origin_param, s) = crate::jit::opt::loops::resolve_loop_param_alias(
                func,
                header,
                loop_blocks,
                back_arg,
            )?;
            if origin_param != hparam || s == 0 {
                return None;
            }
            match step_val {
                None => step_val = Some(s),
                Some(prev) if prev == s => {}
                _ => return None,
            }
        }
    }
    step_val
}

pub(super) fn find_sr_bivs(
    func: &IrFunction,
    pre_header: BlockId,
    header: BlockId,
    loop_blocks: &HashSet<BlockId>,
    latches: &[BlockId],
) -> Vec<BivInfo> {
    let header_params = func.block(header).params.clone();
    let mut bivs: Vec<BivInfo> = Vec::new();

    // Gather pre-header args → header (the initial values).
    let pre_header_args: Vec<ValueId> = match &func.block(pre_header).term {
        crate::jit::ir::Terminator::Jump { target, args } if *target == header => args.clone(),
        crate::jit::ir::Terminator::Brif {
            then_block, then_args, else_block, else_args, ..
        } => {
            if *then_block == header {
                then_args.clone()
            } else if *else_block == header {
                else_args.clone()
            } else {
                return bivs;
            }
        }
        _ => return bivs,
    };

    for (pidx, &hparam) in header_params.iter().enumerate() {
        let Some(&init_val) = pre_header_args.get(pidx) else {
            continue;
        };
        // Check each latch: the back-edge arg at `pidx` must be an AddI32(hparam, C)
        // with the same constant step across all latches.
        if let Some(step) = compute_sr_latch_step(func, header, loop_blocks, latches, pidx, hparam)
        {
            bivs.push(BivInfo { header_param_idx: pidx, init_val, step });
        }
    }
    bivs
}

pub(super) fn find_sr_candidates(
    func: &IrFunction,
    header: BlockId,
    loop_blocks: &HashSet<BlockId>,
    bivs: &[BivInfo],
) -> Vec<SrCandidate> {
    let header_params = &func.block(header).params;
    let mut candidates: Vec<SrCandidate> = Vec::new();
    let mut loop_blocks_list: Vec<BlockId> = loop_blocks.iter().copied().collect();
    loop_blocks_list.sort_by_key(|id| id.0);

    for &b_id in &loop_blocks_list {
        for &inst_id in &func.block(b_id).insts {
            let Some(node) = func.node(inst_id) else {
                continue;
            };
            let is_mul = matches!(node.op, OpCode::MulI32 | OpCode::MulI32Ovf);
            let is_shl = node.op == OpCode::ShlI32;
            if !is_mul && !is_shl {
                continue;
            }
            let ops = node.operands();
            if ops.len() != 2 {
                continue;
            }
            // Try (biv, const) or (const, biv)
            for (biv_i, biv) in bivs.iter().enumerate() {
                let hparam = header_params[biv.header_param_idx];
                let multiplier = if is_mul {
                    if ops[0] == hparam {
                        match func.const_value(ops[1]) {
                            Some(crate::jit::ir::ConstValue::I32(c)) => Some(c),
                            _ => None,
                        }
                    } else if ops[1] == hparam {
                        match func.const_value(ops[0]) {
                            Some(crate::jit::ir::ConstValue::I32(c)) => Some(c),
                            _ => None,
                        }
                    } else {
                        None
                    }
                } else if is_shl && ops[0] == hparam {
                    match func.const_value(ops[1]) {
                        Some(crate::jit::ir::ConstValue::I32(shift))
                            if (0..31).contains(&shift) =>
                        {
                            Some(1i32 << shift)
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                if let Some(multiplier) = multiplier {
                    let ovf_safe = node.op != OpCode::MulI32Ovf || func.is_overflow_proven(inst_id);
                    if !ovf_safe || has_uses_outside_loop(func, inst_id, loop_blocks) {
                        continue;
                    }
                    candidates.push(SrCandidate {
                        mul_inst: inst_id,
                        mul_block: b_id,
                        biv_idx: biv_i,
                        multiplier,
                    });
                    break;
                }
            }
        }
    }
    candidates
}

pub(super) fn push_term_arg_to_header(
    func: &mut IrFunction,
    block_id: BlockId,
    header: BlockId,
    arg: ValueId,
) {
    match &mut func.block_mut(block_id).term {
        crate::jit::ir::Terminator::Jump { target, args } if *target == header => {
            args.push(arg);
        }
        crate::jit::ir::Terminator::Brif {
            then_block, then_args, else_block, else_args, ..
        } => {
            if *then_block == header {
                then_args.push(arg);
            }
            if *else_block == header {
                else_args.push(arg);
            }
        }
        _ => {}
    }
}

pub(super) fn emit_derived_iv_for_group(
    func: &mut IrFunction,
    pre_header: BlockId,
    header: BlockId,
    loop_blocks: &HashSet<BlockId>,
    latches: &[BlockId],
    biv_and_mult: (&BivInfo, i32),
    cands: &[SrCandidate],
) {
    let (biv, multiplier) = biv_and_mult;
    let derived_step = biv.step.wrapping_mul(multiplier);

    // Compute initial value: init_val * multiplier.
    // If init_val is a constant, fold to a constant.
    let derived_init = match func.const_value(biv.init_val) {
        Some(crate::jit::ir::ConstValue::I32(init_c)) => {
            func.get_or_create_const_i32(init_c.wrapping_mul(multiplier))
        }
        _ => {
            // init_val is not constant; emit MulI32 in the pre-header.
            let mul_const = func.get_or_create_const_i32(multiplier);
            func.push_binary(
                pre_header,
                crate::jit::ir::PushableOp::MulI32,
                biv.init_val,
                mul_const,
                crate::jit::ir::IrType::I32,
            )
        }
    };

    // Add a new header block param for the derived IV.
    let derived_param = func.add_block_param(header, crate::jit::ir::IrType::I32);

    // Emit the increment in each latch: derived_iv + derived_step.
    let step_const = func.get_or_create_const_i32(derived_step);
    for &latch in latches {
        let incremented = func.push_binary(
            latch,
            crate::jit::ir::PushableOp::AddI32,
            derived_param,
            step_const,
            crate::jit::ir::IrType::I32,
        );
        push_term_arg_to_header(func, latch, header, incremented);
    }

    // Update pre-header's terminator args to include derived_init.
    push_term_arg_to_header(func, pre_header, header, derived_init);

    // Replace uses of the MulI32/MulI32Ovf/ShlI32 results with the derived IV within the loop.
    for cand in cands {
        for &lb in loop_blocks {
            func.replace_all_uses_in_block(lb, cand.mul_inst, derived_param);
        }
        // Remove the instruction from its block (DCE will clean up).
        func.remove_inst(cand.mul_block, cand.mul_inst);
    }
}

/// Induction Variable Strength Reduction.
///
/// Recognizes basic induction variables (BIVs) — header block params that
/// increment by a constant `step` on the back-edge — and rewrites
/// `MulI32(biv, C)` (where `C` is a compile-time constant) into a derived
/// induction variable that starts at `init * C` and increments by `step * C`.
/// This eliminates one multiply per inner-loop iteration for linear array
/// index computations like `k * 3 + j`.
pub(super) fn strength_reduce_ivs(
    func: &mut IrFunction,
    pre_header: BlockId,
    header: BlockId,
    loop_blocks: &HashSet<BlockId>,
) {
    // 1. Find all back-edge blocks (latches) that jump to the header.
    let mut latches: Vec<BlockId> = Vec::new();
    for i in 0..func.blocks().len() {
        let b_id = BlockId(i as u32);
        if !loop_blocks.contains(&b_id) {
            continue;
        }
        let targets = match &func.block(b_id).term {
            crate::jit::ir::Terminator::Jump { target, .. } => vec![*target],
            crate::jit::ir::Terminator::Brif { then_block, else_block, .. } => {
                vec![*then_block, *else_block]
            }
            _ => Vec::new(),
        };
        if targets.contains(&header) {
            latches.push(b_id);
        }
    }
    if latches.is_empty() {
        return;
    }

    // 2. Identify BIVs: header params whose back-edge arg = param + const.
    let bivs = find_sr_bivs(func, pre_header, header, loop_blocks, &latches);
    if bivs.is_empty() {
        return;
    }

    // 3. Find MulI32/MulI32Ovf/ShlI32(biv, const) inside the loop.
    let candidates = find_sr_candidates(func, header, loop_blocks, &bivs);
    if candidates.is_empty() {
        return;
    }

    // 4. Group candidates by (biv_idx, multiplier) and create derived IV.
    let mut grouped_candidates: HashMap<(usize, i32), Vec<SrCandidate>> = HashMap::new();
    for cand in candidates {
        grouped_candidates.entry((cand.biv_idx, cand.multiplier)).or_default().push(cand);
    }
    let mut group_keys: Vec<(usize, i32)> = grouped_candidates.keys().copied().collect();
    group_keys.sort();

    for (biv_idx, multiplier) in group_keys {
        let cands = &grouped_candidates[&(biv_idx, multiplier)];
        emit_derived_iv_for_group(
            func,
            pre_header,
            header,
            loop_blocks,
            &latches,
            (&bivs[biv_idx], multiplier),
            cands,
        );
    }
}
