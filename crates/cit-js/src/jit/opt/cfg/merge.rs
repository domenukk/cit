//! Latch trampoline inlining, single-predecessor merging, and dead block-parameter pruning.

use super::*;

/// Inlines small latch / merge blocks into unconditional jump predecessors.
///
/// For example, in loops with conditional branches (e.g. `if (...) { ... }`), the then-branch
/// jumps to a latch block `L` which performs an induction variable update (`j = j + 1`) and jumps
/// back to the loop header `H`. By inlining `L` into the then-branch, the then-branch jumps
/// directly to `H`, eliminating an extra trampoline hop and allowing `L` to be merged into
/// the else-branch.
pub fn inline_latch_trampolines(func: &mut IrFunction) -> bool {
    let num_blocks = func.blocks().len();
    if num_blocks < 2 {
        return false;
    }

    let idom = crate::jit::opt::loops::compute_idom(func);
    let natural_loops = crate::jit::opt::loops::find_natural_loops(func, &idom);
    let loop_headers: HashSet<BlockId> = natural_loops.iter().map(|nl| nl.header).collect();
    func.retain_loop_headers(&loop_headers);

    let entry = func.entry();
    let preheader_guard_blocks: HashSet<BlockId> =
        func.preheader_bounds_guards().iter().map(|g| g.preheader).collect();
    let (reachable, preds) = compute_reachable_and_preds(func);
    let mut changed = false;

    for i in 0..num_blocks {
        let l_id = BlockId(i as u32);
        if !reachable.contains(&l_id)
            || l_id == entry
            || loop_headers.contains(&l_id)
            || preheader_guard_blocks.contains(&l_id)
        {
            continue;
        }
        let (target_h, l_term_args) = match &func.block(l_id).term {
            Terminator::Jump { target, args } => (*target, args.clone()),
            _ => continue,
        };
        if target_h == l_id {
            continue;
        }
        let l_insts = func.block(l_id).insts.clone();
        if l_insts.is_empty()
            || l_insts.len() > MAX_LATCH_INLINE_INSTS
            || !l_insts
                .iter()
                .all(|&inst| func.node(inst).is_some_and(|n| effect_of(n.op) == Effect::Pure))
        {
            continue;
        }
        let l_inst_set: HashSet<ValueId> = l_insts.iter().copied().collect();
        if reachable
            .iter()
            .any(|&other_b| other_b != l_id && block_uses_any_val(func, other_b, &l_inst_set))
        {
            continue;
        }
        let l_preds = match preds.get(&l_id) {
            Some(p) if p.len() >= 2 => p.clone(),
            _ => continue,
        };

        let mut inlined_any = false;
        for p_id in l_preds {
            if p_id == l_id || p_id == target_h || !reachable.contains(&p_id) {
                continue;
            }
            if clone_latch_insts_into_pred(func, p_id, l_id, target_h, &l_insts, &l_term_args) {
                inlined_any = true;
                changed = true;
            }
        }
        if inlined_any {
            break;
        }
    }

    changed
}

/// Coalesces straight-line basic block chains `A -> B` where `B` has exactly one predecessor `A`.
pub fn merge_single_predecessor_blocks(func: &mut IrFunction) -> bool {
    let entry = func.entry();
    let num_blocks = func.blocks().len();

    // 1. Compute reachable predecessor counts for each block.
    let mut preds: HashMap<BlockId, Vec<BlockId>> = HashMap::new();
    let mut reachable = HashSet::new();
    let mut worklist = vec![entry];
    reachable.insert(entry);

    while let Some(curr) = worklist.pop() {
        let block = func.block(curr);
        let targets = match &block.term {
            Terminator::Jump { target, .. } => vec![*target],
            Terminator::Brif { then_block, else_block, .. } => vec![*then_block, *else_block],
            _ => Vec::new(),
        };
        for t in targets {
            preds.entry(t).or_default().push(curr);
            if reachable.insert(t) {
                worklist.push(t);
            }
        }
    }

    // Loop headers should not be merged into their pre-headers.
    let idom = crate::jit::opt::loops::compute_idom(func);
    let natural_loops = crate::jit::opt::loops::find_natural_loops(func, &idom);
    let loop_header_blocks: HashSet<BlockId> = natural_loops.iter().map(|nl| nl.header).collect();
    func.retain_loop_headers(&loop_header_blocks);

    let mut changed = false;

    for i in 0..num_blocks {
        let a_id = BlockId(i as u32);
        if !reachable.contains(&a_id) {
            continue;
        }

        while let Terminator::Jump { target: b_id, args } = func.block(a_id).term.clone() {
            if b_id == a_id || b_id == entry || loop_header_blocks.contains(&b_id) {
                break;
            }

            let b_preds = match preds.get(&b_id) {
                Some(p) => p,
                None => break,
            };

            // Only merge if B has exactly one predecessor (A)
            if b_preds.len() == 1 && b_preds[0] == a_id {
                let b_params = func.block(b_id).params.clone();
                if b_params.len() != args.len() {
                    break;
                }

                // Substitute B's parameters with A's jump arguments across the function
                for (&param, &arg) in b_params.iter().zip(args.iter()) {
                    func.replace_all_uses(param, arg);
                }

                // Move instructions from B to A
                let b_insts = func.block(b_id).insts.clone();
                func.block_mut(a_id).insts.extend(b_insts);

                // Transfer B's terminator to A
                let b_term = func.block(b_id).term.clone();
                func.block_mut(a_id).term = b_term;

                // Update predecessor tracking for B's successor(s) to point to A
                match &func.block(a_id).term {
                    Terminator::Jump { target: c_id, .. } => {
                        if let Some(c_preds) = preds.get_mut(c_id) {
                            for p in c_preds.iter_mut() {
                                if *p == b_id {
                                    *p = a_id;
                                }
                            }
                        }
                    }
                    Terminator::Brif { then_block, else_block, .. } => {
                        if let Some(t_preds) = preds.get_mut(then_block) {
                            for p in t_preds.iter_mut() {
                                if *p == b_id {
                                    *p = a_id;
                                }
                            }
                        }
                        if let Some(e_preds) = preds.get_mut(else_block) {
                            for p in e_preds.iter_mut() {
                                if *p == b_id {
                                    *p = a_id;
                                }
                            }
                        }
                    }
                    _ => {}
                }

                // Remap any hoisted PreHeaderBoundsGuard anchored on B so it stays live on A.
                func.remap_preheader_bounds_guard_block(b_id, a_id);

                // Clear B and mark as dead return
                let dead_term = get_dead_block_terminator(func, &reachable);
                func.block_mut(b_id).insts.clear();
                func.block_mut(b_id).params.clear();
                func.block_mut(b_id).term = dead_term;
                reachable.remove(&b_id);

                changed = true;
            } else {
                break;
            }
        }
    }

    changed
}

pub(super) struct SimplifyParamMetadata {
    def_block: HashMap<ValueId, BlockId>,
    reachable: HashSet<BlockId>,
    incoming_edges: HashMap<BlockId, Vec<(BlockId, Vec<ValueId>)>>,
    use_counts: HashMap<ValueId, usize>,
}

pub(super) fn count_reachable_value_uses(
    func: &IrFunction,
    reachable: &HashSet<BlockId>,
) -> HashMap<ValueId, usize> {
    let mut use_counts: HashMap<ValueId, usize> = HashMap::new();
    for &b_id in reachable {
        let block = func.block(b_id);
        for &iv in block.insts() {
            if let Some(node) = func.node(iv) {
                for &op in node.operands() {
                    *use_counts.entry(op).or_insert(0) += 1;
                }
                if let Some(len) = node.operands.load_len().or_else(|| node.operands.store_len()) {
                    *use_counts.entry(len).or_insert(0) += 1;
                }
            }
        }
        match &block.term {
            Terminator::Jump { args, .. } => {
                for &a in args {
                    *use_counts.entry(a).or_insert(0) += 1;
                }
            }
            Terminator::Brif { cond, then_args, else_args, .. } => {
                *use_counts.entry(*cond).or_insert(0) += 1;
                for &a in then_args {
                    *use_counts.entry(a).or_insert(0) += 1;
                }
                for &a in else_args {
                    *use_counts.entry(a).or_insert(0) += 1;
                }
            }
            Terminator::Return { value: Some(v) } => {
                *use_counts.entry(*v).or_insert(0) += 1;
            }
            _ => {}
        }
    }
    use_counts
}

pub(super) fn collect_simplify_param_metadata(
    func: &IrFunction,
    entry: BlockId,
) -> SimplifyParamMetadata {
    let mut def_block: HashMap<ValueId, BlockId> = HashMap::new();
    for (bi, block) in func.blocks().iter().enumerate() {
        let b_id = BlockId(bi as u32);
        for &p in &block.params {
            def_block.insert(p, b_id);
        }
        for &iv in block.insts() {
            def_block.insert(iv, b_id);
        }
    }

    let (reachable, _) = compute_reachable_and_preds(func);
    let _ = entry;
    let mut incoming_edges: HashMap<BlockId, Vec<(BlockId, Vec<ValueId>)>> = HashMap::new();
    for &b_id in &reachable {
        let block = func.block(b_id);
        match &block.term {
            Terminator::Jump { target, args } => {
                if reachable.contains(target) {
                    incoming_edges.entry(*target).or_default().push((b_id, args.clone()));
                }
            }
            Terminator::Brif { then_block, then_args, else_block, else_args, .. } => {
                if reachable.contains(then_block) {
                    incoming_edges.entry(*then_block).or_default().push((b_id, then_args.clone()));
                }
                if reachable.contains(else_block) {
                    incoming_edges.entry(*else_block).or_default().push((b_id, else_args.clone()));
                }
            }
            _ => {}
        }
    }

    let use_counts = count_reachable_value_uses(func, &reachable);
    SimplifyParamMetadata { def_block, reachable, incoming_edges, use_counts }
}

pub(super) fn apply_pruned_block_params(
    func: &mut IrFunction,
    b_id: BlockId,
    mut params_to_prune: Vec<(usize, ValueId, Option<ValueId>)>,
) {
    let num_blocks = func.blocks().len();
    params_to_prune.sort_by_key(|(idx, _, _)| std::cmp::Reverse(*idx));

    for &(param_idx, param_val, replacement) in &params_to_prune {
        if let Some(rep) = replacement {
            func.replace_all_uses(param_val, rep);
        }
        func.block_mut(b_id).params.remove(param_idx);

        for i in 0..num_blocks {
            let block = func.block_mut(BlockId(i as u32));
            match &mut block.term {
                Terminator::Jump { target, args } => {
                    if *target == b_id && param_idx < args.len() {
                        args.remove(param_idx);
                    }
                }
                Terminator::Brif { then_block, then_args, else_block, else_args, .. } => {
                    if *then_block == b_id && param_idx < then_args.len() {
                        then_args.remove(param_idx);
                    }
                    if *else_block == b_id && param_idx < else_args.len() {
                        else_args.remove(param_idx);
                    }
                }
                _ => {}
            }
        }
    }
}

/// Simplifies and eliminates redundant block parameters and trivial phis across the CFG.
///
/// 1. Dead parameter elimination: If a block parameter is never used anywhere in the function
///    (outside trivial self-forwarding on loop backedges), it is pruned from the block and all
///    incoming edge argument lists.
/// 2. Invariant / trivial phi elimination: If all non-self incoming edge arguments for parameter
///    `p_k` of block `B` evaluate to the same value `V`, and `V` dominates `B`, all uses of
///    `p_k` are replaced with `V`, and `p_k` is pruned along with the incoming argument slots.
pub fn simplify_block_params(func: &mut IrFunction) -> bool {
    let num_blocks = func.blocks().len();
    if num_blocks < 2 {
        return false;
    }
    let entry = func.entry();

    let mut overall_changed = false;
    let mut changed = true;
    let mut iters = 0;

    while changed && iters < 32 {
        iters += 1;
        changed = false;

        let SimplifyParamMetadata { def_block, reachable, incoming_edges, use_counts } =
            collect_simplify_param_metadata(func, entry);
        let idom = crate::jit::opt::loops::compute_idom(func);

        for bi in 0..num_blocks {
            let b_id = BlockId(bi as u32);
            if b_id == entry || !reachable.contains(&b_id) {
                continue;
            }
            let b_params = func.block(b_id).params.clone();
            if b_params.is_empty() {
                continue;
            }
            let preds = match incoming_edges.get(&b_id) {
                Some(p)
                    if !p.is_empty() && p.iter().all(|(_, args)| args.len() == b_params.len()) =>
                {
                    p
                }
                _ => continue,
            };

            let mut params_to_prune: Vec<(usize, ValueId, Option<ValueId>)> = Vec::new();
            for (param_idx, &param_val) in b_params.iter().enumerate() {
                let incoming_vals: Vec<ValueId> =
                    preds.iter().map(|(_, args)| args[param_idx]).collect();
                let unique_non_self: HashSet<ValueId> =
                    incoming_vals.iter().copied().filter(|&v| v != param_val).collect();
                let total_uses = *use_counts.get(&param_val).unwrap_or(&0);
                let self_uses = incoming_vals.iter().filter(|&&v| v == param_val).count();

                if total_uses == self_uses {
                    params_to_prune.push((param_idx, param_val, None));
                    continue;
                }
                if unique_non_self.len() == 1 {
                    if let Some(&v) = unique_non_self.iter().next() {
                        let v_def_block = def_block
                            .get(&v)
                            .copied()
                            .or_else(|| func.const_value(v).map(|_| entry));
                        if v_def_block.is_some_and(|def_b| {
                            def_b != b_id && crate::jit::opt::loops::dominates(def_b, b_id, &idom)
                        }) {
                            params_to_prune.push((param_idx, param_val, Some(v)));
                        }
                    }
                }
            }

            if !params_to_prune.is_empty() {
                apply_pruned_block_params(func, b_id, params_to_prune);
                changed = true;
                overall_changed = true;
                break;
            }
        }
    }

    overall_changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jit::ir::{IrType, PushableOp};
    use crate::jit::ir_lower::lower_script_i32;

    #[test]
    fn test_fold_constant_branches_truthy_and_falsy() {
        let mut func = IrFunction::new();
        let entry = func.entry();
        let b_then = func.add_block();
        let b_else = func.add_block();

        let cond_true = func.push_const_i32(entry, 1);
        func.set_terminator(
            entry,
            Terminator::Brif {
                cond: cond_true,
                then_block: b_then,
                then_args: vec![],
                else_block: b_else,
                else_args: vec![],
            },
        );
        func.set_terminator(b_then, Terminator::Return { value: Some(cond_true) });
        func.set_terminator(b_else, Terminator::Return { value: None });

        assert!(fold_constant_branches(&mut func));
        match &func.block(entry).term {
            Terminator::Jump { target, .. } => assert_eq!(*target, b_then),
            _ => panic!("expected Jump to then_block"),
        }

        // Falsy condition branch folding
        let mut func_false = IrFunction::new();
        let entry_f = func_false.entry();
        let b_then_f = func_false.add_block();
        let b_else_f = func_false.add_block();

        let cond_false = func_false.push_const_i32(entry_f, 0);
        func_false.set_terminator(
            entry_f,
            Terminator::Brif {
                cond: cond_false,
                then_block: b_then_f,
                then_args: vec![],
                else_block: b_else_f,
                else_args: vec![],
            },
        );
        func_false.set_terminator(b_then_f, Terminator::Return { value: None });
        func_false.set_terminator(b_else_f, Terminator::Return { value: Some(cond_false) });

        assert!(fold_constant_branches(&mut func_false));
        match &func_false.block(entry_f).term {
            Terminator::Jump { target, .. } => assert_eq!(*target, b_else_f),
            _ => panic!("expected Jump to else_block"),
        }
    }

    #[test]
    fn test_eliminate_unreachable_blocks_clears_dead_code() {
        let mut func = IrFunction::new();
        let entry = func.entry();
        let reachable_b = func.add_block();
        let dead_b = func.add_block();

        let const_1 = func.push_const_i32(entry, 10);
        func.set_terminator(entry, Terminator::Jump { target: reachable_b, args: vec![] });
        func.set_terminator(reachable_b, Terminator::Return { value: Some(const_1) });

        // Dead block with instructions
        let dead_inst =
            func.push_inst(dead_b, PushableOp::AddI32, vec![const_1, const_1], IrType::I32);
        func.set_terminator(dead_b, Terminator::Return { value: Some(dead_inst) });

        assert!(!func.block(dead_b).insts().is_empty());
        assert!(eliminate_unreachable_blocks(&mut func));
        assert!(func.block(dead_b).insts().is_empty());
        assert!(matches!(func.block(dead_b).term, Terminator::Return { value: Some(_) }));
    }

    #[test]
    fn test_thread_jump_trampolines_with_args() {
        let mut func = IrFunction::new();
        let entry = func.entry();
        let trampoline = func.add_block();
        let final_dest = func.add_block();

        let c42 = func.push_const_i32(entry, 42);
        let p_tramp = func.add_block_param(trampoline, IrType::I32);
        let p_final = func.add_block_param(final_dest, IrType::I32);

        // entry jumps to trampoline with c42
        func.set_terminator(entry, Terminator::Jump { target: trampoline, args: vec![c42] });

        // trampoline forwards p_tramp to final_dest with no instructions
        func.set_terminator(
            trampoline,
            Terminator::Jump { target: final_dest, args: vec![p_tramp] },
        );

        func.set_terminator(final_dest, Terminator::Return { value: Some(p_final) });

        assert!(thread_jump_trampolines(&mut func));
        match &func.block(entry).term {
            Terminator::Jump { target, args } => {
                assert_eq!(*target, final_dest);
                assert_eq!(args.as_slice(), &[c42]);
            }
            _ => panic!("expected threaded jump to final_dest"),
        }
    }

    #[test]
    fn test_merge_single_predecessor_blocks() {
        let mut func = IrFunction::new();
        let entry = func.entry();
        let b = func.add_block();

        let c10 = func.push_const_i32(entry, 10);
        let param_b = func.add_block_param(b, IrType::I32);
        let add_in_b = func.push_inst(b, PushableOp::AddI32, vec![param_b, c10], IrType::I32);

        func.set_terminator(entry, Terminator::Jump { target: b, args: vec![c10] });
        func.set_terminator(b, Terminator::Return { value: Some(add_in_b) });

        assert!(merge_single_predecessor_blocks(&mut func));

        // Entry block should now contain add_in_b and terminate in Return
        assert!(func.block(entry).insts().contains(&add_in_b));
        match &func.block(entry).term {
            Terminator::Return { value } => assert_eq!(*value, Some(add_in_b)),
            _ => panic!("expected merged block to return add_in_b"),
        }
    }

    #[test]
    fn test_cfg_opt_full_pipeline_on_script() {
        let mut lowered =
            lower_script_i32("var x = 10; if (true) { x = x + 5; } else { x = x - 5; } x").unwrap();
        crate::jit::opt::optimize_function(&mut lowered.func);
        let blocks_with_insts =
            lowered.func.blocks().iter().filter(|b| !b.insts().is_empty()).count();
        assert!(blocks_with_insts <= 2, "optimized function should eliminate dead else branch");
    }

    #[test]
    fn test_simplify_block_params_dead_param() {
        let mut func = IrFunction::new();
        let entry = func.entry();
        let b = func.add_block();

        let c10 = func.push_const_i32(entry, 10);
        let c20 = func.push_const_i32(entry, 20);
        let p_used = func.add_block_param(b, IrType::I32);
        let _p_dead = func.add_block_param(b, IrType::I32);

        func.set_terminator(entry, Terminator::Jump { target: b, args: vec![c10, c20] });
        func.set_terminator(b, Terminator::Return { value: Some(p_used) });

        assert!(simplify_block_params(&mut func));
        assert_eq!(func.block(b).params.len(), 0); // single-pred also simplified p_used to c10
        match &func.block(entry).term {
            Terminator::Jump { target, args } => {
                assert_eq!(*target, b);
                assert!(args.is_empty());
            }
            _ => panic!("expected jump with pruned args"),
        }
        match &func.block(b).term {
            Terminator::Return { value } => assert_eq!(*value, Some(c10)),
            _ => panic!("expected return of c10"),
        }
    }

    #[test]
    fn test_simplify_block_params_trivial_phi() {
        let mut func = IrFunction::new();
        let entry = func.entry();
        let b_then = func.add_block();
        let b_else = func.add_block();
        let b_merge = func.add_block();

        let c10 = func.push_const_i32(entry, 10);
        let cond = func.push_const_i32(entry, 1);
        let p_merge = func.add_block_param(b_merge, IrType::I32);

        func.set_terminator(
            entry,
            Terminator::Brif {
                cond,
                then_block: b_then,
                then_args: vec![],
                else_block: b_else,
                else_args: vec![],
            },
        );
        func.set_terminator(b_then, Terminator::Jump { target: b_merge, args: vec![c10] });
        func.set_terminator(b_else, Terminator::Jump { target: b_merge, args: vec![c10] });
        func.set_terminator(b_merge, Terminator::Return { value: Some(p_merge) });

        assert!(simplify_block_params(&mut func));
        assert_eq!(func.block(b_merge).params.len(), 0);
        match &func.block(b_merge).term {
            Terminator::Return { value } => assert_eq!(*value, Some(c10)),
            _ => panic!("expected return c10"),
        }
    }
}
