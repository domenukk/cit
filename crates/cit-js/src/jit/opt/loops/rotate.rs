use super::*;

pub(super) fn validate_loop_rotation_cfg(
    func: &IrFunction,
    header: BlockId,
    loop_blocks: &HashSet<BlockId>,
    body_block: BlockId,
    exit_block: BlockId,
    h_insts_set: &HashSet<ValueId>,
    h_params_len: usize,
) -> Option<Vec<BlockId>> {
    let mut body_preds = 0usize;
    let mut exit_preds = 0usize;
    let mut latches: Vec<BlockId> = Vec::new();

    for bi in 0..func.blocks().len() {
        let b_id = BlockId(bi as u32);
        let b = func.block(b_id);
        if b_id != header {
            for &inst in &b.insts {
                if let Some(node) = func.node(inst) {
                    if node.operands().iter().any(|op| h_insts_set.contains(op)) {
                        return None;
                    }
                }
            }
            let uses_h_inst = match &b.term {
                Terminator::Jump { args, .. } => args.iter().any(|a| h_insts_set.contains(a)),
                Terminator::Brif { cond: c, then_args, else_args, .. } => {
                    h_insts_set.contains(c)
                        || then_args.iter().any(|a| h_insts_set.contains(a))
                        || else_args.iter().any(|a| h_insts_set.contains(a))
                }
                Terminator::Return { value } => value.is_some_and(|v| h_insts_set.contains(&v)),
                Terminator::EntryBail { .. } => false,
            };
            if uses_h_inst {
                return None;
            }
        }

        match &b.term {
            Terminator::Jump { target, args } => {
                if loop_blocks.contains(&b_id) && b_id != header && !loop_blocks.contains(target) {
                    return None;
                }
                if *target == body_block {
                    body_preds += 1;
                }
                if *target == exit_block {
                    exit_preds += 1;
                }
                if *target == header && loop_blocks.contains(&b_id) {
                    if args.len() != h_params_len {
                        return None;
                    }
                    latches.push(b_id);
                }
            }
            Terminator::Brif { then_block, else_block, .. } => {
                if loop_blocks.contains(&b_id)
                    && b_id != header
                    && (!loop_blocks.contains(then_block) || !loop_blocks.contains(else_block))
                {
                    return None;
                }
                if *then_block == body_block || *else_block == body_block {
                    body_preds += 1;
                }
                if *then_block == exit_block || *else_block == exit_block {
                    exit_preds += 1;
                }
                if loop_blocks.contains(&b_id) && (*then_block == header || *else_block == header) {
                    return None;
                }
            }
            _ => {}
        }
    }

    if body_preds != 1 || exit_preds != 1 || latches.is_empty() {
        return None;
    }
    Some(latches)
}

pub(super) fn duplicate_header_into_latches(
    func: &mut IrFunction,
    latches: Vec<BlockId>,
    h_params: &[ValueId],
    h_insts: &[ValueId],
    cond: ValueId,
    targets: (BlockId, BlockId, bool),
) {
    let (body_block, exit_block, body_is_then) = targets;
    for latch_b in latches {
        let l_args = match &func.block(latch_b).term {
            Terminator::Jump { args, .. } => args.clone(),
            _ => continue,
        };
        let mut val_map: FxHashMap<ValueId, ValueId> = FxHashMap::default();
        for (&p, &arg) in h_params.iter().zip(l_args.iter()) {
            val_map.insert(p, arg);
        }
        for &inst in h_insts {
            if let Some(node) = func.node(inst).cloned() {
                if node.op == OpCode::ConstI32 || node.op == OpCode::ConstF64 {
                    val_map.insert(inst, inst);
                } else {
                    let new_inst =
                        func.push_node(latch_b, &node, |v| *val_map.get(&v).unwrap_or(&v));
                    val_map.insert(inst, new_inst);
                }
            }
        }
        let latch_cond = *val_map.get(&cond).unwrap_or(&cond);
        let new_latch_term = if body_is_then {
            Terminator::Brif {
                cond: latch_cond,
                then_block: body_block,
                then_args: l_args.clone(),
                else_block: exit_block,
                else_args: l_args,
            }
        } else {
            Terminator::Brif {
                cond: latch_cond,
                then_block: exit_block,
                then_args: l_args.clone(),
                else_block: body_block,
                else_args: l_args,
            }
        };
        func.set_terminator(latch_b, new_latch_term);
    }
}

type RotatableHeaderBrif = (ValueId, BlockId, Vec<ValueId>, BlockId, Vec<ValueId>, bool);

pub(super) fn match_rotatable_header_brif(
    func: &IrFunction,
    header: BlockId,
    loop_blocks: &HashSet<BlockId>,
    h_insts_set: &HashSet<ValueId>,
) -> Option<RotatableHeaderBrif> {
    let (cond, body_block, body_args, exit_block, exit_args, body_is_then) =
        match &func.block(header).term {
            Terminator::Brif { cond, then_block, then_args, else_block, else_args } => {
                if loop_blocks.contains(then_block) && !loop_blocks.contains(else_block) {
                    (*cond, *then_block, then_args.clone(), *else_block, else_args.clone(), true)
                } else if loop_blocks.contains(else_block) && !loop_blocks.contains(then_block) {
                    (*cond, *else_block, else_args.clone(), *then_block, then_args.clone(), false)
                } else {
                    return None;
                }
            }
            _ => return None,
        };
    if body_block == header || exit_block == header || body_block == exit_block {
        return None;
    }
    if body_args.len() != func.block(body_block).params.len()
        || exit_args.len() != func.block(exit_block).params.len()
        || body_args.iter().any(|a| h_insts_set.contains(a))
        || exit_args.iter().any(|a| h_insts_set.contains(a))
    {
        return None;
    }
    Some((cond, body_block, body_args, exit_block, exit_args, body_is_then))
}

fn forward_unique_pred_target_params(
    func: &mut IrFunction,
    target_block: BlockId,
    edge_args: &[ValueId],
) {
    if edge_args.is_empty() {
        return;
    }
    let old_params = std::mem::take(&mut func.block_mut(target_block).params);
    for (&p, &arg) in old_params.iter().zip(edge_args.iter()) {
        if p != arg {
            func.replace_all_uses(p, arg);
        }
    }
}

pub(super) fn remap_rotated_header_params(
    func: &mut IrFunction,
    header: BlockId,
    loop_blocks: &HashSet<BlockId>,
    body_block: BlockId,
    exit_block: BlockId,
    h_params: &[ValueId],
) {
    // 5. Create parameters on body_block and exit_block corresponding to h_params.
    let mut b_params = Vec::with_capacity(h_params.len());
    let mut e_params = Vec::with_capacity(h_params.len());
    for &p in h_params {
        let ty = func.value_type(p);
        b_params.push(func.add_block_param(body_block, ty));
        e_params.push(func.add_block_param(exit_block, ty));
    }

    // 6. Replace uses of h_params in loop_blocks \ {header} with b_params,
    //    and in all blocks outside loop_blocks with e_params.
    for bi in 0..func.blocks().len() {
        let b_id = BlockId(bi as u32);
        if b_id == header {
            continue;
        }
        let replacements = if loop_blocks.contains(&b_id) { &b_params } else { &e_params };
        for (&p, &rep) in h_params.iter().zip(replacements.iter()) {
            func.replace_all_uses_in_block(b_id, p, rep);
        }
    }
}

/// Rotates a natural loop from while-style (header condition at top) to do-while style
/// (condition duplicated into latches, body becomes the loop header).
///
/// Eliminates the unconditional back-edge jump instruction from the loop body,
/// allowing straight-line fall-through and a single conditional back-edge branch.
pub(super) fn try_rotate_loop(func: &mut IrFunction, lp: &NaturalLoop) -> bool {
    let header = lp.header;
    if header == func.entry() {
        return false;
    }
    let loop_blocks = &lp.blocks;

    // 1. Header instructions must be small (<= 4) and pure.
    let h_insts = func.block(header).insts.clone();
    if h_insts.is_empty() || h_insts.len() > 4 {
        return false;
    }
    for &inst in &h_insts {
        let Some(node) = func.node(inst) else {
            return false;
        };
        if crate::jit::ir::effect_of(node.op) != crate::jit::ir::Effect::Pure {
            return false;
        }
    }

    // 2. Match rotatable header Brif (allowing single-pred body/exit edge args not defined in header).
    let h_insts_set: HashSet<ValueId> = h_insts.iter().copied().collect();
    let Some((cond, body_block, body_args, exit_block, exit_args, body_is_then)) =
        match_rotatable_header_brif(func, header, loop_blocks, &h_insts_set)
    else {
        return false;
    };

    // 3. Verify that no instruction defined in `header` (other than `header.params`)
    //    is used in any block outside `header`, and `header` is the sole pred of body & exit.
    let h_params = func.block(header).params.clone();
    let Some(latches) = validate_loop_rotation_cfg(
        func,
        header,
        loop_blocks,
        body_block,
        exit_block,
        &h_insts_set,
        h_params.len(),
    ) else {
        return false;
    };

    forward_unique_pred_target_params(func, body_block, &body_args);
    forward_unique_pred_target_params(func, exit_block, &exit_args);
    remap_rotated_header_params(func, header, loop_blocks, body_block, exit_block, &h_params);

    // 7. Update header terminator to forward h_params to body_block and exit_block.
    let (then_b, else_b) =
        if body_is_then { (body_block, exit_block) } else { (exit_block, body_block) };
    func.set_terminator(
        header,
        Terminator::Brif {
            cond,
            then_block: then_b,
            then_args: h_params.clone(),
            else_block: else_b,
            else_args: h_params.clone(),
        },
    );

    // 8. For each latch L, clone header instructions using L's jump args (now mapped to b_params)
    //    and replace L's Jump with Brif to body_block / exit_block.
    duplicate_header_into_latches(
        func,
        latches,
        &h_params,
        &h_insts,
        cond,
        (body_block, exit_block, body_is_then),
    );

    true
}

/// Rotates natural loops in `func` into do-while form.
pub fn run_loop_rotation(func: &mut IrFunction) -> bool {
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
        // Rotate innermost loops first
        loops.sort_by_key(|lp| lp.blocks.len());
        let mut pass_changed = false;
        for lp in &loops {
            if try_rotate_loop(func, lp) {
                crate::jit::opt::cfg::run_cfg_opt(func);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jit::ir::{IrFunction, IrType, PushableOp};

    /// Builds `entry` (allocates `arr[5]`) + a `header`/`body`/`exit` counted loop
    /// that reads `arr[i]` and sums it every iteration. The base `arr` is defined
    /// in the entry (the loop pre-header) and never mutated in the loop, so it is
    /// loop-invariant. When `gc_in_body` is set, an extra `Alloc` (a MayGC op) is
    /// emitted inside the loop body to exercise the fail-closed GC gate.
    fn build_read_loop(gc_in_body: bool) -> (IrFunction, ValueId) {
        let mut f = IrFunction::new();
        let entry = f.entry();
        let count = f.push_const_i32(entry, 5);
        let arr = f.push_inst(entry, PushableOp::Alloc, vec![count], IrType::Val);
        let len = f.push_const_i32(entry, 5);
        let s0 = f.push_const_i32(entry, 0);
        let i0 = f.push_const_i32(entry, 0);

        let header = f.add_block();
        let hs = f.add_block_param(header, IrType::I32);
        let hi = f.add_block_param(header, IrType::I32);
        f.set_terminator(entry, Terminator::Jump { target: header, args: vec![s0, i0] });

        let n = f.push_const_i32(header, 5);
        let cond = f.push_inst(header, PushableOp::CmpLtI32, vec![hi, n], IrType::Bool);
        let body = f.add_block();
        let exit = f.add_block();
        let bs = f.add_block_param(body, IrType::I32);
        let bi = f.add_block_param(body, IrType::I32);
        let es = f.add_block_param(exit, IrType::I32);
        let _ei = f.add_block_param(exit, IrType::I32);
        f.set_terminator(
            header,
            Terminator::Brif {
                cond,
                then_block: body,
                then_args: vec![hs, hi],
                else_block: exit,
                else_args: vec![hs, hi],
            },
        );

        let elem = f.build_checked_load(body, arr, bi, len, IrType::I32);
        let s2 = f.push_inst(body, PushableOp::AddI32, vec![bs, elem], IrType::I32);
        if gc_in_body {
            // A relocation-capable op inside the loop must defeat pinning.
            let _ = f.push_inst(body, PushableOp::Alloc, vec![count], IrType::Val);
        }
        let one = f.push_const_i32(body, 1);
        let i2 = f.push_inst(body, PushableOp::AddI32, vec![bi, one], IrType::I32);
        f.set_terminator(body, Terminator::Jump { target: header, args: vec![s2, i2] });
        f.set_terminator(exit, Terminator::Return { value: Some(es) });
        (f, arr)
    }

    #[test]
    fn invariant_array_base_is_pinned_in_read_loop() {
        let (f, arr) = build_read_loop(false);
        let pins = analyze_invariant_base_pins(&f);
        assert_eq!(
            pins.len(),
            1,
            "the single loop-invariant array base must be pinned exactly once"
        );
        let pin = &pins[0];
        assert_eq!(pin.origin, arr, "the pinned origin must be the array base");
        assert!(pin.use_count >= 1, "the base is read at least once in the loop");
        assert!(pin.aliases.contains(&pin.origin), "the origin must be one of its own aliases");
    }

    #[test]
    fn gc_capable_loop_is_not_pinned_fail_closed() {
        let (f, _arr) = build_read_loop(true);
        let pins = analyze_invariant_base_pins(&f);
        assert!(
            pins.is_empty(),
            "a loop containing a MayGC op must yield NO pins (fail-closed): {pins:?}"
        );
    }

    #[test]
    fn test_loop_unrolling_complete_flattening() {
        let (mut f, _arr) = build_read_loop(false);
        assert_eq!(find_natural_loops(&f, &compute_idom(&f)).len(), 1);
        let unrolled = run_loop_unroll(&mut f);
        assert!(unrolled, "loop with constant trip count 5 must be unrolled");
        let loops_after = find_natural_loops(&f, &compute_idom(&f));
        assert!(loops_after.is_empty(), "after unrolling, no natural loops remain");
    }

    #[test]
    fn test_loop_unrolling_zero_trip_count() {
        let mut f = IrFunction::new();
        let entry = f.entry();
        let s0 = f.push_const_i32(entry, 42);
        let i0 = f.push_const_i32(entry, 10);
        let header = f.add_block();
        let hs = f.add_block_param(header, IrType::I32);
        let hi = f.add_block_param(header, IrType::I32);
        f.set_terminator(entry, Terminator::Jump { target: header, args: vec![s0, i0] });

        let limit = f.push_const_i32(header, 5);
        let cond = f.push_inst(header, PushableOp::CmpLtI32, vec![hi, limit], IrType::Bool);
        let body = f.add_block();
        let exit = f.add_block();
        let bs = f.add_block_param(body, IrType::I32);
        let bi = f.add_block_param(body, IrType::I32);
        let es = f.add_block_param(exit, IrType::I32);
        let _ei = f.add_block_param(exit, IrType::I32);
        f.set_terminator(
            header,
            Terminator::Brif {
                cond,
                then_block: body,
                then_args: vec![hs, hi],
                else_block: exit,
                else_args: vec![hs, hi],
            },
        );
        let one = f.push_const_i32(body, 1);
        let i_next = f.push_inst(body, PushableOp::AddI32, vec![bi, one], IrType::I32);
        f.set_terminator(body, Terminator::Jump { target: header, args: vec![bs, i_next] });
        f.set_terminator(exit, Terminator::Return { value: Some(es) });

        let unrolled = run_loop_unroll(&mut f);
        assert!(unrolled, "zero-trip loop must be unrolled");
        let loops_after = find_natural_loops(&f, &compute_idom(&f));
        assert!(loops_after.is_empty());
    }

    #[test]
    fn test_compute_trip_count_exhaustive() {
        // CmpLtI32 (positive step)
        assert_eq!(compute_trip_count(0, 1, 3, OpCode::CmpLtI32), Some(3));
        assert_eq!(compute_trip_count(0, 1, 0, OpCode::CmpLtI32), Some(0));
        assert_eq!(compute_trip_count(5, 1, 3, OpCode::CmpLtI32), Some(0));
        assert_eq!(compute_trip_count(0, 2, 5, OpCode::CmpLtI32), Some(3)); // 0, 2, 4
                                                                            // CmpLeI32 (positive step)
        assert_eq!(compute_trip_count(0, 1, 3, OpCode::CmpLeI32), Some(4)); // 0, 1, 2, 3
        assert_eq!(compute_trip_count(0, 1, 0, OpCode::CmpLeI32), Some(1)); // 0
        assert_eq!(compute_trip_count(5, 1, 3, OpCode::CmpLeI32), Some(0));
        // CmpGtI32 (negative step)
        assert_eq!(compute_trip_count(3, -1, 0, OpCode::CmpGtI32), Some(3)); // 3, 2, 1
        assert_eq!(compute_trip_count(0, -1, 0, OpCode::CmpGtI32), Some(0));
        assert_eq!(compute_trip_count(0, -1, 3, OpCode::CmpGtI32), Some(0));
        // CmpGeI32 (negative step)
        assert_eq!(compute_trip_count(3, -1, 0, OpCode::CmpGeI32), Some(4)); // 3, 2, 1, 0
        assert_eq!(compute_trip_count(0, -1, 0, OpCode::CmpGeI32), Some(1)); // 0
                                                                             // CmpNeI32
        assert_eq!(compute_trip_count(0, 1, 5, OpCode::CmpNeI32), Some(5));
        assert_eq!(compute_trip_count(5, -1, 0, OpCode::CmpNeI32), Some(5));
        assert_eq!(compute_trip_count(0, 1, 0, OpCode::CmpNeI32), Some(0));
    }

    /// R1 must actually engage on its target workload: the DSP typed-array FIR
    /// kernel carries loop-invariant array bases through the hot inner loop. This
    /// lowers the real benchmark source and confirms the analysis pins at least
    /// one base somewhere in the program (top-level function or a callee body).
    #[test]
    fn dsp_typed_array_kernel_engages_pinning() {
        use crate::jit::ir_lower::lower_script_i32;
        const DSP_SRC: &str = include_str!("../../../../benches/js_suite/19_typed_arrays_dsp.js");
        let lowered = lower_script_i32(DSP_SRC).expect("DSP benchmark lowers to Tier-1 IR");
        let total_pins: usize = std::iter::once(&lowered.func)
            .chain(lowered.callees.values())
            .map(|f| analyze_invariant_base_pins(f).len())
            .sum();
        assert!(
            total_pins >= 1,
            "the DSP FIR kernel must expose at least one loop-invariant base pin, \
             otherwise R1 has no effect on its target benchmark (found {total_pins})"
        );
    }

    #[test]
    fn test_unroll_array_swap_script() {
        use crate::differential::{with_native_tier, NativeTier};
        use crate::value::NormValue;
        let src = r#"
            let a = [10, 20, 30, 40, 50];
            let b = [100, 200, 300, 400, 500];
            for (let i = 0; i < 5; i++) {
                let tmp = a[i] >>> 1;
                a[i] = b[i] << 1;
                b[i] = tmp;
            }
            a[0] + a[1] + a[2] + a[3] + a[4] + b[0] + b[1] + b[2] + b[3] + b[4];
        "#;
        let t2_res = with_native_tier(src, NativeTier::Tier2Cranelift, |call| call());
        assert!(matches!(t2_res, Some(Some(NormValue::Number(n))) if (n - 3075.0).abs() < 1e-6));
    }

    #[test]
    fn test_dijkstra_parity() {
        use crate::differential::{with_native_tier, NativeTier};
        use crate::value::NormValue;
        const SRC: &str = include_str!("../../../../benches/js_suite/08_dijkstra.js");
        let t2_res = with_native_tier(SRC, NativeTier::Tier2Cranelift, |call| call());
        assert!(matches!(t2_res, Some(Some(NormValue::Number(n))) if (n - 24.0).abs() < 1e-6));
    }
}
