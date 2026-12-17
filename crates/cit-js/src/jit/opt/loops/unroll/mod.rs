use super::*;

pub(super) fn compute_uniform_latch_step(
    func: &IrFunction,
    header: BlockId,
    loop_blocks: &HashSet<BlockId>,
    latches: &[BlockId],
    pidx: usize,
    hparam: ValueId,
) -> Option<i32> {
    let mut step_val: Option<i32> = None;
    for &latch in latches {
        let arm_slices: [Option<&[ValueId]>; 2] = match &func.block(latch).term {
            Terminator::Jump { target, args } if *target == header => [Some(args.as_slice()), None],
            Terminator::Brif { then_block, then_args, else_block, else_args, .. } => {
                let t = (*then_block == header).then_some(then_args.as_slice());
                let e = (*else_block == header).then_some(else_args.as_slice());
                if t.is_none() && e.is_none() {
                    return None;
                }
                [t, e]
            }
            _ => return None,
        };
        for latch_args in arm_slices.into_iter().flatten() {
            let &back_arg = latch_args.get(pidx)?;
            let (origin_param, step) =
                resolve_loop_param_alias(func, header, loop_blocks, back_arg)?;
            if origin_param != hparam || step == 0 {
                return None;
            }
            match step_val {
                None => step_val = Some(step),
                Some(s) if s == step => {}
                _ => return None,
            }
        }
    }
    step_val
}

pub(super) fn normalize_header_iv_cmp(
    cond_op: OpCode,
    cond_ops: &[ValueId],
    body_is_then: bool,
    hparam: ValueId,
) -> Option<(ValueId, OpCode)> {
    let (limit_val, raw_cmp_op) = if cond_ops[0] == hparam {
        (cond_ops[1], cond_op)
    } else if cond_ops[1] == hparam {
        // Swap condition: e.g. N > i is equivalent to i < N.
        let inverted_op = match cond_op {
            OpCode::CmpGtI32 => OpCode::CmpLtI32,
            OpCode::CmpGeI32 => OpCode::CmpLeI32,
            OpCode::CmpLtI32 => OpCode::CmpGtI32,
            OpCode::CmpLeI32 => OpCode::CmpGeI32,
            OpCode::CmpEqI32 => OpCode::CmpEqI32,
            OpCode::CmpNeI32 => OpCode::CmpNeI32,
            other => other,
        };
        (cond_ops[0], inverted_op)
    } else {
        return None;
    };

    // Normalize if body is on the else branch.
    let cmp_op = if body_is_then {
        raw_cmp_op
    } else {
        match raw_cmp_op {
            OpCode::CmpLtI32 => OpCode::CmpGeI32,
            OpCode::CmpLeI32 => OpCode::CmpGtI32,
            OpCode::CmpGtI32 => OpCode::CmpLeI32,
            OpCode::CmpGeI32 => OpCode::CmpLtI32,
            OpCode::CmpEqI32 => OpCode::CmpNeI32,
            OpCode::CmpNeI32 => OpCode::CmpEqI32,
            other => other,
        }
    };
    Some((limit_val, cmp_op))
}

pub(super) fn collect_derived_induction_variables(
    func: &IrFunction,
    header: BlockId,
    loop_blocks: &HashSet<BlockId>,
    latches: &[BlockId],
    pre_header_args: &[ValueId],
    bivs: &[LoopInductionVariable],
) -> Vec<LoopInductionVariable> {
    let header_params = &func.block(header).params;
    let mut derived_ivs = Vec::new();
    for (pidx, &hparam) in header_params.iter().enumerate() {
        let Some(&init_val) = pre_header_args.get(pidx) else {
            continue;
        };
        if bivs.iter().any(|iv| iv.param == hparam) {
            continue;
        }
        let Some(derived_step) =
            compute_uniform_latch_step(func, header, loop_blocks, latches, pidx, hparam)
        else {
            continue;
        };
        for biv in bivs {
            if derived_step.checked_rem(biv.step) == Some(0) {
                let Some(scale) = derived_step.checked_div(biv.step) else {
                    continue;
                };
                if scale != 0 {
                    derived_ivs.push(LoopInductionVariable {
                        param: hparam,
                        param_idx: pidx,
                        init_val,
                        step: derived_step,
                        limit_val: biv.limit_val,
                        cmp_op: biv.cmp_op,
                        scale,
                        offset: 0,
                        is_derived: true,
                    });
                    break;
                }
            }
        }
    }
    derived_ivs
}

pub(super) fn preheader_args_to_header(
    func: &IrFunction,
    pre_header: BlockId,
    header: BlockId,
) -> Option<&[ValueId]> {
    match &func.block(pre_header).term {
        Terminator::Jump { target, args } if *target == header => Some(args.as_slice()),
        Terminator::Brif { then_block, then_args, else_block, else_args, .. } => {
            match (*then_block == header, *else_block == header) {
                (true, true) => (then_args == else_args).then_some(then_args.as_slice()),
                (true, false) => Some(then_args.as_slice()),
                (false, true) => Some(else_args.as_slice()),
                (false, false) => None,
            }
        }
        _ => None,
    }
}

/// Identifies basic induction variables (BIVs) for a natural loop.
///
/// Returns all header parameters that:
/// 1. Receive an initial value from `pre_header`.
/// 2. Increment by a constant step on every back-edge (`AddI32` or `AddI32Ovf`).
/// 3. Are compared against a loop-invariant limit value in the header's branch terminator.
#[must_use]
pub fn analyze_loop_induction_variables(
    func: &IrFunction,
    header: BlockId,
    pre_header: BlockId,
    loop_blocks: &HashSet<BlockId>,
) -> Vec<LoopInductionVariable> {
    let mut ivs = Vec::new();

    // 1. Identify latches (blocks in loop_blocks that have an edge to header).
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
        return ivs;
    }

    // 2. Gather pre-header args to header.
    let Some(pre_header_args) = preheader_args_to_header(func, pre_header, header) else {
        return ivs;
    };

    // 3. Inspect header branch condition.
    let (cond, body_is_then) = match &func.block(header).term {
        Terminator::Brif { cond, then_block, else_block, .. } => {
            if loop_blocks.contains(then_block) && !loop_blocks.contains(else_block) {
                (*cond, true)
            } else if loop_blocks.contains(else_block) && !loop_blocks.contains(then_block) {
                (*cond, false)
            } else {
                return ivs;
            }
        }
        _ => return ivs,
    };

    let Some(cond_node) = func.node(cond) else {
        return ivs;
    };
    let cond_ops = cond_node.operands();
    if cond_ops.len() != 2 {
        return ivs;
    }

    let header_params = &func.block(header).params;
    for (pidx, &hparam) in header_params.iter().enumerate() {
        let Some(&init_val) = pre_header_args.get(pidx) else {
            continue;
        };
        let Some(step) =
            compute_uniform_latch_step(func, header, loop_blocks, &latches, pidx, hparam)
        else {
            continue;
        };
        let Some((limit_val, cmp_op)) =
            normalize_header_iv_cmp(cond_node.op, cond_ops, body_is_then, hparam)
        else {
            continue;
        };
        ivs.push(LoopInductionVariable {
            param: hparam,
            param_idx: pidx,
            init_val,
            step,
            limit_val,
            cmp_op,
            scale: 1,
            offset: 0,
            is_derived: false,
        });
    }

    // Second pass: scan remaining header parameters to map derived induction variables (e.g. k_derived = k * scale + offset).
    let derived_ivs = collect_derived_induction_variables(
        func,
        header,
        loop_blocks,
        &latches,
        pre_header_args,
        &ivs,
    );
    ivs.extend(derived_ivs);
    ivs
}

/// Traces a value back through block parameters and predecessor branches to find its compile-time constant value if invariant.
#[must_use]
pub fn resolve_const_value(func: &IrFunction, val: ValueId) -> Option<ConstValue> {
    let mut in_progress = HashSet::new();
    let mut memo = HashMap::new();
    resolve_const_value_helper(func, val, &mut in_progress, &mut memo)
}

pub(super) fn resolve_const_value_helper(
    func: &IrFunction,
    val: ValueId,
    in_progress: &mut HashSet<ValueId>,
    memo: &mut HashMap<ValueId, Option<ConstValue>>,
) -> Option<ConstValue> {
    if let Some(c) = func.const_value(val) {
        return Some(c);
    }
    if let Some(&cached) = memo.get(&val) {
        return cached;
    }
    if !in_progress.insert(val) {
        return None;
    }

    let mut res = None;
    // Check if val is a block parameter of some block
    for (bi, block) in func.blocks().iter().enumerate() {
        let b_id = BlockId(bi as u32);
        if let Some(pidx) = block.params.iter().position(|&p| p == val) {
            let mut incoming_res: Option<ConstValue> = None;
            let mut all_same = true;
            for pred_block in func.blocks() {
                let edges = match &pred_block.term {
                    Terminator::Jump { target, args } if *target == b_id => {
                        vec![args.as_slice()]
                    }
                    Terminator::Brif { then_block, then_args, else_block, else_args, .. } => {
                        let mut e = Vec::new();
                        if *then_block == b_id {
                            e.push(then_args.as_slice());
                        }
                        if *else_block == b_id {
                            e.push(else_args.as_slice());
                        }
                        e
                    }
                    _ => Vec::new(),
                };
                for args in edges {
                    if let Some(&arg) = args.get(pidx) {
                        if arg == val {
                            continue;
                        }
                        let arg_c = resolve_const_value_helper(func, arg, in_progress, memo);
                        if arg_c.is_none() {
                            all_same = false;
                            break;
                        }
                        match incoming_res {
                            None => incoming_res = arg_c,
                            Some(prev) if Some(prev) == arg_c => {}
                            _ => {
                                all_same = false;
                                break;
                            }
                        }
                    } else {
                        all_same = false;
                        break;
                    }
                }
                if !all_same {
                    break;
                }
            }
            if all_same && incoming_res.is_some() {
                res = incoming_res;
            }
            break;
        }
    }

    in_progress.remove(&val);
    memo.insert(val, res);
    res
}

/// Maximum constant trip count to fully unroll (restricted to small inner kernels).
pub const MAX_UNROLL_TRIP_COUNT: u32 = 8;
/// Maximum total instruction budget across all unrolled iterations of a loop.
pub const MAX_UNROLL_TOTAL_INSTS: usize = 384;

/// Computes the iteration trip count of a loop with constant initial value, step, and limit.
#[must_use]
pub fn compute_trip_count(init: i32, step: i32, limit: i32, cmp_op: OpCode) -> Option<u32> {
    if step == 0 {
        return None;
    }
    if step > 0 {
        let step = step as i64;
        let init = init as i64;
        let limit = limit as i64;
        match cmp_op {
            OpCode::CmpLtI32 => {
                if init >= limit {
                    Some(0)
                } else {
                    let diff = limit - init;
                    let count = (diff + step - 1) / step;
                    u32::try_from(count).ok()
                }
            }
            OpCode::CmpLeI32 => {
                if init > limit {
                    Some(0)
                } else {
                    let diff = limit - init;
                    let count = diff / step + 1;
                    u32::try_from(count).ok()
                }
            }
            OpCode::CmpNeI32 => {
                if init == limit {
                    Some(0)
                } else if init < limit && (limit - init) % step == 0 {
                    let count = (limit - init) / step;
                    u32::try_from(count).ok()
                } else {
                    None
                }
            }
            _ => None,
        }
    } else {
        let abs_step = (-step) as i64;
        let init = init as i64;
        let limit = limit as i64;
        match cmp_op {
            OpCode::CmpGtI32 => {
                if init <= limit {
                    Some(0)
                } else {
                    let diff = init - limit;
                    let count = (diff + abs_step - 1) / abs_step;
                    u32::try_from(count).ok()
                }
            }
            OpCode::CmpGeI32 => {
                if init < limit {
                    Some(0)
                } else {
                    let diff = init - limit;
                    let count = diff / abs_step + 1;
                    u32::try_from(count).ok()
                }
            }
            OpCode::CmpNeI32 => {
                if init == limit {
                    Some(0)
                } else if init > limit && (init - limit) % abs_step == 0 {
                    let count = (init - limit) / abs_step;
                    u32::try_from(count).ok()
                } else {
                    None
                }
            }
            _ => None,
        }
    }
}

/// Returns true if the CFG subgraph restricted to `body_blocks` is acyclic.
fn is_body_acyclic(func: &IrFunction, body_entry: BlockId, body_blocks: &HashSet<BlockId>) -> bool {
    let mut visited = HashSet::new();
    let mut in_stack = HashSet::new();

    fn dfs(
        func: &IrFunction,
        curr: BlockId,
        body_blocks: &HashSet<BlockId>,
        visited: &mut HashSet<BlockId>,
        in_stack: &mut HashSet<BlockId>,
    ) -> bool {
        visited.insert(curr);
        in_stack.insert(curr);
        let b = func.block(curr);
        let (succs, count) = match &b.term {
            Terminator::Jump { target, .. } => ([*target, *target], 1),
            Terminator::Brif { then_block, else_block, .. } => ([*then_block, *else_block], 2),
            _ => ([BlockId(0), BlockId(0)], 0),
        };
        for &succ in &succs[..count] {
            if body_blocks.contains(&succ) {
                if in_stack.contains(&succ) {
                    return false;
                }
                if !visited.contains(&succ) && !dfs(func, succ, body_blocks, visited, in_stack) {
                    return false;
                }
            }
        }
        in_stack.remove(&curr);
        true
    }

    dfs(func, body_entry, body_blocks, &mut visited, &mut in_stack)
}

/// Computes reverse post-order (RPO) traversal of body blocks starting at `body_entry`.
fn compute_body_rpo(
    func: &IrFunction,
    body_entry: BlockId,
    body_blocks: &HashSet<BlockId>,
) -> Vec<BlockId> {
    let mut visited = HashSet::new();
    let mut order = Vec::new();

    fn dfs(
        func: &IrFunction,
        curr: BlockId,
        body_blocks: &HashSet<BlockId>,
        visited: &mut HashSet<BlockId>,
        order: &mut Vec<BlockId>,
    ) {
        visited.insert(curr);
        let b = func.block(curr);
        let (succs, count) = match &b.term {
            Terminator::Jump { target, .. } => ([*target, *target], 1),
            Terminator::Brif { then_block, else_block, .. } => ([*then_block, *else_block], 2),
            _ => ([BlockId(0), BlockId(0)], 0),
        };
        for &succ in &succs[..count] {
            if body_blocks.contains(&succ) && !visited.contains(&succ) {
                dfs(func, succ, body_blocks, visited, order);
            }
        }
        order.push(curr);
    }

    dfs(func, body_entry, body_blocks, &mut visited, &mut order);
    order.reverse();
    order
}

/// Unifies multiple loop latches (or a branch latch) into a single unified latch block
/// jumping directly to `header` with incoming phi arguments.
fn unify_loop_latches(
    func: &mut IrFunction,
    header: BlockId,
    loop_blocks: &mut HashSet<BlockId>,
    latches: &[BlockId],
) -> BlockId {
    let header_params = func.block(header).params.clone();
    let param_types: Vec<IrType> = header_params.iter().map(|&p| func.value_type(p)).collect();
    let unified_latch = func.add_block();
    for param_ty in param_types {
        func.add_block_param(unified_latch, param_ty);
    }
    let unified_params = func.block(unified_latch).params.clone();
    func.set_terminator(unified_latch, Terminator::Jump { target: header, args: unified_params });

    for &b_id in latches {
        let term = &mut func.block_mut(b_id).term;
        match term {
            Terminator::Jump { target, .. } if *target == header => {
                *target = unified_latch;
            }
            Terminator::Brif { then_block, else_block, .. } => {
                if *then_block == header {
                    *then_block = unified_latch;
                }
                if *else_block == header {
                    *else_block = unified_latch;
                }
            }
            _ => {}
        }
    }
    loop_blocks.insert(unified_latch);
    unified_latch
}

mod clone;
mod nest;
pub use clone::*;
pub use nest::run_small_nest_unroll;
