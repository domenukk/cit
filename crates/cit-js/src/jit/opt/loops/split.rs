//! Boundary-prefix index-set loop splitting and sliding-window scalar promotion (`opt::loops::split`).
//!
//! 1. [`run_boundary_prefix_loop_split`]: Splits innermost counted `step == 1` loops `[init, end)`
//!    containing monotonic lower-bound boundary checks (`i >= K`, `i - K >= 0`, `i > K - 1`, etc.,
//!    with `0 < K - init <= MAX_UNROLL_TRIP_COUNT`) into a short boundary prefix `[init, K_max)`
//!    (eligible for exact constant-trip unrolling) followed by a branch-free steady-state loop
//!    `[K_max, end)` where every `i - k` access is statically proven `>= 0` (`InBounds`) with zero
//!    internal branches.
//! 2. [`run_sliding_window_load_promotion`]: In store-free single-body counted `step == 1` loops
//!    reading a contiguous lag window `arr[i], arr[i - 1], ..., arr[i - D]` (`1 <= D <= 7`),
//!    promotes `arr[i - 1..=D]` to loop-carried SSA shift registers initialized once in the
//!    preheader so each iteration issues only a single `arr[i]` load while preserving exact
//!    IEEE-754 floating-point bit patterns (`-0.0`, `NaN`) and operation ordering.

use super::*;
use crate::jit::ir::PushableOp;

const MAX_SPLIT_LOOP_INSTS: usize = 96;
const MIN_STEADY_STATE_TRIPS: i64 = 2;
const MAX_GUARD_IV_OFFSET: i32 = 1024;
const MAX_SLIDING_WINDOW_LAG: i32 = 7;

fn extract_positive_mod_const(func: &IrFunction, val: ValueId) -> Option<i32> {
    if let Some(c) = func.const_value(val) {
        return match c {
            ConstValue::F64(f) if f >= 2.0 && f.fract() == 0.0 && f <= f64::from(i32::MAX) => {
                Some(f as i32)
            }
            ConstValue::I32(i) if i >= 2 => Some(i),
            _ => None,
        };
    }
    let n = func.node(val)?;
    if n.op == OpCode::I32ToF64 && n.operands().len() == 1 {
        if let Some(ConstValue::I32(i)) = func.const_value(n.operands()[0]) {
            if i >= 2 {
                return Some(i);
            }
        }
    }
    None
}

fn find_single_wrap_modulo_on_iv(
    func: &IrFunction,
    header: BlockId,
    loop_blocks: &HashSet<BlockId>,
    iv_param: ValueId,
    init_c: i32,
    end_c: i32,
) -> Option<(i32, Vec<ValueId>)> {
    if init_c < 0 {
        return None;
    }
    let mut target_mod: Option<i32> = None;
    let mut mod_to_i32_insts: Vec<ValueId> = Vec::new();
    for &b_id in loop_blocks {
        for &inst in &func.block(b_id).insts {
            let Some(n) = func.node(inst) else { continue };
            if !matches!(n.op, OpCode::F64ToInt32 | OpCode::F64ToI32) || n.operands().len() != 1 {
                continue;
            }
            let Some(mn) = func.node(n.operands()[0]) else { continue };
            if mn.op != OpCode::ModF64 || mn.operands().len() != 2 {
                continue;
            }
            let Some(xn) = func.node(mn.operands()[0]) else { continue };
            if xn.op != OpCode::I32ToF64
                || xn.operands().len() != 1
                || resolve_loop_param_alias(func, header, loop_blocks, xn.operands()[0])
                    != Some((iv_param, 0))
            {
                continue;
            }
            let Some(m_c) = extract_positive_mod_const(func, mn.operands()[1]) else {
                continue;
            };
            if init_c >= m_c || end_c <= m_c || i64::from(end_c) > 2 * i64::from(m_c) {
                continue;
            }
            if target_mod.is_none_or(|prev| prev == m_c) {
                target_mod = Some(m_c);
                mod_to_i32_insts.push(inst);
            }
        }
    }
    target_mod.map(|m| (m, mod_to_i32_insts))
}

fn iv_used_only_for_ctl_and_mod(
    func: &IrFunction,
    header: BlockId,
    loop_blocks: &HashSet<BlockId>,
    iv_param: ValueId,
) -> bool {
    let reachable = compute_reachable_blocks(func);
    for &b_id in &reachable {
        if loop_blocks.contains(&b_id) {
            continue;
        }
        let blk = func.block(b_id);
        let used_inst = blk
            .insts
            .iter()
            .any(|&i| func.node(i).is_some_and(|n| n.operands().contains(&iv_param)));
        let used_term = match &blk.term {
            Terminator::Jump { args, .. } => args.contains(&iv_param),
            Terminator::Brif { cond, then_args, else_args, .. } => {
                *cond == iv_param || then_args.contains(&iv_param) || else_args.contains(&iv_param)
            }
            Terminator::Return { value } => *value == Some(iv_param),
            Terminator::EntryBail { .. } => false,
        };
        if used_inst || used_term {
            return false;
        }
    }
    let hdr_cond = match &func.block(header).term {
        Terminator::Brif { cond, then_block, then_args, else_args, .. } => {
            let exit_args = if loop_blocks.contains(then_block) {
                if then_args.contains(&iv_param) {
                    return false;
                }
                else_args
            } else {
                if else_args.contains(&iv_param) {
                    return false;
                }
                then_args
            };
            if exit_args.contains(&iv_param) {
                return false;
            }
            Some(*cond)
        }
        _ => return false,
    };
    for &b_id in loop_blocks {
        let blk = func.block(b_id);
        if b_id != header {
            let term_uses = match &blk.term {
                Terminator::Jump { args, .. } => args.contains(&iv_param),
                Terminator::Brif { cond, then_args, else_args, .. } => {
                    *cond == iv_param
                        || then_args.contains(&iv_param)
                        || else_args.contains(&iv_param)
                }
                Terminator::Return { value } => *value == Some(iv_param),
                Terminator::EntryBail { .. } => false,
            };
            if term_uses {
                return false;
            }
        }
        for &inst in &blk.insts {
            let Some(n) = func.node(inst) else { continue };
            if !n.operands().contains(&iv_param) {
                continue;
            }
            let ok = Some(inst) == hdr_cond
                || (n.op == OpCode::I32ToF64 && n.operands() == [iv_param])
                || (matches!(n.op, OpCode::AddI32 | OpCode::AddI32Ovf)
                    && n.operands().len() == 2
                    && ((n.operands()[0] == iv_param
                        && func.const_value(n.operands()[1]) == Some(ConstValue::I32(1)))
                        || (n.operands()[1] == iv_param
                            && func.const_value(n.operands()[0]) == Some(ConstValue::I32(1)))));
            if !ok {
                return false;
            }
        }
    }
    true
}

fn find_step1_const_biv(
    func: &IrFunction,
    lp: &NaturalLoop,
    max_insts: usize,
) -> Option<(LoopInductionVariable, i32, i32)> {
    let total_insts: usize = lp.blocks.iter().map(|&b| func.block(b).insts.len()).sum();
    if total_insts > max_insts {
        return None;
    }
    let (preheader, _) = find_unique_jump_preheader_and_latches(func, lp.header, &lp.blocks)?;
    let ivs = analyze_loop_induction_variables(func, lp.header, preheader, &lp.blocks);
    let iv = ivs.into_iter().find(|v| !v.is_derived && v.step == 1 && v.scale == 1)?;
    let ConstValue::I32(init_c) = resolve_const_value(func, iv.init_val)? else { return None };
    let ConstValue::I32(lim_c) = resolve_const_value(func, iv.limit_val)? else { return None };
    let end_c = match iv.cmp_op {
        OpCode::CmpLtI32 => lim_c,
        OpCode::CmpLeI32 if lim_c < i32::MAX => lim_c + 1,
        _ => return None,
    };
    (init_c >= 0 && end_c > init_c).then_some((iv, init_c, end_c))
}

fn redirect_header_exit_to_split_loop(
    func: &mut IrFunction,
    header: BlockId,
    loop_blocks: &HashSet<BlockId>,
    (iv_param, iv_param_idx): (ValueId, usize),
    (split_limit_val, next_init_val): (ValueId, ValueId),
    next_header: BlockId,
) {
    let first_cond =
        func.push_binary(header, PushableOp::CmpLtI32, iv_param, split_limit_val, IrType::Bool);
    let to_next_args: Vec<ValueId> = func
        .block(header)
        .params
        .iter()
        .enumerate()
        .map(|(idx, &p)| if idx == iv_param_idx { next_init_val } else { p })
        .collect();
    if let Terminator::Brif { then_block, then_args, else_block, else_args, .. } =
        func.block(header).term.clone()
    {
        let (body_b, body_args) = if loop_blocks.contains(&then_block) {
            (then_block, then_args)
        } else {
            (else_block, else_args)
        };
        func.set_terminator(
            header,
            Terminator::Brif {
                cond: first_cond,
                then_block: body_b,
                then_args: body_args,
                else_block: next_header,
                else_args: to_next_args,
            },
        );
    }
}

fn rebind_dominated_exit_header_params(
    func: &mut IrFunction,
    header: BlockId,
    next_header: BlockId,
    loop_blocks: &HashSet<BlockId>,
    idom: &FxHashMap<BlockId, BlockId>,
    orig_block_count: usize,
) {
    let old_h_params = func.block(header).params.clone();
    let new_h_params = func.block(next_header).params.clone();
    for bi in 0..orig_block_count {
        let b_id = BlockId(bi as u32);
        if !loop_blocks.contains(&b_id) && dominates(header, b_id, idom) {
            for (&old_p, &new_p) in old_h_params.iter().zip(new_h_params.iter()) {
                func.replace_all_uses_in_block(b_id, old_p, new_p);
            }
        }
    }
}

fn try_split_modulo_wrap_loop(
    func: &mut IrFunction,
    lp: &NaturalLoop,
    idom: &FxHashMap<BlockId, BlockId>,
) -> bool {
    let header = lp.header;
    if lp.blocks.len() < 2 {
        return false;
    }
    let Some((iv, init_c, end_c)) = find_step1_const_biv(func, lp, MAX_SPLIT_LOOP_INSTS) else {
        return false;
    };
    let Some((mod_c, mod_insts)) =
        find_single_wrap_modulo_on_iv(func, header, &lp.blocks, iv.param, init_c, end_c)
    else {
        return false;
    };
    if !loop_body_values_stay_internal(func, header, &lp.blocks, idom) {
        return false;
    }
    let can_rebase_tail = iv_used_only_for_ctl_and_mod(func, header, &lp.blocks, iv.param);
    let mut sorted_blocks: Vec<BlockId> = lp.blocks.iter().copied().collect();
    sorted_blocks.sort_by_key(|b| b.0);
    let orig_block_count = func.blocks().len();
    let empty_folds = HashMap::new();
    let (tail_header, val_map) =
        clone_steady_state_loop_with_map(func, header, &sorted_blocks, &empty_folds);
    rebind_dominated_exit_header_params(
        func,
        header,
        tail_header,
        &lp.blocks,
        idom,
        orig_block_count,
    );
    let mod_const = func.get_or_create_const_i32(mod_c);
    for &old_mi in &mod_insts {
        for &lb in &lp.blocks {
            func.replace_all_uses_in_block(lb, old_mi, iv.param);
        }
    }
    let tail_iv = func.block(tail_header).params[iv.param_idx];
    let (tail_init_val, replacement_iv) = if can_rebase_tail {
        let zero_c = func.get_or_create_const_i32(0);
        let tail_len_c = func.get_or_create_const_i32(end_c - mod_c);
        let tail_cond =
            func.push_binary(tail_header, PushableOp::CmpLtI32, tail_iv, tail_len_c, IrType::Bool);
        if let Terminator::Brif { ref mut cond, .. } = func.block_mut(tail_header).term {
            *cond = tail_cond;
        }
        (zero_c, tail_iv)
    } else {
        let sub =
            func.push_binary(tail_header, PushableOp::SubI32, tail_iv, mod_const, IrType::I32);
        (mod_const, sub)
    };
    for &old_mi in &mod_insts {
        if let Some(&new_mi) = val_map.get(&old_mi) {
            for bi in orig_block_count..func.blocks().len() {
                func.replace_all_uses_in_block(BlockId(bi as u32), new_mi, replacement_iv);
            }
        }
    }
    redirect_header_exit_to_split_loop(
        func,
        header,
        &lp.blocks,
        (iv.param, iv.param_idx),
        (mod_const, tail_init_val),
        tail_header,
    );
    true
}

/// Splits counted `step == 1` loops `[init, end)` computing `iv % M` with `0 <= init < M < end <= 2*M`
/// into exact division-free sub-ranges `[init, M)` (`iv`) and `[M, end)` (`iv - M`).
pub fn run_modulo_wrap_loop_split(func: &mut IrFunction) -> bool {
    if func.blocks().len() < 3 {
        return false;
    }
    let idom = compute_idom(func);
    let loops = find_natural_loops(func, &idom);
    for lp in &loops {
        let has_inner =
            loops.iter().any(|o| o.header != lp.header && lp.blocks.contains(&o.header));
        if !has_inner && try_split_modulo_wrap_loop(func, lp, &idom) {
            return true;
        }
    }
    false
}

fn find_unique_jump_preheader_and_latches(
    func: &IrFunction,
    header: BlockId,
    loop_blocks: &HashSet<BlockId>,
) -> Option<(BlockId, Vec<BlockId>)> {
    let mut preheader = None;
    let mut latches = Vec::new();
    for (bi, blk) in func.blocks().iter().enumerate() {
        let b_id = BlockId(bi as u32);
        let in_loop = loop_blocks.contains(&b_id);
        match &blk.term {
            Terminator::Jump { target, .. } if *target == header => {
                if in_loop {
                    if b_id == header {
                        return None;
                    }
                    latches.push(b_id);
                } else {
                    if preheader.is_some() {
                        return None;
                    }
                    preheader = Some(b_id);
                }
            }
            Terminator::Brif { then_block, else_block, .. }
                if *then_block == header || *else_block == header =>
            {
                if in_loop || *then_block == *else_block || preheader.is_some() {
                    return None;
                }
                preheader = Some(b_id);
            }
            _ => {}
        }
        if in_loop && b_id != header {
            let exits = match &blk.term {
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
    }
    if latches.is_empty() {
        return None;
    }
    Some((preheader?, latches))
}

fn find_unique_jump_preheader_and_latch(
    func: &IrFunction,
    header: BlockId,
    loop_blocks: &HashSet<BlockId>,
) -> Option<(BlockId, BlockId)> {
    let (ph, latches) = find_unique_jump_preheader_and_latches(func, header, loop_blocks)?;
    let [latch] = latches.as_slice() else { return None };
    Some((ph, *latch))
}

fn match_iv_lower_bound_guard(
    func: &IrFunction,
    header: BlockId,
    loop_blocks: &HashSet<BlockId>,
    (iv_param, end_c): (ValueId, i32),
    cond_id: ValueId,
) -> Option<(i32, bool)> {
    let node = func.node(cond_id)?;
    let ops = node.operands();
    if ops.len() != 2 {
        return None;
    }
    let (cmp_op, lhs, rhs_const) = if let Some(ConstValue::I32(c)) = func.const_value(ops[1]) {
        (node.op, ops[0], c)
    } else if let Some(ConstValue::I32(c)) = func.const_value(ops[0]) {
        let swapped = match node.op {
            OpCode::CmpLeI32 => OpCode::CmpGeI32,
            OpCode::CmpLtI32 => OpCode::CmpGtI32,
            OpCode::CmpGeI32 => OpCode::CmpLeI32,
            OpCode::CmpGtI32 => OpCode::CmpLtI32,
            _ => return None,
        };
        (swapped, ops[1], c)
    } else {
        return None;
    };
    let (origin, off) = resolve_loop_param_alias(func, header, loop_blocks, lhs)?;
    if origin != iv_param || !(-MAX_GUARD_IV_OFFSET..=MAX_GUARD_IV_OFFSET).contains(&off) {
        return None;
    }
    if off > 0 && i64::from(end_c - 1) + i64::from(off) > i64::from(i32::MAX) {
        return None;
    }
    match cmp_op {
        OpCode::CmpGeI32 => Some((rhs_const.checked_sub(off)?, true)),
        OpCode::CmpGtI32 => Some((rhs_const.checked_add(1)?.checked_sub(off)?, true)),
        OpCode::CmpLtI32 => Some((rhs_const.checked_sub(off)?, false)),
        OpCode::CmpLeI32 => Some((rhs_const.checked_add(1)?.checked_sub(off)?, false)),
        _ => None,
    }
}

fn compute_reachable_blocks(func: &IrFunction) -> HashSet<BlockId> {
    let mut seen = HashSet::new();
    let mut stack = vec![func.entry()];
    seen.insert(func.entry());
    while let Some(cur) = stack.pop() {
        match &func.block(cur).term {
            Terminator::Jump { target, .. } => {
                if seen.insert(*target) {
                    stack.push(*target);
                }
            }
            Terminator::Brif { then_block, else_block, .. } => {
                if seen.insert(*then_block) {
                    stack.push(*then_block);
                }
                if seen.insert(*else_block) {
                    stack.push(*else_block);
                }
            }
            _ => {}
        }
    }
    seen
}

fn loop_body_values_stay_internal(
    func: &IrFunction,
    header: BlockId,
    loop_blocks: &HashSet<BlockId>,
    idom: &FxHashMap<BlockId, BlockId>,
) -> bool {
    let reachable = compute_reachable_blocks(func);
    let mut internal: HashSet<ValueId> = HashSet::new();
    for &b_id in loop_blocks {
        if b_id != header {
            internal.extend(func.block(b_id).params.iter().copied());
        }
        internal.extend(func.block(b_id).insts.iter().copied());
    }
    let h_params: HashSet<ValueId> = func.block(header).params.iter().copied().collect();
    for &b_id in &reachable {
        if loop_blocks.contains(&b_id) {
            continue;
        }
        let dom_by_hdr = dominates(header, b_id, idom);
        let bad = |v: ValueId| internal.contains(&v) || (!dom_by_hdr && h_params.contains(&v));
        let blk = func.block(b_id);
        if blk
            .insts
            .iter()
            .any(|&iv| func.node(iv).is_some_and(|n| n.operands().iter().any(|&o| bad(o))))
        {
            return false;
        }
        let in_term = match &blk.term {
            Terminator::Jump { args, .. } => args.iter().any(|&a| bad(a)),
            Terminator::Brif { cond, then_args, else_args, .. } => {
                bad(*cond) || then_args.iter().any(|&a| bad(a)) || else_args.iter().any(|&a| bad(a))
            }
            Terminator::Return { value } => value.is_some_and(bad),
            Terminator::EntryBail { .. } => false,
        };
        if in_term {
            return false;
        }
    }
    true
}

fn clone_steady_state_loop(
    func: &mut IrFunction,
    header: BlockId,
    sorted_blocks: &[BlockId],
    folded_guards: &HashMap<BlockId, bool>,
) -> BlockId {
    clone_steady_state_loop_with_map(func, header, sorted_blocks, folded_guards).0
}

fn clone_steady_state_loop_with_map(
    func: &mut IrFunction,
    header: BlockId,
    sorted_blocks: &[BlockId],
    folded_guards: &HashMap<BlockId, bool>,
) -> (BlockId, HashMap<ValueId, ValueId>) {
    let mut block_map: HashMap<BlockId, BlockId> = HashMap::new();
    let mut val_map: HashMap<ValueId, ValueId> = HashMap::new();
    for &b_id in sorted_blocks {
        let new_b = func.add_block();
        block_map.insert(b_id, new_b);
        let p_types: Vec<(ValueId, IrType)> =
            func.block(b_id).params.iter().map(|&p| (p, func.value_type(p))).collect();
        for (old_p, ty) in p_types {
            val_map.insert(old_p, func.add_block_param(new_b, ty));
        }
    }
    for &b_id in sorted_blocks {
        let new_b = block_map[&b_id];
        let insts = func.block(b_id).insts.clone();
        for old_iv in insts {
            let Some(node) = func.node(old_iv).cloned() else { continue };
            let flags = (
                func.is_bounds_proven(old_iv),
                func.is_shape_proven(old_iv),
                func.is_type_proven(old_iv),
                func.is_receiver_non_null_proven(old_iv),
            );
            let new_iv = func.push_node(new_b, &node, |v| *val_map.get(&v).unwrap_or(&v));
            val_map.insert(old_iv, new_iv);
            if flags.0 {
                func.mark_bounds_proven_iv(new_iv);
            }
            if flags.1 {
                func.mark_shape_proven_iv(new_iv);
            }
            if flags.2 {
                if let Some(tok) = func.mint_slot_type_proven(new_iv, node.ty, false, false) {
                    func.mark_type_proven(new_iv, tok);
                }
            }
            if flags.3 {
                func.mark_receiver_non_null_proven(new_iv);
            }
        }
    }
    let map_val = |v: &ValueId| *val_map.get(v).unwrap_or(v);
    for &b_id in sorted_blocks {
        let new_b = block_map[&b_id];
        let old_term = func.block(b_id).term.clone();
        let new_term = match old_term {
            Terminator::Jump { target, args } => Terminator::Jump {
                target: *block_map.get(&target).unwrap_or(&target),
                args: args.iter().map(map_val).collect(),
            },
            Terminator::Brif { cond, then_block, then_args, else_block, else_args } => {
                if let Some(&take_then) = folded_guards.get(&b_id) {
                    let (tgt, t_args) =
                        if take_then { (then_block, then_args) } else { (else_block, else_args) };
                    Terminator::Jump {
                        target: *block_map.get(&tgt).unwrap_or(&tgt),
                        args: t_args.iter().map(map_val).collect(),
                    }
                } else {
                    Terminator::Brif {
                        cond: map_val(&cond),
                        then_block: *block_map.get(&then_block).unwrap_or(&then_block),
                        then_args: then_args.iter().map(map_val).collect(),
                        else_block: *block_map.get(&else_block).unwrap_or(&else_block),
                        else_args: else_args.iter().map(map_val).collect(),
                    }
                }
            }
            other => other,
        };
        func.set_terminator(new_b, new_term);
    }
    let main_header = block_map[&header];
    func.add_loop_header(main_header);
    (main_header, val_map)
}

fn try_split_single_loop(
    func: &mut IrFunction,
    lp: &NaturalLoop,
    idom: &FxHashMap<BlockId, BlockId>,
) -> bool {
    let header = lp.header;
    if lp.blocks.len() < 3 {
        return false;
    }
    let Some((iv, init_c, end_c)) = find_step1_const_biv(func, lp, MAX_SPLIT_LOOP_INSTS) else {
        return false;
    };
    let has_call = lp.blocks.iter().any(|&b| {
        func.block(b).insts.iter().any(|&i| func.node(i).is_some_and(|n| n.op.is_call()))
    });
    let body_entry = match &func.block(header).term {
        Terminator::Brif { then_block, else_block, .. } => {
            if lp.blocks.contains(then_block) {
                *then_block
            } else {
                *else_block
            }
        }
        _ => return false,
    };
    let mut always_folded = false;
    let mut folded_guards: HashMap<BlockId, bool> = HashMap::new();
    let mut prefix_false_guards: Vec<(BlockId, bool)> = Vec::new();
    let mut split_k = init_c;
    let max_allowed_k = i64::from(init_c) + i64::from(MAX_UNROLL_TRIP_COUNT);

    let mut sorted_blocks: Vec<BlockId> = lp.blocks.iter().copied().collect();
    sorted_blocks.sort_by_key(|b| b.0);
    for &b_id in &sorted_blocks {
        if b_id == header || (has_call && b_id != body_entry) {
            continue;
        }
        let Terminator::Brif { cond, then_block, then_args, else_block, else_args } =
            func.block(b_id).term.clone()
        else {
            continue;
        };
        let Some((thresh_k, take_then)) =
            match_iv_lower_bound_guard(func, header, &lp.blocks, (iv.param, end_c), cond)
        else {
            continue;
        };
        if thresh_k <= init_c {
            let (tgt, args) =
                if take_then { (then_block, then_args) } else { (else_block, else_args) };
            func.set_terminator(b_id, Terminator::Jump { target: tgt, args });
            always_folded = true;
        } else if i64::from(thresh_k) <= max_allowed_k {
            if !folded_guards.is_empty() && thresh_k != split_k {
                // Multiple guards with distinct thresholds cannot share one split boundary safely
                // without mis-folding intermediate prefix iterations; skip splitting.
                return always_folded;
            }
            split_k = thresh_k;
            prefix_false_guards.push((b_id, !take_then));
            folded_guards.insert(b_id, take_then);
        } else {
            return always_folded;
        }
    }
    if folded_guards.is_empty()
        || i64::from(end_c) - i64::from(split_k) < MIN_STEADY_STATE_TRIPS
        || !loop_body_values_stay_internal(func, header, &lp.blocks, idom)
    {
        return always_folded;
    }
    let orig_block_count = func.blocks().len();
    let main_header = clone_steady_state_loop(func, header, &sorted_blocks, &folded_guards);
    rebind_dominated_exit_header_params(
        func,
        header,
        main_header,
        &lp.blocks,
        idom,
        orig_block_count,
    );
    let split_const = func.get_or_create_const_i32(split_k);
    redirect_header_exit_to_split_loop(
        func,
        header,
        &lp.blocks,
        (iv.param, iv.param_idx),
        (split_const, split_const),
        main_header,
    );
    for (pb_id, prefix_take_then) in prefix_false_guards {
        if let Terminator::Brif {
            then_block: tb,
            then_args: ta,
            else_block: eb,
            else_args: ea,
            ..
        } = func.block(pb_id).term.clone()
        {
            let (tgt, args) = if prefix_take_then { (tb, ta) } else { (eb, ea) };
            func.set_terminator(pb_id, Terminator::Jump { target: tgt, args });
        }
    }
    let new_idom = compute_idom(func);
    let _ = try_unroll_loop(func, lp, &new_idom);
    true
}

/// Splits boundary-guarded innermost counted loops into an unrollable prefix `[init, K_max)`
/// and a branch-free steady-state loop `[K_max, end)`.
pub fn run_boundary_prefix_loop_split(func: &mut IrFunction) -> bool {
    if func.blocks().len() < 4 {
        return false;
    }
    let mut any_changed = false;
    for _round in 0..4 {
        let idom = compute_idom(func);
        let loops = find_natural_loops(func, &idom);
        let mut round_changed = false;
        for lp in &loops {
            let has_inner =
                loops.iter().any(|o| o.header != lp.header && lp.blocks.contains(&o.header));
            if has_inner {
                continue;
            }
            if try_split_single_loop(func, lp, &idom) {
                any_changed = true;
                round_changed = true;
                break;
            }
        }
        if !round_changed {
            break;
        }
    }
    any_changed
}

struct WindowCandidate {
    base: ValueId,
    elem_ty: IrType,
    raw_kind: Option<crate::value::TypedArrayKind>,
    lead_load: ValueId,
    lag_loads: Vec<(BlockId, ValueId, i32)>,
    max_lag: i32,
}

fn match_iv_minus_const(func: &IrFunction, idx: ValueId, iv_param: ValueId) -> Option<i32> {
    if idx == iv_param {
        return Some(0);
    }
    let node = func.node(idx)?;
    let ops = node.operands();
    if ops.len() != 2 {
        return None;
    }
    match node.op {
        OpCode::SubI32 | OpCode::SubI32Ovf if ops[0] == iv_param => {
            let ConstValue::I32(k) = func.const_value(ops[1])? else { return None };
            (1..=MAX_SLIDING_WINDOW_LAG).contains(&k).then_some(k)
        }
        OpCode::AddI32 | OpCode::AddI32Ovf => {
            let k = if ops[0] == iv_param {
                func.const_value(ops[1])
            } else if ops[1] == iv_param {
                func.const_value(ops[0])
            } else {
                None
            };
            let Some(ConstValue::I32(neg_k)) = k else { return None };
            let lag = neg_k.checked_neg()?;
            (1..=MAX_SLIDING_WINDOW_LAG).contains(&lag).then_some(lag)
        }
        _ => None,
    }
}

type WindowLoadGroup = (IrType, bool, Option<ValueId>, Vec<(BlockId, ValueId, i32)>);

fn value_has_use_outside_loop(
    func: &IrFunction,
    loop_blocks: &HashSet<BlockId>,
    target: ValueId,
) -> bool {
    func.blocks().iter().enumerate().any(|(bi, blk)| {
        if loop_blocks.contains(&BlockId(bi as u32)) {
            return false;
        }
        blk.insts.iter().any(|&i| func.node(i).is_some_and(|n| n.operands().contains(&target)))
            || match &blk.term {
                Terminator::Jump { args, .. } => args.contains(&target),
                Terminator::Brif { cond, then_args, else_args, .. } => {
                    *cond == target || then_args.contains(&target) || else_args.contains(&target)
                }
                Terminator::Return { value } => *value == Some(target),
                Terminator::EntryBail { .. } => false,
            }
    })
}

fn find_sliding_window_candidate(
    func: &IrFunction,
    preheader: BlockId,
    lp: &NaturalLoop,
    idom: &FxHashMap<BlockId, BlockId>,
    iv_param: ValueId,
    init_c: i32,
) -> Option<WindowCandidate> {
    if lp.blocks.iter().any(|&b| {
        (b != lp.header && matches!(func.block(b).term, Terminator::Brif { .. }))
            || func
                .block(b)
                .insts
                .iter()
                .any(|&i| func.node(i).is_some_and(|n| effect_of(n.op) >= Effect::WritesMem))
    }) {
        return None;
    }
    let mut def_block: HashMap<ValueId, BlockId> = HashMap::new();
    for (bi, blk) in func.blocks().iter().enumerate() {
        let b_id = BlockId(bi as u32);
        for &p in &blk.params {
            def_block.insert(p, b_id);
        }
        for &i in &blk.insts {
            def_block.insert(i, b_id);
        }
    }
    let mut grouped: HashMap<(ValueId, Option<crate::value::TypedArrayKind>), WindowLoadGroup> =
        HashMap::new();
    for &b_id in &lp.blocks {
        if b_id == lp.header {
            continue;
        }
        for &inst in &func.block(b_id).insts {
            let Some(n) = func.node(inst) else { continue };
            if !matches!(n.ty, IrType::I32 | IrType::F64)
                || n.operands().len() != 2
                || !func.is_bounds_proven(inst)
                || !func.is_shape_proven(inst)
            {
                continue;
            }
            let raw_kind = match n.op {
                OpCode::Load => None,
                OpCode::LoadRaw => Some(func.load_raw_kind(inst)?),
                _ => continue,
            };
            let base = n.operands()[0];
            if !def_block
                .get(&base)
                .is_some_and(|&db| db == preheader || dominates(db, preheader, idom))
            {
                continue;
            }
            let Some(lag) = match_iv_minus_const(func, n.operands()[1], iv_param) else {
                continue;
            };
            let entry = grouped
                .entry((base, raw_kind))
                .or_insert_with(|| (n.ty, func.is_type_proven(inst), None, Vec::new()));
            if entry.0 != n.ty {
                return None;
            }
            entry.1 &= func.is_type_proven(inst);
            if lag == 0 {
                entry.2 = Some(inst);
            } else {
                entry.3.push((b_id, inst, lag));
            }
        }
    }
    grouped.into_iter().find_map(
        |((base, raw_kind), (elem_ty, _type_proven, lead_opt, lag_loads))| {
            let lead_load = lead_opt?;
            let max_lag = lag_loads.iter().map(|&(_, _, l)| l).max()?;
            if init_c < max_lag
                || lag_loads
                    .iter()
                    .any(|&(_, iv, _)| value_has_use_outside_loop(func, &lp.blocks, iv))
            {
                return None;
            }
            Some(WindowCandidate { base, elem_ty, raw_kind, lead_load, lag_loads, max_lag })
        },
    )
}

fn apply_sliding_window_promotion(
    func: &mut IrFunction,
    preheader: BlockId,
    header: BlockId,
    latch: BlockId,
    init_c: i32,
    cand: WindowCandidate,
) {
    let origin = func.resolve_origin_alloc(cand.base).unwrap_or(cand.base);
    let len_val = func
        .node(origin)
        .filter(|n| n.op == OpCode::Alloc && !n.operands().is_empty())
        .map(|n| n.operands()[0])
        .filter(|&lv| func.const_value(lv).is_some())
        .unwrap_or_else(|| {
            func.push_unary(preheader, PushableOp::ArrayLen, cand.base, IrType::I32)
        });
    let mut init_loads = Vec::with_capacity(cand.max_lag as usize);
    let mut win_params = Vec::with_capacity(cand.max_lag as usize);
    for m in 1..=cand.max_lag {
        let idx_c = func.get_or_create_const_i32(init_c - m);
        let ld = match cand.raw_kind {
            Some(kind) => func.build_checked_load_raw(
                preheader,
                cand.base,
                idx_c,
                len_val,
                cand.elem_ty,
                kind,
            ),
            None => func.build_checked_load(preheader, cand.base, idx_c, len_val, cand.elem_ty),
        };
        // Keep runtime bounds, shape, null, and element-tag checks on speculative preheader lag
        // loads so short/zero-trip/holey arrays deopt cleanly instead of reading OOB.
        init_loads.push(ld);
        win_params.push(func.add_block_param(header, cand.elem_ty));
    }
    if let Terminator::Jump { ref mut args, .. } = func.block_mut(preheader).term {
        args.extend(init_loads);
    }
    for (b_id, old_ld, lag) in cand.lag_loads {
        let replacement = win_params[(lag - 1) as usize];
        func.replace_all_uses(old_ld, replacement);
        func.remove_inst(b_id, old_ld);
    }
    if let Terminator::Jump { ref mut args, .. } = func.block_mut(latch).term {
        args.push(cand.lead_load);
        for &prev_p in &win_params[..win_params.len() - 1] {
            args.push(prev_p);
        }
    }
}

/// Promotes contiguous read-only lag loads `arr[i - 1..=D]` in store-free `step == 1` loops
/// into loop-carried SSA shift registers so each iteration loads only `arr[i]`.
pub fn run_sliding_window_load_promotion(func: &mut IrFunction) -> bool {
    if func.blocks().len() < 3 {
        return false;
    }
    let mut any_changed = false;
    for _round in 0..4 {
        let idom = compute_idom(func);
        let loops = find_natural_loops(func, &idom);
        let mut promoted = false;
        for lp in &loops {
            let has_inner =
                loops.iter().any(|o| o.header != lp.header && lp.blocks.contains(&o.header));
            if has_inner {
                continue;
            }
            let Some((preheader, latch)) =
                find_unique_jump_preheader_and_latch(func, lp.header, &lp.blocks)
            else {
                continue;
            };
            if !matches!(func.block(preheader).term, Terminator::Jump { target, .. } if target == lp.header)
            {
                continue;
            }
            let ivs = analyze_loop_induction_variables(func, lp.header, preheader, &lp.blocks);
            let Some(iv) = ivs.iter().find(|v| !v.is_derived && v.step == 1 && v.scale == 1) else {
                continue;
            };
            let (Some(ConstValue::I32(init_c)), Some(ConstValue::I32(lim_c))) =
                (resolve_const_value(func, iv.init_val), resolve_const_value(func, iv.limit_val))
            else {
                continue;
            };
            let non_empty = match iv.cmp_op {
                OpCode::CmpLtI32 => init_c < lim_c,
                OpCode::CmpLeI32 => init_c <= lim_c,
                _ => false,
            };
            if !non_empty || init_c < 1 {
                continue;
            }
            if let Some(cand) =
                find_sliding_window_candidate(func, preheader, lp, &idom, iv.param, init_c)
            {
                apply_sliding_window_promotion(func, preheader, lp.header, latch, init_c, cand);
                any_changed = true;
                promoted = true;
                break;
            }
        }
        if !promoted {
            break;
        }
    }
    any_changed
}
