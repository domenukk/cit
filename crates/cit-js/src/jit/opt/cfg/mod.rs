//! Control Flow Graph (CFG) Simplification and Optimization.
//!
//! Provides:
//! 1. Constant branch folding (`fold_constant_branches`): converts `Brif` on
//!    statically-known booleans or numbers into unconditional `Jump` terminators.
//! 2. Block parameter simplification (`simplify_block_params`): eliminates dead
//!    and invariant/trivial block parameters across branches and loops.
//! 3. Unreachable block elimination (`eliminate_unreachable_blocks`): sweeps
//!    unreachable basic blocks and purges dead instructions so DCE won't see
//!    artificial uses from unreachable code.
//! 4. Jump trampoline threading (`thread_jump_trampolines`): bypasses empty
//!    forwarding blocks directly to targets, substituting block arguments.
//! 5. Single-predecessor block coalescing (`merge_single_predecessor_blocks`):
//!    merges straight-line basic block chains `A -> B` into a single basic block `A`.

use crate::jit::ir::{
    effect_of, BlockId, ConstValue, Effect, IrFunction, OpCode, Terminator, ValueId,
};
use std::collections::{HashMap, HashSet};

/// Maximum iterative optimization passes over the CFG per invocation.
const MAX_CFG_OPT_ITERATIONS: usize = 256;

/// Maximum forwarding hops when resolving chained empty trampoline blocks.
const MAX_TRAMPOLINE_HOPS: usize = 8;

#[inline]
fn eval_static_cmp_i32(func: &IrFunction, op: OpCode, lhs: ValueId, rhs: ValueId) -> Option<bool> {
    if lhs == rhs {
        return match op {
            OpCode::CmpEqI32 | OpCode::CmpLeI32 | OpCode::CmpGeI32 => Some(true),
            OpCode::CmpNeI32 | OpCode::CmpLtI32 | OpCode::CmpGtI32 => Some(false),
            _ => None,
        };
    }
    let (Some(ConstValue::I32(a)), Some(ConstValue::I32(b))) =
        (func.const_value(lhs), func.const_value(rhs))
    else {
        return None;
    };
    match op {
        OpCode::CmpEqI32 => Some(a == b),
        OpCode::CmpNeI32 => Some(a != b),
        OpCode::CmpLtI32 => Some(a < b),
        OpCode::CmpLeI32 => Some(a <= b),
        OpCode::CmpGtI32 => Some(a > b),
        OpCode::CmpGeI32 => Some(a >= b),
        _ => None,
    }
}

#[inline]
fn eval_static_cmp_f64(func: &IrFunction, op: OpCode, lhs: ValueId, rhs: ValueId) -> Option<bool> {
    if lhs == rhs && matches!(op, OpCode::CmpLtF64 | OpCode::CmpGtF64) {
        return Some(false);
    }
    let (Some(ConstValue::F64(a)), Some(ConstValue::F64(b))) =
        (func.const_value(lhs), func.const_value(rhs))
    else {
        return None;
    };
    match op {
        OpCode::CmpEqF64 => Some(!a.is_nan() && !b.is_nan() && a == b),
        OpCode::CmpNeF64 => Some(a.is_nan() || b.is_nan() || a != b),
        OpCode::CmpLtF64 => Some(a < b),
        OpCode::CmpLeF64 => Some(a <= b),
        OpCode::CmpGtF64 => Some(a > b),
        OpCode::CmpGeF64 => Some(a >= b),
        _ => None,
    }
}

/// Evaluates static boolean truthiness of a value or comparison expression.
#[inline]
fn eval_static_bool(func: &mut IrFunction, v: ValueId) -> Option<bool> {
    if let Some(const_val) = func.const_value(v) {
        return match const_val {
            ConstValue::I32(c) => Some(c != 0),
            ConstValue::F64(f) => Some(f != 0.0 && !f.is_nan()),
        };
    }

    let node = func.node(v)?.clone();
    let ops = node.operands();
    if ops.len() != 2 {
        return None;
    }
    let res = eval_static_cmp_i32(func, node.op, ops[0], ops[1])
        .or_else(|| eval_static_cmp_f64(func, node.op, ops[0], ops[1]));
    // Do NOT replace `v` globally with `ConstI32(0/1)`: `v` has `IrType::Bool` and non-Brif
    // consumers (`CmpStrictVal`, `BoxBoolVal`, `ToNumberVal`, calls) dispatch on `IrType::Bool`.
    res
}

/// Runs the complete CFG optimization pipeline on `func`.
/// Returns `true` if any structural changes were made to the CFG.
pub fn run_cfg_opt(func: &mut IrFunction) -> bool {
    if func.blocks().is_empty() {
        return false;
    }

    let mut any_changed = false;
    let mut changed = true;
    let mut iters = 0;
    while changed && iters < MAX_CFG_OPT_ITERATIONS {
        iters += 1;
        changed = false;
        if fold_constant_branches(func) {
            eliminate_unreachable_blocks(func);
            changed = true;
        }

        if simplify_block_params(func) {
            eliminate_unreachable_blocks(func);
            changed = true;
        }

        if merge_single_predecessor_blocks(func) {
            eliminate_unreachable_blocks(func);
            changed = true;
        }

        if inline_latch_trampolines(func) {
            eliminate_unreachable_blocks(func);
            changed = true;
        }

        if thread_jump_trampolines(func) {
            eliminate_unreachable_blocks(func);
            changed = true;
        }

        if eliminate_unreachable_blocks(func) {
            changed = true;
        }

        if changed {
            any_changed = true;
        }
    }
    any_changed
}

/// Folds conditional branches (`Brif`) whose condition is known statically at compile time.
pub fn fold_constant_branches(func: &mut IrFunction) -> bool {
    let num_blocks = func.blocks().len();
    let mut changed = false;

    for i in 0..num_blocks {
        let b_id = BlockId(i as u32);
        let term = func.block(b_id).term.clone();
        if let Terminator::Brif {
            mut cond,
            mut then_block,
            mut then_args,
            mut else_block,
            mut else_args,
        } = term
        {
            if let Some(cn) = func.node(cond) {
                if cn.op == OpCode::NotBool && cn.operands().len() == 1 {
                    cond = cn.operands()[0];
                    std::mem::swap(&mut then_block, &mut else_block);
                    std::mem::swap(&mut then_args, &mut else_args);
                    func.block_mut(b_id).term = Terminator::Brif {
                        cond,
                        then_block,
                        then_args: then_args.clone(),
                        else_block,
                        else_args: else_args.clone(),
                    };
                    changed = true;
                }
            }
            if then_block == else_block && then_args == else_args {
                func.block_mut(b_id).term =
                    Terminator::Jump { target: then_block, args: then_args };
                changed = true;
                continue;
            }

            if let Some(is_truthy) = eval_static_bool(func, cond) {
                let (target, args) =
                    if is_truthy { (then_block, then_args) } else { (else_block, else_args) };
                func.block_mut(b_id).term = Terminator::Jump { target, args };
                changed = true;
            }
        }
    }

    changed
}

/// Returns a valid typed return terminator backed by a constant value, ensuring
/// that dead blocks do not use non-dominating values or trigger "void return" backend errors.
fn get_dead_block_terminator(func: &mut IrFunction, reachable: &HashSet<BlockId>) -> Terminator {
    let mut return_ty = None;
    for &b_id in reachable {
        if let Terminator::Return { value: Some(v) } = func.block(b_id).term {
            return_ty = Some(func.value_type(v));
            break;
        }
    }
    match return_ty {
        Some(crate::jit::ir::IrType::F64) => {
            let c0 = func.get_or_create_const_f64(0.0);
            Terminator::Return { value: Some(c0) }
        }
        Some(_) => {
            let c0 = func.get_or_create_const_i32(0);
            Terminator::Return { value: Some(c0) }
        }
        None => Terminator::Return { value: None },
    }
}

/// Eliminates instructions and dead edges from basic blocks unreachable from the entry block.
pub fn eliminate_unreachable_blocks(func: &mut IrFunction) -> bool {
    let entry = func.entry();
    let mut reachable = HashSet::new();
    let mut worklist = vec![entry];
    reachable.insert(entry);

    while let Some(curr) = worklist.pop() {
        let block = func.block(curr);
        let targets = match &block.term {
            Terminator::Jump { target, .. } => vec![*target],
            Terminator::Brif { then_block, else_block, .. } => vec![*then_block, *else_block],
            Terminator::Return { .. } | Terminator::EntryBail { .. } => Vec::new(),
        };
        for t in targets {
            if reachable.insert(t) {
                worklist.push(t);
            }
        }
    }

    let dead_term = get_dead_block_terminator(func, &reachable);
    let num_blocks = func.blocks().len();
    let mut changed = false;

    for i in 0..num_blocks {
        let b_id = BlockId(i as u32);
        if !reachable.contains(&b_id) {
            let block = func.block_mut(b_id);
            if !block.insts.is_empty() {
                block.insts.clear();
                changed = true;
            }
            if !block.params.is_empty() {
                block.params.clear();
                changed = true;
            }
            if block.term != dead_term {
                block.term = dead_term.clone();
                changed = true;
            }
        }
    }

    let before_guards = func.preheader_bounds_guards().len();
    func.retain_preheader_bounds_guards(|g| reachable.contains(&g.preheader));
    if func.preheader_bounds_guards().len() != before_guards {
        changed = true;
    }

    changed
}

/// Helper to resolve a chain of empty trampoline jump blocks with parameter substitution.
fn resolve_trampoline_target(
    func: &IrFunction,
    no_trampoline_blocks: &HashSet<BlockId>,
    initial_target: BlockId,
    initial_args: &[ValueId],
) -> Option<(BlockId, Vec<ValueId>)> {
    let mut current_target = initial_target;
    let mut current_args = initial_args.to_vec();
    let mut visited = HashSet::new();
    let mut hops = 0;

    while hops < MAX_TRAMPOLINE_HOPS {
        if current_target == func.entry() || no_trampoline_blocks.contains(&current_target) {
            break;
        }
        if !visited.insert(current_target) {
            break; // Cycle detected
        }
        let block = func.block(current_target);
        if !block.insts.is_empty() {
            break; // Not an empty trampoline
        }
        if let Terminator::Jump { target: next_target, args: target_args } = &block.term {
            if *next_target == current_target {
                break; // Self-loop
            }
            if block.params.len() != current_args.len() {
                break;
            }
            let mut substituted_args = Vec::with_capacity(target_args.len());
            let mut can_map = true;
            for &arg in target_args {
                if let Some(idx) = block.params.iter().position(|&p| p == arg) {
                    if idx < current_args.len() {
                        substituted_args.push(current_args[idx]);
                    } else {
                        can_map = false;
                        break;
                    }
                } else {
                    substituted_args.push(arg);
                }
            }
            if !can_map {
                break;
            }

            current_target = *next_target;
            current_args = substituted_args;
            hops += 1;
        } else {
            break;
        }
    }

    if hops > 0 {
        Some((current_target, current_args))
    } else {
        None
    }
}

/// Threads jump edges through intermediate empty trampoline blocks directly to final targets.
pub fn thread_jump_trampolines(func: &mut IrFunction) -> bool {
    let num_blocks = func.blocks().len();
    if num_blocks < 2 {
        return false;
    }

    let idom = crate::jit::opt::loops::compute_idom(func);
    let natural_loops = crate::jit::opt::loops::find_natural_loops(func, &idom);
    let mut no_trampoline_blocks: HashSet<BlockId> =
        natural_loops.iter().map(|nl| nl.header).collect();
    func.retain_loop_headers(&no_trampoline_blocks);
    for g in func.preheader_bounds_guards() {
        no_trampoline_blocks.insert(g.preheader);
    }
    let (reachable, _) = compute_reachable_and_preds(func);
    for &b_id in &reachable {
        let params = &func.block(b_id).params;
        if params.is_empty() || !func.block(b_id).insts.is_empty() {
            continue;
        }
        let param_set: HashSet<ValueId> = params.iter().copied().collect();
        if reachable
            .iter()
            .any(|&other_b| other_b != b_id && block_uses_any_val(func, other_b, &param_set))
        {
            no_trampoline_blocks.insert(b_id);
        }
    }

    let mut changed = false;

    for i in 0..num_blocks {
        let b_id = BlockId(i as u32);
        let term = func.block(b_id).term.clone();
        match term {
            Terminator::Jump { target, args } => {
                if let Some((new_target, new_args)) =
                    resolve_trampoline_target(func, &no_trampoline_blocks, target, &args)
                {
                    if new_target != target || new_args != args {
                        func.block_mut(b_id).term =
                            Terminator::Jump { target: new_target, args: new_args };
                        changed = true;
                    }
                }
            }
            Terminator::Brif { cond, then_block, then_args, else_block, else_args } => {
                let mut brif_changed = false;
                let (resolved_then, resolved_then_args) = match resolve_trampoline_target(
                    func,
                    &no_trampoline_blocks,
                    then_block,
                    &then_args,
                ) {
                    Some((nt, na)) => {
                        brif_changed = true;
                        (nt, na)
                    }
                    None => (then_block, then_args),
                };
                let (resolved_else, resolved_else_args) = match resolve_trampoline_target(
                    func,
                    &no_trampoline_blocks,
                    else_block,
                    &else_args,
                ) {
                    Some((nt, na)) => {
                        brif_changed = true;
                        (nt, na)
                    }
                    None => (else_block, else_args),
                };
                if brif_changed {
                    func.block_mut(b_id).term = Terminator::Brif {
                        cond,
                        then_block: resolved_then,
                        then_args: resolved_then_args,
                        else_block: resolved_else,
                        else_args: resolved_else_args,
                    };
                    changed = true;
                }
            }
            _ => {}
        }
    }

    changed
}

/// Maximum number of pure instructions to inline from a latch/merge trampoline block into predecessors.
const MAX_LATCH_INLINE_INSTS: usize = 8;

fn compute_reachable_and_preds(
    func: &IrFunction,
) -> (HashSet<BlockId>, HashMap<BlockId, Vec<BlockId>>) {
    let mut preds: HashMap<BlockId, Vec<BlockId>> = HashMap::new();
    let mut reachable = HashSet::new();
    let entry = func.entry();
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
    (reachable, preds)
}

fn clone_latch_insts_into_pred(
    func: &mut IrFunction,
    p_id: BlockId,
    l_id: BlockId,
    target_h: BlockId,
    l_insts: &[ValueId],
    l_term_args: &[ValueId],
) -> bool {
    let (is_jump_to_l, p_args) = match &func.block(p_id).term {
        Terminator::Jump { target, args } if *target == l_id => (true, args.clone()),
        _ => (false, Vec::new()),
    };
    if !is_jump_to_l {
        return false;
    }
    let l_params = func.block(l_id).params.clone();
    if l_params.len() != p_args.len() {
        return false;
    }

    let mut val_map: HashMap<ValueId, ValueId> = HashMap::new();
    for (&param, &arg) in l_params.iter().zip(p_args.iter()) {
        val_map.insert(param, arg);
    }

    for &inst in l_insts {
        let node = func.node(inst).expect("node exists").clone();
        let is_bounds_p = func.is_bounds_proven(inst);
        let is_type_p = func.is_type_proven(inst);
        let is_shape_p = func.is_shape_proven(inst);
        let is_recv_non_null_p = func.is_receiver_non_null_proven(inst);

        let new_inst = func.push_node(p_id, &node, |v| *val_map.get(&v).unwrap_or(&v));
        val_map.insert(inst, new_inst);

        if is_bounds_p {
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
    }

    let new_args: Vec<ValueId> =
        l_term_args.iter().map(|&v| *val_map.get(&v).unwrap_or(&v)).collect();
    func.block_mut(p_id).term = Terminator::Jump { target: target_h, args: new_args };
    true
}

fn block_uses_any_val(func: &IrFunction, b_id: BlockId, vals: &HashSet<ValueId>) -> bool {
    let b = func.block(b_id);
    if b.insts.iter().any(|&iv| {
        func.node(iv).is_some_and(|n| {
            n.operands().iter().any(|op| vals.contains(op))
                || n.operands.load_len().is_some_and(|lv| vals.contains(&lv))
                || n.operands.store_len().is_some_and(|lv| vals.contains(&lv))
        })
    }) {
        return true;
    }
    match &b.term {
        Terminator::Jump { args, .. } => args.iter().any(|a| vals.contains(a)),
        Terminator::Brif { cond, then_args, else_args, .. } => {
            vals.contains(cond)
                || then_args.iter().any(|a| vals.contains(a))
                || else_args.iter().any(|a| vals.contains(a))
        }
        Terminator::Return { value } => value.is_some_and(|v| vals.contains(&v)),
        Terminator::EntryBail { .. } => false,
    }
}

mod merge;
pub use merge::*;
