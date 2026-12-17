//! Dead Code Elimination (DCE) for backend-neutral SSA IR.
//!
//! Sweeps instructions whose results have zero uses and whose side effects are
//! `Pure` or `ReadsMem` (no stores, no calls, no GC safepoints).

use crate::jit::ir::{effect_of, Effect, IrFunction, Node, OpCode, Terminator, ValueId};

#[inline]
fn is_dce_removable(func: &IrFunction, inst_id: ValueId, node: &Node) -> bool {
    if effect_of(node.op) > Effect::ReadsMem {
        return false;
    }
    match node.op {
        OpCode::ArrayLen | OpCode::AsyncResolve => false,
        OpCode::GetField => {
            func.is_shape_proven(inst_id)
                && func.is_receiver_non_null_proven(inst_id)
                && (func.is_type_proven(inst_id) || node.ty == crate::jit::ir::IrType::Val)
        }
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
        _ => true,
    }
}

fn collect_live_ref_counts(func: &IrFunction, cap: usize) -> (Vec<u32>, Vec<bool>) {
    let mut ref_counts = vec![0u32; cap];
    let mut is_live_inst = vec![false; cap];
    let bump = |rc: &mut [u32], v: ValueId| {
        if let Some(slot) = rc.get_mut(v.0 as usize) {
            *slot = slot.saturating_add(1);
        }
    };

    for block in func.blocks() {
        match &block.term {
            Terminator::Jump { args, .. } => {
                for &arg in args {
                    bump(&mut ref_counts, arg);
                }
            }
            Terminator::Brif { cond, then_args, else_args, .. } => {
                bump(&mut ref_counts, *cond);
                for &arg in then_args.iter().chain(else_args.iter()) {
                    bump(&mut ref_counts, arg);
                }
            }
            Terminator::Return { value: Some(val) } => bump(&mut ref_counts, *val),
            Terminator::Return { value: None } | Terminator::EntryBail { .. } => {}
        }
        for &inst_id in &block.insts {
            if let Some(slot) = is_live_inst.get_mut(inst_id.0 as usize) {
                *slot = true;
            }
            if let Some(node) = func.node(inst_id) {
                for &op in node.operands() {
                    bump(&mut ref_counts, op);
                }
                if let Some(len) = node.operands.load_len().or_else(|| node.operands.store_len()) {
                    bump(&mut ref_counts, len);
                }
            }
        }
    }
    for guard in func.entry_guards() {
        bump(&mut ref_counts, guard.value);
    }
    for guard in func.preheader_bounds_guards() {
        bump(&mut ref_counts, guard.base);
        bump(&mut ref_counts, guard.idx_max);
        bump(&mut ref_counts, guard.arr_len);
        if let Some(cond) = guard.entry_cond {
            bump(&mut ref_counts, cond);
        }
    }
    for frame in func.return_frames() {
        bump(&mut ref_counts, frame.call_site);
        for &root in &frame.live_roots {
            bump(&mut ref_counts, root);
        }
    }
    (ref_counts, is_live_inst)
}

/// Runs Dead Code Elimination (DCE) on `func` in $O(N)$ using a flat reference-count
/// table and worklist cascade with zero hash allocations.
pub fn run_dce(func: &mut IrFunction) -> bool {
    let cap = func.value_count();
    if cap == 0 {
        return false;
    }
    let (mut ref_counts, is_live_inst) = collect_live_ref_counts(func, cap);

    let mut is_dead = vec![false; cap];
    let mut worklist = Vec::new();
    for block in func.blocks() {
        for &inst_id in block.insts.iter().rev() {
            let idx = inst_id.0 as usize;
            if idx < cap && ref_counts[idx] == 0 && !is_dead[idx] {
                if let Some(node) = func.node(inst_id) {
                    if is_dce_removable(func, inst_id, node) {
                        is_dead[idx] = true;
                        worklist.push(inst_id);
                    }
                }
            }
        }
    }

    if worklist.is_empty() {
        return false;
    }

    while let Some(dead_id) = worklist.pop() {
        let Some(node) = func.node(dead_id) else {
            continue;
        };
        let mut deps: [ValueId; 4] = [ValueId(0); 4];
        let mut dep_len = 0usize;
        for &op in node.operands() {
            if dep_len < deps.len() {
                deps[dep_len] = op;
                dep_len += 1;
            } else {
                let o_idx = op.0 as usize;
                if o_idx < cap && ref_counts[o_idx] > 0 {
                    ref_counts[o_idx] -= 1;
                }
            }
        }
        if let Some(len) = node.operands.load_len().or_else(|| node.operands.store_len()) {
            if dep_len < deps.len() {
                deps[dep_len] = len;
                dep_len += 1;
            }
        }
        for &dep in &deps[..dep_len] {
            let d_idx = dep.0 as usize;
            if d_idx < cap && ref_counts[d_idx] > 0 {
                ref_counts[d_idx] -= 1;
                if ref_counts[d_idx] == 0 && is_live_inst[d_idx] && !is_dead[d_idx] {
                    if let Some(dep_node) = func.node(dep) {
                        if is_dce_removable(func, dep, dep_node) {
                            is_dead[d_idx] = true;
                            worklist.push(dep);
                        }
                    }
                }
            }
        }
    }

    let num_blocks = func.blocks().len();
    for bi in 0..num_blocks {
        let b_id = crate::jit::ir::BlockId(bi as u32);
        func.block_mut(b_id)
            .insts
            .retain(|&id| !is_dead.get(id.0 as usize).copied().unwrap_or(false));
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jit::ir::{IrType, OpCode, PushableOp, Terminator};
    use crate::jit::ir_lower::lower_script_i32;

    #[test]
    fn test_dce_removes_unused_pure_instruction() {
        let mut func = IrFunction::new();
        let entry = func.entry();
        let c1 = func.push_const_i32(entry, 10);
        let c2 = func.push_const_i32(entry, 20);
        let _unused_add = func.push_inst(entry, PushableOp::AddI32, vec![c1, c2], IrType::I32);
        let used_sub = func.push_inst(entry, PushableOp::SubI32, vec![c2, c1], IrType::I32);
        func.set_terminator(entry, Terminator::Return { value: Some(used_sub) });

        run_dce(&mut func);

        let has_add = func
            .block(entry)
            .insts()
            .iter()
            .any(|&id| func.node(id).is_some_and(|n| n.op == OpCode::AddI32));
        assert!(!has_add, "unused AddI32 instruction should be eliminated by DCE");
    }

    #[test]
    fn test_dce_preserves_used_instructions() {
        let mut lowered = lower_script_i32("var x = 5; var y = 10; x + y").unwrap();
        run_dce(&mut lowered.func);
        let return_val = match &lowered.func.block(lowered.func.entry()).term {
            Terminator::Return { value } => *value,
            _ => panic!("expected return"),
        };
        assert!(return_val.is_some(), "return value must be preserved");
    }
}
