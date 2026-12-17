//! Dominator-Tree Scoped Value Numbering (CSE) with Memory Partition Tags.
//!
//! Eliminates redundant computations, materializes algebraic identities, and
//! deduplicates memory reads when memory epoch partitions remain unmodified.

use crate::jit::ir::{
    effect_of, BlockId, CalleeRef, ConstValue, Effect, IrFunction, IrType, Node, OpCode, Operands,
    PushableOp, ShapeId, Terminator, ValueId,
};
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::HashMap;

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum IndexKey {
    Const(i32),
    Var(u32),
}

pub fn get_index_key(func: &IrFunction, idx: ValueId) -> IndexKey {
    if let Some(ConstValue::I32(c)) = func.const_value(idx) {
        IndexKey::Const(c)
    } else {
        IndexKey::Var(idx.0)
    }
}

#[inline]
pub fn canonical_base(func: &IrFunction, base: ValueId) -> ValueId {
    func.resolve_origin_alloc(base).unwrap_or(base)
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Partition {
    Field(u32, u32, u32),
    Property(u32, u32),
    UnresolvedProperty(u32, u32),
    Context(u32, u32),
    ContextSlot(u32),
    UnresolvedContextSlot(u32),
    ArrayElem(u32, IndexKey),
    RawArrayElem(u32, u8, IndexKey),
    ArrayAll(u32),
    ArrayConstStores(u32),
    AnyArrayElem(IndexKey),
    AnyArrayAll,
    AnyArrayConstStores,
    UnresolvedArrayElem(IndexKey),
    UnresolvedArrayAll,
    UnresolvedArrayConstStores,
    ArrayLen(u32),
    GlobalHeap,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
enum ExprKey {
    Pure { op: OpCode, operands: [u32; 3], len: u8 },
    ConstI32(i32),
    ConstF64(u64),
    ConstPtr(u64),
    ConstNull,
    ConstUndefined,
    ReadMem { op: OpCode, operands: [u32; 3], len: u8, epoch: u64, ty: IrType },
}

/// Maximum iterations for propagating single-incoming block parameter copies.
const MAX_PARAM_COPY_PROPAGATION_ITERS: usize = 8;

fn find_propagatable_param_copy(
    func: &IrFunction,
    b_id: BlockId,
    p_idx: usize,
    param_val: ValueId,
    preds_of_b: &[BlockId],
    def_blocks: &FxHashMap<ValueId, BlockId>,
    idom: &FxHashMap<BlockId, BlockId>,
) -> Option<ValueId> {
    let mut incoming_vals = Vec::with_capacity(preds_of_b.len());
    for &pred_id in preds_of_b {
        let pred_b = func.block(pred_id);
        let mut check_incoming = |target: BlockId, args: &[ValueId]| {
            if target == b_id && p_idx < args.len() {
                incoming_vals.push(args[p_idx]);
            }
        };
        match &pred_b.term {
            crate::jit::ir::Terminator::Jump { target, args } => check_incoming(*target, args),
            crate::jit::ir::Terminator::Brif {
                then_block,
                then_args,
                else_block,
                else_args,
                ..
            } => {
                check_incoming(*then_block, then_args);
                check_incoming(*else_block, else_args);
            }
            _ => {}
        }
    }

    if incoming_vals.is_empty() {
        return None;
    }

    let candidate = if incoming_vals.iter().all(|&v| v == incoming_vals[0]) {
        // Case 1: All incoming values are strictly identical.
        (incoming_vals[0] != param_val).then_some(incoming_vals[0])
    } else {
        // Case 2: Loop-invariant parameter where non-self incoming values are the same dominating value.
        let mut unique_non_self: Option<ValueId> = None;
        for v in incoming_vals {
            if v == param_val {
                continue;
            }
            match unique_non_self {
                None => unique_non_self = Some(v),
                Some(prev) if prev == v => {}
                Some(_) => return None,
            }
        }
        unique_non_self
    };

    if let Some(incoming) = candidate {
        let dominates_use = def_blocks.get(&incoming).is_some_and(|&def_b| {
            def_b != b_id && crate::jit::opt::loops::dominates(def_b, b_id, idom)
        });
        if dominates_use {
            return Some(incoming);
        }
    }
    None
}

fn propagate_block_param_copies(
    func: &mut IrFunction,
    idom: &FxHashMap<BlockId, BlockId>,
    preds: &[Vec<BlockId>],
) -> bool {
    let mut changed = false;
    let num_blocks = func.blocks().len();
    if num_blocks < 2 {
        return false;
    }

    let entry = func.entry();
    let mut def_blocks: FxHashMap<ValueId, BlockId> = FxHashMap::default();
    for (b_idx, block) in func.blocks().iter().enumerate() {
        let b_id = BlockId(b_idx as u32);
        for &p in &block.params {
            def_blocks.insert(p, b_id);
        }
        for &iv in block.insts() {
            def_blocks.insert(iv, b_id);
        }
    }

    let mut batch: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    for _iter in 0..MAX_PARAM_COPY_PROPAGATION_ITERS {
        batch.clear();

        for (b_idx, b_preds) in preds.iter().enumerate() {
            let b_id = BlockId(b_idx as u32);
            if b_id == entry || b_preds.is_empty() {
                continue;
            }
            for (p_idx, &param_val) in func.block(b_id).params.iter().enumerate() {
                if let Some(incoming) = find_propagatable_param_copy(
                    func,
                    b_id,
                    p_idx,
                    param_val,
                    b_preds,
                    &def_blocks,
                    idom,
                ) {
                    batch.insert(param_val, incoming);
                }
            }
        }
        if batch.is_empty() {
            break;
        }
        func.replace_uses_batch(&batch);
        changed = true;
    }
    changed
}

#[derive(Clone, Copy)]
enum IntCandidate {
    Direct(ValueId),
    SubZero(ValueId),
    Const(i32),
}

fn try_extract_i32_val(func: &IrFunction, val: ValueId) -> Option<IntCandidate> {
    if let Some(ConstValue::F64(f)) = func.const_value(val) {
        if f == 0.0 && f.is_sign_negative() {
            return None;
        }
        if f.fract() == 0.0 && f >= (i32::MIN as f64) && f <= (i32::MAX as f64) {
            return Some(IntCandidate::Const(f as i32));
        }
    }
    if let Some(node) = func.node(val) {
        if node.op == OpCode::I32ToF64 && node.operands().len() == 1 {
            return Some(IntCandidate::Direct(node.operands()[0]));
        }
        if node.op == OpCode::NegF64 && node.operands().len() == 1 {
            let inner = node.operands()[0];
            if let Some(inner_node) = func.node(inner) {
                if inner_node.op == OpCode::I32ToF64 && inner_node.operands().len() == 1 {
                    return Some(IntCandidate::SubZero(inner_node.operands()[0]));
                }
            }
        }
    }
    None
}

fn is_i32_guarded_non_zero_in_block(func: &IrFunction, target_block: BlockId, v: ValueId) -> bool {
    let mut saw_pred = false;
    for blk in func.blocks() {
        let Terminator::Brif { cond, then_block, else_block, .. } = &blk.term else {
            if matches!(&blk.term, Terminator::Jump { target, .. } if *target == target_block) {
                return false;
            }
            continue;
        };
        if *then_block != target_block && *else_block != target_block {
            continue;
        }
        saw_pred = true;
        let is_then = *then_block == target_block && *else_block != target_block;
        let is_else = *else_block == target_block && *then_block != target_block;
        let Some(cnode) = func.node(*cond) else {
            return false;
        };
        let ops = cnode.operands();
        if ops.len() != 2 {
            return false;
        }
        let lhs_is_v = ops[0] == v && func.const_value(ops[1]) == Some(ConstValue::I32(0));
        let rhs_is_v = ops[1] == v && func.const_value(ops[0]) == Some(ConstValue::I32(0));
        let non_zero = if is_then {
            (lhs_is_v && matches!(cnode.op, OpCode::CmpLtI32 | OpCode::CmpGtI32 | OpCode::CmpNeI32))
                || (rhs_is_v
                    && matches!(cnode.op, OpCode::CmpGtI32 | OpCode::CmpLtI32 | OpCode::CmpNeI32))
        } else if is_else {
            (lhs_is_v || rhs_is_v) && cnode.op == OpCode::CmpEqI32
        } else {
            false
        };
        if !non_zero {
            return false;
        }
    }
    saw_pred
}

fn phi_uses_ignore_neg_zero(func: &IrFunction, param_val: ValueId) -> bool {
    let mut saw_use = false;
    for blk in func.blocks() {
        for &iv in &blk.insts {
            let Some(node) = func.node(iv) else { continue };
            if !node.operands().contains(&param_val) {
                continue;
            }
            saw_use = true;
            let safe_use = match node.op {
                OpCode::F64ToInt32
                | OpCode::F64ToI32
                | OpCode::CmpEqF64
                | OpCode::CmpNeF64
                | OpCode::CmpLtF64
                | OpCode::CmpLeF64
                | OpCode::CmpGtF64
                | OpCode::CmpGeF64 => true,
                OpCode::ModF64 => func.blocks().iter().all(|b2| {
                    !matches!(b2.term, Terminator::Return { value: Some(r) } if r == iv)
                        && b2.insts.iter().all(|&u| {
                            func.node(u).is_none_or(|un| {
                                !un.operands().contains(&iv)
                                    || matches!(un.op, OpCode::F64ToInt32 | OpCode::F64ToI32)
                            })
                        })
                }),
                _ => false,
            };
            if !safe_use {
                return false;
            }
        }
    }
    saw_use
}

fn collect_incoming_float_phi_edges(
    func: &IrFunction,
    b_id: BlockId,
    p_idx: usize,
    param_val: ValueId,
) -> Option<Vec<(BlockId, usize, ValueId)>> {
    let uses_ignore_neg_zero = phi_uses_ignore_neg_zero(func, param_val);
    let mut incoming_edges: Vec<(BlockId, usize, ValueId)> = Vec::new();
    for (pred_idx, pred_b) in func.blocks().iter().enumerate() {
        let pred_id = BlockId(pred_idx as u32);
        let mut check_arg = |branch_idx: usize, arg: ValueId| -> bool {
            if arg == param_val {
                incoming_edges.push((pred_id, branch_idx, arg));
                return true;
            }
            match try_extract_i32_val(func, arg) {
                Some(IntCandidate::SubZero(v)) => {
                    // Narrowing `-v` to `SubI32Ovf(0, v)` bails cleanly on `i32::MIN`, so the
                    // only silent hazard is turning `-0.0` into `+0` when `v == 0` is observable.
                    let safe = matches!(
                        func.const_value(v),
                        Some(ConstValue::I32(c)) if c != 0 && c != i32::MIN
                    ) || is_i32_guarded_non_zero_in_block(func, pred_id, v)
                        || uses_ignore_neg_zero;
                    if !safe {
                        return false;
                    }
                    incoming_edges.push((pred_id, branch_idx, arg));
                    true
                }
                Some(IntCandidate::Const(_) | IntCandidate::Direct(_)) => {
                    incoming_edges.push((pred_id, branch_idx, arg));
                    true
                }
                None => false,
            }
        };
        match &pred_b.term {
            Terminator::Jump { target, args } => {
                if *target == b_id && p_idx < args.len() && !check_arg(0, args[p_idx]) {
                    return None;
                }
            }
            Terminator::Brif { then_block, then_args, else_block, else_args, .. } => {
                if *then_block == b_id && p_idx < then_args.len() && !check_arg(1, then_args[p_idx])
                {
                    return None;
                }
                if *else_block == b_id && p_idx < else_args.len() && !check_arg(2, else_args[p_idx])
                {
                    return None;
                }
            }
            _ => {}
        }
    }
    if incoming_edges.is_empty() {
        None
    } else {
        Some(incoming_edges)
    }
}

fn rewrite_narrowed_phi_incoming_edges(
    func: &mut IrFunction,
    p_idx: usize,
    param_val: ValueId,
    incoming_edges: Vec<(BlockId, usize, ValueId)>,
) {
    for (pred_id, branch_idx, arg) in incoming_edges {
        let i32_val = if arg == param_val {
            param_val
        } else {
            let Some(cand) = try_extract_i32_val(func, arg) else {
                continue;
            };
            match cand {
                IntCandidate::Direct(v) => v,
                IntCandidate::Const(c) => func.get_or_create_const_i32(c),
                IntCandidate::SubZero(v) => {
                    let zero = func.get_or_create_const_i32(0);
                    func.push_inst(pred_id, PushableOp::SubI32Ovf, vec![zero, v], IrType::I32)
                }
            }
        };

        let b = func.block_mut(pred_id);
        match (&mut b.term, branch_idx) {
            (Terminator::Jump { args, .. }, 0) => {
                args[p_idx] = i32_val;
            }
            (Terminator::Brif { then_args, .. }, 1) => {
                then_args[p_idx] = i32_val;
            }
            (Terminator::Brif { else_args, .. }, 2) => {
                else_args[p_idx] = i32_val;
            }
            _ => {}
        }
    }
}

/// Narrows float block parameters (phis) that only receive integer conversions (e.g. from
/// `h = -h` or integer arithmetic branches) back into `IrType::I32`.
fn narrow_demoted_float_phis(func: &mut IrFunction) {
    let num_blocks = func.blocks().len();
    for b_idx in 0..num_blocks {
        let b_id = BlockId(b_idx as u32);
        let params = func.block(b_id).params.clone();
        if params.is_empty() {
            continue;
        }

        for (p_idx, &param_val) in params.iter().enumerate() {
            if func.value_type(param_val) != IrType::F64
                || func.blocks().iter().any(|blk| {
                    matches!(blk.term, Terminator::Return { value: Some(rv) } if rv == param_val)
                })
            {
                continue;
            }

            let used_as_other_edge_arg = func.blocks().iter().any(|blk| match &blk.term {
                Terminator::Jump { target, args } => args
                    .iter()
                    .enumerate()
                    .any(|(i, &a)| a == param_val && (*target != b_id || i != p_idx)),
                Terminator::Brif { then_block, then_args, else_block, else_args, .. } => {
                    then_args
                        .iter()
                        .enumerate()
                        .any(|(i, &a)| a == param_val && (*then_block != b_id || i != p_idx))
                        || else_args
                            .iter()
                            .enumerate()
                            .any(|(i, &a)| a == param_val && (*else_block != b_id || i != p_idx))
                }
                _ => false,
            });
            if used_as_other_edge_arg {
                continue;
            }

            let Some(incoming_edges) =
                collect_incoming_float_phi_edges(func, b_id, p_idx, param_val)
            else {
                continue;
            };

            rewrite_narrowed_phi_incoming_edges(func, p_idx, param_val, incoming_edges);

            func.set_param_type(param_val, IrType::I32);
            let f64_val =
                func.prepend_inst(b_id, PushableOp::I32ToF64, vec![param_val], IrType::F64);
            func.replace_all_uses(param_val, f64_val);
            func.replace_node_operand(f64_val, f64_val, param_val);

            let num_blocks_cleanup = func.blocks().len();
            for bi in 0..num_blocks_cleanup {
                let pred_b = func.block_mut(BlockId(bi as u32));
                match &mut pred_b.term {
                    Terminator::Jump { target, args } if *target == b_id => {
                        if p_idx < args.len() && args[p_idx] == f64_val {
                            args[p_idx] = param_val;
                        }
                    }
                    Terminator::Brif { then_block, then_args, else_block, else_args, .. } => {
                        if *then_block == b_id
                            && p_idx < then_args.len()
                            && then_args[p_idx] == f64_val
                        {
                            then_args[p_idx] = param_val;
                        }
                        if *else_block == b_id
                            && p_idx < else_args.len()
                            && else_args[p_idx] == f64_val
                        {
                            else_args[p_idx] = param_val;
                        }
                    }
                    _ => {}
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
enum BranchCondContext {
    ThenBranch(ValueId),
    ElseBranch(ValueId),
}

fn get_block_branch_context(func: &IrFunction, b_id: BlockId) -> Option<BranchCondContext> {
    get_block_branch_context_depth(func, b_id, 0)
}

fn get_block_branch_context_depth(
    func: &IrFunction,
    b_id: BlockId,
    depth: usize,
) -> Option<BranchCondContext> {
    if depth > 3 {
        return None;
    }
    let mut single_pred_ctx = None;
    let mut count = 0;
    for (idx, b) in func.blocks().iter().enumerate() {
        let p_id = BlockId(idx as u32);
        match &b.term {
            Terminator::Brif { cond, then_block, else_block, .. } => {
                if *then_block == b_id && *else_block != b_id {
                    count += 1;
                    if count > 1 {
                        return None;
                    }
                    single_pred_ctx = Some(BranchCondContext::ThenBranch(*cond));
                } else if *else_block == b_id && *then_block != b_id {
                    count += 1;
                    if count > 1 {
                        return None;
                    }
                    single_pred_ctx = Some(BranchCondContext::ElseBranch(*cond));
                }
            }
            Terminator::Jump { target, .. } if *target == b_id => {
                count += 1;
                if count > 1 {
                    return None;
                }
                single_pred_ctx = get_block_branch_context_depth(func, p_id, depth + 1);
            }
            _ => {}
        }
    }
    single_pred_ctx
}

mod bounds;
pub(crate) use bounds::get_known_upper_bound;
use bounds::*;
pub use bounds::{is_known_non_negative, is_known_non_negative_in_block};

mod fold;
mod fold_misc;
mod pass;
pub use pass::*;
