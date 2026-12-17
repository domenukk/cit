//! Loop-Invariant Code Motion (LICM).
//!
//! Identifies natural loops, finds pre-header blocks, computes memory write safety
//! gates, enforces overflow-guarded arithmetic safety, and hoists loop-invariant
//! computations to pre-headers.

use crate::jit::ir::{
    effect_of, BlockId, ConstValue, Effect, IrFunction, IrType, Node, OpCode, Operands,
    PreHeaderBoundsGuard, PushableOp, Terminator, ValueId,
};
use crate::jit::opt::cse::{get_index_key, IndexKey, Partition};
use crate::jit::opt::loops::{
    analyze_loop_induction_variables, compute_idom, dominates, find_natural_loops,
    resolve_loop_param_alias, LoopInductionVariable,
};
use rustc_hash::FxHashMap;
use std::collections::{HashMap, HashSet};

/// Runs Loop-Invariant Code Motion (LICM) on `func`.
pub fn run_licm(func: &mut IrFunction) {
    let empty = HashMap::new();
    run_licm_with_callees(func, &empty);
}

/// Runs Loop-Invariant Code Motion (LICM) on `func` with interprocedural callee summaries.
pub fn run_licm_with_callees(
    func: &mut IrFunction,
    callee_summaries: &HashMap<crate::jit::ir::CalleeId, crate::jit::opt::sra::CalleeEscapeSummary>,
) {
    if func.blocks().len() < 2 {
        return;
    }

    let mut changed = true;
    let mut pass = 0;
    while changed && pass < 8 {
        changed = false;
        pass += 1;
        let mut idom = compute_idom(func);
        let loops = find_natural_loops(func, &idom);
        if loops.is_empty() {
            return;
        }

        for nl in &loops {
            let blocks_before = func.blocks().len();
            if let Some(pre_header) = find_or_create_pre_header(func, nl.header, &nl.blocks) {
                if func.blocks().len() != blocks_before {
                    idom = compute_idom(func);
                }
                if hoist_invariants_for_loop(
                    func,
                    pre_header,
                    nl.header,
                    &nl.blocks,
                    &idom,
                    callee_summaries,
                ) {
                    changed = true;
                }
            }
        }
    }

    // Loop load-store promotion (arrays + object fields)
    let mut idom = compute_idom(func);
    let mut loops = find_natural_loops(func, &idom);
    let mut promo_changed = true;
    let mut promo_pass = 0;
    while promo_changed && promo_pass < 64 {
        promo_changed = false;
        promo_pass += 1;
        for nl in &loops {
            let blocks_before = func.blocks().len();
            if let Some(pre_header) = find_or_create_pre_header(func, nl.header, &nl.blocks) {
                if func.blocks().len() != blocks_before {
                    idom = compute_idom(func);
                    loops = find_natural_loops(func, &idom);
                    promo_changed = true;
                    break;
                }
                if promote_loop_carried_array_loads(func, pre_header, nl.header, &nl.blocks, &idom)
                    || crate::jit::opt::licm_fields::promote_loop_carried_field_loads(
                        func, pre_header, nl.header, &nl.blocks, &idom,
                    )
                {
                    promo_changed = true;
                    break;
                }
            }
        }
    }

    // After LICM hoisting and load promotion, perform induction variable strength reduction.
    let blocks_len = func.blocks().len();

    for nl in &loops {
        if let Some(pre_header) = find_or_create_pre_header(func, nl.header, &nl.blocks) {
            strength_reduce_ivs(func, pre_header, nl.header, &nl.blocks);
        }
    }

    // Loop shape and bounds guard hoisting (Loop BCE).
    if func.blocks().len() != blocks_len {
        idom = compute_idom(func);
        loops = find_natural_loops(func, &idom);
    }

    for nl in &loops {
        if let Some(pre_header) = find_or_create_pre_header(func, nl.header, &nl.blocks) {
            hoist_shape_and_bounds_guards(func, pre_header, nl.header, &nl.blocks);
        }
    }
}

fn find_or_create_pre_header(
    func: &mut IrFunction,
    header: BlockId,
    loop_blocks: &HashSet<BlockId>,
) -> Option<BlockId> {
    let num_blocks = func.blocks().len();
    let mut outside_preds = Vec::new();
    for i in 0..num_blocks {
        let b_id = BlockId(i as u32);
        if loop_blocks.contains(&b_id) {
            continue;
        }
        let b = func.block(b_id);
        let has_edge = match &b.term {
            crate::jit::ir::Terminator::Jump { target, .. } => *target == header,
            crate::jit::ir::Terminator::Brif { then_block, else_block, .. } => {
                *then_block == header || *else_block == header
            }
            _ => false,
        };
        if has_edge {
            outside_preds.push(b_id);
        }
    }

    if outside_preds.is_empty() {
        None
    } else if outside_preds.len() == 1
        && matches!(
            &func.block(outside_preds[0]).term,
            crate::jit::ir::Terminator::Jump { target, .. } if *target == header
        )
    {
        Some(outside_preds[0])
    } else {
        let header_params = func.block(header).params.clone();
        let pre_header = func.add_block();
        let mut pre_header_args = Vec::new();
        for &p in &header_params {
            let ty = func.value_type(p);
            let new_p = func.add_block_param(pre_header, ty);
            pre_header_args.push(new_p);
        }
        func.block_mut(pre_header).term =
            crate::jit::ir::Terminator::Jump { target: header, args: pre_header_args };

        for pred_id in outside_preds {
            let term = &mut func.block_mut(pred_id).term;
            match term {
                crate::jit::ir::Terminator::Jump { target: ref mut t, .. } => {
                    if *t == header {
                        *t = pre_header;
                    }
                }
                crate::jit::ir::Terminator::Brif {
                    then_block: ref mut tb,
                    else_block: ref mut eb,
                    ..
                } => {
                    if *tb == header {
                        *tb = pre_header;
                    }
                    if *eb == header {
                        *eb = pre_header;
                    }
                }
                _ => {}
            }
        }

        Some(pre_header)
    }
}

fn get_write_partition(func: &IrFunction, inst_id: ValueId, node: &Node) -> Option<Partition> {
    match node.op {
        OpCode::SetField => {
            let meta_opt = func.field_meta(inst_id).or_else(|| match &node.operands {
                Operands::SetField { meta, .. } => Some(meta.clone()),
                _ => None,
            });
            let ops = node.operands();
            if let (Some((shape_id, slot_index)), false) =
                (meta_opt.and_then(|m| m.as_mono()), ops.is_empty())
            {
                let base = func.resolve_origin_alloc(ops[0]).unwrap_or(ops[0]);
                Some(Partition::Field(base.0, shape_id.as_u32(), slot_index.as_u32()))
            } else {
                Some(Partition::GlobalHeap)
            }
        }
        OpCode::Store => {
            let ops = node.operands();
            if ops.len() >= 2 {
                let base = func.resolve_origin_alloc(ops[0]).unwrap_or(ops[0]);
                let ik = get_index_key(func, ops[1]);
                Some(Partition::ArrayElem(base.0, ik))
            } else {
                None
            }
        }
        OpCode::StoreRaw => {
            if let Operands::StoreRaw { addr_val, .. } = node.operands {
                let base = func.resolve_origin_alloc(addr_val[0]).unwrap_or(addr_val[0]);
                let ik = get_index_key(func, addr_val[1]);
                Some(Partition::ArrayElem(base.0, ik))
            } else if node.operands().len() >= 2 {
                let ops = node.operands();
                let base = func.resolve_origin_alloc(ops[0]).unwrap_or(ops[0]);
                let ik = get_index_key(func, ops[1]);
                Some(Partition::ArrayElem(base.0, ik))
            } else {
                None
            }
        }
        OpCode::StoreContextSlot => {
            let ops = node.operands();
            if ops.len() >= 2 {
                if let Some(crate::jit::ir::ConstValue::I32(s)) = func.const_value(ops[1]) {
                    let base = func.resolve_origin_alloc(ops[0]).unwrap_or(ops[0]);
                    Some(Partition::Context(base.0, s as u32))
                } else {
                    None
                }
            } else {
                None
            }
        }
        _ => None,
    }
}

fn get_read_partition(func: &IrFunction, inst_id: ValueId, node: &Node) -> Option<Partition> {
    match node.op {
        OpCode::GetField => {
            let meta_opt = func.field_meta(inst_id).or_else(|| match &node.operands {
                Operands::GetField { meta, .. } => Some(meta.clone()),
                _ => None,
            });
            let ops = node.operands();
            if let (Some((shape_id, slot_index)), false) =
                (meta_opt.and_then(|m| m.as_mono()), ops.is_empty())
            {
                let base = func.resolve_origin_alloc(ops[0]).unwrap_or(ops[0]);
                Some(Partition::Field(base.0, shape_id.as_u32(), slot_index.as_u32()))
            } else {
                Some(Partition::GlobalHeap)
            }
        }
        OpCode::LoadContextSlot => {
            let ops = node.operands();
            if ops.len() >= 2 {
                if let Some(crate::jit::ir::ConstValue::I32(s)) = func.const_value(ops[1]) {
                    let base = func.resolve_origin_alloc(ops[0]).unwrap_or(ops[0]);
                    Some(Partition::Context(base.0, s as u32))
                } else {
                    None
                }
            } else {
                None
            }
        }
        OpCode::Load | OpCode::LoadRaw => {
            let ops = node.operands();
            if ops.len() >= 2 {
                let base = func.resolve_origin_alloc(ops[0]).unwrap_or(ops[0]);
                let ik = get_index_key(func, ops[1]);
                Some(Partition::ArrayElem(base.0, ik))
            } else {
                None
            }
        }
        OpCode::ArrayLen => {
            let ops = node.operands();
            if !ops.is_empty() {
                let base = func.resolve_origin_alloc(ops[0]).unwrap_or(ops[0]);
                Some(Partition::ArrayLen(base.0))
            } else {
                None
            }
        }
        _ => None,
    }
}

pub(super) fn bases_provably_disjoint(func: &IrFunction, a: ValueId, b: ValueId) -> bool {
    match (func.resolve_origin_alloc(a), func.resolve_origin_alloc(b)) {
        (Some(alloc_a), Some(alloc_b)) => alloc_a != alloc_b,
        _ => false,
    }
}

fn partitions_conflict(func: &IrFunction, w: &Partition, r: &Partition) -> bool {
    match (w, r) {
        (Partition::GlobalHeap, _) | (_, Partition::GlobalHeap) => true,
        (Partition::Field(_b1, s1, f1), Partition::Field(_b2, s2, f2)) => s1 == s2 && f1 == f2,
        (Partition::Context(c1, s1), Partition::Context(c2, s2)) => {
            s1 == s2 && !bases_provably_disjoint(func, ValueId(*c1), ValueId(*c2))
        }
        (Partition::ArrayLen(b1), Partition::ArrayLen(b2)) => {
            !bases_provably_disjoint(func, ValueId(*b1), ValueId(*b2))
        }
        (Partition::ArrayElem(b1, i1), Partition::ArrayElem(b2, i2)) => {
            if bases_provably_disjoint(func, ValueId(*b1), ValueId(*b2)) {
                false
            } else {
                i1 == i2 || matches!(i1, IndexKey::Var(_)) || matches!(i2, IndexKey::Var(_))
            }
        }
        (Partition::ArrayElem(b1, i1), Partition::Field(b2, s2, slot))
        | (Partition::Field(b2, s2, slot), Partition::ArrayElem(b1, i1)) => {
            let array_shape = crate::jit::ir::ShapeId::ARRAY.as_u32();
            let store_matches_field_shape = *s2 == array_shape
                || func
                    .resolve_origin_alloc(ValueId(*b1))
                    .and_then(|a| func.alloc_shape_id(a))
                    .is_some_and(|s| s.as_u32() == *s2);
            if !store_matches_field_shape
                || bases_provably_disjoint(func, ValueId(*b1), ValueId(*b2))
            {
                false
            } else {
                match i1 {
                    IndexKey::Const(c) if *c >= 0 => (*c as u32) == *slot,
                    _ => true,
                }
            }
        }
        _ => false,
    }
}

/// Evaluates whether the loop header is statically guaranteed to enter a specific body block
/// inside `loop_blocks` on trip 0 when entered from `pre_header`.
pub(crate) fn loop_always_enters_body(
    func: &IrFunction,
    header: BlockId,
    pre_header: BlockId,
    loop_blocks: &HashSet<BlockId>,
) -> Option<BlockId> {
    let pre_args: &[ValueId] = match &func.block(pre_header).term {
        Terminator::Jump { target, args } if *target == header => args.as_slice(),
        Terminator::Brif { then_block, then_args, else_block, else_args, .. } => {
            if *then_block == header && *else_block != header {
                then_args.as_slice()
            } else if *else_block == header && *then_block != header {
                else_args.as_slice()
            } else {
                &[]
            }
        }
        _ => &[],
    };
    let h_params = &func.block(header).params;
    let resolve_entry_const_i32 = |v: ValueId| -> Option<i32> {
        if let Some(ConstValue::I32(c)) = func.const_value(v) {
            return Some(c);
        }
        let idx = h_params.iter().position(|&p| p == v)?;
        let init = *pre_args.get(idx)?;
        match func.const_value(init) {
            Some(ConstValue::I32(c)) => Some(c),
            _ => None,
        }
    };
    match &func.block(header).term {
        Terminator::Jump { target, .. } if loop_blocks.contains(target) => Some(*target),
        Terminator::Brif { cond, then_block, else_block, .. } => {
            let taken_then = if let Some(c) = resolve_entry_const_i32(*cond) {
                Some(c != 0)
            } else {
                func.node(*cond).and_then(|n| {
                    let ops = n.operands();
                    if ops.len() != 2 {
                        return None;
                    }
                    let a = resolve_entry_const_i32(ops[0])?;
                    let b = resolve_entry_const_i32(ops[1])?;
                    match n.op {
                        OpCode::CmpLtI32 => Some(a < b),
                        OpCode::CmpLeI32 => Some(a <= b),
                        OpCode::CmpGtI32 => Some(a > b),
                        OpCode::CmpGeI32 => Some(a >= b),
                        OpCode::CmpEqI32 => Some(a == b),
                        OpCode::CmpNeI32 => Some(a != b),
                        _ => None,
                    }
                })
            }?;
            let chosen = if taken_then { *then_block } else { *else_block };
            loop_blocks.contains(&chosen).then_some(chosen)
        }
        _ => None,
    }
}

type ParamIncomingMap = HashMap<ValueId, Vec<(BlockId, ValueId)>>;

fn collect_loop_param_incoming(
    func: &IrFunction,
    header: BlockId,
    pre_header: BlockId,
    loop_blocks: &HashSet<BlockId>,
) -> (ParamIncomingMap, HashMap<ValueId, ValueId>) {
    let num_blocks = func.blocks().len();
    let mut param_incoming: ParamIncomingMap = HashMap::new();
    let mut pre_header_init: HashMap<ValueId, ValueId> = HashMap::new();

    for i in 0..num_blocks {
        let pred_id = BlockId(i as u32);
        let pred_block = func.block(pred_id);
        let targets = match &pred_block.term {
            crate::jit::ir::Terminator::Jump { target, args } => vec![(*target, args.as_slice())],
            crate::jit::ir::Terminator::Brif {
                then_block,
                then_args,
                else_block,
                else_args,
                ..
            } => vec![(*then_block, then_args.as_slice()), (*else_block, else_args.as_slice())],
            _ => Vec::new(),
        };
        for (target, args) in targets {
            if loop_blocks.contains(&target) {
                let target_params = &func.block(target).params;
                for (idx, &p) in target_params.iter().enumerate() {
                    if idx < args.len() {
                        param_incoming.entry(p).or_default().push((pred_id, args[idx]));
                        if pred_id == pre_header && target == header {
                            pre_header_init.insert(p, args[idx]);
                        }
                    }
                }
            }
        }
    }
    (param_incoming, pre_header_init)
}

struct InvariantCtx<'a> {
    func: &'a IrFunction,
    loop_blocks: &'a HashSet<BlockId>,
    known_invariant: &'a HashMap<ValueId, ValueId>,
    param_incoming: &'a ParamIncomingMap,
}

impl InvariantCtx<'_> {
    fn out_of_loop_arg_matches(&self, arg: ValueId, init_val: ValueId) -> bool {
        if let Some(&inv) = self.known_invariant.get(&arg) {
            inv == init_val
        } else if arg == init_val {
            true
        } else if let (Some(c1), Some(c2)) =
            (self.func.const_value(arg), self.func.const_value(init_val))
        {
            c1 == c2
        } else {
            false
        }
    }

    fn is_val_invariant_or_self(
        &self,
        val: ValueId,
        target_p: ValueId,
        init_val: ValueId,
        visited: &mut HashSet<ValueId>,
    ) -> bool {
        if val == target_p {
            return true;
        }
        if let Some(&inv) = self.known_invariant.get(&val) {
            return inv == init_val;
        }
        if val == init_val {
            return true;
        }
        if let (Some(c1), Some(c2)) = (self.func.const_value(val), self.func.const_value(init_val))
        {
            return c1 == c2;
        }
        if visited.contains(&val) {
            return true;
        }
        visited.insert(val);
        let Some(incoming) = self.param_incoming.get(&val) else {
            return false;
        };
        for &(pred_id, arg) in incoming {
            let ok = if !self.loop_blocks.contains(&pred_id) {
                self.out_of_loop_arg_matches(arg, init_val)
            } else {
                self.is_val_invariant_or_self(arg, target_p, init_val, visited)
            };
            if !ok {
                return false;
            }
        }
        true
    }
}

fn resolve_non_header_param_init(
    func: &IrFunction,
    incoming: &[(BlockId, ValueId)],
    known_invariant: &HashMap<ValueId, ValueId>,
    invariant_vals: &HashSet<ValueId>,
) -> Option<ValueId> {
    if incoming.is_empty() {
        return None;
    }
    let mut resolved_init = None;
    for &(_pred, arg) in incoming {
        let init = if let Some(&inv) = known_invariant.get(&arg) {
            Some(inv)
        } else if invariant_vals.contains(&arg) || func.const_value(arg).is_some() {
            Some(arg)
        } else {
            None
        }?;
        match resolved_init {
            None => resolved_init = Some(init),
            Some(r) if r == init => {}
            Some(r) => {
                let (Some(c1), Some(c2)) = (func.const_value(r), func.const_value(init)) else {
                    return None;
                };
                if c1 != c2 {
                    return None;
                }
            }
        }
    }
    resolved_init
}

fn find_invariant_header_params(
    func: &IrFunction,
    header: BlockId,
    pre_header: BlockId,
    loop_blocks: &HashSet<BlockId>,
    invariant_vals: &HashSet<ValueId>,
) -> HashMap<ValueId, ValueId> {
    let mut known_invariant: HashMap<ValueId, ValueId> = HashMap::new();
    let header_params = &func.block(header).params;
    if header_params.is_empty() {
        return known_invariant;
    }

    let (param_incoming, pre_header_init) =
        collect_loop_param_incoming(func, header, pre_header, loop_blocks);

    let mut changed = true;
    while changed {
        changed = false;
        for &p in header_params {
            if known_invariant.contains_key(&p) {
                continue;
            }
            let (Some(incoming), Some(&init_val)) =
                (param_incoming.get(&p), pre_header_init.get(&p))
            else {
                continue;
            };
            let all_ok = {
                let ctx = InvariantCtx {
                    func,
                    loop_blocks,
                    known_invariant: &known_invariant,
                    param_incoming: &param_incoming,
                };
                incoming.iter().all(|&(pred_id, arg)| {
                    if !loop_blocks.contains(&pred_id) {
                        ctx.out_of_loop_arg_matches(arg, init_val)
                    } else {
                        let mut visited = HashSet::new();
                        ctx.is_val_invariant_or_self(arg, p, init_val, &mut visited)
                    }
                })
            };
            if all_ok {
                known_invariant.insert(p, init_val);
                changed = true;
            }
        }
    }

    let mut changed_prop = true;
    while changed_prop {
        changed_prop = false;
        for &b_id in loop_blocks {
            if b_id == header {
                continue;
            }
            for &p in &func.block(b_id).params {
                if known_invariant.contains_key(&p) {
                    continue;
                }
                if let Some(incoming) = param_incoming.get(&p) {
                    if let Some(init) = resolve_non_header_param_init(
                        func,
                        incoming,
                        &known_invariant,
                        invariant_vals,
                    ) {
                        known_invariant.insert(p, init);
                        changed_prop = true;
                    }
                }
            }
        }
    }

    known_invariant
}

mod guards;
mod hoist;
mod promote;
pub use guards::*;
use hoist::*;
pub use promote::*;
