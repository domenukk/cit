//! Isomorphic loop-carried `F64X2` recurrence SLP & independent `divpd` coalescing (`simd_opt::slp`).
//!
//! Optimizes single-block rotated pure numeric loops (such as unrolled 2D/3D N-body and DSP
//! simulation steps) in Cranelift IR with 100% IEEE-754 bit-exactness:
//! 1. Discovers structurally isomorphic pairs of `f64` loop-carried block parameters `(p_a, p_b)`
//!    via seed-and-extend co-use propagation and keeps them packed in `types::F64X2` registers
//!    across all loop iterations (halving FP ALU instructions and XMM register pressure).
//! 2. Schedules downward-closed pre-division pure expressions ahead of independent `DivF64`
//!    nodes and coalesces pairs of independent `f64` divisions into 128-bit `F64X2` `fdiv` (`divpd`).

use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{
    types, Block as ClifBlock, BlockArg, InstBuilder, MemFlagsData, Value,
};
use cranelift_frontend::FunctionBuilder;
use rustc_hash::{FxHashMap, FxHashSet};

use super::SimdLoopOptimizer;
use crate::jit::ir::{BlockId, ConstValue, IrFunction, IrType, OpCode, Terminator, ValueId};
use crate::jit::opt::loops::{InvariantBasePin, InvariantElemPin};

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum SlpOperandKey {
    Paired(usize),
    Shared(ValueId),
}

struct SlpPlan {
    cond: ValueId,
    then_args: Vec<ValueId>,
    else_block: BlockId,
    else_args: Vec<ValueId>,
    param_pairs: Vec<(usize, usize)>,
    inst_pairs: Vec<(ValueId, ValueId)>,
    paired_lookup: FxHashMap<ValueId, (usize, u8)>,
    stage0a_insts: Vec<ValueId>,
    stage0_sqrts: Vec<ValueId>,
    stage0b_insts: Vec<ValueId>,
    stage1_divs: Vec<ValueId>,
    stage2_insts: Vec<ValueId>,
}

fn is_pure_slp_compatible_inst(func: &IrFunction, inst_id: ValueId) -> bool {
    let Some(node) = func.node(inst_id) else { return false };
    match node.op {
        OpCode::ConstI32
        | OpCode::ConstF64
        | OpCode::AddF64
        | OpCode::SubF64
        | OpCode::MulF64
        | OpCode::DivF64
        | OpCode::NegF64
        | OpCode::AbsF64
        | OpCode::SqrtF64
        | OpCode::I32ToF64
        | OpCode::CmpLtF64
        | OpCode::CmpLeF64
        | OpCode::CmpGtF64
        | OpCode::CmpGeF64
        | OpCode::CmpEqF64
        | OpCode::CmpNeF64
        | OpCode::AddI32
        | OpCode::SubI32
        | OpCode::MulI32
        | OpCode::BitAndI32
        | OpCode::BitOrI32
        | OpCode::BitXorI32
        | OpCode::ShlI32
        | OpCode::ShrI32
        | OpCode::CmpLtI32
        | OpCode::CmpLeI32
        | OpCode::CmpGtI32
        | OpCode::CmpGeI32
        | OpCode::CmpEqI32
        | OpCode::CmpNeI32
        | OpCode::NotBool => true,
        OpCode::AddI32Ovf | OpCode::SubI32Ovf | OpCode::MulI32Ovf => {
            func.is_overflow_proven(inst_id)
        }
        _ => false,
    }
}

fn hash_expr_shape(
    func: &IrFunction,
    block_insts: &FxHashSet<ValueId>,
    param_set: &FxHashSet<ValueId>,
    val: ValueId,
    depth: u8,
) -> u64 {
    if param_set.contains(&val) {
        return 0x517C_C1B7_2722_0A95;
    }
    if !block_insts.contains(&val) || depth == 0 {
        return 0x9E37_79B9_7F4A_7C15;
    }
    let Some(node) = func.node(val) else { return 1 };
    let mut h = (node.op as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    for (i, &op) in node.operands().iter().enumerate() {
        let sub = hash_expr_shape(func, block_insts, param_set, op, depth - 1);
        h ^= sub.rotate_left(((i + 1) * 13) as u32);
    }
    h
}

fn compute_f64_param_signatures(
    func: &IrFunction,
    block: &crate::jit::ir::Block,
    then_args: &[ValueId],
) -> FxHashMap<ValueId, u64> {
    let block_insts: FxHashSet<ValueId> = block.insts().iter().copied().collect();
    let param_set: FxHashSet<ValueId> = block.params.iter().copied().collect();
    let mut uses: FxHashMap<ValueId, u64> = FxHashMap::default();
    for &inst in block.insts() {
        if let Some(node) = func.node(inst) {
            for (pos, &op) in node.operands().iter().enumerate() {
                if param_set.contains(&op) {
                    let mix = ((node.op as u64) << 8) ^ (pos as u64 + 1);
                    let entry = uses.entry(op).or_insert(0);
                    *entry = entry.wrapping_add(mix.wrapping_mul(0x94D0_49BB_1331_11EB));
                }
            }
        }
    }
    let mut sigs = FxHashMap::default();
    for (idx, &p) in block.params.iter().enumerate() {
        if func.value_type(p) == IrType::F64 && then_args[idx] != p {
            let back_h = hash_expr_shape(func, &block_insts, &param_set, then_args[idx], 4);
            let use_h = uses.get(&p).copied().unwrap_or(0);
            sigs.insert(p, back_h ^ use_h.rotate_left(19));
        }
    }
    sigs
}

fn is_pairable_f64_op(op: OpCode) -> bool {
    matches!(
        op,
        OpCode::AddF64
            | OpCode::SubF64
            | OpCode::MulF64
            | OpCode::DivF64
            | OpCode::NegF64
            | OpCode::AbsF64
            | OpCode::SqrtF64
    )
}

type InstPairList = Vec<(ValueId, ValueId)>;
type PairedLookupMap = FxHashMap<ValueId, (usize, u8)>;

fn greedy_pair_insts(
    func: &IrFunction,
    insts: &[ValueId],
    param_pairs: &[(usize, usize)],
    params: &[ValueId],
) -> (InstPairList, PairedLookupMap) {
    let mut inst_pos: FxHashMap<ValueId, usize> = FxHashMap::default();
    for (idx, &iv) in insts.iter().enumerate() {
        inst_pos.insert(iv, idx);
    }
    let mut lookup: FxHashMap<ValueId, (usize, u8)> = FxHashMap::default();
    for (pair_idx, &(ia, ib)) in param_pairs.iter().enumerate() {
        lookup.insert(params[ia], (pair_idx, 0));
        lookup.insert(params[ib], (pair_idx, 1));
    }
    let mut inst_pairs: Vec<(ValueId, ValueId)> = Vec::new();
    let mut next_pair_id = param_pairs.len();

    loop {
        let prev_pairs = inst_pairs.len();
        let mut pending_lane0: FxHashMap<(OpCode, SlpOperandKey, SlpOperandKey), Vec<ValueId>> =
            FxHashMap::default();

        for &inst in insts {
            if lookup.contains_key(&inst) || func.value_type(inst) != IrType::F64 {
                continue;
            }
            let Some(node) = func.node(inst) else { continue };
            if !is_pairable_f64_op(node.op) {
                continue;
            }
            let ops = node.operands();
            let classify =
                |v: ValueId, map: &FxHashMap<ValueId, (usize, u8)>| -> (SlpOperandKey, u8) {
                    if let Some(&(pid, lane)) = map.get(&v) {
                        (SlpOperandKey::Paired(pid), 1 << lane)
                    } else {
                        (SlpOperandKey::Shared(v), 0b11)
                    }
                };
            let (k0, m0) = classify(ops[0], &lookup);
            let (k1, m1) = if ops.len() > 1 {
                classify(ops[1], &lookup)
            } else {
                (SlpOperandKey::Shared(ValueId(u32::MAX)), 0b11)
            };
            let lane_mask = m0 & m1;
            let has_paired_input =
                matches!(k0, SlpOperandKey::Paired(_)) || matches!(k1, SlpOperandKey::Paired(_));
            if !has_paired_input {
                continue;
            }
            let sig = (node.op, k0, k1);
            if (lane_mask & 0b10) != 0 {
                if let Some(queue) = pending_lane0.get_mut(&sig) {
                    if !queue.is_empty() {
                        let l0_inst = queue.remove(0);
                        lookup.insert(l0_inst, (next_pair_id, 0));
                        lookup.insert(inst, (next_pair_id, 1));
                        inst_pairs.push((l0_inst, inst));
                        next_pair_id += 1;
                        continue;
                    }
                }
            }
            if (lane_mask & 0b01) != 0 {
                pending_lane0.entry(sig).or_default().push(inst);
            }
        }

        if inst_pairs.len() == prev_pairs {
            break;
        }
    }

    let _ = inst_pos;
    (inst_pairs, lookup)
}

fn schedule_merged_inst_list(
    func: &IrFunction,
    list: &[ValueId],
    paired_lookup: &FxHashMap<ValueId, (usize, u8)>,
    partner_l0: &FxHashMap<ValueId, (usize, ValueId)>,
) -> Option<Vec<ValueId>> {
    let list_set: FxHashSet<ValueId> = list.iter().copied().collect();
    // Map every lane-0 instruction in `list` to its lane-1 representative so dependencies resolve on lane-1.
    let mut rep_of: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    for (&l1, &(_, l0)) in partner_l0 {
        if list_set.contains(&l0) && list_set.contains(&l1) {
            rep_of.insert(l0, l1);
        }
    }
    let items: Vec<ValueId> =
        list.iter().copied().filter(|iv| !matches!(paired_lookup.get(iv), Some(&(_, 0)))).collect();
    let item_set: FxHashSet<ValueId> = items.iter().copied().collect();
    let mut emitted: FxHashSet<ValueId> = FxHashSet::default();
    let mut scheduled: Vec<ValueId> = Vec::with_capacity(items.len());
    let mut remaining = items;

    while !remaining.is_empty() {
        let prev_len = remaining.len();
        let mut next_rem = Vec::new();
        for item in remaining {
            let deps_ready = |iv: ValueId, emitted_set: &FxHashSet<ValueId>| -> bool {
                let Some(n) = func.node(iv) else { return false };
                n.operands().iter().all(|&op| {
                    let dep = rep_of.get(&op).copied().unwrap_or(op);
                    !item_set.contains(&dep) || emitted_set.contains(&dep)
                })
            };
            let ready = if let Some(&(_, l0)) = partner_l0.get(&item) {
                deps_ready(l0, &emitted) && deps_ready(item, &emitted)
            } else {
                deps_ready(item, &emitted)
            };
            if ready {
                emitted.insert(item);
                scheduled.push(item);
            } else {
                next_rem.push(item);
            }
        }
        if next_rem.len() == prev_len {
            return None;
        }
        remaining = next_rem;
    }
    Some(scheduled)
}

fn extend_param_pairs_by_couse(
    func: &IrFunction,
    block: &crate::jit::ir::Block,
    sigs: &FxHashMap<ValueId, u64>,
    param_idx_of: &FxHashMap<ValueId, usize>,
    claimed: &FxHashSet<ValueId>,
    comp_pairs: &mut Vec<(usize, usize)>,
    tentative_claimed: &mut FxHashSet<ValueId>,
) -> (InstPairList, PairedLookupMap) {
    loop {
        let (inst_pairs, lookup) =
            greedy_pair_insts(func, block.insts(), comp_pairs, &block.params);
        let mut added = false;
        for (i, &inst_a) in block.insts().iter().enumerate() {
            if lookup.contains_key(&inst_a) {
                continue;
            }
            let Some(na) = func.node(inst_a) else { continue };
            if !matches!(na.op, OpCode::AddF64 | OpCode::SubF64 | OpCode::MulF64 | OpCode::DivF64) {
                continue;
            }
            let ops_a = na.operands();
            for &inst_b in &block.insts()[i + 1..] {
                if lookup.contains_key(&inst_b) {
                    continue;
                }
                let Some(nb) = func.node(inst_b) else { continue };
                if nb.op != na.op {
                    continue;
                }
                let ops_b = nb.operands();
                for paired_pos in 0..2 {
                    let other_pos = 1 - paired_pos;
                    let (pa_cand, pb_cand) = (ops_a[other_pos], ops_b[other_pos]);
                    let is_matched_input = matches!(
                        (lookup.get(&ops_a[paired_pos]), lookup.get(&ops_b[paired_pos])),
                        (Some(&(id0, 0)), Some(&(id1, 1))) if id0 == id1
                    );
                    if !is_matched_input
                        || pa_cand == pb_cand
                        || claimed.contains(&pa_cand)
                        || claimed.contains(&pb_cand)
                        || tentative_claimed.contains(&pa_cand)
                        || tentative_claimed.contains(&pb_cand)
                    {
                        continue;
                    }
                    if let (Some(&ia), Some(&ib), Some(&sa), Some(&sb)) = (
                        param_idx_of.get(&pa_cand),
                        param_idx_of.get(&pb_cand),
                        sigs.get(&pa_cand),
                        sigs.get(&pb_cand),
                    ) {
                        if sa == sb {
                            comp_pairs.push((ia, ib));
                            tentative_claimed.insert(pa_cand);
                            tentative_claimed.insert(pb_cand);
                            added = true;
                            break;
                        }
                    }
                }
                if added {
                    break;
                }
            }
            if added {
                break;
            }
        }
        if !added {
            return (inst_pairs, lookup);
        }
    }
}

fn discover_isomorphic_param_pairs(
    func: &IrFunction,
    block: &crate::jit::ir::Block,
    then_args: &[ValueId],
) -> (Vec<(usize, usize)>, InstPairList, PairedLookupMap) {
    let sigs = compute_f64_param_signatures(func, block, then_args);
    let mut param_idx_of: FxHashMap<ValueId, usize> = FxHashMap::default();
    let mut cand_indices = Vec::new();
    for (idx, &p) in block.params.iter().enumerate() {
        if sigs.contains_key(&p) {
            param_idx_of.insert(p, idx);
            cand_indices.push(idx);
        }
    }
    let mut committed_pairs: Vec<(usize, usize)> = Vec::new();
    let mut claimed: FxHashSet<ValueId> = FxHashSet::default();

    for (pos_a, &ia) in cand_indices.iter().enumerate() {
        let pa = block.params[ia];
        if claimed.contains(&pa) {
            continue;
        }
        for &ib in &cand_indices[pos_a + 1..] {
            let pb = block.params[ib];
            if claimed.contains(&pb) || sigs.get(&pa) != sigs.get(&pb) {
                continue;
            }
            let mut comp_pairs = vec![(ia, ib)];
            let mut tentative = FxHashSet::default();
            tentative.insert(pa);
            tentative.insert(pb);
            let (_, lookup) = extend_param_pairs_by_couse(
                func,
                block,
                &sigs,
                &param_idx_of,
                &claimed,
                &mut comp_pairs,
                &mut tentative,
            );
            let all_backedges_paired = comp_pairs.iter().all(|&(ca, cb)| {
                matches!(
                    (lookup.get(&then_args[ca]), lookup.get(&then_args[cb])),
                    (Some(&(id0, 0)), Some(&(id1, 1))) if id0 == id1
                )
            });
            if all_backedges_paired {
                committed_pairs.extend(comp_pairs);
                claimed.extend(tentative);
                break;
            }
        }
    }
    let (inst_pairs, lookup) =
        greedy_pair_insts(func, block.insts(), &committed_pairs, &block.params);
    (committed_pairs, inst_pairs, lookup)
}

fn partition_pure_op_stage(
    func: &IrFunction,
    insts: &[ValueId],
    paired_lookup: &FxHashMap<ValueId, (usize, u8)>,
    target_op: OpCode,
) -> (Vec<ValueId>, Vec<ValueId>, Vec<ValueId>) {
    let block_set: FxHashSet<ValueId> = insts.iter().copied().collect();
    let mut depends_on_target: FxHashSet<ValueId> = FxHashSet::default();
    let mut stage_ops: Vec<ValueId> = Vec::new();
    for &inst in insts {
        let Some(node) = func.node(inst) else { continue };
        let any_dep = node.operands().iter().any(|op| depends_on_target.contains(op));
        if any_dep {
            depends_on_target.insert(inst);
        } else if node.op == target_op && !paired_lookup.contains_key(&inst) {
            stage_ops.push(inst);
            depends_on_target.insert(inst);
        }
    }
    if stage_ops.len() < 2 {
        return (Vec::new(), Vec::new(), insts.to_vec());
    }
    let mut needed_before: FxHashSet<ValueId> = FxHashSet::default();
    let mut stack: Vec<ValueId> = Vec::new();
    for &op_id in &stage_ops {
        if let Some(n) = func.node(op_id) {
            for &op in n.operands() {
                if block_set.contains(&op) && needed_before.insert(op) {
                    stack.push(op);
                }
            }
        }
    }
    while let Some(cur) = stack.pop() {
        if let Some(&(pid, _)) = paired_lookup.get(&cur) {
            for &cand in insts {
                if paired_lookup.get(&cand).is_some_and(|&(cid, _)| cid == pid)
                    && needed_before.insert(cand)
                {
                    stack.push(cand);
                }
            }
        }
        if let Some(n) = func.node(cur) {
            for &op in n.operands() {
                if block_set.contains(&op) && needed_before.insert(op) {
                    stack.push(op);
                }
            }
        }
    }
    if needed_before.iter().any(|id| depends_on_target.contains(id)) {
        return (Vec::new(), Vec::new(), insts.to_vec());
    }
    let op_set: FxHashSet<ValueId> = stage_ops.iter().copied().collect();
    let mut before = Vec::new();
    let mut after = Vec::new();
    for &inst in insts {
        if op_set.contains(&inst) {
            continue;
        }
        if needed_before.contains(&inst) {
            before.push(inst);
        } else {
            after.push(inst);
        }
    }
    (before, stage_ops, after)
}

fn analyze_slp_loop(
    func: &IrFunction,
    block_id: BlockId,
    ir_pred_counts: &FxHashMap<BlockId, usize>,
    (pins, elem_pins): (&[InvariantBasePin], &[InvariantElemPin]),
) -> Option<SlpPlan> {
    if crate::jit::slh::is_enabled()
        || block_id == func.entry()
        || ir_pred_counts.get(&block_id).copied() != Some(2)
    {
        return None;
    }
    if func.preheader_bounds_guards().iter().any(|g| g.preheader == block_id)
        || pins.iter().any(|p| p.preheader == block_id)
        || elem_pins.iter().any(|p| p.preheader == block_id)
    {
        return None;
    }
    let block = func.block(block_id);
    if block.insts().len() < 12 {
        return None;
    }
    let Terminator::Brif { cond, then_block, then_args, else_block, else_args } = &block.term
    else {
        return None;
    };
    if *then_block != block_id || *else_block == block_id || then_args.len() != block.params.len() {
        return None;
    }
    if !block.insts().iter().all(|&iv| is_pure_slp_compatible_inst(func, iv)) {
        return None;
    }
    let (param_pairs, inst_pairs, paired_lookup) =
        discover_isomorphic_param_pairs(func, block, then_args);
    let mut partner_l0 = FxHashMap::default();
    for (offset, &(i0, i1)) in inst_pairs.iter().enumerate() {
        partner_l0.insert(i1, (param_pairs.len() + offset, i0));
    }
    let (raw_s0, stage1_divs, raw_s2) =
        partition_pure_op_stage(func, block.insts(), &paired_lookup, OpCode::DivF64);
    let (raw_s0a, stage0_sqrts, raw_s0b) = if raw_s0.is_empty() {
        (Vec::new(), Vec::new(), Vec::new())
    } else {
        partition_pure_op_stage(func, &raw_s0, &paired_lookup, OpCode::SqrtF64)
    };
    let stage0a_insts = schedule_merged_inst_list(func, &raw_s0a, &paired_lookup, &partner_l0)?;
    let stage0b_insts = schedule_merged_inst_list(func, &raw_s0b, &paired_lookup, &partner_l0)?;
    let stage2_insts = schedule_merged_inst_list(func, &raw_s2, &paired_lookup, &partner_l0)?;
    if param_pairs.len() < 2 && stage1_divs.len() < 2 {
        return None;
    }
    Some(SlpPlan {
        cond: *cond,
        then_args: then_args.clone(),
        else_block: *else_block,
        else_args: else_args.clone(),
        param_pairs,
        inst_pairs,
        paired_lookup,
        stage0a_insts,
        stage0_sqrts,
        stage0b_insts,
        stage1_divs,
        stage2_insts,
    })
}

struct SlpEmitState<'a> {
    func: &'a IrFunction,
    plan: &'a SlpPlan,
    pair_vecs: Vec<Option<Value>>,
    scalars: FxHashMap<u32, Value>,
    splat_cache: FxHashMap<u32, Value>,
    ad_hoc_vec_pairs: FxHashMap<(ValueId, ValueId), Value>,
    lazy_lanes: FxHashMap<ValueId, (Value, u8)>,
    partner_l0: FxHashMap<ValueId, (usize, ValueId)>,
}

impl SlpEmitState<'_> {
    fn record_ad_hoc_pair(&mut self, id0: ValueId, id1: ValueId, vec_v: Value) {
        self.ad_hoc_vec_pairs.insert((id0, id1), vec_v);
        self.lazy_lanes.insert(id0, (vec_v, 0));
        self.lazy_lanes.insert(id1, (vec_v, 1));
    }

    fn get_scalar(&mut self, b: &mut FunctionBuilder, id: ValueId) -> Option<Value> {
        if let Some(&s) = self.scalars.get(&id.0) {
            return Some(s);
        }
        if let Some(&(vv, lane)) = self.lazy_lanes.get(&id) {
            let extracted = b.ins().extractlane(vv, lane);
            self.scalars.insert(id.0, extracted);
            return Some(extracted);
        }
        let &(pid, lane) = self.plan.paired_lookup.get(&id)?;
        let vec_v = self.pair_vecs[pid]?;
        let extracted = b.ins().extractlane(vec_v, lane);
        self.scalars.insert(id.0, extracted);
        Some(extracted)
    }

    fn get_vec_operand(
        &mut self,
        b: &mut FunctionBuilder,
        id0: ValueId,
        id1: ValueId,
    ) -> Option<Value> {
        if id0 == id1 {
            if let Some(&sp) = self.splat_cache.get(&id0.0) {
                return Some(sp);
            }
            let s = self.get_scalar(b, id0)?;
            let sp = b.ins().splat(types::F64X2, s);
            self.splat_cache.insert(id0.0, sp);
            return Some(sp);
        }
        if let Some(&vv) = self.ad_hoc_vec_pairs.get(&(id0, id1)) {
            return Some(vv);
        }
        if let (Some(&(p0, 0)), Some(&(p1, 1))) =
            (self.plan.paired_lookup.get(&id0), self.plan.paired_lookup.get(&id1))
        {
            if p0 == p1 {
                return self.pair_vecs[p0];
            }
        }
        let s0 = self.get_scalar(b, id0)?;
        let s1 = self.get_scalar(b, id1)?;
        let v0 = b.ins().scalar_to_vector(types::F64X2, s0);
        let packed = b.ins().insertlane(v0, s1, 1);
        self.ad_hoc_vec_pairs.insert((id0, id1), packed);
        Some(packed)
    }

    fn emit_scalar_int_or_cmp(
        &mut self,
        b: &mut FunctionBuilder,
        node: &crate::jit::ir::Node,
    ) -> Option<Value> {
        let ops = node.operands();
        if node.op == OpCode::NotBool {
            let x = self.get_scalar(b, ops[0])?;
            return Some(b.ins().icmp_imm_s(IntCC::Equal, x, 0));
        }
        let (x, y) = (self.get_scalar(b, ops[0])?, self.get_scalar(b, ops[1])?);
        Some(match node.op {
            OpCode::AddI32 | OpCode::AddI32Ovf => b.ins().iadd(x, y),
            OpCode::SubI32 | OpCode::SubI32Ovf => b.ins().isub(x, y),
            OpCode::MulI32 | OpCode::MulI32Ovf => b.ins().imul(x, y),
            OpCode::BitAndI32 => b.ins().band(x, y),
            OpCode::BitOrI32 => b.ins().bor(x, y),
            OpCode::BitXorI32 => b.ins().bxor(x, y),
            OpCode::ShlI32 => b.ins().ishl(x, y),
            OpCode::ShrI32 => b.ins().sshr(x, y),
            OpCode::CmpLtI32
            | OpCode::CmpLeI32
            | OpCode::CmpGtI32
            | OpCode::CmpGeI32
            | OpCode::CmpEqI32
            | OpCode::CmpNeI32 => {
                let cc = match node.op {
                    OpCode::CmpLtI32 => IntCC::SignedLessThan,
                    OpCode::CmpLeI32 => IntCC::SignedLessThanOrEqual,
                    OpCode::CmpGtI32 => IntCC::SignedGreaterThan,
                    OpCode::CmpGeI32 => IntCC::SignedGreaterThanOrEqual,
                    OpCode::CmpEqI32 => IntCC::Equal,
                    _ => IntCC::NotEqual,
                };
                b.ins().icmp(cc, x, y)
            }
            OpCode::CmpLtF64
            | OpCode::CmpLeF64
            | OpCode::CmpGtF64
            | OpCode::CmpGeF64
            | OpCode::CmpEqF64
            | OpCode::CmpNeF64 => {
                let cc = match node.op {
                    OpCode::CmpLtF64 => FloatCC::LessThan,
                    OpCode::CmpLeF64 => FloatCC::LessThanOrEqual,
                    OpCode::CmpGtF64 => FloatCC::GreaterThan,
                    OpCode::CmpGeF64 => FloatCC::GreaterThanOrEqual,
                    OpCode::CmpEqF64 => FloatCC::Equal,
                    _ => FloatCC::NotEqual,
                };
                b.ins().fcmp(cc, x, y)
            }
            _ => return None,
        })
    }

    fn emit_scalar_pure_inst(&mut self, b: &mut FunctionBuilder, inst: ValueId) -> Option<()> {
        let node = self.func.node(inst)?;
        let ops = node.operands();
        let val = match node.op {
            OpCode::ConstI32 => {
                let ConstValue::I32(c) = self.func.const_value(inst)? else { return None };
                b.ins().iconst(types::I32, i64::from(c))
            }
            OpCode::ConstF64 => {
                let ConstValue::F64(f) = self.func.const_value(inst)? else { return None };
                let ibits = b.ins().iconst(types::I64, f.to_bits() as i64);
                b.ins().bitcast(types::F64, MemFlagsData::new(), ibits)
            }
            OpCode::I32ToF64 => {
                let x = self.get_scalar(b, ops[0])?;
                b.ins().fcvt_from_sint(types::F64, x)
            }
            OpCode::NegF64 | OpCode::AbsF64 | OpCode::SqrtF64 => {
                let x = self.get_scalar(b, ops[0])?;
                match node.op {
                    OpCode::NegF64 => b.ins().fneg(x),
                    OpCode::AbsF64 => b.ins().fabs(x),
                    _ => b.ins().sqrt(x),
                }
            }
            OpCode::AddF64 | OpCode::SubF64 | OpCode::MulF64 | OpCode::DivF64 => {
                let (x, y) = (self.get_scalar(b, ops[0])?, self.get_scalar(b, ops[1])?);
                match node.op {
                    OpCode::AddF64 => b.ins().fadd(x, y),
                    OpCode::SubF64 => b.ins().fsub(x, y),
                    OpCode::MulF64 => b.ins().fmul(x, y),
                    _ => b.ins().fdiv(x, y),
                }
            }
            _ => self.emit_scalar_int_or_cmp(b, node)?,
        };
        self.scalars.insert(inst.0, val);
        Some(())
    }

    fn emit_inst_list(&mut self, b: &mut FunctionBuilder, list: &[ValueId]) -> Option<()> {
        for &inst in list {
            if let Some(&(_, 0)) = self.plan.paired_lookup.get(&inst) {
                continue;
            }
            if let Some(&(pid, inst0)) = self.partner_l0.get(&inst) {
                let node = self.func.node(inst)?;
                let (ops0, ops1) = (self.func.node(inst0)?.operands(), node.operands());
                let vec_res = if ops1.len() == 1 {
                    let x = self.get_vec_operand(b, ops0[0], ops1[0])?;
                    match node.op {
                        OpCode::NegF64 => b.ins().fneg(x),
                        OpCode::AbsF64 => b.ins().fabs(x),
                        _ => b.ins().sqrt(x),
                    }
                } else {
                    let lhs = self.get_vec_operand(b, ops0[0], ops1[0])?;
                    let rhs = self.get_vec_operand(b, ops0[1], ops1[1])?;
                    match node.op {
                        OpCode::AddF64 => b.ins().fadd(lhs, rhs),
                        OpCode::SubF64 => b.ins().fsub(lhs, rhs),
                        OpCode::MulF64 => b.ins().fmul(lhs, rhs),
                        _ => b.ins().fdiv(lhs, rhs),
                    }
                };
                self.pair_vecs[pid] = Some(vec_res);
                continue;
            }
            self.emit_scalar_pure_inst(b, inst)?;
        }
        Some(())
    }

    fn emit_stage0_sqrt_and_post(&mut self, b: &mut FunctionBuilder) -> Option<()> {
        let (sq_pairs, sq_rem) = self.plan.stage0_sqrts.as_chunks::<2>();
        for &[s0, s1] in sq_pairs {
            let (ops0, ops1) = (self.func.node(s0)?.operands(), self.func.node(s1)?.operands());
            let v_in = self.get_vec_operand(b, ops0[0], ops1[0])?;
            let v_sq = b.ins().sqrt(v_in);
            self.record_ad_hoc_pair(s0, s1, v_sq);
        }
        for &rem_sq in sq_rem {
            self.emit_scalar_pure_inst(b, rem_sq)?;
        }
        let mut i = 0usize;
        let list = &self.plan.stage0b_insts;
        while i < list.len() {
            let inst0 = list[i];
            if i + 1 < list.len()
                && !self.plan.paired_lookup.contains_key(&inst0)
                && !self.plan.paired_lookup.contains_key(&list[i + 1])
            {
                let inst1 = list[i + 1];
                if let (Some(n0), Some(n1)) = (self.func.node(inst0), self.func.node(inst1)) {
                    if n0.op == n1.op
                        && matches!(n0.op, OpCode::MulF64 | OpCode::AddF64 | OpCode::SubF64)
                        && !n1.operands().contains(&inst0)
                    {
                        let (o0, o1) = (n0.operands(), n1.operands());
                        let lhs = self.get_vec_operand(b, o0[0], o1[0])?;
                        let rhs = self.get_vec_operand(b, o0[1], o1[1])?;
                        let v_out = match n0.op {
                            OpCode::AddF64 => b.ins().fadd(lhs, rhs),
                            OpCode::SubF64 => b.ins().fsub(lhs, rhs),
                            _ => b.ins().fmul(lhs, rhs),
                        };
                        self.record_ad_hoc_pair(inst0, inst1, v_out);
                        i += 2;
                        continue;
                    }
                }
            }
            self.emit_inst_list(b, &list[i..=i])?;
            i += 1;
        }
        Some(())
    }

    fn emit_stage1_div_pairs(&mut self, b: &mut FunctionBuilder) -> Option<()> {
        let (pairs, rem) = self.plan.stage1_divs.as_chunks::<2>();
        for &[d0, d1] in pairs {
            let (ops0, ops1) = (self.func.node(d0)?.operands(), self.func.node(d1)?.operands());
            let v_num = self.get_vec_operand(b, ops0[0], ops1[0])?;
            let v_den = self.get_vec_operand(b, ops0[1], ops1[1])?;
            let v_quo = b.ins().fdiv(v_num, v_den);
            self.record_ad_hoc_pair(d0, d1, v_quo);
        }
        for &rem_div in rem {
            self.emit_scalar_pure_inst(b, rem_div)?;
        }
        Some(())
    }
}

fn collect_live_out_block_defs(
    func: &IrFunction,
    block_id: BlockId,
    else_args: &[ValueId],
) -> Vec<ValueId> {
    let block = func.block(block_id);
    let mut defs: FxHashSet<ValueId> = block.params.iter().copied().collect();
    defs.extend(block.insts().iter().copied());

    let mut seen = FxHashSet::default();
    let mut out = Vec::new();
    let mut mark = |v: ValueId| {
        if defs.contains(&v) && seen.insert(v) {
            out.push(v);
        }
    };
    else_args.iter().copied().for_each(&mut mark);
    for (bi, blk) in func.blocks().iter().enumerate() {
        if BlockId(bi as u32) == block_id {
            continue;
        }
        for &iv in blk.insts() {
            if let Some(n) = func.node(iv) {
                n.operands().iter().copied().for_each(&mut mark);
            }
        }
        match &blk.term {
            Terminator::Jump { args, .. } => args.iter().copied().for_each(&mut mark),
            Terminator::Brif { cond, then_args, else_args, .. } => {
                mark(*cond);
                then_args.iter().copied().for_each(&mut mark);
                else_args.iter().copied().for_each(&mut mark);
            }
            Terminator::Return { value: Some(v) } => mark(*v),
            Terminator::Return { value: None } | Terminator::EntryBail { .. } => {}
        }
    }
    out
}

fn emit_slp_exit_block(
    b: &mut FunctionBuilder,
    (func, block_id, plan): (&IrFunction, BlockId, &SlpPlan),
    (slp_exit, exit_target_clif): (ClifBlock, ClifBlock),
    state: &mut SlpEmitState<'_>,
    vals: &mut FxHashMap<u32, Value>,
) -> bool {
    b.switch_to_block(slp_exit);
    for live_id in collect_live_out_block_defs(func, block_id, &plan.else_args) {
        if let Some(sv) = state.get_scalar(b, live_id) {
            vals.insert(live_id.0, sv);
        }
    }
    let mut exit_args = Vec::with_capacity(plan.else_args.len());
    for &ea in &plan.else_args {
        let Some(&v) = vals.get(&ea.0) else { return false };
        let arg_v =
            if b.func.dfg.value_type(v) == types::I8 { b.ins().uextend(types::I32, v) } else { v };
        exit_args.push(BlockArg::Value(arg_v));
    }
    b.ins().jump(exit_target_clif, &exit_args);
    true
}

fn validate_slp_plan_operands(
    func: &IrFunction,
    block_id: BlockId,
    plan: &SlpPlan,
    vals: &FxHashMap<u32, Value>,
) -> bool {
    let block = func.block(block_id);
    let mut defined: FxHashSet<ValueId> = block.params.iter().copied().collect();
    defined.extend(block.insts().iter().copied());
    let has = |id: ValueId| defined.contains(&id) || vals.contains_key(&id.0);
    for &iv in block.insts() {
        let Some(node) = func.node(iv) else { return false };
        if !node.operands().iter().all(|&op| has(op)) {
            return false;
        }
    }
    has(plan.cond)
        && plan.then_args.iter().all(|&a| has(a))
        && plan.else_args.iter().all(|&a| has(a))
}

impl SimdLoopOptimizer {
    /// Attempts to lower an entire single-block rotated pure numeric loop `block_id` using
    /// isomorphic `F64X2` recurrence SLP and paired `divpd` scheduling, returning `true` when
    /// `block_id` (including its `Brif` terminator) has been completely lowered.
    pub(crate) fn try_emit_slp_rotated_loop(
        b: &mut FunctionBuilder,
        (func, block_id, ir_pred_counts): (&IrFunction, BlockId, &FxHashMap<BlockId, usize>),
        vals: &mut FxHashMap<u32, Value>,
        cl_blocks: &[ClifBlock],
        pins: (&[InvariantBasePin], &[InvariantElemPin]),
        (loop_fuel_var, bail_block): (Option<cranelift_frontend::Variable>, &mut Option<ClifBlock>),
    ) -> bool {
        let Some(plan) = analyze_slp_loop(func, block_id, ir_pred_counts, pins) else {
            return false;
        };
        let block = func.block(block_id);
        if block.params.iter().any(|p| !vals.contains_key(&p.0))
            || !validate_slp_plan_operands(func, block_id, &plan, vals)
        {
            return false;
        }

        let slp_hdr = b.create_block();
        let slp_exit = b.create_block();
        let mut init_args: Vec<BlockArg> = Vec::new();
        let mut hdr_pair_vecs: Vec<Option<Value>> =
            vec![None; plan.param_pairs.len() + plan.inst_pairs.len()];
        let mut paired_param_indices: FxHashSet<usize> = FxHashSet::default();
        for (pid, &(ia, ib)) in plan.param_pairs.iter().enumerate() {
            paired_param_indices.insert(ia);
            paired_param_indices.insert(ib);
            let (sa, sb) = (vals[&block.params[ia].0], vals[&block.params[ib].0]);
            let v0 = b.ins().scalar_to_vector(types::F64X2, sa);
            init_args.push(BlockArg::Value(b.ins().insertlane(v0, sb, 1)));
            hdr_pair_vecs[pid] = Some(b.append_block_param(slp_hdr, types::F64X2));
        }
        let mut unpaired_param_pos: Vec<(usize, Value)> = Vec::new();
        for (idx, &p) in block.params.iter().enumerate() {
            if !paired_param_indices.contains(&idx) {
                let init_v = vals[&p.0];
                init_args.push(BlockArg::Value(init_v));
                let cl_ty = b.func.dfg.value_type(init_v);
                unpaired_param_pos.push((idx, b.append_block_param(slp_hdr, cl_ty)));
            }
        }
        b.ins().jump(slp_hdr, &init_args);

        b.switch_to_block(slp_hdr);
        if loop_fuel_var.is_some() {
            let one = b.ins().iconst(types::I64, 1);
            super::emit_simd_header_fuel_bail(b, loop_fuel_var, one, bail_block);
        }
        let mut partner_l0 = FxHashMap::default();
        for (offset, &(i0, i1)) in plan.inst_pairs.iter().enumerate() {
            partner_l0.insert(i1, (plan.param_pairs.len() + offset, i0));
        }
        let mut init_scalars = vals.clone();
        for &(ia, ib) in &plan.param_pairs {
            init_scalars.remove(&block.params[ia].0);
            init_scalars.remove(&block.params[ib].0);
        }
        for &(idx, sp) in &unpaired_param_pos {
            init_scalars.insert(block.params[idx].0, sp);
        }
        let mut state = SlpEmitState {
            func,
            plan: &plan,
            pair_vecs: hdr_pair_vecs,
            scalars: init_scalars,
            splat_cache: FxHashMap::default(),
            ad_hoc_vec_pairs: FxHashMap::default(),
            lazy_lanes: FxHashMap::default(),
            partner_l0,
        };
        let ok = state.emit_inst_list(b, &plan.stage0a_insts).is_some()
            && state.emit_stage0_sqrt_and_post(b).is_some()
            && state.emit_stage1_div_pairs(b).is_some()
            && state.emit_inst_list(b, &plan.stage2_insts).is_some();
        if !ok {
            return false;
        }

        let mut back_args: Vec<BlockArg> =
            Vec::with_capacity(plan.param_pairs.len() + unpaired_param_pos.len());
        for &(ia, ib) in &plan.param_pairs {
            let Some(v_back) = state.get_vec_operand(b, plan.then_args[ia], plan.then_args[ib])
            else {
                return false;
            };
            back_args.push(BlockArg::Value(v_back));
        }
        for &(idx, _) in &unpaired_param_pos {
            let Some(s_back) = state.get_scalar(b, plan.then_args[idx]) else { return false };
            back_args.push(BlockArg::Value(s_back));
        }
        let Some(mut cond_v) = state.get_scalar(b, plan.cond) else { return false };
        if b.func.dfg.value_type(cond_v) == types::I32 {
            cond_v = b.ins().icmp_imm_s(IntCC::NotEqual, cond_v, 0);
        }
        b.ins().brif(cond_v, slp_hdr, &back_args, slp_exit, &[]);
        emit_slp_exit_block(
            b,
            (func, block_id, &plan),
            (slp_exit, cl_blocks[plan.else_block.0 as usize]),
            &mut state,
            vals,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jit::ir_lower::lower_script_i32;
    use crate::jit::verifier::{discharge_all_obligations, proof_cache};

    #[test]
    fn slp_matches_unrolled_nbody_step_loop_with_8_param_pairs_and_6_divs() {
        const NBODY_SRC: &str = include_str!("../../../benches/js_suite/03_nbody.js");
        let mut lowered = lower_script_i32(NBODY_SRC).expect("lower 03_nbody.js");
        crate::jit::opt::optimize_function(&mut lowered.func);
        discharge_all_obligations(&mut lowered.func, proof_cache());

        let pins = crate::jit::opt::loops::analyze_invariant_base_pins(&lowered.func);
        let elem_pins = crate::jit::opt::loops::analyze_invariant_elem_pins(&lowered.func);
        let mut pred_counts: FxHashMap<BlockId, usize> = FxHashMap::default();
        for blk in lowered.func.blocks() {
            match &blk.term {
                Terminator::Jump { target, .. } => *pred_counts.entry(*target).or_insert(0) += 1,
                Terminator::Brif { then_block, else_block, .. } => {
                    *pred_counts.entry(*then_block).or_insert(0) += 1;
                    *pred_counts.entry(*else_block).or_insert(0) += 1;
                }
                _ => {}
            }
        }
        let mut found_plan = None;
        for bi in 0..lowered.func.blocks().len() {
            let b_id = BlockId(bi as u32);
            if let Some(plan) =
                analyze_slp_loop(&lowered.func, b_id, &pred_counts, (&pins, &elem_pins))
            {
                found_plan = Some((b_id, plan));
                break;
            }
        }
        if crate::jit::slh::is_enabled() {
            assert!(found_plan.is_none(), "SLH must disable unmasked SLP vectorization");
            return;
        }
        let (_b_id, plan) = found_plan.unwrap_or_else(|| {
            let summary: Vec<_> = lowered
                .func
                .blocks()
                .iter()
                .enumerate()
                .filter(|(_, b)| !b.insts().is_empty() || !b.params.is_empty())
                .map(|(bi, b)| {
                    let non_slp: Vec<_> = b
                        .insts()
                        .iter()
                        .copied()
                        .filter(|&iv| !is_pure_slp_compatible_inst(&lowered.func, iv))
                        .map(|iv| (iv, lowered.func.node(iv).map(|n| n.op)))
                        .collect();
                    (
                        bi,
                        pred_counts.get(&BlockId(bi as u32)).copied(),
                        b.params.len(),
                        b.insts().len(),
                        &b.term,
                        non_slp,
                    )
                })
                .collect();
            panic!("analyze_slp_loop did not match 03_nbody.js! blocks={summary:#?}");
        });
        assert_eq!(plan.param_pairs.len(), 8, "expected 8 F64X2 param pairs (xy[0..3], vxy[0..3])");
        assert_eq!(plan.stage1_divs.len(), 6, "expected 6 independent DivF64 nodes for divpd");
    }
}
