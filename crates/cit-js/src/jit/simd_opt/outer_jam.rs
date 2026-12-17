//! IEEE-754-exact 2-way outer-loop unroll-and-jam `F64X2` vectorizer (`simd_opt::outer_jam`).
//!
//! Vectorizes counted outer loops (`iv_out` stepping by `+1` while `iv_out < outer_limit`) whose
//! body executes pure `f64` setup expressions, a single counted inner `f64` recurrence loop
//! (`iv_in` stepping by `+1` while `iv_in < inner_limit` with `inner_limit` invariant in `iv_out`),
//! and an outer latch updating `0..K` outer `f64` reduction phis.
//!
//! Preserves 100% IEEE-754 bit-exactness (`NaN`, `-0.0`, `±Inf`, rounding order):
//! - Never emits FMA (`fadd`/`fsub`/`fmul`/`fdiv` only).
//! - Applies outer latch reduction instructions sequentially for lane `0` FIRST and lane `1`
//!   SECOND (`(((acc + x_0) + y_0) + x_1) + y_1`) before advancing `iv_out += 2`.
//! - Falls through cleanly to the scalar outer loop for the `0` or `1` remainder iteration.

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    types, Block as ClifBlock, BlockArg, InstBuilder, MemFlagsData, Value,
};
use cranelift_frontend::FunctionBuilder;
use rustc_hash::{FxHashMap, FxHashSet};

use super::{emit_vec_alu_op, splat_scalar_operand, SimdLoopOptimizer, VectorLaneKind};
use crate::jit::ir::{BlockId, ConstValue, IrFunction, IrType, OpCode, Terminator, ValueId};
use crate::jit::opt::loops::{InvariantBasePin, InvariantElemPin};

/// Cross-block Cranelift lowering state recorded when an outer loop header is vectorized.
#[derive(Default)]
pub(crate) struct OuterJamLoweringState {
    pub(crate) header_overrides: FxHashMap<BlockId, ClifBlock>,
    pub(crate) latch_exit_extra_args: FxHashMap<(BlockId, BlockId), Vec<ValueId>>,
    pub(crate) exit_val_rebinds: FxHashMap<BlockId, Vec<(ValueId, Value)>>,
}

struct OuterJamPlan {
    outer_hdr: BlockId,
    inner_hdr: BlockId,
    outer_latch: BlockId,
    outer_exit: BlockId,
    iv_out: ValueId,
    iv_out_idx: usize,
    next_iv_out: ValueId,
    outer_limit: ValueId,
    reduction_params: Vec<(usize, ValueId)>,
    inner_guard: Option<(ValueId, Vec<ValueId>)>,
    inner_init_args: Vec<ValueId>,
    iv_in: ValueId,
    iv_in_idx: usize,
    iv_in_init: ValueId,
    next_iv_in: ValueId,
    inner_limit: ValueId,
    inner_back_args: Vec<ValueId>,
    inner_exit_args: Vec<ValueId>,
    outer_back_args: Vec<ValueId>,
    outer_exit_args: Vec<ValueId>,
    external_uses: Vec<ValueId>,
}

fn match_step_plus_one(func: &IrFunction, next_id: ValueId, iv_id: ValueId) -> bool {
    let Some(node) = func.node(next_id) else { return false };
    if !matches!(node.op, OpCode::AddI32 | OpCode::AddI32Ovf) || node.operands().len() != 2 {
        return false;
    }
    let (a, b) = (node.operands()[0], node.operands()[1]);
    (a == iv_id && func.const_value(b) == Some(ConstValue::I32(1)))
        || (b == iv_id && func.const_value(a) == Some(ConstValue::I32(1)))
}

fn match_cmp_lt_limit(
    func: &IrFunction,
    cond_id: ValueId,
    expected_lhs: ValueId,
    loop_defs: &FxHashSet<ValueId>,
) -> Option<ValueId> {
    let node = func.node(cond_id)?;
    if node.op != OpCode::CmpLtI32 || node.operands().len() != 2 {
        return None;
    }
    let (lhs, limit_id) = (node.operands()[0], node.operands()[1]);
    (lhs == expected_lhs && !loop_defs.contains(&limit_id)).then_some(limit_id)
}

fn collect_loop_defs(func: &IrFunction, blocks: [BlockId; 3]) -> FxHashSet<ValueId> {
    let mut defs = FxHashSet::default();
    for b_id in blocks {
        let blk = func.block(b_id);
        for &p in &blk.params {
            defs.insert(p);
        }
        for &inst in blk.insts() {
            defs.insert(inst);
        }
    }
    defs
}

fn collect_external_uses(
    func: &IrFunction,
    loop_blocks: [BlockId; 3],
    loop_defs: &FxHashSet<ValueId>,
) -> Vec<ValueId> {
    let mut seen = FxHashSet::default();
    let mut out = Vec::new();
    let mut record = |v: ValueId| {
        if loop_defs.contains(&v) && seen.insert(v) {
            out.push(v);
        }
    };
    for (bi, blk) in func.blocks().iter().enumerate() {
        let b_id = BlockId(bi as u32);
        if loop_blocks.contains(&b_id) {
            continue;
        }
        for &iv in blk.insts() {
            if let Some(n) = func.node(iv) {
                for &op in n.operands() {
                    record(op);
                }
            }
        }
        match &blk.term {
            Terminator::Jump { args, .. } => args.iter().copied().for_each(&mut record),
            Terminator::Brif { cond, then_args, else_args, .. } => {
                record(*cond);
                then_args.iter().copied().for_each(&mut record);
                else_args.iter().copied().for_each(&mut record);
            }
            Terminator::Return { value: Some(v) } => record(*v),
            Terminator::Return { value: None } | Terminator::EntryBail { .. } => {}
        }
    }
    out
}

fn validate_setup_block(
    func: &IrFunction,
    outer_hdr: BlockId,
    iv_out: ValueId,
    guard_cond: Option<ValueId>,
    reduction_set: &FxHashSet<ValueId>,
) -> bool {
    let setup_insts: FxHashSet<ValueId> = func.block(outer_hdr).insts().iter().copied().collect();
    let mut iv_tainted: FxHashSet<ValueId> = FxHashSet::default();
    iv_tainted.insert(iv_out);
    for &inst in func.block(outer_hdr).insts() {
        let Some(node) = func.node(inst) else { return false };
        let ops = node.operands();
        if ops.iter().any(|op| reduction_set.contains(op)) {
            return false;
        }
        if ops.iter().any(|op| iv_tainted.contains(op)) {
            iv_tainted.insert(inst);
        }
        if Some(inst) == guard_cond {
            if iv_tainted.contains(&inst) || node.op != OpCode::CmpLtI32 {
                return false;
            }
            continue;
        }
        let ok = match node.op {
            OpCode::ConstI32
            | OpCode::ConstF64
            | OpCode::AddF64
            | OpCode::SubF64
            | OpCode::MulF64
            | OpCode::DivF64
            | OpCode::NegF64
            | OpCode::AbsF64
            | OpCode::SqrtF64
            | OpCode::AddI32
            | OpCode::SubI32
            | OpCode::MulI32 => true,
            OpCode::AddI32Ovf | OpCode::SubI32Ovf | OpCode::MulI32Ovf => {
                func.is_overflow_proven(inst)
            }
            OpCode::I32ToF64 => {
                ops.len() == 1
                    && (ops[0] == iv_out
                        || setup_insts.contains(&ops[0])
                        || !iv_tainted.contains(&ops[0]))
            }
            _ => false,
        };
        if !ok {
            return false;
        }
    }
    guard_cond.is_none_or(|gc| !iv_tainted.contains(&gc) && !reduction_set.contains(&gc))
}

fn validate_inner_and_latch_insts(
    func: &IrFunction,
    (inner_hdr, iv_in, next_iv_in, cond_in): (BlockId, ValueId, ValueId, ValueId),
    (outer_latch, iv_out, next_iv_out, cond_out): (BlockId, ValueId, ValueId, ValueId),
    reduction_set: &FxHashSet<ValueId>,
) -> bool {
    for &inst in func.block(inner_hdr).insts() {
        if inst == next_iv_in || inst == cond_in {
            continue;
        }
        let Some(node) = func.node(inst) else { return false };
        let ops = node.operands();
        if ops.iter().any(|op| reduction_set.contains(op) || *op == next_iv_in || *op == cond_in) {
            return false;
        }
        let ok = match node.op {
            OpCode::ConstI32
            | OpCode::ConstF64
            | OpCode::AddF64
            | OpCode::SubF64
            | OpCode::MulF64
            | OpCode::DivF64
            | OpCode::NegF64
            | OpCode::AbsF64
            | OpCode::SqrtF64 => !ops.contains(&iv_in),
            OpCode::I32ToF64 => ops.len() == 1 && ops[0] != iv_out,
            _ => false,
        };
        if !ok {
            return false;
        }
    }
    for &inst in func.block(outer_latch).insts() {
        if inst == next_iv_out || inst == cond_out {
            continue;
        }
        let Some(node) = func.node(inst) else { return false };
        let ops = node.operands();
        if ops
            .iter()
            .any(|&op| op == iv_in || op == next_iv_in || op == next_iv_out || op == cond_out)
        {
            return false;
        }
        let ok = match node.op {
            OpCode::ConstI32
            | OpCode::ConstF64
            | OpCode::AddF64
            | OpCode::SubF64
            | OpCode::MulF64
            | OpCode::DivF64
            | OpCode::NegF64
            | OpCode::AbsF64
            | OpCode::SqrtF64 => !ops.contains(&iv_out),
            OpCode::I32ToF64 => ops.len() == 1,
            _ => false,
        };
        if !ok {
            return false;
        }
    }
    true
}

type OuterParamsSpec = (usize, ValueId, Vec<(usize, ValueId)>);

fn parse_outer_params(func: &IrFunction, outer_hdr: BlockId) -> Option<OuterParamsSpec> {
    let params = &func.block(outer_hdr).params;
    let mut iv_out_pair = None;
    let mut reductions = Vec::new();
    for (idx, &p) in params.iter().enumerate() {
        match func.value_type(p) {
            IrType::I32 => {
                if iv_out_pair.is_some() {
                    return None;
                }
                iv_out_pair = Some((idx, p));
            }
            IrType::F64 => reductions.push((idx, p)),
            _ => return None,
        }
    }
    let (iv_idx, iv_id) = iv_out_pair?;
    Some((iv_idx, iv_id, reductions))
}

fn parse_inner_params(func: &IrFunction, inner_hdr: BlockId) -> Option<(usize, ValueId)> {
    let params = &func.block(inner_hdr).params;
    if params.len() < 2 {
        return None;
    }
    let mut iv_in_pair = None;
    let mut f64_count = 0usize;
    for (idx, &p) in params.iter().enumerate() {
        match func.value_type(p) {
            IrType::I32 => {
                if iv_in_pair.is_some() {
                    return None;
                }
                iv_in_pair = Some((idx, p));
            }
            IrType::F64 => f64_count += 1,
            _ => return None,
        }
    }
    (f64_count >= 1).then_some(iv_in_pair).flatten()
}

struct InnerCfgMatch {
    inner_hdr: BlockId,
    outer_latch: BlockId,
    inner_guard: Option<(ValueId, Vec<ValueId>)>,
    inner_init_args: Vec<ValueId>,
    cond_in: ValueId,
    inner_back_args: Vec<ValueId>,
    inner_exit_args: Vec<ValueId>,
}

fn match_inner_loop_cfg(
    func: &IrFunction,
    outer_hdr: BlockId,
    ir_pred_counts: &FxHashMap<BlockId, usize>,
    (pins, elem_pins): (&[InvariantBasePin], &[InvariantElemPin]),
) -> Option<InnerCfgMatch> {
    let (inner_hdr, inner_init_args, inner_guard) = match &func.block(outer_hdr).term {
        Terminator::Jump { target, args } => (*target, args.clone(), None),
        Terminator::Brif { cond, then_block, then_args, else_block, else_args } => {
            (*then_block, then_args.clone(), Some((*cond, *else_block, else_args.clone())))
        }
        _ => return None,
    };
    if inner_hdr == outer_hdr
        || inner_hdr == func.entry()
        || ir_pred_counts.get(&inner_hdr).copied() != Some(2)
    {
        return None;
    }
    let Terminator::Brif {
        cond: cond_in,
        then_block: in_then,
        then_args: inner_back_args,
        else_block: outer_latch,
        else_args: inner_exit_args,
    } = &func.block(inner_hdr).term
    else {
        return None;
    };
    if *in_then != inner_hdr || *outer_latch == inner_hdr || *outer_latch == outer_hdr {
        return None;
    }
    let expected_latch_preds = if inner_guard.is_some() { 2 } else { 1 };
    if ir_pred_counts.get(outer_latch).copied() != Some(expected_latch_preds) {
        return None;
    }
    if let Some((_, guard_else, ref bypass)) = inner_guard {
        if guard_else != *outer_latch || bypass.len() != func.block(*outer_latch).params.len() {
            return None;
        }
    }
    let loop_blocks = [outer_hdr, inner_hdr, *outer_latch];
    if func.preheader_bounds_guards().iter().any(|g| loop_blocks.contains(&g.preheader))
        || pins.iter().any(|p| loop_blocks.contains(&p.preheader))
        || elem_pins.iter().any(|p| loop_blocks.contains(&p.preheader))
    {
        return None;
    }
    Some(InnerCfgMatch {
        inner_hdr,
        outer_latch: *outer_latch,
        inner_guard: inner_guard.map(|(c, _, bp)| (c, bp)),
        inner_init_args,
        cond_in: *cond_in,
        inner_back_args: inner_back_args.clone(),
        inner_exit_args: inner_exit_args.clone(),
    })
}

fn inner_cfg_uses_any_reduction(
    icfg: &InnerCfgMatch,
    iv_in: ValueId,
    next_iv_in: ValueId,
    reduction_set: &FxHashSet<ValueId>,
) -> bool {
    icfg.inner_init_args.iter().any(|a| reduction_set.contains(a))
        || icfg.inner_back_args.iter().any(|a| reduction_set.contains(a))
        || icfg
            .inner_exit_args
            .iter()
            .any(|a| reduction_set.contains(a) || *a == iv_in || *a == next_iv_in)
        || icfg
            .inner_guard
            .as_ref()
            .is_some_and(|(_, bp)| bp.iter().any(|a| reduction_set.contains(a)))
}

struct OuterLatchMatch {
    cond_out: ValueId,
    next_iv_out: ValueId,
    outer_limit: ValueId,
    outer_exit: BlockId,
    outer_back_args: Vec<ValueId>,
    outer_exit_args: Vec<ValueId>,
}

fn match_outer_latch_term(
    func: &IrFunction,
    loop_blocks: [BlockId; 3],
    (iv_out_idx, iv_out): (usize, ValueId),
    loop_defs: &FxHashSet<ValueId>,
) -> Option<OuterLatchMatch> {
    let [outer_hdr, _, outer_latch] = loop_blocks;
    let Terminator::Brif { cond, then_block, then_args, else_block, else_args } =
        &func.block(outer_latch).term
    else {
        return None;
    };
    if *then_block != outer_hdr
        || loop_blocks.contains(else_block)
        || then_args.len() != func.block(outer_hdr).params.len()
    {
        return None;
    }
    let next_iv_out = then_args[iv_out_idx];
    if !func.block(outer_latch).insts().contains(&next_iv_out)
        || !func.block(outer_latch).insts().contains(cond)
        || !match_step_plus_one(func, next_iv_out, iv_out)
    {
        return None;
    }
    let outer_limit = match_cmp_lt_limit(func, *cond, next_iv_out, loop_defs)?;
    Some(OuterLatchMatch {
        cond_out: *cond,
        next_iv_out,
        outer_limit,
        outer_exit: *else_block,
        outer_back_args: then_args.clone(),
        outer_exit_args: else_args.clone(),
    })
}

fn analyze_outer_jam_candidate(
    func: &IrFunction,
    outer_hdr: BlockId,
    ir_pred_counts: &FxHashMap<BlockId, usize>,
    pins: (&[InvariantBasePin], &[InvariantElemPin]),
) -> Option<OuterJamPlan> {
    if crate::jit::slh::is_enabled()
        || outer_hdr == func.entry()
        || ir_pred_counts.get(&outer_hdr).copied() != Some(2)
    {
        return None;
    }
    let (iv_out_idx, iv_out, reduction_params) = parse_outer_params(func, outer_hdr)?;
    let icfg = match_inner_loop_cfg(func, outer_hdr, ir_pred_counts, pins)?;
    let (inner_hdr, outer_latch) = (icfg.inner_hdr, icfg.outer_latch);
    let loop_blocks = [outer_hdr, inner_hdr, outer_latch];
    let (iv_in_idx, iv_in) = parse_inner_params(func, inner_hdr)?;
    let in_param_len = func.block(inner_hdr).params.len();
    if icfg.inner_init_args.len() != in_param_len
        || icfg.inner_back_args.len() != in_param_len
        || icfg.inner_exit_args.len() != func.block(outer_latch).params.len()
        || func.block(outer_latch).params.iter().any(|&p| func.value_type(p) != IrType::F64)
    {
        return None;
    }
    let loop_defs = collect_loop_defs(func, loop_blocks);
    let (iv_in_init, next_iv_in) =
        (icfg.inner_init_args[iv_in_idx], icfg.inner_back_args[iv_in_idx]);
    if loop_defs.contains(&iv_in_init)
        || !func.block(inner_hdr).insts().contains(&next_iv_in)
        || !func.block(inner_hdr).insts().contains(&icfg.cond_in)
        || !match_step_plus_one(func, next_iv_in, iv_in)
    {
        return None;
    }
    let inner_limit = match_cmp_lt_limit(func, icfg.cond_in, next_iv_in, &loop_defs)?;
    if let Some((gc, _)) = icfg.inner_guard {
        let gn = func.node(gc)?;
        if gn.op != OpCode::CmpLtI32 || gn.operands() != [iv_in_init, inner_limit] {
            return None;
        }
    }
    let ol = match_outer_latch_term(func, loop_blocks, (iv_out_idx, iv_out), &loop_defs)?;
    let reduction_set: FxHashSet<ValueId> = reduction_params.iter().map(|&(_, p)| p).collect();
    let guard_cond_id = icfg.inner_guard.as_ref().map(|(c, _)| *c);
    if inner_cfg_uses_any_reduction(&icfg, iv_in, next_iv_in, &reduction_set)
        || !validate_setup_block(func, outer_hdr, iv_out, guard_cond_id, &reduction_set)
        || !validate_inner_and_latch_insts(
            func,
            (inner_hdr, iv_in, next_iv_in, icfg.cond_in),
            (outer_latch, iv_out, ol.next_iv_out, ol.cond_out),
            &reduction_set,
        )
    {
        return None;
    }
    let allowed_exits: FxHashSet<ValueId> = std::iter::once(ol.next_iv_out)
        .chain(reduction_params.iter().map(|&(idx, _)| ol.outer_back_args[idx]))
        .collect();
    let external_uses = collect_external_uses(func, loop_blocks, &loop_defs);
    if ol.outer_exit_args.iter().any(|a| loop_defs.contains(a) && !allowed_exits.contains(a))
        || external_uses.iter().any(|u| !allowed_exits.contains(u))
        || (!external_uses.is_empty() && ir_pred_counts.get(&ol.outer_exit).copied() != Some(1))
    {
        return None;
    }
    Some(OuterJamPlan {
        outer_hdr,
        inner_hdr,
        outer_latch,
        outer_exit: ol.outer_exit,
        iv_out,
        iv_out_idx,
        next_iv_out: ol.next_iv_out,
        outer_limit: ol.outer_limit,
        reduction_params,
        inner_guard: icfg.inner_guard,
        inner_init_args: icfg.inner_init_args,
        iv_in,
        iv_in_idx,
        iv_in_init,
        next_iv_in,
        inner_limit,
        inner_back_args: icfg.inner_back_args,
        inner_exit_args: icfg.inner_exit_args,
        outer_back_args: ol.outer_back_args,
        outer_exit_args: ol.outer_exit_args,
        external_uses,
    })
}

fn emit_scalar_i32_lane_op(
    b: &mut FunctionBuilder,
    func: &IrFunction,
    inst_id: ValueId,
    node: &crate::jit::ir::Node,
    lane_i32: &FxHashMap<ValueId, Value>,
    vals: &FxHashMap<u32, Value>,
) -> Option<Value> {
    let get_i32 = |id: ValueId| lane_i32.get(&id).copied().or_else(|| vals.get(&id.0).copied());
    let ops = node.operands();
    match node.op {
        OpCode::ConstI32 => {
            let ConstValue::I32(c) = func.const_value(inst_id)? else { return None };
            Some(b.ins().iconst(types::I32, i64::from(c)))
        }
        OpCode::AddI32 | OpCode::AddI32Ovf => {
            Some(b.ins().iadd(get_i32(ops[0])?, get_i32(ops[1])?))
        }
        OpCode::SubI32 | OpCode::SubI32Ovf => {
            Some(b.ins().isub(get_i32(ops[0])?, get_i32(ops[1])?))
        }
        OpCode::MulI32 | OpCode::MulI32Ovf => {
            Some(b.ins().imul(get_i32(ops[0])?, get_i32(ops[1])?))
        }
        _ => None,
    }
}

fn emit_outer_setup_f64x2(
    b: &mut FunctionBuilder,
    func: &IrFunction,
    plan: &OuterJamPlan,
    vec_iv: Value,
    vals: &FxHashMap<u32, Value>,
    vec_vals: &mut FxHashMap<ValueId, Value>,
) -> Option<()> {
    let vec_iv_plus_1 = b.ins().iadd_imm_s(vec_iv, 1);
    let mut lane0_i32: FxHashMap<ValueId, Value> = FxHashMap::default();
    let mut lane1_i32: FxHashMap<ValueId, Value> = FxHashMap::default();
    lane0_i32.insert(plan.iv_out, vec_iv);
    lane1_i32.insert(plan.iv_out, vec_iv_plus_1);

    let guard_cond_id = plan.inner_guard.as_ref().map(|(c, _)| *c);
    for &inst in func.block(plan.outer_hdr).insts() {
        if Some(inst) == guard_cond_id {
            continue;
        }
        let node = func.node(inst)?;
        if func.value_type(inst) == IrType::I32 {
            let l0 = emit_scalar_i32_lane_op(b, func, inst, node, &lane0_i32, vals)?;
            let l1 = emit_scalar_i32_lane_op(b, func, inst, node, &lane1_i32, vals)?;
            lane0_i32.insert(inst, l0);
            lane1_i32.insert(inst, l1);
            continue;
        }
        if node.op == OpCode::I32ToF64 {
            let src = node.operands()[0];
            let s0 = lane0_i32.get(&src).copied().or_else(|| vals.get(&src.0).copied())?;
            let s1 = lane1_i32.get(&src).copied().or_else(|| vals.get(&src.0).copied())?;
            let f0 = b.ins().fcvt_from_sint(types::F64, s0);
            let f1 = b.ins().fcvt_from_sint(types::F64, s1);
            let v0 = b.ins().scalar_to_vector(types::F64X2, f0);
            vec_vals.insert(inst, b.ins().insertlane(v0, f1, 1));
            continue;
        }
        let v = emit_vec_alu_op(b, func, inst, node, VectorLaneKind::F64x2, vals, vec_vals)?;
        vec_vals.insert(inst, v);
    }
    Some(())
}

fn emit_inner_f64x2_body(
    b: &mut FunctionBuilder,
    func: &IrFunction,
    plan: &OuterJamPlan,
    sc_iv_in: Value,
    vals: &FxHashMap<u32, Value>,
    vec_vals: &mut FxHashMap<ValueId, Value>,
) -> Option<()> {
    for &inst in func.block(plan.inner_hdr).insts() {
        if inst == plan.next_iv_in || Some(func.value_type(inst)) == Some(IrType::Bool) {
            continue;
        }
        let node = func.node(inst)?;
        if node.op == OpCode::ConstI32 {
            continue;
        }
        if node.op == OpCode::I32ToF64 {
            let src = node.operands()[0];
            let s_val = if src == plan.iv_in { sc_iv_in } else { *vals.get(&src.0)? };
            let f_val = b.ins().fcvt_from_sint(types::F64, s_val);
            vec_vals.insert(inst, b.ins().splat(types::F64X2, f_val));
            continue;
        }
        let v = emit_vec_alu_op(b, func, inst, node, VectorLaneKind::F64x2, vals, vec_vals)?;
        vec_vals.insert(inst, v);
    }
    Some(())
}

fn emit_scalar_f64_latch_lane(
    b: &mut FunctionBuilder,
    func: &IrFunction,
    plan: &OuterJamPlan,
    (lane, lane_iv_out): (u8, Value),
    vals: &FxHashMap<u32, Value>,
    vec_vals: &FxHashMap<ValueId, Value>,
    cur_reductions: &mut FxHashMap<ValueId, Value>,
) -> Option<()> {
    let mut lane_scalars: FxHashMap<ValueId, Value> = cur_reductions.clone();
    let resolve_f64 =
        |b: &mut FunctionBuilder, ls: &FxHashMap<ValueId, Value>, id: ValueId| -> Option<Value> {
            if let Some(&s) = ls.get(&id) {
                return Some(s);
            }
            if let Some(&vv) = vec_vals.get(&id) {
                return Some(b.ins().extractlane(vv, lane));
            }
            vals.get(&id.0).copied()
        };

    for &inst in func.block(plan.outer_latch).insts() {
        if inst == plan.next_iv_out || func.value_type(inst) != IrType::F64 {
            continue;
        }
        let node = func.node(inst)?;
        let ops = node.operands();
        let val = match node.op {
            OpCode::ConstF64 => {
                let ConstValue::F64(f) = func.const_value(inst)? else { return None };
                let ibits = b.ins().iconst(types::I64, f.to_bits() as i64);
                b.ins().bitcast(types::F64, MemFlagsData::new(), ibits)
            }
            OpCode::I32ToF64 => {
                let s_i32 =
                    if ops[0] == plan.iv_out { lane_iv_out } else { *vals.get(&ops[0].0)? };
                b.ins().fcvt_from_sint(types::F64, s_i32)
            }
            OpCode::NegF64 | OpCode::AbsF64 | OpCode::SqrtF64 => {
                let x = resolve_f64(b, &lane_scalars, ops[0])?;
                match node.op {
                    OpCode::NegF64 => b.ins().fneg(x),
                    OpCode::AbsF64 => b.ins().fabs(x),
                    _ => b.ins().sqrt(x),
                }
            }
            OpCode::AddF64 | OpCode::SubF64 | OpCode::MulF64 | OpCode::DivF64 => {
                let lhs = resolve_f64(b, &lane_scalars, ops[0])?;
                let rhs = resolve_f64(b, &lane_scalars, ops[1])?;
                match node.op {
                    OpCode::AddF64 => b.ins().fadd(lhs, rhs),
                    OpCode::SubF64 => b.ins().fsub(lhs, rhs),
                    OpCode::MulF64 => b.ins().fmul(lhs, rhs),
                    _ => b.ins().fdiv(lhs, rhs),
                }
            }
            _ => return None,
        };
        lane_scalars.insert(inst, val);
    }

    for &(idx, r_param) in &plan.reduction_params {
        let back_id = plan.outer_back_args[idx];
        let next_r = resolve_f64(b, &lane_scalars, back_id)?;
        cur_reductions.insert(r_param, next_r);
    }
    Some(())
}

fn pre_splat_invariant_f64s(
    b: &mut FunctionBuilder,
    func: &IrFunction,
    plan: &OuterJamPlan,
    vals: &FxHashMap<u32, Value>,
) -> FxHashMap<ValueId, Value> {
    let loop_defs = collect_loop_defs(func, [plan.outer_hdr, plan.inner_hdr, plan.outer_latch]);
    let mut splats = FxHashMap::default();
    let mut try_splat = |id: ValueId| {
        if !loop_defs.contains(&id)
            && func.value_type(id) == IrType::F64
            && !splats.contains_key(&id)
        {
            if let Some(sv) = splat_scalar_operand(b, vals, id, VectorLaneKind::F64x2) {
                splats.insert(id, sv);
            }
        }
    };
    for &b_id in &[plan.outer_hdr, plan.inner_hdr] {
        for &inst in func.block(b_id).insts() {
            if let Some(n) = func.node(inst) {
                n.operands().iter().copied().for_each(&mut try_splat);
            }
        }
    }
    plan.inner_init_args.iter().copied().for_each(&mut try_splat);
    if let Some((_, ref bp)) = plan.inner_guard {
        bp.iter().copied().for_each(&mut try_splat);
    }
    splats
}

fn resolve_f64x2_arg(
    b: &mut FunctionBuilder,
    vals: &FxHashMap<u32, Value>,
    vec_vals: &FxHashMap<ValueId, Value>,
    id: ValueId,
) -> Option<Value> {
    vec_vals.get(&id).copied().or_else(|| splat_scalar_operand(b, vals, id, VectorLaneKind::F64x2))
}

fn create_outer_hdr_clif_params(
    b: &mut FunctionBuilder,
    func: &IrFunction,
    outer_hdr: BlockId,
    target_clif: ClifBlock,
) -> Vec<Value> {
    func.block(outer_hdr)
        .params
        .iter()
        .map(|&p| {
            let ty = if func.value_type(p) == IrType::I32 { types::I32 } else { types::F64 };
            b.append_block_param(target_clif, ty)
        })
        .collect()
}

fn map_exit_value_after_vec(
    b: &mut FunctionBuilder,
    plan: &OuterJamPlan,
    vals: &FxHashMap<u32, Value>,
    next_vec_iv: Value,
    cur_reductions: &FxHashMap<ValueId, Value>,
    id: ValueId,
) -> Option<BlockArg> {
    if id == plan.next_iv_out {
        return Some(BlockArg::Value(next_vec_iv));
    }
    for &(idx, r_param) in &plan.reduction_params {
        if id == plan.outer_back_args[idx] {
            return Some(BlockArg::Value(*cur_reductions.get(&r_param)?));
        }
    }
    let v = *vals.get(&id.0)?;
    let arg_v =
        if b.func.dfg.value_type(v) == types::I8 { b.ins().uextend(types::I32, v) } else { v };
    Some(BlockArg::Value(arg_v))
}

fn emit_vec_inner_loop(
    b: &mut FunctionBuilder,
    func: &IrFunction,
    plan: &OuterJamPlan,
    (iv_in_init_val, limit_in): (Value, Value),
    (vec_inner_hdr, vec_outer_latch): (ClifBlock, ClifBlock),
    vals: &FxHashMap<u32, Value>,
    vec_vals: &mut FxHashMap<ValueId, Value>,
) -> Option<Vec<Value>> {
    let inner_params = &func.block(plan.inner_hdr).params;
    let mut vec_in_params = Vec::with_capacity(inner_params.len());
    let mut vec_in_init_args = Vec::with_capacity(inner_params.len());
    for idx in 0..inner_params.len() {
        if idx == plan.iv_in_idx {
            vec_in_params.push(b.append_block_param(vec_inner_hdr, types::I32));
            vec_in_init_args.push(BlockArg::Value(iv_in_init_val));
        } else {
            let vp = b.append_block_param(vec_inner_hdr, types::F64X2);
            vec_in_params.push(vp);
            let init_v = resolve_f64x2_arg(b, vals, vec_vals, plan.inner_init_args[idx])?;
            vec_in_init_args.push(BlockArg::Value(init_v));
        }
    }
    let latch_ir_params = &func.block(plan.outer_latch).params;
    let vec_latch_params: Vec<Value> = latch_ir_params
        .iter()
        .map(|_| b.append_block_param(vec_outer_latch, types::F64X2))
        .collect();

    if let Some((_, ref bypass_ids)) = plan.inner_guard {
        let guard_ok = b.ins().icmp(IntCC::SignedLessThan, iv_in_init_val, limit_in);
        let mut bypass_args = Vec::with_capacity(bypass_ids.len());
        for &bid in bypass_ids {
            bypass_args.push(BlockArg::Value(resolve_f64x2_arg(b, vals, vec_vals, bid)?));
        }
        b.ins().brif(guard_ok, vec_inner_hdr, &vec_in_init_args, vec_outer_latch, &bypass_args);
    } else {
        b.ins().jump(vec_inner_hdr, &vec_in_init_args);
    }

    b.switch_to_block(vec_inner_hdr);
    let sc_iv_in = vec_in_params[plan.iv_in_idx];
    for (idx, &p) in inner_params.iter().enumerate() {
        if idx != plan.iv_in_idx {
            vec_vals.insert(p, vec_in_params[idx]);
        }
    }
    emit_inner_f64x2_body(b, func, plan, sc_iv_in, vals, vec_vals)?;
    let next_sc_iv_in = b.ins().iadd_imm_s(sc_iv_in, 1);
    let cont_in = b.ins().icmp(IntCC::SignedLessThan, next_sc_iv_in, limit_in);
    let mut vec_in_back_args = Vec::with_capacity(inner_params.len());
    for (idx, &back_id) in plan.inner_back_args.iter().enumerate() {
        if idx == plan.iv_in_idx {
            vec_in_back_args.push(BlockArg::Value(next_sc_iv_in));
        } else {
            vec_in_back_args.push(BlockArg::Value(resolve_f64x2_arg(b, vals, vec_vals, back_id)?));
        }
    }
    let mut vec_in_exit_args = Vec::with_capacity(plan.inner_exit_args.len());
    for &ex_id in &plan.inner_exit_args {
        vec_in_exit_args.push(BlockArg::Value(resolve_f64x2_arg(b, vals, vec_vals, ex_id)?));
    }
    b.ins().brif(cont_in, vec_inner_hdr, &vec_in_back_args, vec_outer_latch, &vec_in_exit_args);
    Some(vec_latch_params)
}

fn emit_vec_latch_and_exit(
    b: &mut FunctionBuilder,
    func: &IrFunction,
    plan: OuterJamPlan,
    (vec_outer_hdr, vec_outer_latch, simd_done, scalar_hdr, exit_clif): (
        ClifBlock,
        ClifBlock,
        ClifBlock,
        ClifBlock,
        ClifBlock,
    ),
    (vec_hdr_params, vec_latch_params, limit_m1, limit_out): (&[Value], &[Value], Value, Value),
    (vals, vec_vals): (&FxHashMap<u32, Value>, &mut FxHashMap<ValueId, Value>),
    state: &mut OuterJamLoweringState,
) -> Option<()> {
    b.switch_to_block(vec_outer_latch);
    for (&lp, &vp) in func.block(plan.outer_latch).params.iter().zip(vec_latch_params.iter()) {
        vec_vals.insert(lp, vp);
    }
    let mut cur_reductions: FxHashMap<ValueId, Value> = FxHashMap::default();
    for &(idx, r_param) in &plan.reduction_params {
        cur_reductions.insert(r_param, vec_hdr_params[idx]);
    }
    let vec_iv = vec_hdr_params[plan.iv_out_idx];
    let vec_iv_plus_1 = b.ins().iadd_imm_s(vec_iv, 1);
    emit_scalar_f64_latch_lane(b, func, &plan, (0, vec_iv), vals, vec_vals, &mut cur_reductions)?;
    emit_scalar_f64_latch_lane(
        b,
        func,
        &plan,
        (1, vec_iv_plus_1),
        vals,
        vec_vals,
        &mut cur_reductions,
    )?;

    let outer_params = &func.block(plan.outer_hdr).params;
    let next_vec_iv = b.ins().iadd_imm_s(vec_iv, 2);
    let cont_out = b.ins().icmp(IntCC::SignedLessThan, next_vec_iv, limit_m1);
    let mut next_vec_hdr_args = Vec::with_capacity(outer_params.len());
    for (idx, &p) in outer_params.iter().enumerate() {
        if idx == plan.iv_out_idx {
            next_vec_hdr_args.push(BlockArg::Value(next_vec_iv));
        } else {
            next_vec_hdr_args.push(BlockArg::Value(*cur_reductions.get(&p)?));
        }
    }
    b.ins().brif(cont_out, vec_outer_hdr, &next_vec_hdr_args, simd_done, &[]);

    b.switch_to_block(simd_done);
    let mut simd_exit_args =
        Vec::with_capacity(plan.outer_exit_args.len() + plan.external_uses.len());
    for &ea in &plan.outer_exit_args {
        simd_exit_args.push(map_exit_value_after_vec(
            b,
            &plan,
            vals,
            next_vec_iv,
            &cur_reductions,
            ea,
        )?);
    }
    if !plan.external_uses.is_empty() {
        let mut rebinds = Vec::with_capacity(plan.external_uses.len());
        for &ext_id in &plan.external_uses {
            let cl_ty =
                if func.value_type(ext_id) == IrType::I32 { types::I32 } else { types::F64 };
            let extra_p = b.append_block_param(exit_clif, cl_ty);
            rebinds.push((ext_id, extra_p));
            simd_exit_args.push(map_exit_value_after_vec(
                b,
                &plan,
                vals,
                next_vec_iv,
                &cur_reductions,
                ext_id,
            )?);
        }
        state.latch_exit_extra_args.insert((plan.outer_latch, plan.outer_exit), plan.external_uses);
        state.exit_val_rebinds.entry(plan.outer_exit).or_default().extend(rebinds);
    }
    let has_tail = b.ins().icmp(IntCC::SignedLessThan, next_vec_iv, limit_out);
    b.ins().brif(has_tail, scalar_hdr, &next_vec_hdr_args, exit_clif, &simd_exit_args);
    Some(())
}

fn validate_outer_jam_operands(
    func: &IrFunction,
    plan: &OuterJamPlan,
    vals: &FxHashMap<u32, Value>,
) -> Option<()> {
    let mut local_defs: FxHashSet<ValueId> = FxHashSet::default();
    for blk_id in [plan.outer_hdr, plan.inner_hdr, plan.outer_latch] {
        local_defs.extend(func.block(blk_id).params.iter().copied());
        local_defs.extend(func.block(blk_id).insts().iter().copied());
    }
    let check_i32 = |id: ValueId, allowed_iv: ValueId| -> bool {
        id == allowed_iv || (!local_defs.contains(&id) && vals.contains_key(&id.0))
    };
    let check_vec = |id: ValueId| -> bool { local_defs.contains(&id) || vals.contains_key(&id.0) };
    let is_fp_op = |op: OpCode| -> bool {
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
    };
    for (blk_id, allowed_iv, allow_hdr_def) in [
        (plan.outer_hdr, plan.iv_out, true),
        (plan.inner_hdr, plan.iv_in, false),
        (plan.outer_latch, plan.iv_out, false),
    ] {
        for &inst in func.block(blk_id).insts() {
            let node = func.node(inst)?;
            if node.op == OpCode::I32ToF64 {
                let src = node.operands()[0];
                if !check_i32(src, allowed_iv)
                    && !(allow_hdr_def && func.block(plan.outer_hdr).insts().contains(&src))
                {
                    return None;
                }
            } else if is_fp_op(node.op) && !node.operands().iter().all(|&o| check_vec(o)) {
                return None;
            }
        }
    }
    let is_red_back = |id: ValueId| -> bool {
        plan.reduction_params.iter().any(|&(idx, _)| id == plan.outer_back_args[idx])
    };
    let check_exit = |id: ValueId| -> bool {
        id == plan.next_iv_out || is_red_back(id) || vals.contains_key(&id.0)
    };
    let inner_args_ok = plan
        .inner_init_args
        .iter()
        .enumerate()
        .all(|(i, &id)| i == plan.iv_in_idx || check_vec(id))
        && plan
            .inner_back_args
            .iter()
            .enumerate()
            .all(|(i, &id)| i == plan.iv_in_idx || check_vec(id))
        && plan.inner_exit_args.iter().all(|&id| check_vec(id))
        && plan.inner_guard.as_ref().is_none_or(|(_, b)| b.iter().all(|&id| check_vec(id)))
        && plan.outer_exit_args.iter().all(|&id| check_exit(id))
        && plan.external_uses.iter().all(|&id| id == plan.next_iv_out || is_red_back(id));
    inner_args_ok.then_some(())
}

impl SimdLoopOptimizer {
    /// Attempts to emit a 2-way `F64X2` outer-loop unroll-and-jam prologue at `cl_blocks[block_id]`
    /// enclosing an inner scalar `f64` recurrence loop and left-associated outer reductions.
    pub(crate) fn try_emit_outer_jam_simd_prologue(
        b: &mut FunctionBuilder,
        (func, block_id, ir_pred_counts): (&IrFunction, BlockId, &FxHashMap<BlockId, usize>),
        vals: &mut FxHashMap<u32, Value>,
        cl_blocks: &[ClifBlock],
        pins: (&[InvariantBasePin], &[InvariantElemPin]),
        (loop_fuel_var, bail_block): (Option<cranelift_frontend::Variable>, &mut Option<ClifBlock>),
        state: &mut OuterJamLoweringState,
    ) -> Option<ClifBlock> {
        let plan = analyze_outer_jam_candidate(func, block_id, ir_pred_counts, pins)?;
        let outer_hdr = plan.outer_hdr;
        let outer_params = &func.block(outer_hdr).params;
        let init_hdr_vals: Vec<Value> =
            outer_params.iter().map(|p| vals.get(&p.0).copied()).collect::<Option<Vec<_>>>()?;
        let i0_out = init_hdr_vals[plan.iv_out_idx];
        let limit_out = *vals.get(&plan.outer_limit.0)?;
        let iv_in_init_val = *vals.get(&plan.iv_in_init.0)?;
        let limit_in = *vals.get(&plan.inner_limit.0)?;
        validate_outer_jam_operands(func, &plan, vals)?;
        let exit_clif = cl_blocks[plan.outer_exit.0 as usize];

        let scalar_hdr = b.create_block();
        let scalar_params = create_outer_hdr_clif_params(b, func, outer_hdr, scalar_hdr);
        let vec_prep = b.create_block();
        let vec_outer_hdr = b.create_block();
        let vec_hdr_params = create_outer_hdr_clif_params(b, func, outer_hdr, vec_outer_hdr);
        let vec_inner_hdr = b.create_block();
        let vec_outer_latch = b.create_block();
        let simd_done = b.create_block();

        let limit_gt_min =
            b.ins().icmp_imm_s(IntCC::SignedGreaterThan, limit_out, i64::from(i32::MIN));
        let limit_m1 = b.ins().iadd_imm_s(limit_out, -1);
        let has_pair = b.ins().icmp(IntCC::SignedLessThan, i0_out, limit_m1);
        let mut can_vec = b.ins().band(limit_gt_min, has_pair);
        if plan.inner_guard.is_none() {
            let inner_ok = b.ins().icmp(IntCC::SignedLessThan, iv_in_init_val, limit_in);
            can_vec = b.ins().band(can_vec, inner_ok);
        }
        let init_block_args: Vec<BlockArg> =
            init_hdr_vals.iter().copied().map(BlockArg::Value).collect();
        b.ins().brif(can_vec, vec_prep, &[], scalar_hdr, &init_block_args);

        b.switch_to_block(vec_prep);
        let mut vec_vals = pre_splat_invariant_f64s(b, func, &plan, vals);
        let outer_step_cost = if loop_fuel_var.is_some() {
            let lim64 = b.ins().sextend(types::I64, limit_in);
            let init64 = b.ins().sextend(types::I64, iv_in_init_val);
            let diff = b.ins().isub(lim64, init64);
            let one = b.ins().iconst(types::I64, 1);
            let pos = b.ins().icmp_imm_s(IntCC::SignedGreaterThan, diff, 1);
            let clamped = b.ins().select(pos, diff, one);
            Some(b.ins().ishl_imm_u(clamped, 1))
        } else {
            None
        };
        b.ins().jump(vec_outer_hdr, &init_block_args);

        b.switch_to_block(vec_outer_hdr);
        if let Some(cost_i64) = outer_step_cost {
            super::emit_simd_header_fuel_bail(b, loop_fuel_var, cost_i64, bail_block);
        }
        let vec_iv = vec_hdr_params[plan.iv_out_idx];
        emit_outer_setup_f64x2(b, func, &plan, vec_iv, vals, &mut vec_vals)?;
        let vec_latch_params = emit_vec_inner_loop(
            b,
            func,
            &plan,
            (iv_in_init_val, limit_in),
            (vec_inner_hdr, vec_outer_latch),
            vals,
            &mut vec_vals,
        )?;
        emit_vec_latch_and_exit(
            b,
            func,
            plan,
            (vec_outer_hdr, vec_outer_latch, simd_done, scalar_hdr, exit_clif),
            (&vec_hdr_params, &vec_latch_params, limit_m1, limit_out),
            (vals, &mut vec_vals),
            state,
        )?;

        b.switch_to_block(scalar_hdr);
        for (&p, &sp) in outer_params.iter().zip(scalar_params.iter()) {
            vals.insert(p.0, sp);
        }
        state.header_overrides.insert(outer_hdr, scalar_hdr);
        Some(scalar_hdr)
    }
}

#[cfg(test)]
mod tests {
    use crate::differential::{run_interpreter, with_native_tier, NativeTier};
    use crate::value::{NormValue, RunResult};

    fn assert_bit_exact_f64_vs_boa(src: &str, label: &str) {
        let interp = match run_interpreter(src) {
            RunResult::Value(NormValue::Number(n)) => n,
            other => panic!("{label}: expected Boa Number, got {other:?}"),
        };
        let jit = with_native_tier(src, NativeTier::Tier2Cranelift, |call| call())
            .unwrap_or_else(|| panic!("{label}: failed to compile on Tier-2 Cranelift"))
            .unwrap_or_else(|| panic!("{label}: bailed on Tier-2 Cranelift"));
        let NormValue::Number(got) = jit else {
            panic!("{label}: expected Tier-2 Number, got {jit:?}");
        };
        if interp.is_nan() && got.is_nan() {
            return;
        }
        assert_eq!(
            got.to_bits(),
            interp.to_bits(),
            "{label}: IEEE-754 bit mismatch: jit={got} ({:#018x}) vs boa={interp} ({:#018x})",
            got.to_bits(),
            interp.to_bits()
        );
    }

    #[test]
    fn outer_jam_f64x2_bit_exact_across_trip_counts_and_ieee_special_values() {
        const MANDELBROT_BENCH: &str = include_str!("../../../benches/js_suite/02_mandelbrot.js");
        assert_bit_exact_f64_vs_boa(MANDELBROT_BENCH, "02_mandelbrot.js");

        for &outer_n in &[-5i32, 0, 1, 2, 3, 29, 30, 31] {
            for &inner_m in &[0i32, 1, 7, 40] {
                let src = format!(
                    "function kernel(n, m) {{ \
                         var checksum = -0.0, dx = 0.075, y0 = -0.3125; \
                         for (var px = 0; px < n; px = px + 1) {{ \
                             var x0 = -2.0 + px * dx, x = -0.0, y = 0.0; \
                             for (var i = 0; i < m; i = i + 1) {{ \
                                 var xtemp = x * x - y * y + x0; \
                                 y = 2.0 * x * y + y0; x = xtemp; \
                             }} \
                             checksum = checksum + x + y; \
                         }} \
                         return checksum; \
                     }} kernel({outer_n}, {inner_m})"
                );
                assert_bit_exact_f64_vs_boa(&src, &format!("mandel(n={outer_n}, m={inner_m})"));
            }
        }

        // Verify IEEE-754 special values: -0.0, +Infinity, -Infinity, and NaN propagation.
        for (tag, seed_expr) in [
            ("neg_zero", "-0.0"),
            ("pos_inf", "1.0 / 0.0"),
            ("neg_inf", "-1.0 / 0.0"),
            ("nan_val", "0.0 / 0.0"),
        ] {
            let special_src = format!(
                "function specialKernel(n) {{ \
                     var acc = -0.0, s = {seed_expr}; \
                     for (var px = 0; px < n; px = px + 1) {{ \
                         var x0 = px * 0.0 + s, x = -0.0, y = -0.0; \
                         for (var i = 0; i < 6; i = i + 1) {{ \
                             var xt = x + x0; y = y * 1.0 - 0.0; x = xt; \
                         }} \
                         acc = acc + x + y; \
                     }} \
                     return acc; \
                 }} specialKernel(5)"
            );
            assert_bit_exact_f64_vs_boa(&special_src, tag);
        }
    }
}
