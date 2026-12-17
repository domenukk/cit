//! General 4-wide `I32X4` SIMD sum-reduction vectorization pass (`simd_opt::reduction`).
//!
//! Vectorizes counted stride-1 `i32` sum-reduction loops of the shape:
//! ```text
//! for (i = start; i < end; i += 1) {
//!     acc = acc + expr(a[i], b[i], ...);
//! }
//! ```
//! where:
//! - The reduction update is wrapping `AddI32` or overflow-proven `AddI32Ovf`.
//! - `expr(...)` is a pure/read-only `i32` expression DAG over stride-1 infallible loads
//!   (`Int32Array` `LoadRaw`, packed scalar stack `I32` arrays, or dense type-proven boxed `I32`
//!   arrays) combined with wrapping/overflow-proven `i32` ALU ops (`+`, `-`, `*`, `&`, `|`, `^`),
//!   constants, and loop-invariant `i32` scalars (covering plain array sums, `a[i] * b[i]` dot
//!   products, `a[i] ^ mask` element transforms, and affine reductions).
//!
//! Soundness:
//! - Exact two's-complement `i32` addition modulo `2^32` is associative and commutative, so
//!   accumulating four independent lanes in `types::I32X4`, performing a horizontal lane sum
//!   `(l0 + l1) + (l2 + l3)`, adding `acc0`, and finishing any `< 4` tail in the original scalar
//!   loop is bit-for-bit identical to scalar left-to-right accumulation for all inputs (including
//!   negative values and `i32::MAX`/`i32::MIN` wraparound).
//! - Any `AddI32Ovf`/`SubI32Ovf`/`MulI32Ovf` inside the reduction or element DAG MUST carry
//!   `is_overflow_proven`, guaranteeing zero overflow bailouts can ever be skipped or reordered.

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    types, Block as ClifBlock, BlockArg, InstBuilder, MemFlagsData, Type, Value,
};
use cranelift_frontend::FunctionBuilder;
use rustc_hash::{FxHashMap, FxHashSet};

use super::{emit_vec_alu_op, splat_scalar_operand, SimdLoopOptimizer, VectorLaneKind};
use crate::jit::ir::{
    effect_of, BlockId, ConstValue, Effect, IrFunction, IrType, OpCode, Terminator, ValueId,
};
use crate::value::{JitValue, ObjHeader};

const I32X4_LANES: i64 = 4;
const RAW_I32_ELEM_SIZE: u8 = 4;
const RAW_I32_SHIFT: i64 = 2;
const BOXED_SLOT_STRIDE: i32 = ObjHeader::SLOT_STRIDE as i32;
const BOXED_SLOT_SHIFT: i64 = ObjHeader::SLOT_STRIDE.trailing_zeros() as i64;
const BOXED_PAYLOAD_OFF: i32 = JitValue::PAYLOAD_OFFSET as i32;

#[derive(Clone, Copy, PartialEq, Eq)]
enum ReductionLoadLayout {
    ContiguousI32,
    BoxedHomogI32,
}

struct SumReductionPlan {
    iv_param_idx: usize,
    iv_id: ValueId,
    acc_id: ValueId,
    next_iv_id: ValueId,
    next_acc_id: ValueId,
    limit_id: ValueId,
    term_id: ValueId,
    exit_block: BlockId,
    else_args: Vec<ValueId>,
    rebind_next_acc: bool,
    rebind_next_iv: bool,
    expr_order: Vec<ValueId>,
    load_layouts: FxHashMap<ValueId, (ValueId, ReductionLoadLayout)>,
    i26_f64_muls: FxHashMap<ValueId, (ValueId, ValueId)>,
    src_bases: Vec<ValueId>,
    uses_iv_lanes: bool,
}

fn classify_reduction_i32_load(
    func: &IrFunction,
    inst_id: ValueId,
    iv_id: ValueId,
    packed_stride_fn: fn(&IrFunction, ValueId) -> Option<u8>,
) -> Option<(ValueId, ReductionLoadLayout)> {
    let node = func.node(inst_id)?;
    let ops = node.operands();
    if node.ty != IrType::I32
        || ops.len() != 2
        || ops[1] != iv_id
        || !func.is_bounds_proven(inst_id)
        || !func.is_shape_proven(inst_id)
    {
        return None;
    }
    let base = ops[0];
    if !func.is_non_null_proven(inst_id) && !func.is_value_non_null_proven(base) {
        return None;
    }
    match node.op {
        OpCode::LoadRaw
            if func.load_raw_kind(inst_id) == Some(crate::value::TypedArrayKind::Int32) =>
        {
            Some((base, ReductionLoadLayout::ContiguousI32))
        }
        OpCode::Load => {
            let origin = func.resolve_origin_alloc(base).unwrap_or(base);
            if packed_stride_fn(func, origin) == Some(RAW_I32_ELEM_SIZE) {
                Some((base, ReductionLoadLayout::ContiguousI32))
            } else if func.is_type_proven(inst_id) {
                Some((base, ReductionLoadLayout::BoxedHomogI32))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn is_supported_reduction_alu(func: &IrFunction, inst_id: ValueId) -> bool {
    let Some(node) = func.node(inst_id) else {
        return false;
    };
    if node.ty != IrType::I32 {
        return false;
    }
    match node.op {
        OpCode::ConstI32
        | OpCode::AddI32
        | OpCode::SubI32
        | OpCode::MulI32
        | OpCode::BitAndI32
        | OpCode::BitOrI32
        | OpCode::BitXorI32 => true,
        OpCode::AddI32Ovf | OpCode::SubI32Ovf | OpCode::MulI32Ovf => {
            func.is_overflow_proven(inst_id)
        }
        _ => false,
    }
}

fn match_i26_f64_mul_to_int32(func: &IrFunction, inst_id: ValueId) -> Option<(ValueId, ValueId)> {
    let n = func.node(inst_id)?;
    if n.op != OpCode::F64ToInt32 || n.operands().len() != 1 {
        return None;
    }
    let mul_n = func.node(n.operands()[0])?;
    if mul_n.op != OpCode::MulF64 || mul_n.operands().len() != 2 {
        return None;
    }
    let l_n = func.node(mul_n.operands()[0])?;
    let r_n = func.node(mul_n.operands()[1])?;
    if l_n.op != OpCode::I32ToF64
        || r_n.op != OpCode::I32ToF64
        || l_n.operands().len() != 1
        || r_n.operands().len() != 1
    {
        return None;
    }
    Some((l_n.operands()[0], r_n.operands()[0]))
}

struct ReductionDagCollector<'a> {
    func: &'a IrFunction,
    iv_id: ValueId,
    acc_id: ValueId,
    block_inst_set: &'a FxHashSet<ValueId>,
    packed_stride_fn: fn(&IrFunction, ValueId) -> Option<u8>,
    visited: FxHashSet<ValueId>,
    order: Vec<ValueId>,
    load_layouts: FxHashMap<ValueId, (ValueId, ReductionLoadLayout)>,
    i26_f64_muls: FxHashMap<ValueId, (ValueId, ValueId)>,
    intermediate_f64_ops: FxHashSet<ValueId>,
    src_bases: Vec<ValueId>,
    uses_iv_lanes: bool,
}

impl ReductionDagCollector<'_> {
    fn dfs(&mut self, cur: ValueId) -> bool {
        if !self.block_inst_set.contains(&cur) {
            if cur == self.iv_id {
                self.uses_iv_lanes = true;
                return true;
            }
            return cur != self.acc_id && self.func.value_type(cur) == IrType::I32;
        }
        if !self.visited.insert(cur) {
            return true;
        }
        if let Some((base, layout)) =
            classify_reduction_i32_load(self.func, cur, self.iv_id, self.packed_stride_fn)
        {
            if self.block_inst_set.contains(&base) || base == self.iv_id || base == self.acc_id {
                return false;
            }
            self.load_layouts.insert(cur, (base, layout));
            if !self.src_bases.contains(&base) {
                self.src_bases.push(base);
            }
            self.order.push(cur);
            return true;
        }
        if let Some((lhs_i32, rhs_i32)) = match_i26_f64_mul_to_int32(self.func, cur) {
            if !self.dfs(lhs_i32) || !self.dfs(rhs_i32) {
                return false;
            }
            if let Some(n) = self.func.node(cur) {
                let mul_id = n.operands()[0];
                self.intermediate_f64_ops.insert(mul_id);
                if let Some(mn) = self.func.node(mul_id) {
                    for &w_op in mn.operands() {
                        self.intermediate_f64_ops.insert(w_op);
                    }
                }
            }
            self.i26_f64_muls.insert(cur, (lhs_i32, rhs_i32));
            self.order.push(cur);
            return true;
        }
        if !is_supported_reduction_alu(self.func, cur) {
            return false;
        }
        let Some(node) = self.func.node(cur) else {
            return false;
        };
        for &op in node.operands() {
            if !self.dfs(op) {
                return false;
            }
        }
        self.order.push(cur);
        true
    }
}

fn is_step_one_iv(func: &IrFunction, next_iv: ValueId, iv_id: ValueId) -> bool {
    let Some(node) = func.node(next_iv) else {
        return false;
    };
    if !matches!(node.op, OpCode::AddI32 | OpCode::AddI32Ovf) || node.operands().len() != 2 {
        return false;
    }
    let (a, b) = (node.operands()[0], node.operands()[1]);
    (a == iv_id && func.const_value(b) == Some(ConstValue::I32(1)))
        || (b == iv_id && func.const_value(a) == Some(ConstValue::I32(1)))
}

fn match_reduction_acc(func: &IrFunction, next_acc: ValueId, acc_id: ValueId) -> Option<ValueId> {
    let node = func.node(next_acc)?;
    let add_ok = node.op == OpCode::AddI32
        || (node.op == OpCode::AddI32Ovf && func.is_overflow_proven(next_acc));
    if !add_ok || node.ty != IrType::I32 || node.operands().len() != 2 {
        return None;
    }
    let (lhs, rhs) = (node.operands()[0], node.operands()[1]);
    if lhs == acc_id && rhs != acc_id {
        Some(rhs)
    } else if rhs == acc_id && lhs != acc_id {
        Some(lhs)
    } else {
        None
    }
}

fn collect_local_values_used_outside_block(
    func: &IrFunction,
    block_id: BlockId,
    local_vals: &FxHashSet<ValueId>,
) -> FxHashSet<ValueId> {
    let mut used = FxHashSet::default();
    for (bi, blk) in func.blocks().iter().enumerate() {
        if BlockId(bi as u32) == block_id {
            continue;
        }
        for &iv in blk.insts() {
            if let Some(n) = func.node(iv) {
                for &op in n.operands() {
                    if local_vals.contains(&op) {
                        used.insert(op);
                    }
                }
            }
        }
        match &blk.term {
            Terminator::Jump { args, .. } => {
                for &a in args {
                    if local_vals.contains(&a) {
                        used.insert(a);
                    }
                }
            }
            Terminator::Brif { cond, then_args, else_args, .. } => {
                if local_vals.contains(cond) {
                    used.insert(*cond);
                }
                for &a in then_args.iter().chain(else_args.iter()) {
                    if local_vals.contains(&a) {
                        used.insert(a);
                    }
                }
            }
            Terminator::Return { value: Some(v) } if local_vals.contains(v) => {
                used.insert(*v);
            }
            Terminator::Return { value: None } | Terminator::EntryBail { .. } => {}
            Terminator::Return { value: Some(_) } => {}
        }
    }
    used
}

fn try_match_reduction_order(
    func: &IrFunction,
    block: &crate::jit::ir::Block,
    iv_param_idx: usize,
    (cond, then_args, else_block, else_args): (ValueId, &[ValueId], BlockId, &[ValueId]),
    (block_inst_set, local_vals, used_outside): (
        &FxHashSet<ValueId>,
        &FxHashSet<ValueId>,
        &FxHashSet<ValueId>,
    ),
    exit_is_single_pred: bool,
    packed_stride_fn: fn(&IrFunction, ValueId) -> Option<u8>,
) -> Option<SumReductionPlan> {
    let iv_id = block.params[iv_param_idx];
    let acc_id = block.params[1 - iv_param_idx];
    let next_iv_id = then_args[iv_param_idx];
    let next_acc_id = then_args[1 - iv_param_idx];
    if !is_step_one_iv(func, next_iv_id, iv_id) {
        return None;
    }
    let mut rebind_next_acc = false;
    let mut rebind_next_iv = false;
    for &u in used_outside {
        if u == next_acc_id && exit_is_single_pred {
            rebind_next_acc = true;
        } else if u == next_iv_id && exit_is_single_pred {
            rebind_next_iv = true;
        } else {
            return None;
        }
    }
    let cond_node = func.node(cond)?;
    let (cmp_lhs, limit_id) = (cond_node.operands()[0], cond_node.operands()[1]);
    if cmp_lhs != next_iv_id || local_vals.contains(&limit_id) {
        return None;
    }
    let term_id = match_reduction_acc(func, next_acc_id, acc_id)?;
    if else_args.iter().any(|&a| a != next_acc_id && a != next_iv_id && local_vals.contains(&a)) {
        return None;
    }
    let mut collector = ReductionDagCollector {
        func,
        iv_id,
        acc_id,
        block_inst_set,
        packed_stride_fn,
        visited: FxHashSet::default(),
        order: Vec::new(),
        load_layouts: FxHashMap::default(),
        i26_f64_muls: FxHashMap::default(),
        intermediate_f64_ops: FxHashSet::default(),
        src_bases: Vec::new(),
        uses_iv_lanes: false,
    };
    if !collector.dfs(term_id) || (collector.load_layouts.is_empty() && !collector.uses_iv_lanes) {
        return None;
    }
    let expr_set: FxHashSet<ValueId> = collector.order.iter().copied().collect();
    let all_accounted = block.insts().iter().all(|&inst_id| {
        inst_id == next_iv_id
            || inst_id == next_acc_id
            || inst_id == cond
            || expr_set.contains(&inst_id)
            || collector.intermediate_f64_ops.contains(&inst_id)
            || func
                .node(inst_id)
                .is_some_and(|n| matches!(n.op, OpCode::ConstI32 | OpCode::ConstF64))
    });
    if !all_accounted {
        return None;
    }
    Some(SumReductionPlan {
        iv_param_idx,
        iv_id,
        acc_id,
        next_iv_id,
        next_acc_id,
        limit_id,
        term_id,
        exit_block: else_block,
        else_args: else_args.to_vec(),
        rebind_next_acc,
        rebind_next_iv,
        expr_order: collector.order,
        load_layouts: collector.load_layouts,
        i26_f64_muls: collector.i26_f64_muls,
        src_bases: collector.src_bases,
        uses_iv_lanes: collector.uses_iv_lanes,
    })
}

fn analyze_i32x4_sum_reduction(
    func: &IrFunction,
    block_id: BlockId,
    ir_pred_counts: &FxHashMap<BlockId, usize>,
    packed_stride_fn: fn(&IrFunction, ValueId) -> Option<u8>,
) -> Option<SumReductionPlan> {
    if crate::jit::slh::is_enabled()
        || block_id == func.entry()
        || ir_pred_counts.get(&block_id).copied() != Some(2)
    {
        return None;
    }
    let block = func.block(block_id);
    if block.params.len() != 2
        || func.value_type(block.params[0]) != IrType::I32
        || func.value_type(block.params[1]) != IrType::I32
    {
        return None;
    }
    let Terminator::Brif { cond, then_block, then_args, else_block, else_args } = &block.term
    else {
        return None;
    };
    if *then_block != block_id || *else_block == block_id || then_args.len() != 2 {
        return None;
    }
    let block_inst_set: FxHashSet<ValueId> = block.insts().iter().copied().collect();
    if block
        .insts()
        .iter()
        .any(|&i| func.node(i).is_none_or(|n| effect_of(n.op) >= Effect::WritesMem))
    {
        return None;
    }
    let mut local_vals = block_inst_set.clone();
    local_vals.insert(block.params[0]);
    local_vals.insert(block.params[1]);
    let used_outside = collect_local_values_used_outside_block(func, block_id, &local_vals);
    let exit_is_single_pred = ir_pred_counts.get(else_block).copied() == Some(1);
    let cond_node = func.node(*cond)?;
    if cond_node.op != OpCode::CmpLtI32 || cond_node.operands().len() != 2 {
        return None;
    }
    for iv_param_idx in [0usize, 1usize] {
        if let Some(plan) = try_match_reduction_order(
            func,
            block,
            iv_param_idx,
            (*cond, then_args, *else_block, else_args),
            (&block_inst_set, &local_vals, &used_outside),
            exit_is_single_pred,
            packed_stride_fn,
        ) {
            return Some(plan);
        }
    }
    None
}

fn load_reduction_i32x4(
    b: &mut FunctionBuilder,
    slots_ptr: Value,
    vec_iv_u64: Value,
    layout: ReductionLoadLayout,
    mem_flags: MemFlagsData,
    chunk_idx: i32,
) -> Value {
    match layout {
        ReductionLoadLayout::ContiguousI32 => {
            let byte_off = b.ins().ishl_imm_u(vec_iv_u64, RAW_I32_SHIFT);
            let addr = b.ins().iadd(slots_ptr, byte_off);
            b.ins().load(types::I32X4, mem_flags.with_notrap(), addr, chunk_idx * 16)
        }
        ReductionLoadLayout::BoxedHomogI32 => {
            let byte_off = b.ins().ishl_imm_u(vec_iv_u64, BOXED_SLOT_SHIFT);
            let addr = b.ins().iadd(slots_ptr, byte_off);
            let base_disp = chunk_idx * 4 * BOXED_SLOT_STRIDE + BOXED_PAYLOAD_OFF;
            let flags = mem_flags.with_notrap();
            let v0 = b.ins().load(types::I32, flags, addr, base_disp);
            let v1 = b.ins().load(types::I32, flags, addr, base_disp + BOXED_SLOT_STRIDE);
            let v2 = b.ins().load(types::I32, flags, addr, base_disp + 2 * BOXED_SLOT_STRIDE);
            let v3 = b.ins().load(types::I32, flags, addr, base_disp + 3 * BOXED_SLOT_STRIDE);
            let vec0 = b.ins().splat(types::I32X4, v0);
            let vec1 = b.ins().insertlane(vec0, v1, 1);
            let vec2 = b.ins().insertlane(vec1, v2, 2);
            b.ins().insertlane(vec2, v3, 3)
        }
    }
}

fn hoist_reduction_slots_and_splats(
    b: &mut FunctionBuilder,
    func: &IrFunction,
    plan: &SumReductionPlan,
    vals: &FxHashMap<u32, Value>,
    ptr_ty: Type,
) -> (FxHashMap<ValueId, Value>, FxHashMap<ValueId, Value>) {
    let mut hoisted_slots: FxHashMap<ValueId, Value> = FxHashMap::default();
    for &sb in &plan.src_bases {
        let obj = vals[&sb.0];
        let s_ptr =
            b.ins().load(ptr_ty, MemFlagsData::trusted(), obj, ObjHeader::SLOTS_OFFSET as i32);
        hoisted_slots.insert(sb, s_ptr);
    }

    let mut hoisted_splats: FxHashMap<ValueId, Value> = FxHashMap::default();
    let expr_set: FxHashSet<ValueId> = plan.expr_order.iter().copied().collect();
    for &inst_id in &plan.expr_order {
        if plan.load_layouts.contains_key(&inst_id) {
            continue;
        }
        if let Some(&(l_op, r_op)) = plan.i26_f64_muls.get(&inst_id) {
            for op in [l_op, r_op] {
                if !expr_set.contains(&op)
                    && op != plan.iv_id
                    && op != plan.acc_id
                    && !hoisted_splats.contains_key(&op)
                {
                    if let Some(splatted) = splat_scalar_operand(b, vals, op, VectorLaneKind::I32x4)
                    {
                        hoisted_splats.insert(op, splatted);
                    }
                }
            }
            continue;
        }
        if let Some(node) = func.node(inst_id) {
            for &op in node.operands() {
                if !expr_set.contains(&op)
                    && op != plan.iv_id
                    && op != plan.acc_id
                    && !hoisted_splats.contains_key(&op)
                {
                    if let Some(splatted) = splat_scalar_operand(b, vals, op, VectorLaneKind::I32x4)
                    {
                        hoisted_splats.insert(op, splatted);
                    }
                }
            }
        }
    }
    (hoisted_slots, hoisted_splats)
}

fn build_iv_ramp_vec(b: &mut FunctionBuilder, base_iv: Value) -> Value {
    let v = b.ins().splat(types::I32X4, base_iv);
    let c0 = b.ins().iconst(types::I32, 0);
    let c1 = b.ins().iconst(types::I32, 1);
    let c2 = b.ins().iconst(types::I32, 2);
    let c3 = b.ins().iconst(types::I32, 3);
    let r0 = b.ins().splat(types::I32X4, c0);
    let r1 = b.ins().insertlane(r0, c1, 1);
    let r2 = b.ins().insertlane(r1, c2, 2);
    let ramp = b.ins().insertlane(r2, c3, 3);
    b.ins().iadd(v, ramp)
}

fn emit_reduction_term_vec(
    b: &mut FunctionBuilder,
    func: &IrFunction,
    plan: &SumReductionPlan,
    vals: &FxHashMap<u32, Value>,
    hoisted_slots: &FxHashMap<ValueId, Value>,
    hoisted_splats: &FxHashMap<ValueId, Value>,
    (vec_iv_u64, iv_vec, bias_v, chunk_idx): (Value, Option<Value>, Option<Value>, i32),
) -> Option<(Value, Option<Value>)> {
    let mut vec_vals: FxHashMap<ValueId, Value> = hoisted_splats.clone();
    if let Some(ivv) = iv_vec {
        vec_vals.insert(plan.iv_id, ivv);
    }
    let mut i26_bad_mask: Option<Value> = None;
    for &inst_id in &plan.expr_order {
        if let Some(&(src_base, layout)) = plan.load_layouts.get(&inst_id) {
            let slots_ptr = *hoisted_slots.get(&src_base)?;
            let origin = func.resolve_origin_alloc(src_base).unwrap_or(src_base);
            let mem_flags =
                crate::jit::backend::cranelift::stack_alloc_mem_flags(b, func, origin, false);
            let loaded =
                load_reduction_i32x4(b, slots_ptr, vec_iv_u64, layout, mem_flags, chunk_idx);
            vec_vals.insert(inst_id, loaded);
            continue;
        }
        if let Some(&(l_op, r_op)) = plan.i26_f64_muls.get(&inst_id) {
            let lv = vec_vals
                .get(&l_op)
                .copied()
                .or_else(|| splat_scalar_operand(b, vals, l_op, VectorLaneKind::I32x4))?;
            let rv = vec_vals
                .get(&r_op)
                .copied()
                .or_else(|| splat_scalar_operand(b, vals, r_op, VectorLaneKind::I32x4))?;
            // Guard: -(2^26) <= lane < 2^26  <=>  ((lane + 2^26) >> 27) == 0.
            let bias = bias_v.unwrap_or_else(|| {
                let s = b.ins().iconst(types::I32, 1 << 26);
                b.ins().splat(types::I32X4, s)
            });
            let l_off = b.ins().iadd(lv, bias);
            let r_off = b.ins().iadd(rv, bias);
            let l_hi = b.ins().ushr_imm_u(l_off, 27);
            let r_hi = b.ins().ushr_imm_u(r_off, 27);
            let hi = b.ins().bor(l_hi, r_hi);
            i26_bad_mask = Some(match i26_bad_mask {
                Some(prev) => b.ins().bor(prev, hi),
                None => hi,
            });
            let prod = b.ins().imul(lv, rv);
            vec_vals.insert(inst_id, prod);
            continue;
        }
        let node = func.node(inst_id)?;
        let v = emit_vec_alu_op(b, func, inst_id, node, VectorLaneKind::I32x4, vals, &vec_vals)?;
        vec_vals.insert(inst_id, v);
    }
    let term = vec_vals
        .get(&plan.term_id)
        .copied()
        .or_else(|| splat_scalar_operand(b, vals, plan.term_id, VectorLaneKind::I32x4))?;
    Some((term, i26_bad_mask))
}

fn build_reduction_exit_args(
    b: &mut FunctionBuilder,
    plan: &SumReductionPlan,
    vals: &FxHashMap<u32, Value>,
    limit_val: Value,
    reduced_acc: Value,
) -> Option<Vec<BlockArg>> {
    let mut args = Vec::with_capacity(plan.else_args.len());
    for &ea in &plan.else_args {
        let v = if ea == plan.next_acc_id {
            reduced_acc
        } else if ea == plan.next_iv_id {
            limit_val
        } else {
            let raw = *vals.get(&ea.0)?;
            if b.func.dfg.value_type(raw) == types::I8 {
                b.ins().uextend(types::I32, raw)
            } else {
                raw
            }
        };
        args.push(BlockArg::Value(v));
    }
    Some(args)
}

fn validate_reduction_plan_operands(
    b: &FunctionBuilder,
    func: &IrFunction,
    plan: &SumReductionPlan,
    vals: &FxHashMap<u32, Value>,
) -> Option<()> {
    if plan.src_bases.iter().any(|sb| !vals.contains_key(&sb.0)) {
        return None;
    }
    if plan
        .else_args
        .iter()
        .any(|&ea| ea != plan.next_acc_id && ea != plan.next_iv_id && !vals.contains_key(&ea.0))
    {
        return None;
    }
    let expr_set: FxHashSet<ValueId> = plan.expr_order.iter().copied().collect();
    for &inst_id in &plan.expr_order {
        if plan.load_layouts.contains_key(&inst_id) {
            continue;
        }
        if let Some(&(l_op, r_op)) = plan.i26_f64_muls.get(&inst_id) {
            for op in [l_op, r_op] {
                if !expr_set.contains(&op) && op != plan.iv_id && op != plan.acc_id {
                    let v = *vals.get(&op.0)?;
                    if b.func.dfg.value_type(v) != types::I32 {
                        return None;
                    }
                }
            }
            continue;
        }
        let node = func.node(inst_id)?;
        for &op in node.operands() {
            if !expr_set.contains(&op) && op != plan.iv_id && op != plan.acc_id {
                let v = *vals.get(&op.0)?;
                if b.func.dfg.value_type(v) != types::I32 {
                    return None;
                }
            }
        }
    }
    if !expr_set.contains(&plan.term_id) {
        let v = *vals.get(&plan.term_id.0)?;
        if b.func.dfg.value_type(v) != types::I32 {
            return None;
        }
    }
    Some(())
}

struct UnrolledReductionBlocks {
    simd_hdr: ClifBlock,
    vec_iv: Value,
    vec_acc0: Value,
    vec_acc1: Value,
    vec_bad: Value,
    iv_vec0: Option<Value>,
    tail_chk: ClifBlock,
    t_iv: Value,
    t_acc: Value,
    t_bad: Value,
    tail_body: ClifBlock,
    simd_done: ClifBlock,
    done_acc: Value,
    done_bad: Value,
}

fn emit_unrolled_reduction_body(
    b: &mut FunctionBuilder,
    func: &IrFunction,
    plan: &SumReductionPlan,
    vals: &FxHashMap<u32, Value>,
    hoisted: (&FxHashMap<ValueId, Value>, &FxHashMap<ValueId, Value>),
    (ptr_ty, unroll2_limit, vec_limit, bias_v, iv_steps): (
        Type,
        Value,
        Value,
        Option<Value>,
        Option<(Value, Value)>,
    ),
    blks: &UnrolledReductionBlocks,
) -> Option<()> {
    let (hoisted_slots, hoisted_splats) = hoisted;
    b.switch_to_block(blks.simd_hdr);
    let vi_u64 = b.ins().uextend(ptr_ty, blks.vec_iv);
    let cur_iv1 = blks.iv_vec0.zip(iv_steps).map(|(v0, (s4, _))| b.ins().iadd(v0, s4));
    let (term0, bad0) = emit_reduction_term_vec(
        b,
        func,
        plan,
        vals,
        hoisted_slots,
        hoisted_splats,
        (vi_u64, blks.iv_vec0, bias_v, 0),
    )?;
    let (term1, bad1) = emit_reduction_term_vec(
        b,
        func,
        plan,
        vals,
        hoisted_slots,
        hoisted_splats,
        (vi_u64, cur_iv1, bias_v, 1),
    )?;
    let next_acc0 = b.ins().iadd(blks.vec_acc0, term0);
    let next_acc1 = b.ins().iadd(blks.vec_acc1, term1);
    let next_bad = match (bad0, bad1) {
        (Some(b0), Some(b1)) => {
            let both = b.ins().bor(b0, b1);
            b.ins().bor(blks.vec_bad, both)
        }
        (Some(bx), None) | (None, Some(bx)) => b.ins().bor(blks.vec_bad, bx),
        (None, None) => blks.vec_bad,
    };
    let next_vi = b.ins().iadd_imm_s(blks.vec_iv, I32X4_LANES * 2);
    let cont_vec = b.ins().icmp(IntCC::SignedLessThan, next_vi, unroll2_limit);
    let exit_merge_b = b.create_block();
    if let (Some(v0), Some((_, s8))) = (blks.iv_vec0, iv_steps) {
        let v_next = b.ins().iadd(v0, s8);
        b.ins().brif(
            cont_vec,
            blks.simd_hdr,
            &[
                BlockArg::Value(next_vi),
                BlockArg::Value(next_acc0),
                BlockArg::Value(next_acc1),
                BlockArg::Value(next_bad),
                BlockArg::Value(v_next),
            ],
            exit_merge_b,
            &[],
        );
    } else {
        b.ins().brif(
            cont_vec,
            blks.simd_hdr,
            &[
                BlockArg::Value(next_vi),
                BlockArg::Value(next_acc0),
                BlockArg::Value(next_acc1),
                BlockArg::Value(next_bad),
            ],
            exit_merge_b,
            &[],
        );
    }
    b.switch_to_block(exit_merge_b);
    let sum_acc = b.ins().iadd(next_acc0, next_acc1);
    b.ins().jump(
        blks.tail_chk,
        &[BlockArg::Value(next_vi), BlockArg::Value(sum_acc), BlockArg::Value(next_bad)],
    );

    b.switch_to_block(blks.tail_chk);
    let has_one_vec = b.ins().icmp(IntCC::SignedLessThan, blks.t_iv, vec_limit);
    b.ins().brif(
        has_one_vec,
        blks.tail_body,
        &[],
        blks.simd_done,
        &[BlockArg::Value(blks.t_acc), BlockArg::Value(blks.t_bad)],
    );

    b.switch_to_block(blks.tail_body);
    let t_u64 = b.ins().uextend(ptr_ty, blks.t_iv);
    let t_iv_vec = plan.uses_iv_lanes.then(|| build_iv_ramp_vec(b, blks.t_iv));
    let (t_term, t_bad_opt) = emit_reduction_term_vec(
        b,
        func,
        plan,
        vals,
        hoisted_slots,
        hoisted_splats,
        (t_u64, t_iv_vec, bias_v, 0),
    )?;
    let t_acc_next = b.ins().iadd(blks.t_acc, t_term);
    let t_bad_next = t_bad_opt.map_or(blks.t_bad, |tb| b.ins().bor(blks.t_bad, tb));
    b.ins().jump(blks.simd_done, &[BlockArg::Value(t_acc_next), BlockArg::Value(t_bad_next)]);
    Some(())
}

fn emit_post_loop_i26_check(
    b: &mut FunctionBuilder,
    done_bad: Value,
    loop_fuel_var: Option<cranelift_frontend::Variable>,
    vec_iters: Value,
    scalar_hdr: ClifBlock,
    scalar_args: &[BlockArg; 2],
) {
    // Single post-loop check: if any lane exceeded `|x| < 2^26`, refund pre-charged fuel
    // and re-run the pure read-only loop in scalar for exact IEEE-754 f64 multiplication.
    let any_bad = b.ins().vany_true(done_bad);
    let bad_bail_b = b.create_block();
    b.set_cold_block(bad_bail_b);
    let ok_b = b.create_block();
    b.ins().brif(any_bad, bad_bail_b, &[], ok_b, &[]);
    b.switch_to_block(bad_bail_b);
    if let Some(fv) = loop_fuel_var {
        let cur_f = b.use_var(fv);
        let refund = b.ins().uextend(types::I64, vec_iters);
        let restored = b.ins().iadd(cur_f, refund);
        b.def_var(fv, restored);
    }
    b.ins().jump(scalar_hdr, scalar_args);
    b.switch_to_block(ok_b);
}

fn alloc_unrolled_reduction_blocks(
    b: &mut FunctionBuilder,
    uses_iv_lanes: bool,
) -> UnrolledReductionBlocks {
    let simd_hdr = b.create_block();
    let tail_chk = b.create_block();
    let simd_done = b.create_block();
    UnrolledReductionBlocks {
        simd_hdr,
        vec_iv: b.append_block_param(simd_hdr, types::I32),
        vec_acc0: b.append_block_param(simd_hdr, types::I32X4),
        vec_acc1: b.append_block_param(simd_hdr, types::I32X4),
        vec_bad: b.append_block_param(simd_hdr, types::I32X4),
        iv_vec0: uses_iv_lanes.then(|| b.append_block_param(simd_hdr, types::I32X4)),
        tail_chk,
        t_iv: b.append_block_param(tail_chk, types::I32),
        t_acc: b.append_block_param(tail_chk, types::I32X4),
        t_bad: b.append_block_param(tail_chk, types::I32X4),
        tail_body: b.create_block(),
        simd_done,
        done_acc: b.append_block_param(simd_done, types::I32X4),
        done_bad: b.append_block_param(simd_done, types::I32X4),
    }
}

fn emit_reduction_entry_dispatch(
    b: &mut FunctionBuilder,
    blks: &UnrolledReductionBlocks,
    (i0, unroll2_iters, zero_v): (Value, Value, Value),
    uses_iv_lanes: bool,
) {
    let has_unroll2 = b.ins().icmp_imm_s(IntCC::NotEqual, unroll2_iters, 0);
    let tail_init = [BlockArg::Value(i0), BlockArg::Value(zero_v), BlockArg::Value(zero_v)];
    if uses_iv_lanes {
        let iv_ramp0 = build_iv_ramp_vec(b, i0);
        b.ins().brif(
            has_unroll2,
            blks.simd_hdr,
            &[
                BlockArg::Value(i0),
                BlockArg::Value(zero_v),
                BlockArg::Value(zero_v),
                BlockArg::Value(zero_v),
                BlockArg::Value(iv_ramp0),
            ],
            blks.tail_chk,
            &tail_init,
        );
    } else {
        b.ins().brif(
            has_unroll2,
            blks.simd_hdr,
            &[
                BlockArg::Value(i0),
                BlockArg::Value(zero_v),
                BlockArg::Value(zero_v),
                BlockArg::Value(zero_v),
            ],
            blks.tail_chk,
            &tail_init,
        );
    }
}

impl SimdLoopOptimizer {
    /// Attempts to emit a 2×-unrolled 4-wide `I32X4` SIMD sum-reduction vector pre-loop (with
    /// horizontal lane reduction, deferred post-loop `|x| < 2^26` exactness check, and scalar
    /// remainder tail) in `cl_blocks[block_id]`, returning `Some(scalar_hdr)` if vectorized.
    pub(crate) fn try_emit_i32x4_sum_reduction_prologue(
        b: &mut FunctionBuilder,
        (func, block_id, ir_pred_counts): (&IrFunction, BlockId, &FxHashMap<BlockId, usize>),
        vals: &mut FxHashMap<u32, Value>,
        (cl_blocks, ptr_ty, loop_fuel_var): (
            &[ClifBlock],
            Type,
            Option<cranelift_frontend::Variable>,
        ),
        packed_stride_fn: fn(&IrFunction, ValueId) -> Option<u8>,
        outer_jam: &mut super::OuterJamLoweringState,
    ) -> Option<ClifBlock> {
        let plan = analyze_i32x4_sum_reduction(func, block_id, ir_pred_counts, packed_stride_fn)?;
        let i0 = *vals.get(&plan.iv_id.0)?;
        let acc0 = *vals.get(&plan.acc_id.0)?;
        let limit_val = *vals.get(&plan.limit_id.0)?;
        // Pre-validate every fallible lookup BEFORE terminating `cl_blocks[block_id]` so a
        // rejected operand can never leave `b` in an unterminated internal block.
        validate_reduction_plan_operands(b, func, &plan, vals)?;
        let pack_pair = |iv_v: Value, acc_v: Value| -> [BlockArg; 2] {
            if plan.iv_param_idx == 0 {
                [BlockArg::Value(iv_v), BlockArg::Value(acc_v)]
            } else {
                [BlockArg::Value(acc_v), BlockArg::Value(iv_v)]
            }
        };

        let scalar_hdr = b.create_block();
        let sp0 = b.append_block_param(scalar_hdr, types::I32);
        let sp1 = b.append_block_param(scalar_hdr, types::I32);
        let vec_prep = b.create_block();
        let blks = alloc_unrolled_reduction_blocks(b, plan.uses_iv_lanes);

        let i0_non_neg = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, i0, 0);
        let limit_gt_i0 = b.ins().icmp(IntCC::SignedGreaterThan, limit_val, i0);
        let rem = b.ins().isub(limit_val, i0);
        let enough = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, rem, I32X4_LANES);
        let c1 = b.ins().band(i0_non_neg, limit_gt_i0);
        let can_vec = b.ins().band(c1, enough);
        let init_pair = pack_pair(i0, acc0);
        b.ins().brif(can_vec, vec_prep, &[], scalar_hdr, &init_pair);

        b.switch_to_block(vec_prep);
        let (hoisted_slots, hoisted_splats) =
            hoist_reduction_slots_and_splats(b, func, &plan, vals, ptr_ty);
        let vec_iters = b.ins().band_imm_u(rem, !(I32X4_LANES - 1));
        super::emit_simd_precharge_fuel(b, loop_fuel_var, vec_iters, scalar_hdr, &init_pair);
        let vec_limit = b.ins().iadd(i0, vec_iters);
        let unroll2_iters = b.ins().band_imm_u(rem, !(I32X4_LANES * 2 - 1));
        let unroll2_limit = b.ins().iadd(i0, unroll2_iters);
        let zero_i32 = b.ins().iconst(types::I32, 0);
        let zero_v = b.ins().splat(types::I32X4, zero_i32);
        let has_i26 = !plan.i26_f64_muls.is_empty();
        let bias_v = has_i26.then(|| {
            let s = b.ins().iconst(types::I32, 1 << 26);
            b.ins().splat(types::I32X4, s)
        });
        let iv_steps = plan.uses_iv_lanes.then(|| {
            let s4_i = b.ins().iconst(types::I32, I32X4_LANES);
            let s4 = b.ins().splat(types::I32X4, s4_i);
            (s4, b.ins().iadd(s4, s4))
        });
        emit_reduction_entry_dispatch(b, &blks, (i0, unroll2_iters, zero_v), plan.uses_iv_lanes);

        emit_unrolled_reduction_body(
            b,
            func,
            &plan,
            vals,
            (&hoisted_slots, &hoisted_splats),
            (ptr_ty, unroll2_limit, vec_limit, bias_v, iv_steps),
            &blks,
        )?;

        b.switch_to_block(blks.simd_done);
        if has_i26 {
            emit_post_loop_i26_check(
                b,
                blks.done_bad,
                loop_fuel_var,
                vec_iters,
                scalar_hdr,
                &init_pair,
            );
        }
        let reduced_acc = emit_horizontal_i32x4_sum(b, acc0, blks.done_acc);
        let mut exit_args = build_reduction_exit_args(b, &plan, vals, limit_val, reduced_acc)?;
        let exit_clif = cl_blocks[plan.exit_block.0 as usize];
        wire_reduction_exit_rebinds(
            b,
            &plan,
            block_id,
            exit_clif,
            (reduced_acc, limit_val),
            outer_jam,
            &mut exit_args,
        );
        let has_tail = b.ins().icmp(IntCC::SignedLessThan, vec_limit, limit_val);
        b.ins().brif(
            has_tail,
            scalar_hdr,
            &pack_pair(vec_limit, reduced_acc),
            exit_clif,
            &exit_args,
        );

        let (s_iv, s_acc) = if plan.iv_param_idx == 0 { (sp0, sp1) } else { (sp1, sp0) };
        b.switch_to_block(scalar_hdr);
        vals.insert(plan.iv_id.0, s_iv);
        vals.insert(plan.acc_id.0, s_acc);
        Some(scalar_hdr)
    }
}

fn wire_reduction_exit_rebinds(
    b: &mut FunctionBuilder,
    plan: &SumReductionPlan,
    block_id: BlockId,
    exit_clif: ClifBlock,
    (reduced_acc, limit_val): (Value, Value),
    outer_jam: &mut super::OuterJamLoweringState,
    exit_args: &mut Vec<BlockArg>,
) {
    if plan.rebind_next_acc {
        let p = b.append_block_param(exit_clif, types::I32);
        outer_jam
            .latch_exit_extra_args
            .entry((block_id, plan.exit_block))
            .or_default()
            .push(plan.next_acc_id);
        outer_jam.exit_val_rebinds.entry(plan.exit_block).or_default().push((plan.next_acc_id, p));
        exit_args.push(BlockArg::Value(reduced_acc));
    }
    if plan.rebind_next_iv {
        let p = b.append_block_param(exit_clif, types::I32);
        outer_jam
            .latch_exit_extra_args
            .entry((block_id, plan.exit_block))
            .or_default()
            .push(plan.next_iv_id);
        outer_jam.exit_val_rebinds.entry(plan.exit_block).or_default().push((plan.next_iv_id, p));
        exit_args.push(BlockArg::Value(limit_val));
    }
}

fn emit_horizontal_i32x4_sum(b: &mut FunctionBuilder, acc0: Value, vec_acc: Value) -> Value {
    let l0 = b.ins().extractlane(vec_acc, 0);
    let l1 = b.ins().extractlane(vec_acc, 1);
    let l2 = b.ins().extractlane(vec_acc, 2);
    let l3 = b.ins().extractlane(vec_acc, 3);
    let s01 = b.ins().iadd(l0, l1);
    let s23 = b.ins().iadd(l2, l3);
    let lane_sum = b.ins().iadd(s01, s23);
    b.ins().iadd(acc0, lane_sum)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jit::ir::{PushableOp, ShapeId};

    fn build_sum_reduction_ir(use_ovf_add: bool, mark_ovf_proven: bool) -> (IrFunction, BlockId) {
        let mut f = IrFunction::new();
        let entry = f.entry();
        let hdr = f.add_block();
        let exit = f.add_block();

        let len = f.push_const_i32(entry, 64);
        let arr = f.push_alloc(entry, len, ShapeId(crate::value::TypedArrayKind::Int32.shape_id()));
        let z0 = f.push_const_i32(entry, 0);
        let a0 = f.push_const_i32(entry, 0);
        f.set_terminator(entry, Terminator::Jump { target: hdr, args: vec![z0, a0] });

        let iv = f.add_block_param(hdr, IrType::I32);
        let acc = f.add_block_param(hdr, IrType::I32);
        let elem = f.build_checked_load_raw(
            hdr,
            arr,
            iv,
            len,
            IrType::I32,
            crate::value::TypedArrayKind::Int32,
        );
        let tok = f.mint_inbounds_from_proof(arr, iv, len);
        f.mark_bounds_proven(elem, tok);
        f.mark_shape_proven_iv(elem);
        f.mark_receiver_non_null_proven(elem);

        let add_op = if use_ovf_add { PushableOp::AddI32Ovf } else { PushableOp::AddI32 };
        let next_acc = f.push_binary(hdr, add_op, acc, elem, IrType::I32);
        if mark_ovf_proven {
            let no_ovf = f.mint_no_overflow(next_acc);
            f.mark_overflow_proven(next_acc, no_ovf);
        }
        let one = f.push_const_i32(hdr, 1);
        let next_iv = f.push_binary(hdr, PushableOp::AddI32, iv, one, IrType::I32);
        let cont = f.push_binary(hdr, PushableOp::CmpLtI32, next_iv, len, IrType::Bool);
        f.set_terminator(
            hdr,
            Terminator::Brif {
                cond: cont,
                then_block: hdr,
                then_args: vec![next_iv, next_acc],
                else_block: exit,
                else_args: vec![next_acc],
            },
        );

        let res = f.add_block_param(exit, IrType::I32);
        f.set_terminator(exit, Terminator::Return { value: Some(res) });
        (f, hdr)
    }

    #[test]
    fn i32x4_sum_reduction_accepts_wrapping_and_proven_ovf_rejects_unproven_ovf() {
        let mut preds = FxHashMap::default();
        preds.insert(BlockId(1), 2usize);

        let want_vec = !crate::jit::slh::is_enabled();
        let (f_wrap, hdr_wrap) = build_sum_reduction_ir(false, false);
        assert_eq!(
            analyze_i32x4_sum_reduction(&f_wrap, hdr_wrap, &preds, |_, _| None).is_some(),
            want_vec,
            "wrapping AddI32 sum reduction eligibility must match !slh::is_enabled()"
        );

        let (f_proven, hdr_proven) = build_sum_reduction_ir(true, true);
        assert_eq!(
            analyze_i32x4_sum_reduction(&f_proven, hdr_proven, &preds, |_, _| None).is_some(),
            want_vec,
            "overflow-proven AddI32Ovf sum reduction eligibility must match !slh::is_enabled()"
        );

        let (f_unproven, hdr_unproven) = build_sum_reduction_ir(true, false);
        assert!(
            analyze_i32x4_sum_reduction(&f_unproven, hdr_unproven, &preds, |_, _| None).is_none(),
            "unproven AddI32Ovf sum reduction MUST fail closed to preserve overflow bailout semantics"
        );
    }

    #[test]
    fn i32x4_sum_reduction_matches_real_lowered_js_loops() {
        let cases = [
            "var a = new Int32Array(128); for (var i = 0; i < 128; i++) a[i] = i; var acc = 0; for (var i = 0; i < 128; i++) acc = (acc + a[i]) | 0; acc",
            "var a = new Int32Array(128); var b = new Int32Array(128); for (var i = 0; i < 128; i++) { a[i] = i; b[i] = i + 1; } var acc = 0; for (var i = 0; i < 128; i++) acc = (acc + Math.imul(a[i], b[i])) | 0; acc",
            "var a = new Int32Array(128); for (var i = 0; i < 128; i++) a[i] = i; var acc = 0; for (var i = 0; i < 128; i++) acc = (acc + (a[i] ^ 99)) | 0; acc",
        ];
        for src in cases {
            let mut lowered = crate::jit::ir_lower::lower_script_i32(src).expect("lower");
            crate::jit::opt::optimize_function(&mut lowered.func);
            let cache = crate::jit::proof_cache::ProofCache::new();
            crate::jit::verifier::discharge_all_obligations(&mut lowered.func, &cache);
            let mut preds: FxHashMap<BlockId, usize> = FxHashMap::default();
            for b in lowered.func.blocks() {
                match &b.term {
                    Terminator::Jump { target, .. } => *preds.entry(*target).or_insert(0) += 1,
                    Terminator::Brif { then_block, else_block, .. } => {
                        *preds.entry(*then_block).or_insert(0) += 1;
                        *preds.entry(*else_block).or_insert(0) += 1;
                    }
                    _ => {}
                }
            }
            let matched = (0..lowered.func.blocks().len()).any(|bi| {
                analyze_i32x4_sum_reduction(&lowered.func, BlockId(bi as u32), &preds, |_, _| None)
                    .is_some()
            });
            assert_eq!(
                matched,
                !crate::jit::slh::is_enabled(),
                "expected real JS sum reduction match to equal !slh::is_enabled():\n{src}"
            );
        }
    }
}
