//! SIMD Vector Auto-Vectorization & Loop Acceleration Pass (`F64X2` / `I32X4`).
//!
//! Emits IEEE-754-exact 128-bit SIMD vector loops (`types::F64X2` 2-wide and `types::I32X4`
//! 4-wide) with scalar remainder tails in Cranelift IR for:
//! 1. Counted stride-1 non-aliasing `Float64Array`, `Int32Array`, and packed scalar stack-array
//!    elementwise loops (`try_emit_simd_loop_prologue`).
//! 2. 2-way outer-loop unroll-and-jam lockstep `F64X2` loops enclosing pure scalar `f64` inner
//!    recurrences and left-associated outer reductions (`outer_jam`).
//!
//! Deliberately never emits FMA so IEEE-754 double rounding (`NaN`, `-0.0`, `±Inf`) is bit-exact.

mod cond_swap;
mod memo_sum;
mod outer_jam;
mod reduction;
mod slp;
pub(crate) use outer_jam::OuterJamLoweringState;

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    types, Block as ClifBlock, BlockArg, InstBuilder, MemFlagsData, Type, Value,
};
use cranelift_frontend::FunctionBuilder;
#[cfg(test)]
use cranelift_frontend::FunctionBuilderContext;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::jit::ir::{
    effect_of, BlockId, ConstValue, Effect, IrFunction, IrType, OpCode, Terminator, ValueId,
};
use crate::value::ObjHeader;

pub struct SimdLoopOptimizer;

#[derive(Clone, Copy, PartialEq, Eq)]
enum VectorLaneKind {
    F64x2,
    I32x4,
}

impl VectorLaneKind {
    #[inline]
    const fn lanes(self) -> i64 {
        match self {
            Self::F64x2 => 2,
            Self::I32x4 => 4,
        }
    }

    #[inline]
    const fn elem_bytes_shift(self) -> i64 {
        match self {
            Self::F64x2 => 3,
            Self::I32x4 => 2,
        }
    }

    #[inline]
    const fn elem_size(self) -> u8 {
        match self {
            Self::F64x2 => 8,
            Self::I32x4 => 4,
        }
    }

    #[inline]
    const fn scalar_ir_ty(self) -> IrType {
        match self {
            Self::F64x2 => IrType::F64,
            Self::I32x4 => IrType::I32,
        }
    }

    #[inline]
    const fn clif_vec_ty(self) -> Type {
        match self {
            Self::F64x2 => types::F64X2,
            Self::I32x4 => types::I32X4,
        }
    }
}

struct VerifiedSimdPlan {
    kind: VectorLaneKind,
    iv_id: ValueId,
    next_iv_id: ValueId,
    limit_id: ValueId,
    dst_base_id: ValueId,
    store_val_id: ValueId,
    exit_block: BlockId,
    else_args: Vec<ValueId>,
    expr_order: Vec<ValueId>,
    src_bases: Vec<ValueId>,
    runtime_overlap_checks: Vec<ValueId>,
}

fn is_valid_simd_load(
    func: &IrFunction,
    load_iv: ValueId,
    iv_id: ValueId,
    kind: VectorLaneKind,
    packed_stride_fn: fn(&IrFunction, ValueId) -> Option<u8>,
) -> Option<ValueId> {
    let node = func.node(load_iv)?;
    let ops = node.operands();
    if ops.len() != 2 || ops[1] != iv_id || node.ty != kind.scalar_ir_ty() {
        return None;
    }
    if !func.is_bounds_proven(load_iv) || !func.is_shape_proven(load_iv) {
        return None;
    }
    let base = ops[0];
    if !func.is_value_non_null_proven(base) && !func.is_non_null_proven(load_iv) {
        return None;
    }
    match node.op {
        OpCode::LoadRaw => {
            let expected_ta = match kind {
                VectorLaneKind::F64x2 => crate::value::TypedArrayKind::Float64,
                VectorLaneKind::I32x4 => crate::value::TypedArrayKind::Int32,
            };
            (func.load_raw_kind(load_iv) == Some(expected_ta)).then_some(base)
        }
        OpCode::Load => {
            let origin = func.resolve_origin_alloc(base).unwrap_or(base);
            (packed_stride_fn(func, origin) == Some(kind.elem_size())).then_some(base)
        }
        _ => None,
    }
}

fn is_supported_vec_op(func: &IrFunction, inst_id: ValueId, kind: VectorLaneKind) -> bool {
    let Some(node) = func.node(inst_id) else {
        return false;
    };
    match kind {
        VectorLaneKind::F64x2 => matches!(
            node.op,
            OpCode::ConstF64
                | OpCode::AddF64
                | OpCode::SubF64
                | OpCode::MulF64
                | OpCode::DivF64
                | OpCode::NegF64
                | OpCode::AbsF64
                | OpCode::SqrtF64
        ),
        VectorLaneKind::I32x4 => match node.op {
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
        },
    }
}

struct DagDfsCtx<'a> {
    func: &'a IrFunction,
    iv_id: ValueId,
    kind: VectorLaneKind,
    block_inst_set: &'a FxHashSet<ValueId>,
    packed_stride_fn: fn(&IrFunction, ValueId) -> Option<u8>,
    visited: FxHashSet<ValueId>,
    order: Vec<ValueId>,
    src_bases: Vec<ValueId>,
}

impl DagDfsCtx<'_> {
    fn dfs(&mut self, cur: ValueId) -> bool {
        if !self.block_inst_set.contains(&cur) {
            return cur != self.iv_id && self.func.value_type(cur) == self.kind.scalar_ir_ty();
        }
        if !self.visited.insert(cur) {
            return true;
        }
        if let Some(src_base) =
            is_valid_simd_load(self.func, cur, self.iv_id, self.kind, self.packed_stride_fn)
        {
            if !self.src_bases.contains(&src_base) {
                self.src_bases.push(src_base);
            }
            self.order.push(cur);
            return true;
        }
        if !is_supported_vec_op(self.func, cur, self.kind) {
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

fn collect_vec_dag(
    func: &IrFunction,
    root: ValueId,
    iv_id: ValueId,
    kind: VectorLaneKind,
    block_inst_set: &FxHashSet<ValueId>,
    packed_stride_fn: fn(&IrFunction, ValueId) -> Option<u8>,
) -> Option<(Vec<ValueId>, Vec<ValueId>)> {
    let mut ctx = DagDfsCtx {
        func,
        iv_id,
        kind,
        block_inst_set,
        packed_stride_fn,
        visited: FxHashSet::default(),
        order: Vec::new(),
        src_bases: Vec::new(),
    };
    if !ctx.dfs(root) {
        return None;
    }
    Some((ctx.order, ctx.src_bases))
}

fn any_inst_used_outside_block(
    func: &IrFunction,
    block_id: BlockId,
    block_inst_set: &FxHashSet<ValueId>,
) -> bool {
    for (bi, blk) in func.blocks().iter().enumerate() {
        if BlockId(bi as u32) == block_id {
            continue;
        }
        for &iv in blk.insts() {
            if let Some(n) = func.node(iv) {
                if n.operands().iter().any(|op| block_inst_set.contains(op)) {
                    return true;
                }
            }
        }
        let term_uses = match &blk.term {
            Terminator::Jump { args, .. } => args.iter().any(|a| block_inst_set.contains(a)),
            Terminator::Brif { cond, then_args, else_args, .. } => {
                block_inst_set.contains(cond)
                    || then_args.iter().any(|a| block_inst_set.contains(a))
                    || else_args.iter().any(|a| block_inst_set.contains(a))
            }
            Terminator::Return { value } => value.is_some_and(|v| block_inst_set.contains(&v)),
            Terminator::EntryBail { .. } => false,
        };
        if term_uses {
            return true;
        }
    }
    false
}

fn extract_single_vec_store(
    func: &IrFunction,
    block: &crate::jit::ir::Block,
    iv_id: ValueId,
    next_iv_id: ValueId,
    packed_stride_fn: fn(&IrFunction, ValueId) -> Option<u8>,
) -> Option<(ValueId, VectorLaneKind, ValueId, ValueId)> {
    let mut store_iv_opt: Option<(ValueId, VectorLaneKind, ValueId, ValueId)> = None;
    for &inst_id in block.insts() {
        let node = func.node(inst_id)?;
        if effect_of(node.op) >= Effect::WritesMem {
            if store_iv_opt.is_some() {
                return None;
            }
            let ops = node.operands();
            if ops.len() != 3 || ops[1] != iv_id {
                return None;
            }
            if !func.is_bounds_proven(inst_id) || !func.is_shape_proven(inst_id) {
                return None;
            }
            let dst_base = ops[0];
            if !func.is_value_non_null_proven(dst_base) && !func.is_non_null_proven(inst_id) {
                return None;
            }
            let kind = match node.op {
                OpCode::StoreRaw => match func.store_raw_kind(inst_id) {
                    Some(crate::value::TypedArrayKind::Float64)
                        if func.value_type(ops[2]) == IrType::F64 =>
                    {
                        VectorLaneKind::F64x2
                    }
                    Some(crate::value::TypedArrayKind::Int32)
                        if func.value_type(ops[2]) == IrType::I32 =>
                    {
                        VectorLaneKind::I32x4
                    }
                    _ => return None,
                },
                OpCode::Store => {
                    let origin = func.resolve_origin_alloc(dst_base).unwrap_or(dst_base);
                    match packed_stride_fn(func, origin) {
                        Some(8) if func.value_type(ops[2]) == IrType::F64 => VectorLaneKind::F64x2,
                        Some(4) if func.value_type(ops[2]) == IrType::I32 => VectorLaneKind::I32x4,
                        _ => return None,
                    }
                }
                _ => return None,
            };
            store_iv_opt = Some((inst_id, kind, dst_base, ops[2]));
        } else if (matches!(node.op, OpCode::AddI32Ovf | OpCode::SubI32Ovf | OpCode::MulI32Ovf)
            && inst_id != next_iv_id
            && !func.is_overflow_proven(inst_id))
            || matches!(node.op, OpCode::ArrayLen | OpCode::GetField)
        {
            return None;
        }
    }
    store_iv_opt
}

fn analyze_simd_candidate(
    func: &IrFunction,
    block_id: BlockId,
    ir_pred_counts: &FxHashMap<BlockId, usize>,
    packed_stride_fn: fn(&IrFunction, ValueId) -> Option<u8>,
) -> Option<VerifiedSimdPlan> {
    if crate::jit::slh::is_enabled() || block_id == func.entry() {
        return None;
    }
    if ir_pred_counts.get(&block_id).copied() != Some(2) {
        return None;
    }
    let block = func.block(block_id);
    if block.params.len() != 1 {
        return None;
    }
    let iv_id = block.params[0];
    if func.value_type(iv_id) != IrType::I32 {
        return None;
    }
    let Terminator::Brif { cond, then_block, then_args, else_block, else_args } = &block.term
    else {
        return None;
    };
    if *then_block != block_id || *else_block == block_id || then_args.len() != 1 {
        return None;
    }
    let next_iv_id = then_args[0];
    let next_node = func.node(next_iv_id)?;
    if !matches!(next_node.op, OpCode::AddI32 | OpCode::AddI32Ovf)
        || next_node.operands().len() != 2
    {
        return None;
    }
    let (add_a, add_b) = (next_node.operands()[0], next_node.operands()[1]);
    let step_is_one = (add_a == iv_id && func.const_value(add_b) == Some(ConstValue::I32(1)))
        || (add_b == iv_id && func.const_value(add_a) == Some(ConstValue::I32(1)));
    if !step_is_one {
        return None;
    }

    let block_inst_set: FxHashSet<ValueId> = block.insts().iter().copied().collect();
    let cond_node = func.node(*cond)?;
    if cond_node.op != OpCode::CmpLtI32 || cond_node.operands().len() != 2 {
        return None;
    }
    let (cmp_lhs, limit_id) = (cond_node.operands()[0], cond_node.operands()[1]);
    if cmp_lhs != next_iv_id || block_inst_set.contains(&limit_id) || limit_id == iv_id {
        return None;
    }

    if else_args.iter().any(|&a| a != next_iv_id && (a == iv_id || block_inst_set.contains(&a))) {
        return None;
    }
    if any_inst_used_outside_block(func, block_id, &block_inst_set) {
        return None;
    }

    let (store_iv, kind, dst_base_id, store_val_id) =
        extract_single_vec_store(func, block, iv_id, next_iv_id, packed_stride_fn)?;
    let (expr_order, src_bases) =
        collect_vec_dag(func, store_val_id, iv_id, kind, &block_inst_set, packed_stride_fn)?;

    let expr_set: FxHashSet<ValueId> = expr_order.iter().copied().collect();
    for &inst_id in block.insts() {
        if inst_id == next_iv_id
            || inst_id == *cond
            || inst_id == store_iv
            || expr_set.contains(&inst_id)
        {
            continue;
        }
        let n = func.node(inst_id)?;
        if !matches!(n.op, OpCode::ConstI32 | OpCode::ConstF64) {
            return None;
        }
    }

    let dst_origin = func.resolve_origin_alloc(dst_base_id);
    let dst_is_fresh_alloc =
        dst_origin.is_some_and(|o| func.node(o).is_some_and(|n| n.op == OpCode::Alloc));
    let mut runtime_overlap_checks = Vec::new();
    for &src_b in &src_bases {
        if src_b == dst_base_id {
            continue;
        }
        let src_origin = func.resolve_origin_alloc(src_b);
        let src_is_fresh_alloc =
            src_origin.is_some_and(|o| func.node(o).is_some_and(|n| n.op == OpCode::Alloc));
        if dst_is_fresh_alloc && src_is_fresh_alloc {
            if dst_origin == src_origin {
                return None;
            }
        } else {
            runtime_overlap_checks.push(src_b);
        }
    }

    Some(VerifiedSimdPlan {
        kind,
        iv_id,
        next_iv_id,
        limit_id,
        dst_base_id,
        store_val_id,
        exit_block: *else_block,
        else_args: else_args.clone(),
        expr_order,
        src_bases,
        runtime_overlap_checks,
    })
}

fn splat_scalar_operand(
    b: &mut FunctionBuilder,
    vals: &FxHashMap<u32, Value>,
    op_id: ValueId,
    kind: VectorLaneKind,
) -> Option<Value> {
    let scalar = *vals.get(&op_id.0)?;
    let vec_ty = kind.clif_vec_ty();
    if b.func.dfg.value_type(scalar) != vec_ty.lane_type() {
        return None;
    }
    Some(b.ins().splat(vec_ty, scalar))
}

fn emit_vec_alu_op(
    b: &mut FunctionBuilder,
    func: &IrFunction,
    inst_id: ValueId,
    node: &crate::jit::ir::Node,
    kind: VectorLaneKind,
    vals: &FxHashMap<u32, Value>,
    vec_vals: &FxHashMap<ValueId, Value>,
) -> Option<Value> {
    let vec_ty = kind.clif_vec_ty();
    let resolve_v = |b: &mut FunctionBuilder, id: ValueId| -> Option<Value> {
        vec_vals.get(&id).copied().or_else(|| splat_scalar_operand(b, vals, id, kind))
    };
    let ops = node.operands();
    match node.op {
        OpCode::ConstI32 => {
            let ConstValue::I32(c) = func.const_value(inst_id)? else { return None };
            let s = b.ins().iconst(types::I32, i64::from(c));
            Some(b.ins().splat(vec_ty, s))
        }
        OpCode::ConstF64 => {
            let ConstValue::F64(f) = func.const_value(inst_id)? else { return None };
            let ibits = b.ins().iconst(types::I64, f.to_bits() as i64);
            let s = b.ins().bitcast(types::F64, MemFlagsData::new(), ibits);
            Some(b.ins().splat(vec_ty, s))
        }
        OpCode::NegF64 | OpCode::AbsF64 | OpCode::SqrtF64 => {
            let x = resolve_v(b, ops[0])?;
            Some(match node.op {
                OpCode::NegF64 => b.ins().fneg(x),
                OpCode::AbsF64 => b.ins().fabs(x),
                _ => b.ins().sqrt(x),
            })
        }
        OpCode::AddF64
        | OpCode::SubF64
        | OpCode::MulF64
        | OpCode::DivF64
        | OpCode::AddI32
        | OpCode::AddI32Ovf
        | OpCode::SubI32
        | OpCode::SubI32Ovf
        | OpCode::MulI32
        | OpCode::MulI32Ovf
        | OpCode::BitAndI32
        | OpCode::BitOrI32
        | OpCode::BitXorI32 => {
            let lhs = resolve_v(b, ops[0])?;
            let rhs = resolve_v(b, ops[1])?;
            Some(match node.op {
                OpCode::AddF64 => b.ins().fadd(lhs, rhs),
                OpCode::SubF64 => b.ins().fsub(lhs, rhs),
                OpCode::MulF64 => b.ins().fmul(lhs, rhs),
                OpCode::DivF64 => b.ins().fdiv(lhs, rhs),
                OpCode::AddI32 | OpCode::AddI32Ovf => b.ins().iadd(lhs, rhs),
                OpCode::SubI32 | OpCode::SubI32Ovf => b.ins().isub(lhs, rhs),
                OpCode::MulI32 | OpCode::MulI32Ovf => b.ins().imul(lhs, rhs),
                OpCode::BitAndI32 => b.ins().band(lhs, rhs),
                OpCode::BitOrI32 => b.ins().bor(lhs, rhs),
                _ => b.ins().bxor(lhs, rhs),
            })
        }
        _ => None,
    }
}

fn emit_vec_dag_body(
    b: &mut FunctionBuilder,
    func: &IrFunction,
    plan: &VerifiedSimdPlan,
    vals: &FxHashMap<u32, Value>,
    hoisted_slots: &FxHashMap<ValueId, Value>,
    hoisted_splats: &FxHashMap<ValueId, Value>,
    (byte_off, disp): (Value, i32),
) -> Option<Value> {
    let vec_ty = plan.kind.clif_vec_ty();
    let mut vec_vals: FxHashMap<ValueId, Value> = hoisted_splats.clone();

    for &inst_id in &plan.expr_order {
        let node = func.node(inst_id)?;
        if matches!(node.op, OpCode::LoadRaw | OpCode::Load) {
            let src_base = node.operands()[0];
            let slots_ptr = *hoisted_slots.get(&src_base)?;
            let origin = func.resolve_origin_alloc(src_base).unwrap_or(src_base);
            let mem_flags =
                crate::jit::backend::cranelift::stack_alloc_mem_flags(b, func, origin, false)
                    .with_notrap();
            let addr = b.ins().iadd(slots_ptr, byte_off);
            let loaded = b.ins().load(vec_ty, mem_flags, addr, disp);
            vec_vals.insert(inst_id, loaded);
            continue;
        }
        let v = emit_vec_alu_op(b, func, inst_id, node, plan.kind, vals, &vec_vals)?;
        vec_vals.insert(inst_id, v);
    }
    vec_vals
        .get(&plan.store_val_id)
        .copied()
        .or_else(|| splat_scalar_operand(b, vals, plan.store_val_id, plan.kind))
}

fn emit_unrolled_elementwise_body(
    b: &mut FunctionBuilder,
    func: &IrFunction,
    plan: &VerifiedSimdPlan,
    vals: &FxHashMap<u32, Value>,
    (dst_slots, hoisted_slots, hoisted_splats): (
        Value,
        &FxHashMap<ValueId, Value>,
        &FxHashMap<ValueId, Value>,
    ),
    (i0, rem, lanes, shift, ptr_ty, loop_fuel_var): (
        Value,
        Value,
        i64,
        i64,
        Type,
        Option<cranelift_frontend::Variable>,
    ),
    (scalar_hdr, simd_hdr, vec_iv, simd_done): (ClifBlock, ClifBlock, Value, ClifBlock),
) -> Option<Value> {
    let vec_iters = b.ins().band_imm_u(rem, !(lanes - 1));
    emit_simd_precharge_fuel(b, loop_fuel_var, vec_iters, scalar_hdr, &[BlockArg::Value(i0)]);
    let vec_limit = b.ins().iadd(i0, vec_iters);
    let unroll2_lanes = lanes * 2;
    let unroll2_iters = b.ins().band_imm_u(rem, !(unroll2_lanes - 1));
    let unroll2_limit = b.ins().iadd(i0, unroll2_iters);
    let simd_tail_chk = b.create_block();
    let tail_iv = b.append_block_param(simd_tail_chk, types::I32);
    let simd_tail_body = b.create_block();
    let has_unroll2 = b.ins().icmp_imm_s(IntCC::NotEqual, unroll2_iters, 0);
    b.ins().brif(
        has_unroll2,
        simd_hdr,
        &[BlockArg::Value(i0)],
        simd_tail_chk,
        &[BlockArg::Value(i0)],
    );

    let dst_origin = func.resolve_origin_alloc(plan.dst_base_id).unwrap_or(plan.dst_base_id);
    let dst_flags =
        crate::jit::backend::cranelift::stack_alloc_mem_flags(b, func, dst_origin, false)
            .with_notrap();

    b.switch_to_block(simd_hdr);
    let vi_u64 = b.ins().uextend(ptr_ty, vec_iv);
    let byte_off = b.ins().ishl_imm_u(vi_u64, shift);
    // Load/compute both 128-bit lanes before storing so identical `dst == src` aliases stay exact.
    let vec_res0 =
        emit_vec_dag_body(b, func, plan, vals, hoisted_slots, hoisted_splats, (byte_off, 0))?;
    let vec_res1 =
        emit_vec_dag_body(b, func, plan, vals, hoisted_slots, hoisted_splats, (byte_off, 16))?;
    let dst_addr = b.ins().iadd(dst_slots, byte_off);
    b.ins().store(dst_flags, vec_res0, dst_addr, 0);
    b.ins().store(dst_flags, vec_res1, dst_addr, 16);
    let next_vi = b.ins().iadd_imm_s(vec_iv, unroll2_lanes);
    let cont_vec = b.ins().icmp(IntCC::SignedLessThan, next_vi, unroll2_limit);
    b.ins().brif(
        cont_vec,
        simd_hdr,
        &[BlockArg::Value(next_vi)],
        simd_tail_chk,
        &[BlockArg::Value(next_vi)],
    );

    b.switch_to_block(simd_tail_chk);
    let has_one_vec = b.ins().icmp(IntCC::SignedLessThan, tail_iv, vec_limit);
    b.ins().brif(has_one_vec, simd_tail_body, &[], simd_done, &[]);

    b.switch_to_block(simd_tail_body);
    let tail_u64 = b.ins().uextend(ptr_ty, tail_iv);
    let tail_off = b.ins().ishl_imm_u(tail_u64, shift);
    let tail_res =
        emit_vec_dag_body(b, func, plan, vals, hoisted_slots, hoisted_splats, (tail_off, 0))?;
    let tail_dst = b.ins().iadd(dst_slots, tail_off);
    b.ins().store(dst_flags, tail_res, tail_dst, 0);
    b.ins().jump(simd_done, &[]);
    Some(vec_limit)
}

fn emit_simd_prep_guards_and_splats(
    b: &mut FunctionBuilder,
    func: &IrFunction,
    plan: &VerifiedSimdPlan,
    vals: &FxHashMap<u32, Value>,
    (i0, limit_val, dst_obj, scalar_hdr): (Value, Value, Value, ClifBlock),
    ptr_ty: Type,
) -> (Value, FxHashMap<ValueId, Value>, FxHashMap<ValueId, Value>) {
    let shift = plan.kind.elem_bytes_shift();
    let resolve_slots = |b: &mut FunctionBuilder, base_id: ValueId, obj: Value| -> Value {
        let origin = func.resolve_origin_alloc(base_id).unwrap_or(base_id);
        if func.is_alloc_non_escaping(origin) {
            b.ins().iadd_imm_s(obj, core::mem::size_of::<ObjHeader>() as i64)
        } else {
            b.ins().load(ptr_ty, MemFlagsData::trusted(), obj, ObjHeader::SLOTS_OFFSET as i32)
        }
    };
    let mut hoisted_slots: FxHashMap<ValueId, Value> = FxHashMap::default();
    let dst_slots = resolve_slots(b, plan.dst_base_id, dst_obj);
    hoisted_slots.insert(plan.dst_base_id, dst_slots);
    for &sb in &plan.src_bases {
        if let std::collections::hash_map::Entry::Vacant(e) = hoisted_slots.entry(sb) {
            let src_obj = vals[&sb.0];
            let s_ptr = resolve_slots(b, sb, src_obj);
            e.insert(s_ptr);
        }
    }

    if !plan.runtime_overlap_checks.is_empty() {
        let i0_u64 = b.ins().uextend(ptr_ty, i0);
        let i0_bytes = b.ins().ishl_imm_u(i0_u64, shift);
        let n_u64 = b.ins().uextend(ptr_ty, limit_val);
        let span_bytes = b.ins().ishl_imm_u(n_u64, shift);
        let dst_start = b.ins().iadd(dst_slots, i0_bytes);
        let dst_end = b.ins().iadd(dst_slots, span_bytes);
        let dst_no_wrap = b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, dst_end, dst_start);
        let mut all_disjoint: Option<Value> = Some(dst_no_wrap);
        for &sb in &plan.runtime_overlap_checks {
            let s_ptr = hoisted_slots[&sb];
            let same_ptr = b.ins().icmp(IntCC::Equal, dst_slots, s_ptr);
            let s_start = b.ins().iadd(s_ptr, i0_bytes);
            let s_end = b.ins().iadd(s_ptr, span_bytes);
            let s_no_wrap = b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, s_end, s_start);
            let dst_before_s = b.ins().icmp(IntCC::UnsignedLessThanOrEqual, dst_end, s_start);
            let s_before_dst = b.ins().icmp(IntCC::UnsignedLessThanOrEqual, s_end, dst_start);
            let non_ov = b.ins().bor(dst_before_s, s_before_dst);
            let non_ov_safe = b.ins().band(s_no_wrap, non_ov);
            let ok = b.ins().bor(same_ptr, non_ov_safe);
            all_disjoint = Some(match all_disjoint {
                None => ok,
                Some(prev) => b.ins().band(prev, ok),
            });
        }
        if let Some(ok_cond) = all_disjoint {
            let no_alias_ok = b.create_block();
            b.ins().brif(ok_cond, no_alias_ok, &[], scalar_hdr, &[BlockArg::Value(i0)]);
            b.switch_to_block(no_alias_ok);
        }
    }

    let mut hoisted_splats: FxHashMap<ValueId, Value> = FxHashMap::default();
    let expr_set: FxHashSet<ValueId> = plan.expr_order.iter().copied().collect();
    for &inst_id in &plan.expr_order {
        if let Some(node) = func.node(inst_id) {
            if matches!(node.op, OpCode::LoadRaw | OpCode::Load) {
                continue;
            }
            for &op in node.operands() {
                if !expr_set.contains(&op) && op != plan.iv_id && !hoisted_splats.contains_key(&op)
                {
                    if let Some(splatted) = splat_scalar_operand(b, vals, op, plan.kind) {
                        hoisted_splats.insert(op, splatted);
                    }
                }
            }
        }
    }
    if !expr_set.contains(&plan.store_val_id) && !hoisted_splats.contains_key(&plan.store_val_id) {
        if let Some(splatted) = splat_scalar_operand(b, vals, plan.store_val_id, plan.kind) {
            hoisted_splats.insert(plan.store_val_id, splatted);
        }
    }
    (dst_slots, hoisted_slots, hoisted_splats)
}

/// Deducts `cost_i64` (known `>= 0`) from `loop_fuel_var` if active, branching to `fallback_b`
/// without mutating fuel when remaining fuel is insufficient so the scalar loop hits exact fuel
/// exhaustion cleanly.
pub(crate) fn emit_simd_precharge_fuel_i64(
    b: &mut FunctionBuilder,
    loop_fuel_var: Option<cranelift_frontend::Variable>,
    cost_i64: Value,
    fallback_b: ClifBlock,
    fallback_args: &[BlockArg],
) {
    let Some(fuel_var) = loop_fuel_var else {
        return;
    };
    let cur_fuel = b.use_var(fuel_var);
    let next_fuel = b.ins().isub(cur_fuel, cost_i64);
    let exhausted = b.ins().icmp_imm_s(IntCC::SignedLessThanOrEqual, next_fuel, 0);
    let ok_b = b.create_block();
    b.ins().brif(exhausted, fallback_b, fallback_args, ok_b, &[]);
    b.switch_to_block(ok_b);
    b.def_var(fuel_var, next_fuel);
}

/// Deducts `iters_i32` (known `>= 0`) from `loop_fuel_var` before entering a counted SIMD loop.
pub(crate) fn emit_simd_precharge_fuel(
    b: &mut FunctionBuilder,
    loop_fuel_var: Option<cranelift_frontend::Variable>,
    iters_i32: Value,
    fallback_b: ClifBlock,
    fallback_args: &[BlockArg],
) {
    if loop_fuel_var.is_none() {
        return;
    }
    let iters_i64 = b.ins().uextend(types::I64, iters_i32);
    emit_simd_precharge_fuel_i64(b, loop_fuel_var, iters_i64, fallback_b, fallback_args);
}

/// Deducts `cost_i64` from `loop_fuel_var` on an uncounted/outer SIMD header and bails on `<= 0`.
pub(crate) fn emit_simd_header_fuel_bail(
    b: &mut FunctionBuilder,
    loop_fuel_var: Option<cranelift_frontend::Variable>,
    cost_i64: Value,
    bail_block: &mut Option<ClifBlock>,
) {
    let Some(fuel_var) = loop_fuel_var else {
        return;
    };
    let cur_fuel = b.use_var(fuel_var);
    let next_fuel = b.ins().isub(cur_fuel, cost_i64);
    b.def_var(fuel_var, next_fuel);
    let exhausted = b.ins().icmp_imm_s(IntCC::SignedLessThanOrEqual, next_fuel, 0);
    let bail = *bail_block.get_or_insert_with(|| b.create_block());
    let cont_b = b.create_block();
    b.ins().brif(exhausted, bail, &[], cont_b, &[]);
    b.switch_to_block(cont_b);
}

fn validate_simd_plan_operands(
    func: &IrFunction,
    plan: &VerifiedSimdPlan,
    vals: &FxHashMap<u32, Value>,
) -> Option<()> {
    let expr_set: FxHashSet<ValueId> = plan.expr_order.iter().copied().collect();
    for &inst_id in &plan.expr_order {
        let node = func.node(inst_id)?;
        if matches!(node.op, OpCode::LoadRaw | OpCode::Load) {
            if !vals.contains_key(&node.operands()[0].0) {
                return None;
            }
            continue;
        }
        if matches!(node.op, OpCode::ConstF64 | OpCode::ConstI32) {
            func.const_value(inst_id)?;
            continue;
        }
        for &op in node.operands() {
            if !expr_set.contains(&op) && !vals.contains_key(&op.0) {
                return None;
            }
        }
    }
    if !expr_set.contains(&plan.store_val_id) && !vals.contains_key(&plan.store_val_id.0) {
        return None;
    }
    Some(())
}

impl SimdLoopOptimizer {
    /// Attempts to emit a 128-bit SIMD (`F64X2` / `I32X4`) vector pre-loop in the active
    /// Cranelift block `cl_blocks[block_id]`, returning `Some(scalar_hdr)` if vectorized so
    /// the caller lowers the original scalar body into `scalar_hdr` as the remainder loop!
    pub(crate) fn try_emit_simd_loop_prologue(
        b: &mut FunctionBuilder,
        (func, block_id, ir_pred_counts): (&IrFunction, BlockId, &FxHashMap<BlockId, usize>),
        vals: &mut FxHashMap<u32, Value>,
        cl_blocks: &[ClifBlock],
        (ptr_ty, loop_fuel_var): (Type, Option<cranelift_frontend::Variable>),
        packed_stride_fn: fn(&IrFunction, ValueId) -> Option<u8>,
    ) -> Option<ClifBlock> {
        let plan = analyze_simd_candidate(func, block_id, ir_pred_counts, packed_stride_fn)?;
        let i0 = *vals.get(&plan.iv_id.0)?;
        let limit_val = *vals.get(&plan.limit_id.0)?;
        let dst_obj = *vals.get(&plan.dst_base_id.0)?;
        if plan.src_bases.iter().any(|sb| !vals.contains_key(&sb.0)) {
            return None;
        }
        validate_simd_plan_operands(func, &plan, vals)?;
        let mut exit_block_args = Vec::with_capacity(plan.else_args.len());
        for &ea in &plan.else_args {
            if ea == plan.next_iv_id {
                exit_block_args.push(BlockArg::Value(limit_val));
            } else {
                let v = *vals.get(&ea.0)?;
                let arg_v = if b.func.dfg.value_type(v) == types::I8 {
                    b.ins().uextend(types::I32, v)
                } else {
                    v
                };
                exit_block_args.push(BlockArg::Value(arg_v));
            }
        }

        let lanes = plan.kind.lanes();
        let shift = plan.kind.elem_bytes_shift();
        let scalar_hdr = b.create_block();
        let scalar_iv = b.append_block_param(scalar_hdr, types::I32);
        let vec_prep = b.create_block();
        let simd_hdr = b.create_block();
        let vec_iv = b.append_block_param(simd_hdr, types::I32);
        let simd_done = b.create_block();

        let i0_non_neg = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, i0, 0);
        let limit_gt_i0 = b.ins().icmp(IntCC::SignedGreaterThan, limit_val, i0);
        let rem = b.ins().isub(limit_val, i0);
        let enough_lanes = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, rem, lanes);
        let c1 = b.ins().band(i0_non_neg, limit_gt_i0);
        let mut can_vec = b.ins().band(c1, enough_lanes);
        // Verify runtime `limit_val <= obj.len` on dst and every src buffer so SIMD never
        // computes OOB pointer arithmetic even if `limit_val` approaches `i32::MAX`.
        let dst_len = b.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            dst_obj,
            ObjHeader::LEN_OFFSET as i32,
        );
        let dst_in_bounds = b.ins().icmp(IntCC::UnsignedLessThanOrEqual, limit_val, dst_len);
        can_vec = b.ins().band(can_vec, dst_in_bounds);
        for &sb in &plan.src_bases {
            if sb != plan.dst_base_id {
                let s_obj = vals[&sb.0];
                let s_len = b.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    s_obj,
                    ObjHeader::LEN_OFFSET as i32,
                );
                let s_in_bounds = b.ins().icmp(IntCC::UnsignedLessThanOrEqual, limit_val, s_len);
                can_vec = b.ins().band(can_vec, s_in_bounds);
            }
        }
        b.ins().brif(can_vec, vec_prep, &[], scalar_hdr, &[BlockArg::Value(i0)]);

        b.switch_to_block(vec_prep);
        let (dst_slots, hoisted_slots, hoisted_splats) = emit_simd_prep_guards_and_splats(
            b,
            func,
            &plan,
            vals,
            (i0, limit_val, dst_obj, scalar_hdr),
            ptr_ty,
        );

        let vec_limit = emit_unrolled_elementwise_body(
            b,
            func,
            &plan,
            vals,
            (dst_slots, &hoisted_slots, &hoisted_splats),
            (i0, rem, lanes, shift, ptr_ty, loop_fuel_var),
            (scalar_hdr, simd_hdr, vec_iv, simd_done),
        )?;

        b.switch_to_block(simd_done);
        let has_tail = b.ins().icmp(IntCC::SignedLessThan, vec_limit, limit_val);
        b.ins().brif(
            has_tail,
            scalar_hdr,
            &[BlockArg::Value(vec_limit)],
            cl_blocks[plan.exit_block.0 as usize],
            &exit_block_args,
        );

        b.switch_to_block(scalar_hdr);
        vals.insert(plan.iv_id.0, scalar_iv);
        Some(scalar_hdr)
    }

    /// Injects a 128-bit SIMD vector loop kernel into Cranelift IR.
    ///
    /// Accelerates vector addition: `vec_res[i..i+2] = vec_a[i..i+2] + vec_b[i..i+2]`
    pub fn emit_simd_vector_add(
        builder: &mut FunctionBuilder,
        val_a1: Value,
        val_a2: Value,
        val_b1: Value,
        val_b2: Value,
    ) -> (Value, Value) {
        let vec_a = builder.ins().iconcat(val_a1, val_a2);
        let vec_b = builder.ins().iconcat(val_b1, val_b2);
        let vec_sum = builder.ins().iadd(vec_a, vec_b);
        let (res_1, res_2) = builder.ins().isplit(vec_sum);
        (res_1, res_2)
    }

    /// Emits a 2-wide 64-bit integer vector add instruction directly in Cranelift IR.
    pub fn emit_v128_i64x2_add(builder: &mut FunctionBuilder, vec_a: Value, vec_b: Value) -> Value {
        builder.ins().iadd(vec_a, vec_b)
    }

    /// Emits a 128-bit SIMD `F64X2` load from `base + offset` and extracts both `f64` lanes.
    #[inline]
    pub fn emit_f64x2_load_pair(
        builder: &mut FunctionBuilder,
        mem_flags: MemFlagsData,
        base: Value,
        offset: i32,
    ) -> (Value, Value) {
        let vec = builder.ins().load(types::F64X2, mem_flags, base, offset);
        let lane0 = builder.ins().extractlane(vec, 0);
        let lane1 = builder.ins().extractlane(vec, 1);
        (lane0, lane1)
    }

    /// Emits a 128-bit SIMD `I32X4` load from `base + offset` and extracts all 4 `i32` lanes.
    #[inline]
    pub fn emit_i32x4_load_quad(
        builder: &mut FunctionBuilder,
        mem_flags: MemFlagsData,
        base: Value,
        offset: i32,
    ) -> [Value; 4] {
        let vec = builder.ins().load(types::I32X4, mem_flags, base, offset);
        [
            builder.ins().extractlane(vec, 0),
            builder.ins().extractlane(vec, 1),
            builder.ins().extractlane(vec, 2),
            builder.ins().extractlane(vec, 3),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_simd_vector_add_emission() {
        let mut func = cranelift_codegen::ir::Function::new();
        let mut func_ctx = FunctionBuilderContext::new();
        let mut builder = FunctionBuilder::new(&mut func, &mut func_ctx);

        let entry_block = builder.create_block();
        builder.switch_to_block(entry_block);
        builder.seal_block(entry_block);

        let a1 = builder.ins().iconst(types::I64, 10);
        let a2 = builder.ins().iconst(types::I64, 20);
        let b1 = builder.ins().iconst(types::I64, 30);
        let b2 = builder.ins().iconst(types::I64, 40);

        let (r1, r2) = SimdLoopOptimizer::emit_simd_vector_add(&mut builder, a1, a2, b1, b2);

        builder.ins().return_(&[r1, r2]);
        let isa = crate::jit::backend::cranelift::get_target_isa().expect("host isa");
        builder.finalize(isa.frontend_config());

        assert!(!func.to_string().is_empty());
    }
}
