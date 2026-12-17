//! 4-wide guarded positive-hit lookup reduction acceleration (`simd_opt::memo_sum`).
//!
//! Accelerates rotated stride-1 `i32` lookup-and-accumulate loops with a cold zero-sentinel miss
//! arm (such as memoized DP / Fibonacci table sweeps and sparse non-zero array reductions):
//! ```text
//! for (k = k0; k < limit; k += 1) {
//!     let v = arr[k];          // non-null, shape-proven, bounds-proven, homogeneous I32
//!     if (v != 0) {            // or `v > 0`
//!         acc = add_i32_ovf(acc, v);
//!     } else {
//!         cold_miss(k, arr);
//!     }
//! }
//! ```
//! Processes 4 consecutive slots per iteration: checks `all_lanes(v[0..4] > 0)` in SIMD (falling
//! back cleanly to `scalar_hdr` on any `0` cold miss or negative value so exact miss side effects
//! and intermediate underflow checks run unmodified), widens all 4 positive hits to `i64`, adds
//! `(v0 + v1) + (v2 + v3)` into `sext(acc)`, and validates `sum64 <= i32::MAX` with a single
//! overflow check (exact because `v0..v3 >= 1` implies strictly increasing partial sums).

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    types, Block as ClifBlock, BlockArg, InstBuilder, MemFlagsData, Type, Value,
};
use cranelift_frontend::FunctionBuilder;
use rustc_hash::{FxHashMap, FxHashSet};

use super::SimdLoopOptimizer;
use crate::jit::ir::{
    BlockId, ConstValue, IrFunction, IrType, OpCode, ShapeId, Terminator, ValueId,
};
use crate::value::{JitValue, ObjHeader};

const QUAD_LANES: i64 = 4;
const PACKED_I32_STRIDE: u8 = 4;
const BOXED_SLOT_STRIDE: i64 = ObjHeader::SLOT_STRIDE as i64;
const BOXED_PAYLOAD_OFF: i32 = JitValue::PAYLOAD_OFFSET as i32;

#[derive(Clone, Copy, PartialEq, Eq)]
enum ArrayLayout {
    RawI32,
    PackedStackI32,
    BoxedHomogI32,
}

impl ArrayLayout {
    #[inline]
    const fn elem_shift(self) -> i64 {
        match self {
            Self::RawI32 | Self::PackedStackI32 => 2,
            Self::BoxedHomogI32 => 4,
        }
    }

    #[inline]
    const fn quad_bytes(self) -> i64 {
        match self {
            Self::RawI32 | Self::PackedStackI32 => 16,
            Self::BoxedHomogI32 => 4 * BOXED_SLOT_STRIDE,
        }
    }
}

struct GuardedSumPlan {
    layout: ArrayLayout,
    checked_add: bool,
    iv_param_idx: usize,
    iv_id: ValueId,
    acc_id: ValueId,
    arr_id: ValueId,
    limit_id: ValueId,
    exit_block: BlockId,
    exit_args: Vec<Option<ValueId>>,
}

fn classify_infallible_i32_load(
    func: &IrFunction,
    inst: ValueId,
    iv_id: ValueId,
    packed_stride_fn: fn(&IrFunction, ValueId) -> Option<u8>,
) -> Option<(ValueId, ArrayLayout)> {
    let n = func.node(inst)?;
    if n.ty != IrType::I32
        || n.operands().len() != 2
        || n.operands()[1] != iv_id
        || !func.is_bounds_proven(inst)
        || !func.is_shape_proven(inst)
    {
        return None;
    }
    let base = n.operands()[0];
    if !func.is_non_null_proven(inst) && !func.is_value_non_null_proven(base) {
        return None;
    }
    match n.op {
        OpCode::LoadRaw
            if func.load_raw_kind(inst) == Some(crate::value::TypedArrayKind::Int32) =>
        {
            Some((base, ArrayLayout::RawI32))
        }
        OpCode::Load => {
            let origin = func.resolve_origin_alloc(base).unwrap_or(base);
            if packed_stride_fn(func, origin) == Some(PACKED_I32_STRIDE) {
                Some((base, ArrayLayout::PackedStackI32))
            } else if func.is_type_proven(inst)
                && func.alloc_shape_id(origin) == Some(ShapeId::ARRAY)
            {
                Some((base, ArrayLayout::BoxedHomogI32))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn is_add_i32_pair(
    func: &IrFunction,
    inst: ValueId,
    x: ValueId,
    y: ValueId,
    require_ovf_ok: bool,
) -> bool {
    let Some(n) = func.node(inst) else { return false };
    let op_ok = n.op == OpCode::AddI32
        || (n.op == OpCode::AddI32Ovf && (!require_ovf_ok || func.is_overflow_proven(inst)));
    if !op_ok || n.operands().len() != 2 {
        return false;
    }
    let (a, b) = (n.operands()[0], n.operands()[1]);
    (a == x && b == y) || (a == y && b == x)
}

fn match_hit_latch(
    func: &IrFunction,
    header_id: BlockId,
    hit_id: BlockId,
    (iv_param_idx, iv_id, acc_id, load_id): (usize, ValueId, ValueId, ValueId),
) -> Option<(bool, ValueId, BlockId, Vec<Option<ValueId>>)> {
    let hb = func.block(hit_id);
    if !hb.params.is_empty() {
        return None;
    }
    let Terminator::Brif { cond, then_block, then_args, else_block, else_args } = &hb.term else {
        return None;
    };
    if *then_block != header_id || *else_block == header_id || then_args.len() != 2 {
        return None;
    }
    let next_iv = then_args[iv_param_idx];
    let next_acc = then_args[1 - iv_param_idx];
    let next_n = func.node(next_iv)?;
    let step_ok = (next_n.op == OpCode::AddI32
        || (next_n.op == OpCode::AddI32Ovf && func.is_overflow_proven(next_iv)))
        && next_n.operands().len() == 2
        && ((next_n.operands()[0] == iv_id
            && func.const_value(next_n.operands()[1]) == Some(ConstValue::I32(1)))
            || (next_n.operands()[1] == iv_id
                && func.const_value(next_n.operands()[0]) == Some(ConstValue::I32(1))));
    if !step_ok || !is_add_i32_pair(func, next_acc, acc_id, load_id, false) {
        return None;
    }
    let cn = func.node(*cond)?;
    if cn.op != OpCode::CmpLtI32 || cn.operands().len() != 2 || cn.operands()[0] != next_iv {
        return None;
    }
    let limit_id = cn.operands()[1];
    for &inst in hb.insts() {
        if inst != next_iv
            && inst != next_acc
            && inst != *cond
            && func.node(inst).is_none_or(|n| n.op != OpCode::ConstI32)
        {
            return None;
        }
    }
    let mut exit_map = Vec::with_capacity(else_args.len());
    for &ea in else_args {
        if ea == next_acc {
            exit_map.push(None);
        } else if ea != iv_id && ea != acc_id && ea != load_id && ea != next_iv && ea != *cond {
            exit_map.push(Some(ea));
        } else {
            return None;
        }
    }
    let checked_add = func.node(next_acc)?.op == OpCode::AddI32Ovf;
    Some((checked_add, limit_id, *else_block, exit_map))
}

fn block_uses_any_value(
    func: &IrFunction,
    blk: &crate::jit::ir::Block,
    values: &FxHashSet<ValueId>,
) -> bool {
    blk.insts()
        .iter()
        .any(|&i| func.node(i).is_some_and(|n| n.operands().iter().any(|o| values.contains(o))))
        || match &blk.term {
            Terminator::Jump { args, .. } => args.iter().any(|a| values.contains(a)),
            Terminator::Brif { cond, then_args, else_args, .. } => {
                values.contains(cond)
                    || then_args.iter().any(|a| values.contains(a))
                    || else_args.iter().any(|a| values.contains(a))
            }
            Terminator::Return { value } => value.is_some_and(|v| values.contains(&v)),
            Terminator::EntryBail { .. } => false,
        }
}

/// Returns `true` if any block that can execute without being strictly dominated by
/// `scalar_hdr` after redirecting `simd_entry -> exit_block` references `local_vals`.
/// Checks ALL blocks outside `{header_id, hit_block}` that are either reachable from
/// `exit_block` without passing through `header_id` or not dominated by `miss_block`.
fn any_local_value_escapes_guarded_sum(
    func: &IrFunction,
    (header_id, hit_block, miss_block, exit_block): (BlockId, BlockId, BlockId, BlockId),
    local_vals: &FxHashSet<ValueId>,
) -> bool {
    let idom = crate::jit::opt::loops::compute_idom(func);
    let mut reachable_from_exit: FxHashSet<BlockId> = FxHashSet::default();
    let mut worklist = vec![exit_block];
    reachable_from_exit.insert(exit_block);
    while let Some(b_id) = worklist.pop() {
        let blk = func.block(b_id);
        match &blk.term {
            Terminator::Jump { target, .. } => {
                if *target != header_id && reachable_from_exit.insert(*target) {
                    worklist.push(*target);
                }
            }
            Terminator::Brif { then_block, else_block, .. } => {
                if *then_block != header_id && reachable_from_exit.insert(*then_block) {
                    worklist.push(*then_block);
                }
                if *else_block != header_id && reachable_from_exit.insert(*else_block) {
                    worklist.push(*else_block);
                }
            }
            Terminator::Return { .. } | Terminator::EntryBail { .. } => {}
        }
    }

    for (bi, blk) in func.blocks().iter().enumerate() {
        let b_id = BlockId(bi as u32);
        if b_id == header_id || b_id == hit_block {
            continue;
        }
        let dominated_by_miss = crate::jit::opt::loops::dominates(miss_block, b_id, &idom);
        if (reachable_from_exit.contains(&b_id) || !dominated_by_miss)
            && block_uses_any_value(func, blk, local_vals)
        {
            return true;
        }
    }
    false
}

fn analyze_guarded_sum_loop(
    func: &IrFunction,
    block_id: BlockId,
    ir_pred_counts: &FxHashMap<BlockId, usize>,
    packed_stride_fn: fn(&IrFunction, ValueId) -> Option<u8>,
) -> Option<GuardedSumPlan> {
    if crate::jit::slh::is_enabled()
        || block_id == func.entry()
        || ir_pred_counts.get(&block_id).copied().unwrap_or(0) < 2
    {
        return None;
    }
    let blk = func.block(block_id);
    if blk.params.len() != 2
        || func.value_type(blk.params[0]) != IrType::I32
        || func.value_type(blk.params[1]) != IrType::I32
    {
        return None;
    }
    let Terminator::Brif { cond, then_block, then_args, else_block, else_args } = &blk.term else {
        return None;
    };
    if !then_args.is_empty()
        || !else_args.is_empty()
        || *then_block == *else_block
        || ir_pred_counts.get(then_block).copied() != Some(1)
    {
        return None;
    }
    let cn = func.node(*cond)?;
    if !matches!(cn.op, OpCode::CmpNeI32 | OpCode::CmpGtI32) || cn.operands().len() != 2 {
        return None;
    }
    if func.const_value(cn.operands()[1]) != Some(ConstValue::I32(0)) {
        return None;
    }
    let load_id = cn.operands()[0];
    if blk.insts().iter().any(|&i| {
        i != load_id && i != *cond && func.node(i).is_none_or(|n| n.op != OpCode::ConstI32)
    }) {
        return None;
    }
    for iv_param_idx in [0usize, 1usize] {
        let iv_id = blk.params[iv_param_idx];
        let acc_id = blk.params[1 - iv_param_idx];
        let Some((arr_id, layout)) =
            classify_infallible_i32_load(func, load_id, iv_id, packed_stride_fn)
        else {
            continue;
        };
        let Some((checked_add, limit_id, exit_block, exit_args)) =
            match_hit_latch(func, block_id, *then_block, (iv_param_idx, iv_id, acc_id, load_id))
        else {
            continue;
        };
        let mut local_vals: FxHashSet<ValueId> =
            func.block(*then_block).insts().iter().copied().collect();
        local_vals.insert(iv_id);
        local_vals.insert(acc_id);
        local_vals.extend(blk.insts().iter().copied());
        if local_vals.contains(&limit_id) || local_vals.contains(&arr_id) {
            continue;
        }
        // Reject if any block outside the loop body/miss region (or reachable from `exit_block`
        // without re-entering `block_id`) directly references `local_vals`.
        if any_local_value_escapes_guarded_sum(
            func,
            (block_id, *then_block, *else_block, exit_block),
            &local_vals,
        ) {
            continue;
        }
        return Some(GuardedSumPlan {
            layout,
            checked_add,
            iv_param_idx,
            iv_id,
            acc_id,
            arr_id,
            limit_id,
            exit_block,
            exit_args,
        });
    }
    None
}

fn load_quad_and_check_positive(
    b: &mut FunctionBuilder,
    layout: ArrayLayout,
    ptr: Value,
) -> (Value, Value) {
    match layout {
        ArrayLayout::RawI32 | ArrayLayout::PackedStackI32 => {
            let vq = b.ins().load(types::I32X4, MemFlagsData::new(), ptr, 0);
            let z = b.ins().iconst(types::I32, 0);
            let zv = b.ins().splat(types::I32X4, z);
            let gt = b.ins().icmp(IntCC::SignedGreaterThan, vq, zv);
            let all_pos = b.ins().vall_true(gt);
            let l0 = b.ins().extractlane(vq, 0);
            let l1 = b.ins().extractlane(vq, 1);
            let l2 = b.ins().extractlane(vq, 2);
            let l3 = b.ins().extractlane(vq, 3);
            let v0 = b.ins().uextend(types::I64, l0);
            let v1 = b.ins().uextend(types::I64, l1);
            let v2 = b.ins().uextend(types::I64, l2);
            let v3 = b.ins().uextend(types::I64, l3);
            let s01 = b.ins().iadd(v0, v1);
            let s23 = b.ins().iadd(v2, v3);
            (all_pos, b.ins().iadd(s01, s23))
        }
        ArrayLayout::BoxedHomogI32 => {
            let stride = BOXED_SLOT_STRIDE as i32;
            let v0 = b.ins().load(types::I32, MemFlagsData::new(), ptr, BOXED_PAYLOAD_OFF);
            let v1 = b.ins().load(types::I32, MemFlagsData::new(), ptr, stride + BOXED_PAYLOAD_OFF);
            let v2 =
                b.ins().load(types::I32, MemFlagsData::new(), ptr, 2 * stride + BOXED_PAYLOAD_OFF);
            let v3 =
                b.ins().load(types::I32, MemFlagsData::new(), ptr, 3 * stride + BOXED_PAYLOAD_OFF);
            let p0 = b.ins().icmp_imm_s(IntCC::SignedGreaterThan, v0, 0);
            let p1 = b.ins().icmp_imm_s(IntCC::SignedGreaterThan, v1, 0);
            let p2 = b.ins().icmp_imm_s(IntCC::SignedGreaterThan, v2, 0);
            let p3 = b.ins().icmp_imm_s(IntCC::SignedGreaterThan, v3, 0);
            let p01 = b.ins().band(p0, p1);
            let p23 = b.ins().band(p2, p3);
            let all_pos = b.ins().band(p01, p23);
            let e0 = b.ins().uextend(types::I64, v0);
            let e1 = b.ins().uextend(types::I64, v1);
            let e2 = b.ins().uextend(types::I64, v2);
            let e3 = b.ins().uextend(types::I64, v3);
            let s01 = b.ins().iadd(e0, e1);
            let s23 = b.ins().iadd(e2, e3);
            (all_pos, b.ins().iadd(s01, s23))
        }
    }
}

fn load_partial_and_check_positive(
    b: &mut FunctionBuilder,
    layout: ArrayLayout,
    ptr: Value,
    count: usize,
) -> (Value, Value) {
    let (stride, payload_off) = match layout {
        ArrayLayout::RawI32 | ArrayLayout::PackedStackI32 => (4i32, 0i32),
        ArrayLayout::BoxedHomogI32 => (BOXED_SLOT_STRIDE as i32, BOXED_PAYLOAD_OFF),
    };
    let mut all_pos: Option<Value> = None;
    let mut sum64: Option<Value> = None;
    for lane in 0..count {
        let disp = (lane as i32) * stride + payload_off;
        let v = b.ins().load(types::I32, MemFlagsData::new(), ptr, disp);
        let p = b.ins().icmp_imm_s(IntCC::SignedGreaterThan, v, 0);
        all_pos = Some(match all_pos {
            None => p,
            Some(prev) => b.ins().band(prev, p),
        });
        let e = b.ins().uextend(types::I64, v);
        sum64 = Some(match sum64 {
            None => e,
            Some(prev) => b.ins().iadd(prev, e),
        });
    }
    (all_pos.expect("count >= 1"), sum64.expect("count >= 1"))
}

fn emit_short_const_batch(
    b: &mut FunctionBuilder,
    (layout, checked_add): (ArrayLayout, bool),
    (ptr, k_val, acc_val): (Value, Value, Value),
    count: usize,
    (scalar_hdr, bail_clif, exit_clif): (ClifBlock, ClifBlock, ClifBlock),
    pack_pair: &dyn Fn(Value, Value) -> [BlockArg; 2],
    inv_exits: &[Option<Value>],
) {
    let add_b = b.create_block();
    let done_b = b.create_block();
    let (all_pos, batch_sum) = load_partial_and_check_positive(b, layout, ptr, count);
    b.ins().brif(all_pos, add_b, &[], scalar_hdr, &pack_pair(k_val, acc_val));

    b.switch_to_block(add_b);
    let acc64 = b.ins().sextend(types::I64, acc_val);
    let sum64 = b.ins().iadd(acc64, batch_sum);
    if checked_add {
        let ovf = b.ins().icmp_imm_s(IntCC::SignedGreaterThan, sum64, i64::from(i32::MAX));
        b.ins().brif(ovf, bail_clif, &[], done_b, &[]);
        b.switch_to_block(done_b);
    }
    let final_acc = b.ins().ireduce(types::I32, sum64);
    let exit_args = build_sum_exit_args(b, inv_exits, final_acc);
    b.ins().jump(exit_clif, &exit_args);
}

fn build_sum_exit_args(
    b: &mut FunctionBuilder,
    inv_exits: &[Option<Value>],
    final_acc: Value,
) -> Vec<BlockArg> {
    inv_exits
        .iter()
        .map(|opt| {
            let v = match *opt {
                None => final_acc,
                Some(raw) if b.func.dfg.value_type(raw) == types::I8 => {
                    b.ins().uextend(types::I32, raw)
                }
                Some(raw) => raw,
            };
            BlockArg::Value(v)
        })
        .collect()
}

fn is_self_iv_plus_one(func: &IrFunction, val: ValueId, iv_id: ValueId) -> bool {
    let Some(n) = func.node(val) else { return false };
    if !matches!(n.op, OpCode::AddI32 | OpCode::AddI32Ovf) || n.operands().len() != 2 {
        return false;
    }
    let (a, b) = (n.operands()[0], n.operands()[1]);
    (a == iv_id && func.const_value(b) == Some(ConstValue::I32(1)))
        || (b == iv_id && func.const_value(a) == Some(ConstValue::I32(1)))
}

fn infer_const_entry_k0(
    func: &IrFunction,
    block_id: BlockId,
    iv_param_idx: usize,
    iv_id: ValueId,
) -> Option<i32> {
    let mut init_c = None;
    for (bi, blk) in func.blocks().iter().enumerate() {
        let pred = BlockId(bi as u32);
        if pred == block_id {
            continue;
        }
        let mut edge_list: Vec<&[ValueId]> = Vec::new();
        match &blk.term {
            Terminator::Jump { target, args } if *target == block_id => {
                edge_list.push(args.as_slice());
            }
            Terminator::Brif { then_block, then_args, else_block, else_args, .. } => {
                if *then_block == block_id {
                    edge_list.push(then_args.as_slice());
                }
                if *else_block == block_id {
                    edge_list.push(else_args.as_slice());
                }
            }
            _ => {}
        }
        for args in edge_list {
            let arg = *args.get(iv_param_idx)?;
            if is_self_iv_plus_one(func, arg, iv_id) {
                continue;
            }
            let ConstValue::I32(c) = func.const_value(arg)? else {
                return None;
            };
            if c < 0 || init_c.is_some_and(|prev| prev != c) {
                return None;
            }
            init_c = Some(c);
        }
    }
    init_c
}

impl SimdLoopOptimizer {
    /// Emits a 4-element positive-hit fast-path loop for guarded memo/sparse `i32` lookup sums,
    /// falling back to `scalar_hdr` on any zero miss, negative slot, or `< 4` tail remainder.
    pub(crate) fn try_emit_guarded_sum_prologue(
        b: &mut FunctionBuilder,
        (func, block_id, ir_pred_counts): (&IrFunction, BlockId, &FxHashMap<BlockId, usize>),
        vals: &mut FxHashMap<u32, Value>,
        (cl_blocks, ptr_ty, loop_fuel_var): (
            &[ClifBlock],
            Type,
            Option<cranelift_frontend::Variable>,
        ),
        bail_block: &mut Option<ClifBlock>,
        packed_stride_fn: fn(&IrFunction, ValueId) -> Option<u8>,
        header_overrides: &mut FxHashMap<BlockId, ClifBlock>,
    ) -> Option<ClifBlock> {
        let plan = analyze_guarded_sum_loop(func, block_id, ir_pred_counts, packed_stride_fn)?;
        let k0 = *vals.get(&plan.iv_id.0)?;
        let acc0 = *vals.get(&plan.acc_id.0)?;
        let arr_obj = *vals.get(&plan.arr_id.0)?;
        let limit_val = *vals.get(&plan.limit_id.0)?;
        let mut inv_exits = Vec::with_capacity(plan.exit_args.len());
        for slot in &plan.exit_args {
            inv_exits.push(match slot {
                Some(id) => Some(*vals.get(&id.0)?),
                None => None,
            });
        }
        let pack_pair = |iv_v: Value, acc_v: Value| -> [BlockArg; 2] {
            if plan.iv_param_idx == 0 {
                [BlockArg::Value(iv_v), BlockArg::Value(acc_v)]
            } else {
                [BlockArg::Value(acc_v), BlockArg::Value(iv_v)]
            }
        };

        let const_tail = match (
            infer_const_entry_k0(func, block_id, plan.iv_param_idx, plan.iv_id),
            func.const_value(plan.limit_id),
        ) {
            (Some(c_k0), Some(ConstValue::I32(c_lim))) if c_lim > c_k0 => {
                Some((c_lim - c_k0) as usize)
            }
            _ => None,
        };
        let bail_clif = *bail_block.get_or_insert_with(|| b.create_block());
        let exit_clif = cl_blocks[plan.exit_block.0 as usize];

        let scalar_hdr = b.create_block();
        let sp0 = b.append_block_param(scalar_hdr, types::I32);
        let sp1 = b.append_block_param(scalar_hdr, types::I32);
        if let Some(exact_trips @ 2..=3) = const_tail {
            let slots_base = match plan.layout {
                ArrayLayout::RawI32 => b.ins().load(
                    ptr_ty,
                    MemFlagsData::trusted(),
                    arr_obj,
                    ObjHeader::SLOTS_OFFSET as i32,
                ),
                ArrayLayout::PackedStackI32 | ArrayLayout::BoxedHomogI32 => {
                    b.ins().iadd_imm_s(arr_obj, core::mem::size_of::<ObjHeader>() as i64)
                }
            };
            let k0_u64 = b.ins().uextend(ptr_ty, k0);
            let k0_off = b.ins().ishl_imm_u(k0_u64, plan.layout.elem_shift());
            let start_ptr = b.ins().iadd(slots_base, k0_off);
            emit_short_const_batch(
                b,
                (plan.layout, plan.checked_add),
                (start_ptr, k0, acc0),
                exact_trips,
                (scalar_hdr, bail_clif, exit_clif),
                &pack_pair,
                &inv_exits,
            );
            header_overrides.insert(block_id, scalar_hdr);
            let (s_iv, s_acc) = if plan.iv_param_idx == 0 { (sp0, sp1) } else { (sp1, sp0) };
            b.switch_to_block(scalar_hdr);
            vals.insert(plan.iv_id.0, s_iv);
            vals.insert(plan.acc_id.0, s_acc);
            return Some(scalar_hdr);
        }

        emit_quad_sum_loop(
            b,
            &plan,
            (arr_obj, k0, acc0, limit_val),
            (const_tail.map(|t| t & 3), loop_fuel_var),
            (scalar_hdr, bail_clif, exit_clif, ptr_ty),
            &pack_pair,
            &inv_exits,
        );

        header_overrides.insert(block_id, scalar_hdr);
        let (s_iv, s_acc) = if plan.iv_param_idx == 0 { (sp0, sp1) } else { (sp1, sp0) };
        b.switch_to_block(scalar_hdr);
        vals.insert(plan.iv_id.0, s_iv);
        vals.insert(plan.acc_id.0, s_acc);
        Some(scalar_hdr)
    }
}

fn emit_quad_sum_loop(
    b: &mut FunctionBuilder,
    plan: &GuardedSumPlan,
    (arr_obj, k0, acc0, limit_val): (Value, Value, Value, Value),
    (const_rem, loop_fuel_var): (Option<usize>, Option<cranelift_frontend::Variable>),
    (scalar_hdr, bail_clif, exit_clif, ptr_ty): (ClifBlock, ClifBlock, ClifBlock, Type),
    pack_pair: &dyn Fn(Value, Value) -> [BlockArg; 2],
    inv_exits: &[Option<Value>],
) {
    let fast_prep = b.create_block();
    let fast_hdr = b.create_block();
    let cur_ptr = b.append_block_param(fast_hdr, ptr_ty);
    let cur_k = b.append_block_param(fast_hdr, types::I32);
    let cur_acc = b.append_block_param(fast_hdr, types::I32);
    let fast_add = b.create_block();
    let fast_step = b.create_block();
    let fast_done = b.create_block();

    let k0_ok = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, k0, 0);
    let gt = b.ins().icmp(IntCC::SignedGreaterThan, limit_val, k0);
    let rem = b.ins().isub(limit_val, k0);
    let enough = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, rem, QUAD_LANES);
    let ok1 = b.ins().band(k0_ok, gt);
    let can_fast = b.ins().band(ok1, enough);
    b.ins().brif(can_fast, fast_prep, &[], scalar_hdr, &pack_pair(k0, acc0));

    b.switch_to_block(fast_prep);
    let slots_base = match plan.layout {
        ArrayLayout::RawI32 => {
            b.ins().load(ptr_ty, MemFlagsData::trusted(), arr_obj, ObjHeader::SLOTS_OFFSET as i32)
        }
        ArrayLayout::PackedStackI32 | ArrayLayout::BoxedHomogI32 => {
            b.ins().iadd_imm_s(arr_obj, core::mem::size_of::<ObjHeader>() as i64)
        }
    };
    let k0_u64 = b.ins().uextend(ptr_ty, k0);
    let k0_off = b.ins().ishl_imm_u(k0_u64, plan.layout.elem_shift());
    let start_ptr = b.ins().iadd(slots_base, k0_off);
    let fast_iters = b.ins().band_imm_u(rem, !(QUAD_LANES - 1));
    super::emit_simd_precharge_fuel(b, loop_fuel_var, fast_iters, scalar_hdr, &pack_pair(k0, acc0));
    let fast_limit = b.ins().iadd(k0, fast_iters);
    b.ins()
        .jump(fast_hdr, &[BlockArg::Value(start_ptr), BlockArg::Value(k0), BlockArg::Value(acc0)]);

    b.switch_to_block(fast_hdr);
    let (all_pos, quad_sum) = load_quad_and_check_positive(b, plan.layout, cur_ptr);
    b.ins().brif(all_pos, fast_add, &[], scalar_hdr, &pack_pair(cur_k, cur_acc));

    b.switch_to_block(fast_add);
    let acc64 = b.ins().sextend(types::I64, cur_acc);
    let sum64 = b.ins().iadd(acc64, quad_sum);
    if plan.checked_add {
        let ovf = b.ins().icmp_imm_s(IntCC::SignedGreaterThan, sum64, i64::from(i32::MAX));
        b.ins().brif(ovf, bail_clif, &[], fast_step, &[]);
        b.switch_to_block(fast_step);
    }
    let next_acc = b.ins().ireduce(types::I32, sum64);
    let next_k = b.ins().iadd_imm_s(cur_k, QUAD_LANES);
    let next_ptr = b.ins().iadd_imm_s(cur_ptr, plan.layout.quad_bytes());
    let more = b.ins().icmp(IntCC::SignedLessThan, next_k, fast_limit);
    b.ins().brif(
        more,
        fast_hdr,
        &[BlockArg::Value(next_ptr), BlockArg::Value(next_k), BlockArg::Value(next_acc)],
        fast_done,
        &[],
    );

    b.switch_to_block(fast_done);
    if let Some(tail_c @ 1..=3) = const_rem {
        emit_short_const_batch(
            b,
            (plan.layout, plan.checked_add),
            (next_ptr, fast_limit, next_acc),
            tail_c,
            (scalar_hdr, bail_clif, exit_clif),
            pack_pair,
            inv_exits,
        );
    } else {
        let exit_args = build_sum_exit_args(b, inv_exits, next_acc);
        let has_tail = b.ins().icmp(IntCC::SignedLessThan, fast_limit, limit_val);
        b.ins().brif(has_tail, scalar_hdr, &pack_pair(fast_limit, next_acc), exit_clif, &exit_args);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jit::ir::PushableOp;

    fn build_guarded_sum_ir(use_iv_in_downstream_block: bool) -> (IrFunction, BlockId) {
        let mut f = IrFunction::new();
        let entry = f.entry();
        let hdr = f.add_block();
        let hit = f.add_block();
        let miss = f.add_block();
        let exit = f.add_block();
        let after_exit = f.add_block();

        let len = f.push_const_i32(entry, 16);
        let arr = f.push_alloc(entry, len, ShapeId(crate::value::TypedArrayKind::Int32.shape_id()));
        let z0 = f.push_const_i32(entry, 0);
        let a0 = f.push_const_i32(entry, 0);
        f.set_terminator(entry, Terminator::Jump { target: hdr, args: vec![z0, a0] });

        let iv = f.add_block_param(hdr, IrType::I32);
        let acc = f.add_block_param(hdr, IrType::I32);
        let load = f.build_checked_load_raw(
            hdr,
            arr,
            iv,
            len,
            IrType::I32,
            crate::value::TypedArrayKind::Int32,
        );
        let tok = f.mint_inbounds_from_proof(arr, iv, len);
        f.mark_bounds_proven(load, tok);
        f.mark_shape_proven_iv(load);
        f.mark_receiver_non_null_proven(load);
        let zero = f.push_const_i32(hdr, 0);
        let is_hit = f.push_binary(hdr, PushableOp::CmpNeI32, load, zero, IrType::Bool);
        f.set_terminator(
            hdr,
            Terminator::Brif {
                cond: is_hit,
                then_block: hit,
                then_args: vec![],
                else_block: miss,
                else_args: vec![],
            },
        );

        let one = f.push_const_i32(hit, 1);
        let next_iv = f.push_binary(hit, PushableOp::AddI32, iv, one, IrType::I32);
        let next_acc = f.push_binary(hit, PushableOp::AddI32, acc, load, IrType::I32);
        let cont = f.push_binary(hit, PushableOp::CmpLtI32, next_iv, len, IrType::Bool);
        f.set_terminator(
            hit,
            Terminator::Brif {
                cond: cont,
                then_block: hdr,
                then_args: vec![next_iv, next_acc],
                else_block: exit,
                else_args: vec![next_acc],
            },
        );

        let miss_next_iv = f.push_binary(miss, PushableOp::AddI32, iv, one, IrType::I32);
        f.set_terminator(miss, Terminator::Jump { target: hdr, args: vec![miss_next_iv, acc] });

        let exit_acc = f.add_block_param(exit, IrType::I32);
        f.set_terminator(exit, Terminator::Jump { target: after_exit, args: vec![exit_acc] });

        let final_acc = f.add_block_param(after_exit, IrType::I32);
        let ret_val = if use_iv_in_downstream_block {
            f.push_binary(after_exit, PushableOp::AddI32, final_acc, iv, IrType::I32)
        } else {
            final_acc
        };
        f.set_terminator(after_exit, Terminator::Return { value: Some(ret_val) });
        (f, hdr)
    }

    #[test]
    fn guarded_sum_rejects_local_value_escaped_downstream_of_exit() {
        let mut preds = FxHashMap::default();
        preds.insert(BlockId(1), 3usize);
        preds.insert(BlockId(2), 1usize);

        let (f_clean, hdr_clean) = build_guarded_sum_ir(false);
        assert_eq!(
            analyze_guarded_sum_loop(&f_clean, hdr_clean, &preds, |_, _| None).is_some(),
            !crate::jit::slh::is_enabled(),
            "clean guarded sum loop eligibility must match !slh::is_enabled()"
        );

        let (f_escaped, hdr_escaped) = build_guarded_sum_ir(true);
        assert!(
            analyze_guarded_sum_loop(&f_escaped, hdr_escaped, &preds, |_, _| None).is_none(),
            "guarded sum loop must reject when a block downstream of exit_block uses loop-local iv"
        );
    }
}
