//! 4-wide `I32X4` Hillis-Steele prefix-extrema acceleration for conditional-swap loops.
//!
//! Transforms rotated stride-1 `i32` conditional-swap loops of the general form:
//! ```text
//! for (j = j0; j < limit; j += 1) {
//!     if (cmp(acc, arr[j])) { swap(acc, arr[j]); }
//! }
//! ```
//! (over packed scalar `i32` stack arrays or `Int32Array` buffers, for any signed ordering
//! comparator `<`, `<=`, `>`, `>=` in either operand order) into a bit-exact 4-wide `I32X4`
//! loop using distributive `(smin, smax)` / `(smax, smin)` exclusive prefix scans:
//! - For `acc` tracking `min` and `arr[j]` receiving `max`:
//!   `p = smin(splat(acc), [i32::MAX, b0, min(b0, b1), min(b0, b1, b2)])`,
//!   `arr'[j..j+4] = smax(p, b)`, `acc' = min(acc, min(b0, b1, b2, b3))`.
//! - Dual identity with `(smax, smin, i32::MIN)` when `acc` tracks `max`.
//!
//! Exact across all `2^32` signed 32-bit integers including `i32::MIN`, `i32::MAX`, and ties,
//! reducing the loop-carried dependency on `acc` to 1 SIMD instruction per 4 elements.

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::immediates::V128Imm;
use cranelift_codegen::ir::{
    types, Block as ClifBlock, BlockArg, InstBuilder, MemFlagsData, Type, Value,
};
use cranelift_frontend::FunctionBuilder;
use rustc_hash::{FxHashMap, FxHashSet};

use super::SimdLoopOptimizer;
use crate::jit::ir::{
    effect_of, BlockId, ConstValue, Effect, IrFunction, IrType, OpCode, Terminator, ValueId,
};
use crate::value::ObjHeader;

const I32X4_LANES: i64 = 4;
const I32_BYTE_SHIFT: i64 = 2;
const I32_ELEM_BYTES: u8 = 4;
const I32X4_VEC_BYTES: i64 = 16;
const EXPECTED_HEADER_PREDS: usize = 3;

const fn i32x4_shuffle_bytes(lanes: [u8; 4]) -> [u8; 16] {
    [
        lanes[0] * 4,
        lanes[0] * 4 + 1,
        lanes[0] * 4 + 2,
        lanes[0] * 4 + 3,
        lanes[1] * 4,
        lanes[1] * 4 + 1,
        lanes[1] * 4 + 2,
        lanes[1] * 4 + 3,
        lanes[2] * 4,
        lanes[2] * 4 + 1,
        lanes[2] * 4 + 2,
        lanes[2] * 4 + 3,
        lanes[3] * 4,
        lanes[3] * 4 + 1,
        lanes[3] * 4 + 2,
        lanes[3] * 4 + 3,
    ]
}

const SHUF_SWAP_PAIRS: [u8; 16] = i32x4_shuffle_bytes([2, 3, 0, 1]);
const SHUF_SWAP_ADJ: [u8; 16] = i32x4_shuffle_bytes([1, 0, 3, 2]);
const SHUF_SHIFT_IN_ID: [u8; 16] = i32x4_shuffle_bytes([0, 4, 5, 6]);
const SHUF_SHIFT_IN_ID2: [u8; 16] = i32x4_shuffle_bytes([0, 0, 4, 5]);
const SHUF_SCAN_STEP2: [u8; 16] = i32x4_shuffle_bytes([0, 0, 0, 1]);
const SHUF_SORT_L1_MERGE: [u8; 16] = i32x4_shuffle_bytes([0, 1, 6, 7]);
const SHUF_SORT_L2_MERGE: [u8; 16] = i32x4_shuffle_bytes([0, 5, 2, 7]);
const SHUF_SORT_L3_PERM: [u8; 16] = i32x4_shuffle_bytes([0, 2, 1, 3]);
const SHUF_SORT_L3_MERGE: [u8; 16] = i32x4_shuffle_bytes([0, 1, 6, 3]);

#[derive(Clone, Copy, PartialEq, Eq)]
enum ExtremaMode {
    AccMinStoreMax,
    AccMaxStoreMin,
}

impl ExtremaMode {
    #[inline]
    const fn identity_i32(self) -> i64 {
        match self {
            Self::AccMinStoreMax => i32::MAX as i64,
            Self::AccMaxStoreMin => i32::MIN as i64,
        }
    }

    #[inline]
    fn acc_op(self, b: &mut FunctionBuilder, x: Value, y: Value) -> Value {
        match self {
            Self::AccMinStoreMax => b.ins().smin(x, y),
            Self::AccMaxStoreMin => b.ins().smax(x, y),
        }
    }

    #[inline]
    fn store_op(self, b: &mut FunctionBuilder, x: Value, y: Value) -> Value {
        match self {
            Self::AccMinStoreMax => b.ins().smax(x, y),
            Self::AccMaxStoreMin => b.ins().smin(x, y),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ExitArgSpec {
    FinalAcc,
    FinalLimit,
    Invariant(ValueId),
}

struct CondSwapSimdPlan {
    mode: ExtremaMode,
    iv_param_idx: usize,
    iv_id: ValueId,
    acc_id: ValueId,
    arr_id: ValueId,
    is_raw: bool,
    limit_id: ValueId,
    exit_block: BlockId,
    exit_args: Vec<ExitArgSpec>,
}

struct VerifiedLatchArm {
    has_swap_store: bool,
    next_iv_id: ValueId,
    limit_id: ValueId,
    back_acc_id: ValueId,
    exit_block: BlockId,
    exit_args: Vec<ValueId>,
}

fn classify_extrema_mode(
    cmp_op: OpCode,
    ops: &[ValueId],
    acc_id: ValueId,
    load_id: ValueId,
    swap_in_then: bool,
) -> Option<ExtremaMode> {
    if ops.len() != 2 {
        return None;
    }
    let then_means_acc_gt_load = if ops[0] == acc_id && ops[1] == load_id {
        match cmp_op {
            OpCode::CmpGtI32 | OpCode::CmpGeI32 => true,
            OpCode::CmpLtI32 | OpCode::CmpLeI32 => false,
            _ => return None,
        }
    } else if ops[0] == load_id && ops[1] == acc_id {
        match cmp_op {
            OpCode::CmpLtI32 | OpCode::CmpLeI32 => true,
            OpCode::CmpGtI32 | OpCode::CmpGeI32 => false,
            _ => return None,
        }
    } else {
        return None;
    };
    let swap_when_acc_gt_load = then_means_acc_gt_load == swap_in_then;
    Some(if swap_when_acc_gt_load {
        ExtremaMode::AccMinStoreMax
    } else {
        ExtremaMode::AccMaxStoreMin
    })
}

fn is_step_plus_one(func: &IrFunction, inst_id: ValueId, iv_id: ValueId) -> bool {
    let Some(node) = func.node(inst_id) else { return false };
    let ok_op = node.op == OpCode::AddI32
        || (node.op == OpCode::AddI32Ovf && func.is_overflow_proven(inst_id));
    if !ok_op || node.operands().len() != 2 {
        return false;
    }
    let (a, b) = (node.operands()[0], node.operands()[1]);
    (a == iv_id && func.const_value(b) == Some(ConstValue::I32(1)))
        || (b == iv_id && func.const_value(a) == Some(ConstValue::I32(1)))
}

fn inspect_latch_arm(
    func: &IrFunction,
    header_id: BlockId,
    arm_id: BlockId,
    (iv_param_idx, iv_id, acc_id): (usize, ValueId, ValueId),
    (arr_id, is_raw): (ValueId, bool),
) -> Option<VerifiedLatchArm> {
    let arm = func.block(arm_id);
    if !arm.params.is_empty() {
        return None;
    }
    let Terminator::Brif { cond, then_block, then_args, else_block, else_args } = &arm.term else {
        return None;
    };
    if *then_block != header_id || *else_block == header_id || then_args.len() != 2 {
        return None;
    }
    let acc_param_idx = 1 - iv_param_idx;
    let next_iv_id = then_args[iv_param_idx];
    if !is_step_plus_one(func, next_iv_id, iv_id) {
        return None;
    }
    let cond_node = func.node(*cond)?;
    if cond_node.op != OpCode::CmpLtI32 || cond_node.operands().len() != 2 {
        return None;
    }
    if cond_node.operands()[0] != next_iv_id {
        return None;
    }
    let limit_id = cond_node.operands()[1];
    let mut store_iv: Option<ValueId> = None;
    for &inst in arm.insts() {
        if inst == next_iv_id || inst == *cond {
            continue;
        }
        let n = func.node(inst)?;
        if effect_of(n.op) >= Effect::WritesMem {
            if store_iv.is_some()
                || !func.is_bounds_proven(inst)
                || !func.is_shape_proven(inst)
                || !(func.is_non_null_proven(inst) || func.is_value_non_null_proven(arr_id))
            {
                return None;
            }
            let valid_store = if is_raw {
                n.op == OpCode::StoreRaw
                    && func.store_raw_kind(inst) == Some(crate::value::TypedArrayKind::Int32)
            } else {
                n.op == OpCode::Store && n.ty == IrType::I32
            };
            if !valid_store || n.operands() != [arr_id, iv_id, acc_id] {
                return None;
            }
            store_iv = Some(inst);
        } else if n.op != OpCode::ConstI32 {
            return None;
        }
    }
    Some(VerifiedLatchArm {
        has_swap_store: store_iv.is_some(),
        next_iv_id,
        limit_id,
        back_acc_id: then_args[acc_param_idx],
        exit_block: *else_block,
        exit_args: else_args.clone(),
    })
}

fn any_local_value_escapes_loop(
    func: &IrFunction,
    loop_blocks: &[BlockId],
    local_vals: &FxHashSet<ValueId>,
) -> bool {
    for (bi, blk) in func.blocks().iter().enumerate() {
        let b_id = BlockId(bi as u32);
        if loop_blocks.contains(&b_id) {
            continue;
        }
        if blk.insts().iter().any(|&iv| {
            func.node(iv).is_some_and(|n| n.operands().iter().any(|o| local_vals.contains(o)))
        }) {
            return true;
        }
        let in_term = match &blk.term {
            Terminator::Jump { args, .. } => args.iter().any(|a| local_vals.contains(a)),
            Terminator::Brif { cond, then_args, else_args, .. } => {
                local_vals.contains(cond)
                    || then_args.iter().any(|a| local_vals.contains(a))
                    || else_args.iter().any(|a| local_vals.contains(a))
            }
            Terminator::Return { value } => value.is_some_and(|v| local_vals.contains(&v)),
            Terminator::EntryBail { .. } => false,
        };
        if in_term {
            return true;
        }
    }
    false
}

fn match_header_load(
    func: &IrFunction,
    block: &crate::jit::ir::Block,
    cond_id: ValueId,
    iv_id: ValueId,
    packed_stride_fn: fn(&IrFunction, ValueId) -> Option<u8>,
) -> Option<(ValueId, ValueId, bool)> {
    let mut load_found: Option<(ValueId, ValueId, bool)> = None;
    for &inst in block.insts() {
        if inst == cond_id {
            continue;
        }
        let n = func.node(inst)?;
        if n.op == OpCode::ConstI32 {
            continue;
        }
        if load_found.is_some()
            || n.ty != IrType::I32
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
        let is_raw = match n.op {
            OpCode::LoadRaw
                if func.load_raw_kind(inst) == Some(crate::value::TypedArrayKind::Int32) =>
            {
                true
            }
            OpCode::Load => {
                let origin = func.resolve_origin_alloc(base).unwrap_or(base);
                if packed_stride_fn(func, origin) != Some(I32_ELEM_BYTES) {
                    return None;
                }
                false
            }
            _ => return None,
        };
        load_found = Some((inst, base, is_raw));
    }
    load_found
}

fn build_swap_exit_specs(
    swap_arm: &VerifiedLatchArm,
    keep_arm: &VerifiedLatchArm,
    load_id: ValueId,
    acc_id: ValueId,
    local_vals: &FxHashSet<ValueId>,
) -> Option<Vec<ExitArgSpec>> {
    let mut specs = Vec::with_capacity(swap_arm.exit_args.len());
    for (&sa, &ka) in swap_arm.exit_args.iter().zip(keep_arm.exit_args.iter()) {
        if sa == load_id && ka == acc_id {
            specs.push(ExitArgSpec::FinalAcc);
        } else if sa == swap_arm.next_iv_id && ka == keep_arm.next_iv_id {
            specs.push(ExitArgSpec::FinalLimit);
        } else if sa == ka && !local_vals.contains(&sa) {
            specs.push(ExitArgSpec::Invariant(sa));
        } else {
            return None;
        }
    }
    Some(specs)
}

fn extract_cond_swap_arms(
    func: &IrFunction,
    block_id: BlockId,
    ir_pred_counts: &FxHashMap<BlockId, usize>,
) -> Option<(ValueId, BlockId, BlockId)> {
    if crate::jit::slh::is_enabled()
        || block_id == func.entry()
        || ir_pred_counts.get(&block_id).copied() != Some(EXPECTED_HEADER_PREDS)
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
    if *then_block == *else_block
        || *then_block == block_id
        || *else_block == block_id
        || !then_args.is_empty()
        || !else_args.is_empty()
        || ir_pred_counts.get(then_block).copied() != Some(1)
        || ir_pred_counts.get(else_block).copied() != Some(1)
    {
        return None;
    }
    Some((*cond, *then_block, *else_block))
}

fn analyze_cond_swap_loop(
    func: &IrFunction,
    block_id: BlockId,
    ir_pred_counts: &FxHashMap<BlockId, usize>,
    packed_stride_fn: fn(&IrFunction, ValueId) -> Option<u8>,
) -> Option<CondSwapSimdPlan> {
    let (cond, then_block, else_block) = extract_cond_swap_arms(func, block_id, ir_pred_counts)?;
    let block = func.block(block_id);
    let cond_node = func.node(cond)?;
    for iv_param_idx in [0usize, 1usize] {
        let iv_id = block.params[iv_param_idx];
        let acc_id = block.params[1 - iv_param_idx];
        let Some((load_id, arr_id, is_raw)) =
            match_header_load(func, block, cond, iv_id, packed_stride_fn)
        else {
            continue;
        };
        let (Some(t_arm), Some(e_arm)) = (
            inspect_latch_arm(
                func,
                block_id,
                then_block,
                (iv_param_idx, iv_id, acc_id),
                (arr_id, is_raw),
            ),
            inspect_latch_arm(
                func,
                block_id,
                else_block,
                (iv_param_idx, iv_id, acc_id),
                (arr_id, is_raw),
            ),
        ) else {
            continue;
        };
        if t_arm.has_swap_store == e_arm.has_swap_store
            || t_arm.limit_id != e_arm.limit_id
            || t_arm.exit_block != e_arm.exit_block
            || t_arm.exit_args.len() != e_arm.exit_args.len()
        {
            continue;
        }
        let (swap_in_then, swap_arm, keep_arm) =
            if t_arm.has_swap_store { (true, &t_arm, &e_arm) } else { (false, &e_arm, &t_arm) };
        if swap_arm.back_acc_id != load_id || keep_arm.back_acc_id != acc_id {
            continue;
        }
        let Some(mode) = classify_extrema_mode(
            cond_node.op,
            cond_node.operands(),
            acc_id,
            load_id,
            swap_in_then,
        ) else {
            continue;
        };
        let mut local_vals: FxHashSet<ValueId> = FxHashSet::default();
        local_vals.insert(iv_id);
        local_vals.insert(acc_id);
        for b in [block_id, then_block, else_block] {
            local_vals.extend(func.block(b).insts().iter().copied());
        }
        if local_vals.contains(&swap_arm.limit_id)
            || local_vals.contains(&arr_id)
            || any_local_value_escapes_loop(func, &[block_id, then_block, else_block], &local_vals)
        {
            continue;
        }
        let Some(exit_specs) =
            build_swap_exit_specs(swap_arm, keep_arm, load_id, acc_id, &local_vals)
        else {
            continue;
        };
        return Some(CondSwapSimdPlan {
            mode,
            iv_param_idx,
            iv_id,
            acc_id,
            arr_id,
            is_raw,
            limit_id: swap_arm.limit_id,
            exit_block: swap_arm.exit_block,
            exit_args: exit_specs,
        });
    }
    None
}

#[inline]
fn shuffle_i32x4(b: &mut FunctionBuilder, lhs: Value, rhs: Value, bytes: [u8; 16]) -> Value {
    let a8 = b.ins().bitcast(types::I8X16, MemFlagsData::new(), lhs);
    let b8 = b.ins().bitcast(types::I8X16, MemFlagsData::new(), rhs);
    let mask = b.func.dfg.immediates.push(V128Imm(bytes).into());
    let shuf = b.ins().shuffle(a8, b8, mask);
    b.ins().bitcast(types::I32X4, MemFlagsData::new(), shuf)
}

fn emit_i32x4_prefix_swap_step(
    b: &mut FunctionBuilder,
    mode: ExtremaMode,
    ptr: Value,
    vx: Value,
    id_vec: Value,
) -> Value {
    let b_vec = b.ins().load(types::I32X4, MemFlagsData::new(), ptr, 0);
    // Horizontal extrema of `b_vec` (independent of `vx` for 1-cycle loop-carried latency).
    let bh1 = shuffle_i32x4(b, b_vec, b_vec, SHUF_SWAP_PAIRS);
    let bm1 = mode.acc_op(b, b_vec, bh1);
    let bh2 = shuffle_i32x4(b, bm1, bm1, SHUF_SWAP_ADJ);
    let b_all = mode.acc_op(b, bm1, bh2);
    let vx_next = mode.acc_op(b, vx, b_all);

    // Exclusive prefix extrema `[ID, b0, ext(b0, b1), ext(b0, b1, b2)]`, merged with `vx`.
    let t1 = shuffle_i32x4(b, id_vec, b_vec, SHUF_SHIFT_IN_ID);
    let s1 = shuffle_i32x4(b, id_vec, b_vec, SHUF_SHIFT_IN_ID2);
    let t2 = mode.acc_op(b, t1, s1);
    let s2 = shuffle_i32x4(b, t2, t2, SHUF_SCAN_STEP2);
    let pref = mode.acc_op(b, t2, s2);
    let running_acc = mode.acc_op(b, vx, pref);
    let out_vec = mode.store_op(b, running_acc, b_vec);
    b.ins().store(MemFlagsData::new(), out_vec, ptr, 0);
    vx_next
}

fn build_resolved_exit_args(
    b: &mut FunctionBuilder,
    specs: &[ExitArgSpec],
    inv_vals: &[Option<Value>],
    acc_final: Value,
    limit_val: Value,
) -> Vec<BlockArg> {
    specs
        .iter()
        .enumerate()
        .map(|(idx, spec)| {
            let v = match spec {
                ExitArgSpec::FinalAcc => acc_final,
                ExitArgSpec::FinalLimit => limit_val,
                ExitArgSpec::Invariant(_) => {
                    let raw = inv_vals[idx].expect("validated invariant arg");
                    if b.func.dfg.value_type(raw) == types::I8 {
                        b.ins().uextend(types::I32, raw)
                    } else {
                        raw
                    }
                }
            };
            BlockArg::Value(v)
        })
        .collect()
}

fn emit_cond_swap_vec_body(
    b: &mut FunctionBuilder,
    plan: &CondSwapSimdPlan,
    (arr_obj, j0, acc0, limit_val): (Value, Value, Value, Value),
    (vec_prep, scalar_hdr, exit_clif, ptr_ty): (ClifBlock, ClifBlock, ClifBlock, Type),
    inv_exit_vals: &[Option<Value>],
    (loop_fuel_var, init_scalar_args): (Option<cranelift_frontend::Variable>, &[BlockArg; 2]),
) {
    let simd_hdr = b.create_block();
    let cur_ptr = b.append_block_param(simd_hdr, ptr_ty);
    let cur_vx = b.append_block_param(simd_hdr, types::I32X4);
    let simd_epilogue = b.create_block();
    let epi_vx = b.append_block_param(simd_epilogue, types::I32X4);

    b.switch_to_block(vec_prep);
    let slots_base = if plan.is_raw {
        b.ins().load(ptr_ty, MemFlagsData::trusted(), arr_obj, ObjHeader::SLOTS_OFFSET as i32)
    } else {
        b.ins().iadd_imm_s(arr_obj, core::mem::size_of::<ObjHeader>() as i64)
    };
    let j0_u64 = b.ins().uextend(ptr_ty, j0);
    let start_off = b.ins().ishl_imm_u(j0_u64, I32_BYTE_SHIFT);
    let start_ptr = b.ins().iadd(slots_base, start_off);
    let rem = b.ins().isub(limit_val, j0);
    let vec_iters = b.ins().band_imm_u(rem, !(I32X4_LANES - 1));
    super::emit_simd_precharge_fuel(b, loop_fuel_var, vec_iters, scalar_hdr, init_scalar_args);
    let vec_limit = b.ins().iadd(j0, vec_iters);
    let vec_u64 = b.ins().uextend(ptr_ty, vec_iters);
    let vec_span = b.ins().ishl_imm_u(vec_u64, I32_BYTE_SHIFT);
    let end_ptr = b.ins().iadd(start_ptr, vec_span);
    let id_scalar = b.ins().iconst(types::I32, plan.mode.identity_i32());
    let id_vec = b.ins().splat(types::I32X4, id_scalar);
    let vx0 = b.ins().splat(types::I32X4, acc0);
    b.ins().jump(simd_hdr, &[BlockArg::Value(start_ptr), BlockArg::Value(vx0)]);

    b.switch_to_block(simd_hdr);
    let vx_next = emit_i32x4_prefix_swap_step(b, plan.mode, cur_ptr, cur_vx, id_vec);
    let next_ptr = b.ins().iadd_imm_s(cur_ptr, I32X4_VEC_BYTES);
    let more = b.ins().icmp(IntCC::UnsignedLessThan, next_ptr, end_ptr);
    b.ins().brif(
        more,
        simd_hdr,
        &[BlockArg::Value(next_ptr), BlockArg::Value(vx_next)],
        simd_epilogue,
        &[BlockArg::Value(vx_next)],
    );

    b.switch_to_block(simd_epilogue);
    let acc_done = b.ins().extractlane(epi_vx, 0);
    let exit_args =
        build_resolved_exit_args(b, &plan.exit_args, inv_exit_vals, acc_done, limit_val);
    let tail_args = if plan.iv_param_idx == 0 {
        [BlockArg::Value(vec_limit), BlockArg::Value(acc_done)]
    } else {
        [BlockArg::Value(acc_done), BlockArg::Value(vec_limit)]
    };
    let has_tail = b.ins().icmp(IntCC::SignedLessThan, vec_limit, limit_val);
    b.ins().brif(has_tail, scalar_hdr, &tail_args, exit_clif, &exit_args);
}

impl SimdLoopOptimizer {
    /// Emits a 4-wide `I32X4` prefix-extrema vector loop prologue for rotated `i32`
    /// conditional-swap loops, returning `Some(scalar_hdr)` for short (`< 4` element) trips.
    pub(crate) fn try_emit_cond_swap_simd_prologue(
        b: &mut FunctionBuilder,
        (func, block_id, ir_pred_counts): (&IrFunction, BlockId, &FxHashMap<BlockId, usize>),
        vals: &mut FxHashMap<u32, Value>,
        cl_blocks: &[ClifBlock],
        (ptr_ty, loop_fuel_var): (Type, Option<cranelift_frontend::Variable>),
        packed_stride_fn: fn(&IrFunction, ValueId) -> Option<u8>,
    ) -> Option<ClifBlock> {
        let plan = analyze_cond_swap_loop(func, block_id, ir_pred_counts, packed_stride_fn)?;
        let j0 = *vals.get(&plan.iv_id.0)?;
        let acc0 = *vals.get(&plan.acc_id.0)?;
        let arr_obj = *vals.get(&plan.arr_id.0)?;
        let limit_val = *vals.get(&plan.limit_id.0)?;
        let mut inv_exit_vals: Vec<Option<Value>> = Vec::with_capacity(plan.exit_args.len());
        for spec in &plan.exit_args {
            match *spec {
                ExitArgSpec::Invariant(id) => inv_exit_vals.push(Some(*vals.get(&id.0)?)),
                ExitArgSpec::FinalAcc | ExitArgSpec::FinalLimit => inv_exit_vals.push(None),
            }
        }

        let scalar_hdr = b.create_block();
        let sp0 = b.append_block_param(scalar_hdr, types::I32);
        let sp1 = b.append_block_param(scalar_hdr, types::I32);
        let (scalar_iv, scalar_acc) = if plan.iv_param_idx == 0 { (sp0, sp1) } else { (sp1, sp0) };
        let init_scalar_args = if plan.iv_param_idx == 0 {
            [BlockArg::Value(j0), BlockArg::Value(acc0)]
        } else {
            [BlockArg::Value(acc0), BlockArg::Value(j0)]
        };

        let vec_prep = b.create_block();
        let j0_non_neg = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, j0, 0);
        let limit_gt_j0 = b.ins().icmp(IntCC::SignedGreaterThan, limit_val, j0);
        let rem = b.ins().isub(limit_val, j0);
        let enough = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, rem, I32X4_LANES);
        let ok1 = b.ins().band(j0_non_neg, limit_gt_j0);
        let can_vec = b.ins().band(ok1, enough);
        b.ins().brif(can_vec, vec_prep, &[], scalar_hdr, &init_scalar_args);

        emit_cond_swap_vec_body(
            b,
            &plan,
            (arr_obj, j0, acc0, limit_val),
            (vec_prep, scalar_hdr, cl_blocks[plan.exit_block.0 as usize], ptr_ty),
            &inv_exit_vals,
            (loop_fuel_var, &init_scalar_args),
        );

        b.switch_to_block(scalar_hdr);
        vals.insert(plan.iv_id.0, scalar_iv);
        vals.insert(plan.acc_id.0, scalar_acc);
        Some(scalar_hdr)
    }

    /// Emits a 4-way outer-loop unroll-and-jam `I32X4` sorting-network kernel for triangular
    /// conditional-swap nests `for (i = i0; i < outer_lim; i++) for (j = i + 1; j < n; j++)
    /// if (cmp(arr[i], arr[j])) swap(arr[i], arr[j])`, preserving exact element-for-element
    /// output across full and partial sorts while reducing memory traffic and branches by 4x.
    pub(crate) fn try_emit_outer_cond_swap_jam_prologue(
        b: &mut FunctionBuilder,
        (func, block_id, ir_pred_counts): (&IrFunction, BlockId, &FxHashMap<BlockId, usize>),
        vals: &mut FxHashMap<u32, Value>,
        cl_blocks: &[ClifBlock],
        (ptr_ty, loop_fuel_var): (Type, Option<cranelift_frontend::Variable>),
        packed_stride_fn: fn(&IrFunction, ValueId) -> Option<u8>,
        header_overrides: &mut FxHashMap<BlockId, ClifBlock>,
    ) -> Option<ClifBlock> {
        let plan = analyze_outer_cond_swap_nest(func, block_id, ir_pred_counts, packed_stride_fn)?;
        let i0 = *vals.get(&plan.outer_iv.0)?;
        let arr_obj = *vals.get(&plan.arr_id.0)?;
        let inner_lim = *vals.get(&plan.inner_limit_id.0)?;
        let outer_lim = *vals.get(&plan.outer_limit_id.0)?;
        let mut nest_exit_args = Vec::with_capacity(plan.nest_exit_args.len());
        for &ea in &plan.nest_exit_args {
            let raw = *vals.get(&ea.0)?;
            let arg = if b.func.dfg.value_type(raw) == types::I8 {
                b.ins().uextend(types::I32, raw)
            } else {
                raw
            };
            nest_exit_args.push(BlockArg::Value(arg));
        }

        let scalar_outer = b.create_block();
        let scalar_i = b.append_block_param(scalar_outer, types::I32);
        let jam_prep = b.create_block();

        let i0_ok = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, i0, 0);
        let non_empty = b.ins().icmp(IntCC::SignedGreaterThan, outer_lim, i0);
        let lim_ok = b.ins().icmp(IntCC::SignedGreaterThanOrEqual, inner_lim, outer_lim);
        let span = b.ins().isub(outer_lim, i0);
        let has_quad = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, span, I32X4_LANES);
        let g1 = b.ins().band(i0_ok, non_empty);
        let g2 = b.ins().band(lim_ok, has_quad);
        let can_jam = b.ins().band(g1, g2);
        b.ins().brif(can_jam, jam_prep, &[], scalar_outer, &[BlockArg::Value(i0)]);

        emit_outer_sort4_jam_body(
            b,
            &plan,
            (arr_obj, i0, outer_lim, inner_lim, span),
            (jam_prep, scalar_outer, cl_blocks[plan.nest_exit.0 as usize], ptr_ty),
            &nest_exit_args,
            loop_fuel_var,
        );

        header_overrides.insert(block_id, scalar_outer);
        b.switch_to_block(scalar_outer);
        vals.insert(plan.outer_iv.0, scalar_i);
        Some(scalar_outer)
    }
}

struct OuterCondSwapNestPlan {
    mode: ExtremaMode,
    outer_iv: ValueId,
    arr_id: ValueId,
    is_raw: bool,
    outer_limit_id: ValueId,
    inner_limit_id: ValueId,
    nest_exit: BlockId,
    nest_exit_args: Vec<ValueId>,
}

fn match_outer_latch_block(
    func: &IrFunction,
    outer_hdr: BlockId,
    latch_id: BlockId,
    (outer_iv, next_i_id, arr_id, is_raw): (ValueId, ValueId, ValueId, bool),
    inner_guard_id: ValueId,
    inner_limit_id: ValueId,
) -> Option<(ValueId, BlockId, Vec<ValueId>)> {
    let latch = func.block(latch_id);
    if latch.params.len() != 1 || func.value_type(latch.params[0]) != IrType::I32 {
        return None;
    }
    let final_acc = latch.params[0];
    let Terminator::Brif { cond, then_block, then_args, else_block, else_args } = &latch.term
    else {
        return None;
    };
    if *then_block != outer_hdr || *else_block == outer_hdr || then_args.as_slice() != [next_i_id] {
        return None;
    }
    let outer_limit_id = if *cond == inner_guard_id {
        inner_limit_id
    } else {
        let cn = func.node(*cond)?;
        if cn.op != OpCode::CmpLtI32 || cn.operands().len() != 2 || cn.operands()[0] != next_i_id {
            return None;
        }
        cn.operands()[1]
    };
    let mut saw_store = false;
    for &inst in latch.insts() {
        if inst == *cond {
            continue;
        }
        let n = func.node(inst)?;
        if n.op == OpCode::ConstI32 {
            continue;
        }
        if saw_store
            || !func.is_bounds_proven(inst)
            || !func.is_shape_proven(inst)
            || !(func.is_non_null_proven(inst) || func.is_value_non_null_proven(arr_id))
            || n.operands() != [arr_id, outer_iv, final_acc]
        {
            return None;
        }
        let ok_kind = if is_raw {
            n.op == OpCode::StoreRaw
                && func.store_raw_kind(inst) == Some(crate::value::TypedArrayKind::Int32)
        } else {
            n.op == OpCode::Store && n.ty == IrType::I32
        };
        if !ok_kind {
            return None;
        }
        saw_store = true;
    }
    saw_store.then_some((outer_limit_id, *else_block, else_args.clone()))
}

fn verify_outer_header_insts(
    func: &IrFunction,
    ob: &crate::jit::ir::Block,
    (outer_iv, next_i_id, inner_guard, init_acc_id): (ValueId, ValueId, ValueId, ValueId),
    (arr_id, is_raw): (ValueId, bool),
) -> bool {
    let mut saw_load = false;
    for &inst in ob.insts() {
        if inst == next_i_id || inst == inner_guard {
            continue;
        }
        let Some(n) = func.node(inst) else { return false };
        if n.op == OpCode::ConstI32 {
            continue;
        }
        let ok_ld = if is_raw {
            n.op == OpCode::LoadRaw
                && func.load_raw_kind(inst) == Some(crate::value::TypedArrayKind::Int32)
        } else {
            n.op == OpCode::Load && n.ty == IrType::I32
        };
        if saw_load
            || !ok_ld
            || inst != init_acc_id
            || n.operands() != [arr_id, outer_iv]
            || !func.is_bounds_proven(inst)
            || !func.is_shape_proven(inst)
        {
            return false;
        }
        saw_load = true;
    }
    saw_load
}

fn analyze_outer_cond_swap_nest(
    func: &IrFunction,
    outer_hdr: BlockId,
    ir_pred_counts: &FxHashMap<BlockId, usize>,
    packed_stride_fn: fn(&IrFunction, ValueId) -> Option<u8>,
) -> Option<OuterCondSwapNestPlan> {
    if crate::jit::slh::is_enabled()
        || outer_hdr == func.entry()
        || ir_pred_counts.get(&outer_hdr).copied() != Some(2)
    {
        return None;
    }
    let ob = func.block(outer_hdr);
    if ob.params.len() != 1 || func.value_type(ob.params[0]) != IrType::I32 {
        return None;
    }
    let outer_iv = ob.params[0];
    let Terminator::Brif {
        cond: inner_guard,
        then_block: inner_hdr,
        then_args,
        else_block: outer_latch,
        else_args,
    } = &ob.term
    else {
        return None;
    };
    if then_args.len() != 2
        || else_args.len() != 1
        || ir_pred_counts.get(outer_latch).copied() != Some(EXPECTED_HEADER_PREDS)
    {
        return None;
    }
    let inner = analyze_cond_swap_loop(func, *inner_hdr, ir_pred_counts, packed_stride_fn)?;
    if inner.exit_block != *outer_latch || inner.exit_args.as_slice() != [ExitArgSpec::FinalAcc] {
        return None;
    }
    let next_i_id = then_args[inner.iv_param_idx];
    let init_acc_id = then_args[1 - inner.iv_param_idx];
    if else_args[0] != init_acc_id || !is_step_plus_one(func, next_i_id, outer_iv) {
        return None;
    }
    let gn = func.node(*inner_guard)?;
    if gn.op != OpCode::CmpLtI32 || gn.operands() != [next_i_id, inner.limit_id] {
        return None;
    }
    if !verify_outer_header_insts(
        func,
        ob,
        (outer_iv, next_i_id, *inner_guard, init_acc_id),
        (inner.arr_id, inner.is_raw),
    ) {
        return None;
    }
    let (outer_limit_id, nest_exit, nest_exit_args) = match_outer_latch_block(
        func,
        outer_hdr,
        *outer_latch,
        (outer_iv, next_i_id, inner.arr_id, inner.is_raw),
        *inner_guard,
        inner.limit_id,
    )?;
    let Terminator::Brif { then_block: it_b, else_block: ie_b, .. } = &func.block(*inner_hdr).term
    else {
        return None;
    };
    let nest_blocks = [outer_hdr, *inner_hdr, *it_b, *ie_b, *outer_latch];
    if nest_blocks.contains(&nest_exit) {
        return None;
    }
    let mut local_vals: FxHashSet<ValueId> = FxHashSet::default();
    for nb in nest_blocks {
        local_vals.extend(func.block(nb).params.iter().copied());
        local_vals.extend(func.block(nb).insts().iter().copied());
    }
    if local_vals.contains(&outer_limit_id)
        || local_vals.contains(&inner.limit_id)
        || local_vals.contains(&inner.arr_id)
        || nest_exit_args.iter().any(|a| local_vals.contains(a))
        || any_local_value_escapes_loop(func, &nest_blocks, &local_vals)
    {
        return None;
    }
    Some(OuterCondSwapNestPlan {
        mode: inner.mode,
        outer_iv,
        arr_id: inner.arr_id,
        is_raw: inner.is_raw,
        outer_limit_id,
        inner_limit_id: inner.limit_id,
        nest_exit,
        nest_exit_args,
    })
}

fn emit_sort4_i32x4(b: &mut FunctionBuilder, mode: ExtremaMode, x: Value) -> Value {
    let p1 = shuffle_i32x4(b, x, x, SHUF_SWAP_PAIRS);
    let lo1 = mode.acc_op(b, x, p1);
    let hi1 = mode.store_op(b, x, p1);
    let y = shuffle_i32x4(b, lo1, hi1, SHUF_SORT_L1_MERGE);
    let p2 = shuffle_i32x4(b, y, y, SHUF_SWAP_ADJ);
    let lo2 = mode.acc_op(b, y, p2);
    let hi2 = mode.store_op(b, y, p2);
    let z = shuffle_i32x4(b, lo2, hi2, SHUF_SORT_L2_MERGE);
    let p3 = shuffle_i32x4(b, z, z, SHUF_SORT_L3_PERM);
    let lo3 = mode.acc_op(b, z, p3);
    let hi3 = mode.store_op(b, z, p3);
    shuffle_i32x4(b, lo3, hi3, SHUF_SORT_L3_MERGE)
}

fn emit_outer_sort4_jam_body(
    b: &mut FunctionBuilder,
    plan: &OuterCondSwapNestPlan,
    (arr_obj, i0, outer_lim, inner_lim, span): (Value, Value, Value, Value, Value),
    (jam_prep, scalar_outer, nest_exit_clif, ptr_ty): (ClifBlock, ClifBlock, ClifBlock, Type),
    nest_exit_args: &[BlockArg],
    loop_fuel_var: Option<cranelift_frontend::Variable>,
) {
    let jam_outer = b.create_block();
    let cur_i = b.append_block_param(jam_outer, types::I32);
    let jam_scan = b.create_block();
    let j_ptr = b.append_block_param(jam_scan, ptr_ty);
    let cur_a = b.append_block_param(jam_scan, types::I32X4);
    let jam_store = b.create_block();
    let done_a = b.append_block_param(jam_store, types::I32X4);
    let jam_done = b.create_block();

    b.switch_to_block(jam_prep);
    let slots_base = if plan.is_raw {
        b.ins().load(ptr_ty, MemFlagsData::trusted(), arr_obj, ObjHeader::SLOTS_OFFSET as i32)
    } else {
        b.ins().iadd_imm_s(arr_obj, core::mem::size_of::<ObjHeader>() as i64)
    };
    let jam_iters = b.ins().band_imm_u(span, !(I32X4_LANES - 1));
    let jam_end_i = b.ins().iadd(i0, jam_iters);
    let n_u64 = b.ins().uextend(ptr_ty, inner_lim);
    let n_bytes = b.ins().ishl_imm_u(n_u64, I32_BYTE_SHIFT);
    let end_ptr = b.ins().iadd(slots_base, n_bytes);
    let shift_id_i32 = match plan.mode {
        ExtremaMode::AccMinStoreMax => i32::MIN as i64,
        ExtremaMode::AccMaxStoreMin => i32::MAX as i64,
    };
    let shift_id_s = b.ins().iconst(types::I32, shift_id_i32);
    let shift_id_vec = b.ins().splat(types::I32X4, shift_id_s);
    b.ins().jump(jam_outer, &[BlockArg::Value(i0)]);

    b.switch_to_block(jam_outer);
    if loop_fuel_var.is_some() {
        let rem_rows = b.ins().isub(inner_lim, cur_i);
        let rem_i64 = b.ins().uextend(types::I64, rem_rows);
        let quad_cost = b.ins().ishl_imm_u(rem_i64, 2);
        super::emit_simd_precharge_fuel_i64(
            b,
            loop_fuel_var,
            quad_cost,
            scalar_outer,
            &[BlockArg::Value(cur_i)],
        );
    }
    let i_u64 = b.ins().uextend(ptr_ty, cur_i);
    let i_bytes = b.ins().ishl_imm_u(i_u64, I32_BYTE_SHIFT);
    let i_ptr = b.ins().iadd(slots_base, i_bytes);
    let raw_quad = b.ins().load(types::I32X4, MemFlagsData::new(), i_ptr, 0);
    let sorted_a = emit_sort4_i32x4(b, plan.mode, raw_quad);
    let scan_start = b.ins().iadd_imm_s(i_ptr, I32X4_VEC_BYTES);
    let has_scan = b.ins().icmp(IntCC::UnsignedLessThan, scan_start, end_ptr);
    b.ins().brif(
        has_scan,
        jam_scan,
        &[BlockArg::Value(scan_start), BlockArg::Value(sorted_a)],
        jam_store,
        &[BlockArg::Value(sorted_a)],
    );

    b.switch_to_block(jam_scan);
    let v = b.ins().load(types::I32, MemFlagsData::new(), j_ptr, 0);
    let vv = b.ins().splat(types::I32X4, v);
    let keep_v = plan.mode.acc_op(b, cur_a, vv);
    let spill_v = plan.mode.store_op(b, cur_a, vv);
    let out_j = b.ins().extractlane(spill_v, 3);
    b.ins().store(MemFlagsData::new(), out_j, j_ptr, 0);
    let shifted = shuffle_i32x4(b, shift_id_vec, cur_a, SHUF_SHIFT_IN_ID);
    let next_a = plan.mode.store_op(b, keep_v, shifted);
    let next_j = b.ins().iadd_imm_s(j_ptr, i64::from(I32_ELEM_BYTES));
    let more_j = b.ins().icmp(IntCC::UnsignedLessThan, next_j, end_ptr);
    b.ins().brif(
        more_j,
        jam_scan,
        &[BlockArg::Value(next_j), BlockArg::Value(next_a)],
        jam_store,
        &[BlockArg::Value(next_a)],
    );

    b.switch_to_block(jam_store);
    b.ins().store(MemFlagsData::new(), done_a, i_ptr, 0);
    let next_i = b.ins().iadd_imm_s(cur_i, I32X4_LANES);
    let more_i = b.ins().icmp(IntCC::SignedLessThan, next_i, jam_end_i);
    b.ins().brif(more_i, jam_outer, &[BlockArg::Value(next_i)], jam_done, &[]);

    b.switch_to_block(jam_done);
    let has_rem = b.ins().icmp(IntCC::SignedLessThan, jam_end_i, outer_lim);
    b.ins().brif(
        has_rem,
        scalar_outer,
        &[BlockArg::Value(jam_end_i)],
        nest_exit_clif,
        nest_exit_args,
    );
}
