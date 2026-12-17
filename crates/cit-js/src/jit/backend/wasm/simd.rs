//! WebAssembly SIMD128 (`v128`: `f64x2` / `i32x4`) auto-vectorization for `cit-js`
//! (`cit_js::jit::backend::wasm::simd`).
//!
//! Recognizes both 2-block unrotated and 1-block rotated (`do-while`) counted stride-1
//! `Float64Array` (`f64x2`, 2-wide) and `Int32Array` (`i32x4`, 4-wide) elementwise store loops as
//! well as `Int32Array` wrapping `i32x4` sum/dot-product reductions directly on backend-neutral
//! [`IrFunction`] SSA. Hoists non-null, `TypedArray` shape, and `limit <= len` guards plus
//! loop-invariant `v128` scalar splats once before the vector loop, falling through cleanly to the
//! scalar loop on any guard miss or remainder tail.

use cit::wasm::mem_arg;
use cit::wasm::wasm_encoder::{BlockType, Function, Instruction};
use rustc_hash::{FxHashMap, FxHashSet};

use super::heap::WASM_MIN_HEAP_PTR;
use super::WasmEmitCtx;
use crate::jit::backend::BackendError;
use crate::jit::ir::{BlockId, ConstValue, IrFunction, IrType, OpCode, Terminator, ValueId};
use crate::value::ObjHeader;

const OBJ_SHAPE_OFF: u64 = ObjHeader::SHAPE_ID_OFFSET as u64;
const OBJ_LEN_OFF: u64 = ObjHeader::LEN_OFFSET as u64;
const OBJ_SLOTS_OFF: u64 = ObjHeader::SLOTS_OFFSET as u64;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum WasmSimdKind {
    F64x2,
    I32x4,
}

impl WasmSimdKind {
    #[inline]
    const fn lanes(self) -> i32 {
        match self {
            Self::F64x2 => 2,
            Self::I32x4 => 4,
        }
    }

    #[inline]
    const fn elem_shift(self) -> i32 {
        match self {
            Self::F64x2 => 3,
            Self::I32x4 => 2,
        }
    }

    #[inline]
    const fn scalar_ty(self) -> IrType {
        match self {
            Self::F64x2 => IrType::F64,
            Self::I32x4 => IrType::I32,
        }
    }

    #[inline]
    fn expected_shape_id(self) -> u32 {
        match self {
            Self::F64x2 => crate::value::TypedArrayKind::Float64.shape_id(),
            Self::I32x4 => crate::value::TypedArrayKind::Int32.shape_id(),
        }
    }
}

/// Verified WebAssembly SIMD128 vector plan attached to a natural loop header.
pub(super) enum WasmSimdPlan {
    Elementwise(WasmSimdLoopPlan),
    I32x4SumReduction(WasmSimdReductionPlan),
}

impl WasmSimdPlan {
    #[inline]
    pub(super) const fn header(&self) -> BlockId {
        match self {
            Self::Elementwise(p) => p.header,
            Self::I32x4SumReduction(p) => p.header,
        }
    }
}

/// Elementwise `Float64Array` (`f64x2`) or `Int32Array` (`i32x4`) store loop plan.
pub(super) struct WasmSimdLoopPlan {
    pub(super) kind: WasmSimdKind,
    pub(super) header: BlockId,
    pub(super) is_rotated: bool,
    pub(super) iv_id: ValueId,
    pub(super) limit_id: ValueId,
    pub(super) dst_base_id: ValueId,
    pub(super) store_val_id: ValueId,
    pub(super) expr_order: Vec<ValueId>,
    pub(super) src_bases: Vec<ValueId>,
    pub(super) invariant_scalars: Vec<ValueId>,
}

/// Wrapping `i32x4` sum / dot-product reduction loop plan over `Int32Array` loads.
pub(super) struct WasmSimdReductionPlan {
    pub(super) header: BlockId,
    pub(super) is_rotated: bool,
    pub(super) iv_id: ValueId,
    pub(super) acc_id: ValueId,
    pub(super) limit_id: ValueId,
    pub(super) term_val_id: ValueId,
    pub(super) expr_order: Vec<ValueId>,
    pub(super) src_bases: Vec<ValueId>,
    pub(super) invariant_scalars: Vec<ValueId>,
    /// `F64ToInt32(MulF64(I32ToF64(x), I32ToF64(y)))` nodes lowered via `< 2^26`-guarded `i32x4.mul`.
    pub(super) i26_f64_muls: FxHashMap<ValueId, (ValueId, ValueId)>,
}

/// Detects an eligible `v128` SIMD128 elementwise or `i32x4` reduction loop at `header`.
pub(super) fn detect_wasm_simd_plan(func: &IrFunction, header: BlockId) -> Option<WasmSimdPlan> {
    if let Some(elem) = detect_elementwise_loop(func, header) {
        return Some(WasmSimdPlan::Elementwise(elem));
    }
    detect_i32x4_reduction_loop(func, header).map(WasmSimdPlan::I32x4SumReduction)
}

fn is_stride_one_inc(func: &IrFunction, next_iv: ValueId, iv_id: ValueId) -> bool {
    let Some(inc_node) = func.node(next_iv) else {
        return false;
    };
    if !matches!(inc_node.op, OpCode::AddI32 | OpCode::AddI32Ovf) {
        return false;
    }
    let ops = inc_node.operands();
    (ops[0] == iv_id && func.const_value(ops[1]) == Some(ConstValue::I32(1)))
        || (ops[1] == iv_id && func.const_value(ops[0]) == Some(ConstValue::I32(1)))
}

struct CountedElemLoop {
    iv_id: ValueId,
    limit_id: ValueId,
    body_id: BlockId,
    next_iv_id: ValueId,
    cmp_id: Option<ValueId>,
    is_rotated: bool,
}

fn match_counted_elem_loop(func: &IrFunction, header: BlockId) -> Option<CountedElemLoop> {
    let hdr = func.block(header);
    if hdr.params.len() != 1 {
        return None;
    }
    let iv_id = hdr.params[0];
    if func.value_type(iv_id) != IrType::I32 {
        return None;
    }
    let Terminator::Brif { cond, then_block, then_args, .. } = &hdr.term else {
        return None;
    };
    let cmp_node = func.node(*cond)?;
    if cmp_node.op != OpCode::CmpLtI32 {
        return None;
    }

    // Form 1: Rotated 1-block self-loop (`body` computes `next_iv = iv + 1`, `cond = next_iv < limit`,
    // and branches back to `header(next_iv)`).
    if *then_block == header && then_args.len() == 1 {
        let next_iv_id = then_args[0];
        if cmp_node.operands()[0] == next_iv_id && is_stride_one_inc(func, next_iv_id, iv_id) {
            return Some(CountedElemLoop {
                iv_id,
                limit_id: cmp_node.operands()[1],
                body_id: header,
                next_iv_id,
                cmp_id: Some(*cond),
                is_rotated: true,
            });
        }
    }

    // Form 2: Unrotated 2-block loop (`header` tests `iv < limit` -> `body` -> `header(next_iv)`).
    if hdr.insts.len() != 1
        || *cond != hdr.insts[0]
        || cmp_node.operands()[0] != iv_id
        || !then_args.is_empty()
        || *then_block == header
    {
        return None;
    }
    let body = func.block(*then_block);
    if !body.params.is_empty() {
        return None;
    }
    let Terminator::Jump { target, args } = &body.term else {
        return None;
    };
    if *target != header || args.len() != 1 || !is_stride_one_inc(func, args[0], iv_id) {
        return None;
    }
    Some(CountedElemLoop {
        iv_id,
        limit_id: cmp_node.operands()[1],
        body_id: *then_block,
        next_iv_id: args[0],
        cmp_id: None,
        is_rotated: false,
    })
}

fn is_hoisted_base_array_len(
    func: &IrFunction,
    inst: ValueId,
    guarded_bases: &[ValueId],
    body_set: &FxHashSet<ValueId>,
) -> bool {
    let Some(node) = func.node(inst) else {
        return false;
    };
    if node.op != OpCode::ArrayLen {
        return false;
    }
    let Some(&base) = node.operands().first() else {
        return false;
    };
    if !guarded_bases.contains(&base) {
        return false;
    }
    // Only skip `ArrayLen(base)` when its value is not read by any instruction or terminator
    // outside the loop (every `LoadRaw`/`StoreRaw` inside the loop is guarded by `emit_guarded_base_slots`).
    for b in func.blocks() {
        for &iv in &b.insts {
            if !body_set.contains(&iv)
                && func.node(iv).is_some_and(|n| n.operands().contains(&inst))
            {
                return false;
            }
        }
        let term_uses = match &b.term {
            Terminator::Jump { args, .. } => args.contains(&inst),
            Terminator::Brif { cond, then_args, else_args, .. } => {
                *cond == inst || then_args.contains(&inst) || else_args.contains(&inst)
            }
            Terminator::Return { value } => *value == Some(inst),
            Terminator::EntryBail { .. } => false,
        };
        if term_uses {
            return false;
        }
    }
    true
}

fn detect_elementwise_loop(func: &IrFunction, header: BlockId) -> Option<WasmSimdLoopPlan> {
    let shape = match_counted_elem_loop(func, header)?;
    let body = func.block(shape.body_id);

    let mut store_id = None;
    for &inst in &body.insts {
        let n = func.node(inst)?;
        if n.op == OpCode::StoreRaw {
            if store_id.is_some() {
                return None;
            }
            store_id = Some(inst);
        }
    }
    let store_iv = store_id?;
    let store_node = func.node(store_iv)?;
    let dst_base_id = store_node.operands()[0];
    let store_idx = store_node.operands()[1];
    let store_val_id = store_node.operands()[2];
    if store_idx != shape.iv_id
        || !matches!(func.value_type(dst_base_id), IrType::Val | IrType::Ptr(_))
    {
        return None;
    }
    let kind = match func.store_raw_kind(store_iv)? {
        crate::value::TypedArrayKind::Float64 => WasmSimdKind::F64x2,
        crate::value::TypedArrayKind::Int32 => WasmSimdKind::I32x4,
        _ => return None,
    };
    if func.value_type(store_val_id) != kind.scalar_ty() {
        return None;
    }

    let body_set: FxHashSet<ValueId> = body.insts.iter().copied().collect();
    if body_set.contains(&dst_base_id) || body_set.contains(&shape.limit_id) {
        return None;
    }
    let mut col = VecDagCollector::new(&body_set);
    collect_vec_dag(func, store_val_id, (shape.iv_id, kind), &mut col)?;

    let mut guarded_bases = Vec::with_capacity(1 + col.src_bases.len());
    guarded_bases.push(dst_base_id);
    guarded_bases.extend(col.src_bases.iter().copied());
    for &inst in &body.insts {
        if inst != store_iv
            && inst != shape.next_iv_id
            && shape.cmp_id != Some(inst)
            && !col.visited.contains(&inst)
            && !is_hoisted_base_array_len(func, inst, &guarded_bases, &body_set)
        {
            return None;
        }
    }

    Some(WasmSimdLoopPlan {
        kind,
        header,
        is_rotated: shape.is_rotated,
        iv_id: shape.iv_id,
        limit_id: shape.limit_id,
        dst_base_id,
        store_val_id,
        expr_order: col.order,
        src_bases: col.src_bases,
        invariant_scalars: col.invariant_scalars,
    })
}

struct CountedRedLoop {
    iv_id: ValueId,
    acc_id: ValueId,
    limit_id: ValueId,
    body_id: BlockId,
    next_iv_id: ValueId,
    next_acc_id: ValueId,
    cmp_id: Option<ValueId>,
    is_rotated: bool,
}

fn match_counted_red_loop(func: &IrFunction, header: BlockId) -> Option<CountedRedLoop> {
    let hdr = func.block(header);
    if hdr.params.len() != 2 {
        return None;
    }
    let Terminator::Brif { cond, then_block, then_args, .. } = &hdr.term else {
        return None;
    };
    let cmp_node = func.node(*cond)?;
    if cmp_node.op != OpCode::CmpLtI32 {
        return None;
    }

    // Form 1: Rotated 1-block self-loop (`header(iv, acc)` -> `header(next_iv, next_acc)`).
    if *then_block == header && then_args.len() == 2 {
        for (iv_s, acc_s) in [(0usize, 1usize), (1usize, 0usize)] {
            let iv_id = hdr.params[iv_s];
            let acc_id = hdr.params[acc_s];
            let next_iv = then_args[iv_s];
            let next_acc = then_args[acc_s];
            if func.value_type(iv_id) == IrType::I32
                && func.value_type(acc_id) == IrType::I32
                && cmp_node.operands()[0] == next_iv
                && is_stride_one_inc(func, next_iv, iv_id)
            {
                return Some(CountedRedLoop {
                    iv_id,
                    acc_id,
                    limit_id: cmp_node.operands()[1],
                    body_id: header,
                    next_iv_id: next_iv,
                    next_acc_id: next_acc,
                    cmp_id: Some(*cond),
                    is_rotated: true,
                });
            }
        }
    }

    // Form 2: Unrotated 2-block loop.
    if hdr.insts.len() != 1
        || *cond != hdr.insts[0]
        || !then_args.is_empty()
        || *then_block == header
    {
        return None;
    }
    let (iv_slot, iv_id, acc_slot, acc_id) = if cmp_node.operands()[0] == hdr.params[0] {
        (0usize, hdr.params[0], 1usize, hdr.params[1])
    } else if cmp_node.operands()[0] == hdr.params[1] {
        (1usize, hdr.params[1], 0usize, hdr.params[0])
    } else {
        return None;
    };
    if func.value_type(iv_id) != IrType::I32 || func.value_type(acc_id) != IrType::I32 {
        return None;
    }
    let body = func.block(*then_block);
    if !body.params.is_empty() {
        return None;
    }
    let Terminator::Jump { target, args } = &body.term else {
        return None;
    };
    if *target != header || args.len() != 2 || !is_stride_one_inc(func, args[iv_slot], iv_id) {
        return None;
    }
    Some(CountedRedLoop {
        iv_id,
        acc_id,
        limit_id: cmp_node.operands()[1],
        body_id: *then_block,
        next_iv_id: args[iv_slot],
        next_acc_id: args[acc_slot],
        cmp_id: None,
        is_rotated: false,
    })
}

fn detect_i32x4_reduction_loop(
    func: &IrFunction,
    header: BlockId,
) -> Option<WasmSimdReductionPlan> {
    let shape = match_counted_red_loop(func, header)?;
    let body = func.block(shape.body_id);

    // Require strictly wrapping `AddI32` (associative + commutative mod 2^32, zero overflow bail).
    let acc_node = func.node(shape.next_acc_id)?;
    if acc_node.op != OpCode::AddI32 {
        return None;
    }
    let acc_ops = acc_node.operands();
    let term_val_id = if acc_ops[0] == shape.acc_id {
        acc_ops[1]
    } else if acc_ops[1] == shape.acc_id {
        acc_ops[0]
    } else {
        return None;
    };

    let body_set: FxHashSet<ValueId> = body.insts.iter().copied().collect();
    if body_set.contains(&shape.limit_id) {
        return None;
    }
    let mut col = VecDagCollector::new(&body_set);
    collect_vec_dag(func, term_val_id, (shape.iv_id, WasmSimdKind::I32x4), &mut col)?;

    if col.src_bases.is_empty()
        || col.invariant_scalars.contains(&shape.acc_id)
        || col.visited.contains(&shape.acc_id)
    {
        return None;
    }
    for &inst in &body.insts {
        if inst != shape.next_iv_id
            && inst != shape.next_acc_id
            && shape.cmp_id != Some(inst)
            && !col.visited.contains(&inst)
            && !is_hoisted_base_array_len(func, inst, &col.src_bases, &body_set)
        {
            return None;
        }
    }

    Some(WasmSimdReductionPlan {
        header,
        is_rotated: shape.is_rotated,
        iv_id: shape.iv_id,
        acc_id: shape.acc_id,
        limit_id: shape.limit_id,
        term_val_id,
        expr_order: col.order,
        src_bases: col.src_bases,
        invariant_scalars: col.invariant_scalars,
        i26_f64_muls: col.i26_f64_muls,
    })
}

fn is_vec_op_supported(func: &IrFunction, inst: ValueId, kind: WasmSimdKind) -> bool {
    let Some(node) = func.node(inst) else { return false };
    match kind {
        WasmSimdKind::F64x2 => matches!(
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
        WasmSimdKind::I32x4 => match node.op {
            OpCode::ConstI32
            | OpCode::AddI32
            | OpCode::SubI32
            | OpCode::MulI32
            | OpCode::BitAndI32
            | OpCode::BitOrI32
            | OpCode::BitXorI32 => true,
            OpCode::AddI32Ovf | OpCode::SubI32Ovf | OpCode::MulI32Ovf => {
                func.is_overflow_proven(inst)
            }
            _ => false,
        },
    }
}

struct VecDagCollector<'a> {
    body_set: &'a FxHashSet<ValueId>,
    visited: FxHashSet<ValueId>,
    order: Vec<ValueId>,
    src_bases: Vec<ValueId>,
    invariant_scalars: Vec<ValueId>,
    i26_f64_muls: FxHashMap<ValueId, (ValueId, ValueId)>,
}

impl<'a> VecDagCollector<'a> {
    fn new(body_set: &'a FxHashSet<ValueId>) -> Self {
        Self {
            body_set,
            visited: FxHashSet::default(),
            order: Vec::new(),
            src_bases: Vec::new(),
            invariant_scalars: Vec::new(),
            i26_f64_muls: FxHashMap::default(),
        }
    }
}

/// Matches `F64ToInt32(MulF64(I32ToF64(x), I32ToF64(y)))` inside the loop body, returning
/// `(mul_id, fx_id, fy_id, x_i32, y_i32)`.
fn match_i26_f64_mul_to_int32(
    func: &IrFunction,
    v: ValueId,
    body_set: &FxHashSet<ValueId>,
) -> Option<(ValueId, ValueId, ValueId, ValueId, ValueId)> {
    let conv = func.node(v)?;
    if conv.op != OpCode::F64ToInt32 || conv.operands().len() != 1 {
        return None;
    }
    let mul_id = conv.operands()[0];
    if !body_set.contains(&mul_id) {
        return None;
    }
    let mul = func.node(mul_id)?;
    if mul.op != OpCode::MulF64 || mul.operands().len() != 2 {
        return None;
    }
    let (fx_id, fy_id) = (mul.operands()[0], mul.operands()[1]);
    if !body_set.contains(&fx_id) || !body_set.contains(&fy_id) {
        return None;
    }
    let (fx, fy) = (func.node(fx_id)?, func.node(fy_id)?);
    if fx.op != OpCode::I32ToF64
        || fy.op != OpCode::I32ToF64
        || fx.operands().len() != 1
        || fy.operands().len() != 1
    {
        return None;
    }
    let (x, y) = (fx.operands()[0], fy.operands()[0]);
    if func.value_type(x) != IrType::I32 || func.value_type(y) != IrType::I32 {
        return None;
    }
    Some((mul_id, fx_id, fy_id, x, y))
}

fn collect_vec_dag(
    func: &IrFunction,
    v: ValueId,
    (iv_id, kind): (ValueId, WasmSimdKind),
    col: &mut VecDagCollector<'_>,
) -> Option<()> {
    if !col.visited.insert(v) {
        return Some(());
    }
    if !col.body_set.contains(&v) {
        if v == iv_id || func.value_type(v) != kind.scalar_ty() {
            return None;
        }
        if !col.invariant_scalars.contains(&v) {
            col.invariant_scalars.push(v);
        }
        return Some(());
    }
    let node = func.node(v)?;
    if node.op == OpCode::LoadRaw {
        let expected_ta = match kind {
            WasmSimdKind::F64x2 => crate::value::TypedArrayKind::Float64,
            WasmSimdKind::I32x4 => crate::value::TypedArrayKind::Int32,
        };
        if node.operands().len() != 2
            || node.operands()[1] != iv_id
            || node.ty != kind.scalar_ty()
            || func.load_raw_kind(v) != Some(expected_ta)
        {
            return None;
        }
        let base = node.operands()[0];
        if col.body_set.contains(&base)
            || !matches!(func.value_type(base), IrType::Val | IrType::Ptr(_))
        {
            return None;
        }
        if !col.src_bases.contains(&base) {
            col.src_bases.push(base);
        }
        col.order.push(v);
        return Some(());
    }
    if kind == WasmSimdKind::I32x4 {
        if let Some((mul_id, fx_id, fy_id, x, y)) =
            match_i26_f64_mul_to_int32(func, v, col.body_set)
        {
            col.visited.insert(mul_id);
            col.visited.insert(fx_id);
            col.visited.insert(fy_id);
            collect_vec_dag(func, x, (iv_id, kind), col)?;
            collect_vec_dag(func, y, (iv_id, kind), col)?;
            col.i26_f64_muls.insert(v, (x, y));
            col.order.push(v);
            return Some(());
        }
    }
    if !is_vec_op_supported(func, v, kind) {
        return None;
    }
    for &op in node.operands() {
        collect_vec_dag(func, op, (iv_id, kind), col)?;
    }
    col.order.push(v);
    Some(())
}

/// Emits the `v128` SIMD vector pre-loop for `plan`, advancing `iv` in strides of `lanes` and
/// leaving the scalar remainder loop to finish any trailing elements.
pub(super) fn emit_wasm_simd_prologue(
    f: &mut Function,
    ctx: &mut WasmEmitCtx<'_>,
    plan: &WasmSimdPlan,
) -> Result<(), BackendError> {
    match plan {
        WasmSimdPlan::Elementwise(p) => emit_elementwise_prologue(f, ctx, p),
        WasmSimdPlan::I32x4SumReduction(p) => emit_reduction_prologue(f, ctx, p),
    }
}

/// Validates that `base_iv` is a non-null `TypedArray` matching `expected_shape` with
/// `limit <= base.len`, branching to outer `skip_simd` block (depth 0) on any miss so the scalar
/// loop preserves exact JS error/bail semantics, then loads `ObjHeader::slots` into a `u32` local.
fn emit_guarded_base_slots(
    f: &mut Function,
    ctx: &mut WasmEmitCtx<'_>,
    base_iv: ValueId,
    limit_id: ValueId,
    expected_shape: u32,
) -> Result<u32, BackendError> {
    ctx.emit_val_get(f, base_iv)?;
    f.instruction(&Instruction::LocalTee(ctx.val_scratch_i64));
    f.instruction(&Instruction::I64Const(WASM_MIN_HEAP_PTR));
    f.instruction(&Instruction::I64LtU);
    f.instruction(&Instruction::LocalGet(ctx.val_scratch_i64));
    f.instruction(&Instruction::I64Const(u32::MAX as i64));
    f.instruction(&Instruction::I64GtU);
    f.instruction(&Instruction::I32Or);
    f.instruction(&Instruction::BrIf(0));

    let ptr32 = ctx.scratch_ptr_i32;
    f.instruction(&Instruction::LocalGet(ctx.val_scratch_i64));
    f.instruction(&Instruction::I32WrapI64);
    f.instruction(&Instruction::LocalTee(ptr32));
    f.instruction(&Instruction::I32Load(mem_arg(OBJ_SHAPE_OFF, 2)));
    f.instruction(&Instruction::I32Const(expected_shape as i32));
    f.instruction(&Instruction::I32Ne);
    f.instruction(&Instruction::BrIf(0));

    ctx.emit_val_get(f, limit_id)?;
    f.instruction(&Instruction::LocalGet(ptr32));
    f.instruction(&Instruction::I32Load(mem_arg(OBJ_LEN_OFF, 2)));
    f.instruction(&Instruction::I32GtU);
    f.instruction(&Instruction::BrIf(0));

    let s_loc = ctx.alloc_tmp_i32();
    f.instruction(&Instruction::LocalGet(ptr32));
    f.instruction(&Instruction::I64Load(mem_arg(OBJ_SLOTS_OFF, 3)));
    f.instruction(&Instruction::I32WrapI64);
    f.instruction(&Instruction::LocalSet(s_loc));
    Ok(s_loc)
}

struct HoistedSimdLocals {
    src_slots: FxHashMap<ValueId, u32>,
    vec_locals: FxHashMap<ValueId, u32>,
}

fn hoist_src_slots_and_splats(
    f: &mut Function,
    ctx: &mut WasmEmitCtx<'_>,
    kind: WasmSimdKind,
    limit_id: ValueId,
    src_bases: &[ValueId],
    invariant_scalars: &[ValueId],
) -> Result<HoistedSimdLocals, BackendError> {
    let expected_shape = kind.expected_shape_id();
    let mut src_slots = FxHashMap::default();
    for &sb in src_bases {
        let s_loc = emit_guarded_base_slots(f, ctx, sb, limit_id, expected_shape)?;
        src_slots.insert(sb, s_loc);
    }
    let mut vec_locals = FxHashMap::default();
    for &sc in invariant_scalars {
        let v_loc = ctx.alloc_tmp_v128();
        ctx.emit_val_get(f, sc)?;
        match kind {
            WasmSimdKind::F64x2 => f.instruction(&Instruction::F64x2Splat),
            WasmSimdKind::I32x4 => f.instruction(&Instruction::I32x4Splat),
        };
        f.instruction(&Instruction::LocalSet(v_loc));
        vec_locals.insert(sc, v_loc);
    }
    Ok(HoistedSimdLocals { src_slots, vec_locals })
}

/// Emits signed-underflow-safe SIMD trip guard: branches to outer block (depth 0) if
/// `iv < 0 || limit < min_trip || iv > limit - min_trip`, ensuring `limit - iv >= min_trip > 0`,
/// and stores `vec_limit = limit - min_trip`.
/// For rotated (`do-while`) loops, `min_trip = lanes + 1` guarantees at least one scalar iteration
/// always remains for the do-while body.
fn emit_simd_trip_guard(
    f: &mut Function,
    ctx: &WasmEmitCtx<'_>,
    iv_loc: u32,
    limit_id: ValueId,
    min_trip: i32,
    vec_limit: u32,
) -> Result<(), BackendError> {
    f.instruction(&Instruction::LocalGet(iv_loc));
    f.instruction(&Instruction::I32Const(0));
    f.instruction(&Instruction::I32LtS);
    ctx.emit_val_get(f, limit_id)?;
    f.instruction(&Instruction::I32Const(min_trip));
    f.instruction(&Instruction::I32LtS);
    f.instruction(&Instruction::I32Or);
    f.instruction(&Instruction::BrIf(0));

    ctx.emit_val_get(f, limit_id)?;
    f.instruction(&Instruction::I32Const(min_trip));
    f.instruction(&Instruction::I32Sub);
    f.instruction(&Instruction::LocalTee(vec_limit));
    f.instruction(&Instruction::LocalGet(iv_loc));
    f.instruction(&Instruction::I32LtS);
    f.instruction(&Instruction::BrIf(0));
    Ok(())
}

/// Pre-charges `limit - iv` (strictly positive after [`emit_simd_trip_guard`]) against
/// `loop_fuel_local` immediately before entering the SIMD `Loop`, after all base/overlap guards.
fn emit_simd_precharge_fuel(
    f: &mut Function,
    ctx: &WasmEmitCtx<'_>,
    iv_loc: u32,
    limit_id: ValueId,
) -> Result<(), BackendError> {
    if let Some(fl) = ctx.loop_fuel_local {
        let est_i32 = ctx.scratch_ptr_i32;
        ctx.emit_val_get(f, limit_id)?;
        f.instruction(&Instruction::LocalGet(iv_loc));
        f.instruction(&Instruction::I32Sub);
        f.instruction(&Instruction::LocalTee(est_i32));
        f.instruction(&Instruction::I32Const(0));
        f.instruction(&Instruction::I32LeS);
        f.instruction(&Instruction::LocalGet(est_i32));
        f.instruction(&Instruction::LocalGet(fl));
        f.instruction(&Instruction::I32GeS);
        f.instruction(&Instruction::I32Or);
        f.instruction(&Instruction::BrIf(0));
        f.instruction(&Instruction::LocalGet(fl));
        f.instruction(&Instruction::LocalGet(est_i32));
        f.instruction(&Instruction::I32Sub);
        f.instruction(&Instruction::LocalSet(fl));
    }
    Ok(())
}

fn emit_elementwise_prologue(
    f: &mut Function,
    ctx: &mut WasmEmitCtx<'_>,
    plan: &WasmSimdLoopPlan,
) -> Result<(), BackendError> {
    let iv_loc = ctx.val_local(plan.iv_id)?;
    let vec_limit = ctx.alloc_tmp_i32();
    let byte_off = ctx.alloc_tmp_i32();
    let min_trip = plan.kind.lanes() + i32::from(plan.is_rotated);

    f.instruction(&Instruction::Block(BlockType::Empty));
    emit_simd_trip_guard(f, ctx, iv_loc, plan.limit_id, min_trip, vec_limit)?;

    let dst_slots = emit_guarded_base_slots(
        f,
        ctx,
        plan.dst_base_id,
        plan.limit_id,
        plan.kind.expected_shape_id(),
    )?;
    let HoistedSimdLocals { src_slots: src_slot_locals, mut vec_locals } =
        hoist_src_slots_and_splats(
            f,
            ctx,
            plan.kind,
            plan.limit_id,
            &plan.src_bases,
            &plan.invariant_scalars,
        )?;
    // Runtime non-zero-offset pointer-overlap guard: fall through to scalar loop if any distinct
    // source buffer overlaps `dst` within `[0, limit << elem_shift)`.
    if plan.src_bases.iter().any(|&sb| sb != plan.dst_base_id) {
        let byte_len_u64 = ctx.alloc_tmp_i64();
        let dst_u64 = ctx.alloc_tmp_i64();
        let src_u64 = ctx.alloc_tmp_i64();
        ctx.emit_val_get(f, plan.limit_id)?;
        f.instruction(&Instruction::I64ExtendI32U);
        f.instruction(&Instruction::I64Const(i64::from(plan.kind.elem_shift())));
        f.instruction(&Instruction::I64Shl);
        f.instruction(&Instruction::LocalSet(byte_len_u64));
        f.instruction(&Instruction::LocalGet(dst_slots));
        f.instruction(&Instruction::I64ExtendI32U);
        f.instruction(&Instruction::LocalSet(dst_u64));
        for &src_base in &plan.src_bases {
            if src_base == plan.dst_base_id {
                continue;
            }
            let src_slots = src_slot_locals[&src_base];
            f.instruction(&Instruction::LocalGet(src_slots));
            f.instruction(&Instruction::I64ExtendI32U);
            f.instruction(&Instruction::LocalTee(src_u64));
            f.instruction(&Instruction::LocalGet(dst_u64));
            f.instruction(&Instruction::I64Ne);
            f.instruction(&Instruction::LocalGet(dst_u64));
            f.instruction(&Instruction::LocalGet(src_u64));
            f.instruction(&Instruction::LocalGet(byte_len_u64));
            f.instruction(&Instruction::I64Add);
            f.instruction(&Instruction::I64LtU);
            f.instruction(&Instruction::I32And);
            f.instruction(&Instruction::LocalGet(src_u64));
            f.instruction(&Instruction::LocalGet(dst_u64));
            f.instruction(&Instruction::LocalGet(byte_len_u64));
            f.instruction(&Instruction::I64Add);
            f.instruction(&Instruction::I64LtU);
            f.instruction(&Instruction::I32And);
            f.instruction(&Instruction::BrIf(0));
        }
    }
    for &v in &plan.expr_order {
        let v_loc = ctx.alloc_tmp_v128();
        vec_locals.insert(v, v_loc);
    }
    emit_simd_precharge_fuel(f, ctx, iv_loc, plan.limit_id)?;

    f.instruction(&Instruction::Loop(BlockType::Empty));
    f.instruction(&Instruction::LocalGet(iv_loc));
    f.instruction(&Instruction::LocalGet(vec_limit));
    f.instruction(&Instruction::I32GtS);
    f.instruction(&Instruction::BrIf(1));

    f.instruction(&Instruction::LocalGet(iv_loc));
    f.instruction(&Instruction::I32Const(plan.kind.elem_shift()));
    f.instruction(&Instruction::I32Shl);
    f.instruction(&Instruction::LocalSet(byte_off));

    for &v in &plan.expr_order {
        emit_vec_node(f, ctx, (plan.kind, v, byte_off), &src_slot_locals, &vec_locals, None)?;
        f.instruction(&Instruction::LocalSet(vec_locals[&v]));
    }

    let store_vec = *vec_locals
        .get(&plan.store_val_id)
        .ok_or(BackendError::UnsupportedShape("wasm simd: missing store vector local"))?;
    f.instruction(&Instruction::LocalGet(dst_slots));
    f.instruction(&Instruction::LocalGet(byte_off));
    f.instruction(&Instruction::I32Add);
    f.instruction(&Instruction::LocalGet(store_vec));
    f.instruction(&Instruction::V128Store(mem_arg(0, 2)));

    f.instruction(&Instruction::LocalGet(iv_loc));
    f.instruction(&Instruction::I32Const(plan.kind.lanes()));
    f.instruction(&Instruction::I32Add);
    f.instruction(&Instruction::LocalSet(iv_loc));
    f.instruction(&Instruction::Br(0));
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::End);
    Ok(())
}

fn emit_reduction_prologue(
    f: &mut Function,
    ctx: &mut WasmEmitCtx<'_>,
    plan: &WasmSimdReductionPlan,
) -> Result<(), BackendError> {
    let iv_loc = ctx.val_local(plan.iv_id)?;
    let acc_loc = ctx.val_local(plan.acc_id)?;
    let vec_limit = ctx.alloc_tmp_i32();
    let byte_off = ctx.alloc_tmp_i32();
    let vec_acc = ctx.alloc_tmp_v128();
    let min_trip = WasmSimdKind::I32x4.lanes() + i32::from(plan.is_rotated);

    f.instruction(&Instruction::Block(BlockType::Empty));
    emit_simd_trip_guard(f, ctx, iv_loc, plan.limit_id, min_trip, vec_limit)?;

    let HoistedSimdLocals { src_slots: src_slot_locals, mut vec_locals } =
        hoist_src_slots_and_splats(
            f,
            ctx,
            WasmSimdKind::I32x4,
            plan.limit_id,
            &plan.src_bases,
            &plan.invariant_scalars,
        )?;
    for &v in &plan.expr_order {
        let v_loc = ctx.alloc_tmp_v128();
        vec_locals.insert(v, v_loc);
    }
    emit_simd_precharge_fuel(f, ctx, iv_loc, plan.limit_id)?;

    f.instruction(&Instruction::I32Const(0));
    f.instruction(&Instruction::I32x4Splat);
    f.instruction(&Instruction::LocalSet(vec_acc));

    f.instruction(&Instruction::Block(BlockType::Empty));
    f.instruction(&Instruction::Loop(BlockType::Empty));
    f.instruction(&Instruction::LocalGet(iv_loc));
    f.instruction(&Instruction::LocalGet(vec_limit));
    f.instruction(&Instruction::I32GtS);
    f.instruction(&Instruction::BrIf(1));

    f.instruction(&Instruction::LocalGet(iv_loc));
    f.instruction(&Instruction::I32Const(WasmSimdKind::I32x4.elem_shift()));
    f.instruction(&Instruction::I32Shl);
    f.instruction(&Instruction::LocalSet(byte_off));

    for &v in &plan.expr_order {
        emit_vec_node(
            f,
            ctx,
            (WasmSimdKind::I32x4, v, byte_off),
            &src_slot_locals,
            &vec_locals,
            Some(&plan.i26_f64_muls),
        )?;
        f.instruction(&Instruction::LocalSet(vec_locals[&v]));
    }

    let term_vec = *vec_locals
        .get(&plan.term_val_id)
        .ok_or(BackendError::UnsupportedShape("wasm simd: missing reduction term vector"))?;
    f.instruction(&Instruction::LocalGet(vec_acc));
    f.instruction(&Instruction::LocalGet(term_vec));
    f.instruction(&Instruction::I32x4Add);
    f.instruction(&Instruction::LocalSet(vec_acc));

    f.instruction(&Instruction::LocalGet(iv_loc));
    f.instruction(&Instruction::I32Const(WasmSimdKind::I32x4.lanes()));
    f.instruction(&Instruction::I32Add);
    f.instruction(&Instruction::LocalSet(iv_loc));
    f.instruction(&Instruction::Br(0));
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::End);

    // Horizontal wrapping 4-lane sum: `acc += lane0 + lane1 + lane2 + lane3`.
    f.instruction(&Instruction::LocalGet(acc_loc));
    for lane in 0..4u8 {
        f.instruction(&Instruction::LocalGet(vec_acc));
        f.instruction(&Instruction::I32x4ExtractLane(lane));
        f.instruction(&Instruction::I32Add);
    }
    f.instruction(&Instruction::LocalSet(acc_loc));
    f.instruction(&Instruction::End);
    Ok(())
}

fn emit_vec_operand(
    f: &mut Function,
    ctx: &WasmEmitCtx<'_>,
    kind: WasmSimdKind,
    v: ValueId,
    vec_locals: &FxHashMap<ValueId, u32>,
) -> Result<(), BackendError> {
    if let Some(&vl) = vec_locals.get(&v) {
        f.instruction(&Instruction::LocalGet(vl));
        return Ok(());
    }
    ctx.emit_val_get(f, v)?;
    match kind {
        WasmSimdKind::F64x2 => f.instruction(&Instruction::F64x2Splat),
        WasmSimdKind::I32x4 => f.instruction(&Instruction::I32x4Splat),
    };
    Ok(())
}

fn emit_vec_node(
    f: &mut Function,
    ctx: &WasmEmitCtx<'_>,
    (kind, v, byte_off): (WasmSimdKind, ValueId, u32),
    src_slot_locals: &FxHashMap<ValueId, u32>,
    vec_locals: &FxHashMap<ValueId, u32>,
    i26_f64_muls: Option<&FxHashMap<ValueId, (ValueId, ValueId)>>,
) -> Result<(), BackendError> {
    if let Some(&(lx, ry)) = i26_f64_muls.and_then(|m| m.get(&v)) {
        // Guard both operands in `[-2^26, 2^26 - 1]` so `|x * y| < 2^52 < 2^53` (zero IEEE-754
        // `f64` rounding): `((v + (1 << 26)) >>u 27) != 0` breaks out to the inner reduction
        // epilogue (`BrIf(1)`), flushing `vec_acc` so the scalar loop handles the failing chunk.
        const I26_BIAS: i32 = 1 << 26;
        emit_vec_operand(f, ctx, kind, lx, vec_locals)?;
        f.instruction(&Instruction::I32Const(I26_BIAS));
        f.instruction(&Instruction::I32x4Splat);
        f.instruction(&Instruction::I32x4Add);
        f.instruction(&Instruction::I32Const(27));
        f.instruction(&Instruction::I32x4ShrU);
        emit_vec_operand(f, ctx, kind, ry, vec_locals)?;
        f.instruction(&Instruction::I32Const(I26_BIAS));
        f.instruction(&Instruction::I32x4Splat);
        f.instruction(&Instruction::I32x4Add);
        f.instruction(&Instruction::I32Const(27));
        f.instruction(&Instruction::I32x4ShrU);
        f.instruction(&Instruction::V128Or);
        f.instruction(&Instruction::V128AnyTrue);
        f.instruction(&Instruction::BrIf(1));

        emit_vec_operand(f, ctx, kind, lx, vec_locals)?;
        emit_vec_operand(f, ctx, kind, ry, vec_locals)?;
        f.instruction(&Instruction::I32x4Mul);
        return Ok(());
    }
    let node =
        ctx.func.node(v).ok_or(BackendError::UnsupportedShape("wasm simd: missing IR node"))?;
    match node.op {
        OpCode::LoadRaw => {
            let base = node.operands()[0];
            let slots = *src_slot_locals
                .get(&base)
                .ok_or(BackendError::UnsupportedShape("wasm simd: missing src slots"))?;
            f.instruction(&Instruction::LocalGet(slots));
            f.instruction(&Instruction::LocalGet(byte_off));
            f.instruction(&Instruction::I32Add);
            f.instruction(&Instruction::V128Load(mem_arg(0, 2)));
        }
        OpCode::ConstF64 => {
            let Some(ConstValue::F64(c)) = ctx.func.const_value(v) else {
                return Err(BackendError::UnsupportedShape("wasm simd: ConstF64 missing imm"));
            };
            f.instruction(&Instruction::F64Const(c.into()));
            f.instruction(&Instruction::F64x2Splat);
        }
        OpCode::ConstI32 => {
            let Some(ConstValue::I32(c)) = ctx.func.const_value(v) else {
                return Err(BackendError::UnsupportedShape("wasm simd: ConstI32 missing imm"));
            };
            f.instruction(&Instruction::I32Const(c));
            f.instruction(&Instruction::I32x4Splat);
        }
        OpCode::NegF64 | OpCode::AbsF64 | OpCode::SqrtF64 => {
            emit_vec_operand(f, ctx, kind, node.operands()[0], vec_locals)?;
            let inst = match node.op {
                OpCode::NegF64 => Instruction::F64x2Neg,
                OpCode::AbsF64 => Instruction::F64x2Abs,
                _ => Instruction::F64x2Sqrt,
            };
            f.instruction(&inst);
        }
        _ => {
            emit_vec_operand(f, ctx, kind, node.operands()[0], vec_locals)?;
            emit_vec_operand(f, ctx, kind, node.operands()[1], vec_locals)?;
            let inst = match (kind, node.op) {
                (WasmSimdKind::F64x2, OpCode::AddF64) => Instruction::F64x2Add,
                (WasmSimdKind::F64x2, OpCode::SubF64) => Instruction::F64x2Sub,
                (WasmSimdKind::F64x2, OpCode::MulF64) => Instruction::F64x2Mul,
                (WasmSimdKind::F64x2, OpCode::DivF64) => Instruction::F64x2Div,
                (WasmSimdKind::I32x4, OpCode::AddI32 | OpCode::AddI32Ovf) => Instruction::I32x4Add,
                (WasmSimdKind::I32x4, OpCode::SubI32 | OpCode::SubI32Ovf) => Instruction::I32x4Sub,
                (WasmSimdKind::I32x4, OpCode::MulI32 | OpCode::MulI32Ovf) => Instruction::I32x4Mul,
                (WasmSimdKind::I32x4, OpCode::BitAndI32) => Instruction::V128And,
                (WasmSimdKind::I32x4, OpCode::BitOrI32) => Instruction::V128Or,
                (WasmSimdKind::I32x4, OpCode::BitXorI32) => Instruction::V128Xor,
                _ => return Err(BackendError::UnsupportedOp(node.op)),
            };
            f.instruction(&inst);
        }
    }
    Ok(())
}
