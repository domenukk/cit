//! Raw `TypedArray` element address computation and adjacent SIMD lane coalescing.

use super::lower_field_ic::get_or_load_obj_slots;
use super::*;

fn decompose_index_key(func: &IrFunction, idx_iv: ValueId) -> Option<(Option<ValueId>, i32)> {
    if let Some(ConstValue::I32(c)) = func.const_value(idx_iv) {
        return (0..=65_532).contains(&c).then_some((None, c));
    }
    if let Some(node) = func.node(idx_iv) {
        let non_wrapping = node.op == OpCode::AddI32Ovf
            || (node.op == OpCode::AddI32 && func.is_overflow_proven(idx_iv));
        if non_wrapping && node.operands().len() == 2 {
            let (a, b) = (node.operands()[0], node.operands()[1]);
            if let Some(ConstValue::I32(c)) = func.const_value(b) {
                if (0..=65_532).contains(&c) && crate::jit::opt::cse::is_known_non_negative(func, a)
                {
                    return Some((Some(a), c));
                }
            }
            if let Some(ConstValue::I32(c)) = func.const_value(a) {
                if (0..=65_532).contains(&c) && crate::jit::opt::cse::is_known_non_negative(func, b)
                {
                    return Some((Some(b), c));
                }
            }
        }
    }
    if crate::jit::opt::cse::is_known_non_negative(func, idx_iv) {
        return Some((Some(idx_iv), 0));
    }
    None
}

fn inst_blocks_simd_hoist(func: &IrFunction, iv: ValueId, node: &crate::jit::ir::Node) -> bool {
    if effect_of(node.op) >= Effect::WritesMem {
        return true;
    }
    match node.op {
        OpCode::AddI32Ovf | OpCode::SubI32Ovf | OpCode::MulI32Ovf => !func.is_overflow_proven(iv),
        OpCode::Load | OpCode::LoadRaw => {
            !func.is_bounds_proven(iv)
                || !func.is_shape_proven(iv)
                || !func.is_receiver_non_null_proven(iv)
        }
        OpCode::GetField | OpCode::ArrayLen => {
            !func.is_shape_proven(iv) || !func.is_receiver_non_null_proven(iv)
        }
        OpCode::ToNumberVal | OpCode::ToBoolVal | OpCode::ToPrimitiveVal => true,
        _ => false,
    }
}

fn find_adjacent_load_raw_f64(
    func: &IrFunction,
    current_iv: ValueId,
    base: ValueId,
    target_key: (Option<ValueId>, i32),
) -> Option<ValueId> {
    for b in func.blocks() {
        if let Some(pos) = b.insts.iter().position(|&x| x == current_iv) {
            for &next_iv in &b.insts[pos + 1..] {
                let Some(node) = func.node(next_iv) else {
                    continue;
                };
                if node.op == OpCode::LoadRaw
                    && node.operands().len() >= 2
                    && node.operands()[0] == base
                    && func.load_raw_kind(next_iv) == Some(crate::value::TypedArrayKind::Float64)
                    && decompose_index_key(func, node.operands()[1]) == Some(target_key)
                {
                    return Some(next_iv);
                }
                if inst_blocks_simd_hoist(func, next_iv, node) {
                    return None;
                }
            }
            return None;
        }
    }
    None
}

fn find_adjacent_loads_raw_i32(
    func: &IrFunction,
    current_iv: ValueId,
    base: ValueId,
    (base_idx, c): (Option<ValueId>, i32),
) -> Option<[ValueId; 3]> {
    for b in func.blocks() {
        if let Some(pos) = b.insts.iter().position(|&x| x == current_iv) {
            let mut found1 = None;
            let mut found2 = None;
            let mut found3 = None;
            for &next_iv in &b.insts[pos + 1..] {
                let Some(node) = func.node(next_iv) else {
                    continue;
                };
                if node.op == OpCode::LoadRaw
                    && node.operands().len() >= 2
                    && node.operands()[0] == base
                    && func.load_raw_kind(next_iv) == Some(crate::value::TypedArrayKind::Int32)
                {
                    if let Some((b_k, idx)) = decompose_index_key(func, node.operands()[1]) {
                        if b_k == base_idx {
                            if idx == c + 1 && found1.is_none() {
                                found1 = Some(next_iv);
                                continue;
                            } else if idx == c + 2 && found2.is_none() {
                                found2 = Some(next_iv);
                                continue;
                            } else if idx == c + 3 && found3.is_none() {
                                found3 = Some(next_iv);
                                continue;
                            }
                        }
                    }
                }
                if inst_blocks_simd_hoist(func, next_iv, node) {
                    return None;
                }
            }
            if let (Some(f1), Some(f2), Some(f3)) = (found1, found2, found3) {
                return Some([f1, f2, f3]);
            }
            return None;
        }
    }
    None
}

pub(super) fn compute_raw_elem_addr(
    b: &mut FunctionBuilder,
    cache: &mut BlockCache,
    func: &IrFunction,
    obj_ptr: Value,
    idx_iv: ValueId,
    idx: Value,
    elem_size: u8,
) -> (Value, i32) {
    let ptr_ty = b.func.dfg.value_type(obj_ptr);
    let slots_ptr = get_or_load_obj_slots(b, cache, obj_ptr, ptr_ty);
    match func.const_value(idx_iv) {
        Some(ConstValue::I32(c)) if (0..=65_536).contains(&c) => {
            let offset = c * (elem_size as i32);
            (slots_ptr, offset)
        }
        _ => {
            let elem_size_u32 = elem_size as u32;
            if let Some(&cached_base) = cache.raw_elem_bases.get(&(slots_ptr, idx, elem_size_u32)) {
                (cached_base, 0)
            } else {
                let idx_i64 = b.ins().uextend(ptr_ty, idx);
                let elem_offset = match elem_size {
                    8 => b.ins().ishl_imm_u(idx_i64, 3),
                    4 => b.ins().ishl_imm_u(idx_i64, 2),
                    2 => b.ins().ishl_imm_u(idx_i64, 1),
                    1 => idx_i64,
                    _ => b.ins().imul_imm_s(idx_i64, i64::from(elem_size)),
                };
                let base = b.ins().iadd(slots_ptr, elem_offset);
                cache.raw_elem_bases.insert((slots_ptr, idx, elem_size_u32), base);
                (base, 0)
            }
        }
    }
}

pub(super) fn try_lower_simd_adjacent_load_raw(
    b: &mut FunctionBuilder,
    vals: &mut FxHashMap<u32, Value>,
    cache: &mut BlockCache,
    func: &IrFunction,
    iv: ValueId,
    access: (ValueId, ValueId, crate::value::TypedArrayKind),
    addr_and_flags: (Value, i32, MemFlagsData),
) -> bool {
    use crate::jit::simd_opt::SimdLoopOptimizer;
    use crate::value::TypedArrayKind;
    if crate::jit::slh::is_enabled() {
        return false;
    }
    let (base_iv, idx_iv, kind) = access;
    let (elem_base, elem_base_offset, mem_flags) = addr_and_flags;
    let Some((base_idx_opt, c)) = decompose_index_key(func, idx_iv) else {
        return false;
    };
    let aligned_pair = base_idx_opt.is_some() || (c >= 0 && c % 2 == 0);
    let aligned_quad = base_idx_opt.is_some() || (c >= 0 && c % 4 == 0);
    let unaligned_flags = mem_flags.with_aligned(false);
    if kind == TypedArrayKind::Float64 && c >= 0 && aligned_pair {
        if let Some(adj_iv) = find_adjacent_load_raw_f64(func, iv, base_iv, (base_idx_opt, c + 1)) {
            if func.is_bounds_proven(iv) && func.is_bounds_proven(adj_iv) {
                let (val0, val1) = SimdLoopOptimizer::emit_f64x2_load_pair(
                    b,
                    unaligned_flags,
                    elem_base,
                    elem_base_offset,
                );
                vals.insert(iv.0, val0);
                cache.preloaded_lanes.insert(adj_iv, val1);
                return true;
            }
        }
    } else if kind == TypedArrayKind::Int32 && c >= 0 && aligned_quad {
        if let Some([f1, f2, f3]) =
            find_adjacent_loads_raw_i32(func, iv, base_iv, (base_idx_opt, c))
        {
            if func.is_bounds_proven(iv)
                && func.is_bounds_proven(f1)
                && func.is_bounds_proven(f2)
                && func.is_bounds_proven(f3)
            {
                let [val0, val1, val2, val3] = SimdLoopOptimizer::emit_i32x4_load_quad(
                    b,
                    unaligned_flags,
                    elem_base,
                    elem_base_offset,
                );
                vals.insert(iv.0, val0);
                cache.preloaded_lanes.insert(f1, val1);
                cache.preloaded_lanes.insert(f2, val2);
                cache.preloaded_lanes.insert(f3, val3);
                return true;
            }
        }
    }
    false
}
