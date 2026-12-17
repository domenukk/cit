//! Branchless 1-level diamond and 1-arm triangle if-conversion for the Tier-2
//! Cranelift backend (`boajit::jit::backend::cranelift::if_convert`).

use super::lower_call_and_isa::lower_inst;
use super::lower_heap::*;
use super::lower_numeric::*;
use super::lower_raw_simd::compute_raw_elem_addr;
use super::*;

const MAX_DIAMOND_SPECULATE_INSTS: usize = 6;

#[derive(Clone, Copy, PartialEq, Eq)]
enum ArmExitShape {
    Jump {
        target: crate::jit::ir::BlockId,
        arity: usize,
    },
    Brif {
        then_target: crate::jit::ir::BlockId,
        then_arity: usize,
        else_target: crate::jit::ir::BlockId,
        else_arity: usize,
    },
}

enum EvaluatedExit {
    Jump {
        target: crate::jit::ir::BlockId,
        args: Vec<Value>,
    },
    Brif {
        cond: Value,
        then_target: crate::jit::ir::BlockId,
        then_args: Vec<Value>,
        else_target: crate::jit::ir::BlockId,
        else_args: Vec<Value>,
    },
}

struct CondOverwriteSpec {
    in_then: bool,
    store_iv: ValueId,
    base_iv: ValueId,
    idx_iv: ValueId,
    load_iv: ValueId,
    store_val_iv: ValueId,
    elem_ty: IrType,
    raw_kind: Option<crate::value::TypedArrayKind>,
}

fn is_pure_speculatable_clif_inst(func: &IrFunction, inst: ValueId) -> bool {
    let Some(node) = func.node(inst) else { return false };
    if effect_of(node.op) != Effect::Pure {
        return false;
    }
    match node.op {
        OpCode::AddI32Ovf | OpCode::SubI32Ovf | OpCode::MulI32Ovf => func.is_overflow_proven(inst),
        OpCode::ModF64 => match_fast_mod_f64_i32(func, inst).is_some(),
        _ => true,
    }
}

fn normalize_i8_bool(b: &mut FunctionBuilder, v: Value) -> Value {
    if b.func.dfg.value_type(v) == types::I8 {
        b.ins().uextend(types::I32, v)
    } else {
        v
    }
}

fn resolve_value_slice(
    b: &mut FunctionBuilder,
    map: &FxHashMap<u32, Value>,
    ids: &[ValueId],
) -> Option<Vec<Value>> {
    let mut out = Vec::with_capacity(ids.len());
    for &iv in ids {
        let v = value_of(map, iv).ok()?;
        out.push(normalize_i8_bool(b, v));
    }
    Some(out)
}

fn select_value_vecs(
    b: &mut FunctionBuilder,
    cond_val: Value,
    tvs: &[Value],
    evs: &[Value],
) -> Option<Vec<Value>> {
    if tvs.len() != evs.len() {
        return None;
    }
    let mut out = Vec::with_capacity(tvs.len());
    for (&tv, &ev) in tvs.iter().zip(evs.iter()) {
        if b.func.dfg.value_type(tv) != b.func.dfg.value_type(ev) {
            return None;
        }
        out.push(if tv == ev { tv } else { b.ins().select(cond_val, tv, ev) });
    }
    Some(out)
}

fn select_merged_block_args(
    b: &mut FunctionBuilder,
    cond_val: Value,
    then_vals: &FxHashMap<u32, Value>,
    else_vals: &FxHashMap<u32, Value>,
    ta_slice: &[ValueId],
    ea_slice: &[ValueId],
) -> Option<Vec<BlockArg>> {
    let tvs = resolve_value_slice(b, then_vals, ta_slice)?;
    let evs = resolve_value_slice(b, else_vals, ea_slice)?;
    let merged = select_value_vecs(b, cond_val, &tvs, &evs)?;
    Some(merged.into_iter().map(BlockArg::Value).collect())
}

fn find_matching_overwrite_load(
    func: &IrFunction,
    cur_block: crate::jit::ir::BlockId,
    base_iv: ValueId,
    idx_iv: ValueId,
    elem_ty: IrType,
    raw_kind: Option<crate::value::TypedArrayKind>,
) -> Option<ValueId> {
    for &iv in func.block(cur_block).insts().iter().rev() {
        let node = func.node(iv)?;
        let matches_load = match raw_kind {
            None => {
                node.op == OpCode::Load
                    && node.ty == elem_ty
                    && node.operands() == [base_iv, idx_iv]
                    && func.is_bounds_proven(iv)
                    && func.is_shape_proven(iv)
            }
            Some(kind) => {
                node.op == OpCode::LoadRaw
                    && node.ty == elem_ty
                    && func.load_raw_kind(iv) == Some(kind)
                    && node.operands() == [base_iv, idx_iv]
                    && func.is_bounds_proven(iv)
                    && func.is_shape_proven(iv)
            }
        };
        if matches_load {
            return Some(iv);
        }
        if effect_of(node.op) >= Effect::WritesMem {
            return None;
        }
    }
    None
}

fn build_single_cond_overwrite_spec(
    func: &IrFunction,
    cur_block: crate::jit::ir::BlockId,
    in_then: bool,
    store_iv: ValueId,
) -> Option<CondOverwriteSpec> {
    let snode = func.node(store_iv)?;
    let sops = snode.operands();
    if sops.len() != 3
        || !func.is_bounds_proven(store_iv)
        || !func.is_shape_proven(store_iv)
        || !(func.is_non_null_proven(store_iv) || func.is_value_non_null_proven(sops[0]))
    {
        return None;
    }
    let raw_kind = match snode.op {
        OpCode::Store if matches!(snode.ty, IrType::I32 | IrType::F64 | IrType::Bool) => None,
        OpCode::StoreRaw => {
            let kind = func.store_raw_kind(store_iv)?;
            if !kind.is_lossless_roundtrip_store() {
                return None;
            }
            Some(kind)
        }
        _ => return None,
    };
    let load_iv =
        find_matching_overwrite_load(func, cur_block, sops[0], sops[1], snode.ty, raw_kind)?;
    Some(CondOverwriteSpec {
        in_then,
        store_iv,
        base_iv: sops[0],
        idx_iv: sops[1],
        load_iv,
        store_val_iv: sops[2],
        elem_ty: snode.ty,
        raw_kind,
    })
}

fn emit_i32_minmax_or_select(
    b: &mut FunctionBuilder,
    func: &IrFunction,
    cond_id: ValueId,
    cond_val: Value,
    vals: &FxHashMap<u32, Value>,
    tv: Value,
    fv: Value,
) -> Value {
    if tv == fv {
        return tv;
    }
    // Only apply integer smin/smax on I32 values; F64 always uses bit-exact `select` so `-0.0`
    // sign bits and `NaN` payloads are preserved verbatim.
    if b.func.dfg.value_type(tv) == types::I32 {
        if let Some(cn) = func.node(cond_id) {
            let ops = cn.operands();
            if ops.len() == 2 {
                if let (Ok(lhs), Ok(rhs)) = (value_of(vals, ops[0]), value_of(vals, ops[1])) {
                    if b.func.dfg.value_type(lhs) == types::I32
                        && b.func.dfg.value_type(rhs) == types::I32
                    {
                        match cn.op {
                            OpCode::CmpGtI32 | OpCode::CmpGeI32 => {
                                if tv == lhs && fv == rhs {
                                    return b.ins().smax(lhs, rhs);
                                }
                                if tv == rhs && fv == lhs {
                                    return b.ins().smin(lhs, rhs);
                                }
                            }
                            OpCode::CmpLtI32 | OpCode::CmpLeI32 => {
                                if tv == lhs && fv == rhs {
                                    return b.ins().smin(lhs, rhs);
                                }
                                if tv == rhs && fv == lhs {
                                    return b.ins().smax(lhs, rhs);
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
    }
    b.ins().select(cond_val, tv, fv)
}

fn match_arm_cond_overwrite(
    func: &IrFunction,
    cur_block: crate::jit::ir::BlockId,
    tb_insts: &[ValueId],
    eb_insts: &[ValueId],
) -> Option<Vec<CondOverwriteSpec>> {
    if crate::jit::slh::is_enabled() {
        return None;
    }
    let tb_non_pure: Vec<ValueId> =
        tb_insts.iter().copied().filter(|&i| !is_pure_speculatable_clif_inst(func, i)).collect();
    let eb_non_pure: Vec<ValueId> =
        eb_insts.iter().copied().filter(|&i| !is_pure_speculatable_clif_inst(func, i)).collect();
    let (in_then, stores) = match (tb_non_pure.as_slice(), eb_non_pure.as_slice()) {
        (s @ ([_] | [_, _]), []) => (true, s),
        ([], s @ ([_] | [_, _])) => (false, s),
        _ => return None,
    };
    match stores {
        [s1] => Some(vec![build_single_cond_overwrite_spec(func, cur_block, in_then, *s1)?]),
        [s1, s2] => {
            let sp1 = build_single_cond_overwrite_spec(func, cur_block, in_then, *s1)?;
            let sp2 = build_single_cond_overwrite_spec(func, cur_block, in_then, *s2)?;
            if sp1.base_iv != sp2.base_iv
                || sp1.idx_iv == sp2.idx_iv
                || sp1.elem_ty != sp2.elem_ty
                || sp1.raw_kind != sp2.raw_kind
            {
                return None;
            }
            Some(vec![sp1, sp2])
        }
        _ => None,
    }
}

fn can_emit_cond_overwrite_store(
    b: &mut FunctionBuilder,
    base_vals: &FxHashMap<u32, Value>,
    arm_vals: &FxHashMap<u32, Value>,
    spec: &CondOverwriteSpec,
) -> Option<(Value, Value, Value, Value)> {
    let obj_ptr = value_of(base_vals, spec.base_iv).ok()?;
    let idx = value_of(base_vals, spec.idx_iv).ok()?;
    let old_v = normalize_i8_bool(b, value_of(base_vals, spec.load_iv).ok()?);
    let new_v = normalize_i8_bool(b, value_of(arm_vals, spec.store_val_iv).ok()?);
    if b.func.dfg.value_type(old_v) != b.func.dfg.value_type(new_v) {
        return None;
    }
    if spec.raw_kind.is_none() {
        super::super::expected_value_tag(spec.elem_ty).ok()?;
    }
    Some((obj_ptr, idx, old_v, new_v))
}

fn emit_cond_overwrite_store(
    b: &mut FunctionBuilder,
    func: &IrFunction,
    (cond_id, cond_val): (ValueId, Value),
    base_vals: &FxHashMap<u32, Value>,
    arm_vals: &FxHashMap<u32, Value>,
    spec: &CondOverwriteSpec,
    cache: &mut BlockCache,
) -> bool {
    let Some((obj_ptr, idx, old_v, new_v)) =
        can_emit_cond_overwrite_store(b, base_vals, arm_vals, spec)
    else {
        return false;
    };
    let (tv, fv) = if spec.in_then { (new_v, old_v) } else { (old_v, new_v) };
    let chosen = emit_i32_minmax_or_select(b, func, cond_id, cond_val, base_vals, tv, fv);
    let origin = func.resolve_origin_alloc(spec.base_iv).unwrap_or(spec.base_iv);
    let base_flags = super::stack_alloc_mem_flags(b, func, origin, true);
    let mem_flags =
        if spec.raw_kind.is_some() { base_flags.with_aligned(false) } else { base_flags };
    if let Some(kind) = spec.raw_kind {
        let elem_size = kind.elem_size_u8();
        let (elem_base, elem_off) =
            compute_raw_elem_addr(b, cache, func, obj_ptr, spec.idx_iv, idx, elem_size);
        match kind {
            crate::value::TypedArrayKind::Float64 | crate::value::TypedArrayKind::Int32 => {
                b.ins().store(mem_flags, chosen, elem_base, elem_off);
            }
            _ => return false,
        }
        return true;
    }
    let inline_slots = true;
    let packed_stride = super::packed_scalar_stack_stride(func, origin);
    let slot_stride = packed_stride.map_or(crate::value::ObjHeader::SLOT_STRIDE, usize::from);
    let (elem_base, elem_off) = compute_boxed_elem_addr(
        b,
        cache,
        func,
        obj_ptr,
        spec.idx_iv,
        idx,
        (inline_slots, slot_stride),
    );
    if packed_stride.is_none() && !is_alloc_homogeneously_typed(func, origin, spec.elem_ty) {
        let Ok(tag) = super::super::expected_value_tag(spec.elem_ty) else {
            return false;
        };
        let tag_v = b.ins().iconst(types::I32, i64::from(tag));
        b.ins().store(mem_flags, tag_v, elem_base, elem_off + JitValue::TAG_OFFSET as i32);
    }
    let payload_off = if packed_stride.is_some() { 0 } else { JitValue::PAYLOAD_OFFSET as i32 };
    b.ins().store(mem_flags, chosen, elem_base, elem_off + payload_off);
    true
}

fn inspect_pure_arm_shape(
    func: &IrFunction,
    blk_id: crate::jit::ir::BlockId,
) -> Option<ArmExitShape> {
    let blk = func.block(blk_id);
    if !blk.params.is_empty()
        || blk.insts.len() > MAX_DIAMOND_SPECULATE_INSTS
        || !blk.insts.iter().all(|&i| is_pure_speculatable_clif_inst(func, i))
    {
        return None;
    }
    match &blk.term {
        Terminator::Jump { target, args } => {
            Some(ArmExitShape::Jump { target: *target, arity: args.len() })
        }
        Terminator::Brif { then_block, then_args, else_block, else_args, .. } => {
            Some(ArmExitShape::Brif {
                then_target: *then_block,
                then_arity: then_args.len(),
                else_target: *else_block,
                else_arity: else_args.len(),
            })
        }
        _ => None,
    }
}

fn eval_pure_arm(
    b: &mut FunctionBuilder,
    base_vals: &FxHashMap<u32, Value>,
    func: &IrFunction,
    blk_id: crate::jit::ir::BlockId,
) -> Option<EvaluatedExit> {
    let blk = func.block(blk_id);
    let dummy_ctx = LowerCtx {
        func,
        ptr_ty: types::I64,
        out_ret_ptr: None,
        nursery_state: None,
        nursery_regs: None,
        exec_budget: None,
        call_depth_val: None,
        loop_fuel_var: None,
    };
    let mut dummy_bail = None;
    let mut dummy_cache = BlockCache::default();
    let mut arm_vals = base_vals.clone();
    for &inst in &blk.insts {
        lower_inst(b, &mut arm_vals, inst, &mut dummy_bail, &mut dummy_cache, &dummy_ctx).ok()?;
    }
    match &blk.term {
        Terminator::Jump { target, args } => {
            let resolved = resolve_value_slice(b, &arm_vals, args)?;
            Some(EvaluatedExit::Jump { target: *target, args: resolved })
        }
        Terminator::Brif { cond, then_block, then_args, else_block, else_args } => {
            let mut c = value_of(&arm_vals, *cond).ok()?;
            if b.func.dfg.value_type(c) == types::I32 {
                c = b.ins().icmp_imm_s(IntCC::NotEqual, c, 0);
            }
            let r_ta = resolve_value_slice(b, &arm_vals, then_args)?;
            let r_ea = resolve_value_slice(b, &arm_vals, else_args)?;
            Some(EvaluatedExit::Brif {
                cond: c,
                then_target: *then_block,
                then_args: r_ta,
                else_target: *else_block,
                else_args: r_ea,
            })
        }
        _ => None,
    }
}

fn merge_evaluated_exits(
    b: &mut FunctionBuilder,
    cond_val: Value,
    t_exit: EvaluatedExit,
    e_exit: EvaluatedExit,
) -> Option<EvaluatedExit> {
    match (t_exit, e_exit) {
        (
            EvaluatedExit::Jump { target: t1, args: a1 },
            EvaluatedExit::Jump { target: t2, args: a2 },
        ) if t1 == t2 => {
            let merged = select_value_vecs(b, cond_val, &a1, &a2)?;
            Some(EvaluatedExit::Jump { target: t1, args: merged })
        }
        (
            EvaluatedExit::Brif {
                cond: c1,
                then_target: tt1,
                then_args: ta1,
                else_target: et1,
                else_args: ea1,
            },
            EvaluatedExit::Brif {
                cond: c2,
                then_target: tt2,
                then_args: ta2,
                else_target: et2,
                else_args: ea2,
            },
        ) if tt1 == tt2 && et1 == et2 => {
            let m_ta = select_value_vecs(b, cond_val, &ta1, &ta2)?;
            let m_ea = select_value_vecs(b, cond_val, &ea1, &ea2)?;
            let m_c = if c1 == c2 { c1 } else { b.ins().select(cond_val, c1, c2) };
            Some(EvaluatedExit::Brif {
                cond: m_c,
                then_target: tt1,
                then_args: m_ta,
                else_target: et1,
                else_args: m_ea,
            })
        }
        _ => None,
    }
}

fn emit_evaluated_exit(b: &mut FunctionBuilder, exit: EvaluatedExit, cl_blocks: &[ClifBlock]) {
    match exit {
        EvaluatedExit::Jump { target, args } => {
            let bargs: Vec<BlockArg> = args.into_iter().map(BlockArg::Value).collect();
            b.ins().jump(cl_blocks[target.0 as usize], &bargs);
        }
        EvaluatedExit::Brif { cond, then_target, then_args, else_target, else_args } => {
            let ta: Vec<BlockArg> = then_args.into_iter().map(BlockArg::Value).collect();
            let ea: Vec<BlockArg> = else_args.into_iter().map(BlockArg::Value).collect();
            b.ins().brif(
                cond,
                cl_blocks[then_target.0 as usize],
                &ta,
                cl_blocks[else_target.0 as usize],
                &ea,
            );
        }
    }
}

fn cond_proves_strictly_negative(
    func: &IrFunction,
    cond_id: ValueId,
    in_then: bool,
) -> Option<ValueId> {
    let cn = func.node(cond_id)?;
    let ops = cn.operands();
    if ops.len() != 2 {
        return None;
    }
    match (cn.op, in_then) {
        (OpCode::CmpLtI32, true) | (OpCode::CmpGeI32, false)
            if func.const_value(ops[1]) == Some(ConstValue::I32(0)) =>
        {
            Some(ops[0])
        }
        (OpCode::CmpGtI32, true) | (OpCode::CmpLeI32, false)
            if func.const_value(ops[0]) == Some(ConstValue::I32(0)) =>
        {
            Some(ops[1])
        }
        _ => None,
    }
}

fn try_emit_checked_iabs_triangle(
    b: &mut FunctionBuilder,
    vals: &FxHashMap<u32, Value>,
    func: &IrFunction,
    cond_id: ValueId,
    (arm_block, merge_block, direct_args, in_then): (
        crate::jit::ir::BlockId,
        crate::jit::ir::BlockId,
        &[ValueId],
        bool,
    ),
    bail_block: &mut Option<ClifBlock>,
    cl_blocks: &[ClifBlock],
) -> bool {
    if crate::jit::slh::is_enabled() {
        return false;
    }
    let Some(nx) = cond_proves_strictly_negative(func, cond_id, in_then) else {
        return false;
    };
    let ab = func.block(arm_block);
    let [neg_iv] = ab.insts.as_slice() else { return false };
    let Some(n) = func.node(*neg_iv) else { return false };
    let ops = n.operands();
    if n.op != OpCode::SubI32Ovf
        || ops.len() != 2
        || func.const_value(ops[0]) != Some(ConstValue::I32(0))
        || ops[1] != nx
    {
        return false;
    }
    let Terminator::Jump { target, args: arm_jump_args } = &ab.term else {
        return false;
    };
    if *target != merge_block || arm_jump_args.len() != direct_args.len() {
        return false;
    }
    let Ok(x_val) = value_of(vals, nx) else { return false };
    for (&aj, &da) in arm_jump_args.iter().zip(direct_args.iter()) {
        if !(aj == *neg_iv && da == nx) && !(aj == da && vals.contains_key(&da.0)) {
            return false;
        }
    }
    if !func.is_overflow_proven(*neg_iv) {
        let is_min = b.ins().icmp_imm_s(IntCC::Equal, x_val, i64::from(i32::MIN));
        let bail = get_or_create_bail_block(b, bail_block);
        let cont = b.create_block();
        b.ins().brif(is_min, bail, &[], cont, &[]);
        b.switch_to_block(cont);
    }
    let abs_v = b.ins().iabs(x_val);
    let mut merged_args = Vec::with_capacity(direct_args.len());
    for (&aj, &da) in arm_jump_args.iter().zip(direct_args.iter()) {
        if aj == *neg_iv && da == nx {
            merged_args.push(BlockArg::Value(abs_v));
        } else {
            let Ok(v) = value_of(vals, da) else { return false };
            merged_args.push(BlockArg::Value(normalize_i8_bool(b, v)));
        }
    }
    b.ins().jump(cl_blocks[merge_block.0 as usize], &merged_args);
    true
}

fn match_triangle_cond_stores(
    func: &IrFunction,
    cur_block: crate::jit::ir::BlockId,
    ab_insts: &[ValueId],
    in_then: bool,
) -> Option<Vec<CondOverwriteSpec>> {
    if crate::jit::slh::is_enabled() {
        return None;
    }
    let non_pure: Vec<ValueId> =
        ab_insts.iter().copied().filter(|&i| !is_pure_speculatable_clif_inst(func, i)).collect();
    match non_pure.as_slice() {
        [s1] => Some(vec![build_single_cond_overwrite_spec(func, cur_block, in_then, *s1)?]),
        [s1, s2] => {
            let sp1 = build_single_cond_overwrite_spec(func, cur_block, in_then, *s1)?;
            let sp2 = build_single_cond_overwrite_spec(func, cur_block, in_then, *s2)?;
            if sp1.base_iv != sp2.base_iv
                || sp1.idx_iv == sp2.idx_iv
                || sp1.elem_ty != sp2.elem_ty
                || sp1.raw_kind != sp2.raw_kind
            {
                return None;
            }
            Some(vec![sp1, sp2])
        }
        _ => None,
    }
}

fn try_if_convert_store_triangle(
    b: &mut FunctionBuilder,
    vals: &FxHashMap<u32, Value>,
    func: &IrFunction,
    (cur_block, cond_id, cond_val): (crate::jit::ir::BlockId, ValueId, Value),
    (arm_block, merge_block, direct_args, in_then): (
        crate::jit::ir::BlockId,
        crate::jit::ir::BlockId,
        &[ValueId],
        bool,
    ),
    cl_blocks: &[ClifBlock],
) -> bool {
    let ab = func.block(arm_block);
    let Terminator::Jump { target, args: arm_jump_args } = &ab.term else {
        return false;
    };
    if *target != merge_block || arm_jump_args.len() != direct_args.len() {
        return false;
    }
    let Some(specs) = match_triangle_cond_stores(func, cur_block, &ab.insts, in_then) else {
        return false;
    };
    let dummy_ctx = LowerCtx {
        func,
        ptr_ty: types::I64,
        out_ret_ptr: None,
        nursery_state: None,
        nursery_regs: None,
        exec_budget: None,
        call_depth_val: None,
        loop_fuel_var: None,
    };
    let mut dummy_bail = None;
    let mut dummy_cache = BlockCache::default();
    let mut arm_vals = vals.clone();
    for &inst in &ab.insts {
        if specs.iter().all(|s| s.store_iv != inst)
            && lower_inst(b, &mut arm_vals, inst, &mut dummy_bail, &mut dummy_cache, &dummy_ctx)
                .is_err()
        {
            return false;
        }
    }
    if specs.iter().any(|sp| can_emit_cond_overwrite_store(b, vals, &arm_vals, sp).is_none()) {
        return false;
    }
    let merged_opt = if in_then {
        select_merged_block_args(b, cond_val, &arm_vals, vals, arm_jump_args, direct_args)
    } else {
        select_merged_block_args(b, cond_val, vals, &arm_vals, direct_args, arm_jump_args)
    };
    let Some(merged_args) = merged_opt else { return false };
    for sp in &specs {
        if !emit_cond_overwrite_store(
            b,
            func,
            (cond_id, cond_val),
            vals,
            &arm_vals,
            sp,
            &mut dummy_cache,
        ) {
            return false;
        }
    }
    b.ins().jump(cl_blocks[merge_block.0 as usize], &merged_args);
    true
}

fn try_if_convert_triangle(
    b: &mut FunctionBuilder,
    req: &BrifConvertReq<'_>,
    in_then: bool,
    bail_block: &mut Option<ClifBlock>,
    cl_blocks: &[ClifBlock],
) -> bool {
    let (vals, func, cur_block, cond_id, cond_val) =
        (req.vals, req.func, req.cur_block, req.cond_id, req.cond_val);
    let (arm_block, merge_block, direct_args) = if in_then {
        (req.then_block, req.else_block, req.else_args)
    } else {
        (req.else_block, req.then_block, req.then_args)
    };
    let arm_unique_pred = req.ir_pred_counts.get(&arm_block) == Some(&1);
    let ab = func.block(arm_block);
    if !ab.params.is_empty() || ab.insts.len() > MAX_DIAMOND_SPECULATE_INSTS {
        return false;
    }
    if try_emit_checked_iabs_triangle(
        b,
        vals,
        func,
        cond_id,
        (arm_block, merge_block, direct_args, in_then),
        bail_block,
        cl_blocks,
    ) {
        return true;
    }
    if arm_unique_pred
        && try_if_convert_store_triangle(
            b,
            vals,
            func,
            (cur_block, cond_id, cond_val),
            (arm_block, merge_block, direct_args, in_then),
            cl_blocks,
        )
    {
        return true;
    }
    let Terminator::Jump { target, args: arm_jump_args } = &ab.term else {
        return false;
    };
    if *target != merge_block
        || arm_jump_args.len() != direct_args.len()
        || !ab.insts.iter().all(|&i| is_pure_speculatable_clif_inst(func, i))
    {
        return false;
    }
    let dummy_ctx = LowerCtx {
        func,
        ptr_ty: types::I64,
        out_ret_ptr: None,
        nursery_state: None,
        nursery_regs: None,
        exec_budget: None,
        call_depth_val: None,
        loop_fuel_var: None,
    };
    let mut dummy_bail = None;
    let mut dummy_cache = BlockCache::default();
    let mut arm_vals = vals.clone();
    for &inst in &ab.insts {
        if lower_inst(b, &mut arm_vals, inst, &mut dummy_bail, &mut dummy_cache, &dummy_ctx)
            .is_err()
        {
            return false;
        }
    }
    let merged_opt = if in_then {
        select_merged_block_args(b, cond_val, &arm_vals, vals, arm_jump_args, direct_args)
    } else {
        select_merged_block_args(b, cond_val, vals, &arm_vals, direct_args, arm_jump_args)
    };
    let Some(merged_args) = merged_opt else { return false };
    b.ins().jump(cl_blocks[merge_block.0 as usize], &merged_args);
    true
}

fn select_value_vecs_with_minmax(
    b: &mut FunctionBuilder,
    func: &IrFunction,
    (cond_id, cond_val): (ValueId, Value),
    base_vals: &FxHashMap<u32, Value>,
    tvs: &[Value],
    evs: &[Value],
) -> Option<Vec<Value>> {
    if tvs.len() != evs.len() {
        return None;
    }
    let mut out = Vec::with_capacity(tvs.len());
    for (&tv, &ev) in tvs.iter().zip(evs.iter()) {
        if b.func.dfg.value_type(tv) != b.func.dfg.value_type(ev) {
            return None;
        }
        out.push(emit_i32_minmax_or_select(b, func, cond_id, cond_val, base_vals, tv, ev));
    }
    Some(out)
}

type DiamondValMaps<'a> =
    (&'a FxHashMap<u32, Value>, &'a FxHashMap<u32, Value>, &'a FxHashMap<u32, Value>);

fn compute_overwrite_diamond_exit(
    b: &mut FunctionBuilder,
    func: &IrFunction,
    (cond_id, cond_val): (ValueId, Value),
    (base_vals, then_vals, else_vals): DiamondValMaps<'_>,
    tb_term: &Terminator,
    eb_term: &Terminator,
) -> Option<EvaluatedExit> {
    match (tb_term, eb_term) {
        (Terminator::Jump { target, args: a1 }, Terminator::Jump { args: a2, .. }) => {
            let tvs = resolve_value_slice(b, then_vals, a1)?;
            let evs = resolve_value_slice(b, else_vals, a2)?;
            let merged =
                select_value_vecs_with_minmax(b, func, (cond_id, cond_val), base_vals, &tvs, &evs)?;
            Some(EvaluatedExit::Jump { target: *target, args: merged })
        }
        (
            Terminator::Brif {
                cond: c1,
                then_block: tt,
                then_args: ta1,
                else_block: et,
                else_args: ea1,
            },
            Terminator::Brif { cond: c2, then_args: ta2, else_args: ea2, .. },
        ) => {
            let mut tc = value_of(then_vals, *c1).ok()?;
            let mut ec = value_of(else_vals, *c2).ok()?;
            if b.func.dfg.value_type(tc) == types::I32 {
                tc = b.ins().icmp_imm_s(IntCC::NotEqual, tc, 0);
            }
            if b.func.dfg.value_type(ec) == types::I32 {
                ec = b.ins().icmp_imm_s(IntCC::NotEqual, ec, 0);
            }
            let t_ta = resolve_value_slice(b, then_vals, ta1)?;
            let e_ta = resolve_value_slice(b, else_vals, ta2)?;
            let m_ta = select_value_vecs_with_minmax(
                b,
                func,
                (cond_id, cond_val),
                base_vals,
                &t_ta,
                &e_ta,
            )?;
            let t_ea = resolve_value_slice(b, then_vals, ea1)?;
            let e_ea = resolve_value_slice(b, else_vals, ea2)?;
            let m_ea = select_value_vecs_with_minmax(
                b,
                func,
                (cond_id, cond_val),
                base_vals,
                &t_ea,
                &e_ea,
            )?;
            let mc = if tc == ec { tc } else { b.ins().select(cond_val, tc, ec) };
            Some(EvaluatedExit::Brif {
                cond: mc,
                then_target: *tt,
                then_args: m_ta,
                else_target: *et,
                else_args: m_ea,
            })
        }
        _ => None,
    }
}

fn find_isomorphic_arm_value(
    func: &IrFunction,
    inst: ValueId,
    cur_vals: &FxHashMap<u32, Value>,
    peer_insts: &[ValueId],
    peer_vals: &FxHashMap<u32, Value>,
) -> Option<Value> {
    let node = func.node(inst)?;
    if matches!(node.op, OpCode::ConstI32 | OpCode::ConstF64) {
        return None;
    }
    let ops = node.operands();
    for &p_inst in peer_insts {
        let Some(pn) = func.node(p_inst) else { continue };
        if pn.op != node.op || pn.ty != node.ty || pn.operands().len() != ops.len() {
            continue;
        }
        let same_ops = ops
            .iter()
            .zip(pn.operands().iter())
            .all(|(&a, &b)| cur_vals.get(&a.0).is_some_and(|va| peer_vals.get(&b.0) == Some(va)));
        if same_ops {
            return peer_vals.get(&p_inst.0).copied();
        }
    }
    None
}

fn diamond_terminators_align(t1: &Terminator, t2: &Terminator) -> bool {
    match (t1, t2) {
        (Terminator::Jump { target: a, args: a1 }, Terminator::Jump { target: b, args: a2 }) => {
            a == b && a1.len() == a2.len()
        }
        (
            Terminator::Brif {
                then_block: ta, then_args: ta1, else_block: ea, else_args: ea1, ..
            },
            Terminator::Brif {
                then_block: tb, then_args: ta2, else_block: eb, else_args: ea2, ..
            },
        ) => ta == tb && ea == eb && ta1.len() == ta2.len() && ea1.len() == ea2.len(),
        _ => false,
    }
}

fn try_if_convert_overwrite_diamond(
    b: &mut FunctionBuilder,
    req: &BrifConvertReq<'_>,
    cl_blocks: &[ClifBlock],
) -> bool {
    let (vals, func, cur_block, cond_id, cond_val, then_block, else_block) = (
        req.vals,
        req.func,
        req.cur_block,
        req.cond_id,
        req.cond_val,
        req.then_block,
        req.else_block,
    );
    let (tb, eb) = (func.block(then_block), func.block(else_block));
    if !tb.params.is_empty()
        || !eb.params.is_empty()
        || tb.insts.len() > MAX_DIAMOND_SPECULATE_INSTS
        || eb.insts.len() > MAX_DIAMOND_SPECULATE_INSTS
        || !diamond_terminators_align(&tb.term, &eb.term)
    {
        return false;
    }
    let Some(specs) = match_arm_cond_overwrite(func, cur_block, &tb.insts, &eb.insts) else {
        return false;
    };
    let store_arm = if specs[0].in_then { then_block } else { else_block };
    if specs.len() > 1 && req.ir_pred_counts.get(&store_arm) != Some(&1) {
        return false;
    }
    let dummy_ctx = LowerCtx {
        func,
        ptr_ty: types::I64,
        out_ret_ptr: None,
        nursery_state: None,
        nursery_regs: None,
        exec_budget: None,
        call_depth_val: None,
        loop_fuel_var: None,
    };
    let mut dummy_bail = None;
    let mut dummy_cache = BlockCache::default();
    let mut then_vals = vals.clone();
    for &inst in &tb.insts {
        if specs.iter().all(|s| s.store_iv != inst)
            && lower_inst(b, &mut then_vals, inst, &mut dummy_bail, &mut dummy_cache, &dummy_ctx)
                .is_err()
        {
            return false;
        }
    }
    let mut else_vals = vals.clone();
    for &inst in &eb.insts {
        if specs.iter().any(|s| s.store_iv == inst) {
            continue;
        }
        if let Some(reused) =
            find_isomorphic_arm_value(func, inst, &else_vals, &tb.insts, &then_vals)
        {
            else_vals.insert(inst.0, reused);
            continue;
        }
        if lower_inst(b, &mut else_vals, inst, &mut dummy_bail, &mut dummy_cache, &dummy_ctx)
            .is_err()
        {
            return false;
        }
    }
    let arm_vals = if specs[0].in_then { &then_vals } else { &else_vals };
    if specs.iter().any(|sp| can_emit_cond_overwrite_store(b, vals, arm_vals, sp).is_none()) {
        return false;
    }
    // Validate and compute merged terminator block args BEFORE emitting any store,
    // so a None fallback never leaves a stray store in `cur_block`.
    let Some(merged_exit) = compute_overwrite_diamond_exit(
        b,
        func,
        (cond_id, cond_val),
        (vals, &then_vals, &else_vals),
        &tb.term,
        &eb.term,
    ) else {
        return false;
    };
    for sp in &specs {
        if !emit_cond_overwrite_store(
            b,
            func,
            (cond_id, cond_val),
            vals,
            arm_vals,
            sp,
            &mut dummy_cache,
        ) {
            return false;
        }
    }
    emit_evaluated_exit(b, merged_exit, cl_blocks);
    true
}

pub(super) struct BrifConvertReq<'a> {
    pub vals: &'a FxHashMap<u32, Value>,
    pub func: &'a IrFunction,
    pub cur_block: crate::jit::ir::BlockId,
    pub ir_pred_counts: &'a FxHashMap<crate::jit::ir::BlockId, usize>,
    pub cond_id: ValueId,
    pub cond_val: Value,
    pub then_block: crate::jit::ir::BlockId,
    pub then_args: &'a [ValueId],
    pub else_block: crate::jit::ir::BlockId,
    pub else_args: &'a [ValueId],
}

pub(super) type BypassedArms = (Option<crate::jit::ir::BlockId>, Option<crate::jit::ir::BlockId>);

pub(super) fn try_if_convert_brif(
    b: &mut FunctionBuilder,
    req: &BrifConvertReq<'_>,
    bail_block: &mut Option<ClifBlock>,
    cl_blocks: &[ClifBlock],
) -> Option<BypassedArms> {
    let BrifConvertReq {
        vals, func, cond_val, then_block, then_args, else_block, else_args, ..
    } = *req;
    if then_block == else_block {
        return None;
    }
    if then_args.is_empty() && try_if_convert_triangle(b, req, true, bail_block, cl_blocks) {
        return Some((Some(then_block), None));
    }
    if else_args.is_empty() && try_if_convert_triangle(b, req, false, bail_block, cl_blocks) {
        return Some((Some(else_block), None));
    }
    if !then_args.is_empty() || !else_args.is_empty() {
        return None;
    }
    if try_if_convert_overwrite_diamond(b, req, cl_blocks) {
        return Some((Some(then_block), Some(else_block)));
    }
    if let (Some(s1), Some(s2)) =
        (inspect_pure_arm_shape(func, then_block), inspect_pure_arm_shape(func, else_block))
    {
        if s1 == s2 {
            if let (Some(t_exit), Some(e_exit)) =
                (eval_pure_arm(b, vals, func, then_block), eval_pure_arm(b, vals, func, else_block))
            {
                if let Some(merged) = merge_evaluated_exits(b, cond_val, t_exit, e_exit) {
                    emit_evaluated_exit(b, merged, cl_blocks);
                    return Some((Some(then_block), Some(else_block)));
                }
            }
        }
    }
    None
}
