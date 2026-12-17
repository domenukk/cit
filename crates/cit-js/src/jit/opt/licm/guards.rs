use super::*;

struct PreHeaderGuardCtx<'a> {
    pre_header: BlockId,
    header: BlockId,
    loop_blocks: &'a HashSet<BlockId>,
    inv_header_params: HashMap<ValueId, ValueId>,
    idom: FxHashMap<BlockId, BlockId>,
    def_block_map: HashMap<ValueId, BlockId>,
}

impl<'a> PreHeaderGuardCtx<'a> {
    fn new(
        func: &IrFunction,
        pre_header: BlockId,
        header: BlockId,
        loop_blocks: &'a HashSet<BlockId>,
    ) -> Self {
        let mut inv_vals = HashSet::new();
        for bi in 0..func.blocks().len() {
            let b_id = BlockId(bi as u32);
            if !loop_blocks.contains(&b_id) {
                for &p in &func.block(b_id).params {
                    inv_vals.insert(p);
                }
                for &iv in &func.block(b_id).insts {
                    inv_vals.insert(iv);
                }
            }
        }
        let inv_header_params =
            find_invariant_header_params(func, header, pre_header, loop_blocks, &inv_vals);
        let idom = compute_idom(func);
        let mut def_block_map: HashMap<ValueId, BlockId> = HashMap::new();
        for (bi, block) in func.blocks().iter().enumerate() {
            let b_id = BlockId(bi as u32);
            for &p in &block.params {
                def_block_map.insert(p, b_id);
            }
            for &inst in block.insts() {
                def_block_map.insert(inst, b_id);
            }
        }
        Self { pre_header, header, loop_blocks, inv_header_params, idom, def_block_map }
    }

    fn is_valid_heap_base(&self, func: &IrFunction, val: ValueId) -> bool {
        if func.const_value(val).is_some() {
            return false;
        }
        if let Some(node) = func.node(val) {
            if matches!(
                node.op,
                OpCode::ConstNull | OpCode::ConstUndefined | OpCode::ConstI32 | OpCode::ConstF64
            ) {
                return false;
            }
        }
        matches!(func.value_type(val), IrType::Val | IrType::Ptr(_))
    }

    fn value_dominates_preheader(&self, func: &IrFunction, val: ValueId) -> bool {
        if func.const_value(val).is_some() {
            return true;
        }
        if let Some(&def_b) = self.def_block_map.get(&val) {
            def_b == self.pre_header || dominates(def_b, self.pre_header, &self.idom)
        } else {
            func.block(self.pre_header).insts.contains(&val)
        }
    }

    fn find_value_in_preheader(&self, func: &IrFunction, val: ValueId) -> Option<ValueId> {
        if func.const_value(val).is_some() {
            return Some(val);
        }
        if let Some(&o) = self.inv_header_params.get(&val) {
            if self.value_dominates_preheader(func, o) {
                return Some(o);
            }
        }
        if let Some((hparam, 0)) = crate::jit::opt::loops::resolve_loop_param_alias(
            func,
            self.header,
            self.loop_blocks,
            val,
        ) {
            if let Some(&o) = self.inv_header_params.get(&hparam) {
                if self.value_dominates_preheader(func, o) {
                    return Some(o);
                }
            }
        }
        if self.value_dominates_preheader(func, val) {
            Some(val)
        } else {
            None
        }
    }

    fn resolve_base_origin(&self, func: &IrFunction, base: ValueId) -> Option<ValueId> {
        if !self.is_valid_heap_base(func, base) {
            return None;
        }
        if let Some(origin) = func.resolve_origin_alloc(base) {
            if self.is_valid_heap_base(func, origin) && self.value_dominates_preheader(func, origin)
            {
                return Some(origin);
            }
        }
        let origin = self.find_value_in_preheader(func, base)?;
        if self.is_valid_heap_base(func, origin) {
            Some(origin)
        } else {
            None
        }
    }
}

struct HoistedLoopBases {
    exact_dense_array: HashMap<ValueId, ValueId>,
    len_guarded: HashMap<ValueId, ValueId>,
    typed_array: HashMap<ValueId, (ValueId, ValueId, u32)>,
    entry_typed_array: HashMap<ValueId, (ValueId, u32)>,
}

fn collect_hoistable_loop_bases(
    func: &IrFunction,
    ctx: &PreHeaderGuardCtx<'_>,
    loop_blocks_sorted: &[BlockId],
) -> HoistedLoopBases {
    let mut bases = HoistedLoopBases {
        exact_dense_array: HashMap::new(),
        len_guarded: HashMap::new(),
        typed_array: HashMap::new(),
        entry_typed_array: HashMap::new(),
    };
    for &b_id in loop_blocks_sorted {
        for &inst_id in &func.block(b_id).insts {
            let Some(node) = func.node(inst_id) else { continue };
            if matches!(node.op, OpCode::Load | OpCode::Store | OpCode::ArrayLen) {
                let base = node.operands()[0];
                if let Some(origin) = ctx.resolve_base_origin(func, base) {
                    let alloc_sid = func.alloc_shape_id(origin);
                    let entry_sid = func.entry_param_shapes().get(&origin).copied();
                    let is_exact_array = alloc_sid == Some(crate::jit::ir::ShapeId::ARRAY)
                        || entry_sid == Some(crate::jit::ir::ShapeId::ARRAY);
                    if is_exact_array {
                        bases.exact_dense_array.insert(base, origin);
                    } else if alloc_sid.is_none() && entry_sid.is_none() {
                        // `ArrayLen` accepts both dense `Array` (`shape_id == 0`) AND all 9
                        // `TypedArray` shapes, so hoisting `ArrayLen` only proves non-nullness
                        // and length — NEVER `shape_id == ARRAY_SHAPE_ID` for `Load`/`Store`.
                        bases.len_guarded.insert(base, origin);
                    }
                }
            } else if matches!(node.op, OpCode::LoadRaw | OpCode::StoreRaw) {
                let base = node.operands()[0];
                let expected_sid = func
                    .load_raw_kind(inst_id)
                    .or_else(|| func.store_raw_kind(inst_id))
                    .map(crate::value::TypedArrayKind::shape_id);
                if let (Some(origin), Some(exp_sid)) =
                    (ctx.resolve_base_origin(func, base), expected_sid)
                {
                    if func.alloc_shape_id(origin) == Some(crate::jit::ir::ShapeId(exp_sid)) {
                        if let Some(alloc_node) = func.node(origin) {
                            if alloc_node.op == OpCode::Alloc && !alloc_node.operands().is_empty() {
                                let len_val = alloc_node.operands()[0];
                                if ctx.value_dominates_preheader(func, len_val) {
                                    bases.typed_array.insert(base, (origin, len_val, exp_sid));
                                }
                            }
                        }
                    } else if func.entry_param_shapes().get(&origin)
                        == Some(&crate::jit::ir::ShapeId(exp_sid))
                    {
                        bases.entry_typed_array.insert(base, (origin, exp_sid));
                    }
                }
            }
        }
    }
    bases
}

fn hoist_array_shape_guards(
    func: &mut IrFunction,
    ctx: &PreHeaderGuardCtx<'_>,
    loop_blocks_sorted: &[BlockId],
) -> (HashMap<ValueId, ValueId>, HashMap<ValueId, ValueId>) {
    let bases = collect_hoistable_loop_bases(func, ctx, loop_blocks_sorted);

    // Hoist `ArrayLen` preheader guards for exact dense arrays, entry TypedArrays, and
    // unknown-shape length-guarded bases.
    let mut origin_to_len: HashMap<ValueId, ValueId> = HashMap::new();
    for &inst_id in &func.block(ctx.pre_header).insts {
        if let Some(node) = func.node(inst_id) {
            if node.op == OpCode::ArrayLen && !node.operands().is_empty() {
                origin_to_len.insert(node.operands()[0], inst_id);
            }
        }
    }

    for &origin_base in bases
        .exact_dense_array
        .values()
        .chain(bases.len_guarded.values())
        .chain(bases.entry_typed_array.values().map(|(o, _)| o))
    {
        if let std::collections::hash_map::Entry::Vacant(e) = origin_to_len.entry(origin_base) {
            let arr_len =
                func.push_unary(ctx.pre_header, PushableOp::ArrayLen, origin_base, IrType::I32);
            e.insert(arr_len);
        }
    }

    // Mark in-loop dense-array and TypedArray instructions accessing proven preheader bases.
    for &b_id in loop_blocks_sorted {
        let insts = func.block(b_id).insts.clone();
        for inst_id in insts {
            let Some(node) = func.node(inst_id).cloned() else {
                continue;
            };
            if matches!(node.op, OpCode::Load | OpCode::Store | OpCode::ArrayLen) {
                let base = node.operands()[0];
                if bases.exact_dense_array.contains_key(&base) {
                    func.mark_shape_proven_iv(inst_id);
                    func.mark_receiver_non_null_proven(inst_id);
                } else if bases.len_guarded.contains_key(&base) {
                    if node.op == OpCode::ArrayLen {
                        func.mark_shape_proven_iv(inst_id);
                    }
                    func.mark_receiver_non_null_proven(inst_id);
                } else if node.op == OpCode::ArrayLen && bases.entry_typed_array.contains_key(&base)
                {
                    func.mark_shape_proven_iv(inst_id);
                    func.mark_receiver_non_null_proven(inst_id);
                }
            } else if matches!(node.op, OpCode::LoadRaw | OpCode::StoreRaw) {
                let base = node.operands()[0];
                let inst_sid = func
                    .load_raw_kind(inst_id)
                    .or_else(|| func.store_raw_kind(inst_id))
                    .map(crate::value::TypedArrayKind::shape_id);
                let proven_sid = bases
                    .typed_array
                    .get(&base)
                    .map(|&(_, _, s)| s)
                    .or_else(|| bases.entry_typed_array.get(&base).map(|&(_, s)| s));
                if proven_sid.is_some() && inst_sid == proven_sid {
                    func.mark_shape_proven_iv(inst_id);
                    func.mark_receiver_non_null_proven(inst_id);
                }
            }
        }
    }

    let mut invariant_array_bases = bases.exact_dense_array;
    for (base, origin) in bases.len_guarded {
        invariant_array_bases.entry(base).or_insert(origin);
    }
    for (base, (origin, _)) in bases.entry_typed_array {
        invariant_array_bases.entry(base).or_insert(origin);
    }
    for (base, (origin, len_val, _)) in bases.typed_array {
        invariant_array_bases.entry(base).or_insert(origin);
        origin_to_len.entry(origin).or_insert(len_val);
    }

    (invariant_array_bases, origin_to_len)
}

fn emit_scaled_offset_in_preheader(
    func: &mut IrFunction,
    pre_header: BlockId,
    bm: ValueId,
    scale: i32,
    offset: i32,
) -> Option<ValueId> {
    let scaled_m = if scale == 1 {
        bm
    } else if let Some(crate::jit::ir::ConstValue::I32(b_const)) = func.const_value(bm) {
        func.get_or_create_const_i32(b_const.checked_mul(scale)?)
    } else {
        let s_const = func.get_or_create_const_i32(scale);
        func.push_binary(pre_header, PushableOp::MulI32Ovf, bm, s_const, IrType::I32)
    };
    if offset == 0 {
        Some(scaled_m)
    } else if let Some(crate::jit::ir::ConstValue::I32(s_const)) = func.const_value(scaled_m) {
        Some(func.get_or_create_const_i32(s_const.checked_add(offset)?))
    } else {
        let o_const = func.get_or_create_const_i32(offset);
        Some(func.push_binary(pre_header, PushableOp::AddI32Ovf, scaled_m, o_const, IrType::I32))
    }
}

fn compute_add_idx_max(
    func: &mut IrFunction,
    ctx: &PreHeaderGuardCtx<'_>,
    iv_param: ValueId,
    ops: &[ValueId],
    base_max: Option<ValueId>,
) -> Option<ValueId> {
    if ops.len() != 2 {
        return None;
    }
    let (other_op, scale, param_off) = if let Some((_param, s, off)) =
        crate::jit::opt::loops::resolve_scaled_loop_param_alias(
            func,
            ctx.header,
            ctx.loop_blocks,
            ops[0],
        )
        .filter(|&(param, s, _)| param == iv_param && s > 0)
    {
        (ops[1], s, off)
    } else if let Some((_param, s, off)) = crate::jit::opt::loops::resolve_scaled_loop_param_alias(
        func,
        ctx.header,
        ctx.loop_blocks,
        ops[1],
    )
    .filter(|&(param, s, _)| param == iv_param && s > 0)
    {
        (ops[0], s, off)
    } else {
        return None;
    };

    let resolved_other = ctx.find_value_in_preheader(func, other_op)?;
    if param_off < 0
        || !(1..=65_536).contains(&scale)
        || !(0..=65_536).contains(&param_off)
        || !crate::jit::opt::cse::is_known_non_negative(func, resolved_other)
    {
        return None;
    }
    let bm = base_max?;
    let m_with_off = emit_scaled_offset_in_preheader(func, ctx.pre_header, bm, scale, param_off)?;
    Some(func.push_binary(
        ctx.pre_header,
        PushableOp::AddI32Ovf,
        resolved_other,
        m_with_off,
        IrType::I32,
    ))
}

fn compute_sub_idx_max(
    func: &mut IrFunction,
    ctx: &PreHeaderGuardCtx<'_>,
    iv_param: ValueId,
    ops: &[ValueId],
    base_max: Option<ValueId>,
    resolved_init: ValueId,
) -> Option<ValueId> {
    if ops.len() != 2 {
        return None;
    }
    if let Some((param, scale, off)) = crate::jit::opt::loops::resolve_scaled_loop_param_alias(
        func,
        ctx.header,
        ctx.loop_blocks,
        ops[0],
    ) {
        if param == iv_param && (1..=65_536).contains(&scale) && (-65_536..=65_536).contains(&off) {
            if let (Some(resolved_other), Some(bm)) =
                (ctx.find_value_in_preheader(func, ops[1]), base_max)
            {
                let min_ok =
                    match (func.const_value(resolved_init), func.const_value(resolved_other)) {
                        (
                            Some(crate::jit::ir::ConstValue::I32(i0)),
                            Some(crate::jit::ir::ConstValue::I32(oc)),
                        ) => i64::from(i0) * i64::from(scale) + i64::from(off) - i64::from(oc) >= 0,
                        _ => false,
                    };
                if !min_ok {
                    return None;
                }
                let m_with_off =
                    emit_scaled_offset_in_preheader(func, ctx.pre_header, bm, scale, off)?;
                return Some(func.push_binary(
                    ctx.pre_header,
                    PushableOp::SubI32Ovf,
                    m_with_off,
                    resolved_other,
                    IrType::I32,
                ));
            }
        }
    }
    let (param, scale, off) = crate::jit::opt::loops::resolve_scaled_loop_param_alias(
        func,
        ctx.header,
        ctx.loop_blocks,
        ops[1],
    )?;
    if param != iv_param || !(1..=65_536).contains(&scale) || !(-65_536..=65_536).contains(&off) {
        return None;
    }
    let resolved_other = ctx.find_value_in_preheader(func, ops[0])?;
    let bm = base_max?;
    let min_at_max_ok = match (func.const_value(resolved_other), func.const_value(bm)) {
        (
            Some(crate::jit::ir::ConstValue::I32(oc)),
            Some(crate::jit::ir::ConstValue::I32(bm_c)),
        ) => i64::from(oc) - (i64::from(bm_c) * i64::from(scale) + i64::from(off)) >= 0,
        _ => false,
    };
    if !min_at_max_ok {
        return None;
    }
    let min_j = func.const_value(resolved_init);
    if matches!(min_j, Some(crate::jit::ir::ConstValue::I32(0))) && off == 0 && scale == 1 {
        Some(resolved_other)
    } else {
        let min_val = if off == 0 && scale == 1 {
            resolved_init
        } else {
            let s_val = if scale == 1 {
                resolved_init
            } else {
                let s_const = func.get_or_create_const_i32(scale);
                func.push_binary(
                    ctx.pre_header,
                    PushableOp::MulI32Ovf,
                    resolved_init,
                    s_const,
                    IrType::I32,
                )
            };
            if off == 0 {
                s_val
            } else {
                let c_val = func.get_or_create_const_i32(off);
                func.push_binary(ctx.pre_header, PushableOp::AddI32Ovf, s_val, c_val, IrType::I32)
            }
        };
        Some(func.push_binary(
            ctx.pre_header,
            PushableOp::SubI32Ovf,
            resolved_other,
            min_val,
            IrType::I32,
        ))
    }
}

fn compute_iv_idx_max(
    func: &mut IrFunction,
    ctx: &PreHeaderGuardCtx<'_>,
    iv_param: ValueId,
    idx: ValueId,
    base_max: Option<ValueId>,
    resolved_init: ValueId,
) -> Option<ValueId> {
    let mut idx_max: Option<ValueId> = None;

    if let Some((param, scale, offset)) = crate::jit::opt::loops::resolve_scaled_loop_param_alias(
        func,
        ctx.header,
        ctx.loop_blocks,
        idx,
    ) {
        let min_ok = offset >= 0
            || matches!(
                func.const_value(resolved_init),
                Some(crate::jit::ir::ConstValue::I32(i0))
                    if i64::from(i0) * i64::from(scale) + i64::from(offset) >= 0
            );
        if param == iv_param
            && (1..=65_536).contains(&scale)
            && (-65_536..=65_536).contains(&offset)
            && min_ok
        {
            if let Some(bm) = base_max {
                idx_max = emit_scaled_offset_in_preheader(func, ctx.pre_header, bm, scale, offset);
            }
        }
    } else if let Some(resolved_idx) = ctx.find_value_in_preheader(func, idx) {
        if let Some(crate::jit::ir::ConstValue::I32(c)) = func.const_value(resolved_idx) {
            if c >= 0 {
                idx_max = Some(resolved_idx);
            }
        }
    } else if let Some(idx_node) = func.node(idx).cloned() {
        if matches!(idx_node.op, OpCode::AddI32 | OpCode::AddI32Ovf) {
            idx_max = compute_add_idx_max(func, ctx, iv_param, idx_node.operands(), base_max);
        } else if matches!(idx_node.op, OpCode::SubI32 | OpCode::SubI32Ovf) {
            idx_max = compute_sub_idx_max(
                func,
                ctx,
                iv_param,
                idx_node.operands(),
                base_max,
                resolved_init,
            );
        }
    }

    if idx_max.is_none() {
        if let Some(v) = ctx.find_value_in_preheader(func, idx) {
            if crate::jit::opt::cse::is_known_non_negative(func, v) {
                idx_max = Some(v);
            }
        }
    }

    idx_max
}

fn compute_iv_base_max(
    func: &mut IrFunction,
    pre_header: BlockId,
    cmp_op: OpCode,
    resolved_limit: ValueId,
) -> Option<ValueId> {
    match cmp_op {
        OpCode::CmpLtI32 => match func.const_value(resolved_limit) {
            Some(crate::jit::ir::ConstValue::I32(lim)) => {
                Some(func.get_or_create_const_i32(lim.wrapping_sub(1)))
            }
            _ => {
                let one = func.get_or_create_const_i32(1);
                Some(func.push_binary(
                    pre_header,
                    PushableOp::SubI32,
                    resolved_limit,
                    one,
                    IrType::I32,
                ))
            }
        },
        OpCode::CmpLeI32 => match func.const_value(resolved_limit) {
            Some(crate::jit::ir::ConstValue::I32(lim)) if lim < i32::MAX => Some(resolved_limit),
            _ => None,
        },
        _ => None,
    }
}

fn raw_access_matches_origin_shape(
    func: &IrFunction,
    inst_id: ValueId,
    origin_base: ValueId,
) -> bool {
    let inst_sid = func
        .load_raw_kind(inst_id)
        .or_else(|| func.store_raw_kind(inst_id))
        .map(|k| crate::jit::ir::ShapeId(k.shape_id()));
    let proven_sid = func
        .alloc_shape_id(origin_base)
        .or_else(|| func.entry_param_shapes().get(&origin_base).copied());
    inst_sid.is_some() && inst_sid == proven_sid
}

fn hoist_bounds_guards_for_iv(
    func: &mut IrFunction,
    ctx: &PreHeaderGuardCtx<'_>,
    iv: &LoopInductionVariable,
    loop_blocks_sorted: &[BlockId],
    invariant_array_bases: &HashMap<ValueId, ValueId>,
    origin_to_len: &HashMap<ValueId, ValueId>,
    emitted_bounds_guards: &mut HashSet<(ValueId, ValueId)>,
) {
    if iv.is_derived {
        return;
    }
    let (Some(resolved_init), Some(resolved_limit)) = (
        ctx.find_value_in_preheader(func, iv.init_val),
        ctx.find_value_in_preheader(func, iv.limit_val),
    ) else {
        return;
    };
    if iv.step <= 0 || !crate::jit::opt::cse::is_known_non_negative(func, resolved_init) {
        return;
    }
    if iv.step > 1 {
        let step_non_wrap = match func.const_value(resolved_limit) {
            Some(crate::jit::ir::ConstValue::I32(lim)) => lim <= i32::MAX - iv.step,
            _ => false,
        };
        if !step_non_wrap {
            return;
        }
    }

    let is_statically_non_empty =
        match (func.const_value(resolved_init), func.const_value(resolved_limit)) {
            (
                Some(crate::jit::ir::ConstValue::I32(i0)),
                Some(crate::jit::ir::ConstValue::I32(lim)),
            ) => match iv.cmp_op {
                OpCode::CmpLtI32 => i0 < lim,
                OpCode::CmpLeI32 => i0 <= lim,
                _ => false,
            },
            _ => false,
        };

    let mut lazy_entry_cond: Option<ValueId> = None;
    let base_max = compute_iv_base_max(func, ctx.pre_header, iv.cmp_op, resolved_limit);

    for &b_id in loop_blocks_sorted {
        if b_id == ctx.header {
            // Instructions in the loop header execute before the header's IV exit branch.
            continue;
        }
        let insts = func.block(b_id).insts.clone();
        for inst_id in insts {
            let Some(node) = func.node(inst_id).cloned() else {
                continue;
            };
            if !matches!(node.op, OpCode::Load | OpCode::Store | OpCode::LoadRaw | OpCode::StoreRaw)
            {
                continue;
            }
            let base = node.operands()[0];
            let idx = node.operands()[1];

            let (Some(&origin_base), Some(&arr_len)) = (
                invariant_array_bases.get(&base),
                invariant_array_bases.get(&base).and_then(|ob| origin_to_len.get(ob)),
            ) else {
                continue;
            };
            if matches!(node.op, OpCode::LoadRaw | OpCode::StoreRaw)
                && !raw_access_matches_origin_shape(func, inst_id, origin_base)
            {
                continue;
            }

            let Some(max_val) =
                compute_iv_idx_max(func, ctx, iv.param, idx, base_max, resolved_init)
            else {
                continue;
            };

            if ctx.value_dominates_preheader(func, max_val) {
                if emitted_bounds_guards.insert((origin_base, max_val)) {
                    let entry_cond = if is_statically_non_empty {
                        None
                    } else {
                        Some(*lazy_entry_cond.get_or_insert_with(|| {
                            let cond_op = match iv.cmp_op {
                                OpCode::CmpLeI32 => PushableOp::CmpLeI32,
                                _ => PushableOp::CmpLtI32,
                            };
                            func.push_binary(
                                ctx.pre_header,
                                cond_op,
                                resolved_init,
                                resolved_limit,
                                IrType::Bool,
                            )
                        }))
                    };
                    func.add_preheader_bounds_guard(PreHeaderBoundsGuard {
                        preheader: ctx.pre_header,
                        base: origin_base,
                        idx_max: max_val,
                        arr_len,
                        entry_cond,
                    });
                }
                func.mark_bounds_proven_iv(inst_id);
            }
        }
    }
}

/// Hoists shape guards and loop bounds checks (BCE) to the loop pre-header.
///
/// For loops without `MayGC` effects:
/// 1. Array/object receivers that are loop-invariant have their shape and non-null
///    checks hoisted to the pre-header (e.g. by evaluating `ArrayLen(base)` in the pre-header).
/// 2. Memory accesses indexed by affine functions of induction variables have their
///    maximum index bounded in the pre-header via `PreHeaderBoundsGuard`.
/// 3. In-loop accesses are marked with `mark_shape_proven`, `mark_non_null_proven`, and
///    `mark_bounds_proven_iv`.
pub fn hoist_shape_and_bounds_guards(
    func: &mut IrFunction,
    pre_header: BlockId,
    header: BlockId,
    loop_blocks: &HashSet<BlockId>,
) {
    // 1. Refined MayGC check: allow pre-header shape and bounds guard hoisting across
    // non-mutating MayGC operations (Alloc, CreateContext, CreateClosure, GcSafepoint).
    let loop_has_shape_mutating_ops = loop_blocks.iter().any(|&b_id| {
        func.block(b_id).insts.iter().any(|&inst_id| {
            func.node(inst_id).is_some_and(|node| {
                effect_of(node.op) == Effect::MayGC
                    && !matches!(
                        node.op,
                        OpCode::Alloc
                            | OpCode::CreateContext
                            | OpCode::CreateClosure
                            | OpCode::GcSafepoint
                            | OpCode::CallDirect
                    )
            })
        })
    });
    if loop_has_shape_mutating_ops {
        return;
    }

    let ctx = PreHeaderGuardCtx::new(func, pre_header, header, loop_blocks);

    let mut loop_blocks_sorted: Vec<BlockId> = loop_blocks.iter().copied().collect();
    loop_blocks_sorted.sort_by_key(|b| b.0);

    let (invariant_array_bases, origin_to_len) =
        hoist_array_shape_guards(func, &ctx, &loop_blocks_sorted);

    let ivs = analyze_loop_induction_variables(func, header, pre_header, loop_blocks);
    if ivs.is_empty() {
        return;
    }

    let has_early_exits = loop_blocks.iter().any(|&b_id| {
        if b_id == header {
            return false;
        }
        match &func.block(b_id).term {
            Terminator::Jump { target, .. } => !loop_blocks.contains(target),
            Terminator::Brif { then_block, else_block, .. } => {
                !loop_blocks.contains(then_block) || !loop_blocks.contains(else_block)
            }
            Terminator::Return { .. } | Terminator::EntryBail { .. } => true,
        }
    });
    if has_early_exits {
        return;
    }

    let mut emitted_bounds_guards: HashSet<(ValueId, ValueId)> = HashSet::new();
    for iv in &ivs {
        hoist_bounds_guards_for_iv(
            func,
            &ctx,
            iv,
            &loop_blocks_sorted,
            &invariant_array_bases,
            &origin_to_len,
            &mut emitted_bounds_guards,
        );
    }
}

pub(super) fn dfs_loop_rpo(
    func: &IrFunction,
    u: BlockId,
    loop_blocks: &HashSet<BlockId>,
    header: BlockId,
    visited: &mut HashSet<BlockId>,
    po: &mut Vec<BlockId>,
) {
    visited.insert(u);
    let succs = match &func.block(u).term {
        Terminator::Jump { target, .. } => vec![*target],
        Terminator::Brif { then_block, else_block, .. } => vec![*then_block, *else_block],
        _ => Vec::new(),
    };
    for succ in succs {
        if succ != header && loop_blocks.contains(&succ) && !visited.contains(&succ) {
            dfs_loop_rpo(func, succ, loop_blocks, header, visited, po);
        }
    }
    po.push(u);
}

pub(super) fn has_uses_outside_loop(
    func: &IrFunction,
    val: ValueId,
    loop_blocks: &HashSet<BlockId>,
) -> bool {
    let entry = func.entry();
    let mut reachable = HashSet::new();
    let mut worklist = vec![entry];
    reachable.insert(entry);
    while let Some(curr) = worklist.pop() {
        let block = func.block(curr);
        let targets = match &block.term {
            Terminator::Jump { target, .. } => vec![*target],
            Terminator::Brif { then_block, else_block, .. } => vec![*then_block, *else_block],
            _ => vec![],
        };
        for t in targets {
            if reachable.insert(t) {
                worklist.push(t);
            }
        }
    }

    let num_blocks = func.blocks().len();
    for bi in 0..num_blocks {
        let b_id = BlockId(bi as u32);
        if loop_blocks.contains(&b_id) || !reachable.contains(&b_id) {
            continue;
        }
        let b = func.block(b_id);
        for &inst in b.insts() {
            if let Some(node) = func.node(inst) {
                if node.operands().contains(&val) {
                    return true;
                }
            }
        }
        match &b.term {
            Terminator::Jump { args, .. } => {
                if args.contains(&val) {
                    return true;
                }
            }
            Terminator::Brif { cond, then_args, else_args, .. } => {
                if *cond == val || then_args.contains(&val) || else_args.contains(&val) {
                    return true;
                }
            }
            Terminator::Return { value } => {
                if *value == Some(val) {
                    return true;
                }
            }
            Terminator::EntryBail { .. } => {}
        }
    }
    false
}

fn iv_positive_step_cannot_wrap(func: &IrFunction, iv: &LoopInductionVariable) -> bool {
    match iv.cmp_op {
        OpCode::CmpLtI32 => {
            iv.step == 1
                || matches!(
                    func.const_value(iv.limit_val),
                    Some(ConstValue::I32(lim)) if lim <= i32::MAX - iv.step
                )
        }
        OpCode::CmpLeI32 => matches!(
            func.const_value(iv.limit_val),
            Some(ConstValue::I32(lim)) if lim <= i32::MAX - iv.step
        ),
        _ => false,
    }
}

fn iv_negative_step_cannot_wrap(func: &IrFunction, iv: &LoopInductionVariable) -> bool {
    let abs_step = i64::from(iv.step).abs();
    match iv.cmp_op {
        OpCode::CmpGtI32 => {
            iv.step == -1
                || matches!(
                    func.const_value(iv.limit_val),
                    Some(ConstValue::I32(lim)) if i64::from(lim) >= i64::from(i32::MIN) + abs_step
                )
        }
        OpCode::CmpGeI32 => matches!(
            func.const_value(iv.limit_val),
            Some(ConstValue::I32(lim)) if i64::from(lim) >= i64::from(i32::MIN) + abs_step
        ),
        _ => false,
    }
}

fn is_iv_disjoint_from_inv(
    func: &IrFunction,
    iv: &LoopInductionVariable,
    inv_idx: ValueId,
    offset: i32,
) -> bool {
    if iv.is_derived {
        return false;
    }
    // Case A: step > 0 (verified non-wrapping so iv stays strictly above inv_idx).
    if iv.step > 0 && iv_positive_step_cannot_wrap(func, iv) {
        if let Some(init_node) = func.node(iv.init_val) {
            let init_no_ovf = init_node.op == OpCode::AddI32Ovf
                || (init_node.op == OpCode::AddI32 && func.is_overflow_proven(iv.init_val));
            if init_no_ovf {
                let ops = init_node.operands();
                if ops.len() == 2 {
                    let off_opt = if ops[0] == inv_idx {
                        func.const_value(ops[1])
                    } else if ops[1] == inv_idx {
                        func.const_value(ops[0])
                    } else {
                        None
                    };
                    if let Some(ConstValue::I32(off)) = off_opt {
                        if off >= 1
                            && offset >= 0
                            && off.checked_add(offset).is_some_and(|sum| sum >= 1)
                        {
                            return true;
                        }
                    }
                }
            }
        }
        if let (Some(ConstValue::I32(c_inv)), Some(ConstValue::I32(c_init))) =
            (func.const_value(inv_idx), func.const_value(iv.init_val))
        {
            if offset >= 0 && i64::from(c_init) + i64::from(offset) > i64::from(c_inv) {
                return true;
            }
        }
    }
    // Case B: step < 0 (verified non-wrapping so iv stays strictly below inv_idx).
    if iv.step < 0 && iv_negative_step_cannot_wrap(func, iv) {
        if let Some(init_node) = func.node(iv.init_val) {
            let init_no_ovf = init_node.op == OpCode::SubI32Ovf
                || (init_node.op == OpCode::SubI32 && func.is_overflow_proven(iv.init_val));
            if init_no_ovf {
                let ops = init_node.operands();
                if ops.len() == 2 && ops[0] == inv_idx {
                    if let Some(ConstValue::I32(off)) = func.const_value(ops[1]) {
                        if off >= 1
                            && offset <= 0
                            && off.checked_sub(offset).is_some_and(|diff| diff >= 1)
                        {
                            return true;
                        }
                    }
                }
            }
        }
        if let (Some(ConstValue::I32(c_inv)), Some(ConstValue::I32(c_init))) =
            (func.const_value(inv_idx), func.const_value(iv.init_val))
        {
            if offset <= 0 && i64::from(c_init) + i64::from(offset) < i64::from(c_inv) {
                return true;
            }
        }
    }
    false
}

pub(super) fn is_provably_disjoint(
    func: &IrFunction,
    inv_idx: ValueId,
    other_idx: ValueId,
    header: BlockId,
    pre_header: BlockId,
    loop_blocks: &HashSet<BlockId>,
) -> bool {
    if other_idx == inv_idx {
        return false;
    }
    // 1. Both constants and distinct
    if let (Some(ConstValue::I32(c1)), Some(ConstValue::I32(c2))) =
        (func.const_value(inv_idx), func.const_value(other_idx))
    {
        return c1 != c2;
    }
    // 2. other_idx is an induction variable starting strictly above/below inv_idx
    let ivs = analyze_loop_induction_variables(func, header, pre_header, loop_blocks);
    for iv in &ivs {
        let (origin_param, offset) = resolve_loop_param_alias(func, header, loop_blocks, other_idx)
            .unwrap_or((other_idx, 0));
        if iv.param == origin_param
            && iv.scale == 1
            && is_iv_disjoint_from_inv(func, iv, inv_idx, offset)
        {
            return true;
        }
    }

    // 3. other_idx is AddI32(inv_idx, const != 0) or SubI32(inv_idx, const != 0),
    //    ONLY when `inv_idx` is actually loop-invariant (not defined in `loop_blocks`).
    let inv_defined_in_loop = loop_blocks.iter().any(|&b_id| {
        let b = func.block(b_id);
        b.params.contains(&inv_idx) || b.insts.contains(&inv_idx)
    });
    if !inv_defined_in_loop {
        if let Some(other_node) = func.node(other_idx) {
            match other_node.op {
                OpCode::AddI32 | OpCode::AddI32Ovf => {
                    let ops = other_node.operands();
                    if ops.len() == 2 {
                        if ops[0] == inv_idx {
                            if let Some(ConstValue::I32(off)) = func.const_value(ops[1]) {
                                if off != 0 {
                                    return true;
                                }
                            }
                        } else if ops[1] == inv_idx {
                            if let Some(ConstValue::I32(off)) = func.const_value(ops[0]) {
                                if off != 0 {
                                    return true;
                                }
                            }
                        }
                    }
                }
                OpCode::SubI32 | OpCode::SubI32Ovf => {
                    let ops = other_node.operands();
                    if ops.len() == 2 && ops[0] == inv_idx {
                        if let Some(ConstValue::I32(off)) = func.const_value(ops[1]) {
                            if off != 0 {
                                return true;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    false
}
