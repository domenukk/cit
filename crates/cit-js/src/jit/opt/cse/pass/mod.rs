use super::fold_misc::try_algebraic_fold;
use super::*;

type CalleeSummaryMap =
    HashMap<crate::jit::ir::CalleeId, crate::jit::opt::sra::CalleeEscapeSummary>;

fn is_call_direct_read_only(
    func: &IrFunction,
    inst: ValueId,
    callee_summaries: &CalleeSummaryMap,
) -> bool {
    matches!(
        func.callee_ref(inst),
        Some(CalleeRef::Direct { callee_id, .. })
            if callee_summaries.get(callee_id).is_some_and(|s| s.is_read_only)
    )
}

/// Returns `true` if `func` performs no heap writes outside a one-shot entry block
/// and every `CallDirect` invokes a callee proven read-only.
pub(super) fn func_is_read_only_heap(
    func: &IrFunction,
    callee_summaries: &CalleeSummaryMap,
) -> bool {
    let entry = func.entry();
    let entry_has_preds = func.blocks().iter().any(|b| match &b.term {
        Terminator::Jump { target, .. } => *target == entry,
        Terminator::Brif { then_block, else_block, .. } => {
            *then_block == entry || *else_block == entry
        }
        _ => false,
    });
    for (bi, block) in func.blocks().iter().enumerate() {
        let b_id = BlockId(bi as u32);
        let is_one_shot_entry = b_id == entry && !entry_has_preds;
        for &inst in block.insts() {
            if let Some(node) = func.node(inst) {
                match node.op {
                    OpCode::SetField
                    | OpCode::Store
                    | OpCode::StoreRaw
                    | OpCode::StoreContextSlot
                        if !is_one_shot_entry =>
                    {
                        return false;
                    }
                    OpCode::SetField
                    | OpCode::Store
                    | OpCode::StoreRaw
                    | OpCode::StoreContextSlot => {}
                    OpCode::CallDirect => {
                        if !is_call_direct_read_only(func, inst, callee_summaries) {
                            return false;
                        }
                    }
                    OpCode::Alloc
                    | OpCode::CreateContext
                    | OpCode::ConstNull
                    | OpCode::ConstUndefined
                    | OpCode::IsNull
                    | OpCode::IsUndefined
                    | OpCode::IsNullOrUndefined
                    | OpCode::CmpStrictVal
                    | OpCode::BoxI32Val
                    | OpCode::BoxF64Val
                    | OpCode::BoxBoolVal
                    | OpCode::ArrayLen
                    | OpCode::SliceArray
                    | OpCode::GcSafepoint => {}
                    other if effect_of(other) >= Effect::WritesMem => {
                        return false;
                    }
                    _ => {}
                }
            }
        }
    }
    true
}

pub fn run_cse(func: &mut IrFunction) {
    let empty = HashMap::new();
    run_cse_with_callees(func, &empty);
}

fn collect_loop_header_writes(
    func: &IrFunction,
    idom: &FxHashMap<BlockId, BlockId>,
    callee_summaries: &CalleeSummaryMap,
) -> FxHashMap<BlockId, Vec<(ValueId, Node)>> {
    let loops = crate::jit::opt::loops::find_natural_loops(func, idom);
    let mut loop_header_writes: FxHashMap<BlockId, Vec<(ValueId, Node)>> = FxHashMap::default();
    for lp in &loops {
        for &b_id in &lp.blocks {
            for &inst_id in func.block(b_id).insts() {
                if let Some(node) = func.node(inst_id) {
                    let writes_mem = if node.op == OpCode::CallDirect
                        && is_call_direct_read_only(func, inst_id, callee_summaries)
                    {
                        false
                    } else {
                        effect_of(node.op) >= Effect::WritesMem
                    };
                    if writes_mem {
                        loop_header_writes
                            .entry(lp.header)
                            .or_default()
                            .push((inst_id, node.clone()));
                    }
                }
            }
        }
        let header_params_set: FxHashSet<ValueId> =
            func.block(lp.header).params.iter().copied().collect();
        let mut exit_blocks: FxHashSet<BlockId> = FxHashSet::default();
        for &b_id in &lp.blocks {
            let block = func.block(b_id);
            match &block.term {
                Terminator::Jump { target, .. } => {
                    if !lp.blocks.contains(target) {
                        exit_blocks.insert(*target);
                    }
                }
                Terminator::Brif { then_block, else_block, .. } => {
                    if !lp.blocks.contains(then_block) {
                        exit_blocks.insert(*then_block);
                    }
                    if !lp.blocks.contains(else_block) {
                        exit_blocks.insert(*else_block);
                    }
                }
                _ => {}
            }
        }
        for eb_id in exit_blocks {
            let exit_params_set: FxHashSet<ValueId> =
                func.block(eb_id).params.iter().copied().collect();
            for &inst_id in func.block(eb_id).insts() {
                if let Some(node) = func.node(inst_id) {
                    if matches!(node.op, OpCode::Store | OpCode::StoreRaw) {
                        let ops = node.operands();
                        if ops.len() >= 3
                            && (header_params_set.contains(&ops[2])
                                || exit_params_set.contains(&ops[2]))
                        {
                            loop_header_writes
                                .entry(lp.header)
                                .or_default()
                                .push((inst_id, node.clone()));
                        }
                    } else if node.op == OpCode::SetField {
                        let ops = node.operands();
                        if ops.len() >= 2
                            && (header_params_set.contains(&ops[1])
                                || exit_params_set.contains(&ops[1]))
                        {
                            loop_header_writes
                                .entry(lp.header)
                                .or_default()
                                .push((inst_id, node.clone()));
                        }
                    }
                }
            }
        }
    }
    loop_header_writes
}

pub fn run_cse_with_callees(func: &mut IrFunction, callee_summaries: &CalleeSummaryMap) {
    narrow_demoted_float_phis(func);
    if func.blocks().is_empty() {
        return;
    }

    let (dom_children, idom, preds) = compute_dominator_tree(func);
    propagate_block_param_copies(func, &idom, &preds);

    let is_read_only = func_is_read_only_heap(func, callee_summaries);
    let loop_header_writes = collect_loop_header_writes(func, &idom, callee_summaries);

    let mut scope_stack: Vec<FxHashMap<ExprKey, ValueId>> = Vec::new();
    let epochs: FxHashMap<Partition, u64> = FxHashMap::default();

    let entry = func.entry();
    let mut store_fwd: Vec<FxHashMap<Partition, (ValueId, u64)>> = Vec::new();
    let mut ctx = CseContext {
        dom_children: &dom_children,
        preds: &preds,
        scope_stack: &mut scope_stack,
        store_fwd: &mut store_fwd,
        entry_immutable_fwd: FxHashMap::default(),
        post_entry_epochs: FxHashMap::default(),
        loop_header_writes: &loop_header_writes,
        replacements: FxHashMap::default(),
        is_read_only,
    };
    visit_block(func, entry, &mut ctx, epochs, 0);
    if !ctx.replacements.is_empty() {
        func.replace_uses_batch(&ctx.replacements);
    }
}

type DominatorTree = (Vec<Vec<BlockId>>, FxHashMap<BlockId, BlockId>, Vec<Vec<BlockId>>);

struct CseContext<'a> {
    dom_children: &'a [Vec<BlockId>],
    preds: &'a [Vec<BlockId>],
    scope_stack: &'a mut Vec<FxHashMap<ExprKey, ValueId>>,
    store_fwd: &'a mut Vec<FxHashMap<Partition, (ValueId, u64)>>,
    entry_immutable_fwd: FxHashMap<Partition, (ValueId, u64)>,
    post_entry_epochs: FxHashMap<Partition, u64>,
    loop_header_writes: &'a FxHashMap<BlockId, Vec<(ValueId, Node)>>,
    replacements: FxHashMap<ValueId, ValueId>,
    is_read_only: bool,
}

fn compute_dominator_tree(func: &IrFunction) -> DominatorTree {
    let num_blocks = func.blocks().len();
    let mut preds: Vec<Vec<BlockId>> = vec![Vec::new(); num_blocks];
    for (i, b) in func.blocks().iter().enumerate() {
        let b_id = BlockId(i as u32);
        match &b.term {
            crate::jit::ir::Terminator::Jump { target, .. } => {
                if let Some(p) = preds.get_mut(target.0 as usize) {
                    p.push(b_id);
                }
            }
            crate::jit::ir::Terminator::Brif { then_block, else_block, .. } => {
                if let Some(p) = preds.get_mut(then_block.0 as usize) {
                    p.push(b_id);
                }
                if let Some(p) = preds.get_mut(else_block.0 as usize) {
                    p.push(b_id);
                }
            }
            crate::jit::ir::Terminator::Return { .. }
            | crate::jit::ir::Terminator::EntryBail { .. } => {}
        }
    }

    let idom = crate::jit::opt::loops::compute_idom(func);

    let mut children: Vec<Vec<BlockId>> = vec![Vec::new(); num_blocks];
    for (&b, &parent) in &idom {
        if b != parent {
            if let Some(c) = children.get_mut(parent.0 as usize) {
                c.push(b);
            }
        }
    }

    for list in &mut children {
        list.sort_by_key(|id| id.0);
    }

    (children, idom, preds)
}

#[inline]
fn resolve_replacement(map: &FxHashMap<ValueId, ValueId>, mut v: ValueId) -> ValueId {
    let limit = map.len();
    for _ in 0..limit {
        let Some(&next) = map.get(&v) else {
            break;
        };
        if next == v {
            break;
        }
        v = next;
    }
    v
}

fn visit_block_inst(
    func: &mut IrFunction,
    block_id: BlockId,
    inst_id: ValueId,
    ctx: &mut CseContext<'_>,
    epochs: &mut FxHashMap<Partition, u64>,
    ebb_start_depth: usize,
    to_remove: &mut Vec<ValueId>,
) {
    if !ctx.replacements.is_empty() {
        func.rewrite_inst_operands(inst_id, &ctx.replacements);
    }
    let Some(node) = func.node(inst_id).cloned() else {
        return;
    };

    let eff = effect_of(node.op);
    let writes_mem = if node.op == OpCode::CallDirect && ctx.is_read_only {
        false
    } else {
        eff >= Effect::WritesMem
    };

    if writes_mem {
        invalidate_store_fwd_for_write(func, inst_id, &node, ctx.store_fwd);
        bump_epochs_for_write(func, inst_id, &node, epochs);
        record_store_value(func, inst_id, &node, ctx.store_fwd, epochs);
        return;
    }

    if let Some(fwd_val) = try_store_load_forward(
        func,
        inst_id,
        &node,
        &ctx.store_fwd[if ctx.is_read_only { 0 } else { ebb_start_depth }..],
        epochs,
    )
    .or_else(|| {
        if ctx.entry_immutable_fwd.is_empty() {
            None
        } else {
            try_store_load_forward(
                func,
                inst_id,
                &node,
                std::slice::from_ref(&ctx.entry_immutable_fwd),
                &ctx.post_entry_epochs,
            )
        }
    }) {
        let target = resolve_replacement(&ctx.replacements, fwd_val);
        if target != inst_id {
            ctx.replacements.insert(inst_id, target);
            to_remove.push(inst_id);
        }
        return;
    }

    let expr_key = derive_expr_key(func, inst_id, &node, epochs);
    if let Some(ref key) = expr_key {
        let is_mem = matches!(key, ExprKey::ReadMem { .. });
        let min_scope_depth = if is_mem && node.op != OpCode::ArrayLen && !ctx.is_read_only {
            ebb_start_depth
        } else {
            0
        };
        let mut hit = None;
        for scope in ctx.scope_stack[min_scope_depth..].iter().rev() {
            if let Some(&canon) = scope.get(key) {
                hit = Some(canon);
                break;
            }
        }
        if let Some(canon) = hit {
            let target = resolve_replacement(&ctx.replacements, canon);
            if target != inst_id {
                ctx.replacements.insert(inst_id, target);
                to_remove.push(inst_id);
            }
            return;
        }
    }

    if let Some(folded) = try_algebraic_fold(func, inst_id, &node, block_id) {
        let target = resolve_replacement(&ctx.replacements, folded);
        if target != inst_id {
            ctx.replacements.insert(inst_id, target);
            to_remove.push(inst_id);
        }
        if let Some(top_scope) = ctx.scope_stack.last_mut() {
            if let Some(key) = expr_key {
                top_scope.insert(key, target);
            }
            if let Some(folded_node) = func.node(target).cloned() {
                if let Some(fk) = derive_expr_key(func, target, &folded_node, epochs) {
                    top_scope.insert(fk, target);
                }
            }
        }
        return;
    }

    if let Some(key) = expr_key {
        if let Some(top_scope) = ctx.scope_stack.last_mut() {
            top_scope.insert(key, inst_id);
            record_load_value(func, inst_id, &node, ctx.store_fwd, epochs);
        }
    } else {
        record_load_value(func, inst_id, &node, ctx.store_fwd, epochs);
    }
}

fn visit_block(
    func: &mut IrFunction,
    block_id: BlockId,
    ctx: &mut CseContext<'_>,
    mut epochs: FxHashMap<Partition, u64>,
    ebb_start_depth: usize,
) {
    ctx.scope_stack.push(FxHashMap::default());
    ctx.store_fwd.push(FxHashMap::default());

    if let Some(writes) = ctx.loop_header_writes.get(&block_id) {
        for (inst_id, node) in writes {
            invalidate_store_fwd_for_write(func, *inst_id, node, ctx.store_fwd);
            bump_epochs_for_write(func, *inst_id, node, &mut epochs);
        }
    }

    let insts = func.block(block_id).insts.clone();
    let mut to_remove = Vec::new();

    for inst_id in insts {
        visit_block_inst(
            func,
            block_id,
            inst_id,
            ctx,
            &mut epochs,
            ebb_start_depth,
            &mut to_remove,
        );
    }

    if !to_remove.is_empty() {
        let dead_set: FxHashSet<ValueId> = to_remove.into_iter().collect();
        func.remove_insts_in_block(block_id, &dead_set);
    }
    if !ctx.replacements.is_empty() {
        func.rewrite_block_terminator(block_id, &ctx.replacements);
    }

    if block_id == func.entry() && ctx.preds.get(block_id.0 as usize).is_none_or(Vec::is_empty) {
        if !ctx.replacements.is_empty() && func.blocks().len() > 1 {
            func.replace_uses_batch(&ctx.replacements);
            ctx.replacements.clear();
        }
        let mut immut = vec![ctx.store_fwd[0].clone()];
        let mut post_ep = epochs.clone();
        for (bi, blk) in func.blocks().iter().enumerate() {
            let b_id = BlockId(bi as u32);
            if b_id == block_id {
                continue;
            }
            for &iid in blk.insts() {
                if let Some(n) = func.node(iid) {
                    if effect_of(n.op) >= Effect::WritesMem {
                        invalidate_store_fwd_for_write(func, iid, n, &mut immut);
                        bump_epochs_for_write(func, iid, n, &mut post_ep);
                    }
                }
            }
        }
        ctx.entry_immutable_fwd = immut.pop().unwrap_or_default();
        ctx.post_entry_epochs = post_ep;
    }

    let kids = ctx.dom_children.get(block_id.0 as usize).map(Vec::as_slice).unwrap_or(&[]);
    if let Some((&last_child, init_children)) = kids.split_last() {
        let child_ebb_for = |child_id: BlockId, scope_len: usize, is_ro: bool| {
            let pred_count = ctx.preds.get(child_id.0 as usize).map_or(0, Vec::len);
            if pred_count <= 1 || is_ro {
                ebb_start_depth
            } else {
                scope_len
            }
        };
        let scope_len = ctx.scope_stack.len();
        let is_ro = ctx.is_read_only;
        for &child_id in init_children {
            let child_ebb_start = child_ebb_for(child_id, scope_len, is_ro);
            visit_block(func, child_id, ctx, epochs.clone(), child_ebb_start);
        }
        let last_ebb_start = child_ebb_for(last_child, scope_len, is_ro);
        visit_block(func, last_child, ctx, epochs, last_ebb_start);
    }

    ctx.scope_stack.pop();
    ctx.store_fwd.pop();
}

#[inline]
fn bases_provably_disjoint(func: &IrFunction, a: ValueId, b: ValueId) -> bool {
    match (func.resolve_origin_alloc(a), func.resolve_origin_alloc(b)) {
        (Some(alloc_a), Some(alloc_b)) => alloc_a != alloc_b,
        _ => false,
    }
}

mod store_fwd;
use store_fwd::*;

fn is_commutative(op: OpCode) -> bool {
    matches!(
        op,
        OpCode::AddI32
            | OpCode::AddI32Ovf
            | OpCode::MulI32
            | OpCode::MulI32Ovf
            | OpCode::BitAndI32
            | OpCode::BitOrI32
            | OpCode::BitXorI32
            | OpCode::AddF64
            | OpCode::MulF64
            | OpCode::CmpEqI32
            | OpCode::CmpNeI32
            | OpCode::CmpEqF64
            | OpCode::CmpNeF64
            | OpCode::CmpStrictVal
            | OpCode::CmpLooseVal
    )
}

fn derive_load_expr_key(
    func: &IrFunction,
    node: &Node,
    epochs: &FxHashMap<Partition, u64>,
) -> Option<ExprKey> {
    let (addr_0, addr_1, raw_kind_tag) = match node.operands {
        Operands::Load { addr, .. } => (addr[0].0, addr[1].0, 0u32),
        Operands::LoadRaw { addr, kind, .. } => (addr[0].0, addr[1].0, u32::from(kind as u8) + 1),
        _ => {
            let ops = node.operands();
            if ops.len() >= 2 {
                (ops[0].0, ops[1].0, 0u32)
            } else {
                return None;
            }
        }
    };
    let raw_base = ValueId(addr_0);
    let base = canonical_base(func, raw_base);
    let ik = get_index_key(func, ValueId(addr_1));
    let ep = compute_array_elem_epoch(func, raw_base, base.0, &ik, epochs);
    Some(ExprKey::ReadMem {
        op: node.op,
        operands: [base.0, addr_1, raw_kind_tag],
        len: if node.op == OpCode::LoadRaw { 3 } else { 2 },
        epoch: ep,
        ty: node.ty,
    })
}

fn derive_read_mem_expr_key(
    func: &IrFunction,
    inst_id: ValueId,
    node: &Node,
    epochs: &FxHashMap<Partition, u64>,
) -> Option<ExprKey> {
    match node.op {
        OpCode::GetField => {
            let meta_opt = func.field_meta(inst_id).or_else(|| match &node.operands {
                Operands::GetField { meta, .. } => Some(meta.clone()),
                _ => None,
            });
            let meta_part =
                meta_opt.and_then(|m| m.as_mono()).map(|(s, sl)| (s.as_u32(), sl.as_u32()));
            let ops = node.operands();
            if let (Some((shape_id, slot_index)), false) = (meta_part, ops.is_empty()) {
                let base = canonical_base(func, ops[0]);
                let ep = compute_field_epoch(func, ops[0], base.0, shape_id, slot_index, epochs);
                Some(ExprKey::ReadMem {
                    op: node.op,
                    operands: [base.0, shape_id, slot_index],
                    len: 3,
                    epoch: ep,
                    ty: node.ty,
                })
            } else {
                None
            }
        }
        OpCode::LoadContextSlot => {
            let ops = node.operands();
            if ops.len() >= 2 {
                if let Some(ConstValue::I32(s)) = func.const_value(ops[1]) {
                    let base = canonical_base(func, ops[0]);
                    let ep = compute_context_epoch(func, ops[0], base.0, s as u32, epochs);
                    Some(ExprKey::ReadMem {
                        op: node.op,
                        operands: [base.0, ops[1].0, 0],
                        len: 2,
                        epoch: ep,
                        ty: node.ty,
                    })
                } else {
                    None
                }
            } else {
                None
            }
        }
        OpCode::Load | OpCode::LoadRaw => derive_load_expr_key(func, node, epochs),
        OpCode::ArrayLen => {
            let ops = node.operands();
            if !ops.is_empty() {
                let base = canonical_base(func, ops[0]);
                let part = Partition::ArrayLen(base.0);
                let ep = *epochs.get(&part).unwrap_or(&0)
                    + *epochs.get(&Partition::GlobalHeap).unwrap_or(&0);
                Some(ExprKey::ReadMem {
                    op: node.op,
                    operands: [base.0, 0, 0],
                    len: 1,
                    epoch: ep,
                    ty: node.ty,
                })
            } else {
                None
            }
        }
        _ => None,
    }
}

fn derive_expr_key(
    func: &IrFunction,
    inst_id: ValueId,
    node: &Node,
    epochs: &FxHashMap<Partition, u64>,
) -> Option<ExprKey> {
    match node.op {
        OpCode::ConstI32 => {
            if let Operands::ConstI32(c) = node.operands {
                Some(ExprKey::ConstI32(c))
            } else {
                None
            }
        }
        OpCode::ConstF64 => match node.operands {
            Operands::ConstF64(f) => Some(ExprKey::ConstF64(f.to_bits())),
            Operands::ConstPtr(p) => Some(ExprKey::ConstPtr(p)),
            _ => None,
        },
        OpCode::ConstNull => Some(ExprKey::ConstNull),
        OpCode::ConstUndefined => Some(ExprKey::ConstUndefined),
        OpCode::GetField
        | OpCode::LoadContextSlot
        | OpCode::Load
        | OpCode::LoadRaw
        | OpCode::ArrayLen => derive_read_mem_expr_key(func, inst_id, node, epochs),
        _ => {
            if effect_of(node.op) == Effect::Pure {
                let slice = node.operands();
                let len = slice.len().min(3) as u8;
                let mut ops = [0u32; 3];
                for (i, &v) in slice.iter().take(3).enumerate() {
                    ops[i] = v.0;
                }
                if is_commutative(node.op) && len == 2 && ops[0] > ops[1] {
                    ops.swap(0, 1);
                }
                Some(ExprKey::Pure { op: node.op, operands: ops, len })
            } else {
                None
            }
        }
    }
}

pub(super) const MAX_POWER_OF_TWO_MOD_DIVISOR: f64 = 1_073_741_824.0;
