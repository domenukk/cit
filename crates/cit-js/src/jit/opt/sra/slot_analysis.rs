//! Slot index resolution, bounds checks, and escape classification for SRA.

use super::*;

/// Helper extracting slot index for GetField or Load on `alloc_id` or an alias.
pub(super) fn get_load_slot(
    func: &IrFunction,
    inst_id: ValueId,
    node: &crate::jit::ir::Node,
    aliases: &HashSet<ValueId>,
    alloc_shape: ShapeId,
) -> Option<u32> {
    match node.op {
        OpCode::GetField => {
            if let Operands::GetField { base, meta } = &node.operands {
                if aliases.contains(&base[0]) {
                    return meta.resolve_slot_for_shape(alloc_shape);
                }
            }
            let ops = node.operands();
            if !ops.is_empty() && aliases.contains(&ops[0]) {
                if let Some(meta) = func.field_meta(inst_id) {
                    return meta.resolve_slot_for_shape(alloc_shape);
                }
            }
            None
        }
        OpCode::Load | OpCode::LoadRaw | OpCode::LoadContextSlot => {
            if node.op == OpCode::LoadRaw
                && func.load_raw_kind(inst_id).is_none_or(|k| {
                    !k.is_lossless_roundtrip_store() || ShapeId(k.shape_id()) != alloc_shape
                })
            {
                return None;
            }
            let ops = node.operands();
            if ops.len() >= 2 && aliases.contains(&ops[0]) && !aliases.contains(&ops[1]) {
                if let Some(ConstValue::I32(s)) = func.const_value(ops[1]) {
                    if s >= 0 {
                        return Some(s as u32);
                    }
                }
            }
            None
        }
        _ => None,
    }
}

/// Helper extracting (slot, val) for SetField or Store on `alloc_id` or an alias.
pub(super) fn get_store_slot(
    func: &IrFunction,
    inst_id: ValueId,
    node: &crate::jit::ir::Node,
    aliases: &HashSet<ValueId>,
    alloc_shape: ShapeId,
) -> Option<(u32, ValueId)> {
    match node.op {
        OpCode::SetField => {
            if let Operands::SetField { addr, meta } = &node.operands {
                if aliases.contains(&addr[0]) && !aliases.contains(&addr[1]) {
                    let slot = meta.resolve_slot_for_shape(alloc_shape)?;
                    return Some((slot, addr[1]));
                }
            }
            let ops = node.operands();
            if ops.len() >= 2 && aliases.contains(&ops[0]) && !aliases.contains(&ops[1]) {
                if let Some(meta) = func.field_meta(inst_id) {
                    let slot = meta.resolve_slot_for_shape(alloc_shape)?;
                    return Some((slot, ops[1]));
                }
            }
            None
        }
        OpCode::Store | OpCode::StoreRaw | OpCode::StoreContextSlot => {
            if node.op == OpCode::StoreRaw
                && func.store_raw_kind(inst_id).is_none_or(|k| {
                    !k.is_lossless_roundtrip_store() || ShapeId(k.shape_id()) != alloc_shape
                })
            {
                return None;
            }
            let ops = node.operands();
            if ops.len() >= 3
                && aliases.contains(&ops[0])
                && !aliases.contains(&ops[1])
                && !aliases.contains(&ops[2])
            {
                if let Some(ConstValue::I32(s)) = func.const_value(ops[1]) {
                    if s >= 0 {
                        return Some((s as u32, ops[2]));
                    }
                }
            }
            None
        }
        _ => None,
    }
}

/// Returns `true` when `node` is a `Load` on an alias of the allocation with a
/// compile-time-constant index that is provably out of bounds
/// (`idx >= num_slots`).
///
/// Such a read has no backing slot: in JavaScript it must yield `undefined`, so
/// the checked `Load` has to FAIL CLOSED (bail to the interpreter) exactly like
/// the runtime-index OOB path and the Tier-1 CNP backend already do. Scalar
/// replacement would instead fold it to a phantom `0` (see the
/// `slot_map.entry(slot).or_insert_with(...)` default in
/// [`eliminate_or_sink_allocation`]) and drop the bounds-check bail edge,
/// silently diverging from the interpreter oracle. Detecting it here lets
/// [`classify_allocation`] disqualify the allocation from SRA so the checked
/// `Load` survives to the backend, which bails correctly.
///
/// Note: only `Load` (reads) are considered. A constant-index OOB *store*
/// (`a[5] = 9`) legitimately grows the array in JS and never produces a wrong
/// read value on its own, so it does not force disqualification here.
pub(super) fn constant_load_out_of_bounds(
    func: &IrFunction,
    node: &crate::jit::ir::Node,
    aliases: &HashSet<ValueId>,
    num_slots: u32,
) -> bool {
    match node.op {
        OpCode::Load | OpCode::LoadRaw | OpCode::LoadContextSlot => {
            let ops = node.operands();
            if ops.len() < 2 || !aliases.contains(&ops[0]) || aliases.contains(&ops[1]) {
                return false;
            }
            match func.const_value(ops[1]) {
                Some(ConstValue::I32(s)) => s >= 0 && (s as u32) >= num_slots,
                _ => false,
            }
        }
        _ => false,
    }
}

/// Returns `true` when `node` is a `Store`/`SetField` on an alias of the
/// allocation with a compile-time-constant index/slot that is provably out of
/// bounds (`idx >= num_slots`).
///
/// In JavaScript a constant-index OOB store GROWS the object: `a[5] = 9` on a
/// length-3 array sets `a.length` to 6, and assigning a brand-new object field
/// adds a slot. Scalar replacement instead folds the store into a phantom slot,
/// drops the `Alloc`, and later rewrites `ArrayLen` to the STALE pre-growth
/// `num_slots` (see the `get_or_create_const_i32(num_slots)` materialization in
/// the sink path), so any subsequent `a.length` (or length-dependent
/// computation) silently diverges from the interpreter oracle on Tier-2.
/// Detecting it here lets [`classify_allocation`] disqualify the allocation from
/// SRA so the checked store and `ArrayLen` survive to the backend, which bails
/// to the interpreter (which grows the array/object correctly) — matching
/// Tier-1 CNP and the constant-OOB *read* path ([`constant_load_out_of_bounds`]).
///
/// Mirrors [`get_store_slot`]'s operand shape so it fires on exactly the stores
/// that would otherwise be (incorrectly) scalar-replaced. Negative and
/// runtime/variable indices are not matched here (`get_store_slot` also rejects
/// them, so they already fall through to the bail path). In-bounds stores
/// (`idx < num_slots`) are left untouched and stay natively scalar-replaced.
pub(super) fn constant_store_out_of_bounds(
    func: &IrFunction,
    inst_id: ValueId,
    node: &crate::jit::ir::Node,
    aliases: &HashSet<ValueId>,
    num_slots: u32,
    alloc_shape: ShapeId,
) -> bool {
    match node.op {
        OpCode::SetField => {
            if let Operands::SetField { addr, meta } = &node.operands {
                if aliases.contains(&addr[0]) && !aliases.contains(&addr[1]) {
                    return meta.resolve_slot_for_shape(alloc_shape).is_none_or(|s| s >= num_slots);
                }
            }
            let ops = node.operands();
            if ops.len() >= 2 && aliases.contains(&ops[0]) && !aliases.contains(&ops[1]) {
                if let Some(meta) = func.field_meta(inst_id) {
                    return meta.resolve_slot_for_shape(alloc_shape).is_none_or(|s| s >= num_slots);
                }
            }
            false
        }
        OpCode::Store | OpCode::StoreRaw | OpCode::StoreContextSlot => {
            let ops = node.operands();
            if ops.len() < 3
                || !aliases.contains(&ops[0])
                || aliases.contains(&ops[1])
                || aliases.contains(&ops[2])
            {
                return false;
            }
            match func.const_value(ops[1]) {
                Some(ConstValue::I32(s)) => s >= 0 && (s as u32) >= num_slots,
                _ => false,
            }
        }
        _ => false,
    }
}

pub(super) struct SraSlotAnalysis {
    has_cold_escape: bool,
    has_raw_access: bool,
    slot_types: HashMap<u32, crate::jit::ir::IrType>,
    slot_has_store: HashSet<u32>,
    slot_has_load: HashSet<u32>,
    slot_stores: HashMap<u32, Vec<(BlockId, ValueId)>>,
    slot_loads: HashMap<u32, Vec<BlockId>>,
    slot_load_before_store: HashSet<u32>,
}

pub(super) fn check_alloc_term_escape(
    func: &IrFunction,
    block: &crate::jit::ir::Block,
    is_cold: bool,
    aliases: &HashSet<ValueId>,
    cold_blocks: &HashSet<BlockId>,
    has_cold_escape: &mut bool,
) -> bool {
    match &block.term {
        Terminator::Jump { target, args } => {
            for (idx, &arg) in args.iter().enumerate() {
                if aliases.contains(&arg) {
                    if cold_blocks.contains(target) {
                        *has_cold_escape = true;
                    } else {
                        let target_block = func.block(*target);
                        if idx >= target_block.params.len()
                            || !aliases.contains(&target_block.params[idx])
                        {
                            return false;
                        }
                    }
                }
            }
        }
        Terminator::Brif { cond, then_block, then_args, else_block, else_args } => {
            if aliases.contains(cond) {
                return false;
            }
            for (idx, &arg) in then_args.iter().enumerate() {
                if aliases.contains(&arg) {
                    if cold_blocks.contains(then_block) {
                        *has_cold_escape = true;
                    } else {
                        let tb = func.block(*then_block);
                        if idx >= tb.params.len() || !aliases.contains(&tb.params[idx]) {
                            return false;
                        }
                    }
                }
            }
            for (idx, &arg) in else_args.iter().enumerate() {
                if aliases.contains(&arg) {
                    if cold_blocks.contains(else_block) {
                        *has_cold_escape = true;
                    } else {
                        let eb = func.block(*else_block);
                        if idx >= eb.params.len() || !aliases.contains(&eb.params[idx]) {
                            return false;
                        }
                    }
                }
            }
        }
        Terminator::Return { value } => {
            if value.is_some_and(|v| aliases.contains(&v)) {
                if is_cold {
                    *has_cold_escape = true;
                } else {
                    return false;
                }
            }
        }
        Terminator::EntryBail { .. } => {}
    }
    true
}

pub(super) fn verify_multi_block_slot_stores(
    func: &IrFunction,
    def_b_id: BlockId,
    idom: &rustc_hash::FxHashMap<BlockId, BlockId>,
    analysis: &SraSlotAnalysis,
) -> bool {
    for slot in &analysis.slot_has_load {
        if !analysis.slot_has_store.contains(slot) {
            return false;
        }
    }
    if !analysis.has_raw_access && !analysis.slot_load_before_store.is_empty() {
        return false;
    }
    let num_blocks = func.blocks().len();
    let natural_loops = crate::jit::opt::loops::find_natural_loops(func, idom);
    for (&slot, stores) in &analysis.slot_stores {
        if stores.iter().all(|(b, _)| *b == def_b_id) {
            continue;
        }
        if analysis.has_cold_escape {
            return false;
        }
        if !analysis.slot_has_load.contains(&slot) {
            continue;
        }
        if analysis.slot_load_before_store.contains(&slot) {
            return false;
        }
        let Some(lbs) = analysis.slot_loads.get(&slot) else {
            return false;
        };
        if lbs.iter().all(|&lb| lb == def_b_id) {
            continue;
        }
        if lbs.contains(&def_b_id) {
            return false;
        }
        let mut non_def_b: Option<(BlockId, ValueId)> = None;
        for &(b, v) in stores {
            if b != def_b_id {
                if let Some((prev_b, _)) = non_def_b {
                    if prev_b != b {
                        return false;
                    }
                }
                non_def_b = Some((b, v));
            }
        }
        let Some((dom_b, final_val)) = non_def_b else {
            return false;
        };
        if !crate::jit::opt::loops::dominates(def_b_id, dom_b, idom)
            || !lbs.iter().all(|&lb| crate::jit::opt::loops::dominates(dom_b, lb, idom))
        {
            return false;
        }
        let val_def_ok = (0..num_blocks).any(|bi| {
            let b = BlockId(bi as u32);
            (func.block(b).insts.contains(&final_val) || func.block(b).params.contains(&final_val))
                && crate::jit::opt::loops::dominates(b, dom_b, idom)
                && natural_loops.iter().all(|nl| {
                    !nl.blocks.contains(&b) || lbs.iter().all(|lb| nl.blocks.contains(lb))
                })
        });
        if !val_def_ok {
            return false;
        }
    }
    true
}

pub(super) fn check_fast_path_alloc_inst(
    func: &IrFunction,
    (def_b_id, b_id, inst_id): (BlockId, BlockId, ValueId),
    (alloc_id, num_slots, shape_id): (ValueId, u32, ShapeId),
    aliases: &HashSet<ValueId>,
    idom: &rustc_hash::FxHashMap<BlockId, BlockId>,
    analysis: &mut SraSlotAnalysis,
) -> bool {
    let Some(node) = func.node(inst_id) else {
        return true;
    };
    let ops = node.operands();
    if constant_load_out_of_bounds(func, node, aliases, num_slots) {
        return false;
    }
    if let Some(slot) = get_load_slot(func, inst_id, node, aliases, shape_id) {
        if slot >= num_slots || !crate::jit::opt::loops::dominates(def_b_id, b_id, idom) {
            return false;
        }
        if node.op == OpCode::LoadRaw {
            analysis.has_raw_access = true;
        }
        let load_ty = func.value_type(inst_id);
        if analysis.slot_types.insert(slot, load_ty).is_some_and(|t| t != load_ty) {
            return false;
        }
        analysis.slot_has_load.insert(slot);
        analysis.slot_loads.entry(slot).or_default().push(b_id);
        return true;
    }
    if constant_store_out_of_bounds(func, inst_id, node, aliases, num_slots, shape_id) {
        return false;
    }
    if let Some((slot, store_val)) = get_store_slot(func, inst_id, node, aliases, shape_id) {
        if slot >= num_slots {
            return false;
        }
        if node.op == OpCode::StoreRaw {
            analysis.has_raw_access = true;
        }
        let store_ty = func.value_type(store_val);
        if analysis.slot_types.insert(slot, store_ty).is_some_and(|t| t != store_ty) {
            return false;
        }
        if (b_id != def_b_id
            || !analysis
                .slot_stores
                .get(&slot)
                .is_some_and(|sts| sts.iter().any(|(sb, _)| *sb == def_b_id)))
            && analysis.slot_loads.get(&slot).is_some_and(|lbs| lbs.contains(&b_id))
        {
            analysis.slot_load_before_store.insert(slot);
        }
        analysis.slot_has_store.insert(slot);
        analysis.slot_stores.entry(slot).or_default().push((b_id, store_val));
        return true;
    }
    if node.op == OpCode::ArrayLen && ops.first().is_some_and(|b| aliases.contains(b)) {
        return shape_id == ShapeId(crate::value::ARRAY_SHAPE_ID);
    }
    match node.op {
        OpCode::IsNull | OpCode::IsUndefined | OpCode::IsNullOrUndefined => {
            ops.first() == Some(&alloc_id)
        }
        OpCode::CmpStrictVal
        | OpCode::CmpLooseVal
        | OpCode::CmpEqI32
        | OpCode::CmpNeI32
        | OpCode::CmpEqF64
        | OpCode::CmpNeF64 => {
            !ops.iter().any(|&op| op != alloc_id && !is_local_compare_operand(func, aliases, op))
        }
        _ => false,
    }
}

/// Analyzes all uses of `alloc_id` to determine whether it can be scalar replaced (`PureSra`),
/// sunk to cold branches (`SinkToCold`), or escapes on the fast path (`None`).
///
/// `num_slots` is the allocation's element count; it is used to fail closed on
/// constant-index out-of-bounds reads (see [`constant_load_out_of_bounds`]).
pub(super) fn classify_allocation(
    func: &IrFunction,
    alloc_id: ValueId,
    num_slots: u32,
    shape_id: ShapeId,
    cold_blocks: &HashSet<BlockId>,
) -> Option<Plan> {
    let num_blocks = func.blocks().len();
    let def_b_id = (0..num_blocks)
        .map(|i| BlockId(i as u32))
        .find(|&b_id| func.block(b_id).insts.contains(&alloc_id))?;

    let idom = crate::jit::opt::loops::compute_idom(func);
    let aliases = find_alloc_aliases(func, alloc_id);
    let mut analysis = SraSlotAnalysis {
        has_cold_escape: false,
        has_raw_access: false,
        slot_types: HashMap::new(),
        slot_has_store: HashSet::new(),
        slot_has_load: HashSet::new(),
        slot_stores: HashMap::new(),
        slot_loads: HashMap::new(),
        slot_load_before_store: HashSet::new(),
    };

    for i in 0..num_blocks {
        let b_id = BlockId(i as u32);
        let block = func.block(b_id);
        let is_cold = cold_blocks.contains(&b_id);

        for &inst_id in &block.insts {
            if aliases.contains(&inst_id) {
                continue;
            }
            let Some(node) = func.node(inst_id) else {
                continue;
            };
            if !node.operands().iter().any(|op| aliases.contains(op)) {
                continue;
            }
            if is_cold {
                analysis.has_cold_escape = true;
                continue;
            }
            if !check_fast_path_alloc_inst(
                func,
                (def_b_id, b_id, inst_id),
                (alloc_id, num_slots, shape_id),
                &aliases,
                &idom,
                &mut analysis,
            ) {
                return None;
            }
        }

        if !check_alloc_term_escape(
            func,
            block,
            is_cold,
            &aliases,
            cold_blocks,
            &mut analysis.has_cold_escape,
        ) {
            return None;
        }
    }

    if !verify_multi_block_slot_stores(func, def_b_id, &idom, &analysis) {
        return None;
    }

    for guard in func.entry_guards() {
        if aliases.contains(&guard.value) {
            analysis.has_cold_escape = true;
        }
    }

    if analysis.has_cold_escape {
        if analysis.has_raw_access {
            return None;
        }
        Some(Plan::SinkToCold)
    } else {
        Some(Plan::PureSra)
    }
}
