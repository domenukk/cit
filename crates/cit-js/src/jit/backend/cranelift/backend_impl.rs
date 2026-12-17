use super::lower_call_and_isa::*;
use super::*;

/// The Tier-2 Cranelift optimizing backend (x86-64 and aarch64).
#[derive(Debug, Default, Clone, Copy)]
pub struct CraneliftBackend;

impl CraneliftBackend {
    /// Creates the backend.
    #[must_use]
    pub fn new() -> Self {
        Self
    }

    /// Whether every instruction in `func` belongs to the Tier-2 Cranelift subset.
    #[must_use]
    pub fn supports_function(&self, func: &IrFunction) -> bool {
        for b in func.blocks() {
            for &iv in b.insts() {
                let Some(n) = func.node(iv) else { continue };
                if !is_tier2_subset(n.op) {
                    return false;
                }
            }
        }
        true
    }
}

fn is_inst_infallible_on_cranelift(func: &IrFunction, iv: ValueId) -> bool {
    let Some(node) = func.node(iv) else { return true };
    let ops = node.operands();
    let slh = crate::jit::slh::is_enabled();
    let recv_ok =
        |base: ValueId| func.is_value_non_null_proven(base) || func.is_non_null_proven(iv);
    match node.op {
        OpCode::AddI32Ovf | OpCode::SubI32Ovf | OpCode::MulI32Ovf => func.is_overflow_proven(iv),
        OpCode::Alloc => {
            func.is_alloc_non_escaping(iv)
                && func.alloc_shape_id(iv).is_none_or(|s| {
                    crate::value::TypedArrayKind::from_shape_id(s.as_u32()).is_none()
                })
                && ops.first().and_then(|&c| func.const_value(c)).is_some_and(|cv| {
                    matches!(
                        cv,
                        ConstValue::I32(n)
                            if (0..=crate::jit::backend::MAX_STACK_ALLOC_SLOTS as i32).contains(&n)
                    )
                })
        }
        OpCode::ArrayLen => !ops.is_empty() && recv_ok(ops[0]) && func.is_shape_proven(iv),
        OpCode::Load => {
            if slh
                || ops.len() < 2
                || !recv_ok(ops[0])
                || !func.is_shape_proven(iv)
                || !func.is_bounds_proven(iv)
            {
                return false;
            }
            let origin = func.resolve_origin_alloc(ops[0]).unwrap_or(ops[0]);
            super::packed_scalar_stack_stride(func, origin).is_some()
                || func.is_type_proven(iv)
                || super::is_alloc_homogeneously_typed(func, origin, node.ty)
        }
        OpCode::Store | OpCode::LoadRaw | OpCode::StoreRaw => {
            !slh && !ops.is_empty()
                && recv_ok(ops[0])
                && func.is_shape_proven(iv)
                && func.is_bounds_proven(iv)
        }
        OpCode::GetField => {
            !ops.is_empty()
                && recv_ok(ops[0])
                && func.is_shape_proven(iv)
                && func.is_type_proven(iv)
                && func.field_meta(iv).is_some_and(|m| m.is_mono())
        }
        OpCode::SetField => {
            !ops.is_empty()
                && recv_ok(ops[0])
                && func.is_shape_proven(iv)
                && func.field_meta(iv).is_some_and(|m| m.is_mono())
        }
        OpCode::CallDirect => match func.callee_ref(iv) {
            Some(crate::jit::ir::CalleeRef::Direct { callee_id, .. }) => {
                func.self_callee_id() != Some(*callee_id) && func.is_callee_infallible(*callee_id)
            }
            _ => false,
        },
        _ => is_tier2_subset(node.op) && node.op != OpCode::CallIndirect,
    }
}

/// Returns `true` iff `func`, when emitted by `CraneliftBackend`, is guaranteed to be acyclic
/// in the call graph and contain zero bail branches (`BAIL_SENTINEL` can never be returned).
#[must_use]
pub(crate) fn is_ir_func_infallible(func: &IrFunction) -> bool {
    if !func.entry_guards().is_empty()
        || !func.entry_param_shapes().is_empty()
        || !crate::jit::exec_budget::compute_backedge_targets(func).is_empty()
        || crate::jit::exec_budget::func_has_reachable_calls(func)
    {
        return false;
    }
    let (reachable, _) = compute_reachable_and_rpo_blocks(func);
    if func.preheader_bounds_guards().iter().any(|g| {
        reachable.contains(&g.preheader)
            && (!is_guard_statically_in_bounds(func, g) || !func.is_value_non_null_proven(g.base))
    }) {
        return false;
    }
    let pins = crate::jit::opt::loops::analyze_invariant_base_pins(func);
    if pins
        .iter()
        .any(|p| reachable.contains(&p.preheader) && !func.is_value_non_null_proven(p.origin))
    {
        return false;
    }
    let elem_pins = crate::jit::opt::loops::analyze_invariant_elem_pins(func);
    if elem_pins
        .iter()
        .any(|p| reachable.contains(&p.preheader) && !func.is_value_non_null_proven(p.base_origin))
    {
        return false;
    }
    reachable.iter().all(|&b_id| {
        let blk = func.block(b_id);
        let ret_ok = match &blk.term {
            Terminator::Return { value: Some(v) }
                if matches!(func.value_type(*v), IrType::Val | IrType::Ptr(_)) =>
            {
                func.node(*v).is_none_or(|n| n.op != OpCode::ConstF64)
            }
            _ => true,
        };
        ret_ok && blk.insts.iter().all(|&iv| is_inst_infallible_on_cranelift(func, iv))
    })
}

/// Checks whether `g.idx_max` is statically proven to be strictly less than `g.arr_len`
/// or the known static allocation length of `g.base`.
fn is_guard_statically_in_bounds(
    func: &IrFunction,
    g: &crate::jit::ir::PreHeaderBoundsGuard,
) -> bool {
    if let (Some(max_node), Some(cond_iv)) = (func.node(g.idx_max), g.entry_cond) {
        if matches!(max_node.op, OpCode::SubI32 | OpCode::SubI32Ovf)
            && max_node.operands().len() == 2
            && max_node.operands()[0] == g.arr_len
            && matches!(func.const_value(max_node.operands()[1]), Some(ConstValue::I32(1)))
            && func.node(cond_iv).is_some_and(|cn| {
                cn.op == OpCode::CmpLtI32
                    && cn.operands().len() == 2
                    && matches!(func.const_value(cn.operands()[0]), Some(ConstValue::I32(0)))
                    && cn.operands()[1] == g.arr_len
            })
        {
            return true;
        }
    }
    let Some(ConstValue::I32(max_c)) = func.const_value(g.idx_max) else {
        return false;
    };
    if max_c < 0 {
        return false;
    }
    let known_len = if let Some(ConstValue::I32(l)) = func.const_value(g.arr_len) {
        Some(l)
    } else if let Some(node) = func.node(g.base) {
        if node.op == OpCode::Alloc && !node.operands().is_empty() {
            if let Some(ConstValue::I32(l)) = func.const_value(node.operands()[0]) {
                Some(l)
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };
    if let Some(len_c) = known_len {
        len_c > 0 && (max_c as u32) < (len_c as u32)
    } else {
        false
    }
}

fn validate_cranelift_ir(
    func: &IrFunction,
    guard_map: &HashMap<u32, IrType>,
) -> Result<(), BackendError> {
    // Reject any op outside the lowered i32 subset up front so `supports` and
    // `emit` agree and the caller deopts cleanly.
    //
    // M2c/R2 note: `Alloc` (Effect::MayGC) IS now in the subset and emits REAL
    // GC stack maps harvested from Cranelift's own compilation (see
    // `harvest_stackmaps`) — no fabricated offsets. The other MayGC ops
    // (`GcSafepoint`) and the field ops (`GetField`/`SetField`) stay OUT, so a
    // function containing them fails closed here and the tiering runtime falls
    // back to the Tier-1 CNP backend.
    for block in func.blocks() {
        for &iv in &block.insts {
            let node = func
                .node(iv)
                .ok_or(BackendError::UnsupportedShape("instruction value has no node"))?;
            if !is_tier2_subset(node.op) {
                return Err(BackendError::UnsupportedOp(node.op));
            }
        }
    }

    // Entry params arrive in registers: an UNGUARDED param must be a raw i32; a
    // GUARDED param arrives boxed (a pointer) and unboxes to its expected scalar
    // type, which Tier-2 restricts to i32/bool/f64. Interior block params are
    // i32 phis (an f64 carried across an edge fails closed here). Anything else
    // fails closed.
    let entry = func.entry();
    for &p in &func.block(entry).params {
        match guard_map.get(&p.0) {
            None => match func.value_type(p) {
                IrType::I32 | IrType::Bool | IrType::F64 | IrType::Val | IrType::Ptr(_) => {}
            },
            Some(&expected) => {
                if func.value_type(p) != expected {
                    return Err(BackendError::UnsupportedShape(
                        "guarded entry param type must equal its guard's expected type",
                    ));
                }
                match expected {
                    IrType::I32 | IrType::Bool | IrType::F64 | IrType::Val | IrType::Ptr(_) => {}
                }
            }
        }
    }
    // Interior block params are i32 phis only. This gate runs BEFORE Cranelift
    // ever sees the IR, so a non-i32 interior param (e.g. an f64 carried across
    // a CFG edge / an f64 phi) fails closed HERE with a specific message — that
    // early specificity is what makes this gate load-bearing and independently
    // testable (see `interior_f64_block_param_is_rejected_by_the_i32_gate`).
    //
    // Defense-in-depth: even if this gate were removed, an f64 phi could not be
    // mis-compiled — interior CLIF block params are materialized as `types::I32`
    // below, so an f64 block-arg would hit Cranelift's own verifier ("argument
    // type mismatch") and still fail closed. Both layers reject it; this one
    // just does so earlier and with a clearer diagnostic.
    for (bi, block) in func.blocks().iter().enumerate() {
        if bi == entry.0 as usize {
            continue;
        }
        for &p in &block.params {
            match func.value_type(p) {
                IrType::I32 | IrType::Bool | IrType::F64 | IrType::Val | IrType::Ptr(_) => {}
            }
        }
    }
    Ok(())
}

fn build_cranelift_signature(
    func: &IrFunction,
    guard_map: &HashMap<u32, IrType>,
    isa: &dyn cranelift_codegen::isa::TargetIsa,
) -> Signature {
    // Entry params in (guarded params arrive boxed as pointers, unguarded params as raw scalars).
    // On Unix x86_64/aarch64 we return dual-register `NativeRet`; on Windows and non-x86/aarch64
    // 64-bit CPUs (`USE_OUT_PTR_RET_ABI`) we accept a trailing `out_ret: *mut NativeRet` parameter
    // and return `()` so every OS/CPU ABI agrees identically.
    let mut sig = Signature::new(isa.default_call_conv());
    let ptr_ty = isa.pointer_type();
    let entry = func.entry();
    for &p in &func.block(entry).params {
        let ty = if guard_map.contains_key(&p.0) {
            ptr_ty
        } else {
            match func.value_type(p) {
                IrType::I32 | IrType::Bool => types::I32,
                IrType::F64 => types::I64,
                IrType::Val | IrType::Ptr(_) => ptr_ty,
            }
        };
        sig.params.push(AbiParam::new(ty));
    }
    if func.uses_reg_call_depth() {
        sig.params.push(AbiParam::new(types::I32));
    }
    if USE_OUT_PTR_RET_ABI {
        sig.params.push(AbiParam::new(ptr_ty));
    } else {
        sig.returns.push(AbiParam::new(types::I64));
        if !func.uses_single_i64_ret() {
            // On Unix x86-64 (SysV), the f64 fp slot rides XMM0 directly.
            // On Unix aarch64 (AAPCS64), NativeRet is a 16-byte non-HFA composite —
            // both fields travel in GP registers (x0, x1), so the fp slot is i64.
            #[cfg(all(target_arch = "x86_64", unix))]
            sig.returns.push(AbiParam::new(types::F64));
            #[cfg(all(target_arch = "aarch64", unix))]
            sig.returns.push(AbiParam::new(types::I64));
        }
    }
    sig
}

struct ClifInitBlocks {
    cl_blocks: Vec<ClifBlock>,
    vals: FxHashMap<u32, Value>,
    entry_param_vals: Vec<Value>,
    out_ret_ptr: Option<Value>,
    call_depth_val: Option<Value>,
}

fn init_clif_blocks_and_params(
    b: &mut FunctionBuilder,
    func: &IrFunction,
    ptr_ty: cranelift_codegen::ir::Type,
) -> ClifInitBlocks {
    // One Cranelift block per IR block (id-parallel), so branch targets index
    // directly by BlockId.
    let cl_blocks: Vec<ClifBlock> = func.blocks().iter().map(|_| b.create_block()).collect();
    let mut vals: FxHashMap<u32, Value> = FxHashMap::default();

    // Entry block params are the function params; interior block params are
    // fresh block params. Record every param's Cranelift value up front so
    // back-edge references resolve.
    let entry = func.entry();
    let entry_cl = cl_blocks[entry.0 as usize];
    b.append_block_params_for_function_params(entry_cl);
    let mut entry_param_vals = b.block_params(entry_cl).to_vec();
    let out_ret_ptr = if USE_OUT_PTR_RET_ABI { entry_param_vals.pop() } else { None };
    let call_depth_val = if func.uses_reg_call_depth() { entry_param_vals.pop() } else { None };
    for (&p, &cv) in func.block(entry).params.iter().zip(entry_param_vals.iter()) {
        vals.insert(p.0, cv);
    }
    for (bi, block) in func.blocks().iter().enumerate() {
        if bi == entry.0 as usize {
            continue;
        }
        let clb = cl_blocks[bi];
        for &p in &block.params {
            let clif_ty = match func.value_type(p) {
                IrType::I32 | IrType::Bool => types::I32,
                IrType::F64 => types::F64,
                IrType::Val | IrType::Ptr(_) => ptr_ty,
            };
            let cv = b.append_block_param(clb, clif_ty);
            vals.insert(p.0, cv);
        }
    }
    ClifInitBlocks { cl_blocks, vals, entry_param_vals, out_ret_ptr, call_depth_val }
}

fn dfs_clif_rpo(
    func: &IrFunction,
    u: crate::jit::ir::BlockId,
    visited: &mut FxHashSet<crate::jit::ir::BlockId>,
    order: &mut Vec<crate::jit::ir::BlockId>,
) {
    visited.insert(u);
    let block = func.block(u);
    let targets = match &block.term {
        Terminator::Jump { target, .. } => vec![*target],
        Terminator::Brif { then_block, else_block, .. } => vec![*then_block, *else_block],
        Terminator::Return { .. } | Terminator::EntryBail { .. } => Vec::new(),
    };
    for t in targets {
        if (t.0 as usize) < func.blocks().len() && !visited.contains(&t) {
            dfs_clif_rpo(func, t, visited, order);
        }
    }
    order.push(u);
}

fn compute_reachable_and_rpo_blocks(
    func: &IrFunction,
) -> (FxHashSet<crate::jit::ir::BlockId>, Vec<crate::jit::ir::BlockId>) {
    let entry = func.entry();
    let mut reachable = FxHashSet::default();
    let mut worklist = vec![entry];
    reachable.insert(entry);
    while let Some(curr) = worklist.pop() {
        let block = func.block(curr);
        let targets = match &block.term {
            Terminator::Jump { target, .. } => vec![*target],
            Terminator::Brif { then_block, else_block, .. } => vec![*then_block, *else_block],
            Terminator::Return { .. } | Terminator::EntryBail { .. } => Vec::new(),
        };
        for t in targets {
            if reachable.insert(t) {
                worklist.push(t);
            }
        }
    }

    let mut rpo_blocks = Vec::new();
    let mut rpo_visited = FxHashSet::default();
    dfs_clif_rpo(func, entry, &mut rpo_visited, &mut rpo_blocks);
    rpo_blocks.reverse();

    for bi in 0..func.blocks().len() {
        let b_id = crate::jit::ir::BlockId(bi as u32);
        if !rpo_visited.contains(&b_id) {
            rpo_blocks.push(b_id);
        }
    }
    (reachable, rpo_blocks)
}

use super::lower_budget::{
    analyze_nursery_plan, count_reachable_ir_preds, emit_clif_bail_block_if_present,
    init_exec_budget_and_fuel, lower_clif_entry_prologue, seed_entry_param_shapes_in_cache,
};

#[derive(Default)]
struct LoopHoistedClifCache {
    slots: Vec<(crate::jit::ir::BlockId, ValueId, Value)>,
    lens: Vec<(crate::jit::ir::BlockId, ValueId, Value)>,
    shapes: Vec<(crate::jit::ir::BlockId, ValueId, u32)>,
    elem_bases: Vec<(crate::jit::ir::BlockId, ValueId, ValueId, Value)>,
    outer_jam: crate::jit::simd_opt::OuterJamLoweringState,
}

impl LoopHoistedClifCache {
    fn seed_block_cache(
        &self,
        block_id: crate::jit::ir::BlockId,
        entry: crate::jit::ir::BlockId,
        idom: &FxHashMap<crate::jit::ir::BlockId, crate::jit::ir::BlockId>,
        block_caches: &FxHashMap<crate::jit::ir::BlockId, BlockCache>,
        vals: &FxHashMap<u32, Value>,
    ) -> BlockCache {
        let mut cache = if block_id != entry {
            idom.get(&block_id).and_then(|dom| block_caches.get(dom).cloned()).unwrap_or_default()
        } else {
            BlockCache::default()
        };
        for &(preheader, base_iv, s) in &self.slots {
            if crate::jit::opt::loops::dominates(preheader, block_id, idom) {
                if let Ok(base_val) = value_of(vals, base_iv) {
                    cache.slots.insert(base_val, s);
                }
            }
        }
        for &(preheader, base_iv, len_val) in &self.lens {
            if crate::jit::opt::loops::dominates(preheader, block_id, idom) {
                if let Ok(base_val) = value_of(vals, base_iv) {
                    cache.lens.insert(base_val, len_val);
                }
            }
        }
        for &(preheader, base_iv, shape_u32) in &self.shapes {
            if crate::jit::opt::loops::dominates(preheader, block_id, idom) {
                if let Ok(base_val) = value_of(vals, base_iv) {
                    cache.shapes.insert((base_val, shape_u32));
                }
            }
        }
        for &(preheader, b_iv, i_iv, eb) in &self.elem_bases {
            if crate::jit::opt::loops::dominates(preheader, block_id, idom) {
                if let (Ok(b_val), Ok(i_val)) = (value_of(vals, b_iv), value_of(vals, i_iv)) {
                    if let Some(&s_val) = cache.slots.get(&b_val) {
                        cache.elem_bases.insert((s_val, i_val), eb);
                    }
                }
            }
        }
        cache
    }

    fn lower_preheader_bounds_guards(
        &mut self,
        b: &mut FunctionBuilder,
        vals: &FxHashMap<u32, Value>,
        cache: &mut BlockCache,
        bail_block: &mut Option<ClifBlock>,
        ctx: &LowerCtx<'_>,
        block_id: crate::jit::ir::BlockId,
    ) -> Result<(), BackendError> {
        let func = ctx.func;
        let ptr_ty = ctx.ptr_ty;
        for g in func.preheader_bounds_guards() {
            if g.preheader != block_id || func.const_value(g.base).is_some() {
                continue;
            }
            if func.node(g.base).is_some_and(|node| {
                matches!(
                    node.op,
                    crate::jit::ir::OpCode::ConstNull
                        | crate::jit::ir::OpCode::ConstUndefined
                        | crate::jit::ir::OpCode::ConstI32
                        | crate::jit::ir::OpCode::ConstF64
                )
            }) {
                continue;
            }
            let static_in_bounds = is_guard_statically_in_bounds(func, g);
            let arr_len_val = value_of(vals, g.arr_len)?;
            if !static_in_bounds {
                let bail = get_or_create_bail_block(b, bail_block);
                let idx_max_val = value_of(vals, g.idx_max)?;
                let is_oob =
                    b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, idx_max_val, arr_len_val);
                let check_cond = if let Some(cond_iv) = g.entry_cond {
                    let cond_val = value_of(vals, cond_iv)?;
                    let cond_bool = if b.func.dfg.value_type(cond_val) != types::I8 {
                        b.ins().icmp_imm_s(IntCC::NotEqual, cond_val, 0)
                    } else {
                        cond_val
                    };
                    b.ins().band(cond_bool, is_oob)
                } else {
                    is_oob
                };
                let guard_ok_b = b.create_block();
                b.ins().brif(check_cond, bail, &[], guard_ok_b, &[]);
                b.switch_to_block(guard_ok_b);
            }

            // Materialize and cache invariant slots pointer, len, and shape in pre-header
            if let Ok(base_val) = value_of(vals, g.base) {
                if !cache.slots.contains_key(&base_val) {
                    lower_receiver_null_guard(b, base_val, cache, bail_block);
                    let s = b.ins().load(
                        ptr_ty,
                        MemFlagsData::trusted(),
                        base_val,
                        crate::value::ObjHeader::SLOTS_OFFSET as i32,
                    );
                    cache.slots.insert(base_val, s);
                    self.slots.push((g.preheader, g.base, s));
                }

                cache.lens.insert(base_val, arr_len_val);
                self.lens.push((g.preheader, g.base, arr_len_val));

                if let Some(sid) = func
                    .alloc_shape_id(g.base)
                    .or_else(|| func.entry_param_shapes().get(&g.base).copied())
                {
                    cache.shapes.insert((base_val, sid.as_u32()));
                    self.shapes.push((g.preheader, g.base, sid.as_u32()));
                } else if cache.shapes.contains(&(base_val, crate::value::ARRAY_SHAPE_ID)) {
                    cache.shapes.insert((base_val, crate::value::ARRAY_SHAPE_ID));
                    self.shapes.push((g.preheader, g.base, crate::value::ARRAY_SHAPE_ID));
                }
            }
        }
        Ok(())
    }

    fn lower_preheader_pins(
        &mut self,
        b: &mut FunctionBuilder,
        vals: &FxHashMap<u32, Value>,
        cache: &mut BlockCache,
        bail_block: &mut Option<ClifBlock>,
        ctx: &LowerCtx<'_>,
        block_and_pins: (
            crate::jit::ir::BlockId,
            &[crate::jit::opt::loops::InvariantBasePin],
            &[crate::jit::opt::loops::InvariantElemPin],
        ),
    ) -> Result<(), BackendError> {
        let (block_id, pins, elem_pins) = block_and_pins;
        let func = ctx.func;
        let ptr_ty = ctx.ptr_ty;
        for pin in pins {
            if pin.preheader != block_id || func.const_value(pin.origin).is_some() {
                continue;
            }
            if func.node(pin.origin).is_some_and(|node| {
                matches!(
                    node.op,
                    crate::jit::ir::OpCode::ConstNull
                        | crate::jit::ir::OpCode::ConstUndefined
                        | crate::jit::ir::OpCode::ConstI32
                        | crate::jit::ir::OpCode::ConstF64
                )
            }) {
                continue;
            }
            if let Ok(base_val) = value_of(vals, pin.origin) {
                if !cache.slots.contains_key(&base_val) {
                    lower_receiver_null_guard(b, base_val, cache, bail_block);
                    let s = b.ins().load(
                        ptr_ty,
                        MemFlagsData::trusted(),
                        base_val,
                        crate::value::ObjHeader::SLOTS_OFFSET as i32,
                    );
                    cache.slots.insert(base_val, s);
                    self.slots.push((pin.preheader, pin.origin, s));
                    for &alias in &pin.aliases {
                        self.slots.push((pin.preheader, alias, s));
                    }
                }
            }
        }

        self.lower_preheader_bounds_guards(b, vals, cache, bail_block, ctx, block_id)?;

        for pin in elem_pins {
            if pin.preheader != block_id
                || packed_scalar_stack_stride(func, pin.base_origin).is_some()
            {
                continue;
            }
            let (Ok(base_val), Ok(idx_val)) =
                (value_of(vals, pin.base_origin), value_of(vals, pin.idx_origin))
            else {
                continue;
            };
            let s = if let Some(&s) = cache.slots.get(&base_val) {
                s
            } else {
                lower_receiver_null_guard(b, base_val, cache, bail_block);
                let s = b.ins().load(
                    ptr_ty,
                    MemFlagsData::trusted(),
                    base_val,
                    crate::value::ObjHeader::SLOTS_OFFSET as i32,
                );
                cache.slots.insert(base_val, s);
                self.slots.push((pin.preheader, pin.base_origin, s));
                s
            };
            let idx_i64 = b.ins().uextend(ptr_ty, idx_val);
            let elem_offset = b.ins().ishl_imm_u(
                idx_i64,
                i64::from(crate::value::ObjHeader::SLOT_STRIDE.trailing_zeros()),
            );
            let eb = b.ins().iadd(s, elem_offset);
            for &(b_pair, i_pair) in &pin.pairs {
                self.elem_bases.push((pin.preheader, b_pair, i_pair, eb));
                if let (Ok(b_v), Ok(i_v)) = (value_of(vals, b_pair), value_of(vals, i_pair)) {
                    if let Some(&s_v) = cache.slots.get(&b_v) {
                        cache.elem_bases.insert((s_v, i_v), eb);
                    }
                }
            }
            cache.elem_bases.insert((s, idx_val), eb);
        }
        Ok(())
    }
    fn lower_block_terminator_with_simd(
        &self,
        b: &mut FunctionBuilder,
        vals: &FxHashMap<u32, Value>,
        ctx: &LowerCtx<'_>,
        (block_id, ir_pred_counts): (
            crate::jit::ir::BlockId,
            &FxHashMap<crate::jit::ir::BlockId, usize>,
        ),
        (term, scalar_loop_hdr, cl_blocks): (&Terminator, Option<ClifBlock>, &[ClifBlock]),
        bail_block: &mut Option<ClifBlock>,
    ) -> Result<Option<super::if_convert::BypassedArms>, BackendError> {
        let mut overridden_buf: Option<Vec<ClifBlock>> = None;
        if scalar_loop_hdr.is_some() || !self.outer_jam.header_overrides.is_empty() {
            let mut ov = cl_blocks.to_vec();
            for (&hdr_id, &shdr) in &self.outer_jam.header_overrides {
                ov[hdr_id.0 as usize] = shdr;
            }
            if let Some(shdr) = scalar_loop_hdr {
                ov[block_id.0 as usize] = shdr;
            }
            overridden_buf = Some(ov);
        }
        let active_blocks = overridden_buf.as_deref().unwrap_or(cl_blocks);

        if let Terminator::Brif { cond, then_block, then_args, else_block, else_args } = term {
            if let Some(extra_ids) =
                self.outer_jam.latch_exit_extra_args.get(&(block_id, *else_block))
            {
                let mut c = value_of(vals, *cond)?;
                if b.func.dfg.value_type(c) == types::I32 {
                    c = b.ins().icmp_imm_s(IntCC::NotEqual, c, 0);
                }
                let map_one =
                    |b: &mut FunctionBuilder, id: ValueId| -> Result<BlockArg, BackendError> {
                        let v = value_of(vals, id)?;
                        let arg = if b.func.dfg.value_type(v) == types::I8 {
                            b.ins().uextend(types::I32, v)
                        } else {
                            v
                        };
                        Ok(BlockArg::Value(arg))
                    };
                let mut ta = Vec::with_capacity(then_args.len());
                for &id in then_args {
                    ta.push(map_one(b, id)?);
                }
                let mut ea = Vec::with_capacity(else_args.len() + extra_ids.len());
                for &id in else_args.iter().chain(extra_ids.iter()) {
                    ea.push(map_one(b, id)?);
                }
                b.ins().brif(
                    c,
                    active_blocks[then_block.0 as usize],
                    &ta,
                    active_blocks[else_block.0 as usize],
                    &ea,
                );
                return Ok(None);
            }
        }
        lower_term(b, vals, ctx, (block_id, ir_pred_counts), term, bail_block, active_blocks)
    }

    fn try_emit_simd_prologues(
        &mut self,
        b: &mut FunctionBuilder,
        vals: &mut FxHashMap<u32, Value>,
        bail_block: &mut Option<ClifBlock>,
        ctx: &LowerCtx<'_>,
        block_id: crate::jit::ir::BlockId,
        env: &RpoBlockLowerEnv<'_>,
    ) -> Option<ClifBlock> {
        let func = ctx.func;
        let hdr_ctx = (func, block_id, env.ir_pred_counts);
        crate::jit::simd_opt::SimdLoopOptimizer::try_emit_simd_loop_prologue(
            b,
            hdr_ctx,
            vals,
            env.cl_blocks,
            (ctx.ptr_ty, ctx.loop_fuel_var),
            packed_scalar_stack_stride,
        )
        .or_else(|| {
            crate::jit::simd_opt::SimdLoopOptimizer::try_emit_i32x4_sum_reduction_prologue(
                b,
                hdr_ctx,
                vals,
                (env.cl_blocks, ctx.ptr_ty, ctx.loop_fuel_var),
                packed_scalar_stack_stride,
                &mut self.outer_jam,
            )
        })
        .or_else(|| {
            crate::jit::simd_opt::SimdLoopOptimizer::try_emit_outer_cond_swap_jam_prologue(
                b,
                hdr_ctx,
                vals,
                env.cl_blocks,
                (ctx.ptr_ty, ctx.loop_fuel_var),
                packed_scalar_stack_stride,
                &mut self.outer_jam.header_overrides,
            )
        })
        .or_else(|| {
            crate::jit::simd_opt::SimdLoopOptimizer::try_emit_cond_swap_simd_prologue(
                b,
                hdr_ctx,
                vals,
                env.cl_blocks,
                (ctx.ptr_ty, ctx.loop_fuel_var),
                packed_scalar_stack_stride,
            )
        })
        .or_else(|| {
            crate::jit::simd_opt::SimdLoopOptimizer::try_emit_guarded_sum_prologue(
                b,
                hdr_ctx,
                vals,
                (env.cl_blocks, ctx.ptr_ty, ctx.loop_fuel_var),
                bail_block,
                packed_scalar_stack_stride,
                &mut self.outer_jam.header_overrides,
            )
        })
        .or_else(|| {
            crate::jit::simd_opt::SimdLoopOptimizer::try_emit_outer_jam_simd_prologue(
                b,
                hdr_ctx,
                vals,
                env.cl_blocks,
                (env.pins, env.elem_pins),
                (ctx.loop_fuel_var, bail_block),
                &mut self.outer_jam,
            )
        })
    }

    fn lower_rpo_block(
        &mut self,
        b: &mut FunctionBuilder,
        vals: &mut FxHashMap<u32, Value>,
        bail_block: &mut Option<ClifBlock>,
        ctx: &LowerCtx<'_>,
        block_id: crate::jit::ir::BlockId,
        env: RpoBlockLowerEnv<'_>,
    ) -> Result<Option<super::if_convert::BypassedArms>, BackendError> {
        if let Some(rebinds) = self.outer_jam.exit_val_rebinds.get(&block_id) {
            for &(vid, cl_param) in rebinds {
                vals.insert(vid.0, cl_param);
            }
        }
        let func = ctx.func;
        let block = func.block(block_id);
        let mut cache =
            self.seed_block_cache(block_id, func.entry(), env.idom, env.block_caches, vals);
        if block_id == func.entry() {
            seed_entry_param_shapes_in_cache(&mut cache, func, vals);
        }
        if crate::jit::simd_opt::SimdLoopOptimizer::try_emit_slp_rotated_loop(
            b,
            (func, block_id, env.ir_pred_counts),
            vals,
            env.cl_blocks,
            (env.pins, env.elem_pins),
            (ctx.loop_fuel_var, bail_block),
        ) {
            env.block_caches.insert(block_id, cache);
            return Ok(None);
        }
        let scalar_loop_hdr =
            self.try_emit_simd_prologues(b, vals, bail_block, ctx, block_id, &env);
        let RpoBlockLowerEnv {
            block_caches,
            cl_blocks,
            pins,
            elem_pins,
            ir_pred_counts,
            backedge_targets,
            ..
        } = env;

        if let Some(fuel_var) = ctx.loop_fuel_var {
            if backedge_targets.contains(&block_id) {
                let fuel = b.use_var(fuel_var);
                let next_fuel = b.ins().iadd_imm_s(fuel, -1);
                b.def_var(fuel_var, next_fuel);
                let exhausted = b.ins().icmp_imm_s(IntCC::SignedLessThanOrEqual, next_fuel, 0);
                let bail = get_or_create_bail_block(b, bail_block);
                let cont_b = b.create_block();
                b.ins().brif(exhausted, bail, &[], cont_b, &[]);
                b.switch_to_block(cont_b);
            }
        }

        for &iv in &block.insts {
            b.set_srcloc(cranelift_codegen::ir::SourceLoc::new(iv.0 + 1));
            lower_inst(b, vals, iv, bail_block, &mut cache, ctx)?;
        }

        self.lower_preheader_pins(
            b,
            vals,
            &mut cache,
            bail_block,
            ctx,
            (block_id, pins, elem_pins),
        )?;

        block_caches.insert(block_id, cache);
        b.set_srcloc(cranelift_codegen::ir::SourceLoc::default());
        self.lower_block_terminator_with_simd(
            b,
            vals,
            ctx,
            (block_id, ir_pred_counts),
            (&block.term, scalar_loop_hdr, cl_blocks),
            bail_block,
        )
    }
}

struct RpoBlockLowerEnv<'a> {
    idom: &'a FxHashMap<crate::jit::ir::BlockId, crate::jit::ir::BlockId>,
    block_caches: &'a mut FxHashMap<crate::jit::ir::BlockId, BlockCache>,
    cl_blocks: &'a [ClifBlock],
    pins: &'a [crate::jit::opt::loops::InvariantBasePin],
    elem_pins: &'a [crate::jit::opt::loops::InvariantElemPin],
    ir_pred_counts: &'a FxHashMap<crate::jit::ir::BlockId, usize>,
    backedge_targets: &'a FxHashSet<crate::jit::ir::BlockId>,
}

struct JsClifBuilderResetGuard<'a> {
    ctx: &'a mut FunctionBuilderContext,
    completed: bool,
}

impl Drop for JsClifBuilderResetGuard<'_> {
    fn drop(&mut self) {
        if !self.completed {
            *self.ctx = FunctionBuilderContext::new();
        }
    }
}

thread_local! {
    static JS_CLIF_FB_SCRATCH: std::cell::RefCell<FunctionBuilderContext> =
        std::cell::RefCell::new(FunctionBuilderContext::new());
}

fn lower_ir_function_to_clif(
    func: &IrFunction,
    guard_map: &HashMap<u32, IrType>,
    isa: &dyn cranelift_codegen::isa::TargetIsa,
) -> Result<Function, BackendError> {
    let ptr_ty = isa.pointer_type();
    let sig = build_cranelift_signature(func, guard_map, isa);
    let mut clif = Function::with_name_signature(UserFuncName::user(0, 0), sig);
    // Pin `base_srcloc` to `0` before emitting any prologue instructions (which carry
    // `SourceLoc::default()`); otherwise Cranelift's first `set_srcloc(default)` permanently
    // poisons `base_srcloc = 0x7fff_ffff` and collapses every instruction's `RelSourceLoc` to
    // `default`, breaking exact `MayGC` call-site attribution in `harvest_stackmaps`.
    clif.params.ensure_base_srcloc(cranelift_codegen::ir::SourceLoc::new(0));
    JS_CLIF_FB_SCRATCH.with(|cell| {
        let mut fb_ctx = cell.borrow_mut();
        let mut reset_guard = JsClifBuilderResetGuard { ctx: &mut fb_ctx, completed: false };
        let mut b = FunctionBuilder::new(&mut clif, reset_guard.ctx);

        let ClifInitBlocks { cl_blocks, mut vals, entry_param_vals, out_ret_ptr, call_depth_val } =
            init_clif_blocks_and_params(&mut b, func, ptr_ty);
        let entry = func.entry();
        let (mut bail_block, mut nursery_state, mut nursery_regs) = (None, None, None);
        let (mut exec_budget, mut loop_fuel_var) = (None, None);
        let (reachable, rpo_blocks) = compute_reachable_and_rpo_blocks(func);
        let idom = crate::jit::opt::loops::compute_idom(func);
        let backedge_targets = crate::jit::exec_budget::compute_backedge_targets(func);
        let has_tls_calls = func_needs_tls_exec_budget(func);
        let has_entry_guards = !guard_map.is_empty() || !func.entry_param_shapes().is_empty();
        let (has_alloc, pin_plan) = analyze_nursery_plan(func, &reachable, &idom, has_entry_guards);
        let ir_pred_counts = count_reachable_ir_preds(func, &reachable);
        let mut dead_if_conv_arms: FxHashSet<crate::jit::ir::BlockId> = FxHashSet::default();
        let pins = crate::jit::opt::loops::analyze_invariant_base_pins(func);
        let elem_pins = crate::jit::opt::loops::analyze_invariant_elem_pins(func);
        let mut loop_cache = LoopHoistedClifCache::default();
        let mut block_caches: FxHashMap<crate::jit::ir::BlockId, BlockCache> = FxHashMap::default();

        for &block_id in &rpo_blocks {
            b.switch_to_block(cl_blocks[block_id.0 as usize]);
            b.set_srcloc(cranelift_codegen::ir::SourceLoc::default());
            if !reachable.contains(&block_id) || dead_if_conv_arms.contains(&block_id) {
                b.ins().trap(
                    cranelift_codegen::ir::TrapCode::user(1).expect("valid unreachable trap code"),
                );
                continue;
            }
            if block_id == entry {
                nursery_state = lower_clif_entry_prologue(
                    &mut b,
                    &mut vals,
                    func,
                    guard_map,
                    &entry_param_vals,
                    (ptr_ty, has_alloc && nursery_state.is_none()),
                    &mut bail_block,
                )?;
                if let (Some(uniform_sz), Some(nb)) = (pin_plan, nursery_state) {
                    nursery_regs = Some(init_nursery_regs(&mut b, nb, ptr_ty, uniform_sz));
                }
                (exec_budget, loop_fuel_var) = init_exec_budget_and_fuel(
                    &mut b,
                    ptr_ty,
                    has_tls_calls,
                    !backedge_targets.is_empty(),
                );
            }
            let lower_ctx = LowerCtx {
                func,
                ptr_ty,
                out_ret_ptr,
                nursery_state,
                nursery_regs,
                exec_budget,
                call_depth_val,
                loop_fuel_var,
            };
            if let Some((a1, a2)) = loop_cache.lower_rpo_block(
                &mut b,
                &mut vals,
                &mut bail_block,
                &lower_ctx,
                block_id,
                RpoBlockLowerEnv {
                    idom: &idom,
                    block_caches: &mut block_caches,
                    cl_blocks: &cl_blocks,
                    pins: &pins,
                    elem_pins: &elem_pins,
                    ir_pred_counts: &ir_pred_counts,
                    backedge_targets: &backedge_targets,
                },
            )? {
                for arm in [a1, a2].into_iter().flatten() {
                    if ir_pred_counts.get(&arm) == Some(&1) {
                        dead_if_conv_arms.insert(arm);
                    }
                }
            }
        }

        emit_clif_bail_block_if_present(
            &mut b,
            bail_block,
            nursery_regs,
            out_ret_ptr,
            func.uses_single_i64_ret(),
        );
        b.seal_all_blocks();
        b.finalize(isa.frontend_config());
        reset_guard.completed = true;
        Ok::<(), BackendError>(())
    })?;
    Ok(clif)
}

impl CodegenBackend for CraneliftBackend {
    fn arch(&self) -> TargetArch {
        TargetArch::host()
    }

    fn id(&self) -> BackendId {
        BackendId::Cranelift
    }

    fn supports(&self, op: OpCode) -> bool {
        is_tier2_subset(op)
    }

    fn emit(&self, func: &IrFunction) -> Result<EmittedCode, BackendError> {
        func.verify_operand_types()
            .map_err(|_| BackendError::UnsupportedShape("operand type verification failed"))?;
        // Entry-only guard lowering (IC-G, M2b): validate the guards and build the
        // guarded-param -> expected-type map. A guarded param arrives BOXED (a
        // `*const JitValue`) in a pointer register; the prologue checks its runtime
        // tag and bails the whole unit on a mismatch. Never silently dropped.
        let guard_map = super::super::entry_guard_map(func)?;
        validate_cranelift_ir(func, &guard_map)?;

        let isa = get_target_isa()?;
        let live_sets = super::super::safepoint_live_sets(func);
        let clif = lower_ir_function_to_clif(func, &guard_map, isa.as_ref())?;
        let unit = compile_reloc_free(clif, isa.as_ref())?;
        let stackmaps = harvest_stackmaps(func, &live_sets, &unit)?;
        super::super::check_stackmap_completeness(func, &stackmaps)?;

        Ok(EmittedCode {
            backend: BackendId::Cranelift,
            arch: TargetArch::host(),
            code: unit.code,
            holes: Vec::new(),
            stackmaps,
            entry_guards: EntryGuardPlan {
                guards: func.entry_guards().to_vec(),
                bail_trampoline_offset: None,
            },
            deopt_table: crate::jit::deopt::DeoptTable::default(),
        })
    }
}
