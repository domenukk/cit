use super::emit_heap::*;
use super::*;

pub(super) fn emit_async_resolve(
    ctx: &mut InstEmitCtx,
    iv: ValueId,
    node: &crate::jit::ir::Node,
) -> Result<(), BackendError> {
    let op0 = node.operands()[0];
    let ty = ctx.func.value_type(op0);
    match ty {
        IrType::F64 => {
            if ctx.reg_cache.d0 != Some(op0) {
                emit_load_d(ctx.code, 0, slot_disp(ctx.slot, op0)?)?;
            }
            if !ctx.can_elide_store(iv) {
                emit_store_d(ctx.code, 0, slot_disp(ctx.slot, iv)?)?;
            }
            ctx.reg_cache.d0 = Some(iv);
            ctx.reg_cache.w0 = None;
        }
        IrType::Val | IrType::Ptr(_) => {
            emit_load_x(ctx.code, ARG_REGS[0], slot_disp(ctx.slot, op0)?)?;
            emit_store_x(ctx.code, ARG_REGS[0], slot_disp(ctx.slot, iv)?)?;
            ctx.reg_cache.w0 = None;
            ctx.reg_cache.d0 = None;
        }
        _ => {
            if ctx.reg_cache.w0 != Some(op0) {
                emit_load_w(ctx.code, ARG_REGS[0], slot_disp(ctx.slot, op0)?)?;
            }
            if !ctx.can_elide_store(iv) {
                emit_store_w(ctx.code, ARG_REGS[0], slot_disp(ctx.slot, iv)?)?;
            }
            ctx.reg_cache.w0 = Some(iv);
            ctx.reg_cache.d0 = None;
        }
    }
    Ok(())
}

pub(super) fn update_reg_cache_post_inst(ctx: &mut InstEmitCtx, op: OpCode) {
    match op {
        OpCode::AddI32Ovf
        | OpCode::SubI32Ovf
        | OpCode::MulI32Ovf
        | OpCode::AddI32
        | OpCode::SubI32
        | OpCode::MulI32
        | OpCode::BitAndI32
        | OpCode::BitOrI32
        | OpCode::BitXorI32
        | OpCode::ShlI32
        | OpCode::ShrI32
        | OpCode::CmpEqI32
        | OpCode::CmpNeI32
        | OpCode::CmpLtI32
        | OpCode::CmpLeI32
        | OpCode::CmpGtI32
        | OpCode::CmpGeI32
        | OpCode::AddF64
        | OpCode::SubF64
        | OpCode::MulF64
        | OpCode::DivF64
        | OpCode::CmpLtF64
        | OpCode::CmpLeF64
        | OpCode::CmpGtF64
        | OpCode::CmpGeF64
        | OpCode::CmpEqF64
        | OpCode::CmpNeF64
        | OpCode::Clz32
        | OpCode::FroundF64
        | OpCode::SqrtF64
        | OpCode::AbsF64
        | OpCode::AsyncResolve => {
            ctx.reg_cache.base = None;
            ctx.reg_cache.slots = None;
            ctx.reg_cache.elem = None;
            ctx.reg_cache.idx = None;
        }
        OpCode::Load | OpCode::Store | OpCode::LoadRaw => {}
        _ => ctx.reg_cache.invalidate(),
    }
}

/// Emits one SSA instruction: loads its operands from their stack slots into the
/// stencil's `w0`/`w1` (or `d0`/`d1`) convention, copies the committed stencil
/// body (which writes `w0`/`d0`), and spills the result to its slot.
/// Overflow-guarded ops additionally append a `B.<cond>` to the shared bail
/// trampoline, with the per-op condition from [`bail_cond`].
pub(super) fn emit_inst(ctx: &mut InstEmitCtx, iv: ValueId) -> Result<(), BackendError> {
    let node =
        ctx.func.node(iv).ok_or(BackendError::UnsupportedShape("instruction value has no node"))?;
    let key = OP_TABLE[node.op as usize].lower;
    if effect_of(node.op) == Effect::MayGC
        && !matches!(
            node.op,
            OpCode::Alloc | OpCode::CallDirect | OpCode::ToNumberVal | OpCode::GcSafepoint
        )
    {
        let live_values = ctx.live_sets.get(&iv.0).cloned().unwrap_or_default();
        let code_offset = u32::try_from(ctx.code.len())
            .map_err(|_| BackendError::UnsupportedShape("emitted code exceeds u32 offset range"))?;
        ctx.stackmaps.push(StackMapRecord { code_offset, live_values });
    }
    match node.op {
        OpCode::ConstI32 => emit_const_i32(ctx, iv, key)?,
        OpCode::ConstF64 => emit_const_f64(ctx, iv, key)?,
        OpCode::ConstNull => emit_const_null(ctx, iv)?,
        OpCode::ConstUndefined => emit_const_undefined(ctx, iv)?,
        OpCode::AddI32Ovf | OpCode::SubI32Ovf | OpCode::MulI32Ovf => {
            emit_ovf_arith(ctx, iv, node, key)?
        }
        OpCode::AddF64 | OpCode::SubF64 | OpCode::MulF64 | OpCode::DivF64 => {
            emit_f64_arith(ctx, iv, node, key)?
        }
        OpCode::ModF64 => emit_mod_f64(ctx, iv, node)?,
        OpCode::MathUnaryF64 => emit_math_rt_call(ctx, iv, node, false)?,
        OpCode::MathBinaryF64 => emit_math_rt_call(ctx, iv, node, true)?,
        OpCode::I32ToF64 | OpCode::UshrI32 => emit_i32_inputs_f64_result(ctx, iv)?,
        OpCode::F64ToInt32 => emit_f64_to_int32(ctx, iv, node)?,
        OpCode::ToNumberVal => emit_to_number_val(ctx, iv, node)?,
        OpCode::NegF64 => emit_neg_f64(ctx, iv, node)?,
        OpCode::NotBool => emit_not_bool(ctx, iv, node)?,
        OpCode::NotF64 => emit_not_f64(ctx, iv, node)?,
        OpCode::Clz32 => {
            let op0 = node.operands()[0];
            if ctx.reg_cache.w0 != Some(op0) {
                emit_load_w(ctx.code, ARG_REGS[0], slot_disp(ctx.slot, op0)?)?;
            }
            emit_u32(ctx.code, 0x5AC0_1000);
            if !ctx.can_elide_store(iv) {
                emit_store_w(ctx.code, ARG_REGS[0], slot_disp(ctx.slot, iv)?)?;
            }
            ctx.reg_cache.w0 = Some(iv);
            ctx.reg_cache.d0 = None;
        }
        OpCode::FroundF64 | OpCode::SqrtF64 | OpCode::AbsF64 => {
            let op0 = node.operands()[0];
            if ctx.reg_cache.d0 != Some(op0) {
                emit_load_d(ctx.code, 0, slot_disp(ctx.slot, op0)?)?;
            }
            match node.op {
                OpCode::FroundF64 => {
                    emit_u32(ctx.code, 0x1E62_4000);
                    emit_u32(ctx.code, 0x1E22_C000);
                }
                OpCode::SqrtF64 => emit_u32(ctx.code, 0x1E61_C000),
                OpCode::AbsF64 => emit_u32(ctx.code, 0x1E60_C000),
                _ => unreachable!(),
            }
            if !ctx.can_elide_store(iv) {
                emit_store_d(ctx.code, 0, slot_disp(ctx.slot, iv)?)?;
            }
            ctx.reg_cache.d0 = Some(iv);
            ctx.reg_cache.w0 = None;
        }
        OpCode::IsNull => emit_is_null(ctx, iv, node)?,
        OpCode::IsUndefined => emit_is_undefined(ctx, iv, node)?,
        OpCode::IsNullOrUndefined => emit_is_null_or_undefined(ctx, iv, node)?,
        OpCode::CmpStrictVal => emit_cmp_strict_val(ctx, iv, node)?,
        OpCode::CmpLooseVal => emit_cmp_loose_val(ctx, iv, node)?,
        OpCode::CmpLtF64
        | OpCode::CmpLeF64
        | OpCode::CmpGtF64
        | OpCode::CmpGeF64
        | OpCode::CmpEqF64
        | OpCode::CmpNeF64 => emit_cmp_f64(ctx, iv, node, key)?,
        OpCode::GcSafepoint => emit_gc_safepoint(ctx, iv, node)?,
        OpCode::Alloc => emit_alloc(ctx, iv, node)?,
        OpCode::Load => emit_load(ctx, iv, node)?,
        OpCode::LoadRaw => emit_load_raw(ctx, iv, node)?,
        OpCode::ArrayLen => emit_array_len(ctx, iv, node)?,
        OpCode::GetField => emit_get_field(ctx, iv, node)?,
        OpCode::SetField => emit_set_field(ctx, iv, node)?,
        OpCode::Store => emit_store(ctx, iv, node)?,
        OpCode::StoreRaw => emit_store_raw(ctx, iv, node)?,
        OpCode::CallDirect => emit_call_direct(ctx, iv, node)?,
        OpCode::AsyncResolve => emit_async_resolve(ctx, iv, node)?,
        _ => emit_fallback_stencil(ctx, iv, node, key)?,
    }

    update_reg_cache_post_inst(ctx, node.op);
    Ok(())
}

fn emit_preheader_bounds_guards(
    func: &IrFunction,
    b_id: BlockId,
    slot: &HashMap<u32, i32>,
    code: &mut Vec<u8>,
    bail_sites: &mut Vec<usize>,
) -> Result<(), BackendError> {
    for g in func.preheader_bounds_guards() {
        if g.preheader == b_id {
            let skip_site = if let Some(cond_iv) = g.entry_cond {
                emit_load_w(code, W9, slot_disp(slot, cond_iv)?)?;
                Some(emit_cbz_w_placeholder(code, W9))
            } else {
                None
            };

            emit_load_w(code, ARG_REGS[0], slot_disp(slot, g.idx_max)?)?;
            emit_load_w(code, ARG_REGS[1], slot_disp(slot, g.arr_len)?)?;
            emit_cmp_w_reg(code, ARG_REGS[0], ARG_REGS[1]);
            let bail_site = emit_bcond_placeholder(code, COND_HS);
            bail_sites.push(bail_site);

            if let Some(skip) = skip_site {
                let target = code.len();
                patch_bcond19(code, skip as u32, target as i64 - skip as i64)
                    .map_err(|_| BackendError::UnsupportedShape("CBZ displacement out of range"))?;
            }
        }
    }
    Ok(())
}

/// Emits a block terminator. Return marshals the AAPCS64 `NativeRet` (x0/x1) and
/// tears the frame down; Jump/Brif resolve phis via [`parallel_move`] and emit
/// branch placeholders backpatched in the second pass. `EntryBail` and void
/// `Return` fail closed.
pub(super) fn emit_terminator(
    code: &mut Vec<u8>,
    slot: &HashMap<u32, i32>,
    branch_sites: &mut Vec<BranchSite>,
    func: &IrFunction,
    term: &Terminator,
    frame: u32,
    temp_base_disp: i32,
) -> Result<(), BackendError> {
    match term {
        Terminator::Return { value: Some(v) } => {
            // AAPCS64 NativeRet {status:u64, fp:f64} is a 16-byte non-HFA
            // composite => returned in x0 (status) and x1 (fp raw bits).
            match func.value_type(*v) {
                IrType::F64 => {
                    // f64 result: load its 8 bytes into x1 (the `fp` eightbyte)
                    // and zero x0 (the OK status). NOT d0 — the caller reads `fp`
                    // from x1.
                    emit_load_x(code, ARG_REGS[1], slot_disp(slot, *v)?)?;
                    emit_movz_x(code, ARG_REGS[0], 0, 0);
                }
                IrType::Val | IrType::Ptr(_) => {
                    // A boxed heap reference returns its 8-byte payload (the
                    // ObjHeader*) in x0. Bit 63 is clear for a userspace heap
                    // pointer, so it never aliases the bail sentinel. Production
                    // NativeRet treats Val/Ptr as a deopt; this full-width load
                    // exists for hand-built native units and the M4.2 allocation
                    // execution test.
                    emit_load_x(code, ARG_REGS[0], slot_disp(slot, *v)?)?;
                }
                _ => {
                    // i32/bool ride x0 via a 32-bit load (zero-extends, so bit 63
                    // is clear and never mistaken for the bail sentinel).
                    emit_load_w(code, ARG_REGS[0], slot_disp(slot, *v)?)?;
                }
            }
            emit_frame_adjust(code, false, frame)?;
            emit_u32(code, RET);
        }
        Terminator::Return { value: None } => {
            return Err(BackendError::UnsupportedShape("void return"));
        }
        Terminator::EntryBail { .. } => {
            return Err(BackendError::UnsupportedShape(
                "EntryBail terminator is not emitted (entry-guard bail is prologue-only)",
            ));
        }
        Terminator::Jump { target, args } => {
            parallel_move(code, func, slot, args, &func.block(*target).params, temp_base_disp)?;
            let site = emit_b_placeholder(code);
            branch_sites.push(BranchSite { site, target: *target });
        }
        Terminator::Brif { cond, then_block, then_args, else_block, else_args } => {
            // Load the boolean into w9 and take the else edge when it is zero
            // (CBZ), mirroring x86's `test al,al; jz else`.
            emit_load_w(code, W9, slot_disp(slot, *cond)?)?;
            let cbz_site = emit_cbz_w_placeholder(code, W9);
            parallel_move(
                code,
                func,
                slot,
                then_args,
                &func.block(*then_block).params,
                temp_base_disp,
            )?;
            let then_site = emit_b_placeholder(code);
            branch_sites.push(BranchSite { site: then_site, target: *then_block });
            // Backpatch the CBZ to the start of the else edge (local, forward).
            let else_pos = code.len();
            let disp = else_pos as i64 - cbz_site as i64;
            patch_bcond19(code, cbz_site as u32, disp)
                .map_err(|_| BackendError::UnsupportedShape("CBZ displacement out of range"))?;
            parallel_move(
                code,
                func,
                slot,
                else_args,
                &func.block(*else_block).params,
                temp_base_disp,
            )?;
            let else_site = emit_b_placeholder(code);
            branch_sites.push(BranchSite { site: else_site, target: *else_block });
        }
    }
    Ok(())
}

fn validate_entry_params(
    func: &IrFunction,
    guard_map: &HashMap<u32, IrType>,
) -> Result<(), BackendError> {
    let entry_params = &func.block(func.entry()).params;
    if entry_params.len() > ARG_REGS.len() {
        return Err(BackendError::UnsupportedShape("more entry params than argument registers"));
    }
    for &p in entry_params {
        if let Some(&expected) = guard_map.get(&p.0) {
            if func.value_type(p) != expected {
                return Err(BackendError::UnsupportedShape(
                    "guarded entry param type must equal its guard's expected type",
                ));
            }
            match expected {
                IrType::I32 | IrType::Bool | IrType::F64 => {}
                IrType::Val | IrType::Ptr(_) => {
                    return Err(BackendError::UnsupportedShape(
                        "guarded entry param must unbox to a scalar (i32/bool/f64)",
                    ))
                }
            }
        }
    }
    Ok(())
}

struct Aarch64FrameLayout {
    slot: HashMap<u32, i32>,
    frame: u32,
    temp_base_disp: i32,
    fuel_disp: Option<i32>,
    budget_ptr_disp: Option<i32>,
}

fn allocate_stack_slots(
    func: &IrFunction,
    has_loops: bool,
    has_calls: bool,
) -> Result<Aarch64FrameLayout, BackendError> {
    let mut slot: HashMap<u32, i32> = HashMap::new();
    let mut idx: usize = 0;
    for block in func.blocks() {
        for &p in &block.params {
            slot.insert(p.0, slot_index_to_disp(idx)?);
            idx += 1;
        }
        for &iv in &block.insts {
            slot.insert(iv.0, slot_index_to_disp(idx)?);
            idx += 1;
        }
    }
    let num_values = idx;
    let k = func.blocks().iter().map(|b| b.params.len()).max().unwrap_or(0);
    let temp_base_disp = slot_index_to_disp(num_values)?;
    let mut next_extra = num_values + k;
    let fuel_disp = if has_loops {
        let d = slot_index_to_disp(next_extra)?;
        next_extra += 1;
        Some(d)
    } else {
        None
    };
    let budget_ptr_disp = if has_calls {
        let d = slot_index_to_disp(next_extra)?;
        next_extra += 1;
        Some(d)
    } else {
        None
    };
    let mut frame_bytes = next_extra
        .checked_mul(8)
        .and_then(|b| b.checked_add(15))
        .map(|b| b & !15usize)
        .ok_or(BackendError::UnsupportedShape("stack frame size overflow"))?;
    if frame_bytes > 0xFFF {
        frame_bytes = frame_bytes
            .checked_add(0xFFF)
            .map(|b| b & !0xFFFusize)
            .ok_or(BackendError::UnsupportedShape("stack frame size overflow"))?;
    }
    if frame_bytes > crate::jit::backend::MAX_CNP_STACK_FRAME_BYTES {
        return Err(BackendError::UnsupportedShape("stack frame exceeds safety ceiling"));
    }
    let frame = u32::try_from(frame_bytes)
        .map_err(|_| BackendError::UnsupportedShape("stack frame exceeds u32"))?;
    Ok(Aarch64FrameLayout { slot, frame, temp_base_disp, fuel_disp, budget_ptr_disp })
}

fn emit_prologue_exec_budget(
    code: &mut Vec<u8>,
    holes: &mut Vec<ResolvedHole>,
    fuel_disp: Option<i32>,
    budget_ptr_disp: Option<i32>,
) -> Result<(), BackendError> {
    if let Some(fd) = fuel_disp {
        let init_u32 = u32::try_from(crate::jit::exec_budget::DEFAULT_NATIVE_LOOP_FUEL)
            .map_err(|_| BackendError::UnsupportedShape("loop fuel exceeds u32"))?;
        emit_mov_w_imm32(code, 9, init_u32);
        emit_store_x(code, 9, fd)?;
    }
    if let Some(bd) = budget_ptr_disp {
        const CALL_AREA: u32 = 16;
        emit_frame_adjust(code, true, CALL_AREA)?;
        emit_store_x(code, LR, 0)?;
        #[cfg(not(target_family = "wasm"))]
        let helper_addr =
            crate::jit::exec_budget::boajit_rt_exec_budget_ptr as *const () as usize as u64;
        #[cfg(target_family = "wasm")]
        let helper_addr = 0u64;
        emit_movabs_reg_hole(code, holes, "exec_budget_ptr", IP0, helper_addr)?;
        emit_blr(code, IP0);
        emit_load_x(code, LR, 0)?;
        emit_frame_adjust(code, false, CALL_AREA)?;
        emit_store_x(code, ARG_REGS[0], bd)?;
    }
    Ok(())
}

fn emit_loop_fuel_check(
    code: &mut Vec<u8>,
    fuel_disp: i32,
    bail_sites: &mut Vec<usize>,
) -> Result<(), BackendError> {
    emit_load_x(code, 9, fuel_disp)?;
    emit_sub_x_imm(code, 9, 9, 1)?;
    emit_store_x(code, 9, fuel_disp)?;
    emit_cmp_x_imm(code, 9, 0)?;
    bail_sites.push(emit_bcond_placeholder(code, COND_LE));
    Ok(())
}

fn emit_prologue(
    func: &IrFunction,
    guard_map: &HashMap<u32, IrType>,
    slot: &HashMap<u32, i32>,
    frame: u32,
    code: &mut Vec<u8>,
    bail_sites: &mut Vec<usize>,
) -> Result<(), BackendError> {
    emit_frame_adjust(code, true, frame)?;
    for (i, &p) in func.block(func.entry()).params.iter().enumerate() {
        let reg = ARG_REGS[i];
        let pdisp = slot_disp(slot, p)?;
        match guard_map.get(&p.0) {
            None => match func.value_type(p) {
                IrType::I32 | IrType::Bool => emit_store_w(code, reg, pdisp)?,
                IrType::F64 | IrType::Val | IrType::Ptr(_) => emit_store_x(code, reg, pdisp)?,
            },
            Some(&expected) => {
                let tag = super::super::expected_value_tag(expected)?;
                emit_load_w_base(code, W9, reg, JitValue::TAG_OFFSET as i32)?;
                if expected == IrType::I32 {
                    emit_cmp_w_imm(code, W9, crate::value::ValueTag::I32 as u32)?;
                    let b_eq = emit_bcond_placeholder(code, COND_EQ);
                    emit_cmp_w_imm(code, W9, crate::value::ValueTag::Int as u32)?;
                    bail_sites.push(emit_bcond_placeholder(code, COND_NE));
                    let ok_target = code.len();
                    patch_bcond19(code, b_eq as u32, ok_target as i64 - b_eq as i64).map_err(
                        |_| BackendError::UnsupportedShape("B.EQ displacement out of range"),
                    )?;
                } else {
                    emit_cmp_w_imm(code, W9, tag)?;
                    bail_sites.push(emit_bcond_placeholder(code, COND_NE));
                }
                match expected {
                    IrType::I32 | IrType::Bool => {
                        emit_load_w_base(code, W9, reg, JitValue::PAYLOAD_OFFSET as i32)?;
                        emit_store_w(code, W9, pdisp)?;
                    }
                    IrType::F64 => {
                        emit_load_d_base(code, D16, reg, JitValue::PAYLOAD_OFFSET as i32)?;
                        emit_store_d(code, D16, pdisp)?;
                    }
                    IrType::Val | IrType::Ptr(_) => {
                        return Err(BackendError::UnsupportedShape(
                            "guarded entry param must unbox to a scalar (i32/bool/f64)",
                        ))
                    }
                }
            }
        }
        if let Some(&expected_sid) = func.entry_param_shapes().get(&p) {
            emit_tst_x_imm7(code, reg);
            bail_sites.push(emit_bcond_placeholder(code, COND_NE));
            emit_cmp_x_reg(code, reg, 31);
            bail_sites.push(emit_bcond_placeholder(code, COND_LT));
            emit_lsr_x_imm32(code, IP0, reg);
            bail_sites.push(emit_cbz_x_placeholder(code, IP0));
            emit_load_w_base(code, 11, reg, crate::value::ObjHeader::SHAPE_ID_OFFSET as i32)?;
            emit_cmp_w_u32(code, 11, 14, expected_sid.as_u32())?;
            bail_sites.push(emit_bcond_placeholder(code, COND_NE));
        }
    }
    Ok(())
}

fn compute_use_counts(func: &IrFunction) -> HashMap<u32, u32> {
    let mut use_counts: HashMap<u32, u32> = HashMap::new();
    for block in func.blocks() {
        for &iv in &block.insts {
            if let Some(node) = func.node(iv) {
                for &op in node.operands() {
                    *use_counts.entry(op.0).or_insert(0) += 1;
                }
                if let Some(lv) = node.operands.load_len().or_else(|| node.operands.store_len()) {
                    *use_counts.entry(lv.0).or_insert(0) += 1;
                }
            }
        }
        match &block.term {
            Terminator::Jump { args, .. } => {
                for &a in args {
                    *use_counts.entry(a.0).or_insert(0) += 1;
                }
            }
            Terminator::Brif { cond, then_args, else_args, .. } => {
                *use_counts.entry(cond.0).or_insert(0) += 1;
                for &a in then_args {
                    *use_counts.entry(a.0).or_insert(0) += 1;
                }
                for &a in else_args {
                    *use_counts.entry(a.0).or_insert(0) += 1;
                }
            }
            Terminator::Return { value } => {
                if let Some(v) = value {
                    *use_counts.entry(v.0).or_insert(0) += 1;
                }
            }
            Terminator::EntryBail { .. } => {}
        }
    }
    for g in func.preheader_bounds_guards() {
        *use_counts.entry(g.base.0).or_insert(0) += 1;
        *use_counts.entry(g.idx_max.0).or_insert(0) += 1;
        *use_counts.entry(g.arr_len.0).or_insert(0) += 1;
        if let Some(cond) = g.entry_cond {
            *use_counts.entry(cond.0).or_insert(0) += 1;
        }
    }
    use_counts
}

/// The AArch64 copy-and-patch backend.
#[derive(Debug, Default, Clone, Copy)]
pub struct Aarch64CnpBackend;

impl Aarch64CnpBackend {
    /// Creates the backend.
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl CodegenBackend for Aarch64CnpBackend {
    fn arch(&self) -> TargetArch {
        TargetArch::Aarch64
    }

    fn id(&self) -> BackendId {
        BackendId::Cnp
    }

    fn supports(&self, op: OpCode) -> bool {
        // ADVISORY / capability-reporting ONLY: this predicate exists so tests can
        // assert honest capability claims; it is NOT the production fail-closed gate.
        // The true gate is `emit()`, which returns `BackendError::UnsupportedOp` for
        // any op lacking an emit arm (there is deliberately no committed
        // mod_f64/f64_to_int32 stencil — those ride reloc-free runtime calls), so an
        // unsupported op ALWAYS whole-unit deopts regardless of what this reports.
        // Every op whose lowering key names a committed stencil is emittable.
        // Ops without a committed stencil that this backend nonetheless lowers
        // directly (as an emitted runtime call) are reported honestly below.
        // F64ToInt32 (modular ToInt32) is one such reloc-free runtime call (M1d-4).
        // F64ToI32 (saturating) has no in-scope JS producer and stays unwired:
        // M1a-2 bitwise coerces via the modular F64ToInt32, not this saturating
        // cast, so F64ToI32 has neither stencil nor runtime-call arm and returns
        // false, so the lowerer cleanly deopts it.
        match op {
            // Alloc has NO stencil (its body is an emitted runtime call, not a
            // copy-and-patch template), but this backend DOES lower it (M4.2 S1b),
            // so report it honestly rather than through the stencil table. Load and
            // Store are likewise emitted directly (M4.2 S3a array-element fast path),
            // ModF64 (JS `%`) is emitted as a reloc-free boajit_rt_fmod call, and
            // F64ToInt32 (ECMAScript ToInt32) as a reloc-free boajit_rt_f64_to_int32
            // call. NegF64 (FNEG), NotBool (EOR #1), and NotF64 (FCMP #0 +
            // cset/orr) are likewise emitted inline reloc-free with no committed
            // stencil, so they are reported honestly here too.
            OpCode::Alloc
            | OpCode::Load
            | OpCode::Store
            | OpCode::LoadRaw
            | OpCode::StoreRaw
            | OpCode::GetField
            | OpCode::SetField
            | OpCode::ArrayLen
            | OpCode::ToNumberVal
            | OpCode::ModF64
            | OpCode::MathUnaryF64
            | OpCode::MathBinaryF64
            | OpCode::NegF64
            | OpCode::NotBool
            | OpCode::NotF64
            | OpCode::Clz32
            | OpCode::FroundF64
            | OpCode::SqrtF64
            | OpCode::AbsF64
            | OpCode::F64ToInt32
            | OpCode::ConstNull
            | OpCode::ConstUndefined
            | OpCode::IsNull
            | OpCode::IsUndefined
            | OpCode::IsNullOrUndefined
            | OpCode::CmpStrictVal
            | OpCode::CmpLooseVal
            | OpCode::CallDirect
            | OpCode::AsyncResolve => true,
            _ => stencil(OP_TABLE[op as usize].lower).is_some(),
        }
    }

    fn emit(&self, func: &IrFunction) -> Result<EmittedCode, BackendError> {
        func.verify_operand_types()
            .map_err(|_| BackendError::UnsupportedShape("operand type verification failed"))?;
        let guard_map = super::super::entry_guard_map(func)?;
        validate_entry_params(func, &guard_map)?;
        let backedge_targets = crate::jit::exec_budget::compute_backedge_targets(func);
        let has_calls = crate::jit::exec_budget::func_has_reachable_calls(func);
        let layout = allocate_stack_slots(func, !backedge_targets.is_empty(), has_calls)?;
        let Aarch64FrameLayout { slot, frame, temp_base_disp, fuel_disp, budget_ptr_disp } = layout;

        let mut code: Vec<u8> = Vec::new();
        let mut holes: Vec<ResolvedHole> = Vec::new();
        let mut stackmaps: Vec<StackMapRecord> = Vec::new();
        let live_sets = super::super::safepoint_live_sets(func);
        let mut bail_sites: Vec<usize> = Vec::new();
        let mut branch_sites: Vec<BranchSite> = Vec::new();
        let mut block_off: Vec<usize> = vec![0; func.blocks().len()];

        emit_prologue(func, &guard_map, &slot, frame, &mut code, &mut bail_sites)?;
        emit_prologue_exec_budget(&mut code, &mut holes, fuel_disp, budget_ptr_disp)?;
        let use_counts = compute_use_counts(func);
        let mut reg_cache = RegCache::default();

        // First pass: emit every block (id order), recording each block's offset.
        for (bi, block) in func.blocks().iter().enumerate() {
            block_off[bi] = code.len();
            // Cross-boundary safety: drop every cached register binding on entry.
            reg_cache.invalidate();
            if let Some(fd) = fuel_disp {
                if backedge_targets.contains(&BlockId(bi as u32)) {
                    emit_loop_fuel_check(&mut code, fd, &mut bail_sites)?;
                }
            }
            // Skip dead pure instructions (0 uses, no side effect) exactly like
            // x86_64, so both the emitted code and the `next`/`next2` lookahead
            // used by store-elision see only instructions that actually run.
            let effective: Vec<ValueId> = block
                .insts
                .iter()
                .copied()
                .filter(|&iv| !super::super::is_dead_pure(func, iv, &use_counts))
                .collect();
            for (pos, &iv) in effective.iter().enumerate() {
                let next_iv = effective.get(pos + 1).copied();
                let next2_iv = effective.get(pos + 2).copied();
                // Rebuild the emit context per instruction so its `&mut` borrows of
                // `code`/`holes`/`bail_sites`/`stackmaps`/`reg_cache` are released
                // before the block terminator (which also appends to `code`) is
                // emitted.
                let mut ctx = InstEmitCtx {
                    code: &mut code,
                    holes: &mut holes,
                    bail_sites: &mut bail_sites,
                    stackmaps: &mut stackmaps,
                    live_sets: &live_sets,
                    func,
                    slot: &slot,
                    use_counts: &use_counts,
                    next_iv,
                    next2_iv,
                    reg_cache: &mut reg_cache,
                    budget_ptr_disp,
                };
                emit_inst(&mut ctx, iv)?;
            }
            emit_preheader_bounds_guards(
                func,
                BlockId(bi as u32),
                &slot,
                &mut code,
                &mut bail_sites,
            )?;
            emit_terminator(
                &mut code,
                &slot,
                &mut branch_sites,
                func,
                &block.term,
                frame,
                temp_base_disp,
            )?;
        }

        // Shared bail trampoline (IC-G): reached by BOTH entry-guard tag-check
        // `B.NE` sites and overflow-guard `B.<cond>` sites. Load the out-of-band
        // bit-63 sentinel (a single top-lane MOVZ), tear down the SAME frame as
        // every return path, and return. Emitted only when an entry guard or a
        // guarded op can reach it.
        let bail_trampoline_offset = if bail_sites.is_empty() {
            None
        } else {
            let trampoline = code.len();
            // BAIL_SENTINEL == 1<<63: only the top 16-bit lane is set.
            debug_assert_eq!(BAIL_SENTINEL, 1u64 << 63);
            emit_movz_x(&mut code, ARG_REGS[0], 0x8000, 3);
            emit_frame_adjust(&mut code, false, frame)?;
            emit_u32(&mut code, RET);
            for &site in &bail_sites {
                let disp = trampoline as i64 - site as i64;
                patch_bcond19(&mut code, site as u32, disp).map_err(|_| {
                    BackendError::UnsupportedShape("bail displacement out of range")
                })?;
            }
            Some(u32::try_from(trampoline).map_err(|_| {
                BackendError::UnsupportedShape("emitted code exceeds u32 offset range")
            })?)
        };

        // Second pass: backpatch every intra-function `B` to its target block
        // (back-edges yield a negative displacement, handled by patch_jump26).
        for bs in &branch_sites {
            let target_off = block_off[bs.target.0 as usize];
            let disp = target_off as i64 - bs.site as i64;
            patch_jump26(&mut code, bs.site as u32, disp)
                .map_err(|_| BackendError::UnsupportedShape("branch displacement out of range"))?;
        }

        // M2c completeness: every MayGC op must have produced a stackmap (the
        // effect mask is the SSOT). Fails closed otherwise so no unrooted safepoint
        // ships.
        super::super::check_stackmap_completeness(func, &stackmaps)?;

        Ok(EmittedCode {
            backend: BackendId::Cnp,
            arch: TargetArch::Aarch64,
            code,
            holes,
            stackmaps,
            entry_guards: EntryGuardPlan {
                guards: func.entry_guards().to_vec(),
                bail_trampoline_offset,
            },
            deopt_table: crate::jit::deopt::DeoptTable::default(),
        })
    }
}
