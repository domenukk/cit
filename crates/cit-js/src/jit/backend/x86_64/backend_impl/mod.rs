//! x86-64 Tier-1 Copy-and-Patch instruction dispatcher (`emit_inst`), terminator/prologue
//! driver, and [`X86_64CnpBackend`] implementation (`boajit::jit::backend::x86_64::backend_impl`).

use super::alloc_and_array_ops::*;
use super::field_and_call_ops::*;
use super::numeric_ops::*;
use super::*;

fn emit_const_f64(ctx: &mut InstEmitCtx, iv: ValueId, key: &str) -> Result<(), BackendError> {
    let node =
        ctx.func.node(iv).ok_or(BackendError::UnsupportedShape("instruction value has no node"))?;
    let value = match &node.operands {
        crate::jit::ir::Operands::ConstF64(v) => v.to_bits(),
        crate::jit::ir::Operands::ConstPtr(ptr) => *ptr,
        _ => {
            return Err(BackendError::UnsupportedShape(
                "ConstF64 node missing its f64/ptr immediate",
            ))
        }
    };
    match constant_blinding::active_key() {
        Some(k) => {
            emit_movabs_rax_hole(ctx.code, ctx.holes, "imm", value ^ k)?;
            emit_movabs_r11_imm64(ctx.code, k);
            emit_xor_rax_r11(ctx.code);
            emit_movq_xmm0_rax(ctx.code);
        }
        None => {
            let st = stencil(key).ok_or(BackendError::UnsupportedOp(node.op))?;
            emit_const_stencil(ctx.code, ctx.holes, st, value)?;
        }
    }
    emit_store_xmm(ctx.code, XMM0, slot_disp(ctx.slot, iv)?);
    ctx.reg_cache.xmm0 = Some(iv);
    ctx.reg_cache.eax = None;
    Ok(())
}

fn emit_const_null(ctx: &mut InstEmitCtx, iv: ValueId) -> Result<(), BackendError> {
    let disp = slot_disp(ctx.slot, iv)?;
    emit_mov_eax_imm32(ctx.code, crate::value::ValueTag::Null as u32);
    emit_store_r64(ctx.code, RAX, disp);
    ctx.reg_cache.eax = Some(iv);
    Ok(())
}

fn emit_const_undefined(ctx: &mut InstEmitCtx, iv: ValueId) -> Result<(), BackendError> {
    let disp = slot_disp(ctx.slot, iv)?;
    emit_xor_eax_eax(ctx.code);
    emit_store_r64(ctx.code, RAX, disp);
    ctx.reg_cache.eax = Some(iv);
    Ok(())
}

fn update_reg_cache_post_inst(ctx: &mut InstEmitCtx, op: OpCode, key: &str, num_operands: usize) {
    if !matches!(
        op,
        OpCode::ConstI32
            | OpCode::AddI32Ovf
            | OpCode::SubI32Ovf
            | OpCode::MulI32Ovf
            | OpCode::AddF64
            | OpCode::SubF64
            | OpCode::MulF64
            | OpCode::DivF64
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
            | OpCode::CallDirect
            | OpCode::CallIndirect
            | OpCode::NegF64
            | OpCode::NotBool
            | OpCode::NotF64
            | OpCode::Clz32
            | OpCode::FroundF64
            | OpCode::SqrtF64
            | OpCode::AbsF64
            | OpCode::CmpLtF64
            | OpCode::CmpLeF64
            | OpCode::CmpGtF64
            | OpCode::CmpGeF64
            | OpCode::CmpEqF64
            | OpCode::CmpNeF64
            | OpCode::ModF64
            | OpCode::MathUnaryF64
            | OpCode::MathBinaryF64
            | OpCode::ConstF64
            | OpCode::F64ToInt32
            | OpCode::I32ToF64
            | OpCode::UshrI32
            | OpCode::CmpStrictVal
            | OpCode::CmpLooseVal
            | OpCode::ToNumberVal
            | OpCode::Load
            | OpCode::Store
            | OpCode::LoadRaw
            | OpCode::StoreRaw
            | OpCode::GetField
            | OpCode::SetField
            | OpCode::ArrayLen
            | OpCode::AsyncResolve
    ) {
        let is_default_arm =
            stencil(key).is_some() && effect_of(op) == Effect::Pure && num_operands == 2;
        if !is_default_arm {
            ctx.reg_cache.invalidate();
        }
    }
}

/// Emits one SSA instruction: loads its operands from their stack slots into the
/// stencil's `EDI`/`ESI` convention, copies the committed stencil body (which
/// writes `EAX`), and spills `EAX` back to the result's slot. Overflow-guarded
/// ops additionally record a `jo` site branching to the shared bail trampoline.
pub(super) fn emit_inst(ctx: &mut InstEmitCtx, iv: ValueId) -> Result<(), BackendError> {
    let node =
        ctx.func.node(iv).ok_or(BackendError::UnsupportedShape("instruction value has no node"))?;
    let key = OP_TABLE[node.op as usize].lower;
    if effect_of(node.op) == Effect::MayGC
        && !matches!(
            node.op,
            OpCode::Alloc
                | OpCode::CallDirect
                | OpCode::CallIndirect
                | OpCode::ToNumberVal
                | OpCode::GcSafepoint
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
        OpCode::AddI32Ovf | OpCode::SubI32Ovf | OpCode::MulI32Ovf => emit_ovf_arith(ctx, iv, node)?,
        OpCode::AddF64 | OpCode::SubF64 | OpCode::MulF64 | OpCode::DivF64 => {
            emit_f64_arith(ctx, iv, node)?
        }
        OpCode::ModF64 => emit_mod_f64(ctx, iv, node)?,
        OpCode::MathUnaryF64 => emit_math_unary_f64(ctx, iv, node)?,
        OpCode::MathBinaryF64 => emit_math_binary_f64(ctx, iv, node)?,
        OpCode::I32ToF64 | OpCode::UshrI32 => emit_i32_inputs_f64_result(ctx, iv)?,
        OpCode::F64ToInt32 => emit_f64_to_int32(ctx, iv, node)?,
        OpCode::ToNumberVal => emit_to_number_val(ctx, iv, node)?,
        OpCode::NegF64 => emit_neg_f64(ctx, iv, node)?,
        OpCode::AbsF64 => emit_abs_f64(ctx, iv, node)?,
        OpCode::FroundF64 => emit_fround_f64(ctx, iv, node)?,
        OpCode::SqrtF64 => emit_sqrt_f64(ctx, iv, node)?,
        OpCode::Clz32 => emit_clz32(ctx, iv, node)?,
        OpCode::NotBool => emit_not_bool(ctx, iv, node)?,
        OpCode::NotF64 => emit_not_f64(ctx, iv, node)?,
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
        OpCode::CallIndirect => emit_call_indirect(ctx, iv, node)?,
        OpCode::AsyncResolve => emit_async_resolve(ctx, iv, node)?,
        OpCode::CmpEqI32
        | OpCode::CmpNeI32
        | OpCode::CmpLtI32
        | OpCode::CmpLeI32
        | OpCode::CmpGtI32
        | OpCode::CmpGeI32 => emit_cmp_i32(ctx, iv, node)?,
        OpCode::AddI32
        | OpCode::SubI32
        | OpCode::MulI32
        | OpCode::BitAndI32
        | OpCode::BitOrI32
        | OpCode::BitXorI32
        | OpCode::ShlI32
        | OpCode::ShrI32 => emit_i32_arith(ctx, iv, node)?,
        _ => emit_fallback_stencil(ctx, iv, node, key)?,
    }

    update_reg_cache_post_inst(ctx, node.op, key, node.operands().len());
    Ok(())
}

/// Frame and register-cache context threaded into [`emit_terminator`]: the stack
/// frame size (for teardown), the temp-spill base displacement used by
/// [`parallel_move`], and the values currently cached in EAX / XMM0 so redundant
/// reloads can be elided.
struct TerminatorFrameCtx {
    frame: u32,
    temp_base_disp: i32,
    last_eax: Option<ValueId>,
    last_xmm0: Option<ValueId>,
}

fn emit_return_terminator(
    code: &mut Vec<u8>,
    slot: &HashMap<u32, i32>,
    func: &IrFunction,
    v: ValueId,
    fctx: &TerminatorFrameCtx,
) -> Result<(), BackendError> {
    // Dual-register NativeRet ABI: the marshaler reads the status
    // eightbyte from RAX and the fp eightbyte from XMM0, then selects
    // by the completion's IR type.
    match func.value_type(v) {
        IrType::F64 => {
            // f64 result rides XMM0; RAX must be a zeroed (non-sentinel)
            // OK status. The xor is mandatory: a preceding const_f64
            // leaves the raw double bits in RAX, whose bit 63 would
            // otherwise alias BAIL_SENTINEL for a negative double.
            if fctx.last_xmm0 != Some(v) {
                emit_load_xmm(code, XMM0, slot_disp(slot, v)?);
            }
            emit_xor_eax_eax(code);
        }
        IrType::Val | IrType::Ptr(_) => {
            // A boxed heap reference returns its 8-byte payload (the
            // ObjHeader*) in RAX. Bit 63 is clear for a userspace heap
            // pointer, so it never aliases the overflow BAIL_SENTINEL. The
            // production NativeRet marshaler treats Val/Ptr completions as a
            // deopt; this full-width load exists for hand-built native units
            // and the M4.2 allocation execution test.
            emit_load_r64(code, RAX, slot_disp(slot, v)?);
        }
        _ => {
            // i32/bool ride the status eightbyte in RAX (a 32-bit mov
            // zero-extends, so bit 63 is clear and never mistaken for a
            // bail); the fp eightbyte is unused for these types.
            if fctx.last_eax != Some(v) {
                emit_load_r32(code, RAX, slot_disp(slot, v)?);
            }
        }
    }
    emit_add_rsp_imm32(code, fctx.frame);
    code.push(0xC3); // ret
    Ok(())
}

/// Emits a block terminator. Return loads the value and tears the frame down;
/// Jump/Brif resolve phis via [`parallel_move`] and emit rel32 placeholders that
/// are backpatched to their target block offsets in the second pass. `EntryBail`
/// and void `Return` fail closed.
fn emit_terminator(
    code: &mut Vec<u8>,
    slot: &HashMap<u32, i32>,
    branch_sites: &mut Vec<BranchSite>,
    func: &IrFunction,
    term: &Terminator,
    fctx: &TerminatorFrameCtx,
) -> Result<(), BackendError> {
    let temp_base_disp = fctx.temp_base_disp;
    let last_eax = fctx.last_eax;
    match term {
        Terminator::Return { value: Some(v) } => {
            emit_return_terminator(code, slot, func, *v, fctx)?;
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
            let site = emit_jmp_placeholder(code);
            branch_sites.push(BranchSite { site, target: *target });
        }
        Terminator::Brif { cond, then_block, then_args, else_block, else_args } => {
            if last_eax != Some(*cond) {
                emit_load_r32(code, RAX, slot_disp(slot, *cond)?);
            }
            emit_test_al_al(code);
            // jz => cond false => take the else edge.
            let jz_site = emit_jcc_placeholder(code, 0x84);
            parallel_move(
                code,
                func,
                slot,
                then_args,
                &func.block(*then_block).params,
                temp_base_disp,
            )?;
            let then_site = emit_jmp_placeholder(code);
            branch_sites.push(BranchSite { site: then_site, target: *then_block });
            // Backpatch the jz to the start of the else edge (local, non-negative).
            let else_pos = code.len();
            let disp = i32::try_from(else_pos as i64 - (jz_site as i64 + 4))
                .map_err(|_| BackendError::UnsupportedShape("jz displacement exceeds rel32"))?;
            code[jz_site..jz_site + 4].copy_from_slice(&disp.to_le_bytes());
            parallel_move(
                code,
                func,
                slot,
                else_args,
                &func.block(*else_block).params,
                temp_base_disp,
            )?;
            let else_site = emit_jmp_placeholder(code);
            branch_sites.push(BranchSite { site: else_site, target: *else_block });
        }
    }
    Ok(())
}

/// The x86-64 copy-and-patch backend.
#[derive(Debug, Default, Clone, Copy)]
pub struct X86_64CnpBackend;

impl X86_64CnpBackend {
    /// Creates the backend.
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

fn loop_preserves_slots_pin(
    func: &IrFunction,
    pin: &crate::jit::opt::loops::InvariantBasePin,
) -> bool {
    for &b_id in &pin.loop_blocks {
        let block = func.block(b_id);
        for &iv in block.insts() {
            let Some(node) = func.node(iv) else { continue };
            match node.op {
                OpCode::UshrI32
                | OpCode::ShlI32
                | OpCode::ShrI32
                | OpCode::ModF64
                | OpCode::MathUnaryF64
                | OpCode::MathBinaryF64
                | OpCode::F64ToInt32 => {
                    return false;
                }
                OpCode::Load
                | OpCode::Store
                | OpCode::LoadRaw
                | OpCode::StoreRaw
                | OpCode::GetField
                | OpCode::SetField => {}
                _ => {
                    if effect_of(node.op) == Effect::MayGC {
                        return false;
                    }
                }
            }
        }
    }
    true
}

fn plan_pin_registers(
    func: &IrFunction,
    pins: &[crate::jit::opt::loops::InvariantBasePin],
) -> HashMap<usize, u8> {
    const PIN_REGS: [u8; 3] = [RCX, R8, R9];
    let mut assigned: HashMap<usize, u8> = HashMap::new();
    let mut eligible: Vec<usize> = pins
        .iter()
        .enumerate()
        .filter(|(_, p)| loop_preserves_slots_pin(func, p))
        .map(|(idx, _)| idx)
        .collect();
    eligible.sort_by(|&a, &b| {
        pins[b].depth.cmp(&pins[a].depth).then_with(|| pins[b].use_count.cmp(&pins[a].use_count))
    });

    for pin_idx in eligible {
        let pin = &pins[pin_idx];
        for &cand_reg in &PIN_REGS {
            let has_conflict = assigned.iter().any(|(&prev_idx, &prev_reg)| {
                if prev_reg != cand_reg {
                    return false;
                }
                let prev_pin = &pins[prev_idx];
                prev_pin.preheader == pin.preheader
                    || prev_pin.loop_blocks.intersection(&pin.loop_blocks).next().is_some()
                    || prev_pin.loop_blocks.contains(&pin.preheader)
                    || pin.loop_blocks.contains(&prev_pin.preheader)
            });
            if !has_conflict {
                assigned.insert(pin_idx, cand_reg);
                break;
            }
        }
    }
    assigned
}

pub(super) fn is_base_non_null_proven(
    func: &IrFunction,
    pins: &[crate::jit::opt::loops::InvariantBasePin],
    base_val: ValueId,
    iv: ValueId,
) -> bool {
    if func.is_value_non_null_proven(base_val) || func.is_receiver_non_null_proven(iv) {
        return true;
    }
    if let crate::jit::ir::IrType::Ptr(crate::jit::ir::Provenance(orig)) = func.value_type(base_val)
    {
        if func.is_value_non_null_proven(orig) {
            return true;
        }
    }
    pins.iter().any(|p| {
        (p.origin == base_val || p.aliases.contains(&base_val))
            && func.is_value_non_null_proven(p.origin)
    })
}

mod prologue;
