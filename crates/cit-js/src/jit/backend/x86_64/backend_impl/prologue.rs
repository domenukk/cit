//! x86-64 Tier-1 CNP stack-slot layout, prologue emission, and loop preheader setup.

use super::*;

pub(super) fn validate_cnp_entry_params(
    func: &IrFunction,
    guard_map: &HashMap<u32, IrType>,
) -> Result<(), BackendError> {
    // The entry block's parameters arrive in the SysV argument registers.
    // An UNGUARDED param must be a raw i32 (the whole-script unit has none;
    // the reg-arg unit tests use two). A GUARDED param arrives boxed and its
    // declared IR type must equal its guard's expected scalar type. Interior
    // block parameters are phis resolved via stack slots.
    let entry = func.entry();
    let entry_params = &func.block(entry).params;
    if entry_params.len() > ARG_REGS.len() {
        return Err(BackendError::UnsupportedShape("more entry params than argument registers"));
    }
    for &p in entry_params {
        match guard_map.get(&p.0) {
            None => {
                // Unguarded scalar params: i32/Bool arrive as raw 32-bit
                // values in integer arg regs; f64 arrives as raw 64-bit
                // IEEE bits in an integer arg reg (flat-int-reg ABI for
                // P1 callee body-units).
            }
            Some(&expected) => {
                if func.value_type(p) != expected {
                    return Err(BackendError::UnsupportedShape(
                        "guarded entry param type must equal its guard's expected type",
                    ));
                }
                // Reject Val/Ptr up front (no scalar boxed tag); mirrors
                // crate::jit::backend::expected_value_tag, kept here so slot layout is sound.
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
    }
    Ok(())
}

// Every SSA value lives in an 8-byte stack slot, so every IR type a block
// param can hold is representable: i32/bool occupy the low 32 bits (moved
// with `mov`), f64 the full 64 (moved with `movsd`), and a `Val`/`Ptr` heap
// reference the full 64 (moved with a 64-bit `mov`, see `emit_edge_copy`).
// A `Val` phi's slot is a scannable GC root: `crate::jit::backend::safepoint_live_sets`
// includes it in the live-in root set of any in-body safepoint it crosses,
// and `crate::jit::backend::check_stackmap_completeness` fails closed if that stackmap is
// ever missing. Loop-/branch-carried heap bindings therefore lower natively
// rather than deopting; back-edge shape/length consistency is enforced in
// the lowerer (see `HeapMeta`), so every read against a phi sees one fixed
// shape.
//
// All-stack-slot allocation: assign every SSA value (block params first,
// then instruction results, in block-id order) a distinct 8-byte frame
// slot. This removes any register-pressure cap — spill IS the model. `k`
// extra edge-temp slots at the top of the frame stage parallel phi moves.
pub(super) struct CnpFrameLayout {
    pub(super) slot: HashMap<u32, i32>,
    pub(super) temp_base_disp: i32,
    pub(super) fuel_disp: Option<i32>,
    pub(super) budget_ptr_disp: Option<i32>,
    pub(super) frame: u32,
}

pub(super) fn allocate_cnp_stack_slots(
    func: &IrFunction,
    has_loops: bool,
    has_calls: bool,
) -> Result<CnpFrameLayout, BackendError> {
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
    // Round the frame (value slots + edge temps + execution budget slots) up to a 16-byte multiple.
    let frame_bytes = next_extra
        .checked_mul(8)
        .and_then(|b| b.checked_add(15))
        .map(|b| b & !15usize)
        .ok_or(BackendError::UnsupportedShape("stack frame size overflow"))?;
    if frame_bytes > crate::jit::backend::MAX_CNP_STACK_FRAME_BYTES {
        return Err(BackendError::UnsupportedShape("stack frame exceeds safety ceiling"));
    }
    let frame = u32::try_from(frame_bytes)
        .map_err(|_| BackendError::UnsupportedShape("stack frame exceeds u32"))?;
    Ok(CnpFrameLayout { slot, temp_base_disp, fuel_disp, budget_ptr_disp, frame })
}

pub(super) fn build_sorted_slot_mappings(
    func: &IrFunction,
    slot: &HashMap<u32, i32>,
) -> std::sync::Arc<[crate::jit::deopt::FrameValueMap]> {
    let mut value_mappings = Vec::with_capacity(slot.len());
    for (&val, &disp) in slot {
        value_mappings.push(crate::jit::deopt::FrameValueMap {
            ssa_value: ValueId(val),
            bytecode_slot: val,
            loc: crate::jit::deopt::ValueLoc::StackSlot(disp),
            ty: func.value_type(ValueId(val)),
        });
    }
    value_mappings.sort_unstable_by_key(|m| m.ssa_value.0);
    value_mappings.into()
}

pub(super) fn push_slot_deopt_info(
    slot_mappings: &std::sync::Arc<[crate::jit::deopt::FrameValueMap]>,
    deopt_table: &mut crate::jit::deopt::DeoptTable,
    site: usize,
    bytecode_offset: u32,
    deopt_kind: crate::jit::deopt::DeoptKind,
) {
    deopt_table.push(crate::jit::deopt::DeoptInfo {
        native_offset: u32::try_from(site).unwrap_or(0),
        bytecode_offset,
        value_mappings: std::sync::Arc::clone(slot_mappings),
        deopt_kind,
    });
}

// Prologue: reserve the frame, then move each entry arg to its slot. An
// unguarded i32 arrives raw in its arg reg; a guarded arg arrives boxed as
// a `*const JitValue`, so we check its tag (bail on mismatch) and unbox the
// payload into the slot.
fn emit_cnp_entry_param_shape_guard(
    reg: u8,
    param_raw_id: u32,
    expected_sid: u32,
    slot_mappings: &std::sync::Arc<[crate::jit::deopt::FrameValueMap]>,
    code: &mut Vec<u8>,
    bail_sites: &mut Vec<usize>,
    deopt_table: &mut crate::jit::deopt::DeoptTable,
) {
    let rex_b = 0x40 | u8::from(reg >= 8);
    code.extend_from_slice(&[rex_b, 0xF6, 0xC0 | (reg & 7), 0x07]); // test reg8, 7
    let s_align = emit_jcc_placeholder(code, 0x85);
    bail_sites.push(s_align);
    push_slot_deopt_info(
        slot_mappings,
        deopt_table,
        s_align,
        param_raw_id,
        crate::jit::deopt::DeoptKind::ShapeMismatch,
    );
    let rex_w = 0x48 | (u8::from(reg >= 8) << 2) | u8::from(reg >= 8);
    code.extend_from_slice(&[rex_w, 0x85, 0xC0 | ((reg & 7) << 3) | (reg & 7)]);
    let s_sign = emit_jcc_placeholder(code, 0x88);
    bail_sites.push(s_sign);
    push_slot_deopt_info(
        slot_mappings,
        deopt_table,
        s_sign,
        param_raw_id,
        crate::jit::deopt::DeoptKind::ShapeMismatch,
    );
    let rex_m = 0x48 | (u8::from(reg >= 8) << 2);
    code.extend_from_slice(&[rex_m, 0x89, 0xC0 | ((reg & 7) << 3)]); // mov rax, reg
    code.extend_from_slice(&[0x48, 0xC1, 0xE8, 0x20]); // shr rax, 32
    let s_low = emit_jcc_placeholder(code, 0x84);
    bail_sites.push(s_low);
    push_slot_deopt_info(
        slot_mappings,
        deopt_table,
        s_low,
        param_raw_id,
        crate::jit::deopt::DeoptKind::ShapeMismatch,
    );
    emit_load_r32_from_base(code, RAX, reg, crate::value::ObjHeader::SHAPE_ID_OFFSET as i32);
    emit_cmp_eax_imm32(code, expected_sid);
    let s_shape = emit_jcc_placeholder(code, 0x85);
    bail_sites.push(s_shape);
    push_slot_deopt_info(
        slot_mappings,
        deopt_table,
        s_shape,
        param_raw_id,
        crate::jit::deopt::DeoptKind::ShapeMismatch,
    );
}

pub(super) fn emit_cnp_prologue(
    func: &IrFunction,
    guard_map: &HashMap<u32, IrType>,
    (slot, slot_mappings): (
        &HashMap<u32, i32>,
        &std::sync::Arc<[crate::jit::deopt::FrameValueMap]>,
    ),
    frame: u32,
    code: &mut Vec<u8>,
    bail_sites: &mut Vec<usize>,
    deopt_table: &mut crate::jit::deopt::DeoptTable,
) -> Result<(), BackendError> {
    let entry_params = &func.block(func.entry()).params;
    emit_sub_rsp_imm32(code, frame);
    for (i, &p) in entry_params.iter().enumerate() {
        let reg = ARG_REGS[i];
        let pdisp = slot_disp(slot, p)?;
        match guard_map.get(&p.0) {
            None => match func.value_type(p) {
                // i32/Bool arrive as raw 32-bit values; store low 32 bits.
                IrType::I32 | IrType::Bool => emit_store_r32(code, reg, pdisp),
                // f64 arrives as raw 64-bit IEEE bits in the integer arg reg
                // (flat-int-reg ABI). Store the full 64 bits.
                IrType::F64 | IrType::Val | IrType::Ptr(_) => emit_store_r64(code, reg, pdisp),
            },
            Some(&expected) => {
                // Load the boxed value's runtime tag and compare it to the
                // expected tag; a `jne` bails the whole unit (shared trampoline).
                let tag = crate::jit::backend::expected_value_tag(expected)?;
                emit_load_r32_from_base(code, RAX, reg, JitValue::TAG_OFFSET as i32);
                let site = if expected == IrType::I32 {
                    emit_cmp_eax_imm32(code, crate::value::ValueTag::I32 as u32);
                    let je_ok = emit_jcc_placeholder(code, 0x84);
                    emit_cmp_eax_imm32(code, crate::value::ValueTag::Int as u32);
                    let s = emit_jcc_placeholder(code, 0x85);
                    let ok_pos = code.len();
                    patch_disp32(code, je_ok, ok_pos)?;
                    s
                } else {
                    emit_cmp_eax_imm32(code, tag);
                    emit_jcc_placeholder(code, 0x85)
                };
                bail_sites.push(site);
                push_slot_deopt_info(
                    slot_mappings,
                    deopt_table,
                    site,
                    0,
                    crate::jit::deopt::DeoptKind::TypeGuard,
                );
                // Tag matched: unbox the payload from [reg + PAYLOAD_OFFSET].
                match expected {
                    IrType::I32 | IrType::Bool => {
                        emit_load_r32_from_base(code, RAX, reg, JitValue::PAYLOAD_OFFSET as i32);
                        emit_store_r32(code, RAX, pdisp);
                    }
                    IrType::F64 => {
                        emit_load_xmm_from_base(code, XMM0, reg, JitValue::PAYLOAD_OFFSET as i32);
                        emit_store_xmm(code, XMM0, pdisp);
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
            emit_cnp_entry_param_shape_guard(
                reg,
                p.0,
                expected_sid.as_u32(),
                slot_mappings,
                code,
                bail_sites,
                deopt_table,
            );
        }
    }
    Ok(())
}

// Build use-count map: for each value, how many times it is used as
// an instruction operand, terminator operand, or phi argument. Values
// with exactly 1 use that is consumed by the immediately following
// instruction in the same block can skip their store (store elision).
pub(super) fn compute_value_use_counts(func: &IrFunction) -> HashMap<u32, u32> {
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
            crate::jit::ir::Terminator::Jump { args, .. } => {
                for &a in args {
                    *use_counts.entry(a.0).or_insert(0) += 1;
                }
            }
            crate::jit::ir::Terminator::Brif { cond, then_args, else_args, .. } => {
                *use_counts.entry(cond.0).or_insert(0) += 1;
                for &a in then_args {
                    *use_counts.entry(a.0).or_insert(0) += 1;
                }
                for &a in else_args {
                    *use_counts.entry(a.0).or_insert(0) += 1;
                }
            }
            crate::jit::ir::Terminator::Return { value } => {
                if let Some(v) = value {
                    *use_counts.entry(v.0).or_insert(0) += 1;
                }
            }
            crate::jit::ir::Terminator::EntryBail { .. } => {}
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

// Lower preheader bounds guards
pub(super) fn emit_preheader_bounds_guards(
    func: &IrFunction,
    b_id: BlockId,
    slot: &HashMap<u32, i32>,
    slot_mappings: &std::sync::Arc<[crate::jit::deopt::FrameValueMap]>,
    code: &mut Vec<u8>,
    bail_sites: &mut Vec<usize>,
    deopt_table: &mut crate::jit::deopt::DeoptTable,
) -> Result<(), BackendError> {
    for g in func.preheader_bounds_guards() {
        if g.preheader == b_id {
            let skip_site = if let Some(cond_iv) = g.entry_cond {
                emit_load_r32(code, RAX, slot_disp(slot, cond_iv)?);
                emit_test_al_al(code);
                // If cond is false (0), skip the bounds check
                Some(emit_jcc_placeholder(code, 0x84)) // jz
            } else {
                None
            };

            emit_load_r32(code, RAX, slot_disp(slot, g.idx_max)?);
            emit_load_r32(code, RSI, slot_disp(slot, g.arr_len)?);
            emit_cmp_r32(code, RAX, RSI);
            let bail_site = emit_jcc_placeholder(code, 0x83); // jnb / jae (unsigned >=)
            bail_sites.push(bail_site);
            push_slot_deopt_info(
                slot_mappings,
                deopt_table,
                bail_site,
                g.idx_max.0,
                crate::jit::deopt::DeoptKind::BoundsCheck,
            );

            if let Some(skip) = skip_site {
                let target = code.len();
                patch_disp32(code, skip, target)?;
            }
        }
    }
    Ok(())
}

// Materialize pinned invariant slots in preheader
pub(super) fn emit_preheader_pinned_slots(
    env: &CnpBlockEmitEnv<'_>,
    b_id: BlockId,
    reg_cache: &mut RegCache,
    code: &mut Vec<u8>,
    bail_sites: &mut Vec<usize>,
    deopt_table: &mut crate::jit::deopt::DeoptTable,
) -> Result<(), BackendError> {
    let func = env.func;
    let mut preheader_pinned = false;
    for (pin_idx, pin) in env.pins.iter().enumerate() {
        if pin.preheader == b_id && loop_preserves_slots_pin(func, pin) {
            if let Some(&reg) = env.pin_reg_map.get(&pin_idx) {
                if !preheader_pinned {
                    reg_cache.invalidate_all();
                    preheader_pinned = true;
                }
                emit_load_r64(code, RDI, slot_disp(env.slot, pin.origin)?);
                if !func.is_value_non_null_proven(pin.origin) {
                    code.extend_from_slice(&[0x40, 0xF6, 0xC7, 0x07]); // test dil, 7
                    let s1 = emit_jcc_placeholder(code, 0x85);
                    bail_sites.push(s1);
                    push_slot_deopt_info(
                        env.slot_mappings,
                        deopt_table,
                        s1,
                        pin.origin.0,
                        crate::jit::deopt::DeoptKind::ShapeMismatch,
                    );
                    code.extend_from_slice(&[0x48, 0x85, 0xFF]); // test rdi, rdi
                    let s2 = emit_jcc_placeholder(code, 0x88);
                    bail_sites.push(s2);
                    push_slot_deopt_info(
                        env.slot_mappings,
                        deopt_table,
                        s2,
                        pin.origin.0,
                        crate::jit::deopt::DeoptKind::ShapeMismatch,
                    );
                    code.extend_from_slice(&[0x48, 0x89, 0xF8, 0x48, 0xC1, 0xE8, 0x20]); // mov rax, rdi; shr rax, 32
                    let s3 = emit_jcc_placeholder(code, 0x84);
                    bail_sites.push(s3);
                    push_slot_deopt_info(
                        env.slot_mappings,
                        deopt_table,
                        s3,
                        pin.origin.0,
                        crate::jit::deopt::DeoptKind::ShapeMismatch,
                    );
                }
                emit_load_r64_from_base(code, reg, RDI, ObjHeader::SLOTS_OFFSET as i32);
                reg_cache.rdi = Some(pin.origin);
                reg_cache.set_pinned_slots_reg(pin.origin, reg);
            }
        }
    }
    Ok(())
}

// Shared bail trampoline (IC-G): reached by BOTH `jne` entry-guard
// tag-check sites and `jo` overflow-guard sites. Load the out-of-band
// bit-63 sentinel combined with the site's native_offset, tear down the SAME frame
// as every return path, and return. Emitted per bail site so each carries its offset.
// Second pass: backpatch every intra-function branch to its target block
// (back-edges yield a negative rel32, which i32 handles natively).
pub(super) fn emit_bail_trampoline_and_patch_branches(
    code: &mut Vec<u8>,
    frame: u32,
    bail_sites: &[usize],
    branch_sites: &[BranchSite],
    block_off: &[usize],
) -> Result<Option<u32>, BackendError> {
    let bail_trampoline_offset =
        if bail_sites.is_empty() {
            None
        } else {
            let trampoline = code.len();
            for &site in bail_sites {
                let stub_offset = code.len();
                let status_val = BAIL_SENTINEL | (site as u64);
                emit_mov_rax_imm64(code, status_val);
                emit_add_rsp_imm32(code, frame);
                code.push(0xC3); // ret
                let disp = stub_offset - (site + 4);
                let disp32 = u32::try_from(disp).map_err(|_| {
                    BackendError::UnsupportedShape("bail displacement exceeds rel32 range")
                })?;
                code[site..site + 4].copy_from_slice(&disp32.to_le_bytes());
            }
            Some(u32::try_from(trampoline).map_err(|_| {
                BackendError::UnsupportedShape("emitted code exceeds u32 offset range")
            })?)
        };

    for bs in branch_sites {
        let target_off = block_off[bs.target.0 as usize];
        let disp = i32::try_from(target_off as i64 - (bs.site as i64 + 4)).map_err(|_| {
            BackendError::UnsupportedShape("branch displacement exceeds rel32 range")
        })?;
        code[bs.site..bs.site + 4].copy_from_slice(&disp.to_le_bytes());
    }

    Ok(bail_trampoline_offset)
}

pub(super) fn emit_cnp_prologue_exec_budget(
    code: &mut Vec<u8>,
    holes: &mut Vec<ResolvedHole>,
    fuel_disp: Option<i32>,
    budget_ptr_disp: Option<i32>,
) -> Result<(), BackendError> {
    if let Some(fd) = fuel_disp {
        // movabs rax, DEFAULT_NATIVE_LOOP_FUEL
        code.extend_from_slice(&[0x48, 0xB8]);
        code.extend_from_slice(&crate::jit::exec_budget::DEFAULT_NATIVE_LOOP_FUEL.to_le_bytes());
        emit_store_r64(code, RAX, fd);
    }
    if let Some(bd) = budget_ptr_disp {
        const CALL_ALIGN: u32 = 8;
        emit_sub_rsp_imm32(code, CALL_ALIGN);
        emit_movabs_rax_hole(
            code,
            holes,
            "exec_budget_ptr",
            crate::jit::exec_budget::boajit_rt_exec_budget_ptr as *const () as usize as u64,
        )?;
        emit_call_rax(code);
        emit_add_rsp_imm32(code, CALL_ALIGN);
        emit_store_r64(code, RAX, bd);
    }
    Ok(())
}

fn emit_cnp_loop_fuel_check(
    code: &mut Vec<u8>,
    fuel_disp: i32,
    slot_mappings: &std::sync::Arc<[crate::jit::deopt::FrameValueMap]>,
    bail_sites: &mut Vec<usize>,
    deopt_table: &mut crate::jit::deopt::DeoptTable,
) {
    emit_load_r64(code, RAX, fuel_disp);
    code.extend_from_slice(&[0x48, 0x83, 0xE8, 0x01]); // sub rax, 1
    emit_store_r64(code, RAX, fuel_disp);
    code.extend_from_slice(&[0x48, 0x85, 0xC0]); // test rax, rax
    let site = emit_jcc_placeholder(code, 0x8E); // jle bail
    bail_sites.push(site);
    push_slot_deopt_info(
        slot_mappings,
        deopt_table,
        site,
        0,
        crate::jit::deopt::DeoptKind::TypeGuard,
    );
}

pub(super) struct CnpBlockEmitEnv<'a> {
    func: &'a IrFunction,
    slot: &'a HashMap<u32, i32>,
    slot_mappings: &'a std::sync::Arc<[crate::jit::deopt::FrameValueMap]>,
    use_counts: &'a HashMap<u32, u32>,
    live_sets: &'a HashMap<u32, Vec<ValueId>>,
    pins: &'a [crate::jit::opt::loops::InvariantBasePin],
    pin_reg_map: &'a HashMap<usize, u8>,
    frame: u32,
    temp_base_disp: i32,
    fuel_disp: Option<i32>,
    budget_ptr_disp: Option<i32>,
    backedge_targets: &'a rustc_hash::FxHashSet<BlockId>,
}

pub(super) fn emit_cnp_block(
    env: &CnpBlockEmitEnv<'_>,
    b_id: BlockId,
    reg_cache: &mut RegCache,
    code: &mut Vec<u8>,
    holes: &mut Vec<ResolvedHole>,
    bail_and_deopt: (&mut Vec<usize>, &mut Vec<StackMapRecord>, &mut crate::jit::deopt::DeoptTable),
    branch_sites: &mut Vec<BranchSite>,
) -> Result<(), BackendError> {
    let (bail_sites, stackmaps, deopt_table) = bail_and_deopt;
    let func = env.func;
    let block = func.block(b_id);
    reg_cache.invalidate_all();
    if let Some(fd) = env.fuel_disp {
        if env.backedge_targets.contains(&b_id) {
            emit_cnp_loop_fuel_check(code, fd, env.slot_mappings, bail_sites, deopt_table);
        }
    }
    for (pin_idx, pin) in env.pins.iter().enumerate() {
        if pin.loop_blocks.contains(&b_id) && loop_preserves_slots_pin(func, pin) {
            if let Some(&reg) = env.pin_reg_map.get(&pin_idx) {
                reg_cache.set_pinned_slots_reg(pin.origin, reg);
            }
        }
    }
    let filtered_insts: Vec<ValueId> = block
        .insts
        .iter()
        .copied()
        .filter(|&iv| !crate::jit::backend::is_dead_pure(func, iv, env.use_counts))
        .collect();
    for (inst_idx, &iv) in filtered_insts.iter().enumerate() {
        let next_iv = filtered_insts.get(inst_idx + 1).copied();
        let next2_iv = filtered_insts.get(inst_idx + 2).copied();
        // Rebuild the emit context per instruction so its `&mut` borrows of
        // `code`/`holes`/`bail_sites`/`stackmaps` are released before the
        // block terminator (which also appends to `code`) is emitted.
        let mut ctx = InstEmitCtx {
            use_counts: env.use_counts,
            next_iv,
            next2_iv,
            code,
            holes,
            bail_sites,
            stackmaps,
            deopt_table,
            bytecode_offset: iv.0,
            live_sets: env.live_sets,
            func,
            slot: env.slot,
            slot_mappings: env.slot_mappings,
            reg_cache,
            pins: env.pins,
            pin_reg_map: env.pin_reg_map,
            budget_ptr_disp: env.budget_ptr_disp,
        };
        emit_inst(&mut ctx, iv)?;
    }

    emit_preheader_bounds_guards(
        func,
        b_id,
        env.slot,
        env.slot_mappings,
        code,
        bail_sites,
        deopt_table,
    )?;
    emit_preheader_pinned_slots(env, b_id, reg_cache, code, bail_sites, deopt_table)?;

    let last_eax = reg_cache.eax;
    let last_xmm0 = reg_cache.xmm0;
    emit_terminator(
        code,
        env.slot,
        branch_sites,
        func,
        &block.term,
        &TerminatorFrameCtx {
            frame: env.frame,
            temp_base_disp: env.temp_base_disp,
            last_eax,
            last_xmm0,
        },
    )
}

impl X86_64CnpBackend {
    /// Returns whether this x86-64 SysV Copy-and-Patch backend supports `func`.
    /// Fails closed on Windows so Windows routes cleanly to Win64-native Cranelift Tier-2.
    #[must_use]
    pub fn supports_function(&self, func: &IrFunction) -> bool {
        #[cfg(target_os = "windows")]
        {
            let _ = func;
            false
        }
        #[cfg(not(target_os = "windows"))]
        {
            func.blocks().iter().all(|b| {
                b.insts().iter().all(|&iv| func.node(iv).is_none_or(|n| self.supports(n.op)))
            })
        }
    }
}

impl CodegenBackend for X86_64CnpBackend {
    fn arch(&self) -> TargetArch {
        TargetArch::X86_64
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
        // Every op whose lowering key names a committed stencil is emittable: the
        // f64 lane (arith/compare/convert/const) is fully wired (M1d-4). Ops with
        // no committed stencil that this backend nonetheless lowers directly (as
        // an emitted runtime call, not a copy-and-patch template) are reported
        // honestly in the explicit arm below. F64ToInt32 (modular ToInt32) is one
        // such reloc-free runtime call (M1d-4). F64ToI32 (saturating) has no
        // in-scope JS producer and stays unwired: M1a-2 bitwise coerces operands
        // with the modular F64ToInt32 (ECMAScript ToInt32), not this saturating
        // cast, so F64ToI32 has neither stencil nor runtime-call arm and returns
        // false here, and the lowerer cleanly deopts it.
        match op {
            // Alloc has NO stencil (its body is an emitted runtime call, not a
            // copy-and-patch template), but this backend DOES lower it (M4.2 S1b),
            // so report it honestly rather than through the stencil table. Load is
            // likewise emitted directly (M4.2 S3a array-element fast path), ModF64
            // (JS `%`) is emitted as a reloc-free boajit_rt_fmod call, and
            // F64ToInt32 (ECMAScript ToInt32) as a reloc-free boajit_rt_f64_to_int32
            // call. NegF64 (sign-bit flip), NotBool (xor 1), and NotF64
            // (ucomisd-vs-zero) are likewise emitted inline reloc-free with no
            // committed stencil, so they are reported honestly here too.
            OpCode::Alloc
            | OpCode::Load
            | OpCode::Store
            | OpCode::LoadRaw
            | OpCode::StoreRaw
            | OpCode::GetField
            | OpCode::SetField
            | OpCode::ArrayLen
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
            | OpCode::ToNumberVal
            | OpCode::ConstNull
            | OpCode::ConstUndefined
            | OpCode::IsNull
            | OpCode::IsUndefined
            | OpCode::IsNullOrUndefined
            | OpCode::CmpStrictVal
            | OpCode::CmpLooseVal
            | OpCode::CallDirect
            | OpCode::CallIndirect
            | OpCode::AsyncResolve => true,
            _ => stencil(OP_TABLE[op as usize].lower).is_some(),
        }
    }

    fn emit(&self, func: &IrFunction) -> Result<EmittedCode, BackendError> {
        if cfg!(target_os = "windows") {
            return Err(BackendError::UnsupportedShape(
                "SysV x86_64 CNP backend is disabled on Windows; use Win64-native Cranelift",
            ));
        }
        func.verify_operand_types()
            .map_err(|_| BackendError::UnsupportedShape("operand type verification failed"))?;
        // Entry-only guard lowering (IC-G, M2b): validate the guards and build the
        // guarded-param -> expected-type map. A guarded param arrives BOXED (a
        // `*const JitValue`) in its argument register; the prologue checks its
        // runtime tag and bails the whole unit on a mismatch (no silent drop,
        // which would be a type-confusion trap). Fails closed on a guard that does
        // not name an entry-block param.
        let guard_map = crate::jit::backend::entry_guard_map(func)?;
        validate_cnp_entry_params(func, &guard_map)?;
        let backedge_targets = crate::jit::exec_budget::compute_backedge_targets(func);
        let has_calls = crate::jit::exec_budget::func_has_reachable_calls(func);
        let layout = allocate_cnp_stack_slots(func, !backedge_targets.is_empty(), has_calls)?;
        let CnpFrameLayout { slot, temp_base_disp, fuel_disp, budget_ptr_disp, frame } = layout;

        let mut code: Vec<u8> = Vec::new();
        let mut holes: Vec<ResolvedHole> = Vec::new();
        // GC stackmaps autogenerated at each MayGC safepoint (M2c). The root set of
        // each safepoint is its live-IN values, precomputed once here.
        let mut stackmaps: Vec<StackMapRecord> = Vec::new();
        let live_sets = crate::jit::backend::safepoint_live_sets(func);
        // `jo` overflow guards AND `jne` entry-guard checks backpatch to the shared
        // bail trampoline.
        let mut bail_sites: Vec<usize> = Vec::new();
        let mut deopt_table = crate::jit::deopt::DeoptTable::new();
        // Intra-function branch sites backpatched to their target block offsets.
        let mut branch_sites: Vec<BranchSite> = Vec::new();
        let mut block_off: Vec<usize> = vec![0; func.blocks().len()];

        let slot_mappings = build_sorted_slot_mappings(func, &slot);
        emit_cnp_prologue(
            func,
            &guard_map,
            (&slot, &slot_mappings),
            frame,
            &mut code,
            &mut bail_sites,
            &mut deopt_table,
        )?;
        emit_cnp_prologue_exec_budget(&mut code, &mut holes, fuel_disp, budget_ptr_disp)?;

        let use_counts = compute_value_use_counts(func);
        let pins = crate::jit::opt::loops::analyze_invariant_base_pins(func);
        let pin_reg_map = plan_pin_registers(func, &pins);
        let env = CnpBlockEmitEnv {
            func,
            slot: &slot,
            slot_mappings: &slot_mappings,
            use_counts: &use_counts,
            live_sets: &live_sets,
            pins: &pins,
            pin_reg_map: &pin_reg_map,
            frame,
            temp_base_disp,
            fuel_disp,
            budget_ptr_disp,
            backedge_targets: &backedge_targets,
        };

        // First pass: emit every block (id order), recording each block's offset.
        let mut reg_cache = RegCache::default();
        for (bi, b_off) in block_off.iter_mut().enumerate().take(func.blocks().len()) {
            let b_id = BlockId(bi as u32);
            *b_off = code.len();
            emit_cnp_block(
                &env,
                b_id,
                &mut reg_cache,
                &mut code,
                &mut holes,
                (&mut bail_sites, &mut stackmaps, &mut deopt_table),
                &mut branch_sites,
            )?;
        }

        let bail_trampoline_offset = emit_bail_trampoline_and_patch_branches(
            &mut code,
            frame,
            &bail_sites,
            &branch_sites,
            &block_off,
        )?;

        // M2c completeness: every MayGC op must have produced a stackmap (the
        // effect mask is the SSOT). Fails closed otherwise so no unrooted safepoint
        // ships.
        crate::jit::backend::check_stackmap_completeness(func, &stackmaps)?;

        Ok(EmittedCode {
            backend: BackendId::Cnp,
            arch: TargetArch::X86_64,
            code,
            holes,
            stackmaps,
            entry_guards: EntryGuardPlan {
                guards: func.entry_guards().to_vec(),
                bail_trampoline_offset,
            },
            deopt_table,
        })
    }
}
