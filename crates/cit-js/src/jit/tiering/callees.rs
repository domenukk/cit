//! Callee optimization, escape-summary propagation, and batched W^X slab publication
//! (`tiering::callees`).

use std::collections::{HashMap, HashSet};

use super::{publish_emitted_batch_to_slab, publish_emitted_to_slab, NativeTier};
use crate::jit::ir::{CalleeId, CalleeRef, ConstValue, IrFunction, OpCode};

fn collect_ext_callee_targets(
    func: &IrFunction,
    self_id: CalleeId,
    known_ids: &HashSet<CalleeId>,
) -> Vec<CalleeId> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for b in func.blocks() {
        for &iv in b.insts() {
            let target = match func.callee_ref(iv) {
                Some(CalleeRef::Direct { callee_id, .. }) if *callee_id != self_id => {
                    Some(*callee_id)
                }
                _ => func.node(iv).filter(|n| n.op == OpCode::CallIndirect).and_then(|n| {
                    let callee_val = *n.operands().first()?;
                    let raw = func.const_ptr(callee_val).or_else(|| {
                        match func.const_value(callee_val) {
                            Some(ConstValue::F64(v)) => Some(v.to_bits()),
                            _ => None,
                        }
                    })?;
                    let cid = CalleeId(raw);
                    (cid != self_id && known_ids.contains(&cid)).then_some(cid)
                }),
            };
            if let Some(tid) = target {
                if known_ids.contains(&tid) && seen.insert(tid) {
                    out.push(tid);
                }
            }
        }
    }
    out.sort_unstable_by_key(|c| c.0);
    out
}

fn dfs_callee_postorder(
    id: CalleeId,
    lowered: &crate::jit::ir_lower::LoweredScript,
    known_ids: &HashSet<CalleeId>,
    visited: &mut HashSet<CalleeId>,
    out: &mut Vec<CalleeId>,
) {
    if !visited.insert(id) {
        return;
    }
    if let Some(f) = lowered.callees.get(&id) {
        for target in collect_ext_callee_targets(f, id, known_ids) {
            dfs_callee_postorder(target, lowered, known_ids, visited, out);
        }
    }
    out.push(id);
}

pub(super) fn sort_callee_ids_by_ext_calls(
    lowered: &crate::jit::ir_lower::LoweredScript,
) -> Vec<CalleeId> {
    let mut sorted_keys: Vec<CalleeId> = lowered.callees.keys().copied().collect();
    sorted_keys.sort_unstable_by_key(|id| id.0);
    let known_ids: HashSet<CalleeId> = sorted_keys.iter().copied().collect();
    let mut visited = HashSet::with_capacity(sorted_keys.len());
    let mut out = Vec::with_capacity(sorted_keys.len());
    for id in sorted_keys {
        dfs_callee_postorder(id, lowered, &known_ids, &mut visited, &mut out);
    }
    out
}

pub(super) fn compute_callee_escape_summaries(
    lowered: &crate::jit::ir_lower::LoweredScript,
) -> std::collections::HashMap<crate::jit::ir::CalleeId, crate::jit::opt::sra::CalleeEscapeSummary>
{
    let mut summaries = std::collections::HashMap::new();
    for callee_id in sort_callee_ids_by_ext_calls(lowered) {
        if let Some(cfunc) = lowered.callees.get(&callee_id) {
            let s = crate::jit::opt::sra::analyze_callee_escape_with_callees(cfunc, &summaries);
            summaries.insert(callee_id, s);
        }
    }
    summaries
}

pub(super) fn prepare_callee_functions(
    lowered: &mut crate::jit::ir_lower::LoweredScript,
    tier: NativeTier,
) -> Option<()> {
    use crate::jit::backend::cranelift::{is_ir_func_infallible, CraneliftBackend};
    use crate::jit::opt::sra::analyze_callee_escape_with_callees;
    use crate::jit::verifier::{discharge_all_obligations, proof_cache};

    crate::jit::opt::tco::fuse_tail_calls(&mut lowered.callees);

    if tier == NativeTier::Tier2Cranelift {
        crate::jit::opt::sra_provenance::propagate_whole_script_field_types(lowered);
        let ids = sort_callee_ids_by_ext_calls(lowered);
        let mut callee_summaries = compute_callee_escape_summaries(lowered);
        let mut infallible_callees: Vec<crate::jit::ir::CalleeId> = Vec::new();
        for callee_id in ids {
            let Some(callee_func) = lowered.callees.get_mut(&callee_id) else {
                continue;
            };
            let mut opt_func = callee_func.clone();
            for &ic in &infallible_callees {
                opt_func.mark_callee_infallible(ic);
            }
            crate::jit::opt::optimize_function_with_callees(&mut opt_func, &callee_summaries);
            discharge_all_obligations(&mut opt_func, proof_cache());
            crate::jit::opt::sra_phi::propagate_heap_shape_and_non_null_provenance_with_callees(
                &mut opt_func,
                &callee_summaries,
            );
            if CraneliftBackend::new().supports_function(&opt_func) {
                crate::jit::opt::sra_phi::mark_non_escaping_stack_allocs(
                    &mut opt_func,
                    &callee_summaries,
                );
                if is_ir_func_infallible(&opt_func) {
                    infallible_callees.push(callee_id);
                }
                let summary = analyze_callee_escape_with_callees(&opt_func, &callee_summaries);
                callee_summaries.insert(callee_id, summary);
                *callee_func = opt_func;
            } else {
                discharge_all_obligations(callee_func, proof_cache());
                let summary = analyze_callee_escape_with_callees(callee_func, &callee_summaries);
                callee_summaries.insert(callee_id, summary);
            }
            if let Err(e) = crate::jit::backend::check_side_effect_free_prefix(callee_func) {
                if crate::is_debug_deopt_enabled() {
                    eprintln!("publish_native callee failed check_side_effect_free_prefix: {e:?}");
                }
                return None;
            }
        }
        for &ic in &infallible_callees {
            lowered.func.mark_callee_infallible(ic);
            for cfunc in lowered.callees.values_mut() {
                cfunc.mark_callee_infallible(ic);
            }
        }
        crate::jit::opt::sra_provenance::propagate_whole_script_field_types(lowered);
        configure_cranelift_internal_abi(lowered);
    } else {
        let must_discharge = !proof_cache().is_empty();
        for callee_func in lowered.callees.values_mut() {
            if must_discharge
                || callee_func.value_count() <= 64
                || !crate::jit::backend::are_all_writes_unit_local(callee_func)
            {
                discharge_all_obligations(callee_func, proof_cache());
            }
            if let Err(e) = crate::jit::backend::check_side_effect_free_prefix(callee_func) {
                if crate::is_debug_deopt_enabled() {
                    eprintln!("publish_native callee failed check_side_effect_free_prefix: {e:?}");
                }
                return None;
            }
        }
    }
    Some(())
}

fn func_has_indirect_or_const_ptr(func: &IrFunction) -> bool {
    func.blocks().iter().any(|b| {
        b.insts().iter().any(|&iv| {
            func.const_ptr(iv).is_some()
                || func.node(iv).is_some_and(|n| n.op == OpCode::CallIndirect)
        })
    })
}

fn is_scalar_i64_ret_type(ty: crate::jit::ir::IrType) -> bool {
    matches!(
        ty,
        crate::jit::ir::IrType::I32 | crate::jit::ir::IrType::Bool | crate::jit::ir::IrType::Ptr(_)
    )
}

fn callee_returns_only_scalar_i64(
    cid: CalleeId,
    cfunc: &IrFunction,
    lowered: &crate::jit::ir_lower::LoweredScript,
) -> bool {
    use crate::jit::ir::Terminator;
    let body_ok = cfunc.blocks().iter().all(|b| match b.term {
        Terminator::Return { value: Some(v) } => is_scalar_i64_ret_type(cfunc.value_type(v)),
        Terminator::Return { value: None } => false,
        _ => true,
    });
    if !body_ok {
        return false;
    }
    let all_funcs = std::iter::once(&lowered.func).chain(lowered.callees.values());
    for f in all_funcs {
        for b in f.blocks() {
            for &iv in b.insts() {
                if let Some(CalleeRef::Direct { callee_id, sig }) = f.callee_ref(iv) {
                    if *callee_id == cid && !is_scalar_i64_ret_type(sig.ret) {
                        return false;
                    }
                }
            }
        }
    }
    true
}

/// Enables register-carried `call_depth: i32` (eliminating per-call TLS `ExecBudget` calls and
/// memory traffic) and single-register `i64` returns (omitting unused `fp` returns on dual-reg
/// Unix ABIs) when every function in `lowered` is supported by Cranelift with no address-taken
/// callees.
fn configure_cranelift_internal_abi(lowered: &mut crate::jit::ir_lower::LoweredScript) {
    use crate::jit::backend::cranelift::CraneliftBackend;
    let backend = CraneliftBackend::new();
    if !backend.supports_function(&lowered.func)
        || func_has_indirect_or_const_ptr(&lowered.func)
        || lowered
            .callees
            .values()
            .any(|cf| !backend.supports_function(cf) || func_has_indirect_or_const_ptr(cf))
    {
        return;
    }
    let all_ids: Vec<CalleeId> = lowered.callees.keys().copied().collect();
    let allow_single_i64 = !super::use_out_ptr_ret_abi();
    let single_i64_ids: Vec<CalleeId> = if allow_single_i64 {
        all_ids
            .iter()
            .copied()
            .filter(|&cid| {
                lowered
                    .callees
                    .get(&cid)
                    .is_some_and(|cf| callee_returns_only_scalar_i64(cid, cf, lowered))
            })
            .collect()
    } else {
        Vec::new()
    };
    for &cid in &all_ids {
        lowered.func.mark_callee_reg_call_depth(cid);
    }
    for &cid in &single_i64_ids {
        lowered.func.mark_callee_single_i64_ret(cid);
    }
    for (&self_id, cfunc) in &mut lowered.callees {
        cfunc.set_uses_reg_call_depth(true);
        if single_i64_ids.contains(&self_id) {
            cfunc.set_uses_single_i64_ret(true);
        }
        for &cid in &all_ids {
            cfunc.mark_callee_reg_call_depth(cid);
        }
        for &cid in &single_i64_ids {
            cfunc.mark_callee_single_i64_ret(cid);
        }
    }
}

fn callee_all_ext_targets_resolved(
    callee_func: &IrFunction,
    self_id: CalleeId,
    callee_addrs: &HashMap<CalleeId, u64>,
    known_ids: &HashSet<CalleeId>,
) -> bool {
    collect_ext_callee_targets(callee_func, self_id, known_ids)
        .into_iter()
        .all(|target_id| callee_addrs.get(&target_id).copied().unwrap_or(0) != 0)
}

fn emit_single_callee_pass(
    callee_func: &IrFunction,
    tier: NativeTier,
    pass: usize,
    max_callee_passes: usize,
) -> Result<Option<(crate::jit::backend::EmittedCode, NativeTier)>, ()> {
    use crate::jit::backend::cranelift::CraneliftBackend;
    use crate::jit::backend::CodegenBackend;

    match tier {
        NativeTier::Tier1Cnp => match super::emit_tier1_cnp(callee_func) {
            Some(code) => Ok(Some((code, NativeTier::Tier1Cnp))),
            None if pass < max_callee_passes - 1 => Ok(None),
            None => Err(()),
        },
        NativeTier::Tier2Cranelift => {
            let supported = CraneliftBackend::new().supports_function(callee_func);
            if !supported && crate::is_debug_deopt_enabled() {
                for b in callee_func.blocks() {
                    for &iv in b.insts() {
                        if let Some(n) = callee_func.node(iv) {
                            if !CraneliftBackend::new().supports(n.op) {
                                eprintln!("callee_func unsupported op: {:?}", n.op);
                            }
                        }
                    }
                }
            }
            if supported {
                match CraneliftBackend::new().emit(callee_func) {
                    Ok(code) => return Ok(Some((code, NativeTier::Tier2Cranelift))),
                    Err(_) if pass < max_callee_passes - 1 => return Ok(None),
                    Err(e) => {
                        if crate::is_debug_deopt_enabled() {
                            eprintln!(
                                "publish_native Cranelift callee emit failed (attempting CNP if available): {e:?}"
                            );
                        }
                    }
                }
            }
            if callee_func.uses_reg_call_depth() {
                // Never fall back to Tier-1 CNP for a callee already committed to the
                // register-carried `call_depth` internal Cranelift ABI.
                return Err(());
            }
            match super::emit_tier1_cnp(callee_func) {
                Some(code) => Ok(Some((code, NativeTier::Tier1Cnp))),
                None if pass < max_callee_passes - 1 => Ok(None),
                None => Err(()),
            }
        }
        NativeTier::Tier2Wasm => Err(()),
    }
}

fn clear_infallible_after_cnp_fallback(
    lowered: &mut crate::jit::ir_lower::LoweredScript,
    callee_id: CalleeId,
    known_ids: &HashSet<CalleeId>,
    callee_addrs: &mut HashMap<CalleeId, u64>,
) {
    let was_infallible = lowered.func.is_callee_infallible(callee_id);
    lowered.func.unmark_callee_infallible(callee_id);
    let mut callers_to_reemit = Vec::new();
    for (&cid, cfunc) in &mut lowered.callees {
        if cfunc.is_callee_infallible(callee_id) {
            cfunc.unmark_callee_infallible(callee_id);
            if cid != callee_id
                && collect_ext_callee_targets(cfunc, cid, known_ids).contains(&callee_id)
            {
                callers_to_reemit.push(cid);
            }
        }
    }
    if was_infallible {
        for caller_id in callers_to_reemit {
            callee_addrs.insert(caller_id, 0);
        }
    }
}

fn apply_resolved_callee_addrs(
    callee_func: &mut IrFunction,
    callee_addrs: &HashMap<CalleeId, u64>,
) {
    for (&id, &addr) in callee_addrs {
        if addr != 0 {
            callee_func.set_callee_entry_addr(id, addr);
        }
    }
}

struct CalleeCompileState<'a> {
    known_ids: &'a HashSet<CalleeId>,
    callee_addrs: &'a mut HashMap<CalleeId, u64>,
    callee_tiers: &'a mut HashMap<CalleeId, NativeTier>,
    callee_slots: &'a mut Vec<crate::jit::backend::ExecutableSlabSlot>,
}

fn compile_ready_callee_waves(
    lowered: &mut crate::jit::ir_lower::LoweredScript,
    tier: NativeTier,
    ids: &[CalleeId],
    max_callee_passes: usize,
    state: &mut CalleeCompileState<'_>,
) -> Option<()> {
    loop {
        let mut wave: Vec<(CalleeId, crate::jit::backend::EmittedCode)> = Vec::new();
        let mut cnp_fallbacks: Vec<CalleeId> = Vec::new();
        for &callee_id in ids {
            if state.callee_addrs.get(&callee_id).copied().unwrap_or(0) != 0 {
                continue;
            }
            let Some(callee_func) = lowered.callees.get_mut(&callee_id) else {
                continue;
            };
            if !callee_all_ext_targets_resolved(
                callee_func,
                callee_id,
                state.callee_addrs,
                state.known_ids,
            ) {
                continue;
            }
            apply_resolved_callee_addrs(callee_func, state.callee_addrs);
            let (emitted, actual_tier) = emit_single_callee_pass(
                callee_func,
                tier,
                max_callee_passes - 1,
                max_callee_passes,
            )
            .ok()??;
            state.callee_tiers.insert(callee_id, actual_tier);
            if tier == NativeTier::Tier2Cranelift && actual_tier == NativeTier::Tier1Cnp {
                cnp_fallbacks.push(callee_id);
            }
            wave.push((callee_id, emitted));
        }
        if wave.is_empty() {
            break;
        }
        for (cid, slot, entry) in publish_emitted_batch_to_slab(&wave)? {
            state.callee_addrs.insert(cid, entry as u64);
            state.callee_slots.push(slot);
        }
        for fallback_id in cnp_fallbacks {
            clear_infallible_after_cnp_fallback(
                lowered,
                fallback_id,
                state.known_ids,
                state.callee_addrs,
            );
        }
    }
    Some(())
}

pub(super) fn compile_native_callees(
    lowered: &mut crate::jit::ir_lower::LoweredScript,
    tier: NativeTier,
) -> Option<(Vec<crate::jit::backend::ExecutableSlabSlot>, HashMap<CalleeId, NativeTier>)> {
    if lowered.callees.is_empty() {
        return Some((Vec::new(), HashMap::new()));
    }
    let mut callee_slots = Vec::new();
    let mut callee_addrs = HashMap::new();
    let mut callee_tiers = HashMap::new();
    let ids = sort_callee_ids_by_ext_calls(lowered);
    let known_ids: HashSet<CalleeId> = ids.iter().copied().collect();
    for &id in &ids {
        callee_addrs.insert(id, 0u64);
    }
    prepare_callee_functions(lowered, tier)?;
    let max_callee_passes = if tier == NativeTier::Tier2Cranelift { 3 } else { 2 };
    let mut state = CalleeCompileState {
        known_ids: &known_ids,
        callee_addrs: &mut callee_addrs,
        callee_tiers: &mut callee_tiers,
        callee_slots: &mut callee_slots,
    };
    compile_ready_callee_waves(lowered, tier, &ids, max_callee_passes, &mut state)?;
    if callee_addrs.values().any(|&addr| addr == 0) {
        for pass in 0..max_callee_passes {
            for &callee_id in &ids {
                let mut fell_back_to_cnp = false;
                let Some(callee_func) = lowered.callees.get_mut(&callee_id) else {
                    continue;
                };
                if pass > 0 && callee_addrs.get(&callee_id).copied().unwrap_or(0) != 0 {
                    let targets = collect_ext_callee_targets(callee_func, callee_id, &known_ids);
                    let needs_recompile = targets.into_iter().any(|target_id| {
                        let latest = callee_addrs.get(&target_id).copied().unwrap_or(0);
                        latest == 0 || callee_func.callee_entry_addr(target_id) != Some(latest)
                    });
                    if !needs_recompile {
                        continue;
                    }
                }
                apply_resolved_callee_addrs(callee_func, &callee_addrs);
                let Some((callee_emitted, actual_tier)) =
                    emit_single_callee_pass(callee_func, tier, pass, max_callee_passes).ok()?
                else {
                    continue;
                };
                callee_tiers.insert(callee_id, actual_tier);
                if tier == NativeTier::Tier2Cranelift && actual_tier == NativeTier::Tier1Cnp {
                    fell_back_to_cnp = true;
                }
                let (slot, callee_entry) = publish_emitted_to_slab(&callee_emitted)?;
                callee_addrs.insert(callee_id, callee_entry as u64);
                callee_slots.push(slot);
                if fell_back_to_cnp {
                    clear_infallible_after_cnp_fallback(
                        lowered,
                        callee_id,
                        &known_ids,
                        &mut callee_addrs,
                    );
                }
            }
        }
    }
    if callee_addrs.values().any(|&addr| addr == 0) {
        return None;
    }
    apply_resolved_callee_addrs(&mut lowered.func, &callee_addrs);
    Some((callee_slots, callee_tiers))
}
