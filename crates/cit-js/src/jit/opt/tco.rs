//! Self and Mutual Tail-Call Optimization (`tco`).
//!
//! Converts direct self-tail calls (`return f(...)`) and mutually-recursive cross-function
//! tail calls (`is_even(n) -> return is_odd(n - 1)` <-> `is_odd(n) -> return is_even(n - 1)`,
//! or arbitrary N-cycles `f -> g -> h -> f`) into zero-allocation SSA control-flow loops
//! (`Terminator::Jump`) executing in $O(1)$ stack space across Tier-1 CNP (`x86_64` &
//! `aarch64`) and Tier-2 Cranelift.

use std::collections::{HashMap, HashSet, VecDeque};

use crate::jit::backend::check_side_effect_free_prefix;
use crate::jit::ir::{
    BlockId, CalleeId, CalleeRef, IrFunction, IrType, OpCode, Terminator, ValueId,
};

/// Maximum combined basic blocks allowed in a fused mutual-tail-call state machine.
const MAX_FUSED_TCO_BLOCKS: usize = 64;

/// Computes the set of reachable `BlockId`s from `func.entry()`.
fn compute_reachable_blocks(func: &IrFunction) -> HashSet<BlockId> {
    let mut reachable = HashSet::new();
    let mut queue = VecDeque::from([func.entry()]);
    reachable.insert(func.entry());
    while let Some(b_id) = queue.pop_front() {
        let Some(blk) = func.blocks().get(b_id.0 as usize) else { continue };
        match &blk.term {
            Terminator::Jump { target, .. } => {
                if reachable.insert(*target) {
                    queue.push_back(*target);
                }
            }
            Terminator::Brif { then_block, else_block, .. } => {
                if reachable.insert(*then_block) {
                    queue.push_back(*then_block);
                }
                if reachable.insert(*else_block) {
                    queue.push_back(*else_block);
                }
            }
            Terminator::Return { .. } | Terminator::EntryBail { .. } => {}
        }
    }
    reachable
}

/// Computes the uniform return type across all reachable `Return` terminators in `func`.
/// Returns `None` if `func` has mixed return types or returns without a value.
fn uniform_return_type(func: &IrFunction) -> Option<IrType> {
    let reachable = compute_reachable_blocks(func);
    let mut found: Option<IrType> = None;
    for (idx, blk) in func.blocks().iter().enumerate() {
        if !reachable.contains(&BlockId(idx as u32)) {
            continue;
        }
        if let Terminator::Return { value } = &blk.term {
            let v = (*value)?;
            let ty = func.value_type(v);
            match found {
                None => found = Some(ty),
                Some(prev) if prev == ty => {}
                Some(_) => return None,
            }
        }
    }
    found
}

/// Counts total SSA uses of every `ValueId` across instructions and terminators in `func`.
fn count_ssa_uses(func: &IrFunction) -> HashMap<ValueId, usize> {
    let mut counts: HashMap<ValueId, usize> = HashMap::new();
    for blk in func.blocks() {
        for &iv in blk.insts() {
            if let Some(node) = func.node(iv) {
                for &op_v in node.operands() {
                    *counts.entry(op_v).or_insert(0) += 1;
                }
                if let Some(len_v) = func.load_len(iv) {
                    *counts.entry(len_v).or_insert(0) += 1;
                }
            }
        }
        match &blk.term {
            Terminator::Jump { args, .. } => {
                for &a in args {
                    *counts.entry(a).or_insert(0) += 1;
                }
            }
            Terminator::Brif { cond, then_args, else_args, .. } => {
                *counts.entry(*cond).or_insert(0) += 1;
                for &a in then_args.iter().chain(else_args.iter()) {
                    *counts.entry(a).or_insert(0) += 1;
                }
            }
            Terminator::Return { value: Some(v) } => {
                *counts.entry(*v).or_insert(0) += 1;
            }
            Terminator::Return { value: None } | Terminator::EntryBail { .. } => {}
        }
    }
    counts
}

fn const_val_eq(a: crate::jit::ir::ConstValue, b: crate::jit::ir::ConstValue) -> bool {
    use crate::jit::ir::ConstValue;
    match (a, b) {
        (ConstValue::I32(x), ConstValue::I32(y)) => x == y,
        (ConstValue::F64(x), ConstValue::F64(y)) => x.to_bits() == y.to_bits(),
        _ => false,
    }
}

fn uniform_const_return(func: &IrFunction) -> Option<crate::jit::ir::ConstValue> {
    let mut expected = None;
    for blk in func.blocks() {
        match blk.term {
            Terminator::Return { value: Some(v) } => {
                let cv = func.const_value(v)?;
                match expected {
                    None => expected = Some(cv),
                    Some(prev) if const_val_eq(prev, cv) => {}
                    Some(_) => return None,
                }
            }
            Terminator::Return { value: None } => return None,
            _ => {}
        }
    }
    expected
}

fn block_returns_constant(
    func: &IrFunction,
    blk: &crate::jit::ir::Block,
) -> Option<crate::jit::ir::ConstValue> {
    match &blk.term {
        Terminator::Return { value: Some(v) } => func.const_value(*v),
        Terminator::Jump { target, .. } => {
            let target_blk = func.blocks().get(target.0 as usize)?;
            let only_consts = target_blk.insts().iter().all(|&iv| {
                func.node(iv).is_some_and(|n| matches!(n.op, OpCode::ConstI32 | OpCode::ConstF64))
            });
            if !only_consts {
                return None;
            }
            match target_blk.term {
                Terminator::Return { value: Some(rv) } => func.const_value(rv),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Inspects block `b_idx` in `func` to check if it ends in an immediate tail `CallDirect`
/// (directly via `Terminator::Return`, via an empty 1-parameter return trampoline, or via an
/// unused self-call followed by returning the function's unique constant return value).
fn tail_call_in_block(
    func: &IrFunction,
    b_idx: usize,
    use_counts: &HashMap<ValueId, usize>,
) -> Option<(ValueId, CalleeId, Box<[IrType]>, IrType)> {
    let blk = func.blocks().get(b_idx)?;
    let last_inst = blk.insts().last().copied()?;
    let node = func.node(last_inst)?;
    if node.op != OpCode::CallDirect {
        return None;
    }
    let CalleeRef::Direct { callee_id, sig } = func.callee_ref(last_inst)? else {
        return None;
    };
    if sig.ret != node.ty {
        return None;
    }
    let direct_ret_match = match &blk.term {
        Terminator::Return { value: Some(v) } => *v == last_inst,
        Terminator::Jump { target, args } if args.len() == 1 && args[0] == last_inst => {
            func.blocks().get(target.0 as usize).is_some_and(|target_blk| {
                target_blk.insts().is_empty()
                    && target_blk.params.len() == 1
                    && matches!(
                        target_blk.term,
                        Terminator::Return { value: Some(rv) } if rv == target_blk.params[0]
                    )
            })
        }
        _ => false,
    };
    let uses = use_counts.get(&last_inst).copied().unwrap_or(0);
    if direct_ret_match && uses == 1 {
        return Some((last_inst, *callee_id, sig.params.clone(), sig.ret));
    }
    if uses == 0 && func.self_callee_id() == Some(*callee_id) {
        if let (Some(blk_c), Some(fn_c)) =
            (block_returns_constant(func, blk), uniform_const_return(func))
        {
            if const_val_eq(blk_c, fn_c) {
                return Some((last_inst, *callee_id, sig.params.clone(), sig.ret));
            }
        }
    }
    None
}

fn entry_param_types(func: &IrFunction) -> Vec<IrType> {
    func.block(func.entry()).params.iter().map(|&p| func.value_type(p)).collect()
}

/// Discovers the closed set of tail-callable functions reachable from `root_id`.
fn discover_tail_cluster(
    root_id: CalleeId,
    root_ret_ty: IrType,
    snapshot: &HashMap<CalleeId, IrFunction>,
) -> Option<(Vec<CalleeId>, bool)> {
    let root_func = snapshot.get(&root_id)?;
    if !root_func.entry_guards().is_empty() || !root_func.entry_param_shapes().is_empty() {
        return None;
    }
    let mut order = vec![root_id];
    let mut visited: HashSet<CalleeId> = HashSet::from([root_id]);
    let mut queue: VecDeque<CalleeId> = VecDeque::from([root_id]);
    let mut total_blocks = root_func.blocks().len();
    let mut has_any_tail_jump = false;

    while let Some(curr_id) = queue.pop_front() {
        let Some(curr_func) = snapshot.get(&curr_id) else { continue };
        let reachable = compute_reachable_blocks(curr_func);
        let use_counts = count_ssa_uses(curr_func);
        for b_idx in 0..curr_func.blocks().len() {
            if !reachable.contains(&BlockId(b_idx as u32)) {
                continue;
            }
            let Some((_, target_id, call_params, call_ret)) =
                tail_call_in_block(curr_func, b_idx, &use_counts)
            else {
                continue;
            };
            if call_ret != root_ret_ty {
                continue;
            }
            let Some(target_func) = snapshot.get(&target_id) else {
                continue;
            };
            if !target_func.entry_guards().is_empty()
                || !target_func.entry_param_shapes().is_empty()
                || uniform_return_type(target_func) != Some(root_ret_ty)
                || entry_param_types(target_func).as_slice() != call_params.as_ref()
            {
                continue;
            }
            if visited.contains(&target_id) {
                has_any_tail_jump = true;
                continue;
            }
            if total_blocks + target_func.blocks().len() > MAX_FUSED_TCO_BLOCKS {
                continue;
            }
            visited.insert(target_id);
            order.push(target_id);
            total_blocks += target_func.blocks().len();
            has_any_tail_jump = true;
            queue.push_back(target_id);
        }
    }

    if has_any_tail_jump {
        Some((order, true))
    } else {
        None
    }
}

/// Clones `src_func` blocks into `dst`, rewriting matched tail `CallDirect`s into `Jump`s.
fn clone_member_into_fused(
    src_func: &IrFunction,
    member_header: BlockId,
    headers: &HashMap<CalleeId, (BlockId, Vec<IrType>)>,
    dst: &mut IrFunction,
) {
    let reachable = compute_reachable_blocks(src_func);
    let src_entry = src_func.entry();
    let mut block_map: HashMap<BlockId, BlockId> = HashMap::new();
    let mut value_map: HashMap<ValueId, ValueId> = HashMap::new();

    block_map.insert(src_entry, member_header);
    let hdr_params = dst.block(member_header).params.clone();
    for (&old_p, &new_p) in src_func.block(src_entry).params.iter().zip(hdr_params.iter()) {
        value_map.insert(old_p, new_p);
    }

    for (idx, blk) in src_func.blocks().iter().enumerate() {
        let old_b = BlockId(idx as u32);
        if old_b == src_entry || !reachable.contains(&old_b) {
            continue;
        }
        let new_b = dst.add_block();
        block_map.insert(old_b, new_b);
        for &old_p in &blk.params {
            let new_p = dst.add_block_param(new_b, src_func.value_type(old_p));
            value_map.insert(old_p, new_p);
        }
    }

    let use_counts = count_ssa_uses(src_func);
    for (idx, blk) in src_func.blocks().iter().enumerate() {
        let old_b = BlockId(idx as u32);
        if !reachable.contains(&old_b) {
            continue;
        }
        let new_b = block_map[&old_b];
        let matched_tail = tail_call_in_block(src_func, idx, &use_counts).and_then(
            |(call_iv, target_id, call_params, _)| {
                let (target_hdr, hdr_tys) = headers.get(&target_id)?;
                if hdr_tys.as_slice() == call_params.as_ref() {
                    Some((call_iv, *target_hdr))
                } else {
                    None
                }
            },
        );
        let skip_iv = matched_tail.map(|(iv, _)| iv);

        for &inst_iv in blk.insts() {
            if Some(inst_iv) == skip_iv {
                continue;
            }
            let Some(node) = src_func.node(inst_iv) else { continue };
            let new_iv = dst.push_node(new_b, node, |v| *value_map.get(&v).unwrap_or(&v));
            value_map.insert(inst_iv, new_iv);
            if src_func.is_type_proven(inst_iv) {
                if let Some(tok) = dst.mint_slot_type_proven(new_iv, node.ty, false, false) {
                    dst.mark_type_proven(new_iv, tok);
                }
            }
            if src_func.is_shape_proven(inst_iv) {
                dst.mark_shape_proven_iv(new_iv);
            }
            if src_func.is_receiver_non_null_proven(inst_iv) {
                dst.mark_receiver_non_null_proven(new_iv);
            }
        }

        if let Some((call_iv, target_hdr)) = matched_tail {
            if let Some(call_node) = src_func.node(call_iv) {
                let jump_args: Vec<ValueId> =
                    call_node.operands().iter().map(|v| *value_map.get(v).unwrap_or(v)).collect();
                dst.set_terminator(new_b, Terminator::Jump { target: target_hdr, args: jump_args });
                continue;
            }
        }

        let mapped_term = match &blk.term {
            Terminator::Jump { target, args } => Terminator::Jump {
                target: block_map[target],
                args: args.iter().map(|v| *value_map.get(v).unwrap_or(v)).collect(),
            },
            Terminator::Brif { cond, then_block, then_args, else_block, else_args } => {
                Terminator::Brif {
                    cond: *value_map.get(cond).unwrap_or(cond),
                    then_block: block_map[then_block],
                    then_args: then_args.iter().map(|v| *value_map.get(v).unwrap_or(v)).collect(),
                    else_block: block_map[else_block],
                    else_args: else_args.iter().map(|v| *value_map.get(v).unwrap_or(v)).collect(),
                }
            }
            Terminator::Return { value } => {
                Terminator::Return { value: value.map(|v| *value_map.get(&v).unwrap_or(&v)) }
            }
            Terminator::EntryBail { guard } => Terminator::EntryBail { guard: *guard },
        };
        dst.set_terminator(new_b, mapped_term);
    }

    let existing_headers: HashSet<BlockId> = dst.loop_headers().iter().map(|lh| lh.block).collect();
    for lh in src_func.loop_headers() {
        if let Some(&mapped_b) = block_map.get(&lh.block) {
            if !existing_headers.contains(&mapped_b) {
                dst.add_loop_header(mapped_b);
            }
        }
    }
}

/// Fuses self-tail-calls and cross-function mutual tail-calls across `callees` into
/// zero-stack-frame SSA CFG loops. Fails closed per callee if SSA or SEFP checks reject.
pub fn fuse_tail_calls(callees: &mut HashMap<CalleeId, IrFunction>) -> bool {
    if callees.is_empty() {
        return false;
    }
    for callee_fn in callees.values_mut() {
        super::cfg::run_cfg_opt(callee_fn);
    }
    let snapshot = callees.clone();
    let mut keys: Vec<CalleeId> = snapshot.keys().copied().collect();
    keys.sort_by_key(|k| k.0);

    let mut any_fused = false;
    for root_id in keys {
        let Some(root_func) = snapshot.get(&root_id) else { continue };
        if root_func.self_callee_id() != Some(root_id) {
            continue;
        }
        let Some(root_ret_ty) = uniform_return_type(root_func) else { continue };
        let Some((cluster_order, _)) = discover_tail_cluster(root_id, root_ret_ty, &snapshot)
        else {
            continue;
        };

        let mut fused = IrFunction::new();
        fused.set_self_callee_id(root_id);
        let preheader = fused.entry();
        let root_param_tys = entry_param_types(root_func);
        let mut preheader_args = Vec::with_capacity(root_param_tys.len());
        for &pty in &root_param_tys {
            preheader_args.push(fused.add_block_param(preheader, pty));
        }

        let mut headers: HashMap<CalleeId, (BlockId, Vec<IrType>)> = HashMap::new();
        for &cid in &cluster_order {
            let member = &snapshot[&cid];
            let p_tys = entry_param_types(member);
            let hdr = fused.add_block();
            for &pty in &p_tys {
                fused.add_block_param(hdr, pty);
            }
            fused.add_loop_header(hdr);
            headers.insert(cid, (hdr, p_tys));
        }

        let root_hdr = headers[&root_id].0;
        fused
            .set_terminator(preheader, Terminator::Jump { target: root_hdr, args: preheader_args });

        for &cid in &cluster_order {
            let member = &snapshot[&cid];
            let hdr = headers[&cid].0;
            clone_member_into_fused(member, hdr, &headers, &mut fused);
        }

        if fused.verify_ssa_integrity().is_ok() {
            let cache = crate::jit::verifier::proof_cache();
            crate::jit::verifier::discharge_overflow_obligations(&mut fused, cache);
            crate::jit::verifier::discharge_bounds_obligations(&mut fused, cache);
            if check_side_effect_free_prefix(&fused).is_ok() {
                if let Some(slot) = callees.get_mut(&root_id) {
                    *slot = fused;
                    any_fused = true;
                }
            }
        }
    }
    any_fused
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jit::ir::{CalleeSig, PushableOp};

    #[test]
    fn mutual_two_cycle_tail_calls_fuse_into_call_free_loop() {
        let even_id = CalleeId(1);
        let odd_id = CalleeId(2);
        let sig = CalleeSig { params: Box::new([IrType::I32]), ret: IrType::Bool };

        let mut f_even = IrFunction::new();
        f_even.set_self_callee_id(even_id);
        let e0 = f_even.entry();
        let n_e = f_even.add_block_param(e0, IrType::I32);
        let z_e = f_even.push_const_i32(e0, 0);
        let is_z_e = f_even.push_binary(e0, PushableOp::CmpEqI32, n_e, z_e, IrType::Bool);
        let b_true = f_even.add_block();
        let b_step_e = f_even.add_block();
        f_even.set_terminator(
            e0,
            Terminator::Brif {
                cond: is_z_e,
                then_block: b_true,
                then_args: vec![],
                else_block: b_step_e,
                else_args: vec![],
            },
        );
        let one_t = f_even.push_const_i32(b_true, 1);
        let zero_t = f_even.push_const_i32(b_true, 0);
        let true_b = f_even.push_binary(b_true, PushableOp::CmpNeI32, one_t, zero_t, IrType::Bool);
        f_even.set_terminator(b_true, Terminator::Return { value: Some(true_b) });
        let one_e = f_even.push_const_i32(b_step_e, 1);
        let dec_e = f_even.push_binary(b_step_e, PushableOp::SubI32, n_e, one_e, IrType::I32);
        let call_odd = f_even
            .build_call_direct(
                b_step_e,
                CalleeRef::Direct { callee_id: odd_id, sig: sig.clone() },
                &[dec_e],
            )
            .expect("valid CallDirect");
        f_even.set_terminator(b_step_e, Terminator::Return { value: Some(call_odd) });

        let mut f_odd = IrFunction::new();
        f_odd.set_self_callee_id(odd_id);
        let o0 = f_odd.entry();
        let n_o = f_odd.add_block_param(o0, IrType::I32);
        let z_o = f_odd.push_const_i32(o0, 0);
        let is_z_o = f_odd.push_binary(o0, PushableOp::CmpEqI32, n_o, z_o, IrType::Bool);
        let b_false = f_odd.add_block();
        let b_step_o = f_odd.add_block();
        f_odd.set_terminator(
            o0,
            Terminator::Brif {
                cond: is_z_o,
                then_block: b_false,
                then_args: vec![],
                else_block: b_step_o,
                else_args: vec![],
            },
        );
        let z1 = f_odd.push_const_i32(b_false, 0);
        let false_b = f_odd.push_binary(b_false, PushableOp::CmpNeI32, z1, z1, IrType::Bool);
        f_odd.set_terminator(b_false, Terminator::Return { value: Some(false_b) });
        let one_o = f_odd.push_const_i32(b_step_o, 1);
        let dec_o = f_odd.push_binary(b_step_o, PushableOp::SubI32, n_o, one_o, IrType::I32);
        let call_even = f_odd
            .build_call_direct(b_step_o, CalleeRef::Direct { callee_id: even_id, sig }, &[dec_o])
            .expect("valid CallDirect");
        f_odd.set_terminator(b_step_o, Terminator::Return { value: Some(call_even) });

        let mut callees = HashMap::from([(even_id, f_even), (odd_id, f_odd)]);
        assert!(fuse_tail_calls(&mut callees));
        for fused_fn in callees.values() {
            assert!(fused_fn.verify_ssa_integrity().is_ok());
            let has_call = fused_fn.blocks().iter().any(|b| {
                b.insts()
                    .iter()
                    .any(|&iv| fused_fn.node(iv).is_some_and(|n| n.op == OpCode::CallDirect))
            });
            assert!(!has_call, "all tail CallDirect nodes must be eliminated into CFG Jumps");
        }
    }

    #[test]
    fn lowered_js_mutual_recursion_fuses_and_emits_on_both_backends() {
        #[cfg(all(unix, target_arch = "aarch64"))]
        use crate::jit::backend::aarch64::Aarch64CnpBackend;
        use crate::jit::backend::cranelift::CraneliftBackend;
        #[cfg(all(unix, target_arch = "x86_64"))]
        use crate::jit::backend::x86_64::X86_64CnpBackend;
        use crate::jit::backend::CodegenBackend;
        use crate::jit::ir_lower::lower_script_i32;

        let src = r#"
            function is_even(n) {
                if (n === 0) return true;
                return is_odd(n - 1);
            }
            function is_odd(n) {
                if (n === 0) return false;
                return is_even(n - 1);
            }
            is_even(200000);
        "#;
        let mut lowered = lower_script_i32(src).expect("lower mutual recursion");
        assert!(fuse_tail_calls(&mut lowered.callees), "lowered JS mutual recursion must fuse");
        for cf in lowered.callees.values() {
            #[cfg(all(unix, target_arch = "x86_64"))]
            assert!(X86_64CnpBackend::new().emit(cf).is_ok());
            #[cfg(all(unix, target_arch = "aarch64"))]
            assert!(Aarch64CnpBackend::new().emit(cf).is_ok());
            assert!(CraneliftBackend::new().supports_function(cf));
            assert!(CraneliftBackend::new().emit(cf).is_ok());
        }

        let src3 = r#"
            function f(x) { if (x <= 0) return 42; return g(x - 1); }
            function g(x) { if (x <= 0) return 43; return h(x - 1); }
            function h(x) { if (x <= 0) return 44; return f(x - 1); }
            f(6);
        "#;
        let rt1 = crate::jit::tiering::TieringRuntime::new(1, usize::MAX);
        let (r1, d1, _) = crate::differential::run_jit_with(&rt1, src3);
        let rt2 = crate::jit::tiering::TieringRuntime::new(1, 2);
        let _ = crate::differential::run_jit_with(&rt2, src3);
        let (r2, d2, _) = crate::differential::run_jit_with(&rt2, src3);
        assert!(!d1 && !d2);
        assert!(
            r1.equiv(&r2),
            "Tier-1 and Tier-2 must agree on 3-cycle mutual recursion: {r1:?} vs {r2:?}"
        );
    }
}
