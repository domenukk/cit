//! Static post-`StoreRaw` bailout-freedom verifier for zero-copy in-place `TypedArray` borrows.
//!
//! When a compiled native function writes to a mutated `TypedArray` parameter via `OpCode::StoreRaw`,
//! mutating the caller's `ArrayBuffer` in-place (zero-copy) is only transactionally sound if NO
//! runtime bailout — including bounds/shape/null/overflow checks, runtime allocations, calls, or
//! loop-fuel exhaustion — can ever occur after the first `StoreRaw` executes. If any bailout could
//! happen after a store, callers fall back cleanly to a reusable thread-local transactional scratch
//! buffer that only commits back on non-bailing completion.

use rustc_hash::FxHashSet;

use crate::jit::exec_budget::{compute_backedge_targets, DEFAULT_NATIVE_LOOP_FUEL};
use crate::jit::ir::{BlockId, ConstValue, IrFunction, IrType, OpCode, Terminator, ValueId};

/// Maximum constant loop upper bound accepted as strictly below `DEFAULT_NATIVE_LOOP_FUEL`.
const MAX_SAFE_CONST_LOOP_BOUND: i32 = 1_000_000;

const _: () = {
    assert!((MAX_SAFE_CONST_LOOP_BOUND as i64) * 4 < DEFAULT_NATIVE_LOOP_FUEL);
};

struct PostStoreFacts {
    inbounds_exact: FxHashSet<(ValueId, ValueId)>,
    inbounds_sub1: FxHashSet<(ValueId, ValueId)>,
    positive_limits: FxHashSet<ValueId>,
}

fn raw_access_is_bailout_free(
    func: &IrFunction,
    iv: ValueId,
    op: OpCode,
    ops: &[ValueId],
    facts: &PostStoreFacts,
) -> bool {
    if crate::jit::slh::is_enabled() || ops.len() < 2 {
        return false;
    }
    let (base, idx) = (ops[0], ops[1]);
    let expected_sid =
        if op == OpCode::LoadRaw { func.load_raw_kind(iv) } else { func.store_raw_kind(iv) }
            .map(|k| crate::jit::ir::ShapeId(k.shape_id()));
    // `borrow.rs` guarantees non-null `ObjHeader*` with exact `entry_param_shapes` for
    // specialized `TypedArray` entry parameters, while emitted code retains runtime
    // defense-in-depth checks for raw direct callers.
    let entry_shape_ok =
        expected_sid.is_some() && func.entry_param_shapes().get(&base).copied() == expected_sid;
    let sub1_inbounds = op == OpCode::LoadRaw
        && func.node(idx).is_some_and(|idx_n| {
            matches!(idx_n.op, OpCode::SubI32 | OpCode::SubI32Ovf)
                && idx_n.operands().len() == 2
                && func.const_value(idx_n.operands()[1]) == Some(ConstValue::I32(1))
                && facts.inbounds_sub1.contains(&(base, idx_n.operands()[0]))
        });
    let zero_inbounds = op == OpCode::LoadRaw
        && func.const_value(idx) == Some(ConstValue::I32(0))
        && facts
            .inbounds_sub1
            .iter()
            .any(|&(b, lim)| b == base && facts.positive_limits.contains(&lim));
    let bounds_ok = func.is_bounds_proven(iv)
        || (op == OpCode::LoadRaw && facts.inbounds_exact.contains(&(base, idx)))
        || sub1_inbounds
        || zero_inbounds;
    matches!(func.value_type(base), IrType::Val | IrType::Ptr(_))
        && bounds_ok
        && (func.is_shape_proven(iv) || entry_shape_ok)
        && (func.is_receiver_non_null_proven(iv)
            || func.is_value_non_null_proven(base)
            || entry_shape_ok)
}

/// Returns `true` iff `iv` can never trigger a runtime bailout along any path after a `StoreRaw`.
fn inst_is_provably_bailout_free(func: &IrFunction, iv: ValueId, facts: &PostStoreFacts) -> bool {
    let Some(node) = func.node(iv) else {
        return false;
    };
    let ops = node.operands();
    match node.op {
        OpCode::ConstI32
        | OpCode::ConstF64
        | OpCode::ConstNull
        | OpCode::ConstUndefined
        | OpCode::AddI32
        | OpCode::SubI32
        | OpCode::MulI32
        | OpCode::BitAndI32
        | OpCode::BitOrI32
        | OpCode::BitXorI32
        | OpCode::ShlI32
        | OpCode::ShrI32
        | OpCode::UshrI32
        | OpCode::Clz32
        | OpCode::AddF64
        | OpCode::SubF64
        | OpCode::MulF64
        | OpCode::DivF64
        | OpCode::ModF64
        | OpCode::MathUnaryF64
        | OpCode::MathBinaryF64
        | OpCode::NegF64
        | OpCode::AbsF64
        | OpCode::SqrtF64
        | OpCode::FroundF64
        | OpCode::NotBool
        | OpCode::NotF64
        | OpCode::IsUndefined
        | OpCode::IsNull
        | OpCode::CmpEqI32
        | OpCode::CmpNeI32
        | OpCode::CmpLtI32
        | OpCode::CmpLeI32
        | OpCode::CmpGtI32
        | OpCode::CmpGeI32
        | OpCode::CmpEqF64
        | OpCode::CmpNeF64
        | OpCode::CmpLtF64
        | OpCode::CmpLeF64
        | OpCode::CmpGtF64
        | OpCode::CmpGeF64
        | OpCode::I32ToF64
        | OpCode::F64ToInt32 => true,
        OpCode::AddI32Ovf | OpCode::MulI32Ovf => func.is_overflow_proven(iv),
        OpCode::SubI32Ovf => {
            func.is_overflow_proven(iv)
                || (ops.len() == 2
                    && facts.positive_limits.contains(&ops[0])
                    && func.const_value(ops[1]) == Some(ConstValue::I32(1)))
        }
        OpCode::LoadRaw | OpCode::StoreRaw => {
            raw_access_is_bailout_free(func, iv, node.op, ops, facts)
        }
        OpCode::ArrayLen => {
            let Some(&base) = ops.first() else {
                return false;
            };
            let entry_arr_ok = func.entry_param_shapes().get(&base).is_some_and(|&sid| {
                sid == crate::jit::ir::ShapeId::ARRAY
                    || crate::value::TypedArrayKind::from_shape_id(sid.as_u32()).is_some()
            });
            matches!(func.value_type(base), IrType::Val | IrType::Ptr(_))
                && (func.is_shape_proven(iv) || entry_arr_ok)
                && (func.is_receiver_non_null_proven(iv)
                    || func.is_value_non_null_proven(base)
                    || entry_arr_ok)
        }
        _ => false,
    }
}

/// Returns `true` iff every first entry from `func.entry()` into `target` must traverse the
/// single `then` edge from `expected_pred` (permitting loop backedges from blocks dominated by
/// `target`, while rejecting duplicate edges from `expected_pred` and side entries that bypass
/// the conditional guard).
fn entered_only_via_single_preheader_edge(
    func: &IrFunction,
    target: BlockId,
    expected_pred: BlockId,
    idom: &rustc_hash::FxHashMap<BlockId, BlockId>,
) -> bool {
    if target == func.entry() || target == expected_pred {
        return false;
    }
    if !crate::jit::opt::loops::dominates(expected_pred, target, idom) {
        return false;
    }
    let mut preheader_edges = 0usize;
    for (idx, blk) in func.blocks().iter().enumerate() {
        let bid = BlockId(idx as u32);
        let hits = match &blk.term {
            Terminator::Jump { target: t, .. } => usize::from(*t == target),
            Terminator::Brif { then_block, else_block, .. } => {
                usize::from(*then_block == target) + usize::from(*else_block == target)
            }
            Terminator::Return { .. } | Terminator::EntryBail { .. } => 0,
        };
        if hits == 0 {
            continue;
        }
        if bid == expected_pred {
            preheader_edges += hits;
        } else if !crate::jit::opt::loops::dominates(target, bid, idom) {
            return false;
        }
    }
    preheader_edges == 1
}

/// Collects bounds and positivity facts guaranteed on every path that has executed at least one
/// `StoreRaw` block, derived from dominating preheader bounds guards on entry parameters.
fn collect_post_store_facts(
    func: &IrFunction,
    store_blocks: &[(BlockId, usize)],
) -> PostStoreFacts {
    let mut facts = PostStoreFacts {
        inbounds_exact: FxHashSet::default(),
        inbounds_sub1: FxHashSet::default(),
        positive_limits: FxHashSet::default(),
    };
    if func.preheader_bounds_guards().is_empty() || store_blocks.is_empty() {
        return facts;
    }
    let idom = crate::jit::opt::loops::compute_idom(func);
    let entry_params = &func.block(func.entry()).params;
    for g in func.preheader_bounds_guards() {
        if !entry_params.contains(&g.base) {
            continue;
        }
        let guard_dominates_all_stores = match g.entry_cond {
            None => store_blocks.iter().all(|&(sb, _)| {
                g.preheader == sb || crate::jit::opt::loops::dominates(g.preheader, sb, &idom)
            }),
            Some(cond_iv) => {
                matches!(
                    &func.block(g.preheader).term,
                    Terminator::Brif { cond, then_block, else_block, .. }
                        if *cond == cond_iv
                            && *then_block != *else_block
                            && entered_only_via_single_preheader_edge(
                                func,
                                *then_block,
                                g.preheader,
                                &idom,
                            )
                            && store_blocks.iter().all(|&(sb, _)| {
                                *then_block == sb
                                    || crate::jit::opt::loops::dominates(*then_block, sb, &idom)
                            })
                )
            }
        };
        if !guard_dominates_all_stores {
            continue;
        }
        facts.inbounds_exact.insert((g.base, g.idx_max));
        if let Some(cond_iv) = g.entry_cond {
            if let Some(cn) = func.node(cond_iv) {
                let cops = cn.operands();
                if cn.op == OpCode::CmpLtI32
                    && cops.len() == 2
                    && matches!(func.const_value(cops[0]), Some(ConstValue::I32(c)) if c >= 0)
                {
                    let lim = cops[1];
                    facts.positive_limits.insert(lim);
                    if func.node(g.idx_max).is_some_and(|mn| {
                        matches!(mn.op, OpCode::SubI32 | OpCode::SubI32Ovf)
                            && mn.operands().len() == 2
                            && mn.operands()[0] == lim
                            && func.const_value(mn.operands()[1]) == Some(ConstValue::I32(1))
                    }) {
                        facts.inbounds_sub1.insert((g.base, lim));
                    }
                }
            }
        }
    }
    facts
}

fn block_successors(func: &IrFunction, bid: BlockId) -> [Option<BlockId>; 2] {
    match &func.block(bid).term {
        Terminator::Jump { target, .. } => [Some(*target), None],
        Terminator::Brif { then_block, else_block, .. } => [Some(*then_block), Some(*else_block)],
        Terminator::Return { .. } | Terminator::EntryBail { .. } => [None, None],
    }
}

fn is_positive_step_update(func: &IrFunction, arg: ValueId, iv_param: ValueId) -> bool {
    let Some(node) = func.node(arg) else {
        return false;
    };
    let is_add = match node.op {
        OpCode::AddI32Ovf => func.is_overflow_proven(arg),
        OpCode::AddI32 => func.is_overflow_proven(arg),
        _ => false,
    };
    if !is_add || node.operands().len() != 2 {
        return false;
    }
    let (a, b) = (node.operands()[0], node.operands()[1]);
    (a == iv_param && matches!(func.const_value(b), Some(ConstValue::I32(c)) if c >= 1))
        || (b == iv_param && matches!(func.const_value(a), Some(ConstValue::I32(c)) if c >= 1))
}

fn is_bounded_upper_val(func: &IrFunction, bound: ValueId, entry_params: &[ValueId]) -> bool {
    if let Some(ConstValue::I32(c)) = func.const_value(bound) {
        return (0..=MAX_SAFE_CONST_LOOP_BOUND).contains(&c);
    }
    if let Some(node) = func.node(bound) {
        if node.op == OpCode::ArrayLen {
            return node.operands().first().is_some_and(|b| entry_params.contains(b));
        }
    }
    false
}

fn compute_natural_loop_body(
    func: &IrFunction,
    hdr: BlockId,
    edge_reachable: &FxHashSet<BlockId>,
    backedge_sources: &[BlockId],
) -> FxHashSet<BlockId> {
    let mut rev_edges: rustc_hash::FxHashMap<BlockId, Vec<BlockId>> =
        rustc_hash::FxHashMap::default();
    for &bid in edge_reachable {
        for succ in block_successors(func, bid).into_iter().flatten() {
            rev_edges.entry(succ).or_default().push(bid);
        }
    }
    let mut loop_body = FxHashSet::default();
    loop_body.insert(hdr);
    let mut body_wl = backedge_sources.to_vec();
    while let Some(b) = body_wl.pop() {
        if loop_body.insert(b) {
            if let Some(preds) = rev_edges.get(&b) {
                for &p in preds {
                    if !loop_body.contains(&p) {
                        body_wl.push(p);
                    }
                }
            }
        }
    }
    loop_body
}

/// Checks whether a single loop header `hdr` inside `edge_reachable` is proven to terminate in
/// strictly fewer iterations than `DEFAULT_NATIVE_LOOP_FUEL`.
fn single_loop_is_fuel_bounded(
    func: &IrFunction,
    hdr: BlockId,
    edge_reachable: &FxHashSet<BlockId>,
) -> bool {
    let entry_params = &func.block(func.entry()).params;
    let hdr_blk = func.block(hdr);

    // Collect incoming edges to `hdr` from outside (init) and inside `edge_reachable` (backedges).
    let mut init_args: Vec<Vec<ValueId>> = vec![Vec::new(); hdr_blk.params.len()];
    let mut back_args: Vec<Vec<ValueId>> = vec![Vec::new(); hdr_blk.params.len()];
    let mut backedge_sources = Vec::new();

    for (bi, blk) in func.blocks().iter().enumerate() {
        let bid = BlockId(bi as u32);
        let is_back = edge_reachable.contains(&bid);
        let mut record_edge = |target: BlockId, args: &[ValueId]| {
            if target != hdr {
                return;
            }
            if is_back {
                backedge_sources.push(bid);
            }
            for (idx, &a) in args.iter().enumerate() {
                if idx < hdr_blk.params.len() {
                    if is_back {
                        back_args[idx].push(a);
                    } else {
                        init_args[idx].push(a);
                    }
                }
            }
        };
        match &blk.term {
            Terminator::Jump { target, args } => record_edge(*target, args),
            Terminator::Brif { then_block, then_args, else_block, else_args, .. } => {
                record_edge(*then_block, then_args);
                record_edge(*else_block, else_args);
            }
            Terminator::Return { .. } | Terminator::EntryBail { .. } => {}
        }
    }
    if backedge_sources.is_empty() {
        return false;
    }

    let loop_body = compute_natural_loop_body(func, hdr, edge_reachable, &backedge_sources);

    for (p_idx, &iv_param) in hdr_blk.params.iter().enumerate() {
        if func.value_type(iv_param) != IrType::I32 {
            continue;
        }
        let inits_nonneg = !init_args[p_idx].is_empty()
            && init_args[p_idx]
                .iter()
                .all(|&a| matches!(func.const_value(a), Some(ConstValue::I32(c)) if c >= 0));
        if !inits_nonneg {
            continue;
        }
        let all_backs_step = !back_args[p_idx].is_empty()
            && back_args[p_idx].iter().all(|&a| is_positive_step_update(func, a, iv_param));
        if !all_backs_step {
            continue;
        }

        // Case 1: Header's own `Brif` compares `iv_param < bound` / `iv_param <= bound` against a
        // proven bounded value (`<= 1_000_000` or `ArrayLen(entry_param)`), exiting `loop_body`.
        if let Terminator::Brif { cond, then_block, else_block, .. } = &hdr_blk.term {
            if let Some(cn) = func.node(*cond) {
                let ops = cn.operands();
                if ops.len() == 2 && ops[0] == iv_param {
                    let exits_on_false = matches!(cn.op, OpCode::CmpLtI32 | OpCode::CmpLeI32)
                        && !loop_body.contains(else_block)
                        && is_bounded_upper_val(func, ops[1], entry_params);
                    let exits_on_true = matches!(cn.op, OpCode::CmpGeI32 | OpCode::CmpGtI32)
                        && !loop_body.contains(then_block)
                        && is_bounded_upper_val(func, ops[1], entry_params);
                    if exits_on_false || exits_on_true {
                        return true;
                    }
                }
            }
        }

        // Case 2: Every backedge latch block (e.g., the sole body block of a counted `for` loop)
        // unconditionally executes a bounds-proven `LoadRaw` or `StoreRaw` indexed by `iv_param`
        // on an entry `TypedArray` parameter (whose length is capped at `MAX_FAST_ARRAY_ELEMS`).
        let all_latches_bounded = backedge_sources.iter().all(|&latch_bid| {
            func.block(latch_bid).insts.iter().any(|&inst_iv| {
                let Some(n) = func.node(inst_iv) else {
                    return false;
                };
                if !matches!(n.op, OpCode::LoadRaw | OpCode::StoreRaw) || n.operands().len() < 2 {
                    return false;
                }
                let base = n.operands()[0];
                let idx = n.operands()[1];
                entry_params.contains(&base) && idx == iv_param && func.is_bounds_proven(inst_iv)
            })
        });
        if all_latches_bounded {
            return true;
        }
    }
    false
}

/// Computes whether `func` can safely mutate an input `TypedArray` `ArrayBuffer` in-place
/// (zero-copy) without risking observable partial writes on any runtime bailout or loop timeout.
#[must_use]
pub(super) fn compute_raw_stores_bailout_free(func: &IrFunction, may_allocate: bool) -> bool {
    if may_allocate {
        return false;
    }

    let mut store_blocks: Vec<(BlockId, usize)> = Vec::new();
    for (bi, blk) in func.blocks().iter().enumerate() {
        if let Some(first_pos) =
            blk.insts.iter().position(|&iv| func.node(iv).is_some_and(|n| n.op == OpCode::StoreRaw))
        {
            store_blocks.push((BlockId(bi as u32), first_pos));
        }
    }
    if store_blocks.is_empty() {
        return true;
    }

    // BFS all blocks reachable via >= 1 CFG edge from any block containing `StoreRaw`.
    let mut edge_reachable = FxHashSet::default();
    let mut worklist: Vec<BlockId> = Vec::new();
    for &(sb, _) in &store_blocks {
        for succ in block_successors(func, sb).into_iter().flatten() {
            if edge_reachable.insert(succ) {
                worklist.push(succ);
            }
        }
    }
    while let Some(bid) = worklist.pop() {
        for succ in block_successors(func, bid).into_iter().flatten() {
            if edge_reachable.insert(succ) {
                worklist.push(succ);
            }
        }
    }

    let post_store_facts = collect_post_store_facts(func, &store_blocks);

    // Pre-header bounds guards emit runtime bail branches at the end of `g.preheader`; fail
    // closed if any store block or post-store reachable block carries one.
    if func.preheader_bounds_guards().iter().any(|g| {
        edge_reachable.contains(&g.preheader)
            || store_blocks.iter().any(|&(sb, _)| sb == g.preheader)
    }) {
        return false;
    }

    // Every instruction strictly after the first `StoreRaw` in each store block must be
    // provably bailout-free, and its terminator must not be `EntryBail`.
    for &(sb, first_pos) in &store_blocks {
        let blk = func.block(sb);
        if matches!(blk.term, Terminator::EntryBail { .. }) {
            return false;
        }
        for &iv in &blk.insts[first_pos + 1..] {
            if !inst_is_provably_bailout_free(func, iv, &post_store_facts) {
                return false;
            }
        }
    }

    // Every instruction in every block reachable via an edge from a store block (including the
    // store block itself if it sits inside a loop!) must be provably bailout-free.
    for &bid in &edge_reachable {
        let blk = func.block(bid);
        if matches!(blk.term, Terminator::EntryBail { .. }) {
            return false;
        }
        for &iv in &blk.insts {
            if !inst_is_provably_bailout_free(func, iv, &post_store_facts) {
                return false;
            }
        }
    }

    // Verify no loop reachable after a `StoreRaw` can exhaust `DEFAULT_NATIVE_LOOP_FUEL`.
    // When a loop is reachable after `StoreRaw`, require it to be the ONLY loop in the entire
    // function so no preceding loop can deplete fuel before entering the post-store loop.
    let backedge_targets = compute_backedge_targets(func);
    let reachable_loops: Vec<BlockId> =
        edge_reachable.iter().copied().filter(|b| backedge_targets.contains(b)).collect();
    match reachable_loops.as_slice() {
        [] => true,
        [hdr] if backedge_targets.len() == 1 => {
            single_loop_is_fuel_bounded(func, *hdr, &edge_reachable)
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::jit::ir_lower::{lower_function_entry, FnEntryParamSpec};
    use crate::jit::opt::optimize_function_with_callees;
    use crate::jit::verifier::{discharge_all_obligations, proof_cache};
    use crate::value::TypedArrayKind;

    fn optimize_entry_ir(src: &str, name: &str, specs: &[FnEntryParamSpec]) -> IrFunction {
        let mut lowered = lower_function_entry(src, name, specs)
            .unwrap_or_else(|e| panic!("lower_function_entry({name}) failed: {e:?}"));
        let empty = HashMap::new();
        optimize_function_with_callees(&mut lowered.func, &empty);
        discharge_all_obligations(&mut lowered.func, proof_cache());
        crate::jit::opt::sra_phi::propagate_heap_shape_and_non_null_provenance_with_callees(
            &mut lowered.func,
            &empty,
        );
        lowered.func
    }

    #[test]
    fn single_bounded_saxpy_loop_is_bailout_free_while_preceding_loop_and_post_ovf_are_not() {
        let saxpy_ir = optimize_entry_ir(
            "function saxpy(dst, a, b, scale, n) {
                for (let i = 0; i < n; i++) {
                    dst[i] = a[i] * scale + b[i];
                }
                return dst[n - 1];
            }",
            "saxpy",
            &[
                FnEntryParamSpec::TypedArray(TypedArrayKind::Float64),
                FnEntryParamSpec::TypedArray(TypedArrayKind::Float64),
                FnEntryParamSpec::TypedArray(TypedArrayKind::Float64),
                FnEntryParamSpec::F64,
                FnEntryParamSpec::I32,
            ],
        );
        let expect_zc = !crate::jit::slh::is_enabled();
        assert_eq!(
            compute_raw_stores_bailout_free(&saxpy_ir, false),
            expect_zc,
            "LICM-guarded SAXPY returning dst[n - 1] bailout-freedom must match !slh::is_enabled()"
        );

        let bad_post_read_ir = optimize_entry_ir(
            "function saxpy_oob(dst, a, b, scale, n) {
                for (let i = 0; i < n; i++) {
                    dst[i] = a[i] * scale + b[i];
                }
                return dst[n];
            }",
            "saxpy_oob",
            &[
                FnEntryParamSpec::TypedArray(TypedArrayKind::Float64),
                FnEntryParamSpec::TypedArray(TypedArrayKind::Float64),
                FnEntryParamSpec::TypedArray(TypedArrayKind::Float64),
                FnEntryParamSpec::F64,
                FnEntryParamSpec::I32,
            ],
        );
        assert!(
            !compute_raw_stores_bailout_free(&bad_post_read_ir, false),
            "unproven post-loop dst[n] read may bail after StoreRaw"
        );

        let clean_saxpy_ir = optimize_entry_ir(
            "function clean_saxpy(dst, a, b, scale, n) {
                for (let i = 0; i < n; i++) {
                    dst[i] = a[i] * scale + b[i];
                }
                return n;
            }",
            "clean_saxpy",
            &[
                FnEntryParamSpec::TypedArray(TypedArrayKind::Float64),
                FnEntryParamSpec::TypedArray(TypedArrayKind::Float64),
                FnEntryParamSpec::TypedArray(TypedArrayKind::Float64),
                FnEntryParamSpec::F64,
                FnEntryParamSpec::I32,
            ],
        );
        assert_eq!(
            compute_raw_stores_bailout_free(&clean_saxpy_ir, false),
            expect_zc,
            "single LICM-guarded SAXPY loop returning scalar must match !slh::is_enabled()"
        );
        assert!(
            !compute_raw_stores_bailout_free(&clean_saxpy_ir, true),
            "allocating unit must never be marked bailout-free"
        );

        let two_loop_ir = optimize_entry_ir(
            "function two_loops(dst, m) {
                let s = 0;
                for (let k = 0; k < m; k++) { s = (s + k) | 0; }
                for (let i = 0; i < dst.length; i++) { dst[i] = i; }
                return s;
            }",
            "two_loops",
            &[FnEntryParamSpec::TypedArray(TypedArrayKind::Int32), FnEntryParamSpec::I32],
        );
        assert!(
            !compute_raw_stores_bailout_free(&two_loop_ir, false),
            "preceding loop could deplete fuel before post-StoreRaw loop finishes"
        );

        let post_ovf_ir = optimize_entry_ir(
            "function store_then_ovf(dst, x) {
                if (dst.length > 0) {
                    dst[0] = 7;
                    return x + 1;
                }
                return 0;
            }",
            "store_then_ovf",
            &[FnEntryParamSpec::TypedArray(TypedArrayKind::Int32), FnEntryParamSpec::I32],
        );
        assert!(
            !compute_raw_stores_bailout_free(&post_ovf_ir, false),
            "unproven AddI32Ovf after StoreRaw must disqualify in-place mutation"
        );
    }
}
