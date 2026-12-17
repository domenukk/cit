//! 2-level small constant & triangular loop-nest unrolling (`loops::unroll::nest`).
//!
//! Matches 2-level loop nests `(L_outer, L_inner)` where `L_outer` has constant trip count
//! `<= MAX_UNROLL_TRIP_COUNT` (`8`) and `L_inner` has constant step `1`, constant upper bound
//! `<= 8`, and lower bound `i_outer + c` (or constant) such that the exact total inner body
//! evaluations across all outer iterations is `<= MAX_SMALL_NEST_INNER_EVALS` (`16`).
//!
//! Unrolls `L_outer` first, runs constant folding + CFG simplification so `i_outer + c` folds
//! to immediate constants (`1, 2, 3, 4`), and then unrolls each spawned `L_inner` instance
//! (cleanly folding `0`-trip tails such as `4..4`).

use std::collections::HashMap;

use super::*;
use crate::jit::ir::CalleeId;
use crate::jit::opt::sra::CalleeEscapeSummary;

const MAX_SMALL_NEST_INNER_EVALS: u32 = 16;
const MAX_SMALL_NEST_OUTER_INSTS: usize = 128;
const MAX_SMALL_NEST_INNER_INSTS: usize = 96;
const MAX_SMALL_NEST_TOTAL_INSTS: usize = 512;

#[derive(Clone, Copy)]
enum InnerInitBound {
    Const(i32),
    OuterOffset(i32),
}

fn find_inner_bound_spec(
    func: &IrFunction,
    outer: &NaturalLoop,
    biv_out: &LoopInductionVariable,
    inner: &NaturalLoop,
) -> Option<(InnerInitBound, i32, OpCode)> {
    if inner.blocks.len() > 3 {
        return None;
    }
    let pre_in = unique_out_of_loop_pred(func, inner.header, &inner.blocks)?;
    if !outer.blocks.contains(&pre_in) {
        return None;
    }
    let _ = check_unroll_single_exit_and_latches(func, inner.header, &inner.blocks)?;
    let ivs_in = analyze_loop_induction_variables(func, inner.header, pre_in, &inner.blocks);
    for iv_in in &ivs_in {
        if iv_in.is_derived || iv_in.scale != 1 || iv_in.offset != 0 || iv_in.step != 1 {
            continue;
        }
        let Some(ConstValue::I32(limit_in)) = resolve_const_value(func, iv_in.limit_val) else {
            continue;
        };
        if !(0..=MAX_UNROLL_TRIP_COUNT as i32).contains(&limit_in) {
            continue;
        }
        let init_bound = if let Some(ConstValue::I32(c)) = resolve_const_value(func, iv_in.init_val)
        {
            Some(InnerInitBound::Const(c))
        } else if let Some((origin_p, off_c)) =
            resolve_loop_param_alias(func, outer.header, &outer.blocks, iv_in.init_val)
        {
            (origin_p == biv_out.param).then_some(InnerInitBound::OuterOffset(off_c))
        } else {
            None
        };
        if let Some(ib) = init_bound {
            return Some((ib, limit_in, iv_in.cmp_op));
        }
    }
    None
}

fn match_small_nest_candidate(
    func: &IrFunction,
    loops: &[NaturalLoop],
    outer: &NaturalLoop,
) -> Option<u64> {
    let children: Vec<&NaturalLoop> = loops
        .iter()
        .filter(|c| c.header != outer.header && outer.blocks.contains(&c.header))
        .collect();
    if children.len() != 1 {
        return None;
    }
    let inner = children[0];
    let inner_has_child =
        loops.iter().any(|c| c.header != inner.header && inner.blocks.contains(&c.header));
    if inner_has_child {
        return None;
    }

    let pre_out = unique_out_of_loop_pred(func, outer.header, &outer.blocks)?;
    let (_, biv_out, trip_outer) = find_const_trip_biv(func, outer.header, pre_out, &outer.blocks)?;
    if trip_outer == 0 || trip_outer > u64::from(MAX_UNROLL_TRIP_COUNT) {
        return None;
    }
    let ConstValue::I32(init_out) = resolve_const_value(func, biv_out.init_val)? else {
        return None;
    };

    let (init_bound, limit_in, cmp_in) = find_inner_bound_spec(func, outer, &biv_out, inner)?;
    let mut total_inner_evals = 0u32;
    for k in 0..trip_outer {
        let step_delta = (k as i32).checked_mul(biv_out.step)?;
        let outer_iv_val = init_out.checked_add(step_delta)?;
        let j_init = match init_bound {
            InnerInitBound::Const(c) => c,
            InnerInitBound::OuterOffset(off) => outer_iv_val.checked_add(off)?,
        };
        let inner_trips = compute_trip_count(j_init, 1, limit_in, cmp_in)?;
        total_inner_evals = total_inner_evals.checked_add(inner_trips)?;
        if total_inner_evals > MAX_SMALL_NEST_INNER_EVALS {
            return None;
        }
    }

    let inner_insts: usize = inner.blocks.iter().map(|&b| func.block(b).insts.len()).sum();
    let outer_insts: usize = outer.blocks.iter().map(|&b| func.block(b).insts.len()).sum();
    if inner_insts > MAX_SMALL_NEST_INNER_INSTS
        || outer_insts > MAX_SMALL_NEST_OUTER_INSTS
        || (total_inner_evals as usize).saturating_mul(inner_insts) > MAX_SMALL_NEST_TOTAL_INSTS
    {
        return None;
    }
    Some(trip_outer)
}

fn unroll_spawned_inner_loops(
    func: &mut IrFunction,
    blocks_before_outer: u32,
    max_rounds: usize,
    callee_summaries: &HashMap<CalleeId, CalleeEscapeSummary>,
) {
    for _ in 0..max_rounds {
        let idom = compute_idom(func);
        let mut cur_loops = find_natural_loops(func, &idom);
        cur_loops.sort_by_key(|lp| lp.blocks.len());
        let mut unrolled_one = false;
        for lp in &cur_loops {
            if lp.header.0 < blocks_before_outer {
                continue;
            }
            let has_child =
                cur_loops.iter().any(|c| c.header != lp.header && lp.blocks.contains(&c.header));
            if has_child {
                continue;
            }
            if try_unroll_loop_with_caps(
                func,
                lp,
                (MAX_SMALL_NEST_INNER_INSTS, MAX_SMALL_NEST_TOTAL_INSTS),
            ) {
                unrolled_one = true;
                break;
            }
        }
        if !unrolled_one {
            break;
        }
        crate::jit::opt::cfg::run_cfg_opt(func);
        crate::jit::opt::cse::run_cse_with_callees(func, callee_summaries);
        crate::jit::opt::cfg::run_cfg_opt(func);
    }
}

/// Unrolls 2-level small constant and triangular loop nests (`trip_outer <= 8`,
/// `sum(trip_inner) <= 16`) by unrolling `L_outer`, folding derived bounds (`i + c`), and
/// unrolling every spawned `L_inner` copy (including `0`-trip tails).
pub fn run_small_nest_unroll(
    func: &mut IrFunction,
    callee_summaries: &HashMap<CalleeId, CalleeEscapeSummary>,
) -> bool {
    if func.blocks().len() < 3 {
        return false;
    }
    let mut any_changed = false;
    for _ in 0..4 {
        let idom = compute_idom(func);
        let mut loops = find_natural_loops(func, &idom);
        loops.sort_by_key(|lp| lp.blocks.len());
        let mut matched: Option<(NaturalLoop, u64)> = None;
        for lp in &loops {
            if let Some(trip_outer) = match_small_nest_candidate(func, &loops, lp) {
                matched = Some((lp.clone(), trip_outer));
                break;
            }
        }
        let Some((outer_lp, trip_outer)) = matched else {
            break;
        };
        let blocks_before = func.blocks().len() as u32;
        if !try_unroll_loop_with_caps(
            func,
            &outer_lp,
            (MAX_SMALL_NEST_OUTER_INSTS, MAX_SMALL_NEST_TOTAL_INSTS),
        ) {
            break;
        }
        any_changed = true;
        crate::jit::opt::cfg::run_cfg_opt(func);
        crate::jit::opt::cse::run_cse_with_callees(func, callee_summaries);
        crate::jit::opt::cfg::run_cfg_opt(func);
        unroll_spawned_inner_loops(
            func,
            blocks_before,
            (trip_outer as usize) + 2,
            callee_summaries,
        );
    }
    any_changed
}

#[cfg(test)]
mod tests {
    use crate::differential::{run_interpreter, with_native_tier, NativeTier};
    use crate::jit::ir::OpCode;
    use crate::jit::ir_lower::lower_script_i32;
    use crate::jit::opt::loops::{compute_idom, find_natural_loops};
    use crate::value::{NormValue, RunResult};

    #[test]
    fn nbody_triangular_nest_unrolls_and_promotes_all_arrays_to_ssa_f64_across_500_steps() {
        const NBODY_SRC: &str = include_str!("../../../../../benches/js_suite/03_nbody.js");

        // 1. Verify bit-identical IEEE-754 parity against Boa interpreter.
        let interp = match run_interpreter(NBODY_SRC) {
            RunResult::Value(NormValue::Number(n)) => n,
            other => panic!("expected Boa Number on 03_nbody.js, got {other:?}"),
        };
        let jit = with_native_tier(NBODY_SRC, NativeTier::Tier2Cranelift, |call| call())
            .expect("03_nbody.js must compile on Tier-2")
            .expect("03_nbody.js must not bail on Tier-2");
        let NormValue::Number(got) = jit else {
            panic!("expected Tier-2 Number on 03_nbody.js, got {jit:?}");
        };
        assert_eq!(
            got.to_bits(),
            interp.to_bits(),
            "03_nbody.js bit-exact mismatch: jit={got} ({:#018x}) vs boa={interp} ({:#018x})",
            got.to_bits(),
            interp.to_bits()
        );

        // 2. Verify IR invariants: `step = 0..500` remains a genuine runtime loop (1 natural loop),
        //    and ZERO heap/array loads or stores remain inside the `step` loop body!
        let mut lowered = lower_script_i32(NBODY_SRC).expect("lower 03_nbody.js");
        crate::jit::opt::optimize_function(&mut lowered.func);

        let idom = compute_idom(&lowered.func);
        let loops = find_natural_loops(&lowered.func, &idom);
        assert_eq!(
            loops.len(),
            1,
            "the 500-iteration `step` outer runtime loop must remain intact while inner i/j loops unroll"
        );
        let step_loop = &loops[0];
        let mem_ops_in_step_loop: usize = step_loop
            .blocks
            .iter()
            .flat_map(|&b_id| lowered.func.block(b_id).insts().iter())
            .filter(|&&iv| {
                lowered.func.node(iv).is_some_and(|n| {
                    matches!(
                        n.op,
                        OpCode::Alloc
                            | OpCode::Load
                            | OpCode::LoadRaw
                            | OpCode::Store
                            | OpCode::StoreRaw
                            | OpCode::GetField
                            | OpCode::SetField
                            | OpCode::ArrayLen
                    )
                })
            })
            .count();
        assert_eq!(
            mem_ops_in_step_loop, 0,
            "expected zero heap/array loads or stores inside 03_nbody.js `step` loop after triangular nest unrolling + SRA + LICM"
        );
    }
}
