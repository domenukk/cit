#[cfg(any(test, feature = "smt"))]
use super::*;

/// Submits a budget-deferred overflow obligation for asynchronous discharge and
/// records its verdict in the shared [`proof_cache`].
///
/// REAL mechanism (C4 non-blocking contract, perf gate P4): the asynchronous proof
/// upgrade. Compilation/execution NEVER waits on a slow or timed-out proof — the
/// current compile stays on the CHECKED (guarded) path, and a discharged UNSAT is
/// recorded in the shared cache so it authorizes guard elision on the NEXT compiled
/// tier/entry for this exact obligation. Sat/Unknown keep the checked path
/// (fail-closed).
///
/// M7 Phase-1 (Option B, IMPLEMENTED): a late-landing UNSAT no longer waits for an
/// unrelated tier change to take effect. Recording it advances
/// [`ProofCache::generation`], and the tiering runtime republishes the SAME unit at its
/// SAME tier on its NEXT invocation (`republish_if_proof_advanced` in `jit::tiering`),
/// atomically swapping in the guard-elided code while any in-flight caller runs the old
/// unit to completion (entry-granular).
///
/// DEFERRED to M7 Phase-2 (Option C): patching a CURRENTLY-EXECUTING unit in place from
/// checked to unchecked code MID-LOOP (native→native OSR) requires mid-execution stack
/// transfer, which is out of scope for Phase-1. This is a principled, documented
/// deferral of a future capability, fully sound today: the next-invocation republish
/// above delivers the optimization to steady-state hot code without any mid-execution
/// patching.
#[cfg(feature = "smt")]
pub(super) fn submit_overflow_obligation_async(query: String) -> crate::smt::AsyncProof {
    use crate::smt::SmtResult;
    let key = ProofCache::key(&query);
    crate::smt::submit_async(query, PER_PROOF_TIMEOUT_MS, move |verdict| {
        let cv = match verdict {
            SmtResult::Unsat => CachedVerdict::ProvenUnsat,
            SmtResult::Sat => CachedVerdict::Sat,
            SmtResult::Unknown => CachedVerdict::Unknown,
        };
        // Record into the SHARED process-wide cache so the NEXT compiled tier/entry
        // for this exact obligation can act on it. Only ProvenUnsat authorizes
        // elision; Sat/Unknown keep the checked path (fail-closed).
        proof_cache().insert(key, cv);
    })
}

/// Submits a budget-deferred bounds obligation for asynchronous discharge (M4.4).
/// Same mechanism as [`submit_overflow_obligation_async`]; the verdict is recorded
/// in the shared cache so a later compile of the same function can elide the bounds
/// check without re-querying Z3.
#[cfg(feature = "smt")]
pub(super) fn submit_bounds_obligation_async(query: String) -> crate::smt::AsyncProof {
    use crate::smt::SmtResult;
    let key = ProofCache::key(&query);
    crate::smt::submit_async(query, PER_PROOF_TIMEOUT_MS, move |verdict| {
        let cv = match verdict {
            SmtResult::Unsat => CachedVerdict::ProvenUnsat,
            SmtResult::Sat => CachedVerdict::Sat,
            SmtResult::Unknown => CachedVerdict::Unknown,
        };
        proof_cache().insert(key, cv);
    })
}

/// Looks up (or computes, bounds, and caches) the verdict for `query`. Returns
/// `None` when the per-compile `budget` is exhausted (the caller defers the
/// obligation to the async upgrade rather than blocking on the solver). A
/// budget-forced skip is NOT cached, so a later compile with a fresh budget is free
/// to actually discharge it. `solver` is injected so tests can exercise the
/// cache/budget without libz3; production passes the timeout-bounded
/// [`crate::smt::check_smtlib2_with_timeout`].
#[cfg(feature = "smt")]
pub(super) fn cached_verdict(
    cache: &ProofCache,
    query: &str,
    budget: &mut ProofBudget,
    solver: impl Fn(&str) -> crate::smt::SmtResult,
) -> Option<CachedVerdict> {
    use crate::smt::SmtResult;
    let key = ProofCache::key(query);
    if let Some(v) = cache.get(&key) {
        return Some(v); // cache hit: no budget consumed
    }
    if budget.is_exhausted() {
        return None; // budget-deferred: caller upgrades async, guard retained now
    }
    let start = Instant::now();
    let result = solver(query);
    budget.charge(start.elapsed());
    let verdict = match result {
        SmtResult::Unsat => CachedVerdict::ProvenUnsat,
        SmtResult::Sat => CachedVerdict::Sat,
        SmtResult::Unknown => CachedVerdict::Unknown,
    };
    cache.insert(key, verdict);
    Some(verdict)
}

#[cfg(all(test, feature = "smt"))]
mod tests {
    use super::*;
    use crate::jit::ir_lower::lower_script_i32;

    #[test]
    fn constant_add_is_proven_and_guard_elided() {
        let mut lowered = lower_script_i32("1 + 2").expect("lowers");
        let cache = ProofCache::new();
        discharge_overflow_obligations(&mut lowered.func, &cache);
        assert!(
            lowered.func.is_overflow_proven(lowered.ret),
            "1 + 2 cannot overflow; its guard must be proven elidable"
        );
    }

    #[test]
    fn int_max_plus_one_is_not_proven_guard_retained() {
        let mut lowered = lower_script_i32("2147483647 + 1").expect("lowers");
        let cache = ProofCache::new();
        discharge_overflow_obligations(&mut lowered.func, &cache);
        assert!(
            !lowered.func.is_overflow_proven(lowered.ret),
            "2147483647 + 1 overflows i32; its guard must be RETAINED"
        );
    }

    #[test]
    fn discharge_populates_cache_and_second_run_hits_it() {
        let cache = ProofCache::new();
        let mut a = lower_script_i32("10 + 20").expect("lowers");
        discharge_overflow_obligations(&mut a.func, &cache);
        let after_first = cache.len();
        assert!(after_first >= 1, "a discharge must cache its verdict");

        // A byte-identical obligation must be served from the cache (no growth).
        let mut b = lower_script_i32("10 + 20").expect("lowers");
        discharge_overflow_obligations(&mut b.func, &cache);
        assert_eq!(
            cache.len(),
            after_first,
            "an identical obligation must hit the cache, not add an entry"
        );
        assert!(b.func.is_overflow_proven(b.ret));
    }

    #[test]
    fn cached_unsat_verdict_short_circuits_solver() {
        let cache = ProofCache::new();
        let query = "(set-logic QF_BV)(check-sat)";
        let mut budget = ProofBudget::new();
        // First: an injected solver returns Unsat and the verdict is cached.
        let v1 = cached_verdict(&cache, query, &mut budget, |_| crate::smt::SmtResult::Unsat);
        assert_eq!(v1, Some(CachedVerdict::ProvenUnsat));
        // Second: an injected solver that would PANIC if called proves the cache
        // short-circuits (and consumes no budget on a hit).
        let v2 = cached_verdict(&cache, query, &mut budget, |_| {
            panic!("solver must not be called on a cache hit")
        });
        assert_eq!(v2, Some(CachedVerdict::ProvenUnsat));
    }

    // GAP 1: an exhausted per-compile budget must WITHHOLD the proof (guard retained,
    // fail-closed) and DEFER the obligation for async upgrade instead of blocking the
    // solver. The program's checked path is unaffected and still computes correctly.
    #[test]
    fn budget_exhaustion_withholds_proof_and_defers_fail_closed() {
        let cache = ProofCache::new();
        let mut lowered = lower_script_i32("1 + 2").expect("lowers");
        // A fully-exhausted budget: no obligation may reach the solver this compile.
        let mut budget =
            ProofBudget { obligations_remaining: 0, solver_time_remaining: Duration::ZERO };
        let deferred =
            discharge_overflow_obligations_with_budget(&mut lowered.func, &cache, &mut budget);
        assert!(
            !lowered.func.is_overflow_proven(lowered.ret),
            "an over-budget obligation must NOT be proven (checked path retained, fail-closed)"
        );
        assert!(
            !deferred.is_empty(),
            "an over-budget obligation must be deferred for async upgrade, not silently dropped"
        );
        assert_eq!(
            cache.len(),
            0,
            "budget exhaustion must not have invoked the solver (nothing cached)"
        );
    }

    // GAP 2: the async upgrade is a REAL, load-bearing mechanism — a deferred, provable
    // obligation dispatched off the compile path lands a ProvenUnsat verdict in the
    // shared cache so the NEXT compiled tier/entry can elide the guard.
    #[test]
    fn async_upgrade_records_provable_verdict_in_shared_cache() {
        // A provably no-overflow obligation for a tiny constant add (1 + 2).
        let query = build_obligation(OpCode::AddI32Ovf, (1, 1), (2, 2)).expect("obligation builds");
        let key = ProofCache::key(&query);
        // Dispatch async and (test-only) join to synchronize on the delivered verdict.
        let verdict = submit_overflow_obligation_async(query).join();
        if !crate::smt::is_z3_available() {
            assert_eq!(verdict, crate::smt::SmtResult::Unknown);
            assert_eq!(proof_cache().get(&key), Some(CachedVerdict::Unknown));
            return;
        }
        assert_eq!(
            verdict,
            crate::smt::SmtResult::Unsat,
            "1 + 2 cannot overflow => the async proof must discharge UNSAT"
        );
        assert_eq!(
            proof_cache().get(&key),
            Some(CachedVerdict::ProvenUnsat),
            "the async upgrade must record ProvenUnsat in the shared cache for the next tier"
        );
    }

    // --- M4.4 bounds obligation tests ---

    /// A constant-index read into a known-length array: `[10, 20, 30][1]` — the
    /// index is 1 and the length is 3, so `0 <= 1 < 3` is trivially true.
    /// The verifier must prove this and mark the Load's bounds check elidable.
    #[test]
    fn constant_index_bounds_proven_and_check_elided() {
        let mut lowered = lower_script_i32("[10, 20, 30][1]").expect("lowers");
        let cache = ProofCache::new();
        // First discharge overflow (some ops may be provable), then bounds.
        discharge_overflow_obligations(&mut lowered.func, &cache);
        discharge_bounds_obligations(&mut lowered.func, &cache);
        // The completion value is the Load; find it.
        let ret = lowered.ret;
        let node = lowered.func.node(ret);
        assert_eq!(node.map(|n| n.op), Some(OpCode::Load), "the completion must be a Load");
        assert!(
            lowered.func.is_bounds_proven(ret),
            "[10, 20, 30][1]: index 1 < len 3 is trivially provable; \
             its bounds check must be proven elidable"
        );
    }

    /// An OOB constant-index read: `[10, 20, 30][100]` — index 100 >= length 3.
    /// The verifier must NOT prove this (it IS satisfiable), so the bounds check
    /// is retained (fail-closed).
    #[test]
    fn oob_constant_index_bounds_not_proven_check_retained() {
        let mut lowered = lower_script_i32("[10, 20, 30][100]").expect("lowers");
        let cache = ProofCache::new();
        discharge_overflow_obligations(&mut lowered.func, &cache);
        discharge_bounds_obligations(&mut lowered.func, &cache);
        let ret = lowered.ret;
        assert!(
            !lowered.func.is_bounds_proven(ret),
            "[10, 20, 30][100]: index 100 >= len 3; bounds check must be RETAINED"
        );
    }

    /// An empty array read: `[][0]` — length is 0, so every index is OOB.
    /// The bounds check must be retained.
    #[test]
    fn empty_array_bounds_not_proven() {
        let mut lowered = lower_script_i32("[][0]").expect("lowers");
        let cache = ProofCache::new();
        discharge_overflow_obligations(&mut lowered.func, &cache);
        discharge_bounds_obligations(&mut lowered.func, &cache);
        let ret = lowered.ret;
        assert!(
            !lowered.func.is_bounds_proven(ret),
            "[][0]: len is 0, so every read is OOB; bounds check must be RETAINED"
        );
    }

    #[test]
    fn masked_index_bounds_proven_and_check_elided() {
        let mut lowered =
            lower_script_i32("let arr = [1, 2, 3, 4]; let i = 10; arr[i & 3]").expect("lowers");
        let cache = ProofCache::new();
        discharge_overflow_obligations(&mut lowered.func, &cache);
        discharge_bounds_obligations(&mut lowered.func, &cache);
        let ret = lowered.ret;
        assert!(
            lowered.func.is_bounds_proven(ret),
            "index i & 3 is guaranteed in range [0, 3] for len 4; bounds check must be proven elidable"
        );
    }

    #[test]
    fn shifted_index_bounds_proven_and_check_elided() {
        let mut lowered = lower_script_i32("let arr = [1, 2, 3, 4]; let i = 12; arr[(i & 7) >> 1]")
            .expect("lowers");
        let cache = ProofCache::new();
        discharge_overflow_obligations(&mut lowered.func, &cache);
        discharge_bounds_obligations(&mut lowered.func, &cache);
        let ret = lowered.ret;
        assert!(
            lowered.func.is_bounds_proven(ret),
            "index (i & 7) >> 1 is guaranteed in range [0, 3] for len 4; bounds check must be proven elidable"
        );
    }

    #[test]
    fn dynamic_and_index_bounds_proven_and_check_elided() {
        let mut lowered = lower_script_i32(
            "let arr = [1, 2, 3, 4, 5, 6, 7, 8]; let a = 12; let b = 7; arr[(a & 7) & (b & 7)]",
        )
        .expect("lowers");
        let cache = ProofCache::new();
        discharge_overflow_obligations(&mut lowered.func, &cache);
        discharge_bounds_obligations(&mut lowered.func, &cache);
        let ret = lowered.ret;
        assert!(
            lowered.func.is_bounds_proven(ret),
            "dynamic non-negative (a & 7) & (b & 7) is guaranteed in range [0, 7] for len 8; bounds check must be proven elidable"
        );
    }

    /// Bounds discharge populates the cache: a second identical obligation hits it.
    #[test]
    fn bounds_discharge_populates_cache() {
        let cache = ProofCache::new();
        let mut a = lower_script_i32("[10, 20, 30][1]").expect("lowers");
        discharge_overflow_obligations(&mut a.func, &cache);
        discharge_bounds_obligations(&mut a.func, &cache);
        let after_first = cache.len();
        assert!(after_first >= 1, "bounds discharge must cache its verdict");

        let mut b = lower_script_i32("[10, 20, 30][1]").expect("lowers");
        discharge_overflow_obligations(&mut b.func, &cache);
        discharge_bounds_obligations(&mut b.func, &cache);
        assert!(
            b.func.is_bounds_proven(b.ret),
            "a cache-hit discharge must still mark the bounds check proven"
        );
    }

    /// Budget exhaustion for bounds: the proof is withheld and the obligation is
    /// deferred, just like for overflow.
    #[test]
    fn bounds_budget_exhaustion_withholds_proof() {
        let cache = ProofCache::new();
        let mut lowered = lower_script_i32("[10, 20, 30][1]").expect("lowers");
        discharge_overflow_obligations(&mut lowered.func, &cache);
        let mut budget =
            ProofBudget { obligations_remaining: 0, solver_time_remaining: Duration::ZERO };
        let deferred =
            discharge_bounds_obligations_with_budget(&mut lowered.func, &cache, &mut budget);
        assert!(
            !lowered.func.is_bounds_proven(lowered.ret),
            "an over-budget bounds obligation must NOT be proven (fail-closed)"
        );
        assert!(
            !deferred.is_empty(),
            "an over-budget bounds obligation must be deferred for async upgrade"
        );
    }

    #[test]
    fn do_while_backedge_cond_never_refines_first_iteration_bounds() {
        use crate::differential::run_both;
        use crate::jit::ir::OpCode;

        // `idx` is defined in the entry block (`50`, not a loop-header block param) while
        // the `do-while` backedge tests `idx < 3` and branches back to the loop header.
        // Because the latch is dominated by the loop header (a backedge, not a forward
        // entry), `idx < 3` does NOT hold on iteration 0 and must NEVER mark `a[idx]`
        // bounds-proven.
        let js = r#"
            var a = [10, 20, 30];
            var seed = 1;
            var idx = seed * 50;
            var trips = 0;
            var s = 0;
            do {
                s = s + a[idx];
                trips = trips + 1;
            } while (trips < 2 && idx < 3);
            s;
        "#;
        let mut lowered = lower_script_i32(js).expect("do-while script lowers");
        crate::jit::opt::optimize_function(&mut lowered.func);
        let cache = ProofCache::new();
        discharge_overflow_obligations(&mut lowered.func, &cache);
        discharge_bounds_obligations(&mut lowered.func, &cache);

        let mut saw_load = false;
        for blk in lowered.func.blocks() {
            for &iv in blk.insts() {
                if lowered.func.node(iv).is_some_and(|n| n.op == OpCode::Load) {
                    saw_load = true;
                    assert!(
                        !lowered.func.is_bounds_proven(iv),
                        "do-while backedge condition must NEVER mark iteration-0 OOB Load bounds-proven"
                    );
                }
            }
        }
        assert!(saw_load, "optimized IR must retain the loop-header Load");

        let out = run_both(js);
        assert!(
            out.equivalent,
            "do-while OOB first iteration must match interpreter (deopt={}): interp={:?} jit={:?}",
            out.deopted, out.interp, out.jit
        );
    }
}

/// Pure-Rust interval verifier guarantees for the SMT-disabled build (e.g.
/// `--no-default-features`): the 20-pass convergent interval solver runs
/// unconditionally without Z3, proving safe overflow/bounds obligations (including
/// simple loops), while keeping unproven/overflowing/OOB ops fail-closed and leaving
/// the SMT proof cache untouched.
#[cfg(all(test, not(feature = "smt")))]
mod no_smt_interval_tests {
    use super::*;
    use crate::differential::{run_interpreter, run_jit};
    use crate::jit::ir::ops::OPS_SEMANTICS_VERSION;
    use crate::jit::ir::{IrType, OpCode, PushableOp, Terminator, ValueId};
    use crate::jit::ir_lower::lower_script_i32;
    use crate::value::{NormValue, RunResult};

    fn single_overflow_op(op: OpCode, a: i32, b: i32) -> (IrFunction, ValueId) {
        let mut f = IrFunction::new();
        let blk = f.entry();
        let ca = f.push_const_i32(blk, a);
        let cb = f.push_const_i32(blk, b);
        let r = f.push_inst(
            blk,
            PushableOp::from_opcode(op).expect("test helper op must be pushable"),
            vec![ca, cb],
            IrType::I32,
        );
        f.set_terminator(blk, Terminator::Return { value: Some(r) });
        (f, r)
    }

    #[test]
    fn no_smt_interval_verifier_proves_safe_overflow_and_retains_unsafe_guards() {
        for op in [OpCode::AddI32Ovf, OpCode::SubI32Ovf, OpCode::MulI32Ovf] {
            let (mut safe_f, safe_r) = single_overflow_op(op, 2, 3);
            discharge_overflow_obligations(&mut safe_f, proof_cache());
            assert!(
                safe_f.is_overflow_proven(safe_r),
                "pure-Rust interval solver must prove safe {op:?} without smt"
            );
        }

        let (mut ovf_f, ovf_r) = single_overflow_op(OpCode::AddI32Ovf, i32::MAX, 1);
        discharge_overflow_obligations(&mut ovf_f, proof_cache());
        assert!(
            !ovf_f.is_overflow_proven(ovf_r),
            "overflowing i32::MAX + 1 must remain guarded without smt"
        );
    }

    #[test]
    fn no_smt_interval_verifier_proves_loop_bounds_and_overflow_without_cache() {
        let cache = ProofCache::new();
        let js = r#"
            var a = [10, 20, 30, 40];
            var s = 0;
            for (var i = 0; i < 4; i = i + 1) {
                s = s + a[i];
            }
            s
        "#;
        let mut lowered = lower_script_i32(js).expect("loop lowers");
        crate::jit::opt::optimize_function(&mut lowered.func);
        discharge_all_obligations(&mut lowered.func, &cache);
        assert!(cache.is_empty(), "no-smt discharge must leave ProofCache untouched");

        let mut proven_load = false;
        let mut proven_ovf = false;
        for blk in lowered.func.blocks() {
            for &iv in blk.insts() {
                if let Some(n) = lowered.func.node(iv) {
                    if n.op == OpCode::Load && lowered.func.is_bounds_proven(iv) {
                        proven_load = true;
                    }
                    if matches!(n.op, OpCode::AddI32Ovf | OpCode::SubI32Ovf | OpCode::MulI32Ovf)
                        && lowered.func.is_overflow_proven(iv)
                    {
                        proven_ovf = true;
                    }
                }
            }
        }
        assert!(proven_load, "no-smt interval verifier must prove loop Load bounds");
        assert!(proven_ovf, "no-smt interval verifier must prove loop AddI32Ovf");

        let mut oob = lower_script_i32("[10, 20, 30][100]").expect("lowers");
        discharge_bounds_obligations(&mut oob.func, &cache);
        assert!(!oob.func.is_bounds_proven(oob.ret), "OOB load must remain guarded without smt");
    }

    #[test]
    fn no_smt_overflow_prone_program_matches_interpreter() {
        let src = "2147483647 + 1";
        let jit = run_jit(src).0;
        let interp = run_interpreter(src);
        assert!(
            jit.equiv(&interp),
            "no-smt checked path must match the interpreter: jit={jit:?} interp={interp:?}"
        );
        match jit {
            RunResult::Value(NormValue::Number(n)) => assert_eq!(
                n.to_bits(),
                2_147_483_648.0_f64.to_bits(),
                "overflow must widen to the exact JS number, not wrap"
            ),
            other => panic!("expected a numeric value, got {other:?}"),
        }
    }

    #[test]
    fn no_smt_proof_key_binds_ops_semantics_version_and_query() {
        assert_ne!(
            OPS_SEMANTICS_VERSION, 0,
            "the ops-semantics digest must be a real value bound into proof keys"
        );
        assert_eq!(ProofCache::key("(assert false)"), ProofCache::key("(assert false)"));
        assert_ne!(ProofCache::key("(assert false)"), ProofCache::key("(assert true)"));
    }
}
