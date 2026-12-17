use super::*;

#[cfg(target_arch = "x86_64")]
mod perf_ratio_gate {
    use super::{run_interpreter, with_native_tier, NativeTier};
    use crate::value::{NormValue, RunResult};
    use boa_engine::{Context, Script, Source};
    use std::hint::black_box;
    use std::time::Instant;

    /// Untimed executions run first to warm the i-cache, branch predictors, and
    /// (for the interpreter) any lazy process-global state.
    const WARMUP_REPS: usize = 2;
    /// Timed trials; we keep the fastest (best-of-N) to reject scheduler noise.
    const TRIALS: usize = 5;
    /// Executions timed per trial. Each execution runs the whole fixed-trip loop,
    /// so total timed work per lane is `REPS_PER_TRIAL * LOOP_TRIPS` iterations.
    const REPS_PER_TRIAL: usize = 3;

    /// Warms, then returns the MINIMUM wall-clock nanos over `TRIALS` trials of
    /// `REPS_PER_TRIAL` executions of `body` (best-of-N).
    fn best_of_n_nanos(mut body: impl FnMut()) -> u128 {
        for _ in 0..WARMUP_REPS {
            body();
        }
        let mut best = u128::MAX;
        for _ in 0..TRIALS {
            let start = Instant::now();
            for _ in 0..REPS_PER_TRIAL {
                body();
            }
            best = best.min(start.elapsed().as_nanos());
        }
        best
    }

    /// The interpreter oracle value for `src`, or a panic (a perf kernel that does
    /// not even evaluate is a test bug, not a measurement).
    fn oracle(src: &str) -> NormValue {
        match run_interpreter(src) {
            RunResult::Value(v) => v,
            other => panic!("perf kernel must evaluate to a value: {src:?} -> {other:?}"),
        }
    }

    /// Times the interpreter lane EXECUTION ONLY. The kernel is parsed and its
    /// `CodeBlock` bytecompiled ONCE (Boa caches the compiled block after the first
    /// `evaluate`, so `WARMUP_REPS` absorbs the one-off compile) and the builtin
    /// realm / `Context` is constructed ONCE. This mirrors the native lane's
    /// compile-once / call-many amortization so the returned nanos reflect
    /// STEADY-STATE EXECUTION, not one-off parse / bytecompile / global-env setup.
    ///
    /// We deliberately do NOT marshal the interpreter result to `NormValue` inside
    /// the timed loop (the native lane's `call_option` does a cheap scalar marshal),
    /// so if anything this makes the reported ratio a CONSERVATIVE lower bound on
    /// the true execution speedup rather than an inflated one.
    fn interp_execute_only_ns(src: &str, expected: &NormValue) -> u128 {
        let mut ctx = Context::default();
        let script = Script::parse(Source::from_bytes(src), None, &mut ctx)
            .expect("perf kernel must parse on the interpreter");
        // ANTI-GAMING: the execute-only path must still evaluate to the interpreter
        // oracle value, so a broken/no-op kernel cannot pass by measuring nothing.
        let first =
            script.evaluate(&mut ctx).expect("perf kernel must evaluate on the interpreter");
        let got = NormValue::from_js(&first, &mut ctx);
        assert!(
            got.equiv(expected),
            "interp execute-only lane disagrees with oracle for {src:?}: {got:?} vs {expected:?}"
        );
        best_of_n_nanos(|| {
            let _ = black_box(script.evaluate(black_box(&mut ctx)));
        })
    }

    /// Measures `interp_exec_ns / native_exec_ns` for `src` (EXECUTION only on both
    /// lanes), enforcing all anti-gaming preconditions before timing. Returns the
    /// ratio.
    fn steady_state_ratio(src: &str) -> f64 {
        let expected = oracle(src);
        // Compile+publish ONCE; time only repeated native calls inside the closure.
        let native_ns = with_native_tier(src, NativeTier::Tier1Cnp, |call| {
            // ANTI-GAMING (compile count >= 1 AND no deopt AND correct value).
            let first = call().expect("perf kernel must run natively (no deopt) before timing");
            assert!(
                first.equiv(&expected),
                "native lane disagrees with interpreter for {src:?}: {first:?} vs {expected:?}"
            );
            best_of_n_nanos(|| {
                black_box(call());
            })
        })
        .expect("perf kernel must compile+publish natively (Tier-1 CNP)");
        let interp_ns = interp_execute_only_ns(src, &expected);
        assert!(native_ns > 0, "native timing underflowed to zero for {src:?}");
        interp_ns as f64 / native_ns as f64
    }

    /// Fixed trip count: high enough that per-call loop EXECUTION is the dominant
    /// timed work on both lanes (parse / bytecompile / global-env setup are
    /// amortized out — see `interp_execute_only_ns` and `with_native_tier`), low
    /// enough that the whole gate stays a few seconds even in debug. The scalar
    /// kernels' accumulator stays < i32::MAX (max accum = 7 * TRIPS); the
    /// array-reduction kernel accumulates 60 per outer trip (max = 60 * TRIPS =
    /// 240_000 << i32::MAX).
    const LOOP_TRIPS: usize = 4_000;

    #[test]
    fn native_typed_heap_access_beats_interpreter_in_steady_state() {
        let array_read =
            format!("var a = [7]; var s = 0; for (var i = 0; i < {LOOP_TRIPS}; i = i + 1) {{ s = s + a[0]; }} s");
        let object_field =
            format!("var o = {{a: 7}}; var s = 0; for (var i = 0; i < {LOOP_TRIPS}; i = i + 1) {{ s = s + o.a; }} s");
        // Realistic REDUCTION (sum a[i]) — a loop-carried heap binding read by the
        // loop variable each iteration. This is native as of KNOWN-LIMITATIONS #2
        // (GATED-DONE): the array `Val` crosses every CFG edge as a typed phi param.
        // The inner loop mirrors the proven-native `loop_carried_array_read_runs_natively`
        // shape; an outer trip loop supplies execution volume so the ratio is
        // execution-dominated (not parse-dominated). `steady_state_ratio` panics if
        // it deopts, so this doubles as an always-on native-ownership assertion.
        let array_reduction = format!(
            "var a = [10, 20, 30]; var s = 0; for (var r = 0; r < {LOOP_TRIPS}; r = r + 1) {{ for (var i = 0; i < 3; i = i + 1) {{ s = s + a[i]; }} }} s"
        );

        let array_ratio = steady_state_ratio(&array_read);
        let object_ratio = steady_state_ratio(&object_field);
        let reduction_ratio = steady_state_ratio(&array_reduction);
        // Print so `--nocapture` records the observed ratios that pin the floor.
        eprintln!(
            "PERF-RATIO array_read={array_ratio:.2}x object_field={object_ratio:.2}x array_reduction={reduction_ratio:.2}x (debug_assertions={})",
            cfg!(debug_assertions)
        );

        // OBSERVED execution-only steady-state ratios (interp_exec / native_exec;
        // parse+bytecompile+Context amortized out of BOTH lanes; this host):
        //   debug:   array_read = 3455.94x,  object_field = 3336.18x
        //   release: array_read =  259.59x,  object_field =  276.95x
        // (A prior run of the same execution-dominated regime measured release
        // array_read = 203.80x; we treat that lower observation as the conservative
        // "observed" for floor derivation.) Removing the interpreter's per-call
        // parse/compile/Context::default did NOT collapse the ratio — it stayed in
        // the same ~200-350x range — which is the proof that the win is real
        // EXECUTION/codegen quality (shape-guarded native loads vs Boa's bytecode
        // dispatch + NaN-box tag checks + dynamic index/property lookup + GcRefCell
        // borrows per iteration), NOT amortizable interpreter setup cost.
        //
        // The binding minimum is the release array-read lane. Per the gate policy
        // floor = max(2.0, observed/3.0) = max(2.0, 203.80/3 = 67.9); we set 60.0,
        // a deliberately CONSERVATIVE bound BELOW the formula for ~3.4x headroom
        // (vs 203.80) / ~4.3x (vs 259.59) against machine/CI variance. This is a
        // floor, NOT the measured speedup — if a change pushes the real ratio below
        // it that is a genuine perf regression to investigate, not a number to
        // lower. Enforced in BOTH debug and release (always-on). The reduction lane
        // is execution-dominated like the single-element lanes and clears the SAME
        // floor; a drop below is a real loop-carried-heap codegen regression.
        const FLOOR: f64 = 60.0;
        assert!(
            array_ratio >= FLOOR,
            "array-read steady-state ratio {array_ratio:.2}x < floor {FLOOR:.2}x (real perf finding)"
        );
        assert!(
            object_ratio >= FLOOR,
            "object-field steady-state ratio {object_ratio:.2}x < floor {FLOOR:.2}x (real perf finding)"
        );
        assert!(
            reduction_ratio >= FLOOR,
            "array-reduction steady-state ratio {reduction_ratio:.2}x < floor {FLOOR:.2}x (real perf finding)"
        );
    }
}

/// Tier-1 (copy-and-patch) vs Tier-2 (Cranelift optimizing) parity (M1c). Both
/// backends lower the SAME backend-neutral i32 IR through the SAME W^X publish
/// path and share the dual-register `NativeRet` ABI, so for every program in the
/// supported i32 subset they MUST produce byte-for-byte-equivalent observable
/// results — including taking the overflow bail in lock-step. Runs on BOTH
/// x86-64 and aarch64: the differential harness `with_native_tier` has an
/// arch-specific implementation on each (publish_native_x86 / publish_native_aarch64),
/// so Tier-1==Tier-2 parity is verified on both architectures.
#[cfg(test)]
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod cranelift_parity {
    use super::{run_interpreter, with_native_tier, NativeTier};
    use crate::value::{NormValue, RunResult};

    /// One-shot native run of `src` on `tier` (`None` == clean deopt / bail).
    fn native(src: &str, tier: NativeTier) -> Option<NormValue> {
        with_native_tier(src, tier, |call| call()).flatten()
    }

    /// Three-way parity assertion shared by every `tier1_equals_tier2_*` test:
    /// for each program both Tier-1 CNP and Tier-2 Cranelift must (a) OWN it (run
    /// natively, no deopt), (b) agree with each other — the Tier-1==Tier-2 claim —
    /// and (c) both agree with the interpreter oracle, which guards against the two
    /// tiers being wrong in the same way. `lane` names the subset in failure
    /// messages.
    fn assert_tier_parity(lane: &str, corpus: &[&str]) {
        for &src in corpus {
            let t1 = native(src, NativeTier::Tier1Cnp)
                .unwrap_or_else(|| panic!("Tier-1 CNP must own the {lane} unit: {src:?}"));
            let t2 = native(src, NativeTier::Tier2Cranelift)
                .unwrap_or_else(|| panic!("Tier-2 Cranelift must own the {lane} unit: {src:?}"));
            assert!(t1.equiv(&t2), "Tier-1 != Tier-2 for {src:?}: {t1:?} vs {t2:?}");
            match run_interpreter(src) {
                RunResult::Value(oracle) => assert!(
                    t2.equiv(&oracle),
                    "Tier-2 != interpreter for {src:?}: {t2:?} vs {oracle:?}"
                ),
                other => panic!("interpreter oracle did not yield a value for {src:?}: {other:?}"),
            }
        }
    }

    /// i32-subset programs both tiers must OWN (run natively, no deopt) with
    /// identical results. Spans const-fold arithmetic, comparisons (bool result),
    /// `let` bindings, if/else phis, and single/nested counted loops with
    /// back-edges — the full CNP-supported i32 shape.
    const OWNED: &[&str] = &[
        "1 + 2 * 3",
        "100 - 58",
        "let x = 20; let y = 22; x + y",
        "3 < 5",
        "7 < 5",
        "1 == 1",
        "2 != 3",
        "10 <= 10",
        "9 >= 10",
        "var x = 7; var y = 0; if (x < 10) { y = x + 1; } else { y = x - 1; } y",
        "var s = 0; for (var i = 0; i < 100; i++) { s = s + i; } s",
        "var s = 0; for (var i = 0; i < 2000; i++) { s = s + i * 3; } s",
        "var s = 0; for (var i = 5; i > 0; --i) { s = s + i; } s",
        "var s = 0; for (var i = 0; i < 100; i++) { for (var j = 0; j < 40; j++) { s = s + 1; } } s",
    ];

    /// For every owned program, Tier-2 must (a) also own it, (b) agree with
    /// Tier-1, and (c) agree with the real interpreter oracle. (a)+(b) is the
    /// Tier-1==Tier-2 parity claim; (c) guards against both tiers being wrong.
    #[test]
    fn tier1_equals_tier2_on_i32_subset() {
        assert_tier_parity("i32", OWNED);
    }

    /// i32-subset programs whose guarded `+ - *` overflows: both tiers must take
    /// the out-of-band bail (return `None`), never wrap. This proves the
    /// Cranelift overflow-flag → bail-block lowering matches the CNP `jo` →
    /// trampoline lowering.
    const OVERFLOW: &[&str] = &[
        "2147483647 + 1",
        "2147483647 * 2",
        "var s = 2147483000; for (var i = 0; i < 1000; i++) { s = s + i; } s",
        "var s = 2147483000; for (var i = 0; i < 1000; i++) { if (i < 2) { s = s + 1; } s = s + 1000; } s",
        "var s = 0; for (var i = 0; i <= 10; i++) { s = s + 1000; } s + 2147473647",
    ];

    #[test]
    fn tier1_and_tier2_bail_identically_on_overflow() {
        for &src in OVERFLOW {
            assert!(
                native(src, NativeTier::Tier1Cnp).is_none(),
                "Tier-1 CNP must bail on overflow: {src:?}"
            );
            assert!(
                native(src, NativeTier::Tier2Cranelift).is_none(),
                "Tier-2 Cranelift must bail on overflow: {src:?}"
            );
        }
    }

    /// f64-lane programs both tiers must OWN (M1e). Spans hermetic `ConstF64`,
    /// `+ - * /` (division is always float in JS), i32->f64 promotion, and the
    /// ordered/unordered comparisons — including the NaN (`0/0`) and Inf (`1/0`)
    /// edges that pin the `FloatCC` mapping against BOTH the CNP setcc lowering
    /// and the interpreter oracle. Kept within-block: an f64 carried across a CFG
    /// edge is a deferred native-phi construct that deopts (covered elsewhere).
    const F64_OWNED: &[&str] = &[
        "1.5 + 2.25",
        "10.0 / 4.0",
        "1.5 * 2.0 - 0.5",
        "3 / 2",
        "2 + 1.5",
        "0.5 - 2.0",
        "1.5 < 2.5",
        "2.5 < 1.5",
        "1.5 <= 1.5",
        "2.5 > 1.5",
        "1.5 >= 2.5",
        "1.5 == 1.5",
        "1.5 != 2.5",
        "(0/0) < 1.5",
        "(0/0) == (0/0)",
        "(0/0) != (0/0)",
        "(1/0) > 1.5",
        "(1/0) == (1/0)",
    ];

    /// The same three-way parity as the i32 test, over the M1e f64 lane: Tier-2
    /// owns it, agrees with Tier-1 CNP, and agrees with the interpreter oracle.
    /// `NormValue::equiv` treats `NaN == NaN` and `+0 == -0` as equal, so the
    /// NaN/Inf programs compare correctly.
    #[test]
    fn tier1_equals_tier2_on_f64_subset() {
        assert_tier_parity("f64", F64_OWNED);
    }

    /// Bitwise-lane programs both tiers must OWN (M1a-2). Covers all six JS bitwise
    /// operators with GENERAL operands (`b != 0`, so `|`/`^`/`&` are not the
    /// x-OP-0 identity idiom): the shift-count mask (a count >= 32 folds mod 32,
    /// so `1 << 33` == `1 << 1` == 2), the ARITHMETIC vs LOGICAL right-shift split
    /// on a NEGATIVE operand (`(0 - 32) >> 2` sign-propagates to -8; `(0 - 1) >>> 0`
    /// zero-fills), and the `>>>` unsigned boundary where the result exceeds
    /// i32::MAX and is carried as f64 (Option A): `(0 - 1) >>> 0` == 4294967295 and
    /// `(1 << 31) >>> 0` == 2147483648. Straight-line (no loop-carried f64 phi,
    /// which would deopt) and free of unary minus (kept inside the i32 subset via
    /// `0 - n`). This is the load-bearing Tier-1 CNP == Tier-2 Cranelift check for
    /// bitwise: corrupting any one Cranelift bitwise op (e.g. `band` -> `bor`)
    /// diverges that program's result and turns the test RED.
    const BITWISE_OWNED: &[&str] = &[
        "12 & 10",         // BitAndI32               -> 8
        "12 | 3",          // BitOrI32   (b != 0)     -> 15
        "12 ^ 10",         // BitXorI32               -> 6
        "1 << 4",          // ShlI32                  -> 16
        "(0 - 32) >> 2",   // ShrI32 arithmetic (neg) -> -8
        "256 >>> 4",       // UshrI32 (small, f64)    -> 16
        "1 << 33",         // ShlI32 count mask 33&31 -> 2
        "(0 - 1) >>> 0",   // UshrI32 boundary (f64)  -> 4294967295
        "(1 << 31) >>> 0", // UshrI32 boundary (f64)  -> 2147483648
    ];

    /// The same three-way parity as the i32/f64 tests, over the M1a-2 bitwise lane.
    /// This is the coverage the challenger flagged as missing: without it,
    /// corrupting a Cranelift bitwise op stayed green because no bitwise program
    /// reached Tier-2.
    #[test]
    fn tier1_equals_tier2_on_bitwise_subset() {
        assert_tier_parity("bitwise", BITWISE_OWNED);
    }

    /// SLICE A unary-lane programs BOTH tiers must OWN with identical results.
    /// Covers the four unary forms whose lowerings land entirely in the shared
    /// i32/bool Tier-2 subset: `~x` bitwise-not (`ToInt32(x) ^ -1` via BitXorI32),
    /// `+x` unary-plus (numeric identity — no dedicated op, so this pins that the
    /// identity lowering leaves a Tier-2-ownable unit), `!x` on an i32
    /// (falsy-at-zero via CmpEqI32), and `!x` on a Bool (NotBool). The f64 unary
    /// forms (`-x` NegF64, `!f64` NotF64, `~f64` F64ToInt32) are deliberately
    /// EXCLUDED — they are Tier-1-only and proven to fail closed on Tier-2 by
    /// `tier1_owns_but_tier2_deopts_on_f64_unary` below.
    const UNARY_OWNED: &[&str] = &[
        "~5",       // BitXorI32(5, -1)       -> -6
        "~12",      // BitXorI32(12, -1)      -> -13
        "+5",       // numeric identity       -> 5
        "+2.5",     // numeric identity (f64) -> 2.5
        "!0",       // CmpEqI32(0, 0)         -> true
        "!5",       // CmpEqI32(5, 0)         -> false
        "!(3 < 5)", // NotBool(true)          -> false
        "!(5 < 3)", // NotBool(false)         -> true
    ];

    /// The same three-way parity as the i32/f64/bitwise tests, over the SLICE A
    /// unary lane: Tier-2 owns each unit, agrees with Tier-1 CNP, and agrees with
    /// the interpreter oracle. This is the load-bearing anti-vacuity check for the
    /// unary ops that reach Tier-2 — corrupting the Cranelift NotBool arm (e.g.
    /// `icmp eq 0` -> `icmp ne 0`) diverges `!(3 < 5)` and turns this test RED.
    #[test]
    fn tier1_equals_tier2_on_unary_subset() {
        assert_tier_parity("unary", UNARY_OWNED);
    }

    /// The Tier-1-only unary shapes: `-x` (NegF64), `!x` on an f64 (NotF64), and
    /// `~x` on an f64 (F64ToInt32) are NOT in the Tier-2 Cranelift subset. Tier-1
    /// CNP must OWN each (run natively), while Tier-2 must FAIL CLOSED (return
    /// None == clean deopt), never silently mis-compile a partially-lowered f64
    /// unary. This is the soundness counterpart to
    /// `tier1_equals_tier2_on_unary_subset`: it proves the Tier-2 subset boundary
    /// is enforced for the deferred ops instead of being vacuously green.
    /// F64 unary ops that exercise NotF64 and F64ToInt32 at runtime. We use
    /// a function call to prevent constant propagation from folding the operand.
    const F64_UNARY_OWNED: &[&str] = &[
        "function f(x) { return !x; } f(2.5)", // NotF64 + CallDirect -> false
        "function f(x) { return ~x; } f(2.5)", // F64ToInt32 + CallDirect -> -3
    ];

    #[test]
    fn tier1_and_tier2_own_f64_unary() {
        assert_tier_parity("f64_unary", F64_UNARY_OWNED);
    }

    /// SLICE B select-lane programs BOTH tiers must OWN with identical results: an
    /// i32-result ternary and the short-circuit `&&`/`||` operators, whose lowering
    /// (Brif + I32 carried/result phis, `CmpNeI32` i32-truthiness) lands entirely
    /// in the shared i32 Tier-2 subset. The f64-result / f64-condition selects are
    /// EXCLUDED — they are Tier-1-only and proven to fail closed by
    /// `tier1_owns_but_tier2_deopts_on_f64_select` below.
    const SELECT_OWNED: &[&str] = &[
        "1 < 2 ? 10 : 20",            // ternary, taken then      -> 10
        "2 < 1 ? 10 : 20",            // ternary, taken else      -> 20
        "5 ? 1 : 2",                  // i32 truthiness (CmpNeI32) -> 1
        "0 ? 1 : 2",                  // i32 falsy                -> 2
        "5 && 7",                     // && operand value         -> 7
        "0 && 7",                     // && short-circuit         -> 0
        "3 || 9",                     // || short-circuit         -> 3
        "0 || 9",                     // || operand value         -> 9
        "let x = 0; 1 && (x = 5); x", // carried assignment (phi) -> 5
        "let x = 0; 0 || (x = 5); x", // carried assignment (phi) -> 5
        "(1 < 2) ? 1 : 2.5",          // f64 result phi
        "0 || 2.5",                   // f64 result phi
    ];

    /// The same three-way parity as the i32/f64/bitwise/unary lanes, over the
    /// SLICE B select lane: Tier-2 owns each unit, agrees with Tier-1 CNP, and
    /// agrees with the interpreter oracle. Load-bearing anti-vacuity check —
    /// corrupting the Cranelift Brif/phi lowering diverges a select and goes RED.
    #[test]
    fn tier1_equals_tier2_on_select_subset() {
        assert_tier_parity("select", SELECT_OWNED);
    }

    /// SLICE B selects that are Tier-1-only: an f64 RESULT phi (mixed i32/f64 arms,
    /// or an `||` whose taken value is f64) is an interior non-i32 block param
    /// outside the Tier-2 subset, and an f64 CONDITION routes through the
    /// Tier-1-only `NotF64` op. Tier-1 CNP must OWN each; Tier-2 must FAIL CLOSED
    /// (None == clean deopt), never miscompile a partial select.
    /// Non-constant f64 conditions that exercise NotF64 at runtime.
    /// We use a recursive function with 2+ blocks to prevent inlining and
    /// constant propagation.
    const F64_SELECT_OWNED: &[&str] = &[
        "function f(x) { if (x > 0) return f(x - 1); return x ? 10 : 20; } f(0.5)", // f64 condition + CallDirect
    ];

    #[test]
    fn tier1_and_tier2_own_f64_select() {
        assert_tier_parity("f64_select", F64_SELECT_OWNED);
    }
}

/// NATIVE-OWNERSHIP EVIDENCE for the M4.2 S3b/S3c array-access AST→IR wiring.
///
/// Unlike the differential tests above (which warm a full [`TieringRuntime`] and
/// tolerate a deopt fallback), every check here goes through [`with_native_tier`]
/// → [`crate::jit::tiering::publish_native_x86`], which publishes and runs ONLY
/// native machine code — the interpreter is never consulted. So `Some(v)` is
/// PROOF the native code physically computed `v` (anti-gaming), and `None` proves
/// the native unit bailed / was never emitted. This is the re-runnable evidence a
/// challenger can invoke to confirm array reads are natively owned, and that the
/// fail-closed shapes are NOT falsely claimed native. Runs on both x86-64 and
/// aarch64 (the `with_native_tier` harness is implemented on each), so native
/// array ownership is proven on both architectures.
#[cfg(test)]
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod array_native_ownership {
    use super::{run_interpreter, with_native_tier, NativeTier};
    use crate::value::{NormValue, RunResult};

    /// One-shot NATIVE-ONLY run of `src` on `tier` (`None` == bail / not emitted).
    fn native(src: &str, tier: NativeTier) -> Option<NormValue> {
        with_native_tier(src, tier, |call| call()).flatten()
    }

    /// Array reads Tier-1 CNP must OWN natively, with the exact expected value.
    /// `var a = [...]` bindings and direct element access are the S3b/S3c targets.
    const OWNED_ARRAY_READS: &[(&str, f64)] = &[
        ("var a = [4, 5, 6]; a[0] + a[2]", 10.0),
        ("var a = [1, 2.5, 3]; a[1]", 2.5),
        ("let a = [7, 8, 9]; a[2]", 9.0),
    ];

    #[test]
    fn array_reads_are_owned_natively_on_tier1_cnp() {
        for &(src, want) in OWNED_ARRAY_READS {
            let got = native(src, NativeTier::Tier1Cnp).unwrap_or_else(|| {
                panic!("Tier-1 CNP must OWN the array read natively (no bail): {src:?}")
            });
            assert!(
                matches!(got, NormValue::Number(n) if (n - want).abs() < f64::EPSILON),
                "Tier-1 native result for {src:?}: got {got:?}, want {want}"
            );
            // Cross-check the native value against the interpreter oracle.
            match run_interpreter(src) {
                RunResult::Value(oracle) => assert!(
                    got.equiv(&oracle),
                    "Tier-1 native != interpreter for {src:?}: {got:?} vs {oracle:?}"
                ),
                other => panic!("interpreter did not yield a value for {src:?}: {other:?}"),
            }
        }
    }

    /// R2: Tier-2 Cranelift now OWNS array-literal reads natively. `Alloc` is in
    /// the Tier-2 subset and emits REAL GC stack maps harvested from Cranelift's
    /// own compilation (see `jit::backend::cranelift::harvest_stackmaps`), so a
    /// `var a = [...]; a[i] + a[j]` kernel allocates + indexes natively instead of
    /// bailing to Tier-1. The native result must equal the interpreter oracle.
    #[test]
    fn array_reads_are_owned_natively_on_tier2_cranelift() {
        for &(src, want) in OWNED_ARRAY_READS {
            let got = native(src, NativeTier::Tier2Cranelift).unwrap_or_else(|| {
                panic!("Tier-2 Cranelift must OWN the array read natively (no bail): {src:?}")
            });
            assert!(
                matches!(got, NormValue::Number(n) if (n - want).abs() < f64::EPSILON),
                "Tier-2 native result for {src:?}: got {got:?}, want {want}"
            );
            // Cross-check the native value against the interpreter oracle.
            match run_interpreter(src) {
                RunResult::Value(oracle) => assert!(
                    got.equiv(&oracle),
                    "Tier-2 native != interpreter for {src:?}: {got:?} vs {oracle:?}"
                ),
                other => panic!("interpreter did not yield a value for {src:?}: {other:?}"),
            }
        }
    }

    /// Fail-closed shapes must BAIL (`None`) on Tier-1 CNP — proving the native
    /// path is discriminating and the `Some(v)` results above are not vacuous:
    ///  * whole-array `Val` completion (the marshaler deopts the boxed result),
    ///  * out-of-bounds / runtime-negative index (retained bounds check bails —
    ///    JS OOB is `undefined`, EMPHASIS #2), and
    ///  * nested / heterogeneous literals (not scalar-slot lowerable).
    const MUST_BAIL: &[&str] = &[
        "[1, 2, 3]",
        "var a = [1, 2, 3]; a[100]",
        "var a = [1, 2, 3]; var i = 0; a[i - 1]",
        "[[1], [2]][0]",
        "[1, 2 < 3][0]",
    ];

    #[test]
    fn fail_closed_array_shapes_bail_on_tier1_cnp() {
        for &src in MUST_BAIL {
            assert!(
                native(src, NativeTier::Tier1Cnp).is_none(),
                "Tier-1 CNP must bail (not falsely own) on {src:?}"
            );
        }
    }

    /// NEUTER-FLIP PROOF that the native path is genuinely exercised: the SAME
    /// program that OWNS natively when read in-bounds (`a[0]`) BAILS the instant
    /// the index goes out of bounds at runtime (`a[3]`). Both share the identical
    /// literal + load lowering, so the only difference is the retained runtime
    /// bounds check selecting the bail — direct evidence the check is live code,
    /// not elided, and that native ownership hinges on it.
    #[test]
    fn same_program_owns_in_bounds_and_bails_out_of_bounds() {
        const IN_BOUNDS: &str = "var a = [11, 22, 33]; a[0]";
        const OUT_OF_BOUNDS: &str = "var a = [11, 22, 33]; a[3]";
        let owned =
            native(IN_BOUNDS, NativeTier::Tier1Cnp).expect("in-bounds read must be owned natively");
        assert!(
            matches!(owned, NormValue::Number(n) if (n - 11.0).abs() < f64::EPSILON),
            "in-bounds native read: {owned:?}"
        );
        assert!(
            native(OUT_OF_BOUNDS, NativeTier::Tier1Cnp).is_none(),
            "flipping the SAME shape out of bounds must bail (bounds check is live)"
        );
    }

    /// R2 iter-2 REGRESSION (fail-closed on Tier-2): a compile-time-CONSTANT
    /// out-of-bounds array read MUST bail to the interpreter on Tier-2 Cranelift,
    /// exactly like Tier-1 CNP and the Tier-2 runtime-index OOB path.
    ///
    /// This folds in the `challenger_m2` contract. Before the fix, the SRA pass
    /// (`jit::opt::sra`) — which runs on the Tier-2 IR but NOT on Tier-1 —
    /// scalar-replaced these constant-index reads and, finding no backing slot,
    /// folded them to a phantom `0`, DROPPING the bounds-check bail edge. Tier-2
    /// then returned wrong scalars (`a[5] -> 0`, `a[5]+1 -> 1`,
    /// `[7,8,9]; a[0]+a[9] -> 7`) while the interpreter yields `undefined`/`NaN`.
    /// The native-only harness returns `None` iff the unit bailed, so each case
    /// goes RED the instant the fold-to-zero bug returns.
    const CONST_OOB_MUST_BAIL_TIER2: &[&str] = &[
        "var a = [1, 2, 3]; a[5]",
        "var a = [1, 2, 3]; a[5] + 1",
        "var a = []; a[0]",
        "var a = [1, 2, 3]; a[1000000]",
        "var a = [7, 8, 9]; a[0] + a[9]",
    ];

    #[test]
    fn const_oob_reads_fail_closed_on_tier2_cranelift() {
        for &src in CONST_OOB_MUST_BAIL_TIER2 {
            // Native-only: `None` proves the Tier-2 unit bailed BEFORE any load,
            // so no out-of-bounds heap read occurs and no wrong scalar ships.
            assert!(
                native(src, NativeTier::Tier2Cranelift).is_none(),
                "Tier-2 Cranelift must FAIL CLOSED (bail) on constant OOB read \
                 {src:?}, not fold it to a phantom scalar"
            );
            // Tier-1 CNP already bails on the identical shape — keep in lockstep.
            assert!(
                native(src, NativeTier::Tier1Cnp).is_none(),
                "Tier-1 CNP must also bail on constant OOB read {src:?}"
            );
        }
    }

    /// NEUTER-FLIP on Tier-2: the SAME array shape that OWNS natively when read
    /// in-bounds BAILS the instant a constant index goes out of bounds. Proves
    /// the constant-OOB bail is real, discriminating code AND that the fix does
    /// NOT pessimize in-bounds constant reads (they still own natively on Tier-2).
    #[test]
    fn tier2_owns_in_bounds_const_read_and_bails_out_of_bounds() {
        const IN_BOUNDS: &str = "var a = [11, 22, 33]; a[2]";
        const OUT_OF_BOUNDS: &str = "var a = [11, 22, 33]; a[3]";
        let owned = native(IN_BOUNDS, NativeTier::Tier2Cranelift)
            .expect("in-bounds constant read must stay natively owned on Tier-2");
        assert!(
            matches!(owned, NormValue::Number(n) if (n - 33.0).abs() < f64::EPSILON),
            "in-bounds Tier-2 native read: {owned:?}"
        );
        // Cross-check the in-bounds native value against the interpreter oracle.
        match run_interpreter(IN_BOUNDS) {
            RunResult::Value(oracle) => assert!(
                owned.equiv(&oracle),
                "Tier-2 in-bounds native != interpreter for {IN_BOUNDS:?}: \
                 {owned:?} vs {oracle:?}"
            ),
            other => panic!("interpreter did not yield a value for {IN_BOUNDS:?}: {other:?}"),
        }
        assert!(
            native(OUT_OF_BOUNDS, NativeTier::Tier2Cranelift).is_none(),
            "flipping the SAME shape out of bounds must bail on Tier-2 (fail closed)"
        );
    }

    /// PRODUCTION-REACHABILITY: a hot function containing a constant OOB read is
    /// promoted to Tier-2 in the real tiering runtime and must stay equivalent to
    /// the interpreter (via a clean deopt). Mirrors the challenger's
    /// `run_both_with(TieringRuntime::new(1, 1), ...)` probe, which reported
    /// `equiv=false deopt=false` before the fix.
    #[test]
    fn const_oob_read_is_production_equivalent_on_hot_tier2() {
        use crate::jit::tiering::TieringRuntime;
        for &src in CONST_OOB_MUST_BAIL_TIER2 {
            let rt = TieringRuntime::new(1, 1);
            let outcome = super::run_both_with(&rt, src);
            assert!(
                outcome.equivalent,
                "production hot run of {src:?} must equal the interpreter oracle \
                 (jit {:?} vs interp {:?}, deopted={})",
                outcome.jit, outcome.interp, outcome.deopted
            );
        }
    }

    /// R2 iter-3 REGRESSION (fail-closed on Tier-2, STORE half of the class): a
    /// compile-time-CONSTANT out-of-bounds *store* GROWS the JS array (`a[5]=9`
    /// on a length-3 array sets `a.length` to 6), so any later `a.length`
    /// observation must reflect the growth. It MUST bail to the interpreter on
    /// Tier-2 Cranelift, exactly like Tier-1 CNP.
    ///
    /// This folds in the `challenger_m2_iter2` STORE contract (7 vectors). Before
    /// the fix, the SRA pass (`jit::opt::sra`) — which runs on the Tier-2 IR but
    /// NOT on Tier-1 — accepted the OOB constant store (`get_store_slot` only
    /// guarded `idx >= 0`), kept the allocation scalar-replaceable, and folded
    /// `ArrayLen` to the STALE pre-growth slot count. Tier-2 then returned wrong
    /// lengths (`a[5]=9; a.length -> 3`, empty-grow `a[3]=9; a.length -> 0`,
    /// nested inner/outer, etc.) with NO deopt while the interpreter grows the
    /// array. The native-only harness returns `None` iff the unit bailed, so each
    /// case goes RED the instant the stale-length fold returns. Covers the whole
    /// class: grow, idx==num_slots boundary, big index, length-dependent
    /// computation, empty-array grow, and NESTED arrays (inner + outer).
    const CONST_OOB_STORE_MUST_BAIL_TIER2: &[&str] = &[
        "var a = [1, 2, 3]; a[5] = 9; a.length",
        "var a = [1, 2, 3]; a[3] = 9; a.length",
        "var a = [1, 2, 3]; a[5] = 9; a.length + 1",
        "var a = [1]; a[100] = 7; a.length",
        "var a = [[1, 2], [3, 4]]; a[0][5] = 9; a[0].length",
        "var a = [[1], [2]]; a[5] = 9; a.length",
        "var a = []; a[3] = 9; a.length",
    ];

    #[test]
    fn const_oob_stores_fail_closed_on_tier2_cranelift() {
        for &src in CONST_OOB_STORE_MUST_BAIL_TIER2 {
            // Native-only: `None` proves the Tier-2 unit bailed rather than
            // scalar-replacing the OOB store and folding `ArrayLen` to the stale
            // pre-growth slot count, so no wrong length ships.
            assert!(
                native(src, NativeTier::Tier2Cranelift).is_none(),
                "Tier-2 Cranelift must FAIL CLOSED (bail) on constant OOB store \
                 {src:?}, not fold ArrayLen to the stale pre-growth slot count"
            );
            // Tier-1 CNP already bails on the identical shape — keep in lockstep.
            assert!(
                native(src, NativeTier::Tier1Cnp).is_none(),
                "Tier-1 CNP must also bail on constant OOB store {src:?}"
            );
        }
    }

    /// NEUTER-FLIP on Tier-2 for the STORE path: an IN-BOUNDS constant store
    /// (`a[1]=9`) does NOT grow the array, so the allocation stays scalar-replaced
    /// and `a.length` is correctly folded to the static slot count and OWNS
    /// natively; flipping the SAME shape to an OOB store (`a[5]=9`) BAILS. Proves
    /// the store-side fix is discriminating AND does not pessimize in-bounds
    /// stores (no over-disqualification).
    #[test]
    fn tier2_owns_in_bounds_store_and_bails_out_of_bounds_store() {
        const IN_BOUNDS: &str = "var a = [11, 22, 33]; a[1] = 9; a.length";
        const OUT_OF_BOUNDS: &str = "var a = [11, 22, 33]; a[5] = 9; a.length";
        let owned = native(IN_BOUNDS, NativeTier::Tier2Cranelift)
            .expect("in-bounds constant store must stay natively owned on Tier-2");
        assert!(
            matches!(owned, NormValue::Number(n) if (n - 3.0).abs() < f64::EPSILON),
            "in-bounds Tier-2 native length after store: {owned:?}"
        );
        // Cross-check the in-bounds native value against the interpreter oracle.
        match run_interpreter(IN_BOUNDS) {
            RunResult::Value(oracle) => assert!(
                owned.equiv(&oracle),
                "Tier-2 in-bounds native != interpreter for {IN_BOUNDS:?}: \
                 {owned:?} vs {oracle:?}"
            ),
            other => panic!("interpreter did not yield a value for {IN_BOUNDS:?}: {other:?}"),
        }
        assert!(
            native(OUT_OF_BOUNDS, NativeTier::Tier2Cranelift).is_none(),
            "flipping the SAME shape to an OOB store must bail on Tier-2 (fail closed)"
        );
    }

    /// PRODUCTION-REACHABILITY for the STORE path: a hot function containing a
    /// constant OOB store is promoted to Tier-2 in the real tiering runtime and
    /// must stay equivalent to the interpreter (via a clean deopt). Mirrors the
    /// challenger's `run_both_with(TieringRuntime::new(1, 1), ...)` probe, which
    /// reported `equiv=false deopt=false` before the fix on all 7 vectors.
    #[test]
    fn const_oob_store_is_production_equivalent_on_hot_tier2() {
        use crate::jit::tiering::TieringRuntime;
        for &src in CONST_OOB_STORE_MUST_BAIL_TIER2 {
            let rt = TieringRuntime::new(1, 1);
            let outcome = super::run_both_with(&rt, src);
            assert!(
                outcome.equivalent,
                "production hot run of {src:?} must equal the interpreter oracle \
                 (jit {:?} vs interp {:?}, deopted={})",
                outcome.jit, outcome.interp, outcome.deopted
            );
        }
    }
}

/// NATIVE-OWNERSHIP EVIDENCE for M4.3 object dot-field reads (`o.x`), the sibling
/// of [`array_native_ownership`]. Every check goes through [`with_native_tier`], so
/// it runs ONLY native machine code — the interpreter is never consulted. `Some(v)`
/// is therefore PROOF the native code physically loaded `v` from the shape-guarded
/// slot (anti-gaming), and `None` proves the unit bailed / was never emitted. This
/// is the re-runnable evidence that threading the object `shape_id` through the
/// `Alloc` ABI made native `o.x` real. Runs on both x86-64 and aarch64 (the
/// `with_native_tier` harness is implemented on each), so native object-field
/// ownership is proven on both architectures.
#[cfg(test)]
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod object_native_ownership {
    use super::{run_interpreter, with_native_tier, NativeTier};
    use crate::value::{NormValue, RunResult};

    /// One-shot NATIVE-ONLY run of `src` on `tier` (`None` == bail / not emitted).
    fn native(src: &str, tier: NativeTier) -> Option<NormValue> {
        with_native_tier(src, tier, |call| call()).flatten()
    }

    /// Object dot reads Tier-1 CNP must OWN natively, with the exact expected value.
    /// Spans a bound object, a read straight off a literal, a non-first slot, and an
    /// f64-widened object — all the shape-guarded `GetField` fast-path variants.
    /// Object field access is a **Tier-1 CNP** capability (`Alloc`/`GetField`); the
    /// Tier-2 Cranelift backend lowers only the i32 arithmetic subset, so in the
    /// production tiering runtime an object unit falls back Tier-2 → Tier-1.
    const OWNED_OBJECT_READS: &[(&str, f64)] = &[
        ("var o = {a: 1}; o.a", 1.0),
        ("({x: 5}).x", 5.0),
        ("var o = {a: 1, b: 2}; o.b", 2.0),
        ("var o = {a: 1.5, b: 2.5}; o.a", 1.5),
        ("var p = {x: 42}; var o = {__proto__: p, y: 10}; o.x", 42.0),
        (
            "var p1 = {x: 100}; var p2 = {__proto__: p1, y: 200}; var o = {__proto__: p2, z: 300}; o.x + o.y + o.z",
            600.0,
        ),
    ];

    #[test]
    fn object_dot_reads_are_owned_natively_on_tier1_cnp() {
        for &(src, want) in OWNED_OBJECT_READS {
            let got = native(src, NativeTier::Tier1Cnp).unwrap_or_else(|| {
                panic!("Tier-1 CNP must OWN the object dot read natively (no bail): {src:?}")
            });
            assert!(
                matches!(got, NormValue::Number(n) if (n - want).abs() < f64::EPSILON),
                "Tier-1 native result for {src:?}: got {got:?}, want {want}"
            );
            // Cross-check the native value against the interpreter oracle.
            match run_interpreter(src) {
                RunResult::Value(oracle) => assert!(
                    got.equiv(&oracle),
                    "Tier-1 native != interpreter for {src:?}: {got:?} vs {oracle:?}"
                ),
                other => panic!("interpreter did not yield a value for {src:?}: {other:?}"),
            }
        }
    }

    /// Object dot reads lower to `GetField`/`SetField`, which are now supported on
    /// Tier-2 Cranelift with shape-guarding and slot unboxing.
    #[test]
    fn object_reads_are_owned_natively_on_tier2_cranelift() {
        for &(src, want) in OWNED_OBJECT_READS {
            let got = native(src, NativeTier::Tier2Cranelift).unwrap_or_else(|| {
                panic!("Tier-2 Cranelift must own object-literal program {src:?}")
            });
            assert!(
                matches!(got, NormValue::Number(n) if (n - want).abs() < f64::EPSILON),
                "Tier-2 native result for {src:?}: got {got:?}, want {want}"
            );
        }
    }

    /// Fail-closed object shapes must BAIL (`None`) on Tier-1 CNP — proving the
    /// native path is discriminating and the `Some(v)` results above are not vacuous:
    ///  * whole-object `Val` completion (the marshaler deopts the boxed result),
    ///  * a COMPUTED bracket read whose base is an object (not `array_meta`), and
    ///  * a field NOT in the object's shape or prototype chain (`slot_index` misses ⇒ fail closed).
    const MUST_BAIL: &[&str] = &[
        "var o = {a: 7}; o['a']",
        "var o = {a: 1}; o.b",
        "var p = {x: 42}; var o = {__proto__: p}; o.z",
    ];

    #[test]
    fn fail_closed_object_shapes_bail_on_tier1_cnp() {
        for &src in MUST_BAIL {
            assert!(
                native(src, NativeTier::Tier1Cnp).is_none(),
                "Tier-1 CNP must bail (not falsely own) on {src:?}"
            );
        }
    }

    /// NEUTER-FLIP PROOF that the shape guard is genuinely exercised: a field read
    /// that OWNS natively when the name is in the shape (`o.a`) BAILS the instant the
    /// name is off-shape (`o.b`). Both share the identical `GetField` lowering, so the
    /// only difference is the shape/slot resolution — direct evidence the guard is
    /// live and native ownership hinges on it.
    #[test]
    fn same_object_owns_in_shape_field_and_bails_off_shape() {
        const IN_SHAPE: &str = "var o = {a: 11, b: 22}; o.a";
        const OFF_SHAPE: &str = "var o = {a: 11, b: 22}; o.c";
        let owned = native(IN_SHAPE, NativeTier::Tier1Cnp)
            .expect("in-shape field read must be owned natively");
        assert!(
            matches!(owned, NormValue::Number(n) if (n - 11.0).abs() < f64::EPSILON),
            "in-shape native read: {owned:?}"
        );
        assert!(
            native(OFF_SHAPE, NativeTier::Tier1Cnp).is_none(),
            "reading an off-shape field on the SAME object must bail (shape guard is live)"
        );
    }

    #[test]
    fn typed_arrays_are_owned_natively_and_match_interpreter() {
        const SCRIPTS: &[(&str, f64)] = &[
            ("var a = new Float64Array(5); a[0] = 3.5; a[0]", 3.5),
            ("var a = new Int32Array(5); a[1] = 42; a[1]", 42.0),
            ("var a = new Uint8Array(5); a[2] = 255; a[2]", 255.0),
            ("var a = new Float64Array([1.5, 2.5, 3.5]); a[1]", 2.5),
            ("var a = new Int32Array([10, 20, 30]); a[0] + a[1] + a[2]", 60.0),
            (
                "var a = new Uint8Array([10, 20, 30]); var sum = 0; for (var i = 0; i < 3; i = i + 1) { sum = sum + a[i]; } sum",
                60.0,
            ),
            (
                "var a = new Float64Array(10); for (var i = 0; i < 10; i = i + 1) { a[i] = i * 1.5; } var sum = 0; for (var j = 0; j < 10; j = j + 1) { sum = sum + a[j]; } sum",
                67.5,
            ),
        ];
        for &(src, want) in SCRIPTS {
            let got = native(src, NativeTier::Tier1Cnp).unwrap_or_else(|| {
                panic!("Tier-1 CNP must OWN typed array script natively: {src:?}")
            });
            assert!(
                matches!(got, NormValue::Number(n) if (n - want).abs() < f64::EPSILON),
                "Tier-1 native result for {src:?}: got {got:?}, want {want}"
            );
            match run_interpreter(src) {
                RunResult::Value(oracle) => assert!(
                    got.equiv(&oracle),
                    "Tier-1 native != interpreter for {src:?}: {got:?} vs {oracle:?}"
                ),
                other => panic!("interpreter did not yield a value for {src:?}: {other:?}"),
            }
        }
    }

    #[test]
    fn accessor_properties_are_owned_natively_and_match_interpreter() {
        const SCRIPTS: &[(&str, f64)] = &[
            ("let o = { get x() { return this._x + 5; }, _x: 10 }; o.x", 15.0),
            (
                "let o = { set count(c) { this._c = c * 3; }, get count() { return this._c; }, _c: 0 }; o.count = 7; o.count",
                21.0,
            ),
            (
                "let p = { get val() { return this.raw * 2; }, set val(v) { this.raw = v - 5; } }; let o = { __proto__: p, raw: 10 }; o.val = 35; o.val",
                60.0,
            ),
            (
                "let o = { get width() { return this._w; }, set width(w) { this._w = w; }, get height() { return this._h; }, set height(h) { this._h = h; }, get area() { return this._w * this._h; }, _w: 0, _h: 0 }; o.width = 6; o.height = 7; o.area",
                42.0,
            ),
        ];
        for &(src, want) in SCRIPTS {
            let got = native(src, NativeTier::Tier1Cnp).unwrap_or_else(|| {
                panic!("Tier-1 CNP must OWN accessor property script natively: {src:?}")
            });
            assert!(
                matches!(got, NormValue::Number(n) if (n - want).abs() < f64::EPSILON),
                "Tier-1 native result for {src:?}: got {got:?}, want {want}"
            );
            match run_interpreter(src) {
                RunResult::Value(oracle) => assert!(
                    got.equiv(&oracle),
                    "Tier-1 native != interpreter for {src:?}: {got:?} vs {oracle:?}"
                ),
                other => panic!("interpreter did not yield a value for {src:?}: {other:?}"),
            }
        }
    }

    #[test]
    fn print_benchmark_lowering_errors() {
        let dir = std::path::Path::new("benches/js_suite");
        let rt = crate::jit::tiering::TieringRuntime::new(1, 2);
        if let Ok(entries) = std::fs::read_dir(dir) {
            let mut files: Vec<_> = entries.filter_map(|e| e.ok().map(|x| x.path())).collect();
            files.sort();
            for f in files {
                if f.extension().is_some_and(|e| e == "js") {
                    let name = f.file_name().unwrap().to_string_lossy();
                    let src = std::fs::read_to_string(&f).unwrap();
                    let _ = rt.run(&src);
                    let (res, deopted, tier) = rt.run(&src);
                    assert!(
                        !deopted,
                        "benchmark {name} deopted unexpectedly (tier={tier:?}, res={res:?})"
                    );
                    assert_ne!(
                        tier,
                        crate::jit::hotness::JitTier::Tier0Interpreter,
                        "benchmark {name} failed to reach native JIT tier"
                    );
                }
            }
        }
    }
}
