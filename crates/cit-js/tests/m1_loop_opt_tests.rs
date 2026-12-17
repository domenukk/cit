//! Milestone 1: Loop Optimization IR & Codegen Test Suite
//!
//! Validates:
//! 1. Loop Shape Guard Hoisting: Invariant receiver shape/null checks hoisted to pre-header.
//! 2. Loop Bounds Check Elimination (Loop BCE): Unsigned pre-header guard for IV, offset IV, const idx.
//! 3. Empty loop safety: Counted loops where i_0 >= N never false-deopt on pre-header.
//! 4. Fail-closed safety: Out-of-bounds loops bail cleanly to interpreter without SIGSEGV.
//! 5. Multi-array loop hoisting (e.g. dot product / matrix multiplication patterns).
//! 6. Negative-zero (-0.0) preservation across optimized loop iterations.

extern crate cit_js as boajit;
use boajit::differential::{run_interpreter, TieringRuntime};
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use boajit::differential::{with_native_tier, NativeTier};
use boajit::jit::ir::OpCode;
use boajit::jit::ir_lower::lower_script_i32;
use boajit::jit::opt::licm::run_licm;
use boajit::value::{NormValue, RunResult};

#[test]
fn test_loop_bce_direct_iv_load_hoisting() {
    let src = "let a = [10, 20, 30, 40, 50]; let sum = 0; for (let i = 0; i < 5; i++) { sum += a[i]; } sum;";
    let mut lowered = lower_script_i32(src).expect("script must lower to IR");
    run_licm(&mut lowered.func);

    // Verify preheader bounds guards were emitted
    assert!(
        !lowered.func.preheader_bounds_guards().is_empty(),
        "LICM must emit preheader bounds guard for loop over a[i]"
    );

    // Verify that the in-loop Load is marked bounds-proven and shape-proven
    let mut found_proven_load = false;
    for block in lowered.func.blocks() {
        for &iv in block.insts() {
            if let Some(node) = lowered.func.node(iv) {
                if node.op == OpCode::Load {
                    assert!(
                        lowered.func.is_bounds_proven(iv),
                        "In-loop Load must have bounds proven"
                    );
                    assert!(
                        lowered.func.is_shape_proven(iv),
                        "In-loop Load must have shape proven"
                    );
                    assert!(
                        lowered.func.is_non_null_proven(iv),
                        "In-loop Load must have non-null proven"
                    );
                    found_proven_load = true;
                }
            }
        }
    }
    assert!(found_proven_load, "Must find Load instruction in IR");

    // Verify bit-exact execution matches interpreter
    let expected = match run_interpreter(src) {
        RunResult::Value(NormValue::Number(n)) => n,
        other => panic!("Interpreter expected Number, got {:?}", other),
    };
    assert_eq!(expected, 150.0);

    let rt = TieringRuntime::new(1, 2);
    for iter in 0..5 {
        let (res, deopt, _) = rt.run(src);
        assert!(!deopt, "Must not deopt on iteration {}", iter);
        match res {
            RunResult::Value(NormValue::Number(n)) => assert_eq!(n, expected),
            other => panic!("Unexpected result: {:?}", other),
        }
    }
}

#[test]
fn test_loop_bce_direct_iv_store_hoisting() {
    let src = "let a = [0, 0, 0, 0, 0]; for (let i = 0; i < 5; i++) { a[i] = i * 3; } a[4];";
    let mut lowered = lower_script_i32(src).expect("script must lower to IR");
    run_licm(&mut lowered.func);

    assert!(
        !lowered.func.preheader_bounds_guards().is_empty(),
        "LICM must emit preheader bounds guard for loop with store a[i]"
    );

    let mut found_proven_store = false;
    for (bi, block) in lowered.func.blocks().iter().enumerate() {
        if bi == 0 || bi == 3 {
            // Skip entry block (array literal initialization) and exit block
            continue;
        }
        for &iv in block.insts() {
            if let Some(node) = lowered.func.node(iv) {
                if node.op == OpCode::Store {
                    assert!(
                        lowered.func.is_bounds_proven(iv),
                        "In-loop Store must have bounds proven"
                    );
                    assert!(
                        lowered.func.is_non_null_proven(iv),
                        "In-loop Store must have non-null proven"
                    );
                    found_proven_store = true;
                }
            }
        }
    }
    assert!(found_proven_store, "Must find Store instruction in IR");

    let expected = match run_interpreter(src) {
        RunResult::Value(NormValue::Number(n)) => n,
        other => panic!("Interpreter expected Number, got {:?}", other),
    };
    assert_eq!(expected, 12.0);

    let rt = TieringRuntime::new(1, 2);
    for iter in 0..5 {
        let (res, deopt, _) = rt.run(src);
        assert!(!deopt, "Must not deopt on iteration {}", iter);
        match res {
            RunResult::Value(NormValue::Number(n)) => assert_eq!(n, expected),
            other => panic!("Unexpected result: {:?}", other),
        }
    }
}

#[test]
fn test_loop_bce_offset_iv_hoisting() {
    let src = "let a = [10, 20, 30, 40, 50]; let sum = 0; for (let i = 0; i < 4; i++) { sum += a[i + 1]; } sum;";
    let mut lowered = lower_script_i32(src).expect("script must lower to IR");
    run_licm(&mut lowered.func);

    assert!(
        !lowered.func.preheader_bounds_guards().is_empty(),
        "LICM must emit preheader bounds guard for a[i + 1]"
    );

    let expected = match run_interpreter(src) {
        RunResult::Value(NormValue::Number(n)) => n,
        other => panic!("Interpreter expected Number, got {:?}", other),
    };
    assert_eq!(expected, 140.0);

    let rt = TieringRuntime::new(1, 2);
    for iter in 0..5 {
        let (res, deopt, _) = rt.run(src);
        assert!(!deopt, "Must not deopt on iteration {}", iter);
        match res {
            RunResult::Value(NormValue::Number(n)) => assert_eq!(n, expected),
            other => panic!("Unexpected result: {:?}", other),
        }
    }
}

#[test]
fn test_loop_bce_constant_indexing_in_loop() {
    let src = "let a = [42, 100]; for (let i = 0; i < 5; i++) { a[0] = i * 2; } a[0];";
    let mut lowered = lower_script_i32(src).expect("script must lower to IR");
    run_licm(&mut lowered.func);

    assert!(
        !lowered.func.preheader_bounds_guards().is_empty(),
        "LICM must emit preheader bounds guard for constant indexing a[0] in loop"
    );

    let expected = match run_interpreter(src) {
        RunResult::Value(NormValue::Number(n)) => n,
        other => panic!("Interpreter expected Number, got {:?}", other),
    };
    assert_eq!(expected, 8.0);

    let rt = TieringRuntime::new(1, 2);
    for iter in 0..5 {
        let (res, deopt, _) = rt.run(src);
        assert!(!deopt, "Must not deopt on iteration {}", iter);
        match res {
            RunResult::Value(NormValue::Number(n)) => assert_eq!(n, expected),
            other => panic!("Unexpected result: {:?}", other),
        }
    }
}

#[test]
fn test_empty_loop_safety_no_false_deopt() {
    // Array length is 2, loop bounds check without entry_cond would test idx_max=9 >= 2 and false-deopt!
    // But i starts at 10 and loop condition is i < 2 (already false). Zero loop iterations!
    let src =
        "let a = [1, 2]; let count = 0; for (let i = 10; i < 2; i++) { count += a[i]; } count;";

    let expected = match run_interpreter(src) {
        RunResult::Value(NormValue::Number(n)) => n,
        other => panic!("Interpreter expected Number, got {:?}", other),
    };
    assert_eq!(expected, 0.0);

    let rt = TieringRuntime::new(1, 2);
    for iter in 0..5 {
        let (res, deopt, _) = rt.run(src);
        assert!(
            !deopt,
            "Empty loop with i_0 >= N must NEVER false-deopt on preheader on iteration {}",
            iter
        );
        match res {
            RunResult::Value(NormValue::Number(n)) => assert_eq!(n, expected),
            other => panic!("Unexpected result: {:?}", other),
        }
    }
}

#[test]
fn test_fail_closed_oob_bails_safely() {
    // Array length is 3, loop attempts to access a[0..5]
    let src = "let a = [1, 2, 3]; let sum = 0; for (let i = 0; i < 5; i++) { sum += a[i]; } sum;";

    let expected = match run_interpreter(src) {
        RunResult::Value(NormValue::Number(n)) => n,
        other => panic!("Interpreter expected Number, got {:?}", other),
    };
    assert!(expected.is_nan(), "In JS, sum + undefined yields NaN");

    let rt = TieringRuntime::new(1, 2);
    for _ in 0..5 {
        let (res, _, _) = rt.run(src);
        match res {
            RunResult::Value(NormValue::Number(n)) => {
                assert!(n.is_nan(), "OOB loop must cleanly match NaN from interpreter");
            }
            other => panic!("Expected Number NaN, got {:?}", other),
        }
    }
}

#[test]
fn test_multi_array_inner_loop_hoisting() {
    // Dot product pattern: two invariant arrays accessed in the same loop
    let src = r#"
        let a = [1, 2, 3, 4, 5];
        let b = [10, 20, 30, 40, 50];
        let dot = 0;
        for (let i = 0; i < 5; i++) {
            dot += a[i] * b[i];
        }
        dot;
    "#;

    let mut lowered = lower_script_i32(src).expect("script must lower to IR");
    run_licm(&mut lowered.func);

    // Both a and b should have preheader bounds guards
    let guards = lowered.func.preheader_bounds_guards();
    assert!(
        guards.len() >= 2,
        "Expected at least 2 preheader bounds guards (for a and b), found {}",
        guards.len()
    );

    let expected = match run_interpreter(src) {
        RunResult::Value(NormValue::Number(n)) => n,
        other => panic!("Interpreter expected Number, got {:?}", other),
    };
    assert_eq!(expected, 550.0);

    let rt = TieringRuntime::new(1, 2);
    for iter in 0..5 {
        let (res, deopt, _) = rt.run(src);
        assert!(!deopt, "Dot product must not deopt on iteration {}", iter);
        match res {
            RunResult::Value(NormValue::Number(n)) => assert_eq!(n, expected),
            other => panic!("Unexpected result: {:?}", other),
        }
    }
}

#[test]
fn test_negative_zero_preservation_in_loop() {
    let src = r#"
        let x = -0.0;
        for (let i = 0; i < 5; i++) {
            x = x * 1.0;
        }
        1 / x;
    "#;

    let expected = match run_interpreter(src) {
        RunResult::Value(NormValue::Number(n)) => n,
        other => panic!("Interpreter expected Number, got {:?}", other),
    };
    assert_eq!(expected, f64::NEG_INFINITY, "1 / -0.0 must equal -Infinity");

    let rt = TieringRuntime::new(1, 2);
    for iter in 0..5 {
        let (res, deopt, _) = rt.run(src);
        assert!(!deopt, "Must not deopt on iteration {}", iter);
        match res {
            RunResult::Value(NormValue::Number(n)) => {
                assert_eq!(
                    n,
                    f64::NEG_INFINITY,
                    "Negative zero must be preserved bit-exact across loop iterations"
                );
            }
            other => panic!("Unexpected result: {:?}", other),
        }
    }
}

// =========================================================================
// Milestone 1 Iteration 2: Register Clobber & Shift Regression Test Suite
// =========================================================================

/// Helper: verifies that `src` compiles and executes with bit-exact parity across:
/// 1. Reference Boa interpreter oracle (`run_interpreter`)
/// 2. Direct Tier-1 Copy-and-Patch native execution (`NativeTier::Tier1Cnp`)
/// 3. Direct Tier-2 Cranelift native execution (`NativeTier::Tier2Cranelift`)
/// 4. Adaptive multi-tier progression (`TieringRuntime::new(1, 2)`) over 5 iterations
fn assert_loop_test_full_matrix(src: &str, desc: &str) {
    let expected_run = run_interpreter(src);
    let expected_val = match expected_run {
        RunResult::Value(ref v) => v.clone(),
        other => panic!("Interpreter expected RunResult::Value for {desc}, got {other:?}"),
    };

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        // 1. Direct Tier 1 Native Execution (CNP)
        let t1_res = with_native_tier(src, NativeTier::Tier1Cnp, |call| call());
        assert!(t1_res.is_some(), "Tier1Cnp must successfully compile {desc}");
        let t1_val = t1_res.unwrap();
        assert!(t1_val.is_some(), "Tier1Cnp must not bail/deopt for valid in-bounds kernel {desc}");
        let t1_norm = t1_val.unwrap();
        assert!(
            expected_val.equiv(&t1_norm),
            "Tier1Cnp divergence for {desc}:\nexpected: {expected_val:?}\nactual:   {t1_norm:?}"
        );

        // 2. Direct Tier 2 Native Execution (Cranelift)
        let t2_res = with_native_tier(src, NativeTier::Tier2Cranelift, |call| call());
        assert!(t2_res.is_some(), "Tier2Cranelift must successfully compile {desc}");
        let t2_val = t2_res.unwrap();
        assert!(
            t2_val.is_some(),
            "Tier2Cranelift must not bail/deopt for valid in-bounds kernel {desc}"
        );
        let t2_norm = t2_val.unwrap();
        assert!(
            expected_val.equiv(&t2_norm),
            "Tier2Cranelift divergence for {desc}:\nexpected: {expected_val:?}\nactual:   {t2_norm:?}"
        );
    }

    // 3. Multi-iteration Tiering Runtime progression
    let rt = TieringRuntime::new(1, 2);
    for iter in 0..5 {
        let (actual_res, deopt, tier) = rt.run(src);
        assert!(!deopt, "TieringRuntime must not deopt on iter {iter} (tier {tier:?}) for {desc}");
        let actual_val = match actual_res {
            RunResult::Value(v) => v,
            other => panic!("Unexpected non-value run result on iter {iter} for {desc}: {other:?}"),
        };
        assert!(
            expected_val.equiv(&actual_val),
            "TieringRuntime divergence on iter {iter} (tier {tier:?}) for {desc}:\nexpected: {expected_val:?}\nactual:   {actual_val:?}"
        );
    }
}

/// Helper: verifies fail-closed deoptimization safety across native tiers and runtime.
fn assert_loop_deopt_safety_matrix(src: &str, desc: &str) {
    let expected_run = run_interpreter(src);

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        // Native code must return None (deopt bail) without crashing (SIGSEGV)
        let t1_res = with_native_tier(src, NativeTier::Tier1Cnp, |call| call());
        if let Some(res) = t1_res {
            assert!(
                res.is_none(),
                "Tier1Cnp must cleanly return None (deopt bail) for {desc}, got {res:?}"
            );
        }

        let t2_res = with_native_tier(src, NativeTier::Tier2Cranelift, |call| call());
        if let Some(res) = t2_res {
            assert!(
                res.is_none(),
                "Tier2Cranelift must cleanly return None (deopt bail) for {desc}, got {res:?}"
            );
        }
    }

    // Tiering runtime must seamlessly fall back to interpreter with 100% equivalence
    let rt = TieringRuntime::new(1, 2);
    for iter in 0..5 {
        let (actual_res, _, _) = rt.run(src);
        assert!(
            expected_run.equiv(&actual_res),
            "Differential divergence during deopt fallback on iter {iter} for {desc}:\nexpected: {expected_run:?}\nactual:   {actual_res:?}"
        );
    }
}

// -------------------------------------------------------------------------
// Category 1: Bitwise Shifts in Loops with Array Loads and Stores
// -------------------------------------------------------------------------

#[test]
fn test_loop_reg_clobber_ushr_const_shift_load_store() {
    // Primary reproduction case: a[i] >>> 1 inside loop with store and load
    let src = r#"
        let a = [100, 200, 300, 400, 500];
        let sum = 0;
        for (let i = 0; i < 5; i++) {
            let shifted = a[i] >>> 1;
            a[i] = shifted;
            sum += a[i];
        }
        sum;
    "#;
    assert_loop_test_full_matrix(src, "Loop with >>> 1 load and store");
}

#[test]
fn test_loop_reg_clobber_ushr_same_index_consecutive_loads() {
    // Exposes RSI index-scaling clobber: load a[i], >>> 1, reload a[i] (same index!)
    let src = r#"
        let a = [100, 200, 300, 400, 500];
        let sum = 0;
        for (let i = 0; i < 5; i++) {
            let x = a[i];
            let shifted = x >>> 1;
            let y = a[i];
            sum += y + shifted;
        }
        sum;
    "#;
    assert_loop_test_full_matrix(src, "Loop with >>> and consecutive same-index array load");
}

#[test]
fn test_loop_reg_clobber_ushr_variable_shift_amount() {
    // Variable shift count: a[i] >>> (i & 3)
    let src = r#"
        let a = [1024, 2048, 4096, 8192, 16384];
        let sum = 0;
        for (let i = 0; i < 5; i++) {
            let shift_amt = i & 3;
            let shifted = a[i] >>> shift_amt;
            a[i] = shifted;
            sum += a[i];
        }
        sum;
    "#;
    assert_loop_test_full_matrix(src, "Loop with >>> variable shift amount");
}

#[test]
fn test_loop_reg_clobber_ushr_array_to_array_shift() {
    // Shift count loaded from another array: a[i] >>> b[i]
    let src = r#"
        let a = [16, 64, 256, 1024, 4096];
        let b = [1, 2, 3, 2, 1];
        let out = [0, 0, 0, 0, 0];
        for (let i = 0; i < 5; i++) {
            out[i] = a[i] >>> b[i];
        }
        out[0] + out[1] + out[2] + out[3] + out[4];
    "#;
    assert_loop_test_full_matrix(src, "Loop with >>> using shift count from second array");
}

#[test]
fn test_loop_reg_clobber_shr_variable_shift_load_store() {
    // Signed right shift with variable shift amount: a[i] >> shift_amt
    let src = r#"
        let a = [-100, -200, 300, 400, -500];
        let sum = 0;
        for (let i = 0; i < 5; i++) {
            let shift_amt = (i & 1) + 1;
            let shifted = a[i] >> shift_amt;
            a[i] = shifted;
            sum += a[i];
        }
        sum;
    "#;
    assert_loop_test_full_matrix(src, "Loop with variable >> shift count");
}

#[test]
fn test_loop_reg_clobber_shl_variable_shift_load_store() {
    // Left shift with variable shift amount: a[i] << shift_amt
    let src = r#"
        let a = [1, 2, 3, 4, 5];
        let sum = 0;
        for (let i = 0; i < 5; i++) {
            let shift_amt = i % 3;
            let shifted = a[i] << shift_amt;
            a[i] = shifted;
            sum += a[i];
        }
        sum;
    "#;
    assert_loop_test_full_matrix(src, "Loop with variable << shift count");
}

#[test]
fn test_loop_reg_clobber_interleaved_all_shifts() {
    // Combines <<, >>, ^, and >>> in a single loop body
    let src = r#"
        let a = [15, 30, 45, 60, 75];
        let sum = 0;
        for (let i = 0; i < 5; i++) {
            let l = a[i] << 2;
            let r = a[i] >> 1;
            let u = (l ^ r) >>> 1;
            a[i] = u | 0;
            sum += a[i];
        }
        sum;
    "#;
    assert_loop_test_full_matrix(src, "Loop with interleaved <<, >>, and >>> shifts");
}

// -------------------------------------------------------------------------
// Category 2: Operations Invoking Runtime C Helpers in Loops
// -------------------------------------------------------------------------

#[test]
fn test_loop_reg_clobber_mod_f64_load_store() {
    // Floating point modulo invoking boajit_rt_fmod inside loop
    let src = r#"
        let a = [10.5, 23.25, 35.75, 47.125, 59.5];
        let sum = 0;
        for (let i = 0; i < 5; i++) {
            let rem = a[i] % 3.5;
            a[i] = rem;
            sum += a[i];
        }
        sum;
    "#;
    assert_loop_test_full_matrix(src, "Loop with ModF64 helper call");
}

#[test]
fn test_loop_reg_clobber_f64_to_int32_slow_path() {
    // Invokes boajit_rt_f64_to_int32 slow path on NaN, Infinity, out-of-range floats
    let src = r#"
        let a = [NaN, 42.9, Infinity, -Infinity, 3000000000.0];
        let sum = 0;
        for (let i = 0; i < 5; i++) {
            let int_val = a[i] | 0;
            a[i] = int_val;
            sum += a[i];
        }
        sum;
    "#;
    assert_loop_test_full_matrix(src, "Loop with F64ToInt32 slow-path helper call");
}

#[test]
fn test_loop_reg_clobber_chained_mod_and_shifts() {
    // Chains ModF64 -> F64ToInt32 -> UshrI32 -> Store -> Load
    let src = r#"
        let a = [100.5, 200.5, 300.5, 400.5, 500.5];
        let sum = 0;
        for (let i = 0; i < 5; i++) {
            let m = (a[i] % 17.0) | 0;
            let s = m >>> 1;
            a[i] = s;
            sum += a[i];
        }
        sum;
    "#;
    assert_loop_test_full_matrix(src, "Loop with chained ModF64, F64ToInt32, and UshrI32");
}

// -------------------------------------------------------------------------
// Category 3: Multiple Array Bases in Loop Bodies
// -------------------------------------------------------------------------

#[test]
fn test_loop_multi_array_two_bases_cross_shift() {
    // Cross-reading and updating two distinct arrays with shifts
    let src = r#"
        let a = [100, 200, 300, 400, 500];
        let b = [10, 20, 30, 40, 50];
        let sum = 0;
        for (let i = 0; i < 5; i++) {
            let sa = a[i] >>> 1;
            let sb = b[i] << 1;
            a[i] = sa;
            b[i] = sb;
            sum += a[i] + b[i];
        }
        sum;
    "#;
    assert_loop_test_full_matrix(src, "Loop with two arrays and cross shifts");
}

#[test]
fn test_loop_multi_array_three_bases_dsp_filter() {
    // Three arrays (two inputs, one output)
    let src = r#"
        let a = [10, 20, 30, 40];
        let b = [1, 2, 3, 4];
        let out = [0, 0, 0, 0];
        for (let i = 0; i < 4; i++) {
            let val = (a[i] >>> b[i]) + (b[i] << 1);
            out[i] = val;
        }
        out[0] + out[1] + out[2] + out[3];
    "#;
    assert_loop_test_full_matrix(src, "Loop with three arrays and shift arithmetic");
}

#[test]
fn test_loop_multi_array_five_bases_interleaved_shifts() {
    // Five arrays simulating a realistic DSP filter kernel
    let src = r#"
        let x = [100, 200, 300, 400, 500];
        let h0 = [1, 2, 3, 4, 5];
        let h1 = [2, 3, 4, 5, 6];
        let h2 = [3, 4, 5, 6, 7];
        let y = [0, 0, 0, 0, 0];
        let sum = 0;
        for (let i = 0; i < 5; i++) {
            let term0 = (x[i] * h0[i]) >>> 2;
            let term1 = (x[i] * h1[i]) >> 1;
            let term2 = (x[i] * h2[i]) << 1;
            y[i] = (term0 + term1 + term2) | 0;
            sum += y[i];
        }
        sum;
    "#;
    assert_loop_test_full_matrix(src, "DSP kernel with five arrays and multiple shifts");
}

// -------------------------------------------------------------------------
// Category 4: Fail-Closed Bounds Safety and Deoptimization After Shifts
// -------------------------------------------------------------------------

#[test]
fn test_loop_bounds_deopt_after_ushr_shift() {
    // Array length is 3, loop executes 5 iterations with >>> before OOB read
    let src = r#"
        let a = [10, 20, 30];
        let sum = 0;
        for (let i = 0; i < 5; i++) {
            let shifted = (i * 10) >>> 1;
            sum += a[i] + shifted;
        }
        sum;
    "#;
    assert_loop_deopt_safety_matrix(src, "OOB read after >>> shift");
}

#[test]
fn test_loop_poisoned_receiver_with_shifts() {
    // Null receiver inside loop performing >>>
    let src = r#"
        let a = null;
        let sum = 0;
        for (let i = 0; i < 5; i++) {
            let s = i >>> 1;
            sum += a[i] + s;
        }
        sum;
    "#;
    assert_loop_deopt_safety_matrix(src, "Null receiver loop with >>> shift");
}

#[test]
fn test_loop_integer_overflow_deopt_with_shifts() {
    // Integer overflow bail triggered after shift calculation
    let src = r#"
        let a = [2147483640, 100, 200];
        let sum = a[0];
        for (let i = 1; i < 3; i++) {
            let s = a[i] << 2;
            sum += s;
        }
        sum;
    "#;
    assert_loop_deopt_safety_matrix(src, "Integer overflow bail after << shift");
}
