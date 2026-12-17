//! Challenger 1: Milestone 1 Iteration 3 Gate Adversarial Stress Test Suite
//!
//! Empirically challenges and stress-tests:
//! 1. Non-standard induction variables:
//!    - Decreasing loops (negative steps, strides > 1, non-zero limits)
//!    - Negative starting bounds and irregular progressions
//! 2. Loop Bounds Check Elimination (Loop BCE) corner cases:
//!    - Statically empty loops ($i_0 \ge N$, $i_0 = N$)
//!    - Zero-length arrays ($N = 0$)
//!    - Large bounds ($N = 2147483647$) with early break
//!    - Off-by-one upper bound ($i \le N$ vs $i < N$) and offset indexing
//!    - Array dynamic truncation ($a.length = 1$)
//! 3. Control flow complexity:
//!    - Early break, multiple breaks, continue skipping
//!    - Nested loops with early exits and conditional early returns
//!    - Complex boolean branches (ternary, short-circuit)
//! 4. Memory bounds safety:
//!    - OOB reads & stores (past end, negative, huge indices) triggering fail-closed deopt
//!    - Interleaved in-bounds and OOB stores
//! 5. Receiver safety:
//!    - Poisoned receivers: null, undefined, numbers, booleans, shape mismatches
//! 6. Subprocess isolation:
//!    - Hardware signal and fault verification under isolated subprocess execution

extern crate cit_js as boajit;
use boajit::differential::{run_interpreter, with_native_tier, NativeTier, TieringRuntime};
use boajit::value::RunResult;
use std::process::Command;

const SUBPROC_ENV: &str = "BOAJIT_CHALLENGER3_SUBPROC";

/// Verifies that `src` compiles and executes with bit-exact parity across:
/// 1. Reference Boa interpreter oracle (`run_interpreter`)
/// 2. Direct Tier-1 Copy-and-Patch native execution (`NativeTier::Tier1Cnp`)
/// 3. Direct Tier-2 Cranelift native execution (`NativeTier::Tier2Cranelift`)
/// 4. Multi-tier adaptive runtime progression (`TieringRuntime::new(1, 2)`)
fn assert_matrix_parity(src: &str, desc: &str) {
    let expected_run = run_interpreter(src);
    let expected_val = match expected_run {
        RunResult::Value(ref v) => v.clone(),
        other => panic!("Interpreter expected RunResult::Value for {desc}, got {other:?}"),
    };

    // 1. Direct Tier 1 Native Execution (CNP)
    let t1_res = with_native_tier(src, NativeTier::Tier1Cnp, |call| call());
    assert!(t1_res.is_some(), "Tier1Cnp compilation failed for {desc}");
    let t1_opt = t1_res.unwrap();
    assert!(
        t1_opt.is_some(),
        "Tier1Cnp unexpectedly returned None (deopt) for in-bounds kernel {desc}"
    );
    let t1_norm = t1_opt.unwrap();
    assert!(
        expected_val.equiv(&t1_norm),
        "Tier1Cnp divergence for {desc}:\nexpected: {expected_val:?}\nactual:   {t1_norm:?}"
    );

    // 2. Direct Tier 2 Native Execution (Cranelift)
    let t2_res = with_native_tier(src, NativeTier::Tier2Cranelift, |call| call());
    assert!(t2_res.is_some(), "Tier2Cranelift compilation failed for {desc}");
    let t2_opt = t2_res.unwrap();
    assert!(
        t2_opt.is_some(),
        "Tier2Cranelift unexpectedly returned None (deopt) for in-bounds kernel {desc}"
    );
    let t2_norm = t2_opt.unwrap();
    assert!(
        expected_val.equiv(&t2_norm),
        "Tier2Cranelift divergence for {desc}:\nexpected: {expected_val:?}\nactual:   {t2_norm:?}"
    );

    // 3. Adaptive Tiering Runtime (5 warm iterations)
    let rt = TieringRuntime::new(1, 2);
    for iter in 0..5 {
        let (actual_res, deopt, tier) = rt.run(src);
        assert!(
            !deopt,
            "TieringRuntime unexpectedly deopted on iter {iter} (tier {tier:?}) for {desc}"
        );
        let actual_val = match actual_res {
            RunResult::Value(v) => v,
            other => panic!("Unexpected non-value result on iter {iter} for {desc}: {other:?}"),
        };
        assert!(
            expected_val.equiv(&actual_val),
            "TieringRuntime divergence on iter {iter} (tier {tier:?}) for {desc}:\nexpected: {expected_val:?}\nactual:   {actual_val:?}"
        );
    }
}

/// Verifies fail-closed deopt safety on invalid/out-of-bounds/poisoned inputs.
fn assert_deopt_safety(src: &str, desc: &str) {
    let expected_run = run_interpreter(src);

    // Tier 1 must return None (deopt) or handle safely without crashing
    let t1_res = with_native_tier(src, NativeTier::Tier1Cnp, |call| call());
    if let Some(res) = t1_res {
        assert!(res.is_none(), "Tier1Cnp must cleanly deopt (return None) for {desc}, got {res:?}");
    }

    // Tier 2 must return None (deopt) or handle safely without crashing
    let t2_res = with_native_tier(src, NativeTier::Tier2Cranelift, |call| call());
    if let Some(res) = t2_res {
        assert!(
            res.is_none(),
            "Tier2Cranelift must cleanly deopt (return None) for {desc}, got {res:?}"
        );
    }

    // Tiering runtime must seamlessly fall back with bit-exact parity
    let rt = TieringRuntime::new(1, 2);
    for iter in 0..5 {
        let (actual_res, _, _) = rt.run(src);
        assert!(
            expected_run.equiv(&actual_res),
            "Deopt fallback divergence on iter {iter} for {desc}:\nexpected: {expected_run:?}\nactual:   {actual_res:?}"
        );
    }
}

/// Executes a test function inside a subprocess to guarantee 0 SIGSEGV, 0 hardware faults.
fn run_in_subprocess(test_name: &str) {
    let exe = std::env::current_exe().expect("current_exe");
    let out = Command::new(exe)
        .args(["--exact", "--nocapture", test_name])
        .env(SUBPROC_ENV, "1")
        .output()
        .expect("failed to spawn subprocess");
    assert!(
        out.status.success(),
        "Subprocess failed with status {:?}:\nStdout: {}\nStderr: {}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

// =========================================================================
// Area 1: Non-standard Induction Variables
// =========================================================================

#[test]
fn test_iv_decreasing_stride_2() {
    let src = r#"
        let a = [10, 20, 30, 40, 50, 60, 70, 80, 90];
        let sum = 0;
        for (let i = 8; i >= 0; i -= 2) {
            sum += a[i];
        }
        sum;
    "#;
    assert_matrix_parity(src, "Decreasing loop with stride 2: i = 8; i >= 0; i -= 2");
}

#[test]
fn test_iv_decreasing_stride_3() {
    let src = r#"
        let a = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let sum = 0;
        for (let i = 9; i > 0; i -= 3) {
            sum += a[i];
        }
        sum;
    "#;
    assert_matrix_parity(src, "Decreasing loop with stride 3: i = 9; i > 0; i -= 3");
}

#[test]
fn test_iv_decreasing_nonzero_limit() {
    let src = r#"
        let a = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20];
        let sum = 0;
        for (let i = 20; i > 12; i -= 1) {
            sum += a[i];
        }
        sum;
    "#;
    assert_matrix_parity(src, "Decreasing loop with nonzero limit: i = 20; i > 12; i -= 1");
}

#[test]
fn test_iv_negative_step_loop_safe_deopt() {
    // Loop with negative step accessing negative indices must fail closed to interpreter
    let src = r#"
        let a = [10, 20, 30];
        let sum = 0;
        for (let i = 0; i > -4; i--) {
            sum += a[i];
        }
        sum;
    "#;
    assert_deopt_safety(src, "Negative step loop indexing negative indices");
}

#[test]
fn test_iv_large_stride_skipping() {
    let src = r#"
        let a = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100];
        let sum = 0;
        for (let i = 0; i < 10; i += 4) {
            sum += a[i];
        }
        sum;
    "#;
    assert_matrix_parity(src, "Large stride skipping: i = 0; i < 10; i += 4");
}

#[test]
fn test_iv_step_exceeds_limit() {
    let src = r#"
        let a = [10, 20, 30, 40, 50];
        let sum = 0;
        for (let i = 0; i < 5; i += 10) {
            sum += a[i];
        }
        sum;
    "#;
    assert_matrix_parity(src, "Step exceeds limit: executes exactly once");
}

#[test]
fn test_iv_dual_arrays_interleaved_strides() {
    let src = r#"
        let a = [10, 20, 30, 40, 50, 60];
        let b = [100, 200, 300, 400, 500, 600];
        let sum = 0;
        for (let i = 0; i < 6; i += 2) {
            sum += (a[i] + b[i]) >>> 1;
        }
        sum;
    "#;
    assert_matrix_parity(src, "Dual arrays interleaved strides with ushr");
}

// =========================================================================
// Area 2: BCE Edge Cases
// =========================================================================

#[test]
fn test_bce_statically_empty_i0_gt_limit() {
    let src = r#"
        let a = [10, 20, 30];
        let sum = 0;
        for (let i = 5; i < 2; i++) {
            sum += a[i];
        }
        sum;
    "#;
    assert_matrix_parity(src, "Statically empty loop: i0 (5) > limit (2)");
}

#[test]
fn test_bce_statically_empty_i0_eq_limit() {
    let src = r#"
        let a = [10, 20, 30];
        let sum = 0;
        for (let i = 3; i < 3; i++) {
            sum += a[i];
        }
        sum;
    "#;
    assert_matrix_parity(src, "Statically empty loop: i0 (3) == limit (3)");
}

#[test]
fn test_bce_empty_array_zero_limit() {
    let src = r#"
        let a = [];
        let sum = 0;
        for (let i = 0; i < 0; i++) {
            sum += a[i];
        }
        sum;
    "#;
    assert_matrix_parity(src, "Empty array with zero limit: a = []; i < 0");
}

#[test]
fn test_bce_empty_array_attempt_read() {
    let src = r#"
        let a = [];
        let sum = 0;
        for (let i = 0; i < 1; i++) {
            sum += a[i];
        }
        sum;
    "#;
    assert_deopt_safety(src, "Empty array read attempt: deopt to undefined");
}

#[test]
fn test_bce_large_bound_i32_max_with_break() {
    let src = r#"
        let a = [10, 20, 30, 40, 50];
        let sum = 0;
        for (let i = 0; i < 2147483647; i++) {
            if (i >= 5) break;
            sum += a[i];
        }
        sum;
    "#;
    assert_matrix_parity(src, "Large bound i32::MAX with early break guard");
}

#[test]
fn test_bce_off_by_one_le_limit() {
    // Access at i=3 is OOB for array of length 3: must fail closed cleanly
    let src = r#"
        let a = [10, 20, 30];
        let sum = 0;
        for (let i = 0; i <= 3; i++) {
            sum += a[i];
        }
        sum;
    "#;
    assert_deopt_safety(src, "Off-by-one: i <= 3 for array of length 3");
}

#[test]
fn test_bce_off_by_one_offset_access() {
    // Offset i+1 accesses a[3] at i=2: must fail closed cleanly
    let src = r#"
        let a = [10, 20, 30];
        let sum = 0;
        for (let i = 0; i < 3; i++) {
            sum += a[i + 1];
        }
        sum;
    "#;
    assert_deopt_safety(src, "Off-by-one: a[i+1] at i=2 for array of length 3");
}

#[test]
fn test_bce_array_smaller_than_limit() {
    // Array of 2 elements, loop iterates up to 5: must fail closed cleanly
    let src = r#"
        let a = [10, 20];
        let sum = 0;
        for (let i = 0; i < 5; i++) {
            sum += a[i];
        }
        sum;
    "#;
    assert_deopt_safety(src, "Array smaller than loop limit: len 2 < limit 5");
}

#[test]
fn test_bce_dynamic_length_shrink_mid_loop() {
    // Array dynamically shrunk inside loop
    let src = r#"
        let a = [10, 20, 30, 40];
        let sum = 0;
        for (let i = 0; i < 4; i++) {
            if (i === 2) {
                a.length = 1;
            }
            sum += a[i];
        }
        sum;
    "#;
    assert_deopt_safety(src, "In-loop dynamic length mutation: a.length = 1");
}

// =========================================================================
// Area 3: Control Flow Complexity
// =========================================================================

#[test]
fn test_control_flow_break_with_shifts() {
    let src = r#"
        let a = [16, 32, 64, 128, 256];
        let sum = 0;
        for (let i = 0; i < 5; i++) {
            if (a[i] === 64) {
                break;
            }
            let shifted = a[i] >>> 1;
            a[i] = shifted;
            sum += a[i];
        }
        sum;
    "#;
    assert_matrix_parity(src, "Early break with shifts on element match");
}

#[test]
fn test_control_flow_break_with_direct_ushr_widening() {
    // Direct ushr widening of sum (i32 -> f64) across an early break edge now widens the
    // loop-carried accumulator cleanly across both Tier-1 CNP and Tier-2 Cranelift.
    let src = r#"
        let a = [16, 32, 64, 128, 256];
        let sum = 0;
        for (let i = 0; i < 5; i++) {
            if (a[i] === 64) {
                break;
            }
            sum += a[i] >>> 1;
        }
        sum;
    "#;
    assert_matrix_parity(src, "Early break with direct ushr widening across edge");
}

#[test]
fn test_control_flow_multiple_breaks() {
    let src = r#"
        let a = [10, 20, 30, 40, 50, 60, 70, 80];
        let sum = 0;
        for (let i = 0; i < 8; i++) {
            if (sum > 50) break;
            if (a[i] === 40) break;
            sum += a[i];
        }
        sum;
    "#;
    assert_matrix_parity(src, "Multiple break conditions in loop");
}

#[test]
fn test_control_flow_continue_skipping_odd() {
    let src = r#"
        let a = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let sum = 0;
        for (let i = 0; i < 10; i++) {
            if (i % 2 !== 0) continue;
            sum += a[i];
        }
        sum;
    "#;
    assert_matrix_parity(src, "Continue statement skipping odd indices");
}

#[test]
fn test_control_flow_continue_with_stores() {
    let src = r#"
        let a = [0, 0, 0, 0, 0, 0];
        for (let i = 0; i < 6; i++) {
            if (i === 3) continue;
            a[i] = (i + 1) * 10;
        }
        a[0] + a[1] + a[2] + a[3] + a[4] + a[5];
    "#;
    assert_matrix_parity(src, "Continue with in-loop array stores");
}

#[test]
fn test_control_flow_nested_loops_inner_break() {
    let src = r#"
        let a = [1, 2, 3];
        let b = [10, 20, 30];
        let sum = 0;
        for (let i = 0; i < 3; i++) {
            for (let j = 0; j < 3; j++) {
                if (j === 2) break;
                sum += a[i] * b[j];
            }
        }
        sum;
    "#;
    assert_matrix_parity(src, "Nested loop with inner break");
}

#[test]
fn test_control_flow_ternary_and_logical_diamond() {
    let src = r#"
        let a = [10, 20, 30, 40, 50];
        let sum = 0;
        for (let i = 0; i < 5; i++) {
            let weight = (i % 2 === 0 && a[i] > 15) ? 2 : 1;
            sum += a[i] * weight;
        }
        sum;
    "#;
    assert_matrix_parity(src, "Ternary and short-circuit condition inside loop");
}

// =========================================================================
// Area 4: Memory Bounds Safety
// =========================================================================

#[test]
fn test_memory_bounds_oob_read_past_end() {
    let src = "let a = [1, 2, 3]; a[10];";
    assert_deopt_safety(src, "OOB read past end: a[10]");
}

#[test]
fn test_memory_bounds_oob_read_negative() {
    let src = "let a = [1, 2, 3]; a[-1];";
    assert_deopt_safety(src, "OOB read negative: a[-1]");
}

#[test]
fn test_memory_bounds_oob_store_past_end() {
    let src = "let a = [1, 2, 3]; a[10] = 42; a[10];";
    assert_deopt_safety(src, "OOB store past end: a[10] = 42");
}

#[test]
fn test_memory_bounds_oob_store_negative() {
    let src = "let a = [1, 2, 3]; a[-5] = 99; a[-5];";
    assert_deopt_safety(src, "OOB store negative: a[-5] = 99");
}

#[test]
fn test_memory_bounds_huge_index_read() {
    let src = "let a = [10, 20]; a[65536];";
    assert_deopt_safety(src, "Huge index read: a[65536]");
}

#[test]
fn test_memory_bounds_huge_index_store() {
    let src = "let a = [10, 20]; a[65536] = 999; a[65536];";
    assert_deopt_safety(src, "Huge index store: a[65536] = 999");
}

#[test]
fn test_memory_bounds_interleaved_inbounds_and_oob_stores() {
    let src = r#"
        let a = [1, 2, 3, 4];
        a[0] = 100;
        a[1] = 200;
        a[10] = 300;
        a[0] + a[1];
    "#;
    assert_deopt_safety(src, "Interleaved in-bounds and OOB stores");
}

// =========================================================================
// Area 5: Receiver Safety (Poisoned Receivers)
// =========================================================================

#[test]
fn test_receiver_null_read() {
    let src = "let a = null; a[0];";
    assert_deopt_safety(src, "Null receiver read: null[0]");
}

#[test]
fn test_receiver_null_store() {
    let src = "let a = null; a[0] = 10; a;";
    assert_deopt_safety(src, "Null receiver store: null[0] = 10");
}

#[test]
fn test_receiver_undefined_read() {
    let src = "let a = undefined; a[0];";
    assert_deopt_safety(src, "Undefined receiver read: undefined[0]");
}

#[test]
fn test_receiver_undefined_store() {
    let src = "let a = undefined; a[0] = 10; a;";
    assert_deopt_safety(src, "Undefined receiver store: undefined[0] = 10");
}

#[test]
fn test_receiver_number_read() {
    let src = "let a = 123.45; a[0];";
    assert_deopt_safety(src, "Number primitive receiver read: 123.45[0]");
}

#[test]
fn test_receiver_number_store() {
    let src = "let a = 999; a[0] = 1; a;";
    assert_deopt_safety(src, "Number primitive receiver store: 999[0] = 1");
}

#[test]
fn test_receiver_boolean_read() {
    let src = "let a = true; a[0];";
    assert_deopt_safety(src, "Boolean primitive receiver read: true[0]");
}

#[test]
fn test_receiver_boolean_store() {
    let src = "let a = false; a[0] = 1; a;";
    assert_deopt_safety(src, "Boolean primitive receiver store: false[0] = 1");
}

#[test]
fn test_receiver_object_shape_mismatch_read() {
    let src = "let a = { x: 10, y: 20 }; a[0];";
    assert_deopt_safety(src, "Plain object shape mismatch read");
}

#[test]
fn test_receiver_object_shape_mismatch_store() {
    let src = "let a = { x: 10, y: 20 }; a[0] = 42; a;";
    assert_deopt_safety(src, "Plain object shape mismatch store");
}

// =========================================================================
// Area 6: Subprocess Isolation (Hardware Fault & SIGSEGV Verification)
// =========================================================================

#[test]
fn test_subproc_adversarial_oob_and_poison_suite() {
    if std::env::var(SUBPROC_ENV).is_ok() {
        // Run internal tests under isolation
        test_memory_bounds_huge_index_read();
        test_memory_bounds_huge_index_store();
        test_receiver_null_read();
        test_receiver_null_store();
        test_receiver_undefined_read();
        test_receiver_undefined_store();
        test_receiver_number_read();
        test_receiver_number_store();
        test_receiver_boolean_read();
        test_receiver_boolean_store();
        test_bce_off_by_one_le_limit();
        test_bce_array_smaller_than_limit();
        return;
    }
    run_in_subprocess("test_subproc_adversarial_oob_and_poison_suite");
}
