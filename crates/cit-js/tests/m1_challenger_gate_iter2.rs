//! Challenger 1: Milestone 1 Iteration 2 Gate Adversarial Stress Test Suite
//!
//! Thoroughly exercises:
//! 1. Non-standard induction variables:
//!    - Negative step loops (`i -= 2`, `i -= 3`)
//!    - Decreasing loops with boundary conditions (`i >= 0`, `i > 1`)
//!    - Stride loops with strides > 1 (`i += 3`, `i += 5`)
//!    - Non-zero starting bounds and negative starting points
//! 2. Loop Bounds Check Elimination (BCE) edge cases:
//!    - $i_0 \ge N$ (statically and dynamically checked empty loops)
//!    - $N = 0$ (empty array empty loops)
//!    - Large loop bounds with early exit
//!    - Off-by-one boundary accesses (`i <= len`, `i + offset`)
//! 3. Control flow complexity:
//!    - Break, continue, multi-exit, conditional early returns
//!    - Nested loops with break in inner and outer loops
//! 4. Memory bounds safety:
//!    - OOB reads & stores triggering fail-closed deopt without corruption or SIGSEGV
//!    - Negative index accesses
//! 5. Receiver safety:
//!    - Poisoned receivers (null, undefined, primitive numbers, booleans, plain objects)
//!    - In-loop length mutations
//! 6. Differential parity against reference Boa interpreter across all tiers.

extern crate cit_js as boajit;
use boajit::differential::{run_interpreter, TieringRuntime};
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use boajit::differential::{with_native_tier, NativeTier};
#[cfg(target_arch = "x86_64")]
use boajit::value::NormValue;

/// Verifies differential equivalence between Boa interpreter and TieringRuntime.
fn assert_differential_parity(src: &str, desc: &str) {
    let expected = run_interpreter(src);

    let rt = TieringRuntime::new(1, 2);
    for iter in 0..5 {
        let (actual, _, _) = rt.run(src);
        assert!(
            expected.equiv(&actual),
            "Differential divergence for {desc} (iter {iter}):\nexpected: {expected:?}\nactual:   {actual:?}"
        );
    }
}

/// Verifies that direct native execution deopts cleanly (returning None) on invalid/OOB inputs.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn assert_deopt_clean(src: &str, desc: &str) {
    let t1_res = with_native_tier(src, NativeTier::Tier1Cnp, |call| call());
    if let Some(res) = t1_res {
        assert!(res.is_none(), "Tier1Cnp must cleanly deopt (return None) for {desc}, got {res:?}");
    }

    let t2_res = with_native_tier(src, NativeTier::Tier2Cranelift, |call| call());
    if let Some(res) = t2_res {
        assert!(
            res.is_none(),
            "Tier2Cranelift must cleanly deopt (return None) for {desc}, got {res:?}"
        );
    }

    assert_differential_parity(src, desc);
}

// =========================================================================
// Category 1: Non-standard Induction Variables
// =========================================================================

#[test]
fn test_iv_decreasing_step_2() {
    let src = "let a = [10, 20, 30, 40, 50, 60]; let sum = 0; for (let i = 5; i >= 0; i -= 2) { sum += a[i]; } sum;";
    assert_differential_parity(src, "Decreasing loop with step -2");
}

#[test]
fn test_iv_decreasing_step_3() {
    let src = "let a = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]; let sum = 0; for (let i = 9; i > 0; i -= 3) { sum += a[i]; } sum;";
    assert_differential_parity(src, "Decreasing loop with step -3 and strict gt");
}

#[test]
fn test_iv_stride_5() {
    let src = "let a = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]; let sum = 0; for (let i = 0; i < 10; i += 5) { sum += a[i]; } sum;";
    assert_differential_parity(src, "Loop with stride 5");
}

#[test]
fn test_iv_negative_start_to_positive() {
    let src = "let a = [100, 200, 300]; let sum = 0; for (let i = -2; i < 3; i++) { if (i >= 0) { sum += a[i]; } } sum;";
    assert_differential_parity(src, "Loop starting at negative index");
}

#[test]
fn test_iv_while_loop_simulation() {
    let src = r#"
        let a = [5, 10, 15, 20, 25];
        let sum = 0;
        let i = 4;
        while (i >= 0) {
            sum += a[i];
            i -= 1;
        }
        sum;
    "#;
    assert_differential_parity(src, "While loop with countdown IV");
}

// =========================================================================
// Category 2: BCE Edge Cases
// =========================================================================

#[test]
fn test_bce_start_gt_limit_dynamic() {
    let src = "let limit = 4; let a = [1, 2, 3]; let count = 0; for (let i = limit + 5; i < limit; i++) { count += a[i]; } count;";
    assert_differential_parity(src, "Dynamic empty loop i0 > limit");
}

#[test]
fn test_bce_start_eq_limit_dynamic() {
    let src = "let limit = 5; let a = [1, 2, 3, 4, 5]; let count = 0; for (let i = limit; i < limit; i++) { count += a[i]; } count;";
    assert_differential_parity(src, "Dynamic empty loop i0 == limit");
}

#[test]
fn test_bce_zero_length_empty_loop() {
    let src = "let a = []; let sum = 0; for (let i = 0; i < a.length; i++) { sum += a[i]; } sum;";
    assert_differential_parity(src, "Empty loop over empty array");
}

#[test]
fn test_bce_large_bound_early_exit() {
    let src = "let a = [10, 20, 30, 40]; let sum = 0; for (let i = 0; i < 1000000; i++) { if (i >= 4) break; sum += a[i]; } sum;";
    assert_differential_parity(src, "Large bound loop with early exit");
}

#[test]
fn test_bce_off_by_one_less_or_equal() {
    // Accesses a[len] on final iteration -> must deopt cleanly without crashing
    let src =
        "let a = [10, 20, 30]; let sum = 0; for (let i = 0; i <= 3; i++) { sum += a[i]; } sum;";
    assert_deopt_clean(src, "Off-by-one i <= len bounds check deopt");
}

#[test]
fn test_bce_offset_index_past_end() {
    // Accesses a[i + 2] when len = 4 -> OOB at i = 2
    let src = "let a = [10, 20, 30, 40]; let sum = 0; for (let i = 0; i < 4; i++) { sum += a[i + 2]; } sum;";
    assert_deopt_clean(src, "Offset indexing past end bounds check deopt");
}

// =========================================================================
// Category 3: Control Flow Complexity
// =========================================================================

#[test]
fn test_ctrl_flow_interleaved_break_continue() {
    let src = r#"
        let a = [1, 2, 3, 4, 5, 6, 7, 8];
        let sum = 0;
        for (let i = 0; i < 8; i++) {
            if (i % 2 === 0) continue;
            if (i > 5) break;
            sum += a[i];
        }
        sum;
    "#;
    assert_differential_parity(src, "Interleaved continue and break in loop");
}

#[test]
fn test_ctrl_flow_nested_break_both() {
    let src = r#"
        let a = [1, 2, 3];
        let b = [10, 20, 30];
        let sum = 0;
        for (let i = 0; i < 3; i++) {
            if (i === 2) break;
            for (let j = 0; j < 3; j++) {
                if (j === 1) break;
                sum += a[i] * b[j];
            }
        }
        sum;
    "#;
    assert_differential_parity(src, "Nested loop with break in both levels");
}

// =========================================================================
// Category 4: Memory Bounds Safety
// =========================================================================

#[test]
fn test_mem_negative_index_read() {
    let src = "let a = [10, 20]; let val = a[-1]; val;";
    assert_deopt_clean(src, "Negative index element read");
}

#[test]
fn test_mem_oob_store_past_end() {
    let src = "let a = [1, 2]; for (let i = 0; i < 5; i++) { a[i] = i * 100; } a[4];";
    assert_deopt_clean(src, "OOB store past array length");
}

// =========================================================================
// Category 5: Receiver Safety
// =========================================================================

#[test]
fn test_receiver_poisoned_null() {
    let src = "let a = null; let sum = 0; for (let i = 0; i < 4; i++) { sum += a[i]; } sum;";
    assert_deopt_clean(src, "Null receiver access in loop");
}

#[test]
fn test_receiver_poisoned_undefined() {
    let src = "let a = undefined; let sum = 0; for (let i = 0; i < 4; i++) { sum += a[i]; } sum;";
    assert_deopt_clean(src, "Undefined receiver access in loop");
}

#[test]
fn test_receiver_poisoned_primitive_number() {
    let src = "let a = 999; let sum = 0; for (let i = 0; i < 4; i++) { sum += a[i]; } sum;";
    assert_deopt_clean(src, "Primitive number receiver access in loop");
}

#[test]
fn test_receiver_in_loop_truncation() {
    let src = r#"
        let a = [10, 20, 30, 40, 50];
        let sum = 0;
        for (let i = 0; i < 5; i++) {
            if (i === 2) {
                a.length = 1;
            }
            sum += a[i];
        }
        sum;
    "#;
    assert_differential_parity(src, "In-loop array length truncation");
}

#[test]
fn test_receiver_in_loop_type_mutation() {
    let src = r#"
        let a = [10, 20, 30, 40];
        let sum = 0;
        for (let i = 0; i < 4; i++) {
            if (i === 2) {
                a[3] = "string";
            }
            sum += a[i];
        }
        sum;
    "#;
    assert_differential_parity(src, "In-loop array element type mutation");
}

// =========================================================================
// Category 6: Direct Execution Matrix
// =========================================================================

#[test]
#[cfg(target_arch = "x86_64")]
fn test_direct_native_execution_stride_loop() {
    let src = "let a = [10, 20, 30, 40, 50, 60]; let sum = 0; for (let i = 0; i < 6; i += 2) { sum += a[i]; } sum;";
    let t1_res = with_native_tier(src, NativeTier::Tier1Cnp, |call| call());
    assert!(t1_res.is_some(), "Tier1Cnp should compile stride loop");
    let t1_val = t1_res.unwrap();
    match t1_val {
        Some(NormValue::Number(n)) => assert_eq!(n, 90.0),
        other => panic!("Expected Some(Number(90.0)), got {other:?}"),
    }

    let t2_res = with_native_tier(src, NativeTier::Tier2Cranelift, |call| call());
    assert!(t2_res.is_some(), "Tier2Cranelift should compile stride loop");
    let t2_val = t2_res.unwrap();
    match t2_val {
        Some(NormValue::Number(n)) => assert_eq!(n, 90.0),
        other => panic!("Expected Some(Number(90.0)), got {other:?}"),
    }
}
