//! Challenger 2: Milestone 1 Iteration 2 Gate Stress Test Suite
//!
//! Empirically stress-tests the remediation of the x86_64 register clobber defect
//! (`UshrI32`, `ModF64`, `F64ToInt32`, `RCX`/`RDI`/caller-saved register invalidation)
//! and invariant base pin caching under high register pressure.
//!
//! Validates:
//! 1. Reproduction kernel: 0 crashes, 0 SIGSEGV, bit-exact equivalence vs interpreter.
//! 2. Combined bitwise shifts (`>>>`, `>>`, `<<`) with array element loads and stores.
//! 3. Runtime C helper invocations (`%` / `ModF64`, `|0` / `F64ToInt32`) in loop bodies.
//! 4. Multiple distinct array bases (2, 4, 8 bases) within loop bodies.
//! 5. Invariant base pin caching under high register pressure and complex expressions.
//! 6. Subprocess isolation verification for hardware-level signal/crash detection.

extern crate cit_js as boajit;
use boajit::differential::{run_interpreter, with_native_tier, NativeTier, TieringRuntime};
use boajit::value::RunResult;
use std::process::Command;

const SUBPROC_ENV: &str = "BOAJIT_CHALLENGER2_SUBPROC";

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
        .env("RUST_BACKTRACE", "1")
        .output()
        .expect("spawn test subprocess");

    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "Subprocess execution failed (status={:?}):\n--- stdout ---\n{}\n--- stderr ---\n{}",
        out.status,
        stdout,
        stderr
    );
}

// =========================================================================
// 1. Primary Reproduction Tests (Task 1)
// =========================================================================

#[test]
fn test_rcx_clobber_ushr_tier1() {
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
    assert_matrix_parity(src, "Primary reproduction kernel: a[i] >>> 1 in loop");
}

#[test]
fn test_rcx_clobber_mod_tier1() {
    let src = r#"
        let a = [10.0, 20.0, 30.0, 40.0, 50.0];
        let sum = 0.0;
        for (let i = 0; i < 5; i++) {
            let m = a[i] % 3.0;
            a[i] = m;
            sum += a[i];
        }
        sum;
    "#;
    assert_matrix_parity(src, "Float modulo kernel: a[i] % 3.0 in loop");
}

#[test]
fn test_rcx_clobber_f64_to_int32_tier1() {
    let src = r#"
        let a = [10.5, 20.5, 30.5, 40.5, 50.5];
        let sum = 0;
        for (let i = 0; i < 5; i++) {
            let int_val = a[i] | 0;
            sum += int_val;
        }
        sum;
    "#;
    assert_matrix_parity(src, "F64ToInt32 kernel: a[i] | 0 in loop");
}

#[test]
fn test_subproc_isolation_reproduction_kernel() {
    if std::env::var(SUBPROC_ENV).is_ok() {
        test_rcx_clobber_ushr_tier1();
        test_rcx_clobber_mod_tier1();
        test_rcx_clobber_f64_to_int32_tier1();
        return;
    }
    run_in_subprocess("test_subproc_isolation_reproduction_kernel");
}

// =========================================================================
// 2. Stress: Bitwise Shifts with Array Element Loads & Stores (Task 3a)
// =========================================================================

#[test]
fn test_stress_chained_shifts_and_loads_stores() {
    // Tests <<, >>, >>> chained in a single expression tree around stores/loads
    let src = r#"
        let a = [64, 128, 256, 512, 1024, 2048, 4096, 8192];
        let sum = 0;
        for (let i = 0; i < 8; i++) {
            let s1 = a[i] >>> 2;
            let s2 = (a[i] << 1) ^ s1;
            let s3 = (s2 >> 1) >>> (i & 3);
            a[i] = s3;
            sum += a[i];
        }
        sum;
    "#;
    assert_matrix_parity(src, "Chained <<, >>, >>> with loads and stores");
}

#[test]
fn test_stress_consecutive_same_index_loads_around_shift() {
    // Exposes RSI / scaled index register forwarding: loads a[i] before and after >>>
    let src = r#"
        let a = [100, 200, 300, 400, 500];
        let sum = 0;
        for (let i = 0; i < 5; i++) {
            let x = a[i];
            let s = x >>> 1;
            let y = a[i];
            let z = a[i];
            sum += x + s + y + z;
        }
        sum;
    "#;
    assert_matrix_parity(src, "Consecutive same-index loads around >>>");
}

#[test]
fn test_stress_shift_counts_from_secondary_array() {
    // Variable shift count read from another array
    let src = r#"
        let vals = [1024, 2048, 4096, 8192, 16384, 32768];
        let shifts = [1, 2, 3, 4, 5, 2];
        let out = [0, 0, 0, 0, 0, 0];
        for (let i = 0; i < 6; i++) {
            out[i] = vals[i] >>> shifts[i];
        }
        out[0] + out[1] + out[2] + out[3] + out[4] + out[5];
    "#;
    assert_matrix_parity(src, "Shift count loaded dynamically from secondary array");
}

#[test]
fn test_stress_shift_boundary_counts() {
    // Shift counts at 0, 1, 31, 32 (wrapped to 0 in JS), 33 (wrapped to 1)
    let src = r#"
        let a = [4294967295, 2147483647, 1073741823, 536870911, 268435455];
        let shift_amts = [0, 1, 31, 32, 33];
        let sum = 0;
        for (let i = 0; i < 5; i++) {
            let res = a[i] >>> shift_amts[i];
            sum += res;
        }
        sum;
    "#;
    assert_matrix_parity(src, "Boundary shift counts: 0, 1, 31, 32, 33");
}

#[test]
fn test_stress_array_swap_with_shifts() {
    // Array ping-pong swap with shifts
    let src = r#"
        let a = [10, 20, 30, 40, 50];
        let b = [100, 200, 300, 400, 500];
        for (let i = 0; i < 5; i++) {
            let tmp = a[i] >>> 1;
            a[i] = b[i] << 1;
            b[i] = tmp;
        }
        a[0] + a[1] + a[2] + a[3] + a[4] + b[0] + b[1] + b[2] + b[3] + b[4];
    "#;
    assert_matrix_parity(src, "Array element swap with alternating shifts");
}

// =========================================================================
// 3. Stress: Float Modulo & F64ToInt32 with Array Accesses (Task 3b)
// =========================================================================

#[test]
fn test_stress_float_modulo_dual_arrays() {
    // Float modulo on two arrays simultaneously
    let src = r#"
        let a = [15.5, 27.25, 43.75, 59.125, 78.5];
        let b = [4.25, 5.5, 6.75, 8.0, 9.25];
        let sum = 0.0;
        for (let i = 0; i < 5; i++) {
            let rem_a = a[i] % 3.0;
            let rem_b = b[i] % 2.5;
            a[i] = rem_a;
            b[i] = rem_b;
            sum += a[i] + b[i];
        }
        sum;
    "#;
    assert_matrix_parity(src, "Float modulo across dual arrays in loop");
}

#[test]
fn test_stress_f64_to_int32_and_dynamic_indexing() {
    // Convert float to int32, then use as index for array lookup
    let src = r#"
        let lut = [100, 200, 300, 400, 500];
        let angles = [0.2, 1.8, 2.4, 3.1, 4.9];
        let sum = 0;
        for (let i = 0; i < 5; i++) {
            let idx = (angles[i] | 0);
            sum += lut[idx];
        }
        sum;
    "#;
    assert_matrix_parity(src, "F64ToInt32 used as dynamic array index in loop");
}

#[test]
fn test_stress_chained_mod_int32_shift_pipeline() {
    // ModF64 -> F64ToInt32 -> UshrI32 pipeline
    let src = r#"
        let a = [105.7, 217.3, 329.9, 441.2, 553.6];
        let sum = 0;
        for (let i = 0; i < 5; i++) {
            let m = a[i] % 23.0;
            let as_int = m | 0;
            let shifted = as_int >>> 1;
            a[i] = shifted;
            sum += a[i];
        }
        sum;
    "#;
    assert_matrix_parity(src, "Chained ModF64 -> F64ToInt32 -> UshrI32 loop pipeline");
}

#[test]
fn test_stress_f64_to_int32_slow_path_special_floats() {
    // NaN, Infinity, out-of-range floats triggering boajit_rt_f64_to_int32 runtime call
    let src = r#"
        let a = [NaN, Infinity, -Infinity, 4294967296.0, -2147483649.0];
        let sum = 0;
        for (let i = 0; i < 5; i++) {
            let val = a[i] | 0;
            a[i] = val;
            sum += a[i];
        }
        sum;
    "#;
    assert_matrix_parity(src, "F64ToInt32 slow-path with special float values");
}

// =========================================================================
// 4. Stress: Multiple Distinct Array Bases (Task 3c)
// =========================================================================

#[test]
fn test_stress_multi_array_two_bases() {
    let src = r#"
        let a = [10, 20, 30, 40];
        let b = [50, 60, 70, 80];
        let sum = 0;
        for (let i = 0; i < 4; i++) {
            sum += (a[i] >>> 1) + (b[i] << 1);
        }
        sum;
    "#;
    assert_matrix_parity(src, "Two array bases in loop body");
}

#[test]
fn test_stress_multi_array_four_bases() {
    let src = r#"
        let a = [10, 20, 30, 40];
        let b = [1, 2, 3, 4];
        let c = [100, 200, 300, 400];
        let d = [0, 0, 0, 0];
        for (let i = 0; i < 4; i++) {
            let v = (a[i] >>> b[i]) + (c[i] >> 2);
            d[i] = v;
        }
        d[0] + d[1] + d[2] + d[3];
    "#;
    assert_matrix_parity(src, "Four array bases in loop body");
}

#[test]
fn test_stress_multi_array_eight_bases() {
    // 8 distinct array bases in a single loop body: tests that invariant pin
    // does not assume RCX persists when multiple distinct bases are dereferenced.
    let src = r#"
        let a1 = [1, 2, 3, 4];
        let a2 = [10, 20, 30, 40];
        let a3 = [100, 200, 300, 400];
        let a4 = [1000, 2000, 3000, 4000];
        let a5 = [2, 4, 6, 8];
        let a6 = [20, 40, 60, 80];
        let a7 = [200, 400, 600, 800];
        let a8 = [0, 0, 0, 0];
        for (let i = 0; i < 4; i++) {
            let sum_in = a1[i] + a2[i] + a3[i] + a4[i] + a5[i] + a6[i] + a7[i];
            a8[i] = sum_in >>> 1;
        }
        a8[0] + a8[1] + a8[2] + a8[3];
    "#;
    assert_matrix_parity(src, "Eight distinct array bases in single loop body");
}

// =========================================================================
// 5. Stress: Invariant Base Pin Under High Register Pressure (Task 3d)
// =========================================================================

#[test]
fn test_stress_high_register_pressure_many_live_locals() {
    // 12 live accumulator variables maintained simultaneously across the loop body
    let src = r#"
        let arr = [100, 200, 300, 400, 500, 600, 700, 800];
        let acc0 = 0, acc1 = 1, acc2 = 2, acc3 = 3, acc4 = 4, acc5 = 5;
        let acc6 = 6, acc7 = 7, acc8 = 8, acc9 = 9, acc10 = 10, acc11 = 11;
        for (let i = 0; i < 8; i++) {
            let val = arr[i] >>> 1;
            acc0 += val;
            acc1 += acc0 ^ val;
            acc2 += acc1 & val;
            acc3 += acc2 | val;
            acc4 += acc3 + val;
            acc5 += acc4 - val;
            acc6 += val * 2;
            acc7 += acc6 ^ acc5;
            acc8 += acc7 & acc4;
            acc9 += acc8 | acc3;
            acc10 += acc9 + acc2;
            acc11 += acc10 - acc1;
            arr[i] = (acc11 >>> 2) | 0;
        }
        acc0 + acc1 + acc2 + acc3 + acc4 + acc5 + acc6 + acc7 + acc8 + acc9 + acc10 + acc11;
    "#;
    assert_matrix_parity(src, "High register pressure with 12 live accumulators");
}

#[test]
fn test_stress_nested_loops_matrix_multiply_shifts() {
    // Nested 3x3 matrix multiplication with unsigned shift accumulation
    let src = r#"
        let a = [1, 2, 3, 4, 5, 6, 7, 8, 9];
        let b = [9, 8, 7, 6, 5, 4, 3, 2, 1];
        let c = [0, 0, 0, 0, 0, 0, 0, 0, 0];
        for (let i = 0; i < 3; i++) {
            for (let j = 0; j < 3; j++) {
                let sum = 0;
                for (let k = 0; k < 3; k++) {
                    let prod = a[i * 3 + k] * b[k * 3 + j];
                    sum += prod >>> 1;
                }
                c[i * 3 + j] = sum;
            }
        }
        c[0] + c[1] + c[2] + c[3] + c[4] + c[5] + c[6] + c[7] + c[8];
    "#;
    assert_matrix_parity(src, "Triply-nested loop matrix multiply with >>> shifts");
}

#[test]
fn test_stress_conditional_base_selection_no_false_pin() {
    // Array base conditionally selected inside loop: verifies dynamic bases do not false-pin
    let src = r#"
        let a = [10, 20, 30, 40];
        let b = [100, 200, 300, 400];
        let sum = 0;
        for (let i = 0; i < 4; i++) {
            let arr = (i % 2 === 0) ? a : b;
            sum += arr[i] >>> 1;
        }
        sum;
    "#;
    assert_deopt_safety(src, "Conditional array base selection in loop");
}

// =========================================================================
// 6. Fail-Closed Deoptimization & Poisoned Input Tests
// =========================================================================

#[test]
fn test_stress_oob_read_with_shifts_fails_closed() {
    let src = r#"
        let a = [10, 20, 30];
        let sum = 0;
        for (let i = 0; i < 6; i++) {
            let s = a[i] >>> 1;
            sum += s;
        }
        sum;
    "#;
    assert_deopt_safety(src, "OOB read past array length with >>> shift");
}

#[test]
fn test_stress_poisoned_null_receiver_with_shifts() {
    let src = r#"
        let a = null;
        let sum = 0;
        for (let i = 0; i < 4; i++) {
            sum += a[i] >>> 1;
        }
        sum;
    "#;
    assert_deopt_safety(src, "Null receiver with >>> shift");
}

#[test]
fn test_defect_float_load_store_elision_clobber() {
    let src = r#"
        let a = [10.5];
        let b = [20.25];
        let sum = a[0] + b[0];
        sum;
    "#;
    assert_matrix_parity(src, "Direct float array addition: a[0] + b[0]");
}
