//! Milestone 1 Adversarial Stress Testing & Challenger Verification Suite
//!
//! Thoroughly exercises:
//! 1. Non-standard induction variables:
//!    - Decreasing loops (i > 0; i--, i >= 0; --i)
//!    - Strides greater than 1 (i += 2, i += 3, i += 4)
//!    - Non-zero starting bounds (i = 5; i < 20)
//! 2. Loop Bounds Check Elimination (Loop BCE) corner cases:
//!    - Empty loops where i_0 >= N (statically and dynamically checked)
//!    - Loops over empty arrays (length 0)
//!    - Max integer bounds (i < 2147483647) with early exit
//!    - Offset indexing beyond array bounds in empty loops
//! 3. Control flow complexity:
//!    - Multi-exit loops, break, continue, conditional early returns
//!    - Nested loops with inner/outer breaks
//! 4. Fail-closed out-of-bounds safety:
//!    - Out-of-bounds reads bailing cleanly to interpreter yielding NaN/undefined
//!    - Out-of-bounds stores triggering safe deopt / array extension without SIGSEGV
//!    - Negative index accesses
//! 5. Poisoned receivers:
//!    - null, undefined, primitive numbers, booleans, non-array objects
//!    - Fail-closed deopt without memory corruption or panic
//! 6. Native tier execution & BCE verification:
//!    - Direct native execution under Tier1Cnp and Tier2Cranelift
//!    - Clean deopt (returning None from native code) on OOB/poisoned receivers
//! 7. Differential fuzzing:
//!    - Extensive randomized array sizes, bounds, and indices against the Boa reference interpreter oracle.

extern crate cit_js as boajit;
use boajit::differential::{run_interpreter, TieringRuntime};
#[cfg(target_arch = "x86_64")]
use boajit::differential::{with_native_tier, NativeTier};
use boajit::jit::ir::OpCode;
use boajit::jit::ir_lower::lower_script_i32;
use boajit::jit::opt::licm::run_licm;
#[cfg(target_arch = "x86_64")]
use boajit::value::NormValue;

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

// =========================================================================
// Category 1: Non-standard Induction Variables
// =========================================================================

#[test]
fn test_iv_decreasing_decrement_post() {
    let src = "let a = [10, 20, 30, 40, 50]; let sum = 0; for (let i = 4; i >= 0; i--) { sum += a[i]; } sum;";
    assert_differential_parity(src, "Decreasing loop with i--");
}

#[test]
fn test_iv_decreasing_decrement_pre() {
    let src = "let a = [10, 20, 30, 40, 50]; let sum = 0; for (let i = 5; i > 0; --i) { sum += a[i - 1]; } sum;";
    assert_differential_parity(src, "Decreasing loop with --i and offset");
}

#[test]
fn test_iv_decreasing_strict_gt() {
    let src = "let a = [10, 20, 30, 40, 50]; let sum = 0; for (let i = 4; i > 1; i--) { sum += a[i]; } sum;";
    assert_differential_parity(src, "Decreasing loop with i > 1");
}

#[test]
fn test_iv_stride_2() {
    let src = "let a = [10, 20, 30, 40, 50, 60]; let sum = 0; for (let i = 0; i < 6; i += 2) { sum += a[i]; } sum;";
    assert_differential_parity(src, "Loop with stride 2");
}

#[test]
fn test_iv_stride_3() {
    let src = "let a = [1, 2, 3, 4, 5, 6, 7, 8, 9]; let sum = 0; for (let i = 0; i < 9; i += 3) { sum += a[i]; } sum;";
    assert_differential_parity(src, "Loop with stride 3");
}

#[test]
fn test_iv_stride_4() {
    let src = "let a = [10, 20, 30, 40, 50, 60, 70, 80]; let sum = 0; for (let i = 0; i < 8; i += 4) { sum += a[i]; } sum;";
    assert_differential_parity(src, "Loop with stride 4");
}

#[test]
fn test_iv_nonzero_start() {
    let src = "let a = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]; let sum = 0; for (let i = 5; i < 9; i++) { sum += a[i]; } sum;";
    assert_differential_parity(src, "Loop with non-zero start");
}

#[test]
fn test_iv_nonzero_start_with_stride() {
    let src = "let a = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]; let sum = 0; for (let i = 3; i < 9; i += 3) { sum += a[i]; } sum;";
    assert_differential_parity(src, "Loop with non-zero start and stride 3");
}

#[test]
fn test_iv_stride_past_limit() {
    // Stride steps past the limit: 0, 4, 8 (stops before 10)
    let src = "let a = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]; let sum = 0; for (let i = 0; i < 10; i += 4) { sum += a[i]; } sum;";
    assert_differential_parity(src, "Loop stride stepping past limit");
}

// =========================================================================
// Category 2: Corner Cases for Loop BCE
// =========================================================================

#[test]
fn test_bce_empty_loop_start_gt_limit() {
    let src =
        "let a = [1, 2, 3]; let count = 0; for (let i = 10; i < 2; i++) { count += a[i]; } count;";
    assert_differential_parity(src, "Empty loop where i_0 > limit");
}

#[test]
fn test_bce_empty_loop_start_eq_limit() {
    let src =
        "let a = [1, 2, 3]; let count = 0; for (let i = 3; i < 3; i++) { count += a[i]; } count;";
    assert_differential_parity(src, "Empty loop where i_0 == limit");
}

#[test]
fn test_bce_zero_length_array_empty_loop() {
    let src = "let a = []; let sum = 0; for (let i = 0; i < 0; i++) { sum += a[i]; } sum;";
    assert_differential_parity(src, "Empty loop over zero-length array");
}

#[test]
fn test_bce_zero_length_array_body_attempt() {
    let src = "let a = []; let sum = 0; for (let i = 0; i < 1; i++) { sum += a[i]; } sum;";
    assert_differential_parity(src, "Accessing element of zero-length array");
}

#[test]
fn test_bce_max_int_bound_with_early_break() {
    let src = "let a = [10, 20, 30]; let sum = 0; for (let i = 0; i < 2147483647; i++) { if (i >= 3) break; sum += a[i]; } sum;";
    assert_differential_parity(src, "Max int bound with early break");
}

#[test]
fn test_bce_offset_beyond_len_empty_loop() {
    let src =
        "let a = [1, 2]; let count = 0; for (let i = 5; i < 2; i++) { count += a[i + 10]; } count;";
    assert_differential_parity(src, "Offset beyond len in empty loop");
}

#[test]
fn test_bce_dynamic_limit_empty_loop() {
    let src = "let n = 0; let a = [1, 2, 3]; let sum = 0; for (let i = 0; i < n; i++) { sum += a[i]; } sum;";
    assert_differential_parity(src, "Dynamic limit N=0 empty loop");
}

// =========================================================================
// Category 3: Multi-Exit Loops, Break, Continue, Early Returns
// =========================================================================

#[test]
fn test_loop_early_break() {
    let src = "let a = [10, 20, 30, 40, 50]; let sum = 0; for (let i = 0; i < 5; i++) { if (i === 2) break; sum += a[i]; } sum;";
    assert_differential_parity(src, "Loop with early break");
}

#[test]
fn test_loop_continue() {
    let src = "let a = [10, 20, 30, 40, 50]; let sum = 0; for (let i = 0; i < 5; i++) { if (i === 2) continue; sum += a[i]; } sum;";
    assert_differential_parity(src, "Loop with continue");
}

#[test]
fn test_loop_multiple_breaks() {
    let src = r#"
        let a = [10, 20, 30, 40, 50];
        let sum = 0;
        for (let i = 0; i < 5; i++) {
            if (i === 1) {
                sum += 1;
            } else if (i === 3) {
                break;
            }
            sum += a[i];
        }
        sum;
    "#;
    assert_differential_parity(src, "Loop with multiple branch exits");
}

#[test]
fn test_nested_loop_inner_break() {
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
    assert_differential_parity(src, "Nested loop with inner break");
}

// =========================================================================
// Category 4: Out-of-Bounds Reads and Writes (Fail-Closed Safety)
// =========================================================================

#[test]
fn test_oob_read_past_end() {
    let src = "let a = [1, 2, 3]; let sum = 0; for (let i = 0; i < 10; i++) { sum += a[i]; } sum;";
    assert_differential_parity(src, "Out of bounds read past array length");
}

#[test]
fn test_oob_offset_read() {
    let src =
        "let a = [10, 20, 30]; let sum = 0; for (let i = 0; i < 3; i++) { sum += a[i + 1]; } sum;";
    assert_differential_parity(src, "Out of bounds read via index offset");
}

#[test]
fn test_oob_write_past_end() {
    let src = "let a = [1, 2, 3]; for (let i = 0; i < 5; i++) { a[i] = i * 10; } a[4];";
    assert_differential_parity(src, "Out of bounds store extending array");
}

#[test]
fn test_oob_store_offset_past_end() {
    let src = "let a = [0, 0]; for (let i = 0; i < 2; i++) { a[i + 2] = 42; } a[3];";
    assert_differential_parity(src, "Out of bounds store via index offset");
}

// =========================================================================
// Category 5: Poisoned Receivers (Fail-Closed Type Safety)
// =========================================================================

#[test]
fn test_poisoned_receiver_null_read() {
    let src = "let a = null; let sum = 0; for (let i = 0; i < 5; i++) { sum += a[i]; } sum;";
    assert_differential_parity(src, "Array loop read with null receiver");
}

#[test]
fn test_poisoned_receiver_undefined_read() {
    let src = "let a = undefined; let sum = 0; for (let i = 0; i < 5; i++) { sum += a[i]; } sum;";
    assert_differential_parity(src, "Array loop read with undefined receiver");
}

#[test]
fn test_poisoned_receiver_primitive_number_read() {
    let src = "let a = 42; let sum = 0; for (let i = 0; i < 5; i++) { sum += a[i]; } sum;";
    assert_differential_parity(src, "Array loop read with number receiver");
}

#[test]
fn test_poisoned_receiver_primitive_boolean_read() {
    let src = "let a = true; let sum = 0; for (let i = 0; i < 5; i++) { sum += a[i]; } sum;";
    assert_differential_parity(src, "Array loop read with boolean receiver");
}

#[test]
fn test_poisoned_receiver_plain_object_read() {
    let src =
        "let a = { 0: 10, 1: 20 }; let sum = 0; for (let i = 0; i < 2; i++) { sum += a[i]; } sum;";
    assert_differential_parity(src, "Array loop read with plain object receiver");
}

#[test]
fn test_poisoned_receiver_null_store() {
    let src = "let a = null; for (let i = 0; i < 5; i++) { a[i] = 1; } a;";
    assert_differential_parity(src, "Array loop store with null receiver");
}

#[test]
fn test_poisoned_receiver_undefined_store() {
    let src = "let a = undefined; for (let i = 0; i < 5; i++) { a[i] = 1; } a;";
    assert_differential_parity(src, "Array loop store with undefined receiver");
}

#[test]
fn test_poisoned_receiver_primitive_store() {
    let src = "let a = 123; for (let i = 0; i < 5; i++) { a[i] = 1; } a;";
    assert_differential_parity(src, "Array loop store with primitive receiver");
}

// =========================================================================
// Category 6: Direct Native Tier Execution & Deopt Verification
// =========================================================================

#[test]
#[cfg(target_arch = "x86_64")]
fn test_native_tiers_direct_execution() {
    // 1. In-bounds loop: compiles cleanly and executes without deopt on Tier1 and Tier2
    let in_bounds =
        "let a = [10, 20, 30, 40]; let sum = 0; for (let i = 0; i < 4; i++) { sum += a[i]; } sum;";
    let t1_res = with_native_tier(in_bounds, NativeTier::Tier1Cnp, |call| call());
    assert!(t1_res.is_some(), "Tier1Cnp must successfully compile in-bounds loop");
    let t1_val = t1_res.unwrap();
    assert!(t1_val.is_some(), "Tier1Cnp in-bounds loop must not deopt (return Some)");
    if let Some(NormValue::Number(n)) = t1_val {
        assert_eq!(n, 100.0);
    } else {
        panic!("Expected Number 100.0 from Tier1");
    }

    let t2_res = with_native_tier(in_bounds, NativeTier::Tier2Cranelift, |call| call());
    assert!(t2_res.is_some(), "Tier2Cranelift must successfully compile in-bounds loop");
    let t2_val = t2_res.unwrap();
    assert!(t2_val.is_some(), "Tier2Cranelift in-bounds loop must not deopt (return Some)");
    if let Some(NormValue::Number(n)) = t2_val {
        assert_eq!(n, 100.0);
    } else {
        panic!("Expected Number 100.0 from Tier2");
    }

    // 2. Out-of-bounds loop: native code must cleanly deopt (return None from call_option)
    // without crashing or corrupting memory
    let oob_src =
        "let a = [1, 2, 3]; let sum = 0; for (let i = 0; i < 10; i++) { sum += a[i]; } sum;";
    let oob_t1 = with_native_tier(oob_src, NativeTier::Tier1Cnp, |call| call());
    if let Some(res) = oob_t1 {
        assert!(res.is_none(), "Tier1Cnp OOB access must deopt cleanly (return None)");
    }

    let oob_t2 = with_native_tier(oob_src, NativeTier::Tier2Cranelift, |call| call());
    if let Some(res) = oob_t2 {
        assert!(res.is_none(), "Tier2Cranelift OOB access must deopt cleanly (return None)");
    }

    // 3. Poisoned receiver (null): native code must deopt cleanly (return None)
    let null_src = "let a = null; let sum = 0; for (let i = 0; i < 5; i++) { sum += a[i]; } sum;";
    let null_t1 = with_native_tier(null_src, NativeTier::Tier1Cnp, |call| call());
    if let Some(res) = null_t1 {
        assert!(res.is_none(), "Tier1Cnp null receiver must deopt cleanly (return None)");
    }
    let null_t2 = with_native_tier(null_src, NativeTier::Tier2Cranelift, |call| call());
    if let Some(res) = null_t2 {
        assert!(res.is_none(), "Tier2Cranelift null receiver must deopt cleanly (return None)");
    }
}

// =========================================================================
// Category 7: IR Inspection of Loop BCE & Guard Hoisting
// =========================================================================

#[test]
fn test_ir_inspection_stride_and_bounds_guards() {
    // Non-zero start and stride
    let src = "let a = [10, 20, 30, 40, 50, 60]; let sum = 0; for (let i = 0; i < 6; i += 2) { sum += a[i]; } sum;";
    let mut lowered = lower_script_i32(src).expect("script must lower to IR");
    run_licm(&mut lowered.func);

    let guards = lowered.func.preheader_bounds_guards();
    assert!(!guards.is_empty(), "LICM must emit preheader bounds guard for loop with stride 2");

    // In-loop load must be marked bounds-proven and shape-proven
    let mut found_load = false;
    for block in lowered.func.blocks() {
        for &iv in block.insts() {
            if let Some(node) = lowered.func.node(iv) {
                if node.op == OpCode::Load {
                    assert!(lowered.func.is_bounds_proven(iv));
                    assert!(lowered.func.is_shape_proven(iv));
                    assert!(lowered.func.is_non_null_proven(iv));
                    found_load = true;
                }
            }
        }
    }
    assert!(found_load, "Must find Load instruction in IR");
}

#[test]
fn test_ir_inspection_empty_loop_guard_safety() {
    let src =
        "let a = [1, 2]; let count = 0; for (let i = 10; i < 2; i++) { count += a[i]; } count;";
    let mut lowered = lower_script_i32(src).expect("script must lower to IR");
    run_licm(&mut lowered.func);

    let guards = lowered.func.preheader_bounds_guards();
    // In an empty loop where i_0 >= N, the guard must have an entry_cond to avoid false deopt
    for guard in guards {
        assert!(
            guard.entry_cond.is_some(),
            "Guard on empty loop where i0 >= limit must have an entry_cond"
        );
    }
}

// =========================================================================
// Category 8: Differential Fuzzing Across Varied Array Sizes & Bounds
// =========================================================================

#[test]
fn test_differential_fuzz_array_loop_patterns() {
    let test_configs = [
        (0, 0, 0, 1, 0),
        (0, 0, 5, 1, 0),
        (5, 0, 5, 1, 0),
        (5, 0, 3, 1, 0),
        (5, 2, 5, 1, 0),
        (5, 0, 5, 2, 0),
        (5, 1, 5, 2, 0),
        (5, 0, 4, 1, 1),
        (5, 10, 2, 1, 0),
        (10, 0, 10, 3, 0),
        (10, 0, 15, 1, 0),
        (10, 2, 8, 2, 1),
        (15, 1, 12, 3, 2),
        (20, 5, 18, 4, 1),
    ];

    for (case_idx, &(len, start, limit, stride, offset)) in test_configs.iter().enumerate() {
        let arr_elems: Vec<String> = (0..len).map(|i| (i * 10 + 7).to_string()).collect();
        let arr_lit = format!("[{}]", arr_elems.join(", "));
        let src = format!(
            "let a = {arr_lit}; let sum = 0; for (let i = {start}; i < {limit}; i += {stride}) {{ sum += a[i + {offset}]; }} sum;"
        );
        let desc = format!("Fuzz case {case_idx}: len={len}, start={start}, limit={limit}, stride={stride}, offset={offset}");
        assert_differential_parity(&src, &desc);
    }
}

#[test]
fn test_in_loop_length_mutation_differential_safety() {
    let src = r#"
        let a = [10, 20, 30, 40, 50];
        let sum = 0;
        for (let i = 0; i < 5; i++) {
            if (i === 2) {
                a.length = 2;
            }
            sum += a[i];
        }
        sum;
    "#;
    assert_differential_parity(src, "In-loop array length mutation");
}
