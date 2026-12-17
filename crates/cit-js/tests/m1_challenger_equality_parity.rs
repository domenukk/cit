//! Challenger strict/loose equality and relational differential parity tests.

//! Challenger empirical verification suite for Milestone 1:
//! - Benchmark workload admission (06_binary_tree.js and 07_hash_map.js) to Tier2Optimized
//! - Float modulo (ModF64) differential parity across Tier 0, Tier 1, and Tier 2
//! - Null/Undefined representation and equality differential parity
//! - Decoupled ModF64 and GC Alloc safepoint stress testing

extern crate cit_js as boajit;
use boajit::differential::{run_interpreter, TieringRuntime};
#[cfg(target_arch = "x86_64")]
use boajit::differential::{with_native_tier, NativeTier};
use boajit::value::{NormValue, RunResult};

#[test]
fn test_dynamic_val_strict_equality_with_numbers() {
    let cases = [
        ("var o = { a: undefined, b: 0 }; o.a === o.b;", false),
        ("var o = { a: undefined, b: 0 }; o.a !== o.b;", true),
        ("var o = { a: undefined, b: 0 }; o.a == o.b;", false),
        ("var o = { a: undefined, b: 0 }; o.a <= o.b;", false),
        ("var o = { a: null, b: 0 }; o.a === o.b;", false),
        ("var o = { a: null, b: 0 }; o.a !== o.b;", true),
        ("var o = { a: null, b: 0 }; o.a == o.b;", false),
        ("var o = { a: null, b: 0 }; o.a <= o.b;", true),
        ("var o = { a: null, b: 5e-324 }; o.a === o.b;", false),
        ("var o = { a: null, b: 5e-324 }; o.a !== o.b;", true),
        ("var o = { a: null, b: 5e-324 }; o.a == o.b;", false),
        ("var o = { a: 0, b: undefined }; o.a === o.b;", false),
        ("var o = { a: 0, b: undefined }; o.a !== o.b;", true),
        ("var o = { a: 10, b: null }; o.a === o.b;", false),
        ("var o = { a: 10, b: null }; o.a !== o.b;", true),
    ];

    let rt = TieringRuntime::new(1, 2);
    for &(src, expected_bool) in &cases {
        let oracle_res = run_interpreter(src);
        match oracle_res {
            RunResult::Value(NormValue::Bool(b)) => {
                assert_eq!(
                    b, expected_bool,
                    "Oracle mismatch for '{}': expected {}, got {}",
                    src, expected_bool, b
                );
            }
            other => panic!("Oracle expected Bool, got {:?}", other),
        }

        // Test Tier 1 CNP
        #[cfg(target_arch = "x86_64")]
        {
            let t1_res = with_native_tier(src, NativeTier::Tier1Cnp, |call| call());
            if let Some(Some(NormValue::Bool(b))) = t1_res {
                assert_eq!(b, expected_bool, "Tier 1 CNP mismatch for '{}'", src);
            }
        }

        // Test production TieringRuntime
        for _ in 0..4 {
            let (res, _deopt, _tier) = rt.run(src);
            match res {
                RunResult::Value(NormValue::Bool(b)) => {
                    assert_eq!(
                        b, expected_bool,
                        "TieringRuntime mismatch for '{}': expected {}, got {}",
                        src, expected_bool, b
                    );
                }
                other => panic!("TieringRuntime expected Bool, got {:?}", other),
            }
        }
    }
}

#[test]
fn test_adversarial_bool_number_strict_equality_across_tiers() {
    let cases = [
        ("function f(a, b) { return a === b; } f(0, false);", false),
        ("function f(a, b) { return a === b; } f(-0, false);", false),
        ("function f(a, b) { return a === b; } f(1, true);", false),
        ("function f(a, b) { return a === b; } f(true, 1);", false),
        ("function f(a, b) { return a === b; } f(false, 0);", false),
        ("function f(a, b) { return a === b; } f(false, -0);", false),
        ("function f(a, b) { return a === b; } f(0.0, false);", false),
        ("function f(a, b) { return a === b; } f(1.0, true);", false),
        ("function f(a, b) { return a !== b; } f(0, false);", true),
        ("function f(a, b) { return a !== b; } f(1, true);", true),
        ("function f(a, b) { return a !== b; } f(true, 1);", true),
        ("function f(a, b) { return a !== b; } f(false, 0);", true),
        ("function check(x) { return x === 0; } check(false);", false),
        ("function check(x) { return x === 1; } check(true);", false),
    ];

    let rt = TieringRuntime::new(1, 2);
    for &(src, expected_bool) in &cases {
        let oracle_res = run_interpreter(src);
        let oracle_bool = match oracle_res {
            RunResult::Value(NormValue::Bool(b)) => b,
            other => panic!("Oracle expected Bool for '{}', got {:?}", src, other),
        };
        assert_eq!(oracle_bool, expected_bool, "Oracle sanity check failed for '{}'", src);

        // Test Tier 1 CNP: must be non-vacuous (admitted and executed without deopt)
        #[cfg(target_arch = "x86_64")]
        {
            let t1_res = with_native_tier(src, NativeTier::Tier1Cnp, |call| call());
            assert!(t1_res.is_some(), "Tier 1 must admit test case '{}'", src);
            let t1_val = t1_res.unwrap().expect("Tier 1 must not deopt for scalar bool vs number");
            match t1_val {
                NormValue::Bool(b) => {
                    assert_eq!(
                        b, expected_bool,
                        "Tier 1 CNP divergence on '{}': expected {}, got {}",
                        src, expected_bool, b
                    );
                }
                other => panic!("Tier 1 returned non-bool for '{}': {:?}", src, other),
            }
        }

        // Test Tier 2 Cranelift: must be non-vacuous (admitted and executed without deopt)
        #[cfg(target_arch = "x86_64")]
        {
            let t2_res = with_native_tier(src, NativeTier::Tier2Cranelift, |call| call());
            assert!(t2_res.is_some(), "Tier 2 must admit test case '{}'", src);
            let t2_val = t2_res.unwrap().expect("Tier 2 must not deopt for scalar bool vs number");
            match t2_val {
                NormValue::Bool(b) => {
                    assert_eq!(
                        b, expected_bool,
                        "Tier 2 Cranelift divergence on '{}': expected {}, got {}",
                        src, expected_bool, b
                    );
                }
                other => panic!("Tier 2 returned non-bool for '{}': {:?}", src, other),
            }
        }

        // Test production TieringRuntime across iterations
        for iter in 0..5 {
            let (res, deopt, _tier) = rt.run(src);
            assert!(!deopt, "TieringRuntime must not deopt on iter {} for '{}'", iter, src);
            match res {
                RunResult::Value(NormValue::Bool(b)) => {
                    assert_eq!(
                        b, expected_bool,
                        "TieringRuntime mismatch on iter {} for '{}': expected {}, got {}",
                        iter, src, expected_bool, b
                    );
                }
                other => panic!(
                    "TieringRuntime expected Bool on iter {} for '{}', got {:?}",
                    iter, src, other
                ),
            }
        }
    }
}

#[test]
fn test_adversarial_heap_val_relational_fail_closed() {
    let cases = [
        ("var o = { a: 0, b: \"1\" }; o.a < o.b;", true),
        ("var o = { a: 0, b: \"1\" }; o.a <= o.b;", true),
        ("var o = { a: 1, b: \"0\" }; o.a > o.b;", true),
        ("var o = { a: 1, b: \"0\" }; o.a >= o.b;", true),
        ("var o = { a: null, b: \"1\" }; o.a < o.b;", true),
        ("var o = { a: \"1\", b: 0 }; o.a > o.b;", true),
        ("var o = { a: \"1\", b: 0 }; o.a >= o.b;", true),
        ("var o = { a: \"0\", b: 1 }; o.a < o.b;", true),
        ("var o = { a: \"0\", b: 1 }; o.a <= o.b;", true),
    ];

    let rt = TieringRuntime::new(1, 2);
    for &(src, expected_bool) in &cases {
        let oracle_res = run_interpreter(src);
        let oracle_bool = match oracle_res {
            RunResult::Value(NormValue::Bool(b)) => b,
            other => panic!("Oracle expected Bool for '{}', got {:?}", src, other),
        };
        assert_eq!(oracle_bool, expected_bool, "Oracle sanity check failed for '{}'", src);

        // Test Tier 1 CNP: must either fail closed (None / bail) or return correct value (never false!)
        #[cfg(target_arch = "x86_64")]
        {
            let t1_res = with_native_tier(src, NativeTier::Tier1Cnp, |call| call());
            if let Some(Some(NormValue::Bool(b))) = t1_res {
                assert_eq!(
                    b, expected_bool,
                    "Tier 1 CNP produced wrong value on '{}': expected {}, got {}",
                    src, expected_bool, b
                );
            }
        }

        // Test TieringRuntime: must match interpreter oracle across iterations
        for iter in 0..5 {
            let (res, _deopt, _tier) = rt.run(src);
            match res {
                RunResult::Value(NormValue::Bool(b)) => {
                    assert_eq!(
                        b, expected_bool,
                        "TieringRuntime mismatch on iter {} for '{}': expected {}, got {}",
                        iter, src, expected_bool, b
                    );
                }
                other => panic!(
                    "TieringRuntime expected Bool on iter {} for '{}', got {:?}",
                    iter, src, other
                ),
            }
        }
    }
}

// ---- Dynamic Val vs Scalar strict equality fail-closed parity (Defect D) ----

#[test]
fn test_dynamic_val_scalar_strict_equality_fail_closed() {
    let cases = [
        // 8 adversarial test cases from Defect D discovery
        ("var arr = [ 'hello', 0 ]; arr[1] === 0;", true),
        ("var arr = [ 'hello', 0 ]; arr[1] !== 0;", false),
        ("var arr = [ 'hello', 1 ]; arr[1] === 1;", true),
        ("var arr = [ 'hello', 1 ]; arr[1] !== 1;", false),
        ("var arr = [ 'hello', true ]; arr[1] === true;", true),
        ("var arr = [ 'hello', true ]; arr[1] !== true;", false),
        ("var arr = [ 'hello', 1.5 ]; arr[1] === 1.5;", true),
        ("var arr = [ 'hello', 1.5 ]; arr[1] !== 1.5;", false),
        // Symmetric reverse-operand cases
        ("var arr = [ 'hello', 0 ]; 0 === arr[1];", true),
        ("var arr = [ 'hello', 0 ]; 0 !== arr[1];", false),
        ("var arr = [ 'hello', 1 ]; 1 === arr[1];", true),
        ("var arr = [ 'hello', 1 ]; 1 !== arr[1];", false),
        ("var arr = [ 'hello', true ]; true === arr[1];", true),
        ("var arr = [ 'hello', true ]; true !== arr[1];", false),
        ("var arr = [ 'hello', 1.5 ]; 1.5 === arr[1];", true),
        ("var arr = [ 'hello', 1.5 ]; 1.5 !== arr[1];", false),
    ];

    let rt = TieringRuntime::new(1, 2);
    for &(src, expected_bool) in &cases {
        let oracle_res = run_interpreter(src);
        let oracle_bool = match oracle_res {
            RunResult::Value(NormValue::Bool(b)) => b,
            other => panic!("Oracle expected Bool for '{}', got {:?}", src, other),
        };
        assert_eq!(oracle_bool, expected_bool, "Oracle sanity check failed for '{}'", src);

        // Test Tier 1 CNP: must fail closed (None / bail) or return correct value
        #[cfg(target_arch = "x86_64")]
        {
            let t1_res = with_native_tier(src, NativeTier::Tier1Cnp, |call| call());
            if let Some(Some(NormValue::Bool(b))) = t1_res {
                assert_eq!(
                    b, expected_bool,
                    "Tier 1 CNP produced wrong value on '{}': expected {}, got {}",
                    src, expected_bool, b
                );
            }
        }

        // Test Tier 2 Cranelift: must fail closed (unsupported / bail) or return correct value
        #[cfg(target_arch = "x86_64")]
        {
            let t2_res = with_native_tier(src, NativeTier::Tier2Cranelift, |call| call());
            if let Some(Some(NormValue::Bool(b))) = t2_res {
                assert_eq!(
                    b, expected_bool,
                    "Tier 2 Cranelift produced wrong value on '{}': expected {}, got {}",
                    src, expected_bool, b
                );
            }
        }

        // Test production TieringRuntime across multiple warmup iterations
        for iter in 0..6 {
            let (res, _deopt, _tier) = rt.run(src);
            match res {
                RunResult::Value(NormValue::Bool(b)) => {
                    assert_eq!(
                        b, expected_bool,
                        "TieringRuntime mismatch on iter {} for '{}': expected {}, got {}",
                        iter, src, expected_bool, b
                    );
                }
                other => panic!(
                    "TieringRuntime expected Bool on iter {} for '{}', got {:?}",
                    iter, src, other
                ),
            }
        }
    }
}

// ---- Defect E: Polymorphic Store into Specialized Array Fail-Closed Parity ----

#[test]
fn test_specialized_i32_array_store_fail_closed_parity() {
    let cases = [
        // Storing null into specialized i32 array
        ("var a = [1, 2, 3]; a[1] = null; a[1] === null;", true),
        ("var a = [1, 2, 3]; a[1] = null; a[1] === 0;", false),
        // Storing undefined into specialized i32 array
        ("var a = [1, 2, 3]; a[1] = undefined; a[1] === undefined;", true),
        ("var a = [1, 2, 3]; a[1] = undefined; a[1] === 0;", false),
        // Storing bool into specialized i32 array
        ("var a = [1, 2, 3]; a[1] = true; a[1] === true;", true),
        ("var a = [1, 2, 3]; a[1] = true; a[1] === 1;", false),
        ("var a = [1, 2, 3]; a[1] = false; a[1] === false;", true),
        ("var a = [1, 2, 3]; a[1] = false; a[1] === 0;", false),
        // Storing dynamic IrType::Val into specialized i32 array
        ("var pool = [null, 1]; var a = [1, 2, 3]; a[1] = pool[0]; a[1] === null;", true),
        ("var pool = [undefined, 1]; var a = [1, 2, 3]; a[1] = pool[0]; a[1] === undefined;", true),
        ("var pool = [true, 1]; var a = [1, 2, 3]; a[1] = pool[0]; a[1] === true;", true),
        // Storing object / string Ptr into specialized i32 array
        ("var o = {x: 1}; var a = [1, 2, 3]; a[1] = o; a[1].x === 1;", true),
        ("var a = [1, 2, 3]; a[1] = 'hello'; a[1] === 'hello';", true),
        // Non-integer f64 into specialized i32 array
        ("var a = [1, 2, 3]; a[1] = 2.5; a[1] === 2.5;", true),
    ];

    let rt = TieringRuntime::new(1, 2);
    for &(src, expected_bool) in &cases {
        let oracle_res = run_interpreter(src);
        let oracle_bool = match oracle_res {
            RunResult::Value(NormValue::Bool(b)) => b,
            other => panic!("Oracle expected Bool for '{}', got {:?}", src, other),
        };
        assert_eq!(oracle_bool, expected_bool, "Oracle sanity check failed for '{}'", src);

        // Test Tier 1 CNP: must fail closed (None / bail) or return correct value
        #[cfg(target_arch = "x86_64")]
        {
            let t1_res = with_native_tier(src, NativeTier::Tier1Cnp, |call| call());
            if let Some(Some(NormValue::Bool(b))) = t1_res {
                assert_eq!(
                    b, expected_bool,
                    "Tier 1 CNP produced wrong value on '{}': expected {}, got {}",
                    src, expected_bool, b
                );
            }
        }

        // Test Tier 2 Cranelift: must fail closed (unsupported / bail) or return correct value
        #[cfg(target_arch = "x86_64")]
        {
            let t2_res = with_native_tier(src, NativeTier::Tier2Cranelift, |call| call());
            if let Some(Some(NormValue::Bool(b))) = t2_res {
                assert_eq!(
                    b, expected_bool,
                    "Tier 2 Cranelift produced wrong value on '{}': expected {}, got {}",
                    src, expected_bool, b
                );
            }
        }

        // Test production TieringRuntime across multiple warmup iterations
        for iter in 0..6 {
            let (res, _deopt, _tier) = rt.run(src);
            match res {
                RunResult::Value(NormValue::Bool(b)) => {
                    assert_eq!(
                        b, expected_bool,
                        "TieringRuntime mismatch on iter {} for '{}': expected {}, got {}",
                        iter, src, expected_bool, b
                    );
                }
                other => panic!(
                    "TieringRuntime expected Bool on iter {} for '{}', got {:?}",
                    iter, src, other
                ),
            }
        }
    }
}

#[test]
fn test_specialized_f64_array_store_fail_closed_parity() {
    let cases = [
        // Storing null into specialized f64 array
        ("var a = [1.5, 2.5]; a[0] = null; a[0] === null;", true),
        ("var a = [1.5, 2.5]; a[0] = null; a[0] === 0;", false),
        // Storing undefined into specialized f64 array
        ("var a = [1.5, 2.5]; a[0] = undefined; a[0] === undefined;", true),
        // Storing bool into specialized f64 array
        ("var a = [1.5, 2.5]; a[0] = true; a[0] === true;", true),
        ("var a = [1.5, 2.5]; a[0] = true; a[0] === 1;", false),
        ("var a = [1.5, 2.5]; a[0] = false; a[0] === false;", true),
        ("var a = [1.5, 2.5]; a[0] = false; a[0] === 0;", false),
        // Storing dynamic IrType::Val into specialized f64 array
        ("var pool = [null, 1.5]; var a = [1.5, 2.5]; a[0] = pool[0]; a[0] === null;", true),
        (
            "var pool = [undefined, 1.5]; var a = [1.5, 2.5]; a[0] = pool[0]; a[0] === undefined;",
            true,
        ),
        ("var pool = [true, 1.5]; var a = [1.5, 2.5]; a[0] = pool[0]; a[0] === true;", true),
        // Storing object / string Ptr into specialized f64 array
        ("var o = {x: 1}; var a = [1.5, 2.5]; a[0] = o; a[0].x === 1;", true),
        ("var a = [1.5, 2.5]; a[0] = 'hello'; a[0] === 'hello';", true),
    ];

    let rt = TieringRuntime::new(1, 2);
    for &(src, expected_bool) in &cases {
        let oracle_res = run_interpreter(src);
        let oracle_bool = match oracle_res {
            RunResult::Value(NormValue::Bool(b)) => b,
            other => panic!("Oracle expected Bool for '{}', got {:?}", src, other),
        };
        assert_eq!(oracle_bool, expected_bool, "Oracle sanity check failed for '{}'", src);

        #[cfg(target_arch = "x86_64")]
        {
            let t1_res = with_native_tier(src, NativeTier::Tier1Cnp, |call| call());
            if let Some(Some(NormValue::Bool(b))) = t1_res {
                assert_eq!(
                    b, expected_bool,
                    "Tier 1 CNP produced wrong value on '{}': expected {}, got {}",
                    src, expected_bool, b
                );
            }
        }

        #[cfg(target_arch = "x86_64")]
        {
            let t2_res = with_native_tier(src, NativeTier::Tier2Cranelift, |call| call());
            if let Some(Some(NormValue::Bool(b))) = t2_res {
                assert_eq!(
                    b, expected_bool,
                    "Tier 2 Cranelift produced wrong value on '{}': expected {}, got {}",
                    src, expected_bool, b
                );
            }
        }

        for iter in 0..6 {
            let (res, _deopt, _tier) = rt.run(src);
            match res {
                RunResult::Value(NormValue::Bool(b)) => {
                    assert_eq!(
                        b, expected_bool,
                        "TieringRuntime mismatch on iter {} for '{}': expected {}, got {}",
                        iter, src, expected_bool, b
                    );
                }
                other => panic!(
                    "TieringRuntime expected Bool on iter {} for '{}', got {:?}",
                    iter, src, other
                ),
            }
        }
    }
}

#[test]
fn test_specialized_bool_array_store_fail_closed_parity() {
    let cases = [
        // Storing null into specialized bool array
        ("var a = [true, false]; a[0] = null; a[0] === null;", true),
        // Storing undefined into specialized bool array
        ("var a = [true, false]; a[0] = undefined; a[0] === undefined;", true),
        // Storing integer 0 / 1 into specialized bool array
        ("var a = [true, false]; a[0] = 0; a[0] === 0;", true),
        ("var a = [true, false]; a[0] = 0; a[0] === false;", false),
        ("var a = [true, false]; a[0] = 1; a[0] === 1;", true),
        ("var a = [true, false]; a[0] = 1; a[0] === true;", false),
        // Storing float into specialized bool array
        ("var a = [true, false]; a[0] = 1.5; a[0] === 1.5;", true),
        // Storing dynamic IrType::Val into specialized bool array
        ("var pool = [null, true]; var a = [true, false]; a[0] = pool[0]; a[0] === null;", true),
        ("var pool = [0, true]; var a = [true, false]; a[0] = pool[0]; a[0] === 0;", true),
        // Storing object / string Ptr into specialized bool array
        ("var o = {x: 1}; var a = [true, false]; a[0] = o; a[0].x === 1;", true),
        ("var a = [true, false]; a[0] = 'hello'; a[0] === 'hello';", true),
    ];

    let rt = TieringRuntime::new(1, 2);
    for &(src, expected_bool) in &cases {
        let oracle_res = run_interpreter(src);
        let oracle_bool = match oracle_res {
            RunResult::Value(NormValue::Bool(b)) => b,
            other => panic!("Oracle expected Bool for '{}', got {:?}", src, other),
        };
        assert_eq!(oracle_bool, expected_bool, "Oracle sanity check failed for '{}'", src);

        #[cfg(target_arch = "x86_64")]
        {
            let t1_res = with_native_tier(src, NativeTier::Tier1Cnp, |call| call());
            if let Some(Some(NormValue::Bool(b))) = t1_res {
                assert_eq!(
                    b, expected_bool,
                    "Tier 1 CNP produced wrong value on '{}': expected {}, got {}",
                    src, expected_bool, b
                );
            }
        }

        #[cfg(target_arch = "x86_64")]
        {
            let t2_res = with_native_tier(src, NativeTier::Tier2Cranelift, |call| call());
            if let Some(Some(NormValue::Bool(b))) = t2_res {
                assert_eq!(
                    b, expected_bool,
                    "Tier 2 Cranelift produced wrong value on '{}': expected {}, got {}",
                    src, expected_bool, b
                );
            }
        }

        for iter in 0..6 {
            let (res, _deopt, _tier) = rt.run(src);
            match res {
                RunResult::Value(NormValue::Bool(b)) => {
                    assert_eq!(
                        b, expected_bool,
                        "TieringRuntime mismatch on iter {} for '{}': expected {}, got {}",
                        iter, src, expected_bool, b
                    );
                }
                other => panic!(
                    "TieringRuntime expected Bool on iter {} for '{}', got {:?}",
                    iter, src, other
                ),
            }
        }
    }
}

#[test]
fn test_specialized_array_polymorphic_store_bitmask_parity() {
    const SCRIPT: &str = r#"
var a0 = [1, 2, 3]; a0[1] = null;
var a1 = [1, 2, 3]; a1[1] = undefined;
var a2 = [1, 2, 3]; a2[1] = true;
var a3 = [1.5, 2.5]; a3[0] = null;
var a4 = [1.5, 2.5]; a4[0] = true;
var a5 = [true, false]; a5[0] = 0;
var a6 = [true, false]; a6[0] = null;
var a7 = [true, false]; a7[0] = 1.5;
var mask = 0;
if (a0[1] === null) { mask = mask + 1; }
if (a1[1] === undefined) { mask = mask + 2; }
if (a2[1] === true) { mask = mask + 4; }
if (a3[0] === null) { mask = mask + 8; }
if (a4[0] === true) { mask = mask + 16; }
if (a5[0] === 0) { mask = mask + 32; }
if (a6[0] === null) { mask = mask + 64; }
if (a7[0] === 1.5) { mask = mask + 128; }
mask;
"#;
    let rt = TieringRuntime::new(1, 2);
    for iter in 0..6 {
        let (res, _deopt, _tier) = rt.run(SCRIPT);
        let n = match res {
            RunResult::Value(NormValue::Number(n)) => n,
            other => panic!("Iteration {} expected Number, got {:?}", iter, other),
        };
        assert_eq!(
            n, 255.0,
            "Specialized array polymorphic store bitmask mismatch on iter {}: expected 255, got {}",
            iter, n
        );
    }
}

#[test]
fn test_benchmark_15_generators_iterators_admission() {
    let src = std::fs::read_to_string("benches/js_suite/15_generators_iterators.js")
        .expect("15_generators_iterators.js benchmark file must exist");

    let expected = match run_interpreter(&src) {
        RunResult::Value(NormValue::Number(n)) => n,
        other => panic!("Interpreter expected Number, got {:?}", other),
    };
    assert_eq!(expected, 134626800.0);

    let runtime = TieringRuntime::new(1, 2);
    for iter in 0..5 {
        let (res, deopt, tier) = runtime.run(&src);
        assert!(!deopt, "15_generators_iterators.js must not deopt on iteration {}", iter);
        match res {
            RunResult::Value(NormValue::Number(n)) => {
                assert_eq!(
                    n, expected,
                    "Mismatch on iteration {} (tier {:?}): expected {}, got {}",
                    iter, tier, expected, n
                );
            }
            other => panic!("Iteration {} expected Number, got {:?}", iter, other),
        }
    }
}
