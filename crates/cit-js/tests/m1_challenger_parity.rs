//! Challenger empirical verification suite for Milestone 1:
//! - Benchmark workload admission (06_binary_tree.js and 07_hash_map.js) to Tier2Optimized
//! - Float modulo (ModF64) differential parity across Tier 0, Tier 1, and Tier 2
//! - Null/Undefined representation and equality differential parity
//! - Decoupled ModF64 and GC Alloc safepoint stress testing

extern crate cit_js as boajit;
use boajit::differential::{run_interpreter, TieringRuntime};
#[cfg(target_arch = "x86_64")]
use boajit::differential::{with_native_tier, NativeTier};
use boajit::jit::hotness::JitTier;
use boajit::value::{NormValue, RunResult};

#[test]
fn test_benchmark_06_binary_tree_tier2_admission() {
    let src = std::fs::read_to_string("benches/js_suite/06_binary_tree.js")
        .expect("06_binary_tree.js benchmark file must exist");

    #[cfg(target_arch = "x86_64")]
    {
        let pub_t2 = boajit::jit::tiering::publish_native_x86(&src, NativeTier::Tier2Cranelift);
        assert!(pub_t2.is_some(), "06_binary_tree.js must publish cleanly on Tier2Cranelift");
    }

    let expected = match run_interpreter(&src) {
        RunResult::Value(NormValue::Number(n)) => n,
        other => panic!("Interpreter expected Number, got {:?}", other),
    };
    assert_eq!(expected, 51116.0);

    let runtime = TieringRuntime::new(1, 2);
    let mut final_tier = JitTier::Tier0Interpreter;
    for iter in 0..5 {
        let (res, deopt, tier) = runtime.run(&src);
        assert!(!deopt, "06_binary_tree.js must not deopt on iteration {}", iter);
        match res {
            RunResult::Value(NormValue::Number(n)) => {
                assert_eq!(
                    n, expected,
                    "Mismatch on iteration {}: expected {}, got {}",
                    iter, expected, n
                );
            }
            other => panic!("Iteration {} expected Number, got {:?}", iter, other),
        }
        final_tier = tier;
    }
    assert_eq!(final_tier, JitTier::Tier2Optimized, "06_binary_tree.js must reach Tier2Optimized");
}

#[test]
fn test_benchmark_07_hash_map_tier2_admission() {
    let src = std::fs::read_to_string("benches/js_suite/07_hash_map.js")
        .expect("07_hash_map.js benchmark file must exist");

    #[cfg(target_arch = "x86_64")]
    {
        let pub_t2 = boajit::jit::tiering::publish_native_x86(&src, NativeTier::Tier2Cranelift);
        assert!(pub_t2.is_some(), "07_hash_map.js must publish cleanly on Tier2Cranelift");
    }

    let expected = match run_interpreter(&src) {
        RunResult::Value(NormValue::Number(n)) => n,
        other => panic!("Interpreter expected Number, got {:?}", other),
    };
    assert_eq!(expected, 199000.0);

    let runtime = TieringRuntime::new(1, 2);
    let mut final_tier = JitTier::Tier0Interpreter;
    for iter in 0..5 {
        let (res, deopt, tier) = runtime.run(&src);
        assert!(!deopt, "07_hash_map.js must not deopt on iteration {}", iter);
        match res {
            RunResult::Value(NormValue::Number(n)) => {
                assert_eq!(
                    n, expected,
                    "Mismatch on iteration {}: expected {}, got {}",
                    iter, expected, n
                );
            }
            other => panic!("Iteration {} expected Number, got {:?}", iter, other),
        }
        final_tier = tier;
    }
    assert_eq!(final_tier, JitTier::Tier2Optimized, "07_hash_map.js must reach Tier2Optimized");
}

#[test]
#[cfg(target_arch = "x86_64")]
fn test_float_modulo_edge_cases_differential_parity() {
    let test_cases: Vec<(f64, f64, &str)> = vec![
        // Standard signs
        (7.5, 2.5, "positive / positive"),
        (-7.5, 2.5, "negative / positive"),
        (7.5, -2.5, "positive / negative"),
        (-7.5, -2.5, "negative / negative"),
        // Fractional remainders
        (5.3, 2.1, "positive fractional"),
        (-5.3, 2.1, "negative fractional"),
        (5.3, -2.1, "positive / negative fractional"),
        (-5.3, -2.1, "negative / negative fractional"),
        // Zeros
        (0.0, 5.0, "+0.0 dividend"),
        (-0.0, 5.0, "-0.0 dividend"),
        (0.0, -5.0, "+0.0 / negative"),
        (-0.0, -5.0, "-0.0 / negative"),
        (5.0, 0.0, "divide by +0.0"),
        (5.0, -0.0, "divide by -0.0"),
        (-5.0, 0.0, "negative divide by +0.0"),
        (-5.0, -0.0, "negative divide by -0.0"),
        (0.0, 0.0, "+0.0 / +0.0"),
        (-0.0, 0.0, "-0.0 / +0.0"),
        // Infinities and NaNs
        (f64::INFINITY, 5.0, "inf % finite"),
        (-f64::INFINITY, 5.0, "-inf % finite"),
        (5.0, f64::INFINITY, "finite % inf"),
        (-5.0, f64::INFINITY, "-finite % inf"),
        (5.0, -f64::INFINITY, "finite % -inf"),
        (f64::NAN, 5.0, "NaN % finite"),
        (5.0, f64::NAN, "finite % NaN"),
        // Precision bounds (> 2^53) where old trunc inline form lost precision
        (1e16, 3.0, "1e16 % 3"),
        (1e16, 7.0, "1e16 % 7"),
        (1e17, 3.0, "1e17 % 3"),
        (1e18, 11.0, "1e18 % 11"),
        (9007199254740993.0, 5.0, "2^53+1 % 5"),
        // Subnormals
        (5e-324, 2e-324, "subnormal % subnormal"),
        (1e-300, 1e-301, "small float % small float"),
        // Integer edge cases lowered to ModF64 (non-power-of-two rhs)
        (100.0, 3.0, "100 % 3"),
        (-100.0, 3.0, "-100 % 3"),
        (100.0, -3.0, "100 % -3"),
        (-100.0, -3.0, "-100 % -3"),
    ];

    for (dividend, divisor, label) in test_cases {
        let src = format!(
            "function f(x, y) {{ return x % y; }} f({}, {});",
            format_f64(dividend),
            format_f64(divisor)
        );

        let interp_res = run_interpreter(&src);
        let expected_f64 = match interp_res {
            RunResult::Value(NormValue::Number(n)) => n,
            other => panic!("Interpreter failed on '{}' ({}): {:?}", src, label, other),
        };

        // Test Tier 1 CNP
        #[cfg(target_arch = "x86_64")]
        {
            let t1_res = with_native_tier(&src, NativeTier::Tier1Cnp, |call| call());
            assert!(t1_res.is_some(), "Tier 1 must admit test case '{}' ({})", src, label);
            let t1_val = t1_res.unwrap().expect("Tier 1 must not deopt");
            match t1_val {
                NormValue::Number(n) => {
                    assert_floats_equivalent(expected_f64, n, "Tier 1 CNP", &src, label);
                }
                other => panic!("Tier 1 returned non-number for {}: {:?}", label, other),
            }
        }

        // Test Tier 2 Cranelift
        #[cfg(target_arch = "x86_64")]
        {
            let t2_res = with_native_tier(&src, NativeTier::Tier2Cranelift, |call| call());
            assert!(t2_res.is_some(), "Tier 2 must admit test case '{}' ({})", src, label);
            let t2_val = t2_res.unwrap().expect("Tier 2 must not deopt");
            match t2_val {
                NormValue::Number(n) => {
                    assert_floats_equivalent(expected_f64, n, "Tier 2 Cranelift", &src, label);
                }
                other => panic!("Tier 2 returned non-number for {}: {:?}", label, other),
            }
        }
    }
}

#[test]
#[cfg(target_arch = "x86_64")]
fn test_float_modulo_random_fuzzing() {
    // Deterministic pseudo-random number generator (LCG)
    let mut state = 0x1234_5678_9ABC_DEF0_u64;
    let mut next_u64 = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        state
    };

    for i in 0..1000 {
        let u1 = next_u64();
        let u2 = next_u64();
        let d1 = (u1 as f64) / ((u64::MAX >> 10) as f64) - 500.0;
        let d2 = ((u2 % 2000) as f64) / 10.0 - 100.0;
        let d2 = if d2 == 0.0 { 1.0 } else { d2 };

        let src = format!("function f(x, y) {{ return x % y; }} f({}, {});", d1, d2);

        let interp_res = run_interpreter(&src);
        let expected_f64 = match interp_res {
            RunResult::Value(NormValue::Number(n)) => n,
            other => panic!("Interpreter failed on iter {} ({}): {:?}", i, src, other),
        };

        #[cfg(target_arch = "x86_64")]
        {
            let t2_res = with_native_tier(&src, NativeTier::Tier2Cranelift, |call| call());
            assert!(t2_res.is_some(), "Tier 2 must admit random case iter {}: {}", i, src);
            let t2_val = t2_res.unwrap().expect("Tier 2 must not deopt");
            match t2_val {
                NormValue::Number(n) => {
                    assert_floats_equivalent(
                        expected_f64,
                        n,
                        "Tier 2 Cranelift",
                        &src,
                        &format!("random iter {}", i),
                    );
                }
                other => panic!("Tier 2 returned non-number on iter {}: {:?}", i, other),
            }
        }
    }
}

fn assert_bool_parity_on_expr(expr: &str, expected_bool: bool) {
    let interp_res = run_interpreter(expr);
    match interp_res {
        RunResult::Value(NormValue::Bool(b)) => {
            assert_eq!(
                b, expected_bool,
                "Interpreter mismatch on '{}': expected {}, got {}",
                expr, expected_bool, b
            );
        }
        other => panic!("Interpreter expected Bool for '{}', got {:?}", expr, other),
    }

    #[cfg(target_arch = "x86_64")]
    {
        let res = with_native_tier(expr, NativeTier::Tier1Cnp, |call| call());
        assert!(res.is_some(), "Tier 1 must admit test case '{}'", expr);
        match res.unwrap() {
            Some(NormValue::Bool(b)) => {
                assert_eq!(
                    b, expected_bool,
                    "Tier 1 mismatch on '{}': expected {}, got {}",
                    expr, expected_bool, b
                );
            }
            other => panic!("Tier 1 expected Some(Bool({})), got {:?}", expected_bool, other),
        }

        let res2 = with_native_tier(expr, NativeTier::Tier2Cranelift, |call| call());
        assert!(res2.is_some(), "Tier 2 Cranelift must admit test case '{}'", expr);
        match res2.unwrap() {
            Some(NormValue::Bool(b)) => {
                assert_eq!(
                    b, expected_bool,
                    "Tier 2 mismatch on '{}': expected {}, got {}",
                    expr, expected_bool, b
                );
            }
            other => panic!("Tier 2 expected Some(Bool({})), got {:?}", expected_bool, other),
        }
    }
}

#[test]
fn test_null_undefined_differential_parity() {
    let test_cases = [
        ("null == undefined", true),
        ("undefined == null", true),
        ("null != undefined", false),
        ("undefined != null", false),
        ("null === undefined", false),
        ("undefined === null", false),
        ("null !== undefined", true),
        ("undefined !== null", true),
        ("null == null", true),
        ("null === null", true),
        ("null != null", false),
        ("null !== null", false),
        ("undefined == undefined", true),
        ("undefined === undefined", true),
        ("undefined != undefined", false),
        ("undefined !== undefined", false),
        ("null == 0", false),
        ("null == 1", false),
        ("null == -1", false),
        ("undefined == 0", false),
        ("undefined == 1", false),
        ("undefined == -1", false),
        ("0 == null", false),
        ("1 == null", false),
        ("0 == undefined", false),
        ("1 == undefined", false),
        ("null === 0", false),
        ("null === 1", false),
        ("undefined === 0", false),
        ("undefined === 1", false),
        ("0 === null", false),
        ("1 === null", false),
        ("null == false", false),
        ("null == true", false),
        ("undefined == false", false),
        ("undefined == true", false),
        ("false == null", false),
        ("true == null", false),
        ("function f(x) { return x == null; } f(null);", true),
        ("function f(x) { return x == null; } f(undefined);", true),
        ("function f(x) { return x == null; } f(0);", false),
        ("function f(x) { return x == null; } f(1);", false),
        ("function f(x) { return x === null; } f(null);", true),
        ("function f(x) { return x === null; } f(undefined);", false),
        ("function f(x) { return x === null; } f(0);", false),
        ("function f(x) { return x === undefined; } f(undefined);", true),
        ("function f(x) { return x === undefined; } f(null);", false),
        ("function f(x) { return x === undefined; } f(0);", false),
    ];

    for (expr, expected_bool) in test_cases {
        assert_bool_parity_on_expr(expr, expected_bool);
    }
}

#[test]
#[cfg(target_arch = "x86_64")]
fn test_dynamic_cmp_strict_val_in_tier2_cranelift() {
    let cases = [
        ("var o = { a: null, b: null }; o.a === o.b;", true),
        ("var o = { a: null, b: undefined }; o.a === o.b;", false),
        ("var o = { a: undefined, b: undefined }; o.a === o.b;", true),
        ("var o = { a: 1, b: 1 }; o.a === o.b;", true),
        ("var o = { a: 1, b: 2 }; o.a === o.b;", false),
    ];
    for (script, expected) in cases {
        #[cfg(target_arch = "x86_64")]
        {
            let pub_t2 =
                boajit::jit::tiering::publish_native_x86(script, NativeTier::Tier2Cranelift);
            assert!(pub_t2.is_some(), "Cranelift must compile '{}'", script);
            let res = with_native_tier(script, NativeTier::Tier2Cranelift, |call| call());
            assert!(res.is_some(), "Tier 2 must admit '{}'", script);
            match res.unwrap() {
                Some(NormValue::Bool(b)) => {
                    assert_eq!(b, expected, "Mismatch on '{}': expected {}", script, expected);
                }
                other => panic!("Expected Some(Bool({})), got {:?}", expected, other),
            }
        }
    }
}

#[test]
fn test_implicit_undefined_handling_across_tiers() {
    // 1. Loose equality against null for empty return (undefined == null -> true)
    let src_loose = r#"
function emptyFn() { return; }
function checkLoose() {
    var u = emptyFn();
    return u == null;
}
checkLoose();
"#;
    let expected_loose = match run_interpreter(src_loose) {
        RunResult::Value(NormValue::Bool(b)) => b,
        other => panic!("Expected bool, got {:?}", other),
    };
    assert!(expected_loose);

    #[cfg(target_arch = "x86_64")]
    {
        let t1_res = with_native_tier(src_loose, NativeTier::Tier1Cnp, |call| call())
            .expect("Tier 1 must admit checkLoose")
            .expect("Tier 1 must not deopt");
        assert!(t1_res.equiv(&NormValue::Bool(true)));

        let t2_res = with_native_tier(src_loose, NativeTier::Tier2Cranelift, |call| call())
            .expect("Tier 2 must admit checkLoose")
            .expect("Tier 2 must not deopt");
        assert!(t2_res.equiv(&NormValue::Bool(true)));
    }

    // 2. Strict equality against null for empty return (undefined === null -> false)
    let src_strict = r#"
function emptyFn() { return; }
function checkStrict() {
    var u = emptyFn();
    return u === null;
}
checkStrict();
"#;
    let expected_strict = match run_interpreter(src_strict) {
        RunResult::Value(NormValue::Bool(b)) => b,
        other => panic!("Expected bool, got {:?}", other),
    };
    assert!(!expected_strict);

    #[cfg(target_arch = "x86_64")]
    {
        let t1_res = with_native_tier(src_strict, NativeTier::Tier1Cnp, |call| call())
            .expect("Tier 1 must admit checkStrict")
            .expect("Tier 1 must not deopt");
        assert!(t1_res.equiv(&NormValue::Bool(false)));

        let t2_res = with_native_tier(src_strict, NativeTier::Tier2Cranelift, |call| call())
            .expect("Tier 2 must admit checkStrict")
            .expect("Tier 2 must not deopt");
        assert!(t2_res.equiv(&NormValue::Bool(false)));
    }

    // 3. Implicit undefined passed as parameter
    let src_param = r#"
function emptyFn() { return; }
function checkParam(x) {
    return x == null;
}
function run() {
    return checkParam(emptyFn());
}
run();
"#;
    let expected_param = match run_interpreter(src_param) {
        RunResult::Value(NormValue::Bool(b)) => b,
        other => panic!("Expected bool, got {:?}", other),
    };
    assert!(expected_param);

    #[cfg(target_arch = "x86_64")]
    {
        let t1_res = with_native_tier(src_param, NativeTier::Tier1Cnp, |call| call())
            .expect("Tier 1 must admit checkParam")
            .expect("Tier 1 must not deopt");
        assert!(t1_res.equiv(&NormValue::Bool(true)));

        let t2_res = with_native_tier(src_param, NativeTier::Tier2Cranelift, |call| call())
            .expect("Tier 2 must admit checkParam")
            .expect("Tier 2 must not deopt");
        assert!(t2_res.equiv(&NormValue::Bool(true)));
    }
}

#[test]
#[cfg(target_arch = "x86_64")]
fn test_modf64_gc_decoupling_stress() {
    let src = r#"
function benchModAlloc(n) {
    var sum = 0.0;
    for (var i = 0; i < n; i = i + 1) {
        var obj = { val: (i * 2.5) % 7.3, next: null };
        sum = sum + obj.val;
    }
    return sum;
}
benchModAlloc(250);
"#;

    let expected = match run_interpreter(src) {
        RunResult::Value(NormValue::Number(n)) => n,
        other => panic!("Interpreter expected Number, got {:?}", other),
    };

    #[cfg(target_arch = "x86_64")]
    {
        let pub_t2 = boajit::jit::tiering::publish_native_x86(src, NativeTier::Tier2Cranelift);
        assert!(
            pub_t2.is_some(),
            "Function with BOTH ModF64 and Alloc must be admitted to Tier2Cranelift"
        );

        let t2_val = with_native_tier(src, NativeTier::Tier2Cranelift, |call| call())
            .expect("Tier 2 must admit ModF64 + Alloc")
            .expect("Tier 2 must not deopt");
        match t2_val {
            NormValue::Number(n) => {
                assert_floats_equivalent(
                    expected,
                    n,
                    "Tier 2 Cranelift",
                    src,
                    "benchModAlloc stress test",
                );
            }
            other => panic!("Tier 2 returned non-number: {:?}", other),
        }
    }
}

// ---------------- Helper functions ----------------

#[cfg(target_arch = "x86_64")]
fn format_f64(v: f64) -> String {
    if v.is_nan() {
        "NaN".to_string()
    } else if v.is_infinite() {
        if v.is_sign_negative() {
            "-Infinity".to_string()
        } else {
            "Infinity".to_string()
        }
    } else if v == 0.0 && v.is_sign_negative() {
        "-0.0".to_string()
    } else {
        format!("{:?}", v)
    }
}

#[cfg(target_arch = "x86_64")]
fn assert_floats_equivalent(expected: f64, actual: f64, backend: &str, src: &str, label: &str) {
    if expected.is_nan() {
        assert!(
            actual.is_nan(),
            "{}: expected NaN for '{}' ({}), got {}",
            backend,
            src,
            label,
            actual
        );
    } else if expected == 0.0 {
        assert_eq!(
            actual, 0.0,
            "{}: expected 0 for '{}' ({}), got {}",
            backend, src, label, actual
        );
        assert_eq!(
            expected.is_sign_negative(),
            actual.is_sign_negative(),
            "{}: sign of zero mismatch for '{}' ({}): expected {}0.0, got {}0.0",
            backend,
            src,
            label,
            if expected.is_sign_negative() { "-" } else { "+" },
            if actual.is_sign_negative() { "-" } else { "+" }
        );
    } else {
        let diff = (expected - actual).abs();
        let tol = 1e-12;
        assert!(
            diff < tol || expected.to_bits() == actual.to_bits(),
            "{}: float mismatch for '{}' ({}): expected {} (bits 0x{:016X}), got {} (bits 0x{:016X})",
            backend,
            src,
            label,
            expected,
            expected.to_bits(),
            actual,
            actual.to_bits()
        );
    }
}
