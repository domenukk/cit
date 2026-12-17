//! Slice D Adversarial Stress Tests for boajit JIT Lowerer
//! Targets: Non-leaf calls, multi-level call chains, direct & indirect recursion,
//! and boolean-to-numeric loop/CFG phi edge coercions.

extern crate cit_js as boajit;

use boajit::differential::{run_both_with, DiffOutcome};
use boajit::jit::tiering::TieringRuntime;

fn check_equivalent_tier1(label: &str, src: &str) -> DiffOutcome {
    let rt = TieringRuntime::new(1, usize::MAX);
    let outcome = run_both_with(&rt, src);
    assert!(
        outcome.equivalent,
        "differential divergence [{label}]\n  src: {src}\n  outcome: {outcome:?}"
    );
    outcome
}

// ---------------------------------------------------------------------------
// Group 1: Non-leaf function calls and deep call chains (f3 -> f2 -> f1 -> f0)
// ---------------------------------------------------------------------------

#[test]
fn stress_non_leaf_multi_level_call_chain() {
    let src = r#"
        function f0(x) { return x + 1; }
        function f1(x) { return f0(x) * 2; }
        function f2(x) { return f1(x) - 3; }
        function f3(x) { return f2(x) + f1(x); }
        f3(10);
    "#;
    check_equivalent_tier1("non_leaf_multi_level_call_chain", src);
}

#[test]
fn stress_non_leaf_multiple_callees_in_expressions() {
    let src = r#"
        function add(a, b) { return a + b; }
        function mul(a, b) { return a * b; }
        function compute_leaf(x) { return add(x, 1) + mul(x, 2); }
        function outer(x) { return compute_leaf(x) + compute_leaf(x + 1); }
        outer(5);
    "#;
    check_equivalent_tier1("non_leaf_multiple_callees_in_expressions", src);
}

#[test]
fn stress_non_leaf_call_inside_loops_and_conditionals() {
    let src = r#"
        function sq(x) { return x * x; }
        function step(x) { return sq(x) + 1; }
        function run_loop(n) {
            let sum = 0;
            for (let i = 0; i < n; i++) {
                if (i % 2 === 0) {
                    sum += step(i);
                } else {
                    sum += sq(i);
                }
            }
            return sum;
        }
        run_loop(10);
    "#;
    check_equivalent_tier1("non_leaf_call_inside_loops_and_conditionals", src);
}

#[test]
fn stress_non_leaf_calls_with_f64_and_bool_coercion() {
    let src = r#"
        function is_even(n) { return n % 2 === 0; }
        function transform(n) {
            let b = is_even(n);
            return b ? n * 1.5 : n + 0.5;
        }
        function aggregate(count) {
            let acc = 0.0;
            for (let i = 0; i < count; i++) {
                acc += transform(i);
            }
            return acc;
        }
        aggregate(8);
    "#;
    check_equivalent_tier1("non_leaf_calls_with_f64_and_bool_coercion", src);
}

// ---------------------------------------------------------------------------
// Group 2: Direct and Indirect Recursion (Safety: fail closed cleanly)
// ---------------------------------------------------------------------------

#[test]
fn stress_direct_recursion_fails_closed_safely() {
    let src = r#"
        function fact(n) {
            if (n <= 1) return 1;
            return n * fact(n - 1);
        }
        fact(5);
    "#;
    let outcome = check_equivalent_tier1("direct_recursion_fails_closed_safely", src);
    // Recursion is now supported natively. Verify correctness only.
    assert!(outcome.equivalent, "direct recursion must produce correct result");
}

#[test]
fn stress_indirect_recursion_2_cycle_fails_closed_safely() {
    let src = r#"
        function is_even(n) {
            if (n === 0) return true;
            return is_odd(n - 1);
        }
        function is_odd(n) {
            if (n === 0) return false;
            return is_even(n - 1);
        }
        is_even(6);
    "#;
    let outcome = check_equivalent_tier1("indirect_recursion_2_cycle", src);
    assert!(outcome.equivalent);
}

#[test]
fn stress_indirect_recursion_3_cycle_fails_closed_safely() {
    let src = r#"
        function f(x) { if (x <= 0) return 0; return g(x - 1); }
        function g(x) { if (x <= 0) return 1; return h(x - 1); }
        function h(x) { if (x <= 0) return 2; return f(x - 1); }
        f(10);
    "#;
    let outcome = check_equivalent_tier1("indirect_recursion_3_cycle", src);
    assert!(outcome.equivalent);
}

#[test]
fn stress_recursive_call_inside_non_leaf_wrapper() {
    let src = r#"
        function leaf(x) { return x + 1; }
        function rec(x) { if (x <= 0) return leaf(x); return rec(x - 1) + leaf(x); }
        function main_entry(x) { return rec(x) + leaf(10); }
        main_entry(4);
    "#;
    let outcome = check_equivalent_tier1("recursive_call_inside_non_leaf_wrapper", src);
    assert!(outcome.equivalent);
}

// ---------------------------------------------------------------------------
// Group 3: Boolean-to-numeric loop / CFG phi edge coercions
// ---------------------------------------------------------------------------

#[test]
fn stress_bool_to_f64_loop_accumulator() {
    let src = r#"
        let b = true;
        for (let i = 0; i < 10; i++) {
            b = b + 1.5;
        }
        b;
    "#;
    check_equivalent_tier1("bool_to_f64_loop_accumulator", src);
}

#[test]
fn stress_bool_to_i32_loop_accumulator() {
    let src = r#"
        let b = false;
        for (let i = 0; i < 10; i++) {
            b = b + 1;
        }
        b;
    "#;
    check_equivalent_tier1("bool_to_i32_loop_accumulator", src);
}

#[test]
fn stress_alternating_bool_numeric_in_loop_conditional() {
    let src = r#"
        let val = true;
        let sum = 0.0;
        for (let i = 0; i < 12; i++) {
            if (i % 2 === 0) {
                val = val + 2.5;
            } else {
                val = (val > 10.0);
            }
            sum += (val === true ? 1.0 : (val === false ? 0.0 : val));
        }
        sum;
    "#;
    check_equivalent_tier1("alternating_bool_numeric_in_loop_conditional", src);
}

#[test]
fn stress_bool_phi_edge_coercion_with_break_and_switch() {
    let src = r#"
        let x = true;
        for (let i = 0; i < 15; i++) {
            switch (i % 3) {
                case 0:
                    x = x + 1;
                    break;
                case 1:
                    x = x + 0.5;
                    break;
                case 2:
                    x = (i > 10);
                    break;
            }
        }
        x;
    "#;
    check_equivalent_tier1("bool_phi_edge_coercion_with_break_and_switch", src);
}

#[test]
fn stress_complex_phi_coercion_chain_bool_i32_f64() {
    let src = r#"
        let flag = true;
        let acc = 0;
        for (let i = 0; i < 20; i++) {
            if (i < 5) {
                flag = flag + 1; // bool -> i32
            } else if (i < 10) {
                flag = flag + 0.5; // i32 -> f64
            } else if (i < 15) {
                flag = (flag > 10.0); // f64 -> bool
            } else {
                flag = flag + 10;
            }
            acc += (flag === true ? 1 : (flag === false ? 0 : flag));
        }
        acc;
    "#;
    check_equivalent_tier1("complex_phi_coercion_chain_bool_i32_f64", src);
}

#[test]
fn stress_deep_mutual_tail_call_2_cycle_o1_stack() {
    use boajit::differential::run_jit_with;
    use boajit::jit::hotness::JitTier;
    use boajit::value::{NormValue, RunResult};

    let src = r#"
        function is_even(n) {
            if (n === 0) return true;
            return is_odd(n - 1);
        }
        function is_odd(n) {
            if (n === 0) return false;
            return is_even(n - 1);
        }
        is_even(200000);
    "#;

    let rt_t1 = TieringRuntime::new(1, usize::MAX);
    let (res_t1, deopt_t1, tier_t1) = run_jit_with(&rt_t1, src);
    assert!(!deopt_t1, "Tier-1 mutual TCO must not deopt");
    assert_eq!(tier_t1, JitTier::Tier1Baseline);
    assert!(matches!(res_t1, RunResult::Value(NormValue::Bool(true))));

    let rt_t2 = TieringRuntime::new(1, 2);
    let _ = run_jit_with(&rt_t2, src);
    let (res_t2, deopt_t2, tier_t2) = run_jit_with(&rt_t2, src);
    assert!(!deopt_t2, "Tier-2 mutual TCO must not deopt");
    assert_eq!(tier_t2, JitTier::Tier2Optimized);
    assert!(matches!(res_t2, RunResult::Value(NormValue::Bool(true))));
}

#[test]
fn stress_deep_mutual_tail_call_3_cycle_o1_stack() {
    use boajit::differential::run_jit_with;
    use boajit::jit::hotness::JitTier;
    use boajit::value::{NormValue, RunResult};

    let src = r#"
        function f(x) { if (x <= 0) return 42; return g(x - 1); }
        function g(x) { if (x <= 0) return 43; return h(x - 1); }
        function h(x) { if (x <= 0) return 44; return f(x - 1); }
        f(300000);
    "#;

    let rt = TieringRuntime::new(1, 2);
    let _ = run_jit_with(&rt, src);
    let (res, deopted, tier) = run_jit_with(&rt, src);
    assert!(!deopted, "3-cycle mutual TCO must execute in O(1) stack space");
    assert_eq!(tier, JitTier::Tier2Optimized);
    assert!(
        matches!(res, RunResult::Value(NormValue::Number(n)) if (n - 42.0).abs() < f64::EPSILON),
        "expected 42.0, got {res:?}"
    );
}
