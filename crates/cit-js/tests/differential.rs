//! Integration test target for differential testing/fuzzing between Boa Interpreter and Boajit JIT.
//!
//! Exercises:
//! - Curated edge case corpus (from `common::edge_cases`)
//! - Adversarial fuzzing corpus (from `common::adversarial_program`)
//! - Deterministic generator corpus (from `common::program`)
//! - Specialized scalar, float, IEEE -0.0, IC property, loop, and control flow differential checks.

extern crate cit_js as boajit;
mod common;

use boajit::differential::{run_both, run_both_with, TieringRuntime};

#[test]
fn test_differential_edge_cases_corpus() {
    println!("\n=== DIFFERENTIAL HARNESS: CURATED EDGE CASES CORPUS ===");
    let corpus = common::edge_cases();
    let rt = TieringRuntime::new(1, usize::MAX);
    let mut passed = 0;

    for (label, src) in &corpus {
        if common::is_syntax_error(src) {
            continue;
        }
        let outcome = run_both_with(&rt, src);
        assert!(
            outcome.equivalent,
            "Divergence detected on edge case '{}'\n  Code: {}\n  Interp: {:?}\n  JIT: {:?}\n  Deopted: {}",
            label, src, outcome.interp, outcome.jit, outcome.deopted
        );
        passed += 1;
    }
    println!("  PASS: {} curated edge cases passed without divergence.", passed);
}

#[test]
fn test_differential_adversarial_fuzzing() {
    println!("\n=== DIFFERENTIAL HARNESS: ADVERSARIAL FUZZING CORPUS ===");
    let rt = TieringRuntime::new(1, usize::MAX);
    let seed = 0xDEAD_BEEF_u64;
    let num_programs = 50;

    for i in 0..num_programs {
        let src = common::adversarial_program(seed, i);
        if common::is_syntax_error(&src) {
            continue;
        }
        let outcome = run_both_with(&rt, &src);
        assert!(
            outcome.equivalent,
            "Divergence on adversarial program index {}\n  Code:\n{}\n  Interp: {:?}\n  JIT: {:?}",
            i, src, outcome.interp, outcome.jit
        );
    }
    println!(
        "  PASS: {} adversarial fuzzing iterations executed with 0 divergences.",
        num_programs
    );
}

#[test]
fn test_differential_random_program_fuzzing() {
    println!("\n=== DIFFERENTIAL HARNESS: RANDOM PROGRAM FUZZING CORPUS ===");
    let rt = TieringRuntime::new(1, usize::MAX);
    let seed = 0xCAFE_BABE_u64;
    let num_programs = 50;

    for i in 0..num_programs {
        let src = common::program(seed, i);
        if common::is_syntax_error(&src) {
            continue;
        }
        let outcome = run_both_with(&rt, &src);
        assert!(
            outcome.equivalent,
            "Divergence on random program index {}\n  Code:\n{}\n  Interp: {:?}\n  JIT: {:?}",
            i, src, outcome.interp, outcome.jit
        );
    }
    println!(
        "  PASS: {} random program fuzzing iterations executed with 0 divergences.",
        num_programs
    );
}

#[test]
fn test_differential_ieee754_floating_point() {
    println!("\n=== DIFFERENTIAL HARNESS: IEEE-754 SPECIFIC EXPRESSIONS ===");
    let rt = TieringRuntime::new(1, usize::MAX);
    let float_exprs = [
        "1 / -0.0",
        "1 / 0.0",
        "Object.is(-0.0, 0.0)",
        "Object.is(-0.0, -0.0)",
        "0.1 + 0.2",
        "Math.fround(1.5)",
        "0 / 0",
        "-0.0 === 0.0",
        "(-0.0).toString()",
        "let x = -0.0; x",
    ];

    for expr in float_exprs {
        let outcome = run_both_with(&rt, expr);
        assert!(
            outcome.equivalent,
            "Divergence on IEEE float expression: {}\n  Interp: {:?}\n  JIT: {:?}",
            expr, outcome.interp, outcome.jit
        );
    }
    println!("  PASS: IEEE-754 float differential checks passed cleanly.");
}

#[test]
fn test_differential_global_runtime() {
    println!("\n=== DIFFERENTIAL HARNESS: PROCESS-GLOBAL RUNTIME ===");
    let exprs = [
        "let a = 10; let b = 20; a + b",
        "for (let i = 0; i < 5; i++) { } 42",
        "let obj = { x: 1, y: 2 }; obj.x + obj.y",
    ];

    for expr in exprs {
        let outcome = run_both(expr);
        assert!(
            outcome.equivalent,
            "Divergence on global runtime for expr: {}\n  Interp: {:?}\n  JIT: {:?}",
            expr, outcome.interp, outcome.jit
        );
    }
    println!("  PASS: Global runtime differential checks passed cleanly.");
}
