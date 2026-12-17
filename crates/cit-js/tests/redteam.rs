//! SAFETY red-team suite (Standing Dual Gate S3 / feature F15).
//!
//! Feeds ADVERSARIAL JavaScript through the differential entry point (each case on a
//! FRESH, Tier-1-warmed `boajit::differential::TieringRuntime` via `run_both_with`)
//! and asserts two safety properties for every case:
//!   (a) the PROCESS DOES NOT CRASH — the differential run must RETURN; a panic/abort
//!       in the JIT or interpreter would fail the test, and
//!   (b) `DiffOutcome::equivalent == true` — the interpreter and the JIT path agree
//!       (equal `NormValue`, OR a clean deopt-then-correct result).
//!
//! Warming a fresh runtime per case makes the JIT genuinely ATTEMPT native codegen
//! (the process-global runtime is cold-by-policy on first touch, which would hollow
//! these tests into interpreter-vs-interpreter). Cases outside the native i32 subset
//! hold (b) via a clean fail-closed deopt; the SAME assertions catch a real
//! JIT/interpreter divergence the moment a case does run natively. This file is
//! self-contained (no `mod common;`) per the E2E layout constraints.

extern crate cit_js as boajit;
use boajit::differential::{run_both_with, DiffOutcome, TieringRuntime};
use boajit::jit::hotness::JitTier;

/// Runs one adversarial program through the differential path and asserts the two
/// safety properties. Reaching this call at all proves the process did not crash;
/// the assertion proves interpreter/JIT equivalence. On failure, prints the label,
/// source, and full `DiffOutcome` for triage.
///
/// A FRESH, Tier-1-warmed [`TieringRuntime`] is used per case (same pattern as
/// `tests/common/mod.rs::diff`) so the JIT genuinely ATTEMPTS native codegen — the
/// process-global runtime is cold-by-policy on a first touch, which would make this
/// suite compare interpreter-vs-interpreter and silently stop exercising the JIT
/// (e.g. the division-by-zero anti-hardware-trap guard only guards if the JIT
/// actually tries to lower `/` and `%`).
fn assert_adversarial_safe(label: &str, src: &str) {
    let rt = TieringRuntime::new(1, usize::MAX);
    let outcome: DiffOutcome = run_both_with(&rt, src);
    assert!(outcome.equivalent, "SAFETY VIOLATION [{label}]\n  src: {src}\n  outcome: {outcome:?}");
}

/// Runs every `(label, src)` case in a category through [`assert_adversarial_safe`].
fn run_cases(cases: &[(&str, &str)]) {
    for &(label, src) in cases {
        assert_adversarial_safe(label, src);
    }
}

// --- Type confusion: mixed-type arithmetic/compare, `+` on {}/[]/null, coercion traps. ---
const TYPE_CONFUSION: &[(&str, &str)] = &[
    ("int_plus_string", "1 + 'x'"),
    ("int_plus_bool", "1 + true"),
    ("null_plus_int", "null + 1"),
    ("undefined_plus_int", "undefined + 1"),
    ("array_plus_array", "[] + []"),
    ("array_plus_object", "[] + ({})"),
    ("object_plus_array", "({}) + []"),
    ("int_lt_string", "1 < 'a'"),
    ("string_times_int", "'5' * 2"),
    ("valueOf_coercion_trap", "var o = { valueOf: function () { return 42; } }; o + 1"),
    ("toString_coercion_trap", "var o = { toString: function () { return 'z'; } }; '' + o"),
    (
        "valueOf_throwing_trap",
        "var o = { valueOf: function () { throw new Error('trap'); } }; \
         try { o + 1; } catch (e) { 'caught'; }",
    ),
];

// --- Out-of-bounds array access: huge / negative / sparse / fractional indices. ---
const OUT_OF_BOUNDS: &[(&str, &str)] = &[
    ("index_past_end", "var a = [1, 2, 3]; a[100]"),
    ("negative_index_one", "var a = [1, 2, 3]; a[-1]"),
    ("huge_index", "var a = [1, 2, 3]; a[999999999]"),
    ("sparse_write_then_length", "var a = []; a[1000] = 7; a.length"),
    ("negative_index_five", "var a = [1, 2, 3]; a[-5]"),
    ("fractional_index", "var a = [1, 2, 3]; a[2.5]"),
    ("read_uninitialized_large_array", "var a = new Array(1000000); a[500000]"),
];

// --- Shape mismatch: polymorphic property access across differing object shapes. ---
const SHAPE_MISMATCH: &[(&str, &str)] = &[
    (
        "polymorphic_prop_access",
        "function getX(o) { return o.x; } \
         var shapes = [{ x: 1 }, { x: 2, y: 3 }, { y: 4, x: 5 }, { a: 1, b: 2, x: 6 }]; \
         var s = 0; \
         for (var i = 0; i < shapes.length; i++) { s += getX(shapes[i]) || 0; } s",
    ),
    (
        "missing_prop_polymorphic",
        "function f(o) { return o.p; } \
         var arr = [{ p: 1 }, { q: 2 }, { p: 3, r: 4 }]; \
         var t = 0; \
         for (var i = 0; i < arr.length; i++) { var v = f(arr[i]); if (typeof v === 'number') t += v; } t",
    ),
    (
        "shape_churn_add_many_props",
        "var o = {}; for (var i = 0; i < 100; i++) { o['k' + i] = i; } \
         var s = 0; for (var k in o) { s += o[k]; } s",
    ),
];

// --- Deep nesting / deep recursion: bounded so it cannot OOM; RangeError is catchable. ---
const DEEP_NESTING: &[(&str, &str)] = &[
    (
        "bounded_deep_recursion",
        "function rec(n) { if (n <= 0) return 0; return 1 + rec(n - 1); } \
         try { rec(20000); } catch (e) { e instanceof RangeError; }",
    ),
    ("deep_nested_arithmetic", "((((((((((1 + 2) + 3) + 4) + 5) + 6) + 7) + 8) + 9) + 10))"),
    ("deep_nested_array_index", "var a = [[[[[[[[[[1]]]]]]]]]]; a[0][0][0][0][0][0][0][0][0][0]"),
];

// --- Pathological loops (bounded). ---
const PATHOLOGICAL_LOOPS: &[(&str, &str)] = &[
    ("large_accumulate_loop", "var s = 0; for (var i = 0; i < 200000; i++) { s += i; } s"),
    (
        "nested_loops",
        "var s = 0; for (var i = 0; i < 400; i++) { for (var j = 0; j < 400; j++) { s += 1; } } s",
    ),
    ("while_true_with_break", "var i = 0; while (true) { i++; if (i >= 100000) break; } i"),
];

// --- Known JS engine footguns. ---
const FOOTGUNS: &[(&str, &str)] = &[
    ("float_precision", "0.1 + 0.2"),
    ("nan_strict_ne_nan", "NaN === NaN"),
    ("typeof_nan", "typeof NaN"),
    ("array_loose_eq_negated_array", "[] == ![]"),
    ("empty_string_loose_eq_zero", "'' == 0"),
    ("null_loose_eq_undefined", "null == undefined"),
    ("zero_loose_eq_string_zero", "0 == '0'"),
    ("parseint_hex_prefix", "parseInt('0x10')"),
    ("max_safe_integer_collapse", "Number.MAX_SAFE_INTEGER + 1 === Number.MAX_SAFE_INTEGER + 2"),
];

// --- Division / modulo by zero (ANTI-HARDWARE-TRAP regression).
//
// M0 review found run_jit previously lowered `/` and `%` to raw i64 sdiv/srem, which
// HARDWARE-TRAP (SIGILL/SIGFPE => whole-process abort) on a zero divisor, reachable
// through the public run_both/run_jit API. M0 fixed it (reject Div/Mod at JIT compile
// time => clean deopt to interpreter). These PERMANENT, non-ignored cases guard against
// regression: the process must NOT crash and the result must match Boa. Computed/in-loop
// divisors ensure the zero divisor is not trivially constant-folded away.
const DIVISION_BY_ZERO: &[(&str, &str)] = &[
    ("literal_one_div_zero", "1 / 0"),
    ("literal_neg_one_div_zero", "-1 / 0"),
    ("literal_zero_div_zero", "0 / 0"),
    ("literal_mod_by_zero", "5 % 0"),
    ("computed_div_by_zero", "var d = 0; 5 / d"),
    ("computed_neg_div_by_zero", "var d = 0; -1 / d"),
    ("computed_mod_by_zero", "var d = 0; 5 % d"),
    ("loop_reaches_zero_divisor", "var s = 0; for (var i = 3; i >= 0; i--) { s = 12 / i; } s"),
    ("loop_reaches_zero_modulus", "var s = 0; for (var i = 3; i >= 0; i--) { s = 12 % i; } s"),
];

// ---------------------------------------------------------------------------
// Per-category RE-TIERING (routine smoke vs heavy full).
//
// Each safety category below is split into TWO tests:
//   * `<category>_smoke_...`  — runs ONE representative case so every
//     safety category keeps routine `cargo test` signal.
//   * `<category>_full_...`   — runs the ENTIRE category (including the
//     representative). The smoke slice `&CAT[..1]` is a strict subset of the full
//     `CAT`, so no assertion is lost.
// The div/mod-by-zero regression below is intentionally NOT split: it stays fully
// non-ignored so the anti-hardware-trap crash class is guarded on every run.
// ---------------------------------------------------------------------------

#[test]
fn type_confusion_smoke_is_safe_and_equivalent() {
    run_cases(&TYPE_CONFUSION[..1]);
}

#[test]
fn type_confusion_full_is_safe_and_equivalent() {
    run_cases(TYPE_CONFUSION);
}

#[test]
fn out_of_bounds_array_access_smoke_is_safe_and_equivalent() {
    run_cases(&OUT_OF_BOUNDS[..1]);
}

#[test]
fn out_of_bounds_array_access_full_is_safe_and_equivalent() {
    run_cases(OUT_OF_BOUNDS);
}

#[test]
fn polymorphic_shape_mismatch_smoke_is_safe_and_equivalent() {
    run_cases(&SHAPE_MISMATCH[..1]);
}

#[test]
fn polymorphic_shape_mismatch_full_is_safe_and_equivalent() {
    run_cases(SHAPE_MISMATCH);
}

#[test]
fn deep_recursion_and_nesting_smoke_is_safe_and_equivalent() {
    run_cases(&DEEP_NESTING[..1]);
}

#[test]
fn deep_recursion_and_nesting_full_is_safe_and_equivalent() {
    run_cases(DEEP_NESTING);
}

#[test]
fn pathological_loops_smoke_are_safe_and_equivalent() {
    // Lightweight representative of the pathological-loops safety property (a bounded
    // loop must not crash and must stay interpreter/JIT-equivalent).
    assert_adversarial_safe(
        "smoke_bounded_accumulate_loop",
        "var s = 0; for (var i = 0; i < 1000; i++) { s += i; } s",
    );
}

#[test]
fn pathological_loops_full_are_safe_and_equivalent() {
    run_cases(PATHOLOGICAL_LOOPS);
}

#[test]
fn known_js_footguns_smoke_are_safe_and_equivalent() {
    run_cases(&FOOTGUNS[..1]);
}

#[test]
fn known_js_footguns_full_are_safe_and_equivalent() {
    run_cases(FOOTGUNS);
}

#[test]
fn division_and_modulo_by_zero_never_crash_and_are_equivalent() {
    // Regression for the sdiv/srem hardware-trap (SIGILL/SIGFPE) crash class: reaching
    // this call at all proves no process abort; the assertion proves the deopt-to-Boa
    // result is correct (e.g. 1/0 === Infinity, 0/0 === NaN, 5%0 === NaN).
    run_cases(DIVISION_BY_ZERO);
}

// ---------------------------------------------------------------------------
// Deeper miscompilation-hunt probes.
//
// These adversarial cases are designed to tempt an optimizer into type
// speculation / bounds-check elimination / shape specialization that could
// silently miscompile. They drive a FRESH, Tier-1-warmed `TieringRuntime` per
// case (via `run_both_with`, the same pattern as `tests/common/mod.rs::diff`), so
// `run_jit` genuinely ATTEMPTS native codegen here rather than taking the
// process-global cold-by-policy interpreter path. The invariant asserted is the
// true one: interpreter == JIT, OR a clean deopt-then-correct result.
// ---------------------------------------------------------------------------

/// Warms a fresh Tier-1 [`TieringRuntime`] for `src` and asserts the true safety
/// invariant (interp == jit, or clean deopt). A fresh runtime per case keeps the
/// profiler/cache isolated and pins the unit to Tier-1 Baseline
/// (`TieringRuntime::new(1, usize::MAX)`), so the probe genuinely exercises native
/// codegen. If a case still deopts (its feature is outside the native i32 subset),
/// equivalence holds via the deopt path and that is noted for triage.
fn assert_still_equivalent_under_jit(label: &str, src: &str) {
    let rt = TieringRuntime::new(1, usize::MAX);
    let outcome: DiffOutcome = run_both_with(&rt, src);
    assert!(
        outcome.equivalent,
        "MISCOMPILE PROBE [{label}] diverged\n  src: {src}\n  outcome: {outcome:?}"
    );
    // Triage note: whether the probe exercised native codegen or held via a clean
    // deopt (feature outside the native i32 subset). Either way equivalence holds.
    if outcome.deopted || outcome.tier == JitTier::Tier0Interpreter {
        println!(
            "[{label}] held via clean deopt (tier={:?}) — feature outside native i32 subset",
            outcome.tier
        );
    } else {
        println!("[{label}] exercised native codegen (tier={:?})", outcome.tier);
    }
}

#[test]
fn probe_type_speculation_in_hot_loop() {
    // A monomorphic int loop that later goes polymorphic: tempts int type speculation
    // that must still deopt/guard correctly rather than miscompile.
    assert_still_equivalent_under_jit(
        "type_speculation_int_then_string",
        "var s = 0; for (var i = 0; i < 1000; i++) { s += i; } s += 'x'; s",
    );
}

#[test]
fn probe_bounds_check_elimination_in_hot_loop() {
    // A hot indexed read where BCE could be applied; must never read OOB nor miscompile.
    assert_still_equivalent_under_jit(
        "bce_hot_indexed_read",
        "var a = [1, 2, 3, 4]; var s = 0; for (var i = 0; i < 4; i++) { s += a[i]; } s",
    );
}

#[test]
fn probe_shape_guard_specialization() {
    // Monomorphic shape then a mismatching shape: a shape guard must fail-closed,
    // never silently return a specialized-but-wrong value.
    assert_still_equivalent_under_jit(
        "shape_guard_mono_then_poly",
        "function getX(o) { return o.x; } \
         var s = 0; var mono = { x: 1 }; \
         for (var i = 0; i < 1000; i++) { s += getX(mono); } \
         s += getX({ y: 2, x: 3 }); s",
    );
}

#[test]
fn probe_integer_overflow_speculation() {
    // Accumulation crossing the int32 / safe-integer boundary: overflow speculation
    // must not corrupt the result (bail/deopt, never wrap silently).
    assert_still_equivalent_under_jit(
        "integer_overflow_accumulation",
        "var s = 2147483640; for (var i = 0; i < 1000; i++) { s += 1000000; } s",
    );
}

#[test]
fn probe_length_mutation_invalidates_bounds() {
    // Mutating `length` mid-hot-loop must invalidate any bounds witness token,
    // never letting an eliminated bounds check read stale/OOB storage.
    assert_still_equivalent_under_jit(
        "length_mutation_during_read",
        "var a = [1, 2, 3, 4, 5]; var s = 0; \
         for (var i = 0; i < 5; i++) { if (i === 2) a.length = 2; s += (a[i] || 0); } s",
    );
}
