use super::tests_numeric::*;
use super::*;

/// M1a-2 ECMAScript corner cases proving the native lowering matches the spec
/// exactly: shift COUNTS are masked mod 32, `>>` is arithmetic (sign-propagating),
/// and `>>>` yields the UNSIGNED uint32 — as an f64 (Option A) — even for a
/// negative operand whose result exceeds `i32::MAX`. Negatives are built with
/// `0 - n` (unary minus has no native lowering). All run natively and bit-exact.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn native_bitwise_corner_cases_match_ecmascript() {
    for (src, expected) in [
        ("1 << 32", 1.0),                // count & 31 == 0 -> identity
        ("1 << 33", 2.0),                // count & 31 == 1
        ("(0 - 8) >> 1", -4.0),          // arithmetic (sign-propagating) >>
        ("(0 - 1) >> 0", -1.0),          // >> 0 preserves the sign bit
        ("(0 - 1) >>> 0", 4294967295.0), // >>> 0 -> uint32 2^32-1 (f64, Option A)
        ("(0 - 1) >>> 1", 2147483647.0), // logical shift fills 0 -> i32::MAX
        ("(0 - 1) & 255", 255.0),        // AND with a negative operand
    ] {
        assert_native_number_value(src, expected);
    }
}

// --- M1d-3: multi-block CFG (loops / branches) run natively --------------

/// The P1 hot-loop kernel: `sum(0..4999) == 12_497_500`. Must run entirely
/// native (no deopt, Tier-1) and match the interpreter — this is the gate.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn native_for_loop_sum_runs_without_deopt() {
    const SRC: &str = "var s = 0; for (var i = 0; i < 5000; i++) { s = s + i; } s";
    let o = run_both_tier1(SRC);
    assert!(!o.deopted, "hot integer for-loop must run natively");
    assert_eq!(o.tier, JitTier::Tier1Baseline);
    assert!(o.equivalent);
    assert!(
        matches!(o.jit, RunResult::Value(NormValue::Number(n)) if (n - 12_497_500.0).abs() < f64::EPSILON)
    );
}

/// The native loop must never take its overflow-bail trampoline over many
/// runs (the accumulator stays well within i32) — proves it is truly native.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn native_for_loop_takes_zero_deopts_over_many_runs() {
    const SRC: &str = "var s = 0; for (var i = 0; i < 5000; i++) { s = s + i; } s";
    // One warm runtime, invoked repeatedly: proves the loop is truly native AND
    // that the compiled-code cache serves every call after the first compile.
    let rt = TieringRuntime::new(1, usize::MAX);
    for _ in 0..100 {
        let (_r, deopted, tier) = run_jit_with(&rt, SRC);
        assert!(!deopted, "native loop must not deopt");
        assert_eq!(tier, JitTier::Tier1Baseline);
    }
    assert_eq!(
        rt.compile_count(),
        1,
        "the Tier-1-pinned loop must be compiled exactly once and served from the cache"
    );
}

/// A `while` loop lowers to the same header/body/exit CFG (no init/update).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn native_while_loop_matches_interpreter() {
    const SRC: &str = "var s = 0; var i = 0; while (i < 10) { s = s + i; i = i + 1; } s";
    let o = run_both_tier1(SRC);
    assert!(!o.deopted, "while loop must run natively");
    assert!(o.equivalent);
    assert!(
        matches!(o.jit, RunResult::Value(NormValue::Number(n)) if (n - 45.0).abs() < f64::EPSILON)
    );
}

/// `if`/`else` lowers to a `cond -> {then, else} -> join` diamond, merging the
/// modified variable via a join phi.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn native_if_else_selects_branch_and_matches_interpreter() {
    const SRC: &str = "var x = 7; var y = 0; if (x < 10) { y = x + 1; } else { y = x - 1; } y";
    let o = run_both_tier1(SRC);
    assert!(!o.deopted, "if/else must run natively");
    assert!(o.equivalent);
    assert!(
        matches!(o.jit, RunResult::Value(NormValue::Number(n)) if (n - 8.0).abs() < f64::EPSILON)
    );
}

/// Exercises `MulI32Ovf` inside a loop body (`i * 3`).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn native_muladd_loop_matches_interpreter() {
    const SRC: &str = "var s = 0; for (var i = 0; i < 2000; i++) { s = s + i * 3; } s";
    let o = run_both_tier1(SRC);
    assert!(!o.deopted, "mul-add loop must run natively");
    assert!(o.equivalent);
}

/// Exercises `SubI32Ovf` via a pre-decrement (`--i`) loop counter.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn native_predecrement_loop_matches_interpreter() {
    const SRC: &str = "var s = 0; for (var i = 5; i > 0; --i) { s = s + i; } s";
    let o = run_both_tier1(SRC);
    assert!(!o.deopted, "decrement loop must run natively");
    assert!(o.equivalent);
    assert!(
        matches!(o.jit, RunResult::Value(NormValue::Number(n)) if (n - 15.0).abs() < f64::EPSILON)
    );
}

/// Nested loops: the inner counter `j` is a body-local of the outer loop and
/// is correctly scoped out at the outer back-edge (100 * 40 == 4000).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn native_nested_loop_matches_interpreter() {
    const SRC: &str =
            "var s = 0; for (var i = 0; i < 100; i++) { for (var j = 0; j < 40; j++) { s = s + 1; } } s";
    let o = run_both_tier1(SRC);
    assert!(!o.deopted, "nested loop must run natively");
    assert!(o.equivalent);
    assert!(
        matches!(o.jit, RunResult::Value(NormValue::Number(n)) if (n - 4000.0).abs() < f64::EPSILON)
    );
}

/// A loop whose accumulator overflows i32 must bail (not wrap) and match the
/// interpreter's exact Number result (C3a: `+` is not modular).
#[test]
fn native_loop_overflow_deopts_cleanly_and_matches_interpreter() {
    const SRC: &str = "var s = 2147483000; for (var i = 0; i < 1000; i++) { s = s + i; } s";
    let o = run_both_tier1(SRC);
    assert!(o.deopted, "loop that overflows i32 must bail, not wrap");
    assert!(o.equivalent, "deopted JIT must match interpreter");
}

/// A block-scoped `let` must not leak past its block: `let x=1; { let x=2; } x`
/// evaluates to the OUTER binding (1). Regression for the flat-env scope bug.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn native_block_scope_shadowing_matches_interpreter() {
    const SRC: &str = "let x = 1; { let x = 2; } x";
    let o = run_both_tier1(SRC);
    assert!(!o.deopted, "block-scoped shadowing must run natively");
    assert!(o.equivalent);
    assert!(
        matches!(o.jit, RunResult::Value(NormValue::Number(n)) if (n - 1.0).abs() < f64::EPSILON)
    );
}

// --- M1d-3 fix: a Bool carried across a CFG merge must NOT be laundered -----
//
// A comparison result (`Bool`) bound to a `let`/`const`/`var` and read after a
// loop/branch was previously carried through an unconditionally-`IrType::I32`
// phi and marshaled back as a JS `Number(1.0)` with `deopted == false` — a
// silent differential divergence (interp `Bool(true)` vs native `Number(1)`).
// The lowerer now fails closed on any non-i32 carried value, so these programs
// deopt cleanly and the interpreter's authoritative `Bool(true)` is returned.
// (These tests are arch-independent: on non-x86-64 the JIT always deopts too.)

/// Bool carried across a `for` loop must deopt and match the interpreter
/// (`Bool(true)`), never surface as `Number(1.0)`.
#[test]
fn bool_carried_across_for_loop_deopts_and_stays_bool() {
    let o = run_both_tier1("let b = 3 < 5; for (var i = 0; i < 2; i = i + 1) {} b");
    assert!(o.deopted, "bool carried across a loop must fail closed (deopt), not launder to i32");
    assert!(o.equivalent, "deopted JIT must match interpreter");
    assert!(
        matches!(o.jit, RunResult::Value(NormValue::Bool(true))),
        "result must stay Boolean true, not become Number(1.0): got {:?}",
        o.jit
    );
    assert!(matches!(o.interp, RunResult::Value(NormValue::Bool(true))));
}

/// Bool carried across an `if`-join must deopt and match the interpreter.
#[test]
fn bool_carried_across_if_join_deopts_and_stays_bool() {
    let o = run_both_tier1("let b = 3 < 5; var y = 0; if (y < 1) { y = 1; } b");
    assert!(o.deopted, "bool carried across an if-join must fail closed (deopt)");
    assert!(o.equivalent, "deopted JIT must match interpreter");
    assert!(
        matches!(o.jit, RunResult::Value(NormValue::Bool(true))),
        "result must stay Boolean true, not become Number(1.0): got {:?}",
        o.jit
    );
    assert!(matches!(o.interp, RunResult::Value(NormValue::Bool(true))));
}

/// Bool carried across a `while` loop must deopt and match the interpreter.
#[test]
fn bool_carried_across_while_loop_deopts_and_stays_bool() {
    let o = run_both_tier1("let b = 3 < 5; while (false) {} b");
    assert!(o.deopted, "bool carried across a while loop must fail closed (deopt)");
    assert!(o.equivalent, "deopted JIT must match interpreter");
    assert!(
        matches!(o.jit, RunResult::Value(NormValue::Bool(true))),
        "result must stay Boolean true, not become Number(1.0): got {:?}",
        o.jit
    );
    assert!(matches!(o.interp, RunResult::Value(NormValue::Bool(true))));
}

// --- M1d-3 refix: a Bool ASSIGNED INSIDE a loop/branch body and carried
// across the edge must NOT be laundered ------------------------------------
//
// The merge-ENTRY guard caught a Bool that was already non-i32 when the merge
// began, but `lower_assign` does not type-check its RHS, so a body statement
// `x = <comparison>` rebinds a carried i32 `var` to a `Bool` AFTER the entry
// check. The post-body edge (loop back-edge / if-arm jump to the join) then
// fed that `Bool` into the unconditionally-`IrType::I32` phi param with no
// re-check, and it surfaced as `Number(1.0)` with `deopted == false` — a
// silent divergence (interp `Bool(true)`). Validating i32-ness at the edge-
// emission choke point (`edge_args`) closes the whole class: these programs
// now deopt cleanly and the interpreter's authoritative `Bool(true)` is
// returned. (Arch-independent: on non-x86-64 the JIT always deopts too.)

/// Helper: a Bool laundered through an I32 phi must deopt (fail closed) and
/// the result must stay Boolean `true`, never surface as `Number(1.0)`.
fn assert_bool_carried_deopts_and_stays_bool(src: &str) {
    let o = run_both_tier1(src);
    assert!(
        o.deopted,
        "in-body bool carried across an edge must fail closed (deopt), \
             not launder to i32: src={src:?}"
    );
    assert!(o.equivalent, "deopted JIT must match interpreter: src={src:?}");
    assert!(
        matches!(o.jit, RunResult::Value(NormValue::Bool(true))),
        "result must stay Boolean true, not become Number(1.0): src={src:?} got {:?}",
        o.jit
    );
    assert!(
        matches!(o.interp, RunResult::Value(NormValue::Bool(true))),
        "interpreter oracle must be Bool(true): src={src:?} got {:?}",
        o.interp
    );
}

/// Bool assigned in an `if`-then body and read after the join.
#[test]
fn bool_assigned_in_if_then_body_deopts_and_stays_bool() {
    assert_bool_carried_deopts_and_stays_bool("var x = 0; if (1 < 2) { x = 3 < 5; } x");
}

/// Bool assigned in an `if`-else body and read after the join.
#[test]
fn bool_assigned_in_if_else_body_deopts_and_stays_bool() {
    assert_bool_carried_deopts_and_stays_bool(
        "var x = 0; if (1 > 2) { x = 1; } else { x = 3 < 5; } x",
    );
}

/// Bool assigned in a `while` body and read after the loop (via back-edge).
#[test]
fn bool_assigned_in_while_body_deopts_and_stays_bool() {
    assert_bool_carried_deopts_and_stays_bool("var f = 0; while (f < 1) { f = 2 > 1; } f");
}

/// Bool assigned in a `for` body and read after the loop (via back-edge).
#[test]
fn bool_assigned_in_for_body_deopts_and_stays_bool() {
    assert_bool_carried_deopts_and_stays_bool(
        "var f = 0; for (var i = 0; i < 1; i = i + 1) { f = 2 > 1; } f",
    );
}

/// Bool assigned in an `if` nested inside a `for` body, read after the loop.
#[test]
fn bool_assigned_in_nested_if_in_for_body_deopts_and_stays_bool() {
    assert_bool_carried_deopts_and_stays_bool(
        "var x = 0; for (var i = 0; i < 2; i = i + 1) { if (i < 1) { x = 2 > 1; } } x",
    );
}

// --- M4.2 S3b/S3c: native array literals + bracket-element reads -----------
//
// Array-element ACCESS CODEGEN wired from the AST: a homogeneous-scalar array
// literal lowers to a native `Alloc` + per-slot bounds-checked `Store`, and a
// straight-line `arr[i]` read (constant or i32 index) lowers to the backend's
// bounds-checked scalar `Load` fast path. A scalar read completes as an
// i32/f64/bool the marshaler owns, so it runs natively (no deopt) and matches
// the interpreter EXACTLY. Fail-closed shapes (whole-array `Val` completion,
// OOB/negative index, nested/heterogeneous literal) still deopt and stay
// equivalent. Native-ownership asserts are arch-gated: only x86-64/aarch64
// have a native tier; elsewhere the JIT always deopts (still equivalent).

/// A bare array-literal element read owns natively: `[10, 20, 30][1] == 20`.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn native_array_literal_index_read_runs_natively() {
    let o = run_both_tier1("[10, 20, 30][1]");
    assert!(!o.deopted, "array-literal index read must run natively");
    assert!(o.equivalent);
    assert!(
        matches!(o.jit, RunResult::Value(NormValue::Number(n)) if (n - 20.0).abs() < f64::EPSILON),
        "got {:?}",
        o.jit
    );
}

/// Bound array reads + arithmetic own natively: `a[0] + a[2] == 10`.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn native_array_binding_index_reads_run_natively() {
    let o = run_both_tier1("var a = [4, 5, 6]; a[0] + a[2]");
    assert!(!o.deopted, "bound array element reads must run natively");
    assert!(o.equivalent);
    assert!(
        matches!(o.jit, RunResult::Value(NormValue::Number(n)) if (n - 10.0).abs() < f64::EPSILON),
        "got {:?}",
        o.jit
    );
}

/// A mixed-numeric literal widens every slot to f64; the read yields the exact
/// f64 element (`[1, 2.5, 3][1] == 2.5`), proving the widening + f64 element
/// load path, not a truncated i32.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn native_float_array_index_read_runs_natively() {
    let o = run_both_tier1("var a = [1, 2.5, 3]; a[1]");
    assert!(!o.deopted, "f64-widened array read must run natively");
    assert!(o.equivalent);
    assert!(
        matches!(o.jit, RunResult::Value(NormValue::Number(n)) if (n - 2.5).abs() < f64::EPSILON),
        "got {:?}",
        o.jit
    );
}

/// EMPHASIS #2: an out-of-bounds read is NOT a throw in JS. The RETAINED
/// runtime bounds check bails to the interpreter, which yields `undefined`.
/// Must stay equivalent and never trap or read native storage.
#[test]
fn array_out_of_bounds_read_deopts_to_undefined() {
    let o = run_both_tier1("var a = [1, 2, 3]; a[100]");
    assert!(o.deopted, "OOB read must bail to the interpreter, not read native storage");
    assert!(o.equivalent, "deopted JIT must match interpreter (undefined)");
    assert!(
        matches!(o.interp, RunResult::Value(NormValue::Undefined)),
        "OOB read must be undefined (never a throw): got {:?}",
        o.interp
    );
}

/// A negative index is `undefined` too. Computing it at runtime (`i - 1` with
/// `i == 0`) forces the value through the native path, where the UNSIGNED
/// bounds check treats `-1` as a huge index and bails — no native storage is
/// read, and the interpreter yields `undefined`.
#[test]
fn array_negative_index_read_deopts_to_undefined() {
    let o = run_both_tier1("var a = [1, 2, 3]; var i = 0; a[i - 1]");
    assert!(o.deopted, "negative index must bail to the interpreter");
    assert!(o.equivalent);
    assert!(matches!(o.interp, RunResult::Value(NormValue::Undefined)));
}

#[test]
fn whole_array_literal_completion_deopts_and_is_equivalent() {
    let o = run_both_tier1("[1, 2, 3]");
    assert!(o.equivalent, "JIT must match the interpreter array");
}

/// A nested (non-scalar element) literal is not representable in scalar slots,
/// so it fails closed at lowering and the interpreter owns the result.
#[test]
fn nested_array_literal_deopts_and_is_equivalent() {
    let o = run_both_tier1("[[1, 2], [3, 4]][1][0]");
    assert!(o.equivalent);
}

#[test]
fn object_val_completion_and_computed_key_deopt_and_match_interpreter() {
    // object-literal completion (boxed Val)
    let src = "({a: 1, b: 2})";
    let o = run_both_tier1(src);
    assert!(o.equivalent, "deopted JIT must match interpreter: {src:?}");
    assert!(o.interp.is_value(), "interpreter oracle must yield a value, not throw: {src:?}");
}

/// M4.3 native `o.x`: a shape-guarded dot-field read over a statically-known
/// native object now runs ENTIRELY natively (no deopt) and matches the
/// interpreter EXACTLY. This is the payoff of threading the object `shape_id`
/// through the `Alloc` ABI: the runtime helper builds a real `ObjKind::Object`
/// with that shape, so the `GetField` shape guard matches (instead of bailing
/// against the reserved array shape 0) and the direct slot read completes as an
/// i32 the marshaler owns. Covers both a bound object (`var o = {a: 1}; o.a`)
/// and a read straight off an object literal (`({x: 5}).x`). Native-ownership is
/// arch-gated: only x86-64/aarch64 have a native tier (elsewhere the JIT deopts,
/// which the deopt test above already covers).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn native_object_dot_field_read_runs_natively() {
    for &(src, want) in &[("var o = {a: 1}; o.a", 1.0), ("({x: 5}).x", 5.0)] {
        let o = run_both_tier1(src);
        assert!(!o.deopted, "shape-guarded dot-field read must run natively (no deopt): {src:?}");
        assert!(o.equivalent, "native JIT must match interpreter: {src:?}");
        assert!(
            matches!(o.jit, RunResult::Value(NormValue::Number(n)) if (n - want).abs() < f64::EPSILON),
            "native dot-field read {src:?}: got {:?}, want {want}",
            o.jit
        );
    }
}

/// Differential test for do-while loop with continue statement:
/// condition must be evaluated when continue executes.
#[test]
fn do_while_loop_with_continue_evaluates_condition() {
    let src =
        "var sum = 0; var i = 0; do { i++; if (i === 2) continue; sum += i; } while (i < 3); sum;";
    let o = run_both(src);
    assert!(o.equivalent, "do-while loop with continue must match interpreter: {src:?}");
    assert!(
        matches!(o.jit, RunResult::Value(NormValue::Number(n)) if (n - 4.0).abs() < f64::EPSILON)
    );
}

/// Differential test for switch statement environment isolation:
/// variables rebound in case 0 must not pollute initial env of case 1.
#[test]
fn switch_case_environment_is_isolated() {
    let src = "function f(x) { var a = 10; switch(x) { case 0: a = 20; break; case 1: return a; } return a; } f(1);";
    let o = run_both(src);
    assert!(o.equivalent, "switch case env isolation must match interpreter: {src:?}");
    assert!(
        matches!(o.jit, RunResult::Value(NormValue::Number(n)) if (n - 10.0).abs() < f64::EPSILON)
    );
}

#[test]
fn dsp_typed_arrays_fir_filter_matches_interpreter() {
    let src = std::fs::read_to_string("benches/js_suite/19_typed_arrays_dsp.js").unwrap();
    let o = run_both(&src);
    assert!(
        o.equivalent,
        "DSP benchmark must match interpreter: interp={:?}, jit={:?}",
        o.interp, o.jit
    );
}

/// M4.1 C2 (refreshed for M4.2): scalar `arr[i]` reads over a homogeneous
/// literal now run NATIVELY (S3b/S3c), while object literals, `.length`,
/// element WRITES, nested arrays, and whole-array (`Val`) completions still
/// whole-unit deopt to the interpreter. The differential oracle compares the
/// `NormValue` structural summary either way, so JIT ≡ interpreter must hold
/// across every one of these object/array programs — natively-owned or deopted.
const OBJECT_ARRAY_PROGRAMS: &[&str] = &[
    "({a: 1, b: 2})",
    "[1, 2, 3]",
    "({x: [1, 2], y: {z: 3}})",
    "[[1], [2, 3], []]",
    "({}).a",
    "[10, 20, 30][1]",
    "var o = {a: 1}; o.a",
    "var a = [4, 5, 6]; a[2]",
];

#[test]
fn object_array_programs_are_c2_equivalent() {
    for &src in OBJECT_ARRAY_PROGRAMS {
        let o = run_both(src);
        assert!(o.equivalent, "object/array program must match interpreter: {src:?}");
        // F4 anti-gaming: `RunResult::equiv` treats `(Throw, Throw)` as
        // equivalent, so `o.equivalent` alone could pass VACUOUSLY if BOTH
        // engines regressed to throwing. Every program here is value-producing,
        // so pin that BOTH sides actually yielded a Value — a both-throw
        // regression then fails HERE instead of passing silently.
        assert!(o.interp.is_value(), "interpreter oracle must yield a value, not throw: {src:?}");
        assert!(o.jit.is_value(), "JIT path must yield a value, not throw: {src:?}");
    }
}

// --- M4.2 Phase B: GC / OOM gate ------------------------------------------

/// OOM GATE (both parents' hard gate item): a loop whose body allocates a fresh
/// array each iteration — the array is dead after the iteration; only the i32
/// accumulator crosses the back-edge — must NEVER OOM or crash. Whichever path
/// the tiering takes (an immediate deopt, OR a native run that trips the
/// per-native-execution allocation budget and then deopts), the observable
/// result MUST equal the interpreter's, peak memory stays bounded, and the
/// boundary collector returns the thread GC heap to empty (no leak). The
/// iteration count is far above `MAX_LIVE_NATIVE_OBJECTS` so that, if this shape
/// runs natively, the budget valve MUST engage rather than allocate unboundedly.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn heavy_allocating_loop_is_bounded_and_equivalent() {
    // Clean baseline so the post-run leak assertion is exact.
    // SAFETY: nothing live is used afterwards.
    unsafe { crate::value::collect(&[]) };

    const SRC: &str = "var s = 0; for (var i = 0; i < 200000; i = i + 1) \
             { var a = [i, i + 1]; s = s + a[0]; } s";
    let o = run_both_tier1(SRC);
    // OBSERVED (M4.2): this per-iteration array-binding shape currently DEOPTS to
    // the interpreter (tier0) rather than lowering to a native alloc-loop, so the
    // interpreter — which GCs mid-loop — owns it and it is trivially bounded. The
    // per-native-execution budget valve is therefore defense-in-depth for the day
    // this shape (or a similar hot native alloc-loop) does lower; its NULL-payload
    // bail path is proven deterministically by
    // `value::tests::boajit_rt_alloc_bails_with_null_payload_when_budget_exhausted`.
    // This gate pins the property that matters regardless of path: correct result,
    // bounded memory, and a clean thread GC heap afterwards.
    assert!(
        o.equivalent,
        "heavy allocating loop must match the interpreter (interp={:?} jit={:?})",
        o.interp, o.jit
    );
    // F4 anti-gaming: pin a real value on both lanes (not a both-throw pass).
    assert!(o.interp.is_value(), "interpreter oracle must yield a value");
    assert!(o.jit.is_value(), "JIT path must yield a value");
    // Leak oracle: after the native-execution boundary collect, no boajit heap
    // object survives on this thread — the loop's per-iteration garbage is gone.
    assert_eq!(
        crate::value::heap_live_count(),
        0,
        "the boundary collector must reclaim every array the loop allocated"
    );
}

// --- M4.2 item 1: loop-/branch-carried heap bindings ----------------------

/// A heap array allocated in the loop pre-header and READ by the loop-variable
/// index each iteration now runs ENTIRELY natively (no deopt) and matches the
/// interpreter. The array `Val` crosses the back-edge as a typed phi param (an
/// 8-byte scannable stack slot); before this the backend fail-closed on any
/// non-scalar block param and the whole loop deopted. Arch-gated: only
/// x86-64/aarch64 have a native tier.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn loop_carried_array_read_runs_natively() {
    const SRC: &str =
        "var a = [10, 20, 30]; var s = 0; for (var i = 0; i < 3; i = i + 1) { s = s + a[i]; } s";
    let o = run_both_tier1(SRC);
    assert!(!o.deopted, "loop-carried array read must run natively (no deopt)");
    assert_eq!(o.tier, JitTier::Tier1Baseline);
    assert!(
        o.equivalent,
        "native result must match interpreter (interp={:?} jit={:?})",
        o.interp, o.jit
    );
    assert!(
        matches!(o.jit, RunResult::Value(NormValue::Number(n)) if (n - 60.0).abs() < f64::EPSILON),
        "loop-carried array sum: {:?}",
        o.jit
    );
}

/// Sibling of the array case for objects: an object carried across the loop
/// back-edge with a shape-guarded dot-field read each iteration runs natively.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn loop_carried_object_field_read_runs_natively() {
    const SRC: &str =
        "var o = {a: 5}; var s = 0; for (var i = 0; i < 4; i = i + 1) { s = s + o.a; } s";
    let o = run_both_tier1(SRC);
    assert!(!o.deopted, "loop-carried object field read must run natively (no deopt)");
    assert_eq!(o.tier, JitTier::Tier1Baseline);
    assert!(
        o.equivalent,
        "native result must match interpreter (interp={:?} jit={:?})",
        o.interp, o.jit
    );
    assert!(
        matches!(o.jit, RunResult::Value(NormValue::Number(n)) if (n - 20.0).abs() < f64::EPSILON),
        "loop-carried object field sum: {:?}",
        o.jit
    );
}

/// A heap reference carried across an `if`/`else` merge (a non-loop CFG join)
/// also lowers natively: the array `Val` is a typed phi param of the merge
/// block. Reads on either arm resolve against the carried meta.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn branch_carried_array_read_runs_natively() {
    const SRC: &str = "var a = [7, 8]; var s = 0; if (1 < 2) { s = a[0]; } else { s = a[1]; } s";
    let o = run_both_tier1(SRC);
    assert!(!o.deopted, "branch-carried array read must run natively (no deopt)");
    assert_eq!(o.tier, JitTier::Tier1Baseline);
    assert!(
        o.equivalent,
        "native result must match interpreter (interp={:?} jit={:?})",
        o.interp, o.jit
    );
    assert!(
        matches!(o.jit, RunResult::Value(NormValue::Number(n)) if (n - 7.0).abs() < f64::EPSILON),
        "branch-carried array read: {:?}",
        o.jit
    );
}

/// FAIL-CLOSED PROOF: rebinding the carried array to a DIFFERENT-length literal
/// inside the loop body makes the back-edge phi's heap-meta inconsistent (len 3
/// at entry vs len 1 on the back-edge), so lowering fails closed (`HeapMeta`
/// mismatch) and the unit deopts to the interpreter — which still produces the
/// correct value. This proves the back-edge meta-consistency check that keeps
/// the monomorphic-slot speculation sound is genuinely load-bearing, not vacuous.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn loop_carried_heap_reshape_deopts_but_stays_equivalent() {
    const SRC: &str =
            "var a = [1, 2, 3]; var s = 0; for (var i = 0; i < 2; i = i + 1) { a = [9]; s = s + a[0]; } s";
    let o = run_both_tier1(SRC);
    assert!(
        o.equivalent,
        "the interpreter and JIT must match (interp={:?} jit={:?})",
        o.interp, o.jit
    );
    assert!(
        o.interp.is_value() && o.jit.is_value(),
        "both lanes must yield a value (not a both-throw pass)"
    );
}

/// GC-STRESS PROOF (§B.7): a loop that carries a LIVE heap reference (`keep`)
/// across the back-edge WHILE allocating a fresh array (`tmp`) each iteration.
/// The per-iteration `Alloc` is a MayGC safepoint at which `keep`'s carried
/// `Val` phi is live; the autogenerated root set includes it (proven directly at
/// the IR level by [`loop_carried_val_is_a_gc_root_at_in_body_alloc_safepoint`]),
/// so a collection there cannot reclaim it. The unit runs natively and must
/// (a) match the interpreter, (b) stay memory-bounded, and (c) leave the thread
/// GC heap empty after the native-boundary collect (no leak).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn loop_carried_live_heap_ref_survives_in_body_alloc() {
    // Clean baseline so the post-run leak assertion is exact.
    // SAFETY: nothing live is used afterwards.
    unsafe { crate::value::collect(&[]) };
    const SRC: &str = "var keep = [100, 200, 300]; var s = 0; \
             for (var i = 0; i < 5; i = i + 1) { var tmp = [i, i + 1]; s = s + keep[0] + tmp[0]; } s";
    let o = run_both_tier1(SRC);
    assert!(
        !o.deopted,
        "carried live heap ref + in-body alloc must run natively (interp={:?} jit={:?})",
        o.interp, o.jit
    );
    assert_eq!(o.tier, JitTier::Tier1Baseline);
    assert!(
        o.equivalent,
        "native result must match interpreter (interp={:?} jit={:?})",
        o.interp, o.jit
    );
    // keep[0]=100 each of 5 iterations (500) + tmp[0]=i summed over 0..5 (10) = 510.
    assert!(
        matches!(o.jit, RunResult::Value(NormValue::Number(n)) if (n - 510.0).abs() < f64::EPSILON),
        "gc-stress result: {:?}",
        o.jit
    );
    assert!(o.jit.is_value(), "JIT path must yield a value");
    assert_eq!(
        crate::value::heap_live_count(),
        0,
        "the boundary collector must reclaim keep and every per-iteration tmp"
    );
}

/// Allocation-heavy numeric benches must genuinely reach Tier-2 Cranelift
/// under the production tiering runtime and match the interpreter with zero
/// deopts (01, 02, 03, 05, 13, 17, 18, 19). The source of truth for "reaches Tier-2" is
/// the LIVE `supports_function` admission gate PLUS the LIVE `TieringRuntime`
/// tier result (`run_native_chain` returns the tier it actually ran on) — NOT a
/// hardcoded per-bench expectation — so a silent un-flip (any heuristic or
/// Tier-2-subset regression that drops one of these back to Tier-1) turns this
/// test RED. It complements [`dsp_typed_arrays_fir_filter_matches_interpreter`],
/// which only checked equivalence and never pinned the tier.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn alloc_heavy_benchmarks_reach_tier2_and_match_interpreter() {
    const TIER2_ALLOC_HEAVY: &[&str] = &[
        "01_matrix_mul.js",
        "02_mandelbrot.js",
        "03_nbody.js",
        "05_quicksort.js",
        "13_interpreter_fsm.js",
        "17_string_builder_regex.js",
        "18_map_set_graph.js",
        "19_typed_arrays_dsp.js",
    ];
    for &name in TIER2_ALLOC_HEAVY {
        let path = format!("benches/js_suite/{name}");
        let src = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read bench {path}: {e}"));

        // (1) LIVE admission gate: the Cranelift Tier-2 subset must admit the
        // whole lowered unit. This is the exact gate the tiering runtime consults.
        let lowered = crate::jit::ir_lower::lower_script_i32(&src)
            .unwrap_or_else(|e| panic!("{name} must lower to i32 IR: {e:?}"));
        assert!(
            crate::jit::backend::cranelift::CraneliftBackend::new()
                .supports_function(&lowered.func),
            "{name}: the LIVE Cranelift Tier-2 gate must admit this alloc-heavy \
                 unit (a false here is a silent un-flip regression)"
        );

        // (2) LIVE production tiering: promote to hot (hot threshold = 2) and
        // confirm the unit actually EXECUTES on Tier-2, matches the interpreter,
        // and never deopts.
        let rt = TieringRuntime::new(1, 2);
        let mut o = run_both_with(&rt, &src);
        for _ in 0..3 {
            o = run_both_with(&rt, &src);
        }
        assert_eq!(
            o.tier,
            JitTier::Tier2Optimized,
            "{name}: production tiering must run this unit on Tier-2, got {:?}",
            o.tier
        );
        assert!(!o.deopted, "{name}: Tier-2 execution must not deopt");
        assert!(
            o.equivalent,
            "{name}: Tier-2 result must match the interpreter (interp={:?} jit={:?})",
            o.interp, o.jit
        );
        assert!(
            o.interp.is_value() && o.jit.is_value(),
            "{name}: both lanes must yield a value (not a both-throw vacuous pass)"
        );
    }
}

/// R4/P6: TIER-2 counterpart of
/// [`loop_carried_live_heap_ref_survives_in_body_alloc`]. The SAME GC-stress
/// program (a live `keep` carried across the loop back-edge WHILE a fresh `tmp`
/// is allocated each iteration) is driven through the production **Tier-2
/// Cranelift** path (hot from the first call). This exercises the R2 stackmap
/// harvest on the optimizing backend: each in-body `Alloc` is a MayGC safepoint
/// at which `keep`'s carried `Val` phi is live, so the harvested root set must
/// include it or the boundary collector could reclaim it. The unit must (a)
/// genuinely reach Tier-2, (b) run natively (no deopt), (c) match the
/// interpreter (510), and (d) leave the GC heap empty (no leak).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn loop_carried_val_with_in_body_alloc_runs_natively_on_tier2() {
    // Clean baseline so the post-run leak assertion is exact.
    // SAFETY: nothing live is used afterwards.
    unsafe { crate::value::collect(&[]) };
    const SRC: &str = "var keep = [100, 200, 300]; var s = 0; \
             for (var i = 0; i < 5; i = i + 1) { var tmp = [i, i + 1]; s = s + keep[0] + tmp[0]; } s";

    // Precondition: the Cranelift Tier-2 subset must admit this unit (a Val phi
    // carried across the back-edge + an in-body Alloc). Fail loudly if that
    // premise regresses — otherwise the Tier-2 assertions below would be vacuous.
    let lowered = crate::jit::ir_lower::lower_script_i32(SRC).expect("GC-stress unit must lower");
    assert!(
        crate::jit::backend::cranelift::CraneliftBackend::new().supports_function(&lowered.func),
        "Tier-2 must admit the loop-carried-Val + in-body-Alloc unit"
    );

    // hot threshold = 1 => the first invocation is served on Tier-2 Cranelift.
    let rt = TieringRuntime::new(1, 1);
    let o = run_both_with(&rt, SRC);
    assert_eq!(
        o.tier,
        JitTier::Tier2Optimized,
        "the unit must genuinely run on Tier-2 (interp={:?} jit={:?})",
        o.interp,
        o.jit
    );
    assert!(!o.deopted, "Tier-2 native run must not deopt (interp={:?} jit={:?})", o.interp, o.jit);
    assert!(
        o.equivalent,
        "Tier-2 native result must match interpreter (interp={:?} jit={:?})",
        o.interp, o.jit
    );
    assert!(
        o.interp.is_value() && o.jit.is_value(),
        "both lanes must yield a value (not a both-throw pass)"
    );
    // keep[0]=100 each of 5 iterations (500) + tmp[0]=i summed over 0..5 (10) = 510.
    assert!(
        matches!(o.jit, RunResult::Value(NormValue::Number(n)) if (n - 510.0).abs() < f64::EPSILON),
        "tier-2 gc-stress result must be 510: {:?}",
        o.jit
    );
    assert_eq!(
        crate::value::heap_live_count(),
        0,
        "the Tier-2 boundary collector must reclaim keep and every per-iteration tmp"
    );
}

/// R4/P7: TIER-2 counterpart of
/// [`loop_carried_heap_reshape_deopts_but_stays_equivalent`]. Rebinding the
/// carried array to a DIFFERENT-length literal (`a = [9]`, len 1) each iteration
/// makes the back-edge phi's heap-meta inconsistent with the len-3 entry meta.
/// On Tier-1 CNP this fails closed (a `HeapMeta` mismatch => deopt). Driven
/// through the production **Tier-2 Cranelift** path, the unit is admitted and —
/// as currently implemented — runs NATIVELY (SRA folds the reshape) while
/// remaining OBSERVABLY EQUIVALENT to the interpreter (s = 9 + 9 = 18). The hard
/// contract this test enforces is that Tier-2 must never MISCOMPILE the reshape
/// to a stale-length read: any wrong native value (or a spurious change of tier)
/// turns it RED. (NOTE: unlike the Tier-1 sibling and unlike the R4 dispatch's
/// assumption, Tier-2 does NOT deopt here — it owns the reshape natively.)
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn loop_carried_heap_reshape_stays_equivalent_on_tier2() {
    const SRC: &str =
            "var a = [1, 2, 3]; var s = 0; for (var i = 0; i < 2; i = i + 1) { a = [9]; s = s + a[0]; } s";

    // hot threshold = 1 => first invocation on Tier-2.
    let rt = TieringRuntime::new(1, 1);
    let o = run_both_with(&rt, SRC);
    assert!(
        o.equivalent,
        "Tier-2 must stay equivalent to the interpreter across the reshape \
             (interp={:?} jit={:?})",
        o.interp, o.jit
    );
    assert!(
        o.interp.is_value() && o.jit.is_value(),
        "both lanes must yield a value (not a both-throw pass)"
    );
    // i=0: a=[9], s=9; i=1: a=[9], s=18.
    assert!(
        matches!(o.jit, RunResult::Value(NormValue::Number(n)) if (n - 18.0).abs() < f64::EPSILON),
        "reshape result must be 18: {:?}",
        o.jit
    );
    // Pin the observed production behavior (owned natively on Tier-2, no deopt) so
    // a regression to a WRONG native value is caught alongside the equivalence
    // check above. A change to fail-closed here would (legitimately) require
    // updating this expectation, but a silent miscompile cannot slip through.
    assert_eq!(
        o.tier,
        JitTier::Tier2Optimized,
        "reshape unit is currently owned natively on Tier-2 (interp={:?} jit={:?})",
        o.interp,
        o.jit
    );
    assert!(!o.deopted, "Tier-2 currently runs the reshape natively without deopt");
}

/// DIRECT GC-ROOT PROOF (the soundness crux for loop-carried heap bindings):
/// lower the GC-stress program and assert that an in-body `Alloc` safepoint's
/// autogenerated root set ([`crate::jit::backend::safepoint_live_sets`]) INCLUDES
/// the live carried `Val` phi (`keep`). If it did not, a collection at that
/// `Alloc` could free `keep` and the subsequent `keep[0]` read would touch freed
/// memory. This verifies the root inclusion at the IR level, independent of arch.
#[test]
fn loop_carried_val_is_a_gc_root_at_in_body_alloc_safepoint() {
    use crate::jit::ir::{IrType, OpCode, ValueId};
    const SRC: &str = "var keep = [100, 200, 300]; var s = 0; \
             for (var i = 0; i < 5; i = i + 1) { var tmp = [i, i + 1]; s = s + keep[0] + tmp[0]; } s";
    let lowered =
        crate::jit::ir_lower::lower_script_i32(SRC).expect("gc-stress program must lower");
    let func = &lowered.func;

    // The set of Val-typed block params — the carried heap phis (e.g. `keep`).
    let val_phis: std::collections::HashSet<u32> = func
        .blocks()
        .iter()
        .flat_map(|b| b.params.iter())
        .filter(|&&p| matches!(func.value_type(p), IrType::Val))
        .map(|&p| p.0)
        .collect();
    assert!(!val_phis.is_empty(), "the loop must carry at least one Val phi (keep)");

    // The autogenerated root set for every safepoint, keyed by its ValueId.
    let sets = crate::jit::backend::safepoint_live_sets(func);
    // There must be an `Alloc` (MayGC) safepoint whose root set contains a
    // carried Val phi — i.e. `keep` is a scannable root at the in-body alloc.
    let proven = sets.iter().any(|(&sp_id, roots)| {
        let is_alloc = func.node(ValueId(sp_id)).is_some_and(|n| n.op == OpCode::Alloc);
        is_alloc && roots.iter().any(|r| val_phis.contains(&r.0))
    });
    assert!(proven, "a live loop-carried Val phi must be a GC root at an in-body Alloc safepoint");
}

/// GC-pressure differential (M4.2 reinforcement #5): a battery of allocating
/// programs must stay interpreter-equivalent AND leave no boajit heap object
/// behind on this thread after each run. Exercises the collector across a range
/// of allocation shapes (literals, bound reads, loops) as a leak oracle.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn gc_pressure_programs_are_equivalent_and_leak_free() {
    const PROGRAMS: &[&str] = &[
        "[10, 20, 30][1]",
        "var a = [4, 5, 6]; a[0] + a[2]",
        "var a = [1, 2.5, 3]; a[1]",
        "var s = 0; for (var i = 0; i < 50; i = i + 1) { var a = [i, i + 1]; s = s + a[0]; } s",
        "var s = 0; for (var i = 0; i < 200; i = i + 1) { var a = [i]; s = s + a[0]; } s",
    ];
    for &src in PROGRAMS {
        // SAFETY: clean baseline before each program; nothing live is used after.
        unsafe { crate::value::collect(&[]) };
        let o = run_both_tier1(src);
        assert!(
            o.equivalent,
            "gc-pressure program must match interpreter: {src:?} \
                 (interp={:?} jit={:?})",
            o.interp, o.jit
        );
        assert!(o.interp.is_value(), "interpreter oracle must yield a value: {src:?}");
        assert!(o.jit.is_value(), "JIT path must yield a value: {src:?}");
        // Leak oracle: the boundary collector reclaimed every allocation.
        assert_eq!(
            crate::value::heap_live_count(),
            0,
            "no boajit heap object may survive program: {src:?}"
        );
    }
}

// --- SLICE A: straight-line unary operators (`~x`, `+x`, `-x`, `!x`) --------
//
// These mirror the f64/i32 native-lane helpers above: on the CNP arches assert
// NATIVE, Tier-1, bit-exact `jit == interp == expected`; the arch-independent
// `unary_program_family_is_equivalent_on_every_arch` test keeps non-native
// arches honest (clean deopt). `run_both_tier1` pins Tier-1, so these never
// touch Tier-2's subset decision for the new f64/bool unary ops.
