use super::*;

/// Runs `src` through the interpreter and a FRESH tiering runtime warmed to the
/// Tier-1 band, returning the full differential outcome. These native-
/// capability tests assert Tier-1 behavior (native ownership / clean deopt), so
/// they legitimately inject a low warm threshold (`tier1 = 1`) — the run seam
/// exists precisely to accept injected thresholds; production stays at
/// warm=100/hot=1000. The hot threshold is `usize::MAX` so the unit stays on
/// Tier-1 Baseline (never promoted to Tier-2), matching the tier these tests
/// assert. A fresh runtime per call also ISOLATES tests from each other and
/// from the process-global runtime (no cross-test count/blocklist leakage).
pub(super) fn run_both_tier1(src: &str) -> DiffOutcome {
    let rt = TieringRuntime::new(1, usize::MAX);
    run_both_with(&rt, src)
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn diff_integer_expr_runs_natively_without_deopt() {
    // Straight-line i32 arithmetic is now owned by the native fast path.
    let o = run_both_tier1("1 + 2 * 3");
    assert!(!o.deopted, "in-range i32 arithmetic must run natively");
    assert_eq!(o.tier, JitTier::Tier1Baseline);
    assert!(o.equivalent);
    assert!(
        matches!(o.jit, RunResult::Value(NormValue::Number(n)) if (n - 7.0).abs() < f64::EPSILON)
    );
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn native_subtraction_matches_interpreter() {
    let o = run_both_tier1("100 - 58");
    assert!(!o.deopted, "in-range subtraction must run natively");
    assert!(o.equivalent);
    assert!(
        matches!(o.jit, RunResult::Value(NormValue::Number(n)) if (n - 42.0).abs() < f64::EPSILON)
    );
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn native_comparison_returns_bool() {
    let o = run_both_tier1("3 < 5");
    assert!(!o.deopted, "comparison must run natively");
    assert!(o.equivalent);
    assert!(matches!(o.jit, RunResult::Value(NormValue::Bool(true))));
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn native_let_binding_runs_natively() {
    let o = run_both_tier1("let x = 20; let y = 22; x + y");
    assert!(!o.deopted, "bound i32 arithmetic must run natively");
    assert!(o.equivalent);
    assert!(
        matches!(o.jit, RunResult::Value(NormValue::Number(n)) if (n - 42.0).abs() < f64::EPSILON)
    );
}

/// i32 overflow of JS `+` must NOT wrap: the guarded op's `jo` takes the bail
/// trampoline (out-of-band sentinel), so the harness deopts to the interpreter,
/// which yields the exact Number (2^31), never the wrapped i32 (-2^31).
#[test]
fn add_overflow_deopts_cleanly_and_matches_interpreter() {
    let o = run_both_tier1("2147483647 + 1");
    assert!(o.deopted, "i32 add overflow must bail, not wrap");
    assert!(o.equivalent, "deopted JIT must match interpreter (2147483648)");
    assert!(
        matches!(o.interp, RunResult::Value(NormValue::Number(n)) if (n - 2_147_483_648.0).abs() < f64::EPSILON)
    );
}

/// i32 overflow of JS `*` must likewise bail rather than wrap.
#[test]
fn mul_overflow_deopts_cleanly_and_matches_interpreter() {
    let o = run_both_tier1("2147483647 * 2");
    assert!(o.deopted, "i32 mul overflow must bail, not wrap");
    assert!(o.equivalent, "deopted JIT must match interpreter (4294967294)");
    assert!(
        matches!(o.interp, RunResult::Value(NormValue::Number(n)) if (n - 4_294_967_294.0).abs() < f64::EPSILON)
    );
}

#[test]
fn diff_unsupported_feature_deopts_and_matches() {
    // eval is unsupported by JIT => compile Err => clean deopt.
    let o = run_both_tier1("eval('1 + 2')");
    assert!(o.deopted);
    assert!(o.equivalent);
}

#[test]
fn recursion_factorial_matches_interpreter() {
    let o = run_both_tier1("function f(n) { return n <= 1 ? 1 : n * f(n - 1); } f(10)");
    assert!(o.equivalent);
    assert!(matches!(
        o.jit,
        RunResult::Value(NormValue::Number(n)) if (n - 3_628_800.0).abs() < f64::EPSILON
    ));
}

#[test]
fn run_interpreter_reports_throw() {
    let r = run_interpreter("throw new TypeError('boom');");
    assert!(matches!(r, RunResult::Throw(_)));
}

/// Regression + M1d-4: JS `/` was once lowered to i64 `sdiv`, which
/// hardware-traps on a zero divisor (SIGILL/SIGFPE) and aborted the process
/// before deopt. It now lowers to native `DivF64` (`divsd`): a zero divisor
/// yields IEEE `Infinity` with NO trap, so the native lane OWNS the result
/// and matches the interpreter — no deopt required.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn div_by_zero_runs_natively_and_matches_interpreter() {
    let o = run_both_tier1("5 / 0");
    assert!(!o.deopted, "IEEE div-by-zero must run natively, not trap/deopt");
    assert_eq!(o.tier, JitTier::Tier1Baseline);
    assert!(o.equivalent, "native JIT must match interpreter (Infinity)");
    // JS semantics: 5 / 0 === Infinity, owned by the native f64 lane.
    assert!(matches!(o.jit, RunResult::Value(NormValue::Number(n)) if n.is_infinite() && n > 0.0));
}

/// JS `5 % 0 === NaN`. fmod is total (no trap on a zero divisor), so this runs
/// NATIVELY through `boajit_rt_fmod` — the NaN rides the f64 return register and
/// is never mistaken for a deopt/bail — and matches the interpreter.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn mod_by_zero_runs_natively_and_matches_interpreter() {
    let o = run_both_tier1("5 % 0");
    assert!(!o.deopted, "mod-by-zero must run natively (fmod), not deopt");
    assert_eq!(o.tier, JitTier::Tier1Baseline);
    assert!(o.equivalent, "native JIT must match interpreter (NaN)");
    // JS semantics: 5 % 0 === NaN, owned by the native f64 lane.
    assert!(matches!(o.jit, RunResult::Value(NormValue::Number(n)) if n.is_nan()));
}

/// JS `/` is float division (`7 / 2 == 3.5`). The native f64 lane now computes
/// it exactly via `divsd`, so it runs natively (no deopt) and matches the
/// interpreter rather than truncating to `3`.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn float_division_runs_natively_and_matches_interpreter() {
    let o = run_both_tier1("7 / 2");
    assert!(!o.deopted, "float division must run natively");
    assert_eq!(o.tier, JitTier::Tier1Baseline);
    assert!(o.equivalent, "native JIT must match interpreter (3.5)");
    assert!(
        matches!(o.jit, RunResult::Value(NormValue::Number(n)) if (n - 3.5).abs() < f64::EPSILON)
    );
}

/// A non-constant zero divisor (`let z = 0; 8 / z`) once crashed via the
/// native i64 path; it now runs natively through `divsd` (Infinity), the i32
/// divisor being widened to f64 by `I32ToF64` before the divide.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn variable_div_by_zero_runs_natively_and_matches_interpreter() {
    let o = run_both_tier1("let z = 0; 8 / z");
    assert!(!o.deopted, "variable div-by-zero must run natively, not trap/deopt");
    assert_eq!(o.tier, JitTier::Tier1Baseline);
    assert!(o.equivalent, "native JIT must match interpreter (Infinity)");
    assert!(matches!(o.jit, RunResult::Value(NormValue::Number(n)) if n.is_infinite() && n > 0.0));
}

// --- M1d-4: f64 numeric lane runs natively -------------------------------

/// A float literal arithmetic expression is owned by the native f64 lane and
/// marshaled back through the f64 return register (XMM0 on x86 SysV, x1 on
/// AAPCS64 aarch64) as a JS Number.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn float_literal_arithmetic_runs_natively() {
    let o = run_both_tier1("1.5 + 2.25");
    assert!(!o.deopted, "float arithmetic must run natively");
    assert_eq!(o.tier, JitTier::Tier1Baseline);
    assert!(o.equivalent);
    assert!(
        matches!(o.jit, RunResult::Value(NormValue::Number(n)) if (n - 3.75).abs() < f64::EPSILON)
    );
}

/// A mixed i32/f64 expression promotes the integer operand via `I32ToF64`
/// before the f64 op, matching JS Number semantics (`3 + 0.5 == 3.5`).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn mixed_int_float_arithmetic_runs_natively() {
    let o = run_both_tier1("3 + 0.5");
    assert!(!o.deopted, "mixed int/float arithmetic must run natively");
    assert!(o.equivalent);
    assert!(
        matches!(o.jit, RunResult::Value(NormValue::Number(n)) if (n - 3.5).abs() < f64::EPSILON)
    );
}

/// `0 / 0` produces NaN natively; the NaN rides the f64 return register
/// verbatim (XMM0 on x86 SysV, x1 = f64 bits alongside x0 = status on AAPCS64
/// aarch64) and is marshaled as a JS Number that the interpreter agrees with
/// (NaN ≡ NaN in `equiv`).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn float_nan_result_marshals_natively_and_matches_interpreter() {
    let o = run_both_tier1("0 / 0");
    assert!(!o.deopted, "0/0 must run natively (divsd, no trap)");
    assert!(o.equivalent, "native NaN must match interpreter NaN");
    assert!(matches!(o.jit, RunResult::Value(NormValue::Number(n)) if n.is_nan()));
}

/// A float comparison lowers to a `Cmp*F64` op returning a Bool.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn float_comparison_returns_bool_natively() {
    let o = run_both_tier1("1.5 < 2.5");
    assert!(!o.deopted, "float comparison must run natively");
    assert!(o.equivalent);
    assert!(matches!(o.jit, RunResult::Value(NormValue::Bool(true))));
}

/// f64 `let` bindings are usable straight-line; the completion is an f64 that
/// marshals through the f64 return register (XMM0 on x86 SysV, x1 on AAPCS64
/// aarch64).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn float_let_binding_completion_runs_natively() {
    let o = run_both_tier1("let x = 1.5; let y = 2.5; x + y");
    assert!(!o.deopted, "bound f64 arithmetic must run natively");
    assert!(o.equivalent);
    assert!(
        matches!(o.jit, RunResult::Value(NormValue::Number(n)) if (n - 4.0).abs() < f64::EPSILON)
    );
}

/// JS `%` (fmod) now lowers NATIVELY as a reloc-free `boajit_rt_fmod` runtime
/// call, so a plain `7 % 3 == 1` runs on the Tier-1 CNP lane (no deopt) and is
/// bit-exact against the interpreter.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn modulo_runs_natively_and_matches_interpreter() {
    let o = run_both_tier1("7 % 3");
    assert!(!o.deopted, "modulo must run natively (boajit_rt_fmod)");
    assert_eq!(o.tier, JitTier::Tier1Baseline);
    assert!(o.equivalent, "native JIT must match interpreter (1)");
    assert_eq!(
        jit_number(&o).to_bits(),
        interp_number(&o).to_bits(),
        "native fmod must be bit-exact vs the interpreter"
    );
    assert!((interp_number(&o) - 1.0).abs() < f64::EPSILON);
}

/// The f64 program family must satisfy the C2 equivalence contract on EVERY
/// target: executed natively through the f64 return register (XMM0 on x86
/// SysV, x1 = f64 bits alongside x0 = status on AAPCS64 aarch64), or produced
/// by a clean whole-unit deopt to the interpreter on architectures without a
/// native f64 lane. This test is deliberately arch-independent — it asserts
/// only equivalence (never the deopt state), so it guards the cross-arch
/// fail-closed guarantee that the arch-gated native tests cannot.
#[test]
fn float_program_family_is_equivalent_on_every_arch() {
    for src in [
        "1.5 + 2.25",                      // float literal arithmetic
        "3 + 0.5",                         // mixed int/float promotion
        "5 / 0",                           // IEEE Infinity
        "0 / 0",                           // IEEE NaN
        "1.5 < 2.5",                       // float comparison
        "let x = 1.5; let y = 2.5; x + y", // bound f64 completion
        "7 % 3",                           // fmod (now native via boajit_rt_fmod)
    ] {
        let o = run_both_tier1(src);
        assert!(
            o.equivalent,
            "f64 program {src:?} must be equivalent on this arch (native or clean deopt)"
        );
    }
}

// --- M1d-4 Phase 2: `%` (JS fmod) native edge-case differential coverage --
//
// JS `%` now lowers NATIVELY: `lower_arithmetic` (src/jit/ir_lower.rs) emits
// `ModF64`, which the Tier-1 CNP backends realize as a reloc-free
// `boajit_rt_fmod` runtime call (x86 SysV XMM0/XMM1->XMM0; AAPCS64 d0/d1->d0).
// These tests lock in NATIVE, bit-exact fmod across the ECMAScript corner
// cases (NaN / ±Inf operands, finite-%-Inf, and sign-of-dividend results).
// They complement — and must not duplicate — `5 % 0`→NaN
// ([`mod_by_zero_runs_natively_and_matches_interpreter`]) and `7 % 3`→1
// ([`modulo_runs_natively_and_matches_interpreter`]). Cranelift
// Tier-2 keeps `%` fail-closed (frem needs a libcall reloc), so these are
// Tier-1 native-lane tests, gated to the CNP-capable arches.

/// Extracts the interpreter oracle's Number result, panicking if it did not
/// produce a JS Number (keeps the value assertions honest instead of silently
/// passing on a wrong result kind).
pub(super) fn interp_number(o: &DiffOutcome) -> f64 {
    match &o.interp {
        RunResult::Value(NormValue::Number(n)) => *n,
        other => panic!("interpreter oracle must be a JS Number, got {other:?}"),
    }
}

/// Extracts the JIT path's Number result, panicking if it did not produce a JS
/// Number. Companion to [`interp_number`] used by the bit-exact f64 parity
/// assertions (comparing `.to_bits()` of both sides).
pub(super) fn jit_number(o: &DiffOutcome) -> f64 {
    match &o.jit {
        RunResult::Value(NormValue::Number(n)) => *n,
        other => panic!("JIT path must be a JS Number, got {other:?}"),
    }
}

/// Asserts `src` runs NATIVELY (no deopt, Tier-1), the JIT matches the
/// interpreter, and BOTH sides are NaN. NaN is compared by kind, not bits: JS
/// treats every NaN as equal, and x86 `divsd` mints the sign-set QNaN
/// (0xFFF8…) while the interpreter's Rust path yields the canonical 0x7FF8… —
/// both correct. `o.equivalent` already collapses NaNs, so this adds the
/// explicit "the native path produced an actual NaN" check on both sides.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(super) fn assert_modulo_native_nan(src: &str) {
    let o = run_both_tier1(src);
    assert!(!o.deopted, "modulo must run natively (fmod): src={src:?}");
    assert_eq!(o.tier, JitTier::Tier1Baseline, "src={src:?}");
    assert!(o.equivalent, "native JIT must match interpreter: src={src:?}");
    assert!(
        jit_number(&o).is_nan(),
        "native JIT result must be NaN: src={src:?} got={}",
        jit_number(&o)
    );
    assert!(
        interp_number(&o).is_nan(),
        "interpreter oracle must be NaN: src={src:?} got={}",
        interp_number(&o)
    );
}

/// Asserts `src` runs NATIVELY, the JIT is bit-exact against the interpreter,
/// and the result equals `expected` (a finite, non-zero value; use the
/// dedicated -0.0 test for the negative-zero sign check).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(super) fn assert_modulo_native_value(src: &str, expected: f64) {
    let o = run_both_tier1(src);
    assert!(!o.deopted, "modulo must run natively (fmod): src={src:?}");
    assert_eq!(o.tier, JitTier::Tier1Baseline, "src={src:?}");
    assert!(o.equivalent, "native JIT must match interpreter: src={src:?}");
    assert_eq!(
        jit_number(&o).to_bits(),
        interp_number(&o).to_bits(),
        "native fmod must be bit-exact vs the interpreter: src={src:?}"
    );
    let got = interp_number(&o);
    assert!(
        (got - expected).abs() < f64::EPSILON,
        "value mismatch: src={src:?} expected={expected} got={got}"
    );
}

/// `(0/0) % 2`: NaN dividend ⇒ NaN.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn modulo_nan_dividend_runs_natively() {
    assert_modulo_native_nan("(0/0) % 2");
}

/// `5 % (0/0)`: NaN divisor ⇒ NaN.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn modulo_nan_divisor_runs_natively() {
    assert_modulo_native_nan("5 % (0/0)");
}

/// `(1/0) % 2`: +Inf dividend (Inf % finite = NaN).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn modulo_positive_infinity_dividend_runs_natively() {
    assert_modulo_native_nan("(1/0) % 2");
}

/// `((0-1)/0) % 2`: -Inf dividend (Inf % finite = NaN). The dividend is built
/// with `0 - 1` because unary minus (`-1`) has no native lowering; the
/// subtraction folds to i32 `-1`, widened to f64 and divided by zero → -Inf.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn modulo_negative_infinity_dividend_runs_natively() {
    assert_modulo_native_nan("((0-1)/0) % 2");
}

/// `5 % (1/0)`: finite % +Inf = the dividend (5).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn modulo_finite_by_positive_infinity_runs_natively() {
    assert_modulo_native_value("5 % (1/0)", 5.0);
}

/// `-6 % 3` yields **-0.0**: the `%` result carries the SIGN OF THE DIVIDEND.
/// Because `NormValue::equiv` canonicalizes -0.0 to +0.0 (src/value/mod.rs:242),
/// `o.equivalent` alone CANNOT catch a dropped sign bit, so this test asserts
/// BOTH the JIT and interpreter results are bit-exactly negative zero
/// (0x8000000000000000) — proving the native `boajit_rt_fmod` path preserves
/// the sign through the whole call ABI, not just that it deopts.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn modulo_negative_dividend_yields_negative_zero_natively() {
    // `0 - 6` (not unary `-6`, which has no native lowering) seeds the i32
    // dividend, promoted to f64 for the fmod.
    let o = run_both_tier1("(0 - 6) % 3");
    assert!(!o.deopted, "modulo must run natively (fmod)");
    assert_eq!(o.tier, JitTier::Tier1Baseline);
    assert!(o.equivalent, "native JIT must match interpreter");
    let jit = jit_number(&o);
    let interp = interp_number(&o);
    assert_eq!(
        jit.to_bits(),
        (-0.0f64).to_bits(),
        "native result must be bit-exact negative zero (sign of dividend): got={jit} bits={:#x}",
        jit.to_bits()
    );
    assert_eq!(
        interp.to_bits(),
        (-0.0f64).to_bits(),
        "interpreter oracle must also be bit-exact negative zero"
    );
}

/// `(0-5.5) % 2`: sign follows the (negative) dividend ⇒ -1.5. Written with
/// `0 - 5.5` since unary minus is not natively lowered.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn modulo_negative_fractional_keeps_dividend_sign_natively() {
    assert_modulo_native_value("(0 - 5.5) % 2", -1.5);
}

/// `5.5 % (0-2)`: sign follows the dividend, NOT the divisor ⇒ +1.5. The
/// negative divisor is built with `0 - 2` (unary minus has no native lowering).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn modulo_sign_follows_dividend_not_divisor_natively() {
    assert_modulo_native_value("5.5 % (0 - 2)", 1.5);
}

// ---------------------------------------------------------------------
// DEFECT-1: storing a non-i32-round-tripping f64 into an i32-specialized
// *regular* array must NOT silently narrow via ToInt32 (which would drop the
// sign of -0.0, truncate fractionals, and zero NaN/±Inf), diverging from the
// interpreter. The lowering now emits a BIT-EXACT round-trip guard
// (`guard_f64_round_trips_i32`) that keeps round-tripping integer stores on
// the native i32 fast path and fail-closes every other f64 to the
// interpreter (which stores the exact Number). These tests assert `.to_bits()`
// because `NormValue::equiv` canonicalizes -0.0 to +0.0 and would MASK the
// sign-dropping bug.
// ---------------------------------------------------------------------

/// `a[0] = (0-6) % 3` stores **-0.0** (the `%` result carries the dividend's
/// sign). Narrowing via ToInt32 would store `+0`; the guard fail-closes to the
/// interpreter, so the JIT result is bit-exact -0.0 (`0x8000_0000_0000_0000`).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn negative_zero_store_into_i32_array_preserves_sign_bit_exact() {
    let o = run_both_tier1("var a = [0]; a[0] = (0 - 6) % 3; a[0];");
    assert!(o.deopted, "a non-round-tripping f64 store must fail closed to the interpreter");
    assert!(o.equivalent, "JIT must match the interpreter");
    assert_eq!(
        jit_number(&o).to_bits(),
        (-0.0f64).to_bits(),
        "JIT must preserve bit-exact -0.0, got={} bits={:#x}",
        jit_number(&o),
        jit_number(&o).to_bits()
    );
    assert_eq!(
        interp_number(&o).to_bits(),
        (-0.0f64).to_bits(),
        "interpreter oracle must also be bit-exact -0.0"
    );
}

/// The in-loop form: repeatedly storing -0.0 into an i32-array element inside a
/// hot loop must still preserve the sign bit (the guard bails from the compiled
/// loop to the interpreter rather than committing a narrowed `+0`).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn negative_zero_store_into_i32_array_in_loop_preserves_sign_bit_exact() {
    let o = run_both_tier1(
        "var a = [0]; var i = 0; while (i < 3) { a[0] = (0 - 6) % 3; i = i + 1; } a[0];",
    );
    assert!(o.deopted, "the in-loop non-round-tripping f64 store must fail closed");
    assert!(o.equivalent, "JIT must match the interpreter");
    assert_eq!(
        jit_number(&o).to_bits(),
        (-0.0f64).to_bits(),
        "in-loop JIT must preserve bit-exact -0.0, got={} bits={:#x}",
        jit_number(&o),
        jit_number(&o).to_bits()
    );
}

/// `a[0] = 7 / 2` stores **3.5**; ToInt32 would truncate to `3`. The guard
/// fail-closes so the JIT is bit-exact against the interpreter's `3.5`.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn fractional_store_into_i32_array_preserves_value_bit_exact() {
    let o = run_both_tier1("var a = [0]; a[0] = 7 / 2; a[0];");
    assert!(o.deopted, "a fractional f64 store must fail closed");
    assert!(o.equivalent, "JIT must match the interpreter");
    assert_eq!(
        jit_number(&o).to_bits(),
        (3.5f64).to_bits(),
        "JIT must store bit-exact 3.5 (not the ToInt32-truncated 3)"
    );
    assert_eq!(jit_number(&o).to_bits(), interp_number(&o).to_bits());
}

/// `a[0] = 1 / 0` stores **+Inf**; ToInt32 would zero it. The guard fail-closes
/// so the JIT is bit-exact against the interpreter's `+Inf`.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn infinity_store_into_i32_array_preserves_value_bit_exact() {
    let o = run_both_tier1("var a = [0]; a[0] = 1 / 0; a[0];");
    assert!(o.deopted, "an infinite f64 store must fail closed");
    assert!(o.equivalent, "JIT must match the interpreter");
    assert_eq!(
        jit_number(&o).to_bits(),
        f64::INFINITY.to_bits(),
        "JIT must store bit-exact +Inf (not the ToInt32-zeroed 0)"
    );
    assert_eq!(jit_number(&o).to_bits(), interp_number(&o).to_bits());
}

/// CONTRAST: storing the same non-round-tripping value into a **typed**
/// `Int32Array` still yields `+0` — ToInt32-on-store is spec-mandated there,
/// so that path is intentionally left UNCHANGED by the DEFECT-1 fix. Confirms
/// the guard applies only to regular arrays.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn int32array_store_still_truncates_via_to_int32() {
    let o = run_both_tier1("var a = new Int32Array(1); a[0] = (0 - 6) % 3; a[0];");
    assert!(o.equivalent, "JIT must match the interpreter");
    assert_eq!(
        jit_number(&o).to_bits(),
        (0.0f64).to_bits(),
        "typed Int32Array must ToInt32-truncate -0.0 to bit-exact +0"
    );
    assert_eq!(jit_number(&o).to_bits(), interp_number(&o).to_bits());
}

/// `a[0] = 6 / 2` is the integer-valued f64 `3.0`, which round-trips through
/// `i32` bit-exactly. It MUST stay on the native i32 fast path with NO deopt —
/// the guard only bails values that cannot be faithfully narrowed.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn round_tripping_f64_store_into_i32_array_stays_native() {
    let o = run_both_tier1("var a = [0]; a[0] = 6 / 2; a[0];");
    assert!(!o.deopted, "an integer-valued f64 store that round-trips must NOT deopt");
    assert_eq!(o.tier, JitTier::Tier1Baseline);
    assert!(o.equivalent, "JIT must match the interpreter");
    assert_eq!(
        jit_number(&o).to_bits(),
        (3.0f64).to_bits(),
        "round-tripping store must yield bit-exact 3.0"
    );
}

/// M1d-5 TYPE UNIFICATION: an i32-SEEDED numeric var that the loop body
/// promotes to f64 now runs NATIVELY. Boa folds the integer-valued literal
/// `0.0` to `Literal::Int(0)`, so the seed for `s` is i32 at the pre-header and
/// the body `s = s + 0.5` (`AddF64` → F64) would, on an i32 phi, fail closed at
/// the back-edge. The lowerer now clone-PROBES the body before snapshotting the
/// phi types (`f64_widen_candidates`), sees that `s` is promoted to f64 with no
/// i32-only use, and WIDENS the seed via `I32ToF64` in the pre-header
/// (`widen_binding_to_f64`). The phi is then typed f64, the f64 back-edge
/// unifies at `edge_args`, and the loop runs on the native f64-phi lane.
///
/// Widening is only a SEED conversion + re-lower: a genuine i32-only consumer
/// of a widened var still fails closed (see the dual-use tests below), so this
/// can never miscompile. Arch-split like
/// [`float_program_family_is_equivalent_on_every_arch`]: on the CNP arches
/// assert native, Tier-1, bit-exact `jit == interp == 5.0`; the arch-independent
/// `o.equivalent` assertion keeps non-native arches honest (clean deopt). Value:
/// `0 + 10 * 0.5 == 5.0`.
#[test]
fn i32_seeded_var_promoted_to_f64_in_loop_runs_natively() {
    let o = run_both_tier1("var s = 0.0; for (var i = 0; i < 10; i = i + 1) { s = s + 0.5; } s");
    // Arch-independent: correct value, whether native or via a clean deopt.
    assert!(
        o.equivalent,
        "widened i32->f64 loop must match interpreter (5.0) natively or via clean deopt"
    );
    assert!(
        matches!(o.interp, RunResult::Value(NormValue::Number(n)) if (n - 5.0).abs() < f64::EPSILON),
        "interpreter oracle must be exactly 5.0"
    );
    // CNP arches: the widened seed unifies the f64 phi, so it runs natively.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        assert!(!o.deopted, "the widened i32->f64 loop-carried phi must run natively, not deopt");
        assert_eq!(o.tier, JitTier::Tier1Baseline);
        assert_eq!(
            jit_number(&o).to_bits(),
            interp_number(&o).to_bits(),
            "native widened f64 phi must be bit-exact vs the interpreter"
        );
        assert_eq!(interp_number(&o).to_bits(), 5.0f64.to_bits(), "value must be exactly 5.0");
    }
}

/// M1d-5 native, COMPOUND-ASSIGN variant: `s += 0.5` desugars to `s = s + 0.5`
/// (`lower_assign` → `lower_arithmetic`), so the same i32-seeded `s` is probed,
/// widened, and unified on the native f64-phi lane. Locks that compound
/// arithmetic assignment feeds the widening exactly like the explicit form.
/// Value: `0 + 10 * 0.5 == 5.0`.
#[test]
fn i32_seeded_compound_assign_promoted_to_f64_runs_natively() {
    let o = run_both_tier1("var s = 0.0; for (var i = 0; i < 10; i = i + 1) { s += 0.5; } s");
    assert!(
        o.equivalent,
        "compound-assign widened loop must match interpreter (5.0) natively or via clean deopt"
    );
    assert!(
        matches!(o.interp, RunResult::Value(NormValue::Number(n)) if (n - 5.0).abs() < f64::EPSILON),
        "interpreter oracle must be exactly 5.0"
    );
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        assert!(!o.deopted, "compound-assign widened f64 phi must run natively");
        assert_eq!(o.tier, JitTier::Tier1Baseline);
        assert_eq!(
            jit_number(&o).to_bits(),
            interp_number(&o).to_bits(),
            "native compound-assign f64 phi must be bit-exact vs the interpreter"
        );
        assert_eq!(interp_number(&o).to_bits(), 5.0f64.to_bits(), "value must be 5.0");
    }
}

/// M1d-5 native, f64 accumulator WIDENED while a SEPARATE i32 index is
/// preserved. `s` is i32-seeded (`0.0` folds to `Literal::Int(0)`), and the
/// body `s = s + a[i] + 0.5` promotes it to f64 (the `+ 0.5` forces the f64
/// lane), so the probe widens `s`'s seed and the loop unifies on the native
/// f64-phi lane. The loop counter `i` stays i32: it is only used as the array
/// subscript `a[i]` and in `i = i + 1`, so it is NOT in the promoted set — if it
/// were widened, `a[i]` (an i32-only index site) would fail closed. This is the
/// headline "widen the accumulator, keep the index i32" scenario, and it is
/// genuinely load-bearing: the final `s` is a NON-INTEGER f64
/// (`10.5, 31.0, 61.5`), which the pure-i32 lane cannot produce, so neutering
/// `f64_widen_candidates`→∅ makes this test go RED. Value:
/// `((0+10+0.5)+20+0.5)+30+0.5 == 61.5`.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn i32_seeded_accumulator_widens_while_index_stays_i32_natively() {
    let o = run_both_tier1(
            "var s = 0.0; var a = [10, 20, 30]; for (var i = 0; i < 3; i = i + 1) { s = s + a[i] + 0.5; } s",
        );
    assert!(
        !o.deopted,
        "accumulator widened to f64 while the i32 index is preserved must run natively"
    );
    assert_eq!(o.tier, JitTier::Tier1Baseline);
    assert!(o.equivalent);
    assert_eq!(
        jit_number(&o).to_bits(),
        interp_number(&o).to_bits(),
        "native mixed i32-index / f64-accumulator loop must be bit-exact"
    );
    assert_eq!(interp_number(&o).to_bits(), 61.5f64.to_bits(), "value must be exactly 61.5");
    // Guard against vacuity: a NON-INTEGER result can only come from the f64
    // lane, so this proves `s` genuinely promoted (a pure-i32 loop could never
    // yield a fractional value).
    assert!(
        interp_number(&o).fract() != 0.0,
        "result must be a non-integer f64 (proves the widen path ran)"
    );
}

/// DUAL-USE fail-closed (challenger attack): a carried var is BOTH promoted to
/// f64 (`s = s + 0.5`) AND used as an i32-only array index (`a[s]`). Widening
/// `s` to f64 would make `a[s]` an f64-indexed access, which has no native
/// lowering — so the probe's Probe-B re-lower fails, the widening is DECLINED,
/// and the loop CLEANLY DEOPTS to the interpreter. This is the single true
/// miscompile trap the whole design guards: it must be a deopt, never a wrong
/// native result.
#[test]
fn dual_use_widen_candidate_stays_fail_closed() {
    let o = run_both_tier1(
            "var s = 0.0; var a = [10, 20, 30]; for (var i = 0; i < 3; i = i + 1) { s = s + a[i]; s = s + 0.5; a[s]; } s",
        );
    assert!(
        o.deopted,
        "a var used as both an f64 accumulator and an i32 array index must fail closed"
    );
    assert!(o.equivalent, "deopted dual-use loop must match the interpreter");
}

/// DUAL-USE ordering variant: the i32-only use (`a[s]`) PRECEDES the f64 retype
/// (`s = s + 0.5`). Order must not matter — the probe still sees a promoted var
/// reaching an i32-only site, declines the widen, and the loop deopts cleanly.
#[test]
fn dual_use_widen_candidate_index_before_retype_stays_fail_closed() {
    let o = run_both_tier1(
            "var s = 0.0; var a = [10, 20, 30]; for (var i = 0; i < 3; i = i + 1) { a[s]; s = s + a[i]; s = s + 0.5; } s",
        );
    assert!(o.deopted, "an i32-index use before the f64 retype must still fail closed");
    assert!(o.equivalent, "deopted dual-use loop must match the interpreter");
}

/// NO-REGRESSION: a carried var re-narrowed each iteration by the `(x) | 0`
/// ToInt32 idiom must stay NATIVE and i32 — the probe must NOT widen it. Even
/// though `x * 2.5` is an f64 SOURCE (so the perf gate fires and the probe
/// runs), `(... ) | 0` narrows the value back to i32, so `c` is never promoted:
/// Probe A finds no f64-typed carried var and the widening is declined. `c`
/// stays an i32 phi and the loop runs on the i32 lane. Value: each iter
/// `(i * 2.5) | 0`; sum for i=0..3 is `0 + 2 + 5 == 7.0`.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn expr_or_zero_narrowed_var_stays_native_i32() {
    let o = run_both_tier1(
        "var c = 0; for (var i = 0; i < 3; i = i + 1) { c = c + ((i * 2.5) | 0); } c",
    );
    assert!(
        !o.deopted,
        "an `(expr) | 0`-narrowed carried var must stay native i32, not be widened"
    );
    assert_eq!(o.tier, JitTier::Tier1Baseline);
    assert!(o.equivalent);
    assert!(
        matches!(o.jit, RunResult::Value(NormValue::Number(n)) if (n - 7.0).abs() < f64::EPSILON),
        "value must be 7.0"
    );
}

/// NO-REGRESSION: a pure-i32 counter loop (mirror of
/// [`native_for_loop_sum_runs_without_deopt`]) is untouched by the widening —
/// the perf-floor gate finds no f64 source, so the probe never runs and the
/// loop stays native i32. Value: `sum(0..999) == 499_500`.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn pure_i32_counter_loop_unaffected_by_widening() {
    let o = run_both_tier1("var s = 0; for (var i = 0; i < 1000; i++) { s = s + i; } s");
    assert!(!o.deopted, "pure-i32 loop must stay native (no widening probe)");
    assert_eq!(o.tier, JitTier::Tier1Baseline);
    assert!(o.equivalent);
    assert!(
        matches!(o.jit, RunResult::Value(NormValue::Number(n)) if (n - 499_500.0).abs() < f64::EPSILON),
        "value must be 499500"
    );
}

/// NATIVE f64 loop-accumulator parity (M1d-4 item-1): a loop-carried f64 phi
/// runs NATIVELY (no deopt) and is BIT-EXACT against the Boa interpreter.
///
/// The seed `0.5` is a FRACTIONAL literal, so Boa keeps it as `Literal::Num`
/// (an integer-valued float such as `0.0`/`1.0` folds to `Literal::Int`, which
/// once seeded an i32 phi; M1d-5's clone-probe seed-widen now promotes that seed
/// to f64 so it ALSO runs native — see
/// [`i32_seeded_var_promoted_to_f64_in_loop_runs_natively`]). The seed is
/// therefore f64 at the pre-header, the body's `s = s + 0.5` (`AddF64`) keeps
/// it f64, and the back-edge f64 value matches the f64 phi param: `edge_args`
/// admits it and the CNP backend carries it through the XMM edge-copy lane.
///
/// Bit-exact (`to_bits()`), NOT `==`: `==` treats `-0.0 == +0.0` and
/// `NaN != NaN`, which would hide a dropped sign bit or a mis-canonicalized NaN
/// in the f64 phi round-trip. Cross-arch (no `cfg` split beyond native-lane
/// gating): the aarch64-qemu lib lane runs it too, proving aarch64 f64-phi is
/// native as well. Result: 0.5 + 10 * 0.5 == 5.5.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn f64_loop_accumulator_runs_natively() {
    let o = run_both_tier1("var s = 0.5; for (var i = 0; i < 10; i = i + 1) { s = s + 0.5; } s");
    assert!(!o.deopted, "a genuine f64 loop-carried phi must run natively, not deopt");
    assert_eq!(
        o.tier,
        JitTier::Tier1Baseline,
        "the f64-phi loop is native on the Tier-1 CNP lane (Tier-2 keeps f64 \
             phis Tier-1-only)"
    );
    assert!(o.equivalent);
    // BIT-EXACT parity: the JIT f64 phi result must equal the interpreter
    // oracle's bits, locking the -0.0 sign and any NaN pattern (`==` cannot).
    assert_eq!(
        jit_number(&o).to_bits(),
        interp_number(&o).to_bits(),
        "native f64 phi result must be bit-exact vs the interpreter: jit={} interp={}",
        jit_number(&o),
        interp_number(&o)
    );
    // Concrete value lock: 0.5 + 10 * 0.5 == 5.5.
    assert_eq!(
        interp_number(&o).to_bits(),
        5.5f64.to_bits(),
        "interpreter oracle must be exactly 5.5"
    );
}

// --- M1d-4 Item-2: `x | 0` ECMAScript ToInt32 narrowing runs natively ------
//
// The `x | 0` / `0 | x` idiom lowers (src/jit/ir_lower.rs `lower_binary` ->
// `lower_or_to_int32_idiom`) to `F64ToInt32` for an f64 operand (modular ToInt32:
// mod 2^32; NaN/±Inf/±0 -> 0) or the IDENTITY for an already-i32 operand. The CNP
// backends realize `F64ToInt32` as a reloc-free `boajit_rt_f64_to_int32` call
// (x86 SysV XMM0->EAX; AAPCS64 d0->w0) delegating to the `js_to_int32` SSOT.
// These tests lock in NATIVE, bit-exact ToInt32 across the ECMAScript corner
// cases; the general two-operand bitwise operators now ALSO run natively as of
// M1a-2 (`general_bitwise_operators_run_natively` /
// `native_bitwise_corner_cases_match_ecmascript` below). Cranelift Tier-2 keeps
// `F64ToInt32` out of its subset, so these are Tier-1 native-lane tests, gated to
// CNP arches.

/// Asserts `src` runs NATIVELY (no deopt, Tier-1), the JIT result is bit-exact
/// against the interpreter, and equals `expected` (an integer-valued `f64`; the
/// callers pass results that are exactly representable). Bit-exact (`to_bits()`)
/// is used so a wrong sign or a mis-narrowed high bit cannot slip past a
/// tolerance compare. Shared by the ToInt32 and general-bitwise value tests.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(super) fn assert_native_number_value(src: &str, expected: f64) {
    let o = run_both_tier1(src);
    assert!(!o.deopted, "must run natively (no deopt): src={src:?}");
    assert_eq!(o.tier, JitTier::Tier1Baseline, "src={src:?}");
    assert!(o.equivalent, "native JIT must match interpreter: src={src:?}");
    assert_eq!(
        jit_number(&o).to_bits(),
        interp_number(&o).to_bits(),
        "native result must be bit-exact vs the interpreter: src={src:?}"
    );
    assert_eq!(
        interp_number(&o).to_bits(),
        expected.to_bits(),
        "value mismatch: src={src:?} expected={expected} got={}",
        interp_number(&o)
    );
}

/// `| 0` ToInt32 native-value wrapper: the idiom must lower to the native
/// `F64ToInt32`/identity path. Delegates to [`assert_native_number_value`].
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(super) fn assert_toint32_native_value(src: &str, expected: f64) {
    assert_native_number_value(src, expected);
}

/// `(7 / 2) | 0`: `/` is always f64 (3.5), so `| 0` narrows via `F64ToInt32`,
/// truncating TOWARD ZERO to 3. This is the canonical asm.js `(x/2)|0` idiom and
/// the primary load-bearing native case: neuter `F64ToInt32` (backend `supports`
/// or the lowering) and this deopts, tripping `!o.deopted`.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn toint32_truncates_float_toward_zero_natively() {
    assert_toint32_native_value("(7 / 2) | 0", 3.0);
}

/// `(0 - 5.5) | 0`: ToInt32 truncates toward zero for a NEGATIVE operand ⇒ -5
/// (not -6). The negative is built with `0 - 5.5` (unary minus has no native
/// lowering). Locks the sign + toward-zero rounding of the native narrowing.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn toint32_truncates_negative_toward_zero_natively() {
    assert_toint32_native_value("(0 - 5.5) | 0", -5.0);
}

/// `5 | 0` (and `0 | 5`): an already-i32 operand takes the IDENTITY path (no
/// `F64ToInt32`, no runtime call) and returns natively. Also proves the idiom is
/// recognized with the literal `0` on EITHER side.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn toint32_of_i32_is_identity_natively() {
    assert_toint32_native_value("5 | 0", 5.0);
    assert_toint32_native_value("0 | 5", 5.0);
    assert_toint32_native_value("0 | 0", 0.0);
}

/// NaN and both infinities narrow to 0 under ECMAScript ToInt32, natively. `0/0`
/// is NaN, `1/0` is +Inf, `(0-1)/0` is -Inf — each `| 0` ⇒ 0.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn toint32_of_nan_and_infinities_is_zero_natively() {
    assert_toint32_native_value("(0 / 0) | 0", 0.0);
    assert_toint32_native_value("(1 / 0) | 0", 0.0);
    assert_toint32_native_value("((0 - 1) / 0) | 0", 0.0);
}

/// Modular (mod 2^32) wrap, natively and bit-exact. Integer-valued literals that
/// exceed the i32 range parse as `Literal::Num` (f64), so `| 0` routes through
/// `F64ToInt32`: 2^31 wraps to the most-negative i32, 2^32 wraps to 0, and
/// 2^32+1 wraps to 1. This is the semantics `js_to_int32` (the SSOT oracle)
/// defines, executed on the native runtime-call path.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn toint32_modular_wrap_runs_natively() {
    assert_toint32_native_value("2147483648 | 0", -2147483648.0); // 2^31 -> i32::MIN
    assert_toint32_native_value("4294967296 | 0", 0.0); //           2^32 -> 0
    assert_toint32_native_value("4294967297 | 0", 1.0); //         2^32+1 -> 1
}

/// M1a-2: the general two-operand bitwise operators (`& | ^ << >> >>>`) now have
/// a native lowering (they were fail-closed before this milestone). Each must run
/// NATIVELY (no deopt, Tier-1), be bit-exact against the Boa interpreter, and
/// equal the expected value. `& | ^ << >>` yield a signed i32; `>>>` yields an
/// f64 uint32 (Option A). This is the per-operator differential backend coverage:
/// if any op loses its lowering (or the Tier-1 subset drops it), `!o.deopted`
/// trips. (Counterpart to the ToInt32 native tests above.)
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn general_bitwise_operators_run_natively() {
    for (src, expected) in [
        ("1 | 2", 3.0),     // genuine two-operand OR (both non-zero)
        ("5 & 3", 1.0),     // AND
        ("5 ^ 3", 6.0),     // XOR
        ("1 << 4", 16.0),   // left shift
        ("256 >> 2", 64.0), // arithmetic right shift
        ("8 >>> 1", 4.0),   // logical (Uint32) right shift
    ] {
        assert_native_number_value(src, expected);
    }
}
