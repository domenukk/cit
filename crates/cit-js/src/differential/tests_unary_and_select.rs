use super::tests_numeric::*;
use super::*;

/// Asserts `src` runs NATIVELY on Tier-1 and the JIT Number result is bit-exact
/// against BOTH the interpreter and `expected` (locks the -0.0 sign / value).
/// Not for NaN (use [`assert_unary_native_nan`] — NaN is compared by kind).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn assert_unary_native_number(src: &str, expected: f64) {
    let o = run_both_tier1(src);
    assert!(!o.deopted, "unary must run natively: src={src:?}");
    assert_eq!(o.tier, JitTier::Tier1Baseline, "src={src:?}");
    assert!(o.equivalent, "native JIT must match interpreter: src={src:?}");
    assert_eq!(
        jit_number(&o).to_bits(),
        interp_number(&o).to_bits(),
        "native unary must be bit-exact vs the interpreter: src={src:?}"
    );
    assert_eq!(
        interp_number(&o).to_bits(),
        expected.to_bits(),
        "value mismatch: src={src:?} expected={expected} got={}",
        interp_number(&o)
    );
}

/// Asserts `src` runs NATIVELY on Tier-1 and BOTH sides are NaN (compared by
/// kind, not bits — every NaN is JS-equal; see [`assert_modulo_native_nan`]).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn assert_unary_native_nan(src: &str) {
    let o = run_both_tier1(src);
    assert!(!o.deopted, "unary must run natively: src={src:?}");
    assert_eq!(o.tier, JitTier::Tier1Baseline, "src={src:?}");
    assert!(o.equivalent, "src={src:?}");
    assert!(jit_number(&o).is_nan(), "JIT must be NaN: src={src:?}");
    assert!(interp_number(&o).is_nan(), "interp must be NaN: src={src:?}");
}

/// Asserts `src` runs NATIVELY on Tier-1 and yields the JS boolean `expected`.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn assert_unary_native_bool(src: &str, expected: bool) {
    let o = run_both_tier1(src);
    assert!(!o.deopted, "unary bool must run natively: src={src:?}");
    assert_eq!(o.tier, JitTier::Tier1Baseline, "src={src:?}");
    assert!(o.equivalent, "src={src:?}");
    assert!(
        matches!(o.jit, RunResult::Value(NormValue::Bool(b)) if b == expected),
        "expected {expected} for {src:?}, got {:?}",
        o.jit
    );
}

/// Asserts `src`'s unary operand is out of the numeric subset, so the unit
/// CLEANLY DEOPTS (never miscompiles) and the interpreter's value stands.
fn assert_unary_fails_closed_but_equivalent(src: &str) {
    let o = run_both_tier1(src);
    assert!(o.deopted, "a non-numeric / ceiling unary must fail closed: src={src:?}");
    assert!(o.equivalent, "the deopted unary must match the interpreter: src={src:?}");
}

/// `~x` (bitwise NOT == `ToInt32(x) ^ -1`) runs natively over i32 and f64
/// operands, including a value read from an f64 var (exercises `F64ToInt32`).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn unary_tilde_runs_natively() {
    assert_unary_native_number("~5", -6.0);
    assert_unary_native_number("~0", -1.0);
    // `~-1`: the inner `-1` is NegF64 (f64 -1.0), narrowed by ToInt32 to -1,
    // then `^ -1` == 0 — exercises the NegF64→F64ToInt32→BitXorI32 chain.
    assert_unary_native_number("~-1", 0.0);
    assert_unary_native_number("var a = 2.5; ~a", -3.0);
}

/// `+x` (unary plus == ToNumber) is the identity on an already-numeric operand
/// and runs natively; a non-numeric operand (`+true`) fails closed.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn unary_plus_runs_natively_and_fails_closed_on_bool() {
    assert_unary_native_number("+5", 5.0);
    assert_unary_native_number("+2.5", 2.5);
    // Bool ToNumber is out of the numeric lattice ⇒ clean deopt (interp: +true == 1).
    assert_unary_fails_closed_but_equivalent("+true");
}

/// `-x` (unary minus) runs natively as an IEEE f64 negation for finite values,
/// including 2^31 (which an i32 negate could not represent).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn unary_minus_runs_natively() {
    assert_unary_native_number("-5", -5.0);
    assert_unary_native_number("-2.5", -2.5);
    // 2147483648 == 2^31 overflows i32, so Boa keeps it f64; NegF64 negates it
    // exactly (an i32 two's-complement negate would overflow).
    assert_unary_native_number("-2147483648", -2147483648.0);
    // `-NaN` is still NaN.
    assert_unary_native_nan("-(0/0)");
}

/// SOUNDNESS HEADLINE for Option A (`-x` == `NegF64`, always f64): `-0` must be
/// bit-exact NEGATIVE zero, so `1 / (-0)` is `-Infinity`. A `SubI32Ovf(0, x)`
/// lowering would fold `-0` to `+0` and mint `+Infinity` — a silent miscompile.
/// This asserts the sign bit survives the whole native round-trip.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn unary_minus_preserves_negative_zero_natively() {
    // `-0` itself is bit-exact negative zero.
    assert_unary_native_number("-0", -0.0);
    // …and it propagates: 1 / (-0) === -Infinity (the observable -0 corner).
    assert_unary_native_number("1 / (-0)", f64::NEG_INFINITY);
}

/// `!x` (logical NOT) runs natively across all three operand lanes: i32
/// (falsy-at-zero ⇒ `CmpEqI32`), Bool (`NotBool`), and f64 (`NotF64`, where
/// `+-0` and NaN are the falsy values).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn unary_not_runs_natively_across_lanes() {
    // i32 lane.
    assert_unary_native_bool("!0", true);
    assert_unary_native_bool("!5", false);
    // Bool lane (operand is a nested comparison).
    assert_unary_native_bool("!(1 < 2)", false);
    assert_unary_native_bool("!(2 < 1)", true);
    // f64 lane: 0.0 and NaN are falsy; a non-zero finite is truthy.
    assert_unary_native_bool("!0.0", true);
    assert_unary_native_bool("!2.5", false);
    assert_unary_native_bool("!(0/0)", true);
    // -0.0 is also falsy (built via unary minus).
    assert_unary_native_bool("!(-0.0)", true);
}

/// `!x` on an object operand needs JS ToBoolean (object truthiness), which is
/// out of the numeric lattice ⇒ clean deopt (interp: `!{}` == false).
#[test]
fn unary_not_on_object_fails_closed() {
    assert_unary_fails_closed_but_equivalent("!({})");
}

/// The documented CEILING: `typeof`/`void`/`delete` need string/undefined
/// results the i32/f64/bool lattice does not model, so every one must CLEANLY
/// DEOPT and defer to the interpreter — never partially compile.
#[test]
fn typeof_void_delete_deopt_and_match_interpreter() {
    assert_unary_fails_closed_but_equivalent("typeof 5");
    assert_unary_fails_closed_but_equivalent("void 0");
    assert_unary_fails_closed_but_equivalent("var a = [1, 2]; delete a[0]");
}

/// Cross-arch fail-closed guarantee (mirror of
/// [`float_program_family_is_equivalent_on_every_arch`]): every SLICE A unary
/// program must be equivalent to the interpreter on EVERY arch — executed
/// natively on the CNP lanes, or via a clean whole-unit deopt elsewhere. This
/// is deliberately arch-independent (asserts only equivalence, never the deopt
/// state), guarding the contract the arch-gated native tests cannot.
#[test]
fn unary_program_family_is_equivalent_on_every_arch() {
    for src in [
        "~5",       // bitwise not (i32)
        "~2.5",     // bitwise not (f64 ToInt32)
        "+5",       // unary plus (identity)
        "-5",       // unary minus (i32→f64)
        "-2.5",     // unary minus (f64)
        "-0",       // negative zero
        "1 / (-0)", // -0 propagation ⇒ -Infinity
        "-(0/0)",   // -NaN
        "!0",       // logical not (i32)
        "!5",       // logical not (i32)
        "!(1 < 2)", // logical not (Bool)
        "!2.5",     // logical not (f64)
        "!0.0",     // logical not (f64 zero)
        "!(0/0)",   // logical not (NaN)
        "+true",    // fail-closed ToNumber(bool)
        "!({})",    // fail-closed ToBoolean(object)
        "typeof 5", // ceiling
        "void 0",   // ceiling
    ] {
        let o = run_both_tier1(src);
        assert!(
            o.equivalent,
            "unary program {src:?} must be equivalent on this arch (native or clean deopt)"
        );
    }
}

// --- SLICE B: ternary `?:` and short-circuit `&&`/`||` ----------------------
//
// Reuses the SLICE A native-assert helpers (they assert Tier-1 native ==
// interp == `expected` for a Number/Bool result — nothing unary-specific), plus
// the arch-independent equivalence family that keeps non-CNP arches honest.

/// A ternary with i32 arms runs natively and yields the taken arm's value,
/// including i32-condition truthiness (`CmpNeI32`).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn ternary_i32_runs_natively() {
    assert_unary_native_number("1 < 2 ? 10 : 20", 10.0);
    assert_unary_native_number("2 < 1 ? 10 : 20", 20.0);
    assert_unary_native_number("5 ? 1 : 2", 1.0);
    assert_unary_native_number("0 ? 1 : 2", 2.0);
}

/// Mixed i32/f64 arms unify to f64 and run natively (Tier-1 owns f64 result
/// phis); an f64 condition runs through `NotF64` truthiness.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn ternary_mixed_arms_run_natively_as_f64() {
    assert_unary_native_number("(1 < 2) ? 1 : 2.5", 1.0);
    assert_unary_native_number("(2 < 1) ? 1 : 2.5", 2.5);
    assert_unary_native_number("2.5 ? 10 : 20", 10.0);
    assert_unary_native_number("0.0 ? 10 : 20", 20.0);
}

/// `&&`/`||` return the OPERAND value (not a coerced bool) and short-circuit
/// the rhs; all run natively for numeric operands, and a carried rhs assignment
/// flows out through the join phi only on the taken path.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn logical_short_circuit_runs_natively() {
    assert_unary_native_number("5 && 7", 7.0);
    assert_unary_native_number("0 && 7", 0.0);
    assert_unary_native_number("3 || 9", 3.0);
    assert_unary_native_number("0 || 9", 9.0);
    assert_unary_native_number("let x = 0; 1 && (x = 5); x", 5.0);
    assert_unary_native_number("let x = 0; 0 && (x = 5); x", 0.0);
    assert_unary_native_number("let x = 0; 1 || (x = 5); x", 0.0);
    assert_unary_native_number("let x = 0; 0 || (x = 5); x", 5.0);
}

/// The SLICE B ceiling: a Bool/number-mixed select and a Bool-lhs `&&`
/// with a numeric taken value must CLEANLY DEOPT and defer to the interpreter —
/// never partially compile.
#[test]
fn select_ceiling_deopts_and_matches_interpreter() {
    assert_unary_fails_closed_but_equivalent("(1 < 2) ? (2 < 3) : 5");
    assert_unary_fails_closed_but_equivalent("let x = 0; (1 < 2) && (x = 5); x");
}

/// Arch-independent SLICE B equivalence family (mirror of the unary family):
/// every select program must equal the interpreter on EVERY arch — natively on
/// the CNP lanes, or via a clean whole-unit deopt elsewhere.
#[test]
fn select_program_family_is_equivalent_on_every_arch() {
    for src in [
        "1 < 2 ? 10 : 20",            // ternary (i32 arms)
        "2 < 1 ? 10 : 20",            // ternary else arm
        "(1 < 2) ? 1 : 2.5",          // mixed arms -> f64
        "2.5 ? 10 : 20",              // f64 condition (NotF64)
        "5 && 7",                     // && operand value
        "0 && 7",                     // && short-circuit
        "3 || 9",                     // || short-circuit
        "0 || 9",                     // || operand value
        "0 || 2.5",                   // || with f64 operand
        "let x = 0; 1 && (x = 5); x", // carried assignment via phi
        "let x = 0; 0 || (x = 5); x", // carried assignment via phi
        "1 ?? 2",                     // ceiling (deopt)
        "(1 < 2) ? (2 < 3) : 5",      // bool/number mix (deopt)
    ] {
        let o = run_both_tier1(src);
        assert!(
            o.equivalent,
            "select program {src:?} must be equivalent on this arch (native or clean deopt)"
        );
    }
}
