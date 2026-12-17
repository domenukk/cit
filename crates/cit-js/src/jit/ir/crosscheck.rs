//! Cross-checks for the reference oracle `eval_ref` (IC-C / IC-E).
//!
//! `eval_ref` (generated from `ops/*.ops`) is the single semantic authority the
//! differential harness and the SMT encoder both lean on. This module independently
//! validates it two ways, so a mistake in an op's `semantics` string cannot pass
//! silently:
//!
//! * **A. vs. Boa** ([`eval_ref_agrees_with_boa`]): for every op with a faithful
//!   JavaScript equivalent, evaluate concrete operands through `eval_ref` and through
//!   the real Boa interpreter ([`crate::differential::run_interpreter`]) and require
//!   the normalized results to agree.
//! * **B. vs. SMT** ([`eval_ref_agrees_with_smt`]): for every op with a faithful SMT
//!   model (`has_smt_model`), assert with real Z3 ([`crate::smt::check_smtlib2`]) that
//!   the op's `smt_term` applied to the concrete operands is provably equal to the
//!   concrete `eval_ref` result (the negation is UNSAT).
//!
//! Ops with no faithful equivalent are deliberately EXCLUDED and the reason is
//! recorded in [`js_equivalent`] / the SMT filter, so the exclusions are auditable
//! rather than silent:
//!   * `F64ToI32` saturates (`as i32`); JS has no saturating cast and SMT `fp.to_sbv`
//!     is unspecified out of range — excluded from BOTH.
//!   * `ModF64`, `F64ToInt32`, `F64ToI32`, and all `@runtime`/memory ops are `@opaque`
//!     for SMT — excluded from B (but `ModF64`/`F64ToInt32` ARE checked in A).
//!   * `GcSafepoint`, `Load`, `Store`, `GetField`, `Alloc` are effectful
//!     placeholders — excluded from BOTH.

use crate::differential::run_interpreter;
use crate::jit::ir::{eval_ref, IrType, OpCode, OpMeta, ALL_OPS, OP_TABLE};
// `smt_term` is consumed only by the SMT cross-check helpers below, so it is gated
// on `smt` to avoid an unused-import warning under `--no-default-features`.
#[cfg(feature = "smt")]
use crate::jit::ir::smt_term;
#[cfg(feature = "smt")]
use crate::smt::{check_smtlib2, SmtResult};
use crate::value::{JitValue, NormValue, RunResult};

/// Curated i32 operand pairs, covering identities, signs, and 2's-complement extremes.
const I32_PAIRS: &[(i32, i32)] = &[
    (0, 0),
    (1, 2),
    (2, 1),
    (-1, 1),
    (-5, 3),
    (5, -3),
    (i32::MIN, 1),
    (i32::MAX, 1),
    (i32::MAX, i32::MAX),
    (i32::MIN, i32::MIN),
    (123_456, 654_321),
    (-123_456, 654_321),
];

/// Curated i32 unary operands.
const I32_UNARY: &[i32] = &[0, 1, -1, 7, -7, i32::MIN, i32::MAX];

/// Curated f64 operand pairs, covering zero-sign, division/modulo by zero, NaN, and
/// infinities.
const F64_PAIRS: &[(f64, f64)] = &[
    (0.0, 0.0),
    (1.0, 2.0),
    (2.0, 1.0),
    (-1.0, 1.0),
    (1.5, -2.5),
    (7.0, 2.0),
    (5.0, 0.0),
    (-0.0, 0.0),
    (1e10, 1e-10),
    (3.0, 3.0),
    (f64::INFINITY, 1.0),
    (f64::NAN, 1.0),
    (f64::NAN, f64::NAN),
];

/// Curated f64 unary operands (for `F64ToInt32` / `ConstF64`).
const F64_UNARY: &[f64] = &[
    0.0,
    -0.0,
    1.9,
    -1.9,
    3e9,
    4_294_967_297.0,
    1.5,
    -100.5,
    f64::NAN,
    f64::INFINITY,
    f64::NEG_INFINITY,
];

/// Curated bool unary operands (both truth values).
const BOOL_UNARY: &[bool] = &[true, false];

/// The JavaScript expression (with `{a}` / `{b}` operand placeholders) that is
/// semantically equal to `op`, or `None` if `op` has no faithful JS equivalent (the
/// reason is documented at the module level).
fn js_equivalent(op: OpCode) -> Option<&'static str> {
    Some(match op {
        // f64 arithmetic maps directly to JS Number operators (IEEE-754).
        OpCode::AddF64 => "({a}) + ({b})",
        OpCode::SubF64 => "({a}) - ({b})",
        OpCode::MulF64 => "({a}) * ({b})",
        OpCode::DivF64 => "({a}) / ({b})",
        OpCode::ModF64 => "({a}) % ({b})",
        // i32 modular arithmetic: `| 0` forces ECMAScript ToInt32 wrap; `Math.imul`
        // does the exact 32-bit product (a plain `*` would lose precision > 2^53).
        OpCode::AddI32 | OpCode::AddI32Ovf => "(({a}) + ({b})) | 0",
        OpCode::SubI32 | OpCode::SubI32Ovf => "(({a}) - ({b})) | 0",
        OpCode::MulI32 | OpCode::MulI32Ovf => "Math.imul(({a}), ({b}))",
        // i32 bitwise: JS `& | ^ << >> >>>` are defined on ToInt32 of both operands
        // and (except `>>>`) yield a signed i32; `>>>` yields an unsigned uint32
        // (hence the f64-typed UshrI32). JS already masks each shift count to its low
        // 5 bits, matching the stencils' BOAJIT_SHIFT_COUNT_MASK.
        OpCode::BitAndI32 => "(({a}) & ({b}))",
        OpCode::BitOrI32 => "(({a}) | ({b}))",
        OpCode::BitXorI32 => "(({a}) ^ ({b}))",
        OpCode::ShlI32 => "(({a}) << ({b}))",
        OpCode::ShrI32 => "(({a}) >> ({b}))",
        OpCode::UshrI32 => "(({a}) >>> ({b}))",
        // Comparisons (i32 and f64) yield JS booleans; `===`/`!==` avoid coercion.
        OpCode::CmpLtI32 | OpCode::CmpLtF64 => "({a}) < ({b})",
        OpCode::CmpLeI32 | OpCode::CmpLeF64 => "({a}) <= ({b})",
        OpCode::CmpGtI32 | OpCode::CmpGtF64 => "({a}) > ({b})",
        OpCode::CmpGeI32 | OpCode::CmpGeF64 => "({a}) >= ({b})",
        OpCode::CmpEqI32 | OpCode::CmpEqF64 => "({a}) === ({b})",
        OpCode::CmpNeI32 | OpCode::CmpNeF64 => "({a}) !== ({b})",
        // Conversions & constants.
        OpCode::I32ToF64 | OpCode::ConstI32 | OpCode::ConstF64 => "({a})",
        OpCode::ConstNull => "null",
        OpCode::ConstUndefined => "undefined",
        OpCode::IsNull => "({a}) === null",
        OpCode::IsUndefined => "({a}) === undefined",
        OpCode::IsNullOrUndefined => "(({a}) === null || ({a}) === undefined)",
        OpCode::CmpStrictVal => "({a}) === ({b})",
        OpCode::CmpLooseVal => "({a}) == ({b})",
        OpCode::F64ToInt32 => "({a}) | 0",
        // Unary operators (SLICE A). `-x` is IEEE negation; `!x` is logical not on
        // either a Number (NotF64) or a boolean (NotBool) operand.
        OpCode::NegF64 => "-({a})",
        OpCode::NotF64 | OpCode::NotBool => "!({a})",
        OpCode::Clz32 => "Math.clz32({a})",
        OpCode::FroundF64 => "Math.fround({a})",
        OpCode::SqrtF64 => "Math.sqrt({a})",
        OpCode::AbsF64 => "Math.abs({a})",
        // No faithful JS equivalent (see module docs).
        OpCode::F64ToI32
        | OpCode::MathUnaryF64
        | OpCode::MathBinaryF64
        | OpCode::GcSafepoint
        | OpCode::Load
        | OpCode::Store
        | OpCode::GetField
        | OpCode::SetField
        | OpCode::Alloc
        | OpCode::ArrayLen
        | OpCode::GetComputedProp
        | OpCode::DeleteProp
        | OpCode::CallDirect
        | OpCode::CallIndirect
        | OpCode::CreateContext
        | OpCode::LoadContextSlot
        | OpCode::StoreContextSlot
        | OpCode::CreateClosure
        | OpCode::ToBoolVal
        | OpCode::ToNumberVal
        | OpCode::ToPrimitiveVal
        | OpCode::BoxI32Val
        | OpCode::BoxF64Val
        | OpCode::BoxBoolVal
        | OpCode::LoadRaw
        | OpCode::StoreRaw
        | OpCode::GeneratorYield
        | OpCode::AsyncSuspend
        | OpCode::AsyncResolve
        | OpCode::CopyObjectProps
        | OpCode::SliceArray => return None,
    })
}

/// Formats an i32 as a JS numeric literal.
fn js_i32(v: i32) -> String {
    v.to_string()
}

/// Formats an f64 as a JS numeric literal (Rust `Debug` round-trips finite values;
/// non-finite values use the JS global names).
fn js_f64(v: f64) -> String {
    if v.is_nan() {
        "NaN".to_string()
    } else if v.is_infinite() {
        (if v > 0.0 { "Infinity" } else { "-Infinity" }).to_string()
    } else {
        format!("{v:?}")
    }
}

/// Formats a bool as a JS boolean literal.
fn js_bool(v: bool) -> String {
    if v { "true" } else { "false" }.to_string()
}

/// Normalizes an `eval_ref` result to a [`NormValue`] using the op's output type, so
/// it can be compared against Boa's normalized result.
fn norm_of(result: JitValue, out: IrType) -> NormValue {
    match out {
        IrType::I32 => NormValue::Number(f64::from(result.as_i32())),
        IrType::F64 => NormValue::Number(result.as_f64()),
        IrType::Bool => NormValue::Bool(result.as_bool().expect("bool-typed op result")),
        IrType::Val => {
            let tag = result.tag;
            if tag == crate::value::ValueTag::Null as u32 {
                NormValue::Null
            } else if tag == crate::value::ValueTag::Undefined as u32 {
                NormValue::Undefined
            } else if tag == crate::value::ValueTag::Bool as u32 {
                NormValue::Bool(result.payload != 0)
            } else if result.tag == crate::value::ValueTag::Int as u32 {
                NormValue::Number(result.payload as i64 as f64)
            } else if result.tag == crate::value::ValueTag::F64 as u32 {
                NormValue::Number(result.as_f64())
            } else {
                NormValue::Undefined
            }
        }
        other => panic!("op output type {other:?} has no NormValue projection"),
    }
}

/// Evaluates a JS source through Boa and normalizes the value (panicking on throw).
fn boa_norm(js: &str) -> NormValue {
    match run_interpreter(js) {
        RunResult::Value(nv) => nv,
        RunResult::Throw(e) => panic!("Boa threw evaluating `{js}`: {e}"),
    }
}

/// Substitutes `{a}` / `{b}` operand literals into a JS template.
fn fill(template: &str, a: &str, b: Option<&str>) -> String {
    let mut s = template.replace("{a}", a);
    if let Some(b) = b {
        s = s.replace("{b}", b);
    }
    s
}

fn check_op_vs_boa(op: OpCode, meta: &OpMeta, template: &str) -> usize {
    let mut checked = 0_usize;
    match meta.inputs {
        [IrType::I32, IrType::I32] => {
            for &(a, b) in I32_PAIRS {
                let got = eval_ref(op, &[JitValue::i32(a), JitValue::i32(b)]);
                let expected = norm_of(got, meta.output);
                let js = fill(template, &js_i32(a), Some(&js_i32(b)));
                let actual = boa_norm(&js);
                assert!(
                    expected.equiv(&actual),
                    "{op:?}({a}, {b}): eval_ref={expected:?} but Boa `{js}`={actual:?}"
                );
                checked += 1;
            }
        }
        [IrType::F64, IrType::F64] => {
            for &(a, b) in F64_PAIRS {
                let got = eval_ref(op, &[JitValue::f64(a), JitValue::f64(b)]);
                let expected = norm_of(got, meta.output);
                let js = fill(template, &js_f64(a), Some(&js_f64(b)));
                let actual = boa_norm(&js);
                assert!(
                    expected.equiv(&actual),
                    "{op:?}({a:?}, {b:?}): eval_ref={expected:?} but Boa `{js}`={actual:?}"
                );
                checked += 1;
            }
        }
        [IrType::Val, IrType::Val] => {
            checked += check_val_pair_op_vs_boa(op, meta, template);
        }
        [IrType::I32] => {
            for &a in I32_UNARY {
                let got = eval_ref(op, &[JitValue::i32(a)]);
                let expected = norm_of(got, meta.output);
                let js = fill(template, &js_i32(a), None);
                let actual = boa_norm(&js);
                assert!(
                    expected.equiv(&actual),
                    "{op:?}({a}): eval_ref={expected:?} but Boa `{js}`={actual:?}"
                );
                checked += 1;
            }
        }
        [IrType::F64] => {
            for &a in F64_UNARY {
                let got = eval_ref(op, &[JitValue::f64(a)]);
                let expected = norm_of(got, meta.output);
                let js = fill(template, &js_f64(a), None);
                let actual = boa_norm(&js);
                assert!(
                    expected.equiv(&actual),
                    "{op:?}({a:?}): eval_ref={expected:?} but Boa `{js}`={actual:?}"
                );
                checked += 1;
            }
        }
        [IrType::Bool] => {
            for &a in BOOL_UNARY {
                let got = eval_ref(op, &[JitValue::bool(a)]);
                let expected = norm_of(got, meta.output);
                let js = fill(template, &js_bool(a), None);
                let actual = boa_norm(&js);
                assert!(
                    expected.equiv(&actual),
                    "{op:?}({a}): eval_ref={expected:?} but Boa `{js}`={actual:?}"
                );
                checked += 1;
            }
        }
        [IrType::Val] => {
            checked += check_val_unary_op_vs_boa(op, meta, template);
        }
        other => panic!("{op:?} has a JS equivalent but unhandled input shape {other:?}"),
    }
    checked
}

fn check_val_pair_op_vs_boa(op: OpCode, meta: &OpMeta, template: &str) -> usize {
    let val_pairs = [
        (JitValue::null(), "null", JitValue::null(), "null"),
        (JitValue::undefined(), "undefined", JitValue::undefined(), "undefined"),
        (JitValue::null(), "null", JitValue::undefined(), "undefined"),
        (JitValue::i32(42), "42", JitValue::i32(42), "42"),
        (JitValue::i32(10), "10", JitValue::i32(20), "20"),
        (JitValue::bool(true), "true", JitValue::bool(true), "true"),
    ];
    for (a_v, a_js, b_v, b_js) in val_pairs {
        let got = eval_ref(op, &[a_v, b_v]);
        let expected = norm_of(got, meta.output);
        let js = fill(template, a_js, Some(b_js));
        let actual = boa_norm(&js);
        assert!(
            expected.equiv(&actual),
            "{op:?}({a_js}, {b_js}): eval_ref={expected:?} but Boa `{js}`={actual:?}"
        );
    }
    val_pairs.len()
}

fn check_val_unary_op_vs_boa(op: OpCode, meta: &OpMeta, template: &str) -> usize {
    let val_samples = [
        (JitValue::null(), "null"),
        (JitValue::undefined(), "undefined"),
        (JitValue::i32(0), "0"),
        (JitValue::i32(42), "42"),
        (JitValue::bool(true), "true"),
        (JitValue::bool(false), "false"),
    ];
    for (jv, js_str) in val_samples {
        let got = eval_ref(op, &[jv]);
        let expected = norm_of(got, meta.output);
        let js = fill(template, js_str, None);
        let actual = boa_norm(&js);
        assert!(
            expected.equiv(&actual),
            "{op:?}({js_str}): eval_ref={expected:?} but Boa `{js}`={actual:?}"
        );
    }
    val_samples.len()
}

/// Cross-check A: `eval_ref` agrees with the real Boa interpreter for every op that
/// has a faithful JS equivalent.
#[test]
fn eval_ref_agrees_with_boa() {
    let mut checked = 0_usize;
    for (i, &op) in ALL_OPS.iter().enumerate() {
        let Some(template) = js_equivalent(op) else {
            continue;
        };
        checked += check_op_vs_boa(op, &OP_TABLE[i], template);
    }
    assert!(checked > 0, "vs-Boa cross-check exercised no ops");
}

/// SMT literal for an i32 operand: a 32-bit hex bitvector.
#[cfg(feature = "smt")]
fn smt_i32(v: i32) -> String {
    format!("#x{:08x}", v as u32)
}

/// SMT literal for an f64 operand: reinterpret its 64 IEEE bits as a Float64.
#[cfg(feature = "smt")]
fn smt_f64(v: f64) -> String {
    format!("((_ to_fp 11 53) (_ bv{} 64))", v.to_bits())
}

/// Builds the UNSAT obligation "`term` differs from the concrete `eval_ref` result".
/// For floats, two NaNs are treated as equal (their bit payloads may differ between
/// Z3 and Rust); everything else uses structural equality (so `+0`/`-0` must match).
#[cfg(feature = "smt")]
fn disagreement_query(term: &str, result: JitValue, out: IrType) -> String {
    match out {
        IrType::I32 => {
            let res = smt_i32(result.as_i32());
            format!("(assert (not (= {term} {res})))")
        }
        IrType::Bool => {
            let res = if result.as_bool().expect("bool result") { "true" } else { "false" };
            format!("(assert (not (= {term} {res})))")
        }
        IrType::F64 => {
            let res = smt_f64(result.as_f64());
            format!("(assert (not (or (= {term} {res}) (and (fp.isNaN {term}) (fp.isNaN {res})))))")
        }
        other => panic!("op output type {other:?} has no SMT projection"),
    }
}

/// The SMT operand literal for an operand of the given IR type carrying `value`.
#[cfg(feature = "smt")]
fn smt_operand(ty: IrType, value: JitValue) -> String {
    match ty {
        IrType::I32 => smt_i32(value.as_i32()),
        IrType::F64 => smt_f64(value.as_f64()),
        IrType::Bool => {
            if value.as_bool().expect("bool operand") {
                "true".to_string()
            } else {
                "false".to_string()
            }
        }
        other => panic!("no SMT operand literal for type {other:?}"),
    }
}

/// Runs the SMT cross-check for one op over one concrete operand vector.
#[cfg(feature = "smt")]
fn assert_smt_agrees(op: OpCode, out: IrType, operands: &[JitValue], inputs: &[IrType]) {
    let result = eval_ref(op, operands);
    let names: Vec<String> =
        inputs.iter().zip(operands).map(|(&ty, &v)| smt_operand(ty, v)).collect();
    let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let term = smt_term(op, "r", &name_refs).expect("faithful op must yield an SMT term");
    let query = disagreement_query(&term, result, out);
    assert_eq!(
        check_smtlib2(&query),
        SmtResult::Unsat,
        "{op:?} eval_ref disagrees with its SMT model (query: {query})"
    );
}

/// Cross-check B: `eval_ref` agrees with the op's SMT model under real Z3, for every
/// op with a faithful model.
#[cfg(feature = "smt")]
#[test]
fn eval_ref_agrees_with_smt() {
    if !crate::smt::is_z3_available() {
        let term = smt_term(OpCode::AddI32, "r", &["#x00000001", "#x00000002"]).expect("term");
        let query = disagreement_query(&term, JitValue::i32(3), IrType::I32);
        assert_eq!(check_smtlib2(&query), SmtResult::Unknown);
        return;
    }
    let mut checked = 0_usize;
    for (i, &op) in ALL_OPS.iter().enumerate() {
        let meta = &OP_TABLE[i];
        // Only ops with a faithful, pure SMT model participate.
        if !meta.has_smt_model || !meta.pure_semantics {
            continue;
        }
        match meta.inputs {
            [IrType::I32, IrType::I32] => {
                for &(a, b) in I32_PAIRS {
                    assert_smt_agrees(
                        op,
                        meta.output,
                        &[JitValue::i32(a), JitValue::i32(b)],
                        meta.inputs,
                    );
                    checked += 1;
                }
            }
            [IrType::F64, IrType::F64] => {
                for &(a, b) in F64_PAIRS {
                    assert_smt_agrees(
                        op,
                        meta.output,
                        &[JitValue::f64(a), JitValue::f64(b)],
                        meta.inputs,
                    );
                    checked += 1;
                }
            }
            [IrType::I32] => {
                for &a in I32_UNARY {
                    assert_smt_agrees(op, meta.output, &[JitValue::i32(a)], meta.inputs);
                    checked += 1;
                }
            }
            [IrType::F64] => {
                for &a in F64_UNARY {
                    assert_smt_agrees(op, meta.output, &[JitValue::f64(a)], meta.inputs);
                    checked += 1;
                }
            }
            [IrType::Bool] => {
                for &a in BOOL_UNARY {
                    assert_smt_agrees(op, meta.output, &[JitValue::bool(a)], meta.inputs);
                    checked += 1;
                }
            }
            other => panic!("{op:?} has an SMT model but unhandled input shape {other:?}"),
        }
    }
    assert!(checked > 0, "vs-SMT cross-check exercised no ops");
}

/// Negative-control counterpart of [`assert_smt_agrees`]: builds the disagreement
/// query with the SAME `smt_operand` + `smt_term` + [`disagreement_query`] helpers the
/// real cross-check (b) uses, but substitutes a deliberately-WRONG result. A correct
/// query builder MUST make this satisfiable — the ground formula
/// `(not (= <op-term> <wrong-literal>))` is true because the op's SMT term genuinely
/// differs from the poisoned result — so the solver returns [`SmtResult::Sat`].
#[cfg(feature = "smt")]
fn assert_smt_disagrees(
    op: OpCode,
    out: IrType,
    operands: &[JitValue],
    inputs: &[IrType],
    wrong: JitValue,
) {
    let correct = eval_ref(op, operands);
    assert_ne!(
        correct, wrong,
        "{op:?} negative control is vacuous: the poisoned result equals eval_ref"
    );
    let names: Vec<String> =
        inputs.iter().zip(operands).map(|(&ty, &v)| smt_operand(ty, v)).collect();
    let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let term = smt_term(op, "r", &name_refs).expect("faithful op must yield an SMT term");
    let query = disagreement_query(&term, wrong, out);
    assert_eq!(
        check_smtlib2(&query),
        SmtResult::Sat,
        "{op:?} negative control: a wrong result must DISAGREE with the SMT model \
         (SAT), but the query builder returned non-SAT (query: {query})"
    );
}

/// Negative control for cross-check B: prove the disagreement query builder is
/// non-vacuous. If `disagreement_query` / `smt_term` ever produced a tautologically
/// UNSAT formula (an inverted/collapsed negation, a NaN clause that swallows real
/// results, etc.), [`eval_ref_agrees_with_smt`] would pass silently for a genuinely
/// broken op. Here we feed a KNOWN-WRONG result through the exact same builder and
/// require the solver to detect the divergence (SAT) — covering one i32 arm, one bool
/// arm, and one f64 arm of [`disagreement_query`].
#[cfg(feature = "smt")]
#[test]
fn smt_negative_control_wrong_result_goes_sat() {
    if !crate::smt::is_z3_available() {
        let term = smt_term(OpCode::AddI32, "r", &["#x00000001", "#x00000002"]).expect("term");
        let query = disagreement_query(&term, JitValue::i32(99), IrType::I32);
        assert_eq!(check_smtlib2(&query), SmtResult::Unknown);
        return;
    }
    // i32 op: AddI32(1, 2) == 3; poison with 99.
    assert_smt_disagrees(
        OpCode::AddI32,
        IrType::I32,
        &[JitValue::i32(1), JitValue::i32(2)],
        &[IrType::I32, IrType::I32],
        JitValue::i32(99),
    );
    // bool op: CmpLtI32(1, 2) == true; poison with false.
    assert_smt_disagrees(
        OpCode::CmpLtI32,
        IrType::Bool,
        &[JitValue::i32(1), JitValue::i32(2)],
        &[IrType::I32, IrType::I32],
        JitValue::bool(false),
    );
    // f64 op: AddF64(1.0, 2.0) == 3.0; poison with 99.0.
    assert_smt_disagrees(
        OpCode::AddF64,
        IrType::F64,
        &[JitValue::f64(1.0), JitValue::f64(2.0)],
        &[IrType::F64, IrType::F64],
        JitValue::f64(99.0),
    );
}
