//! Canonical comparable normalization of JS runtime values and completions (`NormValue`, `RunResult`).

use super::string_eq_simd_swar;
use boa_engine::{Context, JsValue};

/// Canonical, comparable normalization of a JS result, built ONLY via public boa accessors.
#[derive(Debug, Clone)]
pub enum NormValue {
    /// JS `undefined`.
    Undefined,
    /// JS `null`.
    Null,
    /// A boolean.
    Bool(bool),
    /// A number (Integer + Rational unified as `f64`; `-0.0` canonicalized in [`NormValue::equiv`]).
    Number(f64),
    /// A `BigInt`, as its decimal string.
    BigInt(String),
    /// A string.
    Str(String),
    /// A symbol, as its descriptive string.
    Symbol(String),
    /// Any object (or residual value), as a stable structural summary.
    Object(String),
}

impl NormValue {
    /// Builds from a boa `JsValue` via PUBLIC accessors only. `context` is reserved for
    /// future throwing conversions; M0 uses only infallible, context-free accessors.
    #[must_use]
    pub fn from_js(v: &JsValue, context: &mut Context) -> Self {
        let _ = context;
        if v.is_undefined() {
            return Self::Undefined;
        }
        if v.is_null() {
            return Self::Null;
        }
        if let Some(b) = v.as_boolean() {
            return Self::Bool(b);
        }
        if let Some(n) = v.as_number() {
            return Self::Number(n);
        }
        if let Some(s) = v.as_string() {
            return Self::Str(s.to_std_string_escaped());
        }
        if let Some(bi) = v.as_bigint() {
            return Self::BigInt(bi.to_string());
        }
        if let Some(sym) = v.as_symbol() {
            return Self::Symbol(sym.descriptive_string().to_std_string_escaped());
        }
        Self::Object(v.display().to_string())
    }

    /// Equivalence for differential testing: `NaN == NaN` is true; `-0.0` canonicalized to `+0.0`.
    #[must_use]
    pub fn equiv(&self, other: &NormValue) -> bool {
        match (self, other) {
            (NormValue::Undefined, NormValue::Undefined) | (NormValue::Null, NormValue::Null) => {
                true
            }
            (NormValue::Bool(a), NormValue::Bool(b)) => a == b,
            (NormValue::Number(a), NormValue::Number(b)) => {
                if a.is_nan() && b.is_nan() {
                    true
                } else {
                    let ca = if *a == 0.0 { 0.0 } else { *a };
                    let cb = if *b == 0.0 { 0.0 } else { *b };
                    ca == cb
                }
            }
            (NormValue::BigInt(a), NormValue::BigInt(b))
            | (NormValue::Str(a), NormValue::Str(b))
            | (NormValue::Symbol(a), NormValue::Symbol(b))
            | (NormValue::Object(a), NormValue::Object(b)) => {
                string_eq_simd_swar(a.as_bytes(), b.as_bytes())
            }
            _ => false,
        }
    }

    /// Strict IEEE-754 equivalence preserving signed zero (`-0.0 != +0.0`, `NaN == NaN`).
    #[must_use]
    pub fn equiv_strict_signed_zero(&self, other: &NormValue) -> bool {
        match (self, other) {
            (NormValue::Number(a), NormValue::Number(b)) => {
                (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits()
            }
            _ => self.equiv(other),
        }
    }
}

/// Result of running a program on one engine path.
#[derive(Debug, Clone)]
pub enum RunResult {
    /// The program produced a value.
    Value(NormValue),
    /// The program threw; the string is the normalized error text.
    Throw(String),
}

impl RunResult {
    /// Equivalence for differential testing. Two throws are considered equivalent in M0
    /// (coarse; refined to compare normalized thrown values in a later milestone).
    #[must_use]
    pub fn equiv(&self, other: &RunResult) -> bool {
        match (self, other) {
            (RunResult::Value(a), RunResult::Value(b)) => a.equiv(b),
            (RunResult::Throw(_), RunResult::Throw(_)) => true,
            _ => false,
        }
    }

    /// Strict equivalence preserving signed zero (`-0.0` vs `+0.0`).
    #[must_use]
    pub fn equiv_strict_signed_zero(&self, other: &RunResult) -> bool {
        match (self, other) {
            (RunResult::Value(a), RunResult::Value(b)) => a.equiv_strict_signed_zero(b),
            (RunResult::Throw(_), RunResult::Throw(_)) => true,
            _ => false,
        }
    }

    /// Whether this result is a produced [`RunResult::Value`] (not a throw).
    #[must_use]
    pub fn is_value(&self) -> bool {
        matches!(self, RunResult::Value(_))
    }
}
