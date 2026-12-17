//! Pure, allocation-free ECMA-262 transcendental `Math.*` runtime helpers for `cit-js`.
//!
//! Shared across Tier-1 CNP (`x86_64` / `aarch64`), Tier-2 Cranelift, WebAssembly 2.0 JIT,
//! and the IR reference evaluator (`eval_ref`) so every target is bit-for-bit identical to
//! upstream `boa_engine`.

use crate::jit::ir::js_math;

/// Strongly-typed discriminant for unary transcendental `Math.*` operations (`MathUnaryF64`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum MathUnaryOp {
    Sin = 0,
    Cos = 1,
    Tan = 2,
    Asin = 3,
    Acos = 4,
    Atan = 5,
    Sinh = 6,
    Cosh = 7,
    Tanh = 8,
    Asinh = 9,
    Acosh = 10,
    Atanh = 11,
    Exp = 12,
    Expm1 = 13,
    Log = 14,
    Log2 = 15,
    Log10 = 16,
    Log1p = 17,
    Cbrt = 18,
}

impl MathUnaryOp {
    /// Decodes an IR `i32` discriminant back into a [`MathUnaryOp`].
    #[must_use]
    pub const fn from_i32(raw: i32) -> Option<Self> {
        match raw {
            0 => Some(Self::Sin),
            1 => Some(Self::Cos),
            2 => Some(Self::Tan),
            3 => Some(Self::Asin),
            4 => Some(Self::Acos),
            5 => Some(Self::Atan),
            6 => Some(Self::Sinh),
            7 => Some(Self::Cosh),
            8 => Some(Self::Tanh),
            9 => Some(Self::Asinh),
            10 => Some(Self::Acosh),
            11 => Some(Self::Atanh),
            12 => Some(Self::Exp),
            13 => Some(Self::Expm1),
            14 => Some(Self::Log),
            15 => Some(Self::Log2),
            16 => Some(Self::Log10),
            17 => Some(Self::Log1p),
            18 => Some(Self::Cbrt),
            _ => None,
        }
    }

    /// Resolves a JS `Math.<method>` property name into its [`MathUnaryOp`] variant.
    #[must_use]
    pub fn from_js_name(name: &str) -> Option<Self> {
        match name {
            js_math::SIN => Some(Self::Sin),
            js_math::COS => Some(Self::Cos),
            js_math::TAN => Some(Self::Tan),
            js_math::ASIN => Some(Self::Asin),
            js_math::ACOS => Some(Self::Acos),
            js_math::ATAN => Some(Self::Atan),
            js_math::SINH => Some(Self::Sinh),
            js_math::COSH => Some(Self::Cosh),
            js_math::TANH => Some(Self::Tanh),
            js_math::ASINH => Some(Self::Asinh),
            js_math::ACOSH => Some(Self::Acosh),
            js_math::ATANH => Some(Self::Atanh),
            js_math::EXP => Some(Self::Exp),
            js_math::EXPM1 => Some(Self::Expm1),
            js_math::LOG => Some(Self::Log),
            js_math::LOG2 => Some(Self::Log2),
            js_math::LOG10 => Some(Self::Log10),
            js_math::LOG1P => Some(Self::Log1p),
            js_math::CBRT => Some(Self::Cbrt),
            _ => None,
        }
    }
}

/// Strongly-typed discriminant for binary transcendental `Math.*` operations (`MathBinaryF64`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum MathBinaryOp {
    Atan2 = 0,
    Pow = 1,
}

impl MathBinaryOp {
    /// Decodes an IR `i32` discriminant back into a [`MathBinaryOp`].
    #[must_use]
    pub const fn from_i32(raw: i32) -> Option<Self> {
        match raw {
            0 => Some(Self::Atan2),
            1 => Some(Self::Pow),
            _ => None,
        }
    }

    /// Resolves a JS `Math.<method>` property name into its [`MathBinaryOp`] variant.
    #[must_use]
    pub fn from_js_name(name: &str) -> Option<Self> {
        match name {
            js_math::ATAN2 => Some(Self::Atan2),
            js_math::POW => Some(Self::Pow),
            _ => None,
        }
    }
}

/// Pure, allocation-free `extern "C"` runtime dispatcher for ES6 unary `Math.*` functions.
pub extern "C" fn boajit_rt_math_unary(op: i32, x: f64) -> f64 {
    let Some(kind) = MathUnaryOp::from_i32(op) else {
        return f64::NAN;
    };
    match kind {
        MathUnaryOp::Sin => x.sin(),
        MathUnaryOp::Cos => x.cos(),
        MathUnaryOp::Tan => x.tan(),
        MathUnaryOp::Asin => x.asin(),
        MathUnaryOp::Acos => x.acos(),
        MathUnaryOp::Atan => x.atan(),
        MathUnaryOp::Sinh => x.sinh(),
        MathUnaryOp::Cosh => x.cosh(),
        MathUnaryOp::Tanh => x.tanh(),
        MathUnaryOp::Asinh => x.asinh(),
        MathUnaryOp::Acosh => x.acosh(),
        MathUnaryOp::Atanh => x.atanh(),
        MathUnaryOp::Exp => x.exp(),
        MathUnaryOp::Expm1 => x.exp_m1(),
        MathUnaryOp::Log => x.ln(),
        MathUnaryOp::Log2 => x.log2(),
        MathUnaryOp::Log10 => x.log10(),
        MathUnaryOp::Log1p => x.ln_1p(),
        MathUnaryOp::Cbrt => x.cbrt(),
    }
}

/// Pure, allocation-free `extern "C"` runtime dispatcher for ES6 binary `Math.*` functions
/// (`Math.atan2` and ECMA-262 §6.1.6.1.3 `Math.pow`).
pub extern "C" fn boajit_rt_math_binary(op: i32, a: f64, b: f64) -> f64 {
    let Some(kind) = MathBinaryOp::from_i32(op) else {
        return f64::NAN;
    };
    match kind {
        MathBinaryOp::Atan2 => a.atan2(b),
        MathBinaryOp::Pow => {
            if b.is_nan() || (a.abs() == 1.0 && b.is_infinite()) {
                f64::NAN
            } else {
                a.powf(b)
            }
        }
    }
}
