//! Pure `Math.*` & `Number.*` builtin intrinsics, global `isNaN`/`isFinite`, optional
//! chaining (`?.`), and logical/bitwise compound assignments (`&&=`, `||=`, `??=`, `&=`, `|=`,
//! `^=`, `<<=`, `>>=`, `>>>=`).

use boa_ast::expression::{Optional, OptionalOperation, OptionalOperationKind};

use super::*;
use crate::jit::ir::{js_math, js_number};

const JS_MAX_SAFE_INTEGER: f64 = 9_007_199_254_740_991.0;
const JS_MIN_SAFE_INTEGER: f64 = -9_007_199_254_740_991.0;
const JS_TWO_POW_52: f64 = 4_503_599_627_370_496.0;
const JS_MIN_SUBNORMAL: f64 = f64::from_bits(1);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MathRoundMode {
    Floor,
    Ceil,
    Round,
    Trunc,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MathExtremumKind {
    Min,
    Max,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct OptionalScalarMeta {
    pub is_undef: ValueId,
    pub scalar_val: ValueId,
}

impl Lowerer {
    #[inline]
    fn is_unshadowed_global(&self, sym: Sym) -> bool {
        !self.env.contains_key(&sym) && !self.fn_decls.contains_key(&sym)
    }

    fn is_primitive_for_tonumber(&self, val: ValueId) -> bool {
        match self.func.value_type(val) {
            IrType::I32 | IrType::F64 | IrType::Bool => true,
            IrType::Val => {
                self.optional_scalar_meta.contains_key(&val)
                    || self.string_meta.contains_key(&val)
                    || matches!(
                        self.func.node(val).map(|n| n.op),
                        Some(OpCode::ConstNull | OpCode::ConstUndefined)
                    )
            }
            IrType::Ptr(_) => false,
        }
    }

    fn coerce_builtin_tonumber(&mut self, val: ValueId) -> Result<ValueId, LowerError> {
        if !self.is_primitive_for_tonumber(val) {
            return Err(LowerError::Unsupported(
                "non-primitive object argument to numeric builtin requires ToPrimitive",
            ));
        }
        if let Some(opt) = self.optional_scalar_meta.get(&val).copied() {
            return self.lower_select(
                opt.is_undef,
                |s| Ok(s.func.push_const_f64(s.current, f64::NAN)),
                |s| s.coerce_to_f64(opt.scalar_val),
            );
        }
        match self.func.node(val).map(|n| n.op) {
            Some(OpCode::ConstNull) => Ok(self.func.push_const_f64(self.current, 0.0)),
            Some(OpCode::ConstUndefined) => Ok(self.func.push_const_f64(self.current, f64::NAN)),
            _ => self.coerce_to_f64(val),
        }
    }

    fn coerce_builtin_toint32(&mut self, val: ValueId) -> Result<ValueId, LowerError> {
        if !self.is_primitive_for_tonumber(val) {
            return Err(LowerError::Unsupported(
                "non-primitive object argument to int32 builtin requires ToPrimitive",
            ));
        }
        if let Some(opt) = self.optional_scalar_meta.get(&val).copied() {
            return self.lower_select(
                opt.is_undef,
                |s| Ok(s.func.push_const_i32(s.current, 0)),
                |s| s.lower_to_int32(opt.scalar_val),
            );
        }
        match self.func.node(val).map(|n| n.op) {
            Some(OpCode::ConstNull | OpCode::ConstUndefined) => {
                Ok(self.func.push_const_i32(self.current, 0))
            }
            _ => self.lower_to_int32(val),
        }
    }

    pub(super) fn try_lower_builtin_const_prop(
        &mut self,
        simple: &boa_ast::expression::access::SimplePropertyAccess,
    ) -> Option<ValueId> {
        let (Expression::Identifier(obj_id), PropertyAccessField::Const(prop_id)) =
            (simple.target(), simple.field())
        else {
            return None;
        };
        if !self.is_unshadowed_global(obj_id.sym()) {
            return None;
        }
        let (obj_name, prop_name) = {
            let interner = self.interner.borrow();
            let o = interner.resolve(obj_id.sym())?.utf8()?.to_string();
            let p = interner.resolve(prop_id.sym())?.utf8()?.to_string();
            (o, p)
        };
        let const_f64 = match (obj_name.as_str(), prop_name.as_str()) {
            (js_ident::NUMBER, js_number::MAX_SAFE_INTEGER) => JS_MAX_SAFE_INTEGER,
            (js_ident::NUMBER, js_number::MIN_SAFE_INTEGER) => JS_MIN_SAFE_INTEGER,
            (js_ident::NUMBER, js_number::EPSILON) => f64::EPSILON,
            (js_ident::NUMBER, js_number::NAN) => f64::NAN,
            (js_ident::NUMBER, js_number::POSITIVE_INFINITY) => f64::INFINITY,
            (js_ident::NUMBER, js_number::NEGATIVE_INFINITY) => f64::NEG_INFINITY,
            (js_ident::NUMBER, js_number::MAX_VALUE) => f64::MAX,
            (js_ident::NUMBER, js_number::MIN_VALUE) => JS_MIN_SUBNORMAL,
            (js_ident::MATH, js_math::PI) => std::f64::consts::PI,
            (js_ident::MATH, js_math::E) => std::f64::consts::E,
            (js_ident::MATH, js_math::LN2) => std::f64::consts::LN_2,
            (js_ident::MATH, js_math::LN10) => std::f64::consts::LN_10,
            (js_ident::MATH, js_math::LOG2E) => std::f64::consts::LOG2_E,
            (js_ident::MATH, js_math::LOG10E) => std::f64::consts::LOG10_E,
            (js_ident::MATH, js_math::SQRT2) => std::f64::consts::SQRT_2,
            (js_ident::MATH, js_math::SQRT1_2) => std::f64::consts::FRAC_1_SQRT_2,
            _ => return None,
        };
        Some(self.func.push_const_f64(self.current, const_f64))
    }

    fn eval_all_call_args(&mut self, args: &[Expression]) -> Result<Vec<ValueId>, LowerError> {
        let mut out = Vec::with_capacity(args.len());
        for expr in args {
            if matches!(expr, Expression::Spread(_)) {
                return Err(LowerError::Unsupported("spread in builtin call"));
            }
            out.push(self.lower_expr(expr)?);
        }
        Ok(out)
    }

    fn emit_f64_is_integer_check(
        &mut self,
        xf: ValueId,
        max_abs: f64,
    ) -> Result<ValueId, LowerError> {
        let ax = self.func.push_unary(self.current, PushableOp::AbsF64, xf, IrType::F64);
        let in_bound = if max_abs.is_infinite() {
            let inf = self.func.push_const_f64(self.current, f64::INFINITY);
            self.func.push_binary(self.current, PushableOp::CmpLtF64, ax, inf, IrType::Bool)
        } else {
            let cap = self.func.push_const_f64(self.current, max_abs);
            self.func.push_binary(self.current, PushableOp::CmpLeF64, ax, cap, IrType::Bool)
        };
        self.lower_select(
            in_bound,
            |s| {
                let two52 = s.func.push_const_f64(s.current, JS_TWO_POW_52);
                let ge_two52 =
                    s.func.push_binary(s.current, PushableOp::CmpGeF64, ax, two52, IrType::Bool);
                s.lower_select(
                    ge_two52,
                    |s2| Ok(s2.push_const_bool(true)),
                    |s2| {
                        let shifted = s2.func.push_binary(
                            s2.current,
                            PushableOp::AddF64,
                            ax,
                            two52,
                            IrType::F64,
                        );
                        let unshifted = s2.func.push_binary(
                            s2.current,
                            PushableOp::SubF64,
                            shifted,
                            two52,
                            IrType::F64,
                        );
                        Ok(s2.func.push_binary(
                            s2.current,
                            PushableOp::CmpEqF64,
                            unshifted,
                            ax,
                            IrType::Bool,
                        ))
                    },
                )
            },
            |s| Ok(s.push_const_bool(false)),
        )
    }

    fn lower_number_static_call(
        &mut self,
        method: &str,
        args: &[Expression],
    ) -> Result<Option<ValueId>, LowerError> {
        if !matches!(
            method,
            js_number::IS_INTEGER
                | js_number::IS_SAFE_INTEGER
                | js_number::IS_FINITE
                | js_number::IS_NAN
        ) {
            return Ok(None);
        }
        let vals = self.eval_all_call_args(args)?;
        let Some(&arg0) = vals.first() else {
            return Ok(Some(self.push_const_bool(false)));
        };
        if let Some(opt) = self.optional_scalar_meta.get(&arg0).copied() {
            return self
                .lower_select(
                    opt.is_undef,
                    |s| Ok(s.push_const_bool(false)),
                    |s| s.eval_number_predicate_on_scalar(method, opt.scalar_val),
                )
                .map(Some);
        }
        self.eval_number_predicate_on_scalar(method, arg0).map(Some)
    }

    fn eval_number_predicate_on_scalar(
        &mut self,
        method: &str,
        arg0: ValueId,
    ) -> Result<ValueId, LowerError> {
        match self.func.value_type(arg0) {
            IrType::I32 => Ok(self.push_const_bool(method != js_number::IS_NAN)),
            IrType::F64 => match method {
                js_number::IS_NAN => Ok(self.func.push_binary(
                    self.current,
                    PushableOp::CmpNeF64,
                    arg0,
                    arg0,
                    IrType::Bool,
                )),
                js_number::IS_FINITE => {
                    let ax =
                        self.func.push_unary(self.current, PushableOp::AbsF64, arg0, IrType::F64);
                    let inf = self.func.push_const_f64(self.current, f64::INFINITY);
                    Ok(self.func.push_binary(
                        self.current,
                        PushableOp::CmpLtF64,
                        ax,
                        inf,
                        IrType::Bool,
                    ))
                }
                js_number::IS_INTEGER => self.emit_f64_is_integer_check(arg0, f64::INFINITY),
                js_number::IS_SAFE_INTEGER => {
                    self.emit_f64_is_integer_check(arg0, JS_MAX_SAFE_INTEGER)
                }
                _ => unreachable!(),
            },
            IrType::Bool | IrType::Val | IrType::Ptr(_) => Ok(self.push_const_bool(false)),
        }
    }

    fn lower_math_hypot(&mut self, vals: &[ValueId]) -> Result<ValueId, LowerError> {
        let mut coerced = Vec::with_capacity(vals.len());
        for &v in vals {
            coerced.push(self.coerce_builtin_tonumber(v)?);
        }
        match coerced.as_slice() {
            [] => Ok(self.func.push_const_f64(self.current, 0.0)),
            [x] => Ok(self.func.push_unary(self.current, PushableOp::AbsF64, *x, IrType::F64)),
            [x, y] => self.emit_hypot2(*x, *y),
            _ => Err(LowerError::Unsupported("Math.hypot with >2 arguments")),
        }
    }

    fn emit_hypot2(&mut self, x: ValueId, y: ValueId) -> Result<ValueId, LowerError> {
        let ax = self.func.push_unary(self.current, PushableOp::AbsF64, x, IrType::F64);
        let ay = self.func.push_unary(self.current, PushableOp::AbsF64, y, IrType::F64);
        let inf = self.func.push_const_f64(self.current, f64::INFINITY);
        let x_inf =
            self.func.push_binary(self.current, PushableOp::CmpEqF64, ax, inf, IrType::Bool);
        let y_inf =
            self.func.push_binary(self.current, PushableOp::CmpEqF64, ay, inf, IrType::Bool);
        let any_inf = self.lower_select(x_inf, |s| Ok(s.push_const_bool(true)), |_| Ok(y_inf))?;
        self.lower_select(
            any_inf,
            |s| Ok(s.func.push_const_f64(s.current, f64::INFINITY)),
            |s| {
                let x_nan =
                    s.func.push_binary(s.current, PushableOp::CmpNeF64, ax, ax, IrType::Bool);
                let y_nan =
                    s.func.push_binary(s.current, PushableOp::CmpNeF64, ay, ay, IrType::Bool);
                let any_nan =
                    s.lower_select(x_nan, |s2| Ok(s2.push_const_bool(true)), |_| Ok(y_nan))?;
                s.lower_select(
                    any_nan,
                    |s2| Ok(s2.func.push_const_f64(s2.current, f64::NAN)),
                    |s2| {
                        let x_gt = s2.func.push_binary(
                            s2.current,
                            PushableOp::CmpGtF64,
                            ax,
                            ay,
                            IrType::Bool,
                        );
                        let hi = s2.lower_select(x_gt, |_| Ok(ax), |_| Ok(ay))?;
                        let lo = s2.lower_select(x_gt, |_| Ok(ay), |_| Ok(ax))?;
                        let zero = s2.func.push_const_f64(s2.current, 0.0);
                        let is_zero = s2.func.push_binary(
                            s2.current,
                            PushableOp::CmpEqF64,
                            hi,
                            zero,
                            IrType::Bool,
                        );
                        s2.lower_select(
                            is_zero,
                            |s3| Ok(s3.func.push_const_f64(s3.current, 0.0)),
                            |s3| {
                                let r = s3.func.push_binary(
                                    s3.current,
                                    PushableOp::DivF64,
                                    lo,
                                    hi,
                                    IrType::F64,
                                );
                                let r2 = s3.func.push_binary(
                                    s3.current,
                                    PushableOp::MulF64,
                                    r,
                                    r,
                                    IrType::F64,
                                );
                                let one = s3.func.push_const_f64(s3.current, 1.0);
                                let sum = s3.func.push_binary(
                                    s3.current,
                                    PushableOp::AddF64,
                                    one,
                                    r2,
                                    IrType::F64,
                                );
                                let root = s3.func.push_unary(
                                    s3.current,
                                    PushableOp::SqrtF64,
                                    sum,
                                    IrType::F64,
                                );
                                Ok(s3.func.push_binary(
                                    s3.current,
                                    PushableOp::MulF64,
                                    hi,
                                    root,
                                    IrType::F64,
                                ))
                            },
                        )
                    },
                )
            },
        )
    }

    fn emit_trunc_magnitude(&mut self, ax: ValueId) -> Result<ValueId, LowerError> {
        let two52 = self.func.push_const_f64(self.current, JS_TWO_POW_52);
        let shifted =
            self.func.push_binary(self.current, PushableOp::AddF64, ax, two52, IrType::F64);
        let r_pos =
            self.func.push_binary(self.current, PushableOp::SubF64, shifted, two52, IrType::F64);
        let overshot =
            self.func.push_binary(self.current, PushableOp::CmpGtF64, r_pos, ax, IrType::Bool);
        self.lower_select(
            overshot,
            |s| {
                let one = s.func.push_const_f64(s.current, 1.0);
                Ok(s.func.push_binary(s.current, PushableOp::SubF64, r_pos, one, IrType::F64))
            },
            |_| Ok(r_pos),
        )
    }

    fn emit_f64_round_ties_pos_inf(
        &mut self,
        is_neg: ValueId,
        ax: ValueId,
        trunc_mag: ValueId,
    ) -> Result<ValueId, LowerError> {
        // `ax - trunc_mag` is exact in IEEE-754 by Sterbenz's Lemma for all 0 < ax < 2^52,
        // avoiding the classic `floor(0.49999999999999994 + 0.5)` double-rounding bug.
        let frac =
            self.func.push_binary(self.current, PushableOp::SubF64, ax, trunc_mag, IrType::F64);
        let half = self.func.push_const_f64(self.current, 0.5);
        self.lower_select(
            is_neg,
            |s| {
                let gt_half =
                    s.func.push_binary(s.current, PushableOp::CmpGtF64, frac, half, IrType::Bool);
                s.lower_select(
                    gt_half,
                    |s2| {
                        let one = s2.func.push_const_f64(s2.current, 1.0);
                        let up = s2.func.push_binary(
                            s2.current,
                            PushableOp::AddF64,
                            trunc_mag,
                            one,
                            IrType::F64,
                        );
                        Ok(s2.func.push_unary(s2.current, PushableOp::NegF64, up, IrType::F64))
                    },
                    |s2| {
                        Ok(s2.func.push_unary(
                            s2.current,
                            PushableOp::NegF64,
                            trunc_mag,
                            IrType::F64,
                        ))
                    },
                )
            },
            |s| {
                let ge_half =
                    s.func.push_binary(s.current, PushableOp::CmpGeF64, frac, half, IrType::Bool);
                s.lower_select(
                    ge_half,
                    |s2| {
                        let one = s2.func.push_const_f64(s2.current, 1.0);
                        Ok(s2.func.push_binary(
                            s2.current,
                            PushableOp::AddF64,
                            trunc_mag,
                            one,
                            IrType::F64,
                        ))
                    },
                    |_| Ok(trunc_mag),
                )
            },
        )
    }

    fn emit_f64_round_in_window(
        &mut self,
        mode: MathRoundMode,
        xf: ValueId,
        ax: ValueId,
    ) -> Result<ValueId, LowerError> {
        let trunc_mag = self.emit_trunc_magnitude(ax)?;
        let zero = self.func.push_const_f64(self.current, 0.0);
        let is_neg =
            self.func.push_binary(self.current, PushableOp::CmpLtF64, xf, zero, IrType::Bool);
        match mode {
            MathRoundMode::Trunc => self.lower_select(
                is_neg,
                |s| Ok(s.func.push_unary(s.current, PushableOp::NegF64, trunc_mag, IrType::F64)),
                |_| Ok(trunc_mag),
            ),
            MathRoundMode::Floor => self.lower_select(
                is_neg,
                |s| {
                    let exact = s.func.push_binary(
                        s.current,
                        PushableOp::CmpEqF64,
                        trunc_mag,
                        ax,
                        IrType::Bool,
                    );
                    s.lower_select(
                        exact,
                        |_| Ok(xf),
                        |s2| {
                            let one = s2.func.push_const_f64(s2.current, 1.0);
                            let up = s2.func.push_binary(
                                s2.current,
                                PushableOp::AddF64,
                                trunc_mag,
                                one,
                                IrType::F64,
                            );
                            Ok(s2.func.push_unary(s2.current, PushableOp::NegF64, up, IrType::F64))
                        },
                    )
                },
                |_| Ok(trunc_mag),
            ),
            MathRoundMode::Ceil => self.lower_select(
                is_neg,
                |s| Ok(s.func.push_unary(s.current, PushableOp::NegF64, trunc_mag, IrType::F64)),
                |s| {
                    let exact = s.func.push_binary(
                        s.current,
                        PushableOp::CmpEqF64,
                        trunc_mag,
                        ax,
                        IrType::Bool,
                    );
                    s.lower_select(
                        exact,
                        |_| Ok(trunc_mag),
                        |s2| {
                            let one = s2.func.push_const_f64(s2.current, 1.0);
                            Ok(s2.func.push_binary(
                                s2.current,
                                PushableOp::AddF64,
                                trunc_mag,
                                one,
                                IrType::F64,
                            ))
                        },
                    )
                },
            ),
            MathRoundMode::Round => self.emit_f64_round_ties_pos_inf(is_neg, ax, trunc_mag),
        }
    }

    fn lower_math_round(
        &mut self,
        mode: MathRoundMode,
        vals: &[ValueId],
    ) -> Result<ValueId, LowerError> {
        let Some(&arg0) = vals.first() else {
            return Ok(self.func.push_const_f64(self.current, f64::NAN));
        };
        if self.func.value_type(arg0) == IrType::I32 {
            return Ok(arg0);
        }
        let xf = self.coerce_builtin_tonumber(arg0)?;
        let ax = self.func.push_unary(self.current, PushableOp::AbsF64, xf, IrType::F64);
        let two52 = self.func.push_const_f64(self.current, JS_TWO_POW_52);
        let in_window =
            self.func.push_binary(self.current, PushableOp::CmpLtF64, ax, two52, IrType::Bool);
        self.lower_select(
            in_window,
            |s| {
                let zero = s.func.push_const_f64(s.current, 0.0);
                let is_zero =
                    s.func.push_binary(s.current, PushableOp::CmpEqF64, xf, zero, IrType::Bool);
                s.lower_select(is_zero, |_| Ok(xf), |s2| s2.emit_f64_round_in_window(mode, xf, ax))
            },
            |_| Ok(xf),
        )
    }

    fn emit_f64_minmax2(
        &mut self,
        kind: MathExtremumKind,
        af: ValueId,
        bf: ValueId,
    ) -> Result<ValueId, LowerError> {
        let a_nan = self.func.push_binary(self.current, PushableOp::CmpNeF64, af, af, IrType::Bool);
        let b_nan = self.func.push_binary(self.current, PushableOp::CmpNeF64, bf, bf, IrType::Bool);
        let any_nan = self.lower_select(a_nan, |s| Ok(s.push_const_bool(true)), |_| Ok(b_nan))?;
        let cmp_op = match kind {
            MathExtremumKind::Min => PushableOp::CmpLtF64,
            MathExtremumKind::Max => PushableOp::CmpGtF64,
        };
        self.lower_select(
            any_nan,
            |s| Ok(s.func.push_const_f64(s.current, f64::NAN)),
            |s| {
                let a_wins = s.func.push_binary(s.current, cmp_op, af, bf, IrType::Bool);
                s.lower_select(
                    a_wins,
                    |_| Ok(af),
                    |s2| {
                        let b_wins = s2.func.push_binary(s2.current, cmp_op, bf, af, IrType::Bool);
                        s2.lower_select(
                            b_wins,
                            |_| Ok(bf),
                            |s3| {
                                // `af == bf`: distinguish `-0.0` vs `+0.0` via `1.0 / af` sign.
                                let one = s3.func.push_const_f64(s3.current, 1.0);
                                let zero = s3.func.push_const_f64(s3.current, 0.0);
                                let recip = s3.func.push_binary(
                                    s3.current,
                                    PushableOp::DivF64,
                                    one,
                                    af,
                                    IrType::F64,
                                );
                                let pick_a = s3.func.push_binary(
                                    s3.current,
                                    cmp_op,
                                    recip,
                                    zero,
                                    IrType::Bool,
                                );
                                s3.lower_select(pick_a, |_| Ok(af), |_| Ok(bf))
                            },
                        )
                    },
                )
            },
        )
    }

    fn lower_math_minmax(
        &mut self,
        kind: MathExtremumKind,
        vals: &[ValueId],
    ) -> Result<ValueId, LowerError> {
        match vals {
            [] => {
                let identity = match kind {
                    MathExtremumKind::Min => f64::INFINITY,
                    MathExtremumKind::Max => f64::NEG_INFINITY,
                };
                Ok(self.func.push_const_f64(self.current, identity))
            }
            [a] => {
                if self.func.value_type(*a) == IrType::I32 {
                    Ok(*a)
                } else {
                    self.coerce_builtin_tonumber(*a)
                }
            }
            [a, b] => {
                if self.func.value_type(*a) == IrType::I32
                    && self.func.value_type(*b) == IrType::I32
                {
                    let cmp_op = match kind {
                        MathExtremumKind::Min => PushableOp::CmpLtI32,
                        MathExtremumKind::Max => PushableOp::CmpGtI32,
                    };
                    let cond = self.func.push_binary(self.current, cmp_op, *a, *b, IrType::Bool);
                    return self.lower_select(cond, |_| Ok(*a), |_| Ok(*b));
                }
                let af = self.coerce_builtin_tonumber(*a)?;
                let bf = self.coerce_builtin_tonumber(*b)?;
                self.emit_f64_minmax2(kind, af, bf)
            }
            _ => Err(LowerError::Unsupported("Math.min/max with >2 arguments")),
        }
    }

    fn lower_math_sign(&mut self, vals: &[ValueId]) -> Result<ValueId, LowerError> {
        let xf = match vals.first() {
            Some(&v) => self.coerce_builtin_tonumber(v)?,
            None => return Ok(self.func.push_const_f64(self.current, f64::NAN)),
        };
        let zero = self.func.push_const_f64(self.current, 0.0);
        let gt_zero =
            self.func.push_binary(self.current, PushableOp::CmpGtF64, xf, zero, IrType::Bool);
        self.lower_select(
            gt_zero,
            |s| Ok(s.func.push_const_f64(s.current, 1.0)),
            |s| {
                let lt_zero =
                    s.func.push_binary(s.current, PushableOp::CmpLtF64, xf, zero, IrType::Bool);
                s.lower_select(
                    lt_zero,
                    |s2| Ok(s2.func.push_const_f64(s2.current, -1.0)),
                    |_| Ok(xf),
                )
            },
        )
    }

    fn lower_math_transcendental(
        &mut self,
        unary: Option<crate::value::MathUnaryOp>,
        binary: Option<crate::value::MathBinaryOp>,
        vals: &[ValueId],
    ) -> Result<Option<ValueId>, LowerError> {
        if let Some(op) = unary {
            let xf = match vals.first() {
                Some(&v) => self.coerce_builtin_tonumber(v)?,
                None => self.func.push_const_f64(self.current, f64::NAN),
            };
            let op_id = self.func.push_const_i32(self.current, op as i32);
            return Ok(Some(self.func.push_binary(
                self.current,
                PushableOp::MathUnaryF64,
                op_id,
                xf,
                IrType::F64,
            )));
        }
        if let Some(op) = binary {
            let af = match vals.first() {
                Some(&v) => self.coerce_builtin_tonumber(v)?,
                None => self.func.push_const_f64(self.current, f64::NAN),
            };
            let bf = match vals.get(1) {
                Some(&v) => self.coerce_builtin_tonumber(v)?,
                None => self.func.push_const_f64(self.current, f64::NAN),
            };
            let op_id = self.func.push_const_i32(self.current, op as i32);
            return Ok(Some(self.func.push_ternary(
                self.current,
                PushableOp::MathBinaryF64,
                op_id,
                af,
                bf,
                IrType::F64,
            )));
        }
        Ok(None)
    }

    fn lower_math_static_call(
        &mut self,
        method: &str,
        args: &[Expression],
    ) -> Result<Option<ValueId>, LowerError> {
        let unary_math = crate::value::MathUnaryOp::from_js_name(method);
        let binary_math = crate::value::MathBinaryOp::from_js_name(method);
        if unary_math.is_none()
            && binary_math.is_none()
            && !matches!(
                method,
                js_math::IMUL
                    | js_math::CLZ32
                    | js_math::FROUND
                    | js_math::SIGN
                    | js_math::HYPOT
                    | js_math::ABS
                    | js_math::SQRT
                    | js_math::FLOOR
                    | js_math::CEIL
                    | js_math::ROUND
                    | js_math::TRUNC
                    | js_math::MIN
                    | js_math::MAX
            )
        {
            return Ok(None);
        }
        let vals = self.eval_all_call_args(args)?;
        if let Some(res) = self.lower_math_transcendental(unary_math, binary_math, &vals)? {
            return Ok(Some(res));
        }
        let res = match method {
            js_math::IMUL => {
                let a = match vals.first() {
                    Some(&v) => self.coerce_builtin_toint32(v)?,
                    None => self.func.push_const_i32(self.current, 0),
                };
                let b = match vals.get(1) {
                    Some(&v) => self.coerce_builtin_toint32(v)?,
                    None => self.func.push_const_i32(self.current, 0),
                };
                self.func.push_binary(self.current, PushableOp::MulI32, a, b, IrType::I32)
            }
            js_math::CLZ32 => {
                let a = match vals.first() {
                    Some(&v) => self.coerce_builtin_toint32(v)?,
                    None => self.func.push_const_i32(self.current, 0),
                };
                self.func.push_unary(self.current, PushableOp::Clz32, a, IrType::I32)
            }
            js_math::FROUND | js_math::ABS | js_math::SQRT => {
                let xf = match vals.first() {
                    Some(&v) => self.coerce_builtin_tonumber(v)?,
                    None => self.func.push_const_f64(self.current, f64::NAN),
                };
                let op = match method {
                    js_math::FROUND => PushableOp::FroundF64,
                    js_math::ABS => PushableOp::AbsF64,
                    _ => PushableOp::SqrtF64,
                };
                self.func.push_unary(self.current, op, xf, IrType::F64)
            }
            js_math::SIGN => self.lower_math_sign(&vals)?,
            js_math::HYPOT => self.lower_math_hypot(&vals)?,
            js_math::FLOOR => self.lower_math_round(MathRoundMode::Floor, &vals)?,
            js_math::CEIL => self.lower_math_round(MathRoundMode::Ceil, &vals)?,
            js_math::ROUND => self.lower_math_round(MathRoundMode::Round, &vals)?,
            js_math::TRUNC => self.lower_math_round(MathRoundMode::Trunc, &vals)?,
            js_math::MIN => self.lower_math_minmax(MathExtremumKind::Min, &vals)?,
            js_math::MAX => self.lower_math_minmax(MathExtremumKind::Max, &vals)?,
            _ => unreachable!(),
        };
        Ok(Some(res))
    }

    pub(super) fn try_lower_builtin_call(
        &mut self,
        call: &Call,
    ) -> Result<Option<ValueId>, LowerError> {
        match call.function() {
            Expression::Identifier(ident) if self.is_unshadowed_global(ident.sym()) => {
                let name = self
                    .interner
                    .borrow()
                    .resolve(ident.sym())
                    .and_then(|s| s.utf8().map(str::to_string));
                let Some(fn_name) = name else {
                    return Ok(None);
                };
                if fn_name != js_ident::IS_NAN && fn_name != js_ident::IS_FINITE {
                    return Ok(None);
                }
                let vals = self.eval_all_call_args(call.args())?;
                let xf = match vals.first() {
                    Some(&v) => self.coerce_builtin_tonumber(v)?,
                    None => self.func.push_const_f64(self.current, f64::NAN),
                };
                if fn_name == js_ident::IS_NAN {
                    Ok(Some(self.func.push_binary(
                        self.current,
                        PushableOp::CmpNeF64,
                        xf,
                        xf,
                        IrType::Bool,
                    )))
                } else {
                    let ax =
                        self.func.push_unary(self.current, PushableOp::AbsF64, xf, IrType::F64);
                    let inf = self.func.push_const_f64(self.current, f64::INFINITY);
                    Ok(Some(self.func.push_binary(
                        self.current,
                        PushableOp::CmpLtF64,
                        ax,
                        inf,
                        IrType::Bool,
                    )))
                }
            }
            Expression::PropertyAccess(PropertyAccess::Simple(simple)) => {
                let (Expression::Identifier(obj_id), PropertyAccessField::Const(prop_id)) =
                    (simple.target(), simple.field())
                else {
                    return Ok(None);
                };
                if !self.is_unshadowed_global(obj_id.sym()) {
                    return Ok(None);
                }
                let (obj_name, prop_name) = {
                    let interner = self.interner.borrow();
                    let Some(o) =
                        interner.resolve(obj_id.sym()).and_then(|s| s.utf8().map(str::to_string))
                    else {
                        return Ok(None);
                    };
                    let Some(p) =
                        interner.resolve(prop_id.sym()).and_then(|s| s.utf8().map(str::to_string))
                    else {
                        return Ok(None);
                    };
                    (o, p)
                };
                match obj_name.as_str() {
                    js_ident::MATH => self.lower_math_static_call(&prop_name, call.args()),
                    js_ident::NUMBER => self.lower_number_static_call(&prop_name, call.args()),
                    _ => Ok(None),
                }
            }
            _ => Ok(None),
        }
    }

    pub(super) fn lower_optional(&mut self, opt: &Optional) -> Result<ValueId, LowerError> {
        let base = self.lower_expr(opt.target())?;
        self.lower_optional_chain(base, opt.chain())
    }

    fn lower_optional_step_non_nullish(
        &mut self,
        cur: ValueId,
        kind: &OptionalOperationKind,
    ) -> Result<ValueId, LowerError> {
        match kind {
            OptionalOperationKind::SimplePropertyAccess { field } => match field {
                PropertyAccessField::Const(ident) => self.lower_dot_access(cur, ident),
                PropertyAccessField::Expr(idx_expr) => self.lower_bracket_access(cur, idx_expr),
            },
            OptionalOperationKind::Call { args } => {
                if let Some(&fn_sym) = self.function_meta.get(&cur) {
                    if let Some(fn_decl) = self.fn_decls.get(&fn_sym).cloned() {
                        return self.lower_direct_fn_decl_call(fn_sym, &fn_decl, args);
                    }
                }
                Err(LowerError::Unsupported("optional call on dynamic callee"))
            }
            OptionalOperationKind::PrivatePropertyAccess { .. } => {
                Err(LowerError::Unsupported("private property in optional chain"))
            }
        }
    }

    fn push_default_scalar(&mut self, ty: IrType) -> ValueId {
        match ty {
            IrType::I32 => self.func.push_const_i32(self.current, 0),
            IrType::F64 => self.func.push_const_f64(self.current, 0.0),
            IrType::Bool => self.push_const_bool(false),
            IrType::Val | IrType::Ptr(_) => self.func.get_or_create_const_undefined(),
        }
    }

    fn finish_optional_scalar_join(
        &mut self,
        join: BlockId,
        (then_exit, mut then_args): (BlockId, Vec<ValueId>),
        (else_exit, mut else_args): (BlockId, Vec<ValueId>),
        (carried, join_carried): (&[Sym], &[ValueId]),
        (else_undef, else_scalar, scalar_ty): (ValueId, ValueId, IrType),
    ) -> ValueId {
        self.current = then_exit;
        let t_undef = self.push_const_bool(true);
        let t_zero = self.push_default_scalar(scalar_ty);
        then_args.push(t_undef);
        then_args.push(t_zero);
        else_args.push(else_undef);
        else_args.push(else_scalar);
        let phi_undef = self.func.add_block_param(join, IrType::Bool);
        let phi_scalar = self.func.add_block_param(join, scalar_ty);
        self.func.set_terminator(then_exit, Terminator::Jump { target: join, args: then_args });
        self.func.set_terminator(else_exit, Terminator::Jump { target: join, args: else_args });
        self.current = join;
        self.rebind(carried, join_carried);
        let tok = self.func.push_const_undefined(join);
        self.optional_scalar_meta
            .insert(tok, OptionalScalarMeta { is_undef: phi_undef, scalar_val: phi_scalar });
        tok
    }

    fn lower_optional_shorted_dynamic(
        &mut self,
        cur: ValueId,
        first: &OptionalOperation,
        rest: &[OptionalOperation],
    ) -> Result<ValueId, LowerError> {
        let is_nullish =
            self.func.push_unary(self.current, PushableOp::IsNullOrUndefined, cur, IrType::Bool);
        let carried = self.carried_vars();
        let carried_types = self.carried_types(&carried);
        let carried_metas = self.carried_metas(&carried);

        let then_block = self.func.add_block();
        let else_block = self.func.add_block();
        let join = self.func.add_block();
        let then_params = self.add_carried_params(then_block, &carried_types, &carried_metas);
        let else_params = self.add_carried_params(else_block, &carried_types, &carried_metas);

        let entry_args = self.edge_args(&carried, &carried_types, &carried_metas)?;
        self.func.set_terminator(
            self.current,
            Terminator::Brif {
                cond: is_nullish,
                then_block,
                then_args: entry_args.clone(),
                else_block,
                else_args: entry_args,
            },
        );

        self.current = else_block;
        self.rebind(&carried, &else_params);
        let step_val = self.lower_optional_step_non_nullish(cur, first.kind())?;
        let rhs_res = self.lower_optional_chain(step_val, rest)?;
        let rhs_heap_meta = self.heap_meta_of(rhs_res);
        self.scope_out_body_locals(&carried);
        let mut else_args = self.edge_args(&carried, &carried_types, &carried_metas)?;
        let else_exit = self.current;

        self.current = then_block;
        self.rebind(&carried, &then_params);
        self.scope_out_body_locals(&carried);
        let mut then_args = self.edge_args(&carried, &carried_types, &carried_metas)?;
        let then_exit = self.current;

        let join_carried = self.add_carried_params(join, &carried_types, &carried_metas);

        if let Some(inner_opt) = self.optional_scalar_meta.get(&rhs_res).copied() {
            let s_ty = self.func.value_type(inner_opt.scalar_val);
            return Ok(self.finish_optional_scalar_join(
                join,
                (then_exit, then_args),
                (else_exit, else_args),
                (&carried, &join_carried),
                (inner_opt.is_undef, inner_opt.scalar_val, s_ty),
            ));
        }

        let rhs_ty = self.func.value_type(rhs_res);
        if matches!(rhs_ty, IrType::I32 | IrType::F64 | IrType::Bool) {
            self.current = else_exit;
            let f_undef = self.push_const_bool(false);
            return Ok(self.finish_optional_scalar_join(
                join,
                (then_exit, then_args),
                (else_exit, else_args),
                (&carried, &join_carried),
                (f_undef, rhs_res, rhs_ty),
            ));
        }

        if rhs_ty == IrType::Val {
            self.current = then_exit;
            let undef_v = self.func.get_or_create_const_undefined();
            then_args.push(undef_v);
            else_args.push(rhs_res);
            let phi_val = self.func.add_block_param(join, IrType::Val);
            // Do NOT attach `rhs_heap_meta` onto `phi_val`: `then_exit` flows `ConstUndefined`
            // into `phi_val`, so its runtime value is nullable (`HeapMeta::meet(None, rhs) == None`).
            let _ = rhs_heap_meta;
            self.func.set_terminator(then_exit, Terminator::Jump { target: join, args: then_args });
            self.func.set_terminator(else_exit, Terminator::Jump { target: join, args: else_args });
            self.current = join;
            self.rebind(&carried, &join_carried);
            return Ok(phi_val);
        }

        Err(LowerError::Unsupported("unsupported optional chain result type"))
    }

    fn lower_optional_chain(
        &mut self,
        cur: ValueId,
        chain: &[OptionalOperation],
    ) -> Result<ValueId, LowerError> {
        let Some((first, rest)) = chain.split_first() else {
            return Ok(cur);
        };
        if self.optional_scalar_meta.contains_key(&cur) {
            return Err(LowerError::Unsupported("chained access on optional scalar"));
        }
        if !first.shorted() {
            let next = self.lower_optional_step_non_nullish(cur, first.kind())?;
            return self.lower_optional_chain(next, rest);
        }
        let op = self.func.node(cur).map(|n| n.op);
        if matches!(op, Some(OpCode::ConstNull | OpCode::ConstUndefined)) {
            return Ok(self.func.get_or_create_const_undefined());
        }
        let statically_non_nullish =
            matches!(self.func.value_type(cur), IrType::I32 | IrType::F64 | IrType::Bool)
                || op == Some(OpCode::Alloc);
        if statically_non_nullish {
            let next = self.lower_optional_step_non_nullish(cur, first.kind())?;
            return self.lower_optional_chain(next, rest);
        }
        self.lower_optional_shorted_dynamic(cur, first, rest)
    }

    pub(super) fn compound_bitwise_op(op: AssignOp) -> Option<BitwiseOp> {
        match op {
            AssignOp::And => Some(BitwiseOp::And),
            AssignOp::Or => Some(BitwiseOp::Or),
            AssignOp::Xor => Some(BitwiseOp::Xor),
            AssignOp::Shl => Some(BitwiseOp::Shl),
            AssignOp::Shr => Some(BitwiseOp::Shr),
            AssignOp::Ushr => Some(BitwiseOp::UShr),
            _ => None,
        }
    }

    pub(super) fn try_lower_logical_ident_assign(
        &mut self,
        sym: Sym,
        assign: &boa_ast::expression::operator::Assign,
    ) -> Result<Option<ValueId>, LowerError> {
        let op = assign.op();
        if !matches!(op, AssignOp::BoolAnd | AssignOp::BoolOr | AssignOp::Coalesce) {
            return Ok(None);
        }
        let lval = self.env[&sym];
        let res = match op {
            AssignOp::BoolAnd => {
                let cond = self.lower_to_boolean(lval)?;
                let passthrough = self.materialize_optional_if_needed(lval)?;
                self.lower_select(cond, |s| s.lower_expr(assign.rhs()), |_| Ok(passthrough))?
            }
            AssignOp::BoolOr => {
                let cond = self.lower_to_boolean(lval)?;
                let passthrough = self.materialize_optional_if_needed(lval)?;
                self.lower_select(cond, |_| Ok(passthrough), |s| s.lower_expr(assign.rhs()))?
            }
            AssignOp::Coalesce => {
                if let Some(opt) = self.optional_scalar_meta.get(&lval).copied() {
                    self.lower_select(
                        opt.is_undef,
                        |s| s.lower_expr(assign.rhs()),
                        |_| Ok(opt.scalar_val),
                    )?
                } else {
                    match self.func.value_type(lval) {
                        IrType::I32 | IrType::F64 | IrType::Bool => lval,
                        IrType::Val => match self.func.node(lval).map(|n| n.op) {
                            Some(OpCode::ConstNull | OpCode::ConstUndefined) => {
                                self.lower_expr(assign.rhs())?
                            }
                            Some(OpCode::Alloc) => lval,
                            _ => {
                                let is_nullish = self.func.push_unary(
                                    self.current,
                                    PushableOp::IsNullOrUndefined,
                                    lval,
                                    IrType::Bool,
                                );
                                self.lower_select(
                                    is_nullish,
                                    |s| s.lower_expr(assign.rhs()),
                                    |_| Ok(lval),
                                )?
                            }
                        },
                        IrType::Ptr(_) => {
                            return Err(LowerError::Unsupported("raw pointer in ??="));
                        }
                    }
                }
            }
            _ => unreachable!(),
        };
        let existing_ty = self.func.value_type(lval);
        let final_val = if existing_ty == IrType::F64 && self.func.value_type(res) == IrType::I32 {
            self.coerce_to_f64(res)?
        } else {
            res
        };
        self.env.insert(sym, final_val);
        self.sync_symbol_meta_from_val(sym, final_val);
        Ok(Some(final_val))
    }

    fn materialize_optional_if_needed(&mut self, val: ValueId) -> Result<ValueId, LowerError> {
        if self.optional_scalar_meta.contains_key(&val) {
            return Err(LowerError::Unsupported(
                "logical &&=/||= on optional-chained scalar requires dynamic undefined union",
            ));
        }
        Ok(val)
    }
}
