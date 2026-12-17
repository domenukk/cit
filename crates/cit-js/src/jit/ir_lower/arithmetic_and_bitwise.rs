//! Binary arithmetic (`+`, `-`, `*`, `/`, `%`, `**`), unary ops, `ToInt32`/wrapping-`i32`,
//! and bitwise operator lowering (`boajit::jit::ir_lower::arithmetic_and_bitwise`).

use super::*;

impl Lowerer {
    fn extract_pow2_mod_eq_zero<'a>(
        lhs: &'a Expression,
        rhs: &'a Expression,
    ) -> Option<(&'a Expression, i64)> {
        let check_side = |a: &'a Expression, b: &'a Expression| -> Option<(&'a Expression, i64)> {
            let Expression::Binary(bin) = a else {
                return None;
            };
            if !matches!(bin.op(), BinaryOp::Arithmetic(ArithmeticOp::Mod)) {
                return None;
            }
            let Expression::Literal(lit) = b else {
                return None;
            };
            if !matches!(lit.kind(), boa_ast::expression::literal::LiteralKind::Int(0)) {
                return None;
            }
            let Expression::Literal(c_lit) = bin.rhs() else {
                return None;
            };
            let boa_ast::expression::literal::LiteralKind::Int(c) = c_lit.kind() else {
                return None;
            };
            (*c > 0 && (*c as u64).is_power_of_two()).then_some((bin.lhs(), *c as i64))
        };
        check_side(lhs, rhs).or_else(|| check_side(rhs, lhs))
    }

    pub(super) fn lower_binary(
        &mut self,
        binary: &boa_ast::expression::operator::Binary,
    ) -> Result<ValueId, LowerError> {
        if let BinaryOp::Logical(op) = binary.op() {
            return self.lower_logical(op, binary.lhs(), binary.rhs());
        }
        if matches!(binary.op(), BinaryOp::Bitwise(BitwiseOp::Or))
            && (Self::is_integer_literal_zero(binary.lhs())
                || Self::is_integer_literal_zero(binary.rhs()))
        {
            return self.lower_or_to_int32_idiom(binary);
        }
        if let BinaryOp::Bitwise(op) = binary.op() {
            let lhs = self.lower_expr_wrapping_i32(binary.lhs())?;
            let rhs = self.lower_expr_wrapping_i32(binary.rhs())?;
            return self.lower_bitwise(op, lhs, rhs);
        }
        if let BinaryOp::Relational(op) = binary.op() {
            if matches!(
                op,
                RelationalOp::Equal
                    | RelationalOp::StrictEqual
                    | RelationalOp::NotEqual
                    | RelationalOp::StrictNotEqual
            ) {
                if let Some((operand_expr, c)) =
                    Self::extract_pow2_mod_eq_zero(binary.lhs(), binary.rhs())
                {
                    let operand = self.lower_expr(operand_expr)?;
                    if self.func.value_type(operand) == IrType::I32 {
                        let mask = self.func.push_const_i32(self.current, (c - 1) as i32);
                        let masked = self.func.push_binary(
                            self.current,
                            PushableOp::BitAndI32,
                            operand,
                            mask,
                            IrType::I32,
                        );
                        let zero = self.func.push_const_i32(self.current, 0);
                        let cmp_op = match op {
                            RelationalOp::Equal | RelationalOp::StrictEqual => PushableOp::CmpEqI32,
                            RelationalOp::NotEqual | RelationalOp::StrictNotEqual => {
                                PushableOp::CmpNeI32
                            }
                            _ => unreachable!(),
                        };
                        return Ok(self.func.push_binary(
                            self.current,
                            cmp_op,
                            masked,
                            zero,
                            IrType::Bool,
                        ));
                    }
                    // Avoid double-evaluating `operand_expr` when its lowered type is non-i32.
                    let c_val = self.func.push_const_i32(self.current, c as i32);
                    let rem = self.lower_arithmetic(ArithmeticOp::Mod, operand, c_val, false)?;
                    let zero = self.func.push_const_i32(self.current, 0);
                    return self.lower_relational(op, rem, zero, false);
                }
            }
        }
        let lhs = self.lower_expr(binary.lhs())?;
        let rhs = self.lower_expr(binary.rhs())?;
        if matches!(binary.op(), BinaryOp::Arithmetic(ArithmeticOp::Add))
            && (self.string_meta.contains_key(&lhs)
                || self.string_meta.contains_key(&rhs)
                || self.dynamic_string_meta.contains(&lhs)
                || self.dynamic_string_meta.contains(&rhs))
        {
            return self.lower_string_concat(lhs, rhs);
        }
        let lty = self.func.value_type(lhs);
        let rty = self.func.value_type(rhs);
        let both_i32 = lty == IrType::I32 && rty == IrType::I32;
        match binary.op() {
            BinaryOp::Arithmetic(op) => self.lower_arithmetic(op, lhs, rhs, both_i32),
            BinaryOp::Relational(op) => self.lower_relational(op, lhs, rhs, both_i32),
            BinaryOp::Bitwise(op) => self.lower_bitwise(op, lhs, rhs),
            _ => Err(LowerError::Unsupported("unsupported binary operator")),
        }
    }

    /// Formats a constant `f64` matching ECMAScript `Number.prototype.toString()` for exact
    /// cases (`±0`, `NaN`, `±Infinity`, exact small integers), or fails closed to Boa.
    fn const_f64_to_js_string(f: f64) -> Option<String> {
        const MAX_SIMPLE_JS_INT_F64: f64 = 1.0e15;
        if f.is_nan() {
            Some("NaN".to_string())
        } else if f == 0.0 {
            Some("0".to_string())
        } else if f == f64::INFINITY {
            Some("Infinity".to_string())
        } else if f == f64::NEG_INFINITY {
            Some("-Infinity".to_string())
        } else if f.fract() == 0.0 && f.abs() < MAX_SIMPLE_JS_INT_F64 {
            Some((f as i64).to_string())
        } else {
            None
        }
    }

    /// Performs compile-time RopeString concatenation (`Left + Right`), interning the result as a
    /// canonical static string pointer and failing closed cleanly if the result exceeds the
    /// compile-time folding cap (never clamping `.length` silently).
    fn lower_string_concat(&mut self, lhs: ValueId, rhs: ValueId) -> Result<ValueId, LowerError> {
        const MAX_COMPILE_TIME_STRING_BYTES: usize = 4096;
        let rope_a = if let Some(r) = self.string_meta.get(&lhs) {
            r.clone()
        } else if let Some(ConstValue::I32(i)) = self.func.const_value(lhs) {
            RopeString::from_string(i.to_string())
        } else if let Some(ConstValue::F64(f)) = self.func.const_value(lhs) {
            let s = Self::const_f64_to_js_string(f)
                .ok_or(LowerError::Unsupported("float formatting in string add"))?;
            RopeString::from_string(s)
        } else {
            return Err(LowerError::Unsupported("non-constant operand in string add"));
        };
        let rope_b = if let Some(r) = self.string_meta.get(&rhs) {
            r.clone()
        } else if let Some(ConstValue::I32(i)) = self.func.const_value(rhs) {
            RopeString::from_string(i.to_string())
        } else if let Some(ConstValue::F64(f)) = self.func.const_value(rhs) {
            let s = Self::const_f64_to_js_string(f)
                .ok_or(LowerError::Unsupported("float formatting in string add"))?;
            RopeString::from_string(s)
        } else {
            return Err(LowerError::Unsupported("non-constant operand in string add"));
        };
        let concat = RopeString::concat(&rope_a, &rope_b);
        if concat.len() > MAX_COMPILE_TIME_STRING_BYTES {
            return Err(LowerError::Unsupported(
                "concatenated string exceeds compile-time folding cap",
            ));
        }
        let flat = concat.flatten();
        if let Some(&cached_val) = self.string_constants.get(&flat) {
            return Ok(cached_val);
        }
        let static_ptr = crate::value::try_get_or_intern_static_string(&flat)
            .ok_or(LowerError::Unsupported("static string pool exhausted"))?;
        let val = self.func.push_const_ptr(self.func.entry(), static_ptr);
        self.string_meta.insert(val, concat);
        self.string_constants.insert(flat, val);
        Ok(val)
    }

    /// Lowers a straight-line unary operator (SLICE A: `~x`, `+x`, `-x`, `!x`).
    /// `typeof`/`void`/`delete` stay fail-closed — they need string/undefined
    /// types the i32/f64 lattice does not model. Every numeric operand is routed
    /// through `lower_to_int32`/`coerce_to_f64` (or an already-Bool/i32 value is
    /// fed directly to `NotBool`/`CmpEqI32`), so the emitted nodes are well-typed
    /// by construction and the central `verify_operand_types` pass stays green.
    pub(super) fn lower_unary(&mut self, u: &Unary) -> Result<ValueId, LowerError> {
        let operand = self.lower_expr(u.target())?;
        if let Some(opt) = self.optional_scalar_meta.get(&operand).copied() {
            match u.op() {
                UnaryOp::Not => {
                    let b = self.lower_to_boolean(operand)?;
                    return Ok(self.func.push_unary(
                        self.current,
                        PushableOp::NotBool,
                        b,
                        IrType::Bool,
                    ));
                }
                UnaryOp::Plus => return self.coerce_to_f64(operand),
                UnaryOp::Minus => {
                    let xf = self.coerce_to_f64(operand)?;
                    return Ok(self.func.push_unary(
                        self.current,
                        PushableOp::NegF64,
                        xf,
                        IrType::F64,
                    ));
                }
                UnaryOp::Tilde => {
                    let xi = self.lower_to_int32(operand)?;
                    let neg1 = self.func.push_const_i32(self.current, -1);
                    return Ok(self.func.push_binary(
                        self.current,
                        PushableOp::BitXorI32,
                        xi,
                        neg1,
                        IrType::I32,
                    ));
                }
                _ => {
                    let _ = opt;
                }
            }
        }
        let ty = self.func.value_type(operand);
        match u.op() {
            // `~x` == ToInt32(x) ^ -1. Reuses BitXorI32 + lower_to_int32 (no new
            // op); fail-closed on a non-numeric operand via lower_to_int32.
            UnaryOp::Tilde => {
                let xi = self.lower_to_int32(operand)?;
                let neg1 = self.func.push_const_i32(self.current, -1);
                Ok(self.func.push_binary(
                    self.current,
                    PushableOp::BitXorI32,
                    xi,
                    neg1,
                    IrType::I32,
                ))
            }
            // `+x` == ToNumber(x): identity for an already-numeric operand; fail
            // closed otherwise (bool/val/ptr need a ToNumber the lattice lacks).
            UnaryOp::Plus => match ty {
                IrType::I32 | IrType::F64 => Ok(operand),
                IrType::Val if self.string_meta.contains_key(&operand) => {
                    self.coerce_to_f64(operand)
                }
                _ => Err(LowerError::Unsupported("unary plus on non-numeric operand")),
            },
            // `-x` == f64 negate (Option A: ALWAYS f64). Sign-bit flip is exact for
            // -0.0, NaN, and i32::MIN (2^31 is representable), so it never
            // overflows and preserves -0.0 — unlike `SubI32Ovf(0, x)`, which would
            // fold -0.0 to +0.0 and miscompile a downstream `1/(-x)`.
            UnaryOp::Minus => {
                let xf = self.coerce_to_f64(operand)?;
                Ok(self.func.push_unary(self.current, PushableOp::NegF64, xf, IrType::F64))
            }
            // `!x` == !ToBoolean(x). The i32 lane is falsy only at 0 (no -0 in the
            // i32 lane), so `!x` is `x == 0`. Bool negates directly; f64 falsy is
            // `x == +-0 || NaN` (NotF64). Val/Ptr fail closed (need ToBoolean).
            UnaryOp::Not => match ty {
                IrType::I32 => {
                    let zero = self.func.push_const_i32(self.current, 0);
                    Ok(self.func.push_binary(
                        self.current,
                        PushableOp::CmpEqI32,
                        operand,
                        zero,
                        IrType::Bool,
                    ))
                }
                IrType::Bool => Ok(self.func.push_unary(
                    self.current,
                    PushableOp::NotBool,
                    operand,
                    IrType::Bool,
                )),
                IrType::F64 => Ok(self.func.push_unary(
                    self.current,
                    PushableOp::NotF64,
                    operand,
                    IrType::Bool,
                )),
                _ => Err(LowerError::Unsupported("logical not on non-numeric operand")),
            },
            // Documented CEILING — remain fail-closed (need string/undefined types
            // the i32/f64 lattice does not model).
            UnaryOp::TypeOf | UnaryOp::Void | UnaryOp::Delete => {
                Err(LowerError::Unsupported("typeof/void/delete unary operator"))
            }
        }
    }

    /// Coerces a numeric operand to f64: an i32 is widened exactly via
    /// [`OpCode::I32ToF64`]; an already-f64 value is returned unchanged. Any
    /// other type fails closed — this is the single fail-closed gate for the f64
    /// lane's non-numeric operands (the former inline check in `lower_binary` was
    /// retired in favour of this backstop plus the central `verify_operand_types`
    /// pass; the accept/reject set is unchanged).
    pub(super) fn coerce_to_f64(&mut self, value: ValueId) -> Result<ValueId, LowerError> {
        if let Some(opt) = self.optional_scalar_meta.get(&value).copied() {
            return self.lower_select(
                opt.is_undef,
                |s| Ok(s.func.push_const_f64(s.current, f64::NAN)),
                |s| s.coerce_to_f64(opt.scalar_val),
            );
        }
        if self.dynamic_string_meta.contains(&value) {
            return Err(LowerError::Unsupported("ToNumber on dynamic string requires interpreter"));
        }
        if let Some(rope) = self.string_meta.get(&value) {
            let s = rope.flatten();
            let num = Self::parse_ecmascript_string_number(&s)?;
            return Ok(self.func.push_const_f64(self.current, num));
        }
        match self.func.value_type(value) {
            IrType::F64 => Ok(value),
            IrType::I32 => {
                Ok(self.func.push_unary(self.current, PushableOp::I32ToF64, value, IrType::F64))
            }
            IrType::Bool => self.lower_select(
                value,
                |s| Ok(s.func.push_const_f64(s.current, 1.0)),
                |s| Ok(s.func.push_const_f64(s.current, 0.0)),
            ),
            IrType::Val | IrType::Ptr(_) => {
                Ok(self.func.push_unary(self.current, PushableOp::ToNumberVal, value, IrType::F64))
            }
        }
    }

    /// Lowers the ECMAScript ToInt32 idiom `x | 0` / `0 | x` to `ToInt32(x)`. In JS
    /// `a | b == ToInt32(a) | ToInt32(b)` (a signed-i32 Number), so an
    /// integer-literal-`0` operand makes the OR the identity on `ToInt32` of the other
    /// operand — a semantics-EXACT rewrite, and a strict optimization over the general
    /// `BitOrI32` lowering (a single ToInt32 node instead of const-0 + BitOr). The
    /// caller guarantees one operand IS the integer literal `0`; only the OTHER operand
    /// is lowered, so the literal `0` is never emitted as a dead IR node.
    /// Returns `true` iff `c` belongs to ECMAScript `WhiteSpace` or `LineTerminator`
    /// (includes BOM `\u{FEFF}`, excludes Unicode NEL `\u{0085}`).
    fn is_ecmascript_whitespace(c: char) -> bool {
        (c.is_whitespace() && c != '\u{0085}') || c == '\u{FEFF}'
    }

    fn parse_ecmascript_radix(
        digits: &str,
        radix: u32,
        is_valid_digit: fn(u8) -> bool,
    ) -> Result<f64, LowerError> {
        if digits.starts_with(['+', '-']) {
            // Upstream boa_engine accepts a leading '+' after 0x/0b/0o via Rust `from_str_radix`
            // while ECMAScript §7.1.4.1.1 / V8 yield NaN; fail closed to preserve Tier-0 parity
            // without hardcoding a non-spec fold.
            return Err(LowerError::Unsupported(
                "signed radix string numeric literal delegated to interpreter",
            ));
        }
        if digits.is_empty() || !digits.bytes().all(is_valid_digit) {
            return Ok(f64::NAN);
        }
        u128::from_str_radix(digits, radix)
            .map(|v| v as f64)
            .map_err(|_| LowerError::Unsupported("radix string numeric literal exceeds u128"))
    }

    /// Parses a string literal according to ECMAScript `StringNumericLiteral` rules:
    /// accepts `""`, `"Infinity"`, `"+Infinity"`, `"-Infinity"`, `0x`/`0b`/`0o` prefixed
    /// integers (rejecting leading `+` after the prefix and failing closed on >128-bit
    /// radix literals), and standard decimal/scientific floats while rejecting Rust-only
    /// `"inf"`, `"infinity"`, `"NaN"` (maps to `NaN`), and underscores.
    fn parse_ecmascript_string_number(s: &str) -> Result<f64, LowerError> {
        let trimmed = s.trim_matches(Self::is_ecmascript_whitespace);
        if trimmed.is_empty() {
            return Ok(0.0);
        }
        match trimmed {
            "Infinity" | "+Infinity" => return Ok(f64::INFINITY),
            "-Infinity" => return Ok(f64::NEG_INFINITY),
            _ => {}
        }
        if let Some(hex) = trimmed.strip_prefix("0x").or_else(|| trimmed.strip_prefix("0X")) {
            return Self::parse_ecmascript_radix(hex, 16, |b| b.is_ascii_hexdigit());
        }
        if let Some(bin) = trimmed.strip_prefix("0b").or_else(|| trimmed.strip_prefix("0B")) {
            return Self::parse_ecmascript_radix(bin, 2, |b| matches!(b, b'0' | b'1'));
        }
        if let Some(oct) = trimmed.strip_prefix("0o").or_else(|| trimmed.strip_prefix("0O")) {
            return Self::parse_ecmascript_radix(oct, 8, |b| matches!(b, b'0'..=b'7'));
        }
        let body = trimmed.strip_prefix(['+', '-']).unwrap_or(trimmed);
        if body.is_empty()
            || !body
                .bytes()
                .all(|b| b.is_ascii_digit() || matches!(b, b'.' | b'e' | b'E' | b'+' | b'-'))
        {
            return Ok(f64::NAN);
        }
        Ok(trimmed.parse::<f64>().unwrap_or(f64::NAN))
    }

    fn lower_wrapping_i32_div(
        &mut self,
        bin: &boa_ast::expression::operator::Binary,
    ) -> Result<ValueId, LowerError> {
        self.lower_binary(bin)
    }

    fn emit_pow2_signed_rem(&mut self, lhs: ValueId, c: i32) -> ValueId {
        let k = (c as u32).trailing_zeros() as i32;
        let shift31 = self.func.push_const_i32(self.current, 31);
        let sign =
            self.func.push_binary(self.current, PushableOp::ShrI32, lhs, shift31, IrType::I32);
        let mask_c = ((1u64 << k) - 1) as i32;
        let mask_v = self.func.push_const_i32(self.current, mask_c);
        let bias =
            self.func.push_binary(self.current, PushableOp::BitAndI32, sign, mask_v, IrType::I32);
        let biased =
            self.func.push_binary(self.current, PushableOp::AddI32, lhs, bias, IrType::I32);
        let shift_k = self.func.push_const_i32(self.current, k);
        let q =
            self.func.push_binary(self.current, PushableOp::ShrI32, biased, shift_k, IrType::I32);
        let q_shifted =
            self.func.push_binary(self.current, PushableOp::ShlI32, q, shift_k, IrType::I32);
        self.func.push_binary(self.current, PushableOp::SubI32, lhs, q_shifted, IrType::I32)
    }

    fn lower_wrapping_i32_mod(
        &mut self,
        bin: &boa_ast::expression::operator::Binary,
    ) -> Result<ValueId, LowerError> {
        let lhs = self.lower_expr(bin.lhs())?;
        let rhs = self.lower_expr(bin.rhs())?;
        if self.func.value_type(lhs) == IrType::I32 {
            if let Some(crate::jit::ir::ConstValue::I32(c)) = self.func.const_value(rhs) {
                if c == 1 {
                    return Ok(self.func.push_const_i32(self.current, 0));
                } else if c > 0 && (c as u32).is_power_of_two() {
                    return Ok(self.emit_pow2_signed_rem(lhs, c));
                }
            }
        }
        let both_i32 =
            self.func.value_type(lhs) == IrType::I32 && self.func.value_type(rhs) == IrType::I32;
        self.lower_arithmetic(ArithmeticOp::Mod, lhs, rhs, both_i32)
    }

    fn try_fold_wrapping_i32_mul_const(
        &mut self,
        var_val: ValueId,
        const_val: ValueId,
        c: i32,
    ) -> Option<ValueId> {
        if c == 1 {
            Some(var_val)
        } else if c == 0 {
            Some(const_val)
        } else if c > 0 && (c as u32).is_power_of_two() {
            let shift = (c as u32).trailing_zeros() as i32;
            let k = self.func.push_const_i32(self.current, shift);
            Some(self.func.push_binary(self.current, PushableOp::ShlI32, var_val, k, IrType::I32))
        } else if c > 0 && ((c - 1) as u32).is_power_of_two() {
            // x * (2^n + 1) => x + (x << n), e.g. x*3 => x + (x<<1)
            let shift = ((c - 1) as u32).trailing_zeros() as i32;
            let k = self.func.push_const_i32(self.current, shift);
            let shifted =
                self.func.push_binary(self.current, PushableOp::ShlI32, var_val, k, IrType::I32);
            Some(self.func.push_binary(
                self.current,
                PushableOp::AddI32,
                var_val,
                shifted,
                IrType::I32,
            ))
        } else {
            None
        }
    }

    fn lower_wrapping_i32_bitwise(
        &mut self,
        op: BitwiseOp,
        bin: &boa_ast::expression::operator::Binary,
    ) -> Result<ValueId, LowerError> {
        let lhs = self.lower_expr_wrapping_i32(bin.lhs())?;
        let rhs = self.lower_expr_wrapping_i32(bin.rhs())?;
        if matches!(op, BitwiseOp::UShr)
            && self.func.value_type(lhs) == IrType::I32
            && self.func.value_type(rhs) == IrType::I32
        {
            if let Some(crate::jit::ir::ConstValue::I32(shift_raw)) = self.func.const_value(rhs) {
                let k = (shift_raw & 31) as u32;
                if k == 0 {
                    return Ok(lhs);
                }
                let shift_val = self.func.push_const_i32(self.current, k as i32);
                let shr_val = self.func.push_binary(
                    self.current,
                    PushableOp::ShrI32,
                    lhs,
                    shift_val,
                    IrType::I32,
                );
                let mask = ((1u64 << (32 - k)) - 1) as i32;
                let mask_val = self.func.push_const_i32(self.current, mask);
                return Ok(self.func.push_binary(
                    self.current,
                    PushableOp::BitAndI32,
                    shr_val,
                    mask_val,
                    IrType::I32,
                ));
            }
        }
        self.lower_bitwise(op, lhs, rhs)
    }

    fn lower_wrapping_i32_mul(
        &mut self,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<ValueId, LowerError> {
        // For `(a * b) | 0`, ECMAScript computes `a * b` in IEEE-754 f64 (53-bit significand)
        // before `ToInt32`. Wrapping `MulI32` matches only when at least one factor is a small
        // constant `|c| <= 2^21` (`|i32 * c| <= 2^52 < 2^53`).
        const MAX_EXACT_F64_MUL_CONST: u32 = 1 << 21;
        if let Some(crate::jit::ir::ConstValue::I32(c)) = self.func.const_value(rhs) {
            if c.unsigned_abs() <= MAX_EXACT_F64_MUL_CONST {
                if let Some(v) = self.try_fold_wrapping_i32_mul_const(lhs, rhs, c) {
                    return Ok(v);
                }
                return Ok(self.func.push_binary(
                    self.current,
                    PushableOp::MulI32,
                    lhs,
                    rhs,
                    IrType::I32,
                ));
            }
        } else if let Some(crate::jit::ir::ConstValue::I32(c)) = self.func.const_value(lhs) {
            if c.unsigned_abs() <= MAX_EXACT_F64_MUL_CONST {
                if let Some(v) = self.try_fold_wrapping_i32_mul_const(rhs, lhs, c) {
                    return Ok(v);
                }
                return Ok(self.func.push_binary(
                    self.current,
                    PushableOp::MulI32,
                    lhs,
                    rhs,
                    IrType::I32,
                ));
            }
        }
        let lf = self.coerce_to_f64(lhs)?;
        let rf = self.coerce_to_f64(rhs)?;
        Ok(self.func.push_binary(self.current, PushableOp::MulF64, lf, rf, IrType::F64))
    }

    pub(super) fn lower_expr_wrapping_i32(
        &mut self,
        expr: &Expression,
    ) -> Result<ValueId, LowerError> {
        match expr {
            Expression::Literal(lit) => match lit.kind() {
                boa_ast::expression::literal::LiteralKind::Int(n) => {
                    Ok(self.func.get_or_create_const_i32(*n))
                }
                boa_ast::expression::literal::LiteralKind::Num(n)
                    if n.fract() == 0.0 && (0.0..=4294967295.0).contains(n) =>
                {
                    Ok(self.func.get_or_create_const_i32((*n as u32) as i32))
                }
                _ => self.lower_expr(expr),
            },
            Expression::Parenthesized(p) => self.lower_expr_wrapping_i32(p.expression()),
            Expression::Binary(bin) => match bin.op() {
                BinaryOp::Arithmetic(op)
                    if matches!(
                        op,
                        ArithmeticOp::Add
                            | ArithmeticOp::Sub
                            | ArithmeticOp::Mul
                            | ArithmeticOp::Div
                            | ArithmeticOp::Mod
                    ) =>
                {
                    if matches!(op, ArithmeticOp::Div) {
                        return self.lower_wrapping_i32_div(bin);
                    }
                    if matches!(op, ArithmeticOp::Mod) {
                        return self.lower_wrapping_i32_mod(bin);
                    }
                    let lhs = if matches!(op, ArithmeticOp::Mul) {
                        self.lower_expr(bin.lhs())?
                    } else {
                        self.lower_expr_wrapping_i32(bin.lhs())?
                    };
                    let rhs = if matches!(op, ArithmeticOp::Mul) {
                        self.lower_expr(bin.rhs())?
                    } else {
                        self.lower_expr_wrapping_i32(bin.rhs())?
                    };
                    if self.func.value_type(lhs) == IrType::I32
                        && self.func.value_type(rhs) == IrType::I32
                    {
                        if matches!(op, ArithmeticOp::Mul) {
                            return self.lower_wrapping_i32_mul(lhs, rhs);
                        }
                        let ir_op = match op {
                            ArithmeticOp::Add => PushableOp::AddI32,
                            ArithmeticOp::Sub => PushableOp::SubI32,
                            _ => unreachable!(),
                        };
                        return Ok(self.func.push_binary(
                            self.current,
                            ir_op,
                            lhs,
                            rhs,
                            IrType::I32,
                        ));
                    }
                    // Never re-lower `bin.lhs()`/`bin.rhs()` on non-i32 fallback.
                    self.lower_arithmetic(op, lhs, rhs, false)
                }
                BinaryOp::Bitwise(op) => self.lower_wrapping_i32_bitwise(op, bin),
                _ => self.lower_expr(expr),
            },
            _ => self.lower_expr(expr),
        }
    }

    fn lower_or_to_int32_idiom(
        &mut self,
        binary: &boa_ast::expression::operator::Binary,
    ) -> Result<ValueId, LowerError> {
        // Precondition (checked by the caller): at least one side is the literal `0`.
        // If the rhs is not that zero, the lhs is, so the rhs is the operand to keep
        // (`0 | 0` keeps the lhs `0`, which is correct: `ToInt32(0) == 0`).
        let operand =
            if Self::is_integer_literal_zero(binary.rhs()) { binary.lhs() } else { binary.rhs() };
        let value = self.lower_expr_wrapping_i32(operand)?;
        self.lower_to_int32(value)
    }

    /// Applies ECMAScript ToInt32 to a numeric operand: an already-i32 value is the
    /// identity (ToInt32 of an in-range signed-32 Number is itself); an f64 is narrowed
    /// via [`PushableOp::F64ToInt32`] (modular, mod 2^32; NaN/±Inf/±0 -> 0), realized
    /// natively as the reloc-free `boajit_rt_f64_to_int32` call on the CNP backends.
    pub(super) fn lower_to_int32(&mut self, value: ValueId) -> Result<ValueId, LowerError> {
        if let Some(opt) = self.optional_scalar_meta.get(&value).copied() {
            return self.lower_select(
                opt.is_undef,
                |s| Ok(s.func.push_const_i32(s.current, 0)),
                |s| s.lower_to_int32(opt.scalar_val),
            );
        }
        match self.func.value_type(value) {
            IrType::I32 => Ok(value),
            IrType::F64 => {
                Ok(self.func.push_unary(self.current, PushableOp::F64ToInt32, value, IrType::I32))
            }
            IrType::Bool => self.lower_select(
                value,
                |s| Ok(s.func.push_const_i32(s.current, 1)),
                |s| Ok(s.func.push_const_i32(s.current, 0)),
            ),
            IrType::Val | IrType::Ptr(_) => {
                let f = self.coerce_to_f64(value)?;
                self.lower_to_int32(f)
            }
        }
    }

    /// Narrows `value` to the `i32` element representation of an i32-specialized
    /// **regular** JS array. An already-`i32` (or `Bool`) value uses the plain
    /// [`lower_to_int32`](Self::lower_to_int32) (identity / boolean select). An
    /// `f64`, however, must NOT be silently coerced through ECMAScript ToInt32:
    /// a regular Array element assignment preserves the exact Number (unlike a
    /// typed array, whose ToInt32-on-store is spec-mandated), so an `f64` that
    /// does not round-trip through `i32` — `-0.0`, a fractional such as `3.5`,
    /// `NaN`, `±Inf`, or an out-of-range magnitude — would diverge from the
    /// interpreter if stored as the narrowed `i32`. Such a value is fail-closed
    /// to the interpreter by [`guard_f64_round_trips_i32`](Self::guard_f64_round_trips_i32);
    /// a value that round-trips stays on the native `i32` fast path.
    pub(super) fn narrow_to_i32_for_specialized_array(
        &mut self,
        value: ValueId,
    ) -> Result<ValueId, LowerError> {
        if self.string_meta.contains_key(&value) || self.dynamic_string_meta.contains(&value) {
            return Err(LowerError::Unsupported("storing mismatched type into specialized array"));
        }
        match self.func.value_type(value) {
            IrType::I32 => Ok(value),
            IrType::F64 => self.guard_f64_round_trips_i32(value),
            _ => Err(LowerError::Unsupported("storing mismatched type into specialized array")),
        }
    }

    /// Emits a BIT-EXACT round-trip guard for narrowing an `f64` into an
    /// i32-specialized regular-array element, returning the narrowed `i32` on
    /// the fast path. The value provably fits `i32` iff
    /// `I32ToF64(F64ToInt32(v))` has the SAME 64 bits as `v`. Because the
    /// Tier-1 IR has no f64→bits reinterpret op, the bit-exact predicate is
    /// realized as two IEEE observations that TOGETHER accept exactly the
    /// bit-identical values:
    ///   * `v == rt` (IEEE [`CmpEqF64`](PushableOp::CmpEqF64)): rejects
    ///     fractionals, `NaN`, `±Inf`, and out-of-range magnitudes (whose
    ///     modular `F64ToInt32` does not reproduce `v`); and
    ///   * `v` is not `-0.0`: rejects the one value that is IEEE-equal to `rt`
    ///     (`+0.0`) yet has different bits. `-0.0` is the unique `f64` whose
    ///     reciprocal is `-Inf`, so `1.0 / v == -Inf` detects it exactly (a
    ///     plain value compare would miss it, since IEEE `+0.0 == -0.0`).
    ///
    /// A value failing EITHER check is fail-closed to the interpreter — which
    /// stores the exact Number faithfully — via
    /// [`force_i32_narrowing_deopt`](Self::force_i32_narrowing_deopt); a value
    /// passing BOTH round-trips bit-exactly and stays native with no deopt
    /// (e.g. `6 / 2 == 3`).
    fn guard_f64_round_trips_i32(&mut self, v: ValueId) -> Result<ValueId, LowerError> {
        debug_assert_eq!(
            self.func.value_type(v),
            IrType::F64,
            "guard_f64_round_trips_i32 requires an f64 operand",
        );
        if let Some(node) = self.func.node(v) {
            if node.op == OpCode::I32ToF64 && node.operands().len() == 1 {
                return Ok(node.operands()[0]);
            }
        }
        let narrowed = self.func.push_unary(self.current, PushableOp::F64ToInt32, v, IrType::I32);
        let round_tripped =
            self.func.push_unary(self.current, PushableOp::I32ToF64, narrowed, IrType::F64);
        let value_differs = self.func.push_binary(
            self.current,
            PushableOp::CmpNeF64,
            v,
            round_tripped,
            IrType::Bool,
        );
        // `-0.0` is IEEE-equal to `rt` (`+0.0`) but has different bits; it is the
        // unique f64 with `1.0 / v == -Inf`, so this compare isolates it exactly.
        let one = self.func.push_const_f64(self.current, 1.0);
        let reciprocal =
            self.func.push_binary(self.current, PushableOp::DivF64, one, v, IrType::F64);
        let negative_infinity = self.func.push_const_f64(self.current, f64::NEG_INFINITY);
        let is_negative_zero = self.func.push_binary(
            self.current,
            PushableOp::CmpEqF64,
            reciprocal,
            negative_infinity,
            IrType::Bool,
        );
        // Fail closed on a value mismatch OR on -0.0; otherwise take the i32
        // fast path. The nested select realizes `value_differs || is_negative_zero`
        // as the bail predicate without a boolean-or op.
        self.lower_select(value_differs, Self::force_i32_narrowing_deopt, move |s| {
            s.lower_select(is_negative_zero, Self::force_i32_narrowing_deopt, move |_s| {
                Ok(narrowed)
            })
        })
    }

    /// Fail-closed exit for an `f64` that cannot be faithfully represented in an
    /// i32-specialized regular array (see
    /// [`guard_f64_round_trips_i32`](Self::guard_f64_round_trips_i32)). Emits an
    /// `i32` multiply that ALWAYS overflows, so the backend's existing overflow
    /// guard bails the whole unit to the interpreter. This is the only
    /// runtime-bail mechanism reachable from the shared IR lowering: there is no
    /// mid-body deopt terminator (see [`crate::jit::ir::Terminator`]), and the
    /// architecture-specific backends are intentionally left untouched (so the
    /// fix is identical and correct on x86_64 AND aarch64). The returned product
    /// is dead on the bail path and only exists to give the select arm a
    /// well-typed `i32` value.
    pub(super) fn force_i32_narrowing_deopt(&mut self) -> Result<ValueId, LowerError> {
        // 2^30 * 2^30 = 2^60 overflows i32 unconditionally, so the emitted
        // `MulI32Ovf` always takes its overflow bail at runtime.
        const OVERFLOWING_FACTOR: i32 = 1 << 30;
        let lhs = self.func.push_const_i32(self.current, OVERFLOWING_FACTOR);
        let rhs = self.func.push_const_i32(self.current, OVERFLOWING_FACTOR);
        Ok(self.func.push_binary(self.current, PushableOp::MulI32Ovf, lhs, rhs, IrType::I32))
    }

    /// True iff `expr` is the integer literal `0` (the `| 0` in the ToInt32 idiom); a
    /// parenthesized `(0)` counts. `0.0` (a `Num` literal) does NOT — the canonical
    /// idiom uses the integer literal, and a float-`0` operand fails closed to the
    /// interpreter (still correct, just not native).
    fn is_integer_literal_zero(expr: &Expression) -> bool {
        match expr {
            Expression::Literal(lit)
                if matches!(lit.kind(), boa_ast::expression::literal::LiteralKind::Int(0)) =>
            {
                true
            }
            Expression::Parenthesized(p) => Self::is_integer_literal_zero(p.expression()),
            _ => false,
        }
    }

    /// Lowers a JS arithmetic operator over numeric operands. `+ - *` on two i32
    /// operands use the overflow-guarded ops (JS Numbers are not modular; the
    /// backend bails when the true result does not fit 32 bits). Division is
    /// ALWAYS float (`7 / 2 == 3.5`), and any f64 operand promotes `+ - *` to the
    /// f64 lane. JS `%` (fmod: sign-of-dividend, `5 % 0 == NaN`) is likewise a
    /// FLOAT operator with no i32 form, so both operands are promoted to f64 and
    /// it emits `ModF64` — lowered natively as a reloc-free `boajit_rt_fmod`
    /// runtime call on the Tier-1 CNP backends (Cranelift Tier-2 keeps it
    /// fail-closed: `frem` would need a libcall reloc).
    pub(super) fn lower_arithmetic(
        &mut self,
        op: ArithmeticOp,
        lhs: ValueId,
        rhs: ValueId,
        both_i32: bool,
    ) -> Result<ValueId, LowerError> {
        // i32 `+ - *`: overflow-guarded so the backend bails to the interpreter
        // when the true math does not fit. Division AND modulo are always float
        // (JS `%` is fmod, never integer remainder), so both fall through to the
        // f64 lane even for two i32 operands.
        let lty = self.func.value_type(lhs);
        let rty = self.func.value_type(rhs);
        let l_opt = self.optional_scalar_meta.contains_key(&lhs);
        let r_opt = self.optional_scalar_meta.contains_key(&rhs);
        if (matches!(lty, IrType::Val | IrType::Ptr(_)) && !l_opt)
            || (matches!(rty, IrType::Val | IrType::Ptr(_)) && !r_opt)
        {
            return Err(LowerError::Unsupported(
                "dynamic non-numeric operand in arithmetic requires type guard or interpreter",
            ));
        }

        if both_i32 && !matches!(op, ArithmeticOp::Div | ArithmeticOp::Exp) {
            if matches!(op, ArithmeticOp::Mod) {
                if let Some(ConstValue::I32(c)) = self.func.const_value(rhs) {
                    if c > 0 && crate::jit::opt::cse::is_known_non_negative(&self.func, lhs) {
                        if (c as u32).is_power_of_two() {
                            return Ok(self.emit_pow2_signed_rem(lhs, c));
                        }
                        let lf = self.coerce_to_f64(lhs)?;
                        let rf = self.coerce_to_f64(rhs)?;
                        let mod_f64 = self.func.push_binary(
                            self.current,
                            PushableOp::ModF64,
                            lf,
                            rf,
                            IrType::F64,
                        );
                        return Ok(self.func.push_unary(
                            self.current,
                            PushableOp::F64ToInt32,
                            mod_f64,
                            IrType::I32,
                        ));
                    }
                }
            } else {
                let ir_op = match op {
                    ArithmeticOp::Add => PushableOp::AddI32Ovf,
                    ArithmeticOp::Sub => PushableOp::SubI32Ovf,
                    ArithmeticOp::Mul => PushableOp::MulI32Ovf,
                    _ => {
                        return Err(LowerError::Unsupported("unsupported i32 arithmetic operator"))
                    }
                };
                return Ok(self.func.push_binary(self.current, ir_op, lhs, rhs, IrType::I32));
            }
        }
        // f64 lane: division (always), modulo (always, JS fmod), or `+ - *` with
        // an f64 operand. Promote both operands to f64, then emit the IEEE op (a
        // zero divisor yields Inf/NaN, no trap, so no guard is needed; `%` maps to
        // ModF64, the reloc-free fmod runtime call).
        let lf = self.coerce_to_f64(lhs)?;
        let rf = self.coerce_to_f64(rhs)?;
        let ir_op = match op {
            ArithmeticOp::Add => PushableOp::AddF64,
            ArithmeticOp::Sub => PushableOp::SubF64,
            ArithmeticOp::Mul => PushableOp::MulF64,
            ArithmeticOp::Div => PushableOp::DivF64,
            ArithmeticOp::Mod => PushableOp::ModF64,
            ArithmeticOp::Exp => {
                if let (Some(b_f), Some(e_f)) =
                    (self.const_num_as_f64(lf), self.const_num_as_f64(rf))
                {
                    let res = Self::eval_ecmascript_pow_const(b_f, e_f);
                    // Boa's `JsValue::pow` dispatches i32 exponents to `f64::powi`, which
                    // underflows subnormals like `2 ** -1025` to `0.0` (1.0 / Inf). Fail closed
                    // whenever `powi` and `powf` disagree so JIT stays bit-exact with host Boa.
                    let boa_powi_diverges = e_f.is_finite()
                        && e_f.fract() == 0.0
                        && (f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(&e_f)
                        && b_f.powi(e_f as i32).to_bits() != res.to_bits();
                    if boa_powi_diverges {
                        return Err(LowerError::Unsupported(
                            "pow constant exponent where host Boa powi diverges from powf",
                        ));
                    }
                    return Ok(self.func.push_const_f64(self.current, res));
                }
                if let Some(exp_int) = self.get_const_int(rhs) {
                    return self.lower_pow_f64_const_int(lf, exp_int);
                }
                return Err(LowerError::Unsupported(
                    "exponentiation (**) with dynamic non-integer exponent",
                ));
            }
        };
        Ok(self.func.push_binary(self.current, ir_op, lf, rf, IrType::F64))
    }

    fn eval_ecmascript_pow_const(base: f64, exp: f64) -> f64 {
        if exp.is_nan() {
            return f64::NAN;
        }
        if exp == 0.0 {
            return 1.0;
        }
        if base.is_nan() {
            return f64::NAN;
        }
        if base.abs() == 1.0 && exp.is_infinite() {
            return f64::NAN;
        }
        base.powf(exp)
    }

    fn const_num_as_f64(&self, val: ValueId) -> Option<f64> {
        let mut cur = val;
        let mut negate = false;
        const MAX_UNWRAP_DEPTH: usize = 4;
        for _ in 0..MAX_UNWRAP_DEPTH {
            if let Some(c) = self.func.const_value(cur) {
                let f = match c {
                    ConstValue::I32(i) => f64::from(i),
                    ConstValue::F64(f) => f,
                };
                return Some(if negate { -f } else { f });
            }
            let node = self.func.node(cur)?;
            match node.op {
                OpCode::I32ToF64 if node.operands().len() == 1 => {
                    cur = node.operands()[0];
                }
                OpCode::NegF64 if node.operands().len() == 1 => {
                    negate = !negate;
                    cur = node.operands()[0];
                }
                _ => return None,
            }
        }
        None
    }

    fn get_const_int(&self, val: ValueId) -> Option<i64> {
        const MAX_INLINE_POW_EXP: f64 = 1000.0;
        let f = self.const_num_as_f64(val)?;
        (f.is_finite() && f.fract() == 0.0 && f.abs() <= MAX_INLINE_POW_EXP).then_some(f as i64)
    }

    fn lower_pow_f64_const_int(&mut self, base: ValueId, exp: i64) -> Result<ValueId, LowerError> {
        if exp == 0 {
            return Ok(self.func.push_const_f64(self.current, 1.0));
        }
        if exp == 1 {
            return Ok(base);
        }
        // Negative exponents on dynamic bases can overflow `base ** |exp|` while the true
        // IEEE-754 result is a non-zero subnormal (or differ by 1 ULP via `(1/base)**|exp|`);
        // fail closed so Boa executes exact IEEE-754 `pow`.
        if exp < 0 {
            return Err(LowerError::Unsupported(
                "negative exponent on dynamic base requires exact IEEE-754 pow",
            ));
        }
        let mut uexp: u64 = exp as u64;
        let mut res = self.func.push_const_f64(self.current, 1.0);
        let mut cur = base;
        while uexp > 0 {
            if uexp % 2 == 1 {
                res =
                    self.func.push_binary(self.current, PushableOp::MulF64, res, cur, IrType::F64);
            }
            uexp /= 2;
            if uexp > 0 {
                cur =
                    self.func.push_binary(self.current, PushableOp::MulF64, cur, cur, IrType::F64);
            }
        }
        Ok(res)
    }

    /// Lowers a JS bitwise operator (`& | ^ << >> >>>`). ECMAScript defines each
    /// as operating on `ToInt32` of BOTH operands (13.15 / 6.1.6.1), so every
    /// operand is first routed through [`Self::lower_to_int32`] (an already-i32
    /// value is the identity; an f64 is narrowed via the modular `F64ToInt32`; a
    /// non-numeric operand fails closed to the interpreter). `& | ^ << >>` yield a
    /// signed i32. `>>>` yields an UNSIGNED 32-bit value that can exceed
    /// `i32::MAX`, so it is modeled as f64 (`UshrI32`) — exact, since every value
    /// in `[0, 2^32)` is representable in f64 (see ops/bitwise_i32.ops, Option A).
    /// The shift COUNT is masked to its low 5 bits inside each shift op's stencil
    /// and oracle, matching JS `count & 0x1f`.
    pub(super) fn lower_bitwise(
        &mut self,
        op: BitwiseOp,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<ValueId, LowerError> {
        let li = self.lower_to_int32(lhs)?;
        let ri = self.lower_to_int32(rhs)?;
        // Map each JS bitwise operator to its IR op. The result TYPE is not
        // restated here: it is read from each op's SSOT-declared signature via
        // `output_type()`, so a typo can never tag `UshrI32` as i32 (or vice versa).
        let ir_op = match op {
            BitwiseOp::And => PushableOp::BitAndI32,
            BitwiseOp::Or => PushableOp::BitOrI32,
            BitwiseOp::Xor => PushableOp::BitXorI32,
            BitwiseOp::Shl => PushableOp::ShlI32,
            BitwiseOp::Shr => PushableOp::ShrI32,
            BitwiseOp::UShr => PushableOp::UshrI32,
        };
        Ok(self.func.push_binary(self.current, ir_op, li, ri, ir_op.output_type()))
    }
}
