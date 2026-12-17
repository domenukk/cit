//! Relational (`<`, `<=`, `>`, `>=`, `==`, `===`), logical (`&&`, `||`, `??`), boolean coercion,
//! and ternary `Select` (`? :`) lowering (`boajit::jit::ir_lower::comparisons_and_select`).

use super::*;

impl Lowerer {
    /// Lowers a short-circuit logical `a && b` / `a || b` onto the shared
    /// [`lower_select`](Self::lower_select) diamond. The lhs ALWAYS evaluates; its
    /// truthiness picks which arm's value the select yields, so both operators
    /// return the OPERAND value (JS semantics), never a coerced boolean:
    ///
    /// * `a && b`: truthy `a` ⇒ take the rhs (value `b`); falsy `a` ⇒ pass `a`.
    /// * `a || b`: truthy `a` ⇒ pass `a`; falsy `a` ⇒ take the rhs (value `b`).
    ///
    /// The pass-through arm emits NO rhs nodes (its closure just returns the
    /// already-lowered `lval`), so the rhs's side effects only occur on the taken
    /// path — short-circuit holds. `lval` is defined in `self.current`, which
    /// dominates the join, so returning it as an arm value is valid SSA even though
    /// the pass-through arm block adds no instructions. Nullish `??` is not routed
    /// here (the caller only intercepts `And`/`Or`); its arm below is defensive.
    pub(super) fn lower_logical(
        &mut self,
        op: LogicalOp,
        lhs: &Expression,
        rhs: &Expression,
    ) -> Result<ValueId, LowerError> {
        let lval = self.lower_expr(lhs)?;
        match op {
            LogicalOp::And => {
                let test = self.lower_to_boolean(lval)?;
                self.lower_select(test, |s| s.lower_expr(rhs), |_| Ok(lval))
            }
            LogicalOp::Or => {
                let test = self.lower_to_boolean(lval)?;
                self.lower_select(test, |_| Ok(lval), |s| s.lower_expr(rhs))
            }
            LogicalOp::Coalesce => {
                if let Some(opt) = self.optional_scalar_meta.get(&lval).copied() {
                    return self.lower_select(
                        opt.is_undef,
                        |s| s.lower_expr(rhs),
                        |_| Ok(opt.scalar_val),
                    );
                }
                match self.func.value_type(lval) {
                    IrType::I32 | IrType::F64 | IrType::Bool => Ok(lval),
                    IrType::Val => match self.func.node(lval).map(|n| n.op) {
                        Some(OpCode::ConstNull | OpCode::ConstUndefined) => self.lower_expr(rhs),
                        Some(OpCode::Alloc) => Ok(lval),
                        _ => {
                            let is_nullish = self.func.push_unary(
                                self.current,
                                PushableOp::IsNullOrUndefined,
                                lval,
                                IrType::Bool,
                            );
                            self.lower_select(is_nullish, |s| s.lower_expr(rhs), |_| Ok(lval))
                        }
                    },
                    IrType::Ptr(_) => Err(LowerError::Unsupported("raw pointer in coalesce")),
                }
            }
        }
    }

    /// Lowers a value-yielding select `cond ? then : else` — the shared primitive
    /// behind the ternary conditional (§3.4) and both short-circuit logical
    /// operators (§3.5). It is [`lower_if`](Self::lower_if)'s `cond → {then, else}
    /// → join` diamond plus ONE extra join param — the RESULT PHI — carrying the
    /// selected arm value.
    ///
    /// `cond_bool` is an already-`Bool` test in `self.current`. `eval_then` /
    /// `eval_else` each produce their arm's value IN that arm's block, so only the
    /// taken arm's nodes are emitted on a given path (side effects short-circuit).
    /// The two arm types are unified by
    /// [`unify_select_type`](Self::unify_select_type) and each arm value is coerced
    /// to that type in its OWN exit block, so both result edge args have IR type
    /// EXACTLY the join result-param type — the guarantee `edge_args` does NOT
    /// provide for the (non-carried) result phi (see the step-9 note).
    fn eval_select_arm(
        &mut self,
        arm_block: BlockId,
        arm_params: &[ValueId],
        carried: &[Sym],
        eval_arm: impl FnOnce(&mut Self) -> Result<ValueId, LowerError>,
    ) -> Result<(ValueId, HashMap<Sym, ValueId>, BlockId), LowerError> {
        self.current = arm_block;
        self.rebind(carried, arm_params);
        let arm_val = eval_arm(self)?;
        self.scope_out_body_locals(carried);
        let arm_env = self.env.clone();
        let arm_exit = self.current;
        Ok((arm_val, arm_env, arm_exit))
    }

    pub(super) fn lower_select(
        &mut self,
        cond_bool: ValueId,
        eval_then: impl FnOnce(&mut Self) -> Result<ValueId, LowerError>,
        eval_else: impl FnOnce(&mut Self) -> Result<ValueId, LowerError>,
    ) -> Result<ValueId, LowerError> {
        debug_assert_eq!(
            self.func.value_type(cond_bool),
            IrType::Bool,
            "lower_select requires an already-Bool condition",
        );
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
                cond: cond_bool,
                then_block,
                then_args: entry_args.clone(),
                else_block,
                else_args: entry_args,
            },
        );

        let (then_val, then_env, then_exit) =
            self.eval_select_arm(then_block, &then_params, &carried, eval_then)?;
        let (else_val, else_env, else_exit) =
            self.eval_select_arm(else_block, &else_params, &carried, eval_else)?;

        let join_carried_types: Vec<IrType> = carried
            .iter()
            .map(|sym| {
                Self::unify_select_type(
                    self.func.value_type(then_env[sym]),
                    self.func.value_type(else_env[sym]),
                )
            })
            .collect::<Result<_, _>>()?;
        let join_carried_metas: Vec<Option<HeapMeta>> = carried
            .iter()
            .map(|sym| {
                let tm = self.heap_meta_of(then_env[sym]);
                let em = self.heap_meta_of(else_env[sym]);
                let is_str = |m: &Option<HeapMeta>| {
                    matches!(m, Some(HeapMeta::String(_) | HeapMeta::DynamicString))
                };
                if is_str(&tm) != is_str(&em) {
                    return Err(LowerError::Unsupported(
                        "incompatible string and non-string select carried merge",
                    ));
                }
                Ok(HeapMeta::meet(tm.as_ref(), em.as_ref()))
            })
            .collect::<Result<_, _>>()?;

        let ty = Self::unify_select_type(
            self.func.value_type(then_val),
            self.func.value_type(else_val),
        )?;
        let merged_val_meta =
            if ty == IrType::Val { self.merge_select_val_metas(then_val, else_val)? } else { None };

        self.current = then_exit;
        self.env = then_env;
        let mut then_args = self.edge_args(&carried, &join_carried_types, &join_carried_metas)?;
        let then_coerced = self.coerce_select_arm(then_val, ty)?;

        self.current = else_exit;
        self.env = else_env;
        let mut else_args = self.edge_args(&carried, &join_carried_types, &join_carried_metas)?;
        let else_coerced = self.coerce_select_arm(else_val, ty)?;

        let join_carried = self.add_carried_params(join, &join_carried_types, &join_carried_metas);
        let result = self.func.add_block_param(join, ty);
        if let Some(meta) = merged_val_meta {
            self.install_heap_meta(result, &meta);
        }
        if self.holey_loads.contains(&then_val) || self.holey_loads.contains(&else_val) {
            self.holey_loads.insert(result);
        }

        then_args.push(then_coerced);
        self.func.set_terminator(then_exit, Terminator::Jump { target: join, args: then_args });
        else_args.push(else_coerced);
        self.func.set_terminator(else_exit, Terminator::Jump { target: join, args: else_args });

        self.current = join;
        self.rebind(&carried, &join_carried);
        Ok(result)
    }

    /// Coerces a select arm value to the unified result-phi type `ty`, appending
    /// any widen to `self.current` (the arm's exit block). `unify_select_type` only
    /// ever asks for the `{I32→F64}` widen (via [`coerce_to_f64`](Self::coerce_to_f64));
    /// an already-`ty` value is the identity. The RELEASE-ACTIVE result-phi type
    /// guard: the equality is re-checked as a hard `Err` (not merely a
    /// `debug_assert`) so a future regression that fabricates a mistyped arg can
    /// never launder onto the result phi (which `edge_args` does not cover) — it
    /// fails closed to the interpreter instead.
    fn coerce_select_arm(&mut self, val: ValueId, ty: IrType) -> Result<ValueId, LowerError> {
        let coerced = if self.func.value_type(val) == ty {
            val
        } else {
            // The only widen `unify_select_type` admits is i32→f64; every other
            // mismatch it already rejected with an `Err`.
            self.coerce_to_f64(val)?
        };
        if self.func.value_type(coerced) != ty {
            return Err(LowerError::Unsupported(
                "select arm value could not be coerced to the unified result type",
            ));
        }
        Ok(coerced)
    }

    /// The truthy test (ToBoolean) for a select condition / logical lhs. Reuses
    /// existing ops — the mirror of the `!x` arms in [`lower_unary`](Self::lower_unary),
    /// but producing TRUTHY not falsy:
    ///
    /// * `Bool` → itself (already a truthiness).
    /// * `I32`  → `CmpNeI32(x, 0)` (an i32 is falsy only at 0; no -0 in the lane).
    /// * `F64`  → `NotBool(NotF64(x))` (`NotF64` is falsy at ±0/NaN; invert it).
    /// * `Val`/`Ptr` → fail closed (object/string/array truthiness is the
    ///   documented ceiling — needs a ToBoolean the lattice lacks).
    pub(super) fn lower_to_boolean(&mut self, value: ValueId) -> Result<ValueId, LowerError> {
        if let Some(opt) = self.optional_scalar_meta.get(&value).copied() {
            let inner = self.lower_to_boolean(opt.scalar_val)?;
            return self.lower_select(
                opt.is_undef,
                |s| Ok(s.push_const_bool(false)),
                |_| Ok(inner),
            );
        }
        match self.func.value_type(value) {
            IrType::Bool => Ok(value),
            IrType::I32 => {
                let zero = self.func.push_const_i32(self.current, 0);
                Ok(self.func.push_binary(
                    self.current,
                    PushableOp::CmpNeI32,
                    value,
                    zero,
                    IrType::Bool,
                ))
            }
            IrType::F64 => {
                let falsy =
                    self.func.push_unary(self.current, PushableOp::NotF64, value, IrType::Bool);
                Ok(self.func.push_unary(self.current, PushableOp::NotBool, falsy, IrType::Bool))
            }
            IrType::Val => match self.func.node(value).map(|n| n.op) {
                Some(OpCode::ConstNull | OpCode::ConstUndefined) => Ok(self.push_const_bool(false)),
                _ => Err(LowerError::Unsupported("truthiness of non-numeric select condition")),
            },
            IrType::Ptr(_) => {
                Err(LowerError::Unsupported("truthiness of non-numeric select condition"))
            }
        }
    }

    fn merge_select_val_metas(
        &self,
        then_val: ValueId,
        else_val: ValueId,
    ) -> Result<Option<HeapMeta>, LowerError> {
        if self.optional_scalar_meta.contains_key(&then_val)
            || self.optional_scalar_meta.contains_key(&else_val)
        {
            return Err(LowerError::Unsupported("optional scalar in Val select arm"));
        }
        let is_nullish = |v: ValueId| {
            matches!(
                self.func.node(v).map(|n| n.op),
                Some(OpCode::ConstNull | OpCode::ConstUndefined)
            )
        };
        let is_field_val = |v: ValueId| {
            matches!(self.func.node(v).map(|n| n.op), Some(OpCode::GetField))
                && self.func.value_type(v) == IrType::Val
        };
        let tm = self.heap_meta_of(then_val);
        let em = self.heap_meta_of(else_val);
        match (&tm, &em) {
            (Some(HeapMeta::Object(_)), Some(HeapMeta::Object(_))) => {
                Ok(HeapMeta::meet(tm.as_ref(), em.as_ref()))
            }
            (Some(HeapMeta::Object(_)), None) if is_nullish(else_val) || is_field_val(else_val) => {
                Ok(None)
            }
            (None, Some(HeapMeta::Object(_))) if is_nullish(then_val) || is_field_val(then_val) => {
                Ok(None)
            }
            (
                Some(HeapMeta::String(_) | HeapMeta::DynamicString),
                Some(HeapMeta::String(_) | HeapMeta::DynamicString),
            ) => Ok(HeapMeta::meet(tm.as_ref(), em.as_ref())),
            (None, None) if is_nullish(then_val) && is_nullish(else_val) => Ok(None),
            _ => Err(LowerError::Unsupported(
                "select arms have incompatible types (bool/number mix or heap Val arm)",
            )),
        }
    }

    pub(super) fn unify_select_type(t_then: IrType, t_else: IrType) -> Result<IrType, LowerError> {
        match (t_then, t_else) {
            (IrType::I32, IrType::I32) => Ok(IrType::I32),
            (IrType::F64, IrType::F64)
            | (IrType::I32, IrType::F64)
            | (IrType::F64, IrType::I32) => Ok(IrType::F64),
            (IrType::Bool, IrType::Bool) => Ok(IrType::Bool),
            (IrType::Val, IrType::Val) => Ok(IrType::Val),
            _ => Err(LowerError::Unsupported(
                "select arms have incompatible types (bool/number mix or heap Val arm)",
            )),
        }
    }

    fn lower_null_or_undef_relational(
        &mut self,
        op: RelationalOp,
        target: ValueId,
        strict_check_op: PushableOp,
    ) -> Option<ValueId> {
        if self.holey_loads.contains(&target) {
            return None;
        }
        let target_ty = self.func.value_type(target);
        if matches!(
            op,
            RelationalOp::Equal
                | RelationalOp::StrictEqual
                | RelationalOp::NotEqual
                | RelationalOp::StrictNotEqual
        ) && target_ty != IrType::Val
            && !matches!(target_ty, IrType::Ptr(_))
        {
            return Some(
                self.push_const_bool(!matches!(
                    op,
                    RelationalOp::Equal | RelationalOp::StrictEqual
                )),
            );
        }
        match op {
            RelationalOp::Equal => Some(self.func.push_unary(
                self.current,
                PushableOp::IsNullOrUndefined,
                target,
                IrType::Bool,
            )),
            RelationalOp::NotEqual => {
                let res = self.func.push_unary(
                    self.current,
                    PushableOp::IsNullOrUndefined,
                    target,
                    IrType::Bool,
                );
                Some(self.func.push_unary(self.current, PushableOp::NotBool, res, IrType::Bool))
            }
            RelationalOp::StrictEqual => {
                Some(self.func.push_unary(self.current, strict_check_op, target, IrType::Bool))
            }
            RelationalOp::StrictNotEqual => {
                let res = self.func.push_unary(self.current, strict_check_op, target, IrType::Bool);
                Some(self.func.push_unary(self.current, PushableOp::NotBool, res, IrType::Bool))
            }
            _ => None,
        }
    }

    fn try_lower_optional_scalar_relational(
        &mut self,
        op: RelationalOp,
        opt: builtins_and_optional::OptionalScalarMeta,
        other: ValueId,
    ) -> Result<ValueId, LowerError> {
        let other_op = self.func.node(other).map(|n| n.op);
        if other_op == Some(OpCode::ConstUndefined) {
            return match op {
                RelationalOp::Equal | RelationalOp::StrictEqual => Ok(opt.is_undef),
                RelationalOp::NotEqual | RelationalOp::StrictNotEqual => Ok(self.func.push_unary(
                    self.current,
                    PushableOp::NotBool,
                    opt.is_undef,
                    IrType::Bool,
                )),
                _ => Err(LowerError::Unsupported("ordered comparison against undefined")),
            };
        }
        if other_op == Some(OpCode::ConstNull) {
            return match op {
                RelationalOp::Equal => Ok(opt.is_undef),
                RelationalOp::NotEqual => Ok(self.func.push_unary(
                    self.current,
                    PushableOp::NotBool,
                    opt.is_undef,
                    IrType::Bool,
                )),
                RelationalOp::StrictEqual => Ok(self.push_const_bool(false)),
                RelationalOp::StrictNotEqual => Ok(self.push_const_bool(true)),
                _ => Err(LowerError::Unsupported("ordered comparison against null")),
            };
        }
        if matches!(self.func.value_type(other), IrType::I32 | IrType::F64 | IrType::Bool)
            && matches!(
                op,
                RelationalOp::Equal
                    | RelationalOp::StrictEqual
                    | RelationalOp::NotEqual
                    | RelationalOp::StrictNotEqual
            )
        {
            let on_undef = matches!(op, RelationalOp::NotEqual | RelationalOp::StrictNotEqual);
            let b_i32 = self.func.value_type(opt.scalar_val) == IrType::I32
                && self.func.value_type(other) == IrType::I32;
            return self.lower_select(
                opt.is_undef,
                |s| Ok(s.push_const_bool(on_undef)),
                |s| s.lower_relational(op, opt.scalar_val, other, b_i32),
            );
        }
        Err(LowerError::Unsupported("unsupported comparison on optional scalar"))
    }

    fn lower_heap_relational(
        &mut self,
        op: RelationalOp,
        lhs: ValueId,
        rhs: ValueId,
        l_is_heap: bool,
        r_is_heap: bool,
    ) -> Result<ValueId, LowerError> {
        if let Some(opt_l) = self.optional_scalar_meta.get(&lhs).copied() {
            if self.optional_scalar_meta.contains_key(&rhs) {
                return Err(LowerError::Unsupported(
                    "relational comparison between two optional-chained scalars requires interpreter",
                ));
            }
            return self.try_lower_optional_scalar_relational(op, opt_l, rhs);
        }
        if let Some(opt_r) = self.optional_scalar_meta.get(&rhs).copied() {
            return self.try_lower_optional_scalar_relational(op, opt_r, lhs);
        }
        let lhs_op = self.func.node(lhs).map(|n| n.op);
        let rhs_op = self.func.node(rhs).map(|n| n.op);
        if lhs_op == Some(OpCode::ConstNull) || rhs_op == Some(OpCode::ConstNull) {
            let target = if rhs_op == Some(OpCode::ConstNull) { lhs } else { rhs };
            if let Some(res) = self.lower_null_or_undef_relational(op, target, PushableOp::IsNull) {
                return Ok(res);
            }
        }
        if lhs_op == Some(OpCode::ConstUndefined) || rhs_op == Some(OpCode::ConstUndefined) {
            let target = if rhs_op == Some(OpCode::ConstUndefined) { lhs } else { rhs };
            if let Some(res) =
                self.lower_null_or_undef_relational(op, target, PushableOp::IsUndefined)
            {
                return Ok(res);
            }
        }
        if l_is_heap && r_is_heap {
            if matches!(
                op,
                RelationalOp::LessThan
                    | RelationalOp::LessThanOrEqual
                    | RelationalOp::GreaterThan
                    | RelationalOp::GreaterThanOrEqual
            ) {
                return Err(LowerError::Unsupported(
                    "relational comparison between dynamic heap values",
                ));
            }
            let eq_op = if matches!(op, RelationalOp::Equal | RelationalOp::NotEqual) {
                PushableOp::CmpLooseVal
            } else {
                PushableOp::CmpStrictVal
            };
            let eq_val = self.func.push_binary(self.current, eq_op, lhs, rhs, IrType::Bool);
            if matches!(op, RelationalOp::NotEqual | RelationalOp::StrictNotEqual) {
                return Ok(self.func.push_unary(
                    self.current,
                    PushableOp::NotBool,
                    eq_val,
                    IrType::Bool,
                ));
            }
            if matches!(op, RelationalOp::Equal | RelationalOp::StrictEqual) {
                return Ok(eq_val);
            }
            return Err(LowerError::Unsupported(
                "relational comparison between dynamic heap values",
            ));
        }
        Err(LowerError::Unsupported(
            "relational or equality comparison between heap value and scalar",
        ))
    }

    /// Lowers a JS relational/equality operator over numeric operands, producing
    /// an [`IrType::Bool`]. Two i32 operands use the `Cmp*I32` ops; any f64
    /// operand promotes both to f64 and uses the unordered-aware `Cmp*F64` ops
    /// (so a NaN operand yields the IEEE result: every ordered predicate false,
    /// `!=` true).
    pub(super) fn lower_relational(
        &mut self,
        op: RelationalOp,
        lhs: ValueId,
        rhs: ValueId,
        both_i32: bool,
    ) -> Result<ValueId, LowerError> {
        let l_is_const_str =
            self.func.value_type(lhs) == IrType::Val && self.string_meta.contains_key(&lhs);
        let r_is_const_str =
            self.func.value_type(rhs) == IrType::Val && self.string_meta.contains_key(&rhs);
        let l_is_str = l_is_const_str || self.dynamic_string_meta.contains(&lhs);
        let r_is_str = r_is_const_str || self.dynamic_string_meta.contains(&rhs);
        if l_is_const_str && r_is_const_str {
            let is_eq = self.string_meta[&lhs].eq_rope(&self.string_meta[&rhs]);
            let res_bool = match op {
                RelationalOp::Equal | RelationalOp::StrictEqual => is_eq,
                RelationalOp::NotEqual | RelationalOp::StrictNotEqual => !is_eq,
                _ => {
                    return Err(LowerError::Unsupported("unsupported string relational operation"))
                }
            };
            return Ok(self.push_const_bool(res_bool));
        }
        if l_is_str && r_is_str {
            return match op {
                RelationalOp::Equal | RelationalOp::StrictEqual => Ok(self.func.push_binary(
                    self.current,
                    PushableOp::CmpStrictVal,
                    lhs,
                    rhs,
                    IrType::Bool,
                )),
                RelationalOp::NotEqual | RelationalOp::StrictNotEqual => {
                    let eq = self.func.push_binary(
                        self.current,
                        PushableOp::CmpStrictVal,
                        lhs,
                        rhs,
                        IrType::Bool,
                    );
                    Ok(self.func.push_unary(self.current, PushableOp::NotBool, eq, IrType::Bool))
                }
                _ => Err(LowerError::Unsupported("unsupported dynamic string relational op")),
            };
        }
        let l_is_heap = matches!(self.func.value_type(lhs), IrType::Val | IrType::Ptr(_));
        let r_is_heap = matches!(self.func.value_type(rhs), IrType::Val | IrType::Ptr(_));
        if (l_is_str || r_is_str) && (!l_is_heap || !r_is_heap) {
            return match op {
                RelationalOp::StrictEqual => Ok(self.push_const_bool(false)),
                RelationalOp::StrictNotEqual => Ok(self.push_const_bool(true)),
                RelationalOp::Equal
                | RelationalOp::NotEqual
                | RelationalOp::LessThan
                | RelationalOp::LessThanOrEqual
                | RelationalOp::GreaterThan
                | RelationalOp::GreaterThanOrEqual
                    if l_is_const_str || r_is_const_str =>
                {
                    self.lower_f64_relational(op, lhs, rhs)
                }
                _ => Err(LowerError::Unsupported(
                    "loose relational operation between string and non-string",
                )),
            };
        }
        if (l_is_str || r_is_str)
            && !matches!(op, RelationalOp::StrictEqual | RelationalOp::StrictNotEqual)
        {
            return Err(LowerError::Unsupported(
                "loose or ordered comparison between string and non-string heap value",
            ));
        }
        if l_is_heap || r_is_heap {
            return self.lower_heap_relational(op, lhs, rhs, l_is_heap, r_is_heap);
        }
        let l_is_bool = self.func.value_type(lhs) == IrType::Bool;
        let r_is_bool = self.func.value_type(rhs) == IrType::Bool;
        if l_is_bool != r_is_bool {
            if matches!(op, RelationalOp::StrictEqual) {
                return Ok(self.push_const_bool(false));
            }
            if matches!(op, RelationalOp::StrictNotEqual) {
                return Ok(self.push_const_bool(true));
            }
        }
        if both_i32 {
            let ir_op = match op {
                RelationalOp::LessThan => PushableOp::CmpLtI32,
                RelationalOp::LessThanOrEqual => PushableOp::CmpLeI32,
                RelationalOp::GreaterThan => PushableOp::CmpGtI32,
                RelationalOp::GreaterThanOrEqual => PushableOp::CmpGeI32,
                RelationalOp::Equal | RelationalOp::StrictEqual => PushableOp::CmpEqI32,
                RelationalOp::NotEqual | RelationalOp::StrictNotEqual => PushableOp::CmpNeI32,
                _ => return Err(LowerError::Unsupported("unsupported relational operator")),
            };
            return Ok(self.func.push_binary(self.current, ir_op, lhs, rhs, IrType::Bool));
        }
        self.lower_f64_relational(op, lhs, rhs)
    }

    fn lower_f64_relational(
        &mut self,
        op: RelationalOp,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<ValueId, LowerError> {
        let lf = self.coerce_to_f64(lhs)?;
        let rf = self.coerce_to_f64(rhs)?;
        let ir_op = match op {
            RelationalOp::LessThan => PushableOp::CmpLtF64,
            RelationalOp::LessThanOrEqual => PushableOp::CmpLeF64,
            RelationalOp::GreaterThan => PushableOp::CmpGtF64,
            RelationalOp::GreaterThanOrEqual => PushableOp::CmpGeF64,
            RelationalOp::Equal | RelationalOp::StrictEqual => PushableOp::CmpEqF64,
            RelationalOp::NotEqual | RelationalOp::StrictNotEqual => PushableOp::CmpNeF64,
            _ => return Err(LowerError::Unsupported("unsupported relational operator")),
        };
        Ok(self.func.push_binary(self.current, ir_op, lf, rf, IrType::Bool))
    }

    /// S3c/S4 — lowers a property access. Two shapes are natively owned:
    ///
    /// 1. **Array bracket read** `arr[idx]`: the base must be a statically-known
    ///    native array (in `array_meta`) and the index an i32. Lowers to the
    ///    backend's bounds-checked scalar `Load` fast path.
    ///
    /// 2. **Object dot read** `obj.field` (M4.3): the base must be a statically-known
    ///    native object (in `object_meta`) and the property a literal identifier whose
    ///    name is in the object's shape. Lowers to a shape-guarded `GetField` fast
    ///    path — no hash lookup, direct slot read.
    ///
    /// Everything else (private, super, computed-string bracket, `.length`, unknown
    /// base) fails closed (deopt). JS OOB/shape-mismatch semantics are preserved
    /// by the deopt (EMPHASIS #2), and no load touches memory before it may bail
    /// (EMPHASIS #1).
    /// Pushes an IR boolean constant value onto the current block.
    pub(super) fn push_const_bool(&mut self, val: bool) -> ValueId {
        let zero = self.func.push_const_i32(self.current, 0);
        let op = if val { PushableOp::CmpEqI32 } else { PushableOp::CmpNeI32 };
        self.func.push_binary(self.current, op, zero, zero, IrType::Bool)
    }
}
