//! Statement, loop, and expression helpers for JavaScript mutator AST lowering.

use super::*;

impl<'a> JsMutatorLowerer<'a> {
    fn try_lower_for_range(
        &mut self,
        for_loop: &ForLoop,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<bool, JitMutatorError> {
        let Some(init) = for_loop.init() else {
            return Ok(false);
        };
        let (sym, start_expr) = match init {
            ForLoopInitializer::Lexical(l) => {
                let vars = l.declaration().variable_list().as_ref();
                if vars.len() != 1 {
                    return Ok(false);
                }
                let Binding::Identifier(ident) = vars[0].binding() else {
                    return Ok(false);
                };
                let Some(init_e) = vars[0].init() else {
                    return Ok(false);
                };
                (ident.sym(), self.lower_expr(init_e)?)
            }
            ForLoopInitializer::Var(v) => {
                let vars = v.0.as_ref();
                if vars.len() != 1 {
                    return Ok(false);
                }
                let Binding::Identifier(ident) = vars[0].binding() else {
                    return Ok(false);
                };
                let Some(init_e) = vars[0].init() else {
                    return Ok(false);
                };
                (ident.sym(), self.lower_expr(init_e)?)
            }
            ForLoopInitializer::Expression(_) => return Ok(false),
        };
        let Some(Expression::Binary(bin_cond)) = for_loop.condition() else {
            return Ok(false);
        };
        let Expression::Identifier(lhs_id) = bin_cond.lhs() else {
            return Ok(false);
        };
        if lhs_id.sym() != sym {
            return Ok(false);
        }
        let end_expr = match bin_cond.op() {
            BinaryOp::Relational(RelationalOp::LessThan) => MutatorExpr::Sub(
                Box::new(self.lower_expr(bin_cond.rhs())?),
                Box::new(MutatorExpr::Const(1)),
            ),
            BinaryOp::Relational(RelationalOp::LessThanOrEqual) => {
                self.lower_expr(bin_cond.rhs())?
            }
            _ => return Ok(false),
        };
        let step_expr = match for_loop.final_expr() {
            Some(Expression::Update(u)) => {
                let UpdateTarget::Identifier(uid) = u.target() else {
                    return Ok(false);
                };
                if uid.sym() != sym
                    || !matches!(u.op(), UpdateOp::IncrementPost | UpdateOp::IncrementPre)
                {
                    return Ok(false);
                }
                MutatorExpr::Const(1)
            }
            Some(Expression::Assign(a)) if a.op() == AssignOp::Add => {
                let AssignTarget::Identifier(aid) = a.lhs() else {
                    return Ok(false);
                };
                if aid.sym() != sym {
                    return Ok(false);
                }
                self.lower_expr(a.rhs())?
            }
            _ => return Ok(false),
        };
        let var_id = self.alloc_var(sym);
        let mut body = Vec::new();
        self.lower_stmt(for_loop.body(), &mut body)?;
        out.push(MutatorStmt::ForRange {
            var: var_id,
            start: start_expr,
            end: end_expr,
            step: step_expr,
            body,
        });
        Ok(true)
    }

    pub(super) fn lower_for(
        &mut self,
        for_loop: &ForLoop,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        if self.try_lower_for_range(for_loop, out)? {
            return Ok(());
        }
        if let Some(init) = for_loop.init() {
            match init {
                ForLoopInitializer::Var(v) => self.lower_var_decl(v, out)?,
                ForLoopInitializer::Lexical(l) => self.lower_lexical(l.declaration(), out)?,
                ForLoopInitializer::Expression(e) => self.lower_expr_stmt(e, out)?,
            }
        }
        let cond = match for_loop.condition() {
            Some(c) => self.lower_expr(c)?,
            None => MutatorExpr::Const(1),
        };
        let cond_stmts = std::mem::take(&mut self.pending_helper_stmts);
        let mut body = Vec::new();
        self.lower_stmt(for_loop.body(), &mut body)?;
        if let Some(final_e) = for_loop.final_expr() {
            self.lower_expr_stmt(final_e, &mut body)?;
        }
        if cond_stmts.is_empty() {
            out.push(MutatorStmt::While { cond, body });
        } else {
            let mut full_body = cond_stmts;
            full_body.push(MutatorStmt::If {
                cond: MutatorExpr::CmpEq(Box::new(cond), Box::new(MutatorExpr::Const(0))),
                then_body: vec![MutatorStmt::Break],
                else_body: Vec::new(),
            });
            full_body.extend(body);
            out.push(MutatorStmt::While { cond: MutatorExpr::Const(1), body: full_body });
        }
        Ok(())
    }

    pub(super) fn lower_expr_stmt(
        &mut self,
        expr: &Expression,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        match expr {
            Expression::Assign(assign) => self.lower_assign(assign, out),
            Expression::Update(update) => self.lower_update(update, out),
            Expression::Call(call) => {
                let mut call_stmts = Vec::new();
                self.lower_call_stmt(call, &mut call_stmts)?;
                if !self.pending_helper_stmts.is_empty() {
                    out.append(&mut self.pending_helper_stmts);
                }
                out.extend(call_stmts);
                Ok(())
            }
            other => Err(JitMutatorError::UnsupportedConstruct(format!(
                "unsupported expression statement: {other:?}"
            ))),
        }
    }

    fn lower_update(
        &mut self,
        update: &Update,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        let UpdateTarget::Identifier(ident) = update.target() else {
            return Err(JitMutatorError::UnsupportedConstruct(String::from(
                "update on non-identifier target not supported",
            )));
        };
        let Some(&var_id) = self.vars.get(&ident.sym()) else {
            return Err(JitMutatorError::UnsupportedConstruct(String::from(
                "update on undeclared identifier",
            )));
        };
        let cur = Box::new(MutatorExpr::Var(var_id));
        let one = Box::new(MutatorExpr::Const(1));
        let next = match update.op() {
            UpdateOp::IncrementPost | UpdateOp::IncrementPre => MutatorExpr::Add(cur, one),
            UpdateOp::DecrementPost | UpdateOp::DecrementPre => MutatorExpr::Sub(cur, one),
        };
        out.push(MutatorStmt::AssignVar { var: var_id, expr: next });
        Ok(())
    }

    fn lower_assign(
        &mut self,
        assign: &Assign,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        let rhs = self.lower_expr(assign.rhs())?;
        match assign.lhs() {
            AssignTarget::Identifier(ident) => {
                let Some(&var_id) = self.vars.get(&ident.sym()) else {
                    return Err(JitMutatorError::UnsupportedConstruct(String::from(
                        "assignment to undeclared variable",
                    )));
                };
                let cur = MutatorExpr::Var(var_id);
                let combined = apply_assign_op(assign.op(), cur, rhs)?;
                if !self.pending_helper_stmts.is_empty() {
                    out.append(&mut self.pending_helper_stmts);
                }
                out.push(MutatorStmt::AssignVar { var: var_id, expr: combined });
                Ok(())
            }
            AssignTarget::Access(PropertyAccess::Simple(simple)) => {
                if !self.is_buf_ident(simple.target()) {
                    return Err(JitMutatorError::UnsupportedConstruct(String::from(
                        "indexed assignment target must be buf",
                    )));
                }
                let PropertyAccessField::Expr(idx_expr) = simple.field() else {
                    return Err(JitMutatorError::UnsupportedConstruct(String::from(
                        "named property assignment on buf not supported",
                    )));
                };
                let raw_idx = self.lower_expr(idx_expr)?;
                let idx = if assign.op() == AssignOp::Assign {
                    raw_idx
                } else {
                    self.materialize_single_eval(raw_idx)
                };
                if !self.pending_helper_stmts.is_empty() {
                    out.append(&mut self.pending_helper_stmts);
                }
                if assign.op() == AssignOp::Xor {
                    out.push(MutatorStmt::XorByte0 { index: idx, mask: rhs });
                    return Ok(());
                }
                if assign.op() == AssignOp::Assign {
                    if let MutatorExpr::BitXor(ref l, ref r) = rhs {
                        if **l == MutatorExpr::GetByte0(Box::new(idx.clone())) {
                            out.push(MutatorStmt::XorByte0 { index: idx, mask: (**r).clone() });
                            return Ok(());
                        }
                    }
                }
                let cur_byte = MutatorExpr::GetByte0(Box::new(idx.clone()));
                let val = apply_assign_op(assign.op(), cur_byte, rhs)?;
                out.push(MutatorStmt::SetByte0 { index: idx, value: val });
                Ok(())
            }
            other => Err(JitMutatorError::UnsupportedConstruct(format!(
                "unsupported assignment target: {other:?}"
            ))),
        }
    }

    pub(in crate::jit::mutator_jit) fn resolve_callee_name(
        &self,
        expr: &Expression,
    ) -> Option<String> {
        match expr {
            Expression::Identifier(id) => self.sym_str(id.sym()).map(str::to_string),
            Expression::PropertyAccess(PropertyAccess::Simple(simple)) => {
                let Expression::Identifier(obj_id) = simple.target() else {
                    return None;
                };
                let PropertyAccessField::Const(field_id) = simple.field() else {
                    return None;
                };
                let obj = self.sym_str(obj_id.sym())?;
                let ns = if obj == "cit" { "boajit" } else { obj };
                let field = self.sym_str(field_id.sym())?;
                Some(format!("{ns}.{field}"))
            }
            _ => None,
        }
    }

    pub(in crate::jit::mutator_jit) fn extract_string_arg(
        &self,
        expr: &Expression,
    ) -> Result<Vec<u8>, JitMutatorError> {
        let Expression::Literal(lit) = expr else {
            return Err(JitMutatorError::UnsupportedConstruct(String::from(
                "expected string literal argument",
            )));
        };
        let LiteralKind::String(sym) = lit.kind() else {
            return Err(JitMutatorError::UnsupportedConstruct(String::from(
                "expected string literal argument",
            )));
        };
        let s = self.sym_str(*sym).ok_or_else(|| {
            JitMutatorError::UnsupportedConstruct(String::from("non-UTF8 string literal"))
        })?;
        Ok(s.as_bytes().to_vec())
    }

    pub(in crate::jit::mutator_jit) fn extract_single_byte_arg(
        &self,
        expr: &Expression,
    ) -> Result<u8, JitMutatorError> {
        if let Expression::Literal(lit) = expr {
            match lit.kind() {
                LiteralKind::Int(i) => return Ok((*i & 0xff) as u8),
                LiteralKind::String(sym) => {
                    if let Some(b) = self.sym_str(*sym).and_then(|s| s.bytes().next()) {
                        return Ok(b);
                    }
                }
                _ => {}
            }
        }
        Err(JitMutatorError::UnsupportedConstruct(String::from(
            "expected constant byte or 1-char string delimiter argument",
        )))
    }

    pub(in crate::jit::mutator_jit) fn lower_expr(
        &mut self,
        expr: &Expression,
    ) -> Result<MutatorExpr, JitMutatorError> {
        self.bump_expr_nodes(1)?;
        match expr {
            Expression::Literal(lit) => match lit.kind() {
                LiteralKind::Int(i) => Ok(MutatorExpr::Const(i64::from(*i))),
                LiteralKind::Num(n) if n.fract() == 0.0 => Ok(MutatorExpr::Const(*n as i64)),
                LiteralKind::Bool(b) => Ok(MutatorExpr::Const(i64::from(*b))),
                other => Err(JitMutatorError::UnsupportedConstruct(format!(
                    "unsupported literal: {other:?}"
                ))),
            },
            Expression::Parenthesized(p) => self.lower_expr(p.expression()),
            Expression::Identifier(ident) => {
                let sym = ident.sym();
                if let Some((sub, weight)) = self.param_subst.get(&sym).cloned() {
                    self.bump_expr_nodes(weight)?;
                    return Ok(sub);
                }
                if self.is_max_size_ident(sym) {
                    return Ok(MutatorExpr::MaxSize);
                }
                if let Some(&var_id) = self.vars.get(&sym) {
                    return Ok(MutatorExpr::Var(var_id));
                }
                Err(JitMutatorError::UnsupportedConstruct(format!(
                    "unbound identifier {:?}",
                    self.sym_str(sym)
                )))
            }
            Expression::PropertyAccess(PropertyAccess::Simple(simple)) => {
                self.lower_property_access(simple)
            }
            Expression::Unary(u) => {
                let inner = self.lower_expr(u.target())?;
                match u.op() {
                    UnaryOp::Minus => {
                        Ok(MutatorExpr::Sub(Box::new(MutatorExpr::Const(0)), Box::new(inner)))
                    }
                    UnaryOp::Plus => Ok(inner),
                    UnaryOp::Not => {
                        Ok(MutatorExpr::CmpEq(Box::new(inner), Box::new(MutatorExpr::Const(0))))
                    }
                    UnaryOp::Tilde => Ok(MutatorExpr::BitNot(Box::new(inner))),
                    other => Err(JitMutatorError::UnsupportedConstruct(format!(
                        "unsupported unary op: {other:?}"
                    ))),
                }
            }
            Expression::Conditional(cond) => {
                let c = self.lower_expr(cond.condition())?;
                let tv = self.lower_expr(cond.if_true())?;
                let ev = self.lower_expr(cond.if_false())?;
                Ok(MutatorExpr::Select {
                    cond: Box::new(c),
                    then_val: Box::new(tv),
                    else_val: Box::new(ev),
                })
            }
            Expression::Binary(bin) => self.lower_binary(bin),
            Expression::Call(call) => self.lower_call_expr(call),
            other => Err(JitMutatorError::UnsupportedConstruct(format!(
                "unsupported expression: {other:?}"
            ))),
        }
    }

    fn lower_property_access(
        &mut self,
        simple: &boa_ast::expression::access::SimplePropertyAccess,
    ) -> Result<MutatorExpr, JitMutatorError> {
        if self.is_buf_ident(simple.target()) {
            return match simple.field() {
                PropertyAccessField::Const(id) if self.sym_str(id.sym()) == Some("length") => {
                    Ok(MutatorExpr::BufLen)
                }
                PropertyAccessField::Expr(idx_expr) => {
                    let idx = self.lower_expr(idx_expr)?;
                    Ok(MutatorExpr::GetByte0(Box::new(idx)))
                }
                other => Err(JitMutatorError::UnsupportedConstruct(format!(
                    "unsupported property access on buf: {other:?}"
                ))),
            };
        }
        if let Expression::Identifier(arr_id) = simple.target() {
            if let Some(elems) = self.const_arrays.get(&arr_id.sym()).cloned() {
                return match simple.field() {
                    PropertyAccessField::Const(id) if self.sym_str(id.sym()) == Some("length") => {
                        Ok(MutatorExpr::Const(elems.len() as i64))
                    }
                    PropertyAccessField::Expr(idx_expr) => {
                        let idx0 = self.lower_expr(idx_expr)?;
                        let idx1 =
                            MutatorExpr::Add(Box::new(idx0), Box::new(MutatorExpr::Const(1)));
                        let pairs = elems
                            .into_iter()
                            .enumerate()
                            .map(|(i, v)| ((i + 1) as i64, v))
                            .collect();
                        Ok(MutatorExpr::ConstIntLookup {
                            idx: Box::new(idx1),
                            pairs,
                            default_val: Box::new(MutatorExpr::Const(0)),
                        })
                    }
                    other => Err(JitMutatorError::UnsupportedConstruct(format!(
                        "unsupported property access on const array: {other:?}"
                    ))),
                };
            }
        }
        Err(JitMutatorError::UnsupportedConstruct(String::from(
            "property access receiver must be buf or a const integer array",
        )))
    }

    fn lower_binary(&mut self, bin: &Binary) -> Result<MutatorExpr, JitMutatorError> {
        let lhs = Box::new(self.lower_expr(bin.lhs())?);
        let rhs = Box::new(self.lower_expr(bin.rhs())?);
        match bin.op() {
            BinaryOp::Arithmetic(op) => match op {
                ArithmeticOp::Add => Ok(MutatorExpr::Add(lhs, rhs)),
                ArithmeticOp::Sub => Ok(MutatorExpr::Sub(lhs, rhs)),
                ArithmeticOp::Mul => Ok(MutatorExpr::Mul(lhs, rhs)),
                ArithmeticOp::Div => Ok(MutatorExpr::Div(lhs, rhs)),
                ArithmeticOp::Mod => Ok(MutatorExpr::Mod(lhs, rhs)),
                ArithmeticOp::Exp => Err(JitMutatorError::UnsupportedConstruct(String::from(
                    "exponentiation operator not supported in integer mutator IR",
                ))),
            },
            BinaryOp::Bitwise(op) => match op {
                BitwiseOp::And => Ok(MutatorExpr::BitAnd(lhs, rhs)),
                BitwiseOp::Or => Ok(MutatorExpr::BitOr(lhs, rhs)),
                BitwiseOp::Xor => Ok(MutatorExpr::BitXor(lhs, rhs)),
                BitwiseOp::Shl => Ok(MutatorExpr::Shl(lhs, rhs)),
                BitwiseOp::Shr => Ok(MutatorExpr::Shr(lhs, rhs)),
                BitwiseOp::UShr => Ok(MutatorExpr::Ushr(lhs, rhs)),
            },
            BinaryOp::Relational(op) => match op {
                RelationalOp::Equal | RelationalOp::StrictEqual => Ok(MutatorExpr::CmpEq(lhs, rhs)),
                RelationalOp::NotEqual | RelationalOp::StrictNotEqual => {
                    Ok(MutatorExpr::CmpNe(lhs, rhs))
                }
                RelationalOp::LessThan => Ok(MutatorExpr::CmpLt(lhs, rhs)),
                RelationalOp::LessThanOrEqual => Ok(MutatorExpr::CmpLe(lhs, rhs)),
                RelationalOp::GreaterThan => Ok(MutatorExpr::CmpGt(lhs, rhs)),
                RelationalOp::GreaterThanOrEqual => Ok(MutatorExpr::CmpGe(lhs, rhs)),
                _ => Err(JitMutatorError::UnsupportedConstruct(String::from(
                    "in/instanceof relational op not supported",
                ))),
            },
            BinaryOp::Logical(op) => match op {
                LogicalOp::And => Ok(MutatorExpr::Select {
                    cond: lhs,
                    then_val: rhs,
                    else_val: Box::new(MutatorExpr::Const(0)),
                }),
                LogicalOp::Or => {
                    let single_lhs = Box::new(self.materialize_single_eval(*lhs));
                    Ok(MutatorExpr::Select {
                        cond: single_lhs.clone(),
                        then_val: single_lhs,
                        else_val: rhs,
                    })
                }
                LogicalOp::Coalesce => Err(JitMutatorError::UnsupportedConstruct(String::from(
                    "nullish coalescing operator '??' is not supported in integer mutator IR",
                ))),
            },
            BinaryOp::Comma => Ok(*rhs),
        }
    }
}
