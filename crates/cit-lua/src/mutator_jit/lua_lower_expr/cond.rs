//! Numeric `for` range and Lua 5.4 truthiness (`lower_cond_expr`) lowering for [`LuaMutatorLowerer`].

use super::super::lua_builtins::{
    expr_has_observable_effect, is_const_int_map_hit_proven, stmts_assign_local_name,
};
use super::super::lua_lower::{ConstScalarVal, LuaMutatorLowerer, ScalarKind, SymbolState};
use super::super::lua_parser::{LuaAstExpr, LuaAstStmt, LuaTok};
use super::super::{JitMutatorError, MutatorExpr, MutatorStmt};
use super::LUA_FOR_STEP_ZERO_MSG;

impl LuaMutatorLowerer {
    pub(in crate::mutator_jit) fn lower_for_range(
        &mut self,
        var: &str,
        start: &LuaAstExpr,
        end: &LuaAstExpr,
        step: Option<&LuaAstExpr>,
        body: &[LuaAstStmt],
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        let mut s_expr = self.lower_expr(start)?;
        self.flush_pending_stmts(out);
        let mark_e = self.pending_cond_stmts.len();
        let mut e_expr = self.lower_expr(end)?;
        if self.pending_cond_stmts.len() > mark_e && expr_has_observable_effect(&s_expr) {
            let s_tmp = self.alloc_anon_var();
            self.pending_cond_stmts
                .insert(mark_e, MutatorStmt::AssignVar { var: s_tmp, expr: s_expr });
            s_expr = MutatorExpr::Var(s_tmp);
        }
        self.flush_pending_stmts(out);
        let mark_st = self.pending_cond_stmts.len();
        let raw_step = match step {
            Some(st) => self.lower_expr(st)?,
            None => MutatorExpr::Const(1),
        };
        if self.pending_cond_stmts.len() > mark_st {
            if expr_has_observable_effect(&s_expr) {
                let s_tmp = self.alloc_anon_var();
                self.pending_cond_stmts
                    .insert(mark_st, MutatorStmt::AssignVar { var: s_tmp, expr: s_expr });
                s_expr = MutatorExpr::Var(s_tmp);
            }
            if expr_has_observable_effect(&e_expr) {
                let e_tmp = self.alloc_anon_var();
                let pos = if matches!(s_expr, MutatorExpr::Var(_)) { mark_st + 1 } else { mark_st };
                self.pending_cond_stmts.insert(
                    pos.min(self.pending_cond_stmts.len()),
                    MutatorStmt::AssignVar { var: e_tmp, expr: e_expr },
                );
                e_expr = MutatorExpr::Var(e_tmp);
            }
        }
        self.flush_pending_stmts(out);
        if matches!(raw_step, MutatorExpr::Const(0)) {
            let s_tmp = self.alloc_anon_var();
            let e_tmp = self.alloc_anon_var();
            out.push(MutatorStmt::AssignVar { var: s_tmp, expr: s_expr });
            out.push(MutatorStmt::AssignVar { var: e_tmp, expr: e_expr });
            let error_idx = self.intern_error(String::from(LUA_FOR_STEP_ZERO_MSG));
            out.push(MutatorStmt::RaiseError { error_idx });
            return Ok(());
        }
        let step_expr = *self.trap_zero_divisor(Box::new(raw_step), LUA_FOR_STEP_ZERO_MSG)?;
        self.flush_pending_stmts(out);
        let snap = self.snapshot_scope();
        if stmts_assign_local_name(body, var) {
            // Lua 5.4 §3.3.5: protect internal loop counter by binding `var` to a fresh local per iteration.
            let counter_vid = self.alloc_anon_var();
            let shadow_vid = self.bind_fresh_local_var(var);
            let inner = self.lower_loop_body(body)?;
            self.restore_scope(snap);
            let mut full_body = Vec::with_capacity(inner.len() + 1);
            full_body.push(MutatorStmt::AssignVar {
                var: shadow_vid,
                expr: MutatorExpr::Var(counter_vid),
            });
            full_body.extend(inner);
            out.push(MutatorStmt::ForRange {
                var: counter_vid,
                start: s_expr,
                end: e_expr,
                step: step_expr,
                body: full_body,
            });
            return Ok(());
        }
        let vid = self.bind_fresh_local_var(var);
        if let (MutatorExpr::Const(cs), MutatorExpr::Const(ce), MutatorExpr::Const(cstep)) =
            (&s_expr, &e_expr, &step_expr)
        {
            if (*cstep > 0 && cs <= ce) || (*cstep < 0 && ce <= cs) {
                self.var_static_bounds.insert(vid, ((*cs).min(*ce), (*cs).max(*ce)));
            }
        }
        let b_res = self.lower_loop_body(body);
        self.var_static_bounds.remove(&vid);
        self.restore_scope(snap);
        out.push(MutatorStmt::ForRange {
            var: vid,
            start: s_expr,
            end: e_expr,
            step: step_expr,
            body: b_res?,
        });
        Ok(())
    }
    pub(in crate::mutator_jit) fn resolve_call(
        &self,
        expr: &LuaAstExpr,
    ) -> Result<(String, Vec<LuaAstExpr>), JitMutatorError> {
        let LuaAstExpr::Call { callee, method, args } = expr else {
            return Err(JitMutatorError::UnsupportedConstruct(String::from(
                "expected call expression",
            )));
        };
        if let Some(m) = method {
            let is_str_like = match &**callee {
                LuaAstExpr::Ident(n) => matches!(
                    self.symbol_state(n)?,
                    Some(
                        SymbolState::Slice(_)
                            | SymbolState::ConstString { .. }
                            | SymbolState::SingleByte { .. }
                            | SymbolState::DynBytes { .. }
                    )
                ),
                LuaAstExpr::Str(_) => true,
                _ => false,
            };
            if self.is_buf_expr(callee) || is_str_like {
                let mut full_args = Vec::with_capacity(args.len() + 1);
                full_args.push((**callee).clone());
                full_args.extend(args.iter().cloned());
                return Ok((format!("buf:{m}"), full_args));
            }
            return Err(JitMutatorError::UnsupportedConstruct(format!(
                "unsupported method call :{m}"
            )));
        }
        match &**callee {
            LuaAstExpr::Ident(id) => Ok((id.clone(), args.clone())),
            LuaAstExpr::Field(obj, field) => match &**obj {
                LuaAstExpr::Ident(obj_id) => {
                    let ns = if obj_id == "boajit" || obj_id == "cit" {
                        "luafl"
                    } else {
                        obj_id.as_str()
                    };
                    Ok((format!("{ns}.{field}"), args.clone()))
                }
                _ => Err(JitMutatorError::UnsupportedConstruct(String::from(
                    "nested field call not supported",
                ))),
            },
            other => {
                Err(JitMutatorError::UnsupportedConstruct(format!("unsupported callee: {other:?}")))
            }
        }
    }

    pub(in crate::mutator_jit) fn lower_cond_expr(
        &mut self,
        expr: &LuaAstExpr,
    ) -> Result<MutatorExpr, JitMutatorError> {
        if let Some((offset, width, _)) = self.try_extract_nullable_read_call(expr)? {
            return Ok(MutatorExpr::IsInBounds1 { offset: Box::new(offset), width });
        }
        match expr {
            LuaAstExpr::Nil => Ok(MutatorExpr::Const(0)),
            LuaAstExpr::Bool(b) => Ok(MutatorExpr::Const(i64::from(*b))),
            LuaAstExpr::Int(_) | LuaAstExpr::Float(_) | LuaAstExpr::Str(_) => {
                Ok(MutatorExpr::Const(1))
            }
            LuaAstExpr::Unary { op: LuaTok::LParen, expr: inner } => self.lower_cond_expr(inner),
            LuaAstExpr::Unary { op: LuaTok::KwNot, expr: inner } => Ok(MutatorExpr::CmpEq(
                Box::new(self.lower_cond_expr(inner)?),
                Box::new(MutatorExpr::Const(0)),
            )),
            LuaAstExpr::Binary { op: LuaTok::KwAnd, lhs, rhs } => {
                let l = self.lower_cond_expr(lhs)?;
                let mark = self.pending_cond_stmts.len();
                self.lazy_expr_depth += 1;
                let r_res = self.lower_cond_expr(rhs);
                self.lazy_expr_depth -= 1;
                let r = r_res?;
                if self.pending_cond_stmts.len() > mark || expr_has_observable_effect(&r) {
                    return Err(JitMutatorError::UnsupportedConstruct(String::from(
                        "short-circuit 'and' with effectful RHS requires general tier",
                    )));
                }
                Ok(MutatorExpr::Select {
                    cond: Box::new(l),
                    then_val: Box::new(r),
                    else_val: Box::new(MutatorExpr::Const(0)),
                })
            }
            LuaAstExpr::Binary { op: LuaTok::KwOr, lhs, rhs } => {
                let l = self.lower_cond_expr(lhs)?;
                let mark = self.pending_cond_stmts.len();
                self.lazy_expr_depth += 1;
                let r_res = self.lower_cond_expr(rhs);
                self.lazy_expr_depth -= 1;
                let r = r_res?;
                if self.pending_cond_stmts.len() > mark || expr_has_observable_effect(&r) {
                    return Err(JitMutatorError::UnsupportedConstruct(String::from(
                        "short-circuit 'or' with effectful RHS requires general tier",
                    )));
                }
                Ok(MutatorExpr::Select {
                    cond: Box::new(l),
                    then_val: Box::new(MutatorExpr::Const(1)),
                    else_val: Box::new(r),
                })
            }
            LuaAstExpr::Call { .. } => self.lower_cond_call_expr(expr),
            LuaAstExpr::Ident(name) => self.lower_ident_cond_expr(name),
            LuaAstExpr::Field(obj, field) => self.lower_field_cond_expr(obj, field),
            LuaAstExpr::Index(base, idx_ast) => self.lower_index_cond_expr(base, idx_ast),
            LuaAstExpr::Binary {
                op:
                    LuaTok::EqEq
                    | LuaTok::TildeEq
                    | LuaTok::Lt
                    | LuaTok::LtEq
                    | LuaTok::Gt
                    | LuaTok::GtEq,
                ..
            } => self.lower_expr(expr),
            other => {
                if self.extract_const_bytes(other)?.is_some() {
                    return Ok(MutatorExpr::Const(1));
                }
                let v = self.lower_expr(other)?;
                if expr_has_observable_effect(&v) {
                    Ok(MutatorExpr::BitOr(Box::new(v), Box::new(MutatorExpr::Const(1))))
                } else {
                    Ok(MutatorExpr::Const(1))
                }
            }
        }
    }

    fn lower_ident_cond_expr(&self, name: &str) -> Result<MutatorExpr, JitMutatorError> {
        if self.is_max_size_name(name) || self.buf_aliases.contains(name) {
            return Ok(MutatorExpr::Const(1));
        }
        if let Some(guard_vid) = self.symbol_nullable_guard_var(name) {
            return Ok(MutatorExpr::Var(guard_vid));
        }
        if let Some(state) = self.symbol_state(name)? {
            return match state {
                SymbolState::Scalar { kind: ScalarKind::Int, .. } => Ok(MutatorExpr::Const(1)),
                SymbolState::Scalar { var, kind: ScalarKind::Bool | ScalarKind::NullablePosInt } => {
                    Ok(MutatorExpr::Var(*var))
                }
                SymbolState::Scalar { kind: ScalarKind::AlwaysNil, .. } => Ok(MutatorExpr::Const(0)),
                SymbolState::Scalar { kind: ScalarKind::Ambiguous, .. } => {
                    Err(JitMutatorError::UnsupportedConstruct(format!(
                        "ambiguous boolean/nullable/integer variable '{name}' in condition requires general tier"
                    )))
                }
                _ => Ok(MutatorExpr::Const(1)),
            };
        }
        Err(JitMutatorError::UnsupportedConstruct(format!(
            "unbound identifier '{name}' in condition"
        )))
    }

    fn lower_field_cond_expr(
        &self,
        obj: &LuaAstExpr,
        field: &str,
    ) -> Result<MutatorExpr, JitMutatorError> {
        if let LuaAstExpr::Ident(tname) = obj {
            if tname == "math" && matches!(field, "maxinteger" | "mininteger") {
                return Ok(MutatorExpr::Const(1));
            }
            if let Some(SymbolState::ConstStrMap(map)) = self.symbol_state(tname)? {
                return Ok(match map.get(field.as_bytes()) {
                    Some(ConstScalarVal::Bool(b)) => MutatorExpr::Const(i64::from(*b)),
                    Some(ConstScalarVal::Int(_) | ConstScalarVal::Bytes(_)) => {
                        MutatorExpr::Const(1)
                    }
                    None => MutatorExpr::Const(0),
                });
            }
        }
        Err(JitMutatorError::UnsupportedConstruct(format!(
            "unsupported field condition {obj:?}.{field}"
        )))
    }

    fn lower_index_cond_expr(
        &mut self,
        base: &LuaAstExpr,
        idx_ast: &LuaAstExpr,
    ) -> Result<MutatorExpr, JitMutatorError> {
        if let LuaAstExpr::Ident(tname) = base {
            if let Some(SymbolState::ConstStrMap(map)) = self.symbol_state(tname)?.cloned() {
                if let Some(kb) = self.extract_const_bytes(idx_ast)? {
                    return Ok(match map.get(&kb) {
                        Some(ConstScalarVal::Bool(b)) => MutatorExpr::Const(i64::from(*b)),
                        Some(ConstScalarVal::Int(_) | ConstScalarVal::Bytes(_)) => {
                            MutatorExpr::Const(1)
                        }
                        None => MutatorExpr::Const(0),
                    });
                }
            }
            if let Some(SymbolState::ConstIntMap { pairs, .. }) = self.symbol_state(tname)?.cloned()
            {
                let idx = self.lower_expr(idx_ast)?;
                if let MutatorExpr::Const(k) = idx {
                    return Ok(MutatorExpr::Const(i64::from(pairs.iter().any(|&(pk, _)| pk == k))));
                }
                if is_const_int_map_hit_proven(&pairs, &idx, &self.var_static_bounds) {
                    return Ok(if expr_has_observable_effect(&idx) {
                        MutatorExpr::BitOr(Box::new(idx), Box::new(MutatorExpr::Const(1)))
                    } else {
                        MutatorExpr::Const(1)
                    });
                }
            }
        }
        Err(JitMutatorError::UnsupportedConstruct(format!(
            "table lookup condition on {base:?} may yield nil; requires general tier"
        )))
    }

    fn lower_cond_call_expr(&mut self, expr: &LuaAstExpr) -> Result<MutatorExpr, JitMutatorError> {
        if let Ok((cname, cargs)) = self.resolve_call(expr) {
            if cname == "assert" && !cargs.is_empty() {
                return self.lower_assert_expr(&cargs, true);
            }
            if cname == "tonumber" && cargs.len() == 1 {
                if let Some(bytes) = self.extract_const_bytes(&cargs[0])? {
                    let ok = super::super::host_helpers::is_lua_valid_number_bytes(&bytes);
                    return Ok(MutatorExpr::Const(i64::from(ok)));
                }
                if let LuaAstExpr::Ident(sname) = &cargs[0] {
                    if let Some(SymbolState::DynBytes { slot }) = self.symbol_state(sname)?.cloned()
                    {
                        let valid = MutatorExpr::DynBytesGetByte1 {
                            slot,
                            index: Box::new(MutatorExpr::Const(i64::MIN + 1)),
                        };
                        return Ok(if let Some(g) = self.symbol_nullable_guard_var(sname) {
                            MutatorExpr::BitAnd(
                                Box::new(MutatorExpr::CmpNe(
                                    Box::new(MutatorExpr::Var(g)),
                                    Box::new(MutatorExpr::Const(0)),
                                )),
                                Box::new(valid),
                            )
                        } else {
                            valid
                        });
                    }
                }
            }
            if (cname == "string.find" || cname == "buf:find")
                && cargs.len() >= 2
                && self.can_str_find_haystack(&cargs[0])?
            {
                return self.lower_str_find_scalar_expr(&cargs);
            }
            if ((cname == "luafl.find_random" && cargs.len() >= 2)
                || (cname == "luafl.find_balanced" && cargs.len() >= 3)
                || (cname == "luafl.find_top_level" && cargs.len() >= 2))
                && self.can_str_find_haystack(&cargs[0])?
            {
                let fe = self.emit_intrinsic_find_expr(&cname, &cargs, None, None)?;
                return Ok(MutatorExpr::Ushr(Box::new(fe), Box::new(MutatorExpr::Const(32))));
            }
            if (cname == "string.byte" || cname == "buf:byte")
                && !cargs.is_empty()
                && cargs.len() <= 2
            {
                if let Some(bytes) = self.extract_const_bytes(&cargs[0])? {
                    let rel_idx = match cargs.get(1) {
                        Some(idx_arg) => self.lower_expr(idx_arg)?,
                        None => MutatorExpr::Const(1),
                    };
                    if let MutatorExpr::Const(c) = rel_idx {
                        let len = bytes.len() as i64;
                        let eff = if c < 0 { len + c + 1 } else { c };
                        return Ok(MutatorExpr::Const(i64::from(eff >= 1 && eff <= len)));
                    }
                }
            }
        }
        if self.extract_const_bytes(expr)?.is_some() {
            return Ok(MutatorExpr::Const(1));
        }
        let kind = self.infer_scalar_kind(expr)?;
        match kind {
            ScalarKind::AlwaysNil => Ok(MutatorExpr::Const(0)),
            ScalarKind::Ambiguous => Err(JitMutatorError::UnsupportedConstruct(
                "nullable or mixed boolean/integer call in condition requires general tier"
                    .to_string(),
            )),
            ScalarKind::Bool | ScalarKind::NullablePosInt => self.lower_expr(expr),
            ScalarKind::Int => {
                let v = self.lower_expr(expr)?;
                if matches!(v, MutatorExpr::CmpUlt(..)) {
                    Ok(v)
                } else {
                    Ok(MutatorExpr::BitOr(Box::new(v), Box::new(MutatorExpr::Const(1))))
                }
            }
        }
    }

    pub(in crate::mutator_jit) fn try_extract_nullable_read_call(
        &mut self,
        expr: &LuaAstExpr,
    ) -> Result<Option<(MutatorExpr, i64, bool)>, JitMutatorError> {
        if let LuaAstExpr::Index(base, idx_ast) = expr {
            if self.is_buf_expr(base) {
                let idx = self.lower_expr(idx_ast)?;
                return Ok(Some((idx, 1, false)));
            }
            return Ok(None);
        }
        let LuaAstExpr::Call { .. } = expr else {
            return Ok(None);
        };
        let Ok((name, args)) = self.resolve_call(expr) else {
            return Ok(None);
        };
        match name.as_str() {
            "string.byte" | "buf:byte" if !args.is_empty() && args.len() <= 2 => {
                let rel_idx = match args.get(1) {
                    Some(idx_arg) => self.lower_expr(idx_arg)?,
                    None => MutatorExpr::Const(1),
                };
                if self.expr_is_proven_positive_1based(&rel_idx) {
                    if let Some(abs_idx) = self.resolve_slice_or_buf_index(&args[0], rel_idx, 1)? {
                        return Ok(Some((abs_idx, 1, false)));
                    }
                }
            }
            "luafl.u16_be" | "luafl.u16_le" | "luafl.u24_be" | "luafl.u24_le" | "luafl.u32_be"
            | "luafl.u32_le" | "luafl.u64_be" | "luafl.u64_le"
                if !args.is_empty() =>
            {
                let rel_off = match args.get(1) {
                    Some(o) => self.lower_expr(o)?,
                    None => MutatorExpr::Const(1),
                };
                let width = if name.starts_with("luafl.u16") {
                    2
                } else if name.starts_with("luafl.u24") {
                    3
                } else if name.starts_with("luafl.u64") {
                    8
                } else {
                    4
                };
                let is_be = name.ends_with("_be");
                if let Some(abs_off) = self.resolve_slice_or_buf_index(&args[0], rel_off, width)? {
                    return Ok(Some((abs_off, width, is_be)));
                }
            }
            _ => {}
        }
        Ok(None)
    }

    fn expr_is_bounded_nonneg(&self, expr: &MutatorExpr) -> bool {
        const MAX_SAFE_OFFSET_TERM: i64 = 1_000_000_000;
        match expr {
            MutatorExpr::Const(c) => (0..=MAX_SAFE_OFFSET_TERM).contains(c),
            MutatorExpr::Var(v) => self
                .var_static_bounds
                .get(v)
                .is_some_and(|&(lo, hi)| lo >= 0 && hi <= MAX_SAFE_OFFSET_TERM),
            MutatorExpr::BufLen
            | MutatorExpr::MaxSize
            | MutatorExpr::DynBytesLen { .. }
            | MutatorExpr::GetByte0(_)
            | MutatorExpr::GetByte1(_)
            | MutatorExpr::DynBytesGetByte1 { .. }
            | MutatorExpr::ReadU16Be1(_)
            | MutatorExpr::ReadU16Le1(_)
            | MutatorExpr::ReadU32Be1(_)
            | MutatorExpr::ReadU32Le1(_) => true,
            _ => false,
        }
    }

    fn expr_is_proven_positive_1based(&self, expr: &MutatorExpr) -> bool {
        const MAX_SAFE_POS_ADD: i64 = 1_000_000_000;
        match expr {
            MutatorExpr::Const(c) => *c >= 1,
            MutatorExpr::Var(v) => self.var_static_bounds.get(v).is_some_and(|&(lo, _)| lo >= 1),
            MutatorExpr::Add(a, b) => {
                (self.expr_is_bounded_nonneg(a)
                    && matches!(**b, MutatorExpr::Const(c) if (1..=MAX_SAFE_POS_ADD).contains(&c)))
                    || (self.expr_is_bounded_nonneg(b)
                        && matches!(**a, MutatorExpr::Const(c) if (1..=MAX_SAFE_POS_ADD).contains(&c)))
            }
            _ => false,
        }
    }
}
