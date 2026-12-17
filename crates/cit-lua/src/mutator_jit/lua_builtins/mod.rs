//! Lua 5.4 slice bound resolution, constant lookup builders, and pure scalar intrinsics
//! (`boajit::jit::mutator_jit::lua_builtins`).

mod find_calls;
pub(super) mod scalar_calls;

pub(super) use scalar_calls::{
    const_int_map_seq_len, dedup_const_int_pairs, expr_has_observable_effect,
    expr_within_node_limit, is_const_int_map_hit_proven, stmts_assign_local_name,
    MAX_TIER_A_EXPR_NODES,
};

use super::lua_lower::{ConstScalarVal, LuaMutatorLowerer, ScalarKind, SymbolState};
use super::lua_parser::{LuaAstExpr, LuaAstStmt, LuaTok};
use super::{JitMutatorError, MutatorExpr, MutatorStmt};

/// Hard byte ceiling on compile-time constant string folding in Tier-A (`64 KiB`).
pub(crate) const MAX_TIER_A_CONST_STR_BYTES: usize = 65_536;

pub(super) fn flatten_concat<'a>(expr: &'a LuaAstExpr, out: &mut Vec<&'a LuaAstExpr>) {
    if let LuaAstExpr::Binary { op: LuaTok::Concat, lhs, rhs } = expr {
        flatten_concat(lhs, out);
        flatten_concat(rhs, out);
    } else {
        out.push(expr);
    }
}

pub(super) fn resolve_const_bytes_slice(bytes: &[u8], start: i64, end: i64) -> Vec<u8> {
    let len = bytes.len() as i64;
    let s = if start < 0 { (len + start + 1).max(1) } else { start.max(1) };
    let e = if end < 0 { (len + end + 1).max(0) } else { end.min(len) };
    if s > e || s > len || e < 1 {
        Vec::new()
    } else {
        bytes[(s - 1) as usize..e as usize].to_vec()
    }
}

impl LuaMutatorLowerer {
    pub(super) fn resolve_lua_slice_bounds(
        &mut self,
        start: MutatorExpr,
        end: MutatorExpr,
    ) -> Result<(MutatorExpr, MutatorExpr), JitMutatorError> {
        self.resolve_lua_slice_bounds_for_len(MutatorExpr::BufLen, start, end)
    }

    pub(super) fn resolve_lua_slice_bounds_for_len(
        &mut self,
        len_expr: MutatorExpr,
        start: MutatorExpr,
        end: MutatorExpr,
    ) -> Result<(MutatorExpr, MutatorExpr), JitMutatorError> {
        let len_once = self.materialize_expr_once(len_expr)?;
        let eff_s = self.resolve_lua_slice_start(&len_once, start)?;
        let eff_e = self.resolve_lua_slice_end(&len_once, end)?;
        Ok((eff_s, eff_e))
    }

    fn resolve_lua_slice_start(
        &mut self,
        len_expr: &MutatorExpr,
        start: MutatorExpr,
    ) -> Result<MutatorExpr, JitMutatorError> {
        match start {
            MutatorExpr::Const(c) if c >= 1 => Ok(MutatorExpr::Const(c)),
            MutatorExpr::Const(0) => Ok(MutatorExpr::Const(1)),
            MutatorExpr::Const(c) => {
                let raw_pos = MutatorExpr::Add(
                    Box::new(len_expr.clone()),
                    Box::new(MutatorExpr::Const(c.saturating_add(1))),
                );
                let pos = self.materialize_expr_once(raw_pos)?;
                Ok(MutatorExpr::Select {
                    cond: Box::new(MutatorExpr::CmpLt(
                        Box::new(pos.clone()),
                        Box::new(MutatorExpr::Const(1)),
                    )),
                    then_val: Box::new(MutatorExpr::Const(1)),
                    else_val: Box::new(pos),
                })
            }
            other => {
                let once = self.materialize_expr_once(other)?;
                let raw_pos = MutatorExpr::Select {
                    cond: Box::new(MutatorExpr::CmpLt(
                        Box::new(once.clone()),
                        Box::new(MutatorExpr::Const(0)),
                    )),
                    then_val: Box::new(MutatorExpr::Add(
                        Box::new(len_expr.clone()),
                        Box::new(MutatorExpr::Add(
                            Box::new(once.clone()),
                            Box::new(MutatorExpr::Const(1)),
                        )),
                    )),
                    else_val: Box::new(once),
                };
                let pos = self.materialize_expr_once(raw_pos)?;
                Ok(MutatorExpr::Select {
                    cond: Box::new(MutatorExpr::CmpLt(
                        Box::new(pos.clone()),
                        Box::new(MutatorExpr::Const(1)),
                    )),
                    then_val: Box::new(MutatorExpr::Const(1)),
                    else_val: Box::new(pos),
                })
            }
        }
    }

    fn resolve_lua_slice_end(
        &mut self,
        len_expr: &MutatorExpr,
        end: MutatorExpr,
    ) -> Result<MutatorExpr, JitMutatorError> {
        match end {
            e if e == *len_expr || matches!(e, MutatorExpr::Const(-1)) => Ok(len_expr.clone()),
            MutatorExpr::Const(c) if c >= 0 => Ok(MutatorExpr::Select {
                cond: Box::new(MutatorExpr::CmpLt(
                    Box::new(MutatorExpr::Const(c)),
                    Box::new(len_expr.clone()),
                )),
                then_val: Box::new(MutatorExpr::Const(c)),
                else_val: Box::new(len_expr.clone()),
            }),
            MutatorExpr::Const(c) => {
                let raw_pos = MutatorExpr::Add(
                    Box::new(len_expr.clone()),
                    Box::new(MutatorExpr::Const(c.saturating_add(1))),
                );
                let pos = self.materialize_expr_once(raw_pos)?;
                Ok(MutatorExpr::Select {
                    cond: Box::new(MutatorExpr::CmpLt(
                        Box::new(pos.clone()),
                        Box::new(MutatorExpr::Const(0)),
                    )),
                    then_val: Box::new(MutatorExpr::Const(0)),
                    else_val: Box::new(pos),
                })
            }
            other => {
                let once = self.materialize_expr_once(other)?;
                let raw_pos = MutatorExpr::Select {
                    cond: Box::new(MutatorExpr::CmpLt(
                        Box::new(once.clone()),
                        Box::new(MutatorExpr::Const(0)),
                    )),
                    then_val: Box::new(MutatorExpr::Add(
                        Box::new(len_expr.clone()),
                        Box::new(MutatorExpr::Add(
                            Box::new(once.clone()),
                            Box::new(MutatorExpr::Const(1)),
                        )),
                    )),
                    else_val: Box::new(once),
                };
                let pos = self.materialize_expr_once(raw_pos)?;
                let raw_hi = MutatorExpr::Select {
                    cond: Box::new(MutatorExpr::CmpLt(
                        Box::new(pos.clone()),
                        Box::new(len_expr.clone()),
                    )),
                    then_val: Box::new(pos),
                    else_val: Box::new(len_expr.clone()),
                };
                let clamped_hi = self.materialize_expr_once(raw_hi)?;
                Ok(MutatorExpr::Select {
                    cond: Box::new(MutatorExpr::CmpLt(
                        Box::new(clamped_hi.clone()),
                        Box::new(MutatorExpr::Const(0)),
                    )),
                    then_val: Box::new(MutatorExpr::Const(0)),
                    else_val: Box::new(clamped_hi),
                })
            }
        }
    }

    pub(super) fn build_slice_len_expr(
        &mut self,
        eff_start: MutatorExpr,
        eff_end: MutatorExpr,
    ) -> Result<MutatorExpr, JitMutatorError> {
        let s = self.materialize_expr_once(eff_start)?;
        let e = self.materialize_expr_once(eff_end)?;
        let raw_len = MutatorExpr::Add(
            Box::new(MutatorExpr::Sub(Box::new(e.clone()), Box::new(s.clone()))),
            Box::new(MutatorExpr::Const(1)),
        );
        Ok(MutatorExpr::Select {
            cond: Box::new(MutatorExpr::CmpGt(Box::new(s), Box::new(e))),
            then_val: Box::new(MutatorExpr::Const(0)),
            else_val: Box::new(raw_len),
        })
    }

    pub(super) fn build_slice_bytes_cmp_expr(
        &mut self,
        eff_start: MutatorExpr,
        eff_end: MutatorExpr,
        bytes: &[u8],
        is_eq: bool,
    ) -> Result<MutatorExpr, JitMutatorError> {
        self.build_indexed_slice_bytes_cmp_expr(eff_start, eff_end, bytes, is_eq, None)
    }

    pub(super) fn build_indexed_slice_bytes_cmp_expr(
        &mut self,
        eff_start: MutatorExpr,
        eff_end: MutatorExpr,
        bytes: &[u8],
        is_eq: bool,
        dyn_slot: Option<u32>,
    ) -> Result<MutatorExpr, JitMutatorError> {
        if bytes.is_empty() {
            return Ok(if is_eq {
                MutatorExpr::CmpGt(Box::new(eff_start), Box::new(eff_end))
            } else {
                MutatorExpr::CmpLe(Box::new(eff_start), Box::new(eff_end))
            });
        }
        let s = self.materialize_expr_once(eff_start)?;
        let slice_span = MutatorExpr::Add(
            Box::new(MutatorExpr::Sub(Box::new(eff_end), Box::new(s.clone()))),
            Box::new(MutatorExpr::Const(1)),
        );
        let expected_len = Box::new(MutatorExpr::Const(bytes.len() as i64));
        let mut acc = if is_eq {
            MutatorExpr::CmpEq(Box::new(slice_span), expected_len)
        } else {
            MutatorExpr::CmpNe(Box::new(slice_span), expected_len)
        };
        for (k, &b) in bytes.iter().enumerate() {
            let idx = if k == 0 {
                s.clone()
            } else {
                MutatorExpr::Add(Box::new(s.clone()), Box::new(MutatorExpr::Const(k as i64)))
            };
            let get_b = Box::new(match dyn_slot {
                Some(slot) => MutatorExpr::DynBytesGetByte1 { slot, index: Box::new(idx) },
                None => MutatorExpr::GetByte1(Box::new(idx)),
            });
            let lit_b = Box::new(MutatorExpr::Const(i64::from(b)));
            acc = if is_eq {
                MutatorExpr::BitAnd(Box::new(acc), Box::new(MutatorExpr::CmpEq(get_b, lit_b)))
            } else {
                MutatorExpr::BitOr(Box::new(acc), Box::new(MutatorExpr::CmpNe(get_b, lit_b)))
            };
        }
        Ok(acc)
    }
}

pub(super) const MAX_SUBST_AST_NODES: usize = 128;

fn count_ast_nodes_within(expr: &LuaAstExpr, rem: &mut usize) -> bool {
    if *rem == 0 {
        return false;
    }
    *rem -= 1;
    match expr {
        LuaAstExpr::Unary { expr: inner, .. } | LuaAstExpr::Field(inner, _) => {
            count_ast_nodes_within(inner, rem)
        }
        LuaAstExpr::Binary { lhs, rhs, .. } | LuaAstExpr::Index(lhs, rhs) => {
            count_ast_nodes_within(lhs, rem) && count_ast_nodes_within(rhs, rem)
        }
        LuaAstExpr::Call { callee, args, .. } => {
            count_ast_nodes_within(callee, rem)
                && args.iter().all(|a| count_ast_nodes_within(a, rem))
        }
        _ => true,
    }
}

pub(super) fn substitute_ast_params_bounded(
    expr: &LuaAstExpr,
    params: &[String],
    args: &[LuaAstExpr],
    rem: &mut usize,
) -> Option<LuaAstExpr> {
    if *rem == 0 {
        return None;
    }
    *rem -= 1;
    match expr {
        LuaAstExpr::Ident(name) => {
            if let Some(pos) = params.iter().position(|p| p == name) {
                let arg = args.get(pos).cloned().unwrap_or(LuaAstExpr::Int(0));
                count_ast_nodes_within(&arg, rem).then_some(arg)
            } else {
                Some(expr.clone())
            }
        }
        LuaAstExpr::Unary { op, expr: inner } => Some(LuaAstExpr::Unary {
            op: op.clone(),
            expr: Box::new(substitute_ast_params_bounded(inner, params, args, rem)?),
        }),
        LuaAstExpr::Binary { op, lhs, rhs } => Some(LuaAstExpr::Binary {
            op: op.clone(),
            lhs: Box::new(substitute_ast_params_bounded(lhs, params, args, rem)?),
            rhs: Box::new(substitute_ast_params_bounded(rhs, params, args, rem)?),
        }),
        LuaAstExpr::Index(base, idx) => Some(LuaAstExpr::Index(
            Box::new(substitute_ast_params_bounded(base, params, args, rem)?),
            Box::new(substitute_ast_params_bounded(idx, params, args, rem)?),
        )),
        LuaAstExpr::Field(base, field) => Some(LuaAstExpr::Field(
            Box::new(substitute_ast_params_bounded(base, params, args, rem)?),
            field.clone(),
        )),
        LuaAstExpr::Call { callee, method, args: cargs } => {
            let new_callee = Box::new(substitute_ast_params_bounded(callee, params, args, rem)?);
            let mut new_args = Vec::with_capacity(cargs.len());
            for a in cargs {
                new_args.push(substitute_ast_params_bounded(a, params, args, rem)?);
            }
            Some(LuaAstExpr::Call { callee: new_callee, method: method.clone(), args: new_args })
        }
        _ => Some(expr.clone()),
    }
}

pub(super) fn build_const_int_lookup_expr(
    pairs: &[(i64, i64)],
    default_val: i64,
    idx: MutatorExpr,
) -> MutatorExpr {
    build_const_int_lookup_with_default_expr(pairs, idx, MutatorExpr::Const(default_val))
}

pub(super) fn build_const_int_lookup_with_default_expr(
    pairs: &[(i64, i64)],
    idx: MutatorExpr,
    default_expr: MutatorExpr,
) -> MutatorExpr {
    if let MutatorExpr::Const(k) = idx {
        if let Some(&(_, v)) = pairs.iter().rev().find(|&&(pk, _)| pk == k) {
            return MutatorExpr::Const(v);
        }
        return default_expr;
    }
    MutatorExpr::ConstIntLookup {
        idx: Box::new(idx),
        pairs: pairs.to_vec(),
        default_val: Box::new(default_expr),
    }
}

pub(super) fn stmt_list_has_return(stmts: &[LuaAstStmt]) -> bool {
    stmts.iter().any(|s| match s {
        LuaAstStmt::Return(_) | LuaAstStmt::ReturnMulti(_) => true,
        LuaAstStmt::DoBlock(b)
        | LuaAstStmt::While { body: b, .. }
        | LuaAstStmt::RepeatUntil { body: b, .. }
        | LuaAstStmt::ForRange { body: b, .. }
        | LuaAstStmt::ForIn { body: b, .. } => stmt_list_has_return(b),
        LuaAstStmt::If { then_body, else_body, .. } => {
            stmt_list_has_return(then_body) || stmt_list_has_return(else_body)
        }
        _ => false,
    })
}

pub(super) fn stmts_contain_str_find(stmts: &[LuaAstStmt]) -> bool {
    stmts.iter().any(|s| match s {
        LuaAstStmt::FuncDecl { body, .. } | LuaAstStmt::DoBlock(body) => {
            stmts_contain_str_find(body)
        }
        LuaAstStmt::Local { inits, .. } => inits.iter().any(expr_contains_str_find),
        LuaAstStmt::Assign { targets, values } => {
            targets.iter().any(expr_contains_str_find) || values.iter().any(expr_contains_str_find)
        }
        LuaAstStmt::If { cond, then_body, else_body } => {
            expr_contains_str_find(cond)
                || stmts_contain_str_find(then_body)
                || stmts_contain_str_find(else_body)
        }
        LuaAstStmt::While { cond, body } | LuaAstStmt::RepeatUntil { body, cond } => {
            expr_contains_str_find(cond) || stmts_contain_str_find(body)
        }
        LuaAstStmt::ForRange { start, end, step, body, .. } => {
            expr_contains_str_find(start)
                || expr_contains_str_find(end)
                || step.as_ref().is_some_and(expr_contains_str_find)
                || stmts_contain_str_find(body)
        }
        LuaAstStmt::ForIn { iter, body, .. } => {
            expr_contains_str_find(iter) || stmts_contain_str_find(body)
        }
        LuaAstStmt::Return(Some(e)) | LuaAstStmt::CallStmt(e) => expr_contains_str_find(e),
        LuaAstStmt::ReturnMulti(es) => es.iter().any(expr_contains_str_find),
        LuaAstStmt::Break
        | LuaAstStmt::Goto(_)
        | LuaAstStmt::Label(_)
        | LuaAstStmt::Line(_)
        | LuaAstStmt::Return(None) => false,
    })
}

fn expr_contains_str_find(expr: &LuaAstExpr) -> bool {
    match expr {
        LuaAstExpr::Call { callee, method, args } => {
            let is_find = method.as_deref() == Some("find")
                || matches!(
                    &**callee,
                    LuaAstExpr::Field(obj, f)
                        if matches!(&**obj, LuaAstExpr::Ident(id) if id == "string") && f == "find"
                );
            is_find || expr_contains_str_find(callee) || args.iter().any(expr_contains_str_find)
        }
        LuaAstExpr::Unary { expr: e, .. } | LuaAstExpr::Field(e, _) => expr_contains_str_find(e),
        LuaAstExpr::Binary { lhs, rhs, .. } | LuaAstExpr::Index(lhs, rhs) => {
            expr_contains_str_find(lhs) || expr_contains_str_find(rhs)
        }
        LuaAstExpr::TableLit(items) => items.iter().any(expr_contains_str_find),
        LuaAstExpr::TableMap(pairs) => pairs.iter().any(|(k_opt, v)| {
            k_opt.as_ref().is_some_and(expr_contains_str_find) || expr_contains_str_find(v)
        }),
        _ => false,
    }
}

impl LuaMutatorLowerer {
    pub(super) fn try_extract_multi_byte_call(
        &mut self,
        expr: &LuaAstExpr,
        num_lhs: usize,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<Option<Vec<MutatorExpr>>, JitMutatorError> {
        if !matches!(expr, LuaAstExpr::Call { .. }) {
            return Ok(None);
        }
        let (cname, cargs) = self.resolve_call(expr)?;
        if cname != "string.byte" && cname != "buf:byte" {
            return Ok(None);
        }
        if cargs.len() < 3 {
            return Err(JitMutatorError::UnsupportedConstruct(String::from(
                "multi-variable unpack from string.byte(s, i) without end bound j requires nil semantics",
            )));
        }
        if !Self::is_static_span_len(&cargs[1], &cargs[2], num_lhs) {
            return Err(JitMutatorError::UnsupportedConstruct(String::from(
                "string.byte(s, i, j) span does not match LHS variable count",
            )));
        }
        let start_rel = self.lower_expr(&cargs[1])?;
        let base_var = self.alloc_anon_var();
        out.push(MutatorStmt::AssignVar { var: base_var, expr: start_rel });
        let dyn_slot = match &cargs[0] {
            LuaAstExpr::Ident(sname) => match self.symbol_state(sname)?.cloned() {
                Some(SymbolState::DynBytes { slot }) => Some(slot),
                _ => None,
            },
            _ => None,
        };
        let mut exprs = Vec::with_capacity(num_lhs);
        for k in 0..num_lhs {
            let rel_k = if k == 0 {
                MutatorExpr::Var(base_var)
            } else {
                MutatorExpr::Add(
                    Box::new(MutatorExpr::Var(base_var)),
                    Box::new(MutatorExpr::Const(k as i64)),
                )
            };
            if let Some(slot) = dyn_slot {
                exprs.push(MutatorExpr::DynBytesGetByte1 { slot, index: Box::new(rel_k) });
            } else if let Some(abs_k) = self.resolve_slice_or_buf_index(&cargs[0], rel_k, 1)? {
                exprs.push(MutatorExpr::GetByte1(Box::new(abs_k)));
            } else {
                return Ok(None);
            }
        }
        Ok(Some(exprs))
    }

    pub(super) fn expr_mentions_ident(expr: &LuaAstExpr, target: &str) -> bool {
        match expr {
            LuaAstExpr::Ident(n) => n == target,
            LuaAstExpr::Unary { expr: e, .. } | LuaAstExpr::Field(e, _) => {
                Self::expr_mentions_ident(e, target)
            }
            LuaAstExpr::Binary { lhs, rhs, .. } | LuaAstExpr::Index(lhs, rhs) => {
                Self::expr_mentions_ident(lhs, target) || Self::expr_mentions_ident(rhs, target)
            }
            LuaAstExpr::Call { callee, args, .. } => {
                Self::expr_mentions_ident(callee, target)
                    || args.iter().any(|a| Self::expr_mentions_ident(a, target))
            }
            LuaAstExpr::TableLit(items) => {
                items.iter().any(|i| Self::expr_mentions_ident(i, target))
            }
            LuaAstExpr::TableMap(pairs) => pairs.iter().any(|(k_opt, v)| {
                k_opt.as_ref().is_some_and(|k| Self::expr_mentions_ident(k, target))
                    || Self::expr_mentions_ident(v, target)
            }),
            _ => false,
        }
    }

    fn is_static_span_len(i_ast: &LuaAstExpr, j_ast: &LuaAstExpr, num_lhs: usize) -> bool {
        if let (LuaAstExpr::Int(i_val), LuaAstExpr::Int(j_val)) = (i_ast, j_ast) {
            return *i_val >= 1
                && *j_val >= *i_val
                && j_val
                    .checked_sub(*i_val)
                    .and_then(|d| d.checked_add(1))
                    .is_some_and(|len| len as usize == num_lhs);
        }
        if let LuaAstExpr::Binary { op: LuaTok::Plus, lhs, rhs } = j_ast {
            if let LuaAstExpr::Int(delta) = **rhs {
                return &**lhs == i_ast
                    && delta >= 0
                    && delta.checked_add(1).is_some_and(|len| len as usize == num_lhs);
            }
        }
        false
    }

    pub(super) fn resolve_slice_or_buf_index(
        &mut self,
        target: &LuaAstExpr,
        rel_idx: MutatorExpr,
        width: i64,
    ) -> Result<Option<MutatorExpr>, JitMutatorError> {
        if self.is_buf_expr(target) {
            return Ok(Some(rel_idx));
        }
        if let LuaAstExpr::Ident(name) = target {
            if let Some((start_e, end_e)) = self.use_slice_var(name)? {
                return Ok(Some(MutatorExpr::SliceBoundIndex1 {
                    start: Box::new(start_e),
                    end: Box::new(end_e),
                    rel_offset: Box::new(rel_idx),
                    width,
                }));
            }
        }
        Ok(None)
    }

    pub(super) fn try_lower_dyn_bytes_cmp(
        &mut self,
        expr: &LuaAstExpr,
        bytes: &[u8],
        is_eq: bool,
    ) -> Result<Option<MutatorExpr>, JitMutatorError> {
        if let LuaAstExpr::Ident(name) = expr {
            if let Some(SymbolState::DynBytes { slot }) = self.symbol_state(name)?.cloned() {
                let const_idx = self.intern_const(bytes.to_vec());
                let eq_call = MutatorExpr::DynBytesGetByte1 {
                    slot: slot | 0x8000_0000,
                    index: Box::new(MutatorExpr::Const(i64::from(const_idx))),
                };
                return Ok(Some(if is_eq {
                    eq_call
                } else {
                    MutatorExpr::CmpEq(Box::new(eq_call), Box::new(MutatorExpr::Const(0)))
                }));
            }
        }
        if let LuaAstExpr::Call { .. } = expr {
            if let Ok((cname, cargs)) = self.resolve_call(expr) {
                if (cname == "string.sub" || cname == "buf:sub") && cargs.len() >= 2 {
                    if let LuaAstExpr::Ident(name) = &cargs[0] {
                        if let Some(SymbolState::DynBytes { slot }) =
                            self.symbol_state(name)?.cloned()
                        {
                            let len_e = MutatorExpr::DynBytesLen { slot };
                            let s_raw = self.lower_expr(&cargs[1])?;
                            let e_raw = match cargs.get(2) {
                                Some(ea) => self.lower_expr(ea)?,
                                None => MutatorExpr::Const(-1),
                            };
                            let (eff_s, eff_e) =
                                self.resolve_lua_slice_bounds_for_len(len_e, s_raw, e_raw)?;
                            return self
                                .build_indexed_slice_bytes_cmp_expr(
                                    eff_s,
                                    eff_e,
                                    bytes,
                                    is_eq,
                                    Some(slot),
                                )
                                .map(Some);
                        }
                    }
                }
            }
        }
        Ok(None)
    }

    pub(super) fn try_lower_dyn_bytes_int_read(
        &mut self,
        target: &LuaAstExpr,
        rel_off: MutatorExpr,
        width: usize,
        is_be: bool,
    ) -> Result<Option<MutatorExpr>, JitMutatorError> {
        let LuaAstExpr::Ident(name) = target else {
            return Ok(None);
        };
        let Some(SymbolState::DynBytes { slot }) = self.symbol_state(name)?.cloned() else {
            return Ok(None);
        };
        let base_off = if width > 1
            && !matches!(rel_off, MutatorExpr::Const(_) | MutatorExpr::Var(_))
        {
            let off_var = self.alloc_anon_var();
            self.pending_cond_stmts.push(MutatorStmt::AssignVar { var: off_var, expr: rel_off });
            MutatorExpr::Var(off_var)
        } else {
            rel_off
        };
        let mut acc = MutatorExpr::Const(0);
        for k in 0..width {
            let idx = if k == 0 {
                base_off.clone()
            } else {
                MutatorExpr::Add(Box::new(base_off.clone()), Box::new(MutatorExpr::Const(k as i64)))
            };
            let byte_e = MutatorExpr::DynBytesGetByte1 { slot, index: Box::new(idx) };
            let shift = if is_be { (width - 1 - k) * 8 } else { k * 8 };
            let shifted = if shift == 0 {
                byte_e
            } else {
                MutatorExpr::Shl(Box::new(byte_e), Box::new(MutatorExpr::Const(shift as i64)))
            };
            acc =
                if k == 0 { shifted } else { MutatorExpr::BitOr(Box::new(acc), Box::new(shifted)) };
        }
        Ok(Some(acc))
    }

    pub(super) fn extract_const_bytes(
        &self,
        expr: &LuaAstExpr,
    ) -> Result<Option<Vec<u8>>, JitMutatorError> {
        match expr {
            LuaAstExpr::Str(b) => {
                if b.len() > MAX_TIER_A_CONST_STR_BYTES {
                    return Err(JitMutatorError::UnsupportedConstruct(String::from(
                        "constant string literal exceeds Tier-A 64 KiB cap",
                    )));
                }
                Ok(Some(b.clone()))
            }
            LuaAstExpr::Ident(name) => Ok(match self.symbol_state(name)? {
                Some(SymbolState::ConstString { bytes, .. }) => Some(bytes.clone()),
                _ => None,
            }),
            LuaAstExpr::Field(obj, field) => {
                if let LuaAstExpr::Ident(name) = &**obj {
                    if let Some(SymbolState::ConstStrMap(map)) = self.symbol_state(name)? {
                        if let Some(ConstScalarVal::Bytes(b)) = map.get(field.as_bytes()) {
                            return Ok(Some(b.clone()));
                        }
                    }
                }
                Ok(None)
            }
            LuaAstExpr::Index(base, idx_ast) => {
                if let LuaAstExpr::Ident(name) = &**base {
                    match self.symbol_state(name)? {
                        Some(SymbolState::ConstPatternChoicePair(entry))
                            if matches!(**idx_ast, LuaAstExpr::Int(1)) =>
                        {
                            return Ok(self.constants.get(entry.pat_const_idx as usize).cloned());
                        }
                        Some(SymbolState::ConstStrMap(map)) => {
                            if let Some(kb) = self.extract_const_bytes(idx_ast)? {
                                if let Some(ConstScalarVal::Bytes(b)) = map.get(&kb) {
                                    return Ok(Some(b.clone()));
                                }
                            }
                        }
                        _ => {}
                    }
                }
                Ok(None)
            }
            LuaAstExpr::Binary { op: LuaTok::Concat, .. } => {
                let mut parts = Vec::new();
                flatten_concat(expr, &mut parts);
                let mut out = Vec::new();
                for p in parts {
                    let Some(b) = self.extract_const_bytes(p)? else {
                        return Ok(None);
                    };
                    if out.len().saturating_add(b.len()) > MAX_TIER_A_CONST_STR_BYTES {
                        return Err(JitMutatorError::UnsupportedConstruct(String::from(
                            "compile-time '..' folding exceeds Tier-A 64 KiB cap",
                        )));
                    }
                    out.extend_from_slice(&b);
                }
                Ok(Some(out))
            }
            LuaAstExpr::Call { .. } => self.extract_const_bytes_call(expr),
            _ => Ok(None),
        }
    }

    fn extract_const_bytes_call(
        &self,
        expr: &LuaAstExpr,
    ) -> Result<Option<Vec<u8>>, JitMutatorError> {
        let Ok((cname, cargs)) = self.resolve_call(expr) else {
            return Ok(None);
        };
        match cname.as_str() {
            "string.sub" | "buf:sub" if cargs.len() >= 2 => {
                let Some(base) = self.extract_const_bytes(&cargs[0])? else {
                    return Ok(None);
                };
                let LuaAstExpr::Int(s) = cargs[1] else {
                    return Ok(None);
                };
                let e = match cargs.get(2) {
                    Some(LuaAstExpr::Int(ev)) => *ev,
                    None => -1,
                    _ => return Ok(None),
                };
                Ok(Some(resolve_const_bytes_slice(&base, s, e)))
            }
            "string.rep" | "buf:rep" if cargs.len() >= 2 && cargs.len() <= 3 => {
                let Some(base) = self.extract_const_bytes(&cargs[0])? else {
                    return Ok(None);
                };
                let LuaAstExpr::Int(n) = cargs[1] else {
                    return Ok(None);
                };
                let sep = match cargs.get(2) {
                    Some(sep_e) => {
                        let Some(sb) = self.extract_const_bytes(sep_e)? else {
                            return Ok(None);
                        };
                        sb
                    }
                    None => Vec::new(),
                };
                if n <= 0 || (base.is_empty() && sep.is_empty()) {
                    return Ok(Some(Vec::new()));
                }
                let total_opt = usize::try_from(n).ok().and_then(|cnt| {
                    let base_total = base.len().checked_mul(cnt)?;
                    let sep_total = sep.len().checked_mul(cnt.saturating_sub(1))?;
                    base_total.checked_add(sep_total)
                });
                let Some(total_len) = total_opt.filter(|&t| t <= MAX_TIER_A_CONST_STR_BYTES) else {
                    return Err(JitMutatorError::UnsupportedConstruct(String::from(
                        "compile-time string.rep exceeds Tier-A 64 KiB cap",
                    )));
                };
                let mut out = Vec::with_capacity(total_len);
                for i in 0..n {
                    if i > 0 {
                        out.extend_from_slice(&sep);
                    }
                    out.extend_from_slice(&base);
                }
                Ok(Some(out))
            }
            "string.reverse" | "buf:reverse" if cargs.len() == 1 => {
                let Some(mut base) = self.extract_const_bytes(&cargs[0])? else {
                    return Ok(None);
                };
                base.reverse();
                Ok(Some(base))
            }
            "string.upper" | "buf:upper" if cargs.len() == 1 => {
                let Some(base) = self.extract_const_bytes(&cargs[0])? else {
                    return Ok(None);
                };
                Ok(Some(base.into_iter().map(|b| b.to_ascii_uppercase()).collect()))
            }
            "string.lower" | "buf:lower" if cargs.len() == 1 => {
                let Some(base) = self.extract_const_bytes(&cargs[0])? else {
                    return Ok(None);
                };
                Ok(Some(base.into_iter().map(|b| b.to_ascii_lowercase()).collect()))
            }
            "type" if cargs.len() == 1 => self.resolve_static_lua_type(&cargs[0]),
            "string.format" | "buf:format" if !cargs.is_empty() => {
                self.try_format_const_lua_bytes(&cargs)
            }
            "math.type" if cargs.len() == 1 => Ok(Some(b"integer".to_vec())),
            "tostring" if cargs.len() == 1 => match &cargs[0] {
                LuaAstExpr::Nil => Ok(Some(b"nil".to_vec())),
                LuaAstExpr::Bool(b) => {
                    Ok(Some(if *b { b"true".to_vec() } else { b"false".to_vec() }))
                }
                LuaAstExpr::Int(i) => Ok(Some(i.to_string().into_bytes())),
                other => self.extract_const_bytes(other),
            },
            "assert" if !cargs.is_empty() => self.extract_const_bytes(&cargs[0]),
            _ => Ok(None),
        }
    }

    pub(super) fn lower_assert_expr(
        &mut self,
        args: &[LuaAstExpr],
        cond_only: bool,
    ) -> Result<MutatorExpr, JitMutatorError> {
        let msg_bytes = match args.get(1) {
            Some(a) => self.extract_const_bytes(a)?,
            None => None,
        };
        let msg = msg_bytes
            .map(|b| String::from_utf8_lossy(&b).into_owned())
            .unwrap_or_else(|| String::from("assertion failed!"));
        let error_idx = self.intern_error(msg);
        if cond_only {
            let cond = self.lower_cond_expr(&args[0])?;
            return Ok(MutatorExpr::Assert {
                cond: Box::new(cond),
                val: Box::new(MutatorExpr::Const(1)),
                error_idx,
            });
        }
        if matches!(args[0], LuaAstExpr::Nil | LuaAstExpr::Bool(false)) {
            return Ok(MutatorExpr::Assert {
                cond: Box::new(MutatorExpr::Const(0)),
                val: Box::new(MutatorExpr::Const(0)),
                error_idx,
            });
        }
        if let Some((offset, width, is_be)) = self.try_extract_nullable_read_call(&args[0])? {
            let idx_v = self.alloc_anon_var();
            self.pending_cond_stmts.push(MutatorStmt::AssignVar { var: idx_v, expr: offset });
            let cond =
                MutatorExpr::IsInBounds1 { offset: Box::new(MutatorExpr::Var(idx_v)), width };
            let val = Self::build_in_place_int_read_expr(MutatorExpr::Var(idx_v), width, is_be);
            return Ok(MutatorExpr::Assert { cond: Box::new(cond), val: Box::new(val), error_idx });
        }
        let kind = self.infer_scalar_kind(&args[0])?;
        match kind {
            ScalarKind::Int => {
                let val = self.lower_expr(&args[0])?;
                Ok(MutatorExpr::Assert {
                    cond: Box::new(MutatorExpr::Const(1)),
                    val: Box::new(val),
                    error_idx,
                })
            }
            ScalarKind::Bool | ScalarKind::NullablePosInt => {
                let raw = self.lower_expr(&args[0])?;
                let once = self.materialize_expr_once(raw)?;
                Ok(MutatorExpr::Assert {
                    cond: Box::new(once.clone()),
                    val: Box::new(once),
                    error_idx,
                })
            }
            ScalarKind::AlwaysNil => Ok(MutatorExpr::Assert {
                cond: Box::new(MutatorExpr::Const(0)),
                val: Box::new(MutatorExpr::Const(0)),
                error_idx,
            }),
            ScalarKind::Ambiguous => {
                let cond = self.lower_cond_expr(&args[0])?;
                let val = self.lower_expr(&args[0])?;
                Ok(MutatorExpr::Assert { cond: Box::new(cond), val: Box::new(val), error_idx })
            }
        }
    }

    fn resolve_static_lua_type(
        &self,
        arg: &LuaAstExpr,
    ) -> Result<Option<Vec<u8>>, JitMutatorError> {
        let ty: &[u8] = match arg {
            LuaAstExpr::Nil => b"nil",
            LuaAstExpr::Bool(_) => b"boolean",
            LuaAstExpr::Int(_) => b"number",
            LuaAstExpr::Str(_) => b"string",
            LuaAstExpr::TableLit(_) | LuaAstExpr::TableMap(_) => b"table",
            LuaAstExpr::Ident(name) => {
                if self.buf_aliases.contains(name) {
                    b"string"
                } else if self.is_max_size_name(name) {
                    b"number"
                } else {
                    match self.symbol_state(name)? {
                        Some(SymbolState::Scalar { kind: ScalarKind::Int, .. }) => b"number",
                        Some(SymbolState::Scalar { kind: ScalarKind::Bool, .. }) => b"boolean",
                        Some(SymbolState::Scalar { kind: ScalarKind::AlwaysNil, .. }) => b"nil",
                        Some(SymbolState::Scalar { .. }) => return Ok(None),
                        Some(
                            SymbolState::SingleByte { .. }
                            | SymbolState::Slice(_)
                            | SymbolState::ConstString { .. }
                            | SymbolState::DynBytes { .. },
                        ) => b"string",
                        Some(
                            SymbolState::ConstIntMap { .. }
                            | SymbolState::ConstStrMap(_)
                            | SymbolState::ConstStrPool(_)
                            | SymbolState::DynStrTuple { .. }
                            | SymbolState::DynIntList { .. }
                            | SymbolState::CondIntList { .. }
                            | SymbolState::IntTuple(_)
                            | SymbolState::ConstPatternChoicesList(_)
                            | SymbolState::ConstPatternChoicePair(_),
                        ) => b"table",
                        None => return Ok(None),
                        Some(SymbolState::Divergent(r)) => {
                            return Err(JitMutatorError::UnsupportedConstruct(r.clone()));
                        }
                    }
                }
            }
            LuaAstExpr::Unary { op: LuaTok::KwNot, .. }
            | LuaAstExpr::Binary {
                op:
                    LuaTok::EqEq
                    | LuaTok::TildeEq
                    | LuaTok::Lt
                    | LuaTok::LtEq
                    | LuaTok::Gt
                    | LuaTok::GtEq,
                ..
            } => b"boolean",
            e if self.extract_const_bytes(e)?.is_some() => b"string",
            _ => b"number",
        };
        Ok(Some(ty.to_vec()))
    }

    pub(super) fn is_buf_len_expr(&self, expr: &LuaAstExpr) -> bool {
        match expr {
            LuaAstExpr::Int(-1) => true,
            LuaAstExpr::Unary { op: LuaTok::Hash, expr: inner } => self.is_buf_expr(inner),
            LuaAstExpr::Ident(name) => self
                .scope
                .get(name)
                .and_then(|id| self.symbols.get(id.0))
                .and_then(|sym| sym.buf_len_at_mut)
                .is_some_and(|m| m == self.buf_mutation_count),
            _ => false,
        }
    }

    pub(super) fn lower_table_lit_local(
        &mut self,
        name: &str,
        items: &[LuaAstExpr],
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        if items.is_empty() {
            let list_id = self.alloc_int_list_id();
            out.push(MutatorStmt::IntListClear { list_id });
            self.declare_symbol(
                name,
                SymbolState::DynIntList { list_id, tuple_arity: 0, str_arena_slot: None },
            );
            return Ok(());
        }
        if items.iter().all(|e| matches!(e, LuaAstExpr::Int(_))) {
            if self.mutated_int_table_names.contains(name) {
                let list_id = self.alloc_int_list_id();
                out.push(MutatorStmt::IntListClear { list_id });
                for e in items {
                    if let LuaAstExpr::Int(v) = e {
                        out.push(MutatorStmt::IntListPush {
                            list_id,
                            value: MutatorExpr::Const(*v),
                        });
                    }
                }
                self.declare_symbol(
                    name,
                    SymbolState::DynIntList { list_id, tuple_arity: 1, str_arena_slot: None },
                );
                return Ok(());
            }
            let kvs: Vec<(i64, i64)> = items
                .iter()
                .enumerate()
                .filter_map(|(i, e)| match e {
                    LuaAstExpr::Int(v) => Some(((i + 1) as i64, *v)),
                    _ => None,
                })
                .collect();
            let default_val = kvs.last().map_or(0, |&(_, v)| v);
            self.declare_symbol(name, SymbolState::ConstIntMap { pairs: kvs, default_val });
            return Ok(());
        }
        if items.iter().all(|e| matches!(self.extract_const_bytes(e), Ok(Some(_)))) {
            let mut strs = Vec::with_capacity(items.len());
            for e in items {
                if let Some(b) = self.extract_const_bytes(e)? {
                    strs.push(b);
                }
            }
            let pool_idx = self.snippet_pools.len() as u32;
            self.snippet_pools.push(strs);
            self.declare_symbol(name, SymbolState::ConstStrPool(pool_idx));
            return Ok(());
        }
        if let Some(entries) = self.try_extract_pattern_choices_list(items)? {
            self.declare_symbol(name, SymbolState::ConstPatternChoicesList(entries));
            return Ok(());
        }
        if items.iter().all(|e| self.is_dyn_bytes_expr(e)) {
            let len = items.len() as u32;
            let base_slot = self.next_dyn_bytes;
            self.next_dyn_bytes = self.next_dyn_bytes.saturating_add(len);
            for (i, item) in items.iter().enumerate() {
                self.lower_dyn_bytes_into(base_slot + i as u32, item, out)?;
            }
            self.declare_symbol(name, SymbolState::DynStrTuple { base_slot, len });
            return Ok(());
        }
        Err(JitMutatorError::UnsupportedConstruct(String::from(
            "unsupported table literal in Lua mutator",
        )))
    }

    pub(super) fn try_lower_dyn_bytes_index_append(
        &mut self,
        dst_slot: u32,
        base: &LuaAstExpr,
        idx_ast: &LuaAstExpr,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<bool, JitMutatorError> {
        let LuaAstExpr::Ident(tname) = base else {
            return Ok(false);
        };
        match self.symbol_state(tname)?.cloned() {
            Some(SymbolState::ConstStrPool(pool_idx)) => {
                let index_1based = self.lower_expr(idx_ast)?;
                out.push(MutatorStmt::DynBytesAppendPoolItem {
                    slot: dst_slot,
                    pool_idx,
                    index_1based,
                });
                Ok(true)
            }
            Some(SymbolState::DynStrTuple { base_slot, len }) => {
                let index_1based = self.lower_expr(idx_ast)?;
                out.push(MutatorStmt::DynBytesAppendTupleItem {
                    dst_slot,
                    base_slot,
                    len,
                    index_1based,
                });
                Ok(true)
            }
            Some(SymbolState::DynIntList { list_id, str_arena_slot: Some(arena_slot), .. }) => {
                let index_1based = self.lower_expr(idx_ast)?;
                let packed_var = self.alloc_anon_var();
                out.push(MutatorStmt::AssignVar {
                    var: packed_var,
                    expr: MutatorExpr::IntListGet1 { list_id, index: Box::new(index_1based) },
                });
                let start = MutatorExpr::Ushr(
                    Box::new(MutatorExpr::Var(packed_var)),
                    Box::new(MutatorExpr::Const(32)),
                );
                let end = MutatorExpr::BitAnd(
                    Box::new(MutatorExpr::Var(packed_var)),
                    Box::new(MutatorExpr::Const(0xffff_ffff)),
                );
                out.push(MutatorStmt::DynBytesAppendDynSub1 {
                    dst_slot,
                    src_slot: arena_slot,
                    start,
                    end,
                });
                Ok(true)
            }
            _ => Ok(false),
        }
    }
}
