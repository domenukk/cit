//! AST early-return and nested-guard folding passes for Tier-A helper function inlining.

use super::lua_parser::{LuaAstExpr, LuaAstStmt, LuaTok};

/// Fold early guard returns (`if cond then return X end` or `for/while ... return X ... end`
/// followed by trailing statements) so helper functions lower cleanly without early-return bailouts.
#[must_use]
pub(super) fn fold_early_guard_returns(stmts: &[LuaAstStmt]) -> Vec<LuaAstStmt> {
    let loop_norm = rewrite_loop_early_returns(stmts);
    fold_if_guard_returns(&loop_norm)
}

fn rewrite_loop_early_returns(stmts: &[LuaAstStmt]) -> Vec<LuaAstStmt> {
    let Some((LuaAstStmt::Return(Some(fallback_e)), prefix)) = stmts.split_last() else {
        return stmts.to_vec();
    };
    let has_loop_ret = prefix.iter().any(|s| match s {
        LuaAstStmt::ForRange { body, .. }
        | LuaAstStmt::While { body, .. }
        | LuaAstStmt::RepeatUntil { body, .. } => super::lua_builtins::stmt_list_has_return(body),
        _ => false,
    });
    if !has_loop_ret {
        return stmts.to_vec();
    }
    let ret_var = String::from("__helper_loop_ret");
    let mut out = Vec::with_capacity(stmts.len() + 1);
    out.push(LuaAstStmt::Local { names: vec![ret_var.clone()], inits: vec![fallback_e.clone()] });
    for s in prefix {
        out.push(replace_returns_in_loop_stmt(s, &ret_var));
    }
    out.push(LuaAstStmt::Return(Some(LuaAstExpr::Ident(ret_var))));
    out
}

fn replace_returns_in_loop_stmt(stmt: &LuaAstStmt, ret_var: &str) -> LuaAstStmt {
    match stmt {
        LuaAstStmt::ForRange { var, start, end, step, body } => LuaAstStmt::ForRange {
            var: var.clone(),
            start: start.clone(),
            end: end.clone(),
            step: step.clone(),
            body: replace_returns_with_assign_break(body, ret_var),
        },
        LuaAstStmt::While { cond, body } => LuaAstStmt::While {
            cond: cond.clone(),
            body: replace_returns_with_assign_break(body, ret_var),
        },
        other => other.clone(),
    }
}

fn replace_returns_with_assign_break(stmts: &[LuaAstStmt], ret_var: &str) -> Vec<LuaAstStmt> {
    let mut out = Vec::with_capacity(stmts.len() + 1);
    for s in stmts {
        match s {
            LuaAstStmt::Return(Some(e)) => {
                out.push(LuaAstStmt::Assign {
                    targets: vec![LuaAstExpr::Ident(ret_var.to_string())],
                    values: vec![e.clone()],
                });
                out.push(LuaAstStmt::Break);
            }
            LuaAstStmt::If { cond, then_body, else_body } => {
                out.push(LuaAstStmt::If {
                    cond: cond.clone(),
                    then_body: replace_returns_with_assign_break(then_body, ret_var),
                    else_body: replace_returns_with_assign_break(else_body, ret_var),
                });
            }
            other => out.push(other.clone()),
        }
    }
    out
}

fn fold_if_guard_returns(stmts: &[LuaAstStmt]) -> Vec<LuaAstStmt> {
    let mut next_id = 0u32;
    fold_if_guard_returns_inner(stmts, &mut next_id)
}

fn fold_if_guard_returns_inner(stmts: &[LuaAstStmt], next_id: &mut u32) -> Vec<LuaAstStmt> {
    let mut acc: Vec<LuaAstStmt> = Vec::new();
    for stmt in stmts.iter().rev() {
        match stmt {
            LuaAstStmt::If { cond, then_body, else_body } => {
                let folded_then = fold_if_guard_returns_inner(then_body, next_id);
                let folded_else = fold_if_guard_returns_inner(else_body, next_id);
                if folded_else.is_empty()
                    && !acc.is_empty()
                    && branch_ends_with_return(&folded_then)
                {
                    let moved_else = core::mem::take(&mut acc);
                    acc.push(LuaAstStmt::If {
                        cond: cond.clone(),
                        then_body: folded_then,
                        else_body: moved_else,
                    });
                } else if folded_else.is_empty()
                    && !acc.is_empty()
                    && nested_returns_are_at_tail(&folded_then)
                    && extract_tail_ident_return(&acc).is_some()
                {
                    let ret_ident = extract_tail_ident_return(&acc).unwrap_or_default();
                    *next_id += 1;
                    let flag_name = format!("__helper_done_{}", *next_id);
                    let rewritten_then =
                        replace_tail_returns_with_flag(&folded_then, &ret_ident, &flag_name);
                    let moved_else = core::mem::take(&mut acc);
                    acc.push(LuaAstStmt::Local {
                        names: vec![flag_name.clone()],
                        inits: vec![LuaAstExpr::Int(0)],
                    });
                    acc.push(LuaAstStmt::If {
                        cond: cond.clone(),
                        then_body: rewritten_then,
                        else_body: Vec::new(),
                    });
                    acc.push(LuaAstStmt::If {
                        cond: LuaAstExpr::Binary {
                            op: LuaTok::EqEq,
                            lhs: Box::new(LuaAstExpr::Ident(flag_name)),
                            rhs: Box::new(LuaAstExpr::Int(0)),
                        },
                        then_body: moved_else,
                        else_body: vec![LuaAstStmt::Return(Some(LuaAstExpr::Ident(ret_ident)))],
                    });
                } else {
                    acc.insert(
                        0,
                        LuaAstStmt::If {
                            cond: cond.clone(),
                            then_body: folded_then,
                            else_body: folded_else,
                        },
                    );
                }
            }
            other => {
                acc.insert(0, other.clone());
            }
        }
    }
    acc
}

fn nested_returns_are_at_tail(stmts: &[LuaAstStmt]) -> bool {
    let Some((last, prefix)) = stmts.split_last() else {
        return false;
    };
    if super::lua_builtins::stmt_list_has_return(prefix) {
        return false;
    }
    match last {
        LuaAstStmt::Return(Some(_)) => true,
        LuaAstStmt::If { then_body, else_body, .. } => {
            nested_returns_are_at_tail(then_body)
                && (else_body.is_empty() || nested_returns_are_at_tail(else_body))
        }
        _ => false,
    }
}

fn extract_tail_ident_return(stmts: &[LuaAstStmt]) -> Option<String> {
    match stmts.last()? {
        LuaAstStmt::Return(Some(LuaAstExpr::Ident(name))) => Some(name.clone()),
        LuaAstStmt::If { then_body, else_body, .. } => {
            extract_tail_ident_return(else_body).or_else(|| extract_tail_ident_return(then_body))
        }
        _ => None,
    }
}

fn replace_tail_returns_with_flag(
    stmts: &[LuaAstStmt],
    ret_ident: &str,
    flag_name: &str,
) -> Vec<LuaAstStmt> {
    let mut out = Vec::with_capacity(stmts.len() + 1);
    for s in stmts {
        match s {
            LuaAstStmt::Return(Some(ret_e)) => {
                if !matches!(ret_e, LuaAstExpr::Ident(id) if id == ret_ident) {
                    out.push(LuaAstStmt::Assign {
                        targets: vec![LuaAstExpr::Ident(ret_ident.to_string())],
                        values: vec![ret_e.clone()],
                    });
                }
                out.push(LuaAstStmt::Assign {
                    targets: vec![LuaAstExpr::Ident(flag_name.to_string())],
                    values: vec![LuaAstExpr::Int(1)],
                });
            }
            LuaAstStmt::If { cond, then_body, else_body } => {
                out.push(LuaAstStmt::If {
                    cond: cond.clone(),
                    then_body: replace_tail_returns_with_flag(then_body, ret_ident, flag_name),
                    else_body: replace_tail_returns_with_flag(else_body, ret_ident, flag_name),
                });
            }
            other => out.push(other.clone()),
        }
    }
    out
}

pub(super) fn branch_ends_with_return(stmts: &[LuaAstStmt]) -> bool {
    match stmts.last() {
        Some(LuaAstStmt::Return(_) | LuaAstStmt::ReturnMulti(_)) => true,
        Some(LuaAstStmt::If { then_body, else_body, .. }) => {
            !else_body.is_empty()
                && branch_ends_with_return(then_body)
                && branch_ends_with_return(else_body)
        }
        _ => false,
    }
}

impl super::lua_lower::LuaMutatorLowerer {
    pub(super) fn try_lower_find_span_dyn_splice(
        &mut self,
        parts: &[&LuaAstExpr],
        out: &mut Vec<super::MutatorStmt>,
    ) -> Result<bool, super::JitMutatorError> {
        use super::lua_lower::SymbolState;
        use super::{MutatorExpr, MutatorStmt};
        let Some((LuaAstExpr::Int(1), Some(prefix_end))) = self.extract_buf_sub_bounds(parts[0])
        else {
            return Ok(false);
        };
        let Some((suffix_start, last_end_opt)) =
            self.extract_buf_sub_bounds(parts[parts.len() - 1])
        else {
            return Ok(false);
        };
        if last_end_opt.is_some_and(|e| !self.is_buf_len_expr(e)) {
            return Ok(false);
        }
        let (
            LuaAstExpr::Binary { op: LuaTok::Minus, lhs: s_ast, rhs: one_a },
            LuaAstExpr::Binary { op: LuaTok::Plus, lhs: e_ast, rhs: one_b },
        ) = (prefix_end, suffix_start)
        else {
            return Ok(false);
        };
        if **one_a != LuaAstExpr::Int(1) || **one_b != LuaAstExpr::Int(1) {
            return Ok(false);
        }
        let (LuaAstExpr::Ident(s_name), LuaAstExpr::Ident(e_name)) = (&**s_ast, &**e_ast) else {
            return Ok(false);
        };
        let (
            Some(&SymbolState::Scalar {
                var: s_vid,
                kind: super::lua_lower::ScalarKind::NullablePosInt,
            }),
            Some(&SymbolState::Scalar {
                var: e_vid,
                kind: super::lua_lower::ScalarKind::NullablePosInt,
            }),
        ) = (self.symbol_state(s_name)?, self.symbol_state(e_name)?)
        else {
            return Ok(false);
        };
        if s_vid != e_vid && s_vid + 1 != e_vid {
            return Ok(false);
        }
        let mid_parts = &parts[1..parts.len() - 1];
        if mid_parts.iter().any(|p| !self.is_dyn_bytes_expr(p)) {
            return Ok(false);
        }
        let slot = self.alloc_dyn_bytes_slot();
        out.push(MutatorStmt::DynBytesClear { slot });
        for &piece in mid_parts {
            self.lower_dyn_bytes_append_piece(slot, piece, out)?;
        }
        let offset = MutatorExpr::Var(s_vid);
        let span =
            MutatorExpr::Sub(Box::new(MutatorExpr::Var(e_vid)), Box::new(MutatorExpr::Var(s_vid)));
        let delete_len = MutatorExpr::Add(Box::new(span), Box::new(MutatorExpr::Const(1)));
        self.may_resize = true;
        out.push(MutatorStmt::SpliceDynBytes { offset, delete_len, slot });
        Ok(true)
    }

    pub(super) fn try_extract_pattern_choices_list(
        &mut self,
        items: &[LuaAstExpr],
    ) -> Result<Option<Vec<super::lua_lower::PatternChoiceEntry>>, super::JitMutatorError> {
        use super::lua_lower::PatternChoiceEntry;
        let mut entries = Vec::with_capacity(items.len());
        for item in items {
            let LuaAstExpr::TableLit(pair) = item else {
                return Ok(None);
            };
            if pair.len() != 2 {
                return Ok(None);
            }
            let Some(pat_bytes) = self.extract_const_bytes(&pair[0])? else {
                return Ok(None);
            };
            let LuaAstExpr::TableLit(choice_exprs) = &pair[1] else {
                return Ok(None);
            };
            if choice_exprs.is_empty() {
                return Ok(None);
            }
            let mut choices = Vec::with_capacity(choice_exprs.len());
            for ce in choice_exprs {
                let Some(cb) = self.extract_const_bytes(ce)? else {
                    return Ok(None);
                };
                choices.push(cb);
            }
            let pat_const_idx = self.intern_const(pat_bytes);
            let choices_pool_idx = self.snippet_pools.len() as u32;
            self.snippet_pools.push(choices);
            entries.push(PatternChoiceEntry { pat_const_idx, choices_pool_idx });
        }
        Ok(Some(entries))
    }

    pub(super) fn try_lower_aliased_or_cond_table_local(
        &mut self,
        name: &str,
        init: &LuaAstExpr,
        out: &mut Vec<super::MutatorStmt>,
    ) -> Result<bool, super::JitMutatorError> {
        use super::lua_lower::SymbolState;
        use super::MutatorStmt;
        if let LuaAstExpr::Ident(src_name) = init {
            if let Some(
                state @ (SymbolState::DynIntList { .. }
                | SymbolState::CondIntList { .. }
                | SymbolState::ConstIntMap { .. }
                | SymbolState::ConstStrPool(_)
                | SymbolState::ConstPatternChoicesList(_)
                | SymbolState::ConstPatternChoicePair(_)),
            ) = self.symbol_state(src_name)?.cloned()
            {
                self.declare_symbol(name, state);
                return Ok(true);
            }
        }
        if let LuaAstExpr::Binary { op: LuaTok::KwOr, lhs, rhs } = init {
            if let (
                LuaAstExpr::Binary { op: LuaTok::KwAnd, lhs: cond_ast, rhs: then_ast },
                LuaAstExpr::Ident(else_name),
            ) = (&**lhs, &**rhs)
            {
                if let LuaAstExpr::Ident(then_name) = &**then_ast {
                    if let (
                        Some(SymbolState::DynIntList {
                            list_id: t_id,
                            tuple_arity: a1,
                            str_arena_slot: None,
                        }),
                        Some(SymbolState::DynIntList {
                            list_id: e_id,
                            tuple_arity: a2,
                            str_arena_slot: None,
                        }),
                    ) = (
                        self.symbol_state(then_name)?.cloned(),
                        self.symbol_state(else_name)?.cloned(),
                    ) {
                        if a1 == a2 || a1 == 0 || a2 == 0 {
                            let cond_expr = self.lower_cond_expr(cond_ast)?;
                            let cond_var = self.alloc_anon_var();
                            out.push(MutatorStmt::AssignVar { var: cond_var, expr: cond_expr });
                            let st = SymbolState::CondIntList {
                                cond_var,
                                then_list_id: t_id,
                                else_list_id: e_id,
                                tuple_arity: a1.max(a2),
                            };
                            self.declare_symbol(name, st);
                            return Ok(true);
                        }
                    }
                }
            }
        }
        Ok(false)
    }

    pub(super) fn flush_const_acc(
        &mut self,
        slot: u32,
        acc: &mut Vec<u8>,
        out: &mut Vec<super::MutatorStmt>,
    ) {
        if !acc.is_empty() {
            let const_idx = self.intern_const(core::mem::take(acc));
            out.push(super::MutatorStmt::DynBytesAppendConst { slot, const_idx });
        }
    }

    pub(super) fn lower_tostring_append(
        &mut self,
        dst_slot: u32,
        arg: &super::lua_parser::LuaAstExpr,
        out: &mut Vec<super::MutatorStmt>,
    ) -> Result<(), super::JitMutatorError> {
        use super::MutatorStmt;
        if self.is_dyn_bytes_expr(arg) {
            return self.lower_dyn_bytes_append_piece(dst_slot, arg, out);
        }
        match self.infer_scalar_kind(arg)? {
            super::lua_lower::ScalarKind::AlwaysNil => {
                let const_idx = self.intern_const(b"nil".to_vec());
                out.push(MutatorStmt::DynBytesAppendConst { slot: dst_slot, const_idx });
                return Ok(());
            }
            super::lua_lower::ScalarKind::Bool => {
                let cond = self.lower_cond_expr(arg)?;
                self.flush_pending_stmts(out);
                let (t_idx, f_idx) =
                    (self.intern_const(b"true".to_vec()), self.intern_const(b"false".to_vec()));
                out.push(MutatorStmt::If {
                    cond,
                    then_body: vec![MutatorStmt::DynBytesAppendConst {
                        slot: dst_slot,
                        const_idx: t_idx,
                    }],
                    else_body: vec![MutatorStmt::DynBytesAppendConst {
                        slot: dst_slot,
                        const_idx: f_idx,
                    }],
                });
                return Ok(());
            }
            super::lua_lower::ScalarKind::Ambiguous => {
                return Err(super::JitMutatorError::UnsupportedConstruct(String::from(
                    "tostring on mixed boolean/nullable/integer expression requires general tier",
                )));
            }
            super::lua_lower::ScalarKind::Int | super::lua_lower::ScalarKind::NullablePosInt => {}
        }
        let value = self.lower_expr(arg)?;
        out.push(MutatorStmt::DynBytesAppendIntDec { slot: dst_slot, value });
        Ok(())
    }

    pub(super) fn lower_dyn_bytes_pack_int_append(
        &mut self,
        dst_slot: u32,
        cname: &str,
        arg: &super::lua_parser::LuaAstExpr,
        out: &mut Vec<super::MutatorStmt>,
    ) -> Result<(), super::JitMutatorError> {
        use super::{MutatorExpr, MutatorStmt};
        let val = self.lower_expr(arg)?;
        let v_var = self.alloc_anon_var();
        out.push(MutatorStmt::AssignVar { var: v_var, expr: val });
        let is_be = cname.ends_with("_be");
        let width = if cname.contains("u16") {
            2usize
        } else if cname.contains("u24") {
            3usize
        } else if cname.contains("u64") {
            8usize
        } else {
            4usize
        };
        for b_idx in 0..width {
            let shift = if is_be { (width - 1 - b_idx) * 8 } else { b_idx * 8 };
            let byte_e = if shift == 0 {
                MutatorExpr::Var(v_var)
            } else {
                MutatorExpr::Ushr(
                    Box::new(MutatorExpr::Var(v_var)),
                    Box::new(MutatorExpr::Const(shift as i64)),
                )
            };
            out.push(MutatorStmt::DynBytesAppendByte { slot: dst_slot, value: byte_e });
        }
        Ok(())
    }

    pub(super) fn lower_table_concat_append(
        &mut self,
        dst_slot: u32,
        cargs: &[LuaAstExpr],
        out: &mut Vec<super::MutatorStmt>,
    ) -> Result<(), super::JitMutatorError> {
        use super::lua_lower::SymbolState;
        use super::{JitMutatorError, MutatorStmt};
        let sep_opt = cargs.get(1);
        let const_sep = match sep_opt {
            Some(s) => self.extract_const_bytes(s)?,
            None => Some(Vec::new()),
        };
        if let LuaAstExpr::TableLit(items) = &cargs[0] {
            let mut lit_acc = Vec::new();
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    if let Some(ref sb) = const_sep {
                        lit_acc.extend_from_slice(sb);
                    } else if let Some(sep) = sep_opt {
                        self.flush_const_acc(dst_slot, &mut lit_acc, out);
                        self.lower_dyn_bytes_append_piece(dst_slot, sep, out)?;
                    }
                }
                if let Some(ib) = self.extract_const_bytes(item)? {
                    lit_acc.extend_from_slice(&ib);
                } else {
                    self.flush_const_acc(dst_slot, &mut lit_acc, out);
                    self.lower_dyn_bytes_append_piece(dst_slot, item, out)?;
                }
            }
            self.flush_const_acc(dst_slot, &mut lit_acc, out);
            return Ok(());
        }
        if let LuaAstExpr::Ident(tname) = &cargs[0] {
            match self.symbol_state(tname)?.cloned() {
                Some(SymbolState::DynStrTuple { base_slot, len }) => {
                    for i in 0..len {
                        if i > 0 {
                            if let Some(sep) = sep_opt {
                                self.lower_dyn_bytes_append_piece(dst_slot, sep, out)?;
                            }
                        }
                        out.push(MutatorStmt::DynBytesAppendDyn {
                            dst_slot,
                            src_slot: base_slot + i,
                        });
                    }
                    return Ok(());
                }
                Some(SymbolState::ConstStrPool(pool_idx)) => {
                    if let Some(pool) = self.snippet_pools.get(pool_idx as usize).cloned() {
                        let mut joined = pool.join(const_sep.unwrap_or_default().as_slice());
                        self.flush_const_acc(dst_slot, &mut joined, out);
                        return Ok(());
                    }
                }
                Some(SymbolState::DynBytes { slot }) => {
                    out.push(MutatorStmt::DynBytesAppendDyn { dst_slot, src_slot: slot });
                    return Ok(());
                }
                _ => {}
            }
        }
        Err(JitMutatorError::UnsupportedConstruct(String::from(
            "unsupported table.concat argument",
        )))
    }
}

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(super) fn store_find_capture(
    host: &mut super::HostBufferContext<'_>,
    ctx_buf: &[u8],
    haystack_is_dyn: bool,
    haystack_slot: usize,
    cap_slot: usize,
    cap1: Option<(usize, usize)>,
) {
    let Some((cs, ce)) = cap1 else {
        if let Some(dst) = host.dyn_bytes.get_mut(cap_slot) {
            dst.clear();
        }
        return;
    };
    if haystack_is_dyn {
        if haystack_slot == cap_slot {
            if let Some(dst) = host.dyn_bytes.get_mut(cap_slot) {
                let e = ce.min(dst.len());
                let s = cs.min(e);
                if s > 0 && e > s {
                    dst.copy_within(s..e, 0);
                }
                dst.truncate(e - s);
            }
        } else if let Some((dst, src)) =
            super::host_helpers::get_dst_and_src_dyn(host.dyn_bytes, cap_slot, haystack_slot)
        {
            dst.clear();
            if let Some(slice) = src.get(cs..ce) {
                dst.extend_from_slice(slice);
            }
        }
    } else if let Some(dst) = host.dyn_bytes.get_mut(cap_slot) {
        dst.clear();
        if let Some(slice) = ctx_buf.get(cs..ce) {
            dst.extend_from_slice(slice);
        }
    }
}
