//! Control-flow, generic `for`, loop dataflow, and local function inlining for
//! [`super::lua_lower::LuaMutatorLowerer`].

use std::collections::HashSet;

use super::lua_builtins::{
    build_const_int_lookup_expr, dedup_const_int_pairs, stmt_list_has_return,
};
use super::lua_lower::{
    LocalFuncDef, LuaMutatorLowerer, PatternChoiceEntry, SliceVarBinding, SymbolEntry, SymbolState,
};
use super::lua_parser::{LuaAstExpr, LuaAstStmt};
use super::{JitMutatorError, MutatorExpr, MutatorStmt};

enum InlinedArgBinding {
    BufAlias,
    Slice(MutatorExpr, MutatorExpr),
    DynBytes(u32),
    Scalar(MutatorExpr),
}

impl LuaMutatorLowerer {
    pub(super) fn try_inline_local_func_call(
        &mut self,
        lhs_names: &[String],
        init_expr: &LuaAstExpr,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<bool, JitMutatorError> {
        if lhs_names.len() == 1 && self.is_dyn_bytes_func_call(init_expr) {
            return Ok(false);
        }
        let Some(lowered_rets) =
            self.eval_inlined_local_func_rets(init_expr, Some(lhs_names.len()), false, out)?
        else {
            return Ok(false);
        };
        for (name, expr) in lhs_names.iter().zip(lowered_rets) {
            let vid = self.bind_fresh_local_var(name);
            out.push(MutatorStmt::AssignVar { var: vid, expr });
        }
        Ok(true)
    }

    pub(super) fn try_inline_local_func_stmt(
        &mut self,
        call_expr: &LuaAstExpr,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<bool, JitMutatorError> {
        let Some(lowered_rets) = self.eval_inlined_local_func_rets(call_expr, None, false, out)?
        else {
            return Ok(false);
        };
        for expr in lowered_rets {
            let vid = self.alloc_anon_var();
            out.push(MutatorStmt::AssignVar { var: vid, expr });
        }
        Ok(true)
    }

    pub(super) fn eval_inlined_local_func_rets(
        &mut self,
        call_expr: &LuaAstExpr,
        expected_ret_count: Option<usize>,
        buf_return_mode: bool,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<Option<Vec<MutatorExpr>>, JitMutatorError> {
        let LuaAstExpr::Call { callee, method: None, args } = call_expr else {
            return Ok(None);
        };
        let LuaAstExpr::Ident(fname) = &**callee else {
            return Ok(None);
        };
        let Some(LocalFuncDef { params, body, decl_scope }) = self.get_local_func(fname).cloned()
        else {
            return Ok(None);
        };
        if self.inlining_funcs.contains(fname)
            || body.is_empty()
            || self.inlined_calls >= super::lua_lower::MAX_INLINED_CALLS
        {
            return Err(JitMutatorError::UnsupportedConstruct(format!(
                "recursive, empty, or overly deep local function '{fname}'"
            )));
        }
        self.inlined_calls += 1;
        let folded = super::lua_intrinsics::fold_early_guard_returns(&body);
        let has_tail_ret = super::lua_intrinsics::branch_ends_with_return(&folded);
        if !has_tail_ret && expected_ret_count.is_some() {
            return Err(JitMutatorError::UnsupportedConstruct(format!(
                "local helper function '{fname}' must end with return"
            )));
        }
        if stmt_list_has_return(&folded[..folded.len().saturating_sub(1)]) {
            return Err(JitMutatorError::UnsupportedConstruct(format!(
                "early return inside local helper function '{fname}'"
            )));
        }

        let mut arg_bindings = Vec::with_capacity(params.len());
        for i in 0..params.len() {
            arg_bindings.push(self.eval_inlined_arg_binding(args.get(i), out)?);
        }

        self.inlining_funcs.insert(fname.clone());
        let caller_scope = self.snapshot_scope();
        let caller_buf_aliases = self.buf_aliases.clone();
        let prev_continue = self.continue_label.take();
        self.restore_scope(decl_scope);
        self.apply_inlined_arg_bindings(&params, arg_bindings, out)?;

        let mut lowered_rets = Vec::new();
        let tail_res = if buf_return_mode {
            self.lower_buf_return_func_tail(&folded, fname, out)
        } else if !has_tail_ret {
            for s in &folded {
                self.lower_stmt(s, out)?;
            }
            Ok(())
        } else {
            let ret_count = expected_ret_count.unwrap_or(1);
            let mut ret_vars = Vec::with_capacity(ret_count);
            for _ in 0..ret_count {
                let rv = self.alloc_anon_var();
                ret_vars.push(rv);
                lowered_rets.push(MutatorExpr::Var(rv));
            }
            self.lower_scalar_return_func_tail(&folded, fname, &ret_vars, out)
        };

        self.continue_label = prev_continue;
        self.buf_aliases = caller_buf_aliases;
        self.restore_scope(caller_scope);
        self.inlining_funcs.remove(fname);
        tail_res?;
        Ok(Some(lowered_rets))
    }

    fn eval_inlined_arg_binding(
        &mut self,
        arg_opt: Option<&LuaAstExpr>,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<InlinedArgBinding, JitMutatorError> {
        let Some(arg) = arg_opt else {
            return Ok(InlinedArgBinding::Scalar(MutatorExpr::Const(0)));
        };
        if self.is_buf_expr(arg) {
            Ok(InlinedArgBinding::BufAlias)
        } else if let Some((s, e)) = self.try_extract_buf_range(arg)? {
            Ok(InlinedArgBinding::Slice(s, e))
        } else if self.is_dyn_bytes_expr(arg) {
            let slot = self.alloc_dyn_bytes_slot();
            self.lower_dyn_bytes_into(slot, arg, out)?;
            Ok(InlinedArgBinding::DynBytes(slot))
        } else {
            Ok(InlinedArgBinding::Scalar(self.lower_expr(arg)?))
        }
    }

    fn apply_inlined_arg_bindings(
        &mut self,
        params: &[String],
        arg_bindings: Vec<InlinedArgBinding>,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        for (p, binding) in params.iter().zip(arg_bindings) {
            match binding {
                InlinedArgBinding::BufAlias => {
                    self.buf_aliases.insert(p.clone());
                }
                InlinedArgBinding::Slice(s, e) => {
                    self.buf_aliases.remove(p);
                    self.declare_local_slice_var(p, s, e, out)?;
                }
                InlinedArgBinding::DynBytes(slot) => {
                    self.buf_aliases.remove(p);
                    self.declare_symbol(p, SymbolState::DynBytes { slot });
                }
                InlinedArgBinding::Scalar(val) => {
                    self.buf_aliases.remove(p);
                    let vid = self.bind_fresh_local_var(p);
                    out.push(MutatorStmt::AssignVar { var: vid, expr: val });
                }
            }
        }
        Ok(())
    }

    pub(super) fn lower_repeat_until(
        &mut self,
        body: &[LuaAstStmt],
        cond: &LuaAstExpr,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        let (inner_body, cont_lbl) = super::lua_lower::extract_loop_continue_label(body);
        if cont_lbl.is_some() && inner_body.iter().any(|s| matches!(s, LuaAstStmt::Local { .. })) {
            return Err(JitMutatorError::UnsupportedConstruct(String::from(
                "repeat-until with goto continue and body locals requires general tier",
            )));
        }
        let snap = self.snapshot_scope();
        let pre_loop_next_var = self.next_var;
        let pre_mutations = self.buf_mutation_count;
        let pre_symbols = self.symbols.clone();
        let prev_watermark = self.loop_outer_symbol_watermark;
        self.loop_outer_symbol_watermark = prev_watermark.max(pre_symbols.len());
        let prev_continue = self.continue_label.take();
        self.continue_label = cont_lbl.map(str::to_string);
        let mut saved_used = core::mem::take(&mut self.used_slice_start_vars);
        let mut b = Vec::new();
        for s in inner_body {
            if let Err(err) = self.lower_stmt(s, &mut b) {
                self.pending_cond_stmts.clear();
                self.continue_label = prev_continue;
                self.loop_outer_symbol_watermark = prev_watermark;
                self.restore_scope(snap);
                return Err(err);
            }
        }
        self.continue_label = prev_continue;
        self.flush_pending_stmts(&mut b);
        self.lazy_expr_depth += 1;
        let c_res = self.lower_cond_expr(cond);
        self.lazy_expr_depth -= 1;
        let c = match c_res {
            Ok(expr) => expr,
            Err(err) => {
                self.pending_cond_stmts.clear();
                self.loop_outer_symbol_watermark = prev_watermark;
                self.restore_scope(snap);
                return Err(err);
            }
        };
        if !self.pending_cond_stmts.is_empty() {
            self.pending_cond_stmts.clear();
            self.loop_outer_symbol_watermark = prev_watermark;
            self.restore_scope(snap);
            return Err(JitMutatorError::UnsupportedConstruct(String::from(
                "dynamic string.sub haystack in repeat-until condition requires general tier",
            )));
        }
        self.loop_outer_symbol_watermark = prev_watermark;
        self.restore_scope(snap);
        self.finish_loop_dataflow(&pre_symbols, pre_mutations, pre_loop_next_var, &mut saved_used)?;
        self.used_slice_start_vars = saved_used;
        out.push(MutatorStmt::RepeatUntil { body: b, cond: c });
        Ok(())
    }

    pub(super) fn lower_for_in(
        &mut self,
        vars: &[String],
        iter: &LuaAstExpr,
        body: &[LuaAstStmt],
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        let (cname, cargs) = self.resolve_call(iter)?;
        if (cname != "ipairs" && cname != "pairs")
            || cargs.len() != 1
            || vars.is_empty()
            || vars.len() > 2
        {
            return Err(JitMutatorError::UnsupportedConstruct(format!(
                "unsupported generic for iterator '{cname}' in Lua mutator"
            )));
        }

        if let LuaAstExpr::Ident(tname) = &cargs[0] {
            match self.symbol_state(tname)?.cloned() {
                Some(SymbolState::ConstStrPool(pool_idx)) => {
                    return self.lower_for_in_str_pool(vars, pool_idx, body, out);
                }
                Some(SymbolState::ConstPatternChoicesList(entries)) => {
                    return self.lower_for_in_pattern_choices(vars, &entries, body, out);
                }
                _ => {}
            }
        }
        if let LuaAstExpr::TableLit(items) = &cargs[0] {
            if !items.is_empty() && items.iter().all(|e| matches!(e, LuaAstExpr::Str(_))) {
                let strs: Vec<Vec<u8>> = items
                    .iter()
                    .filter_map(|e| match e {
                        LuaAstExpr::Str(s) => Some(s.clone()),
                        _ => None,
                    })
                    .collect();
                let pool_idx = self.snippet_pools.len() as u32;
                self.snippet_pools.push(strs);
                return self.lower_for_in_str_pool(vars, pool_idx, body, out);
            }
        }

        let iter_pairs = dedup_const_int_pairs(self.extract_for_in_pairs(&cname, &cargs[0])?);
        if iter_pairs.is_empty() {
            return Ok(());
        }
        let key_lookup: Vec<(i64, i64)> =
            iter_pairs.iter().enumerate().map(|(i, &(k, _))| ((i + 1) as i64, k)).collect();
        let val_lookup: Vec<(i64, i64)> =
            iter_pairs.iter().enumerate().map(|(i, &(_, v))| ((i + 1) as i64, v)).collect();

        let idx_vid = self.alloc_anon_var();
        let snap = self.snapshot_scope();
        let k_vid = self.bind_fresh_local_var(&vars[0]);
        let v_vid = vars.get(1).map(|vn| self.bind_fresh_local_var(vn));
        let inner_body = self.lower_loop_body(body)?;
        self.restore_scope(snap);

        let mut full_body = Vec::with_capacity(inner_body.len() + 2);
        let k_expr = if cname == "ipairs" {
            MutatorExpr::Var(idx_vid)
        } else {
            build_const_int_lookup_expr(&key_lookup, 0, MutatorExpr::Var(idx_vid))
        };
        full_body.push(MutatorStmt::AssignVar { var: k_vid, expr: k_expr });
        if let Some(vv) = v_vid {
            let v_expr = build_const_int_lookup_expr(&val_lookup, 0, MutatorExpr::Var(idx_vid));
            full_body.push(MutatorStmt::AssignVar { var: vv, expr: v_expr });
        }
        full_body.extend(inner_body);

        out.push(MutatorStmt::ForRange {
            var: idx_vid,
            start: MutatorExpr::Const(1),
            end: MutatorExpr::Const(iter_pairs.len() as i64),
            step: MutatorExpr::Const(1),
            body: full_body,
        });
        Ok(())
    }

    fn extract_for_in_pairs(
        &self,
        cname: &str,
        arg: &LuaAstExpr,
    ) -> Result<Vec<(i64, i64)>, JitMutatorError> {
        let pairs: Vec<(i64, i64)> = match arg {
            LuaAstExpr::Ident(tname) => match self.symbol_state(tname)?.cloned() {
                Some(SymbolState::ConstIntMap { pairs, .. }) => pairs,
                _ => {
                    return Err(JitMutatorError::UnsupportedConstruct(format!(
                        "generic for over non-ConstIntMap variable '{tname}'"
                    )));
                }
            },
            LuaAstExpr::TableLit(items) => {
                let mut p = Vec::with_capacity(items.len());
                for (i, e) in items.iter().enumerate() {
                    let LuaAstExpr::Int(v) = e else {
                        return Err(JitMutatorError::UnsupportedConstruct(String::from(
                            "generic for over non-integer table literal",
                        )));
                    };
                    p.push(((i + 1) as i64, *v));
                }
                p
            }
            LuaAstExpr::TableMap(items) => {
                let mut p = Vec::with_capacity(items.len());
                let mut seq_idx = 1i64;
                for (k_opt, v) in items {
                    let kv = match k_opt {
                        None => {
                            let cur = seq_idx;
                            seq_idx += 1;
                            cur
                        }
                        Some(LuaAstExpr::Int(k)) => *k,
                        Some(_) => {
                            return Err(JitMutatorError::UnsupportedConstruct(String::from(
                                "generic for over non-integer table map",
                            )))
                        }
                    };
                    let LuaAstExpr::Int(vv) = v else {
                        return Err(JitMutatorError::UnsupportedConstruct(String::from(
                            "generic for over non-integer table map",
                        )));
                    };
                    p.push((kv, *vv));
                }
                dedup_const_int_pairs(p)
            }
            _ => {
                return Err(JitMutatorError::UnsupportedConstruct(String::from(
                    "unsupported generic for table operand",
                )));
            }
        };
        if cname == "ipairs" {
            let mut seq = Vec::new();
            for idx in 1..=(pairs.len() as i64) {
                if let Some(&(_, v)) = pairs.iter().find(|&&(k, _)| k == idx) {
                    seq.push((idx, v));
                } else {
                    break;
                }
            }
            Ok(seq)
        } else {
            Ok(pairs)
        }
    }

    fn lower_for_in_str_pool(
        &mut self,
        vars: &[String],
        pool_idx: u32,
        body: &[LuaAstStmt],
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        let pool_len = self.snippet_pools.get(pool_idx as usize).map_or(0, Vec::len);
        if pool_len == 0 {
            return Ok(());
        }
        let idx_vid = self.alloc_anon_var();
        let snap = self.snapshot_scope();
        let k_vid = self.bind_fresh_local_var(&vars[0]);
        let v_slot = if let Some(v_name) = vars.get(1) {
            let slot = self.alloc_dyn_bytes_slot();
            self.declare_symbol(v_name, SymbolState::DynBytes { slot });
            Some(slot)
        } else {
            None
        };
        let inner_body = self.lower_loop_body(body)?;
        self.restore_scope(snap);

        let mut full_body = Vec::with_capacity(inner_body.len() + 3);
        full_body.push(MutatorStmt::AssignVar { var: k_vid, expr: MutatorExpr::Var(idx_vid) });
        if let Some(slot) = v_slot {
            full_body.push(MutatorStmt::DynBytesClear { slot });
            full_body.push(MutatorStmt::DynBytesAppendPoolItem {
                slot,
                pool_idx,
                index_1based: MutatorExpr::Var(idx_vid),
            });
        }
        full_body.extend(inner_body);

        out.push(MutatorStmt::ForRange {
            var: idx_vid,
            start: MutatorExpr::Const(1),
            end: MutatorExpr::Const(pool_len as i64),
            step: MutatorExpr::Const(1),
            body: full_body,
        });
        Ok(())
    }

    fn lower_for_in_pattern_choices(
        &mut self,
        vars: &[String],
        entries: &[PatternChoiceEntry],
        body: &[LuaAstStmt],
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        if entries.is_empty() {
            return Ok(());
        }
        let dummy_vid = self.alloc_anon_var();
        let snap = self.snapshot_scope();
        let pre_loop_next_var = self.next_var;
        let pre_branch = self.snapshot_branch_state();
        let pre_mutations = pre_branch.buf_mutation_count;
        let prev_watermark = self.loop_outer_symbol_watermark;
        self.loop_outer_symbol_watermark = prev_watermark.max(pre_branch.symbols.len());
        let prev_continue = self.continue_label.take();
        let mut saved_used = core::mem::take(&mut self.used_slice_start_vars);
        let mut max_mutations = pre_mutations;

        let mut unrolled_body = Vec::new();
        for (i, entry) in entries.iter().enumerate() {
            let iter_snap = self.snapshot_scope();
            self.restore_branch_state(&pre_branch);
            let k_vid = self.bind_fresh_local_var(&vars[0]);
            unrolled_body.push(MutatorStmt::AssignVar {
                var: k_vid,
                expr: MutatorExpr::Const((i + 1) as i64),
            });
            if let Some(v_name) = vars.get(1) {
                self.declare_symbol(v_name, SymbolState::ConstPatternChoicePair(entry.clone()));
            }
            for s in body {
                if let Err(err) = self.lower_stmt(s, &mut unrolled_body) {
                    self.continue_label = prev_continue;
                    self.loop_outer_symbol_watermark = prev_watermark;
                    self.restore_scope(snap);
                    return Err(err);
                }
            }
            max_mutations = max_mutations.max(self.buf_mutation_count);
            self.restore_scope(iter_snap);
        }

        self.continue_label = prev_continue;
        self.buf_mutation_count = max_mutations;
        self.loop_outer_symbol_watermark = prev_watermark;
        self.restore_scope(snap);
        self.finish_loop_dataflow(
            &pre_branch.symbols,
            pre_mutations,
            pre_loop_next_var,
            &mut saved_used,
        )?;
        self.used_slice_start_vars = saved_used;

        out.push(MutatorStmt::ForRange {
            var: dummy_vid,
            start: MutatorExpr::Const(1),
            end: MutatorExpr::Const(1),
            step: MutatorExpr::Const(1),
            body: unrolled_body,
        });
        Ok(())
    }

    pub(super) fn lower_loop_body(
        &mut self,
        body: &[LuaAstStmt],
    ) -> Result<Vec<MutatorStmt>, JitMutatorError> {
        let (inner_body, cont_lbl) = super::lua_lower::extract_loop_continue_label(body);
        let pre_loop_next_var = self.next_var;
        let pre_mutations = self.buf_mutation_count;
        let pre_symbols = self.symbols.clone();
        let prev_watermark = self.loop_outer_symbol_watermark;
        self.loop_outer_symbol_watermark = prev_watermark.max(pre_symbols.len());
        let prev_continue = self.continue_label.take();
        self.continue_label = cont_lbl.map(str::to_string);
        let mut saved_used = core::mem::take(&mut self.used_slice_start_vars);
        let mut b = Vec::new();
        for s in inner_body {
            if let Err(err) = self.lower_stmt(s, &mut b) {
                self.continue_label = prev_continue;
                self.loop_outer_symbol_watermark = prev_watermark;
                return Err(err);
            }
        }
        self.continue_label = prev_continue;
        self.loop_outer_symbol_watermark = prev_watermark;
        self.finish_loop_dataflow(&pre_symbols, pre_mutations, pre_loop_next_var, &mut saved_used)?;
        self.used_slice_start_vars = saved_used;
        Ok(b)
    }

    fn finish_loop_dataflow(
        &mut self,
        pre_symbols: &[SymbolEntry],
        pre_mutations: u32,
        pre_loop_next_var: u32,
        saved_used: &mut HashSet<u32>,
    ) -> Result<(), JitMutatorError> {
        let post_mutations = self.buf_mutation_count;
        for (idx, pre_sym) in pre_symbols.iter().enumerate() {
            let (compat, clear_buf_len, merged) = {
                let post_sym = &self.symbols[idx];
                let compat = Self::loop_symbol_state_compatible(&pre_sym.state, &post_sym.state)
                    && pre_sym.nullable_guard_var == post_sym.nullable_guard_var;
                let clear_buf_len = pre_sym.buf_len_at_mut != post_sym.buf_len_at_mut
                    || post_mutations > pre_mutations;
                let merged = Self::merge_branch_symbol_state(
                    &pre_sym.name,
                    &pre_sym.state,
                    pre_mutations,
                    &post_sym.state,
                    post_mutations,
                    post_mutations,
                );
                (compat, clear_buf_len, merged)
            };
            if !compat {
                return Err(JitMutatorError::UnsupportedConstruct(format!(
                    "outer variable '{}' changed static representation inside loop body",
                    pre_sym.name
                )));
            }
            if clear_buf_len {
                self.symbols[idx].buf_len_at_mut = None;
            }
            self.symbols[idx].state = merged;
        }
        if self.buf_mutation_count > pre_mutations
            && self.used_slice_start_vars.iter().any(|&sv| sv < pre_loop_next_var)
        {
            return Err(JitMutatorError::UnsupportedConstruct(String::from(
                "slice variable captured before loop used across buffer-mutating loop iterations",
            )));
        }
        saved_used.extend(self.used_slice_start_vars.drain());
        Ok(())
    }

    fn loop_symbol_state_compatible(pre: &SymbolState, post: &SymbolState) -> bool {
        match (pre, post) {
            (
                SymbolState::Scalar { var: v1, kind: k1 },
                SymbolState::Scalar { var: v2, kind: k2 },
            ) => v1 == v2 && k1 == k2,
            (SymbolState::SingleByte { var: v1 }, SymbolState::SingleByte { var: v2 }) => v1 == v2,
            (SymbolState::Slice(s1), SymbolState::Slice(s2)) => {
                s1.start_var == s2.start_var
                    && s1.end_var == s2.end_var
                    && s1.dyn_slot == s2.dyn_slot
            }
            (
                SymbolState::ConstString { bytes: b1, slot: s1 },
                SymbolState::ConstString { bytes: b2, slot: s2 },
            ) => b1 == b2 && s1 == s2,
            (SymbolState::DynBytes { slot: s1 }, SymbolState::DynBytes { slot: s2 }) => s1 == s2,
            (
                SymbolState::DynIntList { list_id: l1, tuple_arity: a1, str_arena_slot: s1 },
                SymbolState::DynIntList { list_id: l2, tuple_arity: a2, str_arena_slot: s2 },
            ) => {
                l1 == l2
                    && (a1 == a2 || *a1 == 0 || *a2 == 0)
                    && (s1 == s2 || (*a1 == 0 && s1.is_none()) || (*a2 == 0 && s2.is_none()))
            }
            (
                SymbolState::ConstIntMap { pairs: p1, default_val: d1 },
                SymbolState::ConstIntMap { pairs: p2, default_val: d2 },
            ) => p1 == p2 && d1 == d2,
            (SymbolState::ConstStrMap(m1), SymbolState::ConstStrMap(m2)) => m1 == m2,
            (SymbolState::ConstStrPool(p1), SymbolState::ConstStrPool(p2)) => p1 == p2,
            (
                SymbolState::DynStrTuple { base_slot: b1, len: l1 },
                SymbolState::DynStrTuple { base_slot: b2, len: l2 },
            ) => b1 == b2 && l1 == l2,
            (SymbolState::IntTuple(t1), SymbolState::IntTuple(t2)) => t1 == t2,
            (
                SymbolState::ConstPatternChoicesList(c1),
                SymbolState::ConstPatternChoicesList(c2),
            ) => c1 == c2,
            (SymbolState::ConstPatternChoicePair(c1), SymbolState::ConstPatternChoicePair(c2)) => {
                c1 == c2
            }
            _ => false,
        }
    }

    pub(super) fn merge_branch_symbol_state(
        name: &str,
        then_state: &SymbolState,
        then_mutations: u32,
        else_state: &SymbolState,
        else_mutations: u32,
        post_if_mutations: u32,
    ) -> SymbolState {
        match (then_state, else_state) {
            (
                SymbolState::Scalar { var: v1, kind: k1 },
                SymbolState::Scalar { var: v2, kind: k2 },
            ) if v1 == v2 => SymbolState::Scalar { var: *v1, kind: k1.join(*k2) },
            (SymbolState::SingleByte { var: v1 }, SymbolState::SingleByte { var: v2 })
                if v1 == v2 =>
            {
                SymbolState::SingleByte { var: *v1 }
            }
            (SymbolState::Slice(s1), SymbolState::Slice(s2))
                if s1.start_var == s2.start_var && s1.end_var == s2.end_var =>
            {
                let fresh = s1.declared_at_mutation_count == then_mutations
                    && s2.declared_at_mutation_count == else_mutations;
                SymbolState::Slice(SliceVarBinding {
                    start_var: s1.start_var,
                    end_var: s1.end_var,
                    declared_at_mutation_count: if fresh { post_if_mutations } else { u32::MAX },
                    dyn_slot: if s1.dyn_slot == s2.dyn_slot { s1.dyn_slot } else { None },
                })
            }
            (
                SymbolState::ConstString { bytes: b1, slot: s1 },
                SymbolState::ConstString { bytes: b2, slot: s2 },
            ) if b1 == b2 && s1 == s2 => SymbolState::ConstString { bytes: b1.clone(), slot: *s1 },
            (
                SymbolState::ConstString { slot: Some(s1), .. }
                | SymbolState::DynBytes { slot: s1 },
                SymbolState::ConstString { slot: Some(s2), .. }
                | SymbolState::DynBytes { slot: s2 },
            ) if s1 == s2 => SymbolState::DynBytes { slot: *s1 },
            (
                SymbolState::DynIntList { list_id: l1, tuple_arity: a1, str_arena_slot: s1 },
                SymbolState::DynIntList { list_id: l2, tuple_arity: a2, str_arena_slot: s2 },
            ) if l1 == l2
                && (a1 == a2 || *a1 == 0 || *a2 == 0)
                && (s1 == s2 || (*a1 == 0 && s1.is_none()) || (*a2 == 0 && s2.is_none())) =>
            {
                SymbolState::DynIntList {
                    list_id: *l1,
                    tuple_arity: (*a1).max(*a2),
                    str_arena_slot: s1.or(*s2),
                }
            }
            (
                SymbolState::CondIntList {
                    cond_var: c1,
                    then_list_id: t1,
                    else_list_id: e1,
                    tuple_arity: a1,
                },
                SymbolState::CondIntList {
                    cond_var: c2,
                    then_list_id: t2,
                    else_list_id: e2,
                    tuple_arity: a2,
                },
            ) if c1 == c2 && t1 == t2 && e1 == e2 && (a1 == a2 || *a1 == 0 || *a2 == 0) => {
                SymbolState::CondIntList {
                    cond_var: *c1,
                    then_list_id: *t1,
                    else_list_id: *e1,
                    tuple_arity: (*a1).max(*a2),
                }
            }
            (
                SymbolState::ConstIntMap { pairs: p1, default_val: d1 },
                SymbolState::ConstIntMap { pairs: p2, default_val: d2 },
            ) if p1 == p2 && d1 == d2 => {
                SymbolState::ConstIntMap { pairs: p1.clone(), default_val: *d1 }
            }
            (SymbolState::ConstStrMap(m1), SymbolState::ConstStrMap(m2)) if m1 == m2 => {
                SymbolState::ConstStrMap(m1.clone())
            }
            (SymbolState::ConstStrPool(p1), SymbolState::ConstStrPool(p2)) if p1 == p2 => {
                SymbolState::ConstStrPool(*p1)
            }
            (
                SymbolState::DynStrTuple { base_slot: b1, len: l1 },
                SymbolState::DynStrTuple { base_slot: b2, len: l2 },
            ) if b1 == b2 && l1 == l2 => SymbolState::DynStrTuple { base_slot: *b1, len: *l1 },
            (SymbolState::IntTuple(t1), SymbolState::IntTuple(t2)) if t1 == t2 => {
                SymbolState::IntTuple(t1.clone())
            }
            (
                SymbolState::ConstPatternChoicesList(c1),
                SymbolState::ConstPatternChoicesList(c2),
            ) if c1 == c2 => SymbolState::ConstPatternChoicesList(c1.clone()),
            (SymbolState::ConstPatternChoicePair(c1), SymbolState::ConstPatternChoicePair(c2))
                if c1 == c2 =>
            {
                SymbolState::ConstPatternChoicePair(c1.clone())
            }
            _ => SymbolState::Divergent(format!(
                "variable '{name}' reassigned with divergent static representation across branch"
            )),
        }
    }

    pub(super) fn try_lower_pure_local_func_expr(
        &mut self,
        expr: &LuaAstExpr,
    ) -> Result<Option<MutatorExpr>, JitMutatorError> {
        let LuaAstExpr::Call { callee, method: None, args } = expr else {
            return Ok(None);
        };
        let LuaAstExpr::Ident(fname) = &**callee else {
            return Ok(None);
        };
        let Some(LocalFuncDef { params, body, decl_scope: _ }) =
            self.get_local_func(fname).cloned()
        else {
            return Ok(None);
        };
        if self.inlining_funcs.contains(fname)
            || self.inlined_calls >= super::lua_lower::MAX_INLINED_CALLS
        {
            return Ok(None);
        }
        if body.len() != 1 {
            if self.is_dyn_bytes_func_call(expr) || !Self::stmts_are_pure_scalar_helper(&body) {
                return Ok(None);
            }
            let pre_mutations = self.buf_mutation_count;
            let mut func_stmts = Vec::new();
            if let Some(mut rets) =
                self.eval_inlined_local_func_rets(expr, Some(1), false, &mut func_stmts)?
            {
                if self.buf_mutation_count == pre_mutations && !rets.is_empty() {
                    self.pending_cond_stmts.append(&mut func_stmts);
                    return Ok(Some(rets.remove(0)));
                }
            }
            return Ok(None);
        }
        let LuaAstStmt::Return(Some(ret_ast)) = &body[0] else {
            return Ok(None);
        };
        let mut subst_budget = super::lua_builtins::MAX_SUBST_AST_NODES;
        if let Some(subst_ret) = super::lua_builtins::substitute_ast_params_bounded(
            ret_ast,
            &params,
            args,
            &mut subst_budget,
        ) {
            self.inlined_calls += 1;
            self.inlining_funcs.insert(fname.clone());
            let res = self.lower_expr(&subst_ret);
            self.inlining_funcs.remove(fname);
            return res.map(Some);
        }
        if self.lazy_expr_depth == 0 && Self::stmts_are_pure_scalar_helper(&body) {
            let pre_mutations = self.buf_mutation_count;
            let mut func_stmts = Vec::new();
            if let Some(mut rets) =
                self.eval_inlined_local_func_rets(expr, Some(1), false, &mut func_stmts)?
            {
                if self.buf_mutation_count == pre_mutations && !rets.is_empty() {
                    self.pending_cond_stmts.append(&mut func_stmts);
                    return Ok(Some(rets.remove(0)));
                }
            }
        }
        Ok(None)
    }

    fn stmts_are_pure_scalar_helper(stmts: &[LuaAstStmt]) -> bool {
        fn expr_pure(e: &LuaAstExpr) -> bool {
            match e {
                LuaAstExpr::Call { callee, method: None, args } => {
                    let ok_callee = match &**callee {
                        LuaAstExpr::Field(obj, f) => {
                            matches!(
                                (&**obj, f.as_str()),
                                (LuaAstExpr::Ident(o), "byte" | "len" | "sub" | "find") if o == "string"
                            ) || matches!(
                                (&**obj, f.as_str()),
                                (LuaAstExpr::Ident(o), "min" | "max" | "abs" | "floor" | "ceil" | "ult") if o == "math"
                            ) || matches!(
                                (&**obj, f.as_str()),
                                (LuaAstExpr::Ident(o), "u16_be" | "u16_le" | "u24_be" | "u24_le" | "u32_be" | "u32_le" | "u64_be" | "u64_le" | "bit_read")
                                if o == "luafl" || o == "boajit" || o == "cit"
                            )
                        }
                        _ => false,
                    };
                    ok_callee && args.iter().all(expr_pure)
                }
                LuaAstExpr::Unary { expr: inner, .. } => expr_pure(inner),
                LuaAstExpr::Binary { lhs, rhs, .. } | LuaAstExpr::Index(lhs, rhs) => {
                    expr_pure(lhs) && expr_pure(rhs)
                }
                LuaAstExpr::Nil
                | LuaAstExpr::Bool(_)
                | LuaAstExpr::Int(_)
                | LuaAstExpr::Str(_)
                | LuaAstExpr::Ident(_) => true,
                _ => false,
            }
        }
        stmts.iter().all(|s| match s {
            LuaAstStmt::Local { inits, .. } => inits.iter().all(expr_pure),
            LuaAstStmt::Assign { targets, values } => {
                targets.iter().all(|t| matches!(t, LuaAstExpr::Ident(_)))
                    && values.iter().all(expr_pure)
            }
            LuaAstStmt::If { cond, then_body, else_body } => {
                expr_pure(cond)
                    && Self::stmts_are_pure_scalar_helper(then_body)
                    && Self::stmts_are_pure_scalar_helper(else_body)
            }
            LuaAstStmt::While { cond, body } | LuaAstStmt::RepeatUntil { body, cond } => {
                expr_pure(cond) && Self::stmts_are_pure_scalar_helper(body)
            }
            LuaAstStmt::ForRange { start, end, step, body, .. } => {
                expr_pure(start)
                    && expr_pure(end)
                    && step.as_ref().is_none_or(expr_pure)
                    && Self::stmts_are_pure_scalar_helper(body)
            }
            LuaAstStmt::Return(Some(e)) => expr_pure(e),
            LuaAstStmt::Break => true,
            _ => false,
        })
    }
}

mod stmt_tail;
