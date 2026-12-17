//! Local variable declaration and assignment statement lowering for [`LuaMutatorLowerer`].

use super::super::lua_parser::LuaAstExpr;
use super::super::{JitMutatorError, MutatorExpr, MutatorStmt};
use super::{LuaMutatorLowerer, PreparedAssignTarget, ScalarKind, SymbolState};

impl LuaMutatorLowerer {
    pub(super) fn lower_local(
        &mut self,
        raw_names: &[String],
        inits: &[LuaAstExpr],
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        if raw_names.iter().any(|n| n.ends_with("\0close")) {
            return Err(JitMutatorError::UnsupportedConstruct(String::from(
                "local attribute <close> requires general tier",
            )));
        }
        let has_const = raw_names.iter().any(|n| n.ends_with("\0const"));
        let parsed: Vec<(String, bool)> = raw_names
            .iter()
            .map(|raw| match raw.split_once('\0') {
                Some((base, attr)) => (base.to_string(), attr == "const"),
                None => (raw.clone(), false),
            })
            .collect();
        let clean_storage: Vec<String>;
        let names: &[String] = if has_const {
            clean_storage = parsed.iter().map(|(n, _)| n.clone()).collect();
            &clean_storage
        } else {
            raw_names
        };
        let prev_scope = has_const.then(|| self.scope.clone());
        self.lower_local_clean(names, inits, out)?;
        if let Some(before) = prev_scope {
            for (name, is_const) in parsed {
                if !is_const {
                    continue;
                }
                if let Some(&sym_id) = self.scope.get(&name) {
                    if before.get(&name).copied() != Some(sym_id) {
                        self.symbols[sym_id.0].is_const = true;
                        continue;
                    }
                }
                if self.buf_aliases.contains(&name) {
                    self.const_buf_aliases.insert(name);
                }
            }
        }
        Ok(())
    }

    fn lower_local_clean(
        &mut self,
        names: &[String],
        inits: &[LuaAstExpr],
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        if inits.len() == 1 && self.try_inline_local_func_call(names, &inits[0], out)? {
            return Ok(());
        }
        if inits.len() == 1 && self.try_lower_str_find_local(names, &inits[0], out)? {
            return Ok(());
        }
        if names.len() == 1 && inits.len() == 1 {
            return self.lower_single_local(&names[0], &inits[0], out);
        }
        if names.len() > 1 && inits.len() == 1 {
            if let Some(byte_exprs) =
                self.try_extract_multi_byte_call(&inits[0], names.len(), out)?
            {
                self.flush_pending_stmts(out);
                for (name, expr) in names.iter().zip(byte_exprs) {
                    let vid = self.bind_fresh_local_var(name);
                    out.push(MutatorStmt::AssignVar { var: vid, expr });
                }
                return Ok(());
            }
            return Err(JitMutatorError::UnsupportedConstruct(String::from(
                "multi-variable local initialization requires matching expression count",
            )));
        }
        if !inits.is_empty() && inits.len() < names.len() {
            return Err(JitMutatorError::UnsupportedConstruct(String::from(
                "mismatched local declaration initializer count",
            )));
        }
        if inits.is_empty() {
            self.saw_deferred_string_symbol = true;
            for name in names {
                let vid = self.bind_fresh_local_var_kind(name, ScalarKind::AlwaysNil);
                if self.eager_dyn_strings {
                    if let Some(&sym_id) = self.scope.get(name) {
                        let _ = self.ensure_symbol_dyn_slot(sym_id);
                    }
                }
                out.push(MutatorStmt::AssignVar { var: vid, expr: MutatorExpr::Const(0) });
            }
            return Ok(());
        }
        if names
            .iter()
            .enumerate()
            .all(|(i, n)| !inits[i + 1..].iter().any(|e| Self::expr_mentions_ident(e, n)))
        {
            for (name, init_e) in names.iter().zip(inits.iter()) {
                self.lower_single_local(name, init_e, out)?;
            }
            for extra_init in inits.iter().skip(names.len()) {
                let extra_e = self.lower_expr(extra_init)?;
                self.flush_pending_stmts(out);
                let tmp = self.alloc_anon_var();
                out.push(MutatorStmt::AssignVar { var: tmp, expr: extra_e });
            }
            return Ok(());
        }

        let mut lowered_inits = Vec::with_capacity(names.len());
        for idx in 0..names.len() {
            let (expr, kind) = match inits.get(idx) {
                Some(init_e) => {
                    let k = self.infer_scalar_kind(init_e)?;
                    let e = self.lower_expr(init_e)?;
                    self.flush_pending_stmts(out);
                    let tmp = self.alloc_anon_var();
                    out.push(MutatorStmt::AssignVar { var: tmp, expr: e });
                    (MutatorExpr::Var(tmp), k)
                }
                None => (MutatorExpr::Const(0), ScalarKind::AlwaysNil),
            };
            lowered_inits.push((expr, kind));
        }
        for extra_init in inits.iter().skip(names.len()) {
            let extra_e = self.lower_expr(extra_init)?;
            self.flush_pending_stmts(out);
            let tmp = self.alloc_anon_var();
            out.push(MutatorStmt::AssignVar { var: tmp, expr: extra_e });
        }
        for (name, (expr, kind)) in names.iter().zip(lowered_inits) {
            let vid = self.bind_fresh_local_var_kind(name, kind);
            out.push(MutatorStmt::AssignVar { var: vid, expr });
        }
        Ok(())
    }

    fn lower_single_local(
        &mut self,
        name: &str,
        init: &LuaAstExpr,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        if self.buf_aliases.contains(name)
            && (self.is_buf_expr(init) || self.try_lower_buf_mutation_rhs(init, out)?)
        {
            self.const_buf_aliases.remove(name);
            return Ok(());
        }
        if self.is_buf_expr(init) {
            self.buf_aliases.insert(name.to_string());
            self.const_buf_aliases.remove(name);
            return Ok(());
        }
        if matches!(init, LuaAstExpr::Nil) {
            let vid = self.bind_fresh_local_var_kind(name, ScalarKind::AlwaysNil);
            out.push(MutatorStmt::AssignVar { var: vid, expr: MutatorExpr::Const(0) });
            return Ok(());
        }
        if let Some(bytes) = self.extract_const_bytes(init)? {
            self.declare_const_string_symbol(name, bytes, out);
            return Ok(());
        }
        if self.try_lower_aliased_or_cond_table_local(name, init, out)? {
            return Ok(());
        }
        if self.try_lower_tuple_or_pool_index_local(name, init, out)? {
            return Ok(());
        }
        if !self.eager_dyn_strings && matches!(init, LuaAstExpr::Call { .. }) {
            if let Ok((cname, cargs)) = self.resolve_call(init) {
                if (cname == "string.sub" || cname == "buf:sub")
                    && cargs.len() >= 2
                    && self.is_buf_expr(&cargs[0])
                    && !self.buf_aliases.contains(name)
                {
                    let s = self.lower_expr(&cargs[1])?;
                    let e = match cargs.get(2) {
                        Some(ea) => self.lower_expr(ea)?,
                        None => MutatorExpr::BufLen,
                    };
                    self.saw_deferred_string_symbol = true;
                    self.declare_local_slice_var(name, s, e, out)?;
                    return Ok(());
                }
                if cname == "string.char" && cargs.len() == 1 {
                    self.saw_deferred_string_symbol = true;
                    let expr = self.lower_checked_char_byte_expr(&cargs[0])?;
                    self.flush_pending_stmts(out);
                    let vid = self.alloc_anon_var();
                    out.push(MutatorStmt::AssignVar { var: vid, expr });
                    self.declare_symbol(name, SymbolState::SingleByte { var: vid });
                    return Ok(());
                }
            }
        }
        if let LuaAstExpr::TableMap(pairs) = init {
            let sym_state = self.lower_table_map_symbol(pairs)?;
            self.declare_symbol(name, sym_state);
            return Ok(());
        }
        if let LuaAstExpr::TableLit(items) = init {
            return self.lower_table_lit_local(name, items, out);
        }
        if self.is_dyn_bytes_expr(init) {
            let slot = self.alloc_dyn_bytes_slot();
            self.lower_dyn_bytes_into(slot, init, out)?;
            self.declare_symbol(name, SymbolState::DynBytes { slot });
            return Ok(());
        }
        let kind = self.infer_scalar_kind(init)?;
        let expr = self.lower_expr(init)?;
        self.flush_pending_stmts(out);
        let is_buf_len = matches!(expr, MutatorExpr::BufLen);
        let vid = self.bind_fresh_local_var_kind(name, kind);
        if let MutatorExpr::Const(c) = expr {
            self.var_static_bounds.insert(vid, (c, c));
        }
        if is_buf_len {
            if let Some(&sym_id) = self.scope.get(name) {
                self.symbols[sym_id.0].buf_len_at_mut = Some(self.buf_mutation_count);
            }
        }
        out.push(MutatorStmt::AssignVar { var: vid, expr });
        Ok(())
    }

    fn try_lower_tuple_or_pool_index_local(
        &mut self,
        name: &str,
        init: &LuaAstExpr,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<bool, JitMutatorError> {
        let LuaAstExpr::Index(base, idx_ast) = init else {
            return Ok(false);
        };
        let LuaAstExpr::Ident(tname) = &**base else {
            return Ok(false);
        };
        match self.symbol_state(tname)?.cloned() {
            Some(SymbolState::ConstPatternChoicePair(entry))
                if matches!(**idx_ast, LuaAstExpr::Int(2)) =>
            {
                self.declare_symbol(name, SymbolState::ConstStrPool(entry.choices_pool_idx));
                Ok(true)
            }
            Some(SymbolState::DynIntList { list_id, tuple_arity, .. }) if tuple_arity > 1 => {
                let idx_e = self.lower_expr(idx_ast)?;
                let idx_var = self.alloc_anon_var();
                out.push(MutatorStmt::AssignVar { var: idx_var, expr: idx_e });
                let base_idx = MutatorExpr::Mul(
                    Box::new(MutatorExpr::Sub(
                        Box::new(MutatorExpr::Var(idx_var)),
                        Box::new(MutatorExpr::Const(1)),
                    )),
                    Box::new(MutatorExpr::Const(tuple_arity as i64)),
                );
                let base_var = self.alloc_anon_var();
                out.push(MutatorStmt::AssignVar { var: base_var, expr: base_idx });
                let mut tuple_vars = Vec::with_capacity(tuple_arity);
                for k in 1..=tuple_arity {
                    let elem_idx = MutatorExpr::Add(
                        Box::new(MutatorExpr::Var(base_var)),
                        Box::new(MutatorExpr::Const(k as i64)),
                    );
                    let v = self.alloc_anon_var();
                    out.push(MutatorStmt::AssignVar {
                        var: v,
                        expr: MutatorExpr::IntListGet1 { list_id, index: Box::new(elem_idx) },
                    });
                    tuple_vars.push(v);
                }
                self.declare_symbol(name, SymbolState::IntTuple(tuple_vars));
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    pub(super) fn lower_assign(
        &mut self,
        targets: &[LuaAstExpr],
        values: &[LuaAstExpr],
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        if values.len() == 1 && self.try_lower_str_find_assign(targets, &values[0], out)? {
            return Ok(());
        }
        if targets.len() > 1 && values.len() == 1 {
            let unpacked = if let Some(b) =
                self.try_extract_multi_byte_call(&values[0], targets.len(), out)?
            {
                b
            } else if let Some(rets) =
                self.eval_inlined_local_func_rets(&values[0], Some(targets.len()), false, out)?
            {
                rets
            } else {
                return Err(JitMutatorError::UnsupportedConstruct(String::from(
                    "mismatched assignment target and value counts",
                )));
            };
            let typed = unpacked.into_iter().map(|e| (e, ScalarKind::Int, None)).collect();
            return self.commit_simultaneous_assigns(targets, typed, out);
        }
        if targets.len() != values.len() {
            return Err(JitMutatorError::UnsupportedConstruct(String::from(
                "mismatched assignment target and value counts",
            )));
        }
        if targets.len() == 1 {
            return self.lower_single_assign(&targets[0], &values[0], out);
        }
        let mut lowered_vals = Vec::with_capacity(values.len());
        for v in values {
            let kind = self.infer_scalar_kind(v)?;
            let guard_opt = match v {
                LuaAstExpr::Ident(n) => self.symbol_nullable_guard_var(n),
                _ => None,
            };
            let expr = self.lower_expr(v)?;
            self.flush_pending_stmts(out);
            let tmp = self.alloc_anon_var();
            out.push(MutatorStmt::AssignVar { var: tmp, expr });
            lowered_vals.push((MutatorExpr::Var(tmp), kind, guard_opt));
        }
        self.commit_simultaneous_assigns(targets, lowered_vals, out)
    }

    fn commit_simultaneous_assigns(
        &mut self,
        targets: &[LuaAstExpr],
        lowered_vals: Vec<(MutatorExpr, ScalarKind, Option<u32>)>,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        let mut prepared = Vec::with_capacity(targets.len());
        for target in targets {
            match target {
                LuaAstExpr::Ident(name) => {
                    if self.const_buf_aliases.contains(name) {
                        return Err(JitMutatorError::SyntaxError(format!(
                            "attempt to assign to const variable '{name}'"
                        )));
                    }
                    let tgt = if self.buf_aliases.contains(name) {
                        PreparedAssignTarget::BufNoop
                    } else {
                        PreparedAssignTarget::Scalar(self.lookup_assign_symbol(name)?)
                    };
                    prepared.push(tgt);
                }
                LuaAstExpr::Index(base, idx_ast) if self.is_buf_expr(base) => {
                    if self.is_len_plus_one(idx_ast) {
                        prepared.push(PreparedAssignTarget::BufAppend);
                    } else {
                        let idx_e = self.lower_expr(idx_ast)?;
                        self.flush_pending_stmts(out);
                        let idx_tmp = self.alloc_anon_var();
                        out.push(MutatorStmt::AssignVar { var: idx_tmp, expr: idx_e });
                        prepared.push(PreparedAssignTarget::BufIndex(idx_tmp));
                    }
                }
                LuaAstExpr::Index(base, idx_ast) => {
                    if let LuaAstExpr::Ident(list_name) = &**base {
                        if let Some((list_id, sym_id)) =
                            self.lookup_mutable_plain_int_list(list_name)?
                        {
                            if self.infer_scalar_kind(idx_ast)? != ScalarKind::Int {
                                return Err(JitMutatorError::UnsupportedConstruct(String::from(
                                    "non-integer IntList index in multi-assignment requires general tier",
                                )));
                            }
                            let idx_e = self.lower_expr(idx_ast)?;
                            self.flush_pending_stmts(out);
                            let idx_tmp = self.alloc_anon_var();
                            out.push(MutatorStmt::AssignVar { var: idx_tmp, expr: idx_e });
                            prepared
                                .push(PreparedAssignTarget::IntListIndex(list_id, idx_tmp, sym_id));
                            continue;
                        }
                    }
                    return Err(JitMutatorError::UnsupportedConstruct(format!(
                        "unsupported multi-assignment target: {target:?}"
                    )));
                }
                other => {
                    return Err(JitMutatorError::UnsupportedConstruct(format!(
                        "unsupported multi-assignment target: {other:?}"
                    )));
                }
            }
        }
        for (prep, (value, kind, guard_opt)) in prepared.into_iter().zip(lowered_vals) {
            match prep {
                PreparedAssignTarget::BufNoop => {}
                PreparedAssignTarget::Scalar(sym_id) => {
                    self.assign_symbol_scalar_kind(sym_id, value, kind, out)?;
                    if let Some(g_vid) = guard_opt {
                        self.symbols[sym_id.0].nullable_guard_var = Some(g_vid);
                    }
                }
                PreparedAssignTarget::BufAppend => {
                    self.may_resize = true;
                    out.push(MutatorStmt::AppendByte { value });
                    self.record_buf_mutation();
                }
                PreparedAssignTarget::BufIndex(idx_tmp) => {
                    out.push(MutatorStmt::SetByte1 { index: MutatorExpr::Var(idx_tmp), value });
                    self.record_buf_mutation();
                }
                PreparedAssignTarget::IntListIndex(list_id, idx_tmp, sym_id) => {
                    if kind != ScalarKind::Int {
                        return Err(JitMutatorError::UnsupportedConstruct(String::from(
                            "non-integer IntList value in multi-assignment requires general tier",
                        )));
                    }
                    self.symbols[sym_id.0].state =
                        SymbolState::DynIntList { list_id, tuple_arity: 1, str_arena_slot: None };
                    out.push(MutatorStmt::IntListSet1 {
                        list_id,
                        idx_1based: MutatorExpr::Var(idx_tmp),
                        val: value,
                    });
                }
            }
        }
        Ok(())
    }

    fn lookup_mutable_plain_int_list(
        &self,
        list_name: &str,
    ) -> Result<Option<(u32, super::SymbolId)>, JitMutatorError> {
        let sym_id = self.lookup_assign_symbol(list_name)?;
        match self.symbols[sym_id.0].state {
            SymbolState::DynIntList { list_id, tuple_arity, str_arena_slot: None }
                if tuple_arity <= 1 =>
            {
                Ok(Some((list_id, sym_id)))
            }
            _ => Ok(None),
        }
    }

    fn lower_single_assign(
        &mut self,
        target: &LuaAstExpr,
        rhs: &LuaAstExpr,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        if let LuaAstExpr::Ident(name) = target {
            if self.const_buf_aliases.contains(name) {
                return Err(JitMutatorError::SyntaxError(format!(
                    "attempt to assign to const variable '{name}'"
                )));
            }
            if self.buf_aliases.contains(name) {
                if self.is_buf_expr(rhs)
                    || self.try_lower_buf_mutation_rhs(rhs, out)?
                    || self.eval_inlined_local_func_rets(rhs, Some(1), true, out)?.is_some()
                {
                    return Ok(());
                }
                return Err(JitMutatorError::UnsupportedConstruct(format!(
                    "unsupported buffer reassignment expression: {rhs:?}"
                )));
            }
            let sym_id = self.lookup_assign_symbol(name)?;
            if !self.is_dyn_bytes_func_call(rhs) {
                if let Some(mut rets) =
                    self.eval_inlined_local_func_rets(rhs, Some(1), false, out)?
                {
                    return self.assign_symbol_scalar(sym_id, rets.remove(0), out);
                }
            }
            if let Some(bytes) = self.extract_const_bytes(rhs)? {
                return self.assign_symbol_const_string(sym_id, bytes, out);
            }
            let is_dyn_or_const_str = matches!(
                self.symbols[sym_id.0].state,
                SymbolState::ConstString { .. } | SymbolState::DynBytes { .. }
            );
            if !self.eager_dyn_strings
                && !is_dyn_or_const_str
                && matches!(rhs, LuaAstExpr::Call { .. })
            {
                if let Ok((cname, cargs)) = self.resolve_call(rhs) {
                    if (cname == "string.sub" || cname == "buf:sub")
                        && cargs.len() >= 2
                        && self.is_buf_expr(&cargs[0])
                    {
                        let s = self.lower_expr(&cargs[1])?;
                        let e = match cargs.get(2) {
                            Some(ea) => self.lower_expr(ea)?,
                            None => MutatorExpr::BufLen,
                        };
                        self.saw_deferred_string_symbol = true;
                        self.assign_symbol_slice(sym_id, s, e, out)?;
                        return Ok(());
                    }
                    if cname == "string.char" && cargs.len() == 1 {
                        self.saw_deferred_string_symbol = true;
                        let expr = self.lower_checked_char_byte_expr(&cargs[0])?;
                        self.flush_pending_stmts(out);
                        self.assign_symbol_single_byte(sym_id, expr, out)?;
                        return Ok(());
                    }
                }
            }
            if self.is_dyn_bytes_expr(rhs) {
                return self.assign_symbol_dyn_bytes(sym_id, rhs, out);
            }
            let kind = self.infer_scalar_kind(rhs)?;
            let expr = self.lower_expr(rhs)?;
            self.assign_symbol_scalar_kind(sym_id, expr, kind, out)?;
            return Ok(());
        }
        if let LuaAstExpr::Index(base, idx_ast) = target {
            return self.lower_single_index_assign(base, idx_ast, rhs, target, out);
        }
        Err(JitMutatorError::UnsupportedConstruct(format!(
            "unsupported assignment target: {target:?}"
        )))
    }

    fn lower_single_index_assign(
        &mut self,
        base: &LuaAstExpr,
        idx_ast: &LuaAstExpr,
        rhs: &LuaAstExpr,
        target: &LuaAstExpr,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        if self.is_buf_expr(base) {
            if self.is_len_plus_one(idx_ast) {
                let value = self.lower_expr(rhs)?;
                self.may_resize = true;
                out.push(MutatorStmt::AppendByte { value });
                self.record_buf_mutation();
                return Ok(());
            }
            let (index, value) = (self.lower_expr(idx_ast)?, self.lower_expr(rhs)?);
            if let MutatorExpr::BitXor(ref l, ref r) = value {
                if **l == MutatorExpr::GetByte1(Box::new(index.clone())) {
                    out.push(MutatorStmt::XorByte1 { index, mask: (**r).clone() });
                    self.record_buf_mutation();
                    return Ok(());
                }
            }
            out.push(MutatorStmt::SetByte1 { index, value });
            self.record_buf_mutation();
            return Ok(());
        }
        if let LuaAstExpr::Ident(list_name) = base {
            if self.is_ident_len_plus_one(idx_ast, list_name) {
                return self.lower_int_list_push(list_name, rhs, out);
            }
            if let Some((list_id, sym_id)) = self.lookup_mutable_plain_int_list(list_name)? {
                if self.is_dyn_bytes_expr(rhs)
                    || self.infer_scalar_kind(idx_ast)? != ScalarKind::Int
                    || self.infer_scalar_kind(rhs)? != ScalarKind::Int
                {
                    return Err(JitMutatorError::UnsupportedConstruct(String::from(
                        "non-integer IntList assignment requires general tier",
                    )));
                }
                let idx_1based = self.lower_expr(idx_ast)?;
                let val = self.lower_expr(rhs)?;
                self.flush_pending_stmts(out);
                self.symbols[sym_id.0].state =
                    SymbolState::DynIntList { list_id, tuple_arity: 1, str_arena_slot: None };
                out.push(MutatorStmt::IntListSet1 { list_id, idx_1based, val });
                return Ok(());
            }
        }
        Err(JitMutatorError::UnsupportedConstruct(format!(
            "unsupported assignment target: {target:?}"
        )))
    }
}
