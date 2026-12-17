//! Assignment-target preparation and `LuaAstExpr -> GeneralExpr` lowering for [`super::FuncLowerer`].

use super::super::runtime::DIAG_NONE;
use super::super::GeneralForInKind;
use super::scope_analysis::ast_expr_has_call;
use super::{FuncLowerer, GeneralAssignTarget, GeneralExpr, GeneralStmt, VarBinding};
use crate::jit::mutator_jit::lua_parser::LuaAstExpr;
use crate::jit::mutator_jit::lua_parser_diag::strip_lined_expr;
use crate::jit::mutator_jit::JitMutatorError;

impl FuncLowerer<'_, '_> {
    pub(super) fn is_multi_ret_expr(expr: &LuaAstExpr) -> bool {
        matches!(strip_lined_expr(expr), LuaAstExpr::Call { .. } | LuaAstExpr::Vararg)
    }

    pub(super) fn record_debug_local(
        &mut self,
        name: &str,
        slot: super::super::ir::DebugLocalSlot,
        start_line: u32,
    ) {
        if self.shared.bind_mutator_params {
            return;
        }
        let idx = self.local_debug.len();
        self.local_debug.push(super::super::ir::LocalVarDebug {
            name: name.to_string(),
            slot,
            start_line,
            end_line: u32::MAX,
        });
        if let Some(top) = self.scope_debug_idxs.last_mut() {
            top.push(idx);
        }
    }

    pub(super) fn record_binding_debug(&mut self, name: &str, b: VarBinding, delay_line: bool) {
        let slot = match b {
            VarBinding::Local(v) => super::super::ir::DebugLocalSlot::Var(v),
            VarBinding::Upval(u) => super::super::ir::DebugLocalSlot::Upval(u),
            VarBinding::Buf | VarBinding::MaxSize => return,
        };
        let start = if delay_line && self.current_line > 0 {
            self.current_line.saturating_add(1)
        } else {
            self.current_line
        };
        self.record_debug_local(name, slot, start);
    }

    pub(super) fn lower_for_in_stmt(
        &mut self,
        vars: &[String],
        iter: &LuaAstExpr,
        body: &[crate::jit::mutator_jit::lua_parser::LuaAstStmt],
        out: &mut Vec<GeneralStmt>,
    ) -> Result<(), JitMutatorError> {
        let hdr_line = self.current_line;
        let (iter_kind, iter_arg) = self.lower_for_in_iter(iter, out)?;
        let iter_clears = core::mem::take(&mut self.temp_clear_vars);
        let closer_var = if iter_kind != GeneralForInKind::Ipairs {
            self.push_scope();
            let cv = self.alloc_var();
            out.push(GeneralStmt::AssignVar { var: cv, expr: GeneralExpr::Nil });
            if let Some(cl_top) = self.close_scopes.last_mut() {
                cl_top.push(cv);
            }
            for _ in 0..3 {
                self.record_debug_local(
                    "(for state)",
                    super::super::ir::DebugLocalSlot::NilState,
                    self.current_line,
                );
            }
            self.record_debug_local(
                "(for state)",
                super::super::ir::DebugLocalSlot::Var(cv),
                self.current_line,
            );
            Some(cv)
        } else {
            None
        };
        self.loop_close_depths.push(self.close_scopes.len());
        self.loop_depth += 1;
        self.push_scope();
        self.predeclare_block_labels(body)?;
        let key_var = self.alloc_var();
        let val_vars: Vec<u32> = vars.iter().skip(1).map(|_| self.alloc_var()).collect();
        let (k_bind, k_uv) = self.bind_local(&vars[0], false);
        self.record_binding_debug(&vars[0], k_bind, false);
        let mut v_binds = Vec::with_capacity(vars.len().saturating_sub(1));
        for vn in vars.iter().skip(1) {
            let pair = self.bind_local(vn, false);
            self.record_binding_debug(vn, pair.0, false);
            v_binds.push(pair);
        }
        let mut b = Vec::new();
        if let Some(uv) = k_uv {
            b.push(GeneralStmt::AllocUpvalCell(uv));
        }
        self.emit_assign_binding(k_bind, GeneralExpr::Var(key_var), &mut b);
        for ((vb, v_uv), &vv) in v_binds.into_iter().zip(&val_vars) {
            if let Some(uv) = v_uv {
                b.push(GeneralStmt::AllocUpvalCell(uv));
            }
            self.emit_assign_binding(vb, GeneralExpr::Var(vv), &mut b);
        }
        for s in body {
            self.lower_stmt(s, &mut b)?;
        }
        if hdr_line > 0 {
            b.push(GeneralStmt::SetLine(hdr_line));
        }
        self.pop_scope_with_close(&mut b);
        self.loop_depth -= 1;
        self.loop_close_depths.pop();
        out.push(GeneralStmt::ForIn {
            key_var,
            val_vars,
            closer_var,
            iter_kind,
            iter_arg,
            body: b,
        });
        if closer_var.is_some() {
            self.pop_scope_with_close(out);
        }
        out.extend(iter_clears.into_iter().map(GeneralStmt::ClearVar));
        Ok(())
    }

    pub(super) fn lower_for_in_iter(
        &mut self,
        iter: &LuaAstExpr,
        out: &mut Vec<GeneralStmt>,
    ) -> Result<(GeneralForInKind, GeneralExpr), JitMutatorError> {
        if let LuaAstExpr::Lined(ln, inner) = iter {
            self.emit_line_if_changed(*ln, out);
            return self.lower_for_in_iter(inner, out);
        }
        if let LuaAstExpr::Call { callee, method: None, args } = iter {
            if let LuaAstExpr::Ident(name) = strip_lined_expr(callee) {
                if (name == "ipairs" || name == "pairs")
                    && self.lookup_var(name).is_none()
                    && !self.has_custom_env()
                    && !args.is_empty()
                {
                    let arg = self.lower_expr(&args[0], out)?;
                    for extra in args.iter().skip(1) {
                        let e = self.lower_expr(extra, out)?;
                        out.push(GeneralStmt::ExprStmt(e));
                    }
                    let kind = if name == "ipairs" {
                        GeneralForInKind::Ipairs
                    } else {
                        GeneralForInKind::Pairs
                    };
                    return Ok((kind, arg));
                }
            }
        }
        let fn_expr = self.lower_expr(iter, out)?;
        let h0 = self.expr_diag_hint(iter);
        self.emit_diag(h0, DIAG_NONE, out);
        Ok((GeneralForInKind::CustomCallable, fn_expr))
    }

    pub(super) fn binding_to_target(b: VarBinding) -> GeneralAssignTarget {
        match b {
            VarBinding::Local(v) => GeneralAssignTarget::Var(v),
            VarBinding::Upval(u) => GeneralAssignTarget::Upval(u),
            VarBinding::Buf => GeneralAssignTarget::Buf,
            VarBinding::MaxSize => GeneralAssignTarget::Discard,
        }
    }

    fn alloc_table_field_target(
        &mut self,
        t_e: GeneralExpr,
        k_e: GeneralExpr,
        out: &mut Vec<GeneralStmt>,
    ) -> GeneralAssignTarget {
        let (tv, kv) = (self.alloc_var(), self.alloc_var());
        out.push(GeneralStmt::AssignVar { var: tv, expr: t_e });
        out.push(GeneralStmt::AssignVar { var: kv, expr: k_e });
        GeneralAssignTarget::TableField { table_var: tv, key_var: kv }
    }

    fn rebind_var_in_scopes(&mut self, name: &str, new_binding: VarBinding) {
        for scope in self.scopes.iter_mut().rev() {
            if let Some(slot) = scope.get_mut(name) {
                *slot = new_binding;
                return;
            }
        }
        if let Some(top) = self.scopes.last_mut() {
            top.insert(name.to_string(), new_binding);
        }
    }

    pub(super) fn prepare_assign_target(
        &mut self,
        target: &LuaAstExpr,
        out: &mut Vec<GeneralStmt>,
    ) -> Result<GeneralAssignTarget, JitMutatorError> {
        match strip_lined_expr(target) {
            LuaAstExpr::Ident(name) => {
                if self.is_const_var(name) {
                    return Err(self.const_assign_error(name));
                }
                if let Some(existing) = self.lookup_var(name) {
                    if matches!(existing, VarBinding::MaxSize) {
                        let v = self.alloc_var();
                        self.rebind_var_in_scopes(name, VarBinding::Local(v));
                        return Ok(GeneralAssignTarget::Var(v));
                    }
                    return Ok(Self::binding_to_target(existing));
                }
                let c_idx = self.shared.intern_const(name.as_bytes().to_vec());
                let env_e = self.env_expr();
                Ok(self.alloc_table_field_target(env_e, GeneralExpr::ConstStr(c_idx), out))
            }
            LuaAstExpr::Index(tbl_ast, key_ast) => {
                let (t_e, k_e) = (self.lower_expr(tbl_ast, out)?, self.lower_expr(key_ast, out)?);
                Ok(self.alloc_table_field_target(t_e, k_e, out))
            }
            LuaAstExpr::Field(tbl_ast, field) => {
                let t_e = self.lower_expr(tbl_ast, out)?;
                let c_idx = self.shared.intern_const(field.as_bytes().to_vec());
                Ok(self.alloc_table_field_target(t_e, GeneralExpr::ConstStr(c_idx), out))
            }
            other => Err(JitMutatorError::UnsupportedConstruct(format!(
                "invalid assignment target: {other:?}"
            ))),
        }
    }

    pub(super) fn commit_prepared_target(
        target: GeneralAssignTarget,
        val: GeneralExpr,
        out: &mut Vec<GeneralStmt>,
    ) {
        match target {
            GeneralAssignTarget::Var(var) => out.push(GeneralStmt::AssignVar { var, expr: val }),
            GeneralAssignTarget::Upval(upval) => {
                out.push(GeneralStmt::AssignUpval { upval, expr: val })
            }
            GeneralAssignTarget::Buf => out.push(GeneralStmt::AssignBuf { expr: val }),
            GeneralAssignTarget::TableField { table_var, key_var } => {
                out.push(GeneralStmt::TableSet {
                    table: GeneralExpr::Var(table_var),
                    key: GeneralExpr::Var(key_var),
                    val,
                });
            }
            GeneralAssignTarget::Discard => {
                out.push(GeneralStmt::ExprStmt(val));
            }
        }
    }

    pub(super) fn lower_single_assign(
        &mut self,
        target: &LuaAstExpr,
        rhs: &LuaAstExpr,
        out: &mut Vec<GeneralStmt>,
    ) -> Result<(), JitMutatorError> {
        let (target_line, target) = match target {
            LuaAstExpr::Lined(ln, inner) => (Some(*ln), strip_lined_expr(inner)),
            other => (None, other),
        };
        match target {
            LuaAstExpr::Ident(name) => {
                if self.is_const_var(name) {
                    return Err(self.const_assign_error(name));
                }
                let mut val_e = if let LuaAstExpr::FuncLit { params, is_vararg, body } =
                    strip_lined_expr(rhs)
                {
                    let proto_id = self.lower_sub_function_named(
                        params,
                        *is_vararg,
                        body,
                        Some(name.clone()),
                    )?;
                    GeneralExpr::ClosureNew { proto_id }
                } else {
                    self.lower_expr(rhs, out)?
                };
                if let Some(tln) = target_line {
                    if tln > 0 && tln != self.current_line {
                        if !super::diag::is_pure_operand_expr(&val_e) {
                            let tv = self.alloc_temp_var();
                            out.push(GeneralStmt::AssignVar { var: tv, expr: val_e });
                            val_e = GeneralExpr::Var(tv);
                        }
                        self.emit_line_if_changed(tln, out);
                    }
                }
                if let Some(existing) = self.lookup_var(name) {
                    if matches!(existing, VarBinding::MaxSize) {
                        let v = self.alloc_var();
                        self.rebind_var_in_scopes(name, VarBinding::Local(v));
                        out.push(GeneralStmt::AssignVar { var: v, expr: val_e });
                        return Ok(());
                    }
                    self.emit_assign_binding(existing, val_e, out);
                    return Ok(());
                }
                let c_idx = self.shared.intern_const(name.as_bytes().to_vec());
                let env_e = self.env_expr();
                out.push(GeneralStmt::TableSet {
                    table: env_e,
                    key: GeneralExpr::ConstStr(c_idx),
                    val: val_e,
                });
                Ok(())
            }
            LuaAstExpr::Index(tbl_ast, key_ast) => {
                self.lower_index_assign(tbl_ast, key_ast, rhs, target_line, out)
            }
            LuaAstExpr::Field(tbl_ast, field) => {
                self.lower_field_assign(tbl_ast, field, rhs, target_line, out)
            }
            other => Err(JitMutatorError::UnsupportedConstruct(format!(
                "unsupported assignment target: {other:?}"
            ))),
        }
    }

    fn lower_index_assign(
        &mut self,
        tbl_ast: &LuaAstExpr,
        key_ast: &LuaAstExpr,
        rhs: &LuaAstExpr,
        target_line: Option<u32>,
        out: &mut Vec<GeneralStmt>,
    ) -> Result<(), JitMutatorError> {
        let tbl_hint = self.expr_diag_hint(tbl_ast);
        let rhs_may_effect = !matches!(
            strip_lined_expr(rhs),
            LuaAstExpr::Nil
                | LuaAstExpr::Bool(_)
                | LuaAstExpr::Int(_)
                | LuaAstExpr::Float(_)
                | LuaAstExpr::Str(_)
                | LuaAstExpr::Ident(_)
                | LuaAstExpr::FuncLit { .. }
        ) || ast_expr_has_call(rhs);
        let mut t_e = self.lower_expr(tbl_ast, out)?;
        let mut key_out = Vec::new();
        let mut k_e = self.lower_expr(key_ast, &mut key_out)?;
        let mut clear_tv = None;
        let mut clear_kv = None;
        if key_out.iter().any(|s| !s.is_meta())
            && !matches!(
                t_e,
                GeneralExpr::GetBuf
                    | GeneralExpr::Nil
                    | GeneralExpr::Bool(_)
                    | GeneralExpr::Int(_)
                    | GeneralExpr::FloatBits(_)
                    | GeneralExpr::ConstStr(_)
            )
        {
            let tv = self.alloc_var();
            out.push(GeneralStmt::AssignVar { var: tv, expr: t_e });
            t_e = GeneralExpr::Var(tv);
            clear_tv = Some(tv);
        }
        out.extend(key_out);
        if rhs_may_effect {
            if !matches!(t_e, GeneralExpr::Var(_) | GeneralExpr::GetBuf) {
                let tv = self.alloc_var();
                out.push(GeneralStmt::AssignVar { var: tv, expr: t_e });
                t_e = GeneralExpr::Var(tv);
                clear_tv = Some(tv);
            }
            if !matches!(
                k_e,
                GeneralExpr::Var(_)
                    | GeneralExpr::Int(_)
                    | GeneralExpr::FloatBits(_)
                    | GeneralExpr::ConstStr(_)
                    | GeneralExpr::Bool(_)
                    | GeneralExpr::Nil
            ) {
                let kv = self.alloc_var();
                out.push(GeneralStmt::AssignVar { var: kv, expr: k_e });
                k_e = GeneralExpr::Var(kv);
                clear_kv = Some(kv);
            }
        }
        let val = self.lower_expr(rhs, out)?;
        if let Some(ln) = target_line {
            self.emit_line_if_changed(ln, out);
        }
        self.emit_diag(tbl_hint, DIAG_NONE, out);
        out.push(GeneralStmt::TableSet { table: t_e, key: k_e, val });
        if let Some(tv) = clear_tv {
            out.push(GeneralStmt::ClearVar(tv));
        }
        if let Some(kv) = clear_kv {
            out.push(GeneralStmt::ClearVar(kv));
        }
        Ok(())
    }

    fn lower_field_assign(
        &mut self,
        tbl_ast: &LuaAstExpr,
        field: &str,
        rhs: &LuaAstExpr,
        target_line: Option<u32>,
        out: &mut Vec<GeneralStmt>,
    ) -> Result<(), JitMutatorError> {
        let tbl_hint = self.expr_diag_hint(tbl_ast);
        let rhs_may_effect = !matches!(
            strip_lined_expr(rhs),
            LuaAstExpr::Nil
                | LuaAstExpr::Bool(_)
                | LuaAstExpr::Int(_)
                | LuaAstExpr::Float(_)
                | LuaAstExpr::Str(_)
                | LuaAstExpr::Ident(_)
                | LuaAstExpr::FuncLit { .. }
        ) || ast_expr_has_call(rhs);
        let mut t_e = self.lower_expr(tbl_ast, out)?;
        let mut clear_tv = None;
        if rhs_may_effect && !matches!(t_e, GeneralExpr::Var(_) | GeneralExpr::GetGlobalEnv) {
            let tv = self.alloc_var();
            out.push(GeneralStmt::AssignVar { var: tv, expr: t_e });
            t_e = GeneralExpr::Var(tv);
            clear_tv = Some(tv);
        }
        let key = GeneralExpr::ConstStr(self.shared.intern_const(field.as_bytes().to_vec()));
        let val = if let LuaAstExpr::FuncLit { params, is_vararg, body } = strip_lined_expr(rhs) {
            let proto_id =
                self.lower_sub_function_named(params, *is_vararg, body, Some(field.to_string()))?;
            GeneralExpr::ClosureNew { proto_id }
        } else {
            self.lower_expr(rhs, out)?
        };
        if let Some(ln) = target_line {
            self.emit_line_if_changed(ln, out);
        }
        self.emit_diag(tbl_hint, DIAG_NONE, out);
        out.push(GeneralStmt::TableSet { table: t_e, key, val });
        if let Some(tv) = clear_tv {
            out.push(GeneralStmt::ClearVar(tv));
        }
        Ok(())
    }

    pub(super) fn lower_expr(
        &mut self,
        expr: &LuaAstExpr,
        out: &mut Vec<GeneralStmt>,
    ) -> Result<GeneralExpr, JitMutatorError> {
        self.lower_expr_at(expr, None, out)
    }

    pub(super) fn lower_expr_at(
        &mut self,
        expr: &LuaAstExpr,
        line_hint: Option<u32>,
        out: &mut Vec<GeneralStmt>,
    ) -> Result<GeneralExpr, JitMutatorError> {
        match expr {
            LuaAstExpr::Lined(ln, inner) => self.lower_expr_at(inner, Some(*ln), out),
            LuaAstExpr::Nil => Ok(GeneralExpr::Nil),
            LuaAstExpr::Bool(b) => Ok(GeneralExpr::Bool(*b)),
            LuaAstExpr::Int(i) => Ok(GeneralExpr::Int(*i)),
            LuaAstExpr::Float(bits) => Ok(GeneralExpr::FloatBits(*bits)),
            LuaAstExpr::Str(bytes) => {
                Ok(GeneralExpr::ConstStr(self.shared.intern_const(bytes.clone())))
            }
            LuaAstExpr::Vararg => Ok(GeneralExpr::VarargFirst),
            LuaAstExpr::FuncLit { params, is_vararg, body } => {
                let proto_id = self.lower_sub_function(params, *is_vararg, body)?;
                Ok(GeneralExpr::ClosureNew { proto_id })
            }
            LuaAstExpr::Ident(name) => self.lower_ident_expr(name),
            LuaAstExpr::TableLit(items) => {
                let arr =
                    items.iter().map(|i| self.lower_expr(i, out)).collect::<Result<Vec<_>, _>>()?;
                Ok(GeneralExpr::TableNew { array_items: arr, map_items: Vec::new() })
            }
            LuaAstExpr::TableMap(pairs) => {
                let (mut arr, mut map) = (Vec::new(), Vec::with_capacity(pairs.len()));
                for (k_opt, v) in pairs {
                    if let Some(k) = k_opt {
                        map.push((self.lower_expr(k, out)?, self.lower_expr(v, out)?));
                    } else {
                        arr.push(self.lower_expr(v, out)?);
                    }
                }
                Ok(GeneralExpr::TableNew { array_items: arr, map_items: map })
            }
            LuaAstExpr::Index(base, idx) => self.lower_index_expr(base, idx, line_hint, out),
            LuaAstExpr::Field(base, field) => self.lower_field_expr(base, field, line_hint, out),
            LuaAstExpr::Unary { op, expr: inner } => {
                self.lower_unary_expr(op, inner, line_hint, out)
            }
            LuaAstExpr::Binary { op, lhs, rhs } => {
                self.lower_binary_expr(op, lhs, rhs, line_hint, out)
            }
            LuaAstExpr::Call { callee, method, args } => {
                self.lower_call(callee, method.as_deref(), args, line_hint, out)
            }
        }
    }

    pub(super) fn emit_return_with_closes(
        &mut self,
        exprs: Vec<GeneralExpr>,
        out: &mut Vec<GeneralStmt>,
    ) {
        if !self.has_active_close_vars() {
            if (!self.is_top_level || !self.shared.bind_mutator_params)
                && exprs.len() == 1
                && matches!(exprs.first(), Some(GeneralExpr::Call { .. }))
            {
                if let Some(GeneralExpr::Call { callee, args }) = exprs.into_iter().next() {
                    out.push(GeneralStmt::TailCall { callee: *callee, args });
                }
                return;
            }
            out.push(GeneralStmt::Return(exprs));
            return;
        }
        if exprs.is_empty() {
            self.emit_all_active_closes(out);
            out.push(GeneralStmt::Return(Vec::new()));
            return;
        }
        let last_is_multi = exprs.last().is_some_and(|e| {
            matches!(
                e,
                GeneralExpr::Call { .. }
                    | GeneralExpr::BuiltinCall { .. }
                    | GeneralExpr::VarargFirst
            )
        });
        let mut tmp_exprs = Vec::with_capacity(exprs.len());
        if last_is_multi {
            let n = exprs.len();
            let mut it = exprs.into_iter();
            for e in it.by_ref().take(n - 1) {
                let tv = self.alloc_var();
                out.push(GeneralStmt::AssignVar { var: tv, expr: e });
                tmp_exprs.push(GeneralExpr::Var(tv));
            }
            if let Some(last_e) = it.next() {
                let lv = self.alloc_var();
                out.push(GeneralStmt::AssignVar { var: lv, expr: last_e });
                out.push(GeneralStmt::ExprStmt(GeneralExpr::BuiltinCall {
                    name: String::from("__cit.save_rets"),
                    args: vec![GeneralExpr::Var(lv)],
                }));
                tmp_exprs.push(GeneralExpr::BuiltinCall {
                    name: String::from("__cit.restore_rets"),
                    args: Vec::new(),
                });
            }
        } else {
            for e in exprs {
                let tv = self.alloc_var();
                out.push(GeneralStmt::AssignVar { var: tv, expr: e });
                tmp_exprs.push(GeneralExpr::Var(tv));
            }
        }
        self.emit_all_active_closes(out);
        out.push(GeneralStmt::Return(tmp_exprs));
    }
}
