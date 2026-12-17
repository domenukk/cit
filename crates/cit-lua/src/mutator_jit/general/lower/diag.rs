//! Diagnostic provenance (`SetDiag`), multi-line expression `SetLine` ordering, short-circuit
//! `and`/`or` side-effect isolation, and Lua 5.4 `MAXUPVAL = 255` enforcement for [`super::FuncLowerer`].

use std::collections::HashSet;

use super::super::runtime::{
    pack_diag_half, pack_diag_pair, DIAG_FIELD, DIAG_GLOBAL, DIAG_LOCAL, DIAG_NONE, DIAG_UPVALUE,
};
use super::super::{GeneralAssignTarget, GeneralExpr, GeneralFuncIr, GeneralStmt};
use super::{FuncLowerer, VarBinding};
use crate::jit::mutator_jit::lua_parser::{LuaAstExpr, LuaTok};
use crate::jit::mutator_jit::lua_parser_diag::strip_lined_expr;
use crate::jit::mutator_jit::JitMutatorError;

/// Maximum distinct outer upvalues captured by a single Lua function (Lua 5.4 `MAXUPVAL`).
pub(super) const MAX_FUNC_UPVALS: usize = 255;

#[inline]
pub(super) const fn is_pure_operand_expr(expr: &GeneralExpr) -> bool {
    matches!(
        expr,
        GeneralExpr::Nil
            | GeneralExpr::Bool(_)
            | GeneralExpr::Int(_)
            | GeneralExpr::FloatBits(_)
            | GeneralExpr::ConstStr(_)
            | GeneralExpr::Var(_)
            | GeneralExpr::GetBuf
            | GeneralExpr::GetMaxSize
            | GeneralExpr::GetGlobalEnv
    )
}

#[inline]
const fn is_diag_binop(op: &LuaTok) -> bool {
    matches!(
        op,
        LuaTok::Plus
            | LuaTok::Minus
            | LuaTok::Star
            | LuaTok::Slash
            | LuaTok::FloorDiv
            | LuaTok::Percent
            | LuaTok::Caret
            | LuaTok::Amp
            | LuaTok::Pipe
            | LuaTok::Tilde
            | LuaTok::Shl
            | LuaTok::Shr
            | LuaTok::Concat
    )
}

impl FuncLowerer<'_, '_> {
    /// Invalidate the cached `last_diag_hint` across control-flow merge/branch points.
    #[inline]
    pub(super) fn reset_diag_cache(&mut self) {
        self.last_diag_hint = u64::MAX;
    }

    /// Emit [`GeneralStmt::SetDiag`] in VM mode when the packed hint differs from `last_diag_hint`.
    #[inline]
    pub(super) fn emit_diag(&mut self, h0: u32, h1: u32, out: &mut Vec<GeneralStmt>) {
        if self.shared.bind_mutator_params {
            return;
        }
        let packed = pack_diag_pair(h0, h1);
        if packed != self.last_diag_hint {
            self.last_diag_hint = packed;
            out.push(GeneralStmt::SetDiag(packed));
        }
    }

    /// Emit [`GeneralStmt::SetLine`] when `line > 0` and `line != self.current_line`.
    #[inline]
    pub(super) fn emit_line_if_changed(&mut self, line: u32, out: &mut Vec<GeneralStmt>) {
        if line > 0 && self.current_line != line {
            self.current_line = line;
            out.push(GeneralStmt::SetLine(line));
        }
    }

    /// Compute the packed 32-bit Lua 5.4 source provenance hint for AST expression `expr`.
    pub(super) fn expr_diag_hint(&mut self, expr: &LuaAstExpr) -> u32 {
        if self.shared.bind_mutator_params {
            return DIAG_NONE;
        }
        match strip_lined_expr(expr) {
            LuaAstExpr::Ident(name) => {
                let kind = match self.lookup_var_with_origin(name) {
                    Some((_, true)) => DIAG_UPVALUE,
                    Some((
                        VarBinding::Local(_)
                        | VarBinding::Upval(_)
                        | VarBinding::Buf
                        | VarBinding::MaxSize,
                        false,
                    )) => DIAG_LOCAL,
                    None if name == "_ENV" => return DIAG_NONE,
                    None => DIAG_GLOBAL,
                };
                let sid = self.shared.intern_const(name.as_bytes().to_vec());
                pack_diag_half(kind, sid)
            }
            LuaAstExpr::Field(base, field) => {
                let kind = if matches!(strip_lined_expr(base), LuaAstExpr::Ident(id) if id == "_ENV")
                {
                    DIAG_GLOBAL
                } else {
                    DIAG_FIELD
                };
                let sid = self.shared.intern_const(field.as_bytes().to_vec());
                pack_diag_half(kind, sid)
            }
            _ => DIAG_NONE,
        }
    }

    /// Return `true` when emitting `(eff_line, h0, h1)` will append a `SetLine` or `SetDiag`.
    #[inline]
    pub(super) fn will_emit_meta(
        &self,
        eff_line: u32,
        emit_diag_flag: bool,
        h0: u32,
        h1: u32,
    ) -> bool {
        let line_changes = eff_line > 0 && self.current_line != eff_line;
        let diag_changes = emit_diag_flag
            && !self.shared.bind_mutator_params
            && pack_diag_pair(h0, h1) != self.last_diag_hint;
        line_changes || diag_changes
    }

    /// Allocate a statement-scoped temporary variable whose GC root slot will be cleared after
    /// the enclosing statement completes (in VM mode) so large temporary strings/tables can be
    /// collected promptly by `collectgarbage()`.
    #[inline]
    pub(super) fn alloc_temp_var(&mut self) -> u32 {
        let tv = self.alloc_var();
        if !self.shared.bind_mutator_params {
            self.temp_clear_vars.push(tv);
        }
        tv
    }

    /// Emit [`GeneralStmt::ClearVar`] for all statement-scoped spill temporaries allocated so far.
    #[inline]
    pub(super) fn flush_temp_clears(&mut self, out: &mut Vec<GeneralStmt>) {
        for tv in self.temp_clear_vars.drain(..) {
            out.push(GeneralStmt::ClearVar(tv));
        }
    }

    /// Spill `expr` to a fresh temporary variable when lowering it emitted statements and the
    /// enclosing operation is about to overwrite `ctx.current_line` or `ctx.diag_hint`.
    #[inline]
    pub(super) fn spill_if_emitted(
        &mut self,
        expr: GeneralExpr,
        emitted: bool,
        will_update_meta: bool,
        out: &mut Vec<GeneralStmt>,
    ) -> GeneralExpr {
        if emitted && will_update_meta && !is_pure_operand_expr(&expr) {
            let tv = self.alloc_temp_var();
            out.push(GeneralStmt::AssignVar { var: tv, expr });
            GeneralExpr::Var(tv)
        } else {
            expr
        }
    }

    /// Lower a `Binary` AST node honoring optional operator source line `op_line`, short-circuit
    /// `and`/`or` side-effect isolation, and operand provenance hints.
    pub(super) fn lower_binary_expr(
        &mut self,
        op: &LuaTok,
        lhs: &LuaAstExpr,
        rhs: &LuaAstExpr,
        op_line: Option<u32>,
        out: &mut Vec<GeneralStmt>,
    ) -> Result<GeneralExpr, JitMutatorError> {
        if matches!(op, LuaTok::KwAnd | LuaTok::KwOr) {
            let lhs_e = self.lower_expr(lhs, out)?;
            let saved_line = self.current_line;
            self.reset_diag_cache();
            let mut rhs_out = Vec::new();
            let rhs_e = self.lower_expr(rhs, &mut rhs_out)?;
            self.current_line = saved_line;
            self.reset_diag_cache();
            if rhs_out.is_empty() {
                let bin = GeneralExpr::Binary {
                    op: op.clone(),
                    lhs: Box::new(lhs_e),
                    rhs: Box::new(rhs_e),
                };
                return Ok(GeneralExpr::SingleVal(Box::new(bin)));
            }
            let tmp = self.alloc_temp_var();
            out.push(GeneralStmt::AssignVar {
                var: tmp,
                expr: GeneralExpr::SingleVal(Box::new(lhs_e)),
            });
            rhs_out.push(GeneralStmt::AssignVar {
                var: tmp,
                expr: GeneralExpr::SingleVal(Box::new(rhs_e)),
            });
            let (then_body, else_body) =
                if *op == LuaTok::KwAnd { (rhs_out, Vec::new()) } else { (Vec::new(), rhs_out) };
            out.push(GeneralStmt::If { cond: GeneralExpr::Var(tmp), then_body, else_body });
            return Ok(GeneralExpr::Var(tmp));
        }

        let eff_line = op_line.unwrap_or(self.current_line);
        let h0 = self.expr_diag_hint(lhs);
        let h1 = self.expr_diag_hint(rhs);
        let before_lhs = out.len();
        let mut lhs_e = match (op_line, lhs) {
            (Some(op_ln), LuaAstExpr::Lined(lhs_ln, inner))
                if op_ln > *lhs_ln
                    && matches!(inner.as_ref(), LuaAstExpr::Index(..) | LuaAstExpr::Field(..)) =>
            {
                self.lower_expr_at(inner, Some(op_ln), out)?
            }
            (Some(op_ln), LuaAstExpr::Index(..) | LuaAstExpr::Field(..))
                if op_ln > self.current_line =>
            {
                self.lower_expr_at(lhs, Some(op_ln), out)?
            }
            _ => self.lower_expr(lhs, out)?,
        };
        let lhs_emitted = out.len() > before_lhs;
        let mut rhs_out = Vec::new();
        let mut rhs_e = self.lower_expr(rhs, &mut rhs_out)?;
        let rhs_emitted = !rhs_out.is_empty();
        let rhs_only_diag = rhs_out.iter().all(|s| matches!(s, GeneralStmt::SetDiag(_)));
        if *op == LuaTok::Concat && (!rhs_emitted || rhs_only_diag) && eff_line == self.current_line
        {
            // Preserve direct `"prefix" .. tostring(x)` fusion when `tostring`'s arg is pure,
            // ignoring diagnostic-only `SetDiag` hints emitted during `tostring` lowering.
            if let GeneralExpr::BuiltinCall { ref name, ref args } = rhs_e {
                if name == "tostring" && args.len() == 1 && is_pure_operand_expr(&args[0]) {
                    if rhs_emitted {
                        self.reset_diag_cache();
                    }
                    self.emit_diag(h0, h1, out);
                    return Ok(GeneralExpr::Binary {
                        op: op.clone(),
                        lhs: Box::new(lhs_e),
                        rhs: Box::new(rhs_e),
                    });
                }
            }
        }
        if rhs_emitted {
            if !is_pure_operand_expr(&lhs_e) {
                let lv = self.alloc_temp_var();
                out.push(GeneralStmt::AssignVar { var: lv, expr: lhs_e });
                lhs_e = GeneralExpr::Var(lv);
            }
            out.extend(rhs_out);
        }
        let diag_op = is_diag_binop(op);
        let will_meta = self.will_emit_meta(eff_line, diag_op, h0, h1);
        lhs_e = self.spill_if_emitted(lhs_e, lhs_emitted, will_meta, out);
        rhs_e = self.spill_if_emitted(rhs_e, rhs_emitted, will_meta, out);
        self.emit_line_if_changed(eff_line, out);
        if diag_op {
            self.emit_diag(h0, h1, out);
        }
        Ok(GeneralExpr::Binary { op: op.clone(), lhs: Box::new(lhs_e), rhs: Box::new(rhs_e) })
    }

    /// Lower a `Unary` AST node honoring optional operator source line `op_line` and provenance.
    pub(super) fn lower_unary_expr(
        &mut self,
        op: &LuaTok,
        inner: &LuaAstExpr,
        op_line: Option<u32>,
        out: &mut Vec<GeneralStmt>,
    ) -> Result<GeneralExpr, JitMutatorError> {
        if *op == LuaTok::LParen {
            return Ok(GeneralExpr::SingleVal(Box::new(self.lower_expr(inner, out)?)));
        }
        let eff_line = op_line.unwrap_or(self.current_line);
        let h0 = self.expr_diag_hint(inner);
        let before = out.len();
        let mut e = self.lower_expr(inner, out)?;
        let emitted = out.len() > before;
        let diag_op = matches!(op, LuaTok::Minus | LuaTok::Tilde | LuaTok::Hash);
        let will_meta = self.will_emit_meta(eff_line, diag_op, h0, DIAG_NONE);
        e = self.spill_if_emitted(e, emitted, will_meta, out);
        self.emit_line_if_changed(eff_line, out);
        if diag_op {
            self.emit_diag(h0, DIAG_NONE, out);
        }
        Ok(GeneralExpr::Unary { op: op.clone(), expr: Box::new(e) })
    }

    /// Lower an `Index(base, idx)` AST node honoring optional bracket line `op_line` and provenance.
    pub(super) fn lower_index_expr(
        &mut self,
        base: &LuaAstExpr,
        idx: &LuaAstExpr,
        op_line: Option<u32>,
        out: &mut Vec<GeneralStmt>,
    ) -> Result<GeneralExpr, JitMutatorError> {
        let eff_line = op_line.unwrap_or(self.current_line);
        let h0 = self.expr_diag_hint(base);
        let before_base = out.len();
        let mut base_e = self.lower_expr(base, out)?;
        let base_emitted = out.len() > before_base;
        let mut idx_out = Vec::new();
        let mut idx_e = self.lower_expr(idx, &mut idx_out)?;
        let idx_emitted = !idx_out.is_empty();
        if idx_emitted {
            if !is_pure_operand_expr(&base_e) {
                let bv = self.alloc_temp_var();
                out.push(GeneralStmt::AssignVar { var: bv, expr: base_e });
                base_e = GeneralExpr::Var(bv);
            }
            out.extend(idx_out);
        }
        let will_meta = self.will_emit_meta(eff_line, true, h0, DIAG_NONE);
        base_e = self.spill_if_emitted(base_e, base_emitted, will_meta, out);
        idx_e = self.spill_if_emitted(idx_e, idx_emitted, will_meta, out);
        self.emit_line_if_changed(eff_line, out);
        self.emit_diag(h0, DIAG_NONE, out);
        Ok(GeneralExpr::TableGet { table: Box::new(base_e), key: Box::new(idx_e) })
    }

    /// Lower a slice of call argument expressions, spilling earlier non-pure arguments whenever a
    /// subsequent argument emits side-effecting/diagnostic statements, and spilling non-multiret
    /// arguments that emitted their own `SetLine`/`SetDiag` before the enclosing call runs.
    pub(super) fn lower_call_arg_list(
        &mut self,
        args: &[LuaAstExpr],
        prefix: Option<GeneralExpr>,
        out: &mut Vec<GeneralStmt>,
    ) -> Result<(Vec<GeneralExpr>, bool), JitMutatorError> {
        let mut lowered = Vec::with_capacity(args.len() + usize::from(prefix.is_some()));
        if let Some(p) = prefix {
            lowered.push(p);
        }
        let mut last_is_unspilled_multiret = false;
        let last_idx = args.len().saturating_sub(1);
        for (i, a) in args.iter().enumerate() {
            let mut arg_out = Vec::new();
            let mut ae = self.lower_expr(a, &mut arg_out)?;
            let emitted = !arg_out.is_empty();
            if emitted {
                let is_last_multiret = i == last_idx
                    && matches!(
                        ae,
                        GeneralExpr::Call { .. }
                            | GeneralExpr::BuiltinCall { .. }
                            | GeneralExpr::VarargFirst
                    );
                let ae_will_spill = !is_last_multiret && !is_pure_operand_expr(&ae);
                let arg_out_has_stmt = arg_out.iter().any(|s| !s.is_meta());
                for prev in &mut lowered {
                    let spill_var =
                        (ae_will_spill || arg_out_has_stmt) && matches!(prev, GeneralExpr::Var(_));
                    if !is_pure_operand_expr(prev) || spill_var {
                        let tv = self.alloc_temp_var();
                        let moved = core::mem::replace(prev, GeneralExpr::Var(tv));
                        out.push(GeneralStmt::AssignVar { var: tv, expr: moved });
                    }
                }
                out.extend(arg_out);
                if is_last_multiret {
                    last_is_unspilled_multiret = true;
                } else if ae_will_spill {
                    let tv = self.alloc_temp_var();
                    out.push(GeneralStmt::AssignVar { var: tv, expr: ae });
                    ae = GeneralExpr::Var(tv);
                }
            }
            lowered.push(ae);
        }
        Ok((lowered, last_is_unspilled_multiret))
    }

    /// Enforce Lua 5.4's `MAXUPVAL = 255` limit for a lowered sub-function in VM mode.
    pub(super) fn check_subfunc_upval_limit(
        &self,
        stmts: &[GeneralStmt],
        local_upvals: &[u32],
        param_upvals: &[(u32, u32)],
        linedefined: u32,
    ) -> Result<(), JitMutatorError> {
        if self.shared.bind_mutator_params {
            return Ok(());
        }
        let mut own = HashSet::new();
        for &u in local_upvals {
            own.insert(u);
        }
        for &(_, u) in param_upvals {
            own.insert(u);
        }
        let mut used = HashSet::new();
        collect_upvals_in_stmts(stmts, &self.shared.sub_funcs, &mut own, &mut used);
        let outer_count = used.iter().filter(|u| !own.contains(u)).count();
        if outer_count > MAX_FUNC_UPVALS {
            let where_fn = if linedefined == 0 {
                String::from("in main function")
            } else {
                format!("in function at line {linedefined}")
            };
            return Err(JitMutatorError::SyntaxError(format!(
                ":{linedefined}: too many upvalues (limit is {MAX_FUNC_UPVALS}) {where_fn}"
            )));
        }
        Ok(())
    }
}

fn collect_upvals_in_stmts(
    stmts: &[GeneralStmt],
    sub_funcs: &[GeneralFuncIr],
    own: &mut HashSet<u32>,
    used: &mut HashSet<u32>,
) {
    for s in stmts {
        match s {
            GeneralStmt::AllocUpvalCell(u) => {
                own.insert(*u);
            }
            GeneralStmt::AssignVar { expr, .. }
            | GeneralStmt::AssignBuf { expr }
            | GeneralStmt::ExprStmt(expr) => collect_upvals_in_expr(expr, sub_funcs, used),
            GeneralStmt::AssignUpval { upval, expr } => {
                used.insert(*upval);
                collect_upvals_in_expr(expr, sub_funcs, used);
            }
            GeneralStmt::TableSet { table, key, val } => {
                collect_upvals_in_expr(table, sub_funcs, used);
                collect_upvals_in_expr(key, sub_funcs, used);
                collect_upvals_in_expr(val, sub_funcs, used);
            }
            GeneralStmt::MultiAssignCall { call, targets } => {
                collect_upvals_in_expr(call, sub_funcs, used);
                for t in targets {
                    if let GeneralAssignTarget::Upval(u) = t {
                        used.insert(*u);
                    }
                }
            }
            GeneralStmt::If { cond, then_body, else_body } => {
                collect_upvals_in_expr(cond, sub_funcs, used);
                collect_upvals_in_stmts(then_body, sub_funcs, own, used);
                collect_upvals_in_stmts(else_body, sub_funcs, own, used);
            }
            GeneralStmt::While { cond, body } | GeneralStmt::RepeatUntil { body, cond } => {
                collect_upvals_in_expr(cond, sub_funcs, used);
                collect_upvals_in_stmts(body, sub_funcs, own, used);
            }
            GeneralStmt::ForRange { start, end, step, body, .. } => {
                collect_upvals_in_expr(start, sub_funcs, used);
                collect_upvals_in_expr(end, sub_funcs, used);
                collect_upvals_in_expr(step, sub_funcs, used);
                collect_upvals_in_stmts(body, sub_funcs, own, used);
            }
            GeneralStmt::ForIn { iter_arg, body, .. } => {
                collect_upvals_in_expr(iter_arg, sub_funcs, used);
                collect_upvals_in_stmts(body, sub_funcs, own, used);
            }
            GeneralStmt::Return(es) => {
                for e in es {
                    collect_upvals_in_expr(e, sub_funcs, used);
                }
            }
            GeneralStmt::TailCall { callee, args } => {
                collect_upvals_in_expr(callee, sub_funcs, used);
                for a in args {
                    collect_upvals_in_expr(a, sub_funcs, used);
                }
            }
            GeneralStmt::IfPreambleNotHydrated(b) => {
                collect_upvals_in_stmts(b, sub_funcs, own, used);
            }
            _ => {}
        }
    }
}

fn collect_upvals_in_expr(
    expr: &GeneralExpr,
    sub_funcs: &[GeneralFuncIr],
    used: &mut HashSet<u32>,
) {
    match expr {
        GeneralExpr::Upval(u) => {
            used.insert(*u);
        }
        GeneralExpr::ClosureNew { proto_id } => {
            if let Some(child) = sub_funcs.get(*proto_id as usize) {
                let mut child_own = HashSet::new();
                for &u in &child.local_upvals {
                    child_own.insert(u);
                }
                for &(_, u) in &child.param_upvals {
                    child_own.insert(u);
                }
                let mut child_used = HashSet::new();
                collect_upvals_in_stmts(&child.stmts, sub_funcs, &mut child_own, &mut child_used);
                for u in child_used {
                    if !child_own.contains(&u) {
                        used.insert(u);
                    }
                }
            }
        }
        GeneralExpr::SingleVal(i) | GeneralExpr::Unary { expr: i, .. } => {
            collect_upvals_in_expr(i, sub_funcs, used);
        }
        GeneralExpr::Binary { lhs, rhs, .. } | GeneralExpr::TableGet { table: lhs, key: rhs } => {
            collect_upvals_in_expr(lhs, sub_funcs, used);
            collect_upvals_in_expr(rhs, sub_funcs, used);
        }
        GeneralExpr::TableNew { array_items, map_items } => {
            for e in array_items {
                collect_upvals_in_expr(e, sub_funcs, used);
            }
            for (k, v) in map_items {
                collect_upvals_in_expr(k, sub_funcs, used);
                collect_upvals_in_expr(v, sub_funcs, used);
            }
        }
        GeneralExpr::Call { callee, args } => {
            collect_upvals_in_expr(callee, sub_funcs, used);
            for a in args {
                collect_upvals_in_expr(a, sub_funcs, used);
            }
        }
        GeneralExpr::BuiltinCall { args, .. } => {
            for a in args {
                collect_upvals_in_expr(a, sub_funcs, used);
            }
        }
        _ => {}
    }
}
