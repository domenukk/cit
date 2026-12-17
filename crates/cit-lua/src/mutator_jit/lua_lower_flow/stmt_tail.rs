//! `DynIntList` append, `if`/`else` branch merging, `return`, and call-statement lowering.

use crate::jit::mutator_jit::lua_lower::{LuaMutatorLowerer, SymbolState};
use crate::jit::mutator_jit::lua_parser::{LuaAstExpr, LuaAstStmt, LuaTok};
use crate::jit::mutator_jit::{JitMutatorError, MutatorExpr, MutatorStmt};

impl LuaMutatorLowerer {
    pub(in crate::mutator_jit) fn lower_int_list_push(
        &mut self,
        list_name: &str,
        item_expr: &LuaAstExpr,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        let sym_id = self.lookup_assign_symbol(list_name)?;
        let SymbolState::DynIntList { list_id, tuple_arity, str_arena_slot } =
            self.symbols[sym_id.0].state
        else {
            return Err(JitMutatorError::UnsupportedConstruct(format!(
                "table.insert or append on non-DynIntList variable '{list_name}'"
            )));
        };
        if let LuaAstExpr::TableLit(tuple_items) = item_expr {
            if tuple_items.len() < 2
                || (tuple_arity != 0 && tuple_arity != tuple_items.len())
                || str_arena_slot.is_some()
            {
                return Err(JitMutatorError::UnsupportedConstruct(format!(
                    "inconsistent or 1-element tuple arity in DynIntList '{list_name}'"
                )));
            }
            self.symbols[sym_id.0].state = SymbolState::DynIntList {
                list_id,
                tuple_arity: tuple_items.len(),
                str_arena_slot: None,
            };
            for te in tuple_items {
                let value = self.lower_expr(te)?;
                out.push(MutatorStmt::IntListPush { list_id, value });
            }
            return Ok(());
        }
        if tuple_arity > 1 {
            return Err(JitMutatorError::UnsupportedConstruct(format!(
                "scalar push into tuple DynIntList '{list_name}'"
            )));
        }
        if self.is_dyn_bytes_expr(item_expr) {
            if tuple_arity == 1 && str_arena_slot.is_none() {
                return Err(JitMutatorError::UnsupportedConstruct(format!(
                    "string push into integer DynIntList '{list_name}'"
                )));
            }
            let arena_slot = match str_arena_slot {
                Some(s) => s,
                None => self.alloc_dyn_bytes_slot(),
            };
            self.symbols[sym_id.0].state = SymbolState::DynIntList {
                list_id,
                tuple_arity: 1,
                str_arena_slot: Some(arena_slot),
            };
            let src_slot = self.eval_arg_to_distinct_dyn_slot(item_expr, arena_slot, out)?;
            let start_var = self.alloc_anon_var();
            out.push(MutatorStmt::AssignVar {
                var: start_var,
                expr: MutatorExpr::Add(
                    Box::new(MutatorExpr::DynBytesLen { slot: arena_slot }),
                    Box::new(MutatorExpr::Const(1)),
                ),
            });
            out.push(MutatorStmt::DynBytesAppendDyn { dst_slot: arena_slot, src_slot });
            let packed = MutatorExpr::BitOr(
                Box::new(MutatorExpr::Shl(
                    Box::new(MutatorExpr::Var(start_var)),
                    Box::new(MutatorExpr::Const(32)),
                )),
                Box::new(MutatorExpr::BitAnd(
                    Box::new(MutatorExpr::DynBytesLen { slot: arena_slot }),
                    Box::new(MutatorExpr::Const(0xffff_ffff)),
                )),
            );
            out.push(MutatorStmt::IntListPush { list_id, value: packed });
            return Ok(());
        }
        if str_arena_slot.is_some() {
            return Err(JitMutatorError::UnsupportedConstruct(format!(
                "integer push into string DynIntList '{list_name}'"
            )));
        }
        self.symbols[sym_id.0].state =
            SymbolState::DynIntList { list_id, tuple_arity: 1, str_arena_slot: None };
        let value = self.lower_expr(item_expr)?;
        out.push(MutatorStmt::IntListPush { list_id, value });
        Ok(())
    }

    pub(in crate::mutator_jit) fn is_len_plus_one(&self, expr: &LuaAstExpr) -> bool {
        matches!(
            expr,
            LuaAstExpr::Binary { op: LuaTok::Plus, lhs, rhs }
                if matches!(&**lhs, LuaAstExpr::Unary { op: LuaTok::Hash, expr: inner } if self.is_buf_expr(inner))
                    && matches!(**rhs, LuaAstExpr::Int(1))
        )
    }

    pub(in crate::mutator_jit) fn is_ident_len_plus_one(
        &self,
        expr: &LuaAstExpr,
        expected_name: &str,
    ) -> bool {
        matches!(
            expr,
            LuaAstExpr::Binary { op: LuaTok::Plus, lhs, rhs }
                if matches!(
                    &**lhs,
                    LuaAstExpr::Unary { op: LuaTok::Hash, expr: inner }
                        if matches!(&**inner, LuaAstExpr::Ident(n) if n == expected_name)
                ) && matches!(**rhs, LuaAstExpr::Int(1))
        )
    }

    pub(in crate::mutator_jit) fn lower_if(
        &mut self,
        cond: &LuaAstExpr,
        then_body: &[LuaAstStmt],
        else_body: &[LuaAstStmt],
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        let c = self.lower_cond_expr(cond)?;
        if !self.pending_cond_stmts.is_empty() {
            out.append(&mut self.pending_cond_stmts);
        }
        let pre_if_snap = self.snapshot_scope();
        let pre_branch = self.snapshot_branch_state();
        let pre_if_mutations = pre_branch.buf_mutation_count;

        let mut tb = Vec::new();
        for s in then_body {
            self.lower_stmt(s, &mut tb)?;
        }
        let then_branch = self.snapshot_branch_state();
        let then_mutations = then_branch.buf_mutation_count;

        self.restore_scope(pre_if_snap.clone());
        self.restore_branch_state(&pre_branch);

        let mut eb = Vec::new();
        for s in else_body {
            self.lower_stmt(s, &mut eb)?;
        }
        let else_branch = self.snapshot_branch_state();
        let else_mutations = else_branch.buf_mutation_count;

        self.restore_scope(pre_if_snap);
        let post_if_mutations = pre_if_mutations
            .saturating_add(then_mutations - pre_if_mutations)
            .saturating_add(else_mutations - pre_if_mutations);
        self.buf_mutation_count = post_if_mutations;

        let mut merged_bounds = std::collections::HashMap::new();
        for (&vid, &(lo1, hi1)) in &then_branch.var_static_bounds {
            if let Some(&(lo2, hi2)) = else_branch.var_static_bounds.get(&vid) {
                merged_bounds.insert(vid, (lo1.min(lo2), hi1.max(hi2)));
            }
        }
        self.var_static_bounds = merged_bounds;

        for idx in 0..pre_branch.symbols.len() {
            let t_sym = &then_branch.symbols[idx];
            let e_sym = &else_branch.symbols[idx];
            let mut merged = Self::merge_branch_symbol_state(
                &pre_branch.symbols[idx].name,
                &t_sym.state,
                then_mutations,
                &e_sym.state,
                else_mutations,
                post_if_mutations,
            );
            let merged_guard = if t_sym.nullable_guard_var == e_sym.nullable_guard_var {
                t_sym.nullable_guard_var
            } else {
                merged = SymbolState::Divergent(format!(
                    "variable '{}' has divergent nullable guard across if/else branches",
                    pre_branch.symbols[idx].name
                ));
                None
            };
            let merged_len_at = if t_sym.buf_len_at_mut == e_sym.buf_len_at_mut {
                t_sym.buf_len_at_mut
            } else {
                None
            };
            self.symbols[idx].state = merged;
            self.symbols[idx].nullable_guard_var = merged_guard;
            self.symbols[idx].buf_len_at_mut = merged_len_at;
        }

        out.push(MutatorStmt::If { cond: c, then_body: tb, else_body: eb });
        Ok(())
    }

    pub(in crate::mutator_jit) fn lower_return(
        &mut self,
        ret_opt: Option<&LuaAstExpr>,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        let Some(expr) = ret_opt else {
            out.push(MutatorStmt::ReturnSkipped);
            return Ok(());
        };
        match expr {
            LuaAstExpr::Nil => {
                out.push(MutatorStmt::ReturnSkipped);
                Ok(())
            }
            e if self.is_buf_expr(e) => {
                out.push(MutatorStmt::ReturnCurrent);
                Ok(())
            }
            LuaAstExpr::Ident(name) => {
                if let Some((start, end)) = self.use_slice_var(name)? {
                    self.may_resize = true;
                    out.extend([MutatorStmt::SliceBuf1 { start, end }, MutatorStmt::ReturnCurrent]);
                    self.record_buf_mutation();
                    return Ok(());
                }
                if let Some(vid) = self.single_byte_var(name)? {
                    self.may_resize = true;
                    let empty_idx = self.intern_const(Vec::new());
                    out.extend([
                        MutatorStmt::SetConstBytes { const_idx: empty_idx },
                        MutatorStmt::AppendByte { value: MutatorExpr::Var(vid) },
                        MutatorStmt::ReturnCurrent,
                    ]);
                    self.record_buf_mutation();
                    return Ok(());
                }
                if let Some(bytes) = self.extract_const_bytes(expr)? {
                    let const_idx = self.intern_const(bytes);
                    self.may_resize = true;
                    out.extend([
                        MutatorStmt::SetConstBytes { const_idx },
                        MutatorStmt::ReturnCurrent,
                    ]);
                    self.record_buf_mutation();
                    return Ok(());
                }
                if let Some(SymbolState::DynBytes { slot }) = self.symbol_state(name)?.cloned() {
                    self.may_resize = true;
                    out.extend([MutatorStmt::SetDynBytes { slot }, MutatorStmt::ReturnCurrent]);
                    self.record_buf_mutation();
                    return Ok(());
                }
                Err(JitMutatorError::UnsupportedConstruct(format!(
                    "unsupported return identifier '{name}' in Lua mutator"
                )))
            }
            other => {
                if let Some(bytes) = self.extract_const_bytes(other)? {
                    let const_idx = self.intern_const(bytes);
                    self.may_resize = true;
                    out.extend([
                        MutatorStmt::SetConstBytes { const_idx },
                        MutatorStmt::ReturnCurrent,
                    ]);
                    self.record_buf_mutation();
                    return Ok(());
                }
                if self.try_lower_buf_mutation_rhs(other, out)? {
                    out.push(MutatorStmt::ReturnCurrent);
                    return Ok(());
                }
                Err(JitMutatorError::UnsupportedConstruct(format!(
                    "unsupported return expression in Lua mutator: {other:?}"
                )))
            }
        }
    }

    pub(in crate::mutator_jit) fn lower_call_stmt(
        &mut self,
        call_expr: &LuaAstExpr,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        if self.try_inline_local_func_stmt(call_expr, out)? {
            return Ok(());
        }
        let (name, args) = self.resolve_call(call_expr)?;
        match name.as_str() {
            "error" => {
                let msg_bytes = match args.first() {
                    Some(a) => self.extract_const_bytes(a)?,
                    None => None,
                };
                let msg = msg_bytes.map_or_else(
                    || String::from("lua mutator error()"),
                    |b| String::from_utf8_lossy(&b).into_owned(),
                );
                let error_idx = self.intern_error(msg);
                out.push(MutatorStmt::RaiseError { error_idx });
                Ok(())
            }
            "assert" if !args.is_empty() => {
                let cond = self.lower_cond_expr(&args[0])?;
                let msg_bytes = match args.get(1) {
                    Some(a) => self.extract_const_bytes(a)?,
                    None => None,
                };
                let msg = msg_bytes.map_or_else(
                    || String::from("assertion failed!"),
                    |b| String::from_utf8_lossy(&b).into_owned(),
                );
                let error_idx = self.intern_error(msg);
                out.push(MutatorStmt::If {
                    cond,
                    then_body: Vec::new(),
                    else_body: vec![MutatorStmt::RaiseError { error_idx }],
                });
                Ok(())
            }
            "table.insert" if args.len() == 2 => {
                if self.is_buf_expr(&args[0]) {
                    let value = self.lower_expr(&args[1])?;
                    self.may_resize = true;
                    out.push(MutatorStmt::AppendByte { value });
                    self.record_buf_mutation();
                    return Ok(());
                }
                if let LuaAstExpr::Ident(list_name) = &args[0] {
                    return self.lower_int_list_push(list_name, &args[1], out);
                }
                Err(JitMutatorError::UnsupportedConstruct(format!(
                    "unsupported table.insert target: {:?}",
                    args[0]
                )))
            }
            "math.randomseed" => Ok(()),
            _ => {
                if self.try_lower_state_set_bytes_stmt(&name, &args, out)? {
                    return Ok(());
                }
                if let Some(st_expr) = self.try_lower_state_op_call(&name, &args)? {
                    let var = self.alloc_anon_var();
                    out.push(MutatorStmt::AssignVar { var, expr: st_expr });
                    return Ok(());
                }
                if self.try_lower_buf_mutation_rhs(call_expr, out)? {
                    return Ok(());
                }
                Err(JitMutatorError::UnsupportedConstruct(format!(
                    "unsupported call statement '{name}' in Lua mutator"
                )))
            }
        }
    }
}
