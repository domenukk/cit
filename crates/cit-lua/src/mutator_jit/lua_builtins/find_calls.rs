//! `string.find`, structural `luafl.find_*`, and single-decode `u64_leb128` local/assign lowering.

use super::super::lua_lower::{LuaMutatorLowerer, ScalarKind, SliceVarBinding, SymbolState};
use super::super::lua_parser::LuaAstExpr;
use super::super::{JitMutatorError, MutatorExpr, MutatorStmt};

impl LuaMutatorLowerer {
    pub(in crate::mutator_jit) fn can_str_find_haystack(
        &self,
        expr: &LuaAstExpr,
    ) -> Result<bool, JitMutatorError> {
        if self.is_buf_expr(expr) {
            return Ok(true);
        }
        if let LuaAstExpr::Ident(name) = expr {
            return Ok(matches!(
                self.symbol_state(name)?,
                Some(
                    SymbolState::DynBytes { .. }
                        | SymbolState::ConstString { slot: Some(_), .. }
                        | SymbolState::Slice(SliceVarBinding { dyn_slot: Some(_), .. })
                )
            ));
        }
        Ok(self.is_dyn_bytes_expr(expr))
    }

    pub(in crate::mutator_jit) fn resolve_str_find_haystack_slot(
        &mut self,
        expr: &LuaAstExpr,
        mut out: Option<&mut Vec<MutatorStmt>>,
    ) -> Result<Option<u32>, JitMutatorError> {
        if self.is_buf_expr(expr) {
            return Ok(None);
        }
        if let LuaAstExpr::Ident(name) = expr {
            if let Some(
                &SymbolState::DynBytes { slot }
                | &SymbolState::ConstString { slot: Some(slot), .. }
                | &SymbolState::Slice(SliceVarBinding { dyn_slot: Some(slot), .. }),
            ) = self.symbol_state(name)?
            {
                return Ok(Some(slot));
            }
        }
        if self.is_dyn_bytes_expr(expr) {
            let slot = self.alloc_dyn_bytes_slot();
            if let Some(ref mut stmts) = out {
                self.lower_dyn_bytes_into(slot, expr, stmts)?;
            } else {
                let mut tmp = Vec::new();
                self.lower_dyn_bytes_into(slot, expr, &mut tmp)?;
                self.pending_cond_stmts.extend(tmp);
            }
            return Ok(Some(slot));
        }
        Err(JitMutatorError::UnsupportedConstruct(format!(
            "unsupported string.find haystack expression: {expr:?}"
        )))
    }

    pub(in crate::mutator_jit) fn try_lower_str_find_local(
        &mut self,
        names: &[String],
        init: &LuaAstExpr,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<bool, JitMutatorError> {
        let max_lhs = 2 + super::super::lua_pattern::MAX_PATTERN_CAPS;
        if names.is_empty() || names.len() > max_lhs || !matches!(init, LuaAstExpr::Call { .. }) {
            return Ok(false);
        }
        let Ok((cname, cargs)) = self.resolve_call(init) else {
            return Ok(false);
        };
        if self.try_lower_bit_stream_local(&cname, &cargs, names, out)? {
            return Ok(true);
        }
        if (cname == "luafl.u64_leb128" || cname == "boajit.u64_leb128")
            && !cargs.is_empty()
            && names.len() <= 2
            && self.can_str_find_haystack(&cargs[0])?
        {
            let val_expr = self.lower_u64_leb128_call(
                &cargs,
                super::super::lua_intrinsics::FIND_MODE_U64_LEB128_VAL,
            )?;
            self.flush_pending_stmts(out);
            let v_vid = self.bind_fresh_local_var(&names[0]);
            out.push(MutatorStmt::AssignVar { var: v_vid, expr: val_expr });
            if let Some(next_name) = names.get(1) {
                let next_expr = MutatorExpr::BufFind {
                    haystack_dyn_slot: None,
                    needle_is_dyn: false,
                    needle_idx: super::super::lua_intrinsics::FIND_MODE_U64_LEB128_LAST_NEXT << 24,
                    init: Box::new(MutatorExpr::Const(0)),
                    plain: true,
                    cap_slot: None,
                };
                let n_vid = self.bind_fresh_local_var(next_name);
                out.push(MutatorStmt::AssignVar { var: n_vid, expr: next_expr });
            }
            return Ok(true);
        }
        let is_std_find = (cname == "string.find" || cname == "buf:find") && cargs.len() >= 2;
        let is_intrinsic_find = (cname == "luafl.find_random" && cargs.len() >= 2)
            || (cname == "luafl.find_balanced" && cargs.len() >= 3)
            || (cname == "luafl.find_top_level" && cargs.len() >= 2 && names.len() <= 2);
        if (!is_std_find && !is_intrinsic_find) || !self.can_str_find_haystack(&cargs[0])? {
            return Ok(false);
        }
        let (base_cap_slot, cap_slot) = if names.len() >= 3 {
            let cap_count = (names.len() - 2) as u32;
            let base = self.next_dyn_bytes;
            self.next_dyn_bytes = self.next_dyn_bytes.saturating_add(cap_count);
            (base, Some((cap_count << 16) | (base & 0xffff)))
        } else {
            (0, None)
        };
        let find_expr = if is_std_find {
            self.emit_buf_find_expr(&cargs, cap_slot, out)?
        } else {
            self.emit_intrinsic_find_expr(&cname, &cargs, cap_slot, Some(out))?
        };
        let packed_var = self.alloc_anon_var();
        self.flush_pending_stmts(out);
        out.push(MutatorStmt::AssignVar { var: packed_var, expr: find_expr });
        let guard_vid = self.alloc_anon_var();
        let s_expr = MutatorExpr::Ushr(
            Box::new(MutatorExpr::Var(packed_var)),
            Box::new(MutatorExpr::Const(32)),
        );
        out.push(MutatorStmt::AssignVar { var: guard_vid, expr: s_expr });
        let s_vid = self.bind_fresh_local_var_kind(&names[0], ScalarKind::NullablePosInt);
        out.push(MutatorStmt::AssignVar { var: s_vid, expr: MutatorExpr::Var(guard_vid) });
        if let Some(e_name) = names.get(1) {
            let e_expr = MutatorExpr::BitAnd(
                Box::new(MutatorExpr::Var(packed_var)),
                Box::new(MutatorExpr::Const(0xffff_ffff)),
            );
            let e_vid = self.bind_fresh_local_var_kind(e_name, ScalarKind::NullablePosInt);
            if let Some(&e_sym) = self.scope.get(e_name) {
                self.symbols[e_sym.0].nullable_guard_var = Some(guard_vid);
            }
            out.push(MutatorStmt::AssignVar { var: e_vid, expr: e_expr });
        }
        for (k, c_name) in names.iter().skip(2).enumerate() {
            let sym_id = self
                .declare_symbol(c_name, SymbolState::DynBytes { slot: base_cap_slot + k as u32 });
            self.symbols[sym_id.0].nullable_guard_var = Some(guard_vid);
        }
        Ok(true)
    }

    pub(in crate::mutator_jit) fn try_lower_str_find_assign(
        &mut self,
        targets: &[LuaAstExpr],
        rhs: &LuaAstExpr,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<bool, JitMutatorError> {
        if targets.is_empty() || targets.len() > 2 || !matches!(rhs, LuaAstExpr::Call { .. }) {
            return Ok(false);
        }
        let Ok((cname, cargs)) = self.resolve_call(rhs) else {
            return Ok(false);
        };
        if self.try_lower_bit_stream_assign(&cname, &cargs, targets, out)? {
            return Ok(true);
        }
        if (cname == "luafl.u64_leb128" || cname == "boajit.u64_leb128")
            && !cargs.is_empty()
            && self.can_str_find_haystack(&cargs[0])?
        {
            let val_expr = self.lower_u64_leb128_call(
                &cargs,
                super::super::lua_intrinsics::FIND_MODE_U64_LEB128_VAL,
            )?;
            self.flush_pending_stmts(out);
            let LuaAstExpr::Ident(v_name) = &targets[0] else {
                return Err(JitMutatorError::UnsupportedConstruct(String::from(
                    "non-identifier target in luafl.u64_leb128 assignment",
                )));
            };
            let v_sym = self.lookup_assign_symbol(v_name)?;
            self.assign_symbol_scalar_kind(v_sym, val_expr, ScalarKind::Int, out)?;
            if let Some(t1) = targets.get(1) {
                let LuaAstExpr::Ident(n_name) = t1 else {
                    return Err(JitMutatorError::UnsupportedConstruct(String::from(
                        "non-identifier target in luafl.u64_leb128 assignment",
                    )));
                };
                let next_expr = MutatorExpr::BufFind {
                    haystack_dyn_slot: None,
                    needle_is_dyn: false,
                    needle_idx: super::super::lua_intrinsics::FIND_MODE_U64_LEB128_LAST_NEXT << 24,
                    init: Box::new(MutatorExpr::Const(0)),
                    plain: true,
                    cap_slot: None,
                };
                let n_sym = self.lookup_assign_symbol(n_name)?;
                self.assign_symbol_scalar_kind(n_sym, next_expr, ScalarKind::Int, out)?;
            }
            return Ok(true);
        }
        let is_std_find = (cname == "string.find" || cname == "buf:find") && cargs.len() >= 2;
        let is_intrinsic_find = (cname == "luafl.find_random" && cargs.len() >= 2)
            || (cname == "luafl.find_balanced" && cargs.len() >= 3)
            || (cname == "luafl.find_top_level" && cargs.len() >= 2);
        if (!is_std_find && !is_intrinsic_find) || !self.can_str_find_haystack(&cargs[0])? {
            return Ok(false);
        }
        let find_expr = if is_std_find {
            self.emit_buf_find_expr(&cargs, None, out)?
        } else {
            self.emit_intrinsic_find_expr(&cname, &cargs, None, Some(out))?
        };
        let packed_var = self.alloc_anon_var();
        self.flush_pending_stmts(out);
        out.push(MutatorStmt::AssignVar { var: packed_var, expr: find_expr });
        let guard_vid = self.alloc_anon_var();
        let s_expr = MutatorExpr::Ushr(
            Box::new(MutatorExpr::Var(packed_var)),
            Box::new(MutatorExpr::Const(32)),
        );
        out.push(MutatorStmt::AssignVar { var: guard_vid, expr: s_expr });
        let LuaAstExpr::Ident(s_name) = &targets[0] else {
            return Err(JitMutatorError::UnsupportedConstruct(String::from(
                "non-identifier target in string.find assignment",
            )));
        };
        let s_sym = self.lookup_assign_symbol(s_name)?;
        self.assign_symbol_scalar_kind(
            s_sym,
            MutatorExpr::Var(guard_vid),
            ScalarKind::NullablePosInt,
            out,
        )?;
        if let Some(t1) = targets.get(1) {
            let LuaAstExpr::Ident(e_name) = t1 else {
                return Err(JitMutatorError::UnsupportedConstruct(String::from(
                    "non-identifier target in string.find assignment",
                )));
            };
            let e_expr = MutatorExpr::BitAnd(
                Box::new(MutatorExpr::Var(packed_var)),
                Box::new(MutatorExpr::Const(0xffff_ffff)),
            );
            let e_sym = self.lookup_assign_symbol(e_name)?;
            self.assign_symbol_scalar_kind(e_sym, e_expr, ScalarKind::NullablePosInt, out)?;
            self.symbols[e_sym.0].nullable_guard_var = Some(guard_vid);
        }
        Ok(true)
    }

    pub(in crate::mutator_jit) fn emit_buf_find_expr(
        &mut self,
        args: &[LuaAstExpr],
        cap_slot: Option<u32>,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<MutatorExpr, JitMutatorError> {
        let haystack_dyn_slot = self.resolve_str_find_haystack_slot(&args[0], Some(out))?;
        let (needle_is_dyn, needle_idx) = if let Some(bytes) = self.extract_const_bytes(&args[1])? {
            (false, self.intern_const(bytes))
        } else if let LuaAstExpr::Ident(pname) = &args[1] {
            if let Some(SymbolState::DynBytes { slot }) = self.symbol_state(pname)?.cloned() {
                (true, slot)
            } else {
                return Err(JitMutatorError::UnsupportedConstruct(format!(
                    "unsupported string.find pattern variable '{pname}'"
                )));
            }
        } else if self.is_dyn_bytes_expr(&args[1]) {
            let slot = self.alloc_dyn_bytes_slot();
            self.lower_dyn_bytes_into(slot, &args[1], out)?;
            (true, slot)
        } else {
            return Err(JitMutatorError::UnsupportedConstruct(format!(
                "unsupported string.find pattern expression: {:?}",
                args[1]
            )));
        };
        let init_1based = match args.get(2) {
            Some(ia) => self.lower_expr(ia)?,
            None => MutatorExpr::Const(1),
        };
        let plain = match args.get(3) {
            None | Some(LuaAstExpr::Nil) => false,
            Some(LuaAstExpr::Bool(b)) => *b,
            Some(LuaAstExpr::Int(_) | LuaAstExpr::Float(_) | LuaAstExpr::Str(_)) => true,
            Some(_) => {
                return Err(JitMutatorError::UnsupportedConstruct(String::from(
                    "dynamic plain argument in string.find requires general tier",
                )));
            }
        };
        Ok(MutatorExpr::BufFind {
            haystack_dyn_slot,
            needle_is_dyn,
            needle_idx,
            init: Box::new(init_1based),
            plain,
            cap_slot,
        })
    }
}
