//! `DynBytes` expression classification and piece-append lowering for [`LuaMutatorLowerer`].

use crate::jit::mutator_jit::lua_builtins::flatten_concat;
use crate::jit::mutator_jit::lua_lower::{LuaMutatorLowerer, ScalarKind, SymbolState};
use crate::jit::mutator_jit::lua_parser::{LuaAstExpr, LuaTok};
use crate::jit::mutator_jit::{JitMutatorError, MutatorExpr, MutatorStmt};

impl LuaMutatorLowerer {
    pub(in crate::mutator_jit) fn is_dyn_bytes_expr(&self, expr: &LuaAstExpr) -> bool {
        match expr {
            LuaAstExpr::Str(_) => true,
            LuaAstExpr::Ident(name) => {
                self.is_buf_expr(expr)
                    || matches!(
                        self.symbol_state(name),
                        Ok(Some(
                            SymbolState::ConstString { .. }
                                | SymbolState::DynBytes { .. }
                                | SymbolState::Slice(_)
                                | SymbolState::SingleByte { .. }
                        ))
                    )
            }
            LuaAstExpr::Binary { op: LuaTok::Concat, .. } => true,
            LuaAstExpr::Binary { op: LuaTok::KwOr, lhs, rhs } => match &**lhs {
                LuaAstExpr::Binary { op: LuaTok::KwAnd, rhs: then_e, .. } => {
                    self.is_dyn_bytes_expr(then_e) && self.is_dyn_bytes_expr(rhs)
                }
                _ => self.is_dyn_bytes_expr(lhs) && self.is_dyn_bytes_expr(rhs),
            },
            LuaAstExpr::Index(base, idx_ast) => {
                let LuaAstExpr::Ident(tname) = &**base else {
                    return false;
                };
                match self.symbol_state(tname) {
                    Ok(Some(
                        SymbolState::ConstStrPool(_)
                        | SymbolState::DynStrTuple { .. }
                        | SymbolState::DynIntList { str_arena_slot: Some(_), .. },
                    )) => true,
                    Ok(Some(SymbolState::ConstPatternChoicePair(_))) => {
                        matches!(**idx_ast, LuaAstExpr::Int(1))
                    }
                    _ => false,
                }
            }
            LuaAstExpr::Call { .. } => {
                let Ok((cname, cargs)) = self.resolve_call(expr) else {
                    return false;
                };
                match cname.as_str() {
                    "luafl.splice" | "boajit.splice" => {
                        cargs.len() == 4 && self.is_buf_expr(&cargs[0])
                    }
                    "luafl.patch" | "boajit.patch" => {
                        cargs.len() == 3 && self.is_buf_expr(&cargs[0])
                    }
                    "string.gsub" | "buf:gsub" => cargs.len() >= 3,
                    "string.sub" | "buf:sub" | "string.format" | "buf:format" | "string.char"
                    | "string.pack" | "tostring" | "luafl.pack_u16_be" | "luafl.pack_u16_le"
                    | "luafl.pack_u24_be" | "luafl.pack_u24_le" | "luafl.pack_u32_be"
                    | "luafl.pack_u32_le" | "luafl.pack_u64_be" | "luafl.pack_u64_le"
                    | "boajit.pack_u16_be" | "boajit.pack_u16_le" | "boajit.pack_u24_be"
                    | "boajit.pack_u24_le" | "boajit.pack_u32_be" | "boajit.pack_u32_le"
                    | "boajit.pack_u64_be" | "boajit.pack_u64_le" | "luafl.pack_leb128"
                    | "boajit.pack_leb128" | "luafl.donor_slice" | "boajit.donor_slice"
                    | "luafl.rand_bytes" | "boajit.rand_bytes" | "string.rep" | "buf:rep"
                    | "string.reverse" | "buf:reverse" | "string.upper" | "buf:upper"
                    | "string.lower" | "buf:lower" => true,
                    "luafl.havoc"
                    | "boajit.havoc"
                    | "luafl.kraft_lengths"
                    | "boajit.kraft_lengths"
                    | "luafl.tc_get_str"
                    | "boajit.tc_get_str"
                    | "luafl.meta_get_str"
                    | "boajit.meta_get_str" => !cargs.is_empty(),
                    "luafl.tc_get"
                    | "boajit.tc_get"
                    | "luafl.meta_get"
                    | "boajit.meta_get"
                    | "luafl.tc_set"
                    | "boajit.tc_set"
                    | "luafl.meta_set"
                    | "boajit.meta_set"
                    | "luafl.tc_set_str"
                    | "boajit.tc_set_str"
                    | "luafl.meta_set_str"
                    | "boajit.meta_set_str" => {
                        cargs.len() >= 2 && self.is_dyn_bytes_expr(&cargs[1])
                    }
                    "table.concat" => !cargs.is_empty() && cargs.len() <= 2,
                    _ => self.is_dyn_bytes_func_call(expr),
                }
            }
            _ => false,
        }
    }

    fn dyn_expr_may_be_nil(&self, expr: &LuaAstExpr) -> bool {
        match expr {
            LuaAstExpr::Index(_, _) => true,
            LuaAstExpr::Ident(n) => self.symbol_nullable_guard_var(n).is_some(),
            LuaAstExpr::Unary { op: LuaTok::LParen, expr: inner } => {
                self.dyn_expr_may_be_nil(inner)
            }
            _ => false,
        }
    }

    fn ast_expr_refs_dyn_slot(&self, expr: &LuaAstExpr, target_slot: u32) -> bool {
        match expr {
            LuaAstExpr::Ident(name) => matches!(
                self.symbol_state(name),
                Ok(Some(
                    SymbolState::DynBytes { slot } | SymbolState::ConstString { slot: Some(slot), .. }
                )) if *slot == target_slot
            ),
            LuaAstExpr::Unary { expr: inner, .. } | LuaAstExpr::Field(inner, _) => {
                self.ast_expr_refs_dyn_slot(inner, target_slot)
            }
            LuaAstExpr::Binary { lhs, rhs, .. } | LuaAstExpr::Index(lhs, rhs) => {
                self.ast_expr_refs_dyn_slot(lhs, target_slot)
                    || self.ast_expr_refs_dyn_slot(rhs, target_slot)
            }
            LuaAstExpr::Call { callee, args, .. } => {
                self.ast_expr_refs_dyn_slot(callee, target_slot)
                    || args.iter().any(|a| self.ast_expr_refs_dyn_slot(a, target_slot))
            }
            _ => false,
        }
    }

    fn try_lower_dyn_bytes_or(
        &mut self,
        dst_slot: u32,
        lhs: &LuaAstExpr,
        rhs: &LuaAstExpr,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<bool, JitMutatorError> {
        if let LuaAstExpr::Binary { op: LuaTok::KwAnd, lhs: cond_ast, rhs: then_ast } = lhs {
            if !self.dyn_expr_may_be_nil(then_ast)
                && self.is_dyn_bytes_expr(then_ast)
                && self.is_dyn_bytes_expr(rhs)
            {
                let cond = self.lower_cond_expr(cond_ast)?;
                if !self.pending_cond_stmts.is_empty() {
                    out.append(&mut self.pending_cond_stmts);
                }
                let (mut then_body, mut else_body) = (Vec::new(), Vec::new());
                self.lower_dyn_bytes_into(dst_slot, then_ast, &mut then_body)?;
                self.lower_dyn_bytes_into(dst_slot, rhs, &mut else_body)?;
                out.push(MutatorStmt::If { cond, then_body, else_body });
                return Ok(true);
            }
        }
        if self.is_dyn_bytes_expr(lhs) && self.is_dyn_bytes_expr(rhs) {
            if let LuaAstExpr::Ident(lname) = lhs {
                if let Some(guard_vid) = self.symbol_nullable_guard_var(lname) {
                    let (mut then_body, mut else_body) = (Vec::new(), Vec::new());
                    self.lower_dyn_bytes_into(dst_slot, lhs, &mut then_body)?;
                    self.lower_dyn_bytes_into(dst_slot, rhs, &mut else_body)?;
                    out.push(MutatorStmt::If {
                        cond: MutatorExpr::Var(guard_vid),
                        then_body,
                        else_body,
                    });
                    return Ok(true);
                }
            }
            if matches!(lhs, LuaAstExpr::Index(_, _)) {
                return Err(JitMutatorError::UnsupportedConstruct(String::from(
                    "nullable table index on LHS of string 'or' requires general tier",
                )));
            }
            self.lower_dyn_bytes_into(dst_slot, lhs, out)?;
            return Ok(true);
        }
        Ok(false)
    }

    pub(in crate::mutator_jit) fn lower_dyn_bytes_into(
        &mut self,
        dst_slot: u32,
        expr: &LuaAstExpr,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        if let LuaAstExpr::Binary { op: LuaTok::KwOr, lhs, rhs } = expr {
            if self.try_lower_dyn_bytes_or(dst_slot, lhs, rhs, out)? {
                return Ok(());
            }
        }
        if let LuaAstExpr::Call { .. } = expr {
            if self.try_lower_inlined_dyn_bytes_func_call(expr, dst_slot, out)? {
                return Ok(());
            }
            let (cname, cargs) = self.resolve_call(expr)?;
            if self.try_lower_havoc_kraft_or_state_bytes_into(dst_slot, &cname, &cargs, out)? {
                return Ok(());
            }
            match cname.as_str() {
                "luafl.splice" | "boajit.splice"
                    if cargs.len() == 4 && self.is_buf_expr(&cargs[0]) =>
                {
                    let offset = self.lower_scalar_arg_with_stmts(&cargs[1], out)?;
                    let delete_len = self.lower_scalar_arg_with_stmts(&cargs[2], out)?;
                    let rep_slot = self.eval_arg_to_distinct_dyn_slot(&cargs[3], dst_slot, out)?;
                    out.push(MutatorStmt::DynBytesSpliceFromBuf {
                        dst_slot,
                        offset,
                        delete_len,
                        rep_slot,
                    });
                    return Ok(());
                }
                "luafl.patch" | "boajit.patch"
                    if cargs.len() == 3 && self.is_buf_expr(&cargs[0]) =>
                {
                    let offset = self.lower_scalar_arg_with_stmts(&cargs[1], out)?;
                    let rep_slot = self.eval_arg_to_distinct_dyn_slot(&cargs[2], dst_slot, out)?;
                    out.push(MutatorStmt::DynBytesPatchFromBuf { dst_slot, offset, rep_slot });
                    return Ok(());
                }
                "string.gsub" | "buf:gsub" if cargs.len() >= 3 => {
                    let src_slot = self.eval_arg_to_distinct_dyn_slot(&cargs[0], dst_slot, out)?;
                    let needle_slot =
                        self.eval_arg_to_distinct_dyn_slot(&cargs[1], dst_slot, out)?;
                    let repl_slot = self.eval_arg_to_distinct_dyn_slot(&cargs[2], dst_slot, out)?;
                    out.push(MutatorStmt::DynBytesGsubPlain {
                        dst_slot,
                        src_slot,
                        needle_slot,
                        repl_slot,
                    });
                    return Ok(());
                }
                _ => {}
            }
        }
        let target_slot = if self.ast_expr_refs_dyn_slot(expr, dst_slot) {
            self.alloc_dyn_bytes_slot()
        } else {
            dst_slot
        };
        out.push(MutatorStmt::DynBytesClear { slot: target_slot });
        let mut parts = Vec::new();
        flatten_concat(expr, &mut parts);
        for part in parts {
            self.lower_dyn_bytes_append_piece(target_slot, part, out)?;
        }
        if target_slot != dst_slot {
            out.push(MutatorStmt::DynBytesClear { slot: dst_slot });
            out.push(MutatorStmt::DynBytesAppendDyn { dst_slot, src_slot: target_slot });
        }
        Ok(())
    }

    pub(in crate::mutator_jit) fn eval_arg_to_distinct_dyn_slot(
        &mut self,
        arg: &LuaAstExpr,
        avoid_slot: u32,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<u32, JitMutatorError> {
        if let LuaAstExpr::Ident(name) = arg {
            if let Some(SymbolState::DynBytes { slot }) = self.symbol_state(name)?.cloned() {
                if slot != avoid_slot {
                    return Ok(slot);
                }
            }
        }
        let slot = self.alloc_dyn_bytes_slot();
        self.lower_dyn_bytes_into(slot, arg, out)?;
        Ok(slot)
    }

    fn try_append_ident_dyn_bytes(
        &mut self,
        dst_slot: u32,
        name: &str,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<bool, JitMutatorError> {
        match self.symbol_state(name)?.cloned() {
            Some(SymbolState::DynBytes { slot }) => {
                out.push(MutatorStmt::DynBytesAppendDyn { dst_slot, src_slot: slot });
                Ok(true)
            }
            Some(SymbolState::SingleByte { var }) => {
                out.push(MutatorStmt::DynBytesAppendByte {
                    slot: dst_slot,
                    value: MutatorExpr::Var(var),
                });
                Ok(true)
            }
            Some(SymbolState::Slice(_)) => {
                if let Some((start, end)) = self.use_slice_var(name)? {
                    out.push(MutatorStmt::DynBytesAppendBufSub1 { slot: dst_slot, start, end });
                    return Ok(true);
                }
                Ok(false)
            }
            Some(SymbolState::Scalar { var, kind }) => {
                if matches!(kind, ScalarKind::Bool | ScalarKind::AlwaysNil | ScalarKind::Ambiguous)
                {
                    return Err(JitMutatorError::UnsupportedConstruct(String::from(
                        "boolean or nullable scalar in string concatenation requires general tier",
                    )));
                }
                out.push(MutatorStmt::DynBytesAppendIntDec {
                    slot: dst_slot,
                    value: MutatorExpr::Var(var),
                });
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    pub(in crate::mutator_jit) fn lower_dyn_bytes_append_piece(
        &mut self,
        dst_slot: u32,
        piece: &LuaAstExpr,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        if let Some(bytes) = self.extract_const_bytes(piece)? {
            if !bytes.is_empty() {
                let const_idx = self.intern_const(bytes);
                out.push(MutatorStmt::DynBytesAppendConst { slot: dst_slot, const_idx });
            }
            return Ok(());
        }
        if let LuaAstExpr::Binary { op: LuaTok::Concat, lhs, rhs } = piece {
            self.lower_dyn_bytes_append_piece(dst_slot, lhs, out)?;
            return self.lower_dyn_bytes_append_piece(dst_slot, rhs, out);
        }
        if let LuaAstExpr::Binary { op: LuaTok::KwOr, lhs, rhs } = piece {
            if let LuaAstExpr::Binary { op: LuaTok::KwAnd, lhs: cond_ast, rhs: then_ast } = &**lhs {
                if !self.dyn_expr_may_be_nil(then_ast)
                    && self.is_dyn_bytes_expr(then_ast)
                    && self.is_dyn_bytes_expr(rhs)
                {
                    let cond = self.lower_cond_expr(cond_ast)?;
                    out.append(&mut self.pending_cond_stmts);
                    let (mut then_body, mut else_body) = (Vec::new(), Vec::new());
                    self.lower_dyn_bytes_append_piece(dst_slot, then_ast, &mut then_body)?;
                    self.lower_dyn_bytes_append_piece(dst_slot, rhs, &mut else_body)?;
                    out.push(MutatorStmt::If { cond, then_body, else_body });
                    return Ok(());
                }
            }
            let (mut then_body, mut else_body) = (Vec::new(), Vec::new());
            if let LuaAstExpr::Ident(lname) = &**lhs {
                if let Some(guard_vid) = self.symbol_nullable_guard_var(lname) {
                    self.lower_dyn_bytes_append_piece(dst_slot, lhs, &mut then_body)?;
                    self.lower_dyn_bytes_append_piece(dst_slot, rhs, &mut else_body)?;
                    out.push(MutatorStmt::If {
                        cond: MutatorExpr::Var(guard_vid),
                        then_body,
                        else_body,
                    });
                    return Ok(());
                }
            }
            if matches!(**lhs, LuaAstExpr::Index(_, _)) {
                return Err(JitMutatorError::UnsupportedConstruct(String::from(
                    "nullable table index on LHS of string 'or' requires general tier",
                )));
            }
            if self.is_dyn_bytes_expr(lhs) {
                return self.lower_dyn_bytes_append_piece(dst_slot, lhs, out);
            }
        }
        if self.is_buf_expr(piece) {
            out.push(MutatorStmt::DynBytesAppendBufSub1 {
                slot: dst_slot,
                start: MutatorExpr::Const(1),
                end: MutatorExpr::Const(-1),
            });
            return Ok(());
        }
        if let LuaAstExpr::Ident(name) = piece {
            if self.try_append_ident_dyn_bytes(dst_slot, name, out)? {
                return Ok(());
            }
        }
        if let LuaAstExpr::Int(v) = piece {
            let const_idx = self.intern_const(v.to_string().into_bytes());
            out.push(MutatorStmt::DynBytesAppendConst { slot: dst_slot, const_idx });
            return Ok(());
        }
        if let LuaAstExpr::Index(base, idx_ast) = piece {
            if self.try_lower_dyn_bytes_index_append(dst_slot, base, idx_ast, out)? {
                return Ok(());
            }
        }
        if let LuaAstExpr::Call { .. } = piece {
            if self.try_lower_dyn_bytes_call_append(dst_slot, piece, out)? {
                return Ok(());
            }
        }
        if let Ok(value) = self.lower_expr(piece) {
            self.flush_pending_stmts(out);
            out.push(MutatorStmt::DynBytesAppendIntDec { slot: dst_slot, value });
            return Ok(());
        }
        Err(JitMutatorError::UnsupportedConstruct(format!(
            "unsupported dynamic byte piece in Lua mutator: {piece:?}"
        )))
    }

    fn try_lower_dyn_bytes_call_append(
        &mut self,
        dst_slot: u32,
        piece: &LuaAstExpr,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<bool, JitMutatorError> {
        let (cname, cargs) = self.resolve_call(piece)?;
        match cname.as_str() {
            "string.sub" | "buf:sub" if cargs.len() >= 2 => {
                let start = self.lower_expr(&cargs[1])?;
                let end = match cargs.get(2) {
                    Some(ea) => self.lower_expr(ea)?,
                    None => MutatorExpr::Const(-1),
                };
                self.flush_pending_stmts(out);
                if self.is_buf_expr(&cargs[0]) {
                    out.push(MutatorStmt::DynBytesAppendBufSub1 { slot: dst_slot, start, end });
                } else {
                    let src_slot = self.eval_arg_to_distinct_dyn_slot(&cargs[0], dst_slot, out)?;
                    out.push(MutatorStmt::DynBytesAppendDynSub1 { dst_slot, src_slot, start, end });
                }
                Ok(true)
            }
            "string.format" | "buf:format" if !cargs.is_empty() => {
                self.lower_string_format_append(dst_slot, &cargs, out)?;
                Ok(true)
            }
            "string.pack" if cargs.len() >= 2 => {
                self.lower_string_pack_append(dst_slot, &cargs, out)?;
                Ok(true)
            }
            "string.rep" | "buf:rep" if cargs.len() >= 2 && cargs.len() <= 3 => {
                self.lower_string_rep_append(dst_slot, &cargs, out)?;
                Ok(true)
            }
            "string.reverse" | "buf:reverse" if cargs.len() == 1 => {
                self.lower_string_reverse_append(dst_slot, &cargs[0], out)?;
                Ok(true)
            }
            "string.upper" | "buf:upper" | "string.lower" | "buf:lower" if cargs.len() == 1 => {
                self.lower_string_case_append(dst_slot, &cargs[0], cname.ends_with("upper"), out)?;
                Ok(true)
            }
            "string.char" if !cargs.is_empty() => {
                for arg in &cargs {
                    let value = self.lower_checked_char_byte_expr(arg)?;
                    self.flush_pending_stmts(out);
                    out.push(MutatorStmt::DynBytesAppendByte { slot: dst_slot, value });
                }
                Ok(true)
            }
            "luafl.pack_u16_be" | "boajit.pack_u16_be" | "luafl.pack_u16_le"
            | "boajit.pack_u16_le" | "luafl.pack_u24_be" | "boajit.pack_u24_be"
            | "luafl.pack_u24_le" | "boajit.pack_u24_le" | "luafl.pack_u32_be"
            | "boajit.pack_u32_be" | "luafl.pack_u32_le" | "boajit.pack_u32_le"
            | "luafl.pack_u64_be" | "boajit.pack_u64_be" | "luafl.pack_u64_le"
            | "boajit.pack_u64_le"
                if cargs.len() == 1 =>
            {
                self.lower_dyn_bytes_pack_int_append(dst_slot, &cname, &cargs[0], out)?;
                Ok(true)
            }
            "tostring" if cargs.len() == 1 => {
                self.lower_tostring_append(dst_slot, &cargs[0], out)?;
                Ok(true)
            }
            "luafl.pack_leb128" | "boajit.pack_leb128" if cargs.len() == 1 => {
                self.lower_pack_leb128_append(dst_slot, &cargs[0], out)?;
                Ok(true)
            }
            "luafl.donor_slice" | "boajit.donor_slice" if cargs.len() == 1 => {
                let max_len = self.lower_expr(&cargs[0])?;
                self.flush_pending_stmts(out);
                out.push(MutatorStmt::DynBytesAppendDonorSlice { slot: dst_slot, max_len });
                Ok(true)
            }
            "luafl.rand_bytes" | "boajit.rand_bytes" if cargs.len() == 1 => {
                let len = self.lower_expr(&cargs[0])?;
                self.flush_pending_stmts(out);
                out.push(MutatorStmt::DynBytesAppendRandBytes { slot: dst_slot, len });
                Ok(true)
            }
            "table.concat" if !cargs.is_empty() && cargs.len() <= 2 => {
                self.lower_table_concat_append(dst_slot, &cargs, out)?;
                Ok(true)
            }
            _ => {
                let tmp_slot = self.alloc_dyn_bytes_slot();
                if self.try_lower_inlined_dyn_bytes_func_call(piece, tmp_slot, out)? {
                    out.push(MutatorStmt::DynBytesAppendDyn { dst_slot, src_slot: tmp_slot });
                    return Ok(true);
                }
                if self.is_dyn_bytes_expr(piece) {
                    self.lower_dyn_bytes_into(tmp_slot, piece, out)?;
                    out.push(MutatorStmt::DynBytesAppendDyn { dst_slot, src_slot: tmp_slot });
                    return Ok(true);
                }
                Ok(false)
            }
        }
    }
}
