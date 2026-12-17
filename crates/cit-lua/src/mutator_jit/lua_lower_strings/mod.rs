//! Dynamic byte buffer (`DynBytes`), `string.format`, `string.gsub`, `string.find`, and
//! buffer-mutation RHS lowering for [`super::lua_lower::LuaMutatorLowerer`].

use super::lua_builtins::flatten_concat;
use super::lua_lower::{LuaMutatorLowerer, SymbolState};
use super::lua_parser::{LuaAstExpr, LuaTok};
use super::{JitMutatorError, MutatorExpr, MutatorStmt};

impl LuaMutatorLowerer {
    pub(super) fn try_lower_buf_mutation_rhs(
        &mut self,
        rhs: &LuaAstExpr,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<bool, JitMutatorError> {
        let mutated = self.try_lower_buf_mutation_rhs_inner(rhs, out)?;
        if mutated {
            self.record_buf_mutation();
        }
        Ok(mutated)
    }

    fn try_lower_buf_mutation_rhs_inner(
        &mut self,
        rhs: &LuaAstExpr,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<bool, JitMutatorError> {
        if let Some(bytes) = self.extract_const_bytes(rhs)? {
            let const_idx = self.intern_const(bytes);
            self.may_resize = true;
            out.push(MutatorStmt::SetConstBytes { const_idx });
            return Ok(true);
        }
        if let LuaAstExpr::Ident(name) = rhs {
            if let Some(SymbolState::DynBytes { slot }) = self.symbol_state(name)?.cloned() {
                self.may_resize = true;
                out.push(MutatorStmt::SetDynBytes { slot });
                return Ok(true);
            }
        }
        if let LuaAstExpr::Binary { op: LuaTok::Concat, .. } = rhs {
            if self.try_lower_concat_chain(rhs, out)? {
                return Ok(true);
            }
        }
        if matches!(rhs, LuaAstExpr::Call { .. }) {
            let (name, args) = self.resolve_call(rhs)?;
            match name.as_str() {
                "luafl.xor_u8" | "boajit.xor_u8"
                    if args.len() == 3 && self.is_buf_expr(&args[0]) =>
                {
                    let index = self.lower_expr(&args[1])?;
                    let mask = self.lower_expr(&args[2])?;
                    out.push(MutatorStmt::XorByte1 { index, mask });
                    return Ok(true);
                }
                "luafl.bit_patch" | "boajit.bit_patch"
                    if args.len() == 4 && self.is_buf_expr(&args[0]) =>
                {
                    self.emit_in_place_bit_patch(&args[1], &args[2], &args[3], out)?;
                    return Ok(true);
                }
                "luafl.patch" | "boajit.patch" if args.len() == 3 && self.is_buf_expr(&args[0]) => {
                    let offset = self.lower_scalar_arg_with_stmts(&args[1], out)?;
                    self.lower_patch_replacement(offset, &args[2], out)?;
                    return Ok(true);
                }
                "luafl.splice" | "boajit.splice" if args.len() == 4 => {
                    if self.try_lower_buf_splice_call(&args, out)? {
                        return Ok(true);
                    }
                }
                "string.sub" | "buf:sub" if args.len() >= 2 && self.is_buf_expr(&args[0]) => {
                    let start = self.lower_expr(&args[1])?;
                    let end = if let Some(e_arg) = args.get(2) {
                        self.lower_expr(e_arg)?
                    } else {
                        MutatorExpr::BufLen
                    };
                    self.may_resize = true;
                    out.push(MutatorStmt::SliceBuf1 { start, end });
                    return Ok(true);
                }
                _ => {}
            }
            if !self.is_dyn_bytes_func_call(rhs)
                && self.eval_inlined_local_func_rets(rhs, Some(1), true, out)?.is_some()
            {
                return Ok(true);
            }
        }
        if self.is_dyn_bytes_expr(rhs) {
            let slot = self.alloc_dyn_bytes_slot();
            self.lower_dyn_bytes_into(slot, rhs, out)?;
            self.may_resize = true;
            out.push(MutatorStmt::SetDynBytes { slot });
            return Ok(true);
        }
        Ok(false)
    }

    fn try_lower_buf_splice_call(
        &mut self,
        args: &[LuaAstExpr],
        out: &mut Vec<MutatorStmt>,
    ) -> Result<bool, JitMutatorError> {
        if self.is_buf_expr(&args[0]) {
            let offset = self.lower_scalar_arg_with_stmts(&args[1], out)?;
            let delete_len = self.lower_scalar_arg_with_stmts(&args[2], out)?;
            self.lower_splice_replacement(offset, delete_len, &args[3], out)?;
            return Ok(true);
        }
        if let Some((s_ast, e_opt)) = self.extract_buf_sub_bounds(&args[0]) {
            if !self.ast_expr_refs_any_buf(&args[3]) {
                let start = self.lower_expr(s_ast)?;
                let end = match e_opt {
                    Some(e_arg) => self.lower_expr(e_arg)?,
                    None => MutatorExpr::BufLen,
                };
                let offset = self.lower_scalar_arg_with_stmts(&args[1], out)?;
                let delete_len = self.lower_scalar_arg_with_stmts(&args[2], out)?;
                self.flush_pending_stmts(out);
                let off_v = self.alloc_anon_var();
                let del_v = self.alloc_anon_var();
                out.push(MutatorStmt::AssignVar { var: off_v, expr: offset });
                out.push(MutatorStmt::AssignVar { var: del_v, expr: delete_len });
                self.may_resize = true;
                out.push(MutatorStmt::SliceBuf1 { start, end });
                self.record_buf_mutation();
                self.lower_splice_replacement(
                    MutatorExpr::Var(off_v),
                    MutatorExpr::Var(del_v),
                    &args[3],
                    out,
                )?;
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn known_replacement_byte_len(
        &self,
        rep: &LuaAstExpr,
    ) -> Result<Option<usize>, JitMutatorError> {
        if let LuaAstExpr::Ident(name) = rep {
            if self.single_byte_var(name)?.is_some() {
                return Ok(Some(1));
            }
        }
        if let Some(bytes) = self.extract_const_bytes(rep)? {
            return Ok(Some(bytes.len()));
        }
        if let LuaAstExpr::Call { .. } = rep {
            let Ok((cname, cargs)) = self.resolve_call(rep) else {
                return Ok(None);
            };
            match cname.as_str() {
                "string.char" if !cargs.is_empty() => return Ok(Some(cargs.len())),
                "luafl.pack_u16_be" | "luafl.pack_u16_le" if cargs.len() == 1 => {
                    return Ok(Some(2));
                }
                "luafl.pack_u24_be" | "luafl.pack_u24_le" if cargs.len() == 1 => {
                    return Ok(Some(3));
                }
                "luafl.pack_u32_be" | "luafl.pack_u32_le" if cargs.len() == 1 => {
                    return Ok(Some(4));
                }
                "luafl.pack_u64_be" | "luafl.pack_u64_le" if cargs.len() == 1 => {
                    return Ok(Some(8));
                }
                "string.pack" if cargs.len() == 2 => {
                    if let Some(fmt) = self.extract_const_bytes(&cargs[0])? {
                        return Ok(super::lua_lower_expr::parse_fast_uint_pack_spec(&fmt)
                            .map(|(w, _)| w as usize));
                    }
                }
                "luafl.rand_bytes" if cargs.len() == 1 => {
                    if let LuaAstExpr::Int(n) = cargs[0] {
                        if let Some(capped) = usize::try_from(n)
                            .ok()
                            .filter(|&v| v <= super::host_helpers::MAX_JIT_RAND_BYTES)
                        {
                            return Ok(Some(capped));
                        }
                    }
                }
                _ => {}
            }
        }
        Ok(None)
    }

    pub(super) fn lower_patch_replacement(
        &mut self,
        offset: MutatorExpr,
        rep: &LuaAstExpr,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        if let LuaAstExpr::Ident(name) = rep {
            if let Some(vid) = self.single_byte_var(name)? {
                out.push(MutatorStmt::SetByte1 { index: offset, value: MutatorExpr::Var(vid) });
                return Ok(());
            }
            if let Some(SymbolState::DynBytes { slot }) = self.symbol_state(name)?.cloned() {
                self.may_resize = true;
                out.push(MutatorStmt::PatchDynBytes { offset, slot });
                return Ok(());
            }
        }
        if let Some(bytes) = self.extract_const_bytes(rep)? {
            let const_idx = self.intern_const(bytes);
            self.may_resize = true;
            out.push(MutatorStmt::PatchConst { offset, const_idx });
            return Ok(());
        }
        if let LuaAstExpr::Call { .. } = rep {
            if self.try_lower_patch_call_replacement(&offset, rep, out)? {
                return Ok(());
            }
        }
        if self.is_dyn_bytes_expr(rep) {
            let slot = self.alloc_dyn_bytes_slot();
            self.lower_dyn_bytes_into(slot, rep, out)?;
            self.may_resize = true;
            out.push(MutatorStmt::PatchDynBytes { offset, slot });
            return Ok(());
        }
        Err(JitMutatorError::UnsupportedConstruct(format!(
            "unsupported patch replacement in Lua mutator: {rep:?}"
        )))
    }

    fn try_lower_patch_call_replacement(
        &mut self,
        offset: &MutatorExpr,
        rep: &LuaAstExpr,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<bool, JitMutatorError> {
        let (cname, cargs) = self.resolve_call(rep)?;
        match cname.as_str() {
            "string.char" if !cargs.is_empty() => {
                let base_off = if cargs.len() > 1
                    && !matches!(offset, MutatorExpr::Const(_) | MutatorExpr::Var(_))
                {
                    let off_var = self.alloc_anon_var();
                    out.push(MutatorStmt::AssignVar { var: off_var, expr: offset.clone() });
                    MutatorExpr::Var(off_var)
                } else {
                    offset.clone()
                };
                for (k, arg) in cargs.iter().enumerate() {
                    let idx = if k == 0 {
                        base_off.clone()
                    } else {
                        MutatorExpr::Add(
                            Box::new(base_off.clone()),
                            Box::new(MutatorExpr::Const(k as i64)),
                        )
                    };
                    let value = self.lower_checked_char_byte_expr(arg)?;
                    self.flush_pending_stmts(out);
                    out.push(MutatorStmt::SetByte1 { index: idx, value });
                }
                Ok(true)
            }
            "luafl.pack_u16_be" | "luafl.pack_u16_le" | "luafl.pack_u32_be"
            | "luafl.pack_u32_le"
                if cargs.len() == 1 =>
            {
                let value = self.lower_expr(&cargs[0])?;
                let offset = offset.clone();
                let stmt = match cname.as_str() {
                    "luafl.pack_u16_be" => MutatorStmt::WriteU16Be1 { offset, value },
                    "luafl.pack_u16_le" => MutatorStmt::WriteU16Le1 { offset, value },
                    "luafl.pack_u32_be" => MutatorStmt::WriteU32Be1 { offset, value },
                    _ => MutatorStmt::WriteU32Le1 { offset, value },
                };
                out.push(stmt);
                Ok(true)
            }
            "string.pack" if cargs.len() == 2 => {
                if let Some(fmt_bytes) = self.extract_const_bytes(&cargs[0])? {
                    let value = self.lower_expr(&cargs[1])?;
                    let off = offset.clone();
                    let stmt = match super::lua_lower_expr::parse_fast_uint_pack_spec(&fmt_bytes) {
                        Some((1, _)) => Some(MutatorStmt::SetByte1 { index: off, value }),
                        Some((2, true)) => Some(MutatorStmt::WriteU16Be1 { offset: off, value }),
                        Some((2, false)) => Some(MutatorStmt::WriteU16Le1 { offset: off, value }),
                        Some((4, true)) => Some(MutatorStmt::WriteU32Be1 { offset: off, value }),
                        Some((4, false)) => Some(MutatorStmt::WriteU32Le1 { offset: off, value }),
                        _ => None,
                    };
                    if let Some(s) = stmt {
                        out.push(s);
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            "luafl.rand_bytes" if cargs.len() == 1 => {
                let len = self.lower_expr(&cargs[0])?;
                self.may_resize = true;
                out.push(MutatorStmt::PatchRandBytes { offset: offset.clone(), len });
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    pub(super) fn lower_splice_replacement(
        &mut self,
        offset: MutatorExpr,
        delete_len: MutatorExpr,
        rep: &LuaAstExpr,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        self.may_resize = true;
        if let Some(bytes) = self.extract_const_bytes(rep)? {
            let const_idx = self.intern_const(bytes);
            out.push(MutatorStmt::SpliceConst { offset, delete_len, const_idx });
            return Ok(());
        }
        if let LuaAstExpr::Ident(name) = rep {
            if let Some(SymbolState::DynBytes { slot }) = self.symbol_state(name)?.cloned() {
                out.push(MutatorStmt::SpliceDynBytes { offset, delete_len, slot });
                return Ok(());
            }
        }
        if let LuaAstExpr::Call { .. } = rep {
            let (cname, cargs) = self.resolve_call(rep)?;
            if cname == "luafl.donor_slice" && cargs.len() == 1 {
                let max_len = self.lower_expr(&cargs[0])?;
                out.push(MutatorStmt::SpliceDonor { offset, delete_len, max_len });
                return Ok(());
            }
        }
        if self.is_dyn_bytes_expr(rep) {
            let slot = self.alloc_dyn_bytes_slot();
            self.lower_dyn_bytes_into(slot, rep, out)?;
            out.push(MutatorStmt::SpliceDynBytes { offset, delete_len, slot });
            return Ok(());
        }
        Err(JitMutatorError::UnsupportedConstruct(format!(
            "unsupported splice replacement in Lua mutator: {rep:?}"
        )))
    }

    fn try_lower_concat_chain(
        &mut self,
        expr: &LuaAstExpr,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<bool, JitMutatorError> {
        let mut parts = Vec::new();
        flatten_concat(expr, &mut parts);
        if parts.len() < 2 {
            return Ok(false);
        }
        if parts.len() >= 3 && self.try_lower_multi_segment_in_place_concat(&parts, out)? {
            return Ok(true);
        }
        if parts.len() == 3
            && self.try_lower_prefix_mid_suffix_concat(parts[0], parts[1], parts[2], out)?
        {
            return Ok(true);
        }
        if parts.len() >= 3 && self.try_lower_find_span_dyn_splice(&parts, out)? {
            return Ok(true);
        }
        if self.is_buf_expr(parts[0]) && !parts[1..].iter().any(|p| self.ast_expr_refs_any_buf(p)) {
            self.may_resize = true;
            for part in &parts[1..] {
                self.lower_append_piece(part, out)?;
            }
            self.record_buf_mutation();
            return Ok(true);
        }
        if parts.len() == 2 {
            if self.is_buf_expr(parts[1]) {
                if let Some(prefix_bytes) = self.extract_const_bytes(parts[0])? {
                    self.may_resize = true;
                    let const_idx = self.intern_const(prefix_bytes);
                    out.push(MutatorStmt::SpliceConst {
                        offset: MutatorExpr::Const(1),
                        delete_len: MutatorExpr::Const(0),
                        const_idx,
                    });
                    return Ok(true);
                }
            }
            if let Ok((fn1, args1)) = self.resolve_call(parts[0]) {
                if (fn1 == "string.sub" || fn1 == "buf:sub")
                    && args1.len() == 3
                    && self.is_buf_expr(&args1[0])
                    && matches!(args1[1], LuaAstExpr::Int(1))
                {
                    if let (Some(rep_len), LuaAstExpr::Binary { op: LuaTok::Minus, lhs, rhs }) =
                        (self.known_replacement_byte_len(parts[1])?, &args1[2])
                    {
                        if rep_len > 0
                            && self.is_buf_len_expr(lhs)
                            && **rhs == LuaAstExpr::Int(rep_len as i64)
                        {
                            let offset = MutatorExpr::Sub(
                                Box::new(MutatorExpr::BufLen),
                                Box::new(MutatorExpr::Const((rep_len as i64) - 1)),
                            );
                            self.lower_patch_replacement(offset, parts[1], out)?;
                            return Ok(true);
                        }
                    }
                }
            }
            if let Ok((fn2, args2)) = self.resolve_call(parts[1]) {
                if (fn2 == "string.sub" || fn2 == "buf:sub")
                    && (args2.len() == 2 || (args2.len() == 3 && self.is_buf_len_expr(&args2[2])))
                    && self.is_buf_expr(&args2[0])
                {
                    if let LuaAstExpr::Int(suffix_start) = args2[1] {
                        if suffix_start >= 1 {
                            let del_len = (suffix_start - 1) as usize;
                            if self.known_replacement_byte_len(parts[0])? == Some(del_len)
                                && del_len > 0
                            {
                                self.lower_patch_replacement(MutatorExpr::Const(1), parts[0], out)?;
                                return Ok(true);
                            }
                            if let Some(prefix_bytes) = self.extract_const_bytes(parts[0])? {
                                self.may_resize = true;
                                let const_idx = self.intern_const(prefix_bytes);
                                out.push(MutatorStmt::SpliceConst {
                                    offset: MutatorExpr::Const(1),
                                    delete_len: MutatorExpr::Const(suffix_start - 1),
                                    const_idx,
                                });
                                return Ok(true);
                            }
                        }
                    }
                }
            }
        }
        Ok(false)
    }

    fn try_lower_prefix_mid_suffix_concat(
        &mut self,
        first: &LuaAstExpr,
        mid: &LuaAstExpr,
        last: &LuaAstExpr,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<bool, JitMutatorError> {
        let (LuaAstExpr::Call { .. }, LuaAstExpr::Call { .. }) = (first, last) else {
            return Ok(false);
        };
        let (fn1, args1) = self.resolve_call(first)?;
        let (fn2, args2) = self.resolve_call(last)?;
        let suffix_end_ok =
            args2.len() == 2 || (args2.len() == 3 && self.is_buf_len_expr(&args2[2]));
        if (fn1 != "string.sub" && fn1 != "buf:sub")
            || (fn2 != "string.sub" && fn2 != "buf:sub")
            || args1.len() != 3
            || !suffix_end_ok
            || !self.is_buf_expr(&args1[0])
            || !self.is_buf_expr(&args2[0])
            || !matches!(args1[1], LuaAstExpr::Int(1))
        {
            return Ok(false);
        }
        let prefix_end_ast = &args1[2];
        let suffix_start_ast = &args2[1];

        if let Some(rep_len) = self.known_replacement_byte_len(mid)? {
            if let Some(offset_expr) =
                self.match_exact_overwrite_offset(prefix_end_ast, suffix_start_ast, rep_len)?
            {
                self.lower_in_place_patch_piece(offset_expr, mid, out)?;
                return Ok(true);
            }
        }

        if let Some(bytes) = self.extract_const_bytes(mid)? {
            if let (LuaAstExpr::Int(p), LuaAstExpr::Int(s)) = (prefix_end_ast, suffix_start_ast) {
                if let Some(p1) = p.checked_add(1).filter(|_| *p >= 0 && *s > *p) {
                    self.may_resize = true;
                    let const_idx = self.intern_const(bytes);
                    out.push(MutatorStmt::SpliceConst {
                        offset: MutatorExpr::Const(p1),
                        delete_len: MutatorExpr::Const(*s - p1),
                        const_idx,
                    });
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    pub(super) fn extract_buf_sub_bounds<'a>(
        &self,
        expr: &'a LuaAstExpr,
    ) -> Option<(&'a LuaAstExpr, Option<&'a LuaAstExpr>)> {
        let Ok((fname, args)) = self.resolve_call(expr) else {
            return None;
        };
        if (fname != "string.sub" && fname != "buf:sub")
            || args.len() < 2
            || args.len() > 3
            || !self.is_buf_expr(&args[0])
        {
            return None;
        }
        match expr {
            LuaAstExpr::Call { method: Some(_), args: margs, .. } => {
                Some((&margs[0], margs.get(1)))
            }
            LuaAstExpr::Call { method: None, args: fargs, .. } => Some((&fargs[1], fargs.get(2))),
            _ => None,
        }
    }

    fn ast_expr_refs_any_buf(&self, expr: &LuaAstExpr) -> bool {
        if self.is_buf_expr(expr) {
            return true;
        }
        match expr {
            LuaAstExpr::Unary { expr: inner, .. } | LuaAstExpr::Field(inner, _) => {
                self.ast_expr_refs_any_buf(inner)
            }
            LuaAstExpr::Binary { lhs, rhs, .. } | LuaAstExpr::Index(lhs, rhs) => {
                self.ast_expr_refs_any_buf(lhs) || self.ast_expr_refs_any_buf(rhs)
            }
            LuaAstExpr::Call { callee, args, .. } => {
                self.ast_expr_refs_any_buf(callee)
                    || args.iter().any(|a| self.ast_expr_refs_any_buf(a))
            }
            LuaAstExpr::TableLit(items) => items.iter().any(|e| self.ast_expr_refs_any_buf(e)),
            LuaAstExpr::TableMap(pairs) => pairs.iter().any(|(k, v)| {
                k.as_ref().is_some_and(|ke| self.ast_expr_refs_any_buf(ke))
                    || self.ast_expr_refs_any_buf(v)
            }),
            _ => false,
        }
    }

    fn lower_in_place_patch_piece(
        &mut self,
        offset: MutatorExpr,
        rep: &LuaAstExpr,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        if let Some(bytes) = self.extract_const_bytes(rep)? {
            if !bytes.is_empty() && bytes.len() <= 16 {
                let base_off = if bytes.len() > 2
                    && !matches!(offset, MutatorExpr::Const(_) | MutatorExpr::Var(_))
                {
                    let off_var = self.alloc_anon_var();
                    out.push(MutatorStmt::AssignVar { var: off_var, expr: offset });
                    MutatorExpr::Var(off_var)
                } else {
                    offset
                };
                let mut pos = 0usize;
                while pos + 4 <= bytes.len() {
                    let word = u32::from_le_bytes([
                        bytes[pos],
                        bytes[pos + 1],
                        bytes[pos + 2],
                        bytes[pos + 3],
                    ]);
                    let off = if pos == 0 {
                        base_off.clone()
                    } else {
                        MutatorExpr::Add(
                            Box::new(base_off.clone()),
                            Box::new(MutatorExpr::Const(pos as i64)),
                        )
                    };
                    out.push(MutatorStmt::WriteU32Le1 {
                        offset: off,
                        value: MutatorExpr::Const(i64::from(word)),
                    });
                    pos += 4;
                }
                while pos + 2 <= bytes.len() {
                    let half = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]);
                    let off = if pos == 0 {
                        base_off.clone()
                    } else {
                        MutatorExpr::Add(
                            Box::new(base_off.clone()),
                            Box::new(MutatorExpr::Const(pos as i64)),
                        )
                    };
                    out.push(MutatorStmt::WriteU16Le1 {
                        offset: off,
                        value: MutatorExpr::Const(i64::from(half)),
                    });
                    pos += 2;
                }
                while pos < bytes.len() {
                    let off = if pos == 0 {
                        base_off.clone()
                    } else {
                        MutatorExpr::Add(
                            Box::new(base_off.clone()),
                            Box::new(MutatorExpr::Const(pos as i64)),
                        )
                    };
                    out.push(MutatorStmt::SetByte1 {
                        index: off,
                        value: MutatorExpr::Const(i64::from(bytes[pos])),
                    });
                    pos += 1;
                }
                return Ok(());
            }
        }
        self.lower_patch_replacement(offset, rep, out)
    }

    fn try_lower_multi_segment_in_place_concat(
        &mut self,
        parts: &[&LuaAstExpr],
        out: &mut Vec<MutatorStmt>,
    ) -> Result<bool, JitMutatorError> {
        let Some((LuaAstExpr::Int(1), Some(first_end))) = self.extract_buf_sub_bounds(parts[0])
        else {
            return Ok(false);
        };
        let Some((last_start, last_end_opt)) = self.extract_buf_sub_bounds(parts[parts.len() - 1])
        else {
            return Ok(false);
        };
        if last_end_opt.is_some_and(|e| !self.is_buf_len_expr(e)) {
            return Ok(false);
        }
        let mut slice_indices = vec![0usize];
        for (idx, &part) in parts.iter().enumerate().take(parts.len() - 1).skip(1) {
            if let Some((_, Some(_))) = self.extract_buf_sub_bounds(part) {
                slice_indices.push(idx);
            }
        }
        slice_indices.push(parts.len() - 1);
        if slice_indices.windows(2).any(|w| w[1] <= w[0] + 1) {
            return Ok(false);
        }
        let mut planned_patches: Vec<(MutatorExpr, Vec<(usize, &LuaAstExpr)>)> =
            Vec::with_capacity(slice_indices.len() - 1);
        for w in slice_indices.windows(2) {
            let prev_end = if w[0] == 0 {
                first_end
            } else {
                self.extract_buf_sub_bounds(parts[w[0]]).and_then(|(_, e)| e).ok_or_else(|| {
                    JitMutatorError::UnsupportedConstruct(String::from("missing slice end"))
                })?
            };
            let next_start = if w[1] == parts.len() - 1 {
                last_start
            } else {
                self.extract_buf_sub_bounds(parts[w[1]]).map(|(s, _)| s).ok_or_else(|| {
                    JitMutatorError::UnsupportedConstruct(String::from("missing slice start"))
                })?
            };
            let (mut run_len, mut pieces) = (0usize, Vec::with_capacity(w[1] - w[0] - 1));
            for &rep in &parts[(w[0] + 1)..w[1]] {
                let Some(plen) = self.known_replacement_byte_len(rep)?.filter(|&l| l > 0) else {
                    return Ok(false);
                };
                pieces.push((run_len, rep));
                run_len += plen;
            }
            let Some(base_off) =
                self.match_exact_overwrite_offset(prev_end, next_start, run_len)?
            else {
                return Ok(false);
            };
            planned_patches.push((base_off, pieces));
        }
        for (base_off, pieces) in planned_patches {
            for (rel_off, rep) in pieces {
                let off = if rel_off == 0 {
                    base_off.clone()
                } else {
                    MutatorExpr::Add(
                        Box::new(base_off.clone()),
                        Box::new(MutatorExpr::Const(rel_off as i64)),
                    )
                };
                self.lower_in_place_patch_piece(off, rep, out)?;
            }
        }
        Ok(true)
    }

    fn match_exact_overwrite_offset(
        &mut self,
        prefix_end_ast: &LuaAstExpr,
        suffix_start_ast: &LuaAstExpr,
        rep_len: usize,
    ) -> Result<Option<MutatorExpr>, JitMutatorError> {
        let rep_w = rep_len as i64;
        if let (LuaAstExpr::Int(p), LuaAstExpr::Int(s)) = (prefix_end_ast, suffix_start_ast) {
            return Ok(p
                .checked_add(1)
                .and_then(|p1| p1.checked_add(rep_w).map(|end| (*p >= 0 && *s == end, p1)))
                .and_then(|(ok, p1)| ok.then_some(MutatorExpr::Const(p1))));
        }
        if let (
            LuaAstExpr::Binary { op: LuaTok::Minus, lhs: base1, rhs: one },
            LuaAstExpr::Binary { op: LuaTok::Plus, lhs: base2, rhs: width_ast },
        ) = (prefix_end_ast, suffix_start_ast)
        {
            if **one == LuaAstExpr::Int(1)
                && base1 == base2
                && **width_ast == LuaAstExpr::Int(rep_w)
            {
                return Ok(Some(self.lower_expr(base1)?));
            }
        }
        if let LuaAstExpr::Binary { op: LuaTok::Plus, lhs: base2, rhs: plus_w } = suffix_start_ast {
            if &**base2 == prefix_end_ast && **plus_w == LuaAstExpr::Int(1 + rep_w) {
                let p_expr = self.lower_expr(prefix_end_ast)?;
                return Ok(Some(MutatorExpr::Add(
                    Box::new(p_expr),
                    Box::new(MutatorExpr::Const(1)),
                )));
            }
        }
        Ok(None)
    }

    fn lower_append_piece(
        &mut self,
        piece: &LuaAstExpr,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        if let LuaAstExpr::Ident(name) = piece {
            if let Some(vid) = self.single_byte_var(name)? {
                out.push(MutatorStmt::AppendByte { value: MutatorExpr::Var(vid) });
                return Ok(());
            }
            if let Some(SymbolState::DynBytes { slot }) = self.symbol_state(name)?.cloned() {
                out.push(MutatorStmt::AppendDynBytes { slot });
                return Ok(());
            }
        }
        if let Some(bytes) = self.extract_const_bytes(piece)? {
            let const_idx = self.intern_const(bytes);
            out.push(MutatorStmt::AppendConstBytes { const_idx });
            return Ok(());
        }
        if let LuaAstExpr::Index(base, idx_ast) = piece {
            if let LuaAstExpr::Ident(pool_name) = &**base {
                if let Some(SymbolState::ConstStrPool(pool_idx)) =
                    self.symbol_state(pool_name)?.cloned()
                {
                    let raw_idx = self.lower_expr(idx_ast)?;
                    let choice_expr =
                        MutatorExpr::Sub(Box::new(raw_idx), Box::new(MutatorExpr::Const(1)));
                    out.push(MutatorStmt::AppendSnippetFromPool {
                        pool_idx,
                        choice_expr,
                        max_append_threshold: usize::MAX,
                        fallback_prefix_len: usize::MAX,
                    });
                    return Ok(());
                }
            }
        }
        if let LuaAstExpr::Call { .. } = piece {
            let (cname, cargs) = self.resolve_call(piece)?;
            match cname.as_str() {
                "string.char" if !cargs.is_empty() => {
                    for arg in &cargs {
                        let value = self.lower_checked_char_byte_expr(arg)?;
                        self.flush_pending_stmts(out);
                        out.push(MutatorStmt::AppendByte { value });
                    }
                    return Ok(());
                }
                "luafl.pack_u16_be" | "luafl.pack_u16_le" | "luafl.pack_u32_be"
                | "luafl.pack_u32_le"
                    if cargs.len() == 1 =>
                {
                    let value = self.lower_expr(&cargs[0])?;
                    let stmt = match cname.as_str() {
                        "luafl.pack_u16_be" => MutatorStmt::AppendU16Be { value },
                        "luafl.pack_u16_le" => MutatorStmt::AppendU16Le { value },
                        "luafl.pack_u32_be" => MutatorStmt::AppendU32Be { value },
                        _ => MutatorStmt::AppendU32Le { value },
                    };
                    out.push(stmt);
                    return Ok(());
                }
                "luafl.rand_bytes" if cargs.len() == 1 => {
                    out.push(MutatorStmt::AppendRandBytes { len: self.lower_expr(&cargs[0])? });
                    return Ok(());
                }
                "luafl.donor_slice" if cargs.len() == 1 => {
                    out.push(MutatorStmt::AppendDonorSlice {
                        max_len: self.lower_expr(&cargs[0])?,
                    });
                    return Ok(());
                }
                _ => {}
            }
        }
        if self.is_dyn_bytes_expr(piece) {
            let slot = self.alloc_dyn_bytes_slot();
            self.lower_dyn_bytes_into(slot, piece, out)?;
            out.push(MutatorStmt::AppendDynBytes { slot });
            return Ok(());
        }
        Err(JitMutatorError::UnsupportedConstruct(format!(
            "unsupported concatenation operand in Lua mutator: {piece:?}"
        )))
    }
}

mod dyn_bytes;
