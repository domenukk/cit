//! Tier-A lowering helpers for `luafl.*` / `boajit.*` state ops, `havoc`, `kraft_lengths`,
//! and `string.format` byte-buffer appends.

use crate::mutator_jit::lua_builtins::MAX_TIER_A_CONST_STR_BYTES;
use crate::mutator_jit::{JitMutatorError, MutatorExpr, MutatorStmt};

const DEFAULT_HAVOC_ROUNDS: i64 = 2;
const DEFAULT_KRAFT_MAX_BITS: i64 = 15;
const MAX_CONST_FMT_WIDTH: usize = 99;

fn append_const_fmt_int(spec: u8, zero_pad: bool, width: usize, v: i64, out: &mut Vec<u8>) {
    use std::io::Write;
    match (spec, zero_pad) {
        (b'c', _) => {
            if width > 1 {
                out.resize(out.len() + (width - 1), b' ');
            }
            out.push((v & 0xFF) as u8);
        }
        (b'x', true) => {
            let _ = write!(out, "{:0width$x}", v as u64, width = width);
        }
        (b'x', false) => {
            let _ = write!(out, "{:width$x}", v as u64, width = width);
        }
        (b'X', true) => {
            let _ = write!(out, "{:0width$X}", v as u64, width = width);
        }
        (b'X', false) => {
            let _ = write!(out, "{:width$X}", v as u64, width = width);
        }
        (b'u', true) => {
            let _ = write!(out, "{:0width$}", v as u64, width = width);
        }
        (b'u', false) => {
            let _ = write!(out, "{:width$}", v as u64, width = width);
        }
        (_, true) => {
            let _ = write!(out, "{v:0width$}", width = width);
        }
        (_, false) => {
            let _ = write!(out, "{v:width$}", width = width);
        }
    }
}

impl crate::mutator_jit::lua_lower::LuaMutatorLowerer {
    /// Try lowering a Tier-A byte-string state statement (`luafl.tc_set(k, str_expr)` / `luafl.meta_set(k, str_expr)`).
    pub(crate) fn try_lower_state_set_bytes_stmt(
        &mut self,
        name: &str,
        args: &[crate::mutator_jit::lua_parser::LuaAstExpr],
        out: &mut Vec<MutatorStmt>,
    ) -> Result<bool, JitMutatorError> {
        use crate::mutator_jit::state_store::{STATE_OP_META_SET, STATE_OP_TC_SET};
        let op = match name {
            "luafl.meta_set" | "boajit.meta_set" | "luafl.meta_set_str" | "boajit.meta_set_str" => {
                STATE_OP_META_SET
            }
            "luafl.tc_set" | "boajit.tc_set" | "luafl.tc_set_str" | "boajit.tc_set_str" => {
                STATE_OP_TC_SET
            }
            _ => return Ok(false),
        };
        if args.len() < 2 || !self.is_dyn_bytes_expr(&args[1]) {
            return Ok(false);
        }
        let Some(key_bytes) = self.extract_const_bytes(&args[0])? else {
            return Err(JitMutatorError::UnsupportedConstruct(format!(
                "{name} requires a constant string key in Tier-A"
            )));
        };
        let key_const_idx = self.intern_const(key_bytes);
        let src_slot = if self.is_buf_expr(&args[1]) {
            None
        } else {
            let slot = self.alloc_dyn_bytes_slot();
            self.lower_dyn_bytes_into(slot, &args[1], out)?;
            Some(slot)
        };
        self.may_resize = true;
        out.push(MutatorStmt::StateSetBytes { op, key_const_idx, src_slot });
        Ok(true)
    }

    /// Try lowering `luafl.havoc`, `luafl.kraft_lengths`, or Tier-A byte-string state expressions into `dst_slot`.
    pub(crate) fn try_lower_havoc_kraft_or_state_bytes_into(
        &mut self,
        dst_slot: u32,
        name: &str,
        args: &[crate::mutator_jit::lua_parser::LuaAstExpr],
        out: &mut Vec<MutatorStmt>,
    ) -> Result<bool, JitMutatorError> {
        match name {
            "luafl.havoc" | "boajit.havoc" if !args.is_empty() => {
                let src_slot = if self.is_buf_expr(&args[0]) {
                    None
                } else {
                    Some(self.eval_arg_to_distinct_dyn_slot(&args[0], dst_slot, out)?)
                };
                let rounds = match args.get(1) {
                    Some(a) => self.lower_scalar_arg_with_stmts(a, out)?,
                    None => MutatorExpr::Const(DEFAULT_HAVOC_ROUNDS),
                };
                let start = match args.get(2) {
                    Some(a) => self.lower_scalar_arg_with_stmts(a, out)?,
                    None => MutatorExpr::Const(1),
                };
                let end = match args.get(3) {
                    Some(a) => self.lower_scalar_arg_with_stmts(a, out)?,
                    None => MutatorExpr::Const(-1),
                };
                self.may_resize = true;
                out.push(MutatorStmt::DynBytesHavocRange1 {
                    dst_slot,
                    src_slot,
                    rounds,
                    start,
                    end,
                });
                Ok(true)
            }
            "luafl.kraft_lengths" | "boajit.kraft_lengths" if !args.is_empty() => {
                let src_slot = if self.is_buf_expr(&args[0]) {
                    None
                } else {
                    Some(self.eval_arg_to_distinct_dyn_slot(&args[0], dst_slot, out)?)
                };
                let max_bits = match args.get(1) {
                    Some(a) => self.lower_scalar_arg_with_stmts(a, out)?,
                    None => MutatorExpr::Const(DEFAULT_KRAFT_MAX_BITS),
                };
                self.may_resize = true;
                out.push(MutatorStmt::DynBytesKraftLengths { dst_slot, src_slot, max_bits });
                Ok(true)
            }
            _ => self.try_lower_state_bytes_into(dst_slot, name, args, out),
        }
    }

    fn try_lower_state_bytes_into(
        &mut self,
        dst_slot: u32,
        name: &str,
        args: &[crate::mutator_jit::lua_parser::LuaAstExpr],
        out: &mut Vec<MutatorStmt>,
    ) -> Result<bool, JitMutatorError> {
        use crate::mutator_jit::state_store::{
            STATE_OP_META_GET, STATE_OP_META_SET, STATE_OP_TC_GET, STATE_OP_TC_SET,
        };
        match name {
            "luafl.meta_set"
            | "boajit.meta_set"
            | "luafl.meta_set_str"
            | "boajit.meta_set_str"
            | "luafl.tc_set"
            | "boajit.tc_set"
            | "luafl.tc_set_str"
            | "boajit.tc_set_str"
                if args.len() >= 2 && self.is_dyn_bytes_expr(&args[1]) =>
            {
                let Some(key_bytes) = self.extract_const_bytes(&args[0])? else {
                    return Err(JitMutatorError::UnsupportedConstruct(format!(
                        "{name} requires a constant string key in Tier-A"
                    )));
                };
                let op = if name.contains("tc_") { STATE_OP_TC_SET } else { STATE_OP_META_SET };
                let key_const_idx = self.intern_const(key_bytes);
                self.lower_dyn_bytes_into(dst_slot, &args[1], out)?;
                self.may_resize = true;
                out.push(MutatorStmt::StateSetBytes {
                    op,
                    key_const_idx,
                    src_slot: Some(dst_slot),
                });
                Ok(true)
            }
            "luafl.meta_get_str"
            | "boajit.meta_get_str"
            | "luafl.tc_get_str"
            | "boajit.tc_get_str"
                if !args.is_empty() =>
            {
                let Some(key_bytes) = self.extract_const_bytes(&args[0])? else {
                    return Err(JitMutatorError::UnsupportedConstruct(format!(
                        "{name} requires a constant string key in Tier-A"
                    )));
                };
                let op = if name.contains("tc_") { STATE_OP_TC_GET } else { STATE_OP_META_GET };
                let key_const_idx = self.intern_const(key_bytes);
                let default_slot = match args.get(1) {
                    Some(def_arg) => {
                        Some(self.eval_arg_to_distinct_dyn_slot(def_arg, dst_slot, out)?)
                    }
                    None => None,
                };
                self.may_resize = true;
                out.push(MutatorStmt::StateGetBytes { op, key_const_idx, default_slot, dst_slot });
                Ok(true)
            }
            "luafl.meta_get" | "boajit.meta_get" | "luafl.tc_get" | "boajit.tc_get"
                if args.len() >= 2 && self.is_dyn_bytes_expr(&args[1]) =>
            {
                let Some(key_bytes) = self.extract_const_bytes(&args[0])? else {
                    return Err(JitMutatorError::UnsupportedConstruct(format!(
                        "{name} requires a constant string key in Tier-A"
                    )));
                };
                let op = if name.contains("tc_") { STATE_OP_TC_GET } else { STATE_OP_META_GET };
                let key_const_idx = self.intern_const(key_bytes);
                let def_slot = self.eval_arg_to_distinct_dyn_slot(&args[1], dst_slot, out)?;
                self.may_resize = true;
                out.push(MutatorStmt::StateGetBytes {
                    op,
                    key_const_idx,
                    default_slot: Some(def_slot),
                    dst_slot,
                });
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    /// Try lowering a Tier-A scalar state call (`luafl.meta_get/set/inc`, `luafl.tc_get/set/inc`)
    /// with a constant string key and scalar integer argument.
    pub(crate) fn try_lower_state_op_call(
        &mut self,
        name: &str,
        args: &[crate::mutator_jit::lua_parser::LuaAstExpr],
    ) -> Result<Option<MutatorExpr>, JitMutatorError> {
        use crate::mutator_jit::state_store::{
            STATE_OP_META_GET, STATE_OP_META_INC, STATE_OP_META_SET, STATE_OP_TC_GET,
            STATE_OP_TC_INC, STATE_OP_TC_SET,
        };
        let op = match name {
            "luafl.meta_get" | "boajit.meta_get" => STATE_OP_META_GET,
            "luafl.meta_set" | "boajit.meta_set" => STATE_OP_META_SET,
            "luafl.meta_inc" | "boajit.meta_inc" => STATE_OP_META_INC,
            "luafl.tc_get" | "boajit.tc_get" => STATE_OP_TC_GET,
            "luafl.tc_set" | "boajit.tc_set" => STATE_OP_TC_SET,
            "luafl.tc_inc" | "boajit.tc_inc" => STATE_OP_TC_INC,
            _ => return Ok(None),
        };
        let Some(key_ast) = args.first() else {
            return Err(JitMutatorError::UnsupportedConstruct(format!(
                "{name} requires a key argument"
            )));
        };
        let Some(key_bytes) = self.extract_const_bytes(key_ast)? else {
            return Err(JitMutatorError::UnsupportedConstruct(format!(
                "{name} with dynamic key requires general tier"
            )));
        };
        let arg_expr = match (op, args.get(1)) {
            (_, Some(a1)) => self.lower_expr(a1)?,
            (STATE_OP_META_GET | STATE_OP_TC_GET, None) => MutatorExpr::Const(0),
            (STATE_OP_META_INC | STATE_OP_TC_INC, None) => MutatorExpr::Const(1),
            _ => {
                return Err(JitMutatorError::UnsupportedConstruct(format!(
                    "{name} requires a scalar value argument in Tier-A"
                )))
            }
        };
        let key_const_idx = self.intern_const(key_bytes);
        self.may_resize = true;
        Ok(Some(MutatorExpr::StateOp { op, key_const_idx, arg: Box::new(arg_expr) }))
    }

    pub(crate) fn try_format_const_lua_bytes(
        &self,
        args: &[crate::mutator_jit::lua_parser::LuaAstExpr],
    ) -> Result<Option<Vec<u8>>, JitMutatorError> {
        use crate::mutator_jit::lua_parser::LuaAstExpr;
        let Some(fmt) = self.extract_const_bytes(args.first().ok_or_else(|| {
            JitMutatorError::UnsupportedConstruct(String::from("empty string.format"))
        })?)?
        else {
            return Ok(None);
        };
        let (mut out, mut i, mut arg_idx) =
            (Vec::with_capacity(fmt.len().min(MAX_TIER_A_CONST_STR_BYTES)), 0usize, 1usize);
        while i < fmt.len() {
            if out.len() >= MAX_TIER_A_CONST_STR_BYTES {
                return Err(JitMutatorError::UnsupportedConstruct(String::from(
                    "compile-time string.format exceeds Tier-A 64 KiB cap",
                )));
            }
            if fmt[i] != b'%' {
                out.push(fmt[i]);
                i += 1;
                continue;
            }
            if fmt.get(i + 1) == Some(&b'%') {
                out.push(b'%');
                i += 2;
                continue;
            }
            i += 1;
            let zero_pad = if fmt.get(i) == Some(&b'0') {
                i += 1;
                true
            } else {
                false
            };
            let mut width = 0usize;
            while let Some(&d) = fmt.get(i) {
                if d.is_ascii_digit() {
                    width = width.saturating_mul(10).saturating_add((d - b'0') as usize);
                    if width > MAX_CONST_FMT_WIDTH {
                        return Err(JitMutatorError::UnsupportedConstruct(String::from(
                            "string.format width exceeds Lua 5.4 two-digit limit",
                        )));
                    }
                    i += 1;
                } else {
                    break;
                }
            }
            let Some(&spec) = fmt.get(i) else {
                return Ok(None);
            };
            i += 1;
            let Some(arg) = args.get(arg_idx) else {
                return Ok(None);
            };
            arg_idx += 1;
            match spec {
                b's' => {
                    if zero_pad {
                        return Ok(None);
                    }
                    let Some(s) = self.extract_const_bytes(arg)? else {
                        return Ok(None);
                    };
                    if out.len().saturating_add(s.len().max(width)) > MAX_TIER_A_CONST_STR_BYTES {
                        return Err(JitMutatorError::UnsupportedConstruct(String::from(
                            "compile-time string.format exceeds Tier-A 64 KiB cap",
                        )));
                    }
                    if s.len() < width {
                        out.resize(out.len() + (width - s.len()), b' ');
                    }
                    out.extend_from_slice(&s);
                }
                b'd' | b'i' | b'u' | b'x' | b'X' | b'c' => {
                    if zero_pad && width == 0 {
                        return Ok(None);
                    }
                    let LuaAstExpr::Int(v) = arg else {
                        return Ok(None);
                    };
                    let est = width.max(24);
                    if out.len().saturating_add(est) > MAX_TIER_A_CONST_STR_BYTES {
                        return Err(JitMutatorError::UnsupportedConstruct(String::from(
                            "compile-time string.format exceeds Tier-A 64 KiB cap",
                        )));
                    }
                    append_const_fmt_int(spec, zero_pad, width, *v, &mut out);
                    if out.len() > MAX_TIER_A_CONST_STR_BYTES {
                        return Err(JitMutatorError::UnsupportedConstruct(String::from(
                            "compile-time string.format exceeds Tier-A 64 KiB cap",
                        )));
                    }
                }
                _ => return Ok(None),
            }
        }
        Ok(Some(out))
    }

    pub(crate) fn lower_string_format_append(
        &mut self,
        dst_slot: u32,
        args: &[crate::mutator_jit::lua_parser::LuaAstExpr],
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        if let Some(const_bytes) = self.try_format_const_lua_bytes(args)? {
            let const_idx = self.intern_const(const_bytes);
            out.push(MutatorStmt::DynBytesAppendConst { slot: dst_slot, const_idx });
            return Ok(());
        }
        let Some(fmt) = self.extract_const_bytes(&args[0])? else {
            return Err(JitMutatorError::UnsupportedConstruct(String::from(
                "non-constant format string",
            )));
        };
        let (mut lit_buf, mut i, mut arg_idx) = (Vec::new(), 0usize, 1usize);
        while i < fmt.len() {
            if fmt[i] != b'%' {
                lit_buf.push(fmt[i]);
                i += 1;
                continue;
            }
            if i + 1 < fmt.len() && fmt[i + 1] == b'%' {
                lit_buf.push(b'%');
                i += 2;
                continue;
            }
            self.flush_const_acc(dst_slot, &mut lit_buf, out);
            let spec = *fmt.get(i + 1).ok_or_else(|| {
                JitMutatorError::UnsupportedConstruct(String::from("trailing '%' in string.format"))
            })?;
            let arg = args.get(arg_idx).ok_or_else(|| {
                JitMutatorError::UnsupportedConstruct(String::from(
                    "missing argument in string.format",
                ))
            })?;
            arg_idx += 1;
            i += 2;
            match spec {
                b's' => self.lower_dyn_bytes_append_piece(dst_slot, arg, out)?,
                b'd' | b'i' => {
                    let v = self.lower_expr(arg)?;
                    self.flush_pending_stmts(out);
                    out.push(MutatorStmt::DynBytesAppendIntDec { slot: dst_slot, value: v });
                }
                b'q' => {
                    let is_str =
                        self.extract_const_bytes(arg)?.is_some() || self.is_dyn_bytes_expr(arg);
                    if !is_str {
                        return Err(JitMutatorError::UnsupportedConstruct(String::from(
                            "non-string '%q' argument in string.format requires general tier",
                        )));
                    }
                    let src_slot = self.eval_arg_to_distinct_dyn_slot(arg, dst_slot, out)?;
                    out.push(MutatorStmt::DynBytesAppendQuoted { dst_slot, src_slot });
                }
                b'c' => {
                    let v = self.lower_expr(arg)?;
                    self.flush_pending_stmts(out);
                    out.push(MutatorStmt::DynBytesAppendByte { slot: dst_slot, value: v });
                }
                other => {
                    return Err(JitMutatorError::UnsupportedConstruct(format!(
                        "unsupported format specifier '%{}' in string.format",
                        char::from(other)
                    )));
                }
            }
        }
        self.flush_const_acc(dst_slot, &mut lit_buf, out);
        Ok(())
    }
}
