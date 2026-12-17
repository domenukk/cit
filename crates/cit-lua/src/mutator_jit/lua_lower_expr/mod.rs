//! Scalar, conditional, index, length, and call expression lowering for
//! [`super::lua_lower::LuaMutatorLowerer`].

mod cond;
mod reads;

use super::lua_builtins::{
    build_const_int_lookup_expr, build_const_int_lookup_with_default_expr, const_int_map_seq_len,
    expr_has_observable_effect, expr_within_node_limit, is_const_int_map_hit_proven,
    MAX_TIER_A_EXPR_NODES,
};
use super::lua_lower::{ConstScalarVal, LuaMutatorLowerer, ScalarKind, SymbolState};
use super::lua_parser::{LuaAstExpr, LuaTok};
use super::lua_pattern_ext::{LUA_PACK_LONG_BYTES, LUA_PACK_NATIVE_BE};
use super::{JitMutatorError, MutatorExpr, MutatorStmt};

/// Lua 5.4 runtime error raised by integer `x % 0` (matches `luaG_opinterror` text).
const LUA_MOD_BY_ZERO_MSG: &str = "attempt to perform 'n%0'";
/// Lua 5.4 runtime error raised by integer `x // 0`.
const LUA_FLOOR_DIV_BY_ZERO_MSG: &str = "attempt to perform 'n//0'";
/// Lua 5.4 runtime error raised by numeric `for` with a zero step.
pub(super) const LUA_FOR_STEP_ZERO_MSG: &str = "'for' step is zero";
/// Lua 5.4 runtime error raised by `string.char(v)` when `v < 0` or `v > 255`.
const LUA_CHAR_OUT_OF_RANGE_MSG: &str = "bad argument to 'char' (value out of range)";

fn is_proven_u8_expr(expr: &MutatorExpr) -> bool {
    match expr {
        MutatorExpr::Const(c) => (0..=255).contains(c),
        MutatorExpr::GetByte0(_)
        | MutatorExpr::GetByte1(_)
        | MutatorExpr::DynBytesGetByte1 { .. } => true,
        MutatorExpr::RandBelow(n) => matches!(**n, MutatorExpr::Const(c) if (1..=256).contains(&c)),
        MutatorExpr::BitAnd(l, r) => {
            matches!(**l, MutatorExpr::Const(c) if (0..=255).contains(&c))
                || matches!(**r, MutatorExpr::Const(c) if (0..=255).contains(&c))
        }
        _ => false,
    }
}

pub(super) fn parse_fast_uint_pack_spec(fmt: &[u8]) -> Option<(i64, bool)> {
    match fmt {
        b"B" | b"I1" | b">B" | b"<B" | b"=B" | b">I1" | b"<I1" | b"=I1" => Some((1, false)),
        b">I2" | b">H" => Some((2, true)),
        b"<I2" | b"<H" => Some((2, false)),
        b"=I2" | b"=H" | b"I2" | b"H" => Some((2, LUA_PACK_NATIVE_BE)),
        b">I3" => Some((3, true)),
        b"<I3" => Some((3, false)),
        b"=I3" | b"I3" => Some((3, LUA_PACK_NATIVE_BE)),
        b">I4" | b">I" => Some((4, true)),
        b"<I4" | b"<I" => Some((4, false)),
        b"=I4" | b"=I" | b"I4" | b"I" => Some((4, LUA_PACK_NATIVE_BE)),
        b">I8" | b">J" | b">T" => Some((8, true)),
        b"<I8" | b"<J" | b"<T" => Some((8, false)),
        b"=I8" | b"=J" | b"=T" | b"I8" | b"J" | b"T" => Some((8, LUA_PACK_NATIVE_BE)),
        b">L" => Some((LUA_PACK_LONG_BYTES as i64, true)),
        b"<L" => Some((LUA_PACK_LONG_BYTES as i64, false)),
        b"=L" | b"L" => Some((LUA_PACK_LONG_BYTES as i64, LUA_PACK_NATIVE_BE)),
        _ => None,
    }
}

impl LuaMutatorLowerer {
    /// Wrap a divisor so a runtime zero raises the Lua 5.4 error instead of silently yielding `0`.
    /// Non-zero constant divisors are returned unchanged. The divisor is evaluated exactly once
    /// (`Assert` returns its truthy condition value when `cond == val`).
    pub(super) fn trap_zero_divisor(
        &mut self,
        divisor: Box<MutatorExpr>,
        msg: &str,
    ) -> Result<Box<MutatorExpr>, JitMutatorError> {
        if matches!(*divisor, MutatorExpr::Const(c) if c != 0) {
            return Ok(divisor);
        }
        let d = self.materialize_expr_once(*divisor)?;
        let error_idx = self.intern_error(msg.to_string());
        Ok(Box::new(MutatorExpr::Assert { cond: Box::new(d.clone()), val: Box::new(d), error_idx }))
    }

    /// Lower a `string.char` byte operand with Lua 5.4 `0..=255` range checking (`v <u 256`),
    /// eliding the check completely when the operand is statically proven in `0..=255`.
    pub(in crate::mutator_jit) fn lower_checked_char_byte_expr(
        &mut self,
        arg: &LuaAstExpr,
    ) -> Result<MutatorExpr, JitMutatorError> {
        let expr = self.lower_expr(arg)?;
        if is_proven_u8_expr(&expr) {
            return Ok(expr);
        }
        let v = self.materialize_expr_once(expr)?;
        let cond = MutatorExpr::CmpUlt(Box::new(v.clone()), Box::new(MutatorExpr::Const(256)));
        let error_idx = self.intern_error(LUA_CHAR_OUT_OF_RANGE_MSG.to_string());
        Ok(MutatorExpr::Assert { cond: Box::new(cond), val: Box::new(v), error_idx })
    }

    pub(super) fn lower_expr(&mut self, expr: &LuaAstExpr) -> Result<MutatorExpr, JitMutatorError> {
        let out = self.lower_expr_inner(expr)?;
        let mut rem = MAX_TIER_A_EXPR_NODES;
        if !expr_within_node_limit(&out, &mut rem) {
            return Err(JitMutatorError::UnsupportedConstruct(String::from(
                "Tier-A expression node budget exceeded; requires general tier",
            )));
        }
        Ok(out)
    }

    fn lower_expr_inner(&mut self, expr: &LuaAstExpr) -> Result<MutatorExpr, JitMutatorError> {
        match expr {
            LuaAstExpr::Nil => Ok(MutatorExpr::Const(0)),
            LuaAstExpr::Int(v) => Ok(MutatorExpr::Const(*v)),
            LuaAstExpr::Bool(b) => Ok(MutatorExpr::Const(i64::from(*b))),
            LuaAstExpr::Ident(name) => {
                if self.is_max_size_name(name) {
                    return Ok(MutatorExpr::MaxSize);
                }
                match self.symbol_state(name)? {
                    Some(SymbolState::Scalar { var, .. }) => Ok(MutatorExpr::Var(*var)),
                    _ => Err(JitMutatorError::UnsupportedConstruct(format!(
                        "unbound scalar variable '{name}' in Lua mutator"
                    ))),
                }
            }
            LuaAstExpr::Field(obj, field) => {
                if let LuaAstExpr::Ident(obj_name) = &**obj {
                    if obj_name == "math" {
                        match field.as_str() {
                            "maxinteger" => return Ok(MutatorExpr::Const(i64::MAX)),
                            "mininteger" => return Ok(MutatorExpr::Const(i64::MIN)),
                            _ => {}
                        }
                    }
                    if let Some(SymbolState::ConstStrMap(map)) = self.symbol_state(obj_name)? {
                        match map.get(field.as_bytes()) {
                            Some(ConstScalarVal::Int(v)) => return Ok(MutatorExpr::Const(*v)),
                            Some(ConstScalarVal::Bool(b)) => {
                                return Ok(MutatorExpr::Const(i64::from(*b)));
                            }
                            _ => {}
                        }
                    }
                }
                Err(JitMutatorError::UnsupportedConstruct(format!(
                    "unsupported field expression {obj:?}.{field}"
                )))
            }
            LuaAstExpr::Index(base, idx_ast) => self.lower_index_expr(base, idx_ast),
            LuaAstExpr::Unary { op, expr: inner } => match op {
                LuaTok::LParen => self.lower_expr(inner),
                LuaTok::Hash => self.lower_len_op(inner),
                LuaTok::Minus => Ok(MutatorExpr::Sub(
                    Box::new(MutatorExpr::Const(0)),
                    Box::new(self.lower_expr(inner)?),
                )),
                LuaTok::Tilde => Ok(MutatorExpr::BitNot(Box::new(self.lower_expr(inner)?))),
                LuaTok::KwNot => Ok(MutatorExpr::CmpEq(
                    Box::new(self.lower_cond_expr(inner)?),
                    Box::new(MutatorExpr::Const(0)),
                )),
                other => Err(JitMutatorError::UnsupportedConstruct(format!(
                    "unsupported unary operator {other:?}"
                ))),
            },
            LuaAstExpr::Binary { op, lhs, rhs } => self.lower_binary(op, lhs, rhs),
            LuaAstExpr::Call { .. } => self.lower_call_expr(expr),
            other => Err(JitMutatorError::UnsupportedConstruct(format!(
                "unsupported scalar expression in Lua mutator: {other:?}"
            ))),
        }
    }

    fn lower_index_expr(
        &mut self,
        base: &LuaAstExpr,
        idx_ast: &LuaAstExpr,
    ) -> Result<MutatorExpr, JitMutatorError> {
        if self.is_buf_expr(base) {
            return Ok(MutatorExpr::GetByte1(Box::new(self.lower_expr(idx_ast)?)));
        }
        if let LuaAstExpr::Ident(arr_name) = base {
            match self.symbol_state(arr_name)?.cloned() {
                Some(SymbolState::ConstIntMap { pairs, default_val }) => {
                    let idx = self.lower_expr(idx_ast)?;
                    if !is_const_int_map_hit_proven(&pairs, &idx, &self.var_static_bounds) {
                        return Err(JitMutatorError::UnsupportedConstruct(format!(
                            "unproven lookup on constant table '{arr_name}' may yield nil; requires general tier"
                        )));
                    }
                    return Ok(build_const_int_lookup_expr(&pairs, default_val, idx));
                }
                Some(SymbolState::ConstStrMap(map)) => {
                    if let Some(kb) = self.extract_const_bytes(idx_ast)? {
                        match map.get(&kb) {
                            Some(ConstScalarVal::Int(v)) => return Ok(MutatorExpr::Const(*v)),
                            Some(ConstScalarVal::Bool(b)) => {
                                return Ok(MutatorExpr::Const(i64::from(*b)));
                            }
                            _ => {}
                        }
                    }
                }
                Some(SymbolState::DynIntList { list_id, tuple_arity, str_arena_slot: None })
                    if tuple_arity <= 1 =>
                {
                    let index = self.lower_expr(idx_ast)?;
                    return Ok(MutatorExpr::IntListGet1 { list_id, index: Box::new(index) });
                }
                Some(SymbolState::CondIntList {
                    cond_var,
                    then_list_id,
                    else_list_id,
                    tuple_arity,
                }) if tuple_arity <= 1 => {
                    let raw_idx = self.lower_expr(idx_ast)?;
                    let index = self.materialize_expr_once(raw_idx)?;
                    return Ok(MutatorExpr::Select {
                        cond: Box::new(MutatorExpr::Var(cond_var)),
                        then_val: Box::new(MutatorExpr::IntListGet1 {
                            list_id: then_list_id,
                            index: Box::new(index.clone()),
                        }),
                        else_val: Box::new(MutatorExpr::IntListGet1 {
                            list_id: else_list_id,
                            index: Box::new(index),
                        }),
                    });
                }
                Some(SymbolState::IntTuple(vars)) => {
                    if let LuaAstExpr::Int(k) = *idx_ast {
                        if k >= 1 && (k as usize) <= vars.len() {
                            return Ok(MutatorExpr::Var(vars[(k - 1) as usize]));
                        }
                    }
                }
                _ => {}
            }
        }
        Err(JitMutatorError::UnsupportedConstruct(format!(
            "unsupported index expression on {base:?}"
        )))
    }

    pub(super) fn lower_len_op(
        &mut self,
        inner: &LuaAstExpr,
    ) -> Result<MutatorExpr, JitMutatorError> {
        if self.is_buf_expr(inner) {
            return Ok(MutatorExpr::BufLen);
        }
        if let Some(bytes) = self.extract_const_bytes(inner)? {
            return Ok(MutatorExpr::Const(bytes.len() as i64));
        }
        if let Some((s, e)) = self.try_extract_buf_range(inner)? {
            return self.build_slice_len_expr(s, e);
        }
        if let LuaAstExpr::Ident(name) = inner {
            match self.symbol_state(name)?.cloned() {
                Some(SymbolState::SingleByte { .. }) => return Ok(MutatorExpr::Const(1)),
                Some(SymbolState::DynBytes { slot }) => {
                    return Ok(MutatorExpr::DynBytesLen { slot });
                }
                Some(SymbolState::DynStrTuple { len, .. }) => {
                    return Ok(MutatorExpr::Const(i64::from(len)));
                }
                Some(SymbolState::DynIntList { list_id, tuple_arity, .. }) => {
                    if tuple_arity > 1 {
                        return Ok(MutatorExpr::Div(
                            Box::new(MutatorExpr::IntListLen { list_id }),
                            Box::new(MutatorExpr::Const(tuple_arity as i64)),
                        ));
                    }
                    return Ok(MutatorExpr::IntListLen { list_id });
                }
                Some(SymbolState::CondIntList {
                    cond_var,
                    then_list_id,
                    else_list_id,
                    tuple_arity,
                }) => {
                    let raw_then = MutatorExpr::IntListLen { list_id: then_list_id };
                    let raw_else = MutatorExpr::IntListLen { list_id: else_list_id };
                    let (then_len, else_len) = if tuple_arity > 1 {
                        (
                            MutatorExpr::Div(
                                Box::new(raw_then),
                                Box::new(MutatorExpr::Const(tuple_arity as i64)),
                            ),
                            MutatorExpr::Div(
                                Box::new(raw_else),
                                Box::new(MutatorExpr::Const(tuple_arity as i64)),
                            ),
                        )
                    } else {
                        (raw_then, raw_else)
                    };
                    return Ok(MutatorExpr::Select {
                        cond: Box::new(MutatorExpr::Var(cond_var)),
                        then_val: Box::new(then_len),
                        else_val: Box::new(else_len),
                    });
                }
                Some(SymbolState::IntTuple(vars)) => {
                    return Ok(MutatorExpr::Const(vars.len() as i64));
                }
                Some(SymbolState::ConstIntMap { pairs, .. }) => {
                    return Ok(MutatorExpr::Const(const_int_map_seq_len(&pairs)));
                }
                Some(SymbolState::ConstStrMap(_)) => {
                    return Ok(MutatorExpr::Const(0));
                }
                Some(SymbolState::ConstStrPool(p_idx)) => {
                    let len = self.snippet_pools.get(p_idx as usize).map_or(0, Vec::len);
                    return Ok(MutatorExpr::Const(len as i64));
                }
                Some(SymbolState::ConstPatternChoicesList(entries)) => {
                    return Ok(MutatorExpr::Const(entries.len() as i64));
                }
                _ => {}
            }
        }
        Err(JitMutatorError::UnsupportedConstruct(format!(
            "length operator # on unsupported operand {inner:?}"
        )))
    }

    fn lower_lazy_expr(&mut self, expr: &LuaAstExpr) -> Result<MutatorExpr, JitMutatorError> {
        self.lazy_expr_depth += 1;
        let res = self.lower_expr(expr);
        self.lazy_expr_depth -= 1;
        res
    }

    fn lower_or_binary(
        &mut self,
        lhs: &LuaAstExpr,
        rhs: &LuaAstExpr,
    ) -> Result<MutatorExpr, JitMutatorError> {
        if let LuaAstExpr::Binary { op: LuaTok::KwAnd, lhs: cond_ast, rhs: then_ast } = lhs {
            let then_nullable = matches!(
                then_ast.as_ref(),
                LuaAstExpr::Ident(n) if self.symbol_nullable_guard_var(n).is_some()
            );
            if !then_nullable && self.infer_scalar_kind(then_ast)? == ScalarKind::Int {
                let cond = self.lower_cond_expr(cond_ast)?;
                let then_val = self.lower_lazy_expr(then_ast)?;
                let else_val = self.lower_lazy_expr(rhs)?;
                return Ok(MutatorExpr::Select {
                    cond: Box::new(cond),
                    then_val: Box::new(then_val),
                    else_val: Box::new(else_val),
                });
            }
        }
        if let Some((offset, width, is_be)) = self.try_extract_nullable_read_call(lhs)? {
            let default_val = self.lower_lazy_expr(rhs)?;
            return Ok(MutatorExpr::ReadOrDefault1 {
                offset: Box::new(offset),
                width,
                big_endian: is_be,
                default_val: Box::new(default_val),
            });
        }
        if let Some(byte_or_def) = self.try_lower_const_str_byte_or_default(lhs, rhs)? {
            return Ok(byte_or_def);
        }
        if let Some(tbl_or) = self.try_lower_table_or_default(lhs, rhs)? {
            return Ok(tbl_or);
        }
        if let LuaAstExpr::Ident(name) = lhs {
            if let Some(guard_vid) = self.symbol_nullable_guard_var(name) {
                let l = self.lower_expr(lhs)?;
                let r = self.lower_lazy_expr(rhs)?;
                return Ok(MutatorExpr::Select {
                    cond: Box::new(MutatorExpr::Var(guard_vid)),
                    then_val: Box::new(l),
                    else_val: Box::new(r),
                });
            }
        }
        match self.infer_scalar_kind(lhs)? {
            ScalarKind::Int => self.lower_expr(lhs),
            ScalarKind::AlwaysNil => self.lower_expr(rhs),
            ScalarKind::Bool if matches!(lhs, LuaAstExpr::Bool(false)) => self.lower_expr(rhs),
            ScalarKind::Bool if matches!(lhs, LuaAstExpr::Bool(true)) => {
                if self.infer_scalar_kind(rhs)? == ScalarKind::Bool {
                    Ok(MutatorExpr::Const(1))
                } else {
                    Err(JitMutatorError::UnsupportedConstruct(String::from(
                        "`true or <int>` produces boolean true; requires general tier",
                    )))
                }
            }
            ScalarKind::Bool | ScalarKind::NullablePosInt => {
                let raw_l = self.lower_expr(lhs)?;
                let l = self.materialize_expr_once(raw_l)?;
                let r = self.lower_lazy_expr(rhs)?;
                Ok(MutatorExpr::Select {
                    cond: Box::new(l.clone()),
                    then_val: Box::new(l),
                    else_val: Box::new(r),
                })
            }
            ScalarKind::Ambiguous => Err(JitMutatorError::UnsupportedConstruct(String::from(
                "ambiguous boolean/nullable/integer LHS in `or` requires general tier",
            ))),
        }
    }

    fn try_lower_table_or_default(
        &mut self,
        lhs: &LuaAstExpr,
        rhs: &LuaAstExpr,
    ) -> Result<Option<MutatorExpr>, JitMutatorError> {
        if let LuaAstExpr::Field(obj, field) = lhs {
            if let LuaAstExpr::Ident(tname) = &**obj {
                if let Some(SymbolState::ConstStrMap(map)) = self.symbol_state(tname)?.cloned() {
                    return match map.get(field.as_bytes()) {
                        Some(ConstScalarVal::Int(v)) => Ok(Some(MutatorExpr::Const(*v))),
                        Some(ConstScalarVal::Bool(true))
                            if self.infer_scalar_kind(rhs)? == ScalarKind::Bool =>
                        {
                            Ok(Some(MutatorExpr::Const(1)))
                        }
                        Some(ConstScalarVal::Bool(false)) | None => self.lower_expr(rhs).map(Some),
                        _ => Err(JitMutatorError::UnsupportedConstruct(String::from(
                            "non-integer enum field in scalar `or` requires general tier",
                        ))),
                    };
                }
            }
        }
        if let LuaAstExpr::Index(base, idx_ast) = lhs {
            if let LuaAstExpr::Ident(arr_name) = &**base {
                match self.symbol_state(arr_name)?.cloned() {
                    Some(SymbolState::ConstIntMap { pairs, .. }) => {
                        let idx = self.lower_expr(idx_ast)?;
                        let def = self.lower_lazy_expr(rhs)?;
                        return Ok(Some(build_const_int_lookup_with_default_expr(
                            &pairs, idx, def,
                        )));
                    }
                    Some(SymbolState::ConstStrMap(map)) => {
                        if let Some(kb) = self.extract_const_bytes(idx_ast)? {
                            return match map.get(&kb) {
                                Some(ConstScalarVal::Int(v)) => Ok(Some(MutatorExpr::Const(*v))),
                                Some(ConstScalarVal::Bool(false)) | None => {
                                    self.lower_expr(rhs).map(Some)
                                }
                                _ => Err(JitMutatorError::UnsupportedConstruct(String::from(
                                    "non-integer enum entry in scalar `or` requires general tier",
                                ))),
                            };
                        }
                    }
                    _ => {}
                }
            }
        }
        Ok(None)
    }

    fn try_lower_const_str_byte_or_default(
        &mut self,
        lhs: &LuaAstExpr,
        rhs: &LuaAstExpr,
    ) -> Result<Option<MutatorExpr>, JitMutatorError> {
        let LuaAstExpr::Call { .. } = lhs else { return Ok(None) };
        let Ok((cname, args)) = self.resolve_call(lhs) else { return Ok(None) };
        if (cname != "string.byte" && cname != "buf:byte") || args.is_empty() || args.len() > 2 {
            return Ok(None);
        }
        let Some(bytes) = self.extract_const_bytes(&args[0])? else { return Ok(None) };
        let rel_idx = match args.get(1) {
            Some(a) => self.lower_expr(a)?,
            None => MutatorExpr::Const(1),
        };
        let len = bytes.len() as i64;
        if let MutatorExpr::Const(c) = rel_idx {
            let eff = if c < 0 { len.saturating_add(c).saturating_add(1) } else { c };
            if eff >= 1 && eff <= len {
                return Ok(Some(MutatorExpr::Const(i64::from(bytes[(eff - 1) as usize]))));
            }
            return self.lower_expr(rhs).map(Some);
        }
        let mut pairs = Vec::with_capacity(bytes.len() * 2);
        for (i, &b) in bytes.iter().enumerate() {
            pairs.push(((i as i64) - len, i64::from(b)));
        }
        for (i, &b) in bytes.iter().enumerate() {
            pairs.push(((i + 1) as i64, i64::from(b)));
        }
        let def = self.lower_lazy_expr(rhs)?;
        Ok(Some(build_const_int_lookup_with_default_expr(&pairs, rel_idx, def)))
    }

    fn lower_binary(
        &mut self,
        op: &LuaTok,
        lhs: &LuaAstExpr,
        rhs: &LuaAstExpr,
    ) -> Result<MutatorExpr, JitMutatorError> {
        if *op == LuaTok::KwOr {
            return self.lower_or_binary(lhs, rhs);
        }
        if *op == LuaTok::EqEq || *op == LuaTok::TildeEq {
            if let Some(cmp) = self.try_lower_special_equality(*op == LuaTok::EqEq, lhs, rhs)? {
                return Ok(cmp);
            }
        }
        if *op == LuaTok::KwAnd {
            return match self.infer_scalar_kind(lhs)? {
                ScalarKind::AlwaysNil => Ok(MutatorExpr::Const(0)),
                ScalarKind::Bool if matches!(lhs, LuaAstExpr::Bool(false)) => {
                    Ok(MutatorExpr::Const(0))
                }
                ScalarKind::Int => {
                    let l = self.lower_expr(lhs)?;
                    if expr_has_observable_effect(&l) {
                        let _ = self.materialize_expr_once(l)?;
                    }
                    self.lower_expr(rhs)
                }
                _ => {
                    let cond = Box::new(self.lower_cond_expr(lhs)?);
                    let r = Box::new(self.lower_lazy_expr(rhs)?);
                    Ok(MutatorExpr::Select {
                        cond,
                        then_val: r,
                        else_val: Box::new(MutatorExpr::Const(0)),
                    })
                }
            };
        }
        let mut l = Box::new(self.lower_expr(lhs)?);
        let pending_mark = self.pending_cond_stmts.len();
        let r = Box::new(self.lower_expr(rhs)?);
        if self.pending_cond_stmts.len() > pending_mark && expr_has_observable_effect(&l) {
            let tmp = self.alloc_anon_var();
            self.pending_cond_stmts
                .insert(pending_mark, MutatorStmt::AssignVar { var: tmp, expr: *l });
            l = Box::new(MutatorExpr::Var(tmp));
        }
        match op {
            LuaTok::Plus => Ok(MutatorExpr::Add(l, r)),
            LuaTok::Minus => Ok(MutatorExpr::Sub(l, r)),
            LuaTok::Star => Ok(MutatorExpr::Mul(l, r)),
            LuaTok::FloorDiv => {
                Ok(MutatorExpr::Div(l, self.trap_zero_divisor(r, LUA_FLOOR_DIV_BY_ZERO_MSG)?))
            }
            LuaTok::Percent => {
                Ok(MutatorExpr::Mod(l, self.trap_zero_divisor(r, LUA_MOD_BY_ZERO_MSG)?))
            }
            LuaTok::Amp => Ok(MutatorExpr::BitAnd(l, r)),
            LuaTok::Pipe => Ok(MutatorExpr::BitOr(l, r)),
            LuaTok::Tilde => Ok(MutatorExpr::BitXor(l, r)),
            LuaTok::Shl => Ok(MutatorExpr::Shl(l, r)),
            LuaTok::Shr => Ok(MutatorExpr::Ushr(l, r)),
            LuaTok::EqEq => Ok(MutatorExpr::CmpEq(l, r)),
            LuaTok::TildeEq => Ok(MutatorExpr::CmpNe(l, r)),
            LuaTok::Lt => Ok(MutatorExpr::CmpLt(l, r)),
            LuaTok::LtEq => Ok(MutatorExpr::CmpLe(l, r)),
            LuaTok::Gt => Ok(MutatorExpr::CmpGt(l, r)),
            LuaTok::GtEq => Ok(MutatorExpr::CmpGe(l, r)),
            other => Err(JitMutatorError::UnsupportedConstruct(format!(
                "unsupported binary operator {other:?} in scalar expression"
            ))),
        }
    }

    fn try_lower_nil_comparison(
        &mut self,
        is_eq: bool,
        other: &LuaAstExpr,
    ) -> Result<Option<MutatorExpr>, JitMutatorError> {
        if let Some((offset, width, _)) = self.try_extract_nullable_read_call(other)? {
            let in_b = MutatorExpr::IsInBounds1 { offset: Box::new(offset), width };
            return Ok(Some(if is_eq {
                MutatorExpr::CmpEq(Box::new(in_b), Box::new(MutatorExpr::Const(0)))
            } else {
                in_b
            }));
        }
        if let LuaAstExpr::Call { .. } = other {
            if let Ok((cname, cargs)) = self.resolve_call(other) {
                if (cname == "string.find" || cname == "buf:find")
                    && cargs.len() >= 2
                    && self.can_str_find_haystack(&cargs[0])?
                {
                    let s = self.lower_str_find_scalar_expr(&cargs)?;
                    return Ok(Some(if is_eq {
                        MutatorExpr::CmpEq(Box::new(s), Box::new(MutatorExpr::Const(0)))
                    } else {
                        MutatorExpr::CmpNe(Box::new(s), Box::new(MutatorExpr::Const(0)))
                    }));
                }
            }
        }
        if let LuaAstExpr::Ident(name) = other {
            if self.is_max_size_name(name) || self.buf_aliases.contains(name) {
                return Ok(Some(MutatorExpr::Const(i64::from(!is_eq))));
            }
            if let Some(guard_vid) = self.symbol_nullable_guard_var(name) {
                return Ok(Some(if is_eq {
                    MutatorExpr::CmpEq(
                        Box::new(MutatorExpr::Var(guard_vid)),
                        Box::new(MutatorExpr::Const(0)),
                    )
                } else {
                    MutatorExpr::CmpNe(
                        Box::new(MutatorExpr::Var(guard_vid)),
                        Box::new(MutatorExpr::Const(0)),
                    )
                }));
            }
            if let Some(state) = self.symbol_state(name)?.cloned() {
                return match state {
                    SymbolState::Scalar { kind: ScalarKind::AlwaysNil, .. } => {
                        Ok(Some(MutatorExpr::Const(i64::from(is_eq))))
                    }
                    SymbolState::Scalar { var, kind: ScalarKind::NullablePosInt } => {
                        Ok(Some(if is_eq {
                            MutatorExpr::CmpEq(
                                Box::new(MutatorExpr::Var(var)),
                                Box::new(MutatorExpr::Const(0)),
                            )
                        } else {
                            MutatorExpr::CmpNe(
                                Box::new(MutatorExpr::Var(var)),
                                Box::new(MutatorExpr::Const(0)),
                            )
                        }))
                    }
                    SymbolState::Scalar { kind: ScalarKind::Ambiguous, .. } => {
                        Err(JitMutatorError::UnsupportedConstruct(format!(
                            "nil comparison on ambiguous variable '{name}' requires general tier"
                        )))
                    }
                    _ => Ok(Some(MutatorExpr::Const(i64::from(!is_eq)))),
                };
            }
        }
        if let LuaAstExpr::Field(obj, field) = other {
            if let LuaAstExpr::Ident(tname) = &**obj {
                if let Some(SymbolState::ConstStrMap(map)) = self.symbol_state(tname)? {
                    let is_nil = !map.contains_key(field.as_bytes());
                    return Ok(Some(MutatorExpr::Const(i64::from(is_nil == is_eq))));
                }
            }
        }
        if self.infer_scalar_kind(other)? == ScalarKind::Ambiguous {
            return Err(JitMutatorError::UnsupportedConstruct(String::from(
                "nil comparison on nullable expression requires general tier",
            )));
        }
        Ok(None)
    }

    fn try_lower_special_equality(
        &mut self,
        is_eq: bool,
        lhs: &LuaAstExpr,
        rhs: &LuaAstExpr,
    ) -> Result<Option<MutatorExpr>, JitMutatorError> {
        if matches!(lhs, LuaAstExpr::Nil) && matches!(rhs, LuaAstExpr::Nil) {
            return Ok(Some(MutatorExpr::Const(i64::from(is_eq))));
        }
        if matches!(rhs, LuaAstExpr::Nil) {
            if let Some(res) = self.try_lower_nil_comparison(is_eq, lhs)? {
                return Ok(Some(res));
            }
        }
        if matches!(lhs, LuaAstExpr::Nil) {
            if let Some(res) = self.try_lower_nil_comparison(is_eq, rhs)? {
                return Ok(Some(res));
            }
        }
        if let (Ok(lk), Ok(rk)) = (self.infer_scalar_kind(lhs), self.infer_scalar_kind(rhs)) {
            if (lk == ScalarKind::Bool
                && rk == ScalarKind::Int
                && self.extract_const_bytes(rhs)?.is_none())
                || (lk == ScalarKind::Int
                    && rk == ScalarKind::Bool
                    && self.extract_const_bytes(lhs)?.is_none())
            {
                let mark = self.pending_cond_stmts.len();
                let l_e = self.lower_expr(lhs)?;
                let r_e = self.lower_expr(rhs)?;
                if self.pending_cond_stmts.len() > mark
                    || expr_has_observable_effect(&l_e)
                    || expr_has_observable_effect(&r_e)
                {
                    self.pending_cond_stmts.truncate(mark);
                    return Err(JitMutatorError::UnsupportedConstruct(String::from(
                        "effectful bool/int equality requires general tier",
                    )));
                }
                return Ok(Some(MutatorExpr::Const(i64::from(!is_eq))));
            }
        }
        let l_bytes = self.extract_const_bytes(lhs)?;
        let r_bytes = self.extract_const_bytes(rhs)?;
        if let (Some(b1), Some(b2)) = (&l_bytes, &r_bytes) {
            let eq = b1 == b2;
            return Ok(Some(MutatorExpr::Const(i64::from(if is_eq { eq } else { !eq }))));
        }
        if let Some(bytes) = &r_bytes {
            if let LuaAstExpr::Ident(n) = lhs {
                if let Some(vid) = self.single_byte_var(n)? {
                    if bytes.len() != 1 {
                        return Ok(Some(MutatorExpr::Const(i64::from(!is_eq))));
                    }
                    let b_lit = Box::new(MutatorExpr::Const(i64::from(bytes[0])));
                    return Ok(Some(if is_eq {
                        MutatorExpr::CmpEq(Box::new(MutatorExpr::Var(vid)), b_lit)
                    } else {
                        MutatorExpr::CmpNe(Box::new(MutatorExpr::Var(vid)), b_lit)
                    }));
                }
            }
            if let Some((s, e)) = self.try_extract_buf_range(lhs)? {
                return self.build_slice_bytes_cmp_expr(s, e, bytes, is_eq).map(Some);
            }
            if let Some(cmp) = self.try_lower_dyn_bytes_cmp(lhs, bytes, is_eq)? {
                return Ok(Some(cmp));
            }
        }
        if let Some(bytes) = &l_bytes {
            if let LuaAstExpr::Ident(n) = rhs {
                if let Some(vid) = self.single_byte_var(n)? {
                    if bytes.len() != 1 {
                        return Ok(Some(MutatorExpr::Const(i64::from(!is_eq))));
                    }
                    let b_lit = Box::new(MutatorExpr::Const(i64::from(bytes[0])));
                    return Ok(Some(if is_eq {
                        MutatorExpr::CmpEq(Box::new(MutatorExpr::Var(vid)), b_lit)
                    } else {
                        MutatorExpr::CmpNe(Box::new(MutatorExpr::Var(vid)), b_lit)
                    }));
                }
            }
            if let Some((s, e)) = self.try_extract_buf_range(rhs)? {
                return self.build_slice_bytes_cmp_expr(s, e, bytes, is_eq).map(Some);
            }
            if let Some(cmp) = self.try_lower_dyn_bytes_cmp(rhs, bytes, is_eq)? {
                return Ok(Some(cmp));
            }
        }
        Ok(None)
    }

    pub(super) fn lower_str_find_scalar_expr(
        &mut self,
        args: &[LuaAstExpr],
    ) -> Result<MutatorExpr, JitMutatorError> {
        let haystack_dyn_slot = self.resolve_str_find_haystack_slot(&args[0], None)?;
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
        } else {
            return Err(JitMutatorError::UnsupportedConstruct(format!(
                "unsupported inline string.find pattern expression: {:?}",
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
        let find_expr = MutatorExpr::BufFind {
            haystack_dyn_slot,
            needle_is_dyn,
            needle_idx,
            init: Box::new(init_1based),
            plain,
            cap_slot: None,
        };
        Ok(MutatorExpr::Ushr(Box::new(find_expr), Box::new(MutatorExpr::Const(32))))
    }

    fn lower_call_expr(&mut self, expr: &LuaAstExpr) -> Result<MutatorExpr, JitMutatorError> {
        if let Some(inlined) = self.try_lower_pure_local_func_expr(expr)? {
            return Ok(inlined);
        }
        let (name, args) = self.resolve_call(expr)?;
        if let Some(st_expr) = self.try_lower_state_op_call(&name, &args)? {
            return Ok(st_expr);
        }
        match name.as_str() {
            "math.floor" if args.len() == 1 => {
                if let LuaAstExpr::Binary { op: LuaTok::Slash, lhs, rhs } = &args[0] {
                    let mut l = Box::new(self.lower_expr(lhs)?);
                    let mark = self.pending_cond_stmts.len();
                    let r_raw = Box::new(self.lower_expr(rhs)?);
                    if self.pending_cond_stmts.len() > mark && expr_has_observable_effect(&l) {
                        let tmp = self.alloc_anon_var();
                        self.pending_cond_stmts
                            .insert(mark, MutatorStmt::AssignVar { var: tmp, expr: *l });
                        l = Box::new(MutatorExpr::Var(tmp));
                    }
                    let r = self.trap_zero_divisor(
                        r_raw,
                        "bad argument #1 to 'floor' (number has no integer representation)",
                    )?;
                    return Ok(MutatorExpr::Div(l, r));
                }
            }
            "string.len" | "buf:len" if args.len() == 1 => {
                return self.lower_len_op(&args[0]);
            }
            "assert" if !args.is_empty() => {
                return self.lower_assert_expr(&args, false);
            }
            "string.find" | "buf:find"
                if args.len() >= 2 && self.can_str_find_haystack(&args[0])? =>
            {
                return self.lower_str_find_scalar_expr(&args);
            }
            "luafl.find_random" | "luafl.find_balanced" | "luafl.find_top_level"
                if args.len() >= 2 && self.can_str_find_haystack(&args[0])? =>
            {
                let fe = self.emit_intrinsic_find_expr(&name, &args, None, None)?;
                return Ok(MutatorExpr::Ushr(Box::new(fe), Box::new(MutatorExpr::Const(32))));
            }
            "luafl.bit_read" | "boajit.bit_read"
                if args.len() == 3 && self.can_str_find_haystack(&args[0])? =>
            {
                return self.lower_bit_read_call(&args);
            }
            "luafl.u64_leb128" | "boajit.u64_leb128"
                if !args.is_empty() && self.can_str_find_haystack(&args[0])? =>
            {
                return self
                    .lower_u64_leb128_call(&args, super::lua_intrinsics::FIND_MODE_U64_LEB128_VAL);
            }
            "string.byte" | "buf:byte" if !args.is_empty() && args.len() <= 2 => {
                if let Some(byte_expr) = self.lower_str_byte_call(&args)? {
                    return Ok(byte_expr);
                }
            }
            "luafl.u16_be" | "luafl.u16_le" | "luafl.u24_be" | "luafl.u24_le" | "luafl.u32_be"
            | "luafl.u32_le" | "luafl.u64_be" | "luafl.u64_le" | "string.unpack" => {
                if let Some(read_expr) = self.lower_int_unpack_or_read_call(&name, &args)? {
                    return Ok(read_expr);
                }
            }
            "luafl.crc32" | "luafl.adler32" if !args.is_empty() && args.len() <= 3 => {
                return self.lower_checksum_call(&name, &args);
            }
            "tonumber" if args.len() == 1 => {
                if let Some(val) = self.try_lower_tonumber_call(&args[0])? {
                    return Ok(val);
                }
            }
            _ => {}
        }
        let lowered_args = self.eval_call_args_ordered(&args)?;
        if let Some(pure_expr) = self.try_lower_pure_scalar_call(name.as_str(), lowered_args)? {
            return Ok(pure_expr);
        }
        Err(JitMutatorError::UnsupportedConstruct(format!(
            "unsupported scalar call '{name}' in Lua mutator"
        )))
    }

    fn try_lower_tonumber_call(
        &mut self,
        arg: &LuaAstExpr,
    ) -> Result<Option<MutatorExpr>, JitMutatorError> {
        if let Some(bytes) = self.extract_const_bytes(arg)? {
            if let Some(parsed) = super::host_helpers::parse_tier_a_tonumber_bytes(&bytes) {
                return Ok(Some(MutatorExpr::Const(parsed)));
            }
            let msg = if super::host_helpers::is_lua_valid_number_bytes(&bytes) {
                "float tonumber() literal requires general tier"
            } else {
                "nil tonumber() literal requires general tier"
            };
            return Err(JitMutatorError::UnsupportedConstruct(String::from(msg)));
        }
        if let LuaAstExpr::Ident(sname) = arg {
            if let Some(SymbolState::DynBytes { slot }) = self.symbol_state(sname)?.cloned() {
                return Ok(Some(MutatorExpr::DynBytesGetByte1 {
                    slot,
                    index: Box::new(MutatorExpr::Const(i64::MIN)),
                }));
            }
        }
        Ok(None)
    }

    fn eval_call_args_ordered(
        &mut self,
        args: &[LuaAstExpr],
    ) -> Result<Vec<MutatorExpr>, JitMutatorError> {
        let mut lowered_args = Vec::with_capacity(args.len());
        for a in args {
            let pending_mark = self.pending_cond_stmts.len();
            let next_e = self.lower_expr(a)?;
            if self.pending_cond_stmts.len() > pending_mark {
                let mut insert_at = pending_mark;
                for prev in &mut lowered_args {
                    if expr_has_observable_effect(prev) {
                        let tmp = self.alloc_anon_var();
                        let old = core::mem::replace(prev, MutatorExpr::Var(tmp));
                        self.pending_cond_stmts
                            .insert(insert_at, MutatorStmt::AssignVar { var: tmp, expr: old });
                        insert_at += 1;
                    }
                }
            }
            lowered_args.push(next_e);
        }
        Ok(lowered_args)
    }
}
