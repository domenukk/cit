//! Pure scalar builtin lowering (`math.*`, `bit32.*`), constant table folding & bounds proofs,
//! and Lua 5.4 truthiness (`ScalarKind`) inference for [`LuaMutatorLowerer`].

use std::collections::HashMap;

use rustc_hash::FxHashMap;

use super::super::lua_lower::{ConstScalarVal, LuaMutatorLowerer, ScalarKind, SymbolState};
use super::super::lua_parser::{LuaAstExpr, LuaAstStmt, LuaTok};
use super::super::{JitMutatorError, MutatorExpr, MutatorStmt};

/// Unsigned 32-bit mask enforcing ISO Lua `bit32.*` return domain (`0..=4_294_967_295`).
const U32_MASK: i64 = 0xFFFF_FFFF;

/// Wrap `expr` with `& 0xFFFF_FFFF` (constant-folded when possible).
#[inline]
pub(in crate::mutator_jit) fn mask_u32_expr(expr: MutatorExpr) -> MutatorExpr {
    match expr {
        MutatorExpr::Const(c) => MutatorExpr::Const(c & U32_MASK),
        MutatorExpr::BitAnd(_, ref r) if matches!(**r, MutatorExpr::Const(c) if (c & !U32_MASK) == 0 && c >= 0) => {
            expr
        }
        other => MutatorExpr::BitAnd(Box::new(other), Box::new(MutatorExpr::Const(U32_MASK))),
    }
}

/// Deduplicate `(key, val)` pairs with Lua last-write-wins semantics while preserving key order.
#[must_use]
pub(in crate::mutator_jit) fn dedup_const_int_pairs(raw: Vec<(i64, i64)>) -> Vec<(i64, i64)> {
    let mut out: Vec<(i64, i64)> = Vec::with_capacity(raw.len());
    for (k, v) in raw {
        if let Some(slot) = out.iter_mut().find(|(ek, _)| *ek == k) {
            slot.1 = v;
        } else {
            out.push((k, v));
        }
    }
    out
}

/// Compute exact Lua 1-based sequence prefix length `#t` for a deduplicated integer map.
#[must_use]
pub(in crate::mutator_jit) fn const_int_map_seq_len(pairs: &[(i64, i64)]) -> i64 {
    let mut n = 0i64;
    while pairs.iter().any(|&(k, _)| k == n + 1) {
        n += 1;
    }
    n
}

/// Return `Some((min_k, max_k))` if `pairs` covers every integer in `min_k..=max_k` with no holes.
#[must_use]
pub(in crate::mutator_jit) fn contiguous_key_span(pairs: &[(i64, i64)]) -> Option<(i64, i64)> {
    let &(first_k, _) = pairs.first()?;
    let (mut lo, mut hi) = (first_k, first_k);
    for &(k, _) in pairs.iter().skip(1) {
        lo = lo.min(k);
        hi = hi.max(k);
    }
    let span = hi.checked_sub(lo)?.checked_add(1)?;
    (span == pairs.len() as i64).then_some((lo, hi))
}

fn infer_static_expr_bounds(
    expr: &MutatorExpr,
    var_bounds: &HashMap<u32, (i64, i64)>,
) -> Option<(i64, i64)> {
    match expr {
        MutatorExpr::Const(c) => Some((*c, *c)),
        MutatorExpr::Var(v) => var_bounds.get(v).copied(),
        MutatorExpr::GetByte0(_)
        | MutatorExpr::GetByte1(_)
        | MutatorExpr::DynBytesGetByte1 { .. } => Some((0, 255)),
        MutatorExpr::ReadU16Be1(_) | MutatorExpr::ReadU16Le1(_) => Some((0, 65_535)),
        MutatorExpr::RandBelow(b) => {
            let (blo, bhi) = infer_static_expr_bounds(b, var_bounds)?;
            (blo >= 1 && bhi >= blo).then_some((0, bhi - 1))
        }
        MutatorExpr::Mod(_, r) => {
            if let MutatorExpr::Const(m) = **r {
                (m >= 1).then_some((0, m - 1))
            } else {
                None
            }
        }
        MutatorExpr::BitAnd(l, r) => match (&**l, &**r) {
            (_, MutatorExpr::Const(m)) | (MutatorExpr::Const(m), _) if *m >= 0 => Some((0, *m)),
            _ => None,
        },
        MutatorExpr::Ushr(l, r) => {
            let MutatorExpr::Const(s) = **r else { return None };
            if !(1..64).contains(&s) {
                return None;
            }
            if let Some((llo, lhi)) = infer_static_expr_bounds(l, var_bounds) {
                if llo >= 0 {
                    return Some((llo >> s, lhi >> s));
                }
            }
            Some((0, (u64::MAX >> (s as u32)) as i64))
        }
        MutatorExpr::Add(l, r) => {
            let ((llo, lhi), (rlo, rhi)) = (
                infer_static_expr_bounds(l, var_bounds)?,
                infer_static_expr_bounds(r, var_bounds)?,
            );
            Some((llo.checked_add(rlo)?, lhi.checked_add(rhi)?))
        }
        MutatorExpr::Sub(l, r) => {
            let ((llo, lhi), (rlo, rhi)) = (
                infer_static_expr_bounds(l, var_bounds)?,
                infer_static_expr_bounds(r, var_bounds)?,
            );
            Some((llo.checked_sub(rhi)?, lhi.checked_sub(rlo)?))
        }
        MutatorExpr::Select { then_val, else_val, .. } => {
            let ((tlo, thi), (elo, ehi)) = (
                infer_static_expr_bounds(then_val, var_bounds)?,
                infer_static_expr_bounds(else_val, var_bounds)?,
            );
            Some((tlo.min(elo), thi.max(ehi)))
        }
        _ => None,
    }
}

/// Return `true` if every runtime value of `idx` is guaranteed to hit an existing key in `pairs`
/// (so indexing the table can NEVER yield Lua `nil`).
#[must_use]
pub(in crate::mutator_jit) fn is_const_int_map_hit_proven(
    pairs: &[(i64, i64)],
    idx: &MutatorExpr,
    var_bounds: &HashMap<u32, (i64, i64)>,
) -> bool {
    if let MutatorExpr::Const(k) = idx {
        return pairs.iter().any(|&(pk, _)| pk == *k);
    }
    let Some((map_lo, map_hi)) = contiguous_key_span(pairs) else {
        return false;
    };
    let Some((idx_lo, idx_hi)) = infer_static_expr_bounds(idx, var_bounds) else {
        return false;
    };
    idx_lo >= map_lo && idx_hi <= map_hi
}

/// Return `true` if `stmts` contains any unshadowed assignment targeting `target`.
#[must_use]
pub(in crate::mutator_jit) fn stmts_assign_local_name(stmts: &[LuaAstStmt], target: &str) -> bool {
    for stmt in stmts {
        match stmt {
            LuaAstStmt::Local { names, .. } => {
                if names.iter().any(|raw| raw.split('\0').next().unwrap_or(raw.as_str()) == target)
                {
                    return false;
                }
            }
            LuaAstStmt::FuncDecl { name, .. } if name == target => return false,
            LuaAstStmt::Assign { targets, .. } => {
                if targets.iter().any(|t| matches!(t, LuaAstExpr::Ident(n) if n == target)) {
                    return true;
                }
            }
            LuaAstStmt::If { then_body, else_body, .. } => {
                if stmts_assign_local_name(then_body, target)
                    || stmts_assign_local_name(else_body, target)
                {
                    return true;
                }
            }
            LuaAstStmt::While { body, .. }
            | LuaAstStmt::RepeatUntil { body, .. }
            | LuaAstStmt::DoBlock(body) => {
                if stmts_assign_local_name(body, target) {
                    return true;
                }
            }
            LuaAstStmt::ForRange { var, body, .. }
                if var != target && stmts_assign_local_name(body, target) =>
            {
                return true;
            }
            LuaAstStmt::ForIn { vars, body, .. }
                if !vars.iter().any(|v| v == target) && stmts_assign_local_name(body, target) =>
            {
                return true;
            }
            _ => {}
        }
    }
    false
}

/// Return `true` if evaluating `expr` mutates PRNG/state or may raise an error.
#[must_use]
pub(in crate::mutator_jit) fn expr_has_observable_effect(expr: &MutatorExpr) -> bool {
    match expr {
        MutatorExpr::RandBelow(_)
        | MutatorExpr::BufFind { .. }
        | MutatorExpr::StateOp { .. }
        | MutatorExpr::Assert { .. } => true,
        MutatorExpr::GetByte0(e)
        | MutatorExpr::GetByte1(e)
        | MutatorExpr::ReadU16Be1(e)
        | MutatorExpr::ReadU16Le1(e)
        | MutatorExpr::ReadU32Be1(e)
        | MutatorExpr::ReadU32Le1(e)
        | MutatorExpr::IsInBounds1 { offset: e, .. }
        | MutatorExpr::BitNot(e)
        | MutatorExpr::DynBytesGetByte1 { index: e, .. }
        | MutatorExpr::IntListGet1 { index: e, .. } => expr_has_observable_effect(e),
        MutatorExpr::ReadOrDefault1 { offset: a, default_val: b, .. }
        | MutatorExpr::Crc32Range1 { start: a, end: b, .. }
        | MutatorExpr::Adler32Range1 { start: a, end: b, .. }
        | MutatorExpr::ConstIntLookup { idx: a, default_val: b, .. }
        | MutatorExpr::Add(a, b)
        | MutatorExpr::Sub(a, b)
        | MutatorExpr::Mul(a, b)
        | MutatorExpr::Div(a, b)
        | MutatorExpr::Mod(a, b)
        | MutatorExpr::BitAnd(a, b)
        | MutatorExpr::BitOr(a, b)
        | MutatorExpr::BitXor(a, b)
        | MutatorExpr::Shl(a, b)
        | MutatorExpr::Shr(a, b)
        | MutatorExpr::Ushr(a, b)
        | MutatorExpr::CmpEq(a, b)
        | MutatorExpr::CmpNe(a, b)
        | MutatorExpr::CmpLt(a, b)
        | MutatorExpr::CmpLe(a, b)
        | MutatorExpr::CmpGt(a, b)
        | MutatorExpr::CmpGe(a, b)
        | MutatorExpr::CmpUlt(a, b) => {
            expr_has_observable_effect(a) || expr_has_observable_effect(b)
        }
        MutatorExpr::SliceBoundIndex1 { start: a, end: b, rel_offset: c, .. }
        | MutatorExpr::Select { cond: a, then_val: b, else_val: c } => {
            expr_has_observable_effect(a)
                || expr_has_observable_effect(b)
                || expr_has_observable_effect(c)
        }
        _ => false,
    }
}

/// Hard upper bound on total [`MutatorExpr`] AST nodes per lowered Tier-A expression before
/// delegating cleanly to the general Cranelift tier (`O(N)` compile-time & memory guarantee).
pub(in crate::mutator_jit) const MAX_TIER_A_EXPR_NODES: usize = 2_048;

fn is_leaf_expr(expr: &MutatorExpr) -> bool {
    matches!(
        expr,
        MutatorExpr::Const(_)
            | MutatorExpr::Var(_)
            | MutatorExpr::BufLen
            | MutatorExpr::MaxSize
            | MutatorExpr::DynBytesLen { .. }
            | MutatorExpr::IntListLen { .. }
    )
}

impl LuaMutatorLowerer {
    /// Materialize a non-leaf expression into a fresh SSA variable so it executes exactly once
    /// and never causes exponential AST duplication in chained `math.min` / `math.max` / `math.abs`.
    pub(in crate::mutator_jit) fn materialize_expr_once(
        &mut self,
        expr: MutatorExpr,
    ) -> Result<MutatorExpr, JitMutatorError> {
        if is_leaf_expr(&expr) {
            return Ok(expr);
        }
        if self.lazy_expr_depth > 0 {
            if expr_has_observable_effect(&expr) {
                return Err(JitMutatorError::UnsupportedConstruct(String::from(
                    "effectful operand in multi-use builtin inside lazy/loop condition requires general tier",
                )));
            }
            if expr_node_budget(&expr, 16) {
                return Ok(expr);
            }
            return Err(JitMutatorError::UnsupportedConstruct(String::from(
                "deep nested multi-use builtin inside lazy/loop condition requires general tier",
            )));
        }
        let tmp = self.alloc_anon_var();
        if let Some(bounds) = infer_static_expr_bounds(&expr, &self.var_static_bounds) {
            self.var_static_bounds.insert(tmp, bounds);
        }
        self.pending_cond_stmts.push(MutatorStmt::AssignVar { var: tmp, expr });
        Ok(MutatorExpr::Var(tmp))
    }

    /// Lower a pure scalar builtin (`math.*`, `bit32.*`, `luafl.rand_*`, `tonumber`).
    pub(in crate::mutator_jit) fn try_lower_pure_scalar_call(
        &mut self,
        name: &str,
        mut args: Vec<MutatorExpr>,
    ) -> Result<Option<MutatorExpr>, JitMutatorError> {
        match (name, args.len()) {
            ("luafl.rand_below" | "boajit.rand_below", 1) => {
                Ok(Some(MutatorExpr::RandBelow(Box::new(args.remove(0)))))
            }
            ("math.random", 1) => Ok(Some(MutatorExpr::Add(
                Box::new(MutatorExpr::RandBelow(Box::new(args.remove(0)))),
                Box::new(MutatorExpr::Const(1)),
            ))),
            ("math.random" | "luafl.rand_between" | "boajit.rand_between", 2) => {
                let raw_lo = args.remove(0);
                let raw_hi = args.remove(0);
                let lo = self.materialize_expr_once(raw_lo)?;
                let hi = if expr_has_observable_effect(&raw_hi) && !is_leaf_expr(&lo) {
                    self.materialize_expr_once(raw_hi)?
                } else {
                    raw_hi
                };
                let span = MutatorExpr::Add(
                    Box::new(MutatorExpr::Sub(Box::new(hi), Box::new(lo.clone()))),
                    Box::new(MutatorExpr::Const(1)),
                );
                Ok(Some(MutatorExpr::Add(
                    Box::new(lo),
                    Box::new(MutatorExpr::RandBelow(Box::new(span))),
                )))
            }
            ("math.min" | "math.max", n) if n >= 1 => {
                let is_min = name == "math.min";
                let mut eval_args = Vec::with_capacity(n);
                for a in args {
                    eval_args.push(self.materialize_expr_once(a)?);
                }
                let mut iter = eval_args.into_iter();
                let mut acc = iter.next().unwrap_or(MutatorExpr::Const(0));
                for next in iter {
                    if let (MutatorExpr::Const(ca), MutatorExpr::Const(cb)) = (&acc, &next) {
                        acc = MutatorExpr::Const(if is_min {
                            (*ca).min(*cb)
                        } else {
                            (*ca).max(*cb)
                        });
                        continue;
                    }
                    let cond = if is_min {
                        MutatorExpr::CmpLt(Box::new(acc.clone()), Box::new(next.clone()))
                    } else {
                        MutatorExpr::CmpGt(Box::new(acc.clone()), Box::new(next.clone()))
                    };
                    let sel = MutatorExpr::Select {
                        cond: Box::new(cond),
                        then_val: Box::new(acc),
                        else_val: Box::new(next),
                    };
                    acc = self.materialize_expr_once(sel)?;
                }
                Ok(Some(acc))
            }
            ("math.floor" | "math.ceil" | "math.tointeger" | "tonumber", 1) => {
                Ok(Some(args.remove(0)))
            }
            ("math.ult", 2) => {
                let a = args.remove(0);
                let b = args.remove(0);
                Ok(Some(MutatorExpr::CmpUlt(Box::new(a), Box::new(b))))
            }
            ("math.abs", 1) => {
                let raw = args.remove(0);
                if let MutatorExpr::Const(c) = raw {
                    return Ok(Some(MutatorExpr::Const(c.wrapping_abs())));
                }
                let x = self.materialize_expr_once(raw)?;
                Ok(Some(MutatorExpr::Select {
                    cond: Box::new(MutatorExpr::CmpLt(
                        Box::new(x.clone()),
                        Box::new(MutatorExpr::Const(0)),
                    )),
                    then_val: Box::new(MutatorExpr::Sub(
                        Box::new(MutatorExpr::Const(0)),
                        Box::new(x.clone()),
                    )),
                    else_val: Box::new(x),
                }))
            }
            _ => self.try_lower_bit32_call(name, args),
        }
    }

    fn try_lower_bit32_call(
        &mut self,
        name: &str,
        mut args: Vec<MutatorExpr>,
    ) -> Result<Option<MutatorExpr>, JitMutatorError> {
        match (name, args.len()) {
            ("bit32.band", 0) => Ok(Some(MutatorExpr::Const(U32_MASK))),
            ("bit32.bor" | "bit32.bxor", 0) => Ok(Some(MutatorExpr::Const(0))),
            ("bit32.btest", 0) => Ok(Some(MutatorExpr::Const(1))),
            ("bit32.bxor" | "bit32.band" | "bit32.bor" | "bit32.btest", n) if n >= 1 => {
                let mut acc = args.remove(0);
                for next in args {
                    acc = match name {
                        "bit32.bxor" => MutatorExpr::BitXor(Box::new(acc), Box::new(next)),
                        "bit32.bor" => MutatorExpr::BitOr(Box::new(acc), Box::new(next)),
                        _ => MutatorExpr::BitAnd(Box::new(acc), Box::new(next)),
                    };
                }
                let masked = mask_u32_expr(acc);
                if name == "bit32.btest" {
                    Ok(Some(MutatorExpr::CmpNe(Box::new(masked), Box::new(MutatorExpr::Const(0)))))
                } else {
                    Ok(Some(masked))
                }
            }
            ("bit32.bnot", 1) => {
                let x = args.remove(0);
                if let MutatorExpr::Const(c) = x {
                    return Ok(Some(MutatorExpr::Const((!c) & U32_MASK)));
                }
                Ok(Some(MutatorExpr::BitXor(
                    Box::new(mask_u32_expr(x)),
                    Box::new(MutatorExpr::Const(U32_MASK)),
                )))
            }
            ("bit32.lshift" | "bit32.rshift", 2) => {
                let is_left = name == "bit32.lshift";
                let x = mask_u32_expr(args.remove(0));
                let disp = args.remove(0);
                if let (MutatorExpr::Const(cx), MutatorExpr::Const(cd)) = (&x, &disp) {
                    let u = *cx as u32;
                    let out = eval_const_bit32_shift(u, *cd, is_left, false);
                    return Ok(Some(MutatorExpr::Const(i64::from(out))));
                }
                let shifted = if is_left {
                    MutatorExpr::Shl(Box::new(x), Box::new(disp))
                } else {
                    MutatorExpr::Ushr(Box::new(x), Box::new(disp))
                };
                Ok(Some(mask_u32_expr(shifted)))
            }
            ("bit32.arshift", 2) => {
                let raw_x = args.remove(0);
                let raw_d = args.remove(0);
                if let (MutatorExpr::Const(cx), MutatorExpr::Const(cd)) = (&raw_x, &raw_d) {
                    let out = eval_const_bit32_shift(*cx as u32, *cd, false, true);
                    return Ok(Some(MutatorExpr::Const(i64::from(out))));
                }
                if let MutatorExpr::Const(cd) = raw_d {
                    return Ok(Some(build_bit32_arshift_const_disp(raw_x, cd)));
                }
                let x = self.materialize_expr_once(raw_x)?;
                let d = self.materialize_expr_once(raw_d)?;
                let s32 = MutatorExpr::Shr(
                    Box::new(MutatorExpr::Shl(
                        Box::new(x.clone()),
                        Box::new(MutatorExpr::Const(32)),
                    )),
                    Box::new(MutatorExpr::Const(32)),
                );
                let clamped = MutatorExpr::Select {
                    cond: Box::new(MutatorExpr::CmpGt(
                        Box::new(d.clone()),
                        Box::new(MutatorExpr::Const(31)),
                    )),
                    then_val: Box::new(MutatorExpr::Const(31)),
                    else_val: Box::new(d.clone()),
                };
                let pos_res = mask_u32_expr(MutatorExpr::Shr(Box::new(s32), Box::new(clamped)));
                // For `d < 0`, `Ushr(u32, d)` shifts left by `-d` for `-31..=-1` and yields `0` for `<= -32` (including `i64::MIN`).
                let neg_res = mask_u32_expr(MutatorExpr::Ushr(
                    Box::new(mask_u32_expr(x)),
                    Box::new(d.clone()),
                ));
                Ok(Some(MutatorExpr::Select {
                    cond: Box::new(MutatorExpr::CmpLt(
                        Box::new(d),
                        Box::new(MutatorExpr::Const(0)),
                    )),
                    then_val: Box::new(neg_res),
                    else_val: Box::new(pos_res),
                }))
            }
            _ => Ok(None),
        }
    }

    /// Evaluate a compile-time constant integer expression when possible (e.g. `-1`, `1 << 4`, `K.MIN`).
    pub(in crate::mutator_jit) fn try_eval_const_int(
        &self,
        expr: &LuaAstExpr,
    ) -> Result<Option<i64>, JitMutatorError> {
        match expr {
            LuaAstExpr::Int(v) => Ok(Some(*v)),
            LuaAstExpr::Field(obj, field) => {
                if let LuaAstExpr::Ident(name) = &**obj {
                    if name == "math" {
                        return Ok(match field.as_str() {
                            "maxinteger" => Some(i64::MAX),
                            "mininteger" => Some(i64::MIN),
                            _ => None,
                        });
                    }
                    if let Some(SymbolState::ConstStrMap(map)) = self.symbol_state(name)? {
                        if let Some(ConstScalarVal::Int(v)) = map.get(field.as_bytes()) {
                            return Ok(Some(*v));
                        }
                    }
                }
                Ok(None)
            }
            LuaAstExpr::Unary { op, expr: inner } => {
                let Some(v) = self.try_eval_const_int(inner)? else { return Ok(None) };
                Ok(match op {
                    LuaTok::LParen => Some(v),
                    LuaTok::Minus => Some(v.wrapping_neg()),
                    LuaTok::Tilde => Some(!v),
                    _ => None,
                })
            }
            LuaAstExpr::Binary { op, lhs, rhs } => {
                let (Some(a), Some(b)) =
                    (self.try_eval_const_int(lhs)?, self.try_eval_const_int(rhs)?)
                else {
                    return Ok(None);
                };
                Ok(match op {
                    LuaTok::Plus => Some(a.wrapping_add(b)),
                    LuaTok::Minus => Some(a.wrapping_sub(b)),
                    LuaTok::Star => Some(a.wrapping_mul(b)),
                    LuaTok::Amp => Some(a & b),
                    LuaTok::Pipe => Some(a | b),
                    LuaTok::Tilde => Some(a ^ b),
                    LuaTok::Shl => Some(if b <= -64 || b >= 64 {
                        0
                    } else if b >= 0 {
                        a.wrapping_shl(b as u32)
                    } else {
                        ((a as u64) >> ((-b) as u32)) as i64
                    }),
                    LuaTok::Shr => Some(if b <= -64 || b >= 64 {
                        0
                    } else if b >= 0 {
                        ((a as u64) >> (b as u32)) as i64
                    } else {
                        a.wrapping_shl((-b) as u32)
                    }),
                    _ => None,
                })
            }
            _ => Ok(None),
        }
    }

    /// Try to lower `LuaAstExpr::TableMap(pairs)` into either a `ConstIntMap` or a string-keyed `ConstStrMap`.
    pub(in crate::mutator_jit) fn lower_table_map_symbol(
        &self,
        pairs: &[(Option<LuaAstExpr>, LuaAstExpr)],
    ) -> Result<SymbolState, JitMutatorError> {
        let all_str_keys = !pairs.is_empty()
            && pairs.iter().all(|(k_opt, _)| matches!(k_opt, Some(LuaAstExpr::Str(_))));
        if all_str_keys {
            let mut map = FxHashMap::default();
            let mut valid = true;
            for (k_opt, v_ast) in pairs {
                let Some(LuaAstExpr::Str(k_bytes)) = k_opt else {
                    valid = false;
                    break;
                };
                if matches!(v_ast, LuaAstExpr::Nil) {
                    map.remove(k_bytes);
                } else if let Some(iv) = self.try_eval_const_int(v_ast)? {
                    map.insert(k_bytes.clone(), ConstScalarVal::Int(iv));
                } else if let LuaAstExpr::Bool(bv) = v_ast {
                    map.insert(k_bytes.clone(), ConstScalarVal::Bool(*bv));
                } else if let Some(sb) = self.extract_const_bytes(v_ast)? {
                    map.insert(k_bytes.clone(), ConstScalarVal::Bytes(sb));
                } else {
                    valid = false;
                    break;
                }
            }
            if valid {
                return Ok(SymbolState::ConstStrMap(map));
            }
        }

        let mut kvs = Vec::with_capacity(pairs.len());
        let mut seq_idx = 1i64;
        for (k_opt, v_ast) in pairs {
            let k = match k_opt {
                None => {
                    let cur = seq_idx;
                    seq_idx += 1;
                    cur
                }
                Some(k_ast) => self.try_eval_const_int(k_ast)?.ok_or_else(|| {
                    JitMutatorError::UnsupportedConstruct(String::from(
                        "non-integer key/value in table map literal",
                    ))
                })?,
            };
            let v = self.try_eval_const_int(v_ast)?.ok_or_else(|| {
                JitMutatorError::UnsupportedConstruct(String::from(
                    "non-integer key/value in table map literal",
                ))
            })?;
            kvs.push((k, v));
        }
        Ok(SymbolState::ConstIntMap { pairs: dedup_const_int_pairs(kvs), default_val: 0 })
    }

    /// Infer the Lua 5.4 scalar domain (`ScalarKind`) produced by lowering `expr` as a scalar.
    pub(in crate::mutator_jit) fn infer_scalar_kind(
        &self,
        expr: &LuaAstExpr,
    ) -> Result<ScalarKind, JitMutatorError> {
        match expr {
            LuaAstExpr::Nil => Ok(ScalarKind::AlwaysNil),
            LuaAstExpr::Bool(_) => Ok(ScalarKind::Bool),
            LuaAstExpr::Int(_) => Ok(ScalarKind::Int),
            LuaAstExpr::Ident(name) => {
                if self.is_max_size_name(name) {
                    return Ok(ScalarKind::Int);
                }
                Ok(match self.symbol_state(name)? {
                    Some(SymbolState::Scalar { kind, .. }) => *kind,
                    _ => ScalarKind::Int,
                })
            }
            LuaAstExpr::Field(obj, field) => {
                if let LuaAstExpr::Ident(name) = &**obj {
                    if let Some(SymbolState::ConstStrMap(map)) = self.symbol_state(name)? {
                        return Ok(match map.get(field.as_bytes()) {
                            Some(ConstScalarVal::Bool(_)) => ScalarKind::Bool,
                            Some(ConstScalarVal::Int(_)) => ScalarKind::Int,
                            _ => ScalarKind::AlwaysNil,
                        });
                    }
                }
                Ok(ScalarKind::Int)
            }
            LuaAstExpr::Unary { op, expr: inner } => match op {
                LuaTok::LParen => self.infer_scalar_kind(inner),
                LuaTok::KwNot => Ok(ScalarKind::Bool),
                LuaTok::Hash | LuaTok::Minus | LuaTok::Tilde => Ok(ScalarKind::Int),
                _ => Ok(ScalarKind::Ambiguous),
            },
            LuaAstExpr::Binary { op, lhs, rhs } => self.infer_binary_scalar_kind(op, lhs, rhs),
            LuaAstExpr::Call { .. } => self.infer_call_scalar_kind(expr),
            _ => Ok(ScalarKind::Int),
        }
    }

    fn infer_binary_scalar_kind(
        &self,
        op: &LuaTok,
        lhs: &LuaAstExpr,
        rhs: &LuaAstExpr,
    ) -> Result<ScalarKind, JitMutatorError> {
        match op {
            LuaTok::EqEq
            | LuaTok::TildeEq
            | LuaTok::Lt
            | LuaTok::LtEq
            | LuaTok::Gt
            | LuaTok::GtEq => Ok(ScalarKind::Bool),
            LuaTok::KwAnd => {
                let lk = self.infer_scalar_kind(lhs)?;
                let rk = self.infer_scalar_kind(rhs)?;
                Ok(match (lk, rk) {
                    (ScalarKind::AlwaysNil, _) => ScalarKind::AlwaysNil,
                    (ScalarKind::Int, other) => other,
                    (ScalarKind::Bool | ScalarKind::NullablePosInt, ScalarKind::Bool) => {
                        ScalarKind::Bool
                    }
                    (
                        ScalarKind::Bool | ScalarKind::NullablePosInt,
                        ScalarKind::NullablePosInt | ScalarKind::AlwaysNil,
                    ) => ScalarKind::NullablePosInt,
                    _ => ScalarKind::Ambiguous,
                })
            }
            LuaTok::KwOr => {
                if let LuaAstExpr::Binary { op: LuaTok::KwAnd, rhs: then_ast, .. } = lhs {
                    let tk = self.infer_scalar_kind(then_ast)?;
                    let ek = self.infer_scalar_kind(rhs)?;
                    if tk == ScalarKind::Int {
                        return Ok(tk.join(ek));
                    }
                }
                let lk = self.infer_scalar_kind(lhs)?;
                let rk = self.infer_scalar_kind(rhs)?;
                if self.is_nullable_int_read_call(lhs) && rk == ScalarKind::Int {
                    return Ok(ScalarKind::Int);
                }
                Ok(match (lk, rk) {
                    (ScalarKind::Int, _) => ScalarKind::Int,
                    (ScalarKind::AlwaysNil, other) => other,
                    (ScalarKind::NullablePosInt, ScalarKind::Int) => ScalarKind::Int,
                    (ScalarKind::Bool, ScalarKind::Bool) => ScalarKind::Bool,
                    (ScalarKind::Bool, ScalarKind::Int)
                        if matches!(lhs, LuaAstExpr::Bool(false)) =>
                    {
                        ScalarKind::Int
                    }
                    _ => lk.join(rk),
                })
            }
            _ => Ok(ScalarKind::Int),
        }
    }

    fn is_nullable_int_read_call(&self, expr: &LuaAstExpr) -> bool {
        if let LuaAstExpr::Index(base, _) = expr {
            return self.is_buf_expr(base);
        }
        let Ok((cname, _)) = self.resolve_call(expr) else {
            return false;
        };
        matches!(
            cname.as_str(),
            "string.byte"
                | "buf:byte"
                | "luafl.u16_be"
                | "luafl.u16_le"
                | "luafl.u24_be"
                | "luafl.u24_le"
                | "luafl.u32_be"
                | "luafl.u32_le"
                | "luafl.u64_be"
                | "luafl.u64_le"
        )
    }

    fn infer_call_scalar_kind(&self, expr: &LuaAstExpr) -> Result<ScalarKind, JitMutatorError> {
        let Ok((cname, cargs)) = self.resolve_call(expr) else {
            return Ok(ScalarKind::Int);
        };
        match cname.as_str() {
            "string.byte" | "buf:byte" => {
                if !cargs.is_empty() && cargs.len() <= 2 {
                    if let Some(bytes) = self.extract_const_bytes(&cargs[0])? {
                        let idx_opt = match cargs.get(1) {
                            None => Some(1i64),
                            Some(LuaAstExpr::Int(c)) => Some(*c),
                            _ => None,
                        };
                        if let Some(c) = idx_opt {
                            let len = bytes.len() as i64;
                            let eff =
                                if c < 0 { len.saturating_add(c).saturating_add(1) } else { c };
                            return Ok(if eff >= 1 && eff <= len {
                                ScalarKind::Int
                            } else {
                                ScalarKind::AlwaysNil
                            });
                        }
                    }
                }
                Ok(ScalarKind::Ambiguous)
            }
            "luafl.u16_be" | "luafl.u16_le" | "luafl.u24_be" | "luafl.u24_le" | "luafl.u32_be"
            | "luafl.u32_le" | "luafl.u64_be" | "luafl.u64_le" => Ok(ScalarKind::Ambiguous),
            "math.ult" | "bit32.btest" => Ok(ScalarKind::Bool),
            "string.find"
            | "buf:find"
            | "luafl.find_random"
            | "luafl.find_balanced"
            | "luafl.find_top_level" => Ok(ScalarKind::NullablePosInt),
            "assert" if !cargs.is_empty() => Ok(match self.infer_scalar_kind(&cargs[0])? {
                ScalarKind::Bool => ScalarKind::Bool,
                ScalarKind::Ambiguous => ScalarKind::Ambiguous,
                _ => ScalarKind::Int,
            }),
            "tonumber" if cargs.len() == 1 => {
                if let Some(bytes) = self.extract_const_bytes(&cargs[0])? {
                    return Ok(
                        if crate::mutator_jit::host_helpers::parse_tier_a_tonumber_bytes(&bytes)
                            .is_some()
                        {
                            ScalarKind::Int
                        } else {
                            ScalarKind::AlwaysNil
                        },
                    );
                }
                if matches!(&cargs[0], LuaAstExpr::Ident(n) if matches!(self.symbol_state(n)?, Some(SymbolState::DynBytes { .. })))
                {
                    return Ok(ScalarKind::Ambiguous);
                }
                self.infer_scalar_kind(&cargs[0])
            }
            "luafl.meta_get" | "luafl.tc_get" if cargs.len() < 2 => Ok(ScalarKind::Ambiguous),
            _ => {
                if let Some(def) = self.get_local_func(&cname) {
                    if let Some(LuaAstStmt::Return(Some(ret_ast))) = def.body.last() {
                        if def.body.len() == 1 {
                            return self.infer_scalar_kind(ret_ast);
                        }
                    }
                }
                Ok(ScalarKind::Int)
            }
        }
    }
}

fn eval_const_bit32_shift(u: u32, disp: i64, is_left: bool, arithmetic: bool) -> u32 {
    if arithmetic {
        if disp < 0 {
            let mag = disp.unsigned_abs();
            if mag >= 32 {
                0
            } else {
                u << (mag as u32)
            }
        } else if disp >= 31 {
            if (u as i32) < 0 {
                u32::MAX
            } else {
                0
            }
        } else {
            ((u as i32) >> (disp as u32)) as u32
        }
    } else {
        let shift_left = if disp >= 0 { is_left } else { !is_left };
        let mag = disp.unsigned_abs();
        if mag >= 32 {
            0
        } else if shift_left {
            u << (mag as u32)
        } else {
            u >> (mag as u32)
        }
    }
}

fn build_bit32_arshift_const_disp(x: MutatorExpr, cd: i64) -> MutatorExpr {
    if cd == 0 {
        return mask_u32_expr(x);
    }
    if cd < 0 {
        let mag = cd.unsigned_abs();
        if mag >= 32 {
            if expr_has_observable_effect(&x) {
                return MutatorExpr::BitAnd(Box::new(x), Box::new(MutatorExpr::Const(0)));
            }
            return MutatorExpr::Const(0);
        }
        return mask_u32_expr(MutatorExpr::Shl(
            Box::new(mask_u32_expr(x)),
            Box::new(MutatorExpr::Const(mag as i64)),
        ));
    }
    let eff = cd.min(31);
    let sext_hi = MutatorExpr::Shl(Box::new(x), Box::new(MutatorExpr::Const(32)));
    let sar = MutatorExpr::Shr(Box::new(sext_hi), Box::new(MutatorExpr::Const(eff)));
    MutatorExpr::Ushr(Box::new(sar), Box::new(MutatorExpr::Const(32)))
}

fn expr_node_budget(expr: &MutatorExpr, rem: usize) -> bool {
    if rem == 0 {
        return false;
    }
    match expr {
        MutatorExpr::Const(_)
        | MutatorExpr::Var(_)
        | MutatorExpr::BufLen
        | MutatorExpr::MaxSize
        | MutatorExpr::DynBytesLen { .. }
        | MutatorExpr::IntListLen { .. } => true,
        MutatorExpr::GetByte0(e)
        | MutatorExpr::GetByte1(e)
        | MutatorExpr::ReadU16Be1(e)
        | MutatorExpr::ReadU16Le1(e)
        | MutatorExpr::ReadU32Be1(e)
        | MutatorExpr::ReadU32Le1(e)
        | MutatorExpr::IsInBounds1 { offset: e, .. }
        | MutatorExpr::BitNot(e) => expr_node_budget(e, rem - 1),
        MutatorExpr::Add(a, b)
        | MutatorExpr::Sub(a, b)
        | MutatorExpr::Mul(a, b)
        | MutatorExpr::Div(a, b)
        | MutatorExpr::Mod(a, b)
        | MutatorExpr::BitAnd(a, b)
        | MutatorExpr::BitOr(a, b)
        | MutatorExpr::BitXor(a, b)
        | MutatorExpr::Shl(a, b)
        | MutatorExpr::Shr(a, b)
        | MutatorExpr::Ushr(a, b)
        | MutatorExpr::CmpEq(a, b)
        | MutatorExpr::CmpNe(a, b)
        | MutatorExpr::CmpLt(a, b)
        | MutatorExpr::CmpLe(a, b)
        | MutatorExpr::CmpGt(a, b)
        | MutatorExpr::CmpGe(a, b)
        | MutatorExpr::CmpUlt(a, b) => {
            rem >= 3 && expr_node_budget(a, (rem - 1) / 2) && expr_node_budget(b, (rem - 1) / 2)
        }
        MutatorExpr::Select { cond, then_val, else_val } => {
            rem >= 4
                && expr_node_budget(cond, (rem - 1) / 3)
                && expr_node_budget(then_val, (rem - 1) / 3)
                && expr_node_budget(else_val, (rem - 1) / 3)
        }
        _ => false,
    }
}

/// Decrements `*rem` for every node in `expr`, returning `false` as soon as the budget hits `0`.
pub(in crate::mutator_jit) fn expr_within_node_limit(expr: &MutatorExpr, rem: &mut usize) -> bool {
    if *rem == 0 {
        return false;
    }
    *rem -= 1;
    match expr {
        MutatorExpr::Const(_)
        | MutatorExpr::Var(_)
        | MutatorExpr::BufLen
        | MutatorExpr::MaxSize
        | MutatorExpr::DynBytesLen { .. }
        | MutatorExpr::IntListLen { .. } => true,
        MutatorExpr::GetByte0(e)
        | MutatorExpr::GetByte1(e)
        | MutatorExpr::ReadU16Be1(e)
        | MutatorExpr::ReadU16Le1(e)
        | MutatorExpr::ReadU32Be1(e)
        | MutatorExpr::ReadU32Le1(e)
        | MutatorExpr::IsInBounds1 { offset: e, .. }
        | MutatorExpr::RandBelow(e)
        | MutatorExpr::BitNot(e)
        | MutatorExpr::DynBytesGetByte1 { index: e, .. }
        | MutatorExpr::IntListGet1 { index: e, .. }
        | MutatorExpr::BufFind { init: e, .. }
        | MutatorExpr::StateOp { arg: e, .. } => expr_within_node_limit(e, rem),
        MutatorExpr::ReadOrDefault1 { offset: a, default_val: b, .. }
        | MutatorExpr::Crc32Range1 { start: a, end: b, .. }
        | MutatorExpr::Adler32Range1 { start: a, end: b, .. }
        | MutatorExpr::Add(a, b)
        | MutatorExpr::Sub(a, b)
        | MutatorExpr::Mul(a, b)
        | MutatorExpr::Div(a, b)
        | MutatorExpr::Mod(a, b)
        | MutatorExpr::BitAnd(a, b)
        | MutatorExpr::BitOr(a, b)
        | MutatorExpr::BitXor(a, b)
        | MutatorExpr::Shl(a, b)
        | MutatorExpr::Shr(a, b)
        | MutatorExpr::Ushr(a, b)
        | MutatorExpr::CmpEq(a, b)
        | MutatorExpr::CmpNe(a, b)
        | MutatorExpr::CmpLt(a, b)
        | MutatorExpr::CmpLe(a, b)
        | MutatorExpr::CmpGt(a, b)
        | MutatorExpr::CmpGe(a, b)
        | MutatorExpr::CmpUlt(a, b)
        | MutatorExpr::Assert { cond: a, val: b, .. }
        | MutatorExpr::ConstIntLookup { idx: a, default_val: b, .. } => {
            expr_within_node_limit(a, rem) && expr_within_node_limit(b, rem)
        }
        MutatorExpr::SliceBoundIndex1 { start: a, end: b, rel_offset: c, .. }
        | MutatorExpr::Select { cond: a, then_val: b, else_val: c } => {
            expr_within_node_limit(a, rem)
                && expr_within_node_limit(b, rem)
                && expr_within_node_limit(c, rem)
        }
    }
}
