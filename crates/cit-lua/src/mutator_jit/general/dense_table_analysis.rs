//! Target-neutral structural analysis and scalar type inference for fast Tier-B table loops,
//! shared between native Cranelift (`codegen::table_loop_fast`) and WebAssembly
//! (`wasm_codegen::table_loops`).

use std::collections::{HashMap, HashSet};

#[cfg(not(target_family = "wasm"))]
use super::fast_types::encode_f64;
#[cfg(not(target_family = "wasm"))]
use super::{encode_inline_int, fits_inline_int, DYN_FALSE, DYN_TRUE};
use super::{GeneralExpr, GeneralStmt};
use crate::jit::mutator_jit::lua_parser::LuaTok;

pub(super) const MAX_HOISTED_TABLES: usize = 4;
const MAX_FAST_BODY_STMTS: usize = 12;
const MAX_SAFE_INLINE_NONNEG: i64 = (1i64 << 46) - 1;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum ScalarKind {
    Int,
    Float,
}

#[derive(Clone, Copy)]
pub(super) struct TableAccessInfo {
    pub(super) var: u32,
    pub(super) read_kind: Option<ScalarKind>,
    pub(super) written: bool,
}

pub(super) struct DenseTableLoopPlan {
    pub(super) tables: Vec<TableAccessInfo>,
    pub(super) live_in_vars: Vec<(u32, ScalarKind)>,
    pub(super) assigned_vars: Vec<(u32, ScalarKind)>,
    /// `(stmt_idx, acc_var, modulus)` for `acc = (acc + bounded_delta) % d` -> branchless select.
    pub(super) bounded_mods: Vec<(usize, u32, i64)>,
}

#[cfg(not(target_family = "wasm"))]
pub(super) struct StrideFillWhilePlan {
    pub(super) idx_var: u32,
    pub(super) limit_var: u32,
    pub(super) step_var: u32,
    pub(super) table_var: u32,
    pub(super) const_bits: u64,
    pub(super) next_temp_var: Option<u32>,
}

#[cfg(not(target_family = "wasm"))]
fn const_non_nil_bits(expr: &GeneralExpr) -> Option<u64> {
    match expr {
        GeneralExpr::Bool(true) => Some(DYN_TRUE),
        GeneralExpr::Bool(false) => Some(DYN_FALSE),
        GeneralExpr::Int(i) if fits_inline_int(*i) => Some(encode_inline_int(*i)),
        GeneralExpr::FloatBits(bits) => Some(encode_f64(f64::from_bits(*bits))),
        GeneralExpr::SingleVal(inner) => const_non_nil_bits(inner),
        _ => None,
    }
}

#[cfg(not(target_family = "wasm"))]
pub(super) fn match_stride_fill_while(
    cond: &GeneralExpr,
    body: &[GeneralStmt],
) -> Option<StrideFillWhilePlan> {
    let (idx_var, limit_var) = match cond {
        GeneralExpr::Binary { op: LuaTok::LtEq, lhs, rhs } => match (&**lhs, &**rhs) {
            (GeneralExpr::Var(m), GeneralExpr::Var(lim)) if m != lim => (*m, *lim),
            _ => return None,
        },
        GeneralExpr::Binary { op: LuaTok::GtEq, lhs, rhs } => match (&**lhs, &**rhs) {
            (GeneralExpr::Var(lim), GeneralExpr::Var(m)) if m != lim => (*m, *lim),
            _ => return None,
        },
        _ => return None,
    };
    let real: Vec<&GeneralStmt> = body.iter().filter(|s| !s.is_meta()).collect();
    if real.len() != 2 && real.len() != 3 {
        return None;
    }
    let GeneralStmt::TableSet {
        table: GeneralExpr::Var(table_var),
        key: GeneralExpr::Var(kv),
        val,
    } = real[0]
    else {
        return None;
    };
    if *kv != idx_var || *table_var == idx_var || *table_var == limit_var {
        return None;
    }
    let const_bits = const_non_nil_bits(val)?;
    let extract_step = |e: &GeneralExpr| -> Option<u32> {
        let GeneralExpr::Binary { op: LuaTok::Plus, lhs, rhs } = e else { return None };
        match (&**lhs, &**rhs) {
            (GeneralExpr::Var(a), GeneralExpr::Var(b)) if *a == idx_var && *b != idx_var => {
                Some(*b)
            }
            (GeneralExpr::Var(a), GeneralExpr::Var(b)) if *b == idx_var && *a != idx_var => {
                Some(*a)
            }
            _ => None,
        }
    };
    let (step_var, next_temp_var) = if real.len() == 2 {
        let GeneralStmt::AssignVar { var, expr } = real[1] else { return None };
        if *var != idx_var {
            return None;
        }
        (extract_step(expr)?, None)
    } else {
        let GeneralStmt::AssignVar { var: tv, expr: add_e } = real[1] else { return None };
        let GeneralStmt::AssignVar { var: mv, expr: GeneralExpr::Var(src) } = real[2] else {
            return None;
        };
        let step_var = extract_step(add_e)?;
        if *mv != idx_var || *src != *tv || *tv == limit_var || *tv == *table_var || *tv == step_var
        {
            return None;
        }
        (step_var, Some(*tv))
    };
    if step_var == *table_var {
        return None;
    }
    Some(StrideFillWhilePlan {
        idx_var,
        limit_var,
        step_var,
        table_var: *table_var,
        const_bits,
        next_temp_var,
    })
}

#[cfg(not(target_family = "wasm"))]
pub(super) fn collect_stride_fill_tables(stmts: &[GeneralStmt], out: &mut Vec<u32>) {
    for s in stmts {
        match s {
            GeneralStmt::While { cond, body } => {
                if let Some(p) = match_stride_fill_while(cond, body) {
                    if !out.contains(&p.table_var) && out.len() < MAX_HOISTED_TABLES {
                        out.push(p.table_var);
                    }
                }
            }
            GeneralStmt::If { then_body, else_body, .. } => {
                collect_stride_fill_tables(then_body, out);
                collect_stride_fill_tables(else_body, out);
            }
            _ => {}
        }
    }
}

fn record_table_info(
    tables: &mut Vec<TableAccessInfo>,
    var: u32,
    read_kind: Option<ScalarKind>,
    written: bool,
) -> Option<()> {
    if let Some(info) = tables.iter_mut().find(|t| t.var == var) {
        if let Some(rk) = read_kind {
            if let Some(prev) = info.read_kind {
                if prev != rk {
                    return None;
                }
            } else {
                info.read_kind = Some(rk);
            }
        }
        info.written |= written;
        return Some(());
    }
    if tables.len() >= MAX_HOISTED_TABLES {
        return None;
    }
    tables.push(TableAccessInfo { var, read_kind, written });
    Some(())
}

fn expr_uses_float_syntax(expr: &GeneralExpr, var_kinds: &HashMap<u32, ScalarKind>) -> bool {
    match expr {
        GeneralExpr::FloatBits(_) => true,
        GeneralExpr::Var(v) => var_kinds.get(v) == Some(&ScalarKind::Float),
        GeneralExpr::SingleVal(inner) | GeneralExpr::Unary { expr: inner, .. } => {
            expr_uses_float_syntax(inner, var_kinds)
        }
        GeneralExpr::Binary { op: LuaTok::Slash, .. } => true,
        GeneralExpr::Binary { lhs, rhs, .. } => {
            expr_uses_float_syntax(lhs, var_kinds) || expr_uses_float_syntax(rhs, var_kinds)
        }
        _ => false,
    }
}

struct InferState {
    loop_var: u32,
    assigned_targets: HashSet<u32>,
    var_kinds: HashMap<u32, ScalarKind>,
    tables: Vec<TableAccessInfo>,
    assigned: HashSet<u32>,
    live_in: HashMap<u32, ScalarKind>,
}

impl InferState {
    fn infer_expr(&mut self, expr: &GeneralExpr, hint: Option<ScalarKind>) -> Option<ScalarKind> {
        match expr {
            GeneralExpr::Int(_) => Some(ScalarKind::Int),
            GeneralExpr::FloatBits(_) => Some(ScalarKind::Float),
            GeneralExpr::SingleVal(inner) => self.infer_expr(inner, hint),
            GeneralExpr::Var(v) if *v == self.loop_var => Some(ScalarKind::Int),
            GeneralExpr::Var(v) => self.infer_var(*v, hint),
            GeneralExpr::TableGet { table, key } => {
                let (GeneralExpr::Var(tv), GeneralExpr::Var(kv)) = (&**table, &**key) else {
                    return None;
                };
                if *kv != self.loop_var || *tv == self.loop_var || self.assigned.contains(tv) {
                    return None;
                }
                let rk = hint?;
                record_table_info(&mut self.tables, *tv, Some(rk), false)?;
                Some(rk)
            }
            GeneralExpr::Unary { op: LuaTok::Minus, expr: inner } => self.infer_expr(inner, hint),
            GeneralExpr::Unary { op: LuaTok::Tilde, expr: inner } => {
                (self.infer_expr(inner, Some(ScalarKind::Int))? == ScalarKind::Int)
                    .then_some(ScalarKind::Int)
            }
            GeneralExpr::Binary { op, lhs, rhs } => self.infer_binary(op, lhs, rhs, hint),
            _ => None,
        }
    }

    fn infer_var(&mut self, v: u32, hint: Option<ScalarKind>) -> Option<ScalarKind> {
        let k = *self.var_kinds.entry(v).or_insert_with(|| hint.unwrap_or(ScalarKind::Int));
        if !self.assigned.contains(&v) {
            if let Some(&prev) = self.live_in.get(&v) {
                if prev != k {
                    return None;
                }
            } else {
                self.live_in.insert(v, k);
            }
        }
        Some(k)
    }

    fn infer_binary(
        &mut self,
        op: &LuaTok,
        lhs: &GeneralExpr,
        rhs: &GeneralExpr,
        hint: Option<ScalarKind>,
    ) -> Option<ScalarKind> {
        match op {
            LuaTok::Slash => {
                self.infer_expr(lhs, Some(ScalarKind::Float))?;
                self.infer_expr(rhs, Some(ScalarKind::Float))?;
                Some(ScalarKind::Float)
            }
            LuaTok::Plus | LuaTok::Minus | LuaTok::Star => {
                let lf = expr_uses_float_syntax(lhs, &self.var_kinds);
                let rf = expr_uses_float_syntax(rhs, &self.var_kinds);
                let lt = expr_contains_table_get(lhs);
                let rt = expr_contains_table_get(rhs);
                let l_accum = matches!(
                    lhs,
                    GeneralExpr::Var(v) if *v != self.loop_var && self.assigned_targets.contains(v)
                );
                let r_accum = matches!(
                    rhs,
                    GeneralExpr::Var(v) if *v != self.loop_var && self.assigned_targets.contains(v)
                );
                let l_hint = if lf || ((lt || l_accum) && (rf || hint == Some(ScalarKind::Float))) {
                    Some(ScalarKind::Float)
                } else if rf {
                    Some(ScalarKind::Int)
                } else {
                    hint.or(Some(ScalarKind::Int))
                };
                let r_hint = if rf || ((rt || r_accum) && (lf || hint == Some(ScalarKind::Float))) {
                    Some(ScalarKind::Float)
                } else if lf {
                    Some(ScalarKind::Int)
                } else {
                    hint.or(Some(ScalarKind::Int))
                };
                let lk = self.infer_expr(lhs, l_hint)?;
                let rk = self.infer_expr(rhs, r_hint)?;
                Some(if lk == ScalarKind::Float || rk == ScalarKind::Float {
                    ScalarKind::Float
                } else {
                    ScalarKind::Int
                })
            }
            LuaTok::FloorDiv | LuaTok::Percent => {
                let GeneralExpr::Int(d) = *rhs else { return None };
                if d <= 0 {
                    return None;
                }
                (self.infer_expr(lhs, Some(ScalarKind::Int))? == ScalarKind::Int)
                    .then_some(ScalarKind::Int)
            }
            LuaTok::Amp | LuaTok::Pipe | LuaTok::Tilde | LuaTok::Shl | LuaTok::Shr => {
                let lk = self.infer_expr(lhs, Some(ScalarKind::Int))?;
                let rk = self.infer_expr(rhs, Some(ScalarKind::Int))?;
                (lk == ScalarKind::Int && rk == ScalarKind::Int).then_some(ScalarKind::Int)
            }
            _ => None,
        }
    }
}

fn infer_nonneg_upper(expr: &GeneralExpr, bounds: &HashMap<u32, i64>) -> Option<i64> {
    match expr {
        GeneralExpr::Int(c) if *c >= 0 => Some(*c),
        GeneralExpr::Var(v) => bounds.get(v).copied(),
        GeneralExpr::SingleVal(inner) => infer_nonneg_upper(inner, bounds),
        GeneralExpr::Binary { op: LuaTok::Percent, rhs, .. } => {
            if let GeneralExpr::Int(d) = **rhs {
                (d >= 1).then_some(d - 1)
            } else {
                None
            }
        }
        GeneralExpr::Binary { op: LuaTok::Amp, lhs, rhs } => {
            match (infer_nonneg_upper(lhs, bounds), infer_nonneg_upper(rhs, bounds)) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            }
        }
        _ => None,
    }
}

fn expr_contains_table_get(expr: &GeneralExpr) -> bool {
    match expr {
        GeneralExpr::TableGet { .. } => true,
        GeneralExpr::SingleVal(inner) | GeneralExpr::Unary { expr: inner, .. } => {
            expr_contains_table_get(inner)
        }
        GeneralExpr::Binary { lhs, rhs, .. } => {
            expr_contains_table_get(lhs) || expr_contains_table_get(rhs)
        }
        _ => false,
    }
}

fn compute_default_scalar_hint(
    body: &[GeneralStmt],
    var_kinds: &HashMap<u32, ScalarKind>,
) -> Option<Option<ScalarKind>> {
    let mut any_int_only = false;
    let mut any_float = false;
    for s in body {
        let e = match s {
            GeneralStmt::AssignVar { expr, .. } | GeneralStmt::TableSet { val: expr, .. } => expr,
            s if s.is_meta() => continue,
            _ => return None,
        };
        any_float |= expr_uses_float_syntax(e, var_kinds);
        any_int_only |= expr_has_int_only_op(e);
    }
    Some(if any_int_only && !any_float {
        Some(ScalarKind::Int)
    } else if any_float && !any_int_only {
        None
    } else if !any_int_only {
        Some(ScalarKind::Float)
    } else {
        None
    })
}

pub(super) fn analyze_dense_table_loop(
    is_f64_var: &[bool],
    is_i64_var: &[bool],
    loop_var: u32,
    body: &[GeneralStmt],
) -> Option<DenseTableLoopPlan> {
    let real_count = body.iter().filter(|s| !s.is_meta()).count();
    if real_count == 0 || real_count > MAX_FAST_BODY_STMTS {
        return None;
    }
    let mut var_kinds: HashMap<u32, ScalarKind> = HashMap::new();
    for (idx, &is_f) in is_f64_var.iter().enumerate() {
        if is_f {
            var_kinds.insert(idx as u32, ScalarKind::Float);
        }
    }
    for (idx, &is_i) in is_i64_var.iter().enumerate() {
        if is_i {
            var_kinds.insert(idx as u32, ScalarKind::Int);
        }
    }
    let default_hint = compute_default_scalar_hint(body, &var_kinds)?;
    let mut assign_counts: HashMap<u32, usize> = HashMap::new();
    for s in body {
        if let GeneralStmt::AssignVar { var, .. } = s {
            *assign_counts.entry(*var).or_insert(0) += 1;
        }
    }
    let mut inf = InferState {
        loop_var,
        assigned_targets: assign_counts.keys().copied().collect(),
        var_kinds,
        tables: Vec::new(),
        assigned: HashSet::new(),
        live_in: HashMap::new(),
    };
    let mut mod_tracker = BoundedModTracker::default();
    let mut saw_table_set = false;
    for (idx, s) in body.iter().enumerate() {
        if s.is_meta() {
            continue;
        }
        match s {
            GeneralStmt::AssignVar { var, expr } => {
                if *var == loop_var
                    || inf.tables.iter().any(|t| t.var == *var)
                    || (saw_table_set && expr_contains_table_get(expr))
                {
                    return None;
                }
                let stmt_hint = default_hint.or_else(|| {
                    expr_uses_float_syntax(expr, &inf.var_kinds).then_some(ScalarKind::Float)
                });
                let hint = inf.var_kinds.get(var).copied().or(stmt_hint);
                let k = inf.infer_expr(expr, hint)?;
                if inf.var_kinds.get(var).is_some_and(|&prev| prev != k) {
                    return None;
                }
                inf.var_kinds.insert(*var, k);
                mod_tracker.record_assign(idx, *var, k, expr, &inf.live_in, &assign_counts);
                inf.assigned.insert(*var);
            }
            GeneralStmt::TableSet {
                table: GeneralExpr::Var(tv),
                key: GeneralExpr::Var(kv),
                val,
            } => {
                if *kv != loop_var
                    || *tv == loop_var
                    || inf.assigned.contains(tv)
                    || (saw_table_set && expr_contains_table_get(val))
                {
                    return None;
                }
                let vk = inf.infer_expr(val, default_hint)?;
                if vk == ScalarKind::Int
                    && infer_nonneg_upper(val, &mod_tracker.nonneg_bounds)
                        .is_none_or(|hi| hi > MAX_SAFE_INLINE_NONNEG)
                {
                    return None;
                }
                record_table_info(&mut inf.tables, *tv, None, true)?;
                saw_table_set = true;
            }
            _ => return None,
        }
    }
    if inf.tables.is_empty() || inf.tables.iter().any(|t| inf.var_kinds.contains_key(&t.var)) {
        return None;
    }
    let mut live_in_vars: Vec<(u32, ScalarKind)> = inf.live_in.into_iter().collect();
    live_in_vars.sort_unstable_by_key(|&(v, _)| v);
    let mut assigned_vars: Vec<(u32, ScalarKind)> =
        inf.assigned.into_iter().filter_map(|v| inf.var_kinds.get(&v).map(|&k| (v, k))).collect();
    assigned_vars.sort_unstable_by_key(|&(v, _)| v);
    Some(DenseTableLoopPlan {
        tables: inf.tables,
        live_in_vars,
        assigned_vars,
        bounded_mods: mod_tracker.bounded_mods,
    })
}

fn expr_has_int_only_op(expr: &GeneralExpr) -> bool {
    match expr {
        GeneralExpr::Unary { op: LuaTok::Tilde, .. } => true,
        GeneralExpr::SingleVal(inner) | GeneralExpr::Unary { expr: inner, .. } => {
            expr_has_int_only_op(inner)
        }
        GeneralExpr::Binary {
            op:
                LuaTok::FloorDiv
                | LuaTok::Percent
                | LuaTok::Amp
                | LuaTok::Pipe
                | LuaTok::Tilde
                | LuaTok::Shl
                | LuaTok::Shr,
            ..
        } => true,
        GeneralExpr::Binary { lhs, rhs, .. } => {
            expr_has_int_only_op(lhs) || expr_has_int_only_op(rhs)
        }
        _ => false,
    }
}

fn match_live_in_add_bound(
    lhs: &GeneralExpr,
    rhs: &GeneralExpr,
    live_in: &HashMap<u32, ScalarKind>,
    nonneg_bounds: &HashMap<u32, i64>,
) -> Option<(u32, i64)> {
    match (lhs, rhs) {
        (GeneralExpr::Var(a), other) if live_in.get(a) == Some(&ScalarKind::Int) => {
            infer_nonneg_upper(other, nonneg_bounds).map(|hi| (*a, hi))
        }
        (other, GeneralExpr::Var(a)) if live_in.get(a) == Some(&ScalarKind::Int) => {
            infer_nonneg_upper(other, nonneg_bounds).map(|hi| (*a, hi))
        }
        _ => None,
    }
}

#[derive(Default)]
struct BoundedModTracker {
    nonneg_bounds: HashMap<u32, i64>,
    sum_temps: HashMap<u32, (u32, i64)>,
    bounded_mods: Vec<(usize, u32, i64)>,
}

impl BoundedModTracker {
    fn record_assign(
        &mut self,
        idx: usize,
        var: u32,
        kind: ScalarKind,
        expr: &GeneralExpr,
        live_in: &HashMap<u32, ScalarKind>,
        assign_counts: &HashMap<u32, usize>,
    ) {
        if kind != ScalarKind::Int {
            self.sum_temps.remove(&var);
            self.sum_temps.retain(|_, (acc, _)| *acc != var);
            self.nonneg_bounds.remove(&var);
            return;
        }
        if let GeneralExpr::Binary { op: LuaTok::Percent, lhs, rhs } = expr {
            if let GeneralExpr::Int(d) = **rhs {
                if (2..=i64::MAX / 2).contains(&d)
                    && !(d as u64).is_power_of_two()
                    && live_in.get(&var) == Some(&ScalarKind::Int)
                    && assign_counts.get(&var).copied() == Some(1)
                {
                    let matched = match &**lhs {
                        GeneralExpr::Var(tv) => self.sum_temps.get(tv).copied(),
                        GeneralExpr::Binary { op: LuaTok::Plus, lhs: a, rhs: b } => {
                            match_live_in_add_bound(a, b, live_in, &self.nonneg_bounds)
                        }
                        _ => None,
                    };
                    if let Some((acc, hi)) = matched {
                        if acc == var && hi <= d {
                            self.bounded_mods.push((idx, acc, d));
                        }
                    }
                }
            }
        }
        let next_temp = if let GeneralExpr::Binary { op: LuaTok::Plus, lhs, rhs } = expr {
            match_live_in_add_bound(lhs, rhs, live_in, &self.nonneg_bounds)
        } else {
            None
        };
        self.sum_temps.remove(&var);
        self.sum_temps.retain(|_, (acc, _)| *acc != var);
        if let Some(pair) = next_temp {
            if pair.0 != var || assign_counts.get(&var).copied() == Some(1) {
                self.sum_temps.insert(var, pair);
            }
        }
        if let Some(hi) = infer_nonneg_upper(expr, &self.nonneg_bounds) {
            self.nonneg_bounds.insert(var, hi);
        } else {
            self.nonneg_bounds.remove(&var);
        }
    }
}
