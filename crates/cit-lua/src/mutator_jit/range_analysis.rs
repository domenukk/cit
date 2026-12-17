//! Inductive integer interval analysis (`[lo, hi]`) for `boajit::jit::mutator_jit`.
//!
//! Computes sound flow-insensitive variable bounds across [`MutatorStmt`] trees via monotone
//! fixed-point iteration, enabling [`super::codegen_divmod`] to strength-reduce modulo (`%`)
//! and floor division (`//`) in rolling checksum loops (`(s + byte) % 255`, `(a + b) % 65521`)
//! into 3-instruction conditional subtractions (`sub + cmp + cmovge`) with zero `smulhi`/`imul`.

use super::state_store::{STATE_OP_TC_GET, STATE_OP_TC_INC, STATE_OP_TC_SET};
use super::{MutatorExpr, MutatorIrProgram, MutatorStmt};

/// Number of monotone fixed-point passes over the statement tree.
const FIXED_POINT_PASSES: usize = 4;
/// Conservative upper bound on buffer/list/`max_size` lengths (`4 EiB`, matching `JitMutatorContext::new`).
const MAX_BUFFER_LEN_BOUND: i64 = 1i64 << 62;

/// Closed signed 64-bit integer interval `[lo, hi]` (`lo <= hi`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct IntInterval {
    /// Inclusive lower bound.
    pub lo: i64,
    /// Inclusive upper bound.
    pub hi: i64,
}

impl IntInterval {
    /// Full 64-bit signed integer range `[i64::MIN, i64::MAX]`.
    pub const TOP: Self = Self { lo: i64::MIN, hi: i64::MAX };

    /// Construct a singleton interval `[val, val]`.
    #[inline]
    #[must_use]
    pub const fn point(val: i64) -> Self {
        Self { lo: val, hi: val }
    }

    /// Construct `[lo, hi]` if `lo <= hi`, else [`Self::TOP`].
    #[inline]
    #[must_use]
    pub const fn new(lo: i64, hi: i64) -> Self {
        if lo <= hi {
            Self { lo, hi }
        } else {
            Self::TOP
        }
    }

    /// Least upper bound (convex hull) of two intervals.
    #[inline]
    #[must_use]
    pub fn join(self, other: Self) -> Self {
        Self { lo: self.lo.min(other.lo), hi: self.hi.max(other.hi) }
    }

    /// Return `true` if every value in this interval is `>= 0`.
    #[cfg(any(test, all(feature = "jit", not(target_family = "wasm"))))]
    #[inline]
    #[must_use]
    pub const fn is_non_negative(self) -> bool {
        self.lo >= 0
    }
}

/// Compute a sound invariant [`IntInterval`] for every script variable `0..num_vars`.
///
/// Every variable in `codegen.rs` is initialized to `0` in the entry block and only mutated
/// by `AssignVar` or `ForRange`, so the join of `[0, 0]` with all assigned RHS intervals
/// (iterated to a fixed point over `FIXED_POINT_PASSES` passes) is a sound invariant at every
/// program point, including inside nested loops and across `goto` / `break` edges.
#[must_use]
pub(super) fn compute_var_intervals(stmts: &[MutatorStmt], num_vars: u32) -> Vec<IntInterval> {
    let n = num_vars as usize;
    let mut vars = vec![IntInterval::point(0); n];
    for _ in 0..FIXED_POINT_PASSES {
        let mut next = vec![IntInterval::point(0); n];
        collect_stmt_intervals(stmts, &vars, &mut next);
        if next == vars {
            return vars;
        }
        vars = next;
    }
    // Widen any variable that has not yet converged after `FIXED_POINT_PASSES` to `TOP`
    // and propagate `TOP` to all transitively dependent variables.
    for _ in 0..=n {
        let mut next = vec![IntInterval::point(0); n];
        collect_stmt_intervals(stmts, &vars, &mut next);
        let mut changed = false;
        for (v, nx) in vars.iter_mut().zip(next) {
            if *v != nx {
                *v = IntInterval::TOP;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    vars
}

fn collect_stmt_intervals(
    stmts: &[MutatorStmt],
    cur_vars: &[IntInterval],
    next_vars: &mut [IntInterval],
) {
    for stmt in stmts {
        match stmt {
            MutatorStmt::AssignVar { var, expr } => {
                if let Some(slot) = next_vars.get_mut(*var as usize) {
                    let rhs_iv = expr_interval(expr, cur_vars);
                    *slot = slot.join(rhs_iv);
                }
            }
            MutatorStmt::If { then_body, else_body, .. } => {
                collect_stmt_intervals(then_body, cur_vars, next_vars);
                collect_stmt_intervals(else_body, cur_vars, next_vars);
            }
            MutatorStmt::While { body, .. } | MutatorStmt::RepeatUntil { body, .. } => {
                collect_stmt_intervals(body, cur_vars, next_vars);
            }
            MutatorStmt::ForRange { var, start, end, step, body } => {
                if let Some(slot) = next_vars.get_mut(*var as usize) {
                    let s_iv = expr_interval(start, cur_vars);
                    let e_iv = expr_interval(end, cur_vars);
                    let loop_iv = match step {
                        MutatorExpr::Const(c)
                            if *c > 0
                                && s_iv.lo >= 0
                                && e_iv.hi >= s_iv.lo
                                && e_iv.hi <= i64::MAX - *c =>
                        {
                            IntInterval::new(0, e_iv.hi)
                        }
                        _ => IntInterval::TOP,
                    };
                    *slot = slot.join(loop_iv);
                }
                collect_stmt_intervals(body, cur_vars, next_vars);
            }
            _ => {}
        }
    }
}

/// Evaluate a sound [`IntInterval`] for `expr` given variable intervals `vars`.
#[must_use]
pub(super) fn expr_interval(expr: &MutatorExpr, vars: &[IntInterval]) -> IntInterval {
    match expr {
        MutatorExpr::Const(c) => IntInterval::point(*c),
        MutatorExpr::Var(v) => vars.get(*v as usize).copied().unwrap_or(IntInterval::TOP),
        MutatorExpr::BufLen
        | MutatorExpr::MaxSize
        | MutatorExpr::DynBytesLen { .. }
        | MutatorExpr::IntListLen { .. } => IntInterval::new(0, MAX_BUFFER_LEN_BOUND),
        MutatorExpr::GetByte0(_)
        | MutatorExpr::GetByte1(_)
        | MutatorExpr::DynBytesGetByte1 { .. } => IntInterval::new(0, 255),
        MutatorExpr::ReadU16Be1(_) | MutatorExpr::ReadU16Le1(_) => IntInterval::new(0, 65_535),
        MutatorExpr::ReadU32Be1(_)
        | MutatorExpr::ReadU32Le1(_)
        | MutatorExpr::Crc32Range1 { .. }
        | MutatorExpr::Adler32Range1 { .. } => IntInterval::new(0, i64::from(u32::MAX)),
        MutatorExpr::SliceBoundIndex1 { end, width, .. } => {
            if *width < 1 {
                IntInterval::point(0)
            } else {
                let end_hi = expr_interval(end, vars).hi;
                if end_hi <= MAX_BUFFER_LEN_BOUND {
                    IntInterval::new(0, end_hi.clamp(0, MAX_BUFFER_LEN_BOUND))
                } else {
                    IntInterval::new(0, end_hi)
                }
            }
        }
        MutatorExpr::ReadOrDefault1 { width, default_val, .. } => {
            width_interval(*width).join(expr_interval(default_val, vars))
        }
        MutatorExpr::RandBelow(bound) => {
            let b_iv = expr_interval(bound, vars);
            if b_iv.hi > 0 && b_iv.hi < i64::MAX {
                IntInterval::new(0, (b_iv.hi - 1).max(0))
            } else {
                IntInterval::new(0, i64::MAX)
            }
        }
        MutatorExpr::Add(a, b)
        | MutatorExpr::Sub(a, b)
        | MutatorExpr::Mul(a, b)
        | MutatorExpr::Div(a, b)
        | MutatorExpr::Mod(a, b)
        | MutatorExpr::BitAnd(a, b)
        | MutatorExpr::BitOr(a, b)
        | MutatorExpr::BitXor(a, b)
        | MutatorExpr::Ushr(a, b) => binary_expr_interval(expr, a, b, vars),
        MutatorExpr::CmpEq(..)
        | MutatorExpr::CmpNe(..)
        | MutatorExpr::CmpLt(..)
        | MutatorExpr::CmpLe(..)
        | MutatorExpr::CmpGt(..)
        | MutatorExpr::CmpGe(..)
        | MutatorExpr::CmpUlt(..)
        | MutatorExpr::IsInBounds1 { .. } => IntInterval::new(0, 1),
        MutatorExpr::Select { then_val, else_val, .. } => {
            expr_interval(then_val, vars).join(expr_interval(else_val, vars))
        }
        MutatorExpr::Assert { val, .. } => expr_interval(val, vars),
        MutatorExpr::ConstIntLookup { pairs, default_val, .. } => {
            let mut iv = expr_interval(default_val, vars);
            for &(_, v) in pairs {
                iv = iv.join(IntInterval::point(v));
            }
            iv
        }
        _ => IntInterval::TOP,
    }
}

const fn width_interval(width: i64) -> IntInterval {
    match width {
        1 => IntInterval::new(0, 255),
        2 => IntInterval::new(0, 65_535),
        4 => IntInterval::new(0, u32::MAX as i64),
        _ => IntInterval::TOP,
    }
}

fn binary_expr_interval(
    expr: &MutatorExpr,
    a: &MutatorExpr,
    b: &MutatorExpr,
    vars: &[IntInterval],
) -> IntInterval {
    match expr {
        MutatorExpr::Add(..) => {
            let (ia, ib) = (expr_interval(a, vars), expr_interval(b, vars));
            match (ia.lo.checked_add(ib.lo), ia.hi.checked_add(ib.hi)) {
                (Some(lo), Some(hi)) => IntInterval::new(lo, hi),
                _ => IntInterval::TOP,
            }
        }
        MutatorExpr::Sub(..) => {
            let (ia, ib) = (expr_interval(a, vars), expr_interval(b, vars));
            match (ia.lo.checked_sub(ib.hi), ia.hi.checked_sub(ib.lo)) {
                (Some(lo), Some(hi)) => IntInterval::new(lo, hi),
                _ => IntInterval::TOP,
            }
        }
        MutatorExpr::Mul(..) => {
            let (ia, ib) = (expr_interval(a, vars), expr_interval(b, vars));
            if ia.lo >= 0 && ib.lo >= 0 {
                if let (Some(lo), Some(hi)) = (ia.lo.checked_mul(ib.lo), ia.hi.checked_mul(ib.hi)) {
                    return IntInterval::new(lo, hi);
                }
            }
            IntInterval::TOP
        }
        MutatorExpr::Div(..) => {
            let ia = expr_interval(a, vars);
            if let MutatorExpr::Const(d) = *b {
                if d > 0 {
                    return IntInterval::new(ia.lo.div_euclid(d), ia.hi.div_euclid(d));
                }
            }
            IntInterval::TOP
        }
        MutatorExpr::Mod(..) => {
            if let MutatorExpr::Const(d) = *b {
                if d > 0 {
                    return IntInterval::new(0, d - 1);
                }
            }
            let ib = expr_interval(b, vars);
            if ib.lo > 0 {
                IntInterval::new(0, ib.hi - 1)
            } else {
                IntInterval::TOP
            }
        }
        MutatorExpr::BitAnd(..) => {
            let (ia, ib) = (expr_interval(a, vars), expr_interval(b, vars));
            if ia.lo >= 0 && ib.lo >= 0 {
                IntInterval::new(0, ia.hi.min(ib.hi))
            } else if ib.lo >= 0 && ib.lo == ib.hi {
                IntInterval::new(0, ib.hi)
            } else if ia.lo >= 0 && ia.lo == ia.hi {
                IntInterval::new(0, ia.hi)
            } else {
                IntInterval::TOP
            }
        }
        MutatorExpr::BitOr(..) | MutatorExpr::BitXor(..) => {
            let (ia, ib) = (expr_interval(a, vars), expr_interval(b, vars));
            if ia.lo >= 0
                && ib.lo >= 0
                && ia.hi <= i64::from(u32::MAX)
                && ib.hi <= i64::from(u32::MAX)
            {
                let max_in = ia.hi.max(ib.hi) as u64;
                let max_or =
                    if max_in == 0 { 0 } else { ((max_in + 1).next_power_of_two() - 1) as i64 };
                IntInterval::new(0, max_or)
            } else {
                IntInterval::TOP
            }
        }
        MutatorExpr::Ushr(..) => {
            let ia = expr_interval(a, vars);
            if let MutatorExpr::Const(s) = *b {
                if s > 0 && s < 64 {
                    if ia.lo >= 0 {
                        return IntInterval::new(ia.lo >> s, ia.hi >> s);
                    }
                    return IntInterval::new(0, (u64::MAX >> (s as u32)) as i64);
                }
            }
            IntInterval::TOP
        }
        _ => IntInterval::TOP,
    }
}

/// Maximum magnitude of symbolic `buf_len + delta` offsets (`1 EiB`), guaranteeing that
/// `buf_len + delta` (`0 <= buf_len <= 1 << 62`) can never wrap signed 64-bit arithmetic.
const MAX_REL_DELTA: i64 = 1i64 << 60;

#[inline]
fn clamp_checked_rel(delta: Option<i64>) -> Option<i64> {
    delta.filter(|&d| (-MAX_REL_DELTA..=MAX_REL_DELTA).contains(&d))
}

/// Evaluate a sound symbolic upper bound `expr <= buf_len + delta` (`Some(delta)`).
#[must_use]
pub(super) fn expr_buf_rel_hi(
    expr: &MutatorExpr,
    buf_rel_hi: &[Option<i64>],
    vars: &[IntInterval],
) -> Option<i64> {
    match expr {
        MutatorExpr::BufLen => Some(0),
        MutatorExpr::Var(v) => buf_rel_hi.get(*v as usize).copied().flatten(),
        MutatorExpr::Add(a, b) => {
            if let Some(ra) = expr_buf_rel_hi(a, buf_rel_hi, vars) {
                let ib = expr_interval(b, vars);
                if ib.lo >= -MAX_REL_DELTA && ib.hi <= MAX_REL_DELTA {
                    return clamp_checked_rel(ra.checked_add(ib.hi));
                }
            }
            if let Some(rb) = expr_buf_rel_hi(b, buf_rel_hi, vars) {
                let ia = expr_interval(a, vars);
                if ia.lo >= -MAX_REL_DELTA && ia.hi <= MAX_REL_DELTA {
                    return clamp_checked_rel(rb.checked_add(ia.hi));
                }
            }
            None
        }
        MutatorExpr::Sub(a, b) => {
            let ra = expr_buf_rel_hi(a, buf_rel_hi, vars)?;
            let ib = expr_interval(b, vars);
            if ib.lo >= -MAX_REL_DELTA && ib.hi <= MAX_REL_DELTA {
                clamp_checked_rel(ra.checked_sub(ib.lo))
            } else {
                None
            }
        }
        MutatorExpr::Select { cond, then_val, else_val } => {
            let rt = expr_buf_rel_hi(then_val, buf_rel_hi, vars);
            let re = expr_buf_rel_hi(else_val, buf_rel_hi, vars);
            let is_min = matches!(
                &**cond,
                MutatorExpr::CmpLt(x, y) | MutatorExpr::CmpLe(x, y)
                    if **x == **then_val && **y == **else_val
            );
            if is_min {
                return match (rt, re) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (a, b) => a.or(b),
                };
            }
            match (rt, re) {
                (Some(a), Some(b)) => Some(a.max(b)),
                _ => None,
            }
        }
        MutatorExpr::Assert { val, .. } => expr_buf_rel_hi(val, buf_rel_hi, vars),
        _ => None,
    }
}

/// Clear `buf_rel_hi[v]` for every script variable mutated anywhere in `stmts`.
pub(super) fn clear_written_vars_buf_rel_hi(stmts: &[MutatorStmt], buf_rel_hi: &mut [Option<i64>]) {
    for s in stmts {
        match s {
            MutatorStmt::AssignVar { var, .. } => {
                if let Some(slot) = buf_rel_hi.get_mut(*var as usize) {
                    *slot = None;
                }
            }
            MutatorStmt::ForRange { var, body, .. } => {
                if let Some(slot) = buf_rel_hi.get_mut(*var as usize) {
                    *slot = None;
                }
                clear_written_vars_buf_rel_hi(body, buf_rel_hi);
            }
            MutatorStmt::If { then_body, else_body, .. } => {
                clear_written_vars_buf_rel_hi(then_body, buf_rel_hi);
                clear_written_vars_buf_rel_hi(else_body, buf_rel_hi);
            }
            MutatorStmt::While { body, .. } | MutatorStmt::RepeatUntil { body, .. } => {
                clear_written_vars_buf_rel_hi(body, buf_rel_hi);
            }
            _ => {}
        }
    }
}

/// Join two branch `buf_rel_hi` states conservatively (`var <= buf_len + max(d_then, d_else)`).
pub(super) fn join_buf_rel_hi(a: &[Option<i64>], b: &[Option<i64>]) -> Vec<Option<i64>> {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| match (*x, *y) {
            (Some(dx), Some(dy)) => Some(dx.max(dy)),
            _ => None,
        })
        .collect()
}

pub(super) fn is_1based_span_in_bounds(
    min_buf_len: i64,
    vars: &[IntInterval],
    buf_rel_hi: &[Option<i64>],
    offset: &MutatorExpr,
    width: i64,
) -> bool {
    if width < 1 {
        return false;
    }
    let iv = expr_interval(offset, vars);
    if iv.lo < 1 {
        return false;
    }
    if min_buf_len >= width && iv.hi <= min_buf_len.saturating_sub(width - 1) {
        return true;
    }
    if let Some(rel_hi) = expr_buf_rel_hi(offset, buf_rel_hi, vars) {
        if rel_hi.checked_add(width - 1).is_some_and(|end_rel| end_rel <= 0) {
            return true;
        }
    }
    false
}

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(super) fn is_0based_byte_in_bounds(
    min_buf_len: i64,
    vars: &[IntInterval],
    buf_rel_hi: &[Option<i64>],
    index: &MutatorExpr,
) -> bool {
    let iv = expr_interval(index, vars);
    if iv.lo < 0 {
        return false;
    }
    if min_buf_len >= 1 && iv.hi < min_buf_len {
        return true;
    }
    expr_buf_rel_hi(index, buf_rel_hi, vars).is_some_and(|rel_hi| rel_hi <= -1)
}

pub(super) fn extract_early_return_min_buf_len(
    cond: &MutatorExpr,
    then_body: &[MutatorStmt],
    else_body: &[MutatorStmt],
    buf_rel_hi: &[Option<i64>],
    vars: &[IntInterval],
) -> Option<i64> {
    if !else_body.is_empty() {
        return None;
    }
    let always_returns = matches!(
        then_body.last(),
        Some(
            MutatorStmt::ReturnCurrent
                | MutatorStmt::ReturnMutated
                | MutatorStmt::ReturnSkipped
                | MutatorStmt::RaiseError { .. }
        )
    );
    if !always_returns
        || stmts_may_shrink_buf(then_body)
        || stmts_have_loop_exit_or_var_write(&then_body[..then_body.len() - 1], u32::MAX).0
    {
        return None;
    }
    fn min_len_from_cond(
        c: &MutatorExpr,
        buf_rel_hi: &[Option<i64>],
        vars: &[IntInterval],
    ) -> Option<i64> {
        match c {
            MutatorExpr::CmpLt(a, b) | MutatorExpr::CmpGt(b, a) => {
                if let (Some(d), MutatorExpr::Const(n)) =
                    (expr_buf_rel_hi(a, buf_rel_hi, vars), &**b)
                {
                    n.checked_sub(d).filter(|&m| m > 0)
                } else {
                    None
                }
            }
            MutatorExpr::CmpLe(a, b) | MutatorExpr::CmpGe(b, a) => {
                if let (Some(d), MutatorExpr::Const(n)) =
                    (expr_buf_rel_hi(a, buf_rel_hi, vars), &**b)
                {
                    n.checked_add(1).and_then(|k| k.checked_sub(d)).filter(|&m| m > 0)
                } else {
                    None
                }
            }
            MutatorExpr::Select { cond, then_val, else_val }
                if matches!(**then_val, MutatorExpr::Const(1)) =>
            {
                min_len_from_cond(cond, buf_rel_hi, vars)
                    .or_else(|| min_len_from_cond(else_val, buf_rel_hi, vars))
            }
            _ => None,
        }
    }
    min_len_from_cond(cond, buf_rel_hi, vars)
}

pub(super) fn stmts_may_shrink_buf(stmts: &[MutatorStmt]) -> bool {
    stmts.iter().any(|s| match s {
        MutatorStmt::SliceBuf1 { .. }
        | MutatorStmt::ClampMaxSize
        | MutatorStmt::SetConstBytes { .. }
        | MutatorStmt::SetDynBytes { .. }
        | MutatorStmt::SpliceConst { .. }
        | MutatorStmt::SpliceDonor { .. }
        | MutatorStmt::SpliceDynBytes { .. }
        | MutatorStmt::PatchConst { .. }
        | MutatorStmt::PatchDynBytes { .. }
        | MutatorStmt::PatchRandBytes { .. }
        | MutatorStmt::AppendSnippetFromPool { .. } => true,
        MutatorStmt::If { then_body, else_body, .. } => {
            stmts_may_shrink_buf(then_body) || stmts_may_shrink_buf(else_body)
        }
        MutatorStmt::While { body, .. }
        | MutatorStmt::RepeatUntil { body, .. }
        | MutatorStmt::ForRange { body, .. } => stmts_may_shrink_buf(body),
        _ => false,
    })
}

pub(super) fn stmts_have_loop_exit_or_var_write(
    stmts: &[MutatorStmt],
    target_var: u32,
) -> (bool, bool) {
    let mut has_loop_or_exit = false;
    let mut writes_var = false;
    for s in stmts {
        match s {
            MutatorStmt::AssignVar { var, .. } if *var == target_var => {
                writes_var = true;
            }
            MutatorStmt::Break
            | MutatorStmt::Continue
            | MutatorStmt::ReturnCurrent
            | MutatorStmt::ReturnMutated
            | MutatorStmt::ReturnSkipped
            | MutatorStmt::RaiseError { .. } => {
                has_loop_or_exit = true;
            }
            MutatorStmt::While { body, .. } | MutatorStmt::RepeatUntil { body, .. } => {
                has_loop_or_exit = true;
                let (_, w) = stmts_have_loop_exit_or_var_write(body, target_var);
                writes_var |= w;
            }
            MutatorStmt::ForRange { var, body, .. } => {
                has_loop_or_exit = true;
                if *var == target_var {
                    writes_var = true;
                }
                let (_, w) = stmts_have_loop_exit_or_var_write(body, target_var);
                writes_var |= w;
            }
            MutatorStmt::If { then_body, else_body, .. } => {
                let (l1, w1) = stmts_have_loop_exit_or_var_write(then_body, target_var);
                let (l2, w2) = stmts_have_loop_exit_or_var_write(else_body, target_var);
                has_loop_or_exit |= l1 || l2;
                writes_var |= w1 || w2;
            }
            _ => {}
        }
    }
    (has_loop_or_exit, writes_var)
}

pub(super) fn has_unproven_packed_int_writes(stmts: &[MutatorStmt], num_vars: u32) -> bool {
    let inv_vars = compute_var_intervals(stmts, num_vars);
    let mut cur_vars = vec![IntInterval::point(0); num_vars as usize];
    let mut buf_rel_hi = vec![None; num_vars as usize];
    let mut min_buf_len = 0i64;
    check_stmts_unproven_writes(stmts, &inv_vars, &mut cur_vars, &mut buf_rel_hi, &mut min_buf_len)
}

fn widen_written_vars_intervals(
    stmts: &[MutatorStmt],
    inv_vars: &[IntInterval],
    cur_vars: &mut [IntInterval],
) {
    for s in stmts {
        match s {
            MutatorStmt::AssignVar { var, .. } => {
                if let (Some(slot), Some(&inv)) =
                    (cur_vars.get_mut(*var as usize), inv_vars.get(*var as usize))
                {
                    *slot = slot.join(inv);
                }
            }
            MutatorStmt::ForRange { var, body, .. } => {
                if let (Some(slot), Some(&inv)) =
                    (cur_vars.get_mut(*var as usize), inv_vars.get(*var as usize))
                {
                    *slot = slot.join(inv);
                }
                widen_written_vars_intervals(body, inv_vars, cur_vars);
            }
            MutatorStmt::If { then_body, else_body, .. } => {
                widen_written_vars_intervals(then_body, inv_vars, cur_vars);
                widen_written_vars_intervals(else_body, inv_vars, cur_vars);
            }
            MutatorStmt::While { body, .. } | MutatorStmt::RepeatUntil { body, .. } => {
                widen_written_vars_intervals(body, inv_vars, cur_vars);
            }
            _ => {}
        }
    }
}

fn refine_then_branch_bounds(
    cond: &MutatorExpr,
    vars: &mut [IntInterval],
    buf_rel_hi: &mut [Option<i64>],
) {
    let apply_var_lo = |v: u32, lo: i64, vars: &mut [IntInterval]| {
        if let Some(slot) = vars.get_mut(v as usize) {
            slot.lo = slot.lo.max(lo);
        }
    };
    let apply_rel_hi = |v: u32, rel: i64, buf_rel_hi: &mut [Option<i64>]| {
        if let Some(slot) = buf_rel_hi.get_mut(v as usize) {
            *slot = Some(slot.map_or(rel, |prev| prev.min(rel)));
        }
    };
    let extract_var_plus_const = |e: &MutatorExpr| -> Option<(u32, i64)> {
        match e {
            MutatorExpr::Var(v) => Some((*v, 0)),
            MutatorExpr::Add(a, b) => match (&**a, &**b) {
                (MutatorExpr::Var(v), MutatorExpr::Const(k))
                | (MutatorExpr::Const(k), MutatorExpr::Var(v)) => Some((*v, *k)),
                _ => None,
            },
            MutatorExpr::Sub(a, b) => match (&**a, &**b) {
                (MutatorExpr::Var(v), MutatorExpr::Const(k)) => k.checked_neg().map(|nk| (*v, nk)),
                _ => None,
            },
            _ => None,
        }
    };
    match cond {
        MutatorExpr::Select { cond: a, then_val: b, else_val }
            if matches!(**else_val, MutatorExpr::Const(0)) =>
        {
            refine_then_branch_bounds(a, vars, buf_rel_hi);
            refine_then_branch_bounds(b, vars, buf_rel_hi);
        }
        MutatorExpr::BitAnd(a, b) => {
            refine_then_branch_bounds(a, vars, buf_rel_hi);
            refine_then_branch_bounds(b, vars, buf_rel_hi);
        }
        MutatorExpr::CmpGt(a, b) | MutatorExpr::CmpLt(b, a) => {
            if let (Some((v, k)), MutatorExpr::Const(c)) = (extract_var_plus_const(a), &**b) {
                if let Some(lo) = c.checked_add(1).and_then(|x| x.checked_sub(k)) {
                    apply_var_lo(v, lo, vars);
                }
            }
            if let (Some((v, k)), Some(rb)) =
                (extract_var_plus_const(b), expr_buf_rel_hi(a, buf_rel_hi, vars))
            {
                if let Some(rel) = rb.checked_sub(1).and_then(|x| x.checked_sub(k)) {
                    apply_rel_hi(v, rel, buf_rel_hi);
                }
            }
        }
        MutatorExpr::CmpGe(a, b) | MutatorExpr::CmpLe(b, a) => {
            if let (Some((v, k)), MutatorExpr::Const(c)) = (extract_var_plus_const(a), &**b) {
                if let Some(lo) = c.checked_sub(k) {
                    apply_var_lo(v, lo, vars);
                }
            }
            if let (Some((v, k)), Some(rb)) =
                (extract_var_plus_const(b), expr_buf_rel_hi(a, buf_rel_hi, vars))
            {
                if let Some(rel) = rb.checked_sub(k) {
                    apply_rel_hi(v, rel, buf_rel_hi);
                }
            }
        }
        _ => {}
    }
}

fn check_if_unproven_writes(
    cond: &MutatorExpr,
    then_body: &[MutatorStmt],
    else_body: &[MutatorStmt],
    inv_vars: &[IntInterval],
    vars: &mut Vec<IntInterval>,
    buf_rel_hi: &mut Vec<Option<i64>>,
    min_buf_len: &mut i64,
) -> bool {
    let guard_min = extract_early_return_min_buf_len(cond, then_body, else_body, buf_rel_hi, vars);
    let prev_min = *min_buf_len;
    let prev_rel = buf_rel_hi.clone();
    let prev_vars = vars.clone();
    let (mut t_min, mut e_min) = (prev_min, prev_min);
    let (mut t_rel, mut e_rel) = (prev_rel.clone(), prev_rel);
    let (mut t_vars, mut e_vars) = (prev_vars.clone(), prev_vars);
    refine_then_branch_bounds(cond, &mut t_vars, &mut t_rel);
    if check_stmts_unproven_writes(then_body, inv_vars, &mut t_vars, &mut t_rel, &mut t_min)
        || check_stmts_unproven_writes(else_body, inv_vars, &mut e_vars, &mut e_rel, &mut e_min)
    {
        return true;
    }
    if let Some(m) = guard_min {
        *min_buf_len = prev_min.max(m);
        *buf_rel_hi = e_rel;
        *vars = e_vars;
    } else if stmts_may_shrink_buf(then_body) || stmts_may_shrink_buf(else_body) {
        *min_buf_len = 0;
        buf_rel_hi.fill(None);
        *vars = t_vars.into_iter().zip(e_vars).map(|(a, b)| a.join(b)).collect();
    } else {
        *min_buf_len = prev_min;
        *buf_rel_hi = join_buf_rel_hi(&t_rel, &e_rel);
        *vars = t_vars.into_iter().zip(e_vars).map(|(a, b)| a.join(b)).collect();
    }
    false
}

fn check_stmts_unproven_writes(
    stmts: &[MutatorStmt],
    inv_vars: &[IntInterval],
    vars: &mut Vec<IntInterval>,
    buf_rel_hi: &mut Vec<Option<i64>>,
    min_buf_len: &mut i64,
) -> bool {
    for stmt in stmts {
        match stmt {
            MutatorStmt::AssignVar { var, expr } => {
                let rel = expr_buf_rel_hi(expr, buf_rel_hi, vars);
                let iv = expr_interval(expr, vars);
                if let Some(slot) = buf_rel_hi.get_mut(*var as usize) {
                    *slot = rel;
                }
                if let Some(slot) = vars.get_mut(*var as usize) {
                    *slot = iv;
                }
            }
            MutatorStmt::WriteU16Be1 { offset, .. } | MutatorStmt::WriteU16Le1 { offset, .. } => {
                if !is_1based_span_in_bounds(*min_buf_len, vars, buf_rel_hi, offset, 2) {
                    return true;
                }
            }
            MutatorStmt::WriteU32Be1 { offset, .. } | MutatorStmt::WriteU32Le1 { offset, .. } => {
                if !is_1based_span_in_bounds(*min_buf_len, vars, buf_rel_hi, offset, 4) {
                    return true;
                }
            }
            MutatorStmt::If { cond, then_body, else_body } => {
                if check_if_unproven_writes(
                    cond,
                    then_body,
                    else_body,
                    inv_vars,
                    vars,
                    buf_rel_hi,
                    min_buf_len,
                ) {
                    return true;
                }
            }
            MutatorStmt::While { body, .. } | MutatorStmt::RepeatUntil { body, .. } => {
                widen_written_vars_intervals(body, inv_vars, vars);
                if stmts_may_shrink_buf(body) {
                    *min_buf_len = 0;
                    buf_rel_hi.fill(None);
                } else {
                    clear_written_vars_buf_rel_hi(body, buf_rel_hi);
                }
                let saved = *min_buf_len;
                let saved_rel = buf_rel_hi.clone();
                let saved_vars = vars.clone();
                if check_stmts_unproven_writes(body, inv_vars, vars, buf_rel_hi, min_buf_len) {
                    return true;
                }
                *min_buf_len = saved;
                *buf_rel_hi = saved_rel;
                *vars = saved_vars;
            }
            MutatorStmt::ForRange { var, start, end, step, body } => {
                if check_for_range_unproven_writes(
                    *var,
                    (start, end, step),
                    body,
                    inv_vars,
                    vars,
                    buf_rel_hi,
                    min_buf_len,
                ) {
                    return true;
                }
            }
            other => {
                if stmts_may_shrink_buf(core::slice::from_ref(other)) {
                    *min_buf_len = 0;
                    buf_rel_hi.fill(None);
                }
            }
        }
    }
    false
}

fn check_for_range_unproven_writes(
    var: u32,
    (start, end, step): (&MutatorExpr, &MutatorExpr, &MutatorExpr),
    body: &[MutatorStmt],
    inv_vars: &[IntInterval],
    vars: &mut Vec<IntInterval>,
    buf_rel_hi: &mut Vec<Option<i64>>,
    min_buf_len: &mut i64,
) -> bool {
    let (s_iv, e_iv) = (expr_interval(start, vars), expr_interval(end, vars));
    let mut end_rel = expr_buf_rel_hi(end, buf_rel_hi, vars);
    widen_written_vars_intervals(body, inv_vars, vars);
    if stmts_may_shrink_buf(body) {
        *min_buf_len = 0;
        buf_rel_hi.fill(None);
        end_rel = None;
    } else {
        clear_written_vars_buf_rel_hi(body, buf_rel_hi);
    }
    let saved_min = *min_buf_len;
    let mut post_rel = buf_rel_hi.clone();
    if let Some(slot) = post_rel.get_mut(var as usize) {
        *slot = None;
    }
    let mut post_vars = vars.clone();
    if let (Some(slot), Some(&inv)) = (post_vars.get_mut(var as usize), inv_vars.get(var as usize))
    {
        *slot = slot.join(inv);
    }
    let (_, writes_var) = stmts_have_loop_exit_or_var_write(body, var);
    if !writes_var && matches!(step, MutatorExpr::Const(c) if *c > 0) {
        if let Some(slot) = buf_rel_hi.get_mut(var as usize) {
            *slot = end_rel;
        }
        if s_iv.lo >= 1 && s_iv.lo <= e_iv.hi {
            if let Some(slot) = vars.get_mut(var as usize) {
                *slot = IntInterval::new(s_iv.lo, e_iv.hi);
            }
        }
    } else if let (Some(slot), Some(&inv)) =
        (vars.get_mut(var as usize), inv_vars.get(var as usize))
    {
        *slot = slot.join(inv);
    }
    let bad = check_stmts_unproven_writes(body, inv_vars, vars, buf_rel_hi, min_buf_len);
    *vars = post_vars;
    *min_buf_len = saved_min;
    *buf_rel_hi = post_rel;
    bad
}

impl MutatorIrProgram {
    /// Return `(uses_cross_call_state, uses_testcase_state)` for this Tier-A IR program.
    #[must_use]
    pub fn state_usage(&self) -> (bool, bool) {
        let mut meta = false;
        let mut tc = false;
        visit_stmts_state_usage(&self.stmts, &mut meta, &mut tc);
        (meta, tc)
    }
}

fn visit_expr_state_usage(e: &MutatorExpr, meta: &mut bool, tc: &mut bool) {
    match e {
        MutatorExpr::StateOp { op, arg, .. } => {
            if matches!(*op, STATE_OP_TC_GET | STATE_OP_TC_SET | STATE_OP_TC_INC) {
                *tc = true;
            } else {
                *meta = true;
            }
            visit_expr_state_usage(arg, meta, tc);
        }
        MutatorExpr::GetByte0(x)
        | MutatorExpr::GetByte1(x)
        | MutatorExpr::ReadU16Be1(x)
        | MutatorExpr::ReadU16Le1(x)
        | MutatorExpr::ReadU32Be1(x)
        | MutatorExpr::ReadU32Le1(x)
        | MutatorExpr::IsInBounds1 { offset: x, .. }
        | MutatorExpr::RandBelow(x)
        | MutatorExpr::BitNot(x)
        | MutatorExpr::DynBytesGetByte1 { index: x, .. }
        | MutatorExpr::IntListGet1 { index: x, .. }
        | MutatorExpr::BufFind { init: x, .. } => visit_expr_state_usage(x, meta, tc),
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
            visit_expr_state_usage(a, meta, tc);
            visit_expr_state_usage(b, meta, tc);
        }
        MutatorExpr::SliceBoundIndex1 { start: a, end: b, rel_offset: c, .. }
        | MutatorExpr::Select { cond: a, then_val: b, else_val: c } => {
            visit_expr_state_usage(a, meta, tc);
            visit_expr_state_usage(b, meta, tc);
            visit_expr_state_usage(c, meta, tc);
        }
        _ => {}
    }
}

fn visit_stmts_state_usage(stmts: &[MutatorStmt], meta: &mut bool, tc: &mut bool) {
    for s in stmts {
        visit_single_stmt_state_usage(s, meta, tc);
    }
}

fn visit_single_stmt_state_usage(s: &MutatorStmt, meta: &mut bool, tc: &mut bool) {
    match s {
        MutatorStmt::AssignVar { expr, .. }
        | MutatorStmt::AppendByte { value: expr }
        | MutatorStmt::AppendU16Be { value: expr }
        | MutatorStmt::AppendU16Le { value: expr }
        | MutatorStmt::AppendU32Be { value: expr }
        | MutatorStmt::AppendU32Le { value: expr }
        | MutatorStmt::AppendRandBytes { len: expr }
        | MutatorStmt::AppendDonorSlice { max_len: expr }
        | MutatorStmt::PatchConst { offset: expr, .. }
        | MutatorStmt::AppendSnippetFromPool { choice_expr: expr, .. }
        | MutatorStmt::DynBytesAppendByte { value: expr, .. }
        | MutatorStmt::DynBytesAppendIntDec { value: expr, .. }
        | MutatorStmt::DynBytesAppendPoolItem { index_1based: expr, .. }
        | MutatorStmt::DynBytesAppendTupleItem { index_1based: expr, .. }
        | MutatorStmt::DynBytesAppendDonorSlice { max_len: expr, .. }
        | MutatorStmt::DynBytesAppendRandBytes { len: expr, .. }
        | MutatorStmt::DynBytesPatchFromBuf { offset: expr, .. }
        | MutatorStmt::PatchDynBytes { offset: expr, .. }
        | MutatorStmt::IntListPush { value: expr, .. }
        | MutatorStmt::DynBytesKraftLengths { max_bits: expr, .. } => {
            visit_expr_state_usage(expr, meta, tc);
        }
        MutatorStmt::SetByte0 { index: a, value: b }
        | MutatorStmt::SetByte1 { index: a, value: b }
        | MutatorStmt::XorByte0 { index: a, mask: b }
        | MutatorStmt::XorByte1 { index: a, mask: b }
        | MutatorStmt::WriteU16Be1 { offset: a, value: b }
        | MutatorStmt::WriteU16Le1 { offset: a, value: b }
        | MutatorStmt::WriteU32Be1 { offset: a, value: b }
        | MutatorStmt::WriteU32Le1 { offset: a, value: b }
        | MutatorStmt::SliceBuf1 { start: a, end: b }
        | MutatorStmt::PatchRandBytes { offset: a, len: b }
        | MutatorStmt::SpliceConst { offset: a, delete_len: b, .. }
        | MutatorStmt::DynBytesAppendBufSub1 { start: a, end: b, .. }
        | MutatorStmt::DynBytesAppendDynSub1 { start: a, end: b, .. }
        | MutatorStmt::DynBytesSpliceFromBuf { offset: a, delete_len: b, .. }
        | MutatorStmt::SpliceDynBytes { offset: a, delete_len: b, .. }
        | MutatorStmt::IntListSet1 { idx_1based: a, val: b, .. } => {
            visit_expr_state_usage(a, meta, tc);
            visit_expr_state_usage(b, meta, tc);
        }
        _ => visit_compound_stmt_state_usage(s, meta, tc),
    }
}

fn visit_compound_stmt_state_usage(s: &MutatorStmt, meta: &mut bool, tc: &mut bool) {
    match s {
        MutatorStmt::SpliceDonor { offset: a, delete_len: b, max_len: c }
        | MutatorStmt::DynBytesHavocRange1 { rounds: a, start: b, end: c, .. } => {
            visit_expr_state_usage(a, meta, tc);
            visit_expr_state_usage(b, meta, tc);
            visit_expr_state_usage(c, meta, tc);
        }
        MutatorStmt::If { cond, then_body, else_body } => {
            visit_expr_state_usage(cond, meta, tc);
            visit_stmts_state_usage(then_body, meta, tc);
            visit_stmts_state_usage(else_body, meta, tc);
        }
        MutatorStmt::While { cond, body } | MutatorStmt::RepeatUntil { body, cond } => {
            visit_expr_state_usage(cond, meta, tc);
            visit_stmts_state_usage(body, meta, tc);
        }
        MutatorStmt::ForRange { start, end, step, body, .. } => {
            visit_expr_state_usage(start, meta, tc);
            visit_expr_state_usage(end, meta, tc);
            visit_expr_state_usage(step, meta, tc);
            visit_stmts_state_usage(body, meta, tc);
        }
        MutatorStmt::StateSetBytes { op, .. } | MutatorStmt::StateGetBytes { op, .. } => {
            if matches!(*op, STATE_OP_TC_GET | STATE_OP_TC_SET | STATE_OP_TC_INC) {
                *tc = true;
            } else {
                *meta = true;
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fletcher_and_adler_accumulators_infer_single_subtract_bounds() {
        // s1 = (s1 + byte) % 255; s2 = (s2 + s1) % 255
        let s1_rhs = MutatorExpr::Mod(
            Box::new(MutatorExpr::Add(
                Box::new(MutatorExpr::Var(0)),
                Box::new(MutatorExpr::GetByte1(Box::new(MutatorExpr::Var(2)))),
            )),
            Box::new(MutatorExpr::Const(255)),
        );
        let s2_rhs = MutatorExpr::Mod(
            Box::new(MutatorExpr::Add(
                Box::new(MutatorExpr::Var(1)),
                Box::new(MutatorExpr::Var(0)),
            )),
            Box::new(MutatorExpr::Const(255)),
        );
        let stmts = vec![MutatorStmt::ForRange {
            var: 2,
            start: MutatorExpr::Const(7),
            end: MutatorExpr::BufLen,
            step: MutatorExpr::Const(1),
            body: vec![
                MutatorStmt::AssignVar { var: 0, expr: s1_rhs },
                MutatorStmt::AssignVar { var: 1, expr: s2_rhs },
            ],
        }];
        let vars = compute_var_intervals(&stmts, 3);
        assert_eq!(vars[0], IntInterval::new(0, 254));
        assert_eq!(vars[1], IntInterval::new(0, 254));
        let sum1_iv = expr_interval(
            &MutatorExpr::Add(
                Box::new(MutatorExpr::Var(0)),
                Box::new(MutatorExpr::GetByte1(Box::new(MutatorExpr::Var(2)))),
            ),
            &vars,
        );
        assert_eq!(sum1_iv, IntInterval::new(0, 509));
        assert!(sum1_iv.is_non_negative() && sum1_iv.hi < 2 * 255);
    }
}
