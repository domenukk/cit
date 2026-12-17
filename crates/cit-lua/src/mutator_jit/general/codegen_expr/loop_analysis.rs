//! Static bounded-integer range analysis and dense-array loop hoisting for [`super`].

use cranelift_codegen::ir::{types, InstBuilder, Value};
use cranelift_frontend::FunctionBuilder;

use super::super::codegen::{
    emit_call_void, emit_fuel_check_n, lower_forprep_with_vals, GenClifState,
};
use super::super::codegen_ops::{emit_hoisted_table_loop, emit_rotated_int_loop};
use super::super::metatables::jit_gen_table_prealloc_array;
use super::super::runtime_builtins::GeneralBuiltin;
use super::super::{
    encode_inline_int, GeneralAssignTarget, GeneralExpr, GeneralFuncIr, GeneralStmt,
};
use crate::jit::mutator_jit::lua_parser::LuaTok;
use crate::jit::mutator_jit::JitMutatorError;

pub(in super::super) const MAX_UNBOXED_FAST_INT: u64 = (1u64 << 46) - 1;
const MAX_TABLE_ELEM_FAST_INT: u64 = 0x00FF_FFFF;

pub(in super::super) fn expr_max_unboxed_int(
    expr: &GeneralExpr,
    int_vars: &[Option<u64>],
) -> Option<u64> {
    expr_max_unboxed_int_with_hoisted(expr, int_vars, None, 0)
}

pub(in super::super) fn expr_is_nonneg_small_int(
    expr: &GeneralExpr,
    int_vars: &[Option<u64>],
) -> bool {
    expr_max_unboxed_int_with_hoisted(expr, int_vars, None, 0)
        .is_some_and(|b| b <= MAX_TABLE_ELEM_FAST_INT)
}

pub(super) fn expr_max_unboxed_int_with_hoisted(
    expr: &GeneralExpr,
    int_vars: &[Option<u64>],
    hoisted_int_get: Option<(u32, u32)>,
    depth: u32,
) -> Option<u64> {
    if depth > 6 {
        return None;
    }
    let nd = depth + 1;
    match expr {
        GeneralExpr::Int(c) if *c >= 0 && (*c as u64) <= MAX_UNBOXED_FAST_INT => Some(*c as u64),
        GeneralExpr::Var(v) => int_vars.get(*v as usize).copied().flatten(),
        GeneralExpr::TableGet { table, key } => hoisted_int_get
            .is_some_and(|(ht, hk)| {
                matches!(
                    (&**table, &**key),
                    (GeneralExpr::Var(tv), GeneralExpr::Var(kv)) if *tv == ht && *kv == hk
                )
            })
            .then_some(MAX_TABLE_ELEM_FAST_INT),
        GeneralExpr::BuiltinCall { name, args } => match GeneralBuiltin::from_name(name) {
            Some(GeneralBuiltin::LuaflRandBelow) if args.len() == 1 => {
                if let GeneralExpr::Int(c) = args[0] {
                    (c >= 0 && (c as u64) <= MAX_UNBOXED_FAST_INT)
                        .then_some((c as u64).saturating_sub(1))
                } else {
                    None
                }
            }
            Some(GeneralBuiltin::MathRandom) if args.len() == 1 => {
                if let GeneralExpr::Int(hi) = args[0] {
                    (hi >= 1 && (hi as u64) <= MAX_UNBOXED_FAST_INT).then_some(hi as u64)
                } else {
                    None
                }
            }
            Some(GeneralBuiltin::MathRandom) if args.len() == 2 => {
                if let (GeneralExpr::Int(lo), GeneralExpr::Int(hi)) = (&args[0], &args[1]) {
                    (*lo >= 0 && *lo <= *hi && (*hi as u64) <= MAX_UNBOXED_FAST_INT)
                        .then_some(*hi as u64)
                } else {
                    None
                }
            }
            Some(
                GeneralBuiltin::Bit32Band
                | GeneralBuiltin::Bit32Bor
                | GeneralBuiltin::Bit32Bxor
                | GeneralBuiltin::Bit32Bnot
                | GeneralBuiltin::Bit32Lshift
                | GeneralBuiltin::Bit32Rshift
                | GeneralBuiltin::Bit32Arshift,
            ) if args.len() <= 2
                && args.iter().all(|a| {
                    expr_max_unboxed_int_with_hoisted(a, int_vars, hoisted_int_get, nd).is_some()
                }) =>
            {
                Some(u64::from(u32::MAX))
            }
            _ => None,
        },
        GeneralExpr::Binary { op: LuaTok::Amp, lhs, rhs } => {
            let l_opt = expr_max_unboxed_int_with_hoisted(lhs, int_vars, hoisted_int_get, nd);
            let r_opt = expr_max_unboxed_int_with_hoisted(rhs, int_vars, hoisted_int_get, nd);
            match (l_opt, r_opt) {
                (Some(l_hi), Some(r_hi)) => Some(l_hi.min(r_hi)),
                _ => None,
            }
        }
        GeneralExpr::Binary { op: LuaTok::Plus, lhs, rhs } => {
            let l_hi = expr_max_unboxed_int_with_hoisted(lhs, int_vars, hoisted_int_get, nd)?;
            let r_hi = expr_max_unboxed_int_with_hoisted(rhs, int_vars, hoisted_int_get, nd)?;
            l_hi.checked_add(r_hi).filter(|&s| s <= MAX_UNBOXED_FAST_INT)
        }
        GeneralExpr::Binary { op: LuaTok::Star, lhs, rhs } => {
            let l_hi = expr_max_unboxed_int_with_hoisted(lhs, int_vars, hoisted_int_get, nd)?;
            let r_hi = expr_max_unboxed_int_with_hoisted(rhs, int_vars, hoisted_int_get, nd)?;
            l_hi.checked_mul(r_hi).filter(|&p| p <= MAX_UNBOXED_FAST_INT)
        }
        GeneralExpr::Binary { op: LuaTok::Pipe | LuaTok::Tilde, lhs, rhs } => {
            let l_hi = expr_max_unboxed_int_with_hoisted(lhs, int_vars, hoisted_int_get, nd)?;
            let r_hi = expr_max_unboxed_int_with_hoisted(rhs, int_vars, hoisted_int_get, nd)?;
            let m = l_hi.max(r_hi);
            Some(if m == 0 { 0 } else { (1u64 << (64 - m.leading_zeros())) - 1 })
        }
        _ => None,
    }
}

fn mark_escaped_table_vars_in_expr(expr: &GeneralExpr, disqualified: &mut [bool]) {
    match expr {
        GeneralExpr::Var(v) => {
            if let Some(d) = disqualified.get_mut(*v as usize) {
                *d = true;
            }
        }
        GeneralExpr::TableGet { table, key } => {
            if !matches!(&**table, GeneralExpr::Var(_)) {
                mark_escaped_table_vars_in_expr(table, disqualified);
            }
            mark_escaped_table_vars_in_expr(key, disqualified);
        }
        GeneralExpr::Unary { op: LuaTok::Hash, expr: inner } => {
            if !matches!(&**inner, GeneralExpr::Var(_)) {
                mark_escaped_table_vars_in_expr(inner, disqualified);
            }
        }
        GeneralExpr::Unary { expr: inner, .. } | GeneralExpr::SingleVal(inner) => {
            mark_escaped_table_vars_in_expr(inner, disqualified);
        }
        GeneralExpr::Binary { lhs, rhs, .. } => {
            mark_escaped_table_vars_in_expr(lhs, disqualified);
            mark_escaped_table_vars_in_expr(rhs, disqualified);
        }
        GeneralExpr::TableNew { array_items, map_items } => {
            array_items.iter().for_each(|e| mark_escaped_table_vars_in_expr(e, disqualified));
            for (k, v) in map_items {
                mark_escaped_table_vars_in_expr(k, disqualified);
                mark_escaped_table_vars_in_expr(v, disqualified);
            }
        }
        GeneralExpr::Call { callee, args } => {
            mark_escaped_table_vars_in_expr(callee, disqualified);
            args.iter().for_each(|a| mark_escaped_table_vars_in_expr(a, disqualified));
        }
        GeneralExpr::BuiltinCall { args, .. } => {
            args.iter().for_each(|a| mark_escaped_table_vars_in_expr(a, disqualified));
        }
        _ => {}
    }
}

fn scan_stmt_int_elem_tables(
    stmts: &[GeneralStmt],
    int_vars: &[Option<u64>],
    init_count: &mut [u32],
    is_cand: &mut [bool],
    disqualified: &mut [bool],
) {
    for stmt in stmts {
        match stmt {
            GeneralStmt::AssignVar { var, expr } => {
                let v = *var as usize;
                if v < init_count.len() {
                    init_count[v] += 1;
                    let valid_init = init_count[v] == 1
                        && matches!(
                            expr,
                            GeneralExpr::TableNew { array_items, map_items }
                                if map_items.is_empty()
                                    && array_items.iter().all(|e| expr_is_nonneg_small_int(e, int_vars))
                        );
                    if valid_init {
                        is_cand[v] = true;
                    } else {
                        disqualified[v] = true;
                        mark_escaped_table_vars_in_expr(expr, disqualified);
                    }
                }
            }
            GeneralStmt::TableSet { table, key, val } => {
                mark_escaped_table_vars_in_expr(key, disqualified);
                mark_escaped_table_vars_in_expr(val, disqualified);
                if let GeneralExpr::Var(tv) = table {
                    if !expr_is_nonneg_small_int(key, int_vars)
                        || !expr_is_nonneg_small_int(val, int_vars)
                    {
                        if let Some(d) = disqualified.get_mut(*tv as usize) {
                            *d = true;
                        }
                    }
                } else {
                    mark_escaped_table_vars_in_expr(table, disqualified);
                }
            }
            GeneralStmt::AssignUpval { expr, .. }
            | GeneralStmt::AssignBuf { expr }
            | GeneralStmt::ExprStmt(expr) => mark_escaped_table_vars_in_expr(expr, disqualified),
            GeneralStmt::MultiAssignCall { call, targets } => {
                mark_escaped_table_vars_in_expr(call, disqualified);
                for t in targets {
                    if let GeneralAssignTarget::Var(v)
                    | GeneralAssignTarget::TableField { table_var: v, .. } = t
                    {
                        if let Some(d) = disqualified.get_mut(*v as usize) {
                            *d = true;
                        }
                    }
                }
            }
            GeneralStmt::If { cond, then_body, else_body } => {
                mark_escaped_table_vars_in_expr(cond, disqualified);
                scan_stmt_int_elem_tables(then_body, int_vars, init_count, is_cand, disqualified);
                scan_stmt_int_elem_tables(else_body, int_vars, init_count, is_cand, disqualified);
            }
            GeneralStmt::While { cond, body } | GeneralStmt::RepeatUntil { body, cond } => {
                mark_escaped_table_vars_in_expr(cond, disqualified);
                scan_stmt_int_elem_tables(body, int_vars, init_count, is_cand, disqualified);
            }
            GeneralStmt::ForRange { loop_var, start, end, step, body } => {
                if let Some(d) = disqualified.get_mut(*loop_var as usize) {
                    *d = true;
                }
                for e in [start, end, step] {
                    mark_escaped_table_vars_in_expr(e, disqualified);
                }
                scan_stmt_int_elem_tables(body, int_vars, init_count, is_cand, disqualified);
            }
            GeneralStmt::ForIn { key_var, val_vars, iter_arg, body, .. } => {
                for &v in std::iter::once(key_var).chain(val_vars.iter()) {
                    if let Some(d) = disqualified.get_mut(v as usize) {
                        *d = true;
                    }
                }
                mark_escaped_table_vars_in_expr(iter_arg, disqualified);
                scan_stmt_int_elem_tables(body, int_vars, init_count, is_cand, disqualified);
            }
            GeneralStmt::Return(exprs) => {
                if exprs.len() != 1 || !matches!(exprs[0], GeneralExpr::Var(_)) {
                    exprs.iter().for_each(|e| mark_escaped_table_vars_in_expr(e, disqualified));
                }
            }
            GeneralStmt::TailCall { callee, args } => {
                mark_escaped_table_vars_in_expr(callee, disqualified);
                args.iter().for_each(|e| mark_escaped_table_vars_in_expr(e, disqualified));
            }
            GeneralStmt::IfPreambleNotHydrated(body) => {
                scan_stmt_int_elem_tables(body, int_vars, init_count, is_cand, disqualified);
            }
            _ => {}
        }
    }
}

pub(in super::super) fn collect_int_elem_tables(
    func_ir: &GeneralFuncIr,
    int_vars: &[Option<u64>],
) -> Vec<bool> {
    let n = func_ir.num_vars as usize;
    let (mut init_count, mut is_cand, mut disqualified) =
        (vec![0u32; n], vec![false; n], vec![false; n]);
    for &pv in &func_ir.param_vars {
        if let Some(d) = disqualified.get_mut(pv as usize) {
            *d = true;
        }
    }
    scan_stmt_int_elem_tables(
        &func_ir.stmts,
        int_vars,
        &mut init_count,
        &mut is_cand,
        &mut disqualified,
    );
    (0..n).map(|v| is_cand[v] && !disqualified[v]).collect()
}

/// Scan integer assignments. `#buf` is intentionally NOT assumed to be a non-negative integer
/// because custom `LuaValue::Table` arguments with a `__len` metamethod may return any value (A14).
fn scan_stmt_int_assigns(
    stmts: &[GeneralStmt],
    loop_bounds: &mut [Option<u64>],
    assign_exprs: &mut [Vec<GeneralExpr>],
    disqualified: &mut [bool],
) {
    for stmt in stmts {
        match stmt {
            GeneralStmt::AssignVar { var, expr } => {
                if let Some(slot) = assign_exprs.get_mut(*var as usize) {
                    slot.push(expr.clone());
                }
            }
            GeneralStmt::MultiAssignCall { targets, .. } => {
                for t in targets {
                    if let GeneralAssignTarget::Var(v) = t {
                        if let Some(d) = disqualified.get_mut(*v as usize) {
                            *d = true;
                        }
                    }
                }
            }
            GeneralStmt::ForRange { loop_var, start, end, step, body } => {
                let start_ok = matches!(start, GeneralExpr::Int(s) if (0..=65_536).contains(s));
                let step_ok = matches!(step, GeneralExpr::Int(st) if (1..=65_536).contains(st));
                let max_end = match end {
                    GeneralExpr::Int(e) if (0..=65_536).contains(e) => Some(*e as u64),
                    _ => None,
                };
                let lv = *loop_var as usize;
                if start_ok
                    && step_ok
                    && max_end.is_some()
                    && super::super::opt::count_var_writes(body, *loop_var) == 0
                    && lv < loop_bounds.len()
                    && loop_bounds[lv].is_none()
                {
                    loop_bounds[lv] = max_end;
                } else if let Some(d) = disqualified.get_mut(lv) {
                    *d = true;
                }
                scan_stmt_int_assigns(body, loop_bounds, assign_exprs, disqualified);
            }
            GeneralStmt::ForIn { key_var, val_vars, body, .. } => {
                for &v in std::iter::once(key_var).chain(val_vars.iter()) {
                    if let Some(d) = disqualified.get_mut(v as usize) {
                        *d = true;
                    }
                }
                scan_stmt_int_assigns(body, loop_bounds, assign_exprs, disqualified);
            }
            GeneralStmt::CloseVar(v) => {
                if let Some(d) = disqualified.get_mut(*v as usize) {
                    *d = true;
                }
            }
            GeneralStmt::If { then_body, else_body, .. } => {
                scan_stmt_int_assigns(then_body, loop_bounds, assign_exprs, disqualified);
                scan_stmt_int_assigns(else_body, loop_bounds, assign_exprs, disqualified);
            }
            GeneralStmt::While { body, .. }
            | GeneralStmt::RepeatUntil { body, .. }
            | GeneralStmt::IfPreambleNotHydrated(body) => {
                scan_stmt_int_assigns(body, loop_bounds, assign_exprs, disqualified);
            }
            _ => {}
        }
    }
}

pub(in super::super) fn collect_nonneg_small_int_vars(func_ir: &GeneralFuncIr) -> Vec<Option<u64>> {
    let n = func_ir.num_vars as usize;
    if func_ir.num_labels > 0 {
        return vec![None; n];
    }
    let (mut loop_bounds, mut assign_exprs, mut disqualified) =
        (vec![None; n], vec![Vec::new(); n], vec![false; n]);
    for &pv in &func_ir.param_vars {
        if let Some(d) = disqualified.get_mut(pv as usize) {
            *d = true;
        }
    }
    let mut init = vec![false; n];
    super::super::codegen_ops::mark_uninit_reads_in_stmts(
        &func_ir.stmts,
        &mut init,
        &mut disqualified,
    );
    scan_stmt_int_assigns(&func_ir.stmts, &mut loop_bounds, &mut assign_exprs, &mut disqualified);
    for v in 0..n {
        if loop_bounds[v].is_some() && !assign_exprs[v].is_empty() {
            loop_bounds[v] = None;
            disqualified[v] = true;
        }
    }

    let mut cur = loop_bounds.clone();
    let eval_pass = |vars_in: &[Option<u64>], disq: &[bool]| -> Vec<Option<u64>> {
        let mut next = loop_bounds.clone();
        for v in 0..n {
            if disq[v] || assign_exprs[v].is_empty() || loop_bounds[v].is_some() {
                if disq[v] {
                    next[v] = None;
                }
                continue;
            }
            let mut max_b = 0u64;
            let mut all_ok = true;
            for e in &assign_exprs[v] {
                match expr_max_unboxed_int_with_hoisted(e, vars_in, None, 0) {
                    Some(b) => max_b = max_b.max(b),
                    None => {
                        all_ok = false;
                        break;
                    }
                }
            }
            next[v] = all_ok.then_some(max_b);
        }
        next
    };
    for _ in 0..3 {
        let next = eval_pass(&cur, &disqualified);
        if next == cur {
            return cur;
        }
        cur = next;
    }
    for _ in 0..=n {
        let next = eval_pass(&cur, &disqualified);
        let mut changed = false;
        for v in 0..n {
            if cur[v] != next[v] {
                cur[v] = None;
                disqualified[v] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    cur
}

fn general_stmts_have_loop_or_exit(stmts: &[GeneralStmt]) -> bool {
    stmts.iter().any(|s| match s {
        GeneralStmt::Break
        | GeneralStmt::Return(_)
        | GeneralStmt::TailCall { .. }
        | GeneralStmt::Goto(_)
        | GeneralStmt::Label(_)
        | GeneralStmt::While { .. }
        | GeneralStmt::RepeatUntil { .. }
        | GeneralStmt::ForRange { .. }
        | GeneralStmt::ForIn { .. }
        | GeneralStmt::MultiAssignCall { .. }
        | GeneralStmt::AllocUpvalCell(_) => true,
        GeneralStmt::If { then_body, else_body, .. } => {
            general_stmts_have_loop_or_exit(then_body) || general_stmts_have_loop_or_exit(else_body)
        }
        _ => false,
    })
}

fn find_dense_init_table_var(loop_var: u32, body: &[GeneralStmt]) -> Option<u32> {
    if body.is_empty() || body.len() > 6 || general_stmts_have_loop_or_exit(body) {
        return None;
    }
    let (last, prefix) = body.split_last()?;
    let GeneralStmt::TableSet { table: GeneralExpr::Var(t_var), key: GeneralExpr::Var(k_var), val } =
        last
    else {
        return None;
    };
    if *k_var != loop_var
        || matches!(val, GeneralExpr::Nil)
        || super::super::opt_sra::count_var_uses_in_expr(val, *t_var) != 0
    {
        return None;
    }
    let prefix_ok = prefix.iter().all(|s| match s {
        GeneralStmt::AssignVar { var, expr } => {
            *var != *t_var
                && *var != loop_var
                && super::super::opt_sra::count_var_uses_in_expr(expr, *t_var) == 0
                && !matches!(expr, GeneralExpr::BuiltinCall { name, .. } if name == "pcall" || name == "xpcall")
        }
        _ => false,
    });
    prefix_ok.then_some(*t_var)
}

fn expr_can_run_in_hoisted_table_loop(
    expr: &GeneralExpr,
    t_var: u32,
    loop_var: u32,
    saw_access: &mut bool,
) -> bool {
    match expr {
        GeneralExpr::Int(c) => (0..=0x00FF_FFFF).contains(c),
        GeneralExpr::Var(v) => *v != t_var,
        GeneralExpr::TableGet { table, key } => {
            if matches!(
                (&**table, &**key),
                (GeneralExpr::Var(tv), GeneralExpr::Var(kv)) if *tv == t_var && *kv == loop_var
            ) {
                *saw_access = true;
                true
            } else {
                false
            }
        }
        GeneralExpr::Binary {
            op: LuaTok::Plus | LuaTok::Star | LuaTok::Amp | LuaTok::Pipe | LuaTok::Tilde,
            lhs,
            rhs,
        } => {
            expr_can_run_in_hoisted_table_loop(lhs, t_var, loop_var, saw_access)
                && expr_can_run_in_hoisted_table_loop(rhs, t_var, loop_var, saw_access)
        }
        _ => false,
    }
}

fn find_first_table_var_in_expr(expr: &GeneralExpr, loop_var: u32) -> Option<u32> {
    match expr {
        GeneralExpr::TableGet { table, key } => {
            if let (GeneralExpr::Var(tv), GeneralExpr::Var(kv)) = (&**table, &**key) {
                if *kv == loop_var {
                    return Some(*tv);
                }
            }
            find_first_table_var_in_expr(table, loop_var)
                .or_else(|| find_first_table_var_in_expr(key, loop_var))
        }
        GeneralExpr::Unary { expr: inner, .. } | GeneralExpr::SingleVal(inner) => {
            find_first_table_var_in_expr(inner, loop_var)
        }
        GeneralExpr::Binary { lhs, rhs, .. } => find_first_table_var_in_expr(lhs, loop_var)
            .or_else(|| find_first_table_var_in_expr(rhs, loop_var)),
        _ => None,
    }
}

pub(in super::super) fn find_hoistable_loop_table(
    loop_var: u32,
    start: &GeneralExpr,
    end: &GeneralExpr,
    step_c: i64,
    body: &[GeneralStmt],
    int_vars: &[Option<u64>],
    int_elem_tables: &[bool],
) -> Option<u32> {
    let real_count = body.iter().filter(|s| !s.is_meta()).count();
    if *start != GeneralExpr::Int(1)
        || step_c != 1
        || real_count == 0
        || real_count > 4
        || super::super::opt::count_var_writes(body, loop_var) != 0
    {
        return None;
    }
    let cand_tvar = match end {
        GeneralExpr::Unary { op: LuaTok::Hash, expr: inner } => match &**inner {
            GeneralExpr::Var(tv) => Some(*tv),
            _ => None,
        },
        GeneralExpr::Int(e_c) if (1..=65_536).contains(e_c) => body.iter().find_map(|s| match s {
            GeneralStmt::TableSet {
                table: GeneralExpr::Var(tv),
                key: GeneralExpr::Var(kv),
                ..
            } if *kv == loop_var => Some(*tv),
            GeneralStmt::AssignVar { expr, .. } => find_first_table_var_in_expr(expr, loop_var),
            _ => None,
        }),
        _ => None,
    }?;
    let mut loop_int_vars = int_vars.to_vec();
    if let Some(slot) = loop_int_vars.get_mut(loop_var as usize) {
        *slot = Some(1024);
    }
    let mut saw_access = false;
    let hoisted_get = int_elem_tables
        .get(cand_tvar as usize)
        .copied()
        .unwrap_or(false)
        .then_some((cand_tvar, loop_var));
    for s in body {
        match s {
            GeneralStmt::AssignVar { var, expr } => {
                if *var == loop_var
                    || *var == cand_tvar
                    || expr_max_unboxed_int_with_hoisted(expr, &loop_int_vars, hoisted_get, 0)
                        .is_none_or(|b| b > MAX_TABLE_ELEM_FAST_INT)
                    || !expr_can_run_in_hoisted_table_loop(
                        expr,
                        cand_tvar,
                        loop_var,
                        &mut saw_access,
                    )
                {
                    return None;
                }
            }
            GeneralStmt::TableSet {
                table: GeneralExpr::Var(tv),
                key: GeneralExpr::Var(kv),
                val,
            } if *tv == cand_tvar && *kv == loop_var => {
                if expr_max_unboxed_int_with_hoisted(val, &loop_int_vars, hoisted_get, 0)
                    .is_none_or(|b| b > MAX_TABLE_ELEM_FAST_INT)
                    || !expr_can_run_in_hoisted_table_loop(
                        val,
                        cand_tvar,
                        loop_var,
                        &mut saw_access,
                    )
                {
                    return None;
                }
                saw_access = true;
            }
            s if s.is_meta() => {}
            _ => return None,
        }
    }
    saw_access.then_some(cand_tvar)
}

fn expr_is_infallible_for_precharge(expr: &GeneralExpr, st: &GenClifState<'_>) -> bool {
    match expr {
        GeneralExpr::Nil
        | GeneralExpr::Bool(_)
        | GeneralExpr::Int(_)
        | GeneralExpr::FloatBits(_)
        | GeneralExpr::ConstStr(_) => true,
        GeneralExpr::Var(v) => {
            let idx = *v as usize;
            st.is_i64_var.get(idx).copied().unwrap_or(false)
                || st.is_f64_var.get(idx).copied().unwrap_or(false)
        }
        GeneralExpr::SingleVal(inner) => expr_is_infallible_for_precharge(inner, st),
        _ => false,
    }
}

fn body_is_infallible_for_precharge(body: &[GeneralStmt], st: &GenClifState<'_>) -> bool {
    body.iter().all(|s| match s {
        s if s.is_meta() => true,
        GeneralStmt::AssignVar { expr, .. } => expr_is_infallible_for_precharge(expr, st),
        _ => false,
    })
}

pub(in super::super) fn lower_fast_int_for_range(
    b: &mut FunctionBuilder<'_>,
    st: &mut GenClifState<'_>,
    loop_var: u32,
    start: &GeneralExpr,
    end: &GeneralExpr,
    step_c: i64,
    body: &[GeneralStmt],
) -> Result<(), JitMutatorError> {
    let (start_v, end_v) =
        super::super::codegen::vm_link::lower_expr_pair_rooted(b, st, start, end)?;
    let mut precharged_fuel = false;
    let is_const_small = if let (GeneralExpr::Int(s_c), GeneralExpr::Int(e_c)) = (start, end) {
        if *s_c == 1 && step_c == 1 && (1..=256).contains(e_c) {
            if let Some(t_var) = find_dense_init_table_var(loop_var, body) {
                let tv = st.read_var_boxed(b, t_var);
                let len_v = b.ins().iconst(types::I64, *e_c);
                emit_call_void(
                    b,
                    st.call_conv,
                    jit_gen_table_prealloc_array as *const () as usize,
                    &[st.ctx_ptr, tv, len_v],
                );
            }
        }
        let trips = if *e_c >= *s_c { (*e_c - *s_c) / step_c + 1 } else { 0 };
        if (0..=1024).contains(&trips)
            && !general_stmts_have_loop_or_exit(body)
            && (trips <= 1 || body_is_infallible_for_precharge(body, st))
        {
            emit_fuel_check_n(b, st, trips.max(1));
            precharged_fuel = true;
        }
        (0..=65_536).contains(s_c) && (0..=65_536).contains(e_c)
    } else {
        false
    };

    if let Some(t_var) = find_hoistable_loop_table(
        loop_var,
        start,
        end,
        step_c,
        body,
        &st.nonneg_int_vars,
        &st.int_elem_tables,
    ) {
        let (fallback_b, exit_b) = (b.create_block(), b.create_block());
        emit_hoisted_table_loop(
            b,
            st,
            (t_var, loop_var),
            (start_v, end_v, step_c),
            precharged_fuel,
            body,
            (fallback_b, exit_b),
        )?;
        b.switch_to_block(fallback_b);
        let step_e = GeneralExpr::Int(step_c);
        let step_v: Value = b.ins().iconst(types::I64, encode_inline_int(step_c) as i64);
        lower_forprep_with_vals(b, st, loop_var, (start, &step_e), (start_v, end_v, step_v), body)?;
        b.ins().jump(exit_b, &[]);
        b.switch_to_block(exit_b);
        return Ok(());
    }

    if is_const_small {
        let exit_b = b.create_block();
        emit_rotated_int_loop(
            b,
            st,
            loop_var,
            (start_v, end_v, step_c),
            precharged_fuel,
            body,
            exit_b,
        )?;
        b.switch_to_block(exit_b);
        return Ok(());
    }

    let step_e = GeneralExpr::Int(step_c);
    let step_v = b.ins().iconst(types::I64, encode_inline_int(step_c) as i64);
    lower_forprep_with_vals(b, st, loop_var, (start, &step_e), (start_v, end_v, step_v), body)
}
