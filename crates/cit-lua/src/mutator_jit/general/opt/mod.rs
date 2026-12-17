//! Middle-end optimizer for the Tier-B General Lua 5.4 IR (`boajit::jit::mutator_jit::general::opt`).
//!
//! Performs semantics-preserving passes over [`GeneralIrProgram`] prior to Cranelift codegen:
//! 1. **Constant Folding & Short-Circuit Simplification:** Folds compile-time `Int`, `FloatBits`,
//!    `Bool`, `Nil`, and `ConstStr` (`#s`) expressions under Lua 5.4 arithmetic, bitwise,
//!    comparison, and logical (`and`/`or`/`not`) rules.
//! 2. **Constant-Condition Branch Folding:** Folds `GeneralStmt::If` with a compile-time known
//!    truthy/falsy condition when the dead branch contains no `::label::` targets.
//! 3. **Unreachable Code Elimination:** Drops statements following `Return`, `Break`, or `Goto`
//!    up to the next `Label` in the same block.
//! 4. **Loop-Invariant Constant/Pure Expression Hoisting (LICM):** Hoists infallibly pure,
//!    loop-invariant `AssignVar` computations out of `ForRange` and `While` loops when the
//!    target variable is assigned once and not modified elsewhere in the loop.

use rustc_hash::{FxHashMap, FxHashSet};

use crate::jit::mutator_jit::lua_parser::LuaTok;

mod dce;
mod inline;
mod upval_demote;
pub(crate) use inline::{
    collect_func_closure_bindings,
    collect_valid_block_copy_aliases as inline_collect_valid_block_copy_aliases,
    expr_references_binding, inline_helper_calls, rewrite_stmts_for_sra,
};
pub(crate) use upval_demote::{demote_unshared_main_upvals, stmts_reference_proto};

use self::dce::collect_read_vars_in_expr;
pub use self::dce::prune_unreachable_ast_funcs;
pub(crate) use self::dce::{
    collect_read_vars_in_stmts, eliminate_dead_class_tables_and_subfuncs,
    eliminate_dead_locals_with_classes,
};
use super::{GeneralAssignTarget, GeneralExpr, GeneralFuncIr, GeneralIrProgram, GeneralStmt};

struct OptConstPool<'a> {
    constants: &'a mut Vec<Vec<u8>>,
    index: FxHashMap<Vec<u8>, u32>,
}

impl<'a> OptConstPool<'a> {
    fn new(constants: &'a mut Vec<Vec<u8>>) -> Self {
        let mut index = FxHashMap::with_capacity_and_hasher(constants.len(), Default::default());
        for (i, c) in constants.iter().enumerate() {
            index.entry(c.clone()).or_insert(i as u32);
        }
        Self { constants, index }
    }

    fn intern(&mut self, bytes: Vec<u8>) -> u32 {
        if let Some(&idx) = self.index.get(&bytes) {
            return idx;
        }
        let idx = self.constants.len() as u32;
        self.index.insert(bytes.clone(), idx);
        self.constants.push(bytes);
        idx
    }

    fn get(&self, idx: usize) -> Option<&Vec<u8>> {
        self.constants.get(idx)
    }
}

/// Run all middle-end optimization passes on `prog` in-place.
pub fn optimize_general_program(prog: &mut GeneralIrProgram) {
    super::opt_sra::optimize_classes_inlining_and_sra(prog);
    let mut pool = OptConstPool::new(&mut prog.constants);
    optimize_func(&mut prog.main_func, &mut pool);
    for sub in &mut prog.sub_funcs {
        optimize_func(sub, &mut pool);
    }
}

fn optimize_func(func: &mut GeneralFuncIr, constants: &mut OptConstPool<'_>) {
    let mut optimized = Vec::with_capacity(func.stmts.len());
    let old_stmts = std::mem::take(&mut func.stmts);
    optimize_stmt_list(old_stmts, constants, &mut optimized);
    func.stmts = optimized;
}

fn optimize_stmt_list(
    stmts: Vec<GeneralStmt>,
    constants: &mut OptConstPool<'_>,
    out: &mut Vec<GeneralStmt>,
) {
    let mut terminated = false;
    for stmt in stmts {
        if terminated {
            if matches!(stmt, GeneralStmt::Label(_)) {
                terminated = false;
            } else {
                continue;
            }
        }
        optimize_single_stmt(stmt, constants, out);
        if matches!(
            out.last(),
            Some(
                GeneralStmt::Return(_)
                    | GeneralStmt::TailCall { .. }
                    | GeneralStmt::Break
                    | GeneralStmt::Goto(_)
            )
        ) {
            terminated = true;
        }
    }
}

fn optimize_single_stmt(
    stmt: GeneralStmt,
    constants: &mut OptConstPool<'_>,
    out: &mut Vec<GeneralStmt>,
) {
    match stmt {
        GeneralStmt::AssignVar { var, expr } => {
            out.push(GeneralStmt::AssignVar { var, expr: fold_expr(expr, constants) });
        }
        GeneralStmt::AssignUpval { upval, expr } => {
            out.push(GeneralStmt::AssignUpval { upval, expr: fold_expr(expr, constants) });
        }
        GeneralStmt::AssignBuf { expr } => {
            out.push(GeneralStmt::AssignBuf { expr: fold_expr(expr, constants) });
        }
        GeneralStmt::TableSet { table, key, val } => {
            out.push(GeneralStmt::TableSet {
                table: fold_expr(table, constants),
                key: fold_expr(key, constants),
                val: fold_expr(val, constants),
            });
        }
        GeneralStmt::MultiAssignCall { call, targets } => {
            out.push(GeneralStmt::MultiAssignCall { call: fold_expr(call, constants), targets });
        }
        GeneralStmt::ExprStmt(expr) => {
            let folded = fold_expr(expr, constants);
            if !is_trivially_pure_atom(&folded) {
                out.push(GeneralStmt::ExprStmt(folded));
            }
        }
        GeneralStmt::If { cond, then_body, else_body } => {
            optimize_if_stmt(cond, then_body, else_body, constants, out)
        }
        GeneralStmt::While { cond, body } => {
            optimize_while_stmt(cond, body, constants, out);
        }
        GeneralStmt::RepeatUntil { body, cond } => {
            let mut opt_body = Vec::with_capacity(body.len());
            optimize_stmt_list(body, constants, &mut opt_body);
            out.push(GeneralStmt::RepeatUntil { body: opt_body, cond: fold_expr(cond, constants) });
        }
        GeneralStmt::ForRange { loop_var, start, end, step, body } => {
            optimize_for_range_stmt(loop_var, start, end, step, body, constants, out)
        }
        GeneralStmt::ForIn { key_var, val_vars, closer_var, iter_kind, iter_arg, body } => {
            let mut opt_body = Vec::with_capacity(body.len());
            optimize_stmt_list(body, constants, &mut opt_body);
            out.push(GeneralStmt::ForIn {
                key_var,
                val_vars,
                closer_var,
                iter_kind,
                iter_arg: fold_expr(iter_arg, constants),
                body: opt_body,
            });
        }
        GeneralStmt::Return(exprs) => {
            let folded = exprs.into_iter().map(|e| fold_expr(e, constants)).collect();
            out.push(GeneralStmt::Return(folded));
        }
        GeneralStmt::TailCall { callee, args } => {
            let fc = fold_expr(callee, constants);
            let fa = args.into_iter().map(|e| fold_expr(e, constants)).collect();
            out.push(GeneralStmt::TailCall { callee: fc, args: fa });
        }
        GeneralStmt::IfPreambleNotHydrated(body) => {
            let mut opt_body = Vec::with_capacity(body.len());
            optimize_stmt_list(body, constants, &mut opt_body);
            out.push(GeneralStmt::IfPreambleNotHydrated(opt_body));
        }
        other @ (GeneralStmt::AllocUpvalCell(_)
        | GeneralStmt::CloseVar(_)
        | GeneralStmt::ClearVar(_)
        | GeneralStmt::SetLine(_)
        | GeneralStmt::SetDiag(_)
        | GeneralStmt::Break
        | GeneralStmt::Goto(_)
        | GeneralStmt::Label(_)) => out.push(other),
    }
}

fn optimize_if_stmt(
    cond: GeneralExpr,
    then_body: Vec<GeneralStmt>,
    else_body: Vec<GeneralStmt>,
    constants: &mut OptConstPool<'_>,
    out: &mut Vec<GeneralStmt>,
) {
    let folded_cond = fold_expr(cond, constants);
    let mut opt_then = Vec::with_capacity(then_body.len());
    optimize_stmt_list(then_body, constants, &mut opt_then);
    let mut opt_else = Vec::with_capacity(else_body.len());
    optimize_stmt_list(else_body, constants, &mut opt_else);

    match const_truthiness(&folded_cond) {
        Some(true) if !contains_label(&opt_else) => {
            out.extend(opt_then);
        }
        Some(false) if !contains_label(&opt_then) => {
            out.extend(opt_else);
        }
        _ => {
            out.push(GeneralStmt::If {
                cond: folded_cond,
                then_body: opt_then,
                else_body: opt_else,
            });
        }
    }
}

fn optimize_while_stmt(
    cond: GeneralExpr,
    body: Vec<GeneralStmt>,
    constants: &mut OptConstPool<'_>,
    out: &mut Vec<GeneralStmt>,
) {
    let folded_cond = fold_expr(cond, constants);
    let mut opt_body = Vec::with_capacity(body.len());
    optimize_stmt_list(body, constants, &mut opt_body);
    if const_truthiness(&folded_cond) == Some(false) && !contains_label(&opt_body) {
        return;
    }
    out.push(GeneralStmt::While { cond: folded_cond, body: opt_body });
}

fn optimize_for_range_stmt(
    loop_var: u32,
    start: GeneralExpr,
    end: GeneralExpr,
    step: GeneralExpr,
    body: Vec<GeneralStmt>,
    constants: &mut OptConstPool<'_>,
    out: &mut Vec<GeneralStmt>,
) {
    let start_f = fold_expr(start, constants);
    let end_f = fold_expr(end, constants);
    let step_f = fold_expr(step, constants);
    let mut opt_body = Vec::with_capacity(body.len());
    optimize_stmt_list(body, constants, &mut opt_body);

    let runs_at_least_once = match (&start_f, &end_f, &step_f) {
        (GeneralExpr::Int(s), GeneralExpr::Int(e), GeneralExpr::Int(c)) => {
            (*c > 0 && *s <= *e) || (*c < 0 && *s >= *e)
        }
        _ => false,
    };
    if !runs_at_least_once {
        out.push(GeneralStmt::ForRange {
            loop_var,
            start: start_f,
            end: end_f,
            step: step_f,
            body: opt_body,
        });
        return;
    }

    let mut write_counts: FxHashMap<u32, usize> = FxHashMap::default();
    collect_var_write_counts(&opt_body, &mut write_counts);
    let mut bound_vars: FxHashSet<u32> = FxHashSet::default();
    collect_read_vars_in_expr(&start_f, &mut bound_vars);
    collect_read_vars_in_expr(&end_f, &mut bound_vars);
    collect_read_vars_in_expr(&step_f, &mut bound_vars);

    let mut remaining_body = Vec::with_capacity(opt_body.len());
    let mut seen_control_flow = false;
    for stmt in opt_body {
        if !seen_control_flow {
            if let GeneralStmt::AssignVar { var, ref expr } = stmt {
                if !bound_vars.contains(&var)
                    && write_counts.get(&var).copied().unwrap_or(0) == 1
                    && is_infallible_loop_invariant_expr(expr, loop_var, &write_counts)
                {
                    collect_read_vars_in_expr(expr, &mut bound_vars);
                    out.push(stmt);
                    continue;
                }
            }
        }
        if !matches!(stmt, GeneralStmt::AssignVar { .. }) {
            seen_control_flow = true;
        }
        if !seen_control_flow {
            collect_read_vars_in_stmts(std::slice::from_ref(&stmt), &mut bound_vars);
        }
        remaining_body.push(stmt);
    }

    out.push(GeneralStmt::ForRange {
        loop_var,
        start: start_f,
        end: end_f,
        step: step_f,
        body: remaining_body,
    });
}

fn collect_var_write_counts(stmts: &[GeneralStmt], counts: &mut FxHashMap<u32, usize>) {
    for stmt in stmts {
        match stmt {
            GeneralStmt::AssignVar { var, .. }
            | GeneralStmt::CloseVar(var)
            | GeneralStmt::ClearVar(var) => {
                *counts.entry(*var).or_insert(0) += 1;
            }
            GeneralStmt::MultiAssignCall { targets, .. } => {
                for t in targets {
                    if let GeneralAssignTarget::Var(v) = t {
                        *counts.entry(*v).or_insert(0) += 1;
                    }
                }
            }
            GeneralStmt::If { then_body, else_body, .. } => {
                collect_var_write_counts(then_body, counts);
                collect_var_write_counts(else_body, counts);
            }
            GeneralStmt::While { body, .. }
            | GeneralStmt::RepeatUntil { body, .. }
            | GeneralStmt::IfPreambleNotHydrated(body) => {
                collect_var_write_counts(body, counts);
            }
            GeneralStmt::ForRange { loop_var, body, .. } => {
                *counts.entry(*loop_var).or_insert(0) += 1;
                collect_var_write_counts(body, counts);
            }
            GeneralStmt::ForIn { key_var, val_vars, body, .. } => {
                *counts.entry(*key_var).or_insert(0) += 1;
                for &vv in val_vars {
                    *counts.entry(vv).or_insert(0) += 1;
                }
                collect_var_write_counts(body, counts);
            }
            _ => {}
        }
    }
}

pub(crate) fn count_var_writes(stmts: &[GeneralStmt], target_var: u32) -> usize {
    let mut count = 0;
    for stmt in stmts {
        match stmt {
            GeneralStmt::AssignVar { var, .. } if *var == target_var => count += 1,
            GeneralStmt::CloseVar(var) | GeneralStmt::ClearVar(var) if *var == target_var => {
                count += 1
            }
            GeneralStmt::MultiAssignCall { targets, .. } => {
                for t in targets {
                    if matches!(t, GeneralAssignTarget::Var(v) if *v == target_var) {
                        count += 1;
                    }
                }
            }
            GeneralStmt::If { then_body, else_body, .. } => {
                count += count_var_writes(then_body, target_var);
                count += count_var_writes(else_body, target_var);
            }
            GeneralStmt::ForRange { loop_var, body, .. } => {
                if *loop_var == target_var {
                    count += 1;
                }
                count += count_var_writes(body, target_var);
            }
            GeneralStmt::ForIn { key_var, val_vars, body, .. } => {
                if *key_var == target_var {
                    count += 1;
                }
                count += val_vars.iter().filter(|&&vv| vv == target_var).count();
                count += count_var_writes(body, target_var);
            }
            GeneralStmt::While { body, .. }
            | GeneralStmt::RepeatUntil { body, .. }
            | GeneralStmt::IfPreambleNotHydrated(body) => {
                count += count_var_writes(body, target_var);
            }
            _ => {}
        }
    }
    count
}

fn is_infallible_loop_invariant_expr(
    expr: &GeneralExpr,
    loop_var: u32,
    write_counts: &FxHashMap<u32, usize>,
) -> bool {
    match expr {
        GeneralExpr::Nil
        | GeneralExpr::Bool(_)
        | GeneralExpr::Int(_)
        | GeneralExpr::FloatBits(_)
        | GeneralExpr::ConstStr(_)
        | GeneralExpr::GetMaxSize => true,
        GeneralExpr::Var(v) => *v != loop_var && !write_counts.contains_key(v),
        _ => false,
    }
}

fn is_trivially_pure_atom(expr: &GeneralExpr) -> bool {
    matches!(
        expr,
        GeneralExpr::Nil
            | GeneralExpr::Bool(_)
            | GeneralExpr::Int(_)
            | GeneralExpr::FloatBits(_)
            | GeneralExpr::ConstStr(_)
            | GeneralExpr::Var(_)
            | GeneralExpr::Upval(_)
            | GeneralExpr::GetBuf
            | GeneralExpr::GetMaxSize
    )
}

fn contains_label(stmts: &[GeneralStmt]) -> bool {
    for stmt in stmts {
        match stmt {
            GeneralStmt::Label(_) => return true,
            GeneralStmt::If { then_body, else_body, .. }
                if contains_label(then_body) || contains_label(else_body) =>
            {
                return true;
            }
            GeneralStmt::While { body, .. }
            | GeneralStmt::RepeatUntil { body, .. }
            | GeneralStmt::ForRange { body, .. }
            | GeneralStmt::ForIn { body, .. }
            | GeneralStmt::IfPreambleNotHydrated(body)
                if contains_label(body) =>
            {
                return true;
            }
            _ => {}
        }
    }
    false
}

fn const_truthiness(expr: &GeneralExpr) -> Option<bool> {
    match expr {
        GeneralExpr::Nil | GeneralExpr::Bool(false) => Some(false),
        GeneralExpr::Bool(true)
        | GeneralExpr::Int(_)
        | GeneralExpr::FloatBits(_)
        | GeneralExpr::ConstStr(_)
        | GeneralExpr::ClosureNew { .. } => Some(true),
        _ => None,
    }
}

fn fold_expr(expr: GeneralExpr, constants: &mut OptConstPool<'_>) -> GeneralExpr {
    match expr {
        GeneralExpr::SingleVal(inner) => {
            let folded = fold_expr(*inner, constants);
            if !matches!(
                folded,
                GeneralExpr::Call { .. }
                    | GeneralExpr::BuiltinCall { .. }
                    | GeneralExpr::VarargFirst
                    | GeneralExpr::Binary { op: LuaTok::KwAnd | LuaTok::KwOr, .. }
            ) {
                folded
            } else {
                GeneralExpr::SingleVal(Box::new(folded))
            }
        }
        GeneralExpr::TableNew { array_items, map_items } => GeneralExpr::TableNew {
            array_items: array_items.into_iter().map(|e| fold_expr(e, constants)).collect(),
            map_items: map_items
                .into_iter()
                .map(|(k, v)| (fold_expr(k, constants), fold_expr(v, constants)))
                .collect(),
        },
        GeneralExpr::TableGet { table, key } => GeneralExpr::TableGet {
            table: Box::new(fold_expr(*table, constants)),
            key: Box::new(fold_expr(*key, constants)),
        },
        GeneralExpr::Unary { op, expr: inner } => {
            let folded = fold_expr(*inner, constants);
            fold_unary(op, folded, constants.constants)
        }
        GeneralExpr::Binary { op, lhs, rhs } => {
            let l = fold_expr(*lhs, constants);
            let r = fold_expr(*rhs, constants);
            fold_binary(op, l, r)
        }
        GeneralExpr::Call { callee, args } => GeneralExpr::Call {
            callee: Box::new(fold_expr(*callee, constants)),
            args: args.into_iter().map(|a| fold_expr(a, constants)).collect(),
        },
        GeneralExpr::BuiltinCall { name, args } => fold_builtin_call(name, args, constants),
        other => other,
    }
}

fn preintern_grammar_builtin_consts(name: &str, constants: &mut OptConstPool<'_>) {
    match super::runtime_builtins::GeneralBuiltin::from_name(name) {
        Some(super::runtime_builtins::GeneralBuiltin::LuaflLex) => {
            for kw in [
                &b"kind"[..],
                b"text",
                b"pos",
                b"end_pos",
                b"depth",
                b"ident",
                b"int",
                b"float",
                b"str",
                b"delim",
                b"op",
                b",",
                b";",
                b"(",
                b")",
                b"=",
                b"==",
                b"!=",
                b"<=",
                b">=",
            ] {
                let _ = constants.intern(kw.to_vec());
            }
        }
        Some(super::runtime_builtins::GeneralBuiltin::LuaflGrammarExpand) => {
            for kw in [
                &b"w"[..],
                b"nt",
                b"seq",
                b"oneof",
                b"env",
                b"int",
                b"boundary_int",
                b"fuzz_int",
                b"opt",
                b"rep",
            ] {
                let _ = constants.intern(kw.to_vec());
            }
        }
        _ => {}
    }
}

fn fold_builtin_call(
    name: String,
    args: Vec<GeneralExpr>,
    constants: &mut OptConstPool<'_>,
) -> GeneralExpr {
    let folded_args: Vec<GeneralExpr> = args.into_iter().map(|a| fold_expr(a, constants)).collect();
    preintern_grammar_builtin_consts(&name, constants);
    if name == "string.char"
        && !folded_args.is_empty()
        && folded_args.iter().all(|a| matches!(a, GeneralExpr::Int(b) if (0..=255).contains(b)))
    {
        let bytes: Vec<u8> = folded_args
            .iter()
            .map(|a| match a {
                GeneralExpr::Int(b) => *b as u8,
                _ => 0,
            })
            .collect();
        return GeneralExpr::ConstStr(constants.intern(bytes));
    }
    if name == "string.rep" && folded_args.len() == 2 {
        if let (GeneralExpr::ConstStr(sid), GeneralExpr::Int(n)) =
            (&folded_args[0], &folded_args[1])
        {
            if *n <= 0 {
                return GeneralExpr::ConstStr(constants.intern(Vec::new()));
            }
            if let Some(src_b) = constants.get(*sid as usize) {
                let total = src_b.len().saturating_mul(*n as usize);
                if total <= super::short_str_intern::MAX_SHORT_STR_LEN {
                    return GeneralExpr::ConstStr(constants.intern(src_b.repeat(*n as usize)));
                }
            }
        }
    }
    if folded_args.len() == 1
        && matches!(
            super::runtime_builtins::GeneralBuiltin::from_name(&name),
            Some(
                super::runtime_builtins::GeneralBuiltin::LuaflCrc32
                    | super::runtime_builtins::GeneralBuiltin::LuaflAdler32
            )
        )
    {
        if let GeneralExpr::BuiltinCall { name: sub_name, args: sub_args } = &folded_args[0] {
            let tail_multi = sub_args.last().is_some_and(|e| {
                matches!(
                    e,
                    GeneralExpr::VarargFirst
                        | GeneralExpr::Call { .. }
                        | GeneralExpr::BuiltinCall { .. }
                )
            });
            if (sub_name == "string.sub" || sub_name == "buf:sub")
                && (2..=3).contains(&sub_args.len())
                && !tail_multi
            {
                return GeneralExpr::BuiltinCall { name, args: sub_args.clone() };
            }
        }
    }
    GeneralExpr::BuiltinCall { name, args: folded_args }
}

fn fold_unary(op: LuaTok, inner: GeneralExpr, constants: &[Vec<u8>]) -> GeneralExpr {
    match (&op, &inner) {
        (LuaTok::Minus, GeneralExpr::Int(i)) => GeneralExpr::Int(i.wrapping_neg()),
        (LuaTok::Minus, GeneralExpr::FloatBits(bits)) => {
            GeneralExpr::FloatBits(super::fast_types::encode_f64(-f64::from_bits(*bits)))
        }
        (LuaTok::Tilde, GeneralExpr::Int(i)) => GeneralExpr::Int(!i),
        (LuaTok::KwNot, _) => match const_truthiness(&inner) {
            Some(b) => GeneralExpr::Bool(!b),
            None => GeneralExpr::Unary { op, expr: Box::new(inner) },
        },
        (LuaTok::Hash, GeneralExpr::ConstStr(idx)) => {
            if let Some(bytes) = constants.get(*idx as usize) {
                GeneralExpr::Int(bytes.len() as i64)
            } else {
                GeneralExpr::Unary { op, expr: Box::new(inner) }
            }
        }
        _ => GeneralExpr::Unary { op, expr: Box::new(inner) },
    }
}

fn fold_binary(op: LuaTok, lhs: GeneralExpr, rhs: GeneralExpr) -> GeneralExpr {
    if op == LuaTok::Concat {
        return GeneralExpr::Binary { op, lhs: Box::new(lhs), rhs: Box::new(rhs) };
    }
    if op == LuaTok::KwAnd {
        if let Some(t) = const_truthiness(&lhs) {
            return if t { rhs } else { lhs };
        }
    }
    if op == LuaTok::KwOr {
        if let Some(t) = const_truthiness(&lhs) {
            return if t { lhs } else { rhs };
        }
    }
    if let (GeneralExpr::Int(a), GeneralExpr::Int(b)) = (&lhs, &rhs) {
        if let Some(folded) = fold_int_binary(&op, *a, *b) {
            return folded;
        }
    }
    if let Some((fa, fb)) = extract_float_pair(&lhs, &rhs) {
        if let Some(folded) = fold_float_binary(&op, fa, fb) {
            return folded;
        }
    }
    match (&op, &lhs, &rhs) {
        (LuaTok::EqEq, GeneralExpr::Nil, GeneralExpr::Nil) => GeneralExpr::Bool(true),
        (LuaTok::TildeEq, GeneralExpr::Nil, GeneralExpr::Nil) => GeneralExpr::Bool(false),
        (LuaTok::EqEq, GeneralExpr::Bool(a), GeneralExpr::Bool(b)) => GeneralExpr::Bool(a == b),
        (LuaTok::TildeEq, GeneralExpr::Bool(a), GeneralExpr::Bool(b)) => GeneralExpr::Bool(a != b),
        _ => GeneralExpr::Binary { op, lhs: Box::new(lhs), rhs: Box::new(rhs) },
    }
}

fn fold_int_binary(op: &LuaTok, a: i64, b: i64) -> Option<GeneralExpr> {
    match op {
        LuaTok::Plus => Some(GeneralExpr::Int(a.wrapping_add(b))),
        LuaTok::Minus => Some(GeneralExpr::Int(a.wrapping_sub(b))),
        LuaTok::Star => Some(GeneralExpr::Int(a.wrapping_mul(b))),
        LuaTok::FloorDiv if b != 0 => Some(GeneralExpr::Int(lua_floor_div_i64(a, b))),
        LuaTok::Percent if b != 0 => Some(GeneralExpr::Int(lua_floor_mod_i64(a, b))),
        LuaTok::Slash => {
            Some(GeneralExpr::FloatBits(super::fast_types::encode_f64((a as f64) / (b as f64))))
        }
        LuaTok::Caret => {
            Some(GeneralExpr::FloatBits(super::fast_types::encode_f64((a as f64).powf(b as f64))))
        }
        LuaTok::Amp => Some(GeneralExpr::Int(a & b)),
        LuaTok::Pipe => Some(GeneralExpr::Int(a | b)),
        LuaTok::Tilde => Some(GeneralExpr::Int(a ^ b)),
        LuaTok::Shl => Some(GeneralExpr::Int(lua_shl_i64(a, b))),
        LuaTok::Shr => Some(GeneralExpr::Int(lua_shr_i64(a, b))),
        LuaTok::EqEq => Some(GeneralExpr::Bool(a == b)),
        LuaTok::TildeEq => Some(GeneralExpr::Bool(a != b)),
        LuaTok::Lt => Some(GeneralExpr::Bool(a < b)),
        LuaTok::LtEq => Some(GeneralExpr::Bool(a <= b)),
        LuaTok::Gt => Some(GeneralExpr::Bool(a > b)),
        LuaTok::GtEq => Some(GeneralExpr::Bool(a >= b)),
        _ => None,
    }
}

fn extract_float_pair(lhs: &GeneralExpr, rhs: &GeneralExpr) -> Option<(f64, f64)> {
    match (lhs, rhs) {
        (GeneralExpr::FloatBits(ab), GeneralExpr::FloatBits(bb)) => {
            Some((f64::from_bits(*ab), f64::from_bits(*bb)))
        }
        (GeneralExpr::FloatBits(ab), GeneralExpr::Int(b)) => Some((f64::from_bits(*ab), *b as f64)),
        (GeneralExpr::Int(a), GeneralExpr::FloatBits(bb)) => Some((*a as f64, f64::from_bits(*bb))),
        _ => None,
    }
}

fn fold_float_binary(op: &LuaTok, fa: f64, fb: f64) -> Option<GeneralExpr> {
    use super::fast_types::encode_f64;
    match op {
        LuaTok::Plus => Some(GeneralExpr::FloatBits(encode_f64(fa + fb))),
        LuaTok::Minus => Some(GeneralExpr::FloatBits(encode_f64(fa - fb))),
        LuaTok::Star => Some(GeneralExpr::FloatBits(encode_f64(fa * fb))),
        LuaTok::Slash => Some(GeneralExpr::FloatBits(encode_f64(fa / fb))),
        LuaTok::Caret => Some(GeneralExpr::FloatBits(encode_f64(fa.powf(fb)))),
        _ => None,
    }
}

fn lua_floor_div_i64(a: i64, b: i64) -> i64 {
    if b == -1 {
        return a.wrapping_neg();
    }
    let q = a / b;
    let r = a % b;
    if (r != 0) && ((r ^ b) < 0) {
        q - 1
    } else {
        q
    }
}

fn lua_floor_mod_i64(a: i64, b: i64) -> i64 {
    if b == -1 {
        return 0;
    }
    let r = a % b;
    if (r != 0) && ((r ^ b) < 0) {
        r + b
    } else {
        r
    }
}

fn lua_shl_i64(a: i64, b: i64) -> i64 {
    if b < 0 {
        let neg = b.unsigned_abs();
        if neg >= 64 {
            0
        } else {
            ((a as u64) >> neg) as i64
        }
    } else if (b as u64) >= 64 {
        0
    } else {
        ((a as u64) << (b as u32)) as i64
    }
}

fn lua_shr_i64(a: i64, b: i64) -> i64 {
    if b < 0 {
        let neg = b.unsigned_abs();
        if neg >= 64 {
            0
        } else {
            ((a as u64) << neg) as i64
        }
    } else if (b as u64) >= 64 {
        0
    } else {
        ((a as u64) >> (b as u32)) as i64
    }
}
