//! Lexical-scope-accurate free-variable capture analysis for [`super::FuncLowerer`].
//!
//! Ensures only outer locals genuinely referenced as free variables inside nested functions
//! (`FuncDecl` / `FuncLit`) are promoted to heap upvalue cells; shadowed inner locals,
//! inner parameters, and inner `for` loop variables stay in register-allocated SSA `Var`s.

use std::collections::HashSet;

use rustc_hash::FxHashSet;

use super::split_local_attr;
use crate::jit::mutator_jit::lua_parser::{LuaAstExpr, LuaAstStmt};

#[inline]
fn is_bound_in_inner(scopes: &[FxHashSet<String>], name: &str) -> bool {
    scopes.iter().rev().any(|s| s.contains(name))
}

#[inline]
fn bind_in_top(scopes: &mut [FxHashSet<String>], name: &str) {
    if let Some(top) = scopes.last_mut() {
        top.insert(name.to_string());
    }
}

/// Collect identifiers referenced as free variables inside any nested function declared within `stmts`.
pub(super) fn collect_captured_vars_in_stmts(stmts: &[LuaAstStmt], out: &mut HashSet<String>) {
    for stmt in stmts {
        match stmt {
            LuaAstStmt::FuncDecl { name, params, body } => {
                out.insert(name.clone());
                collect_func_free_vars(params, body, out);
            }
            LuaAstStmt::Local { inits, .. } => {
                for e in inits {
                    collect_captured_vars_in_expr(e, out);
                }
            }
            LuaAstStmt::Assign { targets, values } => {
                for e in targets.iter().chain(values.iter()) {
                    collect_captured_vars_in_expr(e, out);
                }
            }
            LuaAstStmt::If { cond, then_body, else_body } => {
                collect_captured_vars_in_expr(cond, out);
                collect_captured_vars_in_stmts(then_body, out);
                collect_captured_vars_in_stmts(else_body, out);
            }
            LuaAstStmt::While { cond, body } | LuaAstStmt::RepeatUntil { body, cond } => {
                collect_captured_vars_in_expr(cond, out);
                collect_captured_vars_in_stmts(body, out);
            }
            LuaAstStmt::ForRange { start, end, step, body, .. } => {
                collect_captured_vars_in_expr(start, out);
                collect_captured_vars_in_expr(end, out);
                if let Some(st) = step {
                    collect_captured_vars_in_expr(st, out);
                }
                collect_captured_vars_in_stmts(body, out);
            }
            LuaAstStmt::ForIn { iter, body, .. } => {
                collect_captured_vars_in_expr(iter, out);
                collect_captured_vars_in_stmts(body, out);
            }
            LuaAstStmt::DoBlock(body) => collect_captured_vars_in_stmts(body, out),
            LuaAstStmt::Return(Some(e)) | LuaAstStmt::CallStmt(e) => {
                collect_captured_vars_in_expr(e, out);
            }
            LuaAstStmt::ReturnMulti(es) => {
                for e in es {
                    collect_captured_vars_in_expr(e, out);
                }
            }
            _ => {}
        }
    }
}

fn collect_captured_vars_in_expr(expr: &LuaAstExpr, out: &mut HashSet<String>) {
    match expr {
        LuaAstExpr::FuncLit { params, body, .. } => collect_func_free_vars(params, body, out),
        LuaAstExpr::TableLit(items) => {
            for e in items {
                collect_captured_vars_in_expr(e, out);
            }
        }
        LuaAstExpr::TableMap(pairs) => {
            for (k_opt, v) in pairs {
                if let Some(k) = k_opt {
                    collect_captured_vars_in_expr(k, out);
                }
                collect_captured_vars_in_expr(v, out);
            }
        }
        LuaAstExpr::Index(a, b) | LuaAstExpr::Binary { lhs: a, rhs: b, .. } => {
            collect_captured_vars_in_expr(a, out);
            collect_captured_vars_in_expr(b, out);
        }
        LuaAstExpr::Field(a, _) | LuaAstExpr::Unary { expr: a, .. } | LuaAstExpr::Lined(_, a) => {
            collect_captured_vars_in_expr(a, out);
        }
        LuaAstExpr::Call { callee, args, .. } => {
            collect_captured_vars_in_expr(callee, out);
            for a in args {
                collect_captured_vars_in_expr(a, out);
            }
        }
        _ => {}
    }
}

fn collect_func_free_vars(params: &[String], body: &[LuaAstStmt], out: &mut HashSet<String>) {
    let mut param_scope = FxHashSet::default();
    for p in params {
        if p != "..." {
            param_scope.insert(p.clone());
        }
    }
    let mut scopes = vec![param_scope, FxHashSet::default()];
    scan_inner_stmts(body, &mut scopes, out);
}

fn scan_inner_stmts(
    stmts: &[LuaAstStmt],
    scopes: &mut Vec<FxHashSet<String>>,
    out: &mut HashSet<String>,
) {
    for stmt in stmts {
        match stmt {
            LuaAstStmt::FuncDecl { name, params, body } => {
                if !is_bound_in_inner(scopes, name) {
                    out.insert(name.clone());
                }
                bind_in_top(scopes, name);
                let mut pscope = FxHashSet::default();
                for p in params {
                    if p != "..." {
                        pscope.insert(p.clone());
                    }
                }
                scopes.push(pscope);
                scopes.push(FxHashSet::default());
                scan_inner_stmts(body, scopes, out);
                scopes.pop();
                scopes.pop();
            }
            LuaAstStmt::Local { names, inits } => {
                for e in inits {
                    scan_inner_expr(e, scopes, out);
                }
                for raw in names {
                    let (base, _) = split_local_attr(raw);
                    bind_in_top(scopes, base);
                }
            }
            LuaAstStmt::Assign { targets, values } => {
                for e in targets.iter().chain(values.iter()) {
                    scan_inner_expr(e, scopes, out);
                }
            }
            LuaAstStmt::If { cond, then_body, else_body } => {
                scan_inner_expr(cond, scopes, out);
                scopes.push(FxHashSet::default());
                scan_inner_stmts(then_body, scopes, out);
                scopes.pop();
                scopes.push(FxHashSet::default());
                scan_inner_stmts(else_body, scopes, out);
                scopes.pop();
            }
            LuaAstStmt::While { cond, body } => {
                scan_inner_expr(cond, scopes, out);
                scopes.push(FxHashSet::default());
                scan_inner_stmts(body, scopes, out);
                scopes.pop();
            }
            LuaAstStmt::RepeatUntil { body, cond } => {
                scopes.push(FxHashSet::default());
                scan_inner_stmts(body, scopes, out);
                scan_inner_expr(cond, scopes, out);
                scopes.pop();
            }
            LuaAstStmt::ForRange { var, start, end, step, body } => {
                scan_inner_expr(start, scopes, out);
                scan_inner_expr(end, scopes, out);
                if let Some(st) = step {
                    scan_inner_expr(st, scopes, out);
                }
                let mut fscope = FxHashSet::default();
                fscope.insert(var.clone());
                scopes.push(fscope);
                scan_inner_stmts(body, scopes, out);
                scopes.pop();
            }
            LuaAstStmt::ForIn { vars, iter, body } => {
                scan_inner_expr(iter, scopes, out);
                let mut fscope = FxHashSet::default();
                for v in vars {
                    fscope.insert(v.clone());
                }
                scopes.push(fscope);
                scan_inner_stmts(body, scopes, out);
                scopes.pop();
            }
            LuaAstStmt::DoBlock(body) => {
                scopes.push(FxHashSet::default());
                scan_inner_stmts(body, scopes, out);
                scopes.pop();
            }
            LuaAstStmt::Return(Some(e)) | LuaAstStmt::CallStmt(e) => {
                scan_inner_expr(e, scopes, out);
            }
            LuaAstStmt::ReturnMulti(es) => {
                for e in es {
                    scan_inner_expr(e, scopes, out);
                }
            }
            _ => {}
        }
    }
}

fn scan_inner_expr(
    expr: &LuaAstExpr,
    scopes: &mut Vec<FxHashSet<String>>,
    out: &mut HashSet<String>,
) {
    match expr {
        LuaAstExpr::Ident(name) => {
            if !is_bound_in_inner(scopes, name) {
                out.insert(name.clone());
                if !is_bound_in_inner(scopes, "_ENV") {
                    out.insert(String::from("_ENV"));
                }
            }
        }
        LuaAstExpr::FuncLit { params, body, .. } => {
            let mut pscope = FxHashSet::default();
            for p in params {
                if p != "..." {
                    pscope.insert(p.clone());
                }
            }
            scopes.push(pscope);
            scopes.push(FxHashSet::default());
            scan_inner_stmts(body, scopes, out);
            scopes.pop();
            scopes.pop();
        }
        LuaAstExpr::TableLit(items) => {
            for e in items {
                scan_inner_expr(e, scopes, out);
            }
        }
        LuaAstExpr::TableMap(pairs) => {
            for (k_opt, v) in pairs {
                if let Some(k) = k_opt {
                    scan_inner_expr(k, scopes, out);
                }
                scan_inner_expr(v, scopes, out);
            }
        }
        LuaAstExpr::Index(a, b) | LuaAstExpr::Binary { lhs: a, rhs: b, .. } => {
            scan_inner_expr(a, scopes, out);
            scan_inner_expr(b, scopes, out);
        }
        LuaAstExpr::Field(a, _) | LuaAstExpr::Unary { expr: a, .. } | LuaAstExpr::Lined(_, a) => {
            scan_inner_expr(a, scopes, out);
        }
        LuaAstExpr::Call { callee, args, .. } => {
            scan_inner_expr(callee, scopes, out);
            for a in args {
                scan_inner_expr(a, scopes, out);
            }
        }
        _ => {}
    }
}

pub(crate) fn stmts_assign_ident(stmts: &[LuaAstStmt], target_name: &str) -> bool {
    fn expr_assigns(e: &LuaAstExpr, target_name: &str) -> bool {
        match e {
            LuaAstExpr::FuncLit { params, body, .. } => {
                !params.iter().any(|p| p == target_name) && stmts_assign_ident(body, target_name)
            }
            LuaAstExpr::TableLit(items) => items.iter().any(|x| expr_assigns(x, target_name)),
            LuaAstExpr::TableMap(pairs) => pairs.iter().any(|(k, v)| {
                k.as_ref().is_some_and(|ke| expr_assigns(ke, target_name))
                    || expr_assigns(v, target_name)
            }),
            LuaAstExpr::Index(a, b) | LuaAstExpr::Binary { lhs: a, rhs: b, .. } => {
                expr_assigns(a, target_name) || expr_assigns(b, target_name)
            }
            LuaAstExpr::Field(a, _)
            | LuaAstExpr::Unary { expr: a, .. }
            | LuaAstExpr::Lined(_, a) => expr_assigns(a, target_name),
            LuaAstExpr::Call { callee, args, .. } => {
                expr_assigns(callee, target_name)
                    || args.iter().any(|a| expr_assigns(a, target_name))
            }
            _ => false,
        }
    }
    stmts.iter().any(|s| match s {
        LuaAstStmt::Assign { targets, values } => {
            targets.iter().any(|t| matches!(t, LuaAstExpr::Ident(n) if n == target_name))
                || values.iter().any(|v| expr_assigns(v, target_name))
        }
        LuaAstStmt::Local { inits, .. } => inits.iter().any(|e| expr_assigns(e, target_name)),
        LuaAstStmt::If { cond, then_body, else_body } => {
            expr_assigns(cond, target_name)
                || stmts_assign_ident(then_body, target_name)
                || stmts_assign_ident(else_body, target_name)
        }
        LuaAstStmt::While { cond, body } | LuaAstStmt::RepeatUntil { body, cond } => {
            expr_assigns(cond, target_name) || stmts_assign_ident(body, target_name)
        }
        LuaAstStmt::ForRange { start, end, step, body, .. } => {
            expr_assigns(start, target_name)
                || expr_assigns(end, target_name)
                || step.as_ref().is_some_and(|st| expr_assigns(st, target_name))
                || stmts_assign_ident(body, target_name)
        }
        LuaAstStmt::ForIn { iter, body, .. } => {
            expr_assigns(iter, target_name) || stmts_assign_ident(body, target_name)
        }
        LuaAstStmt::DoBlock(body) => stmts_assign_ident(body, target_name),
        LuaAstStmt::FuncDecl { name, params, body } => {
            name == target_name
                || (!params.iter().any(|p| p == target_name)
                    && stmts_assign_ident(body, target_name))
        }
        LuaAstStmt::Return(Some(e)) | LuaAstStmt::CallStmt(e) => expr_assigns(e, target_name),
        LuaAstStmt::ReturnMulti(es) => es.iter().any(|e| expr_assigns(e, target_name)),
        _ => false,
    })
}

pub(crate) fn collect_idents_in_stmts(stmts: &[LuaAstStmt], all: bool, out: &mut HashSet<String>) {
    for s in stmts {
        match s {
            LuaAstStmt::FuncDecl { name, body, .. } => {
                out.insert(name.clone());
                collect_idents_in_stmts(body, true, out);
            }
            LuaAstStmt::Local { names, inits } => {
                if all {
                    names.iter().for_each(|n| {
                        out.insert(split_local_attr(n).0.to_string());
                    });
                }
                inits.iter().for_each(|e| collect_idents_in_expr(e, all, out));
            }
            LuaAstStmt::Assign { targets, values } => {
                targets
                    .iter()
                    .chain(values.iter())
                    .for_each(|e| collect_idents_in_expr(e, all, out));
            }
            LuaAstStmt::If { cond, then_body, else_body } => {
                collect_idents_in_expr(cond, all, out);
                collect_idents_in_stmts(then_body, all, out);
                collect_idents_in_stmts(else_body, all, out);
            }
            LuaAstStmt::While { cond, body } | LuaAstStmt::RepeatUntil { body, cond } => {
                collect_idents_in_expr(cond, all, out);
                collect_idents_in_stmts(body, all, out);
            }
            LuaAstStmt::ForRange { start, end, step, body, .. } => {
                collect_idents_in_expr(start, all, out);
                collect_idents_in_expr(end, all, out);
                if let Some(st) = step {
                    collect_idents_in_expr(st, all, out);
                }
                collect_idents_in_stmts(body, all, out);
            }
            LuaAstStmt::ForIn { iter, body, .. } => {
                collect_idents_in_expr(iter, all, out);
                collect_idents_in_stmts(body, all, out);
            }
            LuaAstStmt::DoBlock(body) => collect_idents_in_stmts(body, all, out),
            LuaAstStmt::Return(Some(e)) | LuaAstStmt::CallStmt(e) => {
                collect_idents_in_expr(e, all, out)
            }
            LuaAstStmt::ReturnMulti(es) => {
                es.iter().for_each(|e| collect_idents_in_expr(e, all, out))
            }
            _ => {}
        }
    }
}

fn collect_idents_in_expr(expr: &LuaAstExpr, all: bool, out: &mut HashSet<String>) {
    match expr {
        LuaAstExpr::Ident(n) if all => {
            out.insert(n.clone());
        }
        LuaAstExpr::FuncLit { body, .. } => collect_idents_in_stmts(body, true, out),
        LuaAstExpr::TableLit(items) => {
            items.iter().for_each(|e| collect_idents_in_expr(e, all, out));
        }
        LuaAstExpr::TableMap(pairs) => {
            for (k_opt, v) in pairs {
                if let Some(k) = k_opt {
                    collect_idents_in_expr(k, all, out);
                }
                collect_idents_in_expr(v, all, out);
            }
        }
        LuaAstExpr::Index(a, b) | LuaAstExpr::Binary { lhs: a, rhs: b, .. } => {
            collect_idents_in_expr(a, all, out);
            collect_idents_in_expr(b, all, out);
        }
        LuaAstExpr::Field(a, _) | LuaAstExpr::Unary { expr: a, .. } | LuaAstExpr::Lined(_, a) => {
            collect_idents_in_expr(a, all, out);
        }
        LuaAstExpr::Call { callee, args, .. } => {
            collect_idents_in_expr(callee, all, out);
            args.iter().for_each(|a| collect_idents_in_expr(a, all, out));
        }
        _ => {}
    }
}

/// Return `true` if evaluating `expr` can invoke a Lua/builtin call or metamethod.
pub(super) fn ast_expr_has_call(expr: &LuaAstExpr) -> bool {
    match expr {
        LuaAstExpr::Call { .. } => true,
        LuaAstExpr::Unary { expr: inner, .. }
        | LuaAstExpr::Field(inner, _)
        | LuaAstExpr::Lined(_, inner) => ast_expr_has_call(inner),
        LuaAstExpr::Binary { lhs, rhs, .. } | LuaAstExpr::Index(lhs, rhs) => {
            ast_expr_has_call(lhs) || ast_expr_has_call(rhs)
        }
        LuaAstExpr::TableLit(items) => items.iter().any(ast_expr_has_call),
        LuaAstExpr::TableMap(pairs) => pairs.iter().any(|(k_opt, v)| {
            k_opt.as_ref().is_some_and(ast_expr_has_call) || ast_expr_has_call(v)
        }),
        _ => false,
    }
}
