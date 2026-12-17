//! Scoped statement/expression table-escape and mutation scanner for [`super`].

use std::collections::HashSet;

use super::const_shape::{
    eval_projection, is_pick_call, record_projection_subexpr_mutations, AliasEntry, AliasMap,
};
use super::{call_arg_may_be_mutated, strip_local_attr, PreambleMutationCtx};
use crate::jit::mutator_jit::lua_parser::{LuaAstExpr, LuaAstStmt, LuaTok};

pub(super) fn record_table_escape(
    expr: &LuaAstExpr,
    ctx: &PreambleMutationCtx<'_>,
    shadowed: &HashSet<&str>,
    aliases: &AliasMap<'_>,
    out: &mut HashSet<String>,
) {
    match expr {
        LuaAstExpr::Unary { op: LuaTok::LParen, expr: inner } => {
            record_table_escape(inner, ctx, shadowed, aliases, out);
        }
        LuaAstExpr::Binary { op: LuaTok::KwAnd | LuaTok::KwOr, lhs, rhs } => {
            record_table_escape(lhs, ctx, shadowed, aliases, out);
            record_table_escape(rhs, ctx, shadowed, aliases, out);
        }
        LuaAstExpr::Ident(_) | LuaAstExpr::Field(..) | LuaAstExpr::Index(..) => {
            if let Some((roots, _)) = eval_projection(expr, ctx, shadowed, aliases) {
                out.extend(roots);
            }
        }
        _ => {
            if is_pick_call(expr).is_some() {
                if let Some((roots, _)) = eval_projection(expr, ctx, shadowed, aliases) {
                    out.extend(roots);
                }
            }
        }
    }
}

pub(super) fn record_stmt_mutations(
    stmts: &[LuaAstStmt],
    ctx: &PreambleMutationCtx<'_>,
    outer_shadowed: &HashSet<&str>,
    out: &mut HashSet<String>,
) {
    let mut shadowed = outer_shadowed.clone();
    let mut aliases = AliasMap::new();
    record_stmt_mutations_scoped(stmts, ctx, &mut shadowed, &mut aliases, out);
}

fn record_stmt_mutations_with_aliases<'a>(
    stmts: &'a [LuaAstStmt],
    ctx: &PreambleMutationCtx<'_>,
    outer_shadowed: &HashSet<&'a str>,
    outer_aliases: &AliasMap<'a>,
    out: &mut HashSet<String>,
) {
    let mut shadowed = outer_shadowed.clone();
    let mut aliases = outer_aliases.clone();
    record_stmt_mutations_scoped(stmts, ctx, &mut shadowed, &mut aliases, out);
}

fn record_stmt_mutations_scoped<'a>(
    stmts: &'a [LuaAstStmt],
    ctx: &PreambleMutationCtx<'_>,
    shadowed: &mut HashSet<&'a str>,
    aliases: &mut AliasMap<'a>,
    out: &mut HashSet<String>,
) {
    for s in stmts {
        match s {
            LuaAstStmt::Assign { targets, values } => {
                for t in targets {
                    match t {
                        LuaAstExpr::Ident(n)
                            if !shadowed.contains(n.as_str())
                                && ctx.all_locals.contains(n.as_str()) =>
                        {
                            out.insert(n.clone());
                        }
                        LuaAstExpr::Index(base, _) | LuaAstExpr::Field(base, _) => {
                            if let Some(r) = expr_root_ident(base) {
                                if !shadowed.contains(r) && ctx.all_locals.contains(r) {
                                    out.insert(r.to_string());
                                }
                            }
                            record_table_escape(base, ctx, shadowed, aliases, out);
                            record_expr_mutations(t, ctx, shadowed, aliases, out);
                        }
                        _ => record_expr_mutations(t, ctx, shadowed, aliases, out),
                    }
                }
                for v in values {
                    record_table_escape(v, ctx, shadowed, aliases, out);
                    record_expr_mutations(v, ctx, shadowed, aliases, out);
                }
            }
            LuaAstStmt::Local { names, inits } => {
                let mut pending_aliases: Vec<(&'a str, Option<AliasEntry>)> =
                    Vec::with_capacity(names.len());
                for (idx, e) in inits.iter().enumerate() {
                    if let Some(raw_n) = names.get(idx) {
                        if let Some((roots, shape)) = eval_projection(e, ctx, shadowed, aliases) {
                            record_projection_subexpr_mutations(e, ctx, shadowed, aliases, out);
                            let entry = if roots.is_empty() || shape.is_scalar() {
                                None
                            } else {
                                Some(AliasEntry { roots, shape })
                            };
                            pending_aliases.push((strip_local_attr(raw_n), entry));
                            continue;
                        }
                    }
                    record_table_escape(e, ctx, shadowed, aliases, out);
                    record_expr_mutations(e, ctx, shadowed, aliases, out);
                }
                for raw_n in names {
                    let n = strip_local_attr(raw_n);
                    shadowed.insert(n);
                    aliases.remove(n);
                }
                for (n, entry_opt) in pending_aliases {
                    if let Some(entry) = entry_opt {
                        aliases.insert(n, entry);
                    }
                }
            }
            LuaAstStmt::FuncDecl { name, params, body } => {
                let mut fn_sh = shadowed.clone();
                let mut fn_aliases = aliases.clone();
                if let Some((root, _)) = name.split_once('.').or_else(|| name.split_once(':')) {
                    if !shadowed.contains(root)
                        && (ctx.all_locals.contains(root) || ctx.table_locals.contains(root))
                    {
                        out.insert(root.to_string());
                    }
                    if let Some(entry) = aliases.get(root) {
                        out.extend(entry.roots.iter().cloned());
                    }
                } else {
                    shadowed.insert(name.as_str());
                    aliases.remove(name.as_str());
                    fn_sh.insert(name.as_str());
                    fn_aliases.remove(name.as_str());
                }
                for p in params {
                    fn_sh.insert(p.as_str());
                    fn_aliases.remove(p.as_str());
                }
                record_stmt_mutations_with_aliases(body, ctx, &fn_sh, &fn_aliases, out);
            }
            other => record_control_stmt_mutations(other, ctx, shadowed, aliases, out),
        }
    }
}

fn record_control_stmt_mutations<'a>(
    stmt: &'a LuaAstStmt,
    ctx: &PreambleMutationCtx<'_>,
    shadowed: &HashSet<&'a str>,
    aliases: &AliasMap<'a>,
    out: &mut HashSet<String>,
) {
    match stmt {
        LuaAstStmt::DoBlock(body) => {
            record_stmt_mutations_with_aliases(body, ctx, shadowed, aliases, out);
        }
        LuaAstStmt::If { cond, then_body, else_body } => {
            record_expr_mutations(cond, ctx, shadowed, aliases, out);
            record_stmt_mutations_with_aliases(then_body, ctx, shadowed, aliases, out);
            record_stmt_mutations_with_aliases(else_body, ctx, shadowed, aliases, out);
        }
        LuaAstStmt::While { cond, body } => {
            record_expr_mutations(cond, ctx, shadowed, aliases, out);
            record_stmt_mutations_with_aliases(body, ctx, shadowed, aliases, out);
        }
        LuaAstStmt::RepeatUntil { body, cond } => {
            let mut body_sh = shadowed.clone();
            let mut body_aliases = aliases.clone();
            record_stmt_mutations_scoped(body, ctx, &mut body_sh, &mut body_aliases, out);
            record_expr_mutations(cond, ctx, &body_sh, &body_aliases, out);
        }
        LuaAstStmt::ForRange { var, start, end, step, body } => {
            record_expr_mutations(start, ctx, shadowed, aliases, out);
            record_expr_mutations(end, ctx, shadowed, aliases, out);
            if let Some(st) = step {
                record_expr_mutations(st, ctx, shadowed, aliases, out);
            }
            let mut loop_sh = shadowed.clone();
            let mut loop_aliases = aliases.clone();
            loop_sh.insert(var.as_str());
            loop_aliases.remove(var.as_str());
            record_stmt_mutations_with_aliases(body, ctx, &loop_sh, &loop_aliases, out);
        }
        LuaAstStmt::ForIn { vars, iter, body } => {
            let iter_elem = extract_for_in_iter_elem(iter, ctx, shadowed, aliases, out);
            let mut loop_sh = shadowed.clone();
            let mut loop_aliases = aliases.clone();
            for v in vars {
                loop_sh.insert(v.as_str());
                if let Some(entry) = &iter_elem {
                    loop_aliases.insert(v.as_str(), entry.clone());
                } else {
                    loop_aliases.remove(v.as_str());
                }
            }
            record_stmt_mutations_with_aliases(body, ctx, &loop_sh, &loop_aliases, out);
        }
        LuaAstStmt::Return(Some(e)) => {
            record_table_escape(e, ctx, shadowed, aliases, out);
            record_expr_mutations(e, ctx, shadowed, aliases, out);
        }
        LuaAstStmt::ReturnMulti(es) => {
            for e in es {
                record_table_escape(e, ctx, shadowed, aliases, out);
                record_expr_mutations(e, ctx, shadowed, aliases, out);
            }
        }
        LuaAstStmt::CallStmt(e) => record_expr_mutations(e, ctx, shadowed, aliases, out),
        _ => {}
    }
}

fn extract_for_in_iter_elem(
    iter: &LuaAstExpr,
    ctx: &PreambleMutationCtx<'_>,
    shadowed: &HashSet<&str>,
    aliases: &AliasMap<'_>,
    out: &mut HashSet<String>,
) -> Option<AliasEntry> {
    if let LuaAstExpr::Call { callee, method: None, args } = iter {
        if matches!(
            &**callee,
            LuaAstExpr::Ident(id)
                if matches!(id.as_str(), "pairs" | "ipairs" | "next")
                    && !shadowed.contains(id.as_str())
        ) {
            if !ctx.has_getmetatable && matches!(&**callee, LuaAstExpr::Ident(id) if id != "next") {
                for a in args {
                    record_expr_mutations(a, ctx, shadowed, aliases, out);
                }
            } else {
                record_expr_mutations(iter, ctx, shadowed, aliases, out);
            }
            let arg0 = args.first()?;
            let (roots, base_shape) = eval_projection(arg0, ctx, shadowed, aliases)?;
            let elem_shape = base_shape.project_index();
            if roots.is_empty() || elem_shape.is_scalar() {
                return None;
            }
            return Some(AliasEntry { roots, shape: elem_shape });
        }
    }
    record_expr_mutations(iter, ctx, shadowed, aliases, out);
    None
}

pub(super) fn expr_root_ident(expr: &LuaAstExpr) -> Option<&str> {
    match expr {
        LuaAstExpr::Ident(n) => Some(n.as_str()),
        LuaAstExpr::Index(base, _) | LuaAstExpr::Field(base, _) => expr_root_ident(base),
        _ => is_pick_call(expr).and_then(expr_root_ident),
    }
}

pub(super) fn is_readonly_builtin_callee(
    callee: &LuaAstExpr,
    has_method: bool,
    shadowed: &HashSet<&str>,
    ctx: &PreambleMutationCtx<'_>,
) -> bool {
    if has_method {
        return false;
    }
    let is_unshadowed = |name: &str| !shadowed.contains(name) && !ctx.all_locals.contains(name);
    match callee {
        LuaAstExpr::Ident(id) => {
            is_unshadowed(id.as_str())
                && matches!(
                    id.as_str(),
                    "type" | "tostring" | "tonumber" | "rawequal" | "rawlen" | "print"
                )
        }
        LuaAstExpr::Field(obj, f) => match &**obj {
            LuaAstExpr::Ident(o) if is_unshadowed(o.as_str()) => match o.as_str() {
                "table" => f == "concat",
                "string" | "math" | "bit32" | "utf8" => f != "gsub",
                "luafl" | "boajit" | "cit" => !matches!(
                    f.as_str(),
                    "ir_set"
                        | "meta_get"
                        | "meta_set"
                        | "meta_inc"
                        | "tc_get"
                        | "tc_set"
                        | "tc_inc"
                        | "bw_write"
                        | "bw_bytes"
                        | "bw_align"
                        | "bw_finish"
                ),
                _ => false,
            },
            _ => false,
        },
        _ => false,
    }
}

fn record_readonly_call_arg_mutations<'a>(
    expr: &'a LuaAstExpr,
    ctx: &PreambleMutationCtx<'_>,
    shadowed: &HashSet<&'a str>,
    aliases: &AliasMap<'a>,
    out: &mut HashSet<String>,
) {
    match expr {
        LuaAstExpr::Unary { op: LuaTok::LParen, expr: inner } => {
            record_readonly_call_arg_mutations(inner, ctx, shadowed, aliases, out);
        }
        LuaAstExpr::TableLit(items) => {
            for e in items {
                record_readonly_call_arg_mutations(e, ctx, shadowed, aliases, out);
            }
        }
        LuaAstExpr::TableMap(pairs) => {
            for (k_opt, v) in pairs {
                if let Some(k) = k_opt {
                    record_readonly_call_arg_mutations(k, ctx, shadowed, aliases, out);
                }
                record_readonly_call_arg_mutations(v, ctx, shadowed, aliases, out);
            }
        }
        _ => record_expr_mutations(expr, ctx, shadowed, aliases, out),
    }
}

pub(super) fn record_expr_mutations<'a>(
    expr: &'a LuaAstExpr,
    ctx: &PreambleMutationCtx<'_>,
    shadowed: &HashSet<&'a str>,
    aliases: &AliasMap<'a>,
    out: &mut HashSet<String>,
) {
    match expr {
        LuaAstExpr::Call { callee, method, args } => {
            if method.is_some() {
                record_table_escape(callee, ctx, shadowed, aliases, out);
            }
            for (idx, a) in args.iter().enumerate() {
                if call_arg_may_be_mutated(callee, method.is_some(), idx, a, ctx, shadowed, aliases)
                {
                    record_table_escape(a, ctx, shadowed, aliases, out);
                    record_expr_mutations(a, ctx, shadowed, aliases, out);
                } else {
                    record_readonly_call_arg_mutations(a, ctx, shadowed, aliases, out);
                }
            }
            record_expr_mutations(callee, ctx, shadowed, aliases, out);
        }
        LuaAstExpr::FuncLit { params, body, .. } => {
            let mut fn_sh = shadowed.clone();
            let mut fn_aliases = aliases.clone();
            for p in params {
                fn_sh.insert(p.as_str());
                fn_aliases.remove(p.as_str());
            }
            record_stmt_mutations_with_aliases(body, ctx, &fn_sh, &fn_aliases, out);
        }
        LuaAstExpr::TableLit(items) => {
            for e in items {
                record_table_escape(e, ctx, shadowed, aliases, out);
                record_expr_mutations(e, ctx, shadowed, aliases, out);
            }
        }
        LuaAstExpr::TableMap(pairs) => {
            for (k_opt, v) in pairs {
                if let Some(k) = k_opt {
                    record_table_escape(k, ctx, shadowed, aliases, out);
                    record_expr_mutations(k, ctx, shadowed, aliases, out);
                }
                record_table_escape(v, ctx, shadowed, aliases, out);
                record_expr_mutations(v, ctx, shadowed, aliases, out);
            }
        }
        LuaAstExpr::Index(a, b) | LuaAstExpr::Binary { lhs: a, rhs: b, .. } => {
            record_expr_mutations(a, ctx, shadowed, aliases, out);
            record_expr_mutations(b, ctx, shadowed, aliases, out);
        }
        LuaAstExpr::Field(a, _) | LuaAstExpr::Unary { expr: a, .. } => {
            record_expr_mutations(a, ctx, shadowed, aliases, out);
        }
        _ => {}
    }
}
