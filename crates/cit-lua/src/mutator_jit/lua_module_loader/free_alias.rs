//! Scope-aware check determining whether a `require()` module `<alias>` is referenced as a
//! first-class table value (as opposed to rewritten `alias.member` accesses or shadowed locals).

use std::collections::HashSet;

use crate::jit::compile_stack::with_compile_stack;
use crate::mutator_jit::lua_parser::{parse_lua_chunk_stmts, LuaAstExpr, LuaAstStmt};

const MAX_FREE_ALIAS_DEPTH: usize = 512;

#[inline]
fn base_ident(raw: &str) -> &str {
    raw.split('\0').next().unwrap_or(raw)
}

fn is_shadowed(scopes: &[HashSet<String>], target: &str) -> bool {
    scopes.iter().any(|s| s.contains(target))
}

fn scoped_block_refs_ident(
    body: &[LuaAstStmt],
    bound_names: impl IntoIterator<Item = String>,
    target: &str,
    scopes: &mut Vec<HashSet<String>>,
    depth: usize,
) -> bool {
    if depth >= MAX_FREE_ALIAS_DEPTH {
        return true;
    }
    let frame: HashSet<String> = bound_names.into_iter().collect();
    scopes.push(frame);
    let hit = stmts_ref_free_ident(body, target, scopes, depth + 1);
    scopes.pop();
    hit
}

fn expr_refs_free_ident(
    expr: &LuaAstExpr,
    target: &str,
    scopes: &mut Vec<HashSet<String>>,
    depth: usize,
) -> bool {
    if depth >= MAX_FREE_ALIAS_DEPTH {
        return true;
    }
    let next = depth + 1;
    match expr {
        LuaAstExpr::Ident(name) => name == target && !is_shadowed(scopes, target),
        LuaAstExpr::Unary { expr: inner, .. } | LuaAstExpr::Field(inner, _) => {
            expr_refs_free_ident(inner, target, scopes, next)
        }
        LuaAstExpr::Binary { lhs, rhs, .. } | LuaAstExpr::Index(lhs, rhs) => {
            expr_refs_free_ident(lhs, target, scopes, next)
                || expr_refs_free_ident(rhs, target, scopes, next)
        }
        LuaAstExpr::TableLit(items) => {
            items.iter().any(|e| expr_refs_free_ident(e, target, scopes, next))
        }
        LuaAstExpr::TableMap(entries) => entries.iter().any(|(k_opt, v)| {
            let k_hit = match k_opt {
                Some(LuaAstExpr::Str(_)) | None => false,
                Some(ke) => expr_refs_free_ident(ke, target, scopes, next),
            };
            k_hit || expr_refs_free_ident(v, target, scopes, next)
        }),
        LuaAstExpr::Call { callee, args, .. } => {
            expr_refs_free_ident(callee, target, scopes, next)
                || args.iter().any(|a| expr_refs_free_ident(a, target, scopes, next))
        }
        LuaAstExpr::FuncLit { params, body, .. } => scoped_block_refs_ident(
            body,
            params.iter().map(|p| base_ident(p).to_string()),
            target,
            scopes,
            next,
        ),
        _ => false,
    }
}

fn control_stmt_refs_free_ident(
    stmt: &LuaAstStmt,
    target: &str,
    scopes: &mut Vec<HashSet<String>>,
    depth: usize,
) -> bool {
    if depth >= MAX_FREE_ALIAS_DEPTH {
        return true;
    }
    let next = depth + 1;
    match stmt {
        LuaAstStmt::If { cond, then_body, else_body } => {
            expr_refs_free_ident(cond, target, scopes, next)
                || scoped_block_refs_ident(then_body, std::iter::empty(), target, scopes, next)
                || (!else_body.is_empty()
                    && scoped_block_refs_ident(else_body, std::iter::empty(), target, scopes, next))
        }
        LuaAstStmt::While { cond, body } => {
            expr_refs_free_ident(cond, target, scopes, next)
                || scoped_block_refs_ident(body, std::iter::empty(), target, scopes, next)
        }
        LuaAstStmt::RepeatUntil { body, cond } => {
            scopes.push(HashSet::new());
            let hit = stmts_ref_free_ident(body, target, scopes, next)
                || expr_refs_free_ident(cond, target, scopes, next);
            scopes.pop();
            hit
        }
        LuaAstStmt::ForRange { var, start, end, step, body } => {
            expr_refs_free_ident(start, target, scopes, next)
                || expr_refs_free_ident(end, target, scopes, next)
                || step.as_ref().is_some_and(|s| expr_refs_free_ident(s, target, scopes, next))
                || scoped_block_refs_ident(
                    body,
                    std::iter::once(base_ident(var).to_string()),
                    target,
                    scopes,
                    next,
                )
        }
        LuaAstStmt::ForIn { vars, iter, body } => {
            expr_refs_free_ident(iter, target, scopes, next)
                || scoped_block_refs_ident(
                    body,
                    vars.iter().map(|v| base_ident(v).to_string()),
                    target,
                    scopes,
                    next,
                )
        }
        LuaAstStmt::DoBlock(body) => {
            scoped_block_refs_ident(body, std::iter::empty(), target, scopes, next)
        }
        _ => false,
    }
}

fn stmts_ref_free_ident(
    stmts: &[LuaAstStmt],
    target: &str,
    scopes: &mut Vec<HashSet<String>>,
    depth: usize,
) -> bool {
    if depth >= MAX_FREE_ALIAS_DEPTH {
        return true;
    }
    let next = depth + 1;
    for stmt in stmts {
        match stmt {
            LuaAstStmt::Local { names, inits } => {
                if inits.iter().any(|e| expr_refs_free_ident(e, target, scopes, next)) {
                    return true;
                }
                if let Some(cur) = scopes.last_mut() {
                    for n in names {
                        cur.insert(base_ident(n).to_string());
                    }
                }
            }
            LuaAstStmt::FuncDecl { name, params, body } => {
                if let Some(cur) = scopes.last_mut() {
                    cur.insert(base_ident(name).to_string());
                }
                if scoped_block_refs_ident(
                    body,
                    params.iter().map(|p| base_ident(p).to_string()),
                    target,
                    scopes,
                    next,
                ) {
                    return true;
                }
            }
            LuaAstStmt::Assign { targets, values } => {
                if targets.iter().any(|t| expr_refs_free_ident(t, target, scopes, next))
                    || values.iter().any(|v| expr_refs_free_ident(v, target, scopes, next))
                {
                    return true;
                }
            }
            LuaAstStmt::CallStmt(e) | LuaAstStmt::Return(Some(e)) => {
                if expr_refs_free_ident(e, target, scopes, next) {
                    return true;
                }
            }
            LuaAstStmt::ReturnMulti(exprs) => {
                if exprs.iter().any(|e| expr_refs_free_ident(e, target, scopes, next)) {
                    return true;
                }
            }
            LuaAstStmt::If { .. }
            | LuaAstStmt::While { .. }
            | LuaAstStmt::RepeatUntil { .. }
            | LuaAstStmt::ForRange { .. }
            | LuaAstStmt::ForIn { .. }
            | LuaAstStmt::DoBlock(_) => {
                if control_stmt_refs_free_ident(stmt, target, scopes, next) {
                    return true;
                }
            }
            LuaAstStmt::Return(None)
            | LuaAstStmt::Break
            | LuaAstStmt::Goto(_)
            | LuaAstStmt::Label(_)
            | LuaAstStmt::Line(_) => {}
        }
    }
    false
}

/// Return `true` if `src` references `alias` as a free top-level value (ignoring shadowed locals,
/// function parameters, loop variables, and string record keys).
pub(super) fn source_references_free_module_alias(src: &str, alias: &str) -> Option<bool> {
    with_compile_stack(|| {
        let stmts = parse_lua_chunk_stmts(src).ok()?;
        let mut scopes = vec![HashSet::new()];
        Some(stmts_ref_free_ident(&stmts, alias, &mut scopes, 0))
    })
}

/// Check multiple independent Lua chunk sources for any free top-level value reference to `alias`.
pub(super) fn chunks_reference_free_module_alias<'a>(
    chunks: impl IntoIterator<Item = &'a str>,
    alias: &str,
    replace_dots: bool,
) -> Option<bool> {
    let prefix = format!("{alias}__");
    for raw in chunks {
        let cow = if replace_dots {
            std::borrow::Cow::Owned(super::require_expander::replace_module_field_access(
                raw, alias, &prefix,
            ))
        } else {
            std::borrow::Cow::Borrowed(raw)
        };
        if source_references_free_module_alias(&cow, alias)? {
            return Some(true);
        }
    }
    Some(false)
}
