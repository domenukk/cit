//! Deterministic, side-effect-free read-only preamble verification for [`super`].
//!
//! Determines when a module-level preamble (`pre_stmts` with zero runtime-mutated upvalues)
//! can be executed once inside `GeneralStmt::IfPreambleNotHydrated` and reused across subsequent
//! invocations via `GeneralHostArena::seeded_upvalues` and `const_tables_count`.

use std::collections::HashSet;

use super::super::super::lua_parser::{LuaAstExpr, LuaAstStmt};
use super::iife::{extract_iife_module_info, IifeModuleInfo};
use super::mutation_scan::expr_root_ident;
use super::strip_local_attr;

struct DetPreambleCtx<'a> {
    buf_name: &'a str,
    max_size_name: &'a str,
}

/// Return `true` if `pre_stmts` consists strictly of deterministic, side-effect-free module/table/LUT
/// initializations and `FuncDecl`s (no `<close>` attributes, no `buf`/`max_size` reads, no global
/// writes, and no PRNG/donor/state/host calls).
#[must_use]
pub fn is_cacheable_readonly_preamble(
    pre_stmts: &[LuaAstStmt],
    buf_name: &str,
    max_size_name: &str,
) -> bool {
    if pre_stmts.is_empty() {
        return false;
    }
    let ctx = DetPreambleCtx { buf_name, max_size_name };
    let mut det_locals: HashSet<&str> = HashSet::new();
    check_det_stmt_block(pre_stmts, &ctx, &mut det_locals, true)
}

fn check_det_stmt_block<'a>(
    stmts: &'a [LuaAstStmt],
    ctx: &DetPreambleCtx<'_>,
    det_locals: &mut HashSet<&'a str>,
    is_top: bool,
) -> bool {
    for stmt in stmts {
        match stmt {
            LuaAstStmt::Line(_) => {}
            LuaAstStmt::FuncDecl { name, .. } => {
                if let Some((root, field)) = name.split_once('.').or_else(|| name.split_once(':')) {
                    if field.contains('.') || field.contains(':') || !det_locals.contains(root) {
                        return false;
                    }
                } else {
                    det_locals.insert(name.as_str());
                }
            }
            LuaAstStmt::Local { names, inits } => {
                if names.iter().any(|n| n.ends_with("\0close")) {
                    return false;
                }
                if !inits.iter().all(|e| is_det_expr(e, ctx, det_locals)) {
                    return false;
                }
                for raw_n in names {
                    let clean = strip_local_attr(raw_n);
                    if clean == ctx.buf_name || clean == ctx.max_size_name {
                        return false;
                    }
                    det_locals.insert(clean);
                }
            }
            LuaAstStmt::Assign { targets, values } => {
                if targets.is_empty() || !values.iter().all(|v| is_det_expr(v, ctx, det_locals)) {
                    return false;
                }
                for target in targets {
                    if !is_det_assign_target(target, ctx, det_locals) {
                        return false;
                    }
                }
            }
            LuaAstStmt::DoBlock(inner) => {
                let mut scoped = det_locals.clone();
                if !check_det_stmt_block(inner, ctx, &mut scoped, false) {
                    return false;
                }
            }
            LuaAstStmt::If { cond, then_body, else_body } => {
                if !is_det_expr(cond, ctx, det_locals) {
                    return false;
                }
                let mut then_scope = det_locals.clone();
                let mut else_scope = det_locals.clone();
                if !check_det_stmt_block(then_body, ctx, &mut then_scope, false)
                    || !check_det_stmt_block(else_body, ctx, &mut else_scope, false)
                {
                    return false;
                }
            }
            LuaAstStmt::ForRange { var, start, end, step, body } => {
                if var == ctx.buf_name
                    || var == ctx.max_size_name
                    || !is_det_expr(start, ctx, det_locals)
                    || !is_det_expr(end, ctx, det_locals)
                    || step.as_ref().is_some_and(|st| !is_det_expr(st, ctx, det_locals))
                {
                    return false;
                }
                let mut loop_scope = det_locals.clone();
                loop_scope.insert(var.as_str());
                if !check_det_stmt_block(body, ctx, &mut loop_scope, false) {
                    return false;
                }
            }
            LuaAstStmt::CallStmt(call_e) => {
                if !is_det_local_table_init_call(call_e, ctx, det_locals) {
                    return false;
                }
            }
            LuaAstStmt::Break if !is_top => {}
            _ => return false,
        }
    }
    true
}

fn is_det_assign_target(
    target: &LuaAstExpr,
    ctx: &DetPreambleCtx<'_>,
    det_locals: &HashSet<&str>,
) -> bool {
    let Some(root) = expr_root_ident(target) else {
        return false;
    };
    if !det_locals.contains(root) || root == ctx.buf_name || root == ctx.max_size_name {
        return false;
    }
    match target {
        LuaAstExpr::Ident(_) => true,
        LuaAstExpr::Field(base, _) => is_det_assign_target(base, ctx, det_locals),
        LuaAstExpr::Index(base, key) => {
            is_det_assign_target(base, ctx, det_locals) && is_det_expr(key, ctx, det_locals)
        }
        _ => false,
    }
}

fn is_det_local_table_init_call(
    expr: &LuaAstExpr,
    ctx: &DetPreambleCtx<'_>,
    det_locals: &HashSet<&str>,
) -> bool {
    let LuaAstExpr::Call { callee, method: None, args } = expr else {
        return false;
    };
    let Some(first) = args.first() else {
        return false;
    };
    let Some(root) = expr_root_ident(first) else {
        return false;
    };
    if !det_locals.contains(root) || !args.iter().all(|a| is_det_expr(a, ctx, det_locals)) {
        return false;
    }
    match &**callee {
        LuaAstExpr::Ident(id) if !det_locals.contains(id.as_str()) => id == "rawset",
        LuaAstExpr::Field(obj, f) => matches!(
            &**obj,
            LuaAstExpr::Ident(ns)
                if !det_locals.contains(ns.as_str())
                    && ns == "table"
                    && (f == "insert" || (f == "sort" && args.len() == 1))
        ),
        _ => false,
    }
}

fn is_det_expr(expr: &LuaAstExpr, ctx: &DetPreambleCtx<'_>, det_locals: &HashSet<&str>) -> bool {
    match expr {
        LuaAstExpr::Nil
        | LuaAstExpr::Bool(_)
        | LuaAstExpr::Int(_)
        | LuaAstExpr::Float(_)
        | LuaAstExpr::Str(_)
        | LuaAstExpr::FuncLit { .. } => true,
        LuaAstExpr::Ident(id) => {
            id != ctx.buf_name
                && id != ctx.max_size_name
                && (det_locals.contains(id.as_str()) || is_pure_readonly_global(id))
        }
        LuaAstExpr::Unary { expr: inner, .. } => is_det_expr(inner, ctx, det_locals),
        LuaAstExpr::Binary { lhs, rhs, .. } => {
            is_det_expr(lhs, ctx, det_locals) && is_det_expr(rhs, ctx, det_locals)
        }
        LuaAstExpr::Field(base, _) => is_det_expr(base, ctx, det_locals),
        LuaAstExpr::Index(base, key) => {
            is_det_expr(base, ctx, det_locals) && is_det_expr(key, ctx, det_locals)
        }
        LuaAstExpr::TableLit(items) => items.iter().all(|e| is_det_expr(e, ctx, det_locals)),
        LuaAstExpr::TableMap(pairs) => pairs.iter().all(|(k_opt, v)| {
            k_opt.as_ref().is_none_or(|k| is_det_expr(k, ctx, det_locals))
                && is_det_expr(v, ctx, det_locals)
        }),
        LuaAstExpr::Call { callee, method: None, args } => {
            if args.is_empty()
                && matches!(extract_iife_module_info(expr), Some(IifeModuleInfo::ReadOnly { .. }))
            {
                if let LuaAstExpr::FuncLit { params, is_vararg: false, body } = &**callee {
                    if params.is_empty() {
                        if let Some(LuaAstStmt::Return(Some(LuaAstExpr::Ident(ret_mod)))) =
                            body.last()
                        {
                            let mut iife_scope = det_locals.clone();
                            iife_scope.insert(ret_mod.as_str());
                            return check_det_stmt_block(
                                &body[..body.len().saturating_sub(1)],
                                ctx,
                                &mut iife_scope,
                                false,
                            );
                        }
                    }
                }
            }
            is_pure_det_stdlib_call(callee, args, det_locals)
                && args.iter().all(|a| is_det_expr(a, ctx, det_locals))
        }
        _ => false,
    }
}

fn is_pure_readonly_global(name: &str) -> bool {
    matches!(
        name,
        "string"
            | "math"
            | "table"
            | "utf8"
            | "bit32"
            | "cit"
            | "boajit"
            | "luafl"
            | "_VERSION"
            | "assert"
            | "error"
            | "getmetatable"
            | "ipairs"
            | "next"
            | "pairs"
            | "pcall"
            | "rawequal"
            | "rawget"
            | "rawlen"
            | "rawset"
            | "select"
            | "setmetatable"
            | "tonumber"
            | "tostring"
            | "type"
            | "unpack"
            | "xpcall"
    )
}

fn is_pure_det_stdlib_call(
    callee: &LuaAstExpr,
    args: &[LuaAstExpr],
    det_locals: &HashSet<&str>,
) -> bool {
    match callee {
        LuaAstExpr::Ident(id) if !det_locals.contains(id.as_str()) => matches!(
            id.as_str(),
            "tonumber" | "tostring" | "type" | "select" | "rawget" | "rawlen" | "rawequal"
        ),
        LuaAstExpr::Field(obj, f) => match &**obj {
            LuaAstExpr::Ident(ns) if !det_locals.contains(ns.as_str()) => match ns.as_str() {
                "string" => match f.as_str() {
                    // Only permit `string.gsub` with a statically scalar string/number replacement
                    // so callback functions and table lookups cannot run non-deterministic logic.
                    "gsub" => {
                        (3..=4).contains(&args.len())
                            && matches!(
                                args[2],
                                LuaAstExpr::Str(_) | LuaAstExpr::Int(_) | LuaAstExpr::Float(_)
                            )
                    }
                    "byte" | "char" | "find" | "format" | "len" | "lower" | "match" | "pack"
                    | "packsize" | "rep" | "reverse" | "sub" | "unpack" | "upper" => true,
                    _ => false,
                },
                "math" => !matches!(f.as_str(), "random" | "randomseed"),
                "bit32" => true,
                "utf8" => matches!(f.as_str(), "char" | "codepoint" | "len" | "offset"),
                "table" => matches!(f.as_str(), "concat" | "pack" | "unpack"),
                "cit" | "boajit" | "luafl" => matches!(
                    f.as_str(),
                    "crc32"
                        | "adler32"
                        | "u16_be"
                        | "u16_le"
                        | "u24_be"
                        | "u24_le"
                        | "u32_be"
                        | "u32_le"
                        | "u64_be"
                        | "u64_le"
                        | "pack_u16_be"
                        | "pack_u16_le"
                        | "pack_u24_be"
                        | "pack_u24_le"
                        | "pack_u32_be"
                        | "pack_u32_le"
                        | "pack_u64_be"
                        | "pack_u64_le"
                        | "pack_leb128"
                ),
                _ => false,
            },
            _ => false,
        },
        _ => false,
    }
}
