//! IIFE module constant-field and flat-table classification for [`super`].

use std::collections::{HashMap, HashSet};

use super::super::super::lua_parser::{LuaAstExpr, LuaAstStmt};
use super::const_shape::ConstShape;
use super::{
    compute_mutating_fn_params, scan_preamble_nested_functions, strip_local_attr,
    PreambleMutationCtx,
};

pub(super) fn is_immutable_scalar_or_fn_expr(expr: &LuaAstExpr) -> bool {
    match expr {
        LuaAstExpr::Nil
        | LuaAstExpr::Bool(_)
        | LuaAstExpr::Int(_)
        | LuaAstExpr::Float(_)
        | LuaAstExpr::Str(_)
        | LuaAstExpr::FuncLit { .. } => true,
        LuaAstExpr::Unary { expr: inner, .. } => is_immutable_scalar_or_fn_expr(inner),
        LuaAstExpr::Binary { lhs, rhs, .. } => {
            is_immutable_scalar_or_fn_expr(lhs) && is_immutable_scalar_or_fn_expr(rhs)
        }
        _ => false,
    }
}

pub(super) fn is_flat_scalar_table_expr(expr: &LuaAstExpr) -> bool {
    match expr {
        LuaAstExpr::TableLit(items) => items.iter().all(is_immutable_scalar_or_fn_expr),
        LuaAstExpr::TableMap(pairs) => pairs.iter().all(|(k_opt, v)| {
            k_opt.as_ref().is_none_or(is_immutable_scalar_or_fn_expr)
                && is_immutable_scalar_or_fn_expr(v)
        }),
        _ => false,
    }
}

pub(super) enum IifeModuleInfo<'a> {
    ReadOnly {
        scalar_fields: HashSet<&'a str>,
        any_mut_params: HashMap<String, HashSet<usize>>,
        flat_mut_params: HashMap<String, HashSet<usize>>,
    },
    SelfMutating,
}

pub(super) fn extract_iife_module_info(expr: &LuaAstExpr) -> Option<IifeModuleInfo<'_>> {
    let LuaAstExpr::Call { callee, method: None, args } = expr else {
        return None;
    };
    if !args.is_empty() {
        return None;
    }
    let LuaAstExpr::FuncLit { params, is_vararg: false, body } = &**callee else {
        return None;
    };
    if !params.is_empty() {
        return None;
    }
    let ret_mod = match body.last()? {
        LuaAstStmt::Return(Some(LuaAstExpr::Ident(m))) => m.as_str(),
        _ => return None,
    };
    let mut scalar_fields = HashSet::new();
    let mut non_scalar_fields = HashSet::new();
    let mut top_level_tainted = false;
    for s in body.iter().take(body.len().saturating_sub(1)) {
        match s {
            LuaAstStmt::Local { names, inits } => {
                let is_mod_decl =
                    names.len() == 1 && strip_local_attr(&names[0]) == ret_mod && inits.len() <= 1;
                if is_mod_decl {
                    if let Some(init_e) = inits.first() {
                        if !is_flat_scalar_table_expr(init_e) {
                            top_level_tainted = true;
                        }
                    }
                } else if inits.iter().any(|e| expr_mentions_ident(e, ret_mod)) {
                    top_level_tainted = true;
                }
            }
            LuaAstStmt::Assign { targets, values } => {
                for (idx, t) in targets.iter().enumerate() {
                    if let LuaAstExpr::Field(base, f) = t {
                        if matches!(&**base, LuaAstExpr::Ident(id) if id == ret_mod) {
                            if values.get(idx).is_some_and(is_immutable_scalar_or_fn_expr)
                                && !non_scalar_fields.contains(f.as_str())
                            {
                                scalar_fields.insert(f.as_str());
                            } else {
                                scalar_fields.remove(f.as_str());
                                non_scalar_fields.insert(f.as_str());
                            }
                            continue;
                        }
                    }
                    if expr_mentions_ident(t, ret_mod) {
                        top_level_tainted = true;
                    }
                }
                for v in values {
                    if !matches!(v, LuaAstExpr::FuncLit { .. }) && expr_mentions_ident(v, ret_mod) {
                        top_level_tainted = true;
                    }
                }
            }
            LuaAstStmt::FuncDecl { name, .. } => {
                if let Some(f) = name.strip_prefix(ret_mod).and_then(|r| r.strip_prefix('.')) {
                    if !f.contains('.') && !non_scalar_fields.contains(f) {
                        scalar_fields.insert(f);
                    } else {
                        top_level_tainted = true;
                    }
                }
            }
            LuaAstStmt::CallStmt(call_e) if expr_mentions_ident(call_e, ret_mod) => {
                top_level_tainted = true;
            }
            _ => {}
        }
    }
    let Some(ExportedIifeMutParams { any_mut: any_mut_params, flat_mut: flat_mut_params }) =
        iife_closures_check_and_export_params(body, ret_mod, &scalar_fields)
    else {
        return Some(IifeModuleInfo::SelfMutating);
    };
    if top_level_tainted {
        None
    } else {
        Some(IifeModuleInfo::ReadOnly { scalar_fields, any_mut_params, flat_mut_params })
    }
}

struct ExportedIifeMutParams {
    any_mut: HashMap<String, HashSet<usize>>,
    flat_mut: HashMap<String, HashSet<usize>>,
}

fn iife_closures_check_and_export_params(
    iife_body: &[LuaAstStmt],
    ret_mod: &str,
    scalar_fields: &HashSet<&str>,
) -> Option<ExportedIifeMutParams> {
    let mut mod_set = HashSet::new();
    mod_set.insert(ret_mod);
    let mut fields = HashMap::with_capacity(scalar_fields.len());
    for &sf in scalar_fields {
        fields.insert(sf.to_string(), ConstShape::Scalar);
    }
    let mut local_shapes = HashMap::new();
    local_shapes.insert(
        ret_mod,
        ConstShape::Table {
            fields,
            elem: Box::new(ConstShape::DynamicTable),
            has_dynamic_key: true,
        },
    );
    let (fn_any_mut, fn_flat_mut) = compute_mutating_fn_params(iife_body, &[]);
    let ctx = PreambleMutationCtx {
        all_locals: &mod_set,
        table_locals: &mod_set,
        local_shapes: &local_shapes,
        fn_any_mut_params: &fn_any_mut,
        fn_flat_mut_params: &fn_flat_mut,
        has_getmetatable: true,
    };
    let mut hits = HashSet::new();
    scan_preamble_nested_functions(iife_body, &ctx, &HashSet::new(), &mut hits);
    if hits.contains(ret_mod) {
        return None;
    }
    let prefix = format!("{ret_mod}.");
    let export_any = fn_any_mut
        .into_iter()
        .filter_map(|(k, v)| k.strip_prefix(&prefix).map(|f| (f.to_string(), v)))
        .collect();
    let export_flat = fn_flat_mut
        .into_iter()
        .filter_map(|(k, v)| k.strip_prefix(&prefix).map(|f| (f.to_string(), v)))
        .collect();
    Some(ExportedIifeMutParams { any_mut: export_any, flat_mut: export_flat })
}

fn expr_mentions_ident(expr: &LuaAstExpr, target: &str) -> bool {
    match expr {
        LuaAstExpr::Ident(id) => id == target,
        LuaAstExpr::FuncLit { params, body, .. } => {
            !params.iter().any(|p| p == target)
                && body.iter().any(|s| stmt_mentions_ident(s, target))
        }
        LuaAstExpr::TableLit(items) => items.iter().any(|e| expr_mentions_ident(e, target)),
        LuaAstExpr::TableMap(pairs) => pairs.iter().any(|(k_opt, v)| {
            k_opt.as_ref().is_some_and(|k| expr_mentions_ident(k, target))
                || expr_mentions_ident(v, target)
        }),
        LuaAstExpr::Call { callee, args, .. } => {
            expr_mentions_ident(callee, target)
                || args.iter().any(|a| expr_mentions_ident(a, target))
        }
        LuaAstExpr::Index(a, b) | LuaAstExpr::Binary { lhs: a, rhs: b, .. } => {
            expr_mentions_ident(a, target) || expr_mentions_ident(b, target)
        }
        LuaAstExpr::Field(a, _) | LuaAstExpr::Unary { expr: a, .. } => {
            expr_mentions_ident(a, target)
        }
        _ => false,
    }
}

pub(super) fn stmt_mentions_ident(stmt: &LuaAstStmt, target: &str) -> bool {
    match stmt {
        LuaAstStmt::Local { inits, .. } => inits.iter().any(|e| expr_mentions_ident(e, target)),
        LuaAstStmt::Assign { targets, values } => {
            targets.iter().any(|e| expr_mentions_ident(e, target))
                || values.iter().any(|e| expr_mentions_ident(e, target))
        }
        LuaAstStmt::If { cond, then_body, else_body } => {
            expr_mentions_ident(cond, target)
                || then_body.iter().any(|s| stmt_mentions_ident(s, target))
                || else_body.iter().any(|s| stmt_mentions_ident(s, target))
        }
        LuaAstStmt::While { cond, body } | LuaAstStmt::RepeatUntil { body, cond } => {
            expr_mentions_ident(cond, target) || body.iter().any(|s| stmt_mentions_ident(s, target))
        }
        LuaAstStmt::ForRange { start, end, step, body, .. } => {
            expr_mentions_ident(start, target)
                || expr_mentions_ident(end, target)
                || step.as_ref().is_some_and(|e| expr_mentions_ident(e, target))
                || body.iter().any(|s| stmt_mentions_ident(s, target))
        }
        LuaAstStmt::ForIn { iter, body, .. } => {
            expr_mentions_ident(iter, target) || body.iter().any(|s| stmt_mentions_ident(s, target))
        }
        LuaAstStmt::DoBlock(body) | LuaAstStmt::FuncDecl { body, .. } => {
            body.iter().any(|s| stmt_mentions_ident(s, target))
        }
        LuaAstStmt::Return(Some(e)) | LuaAstStmt::CallStmt(e) => expr_mentions_ident(e, target),
        LuaAstStmt::ReturnMulti(es) => es.iter().any(|e| expr_mentions_ident(e, target)),
        _ => false,
    }
}
