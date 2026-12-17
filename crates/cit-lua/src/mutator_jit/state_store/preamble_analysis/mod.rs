//! Static interprocedural preamble mutability analysis separating persistent mutable module locals
//! from immutable read-only constants, closures, and `require(...)` module tables.

mod const_shape;
mod iife;
mod mutation_scan;
mod readonly_check;

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use const_shape::{eval_projection, infer_expr_const_shape, union_shapes, AliasMap, ConstShape};
use iife::{extract_iife_module_info, stmt_mentions_ident, IifeModuleInfo};
use mutation_scan::{
    expr_root_ident, is_readonly_builtin_callee, record_expr_mutations, record_stmt_mutations,
};
pub use readonly_check::is_cacheable_readonly_preamble;

use super::super::lua_parser::{LuaAstExpr, LuaAstStmt};

/// Maximum monotone fixpoint iterations for interprocedural parameter mutation propagation.
const MAX_PARAM_FIXPOINT_PASSES: usize = 32;

/// Return sorted module-level `local` variable names declared before `return function(...)`
/// that may be reassigned, escaped, or table-mutated inside a function body.
#[must_use]
pub fn script_mutated_preamble_locals(script_source: &str) -> Vec<String> {
    let Ok((_params, pre_stmts, body)) =
        super::super::lua_parser::parse_lua_mutator_chunk_parts(script_source)
    else {
        return Vec::new();
    };
    let mut names: Vec<String> =
        collect_mutated_preamble_locals(&pre_stmts, &body).into_iter().collect();
    names.sort();
    names
}

/// Return `true` if `script_source` declares any module-level `local` variable before
/// `return function(...)` that is reassigned or table-mutated inside a function body.
#[must_use]
pub fn script_has_mutable_preamble_state(script_source: &str) -> bool {
    !script_mutated_preamble_locals(script_source).is_empty()
}

#[inline]
pub(super) fn strip_local_attr(raw: &str) -> &str {
    raw.split('\0').next().unwrap_or(raw)
}

struct PreambleDecls<'a> {
    all_locals: HashSet<&'a str>,
    table_locals: HashSet<&'a str>,
    local_shapes: HashMap<&'a str, ConstShape>,
    self_mutating_iifes: HashSet<&'a str>,
    iife_any_mut_params: HashMap<String, HashSet<usize>>,
    iife_flat_mut_params: HashMap<String, HashSet<usize>>,
    containment_edges: Vec<(&'a str, &'a str)>,
}

fn collect_preamble_decls<'a>(pre_stmts: &'a [LuaAstStmt]) -> PreambleDecls<'a> {
    let mut d = PreambleDecls {
        all_locals: HashSet::new(),
        table_locals: HashSet::new(),
        local_shapes: HashMap::new(),
        self_mutating_iifes: HashSet::new(),
        iife_any_mut_params: HashMap::new(),
        iife_flat_mut_params: HashMap::new(),
        containment_edges: Vec::new(),
    };
    let mut redeclared = HashSet::new();
    let mut uninit_locals = HashSet::new();
    for s in pre_stmts {
        match s {
            LuaAstStmt::FuncDecl { name, .. } => {
                if let Some((root, field)) = name.split_once('.').or_else(|| name.split_once(':')) {
                    if !field.contains('.') && !field.contains(':') {
                        if let Some(ConstShape::Table { fields, .. }) = d.local_shapes.get_mut(root)
                        {
                            fields.insert(field.to_string(), ConstShape::Scalar);
                        }
                    } else if d.all_locals.contains(root) {
                        d.local_shapes.insert(root, ConstShape::DynamicTable);
                        d.table_locals.insert(root);
                    }
                } else {
                    d.all_locals.insert(name.as_str());
                    if !redeclared.contains(name.as_str()) {
                        d.local_shapes.insert(name.as_str(), ConstShape::Scalar);
                    }
                }
            }
            LuaAstStmt::Local { names, inits } => {
                apply_preamble_local_decl(
                    &mut d,
                    &mut redeclared,
                    &mut uninit_locals,
                    names,
                    inits,
                );
            }
            LuaAstStmt::Assign { targets, values } => {
                apply_preamble_assign(&mut d, &mut uninit_locals, targets, values);
            }
            other => widen_preamble_control_stmt(&mut d, other),
        }
    }
    d
}

fn apply_preamble_local_decl<'a>(
    d: &mut PreambleDecls<'a>,
    redeclared: &mut HashSet<&'a str>,
    uninit_locals: &mut HashSet<&'a str>,
    names: &'a [String],
    inits: &'a [LuaAstExpr],
) {
    let init_shapes: Vec<ConstShape> =
        inits.iter().map(|e| infer_expr_const_shape(e, &d.local_shapes, 0)).collect();
    for (idx, raw_n) in names.iter().enumerate() {
        let n = strip_local_attr(raw_n);
        let was_present = !d.all_locals.insert(n);
        if was_present {
            redeclared.insert(n);
            uninit_locals.remove(n);
        }
        let Some(init_e) = inits.get(idx) else {
            if !was_present {
                uninit_locals.insert(n);
                d.local_shapes.insert(n, ConstShape::Scalar);
            } else {
                d.local_shapes.insert(n, ConstShape::DynamicTable);
                d.table_locals.insert(n);
            }
            continue;
        };
        collect_expr_table_refs(init_e, &d.table_locals, n, &mut d.containment_edges);
        let shape = if let Some(iife_info) = extract_iife_module_info(init_e) {
            match iife_info {
                IifeModuleInfo::ReadOnly { scalar_fields, any_mut_params, flat_mut_params }
                    if !redeclared.contains(n) =>
                {
                    let mut fmap = HashMap::with_capacity(scalar_fields.len());
                    for sf in scalar_fields {
                        fmap.insert(sf.to_string(), ConstShape::Scalar);
                    }
                    for (fn_name, pset) in any_mut_params {
                        d.iife_any_mut_params.insert(format!("{n}.{fn_name}"), pset);
                    }
                    for (fn_name, pset) in flat_mut_params {
                        d.iife_flat_mut_params.insert(format!("{n}.{fn_name}"), pset);
                    }
                    ConstShape::Table {
                        fields: fmap,
                        elem: Box::new(ConstShape::DynamicTable),
                        has_dynamic_key: true,
                    }
                }
                IifeModuleInfo::SelfMutating => {
                    d.self_mutating_iifes.insert(n);
                    ConstShape::DynamicTable
                }
                IifeModuleInfo::ReadOnly { .. } => ConstShape::DynamicTable,
            }
        } else if redeclared.contains(n) {
            if init_shapes[idx].is_scalar()
                && d.local_shapes.get(n).is_some_and(ConstShape::is_scalar)
            {
                ConstShape::Scalar
            } else {
                ConstShape::DynamicTable
            }
        } else {
            init_shapes[idx].clone()
        };
        if !shape.is_scalar() {
            d.table_locals.insert(n);
        }
        d.local_shapes.insert(n, shape);
    }
}

fn apply_preamble_assign<'a>(
    d: &mut PreambleDecls<'a>,
    uninit_locals: &mut HashSet<&'a str>,
    targets: &'a [LuaAstExpr],
    values: &'a [LuaAstExpr],
) {
    let val_shapes: Vec<ConstShape> =
        values.iter().map(|v| infer_expr_const_shape(v, &d.local_shapes, 0)).collect();
    for (idx, t) in targets.iter().enumerate() {
        let v_shape = val_shapes.get(idx).cloned().unwrap_or(ConstShape::Scalar);
        if let Some(root) = expr_root_ident(t) {
            if let Some(v) = values.get(idx) {
                collect_expr_table_refs(v, &d.table_locals, root, &mut d.containment_edges);
            }
            if !d.all_locals.contains(root) {
                continue;
            }
            match t {
                LuaAstExpr::Ident(_) => {
                    let next = if uninit_locals.remove(root) {
                        v_shape
                    } else if let Some(prev) = d.local_shapes.get(root) {
                        union_shapes(prev, &v_shape)
                    } else {
                        v_shape
                    };
                    if !next.is_scalar() {
                        d.table_locals.insert(root);
                    }
                    d.local_shapes.insert(root, next);
                }
                LuaAstExpr::Field(base, f) if matches!(&**base, LuaAstExpr::Ident(id) if id == root) =>
                {
                    if let Some(ConstShape::Table { fields, elem, .. }) =
                        d.local_shapes.get_mut(root)
                    {
                        let merged = match fields.get(f.as_str()) {
                            Some(prev) => union_shapes(prev, &v_shape),
                            None => v_shape.clone(),
                        };
                        fields.insert(f.clone(), merged);
                        **elem = union_shapes(elem, &v_shape);
                    } else {
                        d.local_shapes.insert(root, ConstShape::DynamicTable);
                    }
                    d.table_locals.insert(root);
                }
                LuaAstExpr::Index(base, idx_e) if matches!(&**base, LuaAstExpr::Ident(id) if id == root) =>
                {
                    if let Some(ConstShape::Table { fields, elem, has_dynamic_key }) =
                        d.local_shapes.get_mut(root)
                    {
                        if let LuaAstExpr::Str(bytes) = &**idx_e {
                            if let Ok(s) = core::str::from_utf8(bytes) {
                                let merged = match fields.get(s) {
                                    Some(prev) => union_shapes(prev, &v_shape),
                                    None => v_shape.clone(),
                                };
                                fields.insert(s.to_string(), merged);
                            } else {
                                *has_dynamic_key = true;
                            }
                        } else {
                            *has_dynamic_key = true;
                        }
                        **elem = union_shapes(elem, &v_shape);
                    } else {
                        d.local_shapes.insert(root, ConstShape::DynamicTable);
                    }
                    d.table_locals.insert(root);
                }
                _ => {
                    d.local_shapes.insert(root, ConstShape::DynamicTable);
                    d.table_locals.insert(root);
                }
            }
        }
    }
}

fn widen_preamble_control_stmt<'a>(d: &mut PreambleDecls<'a>, stmt: &'a LuaAstStmt) {
    match stmt {
        LuaAstStmt::Assign { targets, values } => {
            let mut no_uninit = HashSet::new();
            apply_preamble_assign(d, &mut no_uninit, targets, values);
        }
        LuaAstStmt::If { then_body, else_body, .. } => {
            for s in then_body.iter().chain(else_body.iter()) {
                widen_preamble_control_stmt(d, s);
            }
        }
        LuaAstStmt::While { body, .. }
        | LuaAstStmt::RepeatUntil { body, .. }
        | LuaAstStmt::ForRange { body, .. }
        | LuaAstStmt::ForIn { body, .. }
        | LuaAstStmt::DoBlock(body) => {
            for s in body {
                widen_preamble_control_stmt(d, s);
            }
        }
        _ => {}
    }
}

fn collect_expr_table_refs<'a>(
    expr: &'a LuaAstExpr,
    table_locals: &HashSet<&'a str>,
    owner: &'a str,
    edges: &mut Vec<(&'a str, &'a str)>,
) {
    match expr {
        LuaAstExpr::Ident(id) if id != owner && table_locals.contains(id.as_str()) => {
            edges.push((owner, id.as_str()));
        }
        LuaAstExpr::Index(a, b) | LuaAstExpr::Binary { lhs: a, rhs: b, .. } => {
            collect_expr_table_refs(a, table_locals, owner, edges);
            collect_expr_table_refs(b, table_locals, owner, edges);
        }
        LuaAstExpr::Field(a, _) | LuaAstExpr::Unary { expr: a, .. } => {
            collect_expr_table_refs(a, table_locals, owner, edges);
        }
        LuaAstExpr::TableLit(items) => {
            for e in items {
                collect_expr_table_refs(e, table_locals, owner, edges);
            }
        }
        LuaAstExpr::TableMap(pairs) => {
            for (k_opt, v) in pairs {
                if let Some(k) = k_opt {
                    collect_expr_table_refs(k, table_locals, owner, edges);
                }
                collect_expr_table_refs(v, table_locals, owner, edges);
            }
        }
        LuaAstExpr::Call { args, .. } => {
            for a in args {
                collect_expr_table_refs(a, table_locals, owner, edges);
            }
        }
        _ => {}
    }
}

/// Return the subset of module-level `local` variable names declared in `pre_stmts` that may be
/// reassigned, escaped, or have an underlying table mutated inside `body` or any helper closure.
#[must_use]
pub fn collect_mutated_preamble_locals(
    pre_stmts: &[LuaAstStmt],
    body: &[LuaAstStmt],
) -> HashSet<String> {
    if pre_stmts.is_empty() {
        return HashSet::new();
    }
    let decls = collect_preamble_decls(pre_stmts);
    if decls.all_locals.is_empty() {
        return HashSet::new();
    }
    let has_getmetatable = pre_stmts.iter().any(|s| stmt_mentions_ident(s, "getmetatable"))
        || body.iter().any(|s| stmt_mentions_ident(s, "getmetatable"));
    let (mut fn_any_mut_params, mut fn_flat_mut_params) =
        compute_mutating_fn_params(pre_stmts, body);
    for (k, v) in decls.iife_any_mut_params {
        fn_any_mut_params.entry(k).or_insert(v);
    }
    for (k, v) in decls.iife_flat_mut_params {
        fn_flat_mut_params.entry(k).or_insert(v);
    }
    let ctx = PreambleMutationCtx {
        all_locals: &decls.all_locals,
        table_locals: &decls.table_locals,
        local_shapes: &decls.local_shapes,
        fn_any_mut_params: &fn_any_mut_params,
        fn_flat_mut_params: &fn_flat_mut_params,
        has_getmetatable,
    };
    let mut mutated: HashSet<String> =
        decls.self_mutating_iifes.iter().map(|&s| s.to_string()).collect();
    let empty_shadow = HashSet::new();
    scan_preamble_nested_functions(pre_stmts, &ctx, &empty_shadow, &mut mutated);
    record_stmt_mutations(body, &ctx, &empty_shadow, &mut mutated);
    propagate_containment_mutations(&decls.containment_edges, &mut mutated);
    mutated
}

fn propagate_containment_mutations(edges: &[(&str, &str)], mutated: &mut HashSet<String>) {
    if edges.is_empty() || mutated.is_empty() {
        return;
    }
    loop {
        let mut changed = false;
        for &(owner, target) in edges {
            if mutated.contains(owner) && !mutated.contains(target) {
                mutated.insert(target.to_string());
                changed = true;
            }
            if mutated.contains(target) && !mutated.contains(owner) {
                mutated.insert(owner.to_string());
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

/// Recursively scan every `FuncDecl` and `FuncLit` body anywhere inside `pre_stmts`.
fn scan_preamble_nested_functions(
    stmts: &[LuaAstStmt],
    ctx: &PreambleMutationCtx<'_>,
    outer_shadow: &HashSet<&str>,
    out: &mut HashSet<String>,
) {
    let mut inner_shadow = outer_shadow.clone();
    for s in stmts {
        match s {
            LuaAstStmt::FuncDecl { name, params, body } => {
                if !outer_shadow.is_empty() && !name.contains('.') && !name.contains(':') {
                    inner_shadow.insert(name.as_str());
                }
                let mut fn_sh = inner_shadow.clone();
                for p in params {
                    fn_sh.insert(p.as_str());
                }
                record_stmt_mutations(body, ctx, &fn_sh, out);
            }
            LuaAstStmt::Local { names, inits } => {
                for e in inits {
                    scan_preamble_expr_functions(e, ctx, &inner_shadow, out);
                }
                if !outer_shadow.is_empty() {
                    for raw_n in names {
                        inner_shadow.insert(strip_local_attr(raw_n));
                    }
                }
            }
            LuaAstStmt::Assign { targets, values } => {
                for t in targets {
                    scan_preamble_expr_functions(t, ctx, &inner_shadow, out);
                }
                for v in values {
                    scan_preamble_expr_functions(v, ctx, &inner_shadow, out);
                }
            }
            LuaAstStmt::If { cond, then_body, else_body } => {
                scan_preamble_expr_functions(cond, ctx, &inner_shadow, out);
                scan_preamble_nested_functions(then_body, ctx, &inner_shadow, out);
                scan_preamble_nested_functions(else_body, ctx, &inner_shadow, out);
            }
            LuaAstStmt::While { cond, body } => {
                scan_preamble_expr_functions(cond, ctx, &inner_shadow, out);
                scan_preamble_nested_functions(body, ctx, &inner_shadow, out);
            }
            LuaAstStmt::RepeatUntil { body, cond } => {
                let mut rep_sh = inner_shadow.clone();
                scan_preamble_nested_functions(body, ctx, &rep_sh, out);
                for bs in body {
                    if let LuaAstStmt::Local { names, .. } = bs {
                        for raw_n in names {
                            rep_sh.insert(strip_local_attr(raw_n));
                        }
                    }
                }
                scan_preamble_expr_functions(cond, ctx, &rep_sh, out);
            }
            LuaAstStmt::ForRange { var, start, end, step, body } => {
                scan_preamble_expr_functions(start, ctx, &inner_shadow, out);
                scan_preamble_expr_functions(end, ctx, &inner_shadow, out);
                if let Some(st) = step {
                    scan_preamble_expr_functions(st, ctx, &inner_shadow, out);
                }
                let mut loop_sh = inner_shadow.clone();
                loop_sh.insert(var.as_str());
                scan_preamble_nested_functions(body, ctx, &loop_sh, out);
            }
            LuaAstStmt::ForIn { vars, iter, body } => {
                scan_preamble_expr_functions(iter, ctx, &inner_shadow, out);
                let mut loop_sh = inner_shadow.clone();
                for v in vars {
                    loop_sh.insert(v.as_str());
                }
                scan_preamble_nested_functions(body, ctx, &loop_sh, out);
            }
            LuaAstStmt::DoBlock(body) => {
                scan_preamble_nested_functions(body, ctx, &inner_shadow, out);
            }
            LuaAstStmt::Return(Some(e)) | LuaAstStmt::CallStmt(e) => {
                scan_preamble_expr_functions(e, ctx, &inner_shadow, out);
            }
            LuaAstStmt::ReturnMulti(es) => {
                for e in es {
                    scan_preamble_expr_functions(e, ctx, &inner_shadow, out);
                }
            }
            LuaAstStmt::Break
            | LuaAstStmt::Goto(_)
            | LuaAstStmt::Label(_)
            | LuaAstStmt::Line(_)
            | LuaAstStmt::Return(None) => {}
        }
    }
}

fn scan_preamble_expr_functions(
    expr: &LuaAstExpr,
    ctx: &PreambleMutationCtx<'_>,
    shadowed: &HashSet<&str>,
    out: &mut HashSet<String>,
) {
    match expr {
        LuaAstExpr::Call { callee, method: None, args }
            if args.is_empty()
                && matches!(&**callee, LuaAstExpr::FuncLit { params, is_vararg: false, .. } if params.is_empty()) =>
        {
            if let LuaAstExpr::FuncLit { body, .. } = &**callee {
                let mut iife_sh = shadowed.clone();
                iife_sh.insert("\0iife");
                scan_preamble_nested_functions(body, ctx, &iife_sh, out);
            }
        }
        LuaAstExpr::FuncLit { params, body, .. } => {
            let mut fn_sh = shadowed.clone();
            for p in params {
                fn_sh.insert(p.as_str());
            }
            record_stmt_mutations(body, ctx, &fn_sh, out);
        }
        LuaAstExpr::Call { callee, args, .. } => {
            scan_preamble_expr_functions(callee, ctx, shadowed, out);
            for a in args {
                scan_preamble_expr_functions(a, ctx, shadowed, out);
            }
        }
        LuaAstExpr::TableLit(items) => {
            for e in items {
                scan_preamble_expr_functions(e, ctx, shadowed, out);
            }
        }
        LuaAstExpr::TableMap(pairs) => {
            for (k_opt, v) in pairs {
                if let Some(k) = k_opt {
                    scan_preamble_expr_functions(k, ctx, shadowed, out);
                }
                scan_preamble_expr_functions(v, ctx, shadowed, out);
            }
        }
        LuaAstExpr::Index(a, b) | LuaAstExpr::Binary { lhs: a, rhs: b, .. } => {
            scan_preamble_expr_functions(a, ctx, shadowed, out);
            scan_preamble_expr_functions(b, ctx, shadowed, out);
        }
        LuaAstExpr::Field(a, _) | LuaAstExpr::Unary { expr: a, .. } => {
            scan_preamble_expr_functions(a, ctx, shadowed, out);
        }
        _ => {}
    }
}

/// Return `true` if `pre_stmts` declares any module-level `local` variable that is reassigned
/// or table-mutated inside `body` or inside any helper function in `pre_stmts` / `body`.
#[must_use]
pub fn preamble_has_mutable_state(pre_stmts: &[LuaAstStmt], body: &[LuaAstStmt]) -> bool {
    !collect_mutated_preamble_locals(pre_stmts, body).is_empty()
}

pub(super) struct PreambleMutationCtx<'a> {
    all_locals: &'a HashSet<&'a str>,
    table_locals: &'a HashSet<&'a str>,
    local_shapes: &'a HashMap<&'a str, ConstShape>,
    fn_any_mut_params: &'a HashMap<String, HashSet<usize>>,
    fn_flat_mut_params: &'a HashMap<String, HashSet<usize>>,
    has_getmetatable: bool,
}

struct FuncDeclCollector<'a> {
    out: HashMap<String, (&'a [String], &'a [LuaAstStmt])>,
    seen_names: HashSet<String>,
    forward_uninit: HashSet<String>,
    disqualified: HashSet<String>,
}

fn collect_all_func_decls<'a>(stmts: &'a [LuaAstStmt], c: &mut FuncDeclCollector<'a>) {
    for s in stmts {
        match s {
            LuaAstStmt::FuncDecl { name, params, body } => {
                let is_varg = params.iter().any(|p| p == "...");
                if !c.seen_names.insert(name.clone()) || is_varg {
                    c.disqualified.insert(name.clone());
                } else {
                    c.out.insert(name.clone(), (params.as_slice(), body.as_slice()));
                }
                collect_all_func_decls(body, c);
            }
            LuaAstStmt::Local { names, inits } => {
                for (idx, raw_n) in names.iter().enumerate() {
                    let n = strip_local_attr(raw_n).to_string();
                    let already = !c.seen_names.insert(n.clone());
                    match inits.get(idx) {
                        None if !already => {
                            c.forward_uninit.insert(n);
                        }
                        Some(LuaAstExpr::FuncLit { params, is_vararg, body }) => {
                            if already || *is_vararg || params.iter().any(|p| p == "...") {
                                c.disqualified.insert(n);
                            } else {
                                c.out.insert(n, (params.as_slice(), body.as_slice()));
                            }
                        }
                        _ => {
                            c.disqualified.insert(n);
                        }
                    }
                }
                for init in inits {
                    collect_expr_func_decls(init, c);
                }
            }
            LuaAstStmt::Assign { targets, values } => {
                record_assign_func_decls(targets, values, c);
            }
            LuaAstStmt::If { cond, then_body, else_body } => {
                collect_expr_func_decls(cond, c);
                collect_all_func_decls(then_body, c);
                collect_all_func_decls(else_body, c);
            }
            LuaAstStmt::While { cond, body } | LuaAstStmt::RepeatUntil { body, cond } => {
                collect_expr_func_decls(cond, c);
                collect_all_func_decls(body, c);
            }
            LuaAstStmt::ForRange { start, end, step, body, .. } => {
                collect_expr_func_decls(start, c);
                collect_expr_func_decls(end, c);
                if let Some(st) = step {
                    collect_expr_func_decls(st, c);
                }
                collect_all_func_decls(body, c);
            }
            LuaAstStmt::ForIn { iter, body, .. } => {
                collect_expr_func_decls(iter, c);
                collect_all_func_decls(body, c);
            }
            LuaAstStmt::DoBlock(body) => collect_all_func_decls(body, c),
            LuaAstStmt::Return(Some(e)) | LuaAstStmt::CallStmt(e) => collect_expr_func_decls(e, c),
            LuaAstStmt::ReturnMulti(es) => {
                for e in es {
                    collect_expr_func_decls(e, c);
                }
            }
            _ => {}
        }
    }
}

fn record_assign_func_decls<'a>(
    targets: &'a [LuaAstExpr],
    values: &'a [LuaAstExpr],
    c: &mut FuncDeclCollector<'a>,
) {
    for (idx, t) in targets.iter().enumerate() {
        match t {
            LuaAstExpr::Ident(n) => {
                if c.forward_uninit.remove(n.as_str()) && !c.disqualified.contains(n.as_str()) {
                    if let Some(LuaAstExpr::FuncLit { params, is_vararg, body }) = values.get(idx) {
                        if *is_vararg || params.iter().any(|p| p == "...") {
                            c.disqualified.insert(n.clone());
                        } else {
                            c.out.insert(n.clone(), (params.as_slice(), body.as_slice()));
                        }
                    } else {
                        c.disqualified.insert(n.clone());
                    }
                } else {
                    c.disqualified.insert(n.clone());
                }
            }
            LuaAstExpr::Field(obj, f) => {
                if let LuaAstExpr::Ident(o) = &**obj {
                    let key = format!("{o}.{f}");
                    let already = !c.seen_names.insert(key.clone());
                    if let Some(LuaAstExpr::FuncLit { params, is_vararg, body }) = values.get(idx) {
                        if already || *is_vararg || params.iter().any(|p| p == "...") {
                            c.disqualified.insert(key);
                        } else {
                            c.out.insert(key, (params.as_slice(), body.as_slice()));
                        }
                    } else {
                        c.disqualified.insert(key);
                    }
                }
            }
            _ => {}
        }
        collect_expr_func_decls(t, c);
    }
    for v in values {
        collect_expr_func_decls(v, c);
    }
}

fn collect_expr_func_decls<'a>(expr: &'a LuaAstExpr, c: &mut FuncDeclCollector<'a>) {
    match expr {
        LuaAstExpr::FuncLit { body, .. } => collect_all_func_decls(body, c),
        LuaAstExpr::Call { callee, args, .. } => {
            collect_expr_func_decls(callee, c);
            for a in args {
                collect_expr_func_decls(a, c);
            }
        }
        LuaAstExpr::TableLit(items) => {
            for e in items {
                collect_expr_func_decls(e, c);
            }
        }
        LuaAstExpr::TableMap(pairs) => {
            for (k_opt, v) in pairs {
                if let Some(k) = k_opt {
                    collect_expr_func_decls(k, c);
                }
                collect_expr_func_decls(v, c);
            }
        }
        LuaAstExpr::Index(a, b) | LuaAstExpr::Binary { lhs: a, rhs: b, .. } => {
            collect_expr_func_decls(a, c);
            collect_expr_func_decls(b, c);
        }
        LuaAstExpr::Field(a, _) | LuaAstExpr::Unary { expr: a, .. } => {
            collect_expr_func_decls(a, c);
        }
        _ => {}
    }
}

fn callee_key_name<'a>(
    callee: &'a LuaAstExpr,
    has_method: bool,
    ctx: &PreambleMutationCtx<'_>,
    shadowed: &HashSet<&str>,
) -> Option<Cow<'a, str>> {
    if has_method {
        return None;
    }
    match callee {
        LuaAstExpr::Ident(id) if !shadowed.contains(id.as_str()) => {
            Some(Cow::Borrowed(id.as_str()))
        }
        LuaAstExpr::Field(obj, f) => match &**obj {
            LuaAstExpr::Ident(o)
                if !shadowed.contains(o.as_str()) && ctx.all_locals.contains(o.as_str()) =>
            {
                Some(Cow::Owned(format!("{o}.{f}")))
            }
            _ => None,
        },
        _ => None,
    }
}

fn call_arg_may_be_mutated(
    callee: &LuaAstExpr,
    has_method: bool,
    arg_idx: usize,
    arg_expr: &LuaAstExpr,
    ctx: &PreambleMutationCtx<'_>,
    shadowed: &HashSet<&str>,
    aliases: &AliasMap<'_>,
) -> bool {
    let is_unshadowed = |name: &str| !shadowed.contains(name) && !ctx.all_locals.contains(name);
    if !has_method && matches!(callee, LuaAstExpr::Ident(id) if id == "rawset" && is_unshadowed(id))
    {
        return true;
    }
    if !has_method
        && matches!(callee, LuaAstExpr::Ident(id) if id == "setmetatable" && is_unshadowed(id))
    {
        return arg_idx == 0 || (arg_idx == 1 && ctx.has_getmetatable);
    }
    if !has_method
        && matches!(
            callee,
            LuaAstExpr::Field(obj, f)
                if matches!(&**obj, LuaAstExpr::Ident(o) if o == "table" && is_unshadowed(o))
                    && matches!(f.as_str(), "insert" | "remove" | "sort" | "move")
        )
    {
        return match callee {
            LuaAstExpr::Field(_, f) if f == "insert" => arg_idx == 0 || arg_idx >= 1,
            LuaAstExpr::Field(_, f) if f == "move" => arg_idx == 0 || arg_idx == 4,
            _ => arg_idx == 0,
        };
    }
    if !has_method
        && matches!(
            callee,
            LuaAstExpr::Field(obj, f)
                if matches!(&**obj, LuaAstExpr::Ident(o) if matches!(o.as_str(), "luafl" | "boajit" | "cit") && is_unshadowed(o))
                    && matches!(f.as_str(), "meta_get" | "tc_get")
        )
    {
        return arg_idx >= 1;
    }
    if !has_method
        && matches!(
            callee,
            LuaAstExpr::Field(obj, f)
                if matches!(&**obj, LuaAstExpr::Ident(o) if matches!(o.as_str(), "luafl" | "boajit" | "cit") && is_unshadowed(o))
                    && matches!(
                        f.as_str(),
                        "bw_write"
                            | "bw_write_bytes"
                            | "bw_bytes"
                            | "bw_align"
                            | "bw_finish"
                            | "w_bytes"
                            | "w_u8"
                            | "w_u16_be"
                            | "w_u16_le"
                            | "w_u24_be"
                            | "w_u24_le"
                            | "w_u32_be"
                            | "w_u32_le"
                            | "w_u64_be"
                            | "w_u64_le"
                            | "w_leb128"
                            | "w_begin_chunk"
                            | "w_end_chunk"
                            | "w_finish"
                    )
        )
    {
        return arg_idx == 0;
    }
    if is_readonly_builtin_callee(callee, has_method, shadowed, ctx) {
        return false;
    }
    if let Some(fname) = callee_key_name(callee, has_method, ctx, shadowed) {
        let is_flat_arg = eval_projection(arg_expr, ctx, shadowed, aliases)
            .is_some_and(|(_, s)| s.is_flat_scalar_table());
        let map = if is_flat_arg { ctx.fn_flat_mut_params } else { ctx.fn_any_mut_params };
        if let Some(param_set) = map.get(fname.as_ref()) {
            return param_set.contains(&arg_idx);
        }
    }
    true
}

fn run_param_mutation_fixpoint<'a>(
    decls: &HashMap<String, (&'a [String], &'a [LuaAstStmt])>,
    assume_flat_scalar_tables: bool,
) -> HashMap<String, HashSet<usize>> {
    let mut result: HashMap<String, HashSet<usize>> =
        decls.keys().map(|k| (k.clone(), HashSet::new())).collect();
    let empty_set = HashSet::new();
    let empty_shapes = HashMap::new();
    let flat_table_shape = ConstShape::Table {
        fields: HashMap::new(),
        elem: Box::new(ConstShape::Scalar),
        has_dynamic_key: false,
    };
    let mut converged = false;
    for _ in 0..MAX_PARAM_FIXPOINT_PASSES {
        let prev = result.clone();
        let mut changed = false;
        for (fname, &(params, fbody)) in decls {
            let pset: HashSet<&str> = params.iter().map(String::as_str).collect();
            if pset.is_empty() {
                continue;
            }
            let flat_shapes: HashMap<&str, ConstShape> = if assume_flat_scalar_tables {
                params.iter().map(|p| (p.as_str(), flat_table_shape.clone())).collect()
            } else {
                HashMap::new()
            };
            let shapes_ref = if assume_flat_scalar_tables { &flat_shapes } else { &empty_shapes };
            let ctx = PreambleMutationCtx {
                all_locals: &empty_set,
                table_locals: &pset,
                local_shapes: shapes_ref,
                fn_any_mut_params: &prev,
                fn_flat_mut_params: &prev,
                has_getmetatable: true,
            };
            let mut hit = HashSet::new();
            record_stmt_mutations(fbody, &ctx, &empty_set, &mut hit);
            if let Some(dst) = result.get_mut(fname.as_str()) {
                for (pidx, pname) in params.iter().enumerate() {
                    if hit.contains(pname.as_str()) && dst.insert(pidx) {
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            converged = true;
            break;
        }
    }
    if !converged {
        return HashMap::new();
    }
    result
}

pub(super) fn compute_mutating_fn_params<'a>(
    pre_stmts: &'a [LuaAstStmt],
    body: &'a [LuaAstStmt],
) -> (HashMap<String, HashSet<usize>>, HashMap<String, HashSet<usize>>) {
    let mut collector = FuncDeclCollector {
        out: HashMap::new(),
        seen_names: HashSet::new(),
        forward_uninit: HashSet::new(),
        disqualified: HashSet::new(),
    };
    collect_all_func_decls(pre_stmts, &mut collector);
    collect_all_func_decls(body, &mut collector);
    for bad in &collector.disqualified {
        collector.out.remove(bad);
    }
    let any_mut = run_param_mutation_fixpoint(&collector.out, false);
    let flat_mut = run_param_mutation_fixpoint(&collector.out, true);
    (any_mut, flat_mut)
}
