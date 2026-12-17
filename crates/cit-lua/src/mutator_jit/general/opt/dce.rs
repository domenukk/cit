//! Dead-local, dead-class-table, and unreachable AST `FuncDecl` elimination for [`super`].

use std::collections::{HashMap, HashSet};
use std::hash::BuildHasher;

use rustc_hash::FxHashSet;

use super::super::opt_sra::{
    binding_of_expr, is_infallible_dead_local_with_classes, BindingKey, StaticClassTable,
};
use super::super::{
    GeneralAssignTarget, GeneralExpr, GeneralFuncIr, GeneralIrProgram, GeneralStmt,
};

fn stmts_mention_collectgarbage(stmts: &[GeneralStmt]) -> bool {
    fn expr_mentions(e: &GeneralExpr) -> bool {
        match e {
            GeneralExpr::BuiltinCall { name, args } => {
                name == "collectgarbage" || args.iter().any(expr_mentions)
            }
            GeneralExpr::Call { callee, args } => {
                expr_mentions(callee) || args.iter().any(expr_mentions)
            }
            GeneralExpr::SingleVal(i) | GeneralExpr::Unary { expr: i, .. } => expr_mentions(i),
            GeneralExpr::Binary { lhs, rhs, .. }
            | GeneralExpr::TableGet { table: lhs, key: rhs } => {
                expr_mentions(lhs) || expr_mentions(rhs)
            }
            GeneralExpr::TableNew { array_items, map_items } => {
                array_items.iter().any(expr_mentions)
                    || map_items.iter().any(|(k, v)| expr_mentions(k) || expr_mentions(v))
            }
            _ => false,
        }
    }
    stmts.iter().any(|s| match s {
        GeneralStmt::AssignVar { expr, .. }
        | GeneralStmt::AssignUpval { expr, .. }
        | GeneralStmt::AssignBuf { expr }
        | GeneralStmt::ExprStmt(expr)
        | GeneralStmt::MultiAssignCall { call: expr, .. } => expr_mentions(expr),
        GeneralStmt::TableSet { table, key, val } => {
            expr_mentions(table) || expr_mentions(key) || expr_mentions(val)
        }
        GeneralStmt::If { cond, then_body, else_body } => {
            expr_mentions(cond)
                || stmts_mention_collectgarbage(then_body)
                || stmts_mention_collectgarbage(else_body)
        }
        GeneralStmt::While { cond, body } | GeneralStmt::RepeatUntil { body, cond } => {
            expr_mentions(cond) || stmts_mention_collectgarbage(body)
        }
        GeneralStmt::ForRange { start, end, step, body, .. } => {
            expr_mentions(start)
                || expr_mentions(end)
                || expr_mentions(step)
                || stmts_mention_collectgarbage(body)
        }
        GeneralStmt::ForIn { iter_arg, body, .. } => {
            expr_mentions(iter_arg) || stmts_mention_collectgarbage(body)
        }
        GeneralStmt::Return(es) => es.iter().any(expr_mentions),
        GeneralStmt::TailCall { callee, args } => {
            expr_mentions(callee) || args.iter().any(expr_mentions)
        }
        GeneralStmt::IfPreambleNotHydrated(b) => stmts_mention_collectgarbage(b),
        _ => false,
    })
}

fn prune_dead_locals_in_stmts<S: BuildHasher>(
    stmts: &mut Vec<GeneralStmt>,
    read_vars: &HashSet<u32, S>,
    classes: &HashMap<BindingKey, StaticClassTable>,
    keep_allocs: bool,
    in_loop: bool,
) {
    stmts.retain_mut(|stmt| match stmt {
        GeneralStmt::AssignVar { var, expr } => {
            read_vars.contains(var)
                || matches!(expr, GeneralExpr::Upval(_))
                || ((keep_allocs || in_loop)
                    && matches!(
                        expr,
                        GeneralExpr::TableNew { .. } | GeneralExpr::ClosureNew { .. }
                    ))
                || !is_infallible_dead_local_with_classes(expr, classes)
        }
        GeneralStmt::If { then_body, else_body, .. } => {
            prune_dead_locals_in_stmts(then_body, read_vars, classes, keep_allocs, in_loop);
            prune_dead_locals_in_stmts(else_body, read_vars, classes, keep_allocs, in_loop);
            true
        }
        GeneralStmt::While { body, .. }
        | GeneralStmt::RepeatUntil { body, .. }
        | GeneralStmt::ForRange { body, .. }
        | GeneralStmt::ForIn { body, .. } => {
            prune_dead_locals_in_stmts(body, read_vars, classes, keep_allocs, true);
            true
        }
        GeneralStmt::IfPreambleNotHydrated(body) => {
            prune_dead_locals_in_stmts(body, read_vars, classes, keep_allocs, in_loop);
            true
        }
        _ => true,
    });
}

pub(crate) fn eliminate_dead_locals_with_classes(
    func: &mut GeneralFuncIr,
    classes: &HashMap<BindingKey, StaticClassTable>,
) {
    let keep_allocs = stmts_mention_collectgarbage(&func.stmts);
    let mut read_vars: FxHashSet<u32> = FxHashSet::default();
    collect_read_vars_in_stmts(&func.stmts, &mut read_vars);
    prune_dead_locals_in_stmts(&mut func.stmts, &read_vars, classes, keep_allocs, false);
}

pub(crate) fn collect_read_vars_in_stmts<S: BuildHasher>(
    stmts: &[GeneralStmt],
    out: &mut HashSet<u32, S>,
) {
    for stmt in stmts {
        match stmt {
            GeneralStmt::AssignVar { expr, .. }
            | GeneralStmt::AssignUpval { expr, .. }
            | GeneralStmt::AssignBuf { expr }
            | GeneralStmt::ExprStmt(expr) => collect_read_vars_in_expr(expr, out),
            GeneralStmt::TableSet { table, key, val } => {
                collect_read_vars_in_expr(table, out);
                collect_read_vars_in_expr(key, out);
                collect_read_vars_in_expr(val, out);
            }
            GeneralStmt::MultiAssignCall { call, targets } => {
                collect_read_vars_in_expr(call, out);
                for t in targets {
                    if let GeneralAssignTarget::TableField { table_var, key_var } = t {
                        out.insert(*table_var);
                        out.insert(*key_var);
                    }
                }
            }
            GeneralStmt::If { cond, then_body, else_body } => {
                collect_read_vars_in_expr(cond, out);
                collect_read_vars_in_stmts(then_body, out);
                collect_read_vars_in_stmts(else_body, out);
            }
            GeneralStmt::While { cond, body } | GeneralStmt::RepeatUntil { body, cond } => {
                collect_read_vars_in_expr(cond, out);
                collect_read_vars_in_stmts(body, out);
            }
            GeneralStmt::ForRange { start, end, step, body, .. } => {
                collect_read_vars_in_expr(start, out);
                collect_read_vars_in_expr(end, out);
                collect_read_vars_in_expr(step, out);
                collect_read_vars_in_stmts(body, out);
            }
            GeneralStmt::ForIn { iter_arg, body, .. } => {
                collect_read_vars_in_expr(iter_arg, out);
                collect_read_vars_in_stmts(body, out);
            }
            GeneralStmt::Return(exprs) => {
                for e in exprs {
                    collect_read_vars_in_expr(e, out);
                }
            }
            GeneralStmt::TailCall { callee, args } => {
                collect_read_vars_in_expr(callee, out);
                for a in args {
                    collect_read_vars_in_expr(a, out);
                }
            }
            GeneralStmt::IfPreambleNotHydrated(body) => collect_read_vars_in_stmts(body, out),
            GeneralStmt::CloseVar(cv) => {
                out.insert(*cv);
            }
            _ => {}
        }
    }
}

pub(super) fn collect_read_vars_in_expr<S: BuildHasher>(
    expr: &GeneralExpr,
    out: &mut HashSet<u32, S>,
) {
    match expr {
        GeneralExpr::Var(v) => {
            out.insert(*v);
        }
        GeneralExpr::SingleVal(inner) | GeneralExpr::Unary { expr: inner, .. } => {
            collect_read_vars_in_expr(inner, out);
        }
        GeneralExpr::Binary { lhs, rhs, .. } => {
            collect_read_vars_in_expr(lhs, out);
            collect_read_vars_in_expr(rhs, out);
        }
        GeneralExpr::TableNew { array_items, map_items } => {
            for e in array_items {
                collect_read_vars_in_expr(e, out);
            }
            for (k, v) in map_items {
                collect_read_vars_in_expr(k, out);
                collect_read_vars_in_expr(v, out);
            }
        }
        GeneralExpr::TableGet { table, key } => {
            collect_read_vars_in_expr(table, out);
            collect_read_vars_in_expr(key, out);
        }
        GeneralExpr::Call { callee, args } => {
            collect_read_vars_in_expr(callee, out);
            for a in args {
                collect_read_vars_in_expr(a, out);
            }
        }
        GeneralExpr::BuiltinCall { args, .. } => {
            for a in args {
                collect_read_vars_in_expr(a, out);
            }
        }
        _ => {}
    }
}

fn scan_top_fn_bindings(
    stmts: &[GeneralStmt],
    num_persistent_upvalues: u32,
    fn_bindings: &mut HashMap<BindingKey, u32>,
    invalid: &mut HashSet<BindingKey>,
) {
    for stmt in stmts {
        match stmt {
            GeneralStmt::AssignVar { var, expr } => {
                let bk = BindingKey::Var(*var);
                if let GeneralExpr::ClosureNew { proto_id } = expr {
                    if fn_bindings.insert(bk, *proto_id).is_some() {
                        invalid.insert(bk);
                    }
                } else {
                    invalid.insert(bk);
                }
            }
            GeneralStmt::AssignUpval { upval, expr } if *upval >= num_persistent_upvalues => {
                let bk = BindingKey::Upval(*upval);
                if let GeneralExpr::ClosureNew { proto_id } = expr {
                    if fn_bindings.insert(bk, *proto_id).is_some() {
                        invalid.insert(bk);
                    }
                } else {
                    invalid.insert(bk);
                }
            }
            GeneralStmt::IfPreambleNotHydrated(init_stmts) => {
                scan_top_fn_bindings(init_stmts, num_persistent_upvalues, fn_bindings, invalid);
            }
            _ => {}
        }
    }
}

pub(crate) fn eliminate_dead_class_tables_and_subfuncs(
    prog: &mut GeneralIrProgram,
    classes: &HashMap<BindingKey, StaticClassTable>,
) {
    let mut fn_bindings: HashMap<BindingKey, u32> = HashMap::new();
    let mut invalid_fn_bindings: HashSet<BindingKey> = HashSet::new();
    for &pv in &prog.main_func.param_vars {
        invalid_fn_bindings.insert(BindingKey::Var(pv));
    }
    for &(_, pu) in &prog.main_func.param_upvals {
        invalid_fn_bindings.insert(BindingKey::Upval(pu));
    }
    scan_top_fn_bindings(
        &prog.main_func.stmts,
        prog.num_persistent_upvalues,
        &mut fn_bindings,
        &mut invalid_fn_bindings,
    );
    super::super::opt_sra::check_non_top_mutations(
        &prog.main_func.stmts,
        false,
        &mut invalid_fn_bindings,
    );
    for sub in &prog.sub_funcs {
        super::super::opt_sra::check_sub_func_upval_mutations(&sub.stmts, &mut invalid_fn_bindings);
    }
    fn_bindings.retain(|bk, _| !invalid_fn_bindings.contains(bk));
    if classes.is_empty() && fn_bindings.is_empty() && prog.sub_funcs.is_empty() {
        return;
    }
    let mut dead_classes: HashSet<BindingKey> =
        classes.keys().chain(fn_bindings.keys()).copied().collect();
    mark_live_class_bindings_in_stmts(&prog.main_func.stmts, &mut dead_classes, true);
    let mut live_protos = HashSet::new();
    collect_referenced_protos_in_stmts(&prog.main_func.stmts, &dead_classes, &mut live_protos);
    for (&bk, &pid) in &fn_bindings {
        if !dead_classes.contains(&bk) {
            live_protos.insert(pid);
        }
    }
    let mut worklist: Vec<u32> = live_protos.iter().copied().collect();
    while let Some(pid) = worklist.pop() {
        if let Some(sub) = prog.sub_funcs.get(pid as usize) {
            let prev_dead_len = dead_classes.len();
            mark_live_class_bindings_in_stmts(&sub.stmts, &mut dead_classes, false);
            if dead_classes.len() < prev_dead_len {
                loop {
                    let before = dead_classes.len();
                    mark_live_class_bindings_in_stmts(
                        &prog.main_func.stmts,
                        &mut dead_classes,
                        true,
                    );
                    if dead_classes.len() == before {
                        break;
                    }
                }
                let mut revived_protos = HashSet::new();
                collect_referenced_protos_in_stmts(
                    &prog.main_func.stmts,
                    &dead_classes,
                    &mut revived_protos,
                );
                for rp in revived_protos {
                    if live_protos.insert(rp) {
                        worklist.push(rp);
                    }
                }
            }
            for (&bk, &b_pid) in &fn_bindings {
                if !dead_classes.contains(&bk) && live_protos.insert(b_pid) {
                    worklist.push(b_pid);
                }
            }
            let mut sub_protos = HashSet::new();
            collect_referenced_protos_in_stmts(&sub.stmts, &dead_classes, &mut sub_protos);
            for sp in sub_protos {
                if live_protos.insert(sp) {
                    worklist.push(sp);
                }
            }
        }
    }
    if !dead_classes.is_empty() {
        prog.main_func.stmts.retain_mut(|stmt| {
            if let GeneralStmt::IfPreambleNotHydrated(init_stmts) = stmt {
                init_stmts.retain(|s| !is_dead_class_setup_stmt(s, &dead_classes));
                return !init_stmts.is_empty();
            }
            !is_dead_class_setup_stmt(stmt, &dead_classes)
        });
        prog.main_func.local_upvals.retain(|u| !dead_classes.contains(&BindingKey::Upval(*u)));
    }
    for (pid, sub) in prog.sub_funcs.iter_mut().enumerate() {
        if !live_protos.contains(&(pid as u32)) {
            sub.stmts.clear();
            sub.local_upvals.clear();
            sub.param_upvals.clear();
        }
    }
}

fn is_infallible_preamble_expr(expr: &crate::jit::mutator_jit::lua_parser::LuaAstExpr) -> bool {
    use crate::jit::mutator_jit::lua_parser::{LuaAstExpr, LuaTok};
    match expr {
        LuaAstExpr::Nil
        | LuaAstExpr::Bool(_)
        | LuaAstExpr::Int(_)
        | LuaAstExpr::Float(_)
        | LuaAstExpr::Str(_)
        | LuaAstExpr::Ident(_)
        | LuaAstExpr::FuncLit { .. } => true,
        LuaAstExpr::Unary { op: LuaTok::Minus | LuaTok::Tilde | LuaTok::KwNot, expr: inner } => {
            matches!(**inner, LuaAstExpr::Int(_) | LuaAstExpr::Bool(_) | LuaAstExpr::Nil)
        }
        LuaAstExpr::Binary { op: LuaTok::Concat, lhs, rhs } => {
            matches!(**lhs, LuaAstExpr::Str(_)) && matches!(**rhs, LuaAstExpr::Str(_))
        }
        LuaAstExpr::TableLit(items) => items.iter().all(is_infallible_preamble_expr),
        LuaAstExpr::TableMap(entries) => entries.iter().all(|(k_opt, v)| {
            let k_ok = matches!(
                k_opt,
                None | Some(LuaAstExpr::Int(_) | LuaAstExpr::Str(_) | LuaAstExpr::Bool(_))
            );
            k_ok && is_infallible_preamble_expr(v)
        }),
        _ => false,
    }
}

fn prunable_preamble_defs(
    stmt: &crate::jit::mutator_jit::lua_parser::LuaAstStmt,
) -> Option<Vec<String>> {
    use crate::jit::mutator_jit::lua_parser::{LuaAstExpr, LuaAstStmt};
    match stmt {
        LuaAstStmt::FuncDecl { name, .. } => {
            Some(vec![name.split('\0').next().unwrap_or(name).to_string()])
        }
        LuaAstStmt::Local { names, inits } if inits.iter().all(is_infallible_preamble_expr) => {
            if names.iter().any(|n| n.ends_with("\0close")) {
                return None;
            }
            Some(names.iter().map(|n| n.split('\0').next().unwrap_or(n).to_string()).collect())
        }
        LuaAstStmt::Assign { targets, values }
            if values.iter().all(is_infallible_preamble_expr)
                && targets.iter().all(|t| matches!(t, LuaAstExpr::Ident(_))) =>
        {
            let mut defs = Vec::with_capacity(targets.len());
            for t in targets {
                if let LuaAstExpr::Ident(n) = t {
                    defs.push(n.clone());
                }
            }
            Some(defs)
        }
        _ => None,
    }
}

fn collect_prunable_stmt_rhs_idents(
    stmt: &crate::jit::mutator_jit::lua_parser::LuaAstStmt,
    live_idents: &mut HashSet<String>,
) {
    use crate::jit::mutator_jit::lua_parser::LuaAstStmt;
    match stmt {
        LuaAstStmt::FuncDecl { body, .. } => {
            super::super::lower::collect_idents_in_stmts(body, true, live_idents);
        }
        LuaAstStmt::Local { inits, .. } => {
            for init in inits {
                let wrap = LuaAstStmt::Return(Some(init.clone()));
                super::super::lower::collect_idents_in_stmts(
                    std::slice::from_ref(&wrap),
                    true,
                    live_idents,
                );
            }
        }
        LuaAstStmt::Assign { values, .. } => {
            for val in values {
                let wrap = LuaAstStmt::Return(Some(val.clone()));
                super::super::lower::collect_idents_in_stmts(
                    std::slice::from_ref(&wrap),
                    true,
                    live_idents,
                );
            }
        }
        _ => {
            super::super::lower::collect_idents_in_stmts(
                std::slice::from_ref(stmt),
                true,
                live_idents,
            );
        }
    }
}

fn prune_funcs_preserving_mutable_preamble(
    pre_stmts: &mut Vec<crate::jit::mutator_jit::lua_parser::LuaAstStmt>,
    body: &mut Vec<crate::jit::mutator_jit::lua_parser::LuaAstStmt>,
) {
    use crate::jit::mutator_jit::lua_parser::LuaAstStmt;
    let mut live_idents = HashSet::new();
    for s in pre_stmts.iter().chain(body.iter()) {
        if !matches!(s, LuaAstStmt::FuncDecl { .. }) {
            super::super::lower::collect_idents_in_stmts(
                std::slice::from_ref(s),
                true,
                &mut live_idents,
            );
        }
    }
    let mut live_funcs = HashSet::new();
    loop {
        let mut added = false;
        for s in pre_stmts.iter().chain(body.iter()) {
            if let LuaAstStmt::FuncDecl { name, body: fn_body, .. } = s {
                if live_idents.contains(name) && live_funcs.insert(name.clone()) {
                    super::super::lower::collect_idents_in_stmts(fn_body, true, &mut live_idents);
                    added = true;
                }
            }
        }
        if !added {
            break;
        }
    }
    pre_stmts.retain(|s| match s {
        LuaAstStmt::FuncDecl { name, .. } => live_funcs.contains(name),
        _ => true,
    });
    body.retain(|s| match s {
        LuaAstStmt::FuncDecl { name, .. } => live_funcs.contains(name),
        _ => true,
    });
}

/// Prune top-level `LuaAstStmt::FuncDecl` and pure infallible `Local` / forward-assigned preamble
/// declarations that are never transitively referenced by `body` or stateful preamble statements.
pub fn prune_unreachable_ast_funcs(
    pre_stmts: &mut Vec<crate::jit::mutator_jit::lua_parser::LuaAstStmt>,
    body: &mut Vec<crate::jit::mutator_jit::lua_parser::LuaAstStmt>,
) {
    use crate::jit::mutator_jit::lua_parser::LuaAstStmt;
    if crate::jit::mutator_jit::state_store::preamble_has_mutable_state(pre_stmts, body) {
        prune_funcs_preserving_mutable_preamble(pre_stmts, body);
        return;
    }

    let pre_defs: Vec<Option<Vec<String>>> = pre_stmts.iter().map(prunable_preamble_defs).collect();
    let mut keep_pre = vec![false; pre_stmts.len()];
    let mut live_idents = HashSet::new();
    for s in body.iter() {
        if !matches!(s, LuaAstStmt::FuncDecl { .. }) {
            super::super::lower::collect_idents_in_stmts(
                std::slice::from_ref(s),
                true,
                &mut live_idents,
            );
        }
    }
    for (idx, s) in pre_stmts.iter().enumerate() {
        if pre_defs[idx].is_none() {
            keep_pre[idx] = true;
            super::super::lower::collect_idents_in_stmts(
                std::slice::from_ref(s),
                true,
                &mut live_idents,
            );
        }
    }
    let mut live_body_funcs = HashSet::new();
    loop {
        let mut added = false;
        for (idx, s) in pre_stmts.iter().enumerate() {
            if keep_pre[idx] {
                continue;
            }
            if let Some(ref defs) = pre_defs[idx] {
                if defs.iter().any(|d| live_idents.contains(d)) {
                    keep_pre[idx] = true;
                    collect_prunable_stmt_rhs_idents(s, &mut live_idents);
                    added = true;
                }
            }
        }
        for s in body.iter() {
            if let LuaAstStmt::FuncDecl { name, body: fn_body, .. } = s {
                if live_idents.contains(name) && live_body_funcs.insert(name.clone()) {
                    super::super::lower::collect_idents_in_stmts(fn_body, true, &mut live_idents);
                    added = true;
                }
            }
        }
        if !added {
            break;
        }
    }
    let mut new_pre = Vec::with_capacity(pre_stmts.len());
    for (idx, mut stmt) in core::mem::take(pre_stmts).into_iter().enumerate() {
        if !keep_pre[idx] {
            continue;
        }
        if let LuaAstStmt::Local { ref mut names, ref inits } = stmt {
            if inits.is_empty() {
                names.retain(|n| live_idents.contains(n.split('\0').next().unwrap_or(n)));
                if names.is_empty() {
                    continue;
                }
            }
        }
        new_pre.push(stmt);
    }
    *pre_stmts = new_pre;
    body.retain(|s| match s {
        LuaAstStmt::FuncDecl { name, .. } => live_body_funcs.contains(name),
        _ => true,
    });
}

fn is_dead_class_setup_stmt(stmt: &GeneralStmt, dead_classes: &HashSet<BindingKey>) -> bool {
    match stmt {
        GeneralStmt::AllocUpvalCell(upval) => dead_classes.contains(&BindingKey::Upval(*upval)),
        GeneralStmt::AssignVar {
            var,
            expr: GeneralExpr::ClosureNew { .. } | GeneralExpr::TableNew { .. },
        } => dead_classes.contains(&BindingKey::Var(*var)),
        GeneralStmt::AssignUpval {
            upval,
            expr: GeneralExpr::ClosureNew { .. } | GeneralExpr::TableNew { .. },
        } => dead_classes.contains(&BindingKey::Upval(*upval)),
        GeneralStmt::TableSet { table, .. } => {
            binding_of_expr(table).is_some_and(|bk| dead_classes.contains(&bk))
        }
        _ => false,
    }
}

fn mark_live_class_bindings_in_stmts(
    stmts: &[GeneralStmt],
    dead_classes: &mut HashSet<BindingKey>,
    is_top_main: bool,
) {
    for stmt in stmts {
        if is_top_main && is_dead_class_setup_stmt(stmt, dead_classes) {
            continue;
        }
        match stmt {
            GeneralStmt::AssignVar { expr, .. }
            | GeneralStmt::AssignUpval { expr, .. }
            | GeneralStmt::AssignBuf { expr }
            | GeneralStmt::ExprStmt(expr) => mark_live_class_in_expr(expr, dead_classes),
            GeneralStmt::TableSet { table, key, val } => {
                mark_live_class_in_expr(table, dead_classes);
                mark_live_class_in_expr(key, dead_classes);
                mark_live_class_in_expr(val, dead_classes);
            }
            GeneralStmt::MultiAssignCall { call, targets } => {
                mark_live_class_in_expr(call, dead_classes);
                for t in targets {
                    if let crate::jit::mutator_jit::general::GeneralAssignTarget::TableField {
                        table_var,
                        key_var,
                    } = t
                    {
                        dead_classes.remove(&BindingKey::Var(*table_var));
                        dead_classes.remove(&BindingKey::Var(*key_var));
                    }
                }
            }
            GeneralStmt::If { cond, then_body, else_body } => {
                mark_live_class_in_expr(cond, dead_classes);
                mark_live_class_bindings_in_stmts(then_body, dead_classes, false);
                mark_live_class_bindings_in_stmts(else_body, dead_classes, false);
            }
            GeneralStmt::While { cond, body } | GeneralStmt::RepeatUntil { body, cond } => {
                mark_live_class_in_expr(cond, dead_classes);
                mark_live_class_bindings_in_stmts(body, dead_classes, false);
            }
            GeneralStmt::ForRange { start, end, step, body, .. } => {
                mark_live_class_in_expr(start, dead_classes);
                mark_live_class_in_expr(end, dead_classes);
                mark_live_class_in_expr(step, dead_classes);
                mark_live_class_bindings_in_stmts(body, dead_classes, false);
            }
            GeneralStmt::ForIn { iter_arg, body, .. } => {
                mark_live_class_in_expr(iter_arg, dead_classes);
                mark_live_class_bindings_in_stmts(body, dead_classes, false);
            }
            GeneralStmt::Return(exprs) => {
                for e in exprs {
                    mark_live_class_in_expr(e, dead_classes);
                }
            }
            GeneralStmt::TailCall { callee, args } => {
                mark_live_class_in_expr(callee, dead_classes);
                for a in args {
                    mark_live_class_in_expr(a, dead_classes);
                }
            }
            GeneralStmt::IfPreambleNotHydrated(body) => {
                mark_live_class_bindings_in_stmts(body, dead_classes, is_top_main);
            }
            _ => {}
        }
    }
}

fn mark_live_class_in_expr(expr: &GeneralExpr, dead_classes: &mut HashSet<BindingKey>) {
    if let Some(bk) = binding_of_expr(expr) {
        dead_classes.remove(&bk);
        return;
    }
    match expr {
        GeneralExpr::SingleVal(inner) | GeneralExpr::Unary { expr: inner, .. } => {
            mark_live_class_in_expr(inner, dead_classes);
        }
        GeneralExpr::Binary { lhs, rhs, .. } => {
            mark_live_class_in_expr(lhs, dead_classes);
            mark_live_class_in_expr(rhs, dead_classes);
        }
        GeneralExpr::TableNew { array_items, map_items } => {
            for e in array_items {
                mark_live_class_in_expr(e, dead_classes);
            }
            for (k, v) in map_items {
                mark_live_class_in_expr(k, dead_classes);
                mark_live_class_in_expr(v, dead_classes);
            }
        }
        GeneralExpr::TableGet { table, key } => {
            mark_live_class_in_expr(table, dead_classes);
            mark_live_class_in_expr(key, dead_classes);
        }
        GeneralExpr::Call { callee, args } => {
            mark_live_class_in_expr(callee, dead_classes);
            for a in args {
                mark_live_class_in_expr(a, dead_classes);
            }
        }
        GeneralExpr::BuiltinCall { args, .. } => {
            for a in args {
                mark_live_class_in_expr(a, dead_classes);
            }
        }
        _ => {}
    }
}

fn collect_referenced_protos_in_stmts(
    stmts: &[GeneralStmt],
    dead_classes: &HashSet<BindingKey>,
    out: &mut HashSet<u32>,
) {
    for stmt in stmts {
        if is_dead_class_setup_stmt(stmt, dead_classes) {
            continue;
        }
        match stmt {
            GeneralStmt::AssignVar { expr, .. }
            | GeneralStmt::AssignUpval { expr, .. }
            | GeneralStmt::AssignBuf { expr }
            | GeneralStmt::ExprStmt(expr) => collect_protos_in_expr(expr, out),
            GeneralStmt::TableSet { table, key, val } => {
                collect_protos_in_expr(table, out);
                collect_protos_in_expr(key, out);
                collect_protos_in_expr(val, out);
            }
            GeneralStmt::MultiAssignCall { call, .. } => collect_protos_in_expr(call, out),
            GeneralStmt::If { cond, then_body, else_body } => {
                collect_protos_in_expr(cond, out);
                collect_referenced_protos_in_stmts(then_body, dead_classes, out);
                collect_referenced_protos_in_stmts(else_body, dead_classes, out);
            }
            GeneralStmt::While { cond, body } | GeneralStmt::RepeatUntil { body, cond } => {
                collect_protos_in_expr(cond, out);
                collect_referenced_protos_in_stmts(body, dead_classes, out);
            }
            GeneralStmt::ForRange { start, end, step, body, .. } => {
                collect_protos_in_expr(start, out);
                collect_protos_in_expr(end, out);
                collect_protos_in_expr(step, out);
                collect_referenced_protos_in_stmts(body, dead_classes, out);
            }
            GeneralStmt::ForIn { iter_arg, body, .. } => {
                collect_protos_in_expr(iter_arg, out);
                collect_referenced_protos_in_stmts(body, dead_classes, out);
            }
            GeneralStmt::Return(exprs) => {
                for e in exprs {
                    collect_protos_in_expr(e, out);
                }
            }
            GeneralStmt::TailCall { callee, args } => {
                collect_protos_in_expr(callee, out);
                for a in args {
                    collect_protos_in_expr(a, out);
                }
            }
            GeneralStmt::IfPreambleNotHydrated(body) => {
                collect_referenced_protos_in_stmts(body, dead_classes, out);
            }
            _ => {}
        }
    }
}

fn collect_protos_in_expr(expr: &GeneralExpr, out: &mut HashSet<u32>) {
    match expr {
        GeneralExpr::ClosureNew { proto_id } => {
            out.insert(*proto_id);
        }
        GeneralExpr::SingleVal(inner) | GeneralExpr::Unary { expr: inner, .. } => {
            collect_protos_in_expr(inner, out);
        }
        GeneralExpr::Binary { lhs, rhs, .. } => {
            collect_protos_in_expr(lhs, out);
            collect_protos_in_expr(rhs, out);
        }
        GeneralExpr::TableNew { array_items, map_items } => {
            for e in array_items {
                collect_protos_in_expr(e, out);
            }
            for (k, v) in map_items {
                collect_protos_in_expr(k, out);
                collect_protos_in_expr(v, out);
            }
        }
        GeneralExpr::TableGet { table, key } => {
            collect_protos_in_expr(table, out);
            collect_protos_in_expr(key, out);
        }
        GeneralExpr::Call { callee, args } => {
            collect_protos_in_expr(callee, out);
            for a in args {
                collect_protos_in_expr(a, out);
            }
        }
        GeneralExpr::BuiltinCall { args, .. } => {
            for a in args {
                collect_protos_in_expr(a, out);
            }
        }
        _ => {}
    }
}
