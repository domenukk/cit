//! Sound class-instance metatable tracking and escape/mutation invalidation for [`super`].

use std::collections::{HashMap, HashSet};

use super::{
    binding_of_expr, find_class_mm, infer_expr_metatable, resolve_sound_binary_mm, BindingKey,
    StaticClassTable,
};
use crate::jit::mutator_jit::general::{
    GeneralAssignTarget, GeneralExpr, GeneralIrProgram, GeneralStmt,
};
use crate::jit::mutator_jit::lua_parser::LuaTok;

struct MtScanCtx<'a> {
    prog: &'a GeneralIrProgram,
    classes: &'a HashMap<BindingKey, StaticClassTable>,
    copy_aliases: &'a HashMap<u32, u32>,
}

pub(super) fn collect_var_metatables(
    stmts: &[GeneralStmt],
    prog: &GeneralIrProgram,
    classes: &HashMap<BindingKey, StaticClassTable>,
    copy_aliases: &HashMap<u32, u32>,
) -> HashMap<u32, BindingKey> {
    if classes.is_empty() {
        return HashMap::new();
    }
    let ctx = MtScanCtx { prog, classes, copy_aliases };
    let mut var_mts: HashMap<u32, BindingKey> = HashMap::new();
    let mut invalid: HashSet<u32> = HashSet::new();
    collect_var_metatables_in_stmts(stmts, &ctx, &mut var_mts, &mut invalid);
    loop {
        let before = invalid.len();
        for (&dst, &src) in copy_aliases {
            if invalid.contains(&dst) {
                invalid.insert(src);
            }
            if invalid.contains(&src) {
                invalid.insert(dst);
            }
        }
        if invalid.len() == before {
            break;
        }
    }
    var_mts.retain(|v, _| !invalid.contains(v));
    for (&dst, &src) in copy_aliases {
        if !invalid.contains(&dst) && !invalid.contains(&src) {
            if let Some(&bk) = var_mts.get(&src) {
                var_mts.insert(dst, bk);
            }
        }
    }
    var_mts
}

fn expr_preserves_param_class(expr: &GeneralExpr, target_var: u32) -> bool {
    match expr {
        GeneralExpr::Var(v) => *v != target_var,
        GeneralExpr::TableGet { table, key } => {
            (matches!(&**table, GeneralExpr::Var(v) if *v == target_var)
                || expr_preserves_param_class(table, target_var))
                && expr_preserves_param_class(key, target_var)
        }
        GeneralExpr::Unary { op: LuaTok::KwNot, expr: inner } if matches!(&**inner, GeneralExpr::Var(v) if *v == target_var) => {
            true
        }
        GeneralExpr::SingleVal(inner) | GeneralExpr::Unary { expr: inner, .. } => {
            expr_preserves_param_class(inner, target_var)
        }
        GeneralExpr::Binary { lhs, rhs, .. } => {
            expr_preserves_param_class(lhs, target_var)
                && expr_preserves_param_class(rhs, target_var)
        }
        GeneralExpr::TableNew { array_items, map_items } => {
            array_items.iter().all(|e| expr_preserves_param_class(e, target_var))
                && map_items.iter().all(|(k, v)| {
                    expr_preserves_param_class(k, target_var)
                        && expr_preserves_param_class(v, target_var)
                })
        }
        GeneralExpr::Call { callee, args } => {
            expr_preserves_param_class(callee, target_var)
                && args.iter().all(|a| expr_preserves_param_class(a, target_var))
        }
        GeneralExpr::BuiltinCall { name, args } => {
            if matches!(name.as_str(), "type" | "rawequal" | "rawlen" | "rawget" | "getmetatable") {
                args.iter().all(|a| {
                    matches!(a, GeneralExpr::Var(v) if *v == target_var)
                        || expr_preserves_param_class(a, target_var)
                })
            } else {
                args.iter().all(|a| expr_preserves_param_class(a, target_var))
            }
        }
        _ => true,
    }
}

fn stmts_preserve_param_class(
    stmts: &[GeneralStmt],
    target_var: u32,
    cls: &StaticClassTable,
) -> bool {
    stmts.iter().all(|stmt| match stmt {
        GeneralStmt::TableSet { table: GeneralExpr::Var(v), key, val } if *v == target_var => {
            !cls.has_newindex
                && cls.self_index
                && !cls.has_custom_index
                && matches!(
                    key,
                    GeneralExpr::ConstStr(k_id)
                        if !cls.methods.contains_key(k_id) && !cls.consts.contains_key(k_id)
                )
                && expr_preserves_param_class(val, target_var)
        }
        GeneralStmt::TableSet { table, key, val } => {
            expr_preserves_param_class(table, target_var)
                && expr_preserves_param_class(key, target_var)
                && expr_preserves_param_class(val, target_var)
        }
        GeneralStmt::AssignVar { var, expr } => {
            *var != target_var && expr_preserves_param_class(expr, target_var)
        }
        GeneralStmt::AssignUpval { expr, .. }
        | GeneralStmt::AssignBuf { expr }
        | GeneralStmt::ExprStmt(expr) => expr_preserves_param_class(expr, target_var),
        GeneralStmt::MultiAssignCall { call, targets } => {
            expr_preserves_param_class(call, target_var)
                && targets.iter().all(|t| match t {
                    GeneralAssignTarget::Var(v) => *v != target_var,
                    GeneralAssignTarget::TableField { table_var, key_var } => {
                        *table_var != target_var && *key_var != target_var
                    }
                    _ => true,
                })
        }
        GeneralStmt::If { cond, then_body, else_body } => {
            expr_preserves_param_class(cond, target_var)
                && stmts_preserve_param_class(then_body, target_var, cls)
                && stmts_preserve_param_class(else_body, target_var, cls)
        }
        GeneralStmt::While { cond, body } | GeneralStmt::RepeatUntil { body, cond } => {
            expr_preserves_param_class(cond, target_var)
                && stmts_preserve_param_class(body, target_var, cls)
        }
        GeneralStmt::ForRange { loop_var, start, end, step, body } => {
            *loop_var != target_var
                && expr_preserves_param_class(start, target_var)
                && expr_preserves_param_class(end, target_var)
                && expr_preserves_param_class(step, target_var)
                && stmts_preserve_param_class(body, target_var, cls)
        }
        GeneralStmt::ForIn { key_var, val_vars, iter_arg, body, .. } => {
            *key_var != target_var
                && !val_vars.contains(&target_var)
                && expr_preserves_param_class(iter_arg, target_var)
                && stmts_preserve_param_class(body, target_var, cls)
        }
        GeneralStmt::Return(es) => es.iter().all(|e| expr_preserves_param_class(e, target_var)),
        GeneralStmt::TailCall { callee, args } => {
            expr_preserves_param_class(callee, target_var)
                && args.iter().all(|e| expr_preserves_param_class(e, target_var))
        }
        GeneralStmt::IfPreambleNotHydrated(body) => {
            stmts_preserve_param_class(body, target_var, cls)
        }
        GeneralStmt::CloseVar(v) => *v != target_var,
        _ => true,
    })
}

fn proto_preserves_param_class(
    prog: &GeneralIrProgram,
    pid: u32,
    param_idx: usize,
    cls: &StaticClassTable,
) -> bool {
    let Some(sub) = prog.sub_funcs.get(pid as usize) else {
        return false;
    };
    if sub.is_vararg && param_idx >= sub.param_vars.len() {
        return false;
    }
    let Some(&pvar) = sub.param_vars.get(param_idx) else {
        return true;
    };
    !sub.param_upvals.iter().any(|&(pv, _)| pv == pvar)
        && stmts_preserve_param_class(&sub.stmts, pvar, cls)
}

fn is_var_safe_for_proto_param(
    v: u32,
    pid: u32,
    param_idx: usize,
    ctx: &MtScanCtx<'_>,
    var_mts: &HashMap<u32, BindingKey>,
) -> bool {
    let root_v = ctx.copy_aliases.get(&v).copied().unwrap_or(v);
    var_mts
        .get(&root_v)
        .and_then(|bk| ctx.classes.get(bk))
        .is_some_and(|cls| proto_preserves_param_class(ctx.prog, pid, param_idx, cls))
}

fn invalidate_call_mt_vars(
    callee: &GeneralExpr,
    args: &[GeneralExpr],
    ctx: &MtScanCtx<'_>,
    var_mts: &HashMap<u32, BindingKey>,
    invalid: &mut HashSet<u32>,
) {
    let pid_opt = match callee {
        GeneralExpr::ClosureNew { proto_id } => Some(*proto_id),
        GeneralExpr::TableGet { table, key } => {
            if let GeneralExpr::ConstStr(k_id) = &**key {
                if let Some(bk) = binding_of_expr(table) {
                    if let Some(pid) =
                        ctx.classes.get(&bk).and_then(|c| c.methods.get(k_id).copied())
                    {
                        Some(pid)
                    } else if let GeneralExpr::Var(v) = &**table {
                        let root_v = ctx.copy_aliases.get(v).copied().unwrap_or(*v);
                        var_mts.get(&root_v).and_then(|cls_bk| {
                            let c = ctx.classes.get(cls_bk)?;
                            (c.self_index && !c.has_custom_index)
                                .then(|| c.methods.get(k_id).copied())
                                .flatten()
                        })
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        }
        _ => None,
    };
    if pid_opt.is_none() {
        invalidate_mt_vars_in_expr(callee, ctx, var_mts, invalid);
    }
    for (idx, a) in args.iter().enumerate() {
        let safe = matches!(
            (pid_opt, a),
            (Some(pid), GeneralExpr::Var(v)) if is_var_safe_for_proto_param(*v, pid, idx, ctx, var_mts)
        );
        if !safe {
            invalidate_mt_vars_in_expr(a, ctx, var_mts, invalid);
        }
    }
}

fn invalidate_builtin_mt_vars(
    name: &str,
    args: &[GeneralExpr],
    ctx: &MtScanCtx<'_>,
    var_mts: &HashMap<u32, BindingKey>,
    invalid: &mut HashSet<u32>,
) {
    if matches!(name, "type" | "rawequal" | "rawlen" | "rawget" | "getmetatable") {
        for a in args {
            if !matches!(a, GeneralExpr::Var(_)) {
                invalidate_mt_vars_in_expr(a, ctx, var_mts, invalid);
            }
        }
        return;
    }
    if let Some(m_name) = name.strip_prefix("buf:") {
        if let Some(GeneralExpr::Var(v)) = args.first() {
            let pid_opt = var_mts.get(v).and_then(|&bk| {
                let cls = ctx.classes.get(&bk)?;
                (cls.self_index && !cls.has_custom_index)
                    .then(|| find_class_mm(ctx.prog, ctx.classes, bk, m_name.as_bytes()))
                    .flatten()
            });
            if let Some(pid) = pid_opt {
                if is_var_safe_for_proto_param(*v, pid, 0, ctx, var_mts) {
                    for (idx, a) in args.iter().enumerate().skip(1) {
                        let ok = matches!(
                            a,
                            GeneralExpr::Var(av) if is_var_safe_for_proto_param(*av, pid, idx, ctx, var_mts)
                        );
                        if !ok {
                            invalidate_mt_vars_in_expr(a, ctx, var_mts, invalid);
                        }
                    }
                    return;
                }
            }
        }
    }
    for a in args {
        invalidate_mt_vars_in_expr(a, ctx, var_mts, invalid);
    }
}

fn invalidate_mt_vars_in_expr(
    expr: &GeneralExpr,
    ctx: &MtScanCtx<'_>,
    var_mts: &HashMap<u32, BindingKey>,
    invalid: &mut HashSet<u32>,
) {
    match expr {
        GeneralExpr::Var(v) => {
            invalid.insert(*v);
        }
        GeneralExpr::TableGet { table, key } => {
            let safe_tbl = matches!(&**table, GeneralExpr::Var(v)
                if var_mts.get(v).and_then(|bk| ctx.classes.get(bk)).is_some_and(|c| !c.has_custom_index));
            if !safe_tbl {
                invalidate_mt_vars_in_expr(table, ctx, var_mts, invalid);
            }
            invalidate_mt_vars_in_expr(key, ctx, var_mts, invalid);
        }
        GeneralExpr::Unary { op: LuaTok::KwNot, expr: inner }
            if matches!(&**inner, GeneralExpr::Var(_)) => {}
        GeneralExpr::Unary { op: LuaTok::Minus, expr: inner } => {
            let safe = matches!(&**inner, GeneralExpr::Var(v) if var_mts.get(v).is_some_and(|&bk| {
                find_class_mm(ctx.prog, ctx.classes, bk, b"__unm")
                    .is_some_and(|pid| is_var_safe_for_proto_param(*v, pid, 0, ctx, var_mts))
            }));
            if !safe {
                invalidate_mt_vars_in_expr(inner, ctx, var_mts, invalid);
            }
        }
        GeneralExpr::SingleVal(inner) | GeneralExpr::Unary { expr: inner, .. } => {
            invalidate_mt_vars_in_expr(inner, ctx, var_mts, invalid);
        }
        GeneralExpr::Binary { op, lhs, rhs } => {
            let mm = resolve_sound_binary_mm(op, lhs, rhs, ctx.prog, ctx.classes, var_mts);
            let l_ok = matches!((mm, &**lhs), (Some(pid), GeneralExpr::Var(v))
                if is_var_safe_for_proto_param(*v, pid, 0, ctx, var_mts));
            let r_ok = matches!((mm, &**rhs), (Some(pid), GeneralExpr::Var(v))
                if is_var_safe_for_proto_param(*v, pid, 1, ctx, var_mts));
            if !l_ok {
                invalidate_mt_vars_in_expr(lhs, ctx, var_mts, invalid);
            }
            if !r_ok {
                invalidate_mt_vars_in_expr(rhs, ctx, var_mts, invalid);
            }
        }
        GeneralExpr::TableNew { array_items, map_items } => {
            for e in array_items {
                invalidate_mt_vars_in_expr(e, ctx, var_mts, invalid);
            }
            for (k, v) in map_items {
                invalidate_mt_vars_in_expr(k, ctx, var_mts, invalid);
                invalidate_mt_vars_in_expr(v, ctx, var_mts, invalid);
            }
        }
        GeneralExpr::Call { callee, args } => {
            invalidate_call_mt_vars(callee, args, ctx, var_mts, invalid);
        }
        GeneralExpr::BuiltinCall { name, args } => {
            invalidate_builtin_mt_vars(name, args, ctx, var_mts, invalid);
        }
        _ => {}
    }
}

fn handle_assign_var_mt(
    var: u32,
    expr: &GeneralExpr,
    ctx: &MtScanCtx<'_>,
    var_mts: &mut HashMap<u32, BindingKey>,
    invalid: &mut HashSet<u32>,
) {
    if let GeneralExpr::Var(src) = expr {
        if ctx.copy_aliases.get(&var) != Some(src) {
            invalid.insert(*src);
        }
    } else if let GeneralExpr::BuiltinCall { name, args } = expr {
        if name == "setmetatable" && args.len() == 2 {
            if let GeneralExpr::TableNew { array_items, map_items } = &args[0] {
                for e in array_items {
                    invalidate_mt_vars_in_expr(e, ctx, var_mts, invalid);
                }
                for (k, v) in map_items {
                    invalidate_mt_vars_in_expr(k, ctx, var_mts, invalid);
                    invalidate_mt_vars_in_expr(v, ctx, var_mts, invalid);
                }
            } else {
                invalidate_mt_vars_in_expr(expr, ctx, var_mts, invalid);
            }
        } else {
            invalidate_mt_vars_in_expr(expr, ctx, var_mts, invalid);
        }
    } else {
        invalidate_mt_vars_in_expr(expr, ctx, var_mts, invalid);
    }
    if invalid.contains(&var) {
        return;
    }
    if let Some(bk) = infer_expr_metatable(expr, ctx.prog, ctx.classes, var_mts) {
        if var_mts.get(&var).is_some_and(|&prev| prev != bk) {
            invalid.insert(var);
            var_mts.remove(&var);
        } else {
            var_mts.insert(var, bk);
        }
    } else {
        invalid.insert(var);
        var_mts.remove(&var);
    }
}

fn collect_var_metatables_in_stmts(
    stmts: &[GeneralStmt],
    ctx: &MtScanCtx<'_>,
    var_mts: &mut HashMap<u32, BindingKey>,
    invalid: &mut HashSet<u32>,
) {
    for stmt in stmts {
        match stmt {
            GeneralStmt::AssignVar { var, expr } => {
                handle_assign_var_mt(*var, expr, ctx, var_mts, invalid);
            }
            GeneralStmt::AssignUpval { expr, .. }
            | GeneralStmt::AssignBuf { expr }
            | GeneralStmt::ExprStmt(expr) => {
                invalidate_mt_vars_in_expr(expr, ctx, var_mts, invalid)
            }
            GeneralStmt::MultiAssignCall { call, targets } => {
                invalidate_mt_vars_in_expr(call, ctx, var_mts, invalid);
                for t in targets {
                    if let GeneralAssignTarget::Var(v)
                    | GeneralAssignTarget::TableField { table_var: v, .. } = t
                    {
                        invalid.insert(*v);
                        var_mts.remove(v);
                    }
                }
            }
            GeneralStmt::TableSet { table, key, val } => {
                if let GeneralExpr::Var(v) = table {
                    let keep = matches!(key, GeneralExpr::ConstStr(k_id)
                    if var_mts.get(v).and_then(|bk| ctx.classes.get(bk)).is_some_and(|cls| {
                        cls.self_index
                            && !cls.has_custom_index
                            && !cls.has_newindex
                            && !cls.methods.contains_key(k_id)
                            && !cls.consts.contains_key(k_id)
                    }));
                    if !keep {
                        invalid.insert(*v);
                        var_mts.remove(v);
                    }
                } else {
                    invalidate_mt_vars_in_expr(table, ctx, var_mts, invalid);
                }
                invalidate_mt_vars_in_expr(key, ctx, var_mts, invalid);
                invalidate_mt_vars_in_expr(val, ctx, var_mts, invalid);
            }
            GeneralStmt::If { cond, then_body, else_body } => {
                if !matches!(cond, GeneralExpr::Var(_)) {
                    invalidate_mt_vars_in_expr(cond, ctx, var_mts, invalid);
                }
                collect_var_metatables_in_stmts(then_body, ctx, var_mts, invalid);
                collect_var_metatables_in_stmts(else_body, ctx, var_mts, invalid);
            }
            GeneralStmt::While { cond, body } | GeneralStmt::RepeatUntil { body, cond } => {
                if !matches!(cond, GeneralExpr::Var(_)) {
                    invalidate_mt_vars_in_expr(cond, ctx, var_mts, invalid);
                }
                collect_var_metatables_in_stmts(body, ctx, var_mts, invalid);
            }
            GeneralStmt::ForRange { start, end, step, body, .. } => {
                for e in [start, end, step] {
                    invalidate_mt_vars_in_expr(e, ctx, var_mts, invalid);
                }
                collect_var_metatables_in_stmts(body, ctx, var_mts, invalid);
            }
            GeneralStmt::ForIn { iter_arg, body, .. } => {
                invalidate_mt_vars_in_expr(iter_arg, ctx, var_mts, invalid);
                collect_var_metatables_in_stmts(body, ctx, var_mts, invalid);
            }
            GeneralStmt::Return(es) => {
                for e in es {
                    if !matches!(e, GeneralExpr::Var(_)) {
                        invalidate_mt_vars_in_expr(e, ctx, var_mts, invalid);
                    }
                }
            }
            GeneralStmt::TailCall { callee, args } => {
                invalidate_mt_vars_in_expr(callee, ctx, var_mts, invalid);
                for a in args {
                    invalidate_mt_vars_in_expr(a, ctx, var_mts, invalid);
                }
            }
            GeneralStmt::IfPreambleNotHydrated(body) => {
                collect_var_metatables_in_stmts(body, ctx, var_mts, invalid);
            }
            _ => {}
        }
    }
}
