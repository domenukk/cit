//! Non-recursive void helper statement inlining and record-argument constant propagation for
//! Tier-B General Lua 5.4 IR (`boajit::jit::mutator_jit::general::opt::inline`).

use std::collections::{HashMap, HashSet};

use super::upval_demote::stmts_reference_proto;

use super::count_var_writes;
use crate::jit::mutator_jit::general::opt_sra::{
    binding_of_expr, check_non_top_mutations, check_sub_func_upval_mutations, BindingKey,
    SraRecordShape, StaticClassTable,
};
use crate::jit::mutator_jit::general::{
    GeneralAssignTarget, GeneralExpr, GeneralFuncIr, GeneralIrProgram, GeneralStmt,
};

const MAX_VALUE_INLINE_STMTS: usize = 12;
const MAX_VOID_INLINE_STMTS: usize = 16;
const MAX_CALLER_INLINE_BUDGET: usize = 256;

fn remap_inlined_expr(
    expr: &GeneralExpr,
    base_var: u32,
    rec_args: &HashMap<u32, Vec<(GeneralExpr, GeneralExpr)>>,
) -> GeneralExpr {
    match expr {
        GeneralExpr::Var(v) => GeneralExpr::Var(base_var + *v),
        GeneralExpr::TableGet { table, key } => {
            if let (GeneralExpr::Var(v), GeneralExpr::ConstStr(k_id)) = (&**table, &**key) {
                if let Some(items) = rec_args.get(v) {
                    return items
                        .iter()
                        .rfind(|(k, _)| matches!(k, GeneralExpr::ConstStr(id) if *id == *k_id))
                        .map_or(GeneralExpr::Nil, |(_, val)| val.clone());
                }
            }
            GeneralExpr::TableGet {
                table: Box::new(remap_inlined_expr(table, base_var, rec_args)),
                key: Box::new(remap_inlined_expr(key, base_var, rec_args)),
            }
        }
        GeneralExpr::SingleVal(inner) => {
            GeneralExpr::SingleVal(Box::new(remap_inlined_expr(inner, base_var, rec_args)))
        }
        GeneralExpr::Unary { op, expr: inner } => GeneralExpr::Unary {
            op: op.clone(),
            expr: Box::new(remap_inlined_expr(inner, base_var, rec_args)),
        },
        GeneralExpr::Binary { op, lhs, rhs } => GeneralExpr::Binary {
            op: op.clone(),
            lhs: Box::new(remap_inlined_expr(lhs, base_var, rec_args)),
            rhs: Box::new(remap_inlined_expr(rhs, base_var, rec_args)),
        },
        GeneralExpr::TableNew { array_items, map_items } => GeneralExpr::TableNew {
            array_items: array_items
                .iter()
                .map(|e| remap_inlined_expr(e, base_var, rec_args))
                .collect(),
            map_items: map_items
                .iter()
                .map(|(k, v)| {
                    (
                        remap_inlined_expr(k, base_var, rec_args),
                        remap_inlined_expr(v, base_var, rec_args),
                    )
                })
                .collect(),
        },
        GeneralExpr::Call { callee, args } => GeneralExpr::Call {
            callee: Box::new(remap_inlined_expr(callee, base_var, rec_args)),
            args: args.iter().map(|a| remap_inlined_expr(a, base_var, rec_args)).collect(),
        },
        GeneralExpr::BuiltinCall { name, args } => GeneralExpr::BuiltinCall {
            name: name.clone(),
            args: args.iter().map(|a| remap_inlined_expr(a, base_var, rec_args)).collect(),
        },
        other => other.clone(),
    }
}

fn remap_inlined_stmts(
    stmts: &[GeneralStmt],
    base_var: u32,
    rec_args: &HashMap<u32, Vec<(GeneralExpr, GeneralExpr)>>,
    out: &mut Vec<GeneralStmt>,
) {
    for stmt in stmts {
        match stmt {
            GeneralStmt::AssignVar { var, expr } => out.push(GeneralStmt::AssignVar {
                var: base_var + *var,
                expr: remap_inlined_expr(expr, base_var, rec_args),
            }),
            GeneralStmt::AssignUpval { upval, expr } => out.push(GeneralStmt::AssignUpval {
                upval: *upval,
                expr: remap_inlined_expr(expr, base_var, rec_args),
            }),
            GeneralStmt::TableSet { table, key, val } => out.push(GeneralStmt::TableSet {
                table: remap_inlined_expr(table, base_var, rec_args),
                key: remap_inlined_expr(key, base_var, rec_args),
                val: remap_inlined_expr(val, base_var, rec_args),
            }),
            GeneralStmt::MultiAssignCall { call, targets } => {
                let new_targets = targets
                    .iter()
                    .map(|t| match t {
                        GeneralAssignTarget::Var(v) => GeneralAssignTarget::Var(base_var + *v),
                        GeneralAssignTarget::Upval(u) => GeneralAssignTarget::Upval(*u),
                        GeneralAssignTarget::Buf => GeneralAssignTarget::Buf,
                        GeneralAssignTarget::TableField { table_var, key_var } => {
                            GeneralAssignTarget::TableField {
                                table_var: base_var + *table_var,
                                key_var: base_var + *key_var,
                            }
                        }
                        GeneralAssignTarget::Discard => GeneralAssignTarget::Discard,
                    })
                    .collect();
                out.push(GeneralStmt::MultiAssignCall {
                    call: remap_inlined_expr(call, base_var, rec_args),
                    targets: new_targets,
                });
            }
            GeneralStmt::ExprStmt(expr) => {
                out.push(GeneralStmt::ExprStmt(remap_inlined_expr(expr, base_var, rec_args)))
            }
            GeneralStmt::If { cond, then_body, else_body } => {
                let (mut tb, mut eb) = (Vec::new(), Vec::new());
                remap_inlined_stmts(then_body, base_var, rec_args, &mut tb);
                remap_inlined_stmts(else_body, base_var, rec_args, &mut eb);
                out.push(GeneralStmt::If {
                    cond: remap_inlined_expr(cond, base_var, rec_args),
                    then_body: tb,
                    else_body: eb,
                });
            }
            GeneralStmt::While { cond, body } => {
                let mut wb = Vec::new();
                remap_inlined_stmts(body, base_var, rec_args, &mut wb);
                out.push(GeneralStmt::While {
                    cond: remap_inlined_expr(cond, base_var, rec_args),
                    body: wb,
                });
            }
            GeneralStmt::RepeatUntil { body, cond } => {
                let mut rb = Vec::new();
                remap_inlined_stmts(body, base_var, rec_args, &mut rb);
                out.push(GeneralStmt::RepeatUntil {
                    body: rb,
                    cond: remap_inlined_expr(cond, base_var, rec_args),
                });
            }
            GeneralStmt::ForRange { loop_var, start, end, step, body } => {
                let mut fb = Vec::new();
                remap_inlined_stmts(body, base_var, rec_args, &mut fb);
                out.push(GeneralStmt::ForRange {
                    loop_var: base_var + *loop_var,
                    start: remap_inlined_expr(start, base_var, rec_args),
                    end: remap_inlined_expr(end, base_var, rec_args),
                    step: remap_inlined_expr(step, base_var, rec_args),
                    body: fb,
                });
            }
            GeneralStmt::ClearVar(v) => out.push(GeneralStmt::ClearVar(base_var + *v)),
            GeneralStmt::SetLine(_) => {}
            GeneralStmt::SetDiag(h) => out.push(GeneralStmt::SetDiag(*h)),
            _ => {}
        }
    }
}

pub(crate) fn expr_references_binding(
    expr: &GeneralExpr,
    target_bk: BindingKey,
    target_pid: u32,
) -> bool {
    // Only upvalue bindings are shared across caller/callee scopes; a callee's local `Var(n)`
    // is in a disjoint variable namespace from the caller's `BindingKey::Var(n)`.
    if matches!(target_bk, BindingKey::Upval(_)) && binding_of_expr(expr) == Some(target_bk) {
        return true;
    }
    match expr {
        GeneralExpr::ClosureNew { proto_id } => *proto_id == target_pid,
        GeneralExpr::SingleVal(inner) | GeneralExpr::Unary { expr: inner, .. } => {
            expr_references_binding(inner, target_bk, target_pid)
        }
        GeneralExpr::Binary { lhs, rhs, .. } => {
            expr_references_binding(lhs, target_bk, target_pid)
                || expr_references_binding(rhs, target_bk, target_pid)
        }
        GeneralExpr::TableNew { array_items, map_items } => {
            array_items.iter().any(|e| expr_references_binding(e, target_bk, target_pid))
                || map_items.iter().any(|(k, v)| {
                    expr_references_binding(k, target_bk, target_pid)
                        || expr_references_binding(v, target_bk, target_pid)
                })
        }
        GeneralExpr::TableGet { table, key } => {
            expr_references_binding(table, target_bk, target_pid)
                || expr_references_binding(key, target_bk, target_pid)
        }
        GeneralExpr::Call { callee, args } => {
            expr_references_binding(callee, target_bk, target_pid)
                || args.iter().any(|a| expr_references_binding(a, target_bk, target_pid))
        }
        GeneralExpr::BuiltinCall { args, .. } => {
            args.iter().any(|a| expr_references_binding(a, target_bk, target_pid))
        }
        _ => false,
    }
}

fn stmts_only_read_record_param(stmts: &[GeneralStmt], target_var: u32) -> bool {
    let expr_ok = |e: &GeneralExpr| -> bool {
        fn check_e(e: &GeneralExpr, tv: u32) -> bool {
            match e {
                GeneralExpr::Var(v) => *v != tv,
                GeneralExpr::TableGet { table, key } => {
                    if matches!(&**table, GeneralExpr::Var(v) if *v == tv) {
                        matches!(**key, GeneralExpr::ConstStr(_)) && check_e(key, tv)
                    } else {
                        check_e(table, tv) && check_e(key, tv)
                    }
                }
                GeneralExpr::SingleVal(inner) | GeneralExpr::Unary { expr: inner, .. } => {
                    check_e(inner, tv)
                }
                GeneralExpr::Binary { lhs, rhs, .. } => check_e(lhs, tv) && check_e(rhs, tv),
                GeneralExpr::TableNew { array_items, map_items } => {
                    array_items.iter().all(|x| check_e(x, tv))
                        && map_items.iter().all(|(k, v)| check_e(k, tv) && check_e(v, tv))
                }
                GeneralExpr::Call { callee, args } => {
                    check_e(callee, tv) && args.iter().all(|a| check_e(a, tv))
                }
                GeneralExpr::BuiltinCall { args, .. } => args.iter().all(|a| check_e(a, tv)),
                _ => true,
            }
        }
        check_e(e, target_var)
    };
    stmts.iter().all(|s| match s {
        GeneralStmt::AssignVar { var, expr } => *var != target_var && expr_ok(expr),
        GeneralStmt::AssignUpval { expr, .. }
        | GeneralStmt::AssignBuf { expr }
        | GeneralStmt::ExprStmt(expr) => expr_ok(expr),
        GeneralStmt::TableSet { table, key, val } => {
            !matches!(table, GeneralExpr::Var(v) if *v == target_var)
                && expr_ok(table)
                && expr_ok(key)
                && expr_ok(val)
        }
        GeneralStmt::If { cond, then_body, else_body } => {
            expr_ok(cond)
                && stmts_only_read_record_param(then_body, target_var)
                && stmts_only_read_record_param(else_body, target_var)
        }
        GeneralStmt::ForRange { loop_var, start, end, step, body } => {
            *loop_var != target_var
                && expr_ok(start)
                && expr_ok(end)
                && expr_ok(step)
                && stmts_only_read_record_param(body, target_var)
        }
        GeneralStmt::SetLine(_) | GeneralStmt::SetDiag(_) | GeneralStmt::ClearVar(_) => true,
        _ => false,
    })
}

fn is_immutable_record_field_val(expr: &GeneralExpr) -> bool {
    matches!(
        expr,
        GeneralExpr::Nil
            | GeneralExpr::Bool(_)
            | GeneralExpr::Int(_)
            | GeneralExpr::FloatBits(_)
            | GeneralExpr::ConstStr(_)
            | GeneralExpr::GetMaxSize
    )
}

fn can_inline_void_stmts(
    stmts: &[GeneralStmt],
    target_bk: Option<BindingKey>,
    target_pid: u32,
) -> bool {
    let refs = |e: &GeneralExpr| match target_bk {
        Some(bk) => expr_references_binding(e, bk, target_pid),
        None => stmts_reference_proto(&[GeneralStmt::ExprStmt(e.clone())], target_pid),
    };
    stmts.iter().all(|s| match s {
        GeneralStmt::AssignVar { expr, .. }
        | GeneralStmt::AssignUpval { expr, .. }
        | GeneralStmt::ExprStmt(expr) => !refs(expr),
        GeneralStmt::MultiAssignCall { call, .. } => !refs(call),
        GeneralStmt::TableSet { table, key, val } => !refs(table) && !refs(key) && !refs(val),
        GeneralStmt::If { cond, then_body, else_body } => {
            !refs(cond)
                && can_inline_void_stmts(then_body, target_bk, target_pid)
                && can_inline_void_stmts(else_body, target_bk, target_pid)
        }
        GeneralStmt::While { cond, body } | GeneralStmt::RepeatUntil { body, cond } => {
            !refs(cond) && can_inline_void_stmts(body, target_bk, target_pid)
        }
        GeneralStmt::ForRange { start, end, step, body, .. } => {
            !refs(start)
                && !refs(end)
                && !refs(step)
                && can_inline_void_stmts(body, target_bk, target_pid)
        }
        GeneralStmt::SetLine(_) | GeneralStmt::SetDiag(_) | GeneralStmt::ClearVar(_) => true,
        _ => false,
    })
}

fn count_total_stmts(stmts: &[GeneralStmt]) -> usize {
    stmts
        .iter()
        .map(|s| match s {
            GeneralStmt::If { then_body, else_body, .. } => {
                1 + count_total_stmts(then_body) + count_total_stmts(else_body)
            }
            GeneralStmt::While { body, .. }
            | GeneralStmt::RepeatUntil { body, .. }
            | GeneralStmt::ForRange { body, .. }
            | GeneralStmt::ForIn { body, .. }
            | GeneralStmt::IfPreambleNotHydrated(body) => 1 + count_total_stmts(body),
            GeneralStmt::SetLine(_) | GeneralStmt::SetDiag(_) | GeneralStmt::ClearVar(_) => 0,
            _ => 1,
        })
        .sum()
}

fn sub_has_any_call(stmts: &[GeneralStmt]) -> bool {
    fn expr_calls(e: &GeneralExpr) -> bool {
        match e {
            GeneralExpr::Call { .. } => true,
            GeneralExpr::SingleVal(i) | GeneralExpr::Unary { expr: i, .. } => expr_calls(i),
            GeneralExpr::Binary { lhs, rhs, .. }
            | GeneralExpr::TableGet { table: lhs, key: rhs } => expr_calls(lhs) || expr_calls(rhs),
            GeneralExpr::TableNew { array_items, map_items } => {
                array_items.iter().any(expr_calls)
                    || map_items.iter().any(|(k, v)| expr_calls(k) || expr_calls(v))
            }
            GeneralExpr::BuiltinCall { name, args } => {
                matches!(
                    name.as_str(),
                    "pcall"
                        | "xpcall"
                        | "coroutine.resume"
                        | "coroutine.wrap"
                        | "error"
                        | "assert"
                        | "debug.getinfo"
                        | "debug.traceback"
                        | "debug.getlocal"
                        | "debug.setlocal"
                        | "debug.sethook"
                        | "debug.gethook"
                        | "collectgarbage"
                        | "__cit.tbc_mark"
                ) || args.iter().any(expr_calls)
            }
            _ => false,
        }
    }
    stmts.iter().any(|s| match s {
        GeneralStmt::AssignVar { expr, .. }
        | GeneralStmt::AssignUpval { expr, .. }
        | GeneralStmt::AssignBuf { expr }
        | GeneralStmt::ExprStmt(expr)
        | GeneralStmt::MultiAssignCall { call: expr, .. } => expr_calls(expr),
        GeneralStmt::TableSet { table, key, val } => {
            expr_calls(table) || expr_calls(key) || expr_calls(val)
        }
        GeneralStmt::If { cond, then_body, else_body } => {
            expr_calls(cond) || sub_has_any_call(then_body) || sub_has_any_call(else_body)
        }
        GeneralStmt::While { cond, body } | GeneralStmt::RepeatUntil { body, cond } => {
            expr_calls(cond) || sub_has_any_call(body)
        }
        GeneralStmt::ForRange { start, end, step, body, .. } => {
            expr_calls(start) || expr_calls(end) || expr_calls(step) || sub_has_any_call(body)
        }
        GeneralStmt::Return(es) => es.iter().any(expr_calls),
        GeneralStmt::SetLine(_) | GeneralStmt::SetDiag(_) | GeneralStmt::ClearVar(_) => false,
        _ => true,
    })
}

fn collect_top_closure_decls(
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
                collect_top_closure_decls(
                    init_stmts,
                    num_persistent_upvalues,
                    fn_bindings,
                    invalid,
                );
            }
            _ => {}
        }
    }
}

pub(crate) fn collect_func_closure_bindings(
    func: &GeneralFuncIr,
    num_persistent_upvalues: u32,
    all_sub_funcs: &[GeneralFuncIr],
    inherited_upval_fns: &HashMap<BindingKey, u32>,
) -> HashMap<BindingKey, u32> {
    let mut fn_bindings: HashMap<BindingKey, u32> = inherited_upval_fns.clone();
    let mut invalid: HashSet<BindingKey> = HashSet::new();
    for &pv in &func.param_vars {
        invalid.insert(BindingKey::Var(pv));
    }
    for &(_, pu) in &func.param_upvals {
        invalid.insert(BindingKey::Upval(pu));
    }
    collect_top_closure_decls(&func.stmts, num_persistent_upvalues, &mut fn_bindings, &mut invalid);
    check_non_top_mutations(&func.stmts, false, &mut invalid);
    for sub in all_sub_funcs {
        check_sub_func_upval_mutations(&sub.stmts, &mut invalid);
        for &u in sub.local_upvals.iter().chain(sub.param_upvals.iter().map(|(_, u)| u)) {
            invalid.insert(BindingKey::Upval(u));
        }
    }
    fn_bindings.retain(|bk, _| !invalid.contains(bk));
    disqualify_escaped_capturing_closures(func, all_sub_funcs, &mut fn_bindings);
    fn_bindings
}

pub(super) fn resolve_inline_callee(
    callee: &GeneralExpr,
    fn_bindings: &HashMap<BindingKey, u32>,
    caller_pid: Option<u32>,
) -> Option<(Option<BindingKey>, u32)> {
    let (bk_opt, pid) = match callee {
        GeneralExpr::ClosureNew { proto_id } => (None, *proto_id),
        _ => {
            let bk = binding_of_expr(callee)?;
            let &pid = fn_bindings.get(&bk)?;
            (Some(bk), pid)
        }
    };
    if caller_pid == Some(pid) {
        return None;
    }
    Some((bk_opt, pid))
}

fn emit_inlined_param_binds(
    sub: &GeneralFuncIr,
    args: &[GeneralExpr],
    base_var: u32,
    new_stmts: &mut Vec<GeneralStmt>,
) -> HashMap<u32, Vec<(GeneralExpr, GeneralExpr)>> {
    let mut rec_args = HashMap::new();
    for (&p_var, arg) in sub.param_vars.iter().zip(args.iter()) {
        if count_var_writes(&sub.stmts, p_var) == 0
            && stmts_only_read_record_param(&sub.stmts, p_var)
        {
            if let GeneralExpr::TableNew { array_items, map_items } = arg {
                if array_items.is_empty()
                    && map_items.iter().all(|(k, v)| {
                        matches!(k, GeneralExpr::ConstStr(_)) && is_immutable_record_field_val(v)
                    })
                {
                    rec_args.insert(p_var, map_items.clone());
                }
            }
        }
        new_stmts.push(GeneralStmt::AssignVar { var: base_var + p_var, expr: arg.clone() });
    }
    rec_args
}

#[derive(Clone, Copy)]
struct InlineEnv<'a> {
    fn_bindings: &'a HashMap<BindingKey, u32>,
    sub_funcs: &'a [GeneralFuncIr],
    caller_pid: Option<u32>,
}

fn try_inline_value_call(
    callee: &GeneralExpr,
    args: &[GeneralExpr],
    num_vars: &mut u32,
    budget: &mut usize,
    env: InlineEnv<'_>,
    out: &mut Vec<GeneralStmt>,
) -> Option<GeneralExpr> {
    let (bk_opt, pid) = resolve_inline_callee(callee, env.fn_bindings, env.caller_pid)?;
    let sub = env.sub_funcs.get(pid as usize)?;
    let mut trimmed_end = sub.stmts.len();
    while trimmed_end > 0
        && matches!(
            sub.stmts[trimmed_end - 1],
            GeneralStmt::ClearVar(_) | GeneralStmt::SetLine(_) | GeneralStmt::SetDiag(_)
        )
    {
        trimmed_end -= 1;
    }
    let (GeneralStmt::Return(rets), prefix) = sub.stmts[..trimmed_end].split_last()? else {
        return None;
    };
    if rets.len() != 1 {
        return None;
    }
    let sub_cost = count_total_stmts(&sub.stmts);
    let ret_ok = match bk_opt {
        Some(bk) => !expr_references_binding(&rets[0], bk, pid),
        None => !stmts_reference_proto(&[GeneralStmt::ExprStmt(rets[0].clone())], pid),
    };
    if sub.is_vararg
        || !sub.local_upvals.is_empty()
        || !sub.param_upvals.is_empty()
        || sub.num_labels != 0
        || sub.param_vars.len() != args.len()
        || sub_cost > MAX_VALUE_INLINE_STMTS
        || sub_has_any_call(&sub.stmts)
        || !ret_ok
        || !can_inline_void_stmts(prefix, bk_opt, pid)
    {
        return None;
    }
    let base_var = *num_vars;
    *num_vars += sub.num_vars;
    *budget += sub_cost;
    let rec_args = emit_inlined_param_binds(sub, args, base_var, out);
    remap_inlined_stmts(prefix, base_var, &rec_args, out);
    Some(remap_inlined_expr(&rets[0], base_var, &rec_args))
}

fn try_inline_void_call(
    callee: &GeneralExpr,
    args: &[GeneralExpr],
    num_vars: &mut u32,
    budget: &mut usize,
    env: InlineEnv<'_>,
    out: &mut Vec<GeneralStmt>,
) -> bool {
    let Some((bk_opt, pid)) = resolve_inline_callee(callee, env.fn_bindings, env.caller_pid) else {
        return false;
    };
    let Some(sub) = env.sub_funcs.get(pid as usize) else {
        return false;
    };
    let sub_cost = count_total_stmts(&sub.stmts);
    if sub.is_vararg
        || !sub.local_upvals.is_empty()
        || !sub.param_upvals.is_empty()
        || sub.num_labels != 0
        || sub.param_vars.len() != args.len()
        || sub.stmts.is_empty()
        || sub_cost > MAX_VOID_INLINE_STMTS
        || sub_has_any_call(&sub.stmts)
        || !can_inline_void_stmts(&sub.stmts, bk_opt, pid)
    {
        return false;
    }
    let base_var = *num_vars;
    *num_vars += sub.num_vars;
    *budget += sub_cost;
    let rec_args = emit_inlined_param_binds(sub, args, base_var, out);
    remap_inlined_stmts(&sub.stmts, base_var, &rec_args, out);
    true
}

fn try_inline_helper_stmt(
    stmt: &GeneralStmt,
    num_vars: &mut u32,
    budget: &mut usize,
    fn_bindings: &HashMap<BindingKey, u32>,
    sub_funcs: &[GeneralFuncIr],
    caller_pid: Option<u32>,
    out: &mut Vec<GeneralStmt>,
) -> bool {
    if *budget >= MAX_CALLER_INLINE_BUDGET {
        return false;
    }
    let env = InlineEnv { fn_bindings, sub_funcs, caller_pid };
    let tail_multi = |args: &[GeneralExpr]| {
        args.last().is_some_and(|e| {
            matches!(
                e,
                GeneralExpr::VarargFirst
                    | GeneralExpr::Call { .. }
                    | GeneralExpr::BuiltinCall { .. }
            )
        })
    };
    match stmt {
        GeneralStmt::ExprStmt(GeneralExpr::Call { callee, args }) if !tail_multi(args) => {
            try_inline_void_call(callee, args, num_vars, budget, env, out)
        }
        GeneralStmt::AssignVar { var: dst_var, expr: GeneralExpr::Call { callee, args } }
            if !tail_multi(args) =>
        {
            let Some(ret_e) = try_inline_value_call(callee, args, num_vars, budget, env, out)
            else {
                return false;
            };
            out.push(GeneralStmt::AssignVar { var: *dst_var, expr: ret_e });
            true
        }
        GeneralStmt::TableSet {
            table: GeneralExpr::Var(tv),
            key,
            val: GeneralExpr::Call { callee, args },
        } if !tail_multi(args) => {
            let key_atom = matches!(
                key,
                GeneralExpr::Int(_) | GeneralExpr::ConstStr(_) | GeneralExpr::Bool(_)
            );
            let mut staged = Vec::new();
            let mut next_nv = *num_vars;
            let eff_key = if key_atom {
                key.clone()
            } else {
                let kv = next_nv;
                next_nv += 1;
                staged.push(GeneralStmt::AssignVar { var: kv, expr: key.clone() });
                GeneralExpr::Var(kv)
            };
            let Some(ret_e) =
                try_inline_value_call(callee, args, &mut next_nv, budget, env, &mut staged)
            else {
                return false;
            };
            *num_vars = next_nv;
            out.extend(staged);
            out.push(GeneralStmt::TableSet {
                table: GeneralExpr::Var(*tv),
                key: eff_key,
                val: ret_e,
            });
            true
        }
        _ => false,
    }
}

fn rewrite_calls_in_stmts(
    stmts: Vec<GeneralStmt>,
    num_vars: &mut u32,
    budget: &mut usize,
    fn_bindings: &HashMap<BindingKey, u32>,
    sub_funcs: &[GeneralFuncIr],
    caller_pid: Option<u32>,
) -> Vec<GeneralStmt> {
    let mut out = Vec::with_capacity(stmts.len());
    for stmt in stmts {
        match stmt {
            GeneralStmt::If { cond, then_body, else_body } => {
                let tb = rewrite_calls_in_stmts(
                    then_body,
                    num_vars,
                    budget,
                    fn_bindings,
                    sub_funcs,
                    caller_pid,
                );
                let eb = rewrite_calls_in_stmts(
                    else_body,
                    num_vars,
                    budget,
                    fn_bindings,
                    sub_funcs,
                    caller_pid,
                );
                out.push(GeneralStmt::If { cond, then_body: tb, else_body: eb });
            }
            GeneralStmt::While { cond, body } => {
                let wb = rewrite_calls_in_stmts(
                    body,
                    num_vars,
                    budget,
                    fn_bindings,
                    sub_funcs,
                    caller_pid,
                );
                out.push(GeneralStmt::While { cond, body: wb });
            }
            GeneralStmt::RepeatUntil { body, cond } => {
                let rb = rewrite_calls_in_stmts(
                    body,
                    num_vars,
                    budget,
                    fn_bindings,
                    sub_funcs,
                    caller_pid,
                );
                out.push(GeneralStmt::RepeatUntil { body: rb, cond });
            }
            GeneralStmt::ForRange { loop_var, start, end, step, body } => {
                let fb = rewrite_calls_in_stmts(
                    body,
                    num_vars,
                    budget,
                    fn_bindings,
                    sub_funcs,
                    caller_pid,
                );
                out.push(GeneralStmt::ForRange { loop_var, start, end, step, body: fb });
            }
            other => {
                if !try_inline_helper_stmt(
                    &other,
                    num_vars,
                    budget,
                    fn_bindings,
                    sub_funcs,
                    caller_pid,
                    &mut out,
                ) {
                    out.push(other);
                }
            }
        }
    }
    out
}

pub(crate) fn inline_helper_calls(prog: &mut GeneralIrProgram) {
    if prog.sub_funcs.is_empty() {
        return;
    }
    let empty_inherited = HashMap::new();
    let init_bindings = collect_func_closure_bindings(
        &prog.main_func,
        prog.num_persistent_upvalues,
        &prog.sub_funcs,
        &empty_inherited,
    );
    let main_bindings = if super::upval_demote::inline_top_closure_factories(prog, &init_bindings) {
        collect_func_closure_bindings(
            &prog.main_func,
            prog.num_persistent_upvalues,
            &prog.sub_funcs,
            &empty_inherited,
        )
    } else {
        init_bindings
    };
    let shared_upval_fns: HashMap<BindingKey, u32> = main_bindings
        .iter()
        .filter(|(k, _)| matches!(k, BindingKey::Upval(_)))
        .map(|(&k, &v)| (k, v))
        .collect();
    let mut main_budget = count_total_stmts(&prog.main_func.stmts);
    let old = std::mem::take(&mut prog.main_func.stmts);
    prog.main_func.stmts = rewrite_calls_in_stmts(
        old,
        &mut prog.main_func.num_vars,
        &mut main_budget,
        &main_bindings,
        &prog.sub_funcs,
        None,
    );
    let snapshot_subs = prog.sub_funcs.clone();
    for idx in 0..prog.sub_funcs.len() {
        let sub_bindings = collect_func_closure_bindings(
            &prog.sub_funcs[idx],
            prog.num_persistent_upvalues,
            &snapshot_subs,
            &shared_upval_fns,
        );
        let mut sub_budget = count_total_stmts(&prog.sub_funcs[idx].stmts);
        let old = std::mem::take(&mut prog.sub_funcs[idx].stmts);
        let mut nv = prog.sub_funcs[idx].num_vars;
        prog.sub_funcs[idx].stmts = rewrite_calls_in_stmts(
            old,
            &mut nv,
            &mut sub_budget,
            &sub_bindings,
            &snapshot_subs,
            Some(idx as u32),
        );
        prog.sub_funcs[idx].num_vars = nv;
    }
}

fn rewrite_expr_for_sra(
    expr: GeneralExpr,
    shapes: &HashMap<u32, SraRecordShape>,
    field_vars: &HashMap<(u32, u32), u32>,
) -> GeneralExpr {
    match expr {
        GeneralExpr::TableGet { table, key } => {
            if let (GeneralExpr::Var(v), GeneralExpr::ConstStr(k_id)) = (&*table, &*key) {
                if let Some(&fv) = field_vars.get(&(*v, *k_id)) {
                    return GeneralExpr::Var(fv);
                }
                if shapes.get(v).is_some_and(|sh| sh.plain_no_mt) {
                    return GeneralExpr::Nil;
                }
            }
            GeneralExpr::TableGet {
                table: Box::new(rewrite_expr_for_sra(*table, shapes, field_vars)),
                key: Box::new(rewrite_expr_for_sra(*key, shapes, field_vars)),
            }
        }
        GeneralExpr::SingleVal(inner) => {
            GeneralExpr::SingleVal(Box::new(rewrite_expr_for_sra(*inner, shapes, field_vars)))
        }
        GeneralExpr::Unary { op, expr: inner } => GeneralExpr::Unary {
            op,
            expr: Box::new(rewrite_expr_for_sra(*inner, shapes, field_vars)),
        },
        GeneralExpr::Binary { op, lhs, rhs } => GeneralExpr::Binary {
            op,
            lhs: Box::new(rewrite_expr_for_sra(*lhs, shapes, field_vars)),
            rhs: Box::new(rewrite_expr_for_sra(*rhs, shapes, field_vars)),
        },
        GeneralExpr::TableNew { array_items, map_items } => GeneralExpr::TableNew {
            array_items: array_items
                .into_iter()
                .map(|e| rewrite_expr_for_sra(e, shapes, field_vars))
                .collect(),
            map_items: map_items
                .into_iter()
                .map(|(k, v)| {
                    (
                        rewrite_expr_for_sra(k, shapes, field_vars),
                        rewrite_expr_for_sra(v, shapes, field_vars),
                    )
                })
                .collect(),
        },
        GeneralExpr::Call { callee, args } => GeneralExpr::Call {
            callee: Box::new(rewrite_expr_for_sra(*callee, shapes, field_vars)),
            args: args.into_iter().map(|a| rewrite_expr_for_sra(a, shapes, field_vars)).collect(),
        },
        GeneralExpr::BuiltinCall { name, args } => GeneralExpr::BuiltinCall {
            name,
            args: args.into_iter().map(|a| rewrite_expr_for_sra(a, shapes, field_vars)).collect(),
        },
        other => other,
    }
}

fn emit_sra_record_assign(
    var: u32,
    expr: &GeneralExpr,
    shapes: &HashMap<u32, SraRecordShape>,
    field_vars: &HashMap<(u32, u32), u32>,
    tmp_vars: &HashMap<(u32, u32), u32>,
    classes: &HashMap<BindingKey, StaticClassTable>,
    out: &mut Vec<GeneralStmt>,
) {
    use super::super::opt_sra::extract_sra_record_map;
    let Some(map_items) = extract_sra_record_map(expr, classes) else {
        return;
    };
    let sh = &shapes[&var];
    let mut present = Vec::with_capacity(map_items.len());
    for (k, v) in map_items {
        if let GeneralExpr::ConstStr(k_id) = k {
            let (tv, fv) = (tmp_vars[&(var, *k_id)], field_vars[&(var, *k_id)]);
            out.push(GeneralStmt::AssignVar {
                var: tv,
                expr: rewrite_expr_for_sra(v.clone(), shapes, field_vars),
            });
            present.push((*k_id, fv, tv));
        }
    }
    for &(_, fv, tv) in &present {
        out.push(GeneralStmt::AssignVar { var: fv, expr: GeneralExpr::Var(tv) });
    }
    if sh.plain_no_mt && present.len() < sh.keys.len() {
        for &k_id in &sh.keys {
            if !present.iter().any(|(pk, _, _)| *pk == k_id) {
                out.push(GeneralStmt::AssignVar {
                    var: field_vars[&(var, k_id)],
                    expr: GeneralExpr::Nil,
                });
            }
        }
    }
}

pub(crate) fn rewrite_stmts_for_sra(
    stmts: Vec<GeneralStmt>,
    shapes: &HashMap<u32, SraRecordShape>,
    field_vars: &HashMap<(u32, u32), u32>,
    tmp_vars: &HashMap<(u32, u32), u32>,
    classes: &HashMap<BindingKey, StaticClassTable>,
) -> Vec<GeneralStmt> {
    let mut out = Vec::with_capacity(stmts.len());
    for stmt in stmts {
        match stmt {
            GeneralStmt::AssignVar { var, expr } if shapes.contains_key(&var) => {
                emit_sra_record_assign(var, &expr, shapes, field_vars, tmp_vars, classes, &mut out);
            }
            GeneralStmt::TableSet {
                table: GeneralExpr::Var(var),
                key: GeneralExpr::ConstStr(k_id),
                val,
            } if shapes.contains_key(&var) => {
                if let Some(&fv) = field_vars.get(&(var, k_id)) {
                    out.push(GeneralStmt::AssignVar {
                        var: fv,
                        expr: rewrite_expr_for_sra(val, shapes, field_vars),
                    });
                }
            }
            GeneralStmt::AssignVar { var, expr } => out.push(GeneralStmt::AssignVar {
                var,
                expr: rewrite_expr_for_sra(expr, shapes, field_vars),
            }),
            GeneralStmt::AssignUpval { upval, expr } => out.push(GeneralStmt::AssignUpval {
                upval,
                expr: rewrite_expr_for_sra(expr, shapes, field_vars),
            }),
            GeneralStmt::AssignBuf { expr } => out.push(GeneralStmt::AssignBuf {
                expr: rewrite_expr_for_sra(expr, shapes, field_vars),
            }),
            GeneralStmt::ExprStmt(expr) => {
                out.push(GeneralStmt::ExprStmt(rewrite_expr_for_sra(expr, shapes, field_vars)))
            }
            GeneralStmt::TableSet { table, key, val } => out.push(GeneralStmt::TableSet {
                table: rewrite_expr_for_sra(table, shapes, field_vars),
                key: rewrite_expr_for_sra(key, shapes, field_vars),
                val: rewrite_expr_for_sra(val, shapes, field_vars),
            }),
            GeneralStmt::MultiAssignCall { call, targets } => {
                out.push(GeneralStmt::MultiAssignCall {
                    call: rewrite_expr_for_sra(call, shapes, field_vars),
                    targets,
                })
            }
            GeneralStmt::If { cond, then_body, else_body } => out.push(GeneralStmt::If {
                cond: rewrite_expr_for_sra(cond, shapes, field_vars),
                then_body: rewrite_stmts_for_sra(then_body, shapes, field_vars, tmp_vars, classes),
                else_body: rewrite_stmts_for_sra(else_body, shapes, field_vars, tmp_vars, classes),
            }),
            GeneralStmt::While { cond, body } => out.push(GeneralStmt::While {
                cond: rewrite_expr_for_sra(cond, shapes, field_vars),
                body: rewrite_stmts_for_sra(body, shapes, field_vars, tmp_vars, classes),
            }),
            GeneralStmt::RepeatUntil { body, cond } => out.push(GeneralStmt::RepeatUntil {
                body: rewrite_stmts_for_sra(body, shapes, field_vars, tmp_vars, classes),
                cond: rewrite_expr_for_sra(cond, shapes, field_vars),
            }),
            GeneralStmt::ForRange { loop_var, start, end, step, body } => {
                out.push(GeneralStmt::ForRange {
                    loop_var,
                    start: rewrite_expr_for_sra(start, shapes, field_vars),
                    end: rewrite_expr_for_sra(end, shapes, field_vars),
                    step: rewrite_expr_for_sra(step, shapes, field_vars),
                    body: rewrite_stmts_for_sra(body, shapes, field_vars, tmp_vars, classes),
                })
            }
            GeneralStmt::ForIn { key_var, val_vars, closer_var, iter_kind, iter_arg, body } => out
                .push(GeneralStmt::ForIn {
                    key_var,
                    val_vars,
                    closer_var,
                    iter_kind,
                    iter_arg: rewrite_expr_for_sra(iter_arg, shapes, field_vars),
                    body: rewrite_stmts_for_sra(body, shapes, field_vars, tmp_vars, classes),
                }),
            GeneralStmt::Return(exprs) => out.push(GeneralStmt::Return(
                exprs.into_iter().map(|e| rewrite_expr_for_sra(e, shapes, field_vars)).collect(),
            )),
            GeneralStmt::TailCall { callee, args } => out.push(GeneralStmt::TailCall {
                callee: rewrite_expr_for_sra(callee, shapes, field_vars),
                args: args
                    .into_iter()
                    .map(|e| rewrite_expr_for_sra(e, shapes, field_vars))
                    .collect(),
            }),
            GeneralStmt::IfPreambleNotHydrated(body) => {
                out.push(GeneralStmt::IfPreambleNotHydrated(rewrite_stmts_for_sra(
                    body, shapes, field_vars, tmp_vars, classes,
                )))
            }
            other => out.push(other),
        }
    }
    out
}

fn count_var_reads_in_stmts(stmts: &[GeneralStmt], target: u32) -> usize {
    use super::super::opt_sra::count_var_uses_in_expr;
    stmts
        .iter()
        .map(|s| match s {
            GeneralStmt::AssignVar { expr, .. }
            | GeneralStmt::AssignUpval { expr, .. }
            | GeneralStmt::AssignBuf { expr }
            | GeneralStmt::ExprStmt(expr)
            | GeneralStmt::MultiAssignCall { call: expr, .. } => {
                count_var_uses_in_expr(expr, target)
            }
            GeneralStmt::TableSet { table, key, val } => {
                count_var_uses_in_expr(table, target)
                    + count_var_uses_in_expr(key, target)
                    + count_var_uses_in_expr(val, target)
            }
            GeneralStmt::If { cond, then_body, else_body } => {
                count_var_uses_in_expr(cond, target)
                    + count_var_reads_in_stmts(then_body, target)
                    + count_var_reads_in_stmts(else_body, target)
            }
            GeneralStmt::While { cond, body } | GeneralStmt::RepeatUntil { body, cond } => {
                count_var_uses_in_expr(cond, target) + count_var_reads_in_stmts(body, target)
            }
            GeneralStmt::ForRange { start, end, step, body, .. } => {
                count_var_uses_in_expr(start, target)
                    + count_var_uses_in_expr(end, target)
                    + count_var_uses_in_expr(step, target)
                    + count_var_reads_in_stmts(body, target)
            }
            GeneralStmt::ForIn { iter_arg, body, .. } => {
                count_var_uses_in_expr(iter_arg, target) + count_var_reads_in_stmts(body, target)
            }
            GeneralStmt::Return(es) => es.iter().map(|e| count_var_uses_in_expr(e, target)).sum(),
            GeneralStmt::TailCall { callee, args } => {
                count_var_uses_in_expr(callee, target)
                    + args.iter().map(|e| count_var_uses_in_expr(e, target)).sum::<usize>()
            }
            GeneralStmt::IfPreambleNotHydrated(body) => count_var_reads_in_stmts(body, target),
            GeneralStmt::CloseVar(v) => usize::from(*v == target),
            _ => 0,
        })
        .sum()
}

pub(crate) fn collect_valid_block_copy_aliases(
    root_stmts: &[GeneralStmt],
    block_stmts: &[GeneralStmt],
    copy_src: &HashMap<u32, u32>,
    valid: &mut HashSet<u32>,
) {
    collect_valid_block_copy_aliases_inner(root_stmts, block_stmts, None, copy_src, valid);
}

fn collect_valid_block_copy_aliases_inner(
    root_stmts: &[GeneralStmt],
    block_stmts: &[GeneralStmt],
    enclosing_loop: Option<&[GeneralStmt]>,
    copy_src: &HashMap<u32, u32>,
    valid: &mut HashSet<u32>,
) {
    for (idx, s) in block_stmts.iter().enumerate() {
        match s {
            GeneralStmt::AssignVar { var, expr: GeneralExpr::Var(src) }
                if copy_src.contains_key(var) =>
            {
                let tail = &block_stmts[idx + 1..];
                let loop_safe =
                    enclosing_loop.is_none_or(|lp| super::count_var_writes(lp, *src) == 0);
                if loop_safe
                    && super::count_var_writes(tail, *src) == 0
                    && count_var_reads_in_stmts(root_stmts, *var)
                        == count_var_reads_in_stmts(tail, *var)
                {
                    valid.insert(*var);
                }
            }
            GeneralStmt::If { then_body, else_body, .. } => {
                collect_valid_block_copy_aliases_inner(
                    root_stmts,
                    then_body,
                    enclosing_loop,
                    copy_src,
                    valid,
                );
                collect_valid_block_copy_aliases_inner(
                    root_stmts,
                    else_body,
                    enclosing_loop,
                    copy_src,
                    valid,
                );
            }
            GeneralStmt::While { body, .. }
            | GeneralStmt::RepeatUntil { body, .. }
            | GeneralStmt::ForRange { body, .. }
            | GeneralStmt::ForIn { body, .. } => {
                let lp = enclosing_loop.or(Some(std::slice::from_ref(s)));
                collect_valid_block_copy_aliases_inner(root_stmts, body, lp, copy_src, valid);
            }
            GeneralStmt::IfPreambleNotHydrated(body) => {
                collect_valid_block_copy_aliases_inner(
                    root_stmts,
                    body,
                    enclosing_loop,
                    copy_src,
                    valid,
                );
            }
            _ => {}
        }
    }
}

/// Disqualify any closure binding that captures external upvalues AND escapes as a non-callee
/// value, so `debug.upvaluejoin` mutations on that closure are never bypassed by inlining.
fn disqualify_escaped_capturing_closures(
    func: &GeneralFuncIr,
    all_sub_funcs: &[GeneralFuncIr],
    fn_bindings: &mut HashMap<BindingKey, u32>,
) {
    if fn_bindings.is_empty() {
        return;
    }
    let capturing: HashSet<u32> = fn_bindings
        .values()
        .copied()
        .filter(|&pid| {
            let mut visited = HashSet::new();
            !super::upval_demote::collect_external_upvals_of_proto(pid, all_sub_funcs, &mut visited)
                .is_empty()
        })
        .collect();
    if capturing.is_empty() {
        return;
    }
    let mut escaped = HashSet::new();
    super::upval_demote::mark_non_callee_escapes_in_stmts(&func.stmts, true, &mut escaped);
    if fn_bindings.keys().any(|bk| matches!(bk, BindingKey::Upval(_))) {
        for sub in all_sub_funcs {
            super::upval_demote::mark_non_callee_escapes_in_stmts(&sub.stmts, false, &mut escaped);
        }
    }
    fn_bindings.retain(|bk, pid| !(escaped.contains(bk) && capturing.contains(pid)));
}
