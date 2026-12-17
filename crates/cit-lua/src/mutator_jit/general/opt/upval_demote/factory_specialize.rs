//! Closure-factory specialization (`make_counter(init)`) and external-upvalue / escape helpers
//! for [`super`].

use std::collections::{HashMap, HashSet};

use super::super::super::opt_sra::BindingKey;
use super::super::super::rebase::{collect_alloc_upval_cells, collect_child_protos_in_stmts};
use super::super::super::{
    GeneralAssignTarget, GeneralExpr, GeneralFuncIr, GeneralIrProgram, GeneralStmt,
};
use super::{collect_upvals_in_stmts, stmts_contain_closure_new};

fn remap_upvals_in_expr(expr: &mut GeneralExpr, uv_map: &HashMap<u32, u32>) {
    match expr {
        GeneralExpr::Upval(u) => {
            if let Some(&nu) = uv_map.get(u) {
                *u = nu;
            }
        }
        GeneralExpr::SingleVal(inner) | GeneralExpr::Unary { expr: inner, .. } => {
            remap_upvals_in_expr(inner, uv_map);
        }
        GeneralExpr::Binary { lhs, rhs, .. } | GeneralExpr::TableGet { table: lhs, key: rhs } => {
            remap_upvals_in_expr(lhs, uv_map);
            remap_upvals_in_expr(rhs, uv_map);
        }
        GeneralExpr::TableNew { array_items, map_items } => {
            array_items.iter_mut().for_each(|e| remap_upvals_in_expr(e, uv_map));
            for (k, v) in map_items {
                remap_upvals_in_expr(k, uv_map);
                remap_upvals_in_expr(v, uv_map);
            }
        }
        GeneralExpr::Call { callee, args } => {
            remap_upvals_in_expr(callee, uv_map);
            args.iter_mut().for_each(|a| remap_upvals_in_expr(a, uv_map));
        }
        GeneralExpr::BuiltinCall { args, .. } => {
            args.iter_mut().for_each(|a| remap_upvals_in_expr(a, uv_map));
        }
        _ => {}
    }
}

fn remap_upvals_in_stmts(stmts: &mut [GeneralStmt], uv_map: &HashMap<u32, u32>) {
    for s in stmts {
        match s {
            GeneralStmt::AssignUpval { upval, expr } => {
                if let Some(&nu) = uv_map.get(upval) {
                    *upval = nu;
                }
                remap_upvals_in_expr(expr, uv_map);
            }
            GeneralStmt::AssignVar { expr, .. }
            | GeneralStmt::AssignBuf { expr }
            | GeneralStmt::ExprStmt(expr) => remap_upvals_in_expr(expr, uv_map),
            GeneralStmt::MultiAssignCall { call, targets } => {
                remap_upvals_in_expr(call, uv_map);
                for t in targets {
                    if let GeneralAssignTarget::Upval(u) = t {
                        if let Some(&nu) = uv_map.get(u) {
                            *u = nu;
                        }
                    }
                }
            }
            GeneralStmt::TableSet { table, key, val } => {
                for e in [table, key, val] {
                    remap_upvals_in_expr(e, uv_map);
                }
            }
            GeneralStmt::If { cond, then_body, else_body } => {
                remap_upvals_in_expr(cond, uv_map);
                remap_upvals_in_stmts(then_body, uv_map);
                remap_upvals_in_stmts(else_body, uv_map);
            }
            GeneralStmt::While { cond, body } | GeneralStmt::RepeatUntil { body, cond } => {
                remap_upvals_in_expr(cond, uv_map);
                remap_upvals_in_stmts(body, uv_map);
            }
            GeneralStmt::ForRange { start, end, step, body, .. } => {
                for e in [start, end, step] {
                    remap_upvals_in_expr(e, uv_map);
                }
                remap_upvals_in_stmts(body, uv_map);
            }
            GeneralStmt::ForIn { iter_arg, body, .. } => {
                remap_upvals_in_expr(iter_arg, uv_map);
                remap_upvals_in_stmts(body, uv_map);
            }
            GeneralStmt::Return(es) => es.iter_mut().for_each(|e| remap_upvals_in_expr(e, uv_map)),
            GeneralStmt::TailCall { callee, args } => {
                remap_upvals_in_expr(callee, uv_map);
                args.iter_mut().for_each(|e| remap_upvals_in_expr(e, uv_map));
            }
            GeneralStmt::IfPreambleNotHydrated(body) => remap_upvals_in_stmts(body, uv_map),
            _ => {}
        }
    }
}

struct FactorySpecialization {
    new_child_pid: u32,
    fresh_cells: Vec<u32>,
    param_uvs: Vec<(usize, u32)>,
    local_inits: Vec<(u32, FactoryInitExpr)>,
}

#[derive(Clone)]
enum FactoryInitExpr {
    Const(GeneralExpr),
    ParamIdx(usize),
    ParamUpval(u32),
}

fn parse_factory_init_expr(
    expr: &GeneralExpr,
    param_vars: &[u32],
    param_upvals: &[(u32, u32)],
) -> Option<FactoryInitExpr> {
    match expr {
        GeneralExpr::Nil
        | GeneralExpr::Bool(_)
        | GeneralExpr::Int(_)
        | GeneralExpr::FloatBits(_)
        | GeneralExpr::ConstStr(_) => Some(FactoryInitExpr::Const(expr.clone())),
        GeneralExpr::Var(v) => {
            let p_idx = param_vars.iter().position(|&pv| pv == *v)?;
            Some(FactoryInitExpr::ParamIdx(p_idx))
        }
        GeneralExpr::Upval(u) => {
            param_upvals.iter().any(|&(_, pu)| pu == *u).then_some(FactoryInitExpr::ParamUpval(*u))
        }
        _ => None,
    }
}

pub(in super::super) fn inline_top_closure_factories(
    prog: &mut GeneralIrProgram,
    fn_bindings: &HashMap<BindingKey, u32>,
) -> bool {
    if prog.main_func.num_labels != 0 || prog.sub_funcs.len() >= 48 {
        return false;
    }
    let mut changed = false;
    let old_stmts = std::mem::take(&mut prog.main_func.stmts);
    let mut out = Vec::with_capacity(old_stmts.len() + 8);
    for stmt in old_stmts {
        if let GeneralStmt::AssignVar {
            var: dst_var,
            expr: GeneralExpr::Call { ref callee, ref args },
        } = stmt
        {
            let tail_multi = args.last().is_some_and(|e| {
                matches!(
                    e,
                    GeneralExpr::VarargFirst
                        | GeneralExpr::Call { .. }
                        | GeneralExpr::BuiltinCall { .. }
                )
            });
            if !tail_multi {
                if let Some((_, fpid)) =
                    super::super::inline::resolve_inline_callee(callee, fn_bindings, None)
                {
                    if let Some(spec) = try_specialize_closure_factory(prog, fpid, args.len()) {
                        let mut arg_tmps = Vec::with_capacity(args.len());
                        for arg in args {
                            let tv = prog.main_func.num_vars;
                            prog.main_func.num_vars += 1;
                            out.push(GeneralStmt::AssignVar { var: tv, expr: arg.clone() });
                            arg_tmps.push(tv);
                        }
                        for &cell_u in &spec.fresh_cells {
                            out.push(GeneralStmt::AllocUpvalCell(cell_u));
                        }
                        for &(pi, fresh_u) in &spec.param_uvs {
                            let init_e = arg_tmps
                                .get(pi)
                                .map_or(GeneralExpr::Nil, |&tv| GeneralExpr::Var(tv));
                            out.push(GeneralStmt::AssignUpval { upval: fresh_u, expr: init_e });
                        }
                        for (fresh_u, init_kind) in spec.local_inits {
                            let init_e = match init_kind {
                                FactoryInitExpr::Const(c) => c,
                                FactoryInitExpr::ParamIdx(pi) => arg_tmps
                                    .get(pi)
                                    .map_or(GeneralExpr::Nil, |&tv| GeneralExpr::Var(tv)),
                                FactoryInitExpr::ParamUpval(mapped_pu) => {
                                    GeneralExpr::Upval(mapped_pu)
                                }
                            };
                            out.push(GeneralStmt::AssignUpval { upval: fresh_u, expr: init_e });
                        }
                        out.push(GeneralStmt::AssignVar {
                            var: dst_var,
                            expr: GeneralExpr::ClosureNew { proto_id: spec.new_child_pid },
                        });
                        changed = true;
                        continue;
                    }
                }
            }
        }
        out.push(stmt);
    }
    prog.main_func.stmts = out;
    changed
}

fn alloc_fresh_factory_upval(prog: &mut GeneralIrProgram, orig_u: u32) -> u32 {
    let fresh_u = prog.num_upvalues;
    prog.num_upvalues += 1;
    let orig_name = prog.upval_names.get(orig_u as usize).cloned().unwrap_or_default();
    if prog.upval_names.len() < fresh_u as usize {
        prog.upval_names.resize(fresh_u as usize, String::new());
    }
    prog.upval_names.push(orig_name);
    fresh_u
}

fn try_specialize_closure_factory(
    prog: &mut GeneralIrProgram,
    fpid: u32,
    nargs: usize,
) -> Option<FactorySpecialization> {
    let factory = prog.sub_funcs.get(fpid as usize)?;
    if factory.is_vararg || factory.num_labels != 0 || factory.param_vars.len() != nargs {
        return None;
    }
    let non_meta: Vec<&GeneralStmt> = factory
        .stmts
        .iter()
        .filter(|s| {
            !matches!(
                s,
                GeneralStmt::SetLine(_) | GeneralStmt::SetDiag(_) | GeneralStmt::ClearVar(_)
            )
        })
        .collect();
    let (GeneralStmt::Return(rets), init_stmts) = non_meta.split_last()? else {
        return None;
    };
    if rets.len() != 1 {
        return None;
    }
    let GeneralExpr::ClosureNew { proto_id: child_pid } = rets[0] else {
        return None;
    };
    if child_pid == fpid {
        return None;
    }
    let mut owned_cells: Vec<u32> = factory.local_upvals.clone();
    for &(_, pu) in &factory.param_upvals {
        if !owned_cells.contains(&pu) {
            owned_cells.push(pu);
        }
    }
    for &s in init_stmts {
        if let GeneralStmt::AllocUpvalCell(u) = s {
            if !owned_cells.contains(u) {
                owned_cells.push(*u);
            }
        }
    }
    let mut raw_inits: Vec<(u32, FactoryInitExpr)> = Vec::new();
    for &s in init_stmts {
        match s {
            GeneralStmt::AllocUpvalCell(_) => {}
            GeneralStmt::AssignUpval { upval, expr } => {
                if !owned_cells.contains(upval)
                    || factory.param_upvals.iter().any(|&(_, pu)| pu == *upval)
                {
                    return None;
                }
                let parsed =
                    parse_factory_init_expr(expr, &factory.param_vars, &factory.param_upvals)?;
                raw_inits.push((*upval, parsed));
            }
            _ => return None,
        }
    }
    let child = prog.sub_funcs.get(child_pid as usize)?;
    if !child.local_upvals.is_empty()
        || !child.param_upvals.is_empty()
        || stmts_contain_closure_new(&child.stmts)
        || prog.num_upvalues.saturating_add(owned_cells.len() as u32) >= 1000
    {
        return None;
    }
    let param_vars = factory.param_vars.clone();
    let factory_param_uvs = factory.param_upvals.clone();
    let mut cloned = child.clone();
    let mut uv_map = HashMap::with_capacity(owned_cells.len());
    let mut fresh_cells = Vec::with_capacity(owned_cells.len());
    let mut param_uvs = Vec::with_capacity(factory_param_uvs.len());
    for (p_var, orig_u) in factory_param_uvs {
        let p_idx = param_vars.iter().position(|&pv| pv == p_var)?;
        let fresh_u = alloc_fresh_factory_upval(prog, orig_u);
        uv_map.insert(orig_u, fresh_u);
        fresh_cells.push(fresh_u);
        param_uvs.push((p_idx, fresh_u));
    }
    for &orig_u in &owned_cells {
        if let std::collections::hash_map::Entry::Vacant(e) = uv_map.entry(orig_u) {
            let fresh_u = alloc_fresh_factory_upval(prog, orig_u);
            e.insert(fresh_u);
            fresh_cells.push(fresh_u);
        }
    }
    let local_inits = raw_inits
        .into_iter()
        .map(|(orig_u, init)| {
            let mapped_init = match init {
                FactoryInitExpr::ParamUpval(pu) => {
                    FactoryInitExpr::ParamUpval(uv_map.get(&pu).copied().unwrap_or(pu))
                }
                other => other,
            };
            (uv_map[&orig_u], mapped_init)
        })
        .collect();
    remap_upvals_in_stmts(&mut cloned.stmts, &uv_map);
    let new_child_pid = prog.sub_funcs.len() as u32;
    prog.sub_funcs.push(cloned);
    Some(FactorySpecialization { new_child_pid, fresh_cells, param_uvs, local_inits })
}

pub(in super::super) fn collect_external_upvals_of_proto(
    pid: u32,
    all_sub_funcs: &[GeneralFuncIr],
    visited: &mut HashSet<u32>,
) -> HashSet<u32> {
    if !visited.insert(pid) {
        return HashSet::new();
    }
    let Some(sub) = all_sub_funcs.get(pid as usize) else {
        return HashSet::new();
    };
    let mut used = HashSet::new();
    collect_upvals_in_stmts(&sub.stmts, &mut used);
    for cpid in collect_child_protos_in_stmts(&sub.stmts) {
        used.extend(collect_external_upvals_of_proto(cpid, all_sub_funcs, visited));
    }
    for &u in &sub.local_upvals {
        used.remove(&u);
    }
    for &(_, u) in &sub.param_upvals {
        used.remove(&u);
    }
    let mut allocs = HashSet::new();
    collect_alloc_upval_cells(&sub.stmts, &mut allocs);
    for u in allocs {
        used.remove(&u);
    }
    used
}

fn mark_non_callee_escapes_in_expr(
    expr: &GeneralExpr,
    include_vars: bool,
    escaped: &mut HashSet<BindingKey>,
) {
    match expr {
        GeneralExpr::Var(v) if include_vars => {
            escaped.insert(BindingKey::Var(*v));
        }
        GeneralExpr::Upval(u) => {
            escaped.insert(BindingKey::Upval(*u));
        }
        GeneralExpr::SingleVal(inner) | GeneralExpr::Unary { expr: inner, .. } => {
            mark_non_callee_escapes_in_expr(inner, include_vars, escaped);
        }
        GeneralExpr::Binary { lhs, rhs, .. } | GeneralExpr::TableGet { table: lhs, key: rhs } => {
            mark_non_callee_escapes_in_expr(lhs, include_vars, escaped);
            mark_non_callee_escapes_in_expr(rhs, include_vars, escaped);
        }
        GeneralExpr::TableNew { array_items, map_items } => {
            for e in array_items {
                mark_non_callee_escapes_in_expr(e, include_vars, escaped);
            }
            for (k, v) in map_items {
                mark_non_callee_escapes_in_expr(k, include_vars, escaped);
                mark_non_callee_escapes_in_expr(v, include_vars, escaped);
            }
        }
        GeneralExpr::Call { callee, args } => {
            if !matches!(&**callee, GeneralExpr::Var(_) | GeneralExpr::Upval(_)) {
                mark_non_callee_escapes_in_expr(callee, include_vars, escaped);
            }
            for a in args {
                mark_non_callee_escapes_in_expr(a, include_vars, escaped);
            }
        }
        GeneralExpr::BuiltinCall { args, .. } => {
            for a in args {
                mark_non_callee_escapes_in_expr(a, include_vars, escaped);
            }
        }
        GeneralExpr::Var(_)
        | GeneralExpr::Nil
        | GeneralExpr::Bool(_)
        | GeneralExpr::Int(_)
        | GeneralExpr::FloatBits(_)
        | GeneralExpr::ConstStr(_)
        | GeneralExpr::GetBuf
        | GeneralExpr::GetMaxSize
        | GeneralExpr::GetGlobalEnv
        | GeneralExpr::VarargFirst
        | GeneralExpr::ClosureNew { .. }
        | GeneralExpr::GetMultiRet(_) => {}
    }
}

pub(in super::super) fn mark_non_callee_escapes_in_stmts(
    stmts: &[GeneralStmt],
    include_vars: bool,
    escaped: &mut HashSet<BindingKey>,
) {
    for stmt in stmts {
        match stmt {
            GeneralStmt::AssignVar { expr, .. }
            | GeneralStmt::AssignUpval { expr, .. }
            | GeneralStmt::AssignBuf { expr }
            | GeneralStmt::ExprStmt(expr)
            | GeneralStmt::MultiAssignCall { call: expr, .. } => {
                mark_non_callee_escapes_in_expr(expr, include_vars, escaped);
            }
            GeneralStmt::TableSet { table, key, val } => {
                mark_non_callee_escapes_in_expr(table, include_vars, escaped);
                mark_non_callee_escapes_in_expr(key, include_vars, escaped);
                mark_non_callee_escapes_in_expr(val, include_vars, escaped);
            }
            GeneralStmt::If { cond, then_body, else_body } => {
                mark_non_callee_escapes_in_expr(cond, include_vars, escaped);
                mark_non_callee_escapes_in_stmts(then_body, include_vars, escaped);
                mark_non_callee_escapes_in_stmts(else_body, include_vars, escaped);
            }
            GeneralStmt::While { cond, body } | GeneralStmt::RepeatUntil { body, cond } => {
                mark_non_callee_escapes_in_expr(cond, include_vars, escaped);
                mark_non_callee_escapes_in_stmts(body, include_vars, escaped);
            }
            GeneralStmt::ForRange { start, end, step, body, .. } => {
                mark_non_callee_escapes_in_expr(start, include_vars, escaped);
                mark_non_callee_escapes_in_expr(end, include_vars, escaped);
                mark_non_callee_escapes_in_expr(step, include_vars, escaped);
                mark_non_callee_escapes_in_stmts(body, include_vars, escaped);
            }
            GeneralStmt::ForIn { iter_arg, body, .. } => {
                mark_non_callee_escapes_in_expr(iter_arg, include_vars, escaped);
                mark_non_callee_escapes_in_stmts(body, include_vars, escaped);
            }
            GeneralStmt::Return(exprs) => {
                for e in exprs {
                    mark_non_callee_escapes_in_expr(e, include_vars, escaped);
                }
            }
            GeneralStmt::TailCall { callee, args } => {
                if !matches!(callee, GeneralExpr::Var(_) | GeneralExpr::Upval(_)) {
                    mark_non_callee_escapes_in_expr(callee, include_vars, escaped);
                }
                for a in args {
                    mark_non_callee_escapes_in_expr(a, include_vars, escaped);
                }
            }
            GeneralStmt::IfPreambleNotHydrated(body) => {
                mark_non_callee_escapes_in_stmts(body, include_vars, escaped);
            }
            GeneralStmt::AllocUpvalCell(_)
            | GeneralStmt::CloseVar(_)
            | GeneralStmt::ClearVar(_)
            | GeneralStmt::SetLine(_)
            | GeneralStmt::SetDiag(_)
            | GeneralStmt::Break
            | GeneralStmt::Goto(_)
            | GeneralStmt::Label(_) => {}
        }
    }
}
