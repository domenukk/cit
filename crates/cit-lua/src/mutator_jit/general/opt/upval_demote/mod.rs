//! Upvalue liveness analysis and unshared-upvalue-to-SSA-local demotion for [`super`].

mod factory_specialize;

pub(super) use self::factory_specialize::{
    collect_external_upvals_of_proto, inline_top_closure_factories,
    mark_non_callee_escapes_in_stmts,
};

use std::collections::{HashMap, HashSet};

use super::super::rebase::collect_alloc_upval_cells;
use super::super::{GeneralAssignTarget, GeneralExpr, GeneralIrProgram, GeneralStmt};

fn collect_upvals_in_expr(expr: &GeneralExpr, out: &mut HashSet<u32>) {
    match expr {
        GeneralExpr::Upval(u) => {
            out.insert(*u);
        }
        GeneralExpr::SingleVal(inner) | GeneralExpr::Unary { expr: inner, .. } => {
            collect_upvals_in_expr(inner, out);
        }
        GeneralExpr::Binary { lhs, rhs, .. } => {
            collect_upvals_in_expr(lhs, out);
            collect_upvals_in_expr(rhs, out);
        }
        GeneralExpr::TableNew { array_items, map_items } => {
            for e in array_items {
                collect_upvals_in_expr(e, out);
            }
            for (k, v) in map_items {
                collect_upvals_in_expr(k, out);
                collect_upvals_in_expr(v, out);
            }
        }
        GeneralExpr::TableGet { table, key } => {
            collect_upvals_in_expr(table, out);
            collect_upvals_in_expr(key, out);
        }
        GeneralExpr::Call { callee, args } => {
            collect_upvals_in_expr(callee, out);
            for a in args {
                collect_upvals_in_expr(a, out);
            }
        }
        GeneralExpr::BuiltinCall { args, .. } => {
            for a in args {
                collect_upvals_in_expr(a, out);
            }
        }
        _ => {}
    }
}

fn collect_upvals_in_stmts(stmts: &[GeneralStmt], out: &mut HashSet<u32>) {
    for stmt in stmts {
        match stmt {
            GeneralStmt::AllocUpvalCell(upval) => {
                out.insert(*upval);
            }
            GeneralStmt::AssignUpval { upval, expr } => {
                out.insert(*upval);
                collect_upvals_in_expr(expr, out);
            }
            GeneralStmt::AssignVar { expr, .. }
            | GeneralStmt::AssignBuf { expr }
            | GeneralStmt::ExprStmt(expr) => collect_upvals_in_expr(expr, out),
            GeneralStmt::TableSet { table, key, val } => {
                collect_upvals_in_expr(table, out);
                collect_upvals_in_expr(key, out);
                collect_upvals_in_expr(val, out);
            }
            GeneralStmt::MultiAssignCall { call, targets } => {
                collect_upvals_in_expr(call, out);
                for t in targets {
                    if let GeneralAssignTarget::Upval(u) = t {
                        out.insert(*u);
                    }
                }
            }
            GeneralStmt::If { cond, then_body, else_body } => {
                collect_upvals_in_expr(cond, out);
                collect_upvals_in_stmts(then_body, out);
                collect_upvals_in_stmts(else_body, out);
            }
            GeneralStmt::While { cond, body } | GeneralStmt::RepeatUntil { body, cond } => {
                collect_upvals_in_expr(cond, out);
                collect_upvals_in_stmts(body, out);
            }
            GeneralStmt::ForRange { start, end, step, body, .. } => {
                collect_upvals_in_expr(start, out);
                collect_upvals_in_expr(end, out);
                collect_upvals_in_expr(step, out);
                collect_upvals_in_stmts(body, out);
            }
            GeneralStmt::ForIn { iter_arg, body, .. } => {
                collect_upvals_in_expr(iter_arg, out);
                collect_upvals_in_stmts(body, out);
            }
            GeneralStmt::Return(exprs) => {
                for e in exprs {
                    collect_upvals_in_expr(e, out);
                }
            }
            GeneralStmt::TailCall { callee, args } => {
                collect_upvals_in_expr(callee, out);
                for a in args {
                    collect_upvals_in_expr(a, out);
                }
            }
            GeneralStmt::IfPreambleNotHydrated(body) => collect_upvals_in_stmts(body, out),
            _ => {}
        }
    }
}

fn demote_upvals_in_expr(expr: &mut GeneralExpr, remap: &HashMap<u32, u32>) {
    match expr {
        GeneralExpr::Upval(u) => {
            if let Some(&v) = remap.get(u) {
                *expr = GeneralExpr::Var(v);
            }
        }
        GeneralExpr::SingleVal(inner) | GeneralExpr::Unary { expr: inner, .. } => {
            demote_upvals_in_expr(inner, remap);
        }
        GeneralExpr::Binary { lhs, rhs, .. } => {
            demote_upvals_in_expr(lhs, remap);
            demote_upvals_in_expr(rhs, remap);
        }
        GeneralExpr::TableNew { array_items, map_items } => {
            for e in array_items {
                demote_upvals_in_expr(e, remap);
            }
            for (k, v) in map_items {
                demote_upvals_in_expr(k, remap);
                demote_upvals_in_expr(v, remap);
            }
        }
        GeneralExpr::TableGet { table, key } => {
            demote_upvals_in_expr(table, remap);
            demote_upvals_in_expr(key, remap);
        }
        GeneralExpr::Call { callee, args } => {
            demote_upvals_in_expr(callee, remap);
            for a in args {
                demote_upvals_in_expr(a, remap);
            }
        }
        GeneralExpr::BuiltinCall { args, .. } => {
            for a in args {
                demote_upvals_in_expr(a, remap);
            }
        }
        _ => {}
    }
}

fn next_stmt_overwrites_upval(stmts: &[GeneralStmt], idx: usize) -> bool {
    let GeneralStmt::AllocUpvalCell(uv) = stmts[idx] else {
        return false;
    };
    let next = stmts[idx + 1..]
        .iter()
        .find(|s| !matches!(s, GeneralStmt::SetLine(_) | GeneralStmt::SetDiag(_)));
    let Some(GeneralStmt::AssignUpval { upval, expr }) = next else {
        return false;
    };
    if *upval != uv {
        return false;
    }
    let mut rhs_uvs = HashSet::new();
    collect_upvals_in_expr(expr, &mut rhs_uvs);
    !rhs_uvs.contains(&uv)
}

fn demote_upvals_in_stmts(stmts: &mut Vec<GeneralStmt>, remap: &HashMap<u32, u32>) {
    let mut cleared_vars = Vec::new();
    for idx in 0..stmts.len() {
        let next_overwrites_uv = next_stmt_overwrites_upval(stmts, idx);
        let stmt = &mut stmts[idx];
        match stmt {
            GeneralStmt::AllocUpvalCell(upval) => {
                if let Some(&var) = remap.get(upval) {
                    *stmt = if next_overwrites_uv {
                        GeneralStmt::ClearVar(var)
                    } else {
                        GeneralStmt::AssignVar { var, expr: GeneralExpr::Nil }
                    };
                    cleared_vars.push(var);
                }
            }
            GeneralStmt::AssignUpval { upval, expr } => {
                demote_upvals_in_expr(expr, remap);
                if let Some(&var) = remap.get(upval) {
                    let taken = std::mem::replace(expr, GeneralExpr::Nil);
                    *stmt = GeneralStmt::AssignVar { var, expr: taken };
                }
            }
            GeneralStmt::AssignVar { expr, .. }
            | GeneralStmt::AssignBuf { expr }
            | GeneralStmt::ExprStmt(expr) => demote_upvals_in_expr(expr, remap),
            GeneralStmt::TableSet { table, key, val } => {
                demote_upvals_in_expr(table, remap);
                demote_upvals_in_expr(key, remap);
                demote_upvals_in_expr(val, remap);
            }
            GeneralStmt::MultiAssignCall { call, targets } => {
                demote_upvals_in_expr(call, remap);
                for t in targets {
                    if let GeneralAssignTarget::Upval(u) = t {
                        if let Some(&v) = remap.get(u) {
                            *t = GeneralAssignTarget::Var(v);
                        }
                    }
                }
            }
            GeneralStmt::If { cond, then_body, else_body } => {
                demote_upvals_in_expr(cond, remap);
                demote_upvals_in_stmts(then_body, remap);
                demote_upvals_in_stmts(else_body, remap);
            }
            GeneralStmt::While { cond, body } | GeneralStmt::RepeatUntil { body, cond } => {
                demote_upvals_in_expr(cond, remap);
                demote_upvals_in_stmts(body, remap);
            }
            GeneralStmt::ForRange { start, end, step, body, .. } => {
                demote_upvals_in_expr(start, remap);
                demote_upvals_in_expr(end, remap);
                demote_upvals_in_expr(step, remap);
                demote_upvals_in_stmts(body, remap);
            }
            GeneralStmt::ForIn { iter_arg, body, .. } => {
                demote_upvals_in_expr(iter_arg, remap);
                demote_upvals_in_stmts(body, remap);
            }
            GeneralStmt::Return(exprs) => {
                for e in exprs {
                    demote_upvals_in_expr(e, remap);
                }
            }
            GeneralStmt::TailCall { callee, args } => {
                demote_upvals_in_expr(callee, remap);
                for a in args {
                    demote_upvals_in_expr(a, remap);
                }
            }
            GeneralStmt::IfPreambleNotHydrated(body) => demote_upvals_in_stmts(body, remap),
            _ => {}
        }
    }
    if !cleared_vars.is_empty()
        && !matches!(
            stmts.last(),
            Some(
                GeneralStmt::Return(_)
                    | GeneralStmt::TailCall { .. }
                    | GeneralStmt::Break
                    | GeneralStmt::Goto(_)
            )
        )
    {
        for var in cleared_vars {
            stmts.push(GeneralStmt::ClearVar(var));
        }
    }
}

fn prune_dead_sub_closures(prog: &mut GeneralIrProgram) -> bool {
    let mut changed = false;
    let mut all_upval_reads = HashSet::new();
    collect_read_upvals_in_stmts(&prog.main_func.stmts, &mut all_upval_reads);
    for sub in &prog.sub_funcs {
        collect_read_upvals_in_stmts(&sub.stmts, &mut all_upval_reads);
    }
    let mut dead_sub_protos = HashSet::new();
    let mut main_read_vars = HashSet::new();
    super::collect_read_vars_in_stmts(&prog.main_func.stmts, &mut main_read_vars);
    prog.main_func.stmts.retain(|s| match s {
        GeneralStmt::AssignVar { var, expr: GeneralExpr::ClosureNew { proto_id } }
            if !main_read_vars.contains(var) =>
        {
            dead_sub_protos.insert(*proto_id);
            changed = true;
            false
        }
        _ => true,
    });
    for sub in &mut prog.sub_funcs {
        let mut read_vars = HashSet::new();
        super::collect_read_vars_in_stmts(&sub.stmts, &mut read_vars);
        sub.stmts.retain(|s| match s {
            GeneralStmt::AssignUpval { upval, expr: GeneralExpr::ClosureNew { proto_id } }
                if *upval >= prog.num_persistent_upvalues && !all_upval_reads.contains(upval) =>
            {
                dead_sub_protos.insert(*proto_id);
                changed = true;
                false
            }
            GeneralStmt::AssignVar { var, expr: GeneralExpr::ClosureNew { proto_id } }
                if !read_vars.contains(var) =>
            {
                dead_sub_protos.insert(*proto_id);
                changed = true;
                false
            }
            _ => true,
        });
    }
    for pid in dead_sub_protos {
        let still_used = stmts_reference_proto(&prog.main_func.stmts, pid)
            || prog
                .sub_funcs
                .iter()
                .enumerate()
                .any(|(idx, sf)| idx != pid as usize && stmts_reference_proto(&sf.stmts, pid));
        if !still_used {
            if let Some(sub) = prog.sub_funcs.get_mut(pid as usize) {
                sub.stmts.clear();
                sub.local_upvals.clear();
                sub.param_upvals.clear();
            }
        }
    }
    changed
}

fn demote_unshared_sub_func_upvals(prog: &mut GeneralIrProgram) -> bool {
    let mut changed = prune_dead_sub_closures(prog);
    let n_subs = prog.sub_funcs.len();
    let mut main_uvs = HashSet::new();
    collect_upvals_in_stmts(&prog.main_func.stmts, &mut main_uvs);
    let per_sub_uvs: Vec<HashSet<u32>> = prog
        .sub_funcs
        .iter()
        .map(|sf| {
            let mut s = HashSet::new();
            collect_upvals_in_stmts(&sf.stmts, &mut s);
            for &u in &sf.local_upvals {
                s.insert(u);
            }
            for &(_, u) in &sf.param_upvals {
                s.insert(u);
            }
            s
        })
        .collect();
    for idx in 0..n_subs {
        let has_child = stmts_contain_closure_new(&prog.sub_funcs[idx].stmts);
        let mut candidates = prog.sub_funcs[idx].local_upvals.clone();
        let mut alloc_cells = HashSet::new();
        collect_alloc_upval_cells(&prog.sub_funcs[idx].stmts, &mut alloc_cells);
        let mut alloc_sorted: Vec<u32> = alloc_cells.into_iter().collect();
        alloc_sorted.sort_unstable();
        for u in alloc_sorted {
            if !candidates.contains(&u) {
                candidates.push(u);
            }
        }
        if candidates.is_empty() {
            continue;
        }
        let mut remap = HashMap::new();
        let mut non_param_vars = Vec::new();
        for u in candidates {
            if u < prog.num_persistent_upvalues || remap.contains_key(&u) {
                continue;
            }
            let shared_elsewhere = main_uvs.contains(&u)
                || (has_child
                    && per_sub_uvs.iter().enumerate().any(|(j, s)| j != idx && s.contains(&u)));
            if shared_elsewhere {
                continue;
            }
            let sub = &mut prog.sub_funcs[idx];
            if let Some(&(p_var, _)) = sub.param_upvals.iter().find(|&&(_, pu)| pu == u) {
                remap.insert(u, p_var);
            } else {
                let v = sub.num_vars;
                sub.num_vars += 1;
                remap.insert(u, v);
                non_param_vars.push(v);
            }
        }
        let sub = &mut prog.sub_funcs[idx];
        if !remap.is_empty() {
            demote_upvals_in_stmts(&mut sub.stmts, &remap);
            for ld in &mut sub.local_debug {
                if let super::super::ir::DebugLocalSlot::Upval(u) = ld.slot {
                    if let Some(&v) = remap.get(&u) {
                        ld.slot = super::super::ir::DebugLocalSlot::Var(v);
                    }
                }
            }
            if !non_param_vars.is_empty() {
                let mut init_stmts = Vec::with_capacity(non_param_vars.len() + sub.stmts.len());
                for v in non_param_vars {
                    init_stmts.push(GeneralStmt::AssignVar { var: v, expr: GeneralExpr::Nil });
                }
                init_stmts.append(&mut sub.stmts);
                sub.stmts = init_stmts;
            }
            sub.local_upvals.retain(|u| !remap.contains_key(u));
            sub.param_upvals.retain(|(_, u)| !remap.contains_key(u));
            changed = true;
        }
    }
    changed
}

fn count_upval_writes_in_stmts(stmts: &[GeneralStmt], counts: &mut HashMap<u32, usize>) {
    for stmt in stmts {
        match stmt {
            GeneralStmt::AllocUpvalCell(u) => {
                *counts.entry(*u).or_insert(0) += 2;
            }
            GeneralStmt::AssignUpval { upval, .. } => {
                *counts.entry(*upval).or_insert(0) += 1;
            }
            GeneralStmt::MultiAssignCall { targets, .. } => {
                for t in targets {
                    if let GeneralAssignTarget::Upval(u) = t {
                        *counts.entry(*u).or_insert(0) += 1;
                    }
                }
            }
            GeneralStmt::If { then_body, else_body, .. } => {
                count_upval_writes_in_stmts(then_body, counts);
                count_upval_writes_in_stmts(else_body, counts);
            }
            GeneralStmt::While { body, .. }
            | GeneralStmt::RepeatUntil { body, .. }
            | GeneralStmt::ForRange { body, .. }
            | GeneralStmt::ForIn { body, .. }
            | GeneralStmt::IfPreambleNotHydrated(body) => {
                count_upval_writes_in_stmts(body, counts);
            }
            _ => {}
        }
    }
}

fn subst_const_upvals_in_expr(expr: &mut GeneralExpr, consts: &HashMap<u32, GeneralExpr>) -> bool {
    match expr {
        GeneralExpr::Upval(u) => {
            if let Some(c) = consts.get(u) {
                *expr = c.clone();
                return true;
            }
            false
        }
        GeneralExpr::SingleVal(inner) | GeneralExpr::Unary { expr: inner, .. } => {
            subst_const_upvals_in_expr(inner, consts)
        }
        GeneralExpr::Binary { lhs, rhs, .. } | GeneralExpr::TableGet { table: lhs, key: rhs } => {
            subst_const_upvals_in_expr(lhs, consts) | subst_const_upvals_in_expr(rhs, consts)
        }
        GeneralExpr::TableNew { array_items, map_items } => {
            let mut ch = false;
            for e in array_items {
                ch |= subst_const_upvals_in_expr(e, consts);
            }
            for (k, v) in map_items {
                ch |= subst_const_upvals_in_expr(k, consts);
                ch |= subst_const_upvals_in_expr(v, consts);
            }
            ch
        }
        GeneralExpr::Call { callee, args } => {
            let mut ch = subst_const_upvals_in_expr(callee, consts);
            for a in args {
                ch |= subst_const_upvals_in_expr(a, consts);
            }
            ch
        }
        GeneralExpr::BuiltinCall { args, .. } => {
            let mut ch = false;
            for a in args {
                ch |= subst_const_upvals_in_expr(a, consts);
            }
            ch
        }
        _ => false,
    }
}

fn subst_const_upvals_in_stmts(
    stmts: &mut [GeneralStmt],
    consts: &HashMap<u32, GeneralExpr>,
) -> bool {
    let mut ch = false;
    for stmt in stmts {
        match stmt {
            GeneralStmt::AssignVar { expr, .. }
            | GeneralStmt::AssignUpval { expr, .. }
            | GeneralStmt::AssignBuf { expr }
            | GeneralStmt::ExprStmt(expr)
            | GeneralStmt::MultiAssignCall { call: expr, .. } => {
                ch |= subst_const_upvals_in_expr(expr, consts);
            }
            GeneralStmt::TableSet { table, key, val } => {
                ch |= subst_const_upvals_in_expr(table, consts);
                ch |= subst_const_upvals_in_expr(key, consts);
                ch |= subst_const_upvals_in_expr(val, consts);
            }
            GeneralStmt::If { cond, then_body, else_body } => {
                ch |= subst_const_upvals_in_expr(cond, consts);
                ch |= subst_const_upvals_in_stmts(then_body, consts);
                ch |= subst_const_upvals_in_stmts(else_body, consts);
            }
            GeneralStmt::While { cond, body } | GeneralStmt::RepeatUntil { body, cond } => {
                ch |= subst_const_upvals_in_expr(cond, consts);
                ch |= subst_const_upvals_in_stmts(body, consts);
            }
            GeneralStmt::ForRange { start, end, step, body, .. } => {
                ch |= subst_const_upvals_in_expr(start, consts);
                ch |= subst_const_upvals_in_expr(end, consts);
                ch |= subst_const_upvals_in_expr(step, consts);
                ch |= subst_const_upvals_in_stmts(body, consts);
            }
            GeneralStmt::ForIn { iter_arg, body, .. } => {
                ch |= subst_const_upvals_in_expr(iter_arg, consts);
                ch |= subst_const_upvals_in_stmts(body, consts);
            }
            GeneralStmt::Return(exprs) => {
                for e in exprs {
                    ch |= subst_const_upvals_in_expr(e, consts);
                }
            }
            GeneralStmt::TailCall { callee, args } => {
                ch |= subst_const_upvals_in_expr(callee, consts);
                for a in args {
                    ch |= subst_const_upvals_in_expr(a, consts);
                }
            }
            GeneralStmt::IfPreambleNotHydrated(body) => {
                ch |= subst_const_upvals_in_stmts(body, consts);
            }
            _ => {}
        }
    }
    ch
}

fn propagate_immutable_preamble_consts(prog: &mut GeneralIrProgram) -> bool {
    let mut write_counts = HashMap::new();
    count_upval_writes_in_stmts(&prog.main_func.stmts, &mut write_counts);
    for &(_, pu) in &prog.main_func.param_upvals {
        *write_counts.entry(pu).or_insert(0) += 2;
    }
    for sub in &prog.sub_funcs {
        count_upval_writes_in_stmts(&sub.stmts, &mut write_counts);
        for &u in &sub.local_upvals {
            *write_counts.entry(u).or_insert(0) += 2;
        }
        for &(_, u) in &sub.param_upvals {
            *write_counts.entry(u).or_insert(0) += 2;
        }
    }
    let (scan_body, in_preamble_wrapper) = match prog.main_func.stmts.first() {
        Some(GeneralStmt::IfPreambleNotHydrated(pre_body)) => (pre_body.as_slice(), true),
        _ => (prog.main_func.stmts.as_slice(), false),
    };
    let mut seen_reads = HashSet::new();
    let mut const_map = HashMap::new();
    for stmt in scan_body {
        if let GeneralStmt::AssignUpval { upval, expr } = stmt {
            collect_upvals_in_expr(expr, &mut seen_reads);
            let is_const_atom = matches!(
                expr,
                GeneralExpr::Nil
                    | GeneralExpr::Bool(_)
                    | GeneralExpr::Int(_)
                    | GeneralExpr::FloatBits(_)
                    | GeneralExpr::ConstStr(_)
            );
            if *upval >= prog.num_persistent_upvalues
                && !seen_reads.contains(upval)
                && write_counts.get(upval) == Some(&1)
                && is_const_atom
            {
                const_map.insert(*upval, expr.clone());
            }
        } else {
            collect_upvals_in_stmts(std::slice::from_ref(stmt), &mut seen_reads);
        }
    }
    if const_map.is_empty() {
        return false;
    }
    let mut did_subst = subst_const_upvals_in_stmts(&mut prog.main_func.stmts, &const_map);
    for sub in &mut prog.sub_funcs {
        did_subst |= subst_const_upvals_in_stmts(&mut sub.stmts, &const_map);
    }
    if in_preamble_wrapper {
        if let Some(GeneralStmt::IfPreambleNotHydrated(pre_body_mut)) =
            prog.main_func.stmts.first_mut()
        {
            let before = pre_body_mut.len();
            pre_body_mut.retain(|s| {
                !matches!(s, GeneralStmt::AssignUpval { upval, .. } if const_map.contains_key(upval))
            });
            did_subst |= pre_body_mut.len() != before;
        }
    } else {
        let before = prog.main_func.stmts.len();
        prog.main_func.stmts.retain(|s| {
            !matches!(s, GeneralStmt::AssignUpval { upval, .. } if const_map.contains_key(upval))
        });
        prog.main_func.local_upvals.retain(|u| !const_map.contains_key(u));
        did_subst |= prog.main_func.stmts.len() != before;
    }
    did_subst
}

pub(crate) fn demote_unshared_main_upvals(prog: &mut GeneralIrProgram) -> bool {
    let mut changed = propagate_immutable_preamble_consts(prog);
    changed |= demote_unshared_sub_func_upvals(prog);

    let mut main_upvals = HashSet::new();
    collect_upvals_in_stmts(&prog.main_func.stmts, &mut main_upvals);
    if main_upvals.is_empty() {
        return changed;
    }
    let mut sub_upvals = HashSet::new();
    for &(_, pu) in &prog.main_func.param_upvals {
        sub_upvals.insert(pu);
    }
    for stmt in &prog.main_func.stmts {
        if let GeneralStmt::IfPreambleNotHydrated(body) = stmt {
            collect_upvals_in_stmts(body, &mut sub_upvals);
        }
    }
    for sub in &prog.sub_funcs {
        collect_upvals_in_stmts(&sub.stmts, &mut sub_upvals);
        for &u in &sub.local_upvals {
            sub_upvals.insert(u);
        }
        for &(_, u) in &sub.param_upvals {
            sub_upvals.insert(u);
        }
    }
    let mut remap = HashMap::new();
    for u in main_upvals {
        if u >= prog.num_persistent_upvalues && !sub_upvals.contains(&u) {
            let v = prog.main_func.num_vars;
            prog.main_func.num_vars += 1;
            remap.insert(u, v);
        }
    }
    if !remap.is_empty() {
        demote_upvals_in_stmts(&mut prog.main_func.stmts, &remap);
        for ld in &mut prog.main_func.local_debug {
            if let super::super::ir::DebugLocalSlot::Upval(u) = ld.slot {
                if let Some(&v) = remap.get(&u) {
                    ld.slot = super::super::ir::DebugLocalSlot::Var(v);
                }
            }
        }
        prog.main_func.local_upvals.retain(|u| !remap.contains_key(u));
        changed = true;
    }
    changed
}

fn expr_refs_proto(e: &GeneralExpr, target_pid: u32) -> bool {
    match e {
        GeneralExpr::ClosureNew { proto_id } => *proto_id == target_pid,
        GeneralExpr::SingleVal(inner) | GeneralExpr::Unary { expr: inner, .. } => {
            expr_refs_proto(inner, target_pid)
        }
        GeneralExpr::Binary { lhs, rhs, .. } | GeneralExpr::TableGet { table: lhs, key: rhs } => {
            expr_refs_proto(lhs, target_pid) || expr_refs_proto(rhs, target_pid)
        }
        GeneralExpr::TableNew { array_items, map_items } => {
            array_items.iter().any(|x| expr_refs_proto(x, target_pid))
                || map_items
                    .iter()
                    .any(|(k, v)| expr_refs_proto(k, target_pid) || expr_refs_proto(v, target_pid))
        }
        GeneralExpr::Call { callee, args } => {
            expr_refs_proto(callee, target_pid)
                || args.iter().any(|x| expr_refs_proto(x, target_pid))
        }
        GeneralExpr::BuiltinCall { args, .. } => {
            args.iter().any(|x| expr_refs_proto(x, target_pid))
        }
        _ => false,
    }
}

pub(crate) fn stmts_reference_proto(stmts: &[GeneralStmt], target_pid: u32) -> bool {
    stmts.iter().any(|s| match s {
        GeneralStmt::AssignVar { expr, .. }
        | GeneralStmt::AssignUpval { expr, .. }
        | GeneralStmt::AssignBuf { expr }
        | GeneralStmt::ExprStmt(expr) => expr_refs_proto(expr, target_pid),
        GeneralStmt::TableSet { table, key, val } => {
            expr_refs_proto(table, target_pid)
                || expr_refs_proto(key, target_pid)
                || expr_refs_proto(val, target_pid)
        }
        GeneralStmt::MultiAssignCall { call, .. } => expr_refs_proto(call, target_pid),
        GeneralStmt::If { cond, then_body, else_body } => {
            expr_refs_proto(cond, target_pid)
                || stmts_reference_proto(then_body, target_pid)
                || stmts_reference_proto(else_body, target_pid)
        }
        GeneralStmt::While { cond, body } | GeneralStmt::RepeatUntil { body, cond } => {
            expr_refs_proto(cond, target_pid) || stmts_reference_proto(body, target_pid)
        }
        GeneralStmt::ForRange { start, end, step, body, .. } => {
            expr_refs_proto(start, target_pid)
                || expr_refs_proto(end, target_pid)
                || expr_refs_proto(step, target_pid)
                || stmts_reference_proto(body, target_pid)
        }
        GeneralStmt::ForIn { iter_arg, body, .. } => {
            expr_refs_proto(iter_arg, target_pid) || stmts_reference_proto(body, target_pid)
        }
        GeneralStmt::Return(exprs) => exprs.iter().any(|x| expr_refs_proto(x, target_pid)),
        GeneralStmt::TailCall { callee, args } => {
            expr_refs_proto(callee, target_pid)
                || args.iter().any(|x| expr_refs_proto(x, target_pid))
        }
        GeneralStmt::IfPreambleNotHydrated(body) => stmts_reference_proto(body, target_pid),
        _ => false,
    })
}

fn expr_contains_closure_new(e: &GeneralExpr) -> bool {
    match e {
        GeneralExpr::ClosureNew { .. } => true,
        GeneralExpr::SingleVal(inner) | GeneralExpr::Unary { expr: inner, .. } => {
            expr_contains_closure_new(inner)
        }
        GeneralExpr::Binary { lhs, rhs, .. } | GeneralExpr::TableGet { table: lhs, key: rhs } => {
            expr_contains_closure_new(lhs) || expr_contains_closure_new(rhs)
        }
        GeneralExpr::TableNew { array_items, map_items } => {
            array_items.iter().any(expr_contains_closure_new)
                || map_items
                    .iter()
                    .any(|(k, v)| expr_contains_closure_new(k) || expr_contains_closure_new(v))
        }
        GeneralExpr::Call { callee, args } => {
            expr_contains_closure_new(callee) || args.iter().any(expr_contains_closure_new)
        }
        GeneralExpr::BuiltinCall { args, .. } => args.iter().any(expr_contains_closure_new),
        _ => false,
    }
}

pub(super) fn stmts_contain_closure_new(stmts: &[GeneralStmt]) -> bool {
    stmts.iter().any(|s| match s {
        GeneralStmt::AssignVar { expr, .. }
        | GeneralStmt::AssignUpval { expr, .. }
        | GeneralStmt::AssignBuf { expr }
        | GeneralStmt::ExprStmt(expr) => expr_contains_closure_new(expr),
        GeneralStmt::TableSet { table, key, val } => {
            expr_contains_closure_new(table)
                || expr_contains_closure_new(key)
                || expr_contains_closure_new(val)
        }
        GeneralStmt::MultiAssignCall { call, .. } => expr_contains_closure_new(call),
        GeneralStmt::If { cond, then_body, else_body } => {
            expr_contains_closure_new(cond)
                || stmts_contain_closure_new(then_body)
                || stmts_contain_closure_new(else_body)
        }
        GeneralStmt::While { cond, body } | GeneralStmt::RepeatUntil { body, cond } => {
            expr_contains_closure_new(cond) || stmts_contain_closure_new(body)
        }
        GeneralStmt::ForRange { start, end, step, body, .. } => {
            expr_contains_closure_new(start)
                || expr_contains_closure_new(end)
                || expr_contains_closure_new(step)
                || stmts_contain_closure_new(body)
        }
        GeneralStmt::ForIn { iter_arg, body, .. } => {
            expr_contains_closure_new(iter_arg) || stmts_contain_closure_new(body)
        }
        GeneralStmt::Return(exprs) => exprs.iter().any(expr_contains_closure_new),
        GeneralStmt::TailCall { callee, args } => {
            expr_contains_closure_new(callee) || args.iter().any(expr_contains_closure_new)
        }
        GeneralStmt::IfPreambleNotHydrated(body) => stmts_contain_closure_new(body),
        _ => false,
    })
}

fn collect_read_upvals_in_stmts(stmts: &[GeneralStmt], out: &mut HashSet<u32>) {
    for stmt in stmts {
        match stmt {
            GeneralStmt::AssignUpval { expr, .. }
            | GeneralStmt::AssignVar { expr, .. }
            | GeneralStmt::AssignBuf { expr }
            | GeneralStmt::ExprStmt(expr) => collect_upvals_in_expr(expr, out),
            GeneralStmt::TableSet { table, key, val } => {
                collect_upvals_in_expr(table, out);
                collect_upvals_in_expr(key, out);
                collect_upvals_in_expr(val, out);
            }
            GeneralStmt::MultiAssignCall { call, .. } => collect_upvals_in_expr(call, out),
            GeneralStmt::If { cond, then_body, else_body } => {
                collect_upvals_in_expr(cond, out);
                collect_read_upvals_in_stmts(then_body, out);
                collect_read_upvals_in_stmts(else_body, out);
            }
            GeneralStmt::While { cond, body } | GeneralStmt::RepeatUntil { body, cond } => {
                collect_upvals_in_expr(cond, out);
                collect_read_upvals_in_stmts(body, out);
            }
            GeneralStmt::ForRange { start, end, step, body, .. } => {
                collect_upvals_in_expr(start, out);
                collect_upvals_in_expr(end, out);
                collect_upvals_in_expr(step, out);
                collect_read_upvals_in_stmts(body, out);
            }
            GeneralStmt::ForIn { iter_arg, body, .. } => {
                collect_upvals_in_expr(iter_arg, out);
                collect_read_upvals_in_stmts(body, out);
            }
            GeneralStmt::Return(exprs) => {
                for e in exprs {
                    collect_upvals_in_expr(e, out);
                }
            }
            GeneralStmt::TailCall { callee, args } => {
                collect_upvals_in_expr(callee, out);
                for a in args {
                    collect_upvals_in_expr(a, out);
                }
            }
            GeneralStmt::IfPreambleNotHydrated(body) => collect_read_upvals_in_stmts(body, out),
            _ => {}
        }
    }
}
