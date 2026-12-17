//! Target-independent IR index rebasing for incremental [`crate::Lua`] VM chunks and
//! [`crate::LuaFunction`] across both native Cranelift and WebAssembly JIT backends.

use std::collections::HashSet;

use super::{GeneralAssignTarget, GeneralExpr, GeneralFuncIr, GeneralIrProgram, GeneralStmt};

/// Collect every upvalue ID dynamically allocated via `AllocUpvalCell` inside `stmts`.
pub(crate) fn collect_alloc_upval_cells(stmts: &[GeneralStmt], out: &mut HashSet<u32>) {
    for s in stmts {
        match s {
            GeneralStmt::AllocUpvalCell(u) => {
                out.insert(*u);
            }
            GeneralStmt::If { then_body, else_body, .. } => {
                collect_alloc_upval_cells(then_body, out);
                collect_alloc_upval_cells(else_body, out);
            }
            GeneralStmt::While { body, .. }
            | GeneralStmt::RepeatUntil { body, .. }
            | GeneralStmt::ForRange { body, .. }
            | GeneralStmt::ForIn { body, .. }
            | GeneralStmt::IfPreambleNotHydrated(body) => collect_alloc_upval_cells(body, out),
            _ => {}
        }
    }
}

#[inline]
fn record_upval(u: u32, allowed: &HashSet<u32>, set: &mut HashSet<u32>, order: &mut Vec<u32>) {
    if allowed.contains(&u) && set.insert(u) {
        order.push(u);
    }
}

fn collect_expr_upvals(
    expr: &GeneralExpr,
    allowed: &HashSet<u32>,
    out: &mut HashSet<u32>,
    order: &mut Vec<u32>,
) {
    match expr {
        GeneralExpr::Upval(u) => record_upval(*u, allowed, out, order),
        GeneralExpr::SingleVal(inner) | GeneralExpr::Unary { expr: inner, .. } => {
            collect_expr_upvals(inner, allowed, out, order);
        }
        GeneralExpr::Binary { lhs, rhs, .. } | GeneralExpr::TableGet { table: lhs, key: rhs } => {
            collect_expr_upvals(lhs, allowed, out, order);
            collect_expr_upvals(rhs, allowed, out, order);
        }
        GeneralExpr::TableNew { array_items, map_items } => {
            for e in array_items {
                collect_expr_upvals(e, allowed, out, order);
            }
            for (k, v) in map_items {
                collect_expr_upvals(k, allowed, out, order);
                collect_expr_upvals(v, allowed, out, order);
            }
        }
        GeneralExpr::Call { callee, args } => {
            collect_expr_upvals(callee, allowed, out, order);
            for a in args {
                collect_expr_upvals(a, allowed, out, order);
            }
        }
        GeneralExpr::BuiltinCall { args, .. } => {
            for a in args {
                collect_expr_upvals(a, allowed, out, order);
            }
        }
        _ => {}
    }
}

fn collect_stmts_upvals(
    stmts: &[GeneralStmt],
    allowed: &HashSet<u32>,
    out: &mut HashSet<u32>,
    order: &mut Vec<u32>,
) {
    for stmt in stmts {
        match stmt {
            GeneralStmt::AllocUpvalCell(upval) => record_upval(*upval, allowed, out, order),
            GeneralStmt::AssignUpval { upval, expr } => {
                record_upval(*upval, allowed, out, order);
                collect_expr_upvals(expr, allowed, out, order);
            }
            GeneralStmt::AssignVar { expr, .. }
            | GeneralStmt::AssignBuf { expr }
            | GeneralStmt::ExprStmt(expr) => collect_expr_upvals(expr, allowed, out, order),
            GeneralStmt::TableSet { table, key, val } => {
                collect_expr_upvals(table, allowed, out, order);
                collect_expr_upvals(key, allowed, out, order);
                collect_expr_upvals(val, allowed, out, order);
            }
            GeneralStmt::MultiAssignCall { call, targets } => {
                collect_expr_upvals(call, allowed, out, order);
                for t in targets {
                    if let GeneralAssignTarget::Upval(u) = t {
                        record_upval(*u, allowed, out, order);
                    }
                }
            }
            GeneralStmt::If { cond, then_body, else_body } => {
                collect_expr_upvals(cond, allowed, out, order);
                collect_stmts_upvals(then_body, allowed, out, order);
                collect_stmts_upvals(else_body, allowed, out, order);
            }
            GeneralStmt::While { cond, body } | GeneralStmt::RepeatUntil { body, cond } => {
                collect_expr_upvals(cond, allowed, out, order);
                collect_stmts_upvals(body, allowed, out, order);
            }
            GeneralStmt::ForRange { start, end, step, body, .. } => {
                for e in [start, end, step] {
                    collect_expr_upvals(e, allowed, out, order);
                }
                collect_stmts_upvals(body, allowed, out, order);
            }
            GeneralStmt::ForIn { iter_arg, body, .. } => {
                collect_expr_upvals(iter_arg, allowed, out, order);
                collect_stmts_upvals(body, allowed, out, order);
            }
            GeneralStmt::Return(exprs) => {
                for e in exprs {
                    collect_expr_upvals(e, allowed, out, order);
                }
            }
            GeneralStmt::TailCall { callee, args } => {
                collect_expr_upvals(callee, allowed, out, order);
                for a in args {
                    collect_expr_upvals(a, allowed, out, order);
                }
            }
            GeneralStmt::IfPreambleNotHydrated(body) => {
                collect_stmts_upvals(body, allowed, out, order);
            }
            GeneralStmt::CloseVar(_)
            | GeneralStmt::ClearVar(_)
            | GeneralStmt::SetLine(_)
            | GeneralStmt::SetDiag(_)
            | GeneralStmt::Break
            | GeneralStmt::Goto(_)
            | GeneralStmt::Label(_) => {}
        }
    }
}

/// Filter `all_frame_local` down to only those upvalues actually referenced inside `func_ir`,
/// preserving lexical first-use order.
pub(crate) fn filter_func_frame_local_upvals(
    func_ir: &GeneralFuncIr,
    all_frame_local: &HashSet<u32>,
) -> (HashSet<u32>, Vec<u32>) {
    if all_frame_local.is_empty() {
        return (HashSet::new(), Vec::new());
    }
    let mut out_set = HashSet::new();
    let mut order = Vec::new();
    for &(_, u) in &func_ir.param_upvals {
        record_upval(u, all_frame_local, &mut out_set, &mut order);
    }
    collect_stmts_upvals(&func_ir.stmts, all_frame_local, &mut out_set, &mut order);
    (out_set, order)
}

fn collect_expr_protos(expr: &GeneralExpr, out: &mut Vec<u32>) {
    match expr {
        GeneralExpr::ClosureNew { proto_id } => out.push(*proto_id),
        GeneralExpr::SingleVal(inner) | GeneralExpr::Unary { expr: inner, .. } => {
            collect_expr_protos(inner, out);
        }
        GeneralExpr::Binary { lhs, rhs, .. } | GeneralExpr::TableGet { table: lhs, key: rhs } => {
            collect_expr_protos(lhs, out);
            collect_expr_protos(rhs, out);
        }
        GeneralExpr::TableNew { array_items, map_items } => {
            array_items.iter().for_each(|e| collect_expr_protos(e, out));
            for (k, v) in map_items {
                collect_expr_protos(k, out);
                collect_expr_protos(v, out);
            }
        }
        GeneralExpr::Call { callee, args } => {
            collect_expr_protos(callee, out);
            args.iter().for_each(|a| collect_expr_protos(a, out));
        }
        GeneralExpr::BuiltinCall { args, .. } => {
            args.iter().for_each(|a| collect_expr_protos(a, out));
        }
        _ => {}
    }
}

/// Collect all child `ClosureNew { proto_id }` targets referenced anywhere inside `stmts`.
pub(crate) fn collect_child_protos_in_stmts(stmts: &[GeneralStmt]) -> Vec<u32> {
    fn walk(stmts: &[GeneralStmt], out: &mut Vec<u32>) {
        for s in stmts {
            match s {
                GeneralStmt::AssignVar { expr, .. }
                | GeneralStmt::AssignUpval { expr, .. }
                | GeneralStmt::AssignBuf { expr }
                | GeneralStmt::ExprStmt(expr)
                | GeneralStmt::MultiAssignCall { call: expr, .. } => collect_expr_protos(expr, out),
                GeneralStmt::TableSet { table, key, val } => {
                    for e in [table, key, val] {
                        collect_expr_protos(e, out);
                    }
                }
                GeneralStmt::If { cond, then_body, else_body } => {
                    collect_expr_protos(cond, out);
                    walk(then_body, out);
                    walk(else_body, out);
                }
                GeneralStmt::While { cond, body } | GeneralStmt::RepeatUntil { body, cond } => {
                    collect_expr_protos(cond, out);
                    walk(body, out);
                }
                GeneralStmt::ForRange { start, end, step, body, .. } => {
                    for e in [start, end, step] {
                        collect_expr_protos(e, out);
                    }
                    walk(body, out);
                }
                GeneralStmt::ForIn { iter_arg, body, .. } => {
                    collect_expr_protos(iter_arg, out);
                    walk(body, out);
                }
                GeneralStmt::Return(es) => es.iter().for_each(|e| collect_expr_protos(e, out)),
                GeneralStmt::TailCall { callee, args } => {
                    collect_expr_protos(callee, out);
                    args.iter().for_each(|e| collect_expr_protos(e, out));
                }
                GeneralStmt::IfPreambleNotHydrated(body) => walk(body, out),
                _ => {}
            }
        }
    }
    let mut out = Vec::new();
    walk(stmts, &mut out);
    out.sort_unstable();
    out.dedup();
    out
}

/// Collect every dynamically remapped upvalue ID (`local_upvals`, `param_upvals`, `AllocUpvalCell`)
/// across `ir.main_func` and all `ir.sub_funcs`.
pub(crate) fn collect_program_frame_local_upvals(ir: &GeneralIrProgram) -> HashSet<u32> {
    let mut set: HashSet<u32> = ir
        .sub_funcs
        .iter()
        .flat_map(|f| f.local_upvals.iter().copied().chain(f.param_upvals.iter().map(|&(_, u)| u)))
        .collect();
    collect_alloc_upval_cells(&ir.main_func.stmts, &mut set);
    for sub in &ir.sub_funcs {
        collect_alloc_upval_cells(&sub.stmts, &mut set);
    }
    set
}

/// Compute the minimal sorted list of dynamic upvalue IDs captured from enclosing frames by each
/// sub-function in `sub_funcs` (transitively including upvalues required by nested child closures,
/// excluding upvalues allocated by the function itself).
pub(crate) fn compute_proto_captured_upvals(
    sub_funcs: &[GeneralFuncIr],
    frame_local: &HashSet<u32>,
    proto_base: u32,
) -> Vec<Vec<u32>> {
    let n = sub_funcs.len();
    if frame_local.is_empty() || n == 0 {
        return vec![Vec::new(); n];
    }
    let mut own_allocs: Vec<HashSet<u32>> = Vec::with_capacity(n);
    let mut sets: Vec<HashSet<u32>> = Vec::with_capacity(n);
    let mut orders: Vec<Vec<u32>> = Vec::with_capacity(n);
    let mut children: Vec<Vec<usize>> = Vec::with_capacity(n);
    for sf in sub_funcs {
        let mut own: HashSet<u32> = sf
            .local_upvals
            .iter()
            .copied()
            .chain(sf.param_upvals.iter().map(|&(_, u)| u))
            .collect();
        collect_alloc_upval_cells(&sf.stmts, &mut own);
        let (mut used, mut ordered) = filter_func_frame_local_upvals(sf, frame_local);
        used.retain(|u| !own.contains(u));
        ordered.retain(|u| !own.contains(u));
        let ch: Vec<usize> = collect_child_protos_in_stmts(&sf.stmts)
            .into_iter()
            .filter_map(|pid| pid.checked_sub(proto_base).map(|d| d as usize))
            .filter(|&idx| idx < n)
            .collect();
        own_allocs.push(own);
        sets.push(used);
        orders.push(ordered);
        children.push(ch);
    }
    loop {
        let mut changed = false;
        for pid in 0..n {
            for &child in &children[pid] {
                if child == pid {
                    continue;
                }
                let child_uvs: Vec<u32> = orders[child].clone();
                for u in child_uvs {
                    if !own_allocs[pid].contains(&u) && sets[pid].insert(u) {
                        orders[pid].push(u);
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    orders
}

/// Convenience wrapper computing [`compute_proto_captured_upvals`] for every sub-function of `ir`.
pub(crate) fn compute_program_captured_upvals(
    ir: &GeneralIrProgram,
    proto_base: u32,
) -> Vec<Vec<u32>> {
    compute_vm_chunk_captured_upvals(ir, proto_base, None)
}

/// Computes [`compute_proto_captured_upvals`] for every sub-function of `ir`, optionally treating
/// rebased chunk-level upvalues (`chunk_upval_base..ir.num_upvalues`) as captured frame-local cells
/// so `debug.{getupvalue,setupvalue,upvaluejoin}` work uniformly across VM chunks.
pub(crate) fn compute_vm_chunk_captured_upvals(
    ir: &GeneralIrProgram,
    proto_base: u32,
    chunk_upval_base: Option<u32>,
) -> Vec<Vec<u32>> {
    let mut frame_local = collect_program_frame_local_upvals(ir);
    if let Some(ub) = chunk_upval_base {
        frame_local.extend(ub..ir.num_upvalues);
    }
    compute_proto_captured_upvals(&ir.sub_funcs, &frame_local, proto_base)
}

/// Rebase all `ConstStr`, `Upval`, and `ClosureNew` indices inside `ir` to align with a persistent
/// [`super::GeneralHostArena`].
pub(crate) fn rebase_general_program(
    ir: &mut GeneralIrProgram,
    const_map: &[u32],
    upval_base: u32,
    proto_base: u32,
) {
    rebase_func(&mut ir.main_func, const_map, upval_base, proto_base);
    for sub in &mut ir.sub_funcs {
        rebase_sub_func_ir(sub, const_map, upval_base, proto_base);
    }
    ir.num_upvalues = ir.num_upvalues.saturating_add(upval_base);
    ir.constants.clear();
}

/// Rebase a standalone sub-function IR (statements, debug locals, and upvalue lists) to align with
/// `(const_map, upval_base, proto_base)`.
pub(crate) fn rebase_sub_func_ir(
    sub: &mut GeneralFuncIr,
    const_map: &[u32],
    upval_base: u32,
    proto_base: u32,
) {
    rebase_func(sub, const_map, upval_base, proto_base);
    for (_, u) in &mut sub.param_upvals {
        *u = u.saturating_add(upval_base);
    }
    for u in &mut sub.local_upvals {
        *u = u.saturating_add(upval_base);
    }
}

fn rebase_func(func: &mut GeneralFuncIr, const_map: &[u32], upval_base: u32, proto_base: u32) {
    rebase_stmts(&mut func.stmts, const_map, upval_base, proto_base);
    for ld in &mut func.local_debug {
        if let super::ir::DebugLocalSlot::Upval(u) = &mut ld.slot {
            *u = u.saturating_add(upval_base);
        }
    }
}

fn rebase_stmts(stmts: &mut [GeneralStmt], const_map: &[u32], upval_base: u32, proto_base: u32) {
    for stmt in stmts {
        match stmt {
            GeneralStmt::AssignVar { expr, .. }
            | GeneralStmt::AssignBuf { expr }
            | GeneralStmt::ExprStmt(expr) => {
                rebase_expr(expr, const_map, upval_base, proto_base);
            }
            GeneralStmt::AssignUpval { upval, expr } => {
                *upval = upval.saturating_add(upval_base);
                rebase_expr(expr, const_map, upval_base, proto_base);
            }
            GeneralStmt::AllocUpvalCell(u) => {
                *u = u.saturating_add(upval_base);
            }
            GeneralStmt::TableSet { table, key, val } => {
                rebase_expr(table, const_map, upval_base, proto_base);
                rebase_expr(key, const_map, upval_base, proto_base);
                rebase_expr(val, const_map, upval_base, proto_base);
            }
            GeneralStmt::MultiAssignCall { call, targets } => {
                rebase_expr(call, const_map, upval_base, proto_base);
                for target in targets {
                    if let GeneralAssignTarget::Upval(u) = target {
                        *u = u.saturating_add(upval_base);
                    }
                }
            }
            GeneralStmt::If { cond, then_body, else_body } => {
                rebase_expr(cond, const_map, upval_base, proto_base);
                rebase_stmts(then_body, const_map, upval_base, proto_base);
                rebase_stmts(else_body, const_map, upval_base, proto_base);
            }
            GeneralStmt::While { cond, body } | GeneralStmt::RepeatUntil { body, cond } => {
                rebase_expr(cond, const_map, upval_base, proto_base);
                rebase_stmts(body, const_map, upval_base, proto_base);
            }
            GeneralStmt::ForRange { start, end, step, body, .. } => {
                rebase_expr(start, const_map, upval_base, proto_base);
                rebase_expr(end, const_map, upval_base, proto_base);
                rebase_expr(step, const_map, upval_base, proto_base);
                rebase_stmts(body, const_map, upval_base, proto_base);
            }
            GeneralStmt::ForIn { iter_arg, body, .. } => {
                rebase_expr(iter_arg, const_map, upval_base, proto_base);
                rebase_stmts(body, const_map, upval_base, proto_base);
            }
            GeneralStmt::Return(exprs) => {
                for expr in exprs {
                    rebase_expr(expr, const_map, upval_base, proto_base);
                }
            }
            GeneralStmt::TailCall { callee, args } => {
                rebase_expr(callee, const_map, upval_base, proto_base);
                for arg in args {
                    rebase_expr(arg, const_map, upval_base, proto_base);
                }
            }
            GeneralStmt::IfPreambleNotHydrated(body) => {
                rebase_stmts(body, const_map, upval_base, proto_base);
            }
            GeneralStmt::SetDiag(word) => {
                *word = super::runtime::rebase_diag_pair(*word, const_map);
            }
            GeneralStmt::CloseVar(_)
            | GeneralStmt::ClearVar(_)
            | GeneralStmt::SetLine(_)
            | GeneralStmt::Break
            | GeneralStmt::Label(_)
            | GeneralStmt::Goto(_) => {}
        }
    }
}

fn rebase_expr(expr: &mut GeneralExpr, const_map: &[u32], upval_base: u32, proto_base: u32) {
    match expr {
        GeneralExpr::ConstStr(sid) => {
            if let Some(&mapped) = const_map.get(*sid as usize) {
                *sid = mapped;
            }
        }
        GeneralExpr::Upval(u) => {
            *u = u.saturating_add(upval_base);
        }
        GeneralExpr::ClosureNew { proto_id } => {
            *proto_id = proto_id.saturating_add(proto_base);
        }
        GeneralExpr::SingleVal(inner) | GeneralExpr::Unary { expr: inner, .. } => {
            rebase_expr(inner, const_map, upval_base, proto_base);
        }
        GeneralExpr::Binary { lhs, rhs, .. } | GeneralExpr::TableGet { table: lhs, key: rhs } => {
            rebase_expr(lhs, const_map, upval_base, proto_base);
            rebase_expr(rhs, const_map, upval_base, proto_base);
        }
        GeneralExpr::TableNew { array_items, map_items } => {
            for item in array_items {
                rebase_expr(item, const_map, upval_base, proto_base);
            }
            for (k, v) in map_items {
                rebase_expr(k, const_map, upval_base, proto_base);
                rebase_expr(v, const_map, upval_base, proto_base);
            }
        }
        GeneralExpr::BuiltinCall { args, .. } => {
            for arg in args {
                rebase_expr(arg, const_map, upval_base, proto_base);
            }
        }
        GeneralExpr::Call { callee, args } => {
            rebase_expr(callee, const_map, upval_base, proto_base);
            for arg in args {
                rebase_expr(arg, const_map, upval_base, proto_base);
            }
        }
        GeneralExpr::Nil
        | GeneralExpr::Bool(_)
        | GeneralExpr::Int(_)
        | GeneralExpr::FloatBits(_)
        | GeneralExpr::Var(_)
        | GeneralExpr::GetBuf
        | GeneralExpr::GetMaxSize
        | GeneralExpr::VarargFirst
        | GeneralExpr::GetGlobalEnv
        | GeneralExpr::GetMultiRet(_) => {}
    }
}

pub(crate) fn mark_uninit_reads_in_expr(
    expr: &GeneralExpr,
    init: &[bool],
    disqualified: &mut [bool],
) {
    match expr {
        GeneralExpr::Var(v) => {
            if (*v as usize) < init.len() && !init[*v as usize] {
                disqualified[*v as usize] = true;
            }
        }
        GeneralExpr::Unary { expr: inner, .. } | GeneralExpr::SingleVal(inner) => {
            mark_uninit_reads_in_expr(inner, init, disqualified);
        }
        GeneralExpr::Binary { lhs, rhs, .. } | GeneralExpr::TableGet { table: lhs, key: rhs } => {
            mark_uninit_reads_in_expr(lhs, init, disqualified);
            mark_uninit_reads_in_expr(rhs, init, disqualified);
        }
        GeneralExpr::TableNew { array_items, map_items } => {
            array_items.iter().for_each(|e| mark_uninit_reads_in_expr(e, init, disqualified));
            for (k, v) in map_items {
                mark_uninit_reads_in_expr(k, init, disqualified);
                mark_uninit_reads_in_expr(v, init, disqualified);
            }
        }
        GeneralExpr::Call { callee, args } => {
            mark_uninit_reads_in_expr(callee, init, disqualified);
            args.iter().for_each(|a| mark_uninit_reads_in_expr(a, init, disqualified));
        }
        GeneralExpr::BuiltinCall { args, .. } => {
            args.iter().for_each(|a| mark_uninit_reads_in_expr(a, init, disqualified));
        }
        _ => {}
    }
}

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
struct LabelStructScan {
    next_block: u32,
    label_pos: Vec<Option<(u32, usize)>>,
    gotos: Vec<(u32, Vec<(u32, usize)>)>,
    duplicate_label: bool,
}

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
fn scan_label_structure(
    stmts: &[GeneralStmt],
    chain: &mut Vec<(u32, usize)>,
    scan: &mut LabelStructScan,
) {
    let block_id = scan.next_block;
    scan.next_block = scan.next_block.saturating_add(1);
    for (idx, stmt) in stmts.iter().enumerate() {
        chain.push((block_id, idx));
        match stmt {
            GeneralStmt::Label(lbl) => {
                if let Some(slot) = scan.label_pos.get_mut(*lbl as usize) {
                    if slot.is_some() {
                        scan.duplicate_label = true;
                    } else {
                        *slot = Some((block_id, idx));
                    }
                } else {
                    scan.duplicate_label = true;
                }
            }
            GeneralStmt::Goto(lbl) => scan.gotos.push((*lbl, chain.clone())),
            GeneralStmt::If { then_body, else_body, .. } => {
                scan_label_structure(then_body, chain, scan);
                scan_label_structure(else_body, chain, scan);
            }
            GeneralStmt::While { body, .. }
            | GeneralStmt::RepeatUntil { body, .. }
            | GeneralStmt::ForRange { body, .. }
            | GeneralStmt::ForIn { body, .. }
            | GeneralStmt::IfPreambleNotHydrated(body) => {
                scan_label_structure(body, chain, scan);
            }
            _ => {}
        }
        chain.pop();
    }
}

/// Return `true` iff every `GeneralStmt::Goto(lbl)` in `stmts` jumps strictly forward to a
/// `GeneralStmt::Label(lbl)` in the same or an enclosing statement list (never backward and never
/// jumping into a branch or loop from outside), allowing `int_ssa`/`float_ssa` promotion on
/// `goto continue` / forward-break patterns.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) fn labels_are_forward_structured(stmts: &[GeneralStmt], num_labels: u32) -> bool {
    if num_labels == 0 {
        return true;
    }
    let mut scan = LabelStructScan {
        next_block: 0,
        label_pos: vec![None; num_labels as usize],
        gotos: Vec::new(),
        duplicate_label: false,
    };
    let mut chain = Vec::new();
    scan_label_structure(stmts, &mut chain, &mut scan);
    if scan.duplicate_label {
        return false;
    }
    for (lbl, goto_chain) in &scan.gotos {
        let Some((lbl_block, lbl_idx)) = scan.label_pos.get(*lbl as usize).copied().flatten()
        else {
            return false;
        };
        if !goto_chain.iter().any(|&(b, s_idx)| b == lbl_block && s_idx < lbl_idx) {
            return false;
        }
    }
    true
}

pub(crate) fn mark_uninit_reads_in_stmts(
    stmts: &[GeneralStmt],
    init: &mut [bool],
    disqualified: &mut [bool],
) {
    mark_uninit_reads_with_labels(stmts, 0, init, disqualified);
}

/// Forward-structured uninitialized-read analysis that merges `init` bitsets across forward
/// `Goto(lbl)` -> `Label(lbl)` edges so variables skipped by a `goto` are disqualified cleanly.
pub(crate) fn mark_uninit_reads_with_labels(
    stmts: &[GeneralStmt],
    num_labels: u32,
    init: &mut [bool],
    disqualified: &mut [bool],
) {
    let mut label_in_init: Vec<Option<Vec<bool>>> = vec![None; num_labels as usize];
    let _ = walk_uninit_reads_in_stmts(stmts, init, disqualified, &mut label_in_init);
}

fn merge_init_into_label(label_in_init: &mut [Option<Vec<bool>>], lbl: u32, cur: &[bool]) {
    let Some(slot) = label_in_init.get_mut(lbl as usize) else {
        return;
    };
    match slot {
        Some(prev) => {
            for (p, &c) in prev.iter_mut().zip(cur.iter()) {
                *p = *p && c;
            }
        }
        None => *slot = Some(cur.to_vec()),
    }
}

fn walk_uninit_reads_in_stmts(
    stmts: &[GeneralStmt],
    init: &mut [bool],
    disqualified: &mut [bool],
    label_in_init: &mut [Option<Vec<bool>>],
) -> bool {
    let mut reachable = true;
    for stmt in stmts {
        if let GeneralStmt::Label(lbl) = stmt {
            if let Some(incoming) = label_in_init.get_mut(*lbl as usize).and_then(Option::take) {
                if !reachable {
                    init.copy_from_slice(&incoming);
                    reachable = true;
                } else {
                    for (slot, &inc) in init.iter_mut().zip(incoming.iter()) {
                        *slot = *slot && inc;
                    }
                }
            }
            continue;
        }
        if !reachable {
            continue;
        }
        if !walk_uninit_single_stmt(stmt, init, disqualified, label_in_init) {
            reachable = false;
        }
    }
    reachable
}

fn walk_uninit_if_stmt(
    cond: &GeneralExpr,
    then_body: &[GeneralStmt],
    else_body: &[GeneralStmt],
    init: &mut [bool],
    disqualified: &mut [bool],
    label_in_init: &mut [Option<Vec<bool>>],
) -> bool {
    mark_uninit_reads_in_expr(cond, init, disqualified);
    let (mut t_init, mut e_init) = (init.to_vec(), init.to_vec());
    let t_reach = walk_uninit_reads_in_stmts(then_body, &mut t_init, disqualified, label_in_init);
    let e_reach = walk_uninit_reads_in_stmts(else_body, &mut e_init, disqualified, label_in_init);
    match (t_reach, e_reach) {
        (true, true) => {
            for (slot, (&ti, &ei)) in init.iter_mut().zip(t_init.iter().zip(e_init.iter())) {
                *slot = ti && ei;
            }
            true
        }
        (true, false) => {
            init.copy_from_slice(&t_init);
            true
        }
        (false, true) => {
            init.copy_from_slice(&e_init);
            true
        }
        (false, false) => false,
    }
}

fn walk_uninit_single_stmt(
    stmt: &GeneralStmt,
    init: &mut [bool],
    disqualified: &mut [bool],
    label_in_init: &mut [Option<Vec<bool>>],
) -> bool {
    match stmt {
        GeneralStmt::AssignVar { var, expr } => {
            mark_uninit_reads_in_expr(expr, init, disqualified);
            if (*var as usize) < init.len() {
                init[*var as usize] = true;
            }
        }
        GeneralStmt::AssignUpval { expr, .. }
        | GeneralStmt::AssignBuf { expr }
        | GeneralStmt::ExprStmt(expr) => mark_uninit_reads_in_expr(expr, init, disqualified),
        GeneralStmt::TableSet { table, key, val } => {
            for e in [table, key, val] {
                mark_uninit_reads_in_expr(e, init, disqualified);
            }
        }
        GeneralStmt::MultiAssignCall { call, targets } => {
            walk_uninit_multi_assign(call, targets, init, disqualified);
        }
        GeneralStmt::If { cond, then_body, else_body } => {
            return walk_uninit_if_stmt(
                cond,
                then_body,
                else_body,
                init,
                disqualified,
                label_in_init,
            );
        }
        GeneralStmt::While { cond, body } => {
            mark_uninit_reads_in_expr(cond, init, disqualified);
            let mut b_init = init.to_vec();
            let _ = walk_uninit_reads_in_stmts(body, &mut b_init, disqualified, label_in_init);
        }
        GeneralStmt::RepeatUntil { body, cond } => {
            let mut b_init = init.to_vec();
            if walk_uninit_reads_in_stmts(body, &mut b_init, disqualified, label_in_init) {
                mark_uninit_reads_in_expr(cond, &b_init, disqualified);
            }
        }
        GeneralStmt::ForRange { loop_var, start, end, step, body } => {
            for e in [start, end, step] {
                mark_uninit_reads_in_expr(e, init, disqualified);
            }
            let mut b_init = init.to_vec();
            if (*loop_var as usize) < b_init.len() {
                b_init[*loop_var as usize] = true;
            }
            let _ = walk_uninit_reads_in_stmts(body, &mut b_init, disqualified, label_in_init);
        }
        GeneralStmt::ForIn { key_var, val_vars, closer_var, iter_arg, body, .. } => {
            walk_uninit_for_in(
                (*key_var, val_vars, *closer_var),
                iter_arg,
                body,
                init,
                disqualified,
                label_in_init,
            );
        }
        GeneralStmt::Return(exprs) => {
            exprs.iter().for_each(|e| mark_uninit_reads_in_expr(e, init, disqualified));
            return false;
        }
        GeneralStmt::TailCall { callee, args } => {
            mark_uninit_reads_in_expr(callee, init, disqualified);
            args.iter().for_each(|e| mark_uninit_reads_in_expr(e, init, disqualified));
            return false;
        }
        GeneralStmt::IfPreambleNotHydrated(body) => {
            let mut b_init = init.to_vec();
            let _ = walk_uninit_reads_in_stmts(body, &mut b_init, disqualified, label_in_init);
        }
        GeneralStmt::CloseVar(v) => {
            if (*v as usize) < init.len() && !init[*v as usize] {
                disqualified[*v as usize] = true;
            }
        }
        GeneralStmt::Goto(lbl) => {
            merge_init_into_label(label_in_init, *lbl, init);
            return false;
        }
        GeneralStmt::Break => return false,
        GeneralStmt::AllocUpvalCell(_)
        | GeneralStmt::Label(_)
        | GeneralStmt::ClearVar(_)
        | GeneralStmt::SetLine(_)
        | GeneralStmt::SetDiag(_) => {}
    }
    true
}

fn walk_uninit_multi_assign(
    call: &GeneralExpr,
    targets: &[GeneralAssignTarget],
    init: &mut [bool],
    disqualified: &mut [bool],
) {
    mark_uninit_reads_in_expr(call, init, disqualified);
    for t in targets {
        if let GeneralAssignTarget::TableField { table_var, key_var } = t {
            for &tv in [table_var, key_var] {
                if (tv as usize) < init.len() && !init[tv as usize] {
                    disqualified[tv as usize] = true;
                }
            }
        } else if let GeneralAssignTarget::Var(v) = t {
            if (*v as usize) < init.len() {
                init[*v as usize] = true;
            }
        }
    }
}

fn walk_uninit_for_in(
    vars: (u32, &[u32], Option<u32>),
    iter_arg: &GeneralExpr,
    body: &[GeneralStmt],
    init: &mut [bool],
    disqualified: &mut [bool],
    label_in_init: &mut [Option<Vec<bool>>],
) {
    let (key_var, val_vars, closer_var) = vars;
    mark_uninit_reads_in_expr(iter_arg, init, disqualified);
    if let Some(cv) = closer_var {
        if (cv as usize) < init.len() {
            init[cv as usize] = true;
        }
    }
    let mut b_init = init.to_vec();
    for &v in std::iter::once(&key_var).chain(val_vars.iter()) {
        if (v as usize) < b_init.len() {
            b_init[v as usize] = true;
        }
    }
    let _ = walk_uninit_reads_in_stmts(body, &mut b_init, disqualified, label_in_init);
}
