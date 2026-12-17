//! Class/Metatable Inlining, Read-Only Preamble Folding, Store-to-Load Record Forwarding,
//! and Mutable-Field Scalar Replacement of Aggregates (SRA) (`general::opt_sra`).

mod class_scan;
mod mt_escape;
mod records;

pub(crate) use self::class_scan::{check_non_top_mutations, check_sub_func_upval_mutations};
use self::class_scan::{collect_static_class_tables, propagate_readonly_preamble_scalars};
use self::mt_escape::collect_var_metatables;

use std::collections::{HashMap, HashSet};

pub(crate) use self::records::{
    extract_sra_record_map, is_infallible_dead_local_with_classes, is_proven_non_table_primitive,
    scalarize_non_escaping_records, SraRecordShape,
};
use crate::jit::mutator_jit::lua_parser::LuaTok;

use super::opt::{
    collect_func_closure_bindings, demote_unshared_main_upvals,
    eliminate_dead_class_tables_and_subfuncs, eliminate_dead_locals_with_classes,
    expr_references_binding, inline_helper_calls, stmts_reference_proto,
};
use super::{GeneralAssignTarget, GeneralExpr, GeneralFuncIr, GeneralIrProgram, GeneralStmt};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum BindingKey {
    Var(u32),
    Upval(u32),
}

#[derive(Debug, Clone, Default)]
pub(crate) struct StaticClassTable {
    pub(crate) self_index: bool,
    pub(crate) has_custom_index: bool,
    pub(crate) has_newindex: bool,
    pub(crate) has_gc: bool,
    pub(crate) methods: HashMap<u32, u32>,
    pub(crate) consts: HashMap<u32, GeneralExpr>,
}

fn single_return_expr(stmts: &[GeneralStmt]) -> Option<&GeneralExpr> {
    let mut non_meta = stmts.iter().filter(|s| {
        !matches!(s, GeneralStmt::SetLine(_) | GeneralStmt::SetDiag(_) | GeneralStmt::ClearVar(_))
    });
    let (Some(GeneralStmt::Return(rets)), None) = (non_meta.next(), non_meta.next()) else {
        return None;
    };
    if rets.len() == 1 {
        Some(&rets[0])
    } else {
        None
    }
}

fn extract_pure_closure_preamble(stmts: &[GeneralStmt]) -> Option<Vec<GeneralStmt>> {
    let mut out = Vec::new();
    for s in stmts {
        match s {
            GeneralStmt::SetLine(_) | GeneralStmt::SetDiag(_) | GeneralStmt::ClearVar(_) => {}
            GeneralStmt::AssignUpval { upval, expr: GeneralExpr::ClosureNew { proto_id } } => {
                out.push(GeneralStmt::AssignUpval {
                    upval: *upval,
                    expr: GeneralExpr::ClosureNew { proto_id: *proto_id },
                });
            }
            GeneralStmt::IfPreambleNotHydrated(inner) => {
                out.extend(extract_pure_closure_preamble(inner)?);
            }
            _ => return None,
        }
    }
    Some(out)
}

fn stmts_write_any_upval(stmts: &[GeneralStmt], targets: &std::collections::HashSet<u32>) -> bool {
    stmts.iter().any(|s| match s {
        GeneralStmt::AssignUpval { upval, .. } => targets.contains(upval),
        GeneralStmt::MultiAssignCall { targets: ts, .. } => ts
            .iter()
            .any(|t| matches!(t, super::GeneralAssignTarget::Upval(u) if targets.contains(u))),
        GeneralStmt::If { then_body, else_body, .. } => {
            stmts_write_any_upval(then_body, targets) || stmts_write_any_upval(else_body, targets)
        }
        GeneralStmt::While { body, .. }
        | GeneralStmt::RepeatUntil { body, .. }
        | GeneralStmt::ForRange { body, .. }
        | GeneralStmt::ForIn { body, .. }
        | GeneralStmt::IfPreambleNotHydrated(body) => stmts_write_any_upval(body, targets),
        _ => false,
    })
}

fn detect_chunk_wrapper_entry(prog: &GeneralIrProgram) -> Option<(u32, Vec<GeneralStmt>)> {
    let mf = &prog.main_func;
    if mf.num_vars != 0
        || mf.num_labels != 0
        || !mf.param_vars.is_empty()
        || !mf.local_upvals.is_empty()
        || !mf.param_upvals.is_empty()
    {
        return None;
    }
    let non_meta: Vec<&GeneralStmt> = mf
        .stmts
        .iter()
        .filter(|s| {
            !matches!(
                s,
                GeneralStmt::SetLine(_) | GeneralStmt::SetDiag(_) | GeneralStmt::ClearVar(_)
            )
        })
        .collect();
    let (GeneralStmt::Return(rets), pre_slice) = non_meta.split_last()? else {
        return None;
    };
    if rets.len() != 1 {
        return None;
    }
    let GeneralExpr::ClosureNew { proto_id } = rets[0] else {
        return None;
    };
    let pid = proto_id;
    if (pid as usize) >= prog.sub_funcs.len() {
        return None;
    }
    let mut preamble_stmts = Vec::new();
    let mut preamble_uvs = std::collections::HashSet::new();
    for &s in pre_slice {
        match s {
            GeneralStmt::AssignUpval { upval, expr: GeneralExpr::ClosureNew { proto_id: fp } } => {
                preamble_uvs.insert(*upval);
                preamble_stmts.push(GeneralStmt::AssignUpval {
                    upval: *upval,
                    expr: GeneralExpr::ClosureNew { proto_id: *fp },
                });
            }
            GeneralStmt::IfPreambleNotHydrated(inner) => {
                for ps in extract_pure_closure_preamble(inner)? {
                    if let GeneralStmt::AssignUpval { upval, .. } = ps {
                        preamble_uvs.insert(upval);
                    }
                    preamble_stmts.push(ps);
                }
            }
            _ => return None,
        }
    }
    if prog.num_persistent_upvalues != 0 && preamble_stmts.is_empty() {
        return None;
    }
    if !preamble_uvs.is_empty()
        && prog.sub_funcs.iter().any(|sf| stmts_write_any_upval(&sf.stmts, &preamble_uvs))
    {
        return None;
    }
    if prog.sub_funcs.iter().any(|sf| stmts_reference_proto(&sf.stmts, pid)) {
        return None;
    }
    Some((pid, preamble_stmts))
}

fn empty_func_ir() -> GeneralFuncIr {
    GeneralFuncIr {
        num_vars: 0,
        num_params: 0,
        param_vars: Vec::new(),
        param_upvals: Vec::new(),
        local_upvals: Vec::new(),
        is_vararg: false,
        num_labels: 0,
        debug_name: None,
        linedefined: 0,
        lastlinedefined: 0,
        param_names: Vec::new(),
        local_debug: Vec::new(),
        stmts: Vec::new(),
    }
}

/// Run preamble constant folding, helper inlining, static class resolution, and mutable-field SRA.
///
/// When `prog` uses the `Lua` / `LuaFunction` chunk-wrapper form (`main_func` is solely
/// `return ClosureNew(entry_pid)`), temporarily promotes `sub_funcs[entry_pid]` into `main_func`
/// so chunk-local classes, records, and helper functions receive full devirtualization and SRA.
pub fn optimize_classes_inlining_and_sra(prog: &mut GeneralIrProgram) {
    if let Some((entry_pid, preamble_stmts)) = detect_chunk_wrapper_entry(prog) {
        let mut promoted =
            core::mem::replace(&mut prog.sub_funcs[entry_pid as usize], empty_func_ir());
        let injected_preamble = !preamble_stmts.is_empty();
        if injected_preamble {
            promoted.stmts.insert(0, GeneralStmt::IfPreambleNotHydrated(preamble_stmts));
        }
        let saved_wrapper = core::mem::replace(&mut prog.main_func, promoted);
        optimize_classes_inlining_and_sra_inner(prog);
        if injected_preamble
            && matches!(prog.main_func.stmts.first(), Some(GeneralStmt::IfPreambleNotHydrated(_)))
        {
            prog.main_func.stmts.remove(0);
        }
        prog.sub_funcs[entry_pid as usize] = core::mem::replace(&mut prog.main_func, saved_wrapper);
        return;
    }
    optimize_classes_inlining_and_sra_inner(prog);
}

fn optimize_classes_inlining_and_sra_inner(prog: &mut GeneralIrProgram) {
    propagate_readonly_preamble_scalars(prog);
    if !prog.sub_funcs.is_empty() {
        for _ in 0..2 {
            inline_helper_calls(prog);
            demote_unshared_main_upvals(prog);
        }
        propagate_readonly_preamble_scalars(prog);
    } else {
        demote_unshared_main_upvals(prog);
    }
    let classes = collect_static_class_tables(prog);
    let empty_inherited = HashMap::new();
    let main_fn_bindings = collect_func_closure_bindings(
        &prog.main_func,
        prog.num_persistent_upvalues,
        &prog.sub_funcs,
        &empty_inherited,
    );
    let shared_upval_fns: HashMap<BindingKey, u32> = main_fn_bindings
        .iter()
        .filter(|(k, _)| matches!(k, BindingKey::Upval(_)))
        .map(|(&k, &v)| (k, v))
        .collect();
    if !prog.sub_funcs.is_empty() {
        inline_within_sub_funcs(prog, &classes, &shared_upval_fns);
    }

    for _ in 0..2 {
        let mut main_stmts = std::mem::take(&mut prog.main_func.stmts);
        let mut copy_aliases = if prog.main_func.num_labels == 0 {
            find_single_copy_aliases(&main_stmts, &prog.main_func.param_vars)
        } else {
            HashMap::new()
        };
        let var_mts = collect_var_metatables(&main_stmts, prog, &classes, &copy_aliases);
        copy_aliases.retain(|dst, src| var_mts.get(dst) == var_mts.get(src));
        if !classes.is_empty()
            || !copy_aliases.is_empty()
            || !var_mts.is_empty()
            || !main_fn_bindings.is_empty()
        {
            let rw_env = RewriteEnv {
                prog,
                classes: &classes,
                fn_bindings: &main_fn_bindings,
                var_mts: &var_mts,
                copy_aliases: &copy_aliases,
                caller_pid: None,
            };
            rewrite_stmt_list_with_inlining(&mut main_stmts, &rw_env);
        }
        prog.main_func.stmts = main_stmts;
        if !prog.sub_funcs.is_empty() {
            inline_helper_calls(prog);
        }
        eliminate_dead_locals_with_classes(&mut prog.main_func, &classes);
    }

    scalarize_non_escaping_records(&mut prog.main_func, &classes);
    let sub_classes: HashMap<BindingKey, StaticClassTable> = classes
        .iter()
        .filter(|(k, _)| matches!(k, BindingKey::Upval(_)))
        .map(|(&k, v)| (k, v.clone()))
        .collect();
    for sub in &mut prog.sub_funcs {
        eliminate_dead_locals_with_classes(sub, &sub_classes);
        scalarize_non_escaping_records(sub, &sub_classes);
    }
    eliminate_dead_locals_with_classes(&mut prog.main_func, &classes);
    eliminate_dead_class_tables_and_subfuncs(prog, &classes);
    if demote_unshared_main_upvals(prog) {
        let refreshed = collect_static_class_tables(prog);
        scalarize_non_escaping_records(&mut prog.main_func, &refreshed);
        eliminate_dead_locals_with_classes(&mut prog.main_func, &refreshed);
    }
}

#[derive(Clone, Copy)]
struct RewriteEnv<'a> {
    prog: &'a GeneralIrProgram,
    classes: &'a HashMap<BindingKey, StaticClassTable>,
    fn_bindings: &'a HashMap<BindingKey, u32>,
    var_mts: &'a HashMap<u32, BindingKey>,
    copy_aliases: &'a HashMap<u32, u32>,
    caller_pid: Option<u32>,
}

pub(crate) fn binding_of_expr(expr: &GeneralExpr) -> Option<BindingKey> {
    match expr {
        GeneralExpr::Var(v) => Some(BindingKey::Var(*v)),
        GeneralExpr::Upval(u) => Some(BindingKey::Upval(*u)),
        _ => None,
    }
}

fn inline_within_sub_funcs(
    prog: &mut GeneralIrProgram,
    classes: &HashMap<BindingKey, StaticClassTable>,
    shared_upval_fns: &HashMap<BindingKey, u32>,
) {
    let sub_classes: HashMap<BindingKey, StaticClassTable> = classes
        .iter()
        .filter(|(k, _)| matches!(k, BindingKey::Upval(_)))
        .map(|(&k, v)| (k, v.clone()))
        .collect();
    for idx in 0..prog.sub_funcs.len() {
        let sub_fns = collect_func_closure_bindings(
            &prog.sub_funcs[idx],
            prog.num_persistent_upvalues,
            &prog.sub_funcs,
            shared_upval_fns,
        );
        let mut stmts = std::mem::take(&mut prog.sub_funcs[idx].stmts);
        let mut aliases = if prog.sub_funcs[idx].num_labels == 0 {
            find_single_copy_aliases(&stmts, &prog.sub_funcs[idx].param_vars)
        } else {
            HashMap::new()
        };
        let mts = collect_var_metatables(&stmts, prog, &sub_classes, &aliases);
        aliases.retain(|dst, src| mts.get(dst) == mts.get(src));
        let rw_env = RewriteEnv {
            prog,
            classes: &sub_classes,
            fn_bindings: &sub_fns,
            var_mts: &mts,
            copy_aliases: &aliases,
            caller_pid: Some(idx as u32),
        };
        rewrite_stmt_list_with_inlining(&mut stmts, &rw_env);
        prog.sub_funcs[idx].stmts = stmts;
    }
}

fn find_single_copy_aliases(stmts: &[GeneralStmt], param_vars: &[u32]) -> HashMap<u32, u32> {
    let mut write_counts: HashMap<u32, usize> = HashMap::new();
    for &pv in param_vars {
        *write_counts.entry(pv).or_insert(0) += 1;
    }
    let mut copy_src: HashMap<u32, u32> = HashMap::new();
    count_all_var_writes(stmts, &mut write_counts, &mut copy_src);
    copy_src.retain(|dst, src| {
        dst != src
            && write_counts.get(dst).copied() == Some(1)
            && write_counts.get(src).copied().unwrap_or(0) >= 1
    });
    if copy_src.is_empty() {
        return copy_src;
    }
    let mut valid = HashSet::new();
    super::opt::inline_collect_valid_block_copy_aliases(stmts, stmts, &copy_src, &mut valid);
    copy_src.retain(|dst, _| valid.contains(dst));
    copy_src
}

fn count_all_var_writes(
    stmts: &[GeneralStmt],
    counts: &mut HashMap<u32, usize>,
    copy_src: &mut HashMap<u32, u32>,
) {
    for stmt in stmts {
        match stmt {
            GeneralStmt::AssignVar { var, expr } => {
                *counts.entry(*var).or_insert(0) += 1;
                if let GeneralExpr::Var(src) = expr {
                    copy_src.insert(*var, *src);
                }
            }
            GeneralStmt::MultiAssignCall { targets, .. } => {
                for t in targets {
                    if let GeneralAssignTarget::Var(v) = t {
                        *counts.entry(*v).or_insert(0) += 1;
                    }
                }
            }
            GeneralStmt::If { then_body, else_body, .. } => {
                count_all_var_writes(then_body, counts, copy_src);
                count_all_var_writes(else_body, counts, copy_src);
            }
            GeneralStmt::While { body, .. }
            | GeneralStmt::RepeatUntil { body, .. }
            | GeneralStmt::IfPreambleNotHydrated(body) => {
                count_all_var_writes(body, counts, copy_src);
            }
            GeneralStmt::ForRange { loop_var, body, .. } => {
                *counts.entry(*loop_var).or_insert(0) += 1;
                count_all_var_writes(body, counts, copy_src);
            }
            GeneralStmt::ForIn { key_var, val_vars, body, .. } => {
                *counts.entry(*key_var).or_insert(0) += 1;
                for &vv in val_vars {
                    *counts.entry(vv).or_insert(0) += 1;
                }
                count_all_var_writes(body, counts, copy_src);
            }
            _ => {}
        }
    }
}

/// Resolve the binary metamethod proto for `lhs op rhs` only when dispatch order is proven sound:
/// - `lhs` has static class `l_bk` defining `mm_name`, OR
/// - `lhs` has static class `l_bk` NOT defining `mm_name` and `rhs` has `r_bk` defining `mm_name`, OR
/// - `lhs` is a proven non-table primitive and `rhs` has static class `r_bk` defining `mm_name`.
pub(super) fn resolve_sound_binary_mm(
    op: &LuaTok,
    lhs: &GeneralExpr,
    rhs: &GeneralExpr,
    prog: &GeneralIrProgram,
    classes: &HashMap<BindingKey, StaticClassTable>,
    var_mts: &HashMap<u32, BindingKey>,
) -> Option<u32> {
    let mm_name = binary_op_mm_name(op)?;
    if let Some(l_bk) = infer_expr_metatable(lhs, prog, classes, var_mts) {
        if let Some(pid) = find_class_mm(prog, classes, l_bk, mm_name) {
            return Some(pid);
        }
        let r_bk = infer_expr_metatable(rhs, prog, classes, var_mts)?;
        return find_class_mm(prog, classes, r_bk, mm_name);
    }
    if is_proven_non_table_primitive(lhs) {
        let r_bk = infer_expr_metatable(rhs, prog, classes, var_mts)?;
        return find_class_mm(prog, classes, r_bk, mm_name);
    }
    None
}

pub(super) fn infer_expr_metatable(
    expr: &GeneralExpr,
    prog: &GeneralIrProgram,
    classes: &HashMap<BindingKey, StaticClassTable>,
    var_mts: &HashMap<u32, BindingKey>,
) -> Option<BindingKey> {
    match expr {
        GeneralExpr::Var(v) => var_mts.get(v).copied(),
        GeneralExpr::BuiltinCall { name, args } if name == "setmetatable" && args.len() == 2 => {
            let bk = binding_of_expr(&args[1])?;
            let cls = classes.get(&bk)?;
            if let GeneralExpr::TableNew { map_items, .. } = &args[0] {
                if map_items.iter().any(|(k, _)| {
                    matches!(k, GeneralExpr::ConstStr(id) if cls.methods.contains_key(id) || cls.consts.contains_key(id))
                }) {
                    return None;
                }
            } else {
                return None;
            }
            Some(bk)
        }
        GeneralExpr::Binary { op, lhs, rhs } => {
            let pid = resolve_sound_binary_mm(op, lhs, rhs, prog, classes, var_mts)?;
            let sub = prog.sub_funcs.get(pid as usize)?;
            if let Some(ret_e) = single_return_expr(&sub.stmts) {
                return infer_expr_metatable(ret_e, prog, classes, var_mts);
            }
            None
        }
        GeneralExpr::Call { callee, .. } => {
            let pid = match &**callee {
                GeneralExpr::ClosureNew { proto_id } => *proto_id,
                GeneralExpr::TableGet { table, key } => {
                    let bk = binding_of_expr(table)?;
                    let GeneralExpr::ConstStr(k_id) = **key else {
                        return None;
                    };
                    *classes.get(&bk)?.methods.get(&k_id)?
                }
                _ => return None,
            };
            let sub = prog.sub_funcs.get(pid as usize)?;
            if let Some(GeneralExpr::BuiltinCall { name, args }) = single_return_expr(&sub.stmts) {
                if name == "setmetatable" && args.len() == 2 {
                    let bk = binding_of_expr(&args[1])?;
                    let cls = classes.get(&bk)?;
                    if let GeneralExpr::TableNew { map_items, .. } = &args[0] {
                        let shadows = map_items.iter().any(|(k, _)| {
                            matches!(k, GeneralExpr::ConstStr(id) if cls.methods.contains_key(id) || cls.consts.contains_key(id))
                        });
                        if !shadows {
                            return Some(bk);
                        }
                    }
                }
            }
            None
        }
        _ => None,
    }
}

fn rewrite_stmt_list_with_inlining(stmts: &mut [GeneralStmt], env: &RewriteEnv<'_>) {
    let rw = |e: &mut GeneralExpr| {
        *e = rewrite_expr(std::mem::replace(e, GeneralExpr::Nil), env, 0);
    };
    for stmt in stmts.iter_mut() {
        match stmt {
            GeneralStmt::AssignVar { expr, .. }
            | GeneralStmt::AssignUpval { expr, .. }
            | GeneralStmt::AssignBuf { expr }
            | GeneralStmt::ExprStmt(expr)
            | GeneralStmt::MultiAssignCall { call: expr, .. } => rw(expr),
            GeneralStmt::TableSet { table, key, val } => {
                rw(table);
                rw(key);
                rw(val);
            }
            GeneralStmt::If { cond, then_body, else_body } => {
                rw(cond);
                rewrite_stmt_list_with_inlining(then_body, env);
                rewrite_stmt_list_with_inlining(else_body, env);
            }
            GeneralStmt::While { cond, body } | GeneralStmt::RepeatUntil { body, cond } => {
                rw(cond);
                rewrite_stmt_list_with_inlining(body, env);
            }
            GeneralStmt::ForRange { start, end, step, body, .. } => {
                rw(start);
                rw(end);
                rw(step);
                rewrite_stmt_list_with_inlining(body, env);
            }
            GeneralStmt::ForIn { iter_arg, body, .. } => {
                rw(iter_arg);
                rewrite_stmt_list_with_inlining(body, env);
            }
            GeneralStmt::Return(exprs) => exprs.iter_mut().for_each(&rw),
            GeneralStmt::TailCall { callee, args } => {
                rw(callee);
                args.iter_mut().for_each(&rw);
            }
            GeneralStmt::IfPreambleNotHydrated(body) => {
                rewrite_stmt_list_with_inlining(body, env);
            }
            _ => {}
        }
    }
}

fn rewrite_expr(expr: GeneralExpr, env: &RewriteEnv<'_>, depth: usize) -> GeneralExpr {
    if depth > 6 {
        return expr;
    }
    let next_d = depth + 1;
    match expr {
        GeneralExpr::Var(v) => GeneralExpr::Var(env.copy_aliases.get(&v).copied().unwrap_or(v)),
        GeneralExpr::SingleVal(inner) => {
            GeneralExpr::SingleVal(Box::new(rewrite_expr(*inner, env, next_d)))
        }
        GeneralExpr::TableNew { array_items, map_items } => GeneralExpr::TableNew {
            array_items: array_items.into_iter().map(|e| rewrite_expr(e, env, next_d)).collect(),
            map_items: map_items
                .into_iter()
                .map(|(k, v)| (rewrite_expr(k, env, next_d), rewrite_expr(v, env, next_d)))
                .collect(),
        },
        GeneralExpr::TableGet { table, key } => {
            let t = rewrite_expr(*table, env, next_d);
            let k = rewrite_expr(*key, env, next_d);
            fold_table_get(t, k, env.classes, env.var_mts, &env.prog.constants)
        }
        GeneralExpr::Unary { op, expr: inner } => {
            let e = rewrite_expr(*inner, env, next_d);
            if op == LuaTok::Minus {
                if let Some(bk) = infer_expr_metatable(&e, env.prog, env.classes, env.var_mts) {
                    if let Some(pid) = find_class_mm(env.prog, env.classes, bk, b"__unm") {
                        let call = GeneralExpr::Call {
                            callee: Box::new(GeneralExpr::ClosureNew { proto_id: pid }),
                            args: vec![e.clone(), e],
                        };
                        return rewrite_expr(call, env, next_d);
                    }
                }
            }
            GeneralExpr::Unary { op, expr: Box::new(e) }
        }
        GeneralExpr::Binary { op, lhs, rhs } => {
            let l = rewrite_expr(*lhs, env, next_d);
            let r = rewrite_expr(*rhs, env, next_d);
            if let Some(pid) =
                resolve_sound_binary_mm(&op, &l, &r, env.prog, env.classes, env.var_mts)
            {
                let call = GeneralExpr::Call {
                    callee: Box::new(GeneralExpr::ClosureNew { proto_id: pid }),
                    args: vec![l, r],
                };
                return rewrite_expr(call, env, next_d);
            }
            GeneralExpr::Binary { op, lhs: Box::new(l), rhs: Box::new(r) }
        }
        GeneralExpr::Call { callee, args } => {
            let c = rewrite_expr(*callee, env, next_d);
            let a: Vec<GeneralExpr> =
                args.into_iter().map(|x| rewrite_expr(x, env, next_d)).collect();
            let resolved = match &c {
                GeneralExpr::ClosureNew { proto_id } => Some((None, *proto_id)),
                other => binding_of_expr(other)
                    .and_then(|bk| env.fn_bindings.get(&bk).map(|&pid| (Some(bk), pid))),
            };
            if let Some((bk_opt, pid)) = resolved {
                if env.caller_pid != Some(pid) {
                    if let Some(inlined) = try_inline_call(pid, bk_opt, &a, env.prog, env.classes) {
                        return rewrite_expr(inlined, env, next_d);
                    }
                }
            }
            GeneralExpr::Call { callee: Box::new(c), args: a }
        }
        GeneralExpr::BuiltinCall { name, args } => {
            let a: Vec<GeneralExpr> =
                args.into_iter().map(|x| rewrite_expr(x, env, next_d)).collect();
            rewrite_builtin_call(name, a, env, depth)
        }
        other => other,
    }
}

fn rewrite_builtin_call(
    name: String,
    args: Vec<GeneralExpr>,
    env: &RewriteEnv<'_>,
    depth: usize,
) -> GeneralExpr {
    if let Some(m_name) = name.strip_prefix("buf:") {
        if let Some(bk) =
            args.first().and_then(|r| infer_expr_metatable(r, env.prog, env.classes, env.var_mts))
        {
            if env.classes.get(&bk).is_some_and(|c| c.self_index && !c.has_custom_index) {
                if let Some(pid) = find_class_mm(env.prog, env.classes, bk, m_name.as_bytes()) {
                    let call = GeneralExpr::Call {
                        callee: Box::new(GeneralExpr::ClosureNew { proto_id: pid }),
                        args,
                    };
                    return rewrite_expr(call, env, depth + 1);
                }
            }
        }
    }
    GeneralExpr::BuiltinCall { name, args }
}

fn fold_table_get(
    table: GeneralExpr,
    key: GeneralExpr,
    classes: &HashMap<BindingKey, StaticClassTable>,
    var_mts: &HashMap<u32, BindingKey>,
    constants: &[Vec<u8>],
) -> GeneralExpr {
    if let GeneralExpr::ConstStr(k_id) = &key {
        if let Some(bk) = binding_of_expr(&table) {
            if let Some(cls) = classes.get(&bk) {
                if let Some(&pid) = cls.methods.get(k_id) {
                    return GeneralExpr::ClosureNew { proto_id: pid };
                }
                if let Some(cval) = cls.consts.get(k_id) {
                    return cval.clone();
                }
            }
        }
        if let GeneralExpr::Var(v) = &table {
            if let Some(&mt_bk) = var_mts.get(v) {
                if let Some(cls) = classes.get(&mt_bk) {
                    if cls.self_index && !cls.has_custom_index {
                        if let Some(&pid) = cls.methods.get(k_id) {
                            return GeneralExpr::ClosureNew { proto_id: pid };
                        }
                        if let Some(cval) = cls.consts.get(k_id) {
                            return cval.clone();
                        }
                    }
                }
            }
        }
        if let Some(folded) = records::try_forward_record_get(&table, *k_id, classes, constants) {
            return folded;
        }
    }
    GeneralExpr::TableGet { table: Box::new(table), key: Box::new(key) }
}

fn binary_op_mm_name(op: &LuaTok) -> Option<&'static [u8]> {
    match op {
        LuaTok::Plus => Some(b"__add"),
        LuaTok::Minus => Some(b"__sub"),
        LuaTok::Star => Some(b"__mul"),
        LuaTok::Slash => Some(b"__div"),
        LuaTok::FloorDiv => Some(b"__idiv"),
        LuaTok::Percent => Some(b"__mod"),
        LuaTok::Caret => Some(b"__pow"),
        _ => None,
    }
}

pub(super) fn find_class_mm(
    prog: &GeneralIrProgram,
    classes: &HashMap<BindingKey, StaticClassTable>,
    bk: BindingKey,
    mm_name: &[u8],
) -> Option<u32> {
    let k_id = prog.constants.iter().position(|c| c.as_slice() == mm_name)? as u32;
    classes.get(&bk)?.methods.get(&k_id).copied()
}

fn expr_has_stack_sensitive_call(expr: &GeneralExpr) -> bool {
    match expr {
        GeneralExpr::SingleVal(inner) | GeneralExpr::Unary { expr: inner, .. } => {
            expr_has_stack_sensitive_call(inner)
        }
        GeneralExpr::TableNew { array_items, map_items } => {
            array_items.iter().any(expr_has_stack_sensitive_call)
                || map_items.iter().any(|(k, v)| {
                    expr_has_stack_sensitive_call(k) || expr_has_stack_sensitive_call(v)
                })
        }
        GeneralExpr::TableGet { table: a, key: b } | GeneralExpr::Binary { lhs: a, rhs: b, .. } => {
            expr_has_stack_sensitive_call(a) || expr_has_stack_sensitive_call(b)
        }
        GeneralExpr::Call { callee, args } => {
            expr_has_stack_sensitive_call(callee) || args.iter().any(expr_has_stack_sensitive_call)
        }
        GeneralExpr::BuiltinCall { name, args } => {
            matches!(
                name.as_str(),
                "error"
                    | "assert"
                    | "pcall"
                    | "xpcall"
                    | "debug.getinfo"
                    | "debug.traceback"
                    | "coroutine.yield"
                    | "coroutine.resume"
                    | "coroutine.wrap"
                    | "collectgarbage"
                    | "__cit.tbc_mark"
            ) || args.iter().any(expr_has_stack_sensitive_call)
        }
        _ => false,
    }
}

fn extract_inline_return_expr(stmts: &[GeneralStmt], param_vars: &[u32]) -> Option<GeneralExpr> {
    let non_meta: Vec<&GeneralStmt> = stmts
        .iter()
        .filter(|s| {
            !matches!(
                s,
                GeneralStmt::SetLine(_) | GeneralStmt::SetDiag(_) | GeneralStmt::ClearVar(_)
            )
        })
        .collect();
    let GeneralStmt::Return(ret_exprs) = *non_meta.last()? else {
        return None;
    };
    if ret_exprs.len() != 1 {
        return None;
    }
    let mut acc = ret_exprs[0].clone();
    for stmt in non_meta[..non_meta.len() - 1].iter().rev() {
        let GeneralStmt::AssignVar { var, expr } = stmt else {
            return None;
        };
        if param_vars.contains(var)
            || count_var_uses_in_expr(&acc, *var) != 1
            || !is_foldable_temp_rhs(expr)
        {
            return None;
        }
        let mut sub_map = HashMap::with_capacity(1);
        sub_map.insert(*var, expr.clone());
        acc = substitute_params_in_expr(&acc, &sub_map);
    }
    Some(acc)
}

fn is_foldable_temp_rhs(expr: &GeneralExpr) -> bool {
    match expr {
        GeneralExpr::Nil
        | GeneralExpr::Bool(_)
        | GeneralExpr::Int(_)
        | GeneralExpr::FloatBits(_)
        | GeneralExpr::ConstStr(_)
        | GeneralExpr::Var(_)
        | GeneralExpr::Upval(_) => true,
        GeneralExpr::SingleVal(inner) | GeneralExpr::Unary { expr: inner, .. } => {
            is_foldable_temp_rhs(inner)
        }
        GeneralExpr::Binary { lhs, rhs, .. } | GeneralExpr::TableGet { table: lhs, key: rhs } => {
            is_foldable_temp_rhs(lhs) && is_foldable_temp_rhs(rhs)
        }
        _ => false,
    }
}

fn try_inline_call(
    proto_id: u32,
    bk_opt: Option<BindingKey>,
    args: &[GeneralExpr],
    prog: &GeneralIrProgram,
    classes: &HashMap<BindingKey, StaticClassTable>,
) -> Option<GeneralExpr> {
    let sub = prog.sub_funcs.get(proto_id as usize)?;
    if sub.is_vararg
        || !sub.local_upvals.is_empty()
        || !sub.param_upvals.is_empty()
        || sub.num_labels > 0
        || sub.param_vars.len() != args.len()
    {
        return None;
    }
    let body_owned = extract_inline_return_expr(&sub.stmts, &sub.param_vars)?;
    let body_expr = &body_owned;
    if expr_has_stack_sensitive_call(body_expr) {
        return None;
    }
    let is_recursive = match bk_opt {
        Some(bk) => expr_references_binding(body_expr, bk, proto_id),
        None => expr_calls_proto(body_expr, proto_id),
    };
    if is_recursive {
        return None;
    }
    let all_args_se_free = args.iter().all(records::is_side_effect_free_expr);
    let mut param_map = HashMap::with_capacity(args.len());
    for (&p_var, arg) in sub.param_vars.iter().zip(args.iter()) {
        let uses = count_var_uses_in_expr(body_expr, p_var);
        let can_subst = (uses == 0 && is_infallible_dead_local_with_classes(arg, classes))
            || (uses == 1 && all_args_se_free)
            || records::is_pure_atom(arg)
            || (records::is_pure_forwardable_record_arg(arg, classes, &prog.constants)
                && var_only_used_in_const_table_get(body_expr, p_var));
        if !can_subst {
            return None;
        }
        param_map.insert(p_var, arg.clone());
    }
    Some(substitute_params_in_expr(body_expr, &param_map))
}

fn expr_calls_proto(expr: &GeneralExpr, target_proto: u32) -> bool {
    match expr {
        GeneralExpr::ClosureNew { proto_id } => *proto_id == target_proto,
        GeneralExpr::SingleVal(inner) | GeneralExpr::Unary { expr: inner, .. } => {
            expr_calls_proto(inner, target_proto)
        }
        GeneralExpr::TableNew { array_items, map_items } => {
            array_items.iter().any(|e| expr_calls_proto(e, target_proto))
                || map_items.iter().any(|(k, v)| {
                    expr_calls_proto(k, target_proto) || expr_calls_proto(v, target_proto)
                })
        }
        GeneralExpr::TableGet { table: a, key: b } | GeneralExpr::Binary { lhs: a, rhs: b, .. } => {
            expr_calls_proto(a, target_proto) || expr_calls_proto(b, target_proto)
        }
        GeneralExpr::Call { callee, args } => {
            expr_calls_proto(callee, target_proto)
                || args.iter().any(|a| expr_calls_proto(a, target_proto))
        }
        GeneralExpr::BuiltinCall { args, .. } => {
            args.iter().any(|a| expr_calls_proto(a, target_proto))
        }
        _ => false,
    }
}

pub(crate) fn count_var_uses_in_expr(expr: &GeneralExpr, target_var: u32) -> usize {
    match expr {
        GeneralExpr::Var(v) => usize::from(*v == target_var),
        GeneralExpr::SingleVal(inner) | GeneralExpr::Unary { expr: inner, .. } => {
            count_var_uses_in_expr(inner, target_var)
        }
        GeneralExpr::TableNew { array_items, map_items } => {
            array_items.iter().map(|e| count_var_uses_in_expr(e, target_var)).sum::<usize>()
                + map_items
                    .iter()
                    .map(|(k, v)| {
                        count_var_uses_in_expr(k, target_var)
                            + count_var_uses_in_expr(v, target_var)
                    })
                    .sum::<usize>()
        }
        GeneralExpr::TableGet { table: a, key: b } | GeneralExpr::Binary { lhs: a, rhs: b, .. } => {
            count_var_uses_in_expr(a, target_var) + count_var_uses_in_expr(b, target_var)
        }
        GeneralExpr::Call { callee, args } => {
            count_var_uses_in_expr(callee, target_var)
                + args.iter().map(|a| count_var_uses_in_expr(a, target_var)).sum::<usize>()
        }
        GeneralExpr::BuiltinCall { args, .. } => {
            args.iter().map(|a| count_var_uses_in_expr(a, target_var)).sum()
        }
        _ => 0,
    }
}

fn var_only_used_in_const_table_get(expr: &GeneralExpr, target_var: u32) -> bool {
    match expr {
        GeneralExpr::Var(v) => *v != target_var,
        GeneralExpr::TableGet { table, key } => {
            if matches!(&**table, GeneralExpr::Var(v) if *v == target_var) {
                matches!(**key, GeneralExpr::ConstStr(_))
                    && var_only_used_in_const_table_get(key, target_var)
            } else {
                var_only_used_in_const_table_get(table, target_var)
                    && var_only_used_in_const_table_get(key, target_var)
            }
        }
        GeneralExpr::SingleVal(inner) | GeneralExpr::Unary { expr: inner, .. } => {
            var_only_used_in_const_table_get(inner, target_var)
        }
        GeneralExpr::TableNew { array_items, map_items } => {
            array_items.iter().all(|e| var_only_used_in_const_table_get(e, target_var))
                && map_items.iter().all(|(k, v)| {
                    var_only_used_in_const_table_get(k, target_var)
                        && var_only_used_in_const_table_get(v, target_var)
                })
        }
        GeneralExpr::Binary { lhs, rhs, .. } => {
            var_only_used_in_const_table_get(lhs, target_var)
                && var_only_used_in_const_table_get(rhs, target_var)
        }
        GeneralExpr::Call { callee, args } => {
            var_only_used_in_const_table_get(callee, target_var)
                && args.iter().all(|a| var_only_used_in_const_table_get(a, target_var))
        }
        GeneralExpr::BuiltinCall { args, .. } => {
            args.iter().all(|a| var_only_used_in_const_table_get(a, target_var))
        }
        _ => true,
    }
}

fn substitute_params_in_expr(
    expr: &GeneralExpr,
    param_map: &HashMap<u32, GeneralExpr>,
) -> GeneralExpr {
    match expr {
        GeneralExpr::Var(v) => param_map.get(v).cloned().unwrap_or(GeneralExpr::Var(*v)),
        GeneralExpr::SingleVal(inner) => {
            GeneralExpr::SingleVal(Box::new(substitute_params_in_expr(inner, param_map)))
        }
        GeneralExpr::Unary { op, expr: inner } => GeneralExpr::Unary {
            op: op.clone(),
            expr: Box::new(substitute_params_in_expr(inner, param_map)),
        },
        GeneralExpr::Binary { op, lhs, rhs } => GeneralExpr::Binary {
            op: op.clone(),
            lhs: Box::new(substitute_params_in_expr(lhs, param_map)),
            rhs: Box::new(substitute_params_in_expr(rhs, param_map)),
        },
        GeneralExpr::TableNew { array_items, map_items } => GeneralExpr::TableNew {
            array_items: array_items
                .iter()
                .map(|e| substitute_params_in_expr(e, param_map))
                .collect(),
            map_items: map_items
                .iter()
                .map(|(k, v)| {
                    (
                        substitute_params_in_expr(k, param_map),
                        substitute_params_in_expr(v, param_map),
                    )
                })
                .collect(),
        },
        GeneralExpr::TableGet { table, key } => GeneralExpr::TableGet {
            table: Box::new(substitute_params_in_expr(table, param_map)),
            key: Box::new(substitute_params_in_expr(key, param_map)),
        },
        GeneralExpr::Call { callee, args } => GeneralExpr::Call {
            callee: Box::new(substitute_params_in_expr(callee, param_map)),
            args: args.iter().map(|a| substitute_params_in_expr(a, param_map)).collect(),
        },
        GeneralExpr::BuiltinCall { name, args } => GeneralExpr::BuiltinCall {
            name: name.clone(),
            args: args.iter().map(|a| substitute_params_in_expr(a, param_map)).collect(),
        },
        other => other.clone(),
    }
}
