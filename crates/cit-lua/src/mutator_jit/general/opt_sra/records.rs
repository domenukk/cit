//! Sound dead-local infallibility predicates, `__index`-preserving record field forwarding,
//! and mutable-field Scalar Replacement of Aggregates (SRA) for [`super`].

use std::collections::{HashMap, HashSet};

use super::super::opt::rewrite_stmts_for_sra;
use super::super::{GeneralAssignTarget, GeneralExpr, GeneralFuncIr, GeneralStmt};
use super::{binding_of_expr, BindingKey, StaticClassTable};
use crate::jit::mutator_jit::lua_parser::LuaTok;

/// Maximum number of scalarized `ConstStr` fields per local record variable.
const MAX_SRA_RECORD_FIELDS: usize = 8;

/// Proven shape and metatable discipline for a scalarizable local record variable.
#[derive(Debug, Clone)]
pub(crate) struct SraRecordShape {
    /// Sorted unique `ConstStr` key IDs owned by this scalarized record.
    pub(crate) keys: Vec<u32>,
    /// True if all assignments are plain `TableNew` literals without a metatable (missing keys -> `nil`).
    pub(crate) plain_no_mt: bool,
    /// True if a metatable with `__index` is present (requiring proven non-nil field values).
    pub(crate) requires_non_nil_vals: bool,
}

/// Return `true` if `expr` is guaranteed never to evaluate to `DYN_NIL` at runtime.
#[inline]
pub(crate) fn is_proven_non_nil_expr(expr: &GeneralExpr) -> bool {
    matches!(
        expr,
        GeneralExpr::Bool(_)
            | GeneralExpr::Int(_)
            | GeneralExpr::FloatBits(_)
            | GeneralExpr::ConstStr(_)
            | GeneralExpr::GetMaxSize
            | GeneralExpr::ClosureNew { .. }
            | GeneralExpr::TableNew { .. }
            | GeneralExpr::Unary { op: LuaTok::KwNot, .. }
    )
}

/// Return `true` if `expr` is guaranteed at compile time never to evaluate to a `KIND_TABLE`.
#[inline]
pub(crate) fn is_proven_non_table_primitive(expr: &GeneralExpr) -> bool {
    matches!(
        expr,
        GeneralExpr::Nil
            | GeneralExpr::Bool(_)
            | GeneralExpr::Int(_)
            | GeneralExpr::FloatBits(_)
            | GeneralExpr::ConstStr(_)
            | GeneralExpr::GetMaxSize
            | GeneralExpr::ClosureNew { .. }
            | GeneralExpr::Unary { op: LuaTok::KwNot, .. }
    )
}

pub(super) fn is_pure_atom(expr: &GeneralExpr) -> bool {
    matches!(
        expr,
        GeneralExpr::Nil
            | GeneralExpr::Bool(_)
            | GeneralExpr::Int(_)
            | GeneralExpr::FloatBits(_)
            | GeneralExpr::ConstStr(_)
            | GeneralExpr::Var(_)
            | GeneralExpr::Upval(_)
            | GeneralExpr::GetMaxSize
    )
}

/// Return `true` if `key` can never raise `"table index is nil"` or `"table index is NaN"`.
fn is_infallible_table_key(
    key: &GeneralExpr,
    classes: &HashMap<BindingKey, StaticClassTable>,
) -> bool {
    match key {
        GeneralExpr::Bool(_)
        | GeneralExpr::Int(_)
        | GeneralExpr::ConstStr(_)
        | GeneralExpr::GetMaxSize
        | GeneralExpr::ClosureNew { .. } => true,
        GeneralExpr::FloatBits(bits) => !f64::from_bits(*bits).is_nan(),
        GeneralExpr::TableNew { .. } => is_infallible_dead_local_with_classes(key, classes),
        _ => false,
    }
}

/// Return `true` if `expr` has zero side effects AND cannot raise any Lua 5.4 runtime error
/// (never eliminating `{ [0/0] = 1 }`, `{ [nil] = 1 }`, or `setmetatable({}, non_table)`).
pub(crate) fn is_infallible_dead_local_with_classes(
    expr: &GeneralExpr,
    classes: &HashMap<BindingKey, StaticClassTable>,
) -> bool {
    match expr {
        GeneralExpr::Nil
        | GeneralExpr::Bool(_)
        | GeneralExpr::Int(_)
        | GeneralExpr::FloatBits(_)
        | GeneralExpr::ConstStr(_)
        | GeneralExpr::Var(_)
        | GeneralExpr::Upval(_)
        | GeneralExpr::GetBuf
        | GeneralExpr::GetMaxSize
        | GeneralExpr::ClosureNew { .. } => true,
        GeneralExpr::Unary { op: LuaTok::KwNot, expr: inner } | GeneralExpr::SingleVal(inner) => {
            is_infallible_dead_local_with_classes(inner, classes)
        }
        GeneralExpr::TableNew { array_items, map_items } => {
            array_items.iter().all(|e| is_infallible_dead_local_with_classes(e, classes))
                && map_items.iter().all(|(k, v)| {
                    is_infallible_table_key(k, classes)
                        && is_infallible_dead_local_with_classes(v, classes)
                })
        }
        GeneralExpr::BuiltinCall { name, args } if name == "setmetatable" && args.len() == 2 => {
            let tbl_ok = matches!(args[0], GeneralExpr::TableNew { .. })
                && is_infallible_dead_local_with_classes(&args[0], classes);
            let mt_ok = matches!(args[1], GeneralExpr::Nil)
                || (matches!(&args[1], GeneralExpr::TableNew { map_items, .. } if map_items.is_empty())
                    && is_infallible_dead_local_with_classes(&args[1], classes))
                || binding_of_expr(&args[1])
                    .and_then(|bk| classes.get(&bk))
                    .is_some_and(|cls| !cls.has_gc);
            tbl_ok && mt_ok
        }
        _ => false,
    }
}

pub(super) fn is_side_effect_free_expr(expr: &GeneralExpr) -> bool {
    match expr {
        GeneralExpr::Nil
        | GeneralExpr::Bool(_)
        | GeneralExpr::Int(_)
        | GeneralExpr::FloatBits(_)
        | GeneralExpr::ConstStr(_)
        | GeneralExpr::Var(_)
        | GeneralExpr::Upval(_)
        | GeneralExpr::GetBuf
        | GeneralExpr::GetMaxSize
        | GeneralExpr::ClosureNew { .. } => true,
        GeneralExpr::Unary { op: LuaTok::KwNot, expr: inner } | GeneralExpr::SingleVal(inner) => {
            is_side_effect_free_expr(inner)
        }
        GeneralExpr::BuiltinCall { name, args } if name == "string.len" && args.len() == 1 => {
            matches!(args[0], GeneralExpr::ConstStr(_))
        }
        GeneralExpr::BuiltinCall { name, args }
            if name == "string.byte" && !args.is_empty() && args.len() <= 3 =>
        {
            matches!(args[0], GeneralExpr::ConstStr(_))
                && args[1..].iter().all(|a| matches!(a, GeneralExpr::Int(_)))
        }
        _ => false,
    }
}

fn table_lit_has_no_mm_key(mt_expr: &GeneralExpr, mm_name: &[u8], constants: &[Vec<u8>]) -> bool {
    let GeneralExpr::TableNew { array_items: _, map_items } = mt_expr else {
        return false;
    };
    map_items.iter().all(|(k, _)| match k {
        GeneralExpr::ConstStr(id) => {
            constants.get(*id as usize).is_some_and(|b| b.as_slice() != mm_name)
        }
        _ => false,
    })
}

/// Forward `(TableNew / setmetatable(TableNew, mt)).field` while strictly preserving `__index`
/// fallback whenever a field value is `nil` (or could evaluate to `nil` at runtime).
pub(super) fn try_forward_record_get(
    table: &GeneralExpr,
    k_id: u32,
    classes: &HashMap<BindingKey, StaticClassTable>,
    constants: &[Vec<u8>],
) -> Option<GeneralExpr> {
    match table {
        GeneralExpr::TableNew { array_items, map_items }
            if array_items.is_empty()
                && map_items.iter().all(|(k, v)| {
                    matches!(k, GeneralExpr::ConstStr(_))
                        && is_infallible_dead_local_with_classes(v, classes)
                }) =>
        {
            let found = map_items
                .iter()
                .rfind(|(k, _)| matches!(k, GeneralExpr::ConstStr(id) if *id == k_id))
                .map_or(GeneralExpr::Nil, |(_, val)| val.clone());
            Some(found)
        }
        GeneralExpr::BuiltinCall { name, args } if name == "setmetatable" && args.len() == 2 => {
            let GeneralExpr::TableNew { array_items, map_items } = &args[0] else {
                return None;
            };
            if !array_items.is_empty()
                || !map_items.iter().all(|(k, v)| {
                    matches!(k, GeneralExpr::ConstStr(_))
                        && is_infallible_dead_local_with_classes(v, classes)
                })
            {
                return None;
            }
            let mt = &args[1];
            if matches!(mt, GeneralExpr::Nil) {
                return Some(
                    map_items
                        .iter()
                        .rfind(|(k, _)| matches!(k, GeneralExpr::ConstStr(id) if *id == k_id))
                        .map_or(GeneralExpr::Nil, |(_, val)| val.clone()),
                );
            }
            let mt_infallible_no_idx = matches!(mt, GeneralExpr::TableNew { .. })
                && is_infallible_dead_local_with_classes(mt, classes)
                && table_lit_has_no_mm_key(mt, b"__index", constants)
                && table_lit_has_no_mm_key(mt, b"__gc", constants);
            let mt_infallible_any = (matches!(mt, GeneralExpr::TableNew { .. })
                && is_infallible_dead_local_with_classes(mt, classes)
                && table_lit_has_no_mm_key(mt, b"__gc", constants))
                || binding_of_expr(mt)
                    .and_then(|bk| classes.get(&bk))
                    .is_some_and(|cls| !cls.has_gc);
            if !mt_infallible_any {
                return None;
            }
            if let Some((_, val)) = map_items
                .iter()
                .rfind(|(k, _)| matches!(k, GeneralExpr::ConstStr(id) if *id == k_id))
            {
                if is_proven_non_nil_expr(val) || mt_infallible_no_idx {
                    return Some(val.clone());
                }
                if let Some(cls) = binding_of_expr(mt).and_then(|bk| classes.get(&bk)) {
                    if cls.self_index
                        && !cls.has_custom_index
                        && !cls.methods.contains_key(&k_id)
                        && !cls.consts.contains_key(&k_id)
                    {
                        return Some(val.clone());
                    }
                }
            } else if mt_infallible_no_idx {
                return Some(GeneralExpr::Nil);
            }
            None
        }
        _ => None,
    }
}

pub(super) fn is_pure_forwardable_record_arg(
    expr: &GeneralExpr,
    classes: &HashMap<BindingKey, StaticClassTable>,
    constants: &[Vec<u8>],
) -> bool {
    match expr {
        GeneralExpr::TableNew { array_items, map_items } => {
            array_items.is_empty()
                && map_items.iter().all(|(k, v)| {
                    matches!(k, GeneralExpr::ConstStr(_))
                        && is_infallible_dead_local_with_classes(v, classes)
                })
        }
        GeneralExpr::BuiltinCall { name, args } if name == "setmetatable" && args.len() == 2 => {
            let GeneralExpr::TableNew { array_items, map_items } = &args[0] else {
                return false;
            };
            if !array_items.is_empty()
                || !map_items.iter().all(|(k, v)| {
                    matches!(k, GeneralExpr::ConstStr(_))
                        && is_infallible_dead_local_with_classes(v, classes)
                })
            {
                return false;
            }
            let mt = &args[1];
            matches!(mt, GeneralExpr::Nil)
                || (matches!(mt, GeneralExpr::TableNew { .. })
                    && is_infallible_dead_local_with_classes(mt, classes)
                    && table_lit_has_no_mm_key(mt, b"__gc", constants)
                    && (table_lit_has_no_mm_key(mt, b"__index", constants)
                        || map_items.iter().all(|(_, v)| is_proven_non_nil_expr(v))))
                || binding_of_expr(mt).and_then(|bk| classes.get(&bk)).is_some_and(|cls| {
                    !cls.has_gc
                        && cls.self_index
                        && !cls.has_custom_index
                        && map_items.iter().all(|(k, v)| {
                            is_proven_non_nil_expr(v)
                                || matches!(k, GeneralExpr::ConstStr(id) if !cls.methods.contains_key(id) && !cls.consts.contains_key(id))
                        })
                })
        }
        _ => false,
    }
}

/// Extract `(map_items, plain_no_mt, requires_non_nil, class_opt)` for an SRA record candidate.
type ClassifiedRecordInit<'a> =
    (&'a [(GeneralExpr, GeneralExpr)], bool, bool, Option<&'a StaticClassTable>);

fn classify_sra_record_init<'a>(
    expr: &'a GeneralExpr,
    classes: &'a HashMap<BindingKey, StaticClassTable>,
) -> Option<ClassifiedRecordInit<'a>> {
    match expr {
        GeneralExpr::TableNew { array_items, map_items }
            if array_items.is_empty()
                && map_items.iter().all(|(k, _)| matches!(k, GeneralExpr::ConstStr(_))) =>
        {
            Some((map_items.as_slice(), true, false, None))
        }
        GeneralExpr::BuiltinCall { name, args } if name == "setmetatable" && args.len() == 2 => {
            let GeneralExpr::TableNew { array_items, map_items } = &args[0] else {
                return None;
            };
            if !array_items.is_empty()
                || !map_items.iter().all(|(k, _)| matches!(k, GeneralExpr::ConstStr(_)))
            {
                return None;
            }
            match &args[1] {
                GeneralExpr::Nil => Some((map_items.as_slice(), true, false, None)),
                mt @ GeneralExpr::TableNew { map_items: mt_map, .. }
                    if mt_map.is_empty() && is_infallible_dead_local_with_classes(mt, classes) =>
                {
                    if !map_items.iter().all(|(_, v)| is_proven_non_nil_expr(v)) {
                        return None;
                    }
                    Some((map_items.as_slice(), false, true, None))
                }
                mt => {
                    let bk = binding_of_expr(mt)?;
                    let cls = classes.get(&bk)?;
                    if cls.has_newindex || cls.has_gc {
                        return None;
                    }
                    if cls.has_custom_index || !cls.self_index {
                        if !map_items.iter().all(|(_, v)| is_proven_non_nil_expr(v)) {
                            return None;
                        }
                        return Some((map_items.as_slice(), false, true, Some(cls)));
                    }
                    let mut req_non_nil = false;
                    let ok = map_items.iter().all(|(k, v)| match k {
                        GeneralExpr::ConstStr(id) => {
                            if cls.methods.contains_key(id) || cls.consts.contains_key(id) {
                                req_non_nil = true;
                                is_proven_non_nil_expr(v)
                            } else {
                                !matches!(v, GeneralExpr::Nil)
                            }
                        }
                        _ => false,
                    });
                    ok.then_some((map_items.as_slice(), false, req_non_nil, Some(cls)))
                }
            }
        }
        _ => None,
    }
}

pub(crate) fn extract_sra_record_map<'a>(
    expr: &'a GeneralExpr,
    classes: &'a HashMap<BindingKey, StaticClassTable>,
) -> Option<&'a [(GeneralExpr, GeneralExpr)]> {
    classify_sra_record_init(expr, classes).map(|(items, _, _, _)| items)
}

/// Replace non-escaping immutable AND mutable-field records (`cur.pos = cur.pos + 1`) with SSA vars.
pub(crate) fn scalarize_non_escaping_records(
    func: &mut GeneralFuncIr,
    classes: &HashMap<BindingKey, StaticClassTable>,
) {
    if func.num_labels > 0 {
        return;
    }
    let n_vars = func.num_vars as usize;
    let mut disqualified: HashSet<u32> = func.param_vars.iter().copied().collect();
    let (mut init, mut uninit_disq) = (vec![false; n_vars], vec![false; n_vars]);
    super::super::rebase::mark_uninit_reads_in_stmts(&func.stmts, &mut init, &mut uninit_disq);
    for (idx, &bad) in uninit_disq.iter().enumerate() {
        if bad {
            disqualified.insert(idx as u32);
        }
    }
    let mut shapes: HashMap<u32, SraRecordShape> = HashMap::new();
    collect_record_writes(&func.stmts, classes, &mut shapes, &mut disqualified);
    shapes.retain(|v, _| !disqualified.contains(v));
    if shapes.is_empty() {
        return;
    }
    collect_plain_record_field_sets(&func.stmts, &mut shapes, &mut disqualified);
    shapes.retain(|v, sh| {
        !disqualified.contains(v) && !sh.keys.is_empty() && sh.keys.len() <= MAX_SRA_RECORD_FIELDS
    });
    if shapes.is_empty() {
        return;
    }
    for (&var_id, shape) in &shapes {
        if !stmts_valid_for_sra_var(&func.stmts, classes, var_id, shape) {
            disqualified.insert(var_id);
        }
    }
    shapes.retain(|v, _| !disqualified.contains(v));
    if shapes.is_empty() {
        return;
    }
    let (mut field_vars, mut tmp_vars) = (HashMap::new(), HashMap::new());
    for (&var_id, shape) in &shapes {
        for &k_id in &shape.keys {
            let (fv, tv) = (func.num_vars, func.num_vars + 1);
            func.num_vars += 2;
            field_vars.insert((var_id, k_id), fv);
            tmp_vars.insert((var_id, k_id), tv);
        }
    }
    let old_stmts = std::mem::take(&mut func.stmts);
    func.stmts = rewrite_stmts_for_sra(old_stmts, &shapes, &field_vars, &tmp_vars, classes);
}

fn collect_record_writes(
    stmts: &[GeneralStmt],
    classes: &HashMap<BindingKey, StaticClassTable>,
    shapes: &mut HashMap<u32, SraRecordShape>,
    disqualified: &mut HashSet<u32>,
) {
    for stmt in stmts {
        match stmt {
            GeneralStmt::AssignVar { var, expr } => {
                let Some((map_items, plain_no_mt, req_non_nil, _)) =
                    classify_sra_record_init(expr, classes)
                else {
                    disqualified.insert(*var);
                    continue;
                };
                let mut keys: Vec<u32> = map_items
                    .iter()
                    .filter_map(|(k, _)| match k {
                        GeneralExpr::ConstStr(id) => Some(*id),
                        _ => None,
                    })
                    .collect();
                keys.sort_unstable();
                keys.dedup();
                if keys.len() != map_items.len() {
                    disqualified.insert(*var);
                    continue;
                }
                if let Some(prev) = shapes.get_mut(var) {
                    if plain_no_mt && prev.plain_no_mt {
                        for k in keys {
                            if !prev.keys.contains(&k) {
                                prev.keys.push(k);
                            }
                        }
                        prev.keys.sort_unstable();
                    } else if prev.keys != keys || prev.plain_no_mt != plain_no_mt {
                        disqualified.insert(*var);
                    } else {
                        prev.requires_non_nil_vals |= req_non_nil;
                    }
                } else {
                    shapes.insert(
                        *var,
                        SraRecordShape { keys, plain_no_mt, requires_non_nil_vals: req_non_nil },
                    );
                }
            }
            GeneralStmt::MultiAssignCall { targets, .. } => {
                for t in targets {
                    if let GeneralAssignTarget::Var(v)
                    | GeneralAssignTarget::TableField { table_var: v, .. } = t
                    {
                        disqualified.insert(*v);
                    }
                }
            }
            GeneralStmt::If { then_body, else_body, .. } => {
                collect_record_writes(then_body, classes, shapes, disqualified);
                collect_record_writes(else_body, classes, shapes, disqualified);
            }
            GeneralStmt::While { body, .. }
            | GeneralStmt::RepeatUntil { body, .. }
            | GeneralStmt::ForRange { body, .. }
            | GeneralStmt::ForIn { body, .. }
            | GeneralStmt::IfPreambleNotHydrated(body) => {
                collect_record_writes(body, classes, shapes, disqualified);
            }
            _ => {}
        }
    }
}

fn collect_plain_record_field_sets(
    stmts: &[GeneralStmt],
    shapes: &mut HashMap<u32, SraRecordShape>,
    disqualified: &mut HashSet<u32>,
) {
    for stmt in stmts {
        match stmt {
            GeneralStmt::TableSet { table: GeneralExpr::Var(v), key, val } => {
                if let Some(sh) = shapes.get_mut(v) {
                    if let GeneralExpr::ConstStr(k_id) = key {
                        if sh.plain_no_mt {
                            if !sh.keys.contains(k_id) {
                                sh.keys.push(*k_id);
                                sh.keys.sort_unstable();
                            }
                        } else if !sh.keys.contains(k_id)
                            || (sh.requires_non_nil_vals && !is_proven_non_nil_expr(val))
                        {
                            disqualified.insert(*v);
                        }
                    } else {
                        disqualified.insert(*v);
                    }
                }
            }
            GeneralStmt::If { then_body, else_body, .. } => {
                collect_plain_record_field_sets(then_body, shapes, disqualified);
                collect_plain_record_field_sets(else_body, shapes, disqualified);
            }
            GeneralStmt::While { body, .. }
            | GeneralStmt::RepeatUntil { body, .. }
            | GeneralStmt::ForRange { body, .. }
            | GeneralStmt::ForIn { body, .. }
            | GeneralStmt::IfPreambleNotHydrated(body) => {
                collect_plain_record_field_sets(body, shapes, disqualified);
            }
            _ => {}
        }
    }
}

fn stmts_valid_for_sra_var(
    stmts: &[GeneralStmt],
    classes: &HashMap<BindingKey, StaticClassTable>,
    tv: u32,
    shape: &SraRecordShape,
) -> bool {
    stmts.iter().all(|stmt| match stmt {
        GeneralStmt::AssignVar { var, expr } => {
            if *var == tv {
                return extract_sra_record_map(expr, classes).is_some_and(|items| {
                    items.iter().all(|(_, v)| expr_valid_for_sra(v, tv, shape))
                });
            }
            expr_valid_for_sra(expr, tv, shape)
        }
        GeneralStmt::AssignUpval { expr, .. }
        | GeneralStmt::AssignBuf { expr }
        | GeneralStmt::ExprStmt(expr) => expr_valid_for_sra(expr, tv, shape),
        GeneralStmt::MultiAssignCall { call, targets } => {
            expr_valid_for_sra(call, tv, shape)
                && targets.iter().all(|t| match t {
                    GeneralAssignTarget::TableField { table_var, key_var } => {
                        *table_var != tv && *key_var != tv
                    }
                    GeneralAssignTarget::Var(v) => *v != tv,
                    _ => true,
                })
        }
        GeneralStmt::TableSet { table, key, val } => {
            if matches!(table, GeneralExpr::Var(v) if *v == tv) {
                let key_ok = matches!(key, GeneralExpr::ConstStr(id) if shape.keys.contains(id));
                let val_ok = (shape.plain_no_mt
                    || !shape.requires_non_nil_vals
                    || is_proven_non_nil_expr(val))
                    && expr_valid_for_sra(val, tv, shape);
                return key_ok && val_ok;
            }
            expr_valid_for_sra(table, tv, shape)
                && expr_valid_for_sra(key, tv, shape)
                && expr_valid_for_sra(val, tv, shape)
        }
        GeneralStmt::If { cond, then_body, else_body } => {
            expr_valid_for_sra(cond, tv, shape)
                && stmts_valid_for_sra_var(then_body, classes, tv, shape)
                && stmts_valid_for_sra_var(else_body, classes, tv, shape)
        }
        GeneralStmt::While { cond, body } | GeneralStmt::RepeatUntil { body, cond } => {
            expr_valid_for_sra(cond, tv, shape) && stmts_valid_for_sra_var(body, classes, tv, shape)
        }
        GeneralStmt::ForRange { loop_var, start, end, step, body } => {
            *loop_var != tv
                && expr_valid_for_sra(start, tv, shape)
                && expr_valid_for_sra(end, tv, shape)
                && expr_valid_for_sra(step, tv, shape)
                && stmts_valid_for_sra_var(body, classes, tv, shape)
        }
        GeneralStmt::ForIn { key_var, val_vars, iter_arg, body, .. } => {
            *key_var != tv
                && !val_vars.contains(&tv)
                && expr_valid_for_sra(iter_arg, tv, shape)
                && stmts_valid_for_sra_var(body, classes, tv, shape)
        }
        GeneralStmt::Return(es) => es.iter().all(|e| expr_valid_for_sra(e, tv, shape)),
        GeneralStmt::TailCall { callee, args } => {
            expr_valid_for_sra(callee, tv, shape)
                && args.iter().all(|e| expr_valid_for_sra(e, tv, shape))
        }
        GeneralStmt::IfPreambleNotHydrated(body) => {
            stmts_valid_for_sra_var(body, classes, tv, shape)
        }
        GeneralStmt::CloseVar(cv) => *cv != tv,
        _ => true,
    })
}

fn expr_valid_for_sra(expr: &GeneralExpr, tv: u32, shape: &SraRecordShape) -> bool {
    match expr {
        GeneralExpr::Var(v) => *v != tv,
        GeneralExpr::TableGet { table, key } => {
            if matches!(&**table, GeneralExpr::Var(v) if *v == tv) {
                return match &**key {
                    GeneralExpr::ConstStr(k_id) => shape.plain_no_mt || shape.keys.contains(k_id),
                    _ => false,
                };
            }
            expr_valid_for_sra(table, tv, shape) && expr_valid_for_sra(key, tv, shape)
        }
        GeneralExpr::SingleVal(inner) | GeneralExpr::Unary { expr: inner, .. } => {
            expr_valid_for_sra(inner, tv, shape)
        }
        GeneralExpr::Binary { lhs, rhs, .. } => {
            expr_valid_for_sra(lhs, tv, shape) && expr_valid_for_sra(rhs, tv, shape)
        }
        GeneralExpr::TableNew { array_items, map_items } => {
            array_items.iter().all(|e| expr_valid_for_sra(e, tv, shape))
                && map_items.iter().all(|(k, v)| {
                    expr_valid_for_sra(k, tv, shape) && expr_valid_for_sra(v, tv, shape)
                })
        }
        GeneralExpr::Call { callee, args } => {
            expr_valid_for_sra(callee, tv, shape)
                && args.iter().all(|a| expr_valid_for_sra(a, tv, shape))
        }
        GeneralExpr::BuiltinCall { args, .. } => {
            args.iter().all(|a| expr_valid_for_sra(a, tv, shape))
        }
        _ => true,
    }
}
