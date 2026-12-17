//! Static class-table discovery, escape disqualification, and read-only preamble scalar
//! constant propagation for [`super`].

use std::collections::{HashMap, HashSet};

use super::super::{GeneralAssignTarget, GeneralExpr, GeneralIrProgram, GeneralStmt};
use super::{binding_of_expr, BindingKey, StaticClassTable};

fn is_foldable_scalar_const(expr: &GeneralExpr) -> bool {
    matches!(
        expr,
        GeneralExpr::Nil
            | GeneralExpr::Bool(_)
            | GeneralExpr::Int(_)
            | GeneralExpr::FloatBits(_)
            | GeneralExpr::ConstStr(_)
    )
}

/// Propagate write-once read-only scalar preamble upvalues (and `#CONST_ARR` lengths)
/// for `u >= num_persistent_upvalues` across `main_func` and all `sub_funcs`.
pub(super) fn propagate_readonly_preamble_scalars(prog: &mut GeneralIrProgram) {
    let mut scalar_upvals: HashMap<u32, GeneralExpr> = HashMap::new();
    let mut const_arr_lens: HashMap<u32, i64> = HashMap::new();
    let mut invalid: HashSet<BindingKey> = HashSet::new();
    for &(_, pu) in &prog.main_func.param_upvals {
        invalid.insert(BindingKey::Upval(pu));
    }
    for stmt in &prog.main_func.stmts {
        if let GeneralStmt::IfPreambleNotHydrated(init_stmts) = stmt {
            for s in init_stmts {
                if let GeneralStmt::AssignUpval { upval, expr } = s {
                    if *upval >= prog.num_persistent_upvalues {
                        let bk = BindingKey::Upval(*upval);
                        if is_foldable_scalar_const(expr)
                            && !scalar_upvals.contains_key(upval)
                            && !const_arr_lens.contains_key(upval)
                            && !invalid.contains(&bk)
                        {
                            scalar_upvals.insert(*upval, expr.clone());
                        } else if let GeneralExpr::TableNew { array_items, map_items } = expr {
                            if map_items.is_empty()
                                && array_items
                                    .iter()
                                    .all(|e| is_foldable_scalar_const(e) && *e != GeneralExpr::Nil)
                                && !scalar_upvals.contains_key(upval)
                                && !const_arr_lens.contains_key(upval)
                                && !invalid.contains(&bk)
                            {
                                const_arr_lens.insert(*upval, array_items.len() as i64);
                            } else {
                                invalid.insert(bk);
                            }
                        } else {
                            invalid.insert(bk);
                        }
                    }
                }
            }
            invalidate_writes_in_block_except_top_assign(init_stmts, &mut invalid);
        }
    }
    if scalar_upvals.is_empty() && const_arr_lens.is_empty() {
        return;
    }
    for stmt in &prog.main_func.stmts {
        if !matches!(stmt, GeneralStmt::IfPreambleNotHydrated(_)) {
            check_non_top_mutations(std::slice::from_ref(stmt), true, &mut invalid);
        }
    }
    for sub in &prog.sub_funcs {
        check_sub_func_upval_mutations(&sub.stmts, &mut invalid);
        for &u in sub.local_upvals.iter().chain(sub.param_upvals.iter().map(|(_, u)| u)) {
            invalid.insert(BindingKey::Upval(u));
        }
    }
    scalar_upvals.retain(|u, _| !invalid.contains(&BindingKey::Upval(*u)));
    const_arr_lens.retain(|u, _| !invalid.contains(&BindingKey::Upval(*u)));
    if !const_arr_lens.is_empty() {
        let mut arr_escaped: HashSet<u32> = HashSet::new();
        disqualify_escaped_const_arrays_in_stmts(&prog.main_func.stmts, &mut arr_escaped);
        for sub in &prog.sub_funcs {
            disqualify_escaped_const_arrays_in_stmts(&sub.stmts, &mut arr_escaped);
        }
        const_arr_lens.retain(|u, _| !arr_escaped.contains(u));
    }
    if scalar_upvals.is_empty() && const_arr_lens.is_empty() {
        return;
    }
    subst_const_upvals_in_stmts(&mut prog.main_func.stmts, &scalar_upvals, &const_arr_lens);
    for sub in &mut prog.sub_funcs {
        subst_const_upvals_in_stmts(&mut sub.stmts, &scalar_upvals, &const_arr_lens);
    }
}

/// Disqualify any upvalue table whose reference escapes outside pure `#u` / `u[k]` reads
/// (e.g., passed to `table.insert`, `table.remove`, `rawset`, aliased, or stored in a table).
fn disqualify_escaped_const_arrays_in_expr(expr: &GeneralExpr, escaped: &mut HashSet<u32>) {
    match expr {
        GeneralExpr::Upval(u) => {
            escaped.insert(*u);
        }
        GeneralExpr::Unary {
            op: crate::jit::mutator_jit::lua_parser::LuaTok::Hash,
            expr: inner,
        } => {
            if !matches!(&**inner, GeneralExpr::Upval(_)) {
                disqualify_escaped_const_arrays_in_expr(inner, escaped);
            }
        }
        GeneralExpr::TableGet { table, key } => {
            if !matches!(&**table, GeneralExpr::Upval(_)) {
                disqualify_escaped_const_arrays_in_expr(table, escaped);
            }
            disqualify_escaped_const_arrays_in_expr(key, escaped);
        }
        GeneralExpr::SingleVal(inner) | GeneralExpr::Unary { expr: inner, .. } => {
            disqualify_escaped_const_arrays_in_expr(inner, escaped);
        }
        GeneralExpr::Binary { lhs, rhs, .. } => {
            disqualify_escaped_const_arrays_in_expr(lhs, escaped);
            disqualify_escaped_const_arrays_in_expr(rhs, escaped);
        }
        GeneralExpr::TableNew { array_items, map_items } => {
            array_items.iter().for_each(|e| disqualify_escaped_const_arrays_in_expr(e, escaped));
            for (k, v) in map_items {
                disqualify_escaped_const_arrays_in_expr(k, escaped);
                disqualify_escaped_const_arrays_in_expr(v, escaped);
            }
        }
        GeneralExpr::Call { callee, args } => {
            disqualify_escaped_const_arrays_in_expr(callee, escaped);
            args.iter().for_each(|a| disqualify_escaped_const_arrays_in_expr(a, escaped));
        }
        GeneralExpr::BuiltinCall { args, .. } => {
            args.iter().for_each(|a| disqualify_escaped_const_arrays_in_expr(a, escaped));
        }
        _ => {}
    }
}

fn disqualify_escaped_const_arrays_in_stmts(stmts: &[GeneralStmt], escaped: &mut HashSet<u32>) {
    for stmt in stmts {
        match stmt {
            GeneralStmt::AssignVar { expr, .. }
            | GeneralStmt::AssignUpval { expr, .. }
            | GeneralStmt::AssignBuf { expr }
            | GeneralStmt::ExprStmt(expr)
            | GeneralStmt::MultiAssignCall { call: expr, .. } => {
                disqualify_escaped_const_arrays_in_expr(expr, escaped);
            }
            GeneralStmt::TableSet { table, key, val } => {
                disqualify_escaped_const_arrays_in_expr(table, escaped);
                disqualify_escaped_const_arrays_in_expr(key, escaped);
                disqualify_escaped_const_arrays_in_expr(val, escaped);
            }
            GeneralStmt::If { cond, then_body, else_body } => {
                disqualify_escaped_const_arrays_in_expr(cond, escaped);
                disqualify_escaped_const_arrays_in_stmts(then_body, escaped);
                disqualify_escaped_const_arrays_in_stmts(else_body, escaped);
            }
            GeneralStmt::While { cond, body } | GeneralStmt::RepeatUntil { body, cond } => {
                disqualify_escaped_const_arrays_in_expr(cond, escaped);
                disqualify_escaped_const_arrays_in_stmts(body, escaped);
            }
            GeneralStmt::ForRange { start, end, step, body, .. } => {
                for e in [start, end, step] {
                    disqualify_escaped_const_arrays_in_expr(e, escaped);
                }
                disqualify_escaped_const_arrays_in_stmts(body, escaped);
            }
            GeneralStmt::ForIn { iter_arg, body, .. } => {
                disqualify_escaped_const_arrays_in_expr(iter_arg, escaped);
                disqualify_escaped_const_arrays_in_stmts(body, escaped);
            }
            GeneralStmt::Return(es) => {
                es.iter().for_each(|e| disqualify_escaped_const_arrays_in_expr(e, escaped));
            }
            GeneralStmt::TailCall { callee, args } => {
                disqualify_escaped_const_arrays_in_expr(callee, escaped);
                args.iter().for_each(|e| disqualify_escaped_const_arrays_in_expr(e, escaped));
            }
            GeneralStmt::IfPreambleNotHydrated(body) => {
                disqualify_escaped_const_arrays_in_stmts(body, escaped);
            }
            _ => {}
        }
    }
}

fn invalidate_writes_in_block_except_top_assign(
    init_stmts: &[GeneralStmt],
    invalid: &mut HashSet<BindingKey>,
) {
    check_non_top_mutations(init_stmts, false, invalid);
    for s in init_stmts {
        if let GeneralStmt::TableSet { table, .. } = s {
            if let Some(bk) = binding_of_expr(table) {
                invalid.insert(bk);
            }
        }
    }
}

fn subst_const_upvals_in_expr(
    expr: &mut GeneralExpr,
    map: &HashMap<u32, GeneralExpr>,
    arr_lens: &HashMap<u32, i64>,
) {
    match expr {
        GeneralExpr::Upval(u) => {
            if let Some(c) = map.get(u) {
                *expr = c.clone();
            }
        }
        GeneralExpr::Unary {
            op: crate::jit::mutator_jit::lua_parser::LuaTok::Hash,
            expr: inner,
        } => {
            if let GeneralExpr::Upval(u) = &**inner {
                if let Some(&len) = arr_lens.get(u) {
                    *expr = GeneralExpr::Int(len);
                    return;
                }
            }
            subst_const_upvals_in_expr(inner, map, arr_lens);
        }
        GeneralExpr::SingleVal(inner) | GeneralExpr::Unary { expr: inner, .. } => {
            subst_const_upvals_in_expr(inner, map, arr_lens);
        }
        GeneralExpr::Binary { lhs, rhs, .. } | GeneralExpr::TableGet { table: lhs, key: rhs } => {
            subst_const_upvals_in_expr(lhs, map, arr_lens);
            subst_const_upvals_in_expr(rhs, map, arr_lens);
        }
        GeneralExpr::TableNew { array_items, map_items } => {
            array_items.iter_mut().for_each(|e| subst_const_upvals_in_expr(e, map, arr_lens));
            for (k, v) in map_items {
                subst_const_upvals_in_expr(k, map, arr_lens);
                subst_const_upvals_in_expr(v, map, arr_lens);
            }
        }
        GeneralExpr::Call { callee, args } => {
            subst_const_upvals_in_expr(callee, map, arr_lens);
            args.iter_mut().for_each(|a| subst_const_upvals_in_expr(a, map, arr_lens));
        }
        GeneralExpr::BuiltinCall { args, .. } => {
            args.iter_mut().for_each(|a| subst_const_upvals_in_expr(a, map, arr_lens));
        }
        _ => {}
    }
}

fn subst_const_upvals_in_stmts(
    stmts: &mut [GeneralStmt],
    map: &HashMap<u32, GeneralExpr>,
    arr_lens: &HashMap<u32, i64>,
) {
    for stmt in stmts {
        match stmt {
            GeneralStmt::AssignVar { expr, .. }
            | GeneralStmt::AssignUpval { expr, .. }
            | GeneralStmt::AssignBuf { expr }
            | GeneralStmt::ExprStmt(expr)
            | GeneralStmt::MultiAssignCall { call: expr, .. } => {
                subst_const_upvals_in_expr(expr, map, arr_lens);
            }
            GeneralStmt::TableSet { table, key, val } => {
                subst_const_upvals_in_expr(table, map, arr_lens);
                subst_const_upvals_in_expr(key, map, arr_lens);
                subst_const_upvals_in_expr(val, map, arr_lens);
            }
            GeneralStmt::If { cond, then_body, else_body } => {
                subst_const_upvals_in_expr(cond, map, arr_lens);
                subst_const_upvals_in_stmts(then_body, map, arr_lens);
                subst_const_upvals_in_stmts(else_body, map, arr_lens);
            }
            GeneralStmt::While { cond, body } | GeneralStmt::RepeatUntil { body, cond } => {
                subst_const_upvals_in_expr(cond, map, arr_lens);
                subst_const_upvals_in_stmts(body, map, arr_lens);
            }
            GeneralStmt::ForRange { start, end, step, body, .. } => {
                subst_const_upvals_in_expr(start, map, arr_lens);
                subst_const_upvals_in_expr(end, map, arr_lens);
                subst_const_upvals_in_expr(step, map, arr_lens);
                subst_const_upvals_in_stmts(body, map, arr_lens);
            }
            GeneralStmt::ForIn { iter_arg, body, .. } => {
                subst_const_upvals_in_expr(iter_arg, map, arr_lens);
                subst_const_upvals_in_stmts(body, map, arr_lens);
            }
            GeneralStmt::Return(es) => {
                es.iter_mut().for_each(|e| subst_const_upvals_in_expr(e, map, arr_lens))
            }
            GeneralStmt::TailCall { callee, args } => {
                subst_const_upvals_in_expr(callee, map, arr_lens);
                args.iter_mut().for_each(|e| subst_const_upvals_in_expr(e, map, arr_lens));
            }
            GeneralStmt::IfPreambleNotHydrated(body) => {
                subst_const_upvals_in_stmts(body, map, arr_lens);
            }
            _ => {}
        }
    }
}

struct ClassSetupScan<'a> {
    num_persistent_upvalues: u32,
    idx_const: Option<u32>,
    newidx_const: Option<u32>,
    gc_const: Option<u32>,
    preamble_classes: &'a mut HashSet<BindingKey>,
    candidates: &'a mut HashMap<BindingKey, StaticClassTable>,
    invalid: &'a mut HashSet<BindingKey>,
}

fn scan_top_class_setup_stmt(stmt: &GeneralStmt, in_preamble: bool, scan: &mut ClassSetupScan<'_>) {
    match stmt {
        GeneralStmt::AssignVar { var, expr } => {
            let bk = BindingKey::Var(*var);
            if matches!(expr, GeneralExpr::TableNew { array_items, map_items } if array_items.is_empty() && map_items.is_empty())
                && !scan.candidates.contains_key(&bk)
            {
                scan.candidates.insert(bk, StaticClassTable::default());
                if in_preamble {
                    scan.preamble_classes.insert(bk);
                }
            } else {
                scan.invalid.insert(bk);
            }
        }
        GeneralStmt::AssignUpval { upval, expr } if *upval >= scan.num_persistent_upvalues => {
            let bk = BindingKey::Upval(*upval);
            if matches!(expr, GeneralExpr::TableNew { array_items, map_items } if array_items.is_empty() && map_items.is_empty())
                && !scan.candidates.contains_key(&bk)
            {
                scan.candidates.insert(bk, StaticClassTable::default());
                if in_preamble {
                    scan.preamble_classes.insert(bk);
                }
            } else {
                scan.invalid.insert(bk);
            }
        }
        GeneralStmt::TableSet { table, key, val } => {
            if let Some(bk) = binding_of_expr(table) {
                if !in_preamble && scan.preamble_classes.contains(&bk) {
                    scan.invalid.insert(bk);
                    return;
                }
                if let (Some(cls), GeneralExpr::ConstStr(k_id)) =
                    (scan.candidates.get_mut(&bk), key)
                {
                    if Some(*k_id) == scan.idx_const {
                        if binding_of_expr(val) == Some(bk)
                            && !cls.has_custom_index
                            && !cls.methods.contains_key(k_id)
                        {
                            cls.self_index = true;
                            return;
                        }
                        cls.has_custom_index = true;
                    }
                    if Some(*k_id) == scan.newidx_const {
                        cls.has_newindex = true;
                    }
                    if Some(*k_id) == scan.gc_const {
                        cls.has_gc = true;
                    }
                    if let GeneralExpr::ClosureNew { proto_id } = val {
                        if !cls.methods.contains_key(k_id) && !cls.consts.contains_key(k_id) {
                            cls.methods.insert(*k_id, *proto_id);
                            return;
                        }
                    } else if is_foldable_scalar_const(val)
                        && !matches!(val, GeneralExpr::Nil)
                        && Some(*k_id) != scan.idx_const
                        && Some(*k_id) != scan.newidx_const
                        && !cls.methods.contains_key(k_id)
                        && !cls.consts.contains_key(k_id)
                    {
                        cls.consts.insert(*k_id, val.clone());
                        return;
                    }
                }
                scan.invalid.insert(bk);
            }
        }
        GeneralStmt::IfPreambleNotHydrated(init_stmts) => {
            for s in init_stmts {
                scan_top_class_setup_stmt(s, true, scan);
            }
        }
        _ => {}
    }
}

pub(super) fn collect_static_class_tables(
    prog: &GeneralIrProgram,
) -> HashMap<BindingKey, StaticClassTable> {
    let idx_const =
        prog.constants.iter().position(|c| c.as_slice() == b"__index").map(|i| i as u32);
    let newidx_const =
        prog.constants.iter().position(|c| c.as_slice() == b"__newindex").map(|i| i as u32);
    let gc_const = prog.constants.iter().position(|c| c.as_slice() == b"__gc").map(|i| i as u32);
    let mut preamble_classes: HashSet<BindingKey> = HashSet::new();
    let mut candidates: HashMap<BindingKey, StaticClassTable> = HashMap::new();
    let mut invalid: HashSet<BindingKey> = HashSet::new();
    for &pv in &prog.main_func.param_vars {
        invalid.insert(BindingKey::Var(pv));
    }
    for &(_, pu) in &prog.main_func.param_upvals {
        invalid.insert(BindingKey::Upval(pu));
    }

    {
        let mut scan = ClassSetupScan {
            num_persistent_upvalues: prog.num_persistent_upvalues,
            idx_const,
            newidx_const,
            gc_const,
            preamble_classes: &mut preamble_classes,
            candidates: &mut candidates,
            invalid: &mut invalid,
        };
        for stmt in &prog.main_func.stmts {
            scan_top_class_setup_stmt(stmt, false, &mut scan);
        }
    }
    check_non_top_mutations(&prog.main_func.stmts, false, &mut invalid);
    for sub in &prog.sub_funcs {
        check_sub_func_upval_mutations(&sub.stmts, &mut invalid);
        for &u in sub.local_upvals.iter().chain(sub.param_upvals.iter().map(|(_, u)| u)) {
            invalid.insert(BindingKey::Upval(u));
        }
    }
    if !candidates.is_empty() {
        let mut esc =
            EscapeScanCtx { idx_const, preamble_classes: &preamble_classes, invalid: &mut invalid };
        disqualify_escaped_classes_in_stmts(&prog.main_func.stmts, true, false, &mut esc);
        for sub in &prog.sub_funcs {
            disqualify_escaped_classes_in_stmts(&sub.stmts, false, false, &mut esc);
        }
    }
    candidates.retain(|k, cls| {
        !invalid.contains(k) && (!cls.methods.is_empty() || !cls.consts.is_empty())
    });
    candidates
}

/// Invalidate any static class binding that escapes to a potentially mutating context
/// (`rawset`, `setmetatable(C, ...)`, `table.*`, user `Call` args, aliasing, table values, or `return`).
fn disqualify_escaped_classes_in_expr(expr: &GeneralExpr, invalid: &mut HashSet<BindingKey>) {
    if let Some(bk) = binding_of_expr(expr) {
        invalid.insert(bk);
        return;
    }
    match expr {
        GeneralExpr::TableGet { table, key } => {
            if binding_of_expr(table).is_none() {
                disqualify_escaped_classes_in_expr(table, invalid);
            }
            disqualify_escaped_classes_in_expr(key, invalid);
        }
        GeneralExpr::BuiltinCall { name, args } if name == "setmetatable" && args.len() == 2 => {
            // Arg 0 gets mutated (receives a new metatable) -> disqualify!
            // Arg 1 IS the attached metatable (safe for `setmetatable(obj, Class)`).
            disqualify_escaped_classes_in_expr(&args[0], invalid);
            if binding_of_expr(&args[1]).is_none() {
                disqualify_escaped_classes_in_expr(&args[1], invalid);
            }
        }
        GeneralExpr::BuiltinCall { name, args }
            if matches!(name.as_str(), "getmetatable" | "type" | "tostring") && args.len() == 1 =>
        {
            if binding_of_expr(&args[0]).is_none() {
                disqualify_escaped_classes_in_expr(&args[0], invalid);
            }
        }
        GeneralExpr::SingleVal(inner) | GeneralExpr::Unary { expr: inner, .. } => {
            disqualify_escaped_classes_in_expr(inner, invalid);
        }
        GeneralExpr::Binary { lhs, rhs, .. } => {
            disqualify_escaped_classes_in_expr(lhs, invalid);
            disqualify_escaped_classes_in_expr(rhs, invalid);
        }
        GeneralExpr::TableNew { array_items, map_items } => {
            array_items.iter().for_each(|e| disqualify_escaped_classes_in_expr(e, invalid));
            for (k, v) in map_items {
                disqualify_escaped_classes_in_expr(k, invalid);
                disqualify_escaped_classes_in_expr(v, invalid);
            }
        }
        GeneralExpr::Call { callee, args } => {
            disqualify_escaped_classes_in_expr(callee, invalid);
            args.iter().for_each(|a| disqualify_escaped_classes_in_expr(a, invalid));
        }
        GeneralExpr::BuiltinCall { args, .. } => {
            args.iter().for_each(|a| disqualify_escaped_classes_in_expr(a, invalid));
        }
        _ => {}
    }
}

struct EscapeScanCtx<'a> {
    idx_const: Option<u32>,
    preamble_classes: &'a HashSet<BindingKey>,
    invalid: &'a mut HashSet<BindingKey>,
}

fn disqualify_escaped_classes_in_stmts(
    stmts: &[GeneralStmt],
    allow_top_setup: bool,
    in_preamble: bool,
    esc: &mut EscapeScanCtx<'_>,
) {
    for stmt in stmts {
        match stmt {
            GeneralStmt::TableSet { table, key, val } => {
                let tbl_bk = binding_of_expr(table);
                let can_setup = allow_top_setup
                    && tbl_bk.is_some_and(|bk| in_preamble || !esc.preamble_classes.contains(&bk));
                let is_self_index = can_setup
                    && matches!(key, GeneralExpr::ConstStr(id) if Some(*id) == esc.idx_const)
                    && tbl_bk.is_some()
                    && tbl_bk == binding_of_expr(val);
                if !can_setup {
                    disqualify_escaped_classes_in_expr(table, esc.invalid);
                }
                disqualify_escaped_classes_in_expr(key, esc.invalid);
                if !is_self_index {
                    disqualify_escaped_classes_in_expr(val, esc.invalid);
                }
            }
            GeneralStmt::AssignVar { expr, .. }
            | GeneralStmt::AssignUpval { expr, .. }
            | GeneralStmt::AssignBuf { expr }
            | GeneralStmt::ExprStmt(expr) => {
                disqualify_escaped_classes_in_expr(expr, esc.invalid);
            }
            GeneralStmt::MultiAssignCall { call, targets } => {
                disqualify_escaped_classes_in_expr(call, esc.invalid);
                for t in targets {
                    if let GeneralAssignTarget::TableField { table_var, key_var } = t {
                        esc.invalid.insert(BindingKey::Var(*table_var));
                        esc.invalid.insert(BindingKey::Var(*key_var));
                    }
                }
            }
            GeneralStmt::If { cond, then_body, else_body } => {
                disqualify_escaped_classes_in_expr(cond, esc.invalid);
                disqualify_escaped_classes_in_stmts(then_body, false, false, esc);
                disqualify_escaped_classes_in_stmts(else_body, false, false, esc);
            }
            GeneralStmt::While { cond, body } | GeneralStmt::RepeatUntil { body, cond } => {
                disqualify_escaped_classes_in_expr(cond, esc.invalid);
                disqualify_escaped_classes_in_stmts(body, false, false, esc);
            }
            GeneralStmt::ForRange { start, end, step, body, .. } => {
                for e in [start, end, step] {
                    disqualify_escaped_classes_in_expr(e, esc.invalid);
                }
                disqualify_escaped_classes_in_stmts(body, false, false, esc);
            }
            GeneralStmt::ForIn { iter_arg, body, .. } => {
                disqualify_escaped_classes_in_expr(iter_arg, esc.invalid);
                disqualify_escaped_classes_in_stmts(body, false, false, esc);
            }
            GeneralStmt::Return(es) => {
                es.iter().for_each(|e| disqualify_escaped_classes_in_expr(e, esc.invalid));
            }
            GeneralStmt::TailCall { callee, args } => {
                disqualify_escaped_classes_in_expr(callee, esc.invalid);
                args.iter().for_each(|e| disqualify_escaped_classes_in_expr(e, esc.invalid));
            }
            GeneralStmt::IfPreambleNotHydrated(body) => {
                disqualify_escaped_classes_in_stmts(body, allow_top_setup, true, esc);
            }
            GeneralStmt::CloseVar(v) => {
                esc.invalid.insert(BindingKey::Var(*v));
            }
            _ => {}
        }
    }
}

/// Marks ONLY cross-function `BindingKey::Upval` writes inside a callee `sub_func`, without
/// polluting the caller's disjoint local `BindingKey::Var` namespace.
pub(crate) fn check_sub_func_upval_mutations(
    stmts: &[GeneralStmt],
    invalid: &mut HashSet<BindingKey>,
) {
    for stmt in stmts {
        match stmt {
            GeneralStmt::AssignUpval { upval, .. } | GeneralStmt::AllocUpvalCell(upval) => {
                invalid.insert(BindingKey::Upval(*upval));
            }
            GeneralStmt::TableSet { table, .. } => {
                if let Some(bk @ BindingKey::Upval(_)) = binding_of_expr(table) {
                    invalid.insert(bk);
                }
            }
            GeneralStmt::MultiAssignCall { targets, .. } => {
                for t in targets {
                    if let GeneralAssignTarget::Upval(u) = t {
                        invalid.insert(BindingKey::Upval(*u));
                    }
                }
            }
            GeneralStmt::ForRange { body, .. }
            | GeneralStmt::ForIn { body, .. }
            | GeneralStmt::While { body, .. }
            | GeneralStmt::RepeatUntil { body, .. }
            | GeneralStmt::IfPreambleNotHydrated(body) => {
                check_sub_func_upval_mutations(body, invalid);
            }
            GeneralStmt::If { then_body, else_body, .. } => {
                check_sub_func_upval_mutations(then_body, invalid);
                check_sub_func_upval_mutations(else_body, invalid);
            }
            _ => {}
        }
    }
}

/// Mark bindings mutated in nested control-flow blocks (or anywhere in `stmts` when `in_nested`).
pub(crate) fn check_non_top_mutations(
    stmts: &[GeneralStmt],
    in_nested: bool,
    invalid: &mut HashSet<BindingKey>,
) {
    if in_nested {
        invalidate_writes_in_block(stmts, invalid);
        return;
    }
    let has_top_label = stmts.iter().any(|s| matches!(s, GeneralStmt::Label(_)));
    let mut seen_allocs = HashSet::new();
    let mut seen_assigns = HashSet::new();
    for stmt in stmts {
        match stmt {
            GeneralStmt::MultiAssignCall { targets, .. } => {
                invalidate_multi_targets(targets, invalid);
            }
            GeneralStmt::AssignUpval { upval, .. } => {
                seen_assigns.insert(*upval);
            }
            GeneralStmt::AllocUpvalCell(u) => {
                if has_top_label || !seen_allocs.insert(*u) || seen_assigns.contains(u) {
                    invalid.insert(BindingKey::Upval(*u));
                }
            }
            GeneralStmt::If { then_body, else_body, .. } => {
                invalidate_writes_in_block(then_body, invalid);
                invalidate_writes_in_block(else_body, invalid);
            }
            GeneralStmt::While { body, .. }
            | GeneralStmt::RepeatUntil { body, .. }
            | GeneralStmt::ForRange { body, .. }
            | GeneralStmt::ForIn { body, .. } => {
                invalidate_writes_in_block(body, invalid);
            }
            GeneralStmt::IfPreambleNotHydrated(body) => {
                check_non_top_mutations(body, false, invalid);
            }
            _ => {}
        }
    }
}

fn invalidate_multi_targets(targets: &[GeneralAssignTarget], invalid: &mut HashSet<BindingKey>) {
    for t in targets {
        match t {
            GeneralAssignTarget::Var(v) => {
                invalid.insert(BindingKey::Var(*v));
            }
            GeneralAssignTarget::TableField { table_var, key_var } => {
                invalid.insert(BindingKey::Var(*table_var));
                invalid.insert(BindingKey::Var(*key_var));
            }
            GeneralAssignTarget::Upval(u) => {
                invalid.insert(BindingKey::Upval(*u));
            }
            GeneralAssignTarget::Buf | GeneralAssignTarget::Discard => {}
        }
    }
}

fn invalidate_writes_in_block(stmts: &[GeneralStmt], invalid: &mut HashSet<BindingKey>) {
    for stmt in stmts {
        match stmt {
            GeneralStmt::AssignVar { var, .. } => {
                invalid.insert(BindingKey::Var(*var));
            }
            GeneralStmt::AssignUpval { upval, .. } | GeneralStmt::AllocUpvalCell(upval) => {
                invalid.insert(BindingKey::Upval(*upval));
            }
            GeneralStmt::TableSet { table, .. } => {
                if let Some(bk) = binding_of_expr(table) {
                    invalid.insert(bk);
                }
            }
            GeneralStmt::MultiAssignCall { targets, .. } => {
                invalidate_multi_targets(targets, invalid);
            }
            GeneralStmt::ForRange { loop_var, body, .. } => {
                invalid.insert(BindingKey::Var(*loop_var));
                invalidate_writes_in_block(body, invalid);
            }
            GeneralStmt::ForIn { key_var, val_vars, body, .. } => {
                invalid.insert(BindingKey::Var(*key_var));
                for &vv in val_vars {
                    invalid.insert(BindingKey::Var(vv));
                }
                invalidate_writes_in_block(body, invalid);
            }
            GeneralStmt::If { then_body, else_body, .. } => {
                invalidate_writes_in_block(then_body, invalid);
                invalidate_writes_in_block(else_body, invalid);
            }
            GeneralStmt::While { body, .. }
            | GeneralStmt::RepeatUntil { body, .. }
            | GeneralStmt::IfPreambleNotHydrated(body) => {
                invalidate_writes_in_block(body, invalid);
            }
            _ => {}
        }
    }
}
