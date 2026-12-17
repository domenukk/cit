//! 1-level Recursive Guard-Prefix Caller Specialization (`calls_and_inlining::guard_prefix`).
//!
//! When a call site invokes a known direct self-recursive function `f(args...)` whose body starts
//! with `1..=2` small pure/read-only early-return guard statements (`if (cond_1) return ret_1;
//! [if (cond_2) return ret_2;]`) before any mutation or recursive call, inlines ONLY those guard
//! checks and early returns around a cold-miss `CallDirect(f, args...)`.
//!
//! Safety invariants:
//! 1. Arguments are already evaluated once into SSA `ValueId`s (`final_args`), so argument side
//!    effects never duplicate.
//! 2. Guard expressions strictly forbid calls, assignments, updates, allocations, and property
//!    getters, guaranteeing 1-level termination (zero recursive re-expansion) and zero mutation
//!    of caller bindings.
//! 3. Any indexed element load emits full checked bounds + element-type guards (only matching
//!    scalar dense/typed arrays), so negative indices, out-of-bounds slots (`undefined`), and
//!    boxed non-numeric values (`false`, `undefined`, objects) preserve exact JS semantics.
//! 4. Tail-recursive self-calls are left untouched so `opt::tco` fuses them into zero-call loops.

use boa_ast::declaration::Binding;
use boa_ast::expression::access::{PropertyAccess, PropertyAccessField};
use boa_ast::expression::literal::LiteralKind;
use boa_ast::expression::operator::binary::{BinaryOp, RelationalOp};
use boa_ast::expression::operator::unary::UnaryOp;

use super::*;

const MAX_GUARD_PREFIX_STMTS: usize = 2;
const MAX_GUARD_EXPR_NODES: usize = 12;
const MAX_CALLER_BLOCKS_FOR_GUARD_SPLIT: usize = 96;

struct SavedCallerScope {
    env: HashMap<Sym, ValueId>,
    immutable: HashSet<Sym>,
    symbol_meta: SymbolMetaTable,
}

struct SavedValueMetaSnapshot {
    array_meta: HashMap<ValueId, ArrayMeta>,
    object_meta: HashMap<ValueId, ObjectMeta>,
    typed_array_meta: HashMap<ValueId, TypedArrayMeta>,
    dynamic_array_meta: HashMap<ValueId, DynamicArrayMeta>,
    dynamic_typed_array_meta: HashMap<ValueId, TypedArrayKind>,
    string_meta: HashMap<ValueId, RopeString>,
    dynamic_string_meta: HashSet<ValueId>,
    string_constants: HashMap<String, ValueId>,
    function_meta: HashMap<ValueId, Sym>,
    optional_scalar_meta: HashMap<ValueId, builtins_and_optional::OptionalScalarMeta>,
    holey_loads: HashSet<ValueId>,
    trivial_class_ctors: HashSet<ValueId>,
}

struct GuardPrefixPlan<'a> {
    param_syms: Vec<Sym>,
    indexed_params: Vec<usize>,
    guards: Vec<(&'a Expression, &'a Expression)>,
}

fn extract_early_return_expr(stmt: &Statement) -> Option<&Expression> {
    match stmt {
        Statement::Return(ret) => ret.target(),
        Statement::Block(blk) => match blk.statement_list().statements() {
            [StatementListItem::Statement(inner)] => match inner.as_ref() {
                Statement::Return(ret) => ret.target(),
                _ => None,
            },
            _ => None,
        },
        _ => None,
    }
}

fn is_pure_readonly_guard_expr(
    expr: &Expression,
    param_syms: &[Sym],
    global_consts: &HashMap<Sym, (IrType, i64)>,
    indexed_params: &mut Vec<usize>,
    budget: &mut usize,
) -> bool {
    if *budget == 0 {
        return false;
    }
    *budget -= 1;
    match expr {
        Expression::Literal(lit) => matches!(
            lit.kind(),
            LiteralKind::Int(_)
                | LiteralKind::Num(_)
                | LiteralKind::Bool(_)
                | LiteralKind::Null
                | LiteralKind::Undefined
        ),
        Expression::Identifier(id) => {
            param_syms.contains(&id.sym()) || global_consts.contains_key(&id.sym())
        }
        Expression::Parenthesized(p) => is_pure_readonly_guard_expr(
            p.expression(),
            param_syms,
            global_consts,
            indexed_params,
            budget,
        ),
        Expression::Unary(u) => {
            matches!(u.op(), UnaryOp::Minus | UnaryOp::Plus | UnaryOp::Not | UnaryOp::Tilde)
                && is_pure_readonly_guard_expr(
                    u.target(),
                    param_syms,
                    global_consts,
                    indexed_params,
                    budget,
                )
        }
        Expression::Binary(bin) => {
            let op_ok = match bin.op() {
                BinaryOp::Arithmetic(_) | BinaryOp::Bitwise(_) | BinaryOp::Logical(_) => true,
                BinaryOp::Relational(r) => {
                    !matches!(r, RelationalOp::In | RelationalOp::InstanceOf)
                }
                _ => false,
            };
            op_ok
                && is_pure_readonly_guard_expr(
                    bin.lhs(),
                    param_syms,
                    global_consts,
                    indexed_params,
                    budget,
                )
                && is_pure_readonly_guard_expr(
                    bin.rhs(),
                    param_syms,
                    global_consts,
                    indexed_params,
                    budget,
                )
        }
        Expression::Conditional(c) => {
            is_pure_readonly_guard_expr(
                c.condition(),
                param_syms,
                global_consts,
                indexed_params,
                budget,
            ) && is_pure_readonly_guard_expr(
                c.if_true(),
                param_syms,
                global_consts,
                indexed_params,
                budget,
            ) && is_pure_readonly_guard_expr(
                c.if_false(),
                param_syms,
                global_consts,
                indexed_params,
                budget,
            )
        }
        Expression::PropertyAccess(PropertyAccess::Simple(sp)) => {
            let Expression::Identifier(tid) = sp.target() else { return false };
            let Some(p_idx) = param_syms.iter().position(|&s| s == tid.sym()) else {
                return false;
            };
            let PropertyAccessField::Expr(idx_expr) = sp.field() else {
                return false;
            };
            if !indexed_params.contains(&p_idx) {
                indexed_params.push(p_idx);
            }
            is_pure_readonly_guard_expr(idx_expr, param_syms, global_consts, indexed_params, budget)
        }
        _ => false,
    }
}

fn expr_contains_direct_call(expr: &Expression, target: Sym) -> bool {
    match expr {
        Expression::Call(c) => {
            matches!(c.function(), Expression::Identifier(id) if id.sym() == target)
                || expr_contains_direct_call(c.function(), target)
                || c.args().iter().any(|a| expr_contains_direct_call(a, target))
        }
        Expression::Parenthesized(p) => expr_contains_direct_call(p.expression(), target),
        Expression::Unary(u) => expr_contains_direct_call(u.target(), target),
        Expression::Binary(b) => {
            expr_contains_direct_call(b.lhs(), target) || expr_contains_direct_call(b.rhs(), target)
        }
        Expression::Assign(a) => expr_contains_direct_call(a.rhs(), target),
        Expression::Conditional(c) => {
            expr_contains_direct_call(c.condition(), target)
                || expr_contains_direct_call(c.if_true(), target)
                || expr_contains_direct_call(c.if_false(), target)
        }
        Expression::PropertyAccess(PropertyAccess::Simple(sp)) => {
            expr_contains_direct_call(sp.target(), target)
                || matches!(sp.field(), PropertyAccessField::Expr(e) if expr_contains_direct_call(e, target))
        }
        _ => false,
    }
}

fn stmt_contains_direct_call(stmt: &Statement, target: Sym) -> bool {
    match stmt {
        Statement::Expression(e) => expr_contains_direct_call(e, target),
        Statement::Var(vd) => {
            vd.0.as_ref()
                .iter()
                .any(|v| v.init().is_some_and(|i| expr_contains_direct_call(i, target)))
        }
        Statement::Return(ret) => {
            ret.target().is_some_and(|e| expr_contains_direct_call(e, target))
        }
        Statement::Block(blk) => {
            items_contain_direct_call(blk.statement_list().statements(), target)
        }
        Statement::If(if_s) => {
            expr_contains_direct_call(if_s.cond(), target)
                || stmt_contains_direct_call(if_s.body(), target)
                || if_s.else_node().is_some_and(|e| stmt_contains_direct_call(e, target))
        }
        Statement::ForLoop(fl) => {
            fl.condition().is_some_and(|c| expr_contains_direct_call(c, target))
                || stmt_contains_direct_call(fl.body(), target)
        }
        Statement::WhileLoop(wl) => {
            expr_contains_direct_call(wl.condition(), target)
                || stmt_contains_direct_call(wl.body(), target)
        }
        _ => false,
    }
}

fn items_contain_direct_call(items: &[StatementListItem], target: Sym) -> bool {
    items.iter().any(|item| match item {
        StatementListItem::Statement(s) => stmt_contains_direct_call(s, target),
        StatementListItem::Declaration(decl) => match decl.as_ref() {
            Declaration::Lexical(lex) => lex
                .variable_list()
                .as_ref()
                .iter()
                .any(|v| v.init().is_some_and(|i| expr_contains_direct_call(i, target))),
            _ => false,
        },
    })
}

fn collect_body_declared_syms_in_stmt(stmt: &Statement, out: &mut HashSet<Sym>) {
    match stmt {
        Statement::Var(vd) => {
            for v in vd.0.as_ref() {
                if let Binding::Identifier(id) = v.binding() {
                    out.insert(id.sym());
                }
            }
        }
        Statement::Block(blk) => {
            collect_body_declared_syms(blk.statement_list().statements(), out);
        }
        Statement::If(i) => {
            collect_body_declared_syms_in_stmt(i.body(), out);
            if let Some(e) = i.else_node() {
                collect_body_declared_syms_in_stmt(e, out);
            }
        }
        Statement::ForLoop(fl) => {
            if let Some(ForLoopInitializer::Var(vd)) = fl.init() {
                for v in vd.0.as_ref() {
                    if let Binding::Identifier(id) = v.binding() {
                        out.insert(id.sym());
                    }
                }
            }
            collect_body_declared_syms_in_stmt(fl.body(), out);
        }
        Statement::WhileLoop(wl) => collect_body_declared_syms_in_stmt(wl.body(), out),
        Statement::DoWhileLoop(dw) => collect_body_declared_syms_in_stmt(dw.body(), out),
        Statement::Switch(sw) => {
            for c in sw.cases() {
                collect_body_declared_syms(c.body().statements(), out);
            }
        }
        _ => {}
    }
}

fn collect_body_declared_syms(items: &[StatementListItem], out: &mut HashSet<Sym>) {
    for item in items {
        match item {
            StatementListItem::Statement(s) => collect_body_declared_syms_in_stmt(s, out),
            StatementListItem::Declaration(decl) => match decl.as_ref() {
                Declaration::FunctionDeclaration(f) => {
                    out.insert(f.name().sym());
                }
                Declaration::GeneratorDeclaration(g) => {
                    out.insert(g.name().sym());
                }
                Declaration::AsyncFunctionDeclaration(af) => {
                    out.insert(af.name().sym());
                }
                Declaration::AsyncGeneratorDeclaration(ag) => {
                    out.insert(ag.name().sym());
                }
                Declaration::ClassDeclaration(c) => {
                    out.insert(c.name().sym());
                }
                Declaration::Lexical(lex) => {
                    for v in lex.variable_list().as_ref() {
                        if let Binding::Identifier(id) = v.binding() {
                            out.insert(id.sym());
                        }
                    }
                }
            },
        }
    }
}

fn extract_guard_prefix_plan<'a>(
    callee_sym: Sym,
    fn_decl: &'a FnDecl,
    param_list: &[boa_ast::function::FormalParameter],
    global_consts: &HashMap<Sym, (IrType, i64)>,
) -> Option<GuardPrefixPlan<'a>> {
    if fn_decl.coroutine_kind().is_some() || fn_decl.parameters().has_rest_parameter() {
        return None;
    }
    let mut param_syms = Vec::with_capacity(param_list.len());
    for p in param_list {
        if p.init().is_some() {
            return None;
        }
        let Binding::Identifier(id) = p.variable().binding() else { return None };
        let sym = id.sym();
        if param_syms.contains(&sym) {
            return None;
        }
        param_syms.push(sym);
    }
    let stmts = fn_decl.body().statements();
    let mut shadowed_syms = HashSet::new();
    collect_body_declared_syms(stmts, &mut shadowed_syms);
    let visible_global_consts: HashMap<Sym, (IrType, i64)> = global_consts
        .iter()
        .filter(|(s, _)| !shadowed_syms.contains(s))
        .map(|(&s, &v)| (s, v))
        .collect();
    let mut guards = Vec::new();
    let mut indexed_params = Vec::new();
    for item in stmts.iter().take(MAX_GUARD_PREFIX_STMTS) {
        let StatementListItem::Statement(stmt_box) = item else { break };
        let Statement::If(if_stmt) = stmt_box.as_ref() else { break };
        if if_stmt.else_node().is_some() {
            break;
        }
        let Some(ret_expr) = extract_early_return_expr(if_stmt.body()) else { break };
        let mut cond_budget = MAX_GUARD_EXPR_NODES;
        let mut ret_budget = MAX_GUARD_EXPR_NODES;
        if !is_pure_readonly_guard_expr(
            if_stmt.cond(),
            &param_syms,
            &visible_global_consts,
            &mut indexed_params,
            &mut cond_budget,
        ) || !is_pure_readonly_guard_expr(
            ret_expr,
            &param_syms,
            &visible_global_consts,
            &mut indexed_params,
            &mut ret_budget,
        ) {
            break;
        }
        guards.push((if_stmt.cond(), ret_expr));
    }
    if guards.is_empty()
        || guards.len() >= stmts.len()
        || !items_contain_direct_call(&stmts[guards.len()..], callee_sym)
    {
        return None;
    }
    Some(GuardPrefixPlan { param_syms, indexed_params, guards })
}

impl Lowerer {
    fn arg_supports_scalar_index_guard(&self, val: ValueId) -> bool {
        let scalar_ty = |t: IrType| matches!(t, IrType::I32 | IrType::F64 | IrType::Bool);
        match self.heap_meta_of(val) {
            Some(HeapMeta::Array(m)) => scalar_ty(m.elem_ty),
            Some(HeapMeta::DynamicArray(m)) => scalar_ty(m.elem_ty),
            Some(HeapMeta::TypedArray(m)) => scalar_ty(m.elem_ty),
            Some(HeapMeta::DynamicTypedArray(_)) => true,
            _ => false,
        }
    }

    fn swap_in_guard_param_scope(
        &mut self,
        param_syms: &[Sym],
        final_args: &[ValueId],
    ) -> SavedCallerScope {
        let saved = SavedCallerScope {
            env: std::mem::take(&mut self.env),
            immutable: std::mem::take(&mut self.immutable),
            symbol_meta: std::mem::take(&mut self.symbol_meta),
        };
        for (&sym, &arg_val) in param_syms.iter().zip(final_args.iter()) {
            self.env.insert(sym, arg_val);
            self.sync_symbol_meta_from_val(sym, arg_val);
        }
        saved
    }

    fn restore_caller_scope(&mut self, saved: SavedCallerScope) {
        self.env = saved.env;
        self.immutable = saved.immutable;
        self.symbol_meta = saved.symbol_meta;
    }

    fn snapshot_value_meta(&self) -> SavedValueMetaSnapshot {
        SavedValueMetaSnapshot {
            array_meta: self.array_meta.clone(),
            object_meta: self.object_meta.clone(),
            typed_array_meta: self.typed_array_meta.clone(),
            dynamic_array_meta: self.dynamic_array_meta.clone(),
            dynamic_typed_array_meta: self.dynamic_typed_array_meta.clone(),
            string_meta: self.string_meta.clone(),
            dynamic_string_meta: self.dynamic_string_meta.clone(),
            string_constants: self.string_constants.clone(),
            function_meta: self.function_meta.clone(),
            optional_scalar_meta: self.optional_scalar_meta.clone(),
            holey_loads: self.holey_loads.clone(),
            trivial_class_ctors: self.trivial_class_ctors.clone(),
        }
    }

    fn restore_value_meta(&mut self, snap: SavedValueMetaSnapshot) {
        self.array_meta = snap.array_meta;
        self.object_meta = snap.object_meta;
        self.typed_array_meta = snap.typed_array_meta;
        self.dynamic_array_meta = snap.dynamic_array_meta;
        self.dynamic_typed_array_meta = snap.dynamic_typed_array_meta;
        self.string_meta = snap.string_meta;
        self.dynamic_string_meta = snap.dynamic_string_meta;
        self.string_constants = snap.string_constants;
        self.function_meta = snap.function_meta;
        self.optional_scalar_meta = snap.optional_scalar_meta;
        self.holey_loads = snap.holey_loads;
        self.trivial_class_ctors = snap.trivial_class_ctors;
    }

    fn lower_guard_prefix_chain(
        &mut self,
        guards: &[(&Expression, &Expression)],
        callee_id: CalleeId,
        arg_types: &[IrType],
        final_args: &[ValueId],
        ret_ty: IrType,
    ) -> Result<ValueId, LowerError> {
        let join_block = self.func.add_block();
        let join_res = self.func.add_block_param(join_block, ret_ty);
        for &(cond_expr, ret_expr) in guards {
            let cond_raw = self.lower_expr(cond_expr)?;
            let cond_bool = self.lower_to_boolean(cond_raw)?;
            let hit_b = self.func.add_block();
            let miss_b = self.func.add_block();
            self.func.set_terminator(
                self.current,
                Terminator::Brif {
                    cond: cond_bool,
                    then_block: hit_b,
                    then_args: Vec::new(),
                    else_block: miss_b,
                    else_args: Vec::new(),
                },
            );
            let env_before_hit = self.env.clone();
            let sym_meta_before_hit = self.symbol_meta.clone();
            self.current = hit_b;
            let raw_ret = self.lower_expr(ret_expr)?;
            let coerced = if self.func.value_type(raw_ret) == ret_ty {
                raw_ret
            } else if ret_ty == IrType::F64 && self.func.value_type(raw_ret) == IrType::I32 {
                self.func.push_unary(self.current, PushableOp::I32ToF64, raw_ret, IrType::F64)
            } else {
                return Err(LowerError::Unsupported("guard prefix return type mismatch"));
            };
            self.func.set_terminator(
                self.current,
                Terminator::Jump { target: join_block, args: vec![coerced] },
            );
            // Restore pre-`hit_b` SSA environment before lowering `miss_b` so any `lower_select`
            // phi parameters introduced inside `hit_b` cannot leak across non-dominating branches.
            self.env = env_before_hit;
            self.symbol_meta = sym_meta_before_hit;
            self.current = miss_b;
        }
        let sig = CalleeSig { params: arg_types.to_vec().into_boxed_slice(), ret: ret_ty };
        let callee_ref = CalleeRef::Direct { callee_id, sig };
        let miss_val = self
            .func
            .build_call_direct(self.current, callee_ref, final_args)
            .map_err(|_| LowerError::Unsupported("CallDirect failed in guard-prefix miss"))?;
        self.func.set_terminator(
            self.current,
            Terminator::Jump { target: join_block, args: vec![miss_val] },
        );
        self.current = join_block;
        Ok(join_res)
    }

    /// Emits a 1-level inline guard-prefix fast path around a direct self-recursive call site
    /// when safe and within block budget, returning `None` to fall back to a plain `CallDirect`.
    pub(super) fn try_emit_recursive_guard_prefix_call(
        &mut self,
        (callee_sym, callee_id, is_self_call): (Sym, CalleeId, bool),
        fn_decl: &FnDecl,
        param_list: &[boa_ast::function::FormalParameter],
        (arg_types, final_args, ret_ty): (&[IrType], &[ValueId], IrType),
    ) -> Option<ValueId> {
        if self.is_probe
            || is_self_call
            || !matches!(ret_ty, IrType::I32 | IrType::F64 | IrType::Bool)
            || self.func.blocks().len() > MAX_CALLER_BLOCKS_FOR_GUARD_SPLIT
            || final_args.len() != param_list.len()
        {
            return None;
        }
        let plan =
            extract_guard_prefix_plan(callee_sym, fn_decl, param_list, &self.global_constants)?;
        if plan
            .indexed_params
            .iter()
            .any(|&p_idx| !self.arg_supports_scalar_index_guard(final_args[p_idx]))
        {
            return None;
        }
        // Snapshot IR + ALL per-ValueId metadata maps so any failure reverts atomically.
        let backup_func = self.func.clone();
        let backup_block = self.current;
        let backup_meta = self.snapshot_value_meta();
        let saved_scope = self.swap_in_guard_param_scope(&plan.param_syms, final_args);
        let lowered =
            self.lower_guard_prefix_chain(&plan.guards, callee_id, arg_types, final_args, ret_ty);
        self.restore_caller_scope(saved_scope);
        match lowered {
            Ok(val) => Some(val),
            Err(_) => {
                self.func = backup_func;
                self.current = backup_block;
                self.restore_value_meta(backup_meta);
                None
            }
        }
    }
}
