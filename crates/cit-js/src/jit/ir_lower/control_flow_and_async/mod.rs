//! Branching control flow (`if`/`else`, `switch`), expression dispatch, coroutines (`yield`/`await`),
//! and higher-order array loop lowering (`map`/`filter`/`reduce`) (`boajit::jit::ir_lower::control_flow_and_async`).

use super::*;

impl Lowerer {
    fn lower_if_arm(
        &mut self,
        arm_block: BlockId,
        arm_params: &[ValueId],
        non_null_sym: Option<(Sym, crate::jit::ir::witness::NullCheckKind)>,
        stmt: Option<&Statement>,
        carried: &[Sym],
    ) -> Result<(BlockId, HashMap<Sym, ValueId>, bool), LowerError> {
        self.current = arm_block;
        self.rebind(carried, arm_params);
        if let Some((sym, kind)) = non_null_sym {
            if let Some(&arm_val) = self.env.get(&sym) {
                if let Some(tok) = self.func.mint_non_nullish_from_check(arm_val, kind) {
                    self.func.mark_value_non_null_proven(arm_val, tok);
                }
            }
        }
        if let Some(s) = stmt {
            self.lower_statement(s)?;
        }
        self.scope_out_body_locals(carried);
        let arm_end = self.current;
        let arm_env = self.env.clone();
        let reachable = matches!(self.func.block(arm_end).term, Terminator::Return { value: None });
        Ok((arm_end, arm_env, reachable))
    }

    fn compute_if_join_types(
        &self,
        carried: &[Sym],
        then_reachable: bool,
        else_reachable: bool,
        then_env: &HashMap<Sym, ValueId>,
        else_env: &HashMap<Sym, ValueId>,
    ) -> Result<Vec<IrType>, LowerError> {
        let mut join_types = Vec::with_capacity(carried.len());
        for &sym in carried {
            let ty = match (then_reachable, else_reachable) {
                (true, true) => {
                    let ty_then = self.func.value_type(then_env[&sym]);
                    let ty_else = self.func.value_type(else_env[&sym]);
                    if ty_then == ty_else {
                        ty_then
                    } else if (ty_then == IrType::I32 && ty_else == IrType::F64)
                        || (ty_then == IrType::F64 && ty_else == IrType::I32)
                        || (ty_then == IrType::Bool && ty_else == IrType::F64)
                        || (ty_then == IrType::F64 && ty_else == IrType::Bool)
                    {
                        IrType::F64
                    } else if (ty_then == IrType::Bool && ty_else == IrType::I32)
                        || (ty_then == IrType::I32 && ty_else == IrType::Bool)
                    {
                        IrType::I32
                    } else {
                        return Err(LowerError::Unsupported(
                            "incompatible branch arm types at CFG join",
                        ));
                    }
                }
                (true, false) | (false, false) => self.func.value_type(then_env[&sym]),
                (false, true) => self.func.value_type(else_env[&sym]),
            };
            join_types.push(ty);
        }
        Ok(join_types)
    }

    fn compute_if_join_metas(
        &self,
        carried: &[Sym],
        reachable: (bool, bool),
        envs: (&HashMap<Sym, ValueId>, &HashMap<Sym, ValueId>),
    ) -> Result<Vec<Option<HeapMeta>>, LowerError> {
        let (then_reachable, else_reachable) = reachable;
        let (then_env, else_env) = envs;
        let mut join_metas = Vec::with_capacity(carried.len());
        for &sym in carried {
            let merged = match (then_reachable, else_reachable) {
                (true, false) => self.heap_meta_of(then_env[&sym]),
                (false, true) => self.heap_meta_of(else_env[&sym]),
                (false, false) => None,
                (true, true) => {
                    let tv = then_env[&sym];
                    let ev = else_env[&sym];
                    let tm = self.heap_meta_of(tv);
                    let em = self.heap_meta_of(ev);
                    let is_str = |m: &Option<HeapMeta>| {
                        matches!(m, Some(HeapMeta::String(_) | HeapMeta::DynamicString))
                    };
                    if is_str(&tm) != is_str(&em) {
                        return Err(LowerError::Unsupported(
                            "incompatible string and non-string branch arm merge",
                        ));
                    }
                    let is_nullish = |v: ValueId| {
                        matches!(
                            self.func.node(v).map(|n| n.op),
                            Some(OpCode::ConstNull | OpCode::ConstUndefined)
                        )
                    };
                    match (&tm, &em) {
                        // A TypedArray merged with literal `null`/`undefined` widens to
                        // `DynamicTypedArray(kind)` so every access emits runtime null, shape,
                        // and length guards (never constant-folding `.length`).
                        (Some(HeapMeta::TypedArray(ta)), None) if is_nullish(ev) => {
                            Some(HeapMeta::DynamicTypedArray(ta.kind))
                        }
                        (Some(HeapMeta::DynamicTypedArray(k)), None) if is_nullish(ev) => {
                            Some(HeapMeta::DynamicTypedArray(*k))
                        }
                        (None, Some(HeapMeta::TypedArray(ta))) if is_nullish(tv) => {
                            Some(HeapMeta::DynamicTypedArray(ta.kind))
                        }
                        (None, Some(HeapMeta::DynamicTypedArray(k))) if is_nullish(tv) => {
                            Some(HeapMeta::DynamicTypedArray(*k))
                        }
                        _ => HeapMeta::meet(tm.as_ref(), em.as_ref()),
                    }
                }
            };
            join_metas.push(merged);
        }
        Ok(join_metas)
    }

    fn record_f64_promotions(
        &self,
        i32_seeds: &[Sym],
        base_scope_depth: usize,
        promoted: &mut HashSet<Sym>,
    ) {
        for &sym in i32_seeds {
            if let Some(val) = self.resolve_value_at_scope_depth(sym, base_scope_depth) {
                if self.func.value_type(val) == IrType::F64 {
                    promoted.insert(sym);
                }
            }
        }
    }

    fn probe_if(&mut self, if_stmt: &If) -> Result<(), LowerError> {
        self.lower_expr(if_stmt.cond())?;
        let base_depth = self.scopes.len();
        let i32_seeds: Vec<Sym> = self
            .env
            .iter()
            .filter_map(|(&sym, &v)| (self.func.value_type(v) == IrType::I32).then_some(sym))
            .collect();
        let mut promoted = HashSet::new();
        let saved_env = self.env.clone();
        let saved_immutable = self.immutable.clone();
        let saved_symbol_meta = self.symbol_meta.clone();
        self.lower_statement(if_stmt.body())?;
        self.record_f64_promotions(&i32_seeds, base_depth, &mut promoted);
        if let Some(else_node) = if_stmt.else_node() {
            self.env = saved_env.clone();
            self.immutable = saved_immutable.clone();
            self.symbol_meta = saved_symbol_meta.clone();
            self.lower_statement(else_node)?;
            self.record_f64_promotions(&i32_seeds, base_depth, &mut promoted);
        }
        self.env = saved_env;
        self.immutable = saved_immutable;
        self.symbol_meta = saved_symbol_meta;
        for sym in promoted {
            self.widen_binding_to_f64(sym);
        }
        Ok(())
    }

    /// Lowers an `if`/`else` into a `cond → {then, else} → join` diamond, with the
    /// carried variables merged at `join` via block parameters (phis).
    pub(super) fn lower_if(&mut self, if_stmt: &If) -> Result<(), LowerError> {
        if self.is_probe {
            return self.probe_if(if_stmt);
        }

        let raw_null_check = Self::extract_null_check(if_stmt.cond());
        let pre_cond_val = raw_null_check.and_then(|(s, _, _)| self.env.get(&s).copied());
        let cond = self.lower_expr(if_stmt.cond())?;
        let cond = self.lower_to_boolean(cond)?;
        let null_check = raw_null_check
            .filter(|(s, _, _)| self.env.get(s).copied() == pre_cond_val && pre_cond_val.is_some());
        let carried = self.carried_vars();
        let carried_types = self.carried_types(&carried);
        let carried_metas = self.carried_metas(&carried);
        let then_block = self.func.add_block();
        let else_block = self.func.add_block();
        let join = self.func.add_block();
        let then_params = self.add_carried_params(then_block, &carried_types, &carried_metas);
        let else_params = self.add_carried_params(else_block, &carried_types, &carried_metas);
        let args = self.edge_args(&carried, &carried_types, &carried_metas)?;
        self.func.set_terminator(
            self.current,
            Terminator::Brif {
                cond,
                then_block,
                then_args: args.clone(),
                else_block,
                else_args: args,
            },
        );

        let then_non_null = null_check.and_then(|(s, on_true, k)| on_true.then_some((s, k)));
        let else_non_null = null_check.and_then(|(s, on_true, k)| (!on_true).then_some((s, k)));

        let (then_block_end, then_env, then_reachable) = self.lower_if_arm(
            then_block,
            &then_params,
            then_non_null,
            Some(if_stmt.body()),
            &carried,
        )?;
        let (else_block_end, else_env, else_reachable) = self.lower_if_arm(
            else_block,
            &else_params,
            else_non_null,
            if_stmt.else_node(),
            &carried,
        )?;

        let join_types = self.compute_if_join_types(
            &carried,
            then_reachable,
            else_reachable,
            &then_env,
            &else_env,
        )?;
        let join_metas = self.compute_if_join_metas(
            &carried,
            (then_reachable, else_reachable),
            (&then_env, &else_env),
        )?;
        let join_params = self.add_carried_params(join, &join_types, &join_metas);

        if then_reachable {
            self.current = then_block_end;
            self.env = then_env;
            let then_out = self.edge_args(&carried, &join_types, &join_metas)?;
            self.func
                .set_terminator(then_block_end, Terminator::Jump { target: join, args: then_out });
        }

        if else_reachable {
            self.current = else_block_end;
            self.env = else_env;
            let else_out = self.edge_args(&carried, &join_types, &join_metas)?;
            self.func
                .set_terminator(else_block_end, Terminator::Jump { target: join, args: else_out });
        }

        self.current = join;
        self.rebind(&carried, &join_params);
        Ok(())
    }

    fn lower_switch_dispatch(
        &mut self,
        discrim: ValueId,
        discrim_ty: IrType,
        cases: &[boa_ast::statement::Case],
        case_blocks: &[BlockId],
        carried_spec: (&[Sym], &[IrType], &[Option<HeapMeta>]),
    ) -> Result<(), LowerError> {
        let (carried, carried_types, carried_metas) = carried_spec;
        for (i, case) in cases.iter().enumerate() {
            if let Some(cond_expr) = case.condition() {
                let cond_val = self.lower_expr(cond_expr)?;
                let cond_ty = self.func.value_type(cond_val);
                let both_i32 = discrim_ty == IrType::I32 && cond_ty == IrType::I32;
                let match_val =
                    self.lower_relational(RelationalOp::StrictEqual, discrim, cond_val, both_i32)?;

                self.scope_out_body_locals(carried);
                let then_args = self.edge_args(carried, carried_types, carried_metas)?;
                let next_check_block = self.func.add_block();
                self.func.set_terminator(
                    self.current,
                    Terminator::Brif {
                        cond: match_val,
                        then_block: case_blocks[i],
                        then_args,
                        else_block: next_check_block,
                        else_args: Vec::new(),
                    },
                );
                self.current = next_check_block;
            }
        }
        Ok(())
    }

    fn switch_has_cross_case_lexical_decl(cases: &[boa_ast::statement::Case]) -> bool {
        cases.len() > 1
            && cases.iter().any(|c| {
                c.body().statements().iter().any(|item| {
                    matches!(
                        item,
                        StatementListItem::Declaration(decl)
                            if matches!(
                                &**decl,
                                Declaration::Lexical(_) | Declaration::ClassDeclaration(_)
                            )
                    )
                })
            })
    }

    fn lower_switch_case_bodies(
        &mut self,
        cases: &[boa_ast::statement::Case],
        case_blocks: &[BlockId],
        case_params: &[Vec<ValueId>],
        exit_block: BlockId,
        carried_spec: (&[Sym], &[IrType], &[Option<HeapMeta>]),
        initial_state: (&HashMap<Sym, ValueId>, &HashSet<Sym>, &SymbolMetaTable),
    ) -> Result<(), LowerError> {
        let (carried, carried_types, carried_metas) = carried_spec;
        let (initial_env, initial_immutable, initial_symbol_meta) = initial_state;
        for (i, case) in cases.iter().enumerate() {
            self.current = case_blocks[i];
            self.env = initial_env.clone();
            self.immutable = initial_immutable.clone();
            self.symbol_meta = initial_symbol_meta.clone();
            self.rebind(carried, &case_params[i]);
            self.scopes.push(Vec::new());
            for item in case.body().statements() {
                if self.is_current_terminated() {
                    break;
                }
                self.lower_item(item)?;
            }
            self.pop_scope();

            if !self.is_current_terminated() {
                self.scope_out_body_locals(carried);
                let next_target =
                    if i + 1 < case_blocks.len() { case_blocks[i + 1] } else { exit_block };
                let out_args = self.edge_args(carried, carried_types, carried_metas)?;
                self.func.set_terminator(
                    self.current,
                    Terminator::Jump { target: next_target, args: out_args },
                );
            }
        }
        Ok(())
    }

    fn probe_switch_cases(
        &mut self,
        cases: &[boa_ast::statement::Case],
        i32_seeds: &[Sym],
        promoted: &mut HashSet<Sym>,
    ) -> Result<(), LowerError> {
        let base_depth = self.scopes.len();
        let entry_env = self.env.clone();
        let entry_immutable = self.immutable.clone();
        let entry_symbol_meta = self.symbol_meta.clone();
        for case in cases {
            if let Some(cond_expr) = case.condition() {
                self.lower_expr(cond_expr)?;
                self.record_f64_promotions(i32_seeds, base_depth, promoted);
            }
        }
        let after_conds_env = self.env.clone();
        let after_conds_immutable = self.immutable.clone();
        let after_conds_symbol_meta = self.symbol_meta.clone();
        for case in cases {
            self.env = after_conds_env.clone();
            self.immutable = after_conds_immutable.clone();
            self.symbol_meta = after_conds_symbol_meta.clone();
            self.scopes.push(Vec::new());
            for item in case.body().statements() {
                self.lower_item(item)?;
                self.record_f64_promotions(i32_seeds, base_depth, promoted);
            }
            self.pop_scope();
        }
        self.env = entry_env;
        self.immutable = entry_immutable;
        self.symbol_meta = entry_symbol_meta;
        for &sym in promoted.iter() {
            self.widen_binding_to_f64(sym);
        }
        Ok(())
    }

    fn switch_f64_widen_candidates(
        &self,
        carried: &[Sym],
        cases: &[boa_ast::statement::Case],
    ) -> HashSet<Sym> {
        let i32_seeds: Vec<Sym> = carried
            .iter()
            .copied()
            .filter(|sym| {
                self.env.get(sym).is_some_and(|&v| self.func.value_type(v) == IrType::I32)
            })
            .collect();
        if i32_seeds.is_empty() {
            return HashSet::new();
        }
        let mut promoted = HashSet::new();
        let mut probe_a = self.clone_for_probe();
        if probe_a.probe_switch_cases(cases, &i32_seeds, &mut promoted).is_err() {
            return HashSet::new();
        }
        if promoted.is_empty() {
            return HashSet::new();
        }
        const MAX_WIDEN_ROUNDS: usize = 4;
        for _ in 0..MAX_WIDEN_ROUNDS {
            let mut probe_b = self.clone_for_probe();
            for &sym in &promoted {
                probe_b.widen_binding_to_f64(sym);
            }
            let prev_len = promoted.len();
            if probe_b.probe_switch_cases(cases, &i32_seeds, &mut promoted).is_err() {
                return HashSet::new();
            }
            if promoted.len() == prev_len {
                return promoted;
            }
        }
        HashSet::new()
    }

    /// Lowers a `switch` statement as a CFG branch cascade and case body sequence.
    pub(super) fn lower_switch(
        &mut self,
        switch_stmt: &Switch,
        label: Option<Sym>,
    ) -> Result<(), LowerError> {
        if self.is_probe {
            self.lower_expr(switch_stmt.val())?;
            let i32_seeds: Vec<Sym> = self
                .env
                .iter()
                .filter_map(|(&sym, &v)| (self.func.value_type(v) == IrType::I32).then_some(sym))
                .collect();
            let mut promoted = HashSet::new();
            return self.probe_switch_cases(switch_stmt.cases(), &i32_seeds, &mut promoted);
        }

        let discrim = self.lower_expr(switch_stmt.val())?;
        let discrim_ty = self.func.value_type(discrim);

        let cases = switch_stmt.cases();
        if cases.is_empty() {
            return Ok(());
        }
        if Self::switch_has_cross_case_lexical_decl(cases) {
            return Err(LowerError::Unsupported(
                "direct lexical declaration in multi-case switch requires TDZ",
            ));
        }

        let exit_block = self.func.add_block();
        let carried = self.carried_vars();
        for sym in self.switch_f64_widen_candidates(&carried, cases) {
            self.widen_binding_to_f64(sym);
        }
        let carried_types = self.carried_types(&carried);
        let carried_metas = self.carried_metas(&carried);
        self.break_targets.push(BreakTarget {
            label,
            block: exit_block,
            carried: carried.clone(),
            types: carried_types.clone(),
            metas: carried_metas.clone(),
            scope_depth: self.scopes.len(),
        });
        let case_blocks: Vec<_> = cases.iter().map(|_| self.func.add_block()).collect();
        let case_params: Vec<Vec<ValueId>> = case_blocks
            .iter()
            .map(|&cb| self.add_carried_params(cb, &carried_types, &carried_metas))
            .collect();
        let default_idx = cases.iter().position(|c| c.condition().is_none());

        self.lower_switch_dispatch(
            discrim,
            discrim_ty,
            cases,
            &case_blocks,
            (&carried, &carried_types, &carried_metas),
        )?;

        let exit_params = self.add_carried_params(exit_block, &carried_types, &carried_metas);
        let fallback_target = match default_idx {
            Some(idx) => case_blocks[idx],
            None => exit_block,
        };
        self.scope_out_body_locals(&carried);
        let fallback_args = self.edge_args(&carried, &carried_types, &carried_metas)?;
        self.func.set_terminator(
            self.current,
            Terminator::Jump { target: fallback_target, args: fallback_args },
        );

        let initial_env = self.env.clone();
        let initial_immutable = self.immutable.clone();
        let initial_symbol_meta = self.symbol_meta.clone();

        self.lower_switch_case_bodies(
            cases,
            &case_blocks,
            &case_params,
            exit_block,
            (&carried, &carried_types, &carried_metas),
            (&initial_env, &initial_immutable, &initial_symbol_meta),
        )?;

        self.break_targets.pop();
        self.current = exit_block;
        self.env = initial_env;
        self.immutable = initial_immutable;
        self.symbol_meta = initial_symbol_meta;
        self.rebind(&carried, &exit_params);
        self.completion = None;
        Ok(())
    }

    /// Lowers `x++`/`x--`/`++x`/`--x` on a bound identifier using the overflow-
    /// guarded add/sub (JS Number semantics, C3a). The pre/post distinction only
    /// affects the expression's *value*; the variable is rebound to the new value
    /// either way.
    fn lower_update(&mut self, update: &Update) -> Result<ValueId, LowerError> {
        let UpdateTarget::Identifier(ident) = update.target() else {
            return Err(LowerError::Unsupported("non-identifier update target"));
        };
        let sym = ident.sym();
        let old =
            *self.env.get(&sym).ok_or(LowerError::Unsupported("update of unbound identifier"))?;
        if self.immutable.contains(&sym) {
            // `const` update is a JS TypeError; deopt so the interpreter throws it.
            return Err(LowerError::Unsupported("update of const binding"));
        }
        let (new, is_pre) = match self.func.value_type(old) {
            IrType::I32 => {
                let one = self.func.push_const_i32(self.current, 1);
                let (op, is_pre) = match update.op() {
                    UpdateOp::IncrementPost => (PushableOp::AddI32Ovf, false),
                    UpdateOp::IncrementPre => (PushableOp::AddI32Ovf, true),
                    UpdateOp::DecrementPost => (PushableOp::SubI32Ovf, false),
                    UpdateOp::DecrementPre => (PushableOp::SubI32Ovf, true),
                };
                let new = self.func.push_binary(self.current, op, old, one, IrType::I32);
                (new, is_pre)
            }
            IrType::F64 => {
                let one = self.func.push_const_f64(self.current, 1.0);
                let (op, is_pre) = match update.op() {
                    UpdateOp::IncrementPost => (PushableOp::AddF64, false),
                    UpdateOp::IncrementPre => (PushableOp::AddF64, true),
                    UpdateOp::DecrementPost => (PushableOp::SubF64, false),
                    UpdateOp::DecrementPre => (PushableOp::SubF64, true),
                };
                let new = self.func.push_binary(self.current, op, old, one, IrType::F64);
                (new, is_pre)
            }
            _ => return Err(LowerError::Unsupported("update target is not numeric")),
        };
        self.env.insert(sym, new);
        self.sync_symbol_meta_from_val(sym, new);
        Ok(if is_pre { new } else { old })
    }

    fn lower_literal_expr(
        &mut self,
        lit: &boa_ast::expression::literal::Literal,
        block: BlockId,
    ) -> Result<ValueId, LowerError> {
        match lit.kind() {
            boa_ast::expression::literal::LiteralKind::Int(n) => {
                Ok(self.func.get_or_create_const_i32(*n))
            }
            boa_ast::expression::literal::LiteralKind::Num(n) => {
                Ok(self.func.get_or_create_const_f64(*n))
            }
            boa_ast::expression::literal::LiteralKind::Bool(b) => {
                let zero = self.func.push_const_i32(block, 0);
                let op = if *b { PushableOp::CmpEqI32 } else { PushableOp::CmpNeI32 };
                Ok(self.func.push_binary(block, op, zero, zero, IrType::Bool))
            }
            boa_ast::expression::literal::LiteralKind::Null => {
                Ok(self.func.get_or_create_const_null())
            }
            boa_ast::expression::literal::LiteralKind::Undefined => {
                Ok(self.func.get_or_create_const_undefined())
            }
            boa_ast::expression::literal::LiteralKind::String(sym) => {
                let str_val = self
                    .interner
                    .borrow()
                    .resolve(*sym)
                    .map_or_else(|| format!("<sym:{:?}>", sym), |utf8| utf8.to_string());
                if let Some(&cached_val) = self.string_constants.get(&str_val) {
                    return Ok(cached_val);
                }
                let rope = RopeString::from_string(str_val.clone());
                let static_ptr = crate::value::try_get_or_intern_static_string(&str_val)
                    .ok_or(LowerError::Unsupported("static string pool exhausted"))?;
                let val = self.func.push_const_ptr(self.func.entry(), static_ptr);
                self.string_meta.insert(val, rope);
                self.string_constants.insert(str_val, val);
                Ok(val)
            }
            _ => Err(LowerError::Unsupported(
                "non-numeric/non-string literal (bigint is a later milestone)",
            )),
        }
    }

    fn lower_identifier_expr(
        &mut self,
        ident: &boa_ast::expression::Identifier,
    ) -> Result<ValueId, LowerError> {
        if let Some(&val) = self.env.get(&ident.sym()) {
            let is_non_nullish_heap =
                matches!(self.func.value_type(val), IrType::Val | IrType::Ptr(_))
                    && !matches!(
                        self.func.node(val).map(|n| n.op),
                        Some(OpCode::ConstNull | OpCode::ConstUndefined)
                    );
            if is_non_nullish_heap && self.heap_meta_of(val).is_none() {
                if let Some(meta) = self.symbol_meta.get(&ident.sym()).cloned() {
                    self.install_heap_meta(val, &meta);
                }
            }
            Ok(val)
        } else if self.fn_decls.contains_key(&ident.sym()) {
            let dummy = self.func.push_const_i32(self.current, 0);
            let val = self.func.push_unary(self.current, PushableOp::Alloc, dummy, IrType::Val);
            self.function_meta.insert(val, ident.sym());
            Ok(val)
        } else if let Some(&(ty, raw_val)) = self.global_constants.get(&ident.sym()) {
            match ty {
                IrType::I32 => Ok(self.func.push_const_i32(self.current, raw_val as i32)),
                IrType::F64 => {
                    Ok(self.func.push_const_f64(self.current, f64::from_bits(raw_val as u64)))
                }
                _ => Ok(self.func.get_or_create_const_undefined()),
            }
        } else if let Some(name) = self.interner.borrow().resolve(ident.sym()) {
            match name.utf8() {
                Some(js_ident::NAN) => Ok(self.func.push_const_f64(self.current, f64::NAN)),
                Some(js_ident::INFINITY) => {
                    Ok(self.func.push_const_f64(self.current, f64::INFINITY))
                }
                Some(js_ident::UNDEFINED) => Ok(self.func.get_or_create_const_undefined()),
                _ => Err(LowerError::Unsupported("unbound identifier")),
            }
        } else {
            Err(LowerError::Unsupported("unbound identifier"))
        }
    }

    /// Lowers a single expression to an SSA value, failing closed on anything
    /// outside the integer subset.
    pub(super) fn lower_expr(&mut self, expr: &Expression) -> Result<ValueId, LowerError> {
        let block = self.current;
        match expr {
            Expression::Literal(lit) => self.lower_literal_expr(lit, block),
            Expression::Identifier(ident) => self.lower_identifier_expr(ident),
            Expression::This(_) => self
                .this_val
                .ok_or(LowerError::Unsupported("this expression outside receiver context")),
            Expression::Parenthesized(p) => self.lower_expr(p.expression()),
            Expression::Binary(binary) => self.lower_binary(binary),
            Expression::Assign(assign) => self.lower_assign(assign),
            Expression::Update(update) => self.lower_update(update),
            Expression::ArrayLiteral(array) => self.lower_array_literal(array),
            Expression::ObjectLiteral(obj) => self.lower_object_literal(obj),
            Expression::PropertyAccess(access) => self.lower_property_access(access),
            Expression::Optional(opt) => self.lower_optional(opt),
            Expression::Unary(u) => self.lower_unary(u),
            Expression::Call(call) => self.lower_call(call),
            Expression::New(new_expr) => self.lower_new(new_expr),
            Expression::ClassExpression(c) => self.lower_class_expr(c),
            Expression::Yield(yield_expr) => self.lower_yield(yield_expr),
            Expression::Await(await_expr) => self.lower_await(await_expr),
            // Ternary `cond ? a : b`: a value-yielding diamond on top of the
            // shared `lower_select` primitive. Only the taken arm's `lower_expr`
            // runs in its own block, so the untaken arm's nodes/side effects are
            // never emitted on the taken path (short-circuit is automatic).
            Expression::Conditional(c) => {
                let cond = self.lower_expr(c.condition())?;
                let test = self.lower_to_boolean(cond)?;
                self.lower_select(
                    test,
                    |s| s.lower_expr(c.if_true()),
                    |s| s.lower_expr(c.if_false()),
                )
            }
            _ => Err(LowerError::Unsupported("unsupported expression node")),
        }
    }

    fn lower_yield(
        &mut self,
        yield_expr: &boa_ast::expression::Yield,
    ) -> Result<ValueId, LowerError> {
        let ctx = self
            .coroutine_ctx
            .ok_or(LowerError::Unsupported("yield expression outside coroutine"))?;
        let target_val = if let Some(target) = yield_expr.target() {
            self.lower_expr(target)?
        } else {
            self.func.get_or_create_const_undefined()
        };
        let state_id = self.next_state_id;
        self.next_state_id += 1;

        // Save live environment variables into context slots.
        let env_snapshot: Vec<(Sym, ValueId)> = self.env.iter().map(|(&s, &v)| (s, v)).collect();
        for (sym, val_id) in env_snapshot {
            let val_ty = self.func.value_type(val_id);
            let slot_idx = match self.slot_map.get(&sym) {
                Some(&(s, prev_ty)) => {
                    if prev_ty != val_ty {
                        return Err(LowerError::Unsupported(
                            "coroutine variable type changed across yield points",
                        ));
                    }
                    s
                }
                None => {
                    let s = (self.slot_map.len() as u32) + 2;
                    if s >= 32 {
                        return Err(LowerError::Unsupported(
                            "coroutine exceeds context slot capacity",
                        ));
                    }
                    self.slot_map.insert(sym, (s, val_ty));
                    s
                }
            };
            let slot_const = self.func.get_or_create_const_i32(slot_idx as i32);
            self.func.build_store_context_slot(self.current, ctx, slot_const, val_id);
        }

        // Store state_id into slot 0.
        let slot0 = self.func.get_or_create_const_i32(0);
        let state_const = self.func.get_or_create_const_i32(state_id as i32);
        self.func.build_store_context_slot(self.current, ctx, slot0, state_const);

        // Emit GeneratorYield instruction.
        let yield_res = self.func.push_binary(
            self.current,
            PushableOp::GeneratorYield,
            target_val,
            state_const,
            IrType::Val,
        );

        // Terminate current block with Return.
        self.func.set_terminator(self.current, Terminator::Return { value: Some(yield_res) });

        // Create resumption basic block.
        let resume_block = self.func.add_block();
        self.resume_dispatch.push((state_id, resume_block));
        self.current = resume_block;

        // Reload live environment variables in resumption block preserving types.
        let slot_snapshot: Vec<(Sym, u32, IrType)> =
            self.slot_map.iter().map(|(&s, &(idx, ty))| (s, idx, ty)).collect();
        for (sym, slot_idx, val_ty) in slot_snapshot {
            let slot_const = self.func.get_or_create_const_i32(slot_idx as i32);
            let reloaded =
                self.func.build_load_context_slot_typed(self.current, ctx, slot_const, val_ty);
            self.env.insert(sym, reloaded);
            self.sync_symbol_meta_from_val(sym, reloaded);
        }

        // Return sent value from context slot 1.
        let slot1 = self.func.get_or_create_const_i32(1);
        let sent_val = self.func.build_load_context_slot(self.current, ctx, slot1);
        Ok(sent_val)
    }

    fn lower_await(
        &mut self,
        await_expr: &boa_ast::expression::Await,
    ) -> Result<ValueId, LowerError> {
        let ctx = self
            .coroutine_ctx
            .ok_or(LowerError::Unsupported("await expression outside coroutine"))?;
        let target_val = self.lower_expr(await_expr.target())?;
        let state_id = self.next_state_id;
        self.next_state_id += 1;

        // Save live environment variables into context slots.
        let env_snapshot: Vec<(Sym, ValueId)> = self.env.iter().map(|(&s, &v)| (s, v)).collect();
        for (sym, val_id) in env_snapshot {
            let val_ty = self.func.value_type(val_id);
            let slot_idx = match self.slot_map.get(&sym) {
                Some(&(s, prev_ty)) => {
                    if prev_ty != val_ty {
                        return Err(LowerError::Unsupported(
                            "coroutine variable type changed across yield points",
                        ));
                    }
                    s
                }
                None => {
                    let s = (self.slot_map.len() as u32) + 2;
                    if s >= 32 {
                        return Err(LowerError::Unsupported(
                            "coroutine exceeds context slot capacity",
                        ));
                    }
                    self.slot_map.insert(sym, (s, val_ty));
                    s
                }
            };
            let slot_const = self.func.get_or_create_const_i32(slot_idx as i32);
            self.func.build_store_context_slot(self.current, ctx, slot_const, val_id);
        }

        // Store state_id into slot 0.
        let slot0 = self.func.get_or_create_const_i32(0);
        let state_const = self.func.get_or_create_const_i32(state_id as i32);
        self.func.build_store_context_slot(self.current, ctx, slot0, state_const);

        // Emit AsyncSuspend instruction.
        let suspend_res = self.func.push_binary(
            self.current,
            PushableOp::AsyncSuspend,
            target_val,
            state_const,
            IrType::Val,
        );

        // Terminate current block with Return.
        self.func.set_terminator(self.current, Terminator::Return { value: Some(suspend_res) });

        // Create resumption basic block.
        let resume_block = self.func.add_block();
        self.resume_dispatch.push((state_id, resume_block));
        self.current = resume_block;

        // Reload live environment variables in resumption block preserving types.
        let slot_snapshot: Vec<(Sym, u32, IrType)> =
            self.slot_map.iter().map(|(&s, &(idx, ty))| (s, idx, ty)).collect();
        for (sym, slot_idx, val_ty) in slot_snapshot {
            let slot_const = self.func.get_or_create_const_i32(slot_idx as i32);
            let reloaded =
                self.func.build_load_context_slot_typed(self.current, ctx, slot_const, val_ty);
            self.env.insert(sym, reloaded);
            self.sync_symbol_meta_from_val(sym, reloaded);
        }

        // Return resolved value from context slot 1.
        let slot1 = self.func.get_or_create_const_i32(1);
        let resolved_val = self.func.build_load_context_slot(self.current, ctx, slot1);
        Ok(resolved_val)
    }
}

mod hoc;
