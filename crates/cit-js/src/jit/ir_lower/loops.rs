//! Loop lowering (`for`, `while`, `do..while`, `for..in`, `for..of`), loop-carried SSA phi
//! construction, and float-widening loop pre-scans (`boajit::jit::ir_lower::loops`).

use super::*;

impl Lowerer {
    /// A deterministic, ordered snapshot of the in-scope variables. These are the
    /// values carried across a CFG edge as block parameters (phis); `Sym`'s `Ord`
    /// gives a stable order so every edge lists them identically.
    pub(super) fn carried_vars(&self) -> Vec<Sym> {
        let mut carried: Vec<Sym> = self.env.keys().copied().collect();
        carried.sort_unstable();
        carried
    }

    /// Rebinds each carried variable to the corresponding block parameter and synchronizes
    /// its scoped `symbol_meta` atomically so reads in the new block never inherit stale meta.
    pub(super) fn rebind(&mut self, carried: &[Sym], params: &[ValueId]) {
        for (sym, param) in carried.iter().zip(params) {
            self.env.insert(*sym, *param);
            self.sync_symbol_meta_from_val(*sym, *param);
        }
    }

    /// The heap metadata (array/object) tracked for `value`, if any. A carried
    /// `Val` phi is sound to read against only if this is present and preserved
    /// identically across the back-edge (see [`edge_args`](Self::edge_args)).
    pub(super) fn heap_meta_of(&self, value: ValueId) -> Option<HeapMeta> {
        if let Some(meta) = self.typed_array_meta.get(&value) {
            Some(HeapMeta::TypedArray(*meta))
        } else if let Some(&kind) = self.dynamic_typed_array_meta.get(&value) {
            Some(HeapMeta::DynamicTypedArray(kind))
        } else if let Some(meta) = self.array_meta.get(&value) {
            Some(HeapMeta::Array(*meta))
        } else if let Some(&elem_ty) = self.dynamic_array_meta.get(&value) {
            Some(HeapMeta::DynamicArray(elem_ty))
        } else if let Some(meta) = self.object_meta.get(&value) {
            Some(HeapMeta::Object(meta.clone()))
        } else if let Some(sym) = self.function_meta.get(&value) {
            Some(HeapMeta::Function(*sym))
        } else if self.dynamic_string_meta.contains(&value) {
            Some(HeapMeta::DynamicString)
        } else {
            self.string_meta.get(&value).cloned().map(HeapMeta::String)
        }
    }

    /// Records `meta` under a freshly-created phi `param` so a body/exit read
    /// against the param resolves to the same native array/object as the value
    /// that flowed into the phi (the crux of loop-carried heap bindings).
    pub(super) fn install_heap_meta(&mut self, param: ValueId, meta: &HeapMeta) {
        match meta {
            HeapMeta::Array(array) => {
                self.array_meta.insert(param, *array);
            }
            HeapMeta::DynamicArray(elem_ty) => {
                self.dynamic_array_meta.insert(param, *elem_ty);
            }
            HeapMeta::Object(object) => {
                self.object_meta.insert(param, object.clone());
            }
            HeapMeta::String(rope) => {
                self.string_meta.insert(param, rope.clone());
            }
            HeapMeta::DynamicString => {
                self.dynamic_string_meta.insert(param);
            }
            HeapMeta::TypedArray(ta) => {
                self.typed_array_meta.insert(param, *ta);
            }
            HeapMeta::DynamicTypedArray(kind) => {
                self.dynamic_typed_array_meta.insert(param, *kind);
            }
            HeapMeta::Function(sym) => {
                self.function_meta.insert(param, *sym);
            }
        }
    }

    /// The IR type of each carried variable's current binding, in carried order.
    /// A loop/branch types every phi param from its binding (not a hardcoded
    /// i32), so f64 accumulators and `Val` heap references flow through phis.
    pub(super) fn carried_types(&self, carried: &[Sym]) -> Vec<IrType> {
        carried
            .iter()
            .map(|sym| self.env.get(sym).map(|&v| self.func.value_type(v)).unwrap_or(IrType::Val))
            .collect()
    }

    /// The heap metadata of each carried variable's current binding, in carried
    /// order (`None` for scalars). Propagated onto the phi params so reads inside
    /// the body/exit see a statically-known native array/object.
    pub(super) fn carried_metas(&self, carried: &[Sym]) -> Vec<Option<HeapMeta>> {
        carried.iter().map(|sym| self.env.get(sym).and_then(|&v| self.heap_meta_of(v))).collect()
    }

    /// Creates one block parameter per carried variable, typed from `types` and
    /// (for heap references) tagged with the corresponding `metas` entry, so the
    /// header/body/exit/join phi params all describe the same native shapes.
    pub(super) fn add_carried_params(
        &mut self,
        block: BlockId,
        types: &[IrType],
        metas: &[Option<HeapMeta>],
    ) -> Vec<ValueId> {
        types
            .iter()
            .zip(metas)
            .map(|(ty, meta)| {
                let param = self.func.add_block_param(block, *ty);
                if let Some(meta) = meta {
                    self.install_heap_meta(param, meta);
                }
                param
            })
            .collect()
    }

    /// The validated SSA values of `carried` (in carried order), i.e. the
    /// arguments to pass along a CFG edge into the target block's phi params.
    ///
    /// This is the SINGLE choke point for constructing phi-carrying edge
    /// arguments. Every carried value crossing a CFG edge — the loop pre-header
    /// edge, the loop back-edge, the `if` entry edge, and each arm's jump to the
    /// join — flows into a block parameter typed from its binding (see
    /// [`lower_loop`](Self::lower_loop) / [`lower_if`](Self::lower_if)). This
    /// validates two invariants at EVERY edge (not only at merge entry), so it is
    /// structurally impossible for any edge site to obtain args without passing:
    ///
    /// 1. **Type equality** — the arg's IR type MUST equal the destination phi
    ///    param type. This is the anti-laundering guarantee: a comparison's
    ///    `Bool` that [`lower_assign`](Self::lower_assign) rebinds an i32 var to
    ///    inside a loop/branch body can never ride an i32 phi and be returned as
    ///    the wrong JS type with no deopt (a silent differential divergence).
    ///    Generalizing the old i32-only check to "equal to the phi type" strictly
    ///    subsumes it while admitting f64 and `Val` phis.
    /// 2. **Heap-meta consistency** — a `Val` arg is admitted ONLY if it is a
    ///    tracked native array/object whose meta is IDENTICAL to the phi param's
    ///    (same length+elem for arrays; same shape+elem for objects). A body that
    ///    rebinds a carried array to a different length, or an object to a
    ///    different shape, is an inconsistent phi that would break the
    ///    monomorphic-slot speculation, so it fails closed (a clean deopt). Raw
    ///    provenance `Ptr` values are never user bindings and are rejected.
    ///
    /// Every carried symbol is always present in `env` (the environment only ever
    /// gains keys), so indexing cannot panic.
    pub(super) fn resolve_value_at_scope_depth(
        &self,
        sym: Sym,
        scope_depth: usize,
    ) -> Option<ValueId> {
        if scope_depth < self.scopes.len() {
            for frame in &self.scopes[scope_depth..] {
                if let Some(entry) = frame.iter().find(|e| e.sym == sym) {
                    return entry.prev_val;
                }
            }
        }
        self.env.get(&sym).copied()
    }

    pub(super) fn edge_args(
        &mut self,
        carried: &[Sym],
        param_types: &[IrType],
        param_metas: &[Option<HeapMeta>],
    ) -> Result<Vec<ValueId>, LowerError> {
        self.edge_args_at_scope_depth(carried, param_types, param_metas, self.scopes.len())
    }

    pub(super) fn edge_args_at_scope_depth(
        &mut self,
        carried: &[Sym],
        param_types: &[IrType],
        param_metas: &[Option<HeapMeta>],
        scope_depth: usize,
    ) -> Result<Vec<ValueId>, LowerError> {
        let mut args = Vec::with_capacity(carried.len());
        for ((sym, param_ty), param_meta) in carried.iter().zip(param_types).zip(param_metas) {
            let mut value = match self.resolve_value_at_scope_depth(*sym, scope_depth) {
                Some(v) => v,
                None => {
                    if crate::is_debug_deopt_enabled() {
                        let sym_str = self
                            .interner
                            .borrow()
                            .resolve(*sym)
                            .map(|s| s.to_string())
                            .unwrap_or_else(|| "unknown".to_string());
                        eprintln!("MISSING CARRIED SYM IN ENV: '{sym_str}'");
                    }
                    return Err(LowerError::Unsupported(
                        "carried variable missing from environment",
                    ));
                }
            };
            if *param_ty == IrType::F64 && self.func.value_type(value) == IrType::I32 {
                value =
                    self.func.push_unary(self.current, PushableOp::I32ToF64, value, IrType::F64);
            }
            let val_ty = self.func.value_type(value);
            if val_ty != *param_ty {
                if crate::is_debug_deopt_enabled() {
                    let sym_str = self
                        .interner
                        .borrow()
                        .resolve(*sym)
                        .map(|s| s.to_string())
                        .unwrap_or_else(|| "unknown".to_string());
                    eprintln!("EDGE ARGS MISMATCH for symbol '{sym_str}': val_ty={val_ty:?} vs param_ty={param_ty:?}");
                }
                return Err(LowerError::Unsupported(
                    "carried value type does not match phi param type",
                ));
            }
            match param_ty {
                IrType::I32 | IrType::F64 | IrType::Bool => {
                    // Scalars round-trip through the CNP slot model unconditionally.
                }
                IrType::Val => {
                    if self.optional_scalar_meta.contains_key(&value) {
                        return Err(LowerError::Unsupported(
                            "optional-chained scalar union cannot flow across CFG phi",
                        ));
                    }
                    let arg_meta = self.heap_meta_of(value);
                    let arg_is_nullish = matches!(
                        self.func.node(value).map(|n| n.op),
                        Some(OpCode::ConstNull | OpCode::ConstUndefined)
                    );
                    let arg_is_field_val =
                        self.func.node(value).is_some_and(|n| n.op == OpCode::GetField);
                    match (arg_meta, param_meta) {
                        (Some(a), Some(p)) if a.is_subsumed_by(p) => {}
                        (Some(_), None) | (None, None) => {}
                        // DynamicTypedArray emits runtime null/shape/bounds guards on every access.
                        (None, Some(HeapMeta::DynamicTypedArray(_))) if arg_is_nullish => {}
                        // Plain data objects (no accessors) check receiver null + shape + slot tag
                        // at runtime, allowing linked-list `curr = curr.next` / `null` traversal.
                        (None, Some(HeapMeta::Object(_)))
                            if (arg_is_nullish || arg_is_field_val)
                                && self.accessor_fn_decls.is_empty() => {}
                        _ => {
                            return Err(LowerError::Unsupported(
                                "carried heap reference has inconsistent or untracked meta",
                            ));
                        }
                    }
                }
                IrType::Ptr(_) => {
                    return Err(LowerError::Unsupported("raw pointer carried across a CFG edge"));
                }
            }
            args.push(value);
        }
        Ok(args)
    }

    /// Drops variables introduced inside a just-lowered body (those not in
    /// `carried`), scoping them out of the native lane. A later reference then
    /// fails closed in [`lower_expr`](Self::lower_expr) rather than reading a slot
    /// that is undefined when the body ran zero times.
    pub(super) fn scope_out_body_locals(&mut self, carried: &[Sym]) {
        self.env.retain(|sym, _| carried.contains(sym));
        self.symbol_meta.retain_syms(carried);
    }

    /// Lowers a `for` loop: its initializer runs in the current block, then the
    /// condition/body/update form a header→body→exit CFG (see [`Self::lower_loop`]). A
    /// lexical (`let`/`const`) loop variable is scoped to the loop, so the head is
    /// wrapped in a scope frame that is popped once the loop's exit block is live.
    pub(super) fn lower_for(
        &mut self,
        for_loop: &ForLoop,
        label: Option<Sym>,
    ) -> Result<(), LowerError> {
        self.scopes.push(Vec::new());
        if let Some(init) = for_loop.init() {
            match init {
                ForLoopInitializer::Var(var_decl) => self.lower_var(var_decl)?,
                ForLoopInitializer::Lexical(lex) => self.lower_lexical(lex.declaration())?,
                ForLoopInitializer::Expression(expr) => {
                    self.lower_expr(expr)?;
                }
            }
        }
        self.lower_loop(for_loop.condition(), for_loop.body(), for_loop.final_expr(), label)?;
        self.pop_scope();
        Ok(())
    }

    /// Lowers a `while` loop as a loop CFG with no initializer and no update.
    pub(super) fn lower_while(
        &mut self,
        while_loop: &WhileLoop,
        label: Option<Sym>,
    ) -> Result<(), LowerError> {
        self.lower_loop(Some(while_loop.condition()), while_loop.body(), None, label)
    }

    /// Lowers a `do-while` loop.
    pub(super) fn lower_do_while(
        &mut self,
        do_while_loop: &DoWhileLoop,
        label: Option<Sym>,
    ) -> Result<(), LowerError> {
        let carried = self.carried_vars();
        let widen = if self.is_probe {
            HashSet::new()
        } else {
            self.f64_widen_candidates(&carried, do_while_loop.body(), None)
        };
        for sym in &carried {
            if widen.contains(sym) {
                self.widen_binding_to_f64(*sym);
            }
        }
        let param_types = self.carried_types(&carried);
        let mut param_metas = self.carried_metas(&carried);
        self.widen_reassigned_loop_metas(&carried, &mut param_metas, do_while_loop.body(), None);
        let preheader_args = self.edge_args(&carried, &param_types, &param_metas)?;

        let pre_header = self.current;
        let body_block = self.func.add_block();
        let exit_block = self.func.add_block();

        let body_params = self.add_carried_params(body_block, &param_types, &param_metas);
        self.func.set_terminator(
            pre_header,
            Terminator::Jump { target: body_block, args: preheader_args },
        );

        let cond_block = self.func.add_block();

        self.current = body_block;
        self.rebind(&carried, &body_params);
        let scope_depth = self.scopes.len();
        self.break_targets.push(BreakTarget {
            label,
            block: exit_block,
            carried: carried.clone(),
            types: param_types.clone(),
            metas: param_metas.clone(),
            scope_depth,
        });
        self.continue_targets.push(BreakTarget {
            label,
            block: cond_block,
            carried: carried.clone(),
            types: param_types.clone(),
            metas: param_metas.clone(),
            scope_depth,
        });
        self.lower_statement(do_while_loop.body())?;
        self.continue_targets.pop();
        self.break_targets.pop();

        if matches!(self.func.block(self.current).term, Terminator::Return { value: None }) {
            let body_cont_args = self.edge_args(&carried, &param_types, &param_metas)?;
            self.func.set_terminator(
                self.current,
                Terminator::Jump { target: cond_block, args: body_cont_args },
            );
        }

        self.current = cond_block;
        let cond_params = self.add_carried_params(cond_block, &param_types, &param_metas);
        self.rebind(&carried, &cond_params);

        let cond_val = self.lower_expr(do_while_loop.cond())?;
        let cond_val = self.lower_to_boolean(cond_val)?;

        let back_args = self.edge_args(&carried, &param_types, &param_metas)?;
        let exit_params = self.add_carried_params(exit_block, &param_types, &param_metas);

        self.func.set_terminator(
            self.current,
            Terminator::Brif {
                cond: cond_val,
                then_block: body_block,
                then_args: back_args.clone(),
                else_block: exit_block,
                else_args: back_args,
            },
        );

        self.current = exit_block;
        self.scope_out_body_locals(&carried);
        self.rebind(&carried, &exit_params);
        Ok(())
    }

    fn lower_dynamic_array_element_access(
        &mut self,
        base: ValueId,
        idx_val: ValueId,
    ) -> Result<ValueId, LowerError> {
        if let Some(meta) = self.array_meta.get(&base).copied() {
            let len_val = self.func.push_const_i32(self.current, meta.len as i32);
            let load_val =
                self.func.build_checked_load(self.current, base, idx_val, len_val, meta.elem_ty);
            if let Some(tok) = self.func.mint_slot_type_proven(load_val, meta.elem_ty, false, false)
            {
                self.func.mark_type_proven(load_val, tok);
            }
            return Ok(load_val);
        }
        let boxed_idx =
            self.func.push_unary(self.current, PushableOp::BoxI32Val, idx_val, IrType::Val);
        Ok(self.func.push_binary(
            self.current,
            PushableOp::GetComputedProp,
            base,
            boxed_idx,
            IrType::Val,
        ))
    }

    fn lower_iterable_initializer(
        &mut self,
        init: &IterableLoopInitializer,
        val: ValueId,
    ) -> Result<(), LowerError> {
        match init {
            IterableLoopInitializer::Identifier(ident) => {
                let sym = ident.sym();
                self.record_shadow(sym);
                self.env.insert(sym, val);
                Ok(())
            }
            IterableLoopInitializer::Var(var) => match var.binding() {
                Binding::Identifier(ident) => {
                    let sym = ident.sym();
                    self.env.insert(sym, val);
                    Ok(())
                }
                Binding::Pattern(pat) => self.lower_pattern_binding(pat, val, false),
            },
            IterableLoopInitializer::Let(binding) => match binding {
                Binding::Identifier(ident) => {
                    let sym = ident.sym();
                    self.record_shadow(sym);
                    self.env.insert(sym, val);
                    Ok(())
                }
                Binding::Pattern(pat) => self.lower_pattern_binding(pat, val, false),
            },
            IterableLoopInitializer::Const(binding) => match binding {
                Binding::Identifier(ident) => {
                    let sym = ident.sym();
                    self.record_shadow(sym);
                    self.env.insert(sym, val);
                    self.immutable.insert(sym);
                    Ok(())
                }
                Binding::Pattern(pat) => self.lower_pattern_binding(pat, val, true),
            },
            IterableLoopInitializer::Pattern(pat) => self.lower_pattern_binding(pat, val, false),
            IterableLoopInitializer::Access(_) => {
                Err(LowerError::Unsupported("property access iterable loop initializer"))
            }
        }
    }

    pub(super) fn lower_for_in(
        &mut self,
        for_in: &ForInLoop,
        label: Option<Sym>,
    ) -> Result<(), LowerError> {
        let target_val = self.lower_expr(for_in.target())?;
        let keys: Vec<String> = if let Some(meta) = self.object_meta.get(&target_val).cloned() {
            crate::value::shape::key_names(meta.shape_id).unwrap_or_default()
        } else if let Some(meta) = self.array_meta.get(&target_val).cloned() {
            (0..meta.len).map(|i| i.to_string()).collect()
        } else {
            return Err(LowerError::Unsupported("for-in over non-literal object/array"));
        };

        let keys_arr_val = self.create_string_array_literal(&keys)?;
        self.lower_iterable_loop(for_in.initializer(), keys_arr_val, for_in.body(), label)
    }

    pub(super) fn lower_for_of(
        &mut self,
        for_of: &ForOfLoop,
        label: Option<Sym>,
    ) -> Result<(), LowerError> {
        if for_of.r#await() {
            return Err(LowerError::Unsupported("for await of loop"));
        }
        let iterable_val = self.lower_expr(for_of.iterable())?;
        self.lower_iterable_loop(for_of.initializer(), iterable_val, for_of.body(), label)
    }

    fn lower_iterable_loop_step(
        &mut self,
        (header, step_block): (BlockId, BlockId),
        step_params: &[ValueId],
        idx_sym: Sym,
        loop_carried: &[Sym],
        loop_types: &[IrType],
        loop_metas: &[Option<HeapMeta>],
    ) -> Result<(), LowerError> {
        self.continue_targets.pop();
        self.break_targets.pop();
        self.pop_scope();

        if matches!(self.func.block(self.current).term, Terminator::Return { value: None }) {
            let body_out_args = self.edge_args(loop_carried, loop_types, loop_metas)?;
            self.func.set_terminator(
                self.current,
                Terminator::Jump { target: step_block, args: body_out_args },
            );
        }

        self.current = step_block;
        self.rebind(loop_carried, step_params);

        let one = self.func.push_const_i32(self.current, 1);
        let cur_idx_post = self.env[&idx_sym];
        let next_idx = self.func.push_binary(
            self.current,
            PushableOp::AddI32Ovf,
            cur_idx_post,
            one,
            IrType::I32,
        );
        self.env.insert(idx_sym, next_idx);

        let back_args = self.edge_args(loop_carried, loop_types, loop_metas)?;
        self.func
            .set_terminator(self.current, Terminator::Jump { target: header, args: back_args });
        Ok(())
    }

    fn setup_iterable_loop_header(
        &mut self,
        idx_sym: Sym,
        count_val: ValueId,
        carried_info: (&[Sym], &[IrType], &[Option<HeapMeta>]),
        loop_info: (&[Sym], &[IrType], &[Option<HeapMeta>]),
    ) -> Result<([BlockId; 4], [Vec<ValueId>; 3]), LowerError> {
        let (carried, carried_types, carried_metas) = carried_info;
        let (loop_carried, loop_types, loop_metas) = loop_info;

        let header = self.func.add_block();
        let body_block = self.func.add_block();
        let step_block = self.func.add_block();
        let exit_block = self.func.add_block();

        let header_params = self.add_carried_params(header, loop_types, loop_metas);
        let entry_args = self.edge_args(loop_carried, loop_types, loop_metas)?;
        self.func
            .set_terminator(self.current, Terminator::Jump { target: header, args: entry_args });

        self.current = header;
        self.rebind(loop_carried, &header_params);
        let cond = self.func.push_binary(
            header,
            PushableOp::CmpLtI32,
            self.env[&idx_sym],
            count_val,
            IrType::Bool,
        );

        let body_params = self.add_carried_params(body_block, loop_types, loop_metas);
        let step_params = self.add_carried_params(step_block, loop_types, loop_metas);
        let exit_params = self.add_carried_params(exit_block, carried_types, carried_metas);
        let then_args = self.edge_args(loop_carried, loop_types, loop_metas)?;
        let else_args = self.edge_args(carried, carried_types, carried_metas)?;
        self.func.set_terminator(
            header,
            Terminator::Brif {
                cond,
                then_block: body_block,
                then_args,
                else_block: exit_block,
                else_args,
            },
        );

        Ok(([header, body_block, step_block, exit_block], [body_params, step_params, exit_params]))
    }

    fn lower_iterable_loop(
        &mut self,
        init: &IterableLoopInitializer,
        arr_val: ValueId,
        body: &Statement,
        label: Option<Sym>,
    ) -> Result<(), LowerError> {
        let meta = self
            .array_meta
            .get(&arr_val)
            .cloned()
            .ok_or(LowerError::Unsupported("iterable loop over non-array target"))?;
        let count_val = self.func.push_const_i32(self.current, meta.len as i32);
        let zero = self.func.push_const_i32(self.current, 0);

        let carried = self.carried_vars();
        let carried_types = self.carried_types(&carried);
        let carried_metas = self.carried_metas(&carried);

        let idx_name = format!("{}_{}", js_prop::ITER_IDX, self.func.blocks().len());
        let idx_sym = self.interner.borrow_mut().get_or_intern(idx_name.as_str());
        let mut loop_carried = carried.clone();
        loop_carried.push(idx_sym);
        self.env.insert(idx_sym, zero);

        let mut loop_types = carried_types.clone();
        loop_types.push(IrType::I32);
        let mut loop_metas = carried_metas.clone();
        loop_metas.push(None);

        let ([header, body_block, step_block, exit_block], [body_params, step_params, exit_params]) =
            self.setup_iterable_loop_header(
                idx_sym,
                count_val,
                (&carried, &carried_types, &carried_metas),
                (&loop_carried, &loop_types, &loop_metas),
            )?;

        self.current = body_block;
        self.rebind(&loop_carried, &body_params);
        let elem_val = self.lower_dynamic_array_element_access(arr_val, self.env[&idx_sym])?;
        let loop_scope_depth = self.scopes.len();
        self.scopes.push(Vec::new());
        self.lower_iterable_initializer(init, elem_val)?;
        self.break_targets.push(BreakTarget {
            label,
            block: exit_block,
            carried: carried.clone(),
            types: carried_types,
            metas: carried_metas,
            scope_depth: loop_scope_depth,
        });
        self.continue_targets.push(BreakTarget {
            label,
            block: step_block,
            carried: loop_carried.clone(),
            types: loop_types.clone(),
            metas: loop_metas.clone(),
            scope_depth: loop_scope_depth,
        });
        self.lower_statement(body)?;
        self.lower_iterable_loop_step(
            (header, step_block),
            &step_params,
            idx_sym,
            &loop_carried,
            &loop_types,
            &loop_metas,
        )?;
        self.current = exit_block;
        self.rebind(&carried, &exit_params);
        self.env.remove(&idx_sym);
        Ok(())
    }

    /// inserts an `I32ToF64` on the SEED and re-runs the type-directed body
    /// lowering, so any genuine i32-only consumer (an array index, `i++`, a bitwise
    /// op) still fails closed on the f64 input. A wrong decision can therefore only
    /// turn a would-be-native loop into a clean deopt — never a miscompile.
    ///
    /// Method (clone-probe; all probe IR + env mutation is discarded):
    /// 0. Cheap perf-floor gate — skip unless some carried var is i32 AND the
    ///    body/final_expr contains an f64 source. Pure-i32 loops never probe.
    /// A. Probe A (no widening): straight-line lower body+final_expr on a clone.
    ///    `promoted` = the i32-seeded carried vars that end up f64. `Err` ⇒ ∅
    ///    (the loop deopts today anyway — no regression).
    /// B. Probe B (widen the `promoted` seeds): re-lower. If `Ok` AND every
    ///    promoted var still ends f64, `widen = promoted`; otherwise ∅. This is the
    ///    all-or-nothing v1 rule: a widened var that reaches an i32-only site (the
    ///    DUAL-USE case, e.g. it also indexes an array) makes the probe `Err`, so
    ///    we decline and let the loop deopt exactly as it does today.
    pub(super) fn f64_widen_candidates(
        &self,
        carried: &[Sym],
        body: &Statement,
        final_expr: Option<&Expression>,
    ) -> HashSet<Sym> {
        // (0) Perf-floor gate: a widen is only possible if some carried var is
        //     currently i32 and the body can introduce an f64. Otherwise never
        //     probe (pure-i32 loops pay only the shallow AST scan below).
        let any_i32_seeded = carried
            .iter()
            .any(|sym| self.env.get(sym).is_some_and(|&v| self.func.value_type(v) == IrType::I32));
        let any_f64_in_env = self.env.values().any(|&v| self.func.value_type(v) == IrType::F64);
        if !any_i32_seeded
            || (!any_f64_in_env && !self.body_has_f64_source_with_heap(body, final_expr))
        {
            return HashSet::new();
        }

        // (A) Probe A — NO widening. Lower straight-line on a clone from the
        //     pre-header env (types match the i32-phi case). On Err, bail.
        let mut probe_a = self.clone_for_probe();
        if probe_a.lower_probe_body(body, final_expr).is_err() {
            return HashSet::new();
        }
        // promoted = i32-seeded carried vars that Probe A retyped to f64.
        let promoted: HashSet<Sym> = carried
            .iter()
            .copied()
            .filter(|sym| {
                self.env.get(sym).is_some_and(|&v| self.func.value_type(v) == IrType::I32)
                    && (probe_a
                        .env
                        .get(sym)
                        .is_some_and(|&v| probe_a.func.value_type(v) == IrType::F64)
                        || Self::stmt_assigns_mul_to_sym(body, *sym))
            })
            .collect();
        if promoted.is_empty() {
            return HashSet::new();
        }

        // (B) Probe B fixpoint — widen promoted seeds and re-lower so transitive
        //     promotions (e.g. `sign` widening to f64 causing `sum += sign * flips`
        //     to widen `sum` on the next iteration) converge cleanly.
        const MAX_WIDEN_ROUNDS: usize = 4;
        let mut promoted = promoted;
        for _ in 0..MAX_WIDEN_ROUNDS {
            let mut probe_b = self.clone_for_probe();
            for sym in &promoted {
                probe_b.widen_binding_to_f64(*sym);
            }
            if probe_b.lower_probe_body(body, final_expr).is_err() {
                return HashSet::new();
            }
            let all_still_f64 = promoted.iter().all(|sym| {
                probe_b.env.get(sym).is_some_and(|&v| probe_b.func.value_type(v) == IrType::F64)
            });
            if !all_still_f64 {
                return HashSet::new();
            }
            let mut grew = false;
            for &sym in carried {
                if !promoted.contains(&sym)
                    && self.env.get(&sym).is_some_and(|&v| self.func.value_type(v) == IrType::I32)
                    && probe_b
                        .env
                        .get(&sym)
                        .is_some_and(|&v| probe_b.func.value_type(v) == IrType::F64)
                {
                    promoted.insert(sym);
                    grew = true;
                }
            }
            if !grew {
                return promoted;
            }
        }
        HashSet::new()
    }

    /// Widens the SEED of a loop-carried binding to f64: if `sym`'s current value
    /// is i32, emits an `I32ToF64` in the CURRENT (pre-header) block and rebinds
    /// `env[sym]` to the widened value. A no-op if the binding is already f64 (or
    /// any non-i32 type), so it is idempotent. Mirrors the i32 arm of
    /// [`coerce_to_f64`](Self::coerce_to_f64) but rebinds the environment; used
    /// both in the real pre-header pass in [`lower_loop`](Self::lower_loop) and in
    /// Probe B of [`f64_widen_candidates`](Self::f64_widen_candidates) on a clone.
    pub(super) fn widen_binding_to_f64(&mut self, sym: Sym) {
        let Some(&value) = self.env.get(&sym) else {
            return;
        };
        if self.func.value_type(value) == IrType::I32 {
            let widened =
                self.func.push_unary(self.current, PushableOp::I32ToF64, value, IrType::F64);
            self.env.insert(sym, widened);
        }
    }

    /// Straight-line lowers a loop body plus its optional update expression for a
    /// discardable type-probe (see [`f64_widen_candidates`](Self::f64_widen_candidates)).
    /// No loop CFG or phi is built: the body is lowered directly in the current
    /// block over the pre-header env, so the resulting `env` types mirror what the
    /// real body pass would derive — exactly what the probe inspects.
    fn lower_probe_body(
        &mut self,
        body: &Statement,
        final_expr: Option<&Expression>,
    ) -> Result<(), LowerError> {
        self.lower_statement(body)?;
        if let Some(update) = final_expr {
            self.lower_expr(update)?;
        }
        Ok(())
    }

    fn widen_loop_carried_vars(
        &mut self,
        carried: &[Sym],
        body: &Statement,
        final_expr: Option<&Expression>,
    ) {
        for _ in 0..3 {
            let widen = self.f64_widen_candidates(carried, body, final_expr);
            let mut changed = false;
            for sym in carried {
                if widen.contains(sym)
                    && self.env.get(sym).is_some_and(|&v| self.func.value_type(v) == IrType::I32)
                {
                    self.widen_binding_to_f64(*sym);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }

    fn lower_loop_body_stmt(
        &mut self,
        body: &Statement,
        label: Option<Sym>,
        (exit_block, step_block): (BlockId, BlockId),
        carried: &[Sym],
        carried_types: &[IrType],
        carried_metas: &[Option<HeapMeta>],
    ) -> Result<(), LowerError> {
        let scope_depth = self.scopes.len();
        self.break_targets.push(BreakTarget {
            label,
            block: exit_block,
            carried: carried.to_vec(),
            types: carried_types.to_vec(),
            metas: carried_metas.to_vec(),
            scope_depth,
        });
        self.continue_targets.push(BreakTarget {
            label,
            block: step_block,
            carried: carried.to_vec(),
            types: carried_types.to_vec(),
            metas: carried_metas.to_vec(),
            scope_depth,
        });
        self.lower_statement(body)?;
        self.continue_targets.pop();
        self.break_targets.pop();
        self.scope_out_body_locals(carried);
        if !self.is_current_terminated() {
            let step_args = self.edge_args(carried, carried_types, carried_metas)?;
            self.func.set_terminator(
                self.current,
                Terminator::Jump { target: step_block, args: step_args },
            );
        }
        Ok(())
    }

    /// Builds a `header → {body, exit}` loop CFG. Every in-scope variable is
    /// carried as a block parameter (phi) so cross-iteration values flow via SSA
    /// edge arguments; the back-edge re-enters the header with the updated values.
    fn expr_may_reassign_sym(expr: &Expression, target: Sym) -> bool {
        match expr {
            Expression::Assign(assign) => {
                let hits = matches!(
                    assign.lhs(),
                    boa_ast::expression::operator::assign::AssignTarget::Identifier(id)
                        if id.sym() == target
                );
                hits || Self::expr_may_reassign_sym(assign.rhs(), target)
            }
            Expression::Parenthesized(p) => Self::expr_may_reassign_sym(p.expression(), target),
            Expression::Conditional(c) => {
                Self::expr_may_reassign_sym(c.condition(), target)
                    || Self::expr_may_reassign_sym(c.if_true(), target)
                    || Self::expr_may_reassign_sym(c.if_false(), target)
            }
            Expression::Binary(b) => {
                Self::expr_may_reassign_sym(b.lhs(), target)
                    || Self::expr_may_reassign_sym(b.rhs(), target)
            }
            _ => false,
        }
    }

    fn stmt_may_reassign_sym(stmt: &Statement, target: Sym) -> bool {
        match stmt {
            Statement::Expression(e) => Self::expr_may_reassign_sym(e, target),
            Statement::Block(b) => b.statement_list().statements().iter().any(|item| match item {
                StatementListItem::Statement(s) => Self::stmt_may_reassign_sym(s, target),
                StatementListItem::Declaration(_) => false,
            }),
            Statement::If(i) => {
                Self::expr_may_reassign_sym(i.cond(), target)
                    || Self::stmt_may_reassign_sym(i.body(), target)
                    || i.else_node().is_some_and(|e| Self::stmt_may_reassign_sym(e, target))
            }
            Statement::WhileLoop(w) => {
                Self::expr_may_reassign_sym(w.condition(), target)
                    || Self::stmt_may_reassign_sym(w.body(), target)
            }
            Statement::DoWhileLoop(d) => {
                Self::stmt_may_reassign_sym(d.body(), target)
                    || Self::expr_may_reassign_sym(d.cond(), target)
            }
            Statement::ForLoop(f) => {
                Self::stmt_may_reassign_sym(f.body(), target)
                    || f.final_expr().is_some_and(|e| Self::expr_may_reassign_sym(e, target))
            }
            Statement::Switch(sw) => sw.cases().iter().any(|c| {
                c.body().statements().iter().any(|item| match item {
                    StatementListItem::Statement(s) => Self::stmt_may_reassign_sym(s, target),
                    StatementListItem::Declaration(_) => false,
                })
            }),
            Statement::Var(vd) => vd.0.as_ref().iter().any(|v| {
                matches!(v.binding(), boa_ast::declaration::Binding::Identifier(id) if id.sym() == target)
            }),
            _ => false,
        }
    }

    /// Widens fixed-length loop-carried `Array`/`TypedArray` metadata to dynamic-length
    /// whenever the binding is reassigned inside the loop body, preventing stale static
    /// lengths while still allowing safe loop-carried reshapes and runtime null guards.
    fn widen_reassigned_loop_metas(
        &self,
        carried: &[Sym],
        carried_metas: &mut [Option<HeapMeta>],
        body: &Statement,
        final_expr: Option<&Expression>,
    ) {
        for (&sym, meta_slot) in carried.iter().zip(carried_metas.iter_mut()) {
            let reassigned = Self::stmt_may_reassign_sym(body, sym)
                || final_expr.is_some_and(|e| Self::expr_may_reassign_sym(e, sym));
            if !reassigned {
                continue;
            }
            match meta_slot {
                Some(HeapMeta::Array(a)) => {
                    *meta_slot = Some(HeapMeta::DynamicArray(DynamicArrayMeta {
                        elem_ty: a.elem_ty,
                        maybe_holey: false,
                    }));
                }
                Some(HeapMeta::TypedArray(ta)) => {
                    *meta_slot = Some(HeapMeta::DynamicTypedArray(ta.kind));
                }
                _ => {}
            }
        }
    }

    fn lower_loop(
        &mut self,
        condition: Option<&Expression>,
        body: &Statement,
        final_expr: Option<&Expression>,
        label: Option<Sym>,
    ) -> Result<(), LowerError> {
        // An unconditional loop (`for (;;)`) has no i32/bool exit test we model.
        let condition = condition.ok_or(LowerError::Unsupported("loop without condition"))?;

        if self.is_probe {
            self.lower_expr(condition)?;
            self.lower_statement(body)?;
            if let Some(update) = final_expr {
                self.lower_expr(update)?;
            }
            return Ok(());
        }

        let carried = self.carried_vars();
        self.widen_loop_carried_vars(&carried, body, final_expr);

        let carried_types = self.carried_types(&carried);
        let mut carried_metas = self.carried_metas(&carried);
        self.widen_reassigned_loop_metas(&carried, &mut carried_metas, body, final_expr);

        let header = self.func.add_block();
        let header_params = self.add_carried_params(header, &carried_types, &carried_metas);
        let entry_args = self.edge_args(&carried, &carried_types, &carried_metas)?;
        self.func
            .set_terminator(self.current, Terminator::Jump { target: header, args: entry_args });

        self.current = header;
        self.rebind(&carried, &header_params);
        let cond = self.lower_expr(condition)?;
        let cond = self.lower_to_boolean(cond)?;
        let cond_exit = self.current;
        let cond_exit_args = self.edge_args(&carried, &carried_types, &carried_metas)?;

        let body_block = self.func.add_block();
        let exit_block = self.func.add_block();
        let body_params = self.add_carried_params(body_block, &carried_types, &carried_metas);
        let exit_params = self.add_carried_params(exit_block, &carried_types, &carried_metas);
        self.func.set_terminator(
            cond_exit,
            Terminator::Brif {
                cond,
                then_block: body_block,
                then_args: cond_exit_args.clone(),
                else_block: exit_block,
                else_args: cond_exit_args,
            },
        );

        self.current = body_block;
        self.rebind(&carried, &body_params);
        if let Some((sym, true, kind)) = Self::extract_null_check(condition) {
            if let Some(&body_val) = self.env.get(&sym) {
                if let Some(tok) = self.func.mint_non_nullish_from_check(body_val, kind) {
                    self.func.mark_value_non_null_proven(body_val, tok);
                }
            }
        }
        let step_block = self.func.add_block();
        let step_params = self.add_carried_params(step_block, &carried_types, &carried_metas);

        self.lower_loop_body_stmt(
            body,
            label,
            (exit_block, step_block),
            &carried,
            &carried_types,
            &carried_metas,
        )?;

        // Step block: execute final update expression then jump back to loop header.
        self.current = step_block;
        self.rebind(&carried, &step_params);
        if let Some(update) = final_expr {
            self.lower_expr(update)?;
        }
        self.scope_out_body_locals(&carried);
        let step_exit = self.current;
        let back_args = self.edge_args(&carried, &carried_types, &carried_metas)?;
        self.func.set_terminator(step_exit, Terminator::Jump { target: header, args: back_args });

        // Continue after the loop in the exit block.
        self.current = exit_block;
        self.rebind(&carried, &exit_params);
        Ok(())
    }
}
