//! Higher-order array method lowering (`forEach`/`map`/`filter`/`reduce`) and coroutine dispatch.

use super::*;

impl Lowerer {
    /// Lowers a function call expression `f(a, b, ...)` to a `CallDirect` IR node
    /// (M-CALLS P1 — scalar-leaf direct calls).
    ///
    /// P1 restrictions (all fail-closed to the interpreter):
    /// - Callee must be a simple identifier bound in [`fn_decls`](Self::fn_decls).
    /// - No rest parameters, no default values, no destructuring.
    /// - Callee body must be in the native subset (lowerable by a fresh `Lowerer`).
    /// - No recursion (the callee must not reference itself by name).
    /// - Arg count must equal param count (no under-application / over-application).
    /// - All args must be scalar types (`I32`, `F64`, `Bool`).
    fn extract_hoc_callback_params(expr: &Expression) -> Option<(Vec<Sym>, &[StatementListItem])> {
        let (params, statements) = match expr {
            Expression::ArrowFunction(arrow) => (arrow.parameters(), arrow.body().statements()),
            Expression::FunctionExpression(func) => (func.parameters(), func.body().statements()),
            _ => return None,
        };
        if params.has_rest_parameter() || params.has_expressions() {
            return None;
        }
        let mut syms = Vec::new();
        for param in params.as_ref() {
            match param.variable().binding() {
                Binding::Identifier(ident) => syms.push(ident.sym()),
                _ => return None,
            }
        }
        Some((syms, statements))
    }

    fn setup_hoc_loop_header(
        &mut self,
        kind: ArrayHocKind,
        len_val: ValueId,
        init_acc_val: Option<ValueId>,
        carried: &[Sym],
        carried_types: &[IrType],
        carried_metas: &[Option<HeapMeta>],
    ) -> Result<(BlockId, BlockId, BlockId, BlockId), LowerError> {
        let i_init = self.func.push_const_i32(self.current, 0);
        let header = self.func.add_block();
        self.func.add_loop_header(header);
        let header_params = self.add_carried_params(header, carried_types, carried_metas);
        let mut header_args = self.edge_args(carried, carried_types, carried_metas)?;

        let header_out_idx = if kind == ArrayHocKind::Filter {
            let out_idx_init = self.func.push_const_i32(self.current, 0);
            header_args.push(out_idx_init);
            Some(self.func.add_block_param(header, IrType::I32))
        } else {
            None
        };

        let header_acc = if kind == ArrayHocKind::Reduce {
            let init_val = init_acc_val.ok_or(LowerError::Unsupported(
                "Array.prototype.reduce missing initial accumulator",
            ))?;
            let acc_ty = self.func.value_type(init_val);
            let acc_meta = self.heap_meta_of(init_val);
            header_args.push(init_val);
            let param = self.func.add_block_param(header, acc_ty);
            if let Some(meta) = acc_meta {
                self.install_heap_meta(param, &meta);
            }
            Some(param)
        } else {
            None
        };

        header_args.push(i_init);
        self.func
            .set_terminator(self.current, Terminator::Jump { target: header, args: header_args });

        self.current = header;
        self.rebind(carried, &header_params);
        let body_idx = self.func.add_block_param(header, IrType::I32);
        let cmp =
            self.func.push_binary(header, PushableOp::CmpLtI32, body_idx, len_val, IrType::Bool);

        let body_block = self.func.add_block();
        let update_block = self.func.add_block();
        let exit_block = self.func.add_block();

        let mut branch_args = header_params;
        if let Some(out_idx) = header_out_idx {
            branch_args.push(out_idx);
        }
        if let Some(acc) = header_acc {
            branch_args.push(acc);
        }
        branch_args.push(body_idx);

        self.func.set_terminator(
            header,
            Terminator::Brif {
                cond: cmp,
                then_block: body_block,
                then_args: branch_args.clone(),
                else_block: exit_block,
                else_args: branch_args,
            },
        );

        Ok((header, body_block, update_block, exit_block))
    }

    fn lower_hoc_filter_append(
        &mut self,
        res_len: (ValueId, ValueId),
        idx_pair: (ValueId, ValueId),
        item_val: ValueId,
        callback_ret: ValueId,
        update_block: BlockId,
        carried_info: (&[Sym], &[IrType], &[Option<HeapMeta>]),
    ) -> Result<(), LowerError> {
        let (res, len_val) = res_len;
        let (out_idx, cur_body_idx) = idx_pair;
        let (carried, carried_types, carried_metas) = carried_info;
        let cond_bool = self.lower_to_boolean(callback_ret)?;

        let append_block = self.func.add_block();
        let mut else_update_args = self.edge_args(carried, carried_types, carried_metas)?;
        else_update_args.push(out_idx);
        else_update_args.push(cur_body_idx);

        self.func.set_terminator(
            self.current,
            Terminator::Brif {
                cond: cond_bool,
                then_block: append_block,
                then_args: Vec::new(),
                else_block: update_block,
                else_args: else_update_args,
            },
        );

        self.current = append_block;
        self.func.build_checked_store(append_block, res, out_idx, item_val, len_val);
        let one = self.func.push_const_i32(append_block, 1);
        let inc_out_idx =
            self.func.push_binary(append_block, PushableOp::AddI32Ovf, out_idx, one, IrType::I32);

        let mut then_update_args = self.edge_args(carried, carried_types, carried_metas)?;
        then_update_args.push(inc_out_idx);
        then_update_args.push(cur_body_idx);

        self.func.set_terminator(
            append_block,
            Terminator::Jump { target: update_block, args: then_update_args },
        );
        Ok(())
    }

    fn add_hoc_acc_param(
        &mut self,
        block: BlockId,
        kind: ArrayHocKind,
        init_acc_val: Option<ValueId>,
    ) -> Option<ValueId> {
        if kind != ArrayHocKind::Reduce {
            return None;
        }
        let init_val = init_acc_val?;
        let acc_ty = self.func.value_type(init_val);
        let acc_meta = self.heap_meta_of(init_val);
        let param = self.func.add_block_param(block, acc_ty);
        if let Some(meta) = acc_meta {
            self.install_heap_meta(param, &meta);
        }
        Some(param)
    }

    fn emit_hoc_filter_compact_copy(
        &mut self,
        temp_arr: ValueId,
        temp_cap: ValueId,
        out_len: ValueId,
        elem_ty: IrType,
    ) -> ValueId {
        let final_arr = self.func.push_unary(self.current, PushableOp::Alloc, out_len, IrType::Val);
        let k_init = self.func.push_const_i32(self.current, 0);
        let copy_hdr = self.func.add_block();
        self.func.add_loop_header(copy_hdr);
        let copy_body = self.func.add_block();
        let copy_done = self.func.add_block();
        self.func.set_terminator(
            self.current,
            Terminator::Jump { target: copy_hdr, args: vec![k_init] },
        );

        let k_param = self.func.add_block_param(copy_hdr, IrType::I32);
        let cmp =
            self.func.push_binary(copy_hdr, PushableOp::CmpLtI32, k_param, out_len, IrType::Bool);
        self.func.set_terminator(
            copy_hdr,
            Terminator::Brif {
                cond: cmp,
                then_block: copy_body,
                then_args: Vec::new(),
                else_block: copy_done,
                else_args: Vec::new(),
            },
        );

        let loaded = self.func.build_checked_load(copy_body, temp_arr, k_param, temp_cap, elem_ty);
        if let Some(tok) = self.func.mint_slot_type_proven(loaded, elem_ty, false, false) {
            self.func.mark_type_proven(loaded, tok);
        }
        self.func.build_checked_store(copy_body, final_arr, k_param, loaded, out_len);
        let one = self.func.push_const_i32(copy_body, 1);
        let next_k =
            self.func.push_binary(copy_body, PushableOp::AddI32Ovf, k_param, one, IrType::I32);
        self.func
            .set_terminator(copy_body, Terminator::Jump { target: copy_hdr, args: vec![next_k] });

        self.current = copy_done;
        self.dynamic_array_meta.insert(final_arr, DynamicArrayMeta { elem_ty, maybe_holey: false });
        final_arr
    }

    fn finish_hoc_update_and_exit(
        &mut self,
        kind: ArrayHocKind,
        (static_len, src_elem_ty, map_elem_ty): (Option<u32>, IrType, IrType),
        (res_arr, len_val, init_acc_val): (Option<ValueId>, ValueId, Option<ValueId>),
        blocks: (BlockId, BlockId, BlockId),
        carried_info: (&[Sym], &[IrType], &[Option<HeapMeta>]),
    ) -> Result<Option<ValueId>, LowerError> {
        let (header, update_block, exit_block) = blocks;
        let (carried, carried_types, carried_metas) = carried_info;

        let update_params = self.add_carried_params(update_block, carried_types, carried_metas);
        let update_out_idx = (kind == ArrayHocKind::Filter)
            .then(|| self.func.add_block_param(update_block, IrType::I32));
        let update_acc = self.add_hoc_acc_param(update_block, kind, init_acc_val);
        let update_idx = self.func.add_block_param(update_block, IrType::I32);
        self.current = update_block;
        self.rebind(carried, &update_params);

        let one = self.func.push_const_i32(update_block, 1);
        let next_idx = self.func.push_binary(
            update_block,
            PushableOp::AddI32Ovf,
            update_idx,
            one,
            IrType::I32,
        );

        let mut back_args = self.edge_args(carried, carried_types, carried_metas)?;
        if let Some(out_idx) = update_out_idx {
            back_args.push(out_idx);
        }
        if let Some(acc) = update_acc {
            back_args.push(acc);
        }
        back_args.push(next_idx);
        self.func
            .set_terminator(update_block, Terminator::Jump { target: header, args: back_args });

        let exit_params = self.add_carried_params(exit_block, carried_types, carried_metas);
        let exit_out_idx = (kind == ArrayHocKind::Filter)
            .then(|| self.func.add_block_param(exit_block, IrType::I32));
        let exit_acc = self.add_hoc_acc_param(exit_block, kind, init_acc_val);
        let _ = self.func.add_block_param(exit_block, IrType::I32);
        self.current = exit_block;
        self.rebind(carried, &exit_params);
        self.scope_out_body_locals(carried);

        match kind {
            ArrayHocKind::ForEach => Ok(Some(self.func.get_or_create_const_undefined())),
            ArrayHocKind::Map => {
                let res = res_arr.expect("res_arr present for map");
                if let Some(len) = static_len {
                    self.array_meta.insert(res, ArrayMeta { len, elem_ty: map_elem_ty });
                } else {
                    self.dynamic_array_meta
                        .insert(res, DynamicArrayMeta { elem_ty: map_elem_ty, maybe_holey: false });
                }
                Ok(Some(res))
            }
            ArrayHocKind::Filter => {
                let temp_arr = res_arr.expect("res_arr present for filter");
                let out_len = exit_out_idx.expect("exit_out_idx present for filter");
                let final_arr =
                    self.emit_hoc_filter_compact_copy(temp_arr, len_val, out_len, src_elem_ty);
                Ok(Some(final_arr))
            }
            ArrayHocKind::Reduce => Ok(Some(exit_acc.expect("exit_acc present for reduce"))),
        }
    }

    fn emit_hoc_body_terminator(
        &mut self,
        kind: ArrayHocKind,
        res_len_idx: (Option<ValueId>, ValueId, Option<ValueId>, ValueId),
        item_and_ret: (ValueId, ValueId),
        init_acc_val: Option<ValueId>,
        update_block: BlockId,
        carried_info: (&[Sym], &[IrType], &[Option<HeapMeta>]),
    ) -> Result<IrType, LowerError> {
        let (res_arr, len_val, cur_out_idx, cur_body_idx) = res_len_idx;
        let (item_val, callback_ret) = item_and_ret;
        let (carried, carried_types, carried_metas) = carried_info;
        let mut map_elem_ty = IrType::I32;

        match kind {
            ArrayHocKind::ForEach => {
                let mut update_args = self.edge_args(carried, carried_types, carried_metas)?;
                update_args.push(cur_body_idx);
                self.func.set_terminator(
                    self.current,
                    Terminator::Jump { target: update_block, args: update_args },
                );
            }
            ArrayHocKind::Map => {
                let res = res_arr.expect("res_arr present for map");
                map_elem_ty = self.func.value_type(callback_ret);
                self.func.build_checked_store(
                    self.current,
                    res,
                    cur_body_idx,
                    callback_ret,
                    len_val,
                );
                let mut update_args = self.edge_args(carried, carried_types, carried_metas)?;
                update_args.push(cur_body_idx);
                self.func.set_terminator(
                    self.current,
                    Terminator::Jump { target: update_block, args: update_args },
                );
            }
            ArrayHocKind::Filter => {
                let res_v =
                    res_arr.ok_or(LowerError::Unsupported("filter missing result array"))?;
                let out_v =
                    cur_out_idx.ok_or(LowerError::Unsupported("filter missing output index"))?;
                self.lower_hoc_filter_append(
                    (res_v, len_val),
                    (out_v, cur_body_idx),
                    item_val,
                    callback_ret,
                    update_block,
                    carried_info,
                )?;
            }
            ArrayHocKind::Reduce => {
                let init_v = init_acc_val
                    .ok_or(LowerError::Unsupported("reduce missing initial accumulator"))?;
                let acc_ty = self.func.value_type(init_v);
                let ret_ty = self.func.value_type(callback_ret);
                let next_acc = if acc_ty == IrType::F64 && ret_ty == IrType::I32 {
                    self.coerce_to_f64(callback_ret)?
                } else if acc_ty == ret_ty {
                    callback_ret
                } else {
                    return Err(LowerError::Unsupported(
                        "reduce callback return type mismatch with accumulator type",
                    ));
                };
                let mut update_args = self.edge_args(carried, carried_types, carried_metas)?;
                update_args.push(next_acc);
                update_args.push(cur_body_idx);
                self.func.set_terminator(
                    self.current,
                    Terminator::Jump { target: update_block, args: update_args },
                );
            }
        }
        Ok(map_elem_ty)
    }

    fn hoc_expr_may_mutate_or_suspend(expr: &Expression) -> bool {
        match expr {
            Expression::Call(_)
            | Expression::New(_)
            | Expression::Yield(_)
            | Expression::Await(_) => true,
            Expression::Parenthesized(p) => Self::hoc_expr_may_mutate_or_suspend(p.expression()),
            Expression::Unary(u) => Self::hoc_expr_may_mutate_or_suspend(u.target()),
            Expression::Binary(b) => {
                Self::hoc_expr_may_mutate_or_suspend(b.lhs())
                    || Self::hoc_expr_may_mutate_or_suspend(b.rhs())
            }
            Expression::Assign(a) => {
                !matches!(a.lhs(), AssignTarget::Identifier(_))
                    || Self::hoc_expr_may_mutate_or_suspend(a.rhs())
            }
            Expression::Conditional(c) => {
                Self::hoc_expr_may_mutate_or_suspend(c.condition())
                    || Self::hoc_expr_may_mutate_or_suspend(c.if_true())
                    || Self::hoc_expr_may_mutate_or_suspend(c.if_false())
            }
            Expression::PropertyAccess(PropertyAccess::Simple(sp)) => {
                Self::hoc_expr_may_mutate_or_suspend(sp.target())
                    || matches!(
                        sp.field(),
                        PropertyAccessField::Expr(e) if Self::hoc_expr_may_mutate_or_suspend(e)
                    )
            }
            Expression::ArrayLiteral(arr) => arr
                .as_ref()
                .iter()
                .any(|e| e.as_ref().is_some_and(Self::hoc_expr_may_mutate_or_suspend)),
            _ => false,
        }
    }

    fn hoc_stmt_disallowed_in_callback(stmt: &Statement, allow_top_return: bool) -> bool {
        match stmt {
            Statement::Return(ret) => {
                !allow_top_return || ret.target().is_some_and(Self::hoc_expr_may_mutate_or_suspend)
            }
            Statement::Break(_) | Statement::Continue(_) | Statement::Var(_) => true,
            Statement::Expression(e) => Self::hoc_expr_may_mutate_or_suspend(e),
            Statement::Block(blk) => blk
                .statement_list()
                .statements()
                .iter()
                .any(|it| Self::hoc_item_disallowed_in_callback(it, false)),
            Statement::If(i) => {
                Self::hoc_expr_may_mutate_or_suspend(i.cond())
                    || Self::hoc_stmt_disallowed_in_callback(i.body(), false)
                    || i.else_node()
                        .is_some_and(|e| Self::hoc_stmt_disallowed_in_callback(e, false))
            }
            Statement::WhileLoop(w) => {
                Self::hoc_expr_may_mutate_or_suspend(w.condition())
                    || Self::hoc_stmt_disallowed_in_callback(w.body(), false)
            }
            Statement::DoWhileLoop(dw) => {
                Self::hoc_stmt_disallowed_in_callback(dw.body(), false)
                    || Self::hoc_expr_may_mutate_or_suspend(dw.cond())
            }
            Statement::ForLoop(fl) => {
                fl.condition().is_some_and(Self::hoc_expr_may_mutate_or_suspend)
                    || fl.final_expr().is_some_and(Self::hoc_expr_may_mutate_or_suspend)
                    || Self::hoc_stmt_disallowed_in_callback(fl.body(), false)
            }
            Statement::Switch(sw) => {
                Self::hoc_expr_may_mutate_or_suspend(sw.val())
                    || sw.cases().iter().any(|c| {
                        c.condition().is_some_and(Self::hoc_expr_may_mutate_or_suspend)
                            || c.body()
                                .statements()
                                .iter()
                                .any(|it| Self::hoc_item_disallowed_in_callback(it, false))
                    })
            }
            _ => false,
        }
    }

    fn hoc_item_disallowed_in_callback(item: &StatementListItem, allow_top_return: bool) -> bool {
        match item {
            StatementListItem::Statement(s) => {
                Self::hoc_stmt_disallowed_in_callback(s, allow_top_return)
            }
            StatementListItem::Declaration(decl) => match &**decl {
                Declaration::Lexical(lex) => lex
                    .variable_list()
                    .as_ref()
                    .iter()
                    .any(|v| v.init().is_some_and(Self::hoc_expr_may_mutate_or_suspend)),
                _ => true,
            },
        }
    }

    fn try_lower_array_hoc(
        &mut self,
        target: &Expression,
        kind: ArrayHocKind,
        args: &[Expression],
    ) -> Result<Option<ValueId>, LowerError> {
        let base_val = self.lower_expr(target)?;
        let (static_len, src_elem_ty, len_val) =
            if let Some(meta) = self.array_meta.get(&base_val).copied() {
                let count = i32::try_from(meta.len)
                    .ok()
                    .ok_or(LowerError::Unsupported("array length exceeds i32"))?;
                let len_v = self.func.push_const_i32(self.current, count);
                (Some(meta.len), meta.elem_ty, len_v)
            } else if let Some(meta) = self.dynamic_array_meta.get(&base_val).copied() {
                if meta.maybe_holey {
                    return Ok(None);
                }
                let len_v =
                    self.func.push_unary(self.current, PushableOp::ArrayLen, base_val, IrType::I32);
                (None, meta.elem_ty, len_v)
            } else {
                return Ok(None);
            };
        if args.is_empty()
            || matches!(args[0], Expression::Spread(_))
            || (kind == ArrayHocKind::Reduce
                && (args.len() < 2 || matches!(args[1], Expression::Spread(_))))
        {
            return Ok(None);
        }
        let Some((param_syms, statements)) = Self::extract_hoc_callback_params(&args[0]) else {
            return Ok(None);
        };
        if statements.iter().any(|it| Self::hoc_item_disallowed_in_callback(it, true)) {
            return Ok(None);
        }

        let res_arr = (kind == ArrayHocKind::Map || kind == ArrayHocKind::Filter)
            .then(|| self.func.push_unary(self.current, PushableOp::Alloc, len_val, IrType::Val));
        let init_acc_val =
            if kind == ArrayHocKind::Reduce { Some(self.lower_expr(&args[1])?) } else { None };

        let carried = self.carried_vars();
        let carried_types = self.carried_types(&carried);
        let carried_metas = self.carried_metas(&carried);
        let (header, body_block, update_block, exit_block) = self.setup_hoc_loop_header(
            kind,
            len_val,
            init_acc_val,
            &carried,
            &carried_types,
            &carried_metas,
        )?;

        let body_params = self.add_carried_params(body_block, &carried_types, &carried_metas);
        let cur_out_idx = (kind == ArrayHocKind::Filter)
            .then(|| self.func.add_block_param(body_block, IrType::I32));
        let cur_acc = self.add_hoc_acc_param(body_block, kind, init_acc_val);
        let cur_body_idx = self.func.add_block_param(body_block, IrType::I32);
        self.current = body_block;
        self.rebind(&carried, &body_params);

        let item_val =
            self.func.build_checked_load(body_block, base_val, cur_body_idx, len_val, src_elem_ty);
        if let Some(tok) = self.func.mint_slot_type_proven(item_val, src_elem_ty, false, false) {
            self.func.mark_type_proven(item_val, tok);
        }

        self.scopes.push(Vec::new());
        self.bind_hoc_callback_params(
            &param_syms,
            kind,
            (cur_acc, item_val, cur_body_idx, base_val),
        )?;
        let saved_breaks = std::mem::take(&mut self.break_targets);
        let saved_conts = std::mem::take(&mut self.continue_targets);
        let saved_coro = self.coroutine_ctx.take();
        let callback_res = self.lower_callback_body(statements);
        self.break_targets = saved_breaks;
        self.continue_targets = saved_conts;
        self.coroutine_ctx = saved_coro;
        self.pop_scope();
        let callback_ret = callback_res?;

        let map_elem_ty = self.emit_hoc_body_terminator(
            kind,
            (res_arr, len_val, cur_out_idx, cur_body_idx),
            (item_val, callback_ret),
            init_acc_val,
            update_block,
            (&carried, &carried_types, &carried_metas),
        )?;

        self.finish_hoc_update_and_exit(
            kind,
            (static_len, src_elem_ty, map_elem_ty),
            (res_arr, len_val, init_acc_val),
            (header, update_block, exit_block),
            (&carried, &carried_types, &carried_metas),
        )
    }

    fn bind_hoc_callback_params(
        &mut self,
        param_syms: &[boa_interner::Sym],
        kind: ArrayHocKind,
        (cur_acc, item_val, cur_body_idx, base_val): (Option<ValueId>, ValueId, ValueId, ValueId),
    ) -> Result<(), LowerError> {
        let bind_vals: &[ValueId] = match kind {
            ArrayHocKind::ForEach | ArrayHocKind::Map | ArrayHocKind::Filter => {
                &[item_val, cur_body_idx, base_val]
            }
            ArrayHocKind::Reduce => {
                let acc = cur_acc.ok_or(LowerError::Unsupported("reduce missing accumulator"))?;
                &[acc, item_val, cur_body_idx, base_val]
            }
        };
        for (idx, &sym) in param_syms.iter().enumerate() {
            let val = bind_vals
                .get(idx)
                .copied()
                .unwrap_or_else(|| self.func.get_or_create_const_undefined());
            self.record_shadow(sym);
            self.env.insert(sym, val);
            self.immutable.remove(&sym);
            self.sync_symbol_meta_from_val(sym, val);
        }
        Ok(())
    }

    fn lower_callback_body(
        &mut self,
        statements: &[StatementListItem],
    ) -> Result<ValueId, LowerError> {
        let saved_completion = self.completion.take();
        let mut explicit_ret = None;
        for item in statements {
            if let StatementListItem::Statement(stmt) = item {
                if let Statement::Return(ret_stmt) = &**stmt {
                    let val = match ret_stmt.target() {
                        Some(expr) => self.lower_expr(expr)?,
                        None => self.func.get_or_create_const_undefined(),
                    };
                    explicit_ret = Some(val);
                    break;
                }
            }
            self.lower_item(item)?;
        }
        let ret_val = match explicit_ret {
            Some(v) => v,
            None => self.func.get_or_create_const_undefined(),
        };
        self.completion = saved_completion;
        Ok(ret_val)
    }

    pub(in crate::jit::ir_lower) fn try_lower_method_hoc_call(
        &mut self,
        call: &Call,
    ) -> Result<Option<ValueId>, LowerError> {
        let Expression::PropertyAccess(access) = call.function() else {
            return Ok(None);
        };
        let PropertyAccess::Simple(simple) = access else {
            return Err(LowerError::Unsupported("private/super method call"));
        };
        let PropertyAccessField::Const(sym) = simple.field() else {
            return Ok(None);
        };
        let name_opt = self.interner.borrow().resolve(sym.sym()).map(|s| s.to_string());
        if let Some(name) = name_opt {
            let hoc_kind = match name.as_str() {
                array_hoc::FOR_EACH => Some(ArrayHocKind::ForEach),
                array_hoc::MAP => Some(ArrayHocKind::Map),
                array_hoc::FILTER => Some(ArrayHocKind::Filter),
                array_hoc::REDUCE => Some(ArrayHocKind::Reduce),
                _ => None,
            };
            if let Some(kind) = hoc_kind {
                if let Some(val) = self.try_lower_array_hoc(simple.target(), kind, call.args())? {
                    return Ok(Some(val));
                }
            }
        }
        Ok(None)
    }

    pub(in crate::jit::ir_lower) fn build_coroutine_dispatcher(
        &mut self,
        entry_block: BlockId,
        init_block: BlockId,
    ) {
        let Some(ctx) = self.coroutine_ctx else {
            self.func
                .set_terminator(entry_block, Terminator::Jump { target: init_block, args: vec![] });
            return;
        };
        let slot0 = self.func.get_or_create_const_i32(0);
        let state_id =
            self.func.build_load_context_slot_typed(entry_block, ctx, slot0, IrType::I32);

        let mut curr_disp_block = entry_block;
        for &(st_id, res_block) in &self.resume_dispatch {
            let next_check = self.func.add_block();
            let st_const = self.func.get_or_create_const_i32(st_id as i32);
            let cond = self.func.push_binary(
                curr_disp_block,
                PushableOp::CmpEqI32,
                state_id,
                st_const,
                IrType::Bool,
            );
            self.func.set_terminator(
                curr_disp_block,
                Terminator::Brif {
                    cond,
                    then_block: res_block,
                    then_args: Vec::new(),
                    else_block: next_check,
                    else_args: Vec::new(),
                },
            );
            curr_disp_block = next_check;
        }
        self.func.set_terminator(
            curr_disp_block,
            Terminator::Jump { target: init_block, args: Vec::new() },
        );
    }
}
