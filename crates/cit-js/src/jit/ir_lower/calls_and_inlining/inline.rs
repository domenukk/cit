//! Multi-block callee/accessor inlining and callee body lowering.

use super::*;

impl Lowerer {
    fn inline_callee_terminators(
        &mut self,
        callee_func: &IrFunction,
        ret_ty: IrType,
        join_block: BlockId,
        block_map: &HashMap<BlockId, BlockId>,
        value_map: &HashMap<ValueId, ValueId>,
    ) -> Result<(), LowerError> {
        for (idx, callee_block) in callee_func.blocks().iter().enumerate() {
            let callee_b_id = BlockId(idx as u32);
            let target_b = block_map[&callee_b_id];
            match &callee_block.term {
                Terminator::Jump { target, args } => {
                    let mapped_target = block_map[target];
                    let mapped_args: Vec<ValueId> =
                        args.iter().map(|v| *value_map.get(v).unwrap_or(v)).collect();
                    self.func.set_terminator(
                        target_b,
                        Terminator::Jump { target: mapped_target, args: mapped_args },
                    );
                }
                Terminator::Brif { cond, then_block, then_args, else_block, else_args } => {
                    let mapped_cond = *value_map.get(cond).unwrap_or(cond);
                    let mapped_then = block_map[then_block];
                    let mapped_then_args: Vec<ValueId> =
                        then_args.iter().map(|v| *value_map.get(v).unwrap_or(v)).collect();
                    let mapped_else = block_map[else_block];
                    let mapped_else_args: Vec<ValueId> =
                        else_args.iter().map(|v| *value_map.get(v).unwrap_or(v)).collect();
                    self.func.set_terminator(
                        target_b,
                        Terminator::Brif {
                            cond: mapped_cond,
                            then_block: mapped_then,
                            then_args: mapped_then_args,
                            else_block: mapped_else,
                            else_args: mapped_else_args,
                        },
                    );
                }
                Terminator::Return { value } => {
                    let mut ret_val = match value {
                        Some(v) => *value_map.get(v).unwrap_or(v),
                        None => self.func.get_or_create_const_undefined(),
                    };
                    let val_ty = self.func.value_type(ret_val);
                    if val_ty != ret_ty {
                        if ret_ty == IrType::F64 && val_ty == IrType::I32 {
                            ret_val = self.func.push_unary(
                                target_b,
                                PushableOp::I32ToF64,
                                ret_val,
                                IrType::F64,
                            );
                        } else {
                            return Err(LowerError::Unsupported(
                                "inlined callee return value type disagrees with unified return type",
                            ));
                        }
                    }
                    self.func.set_terminator(
                        target_b,
                        Terminator::Jump { target: join_block, args: vec![ret_val] },
                    );
                }
                Terminator::EntryBail { .. } => {
                    return Err(LowerError::Unsupported(
                        "callee containing EntryBail cannot be inlined mid-body",
                    ));
                }
            }
        }
        Ok(())
    }

    /// Inlines a non-recursive callee with internal non-loop control flow directly into
    /// `self.func` at `self.current` with zero `CallDirect` latency.
    ///
    fn inline_callee_instructions(
        &mut self,
        callee_func: &IrFunction,
        block_map: &HashMap<BlockId, BlockId>,
        value_map: &mut HashMap<ValueId, ValueId>,
    ) {
        for (idx, callee_block) in callee_func.blocks().iter().enumerate() {
            let callee_b_id = BlockId(idx as u32);
            let target_b = block_map[&callee_b_id];
            for &inst_val in callee_block.insts() {
                let node = callee_func.node(inst_val).expect("node must exist");
                let is_bounds_p = callee_func.is_bounds_proven(inst_val);
                let is_type_p = callee_func.is_type_proven(inst_val);
                let is_shape_p = callee_func.is_shape_proven(inst_val);
                let is_recv_non_null_p = callee_func.is_receiver_non_null_proven(inst_val);
                let new_inst_val =
                    self.func.push_node(target_b, node, |v| *value_map.get(&v).unwrap_or(&v));
                value_map.insert(inst_val, new_inst_val);
                if is_bounds_p && callee_func.preheader_bounds_guards().is_empty() {
                    self.func.mark_bounds_proven_iv(new_inst_val);
                }
                if is_type_p {
                    if let Some(tok) =
                        self.func.mint_slot_type_proven(new_inst_val, node.ty, false, false)
                    {
                        self.func.mark_type_proven(new_inst_val, tok);
                    }
                }
                if is_shape_p {
                    self.func.mark_shape_proven_iv(new_inst_val);
                }
                if is_recv_non_null_p {
                    self.func.mark_receiver_non_null_proven(new_inst_val);
                }
            }
        }
    }

    /// Inlines a non-recursive callee with internal non-loop control flow directly into
    /// `self.func` at `self.current` with zero `CallDirect` latency.
    ///
    /// Basic blocks of the callee are cloned into `self.func`, parameter values and return
    /// statements are rebound, and return values are merged into an SSA phi node at `join_block`.
    pub(super) fn try_inline_multi_block_callee(
        &mut self,
        callee_func: &IrFunction,
        ret_ty: IrType,
        final_args: &[ValueId],
        callee_ret_meta: Option<HeapMeta>,
        callee_heap_metas: &HashMap<ValueId, HeapMeta>,
    ) -> Result<ValueId, LowerError> {
        if callee_func.blocks().iter().any(|b| matches!(b.term, Terminator::EntryBail { .. })) {
            return Err(LowerError::Unsupported(
                "callee containing EntryBail cannot be inlined mid-body",
            ));
        }
        let caller_active_block = self.current;
        let callee_entry = callee_func.entry();

        // 1. Build block mapping table. Always create a fresh block for callee blocks first.
        let mut block_map: HashMap<BlockId, BlockId> = HashMap::new();
        for (idx, _) in callee_func.blocks().iter().enumerate() {
            let callee_b_id = BlockId(idx as u32);
            let new_b = self.func.add_block();
            block_map.insert(callee_b_id, new_b);
        }
        let callee_entry_target = block_map[&callee_entry];
        self.func.set_terminator(
            caller_active_block,
            Terminator::Jump { target: callee_entry_target, args: Vec::new() },
        );

        // 2. Create the join block in caller with an SSA phi parameter for the return value.
        let join_block = self.func.add_block();
        let join_param = self.func.add_block_param(join_block, ret_ty);

        // 3. Build value mapping table for parameters and values.
        let mut value_map: HashMap<ValueId, ValueId> = HashMap::new();
        let entry_params = &callee_func.block(callee_entry).params;
        for (i, &param_val) in entry_params.iter().enumerate() {
            let mapped = if i < final_args.len() {
                final_args[i]
            } else {
                self.func.get_or_create_const_undefined()
            };
            value_map.insert(param_val, mapped);
        }

        // Non-entry block parameters (phis).
        for (idx, callee_block) in callee_func.blocks().iter().enumerate() {
            let callee_b_id = BlockId(idx as u32);
            if callee_b_id != callee_entry {
                let target_b = block_map[&callee_b_id];
                for &param_val in &callee_block.params {
                    let param_ty = callee_func.value_type(param_val);
                    let new_param = self.func.add_block_param(target_b, param_ty);
                    value_map.insert(param_val, new_param);
                }
            }
        }

        // 4. Inline instructions into mapped blocks.
        self.inline_callee_instructions(callee_func, &block_map, &mut value_map);

        // 5. Map terminators.
        self.inline_callee_terminators(callee_func, ret_ty, join_block, &block_map, &value_map)?;

        // 5b. Map loop headers from callee to caller.
        for lh in callee_func.loop_headers() {
            if let Some(&mapped_block) = block_map.get(&lh.block) {
                self.func.add_loop_header(mapped_block);
            }
        }

        // 6. Transfer heap metadata for join_param and all inlined instructions.
        for (callee_val, &new_val) in &value_map {
            if let Some(meta) = callee_heap_metas.get(callee_val) {
                self.install_heap_meta(new_val, meta);
            }
        }
        if let Some(ref meta) = callee_ret_meta {
            self.install_heap_meta(join_param, meta);
        }

        // 7. Set caller's active block to join_block and return join_param.
        self.current = join_block;
        Ok(join_param)
    }

    fn new_child_lowerer(
        &self,
        fn_decl: &FnDecl,
        has_f64_arg: bool,
        copy_callees: bool,
    ) -> Lowerer {
        let func = IrFunction::new();
        let entry = func.entry();
        Lowerer {
            func,
            current: entry,
            env: HashMap::new(),
            immutable: HashSet::new(),
            completion: None,
            scopes: Vec::new(),
            array_meta: HashMap::new(),
            object_meta: HashMap::new(),
            symbol_meta: SymbolMetaTable::default(),
            string_meta: HashMap::new(),
            dynamic_string_meta: HashSet::new(),
            string_constants: HashMap::new(),
            trivial_class_ctors: HashSet::new(),
            typed_array_meta: HashMap::new(),
            dynamic_array_meta: HashMap::new(),
            dynamic_typed_array_meta: HashMap::new(),
            function_meta: self.function_meta.clone(),
            interner: self.interner.clone(),
            fn_decls: self.fn_decls.clone(),
            accessor_fn_decls: self.accessor_fn_decls.clone(),
            compiled_callees: if copy_callees {
                self.compiled_callees.clone()
            } else {
                HashMap::new()
            },
            callee_ret_types: if copy_callees {
                self.callee_ret_types.clone()
            } else {
                HashMap::new()
            },
            callee_ret_metas: if copy_callees {
                self.callee_ret_metas.clone()
            } else {
                HashMap::new()
            },
            inlined_fns: HashMap::new(),
            coroutine_ctx: None,
            coroutine_kind: fn_decl.coroutine_kind(),
            next_state_id: 1,
            resume_dispatch: Vec::new(),
            slot_map: HashMap::new(),
            this_val: None,
            has_f64_source: fn_decl.body().statements().iter().any(Self::item_has_float_arithmetic)
                || has_f64_arg,
            has_num_literal: fn_decl.body().statements().iter().any(Self::item_has_num_literal),
            is_probe: false,
            global_constants: self.global_constants.clone(),
            class_static_methods: self.class_static_methods.clone(),
            class_static_fields: self.class_static_fields.clone(),
            const_safety: self.const_safety.clone(),
            break_targets: Vec::new(),
            continue_targets: Vec::new(),
            callee_body_cache: Rc::clone(&self.callee_body_cache),
            optional_scalar_meta: HashMap::new(),
            holey_loads: HashSet::new(),
        }
    }

    fn collect_heap_metas(&self) -> HashMap<ValueId, HeapMeta> {
        let mut callee_heap_metas = HashMap::new();
        for (v, meta) in &self.array_meta {
            callee_heap_metas.insert(*v, HeapMeta::Array(*meta));
        }
        for (v, meta) in &self.object_meta {
            callee_heap_metas.insert(*v, HeapMeta::Object(meta.clone()));
        }
        for (v, meta) in &self.typed_array_meta {
            callee_heap_metas.insert(*v, HeapMeta::TypedArray(*meta));
        }
        for (v, &elem_ty) in &self.dynamic_array_meta {
            callee_heap_metas.insert(*v, HeapMeta::DynamicArray(elem_ty));
        }
        for (v, &kind) in &self.dynamic_typed_array_meta {
            callee_heap_metas.insert(*v, HeapMeta::DynamicTypedArray(kind));
        }
        for (v, rope) in &self.string_meta {
            callee_heap_metas.insert(*v, HeapMeta::String(rope.clone()));
        }
        for &v in &self.dynamic_string_meta {
            callee_heap_metas.insert(v, HeapMeta::DynamicString);
        }
        callee_heap_metas
    }

    /// Compiles an accessor function body (getter or setter) with `this` bound to
    /// `receiver_this` and optional extra arguments (for setter value).
    pub(in crate::jit::ir_lower) fn compile_accessor_body(
        &mut self,
        fn_decl: &FnDecl,
        receiver_this: ValueId,
        extra_args: &[(IrType, ValueId)],
    ) -> Result<CompiledBody, LowerError> {
        use boa_ast::declaration::Binding;

        let this_ty = self.func.value_type(receiver_this);
        let param_list = fn_decl.parameters().as_ref();

        let mut body_lowerer = self.new_child_lowerer(fn_decl, this_ty == IrType::F64, false);
        let entry_block = body_lowerer.current;

        // 1. Thread receiver `this` as parameter 0 of the entry block.
        let this_param = body_lowerer.func.add_block_param(entry_block, this_ty);
        body_lowerer.this_val = Some(this_param);
        if let Some(meta) = self.object_meta.get(&receiver_this).cloned() {
            body_lowerer.object_meta.insert(this_param, meta);
        }

        // 2. Bind extra parameters (e.g. setter value parameter).
        for (i, &(arg_ty, _arg_val)) in extra_args.iter().enumerate() {
            if i < param_list.len() {
                let param = &param_list[i];
                let param_val = body_lowerer.func.add_block_param(entry_block, arg_ty);
                match param.variable().binding() {
                    Binding::Identifier(ident) => {
                        body_lowerer.env.insert(ident.sym(), param_val);
                    }
                    Binding::Pattern(pattern) => {
                        body_lowerer.lower_pattern_binding(pattern, param_val, false)?;
                    }
                }
            }
        }

        // 3. Lower accessor body statements.
        for item in fn_decl.body().statements() {
            if body_lowerer.is_current_terminated() {
                break;
            }
            body_lowerer.lower_item(item)?;
        }

        let common_ret_ty = body_lowerer.unify_callee_returns()?;
        let ret_val = body_lowerer.resolve_callee_completion(common_ret_ty)?;
        let ret_was_terminated = body_lowerer.is_current_terminated();

        let final_ret_ty = common_ret_ty.unwrap_or_else(|| body_lowerer.func.value_type(ret_val));
        let ret_meta = body_lowerer.heap_meta_of(ret_val);
        let callee_heap_metas = body_lowerer.collect_heap_metas();
        if !ret_was_terminated {
            body_lowerer
                .func
                .set_terminator(body_lowerer.current, Terminator::Return { value: Some(ret_val) });
        }

        self.compiled_callees.extend(body_lowerer.compiled_callees);
        self.callee_ret_types.extend(body_lowerer.callee_ret_types);
        Ok((body_lowerer.func, final_ret_ty, ret_meta, callee_heap_metas))
    }

    /// Inlines an accessor getter function directly into `self.func` at `self.current`
    /// with zero `CallDirect` or dynamic call overhead, threading `receiver_this` as `this`.
    pub(in crate::jit::ir_lower) fn inline_accessor_getter(
        &mut self,
        fn_decl: &FnDecl,
        receiver_this: ValueId,
    ) -> Result<ValueId, LowerError> {
        let (callee_func, ret_ty, callee_ret_meta, callee_heap_metas) =
            self.compile_accessor_body(fn_decl, receiver_this, &[])?;
        self.try_inline_multi_block_callee(
            &callee_func,
            ret_ty,
            &[receiver_this],
            callee_ret_meta,
            &callee_heap_metas,
        )
    }

    /// Inlines an accessor setter function directly into `self.func` at `self.current`
    /// with zero `CallDirect` or dynamic call overhead, threading `receiver_this` as `this`
    /// and `val` as the setter argument.
    pub(in crate::jit::ir_lower) fn inline_accessor_setter(
        &mut self,
        fn_decl: &FnDecl,
        receiver_this: ValueId,
        val: ValueId,
    ) -> Result<ValueId, LowerError> {
        let val_ty = self.func.value_type(val);
        let (callee_func, ret_ty, callee_ret_meta, callee_heap_metas) =
            self.compile_accessor_body(fn_decl, receiver_this, &[(val_ty, val)])?;
        self.try_inline_multi_block_callee(
            &callee_func,
            ret_ty,
            &[receiver_this, val],
            callee_ret_meta,
            &callee_heap_metas,
        )
    }

    fn bind_callee_params(
        &mut self,
        fn_decl: &FnDecl,
        param_list: &[boa_ast::function::FormalParameter],
        arg_types: &[IrType],
        arg_metas: &[Option<HeapMeta>],
        entry_block: BlockId,
        init_block: BlockId,
    ) -> Result<(), LowerError> {
        use boa_ast::declaration::Binding;
        let has_rest = fn_decl.parameters().has_rest_parameter();
        let fixed_count =
            if has_rest { param_list.len().saturating_sub(1) } else { param_list.len() };

        for i in 0..fixed_count {
            let param = &param_list[i];
            let ty = arg_types[i];
            let param_val = self.func.add_block_param(entry_block, ty);
            let mut bound_val = match arg_metas.get(i) {
                Some(Some(HeapMeta::String(r))) if r.eq_str("__cit_param_undefined__") => {
                    self.func.get_or_create_const_undefined()
                }
                Some(Some(HeapMeta::String(r))) if r.eq_str("__cit_param_null__") => {
                    self.func.get_or_create_const_null()
                }
                Some(Some(meta)) => {
                    self.install_heap_meta(param_val, meta);
                    param_val
                }
                _ => param_val,
            };
            if let Some(init_expr) = param.init() {
                bound_val = self.lower_default_initializer(bound_val, init_expr)?;
            }
            match param.variable().binding() {
                Binding::Identifier(ident) => {
                    let sym = ident.sym();
                    self.global_constants.remove(&sym);
                    self.env.insert(sym, bound_val);
                    self.sync_symbol_meta_from_val(sym, bound_val);
                }
                Binding::Pattern(pattern) => {
                    self.lower_pattern_binding(pattern, bound_val, false)?;
                }
            }
        }

        if has_rest {
            let rest_param = param_list
                .last()
                .ok_or(LowerError::Unsupported("rest parameter list unexpectedly empty"))?;
            let mut rest_vals = Vec::new();
            for &ty in &arg_types[fixed_count..] {
                let p = self.func.add_block_param(entry_block, ty);
                rest_vals.push(p);
            }
            let rest_count = i32::try_from(rest_vals.len())
                .map_err(|_| LowerError::Unsupported("too many rest arguments"))?;
            let count_val = self.func.push_const_i32(init_block, rest_count);
            let rest_arr =
                self.func.push_unary(init_block, PushableOp::Alloc, count_val, IrType::Val);
            for (idx_i, &val) in rest_vals.iter().enumerate() {
                let idx = self.func.push_const_i32(init_block, idx_i as i32);
                let len = self.func.push_const_i32(init_block, rest_count);
                let tok = self.func.mint_inbounds(rest_arr, idx, len);
                self.func.build_store(init_block, rest_arr, idx, val, tok);
            }
            self.array_meta
                .insert(rest_arr, ArrayMeta { len: rest_vals.len() as u32, elem_ty: IrType::Val });
            match rest_param.variable().binding() {
                Binding::Identifier(ident) => {
                    self.env.insert(ident.sym(), rest_arr);
                    self.sync_symbol_meta_from_val(ident.sym(), rest_arr);
                }
                Binding::Pattern(pattern) => {
                    self.lower_pattern_binding(pattern, rest_arr, false)?;
                }
            }
        }
        Ok(())
    }

    fn eval_static_cond_bool(&self, cond: ValueId) -> Option<bool> {
        if let Some(ConstValue::I32(c)) = self.func.const_value(cond) {
            return Some(c != 0);
        }
        let node = self.func.node(cond)?;
        let ops = node.operands();
        if ops.len() == 2 {
            if ops[0] == ops[1] {
                return match node.op {
                    OpCode::CmpEqI32 | OpCode::CmpLeI32 | OpCode::CmpGeI32 => Some(true),
                    OpCode::CmpNeI32 | OpCode::CmpLtI32 | OpCode::CmpGtI32 => Some(false),
                    _ => None,
                };
            }
            if let (Some(ConstValue::I32(a)), Some(ConstValue::I32(b))) =
                (self.func.const_value(ops[0]), self.func.const_value(ops[1]))
            {
                return match node.op {
                    OpCode::CmpEqI32 => Some(a == b),
                    OpCode::CmpNeI32 => Some(a != b),
                    OpCode::CmpLtI32 => Some(a < b),
                    OpCode::CmpLeI32 => Some(a <= b),
                    OpCode::CmpGtI32 => Some(a > b),
                    OpCode::CmpGeI32 => Some(a >= b),
                    _ => None,
                };
            }
        }
        None
    }

    fn block_is_reachable_from_entry(&self, target: BlockId) -> bool {
        let entry = self.func.entry();
        if target == entry {
            return true;
        }
        let mut visited = HashSet::new();
        let mut stack = vec![entry];
        while let Some(b_id) = stack.pop() {
            if !visited.insert(b_id) {
                continue;
            }
            if b_id == target {
                return true;
            }
            match &self.func.block(b_id).term {
                Terminator::Jump { target: t, .. } => stack.push(*t),
                Terminator::Brif { cond, then_block, else_block, .. } => {
                    match self.eval_static_cond_bool(*cond) {
                        Some(true) => stack.push(*then_block),
                        Some(false) => stack.push(*else_block),
                        None => {
                            stack.push(*then_block);
                            stack.push(*else_block);
                        }
                    }
                }
                Terminator::Return { .. } | Terminator::EntryBail { .. } => {}
            }
        }
        false
    }

    fn unify_callee_returns(&mut self) -> Result<Option<IrType>, LowerError> {
        let ret_types: Vec<_> = self
            .func
            .blocks()
            .iter()
            .filter_map(|b| match &b.term {
                Terminator::Return { value: Some(v) }
                    if !self.func.node(*v).is_some_and(|n| {
                        matches!(n.op, OpCode::AsyncSuspend | OpCode::GeneratorYield)
                    }) =>
                {
                    Some(self.func.value_type(*v))
                }
                _ => None,
            })
            .collect();
        if ret_types.is_empty() {
            return Ok(None);
        }
        if ret_types.iter().all(|&t| t == ret_types[0]) {
            return Ok(Some(ret_types[0]));
        }
        if ret_types.iter().all(|&t| matches!(t, IrType::I32 | IrType::F64)) {
            for b_idx in 0..self.func.blocks().len() {
                let b_id = BlockId(b_idx as u32);
                if let Terminator::Return { value: Some(v) } = self.func.block(b_id).term {
                    if self.func.value_type(v) == IrType::I32 {
                        let f64_v =
                            self.func.push_unary(b_id, PushableOp::I32ToF64, v, IrType::F64);
                        self.func.set_terminator(b_id, Terminator::Return { value: Some(f64_v) });
                    }
                }
            }
            return Ok(Some(IrType::F64));
        }
        Err(LowerError::Unsupported("incompatible return types across callee return paths"))
    }

    fn resolve_callee_completion(
        &mut self,
        common_ret_ty: Option<IrType>,
    ) -> Result<ValueId, LowerError> {
        if !self.is_current_terminated() {
            if !self.block_is_reachable_from_entry(self.current) {
                return Ok(match common_ret_ty {
                    Some(IrType::I32) => self.func.push_const_i32(self.current, 0),
                    Some(IrType::Bool) => {
                        let z = self.func.push_const_i32(self.current, 0);
                        self.func.push_binary(
                            self.current,
                            PushableOp::CmpNeI32,
                            z,
                            z,
                            IrType::Bool,
                        )
                    }
                    Some(IrType::F64) => self.func.push_const_f64(self.current, 0.0),
                    _ => self.func.get_or_create_const_undefined(),
                });
            }
            // Control can fall off the end of the function returning `undefined` (`IrType::Val`).
            if let Some(c_ty) = common_ret_ty {
                if c_ty != IrType::Val {
                    return Err(LowerError::Unsupported(
                        "callee can fall off end returning undefined alongside non-Val return",
                    ));
                }
            }
            return Ok(self.func.get_or_create_const_undefined());
        }
        if let Terminator::Return { value: Some(v) } = self.func.block(self.current).term {
            return Ok(v);
        }
        Ok(match common_ret_ty {
            Some(IrType::I32) => self.func.push_const_i32(self.current, 0),
            Some(IrType::Bool) => {
                let z = self.func.push_const_i32(self.current, 0);
                self.func.push_binary(self.current, PushableOp::CmpNeI32, z, z, IrType::Bool)
            }
            Some(IrType::F64) => self.func.push_const_f64(self.current, 0.0),
            _ => self.func.get_or_create_const_undefined(),
        })
    }

    fn wrap_async_callee_returns(
        &mut self,
        ret_val: ValueId,
        ret_was_terminated: bool,
    ) -> Result<ValueId, LowerError> {
        let is_suspended_coroutine = self.coroutine_ctx.is_some();
        if !is_suspended_coroutine
            && !matches!(self.func.value_type(ret_val), IrType::I32 | IrType::F64)
        {
            return Err(LowerError::Unsupported(
                "async function returning non-numeric value requires interpreter",
            ));
        }
        let res = if ret_was_terminated {
            ret_val
        } else {
            self.func.push_unary(self.current, PushableOp::AsyncResolve, ret_val, IrType::Val)
        };
        let mut last_resolved = res;
        for b_idx in 0..self.func.blocks().len() {
            let b_id = BlockId(b_idx as u32);
            if let Terminator::Return { value: Some(v) } = self.func.block(b_id).term {
                let already_resolved = self
                    .func
                    .node(v)
                    .is_some_and(|n| matches!(n.op, OpCode::AsyncResolve | OpCode::AsyncSuspend));
                if !already_resolved {
                    if !is_suspended_coroutine
                        && !matches!(self.func.value_type(v), IrType::I32 | IrType::F64)
                    {
                        return Err(LowerError::Unsupported(
                            "async function returning non-numeric value requires interpreter",
                        ));
                    }
                    let res_v =
                        self.func.push_unary(b_id, PushableOp::AsyncResolve, v, IrType::Val);
                    self.func.set_terminator(b_id, Terminator::Return { value: Some(res_v) });
                    if b_id == self.current {
                        last_resolved = res_v;
                    }
                }
            }
        }
        Ok(last_resolved)
    }

    /// Compiles a callee function body with specialized argument types, returning
    /// both the compiled `IrFunction` body-unit AND the return type.
    pub(in crate::jit::ir_lower) fn compile_callee_body(
        &mut self,
        fn_decl: &FnDecl,
        param_list: &[boa_ast::function::FormalParameter],
        arg_types: &[IrType],
        arg_metas: &[Option<HeapMeta>],
    ) -> Result<CompiledBody, LowerError> {
        let has_f64_arg = arg_types.contains(&IrType::F64)
            || arg_metas.iter().any(|m| match m {
                Some(HeapMeta::DynamicArray(DynamicArrayMeta { elem_ty: IrType::F64, .. }))
                | Some(HeapMeta::Array(ArrayMeta { elem_ty: IrType::F64, .. }))
                | Some(HeapMeta::TypedArray(TypedArrayMeta { elem_ty: IrType::F64, .. })) => true,
                Some(HeapMeta::DynamicTypedArray(k)) => k.ir_elem_ty() == IrType::F64,
                _ => false,
            });
        let mut body_lowerer = self.new_child_lowerer(fn_decl, has_f64_arg, true);

        let is_coroutine = body_lowerer.coroutine_kind.is_some();
        let has_suspensions = is_coroutine && Self::fn_decl_has_suspensions(fn_decl);
        let entry_block = body_lowerer.current;

        let init_block = if has_suspensions {
            let b = body_lowerer.func.add_block();
            let count_val = body_lowerer.func.get_or_create_const_i32(32);
            let ctx = body_lowerer.func.build_create_context(entry_block, count_val);
            body_lowerer.coroutine_ctx = Some(ctx);
            body_lowerer.current = b;
            b
        } else {
            entry_block
        };

        body_lowerer.bind_callee_params(
            fn_decl,
            param_list,
            arg_types,
            arg_metas,
            entry_block,
            init_block,
        )?;

        for item in fn_decl.body().statements() {
            if body_lowerer.is_current_terminated() {
                break;
            }
            body_lowerer.lower_item(item)?;
        }

        let common_ret_ty = body_lowerer.unify_callee_returns()?;
        let ret_val = body_lowerer.resolve_callee_completion(common_ret_ty)?;
        let ret_was_terminated = body_lowerer.is_current_terminated();

        let final_ret_val = if body_lowerer.coroutine_kind == Some(CoroutineKind::Async) {
            body_lowerer.wrap_async_callee_returns(ret_val, ret_was_terminated)?
        } else {
            ret_val
        };

        if !ret_was_terminated {
            body_lowerer.func.set_terminator(
                body_lowerer.current,
                Terminator::Return { value: Some(final_ret_val) },
            );
        }

        if has_suspensions {
            body_lowerer.build_coroutine_dispatcher(entry_block, init_block);
        }

        let ret_ty = body_lowerer.func.value_type(final_ret_val);
        let ret_meta = body_lowerer.heap_meta_of(final_ret_val);
        let callee_heap_metas = body_lowerer.collect_heap_metas();
        self.compiled_callees.extend(body_lowerer.compiled_callees);
        self.callee_ret_types.extend(body_lowerer.callee_ret_types);
        Ok((body_lowerer.func, ret_ty, ret_meta, callee_heap_metas))
    }
}
