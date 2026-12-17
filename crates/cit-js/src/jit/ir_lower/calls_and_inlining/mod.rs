//! Direct/indirect function calls, `new` TypedArray/constructor calls, multi-block callee
//! inlining, and accessor/callee body compilation (`boajit::jit::ir_lower::calls_and_inlining`).

use super::*;

const MAX_TYPED_ARRAY_COPY_UNROLL: u32 = 64;

impl Lowerer {
    fn lower_new_typed_array_from_typed(
        &mut self,
        arg_val: ValueId,
        src_meta: TypedArrayMeta,
        kind: TypedArrayKind,
        elem_ty: IrType,
        elem_size: u8,
    ) -> Result<ValueId, LowerError> {
        let len = src_meta.len;
        if len > MAX_TYPED_ARRAY_COPY_UNROLL {
            return Err(LowerError::Unsupported("TypedArray copy exceeds compile-time unroll cap"));
        }
        let len_val =
            self.func.push_const_i32(self.current, i32::try_from(len).expect("len fits i32"));
        let val = self.func.push_alloc(self.current, len_val, ShapeId(kind.shape_id()));
        self.typed_array_meta.insert(val, TypedArrayMeta { kind, len, elem_ty, elem_size });
        for i in 0..len {
            let idx_val = self.func.push_const_i32(self.current, i as i32);
            let src_len = self
                .func
                .push_const_i32(self.current, i32::try_from(src_meta.len).expect("len fits i32"));
            let loaded = self.func.build_checked_load_raw(
                self.current,
                arg_val,
                idx_val,
                src_len,
                src_meta.elem_ty,
                src_meta.kind,
            );
            let store_val = self.coerce_typed_array_store_val(kind, loaded)?;
            self.func.build_checked_store_raw(self.current, val, idx_val, store_val, len_val, kind);
        }
        Ok(val)
    }

    fn lower_new_typed_array_from_array(
        &mut self,
        arg_val: ValueId,
        src_meta: ArrayMeta,
        kind: TypedArrayKind,
        elem_ty: IrType,
        elem_size: u8,
    ) -> Result<ValueId, LowerError> {
        let len = src_meta.len;
        if len > MAX_TYPED_ARRAY_COPY_UNROLL {
            return Err(LowerError::Unsupported(
                "TypedArray copy from array exceeds compile-time unroll cap",
            ));
        }
        let len_val =
            self.func.push_const_i32(self.current, i32::try_from(len).expect("len fits i32"));
        let val = self.func.push_alloc(self.current, len_val, ShapeId(kind.shape_id()));
        self.typed_array_meta.insert(val, TypedArrayMeta { kind, len, elem_ty, elem_size });
        for i in 0..len {
            let idx_val = self.func.push_const_i32(self.current, i as i32);
            let src_len = self
                .func
                .push_const_i32(self.current, i32::try_from(src_meta.len).expect("len fits i32"));
            let loaded = self.func.build_checked_load(
                self.current,
                arg_val,
                idx_val,
                src_len,
                src_meta.elem_ty,
            );
            if let Some(tok) =
                self.func.mint_slot_type_proven(loaded, src_meta.elem_ty, false, false)
            {
                self.func.mark_type_proven(loaded, tok);
            }
            let store_val = self.coerce_typed_array_store_val(kind, loaded)?;
            self.func.build_checked_store_raw(self.current, val, idx_val, store_val, len_val, kind);
        }
        Ok(val)
    }

    fn lower_new_array(&mut self, args: &[Expression]) -> Result<ValueId, LowerError> {
        if args.is_empty() {
            let zero = self.func.push_const_i32(self.current, 0);
            let arr = self.func.push_alloc(self.current, zero, ShapeId::ARRAY);
            self.array_meta.insert(arr, ArrayMeta { len: 0, elem_ty: IrType::I32 });
            return Ok(arr);
        }
        if args.len() != 1 || matches!(args[0], Expression::Spread(_)) {
            return Err(LowerError::Unsupported(
                "multi-arg or spread new Array(...) requires interpreter",
            ));
        }
        let len_val = self.lower_expr(&args[0])?;
        if self.func.value_type(len_val) != IrType::I32 {
            return Err(LowerError::Unsupported(
                "new Array(arg) with non-i32 argument requires interpreter",
            ));
        }
        let checked_len = match self.func.const_value(len_val) {
            Some(ConstValue::I32(c)) if (0..=MAX_NEW_ARRAY_LEN).contains(&c) => len_val,
            Some(ConstValue::I32(_)) => {
                return Err(LowerError::Unsupported(
                    "new Array(len) constant length out of native range",
                ));
            }
            _ => {
                let zero = self.func.push_const_i32(self.current, 0);
                let is_neg = self.func.push_binary(
                    self.current,
                    PushableOp::CmpLtI32,
                    len_val,
                    zero,
                    IrType::Bool,
                );
                let max_len = self.func.push_const_i32(self.current, MAX_NEW_ARRAY_LEN);
                let too_big = self.func.push_binary(
                    self.current,
                    PushableOp::CmpGtI32,
                    len_val,
                    max_len,
                    IrType::Bool,
                );
                self.lower_select(is_neg, Self::force_i32_narrowing_deopt, move |s| {
                    s.lower_select(too_big, Self::force_i32_narrowing_deopt, move |_| Ok(len_val))
                })?
            }
        };
        let arr = self.func.push_alloc(self.current, checked_len, ShapeId::ARRAY);
        self.dynamic_array_meta
            .insert(arr, DynamicArrayMeta { elem_ty: IrType::I32, maybe_holey: true });
        Ok(arr)
    }

    fn lower_new_typed_array_len(
        &mut self,
        arg_val: ValueId,
        kind: TypedArrayKind,
        elem_ty: IrType,
        elem_size: u8,
    ) -> Result<ValueId, LowerError> {
        let max_elems = MAX_NEW_ARRAY_LEN.min(crate::value::MAX_NATIVE_ALLOC_ELEMS as i32);
        match self.func.const_value(arg_val) {
            Some(ConstValue::I32(n)) => {
                if !(0..=max_elems).contains(&n) {
                    return Err(LowerError::Unsupported(
                        "new TypedArray(len) constant length out of native range",
                    ));
                }
                let val = self.func.push_alloc(self.current, arg_val, ShapeId(kind.shape_id()));
                self.typed_array_meta
                    .insert(val, TypedArrayMeta { kind, len: n as u32, elem_ty, elem_size });
                Ok(val)
            }
            _ => {
                let zero = self.func.push_const_i32(self.current, 0);
                let is_neg = self.func.push_binary(
                    self.current,
                    PushableOp::CmpLtI32,
                    arg_val,
                    zero,
                    IrType::Bool,
                );
                let max_v = self.func.push_const_i32(self.current, max_elems);
                let too_big = self.func.push_binary(
                    self.current,
                    PushableOp::CmpGtI32,
                    arg_val,
                    max_v,
                    IrType::Bool,
                );
                let checked_len =
                    self.lower_select(is_neg, Self::force_i32_narrowing_deopt, move |s| {
                        s.lower_select(too_big, Self::force_i32_narrowing_deopt, move |_| {
                            Ok(arg_val)
                        })
                    })?;
                let val = self.func.push_alloc(self.current, checked_len, ShapeId(kind.shape_id()));
                self.dynamic_typed_array_meta.insert(val, kind);
                Ok(val)
            }
        }
    }

    pub(super) fn lower_new(
        &mut self,
        new_expr: &boa_ast::expression::New,
    ) -> Result<ValueId, LowerError> {
        let Expression::Identifier(ident) = new_expr.constructor() else {
            return Err(LowerError::Unsupported("non-identifier new constructor"));
        };
        let sym = ident.sym();
        if let Some(&ctor_val) = self.env.get(&sym) {
            if self.trivial_class_ctors.contains(&ctor_val) && new_expr.arguments().is_empty() {
                if let Some(meta) = self.object_meta.get(&ctor_val).cloned() {
                    if let Some(slot_idx) =
                        crate::value::shape::slot_index(meta.shape_id, js_prop::PROTOTYPE)
                    {
                        let field_meta =
                            FieldMeta::mono(ShapeId(meta.shape_id), SlotIndex(slot_idx));
                        let proto_val = self.func.build_guarded_field_load::<()>(
                            self.current,
                            ctor_val,
                            IrType::Val,
                            field_meta,
                        );
                        return self.alloc_object_with_props(&[(js_prop::PROTO, proto_val)]);
                    }
                }
            }
            return Err(LowerError::Unsupported(
                "non-trivial class constructor or arguments in new expression",
            ));
        }
        let name = self
            .interner
            .borrow()
            .resolve(sym)
            .ok_or(LowerError::Unsupported("unresolvable constructor name"))?
            .to_string();
        if name == js_ident::ARRAY {
            return self.lower_new_array(new_expr.arguments());
        }
        let kind = TypedArrayKind::from_name(name.as_str())
            .ok_or(LowerError::Unsupported("unsupported constructor in new expression"))?;
        let elem_size = kind.elem_size_u8();
        let elem_ty = kind.ir_elem_ty();
        let args = new_expr.arguments();
        if args.len() > 1 {
            return Err(LowerError::Unsupported(
                "typed array constructor with > 1 argument deopts to preserve argument side effects",
            ));
        }
        if args.is_empty() {
            let zero = self.func.push_const_i32(self.current, 0);
            let val = self.func.push_alloc(self.current, zero, ShapeId(kind.shape_id()));
            self.typed_array_meta.insert(val, TypedArrayMeta { kind, len: 0, elem_ty, elem_size });
            return Ok(val);
        }
        let arg_val = self.lower_expr(&args[0])?;
        if let Some(src_meta) = self.typed_array_meta.get(&arg_val).copied() {
            return self
                .lower_new_typed_array_from_typed(arg_val, src_meta, kind, elem_ty, elem_size);
        }
        if let Some(src_meta) = self.array_meta.get(&arg_val).copied() {
            return self
                .lower_new_typed_array_from_array(arg_val, src_meta, kind, elem_ty, elem_size);
        }
        if self.func.value_type(arg_val) == IrType::I32 {
            return self.lower_new_typed_array_len(arg_val, kind, elem_ty, elem_size);
        }
        Err(LowerError::Unsupported("unsupported typed array constructor argument"))
    }

    /// Resolves a call expression target to a known static function or method declaration,
    /// supporting direct identifier bindings, function-pointer aliases, and static class methods.
    fn resolve_callee_decl(&self, function_expr: &Expression) -> Option<(Sym, FnDecl)> {
        match function_expr {
            Expression::Identifier(ident) => {
                if let Some(decl) = self.fn_decls.get(&ident.sym()).cloned() {
                    Some((ident.sym(), decl))
                } else if let Some(&val) = self.env.get(&ident.sym()) {
                    let target_sym = self.function_meta.get(&val).copied().or_else(|| {
                        if let Some(HeapMeta::Function(target_sym)) = self.heap_meta_of(val) {
                            Some(target_sym)
                        } else {
                            None
                        }
                    })?;
                    self.fn_decls.get(&target_sym).cloned().map(|decl| (target_sym, decl))
                } else {
                    None
                }
            }
            Expression::PropertyAccess(PropertyAccess::Simple(simple)) => {
                let (Expression::Identifier(target_id), PropertyAccessField::Const(field_sym)) =
                    (simple.target(), simple.field())
                else {
                    return None;
                };
                self.class_static_methods
                    .get(&(target_id.sym(), field_sym.sym()))
                    .cloned()
                    .map(|decl| (field_sym.sym(), decl))
            }
            _ => None,
        }
    }

    fn lower_indirect_call(&mut self, call: &Call) -> Result<ValueId, LowerError> {
        let callee_val = self.lower_expr(call.function())?;
        let mut arg_values = Vec::new();
        for arg_expr in call.args() {
            arg_values.push(self.lower_expr(arg_expr)?);
        }
        let mut arg_types = Vec::with_capacity(arg_values.len());
        for &arg_val in &arg_values {
            arg_types.push(self.func.value_type(arg_val));
        }
        let sig = CalleeSig { params: arg_types.into_boxed_slice(), ret: IrType::Val };
        let callee_ref = CalleeRef::Indirect { sig, ic_slot_id: 0, pic: None };
        let block = self.current;
        self.func
            .build_call_indirect(block, callee_ref, callee_val, &arg_values)
            .map_err(|_| LowerError::Unsupported("CallIndirect failed"))
    }

    fn lower_call_arguments(
        &mut self,
        args: &[Expression],
        has_rest: bool,
        min_required: usize,
        fixed_count: usize,
    ) -> Result<(Vec<ValueId>, Vec<IrType>), LowerError> {
        let mut arg_values = Vec::new();
        for arg_expr in args {
            if let Expression::Spread(spread) = arg_expr {
                let spread_val = self.lower_expr(spread.target())?;
                if let Some(meta) = self.array_meta.get(&spread_val).copied() {
                    for i in 0..meta.len {
                        let idx_val = self.func.push_const_i32(self.current, i as i32);
                        let len_val = self.func.push_const_i32(self.current, meta.len as i32);
                        let elem_val = self.func.build_checked_load(
                            self.current,
                            spread_val,
                            idx_val,
                            len_val,
                            meta.elem_ty,
                        );
                        if let Some(tok) =
                            self.func.mint_slot_type_proven(elem_val, meta.elem_ty, false, false)
                        {
                            self.func.mark_type_proven(elem_val, tok);
                        }
                        arg_values.push(elem_val);
                    }
                } else {
                    return Err(LowerError::Unsupported(
                        "spread argument target is not a statically-known array",
                    ));
                }
            } else {
                let val = if matches!(
                    arg_expr,
                    Expression::Binary(bin)
                        if matches!(
                            bin.op(),
                            BinaryOp::Arithmetic(ArithmeticOp::Mod | ArithmeticOp::Div)
                        )
                ) {
                    self.lower_expr_wrapping_i32(arg_expr).or_else(|_| self.lower_expr(arg_expr))?
                } else {
                    self.lower_expr(arg_expr)?
                };
                arg_values.push(val);
            }
        }

        if arg_values.len() < min_required || (!has_rest && arg_values.len() > fixed_count) {
            return Err(LowerError::Unsupported(
                "call arg count disagrees with callee parameter count",
            ));
        }

        let final_args = if has_rest {
            arg_values
        } else {
            let mut out = Vec::with_capacity(fixed_count);
            for i in 0..fixed_count {
                if i < arg_values.len() {
                    out.push(arg_values[i]);
                } else {
                    out.push(self.func.get_or_create_const_undefined());
                }
            }
            out
        };

        let mut arg_types = Vec::with_capacity(final_args.len());
        for &arg_val in &final_args {
            let ty = self.func.value_type(arg_val);
            match ty {
                IrType::I32 | IrType::F64 | IrType::Bool | IrType::Val => arg_types.push(ty),
                _ => return Err(LowerError::Unsupported("call argument is not a supported type")),
            }
        }
        Ok((final_args, arg_types))
    }

    fn try_emit_cached_or_recursive_call(
        &mut self,
        (callee_sym, callee_id): (Sym, CalleeId),
        fn_decl: &FnDecl,
        param_list: &[boa_ast::function::FormalParameter],
        arg_types: &[IrType],
        final_args: &[ValueId],
    ) -> Result<Option<ValueId>, LowerError> {
        let is_in_progress_self_call = self
            .compiled_callees
            .get(&callee_id)
            .is_some_and(|cf| cf.blocks().iter().all(|b| b.insts().is_empty()));
        if let Some(&ret_ty) = self.callee_ret_types.get(&callee_id) {
            let cached_meta = self.callee_ret_metas.get(&callee_id).cloned().flatten();
            if cached_meta.is_none() {
                if let Some(fast_res) = self.try_emit_recursive_guard_prefix_call(
                    (callee_sym, callee_id, is_in_progress_self_call),
                    fn_decl,
                    param_list,
                    (arg_types, final_args, ret_ty),
                ) {
                    return Ok(Some(fast_res));
                }
            }
            let sig = CalleeSig { params: arg_types.to_vec().into_boxed_slice(), ret: ret_ty };
            let callee_ref = CalleeRef::Direct { callee_id, sig };
            let block = self.current;
            let res = self
                .func
                .build_call_direct(block, callee_ref, final_args)
                .map_err(|_| LowerError::Unsupported("CallDirect failed for cached callee"))?;
            if let Some(meta) = cached_meta {
                self.install_heap_meta(res, &meta);
            }
            return Ok(Some(res));
        }
        if self.compiled_callees.contains_key(&callee_id) {
            let ret_ty = self.callee_ret_types.get(&callee_id).copied().unwrap_or(IrType::Val);
            let callee_sig =
                CalleeSig { params: arg_types.to_vec().into_boxed_slice(), ret: ret_ty };
            let callee_ref = CalleeRef::Direct { callee_id, sig: callee_sig };
            let block = self.current;
            let res = self
                .func
                .build_call_direct(block, callee_ref, final_args)
                .map_err(|_| LowerError::Unsupported("CallDirect failed for recursive callee"))?;
            return Ok(Some(res));
        }
        Ok(None)
    }

    fn should_inline_callee(
        &self,
        fn_decl: &FnDecl,
        callee_func: &IrFunction,
        callee_id: CalleeId,
        callee_sym: Sym,
    ) -> (bool, bool) {
        let is_recursive = callee_func.blocks().iter().any(|block| {
            block.insts.iter().any(|&inst| {
                matches!(
                    callee_func.callee_ref(inst),
                    Some(CalleeRef::Direct { callee_id: id, .. }) if *id == callee_id
                )
            })
        });
        let inst_count: usize = callee_func.blocks().iter().map(|b| b.insts.len()).sum();
        let inline_count = self.inlined_fns.get(&callee_sym).copied().unwrap_or(0);
        let max_inlines = if is_recursive {
            1
        } else if inst_count <= 40 {
            32
        } else {
            12
        };
        let max_inst_count = if is_recursive {
            if callee_func.blocks().len() <= 8 {
                80
            } else {
                0
            }
        } else if inline_count == 0 {
            600
        } else {
            250
        };
        let can_inline = (fn_decl.coroutine_kind().is_none()
            || (fn_decl.coroutine_kind() == Some(CoroutineKind::Async)
                && !Self::fn_decl_has_suspensions(fn_decl)))
            && inline_count < max_inlines
            && inst_count <= max_inst_count;
        (can_inline, is_recursive)
    }

    fn compile_or_reuse_callee_body(
        &mut self,
        callee_id: CalleeId,
        fn_decl: &FnDecl,
        param_list: &[boa_ast::function::FormalParameter],
        arg_types: &[IrType],
        arg_metas: &[Option<HeapMeta>],
    ) -> Result<CompiledBody, LowerError> {
        let cacheable = matches!(fn_decl, FnDecl::Ordinary(_));
        let predicted_ret = Self::predict_callee_ret_type(fn_decl, arg_types);
        let cache_key = (callee_id, predicted_ret);
        let cached = cacheable
            .then(|| {
                self.callee_body_cache.borrow().get(&cache_key).and_then(|entries| {
                    entries.iter().find(|(metas, _, _, _)| metas.as_slice() == arg_metas).map(
                        |(_, body, sub_c, sub_rt)| (body.clone(), sub_c.clone(), sub_rt.clone()),
                    )
                })
            })
            .flatten();
        if let Some(((mut callee_func, ret_ty, ret_meta, heap_metas), sub_c, sub_rt)) = cached {
            callee_func.set_self_callee_id(callee_id);
            self.compiled_callees.extend(sub_c);
            self.callee_ret_types.extend(sub_rt);
            self.callee_ret_types.insert(callee_id, ret_ty);
            self.callee_ret_metas.insert(callee_id, ret_meta.clone());
            return Ok((callee_func, ret_ty, ret_meta, heap_metas));
        }

        let before_callees: HashSet<CalleeId> = self.compiled_callees.keys().copied().collect();
        self.callee_ret_types.insert(callee_id, predicted_ret);
        self.compiled_callees.insert(callee_id, IrFunction::new());

        let (mut callee_func, mut ret_ty, mut callee_ret_meta, mut callee_heap_metas) =
            self.compile_callee_body(fn_decl, param_list, arg_types, arg_metas)?;
        if ret_ty != predicted_ret {
            let calls_callee = |f: &IrFunction| -> bool {
                f.blocks().iter().any(|b| {
                    b.insts.iter().any(|&iv| {
                        matches!(
                            f.callee_ref(iv),
                            Some(crate::jit::ir::CalleeRef::Direct { callee_id: cid, .. })
                                if *cid == callee_id
                        )
                    })
                })
            };
            let had_recursive_ref = calls_callee(&callee_func)
                || self.compiled_callees.iter().any(|(&cid, cf)| {
                    cid != callee_id && !before_callees.contains(&cid) && calls_callee(cf)
                });
            if had_recursive_ref {
                let stale_cids: Vec<CalleeId> = self
                    .compiled_callees
                    .keys()
                    .copied()
                    .filter(|cid| *cid != callee_id && !before_callees.contains(cid))
                    .collect();
                for cid in stale_cids {
                    self.compiled_callees.remove(&cid);
                    self.callee_ret_types.remove(&cid);
                    self.callee_ret_metas.remove(&cid);
                    self.callee_body_cache.borrow_mut().retain(|(k_cid, _), _| *k_cid != cid);
                }
                self.callee_ret_types.insert(callee_id, ret_ty);
                let (cf2, rt2, crm2, chm2) =
                    self.compile_callee_body(fn_decl, param_list, arg_types, arg_metas)?;
                if rt2 != ret_ty {
                    return Err(LowerError::Unsupported(
                        "recursive callee return type did not stabilize",
                    ));
                }
                callee_func = cf2;
                ret_ty = rt2;
                callee_ret_meta = crm2;
                callee_heap_metas = chm2;
            }
        }
        callee_func.set_self_callee_id(callee_id);
        self.callee_ret_types.insert(callee_id, ret_ty);
        self.callee_ret_metas.insert(callee_id, callee_ret_meta.clone());

        let mut added_callees = HashMap::new();
        let mut added_ret_types = HashMap::new();
        for (&cid, cf) in &self.compiled_callees {
            if cid != callee_id && !before_callees.contains(&cid) {
                added_callees.insert(cid, cf.clone());
                if let Some(&rt) = self.callee_ret_types.get(&cid) {
                    added_ret_types.insert(cid, rt);
                }
            }
        }
        let body = (callee_func, ret_ty, callee_ret_meta, callee_heap_metas);
        if cacheable {
            self.callee_body_cache.borrow_mut().entry(cache_key).or_default().push((
                arg_metas.to_vec(),
                body.clone(),
                added_callees,
                added_ret_types,
            ));
        }
        Ok(body)
    }

    pub(super) fn lower_call(&mut self, call: &Call) -> Result<ValueId, LowerError> {
        if let Some(val) = self.try_lower_method_hoc_call(call)? {
            return Ok(val);
        }
        if let Some(val) = self.try_lower_builtin_call(call)? {
            return Ok(val);
        }

        let Some((callee_sym, fn_decl)) = self.resolve_callee_decl(call.function()) else {
            return self.lower_indirect_call(call);
        };
        self.lower_direct_fn_decl_call(callee_sym, &fn_decl, call.args())
    }

    pub(super) fn lower_direct_fn_decl_call(
        &mut self,
        callee_sym: Sym,
        fn_decl: &FnDecl,
        call_args: &[Expression],
    ) -> Result<ValueId, LowerError> {
        let params = fn_decl.parameters();
        let has_rest = params.has_rest_parameter();
        let param_list: Vec<_> = params.as_ref().to_vec();
        let fixed_count =
            if has_rest { param_list.len().saturating_sub(1) } else { param_list.len() };
        let min_required =
            param_list[..fixed_count].iter().take_while(|p| p.init().is_none()).count();

        let (mut final_args, mut arg_types) =
            self.lower_call_arguments(call_args, has_rest, min_required, fixed_count)?;
        for i in 0..fixed_count {
            if let Some(opt) = self.optional_scalar_meta.get(&final_args[i]).copied() {
                if let Some(init_expr) = param_list[i].init() {
                    let resolved = self.lower_select(
                        opt.is_undef,
                        |s| s.lower_expr(init_expr),
                        |_| Ok(opt.scalar_val),
                    )?;
                    final_args[i] = resolved;
                    arg_types[i] = self.func.value_type(resolved);
                }
            }
        }
        let arg_nullish_tags: Vec<u8> = final_args
            .iter()
            .map(|&v| match self.func.node(v).map(|n| n.op) {
                Some(OpCode::ConstUndefined) => 1,
                Some(OpCode::ConstNull) => 2,
                _ => 0,
            })
            .collect();
        self.lower_direct_fn_decl_with_prepared_args(
            callee_sym,
            fn_decl,
            &param_list,
            final_args,
            arg_types,
            &arg_nullish_tags,
        )
    }

    pub(super) fn lower_direct_fn_decl_with_prepared_args(
        &mut self,
        callee_sym: Sym,
        fn_decl: &FnDecl,
        param_list: &[boa_ast::function::FormalParameter],
        final_args: Vec<ValueId>,
        arg_types: Vec<IrType>,
        arg_nullish_tags: &[u8],
    ) -> Result<ValueId, LowerError> {
        let arg_metas: Vec<Option<HeapMeta>> = final_args
            .iter()
            .zip(arg_nullish_tags.iter())
            .map(|(&val, &ntag)| match ntag {
                1 => Some(HeapMeta::String(RopeString::from_slice("__cit_param_undefined__"))),
                2 => Some(HeapMeta::String(RopeString::from_slice("__cit_param_null__"))),
                _ => self.heap_meta_of(val),
            })
            .collect();

        let callee_id = {
            use std::hash::{Hash, Hasher};
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            callee_sym.hash(&mut hasher);
            arg_types.hash(&mut hasher);
            arg_nullish_tags.hash(&mut hasher);
            arg_metas.len().hash(&mut hasher);
            for meta in &arg_metas {
                meta.is_some().hash(&mut hasher);
                if let Some(m) = meta {
                    m.hash_into(&mut hasher);
                }
            }
            CalleeId(hasher.finish())
        };

        if let Some(res) = self.try_emit_cached_or_recursive_call(
            (callee_sym, callee_id),
            fn_decl,
            param_list,
            &arg_types,
            &final_args,
        )? {
            return Ok(res);
        }

        let (callee_func, ret_ty, callee_ret_meta, callee_heap_metas) = self
            .compile_or_reuse_callee_body(callee_id, fn_decl, param_list, &arg_types, &arg_metas)?;

        let (can_inline, is_recursive) =
            self.should_inline_callee(fn_decl, &callee_func, callee_id, callee_sym);
        if can_inline && !self.is_probe {
            *self.inlined_fns.entry(callee_sym).or_default() += 1;
            if !is_recursive {
                self.compiled_callees.remove(&callee_id);
                self.callee_ret_types.remove(&callee_id);
            } else {
                self.compiled_callees.insert(callee_id, callee_func.clone());
                self.callee_ret_types.insert(callee_id, ret_ty);
            }
            return self.try_inline_multi_block_callee(
                &callee_func,
                ret_ty,
                &final_args,
                callee_ret_meta,
                &callee_heap_metas,
            );
        }

        self.compiled_callees.insert(callee_id, callee_func);
        self.callee_ret_types.insert(callee_id, ret_ty);

        if callee_ret_meta.is_none() {
            if let Some(fast_res) = self.try_emit_recursive_guard_prefix_call(
                (callee_sym, callee_id, false),
                fn_decl,
                param_list,
                (&arg_types, &final_args, ret_ty),
            ) {
                return Ok(fast_res);
            }
        }

        let sig = CalleeSig { params: arg_types.into_boxed_slice(), ret: ret_ty };
        let callee_ref = CalleeRef::Direct { callee_id, sig };

        let block = self.current;
        let res = self
            .func
            .build_call_direct(block, callee_ref, &final_args)
            .map_err(|_| LowerError::Unsupported("CallDirect builder validation failed"))?;
        if let Some(meta) = callee_ret_meta {
            self.install_heap_meta(res, &meta);
        }
        Ok(res)
    }
}

mod guard_prefix;
mod inline;
