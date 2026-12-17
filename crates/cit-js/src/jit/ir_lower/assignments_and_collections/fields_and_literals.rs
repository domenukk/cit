//! Object field assignments (IC/PIC/prototype) and array/object literal construction.

use super::*;

impl Lowerer {
    fn try_lower_pic_field_assign(
        &mut self,
        base: ValueId,
        field_name: &str,
        unique_metas: &[ObjectMeta],
        assign: &boa_ast::expression::operator::Assign,
    ) -> Result<Option<ValueId>, LowerError> {
        if assign.op() != AssignOp::Assign {
            return Ok(None);
        }
        let mut stubs = Vec::new();
        for m in unique_metas {
            if stubs.len() >= crate::jit::ic_guards::MAX_PIC_STUBS {
                break;
            }
            if let Some(slot_idx) = crate::value::shape::slot_index(m.shape_id, field_name) {
                let ty = m.slot_types.get(slot_idx as usize).copied().unwrap_or(m.elem_ty);
                stubs.push(PicStub::new(ShapeId(m.shape_id), slot_idx as usize, ty));
            }
        }
        let registered = crate::value::shape::find_shapes_with_key(field_name);
        for (sid, slot_idx) in registered {
            if stubs.len() >= crate::jit::ic_guards::MAX_PIC_STUBS {
                break;
            }
            if !stubs.iter().any(|s| s.shape_id.as_u32() == sid) {
                let ty = crate::value::shape::slot_type(sid, slot_idx).unwrap_or(IrType::Val);
                stubs.push(PicStub::new(ShapeId(sid), slot_idx as usize, ty));
            }
        }
        if stubs.is_empty() {
            return Ok(None);
        }
        if !stubs.iter().all(|s| s.elem_ty == stubs[0].elem_ty) {
            return Err(LowerError::Unsupported(
                "polymorphic object field store has mismatched slot types",
            ));
        }
        let primary_stub = &stubs[0];
        let field_meta = if stubs.len() > 1 {
            let pic = PicDescriptor::try_new(stubs.clone()).ok_or(LowerError::Unsupported(
                "polymorphic object field store exceeds MAX_PIC_STUBS",
            ))?;
            FieldMeta::from_pic(pic)
        } else {
            FieldMeta::mono(primary_stub.shape_id, SlotIndex(primary_stub.slot_offset as u32))
        };
        let rhs_val = self.lower_expr(assign.rhs())?;
        let rhs_ty = self.func.value_type(rhs_val);
        if primary_stub.elem_ty == IrType::I32 && rhs_ty == IrType::F64 {
            for s in &stubs {
                crate::value::shape::record_slot_type(
                    s.shape_id.as_u32(),
                    s.slot_offset as u32,
                    IrType::F64,
                );
            }
            return Err(LowerError::Unsupported("object field slot promoted from i32 to f64"));
        }
        let store_val = if primary_stub.elem_ty == IrType::F64 {
            self.coerce_to_f64(rhs_val)?
        } else {
            rhs_val
        };
        let store_ty = self.func.value_type(store_val);
        let types_compatible = store_ty == primary_stub.elem_ty
            || (matches!(store_ty, IrType::Val | IrType::Ptr(_))
                && matches!(primary_stub.elem_ty, IrType::Val | IrType::Ptr(_)));
        if !types_compatible {
            return Err(LowerError::Unsupported("object field store type mismatch"));
        }
        self.func.build_guarded_field_store::<()>(self.current, base, store_val, field_meta);
        Ok(Some(store_val))
    }

    fn lower_untracked_proto_field_assign(
        &mut self,
        base: ValueId,
        field_name: &str,
        assign: &boa_ast::expression::operator::Assign,
    ) -> Result<ValueId, LowerError> {
        let matches = crate::value::shape::find_shapes_with_key(field_name);
        let (shape_id, slot_idx) = if let Some(&(sh_id, sl_idx)) = matches.first() {
            (sh_id, sl_idx)
        } else {
            let sh_id =
                crate::value::shape::register(std::slice::from_ref(&field_name.to_string()));
            (sh_id, 0)
        };
        let field_meta = FieldMeta::mono(ShapeId(shape_id), SlotIndex(slot_idx));
        let store_val = match assign.op() {
            AssignOp::Assign => self.lower_expr(assign.rhs())?,
            op => {
                let arith = Self::compound_arithmetic_op(op)?;
                // ECMAScript §13.15.2: read old LHS value BEFORE evaluating RHS.
                let old_val = self.func.build_guarded_field_load::<()>(
                    self.current,
                    base,
                    IrType::Val,
                    field_meta.clone(),
                );
                let rhs_val = self.lower_expr(assign.rhs())?;
                let both_i32 = self.func.value_type(old_val) == IrType::I32
                    && self.func.value_type(rhs_val) == IrType::I32;
                self.lower_arithmetic(arith, old_val, rhs_val, both_i32)?
            }
        };
        self.func.build_guarded_field_store::<()>(self.current, base, store_val, field_meta);
        Ok(store_val)
    }

    fn lower_logical_own_field_assign(
        &mut self,
        base: ValueId,
        old_val: ValueId,
        slot_ty: IrType,
        field_meta: FieldMeta,
        assign: &boa_ast::expression::operator::Assign,
    ) -> Result<ValueId, LowerError> {
        let store_rhs_in_arm = |s: &mut Self, fm: FieldMeta| -> Result<ValueId, LowerError> {
            let rhs_v = s.lower_expr(assign.rhs())?;
            let sv = if slot_ty == IrType::F64 { s.coerce_to_f64(rhs_v)? } else { rhs_v };
            if s.func.value_type(sv) != slot_ty {
                return Err(LowerError::Unsupported("logical field store type mismatch"));
            }
            s.func.build_guarded_field_store::<()>(s.current, base, sv, fm);
            Ok(sv)
        };
        match assign.op() {
            AssignOp::BoolAnd => {
                let cond = self.lower_to_boolean(old_val)?;
                self.lower_select(cond, |s| store_rhs_in_arm(s, field_meta), |_| Ok(old_val))
            }
            AssignOp::BoolOr => {
                let cond = self.lower_to_boolean(old_val)?;
                self.lower_select(cond, |_| Ok(old_val), |s| store_rhs_in_arm(s, field_meta))
            }
            AssignOp::Coalesce => match slot_ty {
                IrType::I32 | IrType::F64 | IrType::Bool => Ok(old_val),
                IrType::Val => {
                    let is_nullish = self.func.push_unary(
                        self.current,
                        PushableOp::IsNullOrUndefined,
                        old_val,
                        IrType::Bool,
                    );
                    self.lower_select(
                        is_nullish,
                        |s| store_rhs_in_arm(s, field_meta),
                        |_| Ok(old_val),
                    )
                }
                IrType::Ptr(_) => Err(LowerError::Unsupported("raw pointer in field ??=")),
            },
            _ => unreachable!(),
        }
    }

    fn lower_own_shape_field_assign(
        &mut self,
        base: ValueId,
        curr_meta: &ObjectMeta,
        slot_index: u32,
        assign: &boa_ast::expression::operator::Assign,
    ) -> Result<ValueId, LowerError> {
        let field_meta = FieldMeta::mono(ShapeId(curr_meta.shape_id), SlotIndex(slot_index));
        let slot_ty =
            curr_meta.slot_types.get(slot_index as usize).copied().unwrap_or(curr_meta.elem_ty);
        if matches!(assign.op(), AssignOp::BoolAnd | AssignOp::BoolOr | AssignOp::Coalesce) {
            let old_val = self.func.build_guarded_field_load::<()>(
                self.current,
                base,
                slot_ty,
                field_meta.clone(),
            );
            return self.lower_logical_own_field_assign(base, old_val, slot_ty, field_meta, assign);
        }
        let store_val = match assign.op() {
            AssignOp::Assign => {
                let rhs_val = self.lower_expr(assign.rhs())?;
                if slot_ty == IrType::F64 {
                    self.coerce_to_f64(rhs_val)?
                } else if slot_ty == IrType::I32 && self.func.value_type(rhs_val) == IrType::F64 {
                    crate::value::shape::record_slot_type(
                        curr_meta.shape_id,
                        slot_index,
                        IrType::F64,
                    );
                    return Err(LowerError::Unsupported(
                        "object field slot promoted from i32 to f64",
                    ));
                } else {
                    rhs_val
                }
            }
            op => {
                let arith = Self::compound_arithmetic_op(op)?;
                // ECMAScript §13.15.2: read old LHS value BEFORE evaluating RHS.
                let old_val = self.func.build_guarded_field_load::<()>(
                    self.current,
                    base,
                    slot_ty,
                    field_meta.clone(),
                );
                let rhs_val = self.lower_expr(assign.rhs())?;
                let both_i32 = self.func.value_type(old_val) == IrType::I32
                    && self.func.value_type(rhs_val) == IrType::I32;
                let res = self.lower_arithmetic(arith, old_val, rhs_val, both_i32)?;
                if slot_ty == IrType::F64 {
                    self.coerce_to_f64(res)?
                } else if slot_ty == IrType::I32 && self.func.value_type(res) == IrType::F64 {
                    crate::value::shape::record_slot_type(
                        curr_meta.shape_id,
                        slot_index,
                        IrType::F64,
                    );
                    return Err(LowerError::Unsupported(
                        "object field slot promoted from i32 to f64",
                    ));
                } else if self.func.value_type(res) == slot_ty {
                    res
                } else {
                    return Err(LowerError::Unsupported("res type mismatches slot"));
                }
            }
        };
        let store_ty = self.func.value_type(store_val);
        let types_compatible = store_ty == slot_ty
            || (matches!(store_ty, IrType::Val | IrType::Ptr(_))
                && matches!(slot_ty, IrType::Val | IrType::Ptr(_)));
        if !types_compatible {
            return Err(LowerError::Unsupported("object field store type mismatch"));
        }
        self.func.build_guarded_field_store::<()>(self.current, base, store_val, field_meta);
        Ok(store_val)
    }

    fn lower_proto_chain_field_assign(
        &mut self,
        base: ValueId,
        field_name: &str,
        base_shape_id: u32,
        mut curr_meta: ObjectMeta,
        assign: &boa_ast::expression::operator::Assign,
    ) -> Result<ValueId, LowerError> {
        loop {
            if let Some(slot_index) =
                crate::value::shape::slot_index(curr_meta.shape_id, field_name)
            {
                if curr_meta.shape_id == base_shape_id {
                    return self.lower_own_shape_field_assign(base, &curr_meta, slot_index, assign);
                }
            }
            if let Some(acc_desc) = crate::value::shape::accessor(curr_meta.shape_id, field_name) {
                if assign.op() != AssignOp::Assign {
                    return Err(LowerError::Unsupported(
                        "compound assignment on accessor property requires interpreter",
                    ));
                }
                if !curr_meta.possible_shapes.is_empty() {
                    return Err(LowerError::Unsupported(
                        "polymorphic accessor setter requires shape guard / interpreter",
                    ));
                }
                let setter_key = acc_desc
                    .setter
                    .ok_or(LowerError::Unsupported("accessor property has no setter"))?;
                let fn_decl = self.accessor_fn_decls.get(&setter_key).cloned().ok_or(
                    LowerError::Unsupported(
                        "setter function declaration not found for accessor property",
                    ),
                )?;
                let rhs_val = self.lower_expr(assign.rhs())?;
                self.inline_accessor_setter(&fn_decl, base, rhs_val)?;
                return Ok(rhs_val);
            }
            let Some(proto_val) = curr_meta.proto else {
                return self.lower_untracked_proto_field_assign(base, field_name, assign);
            };
            curr_meta = self
                .object_meta
                .get(&proto_val)
                .cloned()
                .ok_or(LowerError::Unsupported("prototype object meta not tracked"))?;
        }
    }

    fn lower_dot_field_assign(
        &mut self,
        simple: &boa_ast::expression::access::SimplePropertyAccess,
        sym: &boa_ast::expression::Identifier,
        assign: &boa_ast::expression::operator::Assign,
    ) -> Result<ValueId, LowerError> {
        let field_name = self
            .interner
            .borrow()
            .resolve(sym.sym())
            .ok_or(LowerError::Unsupported("unresolvable property name symbol"))?
            .to_string();
        let base = self.lower_expr(simple.target())?;
        if self.array_meta.contains_key(&base) || self.typed_array_meta.contains_key(&base) {
            return Err(LowerError::Unsupported("dot access assignment on array or typed array"));
        }
        if field_name == js_prop::LENGTH && !self.object_meta.contains_key(&base) {
            return Err(LowerError::Unsupported("length property mutation on non-object target"));
        }
        let meta = if let Some(m) = self.object_meta.get(&base) {
            m.clone()
        } else if self.func.value_type(base) == IrType::Val
            || matches!(self.func.value_type(base), IrType::Ptr(_))
        {
            let matches = crate::value::shape::find_shapes_with_key(&field_name);
            let (shape_id, slot_idx) = if let Some(&(sh_id, sl_idx)) = matches.first() {
                (sh_id, sl_idx)
            } else {
                let sh_id = crate::value::shape::register(std::slice::from_ref(&field_name));
                (sh_id, 0)
            };
            let mut slot_types = Vec::new();
            if slot_idx > 0 {
                slot_types.resize(slot_idx as usize, IrType::Val);
            }
            let resolved_ty =
                crate::value::shape::slot_type(shape_id, slot_idx).unwrap_or(IrType::Val);
            slot_types.push(resolved_ty);
            ObjectMeta {
                shape_id,
                elem_ty: resolved_ty,
                slot_types,
                proto: None,
                possible_shapes: Vec::new(),
            }
        } else {
            return Err(LowerError::Unsupported(
                "dot access assign base is not a statically-known native object",
            ));
        };
        let base_shape_id = meta.shape_id;

        let mut all_metas = vec![meta.clone()];
        all_metas.extend(meta.possible_shapes.clone());
        let mut unique_metas: Vec<ObjectMeta> = Vec::new();
        for m in all_metas {
            if !unique_metas.iter().any(|u| u.shape_id == m.shape_id) {
                unique_metas.push(m);
            }
        }

        if let Some(store_val) =
            self.try_lower_pic_field_assign(base, &field_name, &unique_metas, assign)?
        {
            return Ok(store_val);
        }

        self.lower_proto_chain_field_assign(base, &field_name, base_shape_id, meta, assign)
    }

    pub(in crate::jit::ir_lower) fn lower_assign(
        &mut self,
        assign: &boa_ast::expression::operator::Assign,
    ) -> Result<ValueId, LowerError> {
        match assign.lhs() {
            AssignTarget::Identifier(ident) => self.lower_identifier_assign(ident.sym(), assign),
            AssignTarget::Access(access) => {
                let PropertyAccess::Simple(simple) = access else {
                    return Err(LowerError::Unsupported(
                        "private/super property assign not supported",
                    ));
                };
                match simple.field() {
                    PropertyAccessField::Expr(index_expr) => {
                        let base = self.lower_expr(simple.target())?;
                        self.lower_array_elem_assign(base, index_expr, assign)
                    }
                    PropertyAccessField::Const(sym) => {
                        self.lower_dot_field_assign(simple, sym, assign)
                    }
                }
            }
            _ => Err(LowerError::Unsupported("unsupported assignment target")),
        }
    }

    /// Maps a compound-assignment operator (`+= -= *= /= %=`) to its arithmetic
    /// counterpart for the `x op= rhs` ⇒ `x = x op rhs` desugaring in
    /// [`lower_assign`](Self::lower_assign). Every non-arithmetic compound form
    /// (`**=`, and the bitwise/logical `&= |= ^= <<= >>= >>>= &&= ||= ??=`) has no
    /// native lowering and fails closed — the same operators the standalone forms
    /// reject in [`lower_binary`](Self::lower_binary). `AssignOp::Assign` never
    /// reaches here (it is handled directly in `lower_assign`).
    pub(super) fn compound_arithmetic_op(op: AssignOp) -> Result<ArithmeticOp, LowerError> {
        match op {
            AssignOp::Add => Ok(ArithmeticOp::Add),
            AssignOp::Sub => Ok(ArithmeticOp::Sub),
            AssignOp::Mul => Ok(ArithmeticOp::Mul),
            AssignOp::Div => Ok(ArithmeticOp::Div),
            AssignOp::Mod => Ok(ArithmeticOp::Mod),
            _ => {
                Err(LowerError::Unsupported("compound assignment operator has no native lowering"))
            }
        }
    }

    /// Whether `value` may be bound to a `let`/`const`/`var` name in the native
    /// lane: a numeric scalar (i32/f64), which round-trips through the completion
    /// marshaler, or a natively-allocated array/object (tracked in `array_meta`/
    /// `object_meta`), so a later `arr[i]`/`obj.field` read resolves to it. Such a
    /// binding carried across a CFG edge rides a phi typed from it, with its heap
    /// meta propagated to the phi param (see [`edge_args`](Self::edge_args)). A
    /// bool (would launder through an i32 phi) or a non-tracked `Val` (no element
    /// metadata) fails closed.
    pub(in crate::jit::ir_lower) fn is_native_binding_value(&self, value: ValueId) -> bool {
        matches!(self.func.value_type(value), IrType::I32 | IrType::F64 | IrType::Val)
            || self.array_meta.contains_key(&value)
            || self.object_meta.contains_key(&value)
            || self.string_meta.contains_key(&value)
            || self.typed_array_meta.contains_key(&value)
    }

    /// S3b — lowers an array literal `[e0, e1, ...]` to a native heap allocation
    /// plus a bounds-checked element store per slot, returning the array's `Val`
    /// SSA value and registering its length + element type in `array_meta` so a
    /// later `arr[i]` read can resolve against it.
    ///
    /// Fails closed (clean deopt) for every shape the monomorphic-scalar backend
    /// cannot own: a spread (`[...a]`), a sparse hole (`[1, , 3]`), a non-scalar
    /// element (a nested array/object `Val`, which cannot fit a scalar slot), a
    /// heterogeneous element mix (e.g. a bool beside a number), or a literal larger
    /// than the inline cap. A mixed i32/f64 literal widens every element to f64 so
    /// all slots carry one tag (matching the read's element speculation).
    fn lower_array_literal_elements(
        &mut self,
        elements: &[Option<Expression>],
    ) -> Result<Vec<ValueId>, LowerError> {
        let mut values = Vec::with_capacity(elements.len());
        for element in elements {
            let Some(expr) = element else {
                return Err(LowerError::Unsupported("sparse array hole"));
            };
            if let Expression::Spread(spread) = expr {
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
                        values.push(elem_val);
                    }
                } else {
                    return Err(LowerError::Unsupported(
                        "array spread element target is not a statically-known array",
                    ));
                }
            } else {
                values.push(self.lower_expr(expr)?);
            }
        }
        Ok(values)
    }

    pub(in crate::jit::ir_lower) fn lower_array_literal(
        &mut self,
        lit: &ArrayLiteral,
    ) -> Result<ValueId, LowerError> {
        if lit.has_trailing_comma_spread() {
            return Err(LowerError::Unsupported("array literal with trailing spread"));
        }
        let elements = lit.as_ref();
        // Lower every element first, expanding spread elements if present, then size from expanded len.
        let mut values = self.lower_array_literal_elements(elements)?;
        let count =
            i32::try_from(values.len()).ok().filter(|n| *n <= MAX_ARRAY_LITERAL_ELEMS).ok_or(
                LowerError::Unsupported("array literal exceeds the native inline element cap"),
            )?;

        // Only narrow constant f64 values that fit losslessly in signed i32 (never 2^31..2^32 or -0.0).
        let all_int_compatible = !values.is_empty()
            && values.iter().all(|v| match self.func.const_value(*v) {
                Some(crate::jit::ir::ConstValue::I32(_)) => true,
                Some(crate::jit::ir::ConstValue::F64(f)) => {
                    f.fract() == 0.0
                        && (f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(&f)
                        && !(f == 0.0 && f.is_sign_negative())
                }
                None => self.func.value_type(*v) == IrType::I32,
            })
            && !self.has_num_literal;

        if all_int_compatible {
            for v in &mut values {
                if let Some(crate::jit::ir::ConstValue::F64(f)) = self.func.const_value(*v) {
                    *v = self.func.get_or_create_const_i32(f as i32);
                }
            }
        }

        let types: Vec<IrType> = values.iter().map(|v| self.func.value_type(*v)).collect();
        let mut elem_ty = common_elem_type(&types).ok_or(LowerError::Unsupported(
            "array literal elements are not a homogeneous scalar type",
        ))?;
        if elem_ty == IrType::I32
            && !values.is_empty()
            && values.iter().all(|v| {
                matches!(
                    self.func.const_value(*v),
                    Some(crate::jit::ir::ConstValue::I32(0) | crate::jit::ir::ConstValue::F64(0.0))
                )
            })
            && self.has_num_literal
        {
            elem_ty = IrType::F64;
        }
        // A mixed numeric literal (`[1, 2.5]`) or promoted float array widens every i32 slot to f64 so all
        // slots share the one f64 tag the read path speculates.
        if elem_ty == IrType::F64 {
            for value in &mut values {
                *value = self.coerce_to_f64(*value)?;
            }
        }

        let count_val = self.func.push_const_i32(self.current, count);
        let arr = self.func.push_alloc(
            self.current,
            count_val,
            crate::jit::ir::ShapeId(crate::value::ARRAY_SHAPE_ID),
        );
        // Populate each slot through the SAME bounds-checked store the backend
        // fast-path lowers: mint an InBounds token at the live epoch and consume it
        // immediately (each store bumps the epoch, so the next slot re-mints).
        for (i, value) in values.into_iter().enumerate() {
            let slot = i32::try_from(i).expect("i < count, which fits i32");
            let idx = self.func.push_const_i32(self.current, slot);
            let len = self.func.push_const_i32(self.current, count);
            let tok = self.func.mint_inbounds(arr, idx, len);
            self.func.build_store(self.current, arr, idx, value, tok);
        }

        let len = u32::try_from(count).expect("count is non-negative");
        self.array_meta.insert(arr, ArrayMeta { len, elem_ty });
        Ok(arr)
    }

    fn lower_object_spread_prop(
        &mut self,
        expr: &Expression,
        key_names: &mut Vec<String>,
        values: &mut Vec<ValueId>,
    ) -> Result<(), LowerError> {
        let spread_val = self.lower_expr(expr)?;
        let Some(meta) = self.object_meta.get(&spread_val).cloned() else {
            return Err(LowerError::Unsupported(
                "object spread property target is not a statically-known object",
            ));
        };
        if let Some(keys) = crate::value::shape::key_names(meta.shape_id) {
            for (slot_idx, k) in keys.into_iter().enumerate() {
                let ty = meta.slot_types.get(slot_idx).copied().unwrap_or(meta.elem_ty);
                let field_meta =
                    FieldMeta::mono(ShapeId(meta.shape_id), SlotIndex(slot_idx as u32));
                let val = self.func.build_guarded_field_load::<()>(
                    self.current,
                    spread_val,
                    ty,
                    field_meta,
                );
                key_names.push(k);
                values.push(val);
            }
        }
        Ok(())
    }

    fn lower_object_literal_prop(
        &mut self,
        prop: &PropertyDefinition,
        key_names: &mut Vec<String>,
        values: &mut Vec<ValueId>,
        accessors_map: &mut HashMap<String, crate::value::shape::AccessorDescriptor>,
    ) -> Result<(), LowerError> {
        match prop {
            PropertyDefinition::Property(name, expr) => {
                let key_str = match name {
                    PropertyName::Literal(sym) => self
                        .interner
                        .borrow()
                        .resolve(sym.sym())
                        .ok_or(LowerError::Unsupported("unresolvable property name symbol"))?
                        .to_string(),
                    PropertyName::Computed(_) => {
                        return Err(LowerError::Unsupported(
                            "computed property name in object literal",
                        ));
                    }
                };
                let val = self.lower_expr(expr)?;
                key_names.push(key_str);
                values.push(val);
            }
            PropertyDefinition::MethodDefinition(m) => {
                let prop_name = self.property_name_to_string(m.name())?;
                let f = boa_ast::function::FunctionExpression::new(
                    None,
                    m.parameters().clone(),
                    m.body().clone(),
                    None,
                    false,
                    boa_ast::Span::new(boa_ast::Position::new(1, 1), boa_ast::Position::new(1, 1)),
                );
                use std::hash::{Hash, Hasher};
                let mut hasher = std::collections::hash_map::DefaultHasher::new();
                format!("{m:?}").hash(&mut hasher);
                let fn_hash = hasher.finish();
                match m.kind() {
                    boa_ast::property::MethodDefinitionKind::Get => {
                        let fn_key = format!("get_{prop_name}_{fn_hash:016x}");
                        self.accessor_fn_decls.insert(fn_key.clone(), FnDecl::Expression(f));
                        accessors_map.entry(prop_name).or_default().getter = Some(fn_key);
                    }
                    boa_ast::property::MethodDefinitionKind::Set => {
                        let fn_key = format!("set_{prop_name}_{fn_hash:016x}");
                        self.accessor_fn_decls.insert(fn_key.clone(), FnDecl::Expression(f));
                        accessors_map.entry(prop_name).or_default().setter = Some(fn_key);
                    }
                    _ => {
                        return Err(LowerError::Unsupported(
                            "non-accessor method definition in object literal",
                        ));
                    }
                }
            }
            PropertyDefinition::SpreadObject(expr) => {
                self.lower_object_spread_prop(expr, key_names, values)?;
            }
            PropertyDefinition::IdentifierReference(ident) => {
                let key_str = self
                    .interner
                    .borrow()
                    .resolve(ident.sym())
                    .ok_or(LowerError::Unsupported("unresolvable property name symbol"))?
                    .to_string();
                let val = self.lower_expr(&boa_ast::expression::Expression::Identifier(*ident))?;
                key_names.push(key_str);
                values.push(val);
            }
            _ => {
                return Err(LowerError::Unsupported(
                    "object literal with non-plain-property definition (method, shorthand)",
                ));
            }
        }
        Ok(())
    }

    /// M4.3 — lowers an object literal `{a: 1, b: 2}` to a native heap allocation
    /// plus a bounds-checked store per property slot, returning the object's `Val`
    /// SSA value and registering its shape in `object_meta` so a later `obj.field`
    /// dot read can resolve against it.
    ///
    /// Fails closed (clean deopt) for every shape the monomorphic-scalar backend
    /// cannot own: methods, getters/setters, spread, computed property names,
    /// non-scalar values, a heterogeneous value mix, or an object larger than the
    /// inline cap. A mixed i32/f64 object widens every slot to f64.
    pub(in crate::jit::ir_lower) fn lower_object_literal(
        &mut self,
        lit: &ObjectLiteral,
    ) -> Result<ValueId, LowerError> {
        let props = lit.properties();
        if props.len() > MAX_OBJECT_LITERAL_PROPS as usize {
            return Err(LowerError::Unsupported(
                "object literal exceeds the native inline property cap",
            ));
        }

        // Lower every property: only plain `key: value` definitions with literal
        // (non-computed) string names are supported. Methods, getters/setters,
        // spreads, identifier references, and computed names fail closed.
        let mut key_names: Vec<String> = Vec::with_capacity(props.len());
        let mut values: Vec<ValueId> = Vec::with_capacity(props.len());
        let mut accessors_map: HashMap<String, crate::value::shape::AccessorDescriptor> =
            HashMap::new();

        for prop in props {
            self.lower_object_literal_prop(prop, &mut key_names, &mut values, &mut accessors_map)?;
        }
        if key_names.len() > MAX_OBJECT_LITERAL_PROPS as usize {
            return Err(LowerError::Unsupported(
                "expanded object literal exceeds the native inline property cap",
            ));
        }

        // Determine the common element type, widening to f64 if mixed i32/f64.
        // If an own property is `__proto__`, track it as the object's prototype link.
        let mut proto_val: Option<ValueId> = None;
        for (k, &v) in key_names.iter().zip(&values) {
            if k == js_prop::PROTO {
                proto_val = Some(v);
            }
        }
        let scalar_types: Vec<IrType> = key_names
            .iter()
            .zip(&values)
            .filter(|(k, _)| k.as_str() != js_prop::PROTO)
            .map(|(_, &v)| self.func.value_type(v))
            .collect();
        let elem_ty = if scalar_types.is_empty() {
            IrType::I32
        } else {
            common_elem_type(&scalar_types).unwrap_or(IrType::Val)
        };
        // Register the shape with the global registry.
        let accessors_vec: Vec<(String, crate::value::shape::AccessorDescriptor)> =
            accessors_map.into_iter().collect();
        let shape_id = if accessors_vec.is_empty() {
            crate::value::shape::register_object(&key_names)
        } else {
            crate::value::shape::register_object_with_accessors(&key_names, &accessors_vec)
        };
        if elem_ty == IrType::F64 {
            for (k, value) in key_names.iter().zip(&mut values) {
                if k != js_prop::PROTO && self.func.value_type(*value) == IrType::I32 {
                    *value = self.coerce_to_f64(*value)?;
                }
            }
        }
        for (i, value) in values.iter_mut().enumerate() {
            if let Some(IrType::F64) = crate::value::shape::slot_type(shape_id, i as u32) {
                if self.func.value_type(*value) == IrType::I32 {
                    *value = self.coerce_to_f64(*value)?;
                }
            }
        }
        let slot_types: Vec<IrType> = values.iter().map(|&v| self.func.value_type(v)).collect();
        for (i, &ty) in slot_types.iter().enumerate() {
            crate::value::shape::record_slot_type(shape_id, i as u32, ty);
        }
        let updated_scalar_types: Vec<IrType> = key_names
            .iter()
            .zip(&slot_types)
            .filter(|(k, _)| k.as_str() != js_prop::PROTO)
            .map(|(_, &t)| t)
            .collect();
        let elem_ty = if updated_scalar_types.is_empty() {
            IrType::I32
        } else {
            common_elem_type(&updated_scalar_types).unwrap_or(IrType::Val)
        };

        // Allocate the object and populate each slot. The shape_id travels with the
        // Alloc (via the side-table) so the runtime helper builds an ObjKind::Object
        // and re-attaches the property names for the reverse marshal to boa.
        let data_count = i32::try_from(key_names.len()).expect("key_names.len() fits i32");
        let count_val = self.func.push_const_i32(self.current, data_count);
        let obj = self.func.push_alloc(self.current, count_val, ShapeId(shape_id));
        for (i, value) in values.into_iter().enumerate() {
            let slot = i32::try_from(i).expect("i < data_count, which fits i32");
            let idx = self.func.push_const_i32(self.current, slot);
            let len = self.func.push_const_i32(self.current, data_count);
            let tok = self.func.mint_inbounds(obj, idx, len);
            let st = self.func.build_store(self.current, obj, idx, value, tok);
            self.func.mark_shape_proven_iv(st);
        }

        self.object_meta.insert(
            obj,
            ObjectMeta {
                shape_id,
                elem_ty,
                slot_types,
                proto: proto_val,
                possible_shapes: Vec::new(),
            },
        );
        Ok(obj)
    }
}
