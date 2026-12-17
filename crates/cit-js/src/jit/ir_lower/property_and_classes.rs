//! Shape pre-registration, property/bracket/dot reads, polymorphic inline cache (PIC) stub
//! collection, prototype-chain lookup, and ES6 `class` lowering (`boajit::jit::ir_lower::property_and_classes`).

use super::*;

impl Lowerer {
    fn pre_register_shapes_in_expr(
        expr: &Expression,
        interner: &std::cell::RefCell<boa_interner::Interner>,
        root_items: &[StatementListItem],
    ) {
        match expr {
            Expression::ObjectLiteral(obj_lit) => {
                let mut keys = Vec::new();
                for prop in obj_lit.properties() {
                    if let boa_ast::expression::literal::PropertyDefinition::Property(
                        name,
                        val_expr,
                    ) = prop
                    {
                        if let boa_ast::property::PropertyName::Literal(sym) = name {
                            if let Some(s) = interner.borrow().resolve(sym.sym()) {
                                keys.push(s.to_string());
                            }
                        }
                        Self::pre_register_shapes_in_expr(val_expr, interner, root_items);
                    }
                }
                let sh_id = crate::value::shape::register_object(&keys);
                let mut slot_idx = 0usize;
                for prop in obj_lit.properties() {
                    if let boa_ast::expression::literal::PropertyDefinition::Property(
                        boa_ast::property::PropertyName::Literal(_),
                        val_expr,
                    ) = prop
                    {
                        let ty_opt = match val_expr {
                            Expression::Literal(lit) => match lit.kind() {
                                boa_ast::expression::literal::LiteralKind::Int(_) => {
                                    Some(IrType::I32)
                                }
                                boa_ast::expression::literal::LiteralKind::Num(_) => {
                                    Some(IrType::F64)
                                }
                                boa_ast::expression::literal::LiteralKind::Bool(_) => {
                                    Some(IrType::Bool)
                                }
                                boa_ast::expression::literal::LiteralKind::Null
                                | boa_ast::expression::literal::LiteralKind::String(_) => {
                                    Some(IrType::Val)
                                }
                                _ => None,
                            },
                            Expression::ObjectLiteral(_)
                            | Expression::ArrayLiteral(_)
                            | Expression::New(_) => Some(IrType::Val),
                            Expression::Identifier(ident) => {
                                let t = Self::infer_ident_type_in_ast(root_items, ident.sym());
                                (t != IrType::Val).then_some(t)
                            }
                            _ => None,
                        };
                        if let Some(mut ty) = ty_opt {
                            if let Some(key) = keys.get(slot_idx) {
                                if ty == IrType::I32
                                    && root_items
                                        .iter()
                                        .any(|it| Self::ast_multiplies_prop(it, key, interner))
                                {
                                    ty = IrType::F64;
                                }
                            }
                            crate::value::shape::record_slot_type(sh_id, slot_idx as u32, ty);
                        }
                        slot_idx += 1;
                    }
                }
            }
            Expression::ArrayLiteral(arr_lit) => {
                for expr in arr_lit.as_ref().iter().flatten() {
                    Self::pre_register_shapes_in_expr(expr, interner, root_items);
                }
            }
            Expression::Binary(bin) => {
                Self::pre_register_shapes_in_expr(bin.lhs(), interner, root_items);
                Self::pre_register_shapes_in_expr(bin.rhs(), interner, root_items);
            }
            Expression::Unary(un) => {
                Self::pre_register_shapes_in_expr(un.target(), interner, root_items);
            }
            Expression::Call(call) => {
                Self::pre_register_shapes_in_expr(call.function(), interner, root_items);
                for arg in call.args() {
                    Self::pre_register_shapes_in_expr(arg, interner, root_items);
                }
            }
            Expression::Assign(assign) => {
                Self::pre_register_shapes_in_expr(assign.rhs(), interner, root_items);
            }
            Expression::Parenthesized(p) => {
                Self::pre_register_shapes_in_expr(p.expression(), interner, root_items);
            }
            _ => {}
        }
    }

    fn pre_register_shapes_in_stmt(
        stmt: &Statement,
        interner: &std::cell::RefCell<boa_interner::Interner>,
        root_items: &[StatementListItem],
    ) {
        match stmt {
            Statement::Expression(expr) => {
                Self::pre_register_shapes_in_expr(expr, interner, root_items)
            }
            Statement::Var(var_decl) => {
                for v in var_decl.0.as_ref() {
                    if let Some(init) = v.init() {
                        Self::pre_register_shapes_in_expr(init, interner, root_items);
                    }
                }
            }
            Statement::Block(block) => {
                for item in block.statement_list().statements() {
                    Self::pre_register_shapes_in_item(item, interner, root_items);
                }
            }
            Statement::ForLoop(for_loop) => {
                if let Some(ForLoopInitializer::Var(var_decl)) = for_loop.init() {
                    for v in var_decl.0.as_ref() {
                        if let Some(init) = v.init() {
                            Self::pre_register_shapes_in_expr(init, interner, root_items);
                        }
                    }
                }
                if let Some(cond) = for_loop.condition() {
                    Self::pre_register_shapes_in_expr(cond, interner, root_items);
                }
                Self::pre_register_shapes_in_stmt(for_loop.body(), interner, root_items);
                if let Some(final_expr) = for_loop.final_expr() {
                    Self::pre_register_shapes_in_expr(final_expr, interner, root_items);
                }
            }
            Statement::WhileLoop(while_loop) => {
                Self::pre_register_shapes_in_expr(while_loop.condition(), interner, root_items);
                Self::pre_register_shapes_in_stmt(while_loop.body(), interner, root_items);
            }
            Statement::If(if_stmt) => {
                Self::pre_register_shapes_in_expr(if_stmt.cond(), interner, root_items);
                Self::pre_register_shapes_in_stmt(if_stmt.body(), interner, root_items);
                if let Some(else_b) = if_stmt.else_node() {
                    Self::pre_register_shapes_in_stmt(else_b, interner, root_items);
                }
            }
            Statement::Return(ret) => {
                if let Some(target) = ret.target() {
                    Self::pre_register_shapes_in_expr(target, interner, root_items);
                }
            }
            _ => {}
        }
    }

    pub(super) fn pre_register_shapes_in_item(
        item: &StatementListItem,
        interner: &std::cell::RefCell<boa_interner::Interner>,
        root_items: &[StatementListItem],
    ) {
        match item {
            StatementListItem::Statement(s) => {
                Self::pre_register_shapes_in_stmt(s, interner, root_items)
            }
            StatementListItem::Declaration(decl) => match &**decl {
                Declaration::FunctionDeclaration(f) => {
                    for stmt in f.body().statements() {
                        Self::pre_register_shapes_in_item(stmt, interner, root_items);
                    }
                }
                Declaration::Lexical(lex) => {
                    for v in lex.variable_list().as_ref() {
                        if let Some(init) = v.init() {
                            Self::pre_register_shapes_in_expr(init, interner, root_items);
                        }
                    }
                }
                _ => {}
            },
        }
    }

    /// Checks if a property access targets a known class static scalar constant, folding
    /// it directly into an immediate IR constant value.
    fn try_lower_static_field_access(
        &mut self,
        simple: &boa_ast::expression::access::SimplePropertyAccess,
    ) -> Option<ValueId> {
        let (Expression::Identifier(target_id), PropertyAccessField::Const(field_sym)) =
            (simple.target(), simple.field())
        else {
            return None;
        };
        let &(ty, raw_val) = self.class_static_fields.get(&(target_id.sym(), field_sym.sym()))?;
        match ty {
            IrType::I32 => Some(self.func.push_const_i32(self.current, raw_val as i32)),
            IrType::F64 => {
                Some(self.func.push_const_f64(self.current, f64::from_bits(raw_val as u64)))
            }
            IrType::Bool => Some(self.push_const_bool(raw_val != 0)),
            other => {
                if crate::is_debug_deopt_enabled() {
                    eprintln!("[lower_property_access] unhandled static field type: {other:?}");
                }
                None
            }
        }
    }

    /// Lowers property access `obj[field]` or `obj.field`.
    pub(super) fn lower_property_access(
        &mut self,
        access: &PropertyAccess,
    ) -> Result<ValueId, LowerError> {
        match access {
            PropertyAccess::Simple(simple) => {
                if let Some(const_val) = self.try_lower_static_field_access(simple) {
                    return Ok(const_val);
                }
                if let Some(builtin_const) = self.try_lower_builtin_const_prop(simple) {
                    return Ok(builtin_const);
                }
                let base = self.lower_expr(simple.target())?;
                match simple.field() {
                    PropertyAccessField::Expr(index_expr) => {
                        self.lower_bracket_access(base, index_expr)
                    }
                    PropertyAccessField::Const(sym) => self.lower_dot_access(base, sym),
                }
            }
            PropertyAccess::Private(_) => Err(LowerError::Unsupported("private property access")),
            PropertyAccess::Super(_) => Err(LowerError::Unsupported("super property access")),
        }
    }

    /// Lowers bracket property access `arr[index_expr]`.
    pub(super) fn lower_bracket_access(
        &mut self,
        base: ValueId,
        index_expr: &Expression,
    ) -> Result<ValueId, LowerError> {
        if let Some(meta) = self.typed_array_meta.get(&base).copied() {
            let idx_val = self.lower_expr(index_expr)?;
            let idx = self.lower_array_index_i32(idx_val)?;
            let len = self
                .func
                .push_const_i32(self.current, i32::try_from(meta.len).expect("len fits i32"));
            return Ok(self.func.build_checked_load_raw(
                self.current,
                base,
                idx,
                len,
                meta.elem_ty,
                meta.kind,
            ));
        }
        if let Some(&kind) = self.dynamic_typed_array_meta.get(&base) {
            let idx_val = self.lower_expr(index_expr)?;
            let idx = self.lower_array_index_i32(idx_val)?;
            let len = self.func.push_unary(self.current, PushableOp::ArrayLen, base, IrType::I32);
            return Ok(self.func.build_checked_load_raw(
                self.current,
                base,
                idx,
                len,
                kind.ir_elem_ty(),
                kind,
            ));
        }
        if let Some(meta) = self.dynamic_array_meta.get(&base).copied() {
            let idx_val = self.lower_expr(index_expr)?;
            let idx = self.lower_array_index_i32(idx_val)?;
            let len = self.func.push_unary(self.current, PushableOp::ArrayLen, base, IrType::I32);
            let load_val = self.func.build_checked_load(self.current, base, idx, len, meta.elem_ty);
            if meta.maybe_holey {
                self.holey_loads.insert(load_val);
            } else if let Some(tok) =
                self.func.mint_slot_type_proven(load_val, meta.elem_ty, meta.maybe_holey, false)
            {
                self.func.mark_type_proven(load_val, tok);
            }
            return Ok(load_val);
        }

        let (len, elem_ty) = if let Some(meta) = self.array_meta.get(&base).copied() {
            let len = self
                .func
                .push_const_i32(self.current, i32::try_from(meta.len).expect("len fits i32"));
            (len, meta.elem_ty)
        } else if let Some(HeapMeta::Array(am)) = self.heap_meta_of(base) {
            let len = self
                .func
                .push_const_i32(self.current, i32::try_from(am.len).expect("len fits i32"));
            (len, am.elem_ty)
        } else if self.func.value_type(base) == IrType::Val
            || matches!(self.func.value_type(base), IrType::Ptr(_))
        {
            let len = self.func.push_unary(self.current, PushableOp::ArrayLen, base, IrType::I32);
            let elem_ty = if let Some(HeapMeta::Array(am)) = self.heap_meta_of(base) {
                am.elem_ty
            } else {
                IrType::Val
            };
            (len, elem_ty)
        } else {
            return Err(LowerError::Unsupported(
                "bracket access base is not a statically-known native array",
            ));
        };

        let idx_val = self.lower_expr(index_expr)?;
        let idx = self.lower_array_index_i32(idx_val)?;
        let load_val = self.func.build_checked_load(self.current, base, idx, len, elem_ty);
        Ok(load_val)
    }

    /// Validates and narrows an array/TypedArray bracket index to an exact `i32`.
    ///
    /// - `IrType::I32`: zero-overhead pass-through.
    /// - `IrType::F64`: unwraps `I32ToF64` losslessly; fails closed on out-of-range/fractional
    ///   constants; guards dynamic floats with a branchless-convertible `I32ToF64(F64ToInt32(f)) == f`
    ///   select yielding `-1` on mismatch so the existing unsigned bounds check bails to Boa.
    /// - `Bool`/`Val`/`Ptr`: fails closed (JS accesses `"true"`/`""` property keys, not indices).
    pub(super) fn lower_array_index_i32(
        &mut self,
        idx_val: ValueId,
    ) -> Result<ValueId, LowerError> {
        if self.optional_scalar_meta.contains_key(&idx_val) {
            return Err(LowerError::Unsupported("optional-chained scalar union array index"));
        }
        match self.func.value_type(idx_val) {
            IrType::I32 => Ok(idx_val),
            IrType::F64 => {
                if let Some(node) = self.func.node(idx_val) {
                    if node.op == OpCode::I32ToF64 && node.operands().len() == 1 {
                        return Ok(node.operands()[0]);
                    }
                    if let crate::jit::ir::Operands::ConstF64(f) = node.operands {
                        if !f.is_finite() || f.fract() != 0.0 || f < 0.0 || f > f64::from(i32::MAX)
                        {
                            return Err(LowerError::Unsupported(
                                "non-integer or out-of-range float array index",
                            ));
                        }
                        return Ok(self.func.push_const_i32(self.current, f as i32));
                    }
                }
                let idx_i32 = self.func.push_unary(
                    self.current,
                    PushableOp::F64ToInt32,
                    idx_val,
                    IrType::I32,
                );
                let roundtrip =
                    self.func.push_unary(self.current, PushableOp::I32ToF64, idx_i32, IrType::F64);
                let is_exact_int = self.func.push_binary(
                    self.current,
                    PushableOp::CmpEqF64,
                    roundtrip,
                    idx_val,
                    IrType::Bool,
                );
                self.lower_select(
                    is_exact_int,
                    |_| Ok(idx_i32),
                    |s| Ok(s.func.push_const_i32(s.current, -1)),
                )
            }
            IrType::Bool | IrType::Val | IrType::Ptr(_) => {
                Err(LowerError::Unsupported("non-numeric array index"))
            }
        }
    }

    /// Lowers dot property access `obj.field`.
    pub(super) fn lower_dot_access(
        &mut self,
        base: ValueId,
        sym: &boa_ast::expression::Identifier,
    ) -> Result<ValueId, LowerError> {
        let field_name = self
            .interner
            .borrow()
            .resolve(sym.sym())
            .ok_or(LowerError::Unsupported("unresolvable property name symbol"))?
            .to_string();

        if field_name == js_prop::LENGTH
            && (self.array_meta.contains_key(&base)
                || self.typed_array_meta.contains_key(&base)
                || self.func.value_type(base) == IrType::Val
                || matches!(self.func.value_type(base), IrType::Ptr(_)))
        {
            return self.lower_dot_length(base);
        }

        self.lower_dot_named_field(base, &field_name)
    }

    /// Lowers `.length` property read on arrays, typed arrays, strings, or generic array pointers.
    fn lower_dot_length(&mut self, base: ValueId) -> Result<ValueId, LowerError> {
        if let Some(rope) = self.string_meta.get(&base) {
            let utf16_len = i32::try_from(rope.utf16_len())
                .map_err(|_| LowerError::Unsupported("string UTF-16 length exceeds i32"))?;
            return Ok(self.func.push_const_i32(self.current, utf16_len));
        }
        if self.dynamic_string_meta.contains(&base) {
            return Err(LowerError::Unsupported("dynamic string .length requires interpreter"));
        }
        if let Some(meta) = self.array_meta.get(&base).copied() {
            return Ok(self
                .func
                .push_const_i32(self.current, i32::try_from(meta.len).expect("len fits i32")));
        }
        if let Some(meta) = self.typed_array_meta.get(&base).copied() {
            return Ok(self
                .func
                .push_const_i32(self.current, i32::try_from(meta.len).expect("len fits i32")));
        }
        Ok(self.func.push_unary(self.current, PushableOp::ArrayLen, base, IrType::I32))
    }

    /// Lowers named field read `obj.field` using shape ICs, polymorphic stubs, and prototype chains.
    pub(super) fn lower_dot_named_field(
        &mut self,
        base: ValueId,
        field_name: &str,
    ) -> Result<ValueId, LowerError> {
        let meta = if let Some(m) = self.object_meta.get(&base) {
            m.clone()
        } else if self.func.value_type(base) == IrType::Val
            || matches!(self.func.value_type(base), IrType::Ptr(_))
        {
            Self::speculate_meta_from_shape_registry(field_name)
        } else {
            return Err(LowerError::Unsupported(
                "dot access base is not a statically-known native object",
            ));
        };

        let is_known_object = self.object_meta.contains_key(&base);
        let mut all_metas = vec![meta.clone()];
        all_metas.extend(meta.possible_shapes.clone());
        if !is_known_object {
            let global_matches = crate::value::shape::find_shapes_with_key(field_name);
            for &(sh_id, sl_idx) in &global_matches {
                if !all_metas.iter().any(|m| m.shape_id == sh_id) {
                    let mut st = Vec::new();
                    if sl_idx > 0 {
                        st.resize(sl_idx as usize, IrType::Val);
                    }
                    let ty = crate::value::shape::slot_type(sh_id, sl_idx).unwrap_or(IrType::Val);
                    st.push(ty);
                    all_metas.push(ObjectMeta {
                        shape_id: sh_id,
                        elem_ty: ty,
                        slot_types: st,
                        proto: None,
                        possible_shapes: Vec::new(),
                    });
                }
            }
        }

        let mut unique_metas: Vec<ObjectMeta> = Vec::new();
        for m in all_metas {
            if !unique_metas.iter().any(|u| u.shape_id == m.shape_id) {
                unique_metas.push(m);
            }
        }

        let mut stubs = Self::collect_pic_stubs(&unique_metas, field_name, meta.proto.is_none());
        if !stubs.is_empty() {
            let uniform_ty = stubs.iter().all(|s| s.elem_ty == stubs[0].elem_ty);
            if !uniform_ty {
                for s in &mut stubs {
                    s.elem_ty = IrType::Val;
                }
            }
            let primary_stub = &stubs[0];
            let field_meta = if stubs.len() > 1 {
                let pic = PicDescriptor::try_new(stubs.clone()).ok_or(LowerError::Unsupported(
                    "polymorphic object field load exceeds MAX_PIC_STUBS",
                ))?;
                FieldMeta::from_pic(pic)
            } else {
                FieldMeta::mono(primary_stub.shape_id, SlotIndex(primary_stub.slot_offset as u32))
            };
            let field_val = self.func.build_guarded_field_load::<()>(
                self.current,
                base,
                primary_stub.elem_ty,
                field_meta,
            );
            return Ok(field_val);
        }

        self.lower_prototype_chain_lookup(base, meta, field_name)
    }

    /// Speculatively constructs an [`ObjectMeta`] candidate from global shape registry matches.
    fn speculate_meta_from_shape_registry(field_name: &str) -> ObjectMeta {
        let matches = crate::value::shape::find_shapes_with_key(field_name);
        let (shape_id, slot_idx) = if let Some(&(sh_id, sl_idx)) = matches.first() {
            (sh_id, sl_idx)
        } else {
            let sh_id =
                crate::value::shape::register(std::slice::from_ref(&field_name.to_string()));
            (sh_id, 0)
        };
        let mut slot_types = Vec::new();
        if slot_idx > 0 {
            slot_types.resize(slot_idx as usize, IrType::Val);
        }
        let resolved_ty = crate::value::shape::slot_type(shape_id, slot_idx).unwrap_or(IrType::Val);
        slot_types.push(resolved_ty);
        let mut possible_shapes = Vec::new();
        for &(sh_id, sl_idx) in matches.iter().skip(1) {
            let mut st = Vec::new();
            if sl_idx > 0 {
                st.resize(sl_idx as usize, IrType::Val);
            }
            let ty = crate::value::shape::slot_type(sh_id, sl_idx).unwrap_or(IrType::Val);
            st.push(ty);
            possible_shapes.push(ObjectMeta {
                shape_id: sh_id,
                elem_ty: ty,
                slot_types: st,
                proto: None,
                possible_shapes: Vec::new(),
            });
        }
        ObjectMeta { shape_id, elem_ty: IrType::Val, slot_types, proto: None, possible_shapes }
    }

    /// Gathers polymorphic inline cache (PIC) stubs across candidate shapes for `field_name`.
    fn collect_pic_stubs(
        unique_metas: &[ObjectMeta],
        field_name: &str,
        has_no_proto: bool,
    ) -> Vec<PicStub> {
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
        if has_no_proto {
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
        }
        stubs
    }

    /// Performs prototype chain traversal and getter inlining for `obj.field`.
    fn lower_prototype_chain_lookup(
        &mut self,
        base: ValueId,
        initial_meta: ObjectMeta,
        field_name: &str,
    ) -> Result<ValueId, LowerError> {
        let mut curr_base = base;
        let mut curr_meta = initial_meta;

        loop {
            if let Some(slot_index) =
                crate::value::shape::slot_index(curr_meta.shape_id, field_name)
            {
                let ty = curr_meta
                    .slot_types
                    .get(slot_index as usize)
                    .copied()
                    .unwrap_or(curr_meta.elem_ty);
                let field_meta =
                    FieldMeta::mono(ShapeId(curr_meta.shape_id), SlotIndex(slot_index));
                let field_val = self.func.build_guarded_field_load::<()>(
                    self.current,
                    curr_base,
                    ty,
                    field_meta,
                );
                return Ok(field_val);
            }
            if let Some(acc_desc) = crate::value::shape::accessor(curr_meta.shape_id, field_name) {
                if !curr_meta.possible_shapes.is_empty() {
                    return Err(LowerError::Unsupported(
                        "polymorphic accessor getter requires shape guard / interpreter",
                    ));
                }
                if let Some(ref getter_key) = acc_desc.getter {
                    let fn_decl = self.accessor_fn_decls.get(getter_key).cloned().ok_or(
                        LowerError::Unsupported(
                            "getter function declaration not found for accessor property",
                        ),
                    )?;
                    return self.inline_accessor_getter(&fn_decl, base);
                }
            }
            let proto_val = match curr_meta.proto {
                Some(pv) => pv,
                None => {
                    let matches = crate::value::shape::find_shapes_with_key(field_name);
                    let (shape_id, slot_idx) = if let Some(&(sh_id, sl_idx)) = matches.first() {
                        (sh_id, sl_idx)
                    } else {
                        let sh_id = crate::value::shape::register(std::slice::from_ref(
                            &field_name.to_string(),
                        ));
                        (sh_id, 0)
                    };
                    let field_meta = FieldMeta::mono(ShapeId(shape_id), SlotIndex(slot_idx));
                    return Ok(self.func.build_guarded_field_load::<()>(
                        self.current,
                        curr_base,
                        IrType::Val,
                        field_meta,
                    ));
                }
            };
            let proto_slot = crate::value::shape::slot_index(curr_meta.shape_id, js_prop::PROTO)
                .ok_or(LowerError::Unsupported("prototype slot index not found"))?;
            let next_meta = self
                .object_meta
                .get(&proto_val)
                .cloned()
                .ok_or(LowerError::Unsupported("prototype object meta not tracked"))?;
            let proto_field_meta =
                FieldMeta::mono(ShapeId(curr_meta.shape_id), SlotIndex(proto_slot));
            let next_base = self.func.build_guarded_field_load::<()>(
                self.current,
                curr_base,
                IrType::Ptr(crate::jit::ir::Provenance(proto_val)),
                proto_field_meta,
            );
            curr_base = next_base;
            curr_meta = next_meta;
        }
    }

    /// Allocates an object with key-value properties and optional prototype link.
    pub(super) fn alloc_object_with_props(
        &mut self,
        props: &[(&str, ValueId)],
    ) -> Result<ValueId, LowerError> {
        let count = i32::try_from(props.len())
            .map_err(|_| LowerError::Unsupported("too many properties on object"))?;
        let key_names: Vec<String> = props.iter().map(|(k, _)| k.to_string()).collect();
        let values: Vec<ValueId> = props.iter().map(|(_, v)| *v).collect();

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

        let slot_types: Vec<IrType> = values.iter().map(|&v| self.func.value_type(v)).collect();
        let shape_id = crate::value::shape::register_object(&key_names);

        let count_val = self.func.push_const_i32(self.current, count);
        let obj = self.func.push_alloc(self.current, count_val, ShapeId(shape_id));
        for (i, &value) in values.iter().enumerate() {
            let slot = i32::try_from(i).expect("i < count");
            let idx = self.func.push_const_i32(self.current, slot);
            let len = self.func.push_const_i32(self.current, count);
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

    pub(super) fn lower_class(
        &mut self,
        class: &boa_ast::function::ClassDeclaration,
    ) -> Result<ValueId, LowerError> {
        let class_sym = class.name().sym();
        let allow_static_folding =
            self.scopes.is_empty() && self.const_safety.can_fold_static_class(class_sym);
        self.lower_class_parts(
            class.elements(),
            class.super_ref(),
            class.constructor(),
            allow_static_folding.then_some(class_sym),
        )
    }

    pub(super) fn lower_class_expr(
        &mut self,
        class: &boa_ast::function::ClassExpression,
    ) -> Result<ValueId, LowerError> {
        self.lower_class_parts(class.elements(), class.super_ref(), class.constructor(), None)
    }

    /// Lowers a class declaration/expression (`class Sub extends Super { ... }`).
    fn lower_class_parts(
        &mut self,
        elements: &[boa_ast::function::ClassElement],
        super_ref: Option<&Expression>,
        constructor: Option<&boa_ast::function::FunctionExpression>,
        class_sym: Option<Sym>,
    ) -> Result<ValueId, LowerError> {
        let super_val = if let Some(super_expr) = super_ref {
            Some(self.lower_expr(super_expr)?)
        } else {
            None
        };

        let base_proto = if let Some(super_v) = super_val {
            if let Some(meta) = self.object_meta.get(&super_v).cloned() {
                if let Some(slot_idx) =
                    crate::value::shape::slot_index(meta.shape_id, js_prop::PROTOTYPE)
                {
                    let field_meta = FieldMeta::mono(ShapeId(meta.shape_id), SlotIndex(slot_idx));
                    Some(self.func.build_guarded_field_load::<()>(
                        self.current,
                        super_v,
                        IrType::Val,
                        field_meta,
                    ))
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let zero = self.func.push_const_i32(self.current, 0);

        let mut proto_props: Vec<(String, ValueId)> = Vec::new();
        proto_props.push((js_prop::CONSTRUCTOR.to_string(), zero));
        if let Some(bp) = base_proto {
            proto_props.push((js_prop::PROTO.to_string(), bp));
        }

        let mut ctor_props: Vec<(String, ValueId)> = Vec::new();
        if let Some(sv) = super_val {
            ctor_props.push((js_prop::PROTO.to_string(), sv));
        }

        let has_trivial_elements =
            self.collect_class_elements(elements, class_sym, zero, &mut ctor_props)?;

        let proto_props_ref: Vec<(&str, ValueId)> =
            proto_props.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        let proto_obj = self.alloc_object_with_props(&proto_props_ref)?;

        ctor_props.push((js_prop::PROTOTYPE.to_string(), proto_obj));
        let ctor_props_ref: Vec<(&str, ValueId)> =
            ctor_props.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        let ctor_obj = self.alloc_object_with_props(&ctor_props_ref)?;

        let slot0 = self.func.push_const_i32(self.current, 0);
        let len = self
            .func
            .push_const_i32(self.current, i32::try_from(proto_props.len()).expect("len fits i32"));
        let tok = self.func.mint_inbounds(proto_obj, slot0, len);
        let st = self.func.build_store(self.current, proto_obj, slot0, ctor_obj, tok);
        self.func.mark_shape_proven_iv(st);

        let ctor_is_trivial = constructor
            .is_none_or(|c| c.parameters().as_ref().is_empty() && c.body().statements().is_empty());
        if super_ref.is_none() && ctor_is_trivial && has_trivial_elements {
            self.trivial_class_ctors.insert(ctor_obj);
        }

        Ok(ctor_obj)
    }

    /// Extracts the interned symbol from a property name if it is a literal identifier.
    /// Logs unsupported non-literal variants (e.g., computed properties) when debug deopt is enabled.
    fn extract_literal_sym_from_property_name(
        name: &boa_ast::property::PropertyName,
    ) -> Option<Sym> {
        match name {
            boa_ast::property::PropertyName::Literal(sym) => Some(sym.sym()),
            other => {
                if crate::is_debug_deopt_enabled() {
                    eprintln!("[class_lower] unsupported non-literal property name: {other:?}");
                }
                None
            }
        }
    }

    /// Extracts the interned symbol from a class element name if it is a literal property name.
    /// Logs unsupported variants (e.g. private identifiers) when debug deopt is enabled.
    fn extract_literal_sym_from_element_name(
        name: &boa_ast::function::ClassElementName,
    ) -> Option<Sym> {
        match name {
            boa_ast::function::ClassElementName::PropertyName(prop) => {
                Self::extract_literal_sym_from_property_name(prop)
            }
            other => {
                if crate::is_debug_deopt_enabled() {
                    eprintln!("[class_lower] unsupported non-property element name: {other:?}");
                }
                None
            }
        }
    }

    /// Resolves an interned symbol to a heap-allocated String for property dictionary registration.
    fn resolve_sym_to_string(&self, sym: Sym) -> Option<String> {
        let resolved = self.interner.borrow().resolve(sym).map(|s| s.to_string());
        if resolved.is_none() && crate::is_debug_deopt_enabled() {
            eprintln!("[class_lower] failed to resolve symbol {sym:?} in interner");
        }
        resolved
    }

    /// Extracts an ordinary static method definition as a callable `FnDecl::Expression`.
    /// Returns `None` if the method is not an ordinary static method or uses an unsupported name.
    fn extract_static_method(
        def: &boa_ast::function::ClassMethodDefinition,
    ) -> Option<(Sym, FnDecl)> {
        if !def.is_static() || def.kind() != boa_ast::property::MethodDefinitionKind::Ordinary {
            return None;
        }
        let method_sym = Self::extract_literal_sym_from_element_name(def.name())?;
        const DUMMY_POSITION: boa_ast::Position = boa_ast::Position::new(1, 1);
        let dummy_span = boa_ast::Span::new(DUMMY_POSITION, DUMMY_POSITION);
        let func_expr = boa_ast::function::FunctionExpression::new(
            None,
            def.parameters().clone(),
            def.body().clone(),
            None,
            false,
            dummy_span,
        );
        Some((method_sym, FnDecl::Expression(func_expr)))
    }

    /// Extracts a compile-time static field constant if the initializer is a literal integer, float, or bool.
    /// Returns `None` and logs if the initializer is dynamic or unsupported.
    fn extract_static_field_constant(
        def: &boa_ast::function::ClassFieldDefinition,
    ) -> Option<(Sym, IrType, i64)> {
        let field_sym = Self::extract_literal_sym_from_property_name(def.name())?;
        let init_expr = def.initializer()?;
        match init_expr {
            Expression::Literal(lit) => {
                match lit.kind() {
                    boa_ast::expression::literal::LiteralKind::Int(v) => {
                        Some((field_sym, IrType::I32, *v as i64))
                    }
                    boa_ast::expression::literal::LiteralKind::Num(v) => {
                        Some((field_sym, IrType::F64, v.to_bits() as i64))
                    }
                    boa_ast::expression::literal::LiteralKind::Bool(b) => {
                        Some((field_sym, IrType::Bool, *b as i64))
                    }
                    other => {
                        if crate::is_debug_deopt_enabled() {
                            eprintln!("[class_lower] static field literal kind not scalar const: {other:?}");
                        }
                        None
                    }
                }
            }
            other => {
                if crate::is_debug_deopt_enabled() {
                    eprintln!("[class_lower] static field initializer is not a literal: {other:?}");
                }
                None
            }
        }
    }

    /// Lowers a static method definition on a class, returning `true` iff the method is static.
    /// Non-static instance methods are never lowered as dummy prototype numbers and disqualify
    /// trivial native `new` instantiation.
    fn lower_class_method_element(
        &mut self,
        def: &boa_ast::function::ClassMethodDefinition,
        class_sym: Option<Sym>,
        zero: ValueId,
        ctor_props: &mut Vec<(String, ValueId)>,
    ) -> Result<bool, LowerError> {
        let Some(sym) = Self::extract_literal_sym_from_element_name(def.name()) else {
            return Err(LowerError::Unsupported("computed or private class method name"));
        };
        let Some(pname) = self.resolve_sym_to_string(sym) else {
            return Err(LowerError::Unsupported("unresolvable class method name"));
        };

        if def.is_static() {
            if def.kind() != boa_ast::property::MethodDefinitionKind::Ordinary {
                return Err(LowerError::Unsupported("non-ordinary static class method"));
            }
            if let Some(csym) = class_sym {
                if let Some((method_sym, fn_decl)) = Self::extract_static_method(def) {
                    self.class_static_methods.insert((csym, method_sym), fn_decl);
                }
            }
            ctor_props.push((pname, zero));
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Validates an instance field definition without evaluating its initializer at class
    /// definition time or leaking it onto `Class.prototype`. Always marks the class non-trivial
    /// so `new Class(...)` fails closed to Boa.
    fn validate_class_instance_field_element(
        def: &boa_ast::function::ClassFieldDefinition,
    ) -> Result<(), LowerError> {
        if Self::extract_literal_sym_from_property_name(def.name()).is_none() {
            return Err(LowerError::Unsupported("computed class instance field name"));
        }
        Ok(())
    }

    /// Lowers a static field definition on a class.
    fn lower_class_static_field_element(
        &mut self,
        def: &boa_ast::function::ClassFieldDefinition,
        class_sym: Option<Sym>,
        zero: ValueId,
        ctor_props: &mut Vec<(String, ValueId)>,
    ) -> Result<(), LowerError> {
        let Some(sym) = Self::extract_literal_sym_from_property_name(def.name()) else {
            return Err(LowerError::Unsupported("computed class static field name"));
        };
        let Some(pname) = self.resolve_sym_to_string(sym) else {
            return Err(LowerError::Unsupported("unresolvable class static field name"));
        };

        if let Some(csym) = class_sym {
            if let Some((field_sym, ty, raw_val)) = Self::extract_static_field_constant(def) {
                self.class_static_fields.insert((csym, field_sym), (ty, raw_val));
            }
        }

        let val = if let Some(expr) = def.initializer() { self.lower_expr(expr)? } else { zero };
        ctor_props.push((pname, val));
        Ok(())
    }

    /// Lowers a static block element (`static { ... }`) in a class body.
    fn lower_class_static_block_element(
        &mut self,
        block: &boa_ast::function::StaticBlockBody,
    ) -> Result<(), LowerError> {
        for item in block.statements().statements() {
            self.lower_item(item)?;
        }
        Ok(())
    }

    /// Collects static methods/fields and executes static blocks for class elements.
    /// Returns `true` iff no instance fields or instance methods are present.
    fn collect_class_elements(
        &mut self,
        elements: &[boa_ast::function::ClassElement],
        class_sym: Option<Sym>,
        zero: ValueId,
        ctor_props: &mut Vec<(String, ValueId)>,
    ) -> Result<bool, LowerError> {
        let mut trivial_instances = true;
        for elem in elements {
            match elem {
                boa_ast::function::ClassElement::MethodDefinition(def) => {
                    if !self.lower_class_method_element(def, class_sym, zero, ctor_props)? {
                        trivial_instances = false;
                    }
                }
                boa_ast::function::ClassElement::FieldDefinition(def) => {
                    Self::validate_class_instance_field_element(def)?;
                    trivial_instances = false;
                }
                boa_ast::function::ClassElement::StaticFieldDefinition(def) => {
                    self.lower_class_static_field_element(def, class_sym, zero, ctor_props)?;
                }
                boa_ast::function::ClassElement::StaticBlock(block) => {
                    self.lower_class_static_block_element(block)?;
                }
                _ => {
                    return Err(LowerError::Unsupported("private or unsupported class element"));
                }
            }
        }
        Ok(trivial_instances)
    }
}
