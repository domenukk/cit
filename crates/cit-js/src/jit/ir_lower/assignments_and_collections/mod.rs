//! Destructuring pattern bindings, variable/element/field assignments, and array/object
//! literal construction (`boajit::jit::ir_lower::assignments_and_collections`).

use super::*;

impl Lowerer {
    fn property_name_to_string(&self, name: &PropertyName) -> Result<String, LowerError> {
        match name {
            PropertyName::Literal(sym) => self
                .interner
                .borrow()
                .resolve(sym.sym())
                .ok_or(LowerError::Unsupported("unresolvable property name symbol"))
                .map(|s| s.to_string()),
            PropertyName::Computed(_) => {
                Err(LowerError::Unsupported("computed property name in pattern"))
            }
        }
    }

    fn lower_array_element_access(
        &mut self,
        base: ValueId,
        index: usize,
    ) -> Result<ValueId, LowerError> {
        let idx_i32 = i32::try_from(index)
            .map_err(|_| LowerError::Unsupported("array index out of bounds"))?;
        let idx_val = self.func.push_const_i32(self.current, idx_i32);
        if let Some(meta) = self.typed_array_meta.get(&base).copied() {
            if (index as u32) < meta.len {
                let len_val = self.func.push_const_i32(self.current, meta.len as i32);
                return Ok(self.func.build_checked_load_raw(
                    self.current,
                    base,
                    idx_val,
                    len_val,
                    meta.elem_ty,
                    meta.kind,
                ));
            }
            if self.func.node(base).is_some_and(|n| n.op == OpCode::Alloc) {
                return Ok(self.func.get_or_create_const_undefined());
            }
        }
        if let Some(meta) = self.array_meta.get(&base).copied() {
            if (index as u32) < meta.len {
                let len_val = self.func.push_const_i32(self.current, meta.len as i32);
                let load_val = self.func.build_checked_load(
                    self.current,
                    base,
                    idx_val,
                    len_val,
                    meta.elem_ty,
                );
                if let Some(tok) =
                    self.func.mint_slot_type_proven(load_val, meta.elem_ty, false, false)
                {
                    self.func.mark_type_proven(load_val, tok);
                }
                return Ok(load_val);
            }
            if self.func.node(base).is_some_and(|n| n.op == OpCode::Alloc) {
                return Ok(self.func.get_or_create_const_undefined());
            }
        }
        if let Some(&kind) = self.dynamic_typed_array_meta.get(&base) {
            let len_val =
                self.func.push_unary(self.current, PushableOp::ArrayLen, base, IrType::I32);
            return Ok(self.func.build_checked_load_raw(
                self.current,
                base,
                idx_val,
                len_val,
                kind.ir_elem_ty(),
                kind,
            ));
        }
        if let Some(meta) = self.dynamic_array_meta.get(&base).copied() {
            let len_val =
                self.func.push_unary(self.current, PushableOp::ArrayLen, base, IrType::I32);
            let load_val =
                self.func.build_checked_load(self.current, base, idx_val, len_val, meta.elem_ty);
            if meta.maybe_holey {
                self.holey_loads.insert(load_val);
            } else if let Some(tok) =
                self.func.mint_slot_type_proven(load_val, meta.elem_ty, meta.maybe_holey, false)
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

    fn lower_object_property_access(
        &mut self,
        base: ValueId,
        key_str: &str,
    ) -> Result<ValueId, LowerError> {
        if let Some(meta) = self.object_meta.get(&base).cloned() {
            if let Some(slot_index) = crate::value::shape::slot_index(meta.shape_id, key_str) {
                let ty = meta.slot_types.get(slot_index as usize).copied().unwrap_or(meta.elem_ty);
                let field_meta = FieldMeta::mono(ShapeId(meta.shape_id), SlotIndex(slot_index));
                let field_val =
                    self.func.build_guarded_field_load::<()>(self.current, base, ty, field_meta);
                return Ok(field_val);
            }
            if meta.proto.is_none()
                && meta.possible_shapes.is_empty()
                && crate::value::shape::accessor(meta.shape_id, key_str).is_none()
                && self.func.node(base).is_some_and(|n| n.op == OpCode::Alloc)
            {
                return Ok(self.func.get_or_create_const_undefined());
            }
        }
        if matches!(self.func.value_type(base), IrType::Val | IrType::Ptr(_)) {
            return self.lower_dot_named_field(base, key_str);
        }
        let rope = RopeString::from_string(key_str.to_string());
        let dummy_len = self.func.push_const_i32(self.current, rope.len() as i32);
        let key_val = self.func.push_unary(self.current, PushableOp::Alloc, dummy_len, IrType::Val);
        self.string_meta.insert(key_val, rope);
        Ok(self.func.push_binary(
            self.current,
            PushableOp::GetComputedProp,
            base,
            key_val,
            IrType::Val,
        ))
    }

    pub(in crate::jit::ir_lower) fn lower_default_initializer(
        &mut self,
        val: ValueId,
        init_expr: &boa_ast::Expression,
    ) -> Result<ValueId, LowerError> {
        if let Some(opt) = self.optional_scalar_meta.get(&val).copied() {
            return self.lower_select(
                opt.is_undef,
                |l| l.lower_expr(init_expr),
                |_| Ok(opt.scalar_val),
            );
        }
        if self.func.value_type(val) != IrType::Val {
            return Ok(val);
        }
        match self.func.node(val).map(|n| n.op) {
            Some(OpCode::ConstUndefined) => return self.lower_expr(init_expr),
            Some(OpCode::ConstNull | OpCode::Alloc) => return Ok(val),
            _ => {}
        }
        if self.object_meta.contains_key(&val)
            || self.array_meta.contains_key(&val)
            || self.dynamic_array_meta.contains_key(&val)
            || self.typed_array_meta.contains_key(&val)
            || self.dynamic_typed_array_meta.contains_key(&val)
            || self.string_meta.contains_key(&val)
            || self.function_meta.contains_key(&val)
        {
            return Ok(val);
        }
        let is_undef =
            self.func.push_unary(self.current, PushableOp::IsUndefined, val, IrType::Bool);
        self.lower_select(is_undef, |l| l.lower_expr(init_expr), |_| Ok(val))
    }

    pub(super) fn create_string_array_literal(
        &mut self,
        strings: &[String],
    ) -> Result<ValueId, LowerError> {
        let count = i32::try_from(strings.len())
            .map_err(|_| LowerError::Unsupported("too many strings in array"))?;
        let mut str_vals = Vec::with_capacity(strings.len());
        for s in strings {
            let rope = RopeString::from_string(s.clone());
            let dummy_len = self.func.push_const_i32(self.current, rope.len() as i32);
            let s_val =
                self.func.push_unary(self.current, PushableOp::Alloc, dummy_len, IrType::Val);
            self.string_meta.insert(s_val, rope);
            str_vals.push(s_val);
        }
        let count_val = self.func.push_const_i32(self.current, count);
        let arr = self.func.push_unary(self.current, PushableOp::Alloc, count_val, IrType::Val);
        for (i, val) in str_vals.into_iter().enumerate() {
            let idx = self.func.push_const_i32(self.current, i as i32);
            let len = self.func.push_const_i32(self.current, count);
            let tok = self.func.mint_inbounds(arr, idx, len);
            self.func.build_store(self.current, arr, idx, val, tok);
        }
        self.array_meta.insert(arr, ArrayMeta { len: strings.len() as u32, elem_ty: IrType::Val });
        Ok(arr)
    }

    fn bind_pattern_sym(&mut self, sym: Sym, val: ValueId, is_const: bool) {
        self.record_shadow(sym);
        self.env.insert(sym, val);
        self.sync_symbol_meta_from_val(sym, val);
        if is_const {
            self.immutable.insert(sym);
        } else {
            self.immutable.remove(&sym);
        }
    }

    fn lower_array_pattern_binding(
        &mut self,
        arr_pat: &boa_ast::pattern::ArrayPattern,
        rhs_val: ValueId,
        is_const: bool,
    ) -> Result<(), LowerError> {
        for (idx, elem) in arr_pat.bindings().iter().enumerate() {
            match elem {
                ArrayPatternElement::Elision => {}
                ArrayPatternElement::SingleName { ident, default_init } => {
                    let elem_val = self.lower_array_element_access(rhs_val, idx)?;
                    let final_val = if let Some(init_expr) = default_init {
                        self.lower_default_initializer(elem_val, init_expr)?
                    } else {
                        elem_val
                    };
                    self.bind_pattern_sym(ident.sym(), final_val, is_const);
                }
                ArrayPatternElement::Pattern { pattern: sub_pat, default_init } => {
                    let elem_val = self.lower_array_element_access(rhs_val, idx)?;
                    let final_val = if let Some(init_expr) = default_init {
                        self.lower_default_initializer(elem_val, init_expr)?
                    } else {
                        elem_val
                    };
                    self.lower_pattern_binding(sub_pat, final_val, is_const)?;
                }
                ArrayPatternElement::SingleNameRest { ident } => {
                    let start_val = self.func.push_const_i32(self.current, idx as i32);
                    let rest_arr = self.func.push_binary(
                        self.current,
                        PushableOp::SliceArray,
                        rhs_val,
                        start_val,
                        IrType::Val,
                    );
                    self.bind_pattern_sym(ident.sym(), rest_arr, is_const);
                }
                ArrayPatternElement::PatternRest { pattern: sub_pat } => {
                    let start_val = self.func.push_const_i32(self.current, idx as i32);
                    let rest_arr = self.func.push_binary(
                        self.current,
                        PushableOp::SliceArray,
                        rhs_val,
                        start_val,
                        IrType::Val,
                    );
                    self.lower_pattern_binding(sub_pat, rest_arr, is_const)?;
                }
                _ => {
                    return Err(LowerError::Unsupported(
                        "unsupported element variant in array destructuring pattern",
                    ));
                }
            }
        }
        Ok(())
    }

    fn lower_object_pattern_binding(
        &mut self,
        obj_pat: &boa_ast::pattern::ObjectPattern,
        rhs_val: ValueId,
        is_const: bool,
    ) -> Result<(), LowerError> {
        let mut excluded_keys: Vec<String> = Vec::new();
        for elem in obj_pat.bindings() {
            match elem {
                ObjectPatternElement::SingleName { name, ident, default_init } => {
                    let key_str = self.property_name_to_string(name)?;
                    excluded_keys.push(key_str.clone());
                    let prop_val = self.lower_object_property_access(rhs_val, &key_str)?;
                    let final_val = if let Some(init_expr) = default_init {
                        self.lower_default_initializer(prop_val, init_expr)?
                    } else {
                        prop_val
                    };
                    self.bind_pattern_sym(ident.sym(), final_val, is_const);
                }
                ObjectPatternElement::Pattern { name, pattern: sub_pat, default_init } => {
                    let key_str = self.property_name_to_string(name)?;
                    excluded_keys.push(key_str.clone());
                    let prop_val = self.lower_object_property_access(rhs_val, &key_str)?;
                    let final_val = if let Some(init_expr) = default_init {
                        self.lower_default_initializer(prop_val, init_expr)?
                    } else {
                        prop_val
                    };
                    self.lower_pattern_binding(sub_pat, final_val, is_const)?;
                }
                ObjectPatternElement::RestProperty { ident, .. } => {
                    let excl_arr = self.create_string_array_literal(&excluded_keys)?;
                    let rest_obj = self.func.push_binary(
                        self.current,
                        PushableOp::CopyObjectProps,
                        rhs_val,
                        excl_arr,
                        IrType::Val,
                    );
                    self.bind_pattern_sym(ident.sym(), rest_obj, is_const);
                }
                _ => {
                    return Err(LowerError::Unsupported(
                        "unsupported property variant in object destructuring pattern",
                    ));
                }
            }
        }
        Ok(())
    }

    pub(super) fn lower_pattern_binding(
        &mut self,
        pattern: &Pattern,
        rhs_val: ValueId,
        is_const: bool,
    ) -> Result<(), LowerError> {
        match pattern {
            Pattern::Array(arr_pat) => self.lower_array_pattern_binding(arr_pat, rhs_val, is_const),
            Pattern::Object(obj_pat) => {
                self.lower_object_pattern_binding(obj_pat, rhs_val, is_const)
            }
        }
    }

    fn lower_identifier_assign(
        &mut self,
        sym: Sym,
        assign: &boa_ast::expression::operator::Assign,
    ) -> Result<ValueId, LowerError> {
        if !self.env.contains_key(&sym) {
            return Err(LowerError::Unsupported("assignment to unbound identifier"));
        }
        if self.immutable.contains(&sym) {
            return Err(LowerError::Unsupported("assignment to const binding"));
        }
        if let Some(logical_res) = self.try_lower_logical_ident_assign(sym, assign)? {
            return Ok(logical_res);
        }
        let existing_ty = self.func.value_type(self.env[&sym]);
        let mut value = match assign.op() {
            AssignOp::Assign => self.lower_expr(assign.rhs())?,
            op => {
                if let Some(bw_op) = Self::compound_bitwise_op(op) {
                    let lhs = self.env[&sym];
                    let rhs = self.lower_expr(assign.rhs())?;
                    self.lower_bitwise(bw_op, lhs, rhs)?
                } else {
                    let arith = Self::compound_arithmetic_op(op)?;
                    let lhs = self.env[&sym];
                    let rhs = self.lower_expr(assign.rhs())?;
                    if self.string_meta.contains_key(&lhs)
                        || self.string_meta.contains_key(&rhs)
                        || self.func.value_type(lhs) == IrType::Val
                        || self.func.value_type(rhs) == IrType::Val
                    {
                        return Err(LowerError::Unsupported(
                            "non-numeric operand in compound arithmetic assignment",
                        ));
                    }
                    let both_i32 = self.func.value_type(lhs) == IrType::I32
                        && self.func.value_type(rhs) == IrType::I32;
                    self.lower_arithmetic(arith, lhs, rhs, both_i32)?
                }
            }
        };
        if existing_ty == IrType::F64 && self.func.value_type(value) == IrType::I32 {
            value = self.coerce_to_f64(value)?;
        }
        self.env.insert(sym, value);
        self.sync_symbol_meta_from_val(sym, value);
        Ok(value)
    }

    /// Coerces an arbitrary JS scalar value to the element store representation expected by
    /// `StoreRaw(kind)`, implementing exact ECMA-262 §7.1.11 `ToUint8Clamp` (ties-to-even) for
    /// `Uint8ClampedArray`.
    pub(super) fn coerce_typed_array_store_val(
        &mut self,
        kind: TypedArrayKind,
        val: ValueId,
    ) -> Result<ValueId, LowerError> {
        match kind {
            TypedArrayKind::Float64 | TypedArrayKind::Float32 => self.coerce_to_f64(val),
            TypedArrayKind::Uint8Clamped => self.lower_to_uint8_clamp_i32(val),
            TypedArrayKind::Int8
            | TypedArrayKind::Uint8
            | TypedArrayKind::Int16
            | TypedArrayKind::Uint16
            | TypedArrayKind::Int32
            | TypedArrayKind::Uint32 => self.lower_to_int32(val),
        }
    }

    fn lower_round_f64_ties_to_even_in_u8_range(
        &mut self,
        xf: ValueId,
    ) -> Result<ValueId, LowerError> {
        // `0.0 < xf < 255.0`: `F64ToInt32(xf)` is exact `floor(xf)` and
        // supported across all 4 native/Wasm backends.
        let f_i32 = self.func.push_unary(self.current, PushableOp::F64ToInt32, xf, IrType::I32);
        let f_f64 = self.func.push_unary(self.current, PushableOp::I32ToF64, f_i32, IrType::F64);
        let half_c = self.func.push_const_f64(self.current, 0.5);
        let half =
            self.func.push_binary(self.current, PushableOp::AddF64, f_f64, half_c, IrType::F64);
        let above =
            self.func.push_binary(self.current, PushableOp::CmpGtF64, xf, half, IrType::Bool);
        self.lower_select(
            above,
            |s3| {
                let one = s3.func.push_const_i32(s3.current, 1);
                Ok(s3.func.push_binary(s3.current, PushableOp::AddI32, f_i32, one, IrType::I32))
            },
            |s3| {
                let below =
                    s3.func.push_binary(s3.current, PushableOp::CmpLtF64, xf, half, IrType::Bool);
                s3.lower_select(
                    below,
                    |_| Ok(f_i32),
                    |s4| {
                        // Exact `.5` tie: round to nearest even (`f + (f & 1)`).
                        let one = s4.func.push_const_i32(s4.current, 1);
                        let odd = s4.func.push_binary(
                            s4.current,
                            PushableOp::BitAndI32,
                            f_i32,
                            one,
                            IrType::I32,
                        );
                        Ok(s4.func.push_binary(
                            s4.current,
                            PushableOp::AddI32,
                            f_i32,
                            odd,
                            IrType::I32,
                        ))
                    },
                )
            },
        )
    }

    fn lower_to_uint8_clamp_i32(&mut self, val: ValueId) -> Result<ValueId, LowerError> {
        match self.func.value_type(val) {
            IrType::I32 => {
                let zero = self.func.push_const_i32(self.current, 0);
                let is_neg = self.func.push_binary(
                    self.current,
                    PushableOp::CmpLtI32,
                    val,
                    zero,
                    IrType::Bool,
                );
                self.lower_select(
                    is_neg,
                    |s| Ok(s.func.push_const_i32(s.current, 0)),
                    |s| {
                        let max_b = s.func.push_const_i32(s.current, 255);
                        let too_hi = s.func.push_binary(
                            s.current,
                            PushableOp::CmpGtI32,
                            val,
                            max_b,
                            IrType::Bool,
                        );
                        s.lower_select(
                            too_hi,
                            |s2| Ok(s2.func.push_const_i32(s2.current, 255)),
                            |_| Ok(val),
                        )
                    },
                )
            }
            IrType::Bool => self.lower_select(
                val,
                |s| Ok(s.func.push_const_i32(s.current, 1)),
                |s| Ok(s.func.push_const_i32(s.current, 0)),
            ),
            _ => {
                let xf = self.coerce_to_f64(val)?;
                let zero_f = self.func.push_const_f64(self.current, 0.0);
                let gt_zero = self.func.push_binary(
                    self.current,
                    PushableOp::CmpGtF64,
                    xf,
                    zero_f,
                    IrType::Bool,
                );
                self.lower_select(
                    gt_zero,
                    |s| {
                        let max_f = s.func.push_const_f64(s.current, 255.0);
                        let ge_max = s.func.push_binary(
                            s.current,
                            PushableOp::CmpGeF64,
                            xf,
                            max_f,
                            IrType::Bool,
                        );
                        s.lower_select(
                            ge_max,
                            |s2| Ok(s2.func.push_const_i32(s2.current, 255)),
                            |s2| s2.lower_round_f64_ties_to_even_in_u8_range(xf),
                        )
                    },
                    |s| Ok(s.func.push_const_i32(s.current, 0)),
                )
            }
        }
    }

    fn lower_typed_array_elem_assign(
        &mut self,
        base: ValueId,
        meta: TypedArrayMeta,
        index_expr: &Expression,
        assign: &boa_ast::expression::operator::Assign,
    ) -> Result<ValueId, LowerError> {
        let idx_val = self.lower_expr(index_expr)?;
        let idx = self.lower_array_index_i32(idx_val)?;
        let len =
            self.func.push_const_i32(self.current, i32::try_from(meta.len).expect("len fits i32"));
        let raw_result = match assign.op() {
            AssignOp::Assign => self.lower_expr(assign.rhs())?,
            op => {
                let arith = Self::compound_arithmetic_op(op)?;
                // ECMAScript §13.15.2: read old LHS element BEFORE evaluating RHS.
                let old_val = self.func.build_checked_load_raw(
                    self.current,
                    base,
                    idx,
                    len,
                    meta.elem_ty,
                    meta.kind,
                );
                let rhs_val = self.lower_expr(assign.rhs())?;
                let both_i32 = self.func.value_type(old_val) == IrType::I32
                    && self.func.value_type(rhs_val) == IrType::I32;
                self.lower_arithmetic(arith, old_val, rhs_val, both_i32)?
            }
        };
        let store_val = self.coerce_typed_array_store_val(meta.kind, raw_result)?;
        self.func.build_checked_store_raw(self.current, base, idx, store_val, len, meta.kind);
        Ok(raw_result)
    }

    fn coerce_array_elem_store_val(
        &mut self,
        elem_ty: IrType,
        val: ValueId,
        check_string: bool,
    ) -> Result<ValueId, LowerError> {
        match elem_ty {
            IrType::I32 => self.narrow_to_i32_for_specialized_array(val),
            IrType::F64 => {
                if check_string && self.string_meta.contains_key(&val) {
                    return Err(LowerError::Unsupported(
                        "storing mismatched type into specialized array",
                    ));
                }
                match self.func.value_type(val) {
                    IrType::F64 => Ok(val),
                    IrType::I32 => self.coerce_to_f64(val),
                    _ => Err(LowerError::Unsupported(
                        "storing mismatched type into specialized array",
                    )),
                }
            }
            IrType::Bool => {
                if self.func.value_type(val) != IrType::Bool {
                    return Err(LowerError::Unsupported(
                        "storing mismatched type into specialized array",
                    ));
                }
                Ok(val)
            }
            _ => Ok(val),
        }
    }

    fn lower_array_elem_assign(
        &mut self,
        base: ValueId,
        index_expr: &Expression,
        assign: &boa_ast::expression::operator::Assign,
    ) -> Result<ValueId, LowerError> {
        if let Some(meta) = self.typed_array_meta.get(&base).copied() {
            return self.lower_typed_array_elem_assign(base, meta, index_expr, assign);
        }
        if let Some(&kind) = self.dynamic_typed_array_meta.get(&base) {
            return self.lower_dynamic_typed_array_elem_assign(base, kind, index_expr, assign);
        }
        let (len, elem_ty, maybe_holey) = if let Some(meta) = self.array_meta.get(&base).copied() {
            let len = self
                .func
                .push_const_i32(self.current, i32::try_from(meta.len).expect("len fits i32"));
            (len, meta.elem_ty, false)
        } else if let Some(meta) = self.dynamic_array_meta.get(&base).copied() {
            let len = self.func.push_unary(self.current, PushableOp::ArrayLen, base, IrType::I32);
            (len, meta.elem_ty, meta.maybe_holey)
        } else if let Some(HeapMeta::Array(am)) = self.heap_meta_of(base) {
            let len = self
                .func
                .push_const_i32(self.current, i32::try_from(am.len).expect("len fits i32"));
            (len, am.elem_ty, false)
        } else if self.func.value_type(base) == IrType::Val
            || matches!(self.func.value_type(base), IrType::Ptr(_))
        {
            let len = self.func.push_unary(self.current, PushableOp::ArrayLen, base, IrType::I32);
            let elem_ty = if let Some(HeapMeta::Array(am)) = self.heap_meta_of(base) {
                am.elem_ty
            } else {
                IrType::Val
            };
            (len, elem_ty, true)
        } else {
            return Err(LowerError::Unsupported(
                "property assign base is not a native array or typed array",
            ));
        };
        let idx_val = self.lower_expr(index_expr)?;
        let idx = self.lower_array_index_i32(idx_val)?;
        let store_val = match assign.op() {
            AssignOp::Assign => {
                let rhs_val = self.lower_expr(assign.rhs())?;
                self.coerce_array_elem_store_val(elem_ty, rhs_val, true)?
            }
            op => {
                let arith = Self::compound_arithmetic_op(op)?;
                // ECMAScript §13.15.2: read old LHS element BEFORE evaluating RHS.
                let old_val = self.func.build_checked_load(self.current, base, idx, len, elem_ty);
                if let Some(tok) =
                    self.func.mint_slot_type_proven(old_val, elem_ty, maybe_holey, false)
                {
                    self.func.mark_type_proven(old_val, tok);
                }
                let rhs_val = self.lower_expr(assign.rhs())?;
                let both_i32 = self.func.value_type(old_val) == IrType::I32
                    && self.func.value_type(rhs_val) == IrType::I32;
                let res = self.lower_arithmetic(arith, old_val, rhs_val, both_i32)?;
                self.coerce_array_elem_store_val(elem_ty, res, false)?
            }
        };
        self.func.build_checked_store(self.current, base, idx, store_val, len);
        Ok(store_val)
    }

    fn lower_dynamic_typed_array_elem_assign(
        &mut self,
        base: ValueId,
        kind: TypedArrayKind,
        index_expr: &Expression,
        assign: &boa_ast::expression::operator::Assign,
    ) -> Result<ValueId, LowerError> {
        let elem_ty = kind.ir_elem_ty();
        let idx_val = self.lower_expr(index_expr)?;
        let idx = self.lower_array_index_i32(idx_val)?;
        let len = self.func.push_unary(self.current, PushableOp::ArrayLen, base, IrType::I32);
        let raw_result = match assign.op() {
            AssignOp::Assign => self.lower_expr(assign.rhs())?,
            op => {
                let bw_opt = Self::compound_bitwise_op(op);
                let arith_opt =
                    if bw_opt.is_none() { Some(Self::compound_arithmetic_op(op)?) } else { None };
                // ECMAScript §13.15.2: read old LHS element BEFORE evaluating RHS.
                let old_val =
                    self.func.build_checked_load_raw(self.current, base, idx, len, elem_ty, kind);
                let rhs_val = self.lower_expr(assign.rhs())?;
                if let Some(bw_op) = bw_opt {
                    self.lower_bitwise(bw_op, old_val, rhs_val)?
                } else {
                    let arith = arith_opt.expect("compound op validated above");
                    let both_i32 = self.func.value_type(old_val) == IrType::I32
                        && self.func.value_type(rhs_val) == IrType::I32;
                    self.lower_arithmetic(arith, old_val, rhs_val, both_i32)?
                }
            }
        };
        let store_val = self.coerce_typed_array_store_val(kind, raw_result)?;
        self.func.build_checked_store_raw(self.current, base, idx, store_val, len, kind);
        Ok(raw_result)
    }
}

mod fields_and_literals;
