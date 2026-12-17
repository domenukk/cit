//! CFG block, instruction, constant, call, and SSA use-replacement builder methods
//! for [`IrFunction`] (`boajit::jit::ir::builder`).

use super::*;

impl IrFunction {
    /// Creates a function with a single empty entry block. The entry block's
    /// terminator starts as `Return { value: None }` and should be replaced via
    /// [`IrFunction::set_terminator`] once the body is built.
    #[must_use]
    pub fn new() -> Self {
        let entry = BlockId(0);
        let entry_block = Block {
            params: Vec::new(),
            insts: Vec::new(),
            term: Terminator::Return { value: None },
        };
        Self {
            values: Vec::new(),
            blocks: vec![entry_block],
            entry,
            entry_guards: Vec::new(),
            mem_epoch: witness::Epoch::ZERO,
            proven_no_overflow: HashSet::new(),
            proven_inbounds: HashSet::new(),
            proven_types: HashSet::new(),
            proven_shape: HashSet::new(),
            proven_receiver_non_null: HashSet::new(),
            proven_value_non_null: HashSet::new(),
            preheader_bounds_guards: Vec::new(),
            callee_entry_addrs: HashMap::new(),
            loop_headers: Vec::new(),
            self_callee_id: None,
            return_frames: Vec::new(),
            non_escaping_allocs: HashSet::new(),
            transactional_shadow_params: HashSet::new(),
            entry_param_shapes: rustc_hash::FxHashMap::default(),
            infallible_callees: HashSet::new(),
            uses_reg_call_depth: false,
            uses_single_i64_ret: false,
            reg_call_depth_callees: HashSet::new(),
            single_i64_ret_callees: HashSet::new(),
            const_i32_map: rustc_hash::FxHashMap::default(),
            const_f64_map: rustc_hash::FxHashMap::default(),
        }
    }

    /// Returns the entry block id.
    #[must_use]
    pub fn entry(&self) -> BlockId {
        self.entry
    }

    /// Appends a fresh empty block (defaulting to `Return { value: None }`).
    pub fn add_block(&mut self) -> BlockId {
        let id = BlockId(u32::try_from(self.blocks.len()).expect("block count exceeds u32"));
        self.blocks.push(Block {
            params: Vec::new(),
            insts: Vec::new(),
            term: Terminator::Return { value: None },
        });
        id
    }

    /// Adds a typed parameter to `block` and returns its SSA value id.
    ///
    /// # Panics
    /// Panics if `block` is not a valid block id.
    pub fn add_block_param(&mut self, block: BlockId, ty: IrType) -> ValueId {
        let id = self.alloc_value(ValueDef::Param { block, ty });
        self.blocks[block.0 as usize].params.push(id);
        id
    }

    /// Appends a value-carrying instruction to `block` and returns its result value id.
    ///
    /// The op is a [`PushableOp`] — the compile-time category that *excludes* the
    /// token-gated memory ops (built via [`build_load`](Self::build_load) /
    /// [`build_store`](Self::build_store) / [`build_shape_load`](Self::build_shape_load),
    /// which require an unforgeable witness token, see [`witness`]) and the immediate
    /// constants (built via [`push_const_i32`](Self::push_const_i32) /
    /// [`push_const_f64`](Self::push_const_f64)). Because those op-codes have no
    /// `PushableOp` variant, naming one here is a *compile* error — the raw op-code can
    /// no longer be used to sidestep the token/const discipline:
    ///
    /// ```compile_fail
    /// # use cit_js::jit::ir::{IrFunction, IrType, PushableOp};
    /// let mut f = IrFunction::new();
    /// let e = f.entry();
    /// let a = f.push_const_i32(e, 1);
    /// // `Load` is a token-gated memory op with NO PushableOp variant, so this does
    /// // not compile (use `build_load` with a witness token instead).
    /// let _ = f.push_inst(e, PushableOp::Load, vec![a, a], IrType::Val);
    /// ```
    ///
    /// A legal value op is accepted:
    ///
    /// ```
    /// # use cit_js::jit::ir::{IrFunction, IrType, PushableOp};
    /// let mut f = IrFunction::new();
    /// let e = f.entry();
    /// let a = f.push_const_i32(e, 2);
    /// let b = f.push_const_i32(e, 3);
    /// let _sum = f.push_inst(e, PushableOp::AddI32, vec![a, b], IrType::I32);
    /// ```
    ///
    /// # Panics
    /// Panics if `block` is not a valid block id.
    pub fn push_inst(
        &mut self,
        block: BlockId,
        op: PushableOp,
        inputs: Vec<ValueId>,
        ty: IrType,
    ) -> ValueId {
        let op = op.opcode();
        let operands = Operands::from_op_inputs(op, &inputs);
        self.insert_inst(block, op, operands, ty)
    }

    /// Prepends a value-carrying instruction to the beginning of `block` and returns its result value id.
    pub fn prepend_inst(
        &mut self,
        block: BlockId,
        op: PushableOp,
        inputs: Vec<ValueId>,
        ty: IrType,
    ) -> ValueId {
        let op = op.opcode();
        let operands = Operands::from_op_inputs(op, &inputs);
        let id = self.alloc_value(ValueDef::Inst(Node { op, operands, ty }));
        self.block_mut(block).insts.insert(0, id);
        if effect_of(op) >= Effect::WritesMem {
            self.mem_epoch = self.mem_epoch.next();
        }
        id
    }

    /// Inserts a value-carrying instruction into `block` immediately before `before_inst`.
    pub fn insert_inst_before(
        &mut self,
        block: BlockId,
        before_inst: ValueId,
        op: PushableOp,
        inputs: Vec<ValueId>,
        ty: IrType,
    ) -> ValueId {
        let op = op.opcode();
        let operands = Operands::from_op_inputs(op, &inputs);
        let id = self.alloc_value(ValueDef::Inst(Node { op, operands, ty }));
        let b = self.block_mut(block);
        if let Some(pos) = b.insts.iter().position(|&x| x == before_inst) {
            b.insts.insert(pos, id);
        } else {
            b.insts.push(id);
        }
        if effect_of(op) >= Effect::WritesMem {
            self.mem_epoch = self.mem_epoch.next();
        }
        id
    }

    /// Appends a cloned instruction `node` with its operands mapped via `map_val`.
    ///
    /// Used by inlining passes to clone basic block instruction streams into the caller.
    pub fn push_node(
        &mut self,
        block: BlockId,
        node: &Node,
        map_val: impl FnMut(ValueId) -> ValueId,
    ) -> ValueId {
        let mapped_operands = node.operands.map_values(map_val);
        self.insert_inst(block, node.op, mapped_operands, node.ty)
    }

    /// Appends a **unary** value instruction (exactly one SSA operand) to `block`.
    /// The arity-typed counterpart of [`push_inst`](Self::push_inst) for one-operand
    /// ops (e.g. `I32ToF64`, `Alloc`): the single operand is passed by value, so a
    /// wrong operand count is a compile error rather than a runtime arity panic. The
    /// op is a [`PushableOp`], so the token-gated memory ops and const ops are
    /// likewise unrepresentable here (they have no `PushableOp` variant).
    ///
    /// # Panics
    /// Panics if `block` is invalid, or (in debug) if `op`'s SSOT arity is not 1.
    pub fn push_unary(
        &mut self,
        block: BlockId,
        op: PushableOp,
        a: ValueId,
        ty: IrType,
    ) -> ValueId {
        let opcode = op.opcode();
        let operands = if opcode == OpCode::Alloc {
            Operands::Alloc { count: [a], shape_id: ShapeId::ARRAY }
        } else {
            Operands::Unary([a])
        };
        self.insert_inst(block, opcode, operands, ty)
    }

    /// Appends a **binary** value instruction (exactly two SSA operands) to `block`.
    /// The arity-typed counterpart of [`push_inst`](Self::push_inst) for two-operand
    /// ops (all binary arithmetic and comparisons). Because the two operands are
    /// distinct by-value parameters, constructing a binary op with the wrong operand
    /// count fails to compile — the load-bearing M-types #1 guarantee:
    ///
    /// ```compile_fail
    /// # use cit_js::jit::ir::{IrFunction, IrType, PushableOp};
    /// let mut f = IrFunction::new();
    /// let e = f.entry();
    /// let a = f.push_const_i32(e, 1);
    /// let b = f.push_const_i32(e, 2);
    /// let c = f.push_const_i32(e, 3);
    /// // A binary op takes exactly two operands: passing three does not compile.
    /// let _ = f.push_binary(e, PushableOp::AddI32, a, b, c, IrType::I32);
    /// ```
    ///
    /// The op is a [`PushableOp`], so the token-gated memory ops and const ops are
    /// unrepresentable here too.
    ///
    /// # Panics
    /// Panics if `block` is invalid, or (in debug) if `op`'s SSOT arity is not 2.
    pub fn push_binary(
        &mut self,
        block: BlockId,
        op: PushableOp,
        a: ValueId,
        b: ValueId,
        ty: IrType,
    ) -> ValueId {
        self.insert_inst(block, op.opcode(), Operands::Binary([a, b]), ty)
    }

    /// Appends a ternary pure instruction (e.g. `MathBinaryF64`).
    pub fn push_ternary(
        &mut self,
        block: BlockId,
        op: PushableOp,
        a: ValueId,
        b: ValueId,
        c: ValueId,
        ty: IrType,
    ) -> ValueId {
        self.insert_inst(block, op.opcode(), Operands::Ternary([a, b, c]), ty)
    }

    /// Appends a `ConstI32` node materializing the immediate `value`, recording the
    /// value in the constant side-table (see [`const_value`](Self::const_value)).
    ///
    /// Constants carry no SSA operands; the immediate is stored out-of-band so the
    /// backend can patch it into the stencil's immediate hole (M1b-2). This is the
    /// ONLY way to build an `i32` constant: [`push_inst`](Self::push_inst) rejects
    /// const ops so a value-less constant node can never exist.
    ///
    /// # Panics
    /// Panics if `block` is not a valid block id.
    pub fn push_const_i32(&mut self, block: BlockId, value: i32) -> ValueId {
        let id = self.insert_inst(block, OpCode::ConstI32, Operands::ConstI32(value), IrType::I32);
        if block == self.entry {
            self.const_i32_map.entry(value).or_insert(id);
        }
        id
    }

    /// Appends a `ConstF64` node materializing the immediate `value`. See
    /// [`push_const_i32`](Self::push_const_i32) for the side-table rationale.
    ///
    /// # Panics
    /// Panics if `block` is not a valid block id.
    pub fn push_const_f64(&mut self, block: BlockId, value: f64) -> ValueId {
        let id = self.insert_inst(block, OpCode::ConstF64, Operands::ConstF64(value), IrType::F64);
        if block == self.entry {
            self.const_f64_map.entry(value.to_bits()).or_insert(id);
        }
        id
    }

    pub fn push_const_ptr(&mut self, block: BlockId, ptr: u64) -> ValueId {
        self.insert_inst(block, OpCode::ConstF64, Operands::ConstPtr(ptr), IrType::Val)
    }

    /// Appends a fresh `ConstUndefined` node in `block` with its own distinct [`ValueId`].
    pub fn push_const_undefined(&mut self, block: BlockId) -> ValueId {
        self.insert_inst(block, OpCode::ConstUndefined, Operands::Nullary, IrType::Val)
    }

    /// Appends an [`OpCode::Alloc`] node allocating a heap object/array of `count`
    /// slots, recording its `shape_id` inline on [`Operands::Alloc`].
    /// `shape_id` 0 is the reserved array shape; any other id is a plain
    /// object shape whose property names the runtime helper reconstructs from the
    /// shape registry (see `boajit_rt_alloc`).
    ///
    /// A plain array allocation may still be built via
    /// [`push_inst`](Self::push_inst) with [`OpCode::Alloc`]; it defaults to
    /// shape_id 0 (array). Object allocations MUST use this builder so the shape id
    /// reaches the backend.
    ///
    /// # Panics
    /// Panics if `block` is not a valid block id.
    pub fn push_alloc(&mut self, block: BlockId, count: ValueId, shape_id: ShapeId) -> ValueId {
        let val = self.insert_inst(
            block,
            OpCode::Alloc,
            Operands::Alloc { count: [count], shape_id },
            IrType::Val,
        );
        let tok = witness::NonNullish::from_proven_origin(val);
        self.mark_value_non_null_proven(val, tok);
        val
    }

    /// Appends a [`OpCode::CallDirect`] node: a direct call to a statically-known
    /// callee body-unit with the given typed arguments (M-CALLS P1).
    ///
    /// This is the ONLY way to build a `CallDirect` node. `push_inst` rejects call
    /// ops (they have no `PushableOp` variant), so a `CallDirect` node without its
    /// callee metadata is unrepresentable — the same discipline as the token-gated
    /// memory builders.
    ///
    /// # Validation (fail-closed)
    /// - Arg count must equal the callee's declared parameter count.
    /// - Each arg's type must match the callee's declared parameter type.
    /// - The return type is read from the callee's signature (not caller-chosen).
    ///
    /// # Errors
    /// Returns `Err` if arg count or arg types disagree with the callee signature.
    ///
    /// # Panics
    /// Panics if `block` is not a valid block id.
    pub fn build_call_direct(
        &mut self,
        block: BlockId,
        callee: CalleeRef,
        args: &[ValueId],
    ) -> Result<ValueId, String> {
        let (ret_ty, params) = match &callee {
            CalleeRef::Direct { sig, .. } | CalleeRef::Indirect { sig, .. } => {
                (sig.ret, &sig.params)
            }
        };
        // Fail-closed: arg count must match.
        if args.len() != params.len() {
            return Err(format!(
                "CallDirect: arg count {} disagrees with callee arity {}",
                args.len(),
                params.len()
            ));
        }
        // Fail-closed: each arg's type must match the callee's declared param type.
        for (i, (&arg, &param_ty)) in args.iter().zip(params.iter()).enumerate() {
            let arg_ty = self.value_type(arg);
            if arg_ty != param_ty {
                return Err(format!(
                    "CallDirect arg {i}: type {arg_ty:?} disagrees with callee param type {param_ty:?}"
                ));
            }
        }
        let operands = Operands::Call { args: args.into(), callee };
        Ok(self.insert_inst(block, OpCode::CallDirect, operands, ret_ty))
    }

    pub fn build_call_indirect(
        &mut self,
        block: BlockId,
        callee: CalleeRef,
        callee_val: ValueId,
        args: &[ValueId],
    ) -> Result<ValueId, String> {
        let (ret_ty, params) = match &callee {
            CalleeRef::Direct { sig, .. } | CalleeRef::Indirect { sig, .. } => {
                (sig.ret, &sig.params)
            }
        };
        if !matches!(self.value_type(callee_val), IrType::Val | IrType::Ptr(_)) {
            return Err(format!(
                "CallIndirect callee must be Val/Ptr, found {:?}",
                self.value_type(callee_val)
            ));
        }
        if args.len() != params.len() {
            return Err(format!(
                "CallIndirect: arg count {} disagrees with callee arity {}",
                args.len(),
                params.len()
            ));
        }
        for (i, (&arg, &param_ty)) in args.iter().zip(params.iter()).enumerate() {
            let arg_ty = self.value_type(arg);
            if arg_ty != param_ty {
                return Err(format!(
                    "CallIndirect arg {i}: type {arg_ty:?} disagrees with callee param type {param_ty:?}"
                ));
            }
        }
        let mut full_args = vec![callee_val];
        full_args.extend_from_slice(args);
        let operands = Operands::Call { args: full_args.into(), callee };
        Ok(self.insert_inst(block, OpCode::CallIndirect, operands, ret_ty))
    }

    /// Shared instruction inserter used by [`push_inst`](Self::push_inst) and the
    /// token-taking `build_*` methods. Bumps [`mem_epoch`](Self::mem_epoch) after
    /// inserting any op with effect `>= WritesMem`, invalidating outstanding witness
    /// tokens (IC-D epoch invalidation).
    ///
    /// # Panics
    /// Panics if `block` is not a valid block id.
    pub(super) fn insert_inst(
        &mut self,
        block: BlockId,
        op: OpCode,
        operands: Operands,
        ty: IrType,
    ) -> ValueId {
        let id = self.alloc_value(ValueDef::Inst(Node { op, operands, ty }));
        self.blocks[block.0 as usize].insts.push(id);
        if effect_of(op) >= Effect::WritesMem {
            self.mem_epoch = self.mem_epoch.next();
        }
        id
    }

    /// Sets the terminator of `block`.
    ///
    /// # Panics
    /// Panics if `block` is not a valid block id.
    pub fn set_terminator(&mut self, block: BlockId, term: Terminator) {
        self.blocks[block.0 as usize].term = term;
    }

    /// Records a prologue [`EntryGuard`] and returns its id (referenced by
    /// [`Terminator::EntryBail`]).
    pub fn add_entry_guard(&mut self, value: ValueId, expected: IrType) -> EntryGuardId {
        let id =
            EntryGuardId(u32::try_from(self.entry_guards.len()).expect("guard count exceeds u32"));
        self.entry_guards.push(EntryGuard { value, expected });
        id
    }

    /// Sets the declared type of a block parameter.
    pub fn set_param_type(&mut self, value: ValueId, new_ty: IrType) {
        if let ValueDef::Param { ty, .. } = &mut self.values[value.0 as usize] {
            *ty = new_ty;
        }
    }

    fn invalidate_entry_const_cache_for(&mut self, inst: ValueId) {
        if let Some(cv) = self.const_value(inst) {
            match cv {
                ConstValue::I32(v) => {
                    if self.const_i32_map.get(&v) == Some(&inst) {
                        self.const_i32_map.remove(&v);
                    }
                }
                ConstValue::F64(f) => {
                    if self.const_f64_map.get(&f.to_bits()) == Some(&inst) {
                        self.const_f64_map.remove(&f.to_bits());
                    }
                }
            }
        }
    }

    pub fn remove_inst(&mut self, block: BlockId, inst: ValueId) {
        if block == self.entry {
            self.invalidate_entry_const_cache_for(inst);
        }
        let b = &mut self.blocks[block.0 as usize];
        b.insts.retain(|&x| x != inst);
    }

    /// Removes all instructions in `dead` from `block` in a single linear pass.
    pub fn remove_insts_in_block(&mut self, block: BlockId, dead: &rustc_hash::FxHashSet<ValueId>) {
        if dead.is_empty() {
            return;
        }
        if block == self.entry {
            for &inst in dead {
                self.invalidate_entry_const_cache_for(inst);
            }
        }
        self.blocks[block.0 as usize].insts.retain(|x| !dead.contains(x));
    }

    fn is_invalid_guard_base(&self, val: ValueId) -> bool {
        self.const_value(val).is_some()
            || self.node(val).is_some_and(|node| {
                matches!(
                    node.op,
                    OpCode::ConstNull
                        | OpCode::ConstUndefined
                        | OpCode::ConstI32
                        | OpCode::ConstF64
                )
            })
    }

    fn rewrite_terminator_uses(term: &mut Terminator, old_val: ValueId, new_val: ValueId) {
        match term {
            Terminator::Jump { args, .. } => {
                for v in args {
                    if *v == old_val {
                        *v = new_val;
                    }
                }
            }
            Terminator::Brif { cond, then_args, else_args, .. } => {
                if *cond == old_val {
                    *cond = new_val;
                }
                for v in then_args {
                    if *v == old_val {
                        *v = new_val;
                    }
                }
                for v in else_args {
                    if *v == old_val {
                        *v = new_val;
                    }
                }
            }
            Terminator::Return { value: Some(v) } if *v == old_val => *v = new_val,
            Terminator::Return { .. } | Terminator::EntryBail { .. } => {}
        }
    }

    fn clear_inst_proofs(&mut self, iv: ValueId) {
        self.proven_inbounds.remove(&iv);
        self.proven_shape.remove(&iv);
        self.proven_receiver_non_null.remove(&iv);
        self.proven_types.remove(&iv);
        self.proven_no_overflow.remove(&iv);
    }

    fn remap_return_frames_on_replace(&mut self, old_val: ValueId, new_val: ValueId) {
        for frame in &mut self.return_frames {
            if frame.call_site == old_val {
                frame.call_site = new_val;
            }
            for root in &mut frame.live_roots {
                if *root == old_val {
                    *root = new_val;
                }
            }
        }
    }

    pub fn replace_all_uses(&mut self, old_val: ValueId, new_val: ValueId) {
        if old_val == new_val {
            return;
        }
        let is_invalid_base = self.is_invalid_guard_base(new_val);
        let type_changed = self.try_value_type(old_val) != self.try_value_type(new_val);
        let mut rewritten_insts: Vec<(ValueId, bool)> = Vec::new();
        for (idx, val_def) in self.values.iter_mut().enumerate() {
            if let ValueDef::Inst(node) = val_def {
                let base_was_old = node.operands().first() == Some(&old_val);
                if node.operands.rewrite_operand(old_val, new_val) {
                    rewritten_insts.push((ValueId(idx as u32), base_was_old));
                }
            }
        }
        for block in &mut self.blocks {
            Self::rewrite_terminator_uses(&mut block.term, old_val, new_val);
        }
        for guard in &mut self.entry_guards {
            if guard.value == old_val {
                guard.value = new_val;
            }
        }
        let mut dropped_guard = false;
        self.preheader_bounds_guards.retain_mut(|guard| {
            if guard.base == old_val {
                if is_invalid_base {
                    dropped_guard = true;
                    return false;
                }
                guard.base = new_val;
            }
            if guard.idx_max == old_val {
                guard.idx_max = new_val;
            }
            if guard.arr_len == old_val {
                guard.arr_len = new_val;
            }
            if guard.entry_cond == Some(old_val) {
                guard.entry_cond = Some(new_val);
            }
            true
        });
        if self.preheader_bounds_guards.len() > 1 {
            let mut seen = rustc_hash::FxHashSet::default();
            self.preheader_bounds_guards.retain(|g| seen.insert(g.clone()));
        }
        for (iv, base_was_old) in rewritten_insts {
            if type_changed || (base_was_old && (is_invalid_base || dropped_guard)) {
                self.clear_inst_proofs(iv);
            }
        }
        self.remap_return_frames_on_replace(old_val, new_val);
        self.clear_inst_proofs(old_val);
        self.proven_value_non_null.remove(&old_val);
    }

    fn resolve_batch_target(
        map: &rustc_hash::FxHashMap<ValueId, ValueId>,
        start: ValueId,
    ) -> ValueId {
        let mut cur = start;
        let max_hops = map.len();
        for _ in 0..max_hops {
            let Some(&next) = map.get(&cur) else {
                break;
            };
            if next == cur {
                break;
            }
            cur = next;
        }
        cur
    }

    fn rewrite_terminator_uses_batch(
        term: &mut Terminator,
        resolved: &rustc_hash::FxHashMap<ValueId, ValueId>,
    ) {
        match term {
            Terminator::Jump { args, .. } => {
                for v in args {
                    if let Some(&new_v) = resolved.get(v) {
                        *v = new_v;
                    }
                }
            }
            Terminator::Brif { cond, then_args, else_args, .. } => {
                if let Some(&new_v) = resolved.get(cond) {
                    *cond = new_v;
                }
                for v in then_args {
                    if let Some(&new_v) = resolved.get(v) {
                        *v = new_v;
                    }
                }
                for v in else_args {
                    if let Some(&new_v) = resolved.get(v) {
                        *v = new_v;
                    }
                }
            }
            Terminator::Return { value: Some(v) } => {
                if let Some(&new_v) = resolved.get(v) {
                    *v = new_v;
                }
            }
            Terminator::Return { value: None } | Terminator::EntryBail { .. } => {}
        }
    }

    /// Rewrites only `inst_id`'s own operands in place through `map` (following chains), clearing
    /// `inst_id`'s proofs if any rewritten operand changed type or invalidated an array base.
    pub fn rewrite_inst_operands(
        &mut self,
        inst_id: ValueId,
        map: &rustc_hash::FxHashMap<ValueId, ValueId>,
    ) {
        if map.is_empty() {
            return;
        }
        let Some(ValueDef::Inst(node)) = self.values.get(inst_id.0 as usize) else {
            return;
        };
        let mut any_match = false;
        for &v in node.operands() {
            if map.contains_key(&v) {
                any_match = true;
                break;
            }
        }
        if !any_match {
            let len_match = node
                .operands
                .load_len()
                .or_else(|| node.operands.store_len())
                .is_some_and(|l| map.contains_key(&l));
            if !len_match {
                return;
            }
        }
        let mut clear_proofs = false;
        let orig_base = node.operands().first().copied();
        let mut resolved_pairs: Vec<(ValueId, ValueId)> = Vec::new();
        for &v in node.operands() {
            if map.contains_key(&v) {
                let target = Self::resolve_batch_target(map, v);
                if target != v {
                    resolved_pairs.push((v, target));
                }
            }
        }
        if let Some(len_v) = node.operands.load_len().or_else(|| node.operands.store_len()) {
            if map.contains_key(&len_v) {
                let target = Self::resolve_batch_target(map, len_v);
                if target != len_v {
                    resolved_pairs.push((len_v, target));
                }
            }
        }
        if resolved_pairs.is_empty() {
            return;
        }
        for &(old_v, new_v) in &resolved_pairs {
            if self.try_value_type(old_v) != self.try_value_type(new_v)
                || (orig_base == Some(old_v) && self.is_invalid_guard_base(new_v))
            {
                clear_proofs = true;
                break;
            }
        }
        if let Some(ValueDef::Inst(node)) = self.values.get_mut(inst_id.0 as usize) {
            node.operands.rewrite_operands_batch(|v| {
                resolved_pairs.iter().find(|&&(o, _)| o == v).map(|&(_, n)| n)
            });
        }
        if clear_proofs {
            self.clear_inst_proofs(inst_id);
        }
    }

    /// Rewrites `block`'s terminator operands in place through `map` (following chains).
    pub fn rewrite_block_terminator(
        &mut self,
        block: BlockId,
        map: &rustc_hash::FxHashMap<ValueId, ValueId>,
    ) {
        if map.is_empty() {
            return;
        }
        let remap = |v: &mut ValueId| {
            if map.contains_key(v) {
                let target = Self::resolve_batch_target(map, *v);
                if target != *v {
                    *v = target;
                }
            }
        };
        match &mut self.blocks[block.0 as usize].term {
            Terminator::Jump { args, .. } => {
                for v in args {
                    remap(v);
                }
            }
            Terminator::Brif { cond, then_args, else_args, .. } => {
                remap(cond);
                for v in then_args {
                    remap(v);
                }
                for v in else_args {
                    remap(v);
                }
            }
            Terminator::Return { value: Some(v) } => remap(v),
            Terminator::Return { value: None } | Terminator::EntryBail { .. } => {}
        }
    }

    /// Replaces all uses of every `(old_val -> new_val)` entry in `map` across the entire
    /// function in a single pass with transitive path compression.
    pub fn replace_uses_batch(&mut self, map: &rustc_hash::FxHashMap<ValueId, ValueId>) {
        if map.is_empty() {
            return;
        }
        if map.len() == 1 {
            if let Some((&old_val, &new_val)) = map.iter().next() {
                self.replace_all_uses(old_val, new_val);
            }
            return;
        }
        let mut resolved: rustc_hash::FxHashMap<ValueId, ValueId> =
            rustc_hash::FxHashMap::with_capacity_and_hasher(map.len(), Default::default());
        for (&old_val, &direct_new) in map {
            let target = Self::resolve_batch_target(map, direct_new);
            if target != old_val {
                resolved.insert(old_val, target);
            }
        }
        if resolved.is_empty() {
            return;
        }
        let mut invalid_base_keys: rustc_hash::FxHashSet<ValueId> = Default::default();
        let mut type_changed_keys: rustc_hash::FxHashSet<ValueId> = Default::default();
        for (&old_val, &new_val) in &resolved {
            if self.is_invalid_guard_base(new_val) {
                invalid_base_keys.insert(old_val);
            }
            if self.try_value_type(old_val) != self.try_value_type(new_val) {
                type_changed_keys.insert(old_val);
            }
        }
        let mut clear_insts: Vec<ValueId> = Vec::new();
        for (idx, val_def) in self.values.iter_mut().enumerate() {
            if let ValueDef::Inst(node) = val_def {
                let mut should_clear = false;
                let base_invalid =
                    node.operands().first().is_some_and(|first| invalid_base_keys.contains(first));
                let changed = node.operands.rewrite_operands_batch(|old_v| {
                    let &new_v = resolved.get(&old_v)?;
                    if type_changed_keys.contains(&old_v) {
                        should_clear = true;
                    }
                    Some(new_v)
                });
                if changed && (should_clear || base_invalid) {
                    clear_insts.push(ValueId(idx as u32));
                }
            }
        }
        for block in &mut self.blocks {
            Self::rewrite_terminator_uses_batch(&mut block.term, &resolved);
        }
        for guard in &mut self.entry_guards {
            if let Some(&new_val) = resolved.get(&guard.value) {
                guard.value = new_val;
            }
        }
        self.preheader_bounds_guards.retain_mut(|guard| {
            if let Some(&new_base) = resolved.get(&guard.base) {
                if invalid_base_keys.contains(&guard.base) {
                    return false;
                }
                guard.base = new_base;
            }
            if let Some(&new_idx_max) = resolved.get(&guard.idx_max) {
                guard.idx_max = new_idx_max;
            }
            if let Some(&new_arr_len) = resolved.get(&guard.arr_len) {
                guard.arr_len = new_arr_len;
            }
            if let Some(cond) = guard.entry_cond {
                if let Some(&new_cond) = resolved.get(&cond) {
                    guard.entry_cond = Some(new_cond);
                }
            }
            true
        });
        if self.preheader_bounds_guards.len() > 1 {
            let mut seen = rustc_hash::FxHashSet::default();
            self.preheader_bounds_guards.retain(|g| seen.insert(g.clone()));
        }
        for iv in clear_insts {
            self.clear_inst_proofs(iv);
        }
        for frame in &mut self.return_frames {
            if let Some(&new_site) = resolved.get(&frame.call_site) {
                frame.call_site = new_site;
            }
            for root in &mut frame.live_roots {
                if let Some(&new_root) = resolved.get(root) {
                    *root = new_root;
                }
            }
        }
        for &old_val in resolved.keys() {
            self.clear_inst_proofs(old_val);
            self.proven_value_non_null.remove(&old_val);
        }
    }

    pub fn replace_all_uses_in_block(
        &mut self,
        block: BlockId,
        old_val: ValueId,
        new_val: ValueId,
    ) {
        if old_val == new_val {
            return;
        }
        let is_invalid_base = self.is_invalid_guard_base(new_val);
        let type_changed = self.try_value_type(old_val) != self.try_value_type(new_val);
        let inst_ids = self.blocks[block.0 as usize].insts.clone();
        let mut to_clear = Vec::new();
        for inst_id in inst_ids {
            if let ValueDef::Inst(node) = &mut self.values[inst_id.0 as usize] {
                let base_was_old = node.operands().first() == Some(&old_val);
                if node.operands.rewrite_operand(old_val, new_val)
                    && (type_changed || (base_was_old && is_invalid_base))
                {
                    to_clear.push(inst_id);
                }
            }
        }
        for iv in to_clear {
            self.clear_inst_proofs(iv);
        }
        Self::rewrite_terminator_uses(&mut self.blocks[block.0 as usize].term, old_val, new_val);
        self.preheader_bounds_guards.retain_mut(|guard| {
            if guard.preheader != block {
                return true;
            }
            if guard.base == old_val {
                if is_invalid_base {
                    return false;
                }
                guard.base = new_val;
            }
            if guard.idx_max == old_val {
                guard.idx_max = new_val;
            }
            if guard.arr_len == old_val {
                guard.arr_len = new_val;
            }
            if guard.entry_cond == Some(old_val) {
                guard.entry_cond = Some(new_val);
            }
            true
        });
    }
}
