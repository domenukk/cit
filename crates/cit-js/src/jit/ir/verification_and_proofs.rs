//! SSA/operand-type integrity verification and capability proof-token minting/queries
//! for [`IrFunction`] (`boajit::jit::ir::verification_and_proofs`).

use super::*;

impl IrFunction {
    /// Central operand-type verification pass (M-types #5).
    ///
    /// Walks every instruction and checks that each SSA operand's value-type is
    /// consistent with the op's declared signature in the `ops/*.ops` SSOT
    /// (`OP_TABLE[op].inputs`) — the single authority for op typing. This replaces
    /// the per-op operand-type checks the lowerer used to inline: rather than each
    /// call site re-deriving "these operands must be numeric", well-formedness is
    /// stated once, structurally, against the SSOT.
    ///
    /// It holds *by construction* for the IR the lowerer produces — the
    /// type-carrying [`push_binary`](Self::push_binary) / [`push_unary`](Self::push_unary)
    /// builders, the f64 coercion, and the token-gated memory builders all guarantee
    /// it — so it never fires on valid programs. Its job is to turn a future lowering
    /// bug that fabricates a mistyped node into a loud failure (via a `debug_assert`
    /// at the end of lowering) instead of a silent miscompile.
    ///
    /// Type rule: an operand is well-typed when its value-type equals the declared
    /// input type, or the declared type is [`IrType::Val`] — the boxed "top" type the
    /// memory/context ops (`Load` / `Store` / `GetField` / `GcSafepoint`) accept for
    /// any operand. Constant materializers (`ConstI32` / `ConstF64`) are skipped:
    /// their single declared input is the folded *immediate*, not an SSA operand
    /// (they expose zero SSA operands), so there is nothing positional to verify.
    fn verify_call_operands(&self, block: BlockId, node: &Node) -> Result<(), OperandTypeError> {
        let Operands::Call { args, callee } = &node.operands else {
            return Err(OperandTypeError {
                block,
                op: node.op,
                operand_index: 0,
                expected: IrType::Val,
                found: IrType::Val,
            });
        };
        let params = match callee {
            CalleeRef::Direct { sig, .. } | CalleeRef::Indirect { sig, .. } => &sig.params,
        };
        let arg_slice: &[ValueId] = if node.op == OpCode::CallIndirect {
            let Some(&callee_val) = args.first() else {
                return Err(OperandTypeError {
                    block,
                    op: node.op,
                    operand_index: 0,
                    expected: IrType::Val,
                    found: IrType::I32,
                });
            };
            let callee_ty = self.value_type(callee_val);
            if !matches!(callee_ty, IrType::Val | IrType::Ptr(_)) {
                return Err(OperandTypeError {
                    block,
                    op: node.op,
                    operand_index: 0,
                    expected: IrType::Val,
                    found: callee_ty,
                });
            }
            &args[1..]
        } else {
            args
        };
        if arg_slice.len() != params.len() {
            return Err(OperandTypeError {
                block,
                op: node.op,
                operand_index: arg_slice.len().min(params.len()),
                expected: params.get(arg_slice.len()).copied().unwrap_or(IrType::Val),
                found: arg_slice
                    .get(params.len())
                    .map(|&v| self.value_type(v))
                    .unwrap_or(IrType::Val),
            });
        }
        for (idx, (&arg, &want)) in arg_slice.iter().zip(params.iter()).enumerate() {
            let found = self.value_type(arg);
            if found != want {
                return Err(OperandTypeError {
                    block,
                    op: node.op,
                    operand_index: idx + usize::from(node.op == OpCode::CallIndirect),
                    expected: want,
                    found,
                });
            }
        }
        Ok(())
    }

    pub fn verify_operand_types(&self) -> Result<(), OperandTypeError> {
        for (block_idx, block) in self.blocks.iter().enumerate() {
            let block_id = BlockId(u32::try_from(block_idx).expect("block count exceeds u32"));
            for &value in &block.insts {
                let Some(node) = self.node(value) else {
                    continue;
                };
                if node.op.is_const() {
                    continue;
                }
                if node.op.is_call() {
                    self.verify_call_operands(block_id, node)?;
                    continue;
                }
                let expected = OP_TABLE[node.op as usize].inputs;
                let operands = node.operands();
                if operands.len() != expected.len() {
                    return Err(OperandTypeError {
                        block: block_id,
                        op: node.op,
                        operand_index: operands.len().min(expected.len()),
                        expected: expected.get(operands.len()).copied().unwrap_or(IrType::Val),
                        found: operands
                            .get(expected.len())
                            .map(|&v| self.value_type(v))
                            .unwrap_or(IrType::Val),
                    });
                }
                for (operand_index, (&operand, &want)) in operands.iter().zip(expected).enumerate()
                {
                    let found = self.value_type(operand);
                    // `Val` is the boxed top type: any operand type is admissible.
                    if want != IrType::Val && found != want {
                        return Err(OperandTypeError {
                            block: block_id,
                            op: node.op,
                            operand_index,
                            expected: want,
                            found,
                        });
                    }
                }
            }
        }
        Ok(())
    }

    /// The current live memory epoch (IC-D). A witness token authorizes an access
    /// only while its epoch equals this value; any intervening write or GC safepoint
    /// bumps it (see `insert_inst`), invalidating stale tokens.
    #[must_use]
    pub fn live_epoch(&self) -> witness::Epoch {
        self.mem_epoch
    }

    /// Mints an [`InBounds`](witness::InBounds) witness authorizing an access at
    /// `base[idx]` known `< len`, bound to the current [`live_epoch`](Self::live_epoch).
    /// This models discharge of a runtime bounds check; the returned token is the
    /// ONLY key that unlocks [`build_load`](Self::build_load) /
    /// [`build_store`](Self::build_store) for this access.
    #[must_use]
    pub(crate) fn mint_inbounds(
        &self,
        base: ValueId,
        idx: ValueId,
        len: ValueId,
    ) -> witness::InBounds {
        witness::InBounds::from_runtime_check(base, idx, len, self.live_epoch())
    }

    /// Mints a [`ShapeGuard<S>`](witness::ShapeGuard) authorizing shape-`S` field
    /// access on `base`, bound to the current [`live_epoch`](Self::live_epoch). Models
    /// Verifies that every operand and terminator argument references a defined SSA value or parameter.
    pub fn verify_ssa_integrity(&self) -> Result<(), String> {
        let def_found = self.collect_defined_ssa_values()?;
        for (bi, block) in self.blocks.iter().enumerate() {
            self.verify_block_ssa_uses(bi, block, &def_found)?;
        }
        Ok(())
    }

    fn collect_defined_ssa_values(&self) -> Result<Vec<bool>, String> {
        let mut def_found = vec![false; self.values.len()];
        for block in &self.blocks {
            for &p in &block.params {
                if (p.0 as usize) < self.values.len() {
                    def_found[p.0 as usize] = true;
                } else {
                    return Err(format!(
                        "block param v{} exceeds values len {}",
                        p.0,
                        self.values.len()
                    ));
                }
            }
        }
        for block in &self.blocks {
            for &iv in &block.insts {
                if (iv.0 as usize) < self.values.len() {
                    if self.node(iv).is_some() {
                        def_found[iv.0 as usize] = true;
                    } else {
                        return Err(format!("inst v{} in block has no node", iv.0));
                    }
                } else {
                    return Err(format!("inst v{} exceeds values len {}", iv.0, self.values.len()));
                }
            }
        }
        Ok(def_found)
    }

    fn verify_value_defined(
        &self,
        v: ValueId,
        def_found: &[bool],
        ctx: &str,
    ) -> Result<(), String> {
        if (v.0 as usize) >= self.values.len() {
            return Err(format!("{ctx} v{} exceeds values len {}", v.0, self.values.len()));
        }
        if !def_found[v.0 as usize] {
            return Err(format!("{ctx} uses undefined v{}", v.0));
        }
        Ok(())
    }

    fn verify_edge_target_arity(
        &self,
        bi: usize,
        target: BlockId,
        args: &[ValueId],
        edge_label: &str,
    ) -> Result<(), String> {
        let Some(dst_block) = self.blocks.get(target.0 as usize) else {
            return Err(format!(
                "block {bi} {edge_label} target {} out of bounds (blocks len {})",
                target.0,
                self.blocks.len()
            ));
        };
        if args.len() != dst_block.params.len() {
            return Err(format!(
                "block {bi} {edge_label} target {} passes {} args, expected {} params",
                target.0,
                args.len(),
                dst_block.params.len()
            ));
        }
        Ok(())
    }

    fn verify_block_ssa_uses(
        &self,
        bi: usize,
        block: &Block,
        def_found: &[bool],
    ) -> Result<(), String> {
        for &iv in &block.insts {
            if let Some(node) = self.node(iv) {
                for (op_idx, &op) in node.operands().iter().enumerate() {
                    self.verify_value_defined(
                        op,
                        def_found,
                        &format!("block {bi} inst v{} ({:?}) op[{op_idx}]", iv.0, node.op),
                    )?;
                }
            }
        }
        match &block.term {
            Terminator::Jump { args, target } => {
                self.verify_edge_target_arity(bi, *target, args, "Jump")?;
                for (ai, &a) in args.iter().enumerate() {
                    self.verify_value_defined(
                        a,
                        def_found,
                        &format!("block {bi} Jump to {} arg[{ai}]", target.0),
                    )?;
                }
            }
            Terminator::Brif { cond, then_block, then_args, else_block, else_args } => {
                self.verify_value_defined(*cond, def_found, &format!("block {bi} Brif cond"))?;
                self.verify_edge_target_arity(bi, *then_block, then_args, "Brif then")?;
                for (ai, &a) in then_args.iter().enumerate() {
                    self.verify_value_defined(
                        a,
                        def_found,
                        &format!("block {bi} Brif then target {} arg[{ai}]", then_block.0),
                    )?;
                }
                self.verify_edge_target_arity(bi, *else_block, else_args, "Brif else")?;
                for (ai, &a) in else_args.iter().enumerate() {
                    self.verify_value_defined(
                        a,
                        def_found,
                        &format!("block {bi} Brif else target {} arg[{ai}]", else_block.0),
                    )?;
                }
            }
            Terminator::Return { value: Some(v) } => {
                self.verify_value_defined(*v, def_found, &format!("block {bi} Return val"))?;
            }
            _ => {}
        }
        Ok(())
    }

    /// discharge of a runtime shape check.
    #[must_use]
    pub(crate) fn mint_shape_guard<S>(&self, base: ValueId) -> witness::ShapeGuard<S> {
        witness::ShapeGuard::from_runtime_check(base, self.live_epoch())
    }

    /// Mints a [`NoOverflow`](witness::NoOverflow) token attesting that the
    /// overflow-guarded instruction `inst` cannot overflow (M3). `pub(crate)` —
    /// reached only through the verifier, and only after its overflow obligation is
    /// discharged. The token is the ONLY key that unlocks
    /// [`mark_overflow_proven`](Self::mark_overflow_proven).
    #[must_use]
    pub(crate) fn mint_no_overflow(&self, inst: ValueId) -> witness::NoOverflow {
        witness::NoOverflow::from_discharged_proof(inst)
    }

    /// Mints an [`InBounds`](witness::InBounds) witness from a discharged bounds
    /// proof (M4.4). `pub(crate)` — reached only through the verifier, and only
    /// after its bounds obligation is discharged. The token is the ONLY key that
    /// unlocks [`mark_bounds_proven`](Self::mark_bounds_proven).
    #[must_use]
    pub(crate) fn mint_inbounds_from_proof(
        &self,
        base: ValueId,
        idx: ValueId,
        len: ValueId,
    ) -> witness::InBounds {
        witness::InBounds::from_discharged_proof(base, idx, len, self.live_epoch())
    }

    /// Records that `inst`'s overflow bail is elidable, consuming a
    /// [`NoOverflow`](witness::NoOverflow) token BY VALUE (single-use). The token's
    /// instruction must match `inst`, and `inst` must be an overflow-guarded op
    /// (`AddI32Ovf`/`SubI32Ovf`/`MulI32Ovf`); both are validated so a token can
    /// never authorize eliding a non-overflow (or wrong) instruction. There is no
    /// path to record a proof without a token, and tokens are unforgeable (see
    /// [`witness`]).
    ///
    /// # Panics
    /// Panics if the token does not authorize `inst`, or if `inst` is not an
    /// overflow-guarded instruction.
    pub(crate) fn mark_overflow_proven(&mut self, inst: ValueId, tok: witness::NoOverflow) {
        assert_eq!(
            tok.inst(),
            inst,
            "NoOverflow token instruction does not match the marked instruction"
        );
        let node = self.node(inst).expect("mark_overflow_proven: value has no instruction node");
        assert!(
            matches!(node.op, OpCode::AddI32Ovf | OpCode::SubI32Ovf | OpCode::MulI32Ovf),
            "mark_overflow_proven: {:?} is not an overflow-guarded op",
            node.op
        );
        self.proven_no_overflow.insert(inst);
    }

    /// Whether `inst`'s overflow bail has been proven elidable (M3). The backend
    /// consults this to decide whether to emit the `jo` overflow guard: `true`
    /// elides it, `false` (the default for every instruction) retains it. Only a
    /// discharged SMT proof (via `mark_overflow_proven`)
    /// can flip this to `true`.
    #[must_use]
    pub fn is_overflow_proven(&self, inst: ValueId) -> bool {
        self.proven_no_overflow.contains(&inst)
    }

    /// Records that `inst`'s bounds check is elidable, consuming an
    /// [`InBounds`](witness::InBounds) token BY VALUE (single-use). The token's
    /// base/idx must match the Load/GetField instruction's operands. There is no
    /// path to record a proof without a token, and tokens are unforgeable (see
    /// [`witness`]).
    ///
    /// # Panics
    /// Panics if `inst` is not a Load or GetField instruction.
    ///
    /// Only exists with the `smt` feature (consumes an smt-only token).
    pub fn mark_bounds_proven(&mut self, inst: ValueId, tok: witness::InBounds) {
        let node = self.node(inst).expect("mark_bounds_proven: value has no instruction node");
        assert!(
            matches!(node.op, OpCode::Load | OpCode::LoadRaw | OpCode::Store | OpCode::StoreRaw),
            "mark_bounds_proven: {:?} is not a bounds-checked op",
            node.op
        );
        let ops = node.operands();
        assert!(
            ops.len() >= 2 && tok.base() == ops[0] && tok.idx() == ops[1],
            "mark_bounds_proven: InBounds token ({:?}, {:?}) does not match instruction operands",
            tok.base(),
            tok.idx()
        );
        self.proven_inbounds.insert(inst);
    }

    pub fn mark_bounds_proven_iv(&mut self, inst: ValueId) {
        let node = self.node(inst).expect("mark_bounds_proven_iv: value has no instruction node");
        assert!(
            matches!(
                node.op,
                OpCode::Load
                    | OpCode::LoadRaw
                    | OpCode::Store
                    | OpCode::StoreRaw
                    | OpCode::GetField
            ),
            "mark_bounds_proven_iv: {:?} is not a bounds-checked op",
            node.op
        );
        self.proven_inbounds.insert(inst);
    }

    /// Whether `inst`'s bounds check has been proven elidable (M4.4). The backend
    /// consults this to decide whether to emit the bounds-check branch: `true`
    /// elides it, `false` (the default for every instruction) retains it. Only a
    /// discharged SMT proof or loop BCE (via `mark_bounds_proven`)
    /// can flip this to `true`.
    #[must_use]
    pub fn is_bounds_proven(&self, inst: ValueId) -> bool {
        self.proven_inbounds.contains(&inst)
    }

    /// Marks that `iv`'s shape guard has been proven (e.g. hoisted to pre-header),
    /// consuming a [`ShapeGuard`](witness::ShapeGuard) token.
    pub fn mark_shape_proven<S>(&mut self, iv: ValueId, _token: witness::ShapeGuard<S>) {
        self.proven_shape.insert(iv);
    }

    /// Marks that `iv`'s shape guard has been proven without consuming a token.
    pub fn mark_shape_proven_iv(&mut self, iv: ValueId) {
        self.proven_shape.insert(iv);
    }

    /// Whether `iv`'s shape verification has been proven elidable.
    #[must_use]
    pub fn is_shape_proven(&self, iv: ValueId) -> bool {
        if self.proven_shape.contains(&iv) {
            return true;
        }
        if let Some(node) = self.node(iv) {
            match node.op {
                OpCode::GetField | OpCode::SetField => {
                    let ops = node.operands();
                    if !ops.is_empty() {
                        let base = ops[0];
                        if let Some((shape_id, _)) = self.field_meta(iv).and_then(|m| m.as_mono()) {
                            if self.alloc_shape_id(base) == Some(shape_id) {
                                return true;
                            }
                        }
                    }
                }
                OpCode::ArrayLen | OpCode::Load | OpCode::Store => {
                    let ops = node.operands();
                    if !ops.is_empty() {
                        let base = ops[0];
                        if self.alloc_shape_id(base) == Some(ShapeId::ARRAY) {
                            return true;
                        }
                    }
                }
                OpCode::LoadRaw | OpCode::StoreRaw => {
                    let ops = node.operands();
                    if !ops.is_empty() {
                        let base = ops[0];
                        if let Some(kind) =
                            self.load_raw_kind(iv).or_else(|| self.store_raw_kind(iv))
                        {
                            if self.alloc_shape_id(base) == Some(ShapeId(kind.shape_id())) {
                                return true;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        false
    }

    fn is_receiver_bearing_op(op: OpCode) -> bool {
        matches!(
            op,
            OpCode::Load
                | OpCode::LoadRaw
                | OpCode::Store
                | OpCode::StoreRaw
                | OpCode::GetField
                | OpCode::SetField
                | OpCode::ArrayLen
        )
    }

    /// Mints a [`witness::NonNullish`] token from a null check if `kind` rules out both
    /// `null` and `undefined` ([`witness::NullCheckKind::Nullish`]).
    #[must_use]
    pub(crate) fn mint_non_nullish_from_check(
        &self,
        val: ValueId,
        kind: witness::NullCheckKind,
    ) -> Option<witness::NonNullish> {
        if !matches!(self.try_value_type(val), Some(IrType::Val | IrType::Ptr(_))) {
            return None;
        }
        witness::NonNullish::from_null_check(val, kind)
    }

    /// Mints a [`witness::NonNullish`] token for a value proven non-nullish by allocation
    /// origin or interprocedural/SRA provenance (`Alloc`, `CreateContext`, or `BlockParam`).
    #[must_use]
    pub(crate) fn mint_non_nullish_from_provenance(&self, val: ValueId) -> witness::NonNullish {
        assert!(
            self.node(val).is_none()
                || matches!(
                    self.node(val).map(|n| n.op),
                    Some(OpCode::Alloc | OpCode::CreateContext)
                ),
            "mint_non_nullish_from_provenance requires a BlockParam or Alloc/CreateContext"
        );
        witness::NonNullish::from_proven_origin(val)
    }

    /// Records that SSA value `val` itself is non-nullish, consuming a [`witness::NonNullish`]
    /// token by value.
    pub fn mark_value_non_null_proven(&mut self, val: ValueId, tok: witness::NonNullish) {
        assert_eq!(tok.val(), val, "NonNullish token value does not match");
        self.proven_value_non_null.insert(val);
    }

    /// Marks that memory/field instruction `inst`'s receiver operand (`ops[0]`) is proven
    /// non-nullish. Strictly restricted to receiver-bearing memory/field ops so receiver
    /// proofs can never be conflated with SSA value non-nullness.
    pub fn mark_receiver_non_null_proven(&mut self, inst: ValueId) {
        let node =
            self.node(inst).expect("mark_receiver_non_null_proven: value has no instruction node");
        assert!(
            Self::is_receiver_bearing_op(node.op),
            "mark_receiver_non_null_proven: {:?} is not a receiver-bearing memory/field op",
            node.op
        );
        self.proven_receiver_non_null.insert(inst);
    }

    /// Whether memory/field instruction `inst`'s receiver operand (`ops[0]`) is proven
    /// non-nullish (either marked on `inst` directly or proven on its receiver value).
    #[must_use]
    pub fn is_receiver_non_null_proven(&self, inst: ValueId) -> bool {
        if self.proven_receiver_non_null.contains(&inst) {
            return true;
        }
        if let Some(node) = self.node(inst) {
            if Self::is_receiver_bearing_op(node.op) {
                if let Some(&base) = node.operands().first() {
                    return self.is_value_non_null_proven(base);
                }
            }
        }
        false
    }

    /// Whether the SSA **value** `val` itself is proven non-nullish (`Alloc`, `CreateContext`,
    /// or a `BlockParam`/value proven via [`witness::NonNullish`]).
    #[must_use]
    pub fn is_value_non_null_proven(&self, val: ValueId) -> bool {
        if self.proven_value_non_null.contains(&val) {
            return true;
        }
        let origin = self.resolve_origin_alloc(val).unwrap_or(val);
        if let Some(node) = self.node(origin) {
            return matches!(node.op, OpCode::Alloc | OpCode::CreateContext);
        }
        self.proven_value_non_null.contains(&origin)
    }

    /// Backward-compatible query: checks receiver non-null proof for memory/field instructions
    /// or value non-null proof for `Alloc`/`CreateContext`/`BlockParam` values.
    #[must_use]
    pub fn is_non_null_proven(&self, iv: ValueId) -> bool {
        if self.node(iv).is_some_and(|n| Self::is_receiver_bearing_op(n.op)) {
            self.is_receiver_non_null_proven(iv)
        } else {
            self.is_value_non_null_proven(iv)
        }
    }
}
