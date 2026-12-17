//! Read-only SSA value/block queries, callee/frame/loop metadata, and escape/shape
//! provenance accessors for [`IrFunction`] (`boajit::jit::ir::queries_and_metadata`).

use super::*;

impl IrFunction {
    /// Registers a return frame metadata record for a call site.
    pub fn add_return_frame(&mut self, frame: ReturnFrame) {
        if let Some(existing) =
            self.return_frames.iter_mut().find(|f| f.call_site == frame.call_site)
        {
            *existing = frame;
        } else {
            self.return_frames.push(frame);
        }
    }

    /// Returns all return frame metadata records registered on this function.
    #[must_use]
    pub fn return_frames(&self) -> &[ReturnFrame] {
        &self.return_frames
    }

    /// Returns the return frame record for a specific call site value, if registered.
    #[must_use]
    pub fn return_frame_for_site(&self, site: ValueId) -> Option<&ReturnFrame> {
        self.return_frames.iter().find(|f| f.call_site == site)
    }

    /// Sets the deopt return address for a specific call site's return frame.
    pub fn set_deopt_return_address(&mut self, site: ValueId, addr: u64) {
        if let Some(frame) = self.return_frames.iter_mut().find(|f| f.call_site == site) {
            frame.deopt_return_address = Some(addr);
        }
    }

    pub fn add_loop_header(&mut self, block: BlockId) -> LoopId {
        let loop_id =
            LoopId(u32::try_from(self.loop_headers.len()).expect("loop count exceeds u32"));
        self.loop_headers.push(LoopHeader { loop_id, block });
        loop_id
    }

    pub fn loop_headers(&self) -> &[LoopHeader] {
        &self.loop_headers
    }

    pub fn retain_loop_headers(&mut self, active: &HashSet<BlockId>) {
        self.loop_headers.retain(|lh| active.contains(&lh.block));
    }

    pub fn set_self_callee_id(&mut self, callee_id: CalleeId) {
        self.self_callee_id = Some(callee_id);
    }

    pub fn self_callee_id(&self) -> Option<CalleeId> {
        self.self_callee_id
    }

    #[must_use]
    #[inline]
    pub(crate) fn value_count(&self) -> usize {
        self.values.len()
    }

    /// Returns the immediate carried by a `ConstI32`/`ConstF64` value, or `None` if
    /// `value` is not a constant node. Read straight off the node's
    /// [`Operands`] payload (M-types #2); a constant node structurally carries its
    /// immediate, so this can never observe a const node with a missing value.
    #[must_use]
    pub fn const_value(&self, value: ValueId) -> Option<ConstValue> {
        let node = self.node(value)?;
        match &node.operands {
            Operands::ConstI32(v) if node.ty == IrType::I32 => Some(ConstValue::I32(*v)),
            Operands::ConstF64(v) if node.ty == IrType::F64 => Some(ConstValue::F64(*v)),
            _ => None,
        }
    }

    /// Returns the static heap/string pointer carried by an [`Operands::ConstPtr`] node,
    /// or `None` for any numeric/non-pointer node.
    #[must_use]
    pub fn const_ptr(&self, value: ValueId) -> Option<u64> {
        match self.node(value).map(|node| &node.operands) {
            Some(Operands::ConstPtr(ptr)) => Some(*ptr),
            _ => None,
        }
    }

    /// Returns the shape-IC metadata for a [`OpCode::GetField`] node, or `None` if
    /// `value` is not a `GetField` node. The backend reads this to emit the shape
    /// guard (compare `shape_id`) and the direct slot read (at `slot_index`). Read
    /// straight off the node's [`Operands::GetField`] payload (M-types #2).
    #[must_use]
    pub fn field_meta(&self, value: ValueId) -> Option<FieldMeta> {
        match self.node(value).map(|node| &node.operands) {
            Some(Operands::GetField { meta, .. }) | Some(Operands::SetField { meta, .. }) => {
                Some(meta.clone())
            }
            _ => None,
        }
    }

    /// Returns the shape id recorded for an [`OpCode::Alloc`] node, defaulting to
    /// `0` (the reserved array shape) when no object shape was attached. The backend
    /// emits this as the third argument to the `boajit_rt_alloc` runtime call.
    /// Traces `val` backwards through dominating block parameters and SSA edges
    /// to find the unique `Alloc` instruction that created this heap object/array.
    #[must_use]
    pub fn resolve_origin_alloc(&self, val: ValueId) -> Option<ValueId> {
        if let Some(node) = self.node(val) {
            return (node.op == OpCode::Alloc || node.op == OpCode::CreateContext).then_some(val);
        }
        let mut curr = val;
        let mut visited = rustc_hash::FxHashSet::default();
        loop {
            if !visited.insert(curr) {
                return None;
            }
            if let Some(node) = self.node(curr) {
                if node.op == OpCode::Alloc || node.op == OpCode::CreateContext {
                    return Some(curr);
                }
                return None;
            }
            let b_id = self.param_block(curr)?;
            let pos = self.block(b_id).params.iter().position(|&p| p == curr)?;
            let mut incoming = Vec::new();
            for pred_b in self.blocks() {
                let mut check = |target: BlockId, args: &[ValueId]| {
                    if target == b_id && pos < args.len() {
                        incoming.push(args[pos]);
                    }
                };
                match &pred_b.term {
                    Terminator::Jump { target, args } => check(*target, args),
                    Terminator::Brif { then_block, then_args, else_block, else_args, .. } => {
                        check(*then_block, then_args);
                        check(*else_block, else_args);
                    }
                    _ => {}
                }
            }
            let non_self: Vec<ValueId> = incoming.into_iter().filter(|&v| v != curr).collect();
            if !non_self.is_empty() && non_self.iter().all(|&v| v == non_self[0]) {
                curr = non_self[0];
            } else {
                return None;
            }
        }
    }

    #[must_use]
    pub fn alloc_shape_id(&self, value: ValueId) -> Option<ShapeId> {
        let actual_val = self.resolve_origin_alloc(value)?;
        match self.node(actual_val).map(|node| &node.operands) {
            Some(Operands::Alloc { shape_id, .. }) => Some(*shape_id),
            _ => None,
        }
    }

    /// Returns the [`CalleeRef`] metadata for a [`OpCode::CallDirect`] node, or
    /// `None` if `value` is not a `CallDirect`. The backend reads this to resolve
    /// the callee entry point and emit the call sequence.
    #[must_use]
    pub fn callee_ref(&self, value: ValueId) -> Option<&CalleeRef> {
        match self.node(value).map(|node| &node.operands) {
            Some(Operands::Call { callee, .. }) => Some(callee),
            _ => None,
        }
    }

    /// Returns the native entry address for `callee_id`, or `None` if it has not
    /// been set (meaning the callee body-unit has not been compiled + published
    /// yet). The backend reads this at `CallDirect` emit time (M-CALLS P1).
    #[must_use]
    pub fn callee_entry_addr(&self, callee_id: CalleeId) -> Option<u64> {
        self.callee_entry_addrs.get(&callee_id).copied()
    }

    /// Registers the native entry address for a callee body-unit. Called by the
    /// compilation driver after compiling + publishing the callee. The backend
    /// reads it via [`callee_entry_addr`](Self::callee_entry_addr) at emit time.
    pub fn set_callee_entry_addr(&mut self, callee_id: CalleeId, addr: u64) {
        self.callee_entry_addrs.insert(callee_id, addr);
    }

    pub fn mark_callee_infallible(&mut self, callee_id: CalleeId) {
        self.infallible_callees.insert(callee_id);
    }

    #[must_use]
    pub fn is_callee_infallible(&self, callee_id: CalleeId) -> bool {
        self.infallible_callees.contains(&callee_id)
    }

    /// Marks whether this internal callee receives a trailing `call_depth: i32` register param.
    pub fn set_uses_reg_call_depth(&mut self, enabled: bool) {
        self.uses_reg_call_depth = enabled;
    }

    /// Returns `true` if this internal callee receives a trailing `call_depth: i32` register param.
    #[must_use]
    pub fn uses_reg_call_depth(&self) -> bool {
        self.uses_reg_call_depth
    }

    /// Marks whether this internal callee returns a single `i64` register (omitting `fp`).
    pub fn set_uses_single_i64_ret(&mut self, enabled: bool) {
        self.uses_single_i64_ret = enabled;
    }

    /// Returns `true` if this internal callee returns a single `i64` register (omitting `fp`).
    #[must_use]
    pub fn uses_single_i64_ret(&self) -> bool {
        self.uses_single_i64_ret
    }

    /// Records `callee_id` as accepting a trailing `call_depth: i32` register argument.
    pub fn mark_callee_reg_call_depth(&mut self, callee_id: CalleeId) {
        self.reg_call_depth_callees.insert(callee_id);
    }

    /// Returns `true` if `callee_id` accepts a trailing `call_depth: i32` register argument.
    #[must_use]
    pub fn is_callee_reg_call_depth(&self, callee_id: CalleeId) -> bool {
        self.reg_call_depth_callees.contains(&callee_id)
    }

    /// Records `callee_id` as returning a single `i64` register (omitting `fp`).
    pub fn mark_callee_single_i64_ret(&mut self, callee_id: CalleeId) {
        self.single_i64_ret_callees.insert(callee_id);
    }

    /// Returns `true` if `callee_id` returns a single `i64` register (omitting `fp`).
    #[must_use]
    pub fn is_callee_single_i64_ret(&self, callee_id: CalleeId) -> bool {
        self.single_i64_ret_callees.contains(&callee_id)
    }

    /// Returns `true` if any entry parameter may carry a heap object/pointer value (`Val`/`Ptr`),
    /// as opposed to pure scalar (`I32`/`F64`/`Bool`) parameters.
    #[must_use]
    pub fn has_heap_entry_params(&self) -> bool {
        self.block(self.entry)
            .params
            .iter()
            .any(|&p| matches!(self.value_type(p), IrType::Val | IrType::Ptr(_)))
    }

    pub fn set_mem_bounds_len(&mut self, value: ValueId, new_len: ValueId) {
        if let Some(node) = self.node_mut(value) {
            match &mut node.operands {
                Operands::Load { len, .. }
                | Operands::Store { len, .. }
                | Operands::LoadRaw { len, .. }
                | Operands::StoreRaw { len, .. } => *len = new_len,
                _ => {}
            }
        }
    }

    /// Returns the bounds-check length recorded for an [`OpCode::Load`] node, or
    /// `None` if `value` is not a `Load` (M-types #1). The SMT verifier (M4.4)
    /// reads this to recover the exact array length the `Load`'s index was checked
    /// against when discharging its bounds obligation, rather than guessing it from
    /// the surrounding IR. Every `Load` records its length in
    /// [`build_load`](Self::build_load), so this is `Some` for any `Load`.
    #[must_use]
    pub fn load_len(&self, value: ValueId) -> Option<ValueId> {
        self.node(value).and_then(|node| node.operands.load_len())
    }

    #[must_use]
    pub fn load_raw_kind(&self, value: ValueId) -> Option<crate::value::TypedArrayKind> {
        match self.node(value).map(|node| &node.operands) {
            Some(Operands::LoadRaw { kind, .. }) => Some(*kind),
            _ => None,
        }
    }

    #[must_use]
    pub fn store_raw_kind(&self, value: ValueId) -> Option<crate::value::TypedArrayKind> {
        match self.node(value).map(|node| &node.operands) {
            Some(Operands::StoreRaw { kind, .. }) => Some(*kind),
            _ => None,
        }
    }

    #[must_use]
    pub fn load_raw_elem_size(&self, value: ValueId) -> Option<u8> {
        self.load_raw_kind(value).map(crate::value::TypedArrayKind::elem_size_u8)
    }

    #[must_use]
    pub fn store_raw_elem_size(&self, value: ValueId) -> Option<u8> {
        self.store_raw_kind(value).map(crate::value::TypedArrayKind::elem_size_u8)
    }

    #[must_use]
    pub fn bounds_len(&self, value: ValueId) -> Option<ValueId> {
        self.node(value).and_then(|node| {
            node.operands.load_len().or_else(|| node.operands.store_len()).or_else(|| {
                let base = match node.op {
                    OpCode::Load | OpCode::LoadRaw => node.operands().first().copied(),
                    OpCode::Store | OpCode::StoreRaw => node.operands().first().copied(),
                    _ => None,
                }?;
                let origin = self.resolve_origin_alloc(base).unwrap_or(base);
                if let Some(alloc_node) = self.node(origin) {
                    if alloc_node.op == OpCode::Alloc && !alloc_node.operands().is_empty() {
                        return Some(alloc_node.operands()[0]);
                    }
                }
                None
            })
        })
    }

    /// Returns the type of an SSA value if valid, or `None` if `value` is out of bounds.
    #[must_use]
    pub fn try_value_type(&self, value: ValueId) -> Option<IrType> {
        match self.values.get(value.0 as usize)? {
            ValueDef::Inst(node) => Some(node.ty),
            ValueDef::Param { ty, .. } => Some(*ty),
        }
    }

    /// Returns the type of an SSA value (instruction result or block parameter).
    ///
    /// # Panics
    /// Panics if `value` is not a valid value id.
    #[must_use]
    pub fn value_type(&self, value: ValueId) -> IrType {
        self.try_value_type(value).expect("invalid value id")
    }

    /// Returns the instruction defining `value`, or `None` if it is a block parameter.
    ///
    /// # Panics
    /// Panics if `value` is not a valid value id.
    #[must_use]
    pub fn node(&self, value: ValueId) -> Option<&Node> {
        match &self.values[value.0 as usize] {
            ValueDef::Inst(node) => Some(node),
            ValueDef::Param { .. } => None,
        }
    }

    /// Returns a mutable reference to the instruction node defining `value`, or `None` if it is a block parameter.
    #[must_use]
    pub fn node_mut(&mut self, value: ValueId) -> Option<&mut Node> {
        match &mut self.values[value.0 as usize] {
            ValueDef::Inst(node) => Some(node),
            ValueDef::Param { .. } => None,
        }
    }

    /// Returns the block owning `value` if it is a block parameter, else `None`.
    ///
    /// # Panics
    /// Panics if `value` is not a valid value id.
    #[must_use]
    pub fn param_block(&self, value: ValueId) -> Option<BlockId> {
        match &self.values[value.0 as usize] {
            ValueDef::Param { block, .. } => Some(*block),
            ValueDef::Inst(_) => None,
        }
    }

    /// Returns a block by id.
    ///
    /// # Panics
    /// Panics if `block` is not a valid block id.
    #[must_use]
    pub fn block(&self, block: BlockId) -> &Block {
        &self.blocks[block.0 as usize]
    }

    /// Returns all blocks in id order.
    #[must_use]
    pub fn blocks(&self) -> &[Block] {
        &self.blocks
    }

    /// Returns all recorded entry guards.
    #[must_use]
    pub fn entry_guards(&self) -> &[EntryGuard] {
        &self.entry_guards
    }

    /// Marks an allocation as proven non-escaping (suitable for native stack allocation).
    pub fn mark_alloc_non_escaping(&mut self, iv: ValueId) {
        self.non_escaping_allocs.insert(iv);
    }

    /// Whether an allocation is proven non-escaping.
    #[must_use]
    pub fn is_alloc_non_escaping(&self, iv: ValueId) -> bool {
        self.non_escaping_allocs.contains(&iv)
    }

    /// Returns the set of allocations proven non-escaping.
    #[must_use]
    pub fn non_escaping_allocs(&self) -> &HashSet<ValueId> {
        &self.non_escaping_allocs
    }

    /// Records a guaranteed non-null shape for a specialized entry parameter.
    pub fn set_entry_param_shape(&mut self, param: ValueId, shape: ShapeId) {
        self.entry_param_shapes.insert(param, shape);
    }

    /// Returns the map of specialized entry parameters to their guaranteed non-null shapes.
    #[must_use]
    pub fn entry_param_shapes(&self) -> &rustc_hash::FxHashMap<ValueId, ShapeId> {
        &self.entry_param_shapes
    }

    /// Adds a hoisted pre-header bounds guard to this function (deduplicated).
    pub fn add_preheader_bounds_guard(&mut self, guard: PreHeaderBoundsGuard) {
        if !self.preheader_bounds_guards.contains(&guard) {
            self.preheader_bounds_guards.push(guard);
        }
    }

    /// Returns the hoisted pre-header bounds guards for this function.
    #[must_use]
    pub fn preheader_bounds_guards(&self) -> &[PreHeaderBoundsGuard] {
        &self.preheader_bounds_guards
    }

    /// Retains only the pre-header bounds guards satisfying the predicate `f`.
    pub fn retain_preheader_bounds_guards<F>(&mut self, f: F)
    where
        F: FnMut(&PreHeaderBoundsGuard) -> bool,
    {
        self.preheader_bounds_guards.retain(f);
    }

    /// Removes all pre-header bounds guards associated with the given base value.
    pub fn remove_preheader_bounds_guards_for_base(&mut self, base: ValueId) {
        self.preheader_bounds_guards.retain(|g| g.base != base);
    }

    /// Remaps any pre-header bounds guard anchored on `from` to `to` (e.g. when blocks merge).
    pub fn remap_preheader_bounds_guard_block(&mut self, from: BlockId, to: BlockId) {
        for g in &mut self.preheader_bounds_guards {
            if g.preheader == from {
                g.preheader = to;
            }
        }
        let mut seen = HashSet::new();
        self.preheader_bounds_guards.retain(|g| seen.insert(g.clone()));
    }

    /// Removes a callee from the infallible set (e.g. when Tier-2 emission falls back to CNP).
    pub fn unmark_callee_infallible(&mut self, callee_id: CalleeId) {
        self.infallible_callees.remove(&callee_id);
    }

    /// Clears `bounds_proven` on a specific instruction (e.g. when its pre-header guard is invalidated).
    pub fn clear_bounds_proven(&mut self, inst: ValueId) {
        self.proven_inbounds.remove(&inst);
    }

    /// Mints a [`witness::SlotTypeProven`] token if `inst` produces a concrete non-`Val`
    /// scalar type from a non-holey, non-nullable slot.
    #[must_use]
    pub(crate) fn mint_slot_type_proven(
        &self,
        inst: ValueId,
        elem_ty: IrType,
        maybe_holey: bool,
        elem_nullable: bool,
    ) -> Option<witness::SlotTypeProven> {
        let node = self.node(inst)?;
        if node.ty == IrType::Val {
            return None;
        }
        witness::SlotTypeProven::try_from_proven_slot(inst, elem_ty, maybe_holey, elem_nullable)
    }

    /// Marks `inst` as slot-type-proven by consuming an unforgeable [`witness::SlotTypeProven`]
    /// token. Rejects `IrType::Val` nodes unconditionally.
    pub fn mark_type_proven(&mut self, inst: ValueId, tok: witness::SlotTypeProven) {
        assert_eq!(tok.inst(), inst, "SlotTypeProven token instruction does not match");
        let node = self.node(inst).expect("mark_type_proven: value has no instruction node");
        assert_ne!(
            node.ty,
            IrType::Val,
            "mark_type_proven: boxed IrType::Val loads may never elide runtime tag checks"
        );
        self.proven_types.insert(inst);
    }

    #[must_use]
    pub fn is_type_proven(&self, inst: ValueId) -> bool {
        self.proven_types.contains(&inst)
    }

    /// Revokes `type_proven` on `inst` when escape/alias analysis cannot prove homogeneous slots.
    pub fn clear_type_proven(&mut self, inst: ValueId) {
        self.proven_types.remove(&inst);
    }

    /// Builds a bounds-checked [`OpCode::Load`] of result type `ty` from `base` at
    /// `idx`, consuming an [`InBounds`](witness::InBounds) token BY VALUE (IC-D).
    ///
    /// The token is validated against the access: its base provenance and index must
    /// match, and its epoch must equal the current [`live_epoch`](Self::live_epoch)
    /// (i.e. no intervening write/GC invalidated it). Because the token is moved in,
    /// it cannot be reused for a second access. There is no way to build a `Load`
    /// without a token: the memory op-code is rejected by
    /// [`push_inst`](Self::push_inst) and tokens are unforgeable (see [`witness`]).
    ///
    /// # Panics
    /// Panics if `block` is invalid, or if the token does not authorize this access
    /// (base/index mismatch or stale epoch).
    pub fn build_load(
        &mut self,
        block: BlockId,
        base: ValueId,
        idx: ValueId,
        ty: IrType,
        tok: witness::InBounds,
    ) -> ValueId {
        self.check_inbounds(&tok, base, idx);
        // Record the exact length the index was checked against (from the token,
        // BEFORE it is consumed) so the SMT verifier can recover it precisely
        // instead of scanning the IR for the const preceding the Load (M-types #1).
        let len = tok.len();
        // Fold the checked length onto the node (Operands::Load) rather than a
        // side-table: `len` is non-SSA metadata excluded from `operands()`, so
        // liveness/stackmaps are byte-identical to threading only [base, idx].
        self.insert_inst(block, OpCode::Load, Operands::Load { addr: [base, idx], len }, ty)
    }

    /// Builds a bounds-checked [`OpCode::Store`] of `value` into `base` at `idx`,
    /// consuming an [`InBounds`](witness::InBounds) token BY VALUE (IC-D). Validates
    /// the token exactly like [`build_load`](Self::build_load). The store itself has
    /// effect `WritesMem`, so it bumps the memory epoch, invalidating any other
    /// outstanding tokens. Returns the SSA value of the store node (typed as the
    /// stored value's type).
    ///
    /// # Panics
    /// Panics if `block` is invalid, or if the token does not authorize this access.
    pub fn build_store(
        &mut self,
        block: BlockId,
        base: ValueId,
        idx: ValueId,
        value: ValueId,
        tok: witness::InBounds,
    ) -> ValueId {
        self.check_inbounds(&tok, base, idx);
        let len = tok.len();
        let ty = self.value_type(value);
        self.insert_inst(
            block,
            OpCode::Store,
            Operands::Store { addr_val: [base, idx, value], len },
            ty,
        )
    }

    /// Builds a shape-guarded [`OpCode::GetField`] of result type `ty` from `base`,
    /// consuming a [`ShapeGuard<S>`](witness::ShapeGuard) token BY VALUE (IC-D). The
    /// guard's base must match and its epoch must be live. Moved in, so single-use.
    ///
    /// `meta` carries the speculated shape identity and the fixed slot index the
    /// backend must use to emit the shape guard and the direct slot read (M4.3).
    /// Because `meta` is folded onto the node's [`Operands::GetField`] payload as a
    /// **required** field (M-types #2), a `GetField` node without its shape-IC data
    /// is unrepresentable — omitting `meta` is a compile error, not a runtime
    /// `UnsupportedShape`:
    ///
    /// ```compile_fail
    /// # use cit_js::jit::ir::{IrFunction, Operands};
    /// let mut f = IrFunction::new();
    /// let e = f.entry();
    /// let base = f.push_const_i32(e, 0);
    /// // `GetField` structurally requires its shape-IC `meta`; omitting it
    /// // does not compile.
    /// let _ = Operands::GetField { base: [base] };
    /// ```
    ///
    /// # Panics
    /// Panics if `block` is invalid, or if the guard does not authorize this access
    /// (base mismatch or stale epoch).
    pub fn build_shape_load<S>(
        &mut self,
        block: BlockId,
        base: ValueId,
        ty: IrType,
        guard: witness::ShapeGuard<S>,
        meta: FieldMeta,
    ) -> ValueId {
        assert_eq!(guard.base(), base, "ShapeGuard base does not match the access base");
        assert_eq!(
            guard.epoch(),
            self.live_epoch(),
            "ShapeGuard is stale (memory was written or GC ran since it was minted)"
        );
        self.insert_inst(block, OpCode::GetField, Operands::GetField { base: [base], meta }, ty)
    }

    /// Fused "discharge-and-use" builder for a bounds-checked [`OpCode::Load`]: mints an
    /// [`InBounds`](witness::InBounds) witness for `base[idx]` (proven `< len`) at the
    /// current [`live_epoch`](Self::live_epoch) via `mint_inbounds`
    /// and immediately consumes it in [`build_load`](Self::build_load).
    ///
    /// This is the safe public entry point when the bounds check is discharged at the
    /// same site as the access (the case M1d lowers): the freshly minted token never
    /// escapes this call, so it can be neither reused nor fabricated by a caller. The
    /// bare-token [`build_load`](Self::build_load) remains available for the split
    /// discharge/use pattern; the minting wrappers themselves are `pub(crate)` (IC-D:
    /// only in-crate code may mint a token).
    ///
    /// # Panics
    /// Panics if `block` is not a valid block id (the freshly minted token always
    /// authorizes the access it was minted for).
    pub fn build_checked_load(
        &mut self,
        block: BlockId,
        base: ValueId,
        idx: ValueId,
        len: ValueId,
        ty: IrType,
    ) -> ValueId {
        let tok = self.mint_inbounds(base, idx, len);
        self.build_load(block, base, idx, ty, tok)
    }

    /// Fused "discharge-and-use" builder for a shape-guarded [`OpCode::GetField`]: mints
    /// a [`ShapeGuard<S>`](witness::ShapeGuard) for `base` via
    /// `mint_shape_guard` and immediately consumes it in
    /// [`build_shape_load`](Self::build_shape_load). See
    /// [`build_checked_load`](Self::build_checked_load) for the token-safety rationale.
    ///
    /// # Panics
    /// Panics if `block` is not a valid block id.
    pub fn build_guarded_field_load<S>(
        &mut self,
        block: BlockId,
        base: ValueId,
        ty: IrType,
        meta: FieldMeta,
    ) -> ValueId {
        let guard = self.mint_shape_guard::<S>(base);
        self.build_shape_load(block, base, ty, guard, meta)
    }

    pub fn build_checked_store(
        &mut self,
        block: BlockId,
        base: ValueId,
        idx: ValueId,
        val: ValueId,
        len: ValueId,
    ) -> ValueId {
        let tok = self.mint_inbounds(base, idx, len);
        self.build_store(block, base, idx, val, tok)
    }

    pub fn build_load_raw(
        &mut self,
        block: BlockId,
        base: ValueId,
        idx: ValueId,
        ty: IrType,
        kind: crate::value::TypedArrayKind,
        tok: witness::InBounds,
    ) -> ValueId {
        self.check_inbounds(&tok, base, idx);
        let len = tok.len();
        self.insert_inst(
            block,
            OpCode::LoadRaw,
            Operands::LoadRaw { addr: [base, idx], len, kind },
            ty,
        )
    }

    pub fn build_store_raw(
        &mut self,
        block: BlockId,
        base: ValueId,
        idx: ValueId,
        value: ValueId,
        kind: crate::value::TypedArrayKind,
        tok: witness::InBounds,
    ) -> ValueId {
        self.check_inbounds(&tok, base, idx);
        let len = tok.len();
        let ty = self.value_type(value);
        self.insert_inst(
            block,
            OpCode::StoreRaw,
            Operands::StoreRaw { addr_val: [base, idx, value], len, kind },
            ty,
        )
    }

    pub fn build_checked_load_raw(
        &mut self,
        block: BlockId,
        base: ValueId,
        idx: ValueId,
        len: ValueId,
        ty: IrType,
        kind: crate::value::TypedArrayKind,
    ) -> ValueId {
        let tok = self.mint_inbounds(base, idx, len);
        self.build_load_raw(block, base, idx, ty, kind, tok)
    }

    pub fn build_checked_store_raw(
        &mut self,
        block: BlockId,
        base: ValueId,
        idx: ValueId,
        value: ValueId,
        len: ValueId,
        kind: crate::value::TypedArrayKind,
    ) -> ValueId {
        let tok = self.mint_inbounds(base, idx, len);
        self.build_store_raw(block, base, idx, value, kind, tok)
    }

    pub fn build_guarded_field_store<S>(
        &mut self,
        block: BlockId,
        base: ValueId,
        val: ValueId,
        meta: FieldMeta,
    ) -> ValueId {
        let guard = self.mint_shape_guard::<S>(base);
        assert_eq!(guard.base(), base);
        assert_eq!(guard.epoch(), self.live_epoch());
        self.insert_inst(
            block,
            OpCode::SetField,
            Operands::SetField { addr: [base, val], meta },
            self.value_type(val),
        )
    }

    pub fn build_create_context(&mut self, block: BlockId, count: ValueId) -> ValueId {
        self.insert_inst(block, OpCode::CreateContext, Operands::Unary([count]), IrType::Val)
    }

    pub fn build_load_context_slot(
        &mut self,
        block: BlockId,
        ctx: ValueId,
        slot: ValueId,
    ) -> ValueId {
        self.build_load_context_slot_typed(block, ctx, slot, IrType::Val)
    }

    pub fn build_load_context_slot_typed(
        &mut self,
        block: BlockId,
        ctx: ValueId,
        slot: ValueId,
        ty: IrType,
    ) -> ValueId {
        self.insert_inst(block, OpCode::LoadContextSlot, Operands::Binary([ctx, slot]), ty)
    }

    pub fn build_store_context_slot(
        &mut self,
        block: BlockId,
        ctx: ValueId,
        slot: ValueId,
        val: ValueId,
    ) -> ValueId {
        let ty = self.value_type(val);
        self.insert_inst(block, OpCode::StoreContextSlot, Operands::Ternary([ctx, slot, val]), ty)
    }

    /// Validates an [`InBounds`](witness::InBounds) token against a concrete access.
    fn check_inbounds(&self, tok: &witness::InBounds, base: ValueId, idx: ValueId) {
        assert_eq!(
            tok.base(),
            base,
            "InBounds token base provenance does not match the access base"
        );
        assert_eq!(tok.idx(), idx, "InBounds token index does not match the access index");
        assert_eq!(
            tok.epoch(),
            self.live_epoch(),
            "InBounds token is stale (memory was written or GC ran since it was minted)"
        );
        // Fast-path invariant: bounds-check index and length are 32-bit integers.
        assert_eq!(self.value_type(tok.idx()), IrType::I32, "InBounds index must be an i32 value");
        assert_eq!(self.value_type(tok.len()), IrType::I32, "InBounds length must be an i32 value");
    }

    /// The SINGLE trusted runtime→type-level effect bridge (IC-C / review item G):
    /// the ONLY place a runtime [`Effect`] is turned into a type-level
    /// [`effect::Typed`] marker. Everywhere else the marker flows through generics and
    /// is checked by the compiler. The `match` is exhaustive over [`Effect`], so
    /// adding a new level (e.g. a `MayDeopt`) fails to compile until handled here.
    ///
    /// Returns `Some(value)` iff the op is eliminable-when-unused, i.e. its effect is
    /// `<= ReadsMem` (no observable write). Only the `Pure`/`ReadsMem` arms can call
    /// [`effect::eliminable_if_unused`]; writing `WritesMem`/`MayGC` into it would be
    /// rejected by its `E: AtMost<ReadsMem>` bound at compile time.
    pub(super) fn classify_effect(eff: Effect, value: ValueId) -> Option<ValueId> {
        match eff {
            Effect::Pure => {
                Some(effect::eliminable_if_unused(effect::Typed::<effect::Pure>::new(value)))
            }
            Effect::ReadsMem => {
                Some(effect::eliminable_if_unused(effect::Typed::<effect::ReadsMem>::new(value)))
            }
            // WritesMem / MayGC are not eliminable — and cannot even be passed to
            // `eliminable_if_unused` (no `AtMost<ReadsMem>` impl): compile-enforced.
            Effect::WritesMem | Effect::MayGC => None,
        }
    }

    /// SSA values of instructions that are eliminable-when-unused (effect `<= ReadsMem`).
    ///
    /// A real consumer of the type-level effect lattice: each instruction's runtime
    /// effect is routed through the trusted bridge `classify_effect`,
    /// whose type bound guarantees only side-effect-free-enough ops are collected.
    #[must_use]
    pub fn eliminable_pure_values(&self) -> Vec<ValueId> {
        let mut out = Vec::new();
        for block in &self.blocks {
            for &v in &block.insts {
                if let Some(node) = self.node(v) {
                    if let Some(elig) = Self::classify_effect(effect_of(node.op), v) {
                        out.push(elig);
                    }
                }
            }
        }
        out
    }

    pub fn get_or_create_const_i32(&mut self, val: i32) -> ValueId {
        if let Some(&cached) = self.const_i32_map.get(&val) {
            return cached;
        }
        let entry = self.entry;
        for &inst in &self.blocks[entry.0 as usize].insts {
            if let Some(ConstValue::I32(v)) = self.const_value(inst) {
                self.const_i32_map.entry(v).or_insert(inst);
                if v == val {
                    return inst;
                }
            }
        }
        let id = self.alloc_value(ValueDef::Inst(Node {
            op: OpCode::ConstI32,
            operands: Operands::ConstI32(val),
            ty: IrType::I32,
        }));
        self.blocks[entry.0 as usize].insts.insert(0, id);
        self.const_i32_map.insert(val, id);
        id
    }

    pub fn get_or_create_const_f64(&mut self, val: f64) -> ValueId {
        let bits = val.to_bits();
        if let Some(&cached) = self.const_f64_map.get(&bits) {
            return cached;
        }
        let entry = self.entry;
        for &inst in &self.blocks[entry.0 as usize].insts {
            if let Some(ConstValue::F64(v)) = self.const_value(inst) {
                self.const_f64_map.entry(v.to_bits()).or_insert(inst);
                if v.to_bits() == bits {
                    return inst;
                }
            }
        }
        let id = self.alloc_value(ValueDef::Inst(Node {
            op: OpCode::ConstF64,
            operands: Operands::ConstF64(val),
            ty: IrType::F64,
        }));
        self.blocks[entry.0 as usize].insts.insert(0, id);
        self.const_f64_map.insert(bits, id);
        id
    }

    pub fn replace_node_operand(&mut self, inst: ValueId, old_op: ValueId, new_op: ValueId) {
        if let ValueDef::Inst(node) = &mut self.values[inst.0 as usize] {
            node.operands.rewrite_operand(old_op, new_op);
        }
    }

    pub fn get_or_create_const_undefined(&mut self) -> ValueId {
        let entry = self.entry;
        for &inst in &self.blocks[entry.0 as usize].insts {
            if matches!(self.node(inst).map(|n| n.op), Some(OpCode::ConstUndefined)) {
                return inst;
            }
        }
        let id = self.alloc_value(ValueDef::Inst(Node {
            op: OpCode::ConstUndefined,
            operands: Operands::Nullary,
            ty: IrType::Val,
        }));
        self.blocks[entry.0 as usize].insts.insert(0, id);
        id
    }

    pub fn get_or_create_const_null(&mut self) -> ValueId {
        let entry = self.entry;
        for &inst in &self.blocks[entry.0 as usize].insts {
            if matches!(self.node(inst).map(|n| n.op), Some(OpCode::ConstNull)) {
                return inst;
            }
        }
        let id = self.alloc_value(ValueDef::Inst(Node {
            op: OpCode::ConstNull,
            operands: Operands::Nullary,
            ty: IrType::Val,
        }));
        self.blocks[entry.0 as usize].insts.insert(0, id);
        id
    }

    pub(super) fn alloc_value(&mut self, def: ValueDef) -> ValueId {
        let id = ValueId(u32::try_from(self.values.len()).expect("value count exceeds u32"));
        self.values.push(def);
        id
    }

    pub fn mark_transactional_shadow_param(&mut self, param: ValueId) {
        self.transactional_shadow_params.insert(param);
    }

    #[must_use]
    pub fn is_transactional_shadow_param(&self, param: ValueId) -> bool {
        self.transactional_shadow_params.contains(&param)
    }

    pub fn block_mut(&mut self, block: BlockId) -> &mut Block {
        if block == self.entry {
            self.const_i32_map.clear();
            self.const_f64_map.clear();
        }
        &mut self.blocks[block.0 as usize]
    }
}
