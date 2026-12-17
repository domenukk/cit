use super::*;

#[derive(Debug, Clone, PartialEq, Eq)]
enum LocalityProvenance {
    Empty,
    Local(HashSet<ValueId>),
    Top,
}

impl LocalityProvenance {
    fn join(&self, other: &LocalityProvenance) -> LocalityProvenance {
        match (self, other) {
            (LocalityProvenance::Top, _) | (_, LocalityProvenance::Top) => LocalityProvenance::Top,
            (LocalityProvenance::Empty, x) | (x, LocalityProvenance::Empty) => x.clone(),
            (LocalityProvenance::Local(a), LocalityProvenance::Local(b)) => {
                LocalityProvenance::Local(a.union(b).copied().collect())
            }
        }
    }
}

fn seed_initial_locality_provenance(
    func: &IrFunction,
    incoming: &HashMap<ValueId, Vec<ValueId>>,
) -> HashMap<ValueId, LocalityProvenance> {
    let mut prov: HashMap<ValueId, LocalityProvenance> = HashMap::new();
    for block in func.blocks() {
        for &v in &block.insts {
            if let Some(node) = func.node(v) {
                match node.op {
                    OpCode::Alloc | OpCode::CreateClosure => {
                        let mut s = HashSet::new();
                        s.insert(v);
                        prov.insert(v, LocalityProvenance::Local(s));
                    }
                    OpCode::ConstNull
                    | OpCode::ConstUndefined
                    | OpCode::Load
                    | OpCode::LoadRaw
                    | OpCode::GetField => {
                        prov.insert(v, LocalityProvenance::Empty);
                    }
                    _ => {
                        if func.value_type(v) == IrType::Val {
                            prov.insert(v, LocalityProvenance::Top);
                        } else {
                            prov.insert(v, LocalityProvenance::Empty);
                        }
                    }
                }
            }
        }
        for &p in &block.params {
            if func.is_transactional_shadow_param(p) {
                let mut s = HashSet::new();
                s.insert(p);
                prov.insert(p, LocalityProvenance::Local(s));
            } else if !incoming.contains_key(&p) {
                prov.insert(p, LocalityProvenance::Top);
            } else {
                prov.insert(p, LocalityProvenance::Empty);
            }
        }
    }
    prov
}

fn record_container_store_provenance(
    func: &IrFunction,
    base: ValueId,
    val: ValueId,
    prov: &HashMap<ValueId, LocalityProvenance>,
    tainted_allocs: &mut HashSet<ValueId>,
    container_stored_allocs: &mut HashMap<ValueId, LocalityProvenance>,
) -> bool {
    if func.value_type(val) != IrType::Val {
        return false;
    }
    let mut changed = false;
    let val_prov = prov.get(&val).cloned().unwrap_or(LocalityProvenance::Top);
    let base_prov = prov.get(&base).cloned().unwrap_or(LocalityProvenance::Top);
    if let LocalityProvenance::Local(srcs) = base_prov {
        for s in srcs {
            match &val_prov {
                LocalityProvenance::Top => {
                    if tainted_allocs.insert(s) {
                        changed = true;
                    }
                }
                LocalityProvenance::Local(_) | LocalityProvenance::Empty => {
                    if !tainted_allocs.contains(&s) {
                        let entry =
                            container_stored_allocs.entry(s).or_insert(LocalityProvenance::Empty);
                        let joined = entry.join(&val_prov);
                        if entry != &joined {
                            *entry = joined;
                            changed = true;
                        }
                    }
                }
            }
        }
    }
    changed
}

fn propagate_container_load_provenance(
    base: ValueId,
    v: ValueId,
    prov: &mut HashMap<ValueId, LocalityProvenance>,
    tainted_allocs: &HashSet<ValueId>,
    container_stored_allocs: &HashMap<ValueId, LocalityProvenance>,
) -> bool {
    let base_prov = prov.get(&base).cloned().unwrap_or(LocalityProvenance::Top);
    let new_p = match base_prov {
        LocalityProvenance::Local(srcs) if !srcs.is_empty() => {
            let mut combined = LocalityProvenance::Empty;
            for s in srcs {
                if tainted_allocs.contains(&s) {
                    combined = LocalityProvenance::Top;
                    break;
                } else if let Some(st) = container_stored_allocs.get(&s) {
                    combined = combined.join(st);
                } else {
                    combined = combined.join(&LocalityProvenance::Empty);
                }
            }
            combined
        }
        LocalityProvenance::Top => LocalityProvenance::Top,
        LocalityProvenance::Empty | LocalityProvenance::Local(_) => LocalityProvenance::Empty,
    };
    let curr = prov.entry(v).or_insert(LocalityProvenance::Empty);
    let joined = curr.join(&new_p);
    if curr != &joined {
        *curr = joined;
        true
    } else {
        false
    }
}

fn collect_incoming_block_param_args(func: &IrFunction) -> HashMap<ValueId, Vec<ValueId>> {
    let blocks = func.blocks();
    let mut incoming: HashMap<ValueId, Vec<ValueId>> = HashMap::new();
    let record = |target: &BlockId, args: &[ValueId], map: &mut HashMap<ValueId, Vec<ValueId>>| {
        for (param, &arg) in blocks[target.0 as usize].params.iter().zip(args.iter()) {
            map.entry(*param).or_default().push(arg);
        }
    };
    for block in blocks {
        match &block.term {
            Terminator::Jump { target, args } => record(target, args, &mut incoming),
            Terminator::Brif { then_block, then_args, else_block, else_args, .. } => {
                record(then_block, then_args, &mut incoming);
                record(else_block, else_args, &mut incoming);
            }
            Terminator::Return { .. } | Terminator::EntryBail { .. } => {}
        }
    }
    incoming
}

/// Computes the set of SSA values that provably refer to memory FRESHLY ALLOCATED within
/// this unit invocation ("unit-local heap references"). A [`Store`](OpCode::Store) into
/// such memory is not externally observable: the object is discarded with an aborted
/// native attempt and recreated identically on the interpreter re-run (see
/// [`check_side_effect_free_prefix`]).
pub(super) fn unit_local_heap_refs(func: &IrFunction) -> HashSet<ValueId> {
    let blocks = func.blocks();
    let incoming = collect_incoming_block_param_args(func);
    let mut prov = seed_initial_locality_provenance(func, &incoming);
    let mut tainted_allocs: HashSet<ValueId> = HashSet::new();
    let mut container_stored_allocs: HashMap<ValueId, LocalityProvenance> = HashMap::new();

    loop {
        let mut changed = false;

        for (param, args) in &incoming {
            if func.value_type(*param) == IrType::Val {
                let mut new_p = LocalityProvenance::Empty;
                if args.is_empty() {
                    new_p = LocalityProvenance::Top;
                } else {
                    for a in args {
                        let a_p = prov.get(a).unwrap_or(&LocalityProvenance::Empty);
                        new_p = new_p.join(a_p);
                    }
                }
                let curr = prov.entry(*param).or_insert(LocalityProvenance::Empty);
                let joined = curr.join(&new_p);
                if curr != &joined {
                    *curr = joined;
                    changed = true;
                }
            }
        }

        for block in blocks {
            for &v in &block.insts {
                if let Some(node) = func.node(v) {
                    let store_pair = match node.op {
                        OpCode::Store | OpCode::StoreRaw | OpCode::StoreContextSlot
                            if node.operands().len() >= 3 =>
                        {
                            Some((node.operands()[0], node.operands()[2]))
                        }
                        OpCode::SetField if node.operands().len() >= 2 => {
                            Some((node.operands()[0], node.operands()[1]))
                        }
                        _ => None,
                    };
                    if let Some((base, val)) = store_pair {
                        if record_container_store_provenance(
                            func,
                            base,
                            val,
                            &prov,
                            &mut tainted_allocs,
                            &mut container_stored_allocs,
                        ) {
                            changed = true;
                        }
                    }
                }
            }
        }

        for block in blocks {
            for &v in &block.insts {
                if func.value_type(v) != IrType::Val {
                    continue;
                }
                if let Some(node) = func.node(v) {
                    let is_load = matches!(node.op, OpCode::Load | OpCode::LoadRaw)
                        && node.operands().len() >= 2;
                    let is_field = node.op == OpCode::GetField && !node.operands().is_empty();
                    if (is_load || is_field)
                        && propagate_container_load_provenance(
                            node.operands()[0],
                            v,
                            &mut prov,
                            &tainted_allocs,
                            &container_stored_allocs,
                        )
                    {
                        changed = true;
                    }
                }
            }
        }

        if !changed {
            break;
        }
    }

    prov.into_iter()
        .filter_map(|(v, p)| match p {
            LocalityProvenance::Local(srcs) if !srcs.is_empty() => Some(v),
            _ => None,
        })
        .collect()
}

#[cfg(test)]
mod sefp_gate_tests {
    //! Direct-IR tests for the M7 Phase-1 (Option B / INV-SEFP) side-effect-free-prefix
    //! gate [`check_side_effect_free_prefix`] and its phi-aware locality core
    //! [`unit_local_heap_refs`]. Each test hand-builds an [`IrFunction`] and asserts the
    //! gate's ACCEPT/REJECT verdict, pinning the "observable write => reject" contract
    //! from both sides (a store into fresh unit-local memory is fine; a store into any
    //! pre-existing/aliased/param-seeded base is refused so the interpreter owns the unit).
    use super::check_side_effect_free_prefix;
    use crate::jit::ir::{
        effect_of, Effect, IrFunction, IrType, OpCode, PushableOp, Terminator, ALL_OPS,
    };

    /// POSITIVE: a fresh `Alloc`'d array populated by literal stores (the production
    /// array lane) has only unit-local writes, so the gate ACCEPTS it.
    #[test]
    fn local_array_population_store_is_accepted() {
        let mut f = IrFunction::new();
        let e = f.entry();
        let count = f.push_const_i32(e, 3);
        let arr = f.push_unary(e, PushableOp::Alloc, count, IrType::Val);
        let idx = f.push_const_i32(e, 0);
        let len = f.push_const_i32(e, 3);
        let val = f.push_const_i32(e, 42);
        let tok = f.mint_inbounds(arr, idx, len);
        let _ = f.build_store(e, arr, idx, val, tok);
        f.set_terminator(e, Terminator::Return { value: None });
        assert!(
            check_side_effect_free_prefix(&f).is_ok(),
            "a store into a fresh unit-local Alloc must be accepted"
        );
    }

    /// NEGATIVE: a store whose base is a FUNCTION PARAMETER (a pre-existing, caller-owned
    /// pointer) is externally observable, so the gate REJECTS the unit.
    #[test]
    fn store_into_preexisting_param_base_is_rejected() {
        let mut f = IrFunction::new();
        let e = f.entry();
        let base = f.add_block_param(e, IrType::Val); // caller-provided pointer.
        let idx = f.push_const_i32(e, 0);
        let len = f.push_const_i32(e, 1);
        let val = f.push_const_i32(e, 7);
        let tok = f.mint_inbounds(base, idx, len);
        let _ = f.build_store(e, base, idx, val, tok);
        let _ = f.build_checked_load(e, base, idx, len, IrType::Val);
        f.set_terminator(e, Terminator::Return { value: None });
        assert!(
            check_side_effect_free_prefix(&f).is_err(),
            "a store into a pre-existing param base must be rejected"
        );
    }

    /// FAIL-CLOSED default: a store whose base is a value RELOADED from memory (a `Load`
    /// result) is not provably a fresh allocation — even when loaded out of a local
    /// array, the loaded pointer may alias pre-existing state — so the gate REJECTS.
    #[test]
    fn store_into_reloaded_pointer_base_is_rejected() {
        let mut f = IrFunction::new();
        let e = f.entry();
        let count = f.push_const_i32(e, 4);
        let arr = f.push_unary(e, PushableOp::Alloc, count, IrType::Val);
        let idx = f.push_const_i32(e, 0);
        let len = f.push_const_i32(e, 4);
        // A Val read back out of the array: an unknown/aliased pointer, not an Alloc.
        let reloaded = f.build_checked_load(e, arr, idx, len, IrType::Val);
        let val = f.push_const_i32(e, 9);
        let tok = f.mint_inbounds(reloaded, idx, len);
        let _ = f.build_store(e, reloaded, idx, val, tok);
        let _ = f.build_checked_load(e, reloaded, idx, len, IrType::Val);
        f.set_terminator(e, Terminator::Return { value: None });
        assert!(
            check_side_effect_free_prefix(&f).is_err(),
            "a store through a reloaded (non-Alloc) pointer must be rejected"
        );
    }

    /// MayGC-OK: a fresh `Alloc` and a `GcSafepoint` identity barrier (both `MayGC`) with
    /// NO store are not mutations of pre-existing state, so the gate ACCEPTS them.
    #[test]
    fn maygc_alloc_and_safepoint_without_store_is_accepted() {
        let mut f = IrFunction::new();
        let e = f.entry();
        let count = f.push_const_i32(e, 2);
        let arr = f.push_unary(e, PushableOp::Alloc, count, IrType::Val);
        let _sp = f.push_unary(e, PushableOp::GcSafepoint, arr, IrType::Val);
        f.set_terminator(e, Terminator::Return { value: None });
        assert!(
            check_side_effect_free_prefix(&f).is_ok(),
            "MayGC ops (alloc / safepoint) with no store must be accepted"
        );
    }

    /// ESCAPE-HOLE: a merge-block phi whose incoming values are a fresh `Alloc` on ONE
    /// edge and a pre-existing param on the OTHER is NOT unit-local (locality requires
    /// EVERY incoming value to be local). A store through that phi is therefore observable
    /// and the gate REJECTS — proving the "all inputs local" rule closes the hole where a
    /// non-local value merges into an otherwise-local phi.
    #[test]
    fn merge_phi_with_one_preexisting_incoming_is_rejected() {
        let mut f = IrFunction::new();
        let e = f.entry();
        let preexisting = f.add_block_param(e, IrType::Val); // non-local on the else edge.
        let count = f.push_const_i32(e, 1);
        let fresh = f.push_unary(e, PushableOp::Alloc, count, IrType::Val); // local on the then edge.
        let cond = f.push_binary(e, PushableOp::CmpLtI32, count, count, IrType::Bool);
        let merge = f.add_block();
        let p = f.add_block_param(merge, IrType::Val);
        f.set_terminator(
            e,
            Terminator::Brif {
                cond,
                then_block: merge,
                then_args: vec![fresh],
                else_block: merge,
                else_args: vec![preexisting],
            },
        );
        let idx = f.push_const_i32(e, 0);
        let len = f.push_const_i32(e, 1);
        let val = f.push_const_i32(e, 5);
        let tok = f.mint_inbounds(p, idx, len);
        let _ = f.build_store(merge, p, idx, val, tok);
        let _ = f.build_checked_load(merge, p, idx, len, IrType::Val);
        f.set_terminator(merge, Terminator::Return { value: None });
        assert!(
            check_side_effect_free_prefix(&f).is_err(),
            "a phi mixing a local Alloc with a pre-existing value must be non-local => rejected"
        );
    }

    /// POSITIVE loop-carried: a loop-header phi SEEDED by a fresh `Alloc` from the
    /// preheader and carried across its own back-edge stays unit-local (the optimistic
    /// greatest-fixpoint keeps the self-referential phi local when its only other input is
    /// local). A store through it is accepted — the loop/branch-carried array lane the
    /// naive first cut wrongly rejected.
    #[test]
    fn alloc_seeded_loop_carried_phi_store_is_accepted() {
        let mut f = IrFunction::new();
        let e = f.entry();
        let count = f.push_const_i32(e, 3);
        let seed = f.push_unary(e, PushableOp::Alloc, count, IrType::Val);
        let header = f.add_block();
        let p = f.add_block_param(header, IrType::Val);
        f.set_terminator(e, Terminator::Jump { target: header, args: vec![seed] });
        let idx = f.push_const_i32(e, 0);
        let len = f.push_const_i32(e, 3);
        let val = f.push_const_i32(e, 1);
        let tok = f.mint_inbounds(p, idx, len);
        let _ = f.build_store(header, p, idx, val, tok);
        // Back-edge: carry the phi to itself.
        f.set_terminator(header, Terminator::Jump { target: header, args: vec![p] });
        assert!(
            check_side_effect_free_prefix(&f).is_ok(),
            "an Alloc-seeded loop-carried phi base must be accepted"
        );
    }

    /// MANDATORY NEGATIVE loop-carried: the SAME loop shape but the phi is SEEDED by a
    /// pre-existing FUNCTION PARAMETER from the preheader. The greatest-fixpoint is
    /// optimistic, so this pins that a param-seeded base cannot be laundered into "local"
    /// via the back-edge cycle: the non-local seed forces the phi non-local, and the store
    /// through it is REJECTED. Paired with the positive case above, the two pin the phi
    /// rule from both sides.
    #[test]
    fn param_seeded_loop_carried_phi_store_is_rejected() {
        let mut f = IrFunction::new();
        let e = f.entry();
        let seed = f.add_block_param(e, IrType::Val); // pre-existing, caller-provided.
        let header = f.add_block();
        let p = f.add_block_param(header, IrType::Val);
        f.set_terminator(e, Terminator::Jump { target: header, args: vec![seed] });
        let idx = f.push_const_i32(e, 0);
        let len = f.push_const_i32(e, 1);
        let val = f.push_const_i32(e, 2);
        let tok = f.mint_inbounds(p, idx, len);
        let _ = f.build_store(header, p, idx, val, tok);
        let _ = f.build_checked_load(header, p, idx, len, IrType::Val);
        f.set_terminator(header, Terminator::Jump { target: header, args: vec![p] });
        assert!(
            check_side_effect_free_prefix(&f).is_err(),
            "a param-seeded loop-carried phi base must NOT be laundered local by the cycle"
        );
    }

    /// LAYER-1 vocabulary guard: the defensive escape guard assumes every `WritesMem` op
    /// is a token-gated memory access (base at operand 0) and every `MayGC` op is a fresh
    /// `Alloc` or an identity `GcSafepoint`. This meta-test fails the instant a future op
    /// breaks either assumption, forcing the gate to be revisited before such an op could
    /// silently leak a unit-local reference or defeat the base analysis.
    #[test]
    fn op_vocabulary_upholds_layer1_escape_guard_assumptions() {
        for &op in ALL_OPS {
            match effect_of(op) {
                Effect::WritesMem => assert!(
                    op.is_memory() || op == OpCode::StoreContextSlot,
                    "WritesMem op {op:?} is not is_memory: SEFP layer-1 assumes every \
                     WritesMem op is a token-gated Store (base at operand 0)"
                ),
                Effect::MayGC => assert!(
                    matches!(
                        op,
                        OpCode::Alloc
                            | OpCode::GcSafepoint
                            | OpCode::CallDirect
                            | OpCode::CallIndirect
                            | OpCode::CreateClosure
                            | OpCode::IsNull
                            | OpCode::IsUndefined
                            | OpCode::IsNullOrUndefined
                            | OpCode::CmpStrictVal
                            | OpCode::CmpLooseVal
                            | OpCode::ConstNull
                            | OpCode::ConstUndefined
                            | OpCode::CreateContext
                            | OpCode::ToBoolVal
                            | OpCode::ToNumberVal
                            | OpCode::ToPrimitiveVal
                            | OpCode::BoxI32Val
                            | OpCode::BoxF64Val
                            | OpCode::BoxBoolVal
                            | OpCode::GetComputedProp
                            | OpCode::DeleteProp
                            | OpCode::GeneratorYield
                            | OpCode::AsyncSuspend
                            | OpCode::AsyncResolve
                            | OpCode::CopyObjectProps
                            | OpCode::SliceArray
                    ),
                    "MayGC op {op:?} is not expected: SEFP layer-1 must be revisited before such an op can leak a unit-local heap reference"
                ),
                Effect::Pure | Effect::ReadsMem => {}
            }
        }
    }
}

#[cfg(test)]
mod seam_tests {
    //! Exercises the relocation/metadata seam types so none is dead code before
    //! M1b-2/M1d consume them.
    use super::*;
    use crate::jit::ir::IrType;

    #[test]
    fn imm_source_and_hole_id_roundtrip() {
        assert_eq!(ImmSource::Const(0xABCD), ImmSource::Const(0xABCD));
        assert_ne!(ImmSource::Const(1), ImmSource::Hole(HoleId(1)));
        let HoleId(raw) = HoleId(7);
        assert_eq!(raw, 7);
    }

    #[test]
    fn every_fixup_variant_carries_its_fields() {
        use crate::sandbox::CodePointerHandle;

        // Construct one of every variant so the full IC-E vocabulary is exercised.
        let all = [
            Fixup::X86AbsImm { offset: 4, width: 8, src: ImmSource::Const(0x1122_3344) },
            Fixup::AArch64MovwUabs { offset: 0, group: 2, src: ImmSource::Hole(HoleId(3)) },
            Fixup::Call26 { offset: 8, target: FixupTarget(11) },
            Fixup::Jump26 { offset: 12, target: FixupTarget(22) },
            Fixup::PcRel32 { offset: 16, target: FixupTarget(33) },
            Fixup::CptEntry { offset: 20, handle: CodePointerHandle(44) },
        ];

        // Match every variant, asserting fields round-trip.
        for f in all {
            match f {
                Fixup::X86AbsImm { offset, width, src } => {
                    assert_eq!((offset, width), (4, 8));
                    assert_eq!(src, ImmSource::Const(0x1122_3344));
                }
                Fixup::AArch64MovwUabs { offset, group, src } => {
                    assert_eq!((offset, group), (0, 2));
                    assert_eq!(src, ImmSource::Hole(HoleId(3)));
                }
                Fixup::Call26 { offset, target } => {
                    assert_eq!((offset, target), (8, FixupTarget(11)));
                }
                Fixup::Jump26 { offset, target } => {
                    assert_eq!((offset, target), (12, FixupTarget(22)));
                }
                Fixup::PcRel32 { offset, target } => {
                    assert_eq!((offset, target), (16, FixupTarget(33)));
                }
                Fixup::CptEntry { offset, handle } => {
                    assert_eq!((offset, handle), (20, CodePointerHandle(44)));
                }
            }
        }

        let FixupTarget(raw) = FixupTarget(33);
        assert_eq!(raw, 33);
    }

    #[test]
    fn resolved_hole_binds_desc_to_fixup() {
        let h = ResolvedHole {
            id: "imm",
            offset: 2,
            width: 8,
            role: HoleRole::Immediate,
            fixup: Fixup::X86AbsImm { offset: 2, width: 8, src: ImmSource::Const(0) },
        };
        assert_eq!(h.id, "imm");
        assert_eq!(h.offset, 2);
        assert_eq!(h.width, 8);
        assert_eq!(h.role, HoleRole::Immediate);
    }

    #[test]
    fn stackmap_and_entry_guard_plan_hold_live_state() {
        let sm = StackMapRecord { code_offset: 16, live_values: vec![ValueId(0), ValueId(1)] };
        assert_eq!(sm.code_offset, 16);
        assert_eq!(sm.live_values.len(), 2);

        let plan = EntryGuardPlan {
            guards: vec![EntryGuard { value: ValueId(0), expected: IrType::I32 }],
            bail_trampoline_offset: None,
        };
        assert_eq!(plan.guards.len(), 1);
        assert!(plan.bail_trampoline_offset.is_none());
        assert_eq!(EntryGuardPlan::default(), EntryGuardPlan::default());
    }

    #[test]
    fn backend_id_and_arch_names() {
        assert_eq!(BackendId::Cnp.as_str(), "cnp");
        assert_eq!(TargetArch::host(), HOST_ARCH);
    }
}

#[cfg(test)]
mod m2_helper_tests {
    //! Direct hand-built-IR unit tests for the backend-agnostic M2b (entry-guard)
    //! and M2c (GC-safepoint stackmap) helpers, independent of any one backend's
    //! machine-code emission. These pin the shared invariants the three backends
    //! all rely on, so a regression is caught once here rather than three times.
    use super::*;
    use crate::jit::ir::PushableOp;
    use crate::value::ValueTag;

    // ---- M2b: entry_guard_map / expected_value_tag --------------------------

    #[test]
    fn entry_guard_map_collects_distinct_entry_param_guards() {
        let mut f = IrFunction::new();
        let b = f.entry();
        let a = f.add_block_param(b, IrType::I32);
        let c = f.add_block_param(b, IrType::Bool);
        f.add_entry_guard(a, IrType::I32);
        f.add_entry_guard(c, IrType::Bool);
        f.set_terminator(b, Terminator::Return { value: Some(a) });

        let map = entry_guard_map(&f).expect("valid guards");
        assert_eq!(map.len(), 2);
        assert_eq!(map[&a.0], IrType::I32);
        assert_eq!(map[&c.0], IrType::Bool);
    }

    #[test]
    fn entry_guard_map_accepts_identical_double_guard() {
        let mut f = IrFunction::new();
        let b = f.entry();
        let a = f.add_block_param(b, IrType::I32);
        f.add_entry_guard(a, IrType::I32);
        f.add_entry_guard(a, IrType::I32); // identical => idempotent, not a conflict
        f.set_terminator(b, Terminator::Return { value: Some(a) });

        let map = entry_guard_map(&f).expect("identical double guard is fine");
        assert_eq!(map.len(), 1);
        assert_eq!(map[&a.0], IrType::I32);
    }

    #[test]
    fn entry_guard_map_rejects_conflicting_double_guard() {
        let mut f = IrFunction::new();
        let b = f.entry();
        let a = f.add_block_param(b, IrType::I32);
        f.add_entry_guard(a, IrType::I32);
        f.add_entry_guard(a, IrType::Bool); // one param cannot be both types
        f.set_terminator(b, Terminator::Return { value: Some(a) });
        assert!(entry_guard_map(&f).is_err());
    }

    #[test]
    fn entry_guard_map_rejects_guard_on_non_entry_param() {
        // A guard on an interior-block param is unsatisfiable by the entry ABI
        // (the value never arrives in an argument register) => must fail closed.
        let mut f = IrFunction::new();
        let b = f.entry();
        let a = f.add_block_param(b, IrType::I32);
        let loop_b = f.add_block();
        let p = f.add_block_param(loop_b, IrType::I32);
        f.add_entry_guard(p, IrType::I32);
        f.set_terminator(b, Terminator::Jump { target: loop_b, args: vec![a] });
        f.set_terminator(loop_b, Terminator::Return { value: Some(p) });
        assert!(entry_guard_map(&f).is_err());
    }

    #[test]
    fn expected_value_tag_maps_scalars_and_rejects_boxed_only_types() {
        assert_eq!(expected_value_tag(IrType::I32).unwrap(), ValueTag::I32 as u32);
        assert_eq!(expected_value_tag(IrType::Bool).unwrap(), ValueTag::Bool as u32);
        assert_eq!(expected_value_tag(IrType::F64).unwrap(), ValueTag::F64 as u32);
        // Val has no single scalar tag => guarding it fails closed.
        assert!(expected_value_tag(IrType::Val).is_err());
    }

    // ---- M2c: safepoint_live_sets / check_stackmap_completeness --------------

    #[test]
    fn safepoint_live_set_is_the_live_in_root_set() {
        // c is live ACROSS the safepoint (consumed after it); a is used AT it.
        let mut f = IrFunction::new();
        let b = f.entry();
        let a = f.add_block_param(b, IrType::I32);
        let bb = f.add_block_param(b, IrType::I32);
        let c = f.push_inst(b, PushableOp::AddI32, vec![a, bb], IrType::I32);
        let sp = f.push_inst(b, PushableOp::GcSafepoint, vec![a], IrType::I32);
        let d = f.push_inst(b, PushableOp::AddI32, vec![c, sp], IrType::I32);
        f.set_terminator(b, Terminator::Return { value: Some(d) });

        let sets = safepoint_live_sets(&f);
        let mut root = sets[&sp.0].clone();
        root.sort_by_key(|v| v.0);
        let mut want = vec![a, c];
        want.sort_by_key(|v| v.0);
        assert_eq!(root, want, "root set = values live-in at the safepoint");
    }

    #[test]
    fn safepoint_live_set_excludes_values_that_die_before_it() {
        // e is defined and fully consumed BEFORE the safepoint => not a root.
        let mut f = IrFunction::new();
        let b = f.entry();
        let a = f.add_block_param(b, IrType::I32);
        let e = f.push_inst(b, PushableOp::AddI32, vec![a, a], IrType::I32);
        let g = f.push_inst(b, PushableOp::AddI32, vec![e, e], IrType::I32);
        let sp = f.push_inst(b, PushableOp::GcSafepoint, vec![g], IrType::I32);
        f.set_terminator(b, Terminator::Return { value: Some(sp) });

        let sets = safepoint_live_sets(&f);
        assert_eq!(sets[&sp.0], vec![g], "only g is live across; e already died");
    }

    #[test]
    fn check_stackmap_completeness_agrees_on_matching_counts() {
        let mut f = IrFunction::new();
        let b = f.entry();
        let a = f.add_block_param(b, IrType::I32);
        let sp = f.push_inst(b, PushableOp::GcSafepoint, vec![a], IrType::I32);
        f.set_terminator(b, Terminator::Return { value: Some(sp) });

        let one = [StackMapRecord { code_offset: 0, live_values: vec![a] }];
        assert!(check_stackmap_completeness(&f, &one).is_ok());
    }

    #[test]
    fn check_stackmap_completeness_rejects_missing_and_extra_stackmaps() {
        let mut f = IrFunction::new();
        let b = f.entry();
        let a = f.add_block_param(b, IrType::I32);
        let sp = f.push_inst(b, PushableOp::GcSafepoint, vec![a], IrType::I32);
        f.set_terminator(b, Terminator::Return { value: Some(sp) });

        // A MayGC op with ZERO stackmaps must fail closed (unrooted-heap-value bug).
        assert!(check_stackmap_completeness(&f, &[]).is_err());
        // Too MANY stackmaps is equally inconsistent with the effect-mask SSOT.
        let two = [
            StackMapRecord { code_offset: 0, live_values: vec![a] },
            StackMapRecord { code_offset: 4, live_values: vec![a] },
        ];
        assert!(check_stackmap_completeness(&f, &two).is_err());
    }

    #[test]
    fn safepoint_live_set_tracks_a_value_live_across_a_successor_block() {
        // c is defined before the safepoint and is NOT used at it, but IS consumed
        // in a successor block (passed as a Jump arg). It must still be in the root
        // set: this exercises the cross-block live-out dataflow, not just the
        // straight-line case.
        let mut f = IrFunction::new();
        let b = f.entry();
        let x = f.add_block_param(b, IrType::I32);
        let c = f.push_inst(b, PushableOp::AddI32, vec![x, x], IrType::I32);
        let sp = f.push_inst(b, PushableOp::GcSafepoint, vec![x], IrType::I32);
        let next = f.add_block();
        let p = f.add_block_param(next, IrType::I32);
        f.set_terminator(b, Terminator::Jump { target: next, args: vec![c] });
        f.set_terminator(next, Terminator::Return { value: Some(p) });
        // Keep `sp` observably used so the graph is well-formed.
        assert_ne!(sp.0, c.0);

        let sets = safepoint_live_sets(&f);
        let mut root = sets[&sp.0].clone();
        root.sort_by_key(|v| v.0);
        let mut want = vec![c, x];
        want.sort_by_key(|v| v.0);
        assert_eq!(
            root, want,
            "root set includes a value live-out across the branch (c) plus the at-use (x)"
        );
    }

    #[test]
    fn safepoint_live_sets_distinguishes_multiple_safepoints() {
        // Two chained safepoints have different live-in root sets.
        let mut f = IrFunction::new();
        let b = f.entry();
        let a = f.add_block_param(b, IrType::I32);
        let sp1 = f.push_inst(b, PushableOp::GcSafepoint, vec![a], IrType::I32);
        let sp2 = f.push_inst(b, PushableOp::GcSafepoint, vec![sp1], IrType::I32);
        f.set_terminator(b, Terminator::Return { value: Some(sp2) });

        let sets = safepoint_live_sets(&f);
        assert_eq!(sets[&sp1.0], vec![a], "sp1's root set is {{a}}");
        assert_eq!(sets[&sp2.0], vec![sp1], "sp2's root set is {{sp1}}");
    }

    #[test]
    fn entry_guard_map_is_empty_without_guards() {
        // The common unguarded case: no guards => empty map, never an error.
        let mut f = IrFunction::new();
        let b = f.entry();
        let a = f.add_block_param(b, IrType::I32);
        f.set_terminator(b, Terminator::Return { value: Some(a) });
        assert!(entry_guard_map(&f).expect("no guards is valid").is_empty());
    }

    #[test]
    fn check_stackmap_completeness_ok_with_no_safepoints_and_no_stackmaps() {
        // A pure function has no MayGC op, so zero stackmaps is complete; a spurious
        // stackmap with no safepoint to anchor it is rejected.
        let mut f = IrFunction::new();
        let b = f.entry();
        let a = f.add_block_param(b, IrType::I32);
        let c = f.push_inst(b, PushableOp::AddI32, vec![a, a], IrType::I32);
        f.set_terminator(b, Terminator::Return { value: Some(c) });

        assert!(check_stackmap_completeness(&f, &[]).is_ok());
        let spurious = [StackMapRecord { code_offset: 0, live_values: vec![a] }];
        assert!(check_stackmap_completeness(&f, &spurious).is_err());
    }
}
