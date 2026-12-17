use super::*;

#[test]
fn effect_lattice_is_ordered_pure_to_maygc() {
    assert!(Effect::Pure < Effect::ReadsMem);
    assert!(Effect::ReadsMem < Effect::WritesMem);
    assert!(Effect::WritesMem < Effect::MayGC);
}

#[test]
fn verify_operand_types_accepts_well_typed_ir() {
    // A function mixing the i32 and f64 lanes, a const materializer, and a
    // val-typed context op — all built through the type-carrying builders —
    // must pass the central structural operand-type check.
    let mut f = IrFunction::new();
    let entry = f.entry();
    let x = f.add_block_param(entry, IrType::I32);
    let y = f.add_block_param(entry, IrType::F64);
    let k = f.push_const_i32(entry, 3);
    let sum = f.push_binary(entry, PushableOp::AddI32, x, k, IrType::I32);
    let xf = f.push_unary(entry, PushableOp::I32ToF64, sum, IrType::F64);
    let _prod = f.push_binary(entry, PushableOp::MulF64, xf, y, IrType::F64);
    // `GcSafepoint` declares a `val` input, the boxed top type, so an i32
    // operand is admissible.
    let _bar = f.push_inst(entry, PushableOp::GcSafepoint, vec![x], IrType::I32);
    assert_eq!(f.verify_operand_types(), Ok(()));
}

#[test]
fn verify_operand_types_rejects_a_mistyped_operand() {
    // Fabricate an illegal node directly via the private `insert_inst` — the
    // type-carrying builders make this unrepresentable through the public API —
    // an `AddI32` whose operand is f64-typed. The central pass must flag it
    // against the `ops/*.ops` SSOT signature (`[i32, i32]`).
    let mut f = IrFunction::new();
    let entry = f.entry();
    let bad = f.push_const_f64(entry, 1.5);
    f.insert_inst(entry, OpCode::AddI32, Operands::Binary([bad, bad]), IrType::I32);
    let err = f.verify_operand_types().expect_err("mistyped AddI32 operand must be rejected");
    assert_eq!(err.block, entry);
    assert_eq!(err.op, OpCode::AddI32);
    assert_eq!(err.operand_index, 0);
    assert_eq!(err.expected, IrType::I32);
    assert_eq!(err.found, IrType::F64);
}

#[test]
fn bitwise_ops_declare_their_ssot_output_types() {
    // The five pure integer bitwise ops yield a signed i32; JS `>>>` yields an
    // UNSIGNED uint32 that can exceed `i32::MAX`, modeled as f64 (Option A).
    // These types are the SSOT authority `lower_bitwise` reads via
    // `output_type()`; pin them so a `.ops` edit that flips one fails RED.
    for op in [
        PushableOp::BitAndI32,
        PushableOp::BitOrI32,
        PushableOp::BitXorI32,
        PushableOp::ShlI32,
        PushableOp::ShrI32,
    ] {
        assert_eq!(op.output_type(), IrType::I32, "{op:?} must output i32");
    }
    assert_eq!(
        PushableOp::UshrI32.output_type(),
        IrType::F64,
        "UshrI32 (JS `>>>`) must output f64 (Option A)"
    );
}

#[test]
fn verify_rejects_i32_consumer_of_ushr_f64_result() {
    // Strong-typing guarantee for `>>>`: its declared output type (f64) is
    // authoritative, so feeding the result into an i32-input op is a type error
    // caught by the central verifier — NOT a silent runtime reinterpretation.
    // Everything is built through the type-carrying public builders (no
    // `insert_inst` back door): the f64 tag comes straight from the SSOT.
    let mut f = IrFunction::new();
    let entry = f.entry();
    let a = f.add_block_param(entry, IrType::I32);
    let b = f.add_block_param(entry, IrType::I32);
    let ushr = f.push_binary(entry, PushableOp::UshrI32, a, b, PushableOp::UshrI32.output_type());
    // `AddI32` declares `[i32, i32]`; its first operand is the f64 `>>>` result.
    f.push_binary(entry, PushableOp::AddI32, ushr, a, PushableOp::AddI32.output_type());
    let err =
        f.verify_operand_types().expect_err("i32 consumer of a Ushr f64 result must be rejected");
    assert_eq!(err.op, OpCode::AddI32);
    assert_eq!(err.operand_index, 0);
    assert_eq!(err.expected, IrType::I32);
    assert_eq!(err.found, IrType::F64);
}

#[test]
fn builds_a_small_ssa_function_exercising_every_construct() {
    let mut f = IrFunction::new();
    let entry = f.entry();

    // Entry parameters spanning both numeric domains.
    let x = f.add_block_param(entry, IrType::I32);
    let y = f.add_block_param(entry, IrType::F64);

    // An entry type-guard and its dedicated bail block (IC-G: only bail path).
    let guard = f.add_entry_guard(x, IrType::I32);
    let bail = f.add_block();
    f.set_terminator(bail, Terminator::EntryBail { guard });

    // A pointer-typed instruction result carrying provenance.
    let barrier = f.push_inst(entry, PushableOp::GcSafepoint, vec![y], IrType::Ptr(Provenance(y)));

    // A pure instruction plus a conditional terminator over two blocks.
    let sum = f.push_inst(entry, PushableOp::AddI32, vec![x, x], IrType::I32);
    let then_b = f.add_block();
    let else_b = f.add_block();
    f.set_terminator(
        entry,
        Terminator::Brif {
            cond: sum,
            then_block: then_b,
            then_args: Vec::new(),
            else_block: else_b,
            else_args: Vec::new(),
        },
    );
    f.set_terminator(then_b, Terminator::Jump { target: else_b, args: vec![sum] });
    f.set_terminator(else_b, Terminator::Return { value: Some(sum) });

    // Read everything back (exercises every getter and private field).
    assert_eq!(f.value_type(x), IrType::I32);
    assert_eq!(f.value_type(y), IrType::F64);
    assert_eq!(f.value_type(sum), IrType::I32);
    assert_eq!(f.value_type(barrier), IrType::Ptr(Provenance(y)));
    assert_eq!(f.param_block(x), Some(entry));
    assert_eq!(f.param_block(sum), None);
    assert_eq!(f.node(sum).map(|n| n.op), Some(OpCode::AddI32));
    assert_eq!(f.node(sum).map(|n| n.operands().len()), Some(2));
    assert!(f.node(x).is_none());
    assert_eq!(f.entry_guards().len(), 1);
    assert_eq!(f.entry_guards()[0].value, x);
    assert_eq!(f.entry_guards()[0].expected, IrType::I32);
    assert_eq!(f.blocks().len(), 4);
    assert!(matches!(
        f.block(bail).term,
        Terminator::EntryBail { guard: g } if g == guard
    ));
    assert!(matches!(f.block(else_b).term, Terminator::Return { value: Some(_) }));
    assert_eq!(f.block(entry).params.len(), 2);
    assert_eq!(f.block(entry).insts.len(), 2);
}

/// Sets up an entry block with a base pointer, an i32 index, an i32 length, and an
/// i32 value operand — the operands the memory builders require.
fn mem_fixture() -> (IrFunction, BlockId, ValueId, ValueId, ValueId, ValueId) {
    let mut f = IrFunction::new();
    let entry = f.entry();
    let base = f.add_block_param(entry, IrType::Val);
    let idx = f.add_block_param(entry, IrType::I32);
    let len = f.add_block_param(entry, IrType::I32);
    let val = f.add_block_param(entry, IrType::I32);
    (f, entry, base, idx, len, val)
}

#[test]
fn token_gated_load_and_store_track_the_memory_epoch() {
    let (mut f, entry, base, idx, len, val) = mem_fixture();
    assert_eq!(f.live_epoch().raw(), 0);

    // A pure op does not bump the epoch.
    let _p = f.push_inst(entry, PushableOp::AddI32, vec![idx, idx], IrType::I32);
    assert_eq!(f.live_epoch().raw(), 0);

    // A bounds-checked load (ReadsMem) consumes a token but does not bump epoch.
    let tok = f.mint_inbounds(base, idx, len);
    let loaded = f.build_load(entry, base, idx, IrType::Val, tok);
    assert_eq!(f.value_type(loaded), IrType::Val);
    assert_eq!(f.live_epoch().raw(), 0);

    // A store (WritesMem) consumes a fresh token and bumps the epoch.
    let tok2 = f.mint_inbounds(base, idx, len);
    let stored = f.build_store(entry, base, idx, val, tok2);
    assert_eq!(f.value_type(stored), IrType::I32);
    assert_eq!(f.live_epoch().raw(), 1);
}

#[test]
fn shape_guarded_field_load_consumes_its_guard() {
    let (mut f, entry, base, _idx, _len, _val) = mem_fixture();
    // The phantom shape parameter carries the checked shape at the type level;
    // `()` stands in for a concrete shape marker here.
    let guard = f.mint_shape_guard::<()>(base);
    let meta = FieldMeta::mono(ShapeId(1), SlotIndex(0));
    let field = f.build_shape_load(entry, base, IrType::Val, guard, meta.clone());
    assert_eq!(f.value_type(field), IrType::Val);
    assert_eq!(f.field_meta(field), Some(meta));
}

#[test]
fn fused_builders_mint_and_use_a_token_in_one_step() {
    let (mut f, entry, base, idx, len, _val) = mem_fixture();
    // build_checked_load mints an InBounds internally and consumes it: a ReadsMem
    // load, so the epoch stays put and no bare token is ever exposed.
    let loaded = f.build_checked_load(entry, base, idx, len, IrType::Val);
    assert_eq!(f.value_type(loaded), IrType::Val);
    assert_eq!(f.live_epoch().raw(), 0);

    // build_guarded_field_load mints a ShapeGuard internally and consumes it.
    let meta = FieldMeta::mono(ShapeId(2), SlotIndex(1));
    let field = f.build_guarded_field_load::<()>(entry, base, IrType::Val, meta.clone());
    assert_eq!(f.value_type(field), IrType::Val);
    assert_eq!(f.field_meta(field), Some(meta));
    assert_eq!(f.live_epoch().raw(), 0);
}

/// M-types #1: a `Load` records the EXACT length its index was bounds-checked
/// against (taken from the consumed `InBounds` token) on the node itself
/// (`Operands::Load`), so the SMT verifier recovers it directly instead of
/// scanning the block for a preceding const. The length is out-of-band metadata
/// EXCLUDED from `operands()` (byte-identity: liveness still sees only
/// `[base, idx]`). A `Store`'s token length is dead and deliberately NOT
/// recorded (ruling: Load-only), and non-`Load` values carry no length.
#[test]
fn build_load_folds_exact_bounds_length_onto_the_node() {
    let (mut f, entry, base, idx, len, val) = mem_fixture();

    // The bare-token build_load path records the token's len.
    let tok = f.mint_inbounds(base, idx, len);
    let load = f.build_load(entry, base, idx, IrType::Val, tok);
    assert_eq!(
        f.load_len(load),
        Some(len),
        "build_load must fold the token's len onto the Operands::Load node"
    );
    // Byte-identity: the out-of-band len must NOT appear as an SSA operand;
    // liveness/stackmaps see exactly [base, idx], as before the fold.
    assert_eq!(
        f.node(load).map(|n| n.operands()),
        Some(&[base, idx][..]),
        "Load operands must be exactly [base, idx] (len excluded)"
    );

    // The fused build_checked_load path records it too.
    let checked = f.build_checked_load(entry, base, idx, len, IrType::Val);
    assert_eq!(
        f.load_len(checked),
        Some(len),
        "build_checked_load must also record the bounds length"
    );

    // A Store's token len is dead (Load-only ruling): not recorded.
    let write_tok = f.mint_inbounds(base, idx, len);
    let store = f.build_store(entry, base, idx, val, write_tok);
    assert_eq!(f.load_len(store), None, "a Store must NOT record a bounds length (Load-only)");

    // A non-Load value carries no bounds length.
    assert_eq!(f.load_len(base), None, "a non-Load value must not have a recorded bounds length");
}

#[test]
#[should_panic(expected = "stale")]
fn a_write_invalidates_an_earlier_witness_token() {
    let (mut f, entry, base, idx, len, val) = mem_fixture();
    // Mint a token at epoch 0.
    let stale = f.mint_inbounds(base, idx, len);
    // A store bumps the epoch to 1, invalidating `stale`.
    let write_tok = f.mint_inbounds(base, idx, len);
    let _ = f.build_store(entry, base, idx, val, write_tok);
    // Using the epoch-0 token now must be rejected.
    let _ = f.build_load(entry, base, idx, IrType::Val, stale);
}

#[test]
#[should_panic(expected = "base provenance")]
fn a_token_does_not_authorize_a_different_base() {
    let (mut f, entry, base, idx, len, _val) = mem_fixture();
    let other = f.add_block_param(entry, IrType::Val);
    let tok = f.mint_inbounds(base, idx, len);
    let _ = f.build_load(entry, other, idx, IrType::Val, tok);
}

#[test]
fn eliminable_pure_values_includes_reads_but_excludes_writes() {
    let (mut f, entry, base, idx, len, val) = mem_fixture();
    let pure = f.push_inst(entry, PushableOp::AddI32, vec![idx, idx], IrType::I32);
    let read_tok = f.mint_inbounds(base, idx, len);
    let load = f.build_load(entry, base, idx, IrType::Val, read_tok);
    let write_tok = f.mint_inbounds(base, idx, len);
    let store = f.build_store(entry, base, idx, val, write_tok);
    let safepoint = f.push_inst(entry, PushableOp::GcSafepoint, vec![base], IrType::Val);

    let elig = f.eliminable_pure_values();
    assert!(elig.contains(&pure), "Pure op must be eliminable-when-unused");
    assert!(elig.contains(&load), "ReadsMem load must be eliminable-when-unused");
    assert!(!elig.contains(&store), "WritesMem store must NOT be eliminable");
    assert!(!elig.contains(&safepoint), "MayGC safepoint must NOT be eliminable");
}

/// IC-G structural guarantee: there is no mid-body deopt terminator. This
/// exhaustive `match` (no wildcard arm) fails to compile if a `Deopt`-like variant
/// is ever added to [`Terminator`], forcing a deliberate review of the bail model.
#[test]
fn terminator_has_no_mid_body_deopt_variant() {
    let t = Terminator::Return { value: None };
    match t {
        Terminator::Jump { .. }
        | Terminator::Brif { .. }
        | Terminator::Return { .. }
        | Terminator::EntryBail { .. } => {}
    }
}

/// IC-C structural guarantee: the effect lattice has exactly the four levels the
/// type→runtime bridge handles. This exhaustive `match` (no wildcard) fails to
/// compile if a fifth level (e.g. a `MayDeopt`) is added without updating the
/// trusted bridge `classify_effect`.
#[test]
fn effect_lattice_has_exactly_four_levels() {
    let e = Effect::Pure;
    match e {
        Effect::Pure | Effect::ReadsMem | Effect::WritesMem | Effect::MayGC => {}
    }
}

#[test]
fn test_ir_function_return_frame_registration_and_lookup() {
    let mut f = IrFunction::new();
    let site = ValueId(5);
    let rf = ReturnFrame {
        call_site: site,
        bytecode_offset: 12,
        frame_size: 24,
        live_roots: vec![ValueId(1)],
        deopt_return_address: None,
    };

    f.add_return_frame(rf.clone());
    assert_eq!(f.return_frames().len(), 1);
    assert_eq!(f.return_frame_for_site(site), Some(&rf));

    f.set_deopt_return_address(site, 0x1234_5678);
    assert_eq!(f.return_frame_for_site(site).unwrap().deopt_return_address, Some(0x1234_5678));
}
