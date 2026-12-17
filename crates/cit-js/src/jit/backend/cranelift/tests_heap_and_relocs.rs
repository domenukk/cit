use super::tests_numeric_and_cfg::*;
use super::*;

#[test]
fn entry_guard_i32_passes_result_or_bails_on_type_mismatch() {
    // entry(x: i32 [guarded I32]) -> x. The arg arrives BOXED; the prologue
    // checks its tag (bail on mismatch) and unboxes the payload.
    let mut f = IrFunction::new();
    let b = f.entry();
    let x = f.add_block_param(b, IrType::I32);
    f.add_entry_guard(x, IrType::I32);
    f.set_terminator(b, Terminator::Return { value: Some(x) });

    let status = call_boxed_1(&f, &JitValue::i32(1234));
    assert_eq!(status & BAIL_SENTINEL, 0, "matching tag must not bail");
    assert_eq!(status as u32 as i32, 1234, "unboxed payload returned");

    let status = call_boxed_1(&f, &JitValue::f64(3.5));
    assert_eq!(status & BAIL_SENTINEL, BAIL_SENTINEL, "tag mismatch must bail via the sentinel");

    // The plan records the guard so the runtime knows the entry is guarded.
    let emitted = CraneliftBackend::new().emit(&f).expect("emit");
    assert_eq!(emitted.entry_guards.guards.len(), 1);
}

#[test]
fn entry_guard_bool_unboxes_and_bails() {
    // entry(x: bool [guarded Bool]) -> x. Bool unboxes to the 0/1 payload.
    let mut f = IrFunction::new();
    let b = f.entry();
    let x = f.add_block_param(b, IrType::Bool);
    f.add_entry_guard(x, IrType::Bool);
    f.set_terminator(b, Terminator::Return { value: Some(x) });

    let status = call_boxed_1(&f, &JitValue::bool(true));
    assert_eq!(status & BAIL_SENTINEL, 0, "matching bool tag must not bail");
    assert_eq!(status & 1, 1, "unboxed true payload");

    let status = call_boxed_1(&f, &JitValue::i32(0));
    assert_eq!(status & BAIL_SENTINEL, BAIL_SENTINEL, "wrong tag must bail");
}

#[test]
fn mixed_guarded_and_raw_params_execute() {
    // entry(a: i32 [guarded], b: i32 [raw]) -> a + b. a arrives boxed, b raw.
    let mut f = IrFunction::new();
    let bb = f.entry();
    let a = f.add_block_param(bb, IrType::I32);
    let b = f.add_block_param(bb, IrType::I32);
    f.add_entry_guard(a, IrType::I32);
    let sum = f.push_inst(bb, PushableOp::AddI32Ovf, vec![a, b], IrType::I32);
    f.set_terminator(bb, Terminator::Return { value: Some(sum) });

    let emitted = CraneliftBackend::new().emit(&f).expect("emit");
    let cpt = Arc::new(Mutex::new(CodePointerTable::new(64)));
    let mut alloc = MemfdExecAllocator::with_cpt(Arc::clone(&cpt));
    let compiled = publish(&emitted, &mut alloc).expect("publish");
    let code = cpt.lock().get_code_ptr(compiled.handle).expect("resolve");
    let boxed = JitValue::i32(40);
    // SAFETY: `code` is a live W^X RX entry of a `(*const JitValue, i32)` Cranelift unit while `alloc` lives.
    let ret = unsafe { invoke_cranelift_boxed_i32(code, &boxed as *const JitValue, 2) };
    assert_eq!(ret.status & BAIL_SENTINEL, 0);
    assert_eq!(ret.status as u32 as i32, 42);

    let wrong = JitValue::bool(true);
    // SAFETY: `code` is a live W^X RX entry of a `(*const JitValue, i32)` Cranelift unit while `alloc` lives.
    let ret = unsafe { invoke_cranelift_boxed_i32(code, &wrong as *const JitValue, 2) };
    assert_eq!(ret.status & BAIL_SENTINEL, BAIL_SENTINEL);
    drop(alloc);
}

#[test]
fn f64_entry_guard_unboxes_and_bails() {
    // entry(x: f64 [guarded F64]) -> x. The arg arrives BOXED; the prologue
    // checks its tag (bail on mismatch) and unboxes the f64 payload, which then
    // rides XMM0 on the f64 return completion. This is the M1e f64 entry-guard
    // lane (previously fail-closed).
    let mut f = IrFunction::new();
    let b = f.entry();
    let x = f.add_block_param(b, IrType::F64);
    f.add_entry_guard(x, IrType::F64);
    f.set_terminator(b, Terminator::Return { value: Some(x) });

    let emitted = CraneliftBackend::new().emit(&f).expect("emit");
    // The guard is recorded so the runtime knows the entry is guarded.
    assert_eq!(emitted.entry_guards.guards.len(), 1);

    let cpt = Arc::new(Mutex::new(CodePointerTable::new(64)));
    let mut alloc = MemfdExecAllocator::with_cpt(Arc::clone(&cpt));
    let compiled = publish(&emitted, &mut alloc).expect("publish");
    let code = cpt.lock().get_code_ptr(compiled.handle).expect("resolve");

    // Matching tag: unboxes the f64 payload, status OK (no bail).
    let boxed = JitValue::f64(2.5);
    // SAFETY: `code` is a live W^X RX entry of a 1-arg boxed Cranelift unit while `alloc` lives.
    let ret = unsafe { invoke_cranelift_boxed_1(code, &boxed as *const JitValue) };
    assert_eq!(ret.status & BAIL_SENTINEL, 0, "matching f64 tag must not bail");
    assert_eq!(ret.fp, 2.5, "unboxed f64 payload returned");

    // A negative unboxed double must not be misread as the bit-63 sentinel.
    let boxed = JitValue::f64(-1.5);
    // SAFETY: `code` is a live W^X RX entry of a 1-arg boxed Cranelift unit while `alloc` lives.
    let ret = unsafe { invoke_cranelift_boxed_1(code, &boxed as *const JitValue) };
    assert_eq!(
        ret.status & BAIL_SENTINEL,
        0,
        "a negative unboxed double must not trip the sentinel"
    );
    assert_eq!(ret.fp, -1.5);

    // Wrong tag: must bail via the sentinel.
    let wrong = JitValue::i32(7);
    // SAFETY: `code` is a live W^X RX entry of a 1-arg boxed Cranelift unit while `alloc` lives.
    let ret = unsafe { invoke_cranelift_boxed_1(code, &wrong as *const JitValue) };
    assert_eq!(
        ret.status & BAIL_SENTINEL,
        BAIL_SENTINEL,
        "tag mismatch must bail via the sentinel"
    );
    drop(alloc);
}

// --- R2: Tier-2 admits Alloc and emits REAL harvested GC stack maps -------

/// R2 (a)+(b): an `Alloc`-bearing function is admitted to Tier-2, and the
/// harvested stack maps carry REAL offsets (from Cranelift's call sites, not
/// fabricated) with the CORRECT Val/Ptr root set per safepoint. The first
/// `Alloc` is rootless (no heap value is live yet) and legitimately has an
/// empty stack map; the second is live-across the first array's pointer, so
/// its stack map carries exactly that one root.
#[test]
fn cranelift_admits_alloc_and_harvests_real_stackmaps() {
    use crate::jit::ir::PushableOp;

    // entry:
    //   c0 = 2
    //   a  = Alloc(c0): Val          ; rootless safepoint (nothing live yet)
    //   c1 = 2
    //   b  = Alloc(c1): Val          ; `a` is live across this call -> root {a}
    //   len = ArrayLen(a): I32       ; forces `a` to be live past `b`
    //   return len
    let mut f = IrFunction::new();
    let entry = f.entry();
    let c0 = f.push_const_i32(entry, 2);
    let a = f.push_inst(entry, PushableOp::Alloc, vec![c0], IrType::Val);
    let c1 = f.push_const_i32(entry, 2);
    let _b = f.push_inst(entry, PushableOp::Alloc, vec![c1], IrType::Val);
    let len = f.push_inst(entry, PushableOp::ArrayLen, vec![a], IrType::I32);
    f.set_terminator(entry, Terminator::Return { value: Some(len) });

    let backend = CraneliftBackend::new();
    assert!(backend.supports(OpCode::Alloc), "Alloc must be Tier-2 supported");

    let emitted = backend.emit(&f).expect("alloc-bearing function must emit on Tier-2");

    // One stack map per MayGC op (both Allocs), as check_stackmap_completeness
    // enforces.
    assert_eq!(emitted.stackmaps.len(), 2, "one StackMapRecord per Alloc safepoint");

    // `live_values` carries the FULL live-IN set (all SSA types), exactly like
    // the Tier-1 backends, so `BailMap::from_emitted` can validate provenance.
    // The GC ROOTS are the pointer-typed (Val/Ptr) subset; classify each.
    let ptr_roots = |sm: &crate::jit::backend::StackMapRecord| -> Vec<ValueId> {
        sm.live_values
            .iter()
            .copied()
            .filter(|v| matches!(f.value_type(*v), IrType::Val | IrType::Ptr(_)))
            .collect::<Vec<_>>()
    };
    // The first Alloc is rootless: no live pointer root (nothing heap is live yet).
    assert!(
        ptr_roots(&emitted.stackmaps[0]).is_empty(),
        "first Alloc has no live heap root: {:?}",
        emitted.stackmaps[0].live_values
    );
    // The second Alloc's pointer-root set is exactly the first array pointer `a`.
    assert_eq!(
        ptr_roots(&emitted.stackmaps[1]),
        vec![a],
        "second Alloc's GC roots must be exactly the live Val root `a`, live_values={:?}",
        emitted.stackmaps[1].live_values
    );

    // The emitted stack maps must be provenance-consistent: BailMap cross-checks
    // every emitted live set against the IR-derived `safepoint_live_sets` as a
    // multiset (the check that rejected the earlier pointer-only filtering).
    let bail_map = crate::jit::deopt::BailMap::from_emitted(&f, &emitted.stackmaps, IrType::I32)
        .expect("harvested stack maps must be provenance-consistent with IR liveness");
    assert!(
        bail_map.safepoint_offsets_are_ascending(),
        "verified safepoints must be in ascending code order"
    );

    // Offsets are REAL: within the emitted code, strictly ascending (call sites
    // are emitted in code order), and the fabricated `4, 8` sequence is gone.
    let code_len = emitted.code.len() as u32;
    assert!(code_len > 0, "code must be non-empty");
    assert!(
        emitted.stackmaps[0].code_offset < emitted.stackmaps[1].code_offset,
        "real call-site offsets are strictly ascending, got {:?}",
        emitted.stackmaps.iter().map(|s| s.code_offset).collect::<Vec<_>>()
    );
    for sm in &emitted.stackmaps {
        assert!(
            sm.code_offset > 0 && sm.code_offset <= code_len,
            "a real return-address offset lands inside the emitted code (0 < {} <= {code_len})",
            sm.code_offset
        );
    }
}

/// R2 (d): an alloc-bearing numeric kernel executes natively on Tier-2 and
/// produces the correct result. This drives a genuine `boajit_rt_alloc` call
/// (the rootless-safepoint path) end to end through the W^X publish pipeline.
#[test]
fn alloc_bearing_kernel_runs_on_tier2() {
    assert_eq!(
        run_cranelift("var a = [10, 20, 30]; a[0] + a[1] + a[2]"),
        Some(NormValueLite::Number(60.0)),
        "an array-literal kernel must allocate + index natively and match JS"
    );
}

/// `GcSafepoint` stays OUT of the Tier-2 subset (only `Alloc` is admitted among
/// MayGC ops), so a function containing one fails closed via `UnsupportedOp`.
#[test]
fn cranelift_rejects_gc_safepoint() {
    use crate::jit::ir::PushableOp;

    let mut f_sp = IrFunction::new();
    let b_sp = f_sp.entry();
    let _a_sp = f_sp.add_block_param(b_sp, IrType::I32);
    let count_sp = f_sp.push_const_i32(b_sp, 10);
    let sp = f_sp.push_inst(b_sp, PushableOp::GcSafepoint, vec![count_sp], IrType::I32);
    f_sp.set_terminator(b_sp, Terminator::Return { value: Some(sp) });

    let backend = CraneliftBackend::new();
    assert!(!backend.supports(OpCode::GcSafepoint));

    let res_sp = backend.emit(&f_sp);
    assert!(
        matches!(res_sp, Err(BackendError::UnsupportedOp(OpCode::GcSafepoint))),
        "GcSafepoint must fail closed via UnsupportedOp, got {res_sp:?}"
    );
}

/// R4/P8 (R2.6): Tier-1 (CNP) and Tier-2 (Cranelift) MUST attach IDENTICAL GC
/// root liveness (`live_values`) to each Alloc safepoint, because both harvest
/// from the single source of truth `safepoint_live_sets`. Emit the SAME
/// alloc-bearing function on both backends and compare, safepoint-for-safepoint
/// (matched in ascending code order == program order), the `live_values` as an
/// order-independent multiset; both must also equal the IR-derived SSOT. A
/// divergence would mean one tier could free a root the other keeps — a
/// cross-tier GC-soundness hole.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn tier2_alloc_live_values_equal_tier1_and_safepoint_live_sets() {
    use crate::jit::ir::PushableOp;

    // Two Allocs; `a` is live across the second (roots {a}); the first is rootless.
    let mut f = IrFunction::new();
    let entry = f.entry();
    let c0 = f.push_const_i32(entry, 3);
    let a = f.push_inst(entry, PushableOp::Alloc, vec![c0], IrType::Val);
    let c1 = f.push_const_i32(entry, 3);
    let b = f.push_inst(entry, PushableOp::Alloc, vec![c1], IrType::Val);
    let la = f.push_inst(entry, PushableOp::ArrayLen, vec![a], IrType::I32);
    f.set_terminator(entry, Terminator::Return { value: Some(la) });

    // Sorted-by-ValueId copy => order-independent multiset comparison.
    let sorted = |mut v: Vec<ValueId>| -> Vec<ValueId> {
        v.sort_by_key(|x| x.0);
        v
    };
    // The emitted stackmaps ordered by ascending code offset (== program order).
    let by_offset = |sms: &[crate::jit::backend::StackMapRecord]| -> Vec<Vec<ValueId>> {
        let mut idx: Vec<_> = sms.iter().collect();
        idx.sort_by_key(|s| s.code_offset);
        idx.into_iter().map(|s| sorted(s.live_values.clone())).collect()
    };

    // IR-derived SSOT, keyed by safepoint ValueId.
    let ssot = crate::jit::backend::safepoint_live_sets(&f);

    // Tier-2 Cranelift.
    let t2 = CraneliftBackend::new().emit(&f).expect("cranelift emit");
    assert_eq!(t2.stackmaps.len(), 2, "Tier-2 emits one stackmap per Alloc");
    let t2_live = by_offset(&t2.stackmaps);

    // Tier-1 CNP parity check (only on Unix architectures with a committed CNP stencil backend).
    #[cfg(all(unix, any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        #[cfg(target_arch = "x86_64")]
        let t1 =
            crate::jit::backend::x86_64::X86_64CnpBackend::new().emit(&f).expect("x86 CNP emit");
        #[cfg(target_arch = "aarch64")]
        let t1 = crate::jit::backend::aarch64::Aarch64CnpBackend::new()
            .emit(&f)
            .expect("aarch64 CNP emit");
        assert_eq!(t1.stackmaps.len(), 2, "Tier-1 emits one stackmap per Alloc");
        let t1_live = by_offset(&t1.stackmaps);
        assert_eq!(
            t1_live, t2_live,
            "Tier-1 and Tier-2 must attach identical live_values per safepoint"
        );
    }

    // Both tiers must equal the SSOT: safepoint 0 (Alloc a) == {}, safepoint 1
    // (Alloc b) == {a}. (safepoint_live_sets returns full live-IN sets sorted.)
    assert_eq!(t2_live[0], sorted(ssot[&a.0].clone()), "sp0 == SSOT(a)");
    assert_eq!(t2_live[1], sorted(ssot[&b.0].clone()), "sp1 == SSOT(b)");
}

/// R4/P9 (R2.7): the Tier-2 stackmap harvest identifies the GC roots live at an
/// Alloc safepoint; this proves those harvested roots, when handed to the
/// mark-sweep `collect`, actually RETAIN their objects (and only those). We take
/// the ptr-typed root COUNT from a real Tier-2 `EmittedCode.stackmap`, allocate
/// exactly that many heap objects plus one guaranteed-garbage sibling, root the
/// harvested-count objects, and collect. HONEST GC-scope: no fabricated
/// mid-execution GC — the stackmap supplies the root cardinality at the IR level
/// and the collector is exercised at the unit level with real heap pointers.
#[test]
fn tier2_harvested_stackmap_roots_retain_live_object_under_collect() {
    use crate::jit::ir::PushableOp;
    use crate::value::{alloc_heap_object, collect, heap_live_count, JitValue, ObjHeader, ObjKind};

    // Alloc-bearing fn: `a` is live across the second Alloc, so that safepoint's
    // harvested ptr-root set is exactly {a} (cardinality 1).
    let mut f = IrFunction::new();
    let entry = f.entry();
    let c0 = f.push_const_i32(entry, 2);
    let a = f.push_inst(entry, PushableOp::Alloc, vec![c0], IrType::Val);
    let c1 = f.push_const_i32(entry, 2);
    let _b = f.push_inst(entry, PushableOp::Alloc, vec![c1], IrType::Val);
    let len = f.push_inst(entry, PushableOp::ArrayLen, vec![a], IrType::I32);
    f.set_terminator(entry, Terminator::Return { value: Some(len) });

    let emitted = CraneliftBackend::new().emit(&f).expect("emit");
    // Ptr-typed roots harvested at the later (live-across) Alloc safepoint.
    let harvested_roots: Vec<ValueId> = emitted
        .stackmaps
        .iter()
        .max_by_key(|s| s.code_offset)
        .expect("at least one safepoint")
        .live_values
        .iter()
        .copied()
        .filter(|v| matches!(f.value_type(*v), IrType::Val | IrType::Ptr(_)))
        .collect();
    assert_eq!(
        harvested_roots.len(),
        1,
        "the live-across Alloc safepoint harvests exactly one ptr root ({{a}}), got {:?}",
        harvested_roots
    );
    let root_count = harvested_roots.len();

    // Clean baseline. SAFETY: nothing live is used afterwards.
    unsafe { collect(&[]) };
    assert_eq!(heap_live_count(), 0);

    // Allocate `root_count` objects to root + one guaranteed garbage sibling.
    let mut rooted: Vec<*mut ObjHeader> = Vec::new();
    for i in 0..root_count {
        let obj =
            alloc_heap_object(0, ObjKind::Array, Vec::new(), vec![JitValue::i32(100 + i as i32)]);
        rooted.push(obj.payload as *mut ObjHeader);
    }
    let _garbage = alloc_heap_object(0, ObjKind::Array, Vec::new(), vec![JitValue::i32(-1)]);
    assert_eq!(
        heap_live_count(),
        root_count + 1,
        "the rooted objects and one garbage sibling all register on the GC heap"
    );

    // Rooting exactly the harvested-count objects retains them; the sibling is swept.
    // SAFETY: `rooted` pointers are live; `_garbage` is unused after this collection.
    unsafe { collect(&rooted) };
    assert_eq!(
        heap_live_count(),
        root_count,
        "harvested roots must retain exactly their objects; the unrooted sibling is freed"
    );

    // Cleanup. SAFETY: nothing is used after this collection.
    unsafe { collect(&[]) };
    assert_eq!(heap_live_count(), 0, "a second empty-root collect reclaims the survivors");
}

/// R4/P11 (R2.4): more than two Allocs across ≥2 blocks each produce EXACTLY one
/// harvested stackmap, at strictly ascending REAL code offsets, whose ptr-root
/// set matches the IR live-IN at that safepoint — including the zero-root
/// synthesis for the leading rootless Alloc. Roots grow {} ⊂ {a} ⊂ {pa,pb} as
/// live arrays accumulate; block params (pa,pb) are the roots in the successor
/// block (the edge-consumed a,b are correctly remapped), and `from_emitted`
/// confirms provenance consistency with the SSOT.
#[test]
fn multi_alloc_stackmaps_are_ordered_and_one_per_safepoint() {
    use crate::jit::ir::PushableOp;
    use std::collections::HashSet;

    let mut f = IrFunction::new();
    let entry = f.entry();
    let blk2 = f.add_block();
    let pa = f.add_block_param(blk2, IrType::Val);
    let pb = f.add_block_param(blk2, IrType::Val);

    // entry: two Allocs; `a` and `b` are carried to blk2, so `a` is live across
    // the second Alloc (roots {a}); the first Alloc is rootless.
    let c0 = f.push_const_i32(entry, 3);
    let a = f.push_inst(entry, PushableOp::Alloc, vec![c0], IrType::Val);
    let c1 = f.push_const_i32(entry, 3);
    let b = f.push_inst(entry, PushableOp::Alloc, vec![c1], IrType::Val);
    f.set_terminator(entry, Terminator::Jump { target: blk2, args: vec![a, b] });

    // blk2: a third Alloc with pa, pb live across it (roots {pa, pb}).
    let c2 = f.push_const_i32(blk2, 3);
    let c = f.push_inst(blk2, PushableOp::Alloc, vec![c2], IrType::Val);
    let la = f.push_inst(blk2, PushableOp::ArrayLen, vec![pa], IrType::I32);
    let lb = f.push_inst(blk2, PushableOp::ArrayLen, vec![pb], IrType::I32);
    let lc = f.push_inst(blk2, PushableOp::ArrayLen, vec![c], IrType::I32);
    let s1 = f.push_inst(blk2, PushableOp::AddI32, vec![la, lb], IrType::I32);
    let s2 = f.push_inst(blk2, PushableOp::AddI32, vec![s1, lc], IrType::I32);
    f.set_terminator(blk2, Terminator::Return { value: Some(s2) });

    let emitted = CraneliftBackend::new()
        .emit(&f)
        .expect("multi-alloc across two blocks must emit on Tier-2");

    // One stackmap per Alloc safepoint (3).
    assert_eq!(emitted.stackmaps.len(), 3, "one StackMapRecord per Alloc");

    // Order by ascending code offset (call sites emitted in code order).
    let mut sms: Vec<&crate::jit::backend::StackMapRecord> = emitted.stackmaps.iter().collect();
    sms.sort_by_key(|s| s.code_offset);
    for w in sms.windows(2) {
        assert!(
            w[0].code_offset < w[1].code_offset,
            "safepoint offsets must be strictly ascending: {:?}",
            sms.iter().map(|s| s.code_offset).collect::<Vec<_>>()
        );
    }
    let code_len = emitted.code.len() as u32;
    assert!(code_len > 0, "code must be non-empty");
    for s in &sms {
        assert!(
            s.code_offset > 0 && s.code_offset <= code_len,
            "a real return-address offset lands inside the code (0 < {} <= {code_len})",
            s.code_offset
        );
    }

    let ptr_roots = |sm: &crate::jit::backend::StackMapRecord| -> HashSet<ValueId> {
        sm.live_values
            .iter()
            .copied()
            .filter(|v| matches!(f.value_type(*v), IrType::Val | IrType::Ptr(_)))
            .collect()
    };
    // sp0 (Alloc a): rootless -> zero-root synthesis (empty ptr-root set).
    assert!(ptr_roots(sms[0]).is_empty(), "first Alloc is rootless: {:?}", sms[0].live_values);
    // sp1 (Alloc b): exactly {a}.
    assert_eq!(
        ptr_roots(sms[1]),
        HashSet::from([a]),
        "second Alloc roots = {{a}}, live_values={:?}",
        sms[1].live_values
    );
    // sp2 (Alloc c): exactly {pa, pb} (successor block params, not a,b).
    assert_eq!(
        ptr_roots(sms[2]),
        HashSet::from([pa, pb]),
        "third Alloc roots = {{pa, pb}}, live_values={:?}",
        sms[2].live_values
    );

    // Provenance-consistent with the IR SSOT + ascending safepoint order.
    let bail_map = crate::jit::deopt::BailMap::from_emitted(&f, &emitted.stackmaps, IrType::I32)
        .expect("harvested stackmaps must be provenance-consistent with IR liveness");
    assert!(
        bail_map.safepoint_offsets_are_ascending(),
        "verified safepoints must be in ascending code order"
    );
}

#[test]
fn test_binary_tree_cranelift_compilation() {
    let src = std::fs::read_to_string("benches/js_suite/06_binary_tree.js").unwrap();
    #[cfg(target_arch = "x86_64")]
    {
        let pub_t2 = crate::jit::tiering::publish_native_x86(
            &src,
            crate::jit::tiering::NativeTier::Tier2Cranelift,
        );
        assert!(pub_t2.is_some(), "06_binary_tree must publish cleanly on Tier2Cranelift");
    }
    let runtime = crate::jit::tiering::TieringRuntime::new(1, 2);
    let mut last_tier = crate::jit::hotness::JitTier::Tier0Interpreter;
    for _ in 0..5 {
        let (res, deopt, tier) = runtime.run(&src);
        assert!(!deopt, "06_binary_tree must not deopt");
        match res {
            crate::value::RunResult::Value(crate::value::NormValue::Number(n)) => {
                assert_eq!(n, 51116.0)
            }
            other => panic!("expected 51116.0, got {:?}", other),
        }
        last_tier = tier;
    }
    assert_eq!(last_tier, crate::jit::hotness::JitTier::Tier2Optimized);
}

#[test]
fn test_cranelift_vector_f64x2_reloc_free() {
    let isa = get_target_isa().expect("host target isa");
    let mut sig = Signature::new(isa.default_call_conv());
    sig.params.push(AbiParam::new(isa.pointer_type()));
    sig.returns.push(AbiParam::new(types::F64));
    let mut clif = Function::with_name_signature(UserFuncName::user(0, 0), sig);
    let mut fb_ctx = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut clif, &mut fb_ctx);
    let block = b.create_block();
    b.append_block_params_for_function_params(block);
    b.switch_to_block(block);
    let ptr = b.block_params(block)[0];
    let vec = b.ins().load(types::F64X2, MemFlagsData::trusted(), ptr, 0);
    let e0 = b.ins().extractlane(vec, 0);
    let e1 = b.ins().extractlane(vec, 1);
    let sum = b.ins().fadd(e0, e1);
    b.ins().return_(&[sum]);
    b.seal_all_blocks();
    b.finalize(isa.frontend_config());

    let compiled = compile_reloc_free(clif, isa.as_ref())
        .expect("vector F64X2 load and extractlane must compile reloc-free");
    assert!(!compiled.code.is_empty(), "compiled machine code must not be empty");
}

#[test]
fn test_cranelift_vector_i32x4_reloc_free() {
    let isa = get_target_isa().expect("host target isa");
    let mut sig = Signature::new(isa.default_call_conv());
    sig.params.push(AbiParam::new(isa.pointer_type()));
    sig.returns.push(AbiParam::new(types::I32));
    let mut clif = Function::with_name_signature(UserFuncName::user(0, 0), sig);
    let mut fb_ctx = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut clif, &mut fb_ctx);
    let block = b.create_block();
    b.append_block_params_for_function_params(block);
    b.switch_to_block(block);
    let ptr = b.block_params(block)[0];
    let vec = b.ins().load(types::I32X4, MemFlagsData::trusted(), ptr, 0);
    let e0 = b.ins().extractlane(vec, 0);
    let e1 = b.ins().extractlane(vec, 1);
    let e2 = b.ins().extractlane(vec, 2);
    let e3 = b.ins().extractlane(vec, 3);
    let s01 = b.ins().iadd(e0, e1);
    let s23 = b.ins().iadd(e2, e3);
    let sum = b.ins().iadd(s01, s23);
    b.ins().return_(&[sum]);
    b.seal_all_blocks();
    b.finalize(isa.frontend_config());

    let compiled = compile_reloc_free(clif, isa.as_ref())
        .expect("vector I32X4 load and extractlane must compile reloc-free");
    assert!(!compiled.code.is_empty(), "compiled machine code must not be empty");
}

#[test]
fn test_cranelift_stack_slot_alloc_reloc_free() {
    use cranelift_codegen::ir::{StackSlotData, StackSlotKind};
    let isa = get_target_isa().expect("host target isa");
    let mut sig = Signature::new(isa.default_call_conv());
    sig.returns.push(AbiParam::new(types::I32));
    let mut clif = Function::with_name_signature(UserFuncName::user(0, 0), sig);
    let mut fb_ctx = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut clif, &mut fb_ctx);
    let block = b.create_block();
    b.switch_to_block(block);
    let slot = b.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 64, 3));
    let addr = b.ins().stack_addr(isa.pointer_type(), slot, 0);
    let val = b.ins().iconst(types::I32, 42);
    b.ins().store(MemFlagsData::trusted(), val, addr, 0);
    let loaded = b.ins().load(types::I32, MemFlagsData::trusted(), addr, 0);
    b.ins().return_(&[loaded]);
    b.seal_all_blocks();
    b.finalize(isa.frontend_config());

    let compiled = compile_reloc_free(clif, isa.as_ref())
        .expect("stack slot allocation must compile reloc-free");
    assert!(!compiled.code.is_empty(), "compiled machine code must not be empty");
}

#[test]
fn test_cranelift_vector_f64x2_store_reloc_free() {
    let isa = get_target_isa().expect("host target isa");
    let mut sig = Signature::new(isa.default_call_conv());
    sig.params.push(AbiParam::new(isa.pointer_type()));
    sig.params.push(AbiParam::new(types::F64));
    sig.params.push(AbiParam::new(types::F64));
    let mut clif = Function::with_name_signature(UserFuncName::user(0, 0), sig);
    let mut fb_ctx = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut clif, &mut fb_ctx);
    let block = b.create_block();
    b.append_block_params_for_function_params(block);
    b.switch_to_block(block);
    let ptr = b.block_params(block)[0];
    let v0 = b.block_params(block)[1];
    let v1 = b.block_params(block)[2];
    let vec0 = b.ins().scalar_to_vector(types::F64X2, v0);
    let vec = b.ins().insertlane(vec0, v1, 1);
    b.ins().store(MemFlagsData::trusted(), vec, ptr, 0);
    b.ins().return_(&[]);
    b.seal_all_blocks();
    b.finalize(isa.frontend_config());

    let compiled = compile_reloc_free(clif, isa.as_ref())
        .expect("vector F64X2 scalar_to_vector + insertlane + store must compile reloc-free");
    assert!(!compiled.code.is_empty(), "compiled machine code must not be empty");
}

#[test]
fn test_cranelift_vector_i32x4_store_reloc_free() {
    let isa = get_target_isa().expect("host target isa");
    let mut sig = Signature::new(isa.default_call_conv());
    sig.params.push(AbiParam::new(isa.pointer_type()));
    sig.params.push(AbiParam::new(types::I32));
    sig.params.push(AbiParam::new(types::I32));
    sig.params.push(AbiParam::new(types::I32));
    sig.params.push(AbiParam::new(types::I32));
    let mut clif = Function::with_name_signature(UserFuncName::user(0, 0), sig);
    let mut fb_ctx = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut clif, &mut fb_ctx);
    let block = b.create_block();
    b.append_block_params_for_function_params(block);
    b.switch_to_block(block);
    let ptr = b.block_params(block)[0];
    let v0 = b.block_params(block)[1];
    let v1 = b.block_params(block)[2];
    let v2 = b.block_params(block)[3];
    let v3 = b.block_params(block)[4];
    let vec0 = b.ins().scalar_to_vector(types::I32X4, v0);
    let vec1 = b.ins().insertlane(vec0, v1, 1);
    let vec2 = b.ins().insertlane(vec1, v2, 2);
    let vec = b.ins().insertlane(vec2, v3, 3);
    b.ins().store(MemFlagsData::trusted(), vec, ptr, 0);
    b.ins().return_(&[]);
    b.seal_all_blocks();
    b.finalize(isa.frontend_config());

    let compiled = compile_reloc_free(clif, isa.as_ref())
        .expect("vector I32X4 scalar_to_vector + insertlane + store must compile reloc-free");
    assert!(!compiled.code.is_empty(), "compiled machine code must not be empty");
}

#[test]
fn test_entry_param_shapes_infallibility_and_nursery_dominance() {
    // 1. Load-bearing check on `is_ir_func_infallible`: adding `entry_param_shapes` flips it false.
    let mut callee = IrFunction::new();
    let ce = callee.entry();
    let p0 = callee.add_block_param(ce, IrType::Val);
    let seven = callee.push_const_i32(ce, 7);
    callee.set_terminator(ce, Terminator::Return { value: Some(seven) });
    assert!(super::backend_impl::is_ir_func_infallible(&callee));
    callee.set_entry_param_shape(
        p0,
        crate::jit::ir::ShapeId(crate::value::TypedArrayKind::Int32.shape_id()),
    );
    assert!(
        !super::backend_impl::is_ir_func_infallible(&callee),
        "entry_param_shapes emits bail branches so is_ir_func_infallible must be false"
    );

    // 2. Load-bearing check on `analyze_nursery_plan` + Cranelift SSA dominance:
    //    `guard_map.is_empty()`, `has_calls == false`, `entry_param_shapes` non-empty, and
    //    nursery-backed `Alloc(5000)` (> MAX_STACK_ALLOC_SLOTS).
    let mut alloc_fn = IrFunction::new();
    let ae = alloc_fn.entry();
    let ta = alloc_fn.add_block_param(ae, IrType::Val);
    alloc_fn.set_entry_param_shape(
        ta,
        crate::jit::ir::ShapeId(crate::value::TypedArrayKind::Int32.shape_id()),
    );
    let c5000 = alloc_fn.push_const_i32(ae, 5000);
    let arr = alloc_fn.push_alloc(ae, c5000, crate::jit::ir::ShapeId::ARRAY);
    let len = alloc_fn.push_inst(ae, crate::jit::ir::PushableOp::ArrayLen, vec![arr], IrType::I32);
    alloc_fn.set_terminator(ae, Terminator::Return { value: Some(len) });

    let emitted = CraneliftBackend::new()
        .emit(&alloc_fn)
        .expect("entry_param_shapes + Alloc(5000) must satisfy Cranelift SSA dominance");
    #[cfg(not(all(unix, any(target_arch = "x86_64", target_arch = "aarch64"))))]
    drop(emitted);

    #[cfg(all(unix, any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let cpt =
            std::sync::Arc::new(parking_lot::Mutex::new(crate::sandbox::CodePointerTable::new(8)));
        let mut exec = crate::jit::backend::MemfdExecAllocator::with_cpt(cpt.clone());
        let compiled = crate::jit::backend::publish(&emitted, &mut exec).expect("publish");
        let rx = cpt
            .lock()
            .get_code_ptr_typed(compiled.handle, crate::sandbox::FunctionKind::JitEntry)
            .expect("rx");
        // SAFETY: `rx` is a 1-arg (`u64`) Unix Tier-2 function returning `NativeRet`.
        let f: unsafe extern "C" fn(u64) -> crate::jit::backend::NativeRet =
            unsafe { core::mem::transmute(rx) };
        let ns_ptr = crate::value::thread_nursery_state_ptr() as *const crate::value::NurseryState;
        // SAFETY: `thread_nursery_state_ptr` returns the current thread's pinned `NurseryState`.
        let cur_before = unsafe { (*ns_ptr).current };
        assert_ne!(cur_before, 0);
        // SAFETY: Invoking compiled function with invalid pointer values exercises entry bail guard.
        let r0 = unsafe { f(0) };
        // SAFETY: Invoking compiled function with negative pointer exercises bit-63 bail guard.
        let r_neg = unsafe { f((-8i64) as u64) };
        // SAFETY: Re-reading thread-local `NurseryState` after bail.
        let cur_after = unsafe { (*ns_ptr).current };
        assert_ne!(r0.status & BAIL_SENTINEL, 0);
        assert_ne!(r_neg.status & BAIL_SENTINEL, 0);
        assert_eq!(cur_after, cur_before, "entry shape bail must not corrupt NurseryState.current");
    }
}
