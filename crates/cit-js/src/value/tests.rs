use super::heap::{reclaim, MAX_LIVE_NATIVE_OBJECTS};
use super::*;
use boa_engine::Source;
use core::mem::{align_of, offset_of, size_of};

#[test]
fn jitvalue_layout_matches_codegen_offsets() {
    // R4: generated offsets are derived from the real type, never hardcoded/drifted.
    assert_eq!(offset_of!(JitValue, tag), JitValue::TAG_OFFSET);
    assert_eq!(offset_of!(JitValue, payload), JitValue::PAYLOAD_OFFSET);
    assert_eq!(size_of::<JitValue>(), 16);
    assert_eq!(align_of::<JitValue>(), 8);
}

#[test]
fn jitvalue_roundtrip_via_public_boa_api() {
    assert_eq!(JitValue::int(42).to_js().as_number(), Some(42.0));
    assert_eq!(JitValue::bool(true).to_js().as_boolean(), Some(true));
    assert!(JitValue::undefined().to_js().is_undefined());
    assert!(JitValue::null().to_js().is_null());
}

#[test]
fn jitvalue_accessors_and_from_js() {
    assert_eq!(JitValue::int(7).as_int(), Some(7));
    assert_eq!(JitValue::bool(false).as_bool(), Some(false));
    assert_eq!(JitValue::int(7).as_bool(), None);

    assert_eq!(JitValue::from_js(&JsValue::from(5i64)), Some(JitValue::int(5)));
    assert_eq!(JitValue::from_js(&JsValue::from(true)), Some(JitValue::bool(true)));
    assert_eq!(JitValue::from_js(&JsValue::undefined()), Some(JitValue::undefined()));
    // A rational (non-integer) is outside the M0 i64 domain.
    assert_eq!(JitValue::from_js(&JsValue::from(1.5f64)), None);
}

#[test]
fn jitvalue_f64_and_i32_roundtrip() {
    // Bit-exact round-trip (compared via bits to stay clippy::float_cmp-clean).
    assert_eq!(JitValue::f64(1.5).as_f64().to_bits(), 1.5f64.to_bits());
    assert_eq!(JitValue::f64(-0.0).as_f64().to_bits(), (-0.0f64).to_bits());
    assert_eq!(JitValue::f64(f64::NAN).as_f64().to_bits(), f64::NAN.to_bits());
    assert_eq!(JitValue::i32(-7).as_i32(), -7);
    assert_eq!(JitValue::i32(i32::MIN).as_i32(), i32::MIN);

    // Tags are distinct from the M0 domain.
    assert_eq!(JitValue::f64(1.0).tag, ValueTag::F64 as u32);
    assert_eq!(JitValue::i32(1).tag, ValueTag::I32 as u32);

    // to_js marshals the new tags via public boa constructors.
    assert_eq!(JitValue::f64(2.5).to_js().as_number(), Some(2.5));
    assert_eq!(JitValue::i32(9).to_js().as_number(), Some(9.0));
}

#[test]
fn normvalue_equiv_handles_nan_and_negative_zero() {
    assert!(NormValue::Number(f64::NAN).equiv(&NormValue::Number(f64::NAN)));
    assert!(NormValue::Number(0.0).equiv(&NormValue::Number(-0.0)));
    assert!(!NormValue::Number(1.0).equiv(&NormValue::Number(2.0)));
    assert!(NormValue::Bool(true).equiv(&NormValue::Bool(true)));
    assert!(!NormValue::Undefined.equiv(&NormValue::Null));

    assert!(NormValue::Number(f64::NAN).equiv_strict_signed_zero(&NormValue::Number(f64::NAN)));
    assert!(!NormValue::Number(0.0).equiv_strict_signed_zero(&NormValue::Number(-0.0)));
    assert!(NormValue::Number(-0.0).equiv_strict_signed_zero(&NormValue::Number(-0.0)));
    assert!(!RunResult::Value(NormValue::Number(0.0))
        .equiv_strict_signed_zero(&RunResult::Value(NormValue::Number(-0.0))));
}

#[test]
fn runresult_equiv_is_coarse_for_throws() {
    let a = RunResult::Throw("TypeError: a".to_string());
    let b = RunResult::Throw("RangeError: b".to_string());
    assert!(a.equiv(&b)); // both threw => equivalent (M0 coarse)
    assert!(!a.equiv(&RunResult::Value(NormValue::Undefined)));
}

#[test]
fn objheader_layout_matches_codegen_offsets() {
    // R4: generated offsets are derived from the real type, never hardcoded.
    assert_eq!(offset_of!(ObjHeader, shape_id), ObjHeader::SHAPE_ID_OFFSET);
    assert_eq!(offset_of!(ObjHeader, gc_mark), ObjHeader::GC_MARK_OFFSET);
    assert_eq!(offset_of!(ObjHeader, len), ObjHeader::LEN_OFFSET);
    assert_eq!(offset_of!(ObjHeader, cap), ObjHeader::CAP_OFFSET);
    assert_eq!(offset_of!(ObjHeader, slots), ObjHeader::SLOTS_OFFSET);
    assert_eq!(size_of::<ObjHeader>(), 24);
    assert_eq!(align_of::<ObjHeader>(), 8);
    assert_eq!(ObjHeader::SLOT_STRIDE, size_of::<JitValue>());
}

#[test]
fn objheader_slots_pointer_reads_back_elements_at_derived_offsets() {
    let mut ctx = Context::default();
    let js = ctx.eval(Source::from_bytes("[10, 20, 30]")).expect("eval array literal");
    let obj = JitValue::from_js_with_ctx(&js, &mut ctx).expect("marshal array");
    assert_eq!(obj.tag, ValueTag::Object as u32);

    // Read the header via strict provenance resolved from `GC_HEAP`, then read
    // elements at `offset_of!`-derived byte offsets matching generated code.
    let header = resolve_live_heap_ptr(obj.payload).expect("live array header");
    // SAFETY: an Object payload is a live `ObjHeader*` from `from_js_with_ctx`.
    let (len, slots) = unsafe { ((*header).len, (*header).slots) };
    assert_eq!(len, 3);

    // Walk the backing store at SLOT_STRIDE and confirm each element (integer
    // literals marshal via the scalar `from_js`, i.e. the `Int` tag).
    // SAFETY: `header` owns `len` inline `JitValue` entries directly after `ObjHeader`.
    let base = unsafe { header.byte_add(core::mem::size_of::<ObjHeader>()).cast::<JitValue>() };
    assert_eq!(slots, base.addr() as u64);
    for (i, expected) in [10i64, 20, 30].into_iter().enumerate() {
        // SAFETY: `i < len`, and the store holds `len` initialized entries.
        let slot = unsafe { *base.add(i) };
        assert_eq!(slot.tag, ValueTag::Int as u32, "element {i} tag");
        assert_eq!(slot.as_int(), Some(expected), "element {i} value");
    }

    // The second element's tag read via raw BYTE arithmetic (base + stride +
    // TAG_OFFSET) must equal the typed read — proving SLOT_STRIDE is genuine.
    let byte_base = base.cast::<u8>();
    // SAFETY: offset is within the second (index 1) initialized slot.
    let second_tag =
        unsafe { *(byte_base.add(ObjHeader::SLOT_STRIDE + JitValue::TAG_OFFSET).cast::<u32>()) };
    assert_eq!(second_tag, ValueTag::Int as u32);

    // Reclaim via the mark-sweep collector with no live roots and assert the
    // leak oracle: the thread's GC heap is fully reclaimed.
    // SAFETY: `obj` is not used after this collection.
    unsafe { collect(&[]) };
    assert_eq!(heap_live_count(), 0, "collect must reclaim the marshalled array");
}

#[test]
fn object_marshal_roundtrip_via_public_boa_api() {
    let mut ctx = Context::default();
    let js = ctx.eval(Source::from_bytes("({a: 1, b: 2, c: true})")).expect("eval object literal");
    let jv = JitValue::from_js_with_ctx(&js, &mut ctx).expect("marshal object");
    assert_eq!(jv.tag, ValueTag::Object as u32);

    let back = jv.to_js_with_ctx(&mut ctx);
    let back_obj = back.as_object().expect("rebuilt value is an object").clone();

    // Non-vacuous: assert the ACTUAL marshalled property values.
    assert_eq!(back_obj.get(JsString::from("a"), &mut ctx).unwrap().as_number(), Some(1.0));
    assert_eq!(back_obj.get(JsString::from("b"), &mut ctx).unwrap().as_number(), Some(2.0));
    assert_eq!(back_obj.get(JsString::from("c"), &mut ctx).unwrap().as_boolean(), Some(true));

    // Structural round-trip through the C2 normalizer.
    let before = NormValue::from_js(&js, &mut ctx);
    let after = NormValue::from_js(&back, &mut ctx);
    assert!(
        before.equiv(&after),
        "object round-trip must preserve structure: {before:?} vs {after:?}"
    );

    // Leak oracle: an empty-root collect fully reclaims the thread's GC heap.
    // SAFETY: `jv` is not used after this collection.
    unsafe { collect(&[]) };
    assert_eq!(heap_live_count(), 0, "collect must reclaim the marshalled object");
}

#[test]
fn array_marshal_roundtrip_via_public_boa_api() {
    let mut ctx = Context::default();
    let js = ctx.eval(Source::from_bytes("[1, 2, 3, false]")).expect("eval array literal");
    let jv = JitValue::from_js_with_ctx(&js, &mut ctx).expect("marshal array");
    assert_eq!(jv.tag, ValueTag::Object as u32);

    let back = jv.to_js_with_ctx(&mut ctx);
    let back_obj = back.as_object().expect("rebuilt value is an object");
    assert!(back_obj.is_array(), "rebuilt value must be an array");

    // Non-vacuous: assert the ACTUAL marshalled elements and length.
    assert_eq!(back_obj.get(0u32, &mut ctx).unwrap().as_number(), Some(1.0));
    assert_eq!(back_obj.get(1u32, &mut ctx).unwrap().as_number(), Some(2.0));
    assert_eq!(back_obj.get(2u32, &mut ctx).unwrap().as_number(), Some(3.0));
    assert_eq!(back_obj.get(3u32, &mut ctx).unwrap().as_boolean(), Some(false));
    assert_eq!(back_obj.get(JsString::from("length"), &mut ctx).unwrap().as_number(), Some(4.0));

    let before = NormValue::from_js(&js, &mut ctx);
    let after = NormValue::from_js(&back, &mut ctx);
    assert!(
        before.equiv(&after),
        "array round-trip must preserve structure: {before:?} vs {after:?}"
    );

    // Leak oracle: an empty-root collect fully reclaims the thread's GC heap.
    // SAFETY: `jv` is not used after this collection.
    unsafe { collect(&[]) };
    assert_eq!(heap_live_count(), 0, "collect must reclaim the marshalled array");
}

#[test]
fn bump_nursery_allocates_contiguous_headers_and_resets() {
    let mut nursery = BumpNursery::new(4096);
    let ptr1 = nursery.try_alloc(2, 0).expect("alloc first object");
    let ptr2 = nursery.try_alloc(4, 5).expect("alloc second object");
    assert!(nursery.contains(ptr1));
    assert!(nursery.contains(ptr2));

    let addr1 = ptr1 as usize;
    let addr2 = ptr2 as usize;
    // Total size of obj1 = 24 header + 2*16 slots = 56 bytes
    assert_eq!(addr2, addr1 + 56, "nursery allocations must be contiguous");

    // SAFETY: `ptr1` and `ptr2` are valid initialized `ObjHeader`s inside `nursery` prior to `reset`.
    unsafe {
        assert_eq!((*ptr1).len, 2);
        assert_eq!((*ptr2).shape_id, 5);
        assert_eq!((*ptr2).len, 4);
    }

    nursery.reset();
    let ptr3 = nursery.try_alloc(1, 0).expect("alloc after reset");
    assert_eq!(ptr3 as usize, addr1, "reset must restore bump pointer to start");
}

#[test]
fn nested_object_marshal_roundtrip_deep_copies() {
    let mut ctx = Context::default();
    let js = ctx.eval(Source::from_bytes("({x: [1, 2], y: {z: 3}})")).expect("eval nested literal");
    let jv = JitValue::from_js_with_ctx(&js, &mut ctx).expect("marshal nested");
    assert_eq!(jv.tag, ValueTag::Object as u32);

    let back = jv.to_js_with_ctx(&mut ctx);
    let before = NormValue::from_js(&js, &mut ctx);
    let after = NormValue::from_js(&back, &mut ctx);
    assert!(
        before.equiv(&after),
        "nested round-trip must preserve structure: {before:?} vs {after:?}"
    );

    // Leak oracle: the collector reclaims the whole nested graph in one pass.
    // SAFETY: `jv` and its children are not used after this collection.
    unsafe { collect(&[]) };
    assert_eq!(heap_live_count(), 0, "collect must reclaim the whole nested graph");
}

#[test]
fn from_js_with_ctx_passes_through_scalars() {
    let mut ctx = Context::default();
    assert_eq!(JitValue::from_js_with_ctx(&JsValue::from(5i64), &mut ctx), Some(JitValue::int(5)));
    assert_eq!(
        JitValue::from_js_with_ctx(&JsValue::undefined(), &mut ctx).unwrap().tag,
        ValueTag::Undefined as u32
    );
    // A bare string is neither a scalar nor an object => unsupported.
    let s = ctx.eval(Source::from_bytes("'hi'")).expect("eval string");
    assert!(JitValue::from_js_with_ctx(&s, &mut ctx).is_none());
}

#[test]
fn from_js_with_ctx_bails_and_reclaims_on_unsupported_leaf() {
    let mut ctx = Context::default();
    let base = heap_live_count();
    // The string leaf `"x"` is outside the scalar domain, so the whole marshal
    // must bail (None) AFTER allocating the `inner` child object — exercising
    // the recursive reclaim-on-bail cleanup path (no leak; ASan/Miri catch one).
    let js = ctx.eval(Source::from_bytes("({inner: {a: 1}, bad: \"x\"})")).expect("eval");
    assert!(JitValue::from_js_with_ctx(&js, &mut ctx).is_none());
    // Leak oracle: the reclaim-on-bail path returned the heap to its baseline —
    // the partially-built `inner` child was unregistered and freed, not leaked.
    assert_eq!(
        heap_live_count(),
        base,
        "the marshaller error path must reclaim every partially-built object"
    );
}

#[test]
fn marshal_array_with_huge_declared_length_bails_cleanly() {
    let mut ctx = Context::default();
    // A sparse array whose *declared* length (2_000_000) exceeds the marshalling
    // breadth budget (`MAX_MARSHAL_ELEMS`) must bail (None) — a clean deopt — and
    // must NOT drive a multi-gigabyte `Vec::with_capacity` that would OOM-abort
    // the process (F2). The array holds no real elements, so only the declared
    // `length` drives the (now-capped) eager sizing.
    let js = ctx
        .eval(Source::from_bytes("var a = []; a.length = 2000000; a"))
        .expect("eval sparse array");
    let obj = js.as_object().expect("sparse array is an object");
    assert!(obj.is_array(), "test precondition: value must be an array");
    assert!(
        JitValue::from_js_with_ctx(&js, &mut ctx).is_none(),
        "a huge declared array length must bail cleanly, not OOM-abort"
    );
}

#[test]
fn runresult_is_value_distinguishes_value_from_throw() {
    assert!(RunResult::Value(NormValue::Undefined).is_value());
    assert!(!RunResult::Throw("boom".to_string()).is_value());
}

// --- M4.2 Phase B: mark-sweep collector unit tests --------------------------

#[test]
fn collect_reclaims_unrooted_objects() {
    // Clean baseline for this (possibly reused) test thread: everything alive is
    // unreachable from here, so an empty-root collect zeroes the heap.
    // SAFETY: no live object is used after this collection.
    unsafe { collect(&[]) };
    assert_eq!(heap_live_count(), 0);

    for _ in 0..16 {
        // A bare, unrooted heap array is immediately unreachable garbage.
        let _ = alloc_heap_object(0, ObjKind::Array, Vec::new(), vec![JitValue::i32(1); 3]);
    }
    assert_eq!(heap_live_count(), 16, "each allocation registers on the GC heap");

    // No roots => the mark phase marks nothing => every object is swept.
    // SAFETY: none of the allocated arrays are used after this collection.
    unsafe { collect(&[]) };
    assert_eq!(heap_live_count(), 0, "mark-sweep with no roots must reclaim every unrooted object");
}

#[test]
fn collect_retains_rooted_and_transitively_reachable_objects() {
    // SAFETY: clean baseline; nothing live is used afterwards.
    unsafe { collect(&[]) };
    assert_eq!(heap_live_count(), 0);

    // child <- parent: parent slot 0 is an Object-tagged reference to child.
    let child = alloc_heap_object(0, ObjKind::Array, Vec::new(), vec![JitValue::i32(7)]);
    let parent = alloc_heap_object(0, ObjKind::Array, Vec::new(), vec![child]);
    // An unreachable sibling that MUST be swept.
    let _garbage = alloc_heap_object(0, ObjKind::Array, Vec::new(), vec![JitValue::i32(9)]);
    assert_eq!(heap_live_count(), 3);

    let root = resolve_live_heap_ptr_mut(parent.payload).expect("live parent root");
    // SAFETY: `root` is the live parent; `child` is reachable through its slot;
    // `_garbage` is not used after this collection.
    unsafe { collect(&[root]) };
    assert_eq!(
        heap_live_count(),
        2,
        "parent (rooted) and child (transitively reachable) survive; garbage freed"
    );

    // The surviving parent still references the surviving child in slot 0. Read it
    // through the owning `HeapObject.store` slice (proper Box provenance), the same
    // way `collect` traverses — reading via the ABI int-to-ptr `slots` field is not
    // Stacked-Borrows valid (Miri).
    // SAFETY: `root` survived the mark-sweep pass above and owns its inline slot slice.
    let store = unsafe { heap_object_slots(root) };
    assert_eq!(store.len(), 1);
    assert_eq!(
        store[0].tag,
        ValueTag::Object as u32,
        "surviving parent still points at the surviving child"
    );

    // Clean up the survivors.
    // SAFETY: neither parent nor child is used after this collection.
    unsafe { collect(&[]) };
    assert_eq!(heap_live_count(), 0, "a second collect reclaims the survivors");
}

#[test]
fn stackmap_roots_drive_selective_mark_sweep_retention() {
    // R2 GC-safety (unit scope, stated honestly): boajit's collector is a
    // non-moving mark-sweep that runs at the native-execution boundary with a
    // supplied root set. A Tier-2 stack map's `live_values` name exactly the
    // live Val/Ptr SSA roots at a safepoint; at collection time those resolve
    // to on-heap `ObjHeader` pointers. This test feeds the collector precisely
    // such a root set and proves it (1) retains objects reachable from a listed
    // root — directly and transitively — and (2) reclaims an object that is NOT
    // reachable from any listed root (a "dead" SSA value absent from the map).
    //
    // Honest scope: this exercises the collector's root-consumption contract at
    // the unit level. boajit does not yet walk a live native stack mid-alloc, so
    // this does NOT claim mid-execution collection; it proves the stack-map root
    // description is truthful and drives correct retention when handed to GC.
    //
    // SAFETY: clean baseline; nothing live is used afterwards.
    unsafe { collect(&[]) };
    assert_eq!(heap_live_count(), 0);

    // A listed (live) root and its transitively reachable child.
    let child = alloc_heap_object(0, ObjKind::Array, Vec::new(), vec![JitValue::i32(7)]);
    let listed_root = alloc_heap_object(0, ObjKind::Array, Vec::new(), vec![child]);
    // A second object that a stack map would NOT list (its SSA value is dead):
    // unreachable from the listed roots, so it must be swept.
    let _unlisted = alloc_heap_object(0, ObjKind::Array, Vec::new(), vec![JitValue::i32(9)]);
    assert_eq!(heap_live_count(), 3);

    // The stack-map root set: only the live root pointer (mirrors a safepoint
    // whose `live_values == [listed_root]`).
    let roots = [resolve_live_heap_ptr_mut(listed_root.payload).expect("live listed root")];
    // SAFETY: `roots` holds the live listed root; `child` is reachable through
    // it; `_unlisted` is not used after this collection.
    unsafe { collect(&roots) };
    assert_eq!(
        heap_live_count(),
        2,
        "listed root + its transitive child survive; the unlisted object is reclaimed"
    );

    // Clean up survivors.
    // SAFETY: no survivor is used after this collection.
    unsafe { collect(&[]) };
    assert_eq!(heap_live_count(), 0);
}

#[test]
fn collect_on_empty_heap_is_a_noop() {
    // SAFETY: baseline clean; nothing is used afterwards.
    unsafe { collect(&[]) };
    assert_eq!(heap_live_count(), 0);
    // Collecting an empty heap is well-defined and leaves it empty.
    // SAFETY: no roots, no live objects.
    unsafe { collect(&[]) };
    assert_eq!(heap_live_count(), 0);
}

#[test]
fn reclaim_is_idempotent_via_registry_guard() {
    // SAFETY: baseline clean.
    unsafe { collect(&[]) };
    assert_eq!(heap_live_count(), 0);
    let v = alloc_heap_object(0, ObjKind::Array, Vec::new(), vec![JitValue::i32(1)]);
    let ptr = resolve_live_heap_ptr_mut(v.payload).expect("live alloc");
    assert_eq!(heap_live_count(), 1);
    // First reclaim frees; the second is a registry-guarded no-op (no double free).
    // SAFETY: `ptr` is a live object from `alloc_heap_object`, not aliased.
    unsafe { reclaim(ptr) };
    assert_eq!(heap_live_count(), 0);
    // SAFETY: `ptr` is already unregistered; reclaim must detect this and no-op.
    unsafe { reclaim(ptr) };
    assert_eq!(heap_live_count(), 0, "a second reclaim must be a no-op");
}

#[test]
fn boajit_rt_alloc_bails_with_null_payload_when_budget_exhausted() {
    // Deterministic OOM-valve check independent of tiering: once the thread-local
    // GC heap holds MAX_LIVE_NATIVE_OBJECTS live objects, boajit_rt_alloc must
    // allocate NOTHING and hand back a NULL payload (the bail signal the backend
    // codegen turns into a whole-unit deopt).
    // SAFETY: clean baseline; nothing live is used afterwards.
    unsafe { collect(&[]) };
    // Fill the heap to exactly the ceiling with unrooted (empty) arrays.
    for _ in 0..MAX_LIVE_NATIVE_OBJECTS {
        let _ = alloc_heap_object(0, ObjKind::Array, Vec::new(), Vec::new());
    }
    assert_eq!(heap_live_count(), MAX_LIVE_NATIVE_OBJECTS);

    // At the ceiling, the next allocation bails: NULL payload, nothing allocated.
    let mut out = JitValue::undefined();
    // SAFETY: `&mut out` is a valid, aligned, writable single JitValue slot.
    unsafe { boajit_rt_alloc(&mut out as *mut JitValue, 3, 0) };
    assert_eq!(out.payload, 0, "budget-exhausted alloc must return a NULL payload");
    assert_eq!(
        heap_live_count(),
        MAX_LIVE_NATIVE_OBJECTS,
        "a budget-exhausted alloc must not grow the heap"
    );

    // Reclaim the ceiling so it doesn't leak into sibling tests on this thread.
    // SAFETY: none of the ceiling arrays are used after this collection.
    unsafe { collect(&[]) };
    assert_eq!(heap_live_count(), 0);

    // With headroom again, allocation resumes normally (non-NULL payload).
    let mut out2 = JitValue::undefined();
    // SAFETY: `&mut out2` is a valid, aligned, writable single JitValue slot.
    unsafe { boajit_rt_alloc(&mut out2 as *mut JitValue, 2, 0) };
    assert_ne!(out2.payload, 0, "with headroom, alloc must succeed");
    let out2_ptr = resolve_live_heap_ptr_mut(out2.payload).expect("live out2");
    // SAFETY: `out2` owns a live object from boajit_rt_alloc; reclaim it once.
    unsafe { reclaim(out2_ptr) };
    assert_eq!(heap_live_count(), 0);
}

#[test]
fn boajit_rt_alloc_builds_an_object_whose_keys_round_trip() {
    // A non-zero shape_id must allocate an ObjKind::Object whose property names
    // are reconstructed (in own-property order) from the shape registry, so the
    // value marshals back to boa with the original keys. This is the runtime half
    // of native `o.x` (the shape id is threaded through the alloc ABI).
    // SAFETY: clean baseline; nothing live is used afterwards.
    unsafe { collect(&[]) };
    crate::value::shape::reset();
    let keys = ["x".to_string(), "y".to_string()];
    let shape_id = crate::value::shape::register(&keys);
    assert!(shape_id != 0, "object shapes are never the array id");

    let mut out = JitValue::undefined();
    // SAFETY: `&mut out` is a valid, aligned, writable single JitValue slot.
    unsafe { boajit_rt_alloc(&mut out as *mut JitValue, 2, shape_id) };
    assert_ne!(out.payload, 0, "object alloc must succeed");
    assert_eq!(out.tag, ValueTag::Object as u32);

    // Inspect the allocated object: it must carry the shape id and the two keys
    // in registration order, backing 2 undefined slots.
    let hdr = resolve_live_heap_ptr_mut(out.payload).expect("live boajit_rt_alloc object");
    // SAFETY: `hdr` owns the live prefixed `ObjHeader` returned by `boajit_rt_alloc` above.
    let got: Vec<String> = unsafe {
        assert_eq!(heap_object_kind(hdr), ObjKind::Object);
        assert_eq!((*hdr).shape_id, shape_id);
        assert_eq!((*hdr).len, 2);
        heap_object_keys(hdr)
            .iter()
            .map(|k| match k {
                SlotKey::Name(n) => n.clone(),
                SlotKey::Index(i) => i.to_string(),
            })
            .collect()
    };
    assert_eq!(got, keys, "reconstructed keys must match registration order");

    // SAFETY: `out` owns a live object; reclaim it exactly once.
    unsafe { reclaim(hdr) };
    assert_eq!(heap_live_count(), 0);
}

#[test]
fn boajit_rt_alloc_fails_closed_on_shape_count_mismatch() {
    // If the count does not match the shape's key count (a corrupted-input
    // invariant break), the helper must fail closed with a NULL payload rather
    // than allocate a malformed object.
    // SAFETY: clean baseline; nothing live is used afterwards.
    unsafe { collect(&[]) };
    crate::value::shape::reset();
    let shape_id = crate::value::shape::register(&["a".to_string(), "b".to_string()]);

    let mut out = JitValue::undefined();
    // SAFETY: `&mut out` is a valid, aligned, writable single JitValue slot.
    unsafe { boajit_rt_alloc(&mut out as *mut JitValue, 1, shape_id) };
    assert_eq!(out.payload, 0, "count/shape mismatch must fail closed (NULL)");
    assert_eq!(heap_live_count(), 0, "nothing must be allocated on the fail-closed path");
}

#[test]
fn rope_string_o1_concatenation_and_flatten() {
    let mut rope = RopeString::empty();
    assert_eq!(rope.len(), 0);
    assert!(rope.is_empty());

    let part1 = RopeString::from_slice("Hello");
    let part2 = RopeString::from_slice(", ");
    let part3 = RopeString::from_slice("World!");
    let joined = &(&part1 + &part2) + &part3;
    assert_eq!(joined.len(), 13);
    assert_eq!(joined.flatten(), "Hello, World!");

    // High-frequency loop concatenation
    for i in 0..1000 {
        let chunk = RopeString::from_string(format!("{i:x}"));
        rope = RopeString::concat(&rope, &chunk);
    }
    let flat = rope.flatten();
    let expected: String = (0..1000).map(|i| format!("{i:x}")).collect();
    assert_eq!(flat, expected);
    assert_eq!(rope.len(), expected.len());
}

#[test]
fn simd_swar_string_equality_tests_whole_words_and_tails() {
    let test_cases = [
            ("", ""),
            ("a", "a"),
            ("ab", "ab"),
            ("abc", "abc"),
            ("abcd", "abcd"),
            ("abcdefg", "abcdefg"),
            ("01234567", "01234567"), // exactly 8 bytes
            ("0123456789", "0123456789"), // 10 bytes (8-byte SWAR word + overlapping tail)
            ("0123456789abcdef", "0123456789abcdef"), // 16 bytes (SSE2 / u128 word)
            (
                "The quick brown fox jumps over the lazy dog",
                "The quick brown fox jumps over the lazy dog",
            ), // 43 bytes (AVX2 / multi-word)
            (
                "A very long sentence to exercise multi-word SIMD and SWAR comparisons across aligned and unaligned boundaries.",
                "A very long sentence to exercise multi-word SIMD and SWAR comparisons across aligned and unaligned boundaries.",
            ),
        ];

    for (a, b) in test_cases {
        assert!(
            string_eq_simd_swar(a.as_bytes(), b.as_bytes()),
            "identical strings must be equal: {a:?}"
        );

        let rope_a = RopeString::from_slice(a);
        let rope_b = RopeString::from_slice(b);
        assert_eq!(rope_a, rope_b);
        assert!(rope_a.eq_str(b));
    }

    // Mismatches at different offsets across word boundaries
    let diff_cases = [
        ("a", "b"),
        ("abcd", "abce"),
        ("01234567", "0123456X"),
        ("01234567", "X1234567"),
        ("0123456789abcdef", "0123456789abcdeX"),
        ("0123456789abcdef", "X123456789abcdef"),
        (
            "The quick brown fox jumps over the lazy dog",
            "The quick brown fox jumps over the lazy doX",
        ),
        (
            "The quick brown fox jumps over the lazy dog",
            "The quick brown fox jumps over the lazy dog!",
        ),
    ];

    for (a, b) in diff_cases {
        assert!(
            !string_eq_simd_swar(a.as_bytes(), b.as_bytes()),
            "differing strings must not be equal: {a:?} vs {b:?}"
        );
        assert_ne!(RopeString::from_slice(a), RopeString::from_slice(b));
    }
}

#[test]
fn context_record_layout_assertions() {
    assert_eq!(offset_of!(ContextRecord, header), ContextRecord::HEADER_OFFSET);
    assert_eq!(offset_of!(ContextRecord, parent_context), ContextRecord::PARENT_CONTEXT_OFFSET);
    assert_eq!(offset_of!(ContextRecord, slot_count), ContextRecord::SLOT_COUNT_OFFSET);
    assert_eq!(offset_of!(ContextRecord, _pad), 36);
    assert_eq!(size_of::<ContextRecord>(), 40);
    assert_eq!(align_of::<ContextRecord>(), 8);
}

#[test]
fn context_record_slots_and_scope_chain() {
    let parent = ContextRecord::new(core::ptr::null_mut(), &[JitValue::int(10), JitValue::int(20)]);
    assert!(!parent.is_null());
    // SAFETY: `parent` was freshly constructed by `ContextRecord::new` and stays live.
    unsafe {
        assert_eq!((*parent).header.shape_id, CONTEXT_SHAPE_ID);
        assert_eq!((*parent).slot_count, 2);
        assert_eq!(ContextRecord::get_slot(parent, 0, 0).as_int(), Some(10));
        assert_eq!(ContextRecord::get_slot(parent, 0, 1).as_int(), Some(20));
    }

    let child = ContextRecord::new(parent, &[JitValue::int(30)]);
    assert!(!child.is_null());
    // SAFETY: Both `child` and its `parent` link remain live prior to `collect(&[])`.
    unsafe {
        assert_eq!((*child).parent_context, parent);
        assert_eq!(ContextRecord::get_slot(child, 0, 0).as_int(), Some(30));
        assert_eq!(ContextRecord::get_slot(child, 1, 0).as_int(), Some(10));
        assert_eq!(ContextRecord::get_slot(child, 1, 1).as_int(), Some(20));

        // Set slot on parent scope via child
        ContextRecord::set_slot(child, 1, 0, JitValue::int(99));
        assert_eq!(ContextRecord::get_slot(parent, 0, 0).as_int(), Some(99));

        // Out-of-bounds queries return undefined
        assert!(ContextRecord::get_slot(child, 2, 0).to_js().is_undefined());
        assert!(ContextRecord::get_slot(child, 0, 5).to_js().is_undefined());
    }

    // SAFETY: Neither `parent` nor `child` is accessed after this cleanup collection.
    unsafe { collect(&[]) };
}

#[test]
fn eden_alloc_and_reset() {
    let mut eden = Eden::new(4096);
    let ptr1 = eden.try_alloc(2, 0).expect("alloc object");
    let parent_ctx =
        eden.try_alloc_context(core::ptr::null_mut(), 3).expect("alloc parent context");
    let child_ctx = eden.try_alloc_context(parent_ctx, 1).expect("alloc child context");

    assert!(eden.contains(ptr1));
    assert!(eden.contains(parent_ctx.cast::<ObjHeader>()));
    assert!(eden.contains(child_ctx.cast::<ObjHeader>()));

    // SAFETY: `parent_ctx` and `child_ctx` are valid initialized `ContextRecord`s inside `eden`.
    unsafe {
        assert_eq!((*parent_ctx).header.shape_id, CONTEXT_SHAPE_ID);
        assert_eq!((*parent_ctx).slot_count, 3);
        assert_eq!((*child_ctx).parent_context, parent_ctx);
    }

    eden.reset();
    let ptr2 = eden.try_alloc(2, 0).expect("alloc after reset");
    assert_eq!(ptr2 as usize, ptr1 as usize, "reset must restore bump pointer to start");
}

#[test]
fn gc_collect_traces_context_record_scope_chain() {
    let mut ctx = Context::default();
    let js = ctx.eval(Source::from_bytes("[100, 200]")).expect("eval array");
    let heap_obj = JitValue::from_js_with_ctx(&js, &mut ctx).expect("marshal object");
    let obj_ptr = resolve_live_heap_ptr_mut(heap_obj.payload).expect("live marshalled array");

    // Create parent context containing heap_obj in slot 0
    let parent = ContextRecord::new(core::ptr::null_mut(), &[heap_obj, JitValue::int(42)]);
    // Create child context pointing to parent
    let child = ContextRecord::new(parent, &[JitValue::int(7)]);

    let initial_heap_count = heap_live_count();
    assert!(initial_heap_count >= 1);

    // SAFETY: `child` begins with a live `ObjHeader` and transitively reaches `parent` and `obj_ptr`.
    unsafe { collect(&[child.cast::<ObjHeader>()]) };

    // SAFETY: Both `parent` and `obj_ptr` survived the rooted mark-sweep pass above.
    unsafe {
        assert_eq!(ContextRecord::get_slot(parent, 0, 0).payload, obj_ptr as u64);
        let hdr = obj_ptr;
        assert_eq!((*hdr).len, 2);
    }

    // SAFETY: No test heap object is dereferenced after this empty-root collection.
    unsafe { collect(&[]) };
    assert_eq!(heap_live_count(), 0);
}

#[test]
fn gc_collect_multi_pass_eden_mark_clearing() {
    // SAFETY: Baseline cleanup before test allocations; zero surviving roots.
    unsafe { collect(&[]) };
    assert_eq!(heap_live_count(), 0);

    // Allocate a ContextRecord in the Eden nursery
    let ctx = thread_eden_alloc_context(core::ptr::null_mut(), 2).expect("alloc context in eden");
    let ctx_hdr = ctx.cast::<ObjHeader>();

    // Pass 1: allocate a heap object and store it into slot 0 of the Eden context record
    let val1 = alloc_heap_object(0, ObjKind::Array, Vec::new(), vec![JitValue::int(10)]);
    // SAFETY: `ctx` is a valid live 2-slot Eden `ContextRecord`.
    unsafe {
        ContextRecord::set_slot(ctx, 0, 0, val1);
    }
    assert_eq!(heap_live_count(), 1);

    // SAFETY: `ctx_hdr` is a valid live Eden `ObjHeader` root referencing `val1`.
    unsafe { collect(&[ctx_hdr]) };
    assert_eq!(heap_live_count(), 1, "val1 must survive first collect");

    // Pass 2: allocate a second heap object and store it into slot 1 of the Eden context record
    let val2 = alloc_heap_object(0, ObjKind::Array, Vec::new(), vec![JitValue::int(20)]);
    // SAFETY: `ctx` remains valid in Eden after the rooted collection above.
    unsafe {
        ContextRecord::set_slot(ctx, 0, 1, val2);
    }
    assert_eq!(heap_live_count(), 2);

    // SAFETY: `ctx_hdr` remains a valid Eden root referencing both `val1` and `val2`.
    unsafe { collect(&[ctx_hdr]) };
    assert_eq!(
        heap_live_count(),
        2,
        "val1 and val2 must survive second collect after eden mark clearing"
    );

    // SAFETY: `ctx`, `val1`, and `val2` all survived the second rooted collection.
    unsafe {
        let slot0 = ContextRecord::get_slot(ctx, 0, 0);
        let slot1 = ContextRecord::get_slot(ctx, 0, 1);
        assert_eq!(slot0.payload, val1.payload);
        assert_eq!(slot1.payload, val2.payload);
    }

    // SAFETY: No test heap or nursery object is used after this final cleanup.
    unsafe { collect(&[]) };
    assert_eq!(heap_live_count(), 0);
}

#[test]
fn gc_collect_marks_nursery_array_object_and_survives_mark_clearing() {
    // SAFETY: Baseline cleanup before test allocations; zero surviving roots.
    unsafe { collect(&[]) };
    assert_eq!(heap_live_count(), 0);
    thread_eden_reset();

    // Allocate an ARRAY object (shape_id 0) in the Eden nursery — the exact
    // shape the Tier-2 JIT bump-pointer fast path now produces (an ObjHeader
    // followed by inline `undefined` slots).
    let root = thread_eden_alloc(2, 0).expect("alloc array object in eden");
    assert!(is_eden_ptr(root), "root must live in the thread nursery");
    // SAFETY: `root` is a freshly allocated 2-slot array `ObjHeader` in this thread's Eden nursery.
    unsafe {
        assert_eq!((*root).shape_id, 0);
        assert_eq!((*root).len, 2);
        assert_eq!((*root).cap, 2);
    }

    let val1 = alloc_heap_object(0, ObjKind::Array, Vec::new(), vec![JitValue::int(10)]);
    // SAFETY: `root` owns 2 writable inline `JitValue` slots directly after `ObjHeader`.
    unsafe {
        let slots = root.byte_add(core::mem::size_of::<ObjHeader>()).cast::<JitValue>();
        *slots.add(0) = val1;
    }
    assert_eq!(heap_live_count(), 1);
    // SAFETY: `root` is a live Eden `ObjHeader` root keeping `val1` reachable.
    unsafe { collect(&[root]) };
    assert_eq!(
        heap_live_count(),
        1,
        "the heap child reachable through the nursery root must survive"
    );

    let val2 = alloc_heap_object(0, ObjKind::Array, Vec::new(), vec![JitValue::int(20)]);
    // SAFETY: `root` and its slot 1 remain valid in Eden across non-empty-root collections.
    unsafe {
        let slots = root.byte_add(core::mem::size_of::<ObjHeader>()).cast::<JitValue>();
        *slots.add(1) = val2;
    }
    assert_eq!(heap_live_count(), 2);
    // SAFETY: `root` is a live Eden `ObjHeader` root referencing both `val1` and `val2`.
    unsafe { collect(&[root]) };
    assert_eq!(heap_live_count(), 2, "both heap children must survive after nursery mark clearing");

    // SAFETY: `root`, `val1`, and `val2` all remain live after the rooted collection above.
    unsafe {
        let slots = root.byte_add(core::mem::size_of::<ObjHeader>()).cast::<JitValue>();
        assert_eq!((*slots.add(0)).payload, val1.payload);
        assert_eq!((*slots.add(1)).payload, val2.payload);
    }

    // SAFETY: No pointers are dereferenced after this boundary cleanup collection.
    unsafe { collect(&[]) };
    assert_eq!(heap_live_count(), 0);
}

#[test]
fn eden_try_alloc_context_overflow_returns_none() {
    let mut eden = Eden::new(4096);
    let state_ptr = eden.state_raw_ptr();
    // SAFETY: `state_ptr` points to `eden`'s live `NurseryState`.
    let before_cur = unsafe { core::ptr::addr_of!((*state_ptr).current).read() };
    assert!(eden.try_alloc_context(core::ptr::null_mut(), usize::MAX).is_none());
    assert!(eden.try_alloc_context(core::ptr::null_mut(), (u32::MAX as usize) + 1).is_none());
    // SAFETY: `state_ptr` points to `eden`'s live `NurseryState`.
    let after_cur = unsafe { core::ptr::addr_of!((*state_ptr).current).read() };
    assert_eq!(before_cur, after_cur, "failed try_alloc_context must not advance bump pointer");
}

#[test]
fn gc_pin_guard_defers_collect_and_eden_reset_until_outermost_drop() {
    // SAFETY: Baseline cleanup before test allocations.
    unsafe { collect(&[]) };
    thread_eden_reset();
    let obj = alloc_heap_object(0, ObjKind::Array, Vec::new(), vec![JitValue::i32(7)]);
    let eden_hdr = thread_eden_alloc(2, 0).expect("alloc in eden");
    assert_eq!(heap_live_count(), 1);
    assert!(is_valid_live_heap_ptr(obj.payload));
    assert!(is_valid_live_heap_ptr(eden_hdr as usize as u64));

    {
        let _outer = GcPinGuard::enter();
        {
            let _inner = GcPinGuard::enter();
            // SAFETY: Pinned by `_outer` and `_inner`; `collect(&[])` must defer.
            unsafe { collect(&[]) };
            thread_eden_reset();
            assert_eq!(heap_live_count(), 1, "inner pin must retain GC heap objects");
            assert!(is_eden_ptr(eden_hdr), "inner pin must retain live Eden allocations");
        }
        assert_eq!(heap_live_count(), 1, "outer pin must keep deferred collect pending");
        assert!(is_eden_ptr(eden_hdr), "outer pin must keep Eden un-reset");
    }

    assert_eq!(heap_live_count(), 0, "dropping outermost GcPinGuard must run deferred collect");
    assert!(!is_eden_ptr(eden_hdr), "deferred collect must reset Eden once unpinned");
    assert!(!is_valid_live_heap_ptr(obj.payload));
    assert!(!is_valid_live_heap_ptr(0));
    assert!(!is_valid_live_heap_ptr(obj.payload | 1));
}

#[test]
fn boajit_rt_alloc_rejects_negative_and_oversized_counts_without_panicking() {
    // SAFETY: Baseline cleanup before test allocations.
    unsafe { collect(&[]) };
    let mut out = JitValue::i32(123);
    // SAFETY: `out` is a valid aligned writable `JitValue` slot.
    unsafe { boajit_rt_alloc(&raw mut out, -1, TYPED_ARRAY_INT32_SHAPE_ID) };
    assert_eq!(out.payload, 0, "negative count must return bail payload");

    // SAFETY: `out` is a valid aligned writable `JitValue` slot.
    unsafe { boajit_rt_alloc(&raw mut out, (MAX_NATIVE_ALLOC_ELEMS + 1) as i32, 0) };
    assert_eq!(out.payload, 0, "oversized array count must return bail payload");

    // SAFETY: `out` is a valid aligned writable `JitValue` slot.
    unsafe { boajit_rt_alloc(&raw mut out, 536_870_912, TYPED_ARRAY_FLOAT64_SHAPE_ID) };
    assert_eq!(out.payload, 0, "u32-overflowing typed array count must return bail payload");

    // SAFETY: Null `out` pointer must be ignored safely without panicking.
    unsafe { boajit_rt_alloc(core::ptr::null_mut(), 4, 0) };
}

#[test]
fn static_string_pool_and_shape_epoch_invariants() {
    let ptr = try_get_or_intern_static_string("audit_intern_probe").expect("intern probe");
    assert!(is_static_string_ptr(ptr));
    assert!(is_valid_live_heap_ptr(ptr));
    assert_eq!(
        try_get_or_intern_static_string("audit_intern_probe"),
        Some(ptr),
        "duplicate intern must reuse existing pointer"
    );

    shape::reset();
    let e0 = shape::registry_epoch();
    let sid = shape::register(&["alpha".to_string(), "beta".to_string()]);
    let e1 = shape::registry_epoch();
    assert_ne!(e0, e1, "registering a new shape must advance registry_epoch");
    let sid_dup = shape::register(&["alpha".to_string(), "beta".to_string()]);
    assert_eq!(sid, sid_dup);
    assert_eq!(shape::registry_epoch(), e1, "duplicate shape lookup must not churn epoch");

    shape::record_slot_type(sid, 0, crate::jit::ir::IrType::I32);
    let e2 = shape::registry_epoch();
    assert_ne!(e1, e2, "recording a new slot type must advance registry_epoch");
    shape::record_slot_type(sid, 0, crate::jit::ir::IrType::F64);
    let e3 = shape::registry_epoch();
    assert_ne!(e2, e3, "promoting slot type I32 -> F64 must advance registry_epoch");
}
