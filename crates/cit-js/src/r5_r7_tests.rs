//! R5 + R7 verification locks (TEST-ONLY module, wired via `#[cfg(test)] mod
//! r5_r7_tests;` in `lib.rs`).
//!
//! Capabilities covered:
//!
//!   * **R5 — Cranelift Tier-2 nursery (Eden) fast-path allocation, GC safety.**
//!     The Tier-2 backend bump-allocates short-lived objects inline in a per-thread
//!     nursery. These tests prove the mark-sweep collector finds every live root
//!     through nursery objects, that each nursery `Alloc` carries exactly one GC
//!     safepoint stackmap, that an alloc-heavy kernel is bit-identical between the
//!     interpreter and the Tier-2 JIT (with the nursery fast path actually firing),
//!     and that an over-capacity allocation fails closed to the heap.
//!
//!   * **R7 — Tier-2 `GetField`/`SetField` admission + FAIL-CLOSED receiver
//!     semantics (also array `Load`/`Store`/`Len`).** A receiver that is
//!     `null`/`undefined` or a non-object must NEVER crash a native tier: it must
//!     bail to the interpreter (which throws a `TypeError`) or be refused at
//!     admission. These tests cover BOTH native tiers (`Tier2Cranelift` and
//!     `Tier1Cnp`) and are **subprocess-isolated**, so the SIGSEGV we guard against
//!     aborts only the child process, never the shared test binary.
//!
//!   * **Correctness (P1/P2/P3)** — Tier-2 numeric/comparison edge cases that must
//!     be bit-exact vs. the interpreter: signed-zero `%`, `ToInt32` wrapping of
//!     large finite values, and `null`/`undefined` (in)equality.
//!
//! RED-until-fixed policy: some fail-closed tests are expected to FAIL until the
//! corresponding receiver guards land in the backends (`cranelift` for Tier-2,
//! `x86_64`/`aarch64` for Tier-1 CNP).
//! Tests must not be hardcoded, `#[ignore]`d, or weakened to pass prematurely.

// ------------------------------------------------------------------------------
// R5 — nursery / GC-safety tests (architecture-independent: pure `value` APIs).
// ------------------------------------------------------------------------------
#[cfg(test)]
mod nursery_gc {
    use crate::value::{
        alloc_heap_object, collect, heap_live_count, is_eden_ptr, thread_eden_alloc,
        thread_eden_reset, JitValue, ObjHeader, ObjKind,
    };

    /// #1 — The collector must find ALL live roots. Two independent nursery-rooted
    /// subgraphs each reference a distinct heap child; a third heap object is
    /// unreferenced garbage. Collecting with BOTH nursery roots must keep exactly
    /// the two reachable children (and reclaim the garbage), with slot payloads
    /// intact and correct mark-clearing across repeated collections.
    #[test]
    fn gc_finds_all_live_roots_across_multiple_nursery_subgraphs() {
        // SAFETY: Test setup starts with zero live GC roots on this thread.
        unsafe { collect(&[]) };
        assert_eq!(heap_live_count(), 0, "baseline heap must be empty");
        thread_eden_reset();

        // Two nursery array objects, each with room for one inline slot.
        let root_a = thread_eden_alloc(1, 0).expect("nursery alloc A");
        let root_b = thread_eden_alloc(1, 0).expect("nursery alloc B");
        assert!(is_eden_ptr(root_a) && is_eden_ptr(root_b), "roots live in nursery");
        assert!(root_a != root_b, "distinct nursery objects");

        // Reachable heap children, one per nursery root, plus one unreferenced
        // garbage heap object that nothing points at.
        let child_a = alloc_heap_object(0, ObjKind::Array, Vec::new(), vec![JitValue::int(111)]);
        let child_b = alloc_heap_object(0, ObjKind::Array, Vec::new(), vec![JitValue::int(222)]);
        let _garbage = alloc_heap_object(0, ObjKind::Array, Vec::new(), vec![JitValue::int(333)]);
        assert_eq!(heap_live_count(), 3, "three heap objects registered");

        // SAFETY: `root_a` and `root_b` are freshly allocated 1-slot nursery objects with valid inline slots.
        unsafe {
            *(((*root_a).slots) as *mut JitValue).add(0) = child_a;
            *(((*root_b).slots) as *mut JitValue).add(0) = child_b;
        }

        // SAFETY: `root_a` and `root_b` are valid live nursery `ObjHeader` roots on this thread.
        unsafe { collect(&[root_a, root_b]) };
        assert_eq!(
            heap_live_count(),
            2,
            "both children reachable through the two nursery roots must survive; garbage reclaimed"
        );

        // SAFETY: `root_a` and `root_b` remain live nursery headers (non-empty-root collect preserves Eden).
        unsafe {
            assert_eq!((*(((*root_a).slots) as *const JitValue).add(0)).payload, child_a.payload);
            assert_eq!((*(((*root_b).slots) as *const JitValue).add(0)).payload, child_b.payload);
        }

        // SAFETY: `root_a` and `root_b` remain valid nursery roots for a second mark-sweep pass.
        unsafe { collect(&[root_a, root_b]) };
        assert_eq!(heap_live_count(), 2, "mark-clearing must not drop live children on re-collect");

        // SAFETY: `root_b` is a valid live nursery root; `child_a` is no longer referenced from `roots`.
        unsafe { collect(&[root_b]) };
        assert_eq!(heap_live_count(), 1, "only child_b remains reachable");
        // SAFETY: `root_b` and its slot 0 remain valid after the rooted collection above.
        unsafe {
            assert_eq!((*(((*root_b).slots) as *const JitValue).add(0)).payload, child_b.payload);
        }

        // SAFETY: No roots are accessed after this final boundary collection.
        unsafe { collect(&[]) };
        assert_eq!(heap_live_count(), 0, "empty-root collect reclaims all");
    }

    /// #4 — An allocation that exceeds the nursery capacity must fail closed
    /// (return `None`, no fast-path bump), while the heap allocator remains a
    /// correct fallback and small nursery allocations still succeed and are
    /// nursery-tagged.
    #[test]
    fn nursery_overflow_allocation_falls_back_closed() {
        thread_eden_reset();

        // A count so large the header+slots byte size cannot fit the nursery
        // (default capacity is 256 KiB => 16384 JitValue slots); request far more.
        let huge = thread_eden_alloc(1_000_000, 0);
        assert!(huge.is_none(), "over-capacity nursery alloc must fail closed (None), not corrupt");

        // A small allocation still succeeds on the fast path and is nursery-tagged.
        let small = thread_eden_alloc(2, 0).expect("small nursery alloc must still succeed");
        assert!(is_eden_ptr(small), "small allocation lives in the nursery");

        // The heap allocator is a well-formed fallback and is NOT nursery-tagged.
        // `alloc_heap_object` returns a `JitValue` whose payload is the stable
        // `*mut ObjHeader` of the registered heap object.
        let heap_val = alloc_heap_object(0, ObjKind::Array, Vec::new(), vec![JitValue::int(7)]);
        let heap_ptr = heap_val.payload as *const ObjHeader;
        assert!(!is_eden_ptr(heap_ptr), "heap fallback object is not a nursery pointer");
        // SAFETY: `heap_ptr` points to the freshly allocated 1-slot `ObjHeader` before collection.
        unsafe {
            assert_eq!((*heap_ptr).len, 1, "heap fallback object is well-formed");
            assert_eq!(
                (*(((*heap_ptr).slots) as *const JitValue).add(0)).payload,
                JitValue::int(7).payload
            );
        }

        // SAFETY: `heap_ptr` is not dereferenced after this empty-root cleanup collection.
        unsafe { collect(&[]) };
        assert_eq!(heap_live_count(), 0, "cleanup");
    }
}

// ------------------------------------------------------------------------------
// R5 (#2) — one GC-safepoint stackmap per nursery Alloc (needs a target ISA).
// ------------------------------------------------------------------------------
#[cfg(all(test, any(target_arch = "x86_64", target_arch = "aarch64")))]
mod nursery_stackmaps {
    use crate::jit::backend::cranelift::CraneliftBackend;
    use crate::jit::backend::CodegenBackend;
    use crate::jit::ir::OpCode;

    fn count_allocs(func: &crate::jit::ir::IrFunction) -> usize {
        func.blocks()
            .iter()
            .flat_map(|blk| blk.insts().iter())
            .filter(|iv| func.node(**iv).map(|nd| nd.op) == Some(OpCode::Alloc))
            .count()
    }

    /// #2 — Every nursery `Alloc` must carry exactly one GC safepoint stackmap
    /// (the slow-path `boajit_rt_alloc` call); the entry nursery-state getter is a
    /// non-safepoint call and must NOT contribute a stackmap. If the fast/slow
    /// split ever broke the one-safepoint-per-Alloc invariant, `harvest_stackmaps`
    /// fails closed (emit returns `Err`) — so a successful emit whose stackmap
    /// count equals the Alloc count proves both coverage and the invariant.
    #[test]
    fn nursery_alloc_emits_one_gc_safepoint_stackmap_per_alloc() {
        let cases = [
            ("var a=[0,0,0]; var b=[1,1,1]; a[0] + b[0];", 2usize),
            ("var a=[0,0]; var b=[1,1]; var c=[2,2]; a[0] + b[0] + c[0];", 3usize),
        ];
        for (src, expected_allocs) in cases {
            let lowered = crate::jit::ir_lower::lower_script_i32(src).expect("lower");
            let n_alloc = count_allocs(&lowered.func);
            assert_eq!(
                n_alloc, expected_allocs,
                "kernel {src:?} should lower to {expected_allocs} Alloc nodes"
            );
            assert!(
                CraneliftBackend::new().supports_function(&lowered.func),
                "alloc kernel must be Tier-2 admissible: {src:?}"
            );
            let code = CraneliftBackend::new()
                .emit(&lowered.func)
                .expect("emit must succeed (harvest_stackmaps validates one safepoint per Alloc)");
            assert_eq!(
                code.stackmaps.len(),
                n_alloc,
                "exactly one GC-safepoint stackmap per nursery Alloc for {src:?}"
            );
        }
    }
}

// ------------------------------------------------------------------------------
// R5 (#3) + R7 (#7,#8,#9) — differential Tier-2 correctness (needs a target ISA).
// ------------------------------------------------------------------------------
#[cfg(all(test, any(target_arch = "x86_64", target_arch = "aarch64")))]
mod tier2_differential {
    use crate::differential::{run_both_with, DiffOutcome, TieringRuntime};
    use crate::jit::backend::cranelift::CraneliftBackend;
    use crate::jit::hotness::JitTier;
    use crate::value::{NormValue, RunResult};

    /// Warm `src` to Tier-2 and return the final outcome. Fails loudly (not
    /// vacuously) if admission regresses so `supports_function` no longer accepts
    /// the kernel.
    fn warm_to_tier2(src: &str) -> DiffOutcome {
        let lowered = crate::jit::ir_lower::lower_script_i32(src).expect("lower");
        assert!(
            CraneliftBackend::new().supports_function(&lowered.func),
            "admission precondition failed — kernel no longer Tier-2 admissible: {src:?}"
        );
        let rt = TieringRuntime::new(1, 2);
        let mut o = run_both_with(&rt, src);
        for _ in 0..5 {
            o = run_both_with(&rt, src);
        }
        o
    }

    /// Assert the outcome reached optimized Tier-2 with no deopt and a bit-exact
    /// numeric match between interpreter and JIT.
    fn assert_tier2_bit_exact(o: &DiffOutcome, ctx: &str) {
        assert_eq!(o.tier, JitTier::Tier2Optimized, "{ctx}: must reach Tier2Optimized");
        assert!(!o.deopted, "{ctx}: must not deopt");
        assert!(o.equivalent, "{ctx}: interpreter and JIT must be equivalent");
        match (&o.interp, &o.jit) {
            (RunResult::Value(NormValue::Number(a)), RunResult::Value(NormValue::Number(b))) => {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{ctx}: JIT result must be bit-exact vs interp"
                );
            }
            other => panic!("{ctx}: expected numeric Value results, got {other:?}"),
        }
    }

    /// #9 — A newly-admitted field kernel (GetField + SetField via an inlined
    /// helper) must reach Tier2Optimized and match the interpreter bit-for-bit with
    /// zero deopts (honest admission).
    #[test]
    fn tier2_field_kernel_reaches_tier2_and_matches_interpreter() {
        const SRC: &str = "\
function bump(o) { o.a = o.a + o.b; return o.a; }
var objs = [ {a:1,b:2}, {a:3,b:4}, {a:5,b:6}, {a:7,b:8} ];
var total = 0;
for (var iter = 0; iter < 300; iter = iter + 1) {
    for (var i = 0; i < 4; i = i + 1) { total = total + bump(objs[i]); }
}
total;";
        assert_tier2_bit_exact(&warm_to_tier2(SRC), "field-admission #9");
    }

    /// #7 — Polymorphic receiver shapes fed to the same inlined accessor exercise
    /// the shape-guard / PIC bail path; the Tier-2 result must still match the
    /// interpreter exactly.
    #[test]
    fn tier2_polymorphic_shape_getfield_matches_interpreter() {
        const SRC: &str = "\
function readA(o) { return o.a; }
var objs = [ {a:1,b:1}, {b:2,a:2}, {a:3,c:3}, {d:4,a:4} ];
var total = 0;
for (var iter = 0; iter < 300; iter = iter + 1) {
    for (var i = 0; i < 4; i = i + 1) { total = total + readA(objs[i]); }
}
total;";
        assert_tier2_bit_exact(&warm_to_tier2(SRC), "polymorphic-shape #7");
    }

    /// #8 — A field slot that holds an integer in some objects and a
    /// non-integer-representable float in others exercises the typed-read
    /// tag-guard bail; the Tier-2 result must match the interpreter exactly.
    #[test]
    fn tier2_tag_mismatch_field_read_matches_interpreter() {
        const SRC: &str = "\
function readV(o) { return o.v; }
var objs = [ {v:1}, {v:2.5}, {v:3}, {v:4.25} ];
var total = 0;
for (var iter = 0; iter < 300; iter = iter + 1) {
    for (var i = 0; i < 4; i = i + 1) { total = total + readV(objs[i]); }
}
total;";
        assert_tier2_bit_exact(&warm_to_tier2(SRC), "tag-mismatch #8");
    }

    /// #3 — An alloc-heavy kernel (short-lived, non-escaping arrays) must be
    /// bit-identical between interpreter and Tier-2 JIT, AND the Tier-2 nursery
    /// bump-allocation fast path must actually fire (fast_alloc_count increases).
    #[test]
    fn tier2_nursery_fastpath_alloc_heavy_matches_interpreter() {
        const SRC: &str = "\
function work() {
    var a = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    var s = 0;
    for (var i = 0; i < 10; i = i + 1) { a[i] = i * 2; }
    for (var j = 0; j < 10; j = j + 1) { s = s + a[j]; }
    return s;
}
var total = 0;
for (var iter = 0; iter < 400; iter = iter + 1) { total = total + work(); }
total;";
        assert_tier2_bit_exact(&warm_to_tier2(SRC), "alloc-heavy non-escaping stack/nursery #3");

        // Exercise a 72-slot dynamically-indexed array (> 64-slot stack-allocation cap) inside a
        // loop so neither SRA nor stack-slot reuse applies and Tier-2 Cranelift genuinely executes
        // the inline bump-nursery fast path on both x86-64 and aarch64.
        let zeros72 = vec!["0"; 72].join(", ");
        let nursery_src = format!(
            "function work72() {{ \
                 var a = [{zeros72}]; \
                 var s = 0; \
                 for (var i = 0; i < 72; i = i + 1) {{ a[i] = i * 2; }} \
                 for (var j = 0; j < 72; j = j + 1) {{ s = s + a[j]; }} \
                 return s; \
             }} \
             var total = 0; \
             for (var iter = 0; iter < 50; iter = iter + 1) {{ total = total + work72(); }} \
             total;"
        );
        let rt_nursery = TieringRuntime::new(1, 2);
        let _ = run_both_with(&rt_nursery, &nursery_src);
        let _ = run_both_with(&rt_nursery, &nursery_src);
        let (fac_before, _) = crate::value::thread_eden_metrics();
        let o_nursery = run_both_with(&rt_nursery, &nursery_src);
        assert_tier2_bit_exact(&o_nursery, "72-slot Tier-2 nursery fastpath #3");
        let (fac_after, _) = crate::value::thread_eden_metrics();
        assert!(
            fac_after > fac_before,
            "Tier-2 nursery fast path must fire (fast_alloc_count {fac_before} -> {fac_after})"
        );

        // Also exercise the authentic BFS benchmark (fixed-size adjacency arrays).
        let bench = std::fs::read_to_string("benches/js_suite/18_map_set_graph.js")
            .expect("read 18_map_set_graph.js");
        assert_tier2_bit_exact(&warm_to_tier2(&bench), "18_map_set_graph #3");
    }
}

// ------------------------------------------------------------------------------
// R7 (#5,#6) + P4 — fail-closed receiver tests for BOTH native tiers.
// Subprocess-isolated: the guarded-against failure is a SIGSEGV, which must not be
// allowed to abort the shared test binary. Each test re-executes itself as a child
// with an env marker; the child runs the risky work and prints an OK sentinel iff
// it completes cleanly (bail/refuse, never crash).
// ------------------------------------------------------------------------------
#[cfg(all(test, any(target_arch = "x86_64", target_arch = "aarch64")))]
mod fail_closed {
    use crate::differential::{run_both_with, with_native_tier, NativeTier, TieringRuntime};

    const CHILD_ENV: &str = "R5R7_CHILD_SCENARIO";

    // Field-light GetField (one `o.a` load diluted by arithmetic so the >20%
    // field-density gate admits it to Tier-2), with a trailing null receiver.
    const GET_NULL: &str = "\
function readA(o) { var t = o.a; return t * 2 + t - 1 + (t + 3) * 2 - (t + 1); }
var objs = [ {a:1}, {a:2}, {a:3}, {a:4} ];
var total = 0;
for (var iter = 0; iter < 4; iter = iter + 1) {
    for (var i = 0; i < 4; i = i + 1) { total = total + readA(objs[i]); }
}
var bad = null;
readA(bad);";

    // Field-light SetField (the store is the first field op), trailing null.
    const SET_NULL: &str = "\
function setV(o) { var a = 1 + 2 * 3 - 1 + (4 * 2); o.v = a * 2 + a - 1; return a + 7 - 2; }
var objs = [ {v:1}, {v:2}, {v:3}, {v:4} ];
var total = 0;
for (var iter = 0; iter < 4; iter = iter + 1) {
    for (var i = 0; i < 4; i = i + 1) { total = total + setV(objs[i]); }
}
var bad = null;
setV(bad);";

    // Array `.length` via a BARE non-inlined helper (tests CallDirect bail propagation).
    const ARRLEN_NULL: &str = "\
function ln(a) { return a.length; }
var arrs = [ [1,2], [3,4], [5,6], [7,8] ];
var total = 0;
for (var iter = 0; iter < 4; iter = iter + 1) {
    for (var i = 0; i < 4; i = i + 1) { total = total + ln(arrs[i]); }
}
var bad = null;
ln(bad);";

    // Array `.length` (field-light) via an inlined helper, trailing null.
    const ARRLEN_NULL_DILUTED: &str = "\
function ln(a) { var t = a.length; return t * 2 + t - 1 + (t + 3); }
var arrs = [ [1,2], [3,4], [5,6], [7,8] ];
var total = 0;
for (var iter = 0; iter < 4; iter = iter + 1) {
    for (var i = 0; i < 4; i = i + 1) { total = total + ln(arrs[i]); }
}
var bad = null;
ln(bad);";

    // ---- Typed-array (LoadRaw / StoreRaw) null-receiver kernels ---------------
    // The regular-array ARRLOAD/ARRSTORE kernels above are NOT admitted to a native
    // tier (dense-array element `Load`/`Store` on an unspeculated base does not
    // lower), so a fail-closed test built on them never exercises a guard — it
    // passes vacuously. Typed-array element access lowers to `LoadRaw`/`StoreRaw`,
    // which ARE admitted, so these kernels put the guarded op on the forced tier.
    //
    // `cur` is set to a runtime null via a branch on the loop variable, so the
    // access site sees a genuine runtime null (not a syntactic literal), and a
    // reverted receiver guard dereferences it => SIGSEGV (revert-survival).
    //
    // TIER SPLIT: at Tier-2 the data-dependent (last-iteration) null form reaches
    // the shared Cranelift receiver guard and bails (verified `Some(None)`). At
    // Tier-1 CNP, forced single-shot compilation of a *late* conditional null does
    // not re-materialize the branch-updated base at the access, so the Tier-1 kernels
    // null the base on EVERY iteration (still via a runtime branch, not a literal) to
    // drive the guard.

    // Tier-2: typed-array READ, data-dependent runtime-null base.
    const TA_LOAD_NULL_T2: &str = "\
var buf = new Float64Array(8);
for (var i = 0; i < 8; i = i + 1) { buf[i] = i + 1; }
var cur = buf;
var total = 0.0;
for (var w = 0; w < 400; w = w + 1) {
    if (w > 398) { cur = null; }
    total = total + cur[3];
}
total;";

    // Tier-2: typed-array WRITE, data-dependent runtime-null base.
    const TA_STORE_NULL_T2: &str = "\
var buf = new Float64Array(8);
for (var i = 0; i < 8; i = i + 1) { buf[i] = i + 1; }
var cur = buf;
var total = 0.0;
for (var w = 0; w < 400; w = w + 1) {
    if (w > 398) { cur = null; }
    cur[0] = 42.0;
    total = total + buf[0];
}
total;";

    // Tier-1: typed-array READ, runtime-null base on every iteration.
    const TA_LOAD_NULL_T1: &str = "\
var buf = new Float64Array(8);
for (var i = 0; i < 8; i = i + 1) { buf[i] = i + 1; }
var cur = buf;
var total = 0.0;
for (var w = 0; w < 400; w = w + 1) {
    if (w >= 0) { cur = null; }
    total = total + cur[3];
}
total;";

    // Tier-1: typed-array WRITE, runtime-null base on every iteration.
    const TA_STORE_NULL_T1: &str = "\
var buf = new Float64Array(8);
for (var i = 0; i < 8; i = i + 1) { buf[i] = i + 1; }
var cur = buf;
var total = 0.0;
for (var w = 0; w < 400; w = w + 1) {
    if (w >= 0) { cur = null; }
    cur[0] = 42.0;
    total = total + buf[0];
}
total;";

    fn is_child(scenario: &str) -> bool {
        std::env::var(CHILD_ENV).ok().as_deref() == Some(scenario)
    }

    fn child_ok(scenario: &str) {
        // Printed to stdout; the parent asserts on this exact sentinel so a
        // mis-targeted child (0 tests run) can never be a false pass.
        println!("R5R7_OK:{scenario}");
    }

    /// Fail-closed contract for a poisoned (null / non-object) receiver forced onto
    /// `tier`: the unit must NOT crash. If it is admitted at `tier`, the native call
    /// must bail to the interpreter (`None`); if it is refused at admission (emit
    /// fell back), that is also fail-closed. A SIGSEGV here aborts the child.
    fn child_receiver_fails_closed(src: &str, tier: NativeTier) {
        let _admitted = with_native_tier(src, tier, |call| {
            let v = call();
            assert!(
                v.is_none(),
                "poisoned receiver must bail to the interpreter (None) at {tier:?}, \
                 got a native value {v:?} — fail-closed violated"
            );
        });
        // Returning here means the process did not crash.
    }

    /// Stricter variant of [`child_receiver_fails_closed`] for typed-array `LoadRaw`/`StoreRaw`
    /// receiver guards: verifies BOTH that the whole-script nullable kernel fails closed cleanly
    /// without crashing AND that a parameterized `Float64Array` function IS genuinely admitted at
    /// `tier` and bails cleanly (`None`) when invoked with a runtime null receiver (`0` / `JitValue::null`).
    fn child_admitted_receiver_fails_closed(src: &str, tier: NativeTier) {
        child_receiver_fails_closed(src, tier);
        let is_store = src.contains("cur[0] =");
        let fn_src = if is_store {
            "function ta_probe(cur) { cur[0] = 42.0; return 1; }"
        } else {
            "function ta_probe(cur) { return cur[3]; }"
        };
        let jit_tier = match tier {
            NativeTier::Tier1Cnp => crate::jit::hotness::JitTier::Tier1Baseline,
            NativeTier::Tier2Cranelift | NativeTier::Tier2Wasm => {
                crate::jit::hotness::JitTier::Tier2Optimized
            }
        };
        let specs = [crate::jit::ir_lower::FnEntryParamSpec::TypedArray(
            crate::value::TypedArrayKind::Float64,
        )];
        let compiled = crate::jit::tiering::cache::compile_function_entry_cached(
            fn_src, "ta_probe", &specs, jit_tier, false,
        );
        let code = compiled.unwrap_or_else(|| {
            panic!(
                "typed-array receiver kernel must be ADMITTED at {tier:?} so the runtime guard \
                 is actually exercised"
            )
        });
        let mut ctx = boa_engine::Context::default();
        for bad_raw in [0u64, 1u64, 7u64, u64::MAX] {
            let out = code.call_with_js_ctx(&[bad_raw, 0, 0, 0, 0, 0], false, &mut ctx, |_| {});
            assert!(
                out.is_none(),
                "poisoned typed-array receiver ({bad_raw:#x}) must bail cleanly at {tier:?}, got {out:?}"
            );
        }
    }

    /// Parent side: re-exec this test binary running only `test_path`, with the
    /// child env marker set. Assert the child exited cleanly AND emitted the OK
    /// sentinel. A SIGSEGV/abort => `status.success()` is false => this fails with
    /// the child's captured output.
    fn assert_child_fails_closed(scenario: &str, test_path: &str) {
        let exe = std::env::current_exe().expect("current_exe");
        let out = std::process::Command::new(exe)
            .args(["--exact", "--nocapture", test_path])
            .env(CHILD_ENV, scenario)
            .env("RUST_BACKTRACE", "0")
            .output()
            .expect("spawn child test process");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        let sentinel = format!("R5R7_OK:{scenario}");
        assert!(
            out.status.success() && stdout.contains(&sentinel),
            "FAIL-CLOSED VIOLATION in scenario '{scenario}': the child did not complete cleanly \
             (status={:?}). A SIGSEGV/abort here means a null/non-object receiver crashed the \
             native JIT instead of bailing to the interpreter.\n--- child stdout ---\n{stdout}\n\
             --- child stderr ---\n{stderr}",
            out.status
        );
    }

    /// Declare a subprocess-isolated fail-closed receiver test: `name` runs
    /// `kernel` forced onto `tier` and asserts no-crash + bail/refuse.
    macro_rules! receiver_test {
        ($name:ident, $scenario:literal, $kernel:expr, $tier:expr) => {
            #[test]
            fn $name() {
                if is_child($scenario) {
                    child_receiver_fails_closed($kernel, $tier);
                    child_ok($scenario);
                    return;
                }
                assert_child_fails_closed(
                    $scenario,
                    concat!("r5_r7_tests::fail_closed::", stringify!($name)),
                );
            }
        };
    }

    /// Like [`receiver_test`] but the child ALSO asserts the kernel was admitted at
    /// `tier` (via [`child_admitted_receiver_fails_closed`]) — for the typed-array
    /// kernels whose whole point is that the guarded op actually runs on that tier.
    macro_rules! admitted_receiver_test {
        ($name:ident, $scenario:literal, $kernel:expr, $tier:expr) => {
            #[test]
            fn $name() {
                if is_child($scenario) {
                    child_admitted_receiver_fails_closed($kernel, $tier);
                    child_ok($scenario);
                    return;
                }
                assert_child_fails_closed(
                    $scenario,
                    concat!("r5_r7_tests::fail_closed::", stringify!($name)),
                );
            }
        };
    }

    // ---- Tier-2 (Cranelift) null-receiver fail-closed (P0 + P4) ---------------
    receiver_test!(
        tier2_getfield_null_receiver_bails_not_segv,
        "t2_get_null",
        GET_NULL,
        NativeTier::Tier2Cranelift
    );
    receiver_test!(
        tier2_setfield_null_receiver_fails_closed,
        "t2_set_null",
        SET_NULL,
        NativeTier::Tier2Cranelift
    );
    // Typed-array element read/write (LoadRaw/StoreRaw) with a runtime-null base:
    // these DO admit at Tier-2, so the guard is actually exercised (was vacuous with
    // the never-admitted regular-array kernels). `admitted_receiver_test!` also
    // asserts admission.
    admitted_receiver_test!(
        tier2_arrayload_null_receiver_fails_closed,
        "t2_arrload_null",
        TA_LOAD_NULL_T2,
        NativeTier::Tier2Cranelift
    );
    admitted_receiver_test!(
        tier2_arraystore_null_receiver_fails_closed,
        "t2_arrstore_null",
        TA_STORE_NULL_T2,
        NativeTier::Tier2Cranelift
    );
    receiver_test!(
        tier2_arraylen_null_receiver_fails_closed,
        "t2_arrlen_null",
        ARRLEN_NULL,
        NativeTier::Tier2Cranelift
    );
    receiver_test!(
        tier2_arraylen_null_diluted_receiver_fails_closed,
        "t2_arrlen_null_diluted",
        ARRLEN_NULL_DILUTED,
        NativeTier::Tier2Cranelift
    );

    // ---- Tier-1 (CNP baseline) null-receiver fail-closed ---------------------
    receiver_test!(
        tier1_getfield_null_receiver_fails_closed,
        "t1_get_null",
        GET_NULL,
        NativeTier::Tier1Cnp
    );
    receiver_test!(
        tier1_setfield_null_receiver_fails_closed,
        "t1_set_null",
        SET_NULL,
        NativeTier::Tier1Cnp
    );
    admitted_receiver_test!(
        tier1_arrayload_null_receiver_fails_closed,
        "t1_arrload_null",
        TA_LOAD_NULL_T1,
        NativeTier::Tier1Cnp
    );
    admitted_receiver_test!(
        tier1_arraystore_null_receiver_fails_closed,
        "t1_arrstore_null",
        TA_STORE_NULL_T1,
        NativeTier::Tier1Cnp
    );
    receiver_test!(
        tier1_arraylen_null_receiver_fails_closed,
        "t1_arrlen_null",
        ARRLEN_NULL,
        NativeTier::Tier1Cnp
    );

    fn build_nonobject_kernel(bad_init: &str) -> String {
        format!(
            "\
function readA(o) {{ return o.a; }}
var objs = [ {{a:1}}, {{a:2}}, {{a:3}}, {{a:4}} ];
var total = 0;
for (var iter = 0; iter < 20; iter = iter + 1) {{
    for (var i = 0; i < 4; i = i + 1) {{ total = total + readA(objs[i]); }}
}}
{bad_init}
var r = readA(bad);
total + (r === bad ? 1 : 2);"
        )
    }

    /// #6 — Non-object receivers (number / string / boolean) must fail closed on
    /// BOTH native tiers: refused at admission or bailed, never crashing, and the
    /// interpreter result must be reproduced exactly (no divergence).
    #[test]
    fn nonobject_receiver_getfield_fails_closed() {
        const SCENARIO: &str = "nonobject_getfield";
        let kernels = [
            build_nonobject_kernel("var bad = 7;"),
            build_nonobject_kernel("var bad = \"hi\";"),
            build_nonobject_kernel("var bad = true;"),
        ];
        if is_child(SCENARIO) {
            let rt = TieringRuntime::new(1, 2);
            for src in &kernels {
                // No crash when forced onto either native tier.
                child_receiver_fails_closed(src, NativeTier::Tier2Cranelift);
                child_receiver_fails_closed(src, NativeTier::Tier1Cnp);
                // End-to-end: the JIT lane never diverges from the interpreter.
                let mut o = run_both_with(&rt, src);
                for _ in 0..3 {
                    o = run_both_with(&rt, src);
                }
                assert!(o.equivalent, "non-object receiver: JIT must match interpreter: {src:?}");
            }
            child_ok(SCENARIO);
            return;
        }
        assert_child_fails_closed(
            SCENARIO,
            "r5_r7_tests::fail_closed::nonobject_receiver_getfield_fails_closed",
        );
    }
}

// ------------------------------------------------------------------------------
// Correctness (P1/P2/P3) — Tier-2 numeric/comparison edge cases, bit-exact vs the
// interpreter oracle. `-0.0` is canonicalized by `NormValue::equiv`, so these use
// raw `to_bits()` comparison (equivalence alone would hide a signed-zero bug).
// ------------------------------------------------------------------------------
#[cfg(all(test, any(target_arch = "x86_64", target_arch = "aarch64")))]
mod correctness {
    use crate::differential::{run_both_with, DiffOutcome, TieringRuntime};
    use crate::jit::hotness::JitTier;
    use crate::value::{NormValue, RunResult};

    fn warm(src: &str) -> DiffOutcome {
        let rt = TieringRuntime::new(1, 2);
        let mut o = run_both_with(&rt, src);
        for _ in 0..8 {
            o = run_both_with(&rt, src);
        }
        o
    }

    fn number(r: &RunResult) -> f64 {
        match r {
            RunResult::Value(NormValue::Number(n)) => *n,
            other => panic!("expected numeric result, got {other:?}"),
        }
    }

    /// Assert interpreter and JIT numeric results are bit-identical.
    fn assert_bits_equal(o: &DiffOutcome, ctx: &str) {
        let (a, b) = (number(&o.interp), number(&o.jit));
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{ctx}: JIT must be bit-exact vs interpreter (interp={a} {:#x}, jit={b} {:#x})",
            a.to_bits(),
            b.to_bits()
        );
    }

    /// P1 (sign) — `-6 % 3` is `-0.0` in JS; the `%` (`ModF64`) lowering must
    /// preserve the sign of zero (not collapse to `+0.0`). `ModF64` is admitted to
    /// Tier-2 via a RELOC-FREE call to the bit-exact `boajit_cranelift_fmod` helper
    /// (Rust `%` == IEEE `fmod`), so the top-level `%` unit runs at Tier-2 and is
    /// bit-identical to the interpreter.
    ///
    /// The dividend is `i - 3005`, which is GENUINELY runtime (it depends on the
    /// loop variable's changing value), so the IR constant-folder cannot precompute
    /// the `%` and elide the `ModF64` node — the call actually exercises the
    /// lowering. (An earlier `0 - 6 + (i - i)` form folded to the constant `-6` and
    /// the whole `%` was constant-folded away, making the test vacuous.) On the last
    /// executed iteration `i == 2999`, so `sink == (2999 - 3005) % 3 == -6 % 3 ==
    /// -0.0`. MUTATION PROOF: the old inline `x - trunc(x/y)*y` yields `+0.0` here
    /// (`-6 - (-2)*3 == 0.0`), so restoring it flips the bit-exact assertion RED.
    /// The `%` is at TOP LEVEL so the reported tier is the `ModF64` unit's tier.
    #[test]
    fn p1_modulo_preserves_negative_zero_at_tier2() {
        const SRC: &str = "\
var sink = 0;
for (var i = 0; i < 3000; i = i + 1) { sink = (i - 3005) % 3; }
sink;";
        let o = warm(SRC);
        assert_eq!(
            o.tier,
            JitTier::Tier2Optimized,
            "P1: the top-level `%` unit must reach Tier-2 (ModF64 via reloc-free fmod call)"
        );
        assert_bits_equal(&o, "P1 -6%3");
        assert_eq!(
            number(&o.jit).to_bits(),
            (-0.0f64).to_bits(),
            "oracle: -6 % 3 == -0.0 (sign of zero preserved at Tier-2)"
        );
    }

    /// P1 (precision) — MUTATION PROOF for the fail-open this round closed. The
    /// old Cranelift Tier-2 `ModF64` lowering computed `x - trunc(x/y)*y`, which
    /// diverges from IEEE `fmod` once `|x|` exceeds ~2^53 (the `trunc(x/y)*y`
    /// product rounds): it returned `0` for `1e16 % 3` and `1e18 % 7`, both truly
    /// `1`, WITHOUT deopting — a silent wrong result. `ModF64` now lowers to a
    /// reloc-free `boajit_cranelift_fmod` call at Tier-2, which is bit-exact.
    ///
    /// The dividend is `BIG + i` — genuinely runtime (depends on the loop variable)
    /// so the `%` cannot be constant-folded away; the `ModF64` call is really
    /// exercised. The last executed iteration uses `i == 2999`, and the JIT result
    /// is checked against an INDEPENDENT Rust-computed IEEE `fmod` oracle (not just
    /// the interpreter), so a buggy inline lowering yields `jit != expected` and the
    /// test goes RED.
    #[test]
    fn p1_modulo_large_dividend_is_bit_exact_at_tier2() {
        // (JS dividend literal, its f64 value, JS divisor literal, its f64 value).
        for (big_lit, big_val, div_lit, div_val) in [
            ("1e16", 1e16f64, "3", 3.0f64),
            ("1e18", 1e18f64, "7", 7.0f64),
            ("9e15", 9e15f64, "7", 7.0f64),
        ] {
            // `%` is at TOP LEVEL so the reported tier is the `ModF64` unit's tier.
            let src = format!(
                "var sink = 0;\n\
                 for (var i = 0; i < 3000; i = i + 1) {{ sink = ({big_lit} + i) % {div_lit}; }}\n\
                 sink;"
            );
            let o = warm(&src);
            assert_eq!(
                o.tier,
                JitTier::Tier2Optimized,
                "P1 large-dividend: `%` unit must reach Tier-2 (({big_lit} + i) % {div_lit})"
            );
            assert_bits_equal(&o, &format!("P1 ({big_lit} + i) % {div_lit}"));
            // The last executed loop body uses i = 2999; the true (IEEE fmod) result
            // is the independent oracle. `>= 2^53` so it triggers the precision bug.
            let expected = (big_val + 2999.0) % div_val;
            assert_eq!(
                number(&o.jit),
                expected,
                "P1 large-dividend: JIT ModF64 must equal IEEE fmod (({big_lit} + 2999) % {div_lit})"
            );
        }
    }

    /// P1 (precision, Tier-1 CNP x86_64) — MUTATION PROOF for the Tier-1 fail-open
    /// this task closed. The x86_64 Tier-1 CNP `ModF64` lowering used an inline
    /// SSE4.1 `a - trunc(a/b)*b` formula whose comment FALSELY claimed IEEE
    /// exactness: once `|dividend|` exceeds ~2^53 the `trunc(a/b)*b` product rounds,
    /// so `1e16 % 3` returned `0` (true `1`) with NO deopt — a silent wrong result.
    /// The `%` is now routed to the SAME reloc-free `boajit_rt_fmod` runtime helper
    /// the aarch64 Tier-1 path already uses (Rust `%` == IEEE `fmod`), so it is
    /// bit-exact.
    ///
    /// The unit is FORCED onto the Tier-1 CNP lane via `with_native_tier(_,
    /// NativeTier::Tier1Cnp, _)` — the same seam the fail-closed tests use. The
    /// dividend `BIG + i` is GENUINELY runtime (it depends on the loop variable),
    /// so the IR constant-folder cannot precompute the `%` and elide the `ModF64`
    /// node — a literal-only / `i - i` form would fold to a constant and make the
    /// test vacuous. The last executed body uses `i == 2999`, and the native result
    /// is compared BIT-EXACT against an INDEPENDENT Rust-computed IEEE `fmod`
    /// oracle. MUTATION PROOF: restoring the old inline formula makes the JIT return
    /// `0` here, flipping the bit-exact assertion RED.
    #[test]
    fn p1_modulo_large_dividend_is_bit_exact_on_tier1_cnp() {
        use crate::differential::{with_native_tier, NativeTier};
        // (JS dividend literal, its f64 value, JS divisor literal, its f64 value).
        for (big_lit, big_val, div_lit, div_val) in [
            ("1e16", 1e16f64, "3", 3.0f64),
            ("1e18", 1e18f64, "7", 7.0f64),
            ("9e15", 9e15f64, "7", 7.0f64),
        ] {
            // `%` is at TOP LEVEL so the unit's completion value IS the `%` result.
            let src = format!(
                "var sink = 0;\n\
                 for (var i = 0; i < 3000; i = i + 1) {{ sink = ({big_lit} + i) % {div_lit}; }}\n\
                 sink;"
            );
            // The last executed body uses i = 2999; the true IEEE fmod on the SAME
            // rounded f64 dividend is the independent oracle. `>= 2^53` so the old
            // inline formula would diverge here.
            let expected = (big_val + 2999.0) % div_val;
            let native = with_native_tier(&src, NativeTier::Tier1Cnp, |call| call())
                .unwrap_or_else(|| {
                    panic!("({big_lit} + i) % {div_lit}: unit must be admitted at Tier-1 CNP")
                })
                .unwrap_or_else(|| {
                    panic!("({big_lit} + i) % {div_lit} must run natively on Tier-1 CNP, not bail")
                });
            let got = match native {
                NormValue::Number(n) => n,
                other => panic!("Tier-1 CNP `%` must yield a JS Number, got {other:?}"),
            };
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "P1 Tier-1 CNP: ModF64 must equal IEEE fmod: ({big_lit} + 2999) % {div_lit} = {got} (want {expected})"
            );
        }
    }

    /// P1 (sign, Tier-1 CNP x86_64) — `-6 % 3` is `-0.0` in JS; the Tier-1 CNP `%`
    /// lowering must preserve the sign of zero. The old inline formula computed
    /// `-6 - (-2)*3 == +0.0` (its sign-fixup only rescued a `-0.0` DIVIDEND, not a
    /// `-0.0` RESULT), so it silently returned `+0.0`. The `boajit_rt_fmod` helper
    /// carries the sign of the dividend, so it is `-0.0`.
    ///
    /// FORCED onto the Tier-1 CNP lane via `with_native_tier`. The dividend
    /// `i - 3005` is GENUINELY runtime (last executed body `i == 2999` => `-6`), so
    /// the `%` is not constant-folded. `==` treats `-0.0 == +0.0`, so assert the RAW
    /// bits. MUTATION PROOF: the old inline path yields `+0.0` here, flipping this
    /// bit-exact assertion RED.
    #[test]
    fn p1_modulo_preserves_negative_zero_on_tier1_cnp() {
        use crate::differential::{with_native_tier, NativeTier};
        const SRC: &str = "\
var sink = 0;
for (var i = 0; i < 3000; i = i + 1) { sink = (i - 3005) % 3; }
sink;";
        let native = with_native_tier(SRC, NativeTier::Tier1Cnp, |call| call())
            .expect("unit must be admitted at Tier-1 CNP")
            .expect("(i - 3005) % 3 must run natively on Tier-1 CNP, not bail");
        let got = match native {
            NormValue::Number(n) => n,
            other => panic!("Tier-1 CNP `%` must yield a JS Number, got {other:?}"),
        };
        assert_eq!(
            got.to_bits(),
            (-0.0f64).to_bits(),
            "P1 Tier-1 CNP: ModF64 must preserve -0.0 (sign of dividend), got {got} bits {:#x}",
            got.to_bits()
        );
    }

    /// P2 — `x | 0` performs `ToInt32(x)`, which must WRAP (mod 2^32) into the
    /// signed i32 range for finite values with `|x| >= 2^63`, not SATURATE. The old
    /// Tier-2 `F64ToInt32` lowering used `fcvt_to_sint_sat(I64)` + `ireduce(I32)`,
    /// whose low 32 bits are the saturated `i64::MAX/MIN` (`-1` / `0`) — a silent
    /// wrong value. The lowering now computes the low 32 bits from the IEEE-754
    /// fields for the large-magnitude case (branchless, no runtime call).
    ///
    /// NON-VACUOUS: the operand is `{lit} + w * 0` where `w = i * 1.5` is genuinely
    /// runtime (depends on the loop variable). `w * 0` is NOT constant-folded (the
    /// folder only folds `MulF64` with two constant operands; `Inf * 0` would also
    /// be `NaN`, so it is never folded), and `{lit} + <runtime>` is likewise not
    /// folded — so `cse::try_algebraic_fold` cannot precompute `js_to_int32({lit})`
    /// and elide the `F64ToInt32` node (a literal `{lit} | 0` form WOULD fold and be
    /// vacuous). The `| 0` is at TOP LEVEL so the reported tier is the `F64ToInt32`
    /// unit's tier. Each case is checked BIT-EXACT vs the interpreter AND against an
    /// INDEPENDENT hand-computed oracle. MUTATION PROOF: restoring the saturating
    /// lowering makes every `|x| >= 2^63` case return `-1` (positive) or `0`
    /// (negative), flipping the oracle assertions RED.
    #[test]
    fn p2_toint32_wraps_for_large_finite_values() {
        // (JS float literal, expected ToInt32 result).
        //   2^63 and 2^64 and 1e30 are multiples of 2^32 => 0.
        //   2^63 + 2048 => +2048; -(2^63 + 2048) => -2048 (negative, non-multiple).
        //   3e9 (< 2^63) exercises the exact fast path: 3e9 - 2^32 = -1294967296.
        for (lit, expected) in [
            ("9223372036854775808.0", 0.0),             // 2^63
            ("9223372036854777856.0", 2048.0),          // 2^63 + 2048
            ("18446744073709551616.0", 0.0),            // 2^64
            ("1000000000000000000000000000000.0", 0.0), // 1e30
            ("-9223372036854777856.0", -2048.0),        // -(2^63 + 2048)
            ("3000000000.0", -1294967296.0),            // 3e9 control (|x| < 2^63, fast path)
        ] {
            // Annotate the oracle as f64 so `expected.to_bits()` below resolves
            // (the array literal is otherwise an ambiguous numeric type).
            let expected: f64 = expected;
            // `w * 0` keeps the operand runtime (w = i * 1.5) so the `| 0` is not
            // constant-folded; the `| 0` is top level so `o.tier` is its unit's tier.
            let src = format!(
                "var w = 0.0;\n\
                 var sink = 0;\n\
                 for (var i = 0; i < 3000; i = i + 1) {{ w = i * 1.5; sink = ({lit} + w * 0) | 0; }}\n\
                 sink;"
            );
            let o = warm(&src);
            assert_eq!(o.tier, JitTier::Tier2Optimized, "P2 must exercise Tier-2 for {lit}");
            assert!(
                !o.deopted,
                "P2 {lit}: the large-value wrap is inline (no runtime call), so the \
                 Tier-2 unit must not deopt"
            );
            assert_bits_equal(&o, &format!("P2 ToInt32({lit})"));
            assert_eq!(
                number(&o.jit).to_bits(),
                expected.to_bits(),
                "oracle: ToInt32({lit}) == {expected} (JIT wrap mod 2^32, not saturate)"
            );
        }
    }

    /// P3 — strict/loose (in)equality against LITERAL `null`/`undefined` lowers to
    /// `IsNull`/`IsUndefined` (ir_lower emits these ONLY when one operand is the
    /// syntactic literal; two-variable comparisons take the `CmpStrictVal` heap
    /// path instead — which is why the previous variable-form test never touched
    /// this lowering and was vacuous w.r.t. it).
    ///
    /// The Cranelift Tier-2 value domain collapses BOTH `null` and `undefined` to
    /// the null pointer, so `IsNull` and `IsUndefined` would both become `ptr==0`
    /// and CONFLATE the two — making `undefined===null` (must be `false`) return
    /// `true`. `IsNull`/`IsUndefined` are therefore gated OUT of the Tier-2 subset,
    /// so such a kernel can never reach Tier-2 and fails safe to a lower tier.
    ///
    /// WHAT THIS TEST ACTUALLY VERIFIES (the previous docstring over-claimed):
    ///
    ///   1. CORRECTNESS (the load-bearing, non-vacuous part): the four ordered
    ///      {null, undefined} `===`/`!==` combinations are NOT conflated. The bit
    ///      masks are `9` for `===` (only like-like true) and `6` for `!==` (only
    ///      unlike true); a `null`/`undefined` conflation would flip the
    ///      conflation-sensitive pairs (`isN(undefined)`, `isU(null)`) and change
    ///      these totals. Checked bit-exact vs. the interpreter AND against the
    ///      independent oracle constants.
    ///
    ///   2. OBSERVED TIER (documentation, not a gate proof): these literal
    ///      `IsNull`/`IsUndefined` kernels currently execute at
    ///      `Tier0Interpreter`. This is asserted to pin the *current* behavior, but
    ///      it is NOT a mutation proof of the Tier-2 exclusion: the kernel falls to
    ///      the interpreter for reasons beyond the `IsNull`/`IsUndefined` gate, so
    ///      re-admitting those ops would not necessarily push it to Tier-2 and make
    ///      `assert_ne!(Tier-2)` fail. The actual proof that `IsNull`/`IsUndefined`
    ///      are excluded from the Cranelift subset lives in
    ///      `cranelift::tests::supports_matches_the_lowered_subset`.
    #[test]
    fn p3_literal_null_undefined_not_conflated_and_gated_out_of_tier2() {
        // Strict `===` / `!==` against literal null/undefined. Mask over the four
        // ordered {null, undefined} pairs for `===`: only like-like is true (9);
        // and for `!==`: only unlike is true (6). A Tier-2 conflation would turn
        // every `ptr==0` comparison true, breaking these masks.
        const STRICT_EQ: &str = "\
function isN(x) { return x === null; }
function isU(x) { return x === undefined; }
var warm = 0;
for (var i = 0; i < 3000; i = i + 1) { if (isN(i)) { warm = warm + 1; } if (isU(i)) { warm = warm + 1; } }
var n = null; var u;
(isN(n)?1:0) + (isN(u)?2:0) + (isU(n)?4:0) + (isU(u)?8:0);";
        const STRICT_NE: &str = "\
function isNotN(x) { return x !== null; }
function isNotU(x) { return x !== undefined; }
var warm = 0;
for (var i = 0; i < 3000; i = i + 1) { if (isNotN(i)) { warm = warm + 1; } if (isNotU(i)) { warm = warm + 1; } }
var n = null; var u;
(isNotN(n)?1:0) + (isNotN(u)?2:0) + (isNotU(n)?4:0) + (isNotU(u)?8:0);";

        let eq = warm(STRICT_EQ);
        assert_ne!(
            eq.tier,
            JitTier::Tier2Optimized,
            "P3: literal ===null/===undefined (IsNull/IsUndefined) must NOT reach \
             Tier-2 (conflation domain); it fails safe to a lower tier"
        );
        assert_eq!(
            eq.tier,
            JitTier::Tier0Interpreter,
            "P3: IsNull/IsUndefined kernels currently fall to the interpreter"
        );
        assert_bits_equal(&eq, "P3 strict ===null/===undefined");
        assert_eq!(
            number(&eq.interp),
            9.0,
            "oracle: n===null (1) + u===undefined (8) == 9; \
             conflation would add u===null-as-IsNull (2) and n===undefined-as-IsUndefined (4)"
        );

        let ne = warm(STRICT_NE);
        assert_ne!(
            ne.tier,
            JitTier::Tier2Optimized,
            "P3: literal !==null/!==undefined must NOT reach Tier-2"
        );
        assert_eq!(
            ne.tier,
            JitTier::Tier0Interpreter,
            "P3: !==null/!==undefined kernels currently fall to the interpreter"
        );
        assert_bits_equal(&ne, "P3 strict !==null/!==undefined");
        assert_eq!(
            number(&ne.interp),
            6.0,
            "oracle: u!==null (2) + n!==undefined (4) == 6; \
             conflation would zero these and instead flag the like-like pairs"
        );
    }
}
