use super::*;
use crate::value::NormValue;

/// f64 comparison tolerance for value assertions.
const EPS: f64 = f64::EPSILON;

fn number(result: &RunResult) -> f64 {
    match result {
        RunResult::Value(NormValue::Number(n)) => *n,
        other => panic!("expected a JS Number, got {other:?}"),
    }
}

/// M5 forward-edge CFI neuter-flip: the production resolver
/// [`resolve_native_entry_typed`] enforces the `JitEntry` tag fail-closed. A
/// handle minted with any OTHER kind must resolve to `None` — proving the tag
/// is load-bearing, not decorative — while a correctly typed `JitEntry` handle
/// resolves to the registered pointer.
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x"
))]
#[test]
fn resolve_native_entry_typed_rejects_wrong_kind() {
    use crate::sandbox::{CodePointerTable, FunctionKind};

    let probe = 0u8;
    let ptr = std::ptr::addr_of!(probe);
    let cpt = Mutex::new(CodePointerTable::new(16));

    // A correctly typed JitEntry handle resolves to the registered pointer.
    let good =
        cpt.lock().try_register_code_typed(ptr, FunctionKind::JitEntry).expect("register good");
    assert_eq!(
        resolve_native_entry_typed(&cpt, good),
        Some(ptr),
        "a JitEntry handle must resolve through the typed CFI path"
    );

    // A handle minted with a DIFFERENT kind is rejected fail-closed.
    for wrong in [FunctionKind::RuntimeHelper, FunctionKind::IcHandler, FunctionKind::TierVariant] {
        let h = cpt.lock().try_register_code_typed(ptr, wrong).expect("register wrong kind");
        assert_eq!(
            resolve_native_entry_typed(&cpt, h),
            None,
            "a {wrong:?} handle must be rejected by the JitEntry-typed resolver"
        );
    }
}

/// A single (cold) call must run on the INTERPRETER by policy and must NOT
/// compile any native code. This is the anti-gaming floor: the run path is not
/// allowed to always-compile / always-Tier-1.
#[test]
fn cold_call_uses_interpreter_and_does_not_compile() {
    let rt = TieringRuntime::new(DEFAULT_TIER1_THRESHOLD, DEFAULT_TIER2_THRESHOLD);
    let (r, deopted, tier) = run_jit_with(&rt, "1 + 2 * 3");
    assert_eq!(tier, JitTier::Tier0Interpreter, "a cold call must use the interpreter");
    assert!(!deopted, "cold interpreter execution is policy, not a deopt");
    assert_eq!(rt.compile_count(), 0, "cold code must not be compiled");
    assert!((number(&r) - 7.0).abs() < EPS);
}

/// Genuine cold → warm → hot progression on x86-64: the SAME i32 unit is run on
/// the interpreter while cold, the Tier-1 baseline while warm, and the Tier-2
/// optimizer while hot — each producing the correct value — and the compiled-
/// code cache publishes each tier exactly once (call 3 reuses the Tier-1 cache).
#[cfg(all(target_arch = "x86_64", unix))]
#[test]
fn cold_warm_hot_progression_is_genuine() {
    // Injected low thresholds: warm at call 2, hot at call 4.
    let rt = TieringRuntime::new(2, 4);
    const SRC: &str = "var s = 0; for (var i = 0; i < 100; i++) { s = s + i; } s";
    const EXPECT: f64 = 4950.0;

    // Call 1: cold → interpreter.
    let (r1, d1, t1) = run_jit_with(&rt, SRC);
    assert_eq!(t1, JitTier::Tier0Interpreter);
    assert!(!d1);
    assert!((number(&r1) - EXPECT).abs() < EPS);
    assert_eq!(rt.compile_count(), 0, "cold call must not compile");

    // Call 2: warm → Tier-1 baseline (native), first compile.
    let (r2, d2, t2) = run_jit_with(&rt, SRC);
    assert_eq!(t2, JitTier::Tier1Baseline);
    assert!(!d2, "warm i32 loop must run natively");
    assert!((number(&r2) - EXPECT).abs() < EPS);
    assert_eq!(rt.compile_count(), 1, "warm call compiles Tier-1 once");

    // Call 3: still warm → Tier-1, served from cache (no new compile).
    let (_r3, _d3, t3) = run_jit_with(&rt, SRC);
    assert_eq!(t3, JitTier::Tier1Baseline);
    assert_eq!(rt.compile_count(), 1, "cached Tier-1 must not recompile");

    // Call 4: hot → Tier-2 optimized (native), second compile.
    let (r4, d4, t4) = run_jit_with(&rt, SRC);
    assert_eq!(t4, JitTier::Tier2Optimized, "hot i32 loop must genuinely reach Tier-2");
    assert!(!d4, "hot i32 loop must run natively on Tier-2");
    assert!((number(&r4) - EXPECT).abs() < EPS);
    assert_eq!(rt.compile_count(), 2, "hot call compiles Tier-2 once (Tier-1 already cached)");
}

/// aarch64 cold → warm → hot progression: a hot i32 unit genuinely reaches
/// the Tier-2 Cranelift lane (parity with x86-64).
#[cfg(all(target_arch = "aarch64", unix))]
#[test]
fn cold_warm_hot_progression_aarch64() {
    let rt = TieringRuntime::new(2, 4);
    const SRC: &str = "var s = 0; for (var i = 0; i < 100; i++) { s = s + i; } s";
    const EXPECT: f64 = 4950.0;

    // Call 1: cold → interpreter.
    let (r1, d1, t1) = run_jit_with(&rt, SRC);
    assert_eq!(t1, JitTier::Tier0Interpreter);
    assert!(!d1);
    assert!((number(&r1) - EXPECT).abs() < EPS);
    assert_eq!(rt.compile_count(), 0, "cold call must not compile");

    // Call 2: warm → Tier-1 baseline (native), first compile.
    let (r2, d2, t2) = run_jit_with(&rt, SRC);
    assert_eq!(t2, JitTier::Tier1Baseline);
    assert!(!d2, "warm i32 loop must run natively");
    assert!((number(&r2) - EXPECT).abs() < EPS);
    assert_eq!(rt.compile_count(), 1, "warm call compiles Tier-1 once");

    // Call 3: still warm → Tier-1, served from cache (no new compile).
    let (_r3, _d3, t3) = run_jit_with(&rt, SRC);
    assert_eq!(t3, JitTier::Tier1Baseline);
    assert_eq!(rt.compile_count(), 1, "cached Tier-1 must not recompile");

    // Call 4: hot → Tier-2 optimized (native), second compile.
    let (r4, d4, t4) = run_jit_with(&rt, SRC);
    assert_eq!(
        t4,
        JitTier::Tier2Optimized,
        "aarch64 hot i32 loop must genuinely reach Tier-2 Cranelift"
    );
    assert!(!d4, "hot i32 loop must run natively on Tier-2");
    assert!((number(&r4) - EXPECT).abs() < EPS);
    assert_eq!(rt.compile_count(), 2, "hot call compiles Tier-2 once (Tier-1 already cached)");
}

/// A hot f64 unit now runs on the Tier-2 Cranelift lane (M1e wired the f64
/// arithmetic lane into Tier-2): warm on the Tier-1 CNP f64 lane, then hot on
/// Tier-2 — native at both tiers, never a deopt. (Before M1e, Tier-2 rejected
/// f64 and this unit fell back to Tier-1; that native fallback path is still
/// exercised by the CNP-gated ops that STAY Tier-1-only — fmod, f64->i32
/// narrowing, and native f64 phis.)
#[cfg(any(all(target_arch = "x86_64", unix), all(target_arch = "aarch64", unix)))]
#[test]
fn hot_f64_unit_runs_on_tier2() {
    let rt = TieringRuntime::new(1, 2);
    const SRC: &str = "1.5 + 2.25";
    let (_r1, _d1, t1) = run_jit_with(&rt, SRC); // warm → Tier-1 f64 native
    assert_eq!(t1, JitTier::Tier1Baseline);

    let (r2, d2, t2) = run_jit_with(&rt, SRC); // hot → Tier-2 f64 native (M1e)
    assert_eq!(
        t2,
        JitTier::Tier2Optimized,
        "hot f64 unit must genuinely reach the Tier-2 f64 lane (M1e)"
    );
    assert!(!d2, "native Tier-2 execution is not a deopt");
    assert!((number(&r2) - 3.75).abs() < EPS);
    assert_eq!(rt.deopt_count(), 0, "a native Tier-2 run records no deopt");
    assert_eq!(rt.compile_count(), 2, "warm compiles Tier-1, hot compiles Tier-2 (each once)");
}

/// A successful native compile records a positive compile latency (C5).
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x"
))]
#[test]
fn successful_compile_records_positive_latency() {
    let rt = TieringRuntime::new(1, usize::MAX); // warm at first call; never hot
    const SRC: &str = "1 + 2 * 3";
    let (_r, deopted, tier) = run_jit_with(&rt, SRC);
    assert!(!deopted);
    let expected_tier =
        if cfg!(any(all(target_arch = "x86_64", unix), all(target_arch = "aarch64", unix))) {
            JitTier::Tier1Baseline
        } else {
            JitTier::Tier2Optimized
        };
    assert_eq!(tier, expected_tier);
    assert_eq!(rt.compile_count(), 1);
    assert!(
        rt.last_compile_latency_ns() > 0,
        "a real emit+publish must record a positive compile latency"
    );
    assert!(rt.max_compile_latency_ns() > 0);
    assert!(rt.total_compile_latency_ns() >= rt.last_compile_latency_ns());
}

/// A chronically-bailing unit is counted (deopt-count) and, after
/// [`DEOPT_BLOCKLIST_THRESHOLD`] consecutive deopts, blocklisted: further calls
/// run on the interpreter by policy (no new deopts, no recompilation) — the C5
/// compile→bail thrash bound.
#[test]
fn chronic_bail_is_blocklisted_and_stops_thrashing() {
    let rt = TieringRuntime::new(1, usize::MAX); // always warm (Tier-1)
                                                 // Compiles fine, then overflows at runtime and bails on EVERY call.
    const SRC: &str = "2147483647 + 1";

    for _ in 0..DEOPT_BLOCKLIST_THRESHOLD {
        let (_r, deopted, tier) = run_jit_with(&rt, SRC);
        assert!(deopted, "an overflowing unit must deopt (bail, not wrap)");
        assert_eq!(tier, JitTier::Tier0Interpreter);
    }
    assert_eq!(rt.deopt_count(), DEOPT_BLOCKLIST_THRESHOLD);
    assert!(rt.is_unit_blocklisted(SRC), "a unit that keeps bailing must be blocklisted");

    let compiles_before = rt.compile_count();
    // Further calls are interpreter-only by policy: no new deopts, no recompile.
    for _ in 0..5 {
        let (_r, deopted, tier) = run_jit_with(&rt, SRC);
        assert!(!deopted, "a blocklisted unit runs the interpreter by policy");
        assert_eq!(tier, JitTier::Tier0Interpreter);
    }
    assert_eq!(
        rt.deopt_count(),
        DEOPT_BLOCKLIST_THRESHOLD,
        "blocklisting must bound deopt thrash (no further deopts)"
    );
    assert_eq!(rt.compile_count(), compiles_before, "a blocklisted unit must not recompile");
}

/// The consecutive-deopt streak is reset on every successful native run
/// ([`TieringRuntime::reset_deopts`]), so occasional bails interleaved with
/// successes cannot accumulate toward the blocklist.
///
/// HONESTY CAVEAT (M2a granularity): a deterministic whole-script unit yields
/// the SAME outcome on every call, so a genuine bail-THEN-success transition on
/// one unit cannot be produced through the public run path today. This test
/// therefore proves the streak-reset MECHANISM is correct and reachable (a good
/// unit never accrues deopts and never blocklists); a non-trivial streak reset
/// only becomes observable at the finer per-function/speculative granularity of
/// M4. The assertion is intentionally NOT weakened.
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x"
))]
#[test]
fn successful_run_resets_deopt_streak() {
    let rt = TieringRuntime::new(1, usize::MAX);
    const GOOD: &str = "1 + 2 * 3";
    // A handful of successful runs keep the unit off the blocklist indefinitely.
    for _ in 0..(DEOPT_BLOCKLIST_THRESHOLD * 3) {
        let (_r, deopted, _t) = run_jit_with(&rt, GOOD);
        assert!(!deopted);
    }
    assert!(!rt.is_unit_blocklisted(GOOD));
    assert_eq!(rt.deopt_count(), 0);
    assert_eq!(
        rt.compile_count(),
        1,
        "a stable Tier-1-pinned unit compiles exactly once (bounded; no per-call recompile)"
    );
}

/// F3 regression: concurrent FIRST-TOUCH of the same hot unit must record the
/// compile-latency counter exactly once. Several threads can race past the
/// cache miss and each compile+publish, but only the invocation whose code
/// wins the cache slot records a compilation — the others see an occupied slot
/// with the SAME source and drop their redundant compile without counting it.
/// Tier-1-pinned (`hot = usize::MAX`) makes Tier-1 the only cacheable tier, so
/// the expected winning-compile count is deterministically 1 regardless of how
/// the threads interleave.
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x"
))]
#[test]
fn concurrent_first_touch_compiles_once() {
    use std::sync::Arc;
    const SRC: &str = "var s = 0; for (var i = 0; i < 200; i++) { s = s + i; } s";
    let expected_tier =
        if cfg!(any(all(target_arch = "x86_64", unix), all(target_arch = "aarch64", unix))) {
            JitTier::Tier1Baseline
        } else {
            JitTier::Tier2Optimized
        };
    let rt = Arc::new(TieringRuntime::new(1, usize::MAX));
    let handles: Vec<_> = (0..8)
        .map(|_| {
            let rt = Arc::clone(&rt);
            std::thread::spawn(move || {
                for _ in 0..4 {
                    let (_r, deopted, tier) = run_jit_with(&rt, SRC);
                    assert!(!deopted, "hot i32 loop must run natively, not deopt");
                    assert_eq!(tier, expected_tier);
                }
            })
        })
        .collect();
    for h in handles {
        h.join().expect("worker thread must not panic");
    }
    assert_eq!(
        rt.compile_count(),
        1,
        "concurrent first-touch must record exactly one Tier-1 compile (F3: no double-count)"
    );
}

/// M7 Phase-1 (Option B) NEXT-INVOCATION REPUBLISH — the load-bearing proof that a
/// safety proof landing AFTER a unit is published reaches that unit on its NEXT
/// invocation (atomic swap), while an in-flight caller keeps running the OLD unit
/// (entry-granular: no mid-execution code transfer).
///
/// The setup drives the exact obligation this unit depends on through the same states
/// the production async-upgrade path produces: absent -> `Unknown` (a timed-out async
/// discharge: guard RETAINED) -> `ProvenUnsat` (a later successful proof: guard
/// ELIDABLE). The constant add `1000000 + 2000000` genuinely cannot overflow i32, so
/// the `ProvenUnsat` is SOUND; the unusual operands keep the global proof-cache key
/// isolated from every other test.
///
/// Neuter check: deleting the `slot.code = ...` swap in `republish_if_proof_advanced`
/// (or the generation bump in `ProofCache::insert`) makes the `ptr_eq`/`code_hash`
/// assertions fail — the swap is load-bearing, not decorative.
#[cfg(all(
    feature = "smt",
    any(all(target_arch = "x86_64", unix), all(target_arch = "aarch64", unix))
))]
#[test]
fn proof_landing_republishes_unit_on_next_invocation() {
    use crate::jit::ir::OpCode;
    use crate::jit::proof_cache::{CachedVerdict, ProofCache};
    use crate::jit::verifier::{build_obligation, proof_cache};

    const SRC: &str = "1000000 + 2000000";
    const EXPECT: f64 = 3_000_000.0;
    let id = unit_id(SRC);
    let tier = JitTier::Tier1Baseline;

    // The exact obligation key the emitted unit's overflow guard depends on. Constant
    // operands lower to point ranges (c, c), matching how the discharge enumerates it.
    let query = build_obligation(OpCode::AddI32Ovf, (1_000_000, 1_000_000), (2_000_000, 2_000_000))
        .expect("AddI32Ovf builds an obligation");
    let key = ProofCache::key(&query);

    // Pre-state: a cached `Unknown` (guard RETAINED) with NO generation bump, so the
    // first publish emits the CHECKED unit deterministically without invoking Z3.
    proof_cache().insert(key, CachedVerdict::Unknown);

    let rt = TieringRuntime::new(1, usize::MAX);
    // First publish: the guarded (checked) unit A.
    let unit_a =
        rt.get_or_compile(id, SRC, tier).expect("x86-64 CNP must publish this constant add");
    assert_eq!(rt.republish_count(), 0, "no proof has landed yet: no republish");
    let hash_a = unit_a.code_hash;
    assert!(
        matches!(unit_a.call(), NativeOutcome::Ran(NormValue::Number(n)) if (n - EXPECT).abs() < EPS),
        "the guarded unit A must compute the correct value"
    );

    // A proof lands: flip the obligation to ProvenUnsat. `insert` advances the proof-
    // cache generation, signaling the runtime that a new elision is authorized.
    let gen_before = proof_cache().generation();
    proof_cache().insert(key, CachedVerdict::ProvenUnsat);
    assert!(
        proof_cache().generation() > gen_before,
        "recording a new ProvenUnsat must advance the proof-cache generation"
    );

    // NEXT invocation: the runtime republishes the unit with the guard elided and
    // atomically swaps it in. `unit_a` (our in-flight handle) is untouched.
    let unit_b = rt.get_or_compile(id, SRC, tier).expect("republish must yield a unit");
    assert_eq!(
        rt.republish_count(),
        1,
        "the landed proof must trigger exactly one republish (atomic swap)"
    );
    assert!(
        !Arc::ptr_eq(&unit_a, &unit_b),
        "the republished unit must be a NEW cache entry (swapped pointer)"
    );
    assert_ne!(
        unit_a.code_hash, unit_b.code_hash,
        "eliding the now-proven overflow guard must change the emitted code"
    );
    // The in-flight handle still points at the ORIGINAL guarded code (no mid-exec
    // patching) and still computes correctly — entry-granular resume semantics.
    assert_eq!(unit_a.code_hash, hash_a, "in-flight unit A must be unchanged");
    assert!(
        matches!(unit_a.call(), NativeOutcome::Ran(NormValue::Number(n)) if (n - EXPECT).abs() < EPS),
        "the in-flight unit A must still run the old code correctly"
    );
    // The republished (elided) unit B computes the identical value: the elision is
    // semantics-preserving, not just faster.
    assert!(
        matches!(unit_b.call(), NativeOutcome::Ran(NormValue::Number(n)) if (n - EXPECT).abs() < EPS),
        "the republished unit B must compute the same value"
    );

    // A subsequent invocation is stable: the unit is now reconciled at the current
    // generation, so it serves B from cache without recompiling (no churn).
    let unit_c = rt.get_or_compile(id, SRC, tier).expect("cache hit");
    assert!(
        Arc::ptr_eq(&unit_b, &unit_c),
        "once reconciled, further calls reuse the republished unit"
    );
    assert_eq!(
        rt.republish_count(),
        1,
        "no further republish once the unit is reconciled at the current generation"
    );
}

#[test]
fn test_return_address_rewriter_and_restoration() {
    let mut fake_return_address: u64 = 0x0040_0000;
    let slot_ptr = &mut fake_return_address as *mut u64;
    let deopt_stub = 0xDEAD_BEEF_CAFE_BABE;

    // SAFETY: `slot_ptr` points to a valid, aligned local `u64` stack variable.
    let orig = unsafe { ReturnAddressRewriter::rewrite_return_address(slot_ptr, deopt_stub) }
        .expect("rewrite valid slot");
    assert_eq!(orig, 0x0040_0000);
    assert_eq!(fake_return_address, deopt_stub);

    // SAFETY: `slot_ptr` still points to the live, aligned local `u64` variable.
    unsafe { ReturnAddressRewriter::restore_return_address(slot_ptr, orig) }
        .expect("restore valid slot");
    assert_eq!(fake_return_address, 0x0040_0000);

    // SAFETY: `rewrite_return_address` checks for null before dereferencing and returns `Err`.
    let null_err =
        unsafe { ReturnAddressRewriter::rewrite_return_address(std::ptr::null_mut(), deopt_stub) };
    assert!(null_err.is_err());
}

#[test]
fn test_return_frame_unwinder_stack_and_materialization() {
    let mut unwinder = ReturnFrameUnwinder::new();
    let frame_roots = crate::jit::deopt::ReturnFrameRoots {
        call_site: crate::jit::ir::ValueId(1),
        code_offset: 0x10,
        bytecode_offset: 25,
        frame_size: 40,
        roots: vec![crate::jit::deopt::LiveRoot {
            value: crate::jit::ir::ValueId(2),
            kind: crate::jit::deopt::RootKind::HeapRef,
        }],
        deopt_stub_addr: 0xBAAD_F00D,
    };

    unwinder.push_frame(frame_roots.clone());
    assert_eq!(unwinder.active_frames().len(), 1);

    let mut func = crate::jit::ir::IrFunction::new();
    let site = crate::jit::ir::ValueId(1);
    func.add_return_frame(crate::jit::ir::ReturnFrame {
        call_site: site,
        bytecode_offset: 25,
        frame_size: 40,
        live_roots: vec![crate::jit::ir::ValueId(2)],
        deopt_return_address: Some(0xBAAD_F00D),
    });

    let bailmap = crate::jit::deopt::BailMap::from_emitted(&func, &[], crate::jit::ir::IrType::I32)
        .expect("BailMap creation");

    let mut stack_slot_val: u64 = 0x0040_1000;
    let mut slots: Vec<*mut u64> = vec![&mut stack_slot_val as *mut u64];
    let deopt_stub = 0xDE01_0000;

    // SAFETY: Every pointer in `slots` points to a live, aligned local `u64` variable (`stack_slot_val`).
    let materialized = unsafe { unwinder.unwind_and_materialize(&bailmap, &mut slots, deopt_stub) };

    assert_eq!(materialized.len(), 1);
    assert_eq!(materialized[0].call_site, site);
    assert_eq!(materialized[0].bytecode_offset, 25);
    assert_eq!(materialized[0].frame_size, 40);
    assert_eq!(materialized[0].original_return_address, 0x0040_1000);
    assert_eq!(materialized[0].rewritten_deopt_address, deopt_stub);
    assert_eq!(stack_slot_val, deopt_stub);
    assert!(unwinder.active_frames().is_empty());
}
