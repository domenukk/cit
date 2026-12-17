//! Security and soundness audit tests for the `cit-js` runtime, value/GC heap,
//! `BoaJitEngine` analysis & marshaler, differential oracle, shrinker, and fuzzing utilities.

use std::sync::atomic::{AtomicUsize, Ordering};

use boa_engine::object::builtins::{JsFloat64Array, JsInt32Array, JsUint16Array, JsUint8Array};
use boa_engine::{Context, JsValue, Source};
use cit_js::differential::{run_both_with, run_interpreter, TieringRuntime};
use cit_js::differential_shrink::{shrink_js_with_classifier, MAX_SHRINK_EVALS};
use cit_js::fuzz::fuzzil::BloomFilterDeduplicator;
use cit_js::jit::hotness::JitTier;
use cit_js::value::{
    alloc_typed_array_object, collect, is_eden_ptr, thread_eden_alloc, thread_eden_reset, JitValue,
    ObjHeader, RunResult, TypedArrayKind, ValueTag, MAX_NATIVE_ALLOC_ELEMS,
    TYPED_ARRAY_FLOAT64_SHAPE_ID, TYPED_ARRAY_INT32_SHAPE_ID, TYPED_ARRAY_UINT16_SHAPE_ID,
    TYPED_ARRAY_UINT8_SHAPE_ID,
};
use cit_js::{BoaJitConfig, BoaJitEngine};

const FAST_JIT_CONFIG: BoaJitConfig =
    BoaJitConfig { tier1_threshold: 1, tier2_threshold: 2, enable_per_function_jit: true };

fn eval_vanilla_boa(src: &str) -> JsValue {
    let mut ctx = Context::default();
    let val = ctx.eval(Source::from_bytes(src)).expect("vanilla Boa eval must succeed");
    let _ = ctx.run_jobs();
    val
}

#[test]
fn reentrant_global_int32array_override_invoking_jit_has_zero_uaf_and_exact_parity() {
    let script = r#"
        function otherJit(n) {
            let arr = new Float64Array(16);
            let s = 0;
            for (let i = 0; i < 16; i++) {
                arr[i] = i + n;
                s += arr[i];
            }
            return s;
        }
        function makeArr(seed) {
            let a = new Int32Array(4);
            a[0] = seed;
            a[1] = seed + 1;
            a[2] = seed + 2;
            a[3] = seed + 3;
            return a;
        }
        for (let k = 0; k < 6; k++) {
            otherJit(k);
            makeArr(k);
        }
        const OrigInt32Array = globalThis.Int32Array;
        let hookCalls = 0;
        let otherSum = 0;
        globalThis.Int32Array = function(arg) {
            hookCalls++;
            otherSum += otherJit(hookCalls);
            return new OrigInt32Array(arg);
        };
        const out = makeArr(10);
        `${out[0]},${out[1]},${out[2]},${out[3]}:${hookCalls}:${otherSum}`
    "#;
    let expected = eval_vanilla_boa(script);
    let mut engine = BoaJitEngine::with_config(FAST_JIT_CONFIG);
    let actual = engine.eval(script).expect("re-entrant globalThis.Int32Array override must work");
    assert_eq!(
        actual.as_string().map(|s| s.to_std_string_escaped()),
        expected.as_string().map(|s| s.to_std_string_escaped()),
        "re-entrant globalThis.Int32Array override must match Boa exactly"
    );
}

#[test]
fn typed_array_to_js_ignores_global_override_and_survives_reentrant_collect() {
    // SAFETY: Baseline thread-local GC cleanup before test allocations.
    unsafe { collect(&[]) };
    let mut ctx = Context::default();
    ctx.eval(Source::from_bytes(
        "globalThis.Int32Array = function() { throw new Error('hijacked'); };",
    ))
    .expect("override globalThis.Int32Array");

    let jv = alloc_typed_array_object(TypedArrayKind::Int32, 4);
    assert_ne!(jv.payload, 0);
    let hdr = core::ptr::with_exposed_provenance_mut::<ObjHeader>(jv.payload as usize);
    // SAFETY: `hdr` is a freshly allocated Int32Array of length 4 (16 bytes).
    unsafe {
        let slots_ptr = (*hdr).slots as *mut i32;
        for i in 0..4i32 {
            *slots_ptr.add(i as usize) = (i + 1) * 11;
        }
    }
    let js_val = jv.to_js_with_ctx(&mut ctx);
    let obj = js_val.as_object().expect("must materialize genuine Int32Array object");
    let arr = JsInt32Array::from_object(obj).expect("must be a real intrinsic Int32Array");
    let elems: Vec<i32> = arr.iter(&mut ctx).collect();
    assert_eq!(elems, vec![11, 22, 33, 44]);

    // SAFETY: Cleanup test allocations; no pointers survive.
    unsafe { collect(&[]) };
}

#[test]
fn oversized_and_negative_typed_array_allocations_never_panic_or_abort() {
    let bail_f64 = alloc_typed_array_object(TypedArrayKind::Float64, MAX_NATIVE_ALLOC_ELEMS + 1);
    assert_eq!(bail_f64.payload, 0, "oversized Float64Array must return zero bail payload");
    let bail_overflow = alloc_typed_array_object(TypedArrayKind::Float64, 536_870_912);
    assert_eq!(bail_overflow.payload, 0, "u32-overflowing Float64Array must fail closed");
    let bail_i32 = alloc_typed_array_object(TypedArrayKind::Int32, 1_073_741_824);
    assert_eq!(bail_i32.payload, 0, "u32-overflowing Int32Array must fail closed");

    let rt = TieringRuntime::new(1, 2);
    for src in [
        "try { new Float64Array(536870912); 'ok' } catch (e) { e.name }",
        "try { new Int32Array(1073741824); 'ok' } catch (e) { e.name }",
        "try { new Int32Array(-1); 'ok' } catch (e) { e.name }",
    ] {
        for _ in 0..3 {
            let outcome = run_both_with(&rt, src);
            assert!(
                outcome.equivalent,
                "oversized/negative TypedArray script diverged: {src} -> {outcome:?}"
            );
        }
    }

    let huge_script = r#"
        function makeHuge(n) {
            return new Float64Array(n);
        }
        let r1 = makeHuge(4).length;
        let r2 = makeHuge(4).length;
        let caught = "none";
        try {
            makeHuge(536870912);
        } catch (e) {
            caught = e.name;
        }
        `${r1}:${r2}:${caught}`
    "#;
    let mut engine = BoaJitEngine::with_config(FAST_JIT_CONFIG);
    let res =
        engine.eval(huge_script).expect("oversized Float64Array in BoaJitEngine must not panic");
    let expected = eval_vanilla_boa(huge_script);
    assert_eq!(
        res.as_string().map(|s| s.to_std_string_escaped()),
        expected.as_string().map(|s| s.to_std_string_escaped())
    );
}

#[test]
fn eden_allocated_typed_arrays_marshal_to_valid_js_typed_arrays() {
    // SAFETY: Baseline cleanup before test allocations.
    unsafe { collect(&[]) };
    thread_eden_reset();
    let mut ctx = Context::default();

    // Int32Array in Eden
    let i32_hdr = thread_eden_alloc(4, TYPED_ARRAY_INT32_SHAPE_ID).expect("eden Int32Array");
    assert!(is_eden_ptr(i32_hdr));
    // SAFETY: `i32_hdr` owns 4 * 16 = 64 zeroed bytes inline at `(*i32_hdr).slots`.
    unsafe {
        let base = (*i32_hdr).slots as *mut i32;
        *base.add(0) = -7;
        *base.add(1) = 42;
        *base.add(2) = 1337;
        *base.add(3) = i32::MAX;
    }
    let js_i32 = JitValue { tag: ValueTag::Object as u32, payload: i32_hdr as usize as u64 }
        .to_js_with_ctx(&mut ctx);
    let arr_i32 = JsInt32Array::from_object(js_i32.as_object().expect("Int32Array object"))
        .expect("valid Int32Array");
    assert_eq!(arr_i32.iter(&mut ctx).collect::<Vec<_>>(), vec![-7, 42, 1337, i32::MAX]);

    // Float64Array in Eden
    let f64_hdr = thread_eden_alloc(3, TYPED_ARRAY_FLOAT64_SHAPE_ID).expect("eden Float64Array");
    // SAFETY: `f64_hdr` owns 3 * 16 = 48 zeroed bytes inline at `(*f64_hdr).slots`.
    unsafe {
        let base = (*f64_hdr).slots as *mut f64;
        *base.add(0) = 1.5;
        *base.add(1) = -2.25;
        *base.add(2) = 3.75;
    }
    let js_f64 = JitValue { tag: ValueTag::Object as u32, payload: f64_hdr as usize as u64 }
        .to_js_with_ctx(&mut ctx);
    let arr_f64 = JsFloat64Array::from_object(js_f64.as_object().expect("Float64Array object"))
        .expect("valid Float64Array");
    assert_eq!(arr_f64.iter(&mut ctx).collect::<Vec<_>>(), vec![1.5, -2.25, 3.75]);

    // Uint16Array & Uint8Array in Eden
    let u16_hdr = thread_eden_alloc(2, TYPED_ARRAY_UINT16_SHAPE_ID).expect("eden Uint16Array");
    // SAFETY: `u16_hdr` owns 2 * 16 = 32 zeroed bytes inline at `(*u16_hdr).slots`.
    unsafe {
        let base = (*u16_hdr).slots as *mut u16;
        *base.add(0) = 0x1234;
        *base.add(1) = 0xFFFF;
    }
    let js_u16 = JitValue { tag: ValueTag::Object as u32, payload: u16_hdr as usize as u64 }
        .to_js_with_ctx(&mut ctx);
    let arr_u16 = JsUint16Array::from_object(js_u16.as_object().expect("Uint16Array object"))
        .expect("valid Uint16Array");
    assert_eq!(arr_u16.iter(&mut ctx).collect::<Vec<_>>(), vec![0x1234, 0xFFFF]);

    let u8_hdr = thread_eden_alloc(3, TYPED_ARRAY_UINT8_SHAPE_ID).expect("eden Uint8Array");
    // SAFETY: `u8_hdr` owns 3 * 16 = 48 zeroed bytes inline at `(*u8_hdr).slots`.
    unsafe {
        let base = (*u8_hdr).slots as *mut u8;
        *base.add(0) = 9;
        *base.add(1) = 128;
        *base.add(2) = 255;
    }
    let js_u8 = JitValue { tag: ValueTag::Object as u32, payload: u8_hdr as usize as u64 }
        .to_js_with_ctx(&mut ctx);
    let arr_u8 = JsUint8Array::from_object(js_u8.as_object().expect("Uint8Array object"))
        .expect("valid Uint8Array");
    assert_eq!(arr_u8.iter(&mut ctx).collect::<Vec<_>>(), vec![9, 128, 255]);

    // End-to-end JIT function returning an Eden-allocated TypedArray via BoaJitEngine:
    let mut engine = BoaJitEngine::with_config(FAST_JIT_CONFIG);
    let jit_script = r#"
        function buildTa(x) {
            let ta = new Int32Array(4);
            ta[0] = x;
            ta[1] = x + 10;
            ta[2] = x + 20;
            ta[3] = x + 30;
            return ta;
        }
        let last = null;
        for (let i = 0; i < 6; i++) {
            last = buildTa(i);
        }
        `${last instanceof Int32Array}:${last[0]},${last[1]},${last[2]},${last[3]}`
    "#;
    let jit_out = engine.eval(jit_script).expect("JIT function returning TypedArray");
    assert_eq!(
        jit_out.as_string().map(|s| s.to_std_string_escaped()).as_deref(),
        Some("true:5,15,25,35")
    );

    // After reset, stale Eden pointer must no longer pass `is_eden_ptr`.
    thread_eden_reset();
    assert!(!is_eden_ptr(i32_hdr), "reset Eden pointer must not be treated as live");
    let unaligned = (i32_hdr as usize + 1) as *const ObjHeader;
    assert!(!is_eden_ptr(unaligned), "unaligned pointer must not pass is_eden_ptr");
}

#[test]
fn local_alias_and_escape_parameter_mutations_copy_back_in_boa_jit_engine() {
    let script = r#"
        function aliasVar(a) {
            var b = a;
            b[0] = 99;
            return b[0];
        }
        function aliasObj(a) {
            const o = { x: a };
            o.x[0] = 77;
            return o.x[0];
        }
        function aliasTernary(a, flag) {
            (flag ? a : a)[0] = 55;
            return a[0];
        }
        function aliasInner(a) {
            function inner(x) { x[0] = 88; }
            inner(a);
            return a[0];
        }
        function aliasDefault(a, b = a) {
            b[0] = 66;
            return b[0];
        }
        function aliasPair(a, b) {
            const la = a;
            la[0] = la[0] + b[0];
            return la[0] + b[0];
        }
        let res = [];
        for (let round = 0; round < 6; round++) {
            let a1 = [1, 2]; aliasVar(a1);
            let a2 = [1, 2]; aliasObj(a2);
            let a3 = [1, 2]; aliasTernary(a3, true);
            let a4 = [1, 2]; aliasInner(a4);
            let a5 = [1, 2]; aliasDefault(a5);
            let shared = [3, 4];
            let p = aliasPair(shared, shared);
            if (round === 5) {
                res = [a1[0], a2[0], a3[0], a4[0], a5[0], p, shared[0]];
            }
        }
        res.join(",")
    "#;
    let expected = eval_vanilla_boa(script);
    let mut engine = BoaJitEngine::with_config(FAST_JIT_CONFIG);
    let actual = engine.eval(script).expect("alias copy-back script must succeed");
    assert_eq!(
        actual.as_string().map(|s| s.to_std_string_escaped()),
        expected.as_string().map(|s| s.to_std_string_escaped()),
        "aliased parameter mutations must copy back identically to Boa"
    );
}

#[test]
fn mutating_math_or_typed_array_globals_taints_and_deopts_in_boa_jit_engine() {
    let mut engine = BoaJitEngine::with_config(FAST_JIT_CONFIG);
    engine
        .eval(
            r#"
            function absPlus(x) {
                return Math.abs(x) + 1;
            }
            for (let i = 0; i < 6; i++) absPlus(-i);
            "#,
        )
        .expect("warmup absPlus");
    assert_eq!(
        engine.function_status("absPlus").map(|s| s.tier),
        Some(JitTier::Tier2Optimized),
        "absPlus must reach Tier-2 before Math.abs mutation"
    );

    // Mutate Math.abs inside a closure (invisible to top-level AST scan; caught by runtime guard!).
    let after_closure_mut = engine
        .eval("(() => { Math.abs = () => 999; })(); absPlus(-5)")
        .expect("call after dynamic Math.abs mutation");
    assert_eq!(after_closure_mut.as_number(), Some(1000.0));

    // Also test top-level tainting across separate evals on a fresh engine.
    let mut engine2 = BoaJitEngine::with_config(FAST_JIT_CONFIG);
    engine2
        .eval(
            r#"
            function absDouble(x) { return Math.abs(x) * 2; }
            for (let i = 0; i < 6; i++) absDouble(-3);
            "#,
        )
        .expect("warmup absDouble");
    let after_top_mut =
        engine2.eval("Math.abs = () => 50; absDouble(-3)").expect("top-level Math.abs mutation");
    assert_eq!(after_top_mut.as_number(), Some(100.0));

    // Test globalThis.Int32Array replacement tripping guard & deopting cleanly.
    let mut engine3 = BoaJitEngine::with_config(FAST_JIT_CONFIG);
    engine3
        .eval(
            r#"
            function makeLen(n) { return new Int32Array(n).length; }
            for (let i = 0; i < 6; i++) makeLen(4);
            "#,
        )
        .expect("warmup makeLen");
    let hijacked = engine3
        .eval("globalThis.Int32Array = function(n) { return { length: n + 77 }; }; makeLen(4)")
        .expect("globalThis.Int32Array override");
    assert_eq!(hijacked.as_number(), Some(81.0));
}

#[test]
fn bloom_filter_zero_and_huge_capacity_never_divide_by_zero_or_oom() {
    let mut zero = BloomFilterDeduplicator::new(0);
    assert!(!zero.insert_and_check(0xDEAD_BEEF));
    assert!(zero.insert_and_check(0xDEAD_BEEF));
    assert_eq!(zero.count(), 1);

    let mut huge = BloomFilterDeduplicator::new(usize::MAX);
    assert!(!huge.insert_and_check(0x1234_5678));
    assert!(huge.insert_and_check(0x1234_5678));
    assert_eq!(huge.count(), 1);
}

#[test]
fn run_interpreter_and_boa_jit_engine_terminate_infinite_loops_via_runtime_limits() {
    let res = run_interpreter("while (true) {}");
    match res {
        RunResult::Throw(msg) => {
            assert!(
                msg.contains("RuntimeLimitError") || msg.contains("loop iteration limit"),
                "expected loop iteration runtime limit throw, got: {msg}"
            );
        }
        other => panic!("expected RunResult::Throw on infinite loop, got: {other:?}"),
    }

    let mut engine = BoaJitEngine::new();
    let err = engine
        .eval("while (true) {}")
        .expect_err("BoaJitEngine::new must terminate infinite loops via runtime limits");
    let err_msg = err.to_string();
    assert!(
        err_msg.contains("RuntimeLimitError") || err_msg.contains("loop iteration limit"),
        "expected loop iteration runtime limit error, got: {err_msg}"
    );
}

#[test]
fn shrink_js_with_classifier_is_strictly_bounded_on_large_inputs() {
    let mut big = String::new();
    for i in 0..200 {
        big.push_str(&format!("let v_{i} = {i} + 1;\n"));
    }
    big.push_str("v_199;\n");

    let eval_count = AtomicUsize::new(0);
    let shrunk = shrink_js_with_classifier(&big, |cand| {
        eval_count.fetch_add(1, Ordering::Relaxed);
        cand.contains("v_199").then(|| String::from("synthetic_class"))
    });
    let total_evals = eval_count.load(Ordering::Relaxed);
    assert!(
        total_evals <= MAX_SHRINK_EVALS,
        "shrinker exceeded MAX_SHRINK_EVALS ({MAX_SHRINK_EVALS}): got {total_evals}"
    );
    assert!(shrunk.len() < big.len(), "shrinker should still make progress within budget");
}

#[test]
fn typed_array_kind_is_unsigned_small_matches_element_semantics() {
    assert!(TypedArrayKind::Uint8.is_unsigned_small());
    assert!(TypedArrayKind::Uint16.is_unsigned_small());
    assert!(!TypedArrayKind::Int32.is_unsigned_small());
    assert!(!TypedArrayKind::Float64.is_unsigned_small());
}
