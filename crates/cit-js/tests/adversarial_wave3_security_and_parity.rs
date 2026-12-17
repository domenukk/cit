//! Gate-R regression tests for Wave-3 `cit-js` security, soundness, fuel, and Wasm SIMD fixes.

use std::io::Write;
use std::process::{Command, Stdio};

use boa_engine::{Context, Source};
use cit_js::differential::{run_interpreter, run_jit_with};
use cit_js::jit::backend::wasm::build_wasm_unit_module;
use cit_js::jit::ir_lower::{lower_function_entry, FnEntryParamSpec};
use cit_js::jit::tiering::{publish_native, NativeOutcome, NativeTier, TieringRuntime};
use cit_js::value::{
    alloc_context_record_heap, collect, heap_live_count, JitValue, NormValue, ObjHeader, RunResult,
    TypedArrayKind, ValueTag,
};
use cit_js::{BoaJitConfig, BoaJitEngine};

fn assert_jit_matches_boa(src: &str) {
    let expected = run_interpreter(src);
    let rt = TieringRuntime::new(1, 2).with_shared_cache(false);
    for round in 0..4 {
        let (got, _deopted, _tier) = run_jit_with(&rt, src);
        assert!(
            got.equiv(&expected),
            "round {round} mismatch for:\n{src}\n  expected: {expected:?}\n  got:      {got:?}"
        );
    }
}

#[test]
fn p0_1_untyped_typed_array_in_loop_never_confuses_with_dense_array() {
    // Reaches `licm::guards::hoist_array_shape_guards` with an unknown-origin `Val` holding a
    // `Uint8Array(64)` passed into a loop that reads `a.length` and `a[i]`. Must not elide
    // `shape_id == ARRAY_SHAPE_ID` or read out-of-bounds past the 24-byte `ObjHeader`.
    let src = r#"
        function sum_any(arr) {
            let s = 0;
            for (let i = 0; i < arr.length; i = i + 1) {
                s = s + arr[i];
            }
            return s;
        }
        let u = new Uint8Array(64);
        for (let i = 0; i < 64; i = i + 1) {
            u[i] = i & 7;
        }
        let flag = 1;
        let x = flag ? u : [1, 2, 3];
        sum_any(x)
    "#;
    assert_jit_matches_boa(src);

    let mut eng = BoaJitEngine::with_config(BoaJitConfig::eager());
    let out = eng.eval_f64(src).expect("eval_f64");
    assert_eq!(out, 224.0);
}

#[test]
fn p0_2_x86_64_tier1_reg_cache_rsi_scaled_respects_array_base() {
    // Same SSA index `i` indexing a large array followed by a small array in one basic block must
    // still bounds-check `small` on Tier-1 x86_64 CNP (never reuse `rsi_scaled` across bases).
    let src = r#"
        let big = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 42, 11];
        let small = [7];
        let i = 10;
        let a = big[i];
        let b = small[i];
        a + (b === undefined ? 1 : b)
    "#;
    if let Some(code) = publish_native(src, NativeTier::Tier1Cnp) {
        let outcome = code.call();
        assert!(
            !matches!(outcome, NativeOutcome::Ran(_)),
            "OOB load on `small[10]` after `big[10]` must bail on Tier-1, got {outcome:?}"
        );
    }
    assert_jit_matches_boa(src);
}

#[test]
fn p0_3_aliased_dense_array_never_leaks_heap_pointer_or_confuses_tag() {
    let src = r#"
        function f() {
            let a = [1, 2, 3];
            let box = { x: a };
            box.x[0] = { k: 99 };
            return a[0].k;
        }
        f()
    "#;
    assert_jit_matches_boa(src);

    let mut eng = BoaJitEngine::with_config(BoaJitConfig::eager());
    let script = r#"
        function poison(arr) {
            let box = { x: arr };
            box.x[0] = { k: 77 };
            return 1;
        }
        let target = [1, 2, 3];
        for (let i = 0; i < 4; i++) {
            target = [1, 2, 3];
            poison(target);
        }
        typeof target[0] === "object" && target[0].k === 77 ? 1 : 0
    "#;
    assert_eq!(eng.eval_f64(script).expect("eval_f64"), 1.0);
}

#[test]
fn p0_4_heap_context_record_inline_slots_and_gc_trace() {
    // SAFETY: baseline clean; no test objects are referenced afterwards.
    unsafe { collect(&[]) };
    assert_eq!(heap_live_count(), 0);

    let child_arr = cit_js::value::alloc_heap_object(
        0,
        cit_js::value::ObjKind::Array,
        Vec::new(),
        vec![JitValue::i32(9)],
    );
    let ctx_rec = alloc_context_record_heap(core::ptr::null_mut(), 3);
    // SAFETY: `ctx_rec` is a live 3-slot inline heap `ContextRecord`.
    unsafe {
        cit_js::value::ContextRecord::set_slot(ctx_rec, 0, 0, child_arr);
        cit_js::value::ContextRecord::set_slot(ctx_rec, 0, 2, JitValue::i32(123));
        assert_eq!(
            cit_js::value::ContextRecord::get_slot(ctx_rec, 0, 0).tag,
            ValueTag::Object as u32
        );
        assert_eq!(cit_js::value::ContextRecord::get_slot(ctx_rec, 0, 2).as_i32(), 123);
        collect(&[ctx_rec.cast::<ObjHeader>()]);
    }
    assert_eq!(heap_live_count(), 2, "rooted heap ContextRecord and its child array must survive");
    // SAFETY: clean up all test objects.
    unsafe { collect(&[]) };
    assert_eq!(heap_live_count(), 0);
}

#[test]
fn p1_1_post_loop_store_invalidates_licm_exit_load_forwarding() {
    let src_store = r#"
        function f(n) {
            let a = [0, 1];
            for (let i = 0; i < n; i = i + 1) {
                a[0] = a[0] + 1;
            }
            a[0] = 999;
            return a[0];
        }
        f(10)
    "#;
    assert_jit_matches_boa(src_store);
    assert!(run_interpreter(src_store).equiv(&RunResult::Value(NormValue::Number(999.0))));

    let src_call = r#"
        function overwrite(x) {
            x[0] = 555;
            return 0;
        }
        function g(n) {
            let a = [0, 1];
            for (let i = 0; i < n; i = i + 1) {
                a[0] = a[0] + 1;
            }
            overwrite(a);
            return a[0];
        }
        g(10)
    "#;
    assert_jit_matches_boa(src_call);
    assert!(run_interpreter(src_call).equiv(&RunResult::Value(NormValue::Number(555.0))));
}

#[test]
fn p1_2_unbounded_slp_and_outer_jam_loops_honor_loop_fuel() {
    // Pure FP SLP-shaped infinite loop (`>= 12` ops, `>= 2` divisions) must bail via loop fuel.
    let inf_slp = r#"
        let x1 = 1.5, y1 = 2.5, x2 = 3.5, y2 = 4.5;
        let vx1 = 0.01, vy1 = -0.01, vx2 = -0.02, vy2 = 0.02;
        let k = 0;
        while (k >= 0) {
            let dx = x1 - x2;
            let dy = y1 - y2;
            let d2 = dx * dx + dy * dy + 1.0;
            let inv1 = 1.0 / d2;
            let inv2 = 1.0 / (d2 + 1.0);
            vx1 = vx1 - dx * inv1;
            vy1 = vy1 - dy * inv1;
            vx2 = vx2 + dx * inv2;
            vy2 = vy2 + dy * inv2;
            x1 = x1 + vx1 * 0.001;
            y1 = y1 + vy1 * 0.001;
            x2 = x2 + vx2 * 0.001;
            y2 = y2 + vy2 * 0.001;
            k = k + 1;
            if (k > 1000000000) k = 0;
        }
        x1 + y1 + x2 + y2
    "#;
    if let Some(code) = publish_native(inf_slp, NativeTier::Tier2Cranelift) {
        let outcome = code.call();
        assert!(
            !matches!(outcome, NativeOutcome::Ran(_)),
            "unbounded SLP-shaped loop must bail via loop fuel, got {outcome:?}"
        );
    }
}

#[test]
fn p1_4_and_p1_5_prototype_pollution_chain_wrappers_and_typed_array_marshal() {
    // 1. Prototype pollution inside an IIFE must invalidate pure whole-script fast path.
    let mut eng = BoaJitEngine::with_config(BoaJitConfig::eager());
    eng.eval_string("(() => { Object.prototype.polluted_x = 42; })();").expect("pollute proto");
    let got = eng.eval_f64("({ a: 1 }).polluted_x").expect("read inherited prop");
    assert_eq!(got, 42.0, "Object.prototype mutation must be observed");

    // 2. Multi-hop call chain `a -> b -> c` (alphabetical caller-before-callee) stays on Tier-2.
    let mut chain_eng = BoaJitEngine::with_config(
        BoaJitConfig::new().with_tier1_threshold(1).with_tier2_threshold(2),
    );
    let chain_res = chain_eng
        .eval_f64(
            r#"
            function a(n) { return b(n) + 1; }
            function b(n) { return c(n) * 2; }
            function c(n) { return n + 3; }
            let acc = 0;
            for (let i = 0; i < 6; i++) {
                acc += a(i);
            }
            acc
        "#,
        )
        .expect("eval chain");
    assert_eq!(chain_res, 72.0);
    assert!(
        chain_eng.stats().per_fn_tier2_calls > 0,
        "a -> b -> c call chain must promote to Tier-2 instead of failing siblings_intact"
    );

    // 3. `JitValue::from_js_with_ctx` must ignore spoofed `constructor` getters on TypedArrays.
    let mut ctx = Context::default();
    let ta_val = ctx
        .eval(Source::from_bytes(
            r#"
            globalThis.__getter_ran = 0;
            let u = new Uint8Array([10, 20, 30, 40]);
            Object.defineProperty(u, "constructor", {
                get() { globalThis.__getter_ran += 1; return Float64Array; }
            });
            u
        "#,
        ))
        .expect("eval spoofed ta");
    let jv = JitValue::from_js_with_ctx(&ta_val, &mut ctx).expect("marshal real Uint8Array");
    let getter_ran = ctx
        .eval(Source::from_bytes("globalThis.__getter_ran"))
        .expect("read getter counter")
        .as_number()
        .expect("number");
    assert_eq!(getter_ran, 0.0, "marshal_typed_array must not invoke JS constructor getters");
    let roundtrip = jv.to_js_with_ctx(&mut ctx);
    assert_eq!(
        roundtrip.as_object().and_then(|o| o.get(0, &mut ctx).ok()).and_then(|v| v.as_number()),
        Some(10.0)
    );
    // SAFETY: clean up marshalled test object.
    unsafe { collect(&[]) };
}

#[test]
fn p2_1_wasm_dot_i32_simd_emits_v128_and_validates() {
    let src = r#"
        function dot_i32(a, b, n) {
            let sum = 0;
            for (let i = 0; i < n; i = i + 1) {
                sum = (sum + ((a[i] * b[i]) | 0)) | 0;
            }
            return sum;
        }
    "#;
    let mut lowered = lower_function_entry(
        src,
        "dot_i32",
        &[
            FnEntryParamSpec::TypedArray(TypedArrayKind::Int32),
            FnEntryParamSpec::TypedArray(TypedArrayKind::Int32),
            FnEntryParamSpec::I32,
        ],
    )
    .expect("lower dot_i32");
    cit_js::jit::opt::optimize_function(&mut lowered.func);
    let built = build_wasm_unit_module(&lowered.func, &[]).expect("build wasm dot_i32");
    assert!(built.wasm_bytes.starts_with(b"\0asm\x01\0\0\0"));

    if let Ok(mut val_child) = Command::new("wasm-tools")
        .args(["validate", "--features", "simd,multi-value", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        if let Some(mut stdin) = val_child.stdin.take() {
            stdin.write_all(&built.wasm_bytes).expect("write wasm");
        }
        let out = val_child.wait_with_output().expect("wait wasm-tools validate");
        assert!(
            out.status.success(),
            "wasm-tools validate failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    if let Ok(mut pr_child) = Command::new("wasm-tools")
        .args(["print", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        if let Some(mut stdin) = pr_child.stdin.take() {
            stdin.write_all(&built.wasm_bytes).expect("write wasm");
        }
        let out = pr_child.wait_with_output().expect("wait wasm-tools print");
        assert!(out.status.success());
        let wat = String::from_utf8_lossy(&out.stdout);
        assert!(
            wat.contains("i32x4.mul") && wat.contains("v128.any_true"),
            "expected <2^26-guarded i32x4.mul SIMD in Wasm WAT, got:\n{wat}"
        );
    }
}

#[test]
fn wave4_may_alias_phi_heterogeneous_store_does_not_confuse_i32_load() {
    let mut engine = BoaJitEngine::new();
    engine
        .eval(
            r#"
            function phiAlias(cond) {
                let a = [10, 20];
                let b = [30, 40];
                let p = cond ? a : b;
                p[0] = 1.5;
                return a[0] + b[0];
            }
            "#,
        )
        .expect("define phiAlias");
    for _ in 0..80 {
        let r1 =
            engine.eval("phiAlias(true)").expect("true").to_number(engine.context_mut()).unwrap();
        assert!((r1 - 31.5).abs() < 1e-12, "expected 31.5, got {r1}");
        let r2 =
            engine.eval("phiAlias(false)").expect("false").to_number(engine.context_mut()).unwrap();
        assert!((r2 - 11.5).abs() < 1e-12, "expected 11.5, got {r2}");
    }
}

#[test]
fn wave4_mutual_recursion_sibling_guards_array_proto_hoc_and_typed_array_marshal() {
    let mut engine = BoaJitEngine::new();
    engine
        .eval(
            r#"
            function evenRec(n) { return n === 0 ? 1 : oddRec(n - 1); }
            function oddRec(n) { return n === 0 ? 0 : evenRec(n - 1); }
            function mapDouble(arr) { return arr.map(x => x * 2); }
            "#,
        )
        .expect("define functions");
    for _ in 0..32 {
        assert_eq!(engine.eval("evenRec(6)").unwrap().as_i32(), Some(1));
        assert_eq!(engine.eval("mapDouble([1, 2, 3])[1]").unwrap().as_i32(), Some(4));
    }
    // Dynamic globalThis override on cyclic sibling must invalidate `evenRec`.
    engine.eval(r#"globalThis["oddRec"] = function() { return 999; };"#).expect("override oddRec");
    assert_eq!(engine.eval("evenRec(2)").unwrap().as_i32(), Some(999));

    // Overriding `Array.prototype.map` must invalidate `mapDouble`.
    engine.eval("Array.prototype.map = function() { return [777]; };").expect("override map");
    assert_eq!(engine.eval("mapDouble([1, 2, 3])[0]").unwrap().as_i32(), Some(777));

    // Data -> Accessor transition on `Object.prototype` must invalidate `pure_globals_intact`.
    let mut engine2 = BoaJitEngine::new();
    engine2
        .eval(
            r#"
            function readObj(o) { return o.x; }
            "#,
        )
        .expect("define readObj");
    for _ in 0..32 {
        assert_eq!(engine2.eval("readObj({ x: 5 })").unwrap().as_i32(), Some(5));
    }
    engine2
        .eval(
            r#"
            let getterHits = 0;
            Object.defineProperty(Object.prototype, "toString", {
                get() { getterHits++; return () => "custom"; },
                configurable: true,
            });
            "#,
        )
        .expect("define accessor on Object.prototype");
    assert_eq!(engine2.eval("readObj({ x: 5 })").unwrap().as_i32(), Some(5));

    // Unmarshalable TypedArray (`BigInt64Array`) must return `None` from `JitValue::from_js_with_ctx`,
    // never falling through to `marshal_object`.
    let mut ctx = boa_engine::Context::default();
    let bi = ctx
        .eval(boa_engine::Source::from_bytes("new BigInt64Array([1n, 2n])"))
        .expect("BigInt64Array");
    assert!(
        JitValue::from_js_with_ctx(&bi, &mut ctx).is_none(),
        "BigInt64Array must not fall through to marshal_object"
    );
}

#[test]
fn wave5_fast_paths_epoch_call_depth_and_simd_edge_cases() {
    use boa_engine::JsValue;
    // 1. Register-carried `call_depth` parity, exact depth bail at >= 512, and constant-return TCO.
    let mut engine = BoaJitEngine::with_config(cit_js::BoaJitConfig {
        tier1_threshold: 1,
        tier2_threshold: 1,
        enable_per_function_jit: true,
    });
    engine
        .eval(
            r#"
            function fib(n) { return n <= 1 ? n : (fib(n - 1) + fib(n - 2)) | 0; }
            function deep(n) { return n <= 0 ? 0 : (1 + deep(n - 1)) | 0; }
            function tailConst(n) { if (n <= 0) return 0; tailConst(n - 1); return 0; }
            function sumIv(n) {
                let s = 0;
                for (let i = 0; i < n; i++) s = (s + ((i ^ 0x5A) + ((i & 7) * 3))) | 0;
                return s;
            }
            function saxpy(dst, a, b, scale, n) {
                for (let i = 0; i < n; i++) dst[i] = a[i] * scale + b[i];
                return n > 0 ? dst[0] + dst[n - 1] : 0;
            }
            function dotI32(a, b, n) {
                let s = 0;
                for (let i = 0; i < n; i++) s = (s + ((a[i] * b[i]) | 0)) | 0;
                return s;
            }
            "#,
        )
        .expect("define wave5 fns");
    assert_eq!(engine.call_global("fib", &[JsValue::from(20)]).unwrap().as_i32(), Some(6765));
    // Exceeds MAX_NATIVE_CALL_DEPTH (512): bails cleanly to Boa Tier-0 (isolated engine because
    // `boa_engine` 0.22 `RuntimeLimit(StackSize)` can retain VM stack state after unwinding).
    let mut deep_engine = BoaJitEngine::with_config(cit_js::BoaJitConfig {
        tier1_threshold: 1,
        tier2_threshold: 1,
        enable_per_function_jit: true,
    });
    deep_engine
        .eval("function deep(n) { return n <= 0 ? 0 : (1 + deep(n - 1)) | 0; }")
        .expect("define deep");
    let deep_res = deep_engine.call_global("deep", &[JsValue::from(700)]);
    assert!(deep_res.is_err(), "deep(700) must bail to Boa and hit stack limit cleanly");
    assert_eq!(engine.call_global("tailConst", &[JsValue::from(1000)]).unwrap().as_i32(), Some(0));

    for n in [0, 1, 3, 4, 7, 8, 9, 64] {
        let mut expected: i32 = 0;
        for i in 0..n {
            expected = expected.wrapping_add((i ^ 0x5A) + ((i & 7) * 3));
        }
        assert_eq!(
            engine.call_global("sumIv", &[JsValue::from(n)]).unwrap().as_i32(),
            Some(expected),
            "sumIv({n})"
        );
    }

    // 2. 2x-unrolled saxpy aliasing (`dst === a` and native in-place `a[i] = a[i] * s + b[i]`).
    engine
        .eval(
            "function saxpyInPlace(a, b, s, n) { \
             for (let i = 0; i < n; i++) a[i] = a[i] * s + b[i]; \
             return n === 0 ? 0 : a[0] + a[n - 1]; }",
        )
        .expect("setup saxpyInPlace");
    for n in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 16] {
        let expected = if n == 0 { 0.0 } else { (1.0 * 2.5 + 0.5) + ((n as f64) * 2.5 + 0.5) };
        let res = engine
            .eval(&format!(
                "(() => {{ let a = new Float64Array({n}); let b = new Float64Array({n}); \
                 for (let i = 0; i < {n}; i++) {{ a[i] = i + 1; b[i] = 0.5; }} \
                 return saxpy(a, a, b, 2.5, {n}); }})()"
            ))
            .expect("aliased saxpy");
        assert!((res.as_number().unwrap() - expected).abs() < 1e-12, "saxpy alias n={n}");
        let res_ip = engine
            .eval(&format!(
                "(() => {{ let a = new Float64Array({n}); let b = new Float64Array({n}); \
                 for (let i = 0; i < {n}; i++) {{ a[i] = i + 1; b[i] = 0.5; }} \
                 return saxpyInPlace(a, b, 2.5, {n}); }})()"
            ))
            .expect("in-place saxpy");
        assert!((res_ip.as_number().unwrap() - expected).abs() < 1e-12, "saxpyInPlace n={n}");
    }
}

#[test]
fn wave5_dot_i32_deferred_bail_and_epoch_getter_invalidation() {
    use boa_engine::JsValue;
    let mut engine = BoaJitEngine::with_config(cit_js::BoaJitConfig {
        tier1_threshold: 1,
        tier2_threshold: 1,
        enable_per_function_jit: true,
    });
    engine
        .eval(
            "function dotI32(a, b, n) { \
             let s = 0; \
             for (let i = 0; i < n; i++) s = (s + ((a[i] * b[i]) | 0)) | 0; \
             return s; }",
        )
        .expect("setup dotI32");
    for bad_idx in [0usize, 5, 11] {
        let js = format!(
            "(() => {{ let a = new Int32Array(12); let b = new Int32Array(12); \
             for (let i = 0; i < 12; i++) {{ a[i] = i + 1; b[i] = 3; }} \
             a[{bad_idx}] = 100000001; b[{bad_idx}] = 100000003; return dotI32(a, b, 12); }})()"
        );
        let got = engine.eval(&js).expect("dotI32 i26 bail").as_i32().unwrap();
        let mut ref_ctx = boa_engine::Context::default();
        ref_ctx
            .eval(boa_engine::Source::from_bytes(
                "function dotI32(a,b,n){let s=0;for(let i=0;i<n;i++)s=(s+((a[i]*b[i])|0))|0;return s;}",
            ))
            .unwrap();
        let want =
            ref_ctx.eval(boa_engine::Source::from_bytes(js.as_str())).unwrap().as_i32().unwrap();
        assert_eq!(got, want, "dotI32 exact IEEE-754 f64 bail at lane {bad_idx}");
    }

    // 4. `context_epoch` invalidates a native-cached `call_global` when a `get_global` getter
    //    mutates a guarded intrinsic (`Math.abs`).
    engine
        .eval(
            r#"
            function callAbs(x) { return Math.abs(x); }
            Object.defineProperty(globalThis, "poison", {
                get() { Math.abs = () => 999; return 1; },
                configurable: true,
            });
            "#,
        )
        .expect("setup epoch getter");
    for _ in 0..3 {
        assert_eq!(engine.call_global("callAbs", &[JsValue::from(-7)]).unwrap().as_i32(), Some(7));
    }
    let _ = engine.get_global("poison").expect("trigger getter");
    assert_eq!(engine.call_global("callAbs", &[JsValue::from(-7)]).unwrap().as_i32(), Some(999));
}
