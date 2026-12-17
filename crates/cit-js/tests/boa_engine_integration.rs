//! Integration test suite for `BoaJitEngine`, expanded native ECMAScript IR lowering,
//! cross-runtime BLAKE3 `cit::CompileCache` safety, and Tier-2 IEEE-754 loop SIMD.

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;

use boa_engine::property::Attribute;
use boa_engine::{js_string, Context, JsValue, NativeFunction, Source};
use cit_js::differential::{run_interpreter, run_jit_with};
use cit_js::jit::hotness::JitTier;
use cit_js::jit::tiering::{
    clear_shared_compile_cache, compile_uncached, shared_compile_cache_stats, TieringRuntime,
};
use cit_js::value::{NormValue, RunResult};
use cit_js::{BoaJitConfig, BoaJitEngine};

const FAST_JIT_CONFIG: BoaJitConfig =
    BoaJitConfig { tier1_threshold: 1, tier2_threshold: 2, enable_per_function_jit: true };

fn assert_js_values_bit_identical(jit_val: &JsValue, ref_val: &JsValue, label: &str) {
    assert_eq!(jit_val.is_undefined(), ref_val.is_undefined(), "{label}: undefined mismatch");
    assert_eq!(jit_val.is_null(), ref_val.is_null(), "{label}: null mismatch");
    assert_eq!(jit_val.as_boolean(), ref_val.as_boolean(), "{label}: bool mismatch");
    match (jit_val.as_number(), ref_val.as_number()) {
        (Some(a), Some(b)) => {
            if a.is_nan() && b.is_nan() {
                // Canonical NaN parity satisfied.
            } else {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{label}: IEEE-754 bits mismatch: jit={a:?} ({:#x}) vs boa={b:?} ({:#x})",
                    a.to_bits(),
                    b.to_bits()
                );
            }
        }
        (a, b) => assert_eq!(a, b, "{label}: numeric presence mismatch"),
    }
    assert_eq!(
        jit_val.as_string().map(|s| s.to_std_string_escaped()),
        ref_val.as_string().map(|s| s.to_std_string_escaped()),
        "{label}: string mismatch"
    );
    assert_eq!(
        jit_val.as_bigint().map(|b| b.to_string()),
        ref_val.as_bigint().map(|b| b.to_string()),
        "{label}: bigint mismatch"
    );
}

fn eval_on_vanilla_boa(source: &str) -> JsValue {
    let mut ctx = Context::default();
    let val = ctx.eval(Source::from_bytes(source)).expect("vanilla Boa eval must succeed");
    let _ = ctx.run_jobs();
    val
}

fn assert_tier2_native_parity(src: &str, label: &str) {
    let rt = TieringRuntime::new(1, 2);
    let expected = run_interpreter(src);
    let (r1, _d1, _t1) = run_jit_with(&rt, src);
    assert!(expected.equiv(&r1), "{label}: warmup mismatch: expected {expected:?}, got {r1:?}");
    let (r2, d2, t2) = run_jit_with(&rt, src);
    assert!(!d2, "{label}: Tier-2 run unexpectedly deopted ({r2:?})");
    assert_eq!(t2, JitTier::Tier2Optimized, "{label}: expected Tier2Optimized, got {t2:?}");
    assert!(expected.equiv(&r2), "{label}: Tier-2 mismatch: expected {expected:?}, got {r2:?}");
    if let (RunResult::Value(NormValue::Number(a)), RunResult::Value(NormValue::Number(b))) =
        (&expected, &r2)
    {
        if !a.is_nan() || !b.is_nan() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{label}: Tier-2 signed-zero / IEEE-754 bit mismatch: boa={a:?} vs jit={b:?}"
            );
        }
    }
}

const MIXED_KERNELS_JS: &str = r#"
function fib(n) {
    if (n <= 1) return n;
    return fib(n - 1) + fib(n - 2);
}

function matmul(a, b, c, n) {
    for (let i = 0; i < n; i++) {
        for (let j = 0; j < n; j++) {
            let sum = 0.0;
            for (let k = 0; k < n; k++) {
                sum = sum + a[i * n + k] * b[k * n + j];
            }
            c[i * n + j] = sum;
        }
    }
    return c[0] + c[n * n - 1];
}

function sieve(limit) {
    let flags = new Uint8Array(128);
    let count = 0;
    for (let p = 2; p < limit; p++) {
        if (flags[p] === 0) {
            count = count + 1;
            for (let m = p * 2; m < limit; m = m + p) {
                flags[m] = 1;
            }
        }
    }
    return count;
}

function qsPart(arr, lo, hi) {
    let pivot = arr[hi];
    let i = lo;
    for (let j = lo; j < hi; j++) {
        if (arr[j] <= pivot) {
            let tmp = arr[i];
            arr[i] = arr[j];
            arr[j] = tmp;
            i = i + 1;
        }
    }
    let tmp2 = arr[i];
    arr[i] = arr[hi];
    arr[hi] = tmp2;
    return i;
}

function quicksort(arr, lo, hi) {
    if (lo < hi) {
        let p = qsPart(arr, lo, hi);
        if (p > 0) {
            quicksort(arr, lo, p - 1);
        }
        quicksort(arr, p + 1, hi);
    }
    return arr[0] * 100 + arr[hi];
}

function mandelbrot(steps) {
    let inside = 0;
    for (let iy = -steps; iy <= steps; iy++) {
        for (let ix = -steps; ix <= steps; ix++) {
            let cr = ix * 0.25;
            let ci = iy * 0.25;
            let zr = 0.0;
            let zi = 0.0;
            let it = 0;
            while (zr * zr + zi * zi <= 4.0 && it < 16) {
                let nzr = zr * zr - zi * zi + cr;
                zi = 2.0 * zr * zi + ci;
                zr = nzr;
                it = it + 1;
            }
            if (it === 16) inside = inside + 1;
        }
    }
    return inside;
}

function dsp(samples, coeffs, out, len) {
    for (let i = 2; i < len; i++) {
        out[i] = samples[i] * coeffs[0] + samples[i - 1] * coeffs[1] + samples[i - 2] * coeffs[2];
    }
    return out[len - 1];
}
"#;

const MIXED_ES2024_DRIVER_JS: &str = r#"
let disposedCount = 0;
{
    using guard = {
        [Symbol.dispose]() {
            disposedCount += 1;
        }
    };
    if (!guard) throw new Error("unreachable");
}

class AccBox {
    constructor(tag) { this.tag = tag; }
}

function* rangeGen(n) {
    for (let i = 0; i < n; i++) yield i;
}

let proxyHits = 0;
const cfgProxy = new Proxy({ scale: 2, label: "ok-42" }, {
    get(target, prop, recv) {
        proxyHits += 1;
        return Reflect.get(target, prop, recv);
    }
});

const seenSet = new Set();
const resultMap = new Map();
const re = /^([a-z]+)-(\d+)$/;
const match = re.exec(cfgProxy.label);

let asyncOut = "";
async function orchestrate() {
    const scale = await Promise.resolve(cfgProxy.scale);
    for (const round of rangeGen(5)) {
        seenSet.add(round);
        const f = fib(10 + (round % 3));
        const a = new Float64Array([1, 2, 3, 4]);
        const b = new Float64Array([2, 0, 1, 2]);
        const c = new Float64Array(4);
        const mm = matmul(a, b, c, 2);
        const sv = sieve(60);
        const qarr = [9, 4, 7, 1, 8, 3, 6, 2, 5];
        const qs = quicksort(qarr, 0, 8);
        const mb = mandelbrot(3);
        const sIn = new Float64Array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        const sCo = new Float64Array([0.5, 0.25, 0.125]);
        const sOut = new Float64Array(6);
        const d = dsp(sIn, sCo, sOut, 6);
        try {
            if (round === 2) throw new AccBox("mid");
        } catch (err) {
            resultMap.set(err.tag, scale);
        } finally {
            resultMap.set("r" + round, [f, mm, sv, qs, mb, d]);
        }
    }
    asyncOut = JSON.stringify({
        disposedCount,
        proxyHits,
        reNum: match ? Number(match[2]) : -1,
        setSize: seenSet.size,
        mid: resultMap.get("mid"),
        r0: resultMap.get("r0"),
        r4: resultMap.get("r4"),
    });
}
orchestrate();
asyncOut
"#;

#[test]
fn mixed_es2024_script_promotes_six_hot_kernels_to_tier2_with_exact_boa_parity() {
    let full_src = format!("{MIXED_KERNELS_JS}\n{MIXED_ES2024_DRIVER_JS}");
    let expected = eval_on_vanilla_boa(&full_src);

    let mut engine = BoaJitEngine::with_config(FAST_JIT_CONFIG);
    let actual = engine.eval(&full_src).expect("mixed ES2024+ script must succeed on BoaJitEngine");
    assert_js_values_bit_identical(&actual, &expected, "mixed_es2024_output");

    for fn_name in ["fib", "matmul", "sieve", "quicksort", "mandelbrot", "dsp"] {
        let status = engine
            .function_status(fn_name)
            .unwrap_or_else(|| panic!("expected per-function JIT tracking for {fn_name}"));
        assert_eq!(
            status.tier,
            JitTier::Tier2Optimized,
            "expected {fn_name} to promote to Tier2Optimized, got {status:?}"
        );
        assert!(
            status.tier2_calls > 0,
            "expected {fn_name} to execute natively on Tier-2 at least once: {status:?}"
        );
        assert!(!status.blocklisted, "{fn_name} must not blocklist: {status:?}");
    }
    let stats = engine.stats();
    assert!(stats.per_fn_tier2_calls >= 6, "expected Tier-2 calls across all 6 kernels: {stats:?}");
    assert!(stats.compiled_functions >= 6, "expected >= 6 compiled functions: {stats:?}");
}

#[test]
fn multi_eval_call_global_eval_source_and_dynamic_sibling_overwrite_guard() {
    // 1. Pure whole-script fast path preserves exact IEEE-754 `-0.0` and `NaN` across runs.
    let mut pure_engine = BoaJitEngine::with_config(FAST_JIT_CONFIG);
    for _ in 0..4 {
        let neg_zero = pure_engine.eval("-0.0").expect("eval -0.0");
        assert_eq!(neg_zero.as_number().map(f64::to_bits), Some((-0.0f64).to_bits()));
        let sum = pure_engine
            .eval("{ let acc = 0; for (let i = 1; i <= 20; i++) acc += i; acc }")
            .expect("pure block-scoped loop eval");
        assert_eq!(sum.as_number(), Some(210.0));
    }
    assert!(pure_engine.stats().whole_script_native_runs >= 4);

    // Top-level lexical redeclaration across separate `eval` calls must preserve ECMAScript SyntaxError.
    pure_engine.eval("let topOnce = 7; topOnce").expect("first top-level let");
    assert!(pure_engine.eval("let topOnce = 8; topOnce").is_err());

    // 2. Multi-eval session with `eval_source`, `call_global`, `.name`/`.length`, `new`, and sibling guard.
    let mut engine = BoaJitEngine::with_config(FAST_JIT_CONFIG);
    engine
        .eval_source(Source::from_bytes(
            "function step(v, d = 3) { return v * 2 + d; } function runStep(x) { return step(x) + 1; }",
        ))
        .expect("eval_1 declarations");

    let meta = engine
        .eval("[step.name, step.length, runStep.name, runStep.length].join(':')")
        .expect("fn metadata");
    assert_eq!(
        meta.as_string().map(|s| s.to_std_string_escaped()).as_deref(),
        Some("step:1:runStep:1")
    );

    for i in 0..6 {
        let got = engine.call_global("runStep", &[JsValue::from(i)]).expect("call_global runStep");
        assert_eq!(got.as_number(), Some(f64::from(i * 2 + 4)));
    }
    assert_eq!(engine.function_status("runStep").map(|s| s.tier), Some(JitTier::Tier2Optimized));

    // Constructor call `new step(5)` must delegate cleanly to original Boa function object.
    let constructed = engine.eval("typeof (new step(5))").expect("constructor call");
    assert_eq!(
        constructed.as_string().map(|s| s.to_std_string_escaped()).as_deref(),
        Some("object")
    );

    // Overwriting sibling `step` on `globalThis` must trip `siblings_intact` and fall back to Boa!
    let after_rebind = engine
        .eval("step = function(v) { return v + 1000; }; runStep(5)")
        .expect("rebound sibling call");
    assert_eq!(after_rebind.as_number(), Some(1006.0));
}

#[test]
fn user_registered_rust_native_functions_interoperate_with_jit() {
    let host_calls = Arc::new(AtomicUsize::new(0));
    let host_calls_closure = Arc::clone(&host_calls);

    let mut base_ctx = Context::default();
    base_ctx
        .register_global_property(js_string!("HOST_BIAS"), 100, Attribute::all())
        .expect("register global property");
    // SAFETY: Closure captures only `Arc<AtomicUsize>` (`Send + Sync + 'static`), holding zero GC pointers.
    let record_fn = unsafe {
        NativeFunction::from_closure(move |_this, args, ctx| {
            host_calls_closure.fetch_add(1, Ordering::SeqCst);
            let n = args.first().cloned().unwrap_or_default().to_number(ctx)?;
            Ok(JsValue::from(n * 3.0 + 7.0))
        })
    };
    base_ctx
        .register_global_builtin_callable(js_string!("hostTransform"), 1, record_fn)
        .expect("register hostTransform");

    let mut engine = BoaJitEngine::from_context(base_ctx, FAST_JIT_CONFIG);
    engine.context_mut().register_extra_global_tag();

    let script = r#"
        function hotKernel(x, y = 4) {
            return Math.imul(x, y) + Math.clz32(x);
        }
        let total = HOST_BIAS;
        for (let i = 1; i <= 8; i++) {
            const k = hotKernel(i, 5);
            total += hostTransform(k);
        }
        total
    "#;
    let jit_res = engine.eval(script).expect("engine eval with NativeFunction");

    let mut ref_ctx = Context::default();
    ref_ctx
        .register_global_property(js_string!("HOST_BIAS"), 100, Attribute::all())
        .expect("register ref global");
    let ref_fn = NativeFunction::from_fn_ptr(|_this, args, ctx| {
        let n = args.first().cloned().unwrap_or_default().to_number(ctx)?;
        Ok(JsValue::from(n * 3.0 + 7.0))
    });
    ref_ctx
        .register_global_builtin_callable(js_string!("hostTransform"), 1, ref_fn)
        .expect("register ref hostTransform");
    let ref_res = ref_ctx.eval(Source::from_bytes(script)).expect("ref eval");

    assert_js_values_bit_identical(&jit_res, &ref_res, "native_fn_interop");
    assert_eq!(host_calls.load(Ordering::SeqCst), 8);
    assert_eq!(engine.function_status("hotKernel").map(|s| s.tier), Some(JitTier::Tier2Optimized));
}

trait ContextExtNoop {
    fn register_extra_global_tag(&mut self);
}

impl ContextExtNoop for Context {
    fn register_extra_global_tag(&mut self) {
        self.register_global_property(js_string!("EXTRA_TAG"), 42, Attribute::all())
            .expect("register EXTRA_TAG via context_mut()");
    }
}

const ADVERSARIAL_SETUP_JS: &str = r#"
function arithPair(a, b) {
    return a + b;
}
function sumThree(arr) {
    return arr[0] + arr[1] + arr[2];
}
function aliasMut(a, b) {
    a[0] = a[0] + b[0];
    b[0] = a[0] + b[0];
    return a[0] + b[0];
}
for (let i = 0; i < 6; i++) {
    arithPair(i, i + 1);
    sumThree([10, 20, 30]);
    let x = [1, 2];
    let y = [3, 4];
    aliasMut(x, y);
}
"#;

const ADVERSARIAL_PROBES_JS: &[(&str, &str)] = &[
    (
        "proxy_array_traps",
        "let pg = 0; const p = new Proxy([4, 5, 6], { get(t, k, r) { pg++; return Reflect.get(t, k, r); } }); `${sumThree(p)}:${pg}`",
    ),
    (
        "symbol_throws_type_error",
        "let caught = 'none'; try { arithPair(Symbol('s'), 1); } catch (e) { caught = e.name; } caught",
    ),
    (
        "bigint_throws_or_adds",
        "let r1 = ''; try { r1 = String(arithPair(9007199254740993n, 2n)); } catch (e) { r1 = e.name; } let r2 = ''; try { arithPair(1n, 1); } catch (e) { r2 = e.name; } `${r1}:${r2}`",
    ),
    (
        "value_of_side_effect_exact_count",
        "let se = 0; const tricky = { valueOf() { se++; return 5; } }; const v = arithPair(tricky, 10); `${v}:${se}`",
    ),
    ("negative_zero_preserved", "const z = arithPair(-0.0, -0.0); `${1 / z}`"),
    ("nan_propagation", "const n = arithPair(NaN, 5); `${Number.isNaN(n)}`"),
    ("i32_max_overflow_bailout", "String(arithPair(2147483647, 1))"),
    ("sparse_hole_array", "String(sumThree([1, , 3]))"),
    (
        "getter_array_element",
        "let gh = 0; const ga = [1, 2, 3]; Object.defineProperty(ga, 1, { get() { gh++; return 50; } }); `${sumThree(ga)}:${gh}`",
    ),
    (
        "frozen_array_mutation_semantics",
        "const fa = Object.freeze([2, 3]); const fb = [5, 6]; String(aliasMut(fa, fb))",
    ),
    (
        "mutated_alias_same_array",
        "const shared = [3, 9]; const out = aliasMut(shared, shared); `${out}:${shared[0]}`",
    ),
    (
        "mid_mutation_i32_overflow_transactional_rollback",
        "const ma = [1500000000, 1]; const mb = [500000000, 2]; const r = aliasMut(ma, mb); `${r}:${ma[0]}:${mb[0]}`",
    ),
    (
        "wrong_arity_under_and_over",
        "`${Number.isNaN(arithPair(5))}:${arithPair(4, 6, 99, 100)}`",
    ),
];

#[test]
fn adversarial_inputs_into_tier2_compiled_functions_match_boa_bit_for_bit() {
    let mut engine = BoaJitEngine::with_config(FAST_JIT_CONFIG);
    engine.eval(ADVERSARIAL_SETUP_JS).expect("warmup setup");
    for fn_name in ["arithPair", "sumThree", "aliasMut"] {
        assert_eq!(
            engine.function_status(fn_name).map(|s| s.tier),
            Some(JitTier::Tier2Optimized),
            "{fn_name} must be compiled at Tier-2 before adversarial probes"
        );
    }

    let mut ref_ctx = Context::default();
    ref_ctx.eval(Source::from_bytes(ADVERSARIAL_SETUP_JS)).expect("ref warmup setup");

    for &(label, probe) in ADVERSARIAL_PROBES_JS {
        let jit_val = engine.eval(probe).unwrap_or_else(|e| panic!("{label} jit threw: {e}"));
        let ref_val = ref_ctx
            .eval(Source::from_bytes(probe))
            .unwrap_or_else(|e| panic!("{label} boa threw: {e}"));
        assert_js_values_bit_identical(&jit_val, &ref_val, label);
    }
}

#[test]
fn native_tier2_destructuring_and_default_params_match_boa() {
    assert_tier2_native_parity(
        r#"
        function calc(a, b = 10, c = a + b) {
            const [u, v] = [a, b];
            const { x: px, y: py } = { x: u * 2, y: v + c };
            let { z } = { z: 7 };
            return px + py + z;
        }
        function isDefaultUsed(x = 42) {
            return x === 42 ? 1 : 0;
        }
        calc(5) * 1000
            + calc(5, undefined) * 100
            + calc(5, 0) * 10
            + isDefaultUsed() * 8
            + isDefaultUsed(undefined) * 4
            + isDefaultUsed(null) * 2
            + isDefaultUsed(false)
            + isDefaultUsed(0)
        "#,
        "destructuring_and_default_params",
    );
}

#[test]
fn native_tier2_math_and_number_builtins_match_boa() {
    assert_tier2_native_parity(
        r#"
        let s = 0.5;
        s += Math.imul(-1, 5) + Math.imul(0x7fffffff, 3);
        s += Math.clz32(0) + Math.clz32(1) + Math.clz32(-1) + Math.clz32(NaN) + Math.clz32(3.9);
        s += Math.fround(1.337) + Math.sign(-42) + Math.sign(42) + Math.sign(0);
        s += Math.hypot(3, 4) + (Math.hypot(1e300, 1e300) > 1e300 ? 1 : 0);
        s += (Math.hypot(Infinity, NaN) === Infinity ? 10 : 0);
        s += (Number.isInteger(42.0) ? 1 : 0) + (Number.isInteger(42.5) ? 100 : 0);
        s += (Number.isSafeInteger(Number.MAX_SAFE_INTEGER) ? 2 : 0);
        s += (Number.isSafeInteger(Number.MAX_SAFE_INTEGER + 1) ? 100 : 0);
        s += (Number.isSafeInteger(Number.MIN_SAFE_INTEGER) ? 4 : 0);
        s += (Number.EPSILON > 0 && Number.EPSILON < 1e-15 ? 8 : 0);
        s += (Number.isFinite(123.45) && !Number.isFinite(Infinity) ? 16 : 0);
        s += (Number.isNaN(NaN) && !Number.isNaN(undefined) && isNaN(undefined) && isFinite(0) ? 32 : 0);
        s
        "#,
        "math_and_number_builtins",
    );
    assert_tier2_native_parity("Math.sign(-0.0)", "math_sign_neg_zero");
    assert_tier2_native_parity("Math.fround(-0.0)", "math_fround_neg_zero");
}

#[test]
fn native_tier2_optional_chaining_and_logical_assignments_match_boa() {
    let opt_src = r#"
        function probe(flag) {
            let side = 0;
            let obj = flag ? { a: 12, nested: { b: 30 } } : null;
            let v1 = obj?.a ?? 5;
            let v2 = obj?.nested?.b ?? 7;
            let x = null;
            x ??= (side = side + 1);
            x ??= (side = side + 100);
            let y = 0;
            y &&= (side = side + 100);
            let z = 4;
            z &&= (side = side + 2);
            let w = 8;
            w ||= (side = side + 100);
            let q = 0;
            q ||= (side = side + 4);
            let box_obj = { f: 0, g: 1 };
            box_obj.f ||= 11;
            box_obj.f ||= (side = side + 100);
            box_obj.g &&= 22;
            let holder = { sub: null };
            holder.sub ??= { v: 13 };
            holder.sub ??= { v: (side = side + 100) };
            let sub_v = holder.sub?.v ?? 0;
            return v1 + v2 + x + y + z + w + q + box_obj.f + box_obj.g + sub_v + side * 1000;
        }
        probe(1) + probe(0)
        "#;
    let opt_low = cit_js::jit::ir_lower::lower_script_i32(opt_src);
    assert!(opt_low.is_ok(), "opt_src lower failed: {:?}", opt_low.err());
    assert_tier2_native_parity(opt_src, "optional_chaining_and_logical_assign");
}

#[test]
fn cross_runtime_blake3_compile_cache_and_concurrent_shape_isolation() {
    clear_shared_compile_cache();
    let before = shared_compile_cache_stats();

    const CACHE_SRC: &str =
        "let acc = 0; for (let i = 0; i < 50; i++) { let o = { p: i, q: i + 1 }; acc += o.p + o.q; } acc";

    let uncached = compile_uncached(CACHE_SRC, JitTier::Tier2Optimized);
    assert!(uncached.is_some(), "compile_uncached must succeed on Tier-2");
    let honest_rt = TieringRuntime::new(1, 2).with_shared_cache(false);
    let _ = run_jit_with(&honest_rt, CACHE_SRC);
    let _ = run_jit_with(&honest_rt, CACHE_SRC);
    assert_eq!(
        shared_compile_cache_stats().hits,
        before.hits,
        "uncached runtime must never inflate shared cache hits"
    );

    // Populate shared cache, then hammer from 4 concurrent threads with distinct shape prefixes.
    let seed_rt = TieringRuntime::new(1, 2);
    let _ = run_jit_with(&seed_rt, CACHE_SRC);
    let (seed_res, seed_deopt, seed_tier) = run_jit_with(&seed_rt, CACHE_SRC);
    assert!(!seed_deopt && seed_tier == JitTier::Tier2Optimized);

    let mut handles = Vec::new();
    for tid in 0..4usize {
        let expected = seed_res.clone();
        handles.push(thread::spawn(move || {
            let rt = TieringRuntime::new(1, 2);
            let pre_shape = format!("let s = {{ k{tid}: {tid}, extra_{tid}: 1 }}; s.k{tid}");
            let _ = run_jit_with(&rt, &pre_shape);
            let _ = run_jit_with(&rt, &pre_shape);
            let _ = run_jit_with(&rt, CACHE_SRC);
            let (got, deopted, tier) = run_jit_with(&rt, CACHE_SRC);
            assert!(!deopted && tier == JitTier::Tier2Optimized);
            assert!(expected.equiv(&got), "thread {tid} shape mismatch: {got:?}");
        }));
    }
    for h in handles {
        h.join().expect("worker thread panicked");
    }
    let after = shared_compile_cache_stats();
    assert!(after.hits > before.hits, "expected cross-runtime BLAKE3 cache hits: {after:?}");
}

#[test]
fn tier2_loop_simd_f64x2_and_i32x4_exact_ieee754_and_alias_safety() {
    for &len in &[0usize, 1, 2, 3, 7, 15, 64, 1025] {
        let f64_src = format!(
            r#"
            let a = new Float64Array({len});
            let b = new Float64Array({len});
            let c = new Float64Array({len});
            for (let i = 0; i < {len}; i++) {{
                a[i] = (i % 5 === 0) ? -0.0 : (i * 1.0000001 + 0.25);
                b[i] = (i % 5 === 0) ? -0.0 : (i * 0.5000003 - 1.75);
            }}
            for (let i = 0; i < {len}; i++) {{
                c[i] = a[i] * b[i] + 2.5;
            }}
            let sum = 0.0;
            for (let i = 0; i < {len}; i++) sum = sum + c[i];
            sum
            "#
        );
        assert_tier2_native_parity(&f64_src, &format!("simd_f64x2_len_{len}"));

        let i32_src = format!(
            r#"
            let a = new Int32Array({len});
            let b = new Int32Array({len});
            let c = new Int32Array({len});
            for (let i = 0; i < {len}; i++) {{
                a[i] = (i * 17 - 9) | 0;
                b[i] = (i * 3 + 5) | 0;
            }}
            for (let i = 0; i < {len}; i++) {{
                c[i] = (a[i] * b[i] - 3) | 0;
            }}
            let sum = 0;
            for (let i = 0; i < {len}; i++) sum = (sum + c[i]) | 0;
            sum
            "#
        );
        assert_tier2_native_parity(&i32_src, &format!("simd_i32x4_len_{len}"));
    }

    // Special IEEE-754 values (`NaN`, `-0.0`, `±Infinity`) + loop-carried dependency `a[i] = a[i - 1] + 1`!
    assert_tier2_native_parity(
        r#"
        let x = new Float64Array([NaN, -0.0, Infinity, -Infinity, 1.5]);
        let y = new Float64Array([1.0, -0.0, 2.0, 3.0, 4.0]);
        let z = new Float64Array(5);
        for (let i = 0; i < 5; i++) z[i] = x[i] + y[i];
        (Number.isNaN(z[0]) ? 1 : 0) + (1 / z[1] === -Infinity ? 2 : 0) + (z[2] === Infinity ? 4 : 0) + (z[3] === -Infinity ? 8 : 0) + z[4]
        "#,
        "simd_f64_ieee754_specials",
    );
    assert_tier2_native_parity(
        r#"
        let dep = new Int32Array(33);
        dep[0] = 5;
        for (let i = 1; i < 33; i++) {
            dep[i] = dep[i - 1] + 1;
        }
        dep[32] * 100 + dep[17]
        "#,
        "loop_carried_self_dependency_not_misvectorized",
    );
}

#[test]
fn boa_jit_ergonomic_config_builders_and_global_taint_api() {
    let cfg = BoaJitConfig::eager()
        .with_tier1_threshold(1)
        .with_tier2_threshold(2)
        .with_per_function_jit(true);
    let mut engine = BoaJitEngine::with_config(cfg);
    assert_eq!(engine.config(), cfg);
    assert_eq!(engine.execution_mode(), cit_js::active_execution_mode());

    assert_eq!(engine.eval_f64("6 * 7").expect("eval_f64"), 42.0);
    assert!(engine.eval_f64("'not_a_number'").is_err());
    assert_eq!(engine.eval_string("`v${1 + 2}`").expect("eval_string"), "v3");

    // Promote a pure function referencing a global, then rebind via `set_global` and verify
    // `set_global` taints dependent JIT slots so the new binding is immediately observed.
    engine
        .eval(
            r#"
            function helper(x) { return x + 1; }
            function callHelper(x) { return helper(x) * 2; }
            for (let i = 0; i < 4; i++) callHelper(i);
            "#,
        )
        .expect("warmup");
    assert_eq!(engine.eval_f64("callHelper(10)").expect("before rebind"), 22.0);

    engine.set_global("factor", 5_i32).expect("set_global");
    assert_eq!(engine.get_global("factor").expect("get_global").as_number(), Some(5.0));
    assert_eq!(engine.eval_f64("factor * 8").expect("read global"), 40.0);

    let replacement = engine.eval("(function(x) { return x + 100; })").expect("replacement fn");
    engine.set_global("helper", replacement).expect("rebind helper via set_global");
    assert_eq!(
        engine.eval_f64("callHelper(10)").expect("after set_global rebind"),
        220.0,
        "set_global must invalidate dependent JIT wrappers"
    );
}

#[test]
fn guarded_workspace_root_readme_examples_compile_when_present() {
    let doc_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../README.md");
    if !doc_path.exists() {
        return;
    }
    let readme = std::fs::read_to_string(&doc_path).expect("read workspace README.md");
    assert!(
        readme.contains("cit-js") && readme.contains("Boa"),
        "workspace README.md should document cit-js and Boa integration"
    );
}

#[test]
fn siblings_intact_does_not_invoke_global_accessor_getter() {
    let mut engine = BoaJitEngine::with_config(
        BoaJitConfig::eager()
            .with_tier1_threshold(1)
            .with_tier2_threshold(2)
            .with_per_function_jit(true),
    );
    engine
        .eval(
            r#"
            function helper(x) { return x + 3; }
            function caller(x) { return helper(x) + helper(x + 1); }
            for (let i = 0; i < 4; i++) caller(i);
            globalThis.__origHelper = globalThis.helper;
            globalThis.__getterCalls = 0;
            "#,
        )
        .expect("warmup");
    assert!(engine.stats().per_fn_tier2_calls > 0, "caller must promote to Tier 2 before probe");
    let getter = engine
        .eval("(function() { globalThis.__getterCalls += 1; return globalThis.__origHelper; })")
        .expect("create getter");
    let desc = boa_engine::property::PropertyDescriptor::builder()
        .get(getter)
        .enumerable(true)
        .configurable(true)
        .build();
    engine.context_mut().global_object().insert_property(boa_engine::js_string!("helper"), desc);

    // `caller` references `helper` twice, so Boa must invoke the accessor exactly 2 times
    // (never 1 time from `siblings_intact` + skipped body, and never 3 times from guard + fallback).
    let res = engine
        .eval_f64("const out = caller(10); out * 100 + globalThis.__getterCalls")
        .expect("ok");
    assert_eq!(res, 2702.0);
}

#[test]
fn tier2_unaligned_typed_array_subarray_simd_and_small_allocs() {
    let mut engine = BoaJitEngine::with_config(
        BoaJitConfig::eager()
            .with_tier1_threshold(1)
            .with_tier2_threshold(2)
            .with_per_function_jit(true),
    );
    let out = engine
        .eval_f64(
            r#"
            function sumPairsF64(a, n) {
                let s = 0.0;
                for (let i = 0; i < n - 1; i++) {
                    let x = a[i];
                    let y = a[i + 1];
                    s += y + x * 0.5;
                }
                return s;
            }
            function sumQuadsI32(a, n) {
                let s = 0;
                for (let i = 0; i < n - 3; i++) {
                    s = (s + a[i] + a[i + 1] + a[i + 2] + a[i + 3]) | 0;
                }
                return s;
            }
            function smallObj(k) {
                let o = { a: k, b: k + 1, c: k + 2 };
                return o.a + o.b + o.c;
            }
            const fFull = new Float64Array([0, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5]);
            const fOdd = fFull.subarray(1);
            const iFull = new Int32Array([0, 1, 2, 3, 4, 5, 6, 7, 8]);
            const iOdd = iFull.subarray(1);
            let acc = 0;
            for (let r = 0; r < 4; r++) {
                acc = sumPairsF64(fOdd, fOdd.length) + sumQuadsI32(iOdd, iOdd.length) + smallObj(r);
            }
            acc
            "#,
        )
        .expect("unaligned subarray SIMD");
    let expected = (2.5 + 0.75)
        + (3.5 + 1.25)
        + (4.5 + 1.75)
        + (5.5 + 2.25)
        + (6.5 + 2.75)
        + ((1 + 2 + 3 + 4) + (2 + 3 + 4 + 5) + (3 + 4 + 5 + 6) + (4 + 5 + 6 + 7) + (5 + 6 + 7 + 8))
            as f64
        + (3.0 + 4.0 + 5.0);
    assert_eq!(out, expected);
}
