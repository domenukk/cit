//! Comprehensive conformance, zero-copy borrow soundness, and differential parity tests for:
//! 1. Zero-copy `TypedArray` borrowing (read-only direct, bailout-free in-place mutable,
//!    transactional TLS scratch rollback on bailout, aliasing, identity preservation, 0-length).
//! 2. All 9 ES2024 numeric `TypedArray`s (`Int8Array`, `Uint8Array`, `Uint8ClampedArray`,
//!    `Int16Array`, `Uint16Array`, `Int32Array`, `Uint32Array`, `Float32Array`, `Float64Array`),
//!    including ECMA-262 §7.1.11 `ToUint8Clamp` ties-to-even rounding and cross-kind specialization.
//! 3. All 21 ES6 transcendental `Math.*` intrinsics across Tier-1 CNP and Tier-2 Cranelift.

use boa_engine::{Context, JsValue, Source};
use cit_js::engine::{BoaJitConfig, BoaJitEngine};

fn eval_boa(src: &str) -> JsValue {
    let mut ctx = Context::default();
    ctx.eval(Source::from_bytes(src)).expect("upstream Boa eval must succeed")
}

fn eval_jit(src: &str, tier1: usize, tier2: usize) -> (JsValue, BoaJitEngine) {
    let cfg = BoaJitConfig::default().with_tier1_threshold(tier1).with_tier2_threshold(tier2);
    let mut engine = BoaJitEngine::with_config(cfg);
    let val = engine.eval(src).expect("BoaJitEngine eval must succeed");
    (val, engine)
}

fn assert_js_bit_exact(got: &JsValue, want: &JsValue, label: &str) {
    if let (Some(a), Some(b)) = (got.as_number(), want.as_number()) {
        if a.is_nan() && b.is_nan() {
            return;
        }
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{label}: number bit mismatch: got {a} ({:#x}) vs want {b} ({:#x})",
            a.to_bits(),
            b.to_bits()
        );
        return;
    }
    if let (Some(a), Some(b)) = (got.as_string(), want.as_string()) {
        assert_eq!(
            a.to_std_string_escaped(),
            b.to_std_string_escaped(),
            "{label}: string mismatch"
        );
        return;
    }
    assert_eq!(
        got.as_boolean(),
        want.as_boolean(),
        "{label}: value mismatch ({got:?} vs {want:?})"
    );
    assert_eq!(got.is_null(), want.is_null(), "{label}: null mismatch");
    assert_eq!(got.is_undefined(), want.is_undefined(), "{label}: undefined mismatch");
}

#[test]
fn zero_copy_typed_array_borrowing_aliasing_identity_and_bailout_rollback() {
    let src = r#"
        function dot_ro(a, b, n) {
            let s = 0;
            for (let i = 0; i < n; i++) {
                s = (s + ((a[i] * b[i]) | 0)) | 0;
            }
            return s;
        }
        function saxpy_inplace(dst, a, b, scale, n) {
            for (let i = 0; i < n; i++) {
                dst[i] = a[i] * scale + b[i];
            }
            return n;
        }
        function mutate_then_oob_bail(dst, n, extraIdx) {
            for (let i = 0; i < n; i++) {
                dst[i] = dst[i] + 10.0;
            }
            // Forces OOB bailout AFTER stores when extraIdx >= dst.length
            return dst[extraIdx];
        }
        function identity_ta(x) {
            return x;
        }
        function wrap_ta(x) {
            return [x];
        }

        const n = 64;
        const ia = new Int32Array(n);
        const ib = new Int32Array(n);
        const fa = new Float64Array(n);
        const fb = new Float64Array(n);
        const fdst = new Float64Array(n);
        for (let i = 0; i < n; i++) {
            ia[i] = i - 30;
            ib[i] = (i * 3) - 10;
            fa[i] = i * 0.5;
            fb[i] = i * 1.25;
            fdst[i] = 1.0;
        }

        // Warm to Tier-2 and exercise read-only direct borrow, aliased read-only, and in-place mut.
        let acc = 0;
        for (let r = 0; r < 6; r++) {
            acc = (acc + dot_ro(ia, ib, n)) | 0;
            acc = (acc + dot_ro(ia, ia, n)) | 0; // Same ArrayBuffer twice, both read-only!
            saxpy_inplace(fdst, fa, fb, 2.5, n);
        }

        // Overlapping ArrayBuffer views with mutation MUST fail closed cleanly to Boa.
        const sharedAb = new ArrayBuffer(64);
        const viewA = new Float64Array(sharedAb, 0, 6);
        const viewB = new Float64Array(sharedAb, 8, 6);
        for (let i = 0; i < 6; i++) viewA[i] = i + 1;
        saxpy_inplace(viewB, viewA, viewA, 2.0, 5);
        const overlapCheck = viewB[0] + viewB[1] + viewB[2] + viewB[3] + viewB[4];

        // Transactional rollback: write in loop, then trigger OOB read bailout -> Boa runs ONCE!
        const rb = new Float64Array([1.0, 2.0, 3.0, 4.0]);
        for (let r = 0; r < 5; r++) {
            mutate_then_oob_bail(rb, 4, 0);
        }
        const beforeBail = rb[0];
        const bailedRet = mutate_then_oob_bail(rb, 4, 99);
        const afterBail = rb[0];

        // Object identity preserved on zero-copy return; nested alloc wrapper still matches Boa.
        let idOk = true;
        for (let r = 0; r < 5; r++) {
            if (identity_ta(fa) !== fa) idOk = false;
            if (wrap_ta(fa)[0][4] !== fa[4]) idOk = false;
        }

        // Zero-length TypedArray must work cleanly.
        const empty = new Float64Array(0);
        const emptyRes = saxpy_inplace(empty, empty, empty, 2.0, 0);

        [
            acc,
            fdst[0],
            fdst[n - 1],
            overlapCheck,
            beforeBail,
            bailedRet === undefined ? 1 : 0,
            afterBail,
            idOk ? 1 : 0,
            emptyRes
        ].join(",");
    "#;

    let want = eval_boa(src);
    let (got_t2, eng_t2) = eval_jit(src, 1, 2);
    assert_js_bit_exact(&got_t2, &want, "zero-copy Tier-2");
    assert!(
        eng_t2.stats().per_fn_tier2_calls >= 10,
        "expected Tier-2 native execution, stats={:?}",
        eng_t2.stats()
    );

    let (got_t1, eng_t1) = eval_jit(src, 1, 10_000);
    assert_js_bit_exact(&got_t1, &want, "zero-copy Tier-1");
    assert!(
        eng_t1.stats().per_fn_tier1_calls >= 10,
        "expected Tier-1 native execution, stats={:?}",
        eng_t1.stats()
    );
}

const ALL_NINE_TYPED_ARRAYS_JS: &str = r#"
    function sum_any(arr, n) {
        let s = 0;
        for (let i = 0; i < n; i++) {
            s = s + arr[i];
        }
        return s;
    }
    function fill_i8(dst) {
        dst[0] = -128;
        dst[1] = 127;
        dst[2] = 128;
        dst[3] = 255;
        dst[4] = -129;
        return dst[0] + dst[1] + dst[2] + dst[3] + dst[4];
    }
    function fill_u8c(dst, fvals) {
        let exprRet = 0;
        for (let i = 0; i < fvals.length; i++) {
            const r = (dst[i] = fvals[i]);
            if (i === 0) exprRet = r;
        }
        let acc = 0;
        for (let i = 0; i < dst.length; i++) {
            acc = ((acc * 31) + dst[i]) | 0;
        }
        return acc + exprRet;
    }
    function fill_i16(dst) {
        dst[0] = -32768;
        dst[1] = 32767;
        dst[2] = 32768;
        dst[3] = 65535;
        return dst[0] + dst[1] + dst[2] + dst[3];
    }
    function fill_u32(dst) {
        dst[0] = -1;
        dst[1] = 2147483648;
        dst[2] = 4294967295;
        dst[3] = 4294967296 + 7;
        return dst[0] + dst[1] + dst[2] + dst[3];
    }
    function fill_f32(dst) {
        dst[0] = 1.1;
        dst[1] = -0.0;
        dst[2] = 16777217.0;
        dst[3] = 0.1 + 0.2;
        // Ensure store->load does NOT skip f32 single-precision rounding!
        return dst[0] + dst[2] + dst[3];
    }
    function alloc_and_copy_all() {
        const a = new Int8Array(4);
        a[0] = -5; a[1] = 200; a[2] = 127; a[3] = -128;
        const b = new Uint8ClampedArray([300, -10, 1.5, 2.5]);
        const c = new Int16Array([-40000, 32767, 32768, -1]);
        const d = new Uint32Array([-1, 0, 2147483648, 42]);
        const e = new Float32Array([1.1, 2.2, 3.3, 4.4]);
        return a[0] + a[1] + b[0] + b[1] + b[2] + b[3] + c[0] + c[2] + d[0] + d[2] + e[0] + e[3];
    }

    const i8 = new Int8Array(5);
    const u8 = new Uint8Array([0, 1, 128, 255]);
    const u8c = new Uint8ClampedArray(12);
    const clampInputs = new Float64Array([
        300.0, -5.0, 0.5, 1.5, 2.5, 3.5, 254.5, 254.6, 255.4, NaN, Infinity, -Infinity
    ]);
    const i16 = new Int16Array(4);
    const u16 = new Uint16Array([0, 1, 32768, 65535]);
    const i32 = new Int32Array([-2147483648, -1, 0, 2147483647]);
    const u32 = new Uint32Array(4);
    const f32 = new Float32Array(4);
    const f64 = new Float64Array([-1.5, 0.25, 3.5, 1e12]);

    let out = "";
    for (let r = 0; r < 5; r++) {
        const r_i8 = fill_i8(i8);
        const r_u8c = fill_u8c(u8c, clampInputs);
        const r_i16 = fill_i16(i16);
        const r_u32 = fill_u32(u32);
        const r_f32 = fill_f32(f32);
        const r_alloc = alloc_and_copy_all();
        // Polymorphic call site: same function invoked on all 9 TypedArray kinds!
        const poly =
            sum_any(i8, 5) +
            sum_any(u8, 4) +
            sum_any(u8c, 12) +
            sum_any(i16, 4) +
            sum_any(u16, 4) +
            sum_any(i32, 4) +
            sum_any(u32, 4) +
            sum_any(f32, 4) +
            sum_any(f64, 4);
        out = [r_i8, r_u8c, r_i16, r_u32, r_f32, r_alloc, poly, u8c[2], u8c[3], u8c[4], u8c[5], u8c[6], u8c[9]].join(",");
    }
    out;
"#;

#[test]
fn all_nine_es2024_typed_arrays_tier1_and_tier2_match_boa_bit_for_bit() {
    let want = eval_boa(ALL_NINE_TYPED_ARRAYS_JS);
    let (got_t2, eng_t2) = eval_jit(ALL_NINE_TYPED_ARRAYS_JS, 1, 2);
    assert_js_bit_exact(&got_t2, &want, "9-TypedArrays Tier-2");
    for name in
        ["sum_any", "fill_i8", "fill_u8c", "fill_i16", "fill_u32", "fill_f32", "alloc_and_copy_all"]
    {
        let st = eng_t2.function_status(name).expect("function must be registered");
        assert!(st.tier2_calls >= 4, "expected {name} to execute natively in Tier-2, got {st:?}");
    }

    let (got_t1, eng_t1) = eval_jit(ALL_NINE_TYPED_ARRAYS_JS, 1, 10_000);
    assert_js_bit_exact(&got_t1, &want, "9-TypedArrays Tier-1");
    assert!(
        eng_t1.stats().per_fn_tier1_calls >= 30,
        "expected polymorphic Tier-1 TypedArray calls, stats={:?}",
        eng_t1.stats()
    );
}

#[test]
fn all_twenty_one_es6_transcendental_math_methods_match_boa_and_taint_guard() {
    let src = r#"
        function run_math_unary(x) {
            return [
                Math.sin(x),
                Math.cos(x),
                Math.tan(x),
                Math.asin(x),
                Math.acos(x),
                Math.atan(x),
                Math.sinh(x),
                Math.cosh(x),
                Math.tanh(x),
                Math.asinh(x),
                Math.acosh(x),
                Math.atanh(x),
                Math.exp(x),
                Math.expm1(x),
                Math.log(x),
                Math.log2(x),
                Math.log10(x),
                Math.log1p(x),
                Math.cbrt(x),
            ];
        }
        function unary_checksum(x) {
            let s = 0.0;
            const vals = [
                Math.sin(x), Math.cos(x), Math.tan(x),
                Math.asin(x * 0.25), Math.acos(x * 0.25), Math.atan(x),
                Math.sinh(x), Math.cosh(x), Math.tanh(x),
                Math.asinh(x), Math.acosh(Math.abs(x) + 1.0), Math.atanh(x * 0.25),
                Math.exp(x), Math.expm1(x),
                Math.log(Math.abs(x) + 1.0), Math.log2(Math.abs(x) + 1.0),
                Math.log10(Math.abs(x) + 1.0), Math.log1p(Math.abs(x)),
                Math.cbrt(x)
            ];
            for (let i = 0; i < vals.length; i++) {
                s = s + vals[i];
            }
            return s;
        }
        function binary_math(a, b) {
            return Math.atan2(a, b) + Math.pow(a, b);
        }
        function math_edge_bits(x, y) {
            const p1 = Math.pow(1.0, Infinity);
            const p2 = Math.pow(-1.0, -Infinity);
            const p3 = Math.pow(NaN, 0.0);
            const p4 = Math.pow(x, y);
            const a1 = Math.atan2(x, y);
            const missing1 = Math.cbrt();
            const missing2 = Math.pow(2.0);
            return (p1 !== p1 ? 1 : 0)
                + (p2 !== p2 ? 2 : 0)
                + (p3 === 1.0 ? 4 : 0)
                + (missing1 !== missing1 ? 8 : 0)
                + (missing2 !== missing2 ? 16 : 0)
                + (p4 === p4 ? p4 : 0)
                + (a1 === a1 ? a1 : 0);
        }
        function cbrt_only(x) {
            return Math.cbrt(x);
        }

        const xs = [-2.5, -1.0, -0.5, -0.0, 0.0, 0.5, 1.0, 2.5];
        let acc = 0.0;
        for (let r = 0; r < 4; r++) {
            for (let i = 0; i < xs.length; i++) {
                acc = acc + unary_checksum(xs[i]);
                acc = acc + binary_math(xs[i] + 3.0, 1.5);
                acc = acc + math_edge_bits(xs[i], 2.0);
            }
        }
        const beforeTaint = cbrt_only(27.0) + cbrt_only(27.0) + cbrt_only(27.0);
        [acc, beforeTaint, run_math_unary(0.5).length].join(",");
    "#;
    let taint_src = r#"
        Math.cbrt = function(v) { return v + 1000; };
        cbrt_only(27.0);
    "#;

    let mut boa_ctx = Context::default();
    let want1 = boa_ctx.eval(Source::from_bytes(src)).expect("boa eval 1");
    let want2 = boa_ctx.eval(Source::from_bytes(taint_src)).expect("boa eval 2");

    let (got_t2, mut eng_t2) = eval_jit(src, 1, 2);
    assert_js_bit_exact(&got_t2, &want1, "ES6 Math Tier-2");
    assert!(
        eng_t2.stats().per_fn_tier2_calls >= 40,
        "expected Tier-2 native Math calls, stats={:?}",
        eng_t2.stats()
    );
    let got_t2_taint = eng_t2.eval(taint_src).expect("taint eval T2");
    assert_js_bit_exact(&got_t2_taint, &want2, "ES6 Math Tier-2 post-taint");

    let (got_t1, mut eng_t1) = eval_jit(src, 1, 10_000);
    assert_js_bit_exact(&got_t1, &want1, "ES6 Math Tier-1");
    assert!(
        eng_t1.stats().per_fn_tier1_calls >= 40,
        "expected Tier-1 native Math calls, stats={:?}",
        eng_t1.stats()
    );
    let got_t1_taint = eng_t1.eval(taint_src).expect("taint eval T1");
    assert_js_bit_exact(&got_t1_taint, &want2, "ES6 Math Tier-1 post-taint");
}

#[test]
fn adversarial_audit_bounds_sra_and_identity_regressions() {
    // 1. P0-2: `F64ToInt32(ModF64(u >>> 0, 4294967296))` wraps to `-1` and must NOT bypass bounds.
    let oob_mod_src = r#"
        function mod_wrap(u, arr) {
            let x = ((u >>> 0) % 4294967296) | 0;
            let hits = 0;
            for (let i = x; i < 1; i++) {
                arr[i] = 123;
                hits = hits + 1;
            }
            return hits + arr[0];
        }
        const a = new Int32Array([10, 20]);
        let r = 0;
        for (let k = 0; k < 4; k++) {
            r = mod_wrap(0, a);
        }
        r = mod_wrap(-1, a);
        r + "," + a[0] + "," + a[1];
    "#;
    let want_mod = eval_boa(oob_mod_src);
    let (got_mod_t2, _) = eval_jit(oob_mod_src, 1, 2);
    assert_js_bit_exact(&got_mod_t2, &want_mod, "P0-2 ModF64 negative wrap T2");
    let (got_mod_t1, _) = eval_jit(oob_mod_src, 1, 10_000);
    assert_js_bit_exact(&got_mod_t1, &want_mod, "P0-2 ModF64 negative wrap T1");

    // 2. P0-4: Local Float64Array read-before-store under SRA must yield 0.0 + new value, never SIGSEGV.
    let sra_f64_src = r#"
        function f64_load_before_store(n) {
            let a = new Float64Array(2);
            let x = a[0];
            a[0] = n + 1.5;
            return x + a[0];
        }
        let s = 0.0;
        for (let i = 0; i < 6; i++) s += f64_load_before_store(i);
        s;
    "#;
    let want_sra = eval_boa(sra_f64_src);
    let (got_sra, eng_sra) = eval_jit(sra_f64_src, 1, 2);
    assert_js_bit_exact(&got_sra, &want_sra, "P0-4 Float64Array SRA load-before-store");
    assert!(
        eng_sra.function_status("f64_load_before_store").is_some_and(|st| st.tier2_calls >= 4),
        "f64_load_before_store must execute natively in Tier-2"
    );

    // 3. P1-6 & P1-7: Aliased read-only `a === b` AND returned identity for DenseArray & alloc TypedArray.
    let ident_src = r#"
        function same(a, b) { return a === b && a[0] === b[0]; }
        function id_arr(a) { return a; }
        function id_ta_alloc(a) { let t = new Int32Array(1); t[0] = a[0]; return a; }
        const ta = new Int32Array([7, 8]);
        const arr = [1, 2];
        let ok = true;
        for (let i = 0; i < 5; i++) {
            ok = ok && same(ta, ta) && same(arr, arr) && (id_arr(arr) === arr) && (id_ta_alloc(ta) === ta);
        }
        ok;
    "#;
    let want_id = eval_boa(ident_src);
    let (got_id_t2, _) = eval_jit(ident_src, 1, 2);
    assert_js_bit_exact(&got_id_t2, &want_id, "P1-6/7 identity T2");
    let (got_id_t1, _) = eval_jit(ident_src, 1, 10_000);
    assert_js_bit_exact(&got_id_t1, &want_id, "P1-6/7 identity T1");
}

#[test]
fn adversarial_audit_stripping_strict_length_and_ctor_regressions() {
    // 4. P1-8: ASI preservation when stripping hoisted pure top-level FunctionDeclarations.
    let asi_src = "let a = [10, 20]\nfunction id(x) { return x; }\n[0];";
    let (got_asi, _) = eval_jit(asi_src, 1, 2);
    assert_js_bit_exact(&got_asi, &eval_boa(asi_src), "P1-8 ASI stripping");

    // 5. P1-9: Script-level `"use strict"` preserved on hoisted wrappers AND non-writable global error preserved.
    let strict_src = r#"
        "use strict";
        function setX(o) { o.x = 1; return o.x; }
        let caught = false;
        try {
            setX(Object.freeze({ x: 0 }));
        } catch (e) {
            caught = (e instanceof TypeError);
        }
        caught;
    "#;
    let (got_strict, _) = eval_jit(strict_src, 1, 2);
    assert_js_bit_exact(&got_strict, &eval_boa(strict_src), "P1-9 use strict preserved");

    let mut non_writable_eng = BoaJitEngine::with_config(BoaJitConfig {
        tier1_threshold: 1,
        tier2_threshold: 2,
        enable_per_function_jit: true,
    });
    non_writable_eng
        .eval(
            "Object.defineProperty(globalThis, 'locked_fn', { value: () => 1, writable: false, configurable: false });",
        )
        .expect("define non-writable global");
    let err_res = non_writable_eng.eval("function locked_fn(x) { return x + 1; }");
    assert!(
        err_res.is_err(),
        "P1-9: redeclaring non-writable global function must throw TypeError"
    );

    // 6. P1-10: Own `"length"` override on TypedArray and `%TypedArray%.prototype.length` override.
    let len_override_src = r#"
        function get_len(ta) { return ta.length; }
        const ta = new Int32Array([1, 2, 3]);
        for (let i = 0; i < 4; i++) get_len(ta);
        Object.defineProperty(ta, "length", { value: 999 });
        get_len(ta);
    "#;
    let (got_len, _) = eval_jit(len_override_src, 1, 2);
    assert_js_bit_exact(&got_len, &eval_boa(len_override_src), "P1-10 own length override");

    // 7. P1-11: Extra args side effects in `new Int32Array(4, (x = 99))`.
    let extra_arg_src = r#"
        function mk() { let x = 0; let a = new Int32Array(4, (x = 99)); return x + a.length; }
        let r = 0;
        for (let i = 0; i < 5; i++) r = mk();
        r;
    "#;
    let (got_extra, _) = eval_jit(extra_arg_src, 1, 2);
    assert_js_bit_exact(&got_extra, &eval_boa(extra_arg_src), "P1-11 extra constructor arg");
}

#[test]
fn v8_gap_optimizations_saxpy_dot_i26_overflow_nursery_and_lazy_budget() {
    // 1. `saxpy` with trailing `dst[n - 1] + dst[0]` runs in Tier-2 SIMD + zero-copy (including
    //    `n = 0` empty-buffer transactional safety and polymorphic wrong-shape TypedArray calls).
    let saxpy_src = r#"
        function saxpy(dst, x, y, a, n) {
            for (let i = 0; i < n; i++) {
                dst[i] = a * x[i] + y[i];
            }
            return dst[n - 1] + dst[0];
        }
        const n = 256;
        const dst = new Float64Array(n);
        const x = new Float64Array(n);
        const y = new Float64Array(n);
        for (let i = 0; i < n; i++) { x[i] = i * 0.25; y[i] = i * 1.5 - 3.0; }
        let s = 0.0;
        for (let r = 0; r < 4; r++) {
            s += saxpy(dst, x, y, 2.5, n);
        }
        const empty = new Float64Array(0);
        const empty_res = saxpy(empty, empty, empty, 2.5, 0);
        const u8 = new Uint8Array([1, 2, 3, 4]);
        const poly_res = saxpy(u8, u8, u8, 2, 4);
        [s, dst[0], dst[255], Number.isNaN(empty_res) ? 1 : 0, poly_res, u8[3]].join(",");
    "#;
    let (got_saxpy, eng_saxpy) = eval_jit(saxpy_src, 1, 2);
    let st_saxpy = eng_saxpy.stats();
    assert_js_bit_exact(&got_saxpy, &eval_boa(saxpy_src), "saxpy SIMD + zero-copy + n=0 + poly");
    assert!(st_saxpy.per_fn_tier2_calls >= 3, "expected Tier-2 calls on saxpy, got {st_saxpy:?}");

    // 2. `dot_i32` with `((a[i] * b[i]) | 0)`: tests BOTH the 4-wide `I32X4` `< 2^26` fast path
    //    AND mid-loop `>= 2^26` overflow fallback (`1_000_000_000 * 1_000_000_000` exceeds `2^53`
    //    in IEEE-754 `f64`, where naive `i32::wrapping_mul` would diverge from `ToInt32(f64*f64)`!).
    let dot_src = r#"
        function dot_i32(a, b, n) {
            let acc = 0;
            for (let i = 0; i < n; i++) {
                acc = (acc + ((a[i] * b[i]) | 0)) | 0;
            }
            return acc;
        }
        const n = 128;
        const a = new Int32Array(n);
        const b = new Int32Array(n);
        for (let i = 0; i < n; i++) {
            a[i] = (i * 137) - 4000;
            b[i] = (i * 251) - 8000;
        }
        let fast_sum = 0;
        for (let r = 0; r < 4; r++) {
            fast_sum = (fast_sum + dot_i32(a, b, n)) | 0;
        }
        a[19] = 1000000000;
        b[19] = 1000000000;
        a[73] = -1073741823;
        b[73] = 1073741823;
        const large_sum = dot_i32(a, b, n);
        fast_sum + ":" + large_sum;
    "#;
    let (got_dot, eng_dot) = eval_jit(dot_src, 1, 2);
    let st_dot = eng_dot.stats();
    assert_js_bit_exact(&got_dot, &eval_boa(dot_src), "dot_i32 SIMD + >=2^26 IEEE-754 fallback");
    assert!(st_dot.per_fn_tier2_calls >= 3, "expected Tier-2 calls on dot_i32, got {st_dot:?}");

    // 3. `new Array(10_000)` fast nursery allocation + `call_global` + lazy `ExecBudget` recursion
    //    (including clean bailout on runaway recursion > 512 frames).
    let sieve_and_fib_src = r#"
        function sieve(limit) {
            const flags = new Array(limit + 1);
            for (let i = 0; i <= limit; i++) flags[i] = 1;
            let count = 0;
            for (let p = 2; p <= limit; p++) {
                if (flags[p] === 1) {
                    count = count + 1;
                    for (let k = p + p; k <= limit; k = k + p) flags[k] = 0;
                }
            }
            return count;
        }
        function fib(n) {
            if (n <= 1) return n;
            return fib(n - 1) + fib(n - 2);
        }
        function runaway(n) {
            return runaway(n + 1) + 1;
        }
    "#;
    let mut eng = BoaJitEngine::with_config(BoaJitConfig {
        tier1_threshold: 1,
        tier2_threshold: 2,
        enable_per_function_jit: true,
    });
    eng.eval(sieve_and_fib_src).expect("install sieve/fib/runaway");
    for _ in 0..3 {
        let primes = eng.call_global("sieve", &[JsValue::from(10_000)]).expect("sieve(10000)");
        assert_eq!(primes.as_number(), Some(1229.0));
        let f14 = eng.call_global("fib", &[JsValue::from(14)]).expect("fib(14)");
        assert_eq!(f14.as_number(), Some(377.0));
    }
    let _ = eng.call_global("runaway", &[JsValue::from(0)]);
    let err = eng.call_global("runaway", &[JsValue::from(0)]);
    assert!(
        err.is_err(),
        "runaway recursion must bail at MAX_NATIVE_CALL_DEPTH and throw RangeError"
    );
}
