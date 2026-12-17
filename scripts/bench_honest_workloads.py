"""Workload definitions and Rust harness generators for `scripts/bench_honest.py`."""

from __future__ import annotations

import sys
from typing import Any

sys.dont_write_bytecode = True

# ── Shared JavaScript Workloads (identical across V8, Boa, cit-js Native & Wasm) ──
# Every workload takes runtime parameters and returns a deterministic numeric checksum verified
# across every engine. `mixed_es2024_fallback` is intentionally included as an honest non-JIT
# workload (heavy `Map` + `String` + `JSON`) demonstrating clean ~1.0x Boa Tier-0 fallback.
JS_WORKLOADS: list[dict[str, Any]] = [
    {
        "id": "sum_xor_loop",
        "kind": "scalar",
        "arg": 50_000,
        "desc": "Tight i32 bitwise + sum loop (n=50,000)",
        "code": """
function bench(n) {
    let s = 0;
    for (let i = 0; i < n; i++) {
        s = (s + ((i ^ 0x5A) + ((i & 7) * 3))) | 0;
    }
    return s;
}
""",
    },
    {
        "id": "fib_rec",
        "kind": "scalar",
        "arg": 26,
        "desc": "Recursive Fibonacci (n=26)",
        "code": """
function fib(n) {
    if (n <= 1) return n;
    return (fib(n - 1) + fib(n - 2)) | 0;
}
function bench(n) {
    return fib(n);
}
""",
    },
    {
        "id": "sieve_primes",
        "kind": "scalar",
        "arg": 10_000,
        "desc": "Sieve of Eratosthenes via `new Array(n)` (n=10,000)",
        "code": """
function bench(n) {
    let flags = new Array(n);
    for (let i = 0; i < n; i++) flags[i] = 1;
    let count = 0;
    for (let p = 2; p < n; p++) {
        if (flags[p] === 1) {
            count = (count + 1) | 0;
            for (let m = p + p; m < n; m += p) {
                flags[m] = 0;
            }
        }
    }
    return count;
}
""",
    },
    {
        "id": "mandelbrot_f64",
        "kind": "scalar",
        "arg": 64,
        "desc": "IEEE-754 f64 Mandelbrot grid (64x64, max 64 iters)",
        "code": """
function bench(size) {
    let total = 0;
    const inv = 1.0 / size;
    for (let y = 0; y < size; y++) {
        const ci = y * 2.0 * inv - 1.0;
        for (let x = 0; x < size; x++) {
            const cr = x * 2.5 * inv - 2.0;
            let zr = 0.0;
            let zi = 0.0;
            let iter = 0;
            while (iter < 64) {
                const zr2 = zr * zr;
                const zi2 = zi * zi;
                if (zr2 + zi2 > 4.0) break;
                zi = 2.0 * zr * zi + ci;
                zr = zr2 - zi2 + cr;
                iter = (iter + 1) | 0;
            }
            total = (total + iter) | 0;
        }
    }
    return total;
}
""",
    },
    {
        "id": "quicksort_i32",
        "kind": "scalar",
        "arg": 1_500,
        "desc": "In-place quicksort on PRNG array (n=1,500)",
        "code": """
function qsort(arr, lo, hi) {
    if (lo >= hi) return 0;
    const pivot = arr[(lo + hi) >> 1];
    let i = lo;
    let j = hi;
    while (i <= j) {
        while (arr[i] < pivot) i = (i + 1) | 0;
        while (arr[j] > pivot) j = (j - 1) | 0;
        if (i <= j) {
            const tmp = arr[i];
            arr[i] = arr[j];
            arr[j] = tmp;
            i = (i + 1) | 0;
            j = (j - 1) | 0;
        }
    }
    if (lo < j) qsort(arr, lo, j);
    if (i < hi) qsort(arr, i, hi);
    return 0;
}
function bench(n) {
    let arr = new Array(n);
    let seed = 1234567;
    for (let i = 0; i < n; i++) {
        seed = ((seed * 1103515245) + 12345) & 0x7FFFFFFF;
        arr[i] = seed;
    }
    qsort(arr, 0, n - 1);
    let chk = 0;
    for (let i = 0; i < n; i++) {
        chk = (chk + (arr[i] & 0xFF)) | 0;
    }
    return chk;
}
""",
    },
    {
        "id": "saxpy_f64_simd",
        "kind": "typed_f64",
        "arg": 4_096,
        "desc": "Float64Array SAXPY `dst[i] = a[i]*2.5 + b[i]` (n=4,096)",
        "code": """
function saxpy(dst, a, b, scale, n) {
    for (let i = 0; i < n; i++) {
        dst[i] = a[i] * scale + b[i];
    }
    return dst[n - 1] + dst[0];
}
""",
    },
    {
        "id": "dot_i32_simd",
        "kind": "typed_i32",
        "arg": 4_096,
        "desc": "Int32Array wrapping dot product (n=4,096)",
        "code": """
function dot_i32(a, b, n) {
    let sum = 0;
    for (let i = 0; i < n; i++) {
        sum = (sum + ((a[i] * b[i]) | 0)) | 0;
    }
    return sum;
}
""",
    },
    {
        "id": "mixed_es2024_fallback",
        "kind": "scalar",
        "arg": 400,
        "desc": "ES2024+ Map + JSON.stringify (honest Tier-0 fallback, n=400)",
        "code": """
function bench(n) {
    const m = new Map();
    for (let i = 0; i < n; i++) {
        m.set("k" + i, i * 3 + 1);
    }
    let s = 0;
    for (const [k, v] of m) {
        s += k.length + v;
    }
    return s + JSON.stringify({ size: m.size, s }).length;
}
""",
    },
]

# ── Shared Lua Workloads (100% valid Lua 5.1/LuaJIT AND Lua 5.4/cit-lua) ──
# Integer values stay within 53-bit exact float range so LuaJIT (`double`) and Lua 5.4 (`i64`)
# produce bit-for-bit identical outputs on every workload.
LUA_WORKLOADS: list[dict[str, Any]] = [
    {
        "id": "int_sum_loop",
        "kind": "scalar",
        "arg": 100_000,
        "desc": "Tight numeric for loop (n=100,000)",
        "code": """
return function(n)
    local s = 0
    for i = 1, n do
        s = (s + i * 3) % 1000000007
    end
    return s
end
""",
    },
    {
        "id": "fib_rec",
        "kind": "scalar",
        "arg": 26,
        "desc": "Recursive Fibonacci (n=26)",
        "code": """
local function fib(n)
    if n <= 1 then return n end
    return fib(n - 1) + fib(n - 2)
end
return function(n)
    return fib(n)
end
""",
    },
    {
        "id": "sieve_table",
        "kind": "scalar",
        "arg": 10_000,
        "desc": "Sieve of Eratosthenes on Lua table (n=10,000)",
        "code": """
return function(n)
    local comp = {}
    local count = 0
    for p = 2, n do
        if not comp[p] then
            count = count + 1
            local m = p + p
            while m <= n do
                comp[m] = true
                m = m + p
            end
        end
    end
    return count
end
""",
    },
    {
        "id": "table_dot_f64",
        "kind": "scalar",
        "arg": 4_096,
        "desc": "Float64 Lua table fill + dot product (n=4,096)",
        "code": """
return function(n)
    local a = {}
    local b = {}
    for i = 1, n do
        a[i] = i * 0.25
        b[i] = (n - i) * 0.5
    end
    local sum = 0.0
    for i = 1, n do
        sum = sum + a[i] * b[i]
    end
    return math.floor(sum)
end
""",
    },
    {
        "id": "closure_counter",
        "kind": "scalar",
        "arg": 50_000,
        "desc": "Lexical closure upvalue dispatch loop (n=50,000)",
        "code": """
local function make_acc(init)
    local v = init
    return function(d)
        v = (v + d) % 1000000007
        return v
    end
end
return function(n)
    local acc = make_acc(7)
    local last = 0
    for i = 1, n do
        last = acc(i)
    end
    return last
end
""",
    },
    {
        "id": "string_table_concat",
        "kind": "scalar",
        "arg": 1_000,
        "desc": "String array build + `table.concat` (n=1,000)",
        "code": """
return function(n)
    local parts = {}
    for i = 1, n do
        parts[i] = "item_" .. tostring(i)
    end
    local joined = table.concat(parts, ",")
    return #joined
end
""",
    },
    {
        "id": "byte_buf_xor_4k",
        "kind": "buf_xor",
        "arg": 4_096,
        "desc": "4 KiB byte-buffer transform + checksum (Lua table vs Tier-A slice)",
        "code": """
return function(n)
    local t = {}
    for i = 1, n do
        t[i] = (i * 17 + 31) % 256
    end
    local chk = 0
    for i = 1, n do
        local b = (t[i] + 90) % 256
        t[i] = b
        chk = (chk + b) % 1000000007
    end
    return chk
end
""",
        "tier_a_code": """
return function(buf, max_size)
    for i = 1, #buf do
        buf[i] = (buf[i] + 90) & 0xFF
    end
    return buf
end
""",
    },
]


def _rust_raw_str(s: str) -> str:
    return 'r####"' + s + '"####'


_JS_BODY_TEMPLATE = r"""
struct JsWorkload {
    id: &'static str,
    kind: &'static str,
    arg: i32,
    code: &'static str,
}

const WORKLOADS: &[JsWorkload] = &[
__JS_WORKLOADS__
];

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(|a, b| a.total_cmp(b));
    xs[xs.len() / 2]
}

fn setup_typed_f64_ctx(ctx: &mut Context, n: i32) -> (JsObject, Vec<JsValue>) {
    let init = format!(
        "globalThis.__fd = new Float64Array({n}); globalThis.__fa = new Float64Array({n}); \
         globalThis.__fb = new Float64Array({n}); \
         for (let i = 0; i < {n}; i++) {{ __fa[i] = i * 0.25 + 0.5; __fb[i] = (i % 97) * 1.5; }}"
    );
    ctx.eval(Source::from_bytes(init.as_str())).expect("init f64 arrays");
    let g = ctx.global_object();
    let f = g.get(JsString::from("saxpy"), ctx).unwrap().as_object().unwrap();
    let fd = g.get(JsString::from("__fd"), ctx).unwrap();
    let fa = g.get(JsString::from("__fa"), ctx).unwrap();
    let fb = g.get(JsString::from("__fb"), ctx).unwrap();
    (f, vec![fd, fa, fb, JsValue::from(2.5_f64), JsValue::from(n)])
}

fn setup_typed_i32_ctx(ctx: &mut Context, n: i32) -> (JsObject, Vec<JsValue>) {
    let init = format!(
        "globalThis.__ia = new Int32Array({n}); globalThis.__ib = new Int32Array({n}); \
         for (let i = 0; i < {n}; i++) {{ __ia[i] = (i * 3) | 0; __ib[i] = (1000 - i) | 0; }}"
    );
    ctx.eval(Source::from_bytes(init.as_str())).expect("init i32 arrays");
    let g = ctx.global_object();
    let f = g.get(JsString::from("dot_i32"), ctx).unwrap().as_object().unwrap();
    let ia = g.get(JsString::from("__ia"), ctx).unwrap();
    let ib = g.get(JsString::from("__ib"), ctx).unwrap();
    (f, vec![ia, ib, JsValue::from(n)])
}

fn measure_callable(
    call_once: &mut dyn FnMut() -> f64,
    warmup: usize,
    quick: bool,
) -> (f64, f64, usize) {
    for _ in 0..warmup {
        std::hint::black_box(call_once());
    }
    let t_probe = now_us();
    let mut last = call_once();
    let single_us = (now_us() - t_probe).max(0.5);
    let target_batch_us = if quick { 8_000.0 } else { 25_000.0 };
    let batch_iters = ((target_batch_us / single_us).ceil() as usize).clamp(1, 2_000);
    let batches = if quick { 3 } else { 5 };
    let mut samples = Vec::with_capacity(batches);
    for _ in 0..batches {
        let t0 = now_us();
        for _ in 0..batch_iters {
            last = call_once();
        }
        samples.push((now_us() - t0) / (batch_iters as f64));
    }
    (last, median(samples), batch_iters)
}

fn run_all_js_benches(is_wasm: bool, quick: bool) -> String {
    let mut items = Vec::new();
    for w in WORKLOADS {
        // 1. Upstream `boa_engine` 0.22 (persistent Context, pre-parsed function, zero re-parse).
        // Scoped so `boa_ctx` is dropped before `BoaJitEngine` runs, preventing `boa_gc` from
        // tracing two simultaneous live `Context` root graphs during the `cit-js` measurement.
        let (boa_val, boa_us, _) = {
            let mut boa_ctx = Context::default();
            boa_ctx.eval(Source::from_bytes(w.code)).expect("boa load");
            let (boa_fn, boa_args) = match w.kind {
                "typed_f64" => setup_typed_f64_ctx(&mut boa_ctx, w.arg),
                "typed_i32" => setup_typed_i32_ctx(&mut boa_ctx, w.arg),
                _ => {
                    let f = boa_ctx
                        .global_object()
                        .get(JsString::from("bench"), &mut boa_ctx)
                        .unwrap()
                        .as_object()
                        .unwrap();
                    (f, vec![JsValue::from(w.arg)])
                }
            };
            measure_callable(
                &mut || {
                    boa_fn
                        .call(&JsValue::undefined(), &boa_args, &mut boa_ctx)
                        .unwrap()
                        .to_number(&mut boa_ctx)
                        .unwrap()
                },
                2,
                quick,
            )
        };

        // 2. `cit-js` (`BoaJitEngine` eager Tier-2, measuring cold compile AND warm steady state).
        let mut jit = BoaJitEngine::with_config(BoaJitConfig {
            tier1_threshold: 1,
            tier2_threshold: 1,
            enable_per_function_jit: true,
        });
        jit.eval(w.code).expect("jit load");
        let (fn_name, jit_args) = match w.kind {
            "typed_f64" => {
                let (_, args) = setup_typed_f64_ctx(jit.context_mut(), w.arg);
                ("saxpy", args)
            }
            "typed_i32" => {
                let (_, args) = setup_typed_i32_ctx(jit.context_mut(), w.arg);
                ("dot_i32", args)
            }
            _ => ("bench", vec![JsValue::from(w.arg)]),
        };

        let t_cold = now_us();
        let cold_val = jit.call_global(fn_name, &jit_args).unwrap().as_number().unwrap();
        let cold_us = now_us() - t_cold;
        assert!(
            (cold_val - boa_val).abs() <= 1e-6 * boa_val.abs().max(1.0),
            "JS cold parity mismatch on {}: jit={cold_val} vs boa={boa_val}",
            w.id
        );

        let stats_before = jit.stats();
        let (jit_val, jit_us, _) = measure_callable(
            &mut || jit.call_global(fn_name, &jit_args).unwrap().as_number().unwrap(),
            if is_wasm { 8 } else { 4 },
            quick,
        );
        let stats_after = jit.stats();
        assert!(
            (jit_val - boa_val).abs() <= 1e-6 * boa_val.abs().max(1.0),
            "JS warm parity mismatch on {}: jit={jit_val} vs boa={boa_val}",
            w.id
        );
        let t2_delta =
            stats_after.per_fn_tier2_calls.saturating_sub(stats_before.per_fn_tier2_calls);
        let mode = if t2_delta > 0 {
            if is_wasm { "Wasm-T2" } else { "Native-T2" }
        } else {
            "Boa-T0"
        };

        items.push(format!(
            r#"{{"id":"{}","boa_us":{:.3},"jit_us":{:.3},"cold_us":{:.1},"val":{:.6},"mode":"{}"}}"#,
            w.id, boa_us, jit_us, cold_us, jit_val, mode
        ));
    }
    format!("[{}]", items.join(","))
}
"""


def js_bench_harness_rs(target_wasm: bool) -> str:
    wl_table = "\n".join(
        f'    JsWorkload {{ id: "{w["id"]}", kind: "{w["kind"]}", arg: {w["arg"]}, '
        f'code: {_rust_raw_str(w["code"])} }},'
        for w in JS_WORKLOADS
    )
    if target_wasm:
        header = """
use wasm_bindgen::prelude::*;
use cit::wasm::{clear_wasm_host_compiler, install_extern_c_wasm_compiler};
use boa_engine::{Context, JsObject, JsString, JsValue, Source};
use cit_js::{BoaJitConfig, BoaJitEngine};

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = performance)]
    fn now() -> f64;
}

fn now_us() -> f64 {
    now() * 1_000.0
}
"""
        entry = """
#[wasm_bindgen]
pub fn run_js_wasm_bench(quick: bool) -> String {
    install_extern_c_wasm_compiler();
    let out = run_all_js_benches(true, quick);
    clear_wasm_host_compiler();
    out
}
"""
    else:
        header = """
use std::time::Instant;
use boa_engine::{Context, JsObject, JsString, JsValue, Source};
use cit_js::{BoaJitConfig, BoaJitEngine};

fn now_us() -> f64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs_f64() * 1_000_000.0
}
"""
        entry = """
fn main() {
    let quick = std::env::args().any(|a| a == "--quick");
    println!("{}", run_all_js_benches(false, quick));
}
"""
    return header + _JS_BODY_TEMPLATE.replace("__JS_WORKLOADS__", wl_table) + entry


_LUA_NATIVE_TEMPLATE = r"""
use std::time::Instant;
use cit_lua::{compile_lua, LuaFunction};

struct LuaWorkload {
    id: &'static str,
    arg: i64,
    code: &'static str,
    tier_a_code: &'static str,
}

const WORKLOADS: &[LuaWorkload] = &[
__LUA_WORKLOADS__
];

fn now_us() -> f64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs_f64() * 1_000_000.0
}

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(|a, b| a.total_cmp(b));
    xs[xs.len() / 2]
}

fn measure_i64(call_once: &mut dyn FnMut() -> i64, warmup: usize, quick: bool) -> (i64, f64) {
    for _ in 0..warmup {
        std::hint::black_box(call_once());
    }
    let t_probe = now_us();
    let mut last = call_once();
    let single_us = (now_us() - t_probe).max(0.5);
    let target_batch_us = if quick { 8_000.0 } else { 25_000.0 };
    let batch_iters = ((target_batch_us / single_us).ceil() as usize).clamp(1, 5_000);
    let batches = if quick { 3 } else { 5 };
    let mut samples = Vec::with_capacity(batches);
    for _ in 0..batches {
        let t0 = now_us();
        for _ in 0..batch_iters {
            last = call_once();
        }
        samples.push((now_us() - t0) / (batch_iters as f64));
    }
    (last, median(samples))
}

fn main() {
    let quick = std::env::args().any(|a| a == "--quick");
    let mut items = Vec::new();
    for w in WORKLOADS {
        let t_cold = now_us();
        let func = LuaFunction::compile(w.code).expect("compile cit-lua");
        let cold_us = now_us() - t_cold;
        let (val, cit_us) =
            measure_i64(&mut || func.call::<i64>(w.arg).expect("cit-lua call"), 5, quick);

        let mut tier_a_us_str = String::from("null");
        if !w.tier_a_code.is_empty() {
            let mutator = compile_lua(w.tier_a_code).expect("compile tier-a");
            let init_buf: Vec<u8> =
                (1..=(w.arg as usize)).map(|i| ((i * 17 + 31) % 256) as u8).collect();
            let mut buf = init_buf.clone();
            let mut seed = 1u64;
            let (ta_val, ta_us) = measure_i64(
                &mut || {
                    buf.copy_from_slice(&init_buf);
                    let _ = mutator
                        .mutate_slice_in_place(&mut buf, w.arg as usize, &mut seed, 200_000)
                        .unwrap();
                    buf.iter().fold(0i64, |a, &b| (a + i64::from(b)) % 1_000_000_007)
                },
                5,
                quick,
            );
            assert_eq!(ta_val, val, "Tier-A parity mismatch on {}", w.id);
            tier_a_us_str = format!("{ta_us:.3}");
        }

        items.push(format!(
            r#"{{"id":"{}","cit_us":{:.3},"cold_us":{:.1},"tier_a_us":{},"val":{}}}"#,
            w.id, cit_us, cold_us, tier_a_us_str, val
        ));
    }
    println!("[{}]", items.join(","));
}
"""

_MLUA_TEMPLATE = r"""
use std::time::Instant;
use mlua::{Function, Lua};

struct LuaWorkload {
    id: &'static str,
    arg: i64,
    code: &'static str,
}

const WORKLOADS: &[LuaWorkload] = &[
__MLUA_WORKLOADS__
];

fn now_us() -> f64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs_f64() * 1_000_000.0
}

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(|a, b| a.total_cmp(b));
    xs[xs.len() / 2]
}

fn measure_i64(call_once: &mut dyn FnMut() -> i64, warmup: usize, quick: bool) -> (i64, f64) {
    for _ in 0..warmup {
        std::hint::black_box(call_once());
    }
    let t_probe = now_us();
    let mut last = call_once();
    let single_us = (now_us() - t_probe).max(0.5);
    let target_batch_us = if quick { 8_000.0 } else { 25_000.0 };
    let batch_iters = ((target_batch_us / single_us).ceil() as usize).clamp(1, 5_000);
    let batches = if quick { 3 } else { 5 };
    let mut samples = Vec::with_capacity(batches);
    for _ in 0..batches {
        let t0 = now_us();
        for _ in 0..batch_iters {
            last = call_once();
        }
        samples.push((now_us() - t0) / (batch_iters as f64));
    }
    (last, median(samples))
}

fn main() {
    let quick = std::env::args().any(|a| a == "--quick");
    let lua = Lua::new();
    __JIT_CHECK__
    let mut items = Vec::new();
    for w in WORKLOADS {
        let func: Function = lua.load(w.code).eval().expect("load lua func");
        let warmup = if "__FLAVOR__" == "luajit" { 40 } else { 3 };
        let (val, us) = measure_i64(
            &mut || func.call::<i64>(w.arg).expect("mlua call"),
            warmup,
            quick,
        );
        items.push(format!(r#"{{"id":"{}","us":{:.3},"val":{}}}"#, w.id, us, val));
    }
    println!("[{}]", items.join(","));
}
"""

_LUA_WASM_TEMPLATE = r"""
use cit::wasm::{clear_wasm_host_compiler, install_extern_c_wasm_compiler};
use cit_lua::{compile_lua, LuaFunction};

#[link(wasm_import_module = "bench_clock")]
extern "C" {
    fn now_ms() -> f64;
}

fn now_us() -> f64 {
    // SAFETY: host Node.js provides `bench_clock.now_ms` returning `performance.now()`.
    unsafe { now_ms() * 1_000.0 }
}

struct LuaWorkload {
    id: &'static str,
    arg: i64,
    code: &'static str,
    tier_a_code: &'static str,
}

const WORKLOADS: &[LuaWorkload] = &[
__LUA_WORKLOADS__
];

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(|a, b| a.total_cmp(b));
    xs[xs.len() / 2]
}

fn measure_i64(call_once: &mut dyn FnMut() -> i64, warmup: usize, quick: bool) -> (i64, f64) {
    for _ in 0..warmup {
        std::hint::black_box(call_once());
    }
    let t_probe = now_us();
    let mut last = call_once();
    let single_us = (now_us() - t_probe).max(0.5);
    let target_batch_us = if quick { 8_000.0 } else { 25_000.0 };
    let batch_iters = ((target_batch_us / single_us).ceil() as usize).clamp(1, 2_000);
    let batches = if quick { 3 } else { 5 };
    let mut samples = Vec::with_capacity(batches);
    for _ in 0..batches {
        let t0 = now_us();
        for _ in 0..batch_iters {
            last = call_once();
        }
        samples.push((now_us() - t0) / (batch_iters as f64));
    }
    (last, median(samples))
}

static OUT_JSON: std::sync::Mutex<Vec<u8>> = std::sync::Mutex::new(Vec::new());

#[no_mangle]
pub extern "C" fn run_lua_wasm_bench(quick: i32) -> i32 {
    let quick = quick != 0;
    let mut items = Vec::new();
    for w in WORKLOADS {
        install_extern_c_wasm_compiler();
        let t_cold = now_us();
        let jit_fn = LuaFunction::compile(w.code).expect("compile wasm jit lua");
        let cold_us = now_us() - t_cold;
        let (jit_val, jit_us) =
            measure_i64(&mut || jit_fn.call::<i64>(w.arg).expect("jit call"), 8, quick);

        let mut tier_a_us_str = String::from("null");
        if !w.tier_a_code.is_empty() {
            let mutator = compile_lua(w.tier_a_code).expect("compile tier-a wasm");
            let init_buf: Vec<u8> =
                (1..=(w.arg as usize)).map(|i| ((i * 17 + 31) % 256) as u8).collect();
            let mut buf = init_buf.clone();
            let mut seed = 1u64;
            let (ta_val, ta_us) = measure_i64(
                &mut || {
                    buf.copy_from_slice(&init_buf);
                    let _ = mutator
                        .mutate_slice_in_place(&mut buf, w.arg as usize, &mut seed, 200_000)
                        .unwrap();
                    buf.iter().fold(0i64, |a, &b| (a + i64::from(b)) % 1_000_000_007)
                },
                8,
                quick,
            );
            assert_eq!(ta_val, jit_val, "Wasm Tier-A parity mismatch on {}", w.id);
            tier_a_us_str = format!("{ta_us:.3}");
        }

        clear_wasm_host_compiler();
        let interp_fn = LuaFunction::compile(w.code).expect("compile wasm interp lua");
        let (interp_val, interp_us) =
            measure_i64(&mut || interp_fn.call::<i64>(w.arg).expect("interp call"), 2, quick);
        assert_eq!(jit_val, interp_val, "Lua Wasm JIT vs Interp mismatch on {}", w.id);

        items.push(format!(
            r#"{{"id":"{}","wasm_jit_us":{:.3},"wasm_interp_us":{:.3},"cold_us":{:.1},"tier_a_us":{},"val":{}}}"#,
            w.id, jit_us, interp_us, cold_us, tier_a_us_str, jit_val
        ));
    }
    install_extern_c_wasm_compiler();
    let json = format!("[{}]", items.join(",")).into_bytes();
    let len = json.len() as i32;
    *OUT_JSON.lock().unwrap_or_else(|p| p.into_inner()) = json;
    len
}

#[no_mangle]
pub extern "C" fn out_json_ptr() -> *const u8 {
    OUT_JSON.lock().unwrap_or_else(|p| p.into_inner()).as_ptr()
}
"""


def _lua_table_rust(include_tier_a: bool) -> str:
    rows = []
    for w in LUA_WORKLOADS:
        if include_tier_a:
            ta = _rust_raw_str(w["tier_a_code"]) if "tier_a_code" in w else '""'
            rows.append(
                f'    LuaWorkload {{ id: "{w["id"]}", arg: {w["arg"]}, '
                f'code: {_rust_raw_str(w["code"])}, tier_a_code: {ta} }},'
            )
        else:
            rows.append(
                f'    LuaWorkload {{ id: "{w["id"]}", arg: {w["arg"]}, '
                f'code: {_rust_raw_str(w["code"])} }},'
            )
    return "\n".join(rows)


def lua_native_bench_rs() -> str:
    return _LUA_NATIVE_TEMPLATE.replace("__LUA_WORKLOADS__", _lua_table_rust(True))


def mlua_bench_rs(flavor: str) -> str:
    jit_check = (
        'let jit_on: bool = lua.load("return jit and jit.status() == true").eval().unwrap_or(false);\n'
        '    assert!(jit_on, "LuaJIT JIT compiler must be active for an honest benchmark!");'
        if flavor == "luajit"
        else ""
    )
    return (
        _MLUA_TEMPLATE.replace("__MLUA_WORKLOADS__", _lua_table_rust(False))
        .replace("__JIT_CHECK__", jit_check)
        .replace("__FLAVOR__", flavor)
    )


def lua_wasm_bench_rs() -> str:
    return _LUA_WASM_TEMPLATE.replace("__LUA_WORKLOADS__", _lua_table_rust(True))
