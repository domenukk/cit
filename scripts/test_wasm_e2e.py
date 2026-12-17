#!/usr/bin/env python3
"""End-to-end live WebAssembly-in-WebAssembly JIT verification in Node.js (V8).

Builds two ephemeral wasm32-unknown-unknown cdylib harnesses in a temporary directory
(leaving the repository tree untouched):
  1. Raw zero-glue `cit` + `cit-lua` `.wasm` loaded directly with `WebAssembly.instantiate`
     and `cit::wasm::JS_HOST_BRIDGE_ESM` (`createCitWasmBridge()`), verifying:
     - `cit`: WasmJitModuleBuilder (scalar + v128 SIMD128 + direct host helper imports),
       WasmJitSlot CFI + revocation + free-list slot reuse, and custom `JitFrontend`/`JitEngine`.
     - `cit-lua`: Tier-A unboxed Wasm JIT, Tier-B full Lua 5.4 Wasm JIT (closures, upvalues,
       tables, metatables, `<close>`, `pcall`, float `for`, varargs, multi-return, `goto`),
       stateful `Lua` VM + `LuaFunction` + Rust callbacks, AND live fallback parity when the
       Wasm host compiler is cleared (`ExecutionMode::Interpreter`).
  2. `cit-js` + `boa_engine` `.wasm` built with `wasm-bindgen --target web` + `JS_HOST_BRIDGE_ESM`,
     verifying:
     - Whole-script Tier-2 Wasm JIT (`i32` loops, `f64` math/`fmod`/`ToInt32`, `CallDirect`,
       recursive `fib`, dense arrays, plain objects).
     - Runtime `i32` overflow bailout and fail-closed deopt to `boa_engine`.
     - Mixed ES2024+ (`Map`, `JSON.stringify`) + per-function Tier-2 Wasm JIT (`per_fn_tier2_calls > 0`).
     - Live `v128` SIMD128 `Float64Array` SAXPY & `Int32Array` vector loops with odd remainders.
     - Live Wasm JIT speedup vs pure `boa_engine`-in-Wasm interpreter.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parent.parent
BRIDGE_RS = REPO_ROOT / "crates" / "cit" / "src" / "wasm" / "bridge.rs"


def extract_bridge_esm() -> str:
    src = BRIDGE_RS.read_text(encoding="utf-8")
    m = re.search(r'pub const JS_HOST_BRIDGE_ESM: &str = r#"(.*?)"#;', src, re.S)
    if not m:
        raise RuntimeError(f"Could not extract JS_HOST_BRIDGE_ESM from {BRIDGE_RS}")
    return m.group(1)


def run_cmd(cmd: list[str], cwd: Path, env: dict[str, str] | None = None) -> None:
    print(f"+ {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=cwd, env=env, check=False)
    if proc.returncode != 0:
        raise SystemExit(f"Command failed (exit {proc.returncode}): {' '.join(cmd)}")


LUA_HARNESS_RS = r"""
use cit::frontend::{JitEngine, JitFrontend};
use cit::sandbox::FunctionKind;
use cit::wasm::wasm_encoder::{Function, Instruction, ValType};
use cit::wasm::{
    clear_wasm_host_compiler, install_extern_c_wasm_compiler, is_wasm_jit_available,
    BuiltWasmJitModule, WasmJitModuleBuilder, WasmJitSlot,
};
use cit::{active_execution_mode, AllocError, ExecutionMode};
use cit_lua::{compile_lua, JitMutationOutcome, Lua, LuaConfig, LuaFunction, LuaIoPolicy, LuaTable};

extern "C" fn host_mul_add(a: i32, b: i32, c: i32) -> i32 {
    a.wrapping_mul(b).wrapping_add(c)
}

struct MiniDslFrontend;

impl JitFrontend for MiniDslFrontend {
    type Key = i32;
    type Source = i32;
    type Meta = ();
    type Error = AllocError;

    fn cache_key(&self, scale: &i32) -> (i32, u64) {
        (*scale, *scale as u64)
    }

    fn compile_wasm(&self, scale: &i32) -> Result<(BuiltWasmJitModule, ()), AllocError> {
        let mut b = WasmJitModuleBuilder::new(1);
        let mut f = Function::new([]);
        f.instruction(&Instruction::LocalGet(0));
        f.instruction(&Instruction::I32Const(*scale));
        f.instruction(&Instruction::I32Mul);
        f.instruction(&Instruction::I32Const(7));
        f.instruction(&Instruction::I32Add);
        f.instruction(&Instruction::End);
        b.add_function(
            Some("eval"),
            FunctionKind::JitEntry,
            &[ValType::I32],
            &[ValType::I32],
            &f,
        );
        Ok((b.finish(), ()))
    }
}

fn test_cit_core_and_simd() {
    assert!(is_wasm_jit_available());
    assert_eq!(active_execution_mode(), ExecutionMode::WasmJit);

    // 1. Scalar + direct Wasm-to-Wasm host helper call (`host_mul_add`).
    let mut b = WasmJitModuleBuilder::new(1);
    let h_idx = b.import_helper(
        "mul_add",
        &[ValType::I32, ValType::I32, ValType::I32],
        &[ValType::I32],
        host_mul_add as *const () as usize as u32,
    );
    let mut f = Function::new([]);
    f.instruction(&Instruction::LocalGet(0));
    f.instruction(&Instruction::LocalGet(1));
    f.instruction(&Instruction::I32Const(100));
    f.instruction(&Instruction::Call(h_idx));
    f.instruction(&Instruction::End);
    b.add_function(Some("calc"), FunctionKind::JitEntry, &[ValType::I32, ValType::I32], &[ValType::I32], &f);

    // 2. Wasm SIMD128 `f64x2.add` directly over shared linear memory!
    let mut simd_f = Function::new([]);
    simd_f.instruction(&Instruction::LocalGet(0));
    simd_f.instruction(&Instruction::LocalGet(1));
    simd_f.instruction(&Instruction::V128Load(cit::wasm::mem_arg(0, 3)));
    simd_f.instruction(&Instruction::LocalGet(2));
    simd_f.instruction(&Instruction::V128Load(cit::wasm::mem_arg(0, 3)));
    simd_f.instruction(&Instruction::F64x2Add);
    simd_f.instruction(&Instruction::V128Store(cit::wasm::mem_arg(0, 3)));
    simd_f.instruction(&Instruction::End);
    b.add_function(
        Some("vadd"),
        FunctionKind::User0,
        &[ValType::I32, ValType::I32, ValType::I32],
        &[],
        &simd_f,
    );

    let built = b.finish();
    let slots = WasmJitSlot::publish_module(&built).expect("publish cit module");
    assert_eq!(slots.len(), 2);

    // Forward-edge CFI kind enforcement.
    assert!(slots[0].resolve_verified_typed(FunctionKind::JitEntry).is_some());
    assert!(slots[0].resolve_verified_typed(FunctionKind::User0).is_none());
    assert!(slots[1].resolve_verified_typed(FunctionKind::User0).is_some());

    let calc_addr = slots[0].as_fn_addr();
    // SAFETY: `calc_addr` is a verified `JitEntry` Wasm slot with `(i32, i32) -> i32`.
    let calc_fn: extern "C" fn(i32, i32) -> i32 = unsafe { core::mem::transmute(calc_addr) };
    assert_eq!(calc_fn(6, 7), 142);

    let a = [1.5f64, 2.25f64];
    let c = [10.0f64, 20.75f64];
    let mut out = [0.0f64; 2];
    let vadd_addr = slots[1].as_fn_addr();
    // SAFETY: `vadd_addr` is a verified `User0` Wasm slot writing 2 `f64`s into `out`.
    let vadd_fn: extern "C" fn(*mut f64, *const f64, *const f64) =
        unsafe { core::mem::transmute(vadd_addr) };
    vadd_fn(out.as_mut_ptr(), a.as_ptr(), c.as_ptr());
    assert_eq!(out, [11.5, 23.0]);

    let recycled_slot = slots[0].table_index();
    WasmJitSlot::drop_batch(slots);

    // 3. Pluggable `JitEngine<MiniDslFrontend>` (tests slot reuse + caching + execution).
    let engine = JitEngine::new(MiniDslFrontend, 16, 1024 * 1024, Some(1024 * 1024));
    let unit = engine.get_or_compile(&11).expect("compile custom frontend");
    assert_eq!(unit.mode(), ExecutionMode::WasmJit);
    let addr = unit.verified_entry_addr(0, FunctionKind::JitEntry).expect("verified entry");
    let eval_fn: extern "C" fn(i32) -> i32 = unsafe { core::mem::transmute(addr) };
    assert_eq!(eval_fn(5), 62);
    assert!(recycled_slot > 0);
}

fn test_cit_lua_wasm_jit_and_fallback() {
    // 1. Tier-A unboxed Wasm JIT (zero-copy byte loop + crc32).
    let tier_a = compile_lua(r#"
        return function(buf, max_size)
            for i = 1, #buf do
                buf[i] = (buf[i] ~ 0x5A) & 0xFF
            end
            return buf
        end
    "#).expect("compile Tier-A wasm");
    assert_eq!(tier_a.execution_mode(), ExecutionMode::WasmJit);
    let mut slice = *b"HELLO!";
    let mut seed = 7u64;
    let outcome = tier_a.mutate_slice_in_place(&mut slice, 64, &mut seed, 10_000).expect("run Tier-A");
    assert_eq!(outcome, JitMutationOutcome::Mutated);
    for (got, orig) in slice.iter().zip(b"HELLO!".iter()) {
        assert_eq!(*got, orig ^ 0x5A);
    }

    // 1b. Tier-A `math.maxinteger` single-iteration + negative step + `step == 0` guard.
    let tier_a_edge = compile_lua(r#"
        return function(buf, max_size)
            if #buf < 4 then return buf end
            local hits = 0
            for i = math.maxinteger, math.maxinteger, 1 do
                hits = hits + 1
            end
            for j = 4, 1, -2 do
                buf[j] = (buf[j] + hits) & 0xFF
            end
            return buf
        end
    "#).expect("compile Tier-A edge wasm");
    assert_eq!(tier_a_edge.execution_mode(), ExecutionMode::WasmJit);
    let mut edge_buf = [10u8, 20, 30, 40];
    let mut edge_seed = 1u64;
    assert_eq!(
        tier_a_edge.mutate_slice_in_place(&mut edge_buf, 16, &mut edge_seed, 10_000).expect("run edge"),
        JitMutationOutcome::Mutated
    );
    assert_eq!(edge_buf, [10, 21, 30, 41]);

    // 2. Tier-B full Lua 5.4 Wasm JIT (closures, metatables, <close>, pcall, float for,
    // `for`-with-`goto`, unary `-`/`~`, shifts `<<`/`>>`, 5-arg call).
    let tier_b_src = r#"
        local function sum5(a, b, c, d, e)
            return a + b * 2 + c * 3 + d * 4 + e * 5
        end
        local function make_acc(base)
            local x = base
            return function(d)
                x = x + d
                return x
            end
        end
        return function(buf, max_size)
            local closed = 0
            local mt = {
                __add = function(a, b) return { v = a.v + b.v } end,
                __index = { bias = 7 },
            }
            local a = setmetatable({ v = 10 }, mt)
            local b = setmetatable({ v = 25 }, mt)
            local function run_scoped()
                local g <close> = setmetatable({}, { __close = function() closed = closed + 1 end })
                return (a + b).v + a.bias
            end
            local ok, _ = pcall(function() error("boom") end)
            local acc = make_acc(100)
            local gsum = 0
            for i = 1, 20 do
                if i % 2 == 0 then goto skip end
                if i > 11 then goto done end
                gsum = gsum + i
                ::skip::
            end
            ::done::
            local fs = 0.0
            for x = 0.5, 2.5, 0.5 do fs = fs + x end
            local sh = ((-5) + ((~0) & 0xFF) + (3 << 2) + (16 >> 2) + (16 << -2) + (1 << 64))
            return tostring(run_scoped()) .. "|" .. tostring(closed) .. "|" .. tostring(ok)
                .. "|" .. tostring(acc(5)) .. "|" .. tostring(acc(9))
                .. "|" .. tostring(gsum) .. "|" .. tostring(fs) .. "|" .. tostring(sum5(1, 2, 3, 4, 5))
                .. "|" .. tostring(sh)
        end
    "#;
    let expected = b"42|1|false|105|114|36|7.5|55|270";
    let tier_b = compile_lua(tier_b_src).expect("compile Tier-B wasm");
    assert_eq!(tier_b.execution_mode(), ExecutionMode::WasmJit);
    let mut out_wasm = b"seed".to_vec();
    let mut seed_w = 99u64;
    assert_eq!(
        tier_b.mutate_vec_in_place(&mut out_wasm, 1024, &mut seed_w, 100_000, &[]).expect("run Tier-B wasm"),
        JitMutationOutcome::Mutated
    );
    assert_eq!(out_wasm.as_slice(), expected);

    // 3. Stateful `Lua` VM + `register_fn` + `LuaTable` + `print` capture + `LuaFunction` on Wasm JIT.
    let mut lua = Lua::new();
    lua.set("tax_rate", 0.2_f64).expect("set tax_rate");
    lua.register_fn("round_cents", |v: f64| (v * 100.0).round() / 100.0).expect("register_fn");
    lua.exec(r#"
        local calls = 0
        function total_price(net)
            calls = calls + 1
            local gross = round_cents(net * (1.0 + tax_rate))
            print("quote", calls, gross)
            return gross, calls
        end
    "#).expect("exec lua");
    let (gross, n): (f64, i64) = lua.call("total_price", 49.99_f64).expect("call total_price");
    assert_eq!((gross, n), (59.99, 1));
    assert_eq!(lua.take_output(), "quote\t1\t59.99\n");

    let mut cfg = LuaTable::new();
    cfg.set("hosts", vec!["alpha", "beta"]).expect("set hosts");
    lua.set("cfg", &cfg).expect("set cfg");
    assert_eq!(lua.eval::<String>("cfg.hosts[2]").expect("eval cfg"), "beta");

    let divmod = LuaFunction::compile("return function(a, b) return a // b, a % b end").expect("compile fn");
    assert_eq!(divmod.call::<(i64, i64)>((47, 5)).expect("call divmod"), (9, 2));

    // 3a. Hoisted dense table loops in live Wasm JIT (`f64` dot, scaled float literal, mid-bailout,
    // bounded-mod `i64` table update, and NaN negation tag-collision safety).
    let mut lua_dense = Lua::with_config(LuaConfig::default().with_jit_threshold(0));
    let dense_out: String = lua_dense
        .eval(r#"
            local function run_dense(n)
                local a, b, t, z = {}, {}, {}, {}
                for i = 1, n do
                    a[i] = i * 0.25
                    b[i] = (n - i) * 0.5
                    t[i] = (i * 17 + 31) % 256
                    z[i] = 0.0
                end
                local dot, scaled, chk = 0.0, 0.0, 0
                for i = 1, n do
                    dot = dot + a[i] * b[i]
                    scaled = scaled + a[i] * 0.5
                end
                for i = 1, n do
                    local v = (t[i] + 90) % 256
                    t[i] = v
                    chk = (chk + v) % 1000000007
                end
                b[7] = 2 -- mid-loop integer tag triggers exact Wasm mid-bailout & fuel refund
                local dot_bail = 0.0
                for i = 1, n do dot_bail = dot_bail + a[i] * b[i] end
                local nans = {}
                for i = 1, 8 do nans[i] = z[i] / z[i] end
                local neg_nan = -nans[1]
                assert(type(neg_nan) == "number" and neg_nan ~= neg_nan)
                return tostring(math.floor(dot)) .. "|" .. tostring(scaled)
                    .. "|" .. tostring(chk) .. "|" .. tostring(math.floor(dot_bail))
                    .. "|" .. tostring(#a) .. "|" .. tostring(#t)
            end
            return run_dense(32)
        "#)
        .expect("wasm hoisted dense table loops eval");
    assert_eq!(dense_out, "682|66.0|3888|663|32|32");

    // 3b. Opt-in Memory VFS `io.*`, `string.dump`/`load`, and `debug.sethook` line hook in Wasm JIT!
    let mut lua_io = Lua::with_config(LuaConfig::default().with_io_policy(LuaIoPolicy::Memory));
    let io_res: String = lua_io
        .eval(r#"
            local f = assert(io.open("wasm_note.txt", "w"))
            f:write("alpha\nbeta\n")
            f:close()
            local r = assert(io.open("wasm_note.txt", "r"))
            local l1, l2 = r:read("l", "l")
            r:close()
            local dumped = string.dump(function(x) return x * 3 + 1 end)
            local restored = assert(load(dumped))
            local lines_hit = 0
            local function work(n)
                local s = 0
                for i = 1, n do
                    s = s + i
                end
                return s
            end
            -- Warm into Wasm JIT before installing line hook!
            for _ = 1, 4 do work(3) end
            debug.sethook(function(ev)
                if ev == "line" then lines_hit = lines_hit + 1 end
            end, "l")
            local wsum = work(4)
            debug.sethook()
            local function sum_pairs_with_goto(tbl)
                local acc = 0
                for k, v in pairs(tbl) do
                    if k == "skip" then goto next_pair end
                    acc = acc + v
                    ::next_pair::
                end
                return acc
            end
            for _ = 1, 4 do sum_pairs_with_goto({ a = 1, skip = 99 }) end
            local psum = sum_pairs_with_goto({ a = 10, skip = 99, b = 32 })
            return l1 .. "|" .. l2 .. "|" .. tostring(restored(13)) .. "|" .. tostring(wsum) .. "|" .. tostring(lines_hit > 0) .. "|" .. tostring(psum)
        "#)
        .expect("wasm io/dump/hook eval");
    assert_eq!(io_res, "alpha|beta|40|10|true|42");

    // 4. Live fallback parity: clear host compiler -> Tier-B + `Lua` VM run via IR interpreter!
    clear_wasm_host_compiler();
    assert!(!is_wasm_jit_available());
    assert_eq!(active_execution_mode(), ExecutionMode::Interpreter);
    let tier_b_interp = cit_lua::compile_lua_uncached(tier_b_src).expect("compile Tier-B interp");
    assert_eq!(tier_b_interp.execution_mode(), ExecutionMode::Interpreter);
    let mut out_interp = b"seed".to_vec();
    let mut seed_i = 99u64;
    assert_eq!(
        tier_b_interp.mutate_vec_in_place(&mut out_interp, 1024, &mut seed_i, 100_000, &[]).expect("run interp"),
        JitMutationOutcome::Mutated
    );
    assert_eq!(out_interp.as_slice(), expected);

    let mut lua_fb = Lua::new();
    lua_fb.exec("function fact(n) if n <= 1 then return 1 end return n * fact(n - 1) end").expect("exec fb");
    assert_eq!(lua_fb.call::<i64>("fact", 8).expect("call fact fb"), 40320);

    // Re-install host compiler for clean exit.
    install_extern_c_wasm_compiler();
}

static LUA_BENCH_JIT: std::sync::OnceLock<LuaFunction> = std::sync::OnceLock::new();
static LUA_BENCH_INTERP: std::sync::OnceLock<LuaFunction> = std::sync::OnceLock::new();

#[no_mangle]
pub extern "C" fn prepare_lua_bench() {
    let src = r#"
        return function(n)
            local s = 0
            for i = 1, n do
                s = (s + (i ~ 0x5A)) & 0x7FFFFFFF
            end
            return s
        end
    "#;
    install_extern_c_wasm_compiler();
    let _ = LUA_BENCH_JIT.set(LuaFunction::compile(src).expect("compile lua bench jit"));
    clear_wasm_host_compiler();
    let _ = LUA_BENCH_INTERP.set(LuaFunction::compile(src).expect("compile lua bench interp"));
    install_extern_c_wasm_compiler();
}

#[no_mangle]
pub extern "C" fn run_lua_bench(use_jit: i32, iters: i64, reps: i32) -> i64 {
    let f = if use_jit != 0 {
        LUA_BENCH_JIT.get().expect("prepared jit")
    } else {
        LUA_BENCH_INTERP.get().expect("prepared interp")
    };
    let mut last = 0i64;
    for _ in 0..reps {
        last = f.call::<i64>(iters).expect("lua bench call");
    }
    last
}

#[no_mangle]
pub extern "C" fn run_cit_and_lua_e2e() -> i32 {
    install_extern_c_wasm_compiler();
    test_cit_core_and_simd();
    test_cit_lua_wasm_jit_and_fallback();
    42
}
"""


JS_HARNESS_RS = r"""
use wasm_bindgen::prelude::*;
use cit::wasm::{clear_wasm_host_compiler, install_extern_c_wasm_compiler, is_wasm_jit_available};
use cit::{active_execution_mode, ExecutionMode};
use cit_js::differential::run_jit_with;
use cit_js::jit::hotness::JitTier;
use cit_js::jit::tiering::TieringRuntime;
use cit_js::value::{NormValue, RunResult};
use cit_js::{BoaJitConfig, BoaJitEngine};

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = console)]
    fn error(s: &str);
}

#[wasm_bindgen]
pub fn run_cit_js_e2e() -> String {
    std::panic::set_hook(Box::new(|info| {
        error(&format!("WASM PANIC: {info}"));
    }));
    install_extern_c_wasm_compiler();
    assert!(is_wasm_jit_available(), "wasm host compiler not available");
    assert_eq!(active_execution_mode(), ExecutionMode::WasmJit);

    // 1. Whole-script Wasm JIT via TieringRuntime: counted loop.
    let rt = TieringRuntime::new(1, 1);
    let (res1, deopted1, tier1) =
        run_jit_with(&rt, "let s = 0; for (let i = 0; i < 1000; i++) { s = s + i; } s");
    assert!(!deopted1, "counted loop should not deopt");
    assert_eq!(tier1, JitTier::Tier2Optimized);
    assert!(res1.equiv(&RunResult::Value(NormValue::Number(499_500.0))), "got {res1:?}");

    // 2. Whole-script Wasm JIT: f64 math, fmod, ToInt32, recursive fib(10), arrays, objects.
    let (res2, deopted2, tier2) = run_jit_with(
        &rt,
        r#"
            function fib(n) {
                if (n <= 1) return n;
                return fib(n - 1) + fib(n - 2);
            }
            let arr = [10, 20, 30, 40];
            let pt = { x: 3, y: 4 };
            let sum = 0;
            for (let i = 0; i < arr.length; i++) {
                arr[i] = arr[i] + pt.x;
                sum = sum + arr[i];
            }
            sum + pt.y + fib(10) + ((12.5 % 3.0) * 2.0)
        "#,
    );
    assert!(!deopted2, "complex whole-script should not deopt");
    assert_eq!(tier2, JitTier::Tier2Optimized);
    assert!(res2.equiv(&RunResult::Value(NormValue::Number(172.0))), "got {res2:?}");

    // 2b. Structured CFG: nested loops + continue/break + Fibonacci swap-phi + polymorphic PIC.
    let (res_cfg, deopted_cfg, tier_cfg) = run_jit_with(
        &rt,
        r#"
            function read_x(o) { return o.x; }
            let p1 = { x: 10, y: 20 };
            let p2 = { y: 30, x: 40, z: 50 };
            let a = 0;
            let b = 1;
            let total = 0;
            for (let i = 0; i < 10; i++) {
                let next = (a + b) | 0;
                a = b;
                b = next;
                for (let j = 0; j < 4; j++) {
                    if (j === 2) continue;
                    total = (total + a + j) | 0;
                }
            }
            total + a + read_x(p1) + read_x(p2)
        "#,
    );
    assert!(!deopted_cfg, "structured CFG + PIC should not deopt");
    assert_eq!(tier_cfg, JitTier::Tier2Optimized);
    let interp_cfg = cit_js::differential::run_interpreter(
        r#"
            function read_x(o) { return o.x; }
            let p1 = { x: 10, y: 20 };
            let p2 = { y: 30, x: 40, z: 50 };
            let a = 0;
            let b = 1;
            let total = 0;
            for (let i = 0; i < 10; i++) {
                let next = (a + b) | 0;
                a = b;
                b = next;
                for (let j = 0; j < 4; j++) {
                    if (j === 2) continue;
                    total = (total + a + j) | 0;
                }
            }
            total + a + read_x(p1) + read_x(p2)
        "#,
    );
    assert!(res_cfg.equiv(&interp_cfg), "structured CFG mismatch: {res_cfg:?} vs {interp_cfg:?}");

    // 3. Overflow bailout & fail-closed deopt to boa_engine (`2147483647 + 1 === 2147483648`).
    let (res_ovf, deopted_ovf, tier_ovf) =
        run_jit_with(&rt, "let x = 2147483647; let y = x + 1; y");
    assert!(deopted_ovf, "i32 overflow must deopt cleanly to boa_engine");
    assert_eq!(tier_ovf, JitTier::Tier0Interpreter);
    assert!(
        res_ovf.equiv(&RunResult::Value(NormValue::Number(2_147_483_648.0))),
        "got {res_ovf:?}"
    );

    // 4. BoaJitEngine pure whole-script fast path (no global bindings).
    let mut engine = BoaJitEngine::with_config(BoaJitConfig {
        tier1_threshold: 1,
        tier2_threshold: 1,
        enable_per_function_jit: true,
    });
    let v_pure = engine.eval("((10 * 20) + (30 * 4)) | 0").expect("pure whole-script");
    assert_eq!(v_pure.as_number(), Some(320.0));
    assert!(
        engine.stats().whole_script_native_runs >= 1,
        "expected whole_script_native_runs >= 1, got {:?}",
        engine.stats()
    );

    // 5. Mixed ES2024+ (`Map` + `JSON.stringify`) + per-function Tier-2 Wasm JIT!
    let mut mixed = BoaJitEngine::with_config(BoaJitConfig {
        tier1_threshold: 1,
        tier2_threshold: 2,
        enable_per_function_jit: true,
    });
    let v_mix = mixed
        .eval(r#"
            function poly(x) {
                let s = 0;
                for (let i = 0; i < 20; i++) s = (s + x * i) | 0;
                return s;
            }
            const m = new Map();
            let total = 0;
            for (let k = 1; k <= 6; k++) {
                const r = poly(k);
                m.set("k" + k, r);
                total += r;
            }
            JSON.stringify({ total, k6: m.get("k6") })
        "#)
        .expect("mixed ES2024 + per-fn Wasm JIT");
    assert_eq!(
        v_mix.as_string().map(|s| s.to_std_string_escaped()).as_deref(),
        Some(r#"{"total":3990,"k6":1140}"#)
    );
    assert!(
        mixed.stats().per_fn_tier2_calls >= 4,
        "expected per-fn Tier-2 Wasm JIT calls, got {:?}",
        mixed.stats()
    );

    // 6. Live WebAssembly SIMD128 (`v128`: `f64x2` SAXPY + `i32x4` add with odd remainder tail)!
    let mut simd_eng = BoaJitEngine::with_config(BoaJitConfig {
        tier1_threshold: 1,
        tier2_threshold: 1,
        enable_per_function_jit: true,
    });
    let v_simd = simd_eng
        .eval(r#"
            function saxpy(dst, a, b, scale, n) {
                for (let i = 0; i < n; i++) {
                    dst[i] = a[i] * scale + b[i];
                }
                return dst[n - 1];
            }
            function add_i32(dst, a, b, n) {
                for (let i = 0; i < n; i++) {
                    dst[i] = (a[i] + b[i]) | 0;
                }
                return dst[n - 1];
            }
            function dot_i32(a, b, n) {
                let sum = 0;
                for (let i = 0; i < n; i++) {
                    sum = (sum + ((a[i] * b[i]) | 0)) | 0;
                }
                return sum;
            }
            const n = 19; // odd length exercises both v128 vector loop AND scalar tail
            const fa = new Float64Array(n);
            const fb = new Float64Array(n);
            const fd = new Float64Array(n);
            const ia = new Int32Array(n);
            const ib = new Int32Array(n);
            const id = new Int32Array(n);
            for (let i = 0; i < n; i++) {
                fa[i] = i + 0.5;
                fb[i] = i * 2.0;
                ia[i] = i * 3;
                ib[i] = 100 - i;
            }
            let last_f = 0;
            let last_i = 0;
            let dot_v = 0;
            let dot_empty = 0;
            let dot_neg = 0;
            for (let rep = 0; rep < 3; rep++) {
                last_f = saxpy(fd, fa, fb, 2.5, n);
                last_i = add_i32(id, ia, ib, n);
                dot_v = dot_i32(ia, ib, n);
                dot_empty = dot_i32(ia, ib, 0);
                dot_neg = dot_i32(ia, ib, -2147483648);
            }
            let check = 0;
            let exp_dot = 0;
            for (let i = 0; i < n; i++) {
                const ef = (i + 0.5) * 2.5 + i * 2.0;
                if (fd[i] !== ef) throw new Error("f64x2 mismatch at " + i);
                if (id[i] !== ((i * 3 + (100 - i)) | 0)) throw new Error("i32x4 mismatch at " + i);
                check += id[i];
                exp_dot = (exp_dot + ((ia[i] * ib[i]) | 0)) | 0;
            }
            if (dot_v !== exp_dot || dot_empty !== 0 || dot_neg !== 0) {
                throw new Error(`dot_i32 mismatch: got ${dot_v}/${dot_empty}/${dot_neg}, expected ${exp_dot}/0/0`);
            }
            `${last_f}|${last_i}|${check}|${dot_v}`
        "#)
        .expect("v128 SIMD128 TypedArray loops");
    assert_eq!(
        v_simd.as_string().map(|s| s.to_std_string_escaped()).as_deref(),
        Some("82.25|136|2242|44973")
    );
    assert!(
        simd_eng.stats().per_fn_tier2_calls >= 4,
        "expected simd_eng.per_fn_tier2_calls >= 4, got {:?}",
        simd_eng.stats()
    );

    // 6b. All 9 ES2024 TypedArrays (incl. Uint8Clamped ties-to-even) + ES6 Math.* in Wasm JIT!
    let mut ta_math_eng = BoaJitEngine::with_config(BoaJitConfig {
        tier1_threshold: 1,
        tier2_threshold: 1,
        enable_per_function_jit: true,
    });
    let v_ta_math = ta_math_eng
        .eval(r#"
            function clamp_copy(dst, src, n) {
                for (let i = 0; i < n; i++) {
                    dst[i] = src[i];
                }
                return dst[0] + dst[1] + dst[2] + dst[3];
            }
            function sum_u32_f32(u, f, n) {
                let s = 0.0;
                for (let i = 0; i < n; i++) {
                    s += u[i] + f[i];
                }
                return s;
            }
            function wave_kernel(x, y) {
                return Math.sin(x) + Math.cos(y) + Math.atan2(y, x) + Math.pow(2.0, 3.0) + Math.cbrt(27.0);
            }
            const src = new Float64Array([-5.0, 0.5, 2.5, 300.0]);
            const u8c = new Uint8ClampedArray(4);
            const u32 = new Uint32Array([4000000000, 1]);
            const f32 = new Float32Array([0.5, 1.25]);
            let csum = 0;
            let s32 = 0.0;
            let wv = 0.0;
            for (let rep = 0; rep < 4; rep++) {
                csum = clamp_copy(u8c, src, 4);
                s32 = sum_u32_f32(u32, f32, 2);
                wv = wave_kernel(0.5, 0.25);
            }
            const exp_w = Math.sin(0.5) + Math.cos(0.25) + Math.atan2(0.25, 0.5) + 8.0 + 3.0;
            if (Math.abs(wv - exp_w) > 1e-12) throw new Error(`wave mismatch: ${wv} vs ${exp_w}`);
            `${u8c[0]},${u8c[1]},${u8c[2]},${u8c[3]}|${csum}|${s32}`
        "#)
        .expect("wasm 9 TypedArrays + Math.*");
    assert_eq!(
        v_ta_math.as_string().map(|s| s.to_std_string_escaped()).as_deref(),
        Some("0,0,2,255|257|4000000002.75")
    );
    assert!(
        ta_math_eng.stats().per_fn_tier2_calls >= 9,
        "expected ta_math_eng.per_fn_tier2_calls >= 9, got {:?}",
        ta_math_eng.stats()
    );

    // 7. Verify graceful Boa Tier-0 fallback when Wasm host compiler is cleared!
    clear_wasm_host_compiler();
    assert!(!is_wasm_jit_available());
    let fb_rt = TieringRuntime::new(1, 1);
    let (res_fb, deopted_fb, tier_fb) =
        run_jit_with(&fb_rt, "let s = 0; for (let i = 0; i < 100; i++) s += i; s");
    assert!(res_fb.equiv(&RunResult::Value(NormValue::Number(4950.0))), "got {res_fb:?}");
    assert!(deopted_fb);
    assert_eq!(tier_fb, JitTier::Tier0Interpreter);
    install_extern_c_wasm_compiler();

    format!(
        "cit-js ok (rt_compiles={}, whole_runs={}, mixed_t2={}, simd_t2={})",
        rt.compile_count(),
        engine.stats().whole_script_native_runs,
        mixed.stats().per_fn_tier2_calls,
        simd_eng.stats().per_fn_tier2_calls
    )
}

static JS_BENCH_RT: std::sync::OnceLock<(TieringRuntime, String)> = std::sync::OnceLock::new();

#[wasm_bindgen]
pub fn prepare_js_bench(iters: i32) -> f64 {
    install_extern_c_wasm_compiler();
    let src = format!(
        "let s = 0; for (let i = 0; i < {iters}; i++) {{ s = (s + (i ^ 0x5A)) | 0; }} s"
    );
    let rt = TieringRuntime::new(1, 1);
    let (res, deopted, tier) = run_jit_with(&rt, &src);
    assert!(!deopted && tier == JitTier::Tier2Optimized);
    let _ = JS_BENCH_RT.set((rt, src));
    match res {
        RunResult::Value(NormValue::Number(n)) => n,
        _ => f64::NAN,
    }
}

#[wasm_bindgen]
pub fn bench_js_loop(use_jit: bool, iters: i32, reps: i32) -> f64 {
    if !use_jit {
        let src = format!(
            "let s = 0; for (let i = 0; i < {iters}; i++) {{ s = (s + (i ^ 0x5A)) | 0; }} s"
        );
        let mut last = 0.0;
        for _ in 0..reps {
            if let RunResult::Value(NormValue::Number(n)) =
                cit_js::differential::run_interpreter(&src)
            {
                last = n;
            }
        }
        return last;
    }
    let (rt, src) = JS_BENCH_RT.get().expect("prepare_js_bench must be called first");
    let mut last = 0.0;
    for _ in 0..reps {
        let (res, deopted, tier) = run_jit_with(rt, src);
        assert!(!deopted && tier == JitTier::Tier2Optimized);
        if let RunResult::Value(NormValue::Number(n)) = res {
            last = n;
        }
    }
    last
}
"""


def test_raw_cit_and_lua(tmp: Path, bridge_esm: str, offline: bool) -> None:
    crate_dir = tmp / "raw_lua_e2e"
    (crate_dir / "src").mkdir(parents=True)
    cit_path = (REPO_ROOT / "crates" / "cit").as_posix()
    cit_lua_path = (REPO_ROOT / "crates" / "cit-lua").as_posix()
    (crate_dir / "Cargo.toml").write_text(
        f"""[package]
name = "raw_lua_e2e"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["cdylib"]

[dependencies]
cit = {{ path = "{cit_path}" }}
cit-lua = {{ path = "{cit_lua_path}" }}

[profile.release]
opt-level = 2
""",
        encoding="utf-8",
    )
    (crate_dir / "src" / "lib.rs").write_text(LUA_HARNESS_RS, encoding="utf-8")
    (crate_dir / "bridge.mjs").write_text(bridge_esm, encoding="utf-8")

    env = os.environ.copy()
    env["CARGO_BUILD_JOBS"] = "2"
    env["CARGO_TARGET_DIR"] = str(REPO_ROOT / "target")
    env["RUSTFLAGS"] = "-C link-arg=--export-table -C link-arg=--growable-table"
    run_cmd(
        ["cargo", "build"]
        + (["--offline"] if offline else [])
        + ["-j", "2", "--target", "wasm32-unknown-unknown", "--release"],
        cwd=crate_dir,
        env=env,
    )

    wasm_path = REPO_ROOT / "target" / "wasm32-unknown-unknown" / "release" / "raw_lua_e2e.wasm"
    runner = crate_dir / "run_raw.mjs"
    runner.write_text(
        f"""import fs from "node:fs";
import {{ createCitWasmBridge }} from "./bridge.mjs";

const bytes = fs.readFileSync({str(wasm_path)!r});
const bridge = createCitWasmBridge();
const {{ instance }} = await WebAssembly.instantiate(bytes, {{
  cit_host: bridge.imports,
}});
bridge.bindInstance(instance);
const rc = instance.exports.run_cit_and_lua_e2e();
if (rc !== 42) throw new Error(`Expected 42, got ${{rc}}`);
const st = bridge.stats();
console.log("PASS [raw cit + cit-lua Wasm-in-Wasm]:", JSON.stringify(st));
if (st.compiledModules < 4) {{
  throw new Error(`Expected >= 4 dynamically compiled Wasm JIT modules, got ${{st.compiledModules}}`);
}}
instance.exports.prepare_lua_bench();
const luaIters = 50_000n;
const luaReps = 10;
const lt0 = performance.now();
const lInterp = instance.exports.run_lua_bench(0, luaIters, luaReps);
const luaInterpMs = performance.now() - lt0;
const lt1 = performance.now();
const lJit = instance.exports.run_lua_bench(1, luaIters, luaReps);
const luaJitMs = performance.now() - lt1;
if (lInterp !== lJit) {{
  throw new Error(`Lua Wasm bench mismatch: interp=${{lInterp}} vs jit=${{lJit}}`);
}}
const luaSpeedup = luaInterpMs / Math.max(luaJitMs, 0.001);
console.log(
  `BENCH [cit-lua Wasm JIT vs IR Interp, ${{luaIters}} iters x ${{luaReps}}]: interp=${{luaInterpMs.toFixed(2)}}ms, wasm_jit=${{luaJitMs.toFixed(2)}}ms, speedup=${{luaSpeedup.toFixed(1)}}x (val=${{lJit}})`
);
""",
        encoding="utf-8",
    )
    run_cmd(["node", str(runner)], cwd=crate_dir)


def resolve_tool(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    cargo_bin = Path.home() / ".cargo" / "bin" / name
    if cargo_bin.is_file():
        return str(cargo_bin)
    raise SystemExit(f"Required tool '{name}' not found on PATH or in {cargo_bin.parent}")


def test_cit_js_wasm(tmp: Path, bridge_esm: str, offline: bool) -> None:
    wasm_bindgen = resolve_tool("wasm-bindgen")

    crate_dir = tmp / "cit_js_e2e"
    (crate_dir / "src").mkdir(parents=True)
    cit_path = (REPO_ROOT / "crates" / "cit").as_posix()
    cit_js_path = (REPO_ROOT / "crates" / "cit-js").as_posix()
    (crate_dir / "Cargo.toml").write_text(
        f"""[package]
name = "cit_js_e2e"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["cdylib"]

[dependencies]
cit = {{ path = "{cit_path}" }}
cit-js = {{ path = "{cit_js_path}", default-features = false }}
wasm-bindgen = "0.2.130"

[profile.release]
opt-level = 2
""",
        encoding="utf-8",
    )
    (crate_dir / "src" / "lib.rs").write_text(JS_HARNESS_RS, encoding="utf-8")

    env = os.environ.copy()
    env["CARGO_BUILD_JOBS"] = "2"
    env["CARGO_TARGET_DIR"] = str(REPO_ROOT / "target")
    env["RUSTFLAGS"] = "-C link-arg=--export-table -C link-arg=--growable-table"
    run_cmd(
        ["cargo", "build"]
        + (["--offline"] if offline else [])
        + ["-j", "2", "--target", "wasm32-unknown-unknown", "--release"],
        cwd=crate_dir,
        env=env,
    )

    wasm_path = REPO_ROOT / "target" / "wasm32-unknown-unknown" / "release" / "cit_js_e2e.wasm"
    pkg_dir = crate_dir / "pkg"
    run_cmd(
        [
            wasm_bindgen,
            str(wasm_path),
            "--target",
            "web",
            "--keep-lld-exports",
            "--out-dir",
            str(pkg_dir),
        ],
        cwd=crate_dir,
    )

    # Provide `cit_host` as a pure-ESM local package backed verbatim by `JS_HOST_BRIDGE_ESM`.
    host_pkg = pkg_dir / "node_modules" / "cit_host"
    host_pkg.mkdir(parents=True)
    (host_pkg / "package.json").write_text(
        '{"name":"cit_host","type":"module","main":"index.mjs","exports":"./index.mjs"}\n',
        encoding="utf-8",
    )
    (host_pkg / "bridge.mjs").write_text(bridge_esm, encoding="utf-8")
    (host_pkg / "index.mjs").write_text(
        """import { createCitWasmBridge } from "./bridge.mjs";
export const __citBridge = createCitWasmBridge();
export const { cit_wasm_compile, cit_wasm_revoke } = __citBridge.imports;
""",
        encoding="utf-8",
    )

    runner = pkg_dir / "run_js.mjs"
    runner.write_text(
        """import fs from "node:fs";
import { __citBridge } from "cit_host";
import { initSync, run_cit_js_e2e, prepare_js_bench, bench_js_loop } from "./cit_js_e2e.js";

const wasmBytes = fs.readFileSync(new URL("./cit_js_e2e_bg.wasm", import.meta.url));
const wasmExports = initSync({ module: wasmBytes });
__citBridge.bindInstance(wasmExports);

const summary = run_cit_js_e2e();
const st = __citBridge.stats();
console.log("PASS [cit-js + boa_engine Wasm-in-Wasm]:", summary, JSON.stringify(st));
if (st.compiledModules < 4) {
  throw new Error(`Expected >= 4 dynamically compiled cit-js Wasm JIT modules, got ${st.compiledModules}`);
}

// Measure both cold compile and steady-state live Wasm-in-Wasm JIT speedup vs Boa-in-Wasm.
const iters = 50_000;
const reps = 20;
const tc0 = performance.now();
const rCold = prepare_js_bench(iters);
const coldMs = performance.now() - tc0;

const t0 = performance.now();
const rInterp = bench_js_loop(false, iters, 5);
const interpPerRunMs = (performance.now() - t0) / 5;

const t1 = performance.now();
const rJit = bench_js_loop(true, iters, reps);
const jitPerRunMs = (performance.now() - t1) / reps;
if (rInterp !== rJit || rCold !== rJit) {
  throw new Error(`Benchmark parity mismatch: cold=${rCold}, interp=${rInterp}, jit=${rJit}`);
}
const speedup = interpPerRunMs / Math.max(jitPerRunMs, 0.0001);
console.log(
  `BENCH [cit-js Wasm JIT vs Boa-in-Wasm, ${iters} iters]: cold=${coldMs.toFixed(2)}ms, interp=${interpPerRunMs.toFixed(2)}ms/run, wasm_jit=${jitPerRunMs.toFixed(3)}ms/run, speedup=${speedup.toFixed(1)}x (val=${rJit})`
);
""",
        encoding="utf-8",
    )
    run_cmd(["node", str(runner)], cwd=pkg_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Node.js Wasm-in-Wasm E2E suite")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Pass --offline to cargo build (requires crates pre-cached in CARGO_HOME)",
    )
    args = parser.parse_args()
    if shutil.which("node") is None:
        raise SystemExit("node is required to execute live Wasm-in-Wasm E2E tests")
    bridge_esm = extract_bridge_esm()
    with tempfile.TemporaryDirectory(prefix="cit_wasm_e2e_") as td:
        tmp = Path(td)
        test_raw_cit_and_lua(tmp, bridge_esm, args.offline)
        test_cit_js_wasm(tmp, bridge_esm, args.offline)
    print("ALL LIVE NODE.JS WASM-IN-WASM E2E TESTS PASSED!")


if __name__ == "__main__":
    main()
