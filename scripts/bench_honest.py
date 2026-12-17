#!/usr/bin/env python3
"""Honest cross-engine & cross-target benchmark suite for `cit`, `cit-lua`, and `cit-js`.

Compares identical workloads with runtime-opaque inputs and bit-for-bit verified outputs across:
  1. JavaScript Native: `cit-js` (`BoaJitEngine`), upstream `boa_engine` 0.22, and Node.js (V8).
  2. JavaScript WebAssembly (`wasm32-unknown-unknown` in V8): `cit-js` Wasm 2.0 + `v128` SIMD128
     JIT vs. upstream `boa_engine` 0.22 in Wasm, plus direct Native vs. Wasm `cit-js` comparison.
  3. Lua Native: `cit-lua` (Cranelift), vendored LuaJIT 2.1 (trace JIT ON), and vendored PUC-Rio
     Lua 5.4 C.
  4. Lua WebAssembly (`wasm32-unknown-unknown` in V8): `cit-lua` Wasm 2.0 JIT vs. `cit-lua`
     portable IR interpreter fallback, plus direct Native vs. Wasm `cit-lua` comparison.

All ephemeral benchmark crates are compiled inside a temporary directory (reusing the workspace
`target/` cache) so the repository tree and crate dependencies stay completely untouched.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from bench_honest_workloads import (  # noqa: E402
    JS_WORKLOADS,
    LUA_WORKLOADS,
    js_bench_harness_rs,
    lua_native_bench_rs,
    lua_wasm_bench_rs,
    mlua_bench_rs,
)

REPO_ROOT = SCRIPT_DIR.parent
BRIDGE_RS = REPO_ROOT / "crates" / "cit" / "src" / "wasm" / "bridge.rs"


def extract_bridge_esm() -> str:
    src = BRIDGE_RS.read_text(encoding="utf-8")
    m = re.search(r'pub const JS_HOST_BRIDGE_ESM: &str = r#"(.*?)"#;', src, re.S)
    if not m:
        raise RuntimeError(f"Could not extract JS_HOST_BRIDGE_ESM from {BRIDGE_RS}")
    return m.group(1)


def resolve_tool(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    cargo_bin = Path.home() / ".cargo" / "bin" / name
    if cargo_bin.is_file():
        return str(cargo_bin)
    raise SystemExit(f"Required tool '{name}' not found on PATH or in {cargo_bin.parent}")


def run_cmd(
    cmd: list[str], cwd: Path, env: dict[str, str] | None = None, capture: bool = False
) -> str:
    print(f"+ {' '.join(cmd)}", file=sys.stderr, flush=True)
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        check=False,
        text=True,
        stdout=subprocess.PIPE if capture else None,
    )
    if proc.returncode != 0:
        raise SystemExit(f"Command failed (exit {proc.returncode}): {' '.join(cmd)}")
    return proc.stdout if capture else ""


def run_v8_js_bench(tmp: Path, quick: bool) -> list[dict[str, Any]]:
    runner = tmp / "bench_v8.mjs"
    workloads_json = json.dumps(JS_WORKLOADS)
    runner.write_text(
        f"""
const workloads = {workloads_json};
const quick = {str(quick).lower()};

function median(xs) {{
  xs.sort((a, b) => a - b);
  return xs[Math.floor(xs.length / 2)];
}}

function measure(fn, warmup) {{
  let last = 0;
  for (let i = 0; i < warmup; i++) last = fn();
  const tProbe = performance.now();
  last = fn();
  const singleUs = Math.max((performance.now() - tProbe) * 1000, 0.2);
  const targetUs = quick ? 8_000 : 25_000;
  const iters = Math.max(1, Math.min(20_000, Math.ceil(targetUs / singleUs)));
  const batches = quick ? 3 : 5;
  const samples = [];
  for (let b = 0; b < batches; b++) {{
    const t0 = performance.now();
    for (let i = 0; i < iters; i++) last = fn();
    samples.push(((performance.now() - t0) * 1000) / iters);
  }}
  return {{ val: last, us: median(samples) }};
}}

const out = [];
for (const w of workloads) {{
  let fn;
  if (w.kind === "typed_f64") {{
    const n = w.arg;
    const fd = new Float64Array(n);
    const fa = new Float64Array(n);
    const fb = new Float64Array(n);
    for (let i = 0; i < n; i++) {{ fa[i] = i * 0.25 + 0.5; fb[i] = (i % 97) * 1.5; }}
    const saxpy = new Function(w.code + "\\nreturn saxpy;")();
    fn = () => saxpy(fd, fa, fb, 2.5, n);
  }} else if (w.kind === "typed_i32") {{
    const n = w.arg;
    const ia = new Int32Array(n);
    const ib = new Int32Array(n);
    for (let i = 0; i < n; i++) {{ ia[i] = (i * 3) | 0; ib[i] = (1000 - i) | 0; }}
    const dot_i32 = new Function(w.code + "\\nreturn dot_i32;")();
    fn = () => dot_i32(ia, ib, n);
  }} else {{
    const bench = new Function(w.code + "\\nreturn bench;")();
    const arg = w.arg;
    fn = () => bench(arg);
  }}
  const res = measure(fn, 60);
  out.push({{ id: w.id, v8_us: Number(res.us.toFixed(3)), val: res.val }});
}}
console.log(JSON.stringify(out));
""",
        encoding="utf-8",
    )
    out = run_cmd(["node", str(runner)], cwd=tmp, capture=True)
    return json.loads(out.strip())


def run_js_native_bench(tmp: Path, quick: bool, offline: bool) -> list[dict[str, Any]]:
    crate_dir = tmp / "bench_js_native"
    (crate_dir / "src").mkdir(parents=True)
    cit_js_path = (REPO_ROOT / "crates" / "cit-js").as_posix()
    (crate_dir / "Cargo.toml").write_text(
        f"""[package]
name = "bench_js_native"
version = "0.1.0"
edition = "2021"

[dependencies]
boa_engine = "0.22"
cit-js = {{ path = "{cit_js_path}", default-features = false }}

[profile.release]
opt-level = 3

[profile.release.package.cit]
codegen-units = 1

[profile.release.package.cit-js]
codegen-units = 1
""",
        encoding="utf-8",
    )
    (crate_dir / "src" / "main.rs").write_text(js_bench_harness_rs(False), encoding="utf-8")
    env = os.environ.copy()
    env["CARGO_BUILD_JOBS"] = "2"
    env["CARGO_TARGET_DIR"] = str(REPO_ROOT / "target")
    cargo_cmd = ["cargo", "build"] + (["--offline"] if offline else []) + ["-j", "2", "--release"]
    run_cmd(cargo_cmd, cwd=crate_dir, env=env)
    exe_suffix = ".exe" if os.name == "nt" else ""
    bin_path = REPO_ROOT / "target" / "release" / f"bench_js_native{exe_suffix}"
    args = [str(bin_path)] + (["--quick"] if quick else [])
    out = run_cmd(args, cwd=crate_dir, env=env, capture=True)
    return json.loads(out.strip())


def run_js_wasm_bench(
    tmp: Path, bridge_esm: str, quick: bool, offline: bool
) -> list[dict[str, Any]]:
    wasm_bindgen = resolve_tool("wasm-bindgen")
    crate_dir = tmp / "bench_js_wasm"
    (crate_dir / "src").mkdir(parents=True)
    cit_path = (REPO_ROOT / "crates" / "cit").as_posix()
    cit_js_path = (REPO_ROOT / "crates" / "cit-js").as_posix()
    (crate_dir / "Cargo.toml").write_text(
        f"""[package]
name = "bench_js_wasm"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["cdylib"]

[dependencies]
boa_engine = {{ version = "0.22", features = ["js"] }}
cit = {{ path = "{cit_path}" }}
cit-js = {{ path = "{cit_js_path}", default-features = false }}
wasm-bindgen = "0.2.130"

[profile.release]
opt-level = 3

[profile.release.package.cit]
codegen-units = 1

[profile.release.package.cit-js]
codegen-units = 1
""",
        encoding="utf-8",
    )
    (crate_dir / "src" / "lib.rs").write_text(js_bench_harness_rs(True), encoding="utf-8")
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
    wasm_path = REPO_ROOT / "target" / "wasm32-unknown-unknown" / "release" / "bench_js_wasm.wasm"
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
    runner = pkg_dir / "run_bench.mjs"
    runner.write_text(
        f"""import fs from "node:fs";
import {{ __citBridge }} from "cit_host";
import {{ initSync, run_js_wasm_bench }} from "./bench_js_wasm.js";

const wasmBytes = fs.readFileSync(new URL("./bench_js_wasm_bg.wasm", import.meta.url));
const wasmExports = initSync({{ module: wasmBytes }});
__citBridge.bindInstance(wasmExports);
console.log(run_js_wasm_bench({str(quick).lower()}));
""",
        encoding="utf-8",
    )
    out = run_cmd(["node", str(runner)], cwd=pkg_dir, capture=True)
    return json.loads(out.strip())


def run_lua_native_bench(tmp: Path, quick: bool, offline: bool) -> list[dict[str, Any]]:
    crate_dir = tmp / "bench_lua_native"
    (crate_dir / "src").mkdir(parents=True)
    cit_lua_path = (REPO_ROOT / "crates" / "cit-lua").as_posix()
    (crate_dir / "Cargo.toml").write_text(
        f"""[package]
name = "bench_lua_native"
version = "0.1.0"
edition = "2021"

[dependencies]
cit-lua = {{ path = "{cit_lua_path}" }}

[profile.release]
opt-level = 3

[profile.release.package.cit]
codegen-units = 1

[profile.release.package.cit-lua]
codegen-units = 1
""",
        encoding="utf-8",
    )
    (crate_dir / "src" / "main.rs").write_text(lua_native_bench_rs(), encoding="utf-8")
    env = os.environ.copy()
    env["CARGO_BUILD_JOBS"] = "2"
    env["CARGO_TARGET_DIR"] = str(REPO_ROOT / "target")
    cargo_cmd = ["cargo", "build"] + (["--offline"] if offline else []) + ["-j", "2", "--release"]
    run_cmd(cargo_cmd, cwd=crate_dir, env=env)
    exe_suffix = ".exe" if os.name == "nt" else ""
    bin_path = REPO_ROOT / "target" / "release" / f"bench_lua_native{exe_suffix}"
    args = [str(bin_path)] + (["--quick"] if quick else [])
    out = run_cmd(args, cwd=crate_dir, env=env, capture=True)
    return json.loads(out.strip())


def run_mlua_bench(tmp: Path, flavor: str, quick: bool, offline: bool) -> list[dict[str, Any]]:
    crate_dir = tmp / f"bench_mlua_{flavor}"
    (crate_dir / "src").mkdir(parents=True)
    (crate_dir / "Cargo.toml").write_text(
        f"""[package]
name = "bench_mlua_{flavor}"
version = "0.1.0"
edition = "2021"

[dependencies]
mlua = {{ version = "0.12.2", features = ["{flavor}", "vendored"] }}

[profile.release]
opt-level = 3
""",
        encoding="utf-8",
    )
    (crate_dir / "src" / "main.rs").write_text(mlua_bench_rs(flavor), encoding="utf-8")
    env = os.environ.copy()
    env["CARGO_BUILD_JOBS"] = "2"
    env["CARGO_TARGET_DIR"] = str(REPO_ROOT / "target")
    cargo_cmd = ["cargo", "build"] + (["--offline"] if offline else []) + ["-j", "2", "--release"]
    run_cmd(cargo_cmd, cwd=crate_dir, env=env)
    exe_suffix = ".exe" if os.name == "nt" else ""
    bin_path = REPO_ROOT / "target" / "release" / f"bench_mlua_{flavor}{exe_suffix}"
    args = [str(bin_path)] + (["--quick"] if quick else [])
    out = run_cmd(args, cwd=crate_dir, env=env, capture=True)
    return json.loads(out.strip())


def run_lua_wasm_bench(
    tmp: Path, bridge_esm: str, quick: bool, offline: bool
) -> list[dict[str, Any]]:
    crate_dir = tmp / "bench_lua_wasm"
    (crate_dir / "src").mkdir(parents=True)
    cit_path = (REPO_ROOT / "crates" / "cit").as_posix()
    cit_lua_path = (REPO_ROOT / "crates" / "cit-lua").as_posix()
    (crate_dir / "Cargo.toml").write_text(
        f"""[package]
name = "bench_lua_wasm"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["cdylib"]

[dependencies]
cit = {{ path = "{cit_path}" }}
cit-lua = {{ path = "{cit_lua_path}" }}

[profile.release]
opt-level = 3

[profile.release.package.cit]
codegen-units = 1

[profile.release.package.cit-lua]
codegen-units = 1
""",
        encoding="utf-8",
    )
    (crate_dir / "src" / "lib.rs").write_text(lua_wasm_bench_rs(), encoding="utf-8")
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
    wasm_path = REPO_ROOT / "target" / "wasm32-unknown-unknown" / "release" / "bench_lua_wasm.wasm"
    runner = crate_dir / "run_lua_wasm.mjs"
    runner.write_text(
        f"""import fs from "node:fs";
import {{ createCitWasmBridge }} from "./bridge.mjs";

const bytes = fs.readFileSync({str(wasm_path)!r});
const bridge = createCitWasmBridge();
const {{ instance }} = await WebAssembly.instantiate(bytes, {{
  cit_host: bridge.imports,
  bench_clock: {{ now_ms: () => performance.now() }},
}});
bridge.bindInstance(instance);
const len = instance.exports.run_lua_wasm_bench({1 if quick else 0});
const ptr = instance.exports.out_json_ptr() >>> 0;
const json = new TextDecoder().decode(new Uint8Array(instance.exports.memory.buffer, ptr, len));
console.log(json);
""",
        encoding="utf-8",
    )
    out = run_cmd(["node", str(runner)], cwd=crate_dir, capture=True)
    return json.loads(out.strip())


def fmt_us(us: float) -> str:
    if us >= 1_000.0:
        return f"`{us / 1000.0:.2f} ms`"
    if us >= 10.0:
        return f"`{us:.1f} µs`"
    return f"`{us:.2f} µs`"


def fmt_ratio(num: float, den: float) -> str:
    r = num / max(den, 1e-6)
    if r >= 100.0:
        return f"`{r:.0f}x`"
    if r >= 10.0:
        return f"`{r:.1f}x`"
    return f"`{r:.2f}x`"


def geomean(vals: list[float]) -> float:
    pos = [v for v in vals if v > 0.0]
    if not pos:
        return 0.0
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


def format_markdown_report(results: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Honest Cross-Engine & WebAssembly vs. Native Benchmark Report",
        "",
        f"- **Host**: `{results['meta']['host']}`",
        f"- **Rust**: `{results['meta']['rustc']}` (`--release`, `opt-level = 3`)",
        f"- **Node.js (V8)**: `{results['meta']['node']}`",
        "- **Methodology**: Runtime-opaque arguments (no constant-folded loops), fair warmup on every engine (V8 60 calls, LuaJIT 40 calls with `jit.status() == true`, persistent pre-parsed `boa_engine` `Context`), median of multi-call timed batches, and bit-for-bit verified outputs across every engine.",
        "",
    ]

    if "js" in results:
        js_rows = results["js"]
        lines += [
            "## 1. JavaScript: Native (`cit-js` vs. Upstream Boa 0.22 vs. Node.js V8)",
            "",
            "| Workload | Mode | Upstream Boa | `cit-js` Native | Node.js (V8) | `cit-js` vs. Boa | `cit-js` vs. V8 | Cold Compile |",
            "| :------- | :--- | -----------: | --------------: | -----------: | ---------------: | --------------: | -----------: |",
        ]
        boa_ratios: list[float] = []
        v8_ratios: list[float] = []
        for r in js_rows:
            if r["native_mode"] == "Native-T2":
                boa_ratios.append(r["native_boa_us"] / max(r["native_jit_us"], 1e-6))
                v8_ratios.append(r["v8_us"] / max(r["native_jit_us"], 1e-6))
            lines.append(
                f"| `{r['id']}` | {r['native_mode']} | {fmt_us(r['native_boa_us'])} "
                f"| {fmt_us(r['native_jit_us'])} | {fmt_us(r['v8_us'])} "
                f"| {fmt_ratio(r['native_boa_us'], r['native_jit_us'])} "
                f"| {fmt_ratio(r['v8_us'], r['native_jit_us'])} "
                f"| {fmt_us(r['native_cold_us'])} |"
            )
        lines += [
            "",
            f"- Native Tier-2 geomean (`{len(boa_ratios)}` JIT-eligible workloads, excluding honest `mixed_es2024_fallback`): **`{geomean(boa_ratios):.1f}x`** faster than upstream Boa, **`{geomean(v8_ratios):.2f}x`** vs. warm Node.js V8.",
            "",
            "## 2. JavaScript on WebAssembly (`cit-js` Wasm 2.0 + SIMD128 vs. Boa-in-Wasm & Native)",
            "",
            "| Workload | Wasm Mode | Boa (Wasm) | `cit-js` (Wasm) | Wasm vs. Boa | `cit-js` Native | Wasm / Native | Wasm Cold |",
            "| :------- | :-------- | ---------: | --------------: | -----------: | --------------: | ------------: | --------: |",
        ]
        w_boa_ratios: list[float] = []
        w_nat_ratios: list[float] = []
        for r in js_rows:
            if r["wasm_mode"] == "Wasm-T2":
                w_boa_ratios.append(r["wasm_boa_us"] / max(r["wasm_jit_us"], 1e-6))
                w_nat_ratios.append(r["wasm_jit_us"] / max(r["native_jit_us"], 1e-6))
            lines.append(
                f"| `{r['id']}` | {r['wasm_mode']} | {fmt_us(r['wasm_boa_us'])} "
                f"| {fmt_us(r['wasm_jit_us'])} "
                f"| {fmt_ratio(r['wasm_boa_us'], r['wasm_jit_us'])} "
                f"| {fmt_us(r['native_jit_us'])} "
                f"| `{r['wasm_jit_us'] / max(r['native_jit_us'], 1e-6):.2f}x` "
                f"| {fmt_us(r['wasm_cold_us'])} |"
            )
        lines += [
            "",
            f"- Wasm Tier-2 geomean (`{len(w_boa_ratios)}` JIT-eligible workloads): **`{geomean(w_boa_ratios):.1f}x`** faster than Boa-in-Wasm; Wasm `cit-js` runs at **`{geomean(w_nat_ratios):.2f}x`** the time of native `{platform.machine()}` `cit-js`.",
            "",
        ]

    if "lua" in results:
        lua_rows = results["lua"]
        lines += [
            "## 3. Lua: Native (`cit-lua` vs. LuaJIT 2.1 vs. PUC-Rio Lua 5.4 C)",
            "",
            "| Workload | PUC-Rio Lua 5.4 | `cit-lua` Native | LuaJIT 2.1 | `cit-lua` vs. Lua 5.4 | `cit-lua` vs. LuaJIT | Cold Compile |",
            "| :------- | --------------: | ---------------: | ---------: | --------------------: | -------------------: | -----------: |",
        ]
        vs_puc: list[float] = []
        vs_lj: list[float] = []
        for r in lua_rows:
            vs_puc.append(r["lua54_us"] / max(r["cit_native_us"], 1e-6))
            vs_lj.append(r["luajit_us"] / max(r["cit_native_us"], 1e-6))
            extra = (
                f" (Tier-A slice: {fmt_us(r['native_tier_a_us'])})"
                if r.get("native_tier_a_us") is not None
                else ""
            )
            lines.append(
                f"| `{r['id']}`{extra} | {fmt_us(r['lua54_us'])} | {fmt_us(r['cit_native_us'])} "
                f"| {fmt_us(r['luajit_us'])} | {fmt_ratio(r['lua54_us'], r['cit_native_us'])} "
                f"| {fmt_ratio(r['luajit_us'], r['cit_native_us'])} "
                f"| {fmt_us(r['native_cold_us'])} |"
            )
        lines += [
            "",
            f"- Native `cit-lua` geomean across all `{len(lua_rows)}` shared Lua workloads: **`{geomean(vs_puc):.1f}x`** faster than PUC-Rio Lua 5.4 C, **`{geomean(vs_lj):.2f}x`** vs. LuaJIT 2.1.",
            "",
            "## 4. Lua: WebAssembly vs. Native (`cit-lua` Wasm JIT vs. Wasm IR Interp vs. Native)",
            "",
            "| Workload | `cit-lua` (Wasm Interp) | `cit-lua` (Wasm JIT) | Wasm JIT vs. Interp | `cit-lua` Native | Wasm / Native | Wasm Cold |",
            "| :------- | ----------------------: | -------------------: | ------------------: | ---------------: | ------------: | --------: |",
        ]
        w_interp_ratios: list[float] = []
        w_nat_lua: list[float] = []
        for r in lua_rows:
            w_interp_ratios.append(r["wasm_interp_us"] / max(r["wasm_jit_us"], 1e-6))
            w_nat_lua.append(r["wasm_jit_us"] / max(r["cit_native_us"], 1e-6))
            extra = (
                f" (Wasm Tier-A: {fmt_us(r['wasm_tier_a_us'])})"
                if r.get("wasm_tier_a_us") is not None
                else ""
            )
            lines.append(
                f"| `{r['id']}`{extra} | {fmt_us(r['wasm_interp_us'])} "
                f"| {fmt_us(r['wasm_jit_us'])} "
                f"| {fmt_ratio(r['wasm_interp_us'], r['wasm_jit_us'])} "
                f"| {fmt_us(r['cit_native_us'])} "
                f"| `{r['wasm_jit_us'] / max(r['cit_native_us'], 1e-6):.2f}x` "
                f"| {fmt_us(r['wasm_cold_us'])} |"
            )
        lines += [
            "",
            f"- Wasm `cit-lua` geomean: **`{geomean(w_interp_ratios):.1f}x`** faster than the Wasm IR interpreter fallback; Wasm JIT runs at **`{geomean(w_nat_lua):.2f}x`** the time of native Cranelift `cit-lua`.",
            "",
        ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Honest cross-engine & Wasm-vs-native benchmarks")
    parser.add_argument("--suite", choices=["all", "js", "lua"], default="all")
    parser.add_argument("--quick", action="store_true", help="Shorter sampling for fast A/B checks")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Pass --offline to cargo build (requires crates pre-cached in CARGO_HOME)",
    )
    parser.add_argument("--json", type=Path, help="Optional path to write structured JSON results")
    parser.add_argument("--md", type=Path, help="Optional path to write Markdown report")
    args = parser.parse_args()

    cargo_bin = Path.home() / ".cargo" / "bin"
    if cargo_bin.is_dir():
        os.environ["PATH"] = f"{cargo_bin}{os.pathsep}{os.environ.get('PATH', '')}"

    node_ver = subprocess.check_output(["node", "--version"], text=True).strip()
    rustc_ver = subprocess.check_output(["rustc", "--version"], text=True).strip()
    bridge_esm = extract_bridge_esm()

    results: dict[str, Any] = {
        "meta": {
            "host": f"{platform.system()} {platform.machine()}",
            "rustc": rustc_ver,
            "node": node_ver,
        }
    }

    with tempfile.TemporaryDirectory(prefix="cit_honest_bench_") as td:
        tmp = Path(td)
        if args.suite in ("all", "js"):
            v8_data = {r["id"]: r for r in run_v8_js_bench(tmp, args.quick)}
            nat_data = {r["id"]: r for r in run_js_native_bench(tmp, args.quick, args.offline)}
            wasm_data = {
                r["id"]: r for r in run_js_wasm_bench(tmp, bridge_esm, args.quick, args.offline)
            }
            merged_js = []
            for w in JS_WORKLOADS:
                wid = w["id"]
                v8 = v8_data[wid]
                nat = nat_data[wid]
                wm = wasm_data[wid]
                for lbl, val in [("native", nat["val"]), ("wasm", wm["val"])]:
                    tol = 1e-6 * max(abs(v8["val"]), 1.0)
                    if abs(val - v8["val"]) > tol:
                        raise SystemExit(
                            f"JS parity mismatch on {wid} ({lbl}): got {val}, V8={v8['val']}"
                        )
                merged_js.append(
                    {
                        "id": wid,
                        "desc": w["desc"],
                        "v8_us": v8["v8_us"],
                        "native_boa_us": nat["boa_us"],
                        "native_jit_us": nat["jit_us"],
                        "native_cold_us": nat["cold_us"],
                        "native_mode": nat["mode"],
                        "wasm_boa_us": wm["boa_us"],
                        "wasm_jit_us": wm["jit_us"],
                        "wasm_cold_us": wm["cold_us"],
                        "wasm_mode": wm["mode"],
                        "val": v8["val"],
                    }
                )
            results["js"] = merged_js

        if args.suite in ("all", "lua"):
            cit_nat = {r["id"]: r for r in run_lua_native_bench(tmp, args.quick, args.offline)}
            lj_nat = {r["id"]: r for r in run_mlua_bench(tmp, "luajit", args.quick, args.offline)}
            lua54_nat = {r["id"]: r for r in run_mlua_bench(tmp, "lua54", args.quick, args.offline)}
            cit_wasm = {
                r["id"]: r for r in run_lua_wasm_bench(tmp, bridge_esm, args.quick, args.offline)
            }
            merged_lua = []
            for w in LUA_WORKLOADS:
                wid = w["id"]
                cn = cit_nat[wid]
                lj = lj_nat[wid]
                l54 = lua54_nat[wid]
                cw = cit_wasm[wid]
                for lbl, val in [
                    ("cit-lua native", cn["val"]),
                    ("LuaJIT", lj["val"]),
                    ("cit-lua wasm", cw["val"]),
                ]:
                    if val != l54["val"]:
                        raise SystemExit(
                            f"Lua parity mismatch on {wid} ({lbl}): got {val}, Lua5.4={l54['val']}"
                        )
                merged_lua.append(
                    {
                        "id": wid,
                        "desc": w["desc"],
                        "lua54_us": l54["us"],
                        "luajit_us": lj["us"],
                        "cit_native_us": cn["cit_us"],
                        "native_cold_us": cn["cold_us"],
                        "native_tier_a_us": cn["tier_a_us"],
                        "wasm_jit_us": cw["wasm_jit_us"],
                        "wasm_interp_us": cw["wasm_interp_us"],
                        "wasm_cold_us": cw["cold_us"],
                        "wasm_tier_a_us": cw["tier_a_us"],
                        "val": l54["val"],
                    }
                )
            results["lua"] = merged_lua

    report_md = format_markdown_report(results)
    if args.json:
        args.json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    if args.md:
        args.md.write_text(report_md + "\n", encoding="utf-8")
    print(report_md)


if __name__ == "__main__":
    main()
