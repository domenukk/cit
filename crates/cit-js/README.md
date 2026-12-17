# cit-js

A native and WebAssembly JIT compiler for the [Boa](https://github.com/boa-dev/boa) JavaScript engine (`boa_engine`), built on [`cit`](https://crates.io/crates/cit) and Cranelift.

`cit-js` wraps `boa_engine::Context` rather than replacing it: you keep Boa's full ES2024+ compatibility for general JavaScript, while hot numeric, array, and object functions automatically compile to native machine code (or WebAssembly 2.0 + SIMD128 on `wasm32`). Anything unsupported falls back to Boa seamlessly.

Requires Rust 1.97+.

## Install

```bash
cargo add cit-js
```

## Usage

### 1. Embed JavaScript in Rust

```rust
use cit_js::BoaJitEngine;

let mut js = BoaJitEngine::new();
js.set_global("scale", 2_i32).unwrap();

// `Map` and `JSON.stringify` run on Boa; `dot` warms up and compiles to native code:
let out = js.eval_string(r#"
    function dot(a, b) {
        let sum = 0;
        for (let i = 0; i < a.length; i++) sum += a[i] * b[i];
        return sum;
    }
    const results = new Map();
    for (let k = 1; k <= 10; k++) {
        results.set(k, dot([k, k + 1, k + 2], [2, 3, 4]) * scale);
    }
    JSON.stringify([results.get(1), results.get(10)])
"#).unwrap();

assert_eq!(out, "[40,202]");
assert!(js.stats().per_fn_tier2_calls > 0);
```

### 2. Wrap an existing `boa_engine::Context`

If you already register custom Rust functions, classes, or globals on Boa, pass your `Context` into `BoaJitEngine::from_context` (or access it anytime via `js.context_mut()`):

```rust
use boa_engine::{Context, JsString};
use cit_js::{BoaJitConfig, BoaJitEngine};

let mut ctx = Context::default();
ctx.register_global_property(JsString::from("appVersion"), 7, Default::default())
    .unwrap();

let mut js = BoaJitEngine::from_context(ctx, BoaJitConfig::new());
assert_eq!(js.eval_f64("appVersion * 6").unwrap(), 42.0);
```

*(Want eligible functions compiled on the very first call? Pass `BoaJitConfig::eager()`.)*

### 3. Use from the command line

```bash
cargo install cit-js

cit-js -e "1 + 2 * 3"       # evaluate an expression
cit-js script.js            # run a file with the JIT
cit-js run --interp app.js  # run on the Boa interpreter only
cit-js diff script.js       # verify JIT output matches Boa
```

## What gets JIT-compiled?

- **Compiled by the JIT**: integer and float math, bitwise ops, loops, `if`/`switch`, `&&`/`||`/`??`/`?.`, destructuring and default arguments, direct and recursive functions, object literals with stable shapes, fixed-size arrays (`new Array(n)` up to 16,384), all 9 numeric `TypedArray`s, `Math.*`, and `Number.is*`.
- **Handled by Boa's interpreter**: closures with mutable captured variables, `class` hierarchies, `try`/`catch`/`throw`, `async`/`await`, `Promise`, generators, `RegExp`, `Map`/`Set`, `BigInt`, `Symbol`, `Proxy`, `JSON`, `Date`, dynamic string building, and mutating array methods (`push`, `sort`, `splice`).
- **Good to know**: Per-function JIT targets pure top-level `function` declarations with up to 6 primitive, dense numeric array, or `TypedArray` parameters. Single-invocation loops do not tier up mid-loop (no OSR); put hot loops inside a called function for selective JIT acceleration.

Full opcode/syntax matrix: [ops/COVERAGE.md](ops/COVERAGE.md).

## Cargo features

| Feature | Default | Purpose |
| :--- | :---: | :--- |
| `constant-blinding` | yes | XOR-blinds immediate constants in Tier-1 baseline code |
| `smt` | no | Optional runtime-loaded `libz3` fallback for extra bounds/overflow proofs |
| `lua-mutator` | no | Enables `cit-lua` and standalone JS byte-buffer mutators (`compile_js_mutator`) |
| `slh` | no | Adds speculative load hardening after array bounds checks |
| `dev-bins` | no | Builds benchmark, IR-inspection, and fuzzing binaries |

## Platforms & performance

- **Platforms**: 64-bit `x86_64`, `aarch64`, `riscv64`, and `s390x` (Linux, macOS, Windows, Android, BSDs, illumos/Solaris) and `wasm32` (`wasm32-unknown-unknown` with live Wasm 2.0 + SIMD128 JIT, or automatic Boa fallback on `wasm32-wasip1` / strict CSP).
- **Speed**: Across 7 JIT-eligible workloads (`x86_64` Linux, geometric mean), `cit-js` is **133.1x** faster than Boa 0.22 and **2.10x** faster than warm Node.js V8 (winning 6/7), and **275.9x** faster than Boa-in-Wasm on `wasm32`. Code outside the compiled subset runs at normal Boa speed.

Full tables: [docs/BENCHMARKS.md](https://github.com/domenukk/cit/blob/main/docs/BENCHMARKS.md) · API docs: [docs.rs/cit-js](https://docs.rs/cit-js)

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
