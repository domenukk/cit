# cit

Fast, sandboxed JIT compilers and runtime building blocks in Rust — for native 64-bit platforms and WebAssembly.

## Which crate do you need?

| Crate | Use it when you want to... | Rust |
| :--- | :--- | :--- |
| [`cit-lua`](crates/cit-lua/README.md) | Run **Lua 5.4** in a Rust app with a fast JIT, built-in sandboxing, and zero C dependencies | 1.97+ |
| [`cit-js`](crates/cit-js/README.md) | Speed up **[Boa](https://github.com/boa-dev/boa) JavaScript** in Rust with a JIT, or run `.js` files from the CLI | 1.97+ |
| [`cit`](crates/cit/README.md) | Build **your own JIT compiler, VM, or emulator** (executable memory, caching, live patching, Wasm codegen; `std` and `no_std`) | 1.95+ |

## Quick start

### 1. Run Lua 5.4 in Rust (`cit-lua`)

Pure Rust — no C compiler or `liblua` needed, and no `'lua` lifetimes on your types.

```bash
cargo add cit-lua
```

```rust
use cit_lua::Lua;

let mut lua = Lua::new();
lua.set("tax", 1.2_f64).unwrap();
lua.register_fn("clamp", |(x, lo, hi): (f64, f64, f64)| x.clamp(lo, hi)).unwrap();

lua.exec(r#"
    function total(price, qty)
        return clamp(price * qty, 0, 1000) * tax
    end
"#).unwrap();

let amount: f64 = lua.call("total", (25.0, 3)).unwrap();
assert_eq!(amount, 90.0);
```

See the [`cit-lua` README](crates/cit-lua/README.md) for fuel/memory sandboxing, multi-threaded `LuaFunction`, and `mlua` migration tips.

### 2. Run JavaScript in Rust or from the CLI (`cit-js`)

`BoaJitEngine` wraps `boa_engine::Context`: everyday ES2024+ code (`Map`, `JSON`, `Promise`, classes) runs on Boa, while hot functions compile to native machine code (or WebAssembly on `wasm32`) automatically.

```bash
cargo add cit-js
```

```rust
use cit_js::BoaJitEngine;

let mut js = BoaJitEngine::new();
js.set_global("offset", 10_i32).unwrap();

let val = js.eval_f64(r#"
    function sum_range(n) {
        let s = 0;
        for (let i = 0; i < n; i++) s += i;
        return s;
    }
    let out = 0;
    for (let step = 0; step < 10; step++) {
        out = sum_range(1000) + offset;
    }
    out
"#).unwrap();

assert_eq!(val, 499_510.0);
```

Already have a `boa_engine::Context` with custom Rust bindings? Wrap it directly with `BoaJitEngine::from_context(ctx, BoaJitConfig::new())`.

You can also install and use `cit-js` as a command-line runner:

```bash
cargo install cit-js

cit-js -e "1 + 2 * 3"
cit-js script.js
cit-js diff script.js   # check that JIT output matches the Boa interpreter
```

### 3. Publish executable machine code (`cit`)

Use `cit` when you are emitting machine code or WebAssembly yourself and want safe W^X memory (pages are never writable and executable at the same time), caching, and live branch patching.

```bash
cargo add cit
```

```rust
use cit::ExecutableSlabSlot;

#[cfg(target_arch = "x86_64")]
let code: &[u8] = &[0xb8, 42, 0, 0, 0, 0xc3]; // mov eax, 42; ret
#[cfg(target_arch = "aarch64")]
let code: &[u8] = &[0x40, 0x05, 0x80, 0x52, 0xc0, 0x03, 0x5f, 0xd6]; // mov w0, #42; ret

let slot = ExecutableSlabSlot::new(code).unwrap();
let ptr = slot.resolve_verified().unwrap();

let f: extern "C" fn() -> u32 = unsafe { core::mem::transmute(ptr) };
assert_eq!(f(), 42);
```

## Platforms

- **64-bit native**: `x86_64`, `aarch64`, `riscv64`, and `s390x` across Linux (glibc and musl), macOS, Windows, Android, FreeBSD, OpenBSD, NetBSD, DragonFly, illumos, and Solaris.
- **WebAssembly**: `wasm32-unknown-unknown` (compiles hot Lua and JS functions to Wasm modules at runtime, or falls back to the built-in interpreter under strict CSP) and `wasm32-wasip1`.
- **Bare metal (`no_std`)**: `cit` supports `#![no_std]` + `alloc` (`default-features = false`) for kernels, hypervisors, and embedded runtimes.

## Performance at a glance

Geometric mean across 7 JIT-eligible workloads per language on `x86_64` Linux (`just bench-honest`). Full methodology, cold-compile times, and interpreter-fallback cases are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

| Crate | Target | vs. interpreter | vs. reference JIT / native |
| :--- | :--- | ---: | ---: |
| `cit-lua` | Native | **11.4x** faster than Lua 5.4 (C) | **2.51x** faster than LuaJIT 2.1 (wins 5/7) |
| `cit-lua` | Wasm | **50.6x** faster than IR interpreter | **1.14x** of native time |
| `cit-js` | Native | **133.1x** faster than Boa 0.22 | **2.10x** faster than Node.js V8 (wins 6/7) |
| `cit-js` | Wasm | **275.9x** faster than Boa-in-Wasm | **1.42x** of native time |

## Repo commands

```bash
just test          # Run workspace tests
just lint          # Formatting, Clippy, and hygiene checks
just test-wasm     # Wasm checks + live Node.js Wasm-in-Wasm tests
just bench-honest  # Cross-engine and Wasm-vs-native benchmarks
```

## Docs

- Crate guides: [`cit`](crates/cit/README.md) · [`cit-lua`](crates/cit-lua/README.md) · [`cit-js`](crates/cit-js/README.md)
- Deep dives: [Architecture](ARCHITECTURE.md) · [Security](SECURITY.md) · [Benchmarks](docs/BENCHMARKS.md) · [Adding a language](docs/ADDING_A_LANGUAGE.md) · [Releasing](docs/RELEASING.md) · [Changelog](CHANGELOG.md)

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
