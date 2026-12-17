# cit-lua

A fast, sandboxed Lua 5.4 runtime written in 100% Rust, with a native Cranelift JIT, a WebAssembly JIT, and a portable interpreter fallback.

- **Zero C dependencies**: No `liblua`, C compiler, or `pkg-config`. Cross-compiles cleanly to static `musl`, Windows, macOS, Android, and `wasm32`.
- **Simple Rust API**: No `'lua` lifetimes. `Lua` is `Send`, and compiled `LuaFunction` handles are `Clone + Send + Sync`.
- **Safe for untrusted scripts**: Instruction fuel limits, memory caps, W^X code pages, and no filesystem or shell access unless explicitly enabled.

Requires Rust 1.97+.

## Install

```bash
cargo add cit-lua
```

*(For a smaller interpreter-only build without Cranelift, use `default-features = false`.)*

## Usage

### 1. Run scripts, globals, tables, and Rust callbacks

```rust
use cit_lua::{Lua, LuaTable};

let mut lua = Lua::new();

// Set globals and tables without lifetime annotations:
lua.set("tax_rate", 0.2_f64).unwrap();
let mut cfg = LuaTable::new();
cfg.set("currency", "EUR").unwrap();
lua.set("cfg", &cfg).unwrap();

// Expose Rust functions (panics and `Result::Err` turn into catchable Lua errors):
lua.register_fn("round_cents", |v: f64| (v * 100.0).round() / 100.0).unwrap();
lua.register_module_try_fn("num", "parse_int", |s: String| s.parse::<i64>()).unwrap();

// Define Lua functions (state persists across calls):
lua.exec(r#"
    local calls = 0
    function quote(price, qty_str)
        calls = calls + 1
        local qty = num.parse_int(qty_str)
        local gross = round_cents(price * qty * (1.0 + tax_rate))
        print(cfg.currency, gross)
        return gross, calls
    end
"#).unwrap();

let (total, count): (f64, i64) = lua.call("quote", (25.0_f64, "3")).unwrap();
assert_eq!((total, count), (90.0, 1));
assert_eq!(lua.take_output(), "EUR\t90.0\n");

// Evaluate bare expressions directly:
let answer: i64 = lua.eval("40 + 2").unwrap();
assert_eq!(answer, 42);
```

### 2. Configure sandboxing, fuel limits, and file I/O

By default, `Lua::new()` captures `print(...)` output into an internal buffer and hides `io.*` and filesystem operations. Use `LuaConfig` to tune limits or opt into virtual or directory-scoped I/O:

```rust
use cit_lua::{Lua, LuaConfig, LuaIoPolicy, LuaPrintMode};

let config = LuaConfig::default()
    .with_fuel(500_000)                  // max instructions per call
    .with_max_total_bytes(16 << 20)      // 16 MiB heap cap
    .with_print_mode(LuaPrintMode::Stdout)
    .with_io_policy(LuaIoPolicy::Memory); // or `LuaIoPolicy::ScopedDir("/path".into())`

let mut lua = Lua::with_config(config);
assert_eq!(lua.eval::<i64>("1 + 1").unwrap(), 2);
```

### 3. Share a compiled function across threads

Compile a pure Lua function once and invoke it concurrently from any thread without locks:

```rust
use cit_lua::LuaFunction;

let sum = LuaFunction::compile(r#"
    return function(n, bias)
        local s = 0
        for i = 1, n do s = s + i end
        return s + bias
    end
"#).unwrap();

let worker = sum.clone();
let out = std::thread::spawn(move || worker.call::<i64>((100, 7)).unwrap())
    .join()
    .unwrap();
assert_eq!(out, 5057);
```

### 4. Transform byte buffers in place

For binary protocols, packet filters, and fuzzers, `compile_lua` compiles `function(buf, max_size)` scripts with built-in `cit.*` helpers (endian reads/packs, `patch`/`splice`, `crc32`/`adler32`, bitstreams, zlib/deflate, lexing, and weighted grammars):

```rust
use cit_lua::lua::compile_lua;

let transform = compile_lua(r#"
    return function(buf, max_size)
        if #buf < 4 then return buf end
        local v = cit.u32_le(buf, 1)
        return cit.patch(buf, 1, cit.pack_u32_le(v ~ 0xdeadbeef))
    end
"#).unwrap();

let mut buf = vec![0x01, 0x02, 0x03, 0x04];
let mut seed = 42_u64;
transform.mutate_vec_in_place(&mut buf, 4096, &mut seed, 50_000, &[]).unwrap();
assert_eq!(buf, (0x04030201_u32 ^ 0xdeadbeef).to_le_bytes());
```

## Coming from `mlua`

| `mlua` | `cit-lua` |
| :--- | :--- |
| `Lua::new()` | `Lua::new()` or `Lua::with_config(cfg)` |
| `lua.globals().set` / `.get` | `lua.set` / `lua.get` |
| `lua.load(src).exec()` / `.eval()` | `lua.exec(src)` / `lua.eval(src)` |
| `func.call(args)` | `lua.call("fn_name", args)` or `LuaFunction::call` |
| `lua.create_function(...)` | `lua.register_fn` / `register_try_fn` / `register_module_fn` |
| `require("mod")` | `lua.add_module("mod", src)` or `lua.set_module_dir(dir)` |
| `lua_sethook` instruction limit | `LuaConfig::default().with_fuel(...)` or `call_with_fuel` |

## Compatibility & limits

`cit-lua` implements the Lua 5.4 language and standard libraries (`string`, `table`, `utf8`, `math`, `bit32`, `coroutine`, `package`, `debug`, `os`, and opt-in `io`), including metatables, `__gc` finalizers, weak tables, closures, `_ENV`, proper tail calls, `<const>`/`<close>`, `goto`, and binary chunks.

Differences from PUC-Rio C Lua:

- **No C shared-library modules or shell execution**: `package.loadlib`, `io.popen`, `os.execute`, and `os.exit` are never exposed.
- **Bounded recursion & memory**: Non-tail call depth is capped at 512 frames (tail calls use constant space), and per-VM memory/string sizes are bounded.
- **Platforms**: 64-bit `x86_64`, `aarch64`, `riscv64`, and `s390x` (Linux, macOS, Windows, Android, BSDs, illumos/Solaris) and `wasm32` (stackful `coroutine.*` requires the `jit` feature on `x86_64`, `aarch64`, or `riscv64`).

## Performance

Across 7 general pure-Lua workloads (`x86_64` Linux, geometric mean), `cit-lua` is **11.4x** faster than PUC-Rio Lua 5.4 and **2.51x** faster than LuaJIT 2.1 (winning 5/7). On `wasm32` in Node.js, the Wasm JIT is **50.6x** faster than the interpreter fallback (**1.14x** of native speed).

Full tables: [docs/BENCHMARKS.md](https://github.com/domenukk/cit/blob/main/docs/BENCHMARKS.md) · API docs: [docs.rs/cit-lua](https://docs.rs/cit-lua)

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
