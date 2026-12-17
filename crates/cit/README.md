# cit

Low-level building blocks for JIT compilers, language VMs, and binary translators in Rust.

`cit` handles the platform plumbing a JIT needs: allocating executable code memory safely (W^X — pages are never writable and executable at the same time), caching compiled code across threads, patching live branches, checking indirect function pointers, and emitting dynamic WebAssembly modules.

Works on 64-bit OSes, WebAssembly, and `#![no_std]` + `alloc` targets. Requires Rust 1.95+.

## Install

```toml
[dependencies]
cit = "0.1"

# For #![no_std] + alloc (kernels, hypervisors, bare metal):
# cit = { version = "0.1", default-features = false }
```

## Quick start

### Publish, cache, and call machine code

```rust
use cit::{CompileCache, ExecutableSlabSlot, find_rwx_mappings, with_compile_stack};

#[cfg(target_arch = "x86_64")]
const RET_42: &[u8] = &[0xb8, 42, 0, 0, 0, 0xc3]; // mov eax, 42; ret
#[cfg(target_arch = "aarch64")]
const RET_42: &[u8] = &[0x40, 0x05, 0x80, 0x52, 0xc0, 0x03, 0x5f, 0xd6]; // mov w0, #42; ret
#[cfg(target_arch = "riscv64")]
const RET_42: &[u8] = &[0x13, 0x05, 0xa0, 0x02, 0x67, 0x80, 0x00, 0x00]; // li a0, 42; ret
#[cfg(target_arch = "s390x")]
const RET_42: &[u8] = &[0xa7, 0x29, 0x00, 0x2a, 0x07, 0xfe]; // lghi %r2, 42; br %r14

// 1. Run compiler passes with guaranteed stack headroom, then cache & publish into a W^X slab:
let cache: CompileCache<u64, ExecutableSlabSlot> = CompileCache::new(64);
let slot = cache
    .get_or_try_compile(0x1234, 1, || {
        let bytes = with_compile_stack(|| RET_42.to_vec());
        ExecutableSlabSlot::new(&bytes)
    })
    .expect("compile and publish");

// 2. Verify zero RWX pages exist and call the compiled function:
assert!(find_rwx_mappings().expect("scan mappings").is_empty());
let entry = slot.resolve_verified().expect("valid JitEntry handle");
let f: extern "C" fn() -> u32 = unsafe { core::mem::transmute(entry) };
assert_eq!(f(), 42);
```

### Build a multi-target language engine

If you are building a language runtime (like `cit-lua` or `cit-js`), implement `cit::frontend::JitFrontend` and wrap it in `JitEngine`. You get native W^X arenas, dynamic WebAssembly JIT compilation, interpreter fallback, and 16-shard singleflight caching behind one interface. See [docs/ADDING_A_LANGUAGE.md](https://github.com/domenukk/cit/blob/main/docs/ADDING_A_LANGUAGE.md) for a complete walkthrough.

## Modules overview

| Module | What it provides |
| :--- | :--- |
| `slab` | Pooled 64 KiB W^X slabs (`JitPageArena`, `ExecutableSlabSlot`), batch allocation, byte caps, and contiguous VA windows |
| `alloc` | Standalone guarded W^X allocations (`MemfdExecAllocator`) |
| `chaining` | Atomic live branch patching, zero-overhead patchable hook sites, and reverse-edge unchaining |
| `pc_map` | Lock-free, signal-safe host-PC lookup table (`HostPcMap`) for fault and deopt handlers |
| `qsbr` | Epoch reclamation (`QsbrDomain`) so live code is only scrubbed/reused after reader threads move on |
| `reloc` | Bounds-checked relocation patchers for `x86_64`, `aarch64`, and `riscv64` |
| `sandbox`, `sandbox64` | 32-bit and 64-bit typed, generation-checked indirect call tables (`CodePointerTable`) |
| `cache` | Sharded singleflight `CompileCache` and fast epoch-synced L1 caches |
| `wasm` | Runtime WebAssembly 2.0 + SIMD128 module builder (`WasmJitModuleBuilder`), arena, and JS bridge (`JS_HOST_BRIDGE_ESM`) |
| `frontend` | High-level `JitFrontend` / `JitEngine` SDK |
| `platform` | `#![no_std]` hooks (`BareMetalExecOps`, optional `BareMetalDualVaOps`) |
| `compile_stack`, `cost_duel`, `simd_tier`, `perf_map` | Stack-overflow guard, online two-arm cost arbitration (`CostDuel`), host SIMD caps, and Linux/Android `perf` symbol maps |

## Platform notes

- **Native OSes**: 64-bit `x86_64`, `aarch64`, `riscv64`, and `s390x` on Linux (glibc and musl), macOS, Windows, Android, BSDs, and illumos/Solaris. (32-bit native CPUs are not supported; Apple Silicon uses `MAP_JIT` without flanking guard pages.)
- **WebAssembly (`wasm32-unknown-unknown`)**:
  1. Link the host Wasm module with `-C link-arg=--export-table -C link-arg=--growable-table`.
  2. Attach `createCitWasmBridge()` from `cit::wasm::JS_HOST_BRIDGE_ESM` on the JS side.
  3. Call `cit::wasm::install_extern_c_wasm_compiler()` in Rust. On `wasm32-wasip1` or under strict CSP without `'wasm-unsafe-eval'`, `is_wasm_jit_available()` returns `false` cleanly.
- **Bare metal (`#![no_std]`)**: Compile with `default-features = false` and register your page allocator once via `cit::register_bare_metal_exec_ops`.
- **Stack unwinding**: `cit` does not register DWARF `.eh_frame` or Windows `.pdata` unwind tables; catch panics/exceptions before crossing JIT frames unless you register unwind info externally.

See [docs.rs/cit](https://docs.rs/cit) for API documentation, and [ARCHITECTURE.md](https://github.com/domenukk/cit/blob/main/ARCHITECTURE.md) / [SECURITY.md](https://github.com/domenukk/cit/blob/main/SECURITY.md) for design details.

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
