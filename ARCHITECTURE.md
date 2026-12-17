# Architecture

## Overview

`cit` is a three-crate JIT compiler workspace providing shared W^X/CFI/cache/relocation runtime primitives, dynamic WebAssembly 2.0 + SIMD128 JIT infrastructure (`cit::wasm`), and a pluggable multi-target language frontend SDK (`cit::frontend`), a sandboxed pure-Rust Lua 5.4 runtime with two-tier native Cranelift + dynamic WebAssembly 2.0 JIT and portable IR interpreter fallback (`cit-lua`), and a multi-tier native + WebAssembly 2.0 (`v128` SIMD128) JIT compiler for the Boa JavaScript engine (`cit-js`). All three crates target 64-bit `x86_64`, `aarch64`, `riscv64`, and `s390x` across Linux (glibc and static musl), Android, FreeBSD, OpenBSD/NetBSD/DragonFly, illumos/Solaris, macOS, and Windows, plus WebAssembly (`wasm32-unknown-unknown` and `wasm32-wasip1`) (Rust 1.95+ for `cit`, Rust 1.97+ for `cit-lua` / `cit-js`). Every tier is verified against two release invariants: memory/semantic safety (W^X executable pages, forward-edge CFI handles, linear proof witness tokens, fail-closed deoptimization, and differential parity against reference interpreters) and predictable native and Wasm throughput.

## Workspace Layout

```text
cit/
├── .github/workflows/ci.yml          # Multi-OS/arch CI, Clippy, Rustdoc, Miri & publish dry-run
├── crates/
│   ├── cit/                          # Shared W^X runtime, BT chaining/PC-map/QSBR, Wasm JIT, frontend SDK
│   │   ├── src/
│   │   │   ├── lib.rs                # Crate root and public re-exports
│   │   │   ├── slab/                 # JitPageArena (Hot/Cold, VA window), ExecutableSlabSlot & AtomicU64 CPT
│   │   │   ├── chaining/             # Atomic XMC/CMODX live branch patching, ChainTargetTable & ReverseChainList
│   │   │   ├── pc_map/               # Lock-free async-signal-safe HostPcMap & exact-PC RecoverySite table
│   │   │   ├── qsbr.rs               # Quiescent-State-Based Reclamation (QsbrDomain) for safe code retirement
│   │   │   ├── alloc/                # MemfdExecAllocator & AllocError — standalone W^X publisher
│   │   │   ├── wasm/                 # WasmJitModuleBuilder, WasmJitArena/Slot, JS_HOST_BRIDGE_ESM
│   │   │   ├── frontend/             # Pluggable JitFrontend / JitEngine multi-target SDK & RSS probe
│   │   │   ├── reloc.rs              # Pure-Rust x86_64 / aarch64 / riscv64 relocation patchers
│   │   │   ├── perf_map.rs           # Linux / Android perf-<pid>.map symbol writer
│   │   │   ├── cache/                # Byte-budgeted 16-shard CompileCache, DynamicL1Cache & DirectMappedCache
│   │   │   ├── sandbox.rs            # 32-bit CodePointerTable (CPT), FunctionKind CFI, RWX scanner
│   │   │   ├── sandbox64.rs          # 64-bit ABA-immune CodePointerTable64 (28-bit gen + FIFO free queue)
│   │   │   ├── simd_tier.rs          # Host SIMD capability detection, TierToken & scoped TierCapGuard
│   │   │   ├── compile_stack.rs      # Stack headroom guard (with_compile_stack via stacker)
│   │   │   ├── cost_duel/            # Online two-arm CostDuel & StickyLog2Band / StickyRatioBand classifiers
│   │   │   ├── platform.rs           # #![no_std] BareMetalExecOps / BareMetalDualVaOps & PageProt contract
│   │   │   ├── sync.rs               # Unified std (parking_lot) & no_std spin sync + hashbrown/FxHash
│   │   │   └── ffi/                  # Unified SyncCoreError/Outcome + std_os (POSIX/Win32) & nostd_os bridges
│   │   ├── benches/
│   │   │   └── cit_bench.rs          # Criterion W^X slab, memfd, CPT, cache, stack & CostDuel
│   │   └── Cargo.toml
│   ├── cit-lua/                      # Pure-Rust Lua 5.4 runtime + native/Wasm JIT + IR fallback
│   │   ├── src/
│   │   │   ├── lib.rs                # Public Lua VM, LuaFunction, LuaTable, host & mutator APIs
│   │   │   ├── lua/                  # Stateful Lua VM (gc, func), LuaTable, convert, host & shrink
│   │   │   └── mutator_jit/          # Tier-A/B Cranelift + Wasm 2.0 JIT, general::interp fallback
│   │   ├── benches/
│   │   │   └── lua_bench.rs          # Criterion compile, Tier-A/B, VM, concat, stream & grammar
│   │   ├── tests/                    # Tier-A, Tier-B, host registry, doc & differential suites
│   │   └── Cargo.toml
│   └── cit-js/                       # Multi-tier native + Wasm 2.0 SIMD128 JS JIT for Boa
│       ├── src/
│       │   ├── lib.rs                # Crate root & BoaJitEngine re-exports
│       │   ├── main.rs               # CLI: `cit-js -e`, `cit-js diff`, `cit-js run`
│       │   ├── engine/               # BoaJitEngine: live boa_engine::Context + per-fn JIT
│       │   ├── differential/         # Interpreter vs. JIT differential harness
│       │   ├── smt.rs                # Runtime-dlopen libz3 FFI (feature: `smt`)
│       │   ├── value/                # JitValue (#[repr(C)]), NormValue, shapes, nursery GC
│       │   ├── sandbox/              # Forward-edge CFI & W^X verification (re-exports cit::sandbox)
│       │   └── jit/                  # SSA IR, ir_lower, opt, simd_opt, verifier, tiering, native & Wasm backends
│       ├── ops/                      # Declarative `.ops` SSOT specifications & QEMU runner
│       ├── stencils/                 # Verified x86_64 and aarch64 copy-and-patch manifests
│       ├── benches/                  # Criterion micro-benchmarks & 20-workload JS suite
│       ├── tests/                    # Differential, E2E, TCO, perf, parity, and security suites
│       ├── build.rs                  # `.ops` + stencil manifest code generator
│       └── Cargo.toml
├── docs/
│   ├── BENCHMARKS.md                 # Cross-engine native & WebAssembly benchmark report
│   ├── BENCHMARKING_AND_OPTIMIZATION.md # Benchmarking, IR/VCode profiling, and opt guide
│   ├── ADDING_A_LANGUAGE.md          # End-to-end guide to building a new `cit-<lang>` JIT
│   └── RELEASING.md                  # Ordered `crates.io` publish & tagging playbook
├── scripts/
│   ├── bench_honest.py               # Reproducible cross-engine native & Wasm benchmark runner
│   ├── bench_honest_workloads.py     # Shared JS & Lua workload definitions for `bench_honest.py`
│   ├── lint_hygiene.py               # Workspace hygiene, <1,200-line, and Markdown link gate
│   └── test_wasm_e2e.py              # Live Node.js (V8) Wasm-in-Wasm E2E & benchmark harness
├── Cargo.toml
├── CHANGELOG.md
├── README.md
├── ARCHITECTURE.md
└── SECURITY.md
```

## Lua 5.4 JIT Pipeline (`cit-lua`)

```text
  Lua 5.4 source (+ optional require() module map/dir)
       │
       ▼
  Sharded Singleflight Compile Cache (Blake3 key)
       │ (cache miss under with_compile_stack)
       ▼
  lua_parser::parse_lua_mutator_chunk_parts() + dead-function pruning
       │
       ├──► Tier A (LuaMutatorLowerer → range_analysis → Cranelift SSA / Wasm 2.0)
       │      Unboxed i64 registers, zero-copy in-place slice mutation,
       │      branchless floor-div/mod, SIMD byte-class scan, zero heap allocs
       │
       └──► Tier B (general::lower → general::opt → Cranelift / Wasm 2.0 / general::interp)
              Full Lua 5.4 (tables, metatables, closures, persistent preamble
              _ENV & upvalues, coroutines on native, pcall/xpcall, patterns,
              string.pack, utf8, bit32, <const>/<close>, goto), inline shape ICs,
              stream_codecs (bw_*, br_*, w_begin_chunk, zlib/deflate), and
              grammar_codecs (pick, lex, extract_idents, grammar_expand)
       │
       ▼
  ExecutableSlabSlot (native W^X slab) / WasmJitSlot (wasm32 table) / GeneralIrProgram (fallback)
```

## JavaScript JIT Pipeline (`cit-js`)

```text
  JavaScript source
       │
       ▼
  boa_parser ──► boa_ast::Script ──► ir_lower (IrFunction SSA + callee map)
       │
       ├──► opt::tco::fuse_tail_calls()                 (O(1) self & mutual TCO)
       ├──► opt::optimize_function_with_callees()       (CFG, CSE, SRA, LICM, SIMD)
       ├──► verifier::discharge_overflow_obligations()  (Interval + optional Z3)
       └──► verifier::discharge_bounds_obligations()    (Interval + optional Z3)
       │
       ▼
  CodegenBackend::emit()
       ├─ Tier 1 (default 100 calls):  x86_64 / aarch64 copy-and-patch stencils (Unix)
       └─ Tier 2 (default 1000 calls): Cranelift SSA (native) / Wasm 2.0 + v128 SIMD128 (wasm32)
       │
       ▼
  W^X publication (MemfdExecAllocator / JitPageArena) or WasmJitArena + CodePointerTable
       │
       ▼
  TieringRuntime::run() with fail-closed bailout to Tier 0 (Boa interpreter)
```

## Core Safety Design

1. **Declarative `.ops` single source of truth**: Each `cit-js` IR opcode is specified once in `crates/cit-js/ops/*.ops`; `build.rs` emits the `OpCode` enum, reference evaluator (`eval_ref`), SMT-LIB2 encoding (`smt_term`), effect lattice (`effect_of`), and stencil hole table.
2. **Linear proof witness tokens**: `NoOverflow`, `InBounds`, and `ShapeGuard` are `!Copy + !Clone` values minted exclusively by discharged proofs or runtime guard nodes and invalidated whenever `mem_epoch` advances across `WritesMem`/`MayGC` ops.
3. **Strict W^X and forward-edge CFI**: `JitPageArena` and `MemfdExecAllocator` maintain disjoint writable and executable views (per-thread `MAP_JIT` protection on Apple Silicon; `RW -> RX` `mprotect` on Intel macOS), flank code regions with `PROT_NONE` / `PAGE_NOACCESS` guard pages where the OS permits, fill unused bytes with trap instructions, and register entries in `CodePointerTable` with 4-bit `FunctionKind` tags and 8-bit ABA generation counters. On `wasm32`, `WasmJitArena` delegates machine-code publication to the host Wasm engine's W^X pipeline while enforcing the same `CodePointerTable` kind/generation checks and fail-closed `null` slot revocation on drop.
4. **Deterministic resource bounds**: `cit-lua` enforces per-call instruction fuel, bounded non-tail call depth (`MAX_LUA_CALL_DEPTH = 512`, with $O(1)$ proper tail calls), bounded arena budgets (`1,048,576` items / `64 MiB` string default for `Lua` VMs; `65,536` per call for standalone buffer mutators) with adaptive mark-compact GC, bounded grammar/lexer expansion (`2,048` steps, `64 KiB` output), and hermetic default host I/O isolation (`LuaIoPolicy::Sandboxed`, with opt-in `Memory`/`ScopedDir`).

## Build, Verification, and Benchmark Commands

```bash
python3 -B scripts/lint_hygiene.py
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings -D clippy::too-many-lines
just lint-wasm
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --all-features

cargo test --workspace
cargo test --workspace --lib --release
cargo test -p cit-js --features smt,lua-mutator --lib --release
# With libz3 installed on host: cargo test -p cit-js --features smt,lua-mutator
cargo test -p cit-js --no-default-features --lib --release
cargo test -p cit-js --features slh --lib --release
cargo test -p cit-lua --test differential_fuzz --release
cargo test -p cit-js --test perf --release
just test-wasm

cargo bench -p cit --bench cit_bench
cargo bench -p cit-lua --bench lua_bench
cargo bench -p cit-js --bench jit_bench
cargo run --release -p cit-js --features dev-bins --bin run_benchmark_suite
```
