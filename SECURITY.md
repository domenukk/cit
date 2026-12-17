# Security Model

`cit`, `cit-lua`, and `cit-js` are designed to compile and execute untrusted Lua 5.4 and JavaScript inputs safely. This document describes the threat model, defense-in-depth layers, and fail-closed invariants upheld across all supported platforms and feature combinations (including `--no-default-features`).

## Threat Model

| Threat                                          | Primary Defense                                                              | Secondary Defense                                                   |
| :---------------------------------------------- | :--------------------------------------------------------------------------- | :------------------------------------------------------------------ |
| Code modification via writable executable pages | Strict W^X (`JitPageArena`, `MemfdExecAllocator` — never `RWX`)              | Contiguous `PROT_NONE` guard pages, trap-byte padding               |
| Gadget injection via JIT constant spray         | Constant blinding (per-process OS-entropy XOR mask)                          | Guard pages, architectural I-cache barriers                         |
| Type-confused or stale indirect code calls      | `CodePointerTable` (`4`-bit `FunctionKind` + `8`-bit ABA generation)         | Out-of-heap pointer storage, revocation on drop                     |
| Speculative bounds bypass (Spectre v1)          | Opt-in `slh` index masking (in-process); OS process isolation by caller      | Retained runtime bounds checks on unproven accesses                 |
| Out-of-bounds heap or slice access              | Linear, epoch-bound witness tokens (`InBounds`, `ShapeGuard`)                | Retained runtime bounds checks on unproven accesses                 |
| Unsound overflow-guard elision                  | Exact interval analysis or Z3 `Unsat` required (`NoOverflow`)                | Fail-closed retention on `Sat`, `Unknown`, timeout, or missing Z3   |
| Compiler stack exhaustion or runaway execution  | `with_compile_stack` (`512 KiB` red zone / `16 MiB` segment) + per-call fuel | AST/expression node budgets, call-depth/arena caps, deopt blocklist |

### Attacker Capabilities

An attacker supplies arbitrary Lua 5.4 or JavaScript source and input buffers and may:

1. Craft numeric/string literals or deeply nested expressions to probe lowering, constant pools, and register allocation.
2. Trigger tier promotion, polymorphic inline-cache transitions, metamethods, coroutines, or garbage collection.
3. Observe execution latency and cache side effects.
4. Attempt integer overflow, out-of-bounds indexing, use-after-revoke of code handles, or unbounded recursion/allocation.

### Out of Scope

- Host OS kernel or hypervisor memory-management vulnerabilities.
- Compromised build toolchains, dependencies, or physical fault injection.

## Defense Layers

### 1. Multi-Platform W^X Allocator, Slab Arena, and Live Branch Chaining (`crates/cit/src/{alloc/mod.rs,slab/mod.rs,slab/os_map.rs,slab/va_window.rs,chaining/mod.rs,chaining/xmc_int3.rs,platform.rs,ffi/}`)

- **Linux, Android, and FreeBSD**: Anonymous shared objects (`memfd_create`, probing Linux 6.3+ `MFD_EXEC` with fallback) are mapped at two separate virtual addresses: a permanent `PROT_READ | PROT_EXEC` view placed via `MAP_FIXED` between two contiguous `PROT_NONE` guard pages (`[PROT_NONE | RX | PROT_NONE]`), and a non-executable staging view unmapped before publish (`MemfdExecAllocator`) or managed by `JitPageArena` under `WxPatchMode::StrictSeal` (the default: held `PROT_NONE` at rest and toggled `PROT_READ | PROT_WRITE` strictly under the slab mutex) or opt-in `WxPatchMode::PersistentRw` (retains the disjoint non-executable `PROT_READ | PROT_WRITE` view alongside the `PROT_READ | PROT_EXEC` view for low-latency binary-translation emission and live branch patching without ever creating a combined `RWX` mapping).
- **Windows (`x86_64` and `aarch64`)**: Anonymous pagefile-backed sections (`CreateFileMappingW`) are mapped into disjoint `PAGE_EXECUTE_READ` (`[PAGE_NOACCESS | RX | PAGE_NOACCESS]`) and `PAGE_NOACCESS`-at-rest (`StrictSeal`) or persistent non-executable `PAGE_READWRITE` (`PersistentRw`) `FILE_MAP_WRITE` views (`JitPageArena`), or committed `PAGE_READWRITE` -> `PAGE_EXECUTE_READ` inside a `[PAGE_NOACCESS | RX | PAGE_NOACCESS]` `VirtualAlloc` reservation (`MemfdExecAllocator`), followed by `FlushInstructionCache`.
- **macOS, OpenBSD, NetBSD, DragonFly, illumos, and Solaris**: Apple Silicon (`aarch64-apple-darwin`) allocates standalone `MAP_JIT` regions (without `MAP_FIXED`, which XNU forbids) using per-thread `pthread_jit_write_protect_np` toggling and explicit `sys_icache_invalidate`. Intel macOS (`x86_64-apple-darwin`) and OpenBSD/NetBSD/DragonFly/illumos/Solaris use strict W^X (`PROT_READ | PROT_WRITE` -> `mprotect(PROT_READ | PROT_EXEC)`) flanked by `PROT_NONE` guard pages.
- **Trap scrubbing, live branch chaining, and cache coherency**: Unallocated slab padding and freed slots are filled with architectural trap instructions (`0xCC` `INT3` on `x86_64`, `0x00000000` `UDF #0` / `0xD4200000` `BRK #0` on `aarch64`, `0x00100073` `EBREAK` on `riscv64`, `0x0000` illegal trap on `s390x`), including unwind-safe scrubbing if a relocation callback returns `Err` or panics. Publication runs `CTR_EL0`-aware dual-VA D/I-cache maintenance on `aarch64`, `SYS_riscv_flush_icache` + `fence.i` on `riscv64`, and `bcr 14, 0` on `s390x`. Live cross-block branch chaining (`cit::chaining`) patches 4-byte-aligned `x86_64` `rel32` displacements and `aarch64` `B`/`BL` instructions atomically (`AtomicU32::store(Release)` on the RW view), broadcasts cross-core instruction synchronization (`cit::ffi::sync_core_all_threads` / `sync_core_if_multi_worker`, invoking `membarrier(MEMBARRIER_CMD_PRIVATE_EXPEDITED_SYNC_CORE)` on Linux/Android), and pairs `ChainTargetTable` with `ReverseChainList::unchain_and_retire` (which revokes the target handle before restoring incoming branches to slow-path trampolines and permanently quarantines the slot if any caller patch fails). `cit::find_rwx_mappings()` audits `/proc/self/maps` on Linux/Android to confirm zero `rwx` or `-wx` mappings.
- **WebAssembly (`wasm32-unknown-unknown` & `wasm32-wasip1`)**: Dynamically emitted `.wasm` modules share only linear `memory`, `__indirect_function_table`, and explicitly bound host helper imports — machine-code emission and W^X enforcement are delegated to the host WebAssembly runtime (V8, SpiderMonkey, JavaScriptCore, or Wasmtime), while `WasmJitArena` enforces byte budgets, 4-bit `FunctionKind` + 8-bit ABA generation `CodePointerTable` checks, and immediate fail-closed `null` slot revocation (causing WebAssembly `call_indirect` to trap on any stale slot access) plus slot recycling on drop. Under strict CSP (no `'wasm-unsafe-eval'`) or standalone `wasm32-wasip1`, `cit-lua` and `cit-js` fall back cleanly to their portable IR / Boa Tier 0 interpreters without emitting executable code.

### 2. Forward-Edge CFI, ABA Protection, Epoch Caches, and QSBR Code Retirement (`crates/cit/src/{sandbox.rs,sandbox64.rs,cache/dynamic_l1.rs,pc_map/mod.rs,qsbr.rs,simd_tier.rs,cost_duel/bands.rs,slab/backing.rs}`)

Executable entry addresses are stored in `CodePointerTable` (or `CodePointerTable64` for high-churn binary-translation arenas requiring a 28-bit generation counter — `268,435,455` revocations per FIFO-recycled slot) rather than inline in language heap objects. Callers hold 32-bit `CodePointerHandle` (or 64-bit `CodePointerHandle64`) values packing a table index, an 8-bit or 28-bit generation counter incremented on revocation (permanently retiring exhausted indices instead of wrapping), and a 4-bit `FunctionKind` (`JitEntry`, `RuntimeHelper`, `IcHandler`, `TierVariant`, `OsrEntry`, `ClosureEntry`, `HostTrampoline`, plus `FunctionKind::user(0..=7)`). `get_code_ptr_typed` rejects out-of-bounds indices, revoked generations, and mismatched function kinds. Pooled slabs mirror each registered/revoked entry into a tear-free single-`AtomicU64` side table (`SlabBacking::fast_cpt` packing `(offset >> 6, raw_handle)`) so `ExecutableSlabSlot::resolve_verified()` validates handle bits and reconstructs code pointers atomically without mutex contention while failing closed immediately upon revocation. Thread-local dispatch caches (`DynamicL1Cache`) validate a global atomic invalidation epoch on every lookup so self-modifying guest writes or bulk flushes invalidate all thread-local entries in $O(1)$, multi-threaded executors (`QsbrDomain`) gate trap-scrubbing and slot reuse behind epoch safepoints, `HostPcMap` resolves trap/recovery sites via lock-free `Acquire` snapshots so signal handlers never contend on locks, `SimdTier` gates vector backends behind non-forgeable `TierToken` capabilities (with `scoped_tier_cap` for deterministic downgrade testing), and `StickyLog2Band` / `StickyRatioBand` prevent adversarial tier-oscillation thrashing.

### 3. Linear Witness Tokens and Runtime Shape Guards (`crates/cit-js/src/jit/ir/witness.rs`)

Elided-guard and typed-heap IR nodes in `cit-js` consume `!Copy + !Clone` tokens (`InBounds`, `ShapeGuard`, `NoOverflow`) constructible only by `pub(crate)` verifier and guard builders, and monomorphic vs. polymorphic property metadata is represented via an exhaustive `FieldMeta::{Mono, Poly}` enum so polymorphic inline-cache sites never omit runtime shape dispatch across any of the 4 backends (`x86_64`, `aarch64`, Cranelift, WebAssembly). Unproven `Load`, `Store`, `LoadRaw`, and `StoreRaw` operations emit fail-closed runtime `ObjHeader::shape_id` and bounds checks across both Tier 1 (`x86_64` / `aarch64`) and Tier 2 (Cranelift / WebAssembly), preventing cross-width `Array` / `TypedArray` confusion, while `MAX_LIVE_NATIVE_BYTES` (`256 MiB`) and `MAX_CNP_STACK_FRAME_BYTES` (`128 KiB`) bound native heap and baseline frame growth. Any `WritesMem` or `MayGC` op increments `mem_epoch`, preventing reuse of stale proofs across mutations.

### 4. Constant Blinding and Speculative Load Hardening (`crates/cit-js/src/jit/{constant_blinding,slh}.rs`)

- `constant-blinding` (enabled by default): Masks attacker-controlled immediate constants in Tier 1 stencils with a per-process key derived from OS entropy and unblinds them in registers at execution time.
- `slh` (opt-in feature): Retains array bounds checks and masks runtime indices to `0` on mis-speculated out-of-bounds paths.

### 5. Sandboxed Lua 5.4 Execution (`crates/cit-lua`)

- Under the default `LuaIoPolicy::Sandboxed`, ambient host filesystem/environment globals (`io.*`, `loadfile`, `dofile`, `os.getenv`, `os.remove`, `os.rename`, `os.tmpname`) are absent (`nil`), and process/C-module escape hatches (`io.popen`, `os.execute`, `os.exit`, `package.loadlib`) are never exposed under any policy. Callers may explicitly opt into `LuaIoPolicy::Memory` (in-memory VFS) or `LuaIoPolicy::ScopedDir` (single-root, symlink-checked directory confinement with `O_NOFOLLOW`). Safe pure-Rust `os.*`, `debug.*`, `package.*`, `load`, `string.dump`, and `collectgarbage` are available inside the sandbox with structural/builtin-allowlist validation for binary chunks (`__cit.*` except the 4 pure ISO Lua 5.4 lowering ops `__cit.{tbc_mark,save_rets,restore_rets,ipairs_aux}`, `luafl.*`, `cit.*`, and `boajit.*` rejected; capability builtins blocked under custom `_ENV`). `require` resolves strictly against caller-supplied module maps or symlink-checked `module_dir` directories (`<= 256 KiB` per module, `<= 1 MiB` expanded source) with path-escape rejection.
- Compilation bounds single-expression expansion (`MAX_TIER_A_EXPR_NODES = 2,048`), compile-time constant string folding (`MAX_TIER_A_CONST_STR_BYTES = 65,536`), upfront Tier-A/Tier-B IR verification, and runs inside `with_compile_stack`.
- Runtime execution enforces signaling- and quiet-NaN payload canonicalization (`NAN_PAYLOAD_ABS_MASK`, preventing `DynVal` tag forgery across native and WebAssembly `f64` boxing), deterministic backedge/call fuel (including inside `__gc` finalizers), bounded call depth (`MAX_LUA_CALL_DEPTH = 512`, with $O(1)$ proper tail calls), bounded grammar AST nesting (`32`) and atom expansion steps (`2,048`), bounded arena budgets (`DEFAULT_VM_MAX_ARENA_ITEMS = 1,048,576` and `DEFAULT_VM_MAX_STRING_BYTES = 64 MiB` for `Lua` VMs; `MAX_ARENA_ITEMS = 65,536` per call for standalone buffer mutators) with adaptive mark-compact GC (`Lua::gc` / `collectgarbage`), bounded `print(...)` and `warn(...)` capture buffers (`LuaConfig::max_output_bytes`) plus VFS memory/open-file caps (`64 MiB` including write buffers, `1,024` open files, `4,096`-byte path cap), Cranelift stack probing, lazily-allocated guard-page-backed coroutine fiber stacks (`4 MiB` demand-paged on Unix via `mmap`/`mprotect`, `2 MiB` on Windows via `VirtualAlloc` + `NT_TIB` bounds) backed by a heap-pinned VM context safe across `Lua` calls and `Send` thread moves, descriptor pointer re-synchronization across nested host/coroutine re-entries, `catch_unwind`-isolated fuel-charged custom Rust host callbacks (`LuaHostRegistry` / `Lua::register_*` with `TBL_FLAG_READONLY` sealed module tables), and Lua 5.4 runtime type/range checks.
- Multi-tenant Spectre v1 note: `cit-js` provides opt-in in-process `slh` index masking; callers isolating untrusted cross-tenant secrets against microarchitectural side channels should run separate OS processes.

## Verification Commands

```bash
python3 -B scripts/lint_hygiene.py
cargo clippy --workspace --all-targets --all-features -- -D warnings -D clippy::too-many-lines
cargo test --workspace
cargo test --workspace --lib --release
cargo test -p cit-js --features smt,lua-mutator --lib --release
# With libz3 installed on host: cargo test -p cit-js --features smt,lua-mutator
cargo test -p cit-js --no-default-features --lib --release
cargo test -p cit-js --features slh --lib --release
just lint-wasm
just test-wasm
```
