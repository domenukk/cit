# Benchmarking and Optimizing `cit`

Practical guide to measuring, profiling, and optimizing `cit`, `cit-lua`, and `cit-js`.

---

## 1. Benchmark Suites

Run benchmarks on a quiet machine with `release` / `bench` profiles (`opt-level = 3`, per-crate `codegen-units = 1` configured in [Cargo.toml](../Cargo.toml)):

| Suite                                | Command                                                                                                                             | What It Measures                                                                                                                                                                                                                             |
| :----------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **`cit` primitives**                 | `cargo bench -p cit --bench cit_bench`                                                                                              | W^X slab single/batch publish, guarded `memfd`, 32/64-bit CPT CFI, `DynamicL1Cache` / `CompileCache`, `HostPcMap`, `ChainTargetTable`, `QsbrDomain`, `CostDuel` / `StickyLog2Band`, `SimdTier`                                               |
| **`cit-lua` Criterion**              | `cargo bench -p cit-lua --bench lua_bench`                                                                                          | Cold compile (Tier A / Tier B), warm cache hit, Tier A vs Tier B on identical scripts, numeric/table/closure/BitWriter/grammar kernels                                                                                                       |
| **`cit-lua` hot kernels**            | `cargo test --release -p cit-lua --test jit_profile_and_disasm_test benchmark_tier_a_and_tier_b_hot_kernels_summary -- --nocapture` | Per-kernel `p50`/`p95` nanoseconds, selected tier, Cranelift instruction count, and host-helper call sites                                                                                                                                   |
| **`cit-js` Criterion**               | `cargo bench -p cit-js --bench jit_bench`                                                                                           | End-to-end `run_jit` vs Boa interpreter, steady-state Tier 1 (copy-and-patch) vs Tier 2 (Cranelift), and Tier-2 SIMD / cache micro-benchmarks                                                                                                |
| **`cit-js` 20-script suite**         | `cargo run --release -p cit-js --features dev-bins --bin run_benchmark_suite`                                                       | Thread CPU time (`CLOCK_THREAD_CPUTIME_ID`) across 20 closed-world kernel workloads (`01_matrix_mul.js` .. `20_json_serialization.js`) vs persistent Boa `Context` and warm Node.js V8                                                       |
| **`cit-js` subsystem bench**         | `cargo run --release -p cit-js --features dev-bins,lua-mutator --bin profile_bench`                                                 | Isolated CPT, NaN-boxing, JS Tier-2, and Lua Tier-A micro-benchmarks                                                                                                                                                                         |
| **Honest cross-engine & Wasm suite** | `just bench-honest` (`python3 -B scripts/bench_honest.py`, `--quick`, `--suite js\|lua`)                                            | Verified end-to-end runtime-opaque comparison: `cit-js` vs. upstream Boa 0.22 & Node.js V8 (Native & Wasm), `cit-lua` vs. LuaJIT 2.1 & PUC-Rio Lua 5.4 C (Native), and Wasm vs. Native for both engines (see [BENCHMARKS.md](BENCHMARKS.md)) |
| **Live WebAssembly JIT E2E**         | `just test-wasm` (`python3 -B scripts/test_wasm_e2e.py`)                                                                            | Live Node.js (V8) Wasm-in-Wasm E2E tests and steady-state speedups (`cit-lua` Wasm JIT vs. IR interpreter; `cit-js` structured CFG + `v128` SIMD128 Wasm JIT vs. Boa-in-Wasm)                                                                |

For fast iterative A/B checks with Criterion, pass a filter and shorter sampling window:

```bash
# Save a baseline before your change:
cargo bench -p cit-lua --bench lua_bench -- --save-baseline before --warm-up-time 0.5 --measurement-time 1.0

# Compare after your change:
cargo bench -p cit-lua --bench lua_bench -- --baseline before --warm-up-time 0.5 --measurement-time 1.0
```

To write `run_benchmark_suite`'s Markdown report to a scratch path without dirtying the checkout:

```bash
CIT_BENCHMARK_REPORT_PATH=/tmp/js_bench.md cargo run --release -p cit-js --features dev-bins --bin run_benchmark_suite
```

### Honest Measurement Rules

1. **Measure thread CPU time (`CLOCK_THREAD_CPUTIME_ID`)** for cross-engine comparisons so OS scheduling jitter does not skew ratios.
2. **Pre-parse and warm reference engines**: reuse a single `boa_engine::Context` + pre-parsed `Script` for Boa, and warm V8 for 5,000 iterations before timing.
3. **Never fold benchmark timing loops at compile time**: outer benchmark loops must execute every iteration at runtime; keep optimizations 100% general and workload-agnostic.

---

## 2. Inspecting IR, Codegen, and Tier Fallbacks

### `cit-lua` Compilation & VCode Profiling

- **Phase timings (`parse_ns`, `lower_and_opt_ns`, `codegen_and_wx_ns`)**:
  ```rust
  let (compiled, profile) = cit_lua::lua::compile_lua_profiled(src)?;
  eprintln!("tier={:?} profile={profile:?}", cit_lua::lua::selected_tier(&compiled));
  ```
- **Disassembly, helper call sites, and Tier-A fallback reason**:
  `cit_lua::mutator_jit::jit_profile::capture_jit_profile` records Cranelift VCode, symbolized runtime helper calls, Tier-A -> Tier-B fallback reason strings, and `GeneralHostArena` table/string high-water marks (see [jit_profile_and_disasm_test.rs](../crates/cit-lua/tests/jit_profile_and_disasm_test.rs)).

### `cit-js` SSA IR, Proof Flags, and Deopt Tracing

- **Dump pre- and post-optimization SSA IR and proof flags**:
  ```bash
  cargo run --release -p cit-js --features dev-bins --bin debug_lowering -- \
    crates/cit-js/benches/js_suite/07_hash_map.js
  ```
  Each instruction prints `(bp, sp, tp, np, of, ne)`:
  - `bp`: array bounds proven (`InBounds`)
  - `sp`: object/array `ShapeId` proven (`ShapeGuard`)
  - `tp`: slot `ValueTag` proven (skips runtime tag guard)
  - `np`: receiver proven non-null
  - `of`: signed `i32` arithmetic proven overflow-free (`NoOverflow`)
  - `ne`: allocation proven non-escaping (eligible for stack allocation / DSE)
- **Trace capability misses and runtime bailouts**:
  ```bash
  CIT_DEBUG_DEOPT=1 cargo run --release -p cit-js --bin cit-js -- path/to/script.js
  ```

---

## 3. Where to Implement Optimizations

| Bottleneck                                          | Where to Look                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | Key Invariant                                                                                                                                                                                             |
| :-------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| W^X publish / multi-fn compile & reclaim syscalls   | [slab/mod.rs](../crates/cit/src/slab/mod.rs), [slab/backing.rs](../crates/cit/src/slab/backing.rs), [cache/mod.rs](../crates/cit/src/cache/mod.rs), [cache/dynamic_l1.rs](../crates/cit/src/cache/dynamic_l1.rs)                                                                                                                                                                                                                                                                                                                                                                                                          | Staging view is `PROT_NONE` at rest under `StrictSeal` (or disjoint non-exec `RW` under `PersistentRw`); dual-VA cache flush runs before seal; lock-free `fast_cpt` mirrors CPT registrations/revocations |
| Binary translation, chaining, PC maps & QSBR        | [chaining/mod.rs](../crates/cit/src/chaining/mod.rs), [pc_map/mod.rs](../crates/cit/src/pc_map/mod.rs), [qsbr.rs](../crates/cit/src/qsbr.rs), [cost_duel/mod.rs](../crates/cit/src/cost_duel/mod.rs), [simd_tier.rs](../crates/cit/src/simd_tier.rs)                                                                                                                                                                                                                                                                                                                                                                      | Revoke CPT handle before unchaining callers; patch 4-byte-aligned branch sites atomically + `sync_core_all_threads`; keep `HostPcMap` trap lookups lock-free                                              |
| Lua Tier-A fallback or bounds checks                | [lua_lower](../crates/cit-lua/src/mutator_jit/lua_lower/mod.rs), [range_analysis.rs](../crates/cit-lua/src/mutator_jit/range_analysis.rs), [codegen](../crates/cit-lua/src/mutator_jit/codegen/mod.rs)                                                                                                                                                                                                                                                                                                                                                                                                                    | Any unproven construct must fail closed to Tier B, never approximate Lua 5.4 semantics                                                                                                                    |
| Lua Tier-B helper call & string/buf overhead        | [inline_ic.rs](../crates/cit-lua/src/mutator_jit/general/codegen_ops/inline_ic.rs), [inline_builtins.rs](../crates/cit-lua/src/mutator_jit/general/codegen_expr/inline_builtins.rs), [buf_inplace.rs](../crates/cit-lua/src/mutator_jit/general/codegen_expr/buf_inplace.rs), [str_builder.rs](../crates/cit-lua/src/mutator_jit/general/codegen/str_builder.rs), [int_ssa.rs](../crates/cit-lua/src/mutator_jit/general/codegen/int_ssa.rs), [float_ssa.rs](../crates/cit-lua/src/mutator_jit/general/codegen/float_ssa.rs), [table_loop_fast](../crates/cit-lua/src/mutator_jit/general/codegen/table_loop_fast/mod.rs) | Unboxed `i64`/`f64` fast paths must never forge `>= NAN_TAG_START` (`0xFFF9_...`) `DynVal` tags; reload cached arena/builder pointers after any host call                                                 |
| Lua Tier-B table/closure allocations                | [opt_sra](../crates/cit-lua/src/mutator_jit/general/opt_sra/mod.rs), [opt/inline.rs](../crates/cit-lua/src/mutator_jit/general/opt/inline.rs)                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | Preserve `__index`/`__newindex` metamethods and `TBL_FLAG_TRACK_DIRTY` state barriers                                                                                                                     |
| JS redundant guards (`jo`, bounds, shape, tag)      | [verifier](../crates/cit-js/src/jit/verifier/mod.rs), [sra_provenance.rs](../crates/cit-js/src/jit/opt/sra_provenance.rs), [cse](../crates/cit-js/src/jit/opt/cse/mod.rs)                                                                                                                                                                                                                                                                                                                                                                                                                                                 | Guard elision requires a valid witness token or closed-world whole-unit proof; unknown cases retain the guard                                                                                             |
| JS heap allocations & property traffic              | [sra](../crates/cit-js/src/jit/opt/sra/mod.rs), [sra_phi.rs](../crates/cit-js/src/jit/opt/sra_phi.rs), [licm](../crates/cit-js/src/jit/opt/licm/mod.rs), [licm_fields.rs](../crates/cit-js/src/jit/opt/licm_fields.rs)                                                                                                                                                                                                                                                                                                                                                                                                    | Respect `mem_epoch`, aliasing across unresolved bases/calls, and `check_side_effect_free_prefix` before any bail                                                                                          |
| JS loop unrolling & IEEE-754 SIMD (`F64X2`/`I32X4`) | [unroll/nest.rs](../crates/cit-js/src/jit/opt/loops/unroll/nest.rs), [simd_opt/mod.rs](../crates/cit-js/src/jit/simd_opt/mod.rs), [simd_opt/outer_jam.rs](../crates/cit-js/src/jit/simd_opt/outer_jam.rs), [simd_opt/slp.rs](../crates/cit-js/src/jit/simd_opt/slp.rs)                                                                                                                                                                                                                                                                                                                                                    | Never emit FMA where scalar JS rounds each op; preserve exact lane-order reductions and scalar remainder loops                                                                                            |
| JS Tier-1 baseline codegen                          | [ops/](../crates/cit-js/ops), [x86_64](../crates/cit-js/src/jit/backend/x86_64/mod.rs), [aarch64](../crates/cit-js/src/jit/backend/aarch64/mod.rs)                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | Update `.ops` SSOT first (`eval_ref`, `smt_term`, effect); keep `x86_64` and `aarch64` in parity                                                                                                          |
| WebAssembly 2.0 + `v128` SIMD128 JIT                | [wasm/cfg.rs](../crates/cit-js/src/jit/backend/wasm/cfg.rs), [wasm/simd.rs](../crates/cit-js/src/jit/backend/wasm/simd.rs), [wasm_tier_a.rs](../crates/cit-lua/src/mutator_jit/wasm_tier_a.rs), [wasm_codegen/](../crates/cit-lua/src/mutator_jit/general/wasm_codegen/mod.rs)                                                                                                                                                                                                                                                                                                                                            | Keep reducible JS CFGs `br_table`-free, hoist SIMD shape/bounds/splat checks pre-loop, and validate emitted `.wasm` with `wasm-tools validate`                                                            |

---

## 4. Pre-Merge Verification Checklist

Every optimization must pass both differential correctness and measurable speedup gates:

```bash
python3 -B scripts/lint_hygiene.py
cargo clippy --workspace --all-targets --all-features -- -D warnings -D clippy::too-many-lines
cargo test --workspace --lib --release
cargo test -p cit-lua --test differential_fuzz --test tier_a_and_pattern_audit --test tier_b_soundness_and_perf --release
cargo test -p cit-js --test e2e --test m1_challenger_parity --test security_and_soundness_audit --release
cargo test -p cit-js --no-default-features --lib --release
cargo test -p cit-js --features slh --lib --release
```
