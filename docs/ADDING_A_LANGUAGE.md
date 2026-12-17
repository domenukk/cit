# Adding a New Language Frontend (`cit-<lang>`)

How to build a safe, fast multi-target JIT compiler crate (e.g. `cit-python`, `cit-ruby`, or a custom DSL) on top of [`cit`](../crates/cit/README.md), Cranelift (native), and `cit::wasm` (WebAssembly 2.0 + SIMD128).

---

## 1. Crate Skeleton

Create `crates/cit-<lang>/Cargo.toml` depending only on `cit` and Cranelift (no `libc` or C runtime required):

```toml
[package]
name = "cit-mylang"
version.workspace = true
edition.workspace = true
rust-version.workspace = true
license.workspace = true

[dependencies]
cit.workspace = true
blake3.workspace = true
parking_lot.workspace = true
rustc-hash.workspace = true
thiserror.workspace = true

[target.'cfg(not(target_family = "wasm"))'.dependencies]
cranelift-codegen.workspace = true
cranelift-frontend.workspace = true
cranelift-native.workspace = true

[lints]
workspace = true
```

---

## 2. Core `cit` Building Blocks

| Primitive                                                                                                                                                    | Role in `cit-<lang>`                                                                                                                                                                                                                                                                                                                               |
| :----------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `cit::with_compile_stack(\|\| ...)`                                                                                                                          | Wraps parsing, middle-end passes, and Cranelift `compile()` so deep ASTs cannot overflow small worker stacks (`512 KiB` default red zone, `16 MiB` spill segment; customizable via `with_compile_stack_sized`).                                                                                                                                    |
| `cit::ExecutableSlabSlot::new(&code)` / `new_typed(&code, kind)`                                                                                             | Publishes relocation-free machine code into a pooled `64 KiB` W^X slab (`64`-byte aligned, flanked by guard pages on Unix/Windows/Intel macOS, trap-padded, dual-VA `CTR_EL0`-aware I-cache flushed, scrubbed + reclaimed on drop).                                                                                                                |
| `cit::ExecutableSlabSlot::try_new_with` / `try_new_batch_with`                                                                                               | Reserves final executable addresses (`rx_ptr` / `BatchSlotLayout`) up front and invokes your callback on the writable staging slice so multi-function modules link direct PC-relative calls before a single batched W^X seal (unwind-safe scrubbing on `Err` or panic).                                                                            |
| `cit::reloc` (`patch_x86_64_pcrel32`, `patch_aarch64_branch26`, `patch_aarch64_adrp`, `patch_aarch64_add_lo12`, `patch_aarch64_movz_movk_64`, `patch_abs64`) | Pure-Rust, bounds- and range-checked relocation patchers matching Cranelift `FinalizedMachReloc` (`Call4`, `Arm64Call`, `ADRP`/`ADD`, `MOVZ`/`MOVK`, `Abs8`) and copy-and-patch stencil holes.                                                                                                                                                     |
| `cit::JitPageArena::with_max_bytes(cap)` & `ArenaStats`                                                                                                      | Per-VM/per-isolate W^X slab pool enforcing a hard live executable-memory ceiling (`AllocError::BudgetExceeded`) with `release_unused_slabs()` reclamation.                                                                                                                                                                                         |
| `cit::MemfdExecAllocator`                                                                                                                                    | Standalone page-aligned W^X allocator (`with_cpt_and_kind`, `mapped_bytes`) when dedicated per-allocation mappings are preferred.                                                                                                                                                                                                                  |
| `cit::CodePointerTable`, `CodePointerTable64` & `FunctionKind`                                                                                               | Out-of-heap forward-edge CFI + 8-bit (`CodePointerHandle`) or 28-bit (`CodePointerHandle64`) ABA generation checks, with standard roles (`JitEntry`, `RuntimeHelper`, `IcHandler`, `TierVariant`, `OsrEntry`, `ClosureEntry`, `HostTrampoline`) plus `8` custom frontend classes (`FunctionKind::user(0..=7)`).                                    |
| `cit::CompileCache`, `DynamicL1Cache` & `DirectMappedCache`                                                                                                  | Cache-line-padded 16-shard singleflight L2 (`with_byte_budget`, `O(1)` CLOCK eviction dropping evicted slots outside the shard lock, epoch-guarded singleflight commits, `remove`, `epoch()`) paired with a lock-free `thread_local!` 2-way L1 (`DynamicL1Cache` runtime-sized zero-clone `get_ref_in_epoch`, or const-sized `DirectMappedCache`). |
| `cit::chaining`, `cit::HostPcMap` & `cit::QsbrDomain`                                                                                                        | Optional binary-translation / inline-cache primitives: atomic cross-modifying-code live branch patching (`patch_branch_atomic`, `ChainTargetTable`, `ReverseChainList`), lock-free signal-safe PC/trap recovery maps (`HostPcMap` over `JitPageArena::with_va_window`), and epoch-gated concurrent code reclamation (`QsbrDomain`).                |
| `cit::SimdTier`, `TierToken` & `scoped_tier_cap`                                                                                                             | One-time host vector capability detection (`Scalar`, `Simd128`, `Avx2`, `Avx512`) with panic-safe thread-local tier caps for differential SIMD testing.                                                                                                                                                                                            |
| `cit::register_perf_map_symbol` / `slot.register_perf_symbol(name)`                                                                                          | Injection-safe Linux (`/tmp/perf-<pid>.map`) and Android (`simpleperf`) symbol writer so `perf`, `simpleperf`, and `samply` flamegraphs display named JIT functions.                                                                                                                                                                               |
| `cit::CostDuel`, `CostDuels<N>`, `StickyLog2Band` & `StickyRatioBand`                                                                                        | Online two-arm cost estimator (`decide`, `record`, `is_settled`, `reset`) with hysteresis band classifiers to arbitrate between tiers or specialization strategies at `~2.4 ns` overhead.                                                                                                                                                          |
| `cit::wasm` (`WasmJitModuleBuilder`, `WasmJitArena`, `WasmJitSlot`, `JS_HOST_BRIDGE_ESM`, `mem_arg`, `Instruction`, `ValType`)                               | Emits WebAssembly 2.0 + SIMD128 (`v128`) modules (including closure-based `define_function` that auto-appends `Instruction::End`), binds Rust helper imports, and publishes functions into `__indirect_function_table` with CFI handles, fail-closed `null` revocation, and free-list slot recycling.                                              |
| `cit::frontend` (`JitFrontend`, `JitEngine`, `JitEngineConfig`, `CompiledCode`, `CompiledUnit`, `JitTarget`, `ExecutionMode`)                                | Pluggable multi-target orchestration trait and engine: implement one frontend trait and get native W^X slabs (`CompiledCode::publish_native`), dynamic Wasm JIT (`publish_wasm`), optional interpreter fallback, 16-shard singleflight byte-budgeted caching (`invalidate`, `clear_cache`), and stack guards automatically.                        |

---

## 3. Recommended Pipeline Architecture

```text
Source ──► Cache Lookup (BLAKE3 key)
               │ miss (inside cit::with_compile_stack)
               ▼
         Parser ──► Typed IR + Upfront IR Verifier
               │
               ├──► Fast Tier (unboxed scalars/slices in registers, range BCE)
               └──► General Tier (64-bit tag-boxed VM + inline shape/type ICs)
               │
               ▼
     Thread-local Cranelift Context ──► ExecutableSlabSlot::new / new_batch
```

### Design Rules That Pay Off Immediately

1. **Pass one `#[repr(C)]` context pointer in `arg0` (`rdi` / `x0`)**:
   Store `fuel: i64`, `status: u64`, arena/heap base pointers, and inline-cache slots at fixed offsets verified with `core::mem::offset_of!`.
2. **Reuse Cranelift `TargetIsa` and builder scratch**:
   Build the host `TargetIsa` once in a `LazyLock` (`opt_level = "speed"`, `enable_verifier = "false"` in release builds, `"true"` under `cfg(any(test, debug_assertions))`). Keep `(FunctionBuilderContext, codegen::Context)` in `thread_local!` and reset `FunctionBuilderContext::new()` in a drop guard if IR lowering returns `Err` before `builder.finalize(isa.frontend_config())`.
3. **Emit relocation-free calls to Rust runtime helpers**:
   Pass helper addresses as `iconst(ptr_ty, helper_fn as *const () as usize as i64)` + `call_indirect`, or pass a function-pointer table on the `#[repr(C)]` context struct so cached sub-functions stay position- and address-independent.
4. **Verify IR before Cranelift lowering**:
   Validate every variable, upvalue, constant, label, and function index against declared bounds up front so malformed IR fails with a typed `Result::Err` rather than out-of-bounds memory access.

---

## 4. Minimal End-to-End Compiler Example

Below is a complete, working pattern compiling `f(ctx, x) = a * x + b` with deterministic fuel enforcement into a W^X `ExecutableSlabSlot`:

```rust
use std::sync::{Arc, LazyLock};
use cit::{with_compile_stack, ExecutableSlabSlot, find_rwx_mappings};
use cranelift_codegen::ir::{AbiParam, InstBuilder, MemFlagsData, TrapCode, types};
use cranelift_codegen::isa::TargetIsa;
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};

#[repr(C)]
pub struct VmCtx {
    pub fuel: i64,
    pub status: u64,
}

impl VmCtx {
    pub const FUEL_OFFSET: i32 = core::mem::offset_of!(Self, fuel) as i32;
    pub const STATUS_OFFSET: i32 = core::mem::offset_of!(Self, status) as i32;
    pub const STATUS_OUT_OF_FUEL: u64 = 1;
}

static HOST_ISA: LazyLock<Result<Arc<dyn TargetIsa>, String>> = LazyLock::new(|| {
    let mut flag_builder = settings::builder();
    flag_builder.set("opt_level", "speed").map_err(|e| e.to_string())?;
    let isa_builder = cranelift_native::builder().map_err(|e| e.to_string())?;
    isa_builder.finish(settings::Flags::new(flag_builder)).map_err(|e| e.to_string())
});

pub struct CompiledAffine {
    slot: ExecutableSlabSlot,
}

impl CompiledAffine {
    pub fn compile(a: i64, b: i64) -> Result<Self, String> {
        with_compile_stack(|| {
            let isa = HOST_ISA.as_ref().map_err(Clone::clone)?;
            let ptr_ty = isa.pointer_type();
            let mut ctx = cranelift_codegen::Context::new();
            ctx.func.signature.call_conv = isa.default_call_conv();
            ctx.func.signature.params.push(AbiParam::new(ptr_ty));     // VmCtx*
            ctx.func.signature.params.push(AbiParam::new(types::I64)); // x
            ctx.func.signature.returns.push(AbiParam::new(types::I64));

            let mut fb_ctx = FunctionBuilderContext::new();
            {
                let mut fb = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
                let entry = fb.create_block();
                let body = fb.create_block();
                let oom_fuel = fb.create_block();
                fb.append_block_params_for_function_params(entry);
                fb.switch_to_block(entry);

                let vm_ptr = fb.block_params(entry)[0];
                let x = fb.block_params(entry)[1];
                let fuel = fb.ins().load(types::I64, MemFlagsData::trusted(), vm_ptr, VmCtx::FUEL_OFFSET);
                let has_fuel = fb.ins().icmp_imm_s(cranelift_codegen::ir::condcodes::IntCC::SignedGreaterThan, fuel, 0);
                fb.ins().brif(has_fuel, body, &[], oom_fuel, &[]);

                fb.switch_to_block(oom_fuel);
                fb.set_cold_block(oom_fuel);
                let err = fb.ins().iconst(types::I64, VmCtx::STATUS_OUT_OF_FUEL as i64);
                fb.ins().store(MemFlagsData::trusted(), err, vm_ptr, VmCtx::STATUS_OFFSET);
                let zero = fb.ins().iconst(types::I64, 0);
                fb.ins().return_(&[zero]);

                fb.switch_to_block(body);
                let next_fuel = fb.ins().iadd_imm_s(fuel, -1);
                fb.ins().store(MemFlagsData::trusted(), next_fuel, vm_ptr, VmCtx::FUEL_OFFSET);
                let ax = fb.ins().imul_imm_s(x, a);
                let res = fb.ins().iadd_imm_s(ax, b);
                fb.ins().return_(&[res]);
                fb.seal_all_blocks();
                fb.finalize(isa.frontend_config());
            }

            let compiled = ctx
                .compile(&**isa, &mut cranelift_codegen::control::ControlPlane::default())
                .map_err(|e| format!("{e:?}"))?;
            assert!(
                compiled.buffer.relocs().is_empty(),
                "relocation-free emission required for slab slots"
            );
            let _ = TrapCode::STACK_OVERFLOW;
            let slot = ExecutableSlabSlot::new(compiled.buffer.data()).map_err(|e| e.to_string())?;
            Ok(Self { slot })
        })
    }

    pub fn call(&self, vm: &mut VmCtx, x: i64) -> Result<i64, String> {
        let entry = self.slot.resolve_verified().ok_or("CFI handle verification failed")?;
        // SAFETY: `entry` was compiled with signature `extern "C" fn(*mut VmCtx, i64) -> i64`
        // and stays mapped `PROT_READ | PROT_EXEC` for `&self`'s lifetime.
        let func: unsafe extern "C" fn(*mut VmCtx, i64) -> i64 = unsafe { std::mem::transmute(entry) };
        let out = unsafe { func(std::ptr::from_mut(vm), x) };
        if vm.status != 0 {
            Err(format!("aborted with status {}", vm.status))
        } else {
            Ok(out)
        }
    }
}

fn demo() {
    let f = CompiledAffine::compile(3, 7).unwrap();
    let mut vm = VmCtx { fuel: 1, status: 0 };
    assert_eq!(f.call(&mut vm, 11).unwrap(), 40);
    assert_eq!(vm.fuel, 0);
    assert!(f.call(&mut vm, 11).is_err());
    assert_eq!(vm.status, VmCtx::STATUS_OUT_OF_FUEL);
    assert!(find_rwx_mappings().unwrap().is_empty());
}
demo();
```

---

## 5. Linking Multi-Function Modules & Epoch-Synced Caching

For modules with direct inter-function calls (including mutual recursion), pass all compiled function sizes and `FunctionKind`s to `try_alloc_exec_batch_with` and apply Cranelift's `buffer.relocs()` against `layout[target_idx].addr()` using `cit::reloc`:

```rust
use cit::{
    BatchSlotSpec, CompileCache, DirectMappedCache, FunctionKind, JitPageArena, RelocError,
    patch_aarch64_branch26, patch_x86_64_pcrel32,
};

// 1. Per-isolate arena capped at 4 MiB of live W^X memory:
let isolate_arena = JitPageArena::with_max_bytes(4 * 1024 * 1024);
let fn_kind = FunctionKind::user(0).unwrap();
let specs = [
    BatchSlotSpec::new(func0_bytes.len()),
    BatchSlotSpec::typed(func1_bytes.len(), fn_kind),
];

// 2. Copy machine code and patch direct PC-relative calls in one batched W^X transaction:
let slots = isolate_arena.try_alloc_exec_batch_with::<RelocError, _>(
    &specs,
    |idx, rw_buf, layout| {
        let compiled = &module_funcs[idx];
        rw_buf.copy_from_slice(compiled.bytes);
        let self_addr = layout[idx].addr();
        for rel in &compiled.pcrel_calls {
            let callee_addr = layout[rel.target_func].addr();
            #[cfg(target_arch = "x86_64")]
            patch_x86_64_pcrel32(rw_buf, rel.offset, self_addr, callee_addr, rel.addend)?;
            #[cfg(target_arch = "aarch64")]
            patch_aarch64_branch26(rw_buf, rel.offset, self_addr, callee_addr)?;
        }
        Ok(())
    },
)?;
let _ = slots[0].register_perf_symbol("mylang::entry");

// 3. Pair a lock-free thread-local L1 with a byte-budgeted 16-shard L2 (`clear()` bumps `epoch()`):
let l2: CompileCache<[u8; 32], ExecutableSlabSlot> =
    CompileCache::with_byte_budget(64, 2 * 1024 * 1024);
let epoch = l2.epoch();
// On lookup: `tls_l1.get_in_epoch(epoch, hash64, |src| src == query)`
// On fill:   `tls_l1.insert_in_epoch(epoch, hash64, owned_src, slot.clone())`
```

---

## 6. Pluggable Multi-Target Frontends (`cit::frontend` & WebAssembly 2.0 JIT)

Instead of wiring separate native W^X slab, WebAssembly host-compiler, cache, and fallback paths in every language crate, implement `cit::frontend::JitFrontend` once and wrap it in `cit::frontend::JitEngine<F>`:

```rust
use cit::frontend::{CompiledCode, JitEngine, JitEngineConfig, JitFrontend};
use cit::wasm::{BuiltWasmJitModule, Instruction, ValType, WasmJitModuleBuilder};
use cit::{AllocError, FunctionKind};
#[cfg(not(target_family = "wasm"))]
use cit::JitPageArena;

struct MyDslFrontend;

impl JitFrontend for MyDslFrontend {
    type Key = i32;
    type Source = i32;
    type Meta = i32; // metadata or lowered IR for optional fallback execution
    type Error = AllocError;

    fn cache_key(&self, addend: &i32) -> (i32, u64) {
        (*addend, (*addend as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
    }

    #[cfg(not(target_family = "wasm"))]
    fn compile_native(
        &self,
        addend: &i32,
        arena: &JitPageArena,
    ) -> Result<(CompiledCode, i32), AllocError> {
        // Emit native bytes (Cranelift / custom assembler) and publish into `arena`:
        let bytes = emit_native_add_fn(*addend);
        let code = CompiledCode::publish_native(arena, &bytes, FunctionKind::User0)?;
        Ok((code, *addend))
    }

    fn compile_wasm(&self, addend: &i32) -> Result<(BuiltWasmJitModule, i32), AllocError> {
        let mut builder = WasmJitModuleBuilder::new(1);
        builder.define_function(
            Some("eval"),
            FunctionKind::User0,
            &[ValType::I32],
            &[ValType::I32],
            [],
            |f| {
                f.instruction(&Instruction::LocalGet(0));
                f.instruction(&Instruction::I32Const(*addend));
                f.instruction(&Instruction::I32Add);
            },
        );
        Ok((builder.finish(), *addend))
    }

    fn prepare_interpreted(&self, addend: &i32) -> Result<i32, AllocError> {
        Ok(*addend)
    }
}

// One-liner with production defaults (64 entries/shard, 4 MiB/shard, 64 MiB exec cap):
let engine = JitEngine::with_defaults(MyDslFrontend);
// Or tune bounds explicitly with `JitEngineConfig`:
let custom = JitEngine::with_config(
    MyDslFrontend,
    JitEngineConfig::new()
        .with_max_entries_per_shard(32)
        .with_max_cache_bytes_per_shard(1 << 20)
        .with_max_exec_bytes(Some(4 << 20)),
);
let unit = engine.get_or_compile(&35)?;
let _evicted = custom.invalidate(&35);
```

`JitEngine::with_defaults(MyDslFrontend)` (or `JitEngine::with_config(...)`) automatically:

- Dispatches to `compile_native` on 64-bit CPUs (`ExecutionMode::NativeJit`), `compile_wasm` on `wasm32` when a `WasmHostCompiler` is installed (`ExecutionMode::WasmJit`), and `prepare_interpreted` on `wasm32-wasip1` / strict-CSP browsers without `'wasm-unsafe-eval'` (`ExecutionMode::Interpreter`).
- Runs compilation inside `cit::with_compile_stack`, deduplicates concurrent compilations in a 16-shard byte-budgeted `CompileCache` (with per-entry `invalidate` and full `clear_cache`), and publishes native bytes into `JitPageArena` or `.wasm` bytes into `WasmJitArena` with forward-edge CFI and automatic revocation on drop.
- Allows offline `wasm-tools validate` unit tests on native hosts via `engine.frontend().compile_wasm(...)` or `engine.compile_and_publish_wasm(...)` with a dedicated mock `WasmJitArena`.

### Required WebAssembly Build & Host Bridge Setup

1. **Cargo / `wasm-ld` flags**: Link the host `.wasm` module with a growable exported indirect function table so dynamically compiled modules can install and recycle function slots:
   ```bash
   RUSTFLAGS="-C link-arg=--export-table -C link-arg=--growable-table" \
       cargo build --release --target wasm32-unknown-unknown
   ```
2. **`wasm-bindgen` flag (when targeting `wasm-bindgen`)**: Preserve linker exports so `__indirect_function_table` is not stripped:
   ```bash
   wasm-bindgen --target web --keep-lld-exports target/wasm32-unknown-unknown/release/my_app.wasm --out-dir pkg
   ```
3. **JS host bridge**: Create `const bridge = createCitWasmBridge()` from `cit::wasm::JS_HOST_BRIDGE_ESM`, pass `{ cit_host: bridge.imports }` into `WebAssembly.instantiate` (or `initSync({ module: wasmBytes })` for `wasm-bindgen --target web`), call `bridge.bindInstance(instanceOrExports)`, and invoke `cit::wasm::install_extern_c_wasm_compiler()` once during startup. See `scripts/test_wasm_e2e.py` for a complete runnable Node.js harness across `cit`, `cit-lua`, and `cit-js`.

---

## 7. Safety & Quality Checklist for New Frontends

1. **Deterministic termination**: Decrement `fuel` at every loop header and function entry; cap call depth (for example `MAX_LUA_CALL_DEPTH = 512`) and arena allocations.
2. **Tag-box isolation (if using NaN/tag boxing)**: Prove or runtime-guard that unboxed scalar arithmetic can never synthesize the reserved tag prefix (e.g. `NAN_TAG_START = 0xFFF9_0000_0000_0000` in `cit-lua`), and initialize all inline-cache tags to an impossible sentinel (`INVALID_CACHE_TAG`), never `0`.
3. **Pointer invalidation**: Never keep raw pointers into growable `Vec`s (`strings`, `tables`, `upvalues`) in registers across a host helper call that can allocate or re-enter.
4. **Differential oracle + shrinker**: Pair the JIT from day one with a reference evaluator (`diff_<lang>`) driven by grammar/structure-aware fuzzing and an AST shrinker (modeled on [shrink.rs](../crates/cit-lua/src/lua/shrink.rs) and [differential_shrink.rs](../crates/cit-js/src/differential_shrink.rs)).
5. **Hygiene gates**: Keep every file `< 1,200` lines and every function `<= 100` lines, add zero `#[allow]`/`#[expect]` suppressions, and verify `python3 -B scripts/lint_hygiene.py`, `just lint-wasm`, `just test-wasm`, and `x86_64` / `aarch64` QEMU tests.
