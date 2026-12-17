# Declarative `.ops` Coverage: `boa_ast` -> `OpCode` Mapping

This document summarizes the 78 backend-neutral SSA `OpCode` variants declared in `ops/*.ops` (lowered from `boa_ast` `0.22` by `src/jit/ir_lower/`) and their exact backend codegen status across Tier 1 (`x86_64` / `aarch64` copy-and-patch) and Tier 2 (`CraneliftBackend` on 64-bit native targets; `WasmBackend` on `wasm32`).

The `.ops` files in this directory are the single source of truth (SSOT): `build.rs` parses them at build time to generate the `OpCode` enum, reference semantics (`eval_ref`), SMT-LIB2 encoding (`smt_term`), effect lattice (`effect_of`), and copy-and-patch stencil hole descriptors.

## Type & Guard Model

`cit-js` SSA IR operates over typed domains (`I32`, `F64`, `Bool`, `Val`, and typed heap pointers):

- **`I32`**: Guarded small-integer fast path; overflow-checked arithmetic (`*Ovf`) bails cleanly on signed 32-bit overflow.
- **`F64`**: IEEE-754 double (`Number`) domain; exact for JS `/`, `%`, `Math.*`, `-0.0`, and `NaN`.
- **`Val`**: Tagged `16`-byte `JitValue` (`tag: u32` + `payload: u64`) holding numbers, booleans, `null`/`undefined`, or proven heap object / TypedArray pointers.

Entry and inline-cache guards validate runtime types and shapes; any guard mismatch or unsupported opcode fails closed to the authoritative `boa_engine` Tier 0 interpreter.

## `.ops` Specification Files (`78` Total Opcodes)

| File              | Declared `OpCode`s                                                                                                         | Backend Support (Tier 1 x64 / Tier 1 arm64 / Tier 2 Cranelift & Wasm)                                                                                                   |
| :---------------- | :------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `const.ops`       | `ConstI32`, `ConstF64`, `ConstNull`, `ConstUndefined`                                                                      | Full (`4/4` on all backends)                                                                                                                                            |
| `arith_i32.ops`   | `AddI32`, `SubI32`, `MulI32`, `AddI32Ovf`, `SubI32Ovf`, `MulI32Ovf`                                                        | Full (`6/6` on all backends)                                                                                                                                            |
| `arith_f64.ops`   | `AddF64`, `SubF64`, `MulF64`, `DivF64`, `ModF64`, `MathUnaryF64`, `MathBinaryF64`                                          | Full (`7/7` on all backends; transcendental `Math.*` via IEEE-754 helpers)                                                                                              |
| `bitwise_i32.ops` | `BitAndI32`, `BitOrI32`, `BitXorI32`, `ShlI32`, `ShrI32`, `UshrI32`                                                        | Full (`6/6` on all backends)                                                                                                                                            |
| `compare.ops`     | `Cmp{Lt,Le,Gt,Ge,Eq,Ne}{I32,F64}`, `IsNull`, `IsUndefined`, `IsNullOrUndefined`, `CmpStrictVal`, `CmpLooseVal`             | Full (`17/17` on all backends)                                                                                                                                          |
| `unary.ops`       | `NegF64`, `NotBool`, `NotF64`, `Clz32`, `FroundF64`, `SqrtF64`, `AbsF64`                                                   | Full (`7/7` on all backends)                                                                                                                                            |
| `convert.ops`     | `I32ToF64`, `F64ToI32`, `F64ToInt32`, `ToNumberVal`, `ToBoolVal`, `ToPrimitiveVal`, `BoxI32Val`, `BoxF64Val`, `BoxBoolVal` | `I32ToF64`, `F64ToInt32` full; `F64ToI32` Tier-2 only; `ToNumberVal` Tier-1 only (`3/9` per backend); remaining `5` IR-only (fail closed)                               |
| `memory.ops`      | `Load`, `Store`, `LoadRaw`, `StoreRaw`, `GetField`, `SetField`                                                             | Full (`6/6` on all backends; `LoadRaw`/`StoreRaw` cover all 9 numeric TypedArrays: `Int8`/`Uint8`/`Uint8Clamped`/`Int16`/`Uint16`/`Int32`/`Uint32`/`Float32`/`Float64`) |
| `object.ops`      | `Alloc`, `ArrayLen`, `GetComputedProp`, `DeleteProp`, `CopyObjectProps`, `SliceArray`                                      | `Alloc`, `ArrayLen` full (`2/6`); remaining `4` IR-only (fail closed to Boa)                                                                                            |
| `call.ops`        | `CallDirect`, `CallIndirect`, `CreateClosure`                                                                              | `CallDirect` full; `CallIndirect` Tier-1 x64 only; `CreateClosure` IR-only (fail closed to Boa)                                                                         |
| `context.ops`     | `GcSafepoint`, `CreateContext`, `LoadContextSlot`, `StoreContextSlot`                                                      | `0/4` advertised in `supports()` (IR-only; closures/upvalues fail closed to Boa; Tier-1 backends carry unadvertised `emit_gc_safepoint` helpers)                        |
| `coroutine.ops`   | `GeneratorYield`, `AsyncSuspend`, `AsyncResolve`                                                                           | `AsyncResolve` full (`1/3` on all backends); `GeneratorYield` & `AsyncSuspend` IR-only (generators/`await` bail to Boa)                                                 |

**Totals**: `60 / 78` opcodes are advertised by `supports()` in Tier 2 Cranelift and Tier 2 `WasmBackend` (`61 / 78` in Tier 1 `x86_64`, `60 / 78` in Tier 1 `aarch64`). `16 / 78` opcodes (`GcSafepoint`, `CreateClosure`, `CreateContext`, `LoadContextSlot`, `StoreContextSlot`, `GeneratorYield`, `AsyncSuspend`, `GetComputedProp`, `DeleteProp`, `CopyObjectProps`, `SliceArray`, `BoxI32Val`, `BoxF64Val`, `BoxBoolVal`, `ToBoolVal`, `ToPrimitiveVal`) are defined in `.ops` and reference-evaluated for IR testing, and fail closed cleanly to Boa at backend codegen.

## Memory Safety & Proof Witnesses

- **Witness tokens (`src/jit/ir/witness.rs`)**: Elided-guard `Load`, `Store`, `LoadRaw`, `StoreRaw`, and `GetField` IR builders consume linear, epoch-bound `!Copy + !Clone` tokens (`InBounds`, `ShapeGuard`, `NoOverflow`). Any `WritesMem` or `MayGC` op advances `mem_epoch`, preventing stale proof reuse across mutations.
- **Unconditional interval verification**: The 20-pass pure-Rust interval verifier (`src/jit/verifier/mod.rs`) discharges `NoOverflow` and `InBounds` obligations unconditionally across all feature sets (including `--no-default-features`). Enabling `feature = "smt"` adds an optional runtime-`dlopen` `libz3` fallback.
- **Stack maps**: `MayGC` ops record SSA-level `StackMapRecord` metadata checked by `check_stackmap_completeness`. Note that `cit-js` currently uses a fixed `2 MiB` bump nursery (`65,536` live-object ceiling) and fails closed to Boa on overflow rather than performing mid-execution moving GC.
