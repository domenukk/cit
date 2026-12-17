//! `cit` — Cross-platform W^X and WebAssembly JIT compiler runtime.
//!
//! Provides the shared low-level and frontend-integration primitives for building safe, fast JIT
//! compilers across native 64-bit CPUs and WebAssembly:
//! - **Native 64-bit W^X slabs, allocators & binary-translation primitives** (`slab`, `alloc`,
//!   `reloc`, `chaining`, `pc_map`, `qsbr`): Sub-page `64 KiB` W^X executable slabs
//!   (`JitPageArena` with `Hot`/`Cold` pools and contiguous power-of-two VA windows,
//!   `ExecutableSlabSlot`), standalone guarded `MemfdExecAllocator`, pure-Rust relocation patchers,
//!   atomic live branch chaining (`ChainTargetTable`, `ReverseChainList`), lock-free signal-safe
//!   host-PC trap/recovery tables (`HostPcMap`), and Quiescent-State-Based Reclamation
//!   (`QsbrDomain`) across `x86_64`, `aarch64`, `riscv64`, and `s390x` on Linux (glibc/musl),
//!   Android, macOS, Windows, FreeBSD, OpenBSD, NetBSD, DragonFly, illumos, and Solaris, plus
//!   `#![no_std]` + `alloc` bare-metal targets via [`platform::BareMetalExecOps`] and optional
//!   [`platform::BareMetalDualVaOps`] (`default-features = false`).
//! - **Dynamic WebAssembly 2.0 + SIMD128 JIT (`wasm`)**: Structured binary `.wasm` JIT module
//!   builder ([`WasmJitModuleBuilder`]), pluggable [`WasmHostCompiler`] & ready-to-use JavaScript
//!   ESM bridge ([`JS_HOST_BRIDGE_ESM`]), bounded [`WasmJitArena`], and CFI-checked [`WasmJitSlot`]
//!   handles for running real runtime JIT compilation on `wasm32`.
//! - **Pluggable language-frontend SDK (`frontend`)**: [`JitFrontend`], [`JitEngine`], and
//!   [`CompiledCode`] uniting native W^X compilation, dynamic Wasm JIT, optional interpreter
//!   fallback, 32/64-bit 15-role forward-edge CFI (`CodePointerTable`, `CodePointerTable64`,
//!   `FunctionKind`), epoch-synced singleflight caching (`CompileCache`, `DynamicL1Cache`,
//!   `DirectMappedCache`), host SIMD capability tokens (`SimdTier`, `TierToken`), stack headroom
//!   guards (`with_compile_stack`), and online two-arm cost arbitration (`CostDuel`,
//!   `StickyLog2Band`, `StickyRatioBand`).
//!
//! # Example
//!
//! ```
//! #[cfg(all(feature = "std", not(target_family = "wasm")))]
//! {
//!     use cit::{ExecutableSlabSlot, FunctionKind, find_rwx_mappings};
//!
//!     #[cfg(target_arch = "x86_64")]
//!     let code: &[u8] = &[0xb8, 0x2a, 0x00, 0x00, 0x00, 0xc3]; // mov eax, 42; ret
//!     #[cfg(target_arch = "aarch64")]
//!     let code: &[u8] = &[0x40, 0x05, 0x80, 0x52, 0xc0, 0x03, 0x5f, 0xd6]; // mov w0, #42; ret
//!     #[cfg(target_arch = "riscv64")]
//!     let code: &[u8] = &[0x13, 0x05, 0xa0, 0x02, 0x67, 0x80, 0x00, 0x00]; // li a0, 42; ret
//!     #[cfg(target_arch = "s390x")]
//!     let code: &[u8] = &[0xa7, 0x29, 0x00, 0x2a, 0x07, 0xfe]; // lghi %r2, 42; br %r14
//!
//!     let slot = ExecutableSlabSlot::new(code).expect("allocate W^X slot");
//!     assert_eq!(slot.kind(), FunctionKind::JitEntry);
//!     assert_eq!(slot.as_bytes(), code);
//!     assert!(find_rwx_mappings().expect("scan memory map").is_empty());
//! }
//! ```

#![cfg_attr(not(feature = "std"), no_std)]
#![warn(missing_docs, clippy::undocumented_unsafe_blocks)]

extern crate alloc as rust_alloc;
#[cfg(all(test, not(feature = "std")))]
extern crate std;

pub mod alloc;
pub mod cache;
#[cfg(not(target_family = "wasm"))]
pub mod chaining;
pub mod compile_stack;
pub mod cost_duel;
mod direct_mapped;
#[cfg(not(target_family = "wasm"))]
#[doc(hidden)]
pub mod ffi;
pub mod frontend;
pub mod pc_map;
#[cfg(feature = "std")]
pub mod perf_map;
pub mod platform;
pub mod qsbr;
pub mod reloc;
pub mod sandbox;
pub mod sandbox64;
pub mod simd_tier;
#[cfg(not(target_family = "wasm"))]
pub mod slab;
mod sync;
pub mod wasm;

#[cfg(all(test, feature = "std", not(target_family = "wasm")))]
mod bt_tests;

pub use alloc::{
    AllocError, AllocParams, CodeRegistrar, CptRegistrar, InitError, OsError, Placement,
};
#[cfg(not(target_family = "wasm"))]
pub use alloc::{CodeBuf, ExecAllocator, MemfdExecAllocator};
pub use cache::{CacheStats, CompileCache, DirectMappedCache, DynamicL1Cache};
#[cfg(not(target_family = "wasm"))]
pub use chaining::{
    active_xmc_site_count, disable_hook_site, emit_patchable_aarch64_b, emit_patchable_direct_jump,
    emit_patchable_hook_site, emit_patchable_x86_jcc_rel32, emit_patchable_x86_jmp_rel32,
    enable_hook_site, encode_atomic_branch_word, encode_hook_site_disable, encode_hook_site_enable,
    patch_branch_atomic_fast, patch_branches_batched, patch_branches_batched_with_qsbr,
    patchable_direct_jump_len, xmc_traps_handled_count, BranchPatchKind, ChainError,
    ChainTargetTable, DirectChainEdge, HookSiteKind, IndirectChainEdge, PatchableBranchSite,
    PatchableHookSite, PendingBranchPatch, ReverseChainList, UnchainReport, UnchainedSources,
    WxPatchMode, PATCHABLE_AARCH64_B_BYTES, PATCHABLE_DIRECT_JUMP_MAX_BYTES,
    PATCHABLE_HOOK_SITE_MAX_BYTES, PATCHABLE_X86_JCC_MAX_BYTES, PATCHABLE_X86_JMP_MAX_BYTES,
};
pub use compile_stack::{
    with_compile_stack, with_compile_stack_sized, with_fresh_compile_stack, COMPILE_STACK_BYTES,
    COMPILE_STACK_RED_ZONE_BYTES,
};
pub use cost_duel::{
    CostDuel, CostDuels, DuelArm, DuelDecision, StickyLog2Band, StickyRatioBand, DUEL_UNMEASURED,
};
#[cfg(not(target_family = "wasm"))]
pub use ffi::{
    is_process_single_threaded, membarrier_sync_core_count, single_worker_sync_skip_count,
    SyncCoreError, SyncCoreOutcome,
};
pub use frontend::{
    active_execution_mode, current_process_rss_bytes, CompilePhase, CompiledCode, CompiledUnit,
    ExecutionMode, JitEngine, JitEngineConfig, JitFrontend, JitTarget,
    DEFAULT_ENGINE_MAX_CACHE_BYTES_PER_SHARD, DEFAULT_ENGINE_MAX_ENTRIES_PER_SHARD,
    DEFAULT_ENGINE_MAX_EXEC_BYTES,
};
pub use pc_map::{
    slab_va_stride, BatchPcEntry, HostPcMap, PcMapError, RecoverySite, TrapSiteRecord,
};
#[cfg(feature = "std")]
pub use perf_map::{format_perf_map_line, register_perf_map_symbol, MAX_PERF_SYMBOL_LEN};
pub use platform::{
    bare_metal_exec_ops, default_arch_flush_icache, register_bare_metal_exec_ops,
    BareMetalDualVaOps, BareMetalExecOps, PageProt,
};
pub use qsbr::{QsbrDomain, QsbrTimeout, QsbrWorkerGuard};
pub use reloc::{
    patch_aarch64_add_lo12, patch_aarch64_adrp, patch_aarch64_branch19, patch_aarch64_branch26,
    patch_aarch64_movz_movk_64, patch_abs64, patch_riscv64_auipc_addi, patch_riscv64_jal,
    patch_x86_64_pcrel32, patch_x86_64_rel32, RelocError,
};
#[cfg(feature = "std")]
pub use sandbox::find_rwx_mappings;
pub use sandbox::{CodePointerHandle, CodePointerTable, CptError, FunctionKind};
pub use sandbox64::{CodePointerHandle64, CodePointerTable64, MAX_GEN_64};
pub use simd_tier::{
    effective_tier, host_tier, process_tier_cap, scoped_tier_cap, set_process_tier_cap,
    set_tier_cap, tier_cap, tier_token, SimdTier, TierCapGuard, TierToken,
};
#[cfg(not(target_family = "wasm"))]
pub use slab::{
    ArenaStats, BatchSlotLayout, BatchSlotSpec, ExecutableSlabSlot, FlushReport, JitPageArena,
    SlabPoolClass, VaWindowInfo, DEFAULT_FLUSH_HIGH_WATER_BPS,
};
pub use sync::{Mutex, MutexGuard};
pub use wasm::{
    active_wasm_host_compiler, clear_wasm_host_compiler, install_wasm_host_compiler,
    is_wasm_jit_available, BuiltWasmJitModule, WasmArenaStats, WasmExportSpec, WasmHelperBinding,
    WasmHostCompiler, WasmJitArena, WasmJitModuleBuilder, WasmJitSlot, WasmMemoryLimits,
    JS_HOST_BRIDGE_ESM, WASM_MAX_32BIT_PAGES,
};
#[cfg(target_family = "wasm")]
pub use wasm::{install_extern_c_wasm_compiler, ExternCWasmHostCompiler};

#[cfg(all(doctest, feature = "std", not(target_family = "wasm")))]
#[doc = include_str!("../README.md")]
mod readme_doctests {}
