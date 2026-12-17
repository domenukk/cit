//! Zero-Copy In-Place Byte & On-The-Fly Target Mutator JIT (`boajit::jit::mutator_jit`).
//!
//! Compiles on-the-fly Lua (`return function(buf, max_size) ... end`) and JavaScript
//! (`function mutate(buf, max_size) { ... }`) mutators directly to native x86-64 machine code
//! via Cranelift and publishes them through `MemfdExecAllocator`
//! (strict dual-mapped `W^X` with `PROT_NONE` guard pages and
//! `CodePointerTable` forward-edge CFI).
//!
//! Key architectural properties:
//! 1. **Zero-Copy In-Place Mutation ABI (`JitMutatorContext`):** Passes `(buf_ptr, buf_len, max_size, seed, fuel)`
//!    directly in registers/context struct. In-place byte, integer, and checksum mutations
//!    (`buf[i]`, `string.byte`, `xor_u8`, `u16_be`/`u16_le`/`u32_be`/`u32_le`, `pack_*`, `crc32`,
//!    `adler32`, and on-the-fly byte/checksum loops) mutate the caller's `&mut [u8]` slice directly
//!    with zero heap allocations and zero Lua/JS string marshaling.
//! 2. **Inlined Cranelift SplitMix64 PRNG & Loop Fuel Guards:** `rand_below(n)` compiles to 10
//!    register-allocated x86-64 instructions bit-identical to `LuaFlState::next_u64`, and every
//!    loop header decrements `fuel` in registers (`sub reg, 1; jle timeout`), terminating infinite
//!    loops deterministically in `< 500 ns`.

#![warn(clippy::too_many_lines)]

pub mod cache;
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub mod codegen;
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
mod codegen_divmod;
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
mod codegen_expr;
mod context;
pub mod general;
pub mod host_helpers;
pub mod jit_profile;
mod lua_builtins;
mod lua_guard_fold;
pub mod lua_intrinsics;
pub mod lua_lower;
mod lua_lower_expr;
mod lua_lower_flow;
mod lua_lower_strings;
pub mod lua_module_loader;
pub mod lua_parser;
pub(crate) mod lua_parser_diag;
mod lua_parser_ext;
pub(crate) mod lua_pattern;
pub mod lua_pattern_ext;
mod lua_simd;
mod range_analysis;
pub mod state_store;
#[cfg(feature = "jit")]
pub mod wasm_tier_a;

use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

#[cfg(feature = "jit")]
use cit::wasm::WasmJitSlot;
use parking_lot::Mutex;

static NEXT_MUTATOR_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);
const INSTANCE_ID_TLS_BATCH: u64 = 64;

#[derive(Clone, Copy)]
struct TlsInstanceIdRange {
    next: u64,
    end: u64,
}

thread_local! {
    static TLS_INSTANCE_IDS: std::cell::Cell<TlsInstanceIdRange> =
        const { std::cell::Cell::new(TlsInstanceIdRange { next: 0, end: 0 }) };
}

#[inline]
fn next_mutator_instance_id() -> u64 {
    TLS_INSTANCE_IDS.with(|cell| {
        let mut range = cell.get();
        if range.next >= range.end {
            let base = NEXT_MUTATOR_INSTANCE_ID.fetch_add(INSTANCE_ID_TLS_BATCH, Ordering::Relaxed);
            range =
                TlsInstanceIdRange { next: base, end: base.saturating_add(INSTANCE_ID_TLS_BATCH) };
        }
        let id = range.next;
        range.next = range.next.wrapping_add(1);
        cell.set(range);
        id
    })
}

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
use crate::jit::backend::ExecutableSlabSlot;
use crate::sandbox::CodePointerHandle;

pub use crate::lua::{compile_lua_byte_table, compile_lua_byte_table_with_libs};
pub use cache::{
    clear_current_thread_l1_cache, get_or_compile_cached, get_or_compile_simple,
    lua_cache_compiles, lua_cache_entry_count, lua_cache_evictions, lua_cache_hits,
    lua_cache_misses, lua_cache_resident_bytes, lua_cache_singleflight_waits,
    reset_lua_compile_cache, MutatorCacheKey, MutatorCompileKind,
};
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub use codegen::{compile_ir_to_cranelift, verify_ir_program};
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub use jit_profile::{
    profile_and_benchmark_lua_mutator, profile_and_benchmark_lua_mutator_with_libs,
    profile_and_benchmark_lua_mutator_with_state, JitBenchmarkOptions, JitDisasmMode,
    JitFunctionProfile, JitHelperCallStat, JitHotLoopBenchmark, JitMutatorProfileReport,
    JitTierKind,
};
#[cfg(any(not(feature = "jit"), target_family = "wasm"))]
pub use jit_profile::{
    JitBenchmarkOptions, JitDisasmMode, JitFunctionProfile, JitHelperCallStat, JitHotLoopBenchmark,
    JitMutatorProfileReport, JitTierKind,
};
pub use lua_lower::{compile_lua_mutator, compile_lua_mutator_with_libs};
pub use lua_module_loader::{
    dispatch_host_havoc_range, dispatch_host_kraft_lengths, register_host_fuzzer_hooks,
    HostHavocRangeFn, HostKraftLengthsFn,
};
pub use state_store::{
    script_has_mutable_preamble_state, script_mutated_preamble_locals, JitPersistentKey,
    JitPersistentVal, JitStateMap,
};

/// Status code returned when the mutator left the input buffer unchanged.
pub const JIT_STATUS_SKIPPED: u64 = 0;
/// Status code returned when the mutator modified the input buffer.
pub const JIT_STATUS_MUTATED: u64 = 1;
/// Status code returned when loop/instruction fuel was exhausted.
pub const JIT_STATUS_TIMEOUT: u64 = 2;
/// Status code returned when the mutator raised an explicit runtime error.
pub const JIT_STATUS_RUNTIME_ERROR: u64 = 3;

/// SplitMix64 golden-ratio increment constant shared with `LuaFlState`.
pub const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
/// SplitMix64 first mixing multiplier shared with `LuaFlState`.
pub const SPLITMIX_MUL1: u64 = 0xBF58_476D_1CE4_E5B9;
/// SplitMix64 second mixing multiplier shared with `LuaFlState`.
pub const SPLITMIX_MUL2: u64 = 0x94D0_49BB_1331_11EB;

pub(crate) use self::context::MAX_DYN_BYTES_SLOTS;
pub use self::context::{HostBufferContext, JitMutatorContext};

/// Outcome of executing a [`CompiledJitMutator`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JitMutationOutcome {
    /// Buffer was modified in-place.
    Mutated,
    /// Buffer was left unchanged.
    Skipped,
}

/// Errors produced during JIT compilation or execution of a mutator.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum JitMutatorError {
    /// Script uses dynamic constructs outside the native JIT subset (caller may fall back).
    #[error("mutator script uses unsupported construct for native JIT: {0}")]
    UnsupportedConstruct(String),
    /// Cranelift codegen or W^X allocation error.
    #[error("Cranelift mutator codegen failed: {0}")]
    CodegenError(String),
    /// Loop or instruction fuel budget exceeded during execution.
    #[error("Instruction limit reached! ({max_fuel} fuel exhausted)")]
    Timeout { max_fuel: u32 },
    /// Syntax or semantic validation error in the mutator script.
    #[error("JIT mutator syntax error: {0}")]
    SyntaxError(String),
    /// Explicit runtime error triggered by the mutator script.
    #[error("JIT mutator runtime error: {0}")]
    RuntimeError(String),
}

mod ir;
pub use self::ir::{MutatorExpr, MutatorIrProgram, MutatorStmt};

const GENERAL_ARENA_POOL_SLOTS: usize = 16;
type HostDynScratchPools = (Vec<Vec<u8>>, Vec<Vec<i64>>, Vec<general::GeneralHostArena>);

thread_local! {
    static HOST_DYN_SCRATCH: std::cell::RefCell<HostDynScratchPools> =
        const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
    static PENDING_CUSTOM_ARG: std::cell::RefCell<Option<crate::lua::LuaValue>> =
        const { std::cell::RefCell::new(None) };
}

/// Release all thread-local JIT execution arenas, scratch buffers, and L1 cached templates on the
/// calling thread, and retire any unused active W^X slab in `JitPageArena::global`.
pub fn release_current_thread_jit_scratch() {
    HOST_DYN_SCRATCH.with(|cell| {
        if let Ok(mut pools) = cell.try_borrow_mut() {
            *pools = (Vec::new(), Vec::new(), Vec::new());
        }
    });
    PENDING_CUSTOM_ARG.with(|cell| {
        if let Ok(mut arg) = cell.try_borrow_mut() {
            *arg = None;
        }
    });
    cache::clear_current_thread_l1_cache();
    #[cfg(all(feature = "jit", not(target_family = "wasm")))]
    crate::jit::backend::JitPageArena::global().release_unused_slabs();
}

/// Compile a Tier-A [`MutatorIrProgram`] for the active host target (Cranelift on 64-bit native
/// CPUs; unboxed WebAssembly 2.0 JIT on `wasm32`; defers to Tier-B portable-IR interpreter when
/// the `jit` feature is disabled).
pub fn compile_ir_for_target(ir: MutatorIrProgram) -> Result<CompiledJitMutator, JitMutatorError> {
    #[cfg(all(feature = "jit", not(target_family = "wasm")))]
    {
        compile_ir_to_cranelift(ir)
    }
    #[cfg(all(feature = "jit", target_family = "wasm"))]
    {
        wasm_tier_a::compile_ir_for_wasm(ir)
    }
    #[cfg(not(feature = "jit"))]
    {
        let _ = ir;
        Err(JitMutatorError::UnsupportedConstruct(String::from(
            "JIT backend disabled (`jit` feature off); falling back to Tier-B portable IR interpreter",
        )))
    }
}

/// Compile a Tier-B [`general::GeneralIrProgram`] for the active host target (Cranelift on 64-bit
/// native CPUs; dynamic WebAssembly 2.0 JIT with automatic IR interpreter fallback on `wasm32`;
/// pure portable-IR interpreter when the `jit` feature is disabled).
pub(crate) fn compile_general_for_target(
    ir: general::GeneralIrProgram,
) -> Result<CompiledJitMutator, JitMutatorError> {
    #[cfg(all(feature = "jit", not(target_family = "wasm")))]
    {
        general::codegen::compile_general_to_cranelift(ir)
    }
    #[cfg(all(feature = "jit", target_family = "wasm"))]
    {
        general::wasm_codegen::compile_general_for_wasm(ir)
    }
    #[cfg(not(feature = "jit"))]
    {
        general::validate::validate_general_program(&ir)?;
        Ok(CompiledJitMutator::from_general_interpreted(ir))
    }
}

/// Immutable code, constants, and executable slots shared by cloned [`CompiledJitMutator`] instances.
pub(crate) struct CompiledMutatorShared {
    #[cfg(all(feature = "jit", not(target_family = "wasm")))]
    pub(crate) slot: Option<ExecutableSlabSlot>,
    #[cfg(feature = "jit")]
    pub(crate) wasm_slots: Vec<WasmJitSlot>,
    pub(crate) interp_program: Option<Arc<general::GeneralIrProgram>>,
    pub(crate) interp_sub_funcs: Vec<Arc<general::GeneralFuncIr>>,
    pub(crate) handle: CodePointerHandle,
    pub(crate) code_len: usize,
    pub(crate) num_dyn_bytes: u32,
    pub(crate) num_int_lists: u32,
    pub(crate) constants: Vec<Vec<u8>>,
    pub(crate) static_tables: Vec<general::StaticTableTemplate>,
    pub(crate) snippet_pools: Vec<Vec<Vec<u8>>>,
    pub(crate) error_messages: Vec<String>,
    pub(crate) uses_donors: bool,
    pub(crate) num_upvalues: u32,
    pub(crate) num_persistent_upvalues: u32,
    pub(crate) vararg_func_mask: u64,
    pub(crate) slow_call_func_mask: u64,
    pub(crate) vararg_subfuncs: Vec<bool>,
    pub(crate) slow_call_subfuncs: Vec<bool>,
    pub(crate) proto_captured_upvals: Vec<Vec<u32>>,
    #[cfg(all(feature = "jit", not(target_family = "wasm")))]
    pub(crate) sub_func_slots: Vec<Option<ExecutableSlabSlot>>,
    pub(crate) sub_func_ptrs: Vec<usize>,
}

impl Drop for CompiledMutatorShared {
    fn drop(&mut self) {
        #[cfg(all(feature = "jit", not(target_family = "wasm")))]
        {
            let has_subs = self.sub_func_slots.iter().any(Option::is_some);
            if has_subs {
                let mut batch: Vec<ExecutableSlabSlot> =
                    Vec::with_capacity(1 + self.sub_func_slots.len());
                if let Some(s) = self.slot.take() {
                    batch.push(s);
                }
                batch.extend(self.sub_func_slots.drain(..).flatten());
                ExecutableSlabSlot::drop_batch(batch);
            }
        }
        #[cfg(feature = "jit")]
        if self.wasm_slots.len() > 1 {
            WasmJitSlot::drop_batch(core::mem::take(&mut self.wasm_slots));
        }
    }
}

/// Native x86-64 Cranelift-compiled mutator published in `JitPageArena` W^X slab memory.
pub struct CompiledJitMutator {
    instance_id: u64,
    entry: *const u8,
    may_resize: bool,
    is_general_tier: bool,
    byte_table_mode: bool,
    pub(crate) unaliased_buf: bool,
    uses_cross_call_state: bool,
    uses_testcase_state: bool,
    pub(crate) shared: Arc<CompiledMutatorShared>,
    pub(crate) host_registry: Option<crate::lua::LuaHostRegistry>,
    default_state: Mutex<JitStateMap>,
}

// SAFETY: `entry` points to an immutable W^X RX slot owned by `shared` that reads/writes
// only the caller-provided `JitMutatorContext` on the stack, and `LuaHostRegistry` is `Send + Sync`.
unsafe impl Send for CompiledJitMutator {}
// SAFETY: Shared references execute on isolated caller buffers/contexts without mutating `shared`.
unsafe impl Sync for CompiledJitMutator {}

impl core::fmt::Debug for CompiledJitMutator {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CompiledJitMutator")
            .field("instance_id", &self.instance_id)
            .field("handle", &self.shared.handle)
            .field("code_len", &self.shared.code_len)
            .field("may_resize", &self.may_resize)
            .field("uses_donors", &self.shared.uses_donors)
            .field("is_general_tier", &self.is_general_tier)
            .field("uses_cross_call_state", &self.uses_cross_call_state)
            .field("uses_testcase_state", &self.uses_testcase_state)
            .finish()
    }
}

impl CompiledJitMutator {
    /// Clone this compiled mutator template into a fresh instance with a distinct `instance_id`
    /// and an isolated `default_state` via a single `Arc` bump in $O(1)$ time.
    #[inline]
    #[must_use]
    pub fn clone_fresh_instance(&self) -> Self {
        Self {
            instance_id: next_mutator_instance_id(),
            entry: self.entry,
            may_resize: self.may_resize,
            is_general_tier: self.is_general_tier,
            byte_table_mode: self.byte_table_mode,
            unaliased_buf: self.unaliased_buf,
            uses_cross_call_state: self.uses_cross_call_state,
            uses_testcase_state: self.uses_testcase_state,
            shared: Arc::clone(&self.shared),
            host_registry: self.host_registry.clone(),
            default_state: Mutex::new(JitStateMap::new()),
        }
    }

    /// Bind a live [`crate::lua::LuaHostRegistry`] handle onto this compiled mutator instance.
    #[inline]
    #[must_use]
    pub(crate) fn with_host_registry(mut self, host: crate::lua::LuaHostRegistry) -> Self {
        self.host_registry = Some(host);
        self
    }

    /// Return the unique monotonic instance identifier of this [`CompiledJitMutator`].
    #[must_use]
    pub const fn instance_id(&self) -> u64 {
        self.instance_id
    }

    /// Return the W^X RX entry pointer inside `JitPageArena`.
    #[must_use]
    pub const fn entry_ptr(&self) -> *const u8 {
        self.entry
    }

    /// Return the active [`crate::ExecutionMode`] backing this compiled mutator (`NativeJit`,
    /// `WasmJit`, or `Interpreter`).
    #[must_use]
    pub fn execution_mode(&self) -> crate::ExecutionMode {
        if self.shared.interp_program.is_some() {
            return crate::ExecutionMode::Interpreter;
        }
        #[cfg(feature = "jit")]
        if !self.shared.wasm_slots.is_empty() {
            return crate::ExecutionMode::WasmJit;
        }
        crate::ExecutionMode::NativeJit
    }

    #[inline]
    pub(crate) fn invoke_main_entry(&self, ctx: &mut JitMutatorContext) -> u64 {
        if let Some(ref ir) = self.shared.interp_program {
            return general::interp::eval_interpreted_main(ctx, ir);
        }
        // SAFETY: `self.entry` is a published W^X RX pointer (native) or Wasm indirect-table
        // index owned by `self.shared`.
        let func: extern "C" fn(*mut JitMutatorContext) -> u64 =
            unsafe { core::mem::transmute(self.entry) };
        func(ctx)
    }

    /// Publish emitted Cranelift machine code bytes into a `64`-byte aligned W^X RX slab slot.
    ///
    /// # Safety
    /// `code_bytes` must be valid native `JitEntry` machine code emitted for `ir`.
    #[cfg(all(feature = "jit", not(target_family = "wasm")))]
    pub(crate) unsafe fn from_emitted_bytes(
        code_bytes: &[u8],
        ir: MutatorIrProgram,
    ) -> Result<Self, JitMutatorError> {
        let slot = ExecutableSlabSlot::new(code_bytes)
            .map_err(|e| JitMutatorError::CodegenError(e.to_string()))?;
        let handle = slot.handle();
        let entry = slot.as_ptr();
        let uses_donors = ir.uses_donors();
        let (uses_cross_call_state, uses_testcase_state) = ir.state_usage();
        let may_resize = ir.may_resize
            || ir.num_dyn_bytes > 0
            || ir.num_int_lists > 0
            || uses_cross_call_state
            || uses_testcase_state;

        Ok(Self {
            instance_id: next_mutator_instance_id(),
            entry,
            may_resize,
            is_general_tier: false,
            byte_table_mode: false,
            unaliased_buf: false,
            uses_cross_call_state,
            uses_testcase_state,
            shared: Arc::new(CompiledMutatorShared {
                slot: Some(slot),
                wasm_slots: Vec::new(),
                interp_program: None,
                interp_sub_funcs: Vec::new(),
                handle,
                code_len: code_bytes.len(),
                num_dyn_bytes: ir.num_dyn_bytes,
                num_int_lists: ir.num_int_lists,
                constants: ir.constants,
                static_tables: Vec::new(),
                snippet_pools: ir.snippet_pools,
                error_messages: ir.error_messages,
                uses_donors,
                num_upvalues: 0,
                num_persistent_upvalues: 0,
                vararg_func_mask: 0,
                slow_call_func_mask: 0,
                vararg_subfuncs: Vec::new(),
                slow_call_subfuncs: Vec::new(),
                proto_captured_upvals: Vec::new(),
                sub_func_slots: Vec::new(),
                sub_func_ptrs: Vec::new(),
            }),
            host_registry: None,
            default_state: Mutex::new(JitStateMap::new()),
        })
    }

    /// Assemble a [`CompiledJitMutator`] from pre-published W^X [`ExecutableSlabSlot`]s.
    ///
    /// # Safety
    /// `main_slot` and `sub_func_ptrs` must be valid Cranelift machine code backed by `sub_slots`.
    #[cfg(all(feature = "jit", not(target_family = "wasm")))]
    pub(crate) unsafe fn from_general_published_slots(
        slot: ExecutableSlabSlot,
        (main_len, unaliased_buf): (usize, bool),
        ir: general::GeneralIrProgram,
        static_tables: Vec<general::StaticTableTemplate>,
        sub_slots: Vec<Option<ExecutableSlabSlot>>,
        sub_func_ptrs: Vec<usize>,
    ) -> Self {
        let handle = slot.handle();
        let entry = slot.as_ptr();
        let sub_bytes_total: usize = sub_slots.iter().flatten().map(ExecutableSlabSlot::len).sum();
        let vararg_func_mask = ir.vararg_subfunc_mask();
        let slow_call_func_mask = ir.slow_call_subfunc_mask();
        let vararg_subfuncs = ir.vararg_subfuncs();
        let slow_call_subfuncs = ir.slow_call_subfuncs();
        let proto_captured_upvals = general::rebase::compute_program_captured_upvals(&ir, 0);
        let uses_cross_call_state = ir.uses_cross_call_state || ir.num_persistent_upvalues > 0;
        let uses_testcase_state = ir.uses_testcase_state;
        Self {
            instance_id: next_mutator_instance_id(),
            entry,
            may_resize: true,
            is_general_tier: true,
            byte_table_mode: false,
            unaliased_buf,
            uses_cross_call_state,
            uses_testcase_state,
            shared: Arc::new(CompiledMutatorShared {
                slot: Some(slot),
                wasm_slots: Vec::new(),
                interp_program: None,
                interp_sub_funcs: Vec::new(),
                handle,
                code_len: main_len.saturating_add(sub_bytes_total),
                num_dyn_bytes: 0,
                num_int_lists: 0,
                constants: ir.constants,
                static_tables,
                snippet_pools: Vec::new(),
                error_messages: Vec::new(),
                uses_donors: ir.uses_donors,
                num_upvalues: ir.num_upvalues,
                num_persistent_upvalues: ir.num_persistent_upvalues,
                vararg_func_mask,
                slow_call_func_mask,
                vararg_subfuncs,
                slow_call_subfuncs,
                proto_captured_upvals,
                sub_func_slots: sub_slots,
                sub_func_ptrs,
            }),
            host_registry: None,
            default_state: Mutex::new(JitStateMap::new()),
        }
    }

    /// Assemble a Tier-A [`CompiledJitMutator`] backed by a live WebAssembly [`WasmJitSlot`].
    #[cfg(feature = "jit")]
    pub(crate) fn from_tier_a_wasm_slot(
        entry_addr: usize,
        code_len: usize,
        ir: MutatorIrProgram,
        wasm_slots: Vec<WasmJitSlot>,
    ) -> Self {
        let handle = wasm_slots[0].handle();
        let uses_donors = ir.uses_donors();
        let (uses_cross_call_state, uses_testcase_state) = ir.state_usage();
        let may_resize = ir.may_resize
            || ir.num_dyn_bytes > 0
            || ir.num_int_lists > 0
            || uses_cross_call_state
            || uses_testcase_state;
        Self {
            instance_id: next_mutator_instance_id(),
            entry: core::ptr::without_provenance(entry_addr),
            may_resize,
            is_general_tier: false,
            byte_table_mode: false,
            unaliased_buf: false,
            uses_cross_call_state,
            uses_testcase_state,
            shared: Arc::new(CompiledMutatorShared {
                #[cfg(not(target_family = "wasm"))]
                slot: None,
                wasm_slots,
                interp_program: None,
                interp_sub_funcs: Vec::new(),
                handle,
                code_len,
                num_dyn_bytes: ir.num_dyn_bytes,
                num_int_lists: ir.num_int_lists,
                constants: ir.constants,
                static_tables: Vec::new(),
                snippet_pools: ir.snippet_pools,
                error_messages: ir.error_messages,
                uses_donors,
                num_upvalues: 0,
                num_persistent_upvalues: 0,
                vararg_func_mask: 0,
                slow_call_func_mask: 0,
                vararg_subfuncs: Vec::new(),
                slow_call_subfuncs: Vec::new(),
                proto_captured_upvals: Vec::new(),
                #[cfg(not(target_family = "wasm"))]
                sub_func_slots: Vec::new(),
                sub_func_ptrs: Vec::new(),
            }),
            host_registry: None,
            default_state: Mutex::new(JitStateMap::new()),
        }
    }

    /// Assemble a Tier-B [`CompiledJitMutator`] backed by live WebAssembly [`WasmJitSlot`]s.
    #[cfg(feature = "jit")]
    pub(crate) fn from_general_wasm_slots(
        entry_addr: usize,
        code_len: usize,
        ir: general::GeneralIrProgram,
        wasm_slots: Vec<WasmJitSlot>,
        sub_func_ptrs: Vec<usize>,
    ) -> Self {
        let handle = wasm_slots[0].handle();
        let vararg_func_mask = ir.vararg_subfunc_mask();
        let slow_call_func_mask = ir.slow_call_subfunc_mask();
        let vararg_subfuncs = ir.vararg_subfuncs();
        let slow_call_subfuncs = ir.slow_call_subfuncs();
        let proto_captured_upvals = general::rebase::compute_program_captured_upvals(&ir, 0);
        let uses_cross_call_state = ir.uses_cross_call_state || ir.num_persistent_upvalues > 0;
        let uses_testcase_state = ir.uses_testcase_state;
        Self {
            instance_id: next_mutator_instance_id(),
            entry: core::ptr::without_provenance(entry_addr),
            may_resize: true,
            is_general_tier: true,
            byte_table_mode: false,
            unaliased_buf: false,
            uses_cross_call_state,
            uses_testcase_state,
            shared: Arc::new(CompiledMutatorShared {
                #[cfg(not(target_family = "wasm"))]
                slot: None,
                wasm_slots,
                interp_program: None,
                interp_sub_funcs: Vec::new(),
                handle,
                code_len,
                num_dyn_bytes: 0,
                num_int_lists: 0,
                constants: ir.constants,
                static_tables: Vec::new(),
                snippet_pools: Vec::new(),
                error_messages: Vec::new(),
                uses_donors: ir.uses_donors,
                num_upvalues: ir.num_upvalues,
                num_persistent_upvalues: ir.num_persistent_upvalues,
                vararg_func_mask,
                slow_call_func_mask,
                vararg_subfuncs,
                slow_call_subfuncs,
                proto_captured_upvals,
                #[cfg(not(target_family = "wasm"))]
                sub_func_slots: Vec::new(),
                sub_func_ptrs,
            }),
            host_registry: None,
            default_state: Mutex::new(JitStateMap::new()),
        }
    }

    /// Assemble a Tier-B [`CompiledJitMutator`] executing via the portable IR interpreter fallback.
    pub(crate) fn from_general_interpreted(mut ir: general::GeneralIrProgram) -> Self {
        let vararg_func_mask = ir.vararg_subfunc_mask();
        let vararg_subfuncs = ir.vararg_subfuncs();
        let slow_call_subfuncs = vec![true; ir.sub_funcs.len()];
        let slow_call_func_mask =
            if ir.sub_funcs.len() >= 64 { u64::MAX } else { (1u64 << ir.sub_funcs.len()) - 1 };
        let proto_captured_upvals = general::rebase::compute_program_captured_upvals(&ir, 0);
        let uses_cross_call_state = ir.uses_cross_call_state || ir.num_persistent_upvalues > 0;
        let uses_testcase_state = ir.uses_testcase_state;
        let uses_donors = ir.uses_donors;
        let num_upvalues = ir.num_upvalues;
        let num_persistent_upvalues = ir.num_persistent_upvalues;
        let constants = core::mem::take(&mut ir.constants);
        let mut interp_sub_funcs = Vec::with_capacity(ir.sub_funcs.len());
        let mut sub_func_ptrs = vec![0usize; ir.sub_funcs.len()];
        for (idx, sf) in ir.sub_funcs.iter().enumerate() {
            let empty =
                sf.stmts.is_empty() && sf.local_upvals.is_empty() && sf.param_upvals.is_empty();
            if !empty {
                let slot = interp_sub_funcs.len();
                interp_sub_funcs.push(Arc::new(sf.clone()));
                sub_func_ptrs[idx] = general::interp::INTERP_SUBFUNC_BIT | slot;
            }
        }
        Self {
            instance_id: next_mutator_instance_id(),
            entry: core::ptr::null(),
            may_resize: true,
            is_general_tier: true,
            byte_table_mode: false,
            unaliased_buf: false,
            uses_cross_call_state,
            uses_testcase_state,
            shared: Arc::new(CompiledMutatorShared {
                #[cfg(all(feature = "jit", not(target_family = "wasm")))]
                slot: None,
                #[cfg(feature = "jit")]
                wasm_slots: Vec::new(),
                interp_program: Some(Arc::new(ir)),
                interp_sub_funcs,
                handle: CodePointerHandle(0),
                code_len: 0,
                num_dyn_bytes: 0,
                num_int_lists: 0,
                constants,
                static_tables: Vec::new(),
                snippet_pools: Vec::new(),
                error_messages: Vec::new(),
                uses_donors,
                num_upvalues,
                num_persistent_upvalues,
                vararg_func_mask,
                slow_call_func_mask,
                vararg_subfuncs,
                slow_call_subfuncs,
                proto_captured_upvals,
                #[cfg(all(feature = "jit", not(target_family = "wasm")))]
                sub_func_slots: Vec::new(),
                sub_func_ptrs,
            }),
            host_registry: None,
            default_state: Mutex::new(JitStateMap::new()),
        }
    }

    #[cfg(all(test, feature = "jit", not(target_family = "wasm")))]
    pub(crate) fn sub_func_ptrs(&self) -> &[usize] {
        &self.shared.sub_func_ptrs
    }

    /// Return the size in bytes of the emitted native x86-64 machine code.
    #[must_use]
    pub fn code_len(&self) -> usize {
        self.shared.code_len
    }

    /// Estimate the total resident memory footprint (machine code, constants, static tables, and slot leases).
    #[must_use]
    pub fn footprint_bytes(&self) -> usize {
        let const_bytes: usize =
            self.shared.constants.iter().map(|c| c.len().saturating_add(24)).sum();
        let table_bytes: usize = self
            .shared
            .static_tables
            .iter()
            .map(|t| t.array.len().saturating_mul(16) + t.map.len().saturating_mul(32) + 48)
            .sum();
        let interp_ir_bytes: usize = self
            .shared
            .interp_sub_funcs
            .iter()
            .map(|f| f.stmts.len().saturating_mul(64) + 128)
            .sum();
        #[cfg(all(feature = "jit", not(target_family = "wasm")))]
        let sub_lease_bytes = self.shared.sub_func_slots.len().saturating_mul(128);
        #[cfg(all(feature = "jit", target_family = "wasm"))]
        let sub_lease_bytes = self.shared.wasm_slots.len().saturating_mul(64);
        #[cfg(not(feature = "jit"))]
        let sub_lease_bytes = 0usize;
        self.shared
            .code_len
            .saturating_add(const_bytes)
            .saturating_add(table_bytes)
            .saturating_add(interp_ir_bytes)
            .saturating_add(sub_lease_bytes)
    }

    /// Return `true` if this mutator may resize the input buffer (`patch`/`splice`/append).
    #[must_use]
    pub const fn may_resize(&self) -> bool {
        self.may_resize
    }

    /// Return `true` if this mutator references the corpus donor pool (`donor_slice`).
    #[must_use]
    pub fn uses_donors(&self) -> bool {
        self.shared.uses_donors
    }

    /// Return `true` if this mutator accesses cross-call state (`luafl.meta_*` or persistent preamble upvalues).
    #[must_use]
    pub const fn uses_cross_call_state(&self) -> bool {
        self.uses_cross_call_state
    }

    /// Return `true` if this mutator accesses per-testcase state (`luafl.tc_*`).
    #[must_use]
    pub const fn uses_testcase_state(&self) -> bool {
        self.uses_testcase_state
    }

    /// Return `true` if this mutator was compiled via the Tier-B general tagged-value arena
    /// rather than the Tier-A unboxed register-allocated mutator IR.
    #[must_use]
    pub const fn is_general_tier(&self) -> bool {
        self.is_general_tier
    }

    /// Configure whether the input buffer is marshaled as a 1-based Lua byte table (`LuaAbiMode::ByteTable`).
    #[must_use]
    pub const fn with_byte_table_abi(mut self, enabled: bool) -> Self {
        self.byte_table_mode = enabled;
        self
    }

    /// Return `true` if this mutator marshals `buf` as a 1-based Lua byte table (`LuaAbiMode::ByteTable`).
    #[must_use]
    pub const fn is_byte_table_abi(&self) -> bool {
        self.byte_table_mode
    }

    /// Return the number of persistent module-level preamble upvalues.
    #[must_use]
    pub fn num_persistent_upvalues(&self) -> u32 {
        self.shared.num_persistent_upvalues
    }

    /// Export a clone of this mutator's internal default cross-call state.
    #[must_use]
    pub fn export_default_state(&self) -> JitStateMap {
        self.default_state.lock().clone()
    }

    /// Replace this mutator's internal default cross-call state.
    pub fn import_default_state(&self, state: JitStateMap) {
        *self.default_state.lock() = state;
    }

    /// Execute the native Cranelift mutator directly on an in-place `&mut [u8]` slice when
    /// `!self.may_resize()` (zero heap allocations, zero copies).
    pub fn mutate_slice_in_place(
        &self,
        slice: &mut [u8],
        max_size: usize,
        seed: &mut u64,
        max_fuel: u32,
    ) -> Result<JitMutationOutcome, JitMutatorError> {
        if self.is_general_tier
            || self.may_resize
            || self.uses_cross_call_state
            || self.uses_testcase_state
        {
            return Err(JitMutatorError::UnsupportedConstruct(String::from(
                "mutate_slice_in_place requires a stateless fixed-size Tier-A mutator (!may_resize)",
            )));
        }
        let mut empty_buf = Vec::new();
        let mut host = HostBufferContext {
            buf: &mut empty_buf,
            is_slice_backed: true,
            donors: &[],
            constants: &self.shared.constants,
            snippet_pools: &self.shared.snippet_pools,
            dyn_bytes: &mut [],
            dyn_int_lists: &mut [],
            general_arena_ptr: None,
            cross_call_state: None,
            testcase_state: None,
            host_registry: None,
        };
        let slice_len = slice.len();
        let mut ctx = JitMutatorContext::new(
            slice.as_mut_ptr(),
            slice_len,
            max_size,
            *seed,
            i64::from(max_fuel.max(1)),
            (&raw mut host).cast::<c_void>(),
        );

        let status = self.invoke_main_entry(&mut ctx);
        *seed = ctx.seed;
        self.interpret_status(status, &ctx, max_fuel)
    }

    /// Execute the native Cranelift mutator on a resizable `Vec<u8>` buffer with donor pool access.
    pub fn mutate_vec_in_place(
        &self,
        buf: &mut Vec<u8>,
        max_size: usize,
        seed: &mut u64,
        max_fuel: u32,
        donors: &[Vec<u8>],
    ) -> Result<JitMutationOutcome, JitMutatorError> {
        let mut temp_tc = JitStateMap::new();
        let tc_opt = self.uses_testcase_state.then_some(&mut temp_tc);
        if self.uses_cross_call_state {
            let mut default_guard = self.default_state.lock();
            return self.mutate_vec_with_states_in_place(
                buf,
                max_size,
                seed,
                max_fuel,
                donors,
                (Some(&mut *default_guard), tc_opt),
            );
        }
        self.mutate_vec_with_states_in_place(buf, max_size, seed, max_fuel, donors, (None, tc_opt))
    }

    /// Execute the native Cranelift mutator directly on `buf` with explicit `(cross_call_state, testcase_state)`.
    pub fn mutate_vec_with_states_in_place(
        &self,
        buf: &mut Vec<u8>,
        max_size: usize,
        seed: &mut u64,
        max_fuel: u32,
        donors: &[Vec<u8>],
        states: (Option<&mut JitStateMap>, Option<&mut JitStateMap>),
    ) -> Result<JitMutationOutcome, JitMutatorError> {
        self.execute_vec_with_states_inner(buf, (max_size, max_fuel), seed, donors, states, None)
    }

    fn interpret_status(
        &self,
        status: u64,
        ctx: &JitMutatorContext,
        max_fuel: u32,
    ) -> Result<JitMutationOutcome, JitMutatorError> {
        match status {
            JIT_STATUS_MUTATED => Ok(JitMutationOutcome::Mutated),
            JIT_STATUS_SKIPPED => {
                if ctx.mutated != 0 {
                    Ok(JitMutationOutcome::Mutated)
                } else {
                    Ok(JitMutationOutcome::Skipped)
                }
            }
            JIT_STATUS_TIMEOUT => Err(JitMutatorError::Timeout { max_fuel }),
            JIT_STATUS_RUNTIME_ERROR => {
                let msg = self
                    .shared
                    .error_messages
                    .get(ctx.error_code as usize)
                    .cloned()
                    .unwrap_or_else(|| String::from("runtime error in JIT mutator"));
                Err(JitMutatorError::RuntimeError(msg))
            }
            other => Err(JitMutatorError::RuntimeError(format!("unexpected JIT status {other}"))),
        }
    }
}
