//! Warm hot-loop JIT micro-benchmarking, Cranelift VCode/CLIF disassembly capture,
//! and symbolized runtime-helper profiling (`boajit::jit::mutator_jit::jit_profile`).

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub mod symbols;

use std::cell::RefCell;
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
use std::collections::BTreeMap;
use std::ffi::c_void;
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
use std::path::Path;
use std::time::Duration;
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
use std::time::Instant;

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
use cranelift_codegen::control::ControlPlane;
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
use cranelift_codegen::Context;
use serde::{Deserialize, Serialize};

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub use self::symbols::{symbolize_disasm_and_count_helpers, JitHelperCallStat};
#[cfg(any(not(feature = "jit"), target_family = "wasm"))]
/// Count of static call-sites targeting a specific runtime helper function.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JitHelperCallStat {
    /// Symbolized helper function name.
    pub symbol_name: String,
    /// Number of call-sites targeting this helper.
    pub call_sites: usize,
}
use super::{
    general, state_store, CompiledJitMutator, HostBufferContext, HostDynScratchPools,
    JitMutationOutcome, JitMutatorContext, JitMutatorError, JitStateMap, GENERAL_ARENA_POOL_SLOTS,
    HOST_DYN_SCRATCH, JIT_STATUS_RUNTIME_ERROR, PENDING_CUSTOM_ARG,
};

/// Minimum iterations executed in a warm benchmark before checking the wall-clock deadline.
pub const MIN_HOT_LOOP_BENCH_ITERATIONS: u32 = 8;
/// Default warm hot-loop iteration count.
pub const DEFAULT_HOT_LOOP_BENCH_ITERATIONS: u32 = 2_000;
/// Maximum warm hot-loop iteration count per benchmark call.
pub const MAX_HOT_LOOP_BENCH_ITERATIONS: u32 = 20_000;
/// Default maximum wall-clock budget for a warm hot-loop benchmark (`50 ms`).
pub const DEFAULT_BENCH_WALL_BUDGET_MS: u64 = 50;
/// Default instruction/loop fuel budget per benchmarked call.
pub const DEFAULT_BENCH_MAX_FUEL: u32 = 200_000;
/// Default `max_size` passed to benchmarked mutators (`64 KiB`).
pub const DEFAULT_BENCH_MAX_SIZE: usize = 65_536;
/// Deterministic initial SplitMix64 seed for reproducible hot-loop benchmarking.
pub const DEFAULT_BENCH_PRNG_SEED: u64 = 0x517C_C1B7_2722_0A95;

/// Cranelift execution tier selected for a compiled Lua mutator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum JitTierKind {
    /// Unboxed register-allocated scalar/byte IR mutating `&mut [u8]` directly in-place (`0` allocs).
    TierAUnboxedInPlace,
    /// Unboxed register-allocated IR with host buffer-resizing helpers (`patch`/`splice`).
    TierAUnboxedResizing,
    /// General tagged-`DynVal` multi-function arena tier (`tables`, closures, `pcall`, recursion).
    TierBGeneralArena,
}

impl JitTierKind {
    /// Human-readable canonical label for reports and prompts.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TierAUnboxedInPlace => "Tier-A Unboxed In-Place (zero-alloc)",
            Self::TierAUnboxedResizing => "Tier-A Unboxed Resizing",
            Self::TierBGeneralArena => "Tier-B General Tagged Arena",
        }
    }
}

/// Disassembly emission detail level for `profile_and_benchmark_lua_mutator_with_libs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum JitDisasmMode {
    /// Emit tier, instruction/block/spill counts, symbolized helper call histogram, and benchmark stats only.
    #[default]
    SummaryOnly,
    /// Include post-regalloc native x86-64 Cranelift VCode with symbolized helper call annotations.
    Vcode,
    /// Include pre-regalloc Cranelift SSA IR (`CLIF`) with symbolized helper call annotations.
    ClifIr,
    /// Include both Cranelift SSA IR and post-regalloc x86-64 VCode.
    Full,
}

/// Configuration options for `profile_and_benchmark_lua_mutator_with_libs`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JitBenchmarkOptions {
    /// Requested hot-loop iterations (`0` skips runtime execution and only inspects emitted code).
    pub iterations: u32,
    /// Maximum wall-clock time spent inside the measured loop.
    pub max_wall_time: Duration,
    /// Per-call instruction/loop fuel cap.
    pub max_fuel: u32,
    /// Maximum output buffer size (`max_size` argument).
    pub max_size: usize,
    /// Initial deterministic PRNG seed.
    pub seed: u64,
    /// Emitted-code verbosity mode.
    pub disasm_mode: JitDisasmMode,
}

impl Default for JitBenchmarkOptions {
    fn default() -> Self {
        Self {
            iterations: DEFAULT_HOT_LOOP_BENCH_ITERATIONS,
            max_wall_time: Duration::from_millis(DEFAULT_BENCH_WALL_BUDGET_MS),
            max_fuel: DEFAULT_BENCH_MAX_FUEL,
            max_size: DEFAULT_BENCH_MAX_SIZE,
            seed: DEFAULT_BENCH_PRNG_SEED,
            disasm_mode: JitDisasmMode::SummaryOnly,
        }
    }
}

/// Emitted Cranelift IR, VCode disassembly, and static metrics for a single compiled function.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JitFunctionProfile {
    /// Function index (`0`/`1` = entry `main`, `>= 1` in Tier-B = compiled local sub-function).
    pub func_idx: u32,
    /// Display label (`"entry"` or `"sub_fn_<N>"`).
    pub label: String,
    /// Native x86-64 machine code byte length.
    pub code_bytes: usize,
    /// Count of emitted VCode machine instructions.
    pub instruction_count: usize,
    /// Count of Cranelift CFG basic blocks.
    pub block_count: usize,
    /// Explicit Cranelift stack slot bytes allocated in this function.
    pub stack_slot_bytes: u32,
    /// Symbolized `boajit` runtime helper call-sites inside this function.
    pub helper_calls: Vec<JitHelperCallStat>,
    /// Annotated post-regalloc x86-64 VCode listing (when requested by [`JitDisasmMode`]).
    pub vcode: Option<String>,
    /// Annotated Cranelift SSA IR listing (when requested by [`JitDisasmMode`]).
    pub clif_ir: Option<String>,
}

/// Measured warm hot-loop micro-benchmark statistics for a [`CompiledJitMutator`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JitHotLoopBenchmark {
    /// Actual measured iterations executed after warmup.
    pub iterations: u32,
    /// Unmeasured warmup iterations executed prior to timing.
    pub warmup_iterations: u32,
    /// Calls returning `JitMutationOutcome::Mutated`.
    pub mutated_count: u32,
    /// Calls returning `JitMutationOutcome::Skipped`.
    pub skipped_count: u32,
    /// Calls hitting loop/instruction fuel exhaustion.
    pub timeout_count: u32,
    /// Calls raising a runtime error.
    pub runtime_error_count: u32,
    /// Minimum single-call latency in nanoseconds.
    pub min_ns: u64,
    /// Median (`p50`) single-call latency in nanoseconds.
    pub p50_ns: u64,
    /// 95th-percentile (`p95`) single-call latency in nanoseconds.
    pub p95_ns: u64,
    /// Maximum single-call latency in nanoseconds.
    pub max_ns: u64,
    /// Mean single-call latency in nanoseconds.
    pub mean_ns: u64,
    /// Total measured hot-loop wall time in nanoseconds.
    pub total_elapsed_ns: u64,
    /// Measured throughput in calls per second.
    pub calls_per_sec: f64,
    /// Mean loop/instruction fuel consumed per call.
    pub mean_fuel_consumed: u64,
    /// Maximum loop/instruction fuel consumed across calls.
    pub max_fuel_consumed: u64,
    /// Peak dynamic byte-strings allocated in a single Tier-B call (`0` in Tier-A).
    pub peak_dyn_strings: usize,
    /// Peak dynamic Lua tables allocated in a single Tier-B call (`0` in Tier-A).
    pub peak_dyn_tables: usize,
    /// Mean output byte length across completed calls.
    pub mean_output_bytes: usize,
}

/// Complete static + dynamic JIT profile for a Lua mutator or library helper harness.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JitMutatorProfileReport {
    /// Selected execution tier.
    pub tier: JitTierKind,
    /// Exact reason Tier-A lowered IR rejected the script when compiled via Tier-B, if applicable.
    pub tier_a_fallback_reason: Option<String>,
    /// Total native x86-64 machine code bytes across entry + sub-functions.
    pub total_code_bytes: usize,
    /// Total emitted machine instructions across all compiled functions.
    pub total_instructions: usize,
    /// Total CFG basic blocks across all compiled functions.
    pub total_blocks: usize,
    /// Number of compiled Tier-B local sub-functions (`0` when fully inlined or Tier-A).
    pub sub_function_count: usize,
    /// Interned constant byte-string count.
    pub constant_pool_count: usize,
    /// Total upvalue slot count (`0` in Tier-A).
    pub num_upvalues: u32,
    /// Persistent preamble upvalue count.
    pub num_persistent_upvalues: u32,
    /// Whether the mutator may resize `buf`.
    pub may_resize: bool,
    /// Whether the mutator reads corpus donors (`luafl.donor` / `donor_slice`).
    pub uses_donors: bool,
    /// Whether the mutator uses per-testcase state (`luafl.tc_*`).
    pub uses_testcase_state: bool,
    /// Whether the mutator uses cross-call state (`luafl.meta_*`).
    pub uses_cross_call_state: bool,
    /// Per-function static profiles and optional CLIF/VCode listings.
    pub functions: Vec<JitFunctionProfile>,
    /// Aggregated runtime-helper call-site counts across all compiled functions.
    pub aggregated_helper_calls: Vec<JitHelperCallStat>,
    /// Warm hot-loop micro-benchmark measurements (present when `opts.iterations > 0`).
    pub benchmark: Option<JitHotLoopBenchmark>,
}

#[derive(Default)]
struct ActiveCompileCapture {
    #[cfg(all(feature = "jit", not(target_family = "wasm")))]
    disasm_mode: JitDisasmMode,
    tier_a_fallback_reason: Option<String>,
    #[cfg(all(feature = "jit", not(target_family = "wasm")))]
    functions: Vec<JitFunctionProfile>,
}

thread_local! {
    static ACTIVE_JIT_CAPTURE: RefCell<Option<ActiveCompileCapture>> = const { RefCell::new(None) };
}

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
struct DisasmFlagResetGuard<'a> {
    ctx: &'a mut Context,
}

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
impl Drop for DisasmFlagResetGuard<'_> {
    fn drop(&mut self) {
        self.ctx.set_disasm(false);
    }
}

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
struct ActiveJitCaptureGuard {
    prev: Option<ActiveCompileCapture>,
}

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
impl ActiveJitCaptureGuard {
    fn arm(disasm_mode: JitDisasmMode) -> Self {
        let prev = ACTIVE_JIT_CAPTURE.with(|cell| {
            cell.borrow_mut().replace(ActiveCompileCapture {
                disasm_mode,
                tier_a_fallback_reason: None,
                functions: Vec::new(),
            })
        });
        Self { prev }
    }

    fn take_and_restore(mut self) -> ActiveCompileCapture {
        let prev = self.prev.take();
        ACTIVE_JIT_CAPTURE.with(|cell| {
            let mut slot = cell.borrow_mut();
            let cur = slot.take().unwrap_or_default();
            *slot = prev;
            cur
        })
    }
}

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
impl Drop for ActiveJitCaptureGuard {
    fn drop(&mut self) {
        let prev = self.prev.take();
        ACTIVE_JIT_CAPTURE.with(|cell| {
            if let Ok(mut slot) = cell.try_borrow_mut() {
                *slot = prev;
            }
        });
    }
}

struct PendingCustomArgGuard {
    prev: Option<crate::lua::LuaValue>,
    active: bool,
}

impl PendingCustomArgGuard {
    fn arm(enabled: bool, arg: &crate::lua::LuaValue) -> Self {
        if !enabled {
            return Self { prev: None, active: false };
        }
        let prev = PENDING_CUSTOM_ARG.with(|c| c.borrow_mut().replace(arg.clone()));
        Self { prev, active: true }
    }
}

impl Drop for PendingCustomArgGuard {
    fn drop(&mut self) {
        if self.active {
            let prev = self.prev.take();
            PENDING_CUSTOM_ARG.with(|c| {
                if let Ok(mut slot) = c.try_borrow_mut() {
                    *slot = prev;
                }
            });
        }
    }
}

/// Borrow thread-local scratch pools re-entrancy-safely, falling back to a temporary owned
/// scratch tuple if a host callback re-enters JIT execution on the same thread.
#[inline]
fn with_host_dyn_scratch<R>(f: impl FnOnce(&mut HostDynScratchPools, bool) -> R) -> R {
    HOST_DYN_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            f(&mut guard, false)
        } else {
            let mut nested: HostDynScratchPools = (Vec::new(), Vec::new(), Vec::new());
            f(&mut nested, true)
        }
    })
}

/// Return `true` when thread-local Cranelift disassembly capture is active.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
#[inline]
#[must_use]
pub(crate) fn is_jit_profile_capture_active() -> bool {
    ACTIVE_JIT_CAPTURE.with(|c| c.borrow().is_some())
}

/// Record why Tier-A unboxed lowering declined a script when JIT profiling capture is active.
pub(crate) fn record_tier_a_fallback_reason(reason: impl Into<String>) {
    ACTIVE_JIT_CAPTURE.with(|cell| {
        if let Some(cap) = cell.borrow_mut().as_mut() {
            if cap.tier_a_fallback_reason.is_none() {
                cap.tier_a_fallback_reason = Some(reason.into());
            }
        }
    });
}

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
fn count_vcode_instructions(vcode: &str) -> usize {
    vcode
        .lines()
        .filter(|line| {
            let trimmed = line.trim();
            !trimmed.is_empty()
                && !trimmed.ends_with(':')
                && !trimmed.starts_with("block")
                && !trimmed.starts_with(';')
        })
        .count()
}

/// Compile `clif_ctx` through Cranelift, capturing VCode/CLIF disassembly only when
/// [`profile_and_benchmark_lua_mutator_with_libs`] has armed thread-local capture.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) fn compile_clif_with_optional_capture(
    clif_ctx: &mut Context,
    isa: &dyn cranelift_codegen::isa::TargetIsa,
    func_idx: u32,
) -> Result<Vec<u8>, JitMutatorError> {
    let capture_mode = ACTIVE_JIT_CAPTURE.with(|c| c.borrow().as_ref().map(|s| s.disasm_mode));
    let Some(mode) = capture_mode else {
        let mut ctrl_plane = ControlPlane::default();
        clif_ctx
            .compile(isa, &mut ctrl_plane)
            .map_err(|e| JitMutatorError::CodegenError(format!("{e:?}")))?;
        let buffer = clif_ctx.compiled_code().ok_or_else(|| {
            JitMutatorError::CodegenError(String::from("Cranelift produced no compiled buffer"))
        })?;
        if !buffer.buffer.relocs().is_empty() {
            return Err(JitMutatorError::CodegenError(String::from(
                "Cranelift mutator codegen produced non-empty relocations (violates W^X reloc-free contract)",
            )));
        }
        return Ok(buffer.code_buffer().to_vec());
    };

    let raw_clif = clif_ctx.func.display().to_string();
    let block_count = clif_ctx.func.layout.blocks().count();
    let stack_slot_bytes: u32 =
        clif_ctx.func.sized_stack_slots.values().map(|slot| slot.size).sum();
    let guard = DisasmFlagResetGuard { ctx: clif_ctx };
    guard.ctx.set_disasm(true);
    let mut ctrl_plane = ControlPlane::default();
    guard
        .ctx
        .compile(isa, &mut ctrl_plane)
        .map_err(|e| JitMutatorError::CodegenError(format!("{e:?}")))?;
    let buffer = guard.ctx.compiled_code().ok_or_else(|| {
        JitMutatorError::CodegenError(String::from("Cranelift produced no compiled buffer"))
    })?;
    if !buffer.buffer.relocs().is_empty() {
        return Err(JitMutatorError::CodegenError(String::from(
            "Cranelift mutator codegen produced non-empty relocations (violates W^X reloc-free contract)",
        )));
    }
    let code_vec = buffer.code_buffer().to_vec();
    let raw_vcode = buffer.vcode.clone().unwrap_or_default();
    drop(guard);

    let (ann_vcode, vcode_helpers) = symbolize_disasm_and_count_helpers(&raw_vcode);
    let (ann_clif, clif_helpers) = symbolize_disasm_and_count_helpers(&raw_clif);
    let helper_calls = if !vcode_helpers.is_empty() { vcode_helpers } else { clif_helpers };
    let inst_count = count_vcode_instructions(&raw_vcode);
    let label = if func_idx == 0 { String::from("entry") } else { format!("fn_{func_idx}") };
    let (keep_vcode, keep_clif) = match mode {
        JitDisasmMode::SummaryOnly => (None, None),
        JitDisasmMode::Vcode => (Some(ann_vcode), None),
        JitDisasmMode::ClifIr => (None, Some(ann_clif)),
        JitDisasmMode::Full => (Some(ann_vcode), Some(ann_clif)),
    };
    ACTIVE_JIT_CAPTURE.with(|cell| {
        if let Some(cap) = cell.borrow_mut().as_mut() {
            cap.functions.push(JitFunctionProfile {
                func_idx,
                label,
                code_bytes: code_vec.len(),
                instruction_count: inst_count,
                block_count,
                stack_slot_bytes,
                helper_calls,
                vcode: keep_vcode,
                clif_ir: keep_clif,
            });
        }
    });
    Ok(code_vec)
}

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
#[derive(Debug, Clone, Copy, Default)]
struct ProfiledCallResources {
    fuel_consumed: u64,
    dyn_strings: usize,
    dyn_tables: usize,
}

fn select_or_alloc_arena(
    general_arenas: &mut Vec<general::GeneralHostArena>,
    instance_id: u64,
    is_nested: bool,
) -> &mut general::GeneralHostArena {
    if is_nested {
        if general_arenas.is_empty() {
            general_arenas.push(general::GeneralHostArena::default());
        }
        return &mut general_arenas[0];
    }
    if general_arenas.is_empty() {
        general_arenas.push(general::GeneralHostArena::default());
        return &mut general_arenas[0];
    }
    let slot = general::table_index::select_general_arena_slot(general_arenas, instance_id);
    if general_arenas[slot].seeded_mutator_id != instance_id
        && general_arenas[slot].seeded_mutator_id != 0
        && general_arenas.len() < GENERAL_ARENA_POOL_SLOTS
    {
        let old_len = general_arenas.len();
        let next_len = (old_len * 2).min(GENERAL_ARENA_POOL_SLOTS);
        general_arenas.resize_with(next_len, general::GeneralHostArena::default);
        return &mut general_arenas[old_len];
    }
    &mut general_arenas[slot]
}

impl CompiledJitMutator {
    fn prepare_general_arena_for_exec(
        &self,
        general_arena: &mut general::GeneralHostArena,
        buf_slice: &[u8],
        cross_call_state: Option<&JitStateMap>,
    ) -> Option<*mut general::GeneralHostArena> {
        if !self.is_general_tier {
            return None;
        }
        let was_swapped = general_arena.seeded_mutator_id != self.instance_id;
        general_arena.reset_with_constants(
            self.instance_id,
            &self.shared.constants,
            self.shared.num_upvalues,
            self.entry as usize,
            &self.shared.sub_func_ptrs,
        );
        if was_swapped || general_arena.static_tables.len() != self.shared.static_tables.len() {
            general_arena.static_tables.clone_from(&self.shared.static_tables);
        }
        general_arena.vararg_func_mask = self.shared.vararg_func_mask;
        if was_swapped || general_arena.vararg_subfuncs.len() != self.shared.vararg_subfuncs.len() {
            general_arena.vararg_subfuncs.clone_from(&self.shared.vararg_subfuncs);
        }
        if was_swapped
            || general_arena.slow_call_subfuncs.len() != self.shared.slow_call_subfuncs.len()
        {
            general_arena.slow_call_subfuncs.clone_from(&self.shared.slow_call_subfuncs);
        }
        if was_swapped
            || general_arena.proto_captured_upvals.len() != self.shared.proto_captured_upvals.len()
        {
            general_arena.proto_captured_upvals.clone_from(&self.shared.proto_captured_upvals);
        }
        general_arena.num_persistent_upvalues = self.shared.num_persistent_upvalues as usize;
        if was_swapped || general_arena.interp_sub_funcs.len() != self.shared.interp_sub_funcs.len()
        {
            general_arena.interp_sub_funcs.clone_from(&self.shared.interp_sub_funcs);
        }
        let custom_opt =
            PENDING_CUSTOM_ARG.with(|c| c.try_borrow_mut().ok().and_then(|mut s| s.take()));
        if let Some(custom_arg) = custom_opt {
            let arg_dyn = custom_arg.into_arena_val(general_arena, 0);
            general_arena.custom_input_val = Some(arg_dyn);
        } else if self.byte_table_mode {
            general_arena.init_buf_table(buf_slice);
        }
        state_store::hydrate_preamble_upvalues(
            general_arena,
            cross_call_state,
            self.shared.num_persistent_upvalues,
        );
        Some(&raw mut *general_arena)
    }

    fn init_exec_ctx(
        &self,
        (buf_ptr, buf_len, max_size): (*mut u8, usize, usize),
        (seed, initial_fuel): (u64, i64),
        host_ptr: *mut c_void,
        general_arena: &mut general::GeneralHostArena,
    ) -> JitMutatorContext {
        let mut ctx =
            JitMutatorContext::new(buf_ptr, buf_len, max_size, seed, initial_fuel, host_ptr);
        if self.is_general_tier {
            ctx.sync_arena_descriptors(general_arena);
            ctx.arm_direct_buf_view_if_eligible(
                general_arena,
                self.unaliased_buf,
                self.byte_table_mode,
            );
            ctx.sub_func_ptrs_ptr = self.shared.sub_func_ptrs.as_ptr();
            ctx.sub_func_count = self.shared.sub_func_ptrs.len().min(u32::MAX as usize) as u32;
            ctx.vararg_func_mask = self.shared.vararg_func_mask;
            ctx.slow_call_func_mask = self.shared.slow_call_func_mask;
            if let Some(tid) = general_arena.buf_table_id {
                general::runtime::update_ctx_table_cache(&mut ctx, general_arena, tid);
            }
        }
        ctx
    }

    fn mutate_vec_stateless_tier_a(
        &self,
        buf: &mut Vec<u8>,
        max_size: usize,
        seed: &mut u64,
        max_fuel: u32,
        donors: &[Vec<u8>],
        (cross_call_state, testcase_state): (Option<&mut JitStateMap>, Option<&mut JitStateMap>),
    ) -> Result<JitMutationOutcome, JitMutatorError> {
        let (buf_len, buf_ptr) = (buf.len(), buf.as_mut_ptr());
        let mut host = HostBufferContext {
            buf,
            is_slice_backed: false,
            donors,
            constants: &self.shared.constants,
            snippet_pools: &self.shared.snippet_pools,
            dyn_bytes: &mut [],
            dyn_int_lists: &mut [],
            general_arena_ptr: None,
            cross_call_state,
            testcase_state,
            host_registry: self.host_registry.as_ref(),
        };
        let mut ctx = JitMutatorContext::new(
            buf_ptr,
            buf_len,
            max_size,
            *seed,
            i64::from(max_fuel.max(1)),
            (&raw mut host).cast::<c_void>(),
        );
        let status = self.invoke_main_entry(&mut ctx);
        *seed = ctx.seed;
        let outcome = self.interpret_status(status, &ctx, max_fuel)?;
        if matches!(outcome, JitMutationOutcome::Mutated) && host.buf.len() > max_size {
            host.buf.truncate(max_size);
        }
        Ok(outcome)
    }

    pub(super) fn execute_vec_with_states_inner(
        &self,
        buf: &mut Vec<u8>,
        (max_size, max_fuel): (usize, u32),
        seed: &mut u64,
        donors: &[Vec<u8>],
        (cross_call_state, testcase_state): (Option<&mut JitStateMap>, Option<&mut JitStateMap>),
        export_ret: Option<&mut crate::lua::LuaValue>,
    ) -> Result<JitMutationOutcome, JitMutatorError> {
        if !self.may_resize
            && !self.uses_cross_call_state
            && !self.uses_testcase_state
            && !buf.is_empty()
            && buf.len() <= max_size
        {
            return self.mutate_slice_in_place(buf.as_mut_slice(), max_size, seed, max_fuel);
        }
        let (need_dyn, need_lists) =
            (self.shared.num_dyn_bytes as usize, self.shared.num_int_lists as usize);
        if !self.is_general_tier && need_dyn == 0 && need_lists == 0 {
            return self.mutate_vec_stateless_tier_a(
                buf,
                max_size,
                seed,
                max_fuel,
                donors,
                (cross_call_state, testcase_state),
            );
        }

        with_host_dyn_scratch(|scratch, is_nested| {
            let (dyn_bytes, dyn_int_lists, general_arenas) = scratch;
            let general_arena = select_or_alloc_arena(general_arenas, self.instance_id, is_nested);
            if dyn_bytes.len() < need_dyn {
                dyn_bytes.resize_with(need_dyn, Vec::new);
            }
            dyn_bytes[..need_dyn].iter_mut().for_each(Vec::clear);
            if dyn_int_lists.len() < need_lists {
                dyn_int_lists.resize_with(need_lists, Vec::new);
            }
            dyn_int_lists[..need_lists].iter_mut().for_each(Vec::clear);
            let general_arena_ptr = self.prepare_general_arena_for_exec(
                general_arena,
                buf.as_slice(),
                cross_call_state.as_deref(),
            );
            let (buf_len, buf_ptr) = (buf.len(), buf.as_mut_ptr());
            let mut host = HostBufferContext {
                buf,
                is_slice_backed: false,
                donors,
                constants: &self.shared.constants,
                snippet_pools: &self.shared.snippet_pools,
                dyn_bytes: &mut dyn_bytes[..need_dyn],
                dyn_int_lists: &mut dyn_int_lists[..need_lists],
                general_arena_ptr,
                cross_call_state,
                testcase_state,
                host_registry: self.host_registry.as_ref(),
            };
            let mut ctx = self.init_exec_ctx(
                (buf_ptr, buf_len, max_size),
                (*seed, i64::from(max_fuel.max(1))),
                (&raw mut host).cast::<c_void>(),
                general_arena,
            );
            let mut status = self.invoke_main_entry(&mut ctx);
            if self.is_general_tier {
                general::coroutines::unwind_all_suspended_coroutines(&raw mut ctx);
            }
            *seed = ctx.seed;
            if self.is_general_tier {
                general_arena.flush_pending_buf_to_host(&mut ctx, &mut host);
                if general_arena.oom_raised && status < 2 {
                    status = JIT_STATUS_RUNTIME_ERROR;
                    ctx.error_code = general::DYNAMIC_ERROR_CODE_SENTINEL;
                }
            }
            let outcome = self.finalize_arena_profiled_status(
                status,
                &ctx,
                max_fuel,
                max_size,
                general_arena,
                &mut host,
            )?;
            if self.is_general_tier {
                if let Some(dst_val) = export_ret {
                    *dst_val = if general_arena.last_return_is_host_buf {
                        crate::lua::LuaValue::Bytes(host.buf.clone())
                    } else {
                        crate::lua::LuaValue::from_arena_val(
                            general_arena,
                            general_arena.last_return_val,
                            0,
                        )
                    };
                }
            }
            Ok(outcome)
        })
    }

    #[cfg(all(feature = "jit", not(target_family = "wasm")))]
    fn mutate_slice_profiled_once(
        &self,
        slice: &mut [u8],
        max_size: usize,
        seed: &mut u64,
        max_fuel: u32,
    ) -> (Result<JitMutationOutcome, JitMutatorError>, ProfiledCallResources) {
        let initial_fuel = i64::from(max_fuel.max(1));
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
            initial_fuel,
            (&raw mut host).cast::<c_void>(),
        );
        // SAFETY: `self.entry` is a published W^X RX `JitEntry` pointer owned by `self.shared`.
        let func: extern "C" fn(*mut JitMutatorContext) -> u64 =
            unsafe { core::mem::transmute(self.entry) };
        let status = func(&mut ctx);
        *seed = ctx.seed;
        let used = initial_fuel.saturating_sub(ctx.fuel.max(0)) as u64;
        (
            self.interpret_status(status, &ctx, max_fuel),
            ProfiledCallResources { fuel_consumed: used, dyn_strings: 0, dyn_tables: 0 },
        )
    }

    #[cfg(all(feature = "jit", not(target_family = "wasm")))]
    fn mutate_profiled_once(
        &self,
        buf: &mut Vec<u8>,
        max_size: usize,
        seed: &mut u64,
        max_fuel: u32,
        donors: &[Vec<u8>],
        tc_state: &mut JitStateMap,
    ) -> (Result<JitMutationOutcome, JitMutatorError>, ProfiledCallResources) {
        if !self.may_resize
            && !self.uses_cross_call_state
            && !self.uses_testcase_state
            && !buf.is_empty()
            && buf.len() <= max_size
        {
            return self.mutate_slice_profiled_once(buf.as_mut_slice(), max_size, seed, max_fuel);
        }
        let initial_fuel = i64::from(max_fuel.max(1));

        with_host_dyn_scratch(|scratch, is_nested| {
            let (dyn_bytes, dyn_int_lists, general_arenas) = scratch;
            let general_arena = select_or_alloc_arena(general_arenas, self.instance_id, is_nested);
            let need_dyn = self.shared.num_dyn_bytes as usize;
            let need_lists = self.shared.num_int_lists as usize;
            if dyn_bytes.len() < need_dyn {
                dyn_bytes.resize_with(need_dyn, Vec::new);
            }
            dyn_bytes[..need_dyn].iter_mut().for_each(Vec::clear);
            if dyn_int_lists.len() < need_lists {
                dyn_int_lists.resize_with(need_lists, Vec::new);
            }
            dyn_int_lists[..need_lists].iter_mut().for_each(Vec::clear);
            let mut default_cc = self.export_default_state();
            let cc_opt = self.uses_cross_call_state.then_some(&mut default_cc);
            let general_arena_ptr = self.prepare_general_arena_for_exec(
                general_arena,
                buf.as_slice(),
                cc_opt.as_deref(),
            );
            let tc_opt = self.uses_testcase_state.then_some(&mut *tc_state);
            let (buf_len, buf_ptr) = (buf.len(), buf.as_mut_ptr());
            let mut host = HostBufferContext {
                buf,
                is_slice_backed: false,
                donors,
                constants: &self.shared.constants,
                snippet_pools: &self.shared.snippet_pools,
                dyn_bytes: &mut dyn_bytes[..need_dyn],
                dyn_int_lists: &mut dyn_int_lists[..need_lists],
                general_arena_ptr,
                cross_call_state: cc_opt,
                testcase_state: tc_opt,
                host_registry: self.host_registry.as_ref(),
            };
            let mut ctx = self.init_exec_ctx(
                (buf_ptr, buf_len, max_size),
                (*seed, initial_fuel),
                (&raw mut host).cast::<c_void>(),
                general_arena,
            );
            // SAFETY: `self.entry` is a published W^X RX `JitEntry` pointer owned by `self.shared`.
            let func: extern "C" fn(*mut JitMutatorContext) -> u64 =
                unsafe { core::mem::transmute(self.entry) };
            let mut status = func(&mut ctx);
            if self.is_general_tier {
                general::coroutines::unwind_all_suspended_coroutines(&raw mut ctx);
            }
            *seed = ctx.seed;
            if self.is_general_tier {
                general_arena.flush_pending_buf_to_host(&mut ctx, &mut host);
                if general_arena.oom_raised && status < 2 {
                    status = JIT_STATUS_RUNTIME_ERROR;
                    ctx.error_code = general::DYNAMIC_ERROR_CODE_SENTINEL;
                }
            }
            let used = initial_fuel.saturating_sub(ctx.fuel.max(0)) as u64;
            let (dyn_strings, dyn_tables) = if self.is_general_tier {
                (
                    general_arena.strings_len.saturating_sub(general_arena.const_str_count),
                    general_arena.tables_len.saturating_sub(general_arena.const_tables_count),
                )
            } else {
                (0, 0)
            };
            let res = self.finalize_arena_profiled_status(
                status,
                &ctx,
                max_fuel,
                max_size,
                general_arena,
                &mut host,
            );
            if self.uses_cross_call_state {
                self.import_default_state(default_cc);
            }
            (res, ProfiledCallResources { fuel_consumed: used, dyn_strings, dyn_tables })
        })
    }

    fn finalize_arena_profiled_status(
        &self,
        status: u64,
        ctx: &JitMutatorContext,
        max_fuel: u32,
        max_size: usize,
        general_arena: &mut general::GeneralHostArena,
        host: &mut HostBufferContext<'_>,
    ) -> Result<JitMutationOutcome, JitMutatorError> {
        if status == JIT_STATUS_RUNTIME_ERROR
            && ctx.error_code == general::DYNAMIC_ERROR_CODE_SENTINEL
            && !general_arena.dynamic_error.is_empty()
        {
            return Err(JitMutatorError::RuntimeError(general_arena.dynamic_error.clone()));
        }
        let mut outcome = self.interpret_status(status, ctx, max_fuel)?;
        if matches!(outcome, JitMutationOutcome::Mutated) && host.buf.len() > max_size {
            host.buf.truncate(max_size);
        }
        if self.is_general_tier {
            if general_arena.streams.ir_updated_this_call && host.testcase_state.is_some() {
                let returned_bytes = general_arena.last_return_is_host_buf
                    || general_arena.last_return_val != general::DYN_NIL;
                general_arena.streams.last_buf_fnv1a = returned_bytes
                    .then(|| general::stream_codecs::fnv1a_64_bytes(host.buf.as_slice()));
                if !returned_bytes {
                    outcome = JitMutationOutcome::Mutated;
                }
            }
            state_store::sync_arena_states_on_exit(
                general_arena,
                host.cross_call_state.take(),
                host.testcase_state.take(),
                self.shared.num_persistent_upvalues,
            );
        }
        Ok(outcome)
    }

    /// Execute the native Cranelift Tier-B chunk on `buf`, exporting the structured [`crate::lua::LuaValue`].
    pub fn eval_structured_value(
        &self,
        buf: &mut Vec<u8>,
        max_size: usize,
        seed: &mut u64,
        max_fuel: u32,
        donors: &[Vec<u8>],
        states: (Option<&mut JitStateMap>, Option<&mut JitStateMap>),
    ) -> Result<(JitMutationOutcome, crate::lua::LuaValue), JitMutatorError> {
        let mut exported = crate::lua::LuaValue::Nil;
        let outcome = self.execute_vec_with_states_inner(
            buf,
            (max_size, max_fuel),
            seed,
            donors,
            states,
            Some(&mut exported),
        )?;
        if !self.is_general_tier {
            return match outcome {
                JitMutationOutcome::Skipped if buf.is_empty() => {
                    Ok((outcome, crate::lua::LuaValue::Nil))
                }
                _ => Ok((outcome, crate::lua::LuaValue::Bytes(buf.clone()))),
            };
        }
        Ok((outcome, exported))
    }

    /// Execute the native Cranelift Tier-B chunk on a structured [`crate::lua::LuaValue`] argument `arg`.
    pub fn eval_structured_value_with_arg(
        &self,
        arg: &crate::lua::LuaValue,
        max_size: usize,
        seed: &mut u64,
        max_fuel: u32,
        donors: &[Vec<u8>],
        states: (Option<&mut JitStateMap>, Option<&mut JitStateMap>),
    ) -> Result<(JitMutationOutcome, crate::lua::LuaValue), JitMutatorError> {
        let mut scratch_buf = match arg {
            crate::lua::LuaValue::Bytes(b) => b.clone(),
            _ => Vec::new(),
        };
        let _arg_guard = PendingCustomArgGuard::arm(self.is_general_tier, arg);
        self.eval_structured_value(&mut scratch_buf, max_size, seed, max_fuel, donors, states)
    }
}

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
fn aggregate_helper_calls(functions: &[JitFunctionProfile]) -> Vec<JitHelperCallStat> {
    let mut totals: BTreeMap<String, usize> = BTreeMap::new();
    for f in functions {
        for h in &f.helper_calls {
            *totals.entry(h.symbol_name.clone()).or_insert(0) += h.call_sites;
        }
    }
    let mut vec: Vec<JitHelperCallStat> = totals
        .into_iter()
        .map(|(symbol_name, call_sites)| JitHelperCallStat { symbol_name, call_sites })
        .collect();
    vec.sort_by(|a, b| {
        b.call_sites.cmp(&a.call_sites).then_with(|| a.symbol_name.cmp(&b.symbol_name))
    });
    vec
}

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
fn run_hot_loop_benchmark(
    compiled: &CompiledJitMutator,
    seed_bytes: &[u8],
    donors: &[Vec<u8>],
    initial_tc_state: Option<&JitStateMap>,
    opts: &JitBenchmarkOptions,
) -> JitHotLoopBenchmark {
    let requested = opts.iterations.clamp(1, MAX_HOT_LOOP_BENCH_ITERATIONS);
    let warmup = (requested / 8).clamp(2, 64);
    let mut work_buf = Vec::with_capacity(seed_bytes.len().max(256));
    let mut tc_state = JitStateMap::new();
    let mut prng = opts.seed;

    for _ in 0..warmup {
        work_buf.clear();
        work_buf.extend_from_slice(seed_bytes);
        if let Some(init_tc) = initial_tc_state {
            tc_state.clone_from(init_tc);
        }
        let _ = compiled.mutate_profiled_once(
            &mut work_buf,
            opts.max_size,
            &mut prng,
            opts.max_fuel,
            donors,
            &mut tc_state,
        );
    }

    prng = opts.seed;
    tc_state.clear();
    let mut samples_ns = Vec::with_capacity(requested as usize);
    let (mut mutated_count, mut skipped_count, mut timeout_count, mut runtime_error_count) =
        (0u32, 0u32, 0u32, 0u32);
    let (mut total_fuel, mut max_fuel_consumed) = (0u64, 0u64);
    let (mut peak_dyn_strings, mut peak_dyn_tables, mut total_out_bytes) = (0usize, 0usize, 0usize);

    let loop_start = Instant::now();
    for i in 0..requested {
        if i >= MIN_HOT_LOOP_BENCH_ITERATIONS && loop_start.elapsed() >= opts.max_wall_time {
            break;
        }
        work_buf.clear();
        work_buf.extend_from_slice(seed_bytes);
        if let Some(init_tc) = initial_tc_state {
            tc_state.clone_from(init_tc);
        }
        let t0 = Instant::now();
        let (outcome, res_stats) = compiled.mutate_profiled_once(
            &mut work_buf,
            opts.max_size,
            &mut prng,
            opts.max_fuel,
            donors,
            &mut tc_state,
        );
        let ns = (t0.elapsed().as_nanos() as u64).max(1);
        samples_ns.push(ns);
        total_fuel = total_fuel.saturating_add(res_stats.fuel_consumed);
        max_fuel_consumed = max_fuel_consumed.max(res_stats.fuel_consumed);
        peak_dyn_strings = peak_dyn_strings.max(res_stats.dyn_strings);
        peak_dyn_tables = peak_dyn_tables.max(res_stats.dyn_tables);
        total_out_bytes = total_out_bytes.saturating_add(work_buf.len());
        match outcome {
            Ok(JitMutationOutcome::Mutated) => mutated_count += 1,
            Ok(JitMutationOutcome::Skipped) => skipped_count += 1,
            Err(JitMutatorError::Timeout { .. }) => timeout_count += 1,
            Err(_) => runtime_error_count += 1,
        }
    }
    let total_elapsed_ns = (loop_start.elapsed().as_nanos() as u64).max(1);
    samples_ns.sort_unstable();
    let n = samples_ns.len().max(1);
    let min_ns = samples_ns.first().copied().unwrap_or(0);
    let max_ns = samples_ns.last().copied().unwrap_or(0);
    let p50_ns = samples_ns[(n - 1) / 2];
    let p95_ns = samples_ns[((n - 1) * 95) / 100];
    let sum_ns: u64 = samples_ns.iter().copied().sum();
    let mean_ns = sum_ns / (n as u64);
    let calls_per_sec =
        if sum_ns > 0 { (n as f64) * 1_000_000_000.0 / (sum_ns as f64) } else { 0.0 };

    JitHotLoopBenchmark {
        iterations: samples_ns.len() as u32,
        warmup_iterations: warmup,
        mutated_count,
        skipped_count,
        timeout_count,
        runtime_error_count,
        min_ns,
        p50_ns,
        p95_ns,
        max_ns,
        mean_ns,
        total_elapsed_ns,
        calls_per_sec,
        mean_fuel_consumed: total_fuel / (n as u64),
        max_fuel_consumed,
        peak_dyn_strings,
        peak_dyn_tables,
        mean_output_bytes: total_out_bytes / n,
    }
}

/// Compile a standalone Lua 5.4 mutator with Cranelift disassembly capture and optional warm hot-loop benchmark.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub fn profile_and_benchmark_lua_mutator(
    src: &str,
    seed_bytes: &[u8],
    donors: &[Vec<u8>],
    opts: &JitBenchmarkOptions,
) -> Result<JitMutatorProfileReport, JitMutatorError> {
    profile_and_benchmark_lua_mutator_with_libs(
        src,
        None,
        &BTreeMap::new(),
        seed_bytes,
        donors,
        opts,
    )
}

/// Expand any `require("<lib>")` imports, compile uncached with Cranelift VCode/CLIF capture,
/// symbolize all runtime helper call-sites, and run a bounded warm hot-loop micro-benchmark.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub fn profile_and_benchmark_lua_mutator_with_libs(
    src: &str,
    lib_dir: Option<&Path>,
    in_memory_libs: &BTreeMap<String, String>,
    seed_bytes: &[u8],
    donors: &[Vec<u8>],
    opts: &JitBenchmarkOptions,
) -> Result<JitMutatorProfileReport, JitMutatorError> {
    profile_and_benchmark_lua_mutator_with_state(
        src,
        lib_dir,
        in_memory_libs,
        seed_bytes,
        donors,
        None,
        opts,
    )
}

/// Like [`profile_and_benchmark_lua_mutator_with_libs`], seeding each benchmark iteration from
/// an optional pre-hydrated `tc_state` snapshot (e.g. `__luafl_ir` lifted by `target_lifter`).
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub fn profile_and_benchmark_lua_mutator_with_state(
    src: &str,
    lib_dir: Option<&Path>,
    in_memory_libs: &BTreeMap<String, String>,
    seed_bytes: &[u8],
    donors: &[Vec<u8>],
    initial_tc_state: Option<&JitStateMap>,
    opts: &JitBenchmarkOptions,
) -> Result<JitMutatorProfileReport, JitMutatorError> {
    let expanded_cow = if src.contains("require") {
        std::borrow::Cow::Owned(super::lua_intrinsics::expand_lua_requires(
            src,
            lib_dir,
            in_memory_libs,
        )?)
    } else {
        std::borrow::Cow::Borrowed(src)
    };

    let capture_guard = ActiveJitCaptureGuard::arm(opts.disasm_mode);
    let compile_res = super::lua_lower::compile_expanded_lua_mutator_uncached(&expanded_cow);
    let captured = capture_guard.take_and_restore();
    let compiled = compile_res?;

    let tier = if compiled.is_general_tier() {
        JitTierKind::TierBGeneralArena
    } else if compiled.may_resize() {
        JitTierKind::TierAUnboxedResizing
    } else {
        JitTierKind::TierAUnboxedInPlace
    };
    let total_instructions: usize = captured.functions.iter().map(|f| f.instruction_count).sum();
    let total_blocks: usize = captured.functions.iter().map(|f| f.block_count).sum();
    let aggregated_helper_calls = aggregate_helper_calls(&captured.functions);
    let benchmark = (opts.iterations > 0)
        .then(|| run_hot_loop_benchmark(&compiled, seed_bytes, donors, initial_tc_state, opts));

    Ok(JitMutatorProfileReport {
        tier,
        tier_a_fallback_reason: if compiled.is_general_tier() {
            captured.tier_a_fallback_reason
        } else {
            None
        },
        total_code_bytes: compiled.code_len(),
        total_instructions,
        total_blocks,
        sub_function_count: compiled.shared.sub_func_ptrs.iter().filter(|&&ptr| ptr > 0).count(),
        constant_pool_count: compiled.shared.constants.len(),
        num_upvalues: compiled.shared.num_upvalues,
        num_persistent_upvalues: compiled.shared.num_persistent_upvalues,
        may_resize: compiled.may_resize(),
        uses_donors: compiled.uses_donors(),
        uses_testcase_state: compiled.uses_testcase_state(),
        uses_cross_call_state: compiled.uses_cross_call_state(),
        functions: captured.functions,
        aggregated_helper_calls,
        benchmark,
    })
}
