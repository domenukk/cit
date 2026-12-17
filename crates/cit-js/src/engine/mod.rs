//! First-class [`boa_engine`] embedding API (`BoaJitEngine`) with whole-script fast-path
//! tiering and mixed-script per-function selective JIT compilation on live `boa_engine::Context`.
//!
//! # Example
//!
//! ```
//! use cit_js::{BoaJitConfig, BoaJitEngine};
//!
//! let mut engine = BoaJitEngine::with_config(BoaJitConfig {
//!     tier1_threshold: 1,
//!     tier2_threshold: 2,
//!     enable_per_function_jit: true,
//! });
//! let val = engine
//!     .eval("function add(a, b) { return a + b; } let s = 0; for (let i = 0; i < 10; i++) s += add(i, 1); s")
//!     .expect("eval succeeds");
//! assert_eq!(val.as_number(), Some(55.0));
//! assert!(engine.stats().per_fn_tier2_calls > 0);
//! ```

mod analysis;
mod marshal;
mod taint;

use std::collections::{HashMap, HashSet};
use std::sync::atomic::Ordering;
use std::sync::Arc;

use boa_engine::{Context, JsObject, JsResult, JsString, JsValue, Source};
use boa_parser::source::ReadChar;
use rustc_hash::FxHashMap;

use crate::jit::hotness::JitTier;
use crate::jit::tiering::TieringRuntime;
use crate::value::{NormValue, RunResult};
use analysis::{analyze_script_source, resolve_pure_function_plans, PureFunctionPlan, RawFnInfo};
use marshal::{install_jit_wrapper, DirectGlobalEntry, EngineSharedCounters, JitFnSlot};
use taint::{
    filter_snapshot_for_globals, pure_globals_intact, snapshot_pure_globals, PureGlobalsSnapshot,
};

/// Default per-function call count at which a wrapped JS function promotes to Tier-1 CNP.
pub const DEFAULT_ENGINE_TIER1_THRESHOLD: usize = 2;

/// Default per-function call count at which a wrapped JS function promotes to Tier-2 Cranelift.
pub const DEFAULT_ENGINE_TIER2_THRESHOLD: usize = 8;

/// Configuration for [`BoaJitEngine`] adaptive tiering and selective per-function JIT.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoaJitConfig {
    /// Invocation threshold at which cold units/functions promote to Tier-1 Copy-and-Patch.
    pub tier1_threshold: usize,
    /// Invocation threshold at which warm units/functions promote to Tier-2 Cranelift.
    pub tier2_threshold: usize,
    /// Enables selective per-function JIT wrappers on pure top-level `function` declarations
    /// inside mixed ES2024+ scripts (`async`/`await`, `Promise`, `Proxy`, `Map`, `RegExp`, etc.).
    pub enable_per_function_jit: bool,
}

impl Default for BoaJitConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl BoaJitConfig {
    /// Creates a [`BoaJitConfig`] with default adaptive thresholds (`tier1 = 2`, `tier2 = 8`,
    /// per-function selective JIT enabled).
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            tier1_threshold: DEFAULT_ENGINE_TIER1_THRESHOLD,
            tier2_threshold: DEFAULT_ENGINE_TIER2_THRESHOLD,
            enable_per_function_jit: true,
        }
    }

    /// Creates an eager JIT configuration (`tier1 = 1`, `tier2 = 1`) that compiles eligible hot
    /// functions immediately on first invocation.
    #[inline]
    #[must_use]
    pub const fn eager() -> Self {
        Self { tier1_threshold: 1, tier2_threshold: 1, enable_per_function_jit: true }
    }

    /// Sets the invocation threshold for Tier-1 Copy-and-Patch promotion.
    #[inline]
    #[must_use]
    pub const fn with_tier1_threshold(mut self, threshold: usize) -> Self {
        self.tier1_threshold = threshold;
        self
    }

    /// Sets the invocation threshold for Tier-2 optimizing Cranelift / Wasm JIT promotion.
    #[inline]
    #[must_use]
    pub const fn with_tier2_threshold(mut self, threshold: usize) -> Self {
        self.tier2_threshold = threshold;
        self
    }

    /// Enables or disables selective per-function JIT wrappers inside mixed ES2024+ scripts.
    #[inline]
    #[must_use]
    pub const fn with_per_function_jit(mut self, enabled: bool) -> Self {
        self.enable_per_function_jit = enabled;
        self
    }
}

/// Cumulative execution and tier-promotion telemetry for a [`BoaJitEngine`] instance.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BoaJitStats {
    /// Pure self-contained scripts executed natively through the whole-script [`TieringRuntime`].
    pub whole_script_native_runs: u64,
    /// Total per-function calls executed natively (Tier-1 + Tier-2).
    pub per_fn_native_calls: u64,
    /// Per-function calls executed on the Tier-1 Copy-and-Patch baseline backend.
    pub per_fn_tier1_calls: u64,
    /// Per-function calls executed on the Tier-2 Cranelift optimizing backend.
    pub per_fn_tier2_calls: u64,
    /// Calls and scripts routed or bailed cleanly to the live `boa_engine::Context` interpreter.
    pub interpreter_fallbacks: u64,
    /// Number of distinct specialized function/unit native compilations performed.
    pub compiled_functions: usize,
}

/// Per-function JIT tier and invocation breakdown reported by [`BoaJitEngine::function_status`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FunctionJitStatus {
    /// Highest active [`JitTier`] reached by this function (`Tier0Interpreter` if cold/blocklisted).
    pub tier: JitTier,
    /// Total invocations observed through the wrapper.
    pub calls: u64,
    /// Invocations completed natively on Tier-1 Copy-and-Patch.
    pub tier1_calls: u64,
    /// Invocations completed natively on Tier-2 Cranelift.
    pub tier2_calls: u64,
    /// Invocations delegated to the original Boa `JsObject` function.
    pub interpreter_fallbacks: u64,
    /// Whether repeated runtime bailouts demoted this function to interpreter-only.
    pub blocklisted: bool,
}

/// First-class `boa_engine` embedding engine combining a persistent live [`boa_engine::Context`]
/// with whole-script adaptive tiering and per-function selective Tier-1/Tier-2 JIT acceleration.
pub struct BoaJitEngine {
    context: Context,
    config: BoaJitConfig,
    runtime: TieringRuntime,
    shared_counters: Arc<EngineSharedCounters>,
    fn_slots: HashMap<String, Arc<JitFnSlot>>,
    known_raw_fns: HashMap<String, RawFnInfo>,
    tainted_globals: HashSet<String>,
    installed_globals: HashMap<String, JsObject>,
    direct_globals: FxHashMap<String, DirectGlobalEntry>,
    pure_globals_snapshot: PureGlobalsSnapshot,
    context_mut_touched: bool,
    /// Monotonic counter incremented whenever JS or host code may mutate `context` state.
    /// Allows back-to-back native `call_global` invocations to skip redundant global/prototype scans.
    context_epoch: u64,
}

impl Default for BoaJitEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl BoaJitEngine {
    /// Constructs a new [`BoaJitEngine`] with [`Context::default()`] and [`BoaJitConfig::default()`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_config(BoaJitConfig::default())
    }

    /// Constructs a new [`BoaJitEngine`] with [`Context::default()`] and custom `config`.
    #[must_use]
    pub fn with_config(config: BoaJitConfig) -> Self {
        let mut context = Context::default();
        crate::differential::apply_default_runtime_limits(&mut context);
        let pure_globals_snapshot = snapshot_pure_globals(&context);
        Self {
            context,
            runtime: TieringRuntime::new(
                config.tier1_threshold.max(1),
                config.tier2_threshold.max(config.tier1_threshold.max(1)),
            ),
            config,
            shared_counters: Arc::new(EngineSharedCounters::default()),
            fn_slots: HashMap::new(),
            known_raw_fns: HashMap::new(),
            tainted_globals: HashSet::new(),
            installed_globals: HashMap::new(),
            direct_globals: FxHashMap::default(),
            pure_globals_snapshot,
            context_mut_touched: false,
            context_epoch: 1,
        }
    }

    /// Wraps an existing user-configured [`boa_engine::Context`] (preserving pre-registered
    /// `NativeFunction`s, classes, intrinsics, and globals) with `config`.
    #[must_use]
    pub fn from_context(context: Context, config: BoaJitConfig) -> Self {
        let pure_globals_snapshot = snapshot_pure_globals(&context);
        Self {
            context,
            runtime: TieringRuntime::new(
                config.tier1_threshold.max(1),
                config.tier2_threshold.max(config.tier1_threshold.max(1)),
            ),
            config,
            shared_counters: Arc::new(EngineSharedCounters::default()),
            fn_slots: HashMap::new(),
            known_raw_fns: HashMap::new(),
            tainted_globals: HashSet::new(),
            installed_globals: HashMap::new(),
            direct_globals: FxHashMap::default(),
            pure_globals_snapshot,
            context_mut_touched: true,
            context_epoch: 1,
        }
    }

    #[inline]
    fn bump_context_epoch(&mut self) {
        self.context_epoch = self.context_epoch.wrapping_add(1);
        if self.context_epoch == 0 {
            self.context_epoch = 1;
        }
    }

    /// Borrows the underlying live [`boa_engine::Context`] immutably.
    #[must_use]
    pub fn context(&self) -> &Context {
        &self.context
    }

    /// Borrows the underlying live [`boa_engine::Context`] mutably so callers can register
    /// custom `NativeFunction`s, classes, globals, or run promise job queues directly.
    pub fn context_mut(&mut self) -> &mut Context {
        self.context_mut_touched = true;
        self.bump_context_epoch();
        &mut self.context
    }

    /// Returns the [`BoaJitConfig`] active on this engine.
    #[inline]
    #[must_use]
    pub const fn config(&self) -> BoaJitConfig {
        self.config
    }

    /// Returns the active [`cit::ExecutionMode`] backing JIT execution (`NativeJit` on 64-bit
    /// CPUs, `WasmJit` on `wasm32` when a host compiler is registered, or `Interpreter` otherwise).
    #[inline]
    #[must_use]
    pub fn execution_mode(&self) -> cit::ExecutionMode {
        cit::active_execution_mode()
    }

    /// Sets `globalThis[name] = value` while tainting any cached pure JIT functions that depend on
    /// `name`, preserving ECMAScript global-binding soundness without manual invalidation.
    ///
    /// # Errors
    /// Propagates any [`boa_engine::JsError`] if `globalThis[name]` is non-writable/non-configurable.
    pub fn set_global(&mut self, name: &str, value: impl Into<JsValue>) -> JsResult<()> {
        self.context_mut_touched = true;
        self.bump_context_epoch();
        self.apply_tainted_globals([name.to_string()]);
        let global = self.context.global_object();
        global.set(JsString::from(name), value.into(), true, &mut self.context)?;
        Ok(())
    }

    /// Reads `globalThis[name]` from the live [`boa_engine::Context`].
    ///
    /// # Errors
    /// Propagates any [`boa_engine::JsError`] thrown by a global getter on `name`.
    pub fn get_global(&mut self, name: &str) -> JsResult<JsValue> {
        self.bump_context_epoch();
        let global = self.context.global_object();
        global.get(JsString::from(name), &mut self.context)
    }

    /// Evaluates `source` and returns its numeric result as `f64`, returning a `TypeError` when the
    /// completion value is not a JavaScript number.
    ///
    /// # Errors
    /// Returns any syntax/runtime [`boa_engine::JsError`], or `TypeError` if the result is not a
    /// number.
    pub fn eval_f64(&mut self, source: &str) -> JsResult<f64> {
        let val = self.eval_str_internal(source)?;
        val.as_number().ok_or_else(|| {
            boa_engine::JsNativeError::typ()
                .with_message("eval_f64 expected a JavaScript number result")
                .into()
        })
    }

    /// Evaluates `source` and converts its completion value to a UTF-8 [`String`] using
    /// ECMAScript `ToString`.
    ///
    /// # Errors
    /// Propagates any syntax/runtime [`boa_engine::JsError`] from evaluation or string conversion.
    pub fn eval_string(&mut self, source: &str) -> JsResult<String> {
        let val = self.eval_str_internal(source)?;
        self.bump_context_epoch();
        let s = val.to_string(&mut self.context)?;
        Ok(s.to_std_string_escaped())
    }

    /// Evaluates `source` on this engine, accelerating pure whole scripts and installing
    /// selective per-function Tier-1/Tier-2 JIT wrappers for hot top-level functions in mixed
    /// ECMAScript programs.
    ///
    /// # Errors
    /// Returns any syntax or runtime [`boa_engine::JsError`] raised by ECMAScript evaluation.
    pub fn eval(&mut self, source: &str) -> JsResult<JsValue> {
        self.eval_str_internal(source)
    }

    /// Evaluates a [`boa_engine::Source`] on this engine.
    ///
    /// # Errors
    /// Returns any syntax or runtime [`boa_engine::JsError`] raised by ECMAScript evaluation.
    pub fn eval_source<R: ReadChar>(&mut self, source: Source<'_, R>) -> JsResult<JsValue> {
        cit::with_compile_stack(|| {
            let mut interner = boa_interner::Interner::default();
            let (_ast, source_text) = boa_parser::Parser::new(source)
                .parse_script_with_source(&boa_ast::scope::Scope::default(), &mut interner)?;
            let u16_slice = source_text.get_code_points_from_pos(boa_ast::LinearPosition::new(0));
            if let Ok(utf8) = String::from_utf16(u16_slice) {
                return self.eval_str_internal(&utf8);
            }
            self.bump_context_epoch();
            self.shared_counters.interpreter_fallbacks.fetch_add(1, Ordering::Relaxed);
            self.context.eval(Source::from_utf16(u16_slice))
        })
    }

    /// Invokes a global callable `globalThis[fn_name]` with `args`, automatically promoting
    /// JIT-eligible functions through Tier-1 CNP and Tier-2 Cranelift across repeated calls.
    ///
    /// # Errors
    /// Returns a `TypeError` if `globalThis[fn_name]` is not callable, or any runtime error
    /// thrown by `fn_name`.
    pub fn call_global(&mut self, fn_name: &str, args: &[JsValue]) -> JsResult<JsValue> {
        cit::with_compile_stack(|| {
            let epoch = self.context_epoch;
            if let Some(entry) = self.direct_globals.get_mut(fn_name) {
                if let Some((res, used_native)) =
                    entry.try_call_fast(epoch, args, &mut self.context)
                {
                    if !used_native {
                        self.bump_context_epoch();
                        self.run_microtask_jobs();
                    }
                    return res;
                }
            }
            self.bump_context_epoch();
            let global = self.context.global_object();
            let callee = global.get(JsString::from(fn_name), &mut self.context)?;
            let Some(callee_obj) = callee.as_object() else {
                return Err(boa_engine::JsNativeError::typ()
                    .with_message(format!("global '{fn_name}' is not a callable object"))
                    .into());
            };
            let res = callee_obj.call(&JsValue::undefined(), args, &mut self.context)?;
            self.run_microtask_jobs();
            Ok(res)
        })
    }

    /// Returns a snapshot of whole-script and per-function JIT execution statistics.
    #[must_use]
    pub fn stats(&self) -> BoaJitStats {
        BoaJitStats {
            whole_script_native_runs: self
                .shared_counters
                .whole_script_native_runs
                .load(Ordering::Relaxed),
            per_fn_native_calls: self.shared_counters.per_fn_native_calls.load(Ordering::Relaxed),
            per_fn_tier1_calls: self.shared_counters.per_fn_tier1_calls.load(Ordering::Relaxed),
            per_fn_tier2_calls: self.shared_counters.per_fn_tier2_calls.load(Ordering::Relaxed),
            interpreter_fallbacks: self
                .shared_counters
                .interpreter_fallbacks
                .load(Ordering::Relaxed),
            compiled_functions: self
                .shared_counters
                .compiled_functions
                .load(Ordering::Relaxed)
                .saturating_add(self.runtime.compile_count()),
        }
    }

    /// Returns the live tiering and call-count status of a top-level function `name`, if tracked.
    #[must_use]
    pub fn function_status(&self, name: &str) -> Option<FunctionJitStatus> {
        self.fn_slots.get(name).map(|slot| slot.snapshot_status())
    }

    fn norm_value_to_js(&mut self, norm: NormValue) -> Option<JsValue> {
        match norm {
            NormValue::Undefined => Some(JsValue::undefined()),
            NormValue::Null => Some(JsValue::null()),
            NormValue::Bool(b) => Some(JsValue::from(b)),
            NormValue::Number(n) => Some(crate::jit::tiering::cache::f64_to_exact_js_value(n)),
            NormValue::Str(s) => Some(JsValue::from(JsString::from(s.as_str()))),
            NormValue::BigInt(_) | NormValue::Symbol(_) | NormValue::Object(_) => None,
        }
    }

    fn run_microtask_jobs(&mut self) {
        if let Err(err) = self.context.run_jobs() {
            if crate::is_debug_deopt_enabled() {
                eprintln!("cit-js: run_jobs failed: {err}");
            }
        }
    }

    fn hoist_and_install_wrappers(
        &mut self,
        new_fn_names: &[String],
        plans: Vec<PureFunctionPlan>,
        is_strict: bool,
    ) -> Option<Vec<(PureFunctionPlan, JsObject, Arc<JitFnSlot>)>> {
        let mut decl_preamble = String::new();
        if is_strict {
            decl_preamble.push_str("\"use strict\";\n");
        }
        for name in new_fn_names {
            if let Some(raw) = self.known_raw_fns.get(name) {
                decl_preamble.push_str(&raw.source_text);
                decl_preamble.push('\n');
            }
        }
        if !decl_preamble.is_empty()
            && self.context.eval(Source::from_bytes(decl_preamble.as_str())).is_err()
        {
            return None;
        }

        let mut orig_map: HashMap<String, JsObject> = HashMap::new();
        let global = self.context.global_object();
        for plan in &plans {
            if let Ok(v) = global.get(JsString::from(plan.name.as_str()), &mut self.context) {
                if let Some(obj) = v.as_object() {
                    if obj.is_callable() {
                        orig_map.insert(plan.name.clone(), obj);
                    }
                }
            }
        }

        let mut prepared_slots: Vec<(PureFunctionPlan, JsObject, Arc<JitFnSlot>)> = Vec::new();
        let mut pending_with_deps: Vec<(PureFunctionPlan, JsObject, Arc<JitFnSlot>)> = Vec::new();
        for plan in plans {
            if let Some(orig_obj) = orig_map.get(&plan.name).cloned() {
                let slot = Arc::new(JitFnSlot::new(
                    plan.clone(),
                    self.config.tier1_threshold,
                    self.config.tier2_threshold,
                    Arc::clone(&self.shared_counters),
                ));
                if plan.sibling_deps.is_empty() {
                    let global_guards = filter_snapshot_for_globals(
                        &self.pure_globals_snapshot,
                        &plan.used_pure_globals,
                        &plan.bundle_src,
                    );
                    if let Ok((w, direct)) = install_jit_wrapper(
                        &mut self.context,
                        orig_obj.clone(),
                        Vec::new(),
                        global_guards,
                        Arc::clone(&slot),
                    ) {
                        self.installed_globals.insert(plan.name.clone(), w);
                        self.direct_globals.insert(plan.name.clone(), direct);
                        self.fn_slots.insert(plan.name.clone(), Arc::clone(&slot));
                        prepared_slots.push((plan, orig_obj, slot));
                    }
                } else {
                    pending_with_deps.push((plan, orig_obj, slot));
                }
            }
        }
        // Install sibling-dependent wrappers in topological order (callees before callers) so
        // `a -> b -> c` chains always snapshot each callee's final installed `JsObject` wrapper.
        self.install_sibling_dependent_wrappers(pending_with_deps, &mut prepared_slots);
        Some(prepared_slots)
    }

    fn install_sibling_dependent_wrappers(
        &mut self,
        mut remaining: Vec<(PureFunctionPlan, JsObject, Arc<JitFnSlot>)>,
        prepared_slots: &mut Vec<(PureFunctionPlan, JsObject, Arc<JitFnSlot>)>,
    ) {
        loop {
            let mut progressed = false;
            let mut next_remaining = Vec::new();
            for (plan, orig_obj, slot) in remaining {
                let all_deps_ready =
                    plan.sibling_deps.iter().all(|dep| self.installed_globals.contains_key(dep));
                if all_deps_ready {
                    let guards: Vec<(String, JsObject)> = plan
                        .sibling_deps
                        .iter()
                        .filter_map(|dep| {
                            self.installed_globals.get(dep).map(|o| (dep.clone(), o.clone()))
                        })
                        .collect();
                    let global_guards = filter_snapshot_for_globals(
                        &self.pure_globals_snapshot,
                        &plan.used_pure_globals,
                        &plan.bundle_src,
                    );
                    if let Ok((w, direct)) = install_jit_wrapper(
                        &mut self.context,
                        orig_obj.clone(),
                        guards,
                        global_guards,
                        Arc::clone(&slot),
                    ) {
                        self.installed_globals.insert(plan.name.clone(), w);
                        self.direct_globals.insert(plan.name.clone(), direct);
                        self.fn_slots.insert(plan.name.clone(), Arc::clone(&slot));
                        prepared_slots.push((plan, orig_obj, slot));
                        progressed = true;
                    }
                } else {
                    next_remaining.push((plan, orig_obj, slot));
                }
            }
            remaining = next_remaining;
            if !progressed || remaining.is_empty() {
                break;
            }
        }
        // Any remaining functions belong to a mutual-recursion cycle (or depend on one) whose
        // sibling wrapper `JsObject`s cannot be snapshotted acyclically without introducing a GC
        // reference cycle. Leave their original Boa functions on `globalThis` so dynamic overrides
        // stay exact with zero wrapper-fallback overhead.
    }

    fn apply_tainted_globals(&mut self, tainted_names: impl IntoIterator<Item = String>) {
        for tainted in tainted_names {
            self.known_raw_fns.remove(&tainted);
            self.direct_globals.remove(&tainted);
            for slot in self.fn_slots.values() {
                if slot.plan.name == tainted
                    || slot.plan.sibling_deps.iter().any(|dep| dep == &tainted)
                    || slot.plan.used_pure_globals.iter().any(|g| g == &tainted)
                {
                    slot.blocklisted.store(true, Ordering::Relaxed);
                }
            }
            self.tainted_globals.insert(tainted);
        }
    }

    fn eval_str_internal(&mut self, source: &str) -> JsResult<JsValue> {
        self.bump_context_epoch();
        cit::with_compile_stack(|| self.eval_str_internal_inner(source))
    }

    fn eval_str_internal_inner(&mut self, source: &str) -> JsResult<JsValue> {
        let Some(analysis) = analyze_script_source(source) else {
            self.context_mut_touched = true;
            self.shared_counters.interpreter_fallbacks.fetch_add(1, Ordering::Relaxed);
            return self.context.eval(Source::from_bytes(source));
        };

        if analysis.is_pure_whole_script
            && !self.context_mut_touched
            && self.tainted_globals.is_empty()
            && self.known_raw_fns.is_empty()
            && pure_globals_intact(&self.pure_globals_snapshot, true, &self.context)
        {
            let (res, deopted, tier) = self.runtime.run(source);
            if !deopted && tier != JitTier::Tier0Interpreter {
                if let RunResult::Value(norm) = res {
                    if let Some(js_val) = self.norm_value_to_js(norm) {
                        self.shared_counters
                            .whole_script_native_runs
                            .fetch_add(1, Ordering::Relaxed);
                        return Ok(js_val);
                    }
                }
            }
            self.context_mut_touched = true;
            self.shared_counters.interpreter_fallbacks.fetch_add(1, Ordering::Relaxed);
            return self.context.eval(Source::from_bytes(source));
        }

        if !self.config.enable_per_function_jit || analysis.raw_fn_decls.is_empty() {
            self.context_mut_touched = true;
            self.apply_tainted_globals(analysis.top_level_tainted_names);
            self.shared_counters.interpreter_fallbacks.fetch_add(1, Ordering::Relaxed);
            let val = self.context.eval(Source::from_bytes(source))?;
            self.run_microtask_jobs();
            return Ok(val);
        }

        self.context_mut_touched = true;

        self.apply_tainted_globals(analysis.top_level_tainted_names);
        let mut new_fn_names: Vec<String> = Vec::with_capacity(analysis.raw_fn_decls.len());
        for (name, info) in analysis.raw_fn_decls {
            if !self.tainted_globals.contains(&name) {
                new_fn_names.push(name.clone());
                self.known_raw_fns.insert(name, info);
            }
        }
        new_fn_names.sort();

        let plans =
            resolve_pure_function_plans(&self.known_raw_fns, &self.tainted_globals, &new_fn_names);
        if plans.is_empty() {
            self.shared_counters.interpreter_fallbacks.fetch_add(1, Ordering::Relaxed);
            let val = self.context.eval(Source::from_bytes(source))?;
            self.run_microtask_jobs();
            return Ok(val);
        }

        let Some(prepared_slots) =
            self.hoist_and_install_wrappers(&new_fn_names, plans, analysis.is_strict)
        else {
            self.shared_counters.interpreter_fallbacks.fetch_add(1, Ordering::Relaxed);
            let val = self.context.eval(Source::from_bytes(source))?;
            self.run_microtask_jobs();
            return Ok(val);
        };
        let stripped_u16 = strip_top_level_fn_declarations_utf16(
            analysis.source_u16,
            &analysis.top_level_fn_spans,
            &prepared_slots,
        );
        let result = self.context.eval(Source::from_utf16(&stripped_u16))?;
        self.run_microtask_jobs();
        Ok(result)
    }
}

/// Replaces hoisted pure top-level `FunctionDeclaration` spans in pre-parsed UTF-16 code units
/// with a leading `;` empty statement followed by whitespace (preserving newlines for error line
/// numbers and preventing ASI merges across preceding/following tokens) so
/// `DeclarationBindingInstantiation` on the main script does not overwrite the JIT wrappers
/// already installed on `globalThis`, while avoiding a second full Boa AST parse of `source`.
fn strip_top_level_fn_declarations_utf16(
    mut out: Vec<u16>,
    fn_spans: &[(String, usize, usize)],
    wrapped: &[(PureFunctionPlan, JsObject, Arc<JitFnSlot>)],
) -> Vec<u16> {
    let wrapped_names: HashSet<&str> = wrapped.iter().map(|(p, _, _)| p.name.as_str()).collect();
    for (name, start, end) in fn_spans {
        if wrapped_names.contains(name.as_str()) {
            let s = *start;
            let e = (*end).min(out.len());
            if s < e {
                out[s] = u16::from(b';');
                for cu in &mut out[s + 1..e] {
                    if *cu != u16::from(b'\n') && *cu != u16::from(b'\r') {
                        *cu = u16::from(b' ');
                    }
                }
            }
        }
    }
    out
}
