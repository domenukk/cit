use super::*;

/// Process-wide compile-latency counters (C5). Latencies are measured around the
/// emit+publish of each successful compilation.
#[derive(Default)]
struct CompileStats {
    /// Number of successful native compilations performed.
    count: usize,
    /// Latency of the most recent compilation, in nanoseconds.
    last_ns: u64,
    /// Maximum single-compilation latency observed, in nanoseconds.
    max_ns: u64,
    /// Sum of all compilation latencies, in nanoseconds.
    total_ns: u64,
}

static NEXT_RUNTIME_ID: AtomicU64 = AtomicU64::new(1);

const HOT_L1_WAYS: usize = 4;

#[cfg(not(target_family = "wasm"))]
#[inline]
fn start_compile_timer() -> Instant {
    Instant::now()
}

#[cfg(not(target_family = "wasm"))]
#[inline]
fn elapsed_compile_duration(t: Instant) -> std::time::Duration {
    t.elapsed()
}

#[cfg(target_family = "wasm")]
#[derive(Clone, Copy)]
struct WasmCompileTimer;

#[cfg(target_family = "wasm")]
#[inline]
fn start_compile_timer() -> WasmCompileTimer {
    WasmCompileTimer
}

#[cfg(target_family = "wasm")]
#[inline]
fn elapsed_compile_duration(_t: WasmCompileTimer) -> std::time::Duration {
    std::time::Duration::from_nanos(1)
}

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
struct HotUnitL1Entry {
    runtime_id: u64,
    cache_epoch: u64,
    proof_gen: u64,
    unit_id: u64,
    tier: JitTier,
    code: Arc<CachedCode>,
    counter: Arc<AtomicUsize>,
}

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
std::thread_local! {
    static TLS_HOT_UNITS: std::cell::RefCell<[Option<HotUnitL1Entry>; HOT_L1_WAYS]> =
        const { std::cell::RefCell::new([None, None, None, None]) };
}

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
#[inline]
fn hot_l1_slot_idx(src: &str) -> usize {
    (((src.as_ptr() as usize) >> 4) ^ src.len()) & (HOT_L1_WAYS - 1)
}

/// The adaptive tiering runtime: profiler + published-code cache + C5 counters.
///
/// A process-global instance drives the default [`crate::differential::run_jit`]
/// entry point (see [`global_runtime`]); tests construct their own via
/// [`TieringRuntime::new`] with injected thresholds for deterministic, isolated
/// tiering behavior.
pub struct TieringRuntime {
    runtime_id: u64,
    cache_epoch: AtomicU64,
    tracker: HotnessTracker,
    units: RwLock<FxHashMap<u64, UnitState>>,
    stats: Mutex<CompileStats>,
    total_deopts: AtomicUsize,
    /// Number of non-blocklisted units currently carrying `consecutive_deopts > 0`, keeping
    /// `reset_deopts` lock-free after unrelated units deopt or get blocklisted.
    active_deopting_units: AtomicUsize,
    /// Count of M7 Phase-1 (Option B) next-invocation republishes (C5).
    republishes: AtomicUsize,
    /// Whether compilation misses consult/populate the process-wide BLAKE3 [`cit::CompileCache`].
    use_shared_cache: bool,
}

impl Default for TieringRuntime {
    fn default() -> Self {
        Self::new(DEFAULT_TIER1_THRESHOLD, DEFAULT_TIER2_THRESHOLD)
    }
}

impl TieringRuntime {
    /// Creates a runtime with the given warm/hot invocation thresholds. Production
    /// uses [`DEFAULT_TIER1_THRESHOLD`]/[`DEFAULT_TIER2_THRESHOLD`]; tests inject
    /// low thresholds to reach warm/hot tiers deterministically.
    #[must_use]
    pub fn new(tier1_threshold: usize, tier2_threshold: usize) -> Self {
        crate::jit::constant_blinding::init_blinding_key();
        Self {
            runtime_id: NEXT_RUNTIME_ID.fetch_add(1, Ordering::Relaxed),
            cache_epoch: AtomicU64::new(0),
            tracker: HotnessTracker::new(tier1_threshold, tier2_threshold),
            units: RwLock::new(FxHashMap::default()),
            stats: Mutex::new(CompileStats::default()),
            total_deopts: AtomicUsize::new(0),
            active_deopting_units: AtomicUsize::new(0),
            republishes: AtomicUsize::new(0),
            use_shared_cache: true,
        }
    }

    #[inline]
    fn is_actively_deopting(state: &UnitState) -> bool {
        !state.blocklisted && state.consecutive_deopts > 0
    }

    #[inline]
    fn sync_active_deopting_delta(&self, was_active: bool, now_active: bool) {
        match (was_active, now_active) {
            (false, true) => {
                self.active_deopting_units.fetch_add(1, Ordering::AcqRel);
            }
            (true, false) => {
                self.active_deopting_units.fetch_sub(1, Ordering::AcqRel);
            }
            _ => {}
        }
    }

    fn ensure_units_capacity(&self, units: &mut FxHashMap<u64, UnitState>, incoming_id: u64) {
        let cap = crate::jit::hotness::MAX_TRACKED_UNITS;
        if units.contains_key(&incoming_id) || units.len() < cap {
            return;
        }
        // First shed blocklisted / uncached / pre-lowered IR entries, then evict arbitrarily if still full.
        let target = cap / 2;
        let mut dropped_active = 0usize;
        units.retain(|_, state| {
            let keep = {
                #[cfg(any(
                    target_arch = "x86_64",
                    target_arch = "aarch64",
                    target_arch = "riscv64",
                    target_arch = "s390x",
                    target_family = "wasm"
                ))]
                {
                    state.pending_tier2_ir = None;
                    !state.blocklisted && (state.tier1.is_some() || state.tier2.is_some())
                }
                #[cfg(not(any(
                    target_arch = "x86_64",
                    target_arch = "aarch64",
                    target_arch = "riscv64",
                    target_arch = "s390x",
                    target_family = "wasm"
                )))]
                {
                    !state.blocklisted
                }
            };
            if !keep && Self::is_actively_deopting(state) {
                dropped_active += 1;
            }
            keep
        });
        if units.len() >= cap {
            let excess = units.len().saturating_sub(target);
            let drop_keys: Vec<u64> = units.keys().copied().take(excess).collect();
            for k in drop_keys {
                if let Some(removed) = units.remove(&k) {
                    if Self::is_actively_deopting(&removed) {
                        dropped_active += 1;
                    }
                }
            }
        }
        if dropped_active > 0 {
            self.active_deopting_units.fetch_sub(dropped_active, Ordering::AcqRel);
        }
        self.cache_epoch.fetch_add(1, Ordering::Release);
    }

    /// Configures whether this runtime consults and populates the cross-runtime BLAKE3
    /// [`cit::CompileCache`] (`true` by default; pass `false` when measuring cold compilation).
    #[must_use]
    pub fn with_shared_cache(mut self, enabled: bool) -> Self {
        self.use_shared_cache = enabled;
        self
    }

    /// The profiler backing this runtime (exposed for M2b/M2c and diagnostics).
    #[must_use]
    pub fn tracker(&self) -> &HotnessTracker {
        &self.tracker
    }

    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "s390x",
        target_family = "wasm"
    ))]
    #[inline]
    fn try_lookup_l1(&self, src: &str) -> Option<(u64, JitTier, Arc<CachedCode>)> {
        let cur_epoch = self.cache_epoch.load(Ordering::Acquire);
        let cur_proof_gen = crate::jit::verifier::proof_cache().generation();
        let way = hot_l1_slot_idx(src);
        TLS_HOT_UNITS.with(|cell| {
            let Ok(borrow) = cell.try_borrow() else { return None };
            let entry = borrow[way].as_ref()?;
            if entry.runtime_id != self.runtime_id
                || entry.cache_epoch != cur_epoch
                || cur_proof_gen > entry.proof_gen
            {
                return None;
            }
            let same_src = (std::ptr::eq(entry.code.src.as_ptr(), src.as_ptr())
                && entry.code.src.len() == src.len())
                || entry.code.src == src;
            if !same_src {
                return None;
            }
            crate::jit::hotness::saturating_increment(&entry.counter);
            Some((entry.unit_id, entry.tier, Arc::clone(&entry.code)))
        })
    }

    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "s390x",
        target_family = "wasm"
    ))]
    #[inline]
    fn store_l1(
        &self,
        src: &str,
        unit_id: u64,
        tier: JitTier,
        proof_gen: u64,
        code: &Arc<CachedCode>,
        counter: &Arc<AtomicUsize>,
    ) {
        let cur_epoch = self.cache_epoch.load(Ordering::Acquire);
        let way = hot_l1_slot_idx(src);
        TLS_HOT_UNITS.with(|cell| {
            if let Ok(mut borrow) = cell.try_borrow_mut() {
                borrow[way] = Some(HotUnitL1Entry {
                    runtime_id: self.runtime_id,
                    cache_epoch: cur_epoch,
                    proof_gen,
                    unit_id,
                    tier,
                    code: Arc::clone(code),
                    counter: Arc::clone(counter),
                });
            }
        });
    }

    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "s390x",
        target_family = "wasm"
    ))]
    #[inline]
    fn dispatch_cached_code(
        &self,
        id: u64,
        src: &str,
        tier: JitTier,
        code: &CachedCode,
    ) -> (RunResult, bool, JitTier) {
        match code.call() {
            NativeOutcome::Ran(v) => {
                self.reset_deopts(id, src);
                (RunResult::Value(v), false, tier)
            }
            NativeOutcome::Bailed => {
                self.record_deopt(id, src);
                (run_interpreter(src), true, JitTier::Tier0Interpreter)
            }
            NativeOutcome::DeoptResume { bytecode_offset: _, info: _ } => {
                self.record_deopt(id, src);
                (run_interpreter(src), true, JitTier::Tier0Interpreter)
            }
            NativeOutcome::LazyReturnDeopt(_info) => {
                self.record_deopt(id, src);
                (run_interpreter(src), true, JitTier::Tier0Interpreter)
            }
        }
    }

    /// The Contract-C2 run path: profile `src`, pick a tier, and run it — natively
    /// (from the cache, compiling on first warm/hot touch) or on the interpreter
    /// (cold by policy, or a clean deopt). Returns `(result, deopted, tier)`.
    #[must_use]
    pub fn run(&self, src: &str) -> (RunResult, bool, JitTier) {
        #[cfg(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "riscv64",
            target_arch = "s390x",
            target_family = "wasm"
        ))]
        if let Some((id, tier, code)) = self.try_lookup_l1(src) {
            return self.dispatch_cached_code(id, src, tier, &code);
        }

        let id = unit_id(src);

        // A blocklisted unit is interpreter-only by POLICY: it no longer attempts
        // any compiled tier, so this is not a fresh deopt and the tier is Tier-0.
        if self.is_blocklisted(id, src) {
            return (run_interpreter(src), false, JitTier::Tier0Interpreter);
        }

        let (_count, tier, counter) = self.tracker.record_invocation_id_with_counter(id);
        match tier {
            // Cold: the interpreter runs by policy (NOT a deopt).
            JitTier::Tier0Interpreter => (run_interpreter(src), false, JitTier::Tier0Interpreter),
            // Warm / hot: attempt the native tier chain, failing closed.
            warm_or_hot => self.run_native_chain(id, src, warm_or_hot, &counter),
        }
    }

    /// Runs `src` down the native tier chain for `requested`, caching published
    /// code and failing closed to the interpreter.
    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "s390x",
        target_family = "wasm"
    ))]
    fn run_native_chain(
        &self,
        id: u64,
        src: &str,
        requested: JitTier,
        counter: &Arc<AtomicUsize>,
    ) -> (RunResult, bool, JitTier) {
        for &tier in tier_chain(requested) {
            if let Some((code, proof_gen)) = self.get_or_compile_with_gen(id, src, tier) {
                if tier == JitTier::Tier2Optimized || requested == JitTier::Tier2Optimized {
                    self.store_l1(src, id, tier, proof_gen, &code, counter);
                }
                return self.dispatch_cached_code(id, src, tier, &code);
            }
        }
        // No native tier could emit this unit: a compiled tier was attempted and we
        // fell back to the interpreter — a clean deopt.
        self.blocklist_unit(id, src);
        (run_interpreter(src), true, JitTier::Tier0Interpreter)
    }

    /// Hosts without a native backend cannot compile any tier: an attempted
    /// compiled tier is unsupported, so the unit deopts cleanly to the interpreter.
    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "s390x",
        target_family = "wasm"
    )))]
    fn run_native_chain(
        &self,
        id: u64,
        src: &str,
        _requested: JitTier,
        _counter: &std::sync::Arc<AtomicUsize>,
    ) -> (RunResult, bool, JitTier) {
        self.record_deopt(id, src);
        (run_interpreter(src), true, JitTier::Tier0Interpreter)
    }

    /// Looks up `(id, tier)` in the cache or compiles+publishes it outside the lock.
    #[cfg(all(
        test,
        feature = "smt",
        any(all(target_arch = "x86_64", unix), all(target_arch = "aarch64", unix))
    ))]
    pub(super) fn get_or_compile(
        &self,
        id: u64,
        src: &str,
        tier: JitTier,
    ) -> Option<Arc<CachedCode>> {
        self.get_or_compile_with_gen(id, src, tier).map(|(code, _)| code)
    }

    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "s390x",
        target_family = "wasm"
    ))]
    fn take_pending_tier2_ir(&self, id: u64, src: &str) -> Option<PendingTier2Ir> {
        let mut units = self.units.write();
        let state = units.get_mut(&id)?;
        let pending = state.pending_tier2_ir.take()?;
        (pending.0.as_ref() == src).then_some(pending)
    }

    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "s390x",
        target_family = "wasm"
    ))]
    fn compile_for_runtime_slot(
        &self,
        id: u64,
        src: &str,
        tier: JitTier,
    ) -> (Option<Arc<CachedCode>>, Option<PendingTier2Ir>) {
        let mut prelowered = if tier == JitTier::Tier2Optimized {
            self.take_pending_tier2_ir(id, src)
        } else {
            None
        };
        let save_for_t2 =
            tier == JitTier::Tier1Baseline && self.tracker.tier2_threshold() < usize::MAX;
        let mut captured_t2: Option<PendingTier2Ir> = None;

        let compiled =
            super::cache::get_or_compile_shared_with(src, tier, self.use_shared_cache, || {
                let native_tier = match tier {
                    #[cfg(target_family = "wasm")]
                    JitTier::Tier1Baseline | JitTier::Tier2Optimized => NativeTier::Tier2Wasm,
                    #[cfg(not(target_family = "wasm"))]
                    JitTier::Tier1Baseline => NativeTier::Tier1Cnp,
                    #[cfg(not(target_family = "wasm"))]
                    JitTier::Tier2Optimized => NativeTier::Tier2Cranelift,
                    JitTier::Tier0Interpreter => return None,
                };
                crate::jit::with_compile_stack(|| {
                    let (lowered, schema) = if let Some((_, ir, sch)) = prelowered.take() {
                        crate::value::shape::ensure_schema_installed(sch.0, &sch.1);
                        (ir, sch)
                    } else {
                        let ir = crate::jit::ir_lower::lower_script_i32(src).ok()?;
                        let sch = crate::value::shape::snapshot_custom_shapes();
                        (ir, sch)
                    };
                    if save_for_t2 {
                        captured_t2 = Some((
                            Arc::from(src),
                            lowered.clone(),
                            (schema.0, Arc::clone(&schema.1)),
                        ));
                    }
                    super::cache::publish_lowered_native(
                        lowered,
                        src.to_string(),
                        native_tier,
                        schema,
                    )
                    .map(Arc::new)
                })
            });
        (compiled, captured_t2)
    }

    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "s390x",
        target_family = "wasm"
    ))]
    fn get_or_compile_with_gen(
        &self,
        id: u64,
        src: &str,
        tier: JitTier,
    ) -> Option<(Arc<CachedCode>, u64)> {
        // Single read-lock fast path: check unsupported and cached entry concurrently.
        let cached_state = {
            let units = self.units.read();
            if let Some(state) = units.get(&id) {
                if state.matches_src(src) && state.is_unsupported(tier) {
                    return None;
                }
                if let Some(slot) = state.slot(tier) {
                    let same_src = (std::ptr::eq(slot.code.src.as_ptr(), src.as_ptr())
                        && slot.code.src.len() == src.len())
                        || slot.code.src == src;
                    if same_src {
                        Some((Arc::clone(&slot.code), slot.proof_gen))
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        };

        if let Some((existing, slot_gen)) = cached_state {
            let cur_gen = crate::jit::verifier::proof_cache().generation();
            if cur_gen <= slot_gen {
                return Some((existing, slot_gen));
            }
            let republished = self.republish_if_proof_advanced(id, src, tier, existing);
            let new_gen = crate::jit::verifier::proof_cache().generation();
            return Some((republished, new_gen));
        }

        // Slow path: compile+publish OUTSIDE the units lock (consulting shared cache if enabled).
        let start = start_compile_timer();
        let (Some(arc), captured_t2) = self.compile_for_runtime_slot(id, src, tier) else {
            let mut units = self.units.write();
            self.ensure_units_capacity(&mut units, id);
            let state = units.entry(id).or_default();
            let was_active = Self::is_actively_deopting(state);
            state.bind_src(src);
            state.mark_unsupported(tier);
            self.sync_active_deopting_delta(was_active, Self::is_actively_deopting(state));
            return None;
        };
        let elapsed = elapsed_compile_duration(start);
        let proof_gen = crate::jit::verifier::proof_cache().generation();

        let (result, res_gen, recorded) = {
            let mut units = self.units.write();
            self.ensure_units_capacity(&mut units, id);
            let state = units.entry(id).or_default();
            let was_active = Self::is_actively_deopting(state);
            state.bind_src(src);
            self.sync_active_deopting_delta(was_active, Self::is_actively_deopting(state));
            if let Some(ir_t2) = captured_t2 {
                if state.tier2.is_none() {
                    state.pending_tier2_ir = Some(ir_t2);
                }
            }
            if let Some(existing_slot) = state.slot_mut(tier) {
                if existing_slot.code.src == src {
                    (Arc::clone(&existing_slot.code), existing_slot.proof_gen, false)
                } else {
                    if crate::is_debug_deopt_enabled() {
                        eprintln!(
                            "tiering: unit_id collision at id={id:#018x} tier={tier:?}; \
                             recompiling for the current source (content-verified cache)"
                        );
                    }
                    *existing_slot = CacheSlot { code: Arc::clone(&arc), proof_gen };
                    self.cache_epoch.fetch_add(1, Ordering::Release);
                    (arc, proof_gen, true)
                }
            } else {
                state.set_slot(tier, CacheSlot { code: Arc::clone(&arc), proof_gen });
                (arc, proof_gen, true)
            }
        };
        if recorded {
            self.record_compile(elapsed);
        }
        Some((result, res_gen))
    }

    /// M7 Phase-1 (Option B) next-invocation republish. Recompiles `(id, tier)` against
    /// the advanced proof cache and, if the emitted code actually changed, atomically
    /// swaps the newly-optimized unit into the cache for subsequent invocations and
    /// returns it; otherwise returns the unchanged unit.
    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "s390x",
        target_family = "wasm"
    ))]
    fn republish_if_proof_advanced(
        &self,
        id: u64,
        src: &str,
        tier: JitTier,
        current: Arc<CachedCode>,
    ) -> Arc<CachedCode> {
        let Some(recompiled) = compile_tier(src, tier) else {
            return current;
        };
        let mut units = self.units.write();
        let Some(state) = units.get_mut(&id) else {
            return current;
        };
        let Some(slot) = state.slot_mut(tier) else {
            return current;
        };
        if slot.code.src != src {
            return current;
        }
        slot.proof_gen = crate::jit::verifier::proof_cache().generation();
        if recompiled.code_hash == slot.code.code_hash {
            return Arc::clone(&slot.code);
        }
        let swapped = Arc::new(recompiled);
        slot.code = Arc::clone(&swapped);
        self.cache_epoch.fetch_add(1, Ordering::Release);
        self.record_republish();
        swapped
    }

    /// Records an M7 Phase-1 (Option B) next-invocation republish (C5 counter).
    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "s390x",
        target_family = "wasm"
    ))]
    fn record_republish(&self) {
        self.republishes.fetch_add(1, Ordering::Relaxed);
    }

    /// Records a successful compilation's latency (C5 compile-latency counter).
    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "s390x",
        target_family = "wasm"
    ))]
    fn record_compile(&self, elapsed: std::time::Duration) {
        let ns = u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX).max(1);
        let mut s = self.stats.lock();
        s.count += 1;
        s.last_ns = ns;
        s.total_ns = s.total_ns.saturating_add(ns);
        if ns > s.max_ns {
            s.max_ns = ns;
        }
    }

    /// Clears a unit's consecutive-deopt counter after a successful native run.
    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "s390x",
        target_family = "wasm"
    ))]
    fn reset_deopts(&self, id: u64, src: &str) {
        if self.active_deopting_units.load(Ordering::Acquire) == 0 {
            return;
        }
        if self
            .units
            .read()
            .get(&id)
            .is_none_or(|s| !s.matches_src(src) || !Self::is_actively_deopting(s))
        {
            return;
        }
        let mut units = self.units.write();
        if let Some(s) = units.get_mut(&id) {
            if s.matches_src(src) {
                let was_active = Self::is_actively_deopting(s);
                s.consecutive_deopts = 0;
                self.sync_active_deopting_delta(was_active, Self::is_actively_deopting(s));
            }
        }
    }

    /// Records a whole-unit deopt (C5 deopt-count) and blocklists the unit once it
    /// has deopted [`DEOPT_BLOCKLIST_THRESHOLD`] times in a row (thrash bound).
    fn record_deopt(&self, id: u64, src: &str) {
        let mut units = self.units.write();
        self.ensure_units_capacity(&mut units, id);
        let s = units.entry(id).or_default();
        let was_active = Self::is_actively_deopting(s);
        s.bind_src(src);
        s.consecutive_deopts += 1;
        if s.consecutive_deopts >= DEOPT_BLOCKLIST_THRESHOLD {
            s.blocklisted = true;
            #[cfg(any(
                target_arch = "x86_64",
                target_arch = "aarch64",
                target_arch = "riscv64",
                target_arch = "s390x",
                target_family = "wasm"
            ))]
            s.clear_cache();
            self.cache_epoch.fetch_add(1, Ordering::Release);
        }
        self.sync_active_deopting_delta(was_active, Self::is_actively_deopting(s));
        self.total_deopts.fetch_add(1, Ordering::AcqRel);
    }

    /// Immediately blocklists `id` on a structural capability miss (unsupported construct)
    /// so subsequent calls skip compilation attempts and run the interpreter directly.
    fn blocklist_unit(&self, id: u64, src: &str) {
        let mut units = self.units.write();
        self.ensure_units_capacity(&mut units, id);
        let s = units.entry(id).or_default();
        let was_active = Self::is_actively_deopting(s);
        s.bind_src(src);
        s.consecutive_deopts = DEOPT_BLOCKLIST_THRESHOLD;
        s.blocklisted = true;
        #[cfg(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "riscv64",
            target_arch = "s390x",
            target_family = "wasm"
        ))]
        s.clear_cache();
        self.sync_active_deopting_delta(was_active, Self::is_actively_deopting(s));
        self.cache_epoch.fetch_add(1, Ordering::Release);
        self.total_deopts.fetch_add(1, Ordering::AcqRel);
    }

    fn is_blocklisted(&self, id: u64, src: &str) -> bool {
        if self.total_deopts.load(Ordering::Acquire) == 0 {
            return false;
        }
        self.units.read().get(&id).is_some_and(|s| s.matches_src(src) && s.blocklisted)
    }

    // --- C5 public counters --------------------------------------------------

    /// Number of successful native compilations performed by this runtime.
    #[must_use]
    pub fn compile_count(&self) -> usize {
        self.stats.lock().count
    }

    /// Latency of the most recent successful compilation, in nanoseconds.
    #[must_use]
    pub fn last_compile_latency_ns(&self) -> u64 {
        self.stats.lock().last_ns
    }

    /// Maximum single-compilation latency observed, in nanoseconds.
    #[must_use]
    pub fn max_compile_latency_ns(&self) -> u64 {
        self.stats.lock().max_ns
    }

    /// Sum of all compilation latencies, in nanoseconds.
    #[must_use]
    pub fn total_compile_latency_ns(&self) -> u64 {
        self.stats.lock().total_ns
    }

    /// Total number of whole-unit deopts across all units (C5 deopt-count).
    #[must_use]
    pub fn deopt_count(&self) -> usize {
        self.total_deopts.load(Ordering::Relaxed)
    }

    /// Total number of M7 Phase-1 (Option B) next-invocation republishes: units whose
    /// native code was atomically swapped after a safety proof landed post-publication
    /// (C5 republish-count).
    #[must_use]
    pub fn republish_count(&self) -> usize {
        self.republishes.load(Ordering::Relaxed)
    }

    /// Whether `src`'s unit has been blocklisted (demoted to interpreter-only).
    #[must_use]
    pub fn is_unit_blocklisted(&self, src: &str) -> bool {
        self.is_blocklisted(unit_id(src), src)
    }
}

/// The process-global tiering runtime driving the default JIT entry points.
static GLOBAL: OnceLock<TieringRuntime> = OnceLock::new();

/// Returns the process-global [`TieringRuntime`] (production thresholds).
pub fn global_runtime() -> &'static TieringRuntime {
    GLOBAL.get_or_init(TieringRuntime::default)
}

/// Runs `src` through the given `runtime` — the testable tiering seam. The default
/// entry point [`crate::differential::run_jit`] calls this on [`global_runtime`].
#[must_use]
pub fn run_jit_with(runtime: &TieringRuntime, src: &str) -> (RunResult, bool, JitTier) {
    runtime.run(src)
}
