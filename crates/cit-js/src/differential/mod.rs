//! Differential harness (Contract C2): run a program through the real interpreter
//! and the JIT path, and compare the results.

pub mod e2e_harness;

use boa_engine::{Context, Source};

use crate::jit::hotness::JitTier;
use crate::value::{NormValue, RunResult};

// Re-exports of the M2a tiering seam. `run_jit_with`/`TieringRuntime` let tests
// (and future callers) drive tiering with an explicit runtime and injected
// thresholds; `NativeTier` is the tier selector used by the Tier-1==Tier-2
// parity tests and the JIT benchmarks.
pub use crate::differential_shrink::{
    js_divergence_class, shrink_js_divergence, shrink_js_with_classifier,
};
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
pub use crate::jit::tiering::NativeTier;
pub use crate::jit::tiering::{run_jit_with, TieringRuntime};

/// Outcome of running a program through both engine paths.
#[derive(Debug, Clone)]
pub struct DiffOutcome {
    /// Result from the real Boa interpreter (`Context::eval`).
    pub interp: RunResult,
    /// Result from the JIT path (which may deopt to the interpreter).
    pub jit: RunResult,
    /// Whether the JIT path deoptimized to the interpreter.
    pub deopted: bool,
    /// The tier the JIT path ended on.
    pub tier: JitTier,
    /// Whether the two results are considered equivalent.
    pub equivalent: bool,
}

/// Default recursion limit applied to Boa interpreter contexts.
pub const DEFAULT_BOA_RECURSION_LIMIT: usize = 256;

/// Default VM value-stack size limit applied to Boa interpreter contexts.
pub const DEFAULT_BOA_STACK_SIZE_LIMIT: usize = 512;

/// Default loop-iteration limit applied to Boa interpreter contexts.
pub const DEFAULT_BOA_LOOP_ITERATION_LIMIT: u64 = 50_000_000;

/// Applies bounded recursion, VM stack, and loop-iteration limits to a newly created
/// [`boa_engine::Context`] so untrusted JS cannot hang or overflow host stacks.
pub(crate) fn apply_default_runtime_limits(ctx: &mut Context) {
    let limits = ctx.runtime_limits_mut();
    limits.set_recursion_limit(DEFAULT_BOA_RECURSION_LIMIT);
    limits.set_stack_size_limit(DEFAULT_BOA_STACK_SIZE_LIMIT);
    limits.set_loop_iteration_limit(DEFAULT_BOA_LOOP_ITERATION_LIMIT);
}

/// Real interpreter oracle: `Context::eval`.
#[must_use]
pub fn run_interpreter(src: &str) -> RunResult {
    cit::with_compile_stack(|| {
        let mut ctx = Context::default();
        apply_default_runtime_limits(&mut ctx);
        match ctx.eval(Source::from_bytes(src)) {
            Ok(v) => RunResult::Value(NormValue::from_js(&v, &mut ctx)),
            Err(e) => RunResult::Throw(e.to_string()),
        }
    })
}

/// REAL JIT path (Contract C2), driven by the process-global adaptive
/// [`TieringRuntime`] (M2a). Each call
/// profiles the program through the
/// [`HotnessTracker`](crate::jit::hotness::HotnessTracker) and runs it on the tier
/// its invocation count has earned: the interpreter while cold (BY POLICY — not a
/// deopt), the Tier-1 CNP baseline while warm, and (on x86-64) the Tier-2
/// Cranelift optimizer while hot. It fails closed down the tier chain and finally
/// to the interpreter (a real deopt) on a runtime overflow bail or a unit no
/// native tier can emit. Published native code is cached per `(unit, tier)`, so a
/// hot unit is compiled once and re-invoked from the cache — no per-call
/// recompilation.
///
/// Returns `(result, deopted, tier)`; see [`crate::jit::tiering`] for the full
/// tiering, caching, and C5-counter contract.
#[must_use]
pub fn run_jit(src: &str) -> (RunResult, bool, JitTier) {
    crate::jit::tiering::global_runtime().run(src)
}

/// Compiles `src` with the chosen native `tier`, publishes it to W^X memory ONCE, and invokes
/// `run` with a callable that executes the native unit and marshals its result (`None` == bail /
/// deopt). Returns `None` if `tier` is unavailable on this OS/CPU or the program is outside the
/// backend's subset; otherwise `Some(run(..))`.
///
/// The RX mapping (owned by the `CachedCode` returned by [`crate::jit::tiering::publish_native`])
/// is held live for the entire duration of `run`, so a caller may invoke the callable repeatedly
/// without paying compilation cost per call.
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
pub fn with_native_tier<R>(
    src: &str,
    tier: NativeTier,
    run: impl FnOnce(&mut dyn FnMut() -> Option<NormValue>) -> R,
) -> Option<R> {
    let code = crate::jit::tiering::publish_native(src, tier)?;
    // `code` owns the RX mapping; holding it across `run` keeps every invocation of
    // the callable valid, and dropping it at scope end releases the mapping.
    let mut call = || code.call_option();
    Some(run(&mut call))
}

/// Runs a program through the interpreter and the process-global adaptive JIT
/// [`TieringRuntime`](crate::jit::tiering) and compares them. Thin wrapper over
/// [`run_both_with`] on the global runtime; see it for the tier/equivalence
/// semantics.
#[must_use]
pub fn run_both(src: &str) -> DiffOutcome {
    run_both_with(crate::jit::tiering::global_runtime(), src)
}

/// Runs a program through the interpreter and an explicit, caller-supplied
/// [`TieringRuntime`], returning the full differential outcome. This is the
/// tiering-aware companion to [`run_jit_with`]: callers (tests, harnesses) can
/// drive tiering deterministically with injected thresholds and an isolated
/// profiling/cache state, instead of the shared global runtime. `equivalent` is
/// true when the JIT result matches the interpreter, OR when a genuine deopt fell
/// back to the interpreter (whose value is then authoritative).
#[must_use]
pub fn run_both_with(runtime: &TieringRuntime, src: &str) -> DiffOutcome {
    let interp = run_interpreter(src);
    let (jit, deopted, tier) = run_jit_with(runtime, src);
    let equivalent = interp.equiv(&jit) || (deopted && jit.equiv(&interp));
    DiffOutcome { interp, jit, deopted, tier, equivalent }
}

#[cfg(test)]
mod tests_loops_and_heap;
#[cfg(test)]
mod tests_numeric;
#[cfg(test)]
mod tests_tier_parity;
#[cfg(test)]
mod tests_unary_and_select;
