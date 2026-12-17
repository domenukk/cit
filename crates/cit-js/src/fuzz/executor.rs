//! Multi-Target Executor with Panic Trapping (`catch_unwind`).
//!
//! Executes ECMAScript programs across three distinct target engines:
//! 1. Target 1: Boa Reference Interpreter (`boa_engine::Context::eval`).
//! 2. Target 2: Tier 1 Copy-and-Patch Baseline JIT (`NativeTier::Tier1Cnp`).
//! 3. Target 3: Tier 2 Cranelift Optimizing JIT (`NativeTier::Tier2Cranelift`).
//!
//! Wraps target invocation inside `std::panic::catch_unwind` to trap compiler
//! or execution panics, capturing stack backtraces and panic payloads cleanly.

use std::panic::{catch_unwind, AssertUnwindSafe};

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x"
))]
use crate::differential::with_native_tier;
use crate::jit::tiering::NativeTier;
use crate::value::RunResult;

/// Outcome of executing a single target engine on an input program.
#[derive(Debug, Clone)]
pub enum TargetResult {
    /// Target executed cleanly and returned a JS value or JS throw.
    Success(RunResult),
    /// Target deoptimized cleanly / is unsupported for this unit.
    Deopt,
    /// Target suffered a Rust panic inside compilation or execution.
    Panic {
        /// Extracted panic message string.
        message: String,
        /// Captured stack backtrace string.
        backtrace: String,
    },
}

impl TargetResult {
    /// Returns `true` if this result is a Rust panic.
    #[must_use]
    pub fn is_panic(&self) -> bool {
        matches!(self, TargetResult::Panic { .. })
    }

    /// Returns `true` if this result is a successful execution with a JS value or throw.
    #[must_use]
    pub fn is_success(&self) -> bool {
        matches!(self, TargetResult::Success(_))
    }

    /// Returns `true` if this result is a clean deopt.
    #[must_use]
    pub fn is_deopt(&self) -> bool {
        matches!(self, TargetResult::Deopt)
    }

    /// Returns the inner [`RunResult`] if successful.
    #[must_use]
    pub fn run_result(&self) -> Option<&RunResult> {
        match self {
            TargetResult::Success(r) => Some(r),
            _ => None,
        }
    }
}

/// Combined execution result across all three targets for a single input script.
#[derive(Debug, Clone)]
pub struct MultiTargetResult {
    /// Target 1: Boa Interpreter (`boa_engine::Context::eval`).
    pub interpreter: TargetResult,
    /// Target 2: Tier 1 CNP Baseline JIT (`NativeTier::Tier1Cnp`).
    pub tier1_cnp: TargetResult,
    /// Target 3: Tier 2 Cranelift Optimizing JIT (`NativeTier::Tier2Cranelift`).
    pub tier2_cranelift: TargetResult,
}

/// Helper to extract panic message string from a panic payload.
#[must_use]
pub fn extract_panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&'static str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "Unknown panic payload".to_string()
    }
}

/// Maximum loop iterations allowed in the reference interpreter during fuzzing
/// before terminating with a `RuntimeLimitError`.
const FUZZ_MAX_LOOP_ITERATIONS: u64 = 50_000;

/// Maximum function recursion depth allowed in the reference interpreter during fuzzing.
const FUZZ_MAX_RECURSION_DEPTH: usize = 128;

/// Error prefix emitted by `boa_engine` when a runtime execution limit is exceeded.
const RUNTIME_LIMIT_ERROR_PREFIX: &str = "RuntimeLimitError";

/// Error substring emitted by `boa_engine` when `loop_iteration_limit` is exceeded.
const LOOP_LIMIT_EXCEEDED_SUBSTR: &str = "Maximum loop iteration limit";

/// Returns `true` if `res` is a `Throw` caused by exceeding `RuntimeLimits` in `boa_engine`.
#[must_use]
fn is_runtime_limit_throw(res: &TargetResult) -> bool {
    matches!(
        res,
        TargetResult::Success(RunResult::Throw(msg))
            if msg.contains(RUNTIME_LIMIT_ERROR_PREFIX) || msg.contains(LOOP_LIMIT_EXCEEDED_SUBSTR)
    )
}

/// Executes Target 1: Boa Interpreter (`boa_engine::Context::eval`) wrapped in `catch_unwind`.
///
/// Evaluates `src` using `boa_engine::Context::eval` inside panic-trapping `catch_unwind`
/// with bounded loop and recursion limits so mutated non-terminating loops cannot wedge workers.
#[must_use]
pub fn execute_interpreter(src: &str) -> TargetResult {
    let src_str = src.to_string();
    let panic_result = catch_unwind(AssertUnwindSafe(|| {
        cit::with_compile_stack(|| {
            let mut ctx = boa_engine::Context::default();
            ctx.runtime_limits_mut().set_loop_iteration_limit(FUZZ_MAX_LOOP_ITERATIONS);
            ctx.runtime_limits_mut().set_recursion_limit(FUZZ_MAX_RECURSION_DEPTH);
            ctx.runtime_limits_mut()
                .set_stack_size_limit(crate::differential::DEFAULT_BOA_STACK_SIZE_LIMIT);
            match ctx.eval(boa_engine::Source::from_bytes(&src_str)) {
                Ok(v) => RunResult::Value(crate::value::NormValue::from_js(&v, &mut ctx)),
                Err(e) => RunResult::Throw(e.to_string()),
            }
        })
    }));

    match panic_result {
        Ok(run_result) => TargetResult::Success(run_result),
        Err(payload) => {
            let message = extract_panic_message(&*payload);
            let backtrace = format!("{:?}", std::backtrace::Backtrace::capture());
            TargetResult::Panic { message, backtrace }
        }
    }
}

fn execute_native_tier_inner(src: &str, tier: NativeTier, compile_only: bool) -> TargetResult {
    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "s390x"
    ))]
    {
        let src_str = src.to_string();
        let panic_result = catch_unwind(AssertUnwindSafe(|| {
            cit::with_compile_stack(|| {
                with_native_tier(&src_str, tier, |call| if compile_only { None } else { call() })
            })
        }));

        match panic_result {
            Ok(Some(Some(norm_val))) => TargetResult::Success(RunResult::Value(norm_val)),
            Ok(_) => TargetResult::Deopt,
            Err(payload) => {
                let message = extract_panic_message(&*payload);
                let backtrace = format!("{:?}", std::backtrace::Backtrace::capture());
                TargetResult::Panic { message, backtrace }
            }
        }
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "s390x"
    )))]
    {
        let _ = (src, tier, compile_only);
        TargetResult::Deopt
    }
}

/// Executes Target 2 / Target 3: JIT Native Tier (Tier 1 CNP or Tier 2 Cranelift) wrapped in `catch_unwind`.
///
/// Compiles and executes `src` on the specified native tier inside panic-trapping `catch_unwind`.
/// Returns [`TargetResult::Success`] on valid execution, [`TargetResult::Deopt`] on clean deopt,
/// or [`TargetResult::Panic`] if JIT compilation/execution panics.
#[must_use]
pub fn execute_native_tier(src: &str, tier: NativeTier) -> TargetResult {
    execute_native_tier_inner(src, tier, false)
}

/// Executes `src` across all three targets with `catch_unwind` panic trapping.
///
/// When the reference interpreter hits `RuntimeLimitError` (e.g. a mutated infinite loop),
/// both native tiers are still compiled and published to trap compiler/optimizer/backend
/// panics without invoking the un-fueled native entry point.
#[must_use]
pub fn execute_all_targets(src: &str) -> MultiTargetResult {
    // SAFETY: No native JIT frame or borrowed `ObjHeader` root is live between fuzzer steps.
    unsafe { crate::value::collect(&[]) };
    let interpreter = execute_interpreter(src);
    let skip_native_exec = is_runtime_limit_throw(&interpreter);
    let tier1_cnp = execute_native_tier_inner(src, NativeTier::Tier1Cnp, skip_native_exec);
    let tier2_cranelift =
        execute_native_tier_inner(src, NativeTier::Tier2Cranelift, skip_native_exec);

    MultiTargetResult { interpreter, tier1_cnp, tier2_cranelift }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::value::NormValue;

    #[test]
    fn test_execute_interpreter_eval_number() {
        let res = execute_interpreter("10 + 20 * 2");
        assert!(res.is_success());
        if let TargetResult::Success(RunResult::Value(NormValue::Number(n))) = res {
            assert_eq!(n, 50.0);
        } else {
            panic!("Expected NormValue::Number(50.0), got {res:?}");
        }
    }

    #[test]
    fn test_execute_interpreter_throw() {
        let res = execute_interpreter("throw new Error('fuzz_test_error')");
        assert!(res.is_success());
        if let TargetResult::Success(RunResult::Throw(msg)) = res {
            assert!(msg.contains("fuzz_test_error"));
        } else {
            panic!("Expected RunResult::Throw, got {res:?}");
        }
    }

    #[test]
    fn test_execute_native_tier_tier1_i32() {
        let res = execute_native_tier("10 + 20", NativeTier::Tier1Cnp);
        #[cfg(any(all(target_arch = "x86_64", unix), all(target_arch = "aarch64", unix)))]
        {
            assert!(res.is_success());
            if let TargetResult::Success(RunResult::Value(NormValue::Number(n))) = res {
                assert_eq!(n, 30.0);
            } else {
                panic!("Expected NormValue::Number(30.0), got {res:?}");
            }
        }
        #[cfg(not(any(all(target_arch = "x86_64", unix), all(target_arch = "aarch64", unix))))]
        {
            assert!(res.is_deopt());
        }
    }

    #[test]
    fn test_execute_native_tier_tier2_i32() {
        let res = execute_native_tier("100 - 58", NativeTier::Tier2Cranelift);
        #[cfg(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "riscv64",
            target_arch = "s390x"
        ))]
        {
            assert!(res.is_success());
            if let TargetResult::Success(RunResult::Value(NormValue::Number(n))) = res {
                assert_eq!(n, 42.0);
            } else {
                panic!("Expected NormValue::Number(42.0), got {res:?}");
            }
        }
        #[cfg(not(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "riscv64",
            target_arch = "s390x"
        )))]
        {
            assert!(res.is_deopt());
        }
    }

    #[test]
    fn test_execute_all_targets_basic() {
        let res = execute_all_targets("5 * 5");
        assert!(res.interpreter.is_success());
        #[cfg(any(all(target_arch = "x86_64", unix), all(target_arch = "aarch64", unix)))]
        {
            assert!(res.tier1_cnp.is_success());
        }
        #[cfg(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "riscv64",
            target_arch = "s390x"
        ))]
        {
            assert!(res.tier2_cranelift.is_success());
        }
    }

    #[test]
    fn test_target_result_helpers() {
        let succ = TargetResult::Success(RunResult::Value(NormValue::Number(1.0)));
        assert!(succ.is_success());
        assert!(!succ.is_deopt());
        assert!(!succ.is_panic());
        assert!(succ.run_result().is_some());

        let deopt = TargetResult::Deopt;
        assert!(!deopt.is_success());
        assert!(deopt.is_deopt());
        assert!(!deopt.is_panic());
        assert!(deopt.run_result().is_none());

        let panic_res = TargetResult::Panic {
            message: "test_panic".to_string(),
            backtrace: "test_bt".to_string(),
        };
        assert!(!panic_res.is_success());
        assert!(!panic_res.is_deopt());
        assert!(panic_res.is_panic());
        assert!(panic_res.run_result().is_none());
    }

    #[test]
    fn test_extract_panic_message_str_and_string() {
        let panic_str: Box<dyn std::any::Any + Send> = Box::new("str_panic");
        assert_eq!(extract_panic_message(&*panic_str), "str_panic");

        let panic_string: Box<dyn std::any::Any + Send> = Box::new("string_panic".to_string());
        assert_eq!(extract_panic_message(&*panic_string), "string_panic");

        let panic_unknown: Box<dyn std::any::Any + Send> = Box::new(42i32);
        assert_eq!(extract_panic_message(&*panic_unknown), "Unknown panic payload");
    }

    #[test]
    fn test_panic_trapping_closure() {
        let panic_result = catch_unwind(AssertUnwindSafe(|| {
            panic!("forced_panic_for_test");
        }));
        assert!(panic_result.is_err());
        let payload = panic_result.unwrap_err();
        let msg = extract_panic_message(&*payload);
        assert_eq!(msg, "forced_panic_for_test");
    }

    #[test]
    fn test_execute_all_targets_infinite_loop_terminates_cleanly() {
        let res = execute_all_targets("var s = 0; while (0x7fffffff) { s = s + 1; } s");
        assert!(is_runtime_limit_throw(&res.interpreter));
        assert!(res.tier1_cnp.is_deopt());
        assert!(res.tier2_cranelift.is_deopt());
    }
}
