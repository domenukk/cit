//! Panic/Crash Trapping Oracle and Crash Report Generator.
//!
//! Evaluates multi-target execution results, classifies panics and differential divergences,
//! and automatically writes crash reports and reproducing `.js` scripts into `/tmp/fuzz_crashes/`.

use std::path::PathBuf;

use crate::fuzz::executor::{MultiTargetResult, TargetResult};
use crate::jit::tiering::NativeTier;

/// Classification of divergence between targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DifferentialDivergenceKind {
    /// Interpreter vs Tier 1 CNP mismatch.
    InterpVsTier1,
    /// Interpreter vs Tier 2 Cranelift mismatch.
    InterpVsTier2,
    /// Tier 1 CNP vs Tier 2 Cranelift mismatch.
    Tier1VsTier2,
    /// 3-way mismatch where all three outputs differ.
    ThreeWayMismatch,
}

impl DifferentialDivergenceKind {
    /// Short tag for filenames and reports.
    #[must_use]
    pub const fn tag(&self) -> &'static str {
        match self {
            Self::InterpVsTier1 => "divergence_interp_vs_tier1",
            Self::InterpVsTier2 => "divergence_interp_vs_tier2",
            Self::Tier1VsTier2 => "divergence_tier1_vs_tier2",
            Self::ThreeWayMismatch => "divergence_3way",
        }
    }
}

/// Detailed classification of bugs found by the oracle.
#[derive(Debug, Clone)]
pub enum FuzzBug {
    /// Target 1 (Interpreter) panicked with a Rust panic.
    InterpreterPanic {
        /// Panic message.
        panic_message: String,
        /// Captured stack backtrace.
        backtrace: String,
        /// Reproducing input script.
        script: String,
    },
    /// Target 2 or Target 3 (JIT) panicked with a Rust panic.
    JitPanic {
        /// Native tier that panicked.
        tier: NativeTier,
        /// Panic message.
        panic_message: String,
        /// Captured stack backtrace.
        backtrace: String,
        /// Reproducing input script.
        script: String,
    },
    /// Differential divergence between Interpreter, Tier 1 CNP, and/or Tier 2 Cranelift.
    DifferentialDivergence {
        /// Kind of divergence.
        kind: DifferentialDivergenceKind,
        /// Interpreter result representation.
        interp_result: String,
        /// Tier 1 CNP result representation.
        tier1_result: String,
        /// Tier 2 Cranelift result representation.
        tier2_result: String,
        /// Reproducing input script.
        script: String,
    },
}

impl FuzzBug {
    /// Returns a short tag identifier for file naming.
    #[must_use]
    pub fn tag(&self) -> &'static str {
        match self {
            Self::InterpreterPanic { .. } => "interpreter_panic",
            Self::JitPanic { tier, .. } => match tier {
                NativeTier::Tier1Cnp => "jit_panic_tier1_cnp",
                NativeTier::Tier2Cranelift => "jit_panic_tier2_cranelift",
                NativeTier::Tier2Wasm => "jit_panic_tier2_wasm",
            },
            Self::DifferentialDivergence { kind, .. } => kind.tag(),
        }
    }

    /// Formats the reproducing JS script and detailed text report for this bug.
    /// Returns `(tag, script_content, report_content)`.
    #[must_use]
    pub fn format_report(&self) -> (&'static str, &str, String) {
        let tag = self.tag();
        match self {
            Self::InterpreterPanic { panic_message, backtrace, script } => {
                let report = format!(
                    "=== BOAJIT FUZZ CRASH REPORT: INTERPRETER PANIC ===\n\
                     Time: {}\n\
                     Tag: {}\n\
                     Panic Message: {}\n\n\
                     --- Stack Backtrace ---\n\
                     {}\n\n\
                     --- Reproducing Script ---\n\
                     {}\n",
                    timestamp_now_iso(),
                    tag,
                    panic_message,
                    backtrace,
                    script
                );
                (tag, script, report)
            }
            Self::JitPanic { tier, panic_message, backtrace, script } => {
                let report = format!(
                    "=== BOAJIT FUZZ CRASH REPORT: JIT PANIC ({tier:?}) ===\n\
                     Time: {}\n\
                     Tag: {}\n\
                     Tier: {:?}\n\
                     Panic Message: {}\n\n\
                     --- Stack Backtrace ---\n\
                     {}\n\n\
                     --- Reproducing Script ---\n\
                     {}\n",
                    timestamp_now_iso(),
                    tag,
                    tier,
                    panic_message,
                    backtrace,
                    script
                );
                (tag, script, report)
            }
            Self::DifferentialDivergence {
                kind,
                interp_result,
                tier1_result,
                tier2_result,
                script,
            } => {
                let report = format!(
                    "=== BOAJIT FUZZ CRASH REPORT: DIFFERENTIAL DIVERGENCE ===\n\
                     Time: {}\n\
                     Tag: {}\n\
                     Kind: {:?}\n\n\
                     --- Execution Outcomes ---\n\
                     Interpreter Result : {}\n\
                     Tier 1 CNP Result  : {}\n\
                     Tier 2 Cranelift   : {}\n\n\
                     --- Reproducing Script ---\n\
                     {}\n",
                    timestamp_now_iso(),
                    tag,
                    kind,
                    interp_result,
                    tier1_result,
                    tier2_result,
                    script
                );
                (tag, script, report)
            }
        }
    }
}

/// Overall outcome of evaluating a multi-target execution.
#[derive(Debug, Clone)]
pub enum FuzzOutcome {
    /// All targets executed without panic and produced agreeing outputs (or clean deopts).
    Pass,
    /// A panic or differential divergence was detected.
    Bug(FuzzBug),
}

impl FuzzOutcome {
    /// Returns `true` if all targets passed without bug.
    #[must_use]
    pub fn is_pass(&self) -> bool {
        matches!(self, FuzzOutcome::Pass)
    }

    /// Returns `true` if a bug was detected.
    #[must_use]
    pub fn is_bug(&self) -> bool {
        matches!(self, FuzzOutcome::Bug(_))
    }

    /// Returns reference to [`FuzzBug`] if a bug was detected.
    #[must_use]
    pub fn bug(&self) -> Option<&FuzzBug> {
        match self {
            FuzzOutcome::Bug(b) => Some(b),
            _ => None,
        }
    }
}

/// Classifies the execution outcome from a [`MultiTargetResult`].
#[must_use]
pub fn classify_outcome(script: &str, results: &MultiTargetResult) -> FuzzOutcome {
    // 1. Check Interpreter Panic (highest severity reference failure)
    if let TargetResult::Panic { ref message, ref backtrace } = results.interpreter {
        return FuzzOutcome::Bug(FuzzBug::InterpreterPanic {
            panic_message: message.clone(),
            backtrace: backtrace.clone(),
            script: script.to_string(),
        });
    }

    // 2. Check JIT Panics
    if let TargetResult::Panic { ref message, ref backtrace } = results.tier1_cnp {
        return FuzzOutcome::Bug(FuzzBug::JitPanic {
            tier: NativeTier::Tier1Cnp,
            panic_message: message.clone(),
            backtrace: backtrace.clone(),
            script: script.to_string(),
        });
    }

    if let TargetResult::Panic { ref message, ref backtrace } = results.tier2_cranelift {
        return FuzzOutcome::Bug(FuzzBug::JitPanic {
            tier: NativeTier::Tier2Cranelift,
            panic_message: message.clone(),
            backtrace: backtrace.clone(),
            script: script.to_string(),
        });
    }

    // 3. Check Differential Divergence across non-deopt outputs
    let interp_res = results.interpreter.run_result();
    let tier1_res = results.tier1_cnp.run_result();
    let tier2_res = results.tier2_cranelift.run_result();

    let interp_t1_mismatch = match (interp_res, tier1_res) {
        (Some(i), Some(t1)) => !i.equiv(t1),
        _ => false,
    };

    let interp_t2_mismatch = match (interp_res, tier2_res) {
        (Some(i), Some(t2)) => !i.equiv(t2),
        _ => false,
    };

    let tier1_t2_mismatch = match (tier1_res, tier2_res) {
        (Some(t1), Some(t2)) => !t1.equiv(t2),
        _ => false,
    };

    if interp_t1_mismatch || interp_t2_mismatch || tier1_t2_mismatch {
        let kind = if interp_t1_mismatch && interp_t2_mismatch && tier1_t2_mismatch {
            DifferentialDivergenceKind::ThreeWayMismatch
        } else if interp_t1_mismatch {
            DifferentialDivergenceKind::InterpVsTier1
        } else if interp_t2_mismatch {
            DifferentialDivergenceKind::InterpVsTier2
        } else {
            DifferentialDivergenceKind::Tier1VsTier2
        };

        return FuzzOutcome::Bug(FuzzBug::DifferentialDivergence {
            kind,
            interp_result: format_target_res(&results.interpreter),
            tier1_result: format_target_res(&results.tier1_cnp),
            tier2_result: format_target_res(&results.tier2_cranelift),
            script: script.to_string(),
        });
    }

    FuzzOutcome::Pass
}

fn format_target_res(res: &TargetResult) -> String {
    match res {
        TargetResult::Success(r) => format!("{r:?}"),
        TargetResult::Deopt => "Deopt".to_string(),
        TargetResult::Panic { message, .. } => format!("Panic({message})"),
    }
}

fn timestamp_now_iso() -> String {
    #[cfg(not(target_family = "wasm"))]
    {
        use std::time::{SystemTime, UNIX_EPOCH};
        let duration = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
        let secs = duration.as_secs();
        let millis = duration.subsec_millis();
        format!("{secs}.{millis:03}")
    }
    #[cfg(target_family = "wasm")]
    {
        String::from("0.000")
    }
}

/// Differential fuzzing oracle and crash reporter.
#[derive(Debug, Clone)]
pub struct FuzzOracle {
    crash_dir: PathBuf,
    auto_report: bool,
}

impl Default for FuzzOracle {
    fn default() -> Self {
        Self { crash_dir: PathBuf::from("/tmp/fuzz_crashes"), auto_report: true }
    }
}

impl FuzzOracle {
    /// Creates a new `FuzzOracle` writing crash reports to `/tmp/fuzz_crashes`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a `FuzzOracle` with a custom crash report directory (e.g. for testing).
    #[must_use]
    pub fn with_crash_dir(crash_dir: impl Into<PathBuf>) -> Self {
        Self { crash_dir: crash_dir.into(), auto_report: true }
    }

    /// Sets whether crash reports are automatically written on bug detection.
    pub fn set_auto_report(&mut self, auto_report: bool) {
        self.auto_report = auto_report;
    }

    /// Returns the crash directory path.
    #[must_use]
    pub fn crash_dir(&self) -> &std::path::Path {
        &self.crash_dir
    }

    /// Evaluates `MultiTargetResult` for `script` and classifies the outcome.
    /// If a bug is detected and `auto_report` is enabled, automatically writes crash reports and `.js` repro scripts.
    pub fn evaluate(&self, script: &str, results: &MultiTargetResult) -> FuzzOutcome {
        let outcome = classify_outcome(script, results);
        if self.auto_report {
            if let FuzzOutcome::Bug(ref bug) = outcome {
                if let Err(e) = self.write_crash_report(bug) {
                    eprintln!("Failed to write crash report to {:?}: {e}", self.crash_dir);
                }
            }
        }
        outcome
    }

    /// Writes a crash report `.txt` and reproducing `.js` script into `crash_dir`.
    /// Returns the paths of `(js_file, txt_file)`.
    pub fn write_crash_report(&self, bug: &FuzzBug) -> std::io::Result<(PathBuf, PathBuf)> {
        std::fs::create_dir_all(&self.crash_dir)?;

        #[cfg(not(target_family = "wasm"))]
        let timestamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        #[cfg(target_family = "wasm")]
        let timestamp = 0u128;

        let (tag, script_content, report_content) = bug.format_report();

        let js_filename = format!("crash_{timestamp}_{tag}.js");
        let txt_filename = format!("crash_{timestamp}_{tag}.txt");

        let js_path = self.crash_dir.join(js_filename);
        let txt_path = self.crash_dir.join(txt_filename);

        std::fs::write(&js_path, script_content)?;
        std::fs::write(&txt_path, report_content)?;

        Ok((js_path, txt_path))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::executor::execute_all_targets;
    use crate::value::{NormValue, RunResult};

    #[test]
    fn test_classify_pass_matching_results() {
        let res = MultiTargetResult {
            interpreter: TargetResult::Success(RunResult::Value(NormValue::Number(42.0))),
            tier1_cnp: TargetResult::Success(RunResult::Value(NormValue::Number(42.0))),
            tier2_cranelift: TargetResult::Success(RunResult::Value(NormValue::Number(42.0))),
        };
        let outcome = classify_outcome("42", &res);
        assert!(outcome.is_pass());
    }

    #[test]
    fn test_classify_pass_with_deopts() {
        let res = MultiTargetResult {
            interpreter: TargetResult::Success(RunResult::Value(NormValue::Number(42.0))),
            tier1_cnp: TargetResult::Deopt,
            tier2_cranelift: TargetResult::Deopt,
        };
        let outcome = classify_outcome("complex_object_code", &res);
        assert!(outcome.is_pass());
    }

    #[test]
    fn test_classify_interpreter_panic() {
        let res = MultiTargetResult {
            interpreter: TargetResult::Panic {
                message: "Interp assert failure".to_string(),
                backtrace: "bt_interp".to_string(),
            },
            tier1_cnp: TargetResult::Success(RunResult::Value(NormValue::Number(1.0))),
            tier2_cranelift: TargetResult::Success(RunResult::Value(NormValue::Number(1.0))),
        };
        let outcome = classify_outcome("bad_script", &res);
        assert!(outcome.is_bug());
        if let FuzzOutcome::Bug(FuzzBug::InterpreterPanic { panic_message, backtrace, .. }) =
            outcome
        {
            assert_eq!(panic_message, "Interp assert failure");
            assert_eq!(backtrace, "bt_interp");
        } else {
            panic!("Expected InterpreterPanic, got {outcome:?}");
        }
    }

    #[test]
    fn test_classify_jit_panic_tier1() {
        let res = MultiTargetResult {
            interpreter: TargetResult::Success(RunResult::Value(NormValue::Number(1.0))),
            tier1_cnp: TargetResult::Panic {
                message: "CNP stencil overflow".to_string(),
                backtrace: "bt_tier1".to_string(),
            },
            tier2_cranelift: TargetResult::Success(RunResult::Value(NormValue::Number(1.0))),
        };
        let outcome = classify_outcome("bad_jit_script", &res);
        assert!(outcome.is_bug());
        if let FuzzOutcome::Bug(FuzzBug::JitPanic { tier, panic_message, .. }) = outcome {
            assert_eq!(tier, NativeTier::Tier1Cnp);
            assert_eq!(panic_message, "CNP stencil overflow");
        } else {
            panic!("Expected JitPanic for Tier1, got {outcome:?}");
        }
    }

    #[test]
    fn test_classify_jit_panic_tier2() {
        let res = MultiTargetResult {
            interpreter: TargetResult::Success(RunResult::Value(NormValue::Number(1.0))),
            tier1_cnp: TargetResult::Success(RunResult::Value(NormValue::Number(1.0))),
            tier2_cranelift: TargetResult::Panic {
                message: "Cranelift lowering panic".to_string(),
                backtrace: "bt_tier2".to_string(),
            },
        };
        let outcome = classify_outcome("bad_cl_script", &res);
        assert!(outcome.is_bug());
        if let FuzzOutcome::Bug(FuzzBug::JitPanic { tier, panic_message, .. }) = outcome {
            assert_eq!(tier, NativeTier::Tier2Cranelift);
            assert_eq!(panic_message, "Cranelift lowering panic");
        } else {
            panic!("Expected JitPanic for Tier2, got {outcome:?}");
        }
    }

    #[test]
    fn test_classify_differential_divergence_interp_vs_tier1() {
        let res = MultiTargetResult {
            interpreter: TargetResult::Success(RunResult::Value(NormValue::Number(10.0))),
            tier1_cnp: TargetResult::Success(RunResult::Value(NormValue::Number(20.0))),
            tier2_cranelift: TargetResult::Deopt,
        };
        let outcome = classify_outcome("mismatch_script", &res);
        assert!(outcome.is_bug());
        if let FuzzOutcome::Bug(FuzzBug::DifferentialDivergence { kind, .. }) = outcome {
            assert_eq!(kind, DifferentialDivergenceKind::InterpVsTier1);
        } else {
            panic!("Expected DifferentialDivergence(InterpVsTier1), got {outcome:?}");
        }
    }

    #[test]
    fn test_classify_differential_divergence_interp_vs_tier2() {
        let res = MultiTargetResult {
            interpreter: TargetResult::Success(RunResult::Value(NormValue::Number(10.0))),
            tier1_cnp: TargetResult::Deopt,
            tier2_cranelift: TargetResult::Success(RunResult::Value(NormValue::Number(30.0))),
        };
        let outcome = classify_outcome("mismatch_script", &res);
        assert!(outcome.is_bug());
        if let FuzzOutcome::Bug(FuzzBug::DifferentialDivergence { kind, .. }) = outcome {
            assert_eq!(kind, DifferentialDivergenceKind::InterpVsTier2);
        } else {
            panic!("Expected DifferentialDivergence(InterpVsTier2), got {outcome:?}");
        }
    }

    #[test]
    fn test_classify_differential_divergence_tier1_vs_tier2() {
        let res = MultiTargetResult {
            interpreter: TargetResult::Deopt,
            tier1_cnp: TargetResult::Success(RunResult::Value(NormValue::Number(20.0))),
            tier2_cranelift: TargetResult::Success(RunResult::Value(NormValue::Number(30.0))),
        };
        let outcome = classify_outcome("mismatch_script", &res);
        assert!(outcome.is_bug());
        if let FuzzOutcome::Bug(FuzzBug::DifferentialDivergence { kind, .. }) = outcome {
            assert_eq!(kind, DifferentialDivergenceKind::Tier1VsTier2);
        } else {
            panic!("Expected DifferentialDivergence(Tier1VsTier2), got {outcome:?}");
        }
    }

    #[test]
    fn test_classify_differential_divergence_3way() {
        let res = MultiTargetResult {
            interpreter: TargetResult::Success(RunResult::Value(NormValue::Number(10.0))),
            tier1_cnp: TargetResult::Success(RunResult::Value(NormValue::Number(20.0))),
            tier2_cranelift: TargetResult::Success(RunResult::Value(NormValue::Number(30.0))),
        };
        let outcome = classify_outcome("mismatch_script", &res);
        assert!(outcome.is_bug());
        if let FuzzOutcome::Bug(FuzzBug::DifferentialDivergence { kind, .. }) = outcome {
            assert_eq!(kind, DifferentialDivergenceKind::ThreeWayMismatch);
        } else {
            panic!("Expected DifferentialDivergence(ThreeWayMismatch), got {outcome:?}");
        }
    }

    #[test]
    fn test_write_crash_report_and_repro_js() {
        let temp_dir = std::env::temp_dir().join("boajit_test_crashes");
        let _ = std::fs::remove_dir_all(&temp_dir);

        let oracle = FuzzOracle::with_crash_dir(&temp_dir);
        assert_eq!(oracle.crash_dir(), temp_dir);

        let bug = FuzzBug::JitPanic {
            tier: NativeTier::Tier1Cnp,
            panic_message: "Test panic message".to_string(),
            backtrace: "Test backtrace trace".to_string(),
            script: "let x = 1 + 2;\nx;".to_string(),
        };

        let (js_path, txt_path) =
            oracle.write_crash_report(&bug).expect("Failed to write crash report");

        assert!(js_path.exists());
        assert!(txt_path.exists());

        let js_content = std::fs::read_to_string(&js_path).unwrap();
        assert_eq!(js_content, "let x = 1 + 2;\nx;");

        let txt_content = std::fs::read_to_string(&txt_path).unwrap();
        assert!(txt_content.contains("BOAJIT FUZZ CRASH REPORT"));
        assert!(txt_content.contains("Test panic message"));
        assert!(txt_content.contains("Test backtrace trace"));
        assert!(txt_content.contains("jit_panic_tier1_cnp"));

        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn test_oracle_evaluate_real_script_pass() {
        let temp_dir = std::env::temp_dir().join("boajit_oracle_eval_test");
        let _oracle = FuzzOracle::with_crash_dir(&temp_dir);
        let script = "let a = 10; let b = 20; a + b;";
        let results = execute_all_targets(script);
        let outcome = classify_outcome(script, &results);
        assert!(outcome.is_pass());
        assert!(outcome.bug().is_none());

        let _ = std::fs::remove_dir_all(&temp_dir);
    }
}
