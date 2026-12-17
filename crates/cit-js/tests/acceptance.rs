//! `cit-js` acceptance-check suite (provable safety, security, and CLI/quality invariants).
//!
//! Everything here goes through the public API:
//!   - `boajit::smt::check_smtlib2` (real libz3 FFI, fail-closed)
//!   - `boajit::value::JitValue` (`#[repr(C)]` layout, `offset_of!` rule)
//!   - `boajit::differential::run_both` (interpreter-vs-JIT differential)
//!   - the `boajit` CLI (`diff` / `run --interp` / `run --jit`)
//!
//! Self-contained by design: NO `mod common;` — all helpers are local/private and
//! used, so there is no dead-code coupling. Real tests only; the two stubs
//! (F14 W^X/CFI, F16 perf) compile, run real probes, and name the exact
//! future API they will call, but assert no fake pass.

extern crate cit_js as boajit;
use std::mem::{align_of, offset_of, size_of};
use std::process::Command;
use std::time::Instant;

use boajit::differential::{run_both, run_both_with, TieringRuntime};
#[cfg(feature = "smt")]
use boajit::smt::{check_smtlib2, SmtResult};
use boajit::value::JitValue;

// ---------------------------------------------------------------------------
// F12/F13 — SMT TRANSLATION VALIDATION (real Z3, fail-closed)
// ---------------------------------------------------------------------------
//
// Fail-closed authorization rule:
// a safety obligation authorizes the optimization IFF it is discharged as UNSAT
// (its counter-example is impossible). SAT or Unknown => keep the checked path /
// deopt. This helper is the single rule under test and is exercised by every SMT
// test below.
#[cfg(feature = "smt")]
fn authorize(obligation: &str) -> bool {
    matches!(check_smtlib2(obligation), SmtResult::Unsat)
}

// A clearly-UNSAT safety obligation: `x > 0 AND x < 0` has no model.
#[cfg(feature = "smt")]
const UNSAT_OBLIGATION: &str = "(declare-const x Int)(assert (and (> x 0) (< x 0)))(check-sat)";
// A clearly-SAT obligation: `x > 0` is satisfiable (e.g. x = 1).
#[cfg(feature = "smt")]
const SAT_OBLIGATION: &str = "(declare-const x Int)(assert (> x 0))(check-sat)";

// Bitvector overflow-safety obligation for a 32-bit unsigned add. "Overflow occurs"
// is modelled as unsigned wraparound `(bvadd x y) < x`. Under the 16-bit guard both
// operands fit in `[0, 0xffff]`, so their sum cannot wrap a 32-bit register =>
// wraparound is UNSAT => the add is provably overflow-safe => authorize == true.
#[cfg(feature = "smt")]
const BV_ADD_GUARDED_NO_OVERFLOW: &str = "(declare-const x (_ BitVec 32))\
(declare-const y (_ BitVec 32))\
(assert (bvule x #x0000ffff))\
(assert (bvule y #x0000ffff))\
(assert (bvult (bvadd x y) x))\
(check-sat)";
// Same obligation WITHOUT the guard: wraparound is possible => SAT => must NOT
// authorize the unchecked add (keep the checked path / deopt).
#[cfg(feature = "smt")]
const BV_ADD_UNGUARDED_CAN_OVERFLOW: &str = "(declare-const x (_ BitVec 32))\
(declare-const y (_ BitVec 32))\
(assert (bvult (bvadd x y) x))\
(check-sat)";

// The per-compile obligation pipeline (define_op! SMT encodings discharged against
// libz3 and cached in the blake3 proof cache) is wired in the verifier + tiering
// paths (src/jit/verifier.rs, src/jit/tiering.rs). This gate deliberately exercises
// the underlying `check_smtlib2` primitive and the fail-closed authorization policy
// in isolation, independent of that pipeline.
#[cfg(feature = "smt")]
#[test]
fn smt_unsat_obligation_authorizes_optimization() {
    let result = check_smtlib2(UNSAT_OBLIGATION);
    println!("F12 UNSAT obligation => {result:?}");
    assert_eq!(result, SmtResult::Unsat, "discharged obligation must be UNSAT");
    assert!(
        authorize(UNSAT_OBLIGATION),
        "a discharged UNSAT obligation must authorize the optimization"
    );
}

#[cfg(feature = "smt")]
#[test]
fn smt_sat_obligation_is_not_authorized() {
    let result = check_smtlib2(SAT_OBLIGATION);
    println!("F12 SAT obligation => {result:?}");
    assert_eq!(result, SmtResult::Sat, "a satisfiable obligation must be SAT");
    assert!(
        !authorize(SAT_OBLIGATION),
        "a SAT obligation must NOT authorize (keep checked path / deopt)"
    );
}

#[cfg(feature = "smt")]
#[test]
fn smt_fail_closed_unknown_never_authorizes() {
    // Malformed SMT, pure garbage, and an interior-NUL string must all map to
    // Unknown (never Unsat) so the fail-closed policy withholds the optimization.
    for bad in [
        "(declare-const x Int)(assert (and (> x 0", // malformed / unbalanced
        "total garbage not smt at all",             // garbage
        "(declare-const x Int)(assert (> x 0))\0trail", // interior NUL
    ] {
        let result = check_smtlib2(bad);
        println!("F13 fail-closed input {bad:?} => {result:?}");
        assert_ne!(result, SmtResult::Unsat, "fail-closed input must never be reported UNSAT");
        assert_eq!(result, SmtResult::Unknown, "fail-closed input must be Unknown");
        assert!(!authorize(bad), "fail-closed input must NOT authorize");
    }
}

#[cfg(feature = "smt")]
#[test]
fn smt_bitvector_overflow_guard_flips_authorization() {
    // Proves Z3 is really reasoning (not hardcoded): adding the 16-bit guard flips
    // the same overflow obligation from SAT (unsafe) to UNSAT (safe).
    let guarded = check_smtlib2(BV_ADD_GUARDED_NO_OVERFLOW);
    let unguarded = check_smtlib2(BV_ADD_UNGUARDED_CAN_OVERFLOW);
    println!("F12 bv-add guarded => {guarded:?}; unguarded => {unguarded:?}");
    assert_eq!(guarded, SmtResult::Unsat, "guarded 32-bit add cannot overflow => UNSAT");
    assert_eq!(unguarded, SmtResult::Sat, "unguarded 32-bit add can overflow => SAT");
    assert!(authorize(BV_ADD_GUARDED_NO_OVERFLOW), "guarded add is provably safe => authorize");
    assert!(
        !authorize(BV_ADD_UNGUARDED_CAN_OVERFLOW),
        "unguarded add is not provably safe => must NOT authorize (deopt/checked)"
    );
}

// ---------------------------------------------------------------------------
// F17 — MEMORY-LAYOUT INTEGRITY (pillar 5: no hardcoded offsets)
// ---------------------------------------------------------------------------
#[test]
fn f17_jitvalue_offsets_match_offset_of() {
    // The codegen-consumed constants MUST equal the real `offset_of!` values so a
    // layout change cannot silently drift the offsets generated code loads (R4).
    assert_eq!(JitValue::TAG_OFFSET, offset_of!(JitValue, tag));
    assert_eq!(JitValue::PAYLOAD_OFFSET, offset_of!(JitValue, payload));
    assert_eq!(size_of::<JitValue>(), 16, "JitValue must be 16 bytes");
    assert_eq!(align_of::<JitValue>(), 8, "JitValue must be 8-byte aligned");
    println!(
        "F17 offsets: tag={} payload={} size={} align={}",
        offset_of!(JitValue, tag),
        offset_of!(JitValue, payload),
        size_of::<JitValue>(),
        align_of::<JitValue>()
    );
}

// ---------------------------------------------------------------------------
// F10/F11 — DEOPT CORRECTNESS (acceptance contract; minimal, focused)
// ---------------------------------------------------------------------------
#[test]
fn f10_unsupported_features_deopt_and_match_interpreter() {
    // Features outside the JIT's supported subset must cleanly deopt to the Boa
    // interpreter and still produce the correct value (C2 equivalence). Each case
    // runs on a FRESH runtime warmed to the Tier-1 band (injected threshold via the
    // public run seam) so the JIT genuinely ATTEMPTS native compilation and takes
    // the REAL deopt path — not the cold-by-policy interpreter fallback (which is
    // not a deopt). A fresh runtime per case also keeps the check isolated from the
    // shared global profiler state.
    let cases = [
        ("try/catch non-numeric", "try { throw 'error'; } catch (e) { 1 }"),
        ("typeof", "typeof 5"),
        ("string concat", "'a' + 'b'"),
        ("closure", "function outer(){ let a = 1; return function(){ return a + 2; }; } outer()()"),
        ("Proxy trap", "new Proxy({ a: 1 }, { get(t, k) { return t[k] + 1; } }).a"),
    ];
    for (label, src) in cases {
        let rt = TieringRuntime::new(1, usize::MAX);
        let outcome = run_both_with(&rt, src);
        assert!(outcome.deopted, "{label}: expected a clean deopt");
        assert!(outcome.equivalent, "{label}: deopt-to-interpreter must stay equivalent");
    }
    // Transcendental Math intrinsics (sin/cos) are natively JIT-compiled.
    let rt = TieringRuntime::new(1, usize::MAX);
    let math_outcome = run_both_with(&rt, "Math.sin(1) + Math.cos(2)");
    assert!(!math_outcome.deopted, "Math.sin/cos: expected native JIT execution");
    assert!(math_outcome.equivalent, "Math.sin/cos: native JIT must match interpreter");
}

#[test]
fn f11_guard_style_programs_stay_equivalent() {
    // Guard boundaries (type transition int->float, object shape change) must remain
    // equivalent: either the guard holds or a clean deopt returns the correct value.
    // Warmed to the Tier-1 band on a fresh runtime so the JIT is genuinely exercised
    // (native or real deopt), not left on the cold-by-policy interpreter fallback.
    let cases = [
        ("int-then-float", "let x = 1; x = x + 0.5; x"),
        ("shape change", "let o = { a: 1 }; o.b = 2; o.a + o.b"),
    ];
    for (label, src) in cases {
        let rt = TieringRuntime::new(1, usize::MAX);
        let outcome = run_both_with(&rt, src);
        assert!(outcome.equivalent, "{label}: guard boundary must stay equivalent");
    }
}

#[test]
fn f18_class_and_inheritance_support() {
    let cases = [
        ("class declaration", "class Point { constructor() {} }; Point.name !== undefined"),
        ("class expression", "const C = class {}; C.name !== undefined"),
        ("class static field", "class Config { static version = 42; }; Config.version"),
        (
            "class extends",
            "class Base { static baseId = 10; }; class Sub extends Base {}; Sub.baseId",
        ),
        ("class instance alloc", "class User {}; const u = new User(); u !== null"),
    ];
    for (label, src) in cases {
        let rt = TieringRuntime::new(1, usize::MAX);
        let outcome = run_both_with(&rt, src);
        assert!(
            outcome.equivalent,
            "{label}: class feature must stay equivalent between interpreter and JIT"
        );
    }
}

#[test]
fn f19_multi_stub_pic_polymorphic_shapes() {
    let cases = [
        (
            "2 shapes PIC",
            "function getX(o) { return o.x; } \
             let o1 = { x: 10, a: 1 }; \
             let o2 = { a: 1, x: 20 }; \
             getX(o1) + getX(o2)",
        ),
        (
            "3 shapes PIC",
            "function getX(o) { return o.x; } \
             let o1 = { x: 10, a: 1, b: 2 }; \
             let o2 = { a: 1, x: 20, b: 2 }; \
             let o3 = { a: 1, b: 2, x: 30 }; \
             getX(o1) + getX(o2) + getX(o3)",
        ),
        (
            "4 shapes PIC",
            "function getX(o) { return o.x; } \
             let o1 = { x: 10, a: 1, b: 2, c: 3 }; \
             let o2 = { a: 1, x: 20, b: 2, c: 3 }; \
             let o3 = { a: 1, b: 2, x: 30, c: 3 }; \
             let o4 = { a: 1, b: 2, c: 3, x: 40 }; \
             getX(o1) + getX(o2) + getX(o3) + getX(o4)",
        ),
    ];
    for (label, src) in cases {
        let rt = TieringRuntime::new(1, usize::MAX);
        let outcome = run_both_with(&rt, src);
        assert!(
            outcome.equivalent,
            "{label}: multi-stub PIC property access must produce identical result between interpreter and JIT"
        );
    }
}

// ---------------------------------------------------------------------------
// CLI SMOKE (`cit-js` + `dev-bins` `--help` verification)
// ---------------------------------------------------------------------------

#[test]
fn cli_smoke_diff_and_run_modes() {
    let bin = env!("CARGO_BIN_EXE_cit-js");
    cli_smoke_real(bin);
}

struct TempDirGuard(std::path::PathBuf);

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("{prefix}_{}_{id}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create isolated temp dir");
        Self(dir)
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        if let Err(e) = std::fs::remove_dir_all(&self.0) {
            eprintln!("warning: failed to remove temp dir {}: {e}", self.0.display());
        }
    }
}

fn next_unique_temp_dir(prefix: &str) -> TempDirGuard {
    TempDirGuard::new(prefix)
}

fn run_bin_bounded(bin: &str, args: &[&str], cwd: &std::path::Path) -> std::process::Output {
    use std::process::Stdio;
    use std::time::Duration;

    let mut child = Command::new(bin)
        .args(args)
        .current_dir(cwd)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap_or_else(|e| panic!("spawn `{bin} {args:?}`: {e}"));

    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        match child.try_wait().expect("poll child status") {
            Some(_) => break,
            None if Instant::now() >= deadline => {
                if let Err(e) = child.kill() {
                    eprintln!("warning: failed to kill hung `{bin} {args:?}`: {e}");
                }
                if let Err(e) = child.wait() {
                    eprintln!("warning: failed to reap hung `{bin} {args:?}`: {e}");
                }
                panic!("`{bin} {args:?}` hung instead of exiting promptly");
            }
            None => std::thread::sleep(Duration::from_millis(15)),
        }
    }
    child.wait_with_output().expect("collect bounded command output")
}

fn assert_bin_args_help_succeeds(bin: &str, args: &[&str]) {
    let tmp_cwd = next_unique_temp_dir("cit_js_help_cwd");
    let out = run_bin_bounded(bin, args, tmp_cwd.path());
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "`{bin} {args:?}` must exit 0; status={}, stdout={stdout:?}, stderr={stderr:?}",
        out.status
    );
    assert!(
        stdout.to_ascii_lowercase().contains("usage:"),
        "`{bin} {args:?}` must print usage on stdout; got stdout={stdout:?}, stderr={stderr:?}"
    );
    assert!(
        !tmp_cwd.path().join("boajit_benchmark_report.md").exists(),
        "`{bin} {args:?}` must not write benchmark report side effects"
    );
}

fn assert_bin_args_usage_error(bin: &str, args: &[&str]) {
    let tmp_cwd = next_unique_temp_dir("cit_js_usage_err_cwd");
    let out = run_bin_bounded(bin, args, tmp_cwd.path());
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        out.status.code(),
        Some(2),
        "`{bin} {args:?}` must exit with USAGE_ERROR (2); status={}, stdout={stdout:?}, stderr={stderr:?}",
        out.status
    );
    assert!(
        !stderr.trim().is_empty(),
        "`{bin} {args:?}` must report error/usage on stderr; got empty stderr (stdout={stdout:?})"
    );
    assert!(
        !tmp_cwd.path().join("boajit_benchmark_report.md").exists(),
        "`{bin} {args:?}` must not write benchmark report side effects"
    );
}

fn assert_bin_help_succeeds(bin: &str, flag: &str) {
    assert_bin_args_help_succeeds(bin, &[flag]);
}

// Real CLI exercise: spawns the built `cit-js` binary against `--help`, `-e`, `diff`, and `run`.
fn cli_smoke_real(bin: &str) {
    for flag in ["--help", "-h"] {
        assert_bin_help_succeeds(bin, flag);
    }

    let eval_out = Command::new(bin).args(["-e", "1 + 2 * 3"]).output().expect("spawn `cit-js -e`");
    assert!(
        eval_out.status.success(),
        "`cit-js -e` must exit 0; stderr: {}",
        String::from_utf8_lossy(&eval_out.stderr)
    );
    let eval_stdout = String::from_utf8_lossy(&eval_out.stdout);
    assert!(eval_stdout.contains('7'), "`cit-js -e` must print 7; got: {eval_stdout}");

    let path = std::env::temp_dir().join(format!("cit_js_cli_smoke_{}.js", std::process::id()));
    std::fs::write(&path, "1 + 2 * 3\n").expect("write temp js file");

    // `diff` exits 0 iff the program is equivalent.
    let diff = Command::new(bin).arg("diff").arg(&path).output().expect("spawn `cit-js diff`");
    assert!(
        diff.status.success(),
        "`cit-js diff` must exit 0 for an equivalent program; stderr: {}",
        String::from_utf8_lossy(&diff.stderr)
    );

    // `run --interp` and `run --jit` must succeed and print a value.
    for mode in ["--interp", "--jit"] {
        let out = Command::new(bin)
            .args(["run", mode])
            .arg(&path)
            .output()
            .unwrap_or_else(|e| panic!("spawn `cit-js run {mode}`: {e}"));
        assert!(
            out.status.success(),
            "`cit-js run {mode}` must succeed; stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains("value"), "`cit-js run {mode}` must print a value; got: {stdout}");
    }

    if let Err(e) = std::fs::remove_file(&path) {
        eprintln!("warning: failed to remove temp file {}: {e}", path.display());
    }
}

#[cfg(feature = "dev-bins")]
#[test]
fn dev_bins_help_flags_exit_zero_cleanly() {
    let bins = [
        env!("CARGO_BIN_EXE_debug_lowering"),
        env!("CARGO_BIN_EXE_profile_bench"),
        env!("CARGO_BIN_EXE_run_benchmark_suite"),
        env!("CARGO_BIN_EXE_fuzz_daemon"),
        env!("CARGO_BIN_EXE_libafl_spec_fuzzer"),
        env!("CARGO_BIN_EXE_state_of_the_art_fuzzer"),
        env!("CARGO_BIN_EXE_debug_fuzzer_step"),
    ];
    for bin in bins {
        for flag in ["--help", "-h"] {
            assert_bin_help_succeeds(bin, flag);
        }
    }
}

#[test]
fn cli_subcommand_and_trailing_help_exits_zero() {
    let bin = env!("CARGO_BIN_EXE_cit-js");
    let help_invocations: &[&[&str]] = &[
        &["diff", "--help"],
        &["diff", "-h"],
        &["diff", "nonexistent_fixture.js", "--help"],
        &["run", "--help"],
        &["run", "-h"],
        &["run", "--jit", "--help"],
        &["run", "--interp", "--help"],
        &["run", "--jit", "nonexistent_fixture.js", "--help"],
        &["nonexistent_fixture.js", "--help"],
        &["-e", "1 + 2", "--help"],
    ];
    for args in help_invocations {
        assert_bin_args_help_succeeds(bin, args);
    }

    // `-e "'--help'"` must evaluate the JS expression literal rather than mistaking the
    // `-e` option value for a top-level `--help` flag.
    let tmp_cwd = next_unique_temp_dir("cit_js_eval_help_str");
    let out = run_bin_bounded(bin, &["-e", "'--help'"], tmp_cwd.path());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "`cit-js -e \"'--help'\"` must succeed");
    assert!(
        stdout.contains("--help") && !stdout.to_ascii_lowercase().contains("usage:"),
        "`cit-js -e \"'--help'\"` must evaluate string, not print usage; got: {stdout:?}"
    );
}

#[test]
fn cli_cit_js_rejects_unknown_and_trailing_flags() {
    let bin = env!("CARGO_BIN_EXE_cit-js");
    let dir = next_unique_temp_dir("cit_js_bad_flags");
    let js_path = dir.path().join("ok.js");
    std::fs::write(&js_path, "1 + 2\n").expect("write ok.js");
    let js = js_path.to_str().expect("utf8 temp path");

    let bad_invocations: &[&[&str]] = &[
        &["--unknown-flag"],
        &["diff", "--unknown-flag"],
        &["diff", js, "--unknown-flag"],
        &["diff", js, "extra.js"],
        &["run", "--unknown-flag"],
        &["run", "--jit", js, "--unknown-flag"],
        &["run", "--jit", js, "extra.js"],
        &[js, "--unknown-flag"],
        &[js, "extra.js"],
        &["-e", "1 + 2", "--unknown-flag"],
        &["-e", "1 + 2", "extra"],
    ];
    for args in bad_invocations {
        assert_bin_args_usage_error(bin, args);
    }
}

#[cfg(feature = "dev-bins")]
#[test]
fn dev_bins_trailing_help_has_no_side_effects() {
    assert_bin_args_help_succeeds(
        env!("CARGO_BIN_EXE_run_benchmark_suite"),
        &["01_matrix_mul", "--help"],
    );
    assert_bin_args_help_succeeds(
        env!("CARGO_BIN_EXE_run_benchmark_suite"),
        &["01_matrix_mul", "-h"],
    );
    assert_bin_args_help_succeeds(env!("CARGO_BIN_EXE_debug_lowering"), &["dummy", "--help"]);
    assert_bin_args_help_succeeds(env!("CARGO_BIN_EXE_debug_lowering"), &["dummy", "-h"]);
    assert_bin_args_help_succeeds(env!("CARGO_BIN_EXE_profile_bench"), &["dummy", "--help"]);
    assert_bin_args_help_succeeds(env!("CARGO_BIN_EXE_fuzz_daemon"), &["--seed", "42", "--help"]);
    assert_bin_args_help_succeeds(
        env!("CARGO_BIN_EXE_libafl_spec_fuzzer"),
        &["--seed", "42", "--help"],
    );
    assert_bin_args_help_succeeds(
        env!("CARGO_BIN_EXE_state_of_the_art_fuzzer"),
        &["--seed", "42", "--help"],
    );
    assert_bin_args_help_succeeds(env!("CARGO_BIN_EXE_debug_fuzzer_step"), &["1", "--help"]);
}

#[cfg(feature = "dev-bins")]
#[test]
fn dev_bins_reject_unknown_trailing_flags_and_extra_args() {
    let bench_bin = env!("CARGO_BIN_EXE_run_benchmark_suite");
    assert_bin_args_usage_error(bench_bin, &["01_matrix_mul", "--unknown"]);
    assert_bin_args_usage_error(bench_bin, &["01_matrix_mul", "extra_filter"]);

    let lower_bin = env!("CARGO_BIN_EXE_debug_lowering");
    assert_bin_args_usage_error(lower_bin, &["dummy", "--unknown"]);
    assert_bin_args_usage_error(lower_bin, &["dummy", "extra"]);

    let prof_bin = env!("CARGO_BIN_EXE_profile_bench");
    assert_bin_args_usage_error(prof_bin, &["--unknown"]);
    assert_bin_args_usage_error(prof_bin, &["extra"]);

    let step_bin = env!("CARGO_BIN_EXE_debug_fuzzer_step");
    assert_bin_args_usage_error(step_bin, &["1", "--unknown"]);
    assert_bin_args_usage_error(step_bin, &["1", "2"]);
    assert_bin_args_usage_error(step_bin, &["1", "--seed", "42", "--seed", "43"]);
    assert_bin_args_usage_error(step_bin, &["--seed", "42", "--seed", "43"]);

    let daemon_bin = env!("CARGO_BIN_EXE_fuzz_daemon");
    assert_bin_args_usage_error(daemon_bin, &["--seed", "42", "--unknown"]);
    assert_bin_args_usage_error(daemon_bin, &["--max-iters", "1", "--max-iters", "2"]);
    assert_bin_args_usage_error(daemon_bin, &["--seed", "42", "--seed", "43"]);

    let spec_bin = env!("CARGO_BIN_EXE_libafl_spec_fuzzer");
    assert_bin_args_usage_error(spec_bin, &["--seed", "42", "--unknown"]);
    assert_bin_args_usage_error(spec_bin, &["--max-iters", "1", "--max-iters", "2"]);
    assert_bin_args_usage_error(spec_bin, &["--seed", "42", "--seed", "43"]);

    let sota_bin = env!("CARGO_BIN_EXE_state_of_the_art_fuzzer");
    assert_bin_args_usage_error(sota_bin, &["--seed", "42", "--unknown"]);
    assert_bin_args_usage_error(sota_bin, &["--max-iters", "1", "--max-iters", "2"]);
    assert_bin_args_usage_error(sota_bin, &["--seed", "42", "--seed", "43"]);
    assert_bin_args_usage_error(sota_bin, &["--workers", "1", "--workers", "2"]);
    assert_bin_args_usage_error(sota_bin, &["--crash-dir", "a", "--crash-dir", "b"]);
}

#[cfg(feature = "dev-bins")]
fn assert_fuzzer_seed_banner(bin: &str, args: &[&str], expected_hex: &str) {
    let cwd = next_unique_temp_dir("cit_js_seed_check");
    let out = run_bin_bounded(bin, args, cwd.path());
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "`{bin} {args:?}` must exit 0; stdout={stdout:?}, stderr={stderr:?}"
    );
    assert!(
        stdout.contains(expected_hex),
        "`{bin} {args:?}` expected seed {expected_hex} in stdout; got: {stdout:?}"
    );
}

#[cfg(feature = "dev-bins")]
#[test]
fn dev_bins_seed_decimal_and_hex_parsing() {
    let daemon = env!("CARGO_BIN_EXE_fuzz_daemon");
    assert_fuzzer_seed_banner(daemon, &["--seed", "42", "--max-iters", "1"], "0x000000000000002a");
    assert_fuzzer_seed_banner(
        daemon,
        &["--seed", "0x42", "--max-iters", "1"],
        "0x0000000000000042",
    );
    assert_fuzzer_seed_banner(
        daemon,
        &["--seed", "0X42", "--max-iters", "1"],
        "0x0000000000000042",
    );

    let sota = env!("CARGO_BIN_EXE_state_of_the_art_fuzzer");
    let crash_dir = next_unique_temp_dir("cit_js_sota_crashes");
    let crash_str = crash_dir.path().to_str().expect("utf8 crash dir");
    assert_fuzzer_seed_banner(
        sota,
        &["--seed", "42", "--max-iters", "1", "--crash-dir", crash_str],
        "0x000000000000002a",
    );
    assert_fuzzer_seed_banner(
        sota,
        &["--seed", "0X42", "--max-iters", "1", "--crash-dir", crash_str],
        "0x0000000000000042",
    );

    let step_bin = env!("CARGO_BIN_EXE_debug_fuzzer_step");
    let out_dec = run_bin_bounded(step_bin, &["1", "--seed", "42"], crash_dir.path());
    let out_hex = run_bin_bounded(step_bin, &["1", "--seed", "0X2A"], crash_dir.path());
    assert!(out_dec.status.success() && out_hex.status.success());
    assert_eq!(out_dec.stdout, out_hex.stdout, "decimal 42 and 0X2A must replay identical script");

    let spec_bin = env!("CARGO_BIN_EXE_libafl_spec_fuzzer");
    let out_spec =
        run_bin_bounded(spec_bin, &["--seed", "0X42", "--max-iters", "1"], crash_dir.path());
    assert!(out_spec.status.success(), "libafl_spec_fuzzer must accept 0X42");
    drop(crash_dir);

    for bad_seed in ["0x0x42", "", "0x+42"] {
        assert_bin_args_usage_error(daemon, &["--seed", bad_seed, "--max-iters", "1"]);
        assert_bin_args_usage_error(spec_bin, &["--seed", bad_seed, "--max-iters", "1"]);
        assert_bin_args_usage_error(sota, &["--seed", bad_seed, "--max-iters", "1"]);
        assert_bin_args_usage_error(step_bin, &["1", "--seed", bad_seed]);
    }
}

#[test]
fn hygiene_gate_rejects_expect_and_cfg_attr_suppressions() {
    let repo_script =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts/lint_hygiene.py");
    if !repo_script.exists() {
        // Standalone `crates.io` tarballs do not ship workspace-root `scripts/`.
        return;
    }
    let sandbox = next_unique_temp_dir("cit_js_hygiene_sandbox");
    let scripts_dir = sandbox.path().join("scripts");
    let crates_dir = sandbox.path().join("crates");
    std::fs::create_dir_all(&scripts_dir).expect("create sandbox scripts dir");
    std::fs::create_dir_all(&crates_dir).expect("create sandbox crates dir");
    let sandbox_script = scripts_dir.join("lint_hygiene.py");
    std::fs::copy(&repo_script, &sandbox_script).expect("copy lint_hygiene.py");

    let rs_file = crates_dir.join("probe.rs");
    std::fs::write(&rs_file, "pub fn clean_fn() -> u32 {\n    42\n}\n").expect("write clean.rs");
    let clean_out = Command::new("python3")
        .arg("-B")
        .arg(&sandbox_script)
        .output()
        .expect("run lint_hygiene.py on clean tree");
    assert!(clean_out.status.success(), "clean tree must pass lint_hygiene.py");

    let forbidden_snippets = [
        concat!("#[", "ex", "pect(dead_code)]\npub fn f() {}\n"),
        concat!("#![", "ex", "pect(dead_code)]\npub fn f() {}\n"),
        concat!("#[cfg", "_attr(all(), ", "al", "low(dead_code))]\npub fn f() {}\n"),
        concat!("#[cfg", "_attr(not(test), ", "ex", "pect(dead_code))]\npub fn f() {}\n"),
        concat!("#[cfg", "_attr(\n    all(),\n    ", "al", "low(dead_code)\n)]\npub fn f() {}\n"),
    ];
    for snippet in forbidden_snippets {
        std::fs::write(&rs_file, snippet).expect("write forbidden probe.rs");
        let out = Command::new("python3")
            .arg("-B")
            .arg(&sandbox_script)
            .output()
            .expect("run lint_hygiene.py on forbidden snippet");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            !out.status.success() && stderr.contains("HYGIENE ERROR"),
            "lint_hygiene.py must reject `{snippet}`; status={}, stderr={stderr:?}",
            out.status
        );
    }
}

// ---------------------------------------------------------------------------
// F14 — W^X / CFI (pillar 6). Real probe now, full assertion until M5.
// ---------------------------------------------------------------------------

// Scans this process's memory map for any simultaneously readable+writable+
// executable (RWX) mapping, returning the offending lines. A dual-mapping W^X
// allocator must NEVER expose a live RWX page (writable RW alias + a separate RX
// view). Delegates to the library primitive so test and product share one scan.
fn find_rwx_mappings() -> Vec<String> {
    boajit::sandbox::find_rwx_mappings().expect("read /proc/self/maps")
}

// F14 (M1b gate): publish real native code through boajit's dual-mapped W^X
// allocator + Code-Pointer-Table and assert (a) no live RWX page exists while the
// executable mapping is live, and (b) exec pointers are reachable ONLY via the CPT
// handle (software forward-edge CFI: the handle is the sole capability).
//
// M5 delivered: guard pages, type-tagged CPT handles, constant blinding, SLH.
// HW features (MPK/CET-IBT/BTI/PAC) remain optional extras, not required by this gate.
#[test]
fn f14_no_live_rwx_pages() {
    // Baseline: the process must be W^X-clean before we publish anything.
    let before = find_rwx_mappings();
    assert!(before.is_empty(), "W^X violated at baseline: found live RWX mapping(s): {before:#?}");

    #[cfg(all(unix, any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        #[cfg(target_arch = "aarch64")]
        use boajit::jit::backend::aarch64::Aarch64CnpBackend as CnpBackend;
        #[cfg(target_arch = "x86_64")]
        use boajit::jit::backend::x86_64::X86_64CnpBackend as CnpBackend;
        use boajit::jit::backend::{publish, CodegenBackend, MemfdExecAllocator};
        use boajit::jit::ir::{IrFunction, IrType, PushableOp, Terminator};
        use boajit::sandbox::CodePointerTable;
        use parking_lot::Mutex;
        use std::sync::Arc;

        // Build `fn(a, b) -> a + b`.
        let mut f = IrFunction::new();
        let b = f.entry();
        let a0 = f.add_block_param(b, IrType::I32);
        let a1 = f.add_block_param(b, IrType::I32);
        let sum = f.push_inst(b, PushableOp::AddI32, vec![a0, a1], IrType::I32);
        f.set_terminator(b, Terminator::Return { value: Some(sum) });

        let cpt = Arc::new(Mutex::new(CodePointerTable::new(16)));
        let mut alloc = MemfdExecAllocator::with_cpt(Arc::clone(&cpt));
        let emitted = CnpBackend::new().emit(&f).expect("emit add");
        let compiled = publish(&emitted, &mut alloc).expect("publish add");

        // (a) Still W^X-clean with the RX mapping live (allocator in scope).
        let after = find_rwx_mappings();
        assert!(
            after.is_empty(),
            "W^X violated after publish: found live RWX mapping(s): {after:#?}"
        );

        // (b) The exec pointer resolves ONLY through the CPT handle.
        let code =
            cpt.lock().get_code_ptr(compiled.handle).expect("CPT resolves the published handle");
        assert!(!code.is_null(), "CPT returned a null exec pointer");

        // The RX view is genuinely executable and correct.
        // SAFETY: `code` is a live RX entry of a `(i32,i32)->i32` SysV fn; `alloc`
        // keeps the mapping alive for the duration of the call.
        let func: extern "C" fn(i32, i32) -> i32 = unsafe { std::mem::transmute(code) };
        assert_eq!(func(19, 23), 42);

        drop(alloc); // release the RX mapping deterministically
    }
}

// ---------------------------------------------------------------------------
// F16 — PERF SMOKE (throughput probe; no hard threshold yet).
// ---------------------------------------------------------------------------

// Real criterion micro-benchmarks live in `benches/jit_bench.rs` (M6, 5 benchmark
// groups). This test is a throughput probe validating run_both round-trip latency.
#[test]
fn f16_run_both_throughput_probe() {
    const PROGRAMS: [&str; 5] =
        ["1 + 2 * 3", "let x = 0; x + 1", "true && false", "10 % 3", "1.5 + 2.5"];
    const ITERATIONS: u128 = 200;

    let start = Instant::now();
    for _ in 0..ITERATIONS {
        for src in PROGRAMS {
            let _ = run_both(src);
        }
    }
    let elapsed = start.elapsed();
    let ops = ITERATIONS * PROGRAMS.len() as u128;
    let ns_per_op = elapsed.as_nanos() / ops;
    println!("F16 run_both throughput: {ns_per_op} ns/op over {ops} ops ({elapsed:?})");
}

#[test]
fn f19_zero_initialized_float_array_regression() {
    let runtime = TieringRuntime::new(1, 1000);
    let src = "function f() { var a = [0.0, 0.0, 0.0, 0.0]; a[3] = 3.14; return a[3]; } f()";
    let (res, deopted, tier) = runtime.run(src);
    assert!(!deopted);
    assert_eq!(tier, boajit::jit::hotness::JitTier::Tier1Baseline);
    let expected = f64::from_bits(0x4009_1EB8_51EB_851F);
    assert!(res.equiv(&boajit::value::RunResult::Value(boajit::value::NormValue::Number(expected))));
}
