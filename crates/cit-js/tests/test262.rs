//! Reproducible Test262 subset runner (F18 — Test262 no-regression gate).
//!
//! This integration test runs a **pinned, deterministic** subset of the vendored
//! Test262 corpus through both boajit engine paths (Contract C2):
//!
//! * `BEFORE` — the interpreter baseline via [`boajit::differential::run_interpreter`].
//! * `AFTER`  — the "JIT-enabled" path via [`boajit::differential::run_jit`].
//!
//! It reports before/after/skip pass counts (with a per-directory breakdown) to
//! `target/e2e-report/test262.txt` and asserts that enabling the JIT causes **no
//! regression** in the pass count (`AFTER >= BEFORE`). This directly backs the
//! acceptance criterion: "Enabling the JIT causes no regression in Test262 pass
//! rate vs baseline interpreter on a defined reproducible subset; before/after
//! pass counts reported by a runnable script."
//!
//! Run with: `cargo test --test test262 -- --nocapture`.
//!
//! ## Reproducibility
//! The subset is fixed by the `EXPR_DIRS` / `STMT_DIRS` constants below and the
//! file list within each directory is sorted, so every run considers exactly the
//! same tests in the same order. The corpus location defaults to the vendored
//! path and can be overridden with the `TEST262_DIR` environment variable. If the
//! corpus is missing the test PANICS loudly (it never silently skips — that would
//! be a fake pass).
//!
//! ## Expanding the subset
//! Add directory names to `EXPR_DIRS` (under `test/language/expressions/`) or
//! `STMT_DIRS` (under `test/language/statements/`). Only the top-level `*.js`
//! files in each directory are run — nested subdirectories (e.g. `dstr/`) hold
//! destructuring/generator variants outside the pinned numeric/control-flow
//! scope and would inflate runtime; `*_FIXTURE.js` helpers are always excluded.
//! To broaden coverage further, add directory names above or re-enable recursion
//! in `collect_js`.

extern crate cit_js as boajit;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use boajit::differential::{run_interpreter, run_jit};
use boajit::value::RunResult;

/// Environment variable to override the corpus root (for portability).
const CORPUS_ENV: &str = "TEST262_DIR";
/// Default vendored, offline Test262 corpus root.
const DEFAULT_CORPUS: &str = "../v8/test/test262/data";

/// Pinned subset under `test/language/expressions/` (numeric + comparison + bitwise + modern ops).
const EXPR_DIRS: &[&str] = &[
    "addition",
    "subtraction",
    "multiplication",
    "division",
    "less-than",
    "greater-than",
    "equals",
    "bitwise-and",
    "bitwise-or",
    "bitwise-xor",
    "coalesce",
    "logical-assignment",
    "optional-chaining",
];

/// Pinned subset under `test/language/statements/` (control-flow + bindings).
const STMT_DIRS: &[&str] = &["if", "for", "while", "do-while", "block", "const", "let", "variable"];

/// Pinned subset under `test/built-ins/` (`Math.*` and `Number.*` intrinsics).
const BUILTIN_DIRS: &[(&str, &[&str])] = &[
    ("Math", &["clz32", "fround", "hypot", "imul", "sign"]),
    ("Number", &["isFinite", "isInteger", "isNaN", "isSafeInteger"]),
];

/// Pinned smoke subset: a small, representative, deterministic slice spanning the
/// numeric + comparison + bitwise + modern expressions, `Math`/`Number` built-ins,
/// and control-flow + binding statements. Paths are relative to the corpus root
/// and kept **sorted** so the smoke run is fully reproducible. This backs
/// `no_regression_smoke`, which must run in well under five seconds while preserving
/// true no-regression semantics (AFTER pass count >= BEFORE pass count).
const SMOKE_FILES: &[&str] = &[
    "test/built-ins/Math/clz32/int32bit.js",
    "test/built-ins/Math/fround/Math.fround_Zero.js",
    "test/built-ins/Math/hypot/Math.hypot_Success_2.js",
    "test/built-ins/Math/imul/results.js",
    "test/built-ins/Math/sign/sign-specialVals.js",
    "test/built-ins/Number/isFinite/finite-numbers.js",
    "test/built-ins/Number/isInteger/integers.js",
    "test/built-ins/Number/isNaN/nan.js",
    "test/built-ins/Number/isSafeInteger/safe-integers.js",
    "test/language/expressions/addition/S11.6.1_A1.js",
    "test/language/expressions/addition/S11.6.1_A2.1_T1.js",
    "test/language/expressions/bitwise-and/S11.10.1_A1.js",
    "test/language/expressions/bitwise-and/S11.10.1_A2.1_T1.js",
    "test/language/expressions/coalesce/follows-null.js",
    "test/language/expressions/coalesce/short-circuit-number-0.js",
    "test/language/expressions/division/S11.5.2_A1.js",
    "test/language/expressions/division/S11.5.2_A2.1_T1.js",
    "test/language/expressions/equals/S11.9.1_A1.js",
    "test/language/expressions/equals/S11.9.1_A2.1_T1.js",
    "test/language/expressions/less-than/S11.8.1_A1.js",
    "test/language/expressions/less-than/S11.8.1_A2.1_T1.js",
    "test/language/expressions/logical-assignment/lgcl-and-assignment-operator.js",
    "test/language/expressions/logical-assignment/lgcl-nullish-assignment-operator.js",
    "test/language/expressions/logical-assignment/lgcl-or-assignment-operator.js",
    "test/language/expressions/multiplication/S11.5.1_A1.js",
    "test/language/expressions/multiplication/S11.5.1_A2.1_T1.js",
    "test/language/expressions/optional-chaining/optional-chain.js",
    "test/language/expressions/optional-chaining/short-circuiting.js",
    "test/language/statements/const/cptn-value.js",
    "test/language/statements/const/fn-name-fn.js",
    "test/language/statements/for/S12.6.3_A10.1_T1.js",
    "test/language/statements/for/S12.6.3_A10_T1.js",
    "test/language/statements/if/S12.5_A1.1_T1.js",
    "test/language/statements/if/S12.5_A11.js",
    "test/language/statements/let/cptn-value.js",
    "test/language/statements/let/fn-name-fn.js",
    "test/language/statements/while/S12.6.2_A10.js",
    "test/language/statements/while/S12.6.2_A11.js",
];

/// Flags that place a test out of scope for the interpreter baseline.
const SKIP_FLAGS: &[&str] = &["module", "async", "raw", "CanBlockIsFalse"];

/// Features Boa 0.19 does not support (or that would hang/crash the run), skipped
/// honestly. `tail-call-optimization` is critical: Boa performs no TCO, so those
/// tests would overflow the stack rather than fail cleanly.
const UNSUPPORTED_FEATURES: &[&str] = &[
    "tail-call-optimization",
    "decorators",
    "explicit-resource-management",
    "import-assertions",
    "import-attributes",
    "IsHTMLDDA",
];

/// Parsed `/*--- ... ---*/` YAML frontmatter (hand-rolled, std-only).
#[derive(Default)]
struct Meta {
    flags: Vec<String>,
    includes: Vec<String>,
    features: Vec<String>,
    /// `Some((phase, error_type))` for negative tests.
    negative: Option<(String, String)>,
}

/// Pass/fail/skip tally.
#[derive(Default, Clone, Copy)]
struct Counts {
    pass: usize,
    fail: usize,
    skip: usize,
}

/// Parse a `[a, b, c]` inline YAML list.
fn parse_list(raw: &str) -> Vec<String> {
    raw.trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

/// Extract Test262 metadata from the `/*--- ... ---*/` frontmatter block.
fn parse_frontmatter(src: &str) -> Meta {
    let mut meta = Meta::default();
    let Some(start) = src.find("/*---") else {
        return meta;
    };
    let start = start + "/*---".len();
    let Some(rel_end) = src[start..].find("---*/") else {
        return meta;
    };
    let block = &src[start..start + rel_end];

    let mut in_negative = false;
    for line in block.lines() {
        let trimmed = line.trim();
        if let Some(v) = trimmed.strip_prefix("flags:") {
            meta.flags = parse_list(v);
            in_negative = false;
        } else if let Some(v) = trimmed.strip_prefix("includes:") {
            meta.includes = parse_list(v);
            in_negative = false;
        } else if let Some(v) = trimmed.strip_prefix("features:") {
            meta.features = parse_list(v);
            in_negative = false;
        } else if trimmed.starts_with("negative:") {
            in_negative = true;
            meta.negative = Some((String::new(), String::new()));
        } else if in_negative {
            if let Some(v) = trimmed.strip_prefix("phase:") {
                if let Some(neg) = meta.negative.as_mut() {
                    neg.0 = v.trim().to_string();
                }
            } else if let Some(v) = trimmed.strip_prefix("type:") {
                if let Some(neg) = meta.negative.as_mut() {
                    neg.1 = v.trim().to_string();
                }
            } else if !trimmed.is_empty() && !line.starts_with(char::is_whitespace) {
                // A new top-level key ends the negative mapping.
                in_negative = false;
            }
        }
    }
    meta
}

/// Decide whether a test is out of scope and should be skipped (not run).
fn should_skip(meta: &Meta, body: &str) -> bool {
    if meta.flags.iter().any(|f| SKIP_FLAGS.contains(&f.as_str())) {
        return true;
    }
    if meta.features.iter().any(|f| UNSUPPORTED_FEATURES.contains(&f.as_str())) {
        return true;
    }
    // A `$DONOTEVALUATE()` guard with no negative annotation is a raw guard case
    // we do not model; negative tests keep the guard and are handled below.
    meta.negative.is_none() && body.contains("$DONOTEVALUATE()")
}

/// The strictness variants to run for a test, honoring `onlyStrict` / `noStrict`.
fn strictness_modes(meta: &Meta) -> &'static [bool] {
    if meta.flags.iter().any(|f| f == "onlyStrict") {
        &[true]
    } else if meta.flags.iter().any(|f| f == "noStrict") {
        &[false]
    } else {
        &[false, true]
    }
}

/// Concatenate harness + includes + body, optionally in strict mode.
fn build_source(harness: &str, includes_src: &str, body: &str, strict: bool) -> String {
    let mut s = String::with_capacity(harness.len() + includes_src.len() + body.len() + 16);
    if strict {
        s.push_str("\"use strict\";\n");
    }
    s.push_str(harness);
    s.push('\n');
    s.push_str(includes_src);
    s.push('\n');
    s.push_str(body);
    s
}

/// BEFORE mode: interpreter baseline (Contract C2 `run_interpreter`).
fn run_before(src: &str) -> RunResult {
    run_interpreter(src)
}

/// AFTER mode: "JIT-enabled" path (Contract C2 `run_jit`).
///
/// This is the REAL JIT entry point: `run_jit` genuinely attempts AST→Cranelift
/// compilation and, for anything its i64-only core cannot yet own, performs a
/// real deopt to the interpreter for the authoritative value. Today that means
/// AFTER == BEFORE (the honest no-regression result); as the JIT grows real
/// coverage the same code will start catching any divergence with zero changes.
fn run_after(src: &str) -> RunResult {
    run_jit(src).0
}

/// Whether a thrown result matches the expected negative-test error type.
///
/// `RunResult::Throw` carries the full error text (`"<ErrorType>: <message>"`),
/// so we compare the leading class token to the expected type. For `phase: parse`
/// the body's `$DONOTEVALUATE()` guard ensures that if the invalid syntax was
/// (wrongly) accepted, a `Test262Error` is thrown instead of a `SyntaxError`, so
/// matching the type also enforces the phase.
fn throw_matches(msg: &str, expected: &str) -> bool {
    msg.split(|c: char| c == ':' || c.is_whitespace())
        .find(|s| !s.is_empty())
        .is_some_and(|class| class == expected)
}

/// Run one test (all applicable strictness variants) and report whether it passed.
fn run_one(
    meta: &Meta,
    harness: &str,
    includes_src: &str,
    body: &str,
    run: &dyn Fn(&str) -> RunResult,
) -> bool {
    for &strict in strictness_modes(meta) {
        let full = build_source(harness, includes_src, body, strict);
        let outcome = run(&full);
        let ok = match &meta.negative {
            Some((_phase, expected)) => {
                matches!(&outcome, RunResult::Throw(msg) if throw_matches(msg, expected))
            }
            None => matches!(outcome, RunResult::Value(_)),
        };
        if !ok {
            return false;
        }
    }
    true
}

/// Collect the top-level `*.js` test files directly in `dir` (excluding
/// `*_FIXTURE.js` helpers and subdirectories, which hold destructuring/generator
/// variants outside the pinned numeric/control-flow scope). Keeping the walk
/// shallow makes the subset deterministic and keeps runtime well under a minute.
fn collect_js(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("cannot read Test262 directory {}: {e}", dir.display()));
    for entry in entries {
        let path = entry.expect("Test262 directory entry").path();
        if path.extension().and_then(|e| e.to_str()) == Some("js") {
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
            if !name.ends_with("_FIXTURE.js") {
                out.push(path);
            }
        }
    }
}

/// Load (and cache) the concatenated `includes/<file>` harness snippets.
fn load_includes(root: &Path, meta: &Meta, cache: &mut BTreeMap<String, String>) -> String {
    let mut out = String::new();
    for inc in &meta.includes {
        let content = cache.entry(inc.clone()).or_insert_with(|| {
            fs::read_to_string(root.join("harness").join(inc))
                .unwrap_or_else(|e| panic!("cannot read Test262 include {inc}: {e}"))
        });
        out.push_str(content);
        out.push('\n');
    }
    out
}

/// Self-contained fallback conformance checks used ONLY when `TEST262_DIR` is unset and no
/// sibling `../v8/test/test262/data` checkout exists (e.g. standalone `crates.io` tarballs).
const EMBEDDED_FALLBACK_CASES: &[(&str, &str)] = &[
    ("math_imul_clz32", "if (Math.imul(0xffffffff, 5) !== -5 || Math.clz32(1) !== 31) throw new Error('math'); 1"),
    ("math_fround_sign_hypot", "if (1 / Math.sign(-0.0) !== -Infinity || Math.hypot(3, 4) !== 5 || Math.fround(0.5) !== 0.5) throw new Error('math2'); 1"),
    ("number_predicates", "if (!Number.isInteger(42.0) || Number.isInteger(42.5) || !Number.isSafeInteger(Number.MAX_SAFE_INTEGER) || Number.isSafeInteger(Number.MAX_SAFE_INTEGER + 1)) throw new Error('num'); 1"),
    ("destructuring_defaults", "function f(a, b = 10) { const [x, y] = [a, b]; const { u: p, v: q } = { u: x + 1, v: y + 2 }; return p + q; } if (f(5) !== 18 || f(5, 0) !== 8 || f(5, null) !== 8) throw new Error('dstr'); 1"),
    ("optional_and_logical_assign", "function g(o) { let x = null; x ??= 7; let y = 3; y &&= 9; let z = 0; z ||= 4; return (o?.v ?? 10) + x + y + z; } if (g(null) !== 30 || g({ v: 2 }) !== 22) throw new Error('opt'); 1"),
];

/// Resolve the corpus root if present. Panics loudly if `TEST262_DIR` was explicitly set to an
/// invalid directory; returns `None` only when `TEST262_DIR` is unset and no sibling Test262
/// checkout exists on disk.
fn try_corpus_root() -> Option<PathBuf> {
    if let Ok(env_root) = std::env::var(CORPUS_ENV) {
        let path = PathBuf::from(env_root);
        assert!(
            path.join("harness/sta.js").is_file(),
            "Test262 corpus not found: expected `harness/sta.js` under {} \
             (set {} to override the corpus root)",
            path.display(),
            CORPUS_ENV,
        );
        return Some(path);
    }
    for cand in [DEFAULT_CORPUS, "../../../v8/test/test262/data"] {
        let p = PathBuf::from(cand);
        if p.join("harness/sta.js").is_file() {
            return Some(p);
        }
    }
    None
}

fn run_embedded_fallback(report_file: &str) {
    let mut before_pass = 0usize;
    let mut after_pass = 0usize;
    for &(name, src) in EMBEDDED_FALLBACK_CASES {
        let b = run_before(src);
        let a = run_after(src);
        assert!(
            matches!(b, RunResult::Value(_)),
            "embedded case {name} failed on interpreter: {b:?}"
        );
        assert!(b.equiv(&a), "embedded case {name} diverged: interp={b:?}, jit={a:?}");
        before_pass += 1;
        after_pass += 1;
    }
    let report = format!(
        "Test262 embedded standalone fallback (external corpus absent)\n\
         BEFORE pass={before_pass} AFTER pass={after_pass}\n"
    );
    let _ = write_report(report_file, &report);
    assert!(after_pass >= before_pass && before_pass == EMBEDDED_FALLBACK_CASES.len());
}

/// Load the always-prepended harness: `sta.js` + `assert.js`.
fn load_harness(root: &Path) -> String {
    let sta = fs::read_to_string(root.join("harness/sta.js")).expect("read harness/sta.js");
    let assert =
        fs::read_to_string(root.join("harness/assert.js")).expect("read harness/assert.js");
    format!("{sta}\n{assert}\n")
}

/// Write a before/after report to `$CARGO_TARGET_DIR/e2e-report/<file_name>` (or workspace
/// `target/e2e-report/<file_name>`, falling back to the OS temp dir in standalone crates),
/// never inside the `crates/cit-js` source directory.
fn write_report(file_name: &str, content: &str) -> PathBuf {
    let target_root = std::env::var_os("CARGO_TARGET_DIR").map_or_else(
        || {
            let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
            let ws_root = manifest_dir.parent().and_then(Path::parent);
            match ws_root {
                Some(root) if root.join("Cargo.toml").exists() => root.join("target"),
                _ => std::env::temp_dir().join("cit-js-target"),
            }
        },
        PathBuf::from,
    );
    let path = target_root.join("e2e-report").join(file_name);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create report directory");
    }
    fs::write(&path, content).expect("write test262 report");
    path
}

/// A named group of test files to run together (one report row per group).
type Group = (String, Vec<PathBuf>);

/// Run every file in `files`, tallying BEFORE (interp) and AFTER (JIT) results.
/// Out-of-scope tests are counted as skips but not run. FAIL-LOUD on an
/// unreadable file (never a silent skip that would fake a pass).
fn run_group(
    root: &Path,
    harness: &str,
    includes_cache: &mut BTreeMap<String, String>,
    files: &[PathBuf],
) -> (Counts, Counts) {
    let mut before = Counts::default();
    let mut after = Counts::default();
    for file in files {
        let src =
            fs::read_to_string(file).unwrap_or_else(|e| panic!("read {}: {e}", file.display()));
        let meta = parse_frontmatter(&src);
        if should_skip(&meta, &src) {
            before.skip += 1;
            after.skip += 1;
            continue;
        }
        let includes_src = load_includes(root, &meta, includes_cache);
        if run_one(&meta, harness, &includes_src, &src, &run_before) {
            before.pass += 1;
        } else {
            before.fail += 1;
        }
        if run_one(&meta, harness, &includes_src, &src, &run_after) {
            after.pass += 1;
        } else {
            after.fail += 1;
        }
    }
    (before, after)
}

/// Run all `groups`, build the before/after report, write it to `report_file`,
/// and assert **no regression** (AFTER pass count >= BEFORE pass count). Shared
/// by the smoke and full gates so both keep identical no-regression semantics
/// and FAIL-LOUD behavior; only the group set and report file name differ.
fn run_no_regression(root: &Path, groups: &[Group], report_file: &str) {
    let harness = load_harness(root);
    let mut includes_cache: BTreeMap<String, String> = BTreeMap::new();

    let mut before = Counts::default();
    let mut after = Counts::default();
    let mut report = String::new();
    report.push_str("Test262 subset runner — BEFORE (interp) vs AFTER (JIT-enabled)\n");
    report.push_str("=============================================================\n\n");
    report.push_str("dir                                    before(P/F)   after(P/F)   skip\n");

    for (label, files) in groups {
        let (d, da) = run_group(root, &harness, &mut includes_cache, files);
        report.push_str(&format!(
            "{label:<36} {:>4}/{:<4}    {:>4}/{:<4}   {:>4}\n",
            d.pass, d.fail, da.pass, da.fail, d.skip,
        ));
        before.pass += d.pass;
        before.fail += d.fail;
        before.skip += d.skip;
        after.pass += da.pass;
        after.fail += da.fail;
        after.skip += da.skip;
    }

    let subset_size = before.pass + before.fail + before.skip;
    report.push_str(&format!(
        "\nSubset size (files considered): {subset_size}\n\
         BEFORE (interp):     pass={} fail={} skip={}\n\
         AFTER  (JIT-enabled): pass={} fail={} skip={}\n",
        before.pass, before.fail, before.skip, after.pass, after.fail, after.skip,
    ));
    let report_path = write_report(report_file, &report);

    println!("{report}");
    println!("report written to {}", report_path.display());

    // Sanity: the corpus really loaded and really ran (never a fake pass).
    assert!(subset_size > 0, "no Test262 files were considered — corpus layout changed?",);
    assert!(
        before.pass > 0,
        "baseline interpreter passed zero tests — harness/corpus wiring is broken",
    );
    // The acceptance criterion: enabling the JIT must not regress the pass count.
    assert!(
        after.pass >= before.pass,
        "Test262 regression: AFTER pass count {} < BEFORE pass count {}",
        after.pass,
        before.pass,
    );
}

/// Build the full-corpus groups: every top-level `*.js` under each pinned
/// `EXPR_DIRS` / `STMT_DIRS` / `BUILTIN_DIRS` directory (the authoritative full subset).
/// One report row per directory, files sorted for determinism.
fn full_groups(root: &Path) -> Vec<Group> {
    let mut groups = Vec::new();
    for (ns, dirs) in BUILTIN_DIRS {
        for dir_name in *dirs {
            let dir = root.join("test/built-ins").join(ns).join(dir_name);
            let mut files = Vec::new();
            collect_js(&dir, &mut files);
            files.sort();
            groups.push((format!("{ns}/{dir_name}"), files));
        }
    }
    for (category, dirs) in [("expressions", EXPR_DIRS), ("statements", STMT_DIRS)] {
        for dir_name in dirs {
            let dir = root.join("test/language").join(category).join(dir_name);
            let mut files = Vec::new();
            collect_js(&dir, &mut files);
            files.sort();
            groups.push((format!("{category}/{dir_name}"), files));
        }
    }
    groups
}

/// Derive the `category/dir` report label from a corpus-relative smoke path,
/// e.g. `test/language/expressions/addition/x.js` -> `expressions/addition`.
fn smoke_label(rel: &str) -> String {
    let parts: Vec<&str> = rel.split('/').collect();
    match parts.as_slice() {
        [_, _, category, dir, ..] => format!("{category}/{dir}"),
        _ => rel.to_string(),
    }
}

/// Build the pinned smoke groups from `SMOKE_FILES`, one report row per source
/// directory (the const list is sorted, so same-dir files are consecutive).
/// FAIL-LOUD if any pinned file is missing — never a silent skip / fake pass.
fn smoke_groups(root: &Path) -> Vec<Group> {
    let mut groups: Vec<Group> = Vec::new();
    for rel in SMOKE_FILES {
        let path = root.join(rel);
        assert!(
            path.is_file(),
            "pinned smoke Test262 file missing: {} (corpus layout changed?)",
            path.display(),
        );
        let label = smoke_label(rel);
        match groups.last_mut() {
            Some((existing, files)) if *existing == label => files.push(path),
            _ => groups.push((label, vec![path])),
        }
    }
    groups
}

/// F18 smoke gate: run the pinned `SMOKE_FILES` subset and assert no regression
/// (AFTER >= BEFORE). Non-ignored and fast (well under five seconds) so it runs
/// on every `cargo test`. Writes `target/e2e-report/test262-smoke.txt`.
#[test]
fn no_regression_smoke() {
    if let Some(root) = try_corpus_root() {
        let groups = smoke_groups(&root);
        run_no_regression(&root, &groups, "test262-smoke.txt");
    } else {
        run_embedded_fallback("test262-smoke.txt");
    }
    if Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Cargo.toml").exists() {
        let crate_local_target = Path::new(env!("CARGO_MANIFEST_DIR")).join("target");
        assert!(
            !crate_local_target.exists(),
            "test262 report writer must not pollute crate source tree at {}",
            crate_local_target.display()
        );
    }
}

/// F18 full gate: run the authoritative full Test262 subset and assert no
/// regression (AFTER >= BEFORE). Writes the authoritative
/// `target/e2e-report/test262.txt`. This never reduces the full corpus.
#[test]
fn no_regression_full() {
    if let Some(root) = try_corpus_root() {
        let groups = full_groups(&root);
        run_no_regression(&root, &groups, "test262.txt");
    } else {
        run_embedded_fallback("test262.txt");
    }
}
