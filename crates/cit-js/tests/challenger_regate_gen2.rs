//! CHALLENGER (challenger_regate_empirical_gen2) — independent adversarial re-gate
//! harness for the BoaJIT R5-R8 fixes. NOT owned by any worker; lives in tests/ and
//! only uses the crate's PUBLIC differential API, so it is a genuinely independent
//! oracle-driven check (worker tests live in src/r5_r7_tests.rs).
//!
//! Coverage (BOTH tiers Tier-1 CNP + Tier-2 Cranelift, both arches via qemu run):
//!   1. null AND non-object receiver on FIELD (get/set) AND ARRAY (load/store/len)
//!      => must bail/deopt or match interp, NEVER SIGSEGV, NEVER wrong value.
//!   2. Modulo -0.0 (-6,-3,-9 %3) + large-dividend fmod, runtime-derived operands.
//!   3. F64ToInt32 / ~ for |x|>=2^63 => correct wrap.
//!   4. x===null vs x===undefined not conflated; loose ==null/undefined correct.
//!
//! Crash-prone (forced-tier) receiver checks are SUBPROCESS-ISOLATED: a SIGSEGV in a
//! forced native call would abort the whole test binary, so each is re-exec'd in a
//! child and the parent asserts clean exit + sentinel.

#![cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]

extern crate cit_js as boajit;
use boajit::differential::{run_both_with, with_native_tier, NativeTier, TieringRuntime};
use boajit::jit::hotness::JitTier;
use boajit::value::{NormValue, RunResult};

const CHILD_ENV: &str = "CHALLENGER_GEN2_SCENARIO";

fn is_child(scenario: &str) -> bool {
    std::env::var(CHILD_ENV).ok().as_deref() == Some(scenario)
}

fn child_ok(scenario: &str) {
    println!("CHALLENGER_OK:{scenario}");
}

/// Force `src` onto `tier` and assert the native call does not crash. If admitted
/// and invoked, a poisoned (null/non-object polymorphic) receiver must bail (None).
/// Returning at all proves no SIGSEGV occurred.
fn child_no_crash_forced(src: &str, tier: NativeTier) {
    let admitted = with_native_tier(src, tier, |call| {
        let v = call();
        assert!(
            v.is_none(),
            "poisoned receiver forced onto {tier:?} must bail to interpreter (None), \
             got native value {v:?} — fail-closed VIOLATED"
        );
    });
    assert!(
        admitted.is_some(),
        "test kernel failed native tier admission onto {tier:?} — test is vacuous! Source:\n{src}"
    );
}

/// Parent side: re-exec this test binary for a single `test_path` with the child
/// env marker set; assert clean exit AND sentinel. A SIGSEGV => !success => fail.
fn assert_child_clean(scenario: &str, test_path: &str) {
    let exe = std::env::current_exe().expect("current_exe");
    let out = std::process::Command::new(exe)
        .args(["--exact", "--nocapture", test_path])
        .env(CHILD_ENV, scenario)
        .env("RUST_BACKTRACE", "0")
        .output()
        .expect("spawn child test process");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let sentinel = format!("CHALLENGER_OK:{scenario}");
    assert!(
        out.status.success() && stdout.contains(&sentinel),
        "FAIL-CLOSED VIOLATION scenario '{scenario}': child did not complete cleanly \
         (status={:?}). A SIGSEGV/abort here = a poisoned receiver crashed the native \
         JIT instead of bailing.\n--- child stdout ---\n{stdout}\n--- child stderr ---\n{stderr}",
        out.status
    );
}

// ---- Kernel builders: warm on real objects/arrays, then hit a poisoned receiver dynamically.

// Field GET (GetField)
fn get_kernel(poison_expr: &str) -> String {
    format!(
        "var pool = [ {{a:10, v:20, length:2}}, {{a:30, v:40, length:2}}, {poison_expr} ];\n\
         var total = 0;\n\
         for (var iter = 0; iter < 4; iter = iter + 1) {{\n\
           for (var i = 0; i < 2; i = i + 1) {{\n\
             var o = pool[i];\n\
             var t = o.a;\n\
             total = total + t;\n\
           }}\n\
         }}\n\
         var bad = pool[2];\n\
         var t = bad.a;\n\
         total = total + t;\n\
         total;"
    )
}

// Field SET (SetField)
fn set_kernel(poison_expr: &str) -> String {
    format!(
        "var pool = [ {{v:10, length:2}}, {{v:20, length:2}}, {poison_expr} ];\n\
         var total = 0;\n\
         for (var iter = 0; iter < 4; iter = iter + 1) {{\n\
           var o = {{v:10, length:2}};\n\
           o.v = 99;\n\
           total = total + o.v;\n\
         }}\n\
         var bad = pool[2];\n\
         bad.v = 99;\n\
         total;"
    )
}

// Array element LOAD (Load)
fn arrload_kernel(poison_expr: &str) -> String {
    format!(
        "var pool = [ [10, 20], [30, 40], {poison_expr} ];\n\
         var total = 0;\n\
         for (var iter = 0; iter < 4; iter = iter + 1) {{\n\
           for (var i = 0; i < 2; i = i + 1) {{\n\
             var a = pool[i];\n\
             var t = a[0];\n\
             total = total + 1;\n\
           }}\n\
         }}\n\
         var bad = pool[2];\n\
         var t = bad[0];\n\
         total;"
    )
}

// Array element STORE (Store)
fn arrstore_kernel(poison_expr: &str) -> String {
    format!(
        "var pool = [ [10, 20], [30, 40], {poison_expr} ];\n\
         var total = 0;\n\
         for (var iter = 0; iter < 4; iter = iter + 1) {{\n\
           var a = [10, 20];\n\
           a[0] = 99;\n\
           total = total + a[0];\n\
         }}\n\
         var bad = pool[2];\n\
         bad[0] = 99;\n\
         total;"
    )
}

// Array `.length` (ArrayLen)
fn arrlen_kernel(poison_expr: &str) -> String {
    format!(
        "var pool = [ [10, 20], [30, 40], {poison_expr} ];\n\
         var total = 0;\n\
         for (var iter = 0; iter < 4; iter = iter + 1) {{\n\
           for (var i = 0; i < 2; i = i + 1) {{\n\
             var a = pool[i];\n\
             var t = a.length;\n\
             total = total + t;\n\
           }}\n\
         }}\n\
         var bad = pool[2];\n\
         var t = bad.length;\n\
         total;"
    )
}

// Poison initializers mapped to expressions in dynamic pool arrays.
const POISONS: &[(&str, &str)] = &[
    ("null_literal", "null"),
    ("null_runtime", "null"),
    ("undef_runtime", "undefined"),
    ("num", "7"),
    ("num_runtime", "6 + 1"),
    ("num_64k", "65536"),
    ("num_1m", "1000000"),
    ("num_max", "2147483647"),
    ("str", "\"hi\""),
    ("bool", "true"),
    ("empty_obj", "{}"),
];

/// One giant child dispatcher: env var = "<op>:<poison>", runs that kernel forced onto
/// BOTH tiers (no crash) AND through the production tiering path (equivalence).
fn run_receiver_scenario(op: &str, poison_name: &str) {
    let poison_expr = POISONS
        .iter()
        .find(|(n, _)| *n == poison_name)
        .map(|(_, s)| *s)
        .unwrap_or_else(|| panic!("unknown poison {poison_name}"));
    let src = match op {
        "get" => get_kernel(poison_expr),
        "set" => set_kernel(poison_expr),
        "arrload" => arrload_kernel(poison_expr),
        "arrstore" => arrstore_kernel(poison_expr),
        "arrlen" => arrlen_kernel(poison_expr),
        other => panic!("unknown op {other}"),
    };
    // 1. Forced onto each native tier: must not SIGSEGV.
    child_no_crash_forced(&src, NativeTier::Tier2Cranelift);
    child_no_crash_forced(&src, NativeTier::Tier1Cnp);
    // 2. Production tiering path: JIT must never diverge from the interpreter.
    let rt = TieringRuntime::new(1, 2);
    let mut o = run_both_with(&rt, &src);
    for _ in 0..6 {
        o = run_both_with(&rt, &src);
    }
    assert!(
        o.equivalent,
        "receiver {op}/{poison_name}: JIT ({:?}) must match interpreter ({:?}) [tier {:?}]",
        o.jit, o.interp, o.tier
    );
}

/// Macro: emit a subprocess-isolated receiver test. Child branch runs the scenario;
/// parent branch re-execs and asserts clean exit.
macro_rules! recv_test {
    ($name:ident, $op:literal, $poison:literal) => {
        #[test]
        fn $name() {
            let scenario = concat!($op, ":", $poison);
            if is_child(scenario) {
                run_receiver_scenario($op, $poison);
                child_ok(scenario);
                return;
            }
            assert_child_clean(scenario, concat!(stringify!($name)));
        }
    };
}

// ---- FIELD GET on every poison ----
recv_test!(recv_get_null_literal, "get", "null_literal");
recv_test!(recv_get_null_runtime, "get", "null_runtime");
recv_test!(recv_get_undef_runtime, "get", "undef_runtime");
recv_test!(recv_get_num, "get", "num");
recv_test!(recv_get_num_runtime, "get", "num_runtime");
recv_test!(recv_get_num_64k, "get", "num_64k");
recv_test!(recv_get_num_1m, "get", "num_1m");
recv_test!(recv_get_num_max, "get", "num_max");
recv_test!(recv_get_str, "get", "str");
recv_test!(recv_get_bool, "get", "bool");

// ---- FIELD SET on every poison (non-object set = worker gap) ----
recv_test!(recv_set_null_literal, "set", "null_literal");
recv_test!(recv_set_null_runtime, "set", "null_runtime");
recv_test!(recv_set_undef_runtime, "set", "undef_runtime");
recv_test!(recv_set_num, "set", "num");
recv_test!(recv_set_num_64k, "set", "num_64k");
recv_test!(recv_set_num_1m, "set", "num_1m");
recv_test!(recv_set_num_max, "set", "num_max");
recv_test!(recv_set_str, "set", "str");
recv_test!(recv_set_bool, "set", "bool");

// ---- ARRAY LOAD on every poison (non-object array = worker gap) ----
recv_test!(recv_arrload_null_literal, "arrload", "null_literal");
recv_test!(recv_arrload_null_runtime, "arrload", "null_runtime");
recv_test!(recv_arrload_undef_runtime, "arrload", "undef_runtime");
recv_test!(recv_arrload_num, "arrload", "num");
recv_test!(recv_arrload_num_64k, "arrload", "num_64k");
recv_test!(recv_arrload_num_1m, "arrload", "num_1m");
recv_test!(recv_arrload_num_max, "arrload", "num_max");
recv_test!(recv_arrload_str, "arrload", "str");
recv_test!(recv_arrload_bool, "arrload", "bool");

// ---- ARRAY STORE on every poison ----
recv_test!(recv_arrstore_null_literal, "arrstore", "null_literal");
recv_test!(recv_arrstore_null_runtime, "arrstore", "null_runtime");
recv_test!(recv_arrstore_num, "arrstore", "num");
recv_test!(recv_arrstore_num_64k, "arrstore", "num_64k");
recv_test!(recv_arrstore_num_1m, "arrstore", "num_1m");
recv_test!(recv_arrstore_num_max, "arrstore", "num_max");
recv_test!(recv_arrstore_str, "arrstore", "str");
recv_test!(recv_arrstore_bool, "arrstore", "bool");

// ---- ARRAY LEN on every poison ----
recv_test!(recv_arrlen_null_literal, "arrlen", "null_literal");
recv_test!(recv_arrlen_null_runtime, "arrlen", "null_runtime");
recv_test!(recv_arrlen_undef_runtime, "arrlen", "undef_runtime");
recv_test!(recv_arrlen_num, "arrlen", "num");
recv_test!(recv_arrlen_num_64k, "arrlen", "num_64k");
recv_test!(recv_arrlen_num_1m, "arrlen", "num_1m");
recv_test!(recv_arrlen_num_max, "arrlen", "num_max");
recv_test!(recv_arrlen_str, "arrlen", "str");
recv_test!(recv_arrlen_bool, "arrlen", "bool");
recv_test!(recv_arrlen_empty_obj, "arrlen", "empty_obj");

macro_rules! straightline_recv_test {
    ($name:ident, $op:literal, $poison:literal) => {
        #[test]
        fn $name() {
            let poison_expr = POISONS
                .iter()
                .find(|(n, _)| *n == $poison)
                .map(|(_, s)| *s)
                .unwrap_or_else(|| panic!("unknown poison {}", $poison));
            let src = match $op {
                "get" => format!("var arr = [ {{a: 10}}, {poison_expr} ]; var b = arr[1]; var t = b.a; t;"),
                "set" => format!("var arr = [ {{v: 10}}, {poison_expr} ]; var b = arr[1]; b.v = 99; b.v;"),
                "arrlen" => format!("var arr = [ [10, 20], {poison_expr} ]; var b = arr[1]; var t = b.length; t;"),
                "arrload" => format!("var arr = [ [10, 20], {poison_expr} ]; var b = arr[1]; var t = b[0]; 0;"),
                "arrstore" => format!("var arr = [ [10, 20], {poison_expr} ]; var b = arr[1]; b[0] = 99; 0;"),
                other => panic!("unknown op {other}"),
            };
            child_no_crash_forced(&src, NativeTier::Tier2Cranelift);
            child_no_crash_forced(&src, NativeTier::Tier1Cnp);
            let rt = TieringRuntime::new(1, 2);
            let o = run_both_with(&rt, &src);
            assert!(o.equivalent, "straightline receiver {}: JIT ({:?}) must match interpreter ({:?})", $op, o.jit, o.interp);
        }
    };
}

straightline_recv_test!(sra_get_num_64k, "get", "num_64k");
straightline_recv_test!(sra_get_num_1m, "get", "num_1m");
straightline_recv_test!(sra_get_num_max, "get", "num_max");

straightline_recv_test!(sra_set_num_64k, "set", "num_64k");
straightline_recv_test!(sra_set_num_1m, "set", "num_1m");
straightline_recv_test!(sra_set_num_max, "set", "num_max");

straightline_recv_test!(sra_arrlen_num_64k, "arrlen", "num_64k");
straightline_recv_test!(sra_arrlen_num_1m, "arrlen", "num_1m");
straightline_recv_test!(sra_arrlen_num_max, "arrlen", "num_max");

straightline_recv_test!(sra_arrload_num_64k, "arrload", "num_64k");
straightline_recv_test!(sra_arrload_num_1m, "arrload", "num_1m");
straightline_recv_test!(sra_arrload_num_max, "arrload", "num_max");

straightline_recv_test!(sra_arrstore_num_64k, "arrstore", "num_64k");
straightline_recv_test!(sra_arrstore_num_1m, "arrstore", "num_1m");
straightline_recv_test!(sra_arrstore_num_max, "arrstore", "num_max");

// ==============================================================================
// NUMERIC correctness (no crash risk) — direct bit-exact oracle checks.
// ==============================================================================

fn number(r: &RunResult) -> f64 {
    match r {
        RunResult::Value(NormValue::Number(n)) => *n,
        other => panic!("expected numeric result, got {other:?}"),
    }
}

fn warm_t2(src: &str) -> boajit::differential::DiffOutcome {
    let rt = TieringRuntime::new(1, 2);
    let mut o = run_both_with(&rt, src);
    for _ in 0..9 {
        o = run_both_with(&rt, src);
    }
    o
}

/// Independent IEEE-fmod oracle == Rust `%` on f64 (which IS fmod), separate from
/// both the boa interpreter and the JIT lowering.
fn fmod_oracle(a: f64, b: f64) -> f64 {
    a % b
}

// ---- MODULO -0.0: -6%3, -3%3, -9%3 at BOTH tiers, runtime-derived dividend ----

/// dividend = i - K so the last executed iteration (i==LAST) yields the target
/// negative dividend; genuinely runtime => `%` is not constant-folded.
fn neg_zero_src(last_i: i64, k: i64, div: i64) -> String {
    let n = last_i + 1;
    format!(
        "var sink = 0;\nfor (var i = 0; i < {n}; i = i + 1) {{ sink = (i - {k}) % {div}; }}\nsink;"
    )
}

#[test]
fn mod_neg_zero_tier2_runtime() {
    // (-6,-3,-9) % 3 each == -0.0. last_i - k chosen to hit target.
    for (k, div, label) in [(3005, 3, "-6%3"), (3002, 3, "-3%3"), (3008, 3, "-9%3")] {
        let src = neg_zero_src(2999, k, div);
        let o = warm_t2(&src);
        assert_eq!(o.tier, JitTier::Tier2Optimized, "{label}: must reach Tier-2");
        let (ib, jb) = (number(&o.interp).to_bits(), number(&o.jit).to_bits());
        assert_eq!(ib, jb, "{label} T2: jit!=interp bits");
        assert_eq!(jb, (-0.0f64).to_bits(), "{label} T2: must be -0.0 (bits {jb:#x})");
    }
}

#[test]
fn mod_neg_zero_tier1_cnp_runtime() {
    for (k, div, label) in [(3005, 3, "-6%3"), (3002, 3, "-3%3"), (3008, 3, "-9%3")] {
        let src = neg_zero_src(2999, k, div);
        let got = with_native_tier(&src, NativeTier::Tier1Cnp, |call| call())
            .unwrap_or_else(|| panic!("{label}: unit must be admitted at Tier-1 CNP"))
            .unwrap_or_else(|| panic!("{label}: must run natively at Tier-1 CNP, not bail"));
        let g = match got {
            NormValue::Number(n) => n,
            other => panic!("{label}: expected Number, got {other:?}"),
        };
        assert_eq!(
            g.to_bits(),
            (-0.0f64).to_bits(),
            "{label} T1 CNP: must be -0.0, got {g} bits {:#x}",
            g.to_bits()
        );
    }
}

// ---- MODULO large-dividend precision: 1e16%3=1, 1e18%7=1, 9e15%7=5, + fresh ----

const BIG_MOD_CASES: &[(&str, f64, &str, f64)] = &[
    ("1e16", 1e16, "3", 3.0),
    ("1e18", 1e18, "7", 7.0),
    ("9e15", 9e15, "7", 7.0),
    ("1e16", 1e16, "7", 7.0),
    ("123456789012345", 123456789012345.0, "7", 7.0),
    ("9007199254740993", 9007199254740993.0, "5", 5.0), // 2^53+1
];

#[test]
fn mod_large_dividend_tier2_runtime() {
    for (big_lit, big_val, div_lit, div_val) in BIG_MOD_CASES {
        // dividend = big + i (runtime, not foldable). Last executed i == 2999.
        let src = format!(
            "var sink = 0;\nfor (var i = 0; i < 3000; i = i + 1) {{ sink = ({big_lit} + i) % {div_lit}; }}\nsink;"
        );
        let o = warm_t2(&src);
        assert_eq!(o.tier, JitTier::Tier2Optimized, "({big_lit}+i)%{div_lit}: must reach Tier-2");
        let expected = fmod_oracle(big_val + 2999.0, *div_val);
        assert_eq!(
            number(&o.jit).to_bits(),
            expected.to_bits(),
            "T2 ({big_lit}+i)%{div_lit}: jit={} want IEEE fmod {expected}",
            number(&o.jit)
        );
        assert_eq!(
            number(&o.interp).to_bits(),
            expected.to_bits(),
            "sanity: interp must also equal IEEE fmod"
        );
    }
}

#[test]
fn mod_large_dividend_tier1_cnp_runtime() {
    for (big_lit, big_val, div_lit, div_val) in BIG_MOD_CASES {
        let src = format!(
            "var sink = 0;\nfor (var i = 0; i < 3000; i = i + 1) {{ sink = ({big_lit} + i) % {div_lit}; }}\nsink;"
        );
        let got = with_native_tier(&src, NativeTier::Tier1Cnp, |call| call())
            .unwrap_or_else(|| panic!("({big_lit}+i)%{div_lit}: not admitted at Tier-1 CNP"))
            .unwrap_or_else(|| panic!("({big_lit}+i)%{div_lit}: must run natively, not bail"));
        let g = match got {
            NormValue::Number(n) => n,
            other => panic!("expected Number, got {other:?}"),
        };
        let expected = fmod_oracle(big_val + 2999.0, *div_val);
        assert_eq!(
            g.to_bits(),
            expected.to_bits(),
            "T1 CNP ({big_lit}+i)%{div_lit}: got {g} want IEEE fmod {expected}"
        );
    }
}

// ---- F64ToInt32 / ~ wrap for |x| >= 2^63 ----

/// Independent ECMAScript ToInt32 oracle using exact-integer f64 arithmetic where
/// representable. For non-exact values we lean on the interpreter differential.
#[test]
fn toint32_wrap_large_tier2_runtime() {
    // (literal, optional known ToInt32 value). None => trust interp differential only.
    let cases: &[(&str, Option<i64>)] = &[
        ("9223372036854775808.0", Some(0)),          // 2^63 -> 0
        ("9223372036854777856.0", Some(2048)),       // 2^63 + 2048 -> 2048
        ("-9223372036854775808.0", Some(0)),         // -(2^63) -> 0
        ("18446744073709551616.0", Some(0)),         // 2^64 -> 0
        ("1000000000000000000000000000000.0", None), // 1e30
    ];
    for (lit, known) in cases {
        // `x | 0` == ToInt32(x). Warm f(i*1.5) then evaluate f(lit) at top level.
        let src = format!(
            "function f(x) {{ return x | 0; }}\nvar sink = 0;\n\
             for (var i = 0; i < 3000; i = i + 1) {{ sink = sink + f(i * 1.5); }}\nf({lit});"
        );
        let o = warm_t2(&src);
        assert_eq!(o.tier, JitTier::Tier2Optimized, "ToInt32({lit}): must be Tier-2");
        assert_eq!(
            number(&o.jit).to_bits(),
            number(&o.interp).to_bits(),
            "ToInt32({lit}) T2: jit={} interp={}",
            number(&o.jit),
            number(&o.interp)
        );
        if let Some(v) = known {
            assert_eq!(number(&o.jit), *v as f64, "ToInt32({lit}) T2: expected {v}");
        }
    }
}

#[test]
fn bitnot_wrap_large_tier2_runtime() {
    // ~x = -(ToInt32(x)) - 1. For 2^63 -> ~0 = -1; for 2^63+2048 -> ~2048 = -2049.
    let cases: &[(&str, Option<i64>)] = &[
        ("9223372036854775808.0", Some(-1)),
        ("9223372036854777856.0", Some(-2049)),
        ("1000000000000000000000000000000.0", None),
    ];
    for (lit, known) in cases {
        let src = format!(
            "function f(x) {{ return ~x; }}\nvar sink = 0;\n\
             for (var i = 0; i < 3000; i = i + 1) {{ sink = sink + f(i * 1.5); }}\nf({lit});"
        );
        let o = warm_t2(&src);
        assert_eq!(o.tier, JitTier::Tier2Optimized, "~({lit}): must be Tier-2");
        assert_eq!(
            number(&o.jit).to_bits(),
            number(&o.interp).to_bits(),
            "~({lit}) T2: jit={} interp={}",
            number(&o.jit),
            number(&o.interp)
        );
        if let Some(v) = known {
            assert_eq!(number(&o.jit), *v as f64, "~({lit}) T2: expected {v}");
        }
    }
}

// ---- x===null vs x===undefined not conflated; loose ==null/undefined correct ----

/// Differential: strict/loose (in)equality against literal null/undefined must match
/// the interpreter and produce the spec-correct mask. Conflating null/undefined would
/// change the mask. These IsNull/IsUndefined kernels are gated OUT of Tier-2 (they
/// fall to a lower tier), so we assert the production path result matches interp.
#[test]
fn strict_null_undefined_not_conflated() {
    // Mask of 4 ordered probes; only like-like true for ===  => 1 + 8 = 9.
    const STRICT_EQ: &str = "\
function isN(x) { return x === null; }\n\
function isU(x) { return x === undefined; }\n\
var warm = 0;\n\
for (var i = 0; i < 3000; i = i + 1) { if (isN(i)) { warm = warm + 1; } if (isU(i)) { warm = warm + 1; } }\n\
var n = null; var u;\n\
(isN(n)?1:0) + (isN(u)?2:0) + (isU(n)?4:0) + (isU(u)?8:0);";
    let o = warm_t2(STRICT_EQ);
    assert!(o.equivalent, "strict ===: jit {:?} != interp {:?}", o.jit, o.interp);
    assert_eq!(number(&o.interp), 9.0, "oracle: n===null + u===undefined == 9");
    assert_eq!(number(&o.jit).to_bits(), number(&o.interp).to_bits(), "strict === bits");
}

#[test]
fn strict_ne_null_undefined_not_conflated() {
    const STRICT_NE: &str = "\
function isNotN(x) { return x !== null; }\n\
function isNotU(x) { return x !== undefined; }\n\
var warm = 0;\n\
for (var i = 0; i < 3000; i = i + 1) { if (isNotN(i)) { warm = warm + 1; } if (isNotU(i)) { warm = warm + 1; } }\n\
var n = null; var u;\n\
(isNotN(n)?1:0) + (isNotN(u)?2:0) + (isNotU(n)?4:0) + (isNotU(u)?8:0);";
    let o = warm_t2(STRICT_NE);
    assert!(o.equivalent, "strict !==: jit {:?} != interp {:?}", o.jit, o.interp);
    assert_eq!(number(&o.interp), 6.0, "oracle: u!==null + n!==undefined == 6");
    assert_eq!(number(&o.jit).to_bits(), number(&o.interp).to_bits(), "strict !== bits");
}

#[test]
fn loose_eq_null_undefined_correct() {
    // Loose ==null / ==undefined: BOTH null and undefined are == to each other and to
    // both literals; numbers/strings/bools are not. Mask over {null,undefined,0,"",false}.
    // ECMAScript: (x == null) true iff x is null or undefined. Same for (x == undefined).
    const LOOSE: &str = "\
function eqN(x) { return x == null; }\n\
function eqU(x) { return x == undefined; }\n\
var warm = 0;\n\
for (var i = 0; i < 3000; i = i + 1) { if (eqN(i)) { warm = warm + 1; } if (eqU(i)) { warm = warm + 1; } }\n\
var n = null; var u; var z = 0; var s = \"\"; var b = false;\n\
(eqN(n)?1:0) + (eqN(u)?2:0) + (eqN(z)?4:0) + (eqN(s)?8:0) + (eqN(b)?16:0)\n\
 + (eqU(n)?32:0) + (eqU(u)?64:0) + (eqU(z)?128:0);";
    let o = warm_t2(LOOSE);
    assert!(o.equivalent, "loose ==: jit {:?} != interp {:?}", o.jit, o.interp);
    // eqN(null)=1, eqN(undef)=2, eqN(0)=0, eqN("")=0, eqN(false)=0,
    // eqU(null)=32, eqU(undef)=64, eqU(0)=0  => 1+2+32+64 = 99.
    assert_eq!(number(&o.interp), 99.0, "oracle: loose ==null/==undefined mask");
    assert_eq!(number(&o.jit).to_bits(), number(&o.interp).to_bits(), "loose == bits");
}

// ---- Boolean vs Number strict equality (Defect 1) ----

#[test]
fn strict_eq_bool_number_not_conflated() {
    // Probes for strict equality/inequality between booleans and numbers.
    // Spec: Type(x) != Type(y) => strict equal is false, strict not equal is true.
    // Loose equal coerces (0 == false -> true, 1 == true -> true).
    const SCRIPT: &str = r#"
function eqStrict(a, b) { return a === b; }
function neStrict(a, b) { return a !== b; }
function eqLoose(a, b) { return a == b; }
var warm = 0;
for (var i = 0; i < 3000; i = i + 1) {
    if (eqStrict(i, false)) { warm = warm + 1; }
    if (neStrict(i, true)) { warm = warm + 1; }
}
var mask = 0;
if (eqStrict(0, false)) { mask = mask + 1; }
if (eqStrict(1, true)) { mask = mask + 2; }
if (eqStrict(true, 1)) { mask = mask + 4; }
if (eqStrict(false, 0)) { mask = mask + 8; }
if (neStrict(0, false)) { mask = mask + 16; }
if (neStrict(1, true)) { mask = mask + 32; }
if (neStrict(true, 1)) { mask = mask + 64; }
if (neStrict(false, 0)) { mask = mask + 128; }
if (eqLoose(0, false)) { mask = mask + 256; }
if (eqLoose(1, true)) { mask = mask + 512; }
mask;
"#;
    let o = warm_t2(SCRIPT);
    assert!(o.equivalent, "strict bool/number: jit {:?} != interp {:?}", o.jit, o.interp);
    // Expected mask:
    // eqStrict(0, false) = false (0)
    // eqStrict(1, true) = false (0)
    // eqStrict(true, 1) = false (0)
    // eqStrict(false, 0) = false (0)
    // neStrict(0, false) = true (16)
    // neStrict(1, true) = true (32)
    // neStrict(true, 1) = true (64)
    // neStrict(false, 0) = true (128)
    // eqLoose(0, false) = true (256)
    // eqLoose(1, true) = true (512)
    // Total = 16 + 32 + 64 + 128 + 256 + 512 = 1008
    assert_eq!(number(&o.interp), 1008.0, "oracle: bool vs number comparison mask must be 1008");
    assert_eq!(number(&o.jit).to_bits(), number(&o.interp).to_bits(), "strict bool/number bits");
}

// ---- Relational comparison between Heap Val and Scalar / Heap Val (Defect 2) ----

#[test]
fn heap_val_relational_fail_closed_parity() {
    const SCRIPT: &str = r#"
var pool = [
    { a: 0, b: "1" },
    { a: 1, b: "0" },
    { a: null, b: "1" }
];
var mask = 0;
var o0 = pool[0];
if (o0.a < o0.b) { mask = mask + 1; }
if (o0.a <= o0.b) { mask = mask + 2; }
var o1 = pool[1];
if (o1.a > o1.b) { mask = mask + 4; }
if (o1.a >= o1.b) { mask = mask + 8; }
var o2 = pool[2];
if (o2.a < o2.b) { mask = mask + 16; }
mask;
"#;
    let rt = TieringRuntime::new(1, 2);
    let mut o = run_both_with(&rt, SCRIPT);
    for _ in 0..6 {
        o = run_both_with(&rt, SCRIPT);
    }
    assert!(o.equivalent, "heap val relational: jit {:?} != interp {:?}", o.jit, o.interp);
    // All 5 checks evaluate to true: 1 + 2 + 4 + 8 + 16 = 31
    assert_eq!(number(&o.interp), 31.0, "oracle: heap val relational mask must be 31");
    assert_eq!(number(&o.jit).to_bits(), number(&o.interp).to_bits(), "heap val relational bits");
}

// ---- Dynamic Val vs Scalar strict equality fail-closed parity (Defect D) ----

#[test]
fn dynamic_val_scalar_strict_equality_fail_closed() {
    let cases = [
        ("var arr = [ 'hello', 0 ]; arr[1] === 0;", true),
        ("var arr = [ 'hello', 0 ]; arr[1] !== 0;", false),
        ("var arr = [ 'hello', 1 ]; arr[1] === 1;", true),
        ("var arr = [ 'hello', 1 ]; arr[1] !== 1;", false),
        ("var arr = [ 'hello', true ]; arr[1] === true;", true),
        ("var arr = [ 'hello', true ]; arr[1] !== true;", false),
        ("var arr = [ 'hello', 1.5 ]; arr[1] === 1.5;", true),
        ("var arr = [ 'hello', 1.5 ]; arr[1] !== 1.5;", false),
        ("var arr = [ 'hello', 0 ]; 0 === arr[1];", true),
        ("var arr = [ 'hello', 0 ]; 0 !== arr[1];", false),
        ("var arr = [ 'hello', 1 ]; 1 === arr[1];", true),
        ("var arr = [ 'hello', 1 ]; 1 !== arr[1];", false),
        ("var arr = [ 'hello', true ]; true === arr[1];", true),
        ("var arr = [ 'hello', true ]; true !== arr[1];", false),
        ("var arr = [ 'hello', 1.5 ]; 1.5 === arr[1];", true),
        ("var arr = [ 'hello', 1.5 ]; 1.5 !== arr[1];", false),
    ];

    let rt = TieringRuntime::new(1, 2);
    for &(src, expected_bool) in &cases {
        let oracle_res = boajit::differential::run_interpreter(src);
        let oracle_bool = match oracle_res {
            RunResult::Value(NormValue::Bool(b)) => b,
            other => panic!("Oracle expected Bool for '{}', got {:?}", src, other),
        };
        assert_eq!(oracle_bool, expected_bool, "Oracle sanity check failed for '{}'", src);

        #[cfg(target_arch = "x86_64")]
        {
            let t1_res = with_native_tier(src, NativeTier::Tier1Cnp, |call| call());
            if let Some(Some(NormValue::Bool(b))) = t1_res {
                assert_eq!(
                    b, expected_bool,
                    "Tier 1 CNP mismatch for '{}': expected {}, got {}",
                    src, expected_bool, b
                );
            }
        }

        #[cfg(target_arch = "x86_64")]
        {
            let t2_res = with_native_tier(src, NativeTier::Tier2Cranelift, |call| call());
            if let Some(Some(NormValue::Bool(b))) = t2_res {
                assert_eq!(
                    b, expected_bool,
                    "Tier 2 Cranelift mismatch for '{}': expected {}, got {}",
                    src, expected_bool, b
                );
            }
        }

        for iter in 0..6 {
            let (res, _deopt, _tier) = rt.run(src);
            match res {
                RunResult::Value(NormValue::Bool(b)) => {
                    assert_eq!(
                        b, expected_bool,
                        "TieringRuntime mismatch on iter {} for '{}': expected {}, got {}",
                        iter, src, expected_bool, b
                    );
                }
                other => panic!(
                    "TieringRuntime expected Bool on iter {} for '{}', got {:?}",
                    iter, src, other
                ),
            }
        }
    }
}

#[test]
fn dynamic_val_scalar_strict_equality_bitmask_parity() {
    const SCRIPT: &str = r#"
var a0 = [ 'hello', 0 ];
var a1 = [ 'hello', 1 ];
var a2 = [ 'hello', true ];
var a3 = [ 'hello', 1.5 ];
var mask = 0;
if (a0[1] === 0) { mask = mask + 1; }
if (a0[1] !== 0) { mask = mask + 2; }
if (a1[1] === 1) { mask = mask + 4; }
if (a1[1] !== 1) { mask = mask + 8; }
if (a2[1] === true) { mask = mask + 16; }
if (a2[1] !== true) { mask = mask + 32; }
if (a3[1] === 1.5) { mask = mask + 64; }
if (a3[1] !== 1.5) { mask = mask + 128; }
mask;
"#;
    let rt = TieringRuntime::new(1, 2);
    let mut o = run_both_with(&rt, SCRIPT);
    for _ in 0..6 {
        o = run_both_with(&rt, SCRIPT);
    }
    assert!(
        o.equivalent,
        "dynamic val strict equality bitmask: jit {:?} != interp {:?}",
        o.jit, o.interp
    );
    assert_eq!(number(&o.interp), 85.0, "oracle: dynamic val strict equality mask must be 85");
    assert_eq!(
        number(&o.jit).to_bits(),
        number(&o.interp).to_bits(),
        "dynamic val strict equality mask bits"
    );
}

// ---- Defect E: Polymorphic Store into Specialized Array Adversarial Re-gate ----

fn check_polymorphic_store_case(rt: &TieringRuntime, src: &str, expected_bool: bool) {
    let oracle_res = boajit::differential::run_interpreter(src);
    let oracle_bool = match oracle_res {
        RunResult::Value(NormValue::Bool(b)) => b,
        other => panic!("Oracle expected Bool for '{}', got {:?}", src, other),
    };
    assert_eq!(oracle_bool, expected_bool, "Oracle sanity check failed for '{}'", src);

    #[cfg(target_arch = "x86_64")]
    {
        let t1_res = with_native_tier(src, NativeTier::Tier1Cnp, |call| call());
        if let Some(Some(NormValue::Bool(b))) = t1_res {
            assert_eq!(
                b, expected_bool,
                "Tier 1 CNP mismatch for '{}': expected {}, got {}",
                src, expected_bool, b
            );
        }
        let t2_res = with_native_tier(src, NativeTier::Tier2Cranelift, |call| call());
        if let Some(Some(NormValue::Bool(b))) = t2_res {
            assert_eq!(
                b, expected_bool,
                "Tier 2 Cranelift mismatch for '{}': expected {}, got {}",
                src, expected_bool, b
            );
        }
    }

    for iter in 0..6 {
        let (res, _deopt, _tier) = rt.run(src);
        match res {
            RunResult::Value(NormValue::Bool(b)) => {
                assert_eq!(
                    b, expected_bool,
                    "TieringRuntime mismatch on iter {} for '{}': expected {}, got {}",
                    iter, src, expected_bool, b
                );
            }
            other => panic!(
                "TieringRuntime expected Bool on iter {} for '{}', got {:?}",
                iter, src, other
            ),
        }
    }
}

#[test]
fn specialized_array_polymorphic_store_fail_closed_adversarial_matrix() {
    let cases = [
        ("var a = [1, 2, 3]; a[1] = null; a[1] === null;", true),
        ("var a = [1, 2, 3]; a[1] = null; a[1] === 0;", false),
        ("var a = [1, 2, 3]; a[1] = undefined; a[1] === undefined;", true),
        ("var a = [1, 2, 3]; a[1] = undefined; a[1] === 0;", false),
        ("var a = [1, 2, 3]; a[1] = true; a[1] === true;", true),
        ("var a = [1, 2, 3]; a[1] = true; a[1] === 1;", false),
        ("var a = [1, 2, 3]; a[1] = false; a[1] === false;", true),
        ("var a = [1, 2, 3]; a[1] = false; a[1] === 0;", false),
        ("var pool = [null, 1]; var a = [1, 2, 3]; a[1] = pool[0]; a[1] === null;", true),
        ("var pool = [undefined, 1]; var a = [1, 2, 3]; a[1] = pool[0]; a[1] === undefined;", true),
        ("var pool = [true, 1]; var a = [1, 2, 3]; a[1] = pool[0]; a[1] === true;", true),
        ("var o = {x: 1}; var a = [1, 2, 3]; a[1] = o; a[1].x === 1;", true),
        ("var a = [1, 2, 3]; a[1] = 'hello'; a[1] === 'hello';", true),
        ("var a = [1, 2, 3]; a[1] = 2.5; a[1] === 2.5;", true),
        ("var a = [1.5, 2.5]; a[0] = null; a[0] === null;", true),
        ("var a = [1.5, 2.5]; a[0] = null; a[0] === 0;", false),
        ("var a = [1.5, 2.5]; a[0] = undefined; a[0] === undefined;", true),
        ("var a = [1.5, 2.5]; a[0] = true; a[0] === true;", true),
        ("var a = [1.5, 2.5]; a[0] = true; a[0] === 1;", false),
        ("var a = [1.5, 2.5]; a[0] = false; a[0] === false;", true),
        ("var a = [1.5, 2.5]; a[0] = false; a[0] === 0;", false),
        ("var pool = [null, 1.5]; var a = [1.5, 2.5]; a[0] = pool[0]; a[0] === null;", true),
        (
            "var pool = [undefined, 1.5]; var a = [1.5, 2.5]; a[0] = pool[0]; a[0] === undefined;",
            true,
        ),
        ("var pool = [true, 1.5]; var a = [1.5, 2.5]; a[0] = pool[0]; a[0] === true;", true),
        ("var o = {x: 1}; var a = [1.5, 2.5]; a[0] = o; a[0].x === 1;", true),
        ("var a = [1.5, 2.5]; a[0] = 'hello'; a[0] === 'hello';", true),
        ("var a = [true, false]; a[0] = null; a[0] === null;", true),
        ("var a = [true, false]; a[0] = undefined; a[0] === undefined;", true),
        ("var a = [true, false]; a[0] = 0; a[0] === 0;", true),
        ("var a = [true, false]; a[0] = 0; a[0] === false;", false),
        ("var a = [true, false]; a[0] = 1; a[0] === 1;", true),
        ("var a = [true, false]; a[0] = 1; a[0] === true;", false),
        ("var a = [true, false]; a[0] = 1.5; a[0] === 1.5;", true),
        ("var pool = [null, true]; var a = [true, false]; a[0] = pool[0]; a[0] === null;", true),
        ("var pool = [0, true]; var a = [true, false]; a[0] = pool[0]; a[0] === 0;", true),
        ("var o = {x: 1}; var a = [true, false]; a[0] = o; a[0].x === 1;", true),
        ("var a = [true, false]; a[0] = 'hello'; a[0] === 'hello';", true),
    ];

    let rt = TieringRuntime::new(1, 2);
    for &(src, expected_bool) in &cases {
        check_polymorphic_store_case(&rt, src, expected_bool);
    }
}

#[test]
fn specialized_array_polymorphic_store_bitmask_parity() {
    const SCRIPT: &str = r#"
var a0 = [1, 2, 3]; a0[1] = null;
var a1 = [1, 2, 3]; a1[1] = undefined;
var a2 = [1, 2, 3]; a2[1] = true;
var a3 = [1.5, 2.5]; a3[0] = null;
var a4 = [1.5, 2.5]; a4[0] = true;
var a5 = [true, false]; a5[0] = 0;
var a6 = [true, false]; a6[0] = null;
var a7 = [true, false]; a7[0] = 1.5;
var mask = 0;
if (a0[1] === null) { mask = mask + 1; }
if (a1[1] === undefined) { mask = mask + 2; }
if (a2[1] === true) { mask = mask + 4; }
if (a3[0] === null) { mask = mask + 8; }
if (a4[0] === true) { mask = mask + 16; }
if (a5[0] === 0) { mask = mask + 32; }
if (a6[0] === null) { mask = mask + 64; }
if (a7[0] === 1.5) { mask = mask + 128; }
mask;
"#;
    let rt = TieringRuntime::new(1, 2);
    let mut o = run_both_with(&rt, SCRIPT);
    for _ in 0..6 {
        o = run_both_with(&rt, SCRIPT);
    }
    assert!(
        o.equivalent,
        "specialized array polymorphic store bitmask: jit {:?} != interp {:?}",
        o.jit, o.interp
    );
    assert_eq!(
        number(&o.interp),
        255.0,
        "oracle: specialized array polymorphic store mask must be 255"
    );
    assert_eq!(
        number(&o.jit).to_bits(),
        number(&o.interp).to_bits(),
        "specialized array polymorphic store mask bits"
    );
}

#[test]
fn specialized_array_store_compound_assignment_fail_closed() {
    let cases = [
        ("var a = [1, 2, 3]; a[1] += null; a[1] === 2;", true),
        ("var a = [true, false]; a[0] += 1; a[0] === 2;", true),
        ("var a = [1.5, 2.5]; a[0] += true; a[0] === 2.5;", true),
    ];

    let rt = TieringRuntime::new(1, 2);
    for &(src, expected_bool) in &cases {
        let oracle_res = boajit::differential::run_interpreter(src);
        let oracle_bool = match oracle_res {
            RunResult::Value(NormValue::Bool(b)) => b,
            other => panic!("Oracle expected Bool for '{}', got {:?}", src, other),
        };
        assert_eq!(oracle_bool, expected_bool, "Oracle sanity check failed for '{}'", src);

        #[cfg(target_arch = "x86_64")]
        {
            let t1_res = with_native_tier(src, NativeTier::Tier1Cnp, |call| call());
            if let Some(Some(NormValue::Bool(b))) = t1_res {
                assert_eq!(
                    b, expected_bool,
                    "Tier 1 CNP mismatch for '{}': expected {}, got {}",
                    src, expected_bool, b
                );
            }
        }

        #[cfg(target_arch = "x86_64")]
        {
            let t2_res = with_native_tier(src, NativeTier::Tier2Cranelift, |call| call());
            if let Some(Some(NormValue::Bool(b))) = t2_res {
                assert_eq!(
                    b, expected_bool,
                    "Tier 2 Cranelift mismatch for '{}': expected {}, got {}",
                    src, expected_bool, b
                );
            }
        }

        for iter in 0..6 {
            let (res, _deopt, _tier) = rt.run(src);
            match res {
                RunResult::Value(NormValue::Bool(b)) => {
                    assert_eq!(
                        b, expected_bool,
                        "TieringRuntime mismatch on iter {} for '{}': expected {}, got {}",
                        iter, src, expected_bool, b
                    );
                }
                other => panic!(
                    "TieringRuntime expected Bool on iter {} for '{}', got {:?}",
                    iter, src, other
                ),
            }
        }
    }
}
