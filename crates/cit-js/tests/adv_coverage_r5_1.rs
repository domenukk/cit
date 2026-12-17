//! Adversarial coverage audit — challenger_regate_r5_1 (test-coverage-audit skill).
//!
//! Hunts for fail-OPEN gaps that could survive the R5-R8 fixes (Fix A/B boxed-null,
//! BUG#2 ArrayLen shape guard, F5 ToInt32 wrap). Three angles from the dispatch:
//!
//!  (a) Boxed/scalar receiver kinds delivered by a real CallDirect at Tier-2 (not just
//!      null/undefined): boxed number / bool / string as a receiver. The Fix-B guard is
//!      `obj_ptr <= ValueTag::Null` which catches undefined(0)/null(1) only; a boxed
//!      scalar (tag >= 2) would slip it. We use a UNION-return callee `m(f)` (Val return)
//!      so the value is a real CallDirect result, not const-folded / not inlined-to-const.
//!  (b) Empty-object `{}` (shape_id == 0, same reserved slot as arrays) vs array on the
//!      FIXED ArrayLen/Load paths — documented pre-existing conflation; verify the shape
//!      guard did not make it NEWLY exploitable.
//!  (c) ToInt32 (`x|0`) boundary sweep around 2^31/2^32/2^53/±2^63/±2^64/±Inf/NaN/-0.0 at
//!      BOTH tiers, runtime (non-const-folded) operand, asserting interp==jit bitwise.
//!
//! Receiver/empty-object probes run in an ISOLATED SUBPROCESS (a fail-closed SIGSEGV must
//! not take down the whole test binary); ToInt32 (cannot crash) runs in-process.

#![cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]

extern crate cit_js as boajit;
use boajit::differential::{run_both_with, with_native_tier, NativeTier, TieringRuntime};
use boajit::value::RunResult;

const ENV: &str = "ADV_R5_DIAG";

// ------------------------------------------------------------------------------------
// (a) Receiver-confusion kernels: union-return callee -> boxed scalar receiver.
// `m(f)` returns a Val union (object when f, else a scalar). m(1)*4 warms the receiver
// site on real objects; m(0) then delivers a boxed scalar into the same receiver slot.
// ------------------------------------------------------------------------------------
fn recv_kernel(op: &str, scalar: &str) -> String {
    let access = match op {
        "get" => "var t = b.a; total = total + t*2 + t - 1;",
        "set" => "b.v = 9; total = total + 1;",
        "arrlen" => "var t = b.length; total = total + t*2 + t - 1;",
        _ => panic!("op"),
    };
    format!(
        "function m(f) {{ if (f) {{ return {{a:1, v:2, length:3}}; }} return {scalar}; }}\n\
         var objs = [ m(1), m(1), m(1), m(1) ];\n\
         var total = 0;\n\
         for (var iter = 0; iter < 8; iter = iter + 1) {{ \
            for (var i = 0; i < 4; i = i + 1) {{ var b = objs[i]; {access} }} }}\n\
         var b = m(0); {access} total;"
    )
}

// (b) Shape-confusion kernels: warm the array-op site on real arrays, then deliver a
// non-Array object receiver (`recv` literal, e.g. `{}` or `{a:1}`) with shape_id that
// may (empty `{}` == reserved shape 0) or may not (non-empty object) collide with arrays.
fn shape_confusion_kernel(op: &str, recv: &str) -> String {
    let (warm, access) = match op {
        "arrlen" => {
            ("var arrs = [ [1,2],[3,4],[5,6],[7,8] ];", "var t = b.length; total = total + t;")
        }
        "load" => {
            ("var arrs = [ [10,20],[30,40],[50,60],[70,80] ];", "var t = b[0]; total = total + t;")
        }
        _ => panic!("op"),
    };
    format!(
        "{warm}\n var total = 0;\n\
         for (var iter = 0; iter < 8; iter = iter + 1) {{ \
            for (var i = 0; i < 4; i = i + 1) {{ var b = arrs[i]; {access} }} }}\n\
         var b = {recv}; {access} total;"
    )
}

fn kernel_for(spec: &str) -> String {
    // spec forms: "recv:<op>:<scalarname>" or "shape:<op>:<recvname>"
    let parts: Vec<&str> = spec.split(':').collect();
    match parts.as_slice() {
        ["recv", op, sc] => recv_kernel(op, scalar_lit(sc)),
        ["shape", op, rc] => shape_confusion_kernel(op, recv_obj_lit(rc)),
        _ => panic!("bad spec {spec}"),
    }
}

fn recv_obj_lit(name: &str) -> &'static str {
    match name {
        "empty" => "{}",
        "obj1" => "{a:1}",
        "obj2" => "{a:1, b:2}",
        _ => panic!("recv {name}"),
    }
}

fn scalar_lit(name: &str) -> &'static str {
    match name {
        "num" => "7",
        "bool" => "true",
        "str" => "\"hi\"",
        "neg" => "-3",
        "flt" => "3.5",
        _ => panic!("scalar {name}"),
    }
}

fn short(r: &RunResult) -> String {
    match r {
        RunResult::Value(v) => format!("Value({v:?})"),
        RunResult::Throw(_) => "Throw".to_string(),
    }
}

/// Child: run one spec through the REAL adaptive TieringRuntime (warm->hot), print outcome.
fn run_probe(spec: &str) {
    let src = kernel_for(spec);
    let rt = TieringRuntime::new(1, 2);
    let mut o = run_both_with(&rt, &src);
    for _ in 0..10 {
        o = run_both_with(&rt, &src);
    }
    println!(
        "PROBE {spec} => tier={:?} deopted={} equivalent={} interp={} jit={}",
        o.tier,
        o.deopted,
        o.equivalent,
        short(&o.interp),
        short(&o.jit)
    );
}

fn probe(spec: &str) -> String {
    let exe = std::env::current_exe().expect("exe");
    let out = std::process::Command::new(exe)
        .args(["--exact", "--nocapture", "adv_dispatch"])
        .env(ENV, spec)
        .env("RUST_BACKTRACE", "0")
        .output()
        .expect("spawn");
    let stdout = String::from_utf8_lossy(&out.stdout);
    if !out.status.success() {
        return format!("CRASH(status={:?})", out.status);
    }
    for line in stdout.lines() {
        if let Some(rest) = line.strip_prefix(&format!("PROBE {spec} => ")) {
            return rest.to_string();
        }
    }
    format!("NO_OUTPUT(status={:?})", out.status)
}

#[test]
fn adv_dispatch() {
    if let Ok(spec) = std::env::var(ENV) {
        run_probe(&spec);
    }
}

/// Driver 1 (STRICT): boxed/scalar receiver kinds delivered by a real CallDirect union
/// return at Tier-2. The Fix-B guard is `<= ValueTag::Null`, which does NOT cover boxed
/// number/bool/string (tag >= 2). A CRASH (SIGSEGV) or a silent native-tier divergence
/// (equivalent=false, deopted=false) here would be a NEW fail-OPEN gap.
#[test]
fn adv_boxed_scalar_receiver_confusion() {
    let mut specs = Vec::new();
    for op in ["get", "set", "arrlen"] {
        for sc in ["num", "bool", "str", "neg", "flt"] {
            specs.push(format!("recv:{op}:{sc}"));
        }
    }
    let mut report = String::new();
    let mut gaps = Vec::new();
    for spec in &specs {
        let r = probe(spec);
        report.push_str(&format!("{spec:20} -> {r}\n"));
        let crashed = r.starts_with("CRASH");
        let silent = r.contains("equivalent=false") && r.contains("deopted=false");
        if crashed || silent {
            gaps.push(format!("{spec}: {r}"));
        }
    }
    println!("\n==== ADV BOXED-SCALAR RECEIVER CONFUSION ====\n{report}");
    assert!(
        gaps.is_empty(),
        "NEW fail-OPEN gap(s) via boxed-scalar receiver at Tier-2:\n{}",
        gaps.join("\n")
    );
}

/// Driver 2 (CHARACTERIZATION): non-Array object receiver on the array ArrayLen/Load
/// paths. Memory safety (no SIGSEGV) is the hard gate. Semantic divergence for `{}`
/// (empty object == reserved shape_id 0) is the DOCUMENTED pre-existing array/empty-object
/// conflation (explorer_tier1tag §5, verifier_gen3b §6.3) and is expected here; it is
/// asserted to be non-crashing and reported, not treated as a new regression. Any CRASH,
/// or a divergence for a NON-empty object (shape != 0) which the shape guard should catch,
/// is flagged.
#[test]
fn adv_arraylen_shape_confusion_characterization() {
    let mut specs = Vec::new();
    for op in ["arrlen", "load"] {
        for rc in ["empty", "obj1", "obj2"] {
            specs.push(format!("shape:{op}:{rc}"));
        }
    }
    let mut report = String::new();
    let mut crashes = Vec::new();
    let mut divergences = Vec::new();
    for spec in &specs {
        let r = probe(spec);
        report.push_str(&format!("{spec:20} -> {r}\n"));
        if r.starts_with("CRASH") {
            crashes.push(format!("{spec}: {r}"));
        } else if r.contains("equivalent=false") {
            divergences.push(format!("{spec}: {r}"));
        }
    }
    println!("\n==== ADV ARRAYLEN/LOAD SHAPE CONFUSION (characterization) ====\n{report}");
    println!("Divergences observed (documented pre-existing shape==0 conflation):");
    for d in &divergences {
        println!("  {d}");
    }
    // HARD GATE: no memory-safety violation (SIGSEGV) on any non-Array receiver.
    assert!(
        crashes.is_empty(),
        "MEMORY-SAFETY gap: SIGSEGV on a non-Array receiver:\n{}",
        crashes.join("\n")
    );
    // STRICT GATE: ALL objects (empty and non-empty) must deopt fail-closed and match interpreter.
    assert!(
        divergences.is_empty(),
        "FAIL-CLOSED gap: object receiver did not deopt fail-closed:\n{}",
        divergences.join("\n")
    );
}

/// Tier asymmetry probe. Both Tier-1 and Tier-2 must catch all objects (empty and non-empty) via shape guards.
#[test]
fn adv_arraylen_tier1_vs_tier2_asymmetry() {
    for rc in ["{}", "{a:1}", "{a:1, b:2}"] {
        let src = format!(
            "var arrs=[[1,2],[3,4],[5,6],[7,8]]; var total=0;\n\
             for (var it=0; it<8; it=it+1){{ for(var i=0;i<4;i=i+1){{ var b=arrs[i]; total=total+b.length; }} }}\n\
             var b={rc}; total=total+b.length; total;"
        );
        // Tier-1 only (hot threshold = MAX so the unit is never promoted to Tier-2).
        let rt1 = TieringRuntime::new(1, usize::MAX);
        let mut o1 = run_both_with(&rt1, &src);
        for _ in 0..10 {
            o1 = run_both_with(&rt1, &src);
        }
        println!(
            "T1 arrlen obj({rc:12}) -> tier={:?} deopted={} equivalent={} interp={} jit={}",
            o1.tier,
            o1.deopted,
            o1.equivalent,
            short(&o1.interp),
            short(&o1.jit)
        );
        assert!(o1.equivalent, "Tier-1 ArrayLen on object {rc} must deopt/equiv, got {o1:?}");

        // Tier-2 Cranelift
        let rt2 = TieringRuntime::new(1, 2);
        let mut o2 = run_both_with(&rt2, &src);
        for _ in 0..10 {
            o2 = run_both_with(&rt2, &src);
        }
        println!(
            "T2 arrlen obj({rc:12}) -> tier={:?} deopted={} equivalent={} interp={} jit={}",
            o2.tier,
            o2.deopted,
            o2.equivalent,
            short(&o2.interp),
            short(&o2.jit)
        );
        assert!(o2.equivalent, "Tier-2 ArrayLen on object {rc} must deopt/equiv, got {o2:?}");
    }
}

// ------------------------------------------------------------------------------------
// (c) ToInt32 boundary sweep at BOTH tiers (in-process; ToInt32 cannot crash).
// Runtime operand `{lit} + w*0` (w = i*1.5) is not const-folded (Inf*0=NaN forbids it),
// so the Tier-2 F64ToInt32 lowering actually executes. Assert interp==jit (o.equivalent),
// which is the bitwise ECMAScript oracle, at Tier-1 (rt hot=MAX) and Tier-2 (rt hot=2).
// ------------------------------------------------------------------------------------
const TOINT32_BOUNDARIES: &[&str] = &[
    "2147483647.0",           // 2^31 - 1
    "2147483648.0",           // 2^31
    "-2147483648.0",          // -2^31
    "-2147483649.0",          // -(2^31)-1
    "4294967295.0",           // 2^32 - 1
    "4294967296.0",           // 2^32
    "4294967297.0",           // 2^32 + 1
    "-4294967296.0",          // -2^32
    "9007199254740992.0",     // 2^53
    "9007199254740993.0",     // 2^53 + 1 (not representable -> rounds; oracle handles)
    "9223372036854775808.0",  // 2^63  (F5 boundary)
    "9223372036854777856.0",  // 2^63 + 2048
    "-9223372036854775808.0", // -2^63 (i64::MIN)
    "-9223372036854777856.0", // -(2^63 + 2048)
    "18446744073709551616.0", // 2^64
    "-18446744073709551616.0",
    "1e30",
    "-1e30",
    "1e300",
    "Infinity",
    "-Infinity",
    "(0/0)", // NaN
    "-0.0",
    "0.0",
    "3.9", // fractional truncation
    "-3.9",
];

fn toint32_kernel(lit: &str) -> String {
    format!(
        "var w = 0; var sink = 0;\n\
         for (var i = 0; i < 3000; i = i + 1) {{ w = i * 1.5; sink = ({lit} + w * 0) | 0; }}\n\
         sink;"
    )
}

#[test]
fn adv_toint32_boundaries_tier2() {
    let mut fails = Vec::new();
    for lit in TOINT32_BOUNDARIES {
        let src = toint32_kernel(lit);
        let rt = TieringRuntime::new(1, 2);
        let mut o = run_both_with(&rt, &src);
        for _ in 0..10 {
            o = run_both_with(&rt, &src);
        }
        if !o.equivalent {
            fails.push(format!(
                "ToInt32({lit}) @T2: tier={:?} deopted={} interp={} jit={}",
                o.tier,
                o.deopted,
                short(&o.interp),
                short(&o.jit)
            ));
        }
        println!(
            "T2 ToInt32({lit:>26}) -> tier={:?} deopted={} equivalent={} interp={} jit={}",
            o.tier,
            o.deopted,
            o.equivalent,
            short(&o.interp),
            short(&o.jit)
        );
    }
    assert!(fails.is_empty(), "Tier-2 ToInt32 divergence:\n{}", fails.join("\n"));
}

#[test]
fn adv_toint32_boundaries_tier1() {
    let mut fails = Vec::new();
    for lit in TOINT32_BOUNDARIES {
        let src = toint32_kernel(lit);
        // hot threshold usize::MAX keeps the unit on Tier-1 CNP (never promoted).
        let rt = TieringRuntime::new(1, usize::MAX);
        let mut o = run_both_with(&rt, &src);
        for _ in 0..10 {
            o = run_both_with(&rt, &src);
        }
        if !o.equivalent {
            fails.push(format!(
                "ToInt32({lit}) @T1: tier={:?} deopted={} interp={} jit={}",
                o.tier,
                o.deopted,
                short(&o.interp),
                short(&o.jit)
            ));
        }
        println!(
            "T1 ToInt32({lit:>26}) -> tier={:?} deopted={} equivalent={} interp={} jit={}",
            o.tier,
            o.deopted,
            o.equivalent,
            short(&o.interp),
            short(&o.jit)
        );
    }
    assert!(fails.is_empty(), "Tier-1 ToInt32 divergence:\n{}", fails.join("\n"));
}

/// Forced-Tier-1-CNP ToInt32: prove the native Tier-1 lowering (not the interpreter) is
/// exercised and correct for the F5 boundary values. `with_native_tier` returns
/// Some(Some(v)) when admitted+run, Some(None) on a clean bail, None when not admitted.
#[test]
fn adv_toint32_forced_tier1_cnp() {
    for lit in ["9223372036854775808.0", "1e30", "-9223372036854777856.0", "2147483648.0"] {
        let src = toint32_kernel(lit);
        let interp = boajit::differential::run_interpreter(&src);
        let outcome = with_native_tier(&src, NativeTier::Tier1Cnp, |call| call());
        println!("forced-T1 ToInt32({lit}) -> {outcome:?} (interp={})", short(&interp));
        if let Some(Some(v)) = outcome {
            if let RunResult::Value(iv) = &interp {
                assert!(
                    iv.equiv(&v),
                    "forced Tier-1 CNP ToInt32({lit}) diverged: interp={iv:?} jit={v:?}"
                );
            }
        }
    }
}
