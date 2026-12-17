//! Diagnostic: isolate each (op, poison, tier) in its OWN subprocess and report the
//! exact outcome (CRASH vs BAIL(None) vs VALUE(Some)). Non-asserting — pure probe to
//! localize the fail-closed signal the gen2b harness surfaced.

#![cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]

extern crate cit_js as boajit;
use boajit::differential::{with_native_tier, NativeTier};

const ENV: &str = "GEN2B_DIAG";

fn get_kernel(bad_init: &str) -> String {
    format!(
        "function readA(o) {{ var t = o.a; return t*2 + t - 1 + (t+3)*2 - (t+1); }}\n\
         var objs = [ {{a:1}}, {{a:2}}, {{a:3}}, {{a:4}} ];\n\
         var total = 0;\n\
         for (var iter = 0; iter < 8; iter = iter + 1) {{ for (var i = 0; i < 4; i = i + 1) {{ total = total + readA(objs[i]); }} }}\n\
         {bad_init}\n readA(bad);"
    )
}
fn set_kernel(bad_init: &str) -> String {
    format!(
        "function setV(o) {{ var a = 9; o.v = a*2 + a - 1; return a + 5; }}\n\
         var objs = [ {{v:1}}, {{v:2}}, {{v:3}}, {{v:4}} ];\n\
         var total = 0;\n\
         for (var iter = 0; iter < 8; iter = iter + 1) {{ for (var i = 0; i < 4; i = i + 1) {{ total = total + setV(objs[i]); }} }}\n\
         {bad_init}\n setV(bad);"
    )
}
fn arrlen_kernel(bad_init: &str) -> String {
    format!(
        "function ln(a) {{ var t = a.length; return t*2 + t - 1 + (t+3); }}\n\
         var arrs = [ [1,2], [3,4], [5,6], [7,8] ];\n\
         var total = 0;\n\
         for (var iter = 0; iter < 8; iter = iter + 1) {{ for (var i = 0; i < 4; i = i + 1) {{ total = total + ln(arrs[i]); }} }}\n\
         {bad_init}\n ln(bad);"
    )
}

fn kernel(op: &str, bad_init: &str) -> String {
    match op {
        "get" => get_kernel(bad_init),
        "set" => set_kernel(bad_init),
        "arrlen" => arrlen_kernel(bad_init),
        _ => panic!("op"),
    }
}

fn poison(name: &str) -> &'static str {
    match name {
        // null provenance variants:
        "nulllit" => "var bad = null;", // syntactic literal
        "nullret" => "function mk(){ return null; } var bad = mk();", // inlined fn return
        "nullarr" => "var pa = [null]; var bad = pa[0];", // array-element load
        "nullif" => "var bad = (1 < 2) ? null : {a:1};", // ternary/phi
        "undefrt" => "var bad;",
        "str" => "var bad = \"hi\";",
        "num" => "var bad = 7;",
        "obj" => "var bad = {a:1};",
        "empty" => "var bad = {};",
        _ => panic!("poison"),
    }
}

fn tier(name: &str) -> NativeTier {
    match name {
        "t1" => NativeTier::Tier1Cnp,
        "t2" => NativeTier::Tier2Cranelift,
        _ => panic!("tier"),
    }
}

/// Child: run one (op,poison,tier) and print the outcome, never asserting.
/// `ti == "prod"` runs the PRODUCTION adaptive tiering path (not forced).
fn run_probe(spec: &str) {
    let parts: Vec<&str> = spec.split(':').collect();
    let (op, pz, ti) = (parts[0], parts[1], parts[2]);
    let src = kernel(op, poison(pz));
    if ti == "prod" {
        use boajit::differential::{run_both_with, TieringRuntime};
        let rt = TieringRuntime::new(1, 2);
        let mut o = run_both_with(&rt, &src);
        for _ in 0..8 {
            o = run_both_with(&rt, &src);
        }
        println!(
            "PROBE {spec} => PROD(tier={:?}, deopted={}, equivalent={}, interp={:?}, jit={:?})",
            o.tier, o.deopted, o.equivalent, o.interp, o.jit
        );
        return;
    }
    let outcome = with_native_tier(&src, tier(ti), |call| call());
    match outcome {
        None => println!("PROBE {spec} => NOT_ADMITTED(None-unit)"),
        Some(None) => println!("PROBE {spec} => BAIL(None)"),
        Some(Some(v)) => println!("PROBE {spec} => VALUE({v:?})"),
    }
}

fn probe(spec: &str) -> String {
    let exe = std::env::current_exe().expect("exe");
    let out = std::process::Command::new(exe)
        .args(["--exact", "--nocapture", "diag_dispatch"])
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
    format!("NO_OUTPUT(status={:?}) stdout={stdout}", out.status)
}

#[test]
fn diag_dispatch() {
    if let Ok(spec) = std::env::var(ENV) {
        run_probe(&spec);
    }
}

#[test]
fn diag_matrix() {
    let ops = ["get", "set", "arrlen"];
    let poisons =
        ["nulllit", "nullret", "nullarr", "nullif", "undefrt", "str", "num", "obj", "empty"];
    let tiers = ["t1", "t2", "prod"];
    let mut report = String::new();
    for op in ops {
        for pz in poisons {
            for ti in tiers {
                let spec = format!("{op}:{pz}:{ti}");
                let r = probe(&spec);
                report.push_str(&format!("{spec:26} -> {r}\n"));
            }
        }
    }
    println!("\n==== GEN2B DIAG MATRIX ====\n{report}");
    // A CRASH is a fail-closed SIGSEGV; a native tier reporting `equivalent=false`
    // with `deopted=false` is a SILENT WRONG VALUE.
    let silent_divergence = report.contains("equivalent=false");
    assert!(
        !report.contains("CRASH") && !silent_divergence,
        "fail-closed VIOLATION found — CRASH (SIGSEGV) or silent native-tier divergence \
         (equivalent=false, deopted=false). See matrix above:\n{report}"
    );
}
