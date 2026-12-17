//! Four-way differential verification (`Node.js V8` == `Boa Interpreter` == `Tier-1 CNP` == `Tier-2 Cranelift`)
//! and regression tests for `lower_switch` SSA block-arg arity/fallthrough, wrapping `i32` modulo sign
//! soundness, multi-backedge rotated-loop interval ceilings, and nullable homogeneous shape provenance.

extern crate cit_js as boajit;

use std::fs;
use std::path::Path;
use std::process::Command;

use boajit::differential::{
    run_both_with, run_interpreter, with_native_tier, NativeTier, TieringRuntime,
};
use boajit::jit::hotness::JitTier;
use boajit::jit::ir::OpCode;
use boajit::jit::ir_lower::lower_script_i32;
use boajit::value::{NormValue, RunResult};

fn assert_all_tiers_native_num(src: &str, expected: f64, label: &str) {
    let interp = run_interpreter(src);
    let t1 = with_native_tier(src, NativeTier::Tier1Cnp, |call| call())
        .flatten()
        .unwrap_or_else(|| panic!("{label}: Tier-1 CNP must execute natively without deopt"));
    let t2 = with_native_tier(src, NativeTier::Tier2Cranelift, |call| call())
        .flatten()
        .unwrap_or_else(|| panic!("{label}: Tier-2 Cranelift must execute natively without deopt"));

    let expected_res = RunResult::Value(NormValue::Number(expected));
    assert!(interp.equiv(&expected_res), "{label}: interp={interp:?} != {expected_res:?}");
    assert!(
        RunResult::Value(t1.clone()).equiv(&interp),
        "{label}: Tier-1={t1:?} != interp={interp:?}"
    );
    assert!(
        RunResult::Value(t2.clone()).equiv(&interp),
        "{label}: Tier-2={t2:?} != interp={interp:?}"
    );
}

#[test]
fn test_switch_default_fallthrough_and_side_effects_native_tier2() {
    let fuzzer_repro = "\
        var x = 13; var y = 10; var acc = 0; \
        for (var i = 0; i < 6; i = i + 1) { \
            var u = ((x + i) >>> 1) | 0; \
            var v = (u ^ (y << (i & 3))) % 16; \
            switch (i & 3) { \
                case 0: acc = acc + v; break; \
                case 1: acc = acc - v; break; \
                default: acc = acc + (v * 2); break; \
            } \
        } \
        acc;";
    assert_all_tiers_native_num(fuzzer_repro, 44.0, "fuzzer_switch_default_repro");

    let fallthrough_src = "\
        var acc = 0; \
        for (var i = 0; i < 5; i = i + 1) { \
            switch (i) { \
                case 0: acc = acc + 10; \
                case 1: acc = acc + 5; break; \
                default: acc = acc + 100; \
                case 3: acc = acc + 1; break; \
            } \
        } \
        acc;";
    // i=0 -> +10+5=15; i=1 -> +5=20; i=2 (default->case 3) -> +100+1=121; i=3 -> +1=122; i=4 -> +100+1=223
    assert_all_tiers_native_num(fallthrough_src, 223.0, "switch_fallthrough_mutations");

    let side_effect_cases = "\
        var x = 0; var st = { y: 10 }; var acc = 0; \
        function bumpY(o, d, tag) { o.y = o.y + d; return tag; } \
        for (var i = 0; i < 4; i = i + 1) { \
            switch (x) { \
                case bumpY(st, 1, 0): acc = acc + st.y; break; \
                case bumpY(st, 2, 2): acc = acc + st.y * 2; break; \
                default: acc = acc + st.y * 3; break; \
            } \
            x = x + 1; \
        } \
        acc + st.y * 100;";
    let rt = TieringRuntime::new(1, 2);
    for _ in 0..4 {
        let out = run_both_with(&rt, side_effect_cases);
        assert!(out.equivalent, "side_effect_cases mismatch: {out:?}");
        assert!(!out.deopted, "side_effect_cases must not deopt: {out:?}");
    }
}

#[test]
fn test_wrapping_add_sub_modulo_sign_and_reciprocal_boundaries() {
    // Regression test for wrapping AddI32 / SubI32 feeding `% c`:
    // `(0x7fffffff + 1) | 0` wraps to `-2147483648`, so `% 5` MUST be `-3` (not unsigned `+3`).
    assert_all_tiers_native_num(
        "var x = 0x7fffffff; ((x + 1) | 0) % 5;",
        -3.0,
        "wrapping_add_int_min_mod_5",
    );
    assert_all_tiers_native_num(
        "var h = -2147483648; if (h < 0) { h = (0 - h) | 0; } h % 5;",
        -3.0,
        "wrapping_neg_int_min_mod_5",
    );
    // Negative zero preservation: `(-6) % 3` produces `-0.0`.
    assert_all_tiers_native_num("var a = -6; a % 3;", -0.0, "neg_zero_mod");

    // Sweep positive non-power-of-two divisors across exact 64-bit reciprocal & [0, 2*d) boundaries.
    for d in [3_i64, 5, 7, 13, 25, 30, 97, 255, 65521] {
        let src = format!(
            "var vals = [0, 1, {dm1}, {d}, {dp1}, {two_dm1}, {two_d}, 2147483646, 2147483647]; \
             var s = 0; \
             for (var i = 0; i < 9; i = i + 1) {{ \
                 var v = vals[i]; \
                 if (v >= 0) {{ s = s + (v % {d}); }} \
             }} \
             s;",
            dm1 = d - 1,
            dp1 = d + 1,
            two_dm1 = 2 * d - 1,
            two_d = 2 * d,
        );
        let rt = TieringRuntime::new(1, 2);
        let _ = run_both_with(&rt, &src);
        let out = run_both_with(&rt, &src);
        assert!(out.equivalent, "modulo boundary sweep failed for d={d}: {out:?}");
        assert_eq!(out.tier, JitTier::Tier2Optimized, "d={d} must reach Tier2Optimized");
        assert!(!out.deopted, "d={d} must not deopt");
    }
}

#[test]
fn test_rotated_loop_overflow_elision_and_nullable_shape_fail_closed() {
    let src = "\
        var arr = [101, 32, 101, 65, 101, 99, 101, 10]; \
        var count = 0; \
        for (var i = 0; i < 8; i = i + 1) { \
            if (arr[i] === 101) { count = count + 1; } \
        } \
        count;";
    let mut lowered = lower_script_i32(src).expect("lower conditional count loop");
    boajit::jit::opt::optimize_function(&mut lowered.func);
    let cache = boajit::jit::proof_cache::ProofCache::new();
    boajit::jit::verifier::discharge_overflow_obligations(&mut lowered.func, &cache);
    boajit::jit::verifier::discharge_bounds_obligations(&mut lowered.func, &cache);

    let unproven_ovf = lowered
        .func
        .blocks()
        .iter()
        .flat_map(|b| b.insts().iter())
        .filter(|&&iv| {
            lowered.func.node(iv).is_some_and(|n| {
                matches!(n.op, OpCode::AddI32Ovf | OpCode::SubI32Ovf | OpCode::MulI32Ovf)
                    && !lowered.func.is_overflow_proven(iv)
            })
        })
        .count();
    assert_eq!(
        unproven_ovf, 0,
        "all AddI32Ovf ops in bounded conditional-count rotated loop must be proven overflow-free"
    );

    // Nullable homogeneous array must still fail closed cleanly (TypeError via deopt) when null is dereferenced.
    let null_deref_src = "\
        var buckets = [{ k: 10 }, null]; \
        var s = 0; \
        for (var i = 0; i < 2; i = i + 1) { s = s + buckets[i].k; } \
        s;";
    let rt = TieringRuntime::new(1, 2);
    for _ in 0..4 {
        let out = run_both_with(&rt, null_deref_src);
        assert!(
            out.equivalent,
            "nullable array null deref must match interpreter TypeError: {out:?}"
        );
        assert!(matches!(out.interp, RunResult::Throw(_)));
    }
}

const V8_SCRIPT_DELIM: &str = "\n===BOAJIT_V8_SCRIPT_DELIM===\n";

fn eval_batch_in_v8(scripts: &[String]) -> Option<Vec<String>> {
    let payload = scripts.join(V8_SCRIPT_DELIM);
    let driver = r#"
        const fs = require('fs');
        const scripts = fs.readFileSync(0, 'utf8').split('\n===BOAJIT_V8_SCRIPT_DELIM===\n');
        const out = scripts.map((src) => {
            try {
                const v = (0, eval)(src);
                if (v === undefined) return "Undefined";
                if (v === null) return "Null";
                if (typeof v === "boolean") return v ? "Bool:true" : "Bool:false";
                if (typeof v === "number") {
                    if (Number.isNaN(v)) return "Number:NaN";
                    if (Object.is(v, -0)) return "Number:-0.0";
                    return "Number:" + v.toString();
                }
                if (typeof v === "string") return "String:" + JSON.stringify(v);
                if (v && typeof v.then === "function") return "Promise";
                return "Object";
            } catch (e) {
                return "Throw:" + (e && e.name ? e.name : "Error");
            }
        });
        process.stdout.write(out.join('\n'));
    "#;
    let mut child = Command::new("node")
        .arg("-e")
        .arg(driver)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .ok()?;
    if let Some(mut stdin) = child.stdin.take() {
        use std::io::Write;
        let _ = stdin.write_all(payload.as_bytes());
    }
    let output = child.wait_with_output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?;
    Some(text.split('\n').map(ToString::to_string).collect())
}

fn norm_matches_v8_tag(res: &RunResult, v8_tag: &str) -> bool {
    match res {
        RunResult::Value(NormValue::Undefined) => v8_tag == "Undefined",
        RunResult::Value(NormValue::Null) => v8_tag == "Null",
        RunResult::Value(NormValue::Bool(b)) => {
            v8_tag == (if *b { "Bool:true" } else { "Bool:false" })
        }
        RunResult::Value(NormValue::Number(n)) => {
            if n.is_nan() {
                v8_tag == "Number:NaN"
            } else if *n == 0.0 && n.is_sign_negative() {
                v8_tag == "Number:-0.0"
            } else if let Some(rest) = v8_tag.strip_prefix("Number:") {
                rest.parse::<f64>().is_ok_and(|vn| {
                    (n - vn).abs() <= 1e-9 * n.abs().max(1.0)
                        && n.is_sign_negative() == vn.is_sign_negative()
                })
            } else {
                false
            }
        }
        RunResult::Value(NormValue::Str(s)) => {
            v8_tag.strip_prefix("String:") == Some(&format!("{s:?}"))
        }
        RunResult::Value(NormValue::Object(o)) => {
            if o.starts_with("Promise") {
                v8_tag == "Promise"
            } else {
                v8_tag == "Object"
            }
        }
        RunResult::Value(NormValue::BigInt(_) | NormValue::Symbol(_)) => true,
        RunResult::Throw(_) => v8_tag.starts_with("Throw:"),
    }
}

fn build_four_way_corpus() -> Vec<(String, String)> {
    let mut corpus = Vec::new();
    let suite_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("benches/js_suite");
    let mut entries: Vec<_> = fs::read_dir(&suite_dir)
        .expect("read benches/js_suite")
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().is_some_and(|ext| ext == "js"))
        .collect();
    entries.sort();
    for path in entries {
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        let src = fs::read_to_string(&path).expect("read benchmark file");
        corpus.push((name, src));
    }

    let mut state: u64 = 0x517C_C1B7_2722_0A95;
    let mut next_u64 = || -> u64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    for idx in 0..80 {
        let a = ((next_u64() % 50) as i64) - 20;
        let b = ((next_u64() % 40) as i64) + 2;
        let m = ((next_u64() % 29) as i64) + 3;
        let n = ((next_u64() % 18) as i64) + 4;
        let script = match idx % 4 {
            0 => format!(
                "var arr = [{a}, {b}, {m}, {n}, 0, -5]; var s = 0; \
                 for (var i = 0; i < {n}; i = i + 1) {{ \
                     var k = i % 6; \
                     arr[k] = ((arr[k] + i * 3) % {m}); \
                     if (arr[k] >= 0) {{ s = s + arr[k]; }} else {{ s = s - arr[k]; }} \
                 }} s;"
            ),
            1 => format!(
                "function step(o, d) {{ o.v = (o.v + d) % {m}; return o.v; }} \
                 var box = {{ v: {b} }}; var acc = 0; \
                 for (var i = 0; i < {n}; i = i + 1) {{ acc = acc + step(box, i + 1); }} acc;"
            ),
            2 => format!(
                "var acc = 0; \
                 for (var i = 0; i < {n}; i = i + 1) {{ \
                     switch (i % 4) {{ \
                         case 0: acc = acc + ({a} % {m}); \
                         case 1: acc = acc + {b}; break; \
                         case 2: acc = acc - i; break; \
                         default: acc = acc + (i * 2); break; \
                     }} \
                 }} acc;"
            ),
            _ => format!(
                "var fa = new Float64Array(6); \
                 for (var i = 0; i < 6; i = i + 1) {{ fa[i] = ({a} * 0.5) + i * 1.25; }} \
                 var sum = 0.0; \
                 for (var j = 0; j < 6; j = j + 1) {{ sum = sum + fa[j]; }} sum;"
            ),
        };
        corpus.push((format!("gen_{idx}"), script));
    }
    corpus
}

#[test]
fn test_four_way_differential_v8_interp_tier1_tier2_suite() {
    let corpus = build_four_way_corpus();
    let scripts: Vec<String> = corpus.iter().map(|(_, s)| s.clone()).collect();
    let v8_results = eval_batch_in_v8(&scripts).expect("Node.js V8 batch evaluation must succeed");
    assert_eq!(v8_results.len(), corpus.len());

    let mut bench_tier2_native_count = 0usize;
    let mut gen_tier2_native_count = 0usize;
    for ((name, src), v8_tag) in corpus.iter().zip(v8_results.iter()) {
        let rt = TieringRuntime::new(1, 2);
        let t1_out = run_both_with(&rt, src);
        assert!(t1_out.equivalent, "[{name}] Tier-1 vs Boa mismatch: {t1_out:?}");

        let t2_out = run_both_with(&rt, src);
        assert!(t2_out.equivalent, "[{name}] Tier-2 vs Boa mismatch: {t2_out:?}");
        assert!(
            norm_matches_v8_tag(&t2_out.jit, v8_tag),
            "[{name}] BoaJIT ({:?}) vs V8 ({v8_tag}) mismatch!\nSrc:\n{src}",
            t2_out.jit
        );
        if t2_out.tier == JitTier::Tier2Optimized && !t2_out.deopted {
            if name.ends_with(".js") {
                bench_tier2_native_count += 1;
            } else {
                gen_tier2_native_count += 1;
            }
        }
    }
    assert_eq!(
        bench_tier2_native_count, 20,
        "all 20/20 benchmark scripts must execute natively on Tier2Optimized with 0 deopts"
    );
    assert!(
        gen_tier2_native_count >= 25,
        "expected substantial Tier2Optimized native coverage on generated 4-way corpus, got {gen_tier2_native_count}/80"
    );
}
