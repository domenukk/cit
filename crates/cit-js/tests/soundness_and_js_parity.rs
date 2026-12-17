//! Red-Before-Green regression suite for silent-miscompile fixes, verifier
//! feature-flag decoupling, CLI diff warmup, and bit-exact native `Math.*` builtins.

#![cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]

use cit_js::differential::run_interpreter;
use cit_js::jit::hotness::JitTier;
use cit_js::jit::ir::OpCode;
use cit_js::jit::ir_lower::lower_script_i32;
use cit_js::jit::proof_cache::ProofCache;
use cit_js::jit::tiering::TieringRuntime;
use cit_js::jit::verifier::{
    discharge_all_obligations, discharge_bounds_obligations, discharge_overflow_obligations,
};
use cit_js::value::{NormValue, RunResult};

fn assert_both_tiers_match_boa(label: &str, src: &str) -> RunResult {
    let expected = run_interpreter(src);

    let rt_t1 = TieringRuntime::new(1, 1_000).with_shared_cache(false);
    let (r1, _, _) = rt_t1.run(src);
    assert!(
        r1.equiv(&expected),
        "[{label}] Tier-1 diverged from Boa:\nsrc={src}\ninterp={expected:?}\ntier1={r1:?}"
    );

    let rt_t2 = TieringRuntime::new(1, 2).with_shared_cache(false);
    let _ = rt_t2.run(src);
    let (r2, _, _) = rt_t2.run(src);
    assert!(
        r2.equiv(&expected),
        "[{label}] Tier-2 diverged from Boa:\nsrc={src}\ninterp={expected:?}\ntier2={r2:?}"
    );
    expected
}

fn assert_results_bit_exact(label: &str, got: &RunResult, expected: &RunResult) {
    match (got, expected) {
        (RunResult::Value(NormValue::Number(g)), RunResult::Value(NormValue::Number(e))) => {
            if e.is_nan() {
                assert!(g.is_nan(), "[{label}] expected NaN, got {g:?}");
            } else {
                assert_eq!(
                    g.to_bits(),
                    e.to_bits(),
                    "[{label}] IEEE-754 bit mismatch (including -0.0): got {g:?} (0x{:016x}), expected {e:?} (0x{:016x})",
                    g.to_bits(),
                    e.to_bits()
                );
            }
        }
        _ => assert!(got.equiv(expected), "[{label}] mismatch: got {got:?}, expected {expected:?}"),
    }
}

fn assert_tier2_native_and_exact(label: &str, src: &str) -> RunResult {
    let expected = run_interpreter(src);

    let rt_t1 = TieringRuntime::new(1, 1_000).with_shared_cache(false);
    let (r1, _, _) = rt_t1.run(src);
    assert_results_bit_exact(&format!("{label}/tier1"), &r1, &expected);

    let rt = TieringRuntime::new(1, 2).with_shared_cache(false);
    let _ = rt.run(src);
    let (res, deopted, tier) = rt.run(src);
    assert!(!deopted, "[{label}] unexpected Tier-2 deopt on:\n{src}");
    assert_eq!(tier, JitTier::Tier2Optimized, "[{label}] expected Tier2Optimized on:\n{src}");
    assert_results_bit_exact(&format!("{label}/tier2"), &res, &expected);
    res
}

fn assert_num_bits(label: &str, res: &RunResult, expected: f64) {
    match res {
        RunResult::Value(NormValue::Number(got)) => {
            if expected.is_nan() {
                assert!(got.is_nan(), "[{label}] expected NaN, got {got:?}");
            } else {
                assert_eq!(
                    got.to_bits(),
                    expected.to_bits(),
                    "[{label}] bit mismatch: got {got:?} (0x{:016x}), expected {expected:?} (0x{:016x})",
                    got.to_bits(),
                    expected.to_bits()
                );
            }
        }
        other => panic!("[{label}] expected numeric result {expected:?}, got {other:?}"),
    }
}

#[test]
fn uint8_and_uint16_store_raw_truncation_tier1_and_tier2() {
    let cases: &[(&str, &str, f64)] = &[
        ("u8_300", "const a = new Uint8Array(4); a[0] = 300; a[0]", 44.0),
        ("u8_neg1", "const a = new Uint8Array(4); a[0] = -1; a[0]", 255.0),
        ("u8_256", "const a = new Uint8Array(4); a[0] = 256; a[0]", 0.0),
        (
            "u8_multi",
            "const a = new Uint8Array(4); a[0] = 300; a[1] = -1; a[2] = 256; a[0] * 10000 + a[1] * 10 + a[2]",
            442_550.0,
        ),
        (
            "u8_loop_accum",
            "const a = new Uint8Array(4); for (let i = 0; i < 6; i++) { a[0] = a[0] + 100; } a[0]",
            88.0,
        ),
        (
            "u8_dyn_index",
            "const a = new Uint8Array(8); for (let i = 0; i < 8; i++) { a[i] = i * 100 - 1; } a[0] + a[3] + a[7]",
            255.0 + 43.0 + 187.0,
        ),
        ("u16_70000", "const a = new Uint16Array(4); a[0] = 70000; a[0]", 4464.0),
        ("u16_neg1", "const a = new Uint16Array(4); a[0] = -1; a[0]", 65535.0),
        ("u16_65536", "const a = new Uint16Array(4); a[0] = 65536; a[0]", 0.0),
        (
            "u16_loop_accum",
            "const a = new Uint16Array(4); for (let i = 0; i < 5; i++) { a[0] = a[0] + 20000; } a[0]",
            34464.0,
        ),
    ];
    for &(label, src, expected) in cases {
        let res = assert_both_tiers_match_boa(label, src);
        assert_num_bits(label, &res, expected);
    }
}

#[test]
fn array_filter_length_indexing_and_chained_hoc_parity() {
    let cases: &[(&str, &str)] = &[
        ("filter_len_partial", "[1, 2, 3, 4].filter(x => x > 2).length"),
        ("filter_reduce_partial", "[1, 2, 3, 4].filter(x => x > 2).reduce((a, x) => a * x, 1)"),
        ("filter_len_empty", "[1, 2, 3, 4].filter(x => x > 10).length"),
        ("filter_reduce_empty", "[1, 2, 3, 4].filter(x => x > 10).reduce((a, x) => a * x, 7)"),
        ("filter_len_all", "[1, 2, 3, 4].filter(x => x > 0).length"),
        ("filter_reduce_all", "[1, 2, 3, 4].filter(x => x > 0).reduce((a, x) => a * x, 1)"),
        ("filter_index_in_bounds_0", "[1, 2, 3, 4].filter(x => x > 2)[0]"),
        ("filter_index_in_bounds_1", "[1, 2, 3, 4].filter(x => x > 2)[1]"),
        ("filter_index_oob_past_filtered", "[1, 2, 3, 4].filter(x => x > 2)[2]"),
        ("filter_index_oob_empty", "[1, 2, 3, 4].filter(x => x > 10)[0]"),
        (
            "filter_chained_filter_reduce",
            "[1, 2, 3, 4, 5].filter(x => x > 1).filter(x => x < 5).reduce((a, x) => a * 10 + x, 0)",
        ),
        (
            "filter_chained_map_reduce",
            "[1, 2, 3, 4].filter(x => x > 2).map(x => x * 10).reduce((a, x) => a + x, 0)",
        ),
        (
            "filter_chained_foreach",
            "let s = 0; [1, 2, 3, 4].filter(x => x > 2).forEach(x => { s = s * 10 + x; }); s",
        ),
        ("filter_f64_nan_negzero", "[0.0, NaN, -0.0, 1.5, 2.5].filter(x => x).length"),
    ];
    for &(label, src) in cases {
        let _ = assert_both_tiers_match_boa(label, src);
    }
}

#[test]
fn switch_uses_strict_equality_without_bool_number_coercion() {
    let cases: &[(&str, &str)] = &[
        ("switch_num_vs_true", "function f(x){ switch(x){ case true: return 99; default: return 0; } } f(1)"),
        ("switch_true_vs_num", "function f(x){ switch(x){ case 1: return 99; default: return 0; } } f(true)"),
        ("switch_zero_vs_false", "function f(x){ switch(x){ case false: return 99; default: return 0; } } f(0)"),
        ("switch_false_vs_zero", "function f(x){ switch(x){ case 0: return 99; default: return 0; } } f(false)"),
        (
            "switch_bool_vs_bool",
            "function f(x){ switch(x){ case true: return 11; case false: return 22; default: return 0; } } f(true) * 100 + f(false)",
        ),
        ("switch_zero_vs_neg_zero", "function f(x){ switch(x){ case -0: return 7; default: return 0; } } f(0)"),
        ("switch_nan_never_matches", "function f(x){ switch(x){ case NaN: return 99; default: return 5; } } f(NaN)"),
    ];
    for &(label, src) in cases {
        let _ = assert_both_tiers_match_boa(label, src);
    }
}

#[test]
fn string_length_utf16_and_uncapped_concat_parity() {
    let seventy_a = format!("(\"{}\" + \"{}\").length", "a".repeat(35), "b".repeat(35));
    let long_over_cap = format!("(\"{}\" + \"{}\").length", "x".repeat(3000), "y".repeat(2500));
    let cases: &[(&str, &str, f64)] = &[
        ("emoji_concat_len", r#"("😀" + "😀").length"#, 4.0),
        ("emoji_literal_len", r#""😀".length"#, 2.0),
        ("mixed_utf16_len", r#"("é" + "😀" + "a").length"#, 4.0),
        ("seventy_char_concat_len", &seventy_a, 70.0),
        ("long_over_cap_concat_len", &long_over_cap, 5500.0),
    ];
    for &(label, src, expected) in cases {
        let res = assert_both_tiers_match_boa(label, src);
        assert_num_bits(label, &res, expected);
    }
}

#[test]
fn reassigned_string_in_branches_and_loops_never_folds_stale_rope() {
    let cases: &[(&str, &str)] = &[
        (
            "if_reassign_taken",
            r#"function f(c){ let s = "a"; if (c > 0) { s = "b"; } return s === "a"; } f(1)"#,
        ),
        (
            "if_reassign_not_taken",
            r#"function f(c){ let s = "a"; if (c > 0) { s = "b"; } return s === "a"; } f(0)"#,
        ),
        (
            "if_reassign_match_new",
            r#"function f(c){ let s = "a"; if (c > 0) { s = "b"; } return s === "b"; } f(1)"#,
        ),
        (
            "if_else_early_return",
            r#"function f(c){ let s = "a"; if (c > 0) { s = "b"; } else { return false; } return s === "a"; } f(1)"#,
        ),
        (
            "if_reassign_concat",
            r#"function f(c){ let s = "a"; if (c > 0) { s = "b" + "c"; } return s === "bc"; } f(1)"#,
        ),
        (
            "loop_concat_eq",
            r#"let s = ""; for (let i = 0; i < 4; i++) { s = s + "xy"; } s === "xyxyxyxy""#,
        ),
        (
            "loop_reassign_eq",
            r#"let s = "a"; for (let i = 0; i < 3; i++) { if (i === 2) s = "b"; } s === "a""#,
        ),
        ("switch_reassign_eq", r#"let s = "a"; switch (1) { case 1: s = "b"; break; } s === "a""#),
    ];
    for &(label, src) in cases {
        let _ = assert_both_tiers_match_boa(label, src);
    }
}

#[test]
fn class_constructor_and_instance_fields_never_skip_or_alias_proto() {
    let cases: &[(&str, &str)] = &[
        ("class_ctor_arg", "class C { constructor(x) { this.x = x; } } new C(42).x"),
        ("class_ctor_compute", "class C { constructor(x) { this.x = x * 2; } } new C(21).x"),
        (
            "class_instance_field_isolated",
            "class F { x = 1; } const a = new F(); const b = new F(); a.x = 9; b.x",
        ),
        ("class_instance_field_not_on_proto", "class F { x = 1; } F.prototype.x === undefined"),
        ("class_instance_field_lazy_init", "let n = 0; class F { x = ++n; } n"),
        (
            "class_extends_super_ctor",
            "class Base { constructor(v) { this.v = v + 10; } } class Sub extends Base {} new Sub(5).v",
        ),
        (
            "class_new_arg_side_effect",
            "let calls = 0; function bump() { calls = calls + 1; return calls; } class Empty {} new Empty(bump()); calls",
        ),
    ];
    for &(label, src) in cases {
        let _ = assert_both_tiers_match_boa(label, src);
    }
}

#[test]
fn verifier_discharges_interval_proofs_with_and_without_smt() {
    let loop_src = r#"
        var a = [10, 20, 30, 40];
        var s = 0;
        for (var i = 0; i < 4; i = i + 1) {
            s = s + a[i];
        }
        s
    "#;
    let mut lowered = lower_script_i32(loop_src).expect("loop lowers");
    cit_js::jit::opt::optimize_function(&mut lowered.func);
    let cache = ProofCache::new();
    discharge_all_obligations(&mut lowered.func, &cache);

    let mut saw_proven_load = false;
    let mut saw_proven_ovf = false;
    for blk in lowered.func.blocks() {
        for &iv in blk.insts() {
            if let Some(n) = lowered.func.node(iv) {
                if n.op == OpCode::Load && lowered.func.is_bounds_proven(iv) {
                    saw_proven_load = true;
                }
                if matches!(n.op, OpCode::AddI32Ovf | OpCode::SubI32Ovf | OpCode::MulI32Ovf)
                    && lowered.func.is_overflow_proven(iv)
                {
                    saw_proven_ovf = true;
                }
            }
        }
    }
    assert!(saw_proven_load, "interval verifier must prove in-bounds Load even without smt");
    assert!(saw_proven_ovf, "interval verifier must prove safe loop AddI32Ovf even without smt");

    let mut ovf = lower_script_i32("2147483647 + 1").expect("ovf lowers");
    discharge_overflow_obligations(&mut ovf.func, &cache);
    assert!(!ovf.func.is_overflow_proven(ovf.ret), "overflowing add must remain guarded");

    let mut oob = lower_script_i32("[10, 20, 30][100]").expect("oob lowers");
    discharge_bounds_obligations(&mut oob.func, &cache);
    assert!(!oob.func.is_bounds_proven(oob.ret), "OOB load must remain guarded");
}

#[test]
fn cli_diff_warms_to_tier2() {
    let dir = std::env::temp_dir();
    let script_path = dir.join(format!("cit_js_diff_warmup_{}.js", std::process::id()));
    std::fs::write(&script_path, "let s = 0; for (let i = 0; i < 10; i++) s += i; s")
        .expect("write temp script");

    let output = std::process::Command::new(env!("CARGO_BIN_EXE_cit-js"))
        .arg("diff")
        .arg(&script_path)
        .output()
        .expect("spawn cit-js diff");
    let _ = std::fs::remove_file(&script_path);

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "cit-js diff failed:\nstdout={stdout}\nstderr={stderr}");
    assert!(
        stdout.contains("tier=Tier2Optimized"),
        "cit-js diff must warm to Tier2Optimized, got:\n{stdout}"
    );
    assert!(
        stdout.contains("equivalent=true"),
        "cit-js diff must report equivalent=true:\n{stdout}"
    );
}

#[test]
fn math_rounding_builtins_bit_exact_and_native() {
    let vals: &[&str] = &[
        "0",
        "-0",
        "NaN",
        "Infinity",
        "-Infinity",
        "0.5",
        "-0.5",
        "0.49999999999999994",
        "-0.49999999999999994",
        "0.5000000000000001",
        "-0.5000000000000001",
        "1.5",
        "-1.5",
        "2.5",
        "-2.5",
        "4503599627370495.5",
        "-4503599627370495.5",
        "4503599627370496",
        "-4503599627370496",
        "4503599627370497",
        "-4503599627370497",
        "5e-324",
        "-5e-324",
        "1e20",
        "-1e20",
    ];
    for method in ["floor", "ceil", "round", "trunc"] {
        for &v in vals {
            let src = format!("let x = {v}; Math.{method}(x)");
            let _ = assert_tier2_native_and_exact(&format!("Math.{method}({v})"), &src);
        }
        let no_arg = format!("Math.{method}()");
        let _ = assert_tier2_native_and_exact(&format!("Math.{method}()"), &no_arg);
        let int_arg = format!("let s = 0; for (let i = -3; i <= 3; i++) s += Math.{method}(i); s");
        let _ = assert_tier2_native_and_exact(&format!("Math.{method}(i32)"), &int_arg);
    }
}

#[test]
fn math_min_max_two_arg_bit_exact_and_native() {
    let pairs: &[(&str, &str)] = &[
        ("0", "-0"),
        ("-0", "0"),
        ("-0", "-0"),
        ("0", "0"),
        ("NaN", "1"),
        ("1", "NaN"),
        ("NaN", "-Infinity"),
        ("NaN", "Infinity"),
        ("-Infinity", "Infinity"),
        ("3.5", "-2.5"),
        ("-2.5", "3.5"),
        ("5", "5"),
    ];
    for method in ["min", "max"] {
        for &(a, b) in pairs {
            let src = format!("let x = {a}; let y = {b}; Math.{method}(x, y)");
            let _ = assert_tier2_native_and_exact(&format!("Math.{method}({a},{b})"), &src);
        }
        let zero_arg = format!("Math.{method}()");
        let _ = assert_tier2_native_and_exact(&format!("Math.{method}()"), &zero_arg);
        let one_arg = format!("let x = -0; Math.{method}(x)");
        let _ = assert_tier2_native_and_exact(&format!("Math.{method}(1arg)"), &one_arg);
        let i32_loop =
            format!("let acc = 0; for (let i = -5; i <= 5; i++) acc += Math.{method}(i, 2); acc");
        let _ = assert_tier2_native_and_exact(&format!("Math.{method}(i32)"), &i32_loop);
    }
}

#[test]
fn new_array_edge_cases_parity() {
    let cases: &[(&str, &str)] = &[
        ("new_array_empty", "new Array().length"),
        ("new_array_zero", "new Array(0).length"),
        ("new_array_hole_undef_eq", "new Array(3)[0] === undefined"),
        ("new_array_hole_raw_undef", "let a = new Array(4); a[0]"),
        ("new_array_partial_hole_undef", "let a = new Array(4); a[0] = 7; a[1]"),
        ("new_array_hole_compound_nan", "let a = new Array(4); a[0] += 1; a[0]"),
        ("new_array_hole_map_skips", "new Array(3).map(x => 1)[0] === undefined"),
        ("new_array_hole_foreach_skips", "let c = 0; new Array(3).forEach(() => { c++; }); c"),
        ("new_array_len_3", "new Array(3).length"),
        ("new_array_neg_range_err", "new Array(-1)"),
        ("new_array_dyn_neg_range_err", "function f(n) { return new Array(n).length; } f(-1)"),
        ("new_array_dyn_huge_len", "function f(n) { return new Array(n).length; } f(20000)"),
        ("new_array_frac_range_err", "new Array(1.5)"),
        ("new_array_multi_arg", "const a = new Array(10, 20, 30); a[0] + a[1] + a[2]"),
    ];
    for &(label, src) in cases {
        let _ = assert_both_tiers_match_boa(label, src);
    }

    let native_basics: &[(&str, &str, f64)] = &[
        ("new_array_const_write_read", "let a = new Array(4); a[0] = 7; a[0]", 7.0),
        ("new_array_const_len", "let a = new Array(3); a.length", 3.0),
        (
            "new_array_dyn_write_read",
            "function mk(n) { var a = new Array(n); a[0] = 9; return a.length + a[0]; } mk(5)",
            14.0,
        ),
    ];
    for &(label, src, expected) in native_basics {
        let res = assert_tier2_native_and_exact(label, src);
        assert_num_bits(label, &res, expected);
    }
}

#[test]
fn new_array_sieve_and_fannkuch_native_tier2() {
    let sieve_src = r"
        function sieve(n) {
            var flags = new Array(n + 1);
            for (var i = 0; i <= n; i++) flags[i] = 1;
            for (var p = 2; p * p <= n; p++) {
                if (flags[p]) {
                    for (var k = p * p; k <= n; k += p) flags[k] = 0;
                }
            }
            var count = 0;
            for (var i = 2; i <= n; i++) if (flags[i]) count++;
            return count;
        }
        sieve(1000)
    ";
    let sieve_res = assert_tier2_native_and_exact("sieve_primes_1000", sieve_src);
    assert_num_bits("sieve_primes_1000", &sieve_res, 168.0);

    let fannkuch_src = r"
        function fannkuch(n) {
            var p = new Array(n);
            var q = new Array(n);
            var s = new Array(n);
            for (var i = 0; i < n; i++) {
                p[i] = i;
                q[i] = i;
                s[i] = i;
            }
            var sign = 1;
            var maxflips = 0;
            var sum = 0;
            var m = n - 1;
            while (true) {
                var q0 = p[0];
                if (q0 !== 0) {
                    for (var i = 1; i < n; i++) q[i] = p[i];
                    var flips = 1;
                    while (true) {
                        var qq = q[q0];
                        if (qq === 0) {
                            sum += sign * flips;
                            if (flips > maxflips) maxflips = flips;
                            break;
                        }
                        q[q0] = q0;
                        if (q0 >= 3) {
                            var i = 1;
                            var j = q0 - 1;
                            while (i < j) {
                                var t = q[i];
                                q[i] = q[j];
                                q[j] = t;
                                i++;
                                j--;
                            }
                        }
                        q0 = qq;
                        flips++;
                    }
                }
                if (sign === 1) {
                    var t = p[1];
                    p[1] = p[0];
                    p[0] = t;
                    sign = -1;
                } else {
                    var t = p[1];
                    p[1] = p[2];
                    p[2] = t;
                    sign = 1;
                    var done = 0;
                    for (var i = 2; i < n; i++) {
                        var sx = s[i];
                        if (sx !== 0) {
                            s[i] = sx - 1;
                            break;
                        }
                        if (i === m) {
                            done = 1;
                            break;
                        }
                        s[i] = i;
                        var t2 = p[0];
                        for (var j = 0; j <= i; j++) p[j] = p[j + 1];
                        p[i + 1] = t2;
                    }
                    if (done !== 0) return sum * 100 + maxflips;
                }
            }
        }
        fannkuch(7)
    ";
    let fk_res = assert_tier2_native_and_exact("fannkuch_redux_7", fannkuch_src);
    assert_num_bits("fannkuch_redux_7", &fk_res, 22_816.0);
}

#[test]
fn i32x4_simd_sum_reduction_bit_exact_parity() {
    const LENGTHS: &[usize] = &[0, 1, 3, 4, 5, 7, 8, 15, 16, 17, 257];
    for &len in LENGTHS {
        let sum_src = format!(
            r"
            function sum_arr(a, n) {{
                var acc = 7;
                for (var i = 0; i < n; i++) {{
                    acc = (acc + a[i]) | 0;
                }}
                return acc;
            }}
            var a = new Int32Array({len});
            for (var i = 0; i < {len}; i++) {{
                a[i] = ((i & 3) === 0) ? (2147483640 - i) : (((i & 1) === 0) ? (-1000000000 - i) : ((i * 13 - 50) | 0));
            }}
            sum_arr(a, {len})
            "
        );
        let _ = assert_tier2_native_and_exact(&format!("i32x4_sum_len_{len}"), &sum_src);

        let dot_src = format!(
            r"
            function dot(a, b, n) {{
                var acc = -19;
                for (var i = 0; i < n; i++) {{
                    acc = (acc + ((a[i] * b[i]) | 0)) | 0;
                }}
                return acc;
            }}
            var a = new Int32Array({len});
            var b = new Int32Array({len});
            for (var i = 0; i < {len}; i++) {{
                a[i] = (i * 17 - 123) | 0;
                b[i] = ((i & 1) === 0) ? (i + 3) : (-20000000 - i);
            }}
            dot(a, b, {len})
            "
        );
        let _ = assert_tier2_native_and_exact(&format!("i32x4_dot_len_{len}"), &dot_src);

        let xor_src = format!(
            r"
            function xor_sum(a, n, mask) {{
                var acc = 0;
                for (var i = 0; i < n; i++) {{
                    acc = (acc + (a[i] ^ mask)) | 0;
                }}
                return acc;
            }}
            var a = new Int32Array({len});
            for (var i = 0; i < {len}; i++) {{
                a[i] = (i * 97 - 500) | 0;
            }}
            xor_sum(a, {len}, 0x5a5a5a5a | 0)
            "
        );
        let _ = assert_tier2_native_and_exact(&format!("i32x4_xor_len_{len}"), &xor_src);
    }

    // Wraparound stress with explicit i32::MAX / i32::MIN extremes + non-zero start index.
    let wrap_src = r"
        function sum_slice(a, start, end) {
            var acc = 2147483647;
            for (var i = start; i < end; i++) {
                acc = (acc + a[i]) | 0;
            }
            return acc;
        }
        var a = new Int32Array(21);
        for (var i = 0; i < 21; i++) {
            a[i] = ((i & 3) === 0) ? 2147483647 : (((i & 3) === 1) ? -2147483648 : (((i & 3) === 2) ? 1 : -2));
        }
        sum_slice(a, 2, 21)
    ";
    let _ = assert_tier2_native_and_exact("i32x4_wraparound_extremes", wrap_src);

    // Unproven checked AddI32Ovf that overflows i32::MAX MUST still bail cleanly to Boa
    // and return exact IEEE-754 double (2147483648.0), NEVER silently wrap to -2147483648.
    let ovf_src = r"
        var a = new Int32Array(8);
        for (var i = 0; i < 8; i++) a[i] = 1000000000;
        var acc = 0;
        for (var i = 0; i < 8; i++) acc = acc + a[i];
        acc
    ";
    let ovf_res = assert_both_tiers_match_boa("i32x4_unproven_ovf_bails", ovf_src);
    assert_num_bits("i32x4_unproven_ovf_bails", &ovf_res, 8_000_000_000.0);
}

#[test]
fn i32x4_simd_dense_array_and_proven_ovf_sum_reduction() {
    let dense_src = r"
        var a = [3, -5, 11, 20, -7, 4, 9, -2, 13, 1, -8, 6, 15];
        var acc = 0;
        for (var i = 0; i < 13; i++) {
            acc = (acc + a[i]) | 0;
        }
        acc
    ";
    let dense_res = assert_tier2_native_and_exact("i32x4_dense_i32_array_sum", dense_src);
    assert_num_bits("i32x4_dense_i32_array_sum", &dense_res, 60.0);

    let proven_ovf_src = r"
        var a = new Int32Array(25);
        for (var i = 0; i < 25; i++) a[i] = i;
        var acc = 0;
        for (var i = 0; i < 25; i++) acc = acc + a[i];
        acc
    ";
    let proven_res = assert_tier2_native_and_exact("i32x4_proven_ovf_sum", proven_ovf_src);
    assert_num_bits("i32x4_proven_ovf_sum", &proven_res, 300.0);
}

#[test]
fn sra_and_cse_resolve_polymorphic_pic_slots_by_exact_shape() {
    // Regression: after inlining + loop unrolling, SRA must look up the matching PIC stub for each
    // concrete allocation's ShapeId instead of blindly reading primary `meta.slot_index` (slot 0).
    let poly_read = r"
        function getVal(o) { return o.v; }
        let objs = [
            { v: 1 },
            { a: 0, v: 2 },
            { a: 0, b: 0, v: 3 },
            { x: 1, y: 2, z: 3, v: 4 },
            { p: 9, v: 5 },
        ];
        let s = 0;
        for (let r = 0; r < 20; r++) {
            for (let i = 0; i < objs.length; i++) s += getVal(objs[i]);
        }
        s
    ";
    let r1 = assert_tier2_native_and_exact("poly_pic_sra_read", poly_read);
    assert_num_bits("poly_pic_sra_read", &r1, 300.0);

    // Polymorphic SetField + GetField across varying slot offsets must update `v`, not slot 0.
    let poly_rw = r"
        function setVal(o, x) { o.v = x; }
        function getVal(o) { return o.v; }
        let o0 = { v: 10 };
        let o1 = { a: 77, v: 20 };
        let o2 = { a: 88, b: 99, v: 30 };
        let arr = [o0, o1, o2];
        for (let i = 0; i < arr.length; i++) setVal(arr[i], (i + 1) * 100);
        let sum = 0;
        for (let i = 0; i < arr.length; i++) sum += getVal(arr[i]);
        sum + o1.a + o2.a + o2.b
    ";
    let r2 = assert_both_tiers_match_boa("poly_pic_sra_write_read", poly_rw);
    assert_num_bits("poly_pic_sra_write_read", &r2, 864.0);

    // Polymorphic GetField encountering an object without `v` must bail cleanly, never read slot 0.
    let poly_miss = r"
        function getVal(o) { return o.v; }
        let objs = [
            { v: 10 },
            { a: 1, v: 20 },
            { onlyOther: 999 },
        ];
        let s = 0;
        for (let i = 0; i < objs.length; i++) {
            let x = getVal(objs[i]);
            s += (x === undefined) ? 7 : x;
        }
        s
    ";
    let r3 = assert_both_tiers_match_boa("poly_pic_sra_missing_shape_bails", poly_miss);
    assert_num_bits("poly_pic_sra_missing_shape_bails", &r3, 37.0);
}

#[test]
fn switch_and_loop_phi_widen_mixed_i32_and_f64_arms() {
    // Regression: `switch` with mixed `I32` and `F64` (`-1`, `-2`, `77`) assignments and lexical
    // shadowing in a loop previously deopted with `carried value type does not match phi param type`.
    let shadow_switch = r#"
        function run() {
            let acc = 0;
            for (let i = 0; i < 12; i++) {
                let x = i * 2;
                if (i === 3) { let x = 999; acc += x; continue; }
                if (i === 9) { let x = -50; acc += x; break; }
                switch (i) {
                    case 0: acc += 10; break;
                    case 1: acc += 20;
                    case 2: acc += 30; break;
                    default: acc += x;
                }
            }
            let sw = 0;
            switch (1) { case true: sw = -1; break; case "1": sw = -2; break; case 1: sw = 77; break; }
            return acc + sw;
        }
        run()
    "#;
    let r1 = assert_tier2_native_and_exact("lexical_shadow_switch", shadow_switch);
    assert_num_bits("lexical_shadow_switch", &r1, 1176.0);

    // Transitive fallthrough + switch inside a loop where an earlier case assigns F64 and a later
    // case assigns I32, plus `if/else` in a loop with F64 then-arm and I32 else-arm.
    let loop_switch = r"
        function run() {
            let total = 0;
            let last = 0;
            for (let i = 0; i < 6; i++) {
                let x = 0;
                let y = 0;
                switch (i % 3) {
                    case 0: x = 1.5;
                    case 1: y = x + 2; break;
                    default: x = 4; y = 5; break;
                }
                if ((i & 1) === 0) {
                    last = 0.25;
                } else {
                    last = 1;
                }
                total += x + y + last;
            }
            return total;
        }
        run()
    ";
    let r2 = assert_tier2_native_and_exact("loop_switch_f64_widen", loop_switch);
    assert_num_bits("loop_switch_f64_widen", &r2, 35.75);

    // Loop body containing `**` (Exp) and `>>>=` (Ushr) with pure-i32 env must trigger F64 widening.
    let exp_and_ushr = r"
        function sumSq() {
            let acc = 0;
            for (let i = 1; i <= 4; i++) {
                acc += i ** 2;
            }
            return acc;
        }
        function shiftLoop() {
            let v = 0 - 1;
            for (let i = 0; i < 1; i++) {
                v >>>= 1;
            }
            return v;
        }
        sumSq() + shiftLoop()
    ";
    let r3 = assert_tier2_native_and_exact("loop_exp_ushr_widen", exp_and_ushr);
    assert_num_bits("loop_exp_ushr_widen", &r3, 2_147_483_677.0);

    // Signed negative zero and -(-2147483648) must stay IEEE-754 exact.
    let neg_zero = assert_tier2_native_and_exact("neg_zero_inv", "1 / (-0)");
    assert_num_bits("neg_zero_inv", &neg_zero, f64::NEG_INFINITY);
    let neg_min = assert_tier2_native_and_exact("neg_i32_min", "let x = -2147483648; -x");
    assert_num_bits("neg_i32_min", &neg_min, 2_147_483_648.0);
}

#[test]
fn const_string_loose_relational_and_ecmascript_tonumber_parity() {
    let utf16_eq = r#"
        function run() {
            let s = "hi";
            s = s + "!";
            let emoji = "\uD83D\uDE00";
            let eq = 0;
            if ("" == 0) eq += 1;
            if (!("" === 0)) eq += 2;
            if (null == undefined) eq += 4;
            if (!(null === undefined)) eq += 8;
            if (!(null == 0)) eq += 16;
            if (!(NaN === NaN)) eq += 32;
            if (s === "hi!") eq += 64;
            return emoji.length * 1000 + s.length * 100 + eq;
        }
        run()
    "#;
    let r1 = assert_tier2_native_and_exact("utf16_strings_loose_eq", utf16_eq);
    assert_num_bits("utf16_strings_loose_eq", &r1, 2427.0);

    // Spec edge cases: BOM is ECMAScript whitespace (0), NEL (\u0085) is NOT (NaN),
    // and malformed/valid radix + loose numeric/bool comparisons match both Boa and V8.
    let edge_src = r#"
        function run() {
            let score = 0;
            if ("\uFEFF" == 0) score += 1;
            if (!("\u0085" == 0)) score += 2;
            if (!("0x" == 0)) score += 4;
            if ("0b101" == 5) score += 8;
            if ("0o17" == 15) score += 16;
            if ("0x10" == 16) score += 32;
            if ("1" == true) score += 64;
            if ("10" > 2) score += 128;
            if ("abc" != 0) score += 256;
            if (!("abc" <= 0)) score += 512;
            return score;
        }
        run()
    "#;
    let r2 = assert_tier2_native_and_exact("const_string_tonumber_edges", edge_src);
    assert_num_bits("const_string_tonumber_edges", &r2, 1023.0);

    // Signed radix (`"0x+1"`, `"0b+1"`, `"0o+1"`) and huge >128-bit hex literals fail closed to
    // the interpreter to preserve strict Tier-0 parity.
    for (name, src) in [
        ("signed_hex_string", r#"+"0x+1""#),
        ("signed_bin_string", r#"+"0b+1""#),
        ("signed_oct_string", r#"+"0o+1""#),
        ("huge_hex_string_tonumber", r#"+"0x1000000000000000000000000000000000000""#),
    ] {
        let _ = assert_both_tiers_match_boa(name, src);
    }
}

#[test]
fn security_audit_alias_escape_bce_and_nullability_regressions() {
    // 1. Callee merging parameter via phi and storing into heap must NOT mark caller alloc
    //    non-escaping (prevents stack use-after-return).
    let phi_escape = r"
        function leak(p, out, cond, n) {
            if (n > 0) { return leak(p, out, cond, n - 1); }
            let q = cond ? p : out;
            out[0] = q;
            return 0;
        }
        function makeAndEscape(out) {
            let local = [11, 22, 33, 44];
            leak(local, out, true, 2);
            return 0;
        }
        function clobberStack(n) {
            if (n <= 0) return 0;
            let a = [999, 888, 777, 666];
            return a[0] + clobberStack(n - 1);
        }
        let holder = [0];
        makeAndEscape(holder);
        clobberStack(8);
        holder[0][0] + holder[0][3]
    ";
    let r1 = assert_both_tiers_match_boa("callee_phi_escape_no_uar", phi_escape);
    assert_num_bits("callee_phi_escape_no_uar", &r1, 55.0);

    // 2. Two-level container alias escape must block closed-world slot/range elision.
    let nested_escape = r"
        let inner = [0];
        let outer = [inner];
        let outer2 = [outer];
        let o = outer2[0];
        let i = o[0];
        i[0] = 50;
        let target = [10, 20, 30];
        let v = target[inner[0]];
        v === undefined ? 777 : -1
    ";
    let r2 = assert_both_tiers_match_boa("two_level_container_alias_escape", nested_escape);
    assert_num_bits("two_level_container_alias_escape", &r2, 777.0);

    // 3. Alias-blind CSE store-bound scan must not drop `% 3` or elide bounds check.
    let cse_alias_mod = r"
        function run(cond, k) {
            let a = [0];
            let b = [0];
            let p = cond ? a : b;
            p[0] = k;
            let x = a[0];
            let idx = (x % 3) | 0;
            let target = [10, 20, 30];
            let got = target[idx];
            return got === undefined ? 900 : got;
        }
        run(true, 5) * 1000 + run(true, -1)
    ";
    let r3 = assert_both_tiers_match_boa("cse_alias_blind_mod_bounds", cse_alias_mod);
    assert_num_bits("cse_alias_blind_mod_bounds", &r3, 30_900.0);

    // 4. Loop BCE must not mark accesses in the loop header as bounds-proven before the exit check.
    let header_oob = r"
        function run(k) {
            let arr = [1, 2, 3];
            let last = 0;
            for (let i = k; (last = arr[i], i < 2); i++) {}
            return last === undefined ? 42 : last;
        }
        run(10)
    ";
    let r4 = assert_both_tiers_match_boa("loop_bce_header_oob", header_oob);
    assert_num_bits("loop_bce_header_oob", &r4, 42.0);
}

#[test]
fn security_audit_init_nullability_phi_and_licm_regressions() {
    // 5. Read-before-store in same block must not skip zeroing / tag guards.
    let read_before_store = r"
        let a = new Array(2);
        let x = a[0];
        a[0] = 10;
        a[1] = 20;
        (x === undefined ? 100 : -1) + a[0] + a[1]
    ";
    let r5 = assert_both_tiers_match_boa("read_before_store_uninit", read_before_store);
    assert_num_bits("read_before_store_uninit", &r5, 130.0);

    // 6. Nested array element nullability must be preserved (no NULL deref on `outer[0][0]`).
    let nested_null = r"
        let inner = [null, { x: 1 }];
        let outer = [inner];
        let b = outer[0][0];
        b === null ? 55 : b.x
    ";
    let r6 = assert_both_tiers_match_boa("nested_array_elem_nullability", nested_null);
    assert_num_bits("nested_array_elem_nullability", &r6, 55.0);

    // 7. `try_scalarize_phi_allocs` must reject mismatched shapes at join phis.
    let phi_shape_mismatch = r"
        function pick(cond) {
            let p = cond ? { x: 11 } : { y: 22 };
            return p.x === undefined ? 99 : p.x;
        }
        pick(true) * 100 + pick(false)
    ";
    let r7 = assert_both_tiers_match_boa("phi_alloc_shape_mismatch", phi_shape_mismatch);
    assert_num_bits("phi_alloc_shape_mismatch", &r7, 1199.0);

    // 8. `licm_fields` must not sink field stores past a may-alias `GetField`.
    let licm_may_alias = r"
        function run(cond) {
            let a = { v: 1 };
            let b = { v: 100 };
            let p = cond ? a : b;
            let sum = 0;
            for (let i = 0; i < 4; i++) {
                a.v = a.v + 1;
                sum += p.v;
            }
            return sum;
        }
        run(true) * 1000 + run(false)
    ";
    let r8 = assert_both_tiers_match_boa("licm_fields_may_alias_load", licm_may_alias);
    assert_num_bits("licm_fields_may_alias_load", &r8, 14_400.0);
}
