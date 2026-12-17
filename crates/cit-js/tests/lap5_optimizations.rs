//! Differential & Tier-2 native execution tests for Lap-5 compiler optimizations:
//! - Opt-JS-A: Branchless conditional swap (`I32` & `F64`, triangle & diamond), loop-invariant
//!   element promotion with overflow-safe disjointness, and 4-wide `I32X4` prefix-extrema /
//!   sorting-network register blocking.
//! - Opt-JS-B: 1-level guarded base-case / memo-hit fast-path caller specialization for direct
//!   self-recursive callees and guarded positive-hit lookup reductions.
//! - Opt-JS-C: Boundary-prefix index-set loop splitting, sliding-window lag-load promotion,
//!   modulo-wrap range splitting, and epoch-gated shared compile caching.

#![cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]

use cit_js::differential::run_interpreter;
use cit_js::jit::hotness::JitTier;
use cit_js::jit::tiering::TieringRuntime;
use cit_js::value::{NormValue, RunResult};

fn assert_tier2_exact(src: &str) -> RunResult {
    let interp = run_interpreter(src);
    let rt = TieringRuntime::new(1, 2).with_shared_cache(false);
    let (r1, d1, t1) = rt.run(src);
    assert!(interp.equiv(&r1), "Tier-1 mismatch on:\n{src}\ninterp={interp:?} vs tier1={r1:?}");
    let _ = (d1, t1);
    let (r2, deopted, tier) = rt.run(src);
    assert!(!deopted, "unexpected Tier-2 deopt on:\n{src}\nres={r2:?}");
    assert_eq!(tier, JitTier::Tier2Optimized, "expected Tier2Optimized on:\n{src}");
    assert!(interp.equiv(&r2), "Tier-2 mismatch on:\n{src}\ninterp={interp:?} vs tier2={r2:?}");
    r2
}

fn assert_parity_allowing_deopt(src: &str) -> RunResult {
    let interp = run_interpreter(src);
    let rt = TieringRuntime::new(1, 2).with_shared_cache(false);
    let (r1, _, _) = rt.run(src);
    assert!(interp.equiv(&r1), "Tier-1 parity mismatch on:\n{src}\ninterp={interp:?} vs t1={r1:?}");
    let (r2, _, _) = rt.run(src);
    assert!(interp.equiv(&r2), "Tier-2 parity mismatch on:\n{src}\ninterp={interp:?} vs t2={r2:?}");
    r2
}

fn assert_res_equiv(got: RunResult, expected: RunResult) {
    assert!(got.equiv(&expected), "got {got:?}, expected {expected:?}");
}

#[test]
fn cond_swap_i32_shapes_lengths_comparators_and_extremes() {
    let datasets: &[&str] = &[
        "",
        "42",
        "9, 3",
        "3, 9, 1",
        "8, 6, 4, 2",
        "10, -5, 3, 0, -9",
        "1, 2, 3, 4, 5, 6, 7",
        "7, 6, 5, 4, 3, 2, 1, 0",
        "5, 5, 5, 5, 5, 5, 5, 5, 5",
        "2147483647, -2147483648, 0, -1, 1, 2147483646, -2147483647, 2147483647, -2147483648",
        "-2147483648, 2147483647, -2147483648, 2147483647, 0",
        "12, 4, 19, -3, 4, 0, 88, -99, 12, 7, 1, 2, 3, 99, -1, 45, 6",
    ];
    let comparators: &[(&str, bool)] = &[
        ("arr[i] > arr[j]", true),
        ("arr[i] >= arr[j]", true),
        ("arr[j] < arr[i]", true),
        ("arr[i] < arr[j]", false),
        ("arr[i] <= arr[j]", false),
        ("arr[j] > arr[i]", false),
    ];
    for elems in datasets {
        let count = if elems.is_empty() { 0 } else { elems.split(',').count() };
        for &(cmp, _asc) in comparators {
            let src = format!(
                "var arr = [{elems}]; var n = {count}; \
                 for (var i = 0; i < n; i = i + 1) {{ \
                     for (var j = i + 1; j < n; j = j + 1) {{ \
                         if ({cmp}) {{ var t = arr[i]; arr[i] = arr[j]; arr[j] = t; }} \
                     }} \
                 }} \
                 var h = 0; \
                 for (var k = 0; k < n; k = k + 1) {{ \
                     h = ((h * 31) + (arr[k] ^ (k * 17))) | 0; \
                 }} \
                 h;"
            );
            assert_tier2_exact(&src);
        }
    }
}

#[test]
fn cond_swap_i32_partial_sort_typed_array_and_inner_only_sweep() {
    // Partial selection sort: verify every element (both sorted prefix AND mutated suffix) matches.
    for k_stop in [0, 1, 3, 4, 5, 8, 10, 11] {
        let src = format!(
            "var arr = [50, -10, 2147483647, -2147483648, 7, 7, 0, -1, 99, 3, 12]; \
             var n = 11; var stop = {k_stop}; \
             for (var i = 0; i < stop; i = i + 1) {{ \
                 for (var j = i + 1; j < n; j = j + 1) {{ \
                     if (arr[i] > arr[j]) {{ var t = arr[i]; arr[i] = arr[j]; arr[j] = t; }} \
                 }} \
             }} \
             var h = 0; \
             for (var m = 0; m < n; m = m + 1) {{ h = (((h * 3) | 0) ^ (arr[m] + m * 17)) | 0; }} \
             h;"
        );
        assert_tier2_exact(&src);
    }

    // Int32Array full sort (both ascending and descending) with i32::MIN / i32::MAX.
    let ta_src = "var ta = new Int32Array([2147483647, 5, -2147483648, 0, 5, -7, 42, -1, 9, 3]); \
        var n = 10; \
        for (var i = 0; i < n; i = i + 1) { \
            for (var j = i + 1; j < n; j = j + 1) { \
                if (ta[i] > ta[j]) { var t = ta[i]; ta[i] = ta[j]; ta[j] = t; } \
            } \
        } \
        var ok = 1; \
        for (var k = 1; k < n; k = k + 1) { if (ta[k - 1] > ta[k]) { ok = 0; } } \
        (ok * 1000 + (ta[0] + ta[n - 1])) | 0;";
    assert_res_equiv(assert_tier2_exact(ta_src), RunResult::Value(NormValue::Number(999.0)));

    // Standalone inner conditional-swap pass (exercises `try_emit_cond_swap_simd_prologue` directly).
    for len in 1..=13 {
        let vals: Vec<String> =
            (0..len).map(|x| format!("{}", ((x * 37 + 13) % 29) - 14)).collect();
        let src = format!(
            "var a = [{}]; var n = {len}; \
             for (var j = 1; j < n; j = j + 1) {{ \
                 if (a[0] > a[j]) {{ var t = a[0]; a[0] = a[j]; a[j] = t; }} \
             }} \
             var h = 0; \
             for (var k = 0; k < n; k = k + 1) {{ h = (((h * 3) | 0) + a[k]) | 0; }} \
             h;",
            vals.join(", ")
        );
        assert_tier2_exact(&src);
    }
}

#[test]
fn cond_swap_f64_preserves_signed_zero_nan_and_exact_ordering() {
    // `+0.0 > -0.0` is false: arr[0] MUST remain `+0.0` (+Inf) and arr[1] MUST remain `-0.0` (-Inf).
    let pos_neg_zero = "var arr = [0.0, -0.0]; \
        for (var i = 0; i < 2; i = i + 1) { \
            for (var j = i + 1; j < 2; j = j + 1) { \
                if (arr[i] > arr[j]) { var t = arr[i]; arr[i] = arr[j]; arr[j] = t; } \
            } \
        } \
        (1.0 / arr[0] > 0.0 && 1.0 / arr[1] < 0.0) ? 11 : -1;";
    assert_res_equiv(assert_tier2_exact(pos_neg_zero), RunResult::Value(NormValue::Number(11.0)));

    // `-0.0 > +0.0` is false: arr[0] MUST remain `-0.0` (-Inf) and arr[1] MUST remain `+0.0` (+Inf).
    let neg_pos_zero = "var arr = [-0.0, 0.0]; \
        for (var i = 0; i < 2; i = i + 1) { \
            for (var j = i + 1; j < 2; j = j + 1) { \
                if (arr[i] > arr[j]) { var t = arr[i]; arr[i] = arr[j]; arr[j] = t; } \
            } \
        } \
        arr[0];";
    let res = assert_tier2_exact(neg_pos_zero);
    match res {
        RunResult::Value(NormValue::Number(f)) => {
            assert_eq!(
                f.to_bits(),
                (-0.0_f64).to_bits(),
                "arr[0] must preserve exact -0.0 sign bit"
            );
        }
        other => panic!("expected -0.0 Number, got {other:?}"),
    }

    // Swapping `2.5 > -0.0` MUST move the exact `-0.0` bit pattern into arr[0].
    let swap_moves_neg_zero = "var arr = [2.5, 0.0, -0.0, -1.5, 1.25]; var n = 5; \
        for (var i = 0; i < n; i = i + 1) { \
            for (var j = i + 1; j < n; j = j + 1) { \
                if (arr[i] > arr[j]) { var t = arr[i]; arr[i] = arr[j]; arr[j] = t; } \
            } \
        } \
        var mask = 0; \
        for (var k = 0; k < n; k = k + 1) { \
            if (arr[k] === 0.0 && (1.0 / arr[k]) < 0.0) { mask = mask | (1 << k); } \
        } \
        mask + arr[0] * 100.0 + arr[4] * 10.0;";
    assert_tier2_exact(swap_moves_neg_zero);

    // NaN comparisons are ordered-false: NaN must NEVER swap with finite numbers or corrupt bits.
    for nan_case in [
        "0.0 / 0.0, 3.5, -1.0, -0.0, 0.0, 2.0",
        "4.0, -2.0, 0.0 / 0.0, 1.0, -0.0, 0.0",
        "9.5, 3.2, 1.1, -4.4, 0.0 / 0.0",
        "0.0 / 0.0",
    ] {
        let count = nan_case.split(',').count();
        let src = format!(
            "var arr = [{nan_case}]; var n = {count}; \
             for (var i = 0; i < n; i = i + 1) {{ \
                 for (var j = i + 1; j < n; j = j + 1) {{ \
                     if (arr[i] > arr[j]) {{ var t = arr[i]; arr[i] = arr[j]; arr[j] = t; }} \
                 }} \
             }} \
             var sig = 0.0; \
             for (var k = 0; k < n; k = k + 1) {{ \
                 var v = arr[k]; \
                 if (v !== v) {{ sig = sig + (k + 1) * 1000.0; }} \
                 else if (v === 0.0) {{ sig = sig + ((1.0 / v < 0.0) ? -0.25 : 0.25) * (k + 1); }} \
                 else {{ sig = sig + v * (k + 1); }} \
             }} \
             sig;"
        );
        assert_tier2_exact(&src);
    }

    // Float64Array and adjacent bubble-sort (2-store diamond conditional swap) with -0.0 and NaN.
    let bubble_f64 = "var arr = new Float64Array([3.0, -0.0, 0.0, 0.0 / 0.0, -2.5, 1.5]); \
        for (var p = 0; p < 6; p = p + 1) { \
            for (var j = 0; j < 5; j = j + 1) { \
                if (arr[j] > arr[j + 1]) { var t = arr[j]; arr[j] = arr[j + 1]; arr[j + 1] = t; } \
            } \
        } \
        var s = 0.0; \
        for (var k = 0; k < 6; k = k + 1) { \
            if (arr[k] !== arr[k]) { s = s + k * 100.0; } \
            else if (arr[k] === 0.0 && 1.0 / arr[k] < 0.0) { s = s - (k + 1) * 10.0; } \
            else { s = s + arr[k] * (k + 1); } \
        } \
        s;";
    assert_tier2_exact(bubble_f64);
}

#[test]
fn cond_swap_aliased_indices_do_not_miscompile() {
    // `j` starts at `i` (so `j == i` on first inner trip): promotion must not lose updates.
    let self_start = "var arr = [9, 1, 8, 2, 7, 3, 6, 4, 5]; var n = 9; \
        for (var i = 0; i < n; i = i + 1) { \
            for (var j = i; j < n; j = j + 1) { \
                if (arr[i] > arr[j]) { var t = arr[i]; arr[i] = arr[j]; arr[j] = t; } \
            } \
        } \
        var s = 0; for (var k = 0; k < n; k = k + 1) { s = s * 10 + arr[k]; } s;";
    assert_res_equiv(
        assert_tier2_exact(self_start),
        RunResult::Value(NormValue::Number(123456789.0)),
    );

    // Indirect dynamic index `k = perm[j]` that aliases `i` mid-loop and modifies `arr[i]`.
    let dynamic_alias = "var arr = [50, 20, 80, 10, 40]; \
        var perm = [3, 1, 2, 1, 4]; \
        var i = 1; \
        for (var j = 0; j < 5; j = j + 1) { \
            var k = perm[j]; \
            if (arr[i] < arr[k]) { \
                var t = arr[i]; arr[i] = arr[k]; arr[k] = t; \
            } \
            if (k === i) { arr[k] = arr[k] - 5; } \
        } \
        arr[0] + arr[1] * 10 + arr[2] * 100 + arr[3] * 1000 + arr[4] * 10000;";
    assert_tier2_exact(dynamic_alias);

    // Direct 2-store triangle overwrite when `idx_a == idx_b` at runtime (both taken and untaken).
    let same_idx_overwrite = "var arr = [7, 13, 19]; var s = 0; \
        for (var step = 0; step < 4; step = step + 1) { \
            var a = step & 1; var b = (step >> 1) & 1; \
            var va = arr[a]; var vb = arr[b]; \
            if (step !== 2) { arr[a] = vb + 3; arr[b] = va + 5; } \
            s = s + arr[0] * 100 + arr[1]; \
        } \
        s;";
    assert_tier2_exact(same_idx_overwrite);
}

#[test]
fn recursive_guard_prefix_preserves_bounds_types_side_effects_and_shadowing() {
    // 1. Recursive misses + warm memo hits across multiple caller call sites + negative base case.
    let multi_site = "function fib(n, tbl) { \
            if (n <= 1) return n; \
            if (tbl[n] !== 0) return tbl[n]; \
            var r = fib(n - 1, tbl) + fib(n - 2, tbl); \
            tbl[n] = r; \
            return r; \
        } \
        var memo = [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]; \
        var a = fib(-5, memo); \
        var b = fib(0, memo); \
        var c = fib(12, memo); \
        var d = fib(12, memo); \
        var e = fib(10, memo); \
        a + b + c + d + e;";
    assert_res_equiv(assert_tier2_exact(multi_site), RunResult::Value(NormValue::Number(338.0)));

    // 2. Out-of-bounds positive index (`table[999]` is `undefined`, `undefined !== 0` is `true`).
    let oob_pos = "function fib(n, tbl) { \
            if (n <= 1) return n; \
            if (tbl[n] !== 0) return tbl[n]; \
            var r = fib(n - 1, tbl) + fib(n - 2, tbl); \
            tbl[n] = r; \
            return r; \
        } \
        var memo = [0, 0, 0, 0, 0]; \
        var warm = fib(4, memo); \
        fib(999, memo);";
    assert_res_equiv(assert_parity_allowing_deopt(oob_pos), RunResult::Value(NormValue::Undefined));

    // 3. Exact boundary `n === table.length` (`undefined !== 0` -> returns `undefined`).
    let oob_exact = "function fib(n, tbl) { \
            if (n <= 1) return n; \
            if (tbl[n] !== 0) return tbl[n]; \
            var r = fib(n - 1, tbl) + fib(n - 2, tbl); \
            tbl[n] = r; \
            return r; \
        } \
        var memo = [0, 0, 0, 0, 0]; \
        fib(5, memo);";
    assert_res_equiv(
        assert_parity_allowing_deopt(oob_exact),
        RunResult::Value(NormValue::Undefined),
    );

    // 4. Negative index reaching the array guard (`tbl[-1]` is `undefined`, `undefined !== 0` is true).
    let neg_array_guard = "function look(n, tbl) { \
            if (tbl[n] !== 0) return tbl[n]; \
            if (n >= 3) return 9; \
            var r = look(n + 1, tbl) + 1; \
            tbl[n] = r; \
            return r; \
        } \
        var memo = [0, 0, 0, 0, 0]; \
        var ok = look(1, memo); \
        look(-1, memo);";
    assert_res_equiv(
        assert_parity_allowing_deopt(neg_array_guard),
        RunResult::Value(NormValue::Undefined),
    );

    // 5. `0` vs `undefined` vs `false` in memo table: exact `!==` and `===` JS semantics.
    let mixed_undef = "function probe(n, tbl) { \
            if (n <= 0) return 0; \
            if (tbl[n] !== 0) return tbl[n]; \
            return probe(n - 1, tbl) + 7; \
        } \
        var t = [0, 0, undefined, 5]; \
        probe(2, t);";
    assert_res_equiv(
        assert_parity_allowing_deopt(mixed_undef),
        RunResult::Value(NormValue::Undefined),
    );

    let mixed_false = "function probe(n, tbl) { \
            if (n <= 0) return 0; \
            if (tbl[n] !== 0) return tbl[n]; \
            return probe(n - 1, tbl) + 7; \
        } \
        var t = [0, 0, false, 5]; \
        probe(2, t);";
    assert_res_equiv(
        assert_parity_allowing_deopt(mixed_false),
        RunResult::Value(NormValue::Bool(false)),
    );

    // 6. Side-effecting call arguments MUST execute once, and shadowed caller locals stay intact.
    let side_and_shadow = "function bump(x, st) { st[0] = st[0] + 1; return x; } \
        function fib(n, tbl) { \
            if (n <= 1) return n; \
            if (tbl[n] !== 0) return tbl[n]; \
            var r = fib(n - 1, tbl) + fib(n - 2, tbl); \
            tbl[n] = r; \
            return r; \
        } \
        var st = [0]; \
        var n = 100; \
        var tbl = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]; \
        var v1 = fib(bump(7, st), tbl); \
        var v2 = fib(bump(7, st), tbl); \
        var v3 = fib(bump(1, st), tbl); \
        n * 1000 + st[0] * 100 + v1 + v2 + v3;";
    assert_res_equiv(
        assert_tier2_exact(side_and_shadow),
        RunResult::Value(NormValue::Number(100_327.0)),
    );
}

#[test]
fn guarded_sum_handles_negative_slots_i32_min_overflow_and_wrapping_add() {
    // Negative cached values + i32::MIN must fall back from positive quad fast path without error.
    let neg_slots = "var tbl = [0, 0, 5, -3, 8, 12, -20, 4, 1, 9, -1, 6]; \
        var acc = 0; \
        for (var it = 0; it < 10; it = it + 1) { \
            for (var k = 2; k < 12; k = k + 1) { \
                if (tbl[k] !== 0) { acc = acc + tbl[k]; } else { acc = acc + 1; } \
            } \
        } \
        acc;";
    assert_res_equiv(assert_tier2_exact(neg_slots), RunResult::Value(NormValue::Number(210.0)));

    let min_slot = "var tbl = [-2147483648, 10, 20, 30, 40]; \
        var acc = 2147483600; \
        for (var k = 0; k < 5; k = k + 1) { \
            if (tbl[k] !== 0) { acc = acc + tbl[k]; } \
        } \
        acc;";
    assert_res_equiv(assert_tier2_exact(min_slot), RunResult::Value(NormValue::Number(52.0)));

    // Exact i32::MAX overflow inside a 4-positive quad MUST deopt cleanly to exact f64 sum.
    let ovf_quad = "var tbl = [1000000000, 1000000000, 1000000000, 7, 9, 11]; \
        var acc = 0; \
        for (var k = 0; k < 6; k = k + 1) { \
            if (tbl[k] !== 0) { acc = acc + tbl[k]; } \
        } \
        acc;";
    assert_res_equiv(
        assert_parity_allowing_deopt(ovf_quad),
        RunResult::Value(NormValue::Number(3_000_000_027.0)),
    );

    // Exact i32::MAX overflow in the 1..3 tail batch MUST also deopt cleanly to exact f64 sum.
    let ovf_tail = "var tbl = [1, 2, 3, 4, 1500000000, 1500000000]; \
        var acc = 0; \
        for (var k = 0; k < 6; k = k + 1) { \
            if (tbl[k] !== 0) { acc = acc + tbl[k]; } \
        } \
        acc;";
    assert_res_equiv(
        assert_parity_allowing_deopt(ovf_tail),
        RunResult::Value(NormValue::Number(3_000_000_010.0)),
    );

    // Wrapping `(acc + tbl[k]) | 0` MUST wrap mod 2^32 in Tier-2 without bailing.
    let wrap_sum = "var tbl = [1000000000, 1000000000, 1000000000, 7, 9, 11]; \
        var acc = 0; \
        for (var k = 0; k < 6; k = k + 1) { \
            if (tbl[k] !== 0) { acc = (acc + tbl[k]) | 0; } \
        } \
        acc;";
    assert_tier2_exact(wrap_sum);
}

#[test]
fn boundary_prefix_sliding_window_and_modulo_wrap_edge_cases() {
    // 5-tap FIR convolution with -0.0, NaN, and negative signals (bit-exact IEEE-754 parity).
    let fir_ieee = "var sig = [-0.0, 0.0, 1.5, -2.25, 0.5, -0.0, 3.75, -1.25, 0.25, 2.0]; \
        var c = [0.125, -0.25, 0.5, -0.25, 0.125]; \
        var total = 0.0; \
        for (var i = 0; i < 10; i = i + 1) { \
            var acc = 0.0; \
            for (var j = 0; j < 5; j = j + 1) { \
                if (i - j >= 0) { acc = acc + sig[i - j] * c[j]; } \
            } \
            total = total + acc; \
        } \
        total;";
    assert_tier2_exact(fir_ieee);

    // Modulo-wrap at exact 2*M, 2*M + 1 (must NOT split with single subtraction), and live post-loop IV.
    for limit in [13, 14, 15, 20] {
        let src = format!(
            "var tbl = [3, 5, 7, 11, 13, 17, 19]; \
             var sum = 0; var k = 0; \
             for (k = 0; k < {limit}; k = k + 1) {{ \
                 sum = sum + tbl[k % 7]; \
             }} \
             sum * 100 + k;"
        );
        assert_tier2_exact(&src);
    }

    // Loop referencing BOTH raw `k` AND `k % M` simultaneously.
    let dual_iv = "var tbl = [2, 4, 6, 8, 10]; var s = 0; \
        for (var k = 0; k < 9; k = k + 1) { \
            s = s + k * 10 + tbl[k % 5]; \
        } \
        s;";
    assert_tier2_exact(dual_iv);
}
