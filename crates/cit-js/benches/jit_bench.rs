//! Criterion micro-benchmarks for the `boajit` Tier-1 copy-and-patch lane.
//!
//! Measures the end-to-end `run_jit` path (lower → emit → publish W^X → native
//! call → marshal) against the real Boa interpreter oracle on a spread of
//! programs that stay inside the supported CNP subset (straight-line i32/f64
//! arithmetic, comparisons, and a counted loop). Both engine paths are exercised
//! so the harness reports comparable numbers on whichever host it runs — the
//! same source builds and benchmarks on x86-64 and, via the M1d-5 backend, on
//! aarch64 (under qemu the absolute numbers are emulated, but the relative shape
//! and correctness of the native lane still hold).
//!
//! No performance *ratio* is asserted here (that would be a claim, not a
//! measurement); the benchmark exists to track regressions in each path's cost.
//! The always-on ASSERTING steady-state perf-ratio gate for the native typed
//! heap-access kernels lives in `src/differential.rs` (`mod perf_ratio_gate`);
//! this Criterion suite is its non-asserting companion reporter.

extern crate cit_js as boajit;
use std::hint::black_box;

use criterion::{criterion_group, criterion_main, Criterion};

use boajit::differential::{run_interpreter, run_jit};
#[cfg(target_arch = "x86_64")]
use boajit::differential::{with_native_tier, NativeTier};

/// Representative programs, each inside the Tier-1 CNP subset so the native lane
/// actually owns the result (no deopt) on a supported host. Spans straight-line
/// i32/f64 arithmetic and comparisons, a counted loop, and the REALISTIC kernels
/// mirrored from `tests/perf.rs` / `src/differential.rs::perf_ratio_gate` —
/// nested counters, branchy accumulation, a loop-carried array reduction, and an
/// i32-counter/f64-accumulator mix (all native per KNOWN-LIMITATIONS #1/#2, now
/// GATED-DONE). Function recursion is deliberately EXCLUDED: functions are
/// unsupported so it deopts, which would violate this group's no-deopt invariant.
const PROGRAMS: &[(&str, &str)] = &[
    // Straight-line i32 arithmetic (no overflow).
    (
        "i32_arith",
        "let a = 123; let b = 456; let c = (a * b) + (b - a); c",
    ),
    // f64 arithmetic (exercises the d0/d1 lane and the x0/x1 return marshaling).
    ("f64_arith", "let x = 3.5; let y = 2.0; (x * y) + (x - y)"),
    // Integer comparison producing a boolean.
    ("i32_compare", "let a = 7; let b = 11; a < b"),
    // Counted loop (exercises the CFG: back-edge, phis, Brif).
    (
        "loop_sum",
        "let s = 0; for (let i = 0; i < 100; i = i + 1) { s = s + i; } s",
    ),
    // Realistic: nested counter (two back-edges, pure i32).
    (
        "real_nested_counter",
        "var s = 0; for (var i = 0; i < 100; i++) { for (var j = 0; j < 40; j++) { s = s + 1; } } s",
    ),
    // Realistic: branchy accumulation (if/else phi merge each iteration).
    (
        "real_branchy_accum",
        "var s = 0; for (var i = 0; i < 2000; i++) { if (i < 1000) { s = s + i; } else { s = s - 1; } } s",
    ),
    // Realistic: loop-carried array reduction (heap Val across every CFG edge).
    (
        "real_array_reduction",
        "var a = [10, 20, 30]; var s = 0; for (var r = 0; r < 200; r++) { for (var i = 0; i < 3; i++) { s = s + a[i]; } } s",
    ),
    // Realistic: i32-counter / f64-accumulator mix (i32→f64 phi widening).
    (
        "real_mixed_int_float_accum",
        "var s = 0.0; for (var i = 0; i < 2000; i++) { s = s + 1.5; } s",
    ),
    // Object PIC lookup (multi-stub polymorphic shape lookup)
    (
        "object_pic_lookup",
        "var o1 = { x: 10, a: 1 }; var o2 = { a: 1, x: 20 }; var o3 = { a: 1, b: 2, x: 30 }; var o4 = { a: 1, b: 2, c: 3, x: 40 }; var s = 0; for (var i = 0; i < 2000; i++) { var m = i % 4; if (m == 0) s = s + o1.x; else if (m == 1) s = s + o2.x; else if (m == 2) s = s + o3.x; else s = s + o4.x; } s",
    ),
    // Class instantiation & method dispatch
    (
        "class_instantiation_and_dispatch",
        "class Counter { static step = 5; static inc(v) { return v + Counter.step; } }; var s = 0; for (var i = 0; i < 2000; i++) { s = Counter.inc(s); } s",
    ),
    // Async loop execution
    (
        "async_loop_execution",
        "async function asyncLoop() { var s = 0; for (var i = 0; i < 2000; i++) { s = s + i; } return s; } asyncLoop()",
    ),
    // Eden nursery allocation throughput
    (
        "eden_nursery_alloc_throughput",
        "var s = 0; for (var i = 0; i < 2000; i++) { var a = [i, i + 1]; s = s + a[0]; } s",
    ),
];

fn bench_engine_paths(c: &mut Criterion) {
    for &(name, src) in PROGRAMS {
        let mut group = c.benchmark_group(name);
        group.bench_function("jit", |b| {
            b.iter(|| run_jit(black_box(src)));
        });
        group.bench_function("interp", |b| {
            b.iter(|| run_interpreter(black_box(src)));
        });
        group.finish();
    }
}

criterion_group!(benches, bench_engine_paths);

/// A heavier i32 hot loop: enough iterations that steady-state EXECUTION (not
/// one-off compilation) dominates. Stays inside the CNP subset so both tiers own
/// it: each iteration exercises the guarded `mul`/`sub`/`add` and the loop `cmp`.
///
/// The trip count is chosen so the running accumulator never overflows i32 (which
/// would trip the overflow guard and force a deopt, defeating the measurement).
/// For `s += i*3 - 1` the closed form is `s = n*(3n - 5)/2`; at `n = 30_000` that
/// is `1_349_925_000 < i32::MAX (2_147_483_647)`, so both tiers run natively end
/// to end. (`n = 100_000` reaches ~1.5e10 and overflows — do not raise it without
/// re-checking this bound.)
#[cfg(target_arch = "x86_64")]
const HOT_LOOP: &str = "var s = 0; for (var i = 0; i < 30000; i = i + 1) { s = s + i * 3 - 1; } s";

/// Tier-1 (CNP) vs Tier-2 (Cranelift) STEADY-STATE execution on the i32 hot
/// loop. Each backend is compiled and published to W^X memory exactly ONCE, then
/// its native unit is called repeatedly inside the timing loop, so this measures
/// codegen QUALITY (the emitted machine code) rather than compile latency — the
/// dimension on which the M1c Tier-2 optimizing lane must be at least as fast as
/// Tier-1. No ratio is asserted (that is a measurement, not a claim); the group
/// just reports comparable per-tier execution cost.
#[cfg(target_arch = "x86_64")]
fn bench_tier_execution(c: &mut Criterion) {
    let mut group = c.benchmark_group("i32_hot_loop_exec");
    for (name, tier) in
        [("tier1_cnp", NativeTier::Tier1Cnp), ("tier2_cranelift", NativeTier::Tier2Cranelift)]
    {
        // Compile+publish once; the closure times only repeated native calls.
        let ran = with_native_tier(HOT_LOOP, tier, |call| {
            assert!(
                call().is_some(),
                "{name}: hot loop must run natively (no deopt) before timing"
            );
            group.bench_function(name, |b| {
                b.iter(|| black_box(call()));
            });
        });
        assert!(ran.is_some(), "{name}: hot loop must compile and publish for benchmarking");
    }
    group.finish();
}

/// OSR INSTRUMENTATION-TAX PROXY (M7 Phase-2 / Option C feasibility input).
///
/// A native→native mid-loop OSR trigger must count loop back-edges on the Tier-1
/// hot path so it can detect a long-running loop and promote it. This group
/// bounds that per-iteration tax by timing the SAME i32 hot loop WITH vs WITHOUT
/// one extra in-loop integer counter (`c = c + 1`) — the closest in-subset stand-in
/// for a per-back-edge counter. The in-JS counter lowers through the SAME guarded
/// `AddI32Ovf` path, so the measured delta is a CONSERVATIVE UPPER BOUND on a
/// hand-emitted raw (unchecked) back-edge counter: a real OSR counter would be
/// cheaper than this proxy, never more expensive. Reported on both tiers so the
/// tax can be compared against the Tier-1↔Tier-2 execution gap. No ratio is
/// asserted (this is a measurement, not a claim).
///
/// Trip count and accumulator bound match [`HOT_LOOP`]: at `n = 30_000` the
/// accumulator `s` peaks at `1_349_925_000 < i32::MAX` and the counter `c` peaks
/// at `30_000`, so every lane runs natively end to end (no overflow deopt).
#[cfg(target_arch = "x86_64")]
const OSR_TAX_BASELINE: &str =
    "var s = 0; for (var i = 0; i < 30000; i = i + 1) { s = s + i * 3 - 1; } s";
/// [`OSR_TAX_BASELINE`] plus one extra in-loop i32 counter increment per iteration.
#[cfg(target_arch = "x86_64")]
const OSR_TAX_INSTRUMENTED: &str =
    "var s = 0; var c = 0; for (var i = 0; i < 30000; i = i + 1) { c = c + 1; s = s + i * 3 - 1; } s";

#[cfg(target_arch = "x86_64")]
fn bench_osr_instrumentation_tax(c: &mut Criterion) {
    let mut group = c.benchmark_group("osr_instrumentation_tax");
    for (variant, src) in [("baseline", OSR_TAX_BASELINE), ("with_counter", OSR_TAX_INSTRUMENTED)] {
        for (tier_name, tier) in
            [("tier1_cnp", NativeTier::Tier1Cnp), ("tier2_cranelift", NativeTier::Tier2Cranelift)]
        {
            let label = format!("{variant}/{tier_name}");
            // Compile+publish once; the closure times only repeated native calls.
            let ran = with_native_tier(src, tier, |call| {
                assert!(
                    call().is_some(),
                    "{label}: loop must run natively (no deopt) before timing"
                );
                group.bench_function(&label, |b| {
                    b.iter(|| black_box(call()));
                });
            });
            assert!(ran.is_some(), "{label}: loop must compile and publish for benchmarking");
        }
    }
    group.finish();
}

#[cfg(target_arch = "x86_64")]
const JS_SUITE_KERNELS: &[(&str, &str)] = &[
    ("quicksort", include_str!("js_suite/05_quicksort.js")),
    ("mandelbrot", include_str!("js_suite/02_mandelbrot.js")),
    ("nbody", include_str!("js_suite/03_nbody.js")),
    ("dijkstra", include_str!("js_suite/08_dijkstra.js")),
    ("typed_arrays_dsp", include_str!("js_suite/19_typed_arrays_dsp.js")),
    ("expression_parser", include_str!("js_suite/16_expression_parser.js")),
];

#[cfg(all(target_arch = "x86_64", feature = "lua-mutator"))]
const JS_MUTATOR_4K_SRC: &str = r#"
function mutate(buf, max_size) {
    let n = buf.length;
    if (n < 64) { return null; }
    for (let i = 0; i < n; i += 64) {
        buf[i] = (buf[i] ^ 0x5A) & 0xFF;
    }
    let c = cit.crc32(buf, 1, 64);
    cit.write_u32_le(buf, 1, c);
    return buf;
}
"#;

#[cfg(all(target_arch = "x86_64", feature = "lua-mutator"))]
const MUTATOR_BUF_LEN: usize = 4096;
#[cfg(all(target_arch = "x86_64", feature = "lua-mutator"))]
const MUTATOR_MAX_SIZE: usize = 4096;
#[cfg(all(target_arch = "x86_64", feature = "lua-mutator"))]
const MUTATOR_FUEL: u32 = 100_000;
#[cfg(all(target_arch = "x86_64", feature = "lua-mutator"))]
const MUTATOR_INIT_SEED: u64 = 0xCAFE_BABE_1234_5678;

#[cfg(target_arch = "x86_64")]
fn bench_tier_compile_and_dispatch(c: &mut Criterion) {
    use boajit::jit::hotness::JitTier;
    use boajit::jit::tiering::{publish_native_x86, TieringRuntime};

    let mut group = c.benchmark_group("tier_compile_and_dispatch");
    assert!(
        publish_native_x86(HOT_LOOP, NativeTier::Tier1Cnp).is_some(),
        "HOT_LOOP must compile on Tier-1 CNP"
    );
    assert!(
        publish_native_x86(HOT_LOOP, NativeTier::Tier2Cranelift).is_some(),
        "HOT_LOOP must compile on Tier-2 Cranelift"
    );

    group.bench_function("cold_tier1_compile", |b| {
        b.iter(|| black_box(publish_native_x86(black_box(HOT_LOOP), NativeTier::Tier1Cnp)));
    });
    group.bench_function("cold_tier2_cranelift_compile", |b| {
        b.iter(|| black_box(publish_native_x86(black_box(HOT_LOOP), NativeTier::Tier2Cranelift)));
    });

    let rt = TieringRuntime::new(1, 2);
    let _ = rt.run(HOT_LOOP);
    let (_res, deopted, tier) = rt.run(HOT_LOOP);
    assert!(!deopted && tier == JitTier::Tier2Optimized, "HOT_LOOP must warm to Tier-2 L1 cache");
    group.bench_function("warm_tls_l1_hit", |b| {
        b.iter(|| black_box(rt.run(black_box(HOT_LOOP))));
    });
    group.finish();
}

#[cfg(target_arch = "x86_64")]
fn bench_js_suite_tier2_exec(c: &mut Criterion) {
    let mut group = c.benchmark_group("js_suite_tier2_exec");
    for &(name, src) in JS_SUITE_KERNELS {
        let ran = with_native_tier(src, NativeTier::Tier2Cranelift, |call| {
            assert!(
                call().is_some(),
                "{name}: suite kernel must run natively on Tier-2 without deopting"
            );
            group.bench_function(name, |b| {
                b.iter(|| black_box(call()));
            });
        });
        assert!(ran.is_some(), "{name}: suite kernel must compile and publish on Tier-2");
    }
    group.finish();
}

#[cfg(target_arch = "x86_64")]
fn bench_js_mutator_jit(c: &mut Criterion) {
    #[cfg(not(feature = "lua-mutator"))]
    let _ = c;
    #[cfg(feature = "lua-mutator")]
    {
        use boajit::jit::mutator_jit::{
            compile_js_mutator, compile_js_mutator_uncached, JitMutationOutcome,
        };

        let mut group = c.benchmark_group("js_mutator_jit");
        let compiled = compile_js_mutator(JS_MUTATOR_4K_SRC).expect("JS mutator must compile");
        let mut buf: Vec<u8> = (0..MUTATOR_BUF_LEN).map(|i| (i & 0xFF) as u8).collect();
        let mut seed = MUTATOR_INIT_SEED;
        assert_eq!(
            compiled
                .mutate_slice_in_place(&mut buf, MUTATOR_MAX_SIZE, &mut seed, MUTATOR_FUEL)
                .expect("initial 4K mutation must succeed"),
            JitMutationOutcome::Mutated
        );

        group.bench_function("cold_compile", |b| {
            b.iter(|| {
                black_box(
                    compile_js_mutator_uncached(black_box(JS_MUTATOR_4K_SRC))
                        .expect("uncached JS mutator compile must succeed"),
                )
            });
        });
        group.bench_function("warm_cache_hit", |b| {
            b.iter(|| {
                black_box(
                    compile_js_mutator(black_box(JS_MUTATOR_4K_SRC))
                        .expect("cached JS mutator lookup must succeed"),
                )
            });
        });
        group.bench_function("exec_4k_mutate", |b| {
            b.iter(|| {
                black_box(
                    compiled
                        .mutate_slice_in_place(
                            black_box(&mut buf),
                            MUTATOR_MAX_SIZE,
                            &mut seed,
                            MUTATOR_FUEL,
                        )
                        .expect("4K JS mutator execution must succeed"),
                )
            });
        });
        group.finish();
    }
}

#[cfg(target_arch = "x86_64")]
const SIMD_F64X2_LOOP: &str = r#"
let a = new Float64Array(1024);
let b = new Float64Array(1024);
let c = new Float64Array(1024);
for (let i = 0; i < 1024; i++) {
    a[i] = i * 0.5 + 1.0;
    b[i] = i * 0.25 + 2.0;
}
for (let r = 0; r < 8; r++) {
    for (let i = 0; i < 1024; i++) {
        c[i] = a[i] * b[i] + 1.5;
    }
}
c[1023]
"#;

#[cfg(target_arch = "x86_64")]
const SIMD_I32X4_LOOP: &str = r#"
let a = new Int32Array(1024);
let b = new Int32Array(1024);
let c = new Int32Array(1024);
for (let i = 0; i < 1024; i++) {
    a[i] = (i * 3 + 1) | 0;
    b[i] = (i * 5 + 2) | 0;
}
for (let r = 0; r < 8; r++) {
    for (let i = 0; i < 1024; i++) {
        c[i] = (a[i] + b[i]) | 0;
    }
}
c[1023]
"#;

#[cfg(target_arch = "x86_64")]
fn bench_tier2_simd_loops(c: &mut Criterion) {
    let mut group = c.benchmark_group("tier2_simd_loops");
    for (label, src) in [("f64x2_1024", SIMD_F64X2_LOOP), ("i32x4_1024", SIMD_I32X4_LOOP)] {
        let ran = with_native_tier(src, NativeTier::Tier2Cranelift, |call| {
            assert!(
                call().is_some(),
                "{label}: SIMD loop kernel must execute natively on Tier-2 without deopting"
            );
            group.bench_function(label, |b| {
                b.iter(|| black_box(call()));
            });
        });
        assert!(ran.is_some(), "{label}: SIMD loop kernel must compile on Tier-2");
    }
    group.finish();
}

#[cfg(target_arch = "x86_64")]
fn bench_cross_runtime_compile_cache(c: &mut Criterion) {
    use boajit::jit::hotness::JitTier;
    use boajit::jit::tiering::{compile_cached, compile_uncached, TieringRuntime};

    let seed = TieringRuntime::new(1, 2);
    let _ = seed.run(HOT_LOOP);
    let (_r, deopted, tier) = seed.run(HOT_LOOP);
    assert!(!deopted && tier == JitTier::Tier2Optimized);

    let mut group = c.benchmark_group("cross_runtime_compile_cache");
    group.bench_function("uncached_tier2_compile", |b| {
        b.iter(|| black_box(compile_uncached(black_box(HOT_LOOP), JitTier::Tier2Optimized)));
    });
    group.bench_function("shared_blake3_cache_hit", |b| {
        b.iter(|| black_box(compile_cached(black_box(HOT_LOOP), JitTier::Tier2Optimized)));
    });
    group.bench_function("fresh_runtime_tier2_exec_hit", |b| {
        b.iter(|| {
            let fresh_rt = TieringRuntime::new(1, 1);
            black_box(fresh_rt.run(black_box(HOT_LOOP)))
        });
    });
    group.finish();
}

#[cfg(target_arch = "x86_64")]
criterion_group!(
    exec_benches,
    bench_tier_execution,
    bench_osr_instrumentation_tax,
    bench_tier_compile_and_dispatch,
    bench_tier2_simd_loops,
    bench_cross_runtime_compile_cache,
    bench_js_suite_tier2_exec,
    bench_js_mutator_jit,
);
#[cfg(target_arch = "x86_64")]
criterion_main!(benches, exec_benches);
#[cfg(not(target_arch = "x86_64"))]
criterion_main!(benches);
