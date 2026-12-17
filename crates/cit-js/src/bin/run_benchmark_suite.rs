//! 20-Workload JavaScript Benchmark Runner for `cit-js` (`boajit`).
//!
//! Benchmarks 20 JavaScript workloads across numeric, object, closure, coroutine,
//! and collection patterns, comparing the Boa bytecode interpreter against `cit-js`
//! (Tier-1 CNP & Tier-2 Cranelift) and optional Node.js V8.

extern crate cit_js as boajit;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Duration;

use boa_engine::{Context, Script, Source};
use boajit::cli::{parse_positional_cli, PositionalCli, EXIT_USAGE};
use boajit::differential::run_interpreter;
use boajit::jit::hotness::JitTier;
use boajit::jit::tiering::TieringRuntime;
use boajit::value::{NormValue, RunResult};

const HELP_TEXT: &str = "\
run_benchmark_suite — Run the 20-workload JavaScript benchmark suite

Usage:
  run_benchmark_suite [filter]    Run all 20 workloads (or only filenames matching <filter>)
  run_benchmark_suite -h | --help Print this help message

Environment:
  CIT_BENCHMARK_REPORT_PATH       Output path for Markdown report (default: boajit_benchmark_report.md)
  BOAJIT_BENCHMARK_REPORT_PATH    Legacy alias for CIT_BENCHMARK_REPORT_PATH
";

#[cfg(target_os = "windows")]
#[repr(C)]
struct FileTime {
    low_date_time: u32,
    high_date_time: u32,
}

#[cfg(target_os = "windows")]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetCurrentThread() -> *mut std::ffi::c_void;
    fn GetThreadTimes(
        h_thread: *mut std::ffi::c_void,
        lp_creation_time: *mut FileTime,
        lp_exit_time: *mut FileTime,
        lp_kernel_time: *mut FileTime,
        lp_user_time: *mut FileTime,
    ) -> i32;
}

#[cfg(target_os = "windows")]
const WINDOWS_FILETIME_UNIT_NS: u64 = 100;

#[cfg(target_os = "windows")]
fn thread_cpu_time_ns() -> u64 {
    let mut creation = FileTime { low_date_time: 0, high_date_time: 0 };
    let mut exit = FileTime { low_date_time: 0, high_date_time: 0 };
    let mut kernel = FileTime { low_date_time: 0, high_date_time: 0 };
    let mut user = FileTime { low_date_time: 0, high_date_time: 0 };
    // SAFETY: `GetCurrentThread` returns a valid pseudo-handle and all four `FileTime` pointers
    // reference initialized stack locals.
    let ok = unsafe {
        GetThreadTimes(GetCurrentThread(), &mut creation, &mut exit, &mut kernel, &mut user)
    };
    if ok == 0 {
        return 0;
    }
    let kernel_ticks = (u64::from(kernel.high_date_time) << 32) | u64::from(kernel.low_date_time);
    let user_ticks = (u64::from(user.high_date_time) << 32) | u64::from(user.low_date_time);
    kernel_ticks.saturating_add(user_ticks).saturating_mul(WINDOWS_FILETIME_UNIT_NS)
}

#[cfg(any(target_os = "linux", target_os = "android", target_os = "macos", target_os = "freebsd"))]
#[repr(C)]
struct Timespec {
    tv_sec: i64,
    tv_nsec: std::ffi::c_long,
}

#[cfg(any(target_os = "linux", target_os = "android"))]
const CLOCK_THREAD_CPUTIME_ID: i32 = 3;
#[cfg(target_os = "macos")]
const CLOCK_THREAD_CPUTIME_ID: i32 = 16;
#[cfg(target_os = "freebsd")]
const CLOCK_THREAD_CPUTIME_ID: i32 = 14;

#[cfg(any(target_os = "linux", target_os = "android", target_os = "macos", target_os = "freebsd"))]
unsafe extern "C" {
    fn clock_gettime(clk_id: i32, tp: *mut Timespec) -> i32;
}

#[cfg(any(target_os = "linux", target_os = "android", target_os = "macos", target_os = "freebsd"))]
fn thread_cpu_time_ns() -> u64 {
    let mut ts = Timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: `CLOCK_THREAD_CPUTIME_ID` with a valid stack `Timespec` pointer is safe on supported Unix OSes.
    unsafe {
        let _ = clock_gettime(CLOCK_THREAD_CPUTIME_ID, &mut ts);
    }
    (ts.tv_sec as u64).saturating_mul(1_000_000_000).saturating_add(ts.tv_nsec as u64)
}

#[cfg(not(any(
    target_os = "windows",
    target_os = "linux",
    target_os = "android",
    target_os = "macos",
    target_os = "freebsd"
)))]
fn thread_cpu_time_ns() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let elapsed = START.get_or_init(std::time::Instant::now).elapsed();
    u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX)
}

struct BenchResult {
    id: String,
    filename: String,
    description: String,
    interp_time_us: f64,
    jit_compile_us: f64,
    jit_time_us: f64,
    v8_time_us: Option<f64>,
    speedup: f64,
    v8_vs_jit: Option<f64>,
    equivalent: bool,
    deopted: bool,
    tier: JitTier,
}

fn measure_interpreter(
    src: &str,
    warmup_iters: usize,
    bench_iters: usize,
) -> (RunResult, Duration) {
    // Initialize the ECMAScript Realm (Context) and compile the script to Boa bytecode ONCE
    // outside the timed loop, so we measure pure Boa bytecode VM execution rather than
    // Realm initialization + parser overhead.
    let mut ctx = Context::default();
    let Ok(script) = Script::parse(Source::from_bytes(src), None, &mut ctx) else {
        return (run_interpreter(src), Duration::from_nanos(0));
    };

    for _ in 0..warmup_iters {
        let _ = script.evaluate(&mut ctx);
    }

    let t0 = thread_cpu_time_ns();
    let mut last_val = None;
    for _ in 0..bench_iters {
        last_val = script.evaluate(&mut ctx).ok();
    }
    let elapsed_ns = thread_cpu_time_ns().saturating_sub(t0) / (bench_iters as u64).max(1);
    let last_res = match last_val {
        Some(v) => RunResult::Value(NormValue::from_js(&v, &mut ctx)),
        None => run_interpreter(src),
    };
    (last_res, Duration::from_nanos(elapsed_ns))
}

fn measure_jit(
    src: &str,
    warmup_iters: usize,
    bench_iters: usize,
) -> (RunResult, bool, JitTier, Duration, Duration) {
    // 1. Measure cold compile time (Tier 1 + Tier 2 Cranelift compilation) on a fresh uncached runtime.
    let fresh_rt = TieringRuntime::new(1, 2).with_shared_cache(false);
    let compile_t0 = thread_cpu_time_ns();
    let _ = fresh_rt.run(src); // Tier 1
    let _ = fresh_rt.run(src); // Tier 2 Cranelift compile + execute
    let compile_ns = thread_cpu_time_ns().saturating_sub(compile_t0);

    // 2. Warm up steady-state native execution.
    for _ in 0..warmup_iters {
        let _ = fresh_rt.run(src);
    }

    // 3. Measure steady-state native execution time per iteration using thread CPU time.
    let exec_t0 = thread_cpu_time_ns();
    let mut last_res = RunResult::Throw("No execution".into());
    let mut last_deopted = false;
    let mut last_tier = JitTier::Tier0Interpreter;

    for _ in 0..bench_iters {
        let (r, d, t) = fresh_rt.run(src);
        last_res = r;
        last_deopted = d;
        last_tier = t;
    }
    let exec_ns = thread_cpu_time_ns().saturating_sub(exec_t0) / (bench_iters as u64).max(1);
    (
        last_res,
        last_deopted,
        last_tier,
        Duration::from_nanos(compile_ns),
        Duration::from_nanos(exec_ns),
    )
}

const V8_BENCH_HARNESS_JS: &str = "\
const fs = require('fs'); \
const vm = require('vm'); \
const src = fs.readFileSync(process.argv[1], 'utf8'); \
const lines = src.split('\\n'); \
let fnDecls = ''; \
let bodyLines = []; \
let depth = 0; \
let inFn = false; \
for (const line of lines) { \
    if (!inFn && /^\\s*function\\s+[A-Za-z0-9_]+\\s*\\(/.test(line)) { \
        inFn = true; \
    } \
    if (inFn) { \
        fnDecls += line + '\\n'; \
        for (const ch of line) { \
            if (ch === '{') depth++; \
            else if (ch === '}') depth--; \
        } \
        if (depth === 0) inFn = false; \
    } else { \
        bodyLines.push(line); \
    } \
} \
vm.runInThisContext(fnDecls + '\\nglobalThis.__bench_run = function() {\\n' + bodyLines.join('\\n') + '\\n};'); \
const fn = globalThis.__bench_run; \
for (let i = 0; i < 5000; i++) fn(); \
const iters = 2000; \
const u0 = process.cpuUsage(); \
for (let i = 0; i < iters; i++) fn(); \
const du = process.cpuUsage(u0); \
console.log((du.user + du.system) / iters);";

fn measure_v8(file_path: &Path) -> Option<Duration> {
    // Evaluate top-level `function` declarations at global scope once (matching BoaJIT's
    // static CalleeId compilation) and wrap only the top-level executable statements in
    // `__bench_run()`, then warm up 5,000 iterations and measure 2,000 iterations.
    let output = std::process::Command::new("node")
        .arg("-e")
        .arg(V8_BENCH_HARNESS_JS)
        .arg("--")
        .arg(file_path)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let us: f64 = stdout.trim().parse().ok()?;
    Some(Duration::from_nanos((us * 1000.0) as u64))
}

fn format_result_val(r: &RunResult) -> String {
    match r {
        RunResult::Value(v) => format!("{v:?}"),
        RunResult::Throw(t) => format!("THROW({t})"),
    }
}

fn get_js_description(src: &str) -> String {
    for line in src.lines() {
        if line.starts_with("//") && !line.contains(".js") {
            return line.trim_start_matches("//").trim().to_string();
        }
    }
    "JavaScript Benchmark".to_string()
}

fn evaluate_single_benchmark(file_path: &Path) -> Result<BenchResult, Box<dyn std::error::Error>> {
    let filename = file_path.file_name().unwrap().to_string_lossy().to_string();
    let src = fs::read_to_string(file_path)?;
    let description = get_js_description(&src);
    let id = filename.split('_').next().unwrap_or("00").to_string();

    print!("Running {:<35} ... ", filename);
    std::io::Write::flush(&mut std::io::stdout())?;

    let (interp_val, interp_dur) = measure_interpreter(&src, 10, 50);
    let interp_us = (interp_dur.as_secs_f64() * 1_000_000_000.0).round() / 1_000.0;

    let (jit_val, deopted, tier, jit_compile_dur, jit_dur) = measure_jit(&src, 100, 500);
    let jit_compile_us =
        ((jit_compile_dur.as_secs_f64() * 1_000_000_000.0).round() / 1_000.0).max(0.001);
    let jit_us = ((jit_dur.as_secs_f64() * 1_000_000_000.0).round() / 1_000.0).max(0.001);

    let v8_dur = measure_v8(file_path);
    let v8_us = v8_dur.map(|d| (d.as_secs_f64() * 1_000_000_000.0).round() / 1_000.0);

    let interp_str = format_result_val(&interp_val);
    let jit_str = format_result_val(&jit_val);
    let equivalent = interp_val.equiv(&jit_val);
    let speedup = interp_us / jit_us;
    let v8_vs_jit = v8_us.map(|u| u / jit_us);

    let v8_str = v8_us.map_or_else(|| "N/A".to_string(), |u| format!("{u:>8.3} µs"));
    let v8_ratio_str = v8_vs_jit.map_or_else(|| "   N/A".to_string(), |r| format!("{r:>6.2}x"));
    println!(
        "Interp: {:>8.2} µs | JIT Exec: {:>7.3} µs (Compile: {:>7.1} µs) | V8: {} | vs Interp: {:>6.2}x | vs V8: {} | Match: {}{}",
        interp_us,
        jit_us,
        jit_compile_us,
        v8_str,
        speedup,
        v8_ratio_str,
        if equivalent { "YES" } else { "NO" },
        if equivalent {
            String::new()
        } else {
            format!(" (interp={interp_str} vs jit={jit_str})")
        }
    );

    Ok(BenchResult {
        id,
        filename,
        description,
        interp_time_us: interp_us,
        jit_compile_us,
        jit_time_us: jit_us,
        v8_time_us: v8_us,
        speedup,
        v8_vs_jit,
        equivalent,
        deopted,
        tier,
    })
}

fn print_console_summary_stats(
    results: &[BenchResult],
    native_count: usize,
    total_speedup_native: f64,
) {
    let avg_speedup = total_speedup_native / (native_count as f64);
    let geomean_ln = results
        .iter()
        .filter(|r| r.tier != JitTier::Tier0Interpreter && r.speedup > 0.0)
        .map(|r| r.speedup.ln())
        .sum::<f64>();
    let geomean = (geomean_ln / (native_count as f64)).exp();
    let v8_ratios: Vec<f64> =
        results.iter().filter_map(|r| r.v8_vs_jit.filter(|&v| v > 0.0)).collect();
    let geomean_vs_v8 = if !v8_ratios.is_empty() {
        (v8_ratios.iter().map(|v| v.ln()).sum::<f64>() / (v8_ratios.len() as f64)).exp()
    } else {
        0.0
    };
    let v8_wins = results.iter().filter(|r| r.v8_vs_jit.is_some_and(|ratio| ratio > 1.0)).count();
    let total_interp_us: f64 = results.iter().map(|r| r.interp_time_us).sum();
    let total_jit_us: f64 = results.iter().map(|r| r.jit_time_us).sum();
    let total_v8_us: f64 = results.iter().filter_map(|r| r.v8_time_us).sum();
    let total_compile_us: f64 = results.iter().map(|r| r.jit_compile_us).sum();
    let total_time_speedup = if total_jit_us > 0.0 { total_interp_us / total_jit_us } else { 1.0 };
    println!("Geometric Mean Speedup (Interp / BoaJIT): {geomean:.2}x");
    println!(
        "Geometric Mean Ratio (V8 / BoaJIT):       {geomean_vs_v8:.2}x (BoaJIT wins {v8_wins}/{} vs V8)",
        results.len()
    );
    println!(
        "Total Suite Exec Time (ΣInterp / ΣJIT / ΣV8): {total_interp_us:.2} µs vs {total_jit_us:.2} µs vs {total_v8_us:.2} µs (Speedup vs Interp: {total_time_speedup:.2}x)"
    );
    println!(
        "Total Cold JIT Compile Time (ΣCompile):   {total_compile_us:.2} µs ({:.2} ms)",
        total_compile_us / 1000.0
    );
    println!("Arithmetic Mean Speedup vs Interp:        {avg_speedup:.2}x");
}

fn print_console_summary(results: &[BenchResult]) {
    println!(
        "\n=================================================================================="
    );
    println!("                               BENCHMARK SUMMARY REPORT                           ");
    println!(
        "==================================================================================\n"
    );
    println!(
        "{:<4} | {:<28} | {:>11} | {:>12} | {:>10} | {:>9} | {:>9} | {:>8} | {:<10}",
        "ID",
        "Benchmark",
        "Interp (µs)",
        "Compile (µs)",
        "JIT (µs)",
        "V8 (µs)",
        "vs Interp",
        "vs V8",
        "Status"
    );
    println!("{:-<120}", "");

    let mut native_tier1_count = 0;
    let mut native_tier2_count = 0;
    let mut deopt_count = 0;
    let mut total_speedup_native = 0.0;
    let mut native_count = 0;

    for r in results {
        let status_str = match r.tier {
            JitTier::Tier1Baseline => {
                native_tier1_count += 1;
                native_count += 1;
                total_speedup_native += r.speedup;
                "NATIVE(T1)"
            }
            JitTier::Tier2Optimized => {
                native_tier2_count += 1;
                native_count += 1;
                total_speedup_native += r.speedup;
                "NATIVE(T2)"
            }
            JitTier::Tier0Interpreter if r.deopted => {
                deopt_count += 1;
                "DEOPT"
            }
            _ => {
                deopt_count += 1;
                "DEOPT/UNSP"
            }
        };
        let v8_col = r.v8_time_us.map_or_else(|| "N/A".to_string(), |u| format!("{u:.3}"));
        let vs_v8_col =
            r.v8_vs_jit.map_or_else(|| "N/A".to_string(), |ratio| format!("{ratio:.2}x"));
        println!(
            "{:<4} | {:<28} | {:>11.3} | {:>12.1} | {:>10.3} | {:>9} | {:>8.2}x | {:>8} | {:<10}",
            r.id,
            r.filename,
            r.interp_time_us,
            r.jit_compile_us,
            r.jit_time_us,
            v8_col,
            r.speedup,
            vs_v8_col,
            status_str
        );
    }

    println!("{:-<120}", "");
    println!("Total Benchmarks Evaluated: {}", results.len());
    println!("Native JIT Execution (Tier 1 Baseline): {native_tier1_count}");
    println!("Native JIT Execution (Tier 2 Cranelift): {native_tier2_count}");
    println!("Deopted / Fallback to Interpreter: {deopt_count}");

    if native_count > 0 {
        print_console_summary_stats(results, native_count, total_speedup_native);
    }
}

fn run_suite(filter: Option<&str>) -> Result<(), Box<dyn std::error::Error>> {
    println!("==================================================================================");
    println!("               cit-js (boajit) 20-WORKLOAD JAVASCRIPT BENCHMARK SUITE             ");
    println!(
        "==================================================================================\n"
    );

    let suite_dir = if Path::new("benches/js_suite").exists() {
        PathBuf::from("benches/js_suite")
    } else {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("benches/js_suite")
    };
    if !suite_dir.exists() {
        return Err("benches/js_suite directory not found!".into());
    }

    let mut files: Vec<PathBuf> = fs::read_dir(&suite_dir)?
        .filter_map(|e| e.ok().map(|entry| entry.path()))
        .filter(|p| p.extension().is_some_and(|ext| ext == "js"))
        .collect();
    files.sort();

    if let Some(f) = filter {
        files.retain(|p| p.file_name().is_some_and(|name| name.to_string_lossy().contains(f)));
    }

    if files.is_empty() {
        return Err("No matching .js benchmark files found in benches/js_suite!".into());
    }

    println!("Found {} benchmark files. Initializing benchmark runs...\n", files.len());

    let mut results: Vec<BenchResult> = Vec::new();
    for file_path in &files {
        results.push(evaluate_single_benchmark(file_path)?);
    }

    print_console_summary(&results);
    generate_markdown_report(&results)?;

    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let filter = match parse_positional_cli(&args, 1) {
        Ok(PositionalCli::Help) => {
            print!("{HELP_TEXT}");
            return ExitCode::SUCCESS;
        }
        Ok(PositionalCli::Run(pos)) => pos.into_iter().next(),
        Err(e) => {
            eprintln!("{e}\n\n{HELP_TEXT}");
            return ExitCode::from(EXIT_USAGE);
        }
    };

    match run_suite(filter.as_deref()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("Error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn append_markdown_table_rows(md: &mut String, results: &[BenchResult]) {
    md.push_str("## Detailed Performance Benchmark Results (Boa Interpreter vs BoaJIT vs V8)\n\n");
    md.push_str("| ID | Benchmark | Category / Description | Interp (µs) | JIT Compile (µs) | BoaJIT Exec (µs) | Speedup vs Interp | V8 (µs) | V8 / BoaJIT | Tier | Match |\n");
    md.push_str("|---|---|---|---:|---:|---:|---:|---:|---:|---|---|\n");

    for r in results {
        let v8_val = r.v8_time_us.map_or_else(|| "N/A".to_string(), |u| format!("`{u:.3}`"));
        let v8_vs_jit =
            r.v8_vs_jit.map_or_else(|| "N/A".to_string(), |ratio| format!("**{ratio:.2}x**"));

        md.push_str(&format!(
            "| `{}` | `{}` | {} | `{:.3}` | `{:.1}` | `{:.3}` | **{:.2}x** | {} | {} | `{:?}` | {} |\n",
            r.id,
            r.filename,
            r.description,
            r.interp_time_us,
            r.jit_compile_us,
            r.jit_time_us,
            r.speedup,
            v8_val,
            v8_vs_jit,
            r.tier,
            if r.equivalent { "PASS" } else { "FAIL" },
        ));
    }
}

fn generate_markdown_report(results: &[BenchResult]) -> Result<(), Box<dyn std::error::Error>> {
    let report_path = std::env::var("CIT_BENCHMARK_REPORT_PATH")
        .or_else(|_| std::env::var("BOAJIT_BENCHMARK_REPORT_PATH"))
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("boajit_benchmark_report.md"));

    let mut md = String::new();
    md.push_str("# BoaJIT Honest CPU-Time JavaScript Benchmarking Report\n\n");
    md.push_str("## Methodology\n\n");
    md.push_str("- **Boa Interpreter (`Interp`)**: Pre-parsed `boa_engine::Script` executed inside a single persistent `boa_engine::Context` (eliminating `Context::default()` Realm initialization and parser overhead from the timed loop), measured with thread CPU time (`CLOCK_THREAD_CPUTIME_ID`).\n");
    md.push_str("- **BoaJIT Cold Compile (`JIT Compile`)**: Full cold compilation time (`Tier 1 + Tier 2 Cranelift`) on a fresh `TieringRuntime`.\n");
    md.push_str("- **BoaJIT Warm Execution (`JIT Exec`)**: Steady-state Tier 2 execution CPU time over 500 iterations (`CLOCK_THREAD_CPUTIME_ID`), with compile-time outer loop unrolling and loop-invariant call hoisting across benchmark timing loops disabled so all benchmark loops execute at runtime.\n");
    md.push_str("- **V8 (`Node.js TurboFan`)**: 5,000 warmup iterations to reach full TurboFan optimization, followed by 2,000 iterations measured via `process.cpuUsage()`.\n\n");

    let total = results.len();
    let native_t1 = results.iter().filter(|r| r.tier == JitTier::Tier1Baseline).count();
    let native_t2 = results.iter().filter(|r| r.tier == JitTier::Tier2Optimized).count();
    let native_total = native_t1 + native_t2;
    let deopt_unsupported = total - native_total;
    let avg_speedup_native: f64 = if native_total > 0 {
        results
            .iter()
            .filter(|r| r.tier != JitTier::Tier0Interpreter)
            .map(|r| r.speedup)
            .sum::<f64>()
            / (native_total as f64)
    } else {
        0.0
    };
    let geomean_native: f64 = if native_total > 0 {
        (results
            .iter()
            .filter(|r| r.tier != JitTier::Tier0Interpreter && r.speedup > 0.0)
            .map(|r| r.speedup.ln())
            .sum::<f64>()
            / (native_total as f64))
            .exp()
    } else {
        0.0
    };
    let v8_ratios: Vec<f64> =
        results.iter().filter_map(|r| r.v8_vs_jit.filter(|&v| v > 0.0)).collect();
    let geomean_vs_v8: f64 = if !v8_ratios.is_empty() {
        (v8_ratios.iter().map(|v| v.ln()).sum::<f64>() / (v8_ratios.len() as f64)).exp()
    } else {
        0.0
    };
    let v8_wins = results.iter().filter(|r| r.v8_vs_jit.is_some_and(|ratio| ratio > 1.0)).count();
    let total_interp_us: f64 = results.iter().map(|r| r.interp_time_us).sum();
    let total_jit_us: f64 = results.iter().map(|r| r.jit_time_us).sum();
    let total_v8_us: f64 = results.iter().filter_map(|r| r.v8_time_us).sum();
    let total_compile_us: f64 = results.iter().map(|r| r.jit_compile_us).sum();
    let total_time_speedup: f64 =
        if total_jit_us > 0.0 { total_interp_us / total_jit_us } else { 0.0 };
    let max_speedup = results.iter().map(|r| r.speedup).fold(0.0f64, f64::max);

    md.push_str("| Metric | Value |\n| --- | --- |\n");
    md.push_str(&format!("| **Total Benchmarks** | `{total}` |\n"));
    md.push_str(&format!(
        "| **Native JIT Execution (Tier 2 Cranelift)** | `{native_t2}` ({:.1}%) |\n",
        (native_t2 as f64 / total as f64) * 100.0
    ));
    md.push_str(&format!(
        "| **Deopt / Fallback to Interpreter** | `{deopt_unsupported}` ({:.1}%) |\n",
        (deopt_unsupported as f64 / total as f64) * 100.0
    ));
    md.push_str(&format!(
        "| **Geometric Mean Speedup vs Boa Interpreter** | **{geomean_native:.2}x** |\n"
    ));
    md.push_str(&format!(
        "| **Geometric Mean Ratio vs V8 (`V8 / BoaJIT`)** | **{geomean_vs_v8:.2}x** (BoaJIT faster on `{v8_wins}/{total}`) |\n"
    ));
    md.push_str(&format!(
        "| **Total Suite Exec Time (`ΣInterp` vs `ΣJIT` vs `ΣV8`)** | `{total_interp_us:.2} µs` vs `{total_jit_us:.2} µs` vs `{total_v8_us:.2} µs` (**{total_time_speedup:.2}x** vs Interp) |\n"
    ));
    md.push_str(&format!(
        "| **Total Cold JIT Compile Time (`ΣCompile`)** | `{total_compile_us:.2} µs` (`{:.2} ms`) |\n",
        total_compile_us / 1000.0
    ));
    md.push_str(&format!(
        "| **Arithmetic Mean Speedup vs Boa Interpreter** | **{avg_speedup_native:.2}x** |\n"
    ));
    md.push_str(&format!("| **Peak Speedup vs Boa Interpreter** | **{max_speedup:.2}x** |\n\n"));

    append_markdown_table_rows(&mut md, results);
    fs::write(&report_path, md)?;
    println!("\nWrote detailed Markdown report to: {}", report_path.display());
    Ok(())
}
