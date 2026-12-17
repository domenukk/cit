//! Profiling & Micro-Benchmark Runner for `cit-js` and `cit-lua`.
//!
//! Measures real CodePointerTable (CFI) resolution latency, NaN-boxing value encoding,
//! real Tier-0 Boa interpreter vs. Tier-2 Cranelift native execution, and `cit-lua`
//! in-place native mutation throughput.

use std::hint::black_box;
use std::process::ExitCode;
use std::time::Instant;

use cit::FunctionKind;
use cit_js::cli::{parse_positional_cli, PositionalCli, EXIT_USAGE};
use cit_js::differential::{run_interpreter, run_jit_with};
use cit_js::jit::hotness::JitTier;
use cit_js::jit::tiering::TieringRuntime;
use cit_js::jit::value::JsValue;
use cit_js::sandbox::CodePointerTable;
#[cfg(feature = "lua-mutator")]
use cit_lua::lua::compile_lua;

const HELP_TEXT: &str = "\
profile_bench — Micro-benchmark runner for cit, cit-js, and cit-lua

Usage:
  profile_bench               Run CPT CFI, NaN-boxing, JS Tier-2, and Lua Tier-A micro-benchmarks
  profile_bench -h | --help   Print this help message
";

fn run_benchmarks() -> Result<(), Box<dyn std::error::Error>> {
    println!("============================================================");
    println!("   cit (cit-js + cit-lua) Profiling & Micro-Benchmark Suite");
    println!("============================================================\n");

    // 1. Typed Forward-Edge CFI CodePointerTable Resolution
    println!("--- 1. Typed CPT Lookup Latency ---");
    let mut cpt = CodePointerTable::new(1024);
    let dummy_code_ptr = 0x7FFF_1234_5678usize as *const u8;
    let handle = cpt
        .try_register_code_typed(dummy_code_ptr, FunctionKind::JitEntry)
        .expect("register profile bench handle");

    let cpt_iters: u64 = 10_000_000;
    let cpt_start = Instant::now();
    for _ in 0..cpt_iters {
        let resolved = cpt.get_code_ptr_typed(black_box(handle), FunctionKind::JitEntry);
        assert_eq!(resolved, Some(dummy_code_ptr));
    }
    let cpt_dur = cpt_start.elapsed();
    println!(
        "  -> 10M typed CPT lookups: {:?} ({:.3} ns/lookup)\n",
        cpt_dur,
        cpt_dur.as_nanos() as f64 / cpt_iters as f64
    );

    // 2. IEEE-754 NaN-Boxing Value Tagging
    println!("--- 2. IEEE-754 NaN-Boxing Value Tagging ---");
    let nan_iters: i32 = 10_000_000;
    let nan_start = Instant::now();
    for i in 0..nan_iters {
        let val = JsValue::from_i32(black_box(i));
        assert_eq!(val.as_i32(), Some(i));
    }
    let nan_dur = nan_start.elapsed();
    println!(
        "  -> 10M NaN-box roundtrips: {:?} ({:.3} ns/op)\n",
        nan_dur,
        nan_dur.as_nanos() as f64 / f64::from(nan_iters)
    );

    // 3. Real Tier-0 Boa Interpreter vs. Tier-2 Cranelift Native JIT
    println!("--- 3. Real cit-js Tier-0 vs Tier-2 Cranelift Scaling ---");
    for &iters in &[1_000_u32, 50_000_u32, 500_000_u32] {
        let js_src = format!(
            "var sum = 0; for (var i = 0; i < {iters}; i = i + 1) {{ sum = (sum + ((i * 3) ^ (i >> 1))) | 0; }} sum"
        );
        let t0_start = Instant::now();
        let interp_res = run_interpreter(&js_src);
        let t0_dur = t0_start.elapsed();

        let rt = TieringRuntime::new(1, 2);
        let _ = run_jit_with(&rt, &js_src);
        let _ = run_jit_with(&rt, &js_src);

        let jit_runs = 20_u32;
        let t2_start = Instant::now();
        let mut last_tier = JitTier::Tier0Interpreter;
        for _ in 0..jit_runs {
            let (jit_res, deopted, tier) = run_jit_with(&rt, black_box(&js_src));
            assert!(!deopted, "benchmark kernel must not deopt");
            assert!(interp_res.equiv(&jit_res), "Tier-2 result must match interpreter");
            last_tier = tier;
        }
        let t2_avg_ns = t2_start.elapsed().as_nanos() as f64 / f64::from(jit_runs);
        let speedup = t0_dur.as_nanos() as f64 / t2_avg_ns.max(1.0);
        println!(
            "  [{iters:>7} iters] Tier-0: {:>9.2} µs | {:?}: {:>7.2} µs | Speedup: {:>7.2}x",
            t0_dur.as_nanos() as f64 / 1_000.0,
            last_tier,
            t2_avg_ns / 1_000.0,
            speedup
        );
    }

    // 4. Real cit-lua Tier-A In-Place Mutator Throughput (when `lua-mutator` feature is enabled)
    #[cfg(feature = "lua-mutator")]
    {
        println!("\n--- 4. Real cit-lua In-Place Cranelift Mutator Throughput ---");
        let mutator = compile_lua(
            r#"
            return function(buf, max_size)
                if #buf < 8 then return buf end
                local v = cit.u32_le(buf, 1)
                return cit.patch(buf, 1, cit.pack_u32_le(v ~ 0x5a5a5a5a))
            end
            "#,
        )?;
        let mut buf = vec![0x11_u8; 256];
        let mut seed = 0x1234_5678_u64;
        let lua_iters: u64 = 100_000;
        let lua_start = Instant::now();
        for _ in 0..lua_iters {
            mutator.mutate_vec_in_place(black_box(&mut buf), 4096, &mut seed, 50_000, &[])?;
        }
        let lua_dur = lua_start.elapsed();
        println!(
            "  -> 100k in-place Lua mutations: {:?} ({:.2} ns/mutation)",
            lua_dur,
            lua_dur.as_nanos() as f64 / lua_iters as f64
        );
    }

    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    match parse_positional_cli(&args, 0) {
        Ok(PositionalCli::Help) => {
            print!("{HELP_TEXT}");
            return ExitCode::SUCCESS;
        }
        Ok(PositionalCli::Run(_)) => {}
        Err(e) => {
            eprintln!("{e}\n\n{HELP_TEXT}");
            return ExitCode::from(EXIT_USAGE);
        }
    }
    match run_benchmarks() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("profile_bench failed: {e}");
            ExitCode::FAILURE
        }
    }
}
