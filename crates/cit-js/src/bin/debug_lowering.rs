//! `debug_lowering`: developer diagnostic tool that lowers a JS script (or the
//! 20-workload `benches/js_suite` corpus) to SSA IR, runs optimization and verification
//! passes, emits Tier-2 Cranelift code, and compares execution against the Boa interpreter.
extern crate cit_js as boajit;
use boajit::cli::{parse_positional_cli, PositionalCli, EXIT_USAGE};
#[cfg(target_arch = "x86_64")]
use boajit::jit::backend::CodegenBackend;
#[cfg(target_arch = "x86_64")]
use std::fs;
#[cfg(target_arch = "x86_64")]
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const HELP_TEXT: &str = "\
debug_lowering — Inspect SSA IR lowering, optimization, and Tier-2 Cranelift emission

Usage:
  debug_lowering              Audit all 20 scripts in crates/cit-js/benches/js_suite
  debug_lowering <file.js>    Dump pre/post-opt SSA IR, callees, and execution trace for <file.js>
  debug_lowering -h | --help  Print this help message
";

#[cfg(not(target_arch = "x86_64"))]
fn run_lowering(_target_path: Option<&str>) -> ExitCode {
    eprintln!("debug_lowering is an x86_64 diagnostic tool; nothing to run on this target.");
    ExitCode::SUCCESS
}

#[cfg(target_arch = "x86_64")]
fn dump_ir_func(label: &str, func: &boajit::jit::ir::IrFunction, with_meta: bool) {
    println!("--- {label} BLOCKS: {} ---", func.blocks().len());
    for (bi, block) in func.blocks().iter().enumerate() {
        println!("Block {}: params={:?}, term={:?}", bi, block.params, block.term);
        for &iv in block.insts() {
            if let Some(node) = func.node(iv) {
                if with_meta {
                    println!(
                        "  v{}: {:?} ops={:?} ty={:?} meta={:?} (bp={}, sp={}, tp={}, np={}, of={}, ne={})",
                        iv.0,
                        node.op,
                        node.operands(),
                        func.value_type(iv),
                        func.field_meta(iv),
                        func.is_bounds_proven(iv),
                        func.is_shape_proven(iv),
                        func.is_type_proven(iv),
                        func.is_non_null_proven(iv),
                        func.is_overflow_proven(iv),
                        func.is_alloc_non_escaping(iv)
                    );
                } else {
                    println!(
                        "  v{}: {:?} ops={:?} ty={:?} (bp={}, sp={}, tp={}, np={})",
                        iv.0,
                        node.op,
                        node.operands(),
                        func.value_type(iv),
                        func.is_bounds_proven(iv),
                        func.is_shape_proven(iv),
                        func.is_type_proven(iv),
                        func.is_non_null_proven(iv)
                    );
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn debug_single_file(runtime: &boajit::jit::tiering::TieringRuntime, path: &Path) -> ExitCode {
    let src = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("cannot read {}: {e}", path.display());
            return ExitCode::from(EXIT_USAGE);
        }
    };
    println!("=== SOURCE ({}) ===", path.display());
    let interp_res = boajit::differential::run_interpreter(&src);
    println!("INTERP RES: {:?}", interp_res);

    let lowered_res = boajit::jit::ir_lower::lower_script_i32(&src);
    if let Err(ref e) = lowered_res {
        eprintln!("LOWER SCRIPT ERROR: {:?}", e);
    }
    if let Ok(mut lowered) = lowered_res {
        dump_ir_func("MAIN FUNC", &lowered.func, false);
        let mut opt_func = lowered.func.clone();
        boajit::jit::opt::optimize_function(&mut opt_func);
        let cache = boajit::jit::proof_cache::ProofCache::new();
        boajit::jit::verifier::discharge_overflow_obligations(&mut opt_func, &cache);
        boajit::jit::verifier::discharge_bounds_obligations(&mut opt_func, &cache);
        boajit::jit::opt::sra_phi::mark_non_escaping_stack_allocs(
            &mut opt_func,
            &std::collections::HashMap::new(),
        );
        dump_ir_func("OPT FUNC", &opt_func, true);
        println!("--- PREHEADER BOUNDS GUARDS: {:?} ---", opt_func.preheader_bounds_guards());
        println!("--- CALLEES COUNT: {} ---", lowered.callees.len());
        for (id, callee) in &mut lowered.callees {
            dump_ir_func(&format!("CALLEE {id:?} BEFORE OPT"), callee, false);
            boajit::jit::opt::optimize_function(callee);
            let cache = boajit::jit::proof_cache::ProofCache::new();
            boajit::jit::verifier::discharge_overflow_obligations(callee, &cache);
            boajit::jit::verifier::discharge_bounds_obligations(callee, &cache);
            let crane_res = boajit::jit::backend::cranelift::CraneliftBackend::new().emit(callee);
            println!(
                "--- CALLEE {:?} BLOCKS: {}, CRANE EMIT: {:?} ---",
                id,
                callee.blocks().len(),
                crane_res.as_ref().map(|_| ())
            );
            println!(
                "--- CALLEE PREHEADER BOUNDS GUARDS: {:?} ---",
                callee.preheader_bounds_guards()
            );
            if let Err(ref e) = crane_res {
                eprintln!("    CRANE ERROR: {:?}", e);
            }
            dump_ir_func(&format!("CALLEE {id:?} AFTER OPT"), callee, false);
        }
        let crane_main_res =
            boajit::jit::backend::cranelift::CraneliftBackend::new().emit(&opt_func);
        println!("--- MAIN CRANE EMIT: {:?} ---", crane_main_res.as_ref().map(|_| ()));
        if let Err(ref e) = crane_main_res {
            eprintln!("    MAIN CRANE ERROR: {:?}", e);
        }
    }

    let res = boajit::differential::with_native_tier(
        &src,
        boajit::differential::NativeTier::Tier2Cranelift,
        |call| call(),
    );
    println!("WITH_NATIVE_TIER RES: {:?}", res);

    for i in 0..5 {
        let (jit_res, deopt, tier) = runtime.run(&src);
        println!("JIT RES [iter {}]: {:?}, deopt={}, tier={:?}", i, jit_res, deopt, tier);
    }
    ExitCode::SUCCESS
}

#[cfg(target_arch = "x86_64")]
fn run_lowering(target_path: Option<&str>) -> ExitCode {
    if let Some(arg) = target_path {
        let runtime = boajit::jit::tiering::TieringRuntime::new(1, 2);
        return debug_single_file(&runtime, Path::new(arg));
    }

    let suite_dir = if Path::new("benches/js_suite").exists() {
        PathBuf::from("benches/js_suite")
    } else {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("benches/js_suite")
    };
    let mut files: Vec<PathBuf> = match fs::read_dir(&suite_dir) {
        Ok(entries) => entries
            .filter_map(|e| e.ok().map(|entry| entry.path()))
            .filter(|p| p.extension().is_some_and(|ext| ext == "js"))
            .collect(),
        Err(e) => {
            eprintln!("cannot read suite directory {}: {e}", suite_dir.display());
            return ExitCode::FAILURE;
        }
    };
    files.sort();

    let runtime = boajit::jit::tiering::TieringRuntime::new(1, 2);
    let mut native_count = 0;
    let mut deopt_count = 0;
    for path in files {
        let name = path.file_name().unwrap().to_string_lossy();
        let src = match fs::read_to_string(&path) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("cannot read {}: {e}", path.display());
                return ExitCode::FAILURE;
            }
        };
        let lower_res = boajit::jit::ir_lower::lower_script_i32(&src);
        match lower_res {
            Ok(_) => {
                let (res, deopt, tier) = runtime.run(&src);
                if deopt {
                    deopt_count += 1;
                    println!("{name:<30} RUNTIME DEOPT (tier={tier:?}, res={res:?})");
                } else {
                    native_count += 1;
                    println!("{name:<30} NATIVE PASS (tier={tier:?}, res={res:?})");
                }
            }
            Err(e) => {
                deopt_count += 1;
                eprintln!("{name:<30} LOWER ERROR: {e:?}");
            }
        }
    }
    println!("\nTOTAL: {native_count}/20 NATIVE PASS, {deopt_count}/20 RUNTIME DEOPT");
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    match parse_positional_cli(&args, 1) {
        Ok(PositionalCli::Help) => {
            print!("{HELP_TEXT}");
            ExitCode::SUCCESS
        }
        Ok(PositionalCli::Run(pos)) => run_lowering(pos.first().map(String::as_str)),
        Err(e) => {
            eprintln!("{e}\n\n{HELP_TEXT}");
            ExitCode::from(EXIT_USAGE)
        }
    }
}
