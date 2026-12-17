//! `cit-js` command-line interface.
//!
//! Supports direct expression evaluation as well as the differential test driver:
//! - `cit-js -e "<expr>"`               — compile and evaluate a JS expression via Tier-2 JIT.
//! - `cit-js <file.js>`                 — compile and evaluate a JS file via Tier-2 JIT.
//! - `cit-js diff <file.js>`            — run interpreter and JIT; exit 0 iff equivalent.
//! - `cit-js run --interp <file.js>`    — run only the Boa interpreter.
//! - `cit-js run --jit <file.js>`       — run via the adaptive JIT runtime.

use std::process::ExitCode;

use cit_js::cli::{parse_cit_js_cli, CitJsCommand, RunMode, EXIT_USAGE};
use cit_js::differential::{run_both_with, run_interpreter, run_jit, run_jit_with};
use cit_js::jit::tiering::TieringRuntime;
use cit_js::value::RunResult;

const HELP_TEXT: &str = "\
cit-js — JavaScript JIT CLI (Boa interpreter + Tier-1 CNP + Tier-2 Cranelift)

Usage:
  cit-js -e \"<expr>\"                Evaluate a JavaScript expression via Tier-2 JIT
  cit-js <file.js>                  Evaluate a JavaScript file via Tier-2 JIT
  cit-js diff <file.js>             Compare Boa interpreter vs. JIT; exit 0 iff equivalent
  cit-js run --interp <file.js>     Execute on the Tier-0 Boa interpreter only
  cit-js run --jit <file.js>        Execute via the adaptive TieringRuntime
  cit-js -h | --help                Print this help message
";

fn read(path: &str) -> Result<String, String> {
    std::fs::read_to_string(path).map_err(|e| format!("cannot read {path}: {e}"))
}

fn print_result(label: &str, r: &RunResult) {
    match r {
        RunResult::Value(v) => println!("{label}: value {v:?}"),
        RunResult::Throw(t) => println!("{label}: throw {t}"),
    }
}

fn run_eval_source(src: &str) -> ExitCode {
    let rt = TieringRuntime::new(1, 2);
    let _warmup = run_jit_with(&rt, src);
    let (res, deopted, tier) = run_jit_with(&rt, src);
    match res {
        RunResult::Value(v) => {
            println!("{v:?} (tier={tier:?}, deopted={deopted})");
            ExitCode::SUCCESS
        }
        RunResult::Throw(t) => {
            eprintln!("throw: {t}");
            ExitCode::FAILURE
        }
    }
}

fn run_diff(path: &str) -> ExitCode {
    let src = match read(path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(EXIT_USAGE);
        }
    };
    let rt = TieringRuntime::new(1, 2);
    let _warmup = run_jit_with(&rt, &src);
    let o = run_both_with(&rt, &src);
    print_result("interp", &o.interp);
    print_result("jit", &o.jit);
    println!("deopted={} tier={:?} equivalent={}", o.deopted, o.tier, o.equivalent);
    if o.equivalent {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn run_single(mode: RunMode, path: &str) -> ExitCode {
    let src = match read(path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(EXIT_USAGE);
        }
    };
    match mode {
        RunMode::Interpreter => {
            print_result("interp", &run_interpreter(&src));
            ExitCode::SUCCESS
        }
        RunMode::Jit => {
            let (r, deopted, tier) = run_jit(&src);
            print_result("jit", &r);
            println!("deopted={deopted} tier={tier:?}");
            ExitCode::SUCCESS
        }
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    match parse_cit_js_cli(&args) {
        Ok(CitJsCommand::Help) => {
            print!("{HELP_TEXT}");
            ExitCode::SUCCESS
        }
        Ok(CitJsCommand::Eval { expr }) => run_eval_source(&expr),
        Ok(CitJsCommand::File { path }) => match read(&path) {
            Ok(src) => run_eval_source(&src),
            Err(e) => {
                eprintln!("{e}");
                ExitCode::from(EXIT_USAGE)
            }
        },
        Ok(CitJsCommand::Diff { path }) => run_diff(&path),
        Ok(CitJsCommand::Run { mode, path }) => run_single(mode, &path),
        Err(msg) => {
            eprintln!("{msg}");
            ExitCode::from(EXIT_USAGE)
        }
    }
}
