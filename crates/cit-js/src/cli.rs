//! Shared command-line argument parsing and `--seed` helpers for `cit-js` binaries.

/// Standard exit code for command-line usage errors across `cit-js` binaries.
pub const EXIT_USAGE: u8 = 2;

/// Execution mode for `cit-js run`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunMode {
    /// Execute only on the Tier-0 Boa interpreter (`--interp`).
    Interpreter,
    /// Execute via the adaptive JIT runtime (`--jit`).
    Jit,
}

/// Parsed command for the primary `cit-js` CLI binary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CitJsCommand {
    /// Print `--help` / `-h` usage text to `stdout` and exit `0`.
    Help,
    /// Evaluate an inline expression (`cit-js -e "<expr>"` or `cit-js --eval "<expr>"`).
    Eval {
        /// JavaScript source expression passed on the command line.
        expr: String,
    },
    /// Evaluate a script file via Tier-2 JIT (`cit-js <file.js>`).
    File {
        /// Path to the JavaScript file.
        path: String,
    },
    /// Differential interpreter-vs-JIT comparison (`cit-js diff <file.js>`).
    Diff {
        /// Path to the JavaScript file.
        path: String,
    },
    /// Single-engine execution (`cit-js run --interp|--jit <file.js>`).
    Run {
        /// Selected execution engine.
        mode: RunMode,
        /// Path to the JavaScript file.
        path: String,
    },
}

/// Parsed action for positional CLIs (`profile_bench`, `run_benchmark_suite`, `debug_lowering`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PositionalCli {
    /// `-h` or `--help` was requested anywhere in the command line.
    Help,
    /// Validated positional arguments (`len() <= max_positionals`).
    Run(Vec<String>),
}

/// Parses a `--seed` value as decimal `u64`, or hexadecimal when prefixed with `0x` or `0X`.
///
/// # Errors
///
/// Returns a descriptive error message if `raw` is empty, has duplicate/invalid prefixes,
/// contains a leading `+` or `-`, or overflows `u64`.
pub fn parse_seed_u64(raw: &str) -> Result<u64, String> {
    let parsed = if let Some(hex) = raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X")) {
        if hex.starts_with('+') {
            return Err(format!("invalid --seed value: {raw}"));
        }
        u64::from_str_radix(hex, 16)
    } else {
        if raw.starts_with('+') {
            return Err(format!("invalid --seed value: {raw}"));
        }
        raw.parse::<u64>()
    };
    parsed.map_err(|_| format!("invalid --seed value: {raw}"))
}

/// Extracts the value argument immediately following `args[idx]` for `flag`.
///
/// # Errors
///
/// Returns an error if no argument follows `args[idx]`.
pub fn require_flag_value<'a>(
    args: &'a [String],
    idx: usize,
    flag: &str,
) -> Result<&'a str, String> {
    args.get(idx + 1).map(String::as_str).ok_or_else(|| format!("missing value for {flag}"))
}

/// Parses a typed value argument immediately following `args[idx]` for `flag`.
///
/// # Errors
///
/// Returns an error if `flag` is missing its value or parsing fails.
pub fn parse_flag_value<T: std::str::FromStr>(
    args: &[String],
    idx: usize,
    flag: &str,
) -> Result<T, String> {
    let raw = require_flag_value(args, idx, flag)?;
    raw.parse::<T>().map_err(|_| format!("invalid {flag}: {raw}"))
}

/// Parses `--seed <u64|0xhex>` at `args[idx]`.
///
/// # Errors
///
/// Returns an error if `--seed` is missing its value or the value fails [`parse_seed_u64`].
pub fn parse_flag_seed(args: &[String], idx: usize) -> Result<u64, String> {
    let raw = require_flag_value(args, idx, "--seed")?;
    parse_seed_u64(raw)
}

/// Stores `val` into `slot` if unset, or rejects a repeated `flag`.
///
/// # Errors
///
/// Returns `Err("duplicate option: <flag>")` when `slot` is already `Some(_)`.
pub fn set_flag_once<T>(slot: &mut Option<T>, flag: &str, val: T) -> Result<(), String> {
    if slot.is_some() {
        return Err(format!("duplicate option: {flag}"));
    }
    *slot = Some(val);
    Ok(())
}

/// Scans `args[1..]` for a top-level `-h` or `--help` flag, skipping values consumed by
/// flags in `value_flags` and stopping at `--`.
#[must_use]
pub fn has_help_flag(args: &[String], value_flags: &[&str]) -> bool {
    let mut i = 1;
    while i < args.len() {
        let tok = args[i].as_str();
        if tok == "--" {
            break;
        }
        if tok == "-h" || tok == "--help" {
            return true;
        }
        if value_flags.contains(&tok) {
            i += 2;
            continue;
        }
        i += 1;
    }
    false
}

fn collect_positionals(slice: &[String], max_positionals: usize) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    let mut after_dd = false;
    for tok in slice {
        let s = tok.as_str();
        if !after_dd && s == "--" {
            after_dd = true;
            continue;
        }
        if !after_dd && s.starts_with('-') && s != "-" {
            return Err(format!("unknown option: {s}"));
        }
        if out.len() >= max_positionals {
            return Err(format!("unexpected argument: {s}"));
        }
        out.push(tok.clone());
    }
    Ok(out)
}

/// Parses a CLI accepting `-h`/`--help` and up to `max_positionals` positional arguments.
///
/// # Errors
///
/// Returns an error on any unknown `-flag` or extra positional argument beyond `max_positionals`.
pub fn parse_positional_cli(
    args: &[String],
    max_positionals: usize,
) -> Result<PositionalCli, String> {
    if has_help_flag(args, &[]) {
        return Ok(PositionalCli::Help);
    }
    let slice = args.get(1..).unwrap_or(&[]);
    collect_positionals(slice, max_positionals).map(PositionalCli::Run)
}

fn parse_run_subcommand(rest: &[String]) -> Result<CitJsCommand, String> {
    const RUN_USAGE: &str = "usage: cit-js run --interp|--jit <file.js>";
    let mut mode: Option<RunMode> = None;
    let mut path: Option<String> = None;
    let mut after_dd = false;
    for tok in rest {
        let s = tok.as_str();
        if !after_dd && s == "--" {
            after_dd = true;
            continue;
        }
        if !after_dd && (s == "--interp" || s == "--jit") {
            if mode.is_some() {
                return Err(format!("conflicting mode option: {s}\n{RUN_USAGE}"));
            }
            mode = Some(if s == "--interp" { RunMode::Interpreter } else { RunMode::Jit });
        } else if !after_dd && s.starts_with('-') && s != "-" {
            return Err(format!("unknown option: {s}\n{RUN_USAGE}"));
        } else if path.is_some() {
            return Err(format!("unexpected argument: {s}\n{RUN_USAGE}"));
        } else {
            path = Some(tok.clone());
        }
    }
    let (Some(mode), Some(path)) = (mode, path) else {
        return Err(RUN_USAGE.to_string());
    };
    Ok(CitJsCommand::Run { mode, path })
}

/// Parses arguments for the primary `cit-js` binary.
///
/// # Errors
///
/// Returns a usage error string on missing arguments, unknown flags, or extra trailing tokens.
pub fn parse_cit_js_cli(args: &[String]) -> Result<CitJsCommand, String> {
    const TOP_USAGE: &str =
        "usage: cit-js <-e <expr> | <file.js> | diff <file.js> | run --interp|--jit <file.js>>";
    if has_help_flag(args, &["-e", "--eval"]) {
        return Ok(CitJsCommand::Help);
    }
    match args.get(1).map(String::as_str) {
        None => Err(TOP_USAGE.to_string()),
        Some("-e" | "--eval") => {
            let Some(expr) = args.get(2) else {
                return Err("usage: cit-js -e \"<expr>\"".to_string());
            };
            if let Some(extra) = args.get(3) {
                return Err(format!("unexpected argument: {extra}\nusage: cit-js -e \"<expr>\""));
            }
            Ok(CitJsCommand::Eval { expr: expr.clone() })
        }
        Some("diff") => {
            const DIFF_USAGE: &str = "usage: cit-js diff <file.js>";
            let pos = collect_positionals(args.get(2..).unwrap_or(&[]), 1)
                .map_err(|e| format!("{e}\n{DIFF_USAGE}"))?;
            let Some(path) = pos.into_iter().next() else {
                return Err(DIFF_USAGE.to_string());
            };
            Ok(CitJsCommand::Diff { path })
        }
        Some("run") => parse_run_subcommand(args.get(2..).unwrap_or(&[])),
        Some(_) => {
            let pos = collect_positionals(args.get(1..).unwrap_or(&[]), 1)
                .map_err(|e| format!("{e}\n{TOP_USAGE}"))?;
            let Some(path) = pos.into_iter().next() else {
                return Err(TOP_USAGE.to_string());
            };
            Ok(CitJsCommand::File { path })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vec_args(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_string()).collect()
    }

    #[test]
    fn parse_seed_u64_decimal_hex_and_invalid_cases() {
        assert_eq!(parse_seed_u64("42"), Ok(42));
        assert_eq!(parse_seed_u64("0"), Ok(0));
        assert_eq!(parse_seed_u64("18446744073709551615"), Ok(u64::MAX));
        assert_eq!(parse_seed_u64("0x42"), Ok(66));
        assert_eq!(parse_seed_u64("0X42"), Ok(66));
        assert_eq!(parse_seed_u64("0xdeadbeefcafebabe"), Ok(0xDEAD_BEEF_CAFE_BABE));
        assert_eq!(parse_seed_u64("0XDEADBEEFCAFEBABE"), Ok(0xDEAD_BEEF_CAFE_BABE));
        assert!(parse_seed_u64("0x0x42").is_err());
        assert!(parse_seed_u64("0X0X42").is_err());
        assert!(parse_seed_u64("").is_err());
        assert!(parse_seed_u64("0x").is_err());
        assert!(parse_seed_u64("0x+42").is_err());
        assert!(parse_seed_u64("+42").is_err());
        assert!(parse_seed_u64("-1").is_err());
        assert!(parse_seed_u64("deadbeef").is_err());
    }

    #[test]
    fn cit_js_cli_help_and_eval_option_value_isolation() {
        assert_eq!(parse_cit_js_cli(&vec_args(&["cit-js", "--help"])), Ok(CitJsCommand::Help));
        assert_eq!(
            parse_cit_js_cli(&vec_args(&["cit-js", "diff", "--help"])),
            Ok(CitJsCommand::Help)
        );
        assert_eq!(
            parse_cit_js_cli(&vec_args(&["cit-js", "run", "--help"])),
            Ok(CitJsCommand::Help)
        );
        assert_eq!(
            parse_cit_js_cli(&vec_args(&["cit-js", "run", "--jit", "--help"])),
            Ok(CitJsCommand::Help)
        );
        assert_eq!(
            parse_cit_js_cli(&vec_args(&["cit-js", "-e", "--help"])),
            Ok(CitJsCommand::Eval { expr: "--help".to_string() })
        );
        assert_eq!(
            parse_cit_js_cli(&vec_args(&["cit-js", "-e", "1+2", "--help"])),
            Ok(CitJsCommand::Help)
        );
        assert!(parse_cit_js_cli(&vec_args(&["cit-js", "diff", "a.js", "--bogus"])).is_err());
        assert!(
            parse_cit_js_cli(&vec_args(&["cit-js", "run", "--jit", "a.js", "--bogus"])).is_err()
        );
    }

    #[test]
    fn positional_cli_help_and_unknown_flag_rejection() {
        assert_eq!(
            parse_positional_cli(&vec_args(&["run_benchmark_suite", "01_matrix_mul", "--help"]), 1),
            Ok(PositionalCli::Help)
        );
        assert_eq!(
            parse_positional_cli(&vec_args(&["debug_lowering", "foo.js", "-h"]), 1),
            Ok(PositionalCli::Help)
        );
        assert!(parse_positional_cli(
            &vec_args(&["run_benchmark_suite", "01_matrix_mul", "--bad"]),
            1
        )
        .is_err());
        assert!(parse_positional_cli(&vec_args(&["debug_lowering", "a.js", "b.js"]), 1).is_err());
    }

    #[test]
    fn set_flag_once_accepts_first_and_rejects_duplicate() {
        let mut seed: Option<u64> = None;
        assert_eq!(set_flag_once(&mut seed, "--seed", 42), Ok(()));
        assert_eq!(seed, Some(42));
        assert_eq!(
            set_flag_once(&mut seed, "--seed", 43),
            Err("duplicate option: --seed".to_string())
        );
        assert_eq!(seed, Some(42));

        let mut dir: Option<&str> = None;
        assert_eq!(set_flag_once(&mut dir, "--crash-dir", "a"), Ok(()));
        assert_eq!(
            set_flag_once(&mut dir, "--crash-dir", "b"),
            Err("duplicate option: --crash-dir".to_string())
        );
        assert_eq!(dir, Some("a"));
    }
}
