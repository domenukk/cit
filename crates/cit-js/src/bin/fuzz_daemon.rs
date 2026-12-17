//! Standalone long-running differential grammar fuzzer daemon.
//!
//! Generates millions of deterministic programs across scalar math, objects,
//! polymorphic inline caches (PICs), arrays, compound assignments, and mutual
//! recursion, validating exact equivalence between the JIT engine (`boajit`)
//! and the authoritative reference interpreter (`boa_engine`).

extern crate cit_js as boajit;
use boajit::cli::{has_help_flag, parse_flag_seed, parse_flag_value, set_flag_once, EXIT_USAGE};
use boajit::differential::{run_both_with, TieringRuntime};
use std::fs::{DirBuilder, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

const MAX_PRIVATE_DIR_ATTEMPTS: u32 = 32;
const STATUS_FILE_NAME: &str = "diff_fuzzer_status.json";
const LOG_FILE_NAME: &str = "diff_fuzzer.log";
const DIVERGENCE_FILE_NAME: &str = "DIVERGENCE_FOUND.txt";

const HELP_TEXT: &str = "\
fuzz_daemon — Differential grammar fuzzer for cit-js (Boa interpreter vs. JIT)

Usage:
  fuzz_daemon [--seed <u64|0xhex>] [--max-iters <N>]
  fuzz_daemon -h | --help

Options:
  --seed <val>       Initial PRNG seed (decimal or 0x-prefixed hex)
  --max-iters <N>    Stop cleanly after N programs (default: run continuously)
  -h, --help         Print this help message
";

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        if n == 0 {
            0
        } else {
            self.next_u64() % n
        }
    }
}

fn generate_program(rng: &mut SplitMix64, _step: u64) -> String {
    let mode = rng.below(7);
    let c1 = (rng.below(50) as i64) + 1;
    let c2 = (rng.below(50) as i64) + 1;
    let step_val = (rng.below(10) as i64) + 1;

    match mode {
        0 => format!(
            r#"
            let arr = [{c1}, {c2}, {step_val}];
            arr[0] += {step_val};
            arr[1] *= 2;
            arr[2] <<= 1;
            let sum = arr[0] + arr[1] + arr[2];
            let acc = 0;
            for (let i = 0; i < 5; i++) {{
                acc += sum + i;
            }}
            acc;
            "#
        ),
        1 => format!(
            r#"
            function is_even(n) {{
                if (n === 0) {{ return 1; }}
                return is_odd(n - 1);
            }}
            function is_odd(n) {{
                if (n === 0) {{ return 0; }}
                return is_even(n - 1);
            }}
            is_even({step_val} % 12);
            "#
        ),
        2 => format!(
            r#"
            let o1 = {{ x: {c1}, y: {c2} }};
            let o2 = {{ x: {c2}, z: {step_val} }};
            let o3 = {{ y: {c1}, z: {c2} }};
            let get_x = (obj) => obj.x !== undefined ? obj.x : -1;
            let get_y = (obj) => obj.y !== undefined ? obj.y : -2;
            let total = 0;
            let list = [o1, o2, o3, o1, o2];
            for (let i = 0; i < list.length; i++) {{
                total += get_x(list[i]) + get_y(list[i]);
            }}
            total;
            "#
        ),
        3 => format!(
            r#"
            let a = [{c1}, {c2}];
            let b = a[0] + a[1];
            let c = b * {step_val};
            c;
            "#
        ),
        4 => format!(
            r#"
            let acc = {c1};
            for (let i = 0; i < 15; i++) {{
                if (i % 2 === 0) {{
                    acc += (i * {step_val});
                }} else {{
                    acc -= i;
                }}
            }}
            acc;
            "#
        ),
        5 => format!(
            r#"
            let obj = {{ a: {c1}, b: {c2} }};
            obj.a += {step_val};
            obj.b *= 2;
            obj.a + obj.b;
            "#
        ),
        _ => format!(
            r#"
            function fact(n) {{
                let r = 1;
                for (let i = 1; i <= n; i++) {{
                    r = r * i;
                }}
                return r;
            }}
            fact(({step_val} % 6) + 1) + {c1};
            "#
        ),
    }
}

enum CliAction {
    Help,
    Run { seed: u64, max_iters: Option<u64> },
}

fn parse_cli_args() -> Result<CliAction, String> {
    let args: Vec<String> = std::env::args().collect();
    if has_help_flag(&args, &["--seed", "--max-iters"]) {
        return Ok(CliAction::Help);
    }
    let mut seed: Option<u64> = None;
    let mut max_iters: Option<u64> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--seed" => {
                set_flag_once(&mut seed, "--seed", parse_flag_seed(&args, i)?)?;
                i += 2;
            }
            "--max-iters" => {
                let n = parse_flag_value::<u64>(&args, i, "--max-iters")?;
                set_flag_once(&mut max_iters, "--max-iters", n)?;
                i += 2;
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    let seed = seed.unwrap_or_else(|| 0xDEAD_BEEF_CAFE_BABE ^ step_time_seed());
    Ok(CliAction::Run { seed, max_iters })
}

fn create_private_run_dir() -> std::io::Result<PathBuf> {
    let base = std::env::temp_dir();
    let pid = std::process::id();
    let stamp = step_time_seed();
    for attempt in 0..MAX_PRIVATE_DIR_ATTEMPTS {
        let candidate = base.join(format!("cit-js-fuzz-daemon-{pid}-{stamp:x}-{attempt}"));
        let mut builder = DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        match builder.create(&candidate) {
            Ok(()) => return Ok(candidate),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err),
        }
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        "failed to create unique private fuzzer output directory",
    ))
}

fn open_exclusive_private_file(path: &Path) -> std::io::Result<std::fs::File> {
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    opts.open(path)
}

fn write_checkpoint(
    run_dir: &Path,
    start_time: Instant,
    total_executed: u64,
    total_native: u64,
    total_deopted: u64,
) {
    let elapsed_sec = start_time.elapsed().as_secs_f64();
    let throughput = total_executed as f64 / elapsed_sec.max(0.001);
    let native_pct = total_native as f64 * 100.0 / total_executed as f64;
    let status_json = format!(
        r#"{{
  "running": true,
  "total_executed": {},
  "total_equivalent": {},
  "total_native": {},
  "total_deopted": {},
  "native_rate_pct": {:.2},
  "elapsed_seconds": {:.1},
  "throughput_per_sec": {:.1},
  "divergences_found": 0
}}"#,
        total_executed,
        total_executed,
        total_native,
        total_deopted,
        native_pct,
        elapsed_sec,
        throughput
    );
    let status_path = run_dir.join(STATUS_FILE_NAME);
    let status_tmp = run_dir.join(format!("{STATUS_FILE_NAME}.{total_executed}.tmp"));
    match open_exclusive_private_file(&status_tmp) {
        Ok(mut f) => {
            if let Err(err) = f.write_all(status_json.as_bytes()) {
                eprintln!("[diff_fuzzer] failed writing status temp file: {err}");
            } else if let Err(err) = std::fs::rename(&status_tmp, &status_path) {
                eprintln!("[diff_fuzzer] failed updating status file: {err}");
            }
        }
        Err(err) => eprintln!("[diff_fuzzer] failed creating status temp file: {err}"),
    }

    let log_line = format!(
        "[{:.1}s] executed={} native={:.1}% throughput={:.1}/s divergences=0\n",
        elapsed_sec, total_executed, native_pct, throughput
    );
    let log_path = run_dir.join(LOG_FILE_NAME);
    let mut opts = OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    match opts.open(&log_path) {
        Ok(mut f) => {
            if let Err(err) = f.write_all(log_line.as_bytes()) {
                eprintln!("[diff_fuzzer] failed appending log: {err}");
            }
        }
        Err(err) => eprintln!("[diff_fuzzer] failed opening log {}: {err}", log_path.display()),
    }
}

fn main() -> ExitCode {
    let (initial_seed, max_iters) = match parse_cli_args() {
        Ok(CliAction::Help) => {
            print!("{HELP_TEXT}");
            return ExitCode::SUCCESS;
        }
        Ok(CliAction::Run { seed, max_iters }) => (seed, max_iters),
        Err(e) => {
            eprintln!("{e}\n\n{HELP_TEXT}");
            return ExitCode::from(EXIT_USAGE);
        }
    };

    let run_dir = match create_private_run_dir() {
        Ok(dir) => dir,
        Err(err) => {
            eprintln!("[diff_fuzzer] failed to create private temp directory: {err}");
            return ExitCode::FAILURE;
        }
    };

    println!("[diff_fuzzer] Initializing differential grammar fuzzing daemon...");
    println!("[diff_fuzzer] Output directory: {}", run_dir.display());
    let runtime = TieringRuntime::new(1, 2);
    println!("[diff_fuzzer] Using initial seed: {:#018x}", initial_seed);
    let mut rng = SplitMix64::new(initial_seed);

    let start_time = Instant::now();
    let mut total_executed: u64 = 0;
    let mut total_native: u64 = 0;
    let mut total_deopted: u64 = 0;
    let mut last_checkpoint = Instant::now();

    loop {
        total_executed += 1;
        if let Some(m) = max_iters {
            if total_executed > m {
                println!(
                    "[diff_fuzzer] Reached --max-iters {}, exiting cleanly with zero divergences.",
                    m
                );
                break;
            }
        }
        let seed = rng.next_u64();
        let src = generate_program(&mut rng, total_executed);
        let outcome = run_both_with(&runtime, &src);

        if !outcome.equivalent {
            if let Ok(lowered) = boajit::jit::ir_lower::lower_script_i32(&src) {
                eprintln!("[DIVERGENCE DEBUG] Root func:\n{:?}", lowered.func);
                for (id, callee) in &lowered.callees {
                    eprintln!("[DIVERGENCE DEBUG] Callee {:?}:\n{:?}", id, callee);
                }
            }
            let msg = format!(
                "CRITICAL DIFFERENTIAL DIVERGENCE DETECTED!\nIteration: {}\nSeed: {:#018x}\nSrc:\n{}\nOutcome: {:?}\n",
                total_executed, seed, src, outcome
            );
            eprintln!("{}", msg);
            let div_path = run_dir.join(DIVERGENCE_FILE_NAME);
            match open_exclusive_private_file(&div_path) {
                Ok(mut f) => {
                    if let Err(err) = f.write_all(msg.as_bytes()) {
                        eprintln!(
                            "[diff_fuzzer] failed writing divergence report {}: {err}",
                            div_path.display()
                        );
                    }
                }
                Err(err) => eprintln!(
                    "[diff_fuzzer] failed creating divergence report {}: {err}",
                    div_path.display()
                ),
            }
            return ExitCode::FAILURE;
        }

        if !outcome.deopted {
            total_native += 1;
        } else {
            total_deopted += 1;
        }

        if last_checkpoint.elapsed() >= Duration::from_secs(5) {
            last_checkpoint = Instant::now();
            write_checkpoint(&run_dir, start_time, total_executed, total_native, total_deopted);
        }
    }
    ExitCode::SUCCESS
}

fn step_time_seed() -> u64 {
    use std::time::SystemTime;
    SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0x1234_5678)
}
