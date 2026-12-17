//! Debug isolation runner to pinpoint crashing script step.

extern crate cit_js as boajit;
use boajit::cli::{has_help_flag, parse_flag_seed, set_flag_once, EXIT_USAGE};
use boajit::fuzz::{
    classify_outcome, execute_all_targets, AstMutator, BloomFilterDeduplicator, FuzzILLifter,
    FuzzILMutator, FuzzRng, JsAst,
};
use std::env;
use std::process::ExitCode;

const HELP_TEXT: &str = "\
debug_fuzzer_step — Replay and isolate a deterministic fuzzer step

Usage:
  debug_fuzzer_step [target_step] [--seed <u64|0xhex>]
  debug_fuzzer_step -h | --help

Arguments:
  target_step        1-based step index to replay and inspect (default: 2245)
  --seed <val>       PRNG seed to replay (default: 0x1e830ed08d3dbb0b)
";

struct CorpusEntry {
    ast: JsAst,
}
struct CorpusManager {
    entries: Vec<CorpusEntry>,
}

impl CorpusManager {
    fn new(mutator: &mut AstMutator) -> Self {
        let mut mgr = Self { entries: Vec::new() };
        mgr.seed_initial_corpus(mutator);
        mgr
    }
    fn seed_initial_corpus(&mut self, mutator: &mut AstMutator) {
        for _ in 0..10 {
            self.entries.push(CorpusEntry { ast: mutator.generate_random_ast(3) });
        }
    }
    fn select_seed(&self, rng: &mut FuzzRng) -> &CorpusEntry {
        let idx = (rng.next_u64() % self.entries.len() as u64) as usize;
        &self.entries[idx]
    }
}

fn parse_cli_args(args: &[String]) -> Result<Option<(u64, usize)>, String> {
    if has_help_flag(args, &["--seed"]) {
        return Ok(None);
    }
    let mut seed: Option<u64> = None;
    let mut target_step: Option<usize> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--seed" => {
                set_flag_once(&mut seed, "--seed", parse_flag_seed(args, i)?)?;
                i += 2;
            }
            other if !other.starts_with('-') => {
                if target_step.is_some() {
                    return Err(format!("unexpected argument: {other}"));
                }
                let step =
                    other.parse::<usize>().map_err(|_| format!("invalid target_step: {other}"))?;
                target_step = Some(step);
                i += 1;
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(Some((seed.unwrap_or(0x1e83_0ed0_8d3d_bb0b), target_step.unwrap_or(2245))))
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    let (seed, target_step) = match parse_cli_args(&args) {
        Ok(None) => {
            print!("{HELP_TEXT}");
            return ExitCode::SUCCESS;
        }
        Ok(Some(cfg)) => cfg,
        Err(e) => {
            eprintln!("{e}\n\n{HELP_TEXT}");
            return ExitCode::from(EXIT_USAGE);
        }
    };

    let mut mutator = AstMutator::new(seed);
    let mut fuzzil_mutator = FuzzILMutator::new(seed);
    let mut bloom_dedup = BloomFilterDeduplicator::new(100_000);
    let corpus = CorpusManager::new(&mut mutator);
    let mut rng = FuzzRng::new(seed);

    let mut step = 0;
    while step < target_step {
        step += 1;

        let script = if rng.gen_bool(0.4) {
            let mut fuzzil_prog = fuzzil_mutator.generate_program(12);
            fuzzil_mutator.mutate(&mut fuzzil_prog, None);
            let prog_hash = fuzzil_prog.structural_hash();
            if bloom_dedup.insert_and_check(prog_hash) {
                continue;
            }
            FuzzILLifter::lift(&fuzzil_prog)
        } else {
            let seed_entry = corpus.select_seed(&mut rng);
            let mut ast = seed_entry.ast.clone();
            mutator.mutate(&mut ast);
            ast.to_js_script()
        };

        if step == target_step {
            println!("=== SCRIPT AT STEP {} ===", step);
            println!("{}", script);
            println!("=========================");
            println!("[step {}] Executing script len={}...", step, script.len());
            let results = execute_all_targets(&script);
            let outcome = classify_outcome(&script, &results);
            println!("[step {}] Outcome: {:?}", step, outcome);
        }
    }
    ExitCode::SUCCESS
}
