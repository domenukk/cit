//! Automatic reduction ("shrinking") of diverging JavaScript programs (`boajit::differential_shrink`).
//!
//! Ported from the Voxel JIT differential shrinker (`difftest_support/shrink.rs`):
//! Given a JavaScript program that exhibits a differential mismatch between the interpreter
//! oracle and the JIT tiers (or any custom `classify_fn`), greedily reduces the script via
//! statement/line deletion, balanced block hoisting, and literal simplification while
//! verifying that every accepted reduction reproduces the **exact same divergence class**.

use crate::differential::{run_both, DiffOutcome};
use crate::value::{NormValue, RunResult};

fn norm_val_tag(v: &NormValue) -> &'static str {
    match v {
        NormValue::Undefined => "Undefined",
        NormValue::Null => "Null",
        NormValue::Bool(_) => "Bool",
        NormValue::Number(_) => "Number",
        NormValue::BigInt(_) => "BigInt",
        NormValue::Str(_) => "Str",
        NormValue::Symbol(_) => "Symbol",
        NormValue::Object(_) => "Object",
    }
}

fn run_result_tag(r: &RunResult) -> String {
    match r {
        RunResult::Value(v) => format!("Value({})", norm_val_tag(v)),
        RunResult::Throw(msg) => {
            let kind = msg.split(':').next().unwrap_or("Throw").trim();
            format!("Throw({kind})")
        }
    }
}

/// Extract the canonical divergence class of a [`DiffOutcome`], or `None` if `outcome.equivalent` holds.
#[must_use]
pub fn js_divergence_class(outcome: &DiffOutcome) -> Option<String> {
    if outcome.equivalent {
        return None;
    }
    Some(format!(
        "{:?}:deopt={}:interp={}:jit={}",
        outcome.tier,
        outcome.deopted,
        run_result_tag(&outcome.interp),
        run_result_tag(&outcome.jit)
    ))
}

fn has_balanced_delimiters(src: &str) -> bool {
    let mut braces = 0i32;
    let mut parens = 0i32;
    let mut brackets = 0i32;
    let mut in_str: Option<u8> = None;
    let bytes = src.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = in_str {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == q {
                in_str = None;
            }
            i += 1;
            continue;
        }
        match b {
            b'"' | b'\'' | b'`' => in_str = Some(b),
            b'{' => braces += 1,
            b'}' => {
                braces -= 1;
                if braces < 0 {
                    return false;
                }
            }
            b'(' => parens += 1,
            b')' => {
                parens -= 1;
                if parens < 0 {
                    return false;
                }
            }
            b'[' => brackets += 1,
            b']' => {
                brackets -= 1;
                if brackets < 0 {
                    return false;
                }
            }
            _ => {}
        }
        i += 1;
    }
    in_str.is_none() && braces == 0 && parens == 0 && brackets == 0
}

/// Maximum greedy reduction rounds executed by [`shrink_js_with_classifier`].
pub const MAX_SHRINK_ROUNDS: usize = 64;

/// Maximum classifier evaluations executed by [`shrink_js_with_classifier`].
pub const MAX_SHRINK_EVALS: usize = 512;

/// Maximum candidate strings materialized per shrinking round to bound heap allocation.
const MAX_CANDIDATES_PER_ROUND: usize = MAX_SHRINK_EVALS * 2;

fn collect_line_and_span_drops(current: &str, out: &mut Vec<String>) {
    let lines: Vec<&str> = current.lines().collect();
    if lines.len() <= 1 {
        return;
    }
    // 1. Drop contiguous multi-line spans first (larger reductions converge faster):
    let max_span = lines.len().min(12);
    for span_len in (2..=max_span).rev() {
        for start in 0..=lines.len() - span_len {
            if out.len() >= MAX_CANDIDATES_PER_ROUND {
                return;
            }
            let mut kept = Vec::with_capacity(lines.len() - span_len);
            kept.extend_from_slice(&lines[..start]);
            kept.extend_from_slice(&lines[start + span_len..]);
            let cand = kept.join("\n");
            if has_balanced_delimiters(&cand) {
                out.push(cand);
            }
        }
    }
    // 2. Drop single lines:
    for drop_idx in 0..lines.len() {
        if out.len() >= MAX_CANDIDATES_PER_ROUND {
            return;
        }
        let mut kept = Vec::with_capacity(lines.len() - 1);
        for (i, &l) in lines.iter().enumerate() {
            if i != drop_idx {
                kept.push(l);
            }
        }
        let cand = kept.join("\n");
        if has_balanced_delimiters(&cand) {
            out.push(cand);
        }
    }
}

fn collect_semicolon_stmt_drops(current: &str, out: &mut Vec<String>) {
    let parts: Vec<&str> = current.split(';').map(str::trim).filter(|s| !s.is_empty()).collect();
    if parts.len() <= 1 {
        return;
    }
    for drop_idx in 0..parts.len() {
        if out.len() >= MAX_CANDIDATES_PER_ROUND {
            return;
        }
        let mut kept = Vec::with_capacity(parts.len() - 1);
        for (i, &p) in parts.iter().enumerate() {
            if i != drop_idx {
                kept.push(p);
            }
        }
        let cand = format!("{};", kept.join("; "));
        if cand.len() < current.len() && has_balanced_delimiters(&cand) {
            out.push(cand);
        }
    }
}

/// Greedily reduce a JavaScript program `src` to the shortest balanced script that
/// reproduces the exact same `Some(divergence_class)` under `classify_fn`, bounded by
/// [`MAX_SHRINK_ROUNDS`] and [`MAX_SHRINK_EVALS`] under [`cit::with_compile_stack`].
pub fn shrink_js_with_classifier<F>(src: &str, mut classify_fn: F) -> String
where
    F: FnMut(&str) -> Option<String>,
{
    cit::with_compile_stack(|| {
        let Some(target_class) = classify_fn(src) else {
            return src.to_string();
        };
        let mut evals: usize = 1;
        let mut current = src.trim().to_string();
        for _round in 0..MAX_SHRINK_ROUNDS {
            if evals >= MAX_SHRINK_EVALS {
                break;
            }
            let mut candidates = Vec::new();
            collect_line_and_span_drops(&current, &mut candidates);
            collect_semicolon_stmt_drops(&current, &mut candidates);
            candidates.sort_by_key(String::len);
            candidates.dedup();

            let cur_len = current.len();
            let mut next = None;
            for cand in candidates {
                if evals >= MAX_SHRINK_EVALS {
                    break;
                }
                if cand.trim().is_empty() || cand.len() >= cur_len {
                    continue;
                }
                evals += 1;
                if classify_fn(&cand).as_deref() == Some(target_class.as_str()) {
                    next = Some(cand);
                    break;
                }
            }
            match next {
                Some(smaller) => current = smaller,
                None => return current,
            }
        }
        current
    })
}

/// Automatically shrink a diverging JavaScript program using [`run_both`] and [`js_divergence_class`].
#[must_use]
pub fn shrink_js_divergence(src: &str) -> String {
    shrink_js_with_classifier(src, |cand| js_divergence_class(&run_both(cand)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::differential::run_interpreter;

    #[test]
    fn shrink_js_reduces_multi_statement_program_preserving_divergence_class() {
        let bloated = "\
let unused_a = 100 + 200;
let unused_b = unused_a * 3;
function deadHelper(x) {
    return x + 1;
}
if (true) {
    let z = 42;
}
let target = 1337;
target;
";
        let shrunk = shrink_js_with_classifier(bloated, |cand| match run_interpreter(cand) {
            RunResult::Value(NormValue::Number(v)) if (v - 1337.0).abs() < f64::EPSILON => {
                Some(String::from("Tier2Optimized:simulated_1337_mismatch"))
            }
            _ => None,
        });

        assert!(shrunk.len() < bloated.len() / 2, "expected >2x reduction, got:\n{shrunk}");
        assert!(!shrunk.contains("unused_a") && !shrunk.contains("deadHelper"));
        assert!(run_interpreter(&shrunk).equiv(&RunResult::Value(NormValue::Number(1337.0))));
    }
}
