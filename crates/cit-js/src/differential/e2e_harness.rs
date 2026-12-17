//! Shared E2E test harness for the `boajit` differential/fuzz suite.
//!
//! This module is dependency-free beyond `std` and the crate under test
//! (`boajit`). The interpreter oracle and the JIT path are consumed exclusively
//! through the authoritative C2 API (`boajit::differential`) and the C1/C2 value
//! types (`boajit::value`). It provides:
//!
//! * [`Rng`] — a std-only deterministic SplitMix64 PRNG.
//! * [`program`] / [`program_with_collections`] — a depth-bounded, reproducible
//!   JS program generator that is a pure function of `(seed, index)`.
//! * [`edge_cases`] — a curated hand-written edge-case corpus.
//! * [`interp`] / [`diff`] / [`is_syntax_error`] — thin oracle helpers over the
//!   real landed C2 API (no `boa_engine` dependency).
//! * [`value_kind`] / [`error_class`] — canonical histogram-bucket helpers.
//! * [`write_report`] — a small report writer under `target/e2e-report/`.
//!
//! This module is compiled once per test binary that does `mod common;`. The
//! single consumer is `tests/e2e.rs`, which exercises EVERY `pub` item here, so
//! the module is dead-code-clean without any `allow` suppression.

use crate::differential::{run_both_with, run_interpreter, DiffOutcome, TieringRuntime};
use crate::value::{NormValue, RunResult};

// ---------------------------------------------------------------------------
// Deterministic PRNG (SplitMix64)
// ---------------------------------------------------------------------------

/// Odd 64-bit increment used by SplitMix64 (the golden-ratio constant).
const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

/// A std-only deterministic SplitMix64 PRNG.
///
/// Reproducible across machines: identical `seed` yields an identical stream.
pub struct Rng {
    state: u64,
}

impl Rng {
    /// Creates a new PRNG from `seed`.
    pub fn new(seed: u64) -> Self {
        Rng { state: seed }
    }

    /// Returns the next pseudo-random `u64` and advances the state.
    pub fn next_u64(&mut self) -> u64 {
        let next = splitmix(self.state);
        self.state = self.state.wrapping_add(SPLITMIX_GAMMA);
        next
    }

    /// Returns a value in `0..n` (uniform enough for test generation).
    ///
    /// Returns `0` when `n == 0` so callers never divide by zero.
    pub fn below(&mut self, n: u64) -> u64 {
        if n == 0 {
            0
        } else {
            self.next_u64() % n
        }
    }
}

/// One SplitMix64 mixing round used to derive a per-program sub-seed.
fn splitmix(mut x: u64) -> u64 {
    x = x.wrapping_add(SPLITMIX_GAMMA);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

// ---------------------------------------------------------------------------
// Deterministic JS program generator
// ---------------------------------------------------------------------------

/// Arithmetic operators (F1).
const ARITH_OPS: [&str; 5] = ["+", "-", "*", "/", "%"];
/// Comparison / equality operators (F2).
const CMP_OPS: [&str; 8] = ["<", ">", "<=", ">=", "==", "!=", "===", "!=="];
/// Curated integer literals (F1): positives, zero, and negatives.
const INT_LITERALS: [i64; 10] = [0, 1, 2, 3, 5, 7, 10, -1, -2, -7];
/// Curated float literals (F1), including `0.5` and `-0.0`.
const FLOAT_LITERALS: [&str; 6] = ["0.5", "-0.0", "1.5", "3.14", "2.25", "0.125"];

/// Generates a well-formed JS program that is a pure function of `(seed, index)`.
///
/// Objects (F8) and arrays (F9) are OFF by default — see
/// [`program_with_collections`] for the opt-in variant.
pub fn program(seed: u64, index: usize) -> String {
    generate_program(seed, index, false)
}

/// Like [`program`], but also emits object/array literals (F8/F9).
///
/// Gated separately because the JIT-side support (M4) has not landed; enabling
/// it only affects generator well-formedness coverage, never the default corpus.
pub fn program_with_collections(seed: u64, index: usize) -> String {
    generate_program(seed, index, true)
}

fn generate_program(seed: u64, index: usize, enable_collections: bool) -> String {
    let mut gen = Gen {
        rng: Rng::new(seed ^ splitmix(index as u64)),
        out: String::new(),
        counter: 0,
        funcs: Vec::new(),
        readable: Vec::new(),
        assignable: Vec::new(),
        enable_collections,
    };
    gen.emit_program();
    gen.out
}

/// Internal generator state. Uses only `Vec` (never `HashMap`) so every choice
/// is order-deterministic.
struct Gen {
    rng: Rng,
    out: String,
    /// Monotonic counter guaranteeing globally-unique identifiers.
    counter: u64,
    /// Declared functions as `(name, arity)`.
    funcs: Vec<(String, usize)>,
    /// Identifiers currently readable in expressions.
    readable: Vec<String>,
    /// Subset of `readable` that may be assigned (`let` vars, never `const`).
    assignable: Vec<String>,
    enable_collections: bool,
}

impl Gen {
    /// Returns a fresh, globally-unique identifier with `prefix`.
    fn fresh(&mut self, prefix: &str) -> String {
        let id = self.counter;
        self.counter += 1;
        format!("{prefix}{id}")
    }

    fn emit_program(&mut self) {
        // 1. Function declarations (F7): 0..=2, hoisted so body calls are valid.
        let n_funcs = self.rng.below(3);
        for _ in 0..n_funcs {
            self.emit_function();
        }
        // 2. Top-level declarations (F6): at least one so the final expr has a var.
        let n_vars = 1 + self.rng.below(4);
        for _ in 0..n_vars {
            self.emit_declaration();
        }
        // 3. Body statements (F4/F5/F6).
        let n_stmts = 1 + self.rng.below(5);
        for _ in 0..n_stmts {
            self.emit_statement(2, false);
        }
        // 4. Trailing expression => single final comparable completion value.
        let readable = self.readable.clone();
        let tail = self.expr(&readable, 3);
        self.out.push_str(&tail);
        self.out.push_str(";\n");
    }

    /// Emits a self-contained named function that references only its params
    /// (and already-declared functions), so it can never raise a `ReferenceError`.
    fn emit_function(&mut self) {
        let name = self.fresh("f");
        let arity = (1 + self.rng.below(3)) as usize;
        let params: Vec<String> = (0..arity).map(|_| self.fresh("p")).collect();
        let sig = params.join(", ");
        self.out.push_str(&format!("function {name}({sig}) {{\n"));
        let body = self.expr(&params, 2);
        self.out.push_str(&format!("  return {body};\n}}\n"));
        self.funcs.push((name, arity));
    }

    /// Emits a `let`/`const` declaration and records the new identifier.
    fn emit_declaration(&mut self) {
        let is_const = self.rng.below(2) == 0;
        let name = self.fresh("v");
        let readable = self.readable.clone();
        let init = self.expr(&readable, 2);
        let kw = if is_const { "const" } else { "let" };
        self.out.push_str(&format!("{kw} {name} = {init};\n"));
        self.readable.push(name.clone());
        if !is_const {
            self.assignable.push(name);
        }
    }

    /// Emits one statement. `budget` bounds nesting depth; `in_loop` gates
    /// `break`/`continue`.
    fn emit_statement(&mut self, budget: u32, in_loop: bool) {
        // With no nesting budget left only leaf statements are allowed.
        let choices = if budget == 0 { 3 } else { 6 };
        match self.rng.below(choices) {
            0 => self.emit_assignment(),
            1 => self.emit_expr_statement(),
            2 => self.emit_break_or_continue(in_loop),
            3 => self.emit_if(budget, in_loop),
            4 => self.emit_for(budget),
            _ => self.emit_while(budget),
        }
    }

    /// Emits a compound/simple assignment to a `let` variable (F6).
    fn emit_assignment(&mut self) {
        if self.assignable.is_empty() {
            self.emit_expr_statement();
            return;
        }
        let idx = (self.rng.below(self.assignable.len() as u64)) as usize;
        let name = self.assignable[idx].clone();
        let op = match self.rng.below(3) {
            0 => "=",
            1 => "+=",
            _ => "-=",
        };
        let readable = self.readable.clone();
        let value = self.expr(&readable, 2);
        self.out.push_str(&format!("{name} {op} {value};\n"));
    }

    fn emit_expr_statement(&mut self) {
        let readable = self.readable.clone();
        let value = self.expr(&readable, 2);
        self.out.push_str(&format!("{value};\n"));
    }

    /// Emits a conditional `break`/`continue` (only valid inside a loop).
    fn emit_break_or_continue(&mut self, in_loop: bool) {
        if !in_loop {
            self.emit_expr_statement();
            return;
        }
        let readable = self.readable.clone();
        let cond = self.expr(&readable, 1);
        let kw = if self.rng.below(2) == 0 { "break" } else { "continue" };
        self.out.push_str(&format!("if ({cond}) {kw};\n"));
    }

    /// Emits an `if` / optional `else` block (F4).
    fn emit_if(&mut self, budget: u32, in_loop: bool) {
        let readable = self.readable.clone();
        let cond = self.expr(&readable, 2);
        self.out.push_str(&format!("if ({cond}) {{\n"));
        let then_count = 1 + self.rng.below(2);
        for _ in 0..then_count {
            self.emit_statement(budget - 1, in_loop);
        }
        self.out.push('}');
        if self.rng.below(2) == 0 {
            self.out.push_str(" else {\n");
            let else_count = 1 + self.rng.below(2);
            for _ in 0..else_count {
                self.emit_statement(budget - 1, in_loop);
            }
            self.out.push('}');
        }
        self.out.push('\n');
    }

    /// Emits a `for` loop with a bounded iteration count (F5). The loop variable
    /// is readable but not assignable, so the loop always terminates.
    fn emit_for(&mut self, budget: u32) {
        let var = self.fresh("i");
        let bound = 1 + self.rng.below(5);
        self.out.push_str(&format!("for (let {var} = 0; {var} < {bound}; {var} += 1) {{\n"));
        self.readable.push(var);
        let count = 1 + self.rng.below(3);
        for _ in 0..count {
            self.emit_statement(budget - 1, true);
        }
        self.readable.pop();
        self.out.push_str("}\n");
    }

    /// Emits a `while` loop with a bounded counter (F5). The counter is
    /// incremented *first* so `continue`/`break` can never cause an infinite loop.
    fn emit_while(&mut self, budget: u32) {
        let var = self.fresh("c");
        let bound = 1 + self.rng.below(5);
        self.out.push_str(&format!("let {var} = 0;\n"));
        self.out.push_str(&format!("while ({var} < {bound}) {{\n"));
        self.out.push_str(&format!("{var} += 1;\n"));
        self.readable.push(var);
        let count = 1 + self.rng.below(3);
        for _ in 0..count {
            self.emit_statement(budget - 1, true);
        }
        self.readable.pop();
        self.out.push_str("}\n");
    }

    /// Depth-bounded expression generator covering F1–F4 (+ optional F8/F9).
    fn expr(&mut self, readable: &[String], depth: u32) -> String {
        if depth == 0 {
            return self.leaf(readable);
        }
        if self.enable_collections && self.rng.below(6) == 0 {
            return self.collection_expr(readable, depth);
        }
        match self.rng.below(9) {
            0 | 1 => self.leaf(readable),
            2 => {
                let a = self.expr(readable, depth - 1);
                let b = self.expr(readable, depth - 1);
                let op = ARITH_OPS[(self.rng.below(ARITH_OPS.len() as u64)) as usize];
                format!("({a} {op} {b})")
            }
            3 => {
                let a = self.expr(readable, depth - 1);
                let b = self.expr(readable, depth - 1);
                let op = CMP_OPS[(self.rng.below(CMP_OPS.len() as u64)) as usize];
                format!("({a} {op} {b})")
            }
            4 => {
                let a = self.expr(readable, depth - 1);
                let b = self.expr(readable, depth - 1);
                let op = if self.rng.below(2) == 0 { "&&" } else { "||" };
                format!("({a} {op} {b})")
            }
            5 => {
                let a = self.expr(readable, depth - 1);
                format!("(!{a})")
            }
            6 => {
                let a = self.expr(readable, depth - 1);
                // Space after `-` avoids forming the `--` decrement token when
                // the operand is a negative literal (e.g. `(- -2)`, not `(--2)`).
                format!("(- {a})")
            }
            7 => {
                let cond = self.expr(readable, depth - 1);
                let a = self.expr(readable, depth - 1);
                let b = self.expr(readable, depth - 1);
                format!("({cond} ? {a} : {b})")
            }
            _ => self.call_expr(readable, depth),
        }
    }

    /// Emits a call to a previously-declared function, or a leaf if none exist.
    fn call_expr(&mut self, readable: &[String], depth: u32) -> String {
        if self.funcs.is_empty() {
            return self.leaf(readable);
        }
        let idx = (self.rng.below(self.funcs.len() as u64)) as usize;
        let (name, arity) = self.funcs[idx].clone();
        let mut args = Vec::with_capacity(arity);
        for _ in 0..arity {
            args.push(self.expr(readable, depth - 1));
        }
        format!("{name}({})", args.join(", "))
    }

    /// Emits an object-property read (F8) or array-index read (F9), always
    /// parenthesised so it is valid in expression-statement position.
    fn collection_expr(&mut self, readable: &[String], depth: u32) -> String {
        if self.rng.below(2) == 0 {
            let a = self.expr(readable, depth - 1);
            let b = self.expr(readable, depth - 1);
            let field = if self.rng.below(2) == 0 { "a" } else { "b" };
            format!("({{a: {a}, b: {b}}}).{field}")
        } else {
            let a = self.expr(readable, depth - 1);
            let b = self.expr(readable, depth - 1);
            let idx = self.rng.below(2);
            format!("[{a}, {b}][{idx}]")
        }
    }

    /// Emits a terminal expression: a literal or an in-scope variable read.
    fn leaf(&mut self, readable: &[String]) -> String {
        let use_var = !readable.is_empty() && self.rng.below(3) == 0;
        if use_var {
            let idx = (self.rng.below(readable.len() as u64)) as usize;
            return readable[idx].clone();
        }
        match self.rng.below(5) {
            0 => {
                let idx = (self.rng.below(INT_LITERALS.len() as u64)) as usize;
                INT_LITERALS[idx].to_string()
            }
            1 => {
                let idx = (self.rng.below(FLOAT_LITERALS.len() as u64)) as usize;
                FLOAT_LITERALS[idx].to_string()
            }
            2 => "(0 / 0)".to_string(), // NaN
            3 => {
                // +/- Infinity via division by zero.
                if self.rng.below(2) == 0 {
                    "(1 / 0)".to_string()
                } else {
                    "(-1 / 0)".to_string()
                }
            }
            _ => {
                if self.rng.below(2) == 0 {
                    "true".to_string()
                } else {
                    "false".to_string()
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Curated hand-written edge-case corpus
// ---------------------------------------------------------------------------

/// Returns a curated corpus of `(label, js_source)` edge cases (>= 52 entries).
///
/// Every entry is valid JS (no `SyntaxError`); some intentionally throw at
/// runtime (e.g. `TypeError`), which the harness treats as a legitimate result.
pub fn edge_cases() -> Vec<(&'static str, &'static str)> {
    vec![
        ("nan_via_zero_div", "0 / 0"),
        ("negative_zero", "-0"),
        ("positive_zero", "0"),
        ("infinity", "1 / 0"),
        ("neg_infinity", "-1 / 0"),
        ("infinity_minus_infinity", "(1 / 0) - (1 / 0)"),
        ("division_by_zero", "5 / 0"),
        ("modulo_by_zero", "5 % 0"),
        ("modulo_negative", "-7 % 3"),
        ("deeply_nested_arith", "((((1 + 2) * 3) - 4) / 5) % 7"),
        ("empty_program", ""),
        ("empty_statement", ";"),
        ("undefined_literal", "undefined"),
        ("void_expr", "void 0"),
        ("nan_eq_nan_strict", "NaN === NaN"),
        ("nan_ne_nan_strict", "NaN !== NaN"),
        ("neg_zero_eq_zero", "-0 === 0"),
        ("object_is_neg_zero", "Object.is(-0, 0)"),
        ("float_imprecision", "0.1 + 0.2"),
        ("typeof_number", "typeof 5"),
        ("typeof_undefined", "typeof undefinedGlobalXyz"),
        ("string_concat", "'a' + 'b'"),
        ("num_plus_string", "1 + '2'"),
        ("string_times_num", "'3' * 4"),
        ("unary_plus_string", "+'42'"),
        ("unary_minus_chain", "- - -5"),
        ("double_not", "!!0"),
        ("not_true", "!true"),
        ("exponent", "2 ** 10"),
        ("exponent_overflow_infinity", "10 ** 400"),
        ("large_float_literal_infinity", "1e400"),
        ("max_safe_plus_one", "9007199254740991 + 1"),
        (
            "int_overflow_accumulation",
            "let s = 0; for (let i = 0; i < 100000; i += 1) { s += 987654321; } s",
        ),
        (
            "bounded_for_sum",
            "let s = 0; for (let i = 0; i < 1000; i += 1) { s += i; } s",
        ),
        ("while_countdown", "let i = 10; while (i > 0) { i -= 1; } i"),
        ("do_while", "let i = 0; do { i += 1; } while (i < 3); i"),
        (
            "for_break",
            "let s = 0; for (let i = 0; i < 10; i += 1) { if (i === 5) break; s += i; } s",
        ),
        (
            "for_continue",
            "let s = 0; for (let i = 0; i < 10; i += 1) { if (i % 2 === 0) continue; s += i; } s",
        ),
        (
            "recursion_factorial",
            "function f(n) { return n <= 1 ? 1 : n * f(n - 1); } f(10)",
        ),
        (
            "recursion_fib",
            "function fib(n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); } fib(15)",
        ),
        (
            "short_circuit_and_side_effect",
            "let x = 0; (false && (x = 1)); x",
        ),
        (
            "short_circuit_or_side_effect",
            "let x = 0; (true || (x = 1)); x",
        ),
        (
            "compound_assignment_chain",
            "let x = 5; x += 3; x -= 1; x *= 2; x",
        ),
        ("ternary_nested", "let a = 3; (a > 2 ? (a > 5 ? 1 : 2) : 3)"),
        ("comma_operator", "(1, 2, 3)"),
        ("iife", "(function () { return 42; })()"),
        (
            "closure_counter",
            "let c = (function () { let n = 0; return function () { n += 1; return n; }; })(); c(); c(); c()",
        ),
        ("block_scope", "{ let z = 5; } 10"),
        ("call_non_function", "let x = 5; x()"),
        ("const_reassign_throws", "const k = 1; k = 2; k"),
        ("boolean_arithmetic", "true + true + false"),
        ("mixed_comparison_chain", "(1 < 2) === (3 > 2)"),
        (
            "nested_functions",
            "function outer(a) { function inner(b) { return b * 2; } return inner(a) + 1; } outer(10)",
        ),
    ]
}

// ---------------------------------------------------------------------------
// Adversarial corpus (sub-component a) — CVE-surface-stressing shapes
// ---------------------------------------------------------------------------

/// Number of adversarial classes. A program's class is chosen by
/// `index % ADVERSARIAL_CLASSES`, so iterating `index` over any full period
/// DETERMINISTICALLY covers every class (never left to PRNG luck), mirroring the
/// guaranteed coverage of `division_small_int_domain_including_zero`.
pub const ADVERSARIAL_CLASSES: usize = 5;

/// Stable human-readable name of adversarial `class` (taken mod
/// [`ADVERSARIAL_CLASSES`]).
#[must_use]
pub fn adversarial_class_name(class: usize) -> &'static str {
    match class % ADVERSARIAL_CLASSES {
        0 => "overflow-boundary",
        1 => "deopt-churn",
        2 => "guard-stress",
        3 => "divmod-nan-inf",
        _ => "deep-nesting-phi",
    }
}

/// i32 / 2^n / 2^53 boundary operands (as JS numeric literals) for the
/// overflow-boundary class. Sums/products of these straddle the guarded-overflow
/// bail (`jo` → deopt), proving boundary lowering + interpreter equivalence at the
/// exact boundary.
const OVERFLOW_OPERANDS: [&str; 8] = [
    "2147483647",       // i32::MAX
    "-2147483648",      // i32::MIN
    "2147483648",       // 2^31 (one past i32::MAX)
    "46341",            // ~sqrt(2^31): 46341*46341 straddles 2^31
    "65536",            // 2^16
    "9007199254740991", // 2^53 - 1 (Number.MAX_SAFE_INTEGER)
    "9007199254740992", // 2^53
    "1073741824",       // 2^30
];

/// Div/mod adversarial operands: zero, signed zero, `NaN`, `±Infinity` (built from
/// TOTAL expressions so they are never constant-folded to a bail-free literal), and
/// mixed int/float — stresses the total `divsd`/`fmod` lowering.
const DIVMOD_OPERANDS: [&str; 9] = ["0", "-0", "(0/0)", "(1/0)", "(-1/0)", "5", "-5", "2.5", "3"];

/// Returns a curated element of `arr` chosen deterministically from `rng`.
fn pick<'a>(rng: &mut Rng, arr: &[&'a str]) -> &'a str {
    arr[rng.below(arr.len() as u64) as usize]
}

/// Generates a well-formed, interpreter-accepted adversarial JS program that is a
/// pure function of `(seed, index)`. The stressed class is
/// `index % ADVERSARIAL_CLASSES` (deterministic coverage); operands are drawn from
/// curated boundary domains so the extreme values are ALWAYS exercised, never left
/// to PRNG luck. Every class stays equivalent under the interpreter oracle: any
/// JIT bail is legitimate (`DiffOutcome::equivalent`), so the corpus can only
/// surface a genuine divergence/crash, never a benign deopt.
#[must_use]
pub fn adversarial_program(seed: u64, index: usize) -> String {
    let class = index % ADVERSARIAL_CLASSES;
    let mut rng = Rng::new(seed ^ splitmix(index as u64));
    match class {
        0 => gen_overflow_boundary(&mut rng),
        1 => gen_deopt_churn(&mut rng),
        2 => gen_guard_stress(&mut rng),
        3 => gen_divmod_nan_inf(&mut rng),
        _ => gen_deep_nesting_phi(&mut rng),
    }
}

/// Class 0 — overflow-boundary arithmetic over [`OVERFLOW_OPERANDS`].
fn gen_overflow_boundary(rng: &mut Rng) -> String {
    const OPS: [&str; 3] = ["+", "-", "*"];
    let a = pick(rng, &OVERFLOW_OPERANDS);
    let b = pick(rng, &OVERFLOW_OPERANDS);
    let c = pick(rng, &OVERFLOW_OPERANDS);
    let op1 = pick(rng, &OPS);
    let op2 = pick(rng, &OPS);
    format!("let a = {a};\nlet b = {b};\nlet c = {c};\n(a {op1} b) {op2} c;\n")
}

/// Class 1 — deopt-churn: a native-owned heap read alternated with a bail-forcing
/// array reshape across the loop back-edge, stressing the deopt path + blocklist
/// accounting.
fn gen_deopt_churn(rng: &mut Rng) -> String {
    let n = 4 + rng.below(5); // 4..=8 iterations
    let k = rng.below(n); // reshape trigger inside the range
    let base = INT_LITERALS[rng.below(INT_LITERALS.len() as u64) as usize];
    format!(
        "let acc = 0;\nlet arr = [1, 2, 3];\nfor (let i = 0; i < {n}; i += 1) {{\n  \
         acc += arr[i % 3] + ({base});\n  if (i === {k}) {{ arr = [10, 20, 30, 40]; }}\n}}\nacc;\n"
    )
}

/// Class 2 — guard-stress heap access: computed indices at/around the bounds of a
/// length-3 array (`a[len-1]`, `a[len]`, negative), plus nested/heterogeneous
/// literals — stresses bounds/shape guards (must bail, stay equivalent). The
/// nested variant guards the inner read so no case throws.
fn gen_guard_stress(rng: &mut Rng) -> String {
    const IDX_EXPRS: [&str; 6] = ["0", "2", "3", "-1", "1 + 1", "3 - 4"];
    let idx = pick(rng, &IDX_EXPRS);
    if rng.below(2) == 0 {
        format!("let a = [10, 20, 30];\nlet i = {idx};\na[i];\n")
    } else {
        let j = pick(rng, &IDX_EXPRS);
        format!(
            "let a = [[1, 2], [3, 4], [5, 6]];\nlet i = {idx};\nlet j = {j};\n\
             a[i] === undefined ? -1 : a[i][j];\n"
        )
    }
}

/// Class 3 — div/mod adversarial domain over [`DIVMOD_OPERANDS`]
/// (zero / `NaN` / `±Infinity` / mixed int-float).
fn gen_divmod_nan_inf(rng: &mut Rng) -> String {
    const OPS: [&str; 2] = ["/", "%"];
    let num = pick(rng, &DIVMOD_OPERANDS);
    let den = pick(rng, &DIVMOD_OPERANDS);
    let op = pick(rng, &OPS);
    format!("let x = {num};\nlet y = {den};\nx {op} y;\n")
}

/// Class 4 — deep-nesting / phi-stress: a depth-bounded wide arithmetic tree
/// feeding a chain of if/else merges that carry a value across CFG joins
/// (native-phi construction stress).
fn gen_deep_nesting_phi(rng: &mut Rng) -> String {
    let base = INT_LITERALS[rng.below(INT_LITERALS.len() as u64) as usize];
    let a = rng.below(9) as i64 - 4;
    let b = rng.below(9) as i64 - 4;
    let c = rng.below(9) as i64 - 4;
    let d = rng.below(9) as i64 - 4;
    let merges = 2 + rng.below(3); // 2..=4 merges across CFG joins
    let mut body = String::new();
    for m in 0..merges {
        let thresh = rng.below(11) as i64 - 5;
        if m % 2 == 0 {
            body.push_str(&format!("if (r > {thresh}) {{ r = r * 2; }} else {{ r = r + 100; }}\n"));
        } else {
            body.push_str(&format!("if (r < {thresh}) {{ r = r - 3; }} else {{ r = r + 7; }}\n"));
        }
    }
    format!(
        "let base = ({base});\n\
         let tree = (({a} + {b}) * ({c} - {d})) + (({a} * {c}) - ({b} + {d}));\n\
         let r = base + tree;\n{body}r;\n"
    )
}

// ---------------------------------------------------------------------------
// C2 oracle helpers (real landed API — no boa_engine dependency)
// ---------------------------------------------------------------------------

/// Runs `src` through the real Boa interpreter oracle (C2 `run_interpreter`).
#[must_use]
pub fn interp(src: &str) -> RunResult {
    run_interpreter(src)
}

/// Runs `src` through both engine paths and returns the outcome.
///
/// Each call uses a FRESH tiering runtime warmed to the Tier-1 band
/// (`TieringRuntime::new(1, usize::MAX)`), so every differential case genuinely
/// ATTEMPTS native compilation on an isolated profiler/cache — it does NOT fall to
/// the process-global runtime's cold-by-policy interpreter path (which would make
/// the suite compare interpreter-vs-interpreter and never exercise the JIT). The
/// hot threshold is pinned to `usize::MAX` so units stay on Tier-1 Baseline;
/// Tier-2 parity is covered by the dedicated `cranelift_parity` test.
///
/// A differential case PASSES iff the returned [`DiffOutcome::equivalent`] is
/// `true` (equal value OR a clean JIT-deopt-then-correct).
#[must_use]
pub fn diff(src: &str) -> DiffOutcome {
    let rt = TieringRuntime::new(1, usize::MAX);
    run_both_with(&rt, src)
}

/// Returns `true` iff `src` fails to parse: the interpreter oracle throws a
/// `SyntaxError` (its normalized text starts with `"SyntaxError"`).
#[must_use]
pub fn is_syntax_error(src: &str) -> bool {
    matches!(run_interpreter(src), RunResult::Throw(msg) if msg.starts_with("SyntaxError"))
}

/// Canonical histogram bucket for a [`NormValue`] (the non-throwing result kind).
#[must_use]
pub fn value_kind(v: &NormValue) -> &'static str {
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

/// Extracts a stable error *class* name from a normalized throw string.
///
/// The C2 oracle stringifies native errors as `"<Kind>: <message>"`, so the
/// class is the text before the first `':'`. Non-error opaque throws keep their
/// (short) rendering as the bucket.
#[must_use]
pub fn error_class(throw_msg: &str) -> String {
    throw_msg.split(':').next().unwrap_or(throw_msg).trim().to_string()
}

// ---------------------------------------------------------------------------
// Report writer
// ---------------------------------------------------------------------------

/// Writes `contents` to `$CARGO_TARGET_DIR/e2e-report/<rel_path>` (or a temp directory),
/// creating parent directories as needed without polluting the source tree.
///
/// Errors are logged (never silently ignored) and do not panic the test.
pub fn write_report(rel_path: &str, contents: &str) {
    let target_root = std::env::var_os("CARGO_TARGET_DIR")
        .map_or_else(|| std::env::temp_dir().join("boajit-target"), std::path::PathBuf::from);
    let base = target_root.join("e2e-report");
    let path = base.join(rel_path);
    if let Some(parent) = path.parent() {
        if let Err(err) = std::fs::create_dir_all(parent) {
            eprintln!("write_report: failed to create dir {}: {err}", parent.display());
            return;
        }
    }
    if let Err(err) = std::fs::write(&path, contents) {
        eprintln!("write_report: failed to write {}: {err}", path.display());
    }
}
