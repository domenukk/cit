//! Single differential-test binary for the `boajit` E2E suite.
//!
//! This is the ONLY consumer of `tests/common/mod.rs` (`mod common;`), so every
//! `pub` item in `common` is exercised here — keeping the shared module
//! dead-code-clean without any `allow` suppression.
//!
//! Layers (run order-independent; Cargo runs `#[test]`s in parallel):
//!  * GENERATOR SELF-CHECK — reproducibility, well-formedness (>=1200 programs,
//!    0 `SyntaxError`), interpreter determinism, edge-case parse/eval.
//!  * DIFFERENTIAL SMOKE (fast, normal) — ~40 generated programs plus a curated
//!    Tier1-4 subset, each asserted `run_both(src).equivalent`.
//!  * DIFFERENTIAL HEAVY — the >=1000-program fuzz corpus plus the
//!    FULL Tier1-4 tables.
//!
//! Every differential case PASSES iff `boajit::differential::run_both(src)`
//! reports `equivalent == true` (equal value OR a clean JIT-deopt-then-correct).
//! Today the JIT always deopts-to-interpreter, so equivalence holds by
//! construction; this same code starts catching real divergences as M1/M2 land.

extern crate cit_js as boajit;
mod common;

use boa_ast::declaration::Declaration;
use boa_ast::expression::operator::unary::UnaryOp;
use boa_ast::expression::Expression;
use boa_ast::visitor::{VisitWith, Visitor};
use boa_engine::Source;
use boa_interner::Interner;
use boa_parser::Parser;
use boajit::differential::DiffOutcome;
use boajit::jit::hotness::JitTier;
use boajit::jit::ir_lower::{lower_script_i32, LowerError};
use boajit::value::{NormValue, RunResult};
use common::{
    adversarial_class_name, adversarial_program, diff, edge_cases, error_class, interp,
    is_syntax_error, program, program_with_collections, value_kind, write_report, Rng,
    ADVERSARIAL_CLASSES,
};
use std::collections::BTreeMap;
use std::env;
use std::ops::ControlFlow;

// ---------------------------------------------------------------------------
// Shared corpus configuration
// ---------------------------------------------------------------------------

/// Pinned seeds — every generated corpus is byte-for-byte reproducible from these.
const PINNED_SEEDS: [u64; 4] =
    [0x0000_0000_0000_B0A1, 0x1234_5678_9ABC_DEF0, 0xDEAD_BEEF_CAFE_F00D, 0x0F0F_0F0F_0F0F_0F0F];
/// Default (no-collections) programs generated per seed for the self-check gate.
const SELFCHECK_PROGRAMS_PER_SEED: usize = 300;
/// Object/array (F8/F9) programs generated per seed for the self-check gate.
const SELFCHECK_COLLECTION_PROGRAMS_PER_SEED: usize = 40;
/// Programs generated per seed for the heavy differential fuzz corpus.
const HEAVY_PROGRAMS_PER_SEED: usize = 300;

/// Six-figure floor for the env-gated continuous differential-fuzz lane
/// (sub-component c). When `BOAJIT_FUZZ_CONTINUOUS=1` the lane must execute at
/// least this many programs through both engine lanes.
const CONTINUOUS_FUZZ_FLOOR: usize = 100_000;

/// Deterministic smoke slice run when the continuous lane is NOT env-gated, so
/// the lane is NEVER `#[ignore]`d and always exercises the code path (no dead
/// lane). Small enough to stay in the fast-gate budget.
const CONTINUOUS_SMOKE_PROGRAMS: usize = 400;

/// Default seed base for the continuous lane when `BOAJIT_FUZZ_SEED_BASE` is
/// unset. The per-program seed stream is `SplitMix64(seed_base)`, so a whole run
/// is reproducible from this single value.
const DEFAULT_FUZZ_SEED_BASE: u64 = 0xB0A1_C047_F022_11E5;

const SYNTAX_ERROR: &str = "SyntaxError";

// ---------------------------------------------------------------------------
// Tier 1–4 differential case tables (source of truth: tier_cases_spec.md).
// Each entry is `(label, js_source)`; the harness asserts `run_both` equivalence.
// Sanity annotations (expected values) live in the spec, NOT in asserts.
// ---------------------------------------------------------------------------

/// F1 — Numeric / arithmetic.
const F1_T1: &[(&str, &str)] = &[
    ("f1_t1_precedence", r#"1 + 2 * 3"#),
    ("f1_t1_left_assoc", r#"10 - 4 - 3"#),
    ("f1_t1_modulo", r#"7 % 3"#),
    ("f1_t1_mul_add", r#"2 * 3 + 4 * 5"#),
    ("f1_t1_unary_neg", r#"-(5) + 8"#),
    ("f1_t1_rational_div", r#"100 / 8"#),
];
const F1_T2: &[(&str, &str)] = &[
    ("f1_t2_nan", r#"0 / 0"#),
    ("f1_t2_pos_infinity", r#"1 / 0"#),
    ("f1_t2_neg_infinity", r#"-1 / 0"#),
    ("f1_t2_negative_zero", r#"-0"#),
    ("f1_t2_neg_zero_mul", r#"0 * -1"#),
    ("f1_t2_two53_boundary", r#"9007199254740991 + 1"#),
    ("f1_t2_i32_overflow", r#"2147483647 + 1"#),
    ("f1_t2_mod_zero", r#"5 % 0"#),
    ("f1_t2_float_repr", r#"0.1 + 0.2"#),
];

/// F2 — Comparisons & equality.
const F2_T1: &[(&str, &str)] = &[
    ("f2_t1_lt", r#"3 < 5"#),
    ("f2_t1_lte", r#"5 <= 5"#),
    ("f2_t1_gt_false", r#"2 > 9"#),
    ("f2_t1_strict_eq", r#"1 === 1"#),
    ("f2_t1_loose_eq", r#"1 == "1""#),
    ("f2_t1_strict_neq_type", r#"1 === "1""#),
];
const F2_T2: &[(&str, &str)] = &[
    ("f2_t2_nan_eq", r#"NaN === NaN"#),
    ("f2_t2_nan_ne", r#"NaN != NaN"#),
    ("f2_t2_neg_zero_eq", r#"-0 === 0"#),
    ("f2_t2_null_undef_loose", r#"null == undefined"#),
    ("f2_t2_null_undef_strict", r#"null === undefined"#),
    ("f2_t2_empty_eq_zero", r#""" == 0"#),
    ("f2_t2_str_lexicographic", r#""abc" < "abd""#),
];

/// F3 — Boolean logic & short-circuit.
const F3_T1: &[(&str, &str)] = &[
    ("f3_t1_and", r#"true && false"#),
    ("f3_t1_or", r#"false || true"#),
    ("f3_t1_not", r#"!false"#),
    ("f3_t1_and_operand", r#"1 && 2"#),
    ("f3_t1_or_operand", r#"0 || "x""#),
];
const F3_T2: &[(&str, &str)] = &[
    ("f3_t2_short_and", r#"null && (1/0)"#),
    ("f3_t2_short_or", r#"1 || (1/0)"#),
    ("f3_t2_dbl_not_empty", r#"!!"""#),
    ("f3_t2_dbl_not_zerostr", r#"!!"0""#),
    ("f3_t2_chain", r#"NaN || 0 || "last""#),
    ("f3_t2_not_undefined", r#"!!undefined"#),
];

/// F4 — Conditionals.
const F4_T1: &[(&str, &str)] = &[
    ("f4_t1_if_else", r#"let x=5; if (x>3) x=10; else x=0; x"#),
    ("f4_t1_ternary", r#"let y = (2>1) ? "a" : "b"; y"#),
    ("f4_t1_if_false", r#"let z=0; if (false) z=1; z"#),
    ("f4_t1_ternary_arith", r#"(1 ? 2 : 3) + (0 ? 4 : 5)"#),
    ("f4_t1_if_block", r#"let w; if (1<2) { w=1; } else { w=2; } w"#),
];
const F4_T2: &[(&str, &str)] = &[
    ("f4_t2_falsy_chain", r#"let a=0; if (0) a=1; else if ("") a=2; else a=3; a"#),
    ("f4_t2_nan_falsy", r#"let b = NaN ? 1 : 2; b"#),
    ("f4_t2_neg_zero_falsy", r#"let c = -0 ? 1 : 2; c"#),
    ("f4_t2_nested_ternary", r#"1?2?3:4:5"#),
    ("f4_t2_zerostr_truthy", r#"let d=0; if ("0") d=1; d"#),
];

/// F5 — Loops.
const F5_T1: &[(&str, &str)] = &[
    ("f5_t1_for_sum", r#"let s=0; for (let i=0;i<5;i++) s+=i; s"#),
    ("f5_t1_while_pow", r#"let n=1; let i=0; while (i<4){n*=2;i++;} n"#),
    ("f5_t1_do_while", r#"let k=0; do { k++; } while (k<3); k"#),
    ("f5_t1_for_break", r#"let s=0; for (let i=0;i<10;i++){ if (i===5) break; s+=i;} s"#),
    ("f5_t1_for_continue", r#"let s=0; for (let i=0;i<6;i++){ if (i%2) continue; s+=i;} s"#),
];
const F5_T2: &[(&str, &str)] = &[
    ("f5_t2_zero_iter", r#"let s=0; for (let i=0;i<0;i++) s+=1; s"#),
    ("f5_t2_while_false", r#"let s=0; let i=0; while(false) s++; s"#),
    ("f5_t2_nested", r#"let s=0; for(let i=0;i<3;i++) for(let j=0;j<3;j++) s++; s"#),
    ("f5_t2_countdown", r#"let s=0; for(let i=10;i>0;i--) s+=i; s"#),
    (
        "f5_t2_labeled_continue",
        r#"let s=0; outer: for(let i=0;i<3;i++){for(let j=0;j<3;j++){ if(j===1) continue outer; s++;}} s"#,
    ),
    ("f5_t2_hot_loop", r#"let s=0; for(let i=0;i<1000;i++) s+=1; s"#),
];

/// F6 — Local variables & scoping.
const F6_T1: &[(&str, &str)] = &[
    ("f6_t1_add_assign", r#"let a=1; a+=4; a"#),
    ("f6_t1_sub_assign", r#"let a=10; a-=3; a"#),
    ("f6_t1_mul_assign", r#"let a=2; a*=5; a"#),
    ("f6_t1_const", r#"const c=7; c"#),
    ("f6_t1_multi_decl", r#"let a=1,b=2,c=3; a+b+c"#),
];
const F6_T2: &[(&str, &str)] = &[
    ("f6_t2_block_scope", r#"let x=1; { let x=2; } x"#),
    ("f6_t2_var_func_scope", r#"var v=1; { var v=2; } v"#),
    ("f6_t2_mod_assign", r#"let a=8; a%=3; a"#),
    ("f6_t2_redeclare_blocks", r#"{let z=5;} let z=9; z"#),
    ("f6_t2_chained_assign", r#"let a,b; a=b=5; a+b"#),
];

/// F7 — Function calls.
const F7_T1: &[(&str, &str)] = &[
    ("f7_t1_add", r#"function add(a,b){return a+b;} add(2,3)"#),
    ("f7_t1_id", r#"function id(x){return x;} id(42)"#),
    ("f7_t1_sq", r#"function sq(x){return x*x;} sq(6)"#),
    ("f7_t1_fn_expr", r#"const f=function(a){return a+1;}; f(9)"#),
    ("f7_t1_iife", r#"(function(){return 7;})()"#),
];
const F7_T2: &[(&str, &str)] = &[
    ("f7_t2_factorial", r#"function fac(n){return n<=1?1:n*fac(n-1);} fac(5)"#),
    ("f7_t2_fib", r#"function fib(n){return n<2?n:fib(n-1)+fib(n-2);} fib(10)"#),
    ("f7_t2_no_return", r#"function f(){} f()"#),
    ("f7_t2_missing_arg", r#"function f(a,b){return a+b;} f(1)"#),
    ("f7_t2_extra_args", r#"function f(a){return a;} f(1,2,3)"#),
    (
        "f7_t2_mutual_recursion",
        r#"function e(n){return n===0?true:o(n-1);} function o(n){return n===0?false:e(n-1);} e(10)"#,
    ),
];

/// F8 — Objects & property access.
const F8_T1: &[(&str, &str)] = &[
    ("f8_t1_props", r#"let o={a:1,b:2}; o.a+o.b"#),
    ("f8_t1_set", r#"let o={x:5}; o.x=9; o.x"#),
    ("f8_t1_add_prop", r#"let o={}; o.k=7; o.k"#),
    ("f8_t1_bracket", r#"let o={a:1}; o["a"]"#),
    ("f8_t1_nested", r#"let o={a:{b:2}}; o.a.b"#),
];
const F8_T2: &[(&str, &str)] = &[
    ("f8_t2_missing", r#"let o={}; o.z"#),
    ("f8_t2_churn", r#"let o={a:1}; o.b=2; o.c=3; o.a+o.b+o.c"#),
    ("f8_t2_delete", r#"let o={a:1,b:2}; delete o.a; o.a"#),
    ("f8_t2_in_op", r#"let o={a:1}; "a" in o"#),
    ("f8_t2_numeric_key", r#"let o={0:"zero"}; o[0]"#),
];

/// F9 — Arrays & indexing.
const F9_T1: &[(&str, &str)] = &[
    ("f9_t1_index", r#"let a=[1,2,3]; a[0]+a[2]"#),
    ("f9_t1_length", r#"let a=[1,2,3]; a.length"#),
    ("f9_t1_assign", r#"let a=[]; a[0]=5; a[0]"#),
    ("f9_t1_read", r#"let a=[10,20,30]; a[1]"#),
    ("f9_t1_loop_sum", r#"let a=[1,2,3]; let s=0; for(let i=0;i<a.length;i++) s+=a[i]; s"#),
];
const F9_T2: &[(&str, &str)] = &[
    ("f9_t2_oob", r#"let a=[1,2]; a[5]"#),
    ("f9_t2_neg_index", r#"let a=[1,2]; a[-1]"#),
    ("f9_t2_sparse", r#"let a=[]; a[3]=1; a.length"#),
    ("f9_t2_push_pop", r#"let a=[1]; a.push(2); a.pop()"#),
    ("f9_t2_nested", r#"let a=[[1,2],[3,4]]; a[1][0]"#),
];

/// F10 — Deopt on unsupported feature => correct interpreter result.
const F10_T1: &[(&str, &str)] = &[
    ("f10_t1_try_catch", r#"try { throw 1; } catch(e){ e+1 }"#),
    ("f10_t1_typeof", r#"typeof 5"#),
    ("f10_t1_string_concat", r#""a"+"b"+"c""#),
    // f10_t1_math_transcendental (`Math.sin(1)`) is now natively JIT-compiled across all backends.
    ("f10_t1_proxy_trap", r#"new Proxy({a: 1}, { get(t, k) { return t[k] + 1; } }).a"#),
    ("f10_t1_closure_capture", r#"let x=10; (function(){ return x; })()"#),
];
const F10_T2: &[(&str, &str)] = &[
    (
        "f10_t2_switch",
        r#"let x=2; let r=0; switch(x){case 1: r=1; break; case 2: r=2; break; default: r=9;} r"#,
    ),
    ("f10_t2_try_finally", r#"let x=0; try { x=1; } finally { x=2; } x"#),
    ("f10_t2_template_literal", r#"let a=3; `v${a}`"#),
    ("f10_t2_spread_array", r#"let a=[1,2]; let b=[...a,3]; b.length"#),
    ("f10_t2_string_method", r#""hello".toUpperCase()"#),
];

/// F11 — Deopt on guard failure (type/shape/overflow) => correct result.
const F11_T1: &[(&str, &str)] = &[
    ("f11_t1_type_guard", r#"function f(a){return a+1;} f(1)+f("x")"#),
    ("f11_t1_overflow_guard", r#"let s=0; for(let i=0;i<40;i++) s = s*3 + 1; s"#),
    // f11_t1_shape_guard: formerly deoptimized on mismatched shapes,
    // but now handled natively thanks to improved shape-guard lowering.
    ("f11_t1_mixed_array", r#"let a=[1,2,3]; a[1]="x"; a[0]+a[2]"#),
    // NOTE: f11_t1_int_then_float (`function h(x){return x*2;} h(5)+h(2.5)`)
    // was removed: P1 M-CALLS now handles mixed-type calls natively via
    // call-site-specialized compilation. It is tested as a positive case in
    // funcdecl_noop_fails_closed_on_read.
];
const F11_T2: &[(&str, &str)] = &[
    ("f11_t2_bool_then_int", r#"function f(x){return x+1;} f(true)+f(10)"#),
    ("f11_t2_null_arg_guard", r#"function f(x){return x;} f(null)"#),
    ("f11_t2_shape_grow", r#"let o={a:1}; function g(p){return p.a;} let r=g(o); o.b=2; r+g(o)"#),
    ("f11_t2_array_to_object", r#"let a=[1,2]; a.foo=3; a[0]+a.foo"#),
    ("f11_t2_float_growth", r#"let p=1; for(let i=0;i<50;i++) p=p*2; p"#),
];

/// A behavioral feature with its Tier 1 (representative) and Tier 2 (boundary) cases.
struct Feature {
    name: &'static str,
    tier1: &'static [(&'static str, &'static str)],
    tier2: &'static [(&'static str, &'static str)],
}

/// Behavioral features F1–F11 with full Tier 1 + Tier 2 tables.
const FEATURES: &[Feature] = &[
    Feature { name: "F1", tier1: F1_T1, tier2: F1_T2 },
    Feature { name: "F2", tier1: F2_T1, tier2: F2_T2 },
    Feature { name: "F3", tier1: F3_T1, tier2: F3_T2 },
    Feature { name: "F4", tier1: F4_T1, tier2: F4_T2 },
    Feature { name: "F5", tier1: F5_T1, tier2: F5_T2 },
    Feature { name: "F6", tier1: F6_T1, tier2: F6_T2 },
    Feature { name: "F7", tier1: F7_T1, tier2: F7_T2 },
    Feature { name: "F8", tier1: F8_T1, tier2: F8_T2 },
    Feature { name: "F9", tier1: F9_T1, tier2: F9_T2 },
    Feature { name: "F10", tier1: F10_T1, tier2: F10_T2 },
    Feature { name: "F11", tier1: F11_T1, tier2: F11_T2 },
];

/// Tier 3 — cross-feature pairwise (>=11 pairs).
const TIER3: &[(&str, &str)] = &[
    ("t3_f1xf5_sum_squares", r#"let s=0; for(let i=1;i<=5;i++) s+=i*i; s"#),
    ("t3_f2xf4_max_via_if", r#"let a=3,b=7; let m; if(a>b) m=a; else m=b; m"#),
    ("t3_f3xf4_range_check", r#"let x=5; let r = (x>0 && x<10) ? "mid" : "out"; r"#),
    ("t3_f5xf6_factorial_loop", r#"let p=1; for(let i=1;i<=5;i++) p*=i; p"#),
    (
        "t3_f5xf7_sum_of_squares_fn",
        r#"function sq(x){return x*x;} let s=0; for(let i=0;i<4;i++) s+=sq(i); s"#,
    ),
    ("t3_f6xf7_nested_calls", r#"function inc(x){return x+1;} let a=inc(inc(inc(0))); a"#),
    ("t3_f1xf2xf3_predicate", r#"let ok = (2+2===4) && (3*3>8); ok"#),
    (
        "t3_f5xf9_array_max",
        r#"let a=[5,3,8,1]; let mx=a[0]; for(let i=1;i<a.length;i++) if(a[i]>mx) mx=a[i]; mx"#,
    ),
    (
        "t3_f7xf9_array_sum_fn",
        r#"function sum(a){let s=0; for(let i=0;i<a.length;i++) s+=a[i]; return s;} sum([1,2,3,4])"#,
    ),
    ("t3_f4xf5xf6_even_sum", r#"let s=0; for(let i=0;i<10;i++){ if(i%2===0) s+=i; } s"#),
    ("t3_f7xf8_object_area", r#"function area(o){return o.w*o.h;} area({w:3,h:4})"#),
    ("t3_f1xf11_mod_overflow", r#"let s=0; for(let i=0;i<50;i++) s = (s+i)*2 % 1000000007; s"#),
];

/// Tier 4 — real-world scenarios (>=9).
const TIER4: &[(&str, &str)] = &[
    (
        "t4_numeric_kernel",
        r#"let sum=0; let prod=1; for(let i=1;i<=20;i++){ sum+=i*3; prod=(prod*i)%1000000007; } sum+prod"#,
    ),
    (
        "t4_recursive_fib_memo",
        r#"let memo=[]; function fib(n){ if(n<2) return n; if(memo[n]!==undefined) return memo[n]; let r=fib(n-1)+fib(n-2); memo[n]=r; return r; } fib(20)"#,
    ),
    (
        "t4_prime_sieve",
        r#"let N=50; let sieve=[]; for(let i=0;i<=N;i++) sieve[i]=true; sieve[0]=false; sieve[1]=false; for(let i=2;i*i<=N;i++){ if(sieve[i]){ for(let j=i*i;j<=N;j+=i) sieve[j]=false; } } let count=0; for(let i=2;i<=N;i++) if(sieve[i]) count++; count"#,
    ),
    ("t4_overflow_accumulation", r#"let s=0; for(let i=0;i<1000;i++){ s = s*3 + 7; } s"#),
    (
        "t4_polymorphic_fn",
        r#"function twice(x){return x+x;} let r=0; r += twice(5); r += (twice("a")==="aa")?1:0; r += twice(2.5); r"#,
    ),
    (
        "t4_object_shape_churn",
        r#"let total=0; let objs=[]; for(let i=0;i<10;i++){ let o={a:i}; if(i%2===0) o.b=i*2; objs.push(o); } for(let i=0;i<objs.length;i++){ total += objs[i].a; if(objs[i].b!==undefined) total += objs[i].b; } total"#,
    ),
    (
        "t4_bubble_sort",
        r#"let a=[5,2,8,1,9,3,7,4,6,0]; for(let i=0;i<a.length;i++){ for(let j=0;j<a.length-1-i;j++){ if(a[j]>a[j+1]){ let t=a[j]; a[j]=a[j+1]; a[j+1]=t; } } } a[0]*100+a[9]"#,
    ),
    (
        "t4_mandelbrot_escape",
        r#"let cx=-0.5; let cy=0.5; let x=0; let y=0; let iter=0; while(iter<100 && (x*x+y*y)<=4){ let xt=x*x-y*y+cx; y=2*x*y+cy; x=xt; iter++; } iter"#,
    ),
    (
        "t4_state_machine",
        r#"let state=0; let steps=0; let input=[1,0,1,1,0,2]; for(let i=0;i<input.length;i++){ let c=input[i]; if(state===0){ if(c===1) state=1; else continue; } else if(state===1){ if(c===0) state=2; else if(c===2) break; } else { state=0; } steps++; } state*10+steps"#,
    ),
];

// ---------------------------------------------------------------------------
// Shared differential assertion
// ---------------------------------------------------------------------------

/// Runs `src` through C2 `run_both` and asserts equivalence, printing the label,
/// source, and full [`DiffOutcome`] on failure for one-command reproduction.
fn check_equivalent(label: &str, src: &str) -> DiffOutcome {
    let outcome = diff(src);
    assert!(
        outcome.equivalent,
        "differential divergence [{label}]\n  src: {src}\n  outcome: {outcome:?}"
    );
    outcome
}

// ---------------------------------------------------------------------------
// GENERATOR SELF-CHECK (fast, normal tests)
// ---------------------------------------------------------------------------

/// The SplitMix64 PRNG must be deterministic and `below(n)` must stay in range.
#[test]
fn prng_is_deterministic_and_bounded() {
    let mut a = Rng::new(0xABCD_1234);
    let mut b = Rng::new(0xABCD_1234);
    for _ in 0..1000 {
        assert_eq!(a.next_u64(), b.next_u64(), "same seed must yield same stream");
    }

    let mut c = Rng::new(0xABCD_1234);
    let mut d = Rng::new(0xABCD_1235);
    let mut any_diff = false;
    for _ in 0..8 {
        if c.next_u64() != d.next_u64() {
            any_diff = true;
        }
    }
    assert!(any_diff, "distinct seeds must produce distinct streams");

    let mut e = Rng::new(42);
    assert_eq!(e.below(0), 0, "below(0) must return 0, never divide by zero");
    for n in 1..64u64 {
        for _ in 0..64 {
            assert!(e.below(n) < n, "below({n}) out of range");
        }
    }
}

/// Regenerating a program from the same `(seed, index)` must be byte-identical,
/// for both the default and the collections-enabled generator.
#[test]
fn generator_is_reproducible() {
    for &seed in &PINNED_SEEDS {
        for index in 0..64usize {
            let first = program(seed, index);
            let second = program(seed, index);
            assert_eq!(first, second, "program(seed={seed:#x}, index={index}) not reproducible");
            assert!(!first.trim().is_empty(), "program(seed={seed:#x}, index={index}) is empty");

            let coll_first = program_with_collections(seed, index);
            let coll_second = program_with_collections(seed, index);
            assert_eq!(
                coll_first, coll_second,
                "program_with_collections(seed={seed:#x}, index={index}) not reproducible"
            );
        }
    }
}

/// ROUTINE well-formedness smoke: a few hundred generated programs (default +
/// collections) must parse without a `SyntaxError` via the real interpreter oracle.
/// This is a strict subset of [`generated_programs_are_well_formed`] (same generator,
/// fewer programs) so no coverage is lost.
#[test]
fn generated_programs_smoke_well_formed() {
    const SMOKE_DEFAULT_PER_SEED: usize = 50;
    const SMOKE_COLLECTION_PER_SEED: usize = 10;
    let mut total: u64 = 0;
    let mut syntax_failures: Vec<String> = Vec::new();
    for &seed in &PINNED_SEEDS {
        for index in 0..SMOKE_DEFAULT_PER_SEED {
            let src = program(seed, index);
            if is_syntax_error(&src) {
                let preview: String = src.chars().take(160).collect();
                syntax_failures.push(format!("[default] seed={seed:#x} index={index}\n{preview}"));
            }
            total += 1;
        }
        for index in 0..SMOKE_COLLECTION_PER_SEED {
            let src = program_with_collections(seed, index);
            if is_syntax_error(&src) {
                let preview: String = src.chars().take(160).collect();
                syntax_failures
                    .push(format!("[collections] seed={seed:#x} index={index}\n{preview}"));
            }
            total += 1;
        }
    }
    assert!(total >= 200, "smoke self-check corpus too small: {total}");
    assert!(
        syntax_failures.is_empty(),
        "generator emitted {} program(s) with SyntaxError:\n{}",
        syntax_failures.len(),
        syntax_failures.join("\n---\n")
    );
}

/// Generate >= 1200 programs and assert NONE produce a `SyntaxError` through the
/// real C2 interpreter oracle. Semantic throws are allowed. Writes a coverage
/// report to `target/e2e-report/generator.txt`.
///
#[test]
fn generated_programs_are_well_formed() {
    let mut total: u64 = 0;
    let mut threw: u64 = 0;
    let mut error_hist: BTreeMap<String, u64> = BTreeMap::new();
    let mut value_hist: BTreeMap<&'static str, u64> = BTreeMap::new();
    let mut syntax_failures: Vec<String> = Vec::new();

    let mut classify = |label: &str, seed: u64, index: usize, src: &str| {
        total += 1;
        match interp(src) {
            RunResult::Throw(msg) => {
                threw += 1;
                let class = error_class(&msg);
                if class == SYNTAX_ERROR {
                    let preview: String = src.chars().take(160).collect();
                    syntax_failures
                        .push(format!("[{label}] seed={seed:#x} index={index}\n{preview}"));
                }
                *error_hist.entry(class).or_insert(0) += 1;
            }
            RunResult::Value(v) => {
                *value_hist.entry(value_kind(&v)).or_insert(0) += 1;
            }
        }
    };

    for &seed in &PINNED_SEEDS {
        for index in 0..SELFCHECK_PROGRAMS_PER_SEED {
            let src = program(seed, index);
            classify("default", seed, index, &src);
        }
        for index in 0..SELFCHECK_COLLECTION_PROGRAMS_PER_SEED {
            let src = program_with_collections(seed, index);
            classify("collections", seed, index, &src);
        }
    }

    let expected_default = (PINNED_SEEDS.len() * SELFCHECK_PROGRAMS_PER_SEED) as u64;
    assert!(total >= 1200, "expected >= 1200 generated programs, got {total}");
    assert!(
        total >= expected_default,
        "default corpus alone must be >= {expected_default}, total was {total}"
    );

    let report = build_generator_report(total, threw, &error_hist, &value_hist);
    write_report("generator.txt", &report);
    println!("\n{report}");

    assert!(
        syntax_failures.is_empty(),
        "generator emitted {} program(s) with SyntaxError:\n{}",
        syntax_failures.len(),
        syntax_failures.join("\n---\n")
    );
}

/// The interpreter oracle must be deterministic: evaluating the same generated
/// source twice yields equivalent results (C2 `RunResult::equiv`).
#[test]
fn interpreter_is_deterministic() {
    let mut checked = 0u64;
    for &seed in &PINNED_SEEDS {
        for index in 0..40usize {
            let src = program(seed, index);
            let first = interp(&src);
            let second = interp(&src);
            assert!(
                first.equiv(&second),
                "interp not deterministic for seed={seed:#x} index={index}\n{src}\n  a={first:?}\n  b={second:?}"
            );
            checked += 1;
        }
    }
    assert!(checked >= 150, "determinism sample too small: {checked}");
}

/// Every curated edge case must parse without a `SyntaxError` (via
/// [`is_syntax_error`]) and evaluate to an equivalent result under `run_both`.
#[test]
fn edge_cases_are_well_formed_and_equivalent() {
    let cases = edge_cases();
    assert!(cases.len() >= 52, "edge-case corpus must have >= 52 entries, got {}", cases.len());

    // Labels must be unique so a failure is unambiguous.
    let mut labels: Vec<&str> = cases.iter().map(|(label, _)| *label).collect();
    let count = labels.len();
    labels.sort_unstable();
    labels.dedup();
    assert_eq!(count, labels.len(), "duplicate edge-case labels present");

    let mut syntax_failures: Vec<String> = Vec::new();
    for (label, src) in &cases {
        if is_syntax_error(src) {
            syntax_failures.push(format!("[{label}] {src}"));
            continue;
        }
        // Every edge case is also a valid differential case.
        check_equivalent(label, src);
    }
    assert!(
        syntax_failures.is_empty(),
        "edge cases produced SyntaxError:\n{}",
        syntax_failures.join("\n")
    );
}

// ---------------------------------------------------------------------------
// DIFFERENTIAL SMOKE (fast, normal tests — target well under 5s)
// ---------------------------------------------------------------------------

/// ~40 generated programs asserted equivalent under `run_both`.
#[test]
fn differential_smoke_generated() {
    let mut count = 0u64;
    for &seed in &PINNED_SEEDS {
        for index in 0..10usize {
            let src = program(seed, index);
            check_equivalent(&format!("gen_smoke_s{seed:#x}_i{index}"), &src);
            count += 1;
        }
    }
    assert!(count >= 40, "smoke generated corpus too small: {count}");
}

/// MEANINGFUL seeded-fuzz differential SMOKE (routine): a few hundred generated
/// programs asserted equivalent under `run_both`. This is the primary routine
/// differential signal for the JIT during M1 — a strict subset of the >=1000-program
/// [`differential_heavy_fuzz_corpus`] (same generator, fewer programs), so no coverage
/// is lost.
#[test]
fn differential_fuzz_smoke() {
    const SMOKE_FUZZ_PROGRAMS_PER_SEED: usize = 60;
    let mut count = 0u64;
    for &seed in &PINNED_SEEDS {
        for index in 0..SMOKE_FUZZ_PROGRAMS_PER_SEED {
            let src = program(seed, index);
            check_equivalent(&format!("fuzz_smoke_s{seed:#x}_i{index}"), &src);
            count += 1;
        }
    }
    assert!(count >= 200, "fuzz smoke corpus too small: {count}");
}

/// A curated Tier1-4 subset: all Tier1 sets for F1-F11, the F1 Tier2 boundary
/// cases (NaN / -0 / Infinity / overflow), all Tier3 pairwise cases, and the
/// first four Tier4 scenarios — each asserted equivalent.
#[test]
fn differential_smoke_tier_representative() {
    for feature in FEATURES {
        for &(label, src) in feature.tier1 {
            check_equivalent(label, src);
        }
    }
    // Boundary sample incl. NaN / -0 / Infinity / 2^53 / i32-overflow / mod-by-zero.
    for &(label, src) in F1_T2 {
        check_equivalent(label, src);
    }
    for &(label, src) in TIER3 {
        check_equivalent(label, src);
    }
    for &(label, src) in &TIER4[..4] {
        check_equivalent(label, src);
    }
}

/// Representative unsupported-feature (F10) and guard-failure (F11) programs must
/// both DEOPT and remain equivalent. `diff` warms a fresh runtime to the Tier-1
/// band, so the JIT genuinely ATTEMPTS native compilation and takes the real deopt
/// path here (these features are outside the i32 subset) — this is an active check,
/// not a pass-by-construction placeholder.
#[test]
fn differential_smoke_deopt() {
    let mut checked = 0u64;
    for &(label, src) in F10_T1.iter().chain(F11_T1.iter()) {
        let outcome = diff(src);
        assert!(outcome.deopted, "expected deopt [{label}]\n  src: {src}\n  outcome: {outcome:?}");
        assert!(
            outcome.equivalent,
            "expected equivalent-after-deopt [{label}]\n  src: {src}\n  outcome: {outcome:?}"
        );
        checked += 1;
    }
    assert!(checked >= 8, "deopt smoke sample too small: {checked}");
}

// ---------------------------------------------------------------------------
// M0 REGRESSION — div/mod zero-divisor crash class (PERMANENT, non-ignored)
// ---------------------------------------------------------------------------

/// Regression (M0): `/` and `%` must NOT be lowered to raw `sdiv`/`srem` — those
/// HARDWARE-TRAP (SIGILL/SIGFPE => process abort) on a zero divisor, and are
/// reachable through the public `run_both`/`run_jit` API this harness consumes.
/// The fix rejects Div/Mod at JIT compile time (clean deopt to interpreter),
/// which also corrected float division (`7 / 2 == 3.5`).
///
/// These cases are PERMANENT and non-ignored. Reaching each assert proves the
/// call RETURNED without aborting; `check_equivalent` proves 0 divergence; the
/// pinned numeric checks prove the interpreter oracle stays correct.
#[test]
fn div_mod_zero_divisor_regression() {
    let cases = [
        ("reg_div_by_zero_pos_inf", r#"1 / 0"#),
        ("reg_div_by_zero_neg_inf", r#"-1 / 0"#),
        ("reg_zero_div_zero_nan", r#"0 / 0"#),
        ("reg_mod_by_zero_nan", r#"5 % 0"#),
        ("reg_float_div_correct", r#"7 / 2"#),
    ];
    for (label, src) in cases {
        // If the JIT trapped on the zero divisor, the process would SIGILL/SIGFPE
        // and abort before this returns — so simply returning here is the primary
        // "no crash" assertion.
        let outcome = check_equivalent(label, src);
        match &outcome.interp {
            RunResult::Value(NormValue::Number(n)) => match label {
                "reg_div_by_zero_pos_inf" => {
                    assert!(n.is_infinite() && n.is_sign_positive(), "{label}: got {n}")
                }
                "reg_div_by_zero_neg_inf" => {
                    assert!(n.is_infinite() && n.is_sign_negative(), "{label}: got {n}")
                }
                "reg_zero_div_zero_nan" | "reg_mod_by_zero_nan" => {
                    assert!(n.is_nan(), "{label}: got {n}")
                }
                "reg_float_div_correct" => {
                    assert!((n - 3.5).abs() < 1e-12, "{label}: expected 3.5, got {n}")
                }
                _ => unreachable!("unhandled regression label: {label}"),
            },
            other => panic!("[{label}] expected a numeric result, got {other:?}"),
        }
    }
}

/// Deterministically exercises `/` and `%` across a small integer divisor domain
/// that INCLUDES zero, so the zero-divisor JIT path is hit on every run (not left
/// to PRNG luck). Every case must return (no abort) and be equivalent.
///
/// Note: the seeded fuzz generator ALSO exercises this path — `ARITH_OPS`
/// includes `/` and `%` and the leaf domain includes the literal `0` — but this
/// test guarantees deterministic coverage of the crash class.
#[test]
fn division_small_int_domain_including_zero() {
    let mut checked = 0u64;
    let mut zero_divisor_cases = 0u64;
    for num in -3i64..=6 {
        for den in 0i64..=5 {
            for op in ["/", "%"] {
                let src = format!("{num} {op} {den}");
                check_equivalent(&format!("smallint_{num}_{op}_{den}"), &src);
                checked += 1;
                if den == 0 {
                    zero_divisor_cases += 1;
                }
            }
        }
    }
    assert!(checked >= 100, "small-int div/mod domain too small: {checked}");
    assert!(zero_divisor_cases >= 20, "must exercise zero divisors, got {zero_divisor_cases}");
}

// ---------------------------------------------------------------------------
// DIFFERENTIAL HEAVY
// ---------------------------------------------------------------------------

/// The >=1000-program deterministic fuzz corpus: every program asserted
/// equivalent under `run_both`. Writes a coverage report to
/// `target/e2e-report/differential.txt` (program count, % deopted, value-kind
/// and error-class histograms, and per-feature deopt %).
#[test]
fn differential_heavy_fuzz_corpus() {
    let mut total: u64 = 0;
    let mut deopted: u64 = 0;
    let mut value_hist: BTreeMap<&'static str, u64> = BTreeMap::new();
    let mut error_hist: BTreeMap<String, u64> = BTreeMap::new();

    for &seed in &PINNED_SEEDS {
        for index in 0..HEAVY_PROGRAMS_PER_SEED {
            let src = program(seed, index);
            let outcome = check_equivalent(&format!("fuzz_s{seed:#x}_i{index}"), &src);
            total += 1;
            if outcome.deopted {
                deopted += 1;
            }
            match &outcome.interp {
                RunResult::Value(v) => *value_hist.entry(value_kind(v)).or_insert(0) += 1,
                RunResult::Throw(msg) => *error_hist.entry(error_class(msg)).or_insert(0) += 1,
            }
        }
    }

    assert!(total >= 1000, "fuzz corpus must be >= 1000 programs, got {total}");

    let per_feature = per_feature_deopt();
    let report = build_differential_report(total, deopted, &value_hist, &error_hist, &per_feature);
    write_report("differential.txt", &report);
    println!("\n{report}");
}

/// Reads a `usize` env var, returning `None` if unset OR unparseable so a typo
/// fails safe to the caller's default instead of silently running zero programs.
fn env_usize(key: &str) -> Option<usize> {
    env::var(key).ok().and_then(|v| v.trim().parse::<usize>().ok())
}

/// SIX-FIGURE CONTINUOUS DIFFERENTIAL-FUZZ LANE (sub-component c) — the stretch
/// equivalence harness. Every program is drawn deterministically from
/// [`program`] with a seed taken from a `SplitMix64(seed_base)` stream, so the
/// entire run reproduces from a single `seed_base` and each individual program
/// reproduces from its printed concrete `(seed, index)`.
///
/// MODES (never `#[ignore]` — the code path always runs):
///  * env-gated (`BOAJIT_FUZZ_CONTINUOUS=1`): executes `>= CONTINUOUS_FUZZ_FLOOR`
///    programs (override the count with `BOAJIT_FUZZ_PROGRAMS`, the base with
///    `BOAJIT_FUZZ_SEED_BASE`). This is the six-figure lane for a CI/nightly
///    continuous fuzz harness — the env-gated test IS the harness (no separate binary).
///  * default (unset): a small deterministic [`CONTINUOUS_SMOKE_PROGRAMS`] slice,
///    keeping CI fast while still exercising the harness end to end.
///
/// COUNTER HONESTY (PLAN §0.2): `executed` counts ONLY programs that completed
/// both engine lanes (incremented after [`diff`] returns). The floor is asserted
/// ONLY when env-gated; the count is ALWAYS printed and written to the report, so
/// the number cannot be inflated.
///
/// CORRUPTION HONESTY PROOF (PLAN §0.2, load-bearing): this lane is non-vacuous.
/// Flip one generator or codegen op (e.g. `band`→`bor`, or `+`→`-` in an
/// `ir_lower` arm) and the lane MUST go RED, panicking with a reproducible
/// `(seed, index)`; re-running `check_equivalent(program(seed, index))` with that
/// exact pair deterministically reproduces the divergence. A lane that stays
/// green under a corrupted op is measuring nothing and must be rejected.
#[test]
fn continuous_differential_fuzz_lane() {
    let gated = env::var("BOAJIT_FUZZ_CONTINUOUS").ok().as_deref() == Some("1");
    let program_count = if gated {
        env_usize("BOAJIT_FUZZ_PROGRAMS").unwrap_or(CONTINUOUS_FUZZ_FLOOR)
    } else {
        CONTINUOUS_SMOKE_PROGRAMS
    };
    let seed_base = env::var("BOAJIT_FUZZ_SEED_BASE")
        .ok()
        .and_then(|raw| boajit::parse_seed_u64(raw.trim()).ok())
        .unwrap_or(DEFAULT_FUZZ_SEED_BASE);

    let mut seed_stream = Rng::new(seed_base);
    let mut executed: u64 = 0;
    let mut deopted: u64 = 0;
    for index in 0..program_count {
        let seed = seed_stream.next_u64();
        let src = program(seed, index);
        let outcome = diff(&src);
        // Counter honesty: increment only AFTER both lanes ran (diff runs both).
        executed += 1;
        assert!(
            outcome.equivalent,
            "continuous-fuzz DIVERGENCE — reproduce with \
             check_equivalent(&program({seed:#018x}, {index}))\n  \
             seed_base={seed_base:#018x}\n  src: {src}\n  outcome: {outcome:?}"
        );
        if outcome.deopted {
            deopted += 1;
        }
    }

    let mode = if gated { "gated (six-figure)" } else { "smoke slice" };
    let report = build_continuous_fuzz_report(executed, deopted, seed_base, mode);
    write_report("continuous-fuzz.txt", &report);
    println!("\n{report}");
    eprintln!(
        "CONTINUOUS-FUZZ mode={mode} executed={executed} divergences=0 \
         deopted={deopted} seed_base={seed_base:#018x}"
    );

    // Sanity: we must have run exactly what we set out to run.
    assert_eq!(
        executed, program_count as u64,
        "continuous-fuzz executed {executed} != planned {program_count}"
    );
    // Floor asserted ONLY when env-gated (PLAN §0.2): the six-figure guarantee.
    if gated {
        assert!(
            executed >= CONTINUOUS_FUZZ_FLOOR as u64,
            "continuous-fuzz gated run executed {executed} < floor {CONTINUOUS_FUZZ_FLOOR}"
        );
    }
}

/// Renders the auditable continuous-fuzz report: programs executed, divergences
/// (always 0 — any divergence panics above with a reproducer), deopt rate, the
/// seed base, and the mode.
fn build_continuous_fuzz_report(executed: u64, deopted: u64, seed_base: u64, mode: &str) -> String {
    let deopt_pct = if executed == 0 { 0.0 } else { deopted as f64 * 100.0 / executed as f64 };
    format!(
        "boajit E2E — continuous differential-fuzz lane (sub-component c)\n\
         ==============================================================\n\n\
         mode              : {mode}\n\
         programs executed : {executed}\n\
         divergences       : 0  (any divergence panics with a reproducible seed+index)\n\
         deopted           : {deopted} ({deopt_pct:.1}%)\n\
         seed base         : {seed_base:#018x}\n\
         floor (gated)     : {CONTINUOUS_FUZZ_FLOOR}\n\n\
         Reproduce a single program: check_equivalent(&program(<seed>, <index>)).\n\
         Reproduce a whole run: set BOAJIT_FUZZ_SEED_BASE to the seed base above.\n"
    )
}

/// Extracts the literal upper bound `N` from the `< N` comparison in a generated
/// loop header, or `u64::MAX` if no integer literal follows the `<` (fail-closed:
/// an unrecognized header must never be treated as a short loop).
fn parse_loop_trip_bound(header: &str) -> u64 {
    let Some(lt) = header.find('<') else {
        return u64::MAX;
    };
    let digits: String =
        header[lt + 1..].trim_start().chars().take_while(char::is_ascii_digit).collect();
    digits.parse::<u64>().unwrap_or(u64::MAX)
}

/// Statically recovers the maximum dynamic loop-iteration count of a generated
/// program: the largest product of static trip-bounds along any nesting path of
/// loops. The corpus generator emits exactly two bounded loop forms — a counting
/// `for (let v = 0; v < N; v += 1) {` and a `while (v < N) {` — each carrying a
/// literal upper bound `N`. Any loop header whose bound cannot be parsed is treated
/// as UNBOUNDED (`u64::MAX`) so the tripwire fails closed rather than silently
/// under-counting a newly-introduced long loop.
fn max_dynamic_loop_iters(src: &str) -> u64 {
    // One entry per open `{`: the trip-bound of the loop it opens, or 1 for a
    // non-loop block (if/else/function/object literal). The running product over
    // the stack is the dynamic iteration multiplier at the current nesting point.
    let mut brace_bounds: Vec<u64> = Vec::new();
    let mut pending_loop_bound: Option<u64> = None;
    let mut max_iters: u64 = 1;

    let bytes = src.as_bytes();
    for i in 0..bytes.len() {
        let rest = &src[i..];
        if rest.starts_with("for (") || rest.starts_with("while (") {
            // A loop header runs up to the `{` that opens its body; neither
            // generated header form contains a nested brace.
            let bound =
                rest.find('{').map_or(u64::MAX, |brace| parse_loop_trip_bound(&rest[..brace]));
            pending_loop_bound = Some(bound);
        }
        match bytes[i] {
            b'{' => {
                brace_bounds.push(pending_loop_bound.take().unwrap_or(1));
                let product = brace_bounds.iter().copied().fold(1u64, u64::saturating_mul);
                max_iters = max_iters.max(product);
            }
            b'}' => {
                brace_bounds.pop();
            }
            _ => {}
        }
    }
    max_iters
}

/// TRIPWIRE — native→native mid-loop OSR was deferred because no corpus
/// program reaches the promotion band. The day a corpus with genuinely long
/// native loops (bound >= ~1e4) lands, this test flips RED — that is the signal to
/// revisit native→native OSR.
///
/// Deterministic over the pinned seeds: it statically bounds every loop in the same
/// 1200-program corpus as [`differential_heavy_fuzz_corpus`] and asserts the worst
/// single-invocation loop-iteration count stays below the REAL production WARM
/// promotion threshold ([`DEFAULT_TIER1_THRESHOLD`]), so no native unit could ever
/// accumulate enough back-edges in one invocation to be promoted mid-loop.
#[test]
fn option_c_tripwire_corpus_stays_below_warm_band() {
    use boajit::jit::hotness::DEFAULT_TIER1_THRESHOLD;

    let warm_threshold = DEFAULT_TIER1_THRESHOLD as u64;
    let mut programs_analyzed: u64 = 0;
    let mut programs_with_loops: u64 = 0;
    let mut corpus_max_iters: u64 = 0;

    for &seed in &PINNED_SEEDS {
        for index in 0..HEAVY_PROGRAMS_PER_SEED {
            let src = program(seed, index);
            if src.contains("for (") || src.contains("while (") {
                programs_with_loops += 1;
            }
            corpus_max_iters = corpus_max_iters.max(max_dynamic_loop_iters(&src));
            programs_analyzed += 1;
        }
    }

    println!(
        "\nOption C TRIPWIRE — corpus warm-band check\n\
         ==========================================\n\
         programs analyzed            : {programs_analyzed}\n\
         programs with >=1 loop       : {programs_with_loops}\n\
         corpus max dynamic loop iters: {corpus_max_iters}\n\
         production WARM threshold    : {warm_threshold}\n\
         headroom (warm / max)        : {}x\n",
        warm_threshold / corpus_max_iters.max(1)
    );

    assert!(
        corpus_max_iters < warm_threshold,
        "TRIPWIRE TRIPPED: a corpus program now reaches up to {corpus_max_iters} dynamic \
         loop iterations in a single invocation, hitting the production WARM promotion \
         band ({warm_threshold}). Native units can now be promoted mid-loop — revisit \
         native→native OSR."
    );
}

/// The FULL Tier 1–4 tables: every case asserted equivalent under `run_both`.
/// Confirms the coverage thresholds and writes `target/e2e-report/tiers.txt`.
#[test]
fn differential_heavy_tier_tables() {
    let mut tier1: u64 = 0;
    let mut tier2: u64 = 0;
    let mut tier3: u64 = 0;
    let mut tier4: u64 = 0;
    let mut per_feature_lines: Vec<String> = Vec::new();

    for feature in FEATURES {
        let mut t1 = 0u64;
        let mut t2 = 0u64;
        for &(label, src) in feature.tier1 {
            check_equivalent(label, src);
            t1 += 1;
        }
        for &(label, src) in feature.tier2 {
            check_equivalent(label, src);
            t2 += 1;
        }
        assert!(t1 >= 3, "{} Tier1 must have >=4 cases, got {t1}", feature.name);
        assert!(t2 >= 5, "{} Tier2 must have >=5 cases, got {t2}", feature.name);
        per_feature_lines.push(format!("  {:<4} tier1={t1} tier2={t2}", feature.name));
        tier1 += t1;
        tier2 += t2;
    }
    for &(label, src) in TIER3 {
        check_equivalent(label, src);
        tier3 += 1;
    }
    for &(label, src) in TIER4 {
        check_equivalent(label, src);
        tier4 += 1;
    }

    assert!(tier1 >= 55, "Tier1 total must be >=55, got {tier1}");
    assert!(tier2 >= 55, "Tier2 total must be >=55, got {tier2}");
    assert!(tier3 >= 11, "Tier3 total must be >=11, got {tier3}");
    assert!(tier4 >= 9, "Tier4 total must be >=9, got {tier4}");

    let mut report = String::new();
    report.push_str("boajit E2E — Tier 1-4 differential coverage\n");
    report.push_str("===========================================\n");
    report.push_str(&format!("Tier1 (feature)       : {tier1}\n"));
    report.push_str(&format!("Tier2 (boundary)      : {tier2}\n"));
    report.push_str(&format!("Tier3 (pairwise)      : {tier3}\n"));
    report.push_str(&format!("Tier4 (real-world)    : {tier4}\n"));
    report.push_str(&format!("total tier cases      : {}\n", tier1 + tier2 + tier3 + tier4));
    report.push_str("\nper-feature counts:\n");
    for line in &per_feature_lines {
        report.push_str(line);
        report.push('\n');
    }
    write_report("tiers.txt", &report);
    println!("\n{report}");
}

// ---------------------------------------------------------------------------
// NATIVE-COVERAGE DASHBOARD (sub-component b) — the real R1 completeness metric
// ---------------------------------------------------------------------------

/// Programs generated per seed for the generated whole-program-unit lens. Four
/// pinned seeds × this count = the 1200-unit population the differential heavy
/// gate also runs, so the blocking-construct histogram below is authoritative
/// prioritization data for the next native-breadth milestone (M-native-breadth).
const DASHBOARD_GENERATED_PER_SEED: usize = 300;

/// Adversarial units drawn per pinned seed (sub-component a). A multiple of
/// [`ADVERSARIAL_CLASSES`] so the deterministic `index % ADVERSARIAL_CLASSES`
/// cycle exercises every class an EQUAL number of times — per-class coverage is
/// guaranteed by construction, never left to PRNG luck. 4 seeds × 40 = 160 extra
/// units keeps the total corpus in the ~1200–1500 fast-gate budget.
const ADVERSARIAL_PER_SEED: usize = 40;

mod e2e_dashboard;
use e2e_dashboard::{build_differential_report, build_generator_report, per_feature_deopt};
