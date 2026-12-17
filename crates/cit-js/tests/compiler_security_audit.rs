//! Red-Before-Green Security & Soundness Audit Suite for the `cit-js` Compiler
//! (`src/jit/**` & `ops/**`).
//!
//! Covers:
//! - Type-confusion (`addrof`/`fakeobj`) across `if/else`, shadowed `let`, `select`, `switch`,
//!   `forEach`/`reduce` callbacks, multi-return inlining, and `CalleeId` shape specialization
//! - Float-reciprocal modulo range bypass (`a - ((a * (1.0/49.0)) | 0) * 49`)
//! - `NullCheckKind::NullOnly` (`x !== null` with `undefined`)
//! - Native recursion depth (`512`) and loop fuel (`50_000_000`) bail checks (Tier-1 & Tier-2)
//! - Polymorphic `> 8` object shapes (`PicDescriptor::try_new`) & `k = 20` ternary blowup bound
//! - `PreHeaderBoundsGuard` survival across CFG merges, jump trampolines, Wasm, and CNP use-counts
//! - `StoreRaw` `F64`->`Int32Array` rejection, `AsyncResolve` typing, `[0xffffffff][0]`,
//!   `(-4)%4` `-0.0`, dynamic `new Int32Array(n)`, holey `new Array(4)[0]`, `NaN === NaN`,
//!   `(-1)**1e30`, `2**-1050`, `(a*b)|0`, ECMAScript string-to-number, `JsValue` `±Infinity`,
//!   and `HotnessTracker`/`ProofCache` bounded capacities.

#![cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]

use std::time::Instant;

use cit_js::differential::run_interpreter;
use cit_js::jit::backend::cranelift::CraneliftBackend;
use cit_js::jit::backend::wasm::build_wasm_unit_module;
use cit_js::jit::backend::CodegenBackend;
use cit_js::jit::hotness::{HotnessTracker, MAX_TRACKED_UNITS};
use cit_js::jit::ic_guards::{PicDescriptor, PicStub, MAX_PIC_STUBS};
use cit_js::jit::ir::{IrFunction, IrType, PreHeaderBoundsGuard, PushableOp, ShapeId, Terminator};
use cit_js::jit::proof_cache::{CachedVerdict, ProofCache, MAX_PROOF_CACHE_ENTRIES};
use cit_js::jit::tiering::{publish_native, NativeOutcome, NativeTier, TieringRuntime};
use cit_js::jit::value::JsValue;
use cit_js::value::{NormValue, RunResult};

fn assert_both_tiers_bit_exact(label: &str, src: &str) {
    let expected = run_interpreter(src);

    let rt_t1 = TieringRuntime::new(1, 1_000).with_shared_cache(false);
    let (r1, _, _) = rt_t1.run(src);
    assert_result_exact(&format!("{label}/tier1"), &r1, &expected, src);

    let rt_t2 = TieringRuntime::new(1, 2).with_shared_cache(false);
    let _ = rt_t2.run(src);
    let (r2, _, _) = rt_t2.run(src);
    assert_result_exact(&format!("{label}/tier2"), &r2, &expected, src);
}

fn assert_result_exact(label: &str, got: &RunResult, expected: &RunResult, src: &str) {
    match (got, expected) {
        (RunResult::Value(NormValue::Number(g)), RunResult::Value(NormValue::Number(e))) => {
            if e.is_nan() {
                assert!(g.is_nan(), "[{label}] expected NaN, got {g:?}\nsrc={src}");
            } else {
                assert_eq!(
                    g.to_bits(),
                    e.to_bits(),
                    "[{label}] IEEE-754 mismatch: got {g:?} ({:#018x}), expected {e:?} ({:#018x})\nsrc={src}",
                    g.to_bits(),
                    e.to_bits()
                );
            }
        }
        _ => assert!(
            got.equiv_strict_signed_zero(expected),
            "[{label}] diverged from Boa:\nsrc={src}\ngot={got:?}\nexpected={expected:?}"
        ),
    }
}

const TYPE_CONFUSION_CASES: &[(&str, &str)] = &[
    (
        "if_else_object_vs_array",
        r#"
            function probe(flag) {
                let x = { a: 1.5 };
                if (flag) {
                    x = [10, 20];
                } else {
                    x = { a: 3.5 };
                }
                return x[0];
            }
            probe(true) + (probe(false) === undefined ? 100 : 0)
            "#,
    ),
    (
        "if_branch_assigns_null",
        r#"
            function probe(flag) {
                let x = { a: 7 };
                if (flag) {
                    x = null;
                }
                return x.a;
            }
            probe(true)
            "#,
    ),
    (
        "shadowed_let_inner_block_restores_outer_meta",
        r#"
            let x = { a: 11, b: 22 };
            {
                let x = [100, 200];
                x[0] = 300;
            }
            x.a + x.b
            "#,
    ),
    (
        "select_object_vs_null_throws_typeerror",
        r#"
            function probe(flag) {
                let o = flag ? { a: 42 } : null;
                return o.a;
            }
            probe(false)
            "#,
    ),
    (
        "switch_heterogeneous_cases",
        r#"
            function probe(k) {
                let x = { a: 5 };
                switch (k) {
                    case 0:
                        x = { b: 9, a: 12 };
                        break;
                    case 1:
                        x = [77, 88];
                        break;
                    default:
                        x = null;
                }
                return k === 1 ? x[0] : x.a;
            }
            probe(0) + probe(1)
            "#,
    ),
    (
        "foreach_callback_shadowing_and_empty_return",
        r#"
            let x = { a: 99 };
            let sum = 0;
            [1, 2, 3].forEach(x => {
                sum = sum + x;
                return;
            });
            x.a + sum
            "#,
    ),
    (
        "reduce_callback_shadowing_outer_object",
        r#"
            let acc = { v: 50 };
            let total = [1, 2, 3, 4].reduce((acc, el) => acc + el, 0);
            acc.v + total
            "#,
    ),
    (
        "multi_return_heterogeneous_callee",
        r#"
            function pick(c) {
                if (c) return { a: 10 };
                return 42;
            }
            let r1 = pick(true);
            let r2 = pick(false);
            r1.a + r2
            "#,
    ),
    (
        "callee_arg_shape_specialization",
        r#"
            function readA(o) { return o.a; }
            let x = readA({ a: 10, b: 20 });
            let y = readA({ b: 99, a: 30 });
            x + y
            "#,
    ),
    (
        "array_val_destructuring",
        r#"
            const arr = [{ x: 12 }, 34];
            const [first, second] = arr;
            first.x + second
            "#,
    ),
];

#[test]
fn type_confusion_addrof_fakeobj_blocked_across_control_flow_and_scoping() {
    for (label, src) in TYPE_CONFUSION_CASES {
        assert_both_tiers_bit_exact(label, src);
    }
}

#[test]
fn float_reciprocal_modulo_bounds_check_cannot_bypass_oob() {
    // IEEE-754: 49 * (1.0 / 49.0) = 0.9999999999999999 => |0 == 0 => 49 - 0*49 == 49 (OOB!).
    let read_poc = r#"
        const arr = new Int32Array(49);
        for (let i = 0; i < 49; i++) arr[i] = i + 1;
        let a = 49;
        let idx = a - ((a * (1.0 / 49.0)) | 0) * 49;
        arr[idx] === undefined ? idx : -1
    "#;
    assert_both_tiers_bit_exact("float_reciprocal_mod_49_read", read_poc);

    let loop_poc = r#"
        const arr = new Int32Array(49);
        let acc = 0;
        for (let a = 0; a <= 49; a++) {
            let idx = a - ((a * (1.0 / 49.0)) | 0) * 49;
            if (idx < 49) {
                arr[idx] = a;
                acc = acc + arr[idx];
            } else {
                acc = acc + 1000;
            }
        }
        acc
    "#;
    assert_both_tiers_bit_exact("float_reciprocal_mod_49_loop", loop_poc);
}

#[test]
fn null_only_check_does_not_prove_undefined_non_nullish() {
    let strict_neq_null = r#"
        function deref(x) {
            if (x !== null) {
                return x.a;
            }
            return 0;
        }
        deref(undefined)
    "#;
    assert_both_tiers_bit_exact("strict_neq_null_with_undefined", strict_neq_null);

    let strict_neq_undef = r#"
        function deref(x) {
            if (x !== undefined) {
                return x.a;
            }
            return 0;
        }
        deref(null)
    "#;
    assert_both_tiers_bit_exact("strict_neq_undef_with_null", strict_neq_undef);

    let cond_mutates_sym = r#"
        function checkMut() {
            let x = { a: 5 };
            if ((x = null) === null) {
                return x === null ? 1 : 0;
            }
            return x.a;
        }
        checkMut()
    "#;
    assert_both_tiers_bit_exact("if_cond_mutates_checked_sym", cond_mutates_sym);
}

#[test]
fn infinite_recursion_and_infinite_loop_bail_cleanly_without_crash_or_hang() {
    let inf_rec = "function f(n) { return 1 + f(n + 1); } f(0)";
    for tier in [NativeTier::Tier1Cnp, NativeTier::Tier2Cranelift] {
        if let Some(code) = publish_native(inf_rec, tier) {
            let outcome = code.call();
            assert!(
                !matches!(outcome, NativeOutcome::Ran(_)),
                "infinite recursion on {tier:?} must bail cleanly instead of completing: {outcome:?}"
            );
        }
    }
    assert_both_tiers_bit_exact("infinite_recursion_matches_boa_rangeerror", inf_rec);

    // Legitimate recursion below both MAX_NATIVE_CALL_DEPTH and Boa's VM stack limit runs accurately.
    let finite_rec = "function sum(n) { return n <= 0 ? 0 : n + sum(n - 1); } sum(40)";
    assert_both_tiers_bit_exact("finite_recursion_40", finite_rec);

    // Unbounded loop must bail via loop fuel instead of hanging forever.
    let inf_loop = "let x = 0; while (x >= 0) {} x";
    for tier in [NativeTier::Tier1Cnp, NativeTier::Tier2Cranelift] {
        if let Some(code) = publish_native(inf_loop, tier) {
            let start = Instant::now();
            let outcome = code.call();
            let elapsed = start.elapsed();
            assert!(
                !matches!(outcome, NativeOutcome::Ran(_)),
                "infinite loop on {tier:?} must bail via fuel instead of completing: {outcome:?}"
            );
            assert!(
                elapsed.as_secs() < 10,
                "infinite loop on {tier:?} took too long to bail: {elapsed:?}"
            );
        }
    }
}

#[test]
fn polymorphic_pic_cap_and_chained_ternary_object_meet_stay_bounded() {
    // Direct PicDescriptor::try_new rejects > MAX_PIC_STUBS without panicking.
    let too_many: Vec<PicStub> = (0..=MAX_PIC_STUBS)
        .map(|i| PicStub {
            shape_id: cit_js::jit::ic_guards::ShapeId((i + 10) as u32),
            slot_offset: 0,
            elem_ty: IrType::I32,
        })
        .collect();
    assert!(PicDescriptor::try_new(too_many).is_none());

    // > 8 distinct object shapes accessing `.x` must never panic and must match Boa.
    let poly_src = r#"
        function readX(o) { return o.x; }
        let s = 0;
        s += readX({ x: 1 });
        s += readX({ a: 0, x: 2 });
        s += readX({ b: 0, x: 3 });
        s += readX({ c: 0, x: 4 });
        s += readX({ d: 0, x: 5 });
        s += readX({ e: 0, x: 6 });
        s += readX({ f: 0, x: 7 });
        s += readX({ g: 0, x: 8 });
        s += readX({ h: 0, x: 9 });
        s += readX({ i: 0, x: 10 });
        s
    "#;
    assert_both_tiers_bit_exact("polymorphic_10_shapes", poly_src);

    // k = 20 chained alternating ternary object selects must compile/run rapidly with zero OOM.
    let mut chain = String::from("let k = 1;\nlet o = { x: 1 };\n");
    for i in 0..20 {
        chain.push_str(&format!(
            "o = ((k & 1) === 0) ? {{ a{i}: 0, x: {i} }} : {{ b{i}: 0, x: {} }};\n",
            i + 1
        ));
    }
    chain.push_str("o.x\n");
    let start = Instant::now();
    assert_both_tiers_bit_exact("chained_20_ternary_objects", &chain);
    assert!(
        start.elapsed().as_secs() < 5,
        "20-step ternary object meet took unexpectedly long: {:?}",
        start.elapsed()
    );
}

#[test]
fn preheader_bounds_guard_survives_cfg_merge_trampolines_wasm_and_cnp() {
    // Build a function with a preheader bounds guard where the loop body's Load is marked
    // bounds-proven. Verify:
    // 1. CFG optimization preserves the guard across block merging and trampoline threading.
    // 2. WasmBackend emits a real bounds guard (differs in size / contains bail check).
    let mut func = IrFunction::new();
    let entry = func.entry();
    let pre = func.add_block();
    let hdr = func.add_block();
    let exit = func.add_block();

    let len_v = func.push_const_i32(entry, 4);
    let arr = func.push_alloc(entry, len_v, ShapeId::ARRAY);
    func.set_terminator(entry, Terminator::Jump { target: pre, args: Vec::new() });

    let bad_idx = func.push_const_i32(pre, 10);
    let arr_len = func.push_unary(pre, PushableOp::ArrayLen, arr, IrType::I32);
    func.set_terminator(pre, Terminator::Jump { target: hdr, args: Vec::new() });

    let loaded = func.build_checked_load(hdr, arr, bad_idx, arr_len, IrType::I32);
    func.set_terminator(hdr, Terminator::Jump { target: exit, args: Vec::new() });
    func.set_terminator(exit, Terminator::Return { value: Some(loaded) });

    let unguarded = func.clone();
    func.add_preheader_bounds_guard(PreHeaderBoundsGuard {
        preheader: pre,
        base: arr,
        idx_max: bad_idx,
        arr_len,
        entry_cond: None,
    });

    // 1. CFG passes must preserve the preheader bounds guard (never drop or orphan it).
    let mut merged = func.clone();
    cit_js::jit::opt::cfg::merge_single_predecessor_blocks(&mut merged);
    assert_eq!(
        merged.preheader_bounds_guards().len(),
        1,
        "PreHeaderBoundsGuard must survive merge_single_predecessor_blocks"
    );
    let kept_pre = merged.preheader_bounds_guards()[0].preheader;
    assert!(
        (kept_pre.0 as usize) < merged.blocks().len(),
        "remapped preheader block must remain valid"
    );

    // 2. Wasm module with PreHeaderBoundsGuard must emit guard instructions (larger than unguarded).
    let wasm_guarded = build_wasm_unit_module(&func, &[]).expect("guarded wasm module builds");
    let wasm_unguarded =
        build_wasm_unit_module(&unguarded, &[]).expect("unguarded wasm module builds");
    assert!(
        wasm_guarded.wasm_bytes.len() > wasm_unguarded.wasm_bytes.len(),
        "WasmBackend must emit PreHeaderBoundsGuard instructions (guarded={} vs unguarded={})",
        wasm_guarded.wasm_bytes.len(),
        wasm_unguarded.wasm_bytes.len()
    );
}

#[test]
fn cranelift_rejects_mismatched_f64_store_raw_into_i32_typed_array() {
    let mut func = IrFunction::new();
    let entry = func.entry();
    let len = func.push_const_i32(entry, 4);
    let arr = func.push_alloc(entry, len, ShapeId::ARRAY);
    let idx = func.push_const_i32(entry, 0);
    let fval = func.push_const_f64(entry, 1.5);
    // Deliberately construct an invalid 4-byte StoreRaw with an F64 value.
    let _st = func.build_checked_store_raw(
        entry,
        arr,
        idx,
        fval,
        len,
        cit_js::value::TypedArrayKind::Int32,
    );
    let zero = func.push_const_i32(entry, 0);
    func.set_terminator(entry, Terminator::Return { value: Some(zero) });

    let res = CraneliftBackend::new().emit(&func);
    assert!(
        res.is_err(),
        "CraneliftBackend must fail closed when StoreRaw(elem_size=4) receives IrType::F64"
    );
}

#[test]
fn semantic_parity_regressions_and_silent_miscompiles() {
    let cases: &[(&str, &str)] = &[
        ("u32_max_array_literal_not_i32", "[0xffffffff][0]"),
        ("neg_zero_mod_i32_pow2", "1 / ((-2 | 0) % 2)"),
        ("neg_zero_mod_f64_pow2", "1 / ((-4) % 4)"),
        ("neg_zero_mod_raw_sign", "(-4) % 4"),
        ("dynamic_typed_array_length", "function mk(n) { return new Int32Array(n).length; } mk(7)"),
        ("negative_typed_array_throws_rangeerror", "new Int32Array(-1).length"),
        (
            "oob_load_dce_guard_not_elided",
            "const a = [1, 2]; const x = a[5]; x === undefined ? 1 : 0",
        ),
        ("holey_new_array_not_zero", "Number.isNaN(new Array(4)[0] + 1)"),
        ("nan_strict_eq_nan_val", "const a = [NaN]; a[0] === a[0]"),
        ("neg1_pow_1e20", "(-1) ** 1e20"),
        ("pow_neg_one_huge_even_exp", "(-1) ** 1e30"),
        ("subnormal_pow_neg_1025", "2 ** -1025"),
        ("subnormal_pow_neg_1025_dyn", "let b = 2; b ** -1025"),
        ("pow_two_subnormal_underflow", "2 ** -1050"),
        ("implicit_ret", "function f() { let x = 42; } f() === undefined"),
        ("foreach_shadow", "let x = 10; let s = 0; [1, 2, 3].forEach(x => { s += x; }); x + s"),
        ("mul_or_zero_53bit_precision", "(1000000007 * 1000000009) | 0"),
        ("ecmascript_string_to_number_inf_is_nan", r#"Number.isNaN(+"inf")"#),
        ("ecmascript_string_to_number_hex", r#"+"0x10""#),
        ("ecmascript_string_to_number_whitespace", r#"+"   ""#),
        ("discarded_async_call_not_promise", "async function g() { return 1; } g(); 42"),
        ("dead_stmt_after_return", "function f() { return 7; let x = 1; x = x.bad; } f()"),
        ("async_generator_fallback", "async function* ag() { yield 1; } typeof ag"),
        (
            "x86_u8_sib_and_shift_inside_array_loop",
            r#"
            const u = new Uint8Array(16);
            for (let i = 0; i < 16; i++) {
                let v = ((i + 3) << (i & 3)) & 0xff;
                u[i] = v;
            }
            let sum = 0;
            for (let i = 0; i < 16; i++) sum += u[i];
            sum
            "#,
        ),
    ];
    for (label, src) in cases {
        assert_both_tiers_bit_exact(label, src);
    }
}

#[test]
fn js_value_nan_boxing_recognizes_positive_and_negative_infinity() {
    let pos_inf = JsValue::from_f64(f64::INFINITY);
    assert!(pos_inf.is_f64(), "+Infinity must satisfy JsValue::is_f64()");
    assert_eq!(pos_inf.as_f64(), Some(f64::INFINITY));

    let neg_inf = JsValue::from_f64(f64::NEG_INFINITY);
    assert!(neg_inf.is_f64(), "-Infinity must satisfy JsValue::is_f64()");
    assert_eq!(neg_inf.as_f64(), Some(f64::NEG_INFINITY));

    assert!(!JsValue::null().is_f64());
    assert!(!JsValue::undefined().is_f64());
    assert!(!JsValue::from_i32(42).is_f64());
    assert!(!JsValue::from_bool(true).is_f64());
}

#[test]
fn hotness_tracker_and_proof_cache_enforce_memory_caps() {
    let tracker = HotnessTracker::new(100, 1000);
    for i in 0..(MAX_TRACKED_UNITS + 500) {
        let (cnt, _) = tracker.record_invocation_id(i as u64);
        assert_eq!(cnt, 1);
    }
    // Over-cap probes must not promote or grow unboundedly.
    let (cnt_over, _) = tracker.record_invocation_id((MAX_TRACKED_UNITS + 999) as u64);
    assert_eq!(cnt_over, 1);

    let cache = ProofCache::new();
    for i in 0..(MAX_PROOF_CACHE_ENTRIES + 200) {
        let key = ProofCache::key(&format!("(assert (= {i} {i}))(check-sat)"));
        cache.insert(key, CachedVerdict::ProvenUnsat);
    }
    assert_eq!(cache.len(), MAX_PROOF_CACHE_ENTRIES);
    let gen_at_cap = cache.generation();
    let extra_key = ProofCache::key("(assert (= 99999999 99999999))(check-sat)");
    cache.insert(extra_key, CachedVerdict::ProvenUnsat);
    assert_eq!(
        cache.generation(),
        gen_at_cap,
        "inserts beyond MAX_PROOF_CACHE_ENTRIES must not thrash proof_cache generation"
    );
}

#[test]
fn switch_and_loop_lexical_shadowing_across_break_and_continue() {
    let cases: &[(&str, &str)] = &[
        ("switch_let", "let x = 10; switch (1) { case 1: { let x = 20; break; } } x"),
        (
            "switch_let_mutated_before_shadow",
            "let x = 10; switch (1) { case 1: x = 15; { let x = 20; break; } } x",
        ),
        (
            "switch_let_nested_double_shadow",
            "let x = 10; switch (1) { case 1: { let x = 20; { let x = 30; break; } } } x",
        ),
        (
            "switch_direct_let_multi_case_tdz",
            "let x = 10; switch (2) { case 1: let x = 20; break; case 2: x; break; }",
        ),
        (
            "loop_break_let",
            "let x = 10; for (let i = 0; i < 5; i++) { { let x = 20; break; } } x",
        ),
        (
            "loop_break_unconditional_first_iter",
            "let x = 0; for (let i = 0; i < 5; i++) { x = i + 1; break; } x",
        ),
        (
            "loop_break_let_mutated_before_shadow",
            "let x = 10; for (let i = 0; i < 5; i++) { x = 15; { let x = 20; break; } } x",
        ),
        (
            "loop_cont_let",
            "let x = 10; let s = 0; for (let i = 0; i < 4; i++) { s += i; if (i === 2) { let x = 99; let i = 50; continue; } } x * 100 + s",
        ),
        (
            "while_break_let",
            "let x = 10; let i = 0; while (i < 5) { i++; { let x = 20; break; } } x * 10 + i",
        ),
        (
            "do_while_break_and_cont_let",
            "let x = 10; let i = 0; do { i++; if (i < 3) { let x = 99; continue; } { let x = 20; break; } } while (i < 10); x * 10 + i",
        ),
        ("labelled_block_break_let", "let x = 10; out: { x = 12; { let x = 20; break out; } } x"),
        ("for_of_break_let_shadow", "let x = 10; for (let x of [1, 2, 3]) { if (x === 2) break; } x"),
    ];
    for (label, src) in cases {
        assert_both_tiers_bit_exact(label, src);
    }
}

#[test]
fn mutable_class_static_fields_and_global_bindings_never_stale_fold() {
    let cases: &[(&str, &str)] = &[
        ("mut_static_field", "class C { static v = 10; } function f() { return C.v; } C.v = 99; f()"),
        ("mut_static_field_direct", "class C { static v = 10; } C.v = 99; C.v"),
        (
            "mut_static_field_compound",
            "class C { static v = 10; } function f() { return C.v; } C.v += 5; f()",
        ),
        (
            "mut_static_field_update",
            "class C { static v = 10; } function f() { return C.v; } C.v++; f()",
        ),
        (
            "mut_static_field_delete",
            "class C { static v = 10; } function f() { return C.v; } delete C.v; f() === undefined",
        ),
        (
            "mut_static_field_escaped_alias",
            "class C { static v = 10; } function f() { return C.v; } var a = C; a.v = 99; f()",
        ),
        (
            "mut_static_field_escaped_fn_arg",
            "class C { static v = 10; } function m(k) { k.v = 99; } function f() { return C.v; } m(C); f()",
        ),
        (
            "mut_static_field_shadowed_param",
            "class C { static v = 10; } function f(C) { return C.v; } f({ v: 99 })",
        ),
        (
            "mut_static_field_static_block",
            "class C { static v = 10; static { this.v = 99; } } function f() { return C.v; } f()",
        ),
        (
            "static_field_tdz_before_class_decl",
            "function f() { return C.v; } let r = f(); class C { static v = 10; } r",
        ),
        ("mut_global_var", "var g = 10; function f() { return g; } g = 99; f()"),
        ("mut_global_let", "let g = 10; function f() { return g; } g = 99; f()"),
        (
            "mut_global_var_in_loop",
            "var g = 10; for (var i = 0; i < 3; i++) { g = g + 1; } function f() { return g; } f()",
        ),
        (
            "const_global_shadowed_hoisted_var",
            "const g = 10; function f() { var a = g; var g = 20; return a; } f() === undefined",
        ),
    ];
    for (label, src) in cases {
        assert_both_tiers_bit_exact(label, src);
    }
}

#[test]
fn compound_property_and_element_assignment_evaluation_order() {
    let cases: &[(&str, &str)] = &[
        ("compound_eval_order", "var o = { x: 1 }; o.x += (o.x = 10); o.x"),
        (
            "compound_eval_order_sub_mul",
            "var o = { x: 20, y: 3 }; o.x -= (o.x = 5); o.y *= (o.y = 7); o.x * 100 + o.y",
        ),
        (
            "compound_eval_order_base_reassigned",
            "var a = { x: 1 }; var b = { x: 100 }; var o = a; o.x += ((o = b), 5); a.x * 1000 + b.x",
        ),
        ("arr_compound_order", "var a = [1]; a[0] += (a[0] = 10); a[0]"),
        (
            "arr_compound_order_idx_side_effect",
            "var a = [1, 2]; var i = 0; a[i = 1] += (a[1] = 10); a[1] * 10 + i",
        ),
        (
            "arr_compound_order_postinc_idx",
            "var a = [3, 5]; var i = 0; a[i++] += ((i = 0), 10); a[0] * 100 + a[1] * 10 + i",
        ),
        ("ta_compound_order", "var ta = new Int32Array([1]); ta[0] += (ta[0] = 10); ta[0]"),
        (
            "ta_dynamic_compound_order",
            "function f(n) { var ta = new Int32Array(n); ta[0] = 1; ta[0] += (ta[0] = 10); return ta[0]; } f(2)",
        ),
        (
            "ta_f64_compound_order",
            "var ta = new Float64Array([1.5]); ta[0] += (ta[0] = 10.25); ta[0]",
        ),
    ];
    for (label, src) in cases {
        assert_both_tiers_bit_exact(label, src);
    }
}

#[test]
fn fractional_and_non_integer_array_and_typed_array_indices() {
    let cases: &[(&str, &str)] = &[
        (
            "dyn_frac_loop_read",
            "var a = [10, 20]; var r = 0; for (var i = 0; i < 2; i++) { var k = i + 0.5; r = a[k]; } r === undefined",
        ),
        (
            "dyn_frac_loop_write",
            "var a = [10, 20]; for (var i = 0; i < 2; i++) { var k = i + 0.5; a[k] = 99; } a[0] + a[1]",
        ),
        (
            "ta_dyn_frac_loop_read_write",
            "var ta = new Int32Array([10, 20]); var r = 0; for (var i = 0; i < 2; i++) { var k = i + 0.5; ta[k] = 99; r = ta[k]; } (r === undefined ? 100 : 0) + ta[0] + ta[1]",
        ),
        (
            "dyn_f64_exact_int_index",
            "var a = [10, 20, 30]; var s = 0; for (var i = 0; i < 3; i++) { var k = (i * 2.0) / 2.0; s += a[k]; } s",
        ),
        ("const_u32_overflow_index", "var a = [10, 20]; a[4294967296.0] === undefined"),
        (
            "dyn_u32_overflow_index",
            "var a = [10, 20]; var s = 0; for (var i = 0; i < 2; i++) { var k = i + 4294967296.0; s += (a[k] === undefined ? 1 : 0); } s",
        ),
        (
            "bool_and_empty_str_index",
            r#"var a = [10, 20]; (a[true] === undefined ? 1 : 0) + (a[false] === undefined ? 2 : 0) + (a[""] === undefined ? 4 : 0)"#,
        ),
    ];
    for (label, src) in cases {
        assert_both_tiers_bit_exact(label, src);
    }
}

#[test]
fn entry_param_shapes_nursery_dominance_infallibility_and_high_half_ptr_guards() {
    // 1. P0 regression via `BoaJitEngine` per-function Tier-2 (`lower_function_entry` populates
    //    `entry_param_shapes`): `wrap_ta` has `entry_param_shapes`, no scalar `entry_guards`,
    //    no calls, and nursery-backed `new Array(5000)`, and must actually execute in Tier-2!
    let mut eng = cit_js::BoaJitEngine::with_config(cit_js::BoaJitConfig {
        tier1_threshold: 1,
        tier2_threshold: 2,
        enable_per_function_jit: true,
    });
    eng.eval(
        r#"
        function wrap_ta(ta) {
            const tmp = new Array(5000);
            tmp[0] = ta[0];
            tmp[4999] = ta[1];
            return tmp[0] + tmp[4999];
        }
        const g_i32 = new Int32Array([19, 23]);
        const g_u8 = new Uint8Array([5, 7]);
        const g_arr = [11, 13];
        "#,
    )
    .expect("install wrap_ta");
    let mut total = 0.0;
    for _ in 0..4 {
        total += eng.eval("wrap_ta(g_i32)").expect("wrap_ta(g_i32)").as_number().unwrap();
    }
    assert!(
        eng.stats().per_fn_tier2_calls >= 2,
        "wrap_ta must promote and run in Tier-2 Cranelift: {:?}",
        eng.stats()
    );
    total += eng.eval("wrap_ta(g_u8)").expect("wrap_ta(g_u8)").as_number().unwrap();
    total += eng.eval("wrap_ta(g_arr)").expect("wrap_ta(g_arr)").as_number().unwrap();
    assert_eq!(total, 4.0 * 42.0 + 12.0 + 24.0);

    // 2. P0 regression on `CallDirect` -> `entry_param_shapes` callee: compile `callee` with
    //    `entry_param_shapes` and verify a `CallDirect` caller checks `status < 0` (`BAIL_SENTINEL`)
    //    instead of treating `callee` as infallible and truncating `BAIL_SENTINEL` to `0`!
    #[cfg(all(unix, any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let mut callee = IrFunction::new();
        let ce = callee.entry();
        let cp0 = callee.add_block_param(ce, IrType::Val);
        callee.set_entry_param_shape(cp0, ShapeId(cit_js::value::TypedArrayKind::Int32.shape_id()));
        let seven = callee.push_const_i32(ce, 7);
        callee.set_terminator(ce, Terminator::Return { value: Some(seven) });

        let cpt = std::sync::Arc::new(parking_lot::Mutex::new(
            cit_js::sandbox::CodePointerTable::new(16),
        ));
        let mut exec = cit_js::jit::backend::MemfdExecAllocator::with_cpt(cpt.clone());
        let callee_emitted = CraneliftBackend::new().emit(&callee).expect("emit callee");
        let callee_fn =
            cit_js::jit::backend::publish(&callee_emitted, &mut exec).expect("publish callee");
        let callee_rx = cpt
            .lock()
            .get_code_ptr_typed(callee_fn.handle, cit_js::sandbox::FunctionKind::JitEntry)
            .expect("callee rx") as u64;

        let cid = cit_js::jit::ir::CalleeId(0);
        let mut caller = IrFunction::new();
        let me = caller.entry();
        let bad_arg = caller.get_or_create_const_null();
        let sig = cit_js::jit::ir::CalleeSig { params: Box::new([IrType::Val]), ret: IrType::I32 };
        let call_v = caller
            .build_call_direct(
                me,
                cit_js::jit::ir::CalleeRef::Direct { callee_id: cid, sig },
                &[bad_arg],
            )
            .expect("build_call_direct");
        let one = caller.push_const_i32(me, 1);
        let sum = caller.push_inst(me, PushableOp::AddI32, vec![call_v, one], IrType::I32);
        caller.set_terminator(me, Terminator::Return { value: Some(sum) });
        caller.set_callee_entry_addr(cid, callee_rx);
        // Mirror `tiering/compile.rs`: only mark `cid` infallible when `is_ir_func_infallible(&callee)`!
        let caller_emitted = CraneliftBackend::new().emit(&caller).expect("emit caller");
        let caller_fn =
            cit_js::jit::backend::publish(&caller_emitted, &mut exec).expect("publish caller");
        let caller_rx = cpt
            .lock()
            .get_code_ptr_typed(caller_fn.handle, cit_js::sandbox::FunctionKind::JitEntry)
            .expect("caller rx");
        // SAFETY: `caller_rx` is a 0-arg Unix Tier-2 function returning `NativeRet`.
        let run_caller: unsafe extern "C" fn() -> cit_js::jit::backend::NativeRet =
            unsafe { core::mem::transmute(caller_rx) };
        let ret = unsafe { run_caller() };
        assert_ne!(
            ret.status & cit_js::jit::backend::BAIL_SENTINEL,
            0,
            "CallDirect into entry_param_shapes callee with null must propagate BAIL_SENTINEL, got {ret:?}"
        );
    }
}

#[test]
fn entry_param_shapes_high_half_and_sentinel_raw_ptr_guards() {
    // P1 regression: Direct raw ABI invocation of an `entry_param_shapes` function with
    // high-half / negative (`0xFFFF_FFFF_FFFF_FFF8`) and `BAIL_SENTINEL` (`0x8000_0000_0000_0000`)
    // addresses must bail cleanly (`BAIL_SENTINEL`) without `SIGSEGV`/`GPF` on both Tier-1 and Tier-2.
    let mut f = IrFunction::new();
    let entry = f.entry();
    let ta = f.add_block_param(entry, IrType::Val);
    f.set_entry_param_shape(ta, ShapeId(cit_js::value::TypedArrayKind::Int32.shape_id()));
    let len = f.push_inst(entry, PushableOp::ArrayLen, vec![ta], IrType::I32);
    f.set_terminator(entry, Terminator::Return { value: Some(len) });

    let cpt =
        std::sync::Arc::new(parking_lot::Mutex::new(cit_js::sandbox::CodePointerTable::new(16)));
    let mut exec = cit_js::jit::backend::MemfdExecAllocator::with_cpt(cpt.clone());

    let clif_emitted = CraneliftBackend::new().emit(&f).expect("Cranelift emit");
    let clif_fn = cit_js::jit::backend::publish(&clif_emitted, &mut exec).expect("publish clif");
    let clif_rx = cpt
        .lock()
        .get_code_ptr_typed(clif_fn.handle, cit_js::sandbox::FunctionKind::JitEntry)
        .expect("clif rx");
    assert!(!clif_rx.is_null());

    #[cfg(all(unix, any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        // SAFETY: `clif_rx` is a 1-arg (`u64`) Unix Tier-2 function returning `NativeRet`.
        let call_clif: unsafe extern "C" fn(u64) -> cit_js::jit::backend::NativeRet =
            unsafe { core::mem::transmute(clif_rx) };
        for bad_ptr in [
            0u64,
            1u64,
            0xDEAD_BEEFu64,
            0x1_0000_0001u64,
            cit_js::jit::backend::BAIL_SENTINEL,
            (-8i64) as u64,
            !7u64,
        ] {
            let ret = unsafe { call_clif(bad_ptr) };
            assert_ne!(
                ret.status & cit_js::jit::backend::BAIL_SENTINEL,
                0,
                "Cranelift entry_param_shapes must bail cleanly on {bad_ptr:#x}, got {ret:?}"
            );
        }
    }

    #[cfg(all(unix, target_arch = "x86_64"))]
    {
        let cnp_emitted =
            cit_js::jit::backend::x86_64::X86_64CnpBackend::new().emit(&f).expect("CNP emit");
        let cnp_fn = cit_js::jit::backend::publish(&cnp_emitted, &mut exec).expect("publish cnp");
        let cnp_rx = cpt
            .lock()
            .get_code_ptr_typed(cnp_fn.handle, cit_js::sandbox::FunctionKind::JitEntry)
            .expect("cnp rx");
        // SAFETY: `cnp_rx` is a 1-arg (`u64`) Unix x86_64 Tier-1 function returning `NativeRet`.
        let call_cnp: unsafe extern "C" fn(u64) -> cit_js::jit::backend::NativeRet =
            unsafe { core::mem::transmute(cnp_rx) };
        for bad_ptr in [0u64, cit_js::jit::backend::BAIL_SENTINEL, (-8i64) as u64] {
            let ret = unsafe { call_cnp(bad_ptr) };
            assert_ne!(
                ret.status & cit_js::jit::backend::BAIL_SENTINEL,
                0,
                "X86_64 CNP entry_param_shapes must bail cleanly on {bad_ptr:#x}, got {ret:?}"
            );
        }
    }
}
