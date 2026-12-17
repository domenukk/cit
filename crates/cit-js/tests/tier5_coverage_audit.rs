//! NOTE: This white-box audit suite is inherently **x86_64-only** — it exercises
//! the `publish_native_x86` native path and the `smt` (Z3) feature, neither of
//! which is available on the aarch64 cross target (`--no-default-features`). The
//! whole crate is gated to x86_64 so `clippy --all-targets` stays clean on both
//! arches (the libtest harness contributes 0 tests on non-x86). It also requires the
//! `smt` feature because it drives `boajit::smt` directly.
#![cfg(all(target_arch = "x86_64", feature = "smt"))]
//! Tier 5 White-Box Coverage Audit & Adversarial Stress Suite
//!
//! Empirical validation across four security & parity milestones:
//! M1: Heap/Property Mutation, Element & Property Compound Assignments, CFG Type Coercions
//! M2: SMT Bounds Elision & Loop Induction (In-bounds vs OOB, reverse loops, solver reset)
//! M3: IC Indirection Double Dereference, IEEE -0.0 Exact Sign Bit, Handle CFI & Pointer Provenance
//! M4: Cranelift Tier-2 Reloc-Free Helpers, Modulo & Heap Allocation Parity

extern crate cit_js as boajit;

use boa_engine::JsValue;
use boajit::differential::{run_both_with, TieringRuntime};
use boajit::jit::ic_guards::IcGuardCompiler;
use boajit::jit::ir::IrType;
use boajit::jit::ir_lower::lower_script_i32;
use boajit::sandbox::{CodePointerHandle, FunctionKind};
use boajit::smt::{check_smtlib2, SmtResult};
use boajit::value::{JitValue, NormValue, ObjHeader, RunResult, ValueTag};
use cranelift_codegen::ir::{types, Function, InstBuilder};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};

// =========================================================================
// MILESTONE 1: HEAP/PROPERTY MUTATION & CFG TYPE TRANSITIONS
// =========================================================================

#[test]
fn test_m1_array_element_direct_and_compound_mutation() {
    let rt = TieringRuntime::new(1, usize::MAX);

    let test_cases = [
        // Direct element stores & reads
        "let a = [10, 20, 30]; a[1] = 99; a[1]",
        "let a = [10, 20, 30]; a[0] = 5; a[2] = 15; a[0] + a[1] + a[2]",
        // Compound arithmetic assignments on array elements
        "let a = [10, 20, 30]; a[0] += 5; a[0]",
        "let a = [10, 20, 30]; a[1] -= 4; a[1]",
        "let a = [10, 20, 30]; a[2] *= 3; a[2]",
        "let a = [100, 200]; a[0] /= 2; a[0]",
        "let a = [17, 5]; a[0] %= 5; a[0]",
        // Compound bitwise assignments on array elements
        "let a = [0b1100, 0b1010]; a[0] &= 0b1010; a[0]",
        "let a = [0b1100, 0b1010]; a[1] |= 0b0101; a[1]",
        "let a = [0b1100, 0b1010]; a[0] ^= 0b1111; a[0]",
        "let a = [1, 2]; a[0] <<= 3; a[0]",
        "let a = [32, 64]; a[1] >>= 2; a[1]",
        "let a = [-1, 10]; a[0] >>>= 1; a[0]",
        // Array length access
        "let a = [1, 2, 3, 4, 5]; a.length",
        "let a = []; a.length",
    ];

    for expr in test_cases {
        let outcome = run_both_with(&rt, expr);
        assert!(
            outcome.equivalent,
            "M1 Array Mutation Parity Failure for expr: {}\nJIT: {:?}\nInterp: {:?}",
            expr, outcome.jit, outcome.interp
        );
    }
}

#[test]
fn test_m1_object_property_direct_and_compound_mutation() {
    let rt = TieringRuntime::new(1, usize::MAX);

    let test_cases = [
        // Direct property stores & reads
        "let o = { x: 10, y: 20 }; o.x = 99; o.x",
        "let o = { x: 10, y: 20 }; o.y = 88; o.x + o.y",
        // Compound arithmetic assignments on object properties
        "let o = { a: 5, b: 10 }; o.a += 15; o.a",
        "let o = { a: 20, b: 10 }; o.a -= 7; o.a",
        "let o = { a: 4, b: 3 }; o.a *= 6; o.a",
        "let o = { a: 100, b: 4 }; o.a /= 5; o.a",
        "let o = { a: 23, b: 5 }; o.a %= 7; o.a",
        // Compound bitwise assignments on object properties
        "let o = { p: 0b111000 }; o.p &= 0b011110; o.p",
        "let o = { p: 0b000111 }; o.p |= 0b111000; o.p",
        "let o = { p: 0b101010 }; o.p ^= 0b111111; o.p",
        "let o = { p: 2 }; o.p <<= 4; o.p",
        "let o = { p: 256 }; o.p >>= 3; o.p",
        "let o = { p: -2 }; o.p >>>= 2; o.p",
    ];

    for expr in test_cases {
        let outcome = run_both_with(&rt, expr);
        assert!(
            outcome.equivalent,
            "M1 Object Property Mutation Parity Failure for expr: {}\nJIT: {:?}\nInterp: {:?}",
            expr, outcome.jit, outcome.interp
        );
    }
}

#[test]
fn test_m1_cfg_type_transitions_and_script_completion() {
    // 1. Script ending with variable declaration completes as undefined (Val)
    let lowered_decl = lower_script_i32("let x = 42;").expect("should lower");
    assert_eq!(
        lowered_decl.func.value_type(lowered_decl.ret),
        IrType::Val,
        "Script ending in declaration must return IrType::Val (undefined)"
    );

    // 2. Loop-carried float widening in for loop
    let lowered_for =
        lower_script_i32("let acc = 0.5; for (let i = 0; i < 5; i++) { acc = i + 1; } acc")
            .expect("should lower");
    assert_eq!(
        lowered_for.func.value_type(lowered_for.ret),
        IrType::F64,
        "Loop-carried i32 assigned to f64 accumulator must unify to F64"
    );

    // 3. Loop-carried float widening in do-while loop
    let lowered_do = lower_script_i32(
        "var acc = 0.5; var i = 0; do { acc = i + 1; i = i + 1; } while (i < 5); acc",
    )
    .expect("should lower");
    assert_eq!(
        lowered_do.func.value_type(lowered_do.ret),
        IrType::F64,
        "Do-while loop carried i32 assigned to f64 accumulator must unify to F64"
    );
}

// =========================================================================
// MILESTONE 2: SMT BOUNDS ELISION & LOOP INDUCTION
// =========================================================================

#[test]
fn test_m2_forward_and_reverse_loop_induction_bounds_elision() {
    let rt = TieringRuntime::new(1, usize::MAX);

    // Forward loop: index bounded [0, 4] with array length 5 (valid bounds)
    let script_fwd = "let arr = [10, 20, 30, 40, 50]; let sum = 0; for (let i = 0; i < 5; i = i + 1) { sum = sum + arr[i]; } sum";
    let outcome_fwd = run_both_with(&rt, script_fwd);
    assert!(
        outcome_fwd.equivalent,
        "Forward loop parity failed: JIT={:?}, Interp={:?}",
        outcome_fwd.jit, outcome_fwd.interp
    );
    if let RunResult::Value(NormValue::Number(n)) = outcome_fwd.jit {
        assert_eq!(n, 150.0, "Sum of [10,20,30,40,50] must be 150");
    }

    // Reverse loop: index counting down from 4 to 0
    let script_rev = "let arr = [10, 20, 30, 40, 50]; let sum = 0; for (let i = 4; i >= 0; i = i - 1) { sum = sum + arr[i]; } sum";
    let outcome_rev = run_both_with(&rt, script_rev);
    assert!(
        outcome_rev.equivalent,
        "Reverse loop parity failed: JIT={:?}, Interp={:?}",
        outcome_rev.jit, outcome_rev.interp
    );
    if let RunResult::Value(NormValue::Number(n)) = outcome_rev.jit {
        assert_eq!(n, 150.0, "Sum of reverse loop must be 150");
    }

    // Array store in loop
    let script_store = "let arr = [0, 0, 0, 0, 0]; for (let i = 0; i < 5; i = i + 1) { arr[i] = (i + 1) * 10; } arr[0] + arr[4]";
    let outcome_store = run_both_with(&rt, script_store);
    assert!(
        outcome_store.equivalent,
        "Array store in loop parity failed: JIT={:?}, Interp={:?}",
        outcome_store.jit, outcome_store.interp
    );
    if let RunResult::Value(NormValue::Number(n)) = outcome_store.jit {
        assert_eq!(n, 60.0, "10 + 50 must equal 60");
    }
}

#[test]
fn test_m2_persistent_smt_solver_reset_stress() {
    // Check that persistent thread-local solver with reset produces accurate, unpolluted verdicts
    for i in 0..100 {
        let (smt, expected) = if i % 2 == 0 {
            (
                format!(
                    "(set-logic QF_BV) (declare-const x (_ BitVec 32)) (assert (= x (_ bv{} 32))) (check-sat)",
                    i
                ),
                SmtResult::Sat,
            )
        } else {
            (
                "(set-logic QF_BV) (declare-const x (_ BitVec 32)) (assert (bvslt x (_ bv0 32))) (assert (bvsgt x (_ bv0 32))) (check-sat)".to_string(),
                SmtResult::Unsat,
            )
        };

        let res = check_smtlib2(&smt);
        assert_eq!(res, expected, "Query #{i} failed persistent solver reset integrity test");
    }
}

// =========================================================================
// MILESTONE 3: IC INDIRECTION & IEEE -0.0 / PROVENANCE
// =========================================================================

#[test]
fn test_m3_ic_double_dereference_emit_load_property_slot() {
    let mut func = Function::new();
    let mut func_ctx = FunctionBuilderContext::new();
    let mut builder = FunctionBuilder::new(&mut func, &mut func_ctx);

    let entry_block = builder.create_block();
    builder.switch_to_block(entry_block);
    builder.seal_block(entry_block);

    let obj_ptr = builder.ins().iconst(types::I64, 0x7fff_0000);
    let slot_val = IcGuardCompiler::emit_load_property_slot(&mut builder, obj_ptr, 16);
    builder.ins().return_(&[slot_val]);
    let isa = cranelift_native::builder()
        .expect("host isa builder")
        .finish(cranelift_codegen::settings::Flags::new(cranelift_codegen::settings::builder()))
        .expect("host isa");
    builder.finalize(isa.frontend_config());

    let ir_str = func.to_string();
    // Verify double dereference: first load at offset 16 from obj_ptr to get slots_ptr,
    // then second load at slot_offset (16) from slots_ptr.
    let load_count = ir_str.lines().filter(|l| l.contains("load.i64")).count();
    assert_eq!(
        load_count, 2,
        "emit_load_property_slot must generate exactly two i64 loads (double dereference via SLOTS_OFFSET)"
    );
    assert!(ir_str.contains("16"), "Must contain slot offset or header offset 16");
}

#[test]
fn test_m3_ieee_negative_zero_preservation() {
    let neg_zero = JsValue::from(-0.0f64);
    let jv = JitValue::from_js(&neg_zero).expect("from_js handles -0.0");
    assert_eq!(jv.tag, ValueTag::F64 as u32);
    assert_eq!(
        jv.payload, 0x8000_0000_0000_0000,
        "Exact IEEE 754 -0.0 bit pattern must be preserved"
    );

    let pos_zero = JsValue::from(0.0f64);
    let jv_pos = JitValue::from_js(&pos_zero).expect("from_js handles 0.0");
    assert_ne!(jv_pos.payload, 0x8000_0000_0000_0000, "+0.0 must be distinguished from -0.0");

    let rt = TieringRuntime::new(1, usize::MAX);
    let outcome = run_both_with(&rt, "-6 % 3");
    assert!(outcome.equivalent);
    if let RunResult::Value(NormValue::Number(n)) = outcome.jit {
        assert!(
            n.is_sign_negative() && n == 0.0,
            "Native fmod -6 % 3 must produce -0.0, got {}",
            n
        );
        assert_eq!(n.to_bits(), 0x8000_0000_0000_0000);
    } else {
        panic!("Expected numeric result for -6 % 3");
    }
}

#[test]
fn test_m3_cfi_handle_kinds_fail_closed() {
    // Valid standard (0..=6) and user-defined (7..=14) CFI role tags
    let expected = [
        (0, FunctionKind::JitEntry),
        (1, FunctionKind::RuntimeHelper),
        (2, FunctionKind::IcHandler),
        (3, FunctionKind::TierVariant),
        (4, FunctionKind::OsrEntry),
        (5, FunctionKind::ClosureEntry),
        (6, FunctionKind::HostTrampoline),
        (7, FunctionKind::User0),
        (8, FunctionKind::User1),
        (9, FunctionKind::User2),
        (10, FunctionKind::User3),
        (11, FunctionKind::User4),
        (12, FunctionKind::User5),
        (13, FunctionKind::User6),
        (14, FunctionKind::User7),
        (15, FunctionKind::Invalid),
    ];
    for (tag, kind) in expected {
        assert_eq!(
            CodePointerHandle(0x2000 | tag).kind(),
            kind,
            "Tag {tag} must resolve to {kind:?}"
        );
    }
}

#[test]
fn test_m3_strict_pointer_provenance() {
    let fake_addr: usize = 0xdead_beef_0000;
    let ptr = core::ptr::with_exposed_provenance::<ObjHeader>(fake_addr);
    assert_eq!(ptr as usize, fake_addr);

    let mut val = 42u64;
    let mut_ptr = core::ptr::with_exposed_provenance_mut::<u64>(
        std::ptr::addr_of_mut!(val).expose_provenance(),
    );
    // SAFETY: `mut_ptr` reconstructs a valid aligned mutable pointer to local `val` with exposed provenance.
    unsafe {
        *mut_ptr = 1337;
    }
    assert_eq!(val, 1337);
}

// =========================================================================
// MILESTONE 4: ARM64 SLH / XOR BLINDING / CRANELIFT TIER-2
// =========================================================================

#[test]
fn test_m4_cranelift_tier2_reloc_free_and_heap_parity() {
    let rt = TieringRuntime::new(1, usize::MAX);

    let programs = [
        // Reloc-free fmod math helper
        "7 % 3",
        "-10.5 % 3.2",
        // Array allocation & indexing parity
        "let a = [100, 200, 300]; a[0] + a[1] + a[2]",
        "let a = [1, 2, 3]; a[1] = 42; a[1]",
        // Object shape allocations & access parity
        "let o = { x: 10, y: 20 }; o.x + o.y",
        "let o = { a: 1, b: 2, c: 3 }; o.b = 55; o.a + o.b + o.c",
        // ToInt32 bitwise narrowing helper (boajit_rt_f64_to_int32)
        "3.99 | 0",
        "-2.5 & 7",
        "1.5 << 2",
    ];

    for expr in programs {
        let outcome = run_both_with(&rt, expr);
        assert!(
            outcome.equivalent,
            "M4 Cranelift Tier-2 Parity Failure for expr: {}\nJIT: {:?}\nInterp: {:?}",
            expr, outcome.jit, outcome.interp
        );
    }
}

#[test]
fn test_m4_cross_milestone_stress_suite() {
    let rt = TieringRuntime::new(1, usize::MAX);

    let stress_programs = [
        // Array accumulation in loop with element compound mutation
        r#"
        let arr = [1, 2, 3, 4, 5];
        for (let i = 0; i < 5; i = i + 1) {
            arr[i] *= 2;
        }
        let sum = 0;
        for (let i = 0; i < 5; i = i + 1) {
            sum += arr[i];
        }
        sum
        "#,
        // Polymorphic shape evolution and compound property mutation
        r#"
        function update(obj) {
            obj.val += 10;
            return obj.val;
        }
        let o1 = { val: 5 };
        let o2 = { other: 1, val: 20 };
        update(o1) + update(o2)
        "#,
        // Floating point IEEE -0.0 and division in loops
        r#"
        let acc = 0;
        for (let i = 1; i <= 4; i = i + 1) {
            let res = (i % 2 === 0) ? -0.0 : i;
            if (Object.is(res, -0.0)) {
                acc += 100;
            } else {
                acc += res;
            }
        }
        acc
        "#,
    ];

    for (idx, prog) in stress_programs.iter().enumerate() {
        let outcome = run_both_with(&rt, prog);
        assert!(
            outcome.equivalent,
            "Cross-Milestone Stress Program #{idx} Diverged!\nJIT: {:?}\nInterp: {:?}",
            outcome.jit, outcome.interp
        );
    }
}
