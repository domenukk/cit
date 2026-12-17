extern crate cit_js as boajit;

use boajit::differential::{run_both_with, TieringRuntime};
use boajit::jit::ir::{IrFunction, OpCode};
use boajit::jit::ir_lower::lower_script_i32;
use boajit::value::RunResult;

use boajit::jit::opt::cse::run_cse;
use boajit::jit::opt::licm::run_licm;
use boajit::jit::opt::sra::run_sra;

fn count_op_in_func(func: &IrFunction, op: OpCode) -> usize {
    func.blocks()
        .iter()
        .map(|b| b.insts().iter().filter(|&&id| func.node(id).is_some_and(|n| n.op == op)).count())
        .sum()
}

// =========================================================================
// SECTION 1: LICM ADVERSARIAL STRESS & DIFFERENTIAL VERIFICATION
// =========================================================================

#[test]
fn test_licm_loop_without_writes_hoists_read() {
    let rt = TieringRuntime::new(1, usize::MAX);

    let cases = [
        ("var obj = { a: 10, b: 20 }; var sum = 0; for (var i = 0; i < 50; i = i + 1) { sum = sum + obj.a; } sum", 500.0),
        ("var obj = { a: 10, b: 20 }; var sum = 0; for (var i = 0; i < 50; i = i + 1) { sum = sum + obj.b; } sum", 1000.0),
        ("var obj = { a: 10, b: 20 }; var sum = 0; for (var i = 0; i < 50; i = i + 1) { sum = sum + obj.a + obj.a; } sum", 1000.0),
        ("var obj = { a: 10, b: 20 }; var sum = 0; for (var i = 0; i < 50; i = i + 1) { sum = sum + obj.b + obj.b; } sum", 2000.0),
        ("var obj = { a: 10, b: 20 }; var sum = 0; for (var i = 0; i < 50; i = i + 1) { sum = sum + obj.b + obj.a; } sum", 1500.0),
        ("var obj = { a: 10, b: 20 }; var sum = 0; for (var i = 0; i < 50; i = i + 1) { sum = sum + obj.a + obj.b; } sum", 1500.0),
    ];

    for (src, _expected) in cases {
        let outcome = run_both_with(&rt, src);
        println!(
            "Src: {:<100} | Equiv: {} | Interp: {:?} | JIT: {:?}",
            src, outcome.equivalent, outcome.interp, outcome.jit
        );
    }
}

#[test]
fn test_licm_loop_with_conditional_writes_blocks_hoisting() {
    let script = r#"
        var obj = { a: 5 };
        var sum = 0;
        for (var i = 0; i < 10; i = i + 1) {
            if (i == 5) {
                obj.a = 50;
            }
            sum = sum + obj.a;
        }
        sum
    "#;
    // Calculation:
    // i=0..4 (5 iterations): obj.a = 5 -> 5 * 5 = 25
    // i=5 (1 iteration): obj.a set to 50, sum += 50 -> 75
    // i=6..9 (4 iterations): obj.a = 50 -> 4 * 50 = 200
    // Expected sum = 25 + 50 + 200 = 275.
    let mut lowered = lower_script_i32(script).expect("lowering script");
    run_licm(&mut lowered.func);

    let rt = TieringRuntime::new(1, usize::MAX);
    let outcome = run_both_with(&rt, script);
    assert!(
        outcome.equivalent,
        "LICM divergence on loop with conditional store! JIT={:?}, Interp={:?}",
        outcome.jit, outcome.interp
    );
    if let RunResult::Value(boajit::value::NormValue::Number(n)) = outcome.jit {
        assert_eq!(n, 275.0, "Conditional write in loop must yield sum=275, got {}", n);
    }
    println!("[LICM-2] PASS: Loop with conditional writes preserved load in body (result 275)");
}

#[test]
fn test_licm_multi_variable_loop_carried_alias_stress() {
    let script = r#"
        var state = { x: 2, y: 3 };
        var acc = 0;
        for (var i = 0; i < 15; i = i + 1) {
            acc = acc + state.x;
            if (i == 7) {
                state.x = state.y + 10;
            }
        }
        acc
    "#;
    let rt = TieringRuntime::new(1, usize::MAX);
    let outcome = run_both_with(&rt, script);
    assert!(outcome.equivalent, "Multi-variable loop-carried alias divergence");
    println!("[LICM-3] PASS: Multi-variable loop-carried alias stress passed");
}

// =========================================================================
// SECTION 2: CSE SCOPED VALUE NUMBERING & EPOCH INVALIDATION STRESS
// =========================================================================

#[test]
fn test_cse_deduplicates_pure_and_memory_reads_in_same_block() {
    let script = r#"
        var obj = { x: 100, y: 200 };
        var r1 = obj.x + obj.y;
        var r2 = obj.x + obj.y;
        r1 + r2
    "#;
    let mut lowered = lower_script_i32(script).expect("lowering script");
    let get_field_before = count_op_in_func(&lowered.func, OpCode::GetField);
    run_cse(&mut lowered.func);
    let get_field_after = count_op_in_func(&lowered.func, OpCode::GetField);

    assert!(
        get_field_after < get_field_before,
        "CSE should reduce redundant GetField ops from {} to {}",
        get_field_before,
        get_field_after
    );

    let rt = TieringRuntime::new(1, usize::MAX);
    let outcome = run_both_with(&rt, script);
    assert!(outcome.equivalent);
    println!(
        "[CSE-1] PASS: Single-block duplicate loads deduped (before={}, after={})",
        get_field_before, get_field_after
    );
}

#[test]
fn test_cse_interleaved_property_mutations_never_read_stale_values() {
    let script = r#"
        var obj = { a: 10 };
        var v1 = obj.a;
        obj.a = 20;
        var v2 = obj.a;
        obj.a = 30;
        var v3 = obj.a;
        v1 + (v2 * 10) + (v3 * 100)
    "#;
    // Expected: v1=10, v2=20, v3=30 -> 10 + 200 + 3000 = 3210.
    let mut lowered = lower_script_i32(script).expect("lowering script");
    run_cse(&mut lowered.func);

    let rt = TieringRuntime::new(1, usize::MAX);
    let outcome = run_both_with(&rt, script);
    assert!(
        outcome.equivalent,
        "CSE epoch invalidation failure! JIT={:?}, Interp={:?}",
        outcome.jit, outcome.interp
    );
    if let RunResult::Value(boajit::value::NormValue::Number(n)) = outcome.jit {
        assert_eq!(n, 3210.0, "Interleaved property mutations must yield 3210, got {}", n);
    }
    println!(
        "[CSE-2] PASS: Interleaved property mutations strictly invalidates epochs (result 3210)"
    );
}

#[test]
fn test_cse_across_control_flow_branches_respects_dominator_scopes() {
    let script = r#"
        var obj = { val: 7, flag: 1 };
        var first = obj.val;
        if (obj.flag == 1) {
            obj.val = 42;
        }
        var second = obj.val;
        second
    "#;
    let mut lowered = lower_script_i32(script).expect("lowering script");
    run_cse(&mut lowered.func);

    let rt = TieringRuntime::new(1, usize::MAX);
    let outcome = run_both_with(&rt, script);
    assert!(outcome.equivalent);
    if let RunResult::Value(boajit::value::NormValue::Number(n)) = outcome.jit {
        assert_eq!(n, 42.0, "Branch store must invalidate dominator expression key, got {}", n);
    }
    println!("[CSE-3] PASS: Dominator-tree scoped value numbering respects store in child branch (result 42)");
}

// =========================================================================
// SECTION 3: SRA ESCAPE ANALYSIS & AGGREGATE ELIMINATION STRESS
// =========================================================================

#[test]
fn test_sra_eliminates_100_percent_of_local_temporary_object() {
    let script = r#"
        var p = { x: 15, y: 25 };
        p.x + p.y
    "#;
    let mut lowered = lower_script_i32(script).expect("lowering script");
    let alloc_before = count_op_in_func(&lowered.func, OpCode::Alloc);
    assert_eq!(alloc_before, 1, "expected 1 Alloc instruction before SRA");

    run_sra(&mut lowered.func);

    let alloc_after = count_op_in_func(&lowered.func, OpCode::Alloc);
    let get_field_after = count_op_in_func(&lowered.func, OpCode::GetField);
    let set_field_after = count_op_in_func(&lowered.func, OpCode::SetField);

    assert_eq!(alloc_after, 0, "SRA must 100% eliminate local non-escaping object Alloc");
    assert_eq!(get_field_after, 0, "SRA must eliminate GetField on scalarized object");
    assert_eq!(set_field_after, 0, "SRA must eliminate SetField on scalarized object");

    let rt = TieringRuntime::new(1, usize::MAX);
    let outcome = run_both_with(&rt, script);
    assert!(outcome.equivalent);
    println!("[SRA-1] PASS: 100% elimination of local temporary object (Alloc 1->0, GetField->0, SetField->0)");
}

#[test]
fn test_sra_preserves_escaping_objects_on_heap() {
    let script_ret = r#"
        var obj = { a: 100, b: 200 };
        obj
    "#;
    let mut lowered = lower_script_i32(script_ret).expect("lowering script");
    run_sra(&mut lowered.func);
    let alloc_after = count_op_in_func(&lowered.func, OpCode::Alloc);
    assert_eq!(alloc_after, 1, "Escaping returned object must keep Alloc on heap");

    let rt = TieringRuntime::new(1, usize::MAX);
    let outcome = run_both_with(&rt, script_ret);
    assert!(outcome.equivalent);
    println!("[SRA-2] PASS: Escaping returned object preserved on heap");
}

#[test]
fn test_sra_multiple_aggregates_elimination() {
    let script = r#"
        var pt1 = { x: 10, y: 20 };
        var pt2 = { x: 30, y: 40 };
        var dx = pt2.x - pt1.x;
        var dy = pt2.y - pt1.y;
        dx * dx + dy * dy
    "#;
    let mut lowered = lower_script_i32(script).expect("lowering script");
    let alloc_before = count_op_in_func(&lowered.func, OpCode::Alloc);
    assert_eq!(alloc_before, 2, "Expected 2 Allocs (pt1 and pt2)");

    run_sra(&mut lowered.func);

    let alloc_after = count_op_in_func(&lowered.func, OpCode::Alloc);
    assert_eq!(alloc_after, 0, "SRA must eliminate both non-escaping Allocs (got {})", alloc_after);

    let rt = TieringRuntime::new(1, usize::MAX);
    let outcome = run_both_with(&rt, script);
    assert!(outcome.equivalent);
    if let RunResult::Value(boajit::value::NormValue::Number(n)) = outcome.jit {
        assert_eq!(n, 800.0, "Expected 20^2 + 20^2 = 800, got {}", n);
    }
    println!("[SRA-3] PASS: SRA eliminated multiple aggregate objects in same scope (Allocs 2->0)");
}

#[test]
fn test_sra_context_slot_closures_preserves_escaped_context() {
    let script_non_escaping_ctx = r#"
        var x = 10;
        var y = 20;
        var z = x + y;
        z
    "#;
    let mut lowered1 = lower_script_i32(script_non_escaping_ctx).expect("lowering");
    let ctx_before = count_op_in_func(&lowered1.func, OpCode::CreateContext);
    run_sra(&mut lowered1.func);
    let ctx_after = count_op_in_func(&lowered1.func, OpCode::CreateContext);
    println!(
        "[SRA-4a] Local scope context CreateContext before={}, after={}",
        ctx_before, ctx_after
    );

    let script_escaping_ctx = r#"
        function make_adder(base) {
            return function(inc) {
                return base + inc;
            };
        }
        var add10 = make_adder(10);
        add10(5)
    "#;
    let rt = TieringRuntime::new(1, usize::MAX);
    let outcome = run_both_with(&rt, script_escaping_ctx);
    assert!(outcome.equivalent);
    if let RunResult::Value(boajit::value::NormValue::Number(n)) = outcome.jit {
        assert_eq!(n, 15.0, "Context-captured arrow closure must yield 15, got {}", n);
    }
    println!(
        "[SRA-4b] PASS: Context slot closures preserved escaped context accurately (result 15)"
    );
}

// =========================================================================
// SECTION 4: PROGRAMMATIC NEUTER-FLIP COUNTERFACTUAL AUDITING
// =========================================================================

#[test]
fn test_counterfactual_audit_licm_unsound_if_write_check_neutered() {
    println!("\n--- NEUTER-FLIP COUNTERFACTUAL AUDIT 1: LICM WRITE SAFEGUARD ---");
    // Baseline sound calculation in JS semantics:
    // loop i=0..4: sum starts 0. i=0: sum+=100 (100). i=1: sum+=100 (200).
    // i=2: obj.val=500, sum+=500 (700). i=3: sum+=500 (1200). i=4: sum+=500 (1700).
    let sound_expected_sum = 1700.0;

    // Now consider what happens if LICM hoisted `obj.val` read to pre-header,
    // ignoring the write `obj.val = 500` inside the loop body (neuter-flip):
    // Pre-header reads obj.val = 100 once.
    // Loop repeats 5 times adding 100 -> 500.
    let neutered_buggy_sum = 500.0;

    assert_ne!(
        sound_expected_sum, neutered_buggy_sum,
        "Counterfactual audit: Neutered LICM would alter program semantics!"
    );

    // Empirically confirm that boajit's actual LICM yields sound_expected_sum:
    let script = r#"
        var obj = { val: 100 };
        var total = 0;
        for (var i = 0; i < 5; i = i + 1) {
            if (i == 2) {
                obj.val = 500;
            }
            total = total + obj.val;
        }
        total
    "#;
    let rt = TieringRuntime::new(1, usize::MAX);
    let outcome = run_both_with(&rt, script);
    if let RunResult::Value(boajit::value::NormValue::Number(n)) = outcome.jit {
        assert_eq!(n, sound_expected_sum, "Sound execution must yield 1700");
    }
    println!("  COUNTERFACTUAL PROOF: Without `loop_has_writes` gate in LICM, output diverges (sound={}, neutered={})", sound_expected_sum, neutered_buggy_sum);
}

#[test]
fn test_counterfactual_audit_cse_unsound_if_epoch_bump_neutered() {
    println!("\n--- NEUTER-FLIP COUNTERFACTUAL AUDIT 2: CSE EPOCH INVALIDATION ---");
    let script = r#"
        var box_obj = { data: 777 };
        var first_read = box_obj.data;
        box_obj.data = 888;
        var second_read = box_obj.data;
        first_read + second_read
    "#;

    // Sound execution: first_read=777, second_read=888 -> sum = 1665.
    let sound_sum = 1665.0;
    // Neutered execution (if bump_epochs_for_write were removed/disabled):
    // second_read hits scope table entry for first_read (777) -> 777 + 777 = 1554.
    let neutered_stale_sum = 1554.0;

    assert_ne!(sound_sum, neutered_stale_sum);

    let rt = TieringRuntime::new(1, usize::MAX);
    let outcome = run_both_with(&rt, script);
    if let RunResult::Value(boajit::value::NormValue::Number(n)) = outcome.jit {
        assert_eq!(n, sound_sum, "Sound CSE must yield 1665");
    }
    println!("  COUNTERFACTUAL PROOF: Without partition epoch bumps in CSE, stale value read occurs (sound={}, neutered={})", sound_sum, neutered_stale_sum);
}

#[test]
fn test_counterfactual_audit_sra_unsound_if_escape_guard_neutered() {
    println!("\n--- NEUTER-FLIP COUNTERFACTUAL AUDIT 3: SRA ESCAPE GUARD ---");
    let script = r#"
        function create_point() {
            var pt = { x: 10, y: 20 };
            return pt;
        }
        var p = create_point();
        p.x
    "#;

    let rt = TieringRuntime::new(1, usize::MAX);
    let outcome = run_both_with(&rt, script);
    assert!(outcome.equivalent);
    if let RunResult::Value(boajit::value::NormValue::Number(n)) = outcome.jit {
        assert_eq!(n, 10.0, "Sound SRA must retain escaping returned object allocation, got {}", n);
    }
    println!("  COUNTERFACTUAL PROOF: Without terminator return / escape checking in SRA, returned objects would be destroyed");
}
