//! Milestone 2: Callee Function Optimization, Cranelift Callee ABI, CNP Preheader
//! Bounds Guards, and CSE Heap/Context Partitioning Tests.

extern crate cit_js as boajit;

use boajit::differential::{run_interpreter, TieringRuntime};
#[cfg(all(unix, target_arch = "aarch64"))]
use boajit::jit::backend::aarch64::Aarch64CnpBackend;
use boajit::jit::backend::cranelift::CraneliftBackend;
#[cfg(all(unix, target_arch = "x86_64"))]
use boajit::jit::backend::x86_64::X86_64CnpBackend;
use boajit::jit::backend::{check_side_effect_free_prefix, CodegenBackend};
use boajit::jit::hotness::JitTier;
use boajit::jit::ir::{
    FieldMeta, IrFunction, IrType, OpCode, PushableOp, ShapeId, SlotIndex, Terminator,
};
use boajit::jit::ir_lower::lower_script_i32;
use boajit::jit::opt::cse::run_cse;
use boajit::jit::opt::licm::run_licm;
use boajit::jit::opt::optimize_function;
use boajit::jit::verifier::{
    discharge_bounds_obligations, discharge_overflow_obligations, proof_cache,
};
use boajit::value::{NormValue, RunResult};

#[test]
fn test_callee_optimization_pipeline_verifies_and_optimizes_callees() {
    let src = r#"
        function computeStep(arr, count, scale, depth) {
            if (depth <= 0) {
                return 0;
            }
            var sum = 0;
            for (var j = 0; j < count; j = j + 1) {
                var base = scale * 2;
                var a = arr[j];
                var b = arr[j];
                sum = sum + (a + b) + (base - scale * 2);
            }
            return sum + computeStep(arr, count, scale, depth - 1);
        }
        var data = [3, 7, 11, 15, 19, 23, 27, 31];
        var acc = 0;
        for (var i = 0; i < 4; i = i + 1) {
            acc = acc + computeStep(data, 8, 5, 3);
        }
        acc;
    "#;

    let mut lowered = lower_script_i32(src).expect("script with loop callee must lower");
    assert!(!lowered.callees.is_empty(), "computeStep must be emitted in lowered.callees");

    for callee_func in lowered.callees.values_mut() {
        let loads_before = callee_func
            .blocks()
            .iter()
            .flat_map(|b| b.insts().iter())
            .filter(|&&iv| {
                callee_func.node(iv).is_some_and(|n| matches!(n.op, OpCode::Load | OpCode::LoadRaw))
            })
            .count();
        assert!(loads_before >= 2, "unoptimized callee should have duplicate array loads");

        optimize_function(callee_func);
        discharge_overflow_obligations(callee_func, proof_cache());
        discharge_bounds_obligations(callee_func, proof_cache());

        assert!(
            callee_func.verify_operand_types().is_ok(),
            "optimized callee must pass operand type verification"
        );
        assert!(
            check_side_effect_free_prefix(callee_func).is_ok(),
            "pure callee must pass check_side_effect_free_prefix"
        );

        let loads_after = callee_func
            .blocks()
            .iter()
            .flat_map(|b| b.insts().iter())
            .filter(|&&iv| {
                callee_func.node(iv).is_some_and(|n| matches!(n.op, OpCode::Load | OpCode::LoadRaw))
            })
            .count();
        assert_eq!(loads_after, 1, "CSE must deduplicate redundant array load in callee");
    }

    let expected = run_interpreter(src);
    let rt = TieringRuntime::new(1, 2);
    for _ in 0..5 {
        let (res, deopt, tier) = rt.run(src);
        assert!(!deopt, "optimized callee execution must not deopt");
        assert!(res.equiv(&expected), "got {:?}, expected {:?}", res, expected);
        if tier == JitTier::Tier2Optimized {
            return;
        }
    }
    panic!("expected script to reach Tier2Optimized");
}

#[test]
fn test_cranelift_callee_f64_entry_param_abi_and_negative_f64_return() {
    let src = r#"
        function mixF64(n, x, y) {
            if (n <= 0) {
                return x - y;
            }
            return mixF64(n - 1, x * 1.25 - 3.5, y + 0.75);
        }
        var total = 0.0;
        for (var i = 0; i < 20; i = i + 1) {
            total = total + mixF64(6, -12.5, 4.25);
        }
        total;
    "#;

    let mut lowered = lower_script_i32(src).expect("f64 recursive callee script must lower");
    assert_eq!(lowered.callees.len(), 1, "mixF64 must be in lowered.callees");

    for callee_func in lowered.callees.values_mut() {
        optimize_function(callee_func);
        discharge_overflow_obligations(callee_func, proof_cache());
        discharge_bounds_obligations(callee_func, proof_cache());
        assert!(
            CraneliftBackend::new().supports_function(callee_func),
            "Cranelift must support recursive f64 callee"
        );
        let emitted = CraneliftBackend::new()
            .emit(callee_func)
            .expect("Cranelift must emit recursive f64 callee with I64->F64 entry bitcast");
        assert!(!emitted.code.is_empty());
    }

    let expected = run_interpreter(src);
    match &expected {
        RunResult::Value(NormValue::Number(v)) => {
            assert!(*v < 0.0, "result must be negative to verify bit-63 F64 return safety");
        }
        other => panic!("expected negative Number from interpreter, got {:?}", other),
    }

    let rt = TieringRuntime::new(1, 2);
    let mut reached_t2 = false;
    for _ in 0..5 {
        let (res, deopt, tier) = rt.run(src);
        assert!(!deopt, "negative f64 return from Cranelift callee must not alias BAIL_SENTINEL");
        assert!(res.equiv(&expected), "got {:?}, expected {:?}", res, expected);
        if tier == JitTier::Tier2Optimized {
            reached_t2 = true;
        }
    }
    assert!(reached_t2, "must execute in Tier2Optimized");
}

#[test]
fn test_cranelift_callee_val_return_and_multi_callee_tree() {
    let src = r#"
        function makeNode(v) {
            return { val: v, left: null, right: null };
        }
        function insert(root, v) {
            if (root === null) {
                return makeNode(v);
            }
            if (v < root.val) {
                root.left = insert(root.left, v);
            } else {
                root.right = insert(root.right, v);
            }
            return root;
        }
        function sumNodes(root) {
            if (root === null) {
                return 0;
            }
            return root.val + sumNodes(root.left) + sumNodes(root.right);
        }
        var tree = null;
        for (var i = 1; i <= 15; i = i + 1) {
            tree = insert(tree, (i * 17) % 31);
        }
        sumNodes(tree);
    "#;

    let expected = run_interpreter(src);
    let rt = TieringRuntime::new(1, 2);
    let mut reached_t2 = false;
    for _ in 0..5 {
        let (res, deopt, tier) = rt.run(src);
        assert!(!deopt, "tree benchmark with Val-returning recursive callee must not deopt");
        assert!(res.equiv(&expected), "got {:?}, expected {:?}", res, expected);
        if tier == JitTier::Tier2Optimized {
            reached_t2 = true;
        }
    }
    assert!(reached_t2, "tree workload must execute in Tier2Optimized");
}

#[test]
fn test_callee_sefp_rejects_observable_write_before_potential_bail() {
    let mut func = IrFunction::new();
    let entry = func.entry();
    let arr_param = func.add_block_param(entry, IrType::Val);
    let x_param = func.add_block_param(entry, IrType::I32);

    let idx0 = func.push_const_i32(entry, 0);
    let len4 = func.push_const_i32(entry, 4);
    let val42 = func.push_const_i32(entry, 42);
    let _store_iv = func.build_checked_store(entry, arr_param, idx0, val42, len4);

    // Unproven AddI32Ovf after a Store to a non-unit-local entry param `arr_param`
    // must be rejected by check_side_effect_free_prefix.
    let big = func.push_const_i32(entry, 2_000_000_000);
    let sum = func.push_binary(entry, PushableOp::AddI32Ovf, x_param, big, IrType::I32);
    func.set_terminator(entry, Terminator::Return { value: Some(sum) });

    let sefp_res = check_side_effect_free_prefix(&func);
    assert!(
        sefp_res.is_err(),
        "SEFP must reject a callee that mutates a non-local parameter before a potential bail"
    );
}

#[test]
fn test_callee_bail_propagation_falls_back_cleanly_to_interpreter() {
    let src = r#"
        function recMulOverflow(n, acc) {
            if (n <= 0) {
                return acc;
            }
            return recMulOverflow(n - 1, acc * 10);
        }
        recMulOverflow(12, 100);
    "#;

    let expected = run_interpreter(src);
    let rt = TieringRuntime::new(1, 2);
    for _ in 0..4 {
        let (res, _deopt, _tier) = rt.run(src);
        assert!(
            res.equiv(&expected),
            "callee overflow bail must fall back cleanly and match interpreter result"
        );
    }
}

#[test]
fn test_cnp_emits_preheader_bounds_guards() {
    let src = r#"
        var a = [10, 20, 30, 40, 50];
        var sum = 0;
        for (var i = 0; i < 5; i = i + 1) {
            sum = sum + a[i];
        }
        sum;
    "#;

    let mut lowered = lower_script_i32(src).expect("loop script must lower");
    run_licm(&mut lowered.func);
    discharge_overflow_obligations(&mut lowered.func, proof_cache());
    discharge_bounds_obligations(&mut lowered.func, proof_cache());

    assert!(
        !lowered.func.preheader_bounds_guards().is_empty(),
        "LICM must emit a hoisted preheader bounds guard"
    );

    #[cfg(all(unix, any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        #[cfg(target_arch = "x86_64")]
        let emitted_with_guards = X86_64CnpBackend::new()
            .emit(&lowered.func)
            .expect("X86_64CnpBackend must emit function with preheader bounds guards");
        #[cfg(target_arch = "aarch64")]
        let emitted_with_guards = Aarch64CnpBackend::new()
            .emit(&lowered.func)
            .expect("Aarch64CnpBackend must emit function with preheader bounds guards");

        assert!(
            emitted_with_guards.entry_guards.bail_trampoline_offset.is_some(),
            "CNP backend must emit a bail trampoline when preheader bounds guards exist"
        );

        let mut func_no_preheader = lowered.func.clone();
        func_no_preheader.retain_preheader_bounds_guards(|_| false);

        #[cfg(target_arch = "x86_64")]
        let emitted_without_guards = X86_64CnpBackend::new()
            .emit(&func_no_preheader)
            .expect("X86_64CnpBackend must emit function without preheader bounds guards");
        #[cfg(target_arch = "aarch64")]
        let emitted_without_guards = Aarch64CnpBackend::new()
            .emit(&func_no_preheader)
            .expect("Aarch64CnpBackend must emit function without preheader bounds guards");

        assert!(
            emitted_with_guards.code.len() > emitted_without_guards.code.len(),
            "CNP preheader bounds guards must emit additional guard instructions ({} vs {})",
            emitted_with_guards.code.len(),
            emitted_without_guards.code.len()
        );
    }
}

#[test]
fn test_cse_set_field_preserves_disjoint_array_loads_and_distinct_properties() {
    let mut func = IrFunction::new();
    let entry = func.entry();

    let arr = func.add_block_param(entry, IrType::Val);
    let cap = func.push_const_i32(entry, 4);

    let obj_cap = func.push_const_i32(entry, 2);
    let obj_shape = ShapeId(77);
    let obj = func.push_alloc(entry, obj_cap, obj_shape);

    let idx0 = func.push_const_i32(entry, 0);

    // First load from arr[0]
    let load1 = func.build_checked_load(entry, arr, idx0, cap, IrType::I32);

    // Intervening SetField on obj.prop0
    let v999 = func.push_const_i32(entry, 999);
    let meta0 = FieldMeta::mono(obj_shape, SlotIndex(0));
    let _sf = func.build_guarded_field_store::<()>(entry, obj, v999, meta0);

    // Second load from arr[0] — must be deduplicated by CSE despite intervening SetField!
    let load2 = func.build_checked_load(entry, arr, idx0, cap, IrType::I32);
    let sum = func.push_binary(entry, PushableOp::AddI32, load1, load2, IrType::I32);
    func.set_terminator(entry, Terminator::Return { value: Some(sum) });

    run_cse(&mut func);

    let sum_node = func.node(sum).expect("sum node must exist");
    let ops = sum_node.operands();
    assert_eq!(ops[0], ops[1], "CSE must deduplicate arr[0] across a disjoint SetField write");
}

#[test]
fn test_cse_context_slot_forwarding_and_alias_invalidation() {
    let mut func = IrFunction::new();
    let entry = func.entry();
    let ctx_a = func.add_block_param(entry, IrType::Val);
    let ctx_b = func.add_block_param(entry, IrType::Val);

    let slot0 = func.push_const_i32(entry, 0);
    let slot1 = func.push_const_i32(entry, 1);
    let v10 = func.push_const_i32(entry, 10);
    let v20 = func.push_const_i32(entry, 20);

    let _st0 = func.build_store_context_slot(entry, ctx_a, slot0, v10);
    let _st1 = func.build_store_context_slot(entry, ctx_a, slot1, v20);

    // Write to potentially-aliasing ctx_b at slot 0 must invalidate ctx_a[slot 0],
    // but MUST NOT invalidate ctx_a[slot 1]!
    let v30 = func.push_const_i32(entry, 30);
    let _st_alias = func.build_store_context_slot(entry, ctx_b, slot0, v30);

    let read_slot0 = func.build_load_context_slot_typed(entry, ctx_a, slot0, IrType::I32);
    let read_slot1 = func.build_load_context_slot_typed(entry, ctx_a, slot1, IrType::I32);
    let sum = func.push_binary(entry, PushableOp::AddI32, read_slot0, read_slot1, IrType::I32);
    func.set_terminator(entry, Terminator::Return { value: Some(sum) });

    run_cse(&mut func);

    let sum_node = func.node(sum).expect("sum node must exist");
    let sum_ops = sum_node.operands();
    assert_eq!(
        sum_ops[0], read_slot0,
        "aliased StoreContextSlot on slot 0 must prevent stale store-forwarding of ctx_a[slot 0]"
    );
    assert_eq!(
        sum_ops[1], v20,
        "disjoint slot 1 must still store-forward v20 across StoreContextSlot on slot 0"
    );
}
