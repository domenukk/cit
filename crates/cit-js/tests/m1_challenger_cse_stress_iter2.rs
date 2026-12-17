//! Comprehensive Challenger Stress Verification Suite for CSE (Iteration 2)

extern crate cit_js as boajit;
use boajit::differential::run_interpreter;
use boajit::jit::ir::{
    FieldMeta, IrFunction, IrType, Node, OpCode, Operands, PushableOp, ShapeId, SlotIndex,
    Terminator,
};
use boajit::jit::opt::cse::run_cse;

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use boajit::differential::{with_native_tier, NativeTier};

fn assert_differential_parity(src: &str, desc: &str) {
    let expected = run_interpreter(src);

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        let res = with_native_tier(src, NativeTier::Tier2Cranelift, |call| call());
        println!("Tier2 result for {desc}: {res:?}");
        let Some(Some(ref actual_val)) = res else {
            panic!("Unexpected deopt/failure under Tier2Cranelift for {desc}, res={res:?}");
        };
        let actual = boajit::value::RunResult::Value(actual_val.clone());
        assert!(
            expected.equiv(&actual),
            "Differential divergence under Tier2Cranelift for {desc}:\nexpected: {expected:?}\nactual:   {actual:?}"
        );
    }
}

// -----------------------------------------------------------------------------
// 1. Array Store-to-Load Forwarding: Const vs Const
// -----------------------------------------------------------------------------

#[test]
fn test_cse_const_store_forwarding_same_index() {
    let mut func = IrFunction::new();
    let entry = func.entry();
    let arr = func.add_block_param(entry, IrType::Val);
    let c0 = func.push_const_i32(entry, 0);
    let c42 = func.push_const_i32(entry, 42);

    // Store a[0] = 42
    func.push_node(
        entry,
        &Node { op: OpCode::Store, operands: Operands::Ternary([arr, c0, c42]), ty: IrType::Val },
        |v| v,
    );

    // Load a[0]
    let load = func.push_node(
        entry,
        &Node { op: OpCode::Load, operands: Operands::Binary([arr, c0]), ty: IrType::I32 },
        |v| v,
    );

    func.set_terminator(entry, Terminator::Return { value: Some(load) });

    run_cse(&mut func);

    let load_count = func
        .block(entry)
        .insts()
        .iter()
        .filter(|&&id| func.node(id).is_some_and(|n| n.op == OpCode::Load))
        .count();

    assert_eq!(load_count, 0, "Load a[0] should be forwarded to 42, leaving 0 loads");
    assert_eq!(func.block(entry).term, Terminator::Return { value: Some(c42) });
}

#[test]
fn test_cse_const_store_different_index_preserves_forwarding() {
    let mut func = IrFunction::new();
    let entry = func.entry();
    let arr = func.add_block_param(entry, IrType::Val);
    let c0 = func.push_const_i32(entry, 0);
    let c1 = func.push_const_i32(entry, 1);
    let c10 = func.push_const_i32(entry, 10);
    let c20 = func.push_const_i32(entry, 20);

    // a[0] = 10
    func.push_node(
        entry,
        &Node { op: OpCode::Store, operands: Operands::Ternary([arr, c0, c10]), ty: IrType::Val },
        |v| v,
    );
    // a[1] = 20
    func.push_node(
        entry,
        &Node { op: OpCode::Store, operands: Operands::Ternary([arr, c1, c20]), ty: IrType::Val },
        |v| v,
    );
    // x = a[0]
    let load0 = func.push_node(
        entry,
        &Node { op: OpCode::Load, operands: Operands::Binary([arr, c0]), ty: IrType::I32 },
        |v| v,
    );
    // y = a[1]
    let load1 = func.push_node(
        entry,
        &Node { op: OpCode::Load, operands: Operands::Binary([arr, c1]), ty: IrType::I32 },
        |v| v,
    );

    let sum = func.push_inst(entry, PushableOp::AddI32, vec![load0, load1], IrType::I32);
    func.set_terminator(entry, Terminator::Return { value: Some(sum) });

    run_cse(&mut func);

    let load_count = func
        .block(entry)
        .insts()
        .iter()
        .filter(|&&id| func.node(id).is_some_and(|n| n.op == OpCode::Load))
        .count();

    assert_eq!(
        load_count, 0,
        "Stores to distinct constant indices a[0]=10 and a[1]=20 should forward to both loads"
    );
}

// -----------------------------------------------------------------------------
// 2. Array Store-to-Load Forwarding: Const vs Var Invalidation Interleaved
// -----------------------------------------------------------------------------

#[test]
fn test_cse_var_store_invalidates_const_load_forwarding() {
    let mut func = IrFunction::new();
    let entry = func.entry();
    let arr = func.add_block_param(entry, IrType::Val);
    let idx = func.add_block_param(entry, IrType::I32);
    let c0 = func.push_const_i32(entry, 0);
    let c10 = func.push_const_i32(entry, 10);
    let c99 = func.push_const_i32(entry, 99);

    // a[0] = 10
    func.push_node(
        entry,
        &Node { op: OpCode::Store, operands: Operands::Ternary([arr, c0, c10]), ty: IrType::Val },
        |v| v,
    );
    // a[idx] = 99 (variable index write)
    func.push_node(
        entry,
        &Node { op: OpCode::Store, operands: Operands::Ternary([arr, idx, c99]), ty: IrType::Val },
        |v| v,
    );
    // x = a[0]
    let load0 = func.push_node(
        entry,
        &Node { op: OpCode::Load, operands: Operands::Binary([arr, c0]), ty: IrType::I32 },
        |v| v,
    );

    func.set_terminator(entry, Terminator::Return { value: Some(load0) });

    run_cse(&mut func);

    let load_count = func
        .block(entry)
        .insts()
        .iter()
        .filter(|&&id| func.node(id).is_some_and(|n| n.op == OpCode::Load))
        .count();

    assert_eq!(
        load_count, 1,
        "Variable store a[idx]=99 MUST invalidate forwarding of a[0]=10 because idx could be 0"
    );
}

#[test]
fn test_cse_distinct_var_stores_invalidate_each_other() {
    let mut func = IrFunction::new();
    let entry = func.entry();
    let arr = func.add_block_param(entry, IrType::Val);
    let idx1 = func.add_block_param(entry, IrType::I32);
    let idx2 = func.add_block_param(entry, IrType::I32);
    let c10 = func.push_const_i32(entry, 10);
    let c20 = func.push_const_i32(entry, 20);

    // a[idx1] = 10
    func.push_node(
        entry,
        &Node { op: OpCode::Store, operands: Operands::Ternary([arr, idx1, c10]), ty: IrType::Val },
        |v| v,
    );
    // a[idx2] = 20 (different ValueId for var index)
    func.push_node(
        entry,
        &Node { op: OpCode::Store, operands: Operands::Ternary([arr, idx2, c20]), ty: IrType::Val },
        |v| v,
    );
    // x = a[idx1]
    let load = func.push_node(
        entry,
        &Node { op: OpCode::Load, operands: Operands::Binary([arr, idx1]), ty: IrType::I32 },
        |v| v,
    );

    func.set_terminator(entry, Terminator::Return { value: Some(load) });

    run_cse(&mut func);

    let load_count = func
        .block(entry)
        .insts()
        .iter()
        .filter(|&&id| func.node(id).is_some_and(|n| n.op == OpCode::Load))
        .count();

    assert_eq!(
        load_count, 1,
        "Store to a[idx2] must invalidate forwarding for a[idx1] load since idx1 and idx2 may be aliased"
    );
}

// -----------------------------------------------------------------------------
// 3. Property Store vs Array Store Interference
// -----------------------------------------------------------------------------

#[test]
fn test_cse_array_store_does_not_invalidate_property_forwarding() {
    let mut func = IrFunction::new();
    let entry = func.entry();
    let obj = func.add_block_param(entry, IrType::Val);
    let arr = func.add_block_param(entry, IrType::Val);
    let c0 = func.push_const_i32(entry, 0);
    let c10 = func.push_const_i32(entry, 10);
    let c99 = func.push_const_i32(entry, 99);

    let meta = FieldMeta::mono(ShapeId(1), SlotIndex(0));

    // SetField obj.prop = 10
    func.push_node(
        entry,
        &Node {
            op: OpCode::SetField,
            operands: Operands::SetField { addr: [obj, c10], meta: meta.clone() },
            ty: IrType::Val,
        },
        |v| v,
    );

    // Array Store arr[0] = 99
    func.push_node(
        entry,
        &Node { op: OpCode::Store, operands: Operands::Ternary([arr, c0, c99]), ty: IrType::Val },
        |v| v,
    );

    // GetField obj.prop
    let gf = func.push_node(
        entry,
        &Node {
            op: OpCode::GetField,
            operands: Operands::GetField { base: [obj], meta },
            ty: IrType::I32,
        },
        |v| v,
    );

    func.set_terminator(entry, Terminator::Return { value: Some(gf) });

    run_cse(&mut func);

    let gf_count = func
        .block(entry)
        .insts()
        .iter()
        .filter(|&&id| func.node(id).is_some_and(|n| n.op == OpCode::GetField))
        .count();

    assert_eq!(
        gf_count, 0,
        "Array store arr[0]=99 must NOT invalidate property store forwarding obj.prop=10"
    );
    assert_eq!(func.block(entry).term, Terminator::Return { value: Some(c10) });
}

#[test]
fn test_cse_property_store_does_not_invalidate_array_forwarding() {
    let mut func = IrFunction::new();
    let entry = func.entry();
    let obj = func.add_block_param(entry, IrType::Val);
    let arr = func.add_block_param(entry, IrType::Val);
    let c0 = func.push_const_i32(entry, 0);
    let c10 = func.push_const_i32(entry, 10);
    let c99 = func.push_const_i32(entry, 99);

    let meta = FieldMeta::mono(ShapeId(1), SlotIndex(0));

    // Array Store arr[0] = 10
    func.push_node(
        entry,
        &Node { op: OpCode::Store, operands: Operands::Ternary([arr, c0, c10]), ty: IrType::Val },
        |v| v,
    );

    // SetField obj.prop = 99
    func.push_node(
        entry,
        &Node {
            op: OpCode::SetField,
            operands: Operands::SetField { addr: [obj, c99], meta },
            ty: IrType::Val,
        },
        |v| v,
    );

    // Load arr[0]
    let load = func.push_node(
        entry,
        &Node { op: OpCode::Load, operands: Operands::Binary([arr, c0]), ty: IrType::I32 },
        |v| v,
    );

    func.set_terminator(entry, Terminator::Return { value: Some(load) });

    run_cse(&mut func);

    let load_count = func
        .block(entry)
        .insts()
        .iter()
        .filter(|&&id| func.node(id).is_some_and(|n| n.op == OpCode::Load))
        .count();

    assert_eq!(
        load_count, 0,
        "Property store obj.prop=99 must NOT invalidate array store forwarding arr[0]=10"
    );
    assert_eq!(func.block(entry).term, Terminator::Return { value: Some(c10) });
}

// -----------------------------------------------------------------------------
// 4. Context Slot Store vs Array Store Isolation
// -----------------------------------------------------------------------------

#[test]
fn test_cse_context_slot_and_array_store_isolation() {
    let mut func = IrFunction::new();
    let entry = func.entry();
    let ctx = func.add_block_param(entry, IrType::Val);
    let arr = func.add_block_param(entry, IrType::Val);
    let c0 = func.push_const_i32(entry, 0);
    let c1 = func.push_const_i32(entry, 1);
    let c10 = func.push_const_i32(entry, 10);
    let c20 = func.push_const_i32(entry, 20);

    // StoreContextSlot ctx[1] = 10
    func.push_node(
        entry,
        &Node {
            op: OpCode::StoreContextSlot,
            operands: Operands::Ternary([ctx, c1, c10]),
            ty: IrType::Val,
        },
        |v| v,
    );

    // Array Store arr[0] = 20
    func.push_node(
        entry,
        &Node { op: OpCode::Store, operands: Operands::Ternary([arr, c0, c20]), ty: IrType::Val },
        |v| v,
    );

    // LoadContextSlot ctx[1]
    let load_ctx = func.push_node(
        entry,
        &Node {
            op: OpCode::LoadContextSlot,
            operands: Operands::Binary([ctx, c1]),
            ty: IrType::I32,
        },
        |v| v,
    );

    func.set_terminator(entry, Terminator::Return { value: Some(load_ctx) });

    run_cse(&mut func);

    let load_ctx_count = func
        .block(entry)
        .insts()
        .iter()
        .filter(|&&id| func.node(id).is_some_and(|n| n.op == OpCode::LoadContextSlot))
        .count();

    assert_eq!(
        load_ctx_count, 0,
        "Array store arr[0]=20 must NOT invalidate context slot forwarding ctx[1]=10"
    );
    assert_eq!(func.block(entry).term, Terminator::Return { value: Some(c10) });
}

// -----------------------------------------------------------------------------
// 5. Differential JS Parity Tests (Complex Workloads)
// -----------------------------------------------------------------------------

#[test]
fn test_differential_array_const_var_store_forwarding_matrix() {
    let src = r#"
        function test() {
            var a = [10, 20, 30, 40];
            var sum = 0;
            // Constant stores & loads
            a[0] = 100;
            a[1] = 200;
            sum = sum + a[0] + a[1];

            // Variable store invalidates constant load
            var idx = 0;
            a[idx] = 500;
            sum = sum + a[0];

            // Constant store invalidates variable load
            var vidx = 1;
            var val1 = a[vidx];
            a[2] = 999;
            var val2 = a[vidx];
            sum = sum + val1 + val2;

            return sum;
        }
        test();
    "#;
    assert_differential_parity(src, "Array const vs var store forwarding matrix");
}

#[test]
fn test_differential_property_vs_array_store_matrix() {
    let src = r#"
        function test() {
            var obj = { p1: 1, p2: 2 };
            var arr = [100, 200];

            obj.p1 = 42;
            arr[0] = 999;
            var obj_val = obj.p1;

            arr[1] = 888;
            obj.p2 = 77;
            var arr_val = arr[1];

            return obj_val + arr_val + obj.p2 + arr[0];
        }
        test();
    "#;
    assert_differential_parity(src, "Property vs array store non-interfering matrix");
}

// -----------------------------------------------------------------------------
// 6. Multi-Array Isolation & Type Mismatch Rejection
// -----------------------------------------------------------------------------

#[test]
fn test_cse_multi_array_store_isolation() {
    let mut func = IrFunction::new();
    let entry = func.entry();
    let c0 = func.push_const_i32(entry, 0);
    let c1 = func.push_const_i32(entry, 1);
    let c10 = func.push_const_i32(entry, 10);
    let c20 = func.push_const_i32(entry, 20);
    let arr1 = func.push_node(
        entry,
        &Node {
            op: OpCode::Alloc,
            operands: Operands::Alloc { shape_id: ShapeId::ARRAY, count: [c1] },
            ty: IrType::Val,
        },
        |v| v,
    );
    let arr2 = func.push_node(
        entry,
        &Node {
            op: OpCode::Alloc,
            operands: Operands::Alloc { shape_id: ShapeId::ARRAY, count: [c1] },
            ty: IrType::Val,
        },
        |v| v,
    );

    // arr1[0] = 10
    func.push_node(
        entry,
        &Node { op: OpCode::Store, operands: Operands::Ternary([arr1, c0, c10]), ty: IrType::Val },
        |v| v,
    );

    // arr2[0] = 20
    func.push_node(
        entry,
        &Node { op: OpCode::Store, operands: Operands::Ternary([arr2, c0, c20]), ty: IrType::Val },
        |v| v,
    );

    // load arr1[0]
    let load1 = func.push_node(
        entry,
        &Node { op: OpCode::Load, operands: Operands::Binary([arr1, c0]), ty: IrType::I32 },
        |v| v,
    );

    func.set_terminator(entry, Terminator::Return { value: Some(load1) });

    run_cse(&mut func);

    let load_count = func
        .block(entry)
        .insts()
        .iter()
        .filter(|&&id| func.node(id).is_some_and(|n| n.op == OpCode::Load))
        .count();

    assert_eq!(
        load_count, 0,
        "Store to distinct Alloc arr2[0]=20 must NOT invalidate store forwarding for Alloc arr1[0]=10"
    );
    assert_eq!(func.block(entry).term, Terminator::Return { value: Some(c10) });
}

#[test]
fn test_cse_aliased_block_param_arrays_invalidate_each_other() {
    let mut func = IrFunction::new();
    let entry = func.entry();
    let arr1 = func.add_block_param(entry, IrType::Val);
    let arr2 = func.add_block_param(entry, IrType::Val);
    let c0 = func.push_const_i32(entry, 0);
    let c10 = func.push_const_i32(entry, 10);
    let c20 = func.push_const_i32(entry, 20);

    // arr1[0] = 10
    func.push_node(
        entry,
        &Node { op: OpCode::Store, operands: Operands::Ternary([arr1, c0, c10]), ty: IrType::Val },
        |v| v,
    );

    // arr2[0] = 20 (arr2 is a BlockParam and may alias arr1 when called as f(x, x))
    func.push_node(
        entry,
        &Node { op: OpCode::Store, operands: Operands::Ternary([arr2, c0, c20]), ty: IrType::Val },
        |v| v,
    );

    // load arr1[0]
    let load1 = func.push_node(
        entry,
        &Node { op: OpCode::Load, operands: Operands::Binary([arr1, c0]), ty: IrType::I32 },
        |v| v,
    );

    func.set_terminator(entry, Terminator::Return { value: Some(load1) });

    run_cse(&mut func);

    let load_count = func
        .block(entry)
        .insts()
        .iter()
        .filter(|&&id| func.node(id).is_some_and(|n| n.op == OpCode::Load))
        .count();

    assert_eq!(
        load_count, 1,
        "Store to BlockParam arr2[0]=20 MUST invalidate arr1[0]=10 because arr1 and arr2 may alias"
    );
}

#[test]
fn test_cse_store_forwarding_rejects_type_mismatch() {
    let mut func = IrFunction::new();
    let entry = func.entry();
    let arr = func.add_block_param(entry, IrType::Val);
    let c0 = func.push_const_i32(entry, 0);
    let c10 = func.push_const_i32(entry, 10);

    // Store arr[0] = c10 (IrType::I32 stored value)
    func.push_node(
        entry,
        &Node { op: OpCode::Store, operands: Operands::Ternary([arr, c0, c10]), ty: IrType::Val },
        |v| v,
    );

    // Load arr[0] with mismatched type (IrType::F64)
    let load_f64 = func.push_node(
        entry,
        &Node { op: OpCode::Load, operands: Operands::Binary([arr, c0]), ty: IrType::F64 },
        |v| v,
    );

    func.set_terminator(entry, Terminator::Return { value: Some(load_f64) });

    run_cse(&mut func);

    let load_count = func
        .block(entry)
        .insts()
        .iter()
        .filter(|&&id| func.node(id).is_some_and(|n| n.op == OpCode::Load))
        .count();

    assert_eq!(
        load_count, 1,
        "Store-to-load forwarding MUST be rejected when target load type (F64) differs from stored value type (I32)"
    );
}

#[test]
fn test_differential_multi_array_isolation_loop() {
    let src = r#"
        function test() {
            let sum = 0;
            for (let k = 0; k < 100; k++) {
                let a = [10, 20];
                let b = [30, 40];
                a[0] = 100;
                b[0] = 200;
                sum += a[0] + b[0]; // 300
            }
            return sum;
        }
        test();
    "#;
    assert_differential_parity(src, "Multi-array isolation in differential loop");
}

#[test]
fn test_differential_entry_immutable_and_aliased_loop_mutation_parity() {
    let src_aliased_obj = r#"
        var p1 = { x: 10, y: 1 };
        var p2 = { x: 20, y: 2 };
        var list = [p1, p2];
        var sum = 0;
        for (var i = 0; i < 2; i = i + 1) {
            var cur = list[i];
            cur.x = cur.x + 5;
            sum = sum + p1.x + p2.y;
        }
        sum
    "#;
    assert_differential_parity(
        src_aliased_obj,
        "Entry object mutated via dynamic array load must not stale-forward p1.x",
    );

    let src_aliased_arr = r#"
        var a1 = [10, 1];
        var a2 = [20, 2];
        var sum = 0;
        for (var i = 0; i < 2; i = i + 1) {
            var cur = a1;
            if (i === 1) {
                cur = a2;
            }
            cur[0] = cur[0] + 7;
            sum = sum + a1[0] + a2[1];
        }
        sum
    "#;
    assert_differential_parity(
        src_aliased_arr,
        "Entry array mutated via phi-aliased array reference must not stale-forward a1[0]",
    );

    let src_same_array_two_params = r#"
        function mutate_both_arr(a, b) {
            a[0] = 10;
            b[0] = 20;
            return a[0];
        }
        var shared_arr = [1];
        mutate_both_arr(shared_arr, shared_arr)
    "#;
    assert_differential_parity(
        src_same_array_two_params,
        "Passing the same array as two function parameters must not stale-forward a[0]",
    );

    let src_same_obj_two_params = r#"
        function mutate_both_obj(o1, o2) {
            o1.x = 10;
            o2.x = 20;
            return o1.x;
        }
        var shared_obj = { x: 1 };
        mutate_both_obj(shared_obj, shared_obj)
    "#;
    assert_differential_parity(
        src_same_obj_two_params,
        "Passing the same object as two function parameters must not stale-forward o1.x",
    );
}

#[test]
fn test_differential_security_audit_regressions() {
    // 1. Callee mutating caller's array must not allow Verifier to assume stale [0, 0] range
    let src_callee_mutates_arr = r#"
        function bump(arr, n) {
            arr[0] = 2;
            if (n > 0) {
                return bump(arr, n - 1);
            }
            return 0;
        }
        var a = [0];
        var table = [10, 20, 30];
        bump(a, 2);
        table[a[0]]
    "#;
    #[cfg(feature = "smt")]
    assert_differential_parity(
        src_callee_mutates_arr,
        "Array mutated inside recursive callee must not retain stale [0, 0] range",
    );
    #[cfg(not(feature = "smt"))]
    assert!(
        boajit::differential::run_both(src_callee_mutates_arr).equivalent,
        "Interpreter/JIT equivalence must hold when smt range obligations are disabled"
    );

    let src_callee_base_case_mutates_arr = r#"
        function bumpBase(arr, n) {
            if (n > 0) {
                return bumpBase(arr, n - 1);
            }
            arr[0] = 2;
            return 0;
        }
        var a = [0];
        var table = [10, 20, 30];
        bumpBase(a, 2);
        table[a[0]]
    "#;
    assert_differential_parity(
        src_callee_base_case_mutates_arr,
        "Base-case array mutation inside recursive CallDirect must invalidate entry Store",
    );

    // 2. Join block with one Brif predecessor must not apply branch bound to other incoming edges
    let src_join_brif_bound = r#"
        function f(x) {
            var v = x;
            if (x < 0) {
                v = x;
            } else if (x >= 0) {
                v = x;
            }
            return (v / 2) | 0;
        }
        f(-3)
    "#;
    assert_differential_parity(
        src_join_brif_bound,
        "Join block must not inherit single-predecessor Brif non-negativity bound",
    );

    assert_overflow_bail_parity_regressions();

    // 6. Wrapping i32 modulo near i32::MAX (`(2147483646 % 3) | 0`) must execute natively and equal 0
    let src_large_mod3 = r#"
        var x = 2147483646;
        (x % 3) | 0
    "#;
    assert_differential_parity(src_large_mod3, "(2147483646 % 3) | 0 must equal 0");
}

fn assert_overflow_bail_parity_regressions() {
    // 3. SubI32Ovf(AddI32(a, b), b) must bail to f64 (-2147483649) instead of folding to +2147483647
    let src_wrapping_add_sub_ovf = r#"
        var a = 2147483647;
        var b = 1;
        ((a + b) | 0) - b
    "#;
    // 4. Float phi narrowing must bail on NegF64(I32ToF64(i32::MIN)) to produce +2147483648
    let src_neg_i32_min_phi = r#"
        var x = -2147483648 | 0;
        var y = 0;
        if (x < 0) {
            y = -x;
        } else {
            y = x;
        }
        y
    "#;
    // 5. Induction variable strength reduction must not wrap overflowing MulI32Ovf
    let src_sr_mul_ovf = r#"
        var s = 0;
        for (var i = 0; i < 10; i = i + 1) {
            s = i * 1000000000;
        }
        s
    "#;
    for (src, desc) in [
        (
            src_wrapping_add_sub_ovf,
            "SubI32Ovf(AddI32(2147483647, 1), 1) must bail to f64 (-2147483649)",
        ),
        (
            src_neg_i32_min_phi,
            "NegF64(I32ToF64(i32::MIN)) across diamond phi must produce +2147483648",
        ),
        (src_sr_mul_ovf, "Overflowing i * 1000000000 in loop must bail to f64 (9000000000)"),
    ] {
        let expected = run_interpreter(src);
        let rt = boajit::jit::tiering::TieringRuntime::new(1, 2);
        for _ in 0..4 {
            let (actual, _, _) = boajit::differential::run_jit_with(&rt, src);
            assert!(
                expected.equiv(&actual),
                "Overflow bail parity mismatch for {desc}: expected={expected:?}, actual={actual:?}"
            );
        }
    }
}
