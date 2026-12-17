//! Milestone 1 Challenger CSE Stress Verification Suite

extern crate cit_js as boajit;
use boajit::differential::run_interpreter;
use boajit::jit::ir::{IrFunction, IrType, OpCode, PushableOp, Terminator};
use boajit::jit::opt::cse::run_cse;

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use boajit::differential::{with_native_tier, NativeTier};

fn assert_differential_parity(src: &str, desc: &str) {
    let expected = run_interpreter(src);

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        let res = with_native_tier(src, NativeTier::Tier2Cranelift, |call| call());
        let Some(actual_val) = res.flatten() else {
            panic!("Unexpected deopt/failure under Tier2Cranelift for {desc}");
        };
        let actual = boajit::value::RunResult::Value(actual_val);
        assert!(
            expected.equiv(&actual),
            "Differential divergence under Tier2Cranelift for {desc}:\nexpected: {expected:?}\nactual:   {actual:?}"
        );
    }
}

#[test]
fn test_cse_aliased_array_loads_in_loop() {
    let src = r#"
        function test() {
            let a = [1, 2, 3, 4];
            let sum = 0;
            for (let i = 0; i < 4; i++) {
                let x = a[i];
                a[0] = i + 10;
                let y = a[i];
                sum += x + y;
            }
            return sum;
        }
        test();
    "#;
    assert_differential_parity(src, "Aliased array loads in loop with store to a[0]");
}

use boajit::jit::ir::Operands;

#[test]
fn test_cse_direct_ir_const_store_invalidates_var_load() {
    let mut func = IrFunction::new();
    let entry = func.entry();
    let arr = func.add_block_param(entry, IrType::Val);
    let idx = func.add_block_param(entry, IrType::I32);
    let c0 = func.push_const_i32(entry, 0);
    let c99 = func.push_const_i32(entry, 99);

    let load1 = func.push_node(
        entry,
        &boajit::jit::ir::Node {
            op: OpCode::Load,
            operands: Operands::Binary([arr, idx]),
            ty: IrType::I32,
        },
        |v| v,
    );

    // Store(arr, c0, c99)
    func.push_node(
        entry,
        &boajit::jit::ir::Node {
            op: OpCode::Store,
            operands: Operands::Ternary([arr, c0, c99]),
            ty: IrType::Val,
        },
        |v| v,
    );

    // v2 = Load(arr, idx)
    let load2 = func.push_node(
        entry,
        &boajit::jit::ir::Node {
            op: OpCode::Load,
            operands: Operands::Binary([arr, idx]),
            ty: IrType::I32,
        },
        |v| v,
    );

    let sum = func.push_inst(entry, PushableOp::AddI32, vec![load1, load2], IrType::I32);
    func.set_terminator(entry, Terminator::Return { value: Some(sum) });

    run_cse(&mut func);

    // Count Load operations remaining in the entry block
    let load_count = func
        .block(entry)
        .insts()
        .iter()
        .filter(|&&id| {
            func.node(id).is_some_and(|n| n.op == OpCode::Load || n.op == OpCode::LoadRaw)
        })
        .count();

    assert_eq!(
        load_count, 2,
        "Store to a[0] must invalidate variable load a[idx] because idx could be 0; expected 2 loads, got {load_count}"
    );
}

#[test]
fn test_cse_direct_ir_const_store_preserves_distinct_const_load() {
    let mut func = IrFunction::new();
    let entry = func.entry();
    let arr = func.add_block_param(entry, IrType::Val);
    let c0 = func.push_const_i32(entry, 0);
    let c1 = func.push_const_i32(entry, 1);
    let c99 = func.push_const_i32(entry, 99);

    // v1 = Load(arr, c1)
    let load1 = func.push_node(
        entry,
        &boajit::jit::ir::Node {
            op: OpCode::Load,
            operands: Operands::Binary([arr, c1]),
            ty: IrType::I32,
        },
        |v| v,
    );

    // Store(arr, c0, c99) -- store to a[0]
    func.push_node(
        entry,
        &boajit::jit::ir::Node {
            op: OpCode::Store,
            operands: Operands::Ternary([arr, c0, c99]),
            ty: IrType::Val,
        },
        |v| v,
    );

    // v2 = Load(arr, c1) -- load from a[1]
    let load2 = func.push_node(
        entry,
        &boajit::jit::ir::Node {
            op: OpCode::Load,
            operands: Operands::Binary([arr, c1]),
            ty: IrType::I32,
        },
        |v| v,
    );

    let sum = func.push_inst(entry, PushableOp::AddI32, vec![load1, load2], IrType::I32);
    func.set_terminator(entry, Terminator::Return { value: Some(sum) });

    run_cse(&mut func);

    let load_count = func
        .block(entry)
        .insts()
        .iter()
        .filter(|&&id| {
            func.node(id).is_some_and(|n| n.op == OpCode::Load || n.op == OpCode::LoadRaw)
        })
        .count();

    assert_eq!(
        load_count, 1,
        "Store to a[0] must NOT invalidate distinct constant load a[1]; expected 1 load (CSE eliminated second load), got {load_count}"
    );
}

#[test]
fn test_cse_direct_ir_var_store_invalidates_const_load() {
    let mut func = IrFunction::new();
    let entry = func.entry();
    let arr = func.add_block_param(entry, IrType::Val);
    let idx = func.add_block_param(entry, IrType::I32);
    let c0 = func.push_const_i32(entry, 0);
    let c99 = func.push_const_i32(entry, 99);

    // v1 = Load(arr, c0)
    let load1 = func.push_node(
        entry,
        &boajit::jit::ir::Node {
            op: OpCode::Load,
            operands: Operands::Binary([arr, c0]),
            ty: IrType::I32,
        },
        |v| v,
    );

    // Store(arr, idx, c99) -- store to a[idx]
    func.push_node(
        entry,
        &boajit::jit::ir::Node {
            op: OpCode::Store,
            operands: Operands::Ternary([arr, idx, c99]),
            ty: IrType::Val,
        },
        |v| v,
    );

    // v2 = Load(arr, c0) -- load from a[0]
    let load2 = func.push_node(
        entry,
        &boajit::jit::ir::Node {
            op: OpCode::Load,
            operands: Operands::Binary([arr, c0]),
            ty: IrType::I32,
        },
        |v| v,
    );

    let sum = func.push_inst(entry, PushableOp::AddI32, vec![load1, load2], IrType::I32);
    func.set_terminator(entry, Terminator::Return { value: Some(sum) });

    run_cse(&mut func);

    let load_count = func
        .block(entry)
        .insts()
        .iter()
        .filter(|&&id| {
            func.node(id).is_some_and(|n| n.op == OpCode::Load || n.op == OpCode::LoadRaw)
        })
        .count();

    assert_eq!(
        load_count, 2,
        "Variable store to a[idx] must invalidate constant load a[0]; expected 2 loads, got {load_count}"
    );
}

#[test]
fn test_cse_direct_ir_var_store_invalidates_var_load() {
    let mut func = IrFunction::new();
    let entry = func.entry();
    let arr = func.add_block_param(entry, IrType::Val);
    let idx1 = func.add_block_param(entry, IrType::I32);
    let idx2 = func.add_block_param(entry, IrType::I32);
    let c99 = func.push_const_i32(entry, 99);

    // v1 = Load(arr, idx2)
    let load1 = func.push_node(
        entry,
        &boajit::jit::ir::Node {
            op: OpCode::Load,
            operands: Operands::Binary([arr, idx2]),
            ty: IrType::I32,
        },
        |v| v,
    );

    // Store(arr, idx1, c99) -- store to a[idx1]
    func.push_node(
        entry,
        &boajit::jit::ir::Node {
            op: OpCode::Store,
            operands: Operands::Ternary([arr, idx1, c99]),
            ty: IrType::Val,
        },
        |v| v,
    );

    // v2 = Load(arr, idx2) -- load from a[idx2]
    let load2 = func.push_node(
        entry,
        &boajit::jit::ir::Node {
            op: OpCode::Load,
            operands: Operands::Binary([arr, idx2]),
            ty: IrType::I32,
        },
        |v| v,
    );

    let sum = func.push_inst(entry, PushableOp::AddI32, vec![load1, load2], IrType::I32);
    func.set_terminator(entry, Terminator::Return { value: Some(sum) });

    run_cse(&mut func);

    let load_count = func
        .block(entry)
        .insts()
        .iter()
        .filter(|&&id| {
            func.node(id).is_some_and(|n| n.op == OpCode::Load || n.op == OpCode::LoadRaw)
        })
        .count();

    assert_eq!(
        load_count, 2,
        "Variable store to a[idx1] must invalidate variable load a[idx2]; expected 2 loads, got {load_count}"
    );
}

#[test]
fn test_cse_distinct_constant_loads_differential() {
    let src = r#"
        function test() {
            let a = [10, 20, 30];
            let x = a[1];
            a[0] = 99;
            let y = a[1];
            return x + y;
        }
        test();
    "#;
    assert_differential_parity(
        src,
        "Distinct constant loads across constant store to different index",
    );
}

#[test]
fn test_cse_distinct_arrays_differential() {
    let src = r#"
        function test() {
            let a = [10, 20];
            let b = [100, 200];
            let x = b[0];
            a[0] = 99;
            let y = b[0];
            return x + y;
        }
        test();
    "#;
    assert_differential_parity(src, "Store to array A does not invalidate load from array B");
}

#[test]
fn test_cse_dynamic_load_invalidated_by_const_store_differential() {
    let src = r#"
        function test() {
            let a = [5, 10, 15];
            let sum = 0;
            for (let i = 0; i < 3; i++) {
                let v1 = a[i];
                a[1] = 99;
                let v2 = a[i];
                sum += v1 + v2;
            }
            return sum;
        }
        test();
    "#;
    assert_differential_parity(src, "Dynamic index load invalidated by constant store in loop");
}

#[test]
fn test_cse_store_in_loop_body_load_after_loop() {
    let src = r#"
        function test() {
            let a = [1, 2, 3];
            let sum = 0;
            for (let i = 0; i < 2; i++) {
                a[0] = (i + 1) * 10;
            }
            let end_val = a[0];
            return end_val;
        }
        test();
    "#;
    assert_differential_parity(src, "Store in loop body, load after loop");
}
