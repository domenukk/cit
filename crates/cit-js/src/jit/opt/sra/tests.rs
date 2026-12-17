use super::*;
use crate::jit::ir::OpCode;
use crate::jit::ir_lower::lower_script_i32;

fn has_op(func: &IrFunction, ops: &[OpCode]) -> bool {
    func.blocks()
        .iter()
        .any(|b| b.insts.iter().any(|&id| func.node(id).is_some_and(|n| ops.contains(&n.op))))
}

#[test]
fn test_sra_eliminates_non_escaping_object_alloc_and_get_field() {
    let mut lowered = lower_script_i32("var o = {a: 10}; o.a").unwrap();
    assert!(has_op(&lowered.func, &[OpCode::Alloc]));
    run_sra(&mut lowered.func);
    assert!(!has_op(&lowered.func, &[OpCode::Alloc, OpCode::GetField]));
}

#[test]
fn test_sra_small_fixed_object_literal_multi_field() {
    let mut lowered = lower_script_i32("var obj = { x: 10, y: 20 }; obj.x + obj.y").unwrap();
    run_sra(&mut lowered.func);
    assert!(!has_op(&lowered.func, &[OpCode::Alloc, OpCode::GetField]));
}

#[test]
fn test_sra_small_fixed_object_with_local_comparison() {
    let mut lowered = lower_script_i32(
        "var obj = { x: 10, y: 20 }; var res = 0; if (obj !== obj) { res = 1; } else { res = obj.x + obj.y; } res",
    )
    .unwrap();
    run_sra(&mut lowered.func);
    assert!(!has_op(&lowered.func, &[OpCode::Alloc]));
}

#[test]
fn test_sra_preserves_escaping_object_alloc() {
    let mut lowered = lower_script_i32(
        "var o = {a: 1}; var s = 0; for (var i = 0; i < 2; i = i + 1) { s = s + o.a; } o",
    )
    .unwrap();
    run_sra(&mut lowered.func);
    assert!(has_op(&lowered.func, &[OpCode::Alloc]));
}

#[test]
fn test_sra_eliminates_non_escaping_array_alloc_and_element_load() {
    let mut lowered = lower_script_i32("var a = [10, 20]; a[0] + a[1]").unwrap();
    run_sra(&mut lowered.func);
    assert!(!has_op(&lowered.func, &[OpCode::Alloc, OpCode::Load]));
}

#[test]
fn test_heap_allocation_sinking_on_cold_entry_bail() {
    let mut lowered = lower_script_i32(
        "var obj = { x: 10, y: 20 }; var sum = 0; for (var i = 0; i < 100; i = i + 1) { sum = sum + obj.x + obj.y; } sum",
    )
    .unwrap();
    run_sra(&mut lowered.func);
    let loop_allocs = lowered
        .func
        .blocks()
        .iter()
        .enumerate()
        .filter(|(idx, _)| *idx != 0)
        .filter(|(_, b)| {
            b.insts.iter().any(|&id| lowered.func.node(id).is_some_and(|n| n.op == OpCode::Alloc))
        })
        .count();
    assert_eq!(loop_allocs, 0);
}

fn classify_first_alloc(src: &str) -> Option<Plan> {
    let lowered = lower_script_i32(src).expect("src must lower");
    let func = &lowered.func;
    let cold = compute_cold_blocks(func);
    for i in 0..func.blocks().len() {
        let b = func.block(BlockId(i as u32));
        for &id in &b.insts {
            if let Some(n) = func.node(id) {
                if n.op == OpCode::Alloc {
                    let (count_val, shape_id) = match &n.operands {
                        Operands::Alloc { count, shape_id } => (count[0], *shape_id),
                        _ => (n.operands()[0], ShapeId::ARRAY),
                    };
                    if let Some(ConstValue::I32(c)) = func.const_value(count_val) {
                        return classify_allocation(func, id, c as u32, shape_id, &cold);
                    }
                }
            }
        }
    }
    panic!("no Alloc with a constant element count in {src:?}");
}

#[test]
fn sra_admits_in_bounds_load_and_store() {
    assert_eq!(
        classify_first_alloc("var a = [1, 2, 3]; a[1] = 9; a[1] + a[0]"),
        Some(Plan::PureSra)
    );
}

#[test]
fn sra_disqualifies_constant_oob_load() {
    assert_eq!(classify_first_alloc("var a = [1, 2, 3]; a[5]"), None);
}

#[test]
fn sra_disqualifies_constant_oob_store() {
    assert_eq!(classify_first_alloc("var a = [1, 2, 3]; a[5] = 9; a[0]"), None);
}

#[test]
fn sra_constant_oob_getfield_read_documented() {
    let lowered = lower_script_i32("var o = {a: 10, b: 20}; o.a").expect("lower");
    let func = &lowered.func;
    let mut getfield: Option<ValueId> = None;
    let mut alloc: Option<ValueId> = None;
    for i in 0..func.blocks().len() {
        let b = func.block(BlockId(i as u32));
        for &id in &b.insts {
            if let Some(n) = func.node(id) {
                match n.op {
                    OpCode::GetField => getfield = getfield.or(Some(id)),
                    OpCode::Alloc => alloc = alloc.or(Some(id)),
                    _ => {}
                }
            }
        }
    }
    let gf = getfield.expect("GetField pre-SRA");
    let obj = alloc.expect("Alloc");
    let aliases: HashSet<ValueId> = find_alloc_aliases(func, obj);
    let node = func.node(gf).expect("GetField node");
    assert!(!constant_load_out_of_bounds(func, node, &aliases, 2));
}
