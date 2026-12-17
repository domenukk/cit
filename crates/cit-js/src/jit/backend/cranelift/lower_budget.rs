//! Entry-block prologue, parameter shape guards, nursery pinning plan, and lazy `ExecBudget`
//! lookup for the Tier-2 Cranelift backend (`boajit::jit::backend::cranelift::lower_budget`).

use std::collections::HashMap;

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    types, AbiParam, Block as ClifBlock, InstBuilder, MemFlagsData, Signature, Value,
};
use cranelift_frontend::{FunctionBuilder, Variable};
use rustc_hash::{FxHashMap, FxHashSet};

use super::lower_call_and_isa::{emit_clif_native_ret, lower_entry_guards};
use super::{
    flush_nursery_regs, get_or_create_bail_block, nursery_state_ptr_for_current_thread,
    BackendError, BlockCache, NurseryRegs, BAIL_SENTINEL, HEAP_PTR_ALIGN_MASK, JIT_VALUE_STRIDE,
    MIN_VALID_HEAP_PTR_ADDR, OBJ_HEADER_SIZE, OBJ_SHAPE_ID_OFFSET,
};
use crate::jit::ir::{ConstValue, IrFunction, IrType, OpCode, Terminator};

/// Emits entry-block null, alignment, minimum-heap-address, and exact `ObjHeader::shape_id`
/// guards for every specialized object parameter in `func.entry_param_shapes()`.
fn lower_entry_param_shape_guards(
    b: &mut FunctionBuilder,
    vals: &FxHashMap<u32, Value>,
    func: &IrFunction,
    bail_block: &mut Option<ClifBlock>,
) {
    if func.entry_param_shapes().is_empty() {
        return;
    }
    for &p in &func.block(func.entry()).params {
        let Some(&expected_sid) = func.entry_param_shapes().get(&p) else {
            continue;
        };
        let Some(&obj_ptr) = vals.get(&p.0) else {
            continue;
        };
        let bail = get_or_create_bail_block(b, bail_block);
        if b.func.dfg.value_type(obj_ptr) != types::I64 {
            b.ins().jump(bail, &[]);
            let unreachable_b = b.create_block();
            b.switch_to_block(unreachable_b);
            continue;
        }
        let unaligned = b.ins().band_imm_u(obj_ptr, HEAP_PTR_ALIGN_MASK);
        let is_unaligned = b.ins().icmp_imm_s(IntCC::NotEqual, unaligned, 0);
        let adj = b.ins().iadd_imm_s(obj_ptr, -MIN_VALID_HEAP_PTR_ADDR);
        let is_out_of_bounds =
            b.ins().icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, adj, 0x7FFF_FFFF_0000_0000i64);
        let bad_ptr = b.ins().bor(is_unaligned, is_out_of_bounds);
        let ptr_ok_b = b.create_block();
        b.ins().brif(bad_ptr, bail, &[], ptr_ok_b, &[]);
        b.switch_to_block(ptr_ok_b);

        let actual_sid = b.ins().uload32(MemFlagsData::trusted(), obj_ptr, OBJ_SHAPE_ID_OFFSET);
        let bad_shape =
            b.ins().icmp_imm_s(IntCC::NotEqual, actual_sid, i64::from(expected_sid.as_u32()));
        let shape_ok_b = b.create_block();
        b.ins().brif(bad_shape, bail, &[], shape_ok_b, &[]);
        b.switch_to_block(shape_ok_b);
    }
}

/// Seeds `BlockCache` at `entry` with proven non-nullness and exact `shape_id` facts verified by
/// [`lower_entry_param_shape_guards`].
pub(super) fn seed_entry_param_shapes_in_cache(
    cache: &mut BlockCache,
    func: &IrFunction,
    vals: &FxHashMap<u32, Value>,
) {
    for (&p, &sid) in func.entry_param_shapes() {
        if let Some(&cv) = vals.get(&p.0) {
            cache.null_checked.insert(cv);
            cache.shapes.insert((cv, sid.as_u32()));
        }
    }
}

pub(super) fn lower_clif_entry_prologue(
    b: &mut FunctionBuilder,
    vals: &mut FxHashMap<u32, Value>,
    func: &IrFunction,
    guard_map: &HashMap<u32, IrType>,
    entry_param_vals: &[Value],
    (ptr_ty, has_alloc): (types::Type, bool),
    bail_block: &mut Option<ClifBlock>,
) -> Result<Option<Value>, BackendError> {
    let entry = func.entry();
    if !guard_map.is_empty() {
        lower_entry_guards(
            b,
            vals,
            guard_map,
            &func.block(entry).params,
            entry_param_vals,
            bail_block,
        )?;
    }
    for (&p, &cv) in func.block(entry).params.iter().zip(entry_param_vals.iter()) {
        if !guard_map.contains_key(&p.0) && func.value_type(p) == IrType::F64 {
            let f64_val = b.ins().bitcast(types::F64, MemFlagsData::new(), cv);
            vals.insert(p.0, f64_val);
        }
    }
    lower_entry_param_shape_guards(b, vals, func, bail_block);
    if has_alloc {
        let getter_addr = nursery_state_ptr_for_current_thread as *const () as usize as i64;
        let getter_val = b.ins().iconst(ptr_ty, getter_addr);
        let mut getter_sig = Signature::new(b.func.signature.call_conv);
        getter_sig.returns.push(AbiParam::new(ptr_ty));
        let getter_sig_ref = b.import_signature(getter_sig);
        let call = b.ins().call_indirect(getter_sig_ref, getter_val, &[]);
        Ok(Some(b.inst_results(call)[0]))
    } else {
        Ok(None)
    }
}

/// Initializes a zeroed `ExecBudget` pointer variable (lazily populated on the first taken call
/// block so call-free early-return paths like `if (n <= 1) return n` make zero C/TLS calls) and
/// the loop-backedge fuel variable.
pub(super) fn init_exec_budget_and_fuel(
    b: &mut FunctionBuilder,
    ptr_ty: cranelift_codegen::ir::Type,
    has_calls: bool,
    has_backedges: bool,
) -> (Option<Variable>, Option<Variable>) {
    let exec_budget_var = if has_calls {
        let bv = b.declare_var(ptr_ty);
        let zero = b.ins().iconst(ptr_ty, 0);
        b.def_var(bv, zero);
        Some(bv)
    } else {
        None
    };
    let loop_fuel_var = if has_backedges {
        let fv = b.declare_var(types::I64);
        let init_fuel =
            b.ins().iconst(types::I64, crate::jit::exec_budget::DEFAULT_NATIVE_LOOP_FUEL);
        b.def_var(fv, init_fuel);
        Some(fv)
    } else {
        None
    };
    (exec_budget_var, loop_fuel_var)
}

/// Resolves the current thread's `ExecBudget*` lazily on first call within a path and caches it
/// in `cache.exec_budget_val` across dominated blocks so sibling calls (`fib(n-1) + fib(n-2)`)
/// pay zero extra branches or C/TLS lookups.
pub(super) fn resolve_lazy_exec_budget(
    b: &mut FunctionBuilder,
    cache: &mut BlockCache,
    exec_budget_var: Option<Variable>,
    ptr_ty: types::Type,
) -> Option<Value> {
    let bv = exec_budget_var?;
    if let Some(cached) = cache.exec_budget_val {
        return Some(cached);
    }
    let cur = b.use_var(bv);
    let is_null = b.ins().icmp_imm_s(IntCC::Equal, cur, 0);
    let fetch_b = b.create_block();
    b.set_cold_block(fetch_b);
    let merge_b = b.create_block();
    let eb_param = b.append_block_param(merge_b, ptr_ty);
    b.ins().brif(is_null, fetch_b, &[], merge_b, &[cranelift_codegen::ir::BlockArg::Value(cur)]);

    b.switch_to_block(fetch_b);
    b.set_srcloc(cranelift_codegen::ir::SourceLoc::default());
    let getter_addr =
        crate::jit::exec_budget::boajit_rt_exec_budget_ptr as *const () as usize as i64;
    let getter_val = b.ins().iconst(ptr_ty, getter_addr);
    let mut getter_sig = Signature::new(b.func.signature.call_conv);
    getter_sig.returns.push(AbiParam::new(ptr_ty));
    let getter_sig_ref = b.import_signature(getter_sig);
    let call = b.ins().call_indirect(getter_sig_ref, getter_val, &[]);
    let fetched = b.inst_results(call)[0];
    b.def_var(bv, fetched);
    b.ins().jump(merge_b, &[cranelift_codegen::ir::BlockArg::Value(fetched)]);

    b.switch_to_block(merge_b);
    cache.exec_budget_val = Some(eb_param);
    Some(eb_param)
}

pub(super) fn emit_clif_bail_block_if_present(
    b: &mut FunctionBuilder,
    bail_block: Option<ClifBlock>,
    nursery_regs: Option<NurseryRegs>,
    out_ret_ptr: Option<Value>,
    single_i64_ret: bool,
) {
    if let Some(bail) = bail_block {
        b.switch_to_block(bail);
        b.set_srcloc(cranelift_codegen::ir::SourceLoc::default());
        flush_nursery_regs(b, nursery_regs);
        let sentinel = b.ins().iconst(types::I64, BAIL_SENTINEL as i64);
        emit_clif_native_ret(b, out_ret_ptr, single_i64_ret, sentinel, None);
    }
}

/// Returns `true` if any call instruction in `func` requires TLS `ExecBudget` depth tracking
/// (conservatively scans all blocks).
pub(crate) fn func_needs_tls_exec_budget(func: &IrFunction) -> bool {
    for blk in func.blocks() {
        for &iv in blk.insts() {
            let Some(node) = func.node(iv) else {
                continue;
            };
            match node.op {
                OpCode::CallIndirect => return true,
                OpCode::CallDirect => {
                    let is_reg = matches!(
                        func.callee_ref(iv),
                        Some(crate::jit::ir::CalleeRef::Direct { callee_id, .. })
                            if func.is_callee_reg_call_depth(*callee_id)
                    );
                    if !is_reg {
                        return true;
                    }
                }
                _ => {}
            }
        }
    }
    false
}

pub(super) fn analyze_nursery_plan(
    func: &IrFunction,
    reachable: &FxHashSet<crate::jit::ir::BlockId>,
    idom: &FxHashMap<crate::jit::ir::BlockId, crate::jit::ir::BlockId>,
    has_entry_guards: bool,
) -> (bool, Option<Option<u64>>) {
    let mut has_alloc = false;
    let mut has_calls = false;
    let mut uniform_size: Option<u64> = None;
    let mut size_uniform = true;
    for &b_id in reachable {
        for &iv in &func.block(b_id).insts {
            let Some(n) = func.node(iv) else { continue };
            if matches!(n.op, OpCode::CallDirect | OpCode::CallIndirect) {
                has_calls = true;
            } else if n.op == OpCode::Alloc && !func.is_alloc_non_escaping(iv) {
                has_alloc = true;
                let sz = match func.const_value(n.operands()[0]) {
                    Some(ConstValue::I32(c)) if c >= 0 => {
                        Some((OBJ_HEADER_SIZE + i64::from(c) * JIT_VALUE_STRIDE) as u64)
                    }
                    _ => None,
                };
                match (uniform_size, sz) {
                    (_, None) => size_uniform = false,
                    (None, Some(s)) => uniform_size = Some(s),
                    (Some(prev), Some(s)) if prev != s => size_uniform = false,
                    _ => {}
                }
            }
        }
    }
    if !has_alloc || has_entry_guards || has_calls {
        return (has_alloc, None);
    }
    let loops = crate::jit::opt::loops::find_natural_loops(func, idom);
    let shallow_loops =
        !reachable.iter().any(|b| loops.iter().filter(|nl| nl.blocks.contains(b)).count() > 2);
    let pin_plan = shallow_loops.then_some(size_uniform.then_some(uniform_size).flatten());
    (has_alloc, pin_plan)
}

pub(super) fn count_reachable_ir_preds(
    func: &IrFunction,
    reachable: &FxHashSet<crate::jit::ir::BlockId>,
) -> FxHashMap<crate::jit::ir::BlockId, usize> {
    let mut counts: FxHashMap<crate::jit::ir::BlockId, usize> = FxHashMap::default();
    for &b_id in reachable {
        match &func.block(b_id).term {
            Terminator::Jump { target, .. } => *counts.entry(*target).or_insert(0) += 1,
            Terminator::Brif { then_block, else_block, .. } => {
                *counts.entry(*then_block).or_insert(0) += 1;
                *counts.entry(*else_block).or_insert(0) += 1;
            }
            _ => {}
        }
    }
    counts
}
