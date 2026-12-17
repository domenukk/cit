//! Multi-table loop-invariant descriptor hoisting and speculative unboxed `f64`/`i64` dense array
//! `ForRange` specialization for the Tier-B WebAssembly 2.0 JIT.
//!
//! Shares the target-neutral [`super::super::dense_table_analysis`] Single Source of Truth with
//! native Cranelift (`codegen::table_loop_fast`).

use std::collections::HashMap;

use cit::wasm::wasm_encoder::{BlockType, Function, Instruction, ValType};

use super::super::dense_table_analysis::{
    analyze_dense_table_loop, DenseTableLoopPlan, ScalarKind,
};
use super::super::fast_types::{
    encode_f64, JitTableFast, NAN_ABS_TAG_START, NAN_PAYLOAD_ABS_MASK, TABLE_TAG_HI,
    TBL_FAST_WRITE_BLOCK_MASK, TBL_FLAG_DENSE_BORDER, TBL_FLAG_HAS_METATABLE,
};
use super::super::{GeneralExpr, GeneralStmt, CANON_NAN_BITS, INT48_PREFIX_VAL, NAN_TAG_START};
use super::expr::{emit_box_int_guard, mem_arg};
use super::fast_loops::{
    emit_wasm_i64_divmod, emit_wasm_i64_shift, emit_wasm_is_int48, emit_wasm_unbox_int48,
    INT48_TAG_HI_I64,
};
use super::helpers::WasmGenHelper;
use super::WasmFuncEmit;
use crate::jit::mutator_jit::lua_parser::LuaTok;
use crate::jit::mutator_jit::{JitMutatorContext, JitMutatorError};

const MAX_WASM_FAST_TABLE_REM: i64 = 65_535;
const TABLE_FAST_STRIDE_I32: i32 = core::mem::size_of::<JitTableFast>() as i32;

struct WasmHoistedTable {
    var: u32,
    arr_ptr_l: u32,
    hdr_ptr_l: u32,
    old_dlen_l: u32,
    read_val_l: Option<(u32, ScalarKind)>,
    written: bool,
}

struct WasmTableLoopCtx<'a> {
    loop_var: u32,
    cur_idx0_l: u32,
    byte_off_l: u32,
    tmp_i64_a: u32,
    tmp_i64_b: u32,
    plan: &'a DenseTableLoopPlan,
    scalar_locals: &'a HashMap<u32, (u32, ScalarKind)>,
    hoisted: &'a [WasmHoistedTable],
}

/// Returns `true` when `ForRange(loop_var, body)` may invoke `TableReserveNilArray` in Wasm.
pub(super) fn for_range_uses_table_reserve_helper(loop_var: u32, body: &[GeneralStmt]) -> bool {
    analyze_dense_table_loop(&[], &[], loop_var, body)
        .is_some_and(|p| p.tables.iter().any(|t| t.written))
}

/// Emits a hoisted multi-table unboxed `f64`/`i64` fast path before the boxed `ForRange` loop.
/// When returning `Ok(true)`, leaves an open `If(BlockType::Empty)` (`st.block_depth += 1`) around
/// the caller's boxed fallback loop for mid-loop bailouts or guard misses.
pub(super) fn try_begin_wasm_fast_table_for_range(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    loop_var: u32,
    (cur_i, step_i, rem_i): (u32, u32, u32),
    body: &[GeneralStmt],
) -> Result<bool, JitMutatorError> {
    let Some(plan) = analyze_dense_table_loop(&[], &[], loop_var, body) else {
        return Ok(false);
    };
    let need_slow_l = st.alloc_temp_i32();
    let end_i64_l = st.alloc_temp_i64();
    let end_i32_l = st.alloc_temp_i32();
    let fuel_tmp_l = st.alloc_temp_i64();
    f.instruction(&Instruction::I32Const(1));
    f.instruction(&Instruction::LocalSet(need_slow_l));
    f.instruction(&Instruction::LocalGet(rem_i));
    f.instruction(&Instruction::I64Const(1));
    f.instruction(&Instruction::I64Add);
    f.instruction(&Instruction::LocalTee(end_i64_l));
    f.instruction(&Instruction::I32WrapI64);
    f.instruction(&Instruction::LocalSet(end_i32_l));

    emit_wasm_entry_preconditions(f, st, &plan, (cur_i, step_i, rem_i), end_i32_l, fuel_tmp_l);
    f.instruction(&Instruction::If(BlockType::Empty));

    let hoisted = emit_wasm_grow_and_hoist_tables(f, st, &plan, end_i64_l, end_i32_l);
    f.instruction(&Instruction::If(BlockType::Empty));
    emit_wasm_deduct_fuel(f, st, fuel_tmp_l, rem_i);
    let scalar_locals = alloc_and_unbox_scalars(f, st, &plan);
    emit_wasm_dense_loop_and_exits(
        f,
        st,
        &plan,
        loop_var,
        body,
        (&scalar_locals, &hoisted),
        (cur_i, rem_i, end_i64_l, end_i32_l, need_slow_l),
    )?;
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::End);

    f.instruction(&Instruction::LocalGet(need_slow_l));
    f.instruction(&Instruction::If(BlockType::Empty));
    st.block_depth += 1;
    Ok(true)
}

fn emit_wasm_entry_preconditions(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    plan: &DenseTableLoopPlan,
    (cur_i, step_i, rem_i): (u32, u32, u32),
    end_i32_l: u32,
    fuel_tmp_l: u32,
) {
    let hdr_tmp = st.alloc_temp_i32();
    let tid_tmp = st.alloc_temp_i32();
    f.instruction(&Instruction::LocalGet(cur_i));
    f.instruction(&Instruction::I64Const(1));
    f.instruction(&Instruction::I64Eq);
    f.instruction(&Instruction::LocalGet(step_i));
    f.instruction(&Instruction::I64Const(1));
    f.instruction(&Instruction::I64Eq);
    f.instruction(&Instruction::I32And);
    f.instruction(&Instruction::LocalGet(rem_i));
    f.instruction(&Instruction::I64Const(MAX_WASM_FAST_TABLE_REM));
    f.instruction(&Instruction::I64LeU);
    f.instruction(&Instruction::I32And);
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I32Load8U(mem_arg(JitMutatorContext::HOOK_MASK_OFFSET, 0)));
    f.instruction(&Instruction::I32Eqz);
    f.instruction(&Instruction::I32And);

    if let Some(fl) = st.fuel_local {
        f.instruction(&Instruction::LocalGet(fl));
    } else {
        f.instruction(&Instruction::LocalGet(st.ctx_local));
        f.instruction(&Instruction::I64Load(mem_arg(JitMutatorContext::FUEL_OFFSET, 3)));
    }
    f.instruction(&Instruction::LocalTee(fuel_tmp_l));
    f.instruction(&Instruction::LocalGet(rem_i));
    f.instruction(&Instruction::I64Const(1));
    f.instruction(&Instruction::I64Add);
    f.instruction(&Instruction::I64GtS);
    f.instruction(&Instruction::I32And);

    for &(v, k) in &plan.live_in_vars {
        let vl = st.var_local(v);
        match k {
            ScalarKind::Int => {
                emit_wasm_is_int48(f, vl);
                f.instruction(&Instruction::I32And);
                for &(_, acc_v, modulus) in &plan.bounded_mods {
                    if acc_v == v {
                        emit_wasm_unbox_int48(f, vl);
                        f.instruction(&Instruction::I64Const(modulus));
                        f.instruction(&Instruction::I64LtU);
                        f.instruction(&Instruction::I32And);
                    }
                }
            }
            ScalarKind::Float => {
                f.instruction(&Instruction::LocalGet(vl));
                f.instruction(&Instruction::I64Const(NAN_TAG_START as i64));
                f.instruction(&Instruction::I64LtU);
                f.instruction(&Instruction::I32And);
            }
        }
    }

    for ti in &plan.tables {
        emit_check_table_tag_and_read_guard(f, st, ti.var, ti.written, end_i32_l, tid_tmp, hdr_tmp);
        f.instruction(&Instruction::I32And);
    }
}

fn emit_check_table_tag_and_read_guard(
    f: &mut Function,
    st: &WasmFuncEmit<'_>,
    tvar: u32,
    written: bool,
    end_i32_l: u32,
    tid_tmp: u32,
    hdr_tmp: u32,
) {
    let tl = st.var_local(tvar);
    f.instruction(&Instruction::LocalGet(tl));
    f.instruction(&Instruction::I64Const(32));
    f.instruction(&Instruction::I64ShrU);
    f.instruction(&Instruction::I64Const(TABLE_TAG_HI));
    f.instruction(&Instruction::I64Eq);
    f.instruction(&Instruction::LocalGet(tl));
    f.instruction(&Instruction::I32WrapI64);
    f.instruction(&Instruction::LocalTee(tid_tmp));
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I32Load(mem_arg(JitMutatorContext::TABLES_LEN_OFFSET, 2)));
    f.instruction(&Instruction::I32LtU);
    f.instruction(&Instruction::I32And);
    if !written {
        f.instruction(&Instruction::If(BlockType::Result(ValType::I32)));
        emit_load_table_hdr_ptr(f, st.ctx_local, tid_tmp, hdr_tmp);
        f.instruction(&Instruction::LocalGet(end_i32_l));
        f.instruction(&Instruction::LocalGet(hdr_tmp));
        f.instruction(&Instruction::I32Load(mem_arg(JitTableFast::ARRAY_LEN_OFFSET, 2)));
        f.instruction(&Instruction::I32LeU);
        f.instruction(&Instruction::LocalGet(hdr_tmp));
        f.instruction(&Instruction::I32Load(mem_arg(JitTableFast::FLAGS_OFFSET, 2)));
        f.instruction(&Instruction::I32Const(TBL_FLAG_HAS_METATABLE as i32));
        f.instruction(&Instruction::I32And);
        f.instruction(&Instruction::I32Eqz);
        f.instruction(&Instruction::I32And);
        f.instruction(&Instruction::Else);
        f.instruction(&Instruction::I32Const(0));
        f.instruction(&Instruction::End);
    }
}

fn emit_load_table_hdr_ptr(f: &mut Function, ctx_local: u32, tid_l: u32, hdr_out_l: u32) {
    f.instruction(&Instruction::LocalGet(ctx_local));
    f.instruction(&Instruction::I32Load(mem_arg(JitMutatorContext::TABLES_PTR_OFFSET, 2)));
    f.instruction(&Instruction::LocalGet(tid_l));
    f.instruction(&Instruction::I32Const(TABLE_FAST_STRIDE_I32));
    f.instruction(&Instruction::I32Mul);
    f.instruction(&Instruction::I32Add);
    f.instruction(&Instruction::LocalSet(hdr_out_l));
}

fn emit_wasm_grow_and_hoist_tables(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    plan: &DenseTableLoopPlan,
    end_i64_l: u32,
    end_i32_l: u32,
) -> Vec<WasmHoistedTable> {
    let tid_tmp = st.alloc_temp_i32();
    let flags_tmp = st.alloc_temp_i32();
    for ti in &plan.tables {
        if !ti.written {
            continue;
        }
        let tl = st.var_local(ti.var);
        let hdr_tmp = st.alloc_temp_i32();
        f.instruction(&Instruction::LocalGet(tl));
        f.instruction(&Instruction::I32WrapI64);
        f.instruction(&Instruction::LocalSet(tid_tmp));
        emit_load_table_hdr_ptr(f, st.ctx_local, tid_tmp, hdr_tmp);
        f.instruction(&Instruction::LocalGet(hdr_tmp));
        f.instruction(&Instruction::I32Load(mem_arg(JitTableFast::FLAGS_OFFSET, 2)));
        f.instruction(&Instruction::LocalTee(flags_tmp));
        f.instruction(&Instruction::I32Const(TBL_FAST_WRITE_BLOCK_MASK as i32));
        f.instruction(&Instruction::I32And);
        f.instruction(&Instruction::I32Eqz);
        f.instruction(&Instruction::LocalGet(flags_tmp));
        f.instruction(&Instruction::I32Const(TBL_FLAG_DENSE_BORDER as i32));
        f.instruction(&Instruction::I32And);
        f.instruction(&Instruction::I32Const(0));
        f.instruction(&Instruction::I32Ne);
        f.instruction(&Instruction::I32And);
        f.instruction(&Instruction::LocalGet(hdr_tmp));
        f.instruction(&Instruction::I32Load(mem_arg(JitTableFast::ARRAY_LEN_OFFSET, 2)));
        f.instruction(&Instruction::LocalGet(end_i32_l));
        f.instruction(&Instruction::I32LtU);
        f.instruction(&Instruction::I32And);
        f.instruction(&Instruction::If(BlockType::Empty));
        st.sync_cached_fuel(f);
        f.instruction(&Instruction::LocalGet(st.ctx_local));
        f.instruction(&Instruction::LocalGet(tl));
        f.instruction(&Instruction::LocalGet(end_i64_l));
        f.instruction(&Instruction::I64Const(0));
        f.instruction(&Instruction::Call(st.helper(WasmGenHelper::TableReserveNilArray)));
        st.reload_cached_fuel(f);
        f.instruction(&Instruction::End);
    }

    let mut hoisted = Vec::with_capacity(plan.tables.len());
    f.instruction(&Instruction::I32Const(1));
    for ti in &plan.tables {
        let hdr_l = st.alloc_temp_i32();
        let arr_l = st.alloc_temp_i32();
        let dlen_l = st.alloc_temp_i32();
        let read_val_l = ti.read_kind.map(|rk| {
            let loc = match rk {
                ScalarKind::Int => st.alloc_temp_i64(),
                ScalarKind::Float => st.alloc_temp_f64(),
            };
            (loc, rk)
        });
        f.instruction(&Instruction::LocalGet(st.var_local(ti.var)));
        f.instruction(&Instruction::I32WrapI64);
        f.instruction(&Instruction::LocalSet(tid_tmp));
        emit_load_table_hdr_ptr(f, st.ctx_local, tid_tmp, hdr_l);
        f.instruction(&Instruction::LocalGet(hdr_l));
        f.instruction(&Instruction::I32Load(mem_arg(JitTableFast::ARRAY_PTR_OFFSET, 2)));
        f.instruction(&Instruction::LocalSet(arr_l));
        f.instruction(&Instruction::LocalGet(hdr_l));
        f.instruction(&Instruction::I32Load(mem_arg(JitTableFast::ARRAY_DENSE_LEN_OFFSET, 2)));
        f.instruction(&Instruction::LocalSet(dlen_l));
        f.instruction(&Instruction::LocalGet(end_i32_l));
        f.instruction(&Instruction::LocalGet(hdr_l));
        f.instruction(&Instruction::I32Load(mem_arg(JitTableFast::ARRAY_LEN_OFFSET, 2)));
        f.instruction(&Instruction::I32LeU);
        f.instruction(&Instruction::I32And);
        if ti.written {
            f.instruction(&Instruction::LocalGet(hdr_l));
            f.instruction(&Instruction::I32Load(mem_arg(JitTableFast::FLAGS_OFFSET, 2)));
            f.instruction(&Instruction::LocalTee(flags_tmp));
            f.instruction(&Instruction::I32Const(TBL_FAST_WRITE_BLOCK_MASK as i32));
            f.instruction(&Instruction::I32And);
            f.instruction(&Instruction::I32Eqz);
            f.instruction(&Instruction::I32And);
            f.instruction(&Instruction::LocalGet(flags_tmp));
            f.instruction(&Instruction::I32Const(TBL_FLAG_DENSE_BORDER as i32));
            f.instruction(&Instruction::I32And);
            f.instruction(&Instruction::I32Const(0));
            f.instruction(&Instruction::I32Ne);
            f.instruction(&Instruction::I32And);
        }
        hoisted.push(WasmHoistedTable {
            var: ti.var,
            arr_ptr_l: arr_l,
            hdr_ptr_l: hdr_l,
            old_dlen_l: dlen_l,
            read_val_l,
            written: ti.written,
        });
    }
    hoisted
}

fn emit_wasm_deduct_fuel(f: &mut Function, st: &WasmFuncEmit<'_>, fuel_tmp_l: u32, rem_i: u32) {
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::LocalGet(fuel_tmp_l));
    f.instruction(&Instruction::LocalGet(rem_i));
    f.instruction(&Instruction::I64Sub);
    f.instruction(&Instruction::I64Const(1));
    f.instruction(&Instruction::I64Sub);
    if let Some(fl) = st.fuel_local {
        f.instruction(&Instruction::LocalTee(fl));
    }
    f.instruction(&Instruction::I64Store(mem_arg(JitMutatorContext::FUEL_OFFSET, 3)));
}

fn alloc_and_unbox_scalars(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    plan: &DenseTableLoopPlan,
) -> HashMap<u32, (u32, ScalarKind)> {
    let mut map = HashMap::new();
    for &(v, k) in &plan.live_in_vars {
        let vl = st.var_local(v);
        let loc = match k {
            ScalarKind::Int => {
                let l = st.alloc_temp_i64();
                emit_wasm_unbox_int48(f, vl);
                f.instruction(&Instruction::LocalSet(l));
                l
            }
            ScalarKind::Float => {
                let l = st.alloc_temp_f64();
                f.instruction(&Instruction::LocalGet(vl));
                f.instruction(&Instruction::F64ReinterpretI64);
                f.instruction(&Instruction::LocalSet(l));
                l
            }
        };
        map.insert(v, (loc, k));
    }
    for &(v, k) in &plan.assigned_vars {
        map.entry(v).or_insert_with(|| match k {
            ScalarKind::Int => {
                let l = st.alloc_temp_i64();
                f.instruction(&Instruction::I64Const(0));
                f.instruction(&Instruction::LocalSet(l));
                (l, k)
            }
            ScalarKind::Float => {
                let l = st.alloc_temp_f64();
                f.instruction(&Instruction::F64Const(0.0.into()));
                f.instruction(&Instruction::LocalSet(l));
                (l, k)
            }
        });
    }
    map
}

fn emit_wasm_dense_loop_and_exits(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    plan: &DenseTableLoopPlan,
    loop_var: u32,
    body: &[GeneralStmt],
    (scalar_locals, hoisted): (&HashMap<u32, (u32, ScalarKind)>, &[WasmHoistedTable]),
    (cur_i, rem_i, end_i64_l, end_i32_l, need_slow_l): (u32, u32, u32, u32, u32),
) -> Result<(), JitMutatorError> {
    let cur_idx0_l = st.alloc_temp_i32();
    let byte_off_l = st.alloc_temp_i32();
    let raw_tmp_l = st.alloc_temp_i64();
    let tmp_i64_a = st.alloc_temp_i64();
    let tmp_i64_b = st.alloc_temp_i64();
    f.instruction(&Instruction::I32Const(0));
    f.instruction(&Instruction::LocalSet(cur_idx0_l));

    f.instruction(&Instruction::Block(BlockType::Empty)); // fast_exit_blk (depth 2 inside loop)
    f.instruction(&Instruction::Block(BlockType::Empty)); // mid_bail_blk  (depth 1 inside loop)
    f.instruction(&Instruction::Loop(BlockType::Empty)); // loop_hdr      (depth 0 inside loop)

    f.instruction(&Instruction::LocalGet(cur_idx0_l));
    f.instruction(&Instruction::I32Const(3));
    f.instruction(&Instruction::I32Shl);
    f.instruction(&Instruction::LocalSet(byte_off_l));
    emit_preload_reads_or_mid_bail(f, hoisted, byte_off_l, raw_tmp_l);

    let lctx = WasmTableLoopCtx {
        loop_var,
        cur_idx0_l,
        byte_off_l,
        tmp_i64_a,
        tmp_i64_b,
        plan,
        scalar_locals,
        hoisted,
    };
    emit_wasm_dense_body(f, body, &lctx, raw_tmp_l)?;

    f.instruction(&Instruction::LocalGet(cur_idx0_l));
    f.instruction(&Instruction::I32Const(1));
    f.instruction(&Instruction::I32Add);
    f.instruction(&Instruction::LocalTee(cur_idx0_l));
    f.instruction(&Instruction::LocalGet(end_i32_l));
    f.instruction(&Instruction::I32LtU);
    f.instruction(&Instruction::BrIf(0));
    f.instruction(&Instruction::End); // end Loop

    // Normal completion: update `array_dense_len`, write back scalars + `loop_var`, skip slow loop.
    emit_update_wasm_dense_lens(f, hoisted, end_i32_l);
    emit_spill_assigned_scalars(f, st, plan, scalar_locals, raw_tmp_l);
    emit_box_int_guard(f, st, end_i64_l);
    st.emit_set_var(f, loop_var);
    f.instruction(&Instruction::I32Const(0));
    f.instruction(&Instruction::LocalSet(need_slow_l));
    f.instruction(&Instruction::Br(1)); // exit fast_exit_blk
    f.instruction(&Instruction::End); // end mid_bail_blk

    // Mid-bail handler: refund unused fuel, commit completed prefix if `cur_idx0 > 0`, resume slow.
    emit_wasm_mid_bail_recovery(
        f,
        st,
        plan,
        (scalar_locals, hoisted),
        (cur_idx0_l, end_i32_l, cur_i, rem_i, raw_tmp_l),
    );
    f.instruction(&Instruction::End); // end fast_exit_blk
    Ok(())
}

fn emit_preload_reads_or_mid_bail(
    f: &mut Function,
    hoisted: &[WasmHoistedTable],
    byte_off_l: u32,
    raw_tmp_l: u32,
) {
    for h in hoisted {
        let Some((dst_l, rk)) = h.read_val_l else {
            continue;
        };
        f.instruction(&Instruction::LocalGet(h.arr_ptr_l));
        f.instruction(&Instruction::LocalGet(byte_off_l));
        f.instruction(&Instruction::I32Add);
        f.instruction(&Instruction::I64Load(mem_arg(0, 3)));
        f.instruction(&Instruction::LocalTee(raw_tmp_l));
        match rk {
            ScalarKind::Float => {
                f.instruction(&Instruction::I64Const(NAN_TAG_START as i64));
                f.instruction(&Instruction::I64GeU);
                f.instruction(&Instruction::BrIf(1)); // mid_bail_blk
                f.instruction(&Instruction::LocalGet(raw_tmp_l));
                f.instruction(&Instruction::F64ReinterpretI64);
                f.instruction(&Instruction::LocalSet(dst_l));
            }
            ScalarKind::Int => {
                f.instruction(&Instruction::I64Const(48));
                f.instruction(&Instruction::I64ShrS);
                f.instruction(&Instruction::I64Const(INT48_TAG_HI_I64));
                f.instruction(&Instruction::I64Ne);
                f.instruction(&Instruction::BrIf(1)); // mid_bail_blk
                emit_wasm_unbox_int48(f, raw_tmp_l);
                f.instruction(&Instruction::LocalSet(dst_l));
            }
        }
    }
}

fn emit_wasm_mid_bail_recovery(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    plan: &DenseTableLoopPlan,
    (scalar_locals, hoisted): (&HashMap<u32, (u32, ScalarKind)>, &[WasmHoistedTable]),
    (cur_idx0_l, end_i32_l, cur_i, rem_i, raw_tmp_l): (u32, u32, u32, u32, u32),
) {
    f.instruction(&Instruction::LocalGet(cur_idx0_l));
    f.instruction(&Instruction::I32Const(1));
    f.instruction(&Instruction::I32Add);
    f.instruction(&Instruction::I64ExtendI32U);
    f.instruction(&Instruction::LocalSet(cur_i));

    f.instruction(&Instruction::LocalGet(end_i32_l));
    f.instruction(&Instruction::I32Const(1));
    f.instruction(&Instruction::I32Sub);
    f.instruction(&Instruction::LocalGet(cur_idx0_l));
    f.instruction(&Instruction::I32Sub);
    f.instruction(&Instruction::I64ExtendI32U);
    f.instruction(&Instruction::LocalSet(rem_i));

    // Refund `rem_i + 1` back to `ctx.fuel` and `st.fuel_local`.
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    if let Some(fl) = st.fuel_local {
        f.instruction(&Instruction::LocalGet(fl));
    } else {
        f.instruction(&Instruction::LocalGet(st.ctx_local));
        f.instruction(&Instruction::I64Load(mem_arg(JitMutatorContext::FUEL_OFFSET, 3)));
    }
    f.instruction(&Instruction::LocalGet(rem_i));
    f.instruction(&Instruction::I64Add);
    f.instruction(&Instruction::I64Const(1));
    f.instruction(&Instruction::I64Add);
    if let Some(fl) = st.fuel_local {
        f.instruction(&Instruction::LocalTee(fl));
    }
    f.instruction(&Instruction::I64Store(mem_arg(JitMutatorContext::FUEL_OFFSET, 3)));

    f.instruction(&Instruction::LocalGet(cur_idx0_l));
    f.instruction(&Instruction::If(BlockType::Empty));
    emit_update_wasm_dense_lens(f, hoisted, cur_idx0_l);
    emit_spill_assigned_scalars(f, st, plan, scalar_locals, raw_tmp_l);
    f.instruction(&Instruction::End);
}

fn emit_update_wasm_dense_lens(f: &mut Function, hoisted: &[WasmHoistedTable], written_end_l: u32) {
    for h in hoisted {
        if h.written {
            f.instruction(&Instruction::LocalGet(h.hdr_ptr_l));
            f.instruction(&Instruction::LocalGet(written_end_l));
            f.instruction(&Instruction::LocalGet(h.old_dlen_l));
            f.instruction(&Instruction::LocalGet(written_end_l));
            f.instruction(&Instruction::LocalGet(h.old_dlen_l));
            f.instruction(&Instruction::I32GtU);
            f.instruction(&Instruction::Select);
            f.instruction(&Instruction::I32Store(mem_arg(JitTableFast::ARRAY_DENSE_LEN_OFFSET, 2)));
        }
    }
}

pub(super) fn emit_wasm_box_f64_on_stack(f: &mut Function, raw_tmp_l: u32) {
    f.instruction(&Instruction::I64ReinterpretF64);
    f.instruction(&Instruction::LocalSet(raw_tmp_l));
    f.instruction(&Instruction::I64Const(CANON_NAN_BITS as i64));
    f.instruction(&Instruction::LocalGet(raw_tmp_l));
    f.instruction(&Instruction::LocalGet(raw_tmp_l));
    f.instruction(&Instruction::I64Const(NAN_PAYLOAD_ABS_MASK as i64));
    f.instruction(&Instruction::I64And);
    f.instruction(&Instruction::I64Const(NAN_ABS_TAG_START as i64));
    f.instruction(&Instruction::I64GeU);
    f.instruction(&Instruction::Select);
}

fn emit_spill_assigned_scalars(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    plan: &DenseTableLoopPlan,
    scalar_locals: &HashMap<u32, (u32, ScalarKind)>,
    raw_tmp_l: u32,
) {
    for &(v, k) in &plan.assigned_vars {
        let loc = scalar_locals[&v].0;
        match k {
            ScalarKind::Int => {
                emit_box_int_guard(f, st, loc);
                st.emit_set_var(f, v);
            }
            ScalarKind::Float => {
                f.instruction(&Instruction::LocalGet(loc));
                emit_wasm_box_f64_on_stack(f, raw_tmp_l);
                st.emit_set_var(f, v);
            }
        }
    }
}

fn emit_wasm_dense_body(
    f: &mut Function,
    body: &[GeneralStmt],
    lctx: &WasmTableLoopCtx<'_>,
    raw_tmp_l: u32,
) -> Result<(), JitMutatorError> {
    for (idx, s) in body.iter().enumerate() {
        if s.is_meta() {
            continue;
        }
        match s {
            GeneralStmt::AssignVar { var, expr } => {
                let (dst_l, kind) = lctx.scalar_locals[var];
                if let Some(&(_, _, d)) =
                    lctx.plan.bounded_mods.iter().find(|&&(mi, _, _)| mi == idx)
                {
                    if let GeneralExpr::Binary { op: LuaTok::Percent, lhs, .. } = expr {
                        let _ = emit_wasm_dense_expr(f, lhs, lctx)?;
                        f.instruction(&Instruction::LocalTee(raw_tmp_l));
                        f.instruction(&Instruction::I64Const(d));
                        f.instruction(&Instruction::I64Sub);
                        f.instruction(&Instruction::LocalGet(raw_tmp_l));
                        f.instruction(&Instruction::LocalGet(raw_tmp_l));
                        f.instruction(&Instruction::I64Const(d));
                        f.instruction(&Instruction::I64GeS);
                        f.instruction(&Instruction::Select);
                        f.instruction(&Instruction::LocalSet(dst_l));
                        continue;
                    }
                }
                let ek = emit_wasm_dense_expr(f, expr, lctx)?;
                if kind == ScalarKind::Float && ek == ScalarKind::Int {
                    f.instruction(&Instruction::F64ConvertI64S);
                }
                f.instruction(&Instruction::LocalSet(dst_l));
            }
            GeneralStmt::TableSet { table: GeneralExpr::Var(tv), val, .. } => {
                let h = lctx.hoisted.iter().find(|h| h.var == *tv).ok_or_else(|| {
                    JitMutatorError::CodegenError(String::from("missing Wasm hoisted table"))
                })?;
                f.instruction(&Instruction::LocalGet(h.arr_ptr_l));
                f.instruction(&Instruction::LocalGet(lctx.byte_off_l));
                f.instruction(&Instruction::I32Add);
                let ek = emit_wasm_dense_expr(f, val, lctx)?;
                match ek {
                    ScalarKind::Float => emit_wasm_box_f64_on_stack(f, raw_tmp_l),
                    ScalarKind::Int => {
                        f.instruction(&Instruction::I64Const(INT48_PREFIX_VAL as i64));
                        f.instruction(&Instruction::I64Or);
                    }
                }
                f.instruction(&Instruction::I64Store(mem_arg(0, 3)));
            }
            _ => {}
        }
    }
    Ok(())
}

fn dense_expr_kind(expr: &GeneralExpr, lctx: &WasmTableLoopCtx<'_>) -> ScalarKind {
    match expr {
        GeneralExpr::FloatBits(_) => ScalarKind::Float,
        GeneralExpr::SingleVal(inner) | GeneralExpr::Unary { op: LuaTok::Minus, expr: inner } => {
            dense_expr_kind(inner, lctx)
        }
        GeneralExpr::Var(v) if *v != lctx.loop_var => {
            lctx.scalar_locals.get(v).map_or(ScalarKind::Int, |&(_, k)| k)
        }
        GeneralExpr::TableGet { table, .. } => match &**table {
            GeneralExpr::Var(tv) => lctx
                .hoisted
                .iter()
                .find(|h| h.var == *tv)
                .and_then(|h| h.read_val_l)
                .map_or(ScalarKind::Int, |(_, rk)| rk),
            _ => ScalarKind::Int,
        },
        GeneralExpr::Binary { op: LuaTok::Slash, .. } => ScalarKind::Float,
        GeneralExpr::Binary { op: LuaTok::Plus | LuaTok::Minus | LuaTok::Star, lhs, rhs } => {
            if dense_expr_kind(lhs, lctx) == ScalarKind::Float
                || dense_expr_kind(rhs, lctx) == ScalarKind::Float
            {
                ScalarKind::Float
            } else {
                ScalarKind::Int
            }
        }
        _ => ScalarKind::Int,
    }
}

fn emit_wasm_dense_expr(
    f: &mut Function,
    expr: &GeneralExpr,
    lctx: &WasmTableLoopCtx<'_>,
) -> Result<ScalarKind, JitMutatorError> {
    match expr {
        GeneralExpr::Int(i) => {
            f.instruction(&Instruction::I64Const(*i));
            Ok(ScalarKind::Int)
        }
        GeneralExpr::FloatBits(bits) => {
            let canon = f64::from_bits(encode_f64(f64::from_bits(*bits)));
            f.instruction(&Instruction::F64Const(canon.into()));
            Ok(ScalarKind::Float)
        }
        GeneralExpr::SingleVal(inner) => emit_wasm_dense_expr(f, inner, lctx),
        GeneralExpr::Var(v) if *v == lctx.loop_var => {
            f.instruction(&Instruction::LocalGet(lctx.cur_idx0_l));
            f.instruction(&Instruction::I32Const(1));
            f.instruction(&Instruction::I32Add);
            f.instruction(&Instruction::I64ExtendI32U);
            Ok(ScalarKind::Int)
        }
        GeneralExpr::Var(v) => {
            let (loc, k) = lctx.scalar_locals[v];
            f.instruction(&Instruction::LocalGet(loc));
            Ok(k)
        }
        GeneralExpr::TableGet { table, .. } => {
            let GeneralExpr::Var(tv) = &**table else {
                return Err(JitMutatorError::CodegenError(String::from("non-var Wasm table")));
            };
            let (loc, rk) =
                lctx.hoisted.iter().find(|h| h.var == *tv).and_then(|h| h.read_val_l).ok_or_else(
                    || JitMutatorError::CodegenError(String::from("missing preloaded Wasm table")),
                )?;
            f.instruction(&Instruction::LocalGet(loc));
            Ok(rk)
        }
        GeneralExpr::Unary { op: LuaTok::Minus, expr: inner } => {
            if dense_expr_kind(inner, lctx) == ScalarKind::Float {
                let _ = emit_wasm_dense_expr(f, inner, lctx)?;
                f.instruction(&Instruction::F64Neg);
                Ok(ScalarKind::Float)
            } else {
                f.instruction(&Instruction::I64Const(0));
                let _ = emit_wasm_dense_expr(f, inner, lctx)?;
                f.instruction(&Instruction::I64Sub);
                Ok(ScalarKind::Int)
            }
        }
        GeneralExpr::Unary { op: LuaTok::Tilde, expr: inner } => {
            let _ = emit_wasm_dense_expr(f, inner, lctx)?;
            f.instruction(&Instruction::I64Const(-1));
            f.instruction(&Instruction::I64Xor);
            Ok(ScalarKind::Int)
        }
        GeneralExpr::Binary { op, lhs, rhs } => emit_wasm_dense_binary(f, op, lhs, rhs, lctx),
        _ => Err(JitMutatorError::CodegenError(String::from(
            "unexpected expr in Wasm dense table loop",
        ))),
    }
}

fn emit_wasm_dense_binary(
    f: &mut Function,
    op: &LuaTok,
    lhs: &GeneralExpr,
    rhs: &GeneralExpr,
    lctx: &WasmTableLoopCtx<'_>,
) -> Result<ScalarKind, JitMutatorError> {
    if matches!(op, LuaTok::FloorDiv | LuaTok::Percent) {
        let _ = emit_wasm_dense_expr(f, lhs, lctx)?;
        let GeneralExpr::Int(d) = *rhs else {
            return Err(JitMutatorError::CodegenError(String::from("non-const Wasm divmod")));
        };
        emit_wasm_i64_divmod(f, d, *op == LuaTok::Percent, lctx.tmp_i64_a, lctx.tmp_i64_b);
        return Ok(ScalarKind::Int);
    }
    let want_float = *op == LuaTok::Slash
        || dense_expr_kind(lhs, lctx) == ScalarKind::Float
        || dense_expr_kind(rhs, lctx) == ScalarKind::Float;
    if want_float {
        let lk = emit_wasm_dense_expr(f, lhs, lctx)?;
        if lk == ScalarKind::Int {
            f.instruction(&Instruction::F64ConvertI64S);
        }
        let rk = emit_wasm_dense_expr(f, rhs, lctx)?;
        if rk == ScalarKind::Int {
            f.instruction(&Instruction::F64ConvertI64S);
        }
        emit_wasm_f64_binop(f, op)?;
        return Ok(ScalarKind::Float);
    }
    let _ = emit_wasm_dense_expr(f, lhs, lctx)?;
    let _ = emit_wasm_dense_expr(f, rhs, lctx)?;
    match op {
        LuaTok::Plus => f.instruction(&Instruction::I64Add),
        LuaTok::Minus => f.instruction(&Instruction::I64Sub),
        LuaTok::Star => f.instruction(&Instruction::I64Mul),
        LuaTok::Amp => f.instruction(&Instruction::I64And),
        LuaTok::Pipe => f.instruction(&Instruction::I64Or),
        LuaTok::Tilde => f.instruction(&Instruction::I64Xor),
        LuaTok::Shl => {
            emit_wasm_i64_shift(f, true, lctx.tmp_i64_a, lctx.tmp_i64_b);
            return Ok(ScalarKind::Int);
        }
        LuaTok::Shr => {
            emit_wasm_i64_shift(f, false, lctx.tmp_i64_a, lctx.tmp_i64_b);
            return Ok(ScalarKind::Int);
        }
        _ => {
            return Err(JitMutatorError::CodegenError(String::from(
                "unexpected binop in Wasm dense table loop",
            )));
        }
    };
    Ok(ScalarKind::Int)
}

fn emit_wasm_f64_binop(f: &mut Function, op: &LuaTok) -> Result<(), JitMutatorError> {
    match op {
        LuaTok::Plus => f.instruction(&Instruction::F64Add),
        LuaTok::Minus => f.instruction(&Instruction::F64Sub),
        LuaTok::Star => f.instruction(&Instruction::F64Mul),
        LuaTok::Slash => f.instruction(&Instruction::F64Div),
        _ => {
            return Err(JitMutatorError::CodegenError(String::from(
                "unexpected float binop in Wasm dense table loop",
            )));
        }
    };
    Ok(())
}
