//! Tier-B Lua 5.4 WebAssembly 2.0 statement & control-flow emitter
//! (`cit_lua::mutator_jit::general::wasm_codegen::stmts`).
//!
//! Emits direct structured Wasm `if`/`loop`/`block`/`br`/`br_if` for standard functions and a
//! flat CFG `br_table` state-machine dispatcher for functions using Lua 5.4 `goto` / `::label::`.

use cit::wasm::wasm_encoder::{BlockType, Function, Instruction, ValType};

use super::expr::{
    emit_box_int_guard, emit_check_abort, emit_clear_multi_rets, emit_expr, emit_is_truthy,
    emit_push_call_args, emit_zero_multi_rets, is_multi_val_expr, mem_arg,
};
use super::helpers::WasmGenHelper;
use super::WasmFuncEmit;
use crate::jit::mutator_jit::general::fast_types::{
    JitTableFast, TABLE_TAG_HI, TBL_FAST_WRITE_BLOCK_MASK,
};
use crate::jit::mutator_jit::general::{
    encode_inline_int, GeneralAssignTarget, GeneralExpr, GeneralForInKind, GeneralStmt, DYN_NIL,
};
use crate::jit::mutator_jit::{
    JitMutatorContext, JitMutatorError, JIT_STATUS_MUTATED, JIT_STATUS_SKIPPED, JIT_STATUS_TIMEOUT,
};

/// Emits inline loop-backedge fuel decrement (`fuel -= 1; if fuel <= 0 { timeout }`), using the
/// register-cached `st.fuel_local` when inside a pure scalar loop to avoid linear-memory traffic.
pub(super) fn emit_loop_fuel_check(f: &mut Function, st: &mut WasmFuncEmit<'_>) {
    if let Some(fl) = st.fuel_local {
        f.instruction(&Instruction::LocalGet(fl));
        f.instruction(&Instruction::I64Const(1));
        f.instruction(&Instruction::I64Sub);
        f.instruction(&Instruction::LocalTee(fl));
        f.instruction(&Instruction::I64Const(0));
        f.instruction(&Instruction::I64LeS);
    } else {
        let fuel_tmp = st.alloc_temp_i64();
        f.instruction(&Instruction::LocalGet(st.ctx_local));
        f.instruction(&Instruction::I64Load(mem_arg(JitMutatorContext::FUEL_OFFSET, 3)));
        f.instruction(&Instruction::I64Const(1));
        f.instruction(&Instruction::I64Sub);
        f.instruction(&Instruction::LocalTee(fuel_tmp));
        f.instruction(&Instruction::LocalGet(st.ctx_local));
        f.instruction(&Instruction::LocalGet(fuel_tmp));
        f.instruction(&Instruction::I64Store(mem_arg(JitMutatorContext::FUEL_OFFSET, 3)));
        f.instruction(&Instruction::I64Const(0));
        f.instruction(&Instruction::I64LeS);
    }
    f.instruction(&Instruction::If(BlockType::Empty));
    if let Some(fl) = st.fuel_local {
        f.instruction(&Instruction::I64Const(0));
        f.instruction(&Instruction::LocalSet(fl));
    }
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I64Const(0));
    f.instruction(&Instruction::I64Store(mem_arg(JitMutatorContext::FUEL_OFFSET, 3)));
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I64Const(JIT_STATUS_TIMEOUT as i64));
    f.instruction(&Instruction::I64Store(mem_arg(JitMutatorContext::STATUS_OFFSET, 3)));
    if st.is_main {
        st.emit_epilogue_unwind(f);
        f.instruction(&Instruction::I64Const(JIT_STATUS_TIMEOUT as i64));
        f.instruction(&Instruction::Return);
    } else {
        st.emit_epilogue_unwind(f);
        f.instruction(&Instruction::I64Const(DYN_NIL as i64));
        f.instruction(&Instruction::Return);
    }
    f.instruction(&Instruction::End);
}

fn expr_is_pure_for_fuel(expr: &GeneralExpr) -> bool {
    match expr {
        GeneralExpr::Nil
        | GeneralExpr::Bool(_)
        | GeneralExpr::Int(_)
        | GeneralExpr::FloatBits(_)
        | GeneralExpr::ConstStr(_)
        | GeneralExpr::Var(_)
        | GeneralExpr::GetMaxSize => true,
        GeneralExpr::SingleVal(inner) | GeneralExpr::Unary { expr: inner, .. } => {
            expr_is_pure_for_fuel(inner)
        }
        GeneralExpr::Binary { lhs, rhs, .. } => {
            expr_is_pure_for_fuel(lhs) && expr_is_pure_for_fuel(rhs)
        }
        _ => false,
    }
}

fn stmts_are_pure_for_fuel(stmts: &[GeneralStmt]) -> bool {
    stmts.iter().all(|s| match s {
        GeneralStmt::AssignVar { expr, .. } | GeneralStmt::ExprStmt(expr) => {
            expr_is_pure_for_fuel(expr)
        }
        GeneralStmt::If { cond, then_body, else_body } => {
            expr_is_pure_for_fuel(cond)
                && stmts_are_pure_for_fuel(then_body)
                && stmts_are_pure_for_fuel(else_body)
        }
        GeneralStmt::While { cond, body } | GeneralStmt::RepeatUntil { body, cond } => {
            expr_is_pure_for_fuel(cond) && stmts_are_pure_for_fuel(body)
        }
        GeneralStmt::ForRange { start, end, step, body, .. } => {
            expr_is_pure_for_fuel(start)
                && expr_is_pure_for_fuel(end)
                && expr_is_pure_for_fuel(step)
                && stmts_are_pure_for_fuel(body)
        }
        GeneralStmt::Break
        | GeneralStmt::SetLine(_)
        | GeneralStmt::SetDiag(_)
        | GeneralStmt::ClearVar(_) => true,
        GeneralStmt::Return(exprs) => exprs.iter().all(expr_is_pure_for_fuel),
        _ => false,
    })
}

fn begin_cached_fuel(f: &mut Function, st: &mut WasmFuncEmit<'_>, eligible: bool) -> bool {
    if !eligible || st.fuel_local.is_some() {
        return false;
    }
    let fl = st.alloc_temp_i64();
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I64Load(mem_arg(JitMutatorContext::FUEL_OFFSET, 3)));
    f.instruction(&Instruction::LocalSet(fl));
    st.fuel_local = Some(fl);
    true
}

fn end_cached_fuel(f: &mut Function, st: &mut WasmFuncEmit<'_>, owned: bool) {
    if owned {
        st.sync_cached_fuel(f);
        st.fuel_local = None;
    }
}

/// Emits a structured list of [`GeneralStmt`]s (for functions with `num_labels == 0`).
pub(super) fn emit_stmts(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    stmts: &[GeneralStmt],
) -> Result<(), JitMutatorError> {
    for stmt in stmts {
        emit_stmt(f, st, stmt)?;
    }
    Ok(())
}

#[inline]
fn emit_set_line(f: &mut Function, st: &mut WasmFuncEmit<'_>, line: u32) {
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I32Const(line as i32));
    f.instruction(&Instruction::I32Store(mem_arg(JitMutatorContext::CURRENT_LINE_OFFSET, 2)));
    if !st.is_main {
        let mask_bits = i32::from(
            super::super::runtime_builtins::debug_hooks::HOOK_MASK_LINE
                | super::super::runtime_builtins::debug_hooks::HOOK_MASK_COUNT,
        );
        f.instruction(&Instruction::LocalGet(st.ctx_local));
        f.instruction(&Instruction::I32Load8U(mem_arg(JitMutatorContext::HOOK_MASK_OFFSET, 0)));
        f.instruction(&Instruction::I32Const(mask_bits));
        f.instruction(&Instruction::I32And);
        f.instruction(&Instruction::If(BlockType::Empty));
        st.block_depth += 1;
        st.sync_cached_fuel(f);
        f.instruction(&Instruction::LocalGet(st.ctx_local));
        f.instruction(&Instruction::I64Const(i64::from(line)));
        f.instruction(&Instruction::Call(st.helper(WasmGenHelper::LineHook)));
        st.reload_cached_fuel(f);
        emit_check_abort(f, st);
        st.block_depth -= 1;
        f.instruction(&Instruction::End);
    }
}

#[inline]
fn emit_set_diag(f: &mut Function, st: &WasmFuncEmit<'_>, hint: u64) {
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I64Const(hint as i64));
    f.instruction(&Instruction::I64Store(mem_arg(JitMutatorContext::DIAG_HINT_OFFSET, 3)));
}

fn emit_assign_upval(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    upval: u32,
    expr: &GeneralExpr,
) -> Result<(), JitMutatorError> {
    let v_tmp = st.alloc_temp_i64();
    let remap_ptr = st.alloc_temp_i32();
    let upvals_ptr = st.alloc_temp_i32();
    emit_expr(f, st, expr)?;
    f.instruction(&Instruction::LocalSet(v_tmp));
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I32Load(mem_arg(JitMutatorContext::UPVAL_REMAP_PTR_OFFSET, 2)));
    f.instruction(&Instruction::LocalTee(remap_ptr));
    f.instruction(&Instruction::I32Const(0));
    f.instruction(&Instruction::I32Ne);
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I32Load(mem_arg(JitMutatorContext::UPVALUES_PTR_OFFSET, 2)));
    f.instruction(&Instruction::LocalTee(upvals_ptr));
    f.instruction(&Instruction::I32Const(0));
    f.instruction(&Instruction::I32Ne);
    f.instruction(&Instruction::I32And);
    f.instruction(&Instruction::If(BlockType::Empty));
    f.instruction(&Instruction::LocalGet(upvals_ptr));
    f.instruction(&Instruction::LocalGet(remap_ptr));
    f.instruction(&Instruction::I32Load(mem_arg((upval as i32).saturating_mul(4), 2)));
    f.instruction(&Instruction::I32Const(3));
    f.instruction(&Instruction::I32Shl);
    f.instruction(&Instruction::I32Add);
    f.instruction(&Instruction::LocalGet(v_tmp));
    f.instruction(&Instruction::I64Store(mem_arg(0, 3)));
    f.instruction(&Instruction::Else);
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I64Const(i64::from(upval)));
    f.instruction(&Instruction::LocalGet(v_tmp));
    f.instruction(&Instruction::Call(st.helper(WasmGenHelper::UpvalSet)));
    f.instruction(&Instruction::End);
    Ok(())
}

pub(super) fn emit_stmt(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    stmt: &GeneralStmt,
) -> Result<(), JitMutatorError> {
    match stmt {
        GeneralStmt::AssignVar { var, expr } => {
            emit_expr(f, st, expr)?;
            st.emit_set_var(f, *var);
        }
        GeneralStmt::AssignUpval { upval, expr } => emit_assign_upval(f, st, *upval, expr)?,
        GeneralStmt::AssignBuf { expr } => {
            let v_tmp = st.alloc_temp_i64();
            emit_expr(f, st, expr)?;
            f.instruction(&Instruction::LocalSet(v_tmp));
            f.instruction(&Instruction::LocalGet(st.ctx_local));
            f.instruction(&Instruction::LocalGet(v_tmp));
            f.instruction(&Instruction::Call(st.helper(WasmGenHelper::SetBuf)));
            emit_check_abort(f, st);
        }
        GeneralStmt::TableSet { table, key, val } => emit_table_set(f, st, table, key, val)?,
        GeneralStmt::MultiAssignCall { call, targets } => {
            emit_multi_assign_call(f, st, call, targets)?;
        }
        GeneralStmt::ExprStmt(expr) => {
            emit_expr(f, st, expr)?;
            f.instruction(&Instruction::Drop);
        }
        GeneralStmt::If { cond, then_body, else_body } => {
            emit_if_stmt(f, st, cond, then_body, else_body)?;
        }
        GeneralStmt::While { cond, body } => emit_while_stmt(f, st, cond, body)?,
        GeneralStmt::RepeatUntil { body, cond } => emit_repeat_until_stmt(f, st, body, cond)?,
        GeneralStmt::ForRange { loop_var, start, end, step, body } => {
            emit_for_range(f, st, *loop_var, (start, end, step), body)?;
        }
        GeneralStmt::ForIn { key_var, val_vars, closer_var, iter_kind, iter_arg, body } => {
            emit_for_in(f, st, (*key_var, val_vars, *closer_var), *iter_kind, iter_arg, body)?;
        }
        GeneralStmt::AllocUpvalCell(uv) => {
            f.instruction(&Instruction::LocalGet(st.ctx_local));
            f.instruction(&Instruction::I64Const(i64::from(*uv)));
            f.instruction(&Instruction::Call(st.helper(WasmGenHelper::AllocLocalUpval)));
            emit_check_abort(f, st);
        }
        GeneralStmt::CloseVar(var) => {
            let slot = st.var_local(*var);
            f.instruction(&Instruction::LocalGet(st.ctx_local));
            f.instruction(&Instruction::LocalGet(slot));
            f.instruction(&Instruction::I64Const(DYN_NIL as i64));
            f.instruction(&Instruction::I64Const(DYN_NIL as i64));
            st.emit_set_var(f, *var);
            f.instruction(&Instruction::Call(st.helper(WasmGenHelper::CloseVar)));
            emit_check_abort(f, st);
        }
        GeneralStmt::ClearVar(var) => {
            f.instruction(&Instruction::I64Const(DYN_NIL as i64));
            st.emit_set_var(f, *var);
        }
        GeneralStmt::SetLine(line) => emit_set_line(f, st, *line),
        GeneralStmt::SetDiag(hint) => emit_set_diag(f, st, *hint),
        GeneralStmt::Break => {
            if let Some(&target_depth) = st.break_depths.last() {
                let rel = st.block_depth.saturating_sub(target_depth + 1);
                f.instruction(&Instruction::Br(rel));
            }
        }
        GeneralStmt::IfPreambleNotHydrated(body) => {
            f.instruction(&Instruction::LocalGet(st.ctx_local));
            f.instruction(&Instruction::I32Load8U(mem_arg(
                JitMutatorContext::PREAMBLE_HYDRATED_OFFSET,
                0,
            )));
            f.instruction(&Instruction::I32Eqz);
            f.instruction(&Instruction::If(BlockType::Empty));
            st.block_depth += 1;
            emit_stmts(f, st, body)?;
            f.instruction(&Instruction::LocalGet(st.ctx_local));
            f.instruction(&Instruction::Call(st.helper(WasmGenHelper::FinishPreambleInit)));
            emit_check_abort(f, st);
            st.block_depth -= 1;
            f.instruction(&Instruction::End);
        }
        GeneralStmt::Return(exprs) => emit_return(f, st, exprs)?,
        GeneralStmt::TailCall { callee, args } => emit_tail_call(f, st, callee, args)?,
        GeneralStmt::Goto(_) | GeneralStmt::Label(_) => {
            return Err(JitMutatorError::CodegenError(String::from(
                "goto/label must be emitted via CFG dispatcher",
            )));
        }
    }
    Ok(())
}

#[inline]
fn wasm_expr_is_rooted_local(expr: &GeneralExpr) -> bool {
    match expr {
        GeneralExpr::Var(_)
        | GeneralExpr::Nil
        | GeneralExpr::Bool(_)
        | GeneralExpr::FloatBits(_)
        | GeneralExpr::ConstStr(_)
        | GeneralExpr::GetMaxSize => true,
        GeneralExpr::Int(i) => super::super::fits_inline_int(*i),
        GeneralExpr::SingleVal(inner) => wasm_expr_is_rooted_local(inner),
        _ => false,
    }
}

fn emit_table_set(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    table: &GeneralExpr,
    key: &GeneralExpr,
    val: &GeneralExpr,
) -> Result<(), JitMutatorError> {
    if matches!(table, GeneralExpr::GetBuf) {
        let k_tmp = st.alloc_temp_i64();
        let v_tmp = st.alloc_temp_i64();
        emit_expr(f, st, key)?;
        f.instruction(&Instruction::LocalSet(k_tmp));
        let v_gc = super::wasm_expr_may_gc(val);
        if v_gc {
            st.emit_temp_root_push_local(f, k_tmp);
        }
        emit_expr(f, st, val)?;
        f.instruction(&Instruction::LocalSet(v_tmp));
        if v_gc {
            st.emit_temp_root_pop(f, 1);
        }
        st.sync_cached_fuel(f);
        f.instruction(&Instruction::LocalGet(st.ctx_local));
        f.instruction(&Instruction::LocalGet(k_tmp));
        f.instruction(&Instruction::LocalGet(v_tmp));
        f.instruction(&Instruction::Call(st.helper(WasmGenHelper::BufSetByte)));
        st.reload_cached_fuel(f);
        emit_check_abort(f, st);
        return Ok(());
    }
    let t_tmp = st.alloc_temp_i64();
    let k_tmp = st.alloc_temp_i64();
    let v_tmp = st.alloc_temp_i64();
    emit_expr(f, st, table)?;
    f.instruction(&Instruction::LocalSet(t_tmp));
    let kv_gc = super::wasm_expr_may_gc(key) || super::wasm_expr_may_gc(val);
    let t_rooted = st.gc_root_base_local.is_some() && wasm_expr_is_rooted_local(table);
    let t_flag =
        if kv_gc && !t_rooted { st.emit_temp_root_push_if_heap(f, t_tmp, false) } else { None };
    emit_expr(f, st, key)?;
    f.instruction(&Instruction::LocalSet(k_tmp));
    let v_gc = super::wasm_expr_may_gc(val);
    let k_rooted = st.gc_root_base_local.is_some() && wasm_expr_is_rooted_local(key);
    let k_flag =
        if v_gc && !k_rooted { st.emit_temp_root_push_if_heap(f, k_tmp, false) } else { None };
    emit_expr(f, st, val)?;
    f.instruction(&Instruction::LocalSet(v_tmp));
    st.emit_temp_root_pop_if(f, k_flag);
    st.emit_temp_root_pop_if(f, t_flag);
    if matches!(val, GeneralExpr::Nil) {
        st.sync_cached_fuel(f);
        f.instruction(&Instruction::LocalGet(st.ctx_local));
        f.instruction(&Instruction::LocalGet(t_tmp));
        f.instruction(&Instruction::LocalGet(k_tmp));
        f.instruction(&Instruction::LocalGet(v_tmp));
        f.instruction(&Instruction::Call(st.helper(WasmGenHelper::TableSet)));
        st.reload_cached_fuel(f);
        emit_check_abort(f, st);
        return Ok(());
    }
    emit_inline_or_host_table_set(f, st, t_tmp, k_tmp, v_tmp);
    Ok(())
}

fn emit_wasm_table_array_store(f: &mut Function, hdr: u32, idx_i32: u32, v_tmp: u32) {
    f.instruction(&Instruction::LocalGet(hdr));
    f.instruction(&Instruction::I32Load(mem_arg(JitTableFast::ARRAY_PTR_OFFSET, 2)));
    f.instruction(&Instruction::LocalGet(idx_i32));
    f.instruction(&Instruction::I32Const(3));
    f.instruction(&Instruction::I32Shl);
    f.instruction(&Instruction::I32Add);
    f.instruction(&Instruction::LocalGet(v_tmp));
    f.instruction(&Instruction::I64Store(mem_arg(0, 3)));
    f.instruction(&Instruction::Br(3));
}

fn emit_wasm_table_set_in_array(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    hdr: u32,
    flags_l: u32,
    idx0: u32,
    v_tmp: u32,
) {
    use crate::jit::mutator_jit::general::fast_types::{
        TBL_FLAG_DENSE_BORDER, TBL_FLAG_HAS_SPARSE_TAIL,
    };
    let (idx_i32, dlen_l) = (st.alloc_temp_i32(), st.alloc_temp_i32());
    f.instruction(&Instruction::LocalGet(idx0));
    f.instruction(&Instruction::I32WrapI64);
    f.instruction(&Instruction::LocalTee(idx_i32));
    f.instruction(&Instruction::LocalGet(hdr));
    f.instruction(&Instruction::I32Load(mem_arg(JitTableFast::ARRAY_DENSE_LEN_OFFSET, 2)));
    f.instruction(&Instruction::LocalTee(dlen_l));
    f.instruction(&Instruction::I32LtU);
    f.instruction(&Instruction::If(BlockType::Empty));
    emit_wasm_table_array_store(f, hdr, idx_i32, v_tmp);
    f.instruction(&Instruction::End);

    f.instruction(&Instruction::LocalGet(idx_i32));
    f.instruction(&Instruction::LocalGet(dlen_l));
    f.instruction(&Instruction::I32Eq);
    f.instruction(&Instruction::LocalGet(flags_l));
    f.instruction(&Instruction::I32Const(TBL_FLAG_DENSE_BORDER as i32));
    f.instruction(&Instruction::I32And);
    f.instruction(&Instruction::I32Const(0));
    f.instruction(&Instruction::I32Ne);
    f.instruction(&Instruction::I32And);
    f.instruction(&Instruction::If(BlockType::Empty));
    f.instruction(&Instruction::LocalGet(hdr));
    f.instruction(&Instruction::LocalGet(dlen_l));
    f.instruction(&Instruction::I32Const(1));
    f.instruction(&Instruction::I32Add);
    f.instruction(&Instruction::I32Store(mem_arg(JitTableFast::ARRAY_DENSE_LEN_OFFSET, 2)));
    emit_wasm_table_array_store(f, hdr, idx_i32, v_tmp);
    f.instruction(&Instruction::End);

    // Sparse-hole write beyond `array_dense_len` when `has_sparse_tail` is already recorded.
    f.instruction(&Instruction::LocalGet(idx_i32));
    f.instruction(&Instruction::LocalGet(dlen_l));
    f.instruction(&Instruction::I32GtU);
    f.instruction(&Instruction::LocalGet(flags_l));
    f.instruction(&Instruction::I32Const(TBL_FLAG_HAS_SPARSE_TAIL as i32));
    f.instruction(&Instruction::I32And);
    f.instruction(&Instruction::I32Const(0));
    f.instruction(&Instruction::I32Ne);
    f.instruction(&Instruction::I32And);
    f.instruction(&Instruction::If(BlockType::Empty));
    emit_wasm_table_array_store(f, hdr, idx_i32, v_tmp);
    f.instruction(&Instruction::End);
}

/// Multi-table inline array write for non-nil `t[k] = v` within `1..=array_len` (dense overwrite,
/// sequential append, and sparse hole write), guarding `TBL_FAST_WRITE_BLOCK_MASK`.
fn emit_inline_or_host_table_set(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    t_tmp: u32,
    k_tmp: u32,
    v_tmp: u32,
) {
    let idx0 = st.alloc_temp_i64();
    let (tid, tbase, hdr, flags_l) =
        (st.alloc_temp_i32(), st.alloc_temp_i32(), st.alloc_temp_i32(), st.alloc_temp_i32());

    f.instruction(&Instruction::Block(BlockType::Empty));
    f.instruction(&Instruction::LocalGet(k_tmp));
    f.instruction(&Instruction::I64Const(encode_inline_int(1) as i64));
    f.instruction(&Instruction::I64Sub);
    f.instruction(&Instruction::LocalSet(idx0));

    f.instruction(&Instruction::LocalGet(t_tmp));
    f.instruction(&Instruction::I64Const(32));
    f.instruction(&Instruction::I64ShrU);
    f.instruction(&Instruction::I64Const(TABLE_TAG_HI));
    f.instruction(&Instruction::I64Eq);

    f.instruction(&Instruction::LocalGet(v_tmp));
    f.instruction(&Instruction::I64Const(DYN_NIL as i64));
    f.instruction(&Instruction::I64Ne);
    f.instruction(&Instruction::I32And);

    f.instruction(&Instruction::LocalGet(t_tmp));
    f.instruction(&Instruction::I32WrapI64);
    f.instruction(&Instruction::LocalTee(tid));
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I32Load(mem_arg(JitMutatorContext::TABLES_LEN_OFFSET, 2)));
    f.instruction(&Instruction::I32LtU);
    f.instruction(&Instruction::I32And);

    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I32Load(mem_arg(JitMutatorContext::TABLES_PTR_OFFSET, 2)));
    f.instruction(&Instruction::LocalTee(tbase));
    f.instruction(&Instruction::I32Const(0));
    f.instruction(&Instruction::I32Ne);
    f.instruction(&Instruction::I32And);

    f.instruction(&Instruction::If(BlockType::Empty));
    f.instruction(&Instruction::LocalGet(tbase));
    f.instruction(&Instruction::LocalGet(tid));
    f.instruction(&Instruction::I32Const(JitTableFast::SIZE_SHIFT as i32));
    f.instruction(&Instruction::I32Shl);
    f.instruction(&Instruction::I32Add);
    f.instruction(&Instruction::LocalTee(hdr));
    f.instruction(&Instruction::I32Load(mem_arg(JitTableFast::FLAGS_OFFSET, 2)));
    f.instruction(&Instruction::LocalTee(flags_l));
    f.instruction(&Instruction::I32Const(TBL_FAST_WRITE_BLOCK_MASK as i32));
    f.instruction(&Instruction::I32And);
    f.instruction(&Instruction::I32Eqz);

    f.instruction(&Instruction::LocalGet(hdr));
    f.instruction(&Instruction::I32Load(mem_arg(JitTableFast::ARRAY_LEN_OFFSET, 2)));
    f.instruction(&Instruction::I64ExtendI32U);
    f.instruction(&Instruction::LocalGet(idx0));
    f.instruction(&Instruction::I64GtU);
    f.instruction(&Instruction::I32And);

    f.instruction(&Instruction::If(BlockType::Empty));
    emit_wasm_table_set_in_array(f, st, hdr, flags_l, idx0, v_tmp);
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::End);

    st.sync_cached_fuel(f);
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::LocalGet(t_tmp));
    f.instruction(&Instruction::LocalGet(k_tmp));
    f.instruction(&Instruction::LocalGet(v_tmp));
    f.instruction(&Instruction::Call(st.helper(WasmGenHelper::TableSet)));
    st.reload_cached_fuel(f);
    emit_check_abort(f, st);
    f.instruction(&Instruction::End);
}

fn emit_if_stmt(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    cond: &GeneralExpr,
    then_body: &[GeneralStmt],
    else_body: &[GeneralStmt],
) -> Result<(), JitMutatorError> {
    emit_expr(f, st, cond)?;
    emit_is_truthy(f);
    f.instruction(&Instruction::If(BlockType::Empty));
    st.block_depth += 1;
    emit_stmts(f, st, then_body)?;
    if !else_body.is_empty() {
        f.instruction(&Instruction::Else);
        emit_stmts(f, st, else_body)?;
    }
    st.block_depth -= 1;
    f.instruction(&Instruction::End);
    Ok(())
}

fn emit_while_stmt(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    cond: &GeneralExpr,
    body: &[GeneralStmt],
) -> Result<(), JitMutatorError> {
    let owned_fuel =
        begin_cached_fuel(f, st, expr_is_pure_for_fuel(cond) && stmts_are_pure_for_fuel(body));
    f.instruction(&Instruction::Block(BlockType::Empty));
    let break_target = st.block_depth;
    st.block_depth += 1;
    st.break_depths.push(break_target);
    f.instruction(&Instruction::Loop(BlockType::Empty));
    st.block_depth += 1;
    emit_loop_fuel_check(f, st);
    emit_expr(f, st, cond)?;
    emit_is_truthy(f);
    f.instruction(&Instruction::I32Eqz);
    f.instruction(&Instruction::BrIf(1));
    emit_stmts(f, st, body)?;
    f.instruction(&Instruction::Br(0));
    st.block_depth -= 1;
    f.instruction(&Instruction::End);
    st.break_depths.pop();
    st.block_depth -= 1;
    f.instruction(&Instruction::End);
    end_cached_fuel(f, st, owned_fuel);
    Ok(())
}

fn emit_repeat_until_stmt(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    body: &[GeneralStmt],
    cond: &GeneralExpr,
) -> Result<(), JitMutatorError> {
    let owned_fuel =
        begin_cached_fuel(f, st, expr_is_pure_for_fuel(cond) && stmts_are_pure_for_fuel(body));
    f.instruction(&Instruction::Block(BlockType::Empty));
    let break_target = st.block_depth;
    st.block_depth += 1;
    st.break_depths.push(break_target);
    f.instruction(&Instruction::Loop(BlockType::Empty));
    st.block_depth += 1;
    emit_loop_fuel_check(f, st);
    emit_stmts(f, st, body)?;
    emit_expr(f, st, cond)?;
    emit_is_truthy(f);
    f.instruction(&Instruction::I32Eqz);
    f.instruction(&Instruction::BrIf(0));
    st.block_depth -= 1;
    f.instruction(&Instruction::End);
    st.break_depths.pop();
    st.block_depth -= 1;
    f.instruction(&Instruction::End);
    end_cached_fuel(f, st, owned_fuel);
    Ok(())
}

fn emit_multi_assign_call(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    call: &GeneralExpr,
    targets: &[GeneralAssignTarget],
) -> Result<(), JitMutatorError> {
    let first_tmp = st.alloc_temp_i64();
    emit_expr(f, st, call)?;
    f.instruction(&Instruction::LocalSet(first_tmp));
    let mut vals = Vec::with_capacity(targets.len());
    for idx in 0..targets.len() {
        if idx == 0 {
            vals.push(first_tmp);
        } else {
            let tmp = st.alloc_temp_i64();
            f.instruction(&Instruction::LocalGet(st.ctx_local));
            f.instruction(&Instruction::I64Const((idx - 1) as i64));
            f.instruction(&Instruction::Call(st.helper(WasmGenHelper::GetMultiRet)));
            f.instruction(&Instruction::LocalSet(tmp));
            vals.push(tmp);
        }
    }
    for (target, val_local) in targets.iter().zip(vals) {
        match target {
            GeneralAssignTarget::Var(v) => {
                f.instruction(&Instruction::LocalGet(val_local));
                st.emit_set_var(f, *v);
            }
            GeneralAssignTarget::Upval(u) => {
                f.instruction(&Instruction::LocalGet(st.ctx_local));
                f.instruction(&Instruction::I64Const(i64::from(*u)));
                f.instruction(&Instruction::LocalGet(val_local));
                f.instruction(&Instruction::Call(st.helper(WasmGenHelper::UpvalSet)));
            }
            GeneralAssignTarget::Buf => {
                f.instruction(&Instruction::LocalGet(st.ctx_local));
                f.instruction(&Instruction::LocalGet(val_local));
                f.instruction(&Instruction::Call(st.helper(WasmGenHelper::SetBuf)));
                emit_check_abort(f, st);
            }
            GeneralAssignTarget::TableField { table_var, key_var } => {
                f.instruction(&Instruction::LocalGet(st.ctx_local));
                f.instruction(&Instruction::LocalGet(st.var_local(*table_var)));
                f.instruction(&Instruction::LocalGet(st.var_local(*key_var)));
                f.instruction(&Instruction::LocalGet(val_local));
                f.instruction(&Instruction::Call(st.helper(WasmGenHelper::TableSet)));
                emit_check_abort(f, st);
            }
            GeneralAssignTarget::Discard => {}
        }
    }
    Ok(())
}

fn emit_for_range(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    loop_var: u32,
    bounds: (&GeneralExpr, &GeneralExpr, &GeneralExpr),
    body: &[GeneralStmt],
) -> Result<(), JitMutatorError> {
    let s_tmp = st.alloc_temp_i64();
    let e_tmp = st.alloc_temp_i64();
    let st_tmp = st.alloc_temp_i64();
    let mode_tmp = st.alloc_temp_i64();
    emit_expr(f, st, bounds.0)?;
    f.instruction(&Instruction::LocalSet(s_tmp));
    let s_gc = super::wasm_expr_may_gc(bounds.1) || super::wasm_expr_may_gc(bounds.2);
    if s_gc {
        st.emit_temp_root_push_local(f, s_tmp);
    }
    emit_expr(f, st, bounds.1)?;
    f.instruction(&Instruction::LocalSet(e_tmp));
    let e_gc = super::wasm_expr_may_gc(bounds.2);
    if e_gc {
        st.emit_temp_root_push_local(f, e_tmp);
    }
    emit_expr(f, st, bounds.2)?;
    f.instruction(&Instruction::LocalSet(st_tmp));
    st.emit_temp_root_pop(f, usize::from(s_gc) + usize::from(e_gc));

    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::LocalGet(s_tmp));
    f.instruction(&Instruction::LocalGet(e_tmp));
    f.instruction(&Instruction::LocalGet(st_tmp));
    f.instruction(&Instruction::Call(st.helper(WasmGenHelper::ForprepCtx)));
    f.instruction(&Instruction::LocalSet(mode_tmp));
    emit_check_abort(f, st);

    let off0 = JitMutatorContext::FORPREP_SCRATCH_OFFSET;
    let off1 = off0 + 8;
    let off2 = off0 + 16;

    // Integer loop (`mode == 1`): unboxed `i64` counter + inline step/rem.
    f.instruction(&Instruction::LocalGet(mode_tmp));
    f.instruction(&Instruction::I64Const(1));
    f.instruction(&Instruction::I64Eq);
    f.instruction(&Instruction::If(BlockType::Empty));
    st.block_depth += 1;
    emit_for_range_int(f, st, loop_var, (off0, off1, off2), body)?;
    // Float loop (`mode == 2`): native `f64` counter.
    f.instruction(&Instruction::Else);
    f.instruction(&Instruction::LocalGet(mode_tmp));
    f.instruction(&Instruction::I64Const(2));
    f.instruction(&Instruction::I64Eq);
    f.instruction(&Instruction::If(BlockType::Empty));
    st.block_depth += 1;
    emit_for_range_float(f, st, loop_var, (off0, off1, off2), body)?;
    st.block_depth -= 1;
    f.instruction(&Instruction::End);
    st.block_depth -= 1;
    f.instruction(&Instruction::End);
    Ok(())
}

fn emit_for_range_int(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    loop_var: u32,
    offsets: (i32, i32, i32),
    body: &[GeneralStmt],
) -> Result<(), JitMutatorError> {
    let (off0, off1, off2) = offsets;
    let cur_i = st.alloc_temp_i64();
    let step_i = st.alloc_temp_i64();
    let rem_i = st.alloc_temp_i64();
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I64Load(mem_arg(off0, 3)));
    f.instruction(&Instruction::LocalSet(cur_i));
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I64Load(mem_arg(off1, 3)));
    f.instruction(&Instruction::LocalSet(step_i));
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I64Load(mem_arg(off2, 3)));
    f.instruction(&Instruction::LocalSet(rem_i));

    let wrapped_fast = super::fast_loops::try_begin_wasm_fast_int_for_range(
        f,
        st,
        loop_var,
        (cur_i, step_i, rem_i),
        body,
    ) || super::table_loops::try_begin_wasm_fast_table_for_range(
        f,
        st,
        loop_var,
        (cur_i, step_i, rem_i),
        body,
    )?;
    let owned_fuel = begin_cached_fuel(f, st, stmts_are_pure_for_fuel(body));
    f.instruction(&Instruction::Block(BlockType::Empty));
    let break_i = st.block_depth;
    st.block_depth += 1;
    st.break_depths.push(break_i);
    f.instruction(&Instruction::Loop(BlockType::Empty));
    st.block_depth += 1;
    emit_loop_fuel_check(f, st);
    emit_box_int_guard(f, st, cur_i);
    st.emit_set_var(f, loop_var);
    emit_stmts(f, st, body)?;
    f.instruction(&Instruction::LocalGet(rem_i));
    f.instruction(&Instruction::I64Eqz);
    f.instruction(&Instruction::BrIf(1));
    f.instruction(&Instruction::LocalGet(rem_i));
    f.instruction(&Instruction::I64Const(1));
    f.instruction(&Instruction::I64Sub);
    f.instruction(&Instruction::LocalSet(rem_i));
    f.instruction(&Instruction::LocalGet(cur_i));
    f.instruction(&Instruction::LocalGet(step_i));
    f.instruction(&Instruction::I64Add);
    f.instruction(&Instruction::LocalSet(cur_i));
    f.instruction(&Instruction::Br(0));
    st.block_depth -= 1;
    f.instruction(&Instruction::End);
    st.break_depths.pop();
    st.block_depth -= 1;
    f.instruction(&Instruction::End);
    end_cached_fuel(f, st, owned_fuel);
    if wrapped_fast {
        st.block_depth -= 1;
        f.instruction(&Instruction::End);
    }
    Ok(())
}

fn emit_for_range_float(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    loop_var: u32,
    offsets: (i32, i32, i32),
    body: &[GeneralStmt],
) -> Result<(), JitMutatorError> {
    let (off0, off1, off2) = offsets;
    let cur_f = st.alloc_temp_f64();
    let lim_f = st.alloc_temp_f64();
    let step_f = st.alloc_temp_f64();
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::F64Load(mem_arg(off0, 3)));
    f.instruction(&Instruction::LocalSet(cur_f));
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::F64Load(mem_arg(off1, 3)));
    f.instruction(&Instruction::LocalSet(lim_f));
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::F64Load(mem_arg(off2, 3)));
    f.instruction(&Instruction::LocalSet(step_f));

    f.instruction(&Instruction::Block(BlockType::Empty));
    let break_f = st.block_depth;
    st.block_depth += 1;
    st.break_depths.push(break_f);
    f.instruction(&Instruction::Loop(BlockType::Empty));
    st.block_depth += 1;
    f.instruction(&Instruction::LocalGet(step_f));
    f.instruction(&Instruction::F64Const(0.0.into()));
    f.instruction(&Instruction::F64Gt);
    f.instruction(&Instruction::If(BlockType::Result(ValType::I32)));
    f.instruction(&Instruction::LocalGet(cur_f));
    f.instruction(&Instruction::LocalGet(lim_f));
    f.instruction(&Instruction::F64Le);
    f.instruction(&Instruction::Else);
    f.instruction(&Instruction::LocalGet(cur_f));
    f.instruction(&Instruction::LocalGet(lim_f));
    f.instruction(&Instruction::F64Ge);
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::I32Eqz);
    f.instruction(&Instruction::BrIf(1));
    emit_loop_fuel_check(f, st);
    let raw_tmp = st.alloc_temp_i64();
    f.instruction(&Instruction::LocalGet(cur_f));
    super::table_loops::emit_wasm_box_f64_on_stack(f, raw_tmp);
    st.emit_set_var(f, loop_var);
    emit_stmts(f, st, body)?;
    f.instruction(&Instruction::LocalGet(cur_f));
    f.instruction(&Instruction::LocalGet(step_f));
    f.instruction(&Instruction::F64Add);
    f.instruction(&Instruction::LocalSet(cur_f));
    f.instruction(&Instruction::Br(0));
    st.block_depth -= 1;
    f.instruction(&Instruction::End);
    st.break_depths.pop();
    st.block_depth -= 1;
    f.instruction(&Instruction::End);
    Ok(())
}

fn emit_for_in(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    vars: (u32, &[u32], Option<u32>),
    iter_kind: GeneralForInKind,
    iter_arg: &GeneralExpr,
    body: &[GeneralStmt],
) -> Result<(), JitMutatorError> {
    let (key_var, val_vars, closer_var) = vars;
    let arg_tmp = st.alloc_temp_i64();
    let iter_id = st.alloc_temp_i64();
    emit_expr(f, st, iter_arg)?;
    f.instruction(&Instruction::LocalSet(arg_tmp));
    let kind_code = match iter_kind {
        GeneralForInKind::Pairs => 0,
        GeneralForInKind::Ipairs => 1,
        GeneralForInKind::CustomCallable => 2,
    };
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::LocalGet(arg_tmp));
    f.instruction(&Instruction::I64Const(kind_code));
    f.instruction(&Instruction::Call(st.helper(WasmGenHelper::IterInit)));
    f.instruction(&Instruction::LocalSet(iter_id));
    emit_check_abort(f, st);
    if let Some(cv) = closer_var {
        f.instruction(&Instruction::LocalGet(st.ctx_local));
        f.instruction(&Instruction::I64Load(mem_arg(
            JitMutatorContext::LAST_ITER_CLOSER_OFFSET,
            3,
        )));
        st.emit_set_var(f, cv);
    }

    f.instruction(&Instruction::Block(BlockType::Empty));
    let break_target = st.block_depth;
    st.block_depth += 1;
    st.break_depths.push(break_target);
    f.instruction(&Instruction::LocalGet(iter_id));
    f.instruction(&Instruction::I64Const(-1));
    f.instruction(&Instruction::I64Eq);
    f.instruction(&Instruction::BrIf(0));

    f.instruction(&Instruction::Loop(BlockType::Empty));
    st.block_depth += 1;
    emit_loop_fuel_check(f, st);
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::LocalGet(iter_id));
    f.instruction(&Instruction::Call(st.helper(WasmGenHelper::IterNext)));
    st.emit_set_var(f, key_var);
    emit_check_abort(f, st);
    f.instruction(&Instruction::LocalGet(st.var_local(key_var)));
    f.instruction(&Instruction::I64Const(DYN_NIL as i64));
    f.instruction(&Instruction::I64Eq);
    f.instruction(&Instruction::BrIf(1));
    for (idx, &vv) in val_vars.iter().enumerate() {
        f.instruction(&Instruction::LocalGet(st.ctx_local));
        f.instruction(&Instruction::I64Const(idx as i64));
        f.instruction(&Instruction::Call(st.helper(WasmGenHelper::GetMultiRet)));
        st.emit_set_var(f, vv);
    }
    emit_stmts(f, st, body)?;
    f.instruction(&Instruction::Br(0));
    st.block_depth -= 1;
    f.instruction(&Instruction::End);
    st.break_depths.pop();
    st.block_depth -= 1;
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::LocalGet(iter_id));
    f.instruction(&Instruction::Call(st.helper(WasmGenHelper::IterRelease)));
    Ok(())
}

fn emit_return(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    exprs: &[GeneralExpr],
) -> Result<(), JitMutatorError> {
    if st.is_main {
        if let Some(first) = exprs.first() {
            let v_tmp = st.alloc_temp_i64();
            emit_expr(f, st, first)?;
            f.instruction(&Instruction::LocalSet(v_tmp));
            st.sync_cached_fuel(f);
            f.instruction(&Instruction::LocalGet(st.ctx_local));
            f.instruction(&Instruction::LocalGet(v_tmp));
            f.instruction(&Instruction::Call(st.helper(WasmGenHelper::SetBuf)));
            emit_check_abort(f, st);
        } else {
            st.sync_cached_fuel(f);
        }
        emit_main_exit_status(f, st);
        st.emit_epilogue_unwind(f);
        f.instruction(&Instruction::Return);
        return Ok(());
    }

    let Some((first_e, tail)) = exprs.split_first() else {
        emit_zero_multi_rets(f, st);
        st.emit_epilogue_unwind(f);
        f.instruction(&Instruction::I64Const(DYN_NIL as i64));
        f.instruction(&Instruction::Return);
        return Ok(());
    };
    if tail.is_empty() {
        let ret_tmp = st.alloc_temp_i64();
        emit_expr(f, st, first_e)?;
        f.instruction(&Instruction::LocalSet(ret_tmp));
        if !is_multi_val_expr(first_e) {
            emit_clear_multi_rets(f, st);
        }
        st.emit_epilogue_unwind(f);
        f.instruction(&Instruction::LocalGet(ret_tmp));
        f.instruction(&Instruction::Return);
        return Ok(());
    }

    let mut val_locals = Vec::with_capacity(exprs.len());
    let mut pushed = 0usize;
    for (idx, e) in exprs.iter().enumerate() {
        let tmp = st.alloc_temp_i64();
        emit_expr(f, st, e)?;
        f.instruction(&Instruction::LocalSet(tmp));
        if exprs[(idx + 1)..].iter().any(super::wasm_expr_may_gc) {
            st.emit_temp_root_push_local(f, tmp);
            pushed += 1;
        }
        val_locals.push(tmp);
    }
    st.emit_temp_root_pop(f, pushed);
    let last_is_multi = exprs.last().is_some_and(is_multi_val_expr);
    if last_is_multi {
        for &v_loc in val_locals[1..].iter().rev() {
            f.instruction(&Instruction::LocalGet(st.ctx_local));
            f.instruction(&Instruction::LocalGet(v_loc));
            f.instruction(&Instruction::Call(st.helper(WasmGenHelper::PrependMultiRet)));
        }
    } else {
        emit_clear_multi_rets(f, st);
        for (i, &v_loc) in val_locals[1..].iter().enumerate() {
            f.instruction(&Instruction::LocalGet(st.ctx_local));
            f.instruction(&Instruction::I64Const(i64::from(i == 0)));
            f.instruction(&Instruction::LocalGet(v_loc));
            f.instruction(&Instruction::Call(st.helper(WasmGenHelper::PushMultiRet)));
        }
    }
    st.emit_epilogue_unwind(f);
    f.instruction(&Instruction::LocalGet(val_locals[0]));
    f.instruction(&Instruction::Return);
    Ok(())
}

fn emit_tail_call(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    callee: &GeneralExpr,
    args: &[GeneralExpr],
) -> Result<(), JitMutatorError> {
    if st.is_main {
        return emit_return(
            f,
            st,
            &[GeneralExpr::Call { callee: Box::new(callee.clone()), args: args.to_vec() }],
        );
    }
    let callee_tmp = st.alloc_temp_i64();
    emit_expr(f, st, callee)?;
    f.instruction(&Instruction::LocalSet(callee_tmp));
    let args_gc = args.iter().any(super::wasm_expr_may_gc);
    if args_gc {
        st.emit_temp_root_push_local(f, callee_tmp);
    }
    let has_multi_tail = args.last().is_some_and(is_multi_val_expr);
    if args.len() <= 3 && !has_multi_tail {
        let mut arg_locals = [None; 3];
        let mut pushed = usize::from(args_gc);
        for (i, arg) in args.iter().enumerate() {
            let tmp = st.alloc_temp_i64();
            emit_expr(f, st, arg)?;
            f.instruction(&Instruction::LocalSet(tmp));
            if args[(i + 1)..].iter().any(super::wasm_expr_may_gc) {
                st.emit_temp_root_push_local(f, tmp);
                pushed += 1;
            }
            arg_locals[i] = Some(tmp);
        }
        st.emit_temp_root_pop(f, pushed);
        f.instruction(&Instruction::LocalGet(st.ctx_local));
        f.instruction(&Instruction::LocalGet(callee_tmp));
        f.instruction(&Instruction::I64Const(args.len() as i64));
        for slot in arg_locals {
            if let Some(loc) = slot {
                f.instruction(&Instruction::LocalGet(loc));
            } else {
                f.instruction(&Instruction::I64Const(DYN_NIL as i64));
            }
        }
        f.instruction(&Instruction::Call(st.helper(WasmGenHelper::PrepareTailCallReg)));
    } else {
        let nargs_local = emit_push_call_args(f, st, args)?;
        if args_gc {
            st.emit_temp_root_pop(f, 1);
        }
        f.instruction(&Instruction::LocalGet(st.ctx_local));
        f.instruction(&Instruction::LocalGet(callee_tmp));
        f.instruction(&Instruction::LocalGet(nargs_local));
        f.instruction(&Instruction::Call(st.helper(WasmGenHelper::PrepareTailCall)));
    }
    st.emit_epilogue_unwind(f);
    f.instruction(&Instruction::I64Const(DYN_NIL as i64));
    f.instruction(&Instruction::Return);
    Ok(())
}

/// Pushes the final `JIT_STATUS_*` word for `main_func` (`ctx.status` if non-zero, else `MUTATED`
/// if `ctx.mutated != 0`, else `SKIPPED`).
pub(super) fn emit_main_exit_status(f: &mut Function, st: &WasmFuncEmit<'_>) {
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I64Load(mem_arg(JitMutatorContext::STATUS_OFFSET, 3)));
    f.instruction(&Instruction::I64Const(0));
    f.instruction(&Instruction::I64Ne);
    f.instruction(&Instruction::If(BlockType::Result(ValType::I64)));
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I64Load(mem_arg(JitMutatorContext::STATUS_OFFSET, 3)));
    f.instruction(&Instruction::Else);
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I64Load(mem_arg(JitMutatorContext::MUTATED_OFFSET, 3)));
    f.instruction(&Instruction::I64Const(0));
    f.instruction(&Instruction::I64Ne);
    f.instruction(&Instruction::If(BlockType::Result(ValType::I64)));
    f.instruction(&Instruction::I64Const(JIT_STATUS_MUTATED as i64));
    f.instruction(&Instruction::Else);
    f.instruction(&Instruction::I64Const(JIT_STATUS_SKIPPED as i64));
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::End);
}
