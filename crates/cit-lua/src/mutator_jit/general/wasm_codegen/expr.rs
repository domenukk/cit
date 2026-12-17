//! Tier-B Lua 5.4 WebAssembly 2.0 expression emitter (`cit_lua::mutator_jit::general::wasm_codegen::expr`).
//!
//! Emits inline 48-bit `int48` and IEEE-754 `f64` WebAssembly fast paths for arithmetic
//! (`+`, `-`, `*`, `/`), bitwise (`&`, `|`, `^`, `<<`, `>>`), comparisons (`==`, `~=`, `<`, `<=`,
//! `>`, `>=`), truthiness, `not`, and short-circuit `and`/`or`, falling back cleanly to imported
//! `jit_gen_*` runtime helpers for strings, tables, boxed ints, and metamethods.

use cit::wasm::wasm_encoder::{BlockType, Function, Instruction, MemArg, ValType};

use super::helpers::WasmGenHelper;
use super::ops::{
    emit_inline_divmod_const, emit_inline_float_div, emit_inline_int_binop, emit_inline_int_cmp,
};
use super::WasmFuncEmit;
use crate::jit::mutator_jit::general::fast_types::{JitTableFast, CLOSURE_TAG_HI, TABLE_TAG_HI};
use crate::jit::mutator_jit::general::runtime_builtins::GeneralBuiltin;
use crate::jit::mutator_jit::general::{
    encode_f64, encode_inline_int, fits_inline_int, make_tagged, GeneralExpr, DYN_FALSE, DYN_NIL,
    DYN_TRUE, FALSY_CLEAR_BIT32_MASK, INT48_PAYLOAD_MASK, INT48_PREFIX_MASK, INT48_PREFIX_VAL,
    KIND_STR, MAX_LUA_CALL_DEPTH, NAN_TAG_START,
};
use crate::jit::mutator_jit::lua_parser::LuaTok;
use crate::jit::mutator_jit::{JitMutatorContext, JitMutatorError};

#[inline]
pub(super) fn is_multi_val_expr(expr: &GeneralExpr) -> bool {
    matches!(
        expr,
        GeneralExpr::Call { .. } | GeneralExpr::BuiltinCall { .. } | GeneralExpr::VarargFirst
    )
}

#[inline]
pub(super) fn mem_arg(offset: i32, align: u32) -> MemArg {
    cit::wasm::mem_arg(offset as u64, align)
}

/// Emits `(val & FALSY_CLEAR_BIT32_MASK) != DYN_NIL`, leaving an `i32` (`0` or `1`) on the stack.
pub(super) fn emit_is_truthy(f: &mut Function) {
    f.instruction(&Instruction::I64Const(FALSY_CLEAR_BIT32_MASK));
    f.instruction(&Instruction::I64And);
    f.instruction(&Instruction::I64Const(DYN_NIL as i64));
    f.instruction(&Instruction::I64Ne);
}

/// Emits `(v & INT48_PREFIX_MASK) == INT48_PREFIX_VAL`, leaving `i32` (`1` iff inline `int48`).
pub(super) fn emit_is_int48(f: &mut Function, local_idx: u32) {
    f.instruction(&Instruction::LocalGet(local_idx));
    f.instruction(&Instruction::I64Const(INT48_PREFIX_MASK as i64));
    f.instruction(&Instruction::I64And);
    f.instruction(&Instruction::I64Const(INT48_PREFIX_VAL as i64));
    f.instruction(&Instruction::I64Eq);
}

/// Sign-extends the 48-bit signed integer payload from a verified `int48` local onto the stack.
pub(super) fn emit_unbox_int48(f: &mut Function, local_idx: u32) {
    f.instruction(&Instruction::LocalGet(local_idx));
    f.instruction(&Instruction::I64Const(16));
    f.instruction(&Instruction::I64Shl);
    f.instruction(&Instruction::I64Const(16));
    f.instruction(&Instruction::I64ShrS);
}

/// Emits `if ctx.status != 0 { return abort_val; }`.
pub(super) fn emit_check_abort(f: &mut Function, st: &WasmFuncEmit<'_>) {
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I64Load(mem_arg(JitMutatorContext::STATUS_OFFSET, 3)));
    f.instruction(&Instruction::I64Const(0));
    f.instruction(&Instruction::I64Ne);
    f.instruction(&Instruction::If(BlockType::Empty));
    if st.is_main {
        st.emit_epilogue_unwind(f);
        f.instruction(&Instruction::LocalGet(st.ctx_local));
        f.instruction(&Instruction::I64Load(mem_arg(JitMutatorContext::STATUS_OFFSET, 3)));
        f.instruction(&Instruction::Return);
    } else {
        st.emit_epilogue_unwind(f);
        f.instruction(&Instruction::I64Const(DYN_NIL as i64));
        f.instruction(&Instruction::Return);
    }
    f.instruction(&Instruction::End);
}

/// Emits `ctx.multi_rets_dirty = MULTI_RET_ONE`.
pub(super) fn emit_clear_multi_rets(f: &mut Function, st: &WasmFuncEmit<'_>) {
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I32Const(i32::from(
        crate::jit::mutator_jit::general::MULTI_RET_ONE,
    )));
    f.instruction(&Instruction::I32Store8(mem_arg(JitMutatorContext::MULTI_RETS_DIRTY_OFFSET, 0)));
}

/// Emits `ctx.multi_rets_dirty = MULTI_RET_ZERO` (0 return values).
pub(super) fn emit_zero_multi_rets(f: &mut Function, st: &WasmFuncEmit<'_>) {
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I32Const(i32::from(
        crate::jit::mutator_jit::general::MULTI_RET_ZERO,
    )));
    f.instruction(&Instruction::I32Store8(mem_arg(JitMutatorContext::MULTI_RETS_DIRTY_OFFSET, 0)));
}

/// Evaluates `expr`, leaving exactly one `ValType::I64` (`DynVal`) on the Wasm operand stack.
pub(super) fn emit_expr(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    expr: &GeneralExpr,
) -> Result<(), JitMutatorError> {
    match expr {
        GeneralExpr::Nil => {
            f.instruction(&Instruction::I64Const(DYN_NIL as i64));
        }
        GeneralExpr::Bool(b) => {
            f.instruction(&Instruction::I64Const(if *b { DYN_TRUE } else { DYN_FALSE } as i64));
        }
        GeneralExpr::Int(i) => {
            if fits_inline_int(*i) {
                f.instruction(&Instruction::I64Const(encode_inline_int(*i) as i64));
            } else {
                f.instruction(&Instruction::LocalGet(st.ctx_local));
                f.instruction(&Instruction::I64Const(*i));
                f.instruction(&Instruction::Call(st.helper(WasmGenHelper::BoxInt)));
            }
        }
        GeneralExpr::FloatBits(bits) => {
            f.instruction(&Instruction::I64Const(encode_f64(f64::from_bits(*bits)) as i64));
        }
        GeneralExpr::ConstStr(sid) => {
            f.instruction(&Instruction::I64Const(make_tagged(KIND_STR, *sid) as i64));
        }
        GeneralExpr::Var(v) => {
            f.instruction(&Instruction::LocalGet(st.var_local(*v)));
        }
        GeneralExpr::Upval(u) => emit_upval_get(f, st, *u),
        GeneralExpr::GetBuf => {
            f.instruction(&Instruction::LocalGet(st.ctx_local));
            f.instruction(&Instruction::Call(st.helper(WasmGenHelper::GetBuf)));
        }
        GeneralExpr::GetMaxSize => {
            f.instruction(&Instruction::LocalGet(st.ctx_local));
            f.instruction(&Instruction::I32Load(mem_arg(JitMutatorContext::MAX_SIZE_OFFSET, 2)));
            f.instruction(&Instruction::I64ExtendI32U);
            f.instruction(&Instruction::I64Const(INT48_PREFIX_VAL as i64));
            f.instruction(&Instruction::I64Or);
        }
        GeneralExpr::GetGlobalEnv => {
            f.instruction(&Instruction::LocalGet(st.ctx_local));
            f.instruction(&Instruction::Call(st.helper(WasmGenHelper::GetGlobalEnv)));
            emit_check_abort(f, st);
        }
        GeneralExpr::VarargFirst => {
            f.instruction(&Instruction::LocalGet(st.ctx_local));
            f.instruction(&Instruction::I64Const(i64::from(st.num_params)));
            f.instruction(&Instruction::Call(st.helper(WasmGenHelper::VarargFirst)));
        }
        GeneralExpr::SingleVal(inner) => {
            emit_expr(f, st, inner)?;
            emit_clear_multi_rets(f, st);
        }
        GeneralExpr::ClosureNew { proto_id } => {
            f.instruction(&Instruction::LocalGet(st.ctx_local));
            f.instruction(&Instruction::I64Const(i64::from(*proto_id)));
            f.instruction(&Instruction::Call(st.helper(WasmGenHelper::ClosureNew)));
            emit_check_abort(f, st);
        }
        GeneralExpr::TableNew { array_items, map_items } => {
            emit_table_new(f, st, array_items, map_items)?;
        }
        GeneralExpr::TableGet { table, key } => emit_table_get(f, st, table, key)?,
        GeneralExpr::Unary { op, expr: inner } => emit_unary(f, st, op, inner)?,
        GeneralExpr::Binary { op, lhs, rhs } => emit_binary(f, st, op, lhs, rhs)?,
        GeneralExpr::Call { callee, args } => emit_call(f, st, callee, args)?,
        GeneralExpr::BuiltinCall { name, args } => emit_builtin_call(f, st, name, args)?,
        GeneralExpr::GetMultiRet(idx) => {
            f.instruction(&Instruction::LocalGet(st.ctx_local));
            f.instruction(&Instruction::I64Const(i64::from(*idx)));
            f.instruction(&Instruction::Call(st.helper(WasmGenHelper::GetMultiRet)));
        }
    }
    Ok(())
}

fn emit_upval_get(f: &mut Function, st: &mut WasmFuncEmit<'_>, u: u32) {
    let remap_ptr = st.alloc_temp_i32();
    let upvals_ptr = st.alloc_temp_i32();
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
    f.instruction(&Instruction::If(BlockType::Result(ValType::I64)));
    f.instruction(&Instruction::LocalGet(upvals_ptr));
    f.instruction(&Instruction::LocalGet(remap_ptr));
    f.instruction(&Instruction::I32Load(mem_arg((u as i32).saturating_mul(4), 2)));
    f.instruction(&Instruction::I32Const(3));
    f.instruction(&Instruction::I32Shl);
    f.instruction(&Instruction::I32Add);
    f.instruction(&Instruction::I64Load(mem_arg(0, 3)));
    f.instruction(&Instruction::Else);
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I64Const(i64::from(u)));
    f.instruction(&Instruction::Call(st.helper(WasmGenHelper::UpvalGet)));
    f.instruction(&Instruction::End);
}

fn emit_table_get(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    table: &GeneralExpr,
    key: &GeneralExpr,
) -> Result<(), JitMutatorError> {
    if matches!(table, GeneralExpr::GetBuf) {
        let k_tmp = st.alloc_temp_i64();
        emit_expr(f, st, key)?;
        f.instruction(&Instruction::LocalSet(k_tmp));
        st.sync_cached_fuel(f);
        f.instruction(&Instruction::LocalGet(st.ctx_local));
        f.instruction(&Instruction::LocalGet(k_tmp));
        f.instruction(&Instruction::Call(st.helper(WasmGenHelper::BufGet)));
        st.reload_cached_fuel(f);
        emit_check_abort(f, st);
        return Ok(());
    }
    let t_tmp = st.alloc_temp_i64();
    emit_expr(f, st, table)?;
    f.instruction(&Instruction::LocalSet(t_tmp));
    let k_gc = super::wasm_expr_may_gc(key);
    let t_flag = if k_gc { st.emit_temp_root_push_if_heap(f, t_tmp, false) } else { None };
    let k_tmp = st.alloc_temp_i64();
    emit_expr(f, st, key)?;
    f.instruction(&Instruction::LocalSet(k_tmp));
    st.emit_temp_root_pop_if(f, t_flag);
    emit_inline_or_host_table_get(f, st, t_tmp, k_tmp);
    Ok(())
}

/// Multi-table inline dense-array read for `t[k]` within `1..=array_dense_len`, falling back to
/// `jit_gen_table_get` for misses, non-integer keys, holes, or metatables.
fn emit_inline_or_host_table_get(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    t_tmp: u32,
    k_tmp: u32,
) {
    let idx0 = st.alloc_temp_i64();
    let tid = st.alloc_temp_i32();
    let tbase = st.alloc_temp_i32();
    let hdr = st.alloc_temp_i32();

    f.instruction(&Instruction::Block(BlockType::Result(ValType::I64)));
    f.instruction(&Instruction::LocalGet(k_tmp));
    f.instruction(&Instruction::I64Const(encode_inline_int(1) as i64));
    f.instruction(&Instruction::I64Sub);
    f.instruction(&Instruction::LocalSet(idx0));

    f.instruction(&Instruction::LocalGet(t_tmp));
    f.instruction(&Instruction::I64Const(32));
    f.instruction(&Instruction::I64ShrU);
    f.instruction(&Instruction::I64Const(TABLE_TAG_HI));
    f.instruction(&Instruction::I64Eq);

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
    f.instruction(&Instruction::I32Load(mem_arg(JitTableFast::ARRAY_LEN_OFFSET, 2)));
    f.instruction(&Instruction::I64ExtendI32U);
    f.instruction(&Instruction::LocalGet(idx0));
    f.instruction(&Instruction::I64GtU);
    f.instruction(&Instruction::If(BlockType::Empty));
    let fval = st.alloc_temp_i64();
    f.instruction(&Instruction::LocalGet(hdr));
    f.instruction(&Instruction::I32Load(mem_arg(JitTableFast::ARRAY_PTR_OFFSET, 2)));
    f.instruction(&Instruction::LocalGet(idx0));
    f.instruction(&Instruction::I32WrapI64);
    f.instruction(&Instruction::I32Const(3));
    f.instruction(&Instruction::I32Shl);
    f.instruction(&Instruction::I32Add);
    f.instruction(&Instruction::I64Load(mem_arg(0, 3)));
    f.instruction(&Instruction::LocalTee(fval));
    f.instruction(&Instruction::I64Const(DYN_NIL as i64));
    f.instruction(&Instruction::I64Ne);
    f.instruction(&Instruction::LocalGet(hdr));
    f.instruction(&Instruction::I32Load(mem_arg(JitTableFast::FLAGS_OFFSET, 2)));
    f.instruction(&Instruction::I32Const(
        crate::jit::mutator_jit::general::fast_types::TBL_FLAG_HAS_METATABLE as i32,
    ));
    f.instruction(&Instruction::I32And);
    f.instruction(&Instruction::I32Eqz);
    f.instruction(&Instruction::I32Or);
    f.instruction(&Instruction::If(BlockType::Empty));
    f.instruction(&Instruction::LocalGet(fval));
    f.instruction(&Instruction::Br(3));
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::End);

    st.sync_cached_fuel(f);
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::LocalGet(t_tmp));
    f.instruction(&Instruction::LocalGet(k_tmp));
    f.instruction(&Instruction::Call(st.helper(WasmGenHelper::TableGet)));
    st.reload_cached_fuel(f);
    emit_check_abort(f, st);
    f.instruction(&Instruction::End);
}

/// Boxes a raw signed 64-bit integer in `res_tmp` into an inline `int48` or `KIND_BOXED_INT`.
pub(super) fn emit_box_int_guard(f: &mut Function, st: &WasmFuncEmit<'_>, res_tmp: u32) {
    f.instruction(&Instruction::LocalGet(res_tmp));
    f.instruction(&Instruction::I64Const(16));
    f.instruction(&Instruction::I64Shl);
    f.instruction(&Instruction::I64Const(16));
    f.instruction(&Instruction::I64ShrS);
    f.instruction(&Instruction::LocalGet(res_tmp));
    f.instruction(&Instruction::I64Eq);
    f.instruction(&Instruction::If(BlockType::Result(ValType::I64)));
    f.instruction(&Instruction::LocalGet(res_tmp));
    f.instruction(&Instruction::I64Const(INT48_PAYLOAD_MASK as i64));
    f.instruction(&Instruction::I64And);
    f.instruction(&Instruction::I64Const(INT48_PREFIX_VAL as i64));
    f.instruction(&Instruction::I64Or);
    f.instruction(&Instruction::Else);
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::LocalGet(res_tmp));
    f.instruction(&Instruction::Call(st.helper(WasmGenHelper::BoxInt)));
    emit_check_abort(f, st);
    f.instruction(&Instruction::End);
}

fn emit_unary_slow(f: &mut Function, st: &WasmFuncEmit<'_>, code: i64, v_tmp: u32) {
    st.sync_cached_fuel(f);
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I64Const(code));
    f.instruction(&Instruction::LocalGet(v_tmp));
    f.instruction(&Instruction::Call(st.helper(WasmGenHelper::Unary)));
    st.reload_cached_fuel(f);
    emit_check_abort(f, st);
}

fn emit_unary(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    op: &LuaTok,
    inner: &GeneralExpr,
) -> Result<(), JitMutatorError> {
    let v_tmp = st.alloc_temp_i64();
    emit_expr(f, st, inner)?;
    f.instruction(&Instruction::LocalSet(v_tmp));
    match op {
        LuaTok::KwNot => {
            f.instruction(&Instruction::I64Const(DYN_FALSE as i64));
            f.instruction(&Instruction::I64Const(DYN_TRUE as i64));
            f.instruction(&Instruction::LocalGet(v_tmp));
            emit_is_truthy(f);
            f.instruction(&Instruction::Select);
        }
        LuaTok::Minus => {
            let res_tmp = st.alloc_temp_i64();
            f.instruction(&Instruction::LocalGet(v_tmp));
            f.instruction(&Instruction::I64Const(NAN_TAG_START as i64));
            f.instruction(&Instruction::I64LtU);
            f.instruction(&Instruction::If(BlockType::Result(ValType::I64)));
            f.instruction(&Instruction::LocalGet(v_tmp));
            f.instruction(&Instruction::I64Const(i64::MIN));
            f.instruction(&Instruction::I64Xor);
            f.instruction(&Instruction::Else);
            emit_is_int48(f, v_tmp);
            f.instruction(&Instruction::If(BlockType::Result(ValType::I64)));
            f.instruction(&Instruction::I64Const(0));
            emit_unbox_int48(f, v_tmp);
            f.instruction(&Instruction::I64Sub);
            f.instruction(&Instruction::LocalSet(res_tmp));
            emit_box_int_guard(f, st, res_tmp);
            f.instruction(&Instruction::Else);
            emit_unary_slow(f, st, 0, v_tmp);
            f.instruction(&Instruction::End);
            f.instruction(&Instruction::End);
        }
        LuaTok::Tilde => {
            emit_is_int48(f, v_tmp);
            f.instruction(&Instruction::If(BlockType::Result(ValType::I64)));
            f.instruction(&Instruction::LocalGet(v_tmp));
            f.instruction(&Instruction::I64Const(INT48_PAYLOAD_MASK as i64));
            f.instruction(&Instruction::I64Xor);
            f.instruction(&Instruction::Else);
            emit_unary_slow(f, st, 1, v_tmp);
            f.instruction(&Instruction::End);
        }
        LuaTok::Hash => emit_unary_slow(f, st, 2, v_tmp),
        other => {
            return Err(JitMutatorError::UnsupportedConstruct(format!(
                "unsupported unary op {other:?}"
            )));
        }
    }
    Ok(())
}

fn emit_table_new(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    array_items: &[GeneralExpr],
    map_items: &[(GeneralExpr, GeneralExpr)],
) -> Result<(), JitMutatorError> {
    let tbl_local = st.alloc_temp_i64();
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::Call(st.helper(WasmGenHelper::TableNew)));
    f.instruction(&Instruction::LocalSet(tbl_local));
    emit_check_abort(f, st);
    let root_tbl = !array_items.is_empty() || !map_items.is_empty();
    if root_tbl {
        st.emit_temp_root_push_local(f, tbl_local);
    }

    let last_idx = array_items.len().saturating_sub(1);
    for (idx, item) in array_items.iter().enumerate() {
        let v_tmp = st.alloc_temp_i64();
        emit_expr(f, st, item)?;
        f.instruction(&Instruction::LocalSet(v_tmp));
        f.instruction(&Instruction::LocalGet(st.ctx_local));
        f.instruction(&Instruction::LocalGet(tbl_local));
        if idx == last_idx && matches!(item, GeneralExpr::VarargFirst) {
            f.instruction(&Instruction::I64Const((idx + 1) as i64));
            f.instruction(&Instruction::I64Const(i64::from(st.num_params)));
            f.instruction(&Instruction::Call(st.helper(WasmGenHelper::TableAppendVarargs)));
        } else if idx == last_idx && is_multi_val_expr(item) {
            f.instruction(&Instruction::I64Const((idx + 1) as i64));
            f.instruction(&Instruction::LocalGet(v_tmp));
            f.instruction(&Instruction::Call(st.helper(WasmGenHelper::TableAppendMultirets)));
        } else {
            f.instruction(&Instruction::I64Const(encode_inline_int((idx + 1) as i64) as i64));
            f.instruction(&Instruction::LocalGet(v_tmp));
            f.instruction(&Instruction::Call(st.helper(WasmGenHelper::TableSet)));
        }
        emit_check_abort(f, st);
    }
    for (k_e, v_e) in map_items {
        let k_tmp = st.alloc_temp_i64();
        let v_tmp = st.alloc_temp_i64();
        emit_expr(f, st, k_e)?;
        f.instruction(&Instruction::LocalSet(k_tmp));
        let v_gc = super::wasm_expr_may_gc(v_e);
        if v_gc {
            st.emit_temp_root_push_local(f, k_tmp);
        }
        emit_expr(f, st, v_e)?;
        f.instruction(&Instruction::LocalSet(v_tmp));
        if v_gc {
            st.emit_temp_root_pop(f, 1);
        }
        f.instruction(&Instruction::LocalGet(st.ctx_local));
        f.instruction(&Instruction::LocalGet(tbl_local));
        f.instruction(&Instruction::LocalGet(k_tmp));
        f.instruction(&Instruction::LocalGet(v_tmp));
        f.instruction(&Instruction::Call(st.helper(WasmGenHelper::TableSet)));
        emit_check_abort(f, st);
    }
    if root_tbl {
        st.emit_temp_root_pop(f, 1);
    }
    f.instruction(&Instruction::LocalGet(tbl_local));
    Ok(())
}

fn emit_binary(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    op: &LuaTok,
    lhs: &GeneralExpr,
    rhs: &GeneralExpr,
) -> Result<(), JitMutatorError> {
    if matches!(op, LuaTok::KwAnd | LuaTok::KwOr) {
        let l_tmp = st.alloc_temp_i64();
        emit_expr(f, st, lhs)?;
        f.instruction(&Instruction::LocalTee(l_tmp));
        emit_is_truthy(f);
        if matches!(op, LuaTok::KwAnd) {
            f.instruction(&Instruction::If(BlockType::Result(ValType::I64)));
            emit_expr(f, st, rhs)?;
            f.instruction(&Instruction::Else);
            f.instruction(&Instruction::LocalGet(l_tmp));
            f.instruction(&Instruction::End);
        } else {
            f.instruction(&Instruction::If(BlockType::Result(ValType::I64)));
            f.instruction(&Instruction::LocalGet(l_tmp));
            f.instruction(&Instruction::Else);
            emit_expr(f, st, rhs)?;
            f.instruction(&Instruction::End);
        }
        return Ok(());
    }

    // Inline `int48` and IEEE-754 `f64` fast paths for +, -, *, /, &, |, ^, <<, >>, comparisons.
    match op {
        LuaTok::Plus
        | LuaTok::Minus
        | LuaTok::Star
        | LuaTok::Amp
        | LuaTok::Pipe
        | LuaTok::Tilde
        | LuaTok::Shl
        | LuaTok::Shr => {
            emit_inline_int_binop(f, st, op, lhs, rhs)?;
            return Ok(());
        }
        LuaTok::Slash => {
            emit_inline_float_div(f, st, lhs, rhs)?;
            return Ok(());
        }
        LuaTok::EqEq | LuaTok::TildeEq | LuaTok::Lt | LuaTok::LtEq | LuaTok::Gt | LuaTok::GtEq => {
            emit_inline_int_cmp(f, st, op, lhs, rhs)?;
            return Ok(());
        }
        LuaTok::FloorDiv | LuaTok::Percent => {
            if let GeneralExpr::Int(d) = rhs {
                if *d >= 1 && (*d as u64) < (1u64 << 47) {
                    emit_inline_divmod_const(f, st, op, lhs, *d)?;
                    return Ok(());
                }
            }
        }
        _ => {}
    }

    let l_tmp = st.alloc_temp_i64();
    let r_tmp = st.alloc_temp_i64();
    emit_expr(f, st, lhs)?;
    f.instruction(&Instruction::LocalSet(l_tmp));
    let r_gc = super::wasm_expr_may_gc(rhs);
    let l_flag = if r_gc { st.emit_temp_root_push_if_heap(f, l_tmp, false) } else { None };
    emit_expr(f, st, rhs)?;
    f.instruction(&Instruction::LocalSet(r_tmp));
    st.emit_temp_root_pop_if(f, l_flag);

    st.sync_cached_fuel(f);
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    match op {
        LuaTok::FloorDiv | LuaTok::Percent | LuaTok::Caret => {
            let code = match op {
                LuaTok::FloorDiv => 4,
                LuaTok::Percent => 5,
                _ => 6,
            };
            f.instruction(&Instruction::I64Const(code));
            f.instruction(&Instruction::LocalGet(l_tmp));
            f.instruction(&Instruction::LocalGet(r_tmp));
            f.instruction(&Instruction::Call(st.helper(WasmGenHelper::Arith)));
        }
        LuaTok::Concat => {
            f.instruction(&Instruction::LocalGet(l_tmp));
            f.instruction(&Instruction::LocalGet(r_tmp));
            f.instruction(&Instruction::Call(st.helper(WasmGenHelper::Concat)));
        }
        other => {
            return Err(JitMutatorError::UnsupportedConstruct(format!(
                "unsupported binary op {other:?}"
            )));
        }
    }
    st.reload_cached_fuel(f);
    emit_check_abort(f, st);
    Ok(())
}

pub(super) fn emit_push_call_args(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    args: &[GeneralExpr],
) -> Result<u32, JitMutatorError> {
    let count_local = st.alloc_temp_i64();
    f.instruction(&Instruction::I64Const(0));
    f.instruction(&Instruction::LocalSet(count_local));
    let last_idx = args.len().saturating_sub(1);
    let mut staged_locals = Vec::with_capacity(args.len());
    let mut pushed_roots = 0usize;
    for (idx, arg) in args.iter().enumerate() {
        if idx == last_idx && matches!(arg, GeneralExpr::VarargFirst) {
            staged_locals.push((None, true, false));
        } else {
            let v_tmp = st.alloc_temp_i64();
            emit_expr(f, st, arg)?;
            f.instruction(&Instruction::LocalSet(v_tmp));
            let is_mr = idx == last_idx && is_multi_val_expr(arg);
            if args[(idx + 1)..].iter().any(super::wasm_expr_may_gc) {
                st.emit_temp_root_push_local(f, v_tmp);
                pushed_roots += 1;
            }
            staged_locals.push((Some(v_tmp), false, is_mr));
        }
    }
    st.emit_temp_root_pop(f, pushed_roots);
    for (v_opt, is_va, is_mr) in staged_locals {
        if is_va {
            f.instruction(&Instruction::LocalGet(count_local));
            f.instruction(&Instruction::LocalGet(st.ctx_local));
            f.instruction(&Instruction::I64Const(i64::from(st.num_params)));
            f.instruction(&Instruction::Call(st.helper(WasmGenHelper::PushVarargs)));
            f.instruction(&Instruction::I64Add);
            f.instruction(&Instruction::LocalSet(count_local));
        } else if let Some(v_tmp) = v_opt {
            if is_mr {
                f.instruction(&Instruction::LocalGet(count_local));
                f.instruction(&Instruction::LocalGet(st.ctx_local));
                f.instruction(&Instruction::LocalGet(v_tmp));
                f.instruction(&Instruction::Call(st.helper(WasmGenHelper::PushMultirets)));
                f.instruction(&Instruction::I64Add);
                f.instruction(&Instruction::LocalSet(count_local));
            } else {
                f.instruction(&Instruction::LocalGet(st.ctx_local));
                f.instruction(&Instruction::LocalGet(v_tmp));
                f.instruction(&Instruction::Call(st.helper(WasmGenHelper::PushArg)));
                f.instruction(&Instruction::LocalGet(count_local));
                f.instruction(&Instruction::I64Const(1));
                f.instruction(&Instruction::I64Add);
                f.instruction(&Instruction::LocalSet(count_local));
            }
        }
    }
    Ok(count_local)
}

fn emit_call(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    callee: &GeneralExpr,
    args: &[GeneralExpr],
) -> Result<(), JitMutatorError> {
    let callee_tmp = st.alloc_temp_i64();
    emit_expr(f, st, callee)?;
    f.instruction(&Instruction::LocalSet(callee_tmp));
    let args_gc = args.iter().any(super::wasm_expr_may_gc);
    let callee_flag =
        if args_gc { st.emit_temp_root_push_if_heap(f, callee_tmp, true) } else { None };

    let has_multi_tail = args.last().is_some_and(is_multi_val_expr);
    if args.len() <= 3 && !has_multi_tail {
        let mut arg_locals = [None; 3];
        let mut arg_flags: [Option<u32>; 3] = [None; 3];
        for (i, arg) in args.iter().enumerate() {
            let tmp = st.alloc_temp_i64();
            emit_expr(f, st, arg)?;
            f.instruction(&Instruction::LocalSet(tmp));
            if args[(i + 1)..].iter().any(super::wasm_expr_may_gc) {
                arg_flags[i] = st.emit_temp_root_push_if_heap(f, tmp, false);
            }
            arg_locals[i] = Some(tmp);
        }
        for flag in arg_flags.into_iter().rev() {
            st.emit_temp_root_pop_if(f, flag);
        }
        st.emit_temp_root_pop_if(f, callee_flag);
        emit_call_reg_fast(f, st, callee_tmp, args.len(), arg_locals);
        emit_check_abort(f, st);
        return Ok(());
    }

    let nargs_local = emit_push_call_args(f, st, args)?;
    st.emit_temp_root_pop_if(f, callee_flag);
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::LocalGet(callee_tmp));
    f.instruction(&Instruction::LocalGet(nargs_local));
    f.instruction(&Instruction::Call(st.helper(WasmGenHelper::Call)));
    emit_check_abort(f, st);
    Ok(())
}

fn emit_call_arg_slots(f: &mut Function, arg_locals: [Option<u32>; 3]) {
    for slot in arg_locals {
        if let Some(loc) = slot {
            f.instruction(&Instruction::LocalGet(loc));
        } else {
            f.instruction(&Instruction::I64Const(DYN_NIL as i64));
        }
    }
}

fn emit_call_reg_precheck(
    f: &mut Function,
    st: &WasmFuncEmit<'_>,
    callee_tmp: u32,
    cid: u32,
    ptrs: u32,
) {
    f.instruction(&Instruction::LocalGet(callee_tmp));
    f.instruction(&Instruction::I64Const(32));
    f.instruction(&Instruction::I64ShrU);
    f.instruction(&Instruction::I64Const(CLOSURE_TAG_HI));
    f.instruction(&Instruction::I64Eq);

    f.instruction(&Instruction::LocalGet(callee_tmp));
    f.instruction(&Instruction::I32WrapI64);
    f.instruction(&Instruction::LocalTee(cid));
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I32Load(mem_arg(JitMutatorContext::SUB_FUNC_COUNT_OFFSET, 2)));
    f.instruction(&Instruction::I32LtU);
    f.instruction(&Instruction::I32And);

    f.instruction(&Instruction::LocalGet(cid));
    f.instruction(&Instruction::I32Const(64));
    f.instruction(&Instruction::I32LtU);
    f.instruction(&Instruction::I32And);

    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I32Load(mem_arg(JitMutatorContext::SUB_FUNC_PTRS_PTR_OFFSET, 2)));
    f.instruction(&Instruction::LocalTee(ptrs));
    f.instruction(&Instruction::I32Const(0));
    f.instruction(&Instruction::I32Ne);
    f.instruction(&Instruction::I32And);
}

fn emit_call_reg_depth_fuel_guard(
    f: &mut Function,
    st: &WasmFuncEmit<'_>,
    cid: u32,
    depth: u32,
    next_fuel: u32,
) {
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I64Load(mem_arg(JitMutatorContext::SLOW_CALL_FUNC_MASK_OFFSET, 3)));
    f.instruction(&Instruction::LocalGet(cid));
    f.instruction(&Instruction::I64ExtendI32U);
    f.instruction(&Instruction::I64ShrU);
    f.instruction(&Instruction::I64Const(1));
    f.instruction(&Instruction::I64And);
    f.instruction(&Instruction::I64Eqz);

    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I32Load(mem_arg(JitMutatorContext::CALL_DEPTH_OFFSET, 2)));
    f.instruction(&Instruction::LocalTee(depth));
    f.instruction(&Instruction::I32Const(MAX_LUA_CALL_DEPTH as i32));
    f.instruction(&Instruction::I32LtU);
    f.instruction(&Instruction::I32And);

    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I64Load(mem_arg(JitMutatorContext::FUEL_OFFSET, 3)));
    f.instruction(&Instruction::I64Const(1));
    f.instruction(&Instruction::I64Sub);
    f.instruction(&Instruction::LocalTee(next_fuel));
    f.instruction(&Instruction::I64Const(0));
    f.instruction(&Instruction::I64GtS);
    f.instruction(&Instruction::I32And);

    // Bail to `jit_gen_call_reg` whenever any debug hook is active so call/return hooks fire.
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I32Load8U(mem_arg(JitMutatorContext::HOOK_MASK_OFFSET, 0)));
    f.instruction(&Instruction::I32Eqz);
    f.instruction(&Instruction::I32And);
}

/// Emits a direct Wasm `call_indirect` fast path for non-vararg, non-upvalue-unwinding Lua
/// sub-functions (`0..=3` arguments), falling back cleanly to `jit_gen_call_reg` on closures with
/// captured upvalues, builtins, host callbacks, `__call` metamethods, depth/fuel limits, or
/// interpreted sub-functions (`INTERP_SUBFUNC_BIT`).
fn emit_call_reg_fast(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    callee_tmp: u32,
    nargs: usize,
    arg_locals: [Option<u32>; 3],
) {
    let Some(type_index) = st.sub_fn_type_idx else {
        f.instruction(&Instruction::LocalGet(st.ctx_local));
        f.instruction(&Instruction::LocalGet(callee_tmp));
        f.instruction(&Instruction::I64Const(nargs as i64));
        emit_call_arg_slots(f, arg_locals);
        f.instruction(&Instruction::Call(st.helper(WasmGenHelper::CallReg)));
        return;
    };

    let (cid, ptrs, depth, fn_ptr) =
        (st.alloc_temp_i32(), st.alloc_temp_i32(), st.alloc_temp_i32(), st.alloc_temp_i32());
    let (next_fuel, res_tmp) = (st.alloc_temp_i64(), st.alloc_temp_i64());

    f.instruction(&Instruction::Block(BlockType::Result(ValType::I64)));
    emit_call_reg_precheck(f, st, callee_tmp, cid, ptrs);
    f.instruction(&Instruction::If(BlockType::Empty));
    emit_call_reg_depth_fuel_guard(f, st, cid, depth, next_fuel);
    f.instruction(&Instruction::If(BlockType::Empty));
    f.instruction(&Instruction::LocalGet(ptrs));
    f.instruction(&Instruction::LocalGet(cid));
    f.instruction(&Instruction::I32Const(2));
    f.instruction(&Instruction::I32Shl);
    f.instruction(&Instruction::I32Add);
    f.instruction(&Instruction::I32Load(mem_arg(0, 2)));
    f.instruction(&Instruction::LocalTee(fn_ptr));
    f.instruction(&Instruction::I32Const(0));
    f.instruction(&Instruction::I32GtS);
    f.instruction(&Instruction::If(BlockType::Empty));
    let trace_p = st.alloc_temp_i32();
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I32Load(mem_arg(JitMutatorContext::FRAME_TRACE_PTR_OFFSET, 2)));
    f.instruction(&Instruction::LocalTee(trace_p));
    f.instruction(&Instruction::I32Const(0));
    f.instruction(&Instruction::I32Ne);
    f.instruction(&Instruction::If(BlockType::Empty));
    f.instruction(&Instruction::LocalGet(trace_p));
    f.instruction(&Instruction::LocalGet(depth));
    f.instruction(&Instruction::I32Const(3));
    f.instruction(&Instruction::I32Shl);
    f.instruction(&Instruction::I32Add);
    f.instruction(&Instruction::LocalGet(cid));
    f.instruction(&Instruction::I64ExtendI32U);
    f.instruction(&Instruction::I64Store(mem_arg(0, 3)));
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::LocalGet(next_fuel));
    f.instruction(&Instruction::I64Store(mem_arg(JitMutatorContext::FUEL_OFFSET, 3)));
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::LocalGet(depth));
    f.instruction(&Instruction::I32Const(1));
    f.instruction(&Instruction::I32Add);
    f.instruction(&Instruction::I32Store(mem_arg(JitMutatorContext::CALL_DEPTH_OFFSET, 2)));
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    emit_call_arg_slots(f, arg_locals);
    f.instruction(&Instruction::I64Const(0));
    f.instruction(&Instruction::I64Const(nargs as i64));
    f.instruction(&Instruction::LocalGet(fn_ptr));
    f.instruction(&Instruction::CallIndirect { type_index, table_index: 0 });
    f.instruction(&Instruction::LocalSet(res_tmp));
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::LocalGet(depth));
    f.instruction(&Instruction::I32Store(mem_arg(JitMutatorContext::CALL_DEPTH_OFFSET, 2)));
    f.instruction(&Instruction::LocalGet(res_tmp));
    f.instruction(&Instruction::Br(3));
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::End);

    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::LocalGet(callee_tmp));
    f.instruction(&Instruction::I64Const(nargs as i64));
    emit_call_arg_slots(f, arg_locals);
    f.instruction(&Instruction::Call(st.helper(WasmGenHelper::CallReg)));
    f.instruction(&Instruction::End);
}

fn emit_builtin_call(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    name: &str,
    args: &[GeneralExpr],
) -> Result<(), JitMutatorError> {
    let Some(bid) = GeneralBuiltin::from_name(name) else {
        return Err(JitMutatorError::UnsupportedConstruct(format!("unknown builtin '{name}'")));
    };
    let bid_u64 = bid as u64;
    let needs_stack = matches!(bid, GeneralBuiltin::Pcall | GeneralBuiltin::Xpcall)
        || args.len() > 4
        || args.last().is_some_and(is_multi_val_expr);
    if !needs_stack {
        let mut arg_locals = [None; 4];
        let mut pushed = 0usize;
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
        let packed = ((args.len() as u64) << 32) | (bid_u64 & 0xFFFF_FFFF);
        f.instruction(&Instruction::LocalGet(st.ctx_local));
        f.instruction(&Instruction::I64Const(packed as i64));
        for slot in arg_locals {
            if let Some(loc) = slot {
                f.instruction(&Instruction::LocalGet(loc));
            } else {
                f.instruction(&Instruction::I64Const(DYN_NIL as i64));
            }
        }
        f.instruction(&Instruction::Call(st.helper(WasmGenHelper::BuiltinCallReg)));
        emit_check_abort(f, st);
        return Ok(());
    }

    let nargs_local = emit_push_call_args(f, st, args)?;
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I64Const(bid_u64 as i64));
    f.instruction(&Instruction::LocalGet(nargs_local));
    f.instruction(&Instruction::Call(st.helper(WasmGenHelper::BuiltinCall)));
    emit_check_abort(f, st);
    Ok(())
}
