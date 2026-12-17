//! Inline WebAssembly 2.0 `int48` and IEEE-754 `f64` binary arithmetic, bitwise, div/mod, and
//! comparison fast-path emitters for [`super::expr`].

use cit::wasm::wasm_encoder::{BlockType, Function, Instruction, ValType};

use super::expr::{
    emit_box_int_guard, emit_check_abort, emit_expr, emit_is_int48, emit_unbox_int48,
};
use super::helpers::WasmGenHelper;
use super::WasmFuncEmit;
use crate::jit::mutator_jit::general::{
    encode_inline_int, fits_inline_int, GeneralExpr, DYN_FALSE, DYN_TRUE, INT48_PREFIX_VAL,
    NAN_TAG_START,
};
use crate::jit::mutator_jit::lua_parser::LuaTok;
use crate::jit::mutator_jit::JitMutatorError;

#[derive(Clone, Copy)]
pub(super) enum IntOperand {
    Const(i64),
    Local(u32),
}

impl IntOperand {
    fn emit_get_dyn(self, f: &mut Function) {
        match self {
            Self::Const(c) => f.instruction(&Instruction::I64Const(encode_inline_int(c) as i64)),
            Self::Local(l) => f.instruction(&Instruction::LocalGet(l)),
        };
    }

    fn emit_get_raw_i64(self, f: &mut Function) {
        match self {
            Self::Const(c) => {
                f.instruction(&Instruction::I64Const(c));
            }
            Self::Local(l) => emit_unbox_int48(f, l),
        }
    }
}

#[inline]
const fn const_unboxed_int(expr: &GeneralExpr) -> Option<i64> {
    if let GeneralExpr::Int(v) = expr {
        if fits_inline_int(*v) {
            return Some(*v);
        }
    }
    None
}

fn eval_int_operands(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    lhs: &GeneralExpr,
    rhs: &GeneralExpr,
) -> Result<(IntOperand, IntOperand), JitMutatorError> {
    let l_op = if let Some(c) = const_unboxed_int(lhs) {
        IntOperand::Const(c)
    } else {
        let tmp = st.alloc_temp_i64();
        emit_expr(f, st, lhs)?;
        f.instruction(&Instruction::LocalSet(tmp));
        IntOperand::Local(tmp)
    };
    let r_op = if let Some(c) = const_unboxed_int(rhs) {
        IntOperand::Const(c)
    } else {
        let root_flag = match l_op {
            IntOperand::Local(lt) if super::wasm_expr_may_gc(rhs) => {
                st.emit_temp_root_push_if_heap(f, lt, false)
            }
            _ => None,
        };
        let tmp = st.alloc_temp_i64();
        emit_expr(f, st, rhs)?;
        f.instruction(&Instruction::LocalSet(tmp));
        st.emit_temp_root_pop_if(f, root_flag);
        IntOperand::Local(tmp)
    };
    Ok((l_op, r_op))
}

fn emit_both_int48_guard(f: &mut Function, l_op: IntOperand, r_op: IntOperand) {
    match (l_op, r_op) {
        (IntOperand::Const(_), IntOperand::Const(_)) => {
            f.instruction(&Instruction::I32Const(1));
        }
        (IntOperand::Local(l), IntOperand::Const(_)) => emit_is_int48(f, l),
        (IntOperand::Const(_), IntOperand::Local(r)) => emit_is_int48(f, r),
        (IntOperand::Local(l), IntOperand::Local(r)) => {
            emit_is_int48(f, l);
            emit_is_int48(f, r);
            f.instruction(&Instruction::I32And);
        }
    }
}

fn emit_is_float_op(f: &mut Function, op: IntOperand) {
    match op {
        IntOperand::Const(_) => {
            f.instruction(&Instruction::I32Const(0));
        }
        IntOperand::Local(l) => {
            f.instruction(&Instruction::LocalGet(l));
            f.instruction(&Instruction::I64Const(NAN_TAG_START as i64));
            f.instruction(&Instruction::I64LtU);
        }
    }
}

fn emit_is_int48_op(f: &mut Function, op: IntOperand) {
    match op {
        IntOperand::Const(_) => {
            f.instruction(&Instruction::I32Const(1));
        }
        IntOperand::Local(l) => emit_is_int48(f, l),
    }
}

fn emit_inline_num_to_f64(f: &mut Function, op: IntOperand, is_flt_loc: u32) {
    match op {
        IntOperand::Const(c) => {
            f.instruction(&Instruction::F64Const((c as f64).into()));
        }
        IntOperand::Local(l) => {
            f.instruction(&Instruction::LocalGet(is_flt_loc));
            f.instruction(&Instruction::If(BlockType::Result(ValType::F64)));
            f.instruction(&Instruction::LocalGet(l));
            f.instruction(&Instruction::F64ReinterpretI64);
            f.instruction(&Instruction::Else);
            emit_unbox_int48(f, l);
            f.instruction(&Instruction::F64ConvertI64S);
            f.instruction(&Instruction::End);
        }
    }
}

fn emit_inline_f64_or_host_arith(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    op: &LuaTok,
    l_op: IntOperand,
    r_op: IntOperand,
) {
    let l_flt = st.alloc_temp_i32();
    let r_flt = st.alloc_temp_i32();
    let raw_tmp = st.alloc_temp_i64();

    emit_is_float_op(f, l_op);
    f.instruction(&Instruction::LocalTee(l_flt));
    emit_is_int48_op(f, l_op);
    f.instruction(&Instruction::I32Or);

    emit_is_float_op(f, r_op);
    f.instruction(&Instruction::LocalTee(r_flt));
    emit_is_int48_op(f, r_op);
    f.instruction(&Instruction::I32Or);
    f.instruction(&Instruction::I32And);

    f.instruction(&Instruction::If(BlockType::Result(ValType::I64)));
    emit_inline_num_to_f64(f, l_op, l_flt);
    emit_inline_num_to_f64(f, r_op, r_flt);
    match op {
        LuaTok::Plus => f.instruction(&Instruction::F64Add),
        LuaTok::Minus => f.instruction(&Instruction::F64Sub),
        LuaTok::Star => f.instruction(&Instruction::F64Mul),
        _ => f.instruction(&Instruction::F64Div),
    };
    super::table_loops::emit_wasm_box_f64_on_stack(f, raw_tmp);
    f.instruction(&Instruction::Else);
    let code = match op {
        LuaTok::Plus => 0,
        LuaTok::Minus => 1,
        LuaTok::Star => 2,
        _ => 3,
    };
    st.sync_cached_fuel(f);
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I64Const(code));
    l_op.emit_get_dyn(f);
    r_op.emit_get_dyn(f);
    f.instruction(&Instruction::Call(st.helper(WasmGenHelper::Arith)));
    st.reload_cached_fuel(f);
    emit_check_abort(f, st);
    f.instruction(&Instruction::End);
}

/// Emit inline Wasm IEEE-754 float division (`/`), handling floats and `int48` inline.
pub(super) fn emit_inline_float_div(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    lhs: &GeneralExpr,
    rhs: &GeneralExpr,
) -> Result<(), JitMutatorError> {
    let (l_op, r_op) = eval_int_operands(f, st, lhs, rhs)?;
    emit_inline_f64_or_host_arith(f, st, &LuaTok::Slash, l_op, r_op);
    Ok(())
}

fn emit_bitop_slow(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    op: &LuaTok,
    l_op: IntOperand,
    r_op: IntOperand,
) {
    let code = match op {
        LuaTok::Amp => 0,
        LuaTok::Pipe => 1,
        LuaTok::Tilde => 2,
        LuaTok::Shl => 3,
        _ => 4,
    };
    st.sync_cached_fuel(f);
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I64Const(code));
    l_op.emit_get_dyn(f);
    r_op.emit_get_dyn(f);
    f.instruction(&Instruction::Call(st.helper(WasmGenHelper::Bitop)));
    st.reload_cached_fuel(f);
    emit_check_abort(f, st);
}

/// Emit inline Wasm `int48` + IEEE-754 `f64` fast paths for `+`, `-`, `*`, `&`, `|`, `^`, `<<`, `>>`.
pub(super) fn emit_inline_int_binop(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    op: &LuaTok,
    lhs: &GeneralExpr,
    rhs: &GeneralExpr,
) -> Result<(), JitMutatorError> {
    let (l_op, r_op) = eval_int_operands(f, st, lhs, rhs)?;
    let is_shift = matches!(op, LuaTok::Shl | LuaTok::Shr);

    if is_shift && matches!(r_op, IntOperand::Const(c) if !(0..64).contains(&c)) {
        emit_bitop_slow(f, st, op, l_op, r_op);
        return Ok(());
    }

    let r_shift_raw = if is_shift {
        if let IntOperand::Local(r_loc) = r_op {
            let tmp = st.alloc_temp_i64();
            f.instruction(&Instruction::LocalGet(r_loc));
            f.instruction(&Instruction::I64Const(INT48_PREFIX_VAL as i64));
            f.instruction(&Instruction::I64Sub);
            f.instruction(&Instruction::LocalSet(tmp));
            Some(tmp)
        } else {
            None
        }
    } else {
        None
    };

    if is_shift {
        emit_is_int48_op(f, l_op);
        if let Some(r_raw) = r_shift_raw {
            f.instruction(&Instruction::LocalGet(r_raw));
            f.instruction(&Instruction::I64Const(64));
            f.instruction(&Instruction::I64LtU);
            f.instruction(&Instruction::I32And);
        }
    } else {
        emit_both_int48_guard(f, l_op, r_op);
    }

    f.instruction(&Instruction::If(BlockType::Result(ValType::I64)));
    match op {
        LuaTok::Amp => {
            l_op.emit_get_dyn(f);
            r_op.emit_get_dyn(f);
            f.instruction(&Instruction::I64And);
        }
        LuaTok::Pipe => {
            l_op.emit_get_dyn(f);
            r_op.emit_get_dyn(f);
            f.instruction(&Instruction::I64Or);
        }
        LuaTok::Tilde => {
            l_op.emit_get_dyn(f);
            r_op.emit_get_dyn(f);
            f.instruction(&Instruction::I64Xor);
            f.instruction(&Instruction::I64Const(INT48_PREFIX_VAL as i64));
            f.instruction(&Instruction::I64Or);
        }
        _ => {
            l_op.emit_get_raw_i64(f);
            if let Some(r_raw) = r_shift_raw {
                f.instruction(&Instruction::LocalGet(r_raw));
            } else {
                r_op.emit_get_raw_i64(f);
            }
            match op {
                LuaTok::Plus => f.instruction(&Instruction::I64Add),
                LuaTok::Minus => f.instruction(&Instruction::I64Sub),
                LuaTok::Star => f.instruction(&Instruction::I64Mul),
                LuaTok::Shl => f.instruction(&Instruction::I64Shl),
                _ => f.instruction(&Instruction::I64ShrU),
            };
            let res_tmp = st.alloc_temp_i64();
            f.instruction(&Instruction::LocalSet(res_tmp));
            emit_box_int_guard(f, st, res_tmp);
        }
    }
    f.instruction(&Instruction::Else);
    if matches!(op, LuaTok::Plus | LuaTok::Minus | LuaTok::Star) {
        emit_inline_f64_or_host_arith(f, st, op, l_op, r_op);
    } else {
        emit_bitop_slow(f, st, op, l_op, r_op);
    }
    f.instruction(&Instruction::End);
    Ok(())
}

/// Inline Wasm fast path for `lhs // d` and `lhs % d` when `0 <= lhs < 2^46` and `1 <= d < 2^47`.
pub(super) fn emit_inline_divmod_const(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    op: &LuaTok,
    lhs: &GeneralExpr,
    d: i64,
) -> Result<(), JitMutatorError> {
    let l_tmp = st.alloc_temp_i64();
    let l_raw = st.alloc_temp_i64();
    emit_expr(f, st, lhs)?;
    f.instruction(&Instruction::LocalTee(l_tmp));
    f.instruction(&Instruction::I64Const(INT48_PREFIX_VAL as i64));
    f.instruction(&Instruction::I64Sub);
    f.instruction(&Instruction::LocalTee(l_raw));
    f.instruction(&Instruction::I64Const(46));
    f.instruction(&Instruction::I64ShrU);
    f.instruction(&Instruction::I64Eqz);
    f.instruction(&Instruction::If(BlockType::Result(ValType::I64)));
    f.instruction(&Instruction::LocalGet(l_raw));
    if (d as u64).is_power_of_two() {
        if matches!(op, LuaTok::FloorDiv) {
            f.instruction(&Instruction::I64Const(i64::from((d as u64).trailing_zeros())));
            f.instruction(&Instruction::I64ShrU);
        } else {
            f.instruction(&Instruction::I64Const(d - 1));
            f.instruction(&Instruction::I64And);
        }
    } else {
        f.instruction(&Instruction::I64Const(d));
        if matches!(op, LuaTok::FloorDiv) {
            f.instruction(&Instruction::I64DivU);
        } else {
            f.instruction(&Instruction::I64RemU);
        }
    }
    f.instruction(&Instruction::I64Const(INT48_PREFIX_VAL as i64));
    f.instruction(&Instruction::I64Or);
    f.instruction(&Instruction::Else);
    let code = if matches!(op, LuaTok::FloorDiv) { 4 } else { 5 };
    st.sync_cached_fuel(f);
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I64Const(code));
    f.instruction(&Instruction::LocalGet(l_tmp));
    f.instruction(&Instruction::I64Const(encode_inline_int(d) as i64));
    f.instruction(&Instruction::Call(st.helper(WasmGenHelper::Arith)));
    st.reload_cached_fuel(f);
    emit_check_abort(f, st);
    f.instruction(&Instruction::End);
    Ok(())
}

/// Emit inline Wasm `int48`, IEEE-754 `f64`, and mixed `float`/`int48` comparisons.
pub(super) fn emit_inline_int_cmp(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    op: &LuaTok,
    lhs: &GeneralExpr,
    rhs: &GeneralExpr,
) -> Result<(), JitMutatorError> {
    let (l_op, r_op) = eval_int_operands(f, st, lhs, rhs)?;
    let l_flt = st.alloc_temp_i32();
    let r_flt = st.alloc_temp_i32();
    emit_both_int48_guard(f, l_op, r_op);
    f.instruction(&Instruction::If(BlockType::Result(ValType::I64)));
    f.instruction(&Instruction::I64Const(DYN_TRUE as i64));
    f.instruction(&Instruction::I64Const(DYN_FALSE as i64));
    if matches!(op, LuaTok::EqEq | LuaTok::TildeEq) {
        l_op.emit_get_dyn(f);
        r_op.emit_get_dyn(f);
    } else {
        l_op.emit_get_raw_i64(f);
        r_op.emit_get_raw_i64(f);
    }
    match op {
        LuaTok::EqEq => f.instruction(&Instruction::I64Eq),
        LuaTok::TildeEq => f.instruction(&Instruction::I64Ne),
        LuaTok::Lt => f.instruction(&Instruction::I64LtS),
        LuaTok::LtEq => f.instruction(&Instruction::I64LeS),
        LuaTok::Gt => f.instruction(&Instruction::I64GtS),
        _ => f.instruction(&Instruction::I64GeS),
    };
    f.instruction(&Instruction::Select);
    f.instruction(&Instruction::Else);
    emit_is_float_op(f, l_op);
    f.instruction(&Instruction::LocalTee(l_flt));
    emit_is_int48_op(f, l_op);
    f.instruction(&Instruction::I32Or);
    emit_is_float_op(f, r_op);
    f.instruction(&Instruction::LocalTee(r_flt));
    emit_is_int48_op(f, r_op);
    f.instruction(&Instruction::I32Or);
    f.instruction(&Instruction::I32And);
    f.instruction(&Instruction::If(BlockType::Result(ValType::I64)));
    f.instruction(&Instruction::I64Const(DYN_TRUE as i64));
    f.instruction(&Instruction::I64Const(DYN_FALSE as i64));
    emit_inline_num_to_f64(f, l_op, l_flt);
    emit_inline_num_to_f64(f, r_op, r_flt);
    match op {
        LuaTok::EqEq => f.instruction(&Instruction::F64Eq),
        LuaTok::TildeEq => f.instruction(&Instruction::F64Ne),
        LuaTok::Lt => f.instruction(&Instruction::F64Lt),
        LuaTok::LtEq => f.instruction(&Instruction::F64Le),
        LuaTok::Gt => f.instruction(&Instruction::F64Gt),
        _ => f.instruction(&Instruction::F64Ge),
    };
    f.instruction(&Instruction::Select);
    f.instruction(&Instruction::Else);
    let code = match op {
        LuaTok::EqEq => 0,
        LuaTok::TildeEq => 1,
        LuaTok::Lt => 2,
        LuaTok::LtEq => 3,
        LuaTok::Gt => 4,
        _ => 5,
    };
    st.sync_cached_fuel(f);
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I64Const(code));
    l_op.emit_get_dyn(f);
    r_op.emit_get_dyn(f);
    f.instruction(&Instruction::Call(st.helper(WasmGenHelper::Cmp)));
    st.reload_cached_fuel(f);
    emit_check_abort(f, st);
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::End);
    Ok(())
}
