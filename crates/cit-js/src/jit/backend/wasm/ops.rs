//! Numeric, bitwise, nullish, equality, and direct-call WebAssembly 2.0 instruction emission
//! for `cit-js` (`cit_js::jit::backend::wasm::ops`).

use cit::wasm::wasm_encoder::{BlockType, Function, Instruction, ValType};

use super::helpers::WasmJsHelper;
use super::{emit_bail, ir_type_to_wasm, WasmEmitCtx};
use crate::jit::backend::{BackendError, BAIL_SENTINEL};
use crate::jit::ir::{CalleeRef, IrType, Node, OpCode, ValueId};

/// Returns `true` when `op` is supported by the `cit-js` WebAssembly 2.0 + SIMD128 JIT backend.
#[must_use]
pub const fn is_wasm_supported_op(op: OpCode) -> bool {
    matches!(
        op,
        OpCode::ConstI32
            | OpCode::AddI32Ovf
            | OpCode::SubI32Ovf
            | OpCode::MulI32Ovf
            | OpCode::AddI32
            | OpCode::SubI32
            | OpCode::MulI32
            | OpCode::CmpLtI32
            | OpCode::CmpLeI32
            | OpCode::CmpGtI32
            | OpCode::CmpGeI32
            | OpCode::CmpEqI32
            | OpCode::CmpNeI32
            | OpCode::BitAndI32
            | OpCode::BitOrI32
            | OpCode::BitXorI32
            | OpCode::ShlI32
            | OpCode::ShrI32
            | OpCode::UshrI32
            | OpCode::ConstF64
            | OpCode::AddF64
            | OpCode::SubF64
            | OpCode::MulF64
            | OpCode::DivF64
            | OpCode::ModF64
            | OpCode::MathUnaryF64
            | OpCode::MathBinaryF64
            | OpCode::I32ToF64
            | OpCode::F64ToI32
            | OpCode::F64ToInt32
            | OpCode::CmpLtF64
            | OpCode::CmpLeF64
            | OpCode::CmpGtF64
            | OpCode::CmpGeF64
            | OpCode::CmpEqF64
            | OpCode::CmpNeF64
            | OpCode::NegF64
            | OpCode::NotBool
            | OpCode::NotF64
            | OpCode::Clz32
            | OpCode::FroundF64
            | OpCode::SqrtF64
            | OpCode::AbsF64
            | OpCode::ArrayLen
            | OpCode::Load
            | OpCode::Store
            | OpCode::LoadRaw
            | OpCode::StoreRaw
            | OpCode::Alloc
            | OpCode::ConstNull
            | OpCode::ConstUndefined
            | OpCode::IsNull
            | OpCode::IsUndefined
            | OpCode::IsNullOrUndefined
            | OpCode::GetField
            | OpCode::SetField
            | OpCode::CallDirect
            | OpCode::CmpStrictVal
            | OpCode::CmpLooseVal
            | OpCode::AsyncResolve
    )
}

pub(super) fn emit_i32_op(
    f: &mut Function,
    ctx: &mut WasmEmitCtx<'_>,
    iv: ValueId,
    node: &Node,
) -> Result<(), BackendError> {
    let dst = ctx.val_local(iv)?;
    let x_iv = node.operands()[0];
    let y_iv = node.operands()[1];
    match node.op {
        OpCode::AddI32Ovf | OpCode::SubI32Ovf | OpCode::MulI32Ovf
            if !ctx.func.is_overflow_proven(iv) =>
        {
            emit_i32_ovf_checked(f, ctx, node.op, x_iv, y_iv, dst)?;
            return Ok(());
        }
        OpCode::UshrI32 => {
            ctx.emit_val_get(f, x_iv)?;
            ctx.emit_val_get(f, y_iv)?;
            f.instruction(&Instruction::I32ShrU);
            f.instruction(&Instruction::F64ConvertI32U);
            f.instruction(&Instruction::LocalSet(dst));
            return Ok(());
        }
        _ => {}
    }
    ctx.emit_val_get(f, x_iv)?;
    ctx.emit_val_get(f, y_iv)?;
    let inst = match node.op {
        OpCode::AddI32 | OpCode::AddI32Ovf => Instruction::I32Add,
        OpCode::SubI32 | OpCode::SubI32Ovf => Instruction::I32Sub,
        OpCode::MulI32 | OpCode::MulI32Ovf => Instruction::I32Mul,
        OpCode::BitAndI32 => Instruction::I32And,
        OpCode::BitOrI32 => Instruction::I32Or,
        OpCode::BitXorI32 => Instruction::I32Xor,
        OpCode::ShlI32 => Instruction::I32Shl,
        OpCode::ShrI32 => Instruction::I32ShrS,
        OpCode::CmpLtI32 => Instruction::I32LtS,
        OpCode::CmpLeI32 => Instruction::I32LeS,
        OpCode::CmpGtI32 => Instruction::I32GtS,
        OpCode::CmpGeI32 => Instruction::I32GeS,
        OpCode::CmpEqI32 => Instruction::I32Eq,
        OpCode::CmpNeI32 => Instruction::I32Ne,
        other => return Err(BackendError::UnsupportedOp(other)),
    };
    f.instruction(&inst);
    f.instruction(&Instruction::LocalSet(dst));
    Ok(())
}

/// Exact signed 32-bit overflow check via 64-bit widening (`i64.extend_i32_s`).
fn emit_i32_ovf_checked(
    f: &mut Function,
    ctx: &WasmEmitCtx<'_>,
    op: OpCode,
    x_iv: ValueId,
    y_iv: ValueId,
    dst: u32,
) -> Result<(), BackendError> {
    let wide = ctx.val_scratch_i64;
    ctx.emit_val_get(f, x_iv)?;
    f.instruction(&Instruction::I64ExtendI32S);
    ctx.emit_val_get(f, y_iv)?;
    f.instruction(&Instruction::I64ExtendI32S);
    match op {
        OpCode::AddI32Ovf => f.instruction(&Instruction::I64Add),
        OpCode::SubI32Ovf => f.instruction(&Instruction::I64Sub),
        _ => f.instruction(&Instruction::I64Mul),
    };
    f.instruction(&Instruction::LocalTee(wide));
    f.instruction(&Instruction::I32WrapI64);
    f.instruction(&Instruction::LocalTee(dst));
    f.instruction(&Instruction::I64ExtendI32S);
    f.instruction(&Instruction::LocalGet(wide));
    f.instruction(&Instruction::I64Ne);
    f.instruction(&Instruction::If(BlockType::Empty));
    emit_bail(f, ctx);
    f.instruction(&Instruction::End);
    Ok(())
}

pub(super) fn emit_f64_op(
    f: &mut Function,
    ctx: &mut WasmEmitCtx<'_>,
    iv: ValueId,
    node: &Node,
) -> Result<(), BackendError> {
    let dst = ctx.val_local(iv)?;
    match node.op {
        OpCode::AddF64
        | OpCode::SubF64
        | OpCode::MulF64
        | OpCode::DivF64
        | OpCode::CmpLtF64
        | OpCode::CmpLeF64
        | OpCode::CmpGtF64
        | OpCode::CmpGeF64
        | OpCode::CmpEqF64
        | OpCode::CmpNeF64 => {
            ctx.emit_val_get(f, node.operands()[0])?;
            ctx.emit_val_get(f, node.operands()[1])?;
            let inst = match node.op {
                OpCode::AddF64 => Instruction::F64Add,
                OpCode::SubF64 => Instruction::F64Sub,
                OpCode::MulF64 => Instruction::F64Mul,
                OpCode::DivF64 => Instruction::F64Div,
                OpCode::CmpLtF64 => Instruction::F64Lt,
                OpCode::CmpLeF64 => Instruction::F64Le,
                OpCode::CmpGtF64 => Instruction::F64Gt,
                OpCode::CmpGeF64 => Instruction::F64Ge,
                OpCode::CmpEqF64 => Instruction::F64Eq,
                _ => Instruction::F64Ne,
            };
            f.instruction(&inst);
            f.instruction(&Instruction::LocalSet(dst));
        }
        OpCode::ModF64 => {
            ctx.emit_val_get(f, node.operands()[0])?;
            ctx.emit_val_get(f, node.operands()[1])?;
            f.instruction(&Instruction::Call(ctx.helper(WasmJsHelper::Fmod)?));
            f.instruction(&Instruction::LocalSet(dst));
        }
        OpCode::MathUnaryF64 => {
            ctx.emit_val_get(f, node.operands()[0])?;
            ctx.emit_val_get(f, node.operands()[1])?;
            f.instruction(&Instruction::Call(ctx.helper(WasmJsHelper::MathUnary)?));
            f.instruction(&Instruction::LocalSet(dst));
        }
        OpCode::MathBinaryF64 => {
            ctx.emit_val_get(f, node.operands()[0])?;
            ctx.emit_val_get(f, node.operands()[1])?;
            ctx.emit_val_get(f, node.operands()[2])?;
            f.instruction(&Instruction::Call(ctx.helper(WasmJsHelper::MathBinary)?));
            f.instruction(&Instruction::LocalSet(dst));
        }
        OpCode::I32ToF64 => {
            ctx.emit_val_get(f, node.operands()[0])?;
            f.instruction(&Instruction::F64ConvertI32S);
            f.instruction(&Instruction::LocalSet(dst));
        }
        OpCode::F64ToI32 => {
            ctx.emit_val_get(f, node.operands()[0])?;
            f.instruction(&Instruction::I32TruncSatF64S);
            f.instruction(&Instruction::LocalSet(dst));
        }
        OpCode::F64ToInt32 => emit_f64_to_int32(f, ctx, node.operands()[0], dst)?,
        OpCode::NegF64 | OpCode::AbsF64 | OpCode::SqrtF64 | OpCode::FroundF64 | OpCode::NotF64 => {
            emit_f64_unary(f, ctx, node.op, node.operands()[0], dst)?;
        }
        other => return Err(BackendError::UnsupportedOp(other)),
    }
    Ok(())
}

fn emit_f64_unary(
    f: &mut Function,
    ctx: &WasmEmitCtx<'_>,
    op: OpCode,
    src_iv: ValueId,
    dst: u32,
) -> Result<(), BackendError> {
    ctx.emit_val_get(f, src_iv)?;
    match op {
        OpCode::NegF64 => {
            f.instruction(&Instruction::F64Neg);
        }
        OpCode::AbsF64 => {
            f.instruction(&Instruction::F64Abs);
        }
        OpCode::SqrtF64 => {
            f.instruction(&Instruction::F64Sqrt);
        }
        OpCode::FroundF64 => {
            f.instruction(&Instruction::F32DemoteF64);
            f.instruction(&Instruction::F64PromoteF32);
        }
        OpCode::NotF64 => {
            f.instruction(&Instruction::LocalTee(ctx.val_scratch_f64));
            f.instruction(&Instruction::F64Const(0.0.into()));
            f.instruction(&Instruction::F64Eq);
            f.instruction(&Instruction::LocalGet(ctx.val_scratch_f64));
            f.instruction(&Instruction::LocalGet(ctx.val_scratch_f64));
            f.instruction(&Instruction::F64Ne);
            f.instruction(&Instruction::I32Or);
        }
        other => return Err(BackendError::UnsupportedOp(other)),
    }
    f.instruction(&Instruction::LocalSet(dst));
    Ok(())
}

/// Returns `true` when `src_iv` is guaranteed to hold a finite integral `f64` strictly inside
/// `[-2^62, 2^62]` (e.g., `AddF64`/`SubF64`/`MulF64` of `I32ToF64` operands), so ECMAScript
/// `ToInt32` simplifies to `i64.trunc_sat_f64_s` + `i32.wrap_i64`.
fn is_exact_int64_f64_expr(func: &crate::jit::ir::IrFunction, src_iv: ValueId) -> bool {
    let Some(node) = func.node(src_iv) else {
        return false;
    };
    let is_i32_cast = |v: ValueId| func.node(v).is_some_and(|n| n.op == OpCode::I32ToF64);
    matches!(node.op, OpCode::AddF64 | OpCode::SubF64 | OpCode::MulF64)
        && node.operands().len() == 2
        && is_i32_cast(node.operands()[0])
        && is_i32_cast(node.operands()[1])
}

/// Fast-path ECMAScript `ToInt32(x)`: uses 2-instruction `i64.trunc_sat_f64_s + i32.wrap_i64`
/// for bounded `i32*i32` doubles, inline `i32.trunc_sat_f64_s` when `|x| < 2^31`, and
/// `boajit_wasm_to_int32` for out-of-range/huge doubles.
fn emit_f64_to_int32(
    f: &mut Function,
    ctx: &WasmEmitCtx<'_>,
    src_iv: ValueId,
    dst: u32,
) -> Result<(), BackendError> {
    if is_exact_int64_f64_expr(ctx.func, src_iv) {
        ctx.emit_val_get(f, src_iv)?;
        f.instruction(&Instruction::I64TruncSatF64S);
        f.instruction(&Instruction::I32WrapI64);
        f.instruction(&Instruction::LocalSet(dst));
        return Ok(());
    }
    let x = ctx.val_scratch_f64;
    ctx.emit_val_get(f, src_iv)?;
    f.instruction(&Instruction::LocalTee(x));
    f.instruction(&Instruction::F64Abs);
    f.instruction(&Instruction::F64Const(2_147_483_648.0.into()));
    f.instruction(&Instruction::F64Lt);
    f.instruction(&Instruction::If(BlockType::Result(ValType::I32)));
    f.instruction(&Instruction::LocalGet(x));
    f.instruction(&Instruction::I32TruncSatF64S);
    f.instruction(&Instruction::Else);
    f.instruction(&Instruction::LocalGet(x));
    f.instruction(&Instruction::Call(ctx.helper(WasmJsHelper::ToInt32)?));
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::LocalSet(dst));
    Ok(())
}

pub(super) fn emit_nullish_and_cmp_val_op(
    f: &mut Function,
    ctx: &WasmEmitCtx<'_>,
    iv: ValueId,
    node: &Node,
) -> Result<(), BackendError> {
    let dst = ctx.val_local(iv)?;
    match node.op {
        OpCode::IsNull => {
            ctx.emit_val_get(f, node.operands()[0])?;
            f.instruction(&Instruction::I64Const(1));
            f.instruction(&Instruction::I64Eq);
        }
        OpCode::IsUndefined => {
            ctx.emit_val_get(f, node.operands()[0])?;
            f.instruction(&Instruction::I64Eqz);
        }
        OpCode::IsNullOrUndefined => {
            ctx.emit_val_get(f, node.operands()[0])?;
            f.instruction(&Instruction::I64Const(1));
            f.instruction(&Instruction::I64LeU);
        }
        OpCode::CmpStrictVal | OpCode::CmpLooseVal => {
            emit_val_equality(f, ctx, node)?;
        }
        other => return Err(BackendError::UnsupportedOp(other)),
    }
    f.instruction(&Instruction::LocalSet(dst));
    Ok(())
}

fn emit_val_equality(
    f: &mut Function,
    ctx: &WasmEmitCtx<'_>,
    node: &Node,
) -> Result<(), BackendError> {
    let a_iv = node.operands()[0];
    let b_iv = node.operands()[1];
    let ty0 = ctx.func.value_type(a_iv);
    let ty1 = ctx.func.value_type(b_iv);
    let same_kind = ty0 == ty1
        || (matches!(ty0, IrType::Val | IrType::Ptr(_))
            && matches!(ty1, IrType::Val | IrType::Ptr(_)));
    if !same_kind {
        f.instruction(&Instruction::I32Const(0));
        return Ok(());
    }
    match (ty0, ty1) {
        (IrType::Val | IrType::Ptr(_), IrType::Val | IrType::Ptr(_))
            if node.op == OpCode::CmpLooseVal =>
        {
            ctx.emit_val_get(f, a_iv)?;
            ctx.emit_val_get(f, b_iv)?;
            f.instruction(&Instruction::I64Eq);
            ctx.emit_val_get(f, a_iv)?;
            f.instruction(&Instruction::I64Const(1));
            f.instruction(&Instruction::I64LeU);
            ctx.emit_val_get(f, b_iv)?;
            f.instruction(&Instruction::I64Const(1));
            f.instruction(&Instruction::I64LeU);
            f.instruction(&Instruction::I32And);
            f.instruction(&Instruction::I32Or);
        }
        (IrType::Val | IrType::Ptr(_), IrType::Val | IrType::Ptr(_)) => {
            ctx.emit_val_get(f, a_iv)?;
            ctx.emit_val_get(f, b_iv)?;
            f.instruction(&Instruction::I64Eq);
        }
        (IrType::I32, IrType::I32) | (IrType::Bool, IrType::Bool) => {
            ctx.emit_val_get(f, a_iv)?;
            ctx.emit_val_get(f, b_iv)?;
            f.instruction(&Instruction::I32Eq);
        }
        (IrType::F64, IrType::F64) => {
            ctx.emit_val_get(f, a_iv)?;
            ctx.emit_val_get(f, b_iv)?;
            f.instruction(&Instruction::F64Eq);
        }
        _ => {
            f.instruction(&Instruction::I32Const(0));
        }
    }
    Ok(())
}

/// Emits a direct intra-module Wasm `call` to a compiled callee returning Wasm 2.0 multi-value
/// `(status: i64, fp: f64)`, propagating any `BAIL_SENTINEL` cleanly.
pub(super) fn emit_call_direct(
    f: &mut Function,
    ctx: &mut WasmEmitCtx<'_>,
    iv: ValueId,
    node: &Node,
) -> Result<(), BackendError> {
    let Some(CalleeRef::Direct { callee_id, sig }) = ctx.func.callee_ref(iv) else {
        return Err(BackendError::UnsupportedShape("wasm: CallDirect requires Direct callee ref"));
    };
    let Some(&callee_fn_idx) = ctx.callee_fn_indices.get(callee_id) else {
        return Err(BackendError::UnsupportedShape(
            "wasm: CallDirect target not present in module",
        ));
    };
    let args = node.operands();
    if args.len() != sig.params.len() {
        return Err(BackendError::UnsupportedShape("wasm: CallDirect arg count mismatch"));
    }
    if let Some(depth_local) = ctx.call_depth_local {
        f.instruction(&Instruction::LocalGet(depth_local));
        f.instruction(&Instruction::I32Const(crate::jit::exec_budget::MAX_NATIVE_CALL_DEPTH));
        f.instruction(&Instruction::I32GeU);
        f.instruction(&Instruction::If(BlockType::Empty));
        emit_bail(f, ctx);
        f.instruction(&Instruction::End);
    }
    for (&arg_iv, &param_ty) in args.iter().zip(sig.params.iter()) {
        let arg_ty = ctx.func.value_type(arg_iv);
        if ir_type_to_wasm(arg_ty) != ir_type_to_wasm(param_ty) {
            return Err(BackendError::UnsupportedShape("wasm: CallDirect arg type mismatch"));
        }
        ctx.emit_val_get(f, arg_iv)?;
    }
    if let Some(depth_local) = ctx.call_depth_local {
        f.instruction(&Instruction::LocalGet(depth_local));
        f.instruction(&Instruction::I32Const(1));
        f.instruction(&Instruction::I32Add);
    } else {
        f.instruction(&Instruction::I32Const(1));
    }
    f.instruction(&Instruction::Call(callee_fn_idx));
    let fp_tmp = ctx.val_scratch_f64;
    let st_tmp = ctx.val_scratch_i64;
    f.instruction(&Instruction::LocalSet(fp_tmp));
    f.instruction(&Instruction::LocalTee(st_tmp));
    f.instruction(&Instruction::I64Const(BAIL_SENTINEL as i64));
    f.instruction(&Instruction::I64And);
    f.instruction(&Instruction::I64Const(0));
    f.instruction(&Instruction::I64Ne);
    f.instruction(&Instruction::If(BlockType::Empty));
    emit_bail(f, ctx);
    f.instruction(&Instruction::End);

    let dst = ctx.val_local(iv)?;
    match node.ty {
        IrType::I32 | IrType::Bool => {
            f.instruction(&Instruction::LocalGet(st_tmp));
            f.instruction(&Instruction::I32WrapI64);
        }
        IrType::F64 => {
            f.instruction(&Instruction::LocalGet(fp_tmp));
        }
        IrType::Val | IrType::Ptr(_) => {
            f.instruction(&Instruction::LocalGet(st_tmp));
        }
    }
    f.instruction(&Instruction::LocalSet(dst));
    Ok(())
}
