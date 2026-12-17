//! Tier-2 WebAssembly 2.0 + SIMD128 (`v128`) JIT backend for `cit-js` (`cit_js::jit::backend::wasm`).
//!
//! Lowers optimized, verifier-checked [`IrFunction`] SSA (plus all direct callees in a unit) into
//! a single compact binary `.wasm` module via [`cit::wasm::WasmJitModuleBuilder`]:
//! - Main unit exports `"main"` with uniform `extern "C" fn([u64; N], *mut NativeRet)` ABI
//!   matching [`crate::jit::tiering::CachedCode`] on `wasm32`.
//! - Intra-module direct callees (`OpCode::CallDirect`) use native Wasm 2.0 multi-value returns
//!   `(status: i64, fp: f64)` with zero memory spills and full host-JIT inlining.
//! - Counted stride-1 `Float64Array` / `Int32Array` loops auto-vectorize to Wasm `v128` (`f64x2` /
//!   `i32x4`) instructions.
//! - Available on ALL targets (native 64-bit and `wasm32`) so emitted `.wasm` binaries can be
//!   offline-validated via `wasm-tools validate` in native unit tests and dynamically executed via
//!   [`cit::wasm::WasmJitSlot`] on `wasm32`.

mod cfg;
mod heap;
mod helpers;
mod ops;
mod simd;
#[cfg(all(test, not(target_family = "wasm")))]
mod tests;

use cit::sandbox::FunctionKind;
use cit::wasm::mem_arg;
use cit::wasm::wasm_encoder::{BlockType, Function, Instruction, ValType};
use cit::wasm::{BuiltWasmJitModule, WasmJitModuleBuilder};
use rustc_hash::FxHashMap;

use self::cfg::try_emit_structured_cfg;
use self::heap::emit_heap_op;
use self::helpers::{WasmJsHelper, WasmJsHelperIds};
use self::ops::{
    emit_call_direct, emit_f64_op, emit_i32_op, emit_nullish_and_cmp_val_op, is_wasm_supported_op,
};
use self::simd::{detect_wasm_simd_plan, emit_wasm_simd_prologue, WasmSimdPlan};
use super::{
    expected_value_tag, safepoint_live_sets, BackendError, BackendId, CodegenBackend, EmittedCode,
    EntryGuardPlan, NativeRet, StackMapRecord, TargetArch, BAIL_SENTINEL,
};
use crate::jit::ir::{
    BlockId, CalleeId, ConstValue, IrFunction, IrType, OpCode, Terminator, ValueId,
};
use crate::value::{JitValue, ValueTag};

const RET_STATUS_OFF: u64 = NativeRet::STATUS_OFFSET as u64;
const RET_FP_OFF: u64 = NativeRet::FP_OFFSET as u64;

/// Tier-2 WebAssembly 2.0 + SIMD128 optimizing codegen backend.
#[derive(Debug, Default, Clone, Copy)]
pub struct WasmBackend;

impl WasmBackend {
    /// Creates a new [`WasmBackend`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Returns `true` iff every instruction in `func` is supported by the Wasm 2.0 backend.
    #[must_use]
    pub fn supports_function(&self, func: &IrFunction) -> bool {
        func.blocks().iter().all(|b| {
            b.insts().iter().all(|&iv| func.node(iv).is_none_or(|n| is_wasm_supported_op(n.op)))
        })
    }
}

/// Builds deterministic ascending [`StackMapRecord`]s for all `MayGC` safepoints in `func`.
pub(crate) fn wasm_stackmaps_for_func(func: &IrFunction) -> Vec<StackMapRecord> {
    let live_sets = safepoint_live_sets(func);
    if live_sets.is_empty() {
        return Vec::new();
    }
    let mut records = Vec::with_capacity(live_sets.len());
    let mut offset = 0u32;
    for block in func.blocks() {
        for &iv in block.insts() {
            if let Some(roots) = live_sets.get(&iv.0) {
                records.push(StackMapRecord { code_offset: offset, live_values: roots.clone() });
                offset = offset.saturating_add(1);
            }
        }
    }
    records
}

impl CodegenBackend for WasmBackend {
    fn arch(&self) -> TargetArch {
        TargetArch::Wasm32
    }

    fn id(&self) -> BackendId {
        BackendId::Wasm
    }

    fn supports(&self, op: OpCode) -> bool {
        is_wasm_supported_op(op)
    }

    fn emit(&self, func: &IrFunction) -> Result<EmittedCode, BackendError> {
        let built = build_wasm_unit_module(func, &[])?;
        Ok(EmittedCode {
            backend: BackendId::Wasm,
            arch: TargetArch::Wasm32,
            code: built.wasm_bytes,
            holes: Vec::new(),
            stackmaps: wasm_stackmaps_for_func(func),
            entry_guards: EntryGuardPlan {
                guards: func.entry_guards().to_vec(),
                bail_trampoline_offset: None,
            },
            deopt_table: crate::jit::deopt::DeoptTable::new(),
        })
    }
}

#[inline]
const fn ir_type_to_wasm(ty: IrType) -> ValType {
    match ty {
        IrType::I32 | IrType::Bool => ValType::I32,
        IrType::F64 => ValType::F64,
        IrType::Val | IrType::Ptr(_) => ValType::I64,
    }
}

#[inline]
fn is_inline_const(func: &IrFunction, v: ValueId) -> bool {
    func.node(v).is_some_and(|n| {
        matches!(
            n.op,
            OpCode::ConstI32 | OpCode::ConstF64 | OpCode::ConstNull | OpCode::ConstUndefined
        )
    })
}

struct WasmEmitCtx<'a> {
    func: &'a IrFunction,
    helpers: &'a WasmJsHelperIds,
    callee_fn_indices: &'a FxHashMap<CalleeId, u32>,
    is_main: bool,
    out_ret_local: Option<u32>,
    call_depth_local: Option<u32>,
    loop_fuel_local: Option<u32>,
    backedge_targets: rustc_hash::FxHashSet<BlockId>,
    val_locals: FxHashMap<u32, u32>,
    val_scratch_i32: u32,
    scratch_ptr_i32: u32,
    scratch_addr_i32: u32,
    val_scratch_i64: u32,
    val_scratch_f64: u32,
    tmp_i32_base: u32,
    tmp_i64_base: u32,
    tmp_f64_base: u32,
    tmp_v128_base: u32,
    extra_i32: u32,
    extra_i64: u32,
    extra_f64: u32,
    extra_v128: u32,
}

impl<'a> WasmEmitCtx<'a> {
    #[inline]
    fn helper(&self, h: WasmJsHelper) -> Result<u32, BackendError> {
        self.helpers.get(h)
    }

    #[inline]
    fn val_local(&self, v: ValueId) -> Result<u32, BackendError> {
        self.val_locals
            .get(&v.0)
            .copied()
            .ok_or(BackendError::UnsupportedShape("wasm: SSA value has no local slot"))
    }

    /// Pushes `v`'s WebAssembly operand value onto the stack, emitting pure constant immediates
    /// inline without touching any local slot.
    fn emit_val_get(&self, f: &mut Function, v: ValueId) -> Result<(), BackendError> {
        if let Some(node) = self.func.node(v) {
            match node.op {
                OpCode::ConstI32 => {
                    let Some(ConstValue::I32(imm)) = self.func.const_value(v) else {
                        return Err(BackendError::UnsupportedShape("ConstI32 missing immediate"));
                    };
                    f.instruction(&Instruction::I32Const(imm));
                    return Ok(());
                }
                OpCode::ConstF64 => {
                    match &node.operands {
                        crate::jit::ir::Operands::ConstPtr(ptr) => {
                            f.instruction(&Instruction::I64Const(*ptr as i64));
                        }
                        crate::jit::ir::Operands::ConstF64(val) => {
                            f.instruction(&Instruction::F64Const((*val).into()));
                        }
                        _ => {
                            return Err(BackendError::UnsupportedShape(
                                "ConstF64 missing immediate",
                            ));
                        }
                    }
                    return Ok(());
                }
                OpCode::ConstNull => {
                    f.instruction(&Instruction::I64Const(1));
                    return Ok(());
                }
                OpCode::ConstUndefined => {
                    f.instruction(&Instruction::I64Const(0));
                    return Ok(());
                }
                _ => {}
            }
        }
        f.instruction(&Instruction::LocalGet(self.val_local(v)?));
        Ok(())
    }

    fn alloc_tmp_i32(&mut self) -> u32 {
        let idx = self.tmp_i32_base + self.extra_i32;
        self.extra_i32 += 1;
        idx
    }

    fn alloc_tmp_i64(&mut self) -> u32 {
        let idx = self.tmp_i64_base + self.extra_i64;
        self.extra_i64 += 1;
        idx
    }

    fn alloc_tmp_f64(&mut self) -> u32 {
        let idx = self.tmp_f64_base + self.extra_f64;
        self.extra_f64 += 1;
        idx
    }

    fn alloc_tmp_v128(&mut self) -> u32 {
        let idx = self.tmp_v128_base + self.extra_v128;
        self.extra_v128 += 1;
        idx
    }
}

/// Emits a fail-closed whole-unit deopt bail returning `BAIL_SENTINEL`.
fn emit_bail(f: &mut Function, ctx: &WasmEmitCtx<'_>) {
    if let Some(out_ret) = ctx.out_ret_local {
        f.instruction(&Instruction::LocalGet(out_ret));
        f.instruction(&Instruction::I64Const(BAIL_SENTINEL as i64));
        f.instruction(&Instruction::I64Store(mem_arg(RET_STATUS_OFF, 3)));
        f.instruction(&Instruction::LocalGet(out_ret));
        f.instruction(&Instruction::F64Const(0.0.into()));
        f.instruction(&Instruction::F64Store(mem_arg(RET_FP_OFF, 3)));
        f.instruction(&Instruction::Return);
    } else {
        f.instruction(&Instruction::I64Const(BAIL_SENTINEL as i64));
        f.instruction(&Instruction::F64Const(0.0.into()));
        f.instruction(&Instruction::Return);
    }
}

fn scan_helpers_in_func(func: &IrFunction, mask: &mut u32) -> Result<(), BackendError> {
    for block in func.blocks() {
        for &iv in block.insts() {
            let node = func
                .node(iv)
                .ok_or(BackendError::UnsupportedShape("wasm: instruction missing node"))?;
            if !is_wasm_supported_op(node.op) {
                return Err(BackendError::UnsupportedOp(node.op));
            }
            match node.op {
                OpCode::ModF64 => *mask |= 1u32 << (WasmJsHelper::Fmod as usize),
                OpCode::MathUnaryF64 => *mask |= 1u32 << (WasmJsHelper::MathUnary as usize),
                OpCode::MathBinaryF64 => *mask |= 1u32 << (WasmJsHelper::MathBinary as usize),
                OpCode::F64ToInt32 => *mask |= 1u32 << (WasmJsHelper::ToInt32 as usize),
                OpCode::Alloc => *mask |= 1u32 << (WasmJsHelper::Alloc as usize),
                _ => {}
            }
        }
    }
    Ok(())
}

fn func_calls_callee(func: &IrFunction, target: CalleeId) -> bool {
    func.blocks().iter().any(|b| {
        b.insts().iter().any(|&iv| {
            matches!(
                func.callee_ref(iv),
                Some(crate::jit::ir::CalleeRef::Direct { callee_id, .. }) if *callee_id == target
            )
        })
    })
}

/// Emits a thin exported `"main"` wrapper `([I64; N], out_ret: I32) -> []` that unboxes raw
/// parameters, invokes the internal recursive multi-value function `target_fn_idx`, and writes
/// `(status, fp)` into `*out_ret`.
fn emit_recursive_main_wrapper(
    main_func: &IrFunction,
    target_fn_idx: u32,
) -> Result<Function, BackendError> {
    let entry_params = &main_func.block(main_func.entry()).params;
    let out_ret = entry_params.len() as u32;
    let st_local = out_ret + 1;
    let fp_local = out_ret + 2;
    let mut f = Function::new([(1, ValType::I64), (1, ValType::F64)]);
    for (idx, &p_iv) in entry_params.iter().enumerate() {
        f.instruction(&Instruction::LocalGet(idx as u32));
        match main_func.value_type(p_iv) {
            IrType::I32 | IrType::Bool => {
                f.instruction(&Instruction::I32WrapI64);
            }
            IrType::F64 => {
                f.instruction(&Instruction::F64ReinterpretI64);
            }
            IrType::Val | IrType::Ptr(_) => {}
        }
    }
    f.instruction(&Instruction::I32Const(0));
    f.instruction(&Instruction::Call(target_fn_idx));
    f.instruction(&Instruction::LocalSet(fp_local));
    f.instruction(&Instruction::LocalSet(st_local));
    f.instruction(&Instruction::LocalGet(out_ret));
    f.instruction(&Instruction::LocalGet(st_local));
    f.instruction(&Instruction::I64Store(mem_arg(RET_STATUS_OFF, 3)));
    f.instruction(&Instruction::LocalGet(out_ret));
    f.instruction(&Instruction::LocalGet(fp_local));
    f.instruction(&Instruction::F64Store(mem_arg(RET_FP_OFF, 3)));
    f.instruction(&Instruction::End);
    Ok(f)
}

/// Compiles `main_func` and all direct `callees` into one self-contained WebAssembly 2.0 + SIMD128
/// binary module exporting `"main"`.
pub fn build_wasm_unit_module(
    main_func: &IrFunction,
    callees: &[(CalleeId, &IrFunction)],
) -> Result<BuiltWasmJitModule, BackendError> {
    let mut used_mask = 0u32;
    scan_helpers_in_func(main_func, &mut used_mask)?;
    for (_, callee_ir) in callees {
        scan_helpers_in_func(callee_ir, &mut used_mask)?;
    }

    let mut builder = WasmJitModuleBuilder::new(1);
    let helpers = WasmJsHelperIds::import_used(&mut builder, used_mask);
    let base_fn_idx = builder.imported_function_count();

    let self_recursive = main_func.self_callee_id().is_some_and(|sid| {
        func_calls_callee(main_func, sid) || callees.iter().any(|(_, c)| func_calls_callee(c, sid))
    });
    let emit_self_body = self_recursive && main_func.entry_guards().is_empty();
    let mut callee_fn_indices: FxHashMap<CalleeId, u32> = FxHashMap::default();
    let mut next_idx = base_fn_idx + 1;
    if emit_self_body {
        if let Some(self_id) = main_func.self_callee_id() {
            callee_fn_indices.insert(self_id, next_idx);
            next_idx += 1;
        }
    }
    for (cid, _) in callees {
        callee_fn_indices.insert(*cid, next_idx);
        next_idx += 1;
    }

    let main_entry_params = &main_func.block(main_func.entry()).params;
    let mut main_sig_params = vec![ValType::I64; main_entry_params.len()];
    main_sig_params.push(ValType::I32); // trailing `out_ret: *mut NativeRet`
    if emit_self_body {
        let self_fn_idx = base_fn_idx + 1;
        let wrapper = emit_recursive_main_wrapper(main_func, self_fn_idx)?;
        builder.add_function(Some("main"), FunctionKind::JitEntry, &main_sig_params, &[], &wrapper);
        let mut self_param_tys: Vec<ValType> =
            main_entry_params.iter().map(|&p| ir_type_to_wasm(main_func.value_type(p))).collect();
        self_param_tys.push(ValType::I32); // trailing `call_depth: i32`
        let self_body = emit_wasm_ir_function(main_func, false, &helpers, &callee_fn_indices)?;
        builder.add_function(
            None,
            FunctionKind::JitEntry,
            &self_param_tys,
            &[ValType::I64, ValType::F64],
            &self_body,
        );
    } else {
        let main_body = emit_wasm_ir_function(main_func, true, &helpers, &callee_fn_indices)?;
        builder.add_function(
            Some("main"),
            FunctionKind::JitEntry,
            &main_sig_params,
            &[],
            &main_body,
        );
    }

    for (_, callee_ir) in callees {
        let entry_ps = &callee_ir.block(callee_ir.entry()).params;
        let mut param_tys: Vec<ValType> =
            entry_ps.iter().map(|&p| ir_type_to_wasm(callee_ir.value_type(p))).collect();
        param_tys.push(ValType::I32); // trailing `call_depth: i32`
        let body = emit_wasm_ir_function(callee_ir, false, &helpers, &callee_fn_indices)?;
        builder.add_function(
            None,
            FunctionKind::JitEntry,
            &param_tys,
            &[ValType::I64, ValType::F64],
            &body,
        );
    }

    Ok(builder.finish())
}

struct ValueLocalPlan {
    val_locals: FxHashMap<u32, u32>,
    n_val_i32: u32,
    n_val_i64: u32,
    n_val_f64: u32,
    scratch_i32: u32,
    scratch_ptr_i32: u32,
    scratch_addr_i32: u32,
    scratch_i64: u32,
    scratch_f64: u32,
}

fn plan_value_locals(func: &IrFunction, param_count: u32) -> ValueLocalPlan {
    let mut i32_ids = Vec::new();
    let mut i64_ids = Vec::new();
    let mut f64_ids = Vec::new();
    let mut seen = rustc_hash::FxHashSet::default();

    for block in func.blocks() {
        for &v in block.params.iter().chain(block.insts.iter()) {
            if !seen.insert(v.0) || is_inline_const(func, v) {
                continue;
            }
            match ir_type_to_wasm(func.value_type(v)) {
                ValType::I32 => i32_ids.push(v.0),
                ValType::I64 => i64_ids.push(v.0),
                ValType::F64 => f64_ids.push(v.0),
                _ => i64_ids.push(v.0),
            }
        }
    }

    let mut val_locals = FxHashMap::default();
    let mut cursor = param_count;
    let scratch_i32 = cursor;
    let scratch_ptr_i32 = cursor + 1;
    let scratch_addr_i32 = cursor + 2;
    cursor += 3;
    for id in &i32_ids {
        val_locals.insert(*id, cursor);
        cursor += 1;
    }
    let scratch_i64 = cursor;
    cursor += 1;
    for id in &i64_ids {
        val_locals.insert(*id, cursor);
        cursor += 1;
    }
    let scratch_f64 = cursor;
    cursor += 1;
    for id in &f64_ids {
        val_locals.insert(*id, cursor);
        cursor += 1;
    }

    ValueLocalPlan {
        val_locals,
        n_val_i32: (i32_ids.len() as u32) + 3,
        n_val_i64: (i64_ids.len() as u32) + 1,
        n_val_f64: (f64_ids.len() as u32) + 1,
        scratch_i32,
        scratch_ptr_i32,
        scratch_addr_i32,
        scratch_i64,
        scratch_f64,
    }
}

fn emit_wasm_ir_function(
    func: &IrFunction,
    is_main: bool,
    helpers: &WasmJsHelperIds,
    callee_fn_indices: &FxHashMap<CalleeId, u32>,
) -> Result<Function, BackendError> {
    let entry_params_len = func.block(func.entry()).params.len() as u32;
    // Main accepts trailing `out_ret: i32`; internal callees accept trailing `call_depth: i32`.
    let param_count = entry_params_len + 1;
    let out_ret_local = is_main.then_some(entry_params_len);
    let call_depth_local = (!is_main).then_some(entry_params_len);
    let backedge_targets = crate::jit::exec_budget::compute_backedge_targets(func);
    let plan = plan_value_locals(func, param_count);
    let after_vals = param_count + plan.n_val_i32 + plan.n_val_i64 + plan.n_val_f64;

    // Two-pass local sizing: dry-run counts exact temps (`i32`, `i64`, `f64`, `v128`), then emit
    // final compact function body with zero wasted locals.
    let (e_i32, e_i64, e_f64, e_v128) = {
        let mut dry = Function::new([]);
        let mut ctx = WasmEmitCtx {
            func,
            helpers,
            callee_fn_indices,
            is_main,
            out_ret_local,
            call_depth_local,
            loop_fuel_local: None,
            backedge_targets: backedge_targets.clone(),
            val_locals: plan.val_locals.clone(),
            val_scratch_i32: plan.scratch_i32,
            scratch_ptr_i32: plan.scratch_ptr_i32,
            scratch_addr_i32: plan.scratch_addr_i32,
            val_scratch_i64: plan.scratch_i64,
            val_scratch_f64: plan.scratch_f64,
            tmp_i32_base: after_vals,
            tmp_i64_base: after_vals,
            tmp_f64_base: after_vals,
            tmp_v128_base: after_vals,
            extra_i32: 0,
            extra_i64: 0,
            extra_f64: 0,
            extra_v128: 0,
        };
        emit_ir_function_body(&mut dry, &mut ctx)?;
        (ctx.extra_i32, ctx.extra_i64, ctx.extra_f64, ctx.extra_v128)
    };

    let mut local_decls = Vec::new();
    if plan.n_val_i32 > 0 {
        local_decls.push((plan.n_val_i32, ValType::I32));
    }
    if plan.n_val_i64 > 0 {
        local_decls.push((plan.n_val_i64, ValType::I64));
    }
    if plan.n_val_f64 > 0 {
        local_decls.push((plan.n_val_f64, ValType::F64));
    }
    if e_i32 > 0 {
        local_decls.push((e_i32, ValType::I32));
    }
    if e_i64 > 0 {
        local_decls.push((e_i64, ValType::I64));
    }
    if e_f64 > 0 {
        local_decls.push((e_f64, ValType::F64));
    }
    if e_v128 > 0 {
        local_decls.push((e_v128, ValType::V128));
    }

    let mut body = Function::new(local_decls);
    let mut ctx = WasmEmitCtx {
        func,
        helpers,
        callee_fn_indices,
        is_main,
        out_ret_local,
        call_depth_local,
        loop_fuel_local: None,
        backedge_targets,
        val_locals: plan.val_locals,
        val_scratch_i32: plan.scratch_i32,
        scratch_ptr_i32: plan.scratch_ptr_i32,
        scratch_addr_i32: plan.scratch_addr_i32,
        val_scratch_i64: plan.scratch_i64,
        val_scratch_f64: plan.scratch_f64,
        tmp_i32_base: after_vals,
        tmp_i64_base: after_vals + e_i32,
        tmp_f64_base: after_vals + e_i32 + e_i64,
        tmp_v128_base: after_vals + e_i32 + e_i64 + e_f64,
        extra_i32: 0,
        extra_i64: 0,
        extra_f64: 0,
        extra_v128: 0,
    };
    emit_ir_function_body(&mut body, &mut ctx)?;
    body.instruction(&Instruction::End);
    Ok(body)
}

fn emit_entry_prologue(f: &mut Function, ctx: &mut WasmEmitCtx<'_>) -> Result<(), BackendError> {
    let guard_map = super::entry_guard_map(ctx.func)?;
    let entry_params = &ctx.func.block(ctx.func.entry()).params;
    for (idx, &p_iv) in entry_params.iter().enumerate() {
        let dst = ctx.val_local(p_iv)?;
        let param_idx = idx as u32;
        if !ctx.is_main {
            f.instruction(&Instruction::LocalGet(param_idx));
            f.instruction(&Instruction::LocalSet(dst));
            continue;
        }
        if let Some(&expected) = guard_map.get(&p_iv.0) {
            emit_guarded_entry_unbox(f, ctx, param_idx, expected, dst)?;
        } else {
            f.instruction(&Instruction::LocalGet(param_idx));
            match ctx.func.value_type(p_iv) {
                IrType::I32 | IrType::Bool => {
                    f.instruction(&Instruction::I32WrapI64);
                }
                IrType::F64 => {
                    f.instruction(&Instruction::F64ReinterpretI64);
                }
                IrType::Val | IrType::Ptr(_) => {}
            }
            f.instruction(&Instruction::LocalSet(dst));
        }
    }
    for &p_iv in entry_params {
        if let Some(&expected_sid) = ctx.func.entry_param_shapes().get(&p_iv) {
            let dst = ctx.val_local(p_iv)?;
            let ptr32 = ctx.val_scratch_i32;
            f.instruction(&Instruction::LocalGet(dst));
            f.instruction(&Instruction::I64Const(heap::WASM_MIN_HEAP_PTR));
            f.instruction(&Instruction::I64LtU);
            f.instruction(&Instruction::LocalGet(dst));
            f.instruction(&Instruction::I64Const(u32::MAX as i64));
            f.instruction(&Instruction::I64GtU);
            f.instruction(&Instruction::I32Or);
            f.instruction(&Instruction::If(BlockType::Empty));
            emit_bail(f, ctx);
            f.instruction(&Instruction::End);

            f.instruction(&Instruction::LocalGet(dst));
            f.instruction(&Instruction::I32WrapI64);
            f.instruction(&Instruction::LocalTee(ptr32));
            f.instruction(&Instruction::I32Const(7));
            f.instruction(&Instruction::I32And);
            f.instruction(&Instruction::If(BlockType::Empty));
            emit_bail(f, ctx);
            f.instruction(&Instruction::End);

            f.instruction(&Instruction::LocalGet(ptr32));
            f.instruction(&Instruction::I32Load(mem_arg(
                crate::value::ObjHeader::SHAPE_ID_OFFSET as u64,
                2,
            )));
            f.instruction(&Instruction::I32Const(expected_sid.as_u32() as i32));
            f.instruction(&Instruction::I32Ne);
            f.instruction(&Instruction::If(BlockType::Empty));
            emit_bail(f, ctx);
            f.instruction(&Instruction::End);
        }
    }
    if !ctx.backedge_targets.is_empty() {
        let fl = ctx.alloc_tmp_i32();
        ctx.loop_fuel_local = Some(fl);
        f.instruction(&Instruction::I32Const(crate::jit::exec_budget::WASM_NATIVE_LOOP_FUEL));
        f.instruction(&Instruction::LocalSet(fl));
    }
    Ok(())
}

fn emit_guarded_entry_unbox(
    f: &mut Function,
    ctx: &WasmEmitCtx<'_>,
    param_i64: u32,
    expected: IrType,
    dst: u32,
) -> Result<(), BackendError> {
    let expected_tag = expected_value_tag(expected)?;
    let ptr32 = ctx.val_scratch_i32;
    f.instruction(&Instruction::LocalGet(param_i64));
    f.instruction(&Instruction::I64Const(heap::WASM_MIN_HEAP_PTR));
    f.instruction(&Instruction::I64LtU);
    f.instruction(&Instruction::LocalGet(param_i64));
    f.instruction(&Instruction::I64Const(u32::MAX as i64));
    f.instruction(&Instruction::I64GtU);
    f.instruction(&Instruction::I32Or);
    f.instruction(&Instruction::If(BlockType::Empty));
    emit_bail(f, ctx);
    f.instruction(&Instruction::End);

    f.instruction(&Instruction::LocalGet(param_i64));
    f.instruction(&Instruction::I32WrapI64);
    f.instruction(&Instruction::LocalTee(ptr32));
    f.instruction(&Instruction::I32Load(mem_arg(JitValue::TAG_OFFSET as u64, 2)));
    if expected == IrType::I32 {
        let t = ctx.val_scratch_i32;
        f.instruction(&Instruction::I32Const(ValueTag::I32 as i32));
        f.instruction(&Instruction::I32Ne);
        f.instruction(&Instruction::LocalGet(t));
        f.instruction(&Instruction::I32Load(mem_arg(JitValue::TAG_OFFSET as u64, 2)));
        f.instruction(&Instruction::I32Const(ValueTag::Int as i32));
        f.instruction(&Instruction::I32Ne);
        f.instruction(&Instruction::I32And);
    } else {
        f.instruction(&Instruction::I32Const(expected_tag as i32));
        f.instruction(&Instruction::I32Ne);
    }
    f.instruction(&Instruction::If(BlockType::Empty));
    emit_bail(f, ctx);
    f.instruction(&Instruction::End);

    f.instruction(&Instruction::LocalGet(ptr32));
    match expected {
        IrType::I32 | IrType::Bool => {
            f.instruction(&Instruction::I32Load(mem_arg(JitValue::PAYLOAD_OFFSET as u64, 2)));
        }
        IrType::F64 => {
            f.instruction(&Instruction::F64Load(mem_arg(JitValue::PAYLOAD_OFFSET as u64, 3)));
        }
        IrType::Val | IrType::Ptr(_) => {
            f.instruction(&Instruction::I64Load(mem_arg(JitValue::PAYLOAD_OFFSET as u64, 3)));
        }
    }
    f.instruction(&Instruction::LocalSet(dst));
    Ok(())
}

fn emit_ir_function_body(f: &mut Function, ctx: &mut WasmEmitCtx<'_>) -> Result<(), BackendError> {
    emit_entry_prologue(f, ctx)?;

    let blocks = ctx.func.blocks();
    let entry = ctx.func.entry();
    if blocks.len() == 1 {
        emit_block_insts(f, ctx, entry)?;
        emit_single_block_term(f, ctx, &blocks[entry.0 as usize].term)?;
        return Ok(());
    }

    // Detect any eligible `v128` SIMD128 vectorizable elementwise or reduction loops.
    let mut simd_plans: FxHashMap<u32, WasmSimdPlan> = FxHashMap::default();
    for bi in 0..blocks.len() {
        let bid = BlockId(bi as u32);
        if let Some(plan) = detect_wasm_simd_plan(ctx.func, bid) {
            simd_plans.insert(plan.header().0, plan);
        }
    }

    // Prefer direct structured Wasm `block`/`loop`/`if`/`br_if` control flow (zero `br_table`
    // dispatch overhead and full host-JIT loop optimization); fall back to `br_table` only for
    // irreducible CFGs.
    if try_emit_structured_cfg(f, ctx, &simd_plans)? {
        emit_bail(f, ctx);
        return Ok(());
    }

    let n_blocks = blocks.len();
    let pc_local = ctx.alloc_tmp_i32();
    f.instruction(&Instruction::I32Const(entry.0 as i32));
    f.instruction(&Instruction::LocalSet(pc_local));

    f.instruction(&Instruction::Block(BlockType::Empty));
    f.instruction(&Instruction::Loop(BlockType::Empty));
    for _ in 0..n_blocks {
        f.instruction(&Instruction::Block(BlockType::Empty));
    }
    f.instruction(&Instruction::LocalGet(pc_local));
    let targets: Vec<u32> = (0..n_blocks as u32).collect();
    f.instruction(&Instruction::BrTable(targets.into(), (n_blocks + 1) as u32));

    for bi in 0..n_blocks {
        f.instruction(&Instruction::End);
        let bid = BlockId(bi as u32);
        if let Some(plan) = simd_plans.get(&(bi as u32)) {
            emit_wasm_simd_prologue(f, ctx, plan)?;
        }
        emit_block_insts(f, ctx, bid)?;
        let loop_rel = (n_blocks - 1 - bi) as u32;
        emit_cfg_terminator(f, ctx, &ctx.func.block(bid).term, pc_local, loop_rel)?;
    }

    f.instruction(&Instruction::End); // Loop
    f.instruction(&Instruction::End); // Exit block
    emit_bail(f, ctx);
    Ok(())
}

fn emit_preheader_bounds_guards(
    f: &mut Function,
    ctx: &WasmEmitCtx<'_>,
    bid: BlockId,
) -> Result<(), BackendError> {
    for g in ctx.func.preheader_bounds_guards() {
        if g.preheader != bid {
            continue;
        }
        if let Some(cond_iv) = g.entry_cond {
            ctx.emit_val_get(f, cond_iv)?;
            f.instruction(&Instruction::If(BlockType::Empty));
        }
        ctx.emit_val_get(f, g.idx_max)?;
        ctx.emit_val_get(f, g.arr_len)?;
        f.instruction(&Instruction::I32GeU);
        f.instruction(&Instruction::If(BlockType::Empty));
        emit_bail(f, ctx);
        f.instruction(&Instruction::End);
        if g.entry_cond.is_some() {
            f.instruction(&Instruction::End);
        }
    }
    Ok(())
}

fn emit_block_insts(
    f: &mut Function,
    ctx: &mut WasmEmitCtx<'_>,
    bid: BlockId,
) -> Result<(), BackendError> {
    if let Some(fl) = ctx.loop_fuel_local {
        if ctx.backedge_targets.contains(&bid) {
            f.instruction(&Instruction::LocalGet(fl));
            f.instruction(&Instruction::I32Const(1));
            f.instruction(&Instruction::I32Sub);
            f.instruction(&Instruction::LocalTee(fl));
            f.instruction(&Instruction::I32Const(0));
            f.instruction(&Instruction::I32LeS);
            f.instruction(&Instruction::If(BlockType::Empty));
            emit_bail(f, ctx);
            f.instruction(&Instruction::End);
        }
    }
    for &iv in ctx.func.block(bid).insts() {
        let node = ctx
            .func
            .node(iv)
            .ok_or(BackendError::UnsupportedShape("wasm: instruction missing node"))?;
        if is_inline_const(ctx.func, iv) {
            continue;
        }
        match node.op {
            OpCode::AddI32
            | OpCode::SubI32
            | OpCode::MulI32
            | OpCode::AddI32Ovf
            | OpCode::SubI32Ovf
            | OpCode::MulI32Ovf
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
            | OpCode::UshrI32 => emit_i32_op(f, ctx, iv, node)?,
            OpCode::AddF64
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
            | OpCode::FroundF64
            | OpCode::SqrtF64
            | OpCode::AbsF64
            | OpCode::NotF64 => emit_f64_op(f, ctx, iv, node)?,
            OpCode::Clz32 => {
                ctx.emit_val_get(f, node.operands()[0])?;
                f.instruction(&Instruction::I32Clz);
                f.instruction(&Instruction::LocalSet(ctx.val_local(iv)?));
            }
            OpCode::NotBool => {
                ctx.emit_val_get(f, node.operands()[0])?;
                f.instruction(&Instruction::I32Eqz);
                f.instruction(&Instruction::LocalSet(ctx.val_local(iv)?));
            }
            OpCode::AsyncResolve => {
                ctx.emit_val_get(f, node.operands()[0])?;
                f.instruction(&Instruction::LocalSet(ctx.val_local(iv)?));
            }
            OpCode::IsNull
            | OpCode::IsUndefined
            | OpCode::IsNullOrUndefined
            | OpCode::CmpStrictVal
            | OpCode::CmpLooseVal => emit_nullish_and_cmp_val_op(f, ctx, iv, node)?,
            OpCode::Alloc
            | OpCode::ArrayLen
            | OpCode::Load
            | OpCode::Store
            | OpCode::LoadRaw
            | OpCode::StoreRaw
            | OpCode::GetField
            | OpCode::SetField => emit_heap_op(f, ctx, iv, node)?,
            OpCode::CallDirect => emit_call_direct(f, ctx, iv, node)?,
            other => return Err(BackendError::UnsupportedOp(other)),
        }
    }
    emit_preheader_bounds_guards(f, ctx, bid)?;
    Ok(())
}

/// Parallel-copy phi assignment on a CFG edge (`target.params[i] = args[i]`), emitting zero-copy
/// direct moves when destinations do not alias sources and falling back to temp locals on cycles.
fn emit_parallel_phi_moves(
    f: &mut Function,
    ctx: &mut WasmEmitCtx<'_>,
    target: BlockId,
    args: &[ValueId],
) -> Result<(), BackendError> {
    let params = &ctx.func.block(target).params;
    if params.len() != args.len() {
        return Err(BackendError::UnsupportedShape("wasm: block arg count mismatch"));
    }
    if params.is_empty() {
        return Ok(());
    }
    let mut has_overlap = false;
    for (i, &p) in params.iter().enumerate() {
        let dst = ctx.val_local(p)?;
        for &a in &args[(i + 1)..] {
            if !is_inline_const(ctx.func, a) && ctx.val_local(a)? == dst {
                has_overlap = true;
                break;
            }
        }
        if has_overlap {
            break;
        }
    }
    if !has_overlap {
        for (&p, &a) in params.iter().zip(args.iter()) {
            let dst = ctx.val_local(p)?;
            if !is_inline_const(ctx.func, a) && ctx.val_local(a)? == dst {
                continue;
            }
            ctx.emit_val_get(f, a)?;
            f.instruction(&Instruction::LocalSet(dst));
        }
        return Ok(());
    }
    let mut temps = Vec::with_capacity(params.len());
    for (&p, &a) in params.iter().zip(args.iter()) {
        let dst = ctx.val_local(p)?;
        if !is_inline_const(ctx.func, a) && ctx.val_local(a)? == dst {
            continue;
        }
        let tmp = match ir_type_to_wasm(ctx.func.value_type(p)) {
            ValType::I32 => ctx.alloc_tmp_i32(),
            ValType::F64 => ctx.alloc_tmp_f64(),
            _ => ctx.alloc_tmp_i64(),
        };
        ctx.emit_val_get(f, a)?;
        f.instruction(&Instruction::LocalSet(tmp));
        temps.push((tmp, dst));
    }
    for (tmp, dst) in temps {
        f.instruction(&Instruction::LocalGet(tmp));
        f.instruction(&Instruction::LocalSet(dst));
    }
    Ok(())
}

fn emit_return_value(
    f: &mut Function,
    ctx: &WasmEmitCtx<'_>,
    value: Option<ValueId>,
) -> Result<(), BackendError> {
    let (status_push, fp_push) = match value {
        None => (None, None),
        Some(v) => match ctx.func.value_type(v) {
            IrType::F64 => (None, Some(v)),
            IrType::I32 | IrType::Bool => (Some((v, true)), None),
            IrType::Val | IrType::Ptr(_) => (Some((v, false)), None),
        },
    };
    if let Some(out_ret) = ctx.out_ret_local {
        f.instruction(&Instruction::LocalGet(out_ret));
        match status_push {
            Some((v, true)) => {
                ctx.emit_val_get(f, v)?;
                f.instruction(&Instruction::I64ExtendI32U);
            }
            Some((v, false)) => {
                ctx.emit_val_get(f, v)?;
            }
            None => {
                f.instruction(&Instruction::I64Const(0));
            }
        }
        f.instruction(&Instruction::I64Store(mem_arg(RET_STATUS_OFF, 3)));

        f.instruction(&Instruction::LocalGet(out_ret));
        match fp_push {
            Some(v) => ctx.emit_val_get(f, v)?,
            None => {
                f.instruction(&Instruction::F64Const(0.0.into()));
            }
        }
        f.instruction(&Instruction::F64Store(mem_arg(RET_FP_OFF, 3)));
        f.instruction(&Instruction::Return);
    } else {
        match status_push {
            Some((v, true)) => {
                ctx.emit_val_get(f, v)?;
                f.instruction(&Instruction::I64ExtendI32U);
            }
            Some((v, false)) => {
                ctx.emit_val_get(f, v)?;
            }
            None => {
                f.instruction(&Instruction::I64Const(0));
            }
        }
        match fp_push {
            Some(v) => ctx.emit_val_get(f, v)?,
            None => {
                f.instruction(&Instruction::F64Const(0.0.into()));
            }
        }
        f.instruction(&Instruction::Return);
    }
    Ok(())
}

fn emit_single_block_term(
    f: &mut Function,
    ctx: &WasmEmitCtx<'_>,
    term: &Terminator,
) -> Result<(), BackendError> {
    match term {
        Terminator::Return { value } => emit_return_value(f, ctx, *value),
        Terminator::EntryBail { .. } => {
            emit_bail(f, ctx);
            Ok(())
        }
        Terminator::Jump { .. } | Terminator::Brif { .. } => {
            Err(BackendError::UnsupportedShape("wasm: single-block function cannot branch"))
        }
    }
}

fn emit_cfg_terminator(
    f: &mut Function,
    ctx: &mut WasmEmitCtx<'_>,
    term: &Terminator,
    pc_local: u32,
    loop_rel: u32,
) -> Result<(), BackendError> {
    match term {
        Terminator::Return { value } => emit_return_value(f, ctx, *value),
        Terminator::EntryBail { .. } => {
            emit_bail(f, ctx);
            Ok(())
        }
        Terminator::Jump { target, args } => {
            emit_parallel_phi_moves(f, ctx, *target, args)?;
            f.instruction(&Instruction::I32Const(target.0 as i32));
            f.instruction(&Instruction::LocalSet(pc_local));
            f.instruction(&Instruction::Br(loop_rel));
            Ok(())
        }
        Terminator::Brif { cond, then_block, then_args, else_block, else_args } => {
            ctx.emit_val_get(f, *cond)?;
            f.instruction(&Instruction::If(BlockType::Empty));
            emit_parallel_phi_moves(f, ctx, *then_block, then_args)?;
            f.instruction(&Instruction::I32Const(then_block.0 as i32));
            f.instruction(&Instruction::LocalSet(pc_local));
            f.instruction(&Instruction::Else);
            emit_parallel_phi_moves(f, ctx, *else_block, else_args)?;
            f.instruction(&Instruction::I32Const(else_block.0 as i32));
            f.instruction(&Instruction::LocalSet(pc_local));
            f.instruction(&Instruction::End);
            f.instruction(&Instruction::Br(loop_rel));
            Ok(())
        }
    }
}
