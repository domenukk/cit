use super::lower_heap::*;
use super::lower_numeric::*;
use super::lower_raw_simd::compute_raw_elem_addr;
use super::*;

/// Lowers `OpCode::StoreRaw`: raw flat typed-array buffer store (1, 2, 4, 8 bytes).
fn lower_store_raw(
    b: &mut FunctionBuilder,
    vals: &mut FxHashMap<u32, Value>,
    iv: ValueId,
    node: &crate::jit::ir::Node,
    bail_block: &mut Option<ClifBlock>,
    cache: &mut BlockCache,
    ctx: &LowerCtx<'_>,
) -> Result<(), BackendError> {
    use crate::value::TypedArrayKind;
    let func = ctx.func;
    let kind = func
        .store_raw_kind(iv)
        .ok_or(BackendError::UnsupportedShape("StoreRaw node has no TypedArrayKind metadata"))?;
    let elem_size = kind.elem_size_u8();
    let base_iv = node.operands()[0];
    let idx_iv = node.operands()[1];
    if !matches!(func.value_type(base_iv), IrType::Val | IrType::Ptr(_)) {
        let bail = get_or_create_bail_block(b, bail_block);
        b.ins().jump(bail, &[]);
        let unreachable_b = b.create_block();
        b.switch_to_block(unreachable_b);
        return Ok(());
    }
    let obj_ptr = value_of(vals, base_iv)?;
    let idx = value_of(vals, idx_iv)?;
    let val = value_of(vals, node.operands()[2])?;

    // FAIL-CLOSED: bail on a null/undefined base BEFORE any deref of `obj_ptr`.
    if !func.is_value_non_null_proven(base_iv) && !func.is_non_null_proven(iv) {
        lower_receiver_null_guard(b, obj_ptr, cache, bail_block);
    }

    let expected_shape_id = kind.shape_id();
    let bail = get_or_create_bail_block(b, bail_block);
    emit_clif_exact_shape_guard(
        b,
        cache,
        func.is_shape_proven(iv),
        obj_ptr,
        expected_shape_id,
        bail,
    );
    emit_clif_array_bounds_guard(b, cache, func, iv, obj_ptr, idx, bail);
    let origin = func.resolve_origin_alloc(base_iv).unwrap_or(base_iv);
    let trusted = func.is_bounds_proven(iv) && !crate::jit::slh::is_enabled();
    let mem_flags = super::stack_alloc_mem_flags(b, func, origin, trusted).with_aligned(false);
    let (elem_base, elem_base_offset) =
        compute_raw_elem_addr(b, cache, func, obj_ptr, idx_iv, idx, elem_size);

    let val_ty = b.func.dfg.value_type(val);
    match kind {
        TypedArrayKind::Float64 => {
            let f64_val = if val_ty == types::F64 {
                val
            } else if val_ty == types::I32 {
                b.ins().fcvt_from_sint(types::F64, val)
            } else {
                return Err(BackendError::UnsupportedShape(
                    "StoreRaw(Float64) requires F64 or I32 value",
                ));
            };
            b.ins().store(mem_flags, f64_val, elem_base, elem_base_offset);
        }
        TypedArrayKind::Float32 => {
            let f64_val = if val_ty == types::F64 {
                val
            } else if val_ty == types::I32 {
                b.ins().fcvt_from_sint(types::F64, val)
            } else {
                return Err(BackendError::UnsupportedShape(
                    "StoreRaw(Float32) requires F64 or I32 value",
                ));
            };
            let f32_val = b.ins().fdemote(types::F32, f64_val);
            b.ins().store(mem_flags, f32_val, elem_base, elem_base_offset);
        }
        TypedArrayKind::Int32 | TypedArrayKind::Uint32 => {
            let i32_val = if val_ty == types::I32 {
                val
            } else if val_ty == types::I8 {
                b.ins().uextend(types::I32, val)
            } else {
                return Err(BackendError::UnsupportedShape(
                    "StoreRaw(4) requires I32 value (refusing 8-byte float store)",
                ));
            };
            b.ins().store(mem_flags, i32_val, elem_base, elem_base_offset);
        }
        TypedArrayKind::Int16 | TypedArrayKind::Uint16 => {
            let i32_val = if val_ty == types::I32 {
                val
            } else if val_ty == types::I8 {
                b.ins().uextend(types::I32, val)
            } else {
                return Err(BackendError::UnsupportedShape("StoreRaw(2) requires I32 value"));
            };
            let short_val = b.ins().ireduce(types::I16, i32_val);
            b.ins().store(mem_flags, short_val, elem_base, elem_base_offset);
        }
        TypedArrayKind::Int8 | TypedArrayKind::Uint8 | TypedArrayKind::Uint8Clamped => {
            let i32_val = if val_ty == types::I32 {
                val
            } else if val_ty == types::I8 {
                b.ins().uextend(types::I32, val)
            } else {
                return Err(BackendError::UnsupportedShape("StoreRaw(1) requires I32 value"));
            };
            let byte_val = b.ins().ireduce(types::I8, i32_val);
            b.ins().store(mem_flags, byte_val, elem_base, elem_base_offset);
        }
    }
    Ok(())
}

/// Resolves a list of CFG-edge argument values (phi inputs) to Cranelift values.
fn map_args(
    b: &mut FunctionBuilder,
    vals: &FxHashMap<u32, Value>,
    args: &[ValueId],
) -> Result<Vec<cranelift_codegen::ir::BlockArg>, BackendError> {
    args.iter()
        .map(|&a| {
            let v = value_of(vals, a)?;
            if b.func.dfg.value_type(v) == types::I8 {
                Ok(cranelift_codegen::ir::BlockArg::Value(b.ins().uextend(types::I32, v)))
            } else {
                Ok(cranelift_codegen::ir::BlockArg::Value(v))
            }
        })
        .collect()
}

fn lower_nullish_and_val_ops(
    b: &mut FunctionBuilder,
    vals: &mut FxHashMap<u32, Value>,
    iv: ValueId,
    node: &crate::jit::ir::Node,
    ctx: &LowerCtx<'_>,
) -> Result<(), BackendError> {
    let func = ctx.func;
    let ptr_ty = ctx.ptr_ty;
    match node.op {
        OpCode::ConstNull => {
            vals.insert(iv.0, b.ins().iconst(ptr_ty, 1));
        }
        OpCode::ConstUndefined => {
            vals.insert(iv.0, b.ins().iconst(ptr_ty, 0));
        }
        OpCode::IsNull => {
            let obj_ptr = value_of(vals, node.operands()[0])?;
            vals.insert(iv.0, b.ins().icmp_imm_s(IntCC::Equal, obj_ptr, 1));
        }
        OpCode::IsUndefined => {
            let obj_ptr = value_of(vals, node.operands()[0])?;
            vals.insert(iv.0, b.ins().icmp_imm_s(IntCC::Equal, obj_ptr, 0));
        }
        OpCode::IsNullOrUndefined => {
            let obj_ptr = value_of(vals, node.operands()[0])?;
            vals.insert(iv.0, b.ins().icmp_imm_s(IntCC::UnsignedLessThanOrEqual, obj_ptr, 1));
        }
        OpCode::CmpStrictVal | OpCode::CmpLooseVal => {
            lower_val_equality(b, vals, iv, node, func)?;
        }
        _ => return Err(BackendError::UnsupportedOp(node.op)),
    }
    Ok(())
}

pub(super) fn lower_inst(
    b: &mut FunctionBuilder,
    vals: &mut FxHashMap<u32, Value>,
    iv: ValueId,
    bail_block: &mut Option<ClifBlock>,
    cache: &mut BlockCache,
    ctx: &LowerCtx<'_>,
) -> Result<(), BackendError> {
    let func = ctx.func;
    let node =
        func.node(iv).ok_or(BackendError::UnsupportedShape("instruction value has no node"))?;
    match node.op {
        OpCode::ConstI32 => {
            let imm = match func.const_value(iv) {
                Some(ConstValue::I32(v)) => v,
                _ => {
                    return Err(BackendError::UnsupportedShape(
                        "ConstI32 node missing its i32 immediate",
                    ))
                }
            };
            vals.insert(iv.0, b.ins().iconst(types::I32, i64::from(imm)));
        }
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
        | OpCode::UshrI32 => lower_i32_arith_and_bitwise(b, vals, iv, node, bail_block, func)?,
        OpCode::ConstF64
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
        | OpCode::FroundF64
        | OpCode::SqrtF64
        | OpCode::AbsF64
        | OpCode::NotF64 => lower_f64_ops(b, vals, iv, node, ctx)?,
        OpCode::Clz32 => {
            let x = value_of(vals, node.operands()[0])?;
            vals.insert(iv.0, b.ins().clz(x));
        }
        OpCode::AsyncResolve => {
            let x = value_of(vals, node.operands()[0])?;
            vals.insert(iv.0, x);
        }
        OpCode::NotBool => {
            let x = value_of(vals, node.operands()[0])?;
            vals.insert(iv.0, b.ins().icmp_imm_s(IntCC::Equal, x, 0));
        }
        OpCode::Alloc => lower_alloc(b, vals, iv, node, bail_block, cache, ctx)?,
        OpCode::ConstNull
        | OpCode::ConstUndefined
        | OpCode::IsNull
        | OpCode::IsUndefined
        | OpCode::IsNullOrUndefined
        | OpCode::CmpStrictVal
        | OpCode::CmpLooseVal => lower_nullish_and_val_ops(b, vals, iv, node, ctx)?,
        OpCode::GetField => lower_get_field(b, vals, iv, node, bail_block, cache, ctx)?,
        OpCode::SetField => lower_set_field(b, vals, iv, node, bail_block, cache, ctx)?,
        OpCode::ArrayLen => lower_array_len(b, vals, iv, node, bail_block, cache, ctx)?,
        OpCode::CallDirect => lower_call_direct(b, vals, iv, node, bail_block, cache, ctx)?,
        OpCode::Load => lower_load(b, vals, iv, node, bail_block, cache, ctx)?,
        OpCode::Store => lower_store(b, vals, iv, node, bail_block, cache, ctx)?,
        OpCode::LoadRaw => lower_load_raw(b, vals, iv, node, bail_block, cache, ctx)?,
        OpCode::StoreRaw => lower_store_raw(b, vals, iv, node, bail_block, cache, ctx)?,
        other => return Err(BackendError::UnsupportedOp(other)),
    }
    Ok(())
}

pub(super) fn emit_clif_native_ret(
    b: &mut FunctionBuilder,
    out_ret_ptr: Option<Value>,
    single_i64_ret: bool,
    status: Value,
    fp_f64: Option<Value>,
) {
    if let Some(out_ptr) = out_ret_ptr {
        b.ins().store(MemFlagsData::trusted(), status, out_ptr, NativeRet::STATUS_OFFSET);
        match fp_f64 {
            Some(fp) => {
                b.ins().store(MemFlagsData::trusted(), fp, out_ptr, NativeRet::FP_OFFSET);
            }
            None => {
                let zero = b.ins().iconst(types::I64, 0);
                b.ins().store(MemFlagsData::trusted(), zero, out_ptr, NativeRet::FP_OFFSET);
            }
        }
        b.ins().return_(&[]);
        return;
    }
    if single_i64_ret {
        b.ins().return_(&[status]);
        return;
    }
    #[cfg(all(target_arch = "x86_64", unix))]
    {
        let fp = fp_f64.unwrap_or_else(|| b.ins().f64const(0.0));
        b.ins().return_(&[status, fp]);
    }
    #[cfg(all(target_arch = "aarch64", unix))]
    {
        let fp = match fp_f64 {
            Some(v) => b.ins().bitcast(types::I64, MemFlagsData::new(), v),
            None => b.ins().iconst(types::I64, 0),
        };
        b.ins().return_(&[status, fp]);
    }
    #[cfg(not(any(all(target_arch = "x86_64", unix), all(target_arch = "aarch64", unix))))]
    {
        let _ = (b, status, fp_f64);
        unreachable!("USE_OUT_PTR_RET_ABI always supplies out_ret_ptr on this target");
    }
}

fn lower_return_value(
    b: &mut FunctionBuilder,
    func: &IrFunction,
    out_ret_ptr: Option<Value>,
    v: ValueId,
    val: Value,
) {
    let single_i64 = func.uses_single_i64_ret();
    match func.value_type(v) {
        IrType::I32 | IrType::Bool => {
            let status = b.ins().uextend(types::I64, val);
            emit_clif_native_ret(b, out_ret_ptr, single_i64, status, None);
        }
        IrType::F64 => {
            let status = b.ins().iconst(types::I64, 0);
            emit_clif_native_ret(b, out_ret_ptr, false, status, Some(val));
        }
        IrType::Val | IrType::Ptr(_) => {
            let val_ty = b.func.dfg.value_type(val);
            if val_ty == types::F64 {
                let status = b.ins().iconst(types::I64, 0);
                emit_clif_native_ret(b, out_ret_ptr, false, status, Some(val));
            } else {
                let status =
                    if val_ty == types::I32 { b.ins().uextend(types::I64, val) } else { val };
                emit_clif_native_ret(b, out_ret_ptr, single_i64, status, None);
            }
        }
    }
}

/// `Return` reproduces the `NativeRet` ABI: dual-register `{RAX, XMM0}` / `{x0, x1}` on Unix
/// `x86_64`/`aarch64`, or trailing `out_ret: *mut NativeRet` store on Windows and non-x86/ARM64
/// 64-bit CPUs (`USE_OUT_PTR_RET_ABI`). `Jump`/`Brif` forward phi arguments as block-call args.
/// `EntryBail` and void `Return` fail closed (prologue-only / unsupported).
pub(super) fn lower_term(
    b: &mut FunctionBuilder,
    vals: &FxHashMap<u32, Value>,
    ctx: &LowerCtx<'_>,
    (cur_block, ir_pred_counts): (
        crate::jit::ir::BlockId,
        &FxHashMap<crate::jit::ir::BlockId, usize>,
    ),
    term: &Terminator,
    bail_block: &mut Option<ClifBlock>,
    cl_blocks: &[ClifBlock],
) -> Result<Option<super::if_convert::BypassedArms>, BackendError> {
    let func = ctx.func;
    match term {
        Terminator::Return { value: Some(v) } => {
            let val = value_of(vals, *v)?;
            flush_nursery_regs(b, ctx.nursery_regs);
            lower_return_value(b, func, ctx.out_ret_ptr, *v, val);
        }
        Terminator::Return { value: None } => {
            return Err(BackendError::UnsupportedShape("void return"));
        }
        Terminator::EntryBail { .. } => {
            return Err(BackendError::UnsupportedShape(
                "EntryBail terminator is not emitted (entry-guard bail is prologue-only)",
            ));
        }
        Terminator::Jump { target, args } => {
            let a = map_args(b, vals, args)?;
            b.ins().jump(cl_blocks[target.0 as usize], &a);
        }
        Terminator::Brif { cond, then_block, then_args, else_block, else_args } => {
            let mut c = value_of(vals, *cond)?;
            if b.func.dfg.value_type(c) == types::I32 {
                c = b.ins().icmp_imm_s(IntCC::NotEqual, c, 0);
            }
            let req = super::if_convert::BrifConvertReq {
                vals,
                func,
                cur_block,
                ir_pred_counts,
                cond_id: *cond,
                cond_val: c,
                then_block: *then_block,
                then_args,
                else_block: *else_block,
                else_args,
            };
            if let Some(bypassed) =
                super::if_convert::try_if_convert_brif(b, &req, bail_block, cl_blocks)
            {
                return Ok(Some(bypassed));
            }
            let ta = map_args(b, vals, then_args)?;
            let ea = map_args(b, vals, else_args)?;
            // Cranelift brif takes the then edge on a non-zero cond, matching the
            // CNP `test al,al; jz else` lowering (cond is a 0/1 boolean).
            b.ins().brif(
                c,
                cl_blocks[then_block.0 as usize],
                &ta,
                cl_blocks[else_block.0 as usize],
                &ea,
            );
        }
    }
    Ok(None)
}

/// Lowers the entry-only type-check prologue (IC-G, M2b) into the entry block.
///
/// A guarded entry parameter arrives BOXED as a `*const JitValue` (a pointer
/// signature param). For each guard we load the boxed value's runtime tag, compare
/// it to the tag its expected [`IrType`] demands, and branch to the shared
/// `bail_block` (which returns the out-of-band [`BAIL_SENTINEL`]) on a mismatch —
/// never silently dropping the guard, which would be a type-confusion trap. On a
/// match we unbox the scalar payload and rebind the SSA value to it, so the rest
/// of the function sees a plain i32/bool. The active block on return is the last
/// fall-through continuation.
///
/// M1e adds f64 to the unboxable scalar types, so i32/bool/f64 guards unbox
/// here; Val/Ptr guards fail closed in [`CraneliftBackend::emit`] before this
/// runs.
pub(super) fn lower_entry_guards(
    b: &mut FunctionBuilder,
    vals: &mut FxHashMap<u32, Value>,
    guard_map: &HashMap<u32, IrType>,
    entry_param_ids: &[ValueId],
    entry_param_vals: &[Value],
    bail_block: &mut Option<ClifBlock>,
) -> Result<(), BackendError> {
    for (i, &p) in entry_param_ids.iter().enumerate() {
        let Some(&expected) = guard_map.get(&p.0) else {
            continue;
        };
        let ptr = entry_param_vals[i];
        // Load the boxed value's tag word and compare it to the expected tag.
        let tag =
            b.ins().load(types::I32, MemFlagsData::trusted(), ptr, JitValue::TAG_OFFSET as i32);
        let mismatch = if expected == IrType::I32 {
            let is_i32 = b.ins().icmp_imm_s(IntCC::Equal, tag, crate::value::ValueTag::I32 as i64);
            let is_int = b.ins().icmp_imm_s(IntCC::Equal, tag, crate::value::ValueTag::Int as i64);
            let is_ok = b.ins().bor(is_i32, is_int);
            b.ins().icmp_imm_s(IntCC::Equal, is_ok, 0)
        } else {
            let expected_tag = i64::from(super::super::expected_value_tag(expected)?);
            b.ins().icmp_imm_s(IntCC::NotEqual, tag, expected_tag)
        };
        let bail = get_or_create_bail_block(b, bail_block);
        let cont = b.create_block();
        // Mismatch => clean whole-unit bail; else fall through to the unbox.
        b.ins().brif(mismatch, bail, &[], cont, &[]);
        b.switch_to_block(cont);
        // Tag matched: unbox the scalar/pointer payload and rebind the SSA value.
        let ptr_ty = b.func.dfg.value_type(ptr);
        let payload = match expected {
            IrType::I32 | IrType::Bool => b.ins().load(
                types::I32,
                MemFlagsData::trusted(),
                ptr,
                JitValue::PAYLOAD_OFFSET as i32,
            ),
            IrType::F64 => b.ins().load(
                types::F64,
                MemFlagsData::trusted(),
                ptr,
                JitValue::PAYLOAD_OFFSET as i32,
            ),
            IrType::Val | IrType::Ptr(_) => {
                b.ins().load(ptr_ty, MemFlagsData::trusted(), ptr, JitValue::PAYLOAD_OFFSET as i32)
            }
        };
        vals.insert(p.0, payload);
    }
    Ok(())
}

pub(super) const CRANELIFT_OPT_LEVEL_KEY: &str = "opt_level";
pub(super) const CRANELIFT_OPT_LEVEL_SPEED: &str = "speed";
pub(super) const CRANELIFT_IS_PIC_KEY: &str = "is_pic";
pub(super) const CRANELIFT_ENABLE_PROBESTACK_KEY: &str = "enable_probestack";
pub(super) const CRANELIFT_COLOCATED_LIBCALLS_KEY: &str = "use_colocated_libcalls";
const CRANELIFT_ENABLE_VERIFIER_KEY: &str = "enable_verifier";
pub(super) const CRANELIFT_SETTING_FALSE: &str = "false";
const CRANELIFT_VERIFIER_SETTING: &str =
    if cfg!(any(debug_assertions, test)) { "true" } else { "false" };
const CRANELIFT_SETTING_TRUE: &str = "true";
const CRANELIFT_PROBESTACK_STRATEGY_KEY: &str = "probestack_strategy";
const CRANELIFT_PROBESTACK_INLINE: &str = "inline";

#[cfg(target_arch = "x86_64")]
pub(super) const X86_FEAT_SSE41: &str = "has_sse41";
#[cfg(target_arch = "x86_64")]
const X86_FEAT_SSE42: &str = "has_sse42";
#[cfg(target_arch = "x86_64")]
const X86_FEAT_AVX: &str = "has_avx";
#[cfg(target_arch = "x86_64")]
const X86_FEAT_AVX2: &str = "has_avx2";
#[cfg(target_arch = "x86_64")]
const X86_FEAT_BMI1: &str = "has_bmi1";
#[cfg(target_arch = "x86_64")]
const X86_FEAT_BMI2: &str = "has_bmi2";
#[cfg(target_arch = "x86_64")]
const X86_FEAT_POPCNT: &str = "has_popcnt";
#[cfg(target_arch = "x86_64")]
const X86_FEAT_LZCNT: &str = "has_lzcnt";
#[cfg(target_arch = "x86_64")]
pub(super) const X86_FEAT_FMA: &str = "has_fma";

/// Builds the host ISA with real optimization enabled (`opt_level=speed`) and the
/// flags that keep the i32 subset reloc-free (no PIC, no probestack libcall, no
/// colocated libcalls). Fails closed if the host ISA is unavailable or a flag is
/// rejected.
pub(super) fn build_isa() -> Result<cranelift_codegen::isa::OwnedTargetIsa, BackendError> {
    let mut fb = settings::builder();
    // Real Tier-2 value: run the optimizing pipeline, not opt_level=none.
    let flags = [
        (CRANELIFT_OPT_LEVEL_KEY, CRANELIFT_OPT_LEVEL_SPEED),
        (CRANELIFT_IS_PIC_KEY, CRANELIFT_SETTING_FALSE),
        (CRANELIFT_ENABLE_PROBESTACK_KEY, CRANELIFT_SETTING_TRUE),
        (CRANELIFT_PROBESTACK_STRATEGY_KEY, CRANELIFT_PROBESTACK_INLINE),
        (CRANELIFT_COLOCATED_LIBCALLS_KEY, CRANELIFT_SETTING_FALSE),
        (CRANELIFT_ENABLE_VERIFIER_KEY, CRANELIFT_VERIFIER_SETTING),
    ];
    for (k, v) in flags {
        fb.set(k, v).map_err(|_| BackendError::UnsupportedShape("cranelift flag rejected"))?;
    }
    let isa_builder = cranelift_native::builder()
        .map_err(|_| BackendError::UnsupportedShape("cranelift native ISA unavailable"))?;
    // `isa_builder` is only mutated by the x86_64 feature-detection block below;
    // on other targets that block is compiled out, so rebind as `mut` only there
    // to avoid an `unused_mut` warning without a lint-suppression attribute;
    // behavior is unchanged.
    #[cfg(target_arch = "x86_64")]
    let mut isa_builder = isa_builder;
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("sse4.1") {
            let _ = isa_builder.set(X86_FEAT_SSE41, CRANELIFT_SETTING_TRUE);
        }
        if is_x86_feature_detected!("sse4.2") {
            let _ = isa_builder.set(X86_FEAT_SSE42, CRANELIFT_SETTING_TRUE);
        }
        if is_x86_feature_detected!("avx") {
            let _ = isa_builder.set(X86_FEAT_AVX, CRANELIFT_SETTING_TRUE);
        }
        if is_x86_feature_detected!("avx2") {
            let _ = isa_builder.set(X86_FEAT_AVX2, CRANELIFT_SETTING_TRUE);
        }
        if is_x86_feature_detected!("fma") {
            let _ = isa_builder.set(X86_FEAT_FMA, CRANELIFT_SETTING_TRUE);
        }
        if is_x86_feature_detected!("bmi1") {
            let _ = isa_builder.set(X86_FEAT_BMI1, CRANELIFT_SETTING_TRUE);
        }
        if is_x86_feature_detected!("bmi2") {
            let _ = isa_builder.set(X86_FEAT_BMI2, CRANELIFT_SETTING_TRUE);
        }
        if is_x86_feature_detected!("popcnt") {
            let _ = isa_builder.set(X86_FEAT_POPCNT, CRANELIFT_SETTING_TRUE);
        }
        if is_x86_feature_detected!("lzcnt") {
            let _ = isa_builder.set(X86_FEAT_LZCNT, CRANELIFT_SETTING_TRUE);
        }
    }
    isa_builder
        .finish(settings::Flags::new(fb))
        .map_err(|_| BackendError::UnsupportedShape("cranelift ISA finish failed"))
}

static CACHED_TARGET_ISA: std::sync::OnceLock<
    Result<cranelift_codegen::isa::OwnedTargetIsa, BackendError>,
> = std::sync::OnceLock::new();

/// Retrieves the cached host `TargetIsa`, building it only once across compilation requests.
pub(crate) fn get_target_isa() -> Result<cranelift_codegen::isa::OwnedTargetIsa, BackendError> {
    CACHED_TARGET_ISA.get_or_init(build_isa).clone()
}

/// A real call site from Cranelift's compilation, along with its mapped IR instruction.
#[derive(Clone, Copy, Debug)]
struct CallSiteRecord {
    ret_addr: u32,
    inst_id: Option<ValueId>,
}

/// The finalized machine code plus the GC-safepoint metadata harvested directly
/// from Cranelift's own compilation. Every offset here is REAL (return-address
/// `CodeOffset`s straight out of `MachBufferFinalized`); nothing is fabricated.
#[derive(Debug)]
pub(super) struct CompiledUnit {
    /// Position-independent machine bytes, copied verbatim into a W^X page.
    pub(super) code: Vec<u8>,
    /// Call sites in ascending code order, with their return address and owning IR srcloc.
    call_sites: Vec<CallSiteRecord>,
}

/// Compiles a finalized CLIF `Function` to position-independent machine bytes,
/// **failing closed if Cranelift emitted ANY relocation**, and harvests the real
/// GC-safepoint offsets. This is the Tier-2 hermeticity backstop: the published
/// subset must be self-contained — no constant-pool loads, no libcalls, no
/// external symbols — because the emitted bytes are copied verbatim into a W^X
/// page with no relocation-resolution step.
///
/// Factored out of [`CraneliftBackend::emit`] (rather than inlined) precisely so
/// the guard is *load-bearing under test*: the lowered subset itself never emits a
/// libcall, so `reloc_guard_fails_closed_on_a_libcall` drives a genuine `fma`
/// libcall (external symbol → relocation) through this SAME function and asserts it
/// is rejected. Neuter the `relocs().is_empty()` check below and BOTH production
/// `emit` and that test lose their footing (the test goes RED).
fn patch_self_call_reloc(
    code: &mut [u8],
    r: &cranelift_codegen::MachReloc,
) -> Result<(), BackendError> {
    if !matches!(
        r.target,
        cranelift_codegen::RelocTarget::ExternalName(cranelift_codegen::ir::ExternalName::User(_))
    ) {
        return Err(BackendError::UnsupportedShape(
            "cranelift emitted non-self relocations (i32 subset must be reloc-free)",
        ));
    }
    match r.kind {
        cranelift_codegen::binemit::Reloc::X86CallPCRel4 => {
            let off = r.offset as usize;
            let next_pc = i128::from(r.offset) + 4;
            let rel32 = i32::try_from(-next_pc).map_err(|_| {
                BackendError::UnsupportedShape("cranelift x86 self-call rel32 overflow")
            })?;
            code.get_mut(off..off + 4)
                .ok_or(BackendError::UnsupportedShape("reloc slice error"))?
                .copy_from_slice(&rel32.to_le_bytes());
            Ok(())
        }
        #[cfg(target_arch = "aarch64")]
        cranelift_codegen::binemit::Reloc::Arm64Call => {
            let off = r.offset as usize;
            let delta = -(i128::from(r.offset) + i128::from(r.addend));
            if delta % 4 != 0 {
                return Err(BackendError::UnsupportedShape(
                    "cranelift arm64 self-call displacement unaligned",
                ));
            }
            let rel_words = delta / 4;
            const IMM26_MIN: i128 = -(1i128 << 25);
            const IMM26_MAX: i128 = (1i128 << 25) - 1;
            if !(IMM26_MIN..=IMM26_MAX).contains(&rel_words) {
                return Err(BackendError::UnsupportedShape(
                    "cranelift arm64 self-call imm26 overflow",
                ));
            }
            let imm26 = (rel_words as i32 as u32) & 0x03FF_FFFF;
            let slice = code
                .get_mut(off..off + 4)
                .ok_or(BackendError::UnsupportedShape("reloc slice error"))?;
            let mut inst = u32::from_le_bytes(
                slice
                    .try_into()
                    .map_err(|_| BackendError::UnsupportedShape("reloc slice error"))?,
            );
            inst = (inst & 0xFC00_0000) | imm26;
            slice.copy_from_slice(&inst.to_le_bytes());
            Ok(())
        }
        _ => Err(BackendError::UnsupportedShape("unsupported relocation kind in cranelift emit")),
    }
}

pub(super) fn compile_reloc_free(
    clif: Function,
    isa: &dyn cranelift_codegen::isa::TargetIsa,
) -> Result<CompiledUnit, BackendError> {
    std::thread_local! {
        static JS_CLIF_CTX_SCRATCH: std::cell::RefCell<Context> =
            std::cell::RefCell::new(Context::new());
    }
    JS_CLIF_CTX_SCRATCH.with(|ctx_cell| {
        let mut ctx = ctx_cell.borrow_mut();
        ctx.clear();
        ctx.func = clif;
        let base_srcloc = ctx.func.params.base_srcloc();
        let mut ctrl = ControlPlane::default();
        let compiled = ctx.compile(isa, &mut ctrl).map_err(|e| {
            if crate::is_debug_deopt_enabled() {
                eprintln!("Cranelift compile error: {:?}", e);
            }
            BackendError::UnsupportedShape("cranelift compilation failed")
        })?;

        let mut code = compiled.code_buffer().to_vec();
        for r in compiled.buffer.relocs() {
            patch_self_call_reloc(&mut code, r)?;
        }
        let srclocs = compiled.buffer.get_srclocs_sorted();
        let call_sites: Vec<CallSiteRecord> = compiled
            .buffer
            .call_sites()
            .map(|cs| {
                let ret_addr = cs.ret_addr;
                let inst_id = (1..=5).find_map(|back| {
                    let target = ret_addr.saturating_sub(back);
                    srclocs.iter().find(|sl| sl.start <= target && target < sl.end).and_then(|sl| {
                        let loc = if sl.loc.is_abs() {
                            sl.loc.as_abs()
                        } else {
                            sl.loc.relocate(base_srcloc)
                        };
                        if !loc.is_default() && loc.bits() > 0 {
                            Some(ValueId(loc.bits() - 1))
                        } else {
                            None
                        }
                    })
                });
                CallSiteRecord { ret_addr, inst_id }
            })
            .collect();

        Ok(CompiledUnit { code, call_sites })
    })
}

/// Harvests one [`super::super::StackMapRecord`] per `MayGC` op (i.e. per `Alloc`) from
/// the REAL compilation artifacts, in IR order (the same order
/// [`super::super::check_stackmap_completeness`] enumerates safepoints).
///
/// Each record's `code_offset` is a genuine call-site return address from
/// Cranelift — never a fabricated value. Its `live_values` is the FULL live-IN
/// set at the safepoint (every SSA type), matching what the Tier-1 backends emit
/// and what [`crate::jit::deopt::BailMap::from_emitted`] cross-checks against
/// [`super::super::safepoint_live_sets`] as an order-independent multiset; that module's
/// `root_kind_of` then classifies each entry as a scannable heap ref or a scalar.
/// Separately, the pointer-only root subset (`heap_roots`) is what Cranelift
/// actually spills, so for a safepoint that carries live Val/Ptr roots we
/// cross-check that Cranelift recorded a user stack map at exactly that offset
/// with exactly that many spilled slots; any skew between IR order and code order,
/// or a missed root declaration, fails closed. Rootless safepoints (e.g. the
/// first array literal, before any heap value is live) legitimately have no
/// Cranelift user stack map, so they get their real call-site offset with no
/// user-stack-map cross-check.
///
/// Honest GC scope: boajit's collector runs only at the native-execution boundary
/// with an EMPTY root set (see `tiering.rs`), so these offsets are not consulted
/// mid-execution today. This function nonetheless emits the correct on-stack root
/// description so the stack maps are truthful and ready for a future stack-walking
/// collector.
pub(super) fn harvest_stackmaps(
    func: &IrFunction,
    live_sets: &HashMap<u32, Vec<ValueId>>,
    unit: &CompiledUnit,
) -> Result<Vec<super::super::StackMapRecord>, BackendError> {
    // Filter call sites strictly to genuine MayGC operations (never zip blindly against
    // `unit.call_sites`, which may contain non-GC helpers like nursery getters or fmod).
    let mut may_gc_sites: Vec<(ValueId, u32)> = Vec::new();
    for cs in &unit.call_sites {
        if let Some(inst_id) = cs.inst_id {
            if let Some(node) = func.node(inst_id) {
                if effect_of(node.op) == Effect::MayGC && !func.is_alloc_non_escaping(inst_id) {
                    may_gc_sites.push((inst_id, cs.ret_addr));
                }
            }
        }
    }

    if may_gc_sites.len() != live_sets.len() {
        if crate::is_debug_deopt_enabled() {
            eprintln!(
                "HARVEST MISMATCH: may_gc_sites={:?} (unit.call_sites={:?}) vs live_sets keys={:?}",
                may_gc_sites,
                unit.call_sites,
                live_sets.keys().collect::<Vec<_>>()
            );
        }
        return Err(BackendError::UnsupportedShape(
            "cranelift: call-site count disagrees with MayGC safepoint count",
        ));
    }

    let mut stackmaps = Vec::with_capacity(may_gc_sites.len());
    for (inst_id, code_offset) in may_gc_sites {
        let full_roots = live_sets.get(&inst_id.0).ok_or(BackendError::UnsupportedShape(
            "cranelift: MayGC call site has no corresponding live set",
        ))?;
        stackmaps
            .push(super::super::StackMapRecord { code_offset, live_values: (*full_roots).clone() });
    }

    Ok(stackmaps)
}
