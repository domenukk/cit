use super::lower_field_ic::*;
use super::lower_raw_simd::*;
use super::*;

fn emit_field_slot_tag_guard(
    b: &mut FunctionBuilder,
    node_ty: IrType,
    expected_tag: Option<u32>,
    mem_flags: MemFlagsData,
    slots: Value,
    stub_slot_byte_offset: i32,
    bail: ClifBlock,
) {
    use crate::value::JitValue;
    if matches!(node_ty, IrType::Val | IrType::Ptr(_)) {
        let loaded_tag = b.ins().load(
            types::I32,
            mem_flags,
            slots,
            stub_slot_byte_offset + JitValue::TAG_OFFSET as i32,
        );
        let is_obj =
            b.ins().icmp_imm_s(IntCC::Equal, loaded_tag, crate::value::ValueTag::Object as i64);
        let is_nullish = b.ins().icmp_imm_s(
            IntCC::UnsignedLessThanOrEqual,
            loaded_tag,
            crate::value::ValueTag::Null as i64,
        );
        let tag_ok = b.ins().bor(is_obj, is_nullish);
        let tag_ok_b = b.create_block();
        b.ins().brif(tag_ok, tag_ok_b, &[], bail, &[]);
        b.switch_to_block(tag_ok_b);
        return;
    }
    let Some(tag) = expected_tag else {
        return;
    };
    let loaded_tag = b.ins().load(
        types::I32,
        mem_flags,
        slots,
        stub_slot_byte_offset + JitValue::TAG_OFFSET as i32,
    );
    let tag_mismatch = if node_ty == IrType::I32 {
        let is_i32 =
            b.ins().icmp_imm_s(IntCC::Equal, loaded_tag, crate::value::ValueTag::I32 as i64);
        let is_int =
            b.ins().icmp_imm_s(IntCC::Equal, loaded_tag, crate::value::ValueTag::Int as i64);
        let is_ok = b.ins().bor(is_i32, is_int);
        b.ins().icmp_imm_s(IntCC::Equal, is_ok, 0)
    } else {
        b.ins().icmp_imm_s(IntCC::NotEqual, loaded_tag, i64::from(tag))
    };
    let tag_ok_b = b.create_block();
    b.ins().brif(tag_mismatch, bail, &[], tag_ok_b, &[]);
    b.switch_to_block(tag_ok_b);
}

/// Lowers `OpCode::GetField`: property reading with IC fast path and shape checking.
pub(super) fn lower_get_field(
    b: &mut FunctionBuilder,
    vals: &mut FxHashMap<u32, Value>,
    iv: ValueId,
    node: &crate::jit::ir::Node,
    bail_block: &mut Option<ClifBlock>,
    cache: &mut BlockCache,
    ctx: &LowerCtx<'_>,
) -> Result<(), BackendError> {
    let func = ctx.func;
    let _ptr_ty = ctx.ptr_ty;
    let meta = func
        .field_meta(iv)
        .ok_or(BackendError::UnsupportedShape("GetField node has no FieldMeta side-table entry"))?;

    let expected_tag = match node.ty {
        IrType::Val | IrType::Ptr(_) => None,
        other => Some(super::super::expected_value_tag(other)?),
    };

    let base_iv = node.operands()[0];
    if !matches!(func.value_type(base_iv), IrType::Val | IrType::Ptr(_)) {
        let bail = get_or_create_bail_block(b, bail_block);
        b.ins().jump(bail, &[]);
        let unreachable_b = b.create_block();
        b.switch_to_block(unreachable_b);
        return Ok(());
    }

    let obj_ptr = value_of(vals, base_iv)?;
    let (stubs, shape_proven, shape_needed, shape_id) = prepare_clif_field_access(
        b,
        cache,
        bail_block,
        func,
        (iv, base_iv, obj_ptr),
        (&meta, node.ty),
    );
    let bail = get_or_create_bail_block(b, bail_block);

    crate::jit::backend::validate_inline_field_stubs(&stubs)?;
    let is_uniform = stubs.len() == 1
        || stubs
            .iter()
            .all(|s| s.slot_offset == stubs[0].slot_offset && s.elem_ty == stubs[0].elem_ty);
    if is_uniform {
        let stub = &stubs[0];
        if shape_needed {
            emit_uniform_pic_shape_guard(b, cache, obj_ptr, shape_id, &stubs, bail);
        }
        let slots = obj_ptr;
        let stub_slot_byte_offset = crate::jit::backend::checked_field_slot_offset_i32(
            stub.slot_offset,
            super::OBJ_HEADER_SIZE as usize,
        )?;
        let mem_flags = if shape_proven { MemFlagsData::trusted() } else { MemFlagsData::new() };

        let type_proven = func.is_type_proven(iv);
        if !type_proven {
            emit_field_slot_tag_guard(
                b,
                node.ty,
                expected_tag,
                mem_flags,
                slots,
                stub_slot_byte_offset,
                bail,
            );
        }

        let loaded_val = load_field_slot_payload(
            b,
            (node.ty, type_proven),
            _ptr_ty,
            mem_flags,
            slots,
            stub_slot_byte_offset,
        );
        vals.insert(iv.0, loaded_val);
    } else {
        let phi_val = lower_get_field_polymorphic(
            b,
            cache,
            obj_ptr,
            shape_id,
            (node.ty, expected_tag, _ptr_ty, bail),
            &stubs,
        )?;
        vals.insert(iv.0, phi_val);
    }
    Ok(())
}

fn store_field_slot_value(
    b: &mut FunctionBuilder,
    slots: Value,
    stub_slot_byte_offset: i32,
    mem_flags: MemFlagsData,
    tag_val: Value,
    val_to_store: Value,
    node_ty: IrType,
) {
    use crate::value::JitValue;
    b.ins().store(mem_flags, tag_val, slots, stub_slot_byte_offset + JitValue::TAG_OFFSET as i32);
    match node_ty {
        IrType::I32 | IrType::Bool => {
            let val_to_store_32 = if b.func.dfg.value_type(val_to_store) == types::I32 {
                val_to_store
            } else {
                b.ins().ireduce(types::I32, val_to_store)
            };
            let val_to_store_64 = b.ins().uextend(types::I64, val_to_store_32);
            b.ins().store(
                mem_flags,
                val_to_store_64,
                slots,
                stub_slot_byte_offset + JitValue::PAYLOAD_OFFSET as i32,
            );
        }
        IrType::F64 | IrType::Val | IrType::Ptr(_) => {
            b.ins().store(
                mem_flags,
                val_to_store,
                slots,
                stub_slot_byte_offset + JitValue::PAYLOAD_OFFSET as i32,
            );
        }
    }
}

fn lower_set_field_polymorphic(
    b: &mut FunctionBuilder,
    shape_id: Value,
    obj_ptr: Value,
    store_vals: (Value, Value, IrType),
    stubs: &[crate::jit::ic_guards::PicStub],
    bail: ClifBlock,
) -> Result<(), BackendError> {
    let (tag_val, val_to_store, node_ty) = store_vals;
    let merge_b = b.create_block();
    let num_stubs = stubs.len();

    for (i, stub) in stubs.iter().enumerate() {
        let is_match =
            b.ins().icmp_imm_s(IntCC::Equal, shape_id, i64::from(stub.shape_id.as_u32()));
        let next_stub_b = b.create_block();
        let hit_b = b.create_block();
        b.ins().brif(is_match, hit_b, &[], next_stub_b, &[]);

        b.switch_to_block(hit_b);
        let stub_slot_byte_offset = crate::jit::backend::checked_field_slot_offset_i32(
            stub.slot_offset,
            super::OBJ_HEADER_SIZE as usize,
        )?;
        store_field_slot_value(
            b,
            obj_ptr,
            stub_slot_byte_offset,
            MemFlagsData::new(),
            tag_val,
            val_to_store,
            node_ty,
        );
        b.ins().jump(merge_b, &[]);

        b.switch_to_block(next_stub_b);
        if i == num_stubs - 1 {
            b.ins().jump(bail, &[]);
        }
    }

    b.switch_to_block(merge_b);
    Ok(())
}

/// Lowers `OpCode::SetField`: property writing with IC fast path and shape checking.
pub(super) fn lower_set_field(
    b: &mut FunctionBuilder,
    vals: &mut FxHashMap<u32, Value>,
    iv: ValueId,
    node: &crate::jit::ir::Node,
    bail_block: &mut Option<ClifBlock>,
    cache: &mut BlockCache,
    ctx: &LowerCtx<'_>,
) -> Result<(), BackendError> {
    use crate::value::ValueTag;
    let func = ctx.func;
    let _ptr_ty = ctx.ptr_ty;
    let meta = func
        .field_meta(iv)
        .ok_or(BackendError::UnsupportedShape("SetField node has no FieldMeta side-table entry"))?;

    let base_iv = node.operands()[0];
    if !matches!(func.value_type(base_iv), IrType::Val | IrType::Ptr(_)) {
        let bail = get_or_create_bail_block(b, bail_block);
        b.ins().jump(bail, &[]);
        let unreachable_b = b.create_block();
        b.switch_to_block(unreachable_b);
        return Ok(());
    }

    let obj_ptr = value_of(vals, base_iv)?;
    let val_to_store = value_of(vals, node.operands()[1])?;
    let (stubs, shape_proven, shape_needed, shape_id) = prepare_clif_field_access(
        b,
        cache,
        bail_block,
        func,
        (iv, base_iv, obj_ptr),
        (&meta, node.ty),
    );
    let bail = get_or_create_bail_block(b, bail_block);

    crate::jit::backend::validate_inline_field_stubs(&stubs)?;
    let tag_val = match node.ty {
        IrType::Val | IrType::Ptr(_) if func.is_value_non_null_proven(node.operands()[1]) => {
            b.ins().iconst(types::I32, ValueTag::Object as i64)
        }
        IrType::Val | IrType::Ptr(_) => {
            let is_nullish = b.ins().icmp_imm_s(IntCC::UnsignedLessThanOrEqual, val_to_store, 1);
            let tag_nullish = b.ins().ireduce(types::I32, val_to_store);
            let tag_obj = b.ins().iconst(types::I32, ValueTag::Object as i64);
            b.ins().select(is_nullish, tag_nullish, tag_obj)
        }
        other => {
            let tag = super::super::expected_value_tag(other)?;
            b.ins().iconst(types::I32, i64::from(tag))
        }
    };

    let is_uniform = stubs.len() == 1
        || stubs
            .iter()
            .all(|s| s.slot_offset == stubs[0].slot_offset && s.elem_ty == stubs[0].elem_ty);
    if is_uniform {
        let stub = &stubs[0];
        if shape_needed {
            emit_uniform_pic_shape_guard(b, cache, obj_ptr, shape_id, &stubs, bail);
        }
        let slots = obj_ptr;
        let stub_slot_byte_offset = crate::jit::backend::checked_field_slot_offset_i32(
            stub.slot_offset,
            super::OBJ_HEADER_SIZE as usize,
        )?;
        let mem_flags = if shape_proven { MemFlagsData::trusted() } else { MemFlagsData::new() };
        store_field_slot_value(
            b,
            slots,
            stub_slot_byte_offset,
            mem_flags,
            tag_val,
            val_to_store,
            node.ty,
        );
    } else {
        lower_set_field_polymorphic(
            b,
            shape_id,
            obj_ptr,
            (tag_val, val_to_store, node.ty),
            &stubs,
            bail,
        )?;
    }
    Ok(())
}

pub(super) fn emit_clif_exact_shape_guard(
    b: &mut FunctionBuilder,
    cache: &mut BlockCache,
    shape_proven: bool,
    obj_ptr: Value,
    expected_shape_id: u32,
    bail: ClifBlock,
) {
    if !shape_proven && !cache.shapes.contains(&(obj_ptr, expected_shape_id)) {
        let shape_id = if let Some(&cached_shape_id) = cache.shape_ids.get(&obj_ptr) {
            cached_shape_id
        } else {
            let s = b.ins().load(
                types::I32,
                MemFlagsData::trusted(),
                obj_ptr,
                crate::value::ObjHeader::SHAPE_ID_OFFSET as i32,
            );
            cache.shape_ids.insert(obj_ptr, s);
            s
        };
        let shape_mismatch =
            b.ins().icmp_imm_s(IntCC::NotEqual, shape_id, i64::from(expected_shape_id));
        let shape_ok = b.create_block();
        b.ins().brif(shape_mismatch, bail, &[], shape_ok, &[]);
        b.switch_to_block(shape_ok);
        cache.shapes.insert((obj_ptr, expected_shape_id));
    }
}

fn emit_clif_array_shape_guard(
    b: &mut FunctionBuilder,
    cache: &mut BlockCache,
    shape_proven: bool,
    obj_ptr: Value,
    bail: ClifBlock,
) {
    emit_clif_exact_shape_guard(
        b,
        cache,
        shape_proven,
        obj_ptr,
        crate::value::ARRAY_SHAPE_ID,
        bail,
    );
}

fn emit_clif_array_or_typed_array_len_shape_guard(
    b: &mut FunctionBuilder,
    cache: &mut BlockCache,
    shape_proven: bool,
    obj_ptr: Value,
    bail: ClifBlock,
) {
    if shape_proven {
        return;
    }
    let already_proven = cache.shapes.iter().any(|&(ptr, sid)| {
        ptr == obj_ptr
            && (sid == crate::value::ARRAY_SHAPE_ID
                || sid >= crate::value::TYPED_ARRAY_MIN_SHAPE_ID)
    });
    if already_proven {
        return;
    }
    let shape_id = if let Some(&cached_shape_id) = cache.shape_ids.get(&obj_ptr) {
        cached_shape_id
    } else {
        let s = b.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            obj_ptr,
            crate::value::ObjHeader::SHAPE_ID_OFFSET as i32,
        );
        cache.shape_ids.insert(obj_ptr, s);
        s
    };
    let is_arr =
        b.ins().icmp_imm_s(IntCC::Equal, shape_id, i64::from(crate::value::ARRAY_SHAPE_ID));
    let is_ta = b.ins().icmp_imm_u(
        IntCC::UnsignedGreaterThanOrEqual,
        shape_id,
        i64::from(crate::value::TYPED_ARRAY_MIN_SHAPE_ID),
    );
    let shape_ok_cond = b.ins().bor(is_arr, is_ta);
    let shape_ok = b.create_block();
    b.ins().brif(shape_ok_cond, shape_ok, &[], bail, &[]);
    b.switch_to_block(shape_ok);
}

/// Lowers `OpCode::ArrayLen`: array or typed-array length access with receiver null and shape guards.
pub(super) fn lower_array_len(
    b: &mut FunctionBuilder,
    vals: &mut FxHashMap<u32, Value>,
    iv: ValueId,
    node: &crate::jit::ir::Node,
    bail_block: &mut Option<ClifBlock>,
    cache: &mut BlockCache,
    ctx: &LowerCtx<'_>,
) -> Result<(), BackendError> {
    let func = ctx.func;
    let base_iv = node.operands()[0];
    if !matches!(func.value_type(base_iv), IrType::Val | IrType::Ptr(_)) {
        let bail = get_or_create_bail_block(b, bail_block);
        b.ins().jump(bail, &[]);
        let unreachable_b = b.create_block();
        b.switch_to_block(unreachable_b);
        return Ok(());
    }
    let obj_ptr = value_of(vals, node.operands()[0])?;
    let shape_proven = func.is_shape_proven(iv);
    let non_null_proven =
        func.is_value_non_null_proven(node.operands()[0]) || func.is_non_null_proven(iv);
    // FAIL-CLOSED: bail on a null/undefined base BEFORE any deref of `obj_ptr`.
    if !non_null_proven {
        lower_receiver_null_guard(b, obj_ptr, cache, bail_block);
    } else {
        cache.null_checked.insert(obj_ptr);
    }
    let bail = get_or_create_bail_block(b, bail_block);
    emit_clif_array_or_typed_array_len_shape_guard(b, cache, shape_proven, obj_ptr, bail);
    let len = if let Some(&cached_len) = cache.lens.get(&obj_ptr) {
        cached_len
    } else {
        let l = b.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            obj_ptr,
            crate::value::ObjHeader::LEN_OFFSET as i32,
        );
        cache.lens.insert(obj_ptr, l);
        l
    };
    vals.insert(iv.0, len);
    Ok(())
}

fn build_clif_call_direct_sig_and_args(
    b: &mut FunctionBuilder,
    vals: &FxHashMap<u32, Value>,
    sig: &crate::jit::ir::CalleeSig,
    ops: &[ValueId],
    ptr_ty: cranelift_codegen::ir::Type,
    reg_depth_arg: Option<Value>,
    single_i64_ret: bool,
) -> Result<(cranelift_codegen::ir::SigRef, Vec<Value>, Option<Value>), BackendError> {
    use cranelift_codegen::ir::{StackSlotData, StackSlotKind};
    let mut call_sig = Signature::new(b.func.signature.call_conv);
    for &param_ty in &sig.params {
        match param_ty {
            IrType::I32 | IrType::Bool => call_sig.params.push(AbiParam::new(types::I32)),
            IrType::F64 => call_sig.params.push(AbiParam::new(types::I64)),
            IrType::Val | IrType::Ptr(_) => call_sig.params.push(AbiParam::new(ptr_ty)),
        }
    }
    if reg_depth_arg.is_some() {
        call_sig.params.push(AbiParam::new(types::I32));
    }
    let out_ret_slot = if USE_OUT_PTR_RET_ABI {
        call_sig.params.push(AbiParam::new(ptr_ty));
        let ss = b.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            core::mem::size_of::<NativeRet>() as u32,
            3,
        ));
        Some(b.ins().stack_addr(ptr_ty, ss, 0))
    } else {
        call_sig.returns.push(AbiParam::new(types::I64));
        if !single_i64_ret {
            #[cfg(all(target_arch = "x86_64", unix))]
            call_sig.returns.push(AbiParam::new(types::F64));
            #[cfg(all(target_arch = "aarch64", unix))]
            call_sig.returns.push(AbiParam::new(types::I64));
        }
        None
    };

    let mut call_args = Vec::with_capacity(
        ops.len() + usize::from(reg_depth_arg.is_some()) + usize::from(out_ret_slot.is_some()),
    );
    for (i, &op) in ops.iter().enumerate() {
        let v_val = value_of(vals, op)?;
        if sig.params.get(i) == Some(&IrType::F64) {
            call_args.push(b.ins().bitcast(types::I64, MemFlagsData::new(), v_val));
        } else if sig.params.get(i) == Some(&IrType::Bool)
            && b.func.dfg.value_type(v_val) != types::I32
        {
            call_args.push(b.ins().uextend(types::I32, v_val));
        } else {
            call_args.push(v_val);
        }
    }
    if let Some(depth_v) = reg_depth_arg {
        call_args.push(depth_v);
    }
    if let Some(out_ptr) = out_ret_slot {
        call_args.push(out_ptr);
    }
    Ok((b.import_signature(call_sig), call_args, out_ret_slot))
}

fn next_reg_call_depth(
    b: &mut FunctionBuilder,
    cache: &mut BlockCache,
    caller_depth: Option<Value>,
    bail_block: &mut Option<ClifBlock>,
) -> Value {
    let Some(cur_depth) = caller_depth else {
        return b.ins().iconst(types::I32, 1);
    };
    if let Some(cached_next) = cache.next_call_depth {
        return cached_next;
    }
    let at_limit = b.ins().icmp_imm_s(
        IntCC::UnsignedGreaterThanOrEqual,
        cur_depth,
        i64::from(crate::jit::exec_budget::MAX_NATIVE_CALL_DEPTH),
    );
    let bail = get_or_create_bail_block(b, bail_block);
    let call_ok = b.create_block();
    b.ins().brif(at_limit, bail, &[], call_ok, &[]);
    b.switch_to_block(call_ok);
    let next = b.ins().iadd_imm_s(cur_depth, 1);
    cache.next_call_depth = Some(next);
    next
}

fn emit_call_depth_guard(
    b: &mut FunctionBuilder,
    exec_budget: Option<Value>,
    bail_block: &mut Option<ClifBlock>,
) -> Option<(Value, Value)> {
    let budget_ptr = exec_budget?;
    let depth = b.ins().load(
        types::I32,
        MemFlagsData::trusted(),
        budget_ptr,
        crate::jit::exec_budget::ExecBudget::CALL_DEPTH_OFFSET,
    );
    let at_limit = b.ins().icmp_imm_s(
        IntCC::UnsignedGreaterThanOrEqual,
        depth,
        i64::from(crate::jit::exec_budget::MAX_NATIVE_CALL_DEPTH),
    );
    let bail = get_or_create_bail_block(b, bail_block);
    let call_ok = b.create_block();
    b.ins().brif(at_limit, bail, &[], call_ok, &[]);
    b.switch_to_block(call_ok);
    let next_depth = b.ins().iadd_imm_s(depth, 1);
    b.ins().store(
        MemFlagsData::trusted(),
        next_depth,
        budget_ptr,
        crate::jit::exec_budget::ExecBudget::CALL_DEPTH_OFFSET,
    );
    Some((budget_ptr, depth))
}

fn emit_direct_or_indirect_call(
    b: &mut FunctionBuilder,
    func: &IrFunction,
    iv: ValueId,
    callee_id: crate::jit::ir::CalleeId,
    is_self_call: bool,
    (sig_ref, call_args, ptr_ty): (cranelift_codegen::ir::SigRef, &[Value], types::Type),
) -> Result<cranelift_codegen::ir::Inst, BackendError> {
    if is_self_call {
        let uref = b.func.declare_imported_user_function(cranelift_codegen::ir::UserExternalName {
            namespace: 0,
            index: 0,
        });
        let ext_data = cranelift_codegen::ir::ExtFuncData {
            name: cranelift_codegen::ir::ExternalName::User(uref),
            signature: sig_ref,
            colocated: true,
            patchable: false,
        };
        let func_ref = b.import_function(ext_data);
        b.set_srcloc(cranelift_codegen::ir::SourceLoc::new(iv.0 + 1));
        Ok(b.ins().call(func_ref, call_args))
    } else {
        let Some(callee_addr) = func.callee_entry_addr(callee_id).filter(|&a| a != 0) else {
            return Err(BackendError::UnsupportedShape(
                "CallDirect callee entry address is 0 or unassigned",
            ));
        };
        let callee_fn_val = b.ins().iconst(ptr_ty, callee_addr as i64);
        b.set_srcloc(cranelift_codegen::ir::SourceLoc::new(iv.0 + 1));
        Ok(b.ins().call_indirect(sig_ref, callee_fn_val, call_args))
    }
}

/// Lowers `OpCode::CallDirect`: reloc-free direct call to compiled callee using the target
/// [`NativeRet`] ABI (dual-register on Unix `x86_64`/`aarch64`, out-pointer on Windows/RISC-V/s390x).
pub(super) fn lower_call_direct(
    b: &mut FunctionBuilder,
    vals: &mut FxHashMap<u32, Value>,
    iv: ValueId,
    node: &crate::jit::ir::Node,
    bail_block: &mut Option<ClifBlock>,
    cache: &mut BlockCache,
    ctx: &LowerCtx<'_>,
) -> Result<(), BackendError> {
    use crate::jit::ir::CalleeRef;
    let func = ctx.func;
    let ptr_ty = ctx.ptr_ty;
    let callee_ref = func
        .callee_ref(iv)
        .ok_or(BackendError::UnsupportedShape("CallDirect node missing its CalleeRef metadata"))?;
    let (callee_id, sig) = match callee_ref {
        CalleeRef::Direct { callee_id, sig } => (*callee_id, sig),
        CalleeRef::Indirect { .. } => {
            return Err(BackendError::UnsupportedShape("indirect call in call_direct handler"));
        }
    };
    let is_self_call = func.self_callee_id() == Some(callee_id);
    let is_reg_depth = func.is_callee_reg_call_depth(callee_id);
    let is_single_i64_ret = !USE_OUT_PTR_RET_ABI && func.is_callee_single_i64_ret(callee_id);
    let reg_depth_arg = if is_reg_depth {
        Some(next_reg_call_depth(b, cache, ctx.call_depth_val, bail_block))
    } else {
        None
    };
    let (sig_ref, call_args, out_ret_slot) = build_clif_call_direct_sig_and_args(
        b,
        vals,
        sig,
        node.operands(),
        ptr_ty,
        reg_depth_arg,
        is_single_i64_ret,
    )?;
    let budget_and_depth = if is_reg_depth {
        None
    } else {
        let budget_ptr =
            super::lower_budget::resolve_lazy_exec_budget(b, cache, ctx.exec_budget, ptr_ty);
        emit_call_depth_guard(b, budget_ptr, bail_block)
    };

    let call_inst = emit_direct_or_indirect_call(
        b,
        func,
        iv,
        callee_id,
        is_self_call,
        (sig_ref, &call_args, ptr_ty),
    )?;
    if let Some((budget_ptr, prev_depth)) = budget_and_depth {
        b.ins().store(
            MemFlagsData::trusted(),
            prev_depth,
            budget_ptr,
            crate::jit::exec_budget::ExecBudget::CALL_DEPTH_OFFSET,
        );
    }
    let (status, fp_res) = if let Some(out_ptr) = out_ret_slot {
        let s =
            b.ins().load(types::I64, MemFlagsData::trusted(), out_ptr, NativeRet::STATUS_OFFSET);
        let fp = b.ins().load(types::F64, MemFlagsData::trusted(), out_ptr, NativeRet::FP_OFFSET);
        (s, Some(fp))
    } else if is_single_i64_ret {
        (b.inst_results(call_inst)[0], None)
    } else {
        (b.inst_results(call_inst)[0], Some(b.inst_results(call_inst)[1]))
    };

    if is_self_call || !func.is_callee_infallible(callee_id) {
        let bail = get_or_create_bail_block(b, bail_block);
        let is_bail = b.ins().icmp_imm_s(IntCC::SignedLessThan, status, 0);
        let cont_b = b.create_block();
        b.ins().brif(is_bail, bail, &[], cont_b, &[]);
        b.switch_to_block(cont_b);
    }

    let res_val = match sig.ret {
        IrType::I32 => b.ins().ireduce(types::I32, status),
        IrType::Bool => {
            let low32 = b.ins().ireduce(types::I32, status);
            b.ins().band_imm_u(low32, 1)
        }
        IrType::Val | IrType::Ptr(_) => status,
        IrType::F64 => {
            let fp_val = fp_res.ok_or(BackendError::UnsupportedShape(
                "single-i64 callee returned to F64 call site",
            ))?;
            if b.func.dfg.value_type(fp_val) == types::F64 {
                fp_val
            } else {
                b.ins().bitcast(types::F64, MemFlagsData::new(), fp_val)
            }
        }
    };
    vals.insert(iv.0, res_val);
    Ok(())
}

pub(super) fn emit_clif_array_bounds_guard(
    b: &mut FunctionBuilder,
    cache: &mut BlockCache,
    func: &IrFunction,
    iv: ValueId,
    obj_ptr: Value,
    idx: Value,
    bail: ClifBlock,
) {
    let slh = crate::jit::slh::is_enabled();
    if (!func.is_bounds_proven(iv) && !cache.bounds_checked.contains(&(obj_ptr, idx))) || slh {
        let len = if let Some(&cached_len) = cache.lens.get(&obj_ptr) {
            cached_len
        } else {
            let l = b.ins().load(
                types::I32,
                MemFlagsData::trusted(),
                obj_ptr,
                crate::value::ObjHeader::LEN_OFFSET as i32,
            );
            cache.lens.insert(obj_ptr, l);
            l
        };
        let oob = b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, idx, len);
        let cont_b = b.create_block();
        b.ins().brif(oob, bail, &[], cont_b, &[]);
        b.switch_to_block(cont_b);
        if !slh {
            cache.bounds_checked.insert((obj_ptr, idx));
        }
    }
}

pub(super) fn compute_boxed_elem_addr(
    b: &mut FunctionBuilder,
    cache: &mut BlockCache,
    func: &IrFunction,
    obj_ptr: Value,
    idx_iv: ValueId,
    idx: Value,
    (inline_slots, slot_stride): (bool, usize),
) -> (Value, i32) {
    let ptr_ty = b.func.dfg.value_type(obj_ptr);
    let (base_ptr, base_disp) = if inline_slots {
        (obj_ptr, super::OBJ_HEADER_SIZE as i32)
    } else {
        (super::lower_field_ic::get_or_load_obj_slots(b, cache, obj_ptr, ptr_ty), 0)
    };
    match func.const_value(idx_iv) {
        Some(ConstValue::I32(c)) if (0..=65_536).contains(&c) => {
            let offset = base_disp + c * (slot_stride as i32);
            (base_ptr, offset)
        }
        _ => {
            if slot_stride == crate::value::ObjHeader::SLOT_STRIDE {
                if let Some(&cached_base) = cache.elem_bases.get(&(base_ptr, idx)) {
                    return (cached_base, base_disp);
                }
            }
            let scale_key = (Value::from_u32(u32::MAX - (slot_stride as u32)), idx);
            let elem_offset = if let Some(&off) = cache.elem_bases.get(&scale_key) {
                off
            } else {
                let idx_i64 = b.ins().uextend(ptr_ty, idx);
                let off = b.ins().ishl_imm_u(idx_i64, i64::from(slot_stride.trailing_zeros()));
                cache.elem_bases.insert(scale_key, off);
                off
            };
            let base = b.ins().iadd(base_ptr, elem_offset);
            if slot_stride == crate::value::ObjHeader::SLOT_STRIDE {
                cache.elem_bases.insert((base_ptr, idx), base);
            }
            (base, base_disp)
        }
    }
}

fn emit_load_elem_tag_guard(
    b: &mut FunctionBuilder,
    node_ty: IrType,
    expected_tag: Option<u32>,
    mem_flags: MemFlagsData,
    elem_base: Value,
    elem_base_offset: i32,
    bail: ClifBlock,
) {
    use crate::value::JitValue;
    if matches!(node_ty, IrType::Val | IrType::Ptr(_)) {
        let tag = b.ins().load(
            types::I32,
            mem_flags,
            elem_base,
            elem_base_offset + JitValue::TAG_OFFSET as i32,
        );
        let is_obj = b.ins().icmp_imm_s(IntCC::Equal, tag, crate::value::ValueTag::Object as i64);
        let is_nullish = b.ins().icmp_imm_s(
            IntCC::UnsignedLessThanOrEqual,
            tag,
            crate::value::ValueTag::Null as i64,
        );
        let tag_ok_cond = b.ins().bor(is_obj, is_nullish);
        let tag_ok_b = b.create_block();
        b.ins().brif(tag_ok_cond, tag_ok_b, &[], bail, &[]);
        b.switch_to_block(tag_ok_b);
    } else if let Some(expected_tag) = expected_tag {
        let tag = b.ins().load(
            types::I32,
            mem_flags,
            elem_base,
            elem_base_offset + JitValue::TAG_OFFSET as i32,
        );
        let tag_mismatch = if node_ty == IrType::I32 {
            let is_i32 = b.ins().icmp_imm_s(IntCC::Equal, tag, crate::value::ValueTag::I32 as i64);
            let is_int = b.ins().icmp_imm_s(IntCC::Equal, tag, crate::value::ValueTag::Int as i64);
            let is_ok = b.ins().bor(is_i32, is_int);
            b.ins().icmp_imm_s(IntCC::Equal, is_ok, 0)
        } else {
            b.ins().icmp_imm_s(IntCC::NotEqual, tag, i64::from(expected_tag))
        };
        let cont_t = b.create_block();
        b.ins().brif(tag_mismatch, bail, &[], cont_t, &[]);
        b.switch_to_block(cont_t);
    }
}

/// Lowers `OpCode::Load`: indexed heap array element load with bounds, shape, and type validation.
pub(super) fn lower_load(
    b: &mut FunctionBuilder,
    vals: &mut FxHashMap<u32, Value>,
    iv: ValueId,
    node: &crate::jit::ir::Node,
    bail_block: &mut Option<ClifBlock>,
    cache: &mut BlockCache,
    ctx: &LowerCtx<'_>,
) -> Result<(), BackendError> {
    use crate::value::JitValue;
    let func = ctx.func;
    let base_iv = node.operands()[0];
    if !matches!(func.value_type(base_iv), IrType::Val | IrType::Ptr(_)) {
        let bail = get_or_create_bail_block(b, bail_block);
        b.ins().jump(bail, &[]);
        let unreachable_b = b.create_block();
        b.switch_to_block(unreachable_b);
        return Ok(());
    }
    let expected_tag = match node.ty {
        IrType::Val | IrType::Ptr(_) => None,
        other => Some(super::super::expected_value_tag(other)?),
    };
    let obj_ptr = value_of(vals, base_iv)?;
    let idx = value_of(vals, node.operands()[1])?;

    let shape_proven = func.is_shape_proven(iv);
    let non_null_proven = func.is_value_non_null_proven(base_iv) || func.is_non_null_proven(iv);

    // FAIL-CLOSED: bail on a null/undefined base BEFORE any deref of `obj_ptr`.
    if !non_null_proven {
        lower_receiver_null_guard(b, obj_ptr, cache, bail_block);
    }

    let bail = get_or_create_bail_block(b, bail_block);
    emit_clif_array_shape_guard(b, cache, shape_proven, obj_ptr, bail);
    emit_clif_array_bounds_guard(b, cache, func, iv, obj_ptr, idx, bail);
    let origin = func.resolve_origin_alloc(base_iv).unwrap_or(base_iv);
    let mem_flags = super::stack_alloc_mem_flags(b, func, origin, func.is_bounds_proven(iv));
    let inline_slots = true;
    let packed_stride = super::packed_scalar_stack_stride(func, origin);
    let slot_stride = packed_stride.map_or(crate::value::ObjHeader::SLOT_STRIDE, usize::from);
    let (elem_base, elem_base_offset) = compute_boxed_elem_addr(
        b,
        cache,
        func,
        obj_ptr,
        node.operands()[1],
        idx,
        (inline_slots, slot_stride),
    );

    if packed_stride.is_none()
        && !func.is_type_proven(iv)
        && !is_alloc_homogeneously_typed(func, origin, node.ty)
    {
        emit_load_elem_tag_guard(
            b,
            node.ty,
            expected_tag,
            mem_flags,
            elem_base,
            elem_base_offset,
            bail,
        );
    }

    let clif_ty = match node.ty {
        IrType::I32 | IrType::Bool => types::I32,
        IrType::F64 => types::F64,
        IrType::Val | IrType::Ptr(_) => types::I64,
    };
    let payload_off = if packed_stride.is_some() { 0 } else { JitValue::PAYLOAD_OFFSET as i32 };
    let mut val = b.ins().load(clif_ty, mem_flags, elem_base, elem_base_offset + payload_off);
    if packed_stride.is_none()
        && !func.is_type_proven(iv)
        && matches!(node.ty, IrType::Val | IrType::Ptr(_))
    {
        let loaded_tag = b.ins().load(
            types::I32,
            mem_flags,
            elem_base,
            elem_base_offset + JitValue::TAG_OFFSET as i32,
        );
        let is_nullish = b.ins().icmp_imm_s(
            IntCC::UnsignedLessThanOrEqual,
            loaded_tag,
            crate::value::ValueTag::Null as i64,
        );
        let tag_u64 = b.ins().uextend(clif_ty, loaded_tag);
        val = b.ins().select(is_nullish, tag_u64, val);
    }
    vals.insert(iv.0, val);
    Ok(())
}

fn emit_store_elem_tag(
    b: &mut FunctionBuilder,
    tag: Option<u32>,
    val: Value,
    mem_flags: MemFlagsData,
    elem_base: Value,
    elem_base_offset: i32,
) {
    use crate::value::JitValue;
    let val_ty = b.func.dfg.value_type(val);
    let tag_val = if let Some(tag_const) = tag {
        b.ins().iconst(types::I32, i64::from(tag_const))
    } else if val_ty == types::F64 {
        b.ins().iconst(types::I32, crate::value::ValueTag::F64 as i64)
    } else {
        let is_nullish = b.ins().icmp_imm_s(IntCC::UnsignedLessThanOrEqual, val, 1);
        let tag_nullish = b.ins().ireduce(types::I32, val);
        let tag_obj = b.ins().iconst(types::I32, crate::value::ValueTag::Object as i64);
        b.ins().select(is_nullish, tag_nullish, tag_obj)
    };
    b.ins().store(mem_flags, tag_val, elem_base, elem_base_offset + JitValue::TAG_OFFSET as i32);
}

/// Lowers `OpCode::Store`: indexed heap array element store with bounds checking and tag materialization.
pub(super) fn lower_store(
    b: &mut FunctionBuilder,
    vals: &mut FxHashMap<u32, Value>,
    iv: ValueId,
    node: &crate::jit::ir::Node,
    bail_block: &mut Option<ClifBlock>,
    cache: &mut BlockCache,
    ctx: &LowerCtx<'_>,
) -> Result<(), BackendError> {
    use crate::value::JitValue;
    let func = ctx.func;
    let base_iv = node.operands()[0];
    if !matches!(func.value_type(base_iv), IrType::Val | IrType::Ptr(_)) {
        let bail = get_or_create_bail_block(b, bail_block);
        b.ins().jump(bail, &[]);
        let unreachable_b = b.create_block();
        b.switch_to_block(unreachable_b);
        return Ok(());
    }
    let val_iv = node.operands()[2];
    let tag = match node.ty {
        IrType::Val if func.is_value_non_null_proven(val_iv) => {
            Some(crate::value::ValueTag::Object as u32)
        }
        IrType::Val | IrType::Ptr(_) => None,
        other => Some(super::super::expected_value_tag(other)?),
    };
    let obj_ptr = value_of(vals, base_iv)?;
    let idx = value_of(vals, node.operands()[1])?;
    let val = value_of(vals, node.operands()[2])?;

    // FAIL-CLOSED: bail on a null/undefined base BEFORE any deref of `obj_ptr`.
    if !func.is_value_non_null_proven(base_iv) && !func.is_non_null_proven(iv) {
        lower_receiver_null_guard(b, obj_ptr, cache, bail_block);
    } else {
        cache.null_checked.insert(obj_ptr);
    }

    let bail = get_or_create_bail_block(b, bail_block);
    emit_clif_array_shape_guard(b, cache, func.is_shape_proven(iv), obj_ptr, bail);
    emit_clif_array_bounds_guard(b, cache, func, iv, obj_ptr, idx, bail);
    let origin = func.resolve_origin_alloc(base_iv).unwrap_or(base_iv);
    let is_non_esc_stack = func.node(origin).is_some_and(|n| n.op == OpCode::Alloc)
        && func.is_alloc_non_escaping(origin);
    let inline_slots = is_non_esc_stack
        || func.is_shape_proven(iv)
        || func.alloc_shape_id(base_iv).is_some_and(|s| {
            crate::value::TypedArrayKind::from_shape_id(s.as_u32()).is_none()
                && s.as_u32() != crate::value::CONTEXT_SHAPE_ID
        });
    let packed_stride = super::packed_scalar_stack_stride(func, origin);
    let slot_stride = packed_stride.map_or(crate::value::ObjHeader::SLOT_STRIDE, usize::from);
    let (elem_base, elem_base_offset) = compute_boxed_elem_addr(
        b,
        cache,
        func,
        obj_ptr,
        node.operands()[1],
        idx,
        (inline_slots, slot_stride),
    );

    let mem_flags = super::stack_alloc_mem_flags(b, func, origin, func.is_bounds_proven(iv));

    let is_alloc_block = func
        .blocks()
        .iter()
        .find(|b| b.insts().contains(&origin))
        .is_some_and(|b| b.insts().contains(&iv));

    let can_elide_tag = packed_stride.is_some()
        || (!is_alloc_block
            && !matches!(node.ty, IrType::Val | IrType::Ptr(_))
            && is_alloc_homogeneously_typed(func, origin, node.ty));

    if !can_elide_tag {
        emit_store_elem_tag(b, tag, val, mem_flags, elem_base, elem_base_offset);
    }
    let payload_off = if packed_stride.is_some() { 0 } else { JitValue::PAYLOAD_OFFSET as i32 };
    match node.ty {
        IrType::I32 | IrType::Bool => {
            let val_32 = if b.func.dfg.value_type(val) == types::I32 {
                val
            } else {
                b.ins().ireduce(types::I32, val)
            };
            let val_to_store =
                if packed_stride.is_some() { val_32 } else { b.ins().uextend(types::I64, val_32) };
            b.ins().store(mem_flags, val_to_store, elem_base, elem_base_offset + payload_off);
        }
        IrType::F64 | IrType::Val | IrType::Ptr(_) => {
            b.ins().store(mem_flags, val, elem_base, elem_base_offset + payload_off);
        }
    }
    Ok(())
}

/// Lowers `OpCode::LoadRaw`: raw flat typed-array buffer load (1, 2, 4, 8 bytes).
pub(super) fn lower_load_raw(
    b: &mut FunctionBuilder,
    vals: &mut FxHashMap<u32, Value>,
    iv: ValueId,
    node: &crate::jit::ir::Node,
    bail_block: &mut Option<ClifBlock>,
    cache: &mut BlockCache,
    ctx: &LowerCtx<'_>,
) -> Result<(), BackendError> {
    if let Some(&preloaded) = cache.preloaded_lanes.get(&iv) {
        vals.insert(iv.0, preloaded);
        return Ok(());
    }

    use crate::value::TypedArrayKind;
    let func = ctx.func;
    let kind = func
        .load_raw_kind(iv)
        .ok_or(BackendError::UnsupportedShape("LoadRaw node has no TypedArrayKind metadata"))?;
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

    if try_lower_simd_adjacent_load_raw(
        b,
        vals,
        cache,
        func,
        iv,
        (base_iv, idx_iv, kind),
        (elem_base, elem_base_offset, mem_flags),
    ) {
        return Ok(());
    }

    let val = match kind {
        TypedArrayKind::Float64 => b.ins().load(types::F64, mem_flags, elem_base, elem_base_offset),
        TypedArrayKind::Float32 => {
            let raw = b.ins().load(types::F32, mem_flags, elem_base, elem_base_offset);
            b.ins().fpromote(types::F64, raw)
        }
        TypedArrayKind::Uint32 => {
            let raw = b.ins().load(types::I32, mem_flags, elem_base, elem_base_offset);
            b.ins().fcvt_from_uint(types::F64, raw)
        }
        TypedArrayKind::Int32 => b.ins().load(types::I32, mem_flags, elem_base, elem_base_offset),
        TypedArrayKind::Int16 => {
            let raw = b.ins().load(types::I16, mem_flags, elem_base, elem_base_offset);
            b.ins().sextend(types::I32, raw)
        }
        TypedArrayKind::Uint16 => {
            let raw = b.ins().load(types::I16, mem_flags, elem_base, elem_base_offset);
            b.ins().uextend(types::I32, raw)
        }
        TypedArrayKind::Int8 => {
            let raw = b.ins().load(types::I8, mem_flags, elem_base, elem_base_offset);
            b.ins().sextend(types::I32, raw)
        }
        TypedArrayKind::Uint8 | TypedArrayKind::Uint8Clamped => {
            let raw = b.ins().load(types::I8, mem_flags, elem_base, elem_base_offset);
            b.ins().uextend(types::I32, raw)
        }
    };
    vals.insert(iv.0, val);
    Ok(())
}
