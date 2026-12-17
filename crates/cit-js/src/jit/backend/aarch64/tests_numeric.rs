pub(super) use super::backend_impl::*;
pub(super) use super::*;

pub(super) use crate::jit::backend::{publish, MemfdExecAllocator, BAIL_SENTINEL};
pub(super) use crate::jit::ir::{CalleeId, CalleeSig, PushableOp};
pub(super) use crate::sandbox::{CodePointerHandle, CodePointerTable};
pub(super) use parking_lot::Mutex;
pub(super) use std::sync::Arc;

// --- encoder unit tests --------------------------------------------------
#[test]
pub(super) fn mem_encoders_match_reference_bytes() {
    // ldr w0, [sp, #8]  => imm12 = 8/4 = 2.
    let mut c = Vec::new();
    emit_load_w(&mut c, 0, 8).unwrap();
    assert_eq!(u32::from_le_bytes(c.try_into().unwrap()), 0xB940_0BE0);

    // str w1, [sp, #16] => imm12 = 16/4 = 4.
    let mut c = Vec::new();
    emit_store_w(&mut c, 1, 16).unwrap();
    assert_eq!(u32::from_le_bytes(c.try_into().unwrap()), 0xB900_13E1);

    // ldr x1, [sp, #8]  => imm12 = 8/8 = 1.
    let mut c = Vec::new();
    emit_load_x(&mut c, 1, 8).unwrap();
    assert_eq!(u32::from_le_bytes(c.try_into().unwrap()), 0xF940_07E1);

    // ldr d0, [sp, #8]  => imm12 = 1.
    let mut c = Vec::new();
    emit_load_d(&mut c, 0, 8).unwrap();
    assert_eq!(u32::from_le_bytes(c.try_into().unwrap()), 0xFD40_07E0);

    // str d0, [sp, #24] => imm12 = 3.
    let mut c = Vec::new();
    emit_store_d(&mut c, 0, 24).unwrap();
    assert_eq!(u32::from_le_bytes(c.try_into().unwrap()), 0xFD00_0FE0);
}

#[test]
pub(super) fn mem_encoders_fail_closed_out_of_reach() {
    let mut c = Vec::new();
    // imm12 for a W access maxes at 4095*4 = 16380; 16384 overflows.
    assert!(emit_load_w(&mut c, 0, 16384).is_err());
    // Non-aligned displacement for a D access.
    assert!(emit_load_d(&mut c, 0, 4).is_err());
}

#[test]
pub(super) fn frame_and_movz_encoders_match_reference_bytes() {
    // sub sp, sp, #32.
    let mut c = Vec::new();
    emit_frame_adjust(&mut c, true, 32).unwrap();
    assert_eq!(u32::from_le_bytes(c.try_into().unwrap()), 0xD100_83FF);

    // add sp, sp, #32.
    let mut c = Vec::new();
    emit_frame_adjust(&mut c, false, 32).unwrap();
    assert_eq!(u32::from_le_bytes(c.try_into().unwrap()), 0x9100_83FF);

    // movz x0, #0x8000, lsl #48  (the bail sentinel 1<<63).
    let mut c = Vec::new();
    emit_movz_x(&mut c, 0, 0x8000, 3);
    let word = u32::from_le_bytes(c.try_into().unwrap());
    assert_eq!(word, 0xD2F0_0000);
}

#[test]
pub(super) fn ret_word_is_canonical() {
    assert_eq!(RET.to_le_bytes(), [0xC0, 0x03, 0x5F, 0xD6]);
}

#[test]
pub(super) fn all_patch_free_ops_have_committed_stencils() {
    let be = Aarch64CnpBackend::new();
    for op in [
        OpCode::AddI32,
        OpCode::SubI32,
        OpCode::MulI32,
        OpCode::CmpLtI32,
        OpCode::CmpEqI32,
        OpCode::CmpNeI32,
    ] {
        assert!(be.supports(op), "{op:?} must have a committed stencil");
    }
}

#[test]
pub(super) fn supports_reports_capabilities_honestly() {
    let be = Aarch64CnpBackend::new();
    assert!(be.supports(OpCode::AddI32Ovf));
    assert!(be.supports(OpCode::SubI32Ovf));
    assert!(be.supports(OpCode::MulI32Ovf));
    assert!(be.supports(OpCode::ConstF64));
    assert!(be.supports(OpCode::AddF64));
    assert!(be.supports(OpCode::DivF64));
    assert!(be.supports(OpCode::I32ToF64));
    assert!(be.supports(OpCode::CmpLtF64));
    // JS `%` (fmod) is now lowered NATIVELY as a reloc-free boajit_rt_fmod
    // runtime call (M1d-4 Phase 2), so it is reported supported even without a
    // committed copy-and-patch stencil.
    assert!(be.supports(OpCode::ModF64));
    // F64ToInt32 (ECMAScript ToInt32, modular f64->i32) is now lowered NATIVELY
    // as a reloc-free boajit_rt_f64_to_int32 call (M1d-4, the `x | 0` idiom
    // producer) => honest true even without a stencil. F64ToI32 (saturating)
    // has NO in-scope JS producer and stays fail-closed (M1a-2 bitwise coerces
    // via the modular F64ToInt32, not this saturating cast) => honest false =>
    // clean deopt.
    assert!(be.supports(OpCode::F64ToInt32));
    assert!(!be.supports(OpCode::F64ToI32));
    // SLICE A unary ops: NegF64 (FNEG), NotBool (EOR #1), and NotF64 (FCMP #0
    // + flag reduce) each have a committed inline emit arm, so they report
    // supported — the lowerer may route `-`/`!` through them natively.
    assert!(be.supports(OpCode::NegF64));
    assert!(be.supports(OpCode::NotBool));
    assert!(be.supports(OpCode::NotF64));
    // CallDirect now has a genuine emit arm (M-CALLS P1 aarch64): a direct
    // call to a statically-known callee body-unit. Reported honestly here.
    assert!(be.supports(OpCode::CallDirect));
    assert!(be.supports(OpCode::AsyncResolve));
}

// --- helpers for e2e execution (run natively under qemu) -----------------
pub(super) fn build_binop(op: OpCode, out: IrType) -> IrFunction {
    let mut f = IrFunction::new();
    let b = f.entry();
    let a0 = f.add_block_param(b, IrType::I32);
    let a1 = f.add_block_param(b, IrType::I32);
    let r = f.push_inst(
        b,
        PushableOp::from_opcode(op).expect("test helper op must be pushable"),
        vec![a0, a1],
        out,
    );
    f.set_terminator(b, Terminator::Return { value: Some(r) });
    f
}

pub(super) fn publish_and_get(
    func: &IrFunction,
) -> (MemfdExecAllocator, CodePointerHandle, Arc<Mutex<CodePointerTable>>) {
    let cpt = Arc::new(Mutex::new(CodePointerTable::new(64)));
    let mut alloc = MemfdExecAllocator::with_cpt(Arc::clone(&cpt));
    let emitted = Aarch64CnpBackend::new().emit(func).expect("emit");
    let compiled = publish(&emitted, &mut alloc).expect("publish");
    (alloc, compiled.handle, cpt)
}

pub(super) fn call_i32_i32(func: &IrFunction, a: i32, b: i32) -> i32 {
    let (_alloc, handle, cpt) = publish_and_get(func);
    let code = cpt.lock().get_code_ptr(handle).expect("resolve handle");
    // SAFETY: `code` is a live RX entry point of a `(i32,i32)->i32` AAPCS64
    // fn; `_alloc` keeps the RX mapping alive for the duration of the call.
    let f: extern "C" fn(i32, i32) -> i32 = unsafe { std::mem::transmute(code) };
    f(a, b)
}

/// Calls a guarded `(i32,i32)->u64` function, returning the raw status word
/// so a test can check for the [`BAIL_SENTINEL`] bit.
pub(super) fn call_i32_i32_raw(func: &IrFunction, a: i32, b: i32) -> u64 {
    let (_alloc, handle, cpt) = publish_and_get(func);
    let code = cpt.lock().get_code_ptr(handle).expect("resolve handle");
    // SAFETY: guarded functions return the status eightbyte in x0.
    let f: extern "C" fn(i32, i32) -> u64 = unsafe { std::mem::transmute(code) };
    f(a, b)
}

#[test]
pub(super) fn e2e_add_sub_mul_execute_correctly() {
    assert_eq!(call_i32_i32(&build_binop(OpCode::AddI32, IrType::I32), 7, 35), 42);
    assert_eq!(call_i32_i32(&build_binop(OpCode::SubI32, IrType::I32), 50, 8), 42);
    assert_eq!(call_i32_i32(&build_binop(OpCode::MulI32, IrType::I32), 6, 7), 42);
    // Wrapping semantics: i32::MAX + 1 == i32::MIN.
    assert_eq!(call_i32_i32(&build_binop(OpCode::AddI32, IrType::I32), i32::MAX, 1), i32::MIN);
}

#[test]
pub(super) fn e2e_comparisons_execute_correctly() {
    assert_eq!(call_i32_i32(&build_binop(OpCode::CmpLtI32, IrType::Bool), 3, 5), 1);
    assert_eq!(call_i32_i32(&build_binop(OpCode::CmpLtI32, IrType::Bool), 5, 3), 0);
    assert_eq!(call_i32_i32(&build_binop(OpCode::CmpEqI32, IrType::Bool), 4, 4), 1);
    assert_eq!(call_i32_i32(&build_binop(OpCode::CmpNeI32, IrType::Bool), 4, 4), 0);
}

#[test]
pub(super) fn e2e_overflow_guard_bails_and_passes() {
    // No overflow: 2 + 3 = 5, status is a plain result (bit 63 clear).
    let add = build_binop(OpCode::AddI32Ovf, IrType::I32);
    assert_eq!(call_i32_i32_raw(&add, 2, 3), 5);
    // Overflow: i32::MAX + 1 sets V => bail sentinel.
    assert_eq!(call_i32_i32_raw(&add, i32::MAX, 1), BAIL_SENTINEL);
    // Multiply overflow bails on NE (the SMULL+CMP path).
    let mul = build_binop(OpCode::MulI32Ovf, IrType::I32);
    assert_eq!(call_i32_i32_raw(&mul, 3, 4), 12);
    assert_eq!(call_i32_i32_raw(&mul, i32::MAX, 2), BAIL_SENTINEL);
}

#[test]
pub(super) fn e2e_const_and_control_flow_loop_sums() {
    // Build: sum i in [0,n): entry(n) -> loop(i=0,s=0); if i<n add else return s.
    let mut f = IrFunction::new();
    let entry = f.entry();
    let n = f.add_block_param(entry, IrType::I32);

    let loop_b = f.add_block();
    let i = f.add_block_param(loop_b, IrType::I32);
    let s = f.add_block_param(loop_b, IrType::I32);

    let body = f.add_block();
    let done = f.add_block();

    // entry: jump loop(0, 0).
    let zero0 = f.push_const_i32(entry, 0);
    let zero1 = f.push_const_i32(entry, 0);
    f.set_terminator(entry, Terminator::Jump { target: loop_b, args: vec![zero0, zero1] });

    // loop: cond = i < n; brif cond body else done.
    let cond = f.push_inst(loop_b, PushableOp::CmpLtI32, vec![i, n], IrType::Bool);
    f.set_terminator(
        loop_b,
        Terminator::Brif {
            cond,
            then_block: body,
            then_args: vec![],
            else_block: done,
            else_args: vec![],
        },
    );

    // body: s' = s + i; i' = i + 1; jump loop(i', s').
    let s2 = f.push_inst(body, PushableOp::AddI32, vec![s, i], IrType::I32);
    let one = f.push_const_i32(body, 1);
    let i2 = f.push_inst(body, PushableOp::AddI32, vec![i, one], IrType::I32);
    f.set_terminator(body, Terminator::Jump { target: loop_b, args: vec![i2, s2] });

    // done: return s.
    f.set_terminator(done, Terminator::Return { value: Some(s) });

    // sum_{i=0}^{4} i = 0+0+1+2+3 = 6 (i runs 0..5, adds i before increment).
    // For n=5: s accumulates 0,0+0,+1,+2,+3,+4 across iterations => 0+1+2+3+4 = 10.
    let (_alloc, handle, cpt) = publish_and_get(&f);
    let code = cpt.lock().get_code_ptr(handle).expect("resolve");
    // SAFETY: RX entry of an `(i32)->i32` AAPCS64 fn kept alive by `_alloc`.
    let g: extern "C" fn(i32) -> i32 = unsafe { std::mem::transmute(code) };
    assert_eq!(g(5), 10);
    assert_eq!(g(0), 0);
    assert_eq!(g(100), 4950);
}

/// Builds `arr = Alloc(count); return arr` and returns the raw `u64` payload
/// (the `ObjHeader*`) the compiled runtime-call code yields in x0.
pub(super) fn call_alloc_payload(count: i32) -> u64 {
    let mut f = IrFunction::new();
    let b = f.entry();
    let n = f.push_const_i32(b, count);
    let arr = f.push_inst(b, PushableOp::Alloc, vec![n], IrType::Val);
    f.set_terminator(b, Terminator::Return { value: Some(arr) });
    let (_alloc, handle, cpt) = publish_and_get(&f);
    let code = cpt.lock().get_code_ptr(handle).expect("resolve handle");
    // SAFETY: live RX entry of a `() -> u64` AAPCS64 fn that returns the boxed
    // reference payload in x0; `_alloc` keeps the RX mapping alive.
    let entry: extern "C" fn() -> u64 = unsafe { std::mem::transmute(code) };
    entry()
}

#[test]
pub(super) fn e2e_alloc_emits_real_runtime_call_returning_a_heap_array() {
    // The runtime-call op is lowered by this backend, so supports() reports it.
    assert!(Aarch64CnpBackend::new().supports(OpCode::Alloc));
    for count in [0_i32, 1, 5, 64] {
        let payload = call_alloc_payload(count);
        assert_ne!(payload, 0, "Alloc({count}) returned a null object pointer");
        // Inspect the freshly allocated array's length, then free it — proving a
        // real, well-formed heap object was produced (not a fabricated value).
        // SAFETY: `payload` is the owning ObjHeader* boajit_rt_alloc just
        // produced; take_alloc_result_len reclaims it exactly once.
        let len = unsafe { crate::value::take_alloc_result_len(payload) };
        assert_eq!(len, count as u32, "Alloc({count}) element count");
    }
}

#[test]
pub(super) fn alloc_autogenerates_one_stackmap_for_its_maygc_safepoint() {
    let mut f = IrFunction::new();
    let b = f.entry();
    let n = f.push_const_i32(b, 3);
    let arr = f.push_inst(b, PushableOp::Alloc, vec![n], IrType::Val);
    f.set_terminator(b, Terminator::Return { value: Some(arr) });
    let emitted = Aarch64CnpBackend::new().emit(&f).expect("emit");
    // Alloc is the sole MayGC op => exactly one stackmap (completeness held).
    assert_eq!(emitted.stackmaps.len(), 1, "one MayGC op => one stackmap");
    let sm = &emitted.stackmaps[0];
    assert!(
        (sm.code_offset as usize) < emitted.code.len(),
        "safepoint offset must be inside the emitted code"
    );
    // Root set = live-IN of the allocation = {n} (the count operand); arr is
    // defined BY the Alloc so it is not itself a root.
    assert_eq!(sm.live_values, vec![n], "root set is the live-in {{count}}");
}

/// Calls a `() -> u64` whole-unit native function through the raw ABI so the
/// bail sentinel (bit 63) is observable alongside the low-32 result.
pub(super) fn call_unit_u64(func: &IrFunction) -> u64 {
    let (_alloc, handle, cpt) = publish_and_get(func);
    let code = cpt.lock().get_code_ptr(handle).expect("resolve handle");
    // SAFETY: live RX entry of a `() -> u64` AAPCS64 fn; `_alloc` keeps RX alive.
    let f: extern "C" fn() -> u64 = unsafe { std::mem::transmute(code) };
    f()
}

#[test]
pub(super) fn e2e_array_store_then_load_returns_the_element_natively() {
    // arr = Alloc(2); arr[1] = 42; return arr[1]. Proves a monomorphic i32
    // element write+read is fully JIT-native (executes without any deopt).
    let mut f = IrFunction::new();
    let b = f.entry();
    let count = f.push_const_i32(b, 2);
    let arr = f.push_inst(b, PushableOp::Alloc, vec![count], IrType::Val);
    let idx = f.push_const_i32(b, 1);
    let val = f.push_const_i32(b, 42);
    let len = f.push_const_i32(b, 2);
    let stok = f.mint_inbounds(arr, idx, len);
    let _ = f.build_store(b, arr, idx, val, stok);
    let elem = f.build_checked_load(b, arr, idx, len, IrType::I32);
    f.set_terminator(b, Terminator::Return { value: Some(elem) });

    assert!(Aarch64CnpBackend::new().supports(OpCode::Load));
    assert!(Aarch64CnpBackend::new().supports(OpCode::Store));
    let raw = call_unit_u64(&f);
    assert_eq!(raw & BAIL_SENTINEL, 0, "in-bounds populated load must not bail");
    assert_eq!(raw as u32 as i32, 42, "the stored element is read back natively");
}

#[test]
pub(super) fn e2e_array_load_bounds_and_tag_guards_route_to_bail() {
    // entry(i: i32 [guarded]) { arr = Alloc(3); arr[0] = 7; return arr[i] }.
    // A RUNTIME index exercises the retained guards:
    //   i =  0 -> 7      (in bounds, matching tag): NATIVE, no bail.
    //   i =  2 -> element is `undefined` (tag mismatch vs i32): tag guard bails.
    //   i =  3 -> out of bounds: bounds guard bails.
    //   i = -1 -> negative (huge as u32): the same unsigned bounds guard bails.
    let mut f = IrFunction::new();
    let b = f.entry();
    let i = f.add_block_param(b, IrType::I32);
    f.add_entry_guard(i, IrType::I32);
    let count = f.push_const_i32(b, 3);
    let arr = f.push_inst(b, PushableOp::Alloc, vec![count], IrType::Val);
    let zero = f.push_const_i32(b, 0);
    let seven = f.push_const_i32(b, 7);
    let len = f.push_const_i32(b, 3);
    let stok = f.mint_inbounds(arr, zero, len);
    let _ = f.build_store(b, arr, zero, seven, stok);
    let elem = f.build_checked_load(b, arr, i, len, IrType::I32);
    f.set_terminator(b, Terminator::Return { value: Some(elem) });

    let hit = call_boxed_1(&f, &JitValue::i32(0));
    assert_eq!(hit & BAIL_SENTINEL, 0, "in-bounds populated element must not bail");
    assert_eq!(hit as u32 as i32, 7, "arr[0] reads back the stored 7");

    let tag_miss = call_boxed_1(&f, &JitValue::i32(2));
    assert_eq!(
        tag_miss & BAIL_SENTINEL,
        BAIL_SENTINEL,
        "an `undefined` element (tag mismatch) must bail"
    );

    let oob = call_boxed_1(&f, &JitValue::i32(3));
    assert_eq!(
        oob & BAIL_SENTINEL,
        BAIL_SENTINEL,
        "an out-of-bounds index must bail (JS OOB is not a trap)"
    );

    let neg = call_boxed_1(&f, &JitValue::i32(-1));
    assert_eq!(
        neg & BAIL_SENTINEL,
        BAIL_SENTINEL,
        "a negative index must bail via the same unsigned bounds check"
    );
}

#[test]
pub(super) fn e2e_array_store_load_f64_roundtrips_natively() {
    // arr = Alloc(1); arr[0] = 3.5; return (arr[0] == 3.5). The f64 element
    // lane (STR/LDR Dt payload + F64 tag) roundtrips natively; the CmpEqF64
    // returns a bool so we avoid the f64 NativeRet ABI in the harness.
    let mut f = IrFunction::new();
    let b = f.entry();
    let count = f.push_const_i32(b, 1);
    let arr = f.push_inst(b, PushableOp::Alloc, vec![count], IrType::Val);
    let idx = f.push_const_i32(b, 0);
    let val = f.push_const_f64(b, 3.5);
    let len = f.push_const_i32(b, 1);
    let stok = f.mint_inbounds(arr, idx, len);
    let _ = f.build_store(b, arr, idx, val, stok);
    let loaded = f.build_checked_load(b, arr, idx, len, IrType::F64);
    let expect = f.push_const_f64(b, 3.5);
    let eq = f.push_inst(b, PushableOp::CmpEqF64, vec![loaded, expect], IrType::Bool);
    f.set_terminator(b, Terminator::Return { value: Some(eq) });

    let raw = call_unit_u64(&f);
    assert_eq!(raw & BAIL_SENTINEL, 0, "f64 store/load must not bail");
    assert_eq!(raw as u32, 1, "the f64 element roundtrips through the backing store");
}

#[test]
pub(super) fn e2e_neg_f64_negates_including_sign_of_zero() {
    // NegF64 (FNEG) negates finite f64s; verified via CmpEqF64 to dodge the
    // f64 NativeRet ABI (the harness returns a Bool in the status eightbyte).
    for (input, expected) in [(2.5_f64, -2.5_f64), (-3.0, 3.0), (7.0, -7.0)] {
        let mut f = IrFunction::new();
        let b = f.entry();
        let x = f.push_const_f64(b, input);
        let neg = f.push_inst(b, PushableOp::NegF64, vec![x], IrType::F64);
        let want = f.push_const_f64(b, expected);
        let eq = f.push_inst(b, PushableOp::CmpEqF64, vec![neg, want], IrType::Bool);
        f.set_terminator(b, Terminator::Return { value: Some(eq) });
        let raw = call_unit_u64(&f);
        assert_eq!(raw & BAIL_SENTINEL, 0, "-({input}) must not bail");
        assert_eq!(raw & 1, 1, "-({input}) must equal {expected}");
    }

    // SIGN-OF-ZERO corner: CmpEqF64 treats -0 == +0, so prove the sign bit via
    // division: 1 / (-0) is -Infinity (< 0), whereas 1 / (+0) is +Infinity.
    // This is the exact JS-observable reason `-x` is FNEG, not `0 - x`.
    let mut f = IrFunction::new();
    let b = f.entry();
    let zero = f.push_const_f64(b, 0.0);
    let neg_zero = f.push_inst(b, PushableOp::NegF64, vec![zero], IrType::F64);
    let one = f.push_const_f64(b, 1.0);
    let quot = f.push_inst(b, PushableOp::DivF64, vec![one, neg_zero], IrType::F64);
    let cmp_zero = f.push_const_f64(b, 0.0);
    let is_neg = f.push_inst(b, PushableOp::CmpLtF64, vec![quot, cmp_zero], IrType::Bool);
    f.set_terminator(b, Terminator::Return { value: Some(is_neg) });
    let raw = call_unit_u64(&f);
    assert_eq!(raw & BAIL_SENTINEL, 0, "1/(-0) must not bail");
    assert_eq!(raw & 1, 1, "1/(-0) must be -Infinity (< 0): NegF64 preserved the sign bit");
}

#[test]
pub(super) fn e2e_not_bool_inverts_the_boolean() {
    // NotBool (`EOR #1`) inverts a Bool that rides the status eightbyte. The
    // Bool input is produced by an f64 comparison (a known-good Bool source).
    for (a, b, want) in [(1.0_f64, 2.0_f64, 0u64), (2.0, 1.0, 1)] {
        let mut f = IrFunction::new();
        let bb = f.entry();
        let x = f.push_const_f64(bb, a);
        let y = f.push_const_f64(bb, b);
        let cmp = f.push_inst(bb, PushableOp::CmpLtF64, vec![x, y], IrType::Bool);
        let r = f.push_inst(bb, PushableOp::NotBool, vec![cmp], IrType::Bool);
        f.set_terminator(bb, Terminator::Return { value: Some(r) });
        let raw = call_unit_u64(&f);
        assert_eq!(raw & BAIL_SENTINEL, 0, "!({a} < {b}) must not bail");
        assert_eq!(raw & 1, want, "!({a} < {b})");
    }
}

#[test]
pub(super) fn e2e_not_f64_is_true_only_for_zero_and_nan() {
    // NotF64 is JS `!x` on an f64: the falsy f64 values are +0, -0, and NaN;
    // every other value is truthy ⇒ `!x` is false. Result rides the status
    // eightbyte (Bool), so read `raw & 1`.
    for (input, want) in
        [(0.0_f64, 1u64), (-0.0, 1), (f64::NAN, 1), (2.5, 0), (-3.0, 0), (f64::INFINITY, 0)]
    {
        let mut f = IrFunction::new();
        let bb = f.entry();
        let x = f.push_const_f64(bb, input);
        let r = f.push_inst(bb, PushableOp::NotF64, vec![x], IrType::Bool);
        f.set_terminator(bb, Terminator::Return { value: Some(r) });
        let raw = call_unit_u64(&f);
        assert_eq!(raw & BAIL_SENTINEL, 0, "!({input}) must not bail");
        assert_eq!(raw & 1, want, "!({input}) falsy-of-f64");
    }
}

// --- M-CALLS P1: CallDirect execution tests (run natively under qemu) -----

/// Calls a one-i32-arg native unit, returning the raw status/result eightbyte
/// (x0) so a caller-side bail (bit 63) or an i32/Bool result can be inspected.
pub(super) fn call_i32_arg_raw(func: &IrFunction, n: i32) -> u64 {
    let (_alloc, handle, cpt) = publish_and_get(func);
    let code = cpt.lock().get_code_ptr(handle).expect("resolve handle");
    // SAFETY: live RX entry of an `(i32) -> u64` AAPCS64 fn; `_alloc` keeps the
    // RX mapping alive for the duration of the call.
    let f: extern "C" fn(i32) -> u64 = unsafe { std::mem::transmute(code) };
    f(n)
}

/// Publishes `func`, returning its live entry address plus the allocator and
/// code-pointer table that MUST be kept alive while a caller that baked the
/// address in is executed.
pub(super) fn publish_callee_addr(
    func: &IrFunction,
) -> (MemfdExecAllocator, u64, Arc<Mutex<CodePointerTable>>) {
    let (alloc, handle, cpt) = publish_and_get(func);
    let addr = cpt.lock().get_code_ptr(handle).expect("resolve callee handle") as u64;
    (alloc, addr, cpt)
}

#[test]
pub(super) fn e2e_call_direct_self_recursion_sums_natively() {
    // f(n) = if n <= 0 { 0 } else { n + f(n - 1) }  ==>  f(n) = n*(n+1)/2.
    // A self-recursive CallDirect exercises the relative-`BL` self-call path,
    // i32 arg marshaling (w0), the i32 NativeRet (x0), and per-frame LR
    // banking across the recursion depth. No guards ⇒ no bail.
    let callee_id = CalleeId(0xF00D_BEEF);
    let mut f = IrFunction::new();
    f.set_self_callee_id(callee_id);
    let entry = f.entry();
    let n = f.add_block_param(entry, IrType::I32);
    let base = f.add_block();
    let rec = f.add_block();
    // entry: cond = (n < 1)  (i.e. n <= 0); brif cond -> base, else -> rec.
    let one_lo = f.push_const_i32(entry, 1);
    let cond = f.push_inst(
        entry,
        PushableOp::from_opcode(OpCode::CmpLtI32).expect("cmplt pushable"),
        vec![n, one_lo],
        IrType::Bool,
    );
    f.set_terminator(
        entry,
        Terminator::Brif {
            cond,
            then_block: base,
            then_args: vec![],
            else_block: rec,
            else_args: vec![],
        },
    );
    // base: return 0.
    let z2 = f.push_const_i32(base, 0);
    f.set_terminator(base, Terminator::Return { value: Some(z2) });
    // rec: t = n - 1; r = f(t); s = n + r; return s.
    let one = f.push_const_i32(rec, 1);
    let t = f.push_inst(
        rec,
        PushableOp::from_opcode(OpCode::SubI32).expect("sub pushable"),
        vec![n, one],
        IrType::I32,
    );
    let sig = CalleeSig { params: Box::new([IrType::I32]), ret: IrType::I32 };
    let r = f
        .build_call_direct(rec, CalleeRef::Direct { callee_id, sig }, &[t])
        .expect("build self-call");
    let s = f.push_inst(
        rec,
        PushableOp::from_opcode(OpCode::AddI32).expect("add pushable"),
        vec![n, r],
        IrType::I32,
    );
    f.set_terminator(rec, Terminator::Return { value: Some(s) });

    for (n_in, want) in [(0i32, 0i32), (1, 1), (5, 15), (10, 55)] {
        let raw = call_i32_arg_raw(&f, n_in);
        assert_eq!(raw & BAIL_SENTINEL, 0, "f({n_in}) must not bail");
        assert_eq!(raw as u32 as i32, want, "f({n_in}) = n*(n+1)/2");
    }
}

#[test]
pub(super) fn e2e_call_direct_cross_unit_i32_returns_callee_result() {
    // callee g(a) = a + a; caller h(x) = g(x). A NON-self CallDirect resolves
    // the callee's published entry address (movabs -> IP0 + BLR), marshals the
    // i32 arg in w0, and reads the i32 NativeRet from x0.
    let mut g = IrFunction::new();
    let gb = g.entry();
    let a = g.add_block_param(gb, IrType::I32);
    let dbl = g.push_inst(
        gb,
        PushableOp::from_opcode(OpCode::AddI32).expect("add pushable"),
        vec![a, a],
        IrType::I32,
    );
    g.set_terminator(gb, Terminator::Return { value: Some(dbl) });
    // Keep the callee RX mapping alive for the duration of the caller's call.
    let (_callee_alloc, callee_addr, _callee_cpt) = publish_callee_addr(&g);
    assert_ne!(callee_addr, 0, "callee must publish a non-null entry");

    let callee_id = CalleeId(0x2222_3333);
    let mut h = IrFunction::new();
    h.set_callee_entry_addr(callee_id, callee_addr);
    let hb = h.entry();
    let x = h.add_block_param(hb, IrType::I32);
    let sig = CalleeSig { params: Box::new([IrType::I32]), ret: IrType::I32 };
    let r = h
        .build_call_direct(hb, CalleeRef::Direct { callee_id, sig }, &[x])
        .expect("build cross-unit call");
    h.set_terminator(hb, Terminator::Return { value: Some(r) });

    let raw = call_i32_arg_raw(&h, 21);
    assert_eq!(raw & BAIL_SENTINEL, 0, "h(21) must not bail");
    assert_eq!(raw as u32 as i32, 42, "h(21) = g(21) = 21 + 21");
}

#[test]
pub(super) fn e2e_call_direct_f64_arg_and_return_are_bit_exact() {
    // callee id(x: f64) = x (returns its arg unchanged). The caller passes a
    // constant f64 through the CallDirect (raw bits in x0) and reads the f64
    // NativeRet from x1, so a correct implementation round-trips the double
    // bit-for-bit. Verified WITHOUT the f64 NativeRet ABI in the harness:
    //  (a) id(3.5) == 3.5  (value round-trips), and
    //  (b) 1.0 / id(-0.0) < 0  (the SIGN bit of -0.0 survives: 1/-0 = -Inf).
    let mut id = IrFunction::new();
    let ib = id.entry();
    let p = id.add_block_param(ib, IrType::F64);
    id.set_terminator(ib, Terminator::Return { value: Some(p) });
    let (_callee_alloc, callee_addr, _callee_cpt) = publish_callee_addr(&id);
    assert_ne!(callee_addr, 0, "f64 callee must publish a non-null entry");
    let callee_id = CalleeId(0x4444_5555);

    // (a) value round-trip: caller() = (id(3.5) == 3.5).
    let mut c1 = IrFunction::new();
    c1.set_callee_entry_addr(callee_id, callee_addr);
    let b1 = c1.entry();
    let arg = c1.push_const_f64(b1, 3.5);
    let sig = CalleeSig { params: Box::new([IrType::F64]), ret: IrType::F64 };
    let ret = c1
        .build_call_direct(b1, CalleeRef::Direct { callee_id, sig: sig.clone() }, &[arg])
        .expect("build f64 call");
    let expect = c1.push_const_f64(b1, 3.5);
    let eq = c1.push_inst(b1, PushableOp::CmpEqF64, vec![ret, expect], IrType::Bool);
    c1.set_terminator(b1, Terminator::Return { value: Some(eq) });
    let raw = call_unit_u64(&c1);
    assert_eq!(raw & BAIL_SENTINEL, 0, "id(3.5) must not bail");
    assert_eq!(raw & 1, 1, "id(3.5) round-trips the f64 value bit-exactly");

    // (b) sign-of-zero: caller() = (1.0 / id(-0.0) < 0.0).
    let mut c2 = IrFunction::new();
    c2.set_callee_entry_addr(callee_id, callee_addr);
    let b2 = c2.entry();
    let neg_zero = c2.push_const_f64(b2, -0.0);
    let ret2 = c2
        .build_call_direct(b2, CalleeRef::Direct { callee_id, sig }, &[neg_zero])
        .expect("build f64 call");
    let one = c2.push_const_f64(b2, 1.0);
    let quot = c2.push_inst(b2, PushableOp::DivF64, vec![one, ret2], IrType::F64);
    let cmp_zero = c2.push_const_f64(b2, 0.0);
    let is_neg = c2.push_inst(b2, PushableOp::CmpLtF64, vec![quot, cmp_zero], IrType::Bool);
    c2.set_terminator(b2, Terminator::Return { value: Some(is_neg) });
    let raw2 = call_unit_u64(&c2);
    assert_eq!(raw2 & BAIL_SENTINEL, 0, "1/id(-0.0) must not bail");
    assert_eq!(raw2 & 1, 1, "1/id(-0.0) is -Infinity (< 0): the -0.0 sign bit survived the call");
}

// --- M2b entry-guard prologue tests --------------------------------------

/// Calls a one-arg guarded function whose single argument is a boxed
/// `*const JitValue`, through the raw `u64` ABI so the bail sentinel (bit 63)
/// is observable alongside the low-32 result.
pub(super) fn call_boxed_1(func: &IrFunction, arg: &JitValue) -> u64 {
    let (_alloc, handle, cpt) = publish_and_get(func);
    let code = cpt.lock().get_code_ptr(handle).expect("resolve handle");
    // SAFETY: live RX entry of a `(*const JitValue) -> u64` AAPCS64 fn; `_alloc`
    // keeps the RX mapping alive for the duration of the call.
    let f: extern "C" fn(*const JitValue) -> u64 = unsafe { std::mem::transmute(code) };
    f(arg as *const JitValue)
}

#[test]
pub(super) fn e2e_entry_guard_i32_passes_result_or_bails_on_type_mismatch() {
    // entry(x: i32 [guarded I32]) -> x. The arg arrives BOXED; the prologue
    // checks its tag (bail on mismatch) and unboxes the payload.
    let mut f = IrFunction::new();
    let b = f.entry();
    let x = f.add_block_param(b, IrType::I32);
    f.add_entry_guard(x, IrType::I32);
    f.set_terminator(b, Terminator::Return { value: Some(x) });

    let raw = call_boxed_1(&f, &JitValue::i32(1234));
    assert_eq!(raw & BAIL_SENTINEL, 0, "matching tag must not bail");
    assert_eq!(raw as u32 as i32, 1234, "unboxed payload returned");

    let raw = call_boxed_1(&f, &JitValue::f64(3.5));
    assert_eq!(raw & BAIL_SENTINEL, BAIL_SENTINEL, "tag mismatch must bail via the sentinel");

    let emitted = Aarch64CnpBackend::new().emit(&f).expect("emit");
    assert_eq!(emitted.entry_guards.guards.len(), 1);
    assert!(
        emitted.entry_guards.bail_trampoline_offset.is_some(),
        "a guarded fn must record its bail trampoline offset"
    );
}

#[test]
pub(super) fn e2e_entry_guard_f64_tag_check_executes_the_unbox_path() {
    // entry(x: f64 [guarded F64]) -> const 99 (i32). The f64 unbox (LDR Dt)
    // runs even though x is unused; a tag mismatch still bails.
    let mut f = IrFunction::new();
    let b = f.entry();
    let x = f.add_block_param(b, IrType::F64);
    f.add_entry_guard(x, IrType::F64);
    let c = f.push_const_i32(b, 99);
    f.set_terminator(b, Terminator::Return { value: Some(c) });

    let raw = call_boxed_1(&f, &JitValue::f64(2.71));
    assert_eq!(raw & BAIL_SENTINEL, 0, "matching f64 tag must not bail");
    assert_eq!(raw as u32 as i32, 99);

    let raw = call_boxed_1(&f, &JitValue::i32(7));
    assert_eq!(raw & BAIL_SENTINEL, BAIL_SENTINEL, "wrong tag must bail");
}

#[test]
pub(super) fn e2e_mixed_guarded_and_raw_params_execute() {
    // entry(a: i32 [guarded], b: i32 [raw]) -> a + b. a arrives boxed in x0,
    // b raw in w1.
    let mut f = IrFunction::new();
    let bb = f.entry();
    let a = f.add_block_param(bb, IrType::I32);
    let b = f.add_block_param(bb, IrType::I32);
    f.add_entry_guard(a, IrType::I32);
    let sum = f.push_inst(bb, PushableOp::AddI32, vec![a, b], IrType::I32);
    f.set_terminator(bb, Terminator::Return { value: Some(sum) });

    let (_alloc, handle, cpt) = publish_and_get(&f);
    let code = cpt.lock().get_code_ptr(handle).expect("resolve handle");
    // SAFETY: live RX entry of a `(*const JitValue, i32) -> u64` AAPCS64 fn.
    let g: extern "C" fn(*const JitValue, i32) -> u64 = unsafe { std::mem::transmute(code) };
    let boxed = JitValue::i32(40);
    let raw = g(&boxed as *const JitValue, 2);
    assert_eq!(raw & BAIL_SENTINEL, 0);
    assert_eq!(raw as u32 as i32, 42);

    let wrong = JitValue::bool(true);
    let raw = g(&wrong as *const JitValue, 2);
    assert_eq!(raw & BAIL_SENTINEL, BAIL_SENTINEL);
}

// --- M2c GC-safepoint stackmap tests -------------------------------------

#[test]
pub(super) fn gc_safepoint_autogenerates_a_stackmap_and_threads_the_value() {
    // entry(a, b) -> { sum = a + b; sp = safepoint(sum); return sp }.
    let mut f = IrFunction::new();
    let bb = f.entry();
    let a = f.add_block_param(bb, IrType::I32);
    let b = f.add_block_param(bb, IrType::I32);
    let sum = f.push_inst(bb, PushableOp::AddI32, vec![a, b], IrType::I32);
    let sp = f.push_inst(bb, PushableOp::GcSafepoint, vec![sum], IrType::I32);
    f.set_terminator(bb, Terminator::Return { value: Some(sp) });

    let emitted = Aarch64CnpBackend::new().emit(&f).expect("emit");
    assert_eq!(emitted.stackmaps.len(), 1, "one safepoint => one stackmap");
    let sm = &emitted.stackmaps[0];
    assert!(
        (sm.code_offset as usize) < emitted.code.len(),
        "safepoint offset must be inside the emitted code"
    );
    assert_eq!(sm.live_values, vec![sum], "root set is the live-in {{sum}}");

    // The identity move preserves the value end-to-end (executed under qemu).
    assert_eq!(call_i32_i32(&f, 19, 23), 42);
}

#[test]
pub(super) fn gc_safepoint_completeness_counts_every_maygc_op() {
    // Two safepoints in a straight line => two stackmaps, in program order.
    let mut f = IrFunction::new();
    let bb = f.entry();
    let a = f.add_block_param(bb, IrType::I32);
    let sp1 = f.push_inst(bb, PushableOp::GcSafepoint, vec![a], IrType::I32);
    let sp2 = f.push_inst(bb, PushableOp::GcSafepoint, vec![sp1], IrType::I32);
    f.set_terminator(bb, Terminator::Return { value: Some(sp2) });

    let emitted = Aarch64CnpBackend::new().emit(&f).expect("emit");
    assert_eq!(emitted.stackmaps.len(), 2, "two safepoints => two stackmaps");
    assert_eq!(emitted.stackmaps[0].live_values, vec![a]);
    assert_eq!(emitted.stackmaps[1].live_values, vec![sp1]);
    assert!(emitted.stackmaps[0].code_offset < emitted.stackmaps[1].code_offset);

    // The single arg arrives raw in w0; identity through both safepoints.
    let (_alloc, handle, cpt) = publish_and_get(&f);
    let code = cpt.lock().get_code_ptr(handle).expect("resolve");
    // SAFETY: RX entry of an `(i32)->i32` AAPCS64 fn kept alive by `_alloc`.
    let g: extern "C" fn(i32) -> i32 = unsafe { std::mem::transmute(code) };
    assert_eq!(g(7), 7);
}

// =====================================================================
// §4 R3 optimization tests: intra-block reg-cache operand forwarding,
// array index-forwarding, and single-use store-elision. No runtime switch
// disables the optimization, so each encoding test compares a forwarding-
// FRIENDLY function against a structurally matched forwarding-HOSTILE
// control (identical op kinds and identical fail-closed guard counts) and
// asserts the friendly one emits strictly fewer DATA loads/stores. A trio
// then asserts the guard-branch count is INVARIANT under forwarding, and an
// execution test proves a -0.0 f64 survives an array store->load bit-exactly.
// =====================================================================

/// Counts 4-byte little-endian instruction words whose bits, after masking,
/// equal the masked needle (matching a fixed Rt/Rn load/store regardless of
/// its scaled 12-bit immediate offset).
pub(super) fn count_words(code: &[u8], needle: u32, mask: u32) -> usize {
    code.as_chunks::<4>()
        .0
        .iter()
        .filter(|w| u32::from_le_bytes(**w) & mask == needle & mask)
        .count()
}

pub(super) fn le_word(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// `LDR/STR (unsigned imm)` with a fixed Rt and Rn but any 12-bit immediate.
pub(super) const LDST_RT_RN_MASK: u32 = 0xFFC0_03FF;
/// Any `B.<cond>` conditional branch: opcode top byte `0x54`. In these
/// single-block test functions (no `Brif`, no entry guards, no `Alloc`
/// NULL-check `CBZ`) every such branch is a bail site == `bail_sites.len()`.
pub(super) const BCOND_MASK: u32 = 0xFF00_0000;
pub(super) const BCOND_OP: u32 = 0x5400_0000;

pub(super) fn count_guard_branches(code: &[u8]) -> usize {
    count_words(code, BCOND_OP, BCOND_MASK)
}

pub(super) fn emit_code(f: &IrFunction) -> Vec<u8> {
    Aarch64CnpBackend::new().emit(f).expect("emit").code
}

/// Both functions compute a two-op i32 overflow-arith chain from three
/// params. In `forward` the second op's FIRST operand is the previous result
/// (resident in `w0`), so the reload is skipped and the single-use
/// intermediate is not spilled. Otherwise the previous result is the SECOND
/// operand of a non-commutative subtraction, defeating both forwarding and
/// elision. Op kinds, param count, and guard count are identical.
pub(super) fn arith_chain(forward: bool) -> IrFunction {
    let mut f = IrFunction::new();
    let b = f.entry();
    let a = f.add_block_param(b, IrType::I32);
    let bb = f.add_block_param(b, IrType::I32);
    let c = f.add_block_param(b, IrType::I32);
    let r0 = f.push_inst(b, PushableOp::AddI32Ovf, vec![a, bb], IrType::I32);
    let operands = if forward { vec![r0, c] } else { vec![c, r0] };
    let r1 = f.push_inst(b, PushableOp::SubI32Ovf, operands, IrType::I32);
    f.set_terminator(b, Terminator::Return { value: Some(r1) });
    f
}
