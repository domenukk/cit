pub(super) use super::backend_impl::*;
use super::tests_heap_and_slh::*;
pub(super) use super::*;

pub(super) use crate::jit::backend::{publish, MemfdExecAllocator, BAIL_SENTINEL};
pub(super) use crate::jit::ir::PushableOp;
pub(super) use crate::sandbox::{CodePointerHandle, CodePointerTable};
pub(super) use parking_lot::Mutex;
pub(super) use std::sync::Arc;

// --- encoder unit tests --------------------------------------------------
#[test]
pub(super) fn rsp_relative_load_store_encoding_matches_reference_bytes() {
    // mov eax, [rsp+8]  => 8B 44 24 08 (SIB 0x24 for base=rsp, disp8).
    let mut c = Vec::new();
    emit_load_r32(&mut c, RAX, 8);
    assert_eq!(c, [0x8B, 0x44, 0x24, 0x08]);

    // mov [rsp+16], esi => 89 74 24 10 (store, disp8).
    let mut c = Vec::new();
    emit_store_r32(&mut c, RSI, 16);
    assert_eq!(c, [0x89, 0x74, 0x24, 0x10]);

    // mov edi, [rsp+8]  => 8B 7C 24 08.
    let mut c = Vec::new();
    emit_load_r32(&mut c, RDI, 8);
    assert_eq!(c, [0x8B, 0x7C, 0x24, 0x08]);

    // Displacement > 127 promotes to the disp32 form:
    // mov eax, [rsp+200] => 8B 84 24 C8 00 00 00.
    let mut c = Vec::new();
    emit_load_r32(&mut c, RAX, 200);
    assert_eq!(c, [0x8B, 0x84, 0x24, 0xC8, 0x00, 0x00, 0x00]);

    // Extended source register adds REX.R: mov [rsp+8], r8d => 44 89 44 24 08.
    let mut c = Vec::new();
    emit_store_r32(&mut c, R8, 8);
    assert_eq!(c, [0x44, 0x89, 0x44, 0x24, 0x08]);
}

#[test]
pub(super) fn branch_test_and_frame_encoders_match_reference_bytes() {
    // jmp rel32 placeholder: E9 00 00 00 00; site points past the opcode.
    let mut c = Vec::new();
    let site = emit_jmp_placeholder(&mut c);
    assert_eq!(c, [0xE9, 0, 0, 0, 0]);
    assert_eq!(site, 1);

    // jz rel32 placeholder: 0F 84 00 00 00 00; site past the 2-byte opcode.
    let mut c = Vec::new();
    let site = emit_jcc_placeholder(&mut c, 0x84);
    assert_eq!(c, [0x0F, 0x84, 0, 0, 0, 0]);
    assert_eq!(site, 2);

    // test al, al => 84 C0.
    let mut c = Vec::new();
    emit_test_al_al(&mut c);
    assert_eq!(c, [0x84, 0xC0]);

    // sub rsp, 32 => 48 81 EC 20 00 00 00.
    let mut c = Vec::new();
    emit_sub_rsp_imm32(&mut c, 32);
    assert_eq!(c, [0x48, 0x81, 0xEC, 0x20, 0x00, 0x00, 0x00]);

    // add rsp, 32 => 48 81 C4 20 00 00 00.
    let mut c = Vec::new();
    emit_add_rsp_imm32(&mut c, 32);
    assert_eq!(c, [0x48, 0x81, 0xC4, 0x20, 0x00, 0x00, 0x00]);
}

#[test]
pub(super) fn all_patch_free_ops_have_committed_stencils() {
    for op in [
        OpCode::AddI32,
        OpCode::SubI32,
        OpCode::MulI32,
        OpCode::CmpLtI32,
        OpCode::CmpLeI32,
        OpCode::CmpGtI32,
        OpCode::CmpGeI32,
        OpCode::CmpEqI32,
        OpCode::CmpNeI32,
    ] {
        assert!(X86_64CnpBackend::new().supports(op), "{op:?} must have a committed stencil");
    }
    let add = stencil("add_i32").expect("add_i32 stencil");
    assert_eq!(add.bytes, &[0x8D, 0x04, 0x37, 0xC3]);
    assert_eq!(add.ret_off, 3);
    assert_eq!(add.bytes[add.ret_off], 0xC3, "stencil must end in RET");
}

#[test]
pub(super) fn supports_reports_capabilities_honestly() {
    let be = X86_64CnpBackend::new();
    // Overflow-guarded variants ARE lowered by M1d (flag-setting stencil + jo).
    assert!(be.supports(OpCode::AddI32Ovf));
    assert!(be.supports(OpCode::SubI32Ovf));
    assert!(be.supports(OpCode::MulI32Ovf));
    // The f64 numeric lane is fully wired (M1d-4): const, arithmetic, the
    // exact i32->f64 widening, and comparisons all have committed stencils.
    assert!(be.supports(OpCode::ConstF64));
    assert!(be.supports(OpCode::AddF64));
    assert!(be.supports(OpCode::SubF64));
    assert!(be.supports(OpCode::MulF64));
    assert!(be.supports(OpCode::DivF64));
    assert!(be.supports(OpCode::I32ToF64));
    assert!(be.supports(OpCode::CmpLtF64));
    assert!(be.supports(OpCode::CmpEqF64));
    assert!(be.supports(OpCode::CmpNeF64));
    // JS `%` (fmod) is now lowered NATIVELY as a reloc-free boajit_rt_fmod
    // runtime call (M1d-4 Phase 2), so it is reported supported even though it
    // has no committed copy-and-patch stencil.
    assert!(be.supports(OpCode::ModF64));
    // F64ToInt32 (ECMAScript ToInt32, modular f64->i32) is now lowered NATIVELY
    // as a reloc-free boajit_rt_f64_to_int32 runtime call (M1d-4, the `x | 0`
    // idiom producer), so it reports supported despite having no copy-and-patch
    // stencil. F64ToI32 (saturating) has NO in-scope JS producer and stays
    // fail-closed (M1a-2 bitwise coerces via the modular F64ToInt32, not this
    // saturating cast), so it must report false — no over-claiming — and the
    // lowerer deopts it cleanly.
    assert!(be.supports(OpCode::F64ToInt32));
    assert!(!be.supports(OpCode::F64ToI32));
    // SLICE A unary ops: NegF64 (sign-bit flip), NotBool (xor 1), and NotF64
    // (falsy-of-f64) each have a committed inline emit arm, so they report
    // supported — the lowerer may route `-`/`!` through them natively.
    assert!(be.supports(OpCode::NegF64));
    assert!(be.supports(OpCode::NotBool));
    assert!(be.supports(OpCode::NotF64));
    assert!(be.supports(OpCode::AsyncResolve));
}

// --- helpers for e2e execution ------------------------------------------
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
    let emitted = X86_64CnpBackend::new().emit(func).expect("emit");
    let compiled = publish(&emitted, &mut alloc).expect("publish");
    (alloc, compiled.handle, cpt)
}

pub(super) fn call_i32_i32(func: &IrFunction, a: i32, b: i32) -> i32 {
    let (_alloc, handle, cpt) = publish_and_get(func);
    let code = cpt.lock().get_code_ptr(handle).expect("resolve handle");
    // SAFETY: `code` is a live RX entry point of a `(i32,i32)->i32` SysV fn;
    // `_alloc` keeps the RX mapping alive for the duration of the call.
    let f: extern "C" fn(i32, i32) -> i32 = unsafe { std::mem::transmute(code) };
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

/// Calls a `(i32,i32)` guarded function through the raw `u64` ABI so the bail
/// sentinel (bit 63) is observable alongside the low-32 result.
pub(super) fn call_ovf(func: &IrFunction, a: i32, b: i32) -> u64 {
    let (_alloc, handle, cpt) = publish_and_get(func);
    let code = cpt.lock().get_code_ptr(handle).expect("resolve handle");
    // SAFETY: live RX entry of a `(i32,i32) -> u64` SysV fn; `_alloc` keeps the
    // RX mapping alive for the duration of the call.
    let f: extern "C" fn(i32, i32) -> u64 = unsafe { std::mem::transmute(code) };
    f(a, b)
}

#[test]
pub(super) fn e2e_overflow_guarded_ops_return_result_or_bail_sentinel() {
    // No overflow: the wrapping result is returned, bit 63 clear.
    for (op, a, b, want) in [
        (OpCode::AddI32Ovf, 7, 35, 42),
        (OpCode::SubI32Ovf, 50, 8, 42),
        (OpCode::MulI32Ovf, 6, 7, 42),
        (OpCode::AddI32Ovf, -1, 1, 0),
    ] {
        let raw = call_ovf(&build_binop(op, IrType::I32), a, b);
        assert_eq!(raw & BAIL_SENTINEL, 0, "{op:?}({a},{b}) must not bail");
        assert_eq!(raw as u32 as i32, want, "{op:?}({a},{b}) result");
    }

    // Signed overflow: the `jo` takes the bail trampoline (bit-63 sentinel).
    for (op, a, b) in [
        (OpCode::AddI32Ovf, i32::MAX, 1),
        (OpCode::SubI32Ovf, i32::MIN, 1),
        (OpCode::MulI32Ovf, i32::MAX, 2),
    ] {
        let raw = call_ovf(&build_binop(op, IrType::I32), a, b);
        assert_eq!(
            raw & BAIL_SENTINEL,
            BAIL_SENTINEL,
            "{op:?}({a},{b}) must bail via the sentinel"
        );
    }
}

/// Builds `arr = Alloc(count); return arr` (a hand-built native unit — the
/// production lowerer deopts Val returns) and returns the raw `u64` payload
/// (the `ObjHeader*`) the compiled runtime-call code yields in RAX.
pub(super) fn call_alloc_payload(count: i32) -> u64 {
    let mut f = IrFunction::new();
    let b = f.entry();
    let n = f.push_const_i32(b, count);
    let arr = f.push_inst(b, PushableOp::Alloc, vec![n], IrType::Val);
    f.set_terminator(b, Terminator::Return { value: Some(arr) });
    let (_alloc, handle, cpt) = publish_and_get(&f);
    let code = cpt.lock().get_code_ptr(handle).expect("resolve handle");
    // SAFETY: live RX entry of a `() -> u64` SysV fn that returns the boxed
    // reference payload in RAX; `_alloc` keeps the RX mapping alive.
    let entry: extern "C" fn() -> u64 = unsafe { std::mem::transmute(code) };
    entry()
}

#[test]
pub(super) fn e2e_alloc_emits_real_runtime_call_returning_a_heap_array() {
    // The runtime-call op is lowered by this backend, so supports() reports it.
    assert!(X86_64CnpBackend::new().supports(OpCode::Alloc));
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
pub(super) fn e2e_alloc_uses_nursery_fast_path_and_falls_back_on_overflow() {
    crate::value::thread_nursery_reset();
    let (cnt0, _) = crate::value::thread_nursery_metrics();

    // 1. First allocation within 256 KiB capacity should succeed in bump nursery fast path
    let p1 = call_alloc_payload(4);
    assert_ne!(p1, 0);
    let ptr1 = p1 as *const crate::value::ObjHeader;
    assert!(crate::value::is_nursery_ptr(ptr1), "P1 should be allocated from nursery fast-path");
    let (cnt1, _) = crate::value::thread_nursery_metrics();
    assert_eq!(cnt1, cnt0 + 1, "nursery allocation counter should increment");

    // 2. Allocate items that aggregate to exceed nursery capacity to trigger slow-path fallback
    // Each count=4096 item is 24 + 4096*16 = 65,560 bytes.
    let mut hit_slow_path = false;
    let iters = (crate::value::DEFAULT_NURSERY_CAPACITY / 65560) + 2;
    for _ in 0..iters {
        let p_slow = call_alloc_payload(4096);
        assert_ne!(p_slow, 0);
        let ptr_s = p_slow as *const crate::value::ObjHeader;
        if !crate::value::is_nursery_ptr(ptr_s) {
            hit_slow_path = true;
            // SAFETY: `p_slow` is a non-null, non-nursery `ObjHeader` allocated by `boajit_rt_alloc` above.
            let len = unsafe { crate::value::take_alloc_result_len(p_slow) };
            assert_eq!(len, 4096);
        }
    }
    assert!(hit_slow_path, "Overflow should fall back to C-runtime boajit_rt_alloc");
}

#[test]
pub(super) fn alloc_autogenerates_one_stackmap_for_its_maygc_safepoint() {
    let mut f = IrFunction::new();
    let b = f.entry();
    let n = f.push_const_i32(b, 3);
    let arr = f.push_inst(b, PushableOp::Alloc, vec![n], IrType::Val);
    f.set_terminator(b, Terminator::Return { value: Some(arr) });
    let emitted = X86_64CnpBackend::new().emit(&f).expect("emit");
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

    assert!(X86_64CnpBackend::new().supports(OpCode::Load));
    assert!(X86_64CnpBackend::new().supports(OpCode::Store));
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
    // arr = Alloc(1); arr[0] = 3.5; return arr[0] (f64). Proves the f64 element
    // lane (movsd payload + F64 tag) roundtrips natively with no deopt.
    let mut f = IrFunction::new();
    let b = f.entry();
    let count = f.push_const_i32(b, 1);
    let arr = f.push_inst(b, PushableOp::Alloc, vec![count], IrType::Val);
    let idx = f.push_const_i32(b, 0);
    let val = f.push_const_f64(b, 3.5);
    let len = f.push_const_i32(b, 1);
    let stok = f.mint_inbounds(arr, idx, len);
    let _ = f.build_store(b, arr, idx, val, stok);
    let elem = f.build_checked_load(b, arr, idx, len, IrType::F64);
    f.set_terminator(b, Terminator::Return { value: Some(elem) });

    let ret = call_unit_f64(&f);
    assert_eq!(ret.status & BAIL_SENTINEL, 0, "f64 store/load must not bail");
    assert!(
        (ret.fp - 3.5).abs() < f64::EPSILON,
        "the f64 element roundtrips through the backing store"
    );
}

/// DISASM EVIDENCE (S3b/S3c): the native code emitted for the JS program
/// `[10, 20, 30][1]` — lowered from the AST, not hand-built IR — retains BOTH
/// runtime guards on the element read, each routing to the shared bail
/// trampoline (JS OOB / type mismatch is `undefined`, never a trap —
/// EMPHASIS #2). Scanning for the OPCODES (not fixed byte offsets) keeps this
/// robust to unrelated codegen churn, and the printed hex dump lets a
/// challenger disassemble the exact bytes. The three element stores are
/// likewise bounds-checked, so several `0F 83` sites exist. The two read
/// guards are:
///
/// * the UNSIGNED bounds check `cmp esi,eax; jae rel32` (opcode `0F 83`),
///   which catches OOB and negative indices in one branch, and
/// * the element-TAG speculation guard `cmp eax,imm32; jne rel32`
///   (opcode `0F 85`).
#[test]
pub(super) fn emitted_js_array_read_retains_bounds_and_tag_guards() {
    use crate::jit::ir_lower::lower_script_i32;
    let lowered = lower_script_i32("[10, 20, 30][1]").expect("array read lowers from source");
    let emitted =
        X86_64CnpBackend::new().emit(&lowered.func).expect("array read emits native code");
    let code = &emitted.code;
    assert!(
        code.windows(2).any(|w| w == [0x0F, 0x83]),
        "array read must retain the `jae` unsigned bounds-check guard"
    );
    assert!(
        code.windows(2).any(|w| w == [0x0F, 0x85]),
        "array read must retain the `jne` element-tag speculation guard"
    );
    let hex: String = code.iter().map(|b| format!("{b:02x} ")).collect();
    println!(
        "DISASM EVIDENCE — native bytes for JS `[10, 20, 30][1]` ({} bytes):\n{hex}",
        code.len()
    );
}

/// The exact runtime index-mask SLH emits after the unsigned bounds check:
/// `sbb eax,eax` (`19 C0`) then `and esi,eax` (`21 C6`). See
/// [`emit_slh_index_mask`]. Referenced by the on/off neuter-flip tests below.
pub(super) const SLH_INDEX_MASK: [u8; 4] = [0x19, 0xC0, 0x21, 0xC6];

/// NEUTER-FLIP (feature ON): with `slh` compiled in, an array read must emit
/// the runtime index mask, and it must FOLLOW an unsigned bounds `jae`
/// (`0F 83`) — the mask rides the borrow flag that branch's `cmp` left. If the
/// wiring is stripped, `position` returns `None` and this fails.
#[cfg(feature = "slh")]
#[test]
pub(super) fn slh_emits_runtime_index_mask_after_bounds_check() {
    use crate::jit::ir_lower::lower_script_i32;
    let lowered = lower_script_i32("[10, 20, 30][1]").expect("array read lowers from source");
    let emitted =
        X86_64CnpBackend::new().emit(&lowered.func).expect("array read emits native code");
    let code = &emitted.code;
    let mask_at = code
        .windows(SLH_INDEX_MASK.len())
        .position(|w| w == SLH_INDEX_MASK)
        .expect("slh must emit the `sbb eax,eax; and esi,eax` runtime index mask");
    assert!(
        code[..mask_at].windows(2).any(|w| w == [0x0F, 0x83]),
        "the slh index mask must come after the `jae` unsigned bounds check"
    );
}

/// NEUTER-FLIP (feature ON): the mask is all-ones on the architectural path, so
/// an in-bounds read must still return the stored value unchanged. Proves the
/// hardening is correct, not just present. `arr=[_;1]; arr[0]=7; return arr[0]`.
#[cfg(feature = "slh")]
#[test]
pub(super) fn slh_in_bounds_read_still_returns_value() {
    let mut f = IrFunction::new();
    let b = f.entry();
    let count = f.push_const_i32(b, 1);
    let arr = f.push_inst(b, PushableOp::Alloc, vec![count], IrType::Val);
    let idx = f.push_const_i32(b, 0);
    let val = f.push_const_i32(b, 7);
    let len = f.push_const_i32(b, 1);
    let stok = f.mint_inbounds(arr, idx, len);
    let _ = f.build_store(b, arr, idx, val, stok);
    let elem = f.build_checked_load(b, arr, idx, len, IrType::I32);
    f.set_terminator(b, Terminator::Return { value: Some(elem) });
    assert_eq!(call_unit_i32(&f), 7, "the slh mask must not corrupt an in-bounds read");
}

/// NEUTER-FLIP (feature OFF): without `slh`, the runtime index mask must be
/// ABSENT — proving ON != OFF in the emitted bytes (this is not decorative).
#[cfg(not(feature = "slh"))]
#[test]
pub(super) fn without_slh_no_runtime_index_mask() {
    use crate::jit::ir_lower::lower_script_i32;
    let lowered = lower_script_i32("[10, 20, 30][1]").expect("array read lowers from source");
    let emitted =
        X86_64CnpBackend::new().emit(&lowered.func).expect("array read emits native code");
    let code = &emitted.code;
    assert!(
        !code.windows(SLH_INDEX_MASK.len()).any(|w| w == SLH_INDEX_MASK),
        "without the `slh` feature the runtime index mask must not be emitted"
    );
}

/// Scans emitted bytes for a `jo rel32` opcode (`0F 80`), the overflow guard.
pub(super) fn contains_jo(code: &[u8]) -> bool {
    code.windows(2).any(|w| w == [0x0F, 0x80])
}

#[test]
pub(super) fn proven_no_overflow_elides_jo_guard_default_retains_it() {
    // (a0, a1) -> AddI32Ovf -> return
    let mut f = IrFunction::new();
    let b = f.entry();
    let a0 = f.add_block_param(b, IrType::I32);
    let a1 = f.add_block_param(b, IrType::I32);
    let r = f.push_inst(b, PushableOp::AddI32Ovf, vec![a0, a1], IrType::I32);
    f.set_terminator(b, Terminator::Return { value: Some(r) });

    // Default (no proof): the `jo` overflow guard is emitted (fail-closed).
    let guarded = X86_64CnpBackend::new().emit(&f).expect("emit guarded");
    assert!(contains_jo(&guarded.code), "an unproven overflow op MUST retain its `jo` guard");

    // Record a discharged proof; the guard (and its now-unused trampoline)
    // must be elided, shrinking the emitted code.
    let tok = f.mint_no_overflow(r);
    f.mark_overflow_proven(r, tok);
    let proven = X86_64CnpBackend::new().emit(&f).expect("emit proven");
    assert!(!contains_jo(&proven.code), "a proven overflow op MUST have its `jo` guard elided");
    assert!(
        proven.code.len() < guarded.code.len(),
        "eliding the guard + trampoline must shrink the code ({} !< {})",
        proven.code.len(),
        guarded.code.len()
    );

    // The proven code still computes the correct sum with no bail.
    assert_eq!(call_i32_i32(&f, 7, 35), 42);
}

#[test]
pub(super) fn e2e_comparisons_execute_correctly() {
    let cases = [
        (OpCode::CmpLtI32, 3, 5, 1),
        (OpCode::CmpLtI32, 5, 3, 0),
        (OpCode::CmpLeI32, 5, 5, 1),
        (OpCode::CmpGtI32, 9, 2, 1),
        (OpCode::CmpGeI32, 2, 9, 0),
        (OpCode::CmpEqI32, 4, 4, 1),
        (OpCode::CmpNeI32, 4, 5, 1),
    ];
    for (op, a, b, want) in cases {
        let got = call_i32_i32(&build_binop(op, IrType::Bool), a, b);
        assert_eq!(got, want, "{op:?}({a},{b})");
    }
}

#[test]
pub(super) fn e2e_composed_expression_executes_correctly() {
    // (a + b) * c over three register args — proves stencil composition.
    let mut f = IrFunction::new();
    let bb = f.entry();
    let a = f.add_block_param(bb, IrType::I32);
    let b = f.add_block_param(bb, IrType::I32);
    let c = f.add_block_param(bb, IrType::I32);
    let sum = f.push_inst(bb, PushableOp::AddI32, vec![a, b], IrType::I32);
    let prod = f.push_inst(bb, PushableOp::MulI32, vec![sum, c], IrType::I32);
    f.set_terminator(bb, Terminator::Return { value: Some(prod) });

    let (_alloc, handle, cpt) = publish_and_get(&f);
    let code = cpt.lock().get_code_ptr(handle).expect("resolve handle");
    // SAFETY: live RX entry of a `(i32,i32,i32)->i32` SysV fn; `_alloc` alive.
    let g: extern "C" fn(i32, i32, i32) -> i32 = unsafe { std::mem::transmute(code) };
    assert_eq!(g(2, 5, 6), 42); // (2+5)*6
    assert_eq!(g(10, 10, 3), 60);
}

/// Calls a `() -> u64` whole-unit native function through the raw ABI so the
/// bail sentinel (bit 63) is observable alongside the low-32 result.
pub(super) fn call_unit_u64(func: &IrFunction) -> u64 {
    let (_alloc, handle, cpt) = publish_and_get(func);
    let code = cpt.lock().get_code_ptr(handle).expect("resolve handle");
    // SAFETY: live RX entry of a `() -> u64` SysV fn; `_alloc` keeps RX alive.
    let f: extern "C" fn() -> u64 = unsafe { std::mem::transmute(code) };
    f()
}

#[test]
pub(super) fn emit_multi_block_loop_with_parallel_move_swap_executes_correctly() {
    // A hand-built loop CFG that stresses EVERY M1d-3 backend path: multiple
    // blocks, a Brif on a comparison, a Jump back-edge (negative rel32), phis
    // on edges, and — critically — a parallel move with a TRUE 2-cycle.
    //
    // It runs 10 iterations of a Fibonacci step `(a,b) <- (b, a+b)` while ALSO
    // swapping a second pair `(x,y) <- (y,x)` on the back-edge. The swap is a
    // cyclic phi: a naive per-pair `mov` would collapse x and y to the same
    // value; only the read-all-then-write-all parallel move keeps them apart.
    // After 10 (even) swaps x is restored to 100, so `a + x == 55 + 100 == 155`
    // is the correct result iff the parallel move is right.
    let mut f = IrFunction::new();
    let entry = f.entry();
    let a0 = f.push_const_i32(entry, 0);
    let b0 = f.push_const_i32(entry, 1);
    let i0 = f.push_const_i32(entry, 0);
    let n0 = f.push_const_i32(entry, 10);
    let x0 = f.push_const_i32(entry, 100);
    let y0 = f.push_const_i32(entry, 200);

    let header = f.add_block();
    let ha = f.add_block_param(header, IrType::I32);
    let hb = f.add_block_param(header, IrType::I32);
    let hi = f.add_block_param(header, IrType::I32);
    let hn = f.add_block_param(header, IrType::I32);
    let hx = f.add_block_param(header, IrType::I32);
    let hy = f.add_block_param(header, IrType::I32);
    f.set_terminator(
        entry,
        Terminator::Jump { target: header, args: vec![a0, b0, i0, n0, x0, y0] },
    );

    // header: cond = i < n
    let cond = f.push_inst(header, PushableOp::CmpLtI32, vec![hi, hn], IrType::Bool);
    let body = f.add_block();
    let exit = f.add_block();
    let ba = f.add_block_param(body, IrType::I32);
    let bb = f.add_block_param(body, IrType::I32);
    let bi = f.add_block_param(body, IrType::I32);
    let bn = f.add_block_param(body, IrType::I32);
    let bx = f.add_block_param(body, IrType::I32);
    let by = f.add_block_param(body, IrType::I32);
    let ea = f.add_block_param(exit, IrType::I32);
    let _eb = f.add_block_param(exit, IrType::I32);
    let _ei = f.add_block_param(exit, IrType::I32);
    let _en = f.add_block_param(exit, IrType::I32);
    let ex = f.add_block_param(exit, IrType::I32);
    let _ey = f.add_block_param(exit, IrType::I32);
    f.set_terminator(
        header,
        Terminator::Brif {
            cond,
            then_block: body,
            then_args: vec![ha, hb, hi, hn, hx, hy],
            else_block: exit,
            else_args: vec![ha, hb, hi, hn, hx, hy],
        },
    );

    // body: next = a + b; i2 = i + 1; back-edge swaps (a,b)->(b,next) and (x,y)->(y,x).
    let next = f.push_inst(body, PushableOp::AddI32Ovf, vec![ba, bb], IrType::I32);
    let one = f.push_const_i32(body, 1);
    let i2 = f.push_inst(body, PushableOp::AddI32Ovf, vec![bi, one], IrType::I32);
    f.set_terminator(
        body,
        Terminator::Jump { target: header, args: vec![bb, next, i2, bn, by, bx] },
    );

    // exit: return a + x (== 55 + 100 == 155 iff the parallel move is correct).
    let r = f.push_inst(exit, PushableOp::AddI32Ovf, vec![ea, ex], IrType::I32);
    f.set_terminator(exit, Terminator::Return { value: Some(r) });

    let raw = call_unit_u64(&f);
    assert_eq!(raw & BAIL_SENTINEL, 0, "loop must not overflow-bail");
    assert_eq!(raw as u32 as i32, 155, "fib(10)=55 plus restored x=100");
}
