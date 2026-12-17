use super::tests_numeric_and_cfg::*;
use super::*;

#[test]
fn e2e_publish_leaves_no_live_rwx_mapping() {
    // F14 invariant at the unit level: a real dual-map publish must not create
    // any simultaneously writable+executable mapping.
    let (_alloc, _handle, _cpt) = publish_and_get(&build_binop(OpCode::AddI32, IrType::I32));
    let offending = crate::sandbox::find_rwx_mappings().expect("read maps");
    assert!(offending.is_empty(), "found live RWX mapping(s): {offending:#?}");
}

#[test]
fn emit_const_i32_records_a_zeroed_immediate_hole() {
    // fn() -> i32 { 0x1122_3344 } — one ConstI32, returned.
    let mut f = IrFunction::new();
    let b = f.entry();
    let k = f.push_const_i32(b, 0x1122_3344);
    f.set_terminator(b, Terminator::Return { value: Some(k) });

    const PLAINTEXT: u32 = 0x1122_3344;
    let emitted = X86_64CnpBackend::new().emit(&f).expect("emit const");
    assert_eq!(emitted.holes.len(), 1, "one immediate hole expected");
    let h = emitted.holes[0];
    assert_eq!(h.id, "imm");
    assert_eq!(h.width, 4);
    assert_eq!(h.role, crate::jit::ir::HoleRole::Immediate);
    // With constant blinding active the embedded immediate is `plaintext ^ key`
    // (never the plaintext); with the feature off it is the plaintext itself.
    let expected = match constant_blinding::active_key() {
        Some(k) => u64::from(PLAINTEXT ^ (k as u32)),
        None => u64::from(PLAINTEXT),
    };
    match h.fixup {
        Fixup::X86AbsImm { offset, width, src } => {
            assert_eq!(offset, h.offset);
            assert_eq!(width, 4);
            assert_eq!(src, ImmSource::Const(expected));
            // The emitter leaves the slot ZEROED; the patcher fills it.
            let slot = offset as usize;
            assert_eq!(
                &emitted.code[slot..slot + 4],
                &[0, 0, 0, 0],
                "immediate slot must be zeroed pre-patch"
            );
        }
        other => panic!("expected X86AbsImm, got {other:?}"),
    }
}

/// Load-bearing proof for i32 constant blinding (neuter-flip guard): if the
/// blinding wiring is removed, the embedded immediate collapses to the
/// plaintext and the runtime `xor eax,key` disappears — this test then fails.
#[cfg(feature = "constant-blinding")]
#[test]
fn const_i32_immediate_is_blinded_and_unblinded_at_runtime() {
    const PLAINTEXT: i32 = 0x0BAD_C0DE_u32 as i32;
    let key = constant_blinding::active_key().expect("blinding active by default");
    let key32 = key as u32;
    assert_ne!(key32, 0, "key generation must keep the low 32-bit half non-zero");

    let mut f = IrFunction::new();
    let b = f.entry();
    let k = f.push_const_i32(b, PLAINTEXT);
    f.set_terminator(b, Terminator::Return { value: Some(k) });
    let emitted = X86_64CnpBackend::new().emit(&f).expect("emit");

    // (1) The embedded immediate is the BLINDED value, never the plaintext.
    let blinded = (PLAINTEXT as u32) ^ key32;
    let src = match emitted.holes[0].fixup {
        Fixup::X86AbsImm { src, .. } => src,
        other => panic!("expected X86AbsImm, got {other:?}"),
    };
    assert_eq!(src, ImmSource::Const(u64::from(blinded)));
    assert_ne!(
        src,
        ImmSource::Const(u64::from(PLAINTEXT as u32)),
        "immediate must not be embedded in plaintext"
    );

    // (2) A runtime `xor eax, key32` (opcode 0x35 + key LE) unblinds it.
    let mut needle = vec![0x35_u8];
    needle.extend_from_slice(&key32.to_le_bytes());
    assert!(
        emitted.code.windows(needle.len()).any(|w| w == needle.as_slice()),
        "expected an `xor eax, key` unblinding instruction in the code stream"
    );

    // (3) End to end, the JIT'd function still returns the plaintext.
    assert_eq!(call_unit_i32(&f), PLAINTEXT);
}

/// Load-bearing proof for f64 constant blinding (neuter-flip guard): the
/// blinded path materializes `bits ^ key` in RAX, preloads the key into r11,
/// unblinds with `xor rax,r11`, then `movq`s into XMM0. Removing any step
/// changes the embedded immediate or the emitted sequence and fails this test.
#[cfg(feature = "constant-blinding")]
#[test]
fn const_f64_immediate_is_blinded_and_unblinded_at_runtime() {
    const PLAINTEXT: f64 = 1.5;
    let key = constant_blinding::active_key().expect("blinding active by default");

    let mut f = IrFunction::new();
    let b = f.entry();
    let k = f.push_const_f64(b, PLAINTEXT);
    f.set_terminator(b, Terminator::Return { value: Some(k) });
    let emitted = X86_64CnpBackend::new().emit(&f).expect("emit");

    // (1) The embedded 64-bit immediate is the BLINDED bit pattern.
    let blinded = PLAINTEXT.to_bits() ^ key;
    let src = match emitted.holes[0].fixup {
        Fixup::X86AbsImm { src, .. } => src,
        other => panic!("expected X86AbsImm, got {other:?}"),
    };
    assert_eq!(src, ImmSource::Const(blinded));
    assert_ne!(
        src,
        ImmSource::Const(PLAINTEXT.to_bits()),
        "f64 immediate must not be embedded in plaintext"
    );

    // (2) The unblinding sequence is present: movabs r11,key ; xor rax,r11 ;
    //     movq xmm0,rax.
    let mut movabs_r11 = vec![0x49_u8, 0xBB];
    movabs_r11.extend_from_slice(&key.to_le_bytes());
    assert!(
        emitted.code.windows(movabs_r11.len()).any(|w| w == movabs_r11.as_slice()),
        "expected `movabs r11, key` to preload the unblinding key"
    );
    assert!(
        emitted.code.windows(3).any(|w| w == [0x4C, 0x31, 0xD8]),
        "expected `xor rax, r11` unblinding instruction"
    );
    assert!(
        emitted.code.windows(5).any(|w| w == [0x66, 0x48, 0x0F, 0x6E, 0xC0]),
        "expected `movq xmm0, rax` after unblinding"
    );

    // (3) End to end, the JIT'd function still returns the plaintext double.
    let ret = call_unit_f64(&f);
    assert!(
        (ret.fp - PLAINTEXT).abs() < f64::EPSILON,
        "blinded f64 const must decode to its plaintext value at runtime"
    );
}

pub(super) fn call_unit_i32(func: &IrFunction) -> i32 {
    let (_alloc, handle, cpt) = publish_and_get(func);
    let code = cpt.lock().get_code_ptr(handle).expect("resolve handle");
    // SAFETY: live RX entry of a `() -> i32` SysV fn; `_alloc` keeps RX alive.
    let f: extern "C" fn() -> i32 = unsafe { std::mem::transmute(code) };
    f()
}

#[test]
fn e2e_const_i32_returns_patched_immediate() {
    // Positive, negative, and boundary constants prove the 4-byte immediate is
    // patched into the RX code (not left zeroed) across the full i32 range.
    for v in [0, 1, -1, 1_234_567, i32::MIN, i32::MAX] {
        let mut f = IrFunction::new();
        let b = f.entry();
        let k = f.push_const_i32(b, v);
        f.set_terminator(b, Terminator::Return { value: Some(k) });
        assert_eq!(call_unit_i32(&f), v, "const {v} must round-trip through patch");
    }
}

#[test]
fn e2e_const_i32_composes_with_add() {
    // fn(a) -> i32 { a + 100 } — a constant feeding a patch-free stencil.
    let mut f = IrFunction::new();
    let b = f.entry();
    let a = f.add_block_param(b, IrType::I32);
    let k = f.push_const_i32(b, 100);
    let sum = f.push_inst(b, PushableOp::AddI32, vec![a, k], IrType::I32);
    f.set_terminator(b, Terminator::Return { value: Some(sum) });

    let (_alloc, handle, cpt) = publish_and_get(&f);
    let code = cpt.lock().get_code_ptr(handle).expect("resolve handle");
    // SAFETY: live RX entry of a `(i32) -> i32` SysV fn; `_alloc` keeps RX alive.
    let g: extern "C" fn(i32) -> i32 = unsafe { std::mem::transmute(code) };
    assert_eq!(g(42), 142);
    assert_eq!(g(-100), 0);
}

#[test]
fn publish_with_holes_patches_before_finalize_code_runs_once() {
    // Full publish path for a const-bearing function: `publish` must apply the
    // immediate fixup on the WRITABLE alias and then run the load-bearing
    // `finalize_code` cache-maintenance hook exactly once as it exposes RX.
    // Proves the patch path neither bypasses nor double-invokes finalize_code,
    // and that the patched immediate is live in the executable view.
    let mut f = IrFunction::new();
    let b = f.entry();
    let k = f.push_const_i32(b, 0x0BAD_F00Du32 as i32);
    f.set_terminator(b, Terminator::Return { value: Some(k) });

    let emitted = X86_64CnpBackend::new().emit(&f).expect("emit");
    assert_eq!(emitted.holes.len(), 1, "sanity: function carries a hole");

    let cpt = Arc::new(Mutex::new(CodePointerTable::new(16)));
    let mut alloc = MemfdExecAllocator::with_cpt(Arc::clone(&cpt));
    assert_eq!(alloc.finalize_code_calls(), 0);
    let compiled = publish(&emitted, &mut alloc).expect("publish");
    assert_eq!(
        alloc.finalize_code_calls(),
        1,
        "finalize_code must run exactly once even on the patch path"
    );
    let code = cpt.lock().get_code_ptr(compiled.handle).expect("resolve");
    // SAFETY: live RX entry of a `() -> i32` SysV fn; `alloc` keeps RX alive.
    let g: extern "C" fn() -> i32 = unsafe { std::mem::transmute(code) };
    assert_eq!(g(), 0x0BAD_F00Du32 as i32, "patched immediate must be live in the RX view");
}

/// Mirrors the dual-register `NativeRet` ABI the whole-unit f64 lane returns:
/// SysV classifies `#[repr(C)] struct { u64, f64 }` as two eightbytes
/// (INTEGER, SSE), so the status rides RAX and the f64 result rides XMM0.
#[repr(C)]
pub(super) struct UnitF64Ret {
    pub(super) status: u64,
    pub(super) fp: f64,
}

/// Builds a whole-unit `() -> f64` function computing `ConstF64(a) op ConstF64(b)`.
pub(super) fn build_unit_f64_binop(op: OpCode, a: f64, b: f64) -> IrFunction {
    let mut f = IrFunction::new();
    let bb = f.entry();
    let x = f.push_const_f64(bb, a);
    let y = f.push_const_f64(bb, b);
    let r = f.push_inst(
        bb,
        PushableOp::from_opcode(op).expect("test helper op must be pushable"),
        vec![x, y],
        IrType::F64,
    );
    f.set_terminator(bb, Terminator::Return { value: Some(r) });
    f
}

/// Calls a whole-unit f64 function through the dual-register `NativeRet` ABI,
/// exposing BOTH the status eightbyte (RAX) and the f64 result (XMM0).
pub(super) fn call_unit_f64(func: &IrFunction) -> UnitF64Ret {
    let (_alloc, handle, cpt) = publish_and_get(func);
    let code = cpt.lock().get_code_ptr(handle).expect("resolve handle");
    // SAFETY: live RX entry of a `() -> NativeRet` SysV fn; `_alloc` keeps RX alive.
    let f: extern "C" fn() -> UnitF64Ret = unsafe { std::mem::transmute(code) };
    f()
}

#[test]
fn e2e_f64_const_returns_value_in_xmm0_with_zeroed_status() {
    // A whole-unit f64 completion returns its value in XMM0 and zeroes the
    // status eightbyte (RAX): the OK marker, distinct from the bail sentinel.
    let mut f = IrFunction::new();
    let b = f.entry();
    let k = f.push_const_f64(b, 1.5);
    f.set_terminator(b, Terminator::Return { value: Some(k) });
    let ret = call_unit_f64(&f);
    assert_eq!(ret.status, 0, "f64 return must zero the status eightbyte (OK marker)");
    assert_eq!(
        ret.status & BAIL_SENTINEL,
        0,
        "the OK status must never look like the bail sentinel"
    );
    assert!((ret.fp - 1.5).abs() < f64::EPSILON, "XMM0 must carry the f64 result");
}

#[test]
fn e2e_f64_arithmetic_executes_correctly() {
    for (op, a, b, want) in [
        (OpCode::AddF64, 1.5, 2.25, 3.75),
        (OpCode::SubF64, 5.5, 1.25, 4.25),
        (OpCode::MulF64, 1.5, 3.0, 4.5),
        (OpCode::DivF64, 7.0, 2.0, 3.5),
    ] {
        let ret = call_unit_f64(&build_unit_f64_binop(op, a, b));
        assert_eq!(ret.status, 0, "{op:?} must return the f64 OK marker");
        assert!((ret.fp - want).abs() < f64::EPSILON, "{op:?}({a},{b}) = {}", ret.fp);
    }
}

#[test]
fn e2e_f64_division_yields_ieee_inf_and_nan_without_trapping() {
    // divsd never traps: a zero divisor gives IEEE Inf, and 0/0 gives NaN. The
    // NaN rides XMM0 verbatim (payload preserved), never mistaken for a bail.
    let inf = call_unit_f64(&build_unit_f64_binop(OpCode::DivF64, 5.0, 0.0));
    assert_eq!(inf.status, 0);
    assert!(inf.fp.is_infinite() && inf.fp > 0.0, "5.0/0.0 must be +Infinity");

    let nan = call_unit_f64(&build_unit_f64_binop(OpCode::DivF64, 0.0, 0.0));
    assert_eq!(nan.status & BAIL_SENTINEL, 0, "a NaN result must not look like a bail");
    assert!(nan.fp.is_nan(), "0.0/0.0 must be NaN");
}

#[test]
fn e2e_f64_modulo_calls_fmod_helper_and_matches_ecmascript() {
    // ModF64 lowers to a reloc-free `call rax` into boajit_rt_fmod. Exercise
    // the whole ABI end to end (movabs helper addr onto the RW alias, SysV
    // XMM0/XMM1 args, XMM0 result, RSP realignment) and lock the ECMAScript
    // `%` semantics: truncated remainder with the SIGN OF THE DIVIDEND.
    for (a, b, want) in [
        (7.0_f64, 3.0, 1.0),
        (5.5, 2.0, 1.5),
        (-5.5, 2.0, -1.5), // sign follows the dividend, not the divisor.
        (5.5, -2.0, 1.5),  // divisor sign is irrelevant.
        (5.0, 0.5, 0.0),
    ] {
        let ret = call_unit_f64(&build_unit_f64_binop(OpCode::ModF64, a, b));
        assert_eq!(ret.status & BAIL_SENTINEL, 0, "{a} % {b} must not bail (fmod is pure/NoGC)");
        assert_eq!(ret.status, 0, "{a} % {b} must return the f64 OK marker");
        assert!((ret.fp - want).abs() < f64::EPSILON, "{a} % {b} = {} (want {want})", ret.fp);
    }
}

#[test]
fn e2e_f64_modulo_negative_dividend_yields_bit_exact_negative_zero() {
    // `-6 % 3` is -0.0: the sign of the dividend must survive the round trip
    // through the helper. `==` treats -0.0 == +0.0, so assert the RAW bits.
    let ret = call_unit_f64(&build_unit_f64_binop(OpCode::ModF64, -6.0, 3.0));
    assert_eq!(ret.status, 0, "-6 % 3 must return the f64 OK marker");
    assert_eq!(
        ret.fp.to_bits(),
        (-0.0_f64).to_bits(),
        "-6 % 3 must be bit-exact negative zero (sign of dividend), got {}",
        ret.fp
    );
}

#[test]
fn e2e_f64_modulo_ieee_nan_and_infinity_corner_cases() {
    // fmod is total: a zero divisor and an infinite dividend both yield NaN,
    // while a finite dividend by an infinite divisor returns the dividend
    // unchanged. The NaN rides XMM0 verbatim and is never mistaken for a bail.
    let nan_zero = call_unit_f64(&build_unit_f64_binop(OpCode::ModF64, 5.0, 0.0));
    assert_eq!(nan_zero.status & BAIL_SENTINEL, 0, "5 % 0 NaN must not bail");
    assert!(nan_zero.fp.is_nan(), "5 % 0 must be NaN");

    let nan_inf = call_unit_f64(&build_unit_f64_binop(OpCode::ModF64, f64::INFINITY, 3.0));
    assert!(nan_inf.fp.is_nan(), "Inf % 3 must be NaN");

    let finite = call_unit_f64(&build_unit_f64_binop(OpCode::ModF64, 5.0, f64::INFINITY));
    assert_eq!(finite.status, 0);
    assert!(
        (finite.fp - 5.0).abs() < f64::EPSILON,
        "5 % Inf must be the dividend (5), got {}",
        finite.fp
    );
}

#[test]
fn e2e_negative_double_does_not_alias_the_bail_sentinel() {
    // A negative double has bit 63 set in its RAW bits; the bail sentinel is
    // also bit 63. They CANNOT collide because the value rides XMM0 while the
    // sentinel lives only in the status/RAX eightbyte (this is the whole point
    // of the dual-register split).
    for value in [-2.5_f64, -0.0_f64, f64::MIN, -1.0e300] {
        let mut f = IrFunction::new();
        let b = f.entry();
        let k = f.push_const_f64(b, value);
        f.set_terminator(b, Terminator::Return { value: Some(k) });
        let ret = call_unit_f64(&f);
        assert_eq!(
            ret.status & BAIL_SENTINEL,
            0,
            "negative double {value} must not set the bail sentinel in RAX"
        );
        assert_eq!(ret.fp.to_bits(), value.to_bits(), "XMM0 must carry {value} bit-exact");
    }
}

#[test]
fn e2e_i32_to_f64_widens_exactly() {
    // A whole-unit `I32ToF64(ConstI32(k))` widens exactly and returns in XMM0.
    for k in [0_i32, 7, -13, i32::MAX, i32::MIN] {
        let mut f = IrFunction::new();
        let b = f.entry();
        let ki = f.push_const_i32(b, k);
        let kf = f.push_inst(b, PushableOp::I32ToF64, vec![ki], IrType::F64);
        f.set_terminator(b, Terminator::Return { value: Some(kf) });
        let ret = call_unit_f64(&f);
        assert_eq!(ret.status, 0);
        assert_eq!(ret.fp, f64::from(k), "I32ToF64({k}) must be exact");
    }
}

#[test]
fn e2e_f64_comparisons_return_bool_in_status() {
    // f64 comparisons produce a Bool, which rides the status/RAX eightbyte
    // (0/1) exactly like the i32 comparisons.
    let cases = [
        (OpCode::CmpLtF64, 1.5, 2.5, 1),
        (OpCode::CmpLtF64, 2.5, 1.5, 0),
        (OpCode::CmpLeF64, 2.5, 2.5, 1),
        (OpCode::CmpGtF64, 9.0, 2.0, 1),
        (OpCode::CmpGeF64, 2.0, 9.0, 0),
        (OpCode::CmpEqF64, 4.0, 4.0, 1),
        (OpCode::CmpNeF64, 4.0, 5.0, 1),
        // NaN is unordered: every ordered predicate is false, `!=` is true.
        (OpCode::CmpEqF64, f64::NAN, f64::NAN, 0),
        (OpCode::CmpNeF64, f64::NAN, f64::NAN, 1),
    ];
    for (op, a, b, want) in cases {
        let mut f = IrFunction::new();
        let bb = f.entry();
        let x = f.push_const_f64(bb, a);
        let y = f.push_const_f64(bb, b);
        let r = f.push_inst(
            bb,
            PushableOp::from_opcode(op).expect("test helper op must be pushable"),
            vec![x, y],
            IrType::Bool,
        );
        f.set_terminator(bb, Terminator::Return { value: Some(r) });
        let raw = call_unit_u64(&f);
        assert_eq!(raw & BAIL_SENTINEL, 0, "{op:?}({a},{b}) must not bail");
        assert_eq!(raw & 1, want, "{op:?}({a},{b})");
    }
}

/// Builds a whole-unit `() -> f64` computing `NegF64(ConstF64(a))`.
pub(super) fn build_unit_negf64(a: f64) -> IrFunction {
    let mut f = IrFunction::new();
    let bb = f.entry();
    let x = f.push_const_f64(bb, a);
    let r = f.push_inst(bb, PushableOp::NegF64, vec![x], IrType::F64);
    f.set_terminator(bb, Terminator::Return { value: Some(r) });
    f
}

#[test]
fn e2e_neg_f64_flips_the_sign_bit_bit_exactly() {
    // NegF64 is a pure IEEE sign-bit flip (`xorpd xmm0, [sign mask]`), so it
    // must be bit-exact for finite values AND the ±0 / NaN corners — the whole
    // reason `-x` lowers to NegF64 instead of `0 - x` (which would fold -0→+0).
    for (input, want) in [
        (2.5_f64, -2.5_f64),
        (-3.0, 3.0),
        (0.0, -0.0), // +0 negates to a bit-exact -0.
        (-0.0, 0.0), // and back.
        (f64::INFINITY, f64::NEG_INFINITY),
    ] {
        let ret = call_unit_f64(&build_unit_negf64(input));
        assert_eq!(ret.status & BAIL_SENTINEL, 0, "-({input}) must not bail");
        assert_eq!(ret.status, 0, "-({input}) must return the f64 OK marker");
        assert_eq!(
            ret.fp.to_bits(),
            want.to_bits(),
            "-({input}) must be bit-exact {want}, got {}",
            ret.fp
        );
    }
    // NaN: the sign flip keeps it NaN (payload/sign irrelevant to JS equality).
    let nan = call_unit_f64(&build_unit_negf64(f64::NAN));
    assert_eq!(nan.status & BAIL_SENTINEL, 0, "-(NaN) must not bail");
    assert!(nan.fp.is_nan(), "-(NaN) must still be NaN, got {}", nan.fp);
}

#[test]
fn e2e_not_bool_inverts_the_boolean() {
    // NotBool (`xor 1`) inverts a Bool that rides the status eightbyte. The
    // Bool input is produced by an f64 comparison (a known-good Bool source).
    for (a, b, want) in [(1.0_f64, 2.0_f64, 0u64), (2.0, 1.0, 1)] {
        // `a < b` then `!(a < b)`: true→false (0), false→true (1).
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
fn e2e_not_f64_is_true_only_for_zero_and_nan() {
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

#[test]
fn emit_rejects_unsupported_shapes() {
    // Void return.
    let mut f = IrFunction::new();
    let b = f.entry();
    f.set_terminator(b, Terminator::Return { value: None });
    assert!(matches!(X86_64CnpBackend::new().emit(&f), Err(BackendError::UnsupportedShape(_))));
}

/// Calls a one-arg guarded function whose single incoming argument is a boxed
/// `*const JitValue`, through the raw `u64` ABI so the bail sentinel (bit 63)
/// is observable alongside the low-32 result.
pub(super) fn call_boxed_1(func: &IrFunction, arg: &JitValue) -> u64 {
    let (_alloc, handle, cpt) = publish_and_get(func);
    let code = cpt.lock().get_code_ptr(handle).expect("resolve handle");
    // SAFETY: live RX entry of a `(*const JitValue) -> u64` SysV fn; `_alloc`
    // keeps the RX mapping alive for the duration of the call.
    let f: extern "C" fn(*const JitValue) -> u64 = unsafe { std::mem::transmute(code) };
    f(arg as *const JitValue)
}

#[test]
fn e2e_entry_guard_i32_passes_result_or_bails_on_type_mismatch() {
    // entry(x: i32 [guarded I32]) -> x. The single arg arrives BOXED; the
    // prologue checks its tag, unboxes on match, bails on mismatch.
    let mut f = IrFunction::new();
    let b = f.entry();
    let x = f.add_block_param(b, IrType::I32);
    f.add_entry_guard(x, IrType::I32);
    f.set_terminator(b, Terminator::Return { value: Some(x) });

    // Correct type: guard passes, the unboxed i32 is returned (bit 63 clear).
    let raw = call_boxed_1(&f, &JitValue::i32(1234));
    assert_eq!(raw & BAIL_SENTINEL, 0, "matching tag must not bail");
    assert_eq!(raw as u32 as i32, 1234, "unboxed payload returned");

    // Wrong type (f64 where i32 expected): guard bails via the sentinel.
    let raw = call_boxed_1(&f, &JitValue::f64(3.5));
    assert_eq!(raw & BAIL_SENTINEL, BAIL_SENTINEL, "tag mismatch must bail via the sentinel");

    // The plan mirrors the guard and records a bail trampoline offset.
    let emitted = X86_64CnpBackend::new().emit(&f).expect("emit");
    assert_eq!(emitted.entry_guards.guards.len(), 1);
    assert!(
        emitted.entry_guards.bail_trampoline_offset.is_some(),
        "a guarded fn must record its bail trampoline offset"
    );
}

#[test]
fn e2e_entry_guard_f64_tag_check_executes_the_unbox_path() {
    // entry(x: f64 [guarded F64]) -> const 99 (i32). The f64 unbox (movsd) runs
    // in the prologue even though x is unused; on a tag mismatch we still bail.
    let mut f = IrFunction::new();
    let b = f.entry();
    let x = f.add_block_param(b, IrType::F64);
    f.add_entry_guard(x, IrType::F64);
    let c = f.push_const_i32(b, 99);
    f.set_terminator(b, Terminator::Return { value: Some(c) });

    // Correct type: guard passes, constant returned.
    let raw = call_boxed_1(&f, &JitValue::f64(2.71));
    assert_eq!(raw & BAIL_SENTINEL, 0, "matching f64 tag must not bail");
    assert_eq!(raw as u32 as i32, 99);

    // Wrong type: bail.
    let raw = call_boxed_1(&f, &JitValue::i32(7));
    assert_eq!(raw & BAIL_SENTINEL, BAIL_SENTINEL, "wrong tag must bail");
}

#[test]
fn e2e_mixed_guarded_and_raw_params_execute() {
    // entry(a: i32 [guarded], b: i32 [raw]) -> a + b. a arrives boxed, b raw.
    let mut f = IrFunction::new();
    let bb = f.entry();
    let a = f.add_block_param(bb, IrType::I32);
    let b = f.add_block_param(bb, IrType::I32);
    f.add_entry_guard(a, IrType::I32);
    let sum = f.push_inst(bb, PushableOp::AddI32, vec![a, b], IrType::I32);
    f.set_terminator(bb, Terminator::Return { value: Some(sum) });

    let (_alloc, handle, cpt) = publish_and_get(&f);
    let code = cpt.lock().get_code_ptr(handle).expect("resolve handle");
    // SAFETY: live RX entry of a `(*const JitValue, i32) -> u64` SysV fn.
    let g: extern "C" fn(*const JitValue, i32) -> u64 = unsafe { std::mem::transmute(code) };
    let boxed = JitValue::i32(40);
    let raw = g(&boxed as *const JitValue, 2);
    assert_eq!(raw & BAIL_SENTINEL, 0);
    assert_eq!(raw as u32 as i32, 42);

    // A boxed bool in the guarded slot bails.
    let wrong = JitValue::bool(true);
    let raw = g(&wrong as *const JitValue, 2);
    assert_eq!(raw & BAIL_SENTINEL, BAIL_SENTINEL);
}

#[test]
fn gc_safepoint_autogenerates_a_stackmap_and_threads_the_value() {
    // entry(a, b) -> { sum = a + b; sp = safepoint(sum); return sp }.
    let mut f = IrFunction::new();
    let bb = f.entry();
    let a = f.add_block_param(bb, IrType::I32);
    let b = f.add_block_param(bb, IrType::I32);
    let sum = f.push_inst(bb, PushableOp::AddI32, vec![a, b], IrType::I32);
    let sp = f.push_inst(bb, PushableOp::GcSafepoint, vec![sum], IrType::I32);
    f.set_terminator(bb, Terminator::Return { value: Some(sp) });

    let emitted = X86_64CnpBackend::new().emit(&f).expect("emit");
    // Exactly one MayGC op => exactly one stackmap (completeness held).
    assert_eq!(emitted.stackmaps.len(), 1, "one safepoint => one stackmap");
    let sm = &emitted.stackmaps[0];
    assert!(
        (sm.code_offset as usize) < emitted.code.len(),
        "safepoint offset must be inside the emitted code"
    );
    // Root set = live-IN of the safepoint = {sum} (a,b are dead by then; sp is
    // defined BY the safepoint so it is not a root).
    assert_eq!(sm.live_values, vec![sum], "root set is the live-in {{sum}}");

    // The identity move preserves the value end-to-end.
    assert_eq!(call_i32_i32(&f, 19, 23), 42);
}

#[test]
fn gc_safepoint_completeness_counts_every_maygc_op() {
    // Two safepoints in a straight line => two stackmaps, in program order.
    let mut f = IrFunction::new();
    let bb = f.entry();
    let a = f.add_block_param(bb, IrType::I32);
    let sp1 = f.push_inst(bb, PushableOp::GcSafepoint, vec![a], IrType::I32);
    let sp2 = f.push_inst(bb, PushableOp::GcSafepoint, vec![sp1], IrType::I32);
    f.set_terminator(bb, Terminator::Return { value: Some(sp2) });

    let emitted = X86_64CnpBackend::new().emit(&f).expect("emit");
    assert_eq!(emitted.stackmaps.len(), 2, "two safepoints => two stackmaps");
    // First safepoint's live-in is {a}; second's is {sp1}.
    assert_eq!(emitted.stackmaps[0].live_values, vec![a]);
    assert_eq!(emitted.stackmaps[1].live_values, vec![sp1]);
    // Offsets are strictly increasing (program order).
    assert!(emitted.stackmaps[0].code_offset < emitted.stackmaps[1].code_offset);

    // Identity through both safepoints returns the input unchanged.
    assert_eq!(call_i32_i32(&f, 7, 0), 7);
}

#[test]
fn sib_encoding_tests() {
    let mut c1 = Vec::new();
    emit_load_xmm_sib(&mut c1, XMM0, RCX, RSI, SibScale::X8);
    assert_eq!(c1, vec![0xF2, 0x0F, 0x10, 0x04, 0xF1]);

    let mut c2 = Vec::new();
    emit_store_xmm_sib(&mut c2, XMM0, RCX, RSI, SibScale::X8);
    assert_eq!(c2, vec![0xF2, 0x0F, 0x11, 0x04, 0xF1]);

    let mut c3 = Vec::new();
    emit_load_r32_sib(&mut c3, RAX, RCX, RSI, SibScale::X4);
    assert_eq!(c3, vec![0x8B, 0x04, 0xB1]);

    let mut c4 = Vec::new();
    emit_store_r32_sib(&mut c4, RAX, RCX, RSI, SibScale::X4);
    assert_eq!(c4, vec![0x89, 0x04, 0xB1]);

    let mut c5 = Vec::new();
    emit_load_u8_sib(&mut c5, RAX, RCX, RSI, SibScale::X1);
    assert_eq!(c5, vec![0x0F, 0xB6, 0x04, 0x31]);

    let mut c6 = Vec::new();
    emit_store_u8_sib(&mut c6, RAX, RCX, RSI, SibScale::X1);
    assert_eq!(c6, vec![0x88, 0x04, 0x31]);
}
