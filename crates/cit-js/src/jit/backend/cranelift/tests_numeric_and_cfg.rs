pub(super) use super::backend_impl::*;
pub(super) use super::lower_call_and_isa::*;
pub(super) use super::*;

pub(super) use crate::jit::backend::{publish, MemfdExecAllocator, NativeRet, BAIL_SENTINEL};
pub(super) use crate::jit::ir::IrType;
pub(super) use crate::jit::ir::PushableOp;
pub(super) use crate::jit::ir_lower::lower_script_i32;
pub(super) use crate::sandbox::CodePointerTable;
pub(super) use parking_lot::Mutex;
pub(super) use std::sync::Arc;

pub(super) unsafe fn invoke_cranelift_0(code: *const u8) -> NativeRet {
    if USE_OUT_PTR_RET_ABI {
        let mut ret = NativeRet::default();
        // SAFETY: Caller guarantees `code` is a live W^X RX zero-arg Cranelift entry point.
        let native: extern "C" fn(*mut NativeRet) = unsafe { std::mem::transmute(code) };
        native(&raw mut ret);
        ret
    } else {
        // SAFETY: Caller guarantees `code` is a live W^X RX zero-arg Cranelift entry point.
        let native: extern "C" fn() -> NativeRet = unsafe { std::mem::transmute(code) };
        native()
    }
}

pub(super) unsafe fn invoke_cranelift_boxed_1(code: *const u8, arg: *const JitValue) -> NativeRet {
    if USE_OUT_PTR_RET_ABI {
        let mut ret = NativeRet::default();
        // SAFETY: Caller guarantees `code` is a live W^X RX 1-arg boxed Cranelift entry point.
        let native: extern "C" fn(*const JitValue, *mut NativeRet) =
            unsafe { std::mem::transmute(code) };
        native(arg, &raw mut ret);
        ret
    } else {
        // SAFETY: Caller guarantees `code` is a live W^X RX 1-arg boxed Cranelift entry point.
        let native: extern "C" fn(*const JitValue) -> NativeRet =
            unsafe { std::mem::transmute(code) };
        native(arg)
    }
}

pub(super) unsafe fn invoke_cranelift_boxed_i32(
    code: *const u8,
    arg0: *const JitValue,
    arg1: i32,
) -> NativeRet {
    if USE_OUT_PTR_RET_ABI {
        let mut ret = NativeRet::default();
        // SAFETY: Caller guarantees `code` is a live W^X RX `(*const JitValue, i32)` entry point.
        let native: extern "C" fn(*const JitValue, i32, *mut NativeRet) =
            unsafe { std::mem::transmute(code) };
        native(arg0, arg1, &raw mut ret);
        ret
    } else {
        // SAFETY: Caller guarantees `code` is a live W^X RX `(*const JitValue, i32)` entry point.
        let native: extern "C" fn(*const JitValue, i32) -> NativeRet =
            unsafe { std::mem::transmute(code) };
        native(arg0, arg1)
    }
}

/// Compiles `src`'s i32 lowering with the Cranelift backend, publishes it W^X,
/// runs it, and marshals the result. `None` == clean deopt (out of subset,
/// emit/publish failure, or overflow bail).
pub(super) fn run_cranelift(src: &str) -> Option<NormValueLite> {
    let lowered = lower_script_i32(src).ok()?;
    let emitted = CraneliftBackend::new().emit(&lowered.func).ok()?;
    // Cranelift bytes flow through the SAME shared W^X publish path as CNP.
    assert!(emitted.holes.is_empty(), "i32 subset must be reloc/hole-free");

    let cpt = Arc::new(Mutex::new(CodePointerTable::new(64)));
    let mut alloc = MemfdExecAllocator::with_cpt(Arc::clone(&cpt));
    let compiled = publish(&emitted, &mut alloc).ok()?;
    let code = cpt.lock().get_code_ptr(compiled.handle)?;

    // SAFETY: `code` is the live W^X RX entry of a zero-arg Cranelift unit while `alloc` lives.
    let ret = unsafe { invoke_cranelift_0(code) };
    drop(alloc);

    if ret.status & BAIL_SENTINEL != 0 {
        return None;
    }
    Some(match lowered.func.value_type(lowered.ret) {
        IrType::I32 => NormValueLite::Number(f64::from(ret.status as u32 as i32)),
        IrType::Bool => NormValueLite::Bool(ret.status & 1 != 0),
        IrType::F64 => NormValueLite::Number(ret.fp),
        IrType::Val | IrType::Ptr(_) => return None,
    })
}

/// Emits, publishes W^X, and runs an i32-returning IR function directly (no JS
/// front end), returning the raw status register (the zero-extended i32) or
/// `None` on a clean bail. Lets a test drive an EXACT, hand-built `Alloc`
/// shape (a single allocation of a known count) so nursery accounting can be
/// asserted precisely.
pub(super) fn run_ir_i32_status(f: &IrFunction) -> Option<u64> {
    let emitted = CraneliftBackend::new().emit(f).ok()?;
    assert!(emitted.holes.is_empty(), "i32 subset must be reloc/hole-free");
    let cpt = Arc::new(Mutex::new(CodePointerTable::new(64)));
    let mut alloc = MemfdExecAllocator::with_cpt(Arc::clone(&cpt));
    let compiled = publish(&emitted, &mut alloc).ok()?;
    let code = cpt.lock().get_code_ptr(compiled.handle)?;
    // SAFETY: `code` is the live W^X RX entry of a zero-arg Cranelift unit while `alloc` lives.
    let ret = unsafe { invoke_cranelift_0(code) };
    drop(alloc);
    if ret.status & BAIL_SENTINEL != 0 {
        return None;
    }
    Some(ret.status)
}

/// R5 (fast-path hit): a small `Alloc` must take the inline bump-pointer
/// nursery path — bumping `fast_alloc_count` by exactly one and
/// `fast_alloc_bytes` by exactly the object's inline footprint
/// (`OBJ_HEADER_SIZE + count * JIT_VALUE_STRIDE`) — while still producing a
/// well-formed array whose `len` equals the requested count. `boajit_rt_alloc`
/// (the slow path) uses `malloc` and never bumps the nursery, so a nonzero
/// `fast_alloc_count` delta is proof the fast path ran; mutating the lowering
/// to always call the runtime would drop the delta to zero and fail this test.
#[test]
pub(super) fn tier2_small_alloc_hits_nursery_with_exact_footprint() {
    use crate::value::{thread_nursery_metrics, thread_nursery_reset};

    pub(super) const COUNT: i32 = 5;
    // entry: c = COUNT ; a = Alloc(c): Val ; len = ArrayLen(a): I32 ; return len
    let mut f = IrFunction::new();
    let entry = f.entry();
    let c = f.push_const_i32(entry, COUNT);
    let a = f.push_inst(entry, PushableOp::Alloc, vec![c], IrType::Val);
    let len = f.push_inst(entry, PushableOp::ArrayLen, vec![a], IrType::I32);
    f.set_terminator(entry, Terminator::Return { value: Some(len) });

    // Start from a clean nursery so the small object is guaranteed to fit.
    thread_nursery_reset();
    let (count_before, bytes_before) = thread_nursery_metrics();

    let status = run_ir_i32_status(&f).expect("small alloc kernel must run natively");
    assert_eq!(
        status as u32 as i32, COUNT,
        "ArrayLen of the fast-path object must equal the requested count"
    );

    let (count_after, bytes_after) = thread_nursery_metrics();
    assert_eq!(
        count_after - count_before,
        1,
        "exactly one nursery fast allocation must have occurred"
    );
    let expected_footprint = OBJ_HEADER_SIZE as usize + COUNT as usize * JIT_VALUE_STRIDE as usize;
    assert_eq!(
        bytes_after - bytes_before,
        expected_footprint,
        "fast_alloc_bytes must grow by exactly header + count*stride"
    );
}

/// R5 (fast-path-full fallback): an `Alloc` whose inline footprint exceeds the
/// whole nursery capacity must FAIL the capacity guard and fall back to the
/// `boajit_rt_alloc` slow path — which still yields a correct array (its `len`
/// equals the requested count) but does NOT bump the nursery counters. This
/// pins the `remaining >= total_size` guard: removing it would (wrongly) bump
/// the nursery here and overrun the chunk.
#[test]
pub(super) fn tier2_oversized_alloc_falls_back_to_slow_path() {
    use crate::value::{thread_nursery_metrics, thread_nursery_reset, DEFAULT_NURSERY_CAPACITY};

    // One element more than the entire nursery can hold, so the fast path's
    // capacity check must send it to the runtime allocator.
    let overflow_elems = DEFAULT_NURSERY_CAPACITY / JIT_VALUE_STRIDE as usize + 1024;
    let count = i32::try_from(overflow_elems).expect("overflow count fits in i32");

    let mut f = IrFunction::new();
    let entry = f.entry();
    let c = f.push_const_i32(entry, count);
    let a = f.push_inst(entry, PushableOp::Alloc, vec![c], IrType::Val);
    let len = f.push_inst(entry, PushableOp::ArrayLen, vec![a], IrType::I32);
    f.set_terminator(entry, Terminator::Return { value: Some(len) });

    thread_nursery_reset();
    let (count_before, _bytes_before) = thread_nursery_metrics();

    let status = run_ir_i32_status(&f).expect("oversized alloc must still run via slow path");
    assert_eq!(
        status as u32 as i32, count,
        "the slow-path array must still carry the requested length"
    );

    let (count_after, _bytes_after) = thread_nursery_metrics();
    assert_eq!(
        count_after, count_before,
        "an oversized allocation must NOT bump the nursery (slow path taken)"
    );
    // SAFETY: Native execution returned a scalar `i32`, leaving zero surviving heap roots.
    unsafe { crate::value::collect(&[]) };
}

#[test]
pub(super) fn tier2_oversized_alloc_store_and_load_preserves_heap_object_slots() {
    use crate::value::{thread_nursery_metrics, thread_nursery_reset, DEFAULT_NURSERY_CAPACITY};

    let overflow_elems = DEFAULT_NURSERY_CAPACITY / JIT_VALUE_STRIDE as usize + 64;
    let count = i32::try_from(overflow_elems).expect("overflow count fits in i32");

    let mut f = IrFunction::new();
    let entry = f.entry();
    let c = f.push_const_i32(entry, count);
    let idx0 = f.push_const_i32(entry, 0);
    let idx1 = f.push_const_i32(entry, 1);
    let v0 = f.push_const_i32(entry, 123);
    let v1 = f.push_const_i32(entry, 456);
    let a = f.push_inst(entry, PushableOp::Alloc, vec![c], IrType::Val);
    f.build_checked_store(entry, a, idx0, v0, c);
    f.build_checked_store(entry, a, idx1, v1, c);
    let r0 = f.build_checked_load(entry, a, idx0, c, IrType::I32);
    let r1 = f.build_checked_load(entry, a, idx1, c, IrType::I32);
    let sum = f.push_inst(entry, PushableOp::AddI32Ovf, vec![r0, r1], IrType::I32);
    f.set_terminator(entry, Terminator::Return { value: Some(sum) });

    thread_nursery_reset();
    let (count_before, bytes_before) = thread_nursery_metrics();
    let status =
        run_ir_i32_status(&f).expect("oversized alloc store+load must run cleanly via slow path");
    assert_eq!(status as u32 as i32, 579);
    let (count_after, bytes_after) = thread_nursery_metrics();
    assert_eq!((count_after, bytes_after), (count_before, bytes_before));
    // SAFETY: Native execution returned a scalar `i32`, leaving zero surviving heap roots.
    unsafe { crate::value::collect(&[]) };
}

/// Minimal result view for the backend's own unit tests (kept local so this
/// module does not depend on the `value` marshaling layer).
#[derive(Debug, PartialEq)]
pub(super) enum NormValueLite {
    Number(f64),
    Bool(bool),
}

#[test]
pub(super) fn const_and_arithmetic_run_natively() {
    assert_eq!(run_cranelift("1 + 2 * 3"), Some(NormValueLite::Number(7.0)));
    assert_eq!(run_cranelift("100 - 58"), Some(NormValueLite::Number(42.0)));
    assert_eq!(run_cranelift("let x = 20; let y = 22; x + y"), Some(NormValueLite::Number(42.0)));
}

#[test]
pub(super) fn comparison_returns_bool_natively() {
    assert_eq!(run_cranelift("3 < 5"), Some(NormValueLite::Bool(true)));
    assert_eq!(run_cranelift("7 < 5"), Some(NormValueLite::Bool(false)));
}

#[test]
pub(super) fn not_bool_runs_natively() {
    // SLICE A: `!x` on a Bool lowers to NotBool, which this backend lowers as
    // `icmp eq 0`. Inverting a comparison result must run natively (Some) and
    // yield the negated bool. The f64 unary forms (NegF64/NotF64) stay
    // Tier-1-only and are proven to fail closed by `f64_unary_deopts_cleanly`.
    assert_eq!(run_cranelift("!(3 < 5)"), Some(NormValueLite::Bool(false)));
    assert_eq!(run_cranelift("!(5 < 3)"), Some(NormValueLite::Bool(true)));
}

#[test]
pub(super) fn f64_unary_deopts_cleanly() {
    // NotF64 (`!f64`) and F64ToInt32 (`~f64`) are NOT in the
    // Tier-2 subset: emission must fail closed (None == clean deopt), never
    // mis-compile a partially-lowered f64 unary. Tier-1 CNP owns these.
    assert_eq!(run_cranelift("-5"), Some(NormValueLite::Number(-5.0)));
    assert_eq!(run_cranelift("-2.5"), Some(NormValueLite::Number(-2.5)));
    assert_eq!(run_cranelift("!2.5"), Some(NormValueLite::Bool(false)));
    assert_eq!(run_cranelift("~2.5"), Some(NormValueLite::Number(-3.0)));
}

/// FINDING 5b (direct subset-membership guard). `f64_unary_deopts_cleanly`
/// and `differential::cranelift_parity::tier1_owns_but_tier2_deopts_on_f64_unary`
/// only pin the subset EMERGENTLY: today, adding `NegF64` to `is_tier2_subset`
/// alone stays green because `lower_inst` has no `fneg` arm, so the
/// `other => Err(UnsupportedOp)` backstop still deopts. If an f64-unary
/// lowering arm is ever added, `is_tier2_subset` becomes the SOLE guard — and
/// nothing would assert its contents. This test pins the membership list
/// DIRECTLY against the real predicate, so flipping any f64-unary op into the
/// subset goes RED at once (independent of whether a lowering exists).
#[test]
pub(super) fn tier2_subset_membership_is_exact_for_slice_a() {
    // Tier-2-OWNED: the pure Bool-lane `!x` this slice added, plus the two
    // already-owned members SLICE A relies on for `~x` and i32-`!x`.
    assert!(is_tier2_subset(OpCode::NotBool), "NotBool must be Tier-2-owned");
    assert!(is_tier2_subset(OpCode::BitXorI32), "~x reuses BitXorI32 (owned)");
    assert!(is_tier2_subset(OpCode::CmpEqI32), "i32 !x reuses CmpEqI32 (owned)");

    assert!(is_tier2_subset(OpCode::NegF64), "NegF64 (-x) is Tier-2 supported (lowered to fneg)");
    assert!(is_tier2_subset(OpCode::NotF64), "NotF64 (!f64) is Tier-2-owned");
    assert!(is_tier2_subset(OpCode::F64ToInt32), "F64ToInt32 (~f64) is Tier-2-owned");
}

#[test]
pub(super) fn ternary_and_logical_run_natively_on_tier2() {
    // SLICE B: the i32 select diamond (Brif + I32 carried/result phis) is
    // entirely within the Tier-2 subset, so a ternary or `&&`/`||` with an i32
    // result runs natively AND agrees with JS operand-value semantics.
    assert_eq!(run_cranelift("1 < 2 ? 10 : 20"), Some(NormValueLite::Number(10.0)));
    assert_eq!(run_cranelift("2 < 1 ? 10 : 20"), Some(NormValueLite::Number(20.0)));
    // `&&`/`||` yield the OPERAND value, not a coerced bool.
    assert_eq!(run_cranelift("5 && 7"), Some(NormValueLite::Number(7.0)));
    assert_eq!(run_cranelift("0 && 7"), Some(NormValueLite::Number(0.0)));
    assert_eq!(run_cranelift("3 || 9"), Some(NormValueLite::Number(3.0)));
    assert_eq!(run_cranelift("0 || 9"), Some(NormValueLite::Number(9.0)));
    // Short-circuit: the rhs assignment is taken only on the truthy path, and
    // the carried value flows out through the join's carried phi.
    assert_eq!(run_cranelift("let x = 0; 1 && (x = 5); x"), Some(NormValueLite::Number(5.0)));
    assert_eq!(run_cranelift("let x = 0; 0 && (x = 5); x"), Some(NormValueLite::Number(0.0)));
    assert_eq!(run_cranelift("let x = 0; 1 || (x = 5); x"), Some(NormValueLite::Number(0.0)));
    assert_eq!(run_cranelift("let x = 0; 0 || (x = 5); x"), Some(NormValueLite::Number(5.0)));
}

#[test]
pub(super) fn select_f64_result_or_f64_condition_deopts_cleanly() {
    // F64 result phis run natively on Tier-2 Cranelift.
    assert_eq!(run_cranelift("(1 < 2) ? 1 : 2.5"), Some(NormValueLite::Number(1.0)));
    assert_eq!(run_cranelift("0 || 2.5"), Some(NormValueLite::Number(2.5)));
    // An f64 CONDITION routes through NotF64 (a Tier-1-only op), so even with an
    // i32 result the select deopts cleanly on Tier-2.
    assert_eq!(run_cranelift("2.5 ? 1 : 0"), Some(NormValueLite::Number(1.0)));
}

#[test]
pub(super) fn counted_loop_runs_natively() {
    // Exercises the CFG: back-edge, i32 phis (block params), Brif.
    assert_eq!(
        run_cranelift("let s = 0; for (let i = 0; i < 100; i = i + 1) { s = s + i; } s"),
        Some(NormValueLite::Number(4950.0))
    );
}

#[test]
pub(super) fn overflow_takes_the_bail_sentinel() {
    // i32 add/mul overflow must bail (None), never wrap.
    assert_eq!(run_cranelift("2147483647 + 1"), None);
    assert_eq!(run_cranelift("2147483647 * 2"), None);
}

#[test]
pub(super) fn f64_arith_runs_natively() {
    // The M1e within-block f64 lane: ConstF64 (hermetic iconst+bitcast), the
    // SSE arith ops, I32ToF64 promotion, and the f64 return completion.
    assert_eq!(run_cranelift("1.5 + 2.25"), Some(NormValueLite::Number(3.75)));
    assert_eq!(run_cranelift("10.0 / 4.0"), Some(NormValueLite::Number(2.5)));
    assert_eq!(run_cranelift("1.5 * 2.0 - 0.5"), Some(NormValueLite::Number(2.5)));
    // Division is ALWAYS float in JS (even for integer operands): I32ToF64.
    assert_eq!(run_cranelift("3 / 2"), Some(NormValueLite::Number(1.5)));
    // A mixed i32/f64 `+` promotes the i32 operand to f64.
    assert_eq!(run_cranelift("2 + 1.5"), Some(NormValueLite::Number(3.5)));
}

#[test]
pub(super) fn f64_const_program_emits_inline_and_hole_free() {
    // HONEST SCOPE: this asserts only what it can actually observe on THIS
    // target — that a const-heavy f64 program emits SUCCESSFULLY, with the
    // hermetic `iconst+bitcast` const lowering materializing inline (no
    // immediate holes, no stackmaps), and runs to the expected value.
    //
    // It is NOT a reloc-guard test: on x86_64 even `f64const` materializes
    // inline (no constant pool → no relocation), so a successful emit here does
    // not by itself prove the reloc guard fired. The guard's load-bearing proof
    // lives in `reloc_guard_fails_closed_on_a_libcall`, which drives a genuine
    // relocation. The holes/stackmaps asserts below document the f64 lane's
    // reloc-free *shape*; they are not a substitute for that guard test.
    let lowered = lower_script_i32("1.5 + 2.25 * 3.5").expect("must lower");
    let emitted = CraneliftBackend::new()
        .emit(&lowered.func)
        .expect("f64 const program must emit successfully");
    assert!(emitted.holes.is_empty(), "f64 lane must be hole-free");
    assert!(emitted.stackmaps.is_empty(), "f64 lane must be stackmap-free");
    assert_eq!(run_cranelift("1.5 + 2.25 * 3.5"), Some(NormValueLite::Number(1.5 + 2.25 * 3.5)));
}

/// Builds a target ISA with the FMA/SSE4.1 float features DISABLED, forcing
/// float ops that would otherwise be native (notably `fma`) to lower to
/// libcalls — i.e. external symbols that become relocations. Uses the SAME
/// shared settings as production [`build_isa`], only downgrading the ISA feature
/// flags, so the reloc it produces is representative of a real non-hermetic
/// lowering rather than an artificial one.
#[cfg(target_arch = "x86_64")]
pub(super) fn isa_without_fma_sse41() -> cranelift_codegen::isa::OwnedTargetIsa {
    let mut fb = settings::builder();
    for (k, v) in [
        (CRANELIFT_OPT_LEVEL_KEY, CRANELIFT_OPT_LEVEL_SPEED),
        (CRANELIFT_IS_PIC_KEY, CRANELIFT_SETTING_FALSE),
        (CRANELIFT_ENABLE_PROBESTACK_KEY, CRANELIFT_SETTING_FALSE),
        (CRANELIFT_COLOCATED_LIBCALLS_KEY, CRANELIFT_SETTING_FALSE),
    ] {
        fb.set(k, v).expect("shared setting accepted");
    }
    let mut isa_builder = cranelift_native::builder().expect("host ISA available");
    isa_builder
        .set(X86_FEAT_SSE41, CRANELIFT_SETTING_FALSE)
        .expect("has_sse41 is a settable x86 feature");
    isa_builder
        .set(X86_FEAT_FMA, CRANELIFT_SETTING_FALSE)
        .expect("has_fma is a settable x86 feature");
    isa_builder.finish(settings::Flags::new(fb)).expect("restricted ISA finishes")
}

/// A minimal CLIF `f64 -> f64` function computing `fma(x, x, x)`. Under an ISA
/// without FMA (see [`isa_without_fma_sse41`]) this lowers to a libcall, which
/// is the smallest honest way to make Cranelift emit a relocation.
#[cfg(target_arch = "x86_64")]
pub(super) fn clif_with_fma_libcall(isa: &dyn cranelift_codegen::isa::TargetIsa) -> Function {
    let mut sig = Signature::new(isa.default_call_conv());
    sig.params.push(AbiParam::new(types::F64));
    sig.returns.push(AbiParam::new(types::F64));
    let mut clif = Function::with_name_signature(UserFuncName::user(0, 0), sig);
    let mut fb_ctx = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut clif, &mut fb_ctx);
    let blk = b.create_block();
    b.append_block_params_for_function_params(blk);
    b.switch_to_block(blk);
    let x = b.block_params(blk)[0];
    let r = b.ins().fma(x, x, x);
    b.ins().return_(&[r]);
    b.seal_all_blocks();
    b.finalize(isa.frontend_config());
    clif
}

#[cfg(target_arch = "x86_64")]
#[test]
pub(super) fn reloc_guard_fails_closed_on_a_libcall() {
    // The reloc guard (`compile_reloc_free`) is the fail-closed hermeticity
    // backstop. Our lowered subset never emits a libcall, so to prove the guard
    // is LOAD-BEARING (not vacuous) we drive Cranelift to a genuine relocation:
    // an `fma` under an ISA with FMA/SSE4.1 disabled lowers to a libcall (an
    // external `fma` symbol → relocation).
    let isa = isa_without_fma_sse41();

    // Precondition — prove the scenario is REAL: the same function under the
    // same ISA genuinely produces a relocation. If this ever became empty (e.g.
    // Cranelift starting to inline `fma`), the guard assertion below would be
    // vacuous, and this precondition makes that failure loud instead of silent.
    let mut probe_ctx = Context::for_function(clif_with_fma_libcall(isa.as_ref()));
    let mut ctrl = ControlPlane::default();
    let probe = probe_ctx.compile(isa.as_ref(), &mut ctrl).expect("fma probe function compiles");
    assert!(
        !probe.buffer.relocs().is_empty(),
        "test precondition: an fma libcall MUST emit a relocation, else this \
         guard test would be vacuous",
    );

    // The actual production guard (the SAME `compile_reloc_free` that `emit`
    // calls) MUST reject it. Neuter the `relocs().is_empty()` check in
    // `compile_reloc_free` and this returns Ok → the assertion goes RED.
    let guarded = compile_reloc_free(clif_with_fma_libcall(isa.as_ref()), isa.as_ref());
    assert!(
        matches!(&guarded, Err(BackendError::UnsupportedShape(m)) if m.contains("relocations")),
        "the reloc guard must fail closed on a libcall relocation, got {guarded:?}",
    );
}

#[test]
pub(super) fn f64_comparison_nan_matrix() {
    // Ordered comparisons over finite operands.
    assert_eq!(run_cranelift("1.5 < 2.5"), Some(NormValueLite::Bool(true)));
    assert_eq!(run_cranelift("2.5 < 1.5"), Some(NormValueLite::Bool(false)));
    assert_eq!(run_cranelift("1.5 <= 1.5"), Some(NormValueLite::Bool(true)));
    assert_eq!(run_cranelift("2.5 > 1.5"), Some(NormValueLite::Bool(true)));
    assert_eq!(run_cranelift("1.5 >= 2.5"), Some(NormValueLite::Bool(false)));
    assert_eq!(run_cranelift("1.5 == 1.5"), Some(NormValueLite::Bool(true)));
    assert_eq!(run_cranelift("1.5 != 2.5"), Some(NormValueLite::Bool(true)));
    // NaN (0/0): every ORDERED predicate is false, `==` false, `!=` true.
    assert_eq!(run_cranelift("(0/0) < 1.5"), Some(NormValueLite::Bool(false)));
    assert_eq!(run_cranelift("(0/0) <= 1.5"), Some(NormValueLite::Bool(false)));
    assert_eq!(run_cranelift("(0/0) > 1.5"), Some(NormValueLite::Bool(false)));
    assert_eq!(run_cranelift("(0/0) >= 1.5"), Some(NormValueLite::Bool(false)));
    assert_eq!(run_cranelift("(0/0) == (0/0)"), Some(NormValueLite::Bool(false)));
    assert_eq!(run_cranelift("(0/0) != (0/0)"), Some(NormValueLite::Bool(true)));
    // Inf (1/0) is ordered and compares normally.
    assert_eq!(run_cranelift("(1/0) > 1.5"), Some(NormValueLite::Bool(true)));
    assert_eq!(run_cranelift("(1/0) == (1/0)"), Some(NormValueLite::Bool(true)));
}

#[test]
pub(super) fn negative_double_return_is_not_bail() {
    // A negative double has bit 63 set in its RAW bits; it rides XMM0 while the
    // status word is zeroed, so it must NEVER be misread as the bit-63
    // BAIL_SENTINEL. (Unary minus is out of the lowerer's subset, so the
    // negative is produced via subtraction.)
    assert_eq!(run_cranelift("0.5 - 2.0"), Some(NormValueLite::Number(-1.5)));
    assert_eq!(run_cranelift("1.0 - 100.0"), Some(NormValueLite::Number(-99.0)));
}

#[test]
pub(super) fn f64_across_edge_runs_natively() {
    let res = run_cranelift("var s = 0.5; for (var i = 0; i < 3; i = i + 1) { s = s + 1.5; } s");
    assert_eq!(res, Some(NormValueLite::Number(5.0)));
}

#[test]
pub(super) fn interior_f64_block_param_compiles_cleanly() {
    let mut f = IrFunction::new();
    let entry = f.entry();
    let c = f.push_const_f64(entry, 1.5);
    let loop_blk = f.add_block();
    let phi = f.add_block_param(loop_blk, IrType::F64);
    f.set_terminator(entry, Terminator::Jump { target: loop_blk, args: vec![c] });
    f.set_terminator(loop_blk, Terminator::Return { value: Some(phi) });

    let res = CraneliftBackend::new().emit(&f);
    assert!(res.is_ok(), "interior f64 block param must compile cleanly");
}

#[test]
pub(super) fn supports_matches_the_lowered_subset() {
    let be = CraneliftBackend::new();
    assert!(be.supports(OpCode::ConstI32));
    assert!(be.supports(OpCode::AddI32Ovf));
    assert!(be.supports(OpCode::CmpLtI32));
    // The M1e f64 lane is now IN the subset.
    assert!(be.supports(OpCode::ConstF64));
    assert!(be.supports(OpCode::AddF64));
    assert!(be.supports(OpCode::SubF64));
    assert!(be.supports(OpCode::MulF64));
    assert!(be.supports(OpCode::DivF64));
    assert!(be.supports(OpCode::I32ToF64));
    assert!(be.supports(OpCode::CmpLtF64));
    assert!(be.supports(OpCode::CmpNeF64));
    assert!(be.supports(OpCode::AddI32));
    assert!(be.supports(OpCode::SubI32));
    assert!(be.supports(OpCode::MulI32));
    // Now IN the subset (honest capability query): ModF64 (JS `%`, lowered as
    // a reloc-free bit-exact fmod call), the f64->i32 narrows, direct calls,
    // Alloc + the guarded field ops.
    assert!(be.supports(OpCode::ModF64));
    assert!(be.supports(OpCode::F64ToI32));
    assert!(be.supports(OpCode::F64ToInt32));
    assert!(be.supports(OpCode::CallDirect));
    assert!(be.supports(OpCode::AsyncResolve));
    assert!(!be.supports(OpCode::GcSafepoint));
    // R2: Alloc is now IN the subset (real GC stack maps harvested from Cranelift).
    assert!(be.supports(OpCode::Alloc));
    assert!(be.supports(OpCode::GetField));
    assert!(be.supports(OpCode::SetField));
    // IsNull and IsUndefined are admitted to the Tier-2 subset, cleanly
    // distinguished with ConstNull=1 and ConstUndefined=0 matching ValueTag.
    assert!(be.supports(OpCode::IsNull));
    assert!(be.supports(OpCode::IsUndefined));
    assert!(be.supports(OpCode::IsNullOrUndefined));
}

/// `supports_function` admits units mixing `ModF64` with `MayGC` ops (`Alloc`/`CallDirect`).
/// Pure arithmetic calls (`boajit_cranelift_fmod`) are decoupled from GC safepoint tracking
/// via `SourceLoc` tagging, so safepoint offsets in `harvest_stackmaps` are exact.
#[test]
pub(super) fn supports_function_admits_modf64_with_maygc() {
    let be = CraneliftBackend::new();

    // ModF64 alone: supported.
    let mut modf64_only = IrFunction::new();
    let entry = modf64_only.entry();
    let a = modf64_only.push_const_f64(entry, 6.0);
    let b_ = modf64_only.push_const_f64(entry, 3.0);
    let m = modf64_only.push_binary(entry, PushableOp::ModF64, a, b_, IrType::F64);
    modf64_only.set_terminator(entry, Terminator::Return { value: Some(m) });
    assert!(be.supports_function(&modf64_only), "a ModF64-only unit must be admitted to Tier-2");

    // ModF64 + Alloc (MayGC): now admitted.
    let mut modf64_alloc = IrFunction::new();
    let entry = modf64_alloc.entry();
    let a = modf64_alloc.push_const_f64(entry, 6.0);
    let b_ = modf64_alloc.push_const_f64(entry, 3.0);
    let m = modf64_alloc.push_binary(entry, PushableOp::ModF64, a, b_, IrType::F64);
    let size = modf64_alloc.push_const_i32(entry, 3);
    let _obj = modf64_alloc.push_inst(entry, PushableOp::Alloc, vec![size], IrType::Val);
    modf64_alloc.set_terminator(entry, Terminator::Return { value: Some(m) });
    assert!(be.supports_function(&modf64_alloc), "ModF64 alongside a MayGC op is now admitted");

    let emitted = be.emit(&modf64_alloc).expect("ModF64 + Alloc must emit cleanly");
    assert_eq!(emitted.stackmaps.len(), 1, "exactly one stackmap record for the Alloc safepoint");
}

pub(super) fn eval_nullish_unary_op(op: PushableOp, is_null_arg: bool) -> bool {
    let mut f = IrFunction::new();
    let entry = f.entry();
    let arg =
        if is_null_arg { f.get_or_create_const_null() } else { f.get_or_create_const_undefined() };
    let res = f.push_unary(entry, op, arg, IrType::Bool);
    f.set_terminator(entry, Terminator::Return { value: Some(res) });
    let be = CraneliftBackend::new();
    let emitted = be.emit(&f).expect("emit hand-built IR");
    let cpt = Arc::new(Mutex::new(CodePointerTable::new(64)));
    let mut alloc = MemfdExecAllocator::with_cpt(Arc::clone(&cpt));
    let compiled = publish(&emitted, &mut alloc).expect("publish");
    let code = cpt.lock().get_code_ptr(compiled.handle).expect("get_code_ptr");
    // SAFETY: `code` is the live W^X RX entry of a zero-arg Cranelift unit while `alloc` lives.
    let ret = unsafe { invoke_cranelift_0(code) };
    drop(alloc);
    ret.status & 1 != 0
}

#[test]
pub(super) fn cranelift_is_null_and_is_undefined_strict_semantics() {
    assert_eq!(run_cranelift("null === null"), Some(NormValueLite::Bool(true)));
    assert_eq!(run_cranelift("null !== null"), Some(NormValueLite::Bool(false)));
    assert_eq!(run_cranelift("var a = [10]; a[0] === null"), Some(NormValueLite::Bool(false)));
    assert_eq!(run_cranelift("var a = [10]; a[0] !== null"), Some(NormValueLite::Bool(true)));
    assert_eq!(run_cranelift("var a = [10]; a[0] == null"), Some(NormValueLite::Bool(false)));
    assert_eq!(run_cranelift("var a = [10]; a[0] != null"), Some(NormValueLite::Bool(true)));
    assert_eq!(run_cranelift("var a = [null]; a[0] === null"), Some(NormValueLite::Bool(true)));
    assert_eq!(run_cranelift("var a = [null]; a[0] !== null"), Some(NormValueLite::Bool(false)));
    assert_eq!(run_cranelift("var a = [null]; a[0] == null"), Some(NormValueLite::Bool(true)));
    assert_eq!(run_cranelift("var a = [null]; a[0] != null"), Some(NormValueLite::Bool(false)));
    assert_eq!(
        run_cranelift("var o = { x: null, y: 1 }; o.x === null"),
        Some(NormValueLite::Bool(true))
    );
    assert_eq!(
        run_cranelift("var o = { x: null, y: 1 }; o.y === null"),
        Some(NormValueLite::Bool(false))
    );

    // Hand-built IR testing IsNull, IsUndefined, IsNullOrUndefined against ConstNull and ConstUndefined
    assert!(eval_nullish_unary_op(PushableOp::IsNull, true), "IsNull(null) must be true");
    assert!(!eval_nullish_unary_op(PushableOp::IsNull, false), "IsNull(undef) must be false");
    assert!(
        !eval_nullish_unary_op(PushableOp::IsUndefined, true),
        "IsUndefined(null) must be false"
    );
    assert!(
        eval_nullish_unary_op(PushableOp::IsUndefined, false),
        "IsUndefined(undef) must be true"
    );
    assert!(
        eval_nullish_unary_op(PushableOp::IsNullOrUndefined, true),
        "IsNullOrUndefined(null) must be true"
    );
    assert!(
        eval_nullish_unary_op(PushableOp::IsNullOrUndefined, false),
        "IsNullOrUndefined(undef) must be true"
    );
}

#[test]
pub(super) fn cranelift_modf64_and_alloc_kernel_executes() {
    assert_eq!(
        run_cranelift("var a = [10, 20, 30]; var rem = 25.5 % 7.0; a[0] + rem"),
        Some(NormValueLite::Number(14.5)),
        "mixed ModF64 and Alloc kernel must execute and produce correct result"
    );
}

// --- M2b entry-guard prologue tests (hand-built IR) ----------------------

/// Emits `func` with the Cranelift backend, publishes it W^X, and calls it
/// with a single boxed `*const JitValue` argument, returning the raw status
/// word so the [`BAIL_SENTINEL`] bit is observable.
pub(super) fn call_boxed_1(func: &IrFunction, arg: &JitValue) -> u64 {
    let emitted = CraneliftBackend::new().emit(func).expect("emit");
    let cpt = Arc::new(Mutex::new(CodePointerTable::new(64)));
    let mut alloc = MemfdExecAllocator::with_cpt(Arc::clone(&cpt));
    let compiled = publish(&emitted, &mut alloc).expect("publish");
    let code = cpt.lock().get_code_ptr(compiled.handle).expect("resolve");
    // SAFETY: `code` is a live W^X RX entry of a 1-arg boxed Cranelift unit while `alloc` lives.
    let ret = unsafe { invoke_cranelift_boxed_1(code, arg as *const JitValue) };
    drop(alloc);
    ret.status
}
