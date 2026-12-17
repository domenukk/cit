//! Tier-2 Cranelift optimizing backend (M1c) — x86-64 and aarch64.
//!
//! Lowers the same backend-neutral i32 [`IrFunction`] SSA subset as the Tier-1
//! copy-and-patch (CNP) backend, but through Cranelift's optimizing code
//! generator instead of committed stencils. It is a drop-in [`CodegenBackend`]:
//! IR in, position-independent machine-code **bytes** out — nothing more.
//!
//! # W^X discipline (why this is codegen-only)
//!
//! This backend uses **only** `cranelift_codegen::Context` to translate CLIF to
//! finalized machine code and then *copies the bytes out* of the compiler's
//! internal buffer. It deliberately does **not** use `cranelift-jit`/`JITModule`
//! (which would `mmap` its own RWX/RX pages and hand back raw function pointers):
//! that would bypass boajit's single W^X authority. Instead the emitted bytes are
//! published through the shared [`publish`](super::publish) path exactly like the
//! CNP backend, so all page-permission authority stays in the allocator and no
//! page is ever simultaneously writable and executable.
//!
//! # Reloc-free contract (fail-closed)
//!
//! The i32 subset is self-contained: no calls, no external data, no PIC. The
//! backend therefore asserts Cranelift produced **zero relocations**; any
//! relocation means the emitted bytes are not position-independent as published,
//! so emission fails closed with [`BackendError`] and the caller cleanly deopts.
//!
//! # ABI parity with CNP
//!
//! To be provably interchangeable with the Tier-1 lane, the emitted unit
//! reproduces the CNP whole-script return ABI: a SysV `#[repr(C)] struct { u64,
//! f64 }` returned in `{RAX, XMM0}`. Cranelift models this as a two-result
//! signature `(i64, f64)` under the host's default (SysV) call conv, so the i32/
//! bool status rides RAX and the (unused-here) f64 rides XMM0. Overflow of a
//! guarded `+ - *` branches to a shared bail block that returns
//! [`BAIL_SENTINEL`] (bit 63 of the status), giving the same out-of-band clean
//! whole-unit deopt signal the CNP overflow trampoline uses.
//!
//! # Scope (fail-closed on everything else)
//!
//! i32 register parameters plus a full multi-block CFG (`Jump`/`Brif`/`Return`,
//! loops via back-edges, i32 phis as typed block params) over `ConstI32`, the
//! overflow-guarded `add/sub/mul_i32_ovf`, and the `cmp_*_i32` comparisons.
//!
//! M1e adds the within-block f64 lane: hermetic `ConstF64` (materialized as
//! `iconst.i64` + `bitcast.f64`, never a constant-pool `f64const`),
//! `fadd/fsub/fmul/fdiv`, `I32ToF64` widening, the `cmp_*_f64` comparisons, an
//! f64 `Return` completion, and f64 entry-guard unboxing — all pure SSE/NEON and
//! reloc-free. fmod (`ModF64`), f64->i32 narrowing, native f64 phis (an f64
//! carried across a CFG edge), and `CallDirect` remain intentionally deferred
//! and fail closed here, so those programs deopt (or run on Tier-1).
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::HashMap;

use cranelift_codegen::control::ControlPlane;
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{
    types, AbiParam, AliasRegionData, Block as ClifBlock, BlockArg, Function, InstBuilder,
    MemFlagsData, Signature, UserFuncName, Value,
};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_codegen::Context;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};

use super::{
    BackendError, BackendId, CodegenBackend, EmittedCode, EntryGuardPlan, NativeRet, TargetArch,
    BAIL_SENTINEL,
};
use crate::jit::ir::{
    effect_of, ConstValue, Effect, IrFunction, IrType, OpCode, Terminator, ValueId,
};
use crate::value::JitValue;

/// Whether Tier-2 Cranelift functions return [`NativeRet`] via an extra trailing
/// `out_ret: *mut NativeRet` pointer parameter (`true` on Windows `x86_64`/`aarch64` and
/// non-`x86_64`/`aarch64` 64-bit CPUs such as `riscv64` and `s390x`) rather than the Unix
/// SysV/AAPCS64 dual-register struct return convention.
pub(crate) const USE_OUT_PTR_RET_ABI: bool =
    cfg!(target_os = "windows") || !cfg!(any(target_arch = "x86_64", target_arch = "aarch64"));

/// Byte size of the [`crate::value::ObjHeader`] the fast path lays down before the
/// inline `JitValue` backing store (`slots` is placed at `obj + OBJ_HEADER_SIZE`).
const OBJ_HEADER_SIZE: i64 = core::mem::size_of::<crate::value::ObjHeader>() as i64;
/// Byte stride between consecutive `JitValue` slots (== `size_of::<JitValue>()`).
const JIT_VALUE_STRIDE: i64 = crate::value::ObjHeader::SLOT_STRIDE as i64;
/// `ObjHeader` field byte offsets the fast path initializes.
const OBJ_SHAPE_ID_OFFSET: i32 = crate::value::ObjHeader::SHAPE_ID_OFFSET as i32;
const OBJ_LEN_OFFSET: i32 = crate::value::ObjHeader::LEN_OFFSET as i32;
const OBJ_CAP_OFFSET: i32 = crate::value::ObjHeader::CAP_OFFSET as i32;
const OBJ_SLOTS_OFFSET: i32 = crate::value::ObjHeader::SLOTS_OFFSET as i32;
/// `NurseryState` field byte offsets (asserted `#[repr(C)]` in `crate::value`).
const NURSERY_CURRENT_OFFSET: i32 =
    core::mem::offset_of!(crate::value::NurseryState, current) as i32;
const NURSERY_REMAINING_OFFSET: i32 =
    core::mem::offset_of!(crate::value::NurseryState, remaining) as i32;
const NURSERY_FAST_COUNT_OFFSET: i32 =
    core::mem::offset_of!(crate::value::NurseryState, fast_alloc_count) as i32;
const NURSERY_FAST_BYTES_OFFSET: i32 =
    core::mem::offset_of!(crate::value::NurseryState, fast_alloc_bytes) as i32;

/// Lower bound on valid heap addresses (4GB), rejecting any 32-bit scalar or small immediate.
const MIN_VALID_HEAP_PTR_ADDR: i64 = 0x1_0000_0000;

/// Bitmask for 8-byte pointer alignment check `(ptr & HEAP_PTR_ALIGN_MASK) == 0`.
const HEAP_PTR_ALIGN_MASK: i64 = (core::mem::align_of::<crate::value::ObjHeader>() - 1) as i64;

/// Per-thread nursery-state pointer getter, called at RUNTIME from generated
/// Tier-2 code so the bump-pointer fast path always targets the EXECUTING
/// thread's Eden nursery.
pub(crate) extern "C" fn nursery_state_ptr_for_current_thread() -> u64 {
    crate::value::thread_nursery_state_ptr()
}

/// Bit-exact IEEE-754 `fmod` for the Tier-2 `%` (`ModF64`) lowering, reached
/// through a RELOC-FREE indirect call (its address is baked as an `iconst` and
/// invoked via `call_indirect`, exactly like [`nursery_state_ptr_for_current_thread`]),
/// so the emitted code's relocation table stays empty and the W^X hermeticity
/// backstop in [`compile_reloc_free`](lower_call_and_isa::compile_reloc_free) is preserved.
///
/// Rust's `f64` `%` operator IS `fmod` (truncated remainder carrying the sign of
/// the dividend: `-6 % 3 == -0.0`, `5 % 0 == NaN`), the SAME operation the
/// interpreter oracle uses, so the emitted call is bit-identical to the reference
/// by construction — including for large dividends (`1e16 % 3 == 1`) where the
/// old reloc-free INLINE form `x - trunc(x/y)*y` silently rounded to the wrong
/// result. `fmod` is PURE (`ModF64` is `Effect::Pure`): it never allocates or
/// collects, so the call site records NO GC stackmap/safepoint.
extern "C" fn boajit_cranelift_fmod(dividend: f64, divisor: f64) -> f64 {
    dividend % divisor
}

/// The Tier-2 op subset this backend lowers. Anything else fails closed in
/// [`CraneliftBackend::emit`] (and reports `false` from
/// [`CraneliftBackend::supports`]), so the caller deopts rather than running
/// mis-compiled code. Kept in one place so `supports` and `emit` cannot drift.
///
/// The subset is the overflow-guarded i32 arithmetic/comparison lane, the i32
/// bitwise lane (`& | ^ << >> >>>`; `>>>` produces an f64 uint32), plus the
/// M1e within-block f64 lane (`ConstF64`, `fadd/fsub/fmul/fdiv`, `I32ToF64`, and
/// the `cmp_*_f64` comparisons), plus `ModF64` (JS `%` / IEEE `fmod`, lowered as
/// a RELOC-FREE call to the bit-exact [`boajit_cranelift_fmod`] helper — see
/// below), plus the modular f64->i32 narrows (`F64ToI32`, `F64ToInt32` —
/// ECMAScript `ToInt32`, done inline with a saturating fcvt + non-finite select,
/// bit-exact vs the interpreter), plus `Alloc` — which now emits REAL GC stack
/// maps harvested from Cranelift's own compilation (see [`harvest_stackmaps`](lower_call_and_isa::harvest_stackmaps)),
/// so heap-allocating numeric/array kernels gain Cranelift's register allocator.
/// `Load`/`Store`, the raw typed-array access ops, and the null-receiver-guarded
/// `GetField`/`SetField` are also IN.
///
/// `ModF64` correctness note: JS `%` is IEEE `fmod`. The old reloc-free INLINE
/// form `x - trunc(x/y)*y` diverged from `fmod` once `|x|` exceeded ~2^53 (the
/// `trunc(x/y)*y` product rounds), e.g. `1e16 % 3` silently returned `0` instead
/// of `1` with no deopt — a fail-open. It is now a reloc-free call to
/// [`boajit_cranelift_fmod`] (Rust `%` == `fmod`), which is bit-exact for all
/// finite inputs and preserves the sign of `-0.0`. Pure arithmetic calls like
/// `ModF64` are decoupled from GC safepoints by setting source locations on
/// emitted instructions; [`harvest_stackmaps`](lower_call_and_isa::harvest_stackmaps) filters out pure calls using
/// instruction effect tags, so units combining `ModF64` and `MayGC` are fully supported.
///
/// Deliberately OUT (each fails closed, so the runtime falls back to the Tier-1
/// CNP lane which handles them correctly):
/// * `GcSafepoint`.
fn is_tier2_subset(op: OpCode) -> bool {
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

/// Maps an i32 comparison op to its signed Cranelift condition code. JS numeric
/// comparison of small ints is signed; equality is sign-agnostic. Returns `None`
/// for non-comparison ops (caller fails closed).
fn i32_cmp_cc(op: OpCode) -> Option<IntCC> {
    Some(match op {
        OpCode::CmpLtI32 => IntCC::SignedLessThan,
        OpCode::CmpLeI32 => IntCC::SignedLessThanOrEqual,
        OpCode::CmpGtI32 => IntCC::SignedGreaterThan,
        OpCode::CmpGeI32 => IntCC::SignedGreaterThanOrEqual,
        OpCode::CmpEqI32 => IntCC::Equal,
        OpCode::CmpNeI32 => IntCC::NotEqual,
        _ => return None,
    })
}

/// Maps an f64 comparison op to its Cranelift [`FloatCC`] condition code,
/// reproducing JS/IEEE NaN semantics. The ordering/equality predicates are
/// ORDERED (false if either operand is NaN) so they map to the ordered `FloatCC`
/// variants, while `!=` (`CmpNeF64`) is the UNORDERED not-equal (TRUE if either
/// operand is NaN) — matching `eval_ref`'s `CmpNeF64` and the CNP unordered-aware
/// setcc lowering. Pinned end-to-end by the differential NaN matrix (against both
/// the CNP Tier-1 lane and the interpreter oracle). Returns `None` for
/// non-comparison ops (caller fails closed).
fn f64_cmp_cc(op: OpCode) -> Option<FloatCC> {
    Some(match op {
        OpCode::CmpLtF64 => FloatCC::LessThan,
        OpCode::CmpLeF64 => FloatCC::LessThanOrEqual,
        OpCode::CmpGtF64 => FloatCC::GreaterThan,
        OpCode::CmpGeF64 => FloatCC::GreaterThanOrEqual,
        OpCode::CmpEqF64 => FloatCC::Equal,
        OpCode::CmpNeF64 => FloatCC::NotEqual,
        _ => return None,
    })
}

/// Resolves the Cranelift [`Value`] an SSA [`ValueId`] lowered to, failing closed
/// if it was never lowered (an out-of-scope / out-of-subset reference).
#[track_caller]
fn value_of(vals: &FxHashMap<u32, Value>, v: ValueId) -> Result<Value, BackendError> {
    if let Some(&val) = vals.get(&v.0) {
        Ok(val)
    } else {
        if crate::is_debug_deopt_enabled() {
            let caller = std::panic::Location::caller();
            eprintln!(
                "CRANELIFT MISSING SSA VALUE: v{} at {}:{}",
                v.0,
                caller.file(),
                caller.line()
            );
        }
        Err(BackendError::UnsupportedShape("cranelift: SSA value has no lowering"))
    }
}

/// Returns the existing bail block or lazily creates a new one.
#[inline]
fn get_or_create_bail_block(
    b: &mut FunctionBuilder,
    bail_block: &mut Option<ClifBlock>,
) -> ClifBlock {
    match *bail_block {
        Some(bb) => bb,
        None => {
            let bb = b.create_block();
            b.set_cold_block(bb);
            *bail_block = Some(bb);
            bb
        }
    }
}

/// Lowers one SSA instruction into the currently-active Cranelift block, recording
/// its result in `vals`. Overflow-guarded ops split the current block: they branch
/// to the shared `bail_block` (created lazily on first use) when the overflow flag
/// is set and otherwise fall through to a fresh continuation block, which becomes
/// the active block for subsequent instructions.
const fn mod_inv_odd_u64(odd: u64) -> u64 {
    let mut inv = 1u64;
    let mut i = 0;
    while i < 6 {
        inv = inv.wrapping_mul(2u64.wrapping_sub(odd.wrapping_mul(inv)));
        i += 1;
    }
    inv
}

#[derive(Clone, Copy)]
pub(super) struct NurseryRegs {
    pub base: Value,
    pub limit: Value,
    pub cur: Variable,
    pub uniform_size: Option<u64>,
    pub fac_delta: Option<Variable>,
}

pub(super) fn init_nursery_regs(
    b: &mut FunctionBuilder,
    nursery_base: Value,
    ptr_ty: types::Type,
    uniform_size: Option<u64>,
) -> NurseryRegs {
    let cur = b.declare_var(ptr_ty);
    let cur_init =
        b.ins().load(ptr_ty, MemFlagsData::trusted(), nursery_base, NURSERY_CURRENT_OFFSET);
    let rem_init =
        b.ins().load(types::I64, MemFlagsData::trusted(), nursery_base, NURSERY_REMAINING_OFFSET);
    let limit = b.ins().iadd(cur_init, rem_init);
    b.def_var(cur, cur_init);
    let fac_delta = if uniform_size.is_none() {
        let fd = b.declare_var(types::I64);
        let zero = b.ins().iconst(types::I64, 0);
        b.def_var(fd, zero);
        Some(fd)
    } else {
        None
    };
    NurseryRegs { base: nursery_base, limit, cur, uniform_size, fac_delta }
}

pub(super) fn flush_nursery_regs(b: &mut FunctionBuilder, regs: Option<NurseryRegs>) {
    let Some(r) = regs else { return };
    let ptr_ty = b.func.dfg.value_type(r.base);
    let cur_final = b.use_var(r.cur);
    let cur_old = b.ins().load(ptr_ty, MemFlagsData::trusted(), r.base, NURSERY_CURRENT_OFFSET);
    let bytes_d = b.ins().isub(cur_final, cur_old);
    let rem_old =
        b.ins().load(types::I64, MemFlagsData::trusted(), r.base, NURSERY_REMAINING_OFFSET);
    let rem_final = b.ins().isub(rem_old, bytes_d);
    b.ins().store(MemFlagsData::trusted(), cur_final, r.base, NURSERY_CURRENT_OFFSET);
    b.ins().store(MemFlagsData::trusted(), rem_final, r.base, NURSERY_REMAINING_OFFSET);
    let fac_d = if let Some(sz) = r.uniform_size {
        let tz = sz.trailing_zeros();
        let odd = sz >> tz;
        let shifted = if tz > 0 { b.ins().ushr_imm_u(bytes_d, i64::from(tz)) } else { bytes_d };
        b.ins().imul_imm_s(shifted, mod_inv_odd_u64(odd) as i64)
    } else if let Some(fd) = r.fac_delta {
        b.use_var(fd)
    } else {
        b.ins().iconst(types::I64, 0)
    };
    let fac0 = b.ins().load(types::I64, MemFlagsData::trusted(), r.base, NURSERY_FAST_COUNT_OFFSET);
    let fac1 = b.ins().iadd(fac0, fac_d);
    b.ins().store(MemFlagsData::trusted(), fac1, r.base, NURSERY_FAST_COUNT_OFFSET);
    let fab0 = b.ins().load(types::I64, MemFlagsData::trusted(), r.base, NURSERY_FAST_BYTES_OFFSET);
    let fab1 = b.ins().iadd(fab0, bytes_d);
    b.ins().store(MemFlagsData::trusted(), fab1, r.base, NURSERY_FAST_BYTES_OFFSET);
}

struct LowerCtx<'a> {
    func: &'a IrFunction,
    ptr_ty: types::Type,
    /// Trailing `out_ret: *mut NativeRet` parameter when [`USE_OUT_PTR_RET_ABI`] is enabled.
    out_ret_ptr: Option<Value>,
    /// The EXECUTING thread's `NurseryState` base pointer, loaded once at entry via
    /// [`nursery_state_ptr_for_current_thread`] and reused by every `Alloc` fast
    /// path. `Some` iff the unit contains at least one `Alloc` (a MayGC op); `None`
    /// for allocation-free units (which never reach the `Alloc` arm).
    nursery_state: Option<Value>,
    nursery_regs: Option<NurseryRegs>,
    /// Thread-local [`crate::jit::exec_budget::ExecBudget`] variable, lazily populated on first
    /// call along any path when the function contains calls needing TLS recursion tracking.
    exec_budget: Option<Variable>,
    /// Register-carried caller recursion depth (`call_depth: i32`) for internal Tier-2 callees.
    call_depth_val: Option<Value>,
    /// Per-invocation loop backedge fuel counter, declared once at entry when the function
    /// contains any CFG backedges.
    loop_fuel_var: Option<Variable>,
}

#[derive(Clone, Default)]
struct BlockCache {
    slots: FxHashMap<Value, Value>,
    shapes: FxHashSet<(Value, u32)>,
    shape_ids: FxHashMap<Value, Value>,
    null_checked: FxHashSet<Value>,
    bounds_checked: FxHashSet<(Value, Value)>,
    lens: FxHashMap<Value, Value>,
    elem_bases: FxHashMap<(Value, Value), Value>,
    raw_elem_bases: FxHashMap<(Value, Value, u32), Value>,
    preloaded_lanes: FxHashMap<ValueId, Value>,
    exec_budget_val: Option<Value>,
    next_call_depth: Option<Value>,
}

/// FAIL-CLOSED receiver guard for Tier-2 `GetField`/`SetField` (R7).
///
/// A property access whose receiver is `null`/`undefined` (or otherwise an absent
/// object) lowers its base to a NULL (`0`) object pointer. Every subsequent load
/// the field arms perform — the shape id at `SHAPE_ID_OFFSET`, the slots pointer,
/// the slot tag/payload — is taken off that pointer with `MemFlags::trusted()`, so
/// on a null receiver they would dereference address `0` and SIGSEGV instead of
/// obeying JS semantics (accessing a property of `null`/`undefined` MUST throw a
/// `TypeError`). This guard runs BEFORE any such deref: it branches to the shared
/// `bail_block` (which returns [`BAIL_SENTINEL`], deopting the whole unit to the
/// interpreter, where the `TypeError` is thrown) when `obj_ptr == 0`, then leaves a
/// fresh continuation block active so the caller's now-provably-non-null loads
/// dominate it.
///
/// Non-null non-object values cannot reach a field arm unguarded: `Val` receivers
/// produced by array/field reads are tag-guarded to `ValueTag::Object` at their
/// producing op and already bail on a non-object tag; the residual crash surface is
/// exactly the null pointer this guard closes.
fn lower_receiver_null_guard(
    b: &mut FunctionBuilder,
    obj_ptr: Value,
    cache: &mut BlockCache,
    bail_block: &mut Option<ClifBlock>,
) {
    if !cache.null_checked.insert(obj_ptr) {
        return;
    }
    let bail = get_or_create_bail_block(b, bail_block);

    let ty = b.func.dfg.value_type(obj_ptr);
    if ty != types::I64 {
        // Any scalar operand (I32, F64, I8/Bool) is statically not a valid 64-bit pointer.
        // Fail closed immediately to the interpreter.
        b.ins().jump(bail, &[]);
        let unreachable_b = b.create_block();
        b.switch_to_block(unreachable_b);
        return;
    }

    // Hardened receiver guard:
    // 1. Must be >= 4GB (`MIN_VALID_HEAP_PTR_ADDR`) to fail closed on any 32-bit scalar integer, null (1), undefined (0).
    // 2. Must be 8-byte aligned (`(obj_ptr & HEAP_PTR_ALIGN_MASK) == 0`) matching `align_of::<ObjHeader>()`.
    // 3. Must have bit 63 unset (< 0x8000_0000_0000_0000) to reject kernel addresses / sign-extended negatives.
    let unaligned = b.ins().band_imm_u(obj_ptr, HEAP_PTR_ALIGN_MASK);
    let is_unaligned = b.ins().icmp_imm_s(IntCC::NotEqual, unaligned, 0);
    let adj = b.ins().iadd_imm_s(obj_ptr, -MIN_VALID_HEAP_PTR_ADDR);
    let is_out_of_bounds =
        b.ins().icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, adj, 0x7FFF_FFFF_0000_0000i64);
    let is_invalid = b.ins().bor(is_unaligned, is_out_of_bounds);
    let receiver_ok = b.create_block();
    b.ins().brif(is_invalid, bail, &[], receiver_ok, &[]);
    b.switch_to_block(receiver_ok);
}

fn is_alloc_fully_initialized(func: &IrFunction, alloc_iv: ValueId, count: usize) -> bool {
    if count == 0 {
        return true;
    }
    let Some(block) = func.blocks().iter().find(|b| b.insts().contains(&alloc_iv)) else {
        return false;
    };
    let use_mask = count <= 64;
    let target_mask = if count == 64 {
        !0u64
    } else if use_mask {
        (1u64 << count) - 1
    } else {
        0
    };
    let mut stored_mask = 0u64;
    let mut stored_indices = FxHashSet::default();
    let mut alloc_seen = false;
    for &inst in block.insts() {
        if inst == alloc_iv {
            alloc_seen = true;
            continue;
        }
        if !alloc_seen {
            continue;
        }
        let Some(node) = func.node(inst) else { continue };
        let ops = node.operands();
        if (node.op == OpCode::Store || node.op == OpCode::StoreRaw)
            && ops.len() >= 3
            && (ops[0] == alloc_iv || func.resolve_origin_alloc(ops[0]) == Some(alloc_iv))
            && ops[1] != alloc_iv
            && ops[2] != alloc_iv
        {
            if let Some(ConstValue::I32(idx)) = func.const_value(ops[1]) {
                if idx >= 0 && (idx as usize) < count {
                    if use_mask {
                        stored_mask |= 1u64 << idx;
                    } else {
                        stored_indices.insert(idx as usize);
                    }
                }
            }
        } else if effect_of(node.op) >= Effect::ReadsMem || ops.contains(&alloc_iv) {
            break;
        }
    }
    if use_mask {
        stored_mask == target_mask
    } else {
        stored_indices.len() == count
    }
}

/// Checks whether `alloc_iv` is a closed-world array allocation (never escaping or reaching
/// a mutating callee) whose slots are fully initialized to `target_ty` and whose stores
/// across the entire function write only `target_ty`.
fn is_alloc_homogeneously_typed(func: &IrFunction, alloc_iv: ValueId, target_ty: IrType) -> bool {
    let Some(alloc_node) = func.node(alloc_iv) else {
        return false;
    };
    if alloc_node.op != OpCode::Alloc {
        return false;
    }
    let count = match alloc_node.operands().first().and_then(|&c| func.const_value(c)) {
        Some(ConstValue::I32(c)) if c > 0 => c as usize,
        _ => return false,
    };
    if !is_alloc_fully_initialized(func, alloc_iv, count)
        || !crate::jit::opt::sra_provenance::is_alloc_slots_closed_world(
            func,
            alloc_iv,
            &std::collections::HashMap::new(),
        )
    {
        return false;
    }
    for block in func.blocks() {
        for &inst in block.insts() {
            if let Some(node) = func.node(inst) {
                if matches!(node.op, OpCode::Store | OpCode::StoreRaw)
                    && !node.operands().is_empty()
                {
                    let base = node.operands()[0];
                    if (base == alloc_iv || func.resolve_origin_alloc(base) == Some(alloc_iv))
                        && node.ty != target_ty
                    {
                        return false;
                    }
                }
            }
        }
    }
    true
}

/// Returns `Some(4)` (`IrType::I32`) or `Some(8)` (`IrType::F64`) when `alloc_iv` is a
/// non-escaping, un-aliased, homogeneously-typed stack array whose element buffer can store
/// raw unboxed scalars directly without 16-byte `JitValue` tag words.
pub(super) fn packed_scalar_stack_stride(func: &IrFunction, alloc_iv: ValueId) -> Option<u8> {
    if crate::jit::slh::is_enabled()
        || !func.is_alloc_non_escaping(alloc_iv)
        || func.alloc_shape_id(alloc_iv) != Some(crate::jit::ir::ShapeId::ARRAY)
    {
        return None;
    }
    let elem_ty = if is_alloc_homogeneously_typed(func, alloc_iv, IrType::I32) {
        IrType::I32
    } else if is_alloc_homogeneously_typed(func, alloc_iv, IrType::F64) {
        IrType::F64
    } else {
        return None;
    };
    for blk in func.blocks() {
        let term_mentions = match &blk.term {
            Terminator::Jump { args, .. } => args.contains(&alloc_iv),
            Terminator::Brif { cond, then_args, else_args, .. } => {
                *cond == alloc_iv || then_args.contains(&alloc_iv) || else_args.contains(&alloc_iv)
            }
            Terminator::Return { value } => *value == Some(alloc_iv),
            Terminator::EntryBail { .. } => false,
        };
        if term_mentions {
            return None;
        }
        for &inst in blk.insts() {
            let Some(node) = func.node(inst) else { continue };
            let ops = node.operands();
            if !ops.contains(&alloc_iv) {
                continue;
            }
            let valid_use = match node.op {
                OpCode::Load => {
                    ops.len() == 2
                        && ops[0] == alloc_iv
                        && ops[1] != alloc_iv
                        && node.ty == elem_ty
                        && func.is_bounds_proven(inst)
                        && func.is_shape_proven(inst)
                }
                OpCode::Store => {
                    ops.len() == 3
                        && ops[0] == alloc_iv
                        && ops[1] != alloc_iv
                        && ops[2] != alloc_iv
                        && node.ty == elem_ty
                        && func.is_bounds_proven(inst)
                        && func.is_shape_proven(inst)
                }
                OpCode::ArrayLen
                | OpCode::IsNull
                | OpCode::IsUndefined
                | OpCode::IsNullOrUndefined => ops.len() == 1 && ops[0] == alloc_iv,
                _ => false,
            };
            if !valid_use {
                return None;
            }
        }
    }
    Some(if elem_ty == IrType::I32 { 4 } else { 8 })
}

pub(super) fn is_unaliased_stack_alloc(func: &IrFunction, origin: ValueId) -> bool {
    if !func.is_alloc_non_escaping(origin)
        || func.node(origin).is_none_or(|n| n.op != OpCode::Alloc)
    {
        return false;
    }
    let Some(sid) = func.alloc_shape_id(origin) else {
        return false;
    };
    if sid != crate::jit::ir::ShapeId::ARRAY
        && crate::value::TypedArrayKind::from_shape_id(sid.as_u32()).is_none()
    {
        return false;
    }
    for blk in func.blocks() {
        let check_edge = |target: crate::jit::ir::BlockId, args: &[ValueId]| -> bool {
            let tb = func.block(target);
            args.iter().enumerate().all(|(i, &a)| {
                func.resolve_origin_alloc(a) != Some(origin)
                    || (i < tb.params.len()
                        && func.resolve_origin_alloc(tb.params[i]) == Some(origin))
            })
        };
        let term_ok = match &blk.term {
            Terminator::Jump { target, args } => check_edge(*target, args),
            Terminator::Brif { cond, then_block, then_args, else_block, else_args } => {
                func.resolve_origin_alloc(*cond) != Some(origin)
                    && check_edge(*then_block, then_args)
                    && check_edge(*else_block, else_args)
            }
            Terminator::Return { value } => {
                value.is_none_or(|v| func.resolve_origin_alloc(v) != Some(origin))
            }
            Terminator::EntryBail { .. } => true,
        };
        if !term_ok {
            return false;
        }
        for &inst in blk.insts() {
            if inst == origin {
                continue;
            }
            let Some(node) = func.node(inst) else { continue };
            let ops = node.operands();
            if !ops.iter().any(|&op| func.resolve_origin_alloc(op) == Some(origin)) {
                continue;
            }
            let ok = match node.op {
                OpCode::Load | OpCode::LoadRaw => {
                    ops.len() == 2
                        && func.resolve_origin_alloc(ops[0]) == Some(origin)
                        && func.resolve_origin_alloc(ops[1]) != Some(origin)
                }
                OpCode::Store | OpCode::StoreRaw => {
                    ops.len() == 3
                        && func.resolve_origin_alloc(ops[0]) == Some(origin)
                        && func.resolve_origin_alloc(ops[1]) != Some(origin)
                        && func.resolve_origin_alloc(ops[2]) != Some(origin)
                }
                OpCode::ArrayLen
                | OpCode::IsNull
                | OpCode::IsUndefined
                | OpCode::IsNullOrUndefined => {
                    ops.len() == 1 && func.resolve_origin_alloc(ops[0]) == Some(origin)
                }
                _ => false,
            };
            if !ok {
                return false;
            }
        }
    }
    true
}

pub(crate) fn stack_alloc_mem_flags(
    b: &mut FunctionBuilder,
    func: &IrFunction,
    origin: ValueId,
    trusted: bool,
) -> MemFlagsData {
    let base = if trusted { MemFlagsData::trusted() } else { MemFlagsData::new() };
    if is_unaliased_stack_alloc(func, origin) {
        let uid = 1000 + origin.0;
        let existing =
            b.func.dfg.alias_regions.iter().find_map(|(r, d)| (d.user_id == uid).then_some(r));
        let region = existing.unwrap_or_else(|| {
            b.func.dfg.alias_regions.insert(AliasRegionData {
                user_id: uid,
                description: std::borrow::Cow::Borrowed("stack_alloc"),
            })
        });
        base.with_alias_region(Some(region))
    } else {
        base
    }
}

fn lower_non_escaping_stack_alloc(
    b: &mut FunctionBuilder,
    vals: &mut FxHashMap<u32, Value>,
    cache: &mut BlockCache,
    ctx: &LowerCtx<'_>,
    iv: ValueId,
    shape_id: u32,
    count_pair: (Value, usize),
) {
    use cranelift_codegen::ir::{StackSlotData, StackSlotKind};
    let (count, c) = count_pair;
    let packed_stride = packed_scalar_stack_stride(ctx.func, iv);
    let elem_stride = packed_stride.map_or(JIT_VALUE_STRIDE, i64::from);
    let payload_bytes = ((c as i64) * elem_stride + 7) & !7;
    let bytes = OBJ_HEADER_SIZE + payload_bytes;
    let slot =
        b.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, bytes as u32, 3));
    let obj = b.ins().stack_addr(ctx.ptr_ty, slot, 0);

    let shape_gc_val = b.ins().iconst(types::I64, i64::from(shape_id));
    b.ins().store(MemFlagsData::trusted(), shape_gc_val, obj, OBJ_SHAPE_ID_OFFSET);

    let len_cap_val = ((c as u64) << 32) | (c as u64);
    let len_cap = b.ins().iconst(types::I64, len_cap_val as i64);
    b.ins().store(MemFlagsData::trusted(), len_cap, obj, OBJ_LEN_OFFSET);

    let slots_ptr = b.ins().iadd_imm_s(obj, OBJ_HEADER_SIZE);
    b.ins().store(MemFlagsData::trusted(), slots_ptr, obj, OBJ_SLOTS_OFFSET);

    let fully_init = is_alloc_fully_initialized(ctx.func, iv, c);
    if !fully_init && payload_bytes > 0 {
        let elem_flags = stack_alloc_mem_flags(b, ctx.func, iv, true);
        let zero = b.ins().iconst(types::I64, 0);
        let words = (payload_bytes / 8) as i32;
        for w in 0..words {
            b.ins().store(elem_flags, zero, slots_ptr, w * 8);
        }
    }

    vals.insert(iv.0, obj);
    cache.slots.insert(obj, slots_ptr);
    cache.shapes.insert((obj, shape_id));
    cache.null_checked.insert(obj);
    cache.lens.insert(obj, count);
}

fn emit_nursery_slot_zeroing(
    b: &mut FunctionBuilder,
    cur: Value,
    new_cur: Value,
    slots_ptr: Value,
    count_const: Option<usize>,
    fully_init: bool,
    merge_b: ClifBlock,
) {
    let merge_args = [BlockArg::Value(cur)];
    // Zero every slot to JitValue::undefined() (tag=0, payload=0 => 16 zero bytes/slot).
    if fully_init || count_const == Some(0) {
        b.ins().jump(merge_b, &merge_args);
        return;
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    emit_nursery_slot_zeroing_vec(b, cur, new_cur, slots_ptr, count_const, merge_b);
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    emit_nursery_slot_zeroing_scalar(b, cur, new_cur, slots_ptr, count_const, merge_b);
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn emit_nursery_slot_zeroing_vec(
    b: &mut FunctionBuilder,
    cur: Value,
    new_cur: Value,
    slots_ptr: Value,
    count_const: Option<usize>,
    merge_b: ClifBlock,
) {
    let merge_args = [BlockArg::Value(cur)];
    let zero_word = b.ins().iconst(types::I64, 0);
    let zero_vec = b.ins().splat(types::I64X2, zero_word);
    let zero_flags = MemFlagsData::new().with_notrap();
    if let Some(c) = count_const.filter(|&c| c <= 16) {
        for i in 0..c {
            let slot_off = (OBJ_HEADER_SIZE as i32) + (i as i32) * (JIT_VALUE_STRIDE as i32);
            b.ins().store(zero_flags, zero_vec, cur, slot_off);
        }
        b.ins().jump(merge_b, &merge_args);
        return;
    }
    let ptr_ty = b.func.dfg.value_type(cur);
    let span = b.ins().isub(new_cur, slots_ptr);
    let has_vec4 =
        b.ins().icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, span, 4 * JIT_VALUE_STRIDE);
    let vec4_end = b.ins().iadd_imm_s(new_cur, -(4 * JIT_VALUE_STRIDE));
    let zero4_hdr = b.create_block();
    let z4_cur = b.append_block_param(zero4_hdr, ptr_ty);
    let zero4_body = b.create_block();
    let zero_hdr = b.create_block();
    let zero_cursor = b.append_block_param(zero_hdr, ptr_ty);
    let zero_body = b.create_block();
    let zero_done = b.create_block();
    b.ins().brif(
        has_vec4,
        zero4_hdr,
        &[BlockArg::Value(slots_ptr)],
        zero_hdr,
        &[BlockArg::Value(slots_ptr)],
    );
    b.switch_to_block(zero4_hdr);
    let at_vec4_end = b.ins().icmp(IntCC::UnsignedGreaterThan, z4_cur, vec4_end);
    b.ins().brif(at_vec4_end, zero_hdr, &[BlockArg::Value(z4_cur)], zero4_body, &[]);
    b.switch_to_block(zero4_body);
    for k in 0..4i32 {
        b.ins().store(zero_flags, zero_vec, z4_cur, k * (JIT_VALUE_STRIDE as i32));
    }
    let next_z4 = b.ins().iadd_imm_s(z4_cur, 4 * JIT_VALUE_STRIDE);
    b.ins().jump(zero4_hdr, &[BlockArg::Value(next_z4)]);
    b.switch_to_block(zero_hdr);
    let at_end = b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, zero_cursor, new_cur);
    b.ins().brif(at_end, zero_done, &[], zero_body, &[]);
    b.switch_to_block(zero_body);
    b.ins().store(zero_flags, zero_vec, zero_cursor, 0);
    let next_cursor = b.ins().iadd_imm_s(zero_cursor, JIT_VALUE_STRIDE);
    b.ins().jump(zero_hdr, &[BlockArg::Value(next_cursor)]);
    b.switch_to_block(zero_done);
    b.ins().jump(merge_b, &merge_args);
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
fn emit_nursery_slot_zeroing_scalar(
    b: &mut FunctionBuilder,
    cur: Value,
    new_cur: Value,
    slots_ptr: Value,
    count_const: Option<usize>,
    merge_b: ClifBlock,
) {
    let merge_args = [BlockArg::Value(cur)];
    let zero_word = b.ins().iconst(types::I64, 0);
    let zero_flags = MemFlagsData::new().with_notrap();
    if let Some(c) = count_const.filter(|&c| c <= 16) {
        for i in 0..c {
            let slot_off = (OBJ_HEADER_SIZE as i32) + (i as i32) * (JIT_VALUE_STRIDE as i32);
            b.ins().store(zero_flags, zero_word, cur, slot_off);
            b.ins().store(zero_flags, zero_word, cur, slot_off + 8);
        }
        b.ins().jump(merge_b, &merge_args);
        return;
    }
    let ptr_ty = b.func.dfg.value_type(cur);
    let zero_hdr = b.create_block();
    let zero_cursor = b.append_block_param(zero_hdr, ptr_ty);
    let zero_body = b.create_block();
    let zero_done = b.create_block();
    b.ins().jump(zero_hdr, &[BlockArg::Value(slots_ptr)]);
    b.switch_to_block(zero_hdr);
    let at_end = b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, zero_cursor, new_cur);
    b.ins().brif(at_end, zero_done, &[], zero_body, &[]);
    b.switch_to_block(zero_body);
    b.ins().store(zero_flags, zero_word, zero_cursor, 0);
    b.ins().store(zero_flags, zero_word, zero_cursor, 8);
    let next_cursor = b.ins().iadd_imm_s(zero_cursor, JIT_VALUE_STRIDE);
    b.ins().jump(zero_hdr, &[BlockArg::Value(next_cursor)]);
    b.switch_to_block(zero_done);
    b.ins().jump(merge_b, &merge_args);
}

fn lower_alloc_nursery_fast_path(
    b: &mut FunctionBuilder,
    (nursery_base, nursery_regs): (Value, Option<NurseryRegs>),
    (cur, new_cur, remaining, total_size): (Value, Value, Value, Value),
    header_spec: (u32, Value, Option<usize>, bool),
    merge_b: ClifBlock,
) {
    let (shape_id, count, count_const, fully_init) = header_spec;
    if let Some(r) = nursery_regs {
        b.def_var(r.cur, new_cur);
        if let Some(fd) = r.fac_delta {
            let fac_d = b.use_var(fd);
            let fac_d1 = b.ins().iadd_imm_s(fac_d, 1);
            b.def_var(fd, fac_d1);
        }
    } else {
        b.ins().store(MemFlagsData::trusted(), new_cur, nursery_base, NURSERY_CURRENT_OFFSET);
        let new_remaining = b.ins().isub(remaining, total_size);
        b.ins().store(
            MemFlagsData::trusted(),
            new_remaining,
            nursery_base,
            NURSERY_REMAINING_OFFSET,
        );
        let fac = b.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            nursery_base,
            NURSERY_FAST_COUNT_OFFSET,
        );
        let fac1 = b.ins().iadd_imm_s(fac, 1);
        b.ins().store(MemFlagsData::trusted(), fac1, nursery_base, NURSERY_FAST_COUNT_OFFSET);
        let fab = b.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            nursery_base,
            NURSERY_FAST_BYTES_OFFSET,
        );
        let fab1 = b.ins().iadd(fab, total_size);
        b.ins().store(MemFlagsData::trusted(), fab1, nursery_base, NURSERY_FAST_BYTES_OFFSET);
    }
    // ObjHeader init at `cur`: shape_id, gc_mark=0, len=cap=count,
    // slots = cur + OBJ_HEADER_SIZE (backing store is inline).
    let shape_gc_val = b.ins().iconst(types::I64, i64::from(shape_id));
    b.ins().store(MemFlagsData::trusted(), shape_gc_val, cur, OBJ_SHAPE_ID_OFFSET);
    if let Some(c) = count_const {
        let len_cap_val = ((c as u64) << 32) | (c as u64);
        let len_cap = b.ins().iconst(types::I64, len_cap_val as i64);
        b.ins().store(MemFlagsData::trusted(), len_cap, cur, OBJ_LEN_OFFSET);
    } else {
        b.ins().store(MemFlagsData::trusted(), count, cur, OBJ_LEN_OFFSET);
        b.ins().store(MemFlagsData::trusted(), count, cur, OBJ_CAP_OFFSET);
    }
    let slots_ptr = b.ins().iadd_imm_s(cur, OBJ_HEADER_SIZE);
    b.ins().store(MemFlagsData::trusted(), slots_ptr, cur, OBJ_SLOTS_OFFSET);

    emit_nursery_slot_zeroing(b, cur, new_cur, slots_ptr, count_const, fully_init, merge_b);
}

fn lower_alloc_slow_path(
    b: &mut FunctionBuilder,
    iv: ValueId,
    count: Value,
    shape_id: u32,
    ptr_ty: cranelift_codegen::ir::Type,
    bail_block: &mut Option<ClifBlock>,
    merge_b: ClifBlock,
) {
    use cranelift_codegen::ir::{StackSlotData, StackSlotKind};
    let ss = b.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 16, 3));
    let out_ptr = b.ins().stack_addr(ptr_ty, ss, 0);

    let slow_shape_val = b.ins().iconst(types::I32, i64::from(shape_id));
    let fn_addr = crate::value::boajit_rt_alloc as *const () as usize as i64;
    let fn_val = b.ins().iconst(ptr_ty, fn_addr);

    let mut call_sig = Signature::new(b.func.signature.call_conv);
    call_sig.params.push(AbiParam::new(ptr_ty));
    call_sig.params.push(AbiParam::new(types::I32));
    call_sig.params.push(AbiParam::new(types::I32));
    let sig_ref = b.import_signature(call_sig);

    // Stack maps are harvested directly from IR live sets and machine call site offsets.
    b.set_srcloc(cranelift_codegen::ir::SourceLoc::new(iv.0 + 1));
    b.ins().call_indirect(sig_ref, fn_val, &[out_ptr, count, slow_shape_val]);

    let bail = get_or_create_bail_block(b, bail_block);

    let payload =
        b.ins().load(ptr_ty, MemFlagsData::trusted(), out_ptr, JitValue::PAYLOAD_OFFSET as i32);
    let is_null = b.ins().icmp_imm_s(IntCC::Equal, payload, 0);
    b.ins().brif(is_null, bail, &[], merge_b, &[BlockArg::Value(payload)]);
}

/// Lowers `OpCode::Alloc`: fast-path bump allocation via per-thread nursery with fallback to `boajit_rt_alloc`.
fn lower_alloc(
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
    let shape_id = func.alloc_shape_id(iv).unwrap_or(crate::jit::ir::ShapeId::ARRAY).as_u32();
    let count = value_of(vals, node.operands()[0])?;
    let count_const = match func.const_value(node.operands()[0]) {
        Some(ConstValue::I32(c)) if c >= 0 => Some(c as usize),
        _ => None,
    };

    let max_stack_slots = crate::jit::backend::MAX_STACK_ALLOC_SLOTS;
    use crate::value::MAX_FAST_NURSERY_SLOTS;
    let is_typed_array = crate::value::TypedArrayKind::from_shape_id(shape_id).is_some();

    // Fast path: stack-allocate non-escaping boxed arrays/objects only (NEVER TypedArrays,
    // which require raw-byte backing layout rather than 16-byte JitValue slots).
    if func.is_alloc_non_escaping(iv) && !is_typed_array {
        if let Some(c) = count_const.filter(|&c| c <= max_stack_slots) {
            lower_non_escaping_stack_alloc(b, vals, cache, ctx, iv, shape_id, (count, c));
            return Ok(());
        }
    }

    // TypedArrays require HeapObjectPrefix::raw_bytes and must route through `boajit_rt_alloc`.
    if is_typed_array {
        let merge_b = b.create_block();
        let obj = b.append_block_param(merge_b, _ptr_ty);
        lower_alloc_slow_path(b, iv, count, shape_id, _ptr_ty, bail_block, merge_b);
        b.switch_to_block(merge_b);
        vals.insert(iv.0, obj);
        return Ok(());
    }

    // Base address of THIS thread's `NurseryState`, loaded once at entry
    // (see `nursery_state_ptr_for_current_thread`).
    let nursery_base = ctx.nursery_state.ok_or(BackendError::UnsupportedShape(
        "cranelift: Alloc lowered without an entry-loaded nursery-state pointer",
    ))?;

    let fast_b = b.create_block();
    let slow_b = b.create_block();
    let merge_b = b.create_block();
    let obj = b.append_block_param(merge_b, _ptr_ty);

    let total_size = if let Some(c) = count_const {
        if c > MAX_FAST_NURSERY_SLOTS {
            b.ins().jump(slow_b, &[]);
            b.switch_to_block(slow_b);
            lower_alloc_slow_path(b, iv, count, shape_id, _ptr_ty, bail_block, merge_b);
            b.switch_to_block(merge_b);
            vals.insert(iv.0, obj);
            return Ok(());
        }
        b.ins().iconst(types::I64, OBJ_HEADER_SIZE + (c as i64) * JIT_VALUE_STRIDE)
    } else {
        let is_neg = b.ins().icmp_imm_s(IntCC::SignedLessThan, count, 0);
        let bail = get_or_create_bail_block(b, bail_block);
        let non_neg_b = b.create_block();
        b.ins().brif(is_neg, bail, &[], non_neg_b, &[]);
        b.switch_to_block(non_neg_b);
        let too_big =
            b.ins().icmp_imm_s(IntCC::SignedGreaterThan, count, MAX_FAST_NURSERY_SLOTS as i64);
        let fast_check_b = b.create_block();
        b.ins().brif(too_big, slow_b, &[], fast_check_b, &[]);
        b.switch_to_block(fast_check_b);
        let count_i64 = b.ins().uextend(types::I64, count);
        let slots_bytes = b.ins().imul_imm_s(count_i64, JIT_VALUE_STRIDE);
        b.ins().iadd_imm_s(slots_bytes, OBJ_HEADER_SIZE)
    };

    let (cur, new_cur, remaining, fits) = if let Some(r) = ctx.nursery_regs {
        let c = b.use_var(r.cur);
        let nc = b.ins().iadd(c, total_size);
        let f = b.ins().icmp(IntCC::UnsignedLessThanOrEqual, nc, r.limit);
        (c, nc, r.limit, f)
    } else {
        let c =
            b.ins().load(_ptr_ty, MemFlagsData::trusted(), nursery_base, NURSERY_CURRENT_OFFSET);
        let nc = b.ins().iadd(c, total_size);
        let rem = b.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            nursery_base,
            NURSERY_REMAINING_OFFSET,
        );
        let f = b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, rem, total_size);
        (c, nc, rem, f)
    };

    b.ins().brif(fits, fast_b, &[], slow_b, &[]);

    b.switch_to_block(fast_b);
    let fully_init = count_const.is_some_and(|c| is_alloc_fully_initialized(func, iv, c));
    lower_alloc_nursery_fast_path(
        b,
        (nursery_base, ctx.nursery_regs),
        (cur, new_cur, remaining, total_size),
        (shape_id, count, count_const, fully_init),
        merge_b,
    );

    b.switch_to_block(slow_b);
    b.set_cold_block(slow_b);
    lower_alloc_slow_path(b, iv, count, shape_id, _ptr_ty, bail_block, merge_b);

    b.switch_to_block(merge_b);
    vals.insert(iv.0, obj);
    cache.null_checked.insert(obj);
    cache.shapes.insert((obj, shape_id));
    cache.shape_ids.insert(obj, b.ins().iconst(types::I32, i64::from(shape_id)));
    if crate::value::TypedArrayKind::from_shape_id(shape_id).is_none() {
        cache.slots.insert(obj, b.ins().iadd_imm_s(obj, OBJ_HEADER_SIZE));
    }
    cache.lens.insert(obj, count);
    Ok(())
}

mod backend_impl;
mod if_convert;
mod lower_budget;
mod lower_call_and_isa;
mod lower_field_ic;
mod lower_heap;
mod lower_numeric;
mod lower_raw_simd;
#[cfg(test)]
mod tests_heap_and_relocs;
#[cfg(test)]
mod tests_numeric_and_cfg;
pub use backend_impl::*;
pub(crate) use lower_budget::func_needs_tls_exec_budget;
#[cfg(test)]
pub(crate) use lower_call_and_isa::get_target_isa;
