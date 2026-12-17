use super::backend_impl::*;
use super::tests_numeric::*;
use super::*;

#[test]
fn regcache_forwards_adjacent_arith_operand_skipping_the_reload() {
    let mut needle = Vec::new();
    emit_load_w(&mut needle, 0, 8).unwrap(); // ldr w0, [sp, #imm]
    let ldr_w0 = le_word(&needle);
    let fwd = count_words(&emit_code(&arith_chain(true)), ldr_w0, LDST_RT_RN_MASK);
    let defeat = count_words(&emit_code(&arith_chain(false)), ldr_w0, LDST_RT_RN_MASK);
    assert!(
        fwd < defeat,
        "reg-cache forwarding must emit fewer `ldr w0,[sp]` reloads \
         (fwd={fwd}, defeat={defeat})"
    );
}

#[test]
fn single_use_store_elision_omits_the_intermediate_spill() {
    let mut needle = Vec::new();
    emit_store_w(&mut needle, 0, 8).unwrap(); // str w0, [sp, #imm]
    let str_w0 = le_word(&needle);
    let fwd = count_words(&emit_code(&arith_chain(true)), str_w0, LDST_RT_RN_MASK);
    let defeat = count_words(&emit_code(&arith_chain(false)), str_w0, LDST_RT_RN_MASK);
    assert!(
        fwd < defeat,
        "eliding the single-use intermediate must emit fewer `str w0,[sp]` \
         spills (fwd={fwd}, defeat={defeat})"
    );
}

/// `entry(arr: Val, i: i32, j: i32) { l0 = arr[i]; l1 = arr[j]; ret l0 + l1 }`.
/// Two adjacent loads share the base `arr` but differ in index.
pub(super) fn two_loads_same_base_diff_index() -> IrFunction {
    let mut f = IrFunction::new();
    let b = f.entry();
    let arr = f.add_block_param(b, IrType::Val);
    let i = f.add_block_param(b, IrType::I32);
    let j = f.add_block_param(b, IrType::I32);
    let len = f.push_const_i32(b, 8);
    let l0 = f.build_checked_load(b, arr, i, len, IrType::I32);
    let l1 = f.build_checked_load(b, arr, j, len, IrType::I32);
    let sum = f.push_inst(b, PushableOp::AddI32, vec![l0, l1], IrType::I32);
    f.set_terminator(b, Terminator::Return { value: Some(sum) });
    f
}

/// `entry(arr: Val, i: i32, v: i32) { arr[i] = v; return arr[i] }`. The store
/// and the immediately-following load share base AND index, so the element
/// address (`x13`) is computed once and reused.
pub(super) fn store_then_load_same_index() -> IrFunction {
    let mut f = IrFunction::new();
    let b = f.entry();
    let arr = f.add_block_param(b, IrType::Val);
    let i = f.add_block_param(b, IrType::I32);
    let v = f.add_block_param(b, IrType::I32);
    let len = f.push_const_i32(b, 8);
    let stok = f.mint_inbounds(arr, i, len);
    let _ = f.build_store(b, arr, i, v, stok);
    let loaded = f.build_checked_load(b, arr, i, len, IrType::I32);
    f.set_terminator(b, Terminator::Return { value: Some(loaded) });
    f
}

pub(super) fn slot_stride_shift() -> u8 {
    u8::try_from(crate::value::ObjHeader::SLOT_STRIDE.trailing_zeros())
        .expect("SLOT_STRIDE shift fits in u8")
}

#[test]
fn index_forwarding_loads_base_and_slots_once_across_adjacent_same_base_loads() {
    let code = emit_code(&two_loads_same_base_diff_index());

    let mut base_needle = Vec::new();
    emit_load_x(&mut base_needle, 9, 8).unwrap(); // ldr x9, [sp, #imm]
    assert_eq!(
        count_words(&code, le_word(&base_needle), LDST_RT_RN_MASK),
        1,
        "the array base (x9) must be loaded from its slot exactly once"
    );

    let mut slots_needle = Vec::new();
    emit_load_x_base(&mut slots_needle, 12, 9, 8).unwrap(); // ldr x12, [x9, #imm]
    assert_eq!(
        count_words(&code, le_word(&slots_needle), LDST_RT_RN_MASK),
        1,
        "the slots base (x12) must be derived from x9 exactly once"
    );

    // Distinct indices => the element address (x13) is recomputed per load.
    let mut add_needle = Vec::new();
    emit_add_x_shifted(&mut add_needle, 13, 12, 10, slot_stride_shift());
    assert_eq!(
        count_words(&code, le_word(&add_needle), 0xFFFF_FFFF),
        2,
        "distinct indices must recompute the element address twice"
    );
}

#[test]
fn index_forwarding_reuses_the_element_address_for_same_index_store_then_load() {
    let code = emit_code(&store_then_load_same_index());
    let mut add_needle = Vec::new();
    emit_add_x_shifted(&mut add_needle, 13, 12, 10, slot_stride_shift());
    assert_eq!(
        count_words(&code, le_word(&add_needle), 0xFFFF_FFFF),
        1,
        "a same base+index store->load must compute the element address once"
    );
}

#[test]
fn fail_closed_guard_count_is_invariant_under_forwarding() {
    // (a) Overflow guards: the forwarding and defeating chains carry the SAME
    //     two overflow-guarded ops => the SAME number of bail branches.
    assert_eq!(
        count_guard_branches(&emit_code(&arith_chain(true))),
        count_guard_branches(&emit_code(&arith_chain(false))),
        "overflow guard count must not change when operands are forwarded"
    );

    // (b) Load bounds+tag guards: two same-base loads (forwarding active) vs
    //     two different-base loads (forwarding inactive). Both have two loads
    //     => the identical 2 bounds + 2 tag guards.
    let mut diff_base = IrFunction::new();
    {
        let b = diff_base.entry();
        let arr0 = diff_base.add_block_param(b, IrType::Val);
        let arr1 = diff_base.add_block_param(b, IrType::Val);
        let i = diff_base.add_block_param(b, IrType::I32);
        let j = diff_base.add_block_param(b, IrType::I32);
        let len = diff_base.push_const_i32(b, 8);
        let l0 = diff_base.build_checked_load(b, arr0, i, len, IrType::I32);
        let l1 = diff_base.build_checked_load(b, arr1, j, len, IrType::I32);
        let sum = diff_base.push_inst(b, PushableOp::AddI32, vec![l0, l1], IrType::I32);
        diff_base.set_terminator(b, Terminator::Return { value: Some(sum) });
    }
    assert_eq!(
        count_guard_branches(&emit_code(&two_loads_same_base_diff_index())),
        count_guard_branches(&emit_code(&diff_base)),
        "load bounds+tag guard count must not change when base/slots are forwarded"
    );

    // (c) Store+Load guards: a same-index store->load (element address reused)
    //     vs a structurally matched pair over different bases (no reuse).
    let mut diff = IrFunction::new();
    {
        let b = diff.entry();
        let arr0 = diff.add_block_param(b, IrType::Val);
        let arr1 = diff.add_block_param(b, IrType::Val);
        let i = diff.add_block_param(b, IrType::I32);
        let v = diff.add_block_param(b, IrType::I32);
        let len = diff.push_const_i32(b, 8);
        let stok = diff.mint_inbounds(arr0, i, len);
        let _ = diff.build_store(b, arr0, i, v, stok);
        let loaded = diff.build_checked_load(b, arr1, i, len, IrType::I32);
        diff.set_terminator(b, Terminator::Return { value: Some(loaded) });
    }
    assert_eq!(
        count_guard_branches(&emit_code(&store_then_load_same_index())),
        count_guard_branches(&emit_code(&diff)),
        "store+load guard count must not change when the element address is reused"
    );
}

#[test]
fn negative_zero_f64_survives_array_store_then_load_bit_exactly() {
    // arr = Alloc(1); arr[0] = -0.0; l = arr[0]; return (1.0 / l) < 0.0.
    // CmpEqF64 treats -0 == +0, so the sign bit is probed via division:
    // 1/(-0) is -Infinity (< 0) whereas 1/(+0) is +Infinity. A `true` result
    // proves the f64 element lane (STR/LDR Dt payload) preserved the sign of
    // zero through the backing-store round-trip — the D1 -0.0 parity mandate.
    let mut f = IrFunction::new();
    let b = f.entry();
    let count = f.push_const_i32(b, 1);
    let arr = f.push_inst(b, PushableOp::Alloc, vec![count], IrType::Val);
    let idx = f.push_const_i32(b, 0);
    let neg_zero = f.push_const_f64(b, -0.0);
    let len = f.push_const_i32(b, 1);
    let stok = f.mint_inbounds(arr, idx, len);
    let _ = f.build_store(b, arr, idx, neg_zero, stok);
    let loaded = f.build_checked_load(b, arr, idx, len, IrType::F64);
    let one = f.push_const_f64(b, 1.0);
    let quot = f.push_inst(b, PushableOp::DivF64, vec![one, loaded], IrType::F64);
    let zero = f.push_const_f64(b, 0.0);
    let is_neg = f.push_inst(b, PushableOp::CmpLtF64, vec![quot, zero], IrType::Bool);
    f.set_terminator(b, Terminator::Return { value: Some(is_neg) });

    let raw = call_unit_u64(&f);
    assert_eq!(raw & BAIL_SENTINEL, 0, "in-bounds f64 store/load must not bail");
    assert_eq!(
        raw & 1,
        1,
        "1/arr[0] must be -Infinity (< 0): the array store/load preserved -0.0's sign bit"
    );
}

// ======================================================================
// CHALLENGER_M3 adversarial suite (empirical, run under qemu). These are
// NEW tests written to hunt for divergence between the aarch64 Tier-1 CNP
// backend and expected JS/interpreter semantics after the R3 opt + Phase-2
// CallDirect landing. Naming prefix `chal_` so they can be run targeted.
// ======================================================================

/// The 16-byte `NativeRet` composite returned in x0 (`status`) and x1 (`fp`).
/// Lets a test read the RAW f64 return bits (x1) for bit-exact assertions,
/// not just an in-IR comparison.
#[repr(C)]
pub(super) struct RawRet {
    pub(super) status: u64,
    pub(super) fp: u64,
}

/// Calls a `() -> NativeRet` unit and returns BOTH eightbytes so a caller can
/// inspect the bail sentinel (x0 bit 63) and the exact f64 payload bits (x1).
pub(super) fn call_unit_rawret(func: &IrFunction) -> RawRet {
    let (_alloc, handle, cpt) = publish_and_get(func);
    let code = cpt.lock().get_code_ptr(handle).expect("resolve handle");
    // SAFETY: live RX entry of a `() -> NativeRet` AAPCS64 fn returning the
    // 16-byte {status:x0, fp:x1} composite; `_alloc` keeps RX alive.
    let f: extern "C" fn() -> RawRet = unsafe { std::mem::transmute(code) };
    f()
}

/// Builds a unit that returns the f64 constant `v` unchanged (no call). Used
/// as the CONTROL for the call-round-trip test: whatever bits the const path
/// produces, the CallDirect must preserve bit-for-bit.
pub(super) fn unit_returns_const_f64(v: f64) -> IrFunction {
    let mut f = IrFunction::new();
    let b = f.entry();
    let c = f.push_const_f64(b, v);
    f.set_terminator(b, Terminator::Return { value: Some(c) });
    f
}

#[test]
fn chal_call_direct_f64_special_values_are_bit_exact() {
    // callee id(x: f64) = x. For a battery of adversarial doubles the value
    // that comes back through the CallDirect (NativeRet.fp in x1) must be
    // bit-identical to the CONTROL (the same const with NO call): the flat-
    // integer ABI marshals f64 as raw 64-bit bits through GP regs, so no
    // canonicalization (NaN payload, -0 sign, subnormal) may creep in ACROSS
    // the call. Using control-vs-called isolates the call from const codegen.
    let mut id = IrFunction::new();
    let ib = id.entry();
    let p = id.add_block_param(ib, IrType::F64);
    id.set_terminator(ib, Terminator::Return { value: Some(p) });
    let (_callee_alloc, callee_addr, _callee_cpt) = publish_callee_addr(&id);
    assert_ne!(callee_addr, 0);
    let callee_id = CalleeId(0x9E60_0001);

    let specials: [u64; 12] = [
        0.0f64.to_bits(),
        (-0.0f64).to_bits(),
        f64::INFINITY.to_bits(),
        f64::NEG_INFINITY.to_bits(),
        f64::NAN.to_bits(),
        0x7FF8_0000_DEAD_BEEF, // quiet NaN with a payload
        0xFFF8_0000_0000_0001, // NaN, sign bit set, payload
        1.0f64.to_bits(),
        (-1.0f64).to_bits(),
        f64::MIN_POSITIVE.to_bits(), // smallest normal
        0x0000_0000_0000_0001,       // smallest positive subnormal
        0x800F_FFFF_FFFF_FFFF,       // largest-magnitude negative subnormal
    ];
    for bits in specials {
        let v = f64::from_bits(bits);

        // CONTROL: return the const directly (no call).
        let control = call_unit_rawret(&unit_returns_const_f64(v));
        assert_eq!(
            control.status & BAIL_SENTINEL,
            0,
            "control const (bits={bits:#018x}) must not bail"
        );

        // CALLED: return id(const) through a cross-unit CallDirect.
        let mut c = IrFunction::new();
        c.set_callee_entry_addr(callee_id, callee_addr);
        let b = c.entry();
        let arg = c.push_const_f64(b, v);
        let sig = CalleeSig { params: Box::new([IrType::F64]), ret: IrType::F64 };
        let ret = c
            .build_call_direct(b, CalleeRef::Direct { callee_id, sig }, &[arg])
            .expect("build f64 id call");
        c.set_terminator(b, Terminator::Return { value: Some(ret) });
        let called = call_unit_rawret(&c);

        assert_eq!(called.status & BAIL_SENTINEL, 0, "id(bits={bits:#018x}) must not bail");
        assert_eq!(
            called.fp, control.fp,
            "CallDirect must round-trip f64 bits exactly (in {:#018x}, control {:#018x}, called {:#018x})",
            bits, control.fp, called.fp
        );
    }
}

#[test]
fn chal_call_direct_multi_f64_args_position_sensitive() {
    // callee combo(a,b,c) = (a - b) * c. Chosen because EVERY permutation of
    // the three f64 args yields a DISTINCT result, so a mis-marshaled arg
    // register (x0/x1/x2 swapped) is caught. Verifies raw f64 return bits.
    let mut g = IrFunction::new();
    let gb = g.entry();
    let a = g.add_block_param(gb, IrType::F64);
    let b = g.add_block_param(gb, IrType::F64);
    let cc = g.add_block_param(gb, IrType::F64);
    let diff = g.push_inst(gb, PushableOp::SubF64, vec![a, b], IrType::F64);
    let prod = g.push_inst(gb, PushableOp::MulF64, vec![diff, cc], IrType::F64);
    g.set_terminator(gb, Terminator::Return { value: Some(prod) });
    let (_callee_alloc, callee_addr, _callee_cpt) = publish_callee_addr(&g);
    assert_ne!(callee_addr, 0);
    let callee_id = CalleeId(0x9E60_0002);

    // (10 - 3) * 5 = 35 ; swaps give -35 / 15 / 20 — all distinct.
    for (av, bv, cv) in
        [(10.0f64, 3.0f64, 5.0f64), (3.0, 10.0, 5.0), (10.0, 5.0, 3.0), (5.0, 3.0, 10.0)]
    {
        let want = (av - bv) * cv;
        let mut caller = IrFunction::new();
        caller.set_callee_entry_addr(callee_id, callee_addr);
        let cb = caller.entry();
        let ca = caller.push_const_f64(cb, av);
        let cbv = caller.push_const_f64(cb, bv);
        let ccv = caller.push_const_f64(cb, cv);
        let sig = CalleeSig {
            params: Box::new([IrType::F64, IrType::F64, IrType::F64]),
            ret: IrType::F64,
        };
        let r = caller
            .build_call_direct(cb, CalleeRef::Direct { callee_id, sig }, &[ca, cbv, ccv])
            .expect("build 3-f64 call");
        caller.set_terminator(cb, Terminator::Return { value: Some(r) });
        let got = call_unit_rawret(&caller);
        assert_eq!(got.status & BAIL_SENTINEL, 0, "combo must not bail");
        assert_eq!(
            got.fp,
            want.to_bits(),
            "combo({av},{bv},{cv}) = {want} bit-exact (got {:#018x})",
            got.fp
        );
    }
}

#[test]
fn chal_call_direct_mixed_i32_f64_args_flat_abi() {
    // callee mixed(i:i32, x:f64, j:i32) = ((i + j) as f64) + x. Under the flat
    // integer ABI each arg — regardless of type — consumes the next GP reg
    // (i->x0, x-bits->x1, j->x2). A per-type register-bank assumption (SSE for
    // f64) would put x in the wrong place and give a wrong result.
    let mut g = IrFunction::new();
    let gb = g.entry();
    let i = g.add_block_param(gb, IrType::I32);
    let x = g.add_block_param(gb, IrType::F64);
    let j = g.add_block_param(gb, IrType::I32);
    let s = g.push_inst(gb, PushableOp::AddI32, vec![i, j], IrType::I32);
    let sf = g.push_unary(gb, PushableOp::I32ToF64, s, IrType::F64);
    let r = g.push_inst(gb, PushableOp::AddF64, vec![sf, x], IrType::F64);
    g.set_terminator(gb, Terminator::Return { value: Some(r) });
    let (_callee_alloc, callee_addr, _callee_cpt) = publish_callee_addr(&g);
    assert_ne!(callee_addr, 0);
    let callee_id = CalleeId(0x9E60_0003);

    for (iv, xv, jv) in [(3i32, 1.5f64, 4i32), (-2, 0.25, 10), (100, -7.5, -50)] {
        let want = ((iv + jv) as f64) + xv;
        let mut caller = IrFunction::new();
        caller.set_callee_entry_addr(callee_id, callee_addr);
        let cb = caller.entry();
        let ai = caller.push_const_i32(cb, iv);
        let ax = caller.push_const_f64(cb, xv);
        let aj = caller.push_const_i32(cb, jv);
        let sig = CalleeSig {
            params: Box::new([IrType::I32, IrType::F64, IrType::I32]),
            ret: IrType::F64,
        };
        let rr = caller
            .build_call_direct(cb, CalleeRef::Direct { callee_id, sig }, &[ai, ax, aj])
            .expect("build mixed call");
        caller.set_terminator(cb, Terminator::Return { value: Some(rr) });
        let got = call_unit_rawret(&caller);
        assert_eq!(got.status & BAIL_SENTINEL, 0, "mixed must not bail");
        assert_eq!(
            got.fp,
            want.to_bits(),
            "mixed({iv},{xv},{jv}) = {want} bit-exact (got {:#018x})",
            got.fp
        );
    }
}

/// Builds a cross-unit callee `g(i:i32)` that allocates arr[3], stores 7 at
/// index 0, and returns `arr[i]` with a runtime-checked load (bounds + tag
/// guards). In-bounds populated -> value; OOB or uninit-tag -> bail.
pub(super) fn build_guarded_leaf_callee() -> IrFunction {
    let mut g = IrFunction::new();
    let gb = g.entry();
    let i = g.add_block_param(gb, IrType::I32);
    let count = g.push_const_i32(gb, 3);
    let arr = g.push_inst(gb, PushableOp::Alloc, vec![count], IrType::Val);
    let zero = g.push_const_i32(gb, 0);
    let seven = g.push_const_i32(gb, 7);
    let len = g.push_const_i32(gb, 3);
    let stok = g.mint_inbounds(arr, zero, len);
    let _ = g.build_store(gb, arr, zero, seven, stok);
    let elem = g.build_checked_load(gb, arr, i, len, IrType::I32);
    g.set_terminator(gb, Terminator::Return { value: Some(elem) });
    g
}

#[test]
fn chal_call_direct_callee_bail_propagates_through_caller() {
    // The callee bails (returns BAIL_SENTINEL) on an OOB index and on an
    // uninitialized-element tag mismatch. The caller h(i) = g(i) + 1000
    // CONSUMES the callee result with post-call arithmetic, so it must
    // PROPAGATE a callee bail (TST x0,#1<<63 + B.NE -> shared trampoline)
    // BEFORE the AddI32 ever runs. A pure-passthrough caller (h(i) = g(i))
    // would return x0 verbatim and hide a missing propagation; the +1000
    // makes the fail-OPEN observable: without the bail branch, AddI32 reads
    // the low 32 bits (dropping bit 63) and returns a garbage native value
    // instead of the fail-closed sentinel — the exact fail-closed invariant
    // the mission targets.
    let g = build_guarded_leaf_callee();
    let (_callee_alloc, callee_addr, _callee_cpt) = publish_callee_addr(&g);
    assert_ne!(callee_addr, 0);
    let callee_id = CalleeId(0x9E60_0004);

    let mut h = IrFunction::new();
    h.set_callee_entry_addr(callee_id, callee_addr);
    let hb = h.entry();
    let i = h.add_block_param(hb, IrType::I32);
    let sig = CalleeSig { params: Box::new([IrType::I32]), ret: IrType::I32 };
    let r = h
        .build_call_direct(hb, CalleeRef::Direct { callee_id, sig }, &[i])
        .expect("build caller call");
    // Post-call arithmetic CONSUMES the callee result: if the caller fails to
    // propagate a callee bail, AddI32 reads the low 32 bits of the sentinel
    // (dropping bit 63) and the bail is silently lost (fail-open).
    let k = h.push_const_i32(hb, 1000);
    let s = h.push_inst(hb, PushableOp::AddI32, vec![r, k], IrType::I32);
    h.set_terminator(hb, Terminator::Return { value: Some(s) });

    // i=0: in-bounds, populated i32 -> g(0)=7 -> s=1007, no bail.
    let ok = call_i32_arg_raw(&h, 0);
    assert_eq!(ok & BAIL_SENTINEL, 0, "h(0) must not bail");
    assert_eq!(ok as u32 as i32, 1007, "h(0) = g(0) + 1000 = 7 + 1000");
    // i=3: OOB in the callee -> callee bails -> caller MUST propagate the bail.
    let oob = call_i32_arg_raw(&h, 3);
    assert_eq!(
        oob & BAIL_SENTINEL,
        BAIL_SENTINEL,
        "h(3): callee OOB bail must propagate through the caller"
    );
    // i=2: uninitialized element (tag mismatch) in the callee -> bail propagates.
    let tag = call_i32_arg_raw(&h, 2);
    assert_eq!(
        tag & BAIL_SENTINEL,
        BAIL_SENTINEL,
        "h(2): callee tag-mismatch bail must propagate through the caller"
    );
    // i=-1: negative (huge unsigned) -> callee unsigned bounds bail propagates.
    let neg = call_i32_arg_raw(&h, -1);
    assert_eq!(
        neg & BAIL_SENTINEL,
        BAIL_SENTINEL,
        "h(-1): callee negative-index bail must propagate through the caller"
    );
}

#[test]
fn chal_call_direct_invalidates_i32_regcache_no_stale_forwarding() {
    // f(x) = { t = x + x; r = konst(x); u = t + r; return u }  where konst
    // always returns 7. Correct: u = 2x + 7. If the reg-cache were NOT
    // invalidated across the call, `u`'s op0 (t) would be wrongly forwarded
    // from w0 — which now holds the call's result (7) — giving 7 + 7 = 14 for
    // x=5 instead of 17. `u` depends on `r` so the call cannot be elided.
    let mut konst = IrFunction::new();
    let kb = konst.entry();
    let _ka = konst.add_block_param(kb, IrType::I32); // arg ignored
    let k7 = konst.push_const_i32(kb, 7);
    konst.set_terminator(kb, Terminator::Return { value: Some(k7) });
    let (_callee_alloc, callee_addr, _callee_cpt) = publish_callee_addr(&konst);
    assert_ne!(callee_addr, 0);
    let callee_id = CalleeId(0x9E60_0005);

    let mut f = IrFunction::new();
    f.set_callee_entry_addr(callee_id, callee_addr);
    let b = f.entry();
    let x = f.add_block_param(b, IrType::I32);
    let t = f.push_inst(b, PushableOp::AddI32, vec![x, x], IrType::I32);
    let sig = CalleeSig { params: Box::new([IrType::I32]), ret: IrType::I32 };
    let r = f
        .build_call_direct(b, CalleeRef::Direct { callee_id, sig }, &[x])
        .expect("build konst call");
    let u = f.push_inst(b, PushableOp::AddI32, vec![t, r], IrType::I32);
    f.set_terminator(b, Terminator::Return { value: Some(u) });

    for x_in in [5i32, 0, -3, 100] {
        let raw = call_i32_arg_raw(&f, x_in);
        assert_eq!(raw & BAIL_SENTINEL, 0, "f({x_in}) must not bail");
        assert_eq!(
            raw as u32 as i32,
            2 * x_in + 7,
            "f({x_in}) = 2x+7: the i32 reg-cache must be invalidated across the call"
        );
    }
}

#[test]
fn chal_call_direct_invalidates_f64_regcache_no_stale_forwarding() {
    // f() = { t = xf + xf; r = konst_f(xf); u = t + r; return u }, xf=5.0,
    // konst_f -> 7.0. Correct u = 17.0. A non-invalidated d0 cache would
    // forward `t` from d0 (now the call result 7.0) -> 14.0.
    let mut konst = IrFunction::new();
    let kb = konst.entry();
    let _ka = konst.add_block_param(kb, IrType::F64);
    let k7 = konst.push_const_f64(kb, 7.0);
    konst.set_terminator(kb, Terminator::Return { value: Some(k7) });
    let (_callee_alloc, callee_addr, _callee_cpt) = publish_callee_addr(&konst);
    assert_ne!(callee_addr, 0);
    let callee_id = CalleeId(0x9E60_0006);

    let mut f = IrFunction::new();
    f.set_callee_entry_addr(callee_id, callee_addr);
    let b = f.entry();
    let xf = f.push_const_f64(b, 5.0);
    let t = f.push_inst(b, PushableOp::AddF64, vec![xf, xf], IrType::F64);
    let sig = CalleeSig { params: Box::new([IrType::F64]), ret: IrType::F64 };
    let r = f
        .build_call_direct(b, CalleeRef::Direct { callee_id, sig }, &[xf])
        .expect("build konst_f call");
    let u = f.push_inst(b, PushableOp::AddF64, vec![t, r], IrType::F64);
    f.set_terminator(b, Terminator::Return { value: Some(u) });

    let got = call_unit_rawret(&f);
    assert_eq!(got.status & BAIL_SENTINEL, 0, "f() must not bail");
    assert_eq!(
        got.fp,
        17.0f64.to_bits(),
        "f() = 2*5+7 = 17.0: the f64 (d0) reg-cache must be invalidated across the call (got {:#018x})",
        got.fp
    );
}

#[test]
fn chal_index_forwarding_adjacent_elements_are_exact() {
    // arr = Alloc(2); arr[0]=111; arr[1]=222. Read both back. Index-forwarding
    // reuses base(x9)/slots(x12) across the same-base accesses; the element
    // address (x13) MUST be recomputed per distinct index. A stale x13 would
    // alias arr[1] onto arr[0] (or vice versa). Verify each element and an
    // order-sensitive combination.
    fn build(ret_expr: u8) -> IrFunction {
        // ret_expr: 0 -> arr[0], 1 -> arr[1], 2 -> arr[0]-arr[1],
        //           3 -> arr[0]*1000 + arr[1].
        let mut f = IrFunction::new();
        let b = f.entry();
        let count = f.push_const_i32(b, 2);
        let arr = f.push_inst(b, PushableOp::Alloc, vec![count], IrType::Val);
        let i0 = f.push_const_i32(b, 0);
        let i1 = f.push_const_i32(b, 1);
        let v0 = f.push_const_i32(b, 111);
        let v1 = f.push_const_i32(b, 222);
        let len = f.push_const_i32(b, 2);
        let s0 = f.mint_inbounds(arr, i0, len);
        let _ = f.build_store(b, arr, i0, v0, s0);
        let s1 = f.mint_inbounds(arr, i1, len);
        let _ = f.build_store(b, arr, i1, v1, s1);
        let l0 = f.build_checked_load(b, arr, i0, len, IrType::I32);
        let l1 = f.build_checked_load(b, arr, i1, len, IrType::I32);
        let ret = match ret_expr {
            0 => l0,
            1 => l1,
            2 => f.push_inst(b, PushableOp::SubI32, vec![l0, l1], IrType::I32),
            _ => {
                let k = f.push_const_i32(b, 1000);
                let m = f.push_inst(b, PushableOp::MulI32, vec![l0, k], IrType::I32);
                f.push_inst(b, PushableOp::AddI32, vec![m, l1], IrType::I32)
            }
        };
        f.set_terminator(b, Terminator::Return { value: Some(ret) });
        f
    }
    for (expr, want) in [(0u8, 111i32), (1, 222), (2, 111 - 222), (3, 111 * 1000 + 222)] {
        let raw = call_unit_u64(&build(expr));
        assert_eq!(raw & BAIL_SENTINEL, 0, "adjacent-elem expr {expr} must not bail");
        assert_eq!(
            raw as u32 as i32, want,
            "index-forwarding must keep adjacent element values exact (expr {expr})"
        );
    }
}

#[test]
fn chal_oob_store_routes_to_bail() {
    // entry(i:i32 [guarded]) { arr = Alloc(2); arr[i] = 9; return 1 }.
    // A store at a runtime OOB index must bail BEFORE writing (check-before-
    // mutate); a store-elision/index-forwarding opt must never skip that guard.
    let mut f = IrFunction::new();
    let b = f.entry();
    let i = f.add_block_param(b, IrType::I32);
    f.add_entry_guard(i, IrType::I32);
    let count = f.push_const_i32(b, 2);
    let arr = f.push_inst(b, PushableOp::Alloc, vec![count], IrType::Val);
    let nine = f.push_const_i32(b, 9);
    let len = f.push_const_i32(b, 2);
    let _ = f.build_checked_store(b, arr, i, nine, len);
    let one = f.push_const_i32(b, 1);
    f.set_terminator(b, Terminator::Return { value: Some(one) });

    let ok = call_boxed_1(&f, &JitValue::i32(0));
    assert_eq!(ok & BAIL_SENTINEL, 0, "in-bounds store must not bail");
    assert_eq!(ok as u32 as i32, 1, "in-bounds store path returns 1");
    for bad in [2i32, 5, -1] {
        let r = call_boxed_1(&f, &JitValue::i32(bad));
        assert_eq!(
            r & BAIL_SENTINEL,
            BAIL_SENTINEL,
            "OOB store at index {bad} must route to bail (JS OOB is not a trap)"
        );
    }
}

#[test]
fn chal_forwarded_load_still_bounds_and_tag_checks() {
    // entry(i:i32 [guarded]) { arr = Alloc(4); arr[0]=7; arr[1]=8; return arr[i] }.
    // The two in-bounds stores make base(x9)/slots(x12) resident (forwarding
    // ACTIVE), yet the subsequent arr[i] load MUST still emit its own bounds
    // AND tag guard for the runtime index. Forwarding base/slots must not skip
    // the per-load guard.
    let mut f = IrFunction::new();
    let b = f.entry();
    let i = f.add_block_param(b, IrType::I32);
    f.add_entry_guard(i, IrType::I32);
    let count = f.push_const_i32(b, 4);
    let arr = f.push_inst(b, PushableOp::Alloc, vec![count], IrType::Val);
    let i0 = f.push_const_i32(b, 0);
    let i1 = f.push_const_i32(b, 1);
    let v7 = f.push_const_i32(b, 7);
    let v8 = f.push_const_i32(b, 8);
    let len = f.push_const_i32(b, 4);
    let s0 = f.mint_inbounds(arr, i0, len);
    let _ = f.build_store(b, arr, i0, v7, s0);
    let s1 = f.mint_inbounds(arr, i1, len);
    let _ = f.build_store(b, arr, i1, v8, s1);
    let elem = f.build_checked_load(b, arr, i, len, IrType::I32);
    f.set_terminator(b, Terminator::Return { value: Some(elem) });

    assert_eq!(call_boxed_1(&f, &JitValue::i32(0)) as u32 as i32, 7, "arr[0]=7");
    assert_eq!(call_boxed_1(&f, &JitValue::i32(1)) as u32 as i32, 8, "arr[1]=8");
    // index 2,3 are in-bounds but uninitialized -> tag guard must still bail.
    assert_eq!(
        call_boxed_1(&f, &JitValue::i32(2)) & BAIL_SENTINEL,
        BAIL_SENTINEL,
        "in-bounds-but-uninit arr[2]: tag guard must still fire under forwarding"
    );
    // index 4,-1 are OOB -> bounds guard must still bail under forwarding.
    assert_eq!(
        call_boxed_1(&f, &JitValue::i32(4)) & BAIL_SENTINEL,
        BAIL_SENTINEL,
        "OOB arr[4]: bounds guard must still fire under forwarding"
    );
    assert_eq!(
        call_boxed_1(&f, &JitValue::i32(-1)) & BAIL_SENTINEL,
        BAIL_SENTINEL,
        "negative arr[-1]: unsigned bounds guard must still fire under forwarding"
    );
}

#[test]
fn chal_constant_oob_load_and_store_route_to_bail() {
    // On the Tier-1 CNP aarch64 lane (no SMT feature) a COMPILE-TIME-CONSTANT
    // OOB index must STILL emit the runtime bounds check and bail — there is no
    // discharged proof to elide it. This is the aarch64 analog of the M2
    // constant-OOB fail-closed invariant.
    // (a) constant OOB load: arr = Alloc(2); arr[0]=5; return arr[5].
    let mut ld = IrFunction::new();
    let b = ld.entry();
    let count = ld.push_const_i32(b, 2);
    let arr = ld.push_inst(b, PushableOp::Alloc, vec![count], IrType::Val);
    let i0 = ld.push_const_i32(b, 0);
    let five = ld.push_const_i32(b, 5);
    let len = ld.push_const_i32(b, 2);
    let s0 = ld.mint_inbounds(arr, i0, len);
    let _ = ld.build_store(b, arr, i0, five, s0);
    let bad_idx = ld.push_const_i32(b, 5);
    let elem = ld.build_checked_load(b, arr, bad_idx, len, IrType::I32);
    ld.set_terminator(b, Terminator::Return { value: Some(elem) });
    let raw = call_unit_u64(&ld);
    assert_eq!(
        raw & BAIL_SENTINEL,
        BAIL_SENTINEL,
        "constant OOB load arr[5] (len 2) must fail closed to bail"
    );

    // (b) constant OOB store: arr = Alloc(2); arr[5] = 9; return 1.
    let mut st = IrFunction::new();
    let b2 = st.entry();
    let count2 = st.push_const_i32(b2, 2);
    let arr2 = st.push_inst(b2, PushableOp::Alloc, vec![count2], IrType::Val);
    let bad2 = st.push_const_i32(b2, 5);
    let nine = st.push_const_i32(b2, 9);
    let len2 = st.push_const_i32(b2, 2);
    let _ = st.build_checked_store(b2, arr2, bad2, nine, len2);
    let one = st.push_const_i32(b2, 1);
    st.set_terminator(b2, Terminator::Return { value: Some(one) });
    let raw2 = call_unit_u64(&st);
    assert_eq!(
        raw2 & BAIL_SENTINEL,
        BAIL_SENTINEL,
        "constant OOB store arr[5]=9 (len 2) must fail closed to bail"
    );
}

#[test]
fn chal_call_direct_deep_self_recursion_banks_lr_per_frame() {
    // f(n) = n<=0 ? 0 : n + f(n-1) = n(n+1)/2. Deep recursion stresses per-frame
    // LR banking (each frame banks x30 in its own 16-byte call area) and stack
    // depth. A single mis-banked LR corrupts the return chain.
    let callee_id = CalleeId(0xD33D_0001);
    let mut f = IrFunction::new();
    f.set_self_callee_id(callee_id);
    let entry = f.entry();
    let n = f.add_block_param(entry, IrType::I32);
    let base = f.add_block();
    let rec = f.add_block();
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
    let z = f.push_const_i32(base, 0);
    f.set_terminator(base, Terminator::Return { value: Some(z) });
    let one = f.push_const_i32(rec, 1);
    let t = f.push_inst(rec, PushableOp::SubI32, vec![n, one], IrType::I32);
    let sig = CalleeSig { params: Box::new([IrType::I32]), ret: IrType::I32 };
    let r = f
        .build_call_direct(rec, CalleeRef::Direct { callee_id, sig }, &[t])
        .expect("build self-call");
    let s = f.push_inst(rec, PushableOp::AddI32, vec![n, r], IrType::I32);
    f.set_terminator(rec, Terminator::Return { value: Some(s) });

    for n_in in [100i32, 1000, 3000] {
        let want = (n_in as i64 * (n_in as i64 + 1) / 2) as i32;
        let raw = call_i32_arg_raw(&f, n_in);
        assert_eq!(raw & BAIL_SENTINEL, 0, "f({n_in}) must not bail");
        assert_eq!(raw as u32 as i32, want, "deep recursion f({n_in}) = n(n+1)/2");
    }
}

#[test]
fn chal_call_direct_eight_args_marshal_all_arg_regs() {
    // callee sum8(a..h) = a+b+c+d+e+f+g+h exercises the FULL AAPCS64 integer
    // arg-reg file x0..x7. Boundary case (exactly ARG_REGS.len() == 8).
    let mut g = IrFunction::new();
    let gb = g.entry();
    let mut ps = Vec::new();
    for _ in 0..8 {
        ps.push(g.add_block_param(gb, IrType::I32));
    }
    let mut acc = ps[0];
    for &p in &ps[1..] {
        acc = g.push_inst(gb, PushableOp::AddI32, vec![acc, p], IrType::I32);
    }
    g.set_terminator(gb, Terminator::Return { value: Some(acc) });
    let (_callee_alloc, callee_addr, _callee_cpt) = publish_callee_addr(&g);
    assert_ne!(callee_addr, 0);
    let callee_id = CalleeId(0x9E60_0008);

    let mut caller = IrFunction::new();
    caller.set_callee_entry_addr(callee_id, callee_addr);
    let cb = caller.entry();
    let mut args = Vec::new();
    for v in 1..=8 {
        args.push(caller.push_const_i32(cb, v));
    }
    let sig = CalleeSig { params: Box::new([IrType::I32; 8]), ret: IrType::I32 };
    let r = caller
        .build_call_direct(cb, CalleeRef::Direct { callee_id, sig }, &args)
        .expect("build 8-arg call");
    caller.set_terminator(cb, Terminator::Return { value: Some(r) });
    let raw = call_unit_u64(&caller);
    assert_eq!(raw & BAIL_SENTINEL, 0, "8-arg call must not bail");
    assert_eq!(raw as u32 as i32, 36, "sum8(1..8) = 36 (all of x0..x7 marshaled)");
}

#[test]
fn chal_call_direct_more_than_eight_args_fails_closed() {
    // A 9-arg CallDirect exceeds the 8 AAPCS64 integer arg regs. The backend
    // MUST fail closed (Err -> native() None -> interpreter), NOT silently drop
    // the 9th arg and emit a wrong-result native call. The caller itself has NO
    // entry params so the prologue is fine — this isolates the CallDirect arg
    // marshaling check. A non-zero dummy callee address avoids the address-
    // resolution error firing first.
    let mut caller = IrFunction::new();
    caller.set_callee_entry_addr(CalleeId(0x9E60_0009), 0x1000);
    let cb = caller.entry();
    let mut args = Vec::new();
    for v in 0..9 {
        args.push(caller.push_const_i32(cb, v));
    }
    let sig = CalleeSig { params: Box::new([IrType::I32; 9]), ret: IrType::I32 };
    let r = caller
        .build_call_direct(cb, CalleeRef::Direct { callee_id: CalleeId(0x9E60_0009), sig }, &args)
        .expect("build 9-arg call node");
    caller.set_terminator(cb, Terminator::Return { value: Some(r) });
    let res = Aarch64CnpBackend::new().emit(&caller);
    assert!(res.is_err(), "a 9-arg CallDirect must fail closed (Err), not silently drop an arg");
}
