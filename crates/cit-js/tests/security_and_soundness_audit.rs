//! Gate R Security, Memory-Safety, and Semantic Parity Regression Suite for `cit-js`.
//!
//! Covers Tier-1 Copy-and-Patch and Tier-2 Cranelift soundness across:
//! - `GetField`/`SetField` `ValueTag` enforcement & monotonic `ShapeRegistry` slot types (`addrof`/`fakeobj` prevention)
//! - `ShapeRegistry` structural interning (`\0` / `"obj:empty"` / `"__str__"` collision prevention)
//! - Loop BCE derived induction variable & 32-bit wrapping `PreHeaderBoundsGuard` overflow prevention
//! - Verifier 20-pass non-convergence fail-closed widening & `Uint8Array` unsigned load range soundness
//! - Container escape tracking (`sra` / `sra_phi`) & conditional initialization provenance (`sra_provenance`)
//! - LICM `do-while` / `break` exit writebacks & `MulI32Ovf` strength-reduction overflow safety
//! - CSE `-0.0` IEEE-754 identity, `StoreRaw` byte clamping, polymorphic PIC invalidation, & `(x >>> 0) | 0` sign
//! - Recursive return-type prediction & wrapping `| 0` division/multiplication semantics
//! - Tier-1 CNP dynamic `Alloc` `R11` encoding, cross-thread `NurseryState` resolution, & negative `Alloc` count guards

extern crate cit_js as boajit;

use boajit::differential::run_interpreter;
use boajit::jit::tiering::TieringRuntime;
use std::sync::Arc;

fn assert_tiers_match_interpreter(label: &str, src: &str) {
    let expected = run_interpreter(src);

    // Tier-1 Copy-and-Patch (threshold 1, never tier-up to Tier-2)
    let rt_t1 = TieringRuntime::new(1, 1_000);
    let _ = rt_t1.run(src);
    let (res_t1, _, _) = rt_t1.run(src);
    assert!(
        res_t1.equiv(&expected),
        "[{label}] Tier-1 CNP diverged: got {res_t1:?}, expected {expected:?}"
    );

    // Tier-2 Cranelift (threshold 1 -> Tier-1, threshold 2 -> Tier-2)
    let rt_t2 = TieringRuntime::new(1, 2);
    let _ = rt_t2.run(src);
    let _ = rt_t2.run(src);
    let (res_t2, _, _) = rt_t2.run(src);
    assert!(
        res_t2.equiv(&expected),
        "[{label}] Tier-2 Cranelift diverged: got {res_t2:?}, expected {expected:?}"
    );
}

#[test]
fn get_field_blocks_addrof_fakeobj_and_tier1_val_setfield_updates_tag() {
    let addrof_src = r#"
        function leakProp(arr) {
            var o = arr[0];
            return o.p;
        }
        var victim = { p: { secret: 123 } };
        var poison = { p: 1.5 };
        var out = leakProp([victim]);
        out.secret
    "#;
    assert_tiers_match_interpreter("addrof_shape_slot_type_overwrite", addrof_src);

    let fakeobj_src = r#"
        function derefProp(arr) {
            var o = arr[0];
            var inner = o.p;
            return inner.x;
        }
        var target = { x: 42 };
        var forge = { p: 1.5 };
        var setValTy = { p: target };
        derefProp([forge])
    "#;
    assert_tiers_match_interpreter("fakeobj_untagged_val_getfield", fakeobj_src);

    let set_field_val_null_src = r#"
        var holder = { p: { v: 7 } };
        holder.p = null;
        holder.p === null
    "#;
    assert_tiers_match_interpreter("tier1_set_field_val_writes_tag", set_field_val_null_src);
}

#[test]
fn shape_registry_structural_keys_prevent_nul_and_sentinel_collisions() {
    let s_two = boajit::value::shape::register(&["a".to_string(), "b".to_string()]);
    let s_nul = boajit::value::shape::register(&["a\0b".to_string()]);
    assert_ne!(s_two, s_nul, "embedded NUL key must never collide with two-property shape");

    let s_empty = boajit::value::shape::EMPTY_OBJECT_SHAPE_ID;
    let s_lit_sentinel = boajit::value::shape::register(&["obj:empty".to_string()]);
    assert_ne!(s_empty, s_lit_sentinel, "literal 'obj:empty' property must not get 0-slot ID");

    let s_spoof_str = boajit::value::shape::register(&["__str__hello".to_string()]);
    assert!(
        !boajit::value::shape::is_string_shape(s_spoof_str),
        "user property '__str__hello' must not spoof internal string shape"
    );
}

#[test]
fn loop_bce_rejects_unscaled_derived_ivs_and_wrapping_idx_max() {
    let derived_iv_oob = r#"
        var ta = new Uint8Array(4);
        var p = 0;
        for (var i = 0; i < 2; i = i + 1) {
            ta[p] = 65;
            p = p + 100000;
        }
        ta[0] + ta[1]
    "#;
    assert_tiers_match_interpreter("derived_iv_step_oob", derived_iv_oob);

    let wrapping_scale_oob = r#"
        var ta = new Uint8Array(4);
        for (var i = 0; i < 65537; i = i + 1) {
            ta[(i * 65536) | 0] = 66;
        }
        ta[0]
    "#;
    assert_tiers_match_interpreter("wrapping_scale_preheader_guard", wrapping_scale_oob);
}

#[test]
fn verifier_unconverged_shift_chain_and_uint8_store_load_stay_sound() {
    let shift_chain_22 = r#"
        var ta = new Uint8Array(4);
        var x0 = 0, x1 = 0, x2 = 0, x3 = 0, x4 = 0, x5 = 0, x6 = 0, x7 = 0,
            x8 = 0, x9 = 0, x10 = 0, x11 = 0, x12 = 0, x13 = 0, x14 = 0, x15 = 0,
            x16 = 0, x17 = 0, x18 = 0, x19 = 0, x20 = 0, x21 = 0;
        for (var i = 0; i < 25; i = i + 1) {
            x21 = x20; x20 = x19; x19 = x18; x18 = x17; x17 = x16; x16 = x15;
            x15 = x14; x14 = x13; x13 = x12; x12 = x11; x11 = x10; x10 = x9;
            x9 = x8; x8 = x7; x7 = x6; x6 = x5; x5 = x4; x4 = x3;
            x3 = x2; x2 = x1; x1 = x0; x0 = 999999;
        }
        ta[x21] = 67;
        ta[0]
    "#;
    assert_tiers_match_interpreter("verifier_22_var_shift_chain", shift_chain_22);

    let uint8_neg_store = r#"
        var ta = new Uint8Array(1);
        ta[0] = -1;
        var idx = ta[0];
        var small = [10];
        if (idx >= 0) {
            small[idx] = 9999;
        }
        small[0]
    "#;
    assert_tiers_match_interpreter("verifier_uint8_neg1_zero_extend", uint8_neg_store);
}

#[test]
fn licm_do_while_break_writeback_and_mul_ovf_strength_reduction_parity() {
    let do_while_store = r#"
        var a = [0];
        var i = 0;
        do {
            a[0] = a[0] + 1;
            i = i + 1;
        } while (i < 5);
        a[0]
    "#;
    assert_tiers_match_interpreter("licm_do_while_array_writeback", do_while_store);

    let break_field_store = r#"
        var o = { x: 10 };
        for (var i = 0; i < 5; i = i + 1) {
            o.x = o.x + 100;
            if (i === 0) {
                break;
            }
        }
        o.x
    "#;
    assert_tiers_match_interpreter("licm_break_field_writeback", break_field_store);

    let sr_mul_ovf = r#"
        var r = 0;
        for (var i = 0; i < 40000; i = i + 1) {
            r = i * 65536;
        }
        r
    "#;
    assert_tiers_match_interpreter("licm_sr_mul_i32_ovf", sr_mul_ovf);
}

#[test]
fn cse_neg_zero_storeraw_clamping_polymorphic_pic_and_ushr_sign_parity() {
    let storeraw_clamp = r#"
        var ta = new Uint8Array(4);
        ta[0] = 257;
        ta[1] = -1;
        ta[0] * 1000 + ta[1]
    "#;
    assert_tiers_match_interpreter("cse_storeraw_uint8_clamp", storeraw_clamp);

    let neg_zero_add = "var z = -0.0; 1.0 / (z + 0.0)";
    assert_tiers_match_interpreter("cse_add_f64_neg_zero", neg_zero_add);

    let neg_zero_sub = "var z = -0.0; 1.0 / (z - (-0.0))";
    assert_tiers_match_interpreter("cse_sub_f64_neg_zero", neg_zero_sub);

    let ushr_bitor_mod = "var x = -3; var y = (x >>> 0) | 0; y % 4";
    assert_tiers_match_interpreter("cse_ushr_to_int32_negative_mod", ushr_bitor_mod);

    let poly_setfield_cse = r#"
        var flag = 0;
        var s1 = { a: 1, x: 2 };
        var s2 = { x: 10, a: 20 };
        var p = s1;
        if (flag === 0) {
            p = s2;
        }
        p.x = 999;
        s2.x
    "#;
    assert_tiers_match_interpreter("cse_polymorphic_setfield_invalidation", poly_setfield_cse);
}

#[test]
fn recursive_ret_type_and_wrapping_i32_div_mul_parity() {
    let rec_neg = r#"
        function recNeg(n) {
            if (n <= 1) {
                return -n;
            }
            return recNeg(n - 1);
        }
        recNeg(2)
    "#;
    assert_tiers_match_interpreter("recursive_f64_ret_prediction", rec_neg);

    let wrap_div = "((2000000000 + 2000000000) / 2) | 0";
    assert_tiers_match_interpreter("wrapping_i32_div_overflow_sum", wrap_div);
}

#[test]
fn tier1_cross_thread_nursery_and_dynamic_alloc_safety() {
    let src = r#"
        var out = 0;
        for (var i = 0; i < 8; i = i + 1) {
            var boxObj = { v: i + 10 };
            out = out + boxObj.v;
        }
        out
    "#;
    let rt = Arc::new(TieringRuntime::new(1, 1_000));
    let rt_worker = Arc::clone(&rt);
    std::thread::spawn(move || {
        let _ = rt_worker.run(src);
        let _ = rt_worker.run(src);
    })
    .join()
    .expect("compile thread panicked");

    // Compiler thread's TLS nursery has now been dropped; executing on main thread must stay safe.
    let (res, _, _) = rt.run(src);
    let expected = run_interpreter(src);
    assert!(res.equiv(&expected), "got {res:?}, expected {expected:?}");
}

#[cfg(all(unix, any(target_arch = "x86_64", target_arch = "aarch64")))]
fn run_backend_ptr_fn(
    func: &boajit::jit::ir::IrFunction,
    use_tier2: bool,
    ptr_arg: u64,
) -> (u64, f64) {
    use boajit::jit::backend::{publish, CodegenBackend, MemfdExecAllocator};
    use boajit::sandbox::{CodePointerTable, FunctionKind};
    use parking_lot::Mutex;

    #[repr(C)]
    struct RetPair {
        status: u64,
        fp: f64,
    }

    let emitted = if use_tier2 {
        boajit::jit::backend::cranelift::CraneliftBackend::new().emit(func).expect("tier2 emit")
    } else {
        #[cfg(target_arch = "x86_64")]
        {
            boajit::jit::backend::x86_64::X86_64CnpBackend::new()
                .emit(func)
                .expect("tier1 x86 emit")
        }
        #[cfg(target_arch = "aarch64")]
        {
            boajit::jit::backend::aarch64::Aarch64CnpBackend::new()
                .emit(func)
                .expect("tier1 aarch64 emit")
        }
    };
    let cpt = Arc::new(Mutex::new(CodePointerTable::new(16)));
    let mut alloc = MemfdExecAllocator::with_cpt(Arc::clone(&cpt));
    let compiled = publish(&emitted, &mut alloc).expect("publish");
    let rx = cpt
        .lock()
        .get_code_ptr_typed(compiled.handle, FunctionKind::JitEntry)
        .expect("resolve JitEntry");
    // SAFETY: `rx` is a valid published native entry point taking one 64-bit Val/ObjHeader* arg.
    let f: extern "C" fn(u64) -> RetPair = unsafe { std::mem::transmute(rx) };
    let out = f(ptr_arg);
    (out.status, out.fp)
}

#[cfg(all(unix, any(target_arch = "x86_64", target_arch = "aarch64")))]
#[test]
fn s1_store_and_raw_typed_array_shape_guards_block_cross_width_oob_on_tier1_and_tier2() {
    use boajit::jit::backend::BAIL_SENTINEL;
    use boajit::jit::ir::{IrFunction, IrType, Terminator};
    use boajit::value::{
        alloc_heap_object, alloc_typed_array_object, collect, JitValue, ObjKind, TypedArrayKind,
        ARRAY_SHAPE_ID,
    };

    // 1. JitValue `Store` (16-byte stride) specialized for dense Array must bail on `Uint8Array(8)`
    //    instead of writing 16-byte slots at offset `7 * 16 = 112` past an 8-byte buffer.
    let mut f_store = IrFunction::new();
    let e0 = f_store.entry();
    let p_arr = f_store.add_block_param(e0, IrType::Val);
    let idx7 = f_store.push_const_i32(e0, 7);
    let len8 = f_store.push_const_i32(e0, 8);
    let val42 = f_store.push_const_i32(e0, 0x1234_5678);
    f_store.build_checked_store(e0, p_arr, idx7, val42, len8);
    f_store.set_terminator(e0, Terminator::Return { value: Some(val42) });

    // 2. `StoreRaw(elem_size = 8)` & `LoadRaw(elem_size = 8)` (`Float64Array`) must bail on
    //    `Uint8Array(8)` and on dense `Array` without corrupting or over-reading narrow buffers.
    let mut f_raw_store = IrFunction::new();
    let e1 = f_raw_store.entry();
    let p_ta = f_raw_store.add_block_param(e1, IrType::Val);
    let idx1 = f_raw_store.push_const_i32(e1, 1);
    let rlen8 = f_raw_store.push_const_i32(e1, 8);
    let fval = f_raw_store.push_const_f64(e1, 9876.5);
    let ok0 = f_raw_store.push_const_i32(e1, 1);
    f_raw_store.build_checked_store_raw(e1, p_ta, idx1, fval, rlen8, TypedArrayKind::Float64);
    f_raw_store.set_terminator(e1, Terminator::Return { value: Some(ok0) });

    let mut f_raw_load = IrFunction::new();
    let e2 = f_raw_load.entry();
    let p_lta = f_raw_load.add_block_param(e2, IrType::Val);
    let lidx1 = f_raw_load.push_const_i32(e2, 1);
    let llen8 = f_raw_load.push_const_i32(e2, 8);
    let loaded = f_raw_load.build_checked_load_raw(
        e2,
        p_lta,
        lidx1,
        llen8,
        IrType::F64,
        TypedArrayKind::Float64,
    );
    f_raw_load.set_terminator(e2, Terminator::Return { value: Some(loaded) });

    for use_tier2 in [false, true] {
        let u8_ta = alloc_typed_array_object(TypedArrayKind::Uint8, 8);
        let f64_ta = alloc_typed_array_object(TypedArrayKind::Float64, 8);
        let dense_arr = alloc_heap_object(
            ARRAY_SHAPE_ID,
            ObjKind::Array,
            Vec::new(),
            vec![JitValue::i32(0); 8],
        );

        let (st_u8_on_store, _) = run_backend_ptr_fn(&f_store, use_tier2, u8_ta.payload);
        assert_ne!(
            st_u8_on_store & BAIL_SENTINEL,
            0,
            "tier2={use_tier2}: Store on Uint8Array(8) must bail"
        );

        let (st_arr_on_store, _) = run_backend_ptr_fn(&f_store, use_tier2, dense_arr.payload);
        assert_eq!(
            st_arr_on_store & BAIL_SENTINEL,
            0,
            "tier2={use_tier2}: Store on dense Array(8) must succeed"
        );

        let (st_u8_on_raw_store, _) = run_backend_ptr_fn(&f_raw_store, use_tier2, u8_ta.payload);
        assert_ne!(
            st_u8_on_raw_store & BAIL_SENTINEL,
            0,
            "tier2={use_tier2}: StoreRaw(8) on Uint8Array(8) must bail"
        );

        let (st_arr_on_raw_store, _) =
            run_backend_ptr_fn(&f_raw_store, use_tier2, dense_arr.payload);
        assert_ne!(
            st_arr_on_raw_store & BAIL_SENTINEL,
            0,
            "tier2={use_tier2}: StoreRaw(8) on dense Array must bail"
        );

        let (st_f64_on_raw_store, _) = run_backend_ptr_fn(&f_raw_store, use_tier2, f64_ta.payload);
        assert_eq!(
            st_f64_on_raw_store & BAIL_SENTINEL,
            0,
            "tier2={use_tier2}: StoreRaw(8) on Float64Array(8) must succeed"
        );

        let (st_u8_on_raw_load, _) = run_backend_ptr_fn(&f_raw_load, use_tier2, u8_ta.payload);
        assert_ne!(
            st_u8_on_raw_load & BAIL_SENTINEL,
            0,
            "tier2={use_tier2}: LoadRaw(8) on Uint8Array(8) must bail"
        );

        let (st_f64_on_raw_load, fp_out) =
            run_backend_ptr_fn(&f_raw_load, use_tier2, f64_ta.payload);
        assert_eq!(
            st_f64_on_raw_load & BAIL_SENTINEL,
            0,
            "tier2={use_tier2}: LoadRaw(8) on Float64Array(8) must succeed"
        );
        assert_eq!(fp_out.to_bits(), 9876.5f64.to_bits());

        // SAFETY: test-local allocations are no longer referenced after each iteration.
        unsafe { collect(&[]) };
    }
}

#[test]
fn s1_polymorphic_array_and_typed_array_e2e_parity() {
    // End-to-end JS polymorphic Array / Uint8Array / Uint16Array / Float64Array parity.
    let poly_js = r#"
        var u8 = new Uint8Array(8);
        var u16 = new Uint16Array(8);
        var f64 = new Float64Array(8);
        var arr = [1, 2, 3, 4, 5, 6, 7, 8];
        for (var i = 0; i < 8; i = i + 1) {
            u8[i] = i + 250;
            u16[i] = i + 65530;
            f64[i] = i * 1.5;
            arr[i] = i * 10;
        }
        u8[7] + u16[7] + f64[6] + arr[7]
    "#;
    assert_tiers_match_interpreter("s1_typed_array_widths_and_dense_array_parity", poly_js);
}

#[test]
fn s3_non_sra_typed_array_loop_under_licm_runs_natively_without_false_arraylen_bail() {
    use boajit::jit::hotness::JitTier;

    // 128 elements exceeds MAX_SRA_SLOT_COUNT (64), forcing a real TypedArray loop through LICM.
    let src = r#"
        var ta = new Float64Array(128);
        var u8 = new Uint8Array(128);
        for (var i = 0; i < 128; i = i + 1) {
            ta[i] = i * 0.5;
            u8[i] = (i * 3) & 255;
        }
        var sum = 0.0;
        for (var j = 0; j < 128; j = j + 1) {
            sum = sum + ta[j] + u8[j];
        }
        sum
    "#;
    let expected = run_interpreter(src);
    let rt = TieringRuntime::new(1, 2);
    let _ = rt.run(src); // Tier-1
    let (res, deopted, tier) = rt.run(src); // Tier-2 Cranelift (with LICM)
    assert!(!deopted, "non-SRA TypedArray loop under LICM must not false-bail on ArrayLen");
    assert_eq!(tier, JitTier::Tier2Optimized, "must execute natively in Tier-2 Cranelift");
    assert!(res.equiv(&expected), "got {res:?}, expected {expected:?}");
}

#[test]
fn s4_mutual_recursion_and_nested_container_calls_preserve_distinct_frames() {
    let mutual_rec_src = r#"
        function evenStep(d) {
            var local = [d * 10 + 1, d * 10 + 2, d * 10 + 3, d * 10 + 4];
            if (d <= 0) {
                return local[0] + local[3];
            }
            var sub = oddStep(d - 1);
            return sub + local[d & 3] + local[(d + 1) & 3];
        }
        function oddStep(d) {
            var local = [d * 20 + 5, d * 20 + 6, d * 20 + 7, d * 20 + 8];
            if (d <= 0) {
                return local[1] + local[2];
            }
            var sub = evenStep(d - 1);
            return sub + local[d & 3] + local[(d + 2) & 3];
        }
        evenStep(6)
    "#;
    assert_tiers_match_interpreter("s4_mutual_recursion_distinct_frames", mutual_rec_src);

    let nested_container_call_src = r#"
        function inspectOuter(boxArr, n) {
            if (n > 0) {
                return inspectOuter(boxArr, n - 1);
            }
            var innerRef = boxArr[0];
            return innerRef[0] + innerRef[1];
        }
        var inner = [111, 222];
        var outer = [inner];
        var total = inspectOuter(outer, 2) + inner[0] * 10;
        total
    "#;
    assert_tiers_match_interpreter(
        "s4_nested_container_across_call_direct",
        nested_container_call_src,
    );
}

#[test]
fn licm_loop_store_promotion_rejects_may_alias_dynamic_load_parity() {
    let mixed_const_write_dyn_read_src = r#"
        var pos = [1.0, 2.0, 3.0, 4.0];
        var vel = [0.25, -0.5, 0.75, 0.125];
        var acc = 0.0;
        for (var step = 0; step < 40; step = step + 1) {
            for (var i = 0; i < 4; i = i + 1) {
                acc = acc + pos[i] * (i + 1);
            }
            pos[0] = pos[0] + vel[0];
            pos[1] = pos[1] + vel[1];
            pos[2] = pos[2] + vel[2];
            pos[3] = pos[3] + vel[3];
        }
        acc + pos[0] + pos[1] + pos[2] + pos[3]
    "#;
    assert_tiers_match_interpreter(
        "licm_const_write_with_may_alias_dynamic_load",
        mixed_const_write_dyn_read_src,
    );
}
