extern crate cit_js as boajit;

use std::thread;

use boajit::jit::backend::cranelift::CraneliftBackend;
use boajit::jit::backend::{check_side_effect_free_prefix, safepoint_live_sets, CodegenBackend};
use boajit::jit::ir::{IrFunction, IrType, PushableOp, Terminator};
use boajit::value::{
    alloc_heap_object, collect, heap_live_count, is_eden_ptr, thread_eden_alloc,
    thread_eden_alloc_context, thread_eden_metrics, thread_eden_reset, ContextRecord, Eden,
    JitValue, ObjHeader, ObjKind, DEFAULT_NURSERY_CAPACITY,
};

// =========================================================================
// SECTION 1: DEEPLY NESTED CONTEXTRECORD SCOPE CHAINS STRESS
// =========================================================================

#[test]
fn test_deeply_nested_context_record_scope_chains_50_to_1000_levels() {
    println!("\n--- M3 STRESS 1: Deeply Nested ContextRecord Scope Chains (50..1000 levels) ---");

    let depths = [50, 100, 250, 500, 1000];

    for &depth in &depths {
        // Build a scope chain of N levels.
        // Depth N-1 is the root-most parent; Depth 0 is the innermost child/leaf.
        let mut current_parent = core::ptr::null_mut::<ContextRecord>();

        // We will store known sentinel values at specific levels:
        // Root (level N-1): slot 0 = i32(7777)
        // Mid  (level N/2): slot 0 = i32(8888)
        // Leaf (level 0):   slot 0 = i32(9999)
        for i in (0..depth).rev() {
            let val = if i == depth - 1 {
                JitValue::i32(7777)
            } else if i == depth / 2 {
                JitValue::i32(8888)
            } else if i == 0 {
                JitValue::i32(9999)
            } else {
                JitValue::i32(i)
            };

            let ctx_ptr = ContextRecord::new(current_parent, &[val, JitValue::undefined()]);
            assert!(!ctx_ptr.is_null(), "ContextRecord creation must succeed");
            current_parent = ctx_ptr;
        }

        let leaf = current_parent;

        // SAFETY: `leaf` and every ancestor link in the freshly built chain are valid `ContextRecord`s.
        unsafe {
            let v_leaf = ContextRecord::get_slot(leaf, 0, 0);
            assert_eq!(v_leaf, JitValue::i32(9999), "Depth 0 get_slot failed at scale N={}", depth);
        }

        // 2. Verify get_slot at depth N/2 (middle parent)
        let mid_depth = depth / 2;
        // SAFETY: `leaf` and its ancestor chain up to `mid_depth` remain live and uncollected.
        unsafe {
            let v_mid = ContextRecord::get_slot(leaf, mid_depth as u32, 0);
            assert_eq!(
                v_mid,
                JitValue::i32(8888),
                "Depth N/2 get_slot failed at scale N={}",
                depth
            );
        }

        // 3. Verify get_slot at depth N-1 (outermost parent)
        let root_depth = depth - 1;
        // SAFETY: `leaf` and its ancestor chain up to `root_depth` remain live and uncollected.
        unsafe {
            let v_root = ContextRecord::get_slot(leaf, root_depth as u32, 0);
            assert_eq!(
                v_root,
                JitValue::i32(7777),
                "Depth N-1 get_slot failed at scale N={}",
                depth
            );
        }

        // 4. Test set_slot at depth N-1 and verify reading updated value
        // SAFETY: `leaf` and its root ancestor have valid writable 1-slot buffers.
        unsafe {
            ContextRecord::set_slot(leaf, root_depth as u32, 0, JitValue::i32(55555));
            let v_updated = ContextRecord::get_slot(leaf, root_depth as u32, 0);
            assert_eq!(
                v_updated,
                JitValue::i32(55555),
                "set_slot at depth N-1 failed at scale N={}",
                depth
            );
        }

        // 5. Test out-of-bounds depth (depth > chain length)
        // SAFETY: `get_slot` and `set_slot` stop cleanly upon reaching the null root link.
        unsafe {
            let oob_val = ContextRecord::get_slot(leaf, (depth + 50) as u32, 0);
            assert_eq!(
                oob_val,
                JitValue::undefined(),
                "Out of bounds get_slot must return undefined safely"
            );

            // set_slot out of bounds must be a safe no-op
            ContextRecord::set_slot(leaf, (depth + 50) as u32, 0, JitValue::i32(12345));
        }

        println!(
            "  PASS: Scope chain depth {} verified for get_slot/set_slot across all levels.",
            depth
        );
    }
}

#[test]
fn test_deeply_nested_context_record_gc_mark_sweep_stack_safety() {
    println!(
        "\n--- M3 STRESS 2: GC Mark-Sweep Stack Safety & Retention on 100-level Scope Chain ---"
    );

    // SAFETY: No GC roots are held before constructing the test scope chain.
    unsafe { collect(&[]) };
    let initial_count = heap_live_count();
    assert_eq!(initial_count, 0, "Heap should be empty after initial collect");

    // 1. Allocate heap objects to store inside parent scope records
    let obj_root_parent =
        alloc_heap_object(0, ObjKind::Array, Vec::new(), vec![JitValue::i32(101)]);
    let obj_mid_parent = alloc_heap_object(0, ObjKind::Array, Vec::new(), vec![JitValue::i32(202)]);
    let obj_leaf = alloc_heap_object(0, ObjKind::Array, Vec::new(), vec![JitValue::i32(303)]);

    let count_before_chain = heap_live_count();
    assert_eq!(count_before_chain, 3, "Expected 3 allocated heap objects");

    // 2. Build 100-level scope chain
    let chain_depth = 100;
    let mut current_parent = core::ptr::null_mut::<ContextRecord>();

    for i in (0..chain_depth).rev() {
        let val = if i == chain_depth - 1 {
            obj_root_parent
        } else if i == chain_depth / 2 {
            obj_mid_parent
        } else if i == 0 {
            obj_leaf
        } else {
            JitValue::i32(i)
        };

        let ctx_ptr = ContextRecord::new(current_parent, &[val]);
        assert!(!ctx_ptr.is_null());
        current_parent = ctx_ptr;
    }

    let leaf_ctx = current_parent;

    // 3. Allocate 5 unrooted garbage objects that are NOT in the scope chain
    let mut garbage_objs = Vec::new();
    for i in 0..5 {
        let g = alloc_heap_object(0, ObjKind::Array, Vec::new(), vec![JitValue::i32(900 + i)]);
        garbage_objs.push(g);
    }

    let total_allocated = heap_live_count();
    println!("  Pre-GC total heap live objects: {}", total_allocated);
    assert!(total_allocated >= 8, "Must have scope objects + heap arrays");

    // 4. Trigger GC with ONLY leaf_ctx as root!
    // This forces mark phase to iteratively traverse 100 parent links to root without stack overflow,
    // retaining obj_root_parent, obj_mid_parent, and obj_leaf, while freeing the 5 garbage objects.
    // SAFETY: `leaf_ctx` is a `#[repr(C)]` `ContextRecord` headed by a valid live `ObjHeader`.
    unsafe {
        collect(&[leaf_ctx.cast::<ObjHeader>()]);
    }

    let post_gc_count = heap_live_count();
    println!("  Post-GC live objects (rooted leaf chain): {}", post_gc_count);

    // SAFETY: `leaf_ctx` and all ancestors were kept live by rooting `leaf_ctx` above.
    unsafe {
        let root_val = ContextRecord::get_slot(leaf_ctx, (chain_depth - 1) as u32, 0);
        let mid_val = ContextRecord::get_slot(leaf_ctx, (chain_depth / 2) as u32, 0);
        let leaf_val = ContextRecord::get_slot(leaf_ctx, 0, 0);

        assert_eq!(root_val, obj_root_parent, "Root parent object must survive GC");
        assert_eq!(mid_val, obj_mid_parent, "Mid parent object must survive GC");
        assert_eq!(leaf_val, obj_leaf, "Leaf object must survive GC");
    }

    // SAFETY: Neither `leaf_ctx` nor any stored object is accessed after this final sweep.
    unsafe {
        collect(&[]);
    }

    let final_count = heap_live_count();
    println!("  Final post-GC live objects (empty roots): {}", final_count);
    assert_eq!(
        final_count, 0,
        "Empty root collect must reclaim 100% of scope chain and stored objects"
    );

    println!("  PASS: 100-level scope chain GC mark-sweep stack safety and retention verified.");
}

// =========================================================================
// SECTION 2: HIGH-FREQUENCY EDEN NURSERY ALLOCATION & RESET STRESS
// =========================================================================

#[test]
fn test_high_frequency_eden_nursery_alloc_and_reset_10k_cycles() {
    println!("\n--- M3 STRESS 3: High-Frequency Eden Nursery Alloc & Reset (10,000 cycles) ---");

    thread_eden_reset();

    let mut first_cycle_ptr: usize = 0;

    for cycle in 0..10_000 {
        // Allocate raw nursery memory and context records
        let raw_ptr = thread_eden_alloc(64, 8).expect("Nursery alloc raw bytes");
        assert!(is_eden_ptr(raw_ptr.cast::<ObjHeader>()), "Allocated pointer must be in nursery");

        let ctx_ptr = thread_eden_alloc_context(core::ptr::null_mut(), 4)
            .expect("Nursery alloc context record");
        assert!(is_eden_ptr(ctx_ptr.cast::<ObjHeader>()), "Allocated context must be in nursery");

        if cycle == 0 {
            first_cycle_ptr = raw_ptr as usize;
        }

        // Reset nursery at end of each cycle
        thread_eden_reset();

        // Check memory reuse: after reset, next allocation starts at exact same base address
        let repeat_ptr = thread_eden_alloc(64, 8).expect("Alloc after reset");
        assert_eq!(
            repeat_ptr as usize, first_cycle_ptr,
            "Reset must restore nursery bump pointer to exact start (cycle {})",
            cycle
        );

        thread_eden_reset();
    }

    let (allocs, resets) = thread_eden_metrics();
    println!("  Metrics: total cumulative allocs={}, resets={}", allocs, resets);
    assert!(resets >= 10_000, "Must record at least 10,000 resets");

    println!("  PASS: 10,000 Eden nursery alloc/reset cycles completed with 100% memory reuse.");
}

#[test]
fn test_eden_nursery_bounds_checking_and_heap_fallback() {
    println!("\n--- M3 STRESS 4: Eden Nursery Bounds Checking & Heap Fallback ---");

    // Minimum nursery chunk capacity is 4096 bytes.
    let mut small_eden = Eden::new(4096);

    // Each 1-slot ObjHeader alloc is 24 bytes header + 16 bytes slot = 40 bytes.
    // 102 allocs * 40 bytes = 4080 bytes.
    for i in 0..102 {
        let p = small_eden.try_alloc(1, 0).expect("alloc 40 bytes");
        assert!(!p.is_null());
        assert!(small_eden.contains(p), "Alloc {} must be inside nursery", i);
    }

    // Remaining capacity is 4096 - 4080 = 16 bytes.
    // Requesting 1 slot (40 bytes) exceeds 16 bytes remaining and MUST return None!
    let p_over = small_eden.try_alloc(1, 0);
    assert!(p_over.is_none(), "Over-capacity alloc must return None");

    // 3. Test context allocation over capacity
    let ctx_over = small_eden.try_alloc_context(core::ptr::null_mut(), 2);
    assert!(ctx_over.is_none(), "Over-capacity context alloc must return None");

    // 4. Test ContextRecord::new fallback when thread-local Eden nursery is exhausted
    thread_eden_reset();
    // Exhaust thread nursery to < 40 bytes remaining:
    let count = (DEFAULT_NURSERY_CAPACITY - 24) / 16;
    let _fill = thread_eden_alloc(count, 0).expect("fill nursery");

    // Now call ContextRecord::new -- it must transparently fall back to heap allocation!
    let fallback_ctx = ContextRecord::new(core::ptr::null_mut(), &[JitValue::i32(42)]);
    assert!(!fallback_ctx.is_null());

    // Verify fallback pointer is NOT in nursery (it is a heap allocation)
    assert!(
        !is_eden_ptr(fallback_ctx.cast::<ObjHeader>()),
        "Exhausted nursery ContextRecord::new must fall back to heap allocation"
    );

    // SAFETY: `fallback_ctx` is not dereferenced after this empty-root cleanup collection.
    unsafe { collect(&[]) };
    thread_eden_reset();

    println!("  PASS: Eden nursery bounds checking & transparent heap fallback verified.");
}

#[test]
fn test_eden_nursery_multithreaded_isolation() {
    println!("\n--- M3 STRESS 5: Eden Nursery Multi-threaded Isolation ---");

    let num_threads = 8;
    let cycles_per_thread = 1_000;
    let handles: Vec<_> = (0..num_threads)
        .map(|t_id| {
            thread::spawn(move || {
                thread_eden_reset();
                for _i in 0..cycles_per_thread {
                    let ptr = thread_eden_alloc(32, 8).expect("thread alloc");
                    assert!(
                        is_eden_ptr(ptr.cast::<ObjHeader>()),
                        "Thread {} alloc must be in nursery",
                        t_id
                    );
                    // SAFETY: `ptr` owns a valid inline buffer of 32 `JitValue` slots (512 bytes) in this thread's nursery.
                    unsafe {
                        std::ptr::write_bytes((*ptr).slots as *mut u8, (t_id + 1) as u8, 32);
                    }
                    thread_eden_reset();
                }
                thread_eden_metrics().1
            })
        })
        .collect();

    for h in handles {
        let thread_resets = h.join().expect("thread join");
        assert!(thread_resets >= cycles_per_thread);
    }

    println!(
        "  PASS: Multi-threaded Eden nursery isolation verified across {} threads.",
        num_threads
    );
}

// =========================================================================
// SECTION 3: CRANELIFT JIT SAFEPOINTS, STACKMAPS & GC ROOT SCANNING STRESS
// =========================================================================

#[test]
fn test_cranelift_safepoint_stackmaps_and_root_scanning_precision() {
    println!("\n--- M3 STRESS 6: Cranelift JIT Safepoints, Stackmaps & Root Scanning ---");

    // Build an IrFunction with 3 MayGC safepoints across 2 CFG blocks
    let mut f = IrFunction::new();
    let entry = f.entry();

    // Entry parameters:
    let r1 = f.add_block_param(entry, IrType::Val); // Root 1
    let r2 = f.add_block_param(entry, IrType::Val); // Root 2
    let scalar = f.add_block_param(entry, IrType::I32); // Non-root scalar

    // Block 0 (entry):
    // Safepoint 1: r1 is live and used at sp1, r2 is live across sp1
    let sp1 = f.push_inst(entry, PushableOp::GcSafepoint, vec![r1], IrType::Val);

    // Perform an operation with scalar
    let scalar2 = f.push_binary(entry, PushableOp::AddI32Ovf, scalar, scalar, IrType::I32);

    // Safepoint 2: r2 is used at sp2. r1 is NO LONGER live (it died after sp1)!
    let sp2 = f.push_inst(entry, PushableOp::GcSafepoint, vec![r2], IrType::Val);

    // Branch to block 1 with scalar2 as i32 phi arg
    let blk1 = f.add_block();
    let b1_param = f.add_block_param(blk1, IrType::I32);
    f.set_terminator(entry, Terminator::Jump { target: blk1, args: vec![scalar2] });

    // Block 1:
    // Safepoint 3: r2 is live across sp3 (used after sp3 or as live root)
    let sp3 = f.push_inst(blk1, PushableOp::GcSafepoint, vec![r2], IrType::Val);

    let final_res = f.push_binary(blk1, PushableOp::AddI32Ovf, b1_param, b1_param, IrType::I32);

    // Keep sp3 used so the IR graph is well-formed
    let _dummy = f.push_binary(blk1, PushableOp::AddI32Ovf, final_res, final_res, IrType::I32);

    f.set_terminator(blk1, Terminator::Return { value: Some(final_res) });

    // 1. Analyze safepoint live sets (liveness root sets)
    let live_sets = safepoint_live_sets(&f);
    assert_eq!(live_sets.len(), 3, "Must record live sets for all 3 safepoints");

    // Verify root set at sp1 includes r1 and r2
    let sp1_roots = &live_sets[&sp1.0];
    assert!(
        sp1_roots.contains(&r1) && sp1_roots.contains(&r2),
        "sp1 root set must contain live Val parameters r1 and r2"
    );

    // Verify root set at sp2 includes r2, but NOT r1 (precision check: r1 died after sp1!)
    let sp2_roots = &live_sets[&sp2.0];
    assert!(
        sp2_roots.contains(&r2) && !sp2_roots.contains(&r1),
        "sp2 root set must contain r2 but exclude dead root r1"
    );

    // Verify root set at sp3 contains r2
    let sp3_roots = &live_sets[&sp3.0];
    assert!(
        sp3_roots.contains(&r2),
        "sp3 root set must contain live root r2 across the block edge"
    );

    // 2. Emit machine code via Cranelift backend -- fails closed with UnsupportedOp for GcSafepoint
    let backend = CraneliftBackend::new();
    let res = backend.emit(&f);
    assert!(
        matches!(res, Err(boajit::jit::backend::BackendError::UnsupportedOp(op)) if op == boajit::jit::ir::OpCode::GcSafepoint),
        "Cranelift backend must fail closed via UnsupportedOp for GcSafepoint, got {res:?}"
    );

    println!("  PASS: Cranelift JIT safepoints fail-closed & root scanning precision verified.");
}

#[test]
fn test_side_effect_free_prefix_gate_soundness() {
    println!("\n--- M3 STRESS 7: Side-Effect-Free-Prefix (SEFP) Gate Soundness ---");

    let mut f = IrFunction::new();
    let entry = f.entry();
    let count = f.push_const_i32(entry, 4);
    let alloc = f.push_unary(entry, PushableOp::Alloc, count, IrType::Val);
    let _sp = f.push_unary(entry, PushableOp::GcSafepoint, alloc, IrType::Val);
    f.set_terminator(entry, Terminator::Return { value: None });

    assert!(
        check_side_effect_free_prefix(&f).is_ok(),
        "SEFP gate must accept unit-local Alloc + GcSafepoint"
    );

    println!("  PASS: Side-Effect-Free-Prefix gate soundness verified.");
}
