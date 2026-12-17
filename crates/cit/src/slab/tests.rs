use super::*;

fn trap_filled_vec(len: usize) -> Vec<u8> {
    let mut buf = vec![0u8; len];
    fill_trap_bytes(&mut buf, 0);
    buf
}

fn small_128_byte_ret_kernel(ret_val: u8) -> [u8; 128] {
    let mut buf = [0u8; 128];
    fill_trap_bytes(&mut buf, 0);
    #[cfg(target_arch = "x86_64")]
    {
        // mov eax, imm32 (0xb8 <imm32>); ret (0xc3)
        buf[0..6].copy_from_slice(&[0xb8, ret_val, 0x00, 0x00, 0x00, 0xc3]);
    }
    #[cfg(target_arch = "aarch64")]
    {
        // movz w0, #ret_val; ret
        let movz: u32 = 0x5280_0000 | ((u32::from(ret_val)) << 5);
        buf[0..4].copy_from_slice(&movz.to_le_bytes());
        buf[4..8].copy_from_slice(&[0xc0, 0x03, 0x5f, 0xd6]);
    }
    #[cfg(target_arch = "riscv64")]
    {
        // addi a0, zero, ret_val; ret (`jalr zero, 0(ra)`)
        let addi: u32 = 0x0000_0513 | (u32::from(ret_val) << 20);
        buf[0..4].copy_from_slice(&addi.to_le_bytes());
        buf[4..8].copy_from_slice(&0x0000_8067_u32.to_le_bytes());
    }
    #[cfg(target_arch = "s390x")]
    {
        // lghi %r2, ret_val; br %r14
        buf[0..6].copy_from_slice(&[0xA7, 0x29, 0x00, ret_val, 0x07, 0xFE]);
    }
    buf
}

#[test]
fn zero_len_and_overflow_slab_alloc_fail_closed() {
    let arena = JitPageArena::new();
    assert!(matches!(arena.alloc_exec(&[]), Err(AllocError::ZeroLen)));
    assert!(matches!(arena.alloc_exec_batch(&[&[0xC3], &[]]), Err(AllocError::ZeroLen)));
    assert!(arena.alloc_exec_batch(&[]).expect("empty batch").is_empty());
    assert_eq!(checked_align_up(usize::MAX, SLOT_ALIGN), None);
    assert_eq!(checked_align_up(64, 3), None);
    assert!(SlabBacking::new_tracked(usize::MAX & !(PAGE_SIZE - 1), None, false).is_err());
    assert!(arena.alloc_exec_typed(&[0xC3], FunctionKind::Invalid).is_err());
}

#[test]
fn dropped_slots_reclaim_coalesce_revoke_cpt_and_allocate_zero_new_slabs() {
    let arena = JitPageArena::new();
    let code = small_128_byte_ret_kernel(42);

    // 2,000 * 128 B = 256 KiB (4x SLAB_SIZE), reusing a single 64 KiB slab in-place.
    for _ in 0..2_000 {
        let slot = arena.alloc_exec(&code).expect("alloc and reclaim slot");
        assert_eq!(slot.resolve_verified(), Some(slot.as_ptr()));
        let cloned = slot.clone();
        // SAFETY: `small_128_byte_ret_kernel(42)` is a valid C-ABI leaf function returning 42.
        let f: extern "C" fn() -> u64 = unsafe { std::mem::transmute(cloned.as_ptr()) };
        assert_eq!(f(), 42);
        let stale_handle = slot.handle();
        let backing = Arc::clone(&slot.lease.slab);
        drop(slot);
        assert_eq!(
            backing.cpt.lock().get_code_ptr_typed(stale_handle, FunctionKind::JitEntry),
            Some(cloned.as_ptr()),
            "clone keeps lease and CPT handle alive"
        );
        assert_eq!(
            backing.resolve_fast(stale_handle, FunctionKind::JitEntry),
            Some(cloned.as_ptr()),
            "clone keeps lock-free atomic CPT entry alive"
        );
        drop(cloned);
        assert_eq!(
            backing.resolve_fast(stale_handle, FunctionKind::JitEntry),
            None,
            "dropping final clone must clear lock-free atomic CPT entry"
        );
        assert_eq!(
            backing.cpt.lock().get_code_ptr_typed(stale_handle, FunctionKind::JitEntry),
            None,
            "dropping final clone must revoke CPT handle"
        );
    }
    assert_eq!(
        arena.total_slab_allocations(),
        1,
        "2,000 alloc+drop cycles (256 KiB cumulative) must reuse 1 slab"
    );
    #[cfg(feature = "std")]
    assert!(crate::sandbox::find_rwx_mappings().expect("scan maps").is_empty());
}

#[test]
fn alloc_exec_batch_and_drop_batch_preserve_interleaved_live_slots() {
    let arena = JitPageArena::new();
    let kernels: Vec<[u8; 128]> = (0..20u8).map(|i| small_128_byte_ret_kernel(i + 1)).collect();
    let slices: Vec<&[u8]> = kernels.iter().map(|k| &k[..100]).collect();

    let slots = arena.alloc_exec_batch(&slices).expect("batch publish 20 kernels");
    let expected_footprint = checked_align_up(100, slot_alignment()).expect("align 100");
    let std_cap = SLAB_SIZE.max(ffi::page_size());
    let slots_per_slab = std_cap / expected_footprint;
    assert_eq!(slots.len(), 20);
    assert_eq!(arena.total_slab_allocations(), 20usize.div_ceil(slots_per_slab));
    #[cfg(feature = "std")]
    assert!(crate::sandbox::find_rwx_mappings().expect("scan maps").is_empty());

    let mut even_slots = Vec::with_capacity(10);
    let mut odd_slots = Vec::with_capacity(10);
    let mut odd_handles = Vec::with_capacity(10);
    let mut odd_backings = Vec::with_capacity(10);
    for (i, slot) in slots.into_iter().enumerate() {
        assert_eq!(slot.len(), 100);
        assert_eq!(slot.footprint_bytes(), expected_footprint);
        assert_eq!((slot.as_ptr() as usize) % slot_alignment(), 0);
        assert_eq!(slot.resolve_verified(), Some(slot.as_ptr()));
        // SAFETY: each kernel returns `i + 1` as `u32` (zero-extended in `rax`/`x0`).
        let f: extern "C" fn() -> u32 = unsafe { std::mem::transmute(slot.as_ptr()) };
        assert_eq!(f(), (i as u32) + 1);
        if i.is_multiple_of(2) {
            even_slots.push(slot);
        } else {
            odd_backings.push(Arc::clone(&slot.lease.slab));
            odd_handles.push(slot.handle());
            odd_slots.push(slot);
        }
    }

    // Reclaim non-contiguous odd slots in one batch while even slots stay live between them.
    ExecutableSlabSlot::drop_batch(odd_slots);
    for (backing, h) in odd_backings.into_iter().zip(odd_handles) {
        assert_eq!(backing.resolve_fast(h, FunctionKind::JitEntry), None);
        assert_eq!(backing.cpt.lock().get_code_ptr_typed(h, FunctionKind::JitEntry), None);
    }
    for (j, slot) in even_slots.iter().enumerate() {
        assert_eq!(slot.resolve_verified(), Some(slot.as_ptr()));
        // SAFETY: surviving even-index slots remain live and untouched by odd-run trap scrubbing.
        let f: extern "C" fn() -> u32 = unsafe { std::mem::transmute(slot.as_ptr()) };
        assert_eq!(f(), (j as u32) * 2 + 1);
    }
    ExecutableSlabSlot::drop_batch(even_slots);
}

#[test]
fn sixteen_small_kernels_share_single_slab_maintain_wx_and_execute_concurrently() {
    let arena = JitPageArena::new();
    let code = small_128_byte_ret_kernel(42);
    let mut slots: Vec<ExecutableSlabSlot> = Vec::with_capacity(16);
    let expected_cap = SLAB_SIZE.max(ffi::page_size());
    let expected_footprint = checked_align_up(128, slot_alignment()).expect("align 128");
    let slots_per_slab = expected_cap / expected_footprint;

    for i in 0..16usize {
        let slot = arena.alloc_exec(&code).expect("alloc 128-byte kernel in slab");
        assert_eq!(slot.len(), 128);
        assert_eq!(slot.footprint_bytes(), expected_footprint);
        assert_eq!(slot.slab_capacity_bytes(), expected_cap);
        assert_eq!((slot.as_ptr() as usize) % slot_alignment(), 0);
        if i > 0 && !i.is_multiple_of(slots_per_slab) {
            let prev_addr = slots[i - 1].as_ptr() as usize;
            assert_eq!(slot.as_ptr() as usize, prev_addr + expected_footprint);
        }
        slots.push(slot);
    }

    assert_eq!(arena.total_slab_allocations(), 16usize.div_ceil(slots_per_slab));
    #[cfg(feature = "std")]
    assert!(crate::sandbox::find_rwx_mappings().expect("scan maps").is_empty());

    let mut threads = Vec::with_capacity(16);
    for slot in &slots {
        let slot_clone = slot.clone();
        threads.push(std::thread::spawn(move || {
            // SAFETY: `small_128_byte_ret_kernel(42)` is a valid `extern "C" fn() -> u64`.
            let f: extern "C" fn() -> u64 = unsafe { std::mem::transmute(slot_clone.as_ptr()) };
            for _ in 0..64 {
                assert_eq!(f(), 42);
            }
        }));
    }
    for t in threads {
        t.join().expect("concurrent slab execution thread panicked");
    }
}

#[test]
fn freed_prefix_and_unallocated_tail_coalesce_without_new_slab_mmap() {
    let arena = JitPageArena::new();
    let sixty_kib = trap_filled_vec(60 * 1024);
    let sixty_two_kib = trap_filled_vec(62 * 1024);

    let slot_a = arena.alloc_exec(&sixty_kib).expect("alloc 60 KiB");
    assert_eq!(arena.total_slab_allocations(), 1);
    drop(slot_a);

    let _slot_b = arena.alloc_exec(&sixty_two_kib).expect("alloc 62 KiB in-place");
    assert_eq!(arena.total_slab_allocations(), 1);
}

#[test]
fn batch_with_links_direct_pcrel_sibling_calls_and_enforces_typed_cfi() {
    let arena = JitPageArena::new();
    let helper_kind = FunctionKind::user(3).expect("user slot 3 valid");
    assert_eq!(FunctionKind::user(8), None);

    #[cfg(target_arch = "x86_64")]
    let specs = [BatchSlotSpec::new(6), BatchSlotSpec::typed(6, helper_kind)];
    #[cfg(any(target_arch = "aarch64", target_arch = "riscv64"))]
    let specs = [BatchSlotSpec::new(4), BatchSlotSpec::typed(8, helper_kind)];
    #[cfg(target_arch = "s390x")]
    let specs = [BatchSlotSpec::new(6), BatchSlotSpec::typed(6, helper_kind)];

    // Slot 0 tail-jumps directly to Slot 1 via a PC-relative branch, and Slot 1 returns `77`.
    let slots = arena
        .try_alloc_exec_batch_with::<crate::RelocError, _>(&specs, |idx, dst, layout| {
            #[cfg(target_arch = "x86_64")]
            if idx == 0 {
                dst.copy_from_slice(&[0xE9, 0, 0, 0, 0, 0xCC]); // jmp rel32; int3
                crate::patch_x86_64_rel32(dst, 1, layout[0].addr(), layout[1].addr())?;
            } else {
                dst.copy_from_slice(&[0xB8, 77, 0, 0, 0, 0xC3]); // mov eax, 77; ret
            }
            #[cfg(target_arch = "aarch64")]
            if idx == 0 {
                dst.copy_from_slice(&0x1400_0000_u32.to_le_bytes()); // b #0
                crate::patch_aarch64_branch26(dst, 0, layout[0].addr(), layout[1].addr())?;
            } else {
                let movz = (0x5280_0000_u32 | (77_u32 << 5)).to_le_bytes();
                dst[0..4].copy_from_slice(&movz);
                dst[4..8].copy_from_slice(&[0xC0, 0x03, 0x5F, 0xD6]); // ret
            }
            #[cfg(target_arch = "riscv64")]
            if idx == 0 {
                dst.copy_from_slice(&0x0000_006F_u32.to_le_bytes()); // jal zero, #0
                crate::patch_riscv64_jal(dst, 0, layout[0].addr(), layout[1].addr())?;
            } else {
                let addi = (0x0000_0513_u32 | (77_u32 << 20)).to_le_bytes();
                dst[0..4].copy_from_slice(&addi);
                dst[4..8].copy_from_slice(&0x0000_8067_u32.to_le_bytes()); // ret
            }
            #[cfg(target_arch = "s390x")]
            if idx == 0 {
                let halfwords =
                    ((layout[1].addr() as isize - layout[0].addr() as isize) / 2) as i32;
                let disp = halfwords.to_be_bytes();
                dst.copy_from_slice(&[0xC0, 0xF4, disp[0], disp[1], disp[2], disp[3]]);
            // jg rel32
            } else {
                dst.copy_from_slice(&[0xA7, 0x29, 0x00, 77, 0x07, 0xFE]); // lghi %r2, 77; br %r14
            }
            Ok(())
        })
        .expect("linked batch publication must succeed");

    assert_eq!(slots[0].kind(), FunctionKind::JitEntry);
    assert_eq!(slots[1].kind(), helper_kind);
    assert_eq!(slots[1].resolve_verified(), Some(slots[1].as_ptr()));
    assert_eq!(slots[1].resolve_verified_typed(helper_kind), Some(slots[1].as_ptr()));
    assert_eq!(slots[1].resolve_verified_typed(FunctionKind::JitEntry), None);
    assert_eq!(slots[0].addr_range().len(), slots[0].as_bytes().len());

    let entry = slots[0].resolve_verified_typed(FunctionKind::JitEntry).expect("verified entry");
    // SAFETY: `slots[0]` tail-branches directly to `slots[1]`, which returns `77` in return reg.
    let caller: extern "C" fn() -> u32 = unsafe { std::mem::transmute(entry) };
    assert_eq!(caller(), 77);
}

#[test]
fn per_isolate_byte_budget_and_failed_init_rollback_reclaim_cleanly() {
    let std_cap = SLAB_SIZE.max(ffi::page_size());
    let arena = JitPageArena::with_max_bytes(std_cap);
    let code = small_128_byte_ret_kernel(9);

    let err = arena.try_alloc_exec_with(64, FunctionKind::ClosureEntry, |dst, _| {
        dst[0] = 0x90;
        Err("simulated relocation overflow")
    });
    assert!(matches!(err, Err(InitError::Init("simulated relocation overflow"))));

    let live_slot = arena.alloc_exec_typed(&code, FunctionKind::OsrEntry).expect("within cap");
    assert_eq!(live_slot.as_bytes(), &code);
    assert_eq!(arena.stats().live_slabs, 1);
    assert_eq!(arena.stats().live_slab_bytes, std_cap);

    // Requesting a second slab while `live_slot` holds the first must fail closed.
    let second = arena.alloc_exec(&trap_filled_vec(std_cap));
    assert!(matches!(second, Err(AllocError::BudgetExceeded { .. })));

    drop(live_slot);
    arena.release_unused_slabs();
    assert_eq!(arena.stats().live_slabs, 0);
    assert_eq!(arena.stats().live_slab_bytes, 0);
}

#[test]
fn oversized_and_normal_slabs_right_size_fast_cpt_and_preserve_resolution() {
    let arena = JitPageArena::new();
    let small = arena.alloc_exec(&small_128_byte_ret_kernel(7)).expect("normal slot");
    assert!(
        small.lease.slab.fast_cpt_len() <= 1_025,
        "normal slab fast_cpt must be bounded to <= 1,025 entries, got {}",
        small.lease.slab.fast_cpt_len()
    );
    assert!(
        small.lease.slab.fast_cpt_byte_size() <= 1_025 * 8,
        "normal slab fast_cpt must fit in <= 8 KiB, got {} bytes",
        small.lease.slab.fast_cpt_byte_size()
    );

    let std_cap = SLAB_SIZE.max(ffi::page_size());
    let oversized_len = std_cap + ffi::page_size();
    let mut big_code = trap_filled_vec(oversized_len);
    let kernel = small_128_byte_ret_kernel(55);
    big_code[..kernel.len()].copy_from_slice(&kernel);
    let big = arena.alloc_exec(&big_code).expect("oversized slot");
    assert_eq!(
        big.lease.slab.fast_cpt_len(),
        2,
        "oversized single-slot slab must allocate only 2 fast_cpt entries"
    );
    assert_eq!(big.resolve_verified(), Some(big.as_ptr()));
    // SAFETY: `big` starts with `small_128_byte_ret_kernel(55)` returning 55.
    let f: extern "C" fn() -> u64 = unsafe { std::mem::transmute(big.as_ptr()) };
    assert_eq!(f(), 55);
}

#[test]
fn panicking_init_in_single_and_batch_scrubs_traps_and_reclaims_spans() {
    let arena = JitPageArena::new();
    let anchor = arena.alloc_exec(&small_128_byte_ret_kernel(11)).expect("anchor slot");
    let backing = Arc::clone(&anchor.lease.slab);

    let mut panicked_rx: *const u8 = ptr::null();
    let single_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = arena.try_alloc_exec_with::<(), _>(64, FunctionKind::JitEntry, |dst, rx| {
            panicked_rx = rx;
            dst.fill(0x90);
            panic!("simulated single-slot init panic");
        });
    }));
    assert!(single_res.is_err(), "panic must propagate out of try_alloc_exec_with");
    assert!(!panicked_rx.is_null());
    assert_eq!(backing.pending_cpt.load(Ordering::Acquire), 0);

    // SAFETY: `anchor` keeps `backing`'s RX mapping alive and readable; `panicked_rx` lies inside.
    let scrubbed_single = unsafe { std::slice::from_raw_parts(panicked_rx, 64) };
    assert!(
        is_trap_scrubbed(scrubbed_single, 0),
        "panicking single init must trap-scrub partial bytes before releasing RX"
    );

    let reused = arena.alloc_exec(&trap_filled_vec(64)).expect("reuse panicked slot");
    assert_eq!(reused.as_ptr(), panicked_rx, "panicked span must be reclaimed into free list");
    assert_eq!(arena.total_slab_allocations(), 1);

    // Keep `reused` live so the 192-byte batch reserves the adjacent span cleanly, then panic
    // mid-batch after slot 0 has already been written with non-trap bytes.
    let specs = [BatchSlotSpec::new(64), BatchSlotSpec::new(64), BatchSlotSpec::new(64)];
    let mut batch_ptrs = [ptr::null(); 3];
    let batch_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = arena.try_alloc_exec_batch_with::<(), _>(&specs, |idx, dst, layout| {
            if idx == 0 {
                for (i, slot) in layout.iter().enumerate() {
                    batch_ptrs[i] = slot.rx_ptr;
                }
                dst.fill(0x90);
                Ok(())
            } else {
                dst.fill(0x90);
                panic!("simulated mid-batch init panic");
            }
        });
    }));
    assert!(batch_res.is_err(), "panic must propagate out of try_alloc_exec_batch_with");
    assert_eq!(backing.pending_cpt.load(Ordering::Acquire), 0);

    for (i, &p) in batch_ptrs.iter().enumerate() {
        assert!(!p.is_null());
        // SAFETY: `anchor` keeps `backing`'s RX mapping live and readable across all 3 slots.
        let bytes = unsafe { std::slice::from_raw_parts(p, 64) };
        assert!(is_trap_scrubbed(bytes, 0), "panicking batch init must trap-scrub slot {i}");
    }
    let reused_batch = arena.alloc_exec(&trap_filled_vec(192)).expect("reuse panicked batch span");
    assert_eq!(reused_batch.as_ptr(), batch_ptrs[0]);
    assert_eq!(arena.total_slab_allocations(), 1);
    drop(reused_batch);
    drop(reused);
}

#[test]
fn fast_cpt_pack_unpack_preserves_strict_provenance_and_rejects_aba() {
    use super::backing::{pack_fast_cpt_entry, unpack_fast_cpt_entry};
    use crate::sandbox::CodePointerTable;

    #[repr(align(64))]
    struct AlignedBuf([u8; 256]);

    let mut buf = AlignedBuf([0u8; 256]);
    buf.0[128] = 0x5A;
    let base_ptr = buf.0.as_ptr();
    // SAFETY: offset 128 lies inside the 256-byte `buf.0` allocation.
    let slot_ptr = unsafe { base_ptr.add(128) };

    let mut cpt = CodePointerTable::new(4);
    let h1 = cpt.try_register_code_typed(slot_ptr, FunctionKind::JitEntry).expect("register h1");
    let packed = pack_fast_cpt_entry(base_ptr, slot_ptr, h1).expect("aligned slot must pack");

    let resolved = unpack_fast_cpt_entry(base_ptr, packed, h1).expect("matching handle resolves");
    assert_eq!(resolved, slot_ptr);
    // Dereference through the reconstructed pointer to verify Miri strict provenance!
    // SAFETY: `resolved` points to `buf.0[128]` with provenance derived from `base_ptr`.
    assert_eq!(unsafe { *resolved }, 0x5A);

    // Revoke and recycle index -> new generation handle must not match old packed entry,
    // and old handle must not match new packed entry.
    assert!(cpt.revoke_handle(h1));
    let h2 = cpt.try_register_code_typed(slot_ptr, FunctionKind::JitEntry).expect("register h2");
    assert_eq!(unpack_fast_cpt_entry(base_ptr, packed, h2), None);
    let packed2 = pack_fast_cpt_entry(base_ptr, slot_ptr, h2).expect("gen-1 slot must pack");
    assert_eq!(unpack_fast_cpt_entry(base_ptr, packed2, h1), None);

    // Unaligned pointer and empty sentinel both fail closed.
    // SAFETY: offset 1 lies inside `buf.0`.
    let unaligned = unsafe { base_ptr.add(1) };
    assert_eq!(pack_fast_cpt_entry(base_ptr, unaligned, h2), None);
    assert_eq!(unpack_fast_cpt_entry(base_ptr, u64::MAX, h2), None);
}

#[test]
fn chunked_fast_cpt_resolves_indices_beyond_legacy_cap_lazily() {
    use super::backing::ChunkedFastCpt;

    let cpt = ChunkedFastCpt::new(2_048);
    // Cold table materializes zero 64-slot chunks.
    assert_eq!(cpt.allocated_entries(), 0);
    assert_eq!(cpt.load(1_500), Some(u64::MAX));
    // Publishing a single high index (> 1,025) allocates exactly one 64-entry chunk.
    assert!(cpt.store(1_500, 0x0000_1234_0000_5670));
    assert_eq!(cpt.allocated_entries(), 64);
    assert_eq!(cpt.load(1_500), Some(0x0000_1234_0000_5670));
    cpt.clear(1_500);
    assert_eq!(cpt.load(1_500), Some(u64::MAX));
    assert_eq!(cpt.load(2_048), None);
}

#[test]
fn aligned_word_trap_filler_handles_riscv64_ebreak_and_unaligned_edges() {
    // 4-byte aligned buffer fills exclusively with RISC-V `ebreak` (`0x0010_0073`).
    let mut aligned = [0xAA_u8; 12];
    fill_aligned_word_trap(&mut aligned, 0, RISCV64_EBREAK_BYTES, RISCV64_UNIMP_BYTE);
    let (chunks, remainder) = aligned.as_chunks::<4>();
    assert!(remainder.is_empty());
    for chunk in chunks {
        assert_eq!(*chunk, RISCV64_EBREAK_BYTES);
    }

    // Unaligned start offset `6` (e.g. after 6-byte payload) pads 2 bytes of `unimp` (`0x00`),
    // then 4-byte aligned `ebreak`, then 1 trailing byte of `unimp` (`0x00`).
    let mut unaligned = [0xAA_u8; 11];
    fill_aligned_word_trap(&mut unaligned, 6, RISCV64_EBREAK_BYTES, RISCV64_UNIMP_BYTE);
    assert_eq!(&unaligned[0..2], &[0x00, 0x00]);
    assert_eq!(&unaligned[2..6], &RISCV64_EBREAK_BYTES);
    assert_eq!(&unaligned[6..10], &RISCV64_EBREAK_BYTES);
    assert_eq!(&unaligned[10..11], &[0x00]);
}

#[test]
fn trailing_free_reclaim_prevents_premature_slab_retirement_and_tracks_max_free() {
    let arena = JitPageArena::new();
    let half = trap_filled_vec(32 * 1024);
    let tail_28k = trap_filled_vec(28 * 1024);

    // Anchor [0, 32 KiB) stays live; allocate [32 KiB, 60 KiB) then drop it.
    let anchor = arena.alloc_exec(&half).expect("alloc 32 KiB anchor");
    let backing = Arc::clone(&anchor.lease.slab);
    assert_eq!(backing.max_free_bytes(), 0);

    let temp_tail = arena.alloc_exec(&tail_28k).expect("alloc 28 KiB tail");
    drop(temp_tail);
    assert_eq!(backing.max_free_bytes(), 28 * 1024);

    // Next 32 KiB allocation doesn't fit in 28 KiB free range nor 4 KiB unallocated tail alone,
    // so `try_reclaim_trailing_free` rewinds `offset` from 60 KiB -> 32 KiB without a 2nd slab!
    let next_half = arena.alloc_exec(&half).expect("alloc 32 KiB after trailing reclaim");
    assert_eq!(arena.total_slab_allocations(), 1, "trailing reclaim must avoid retiring slab");
    assert_eq!(backing.max_free_bytes(), 0);
    assert_eq!(next_half.as_ptr().addr(), anchor.as_ptr().addr() + 32 * 1024);
    drop(next_half);
    drop(anchor);
}

#[test]
fn insert_coalesced_range_handles_all_four_adjacency_cases_in_place() {
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    // Isolated insertions (false, false).
    SlabBacking::insert_coalesced_for_test(&mut ranges, 256, 64);
    SlabBacking::insert_coalesced_for_test(&mut ranges, 0, 64);
    assert_eq!(ranges, vec![(0, 64), (256, 64)]);

    // Extend left neighbor in-place (true, false).
    SlabBacking::insert_coalesced_for_test(&mut ranges, 64, 64);
    assert_eq!(ranges, vec![(0, 128), (256, 64)]);

    // Extend right neighbor in-place (false, true).
    SlabBacking::insert_coalesced_for_test(&mut ranges, 192, 64);
    assert_eq!(ranges, vec![(0, 128), (192, 128)]);

    // Bridge left + right neighbors (true, true).
    SlabBacking::insert_coalesced_for_test(&mut ranges, 128, 64);
    assert_eq!(ranges, vec![(0, 320)]);
}

#[test]
fn drop_batch_groups_interleaved_multi_slab_slots_and_reclaims_retired_slabs() {
    let arena = JitPageArena::new();
    let chunk_20k = trap_filled_vec(20 * 1024);
    let mut live_anchors = Vec::new();
    let mut to_drop = Vec::new();
    let mut dropped_info = Vec::new();

    // Allocate across 3 distinct slabs (each 64 KiB holds 3 x 20 KiB = 60 KiB).
    for i in 0..9 {
        let mut body = chunk_20k.clone();
        let k = small_128_byte_ret_kernel((i + 10) as u8);
        body[..k.len()].copy_from_slice(&k);
        let slot = arena.alloc_exec(&body).expect("alloc 20 KiB slot");
        if i % 3 == 0 {
            live_anchors.push((slot, (i + 10) as u64));
        } else {
            dropped_info.push((Arc::clone(&slot.lease.slab), slot.handle()));
            to_drop.push(slot);
        }
    }
    assert_eq!(arena.total_slab_allocations(), 3);

    // Shuffle drop order so slots from slabs 0, 1, 2 are interleaved before `drop_batch`.
    to_drop.reverse();
    ExecutableSlabSlot::drop_batch(to_drop);

    for (slab, handle) in dropped_info {
        assert_eq!(slab.resolve_fast(handle, FunctionKind::JitEntry), None);
        assert!(slab.max_free_bytes() >= 40 * 1024);
    }
    for (anchor, expected) in &live_anchors {
        assert_eq!(anchor.resolve_verified(), Some(anchor.as_ptr()));
        // SAFETY: `anchor` begins with `small_128_byte_ret_kernel(expected)`.
        let f: extern "C" fn() -> u64 = unsafe { std::mem::transmute(anchor.as_ptr()) };
        assert_eq!(f(), *expected);
    }

    // Reallocate 6 x 20 KiB slots: all 6 must reuse the 3 existing slabs via `try_reuse_pooled_span`!
    let reused: Vec<_> =
        (0..6).map(|_| arena.alloc_exec(&chunk_20k).expect("reuse retired slab")).collect();
    assert_eq!(arena.total_slab_allocations(), 3);
    ExecutableSlabSlot::drop_batch(reused);
    drop(live_anchors);
}

#[test]
fn staging_model_and_slot_alignment_isolate_pages_on_single_va_targets() {
    use super::os_map::{
        active_staging_model, page_span_for_range, slot_alignment, SlabStagingModel,
        ACTIVE_STAGING_MODEL,
    };

    assert_eq!(SlabStagingModel::for_current_target(), ACTIVE_STAGING_MODEL);
    let align = slot_alignment();
    assert!(align.is_power_of_two());
    assert!(align.is_multiple_of(SLOT_ALIGN));
    match active_staging_model() {
        SlabStagingModel::DualVa | SlabStagingModel::PerThreadAprr => {
            assert_eq!(align, SLOT_ALIGN);
        }
        SlabStagingModel::SingleVaStrictMprotect => {
            assert_eq!(align, ffi::page_size().max(SLOT_ALIGN));
        }
    }

    for page_size in [4096usize, 16_384, 65_536] {
        assert_eq!(SlabStagingModel::DualVa.slot_alignment_for_page_size(page_size), SLOT_ALIGN);
        assert_eq!(
            SlabStagingModel::PerThreadAprr.slot_alignment_for_page_size(page_size),
            SLOT_ALIGN
        );
        let single_va_align =
            SlabStagingModel::SingleVaStrictMprotect.slot_alignment_for_page_size(page_size);
        assert_eq!(single_va_align, page_size.max(SLOT_ALIGN));

        // Adjacent independent slots on SingleVaStrictMprotect occupy strictly disjoint OS pages.
        let cap = SLAB_SIZE.max(page_size * 4);
        let s0_len = checked_align_up(16, single_va_align).expect("align s0");
        let s1_off = s0_len;
        let s1_len = checked_align_up(16, single_va_align).expect("align s1");
        let (p0_start, p0_len) = page_span_for_range(cap, 0, s0_len, page_size);
        let (p1_start, p1_len) = page_span_for_range(cap, s1_off, s1_len, page_size);
        assert_eq!(p0_start + p0_len, p1_start);
        assert!(p0_start + p0_len <= p1_start && p1_len >= page_size);
    }
}

#[test]
fn scrub_slot_runs_non_contiguous_runs_never_touch_intervening_live_pages() {
    use super::os_map::page_span_for_range;
    use std::sync::atomic::{AtomicBool, Ordering};

    let page = ffi::page_size();
    let cap = SLAB_SIZE.max(page * 4);

    // Coalescing merges contiguous runs but strictly preserves gaps over live intervening pages.
    let runs = [(page * 2, page), (0, page / 2), (page / 2, page / 2), (page * 4, 0)];
    let coalesced = SlabBacking::coalesce_contiguous_runs(&runs);
    assert_eq!(coalesced, vec![(0, page), (page * 2, page)]);
    let live_page = page..(page * 2);
    for &(off, len) in &coalesced {
        let (p_start, p_len) = page_span_for_range(cap, off, len, page);
        let p_end = p_start + p_len;
        assert!(
            p_end <= live_page.start || p_start >= live_page.end,
            "scrub run [{p_start}, {p_end}) must never overlap live page {live_page:?}"
        );
    }

    // Allocate 3 page-sized slots in one slab: [0, page), [page, 2*page), [2*page, 3*page).
    // Scrub slots 0 and 2 via `drop_batch` while another thread executes slot 1 continuously.
    let arena = JitPageArena::new();
    let make_page_kernel = |ret_val: u8| {
        let mut buf = trap_filled_vec(page);
        let k = small_128_byte_ret_kernel(ret_val);
        buf[..k.len()].copy_from_slice(&k);
        buf
    };
    let slot_a = arena.alloc_exec(&make_page_kernel(11)).expect("alloc page 0");
    let slot_b = arena.alloc_exec(&make_page_kernel(22)).expect("alloc page 1");
    let slot_c = arena.alloc_exec(&make_page_kernel(33)).expect("alloc page 2");
    assert_eq!(arena.total_slab_allocations(), 1);
    let ptr_a = slot_a.as_ptr();
    let ptr_c = slot_c.as_ptr();
    let backing = Arc::clone(&slot_b.lease.slab);

    let done = Arc::new(AtomicBool::new(false));
    let done_bg = Arc::clone(&done);
    let slot_b_bg = slot_b.clone();
    let runner = std::thread::spawn(move || {
        // SAFETY: `slot_b_bg` keeps the live middle page mapped RX and returns 22.
        let f: extern "C" fn() -> u64 = unsafe { std::mem::transmute(slot_b_bg.as_ptr()) };
        let mut calls = 0u64;
        while !done_bg.load(Ordering::Acquire) || calls < 1_000 {
            assert_eq!(f(), 22);
            calls += 1;
        }
    });

    ExecutableSlabSlot::drop_batch(vec![slot_a, slot_c]);
    done.store(true, Ordering::Release);
    runner.join().expect("concurrent middle-slot execution must never fault");

    // SAFETY: `backing` remains alive via `slot_b`; freed pages 0 and 2 must be trap-scrubbed.
    unsafe {
        assert!(is_trap_scrubbed(std::slice::from_raw_parts(ptr_a, page), 0));
        assert!(is_trap_scrubbed(std::slice::from_raw_parts(ptr_c, page), page * 2));
    }
    assert_eq!(slot_b.resolve_verified(), Some(slot_b.as_ptr()));
    drop(backing);
    drop(slot_b);
}

#[test]
fn coalesce_runs_in_place_handles_edge_cases() {
    let mut empty: [(usize, usize); 0] = [];
    assert_eq!(SlabBacking::coalesce_runs_in_place(&mut empty), &[]);

    let mut zeros = [(0, 0), (4096, 0), (8192, 0)];
    assert_eq!(SlabBacking::coalesce_runs_in_place(&mut zeros), &[]);

    let mut single = [(0, 0), (4096, 4096)];
    assert_eq!(SlabBacking::coalesce_runs_in_place(&mut single), &[(4096, 4096)]);

    // Overlapping, contained, adjacent, zero-len, and disjoint spans in unsorted order.
    let mut mixed =
        [(16384, 4096), (4096, 4096), (0, 8192), (2048, 1024), (8192, 4096), (12288, 0)];
    assert_eq!(SlabBacking::coalesce_runs_in_place(&mut mixed), &[(0, 12288), (16384, 4096)]);
}

#[test]
fn hot_and_cold_pool_classes_isolate_slabs_and_hot_skips_retired_holes() {
    let arena = JitPageArena::with_va_window(4 * 1024 * 1024).expect("va window");
    let info = arena.window_info().expect("window info");
    let small = small_128_byte_ret_kernel(7);

    let c1 = arena.alloc_exec_in_class(&small, SlabPoolClass::Cold).expect("c1");
    let h1 = arena.alloc_exec_in_class(&small, SlabPoolClass::Hot).expect("h1");
    let c2 = arena.alloc_exec_in_class(&small, SlabPoolClass::Cold).expect("c2");
    let h2 = arena.alloc_exec_in_class(&small, SlabPoolClass::Hot).expect("h2");

    assert_eq!(c1.slab_id(), c2.slab_id());
    assert_eq!(h1.slab_id(), h2.slab_id());
    assert_ne!(c1.slab_id(), h1.slab_id());
    assert_eq!(h2.as_ptr().addr(), h1.as_ptr().addr() + h1.footprint_bytes());

    // Retire both active slabs by allocating `release_unused_slabs`, leaving large free holes in
    // `retired_slabs` for both slabs (kept alive by `c1`/`h1`).
    arena.release_unused_slabs();
    let h3 = arena.alloc_exec_in_class(&small, SlabPoolClass::Hot).expect("h3");
    assert_ne!(h3.slab_id(), c1.slab_id(), "Hot must skip fragmented retired cold slab");
    assert_ne!(h3.slab_id(), h1.slab_id(), "Hot must skip fragmented retired hot slab");

    // Batched `Hot` allocations colocate onto the new active hot slab.
    let batch = arena
        .alloc_exec_batch_with_class(
            &[BatchSlotSpec::new(small.len()), BatchSlotSpec::new(small.len())],
            SlabPoolClass::Hot,
            |_, dst, _| dst.copy_from_slice(&small),
        )
        .expect("hot batch");
    assert_eq!(batch[0].slab_id(), h3.slab_id());
    assert_eq!(batch[1].slab_id(), h3.slab_id());

    // Meanwhile `Cold` still reuses free space in the retired slabs.
    let c3 = arena.alloc_exec_in_class(&small, SlabPoolClass::Cold).expect("c3");
    assert_eq!(c3.slab_id(), c1.slab_id());
    assert!(info.slab_capacity >= small.len());

    // `code_cache_flush` detaches both cold and hot active slabs cleanly.
    let qsbr = crate::qsbr::QsbrDomain::new();
    let mut all = vec![c1, c2, c3, h1, h2, h3];
    all.extend(batch);
    let report = arena.code_cache_flush(all, &qsbr, None);
    assert_eq!(report.live_slabs_after, 0);
}

#[test]
fn with_va_window_slab_size_supports_large_regions_and_pc_map() {
    let page = ffi::page_size();
    assert!(matches!(
        JitPageArena::with_va_window_slab_size(4 * 1024 * 1024, 0),
        Err(AllocError::Unsupported(_))
    ));
    assert!(matches!(
        JitPageArena::with_va_window_slab_size(4 * 1024 * 1024, page + 64),
        Err(AllocError::Unsupported(_))
    ));

    let slab_cap = (256 * 1024).max(page * 4);
    let expected_stride = crate::pc_map::slab_va_stride(slab_cap, page).expect("stride");
    let arena = JitPageArena::with_va_window_slab_size(expected_stride * 4, slab_cap)
        .expect("256 KiB slab window");
    let info = arena.window_info().expect("info");
    assert_eq!(info.slab_capacity, slab_cap);
    assert_eq!(info.slab_stride, expected_stride);
    assert_eq!(info.max_slabs, 4);

    // Single > 64 KiB slot fits directly inside the configured windowed slab.
    let big_len = 192 * 1024;
    let big = arena
        .alloc_exec_with_class(big_len, FunctionKind::JitEntry, SlabPoolClass::Hot, |dst, _| {
            let k = small_128_byte_ret_kernel(55);
            fill_trap_bytes(dst, 0);
            dst[..k.len()].copy_from_slice(&k);
        })
        .expect("192 KiB hot slot");
    assert_eq!(big.slab_capacity_bytes(), slab_cap);
    assert_eq!(big.slab_id(), Some(0));
    // SAFETY: `big` is a live RX kernel returning 55.
    let f: extern "C" fn() -> u64 = unsafe { std::mem::transmute(big.as_ptr()) };
    assert_eq!(f(), 55);

    // `HostPcMap` resolves offsets well past 64 KiB on contiguous VA-window hosts.
    let pc_map = arena.create_pc_map().transpose().expect("pc map");
    #[cfg(all(unix, not(all(target_os = "macos", target_arch = "aarch64"))))]
    assert!(pc_map.is_some(), "contiguous VA window must expose HostPcMap");
    if let Some(pc_map) = pc_map {
        let rec = crate::pc_map::TrapSiteRecord {
            native_end_off: big_len as u32,
            guest_pc: 0xDEAD_BEEF,
            pcode_sub_idx: 0,
            insns_retired_in_passage: 12,
            live_reg_flush_id: 0,
        };
        pc_map.insert_single_site(big.as_ptr().addr(), big_len, rec).expect("insert big");
        assert_eq!(pc_map.lookup(big.as_ptr().addr() + 128 * 1024), Some(rec));
    }

    // Batched > 64 KiB sibling slots also share a single 256 KiB slab.
    let specs = [BatchSlotSpec::new(96 * 1024), BatchSlotSpec::new(96 * 1024)];
    let batch = arena
        .alloc_exec_batch_with(&specs, |_, dst, _| fill_trap_bytes(dst, 0))
        .expect("batch of two 96 KiB slots");
    assert_eq!(batch[0].slab_id(), batch[1].slab_id());

    // Slots larger than the configured `slab_cap` still fail closed.
    assert!(matches!(
        arena.alloc_exec(&vec![0xCC_u8; slab_cap + page]),
        Err(AllocError::Unsupported(_))
    ));
    #[cfg(feature = "std")]
    assert!(crate::sandbox::find_rwx_mappings().expect("maps").is_empty());
}

#[test]
fn single_slab_budget_and_window_recycle_idle_opposite_class_cursor() {
    let page = ffi::page_size();
    let slab_cap = SLAB_SIZE.max(page);
    let kernel = small_128_byte_ret_kernel(19);

    // 1-slab byte-budgeted arena: Hot -> drop all -> Cold -> drop all -> Hot succeeds.
    let budgeted = JitPageArena::with_max_bytes(slab_cap);
    let hot = budgeted.alloc_exec_in_class(&kernel, SlabPoolClass::Hot).expect("hot 1");
    assert!(matches!(
        budgeted.alloc_exec_in_class(&kernel, SlabPoolClass::Cold),
        Err(AllocError::BudgetExceeded { .. })
    ));
    drop(hot);
    let cold = budgeted.alloc_exec_in_class(&kernel, SlabPoolClass::Cold).expect("cold after hot");
    drop(cold);
    let hot2 = budgeted.alloc_exec_in_class(&kernel, SlabPoolClass::Hot).expect("hot after cold");
    assert_eq!(budgeted.stats().live_slabs, 1);
    drop(hot2);

    // 1-slab contiguous VA window: same recycling invariant across Hot <-> Cold.
    let stride = crate::pc_map::slab_va_stride(slab_cap, page).expect("stride");
    let windowed = JitPageArena::with_va_window_slab_size(stride, slab_cap).expect("1-slab win");
    assert_eq!(windowed.window_info().expect("info").max_slabs, 1);
    let wh = windowed.alloc_exec_in_class(&kernel, SlabPoolClass::Hot).expect("win hot");
    drop(wh);
    let wc = windowed.alloc_exec_in_class(&kernel, SlabPoolClass::Cold).expect("win cold");
    assert_eq!(wc.slab_id(), Some(0));
    assert_eq!(windowed.window_allocated_slabs(), 1);
}

#[test]
fn single_executor_cert_refuses_global_online_rebind_and_multi_thread_latch() {
    // Global arena (`owner_thread_tag == 0`) permanently refuses certification.
    let global = JitPageArena::global();
    // SAFETY: verifying fail-closed refusal on the process-wide global arena.
    unsafe { global.certify_single_executor_owner() };
    global.bind_single_executor_thread();
    assert_eq!(global.budget.owner_thread_tag.load(Ordering::Acquire), 0);
    assert!(!global.budget.single_executor_certified.load(Ordering::Acquire));
    assert!(!global.budget.can_skip_cross_core_sync(None));

    // Rebinding while an attached QSBR worker is online is a safe no-op.
    let arena = JitPageArena::new();
    let qsbr = QsbrDomain::new();
    arena.attach_qsbr(&qsbr);
    // SAFETY: no code is executed from `arena` on any foreign thread during this test.
    unsafe { arena.certify_single_executor_owner() };
    let orig_tid = arena.budget.owner_thread_tag.load(Ordering::Acquire);
    let mut w = qsbr.register_worker();
    w.enter();
    let arena_ref = &arena;
    std::thread::scope(|s| {
        s.spawn(|| arena_ref.bind_single_executor_thread());
    });
    assert_eq!(arena.budget.owner_thread_tag.load(Ordering::Acquire), orig_tid);
    w.exit();
    drop(w);

    // Un-rebound foreign-thread allocation latches `ever_multi_thread` and prevents certification.
    let uncert = JitPageArena::new();
    let kernel = small_128_byte_ret_kernel(7);
    let _s0 = uncert.alloc_exec(&kernel).expect("main alloc");
    let uncert_ref = &uncert;
    std::thread::scope(|s| {
        s.spawn(|| {
            let _s1 = uncert_ref.alloc_exec(&kernel).expect("foreign alloc");
        });
    });
    assert!(uncert.budget.ever_multi_thread.load(Ordering::Acquire));
    // SAFETY: verifying fail-closed refusal after multi-thread access was already observed.
    unsafe { uncert.certify_single_executor_owner() };
    assert!(!uncert.budget.single_executor_certified.load(Ordering::Acquire));
    assert!(!uncert.budget.can_skip_cross_core_sync(None));
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
fn alloc_x86_jmp_tramp(arena: &JitPageArena, target_rx: usize) -> ExecutableSlabSlot {
    use crate::chaining::{encode_atomic_branch_word, BranchPatchKind};
    arena
        .alloc_exec_with(8, FunctionKind::JitEntry, |buf, rx| {
            buf[0..4].copy_from_slice(&[0x90, 0x90, 0x90, 0xe9]);
            let d =
                encode_atomic_branch_word(BranchPatchKind::X86Rel32, rx.addr() + 4, target_rx, 0)
                    .expect("rel32 disp");
            buf[4..8].copy_from_slice(&d.to_le_bytes());
        })
        .expect("tramp")
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[test]
fn single_executor_cert_unit_uncertified_handoff_and_second_qsbr_worker() {
    use crate::chaining::{BranchPatchKind, DirectChainEdge, ReverseChainList, WxPatchMode};
    use crate::ffi::SyncCoreOutcome;
    use std::sync::Barrier;

    let ready = Arc::new(Barrier::new(2));
    let done = Arc::new(Barrier::new(2));
    let r2 = Arc::clone(&ready);
    let d2 = Arc::clone(&done);
    let helper = std::thread::spawn(move || {
        r2.wait();
        d2.wait();
    });
    ready.wait();

    // (i) Uncertified arena with live background thread must NOT skip cross-core sync.
    let uncert =
        JitPageArena::with_va_window_mode(4 * 1024 * 1024, WxPatchMode::PersistentRw).expect("u");
    let u_a = uncert.alloc_exec(&small_128_byte_ret_kernel(1)).expect("u_a");
    let u_b = uncert.alloc_exec(&small_128_byte_ret_kernel(2)).expect("u_b");
    let u_t = alloc_x86_jmp_tramp(&uncert, u_a.as_ptr().addr());
    let u_out = u_t
        .patch_branch_atomic(4, BranchPatchKind::X86Rel32, u_b.as_ptr().addr())
        .expect("uncert patch");
    assert_ne!(u_out, SyncCoreOutcome::SingleWorkerSkip);

    // (ii) Certified arena + cross-thread `&mut`-style handoff via `bind_single_executor_thread`.
    let cert =
        JitPageArena::with_va_window_mode(4 * 1024 * 1024, WxPatchMode::PersistentRw).expect("c");
    let qsbr = QsbrDomain::new();
    cert.attach_qsbr(&qsbr);
    // SAFETY: `cert` is exclusively moved into the worker thread below and never executed on two
    // threads concurrently; the non-executing `helper` thread holds no reference to `cert`.
    unsafe { cert.certify_single_executor_owner() };
    let c_a = cert.alloc_exec(&small_128_byte_ret_kernel(11)).expect("c_a");
    let c_t = alloc_x86_jmp_tramp(&cert, c_a.as_ptr().addr());

    std::thread::spawn(move || {
        cert.bind_single_executor_thread();
        let c_b = cert.alloc_exec(&small_128_byte_ret_kernel(22)).expect("c_b");
        let out_patch = c_t
            .patch_branch_atomic(4, BranchPatchKind::X86Rel32, c_b.as_ptr().addr())
            .expect("cert patch");
        assert_eq!(out_patch, SyncCoreOutcome::SingleWorkerSkip);

        let chains: ReverseChainList<u64> = ReverseChainList::new();
        chains.register_direct_edge(
            42,
            DirectChainEdge {
                source_slot: c_t.clone(),
                patch_offset: 4,
                kind: BranchPatchKind::X86Rel32,
                fallback_rx_addr: c_a.as_ptr().addr(),
            },
        );
        let rep = chains.unchain_target_with_qsbr(&42, Some(&qsbr)).expect("cert unchain");
        assert_eq!(rep.sync_outcome, SyncCoreOutcome::SingleWorkerSkip);

        // (iii) 1st QSBR worker still skips; 2nd worker immediately re-enables membarrier.
        let _w1 = qsbr.register_worker();
        let out_one = c_t
            .patch_branch_atomic(4, BranchPatchKind::X86Rel32, c_b.as_ptr().addr())
            .expect("1-worker patch");
        assert_eq!(out_one, SyncCoreOutcome::SingleWorkerSkip);

        let _w2 = qsbr.register_worker();
        let out_two = c_t
            .patch_branch_atomic(4, BranchPatchKind::X86Rel32, c_a.as_ptr().addr())
            .expect("2-worker patch");
        assert_ne!(out_two, SyncCoreOutcome::SingleWorkerSkip);
    })
    .join()
    .expect("handoff thread");

    done.wait();
    helper.join().expect("helper thread");
}

#[test]
#[cfg(not(miri))]
fn release_rw_staging_ptes_toggle_and_modes_preserve_live_code() {
    use crate::chaining::WxPatchMode;

    for mode in [WxPatchMode::PersistentRw, WxPatchMode::StrictSeal] {
        let arena = JitPageArena::with_max_bytes_and_mode(usize::MAX, mode);
        assert!(!arena.release_retired_rw_ptes_enabled());
        assert_eq!(arena.release_rw_staging_ptes(), 0);

        let cold_code = small_128_byte_ret_kernel(37);
        let hot_code = small_128_byte_ret_kernel(53);
        let cold = arena.alloc_exec_in_class(&cold_code, SlabPoolClass::Cold).expect("cold");
        let hot = arena.alloc_exec_in_class(&hot_code, SlabPoolClass::Hot).expect("hot");

        let advised = arena.release_rw_staging_ptes();
        #[cfg(all(feature = "std", any(target_os = "linux", target_os = "android")))]
        assert_eq!(advised, 2 * arena.pooled_slab_capacity());
        #[cfg(not(all(feature = "std", any(target_os = "linux", target_os = "android"))))]
        assert_eq!(advised, 0);

        assert_eq!(cold.as_bytes(), cold_code);
        assert_eq!(hot.as_bytes(), hot_code);
        // SAFETY: `cold` and `hot` are live executable `extern "C" fn() -> u32` kernels.
        let call_cold: extern "C" fn() -> u32 = unsafe { core::mem::transmute(cold.as_ptr()) };
        // SAFETY: `hot` is a live executable `extern "C" fn() -> u32` kernel.
        let call_hot: extern "C" fn() -> u32 = unsafe { core::mem::transmute(hot.as_ptr()) };
        assert_eq!(call_cold(), 37);
        assert_eq!(call_hot(), 53);

        arena.set_release_retired_rw_ptes(true);
        assert!(arena.release_retired_rw_ptes_enabled());

        let slab_cap = arena.pooled_slab_capacity();
        let oversized = arena
            .alloc_exec_with(slab_cap + 4096, FunctionKind::JitEntry, |dst, _| dst.fill(0x42))
            .expect("oversized");
        let batch_specs = [BatchSlotSpec::new(slab_cap), BatchSlotSpec::new(slab_cap)];
        let batch = arena
            .alloc_exec_batch_with(&batch_specs, |idx, dst, _| {
                dst.fill(u8::try_from(idx + 0x11).expect("tag"));
            })
            .expect("batch");
        arena.release_unused_slabs();

        assert!(oversized.as_bytes().iter().all(|&b| b == 0x42));
        assert!(batch[0].as_bytes().iter().all(|&b| b == 0x11));
        assert!(batch[1].as_bytes().iter().all(|&b| b == 0x12));
        assert_eq!(call_cold(), 37);
        assert_eq!(call_hot(), 53);

        arena.set_release_retired_rw_ptes(false);
        assert!(!arena.release_retired_rw_ptes_enabled());
    }
}

#[test]
fn bounded_free_slab_pool_reuses_slabs_and_drains_on_flush_and_release() {
    let arena = JitPageArena::new();
    let slab_cap = arena.pooled_slab_capacity();
    let half = slab_cap / 2 + 64;
    let code = trap_filled_vec(half);

    // Allocate s1 (slab 1), then s2 (forces slab 1 into retired_slabs, allocates slab 2).
    let s1 = arena.alloc_exec_in_class(&code, SlabPoolClass::Hot).expect("s1");
    let s2 = arena.alloc_exec_in_class(&code, SlabPoolClass::Hot).expect("s2");
    assert!(!Arc::ptr_eq(&s1.lease.slab, &s2.lease.slab));
    let allocs_before = arena.total_slab_allocations();

    // Dropping s1 drops retired slab 1 into the bounded free pool (zero munmap).
    drop(s1);
    assert_eq!(arena.budget.free_pool_len(), 1);

    // s3 rotates off slab 2 and reuses pooled slab 1 with zero new OS slab allocations.
    let s3 = arena.alloc_exec_in_class(&code, SlabPoolClass::Hot).expect("s3");
    assert_eq!(arena.total_slab_allocations(), allocs_before);
    assert_eq!(arena.budget.free_pool_len(), 0);

    // Dropping everything and calling release_unused_slabs drains the pool to 0 live slabs.
    drop((s2, s3));
    arena.release_unused_slabs();
    assert_eq!(arena.budget.free_pool_len(), 0);
    assert_eq!(arena.stats().live_slabs, 0);

    // Cap check: rotating and dropping more than MAX_FREE_SLABS never exceeds MAX_FREE_SLABS.
    let mut live = Vec::new();
    for _ in 0..(MAX_FREE_SLABS + 4) {
        live.push(arena.alloc_exec_in_class(&code, SlabPoolClass::Hot).expect("fill"));
    }
    let first = live.drain(..(MAX_FREE_SLABS + 2)).collect::<Vec<_>>();
    drop(first);
    assert!(arena.budget.free_pool_len() <= MAX_FREE_SLABS);

    // code_cache_flush explicitly drains the reuse pool so live_slabs_after == 0.
    let qsbr = crate::qsbr::QsbrDomain::new();
    let report = arena.code_cache_flush(live, &qsbr, None);
    assert_eq!(report.live_slabs_after, 0);
    assert_eq!(arena.budget.free_pool_len(), 0);
}
