#![cfg(all(test, not(target_family = "wasm")))]

use std::collections::VecDeque;
#[cfg(all(not(miri), target_arch = "x86_64"))]
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
#[cfg(not(miri))]
use std::sync::Arc;
#[cfg(not(miri))]
use std::time::Duration;

use crate::{
    encode_atomic_branch_word, BranchPatchKind, ChainError, CodePointerTable, CompileCache,
    CptError, DirectMappedCache, FunctionKind,
};
#[cfg(not(miri))]
use crate::{
    ffi, find_rwx_mappings, slab_va_stride, AllocError, ChainTargetTable, DirectChainEdge,
    ExecutableSlabSlot, IndirectChainEdge, JitPageArena, QsbrDomain, ReverseChainList,
    TrapSiteRecord, WxPatchMode, DEFAULT_FLUSH_HIGH_WATER_BPS,
};
#[cfg(all(not(miri), target_arch = "x86_64"))]
use crate::{patch_branches_batched, PendingBranchPatch};

#[cfg(all(not(miri), target_arch = "x86_64"))]
fn emit_ret_u32(val: u32) -> [u8; 6] {
    let b = val.to_le_bytes();
    [0xb8, b[0], b[1], b[2], b[3], 0xc3] // mov eax, imm32; ret
}

#[cfg(all(not(miri), target_arch = "aarch64"))]
fn emit_ret_u32(val: u32) -> [u8; 12] {
    let lo = val & 0xffff;
    let hi = (val >> 16) & 0xffff;
    let movz: u32 = 0x5280_0000 | (lo << 5); // movz w0, #lo
    let movk: u32 = 0x72a0_0000 | (hi << 5); // movk w0, #hi, lsl #16
    let ret: u32 = 0xd65f_03c0; // ret
    let mut out = [0_u8; 12];
    out[0..4].copy_from_slice(&movz.to_le_bytes());
    out[4..8].copy_from_slice(&movk.to_le_bytes());
    out[8..12].copy_from_slice(&ret.to_le_bytes());
    out
}

#[cfg(all(not(miri), not(any(target_arch = "x86_64", target_arch = "aarch64"))))]
fn emit_ret_u32(_val: u32) -> [u8; 4] {
    let mut out = [0_u8; 4];
    crate::slab::fill_trap_bytes(&mut out, 0);
    out
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
fn emit_aligned_jmp_rel32(arena: &JitPageArena, target: usize) -> ExecutableSlabSlot {
    // 3x NOP (0x90) + 0xE9 puts disp32 at offset 4 (naturally 4-byte aligned inside 64B-aligned slot).
    arena
        .alloc_exec_with(8, FunctionKind::JitEntry, |buf, rx_ptr| {
            buf[0] = 0x90;
            buf[1] = 0x90;
            buf[2] = 0x90;
            buf[3] = 0xe9;
            let disp =
                encode_atomic_branch_word(BranchPatchKind::X86Rel32, rx_ptr.addr() + 4, target, 0)
                    .expect("initial rel32 within reach");
            buf[4..8].copy_from_slice(&disp.to_le_bytes());
        })
        .expect("alloc trampoline")
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
fn emit_indirect_table_jmp(
    arena: &JitPageArena,
    table: &ChainTargetTable,
    slot_idx: usize,
) -> ExecutableSlabSlot {
    // mov rax, imm64 (&table[slot_idx]); jmp qword ptr [rax]
    let entry_addr = table.as_ptr().wrapping_add(slot_idx).addr() as u64;
    let mut code = [0_u8; 12];
    code[0] = 0x48;
    code[1] = 0xb8;
    code[2..10].copy_from_slice(&entry_addr.to_le_bytes());
    code[10] = 0xff;
    code[11] = 0x20;
    arena.alloc_exec(&code).expect("alloc indirect trampoline")
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
unsafe fn call_u32_fn(ptr: *const u8) -> u32 {
    // SAFETY: caller guarantees `ptr` is a live `extern "C" fn() -> u32` inside an executable slot
    // pinned by a QSBR guard or live `ExecutableSlabSlot` clone.
    let f: extern "C" fn() -> u32 = unsafe { std::mem::transmute(ptr) };
    f()
}

#[cfg(not(miri))]
#[test]
fn standalone_and_windowed_slabs_use_power_of_two_stride_and_zero_rwx() {
    let page = ffi::page_size();
    let expected_stride = slab_va_stride(crate::slab::SLAB_SIZE.max(page), page).expect("stride");
    assert!(expected_stride.is_power_of_two());

    let standalone = ExecutableSlabSlot::new(&[0xc3]).expect("standalone slot");
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    assert_eq!(standalone.slab_va_stride_bytes(), crate::slab::SLAB_SIZE.max(page));
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    assert_eq!(standalone.slab_va_stride_bytes(), expected_stride);
    assert!(find_rwx_mappings().expect("maps").is_empty());

    for mode in [WxPatchMode::StrictSeal, WxPatchMode::PersistentRw] {
        // Reserve a full 128 MiB contiguous VA window (AArch64 ±128 MiB reach budget).
        let arena = JitPageArena::with_va_window_mode(128 * 1024 * 1024, mode).expect("va window");
        assert_eq!(arena.wx_patch_mode(), mode);
        let info = arena.window_info().expect("window info");
        assert_eq!(info.slab_stride, expected_stride);
        assert_eq!(info.stride_shift, expected_stride.trailing_zeros());
        assert_eq!(info.total_bytes, info.max_slabs * expected_stride);

        let pc_map = arena.create_pc_map().transpose().expect("pc map");
        #[cfg(all(unix, not(all(target_os = "macos", target_arch = "aarch64"))))]
        assert!(pc_map.is_some(), "contiguous VA window must expose HostPcMap");
        let big = vec![0x90_u8; info.slab_capacity - 64];
        let s0 = arena.alloc_exec(&big).expect("s0");
        let s1 = arena.alloc_exec(&big).expect("s1");
        assert_eq!(s0.slab_id(), Some(0));
        assert_eq!(s1.slab_id(), Some(1));

        // Oversized allocations exceeding slab capacity must fail closed inside a VA window.
        let too_big = vec![0x90_u8; info.slab_capacity + page];
        assert!(matches!(arena.alloc_exec(&too_big), Err(AllocError::Unsupported(_))));

        if let Some(pc_map) = pc_map {
            assert_eq!(s1.as_ptr().addr() - s0.as_ptr().addr(), expected_stride);
            let rec = TrapSiteRecord {
                native_end_off: 16,
                guest_pc: 0x1000_0040,
                pcode_sub_idx: 2,
                insns_retired_in_passage: 5,
                live_reg_flush_id: 1,
            };
            pc_map.insert_slot(s1.as_ptr().addr(), s1.len(), vec![rec]).expect("insert");
            assert_eq!(pc_map.lookup(s1.as_ptr().addr() + 4), Some(rec));
            // Guard page immediately preceding s1's RX body must return None.
            assert_eq!(pc_map.lookup(s1.as_ptr().addr() - 1), None);
        }
        assert!(find_rwx_mappings().expect("maps").is_empty());
    }
}

#[test]
fn branch_encoding_validates_alignment_range_and_aarch64_opcode_bits() {
    // Unaligned x86_64 disp32 must be rejected cleanly.
    assert!(matches!(
        encode_atomic_branch_word(BranchPatchKind::X86Rel32, 0x1001, 0x2000, 0),
        Err(ChainError::UnalignedSite { .. })
    ));
    // AArch64 B (0x1400_0000) and BL (0x9400_0000) preserve top 6 opcode bits.
    let b_word = encode_atomic_branch_word(
        BranchPatchKind::Aarch64Branch26,
        0x10_0000,
        0x10_0010,
        0x1400_0000,
    )
    .expect("aarch64 B");
    assert_eq!(u32::from_le(b_word), 0x1400_0004);

    let bl_word = encode_atomic_branch_word(
        BranchPatchKind::Aarch64Branch26,
        0x10_0010,
        0x10_0000,
        0x9400_0000,
    )
    .expect("aarch64 BL");
    assert_eq!(u32::from_le(bl_word), 0x9400_0000 | ((-4_i32 as u32) & 0x03ff_ffff));

    // Beyond ±128 MiB must fail closed.
    assert!(matches!(
        encode_atomic_branch_word(
            BranchPatchKind::Aarch64Branch26,
            0x1000_0000,
            0x1800_0000,
            0x1400_0000
        ),
        Err(ChainError::Reloc(_))
    ));
    // Unaligned AArch64 target must fail closed.
    assert!(matches!(
        encode_atomic_branch_word(
            BranchPatchKind::Aarch64Branch26,
            0x1000_0000,
            0x1000_0002,
            0x1400_0000
        ),
        Err(ChainError::UnalignedSite { .. })
    ));
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[test]
fn live_patch_reverse_chain_and_qsbr_defer_trap_scrub_until_quiescent() {
    for mode in [WxPatchMode::StrictSeal, WxPatchMode::PersistentRw] {
        let arena = JitPageArena::with_va_window_mode(2 * 1024 * 1024, mode).expect("window");
        let stub = arena.alloc_exec(&emit_ret_u32(11)).expect("stub");
        let target = arena.alloc_exec(&emit_ret_u32(42)).expect("target");
        let target_rx = target.as_ptr();
        let entry = emit_aligned_jmp_rel32(&arena, stub.as_ptr().addr());

        // Reject out-of-bounds and unaligned patch offsets without mutating bytes.
        let before = entry.read_u32_atomic(4).expect("word");
        assert!(matches!(
            entry.patch_branch_atomic(6, BranchPatchKind::X86Rel32, target_rx.addr()),
            Err(ChainError::OutOfBounds { .. })
        ));
        assert!(matches!(
            entry.patch_branch_atomic(1, BranchPatchKind::X86Rel32, target_rx.addr()),
            Err(ChainError::UnalignedSite { .. })
        ));
        assert_eq!(entry.read_u32_atomic(4), Some(before));

        // SAFETY: `entry` jumps to live `stub` returning 11.
        assert_eq!(unsafe { call_u32_fn(entry.as_ptr()) }, 11);

        let chains: ReverseChainList<u64> = ReverseChainList::new();
        let table = Arc::new(ChainTargetTable::new(4, stub.as_ptr().addr() as u64));
        let ind_entry = emit_indirect_table_jmp(&arena, &table, 2);

        entry
            .patch_branch_atomic(4, BranchPatchKind::X86Rel32, target_rx.addr())
            .expect("chain direct");
        chains.register_direct_edge(
            0x4000,
            DirectChainEdge {
                source_slot: entry.clone(),
                patch_offset: 4,
                kind: BranchPatchKind::X86Rel32,
                fallback_rx_addr: stub.as_ptr().addr(),
            },
        );
        assert!(table.set(2, target_rx.addr() as u64));
        chains.register_indirect_edge(
            0x4000,
            IndirectChainEdge {
                table: Arc::clone(&table),
                index: 2,
                fallback_rx_addr: stub.as_ptr().addr() as u64,
            },
        );
        assert_eq!(chains.incoming_counts(&0x4000), (1, 1));
        // SAFETY: both entries now execute live `target` returning 42.
        assert_eq!(unsafe { call_u32_fn(entry.as_ptr()) }, 42);
        // SAFETY: indirect entry targets live `target` returning 42.
        assert_eq!(unsafe { call_u32_fn(ind_entry.as_ptr()) }, 42);

        let qsbr = QsbrDomain::new();
        let mut worker = qsbr.register_worker();
        worker.enter();

        // Keep a temporary clone across `unchain_and_retire` to assert CPT handle is revoked
        // *immediately*, then drop the clone while `qsbr` still pins the final `Arc<SlotLease>`.
        let probe = target.clone();
        assert_eq!(probe.resolve_verified(), Some(target_rx));
        let report = chains.unchain_and_retire(&0x4000, target, &qsbr).expect("unchain");
        assert_eq!(probe.resolve_verified(), None, "CPT handle must be revoked immediately");
        drop(probe);
        assert_eq!(report.direct_unchained, 1);
        assert_eq!(report.indirect_unchained, 1);
        assert_eq!(chains.incoming_counts(&0x4000), (0, 0));
        // Both direct & indirect callers immediately observe fallback `stub` (11).
        // SAFETY: unchained entries jump back to live `stub`.
        assert_eq!(unsafe { call_u32_fn(entry.as_ptr()) }, 11);
        // SAFETY: indirect slot reset to live `stub`.
        assert_eq!(unsafe { call_u32_fn(ind_entry.as_ptr()) }, 11);
        // Code bytes remain intact while `worker` is online!
        assert_eq!(qsbr.try_reclaim(), 0);
        // SAFETY: `worker` pins the QSBR epoch so `target_rx` has NOT been scrubbed yet.
        assert_eq!(unsafe { call_u32_fn(target_rx) }, 42);

        // Once worker crosses a quiescent safepoint, trap-scrubbing (`0xCC`) executes!
        worker.quiescent();
        assert_eq!(qsbr.try_reclaim(), 1);
        // SAFETY: slab stays alive via `stub`; first byte of reclaimed `target` is now `0xCC`.
        assert_eq!(unsafe { *target_rx }, 0xCC);
        assert!(find_rwx_mappings().expect("maps").is_empty());
    }
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[test]
fn mttcg_concurrent_patch_unchain_qsbr_and_flush_stress() {
    let page = ffi::page_size();
    let stride = slab_va_stride(crate::slab::SLAB_SIZE.max(page), page).expect("stride");
    let arena = Arc::new(
        JitPageArena::with_va_window_mode(16 * stride, WxPatchMode::PersistentRw).expect("window"),
    );
    let stub = arena.alloc_exec(&emit_ret_u32(7)).expect("stub");
    let table = Arc::new(ChainTargetTable::new(1, stub.as_ptr().addr() as u64));
    let direct_tramp = emit_aligned_jmp_rel32(&arena, stub.as_ptr().addr());
    let ind_tramp = emit_indirect_table_jmp(&arena, &table, 0);
    let qsbr = QsbrDomain::new();
    let chains: Arc<ReverseChainList<u64>> = Arc::new(ReverseChainList::new());
    let stop = Arc::new(AtomicBool::new(false));
    let total_calls = Arc::new(AtomicUsize::new(0));

    let mut threads = Vec::new();
    for _ in 0..4 {
        let q = qsbr.clone();
        let d_ptr = direct_tramp.clone();
        let i_ptr = ind_tramp.clone();
        let st = Arc::clone(&stop);
        let calls = Arc::clone(&total_calls);
        threads.push(std::thread::spawn(move || {
            let mut guard = q.register_worker();
            guard.enter();
            let mut local = 0_usize;
            while !st.load(Ordering::Relaxed) {
                // SAFETY: `d_ptr`/`i_ptr` target either `stub` (7) or a live/QSBR-pinned target (100..).
                let vd = unsafe { call_u32_fn(d_ptr.as_ptr()) };
                // SAFETY: `i_ptr` loads from `ChainTargetTable` returning 7 or >= 100.
                let vi = unsafe { call_u32_fn(i_ptr.as_ptr()) };
                assert!(vd == 7 || vd >= 100, "unexpected direct return {vd}");
                assert!(vi == 7 || vi >= 100, "unexpected indirect return {vi}");
                local += 2;
                if local.is_multiple_of(32) {
                    guard.quiescent();
                }
            }
            guard.exit();
            calls.fetch_add(local, Ordering::Relaxed);
        }));
    }

    for iter in 0_u32..160 {
        let key = u64::from(iter);
        let target = arena.alloc_exec(&emit_ret_u32(100 + iter)).expect("target");
        let patch = PendingBranchPatch {
            source_slot: direct_tramp.clone(),
            patch_offset: 4,
            kind: BranchPatchKind::X86Rel32,
            target_rx_addr: target.as_ptr().addr(),
        };
        patch_branches_batched(&[patch]).expect("batched patch");
        chains.register_direct_edge(
            key,
            DirectChainEdge {
                source_slot: direct_tramp.clone(),
                patch_offset: 4,
                kind: BranchPatchKind::X86Rel32,
                fallback_rx_addr: stub.as_ptr().addr(),
            },
        );
        table.set(0, target.as_ptr().addr() as u64);
        chains.register_indirect_edge(
            key,
            IndirectChainEdge {
                table: Arc::clone(&table),
                index: 0,
                fallback_rx_addr: stub.as_ptr().addr() as u64,
            },
        );
        std::thread::yield_now();
        chains.unchain_and_retire(&key, target, &qsbr).expect("unchain_and_retire");
        let _reclaimed = qsbr.try_reclaim();
    }

    stop.store(true, Ordering::Release);
    for t in threads {
        t.join().expect("reader thread clean");
    }
    assert!(total_calls.load(Ordering::Relaxed) > 0);
    let (_, flush) = arena
        .code_cache_flush_chained(&chains, vec![direct_tramp, ind_tramp, stub], &qsbr, None)
        .expect("flush");
    assert_eq!(flush.occupancy_bps_after, 0);
    assert_eq!(flush.live_slabs_after, 0);
    assert!(find_rwx_mappings().expect("maps").is_empty());
}

#[cfg(not(miri))]
#[test]
fn code_cache_flush_triggers_at_90_percent_and_reclaims_va_window() {
    let page = ffi::page_size();
    let stride = slab_va_stride(crate::slab::SLAB_SIZE.max(page), page).expect("stride");
    let arena = JitPageArena::with_va_window(10 * stride).expect("10-slab window");
    let info = arena.window_info().expect("info");
    let pc_map = arena.create_pc_map().transpose().expect("pc map");
    #[cfg(all(unix, not(all(target_os = "macos", target_arch = "aarch64"))))]
    assert!(pc_map.is_some(), "contiguous VA window must expose HostPcMap");
    let qsbr = QsbrDomain::new();

    let payload = vec![0x90_u8; info.slab_capacity - 64];
    let mut live_slots = Vec::new();
    for i in 0_u64..9 {
        assert!(!arena.needs_flush(DEFAULT_FLUSH_HIGH_WATER_BPS));
        let slot = arena.alloc_exec(&payload).expect("alloc slab");
        if let Some(ref map) = pc_map {
            map.insert_slot(
                slot.as_ptr().addr(),
                slot.len(),
                vec![TrapSiteRecord {
                    native_end_off: 8,
                    guest_pc: 0x8000 + i * 0x100,
                    pcode_sub_idx: 0,
                    insns_retired_in_passage: 1,
                    live_reg_flush_id: 0,
                }],
            )
            .expect("insert pc");
        }
        live_slots.push(slot);
    }
    assert_eq!(arena.window_occupancy_bps(), 9_000);
    assert!(arena.needs_flush(DEFAULT_FLUSH_HIGH_WATER_BPS));

    let sample_addr = live_slots[0].as_ptr().addr();
    let report = arena
        .code_cache_flush_timeout(live_slots, &qsbr, pc_map.as_ref(), Duration::from_secs(2))
        .expect("flush completed");
    assert_eq!(report.slots_retired, 9);
    assert_eq!(report.occupancy_bps_before, 9_000);
    assert_eq!(report.occupancy_bps_after, 0);
    assert_eq!(report.live_slabs_after, 0);
    if let Some(ref map) = pc_map {
        assert_eq!(map.lookup(sample_addr), None);
    }
    assert!(!arena.needs_flush(DEFAULT_FLUSH_HIGH_WATER_BPS));

    // All 10 VA window slots are immediately reusable via FIFO recycling after flush.
    let mut refilled = Vec::with_capacity(10);
    for _ in 0..10 {
        refilled.push(arena.alloc_exec(&payload).expect("reused slot after flush"));
    }
    assert!(refilled[0].slab_id().is_some_and(|id| id < 9));
    assert_eq!(arena.window_occupancy_bps(), 10_000);
    assert!(matches!(arena.alloc_exec(&payload), Err(AllocError::BudgetExceeded { .. })));
    assert!(find_rwx_mappings().expect("maps").is_empty());
}

#[cfg(not(miri))]
#[test]
fn membarrier_registration_and_sync_core_are_idempotent() {
    let first = ffi::register_private_expedited_sync_core();
    let second = ffi::register_private_expedited_sync_core();
    assert_eq!(first, second);
    // SAFETY: `None` requests only cross-thread core serialization with no raw pointer range.
    let outcome = unsafe { ffi::sync_core_all_threads(None) };
    if first {
        assert_eq!(outcome, Ok(crate::SyncCoreOutcome::Membarrier));
    } else if ffi::is_process_single_threaded() {
        assert_eq!(outcome, Ok(crate::SyncCoreOutcome::SingleWorkerSkip));
    } else {
        assert!(outcome.is_err(), "multi-threaded sync_core_all_threads must fail loudly");
    }
}

#[cfg(not(miri))]
#[test]
fn code_cache_flush_preserves_pc_map_during_grace_period_and_concurrent_slots() {
    let page = ffi::page_size();
    let stride = slab_va_stride(crate::slab::SLAB_SIZE.max(page), page).expect("stride");
    let arena = JitPageArena::with_va_window(4 * stride).expect("4-slab window");
    let info = arena.window_info().expect("info");
    let pc_map = arena.create_pc_map().transpose().expect("pc map").map(Arc::new);
    #[cfg(all(unix, not(all(target_os = "macos", target_arch = "aarch64"))))]
    assert!(pc_map.is_some(), "contiguous VA window must expose HostPcMap");
    let qsbr = QsbrDomain::new();

    let payload = vec![0x90_u8; info.slab_capacity - 64];
    let old_slot = arena.alloc_exec(&payload).expect("old slot");
    let old_addr = old_slot.as_ptr().addr();
    let old_rec = TrapSiteRecord {
        native_end_off: 16,
        guest_pc: 0x1_0000,
        pcode_sub_idx: 0,
        insns_retired_in_passage: 1,
        live_reg_flush_id: 0,
    };
    if let Some(ref map) = pc_map {
        map.insert_slot(old_addr, old_slot.len(), vec![old_rec]).expect("insert old");
    }

    let mut worker = qsbr.register_worker();
    worker.enter();

    // Flush times out while worker is still online: `old_rec` MUST stay intact in `pc_map`.
    let res = arena.code_cache_flush_shared_pc_map(
        vec![old_slot],
        &qsbr,
        pc_map.clone(),
        Duration::from_millis(5),
    );
    assert!(res.is_err(), "online worker must block flush completion");
    if let Some(ref map) = pc_map {
        assert_eq!(
            map.lookup(old_addr),
            Some(old_rec),
            "pc_map entry must remain live while an online worker executes retiring code"
        );
    }

    // Concurrent new allocation placed into a fresh slab must survive deferred eviction of `old`.
    let new_slot = arena.alloc_exec(&payload).expect("new slot");
    let new_addr = new_slot.as_ptr().addr();
    assert_ne!(new_addr, old_addr);
    let new_rec = TrapSiteRecord {
        native_end_off: 16,
        guest_pc: 0x2_0000,
        pcode_sub_idx: 1,
        insns_retired_in_passage: 2,
        live_reg_flush_id: 3,
    };
    if let Some(ref map) = pc_map {
        map.insert_slot(new_addr, new_slot.len(), vec![new_rec]).expect("insert new");
    }

    worker.quiescent();
    assert_eq!(qsbr.try_reclaim(), 1);
    if let Some(ref map) = pc_map {
        assert_eq!(map.lookup(old_addr), None, "retired slot removed after grace period");
        assert_eq!(map.lookup(new_addr), Some(new_rec), "concurrent new slot preserved");
    }
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[test]
fn patch_branches_batched_partial_failure_syncs_earlier_slab_and_returns_err() {
    let page = ffi::page_size();
    let stride = slab_va_stride(crate::slab::SLAB_SIZE.max(page), page).expect("stride");
    let arena = JitPageArena::with_va_window(4 * stride).expect("window");
    let info = arena.window_info().expect("info");
    let stub0 = arena.alloc_exec(&emit_ret_u32(11)).expect("stub0");
    let target0 = arena.alloc_exec(&emit_ret_u32(77)).expect("target0");
    let tramp0 = emit_aligned_jmp_rel32(&arena, stub0.as_ptr().addr());
    // Fill remaining space in slab 0 (3 * 64 B already used) so slab-1 slots land on slab 1.
    let _filler = arena.alloc_exec(&vec![0x90_u8; info.slab_capacity - 192]).expect("filler");
    let stub1 = arena.alloc_exec(&emit_ret_u32(11)).expect("stub1");
    let target1 = arena.alloc_exec(&emit_ret_u32(77)).expect("target1");
    let tramp1 = emit_aligned_jmp_rel32(&arena, stub1.as_ptr().addr());
    assert_ne!(tramp0.slab_id(), tramp1.slab_id());

    let ((first, first_tgt), (second, second_tgt)) =
        if tramp0.slab_identity() < tramp1.slab_identity() {
            ((tramp0, target0), (tramp1, target1))
        } else {
            ((tramp1, target1), (tramp0, target0))
        };
    let err = patch_branches_batched(&[
        PendingBranchPatch {
            source_slot: first.clone(),
            patch_offset: 4,
            kind: BranchPatchKind::X86Rel32,
            target_rx_addr: first_tgt.as_ptr().addr(),
        },
        PendingBranchPatch {
            source_slot: second,
            patch_offset: 6, // out of bounds (len = 8)
            kind: BranchPatchKind::X86Rel32,
            target_rx_addr: second_tgt.as_ptr().addr(),
        },
    ]);
    assert!(matches!(err, Err(ChainError::OutOfBounds { .. })));
    // SAFETY: first slab was already serialized and jumps to live `target` returning 77.
    assert_eq!(unsafe { call_u32_fn(first.as_ptr()) }, 77);
}

#[test]
fn fifo_cpt_avoids_generation_exhaustion_over_10k_cycles() {
    use core::ptr::without_provenance;

    const POOL: usize = 64;
    let mut cpt = CodePointerTable::new(POOL);
    assert_eq!(
        cpt.try_register_code_typed(without_provenance(0x1000), FunctionKind::Invalid),
        Err(CptError::InvalidKind)
    );

    let mut live = VecDeque::with_capacity(POOL);
    for i in 0..POOL {
        let h = cpt
            .try_register_code_typed(without_provenance(0x1000 + i * 16), FunctionKind::JitEntry)
            .expect("seed");
        live.push_back(h);
    }
    assert_eq!(
        cpt.try_register_code_typed(without_provenance(0x9000), FunctionKind::JitEntry),
        Err(CptError::CapacityExhausted { capacity: POOL })
    );

    // Revoke all 64 slots so the FIFO queue has depth 64; LIFO would burn out slot 64 in 255 steps!
    while let Some(old) = live.pop_front() {
        assert!(cpt.revoke_handle(old));
    }
    // 12,000 single-slot alloc/revoke cycles (128 under Miri): FIFO spreads wear (< 255 -> 0 retired!).
    let cycles = if cfg!(miri) { 128_usize } else { 12_000 };
    for step in 0_usize..cycles {
        let ptr = without_provenance::<u8>(0x10_0000 + step * 8);
        let h = cpt.try_register_code_typed(ptr, FunctionKind::JitEntry).expect("cycle");
        assert_eq!(cpt.get_code_ptr_typed(h, FunctionKind::JitEntry), Some(ptr));
        assert!(cpt.revoke_handle(h));
        assert_eq!(cpt.get_code_ptr_typed(h, FunctionKind::JitEntry), None);
    }
    assert_eq!(cpt.retired_count(), 0, "FIFO must avoid u8::MAX wear on 12k single-slot churn");
    assert_eq!(cpt.table_len(), POOL + 1);
}

#[test]
fn compile_cache_remove_batch_single_epoch_bump_and_l1_selective_invalidate() {
    let cache: CompileCache<u64, u64> = CompileCache::new(64);
    for i in 0_u64..32 {
        cache.insert(i.wrapping_mul(0x9e37_79b9_7f4a_7c15), i, i * 10);
    }
    let epoch_before = cache.epoch();
    let batch: Vec<(u64, u64)> =
        (0_u64..24).map(|i| (i.wrapping_mul(0x9e37_79b9_7f4a_7c15), i)).collect();
    let removed = cache.remove_batch(&batch);
    assert_eq!(removed.len(), 24);
    assert_eq!(
        cache.epoch(),
        epoch_before + 1,
        "remove_batch must coalesce N removals into a single epoch increment"
    );
    // Missing batch must not bump epoch.
    assert!(cache.remove_batch(&batch).is_empty());
    assert_eq!(cache.epoch(), epoch_before + 1);
    for i in 24_u64..32 {
        assert_eq!(cache.get(i.wrapping_mul(0x9e37_79b9_7f4a_7c15), &i), Some(i * 10));
    }

    let mut l1: DirectMappedCache<u64, u64, 16> = DirectMappedCache::new();
    // Guest PCs on page 0x1000 vs page 0x2000.
    l1.insert(1, 0x1004, 100);
    l1.insert(2, 0x1080, 101);
    l1.insert(3, 0x2004, 200);
    assert_eq!(l1.invalidate_where(|&pc| (pc & !0xfff) == 0x1000), 2);
    assert_eq!(l1.get_by(1, |&k| k == 0x1004), None);
    assert_eq!(l1.get_by(2, |&k| k == 0x1080), None);
    assert_eq!(l1.get_by(3, |&k| k == 0x2004), Some(200));
}

#[cfg(not(miri))]
#[test]
fn chaining_alignment_and_zero_alloc_stack_fast_paths() {
    assert!(std::mem::align_of::<ChainTargetTable>() >= 64);
    assert!(std::mem::align_of::<crate::HostPcMap>() >= 64);
    assert!(std::mem::align_of::<DirectMappedCache<u64, u64, 16>>() >= 64);

    let tbl = ChainTargetTable::new(8, 0x1111);
    assert_eq!(tbl.get(3), Some(0x1111));
    assert!(tbl.set(3, 0x2222));
    assert_eq!(tbl.get(3), Some(0x2222));
    assert!(!tbl.set(99, 0x3333));

    #[cfg(target_arch = "x86_64")]
    {
        use crate::chaining::patch_branch_atomic_fast;
        // 3 NOPs + `jmp rel32` (0xE9 at offset 3 => 4-byte disp32 aligned at offset 4).
        let stub = [0x90, 0x90, 0x90, 0xE9, 0x00, 0x00, 0x00, 0x00];
        let target_a = [0xB8, 0x0A, 0x00, 0x00, 0x00, 0xC3]; // mov eax, 10; ret
        let target_b = [0xB8, 0x14, 0x00, 0x00, 0x00, 0xC3]; // mov eax, 20; ret
        let arena = JitPageArena::with_va_window_mode(2 * 1024 * 1024, WxPatchMode::PersistentRw)
            .expect("persistent rw arena");
        let dst_a = arena.alloc_exec(&target_a).expect("dst_a");
        let dst_b = arena.alloc_exec(&target_b).expect("dst_b");
        let src_slots: Vec<ExecutableSlabSlot> =
            (0..4).map(|_| arena.alloc_exec(&stub).expect("src")).collect();

        // Single-edge zero-alloc fast path.
        let p0 = PendingBranchPatch {
            source_slot: src_slots[0].clone(),
            patch_offset: 4,
            kind: BranchPatchKind::X86Rel32,
            target_rx_addr: dst_a.as_ptr() as usize,
        };
        let _ = patch_branch_atomic_fast(&p0).expect("single fast patch");
        // SAFETY: `src_slots[0]` contains valid x86_64 NOPs + jmp rel32 to `mov eax, 10; ret`.
        let f0: extern "C" fn() -> u32 = unsafe { std::mem::transmute(src_slots[0].as_ptr()) };
        assert_eq!(f0(), 10);

        // Multi-edge stack fast path (len = 4 <= 16).
        let batch: Vec<PendingBranchPatch> = src_slots
            .iter()
            .map(|s| PendingBranchPatch {
                source_slot: s.clone(),
                patch_offset: 4,
                kind: BranchPatchKind::X86Rel32,
                target_rx_addr: dst_b.as_ptr() as usize,
            })
            .collect();
        let _ = patch_branches_batched(&batch).expect("stack batch patch");
        for s in &src_slots {
            // SAFETY: each slot now jumps to `mov eax, 20; ret`.
            let f: extern "C" fn() -> u32 = unsafe { std::mem::transmute(s.as_ptr()) };
            assert_eq!(f(), 20);
        }
        assert!(find_rwx_mappings().expect("maps").is_empty());
    }
}

#[cfg(not(miri))]
#[test]
fn failed_unchain_retains_edges_and_quarantines_slot_without_qsbr_scrub() {
    let arena = JitPageArena::with_va_window_mode(2 * 1024 * 1024, WxPatchMode::PersistentRw)
        .expect("arena");
    let pred = arena.alloc_exec(&emit_ret_u32(1)).expect("pred");
    let target_slot = arena.alloc_exec(&emit_ret_u32(77)).expect("target");
    let target_probe = target_slot.clone();
    let table = std::sync::Arc::new(ChainTargetTable::new(4, 0xdead));
    let target_addr = target_slot.as_ptr() as u64;
    table.set(1, target_addr);

    let chains: ReverseChainList<u64> = ReverseChainList::new();
    // Register a deliberately out-of-bounds direct edge so unchaining fails deterministically.
    chains.register_direct_edge(
        0x4000,
        DirectChainEdge {
            source_slot: pred,
            patch_offset: 1024,
            kind: BranchPatchKind::X86Rel32,
            fallback_rx_addr: 0x1000,
        },
    );
    chains.register_indirect_edge(
        0x4000,
        IndirectChainEdge {
            table: std::sync::Arc::clone(&table),
            index: 1,
            fallback_rx_addr: 0x55,
        },
    );

    let qsbr = QsbrDomain::new();
    let res = chains.unchain_and_retire(&0x4000, target_slot, &qsbr);
    #[cfg(any(
        target_os = "linux",
        target_os = "android",
        target_os = "freebsd",
        target_os = "windows"
    ))]
    assert!(matches!(res, Err(ChainError::OutOfBounds { .. })));
    #[cfg(not(any(
        target_os = "linux",
        target_os = "android",
        target_os = "freebsd",
        target_os = "windows"
    )))]
    assert!(matches!(res, Err(ChainError::Alloc(AllocError::Unsupported(_)))));
    // Finding #4: edges MUST stay tracked, slot MUST be quarantined (not passed to QSBR),
    // and its forward-edge CPT handle MUST be revoked.
    assert_eq!(chains.incoming_counts(&0x4000), (1, 1));
    assert_eq!(chains.quarantined_count(), 1);
    assert_eq!(qsbr.pending_count(), 0);
    assert_eq!(target_probe.resolve_verified_typed(FunctionKind::JitEntry), None);
    // Indirect edge was not prematurely dropped before direct edge succeeded.
    assert_eq!(table.get(1), Some(target_addr));
}

#[cfg(not(miri))]
#[test]
fn failed_code_cache_flush_chained_quarantines_slots_without_scrub() {
    let arena = JitPageArena::with_va_window_mode(2 * 1024 * 1024, WxPatchMode::PersistentRw)
        .expect("arena");
    let pred = arena.alloc_exec(&emit_ret_u32(1)).expect("pred");
    let target_code = emit_ret_u32(88);
    let target_slot = arena.alloc_exec(&target_code).expect("target");
    let target_probe = target_slot.clone();
    let target_ptr = target_slot.as_ptr();
    let target_addr = target_ptr as u64;
    let table = std::sync::Arc::new(ChainTargetTable::new(4, 0xdead));
    table.set(2, target_addr);

    let chains: ReverseChainList<u64> = ReverseChainList::new();
    chains.register_direct_edge(
        0x5000,
        DirectChainEdge {
            source_slot: pred,
            patch_offset: 1024,
            kind: BranchPatchKind::X86Rel32,
            fallback_rx_addr: 0x1000,
        },
    );
    chains.register_indirect_edge(
        0x5000,
        IndirectChainEdge {
            table: std::sync::Arc::clone(&table),
            index: 2,
            fallback_rx_addr: 0x66,
        },
    );

    let qsbr = QsbrDomain::new();
    let res = arena.code_cache_flush_chained(&chains, vec![target_slot], &qsbr, None);
    #[cfg(any(
        target_os = "linux",
        target_os = "android",
        target_os = "freebsd",
        target_os = "windows"
    ))]
    assert!(matches!(res, Err(ChainError::OutOfBounds { .. })));
    #[cfg(not(any(
        target_os = "linux",
        target_os = "android",
        target_os = "freebsd",
        target_os = "windows"
    )))]
    assert!(matches!(res, Err(ChainError::Alloc(AllocError::Unsupported(_)))));

    assert_eq!(chains.incoming_counts(&0x5000), (1, 1));
    assert_eq!(chains.quarantined_count(), 1);
    assert_eq!(qsbr.pending_count(), 0);
    assert_eq!(target_probe.resolve_verified_typed(FunctionKind::JitEntry), None);
    assert_eq!(table.get(2), Some(target_addr));

    // Drop the local probe so `chains`'s quarantine list is the sole owner keeping the slot live
    // and unscrubbed.
    drop(target_probe);
    // SAFETY: `chains` is still in scope and holds the quarantined `ExecutableSlabSlot`, keeping
    // the readable RX slice `[target_ptr, target_ptr + target_code.len())` mapped and unmodified.
    let live_bytes = unsafe { std::slice::from_raw_parts(target_ptr, target_code.len()) };
    assert_eq!(live_bytes, target_code.as_slice());
}

#[cfg(not(miri))]
#[test]
fn code_cache_flush_timeout_evicts_pc_map_entries_after_deferred_grace_period() {
    let arena = JitPageArena::with_va_window_mode(2 * 1024 * 1024, WxPatchMode::PersistentRw)
        .expect("arena");
    let qsbr = QsbrDomain::new();
    let pc_map = arena.create_pc_map().transpose().expect("pc_map");
    #[cfg(all(unix, not(all(target_os = "macos", target_arch = "aarch64"))))]
    assert!(pc_map.is_some(), "contiguous VA window must expose HostPcMap");
    if let Some(ref map) = pc_map {
        map.attach_qsbr(qsbr.clone());
    }
    let slot = arena.alloc_exec(&emit_ret_u32(9)).expect("slot");
    let rx = slot.as_ptr() as usize;
    let rec = TrapSiteRecord {
        native_end_off: slot.len() as u32,
        guest_pc: 0x8000,
        pcode_sub_idx: 0,
        insns_retired_in_passage: 1,
        live_reg_flush_id: 0,
    };
    if let Some(ref map) = pc_map {
        map.insert_slot(rx, slot.len(), vec![rec]).expect("insert");
    }

    // Pin a worker so `code_cache_flush_timeout` hits `QsbrTimeout`.
    let mut worker = qsbr.register_worker();
    worker.enter();
    let err = arena
        .code_cache_flush_timeout(vec![slot], &qsbr, pc_map.as_ref(), Duration::from_millis(5))
        .expect_err("pinned worker must trigger timeout");
    assert!(err.target_epoch >= 1);
    // Still visible to pinned worker while grace period is active.
    if let Some(ref map) = pc_map {
        assert_eq!(map.lookup(rx), Some(rec));
    }

    // Once worker finishes quiescent state and reclamation runs, `pc_map` entry MUST be evicted!
    worker.quiescent();
    drop(worker);
    let _ = qsbr.wait_for_grace_period();
    if let Some(ref map) = pc_map {
        assert_eq!(map.lookup(rx), None);
    }
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[test]
fn hole_a_and_hole_b_never_skip_membarrier() {
    use crate::{patch_branch_atomic_fast, SyncCoreOutcome};

    let arena = JitPageArena::with_va_window_mode(4 * 1024 * 1024, WxPatchMode::PersistentRw)
        .expect("arena");
    let single_qsbr = QsbrDomain::new();
    arena.attach_qsbr(&single_qsbr);
    let mut w1 = single_qsbr.register_worker();
    w1.enter();
    assert_eq!(single_qsbr.registered_worker_count(), 1);
    assert_eq!(single_qsbr.online_worker_count(), 1);

    let stub = arena.alloc_exec(&emit_ret_u32(5)).expect("stub");
    let dst_a = arena.alloc_exec(&emit_ret_u32(101)).expect("dst_a");
    let tramp0 = emit_aligned_jmp_rel32(&arena, stub.as_ptr().addr());

    let raw_rx_addr = tramp0.as_ptr().addr();
    let reader_ready = Arc::new(std::sync::Barrier::new(2));
    let reader_stop = Arc::new(AtomicBool::new(false));
    let rr = Arc::clone(&reader_ready);
    let rs = Arc::clone(&reader_stop);
    let unregistered_reader = std::thread::spawn(move || {
        rr.wait();
        let ptr = core::ptr::with_exposed_provenance::<u8>(raw_rx_addr);
        while !rs.load(Ordering::Relaxed) {
            // SAFETY: `tramp0` stays alive on Thread A and jumps to `stub` (5) or `dst_a` (101).
            let v = unsafe { call_u32_fn(ptr) };
            assert!(v == 5 || v == 101);
        }
    });
    let _ = tramp0.as_ptr().expose_provenance();
    reader_ready.wait();

    let out_hole_a1 = tramp0
        .patch_branch_atomic(4, BranchPatchKind::X86Rel32, dst_a.as_ptr().addr())
        .expect("hole_a patch_branch_atomic");
    let out_hole_a2 = patch_branch_atomic_fast(&PendingBranchPatch {
        source_slot: tramp0.clone(),
        patch_offset: 4,
        kind: BranchPatchKind::X86Rel32,
        target_rx_addr: dst_a.as_ptr().addr(),
    })
    .expect("hole_a patch_branch_atomic_fast");
    reader_stop.store(true, Ordering::Release);
    unregistered_reader.join().expect("unregistered reader clean");
    assert_ne!(out_hole_a1, SyncCoreOutcome::SingleWorkerSkip);
    assert_ne!(out_hole_a2, SyncCoreOutcome::SingleWorkerSkip);
    // SAFETY: `tramp0` jumps to live `dst_a` returning 101.
    assert_eq!(unsafe { call_u32_fn(tramp0.as_ptr()) }, 101);
    w1.exit();
    drop(w1);

    let g_batch =
        ExecutableSlabSlot::new_batch(&[&emit_ret_u32(9), &emit_ret_u32(88)]).expect("g_batch");
    let g_tramp = ExecutableSlabSlot::new_with(8, FunctionKind::JitEntry, |buf, rx| {
        buf[0..4].copy_from_slice(&[0x90, 0x90, 0x90, 0xe9]);
        let d = encode_atomic_branch_word(
            BranchPatchKind::X86Rel32,
            rx.addr() + 4,
            g_batch[0].as_ptr().addr(),
            0,
        )
        .expect("global rel32");
        buf[4..8].copy_from_slice(&d.to_le_bytes());
    })
    .expect("global tramp");
    let g_qsbr = QsbrDomain::new();
    let _gw = g_qsbr.register_worker();
    let out_b = g_tramp
        .patch_branch_atomic_with_qsbr(
            4,
            BranchPatchKind::X86Rel32,
            g_batch[1].as_ptr().addr(),
            &g_qsbr,
        )
        .expect("global patch");
    assert_ne!(out_b, SyncCoreOutcome::SingleWorkerSkip);
    let g_chains: ReverseChainList<u64> = ReverseChainList::new();
    g_chains.register_direct_edge(
        1,
        DirectChainEdge {
            source_slot: g_tramp.clone(),
            patch_offset: 4,
            kind: BranchPatchKind::X86Rel32,
            fallback_rx_addr: g_batch[0].as_ptr().addr(),
        },
    );
    let rep_b = g_chains.unchain_target_with_qsbr(&1, Some(&g_qsbr)).expect("global unchain");
    assert_ne!(rep_b.sync_outcome, SyncCoreOutcome::SingleWorkerSkip);
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[test]
fn batched_64_links_and_unchain_all_coalesce_to_single_membarrier() {
    use crate::{membarrier_sync_core_count, patch_branches_batched_with_qsbr, SyncCoreOutcome};

    let arena = JitPageArena::with_va_window_mode(4 * 1024 * 1024, WxPatchMode::PersistentRw)
        .expect("arena");
    let stub = arena.alloc_exec(&emit_ret_u32(5)).expect("stub");
    let dst_b = arena.alloc_exec(&emit_ret_u32(202)).expect("dst_b");
    let tramps: Vec<ExecutableSlabSlot> =
        (0..64).map(|_| emit_aligned_jmp_rel32(&arena, stub.as_ptr().addr())).collect();

    let multi_qsbr = QsbrDomain::new();
    let _mw1 = multi_qsbr.register_worker();
    let _mw2 = multi_qsbr.register_worker();
    assert!(!multi_qsbr.can_skip_cross_core_sync());

    let patches: Vec<PendingBranchPatch> = tramps
        .iter()
        .map(|s| PendingBranchPatch {
            source_slot: s.clone(),
            patch_offset: 4,
            kind: BranchPatchKind::X86Rel32,
            target_rx_addr: dst_b.as_ptr().addr(),
        })
        .collect();

    let mb_before = membarrier_sync_core_count();
    let batch_res = patch_branches_batched_with_qsbr(&patches, Some(&multi_qsbr));
    let mb_after = membarrier_sync_core_count();
    if ffi::register_private_expedited_sync_core() {
        assert_eq!(batch_res.expect("64-link batch"), SyncCoreOutcome::Membarrier);
        assert!(mb_after - mb_before < 8);
    } else {
        assert!(batch_res.is_err(), "multi-worker batch patch must fail loudly without membarrier");
        return;
    }

    let chains: ReverseChainList<u64> = ReverseChainList::new();
    for (idx, s) in tramps.iter().enumerate() {
        // SAFETY: every one of the 64 trampolines must now jump to `dst_b` returning 202.
        assert_eq!(unsafe { call_u32_fn(s.as_ptr()) }, 202);
        chains.register_direct_edge(
            idx as u64,
            DirectChainEdge {
                source_slot: s.clone(),
                patch_offset: 4,
                kind: BranchPatchKind::X86Rel32,
                fallback_rx_addr: stub.as_ptr().addr(),
            },
        );
    }

    let mb_u_before = membarrier_sync_core_count();
    let unchain_rep = chains.unchain_all_with_qsbr(Some(&multi_qsbr)).expect("batched unchain_all");
    let mb_u_after = membarrier_sync_core_count();
    assert_eq!(unchain_rep.direct_unchained, 64);
    assert!(mb_u_after - mb_u_before < 8);
    for s in &tramps {
        // SAFETY: every unchained trampoline must return `stub` (5).
        assert_eq!(unsafe { call_u32_fn(s.as_ptr()) }, 5);
    }
    assert!(find_rwx_mappings().expect("maps").is_empty());
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[test]
fn j0_returning_evicted_retarget_edges_and_remove_outgoing_edges() {
    use crate::{ChainTargetTable, CompileCache, IndirectChainEdge};

    // 1. `CompileCache::insert_weighted_returning_evicted` returns CLOCK-evicted & replaced `(K, V)`
    //    entries WITHOUT synchronously dropping `Arc`!
    let cache: CompileCache<u64, Arc<u64>, 1> = CompileCache::new(2);
    let a0 = Arc::new(10_u64);
    let a1 = Arc::new(20_u64);
    let a2 = Arc::new(30_u64);
    assert!(cache.insert_weighted_returning_evicted(1, 100, Arc::clone(&a0), 64).is_empty());
    assert!(cache.insert_weighted_returning_evicted(2, 200, Arc::clone(&a1), 64).is_empty());
    let evicted = cache.insert_weighted_returning_evicted(3, 300, Arc::clone(&a2), 64);
    assert_eq!(evicted.len(), 1);
    assert_eq!(evicted[0].0, 100);
    assert_eq!(Arc::strong_count(&a0), 2);
    drop(evicted);
    assert_eq!(Arc::strong_count(&a0), 1);

    // 2. `ReverseChainList::retarget_edges` & `remove_outgoing_edges`!
    let arena = JitPageArena::with_va_window_mode(4 * 1024 * 1024, WxPatchMode::PersistentRw)
        .expect("arena");
    let qsbr = QsbrDomain::new();
    arena.attach_qsbr(&qsbr);
    let stub = arena.alloc_exec(&emit_ret_u32(7)).expect("stub");
    let b_t1 = arena.alloc_exec(&emit_ret_u32(111)).expect("b_t1");
    let b_t2 = arena.alloc_exec(&emit_ret_u32(222)).expect("b_t2");
    let pred_a = emit_aligned_jmp_rel32(&arena, b_t1.as_ptr().addr());
    let pred_x = emit_aligned_jmp_rel32(&arena, b_t1.as_ptr().addr());
    let table = Arc::new(ChainTargetTable::new(8, 0));
    assert!(table.set(2, b_t1.as_ptr().addr() as u64));
    assert!(table.set(5, b_t1.as_ptr().addr() as u64));

    let chains: ReverseChainList<(u64, u8)> = ReverseChainList::new();
    for (tramp, slot_idx) in [(&pred_a, 2_usize), (&pred_x, 5_usize)] {
        chains.register_direct_edge(
            (0x1000, 1),
            DirectChainEdge {
                source_slot: tramp.clone(),
                patch_offset: 4,
                kind: BranchPatchKind::X86Rel32,
                fallback_rx_addr: stub.as_ptr().addr(),
            },
        );
        chains.register_indirect_edge(
            (0x1000, 1),
            IndirectChainEdge { table: Arc::clone(&table), index: slot_idx, fallback_rx_addr: 0 },
        );
    }

    // Retire predecessor `pred_x` BEFORE promoting `B@T1 -> B@T2`: `remove_outgoing_edges` strips
    // `pred_x`'s stub & table slot `5` from `(0x1000, 1)` in O(1)!
    let (rm_d, rm_i) = chains.remove_outgoing_edges(&[pred_x.as_ptr().addr()], &table, &[5]);
    assert_eq!((rm_d, rm_i), (1, 1));
    assert_eq!(chains.incoming_counts(&(0x1000, 1)), (1, 1));

    // Promote `(0x1000, 1) -> (0x1000, 2)`: `pred_a` and `table[2]` migrate to `b_t2` (222),
    // and unchaining old `(0x1000, 1)` does NOT clobber `b_t2`!
    let rep = chains
        .retarget_edges_with_qsbr(&(0x1000, 1), (0x1000, 2), b_t2.as_ptr().addr(), Some(&qsbr))
        .expect("retarget");
    assert_eq!((rep.direct_unchained, rep.indirect_unchained), (1, 1));
    assert_eq!(chains.incoming_counts(&(0x1000, 1)), (0, 0));
    assert_eq!(chains.incoming_counts(&(0x1000, 2)), (1, 1));
    assert_eq!(table.get(2), Some(b_t2.as_ptr().addr() as u64));
    // SAFETY: `pred_a` was retargeted to `b_t2` returning 222.
    assert_eq!(unsafe { call_u32_fn(pred_a.as_ptr()) }, 222);

    let noop = chains.unchain_target_with_qsbr(&(0x1000, 1), Some(&qsbr)).expect("old noop");
    assert_eq!(noop.direct_unchained, 0);
    // SAFETY: `pred_a` still jumps to `b_t2` returning 222!
    assert_eq!(unsafe { call_u32_fn(pred_a.as_ptr()) }, 222);

    let un_t2 = chains.unchain_target_with_qsbr(&(0x1000, 2), Some(&qsbr)).expect("unchain t2");
    assert_eq!((un_t2.direct_unchained, un_t2.indirect_unchained), (1, 1));
    assert_eq!(table.get(2), Some(0));
    // SAFETY: `pred_a` now jumps to `stub` returning 7.
    assert_eq!(unsafe { call_u32_fn(pred_a.as_ptr()) }, 7);
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[test]
fn p1_retarget_oob_indirect_edge_rolls_back_without_dropping_direct_edges() {
    let arena = JitPageArena::with_va_window_mode(2 * 1024 * 1024, WxPatchMode::PersistentRw)
        .expect("arena");
    let stub = arena.alloc_exec(&emit_ret_u32(7)).expect("stub");
    let target_t2 = arena.alloc_exec(&emit_ret_u32(99)).expect("t2");
    let pred = emit_aligned_jmp_rel32(&arena, stub.as_ptr().addr());
    let table = Arc::new(ChainTargetTable::new(2, 0));
    let chains: ReverseChainList<u64> = ReverseChainList::new();
    chains.register_direct_edge(
        0x2000,
        DirectChainEdge {
            source_slot: pred,
            patch_offset: 4,
            kind: BranchPatchKind::X86Rel32,
            fallback_rx_addr: stub.as_ptr().addr(),
        },
    );
    chains.register_indirect_edge(
        0x2000,
        IndirectChainEdge { table, index: 99, fallback_rx_addr: 0 },
    );
    let err = chains
        .retarget_edges(&0x2000, 0x3000, target_t2.as_ptr().addr())
        .expect_err("OOB indirect index must fail cleanly");
    assert!(matches!(err, crate::chaining::ChainError::OutOfBounds { offset: 99, slot_len: 2 }));
    assert_eq!(chains.incoming_counts(&0x2000), (1, 1));
    assert_eq!(chains.incoming_counts(&0x3000), (0, 0));
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[test]
fn p1_concurrent_retarget_vs_remove_outgoing_and_unchain_all_no_zombie_edges() {
    let arena = Arc::new(
        JitPageArena::with_va_window_mode(4 * 1024 * 1024, WxPatchMode::PersistentRw)
            .expect("arena"),
    );
    let stub = arena.alloc_exec(&emit_ret_u32(7)).expect("stub");
    let b_t2 = arena.alloc_exec(&emit_ret_u32(42)).expect("t2");
    let pred = emit_aligned_jmp_rel32(&arena, stub.as_ptr().addr());
    let table = Arc::new(ChainTargetTable::new(4, 0));
    let chains = Arc::new(ReverseChainList::<u64>::new());
    let pred_addr = pred.as_ptr().addr();
    let stub_addr = stub.as_ptr().addr();
    let t2_addr = b_t2.as_ptr().addr();

    for round in 0..32_u64 {
        let k1 = 0x10_0000 + round * 2;
        let k2 = k1 + 1;
        chains.register_direct_edge(
            k1,
            DirectChainEdge {
                source_slot: pred.clone(),
                patch_offset: 4,
                kind: BranchPatchKind::X86Rel32,
                fallback_rx_addr: stub_addr,
            },
        );
        chains.register_indirect_edge(
            k1,
            IndirectChainEdge { table: Arc::clone(&table), index: 1, fallback_rx_addr: 0 },
        );
        let c_ret = Arc::clone(&chains);
        let c_rm = Arc::clone(&chains);
        let t_rm = Arc::clone(&table);
        let h_ret = std::thread::spawn(move || c_ret.retarget_edges(&k1, k2, t2_addr));
        let h_rm = std::thread::spawn(move || {
            let _ = c_rm.remove_outgoing_edges(&[pred_addr], &t_rm, &[1]);
        });
        h_ret.join().expect("retarget join").expect("retarget ok");
        h_rm.join().expect("remove join");
        // No zombie edge may remain in either k1 or k2 once remove_outgoing_edges completes!
        assert_eq!(chains.incoming_counts(&k1), (0, 0), "round {round}: zombie in k1");
        assert_eq!(chains.incoming_counts(&k2), (0, 0), "round {round}: zombie in k2");
    }
    let final_un = chains.unchain_all().expect("unchain_all");
    assert_eq!((final_un.direct_unchained, final_un.indirect_unchained), (0, 0));
}
