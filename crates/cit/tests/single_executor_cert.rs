//! Isolated-process verification of exact `membarrier_sync_core_count()` delta (`0` syscalls)
//! for [`cit::JitPageArena::certify_single_executor_owner`] and
//! [`cit::JitPageArena::bind_single_executor_thread`].
#![cfg(all(feature = "std", not(miri), not(target_family = "wasm"), target_arch = "x86_64"))]

use std::sync::{Arc, Barrier};

use cit::{
    encode_atomic_branch_word, is_process_single_threaded, membarrier_sync_core_count,
    patch_branches_batched_with_qsbr, single_worker_sync_skip_count, BranchPatchKind,
    DirectChainEdge, ExecutableSlabSlot, FunctionKind, JitPageArena, PendingBranchPatch,
    QsbrDomain, ReverseChainList, SyncCoreOutcome, WxPatchMode,
};

fn emit_ret_u32(val: u32) -> [u8; 6] {
    let b = val.to_le_bytes();
    [0xb8, b[0], b[1], b[2], b[3], 0xc3]
}

fn alloc_jmp_tramp(arena: &JitPageArena, target_rx: usize) -> ExecutableSlabSlot {
    arena
        .alloc_exec_with(8, FunctionKind::JitEntry, |buf, rx| {
            buf[0..4].copy_from_slice(&[0x90, 0x90, 0x90, 0xe9]);
            let disp =
                encode_atomic_branch_word(BranchPatchKind::X86Rel32, rx.addr() + 4, target_rx, 0)
                    .expect("rel32");
            buf[4..8].copy_from_slice(&disp.to_le_bytes());
        })
        .expect("tramp")
}

/// # Safety
/// `ptr` must point to a live executable `extern "C" fn() -> u32` stub in a valid `ExecutableSlabSlot`.
unsafe fn call_u32_fn(ptr: *const u8) -> u32 {
    // SAFETY: caller guarantees `ptr` is a live executable `extern "C" fn() -> u32`.
    let f: extern "C" fn() -> u32 = unsafe { core::mem::transmute(ptr) };
    f()
}

fn run_certified_handoff_and_mttcg_check(
    cert: JitPageArena,
    qsbr: QsbrDomain,
    fallback: ExecutableSlabSlot,
    tramp: ExecutableSlabSlot,
    supports_membarrier: bool,
) {
    cert.bind_single_executor_thread();
    let target = cert.alloc_exec(&emit_ret_u32(202)).expect("target");

    let mb_before = membarrier_sync_core_count();
    let skip_before = single_worker_sync_skip_count();

    let out_single = tramp
        .patch_branch_atomic(4, BranchPatchKind::X86Rel32, target.as_ptr().addr())
        .expect("certified single patch");
    assert_eq!(out_single, SyncCoreOutcome::SingleWorkerSkip);
    // SAFETY: `tramp` is live and jumps to `target` returning 202.
    assert_eq!(unsafe { call_u32_fn(tramp.as_ptr()) }, 202);

    let batch = [PendingBranchPatch {
        source_slot: tramp.clone(),
        patch_offset: 4,
        kind: BranchPatchKind::X86Rel32,
        target_rx_addr: fallback.as_ptr().addr(),
    }];
    let out_batch = patch_branches_batched_with_qsbr(&batch, Some(&qsbr)).expect("batch patch");
    assert_eq!(out_batch, SyncCoreOutcome::SingleWorkerSkip);
    // SAFETY: `tramp` now jumps to `fallback` returning 101.
    assert_eq!(unsafe { call_u32_fn(tramp.as_ptr()) }, 101);

    let chains: ReverseChainList<u64> = ReverseChainList::new();
    chains.register_direct_edge(
        7,
        DirectChainEdge {
            source_slot: tramp.clone(),
            patch_offset: 4,
            kind: BranchPatchKind::X86Rel32,
            fallback_rx_addr: fallback.as_ptr().addr(),
        },
    );
    let out_relink = tramp
        .patch_branch_atomic_with_qsbr(4, BranchPatchKind::X86Rel32, target.as_ptr().addr(), &qsbr)
        .expect("relink");
    assert_eq!(out_relink, SyncCoreOutcome::SingleWorkerSkip);
    let rep = chains.unchain_target_with_qsbr(&7, Some(&qsbr)).expect("unchain");
    assert_eq!(rep.sync_outcome, SyncCoreOutcome::SingleWorkerSkip);
    // SAFETY: `tramp` was unchained back to `fallback` returning 101.
    assert_eq!(unsafe { call_u32_fn(tramp.as_ptr()) }, 101);

    let _w1 = qsbr.register_worker();
    let out_w1 = tramp
        .patch_branch_atomic(4, BranchPatchKind::X86Rel32, target.as_ptr().addr())
        .expect("1-worker patch");
    assert_eq!(out_w1, SyncCoreOutcome::SingleWorkerSkip);

    // Exact 0 `membarrier` syscalls across all 5 certified operations!
    assert_eq!(membarrier_sync_core_count(), mb_before);
    assert_eq!(single_worker_sync_skip_count() - skip_before, 5);

    // (iii) Registering a 2nd QSBR worker immediately re-enables `membarrier`.
    let _w2 = qsbr.register_worker();
    let mb_mttcg_before = membarrier_sync_core_count();
    let out_w2 = tramp
        .patch_branch_atomic(4, BranchPatchKind::X86Rel32, fallback.as_ptr().addr())
        .expect("2-worker patch");
    assert_ne!(out_w2, SyncCoreOutcome::SingleWorkerSkip);
    if supports_membarrier {
        assert_eq!(out_w2, SyncCoreOutcome::Membarrier);
        assert_eq!(membarrier_sync_core_count(), mb_mttcg_before + 1);
    }
}

#[test]
fn certified_single_executor_executes_zero_membarrier_syscalls() {
    let ready = Arc::new(Barrier::new(2));
    let done = Arc::new(Barrier::new(2));
    let r2 = Arc::clone(&ready);
    let d2 = Arc::clone(&done);
    let helper = std::thread::spawn(move || {
        r2.wait();
        d2.wait();
    });
    ready.wait();
    assert!(!is_process_single_threaded());

    // (i) Uncertified isolated arena with spawned helper thread still runs `membarrier`.
    let uncert = JitPageArena::with_va_window_mode(4 * 1024 * 1024, WxPatchMode::PersistentRw)
        .expect("uncert");
    let u_a = uncert.alloc_exec(&emit_ret_u32(1)).expect("u_a");
    let u_b = uncert.alloc_exec(&emit_ret_u32(2)).expect("u_b");
    let u_t = alloc_jmp_tramp(&uncert, u_a.as_ptr().addr());
    let mb_u0 = membarrier_sync_core_count();
    let u_out = u_t
        .patch_branch_atomic(4, BranchPatchKind::X86Rel32, u_b.as_ptr().addr())
        .expect("uncert patch");
    assert_ne!(u_out, SyncCoreOutcome::SingleWorkerSkip);
    let supports_membarrier = u_out == SyncCoreOutcome::Membarrier;
    if supports_membarrier {
        assert_eq!(membarrier_sync_core_count(), mb_u0 + 1);
    }

    // (ii) & (iii) Certified isolated arena + cross-thread handoff + 2nd QSBR worker check.
    let cert = JitPageArena::with_va_window_mode(4 * 1024 * 1024, WxPatchMode::PersistentRw)
        .expect("cert");
    let qsbr = QsbrDomain::new();
    cert.attach_qsbr(&qsbr);
    // SAFETY: `cert` is exclusively owned by a single executor thread at any instant, moved cleanly
    // into the handoff thread below which immediately calls `bind_single_executor_thread()`.
    unsafe { cert.certify_single_executor_owner() };
    let fallback = cert.alloc_exec(&emit_ret_u32(101)).expect("fallback");
    let tramp = alloc_jmp_tramp(&cert, fallback.as_ptr().addr());
    // SAFETY: `tramp` is live on the initial executor thread and returns 101.
    assert_eq!(unsafe { call_u32_fn(tramp.as_ptr()) }, 101);

    std::thread::spawn(move || {
        run_certified_handoff_and_mttcg_check(cert, qsbr, fallback, tramp, supports_membarrier);
    })
    .join()
    .expect("handoff thread");

    done.wait();
    helper.join().expect("helper");
}
