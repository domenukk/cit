//! Isolated-process Linux/Android verification that `MADV_DONTNEED` on `DualVa` `rw_ptr` staging
//! views eliminates double-PTE `RssShmem` accounting in both [`WxPatchMode::PersistentRw`] and
//! [`WxPatchMode::StrictSeal`] while preserving live code execution and atomic branch patching.
#![cfg(all(
    feature = "std",
    not(miri),
    not(target_family = "wasm"),
    any(target_os = "linux", target_os = "android")
))]

use cit::{
    BatchSlotSpec, ExecutableSlabSlot, FunctionKind, JitPageArena, SlabPoolClass, WxPatchMode,
};

#[cfg(target_arch = "x86_64")]
use cit::{encode_atomic_branch_word, BranchPatchKind};

const PAGE_STRIDE: usize = 4096;
const TAG_OFFSET_IN_PAGE: usize = 16;
const WINDOW_BYTES: usize = 32 * 1024 * 1024;
const SLAB_CAP: usize = 256 * 1024;
const NUM_SLABS: usize = 32;
const TOTAL_POOL_BYTES: usize = NUM_SLABS * SLAB_CAP; // 8 MiB (8,192 KiB)

fn read_rss_shmem_kib() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").expect("read /proc/self/status");
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("RssShmem:") {
            let num = rest.split_whitespace().next().expect("RssShmem numeric token");
            return num.parse::<u64>().expect("parse RssShmem KiB");
        }
    }
    panic!("RssShmem field missing from /proc/self/status");
}

fn slot_tag(idx: usize) -> u8 {
    u8::try_from(idx + 1).expect("slot tag fits in u8")
}

fn verify_slot_pages(slots: &[ExecutableSlabSlot]) {
    for (idx, slot) in slots.iter().enumerate() {
        let expected = slot_tag(idx);
        for chunk in slot.as_bytes().chunks(PAGE_STRIDE) {
            assert_eq!(chunk[TAG_OFFSET_IN_PAGE], expected, "slot {idx} page byte corrupted");
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn emit_ret_u32_prefix(dst: &mut [u8], val: u32) {
    let b = val.to_le_bytes();
    dst[0..6].copy_from_slice(&[0xb8, b[0], b[1], b[2], b[3], 0xc3]);
}

#[cfg(target_arch = "x86_64")]
fn emit_jmp_rel32_prefix(dst: &mut [u8], rx: *const u8, target_rx: usize) {
    dst[0..4].copy_from_slice(&[0x90, 0x90, 0x90, 0xe9]);
    let disp = encode_atomic_branch_word(BranchPatchKind::X86Rel32, rx.addr() + 4, target_rx, 0)
        .expect("encode rel32 jump");
    dst[4..8].copy_from_slice(&disp.to_le_bytes());
}

#[cfg(target_arch = "x86_64")]
/// # Safety
/// `ptr` must point to a live executable `extern "C" fn() -> u32` stub inside an `ExecutableSlabSlot`.
unsafe fn call_u32_fn(ptr: *const u8) -> u32 {
    // SAFETY: caller guarantees `ptr` is a live executable `extern "C" fn() -> u32`.
    let func: extern "C" fn() -> u32 = unsafe { core::mem::transmute(ptr) };
    func()
}

fn alloc_tagged_pool(arena: &JitPageArena) -> Vec<ExecutableSlabSlot> {
    let mut slots: Vec<ExecutableSlabSlot> = Vec::with_capacity(NUM_SLABS);
    for idx in 0..NUM_SLABS {
        let tag = slot_tag(idx);
        #[cfg(target_arch = "x86_64")]
        let target_a_addr = slots.first().map(|s| s.as_ptr().addr());
        let slot = arena
            .alloc_exec_with(SLAB_CAP, FunctionKind::JitEntry, |dst, rx| {
                dst.fill(tag);
                #[cfg(target_arch = "x86_64")]
                match idx {
                    0 => emit_ret_u32_prefix(dst, 111),
                    1 => emit_ret_u32_prefix(dst, 222),
                    2 => emit_jmp_rel32_prefix(dst, rx, target_a_addr.expect("slot 0 exists")),
                    _ => {}
                }
                #[cfg(not(target_arch = "x86_64"))]
                let _unused = rx;
            })
            .expect("allocate full pooled slab slot");
        slots.push(slot);
    }
    slots
}

fn verify_manual_release(mode: WxPatchMode) {
    let base_kib = read_rss_shmem_kib();
    let arena = JitPageArena::with_va_window_slab_size_and_mode(WINDOW_BYTES, SLAB_CAP, mode)
        .expect("create VA-windowed arena");
    assert!(!arena.release_retired_rw_ptes_enabled());

    let slots = alloc_tagged_pool(&arena);
    verify_slot_pages(&slots);

    #[cfg(target_arch = "x86_64")]
    // SAFETY: `slots[2]` is a live trampoline jumping to `slots[0]` which returns 111.
    assert_eq!(unsafe { call_u32_fn(slots[2].as_ptr()) }, 111);

    let double_kib = read_rss_shmem_kib();
    let double_delta = double_kib.saturating_sub(base_kib);
    assert!(
        double_delta >= 14_336,
        "{mode:?}: expected ~16 MiB double-PTE RssShmem delta, got {double_delta} KiB"
    );

    let advised = arena.release_rw_staging_ptes();
    assert_eq!(advised, TOTAL_POOL_BYTES);

    let single_kib = read_rss_shmem_kib();
    let reclaimed_kib = double_kib.saturating_sub(single_kib);
    let single_delta = single_kib.saturating_sub(base_kib);
    assert!(
        reclaimed_kib >= 6_144,
        "{mode:?}: expected >= 6 MiB RssShmem drop, got {reclaimed_kib} KiB"
    );
    assert!(
        single_delta <= 9_216,
        "{mode:?}: expected <= 9 MiB remaining RssShmem delta, got {single_delta} KiB"
    );

    verify_slot_pages(&slots);

    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: `slots[2]` and `slots[0]` remain intact after releasing `rw_ptr` PTEs.
        assert_eq!(unsafe { call_u32_fn(slots[2].as_ptr()) }, 111);
        slots[2]
            .patch_branch_atomic(4, BranchPatchKind::X86Rel32, slots[1].as_ptr().addr())
            .expect("atomic branch patch after RW PTE release");
        // SAFETY: `slots[2]` was atomically patched to jump to `slots[1]` which returns 222.
        assert_eq!(unsafe { call_u32_fn(slots[2].as_ptr()) }, 222);

        let post_patch_kib = read_rss_shmem_kib();
        let patch_growth = post_patch_kib.saturating_sub(single_kib);
        assert!(
            patch_growth <= 512,
            "{mode:?}: single-word patch should re-fault only 1 page, grew {patch_growth} KiB"
        );
    }

    drop(slots);
    drop(arena);
}

fn verify_auto_retire_release() {
    let base_kib = read_rss_shmem_kib();
    let arena = JitPageArena::with_va_window_slab_size_and_mode(
        WINDOW_BYTES,
        SLAB_CAP,
        WxPatchMode::PersistentRw,
    )
    .expect("create auto-release VA-windowed arena");
    arena.set_release_retired_rw_ptes(true);
    assert!(arena.release_retired_rw_ptes_enabled());

    let slots = alloc_tagged_pool(&arena);
    verify_slot_pages(&slots);

    // 31 of 32 slabs retired automatically; only the final 256 KiB active slab retains RW PTEs.
    let auto_delta = read_rss_shmem_kib().saturating_sub(base_kib);
    assert!(auto_delta <= 9_216, "auto-release should stay near 1x (8 MiB), got {auto_delta} KiB");

    arena.release_unused_slabs();
    verify_slot_pages(&slots);

    #[cfg(target_arch = "x86_64")]
    {
        let pre_patch_kib = read_rss_shmem_kib();
        slots[2]
            .patch_branch_atomic(4, BranchPatchKind::X86Rel32, slots[1].as_ptr().addr())
            .expect("patch retired auto-release slab");
        assert!(slots[2].read_u32_atomic(4).is_some());
        // SAFETY: `slots[2]` now jumps to `slots[1]` returning 222.
        assert_eq!(unsafe { call_u32_fn(slots[2].as_ptr()) }, 222);
        let post_patch_kib = read_rss_shmem_kib();
        assert!(
            post_patch_kib <= pre_patch_kib + 64,
            "retired auto-release patch + read_u32_atomic must re-zap RW page: before={pre_patch_kib}, after={post_patch_kib}"
        );
    }

    // Sub-slab slot scrub + Cold span reuse inside retired slabs must also re-zap RW PTEs.
    let small_arena = JitPageArena::with_max_bytes_and_mode(usize::MAX, WxPatchMode::PersistentRw);
    small_arena.set_release_retired_rw_ptes(true);
    let mut half_a = Vec::with_capacity(32);
    let mut half_b = Vec::with_capacity(32);
    for idx in 0..32 {
        let a = small_arena
            .alloc_exec_in_class(&vec![slot_tag(idx); 32 * 1024], SlabPoolClass::Cold)
            .expect("half_a");
        let b = small_arena
            .alloc_exec_in_class(&vec![slot_tag(idx); 32 * 1024], SlabPoolClass::Cold)
            .expect("half_b");
        half_a.push(a);
        half_b.push(b);
    }
    small_arena.release_unused_slabs();
    let pre_scrub_kib = read_rss_shmem_kib();
    drop(half_b);
    let post_scrub_kib = read_rss_shmem_kib();
    assert!(
        post_scrub_kib <= pre_scrub_kib + 128,
        "scrubbing freed slots in retired slabs must re-zap RW PTEs: before={pre_scrub_kib}, after={post_scrub_kib}"
    );
    let mut reused = Vec::with_capacity(32);
    for idx in 0..32 {
        reused.push(
            small_arena
                .alloc_exec_in_class(&vec![slot_tag(idx + 40); 32 * 1024], SlabPoolClass::Cold)
                .expect("reuse freed span in retired slab"),
        );
    }
    let post_reuse_kib = read_rss_shmem_kib();
    assert!(
        post_reuse_kib <= pre_scrub_kib + 128,
        "reusing freed spans in retired slabs must re-zap RW PTEs: before={pre_scrub_kib}, after={post_reuse_kib}"
    );
    drop(reused);
    drop(half_a);
    drop(small_arena);

    drop(slots);
    drop(arena);
}

fn verify_batch_and_oversized_auto_release() {
    const POOLED_SLOT_BYTES: usize = 64 * 1024;
    const POOLED_COUNT: usize = 32; // 2 MiB across 32 slabs
    const OVERSIZED_BYTES: usize = 2 * 1024 * 1024; // 2 MiB each

    let base_kib = read_rss_shmem_kib();
    let arena = JitPageArena::with_max_bytes_and_mode(usize::MAX, WxPatchMode::PersistentRw);
    arena.set_release_retired_rw_ptes(true);

    let mut specs = Vec::with_capacity(POOLED_COUNT + 1);
    specs.resize(POOLED_COUNT, BatchSlotSpec::new(POOLED_SLOT_BYTES));
    specs.push(BatchSlotSpec::new(OVERSIZED_BYTES));

    let batch_slots = arena
        .alloc_exec_batch_with(&specs, |idx, dst, _| {
            dst.fill(slot_tag(idx));
        })
        .expect("multi-slab + oversized batch alloc");
    let solo_oversized = arena
        .alloc_exec_with(OVERSIZED_BYTES, FunctionKind::JitEntry, |dst, _| {
            dst.fill(0x5a);
        })
        .expect("solo oversized alloc");

    verify_slot_pages(&batch_slots);
    for chunk in solo_oversized.as_bytes().chunks(PAGE_STRIDE) {
        assert_eq!(chunk[TAG_OFFSET_IN_PAGE], 0x5a);
    }

    // 6 MiB total code (2 MiB pooled batch + 2 MiB batch oversized + 2 MiB solo oversized);
    // only the single 64 KiB active cursor slab keeps RW PTEs (~6,208 KiB vs ~12,288 KiB).
    let delta_kib = read_rss_shmem_kib().saturating_sub(base_kib);
    assert!(
        delta_kib <= 7_168,
        "batch + oversized auto-release should stay near 6 MiB, got {delta_kib} KiB"
    );

    drop(solo_oversized);
    drop(batch_slots);
    drop(arena);
}

#[test]
fn rw_staging_pte_release_halves_rss_shmem_and_preserves_execution() {
    verify_manual_release(WxPatchMode::PersistentRw);
    verify_manual_release(WxPatchMode::StrictSeal);
    verify_auto_retire_release();
    verify_batch_and_oversized_auto_release();
}
