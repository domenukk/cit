//! Unit tests for inline patchable direct branches (`x86_64` `JMP`/`Jcc rel32`, `aarch64` `B`)
//! and `ReverseChainList` zero-alloc / small-key indexing.

use rust_alloc::vec;
#[cfg(all(not(miri), target_arch = "x86_64"))]
use std::sync::Arc;

use super::reverse::TargetKeyList;
use super::*;
#[cfg(all(not(miri), target_arch = "x86_64"))]
use crate::sandbox::FunctionKind;
#[cfg(all(not(miri), target_arch = "x86_64"))]
use crate::slab::JitPageArena;

#[test]
fn emit_patchable_x86_jmp_rel32_aligns_disp32_for_all_residues() {
    let base = 0x1000_0000_usize;
    let target = 0x1000_0100_usize;
    let expected = [
        (0_usize, 4_usize, 8_usize, &[0x0F_u8, 0x1F, 0x00, 0xE9][..]),
        (1, 3, 7, &[0x66, 0x90, 0xE9][..]),
        (2, 2, 6, &[0x90, 0xE9][..]),
        (3, 1, 5, &[0xE9][..]),
    ];
    for (rem, exp_off, exp_len, exp_prefix) in expected {
        let rx = base + rem;
        let mut buf = [0xCC_u8; PATCHABLE_X86_JMP_MAX_BYTES];
        let site = emit_patchable_x86_jmp_rel32(&mut buf, rx, target).expect("emit x86 jmp");
        assert_eq!(site.patch_offset, exp_off);
        assert_eq!(site.len, exp_len);
        assert_eq!(site.kind, BranchPatchKind::X86Rel32);
        assert_eq!((rx + site.patch_offset) & 3, 0);
        assert_eq!(&buf[..exp_off], exp_prefix);
        let disp = i32::from_le_bytes(buf[exp_off..exp_len].try_into().expect("4-byte disp32"));
        assert_eq!((rx + exp_len) as i64 + i64::from(disp), target as i64);
        // Trailing bytes beyond `site.len` stay untouched.
        assert!(buf[exp_len..].iter().all(|&b| b == 0xCC));
    }
}

#[test]
fn emit_patchable_x86_jcc_rel32_aligns_disp32_and_validates_cond() {
    let base = 0x2000_0000_usize;
    let target = 0x1FFF_FF80_usize;
    let cond_je = 0x04_u8;
    let expected = [
        (0_usize, 4_usize, 8_usize, &[0x66_u8, 0x90, 0x0F, 0x84][..]),
        (1, 3, 7, &[0x90, 0x0F, 0x84][..]),
        (2, 2, 6, &[0x0F, 0x84][..]),
        (3, 5, 9, &[0x0F, 0x1F, 0x00, 0x0F, 0x84][..]),
    ];
    for (rem, exp_off, exp_len, exp_prefix) in expected {
        let rx = base + rem;
        let mut buf = [0xAA_u8; PATCHABLE_X86_JCC_MAX_BYTES];
        let site =
            emit_patchable_x86_jcc_rel32(&mut buf, rx, cond_je, target).expect("emit x86 jcc");
        assert_eq!(site.patch_offset, exp_off);
        assert_eq!(site.len, exp_len);
        assert_eq!(site.kind, BranchPatchKind::X86JccRel32);
        assert_eq!((rx + site.patch_offset) & 3, 0);
        assert_eq!(&buf[..exp_off], exp_prefix);
        let disp = i32::from_le_bytes(buf[exp_off..exp_len].try_into().expect("4-byte disp32"));
        assert_eq!((rx + exp_len) as i64 + i64::from(disp), target as i64);
        assert!(buf[exp_len..].iter().all(|&b| b == 0xAA));
    }

    // Reject invalid condition code > 0x0F and short buffer without mutating `buf`.
    let mut bad_buf = [0x55_u8; PATCHABLE_X86_JCC_MAX_BYTES];
    assert!(matches!(
        emit_patchable_x86_jcc_rel32(&mut bad_buf, base, 0x10, target),
        Err(ChainError::Alloc(AllocError::Unsupported(_)))
    ));
    assert!(bad_buf.iter().all(|&b| b == 0x55));

    let mut short = [0x55_u8; 8];
    assert!(matches!(
        emit_patchable_x86_jcc_rel32(&mut short, base + 3, cond_je, target),
        Err(ChainError::OutOfBounds { .. })
    ));
    assert!(short.iter().all(|&b| b == 0x55));
}

#[test]
fn emit_patchable_aarch64_b_encodes_and_checks_bounds_and_reach() {
    let rx = 0x1000_0000_usize;
    let mut buf = [0xFF_u8; 8];
    let site = emit_patchable_aarch64_b(&mut buf, rx, rx + 0x20).expect("emit aarch64 B");
    assert_eq!(site.patch_offset, 0);
    assert_eq!(site.len, PATCHABLE_AARCH64_B_BYTES);
    assert_eq!(site.kind, BranchPatchKind::Aarch64Branch26);
    assert_eq!(u32::from_le_bytes(buf[..4].try_into().expect("u32")), 0x1400_0008);
    assert_eq!(&buf[4..], &[0xFF; 4]);

    // Backward branch within -128 MiB.
    let mut back = [0_u8; 4];
    emit_patchable_aarch64_b(&mut back, rx, rx - 0x0800_0000).expect("max negative B");
    assert_eq!(u32::from_le_bytes(back), 0x1600_0000);

    // Out-of-range (+128 MiB), unaligned, and too-short buffer all fail closed without mutation.
    let mut untouched = [0x77_u8; 4];
    assert!(matches!(
        emit_patchable_aarch64_b(&mut untouched, rx, rx + 0x0800_0000),
        Err(ChainError::Reloc(_))
    ));
    assert!(matches!(
        emit_patchable_aarch64_b(&mut untouched, rx + 2, rx + 8),
        Err(ChainError::UnalignedSite { .. })
    ));
    assert_eq!(untouched, [0x77; 4]);
    let mut tiny = [0_u8; 3];
    assert!(matches!(
        emit_patchable_aarch64_b(&mut tiny, rx, rx + 4),
        Err(ChainError::OutOfBounds { .. })
    ));
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[test]
fn inline_direct_jmp_and_jcc_execute_and_patch_live() {
    let arena = JitPageArena::with_va_window_mode(2 * 1024 * 1024, WxPatchMode::PersistentRw)
        .expect("va window");
    let ret_val = |v: u32| {
        let b = v.to_le_bytes();
        arena.alloc_exec(&[0xB8, b[0], b[1], b[2], b[3], 0xC3]).expect("ret stub")
    };
    let fb_taken = ret_val(10);
    let fb_fall = ret_val(20);
    let chained_taken = ret_val(111);
    let chained_fall = ret_val(222);

    // `test edi, edi` (85 FF, SysV) / `test ecx, ecx` (85 C9, Win64) + `jz fb_taken` + `jmp fb_fall`.
    let mut jcc_off = 0_usize;
    let mut jmp_off = 0_usize;
    let slot = arena
        .try_alloc_exec_with::<ChainError, _>(2 + 9 + 8, FunctionKind::JitEntry, |buf, rx_ptr| {
            buf.fill(0xCC);
            buf[0] = 0x85;
            buf[1] = if cfg!(windows) { 0xC9 } else { 0xFF };
            let jcc = emit_patchable_x86_jcc_rel32(
                &mut buf[2..],
                rx_ptr.addr() + 2,
                0x04, // JZ / JE
                fb_taken.as_ptr().addr(),
            )?;
            jcc_off = 2 + jcc.patch_offset;
            let tail = 2 + jcc.len;
            assert_eq!(patchable_direct_jump_len(rx_ptr.addr() + tail), Some(8));
            let jmp = emit_patchable_direct_jump(
                &mut buf[tail..],
                rx_ptr.addr() + tail,
                fb_fall.as_ptr().addr(),
            )?;
            jmp_off = tail + jmp.patch_offset;
            Ok(())
        })
        .expect("alloc inline branch block");

    // SAFETY: `slot`, `fb_*`, and `chained_*` stay live RX across the calls below.
    let f: extern "C" fn(u32) -> u32 = unsafe { std::mem::transmute(slot.as_ptr()) };
    assert_eq!(f(0), 10);
    assert_eq!(f(1), 20);

    let patches = [
        PendingBranchPatch {
            source_slot: slot.clone(),
            patch_offset: jcc_off,
            kind: BranchPatchKind::X86JccRel32,
            target_rx_addr: chained_taken.as_ptr().addr(),
        },
        PendingBranchPatch {
            source_slot: slot.clone(),
            patch_offset: jmp_off,
            kind: BranchPatchKind::X86Rel32,
            target_rx_addr: chained_fall.as_ptr().addr(),
        },
    ];
    patch_branches_batched(&patches).expect("batch patch jcc + jmp");
    assert_eq!(f(0), 111);
    assert_eq!(f(7), 222);

    // Register both edges and verify `remove_outgoing_edges` + `retarget_edges`.
    let chains: ReverseChainList<u64> = ReverseChainList::new();
    chains.register_direct_edge(
        1,
        DirectChainEdge {
            source_slot: slot.clone(),
            patch_offset: jcc_off,
            kind: BranchPatchKind::X86JccRel32,
            fallback_rx_addr: fb_taken.as_ptr().addr(),
        },
    );
    chains.register_direct_edge(
        2,
        DirectChainEdge {
            source_slot: slot.clone(),
            patch_offset: jmp_off,
            kind: BranchPatchKind::X86Rel32,
            fallback_rx_addr: fb_fall.as_ptr().addr(),
        },
    );
    let table = Arc::new(ChainTargetTable::new(2, 0));
    chains.register_indirect_edge(
        1,
        IndirectChainEdge { table: Arc::clone(&table), index: 0, fallback_rx_addr: 0 },
    );
    assert_eq!(chains.remove_outgoing_edges(&[slot.as_ptr().addr()], &table, &[0]), (2, 1));
    assert_eq!(chains.incoming_counts(&1), (0, 0));
    assert_eq!(chains.incoming_counts(&2), (0, 0));
}

#[test]
fn target_key_list_transitions_and_dedups() {
    let mut list: TargetKeyList<u64> = TargetKeyList::Empty;
    list.push_unique(10);
    list.push_unique(10);
    assert!(matches!(list, TargetKeyList::One(10)));
    list.push_unique(20);
    list.push_unique(10);
    assert!(matches!(list, TargetKeyList::Two(10, 20)));
    list.push_unique(30);
    list.push_unique(20);
    assert!(matches!(list, TargetKeyList::Many(_)));
    assert!(!list.remove_key(&20));
    assert!(!list.remove_key(&10));
    assert!(list.remove_key(&30));

    let mut two: TargetKeyList<u64> = TargetKeyList::Empty;
    two.push_unique(1);
    two.push_unique(2);
    assert!(!two.remove_key(&99));
    assert!(!two.remove_key(&1));
    let mut collected = Vec::new();
    two.for_each(|k| collected.push(k));
    assert_eq!(collected, vec![2]);
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[test]
fn large_batch_over_stack_cap_patches_and_unchains_cleanly() {
    let arena = JitPageArena::with_va_window_mode(2 * 1024 * 1024, WxPatchMode::StrictSeal)
        .expect("va window");
    let ret_a = arena.alloc_exec(&[0xB8, 1, 0, 0, 0, 0xC3]).expect("a");
    let ret_b = arena.alloc_exec(&[0xB8, 2, 0, 0, 0, 0xC3]).expect("b");
    let chains: ReverseChainList<u64> = ReverseChainList::new();
    let mut patches = Vec::new();
    let mut slots = Vec::new();
    for _ in 0..24 {
        let mut off = 0;
        let s = arena
            .alloc_exec_with(PATCHABLE_X86_JMP_MAX_BYTES, FunctionKind::JitEntry, |buf, rx| {
                let site = emit_patchable_direct_jump(buf, rx.addr(), ret_a.as_ptr().addr())
                    .expect("emit");
                off = site.patch_offset;
            })
            .expect("slot");
        patches.push(PendingBranchPatch {
            source_slot: s.clone(),
            patch_offset: off,
            kind: BranchPatchKind::X86Rel32,
            target_rx_addr: ret_b.as_ptr().addr(),
        });
        chains.register_direct_edge(
            99,
            DirectChainEdge {
                source_slot: s.clone(),
                patch_offset: off,
                kind: BranchPatchKind::X86Rel32,
                fallback_rx_addr: ret_a.as_ptr().addr(),
            },
        );
        slots.push(s);
    }
    patch_branches_batched(&patches).expect("patch 24");
    for s in &slots {
        // SAFETY: `s` and `ret_b` remain live RX.
        let f: extern "C" fn() -> u32 = unsafe { std::mem::transmute(s.as_ptr()) };
        assert_eq!(f(), 2);
    }
    let rep = chains.unchain_target(&99).expect("unchain 24");
    assert_eq!(rep.direct_unchained, 24);
    for s in &slots {
        // SAFETY: `s` and `ret_a` remain live RX.
        let f: extern "C" fn() -> u32 = unsafe { std::mem::transmute(s.as_ptr()) };
        assert_eq!(f(), 1);
    }
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[test]
fn unchain_targets_returning_sources_deduplicates_predecessors_and_resets_edges() {
    let arena = JitPageArena::with_va_window_mode(2 * 1024 * 1024, WxPatchMode::PersistentRw)
        .expect("va window");
    let fb = arena.alloc_exec(&[0xB8, 7, 0, 0, 0, 0xC3]).expect("fb");
    let t1 = arena.alloc_exec(&[0xB8, 11, 0, 0, 0, 0xC3]).expect("t1");
    let t2 = arena.alloc_exec(&[0xB8, 22, 0, 0, 0, 0xC3]).expect("t2");

    let mut jcc_off = 0;
    let mut jmp_off = 0;
    let pred = arena
        .try_alloc_exec_with::<ChainError, _>(2 + 9 + 8, FunctionKind::JitEntry, |buf, rx_ptr| {
            buf.fill(0xCC);
            buf[0] = 0x85;
            buf[1] = if cfg!(windows) { 0xC9 } else { 0xFF };
            let jcc = emit_patchable_x86_jcc_rel32(
                &mut buf[2..],
                rx_ptr.addr() + 2,
                0x04,
                t1.as_ptr().addr(),
            )?;
            jcc_off = 2 + jcc.patch_offset;
            let base = 2 + jcc.len;
            let jmp = emit_patchable_x86_jmp_rel32(
                &mut buf[base..],
                rx_ptr.addr() + base,
                t2.as_ptr().addr(),
            )?;
            jmp_off = base + jmp.patch_offset;
            Ok(())
        })
        .expect("pred");

    let table = std::sync::Arc::new(ChainTargetTable::new(4, fb.as_ptr().addr() as u64));
    assert!(table.set(1, t1.as_ptr().addr() as u64));
    assert!(table.set(3, t2.as_ptr().addr() as u64));

    let chains: ReverseChainList<u64> = ReverseChainList::new();
    let (empty_rep, empty_src) = chains.unchain_targets_returning_sources(&[]).expect("empty");
    assert_eq!(empty_rep.direct_unchained, 0);
    assert!(empty_src.direct_source_addrs.is_empty());

    chains.register_direct_edge(
        10,
        DirectChainEdge {
            source_slot: pred.clone(),
            patch_offset: jcc_off,
            kind: BranchPatchKind::X86JccRel32,
            fallback_rx_addr: fb.as_ptr().addr(),
        },
    );
    chains.register_direct_edge(
        20,
        DirectChainEdge {
            source_slot: pred.clone(),
            patch_offset: jmp_off,
            kind: BranchPatchKind::X86Rel32,
            fallback_rx_addr: fb.as_ptr().addr(),
        },
    );
    chains.register_indirect_edge(
        10,
        IndirectChainEdge {
            table: std::sync::Arc::clone(&table),
            index: 3,
            fallback_rx_addr: fb.as_ptr().addr() as u64,
        },
    );
    chains.register_indirect_edge(
        20,
        IndirectChainEdge {
            table: std::sync::Arc::clone(&table),
            index: 1,
            fallback_rx_addr: fb.as_ptr().addr() as u64,
        },
    );

    let (rep, src) =
        chains.unchain_targets_returning_sources(&[10, 20, 999, 10]).expect("unchain targets");
    assert_eq!(rep.direct_unchained, 2);
    assert_eq!(rep.indirect_unchained, 2);
    assert_eq!(src.direct_source_addrs, vec![pred.as_ptr().addr()]);
    assert_eq!(src.indirect_table_slots, vec![1, 3]);
    assert_eq!(table.get(1), Some(fb.as_ptr().addr() as u64));
    assert_eq!(table.get(3), Some(fb.as_ptr().addr() as u64));
}
