use rust_alloc::vec;

use super::*;

#[test]
fn power_of_two_guarded_slab_stride_matches_4k_16k_64k_hosts() {
    const SLAB: usize = 64 * 1024;
    assert_eq!(slab_va_stride(SLAB, 4 * 1024), Some(128 * 1024));
    assert_eq!(slab_va_stride(SLAB, 16 * 1024), Some(128 * 1024));
    assert_eq!(slab_va_stride(SLAB, 64 * 1024), Some(256 * 1024));
    assert_eq!(slab_va_stride(0, 4096), None);
    assert_eq!(slab_va_stride(SLAB, 3000), None);
}

#[test]
fn host_pc_map_indexes_by_stride_shift_and_rejects_guards() {
    for (page, expected_stride, expected_shift) in [
        (4 * 1024, 128 * 1024, 17_u32),
        (16 * 1024, 128 * 1024, 17_u32),
        (64 * 1024, 256 * 1024, 18_u32),
    ] {
        let cap = 64 * 1024;
        let stride = slab_va_stride(cap, page).expect("stride");
        assert_eq!(stride, expected_stride);
        let base = 0x1000_0000_usize;
        let map = HostPcMap::new(base, stride, 8, page, cap).expect("pc map");
        assert_eq!(map.stride_shift(), expected_shift);

        let slab3_rx = base + 3 * stride + page;
        assert_eq!(map.slab_index_for_addr(slab3_rx - 1), None);
        assert_eq!(map.slab_index_for_addr(slab3_rx + cap), None);
        assert_eq!(map.slab_index_for_addr(slab3_rx + 0x40), Some((3, 0x40)));

        let rec_a = TrapSiteRecord {
            native_end_off: 12,
            guest_pc: 0x4000,
            pcode_sub_idx: 0,
            insns_retired_in_passage: 1,
            live_reg_flush_id: 2,
        };
        let rec_b = TrapSiteRecord {
            native_end_off: 32,
            guest_pc: 0x4004,
            pcode_sub_idx: 3,
            insns_retired_in_passage: 2,
            live_reg_flush_id: 4,
        };
        map.insert_slot(slab3_rx + 0x80, 32, vec![rec_a, rec_b]).expect("insert");
        assert_eq!(map.lookup(slab3_rx + 0x80), Some(rec_a));
        assert_eq!(map.lookup(slab3_rx + 0x80 + 11), Some(rec_a));
        assert_eq!(map.lookup(slab3_rx + 0x80 + 12), Some(rec_b));
        assert_eq!(map.lookup(slab3_rx + 0x80 + 31), Some(rec_b));
        assert_eq!(map.lookup(slab3_rx + 0x80 + 32), None);
        assert!(map.remove_slot(slab3_rx + 0x80));
        assert_eq!(map.lookup(slab3_rx + 0x80), None);
    }
}

#[test]
fn host_pc_map_lock_free_qsbr_reclamation_and_concurrent_reads() {
    assert!(std::mem::align_of::<HostPcMap>() >= 64);
    assert!(std::mem::align_of::<AtomicSlabDir>() >= 64);
    let cap = 64 * 1024;
    let page = 4 * 1024;
    let stride = slab_va_stride(cap, page).expect("stride");
    let base = 0x2000_0000_usize;
    let qsbr = QsbrDomain::new();
    let map = HostPcMap::with_qsbr(base, stride, 4, page, cap, qsbr.clone()).expect("pc map");

    assert_eq!(map.slab_index_for_addr(0), None);
    assert_eq!(map.slab_index_for_addr(base - 1), None);
    assert_eq!(map.slab_index_for_addr(base + 4 * stride), None);
    assert_eq!(map.slab_index_for_addr(usize::MAX), None);

    let mut handles = Vec::new();
    for slab in 0..4_usize {
        let m = map.clone();
        let q = qsbr.clone();
        handles.push(std::thread::spawn(move || {
            let mut worker = q.register_worker();
            worker.enter();
            let rx = base + slab * stride + page + 0x100;
            let rec = TrapSiteRecord {
                native_end_off: 16,
                guest_pc: 0x1000 + (slab as u64) * 0x100,
                pcode_sub_idx: slab as u16,
                insns_retired_in_passage: 1,
                live_reg_flush_id: 0,
            };
            m.insert_slot(rx, 16, vec![rec]).expect("insert");
            for off in 0..16 {
                assert_eq!(m.lookup(rx + off), Some(rec));
            }
            assert!(m.remove_slot(rx));
            worker.quiescent();
        }));
    }
    for h in handles {
        h.join().expect("worker join");
    }
    assert!(qsbr.wait_for_grace_period() >= 4);
    assert_eq!(map.retired_snapshot_count(), 0);
}

#[test]
fn host_pc_map_remove_overlapping_slots_clears_split_or_coalesced_spans() {
    let cap = 64 * 1024;
    let page = 4 * 1024;
    let stride = slab_va_stride(cap, page).expect("stride");
    let base = 0x3000_0000_usize;
    let qsbr = QsbrDomain::new();
    let map = HostPcMap::with_qsbr(base, stride, 2, page, cap, qsbr.clone()).expect("pc map");
    let slab0_rx = base + page;
    let rec1 = TrapSiteRecord {
        native_end_off: 32,
        guest_pc: 0x1000,
        pcode_sub_idx: 0,
        insns_retired_in_passage: 1,
        live_reg_flush_id: 0,
    };
    let rec2 = TrapSiteRecord {
        native_end_off: 32,
        guest_pc: 0x2000,
        pcode_sub_idx: 0,
        insns_retired_in_passage: 2,
        live_reg_flush_id: 0,
    };
    let rec3 = TrapSiteRecord {
        native_end_off: 16,
        guest_pc: 0x3000,
        pcode_sub_idx: 0,
        insns_retired_in_passage: 3,
        live_reg_flush_id: 0,
    };
    map.insert_slot(slab0_rx + 0x100, 32, vec![rec1]).expect("insert 1");
    map.insert_slot(slab0_rx + 0x120, 32, vec![rec2]).expect("insert 2");
    map.insert_slot(slab0_rx + 0x200, 16, vec![rec3]).expect("insert 3");

    assert!(!map.remove_slot(slab0_rx + 0x110));
    assert_eq!(map.remove_overlapping_slots(slab0_rx + 0x110, 32), 2);
    assert_eq!(map.lookup(slab0_rx + 0x100), None);
    assert_eq!(map.lookup(slab0_rx + 0x120), None);
    assert_eq!(map.lookup(slab0_rx + 0x200), Some(rec3));
    assert!(qsbr.wait_for_grace_period() >= 1);
    assert_eq!(map.retired_snapshot_count(), 0);
}

#[test]
fn host_pc_map_lookup_recovery_rejects_invalid_sites() {
    let cap = 64 * 1024;
    let page = 4 * 1024;
    let stride = slab_va_stride(cap, page).expect("stride");
    let base = 0x4000_0000_usize;
    let map = HostPcMap::new(base, stride, 2, page, cap).expect("pc map");
    let slot_rx = base + page + 0x200;
    let trap = TrapSiteRecord {
        native_end_off: 64,
        guest_pc: 0x5000,
        pcode_sub_idx: 0,
        insns_retired_in_passage: 1,
        live_reg_flush_id: 0,
    };
    let invalid_cases = [
        vec![RecoverySite { fault_off: 8, cold_stub_off: 0 }],
        vec![RecoverySite { fault_off: 8, cold_stub_off: 8 }],
        vec![RecoverySite { fault_off: 8, cold_stub_off: 64 }],
        vec![RecoverySite { fault_off: 64, cold_stub_off: 48 }],
        vec![
            RecoverySite { fault_off: 16, cold_stub_off: 48 },
            RecoverySite { fault_off: 16, cold_stub_off: 52 },
        ],
        vec![
            RecoverySite { fault_off: 20, cold_stub_off: 48 },
            RecoverySite { fault_off: 12, cold_stub_off: 52 },
        ],
    ];
    for sites in invalid_cases {
        assert_eq!(
            map.insert_slot_with_recovery(slot_rx, 64, vec![trap], sites),
            Err(PcMapError::InvalidRecoverySite)
        );
    }
}

#[test]
fn host_pc_map_lookup_recovery_matches_exact_fault_off_only_and_validates() {
    let cap = 64 * 1024;
    let page = 4 * 1024;
    let stride = slab_va_stride(cap, page).expect("stride");
    let base = 0x4000_0000_usize;
    let qsbr = QsbrDomain::new();
    let map = HostPcMap::with_qsbr(base, stride, 2, page, cap, qsbr.clone()).expect("pc map");
    let slot_rx = base + page + 0x200;
    let trap = TrapSiteRecord {
        native_end_off: 64,
        guest_pc: 0x5000,
        pcode_sub_idx: 0,
        insns_retired_in_passage: 1,
        live_reg_flush_id: 0,
    };

    let rec_sites = vec![
        RecoverySite { fault_off: 0, cold_stub_off: 40 },
        RecoverySite { fault_off: 12, cold_stub_off: 48 },
        RecoverySite { fault_off: 28, cold_stub_off: 56 },
    ];
    map.insert_slot_with_recovery(slot_rx, 64, vec![trap], rec_sites).expect("insert recovery");

    let plain_rx = slot_rx + 0x80;
    map.insert_slot(plain_rx, 32, vec![TrapSiteRecord { native_end_off: 32, ..trap }])
        .expect("insert plain");
    assert_eq!(map.lookup_recovery(plain_rx), None);

    assert_eq!(map.lookup_recovery(slot_rx), Some(slot_rx + 40));
    assert_eq!(map.lookup_recovery(slot_rx + 1), None);
    assert_eq!(map.lookup_recovery(slot_rx + 11), None);
    assert_eq!(map.lookup_recovery(slot_rx + 12), Some(slot_rx + 48));
    assert_eq!(map.lookup_recovery(slot_rx + 13), None);
    assert_eq!(map.lookup_recovery(slot_rx + 27), None);
    assert_eq!(map.lookup_recovery(slot_rx + 28), Some(slot_rx + 56));
    assert_eq!(map.lookup_recovery(slot_rx + 29), None);
    assert_eq!(map.lookup_recovery(slot_rx - 1), None);
    assert_eq!(map.lookup_recovery(slot_rx + 64), None);

    assert_eq!(map.remove_overlapping_slots(slot_rx + 10, 8), 1);
    assert_eq!(map.lookup_recovery(slot_rx), None);
    assert_eq!(map.lookup_recovery(slot_rx + 12), None);
    assert_eq!(map.lookup_recovery(slot_rx + 28), None);
    assert!(qsbr.wait_for_grace_period() >= 1);
    assert_eq!(map.retired_snapshot_count(), 0);
}

#[test]
fn host_pc_map_insert_single_site_inline_roundtrip_and_validation() {
    let cap = 64 * 1024;
    let page = 4 * 1024;
    let stride = slab_va_stride(cap, page).expect("stride");
    let base = 0x5000_0000_usize;
    let map = HostPcMap::new(base, stride, 2, page, cap).expect("pc map");
    let slot_a = base + page + 0x100;
    let slot_b = base + page + 0x180;
    let rec_a = TrapSiteRecord {
        native_end_off: 48,
        guest_pc: 0x1_0000,
        pcode_sub_idx: 0,
        insns_retired_in_passage: 4,
        live_reg_flush_id: 0,
    };
    let rec_b = TrapSiteRecord {
        native_end_off: 32,
        guest_pc: 0x2_0000,
        pcode_sub_idx: 0,
        insns_retired_in_passage: 2,
        live_reg_flush_id: 0,
    };
    assert_eq!(
        map.insert_single_site(slot_a, 48, TrapSiteRecord { native_end_off: 0, ..rec_a }),
        Err(PcMapError::InvalidSiteOrder)
    );
    assert_eq!(
        map.insert_single_site(slot_a, 48, TrapSiteRecord { native_end_off: 49, ..rec_a }),
        Err(PcMapError::InvalidSiteOrder)
    );
    map.insert_single_site(slot_a, 48, rec_a).expect("insert a");
    map.insert_single_site(slot_b, 32, rec_b).expect("insert b");
    assert_eq!(map.lookup(slot_a), Some(rec_a));
    assert_eq!(map.lookup(slot_a + 47), Some(rec_a));
    assert_eq!(map.lookup(slot_a + 48), None);
    assert_eq!(map.lookup(slot_b + 15), Some(rec_b));
    assert_eq!(map.lookup_recovery(slot_a), None);
}

#[test]
fn recovery_storage_inlines_up_to_four_sites_and_spills_at_five() {
    assert!(matches!(RecoveryStorage::from_vec(vec![]), RecoveryStorage::Empty));
    for count in 1..=INLINE_RECOVERY_CAP {
        let sites: Vec<RecoverySite> = (0..count)
            .map(|i| RecoverySite { fault_off: (i * 4) as u32, cold_stub_off: (32 + i * 4) as u32 })
            .collect();
        let storage = RecoveryStorage::from_vec(sites.clone());
        assert!(
            matches!(storage, RecoveryStorage::Inline { len, .. } if usize::from(len) == count)
        );
        assert_eq!(storage.as_slice(), sites.as_slice());
    }
    let five: Vec<RecoverySite> = (0..5)
        .map(|i| RecoverySite { fault_off: (i * 4) as u32, cold_stub_off: (40 + i * 4) as u32 })
        .collect();
    let spilled = RecoveryStorage::from_vec(five.clone());
    assert!(matches!(spilled, RecoveryStorage::Many(_)));
    assert_eq!(spilled.as_slice(), five.as_slice());
}

#[test]
fn insert_batch_with_recovery_amortizes_snapshots_and_is_atomic_on_overlap() {
    let cap = 64 * 1024;
    let page = 4 * 1024;
    let stride = slab_va_stride(cap, page).expect("stride");
    let base = 0x6000_0000_usize;
    let map = HostPcMap::new(base, stride, 4, page, cap).expect("pc map");
    let s0 = base + page;
    let s1 = base + stride + page;

    let trap = |pc: u64, end: u32| TrapSiteRecord {
        native_end_off: end,
        guest_pc: pc,
        pcode_sub_idx: 0,
        insns_retired_in_passage: 1,
        live_reg_flush_id: 0,
    };
    let t0 = [trap(0x100, 64)];
    let t1 = [trap(0x200, 64)];
    let t2 = [trap(0x300, 64)];
    let r_inline = [
        RecoverySite { fault_off: 4, cold_stub_off: 48 },
        RecoverySite { fault_off: 8, cold_stub_off: 52 },
        RecoverySite { fault_off: 12, cold_stub_off: 56 },
        RecoverySite { fault_off: 16, cold_stub_off: 60 },
    ];
    let r_many = [
        RecoverySite { fault_off: 0, cold_stub_off: 40 },
        RecoverySite { fault_off: 4, cold_stub_off: 44 },
        RecoverySite { fault_off: 8, cold_stub_off: 48 },
        RecoverySite { fault_off: 12, cold_stub_off: 52 },
        RecoverySite { fault_off: 16, cold_stub_off: 56 },
    ];

    // Empty batch is a no-op.
    map.insert_batch_with_recovery(&[]).expect("empty batch");
    assert_eq!(map.retired_snapshot_count(), 0);

    // Seed one slot in slab 0; inserting 3 unsorted slots in slab 0 retires exactly 1 snapshot!
    map.insert_single_site(s0 + 0x100, 64, trap(0x050, 64)).expect("seed");
    assert_eq!(map.retired_snapshot_count(), 0);
    map.insert_batch_with_recovery(&[
        BatchPcEntry {
            slot_rx_addr: s0 + 0x300,
            slot_len: 64,
            sites: &t2,
            recovery_sites: &r_many,
        },
        BatchPcEntry { slot_rx_addr: s0, slot_len: 64, sites: &t0, recovery_sites: &r_inline },
        BatchPcEntry { slot_rx_addr: s0 + 0x200, slot_len: 64, sites: &t1, recovery_sites: &[] },
    ])
    .expect("single-slab batch");
    assert_eq!(map.retired_snapshot_count(), 1);
    assert_eq!(map.lookup(s0 + 10), Some(t0[0]));
    assert_eq!(map.lookup_recovery(s0 + 16), Some(s0 + 60));
    assert_eq!(map.lookup(s0 + 0x100), Some(trap(0x050, 64)));
    assert_eq!(map.lookup(s0 + 0x200), Some(t1[0]));
    assert_eq!(map.lookup_recovery(s0 + 0x300 + 16), Some(s0 + 0x300 + 56));

    // Intra-batch overlap rejects cleanly without retiring a snapshot.
    let err = map.insert_batch_with_recovery(&[
        BatchPcEntry { slot_rx_addr: s1 + 0x40, slot_len: 64, sites: &t0, recovery_sites: &[] },
        BatchPcEntry { slot_rx_addr: s1 + 0x60, slot_len: 64, sites: &t1, recovery_sites: &[] },
    ]);
    assert_eq!(err, Err(PcMapError::OverlappingSlot { start: 0x60, end: 0xA0 }));
    assert_eq!(map.lookup(s1 + 0x40), None);

    // Multi-slab batch: if slab 1 overlaps an existing slot, slab 0 must remain untouched.
    map.insert_single_site(s1 + 0x100, 64, trap(0x900, 64)).expect("seed s1");
    let err = map.insert_batch_with_recovery(&[
        BatchPcEntry { slot_rx_addr: s0 + 0x500, slot_len: 64, sites: &t0, recovery_sites: &[] },
        BatchPcEntry { slot_rx_addr: s1 + 0x120, slot_len: 64, sites: &t1, recovery_sites: &[] },
    ]);
    assert_eq!(err, Err(PcMapError::OverlappingSlot { start: 0x120, end: 0x160 }));
    assert_eq!(map.lookup(s0 + 0x500), None);

    // Valid multi-slab batch swaps both slabs once each.
    let retired_before = map.retired_snapshot_count();
    map.insert_batch_with_recovery(&[
        BatchPcEntry {
            slot_rx_addr: s1 + 0x200,
            slot_len: 64,
            sites: &t1,
            recovery_sites: &r_inline,
        },
        BatchPcEntry {
            slot_rx_addr: s0 + 0x500,
            slot_len: 64,
            sites: &t0,
            recovery_sites: &r_inline,
        },
    ])
    .expect("valid multi-slab batch");
    assert_eq!(map.retired_snapshot_count(), retired_before + 2);
    assert_eq!(map.lookup_recovery(s0 + 0x500 + 4), Some(s0 + 0x500 + 48));
    assert_eq!(map.lookup_recovery(s1 + 0x200 + 12), Some(s1 + 0x200 + 56));
}

#[test]
fn host_pc_map_batched_remove_slots_and_hot_cache_line_layout() {
    assert!(std::mem::offset_of!(HostPcMapInner, slab_stride) + std::mem::size_of::<usize>() <= 64);
    let cap = 64 * 1024;
    let page = 4 * 1024;
    let stride = slab_va_stride(cap, page).expect("stride");
    let base = 0x3000_0000_usize;
    let map = HostPcMap::new(base, stride, 4, page, cap).expect("pc map");

    let s0_a = base + page + 0x10;
    let s0_b = base + page + 0x40;
    let s0_c = base + page + 0x80;
    let s1_a = base + stride + page + 0x20;
    let s1_b = base + stride + page + 0x60;
    let rec = |pc: u64| TrapSiteRecord {
        native_end_off: 16,
        guest_pc: pc,
        pcode_sub_idx: 0,
        insns_retired_in_passage: 1,
        live_reg_flush_id: 0,
    };
    map.insert_slot(s0_a, 16, vec![rec(1)]).expect("s0_a");
    map.insert_slot(s0_b, 16, vec![rec(2)]).expect("s0_b");
    map.insert_slot(s0_c, 16, vec![rec(3)]).expect("s0_c");
    map.insert_slot(s1_a, 16, vec![rec(4)]).expect("s1_a");
    map.insert_slot(s1_b, 16, vec![rec(5)]).expect("s1_b");
    let retired_before = map.retired_snapshot_count();

    // Remove 2 of 3 from slab 0 and all 2 from slab 1, plus duplicate and out-of-window addrs.
    let removed = map.remove_slots(&[s1_b, s0_a, s0_a, 0, s1_a, s0_c, base + page + 0x200]);
    assert_eq!(removed, 4);
    // Exactly 1 snapshot swap per touched slab (slab 0 + slab 1 = 2).
    assert_eq!(map.retired_snapshot_count() - retired_before, 2);
    assert_eq!(map.lookup(s0_a), None);
    assert_eq!(map.lookup(s0_b), Some(rec(2)));
    assert_eq!(map.lookup(s0_c), None);
    assert_eq!(map.lookup(s1_a), None);
    assert_eq!(map.lookup(s1_b), None);
}
