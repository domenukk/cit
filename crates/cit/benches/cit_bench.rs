//! Criterion benchmarks for `cit` core JIT runtime primitives:
//! W^X sub-page slab allocation (`ExecutableSlabSlot::new`, `new_batch`, free-list reuse),
//! standalone dual-mapped `MemfdExecAllocator` publication, typed forward-edge CFI handle
//! resolution (`CodePointerTable`), compilation stack guard (`with_compile_stack`), and
//! settled online arm arbitration (`CostDuel::decide`).

use std::hint::black_box;
use std::sync::Arc;

use cit::{
    effective_tier, slab_va_stride, tier_token, with_compile_stack, AllocParams, ChainTargetTable,
    CodePointerTable, CodePointerTable64, CompileCache, CostDuel, DirectMappedCache, DuelArm,
    DynamicL1Cache, ExecAllocator, ExecutableSlabSlot, FunctionKind, HostPcMap, MemfdExecAllocator,
    Mutex, QsbrDomain, StickyLog2Band, TrapSiteRecord,
};
use criterion::{criterion_group, criterion_main, Criterion};

#[cfg(target_arch = "x86_64")]
const RET_STUB: &[u8] = &[0xb8, 0x2a, 0x00, 0x00, 0x00, 0xc3];

#[cfg(target_arch = "aarch64")]
const RET_STUB: &[u8] = &[0x40, 0x05, 0x80, 0x52, 0xc0, 0x03, 0x5f, 0xd6];

#[cfg(target_arch = "riscv64")]
const RET_STUB: &[u8] = &[0x13, 0x05, 0xa0, 0x02, 0x67, 0x80, 0x00, 0x00];

#[cfg(target_arch = "s390x")]
const RET_STUB: &[u8] = &[0xa7, 0x29, 0x00, 0x2a, 0x07, 0xfe];

const BATCH_FUNC_COUNT: usize = 8;
const CPT_INITIAL_CAPACITY: usize = 256;
const DUEL_WARMUP_STEPS: usize = 2_048;
const DUEL_FAST_NANOS: i64 = 120;
const DUEL_SLOW_NANOS: i64 = 480;
const DUEL_WORK_UNITS: f64 = 1.0;

fn bench_slab_and_memfd(c: &mut Criterion) {
    let mut group = c.benchmark_group("wx_code_publish");

    group.bench_function("slab_slot_alloc_and_reclaim_6b", |b| {
        b.iter(|| {
            let slot = ExecutableSlabSlot::new(black_box(RET_STUB))
                .expect("slab W^X publication must succeed");
            black_box(slot.as_ptr());
        });
    });

    let batch_blobs: [&[u8]; BATCH_FUNC_COUNT] = [RET_STUB; BATCH_FUNC_COUNT];
    group.bench_function("slab_slot_batch_8_funcs", |b| {
        b.iter(|| {
            let slots = ExecutableSlabSlot::new_batch(black_box(&batch_blobs))
                .expect("batch slab W^X publication must succeed");
            black_box(slots.len());
            ExecutableSlabSlot::drop_batch(slots);
        });
    });

    let cpt = Arc::new(Mutex::new(CodePointerTable::new(CPT_INITIAL_CAPACITY)));
    let params = AllocParams::default();
    group.bench_function("memfd_standalone_guarded_publish", |b| {
        b.iter(|| {
            let mut allocator = MemfdExecAllocator::with_cpt(Arc::clone(&cpt));
            let mut buf = allocator
                .alloc(black_box(RET_STUB.len()), &params)
                .expect("memfd RW alloc must succeed");
            buf.as_mut_slice().copy_from_slice(RET_STUB);
            let handle = allocator.finalize(buf).expect("memfd W^X finalize must succeed");
            black_box(handle);
        });
    });

    group.finish();
}

fn bench_cfi_stack_and_cost_duel(c: &mut Criterion) {
    let mut group = c.benchmark_group("cfi_stack_and_duel");

    let anchor = ExecutableSlabSlot::new(RET_STUB).expect("allocate anchor slot");
    let mut cpt = CodePointerTable::new(CPT_INITIAL_CAPACITY);
    let handle = cpt
        .try_register_code_typed(anchor.as_ptr(), FunctionKind::JitEntry)
        .expect("register benchmark anchor");

    group.bench_function("cpt_typed_resolve_hit", |b| {
        b.iter(|| {
            black_box(cpt.get_code_ptr_typed(black_box(handle), FunctionKind::JitEntry));
        });
    });

    group.bench_function("cpt_typed_resolve_kind_reject", |b| {
        b.iter(|| {
            black_box(cpt.get_code_ptr_typed(black_box(handle), FunctionKind::RuntimeHelper));
        });
    });

    group.bench_function("slot_global_cpt_resolve_verified", |b| {
        b.iter(|| {
            black_box(anchor.resolve_verified());
        });
    });

    group.bench_function("with_compile_stack_passthrough", |b| {
        b.iter(|| {
            black_box(with_compile_stack(|| black_box(42_u64)));
        });
    });

    let mut duel = CostDuel::new();
    for _ in 0..DUEL_WARMUP_STEPS {
        let d = duel.decide(DuelArm::First, [DUEL_WORK_UNITS, DUEL_WORK_UNITS]);
        if d.timed {
            let ns = match d.arm {
                DuelArm::First => DUEL_FAST_NANOS,
                DuelArm::Second => DUEL_SLOW_NANOS,
            };
            duel.record(d.arm, DUEL_WORK_UNITS, ns);
        }
    }
    group.bench_function("cost_duel_decide_settled", |b| {
        b.iter(|| {
            let d = duel.decide(DuelArm::First, black_box([DUEL_WORK_UNITS, DUEL_WORK_UNITS]));
            if d.timed {
                duel.record(d.arm, DUEL_WORK_UNITS, DUEL_FAST_NANOS);
            }
            black_box(d.arm);
        });
    });

    let l2_cache: CompileCache<[u8; 32], Arc<u64>, 16> = CompileCache::new(64);
    let sample_key = [0x5A_u8; 32];
    let sample_hash = u64::from_le_bytes([0x5A_u8; 8]);
    l2_cache.insert(sample_hash, sample_key, Arc::new(99));
    group.bench_function("compile_cache_l2_sharded_hit", |b| {
        b.iter(|| {
            black_box(l2_cache.get(black_box(sample_hash), black_box(&sample_key)));
        });
    });

    let mut l1_cache: DirectMappedCache<&'static str, Arc<u64>, 16> = DirectMappedCache::new();
    let src = "return function(buf, max_size) return buf end";
    let l1_epoch = l2_cache.epoch();
    l1_cache.insert_in_epoch(l1_epoch, sample_hash, src, Arc::new(99));
    group.bench_function("direct_mapped_l1_exact_hit", |b| {
        b.iter(|| {
            let q = black_box(src);
            let epoch = l2_cache.epoch();
            black_box(l1_cache.get_in_epoch(epoch, black_box(sample_hash), |s| *s == q));
        });
    });

    group.finish();
}

fn bench_bt_hot_paths(c: &mut Criterion) {
    let mut group = c.benchmark_group("bt_hot_paths");

    let cap = 64 * 1024;
    let page = 4 * 1024;
    let stride = slab_va_stride(cap, page).expect("stride");
    let base = 0x1000_0000_usize;
    let pc_map = HostPcMap::new(base, stride, 16, page, cap).expect("pc map");
    let slot_rx = base + 5 * stride + page + 0x200;
    pc_map
        .insert_slot(
            slot_rx,
            64,
            vec![
                TrapSiteRecord {
                    native_end_off: 32,
                    guest_pc: 0x401000,
                    pcode_sub_idx: 0,
                    insns_retired_in_passage: 1,
                    live_reg_flush_id: 0,
                },
                TrapSiteRecord {
                    native_end_off: 64,
                    guest_pc: 0x401004,
                    pcode_sub_idx: 1,
                    insns_retired_in_passage: 2,
                    live_reg_flush_id: 1,
                },
            ],
        )
        .expect("insert slot");
    group.bench_function("host_pc_map_shift_index", |b| {
        b.iter(|| black_box(pc_map.slab_index_for_addr(black_box(slot_rx + 40))));
    });
    group.bench_function("host_pc_map_trap_lookup", |b| {
        b.iter(|| black_box(pc_map.lookup(black_box(slot_rx + 40))));
    });

    let chain_tbl = ChainTargetTable::new(1024, 0xdead_beef);
    chain_tbl.set(77, 0x7fff_1234_0000);
    group.bench_function("chain_target_table_get", |b| {
        b.iter(|| black_box(chain_tbl.get(black_box(77))));
    });
    group.bench_function("chain_target_table_set", |b| {
        b.iter(|| black_box(chain_tbl.set(black_box(77), black_box(0x7fff_1234_0010))));
    });

    let mut cpt64 = CodePointerTable64::new(CPT_INITIAL_CAPACITY);
    let handle64 = cpt64
        .try_register_code_typed(std::ptr::without_provenance(0x1000), FunctionKind::JitEntry)
        .expect("register64");
    group.bench_function("cpt64_resolve_typed", |b| {
        b.iter(|| black_box(cpt64.get_code_ptr_typed(black_box(handle64), FunctionKind::JitEntry)));
    });

    let mut dyn_l1: DynamicL1Cache<&'static str, Arc<u64>> = DynamicL1Cache::new(64);
    let dyn_key = "gndli::passage::0x401000";
    let dyn_hash = 0x9E37_79B9_7F4A_7C15_u64;
    dyn_l1.insert_in_epoch(1, dyn_hash, dyn_key, Arc::new(77));
    group.bench_function("dynamic_l1_ref_hit", |b| {
        b.iter(|| {
            let q = black_box(dyn_key);
            let hit = dyn_l1.get_ref_in_epoch(1, black_box(dyn_hash), |k| *k == q).map(|v| **v);
            black_box(hit);
        });
    });

    let qsbr = QsbrDomain::new();
    let mut worker = qsbr.register_worker();
    worker.enter();
    group.bench_function("qsbr_quiescent_steady", |b| {
        b.iter(|| {
            worker.quiescent();
            black_box(qsbr.current_epoch());
        });
    });

    let mut band: StickyLog2Band<6> = StickyLog2Band::new(16);
    group.bench_function("simd_tier_and_sticky_band", |b| {
        b.iter(|| {
            let tok = tier_token();
            let eff = effective_tier();
            let idx = band.classify(black_box(1_024));
            black_box((tok, eff, idx));
        });
    });

    group.finish();
}

criterion_group!(
    cit_benches,
    bench_slab_and_memfd,
    bench_cfi_stack_and_cost_duel,
    bench_bt_hot_paths
);
criterion_main!(cit_benches);
