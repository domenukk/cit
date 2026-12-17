use rust_alloc::string::String;
use rust_alloc::vec;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Barrier;

use super::*;

#[test]
fn singleflight_coalesces_concurrent_compiles_into_one_invocation() {
    let cache: Arc<CompileCache<u64, Arc<u64>, 4>> = Arc::new(CompileCache::new(8));
    let compile_runs = Arc::new(AtomicUsize::new(0));
    let start = Arc::new(Barrier::new(4));
    let mut handles = Vec::with_capacity(4);

    for _ in 0..4 {
        let c = Arc::clone(&cache);
        let runs = Arc::clone(&compile_runs);
        let bar = Arc::clone(&start);
        handles.push(std::thread::spawn(move || {
            bar.wait();
            c.get_or_try_compile::<&'static str, _>(0xABCD_1234, 77, || {
                runs.fetch_add(1, Ordering::SeqCst);
                std::thread::yield_now();
                Ok(Arc::new(7700))
            })
            .expect("compile must succeed")
        }));
    }

    for h in handles {
        assert_eq!(*h.join().expect("worker panicked"), 7700);
    }
    assert_eq!(compile_runs.load(Ordering::SeqCst), 1, "singleflight must compile once");
    let stats = cache.stats();
    assert_eq!(stats.misses, 1);
    assert_eq!(stats.hits + stats.coalesced_hits, 3);
    assert_eq!(stats.entries, 1);
}

#[test]
fn failed_and_panicking_leader_releases_inflight_without_poisoning() {
    let cache: CompileCache<u32, u32, 2> = CompileCache::new(4);
    let err = cache.get_or_try_compile(9, 9, || Err("syntax error"));
    assert_eq!(err, Err("syntax error"));
    assert!(cache.is_empty());

    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = cache.get_or_try_compile::<(), _>(9, 9, || panic!("simulated compiler bug"));
    }));
    assert!(panicked.is_err());
    assert!(cache.is_empty());

    let ok = cache.get_or_try_compile::<(), _>(9, 9, || Ok(42)).expect("retry succeeds");
    assert_eq!(ok, 42);
    assert_eq!(cache.get(9, &9), Some(42));
}

#[test]
fn clock_eviction_hash_collision_chain_remove_and_l1_epoch_sync() {
    let cache: CompileCache<u64, u64, 1> = CompileCache::new(3);
    let same_hash = 0xDEAD_BEEF_u64;
    cache.insert_weighted(same_hash, 10, 100, 64);
    cache.insert_weighted(same_hash, 20, 200, 64);
    cache.insert_weighted(same_hash, 30, 300, 64);
    assert_eq!(cache.get(same_hash, &10), Some(100));
    assert_eq!(cache.get(same_hash, &20), Some(200));
    assert_eq!(cache.get(same_hash, &30), Some(300));
    assert_eq!(cache.stats().resident_bytes, 192);

    let mut l1: DirectMappedCache<&'static str, u64, 4> = DirectMappedCache::new();
    let ep0 = cache.epoch();
    l1.insert_in_epoch(ep0, same_hash, "k20", 200);
    assert_eq!(l1.get_in_epoch(cache.epoch(), same_hash, |s| *s == "k20"), Some(200));

    assert_eq!(cache.remove(same_hash, &20), Some(200));
    assert_eq!(cache.get(same_hash, &20), None);
    assert_eq!(cache.get(same_hash, &10), Some(100));
    assert_eq!(cache.get(same_hash, &30), Some(300));
    assert_eq!(cache.resident_bytes(), 128);
    assert_eq!(
        l1.get_in_epoch(cache.epoch(), same_hash, |s| *s == "k20"),
        None,
        "remove() must advance epoch and invalidate L1 without scanning"
    );

    let ep1 = cache.epoch();
    l1.insert_in_epoch(ep1, same_hash, "k10", 100);
    cache.clear();
    assert!(cache.is_empty());
    assert_eq!(cache.resident_bytes(), 0);
    assert_eq!(l1.get_in_epoch(cache.epoch(), same_hash, |s| *s == "k10"), None);
}

#[test]
fn byte_budget_evicts_oldest_entries_in_fifo_clock_order_and_handles_oversized_entry() {
    let cache: CompileCache<u64, u64, 1> = CompileCache::with_byte_budget(64, 1_000);
    for k in 1..=3_u64 {
        cache.insert_weighted(k, k, k * 10, 300);
    }
    assert_eq!(cache.len(), 3);
    assert_eq!(cache.resident_bytes(), 900);

    cache.insert_weighted(4, 4, 40, 600);
    assert_eq!(cache.len(), 2);
    assert_eq!(cache.resident_bytes(), 900);
    assert_eq!(cache.get(1, &1), None, "oldest entry 1 must be evicted first");
    assert_eq!(cache.get(2, &2), None, "second-oldest entry 2 must be evicted second");
    assert_eq!(cache.get(3, &3), Some(30), "newer entry 3 must survive multi-eviction");
    assert_eq!(cache.get(4, &4), Some(40));

    cache.insert_weighted(99, 99, 990, 2_500);
    assert_eq!(cache.len(), 1);
    assert_eq!(cache.resident_bytes(), 2_500);
    assert_eq!(cache.get(99, &99), Some(990));
}

#[test]
fn overwrite_bumps_epoch_and_invalidates_paired_l1() {
    let cache: CompileCache<u64, u64, 1> = CompileCache::new(4);
    let h = 0x1234_5678_u64;
    cache.insert(h, 1, 100);
    let ep0 = cache.epoch();
    let mut l1: DirectMappedCache<u64, u64, 4> = DirectMappedCache::new();
    l1.insert_in_epoch(ep0, h, 1, 100);
    assert_eq!(l1.get_in_epoch(cache.epoch(), h, |k| *k == 1), Some(100));

    cache.insert(h, 1, 200);
    assert!(
        cache.epoch() > ep0,
        "replacing an existing key via insert must advance epoch for L1 coherency"
    );
    assert_eq!(l1.get_in_epoch(cache.epoch(), h, |k| *k == 1), None);
    assert_eq!(cache.get(h, &1), Some(200));

    let ep1 = cache.epoch();
    cache.insert_weighted(h, 1, 300, 64);
    assert!(
        cache.epoch() > ep1,
        "replacing an existing key via insert_weighted must advance epoch"
    );
    assert_eq!(cache.get(h, &1), Some(300));
}

#[test]
fn clock_eviction_advances_epoch_and_drops_stale_l1_arcs() {
    let cache: CompileCache<u64, Arc<u64>, 1> = CompileCache::with_byte_budget(2, 200);
    let mut l1: DirectMappedCache<u64, Arc<u64>, 8> = DirectMappedCache::new();
    let v1 = Arc::new(11_u64);
    cache.insert_weighted(1, 1, Arc::clone(&v1), 100);
    l1.insert_in_epoch(cache.epoch(), 1, 1, Arc::clone(&v1));
    assert_eq!(Arc::strong_count(&v1), 3);

    let v2 = Arc::new(22_u64);
    cache.insert_weighted(2, 2, Arc::clone(&v2), 100);
    let ep_before = cache.epoch();

    // Inserting `v3` evicts unreferenced `v1` by both count and byte budget.
    let v3 = Arc::new(33_u64);
    cache.insert_weighted(3, 3, Arc::clone(&v3), 100);
    assert!(cache.epoch() > ep_before, "clock eviction must advance L1 epoch");
    assert_eq!(l1.get_in_epoch(cache.epoch(), 1, |k| *k == 1), None);

    // Next L1 insertion into a different set sweeps stale-epoch slots and drops `v1`'s Arc.
    l1.insert_in_epoch(cache.epoch(), 0x8000, 3, Arc::clone(&v3));
    assert_eq!(Arc::strong_count(&v1), 1, "L1 sweep must release evicted Arc");
}

#[test]
fn clear_and_remove_during_singleflight_prevent_stale_reinsertion() {
    for use_clear in [true, false] {
        let cache: Arc<CompileCache<u64, u64, 1>> = Arc::new(CompileCache::new(8));
        let key = 42_u64;
        let hash = 0xCAFE_BABE_u64;
        let entered_compile = Arc::new(Barrier::new(2));
        let finish_compile = Arc::new(Barrier::new(2));

        let c_lead = Arc::clone(&cache);
        let b_enter = Arc::clone(&entered_compile);
        let b_finish = Arc::clone(&finish_compile);
        let leader = std::thread::spawn(move || {
            c_lead
                .get_or_try_compile::<(), _>(hash, key, || {
                    b_enter.wait();
                    b_finish.wait();
                    Ok(999)
                })
                .expect("leader compile succeeds")
        });

        entered_compile.wait();

        let c_wait = Arc::clone(&cache);
        let waiter = std::thread::spawn(move || {
            c_wait
                .get_or_try_compile::<(), _>(hash, key, || {
                    panic!("waiter must coalesce onto in-flight leader")
                })
                .expect("waiter receives leader result")
        });

        loop {
            let waiter_attached = {
                let shard = cache.shards[0].0.read();
                shard.get_inflight(&key).is_some_and(|slot| Arc::strong_count(slot) >= 3)
            };
            if waiter_attached {
                break;
            }
            std::thread::yield_now();
        }

        if use_clear {
            cache.clear();
        } else {
            let _ = cache.remove(hash, &key);
        }
        finish_compile.wait();

        assert_eq!(leader.join().expect("leader thread"), 999);
        assert_eq!(waiter.join().expect("waiter thread"), 999);
        assert_eq!(
            cache.get(hash, &key),
            None,
            "stale singleflight compile must NOT be cached after invalidation (use_clear={use_clear})"
        );
    }
}

#[test]
fn evicted_and_cleared_values_drop_outside_shard_lock() {
    #[derive(Clone)]
    struct ReentrantDrop {
        cache: Arc<CompileCache<u64, ReentrantDrop, 1>>,
        dropped_unlocked: Arc<AtomicBool>,
        armed: bool,
    }

    impl Drop for ReentrantDrop {
        fn drop(&mut self) {
            if !self.armed {
                return;
            }
            assert!(
                self.cache.shards[0].0.try_write().is_some(),
                "shard lock must NOT be held while dropping evicted cache value"
            );
            let _ = self.cache.get(0, &9999);
            self.dropped_unlocked.store(true, Ordering::SeqCst);
        }
    }

    let cache: Arc<CompileCache<u64, ReentrantDrop, 1>> = Arc::new(CompileCache::new(1));
    let flag_evict = Arc::new(AtomicBool::new(false));
    let v1 = ReentrantDrop {
        cache: Arc::clone(&cache),
        dropped_unlocked: Arc::clone(&flag_evict),
        armed: true,
    };
    cache.insert(1, 1, v1);

    let flag_overwrite = Arc::new(AtomicBool::new(false));
    let v1_new = ReentrantDrop {
        cache: Arc::clone(&cache),
        dropped_unlocked: Arc::clone(&flag_overwrite),
        armed: true,
    };
    cache.insert(1, 1, v1_new);
    assert!(flag_evict.load(Ordering::SeqCst), "overwritten value must drop outside lock");

    let flag_compile_evict = Arc::new(AtomicBool::new(false));
    let v2 = ReentrantDrop {
        cache: Arc::clone(&cache),
        dropped_unlocked: Arc::clone(&flag_compile_evict),
        armed: true,
    };
    cache.insert(2, 2, v2);
    assert!(flag_overwrite.load(Ordering::SeqCst), "clock-evicted value must drop outside lock");

    let flag_clear = Arc::new(AtomicBool::new(false));
    let mut compiled = cache
        .get_or_try_compile::<(), _>(3, 3, || {
            Ok(ReentrantDrop {
                cache: Arc::clone(&cache),
                dropped_unlocked: Arc::clone(&flag_clear),
                armed: true,
            })
        })
        .expect("compile succeeds");
    compiled.armed = false;
    drop(compiled);
    assert!(
        flag_compile_evict.load(Ordering::SeqCst),
        "singleflight-evicted value must drop outside lock"
    );

    cache.clear();
    assert!(flag_clear.load(Ordering::SeqCst), "clear()-dropped value must drop outside lock");
}

#[test]
fn concurrent_multithread_compile_cache_get_and_compile_stress() {
    #[cfg(miri)]
    const THREADS: usize = 4;
    #[cfg(not(miri))]
    const THREADS: usize = 8;
    #[cfg(miri)]
    const ITERS_PER_THREAD: usize = 40;
    #[cfg(not(miri))]
    const ITERS_PER_THREAD: usize = 2_000;
    const HOT_KEYS: u64 = 16;

    let cache: Arc<CompileCache<u64, Arc<u64>, 4>> = Arc::new(CompileCache::new(16));
    for k in 0..HOT_KEYS {
        cache.insert(k.wrapping_mul(FMIX_C1), k, Arc::new(k * 10 + 7));
    }

    let barrier = Arc::new(Barrier::new(THREADS));
    let mut handles = Vec::with_capacity(THREADS);
    for tid in 0..THREADS {
        let c = Arc::clone(&cache);
        let bar = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            bar.wait();
            for step in 0..ITERS_PER_THREAD {
                let k = ((tid + step) as u64) % HOT_KEYS;
                let h = k.wrapping_mul(FMIX_C1);
                let val = if step % 2 == 0 {
                    c.get(h, &k).expect("hot key must remain resident")
                } else {
                    c.get_or_try_compile::<(), _>(h, k, || {
                        panic!("hot key must hit shared read fast path without recompiling")
                    })
                    .expect("hit succeeds")
                };
                assert_eq!(*val, k * 10 + 7);
            }
        }));
    }

    for h in handles {
        h.join().expect("reader thread panicked");
    }
    let stats = cache.stats();
    assert_eq!(stats.hits, (THREADS * ITERS_PER_THREAD) as u64);
    assert_eq!(stats.misses, 0);
    assert_eq!(stats.entries, HOT_KEYS as usize);
}

#[test]
fn remove_batch_blocks_earlier_shard_inflight_leader_until_epoch_bumps() {
    use std::sync::atomic::AtomicBool;
    use std::sync::Barrier;

    let cache: Arc<CompileCache<u64, u64, 16>> = Arc::new(CompileCache::new(16));
    let h0 = (0_u64..1024).find(|&h| CompileCache::<u64, u64, 16>::shard_index(h) == 0).unwrap();
    let h1 = (0_u64..1024).find(|&h| CompileCache::<u64, u64, 16>::shard_index(h) == 15).unwrap();

    let leader_in_compile = Arc::new(Barrier::new(2));
    let release_leader = Arc::new(AtomicBool::new(false));
    let c_leader = Arc::clone(&cache);
    let b_leader = Arc::clone(&leader_in_compile);
    let r_leader = Arc::clone(&release_leader);
    let leader = std::thread::spawn(move || {
        c_leader
            .get_or_try_compile::<(), _>(h0, 1, || {
                b_leader.wait();
                while !r_leader.load(Ordering::Acquire) {
                    std::thread::yield_now();
                }
                Ok(999_u64)
            })
            .expect("compile succeeds")
    });

    leader_in_compile.wait();
    // Hold shard 15 read guard so `remove_batch` pauses between visiting shard 0 and bumping
    // `self.epoch` at the end of the batch.
    let pin_shard_15 = cache.shards[15].0.read();
    let remover_started = Arc::new(Barrier::new(2));
    let c_rem = Arc::clone(&cache);
    let b_rem = Arc::clone(&remover_started);
    let remover = std::thread::spawn(move || {
        b_rem.wait();
        c_rem.remove_batch(&[(h0, 1), (h1, 2)])
    });
    remover_started.wait();
    // Deterministically wait until `remover` holds the exclusive write lock on `shards[0]`
    // (and is parked waiting on `pin_shard_15`), zero wall-clock `sleep` race under Miri!
    let mut spins = 0_usize;
    while cache.shards[0].0.try_read().is_some() {
        spins += 1;
        assert!(spins < 1_000_000, "remover failed to acquire shards[0] write lock");
        std::thread::yield_now();
    }
    release_leader.store(true, Ordering::Release);
    for _ in 0..8 {
        std::thread::yield_now();
    }
    drop(pin_shard_15);

    assert_eq!(leader.join().expect("leader join"), 999);
    assert!(remover.join().expect("remover join").is_empty());
    assert_eq!(
        cache.get(h0, &1),
        None,
        "in-flight pre-SMC leader on shard 0 must not commit stale code before epoch bumps"
    );
}

#[test]
fn concurrent_4thread_striped_hits_and_zero_clone_get_with_accuracy() {
    #[derive(Debug)]
    struct CountedValue {
        payload: u64,
        clones: Arc<AtomicUsize>,
    }
    impl Clone for CountedValue {
        fn clone(&self) -> Self {
            self.clones.fetch_add(1, Ordering::Relaxed);
            Self { payload: self.payload, clones: Arc::clone(&self.clones) }
        }
    }

    let clone_counter = Arc::new(AtomicUsize::new(0));
    let cache: Arc<CompileCache<u64, CountedValue, 4>> = Arc::new(CompileCache::new(32));
    for k in 0_u64..8 {
        let h = k.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        cache.insert(
            h,
            k,
            CountedValue { payload: k * 100 + 7, clones: Arc::clone(&clone_counter) },
        );
    }
    assert_eq!(clone_counter.load(Ordering::Relaxed), 0);
    assert!(cache.contains_key(0, &0));
    assert!(!cache.contains_key(999, &999));
    assert_eq!(clone_counter.load(Ordering::Relaxed), 0, "contains_key must not clone V");

    let iters_per_thread: u64 = if cfg!(miri) { 16 } else { 2_500 };
    let bar = Arc::new(Barrier::new(4));
    let mut threads = Vec::with_capacity(4);
    for _ in 0..4 {
        let c = Arc::clone(&cache);
        let b = Arc::clone(&bar);
        threads.push(std::thread::spawn(move || {
            b.wait();
            for step in 0..iters_per_thread {
                let k = step & 7;
                let h = k.wrapping_mul(0x9e37_79b9_7f4a_7c15);
                let got = c.get_with(h, &k, |v| v.payload);
                assert_eq!(got, Some(k * 100 + 7));
                let got2 = c
                    .get_or_try_compile_with::<u64, (), _, _, _>(
                        h,
                        k,
                        |_| 8,
                        || unreachable!("key already cached"),
                        |v| v.payload,
                    )
                    .expect("cached hit");
                assert_eq!(got2, k * 100 + 7);
            }
        }));
    }
    for t in threads {
        t.join().expect("reader thread clean");
    }
    assert_eq!(
        clone_counter.load(Ordering::Relaxed),
        0,
        "get_with and get_or_try_compile_with hits must perform literally 0 V::clone() calls"
    );
    assert_eq!(cache.stats().hits, 4 * iters_per_thread * 2);
}

#[test]
fn u64_mix_hasher_avoids_eight_byte_periodic_xor_cancellation() {
    use std::hash::{BuildHasher, Hasher};

    let bh = super::U64MixBuildHasher::default();
    let hash_bytes = |data: &[u8]| {
        let mut h = bh.build_hasher();
        h.write(data);
        h.finish()
    };
    let h_empty = hash_bytes(&[]);
    let h_aa = hash_bytes(&[0xAA_u8; 16]);
    let h_bb = hash_bytes(&[0xBB_u8; 16]);
    let h_aa32 = hash_bytes(&[0xAA_u8; 32]);
    assert_ne!(h_aa, h_empty);
    assert_ne!(h_aa, h_bb);
    assert_ne!(h_aa, h_aa32);
}

#[test]
fn dynamic_l1_cache_two_way_associativity_epochs_and_selective_invalidation() {
    use super::DynamicL1Cache;

    assert!(std::mem::align_of::<DynamicL1Cache<u64, u64>>() >= 64);

    // Non-power-of-two and zero capacities round up to a power of two >= 2.
    let tiny: DynamicL1Cache<u64, u64> = DynamicL1Cache::new(0);
    assert_eq!(tiny.capacity(), 2);
    assert_eq!(tiny.set_count(), 1);
    let rounded: DynamicL1Cache<u64, u64> = DynamicL1Cache::new(200);
    assert_eq!(rounded.capacity(), 256);
    assert_eq!(rounded.set_count(), 128);

    // Three hashes colliding into set 3 of a 128-set (256-slot) cache.
    let mut l1: DynamicL1Cache<&'static str, u64> = DynamicL1Cache::new(256);
    let h_a: u64 = 0x0000_0001_0000_0002;
    let h_b: u64 = 0x0000_0010_0000_0013;
    let h_c: u64 = 0x0000_0020_0000_0023;
    l1.insert(h_a, "alpha", 11);
    l1.insert(h_b, "beta", 22);
    assert_eq!(l1.get_by(h_a, |k| *k == "alpha"), Some(11));
    assert_eq!(l1.get_by(h_b, |k| *k == "beta"), Some(22));
    assert_eq!(l1.get_by(h_a, |k| *k == "wrong"), None);
    assert_eq!(l1.get_ref_in_epoch(0, h_b, |k| *k == "beta"), Some(&22));

    // In-place update preserves the sibling way and keeps the updated way from immediate eviction.
    l1.insert(h_a, "alpha", 12);
    l1.insert(h_c, "gamma", 33);
    assert_eq!(l1.get_by(h_a, |k| *k == "alpha"), Some(12));
    assert_eq!(l1.get_by(h_b, |k| *k == "beta"), None);
    assert_eq!(l1.get_by(h_c, |k| *k == "gamma"), Some(33));

    // Epoch gating + epoch-0 reset + selective invalidation + clear.
    l1.insert_in_epoch(5, 0x101, "p1", 100);
    l1.insert_in_epoch(5, 0x102, "p2", 200);
    assert_eq!(l1.get_by(h_a, |k| *k == "alpha"), None);
    l1.insert_in_epoch(0, 0x103, "ep0", 300);
    l1.insert_in_epoch(5, 0x104, "p4", 400);
    assert_eq!(l1.get_in_epoch(0, 0x103, |k| *k == "ep0"), None);
    assert_eq!(l1.get_in_epoch(5, 0x104, |k| *k == "p4"), Some(400));

    assert_eq!(l1.invalidate_where(|k| *k == "p1"), 1);
    assert_eq!(l1.get_in_epoch(5, 0x101, |k| *k == "p1"), None);
    assert_eq!(l1.get_in_epoch(5, 0x102, |k| *k == "p2"), Some(200));

    // Multi-word victim bitset: verify set 67 (word 1, bit 3) works independently of set 3.
    let h_s67_a: u64 = 67;
    let h_s67_b: u64 = 67 + 128;
    let h_s67_c: u64 = 67 + 256;
    l1.insert_in_epoch(5, h_s67_a, "s67a", 1);
    l1.insert_in_epoch(5, h_s67_b, "s67b", 2);
    l1.insert_in_epoch(5, h_s67_c, "s67c", 3);
    assert_eq!(l1.get_in_epoch(5, h_s67_a, |k| *k == "s67a"), None);
    assert_eq!(l1.get_in_epoch(5, h_s67_b, |k| *k == "s67b"), Some(2));
    assert_eq!(l1.get_in_epoch(5, h_s67_c, |k| *k == "s67c"), Some(3));

    l1.clear();
    assert_eq!(l1.get_in_epoch(5, 0x102, |k| *k == "p2"), None);
    assert_eq!(l1.get_in_epoch(5, h_s67_c, |k| *k == "s67c"), None);
}

#[test]
fn clear_returning_evicted_and_get_or_try_compile_retiring_bypass_sync_drop() {
    use std::sync::atomic::AtomicUsize;

    struct TrackedDrop {
        id: u64,
        drops: Arc<AtomicUsize>,
    }
    impl Drop for TrackedDrop {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }

    let drops = Arc::new(AtomicUsize::new(0));
    let hook_calls = Arc::new(AtomicUsize::new(0));
    let hook_log = Arc::new(crate::sync::Mutex::new(Vec::new()));
    let hook_calls_c = Arc::clone(&hook_calls);
    let hook_log_c = Arc::clone(&hook_log);

    let cache: CompileCache<u64, Arc<TrackedDrop>, 1> =
        CompileCache::new(2).with_eviction_hook(move |batch| {
            hook_calls_c.fetch_add(1, Ordering::SeqCst);
            hook_log_c.lock().extend(batch);
        });
    assert!(!cache.set_eviction_hook(|_| {}), "second set_eviction_hook must return false");

    let mk = |id: u64| Arc::new(TrackedDrop { id, drops: Arc::clone(&drops) });

    // Fill 2-slot shard, then evict key 1 via `get_or_try_compile_retiring`: per-call closure gets
    // ownership and neither synchronous drop nor the cache-level hook runs.
    let mut local_retired = Vec::new();
    for k in [1_u64, 2, 3] {
        let v = cache
            .get_or_try_compile_retiring::<(), _, _, _>(
                k,
                k,
                |_| 64,
                || Ok(mk(k)),
                |ev| local_retired.extend(ev),
            )
            .expect("compile");
        drop(v);
    }
    assert_eq!(local_retired.len(), 1);
    assert_eq!(local_retired[0].0, 1);
    assert_eq!(hook_calls.load(Ordering::SeqCst), 0);
    assert_eq!(drops.load(Ordering::SeqCst), 0);

    // `clear_returning_evicted` returns the remaining 2 values without dropping or calling hook.
    let cleared = cache.clear_returning_evicted();
    let mut ids: Vec<u64> = cleared.iter().map(|v| v.id).collect();
    ids.sort_unstable();
    assert_eq!(ids, vec![2, 3]);
    assert_eq!(cache.len(), 0);
    assert_eq!(cache.resident_bytes(), 0);
    assert_eq!(hook_calls.load(Ordering::SeqCst), 0);
    assert_eq!(drops.load(Ordering::SeqCst), 0);

    // `insert` + `clear()` route evicted entries into the cache-level hook instead of dropping.
    cache.insert_weighted(10, 10, mk(10), 32);
    cache.insert_weighted(11, 11, mk(11), 32);
    cache.insert_weighted(12, 12, mk(12), 32);
    cache.clear();
    assert_eq!(hook_calls.load(Ordering::SeqCst), 2);
    assert_eq!(hook_log.lock().len(), 3);
    assert_eq!(drops.load(Ordering::SeqCst), 0);

    drop(local_retired);
    drop(cleared);
    hook_log.lock().clear();
    assert_eq!(drops.load(Ordering::SeqCst), 6);
}

#[test]
fn concurrent_singleflight_eviction_hook_defers_drops_across_qsbr_grace_period() {
    use std::sync::atomic::AtomicUsize;
    use std::sync::Barrier;

    struct TrackedSlot {
        retired: AtomicBool,
        premature_drops: Arc<AtomicUsize>,
        total_drops: Arc<AtomicUsize>,
    }
    impl Drop for TrackedSlot {
        fn drop(&mut self) {
            if !self.retired.load(Ordering::Acquire) {
                self.premature_drops.fetch_add(1, Ordering::SeqCst);
            }
            self.total_drops.fetch_add(1, Ordering::SeqCst);
        }
    }

    let qsbr = crate::qsbr::QsbrDomain::new();
    let mut reader = qsbr.register_worker();
    reader.enter();

    let premature_drops = Arc::new(AtomicUsize::new(0));
    let total_drops = Arc::new(AtomicUsize::new(0));
    let compiled_count = Arc::new(AtomicUsize::new(0));
    let retired_count = Arc::new(AtomicUsize::new(0));

    let qsbr_hook = qsbr.clone();
    let retired_hook = Arc::clone(&retired_count);
    let cache: Arc<CompileCache<u64, Arc<TrackedSlot>, 4>> = Arc::new(
        CompileCache::new(2).with_eviction_hook(move |batch: Vec<(u64, Arc<TrackedSlot>)>| {
            retired_hook.fetch_add(batch.len(), Ordering::SeqCst);
            for (_, slot) in batch {
                slot.retired.store(true, Ordering::Release);
                let safe_epoch = qsbr_hook.retire_value(slot);
                assert!(safe_epoch > 0);
            }
        }),
    );

    let num_threads = 6;
    let barrier = Arc::new(Barrier::new(num_threads));
    let mut handles = Vec::with_capacity(num_threads);
    for t in 0..num_threads {
        let c = Arc::clone(&cache);
        let b = Arc::clone(&barrier);
        let pd = Arc::clone(&premature_drops);
        let td = Arc::clone(&total_drops);
        let cc = Arc::clone(&compiled_count);
        handles.push(std::thread::spawn(move || {
            b.wait();
            for i in 0..48_u64 {
                // Mix shared keys (singleflight coalescing) and unique keys (heavy CLOCK eviction).
                let key = if i % 3 == 0 { i % 12 } else { (t as u64) * 1000 + i };
                let got = c
                    .get_or_try_compile::<(), _>(
                        key.wrapping_mul(0x9E37_79B9_7F4A_7C15),
                        key,
                        || {
                            cc.fetch_add(1, Ordering::SeqCst);
                            Ok(Arc::new(TrackedSlot {
                                retired: AtomicBool::new(false),
                                premature_drops: Arc::clone(&pd),
                                total_drops: Arc::clone(&td),
                            }))
                        },
                    )
                    .expect("compile");
                drop(got);
            }
        }));
    }
    for h in handles {
        h.join().expect("worker thread");
    }

    // Drain remaining resident slots via `clear()` (also routed through the eviction hook).
    cache.clear();
    let total_compiled = compiled_count.load(Ordering::SeqCst);
    assert_eq!(retired_count.load(Ordering::SeqCst), total_compiled);
    assert_eq!(premature_drops.load(Ordering::SeqCst), 0);
    // While `reader` stays pinned inside its QSBR critical section, zero slots may have dropped!
    assert_eq!(total_drops.load(Ordering::SeqCst), 0);

    reader.quiescent();
    drop(reader);
    assert!(qsbr.wait_for_grace_period() >= total_compiled);
    assert_eq!(total_drops.load(Ordering::SeqCst), total_compiled);
    assert_eq!(premature_drops.load(Ordering::SeqCst), 0);
}

#[test]
fn singleflight_shared_err_propagates_once_to_all_waiters_and_allows_later_retry() {
    use super::support::LeaderFault;
    use crate::alloc::AllocError;

    let cache: Arc<CompileCache<u64, u64, 1>> = Arc::new(CompileCache::new(8));
    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let compile_runs = Arc::new(AtomicUsize::new(0));
    let key = 55_u64;
    let hash = 0x5555_u64;

    // Non-Clone error (`AllocError`) shared across leader + 3 concurrent waiters.
    cache.arm_leader_fault(LeaderFault {
        entered: Some(Arc::clone(&entered)),
        release: Some(Arc::clone(&release)),
        hold: std::time::Duration::ZERO,
        error: None,
    });

    let c_lead = Arc::clone(&cache);
    let runs_lead = Arc::clone(&compile_runs);
    let leader = std::thread::spawn(move || {
        c_lead.get_or_try_compile_shared_err::<AllocError, _>(hash, key, || {
            runs_lead.fetch_add(1, Ordering::SeqCst);
            Err(AllocError::Unsupported("shared failure"))
        })
    });
    entered.wait();

    let mut waiters = Vec::with_capacity(3);
    for _ in 0..3 {
        let c_w = Arc::clone(&cache);
        let runs_w = Arc::clone(&compile_runs);
        waiters.push(std::thread::spawn(move || {
            c_w.get_or_try_compile_shared_err::<AllocError, _>(hash, key, || {
                runs_w.fetch_add(1, Ordering::SeqCst);
                Ok(999)
            })
        }));
    }
    // Wait until all 3 waiters hold a clone of the in-flight slot (shard + leader + 3 waiters = 5).
    while cache.shards[0].0.read().get_inflight(&key).is_none_or(|s| Arc::strong_count(s) < 5) {
        std::thread::yield_now();
    }
    release.wait();

    let lead_err = leader.join().expect("leader join").expect_err("leader fails");
    for w in waiters {
        let w_err = w.join().expect("waiter join").expect_err("waiter receives shared err");
        assert!(Arc::ptr_eq(&lead_err, &w_err), "waiter must receive identical Arc<E>");
    }
    assert_eq!(compile_runs.load(Ordering::SeqCst), 1, "must not retry failing compile");
    assert!(cache.is_empty());

    // Subsequent call after settlement runs a fresh compile and succeeds.
    let ok = cache
        .get_or_try_compile_shared_err::<AllocError, _>(hash, key, || Ok(777))
        .expect("fresh retry succeeds");
    assert_eq!(ok, 777);
}

#[test]
fn singleflight_shared_err_mismatched_error_type_and_panic_retry_safely() {
    use super::support::LeaderFault;

    let cache: Arc<CompileCache<u64, u64, 1>> = Arc::new(CompileCache::new(8));
    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let injected: Arc<&'static str> = Arc::new("injected-str-err");
    let erased: Arc<dyn Any + Send + Sync> = Arc::<&'static str>::clone(&injected);
    cache.arm_leader_fault(LeaderFault {
        entered: Some(Arc::clone(&entered)),
        release: Some(Arc::clone(&release)),
        hold: std::time::Duration::ZERO,
        error: Some(erased),
    });

    let c_lead = Arc::clone(&cache);
    let leader = std::thread::spawn(move || {
        c_lead.get_or_try_compile_shared_err::<&'static str, _>(1, 1, || unreachable!("faulted"))
    });
    entered.wait();

    // Waiter with a different error type `i32` must NOT panic; it falls back and compiles cleanly.
    let c_wait = Arc::clone(&cache);
    let waiter =
        std::thread::spawn(move || c_wait.get_or_try_compile_shared_err::<i32, _>(1, 1, || Ok(42)));
    while cache.shards[0].0.read().get_inflight(&1).is_none_or(|s| Arc::strong_count(s) < 3) {
        std::thread::yield_now();
    }
    release.wait();

    let err = leader.join().expect("leader join").expect_err("faulted");
    assert!(Arc::ptr_eq(&err, &injected));
    assert_eq!(waiter.join().expect("waiter join").expect("mismatched E2 retries"), 42);

    // Panicking leader in shared-err mode releases in-flight slot without stranding waiters.
    let p_enter = Arc::new(Barrier::new(2));
    let p_rel = Arc::new(Barrier::new(2));
    let c_p = Arc::clone(&cache);
    let pe = Arc::clone(&p_enter);
    let pr = Arc::clone(&p_rel);
    let panicker = std::thread::spawn(move || {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            c_p.get_or_try_compile_shared_err::<&'static str, _>(2, 2, || {
                pe.wait();
                pr.wait();
                panic!("boom");
            })
        }))
    });
    p_enter.wait();
    let c_pw = Arc::clone(&cache);
    let p_waiter = std::thread::spawn(move || {
        c_pw.get_or_try_compile_shared_err::<&'static str, _>(2, 2, || Ok(88))
    });
    while cache.shards[0].0.read().get_inflight(&2).is_none_or(|s| Arc::strong_count(s) < 3) {
        std::thread::yield_now();
    }
    p_rel.wait();
    assert!(panicker.join().expect("panicker join").is_err());
    assert_eq!(p_waiter.join().expect("waiter join").expect("waiter recovers"), 88);
}

#[test]
fn borrowed_key_lookup_skips_key_allocation_on_hits_and_isolates_l1_epoch() {
    assert_eq!(std::mem::size_of::<AlignedCounter>(), 64);
    let cache: CompileCache<String, u64, 4> = CompileCache::new(8);
    let key_builds = AtomicUsize::new(0);
    let h = 0x1234_5678_9ABC_DEF0_u64;

    let first = cache
        .get_or_try_compile_by::<(), _, _, _>(
            h,
            |k| k == "alpha",
            || {
                key_builds.fetch_add(1, Ordering::Relaxed);
                String::from("alpha")
            },
            || Ok(42),
        )
        .expect("miss compiles");
    assert_eq!(first, 42);
    assert_eq!(key_builds.load(Ordering::Relaxed), 1);

    // Hit via `get_by` and `get_or_try_compile_by` must never construct an owned `String` key.
    assert_eq!(cache.get_by(h, |k| k == "alpha"), Some(42));
    let second = cache
        .get_or_try_compile_by::<(), _, _, _>(
            h,
            |k| k == "alpha",
            || {
                key_builds.fetch_add(1, Ordering::Relaxed);
                String::from("alpha")
            },
            || unreachable!("already cached"),
        )
        .expect("hit succeeds");
    assert_eq!(second, 42);
    assert_eq!(key_builds.load(Ordering::Relaxed), 1);
}
