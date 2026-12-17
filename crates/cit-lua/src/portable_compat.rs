//! Pure-safe portable compatibility primitives used when `cit-lua` is built without the `jit`
//! feature (`default-features = false` / `--no-default-features`).
//!
//! Eliminates all `cit` W^X `mmap`/`mprotect` executable slab allocations, C `psm`/`stacker`
//! stack-switching dependencies, and Cranelift/Wasm code emission while keeping [`ExecutionMode`],
//! [`active_execution_mode`], [`compile_stack`], and sharded singleflight [`cache::CompileCache`]
//! semantics identical for portable-IR interpreter execution.

#![forbid(unsafe_code)]

/// Active runtime execution backend for compiled Lua chunks and functions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExecutionMode {
    /// Native 64-bit machine code published in W^X executable slabs.
    NativeJit,
    /// Dynamically compiled WebAssembly 2.0 JIT module (`wasm32`).
    WasmJit,
    /// Pure-Rust portable-IR interpreter (`GeneralIrProgram`).
    Interpreter,
}

/// Returns the active process execution mode ([`ExecutionMode::Interpreter`] when built without
/// the `jit` feature).
#[inline]
#[must_use]
pub const fn active_execution_mode() -> ExecutionMode {
    ExecutionMode::Interpreter
}

/// Lightweight forward-edge CFI handle placeholder when `cit` W^X slabs are compiled out.
pub mod sandbox {
    /// Opaque code-pointer handle (`0` in pure portable-IR interpreter builds).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
    pub struct CodePointerHandle(pub u32);
}

/// Portable direct-call stack helpers used when Cranelift and `stacker` are compiled out.
pub mod compile_stack {
    /// Minimum remaining stack headroom constant (`512 KiB`) preserved for API parity.
    pub const COMPILE_STACK_RED_ZONE_BYTES: usize = 512 * 1024;
    /// Grown compile-stack segment constant (`16 MiB`) preserved for API parity.
    pub const COMPILE_STACK_BYTES: usize = 16 * 1024 * 1024;

    #[inline(never)]
    fn invoke_compile<R, F: FnOnce() -> R>(compile: F) -> R {
        compile()
    }

    /// Execute `compile` directly without native `stacker` segment allocation.
    #[inline]
    pub fn with_compile_stack_sized<R, F: FnOnce() -> R>(
        _red_zone: usize,
        _stack_size: usize,
        compile: F,
    ) -> R {
        invoke_compile(compile)
    }

    /// Execute `compile` directly without native `stacker` segment allocation.
    #[inline]
    pub fn with_compile_stack<R, F: FnOnce() -> R>(compile: F) -> R {
        invoke_compile(compile)
    }

    /// Execute `compile` directly without native `stacker` segment allocation.
    #[inline]
    pub fn with_fresh_compile_stack<R, F: FnOnce() -> R>(_stack_size: usize, compile: F) -> R {
        invoke_compile(compile)
    }
}

/// Pure-safe 2-way thread-local L1 cache and 16-shard singleflight CLOCK L2 cache.
pub(crate) mod cache {
    use std::collections::HashMap;
    use std::hash::Hash;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::Arc;

    use parking_lot::{Condvar, Mutex, RwLock};

    const VICTIM_MASK_SHIFT_MASK: usize = 63;
    const INITIAL_EPOCH: u64 = 1;
    const NO_SLOT: usize = usize::MAX;

    /// Aggregate lookup, singleflight coalescing, eviction, and memory counters.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub struct CacheStats {
        /// Lookups satisfied directly from a populated shard entry.
        pub hits: u64,
        /// Lookups that ran the caller-supplied compilation closure.
        pub misses: u64,
        /// Concurrent lookups that waited on an in-flight compilation and reused its result.
        pub coalesced_hits: u64,
        /// Populated entries evicted to honor `max_entries_per_shard` or `max_bytes_per_shard`.
        pub evictions: u64,
        /// Current number of resident compiled entries across all shards.
        pub entries: usize,
        /// Current resident byte footprint tracked across all shards.
        pub resident_bytes: usize,
    }

    #[derive(Debug, Clone, Copy)]
    struct L1Tag {
        epoch: u64,
        hash: u64,
    }

    impl L1Tag {
        const EMPTY: Self = Self { epoch: 0, hash: 0 };

        #[inline]
        const fn matches(self, epoch: u64, hash: u64) -> bool {
            self.epoch == epoch && self.hash == hash
        }
    }

    #[derive(Debug)]
    struct L1Entry<K, V> {
        key: K,
        value: V,
    }

    /// Fixed-size 2-way set-associative thread-local front cache.
    #[repr(C, align(64))]
    #[derive(Debug)]
    pub struct DirectMappedCache<K, V, const SLOTS: usize = 16> {
        tags: [L1Tag; SLOTS],
        victim_bits: u64,
        last_epoch: u64,
        entries: [Option<L1Entry<K, V>>; SLOTS],
    }

    impl<K, V, const SLOTS: usize> Default for DirectMappedCache<K, V, SLOTS> {
        fn default() -> Self {
            Self::new()
        }
    }

    impl<K, V, const SLOTS: usize> DirectMappedCache<K, V, SLOTS> {
        #[must_use]
        pub const fn new() -> Self {
            const {
                assert!(SLOTS > 0 && SLOTS.is_power_of_two(), "SLOTS must be a power of two");
            }
            Self {
                tags: [L1Tag::EMPTY; SLOTS],
                victim_bits: 0,
                last_epoch: 0,
                entries: [const { None }; SLOTS],
            }
        }

        #[inline]
        const fn set_index(hash: u64) -> usize {
            if SLOTS < 2 {
                0
            } else {
                ((hash ^ (hash >> 32)) as usize) & ((SLOTS >> 1).saturating_sub(1))
            }
        }

        #[inline]
        fn set_next_victim(&mut self, set: usize, way: usize) {
            let bit = 1_u64 << (set & VICTIM_MASK_SHIFT_MASK);
            if way == 0 {
                self.victim_bits &= !bit;
            } else {
                self.victim_bits |= bit;
            }
        }

        #[inline]
        fn take_and_flip_victim(&mut self, set: usize) -> usize {
            let shift = set & VICTIM_MASK_SHIFT_MASK;
            let bit = 1_u64 << shift;
            let victim = ((self.victim_bits >> shift) & 1) as usize;
            self.victim_bits ^= bit;
            victim
        }

        #[inline]
        pub fn get_with_in_epoch<R, F, P>(
            &self,
            epoch: u64,
            hash: u64,
            mut key_eq: F,
            f: P,
        ) -> Option<R>
        where
            F: FnMut(&K) -> bool,
            P: FnOnce(&V) -> R,
        {
            if SLOTS == 1 {
                if self.tags[0].matches(epoch, hash) {
                    if let Some(entry) = self.entries[0].as_ref() {
                        if key_eq(&entry.key) {
                            return Some(f(&entry.value));
                        }
                    }
                }
                return None;
            }
            let base = Self::set_index(hash) * 2;
            if self.tags[base].matches(epoch, hash) {
                if let Some(entry) = self.entries[base].as_ref() {
                    if key_eq(&entry.key) {
                        return Some(f(&entry.value));
                    }
                }
            }
            if self.tags[base + 1].matches(epoch, hash) {
                if let Some(entry) = self.entries[base + 1].as_ref() {
                    if key_eq(&entry.key) {
                        return Some(f(&entry.value));
                    }
                }
            }
            None
        }

        #[inline]
        pub fn insert_in_epoch(&mut self, epoch: u64, hash: u64, key: K, value: V) {
            if epoch != 0 && self.last_epoch != epoch {
                for i in 0..SLOTS {
                    if self.tags[i].epoch != epoch && self.entries[i].is_some() {
                        self.entries[i] = None;
                        self.tags[i] = L1Tag::EMPTY;
                    }
                }
                self.last_epoch = epoch;
            } else if epoch == 0 {
                self.last_epoch = 0;
            }
            let tag = L1Tag { epoch, hash };
            let entry = Some(L1Entry { key, value });
            if SLOTS == 1 {
                self.tags[0] = tag;
                self.entries[0] = entry;
                return;
            }
            let set = Self::set_index(hash);
            let base = set * 2;
            if self.tags[base].matches(epoch, hash) && self.entries[base].is_some() {
                self.tags[base] = tag;
                self.entries[base] = entry;
                self.set_next_victim(set, 1);
                return;
            }
            if self.tags[base + 1].matches(epoch, hash) && self.entries[base + 1].is_some() {
                self.tags[base + 1] = tag;
                self.entries[base + 1] = entry;
                self.set_next_victim(set, 0);
                return;
            }
            if self.entries[base].is_none() || self.tags[base].epoch != epoch {
                self.tags[base] = tag;
                self.entries[base] = entry;
                self.set_next_victim(set, 1);
                return;
            }
            if self.entries[base + 1].is_none() || self.tags[base + 1].epoch != epoch {
                self.tags[base + 1] = tag;
                self.entries[base + 1] = entry;
                self.set_next_victim(set, 0);
                return;
            }
            let victim = self.take_and_flip_victim(set);
            self.tags[base + victim] = tag;
            self.entries[base + victim] = entry;
        }

        pub fn clear(&mut self) {
            for i in 0..SLOTS {
                self.entries[i] = None;
                self.tags[i] = L1Tag::EMPTY;
            }
            self.victim_bits = 0;
            self.last_epoch = 0;
        }
    }

    struct RingEntry<K, V> {
        hash: u64,
        key: K,
        value: V,
        weight: usize,
        next_in_bucket: usize,
        referenced: AtomicBool,
    }

    struct Shard<K, V> {
        buckets: HashMap<u64, usize>,
        ring: Vec<Option<RingEntry<K, V>>>,
        free_slots: Vec<usize>,
        clock_hand: usize,
        entries: usize,
        resident_bytes: usize,
        inflight: HashMap<K, Arc<InFlight<V>>>,
        hits: AtomicU64,
        misses: u64,
        coalesced_hits: AtomicU64,
        evictions: u64,
    }

    impl<K, V> Default for Shard<K, V> {
        fn default() -> Self {
            Self {
                buckets: HashMap::new(),
                ring: Vec::new(),
                free_slots: Vec::new(),
                clock_hand: 0,
                entries: 0,
                resident_bytes: 0,
                inflight: HashMap::new(),
                hits: AtomicU64::new(0),
                misses: 0,
                coalesced_hits: AtomicU64::new(0),
                evictions: 0,
            }
        }
    }

    impl<K, V> Shard<K, V> {
        #[inline]
        fn lookup_ref_by<Q>(&self, hash: u64, mut key_eq: Q) -> Option<&V>
        where
            Q: FnMut(&K) -> bool,
        {
            let mut cur = *self.buckets.get(&hash)?;
            while cur != NO_SLOT {
                let entry = self.ring[cur].as_ref()?;
                if key_eq(&entry.key) {
                    if !entry.referenced.load(Ordering::Relaxed) {
                        entry.referenced.store(true, Ordering::Relaxed);
                    }
                    return Some(&entry.value);
                }
                cur = entry.next_in_bucket;
            }
            None
        }

        fn unlink_from_bucket(&mut self, hash: u64, target_idx: usize, next_idx: usize) {
            let Some(&head) = self.buckets.get(&hash) else {
                return;
            };
            if head == target_idx {
                if next_idx == NO_SLOT {
                    let _removed = self.buckets.remove(&hash);
                } else {
                    self.buckets.insert(hash, next_idx);
                }
                return;
            }
            let mut prev = head;
            while prev != NO_SLOT {
                let Some(entry) = self.ring[prev].as_mut() else {
                    break;
                };
                if entry.next_in_bucket == target_idx {
                    entry.next_in_bucket = next_idx;
                    return;
                }
                prev = entry.next_in_bucket;
            }
        }
    }

    enum InFlightState<V> {
        Running,
        Ready(V),
        Failed,
    }

    struct InFlight<V> {
        state: Mutex<InFlightState<V>>,
        cvar: Condvar,
    }

    struct InFlightFinishGuard<'a, K: Eq + Hash, V> {
        shard_lock: &'a RwLock<Shard<K, V>>,
        key: Option<K>,
        cell: Option<Arc<InFlight<V>>>,
    }

    impl<K: Eq + Hash, V> Drop for InFlightFinishGuard<'_, K, V> {
        fn drop(&mut self) {
            if let (Some(key), Some(inflight)) = (self.key.take(), self.cell.take()) {
                {
                    let mut s = self.shard_lock.write();
                    if s.inflight.get(&key).is_some_and(|cur| Arc::ptr_eq(cur, &inflight)) {
                        let _removed = s.inflight.remove(&key);
                    }
                }
                let mut st = inflight.state.lock();
                if matches!(*st, InFlightState::Running) {
                    *st = InFlightState::Failed;
                }
                drop(st);
                inflight.cvar.notify_all();
            }
        }
    }

    /// Sharded singleflight L2 cache with per-shard entry and byte budgets.
    pub struct CompileCache<K, V, const SHARDS: usize = 16> {
        shards: Box<[RwLock<Shard<K, V>>]>,
        max_entries_per_shard: usize,
        max_bytes_per_shard: usize,
        epoch: AtomicU64,
        total_entries: AtomicUsize,
        total_bytes: AtomicUsize,
    }

    impl<K: Eq + Hash + Clone, V: Clone, const SHARDS: usize> CompileCache<K, V, SHARDS> {
        #[must_use]
        pub fn with_byte_budget(max_entries_per_shard: usize, max_bytes_per_shard: usize) -> Self {
            const {
                assert!(SHARDS > 0 && SHARDS.is_power_of_two(), "SHARDS must be a power of two");
            }
            let shards = (0..SHARDS).map(|_| RwLock::new(Shard::default())).collect();
            Self {
                shards,
                max_entries_per_shard: max_entries_per_shard.max(1),
                max_bytes_per_shard: max_bytes_per_shard.max(1),
                epoch: AtomicU64::new(INITIAL_EPOCH),
                total_entries: AtomicUsize::new(0),
                total_bytes: AtomicUsize::new(0),
            }
        }

        #[inline]
        #[must_use]
        pub fn epoch(&self) -> u64 {
            self.epoch.load(Ordering::Acquire)
        }

        #[inline]
        #[must_use]
        pub fn len(&self) -> usize {
            self.total_entries.load(Ordering::Relaxed)
        }

        #[inline]
        #[must_use]
        pub fn resident_bytes(&self) -> usize {
            self.total_bytes.load(Ordering::Relaxed)
        }

        #[inline]
        fn shard_idx(hash: u64) -> usize {
            ((hash ^ (hash >> 32) ^ (hash >> 16)) as usize) & (SHARDS - 1)
        }

        pub fn stats(&self) -> CacheStats {
            let mut out = CacheStats::default();
            for lock in &*self.shards {
                let s = lock.read();
                out.hits = out.hits.saturating_add(s.hits.load(Ordering::Relaxed));
                out.misses = out.misses.saturating_add(s.misses);
                out.coalesced_hits =
                    out.coalesced_hits.saturating_add(s.coalesced_hits.load(Ordering::Relaxed));
                out.evictions = out.evictions.saturating_add(s.evictions);
                out.entries = out.entries.saturating_add(s.entries);
                out.resident_bytes = out.resident_bytes.saturating_add(s.resident_bytes);
            }
            out
        }

        pub fn clear(&self) {
            self.epoch.fetch_add(1, Ordering::AcqRel);
            for lock in &*self.shards {
                let mut s = lock.write();
                let removed_entries = s.entries;
                let removed_bytes = s.resident_bytes;
                s.buckets.clear();
                s.ring.clear();
                s.free_slots.clear();
                s.clock_hand = 0;
                s.entries = 0;
                s.resident_bytes = 0;
                self.total_entries.fetch_sub(removed_entries, Ordering::Relaxed);
                self.total_bytes.fetch_sub(removed_bytes, Ordering::Relaxed);
            }
        }

        fn evict_until_fits(&self, s: &mut Shard<K, V>, incoming_weight: usize) {
            while s.entries > 0
                && (s.entries >= self.max_entries_per_shard
                    || s.resident_bytes.saturating_add(incoming_weight) > self.max_bytes_per_shard)
            {
                let ring_len = s.ring.len();
                if ring_len == 0 {
                    break;
                }
                let idx = s.clock_hand % ring_len;
                s.clock_hand = (idx + 1) % ring_len;
                let second_chance = s.ring[idx]
                    .as_ref()
                    .is_some_and(|entry| entry.referenced.swap(false, Ordering::Relaxed));
                if second_chance {
                    continue;
                }
                if let Some(evicted) = s.ring[idx].take() {
                    s.unlink_from_bucket(evicted.hash, idx, evicted.next_in_bucket);
                    s.free_slots.push(idx);
                    s.entries = s.entries.saturating_sub(1);
                    s.resident_bytes = s.resident_bytes.saturating_sub(evicted.weight);
                    s.evictions = s.evictions.saturating_add(1);
                    self.total_entries.fetch_sub(1, Ordering::Relaxed);
                    self.total_bytes.fetch_sub(evicted.weight, Ordering::Relaxed);
                }
            }
        }

        fn commit_leader_outcome<E>(
            &self,
            shard_lock: &RwLock<Shard<K, V>>,
            hash: u64,
            key: K,
            leader_cell: &InFlight<V>,
            res: Result<(V, usize), E>,
        ) -> Result<V, E> {
            match res {
                Ok((val, weight)) => {
                    {
                        let mut s = shard_lock.write();
                        let _removed = s.inflight.remove(&key);
                        if weight <= self.max_bytes_per_shard {
                            self.evict_until_fits(&mut s, weight);
                            let prev_head = s.buckets.get(&hash).copied().unwrap_or(NO_SLOT);
                            let entry = Some(RingEntry {
                                hash,
                                key,
                                value: val.clone(),
                                weight,
                                next_in_bucket: prev_head,
                                referenced: AtomicBool::new(false),
                            });
                            let slot = if let Some(free) = s.free_slots.pop() {
                                s.ring[free] = entry;
                                free
                            } else {
                                let idx = s.ring.len();
                                s.ring.push(entry);
                                idx
                            };
                            s.buckets.insert(hash, slot);
                            s.entries += 1;
                            s.resident_bytes = s.resident_bytes.saturating_add(weight);
                            self.total_entries.fetch_add(1, Ordering::Relaxed);
                            self.total_bytes.fetch_add(weight, Ordering::Relaxed);
                        }
                    }
                    let mut st = leader_cell.state.lock();
                    *st = InFlightState::Ready(val.clone());
                    drop(st);
                    leader_cell.cvar.notify_all();
                    Ok(val)
                }
                Err(err) => {
                    {
                        let mut s = shard_lock.write();
                        let _removed = s.inflight.remove(&key);
                    }
                    let mut st = leader_cell.state.lock();
                    *st = InFlightState::Failed;
                    drop(st);
                    leader_cell.cvar.notify_all();
                    Err(err)
                }
            }
        }

        pub fn get_or_try_compile_weighted_by<E, Q, M, W, F>(
            &self,
            hash: u64,
            key_eq: Q,
            make_key: M,
            weight_fn: W,
            compile: F,
        ) -> Result<V, E>
        where
            Q: FnMut(&K) -> bool,
            M: FnOnce() -> K,
            W: Fn(&V) -> usize,
            F: FnMut() -> Result<V, E>,
        {
            let shard_lock = &self.shards[Self::shard_idx(hash)];
            {
                let s = shard_lock.read();
                if let Some(val_ref) = s.lookup_ref_by(hash, key_eq) {
                    let cached = val_ref.clone();
                    s.hits.fetch_add(1, Ordering::Relaxed);
                    return Ok(cached);
                }
            }
            self.compile_on_miss_weighted(shard_lock, hash, make_key(), weight_fn, compile)
        }

        #[cfg(test)]
        pub fn get_or_try_compile_weighted<E, W, F>(
            &self,
            hash: u64,
            key: K,
            weight_fn: W,
            compile: F,
        ) -> Result<V, E>
        where
            W: Fn(&V) -> usize,
            F: FnMut() -> Result<V, E>,
        {
            let shard_lock = &self.shards[Self::shard_idx(hash)];
            {
                let s = shard_lock.read();
                if let Some(val_ref) = s.lookup_ref_by(hash, |k| k == &key) {
                    let cached = val_ref.clone();
                    s.hits.fetch_add(1, Ordering::Relaxed);
                    return Ok(cached);
                }
            }
            self.compile_on_miss_weighted(shard_lock, hash, key, weight_fn, compile)
        }

        fn compile_on_miss_weighted<E, W, F>(
            &self,
            shard_lock: &RwLock<Shard<K, V>>,
            hash: u64,
            key: K,
            weight_fn: W,
            mut compile: F,
        ) -> Result<V, E>
        where
            W: Fn(&V) -> usize,
            F: FnMut() -> Result<V, E>,
        {
            loop {
                let waiter_or_leader = {
                    let mut s = shard_lock.write();
                    if let Some(val_ref) = s.lookup_ref_by(hash, |k| k == &key) {
                        let cached = val_ref.clone();
                        s.hits.fetch_add(1, Ordering::Relaxed);
                        return Ok(cached);
                    }
                    if let Some(existing) = s.inflight.get(&key) {
                        Err(Arc::clone(existing))
                    } else {
                        s.misses = s.misses.saturating_add(1);
                        let cell = Arc::new(InFlight {
                            state: Mutex::new(InFlightState::Running),
                            cvar: Condvar::new(),
                        });
                        s.inflight.insert(key.clone(), Arc::clone(&cell));
                        Ok(cell)
                    }
                };
                match waiter_or_leader {
                    Ok(leader_cell) => {
                        let mut guard = InFlightFinishGuard {
                            shard_lock,
                            key: Some(key.clone()),
                            cell: Some(Arc::clone(&leader_cell)),
                        };
                        let res = compile().map(|v| {
                            let w = weight_fn(&v);
                            (v, w)
                        });
                        guard.key = None;
                        guard.cell = None;
                        return self.commit_leader_outcome(
                            shard_lock,
                            hash,
                            key,
                            &leader_cell,
                            res,
                        );
                    }
                    Err(wait_cell) => {
                        let ready_val = {
                            let mut st = wait_cell.state.lock();
                            while matches!(*st, InFlightState::Running) {
                                wait_cell.cvar.wait(&mut st);
                            }
                            if let InFlightState::Ready(ref v) = *st {
                                Some(v.clone())
                            } else {
                                None
                            }
                        };
                        if let Some(v) = ready_val {
                            shard_lock.read().coalesced_hits.fetch_add(1, Ordering::Relaxed);
                            return Ok(v);
                        }
                    }
                }
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use std::panic::{catch_unwind, AssertUnwindSafe};

        use super::CompileCache;

        #[test]
        fn caught_panic_in_compile_clears_inflight_and_allows_retry_without_livelock() {
            let cache: CompileCache<&'static str, u64, 4> = CompileCache::with_byte_budget(4, 1024);
            let panicked = catch_unwind(AssertUnwindSafe(|| {
                cache.get_or_try_compile_weighted::<&'static str, _, _>(
                    0x1234,
                    "same_key",
                    |_| 8,
                    || panic!("simulated compile panic"),
                )
            }));
            assert!(panicked.is_err());

            let recovered = cache
                .get_or_try_compile_weighted::<&'static str, _, _>(
                    0x1234,
                    "same_key",
                    |_| 8,
                    || Ok(42),
                )
                .expect("retry after caught panic must succeed immediately");
            assert_eq!(recovered, 42);
        }

        #[test]
        fn read_hits_set_referenced_bit_for_second_chance_clock_eviction() {
            let cache: CompileCache<u64, u64, 1> = CompileCache::with_byte_budget(2, 1024);
            assert_eq!(
                cache.get_or_try_compile_weighted::<(), _, _>(1, 1, |_| 8, || Ok(10)),
                Ok(10)
            );
            assert_eq!(
                cache.get_or_try_compile_weighted::<(), _, _>(2, 2, |_| 8, || Ok(20)),
                Ok(20)
            );
            // Insert 3rd key: clears referenced bits on 1 & 2, then evicts slot 0 (key 1).
            assert_eq!(
                cache.get_or_try_compile_weighted::<(), _, _>(3, 3, |_| 8, || Ok(30)),
                Ok(30)
            );
            // Read-hit key 2 so its `referenced` AtomicBool becomes true again!
            assert_eq!(
                cache.get_or_try_compile_weighted::<(), _, _>(2, 2, |_| 8, || Ok(999)),
                Ok(20)
            );
            // Insert 4th key: hand starts at slot 1 (key 2, referenced=true -> second chance!), so slot 0 (key 3) is evicted after wrap.
            assert_eq!(
                cache.get_or_try_compile_weighted::<(), _, _>(4, 4, |_| 8, || Ok(40)),
                Ok(40)
            );
            // Key 2 must still be resident (`20`, not recompiled to `888`).
            assert_eq!(
                cache.get_or_try_compile_weighted::<(), _, _>(2, 2, |_| 8, || Ok(888)),
                Ok(20)
            );
        }
    }
}
