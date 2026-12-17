//! Sharded singleflight L2 compile cache ([`CompileCache`]) and 2-way set-associative thread-local
//! L1 cache ([`DirectMappedCache`]) for JIT frontends.
//!
//! Pairs a lock-free per-thread L1 table (with $O(1)$ per-slot invalidation epochs via
//! [`DirectMappedCache::get_in_epoch`]) with a cache-line-padded 16-shard thread-safe L2 cache
//! using `RwLock` shared-read fast paths, singleflight coalescing of concurrent compilation
//! misses, unwind/error recovery, and strict per-shard entry and byte budgets via an $O(1)$
//! slot-indexed circular second-chance CLOCK ring.

use core::any::Any;
#[cfg(feature = "std")]
use core::hash::BuildHasher;
use core::hash::Hash;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use rust_alloc::boxed::Box;
use rust_alloc::sync::Arc;
use rust_alloc::vec::Vec;

use crate::sync::{cit_warn, Condvar, HashMap, Mutex, RwLock};

mod dynamic_l1;
mod singleflight;
mod support;

pub use self::dynamic_l1::DynamicL1Cache;
#[cfg(test)]
use self::support::LeaderFault;
pub(crate) use self::support::U64MixBuildHasher;
use self::support::{atomic_saturating_add, atomic_saturating_sub, EvictionHook, FMIX_C1};
pub use crate::direct_mapped::DirectMappedCache;
use crate::qsbr::current_thread_tag;

const NO_SLOT: usize = usize::MAX;
const INITIAL_EPOCH: u64 = 1;
const HIT_STRIPES: usize = 16;

#[repr(align(64))]
#[derive(Debug, Default)]
struct AlignedCounter(AtomicU64);

/// Aggregate lookup, singleflight coalescing, eviction, and memory counters for a [`CompileCache`].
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

#[derive(Debug)]
enum InFlightState<V> {
    Running,
    Ready(V),
    Failed,
    FailedShared(Arc<dyn Any + Send + Sync>),
}

#[derive(Debug)]
struct InFlight<V> {
    state: Mutex<InFlightState<V>>,
    cvar: Condvar,
}

impl<V> InFlight<V> {
    fn new() -> Self {
        Self { state: Mutex::new(InFlightState::Running), cvar: Condvar::new() }
    }
}

#[derive(Debug)]
struct RingSlot<K, V> {
    hash: u64,
    key: K,
    value: V,
    weight_bytes: usize,
    next_in_bucket: usize,
    referenced: AtomicBool,
}

#[derive(Debug)]
struct InFlightTable<K, V>(HashMap<K, Arc<InFlight<V>>, U64MixBuildHasher>);

#[derive(Debug)]
struct CacheShard<K, V> {
    buckets: HashMap<u64, usize, U64MixBuildHasher>,
    ring: Vec<Option<RingSlot<K, V>>>,
    free_slots: Vec<usize>,
    entry_count: usize,
    clock_hand: usize,
    resident_bytes: usize,
    inflight: Option<Box<InFlightTable<K, V>>>,
    misses: u64,
    evictions: u64,
}

/// Cache-line-aligned wrapper around a single shard read/write lock and lock-free coalesced-hit
/// counter to prevent cross-shard MESI false sharing and waiter re-locking on wakeup.
#[repr(align(64))]
#[derive(Debug)]
struct AlignedShard<K, V>(RwLock<CacheShard<K, V>>, AtomicU64);

struct ShardBoundLimits<'a> {
    max_entries: usize,
    max_bytes: usize,
    total_entries: &'a AtomicUsize,
    total_bytes: &'a AtomicUsize,
}

struct CompileMissArgs<K, W, F, P, D> {
    hash: u64,
    key: K,
    weight_fn: W,
    compile: F,
    project: P,
    retire: D,
}

impl<K: Eq + Hash + Clone, V: Clone> CacheShard<K, V> {
    fn new(seed: u64) -> Self {
        let hasher = U64MixBuildHasher { seed };
        Self {
            buckets: HashMap::with_hasher(hasher),
            ring: Vec::new(),
            free_slots: Vec::new(),
            entry_count: 0,
            clock_hand: 0,
            resident_bytes: 0,
            inflight: None,
            misses: 0,
            evictions: 0,
        }
    }

    #[inline]
    fn has_inflight(&self, key: &K) -> bool {
        self.inflight.as_ref().is_some_and(|tbl| !tbl.0.is_empty() && tbl.0.contains_key(key))
    }

    #[inline]
    fn get_inflight(&self, key: &K) -> Option<&Arc<InFlight<V>>> {
        self.inflight.as_ref().filter(|tbl| !tbl.0.is_empty()).and_then(|tbl| tbl.0.get(key))
    }

    fn insert_inflight(&mut self, key: K, slot: Arc<InFlight<V>>) {
        let seed = self.buckets.hasher().seed;
        self.inflight
            .get_or_insert_with(|| {
                Box::new(InFlightTable(HashMap::with_hasher(U64MixBuildHasher { seed })))
            })
            .0
            .insert(key, slot);
    }

    fn remove_inflight(&mut self, key: &K) -> bool {
        self.inflight.as_mut().is_some_and(|tbl| tbl.0.remove(key).is_some())
    }

    #[inline]
    fn find_slot(&self, hash: u64, key: &K) -> Option<usize> {
        let mut cur = *self.buckets.get(&hash)?;
        while cur != NO_SLOT {
            let slot = self.ring[cur].as_ref()?;
            if slot.key == *key {
                return Some(cur);
            }
            cur = slot.next_in_bucket;
        }
        None
    }

    fn unlink_from_bucket(&mut self, hash: u64, target_idx: usize, next_idx: usize) {
        let Some(&head) = self.buckets.get(&hash) else {
            return;
        };
        if head == target_idx {
            if next_idx == NO_SLOT {
                let removed_head = self.buckets.remove(&hash);
                debug_assert_eq!(removed_head, Some(target_idx));
            } else {
                self.buckets.insert(hash, next_idx);
            }
            return;
        }
        let mut prev = head;
        while prev != NO_SLOT {
            let Some(slot) = self.ring[prev].as_mut() else {
                break;
            };
            if slot.next_in_bucket == target_idx {
                slot.next_in_bucket = next_idx;
                return;
            }
            prev = slot.next_in_bucket;
        }
    }

    fn take_slot(&mut self, idx: usize, limits: &ShardBoundLimits<'_>) -> Option<RingSlot<K, V>> {
        let removed = self.ring[idx].take()?;
        self.unlink_from_bucket(removed.hash, idx, removed.next_in_bucket);
        self.free_slots.push(idx);
        self.entry_count = self.entry_count.saturating_sub(1);
        self.resident_bytes = self.resident_bytes.saturating_sub(removed.weight_bytes);
        limits.total_entries.fetch_sub(1, Ordering::Relaxed);
        atomic_saturating_sub(limits.total_bytes, removed.weight_bytes);
        Some(removed)
    }

    /// Concurrent zero-clone shared-read lookup under `RwLock::read()` using a caller-supplied key
    /// predicate (avoiding owned `K` construction on hits and indexing `self.ring` once).
    ///
    /// Uses test-and-test-and-set on `slot.referenced` and keeps hit accounting outside
    /// `CacheShard` so hot repeated hits never dirty the shard's cache line across reader cores.
    #[inline]
    fn lookup_shared_ref_by<Q>(&self, hash: u64, mut key_eq: Q) -> Option<&V>
    where
        Q: FnMut(&K) -> bool,
    {
        let mut cur = *self.buckets.get(&hash)?;
        while cur != NO_SLOT {
            let slot = self.ring[cur].as_ref()?;
            if key_eq(&slot.key) {
                if !slot.referenced.load(Ordering::Relaxed) {
                    slot.referenced.store(true, Ordering::Relaxed);
                }
                return Some(&slot.value);
            }
            cur = slot.next_in_bucket;
        }
        None
    }

    /// Concurrent zero-clone shared-read lookup under `RwLock::read()`.
    #[inline]
    fn lookup_shared_ref(&self, hash: u64, key: &K) -> Option<&V> {
        self.lookup_shared_ref_by(hash, |k| k == key)
    }

    fn evict_one_clock_victim(
        &mut self,
        preserve_idx: Option<usize>,
        limits: &ShardBoundLimits<'_>,
        evicted: &mut Vec<(K, V)>,
    ) -> bool {
        let ring_len = self.ring.len();
        if ring_len == 0 || self.entry_count == 0 {
            return false;
        }
        let max_scans = ring_len.saturating_mul(2).max(1);
        for _ in 0..max_scans {
            if self.clock_hand >= ring_len {
                self.clock_hand = 0;
            }
            let idx = self.clock_hand;
            self.clock_hand += 1;
            if preserve_idx == Some(idx) {
                continue;
            }
            let Some(slot) = self.ring[idx].as_mut() else {
                continue;
            };
            let referenced = slot.referenced.get_mut();
            if *referenced {
                *referenced = false;
                continue;
            }
            if let Some(removed) = self.take_slot(idx, limits) {
                self.evictions = self.evictions.saturating_add(1);
                evicted.push((removed.key, removed.value));
                return true;
            }
        }
        false
    }

    /// Inserts or replaces `(hash, key, value)` while collecting any replaced or evicted
    /// `(key, value)` pairs into `evicted` so their retirement or `Drop` runs strictly outside
    /// the shard lock.
    ///
    /// Returns `true` if an existing resident entry for `key` was replaced.
    fn insert_bounded(
        &mut self,
        hash: u64,
        key: K,
        value: V,
        weight_bytes: usize,
        limits: &ShardBoundLimits<'_>,
        evicted: &mut Vec<(K, V)>,
    ) -> bool {
        if let Some(existing_idx) = self.find_slot(hash, &key) {
            if let Some(existing) = self.ring[existing_idx].as_mut() {
                let old_weight = existing.weight_bytes;
                self.resident_bytes =
                    self.resident_bytes.saturating_sub(old_weight).saturating_add(weight_bytes);
                if weight_bytes >= old_weight {
                    atomic_saturating_add(limits.total_bytes, weight_bytes - old_weight);
                } else {
                    atomic_saturating_sub(limits.total_bytes, old_weight - weight_bytes);
                }
                let old_value = core::mem::replace(&mut existing.value, value);
                evicted.push((existing.key.clone(), old_value));
                existing.weight_bytes = weight_bytes;
                *existing.referenced.get_mut() = true;
            }
            while self.entry_count > 1 && self.resident_bytes > limits.max_bytes {
                if !self.evict_one_clock_victim(Some(existing_idx), limits, evicted) {
                    break;
                }
            }
            return true;
        }
        while self.entry_count > 0
            && (self.entry_count >= limits.max_entries
                || self.resident_bytes.saturating_add(weight_bytes) > limits.max_bytes)
        {
            if !self.evict_one_clock_victim(None, limits, evicted) {
                break;
            }
        }
        let prev_head = self.buckets.get(&hash).copied().unwrap_or(NO_SLOT);
        // Scan-resistant insertion: new entries start unreferenced (`false`) and gain
        // second-chance residency on their first cache hit.
        let new_slot = Some(RingSlot {
            hash,
            key,
            value,
            weight_bytes,
            next_in_bucket: prev_head,
            referenced: AtomicBool::new(false),
        });
        let slot_idx = if let Some(reused) = self.free_slots.pop() {
            self.ring[reused] = new_slot;
            reused
        } else {
            let idx = self.ring.len();
            self.ring.push(new_slot);
            idx
        };
        self.buckets.insert(hash, slot_idx);
        self.entry_count += 1;
        self.resident_bytes = self.resident_bytes.saturating_add(weight_bytes);
        limits.total_entries.fetch_add(1, Ordering::Relaxed);
        atomic_saturating_add(limits.total_bytes, weight_bytes);
        false
    }
}

/// Panic- and error-safe RAII guard ensuring an in-flight compilation slot always notifies waiters
/// and removes itself from its shard even if the compile closure returns `Err` or unwinds.
struct InFlightLeaderGuard<'a, K: Eq + Hash + Clone, V: Clone> {
    shard_lock: &'a RwLock<CacheShard<K, V>>,
    invalidation_epoch: &'a AtomicU64,
    l1_epoch: &'a AlignedCounter,
    start_epoch: u64,
    hash: u64,
    key: Option<K>,
    slot: Arc<InFlight<V>>,
}

impl<K: Eq + Hash + Clone, V: Clone> InFlightLeaderGuard<'_, K, V> {
    fn complete_ok(
        mut self,
        value: V,
        weight_bytes: usize,
        limits: &ShardBoundLimits<'_>,
    ) -> Vec<(K, V)> {
        let mut evicted = Vec::new();
        if let Some(key) = self.key.take() {
            let mut shard = self.shard_lock.write();
            shard.remove_inflight(&key);
            if self.invalidation_epoch.load(Ordering::Acquire) == self.start_epoch {
                let replaced = shard.insert_bounded(
                    self.hash,
                    key,
                    value.clone(),
                    weight_bytes,
                    limits,
                    &mut evicted,
                );
                if replaced {
                    self.invalidation_epoch.fetch_add(1, Ordering::AcqRel);
                    self.l1_epoch.0.fetch_add(1, Ordering::AcqRel);
                } else if !evicted.is_empty() {
                    self.l1_epoch.0.fetch_add(1, Ordering::AcqRel);
                }
            }
        }
        // Wake singleflight waiters before retiring/dropping `evicted` off-lock so a blocking or
        // panicking retirement callback can never strand waiting threads.
        let mut st = self.slot.state.lock();
        *st = InFlightState::Ready(value);
        self.slot.cvar.notify_all();
        drop(st);
        evicted
    }

    fn complete_err(mut self, err: Arc<dyn Any + Send + Sync>) {
        if let Some(key) = self.key.take() {
            let mut shard = self.shard_lock.write();
            let removed = shard.remove_inflight(&key);
            debug_assert!(removed, "in-flight leader entry missing on shared error");
        }
        let mut st = self.slot.state.lock();
        *st = InFlightState::FailedShared(err);
        self.slot.cvar.notify_all();
    }
}

impl<K: Eq + Hash + Clone, V: Clone> Drop for InFlightLeaderGuard<'_, K, V> {
    fn drop(&mut self) {
        if let Some(key) = self.key.take() {
            {
                let mut shard = self.shard_lock.write();
                let removed = shard.remove_inflight(&key);
                debug_assert!(removed, "in-flight leader entry missing on abort");
            }
            let mut st = self.slot.state.lock();
            *st = InFlightState::Failed;
            self.slot.cvar.notify_all();
        }
    }
}

/// Thread-safe sharded singleflight compile cache with concurrent `RwLock` read hits and bounded
/// second-chance clock eviction.
///
/// `SHARDS` must be a non-zero power of two (default `16`). Callers pass a precomputed `u64`
/// digest (for example the first 8 bytes of a BLAKE3 hash or `RandomState::hash_one`) alongside
/// the exact key `K`; both shard selection and intra-shard bucket lookup reuse `hash` directly
/// while checking full `K == K` equality so collisions are handled soundly with zero re-hashing.
#[derive(Debug)]
pub struct CompileCache<K, V, const SHARDS: usize = 16> {
    shards: [AlignedShard<K, V>; SHARDS],
    hit_stripes: [AlignedCounter; HIT_STRIPES],
    /// Read-mostly combined L1 coherence epoch isolated on its own 64-byte cache line away from
    /// frequently mutated residency counters (`total_entries`/`total_bytes`).
    l1_epoch: AlignedCounter,
    max_entries_per_shard: usize,
    max_bytes_per_shard: usize,
    total_entries: AtomicUsize,
    total_bytes: AtomicUsize,
    invalidation_epoch: AtomicU64,
    eviction_hook: EvictionHook<K, V>,
    #[cfg(test)]
    leader_fault: Mutex<Option<LeaderFault>>,
}

impl<K: Eq + Hash + Clone, V: Clone, const SHARDS: usize> CompileCache<K, V, SHARDS> {
    /// Creates a new [`CompileCache`] allowing up to `max_entries_per_shard` (clamped to `>= 1`)
    /// resident entries in each of the `SHARDS` shards without an explicit byte budget.
    #[must_use]
    pub fn new(max_entries_per_shard: usize) -> Self {
        Self::with_byte_budget(max_entries_per_shard, usize::MAX)
    }

    /// Creates a new [`CompileCache`] bounding each shard by both `max_entries_per_shard`
    /// (`>= 1`) and `max_bytes_per_shard` (`>= 1`).
    #[must_use]
    pub fn with_byte_budget(max_entries_per_shard: usize, max_bytes_per_shard: usize) -> Self {
        const {
            assert!(SHARDS > 0 && SHARDS.is_power_of_two(), "SHARDS must be a power of two");
        }
        #[cfg(feature = "std")]
        let base_seed = std::collections::hash_map::RandomState::new().hash_one(0xC170_CAFE_u64);
        #[cfg(not(feature = "std"))]
        let base_seed = {
            static SEED_CTR: AtomicU64 = AtomicU64::new(0x9E37_79B9_7F4A_7C15);
            let n = SEED_CTR.fetch_add(1, Ordering::Relaxed);
            let t = crate::platform::monotonic_nanos();
            let tid = crate::platform::current_thread_tag();
            let mut z = n ^ t.rotate_left(17) ^ tid.rotate_left(33) ^ 0xC170_CAFE_u64;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        Self {
            shards: core::array::from_fn(|i| {
                let seed = base_seed ^ (i as u64).wrapping_mul(FMIX_C1);
                AlignedShard(RwLock::new(CacheShard::new(seed)), AtomicU64::new(0))
            }),
            hit_stripes: core::array::from_fn(|_| AlignedCounter::default()),
            l1_epoch: AlignedCounter(AtomicU64::new(INITIAL_EPOCH)),
            max_entries_per_shard: max_entries_per_shard.max(1),
            max_bytes_per_shard: max_bytes_per_shard.max(1),
            total_entries: AtomicUsize::new(0),
            total_bytes: AtomicUsize::new(0),
            invalidation_epoch: AtomicU64::new(INITIAL_EPOCH),
            eviction_hook: EvictionHook::new(),
            #[cfg(test)]
            leader_fault: Mutex::new(None),
        }
    }

    /// Registers a one-time off-lock retirement hook receiving non-empty batches of replaced,
    /// CLOCK-evicted, or [`clear`](Self::clear)-drained `(K, V)` entries whenever the caller did
    /// not explicitly claim ownership (`*_returning_evicted` / `get_or_try_compile_retiring`).
    /// Returns `true` if installed, or `false` if a hook was already set.
    pub fn set_eviction_hook<F>(&self, hook: F) -> bool
    where
        K: 'static,
        V: 'static,
        F: Fn(Vec<(K, V)>) + Send + Sync + 'static,
    {
        self.eviction_hook.set(hook)
    }

    /// Builder-style variant of [`Self::set_eviction_hook`].
    #[must_use]
    pub fn with_eviction_hook<F>(self, hook: F) -> Self
    where
        K: 'static,
        V: 'static,
        F: Fn(Vec<(K, V)>) + Send + Sync + 'static,
    {
        if !self.set_eviction_hook(hook) {
            cit_warn!("cit: CompileCache eviction hook was already installed");
        }
        self
    }

    #[inline]
    fn retire_or_drop(&self, evicted: Vec<(K, V)>) {
        self.eviction_hook.retire_or_drop(evicted);
    }

    #[inline]
    fn bump_invalidation_epoch(&self) {
        self.invalidation_epoch.fetch_add(1, Ordering::AcqRel);
        self.l1_epoch.0.fetch_add(1, Ordering::AcqRel);
    }

    #[inline]
    fn bump_l1_epoch(&self) {
        self.l1_epoch.0.fetch_add(1, Ordering::AcqRel);
    }

    #[inline]
    fn record_hit(&self) {
        let stripe = (current_thread_tag() as usize) & (HIT_STRIPES - 1);
        self.hit_stripes[stripe].0.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    fn limits(&self) -> ShardBoundLimits<'_> {
        ShardBoundLimits {
            max_entries: self.max_entries_per_shard,
            max_bytes: self.max_bytes_per_shard,
            total_entries: &self.total_entries,
            total_bytes: &self.total_bytes,
        }
    }

    #[inline]
    const fn shard_index(hash: u64) -> usize {
        let mixed = hash ^ (hash >> 32) ^ (hash >> 16);
        (mixed as usize) & (SHARDS - 1)
    }

    /// Returns the cache's monotonic invalidation/eviction epoch (starts at `1` and advances on
    /// every [`clear`](Self::clear), [`remove`](Self::remove), eviction, or overwrite via
    /// [`insert`](Self::insert) / [`insert_weighted`](Self::insert_weighted)).
    ///
    /// Pass this value to [`DirectMappedCache::get_in_epoch`] and
    /// [`DirectMappedCache::insert_in_epoch`] to keep thread-local L1 front caches automatically
    /// synchronized with global cache invalidations in $O(1)$ with a single `Acquire` load.
    #[inline]
    #[must_use]
    pub fn epoch(&self) -> u64 {
        self.l1_epoch.0.load(Ordering::Acquire)
    }

    /// Looks up an entry matching `key_eq` in the shard selected by `hash` under a shared read
    /// lock, invoking `project` on `&V` **without constructing an owned `K` or cloning `V`**.
    #[inline]
    #[must_use]
    pub fn get_with_by<R, Q, P>(&self, hash: u64, key_eq: Q, project: P) -> Option<R>
    where
        Q: FnMut(&K) -> bool,
        P: FnOnce(&V) -> R,
    {
        let out = {
            let shard = self.shards[Self::shard_index(hash)].0.read();
            let val_ref = shard.lookup_shared_ref_by(hash, key_eq)?;
            project(val_ref)
        };
        self.record_hit();
        Some(out)
    }

    /// Looks up an entry matching `key_eq` in the shard selected by `hash` under a shared read
    /// lock without requiring an owned `K` on cache hits.
    #[inline]
    #[must_use]
    pub fn get_by<Q>(&self, hash: u64, key_eq: Q) -> Option<V>
    where
        Q: FnMut(&K) -> bool,
    {
        self.get_with_by(hash, key_eq, V::clone)
    }

    /// Looks up `key` in the shard selected by `hash` under a shared read lock, invoking `project`
    /// on `&V` **without cloning `V`** and marking the slot recently referenced without dirtying
    /// the shard's cache line.
    #[inline]
    #[must_use]
    pub fn get_with<R, F>(&self, hash: u64, key: &K, project: F) -> Option<R>
    where
        F: FnOnce(&V) -> R,
    {
        self.get_with_by(hash, |k| k == key, project)
    }

    /// Returns `true` if `key` is currently resident in the shard selected by `hash` (zero
    /// `V::clone()` overhead).
    #[inline]
    #[must_use]
    pub fn contains_key(&self, hash: u64, key: &K) -> bool {
        self.shards[Self::shard_index(hash)].0.read().find_slot(hash, key).is_some()
    }

    /// Looks up `key` in the shard selected by `hash` under a shared read lock, marking it
    /// recently referenced on hit without serializing concurrent readers.
    #[inline]
    #[must_use]
    pub fn get(&self, hash: u64, key: &K) -> Option<V> {
        self.get_with(hash, key, V::clone)
    }

    /// Inserts or replaces `key` directly in the shard selected by `hash` with weight `0`.
    pub fn insert(&self, hash: u64, key: K, value: V) {
        self.insert_weighted(hash, key, value, 0);
    }

    /// Inserts or replaces `key` with an explicit resident byte footprint `weight_bytes`, routing
    /// any replaced or evicted entries through the registered eviction hook (if any) off-lock.
    pub fn insert_weighted(&self, hash: u64, key: K, value: V, weight_bytes: usize) {
        let evicted = self.insert_weighted_returning_evicted(hash, key, value, weight_bytes);
        self.retire_or_drop(evicted);
    }

    /// Inserts or replaces `key` with an explicit resident byte footprint `weight_bytes`,
    /// returning every replaced or CLOCK-evicted `(K, V)` entry **without** synchronously dropping
    /// them so callers can unchain live incoming branches and defer slot reclamation through
    /// [`QsbrDomain`](crate::QsbrDomain).
    #[must_use]
    pub fn insert_weighted_returning_evicted(
        &self,
        hash: u64,
        key: K,
        value: V,
        weight_bytes: usize,
    ) -> Vec<(K, V)> {
        let limits = self.limits();
        let mut evicted = Vec::new();
        {
            let mut shard = self.shards[Self::shard_index(hash)].0.write();
            let had_inflight = shard.has_inflight(&key);
            let replaced =
                shard.insert_bounded(hash, key, value, weight_bytes, &limits, &mut evicted);
            if replaced || had_inflight {
                self.bump_invalidation_epoch();
            } else if !evicted.is_empty() {
                self.bump_l1_epoch();
            }
        }
        evicted
    }

    /// Removes and returns the resident entry for `key` if present, advancing [`epoch`](Self::epoch)
    /// so paired thread-local L1 caches drop any stale copy and any in-flight compilation of `key`
    /// will not re-insert stale code.
    pub fn remove(&self, hash: u64, key: &K) -> Option<V> {
        let limits = self.limits();
        let removed = {
            let mut shard = self.shards[Self::shard_index(hash)].0.write();
            let removed = shard.find_slot(hash, key).and_then(|idx| shard.take_slot(idx, &limits));
            if removed.is_some() || shard.has_inflight(key) {
                self.bump_invalidation_epoch();
            }
            removed
        };
        removed.map(|slot| slot.value)
    }

    /// Removes all matching `(hash, key)` entries in a single write-lock pass per touched shard,
    /// advancing [`epoch`](Self::epoch) **at most once** across the entire batch (ideal for SMC
    /// 4 KiB page invalidations in binary translation without `N` redundant global L1 flushes).
    ///
    /// Returns every removed value off-lock so callers can unchain edges and defer reclamation
    /// through [`QsbrDomain`](crate::QsbrDomain).
    pub fn remove_batch(&self, keys: &[(u64, K)]) -> Vec<V> {
        if keys.is_empty() {
            return Vec::new();
        }
        let mut by_shard: [Vec<usize>; SHARDS] = core::array::from_fn(|_| Vec::new());
        for (pos, &(hash, _)) in keys.iter().enumerate() {
            by_shard[Self::shard_index(hash)].push(pos);
        }
        let limits = self.limits();
        let mut removed_slots = Vec::new();
        let mut touched_any = false;
        // Acquire touched shard write locks in strictly ascending `0..SHARDS` order (deadlock-free)
        // and hold them across the single `self.invalidation_epoch` increment so no in-flight
        // compilation leader on an earlier shard can finish and commit stale pre-SMC code before
        // `epoch` advances.
        let mut guards = Vec::with_capacity(SHARDS);
        for (shard_idx, positions) in by_shard.iter().enumerate() {
            if positions.is_empty() {
                continue;
            }
            let mut shard = self.shards[shard_idx].0.write();
            for &pos in positions {
                let (hash, ref key) = keys[pos];
                if let Some(slot_idx) = shard.find_slot(hash, key) {
                    if let Some(slot) = shard.take_slot(slot_idx, &limits) {
                        removed_slots.push(slot);
                        touched_any = true;
                    }
                } else if shard.has_inflight(key) {
                    touched_any = true;
                }
            }
            guards.push(shard);
        }
        if touched_any {
            self.bump_invalidation_epoch();
        }
        drop(guards);
        removed_slots.into_iter().map(|slot| slot.value).collect()
    }

    /// Returns a cached value for `key`, or compiles it once via `compile` while coalescing any
    /// concurrent callers requesting the same `key` onto a single compilation.
    ///
    /// # Errors
    /// Returns the error produced by `compile` when this caller acts as compilation leader.
    pub fn get_or_try_compile<E, F>(&self, hash: u64, key: K, compile: F) -> Result<V, E>
    where
        F: FnMut() -> Result<V, E>,
    {
        self.get_or_try_compile_weighted(hash, key, |_| 0, compile)
    }

    /// Borrowed-key variant of [`Self::get_or_try_compile`]: probes the shared read path via
    /// `key_eq` and invokes `make_key` only on a cache miss so hits never clone or allocate `K`.
    ///
    /// # Errors
    /// Returns the error produced by `compile` when this caller acts as compilation leader.
    pub fn get_or_try_compile_by<E, Q, M, F>(
        &self,
        hash: u64,
        key_eq: Q,
        make_key: M,
        compile: F,
    ) -> Result<V, E>
    where
        Q: FnMut(&K) -> bool,
        M: FnOnce() -> K,
        F: FnMut() -> Result<V, E>,
    {
        self.get_or_try_compile_weighted_by(hash, key_eq, make_key, |_| 0, compile)
    }

    /// Borrowed-key variant of [`Self::get_or_try_compile_weighted`]: probes the shared read path
    /// via `key_eq` and invokes `make_key` only on a cache miss.
    ///
    /// # Errors
    /// Returns the error produced by `compile` when this caller acts as compilation leader.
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
        W: FnMut(&V) -> usize,
        F: FnMut() -> Result<V, E>,
    {
        self.get_or_try_compile_with_by(hash, key_eq, make_key, weight_fn, compile, V::clone)
    }

    /// Borrowed-key zero-clone projection variant of [`Self::get_or_try_compile_with`]: probes the
    /// shared read path via `key_eq` and invokes `make_key` only on a cache miss.
    ///
    /// # Errors
    /// Returns the error produced by `compile` when this caller acts as compilation leader.
    pub fn get_or_try_compile_with_by<R, E, Q, M, W, F, P>(
        &self,
        hash: u64,
        key_eq: Q,
        make_key: M,
        weight_fn: W,
        compile: F,
        mut project: P,
    ) -> Result<R, E>
    where
        Q: FnMut(&K) -> bool,
        M: FnOnce() -> K,
        W: FnMut(&V) -> usize,
        F: FnMut() -> Result<V, E>,
        P: FnMut(&V) -> R,
    {
        let aligned = &self.shards[Self::shard_index(hash)];
        {
            let shard = aligned.0.read();
            if let Some(val_ref) = shard.lookup_shared_ref_by(hash, key_eq) {
                let projected = project(val_ref);
                drop(shard);
                self.record_hit();
                return Ok(projected);
            }
        }
        self.compile_on_miss(
            aligned,
            CompileMissArgs {
                hash,
                key: make_key(),
                weight_fn,
                compile,
                project,
                retire: |evicted| self.retire_or_drop(evicted),
            },
        )
    }

    /// Returns a cached value for `key`, or compiles it once via `compile` and records its
    /// resident byte footprint via `weight_fn(&compiled)` for byte-budgeted clock eviction.
    ///
    /// Takes a shared read lock on the hit fast path and upgrades to an exclusive write lock only
    /// on a cache miss (re-checking the map before claiming singleflight leadership).
    ///
    /// # Errors
    /// Returns the error produced by `compile` when this caller acts as compilation leader.
    pub fn get_or_try_compile_weighted<E, F, W>(
        &self,
        hash: u64,
        key: K,
        weight_fn: W,
        compile: F,
    ) -> Result<V, E>
    where
        F: FnMut() -> Result<V, E>,
        W: FnMut(&V) -> usize,
    {
        self.get_or_try_compile_with(hash, key, weight_fn, compile, V::clone)
    }

    /// Singleflight compilation variant handing any replaced or CLOCK-evicted `(K, V)` batch to
    /// `retire` **off-lock** (instead of dropping synchronously or invoking the cache-level hook),
    /// so callers can unchain live incoming edges and defer reclamation via
    /// [`QsbrDomain`](crate::QsbrDomain).
    ///
    /// # Errors
    /// Returns the error produced by `compile` when this caller acts as compilation leader.
    pub fn get_or_try_compile_retiring<E, F, W, D>(
        &self,
        hash: u64,
        key: K,
        weight_fn: W,
        compile: F,
        retire: D,
    ) -> Result<V, E>
    where
        F: FnMut() -> Result<V, E>,
        W: FnMut(&V) -> usize,
        D: FnOnce(Vec<(K, V)>),
    {
        self.get_or_try_compile_inner(hash, key, weight_fn, compile, V::clone, retire)
    }

    /// Zero-clone projection variant of [`Self::get_or_try_compile_weighted`]: on a cache hit,
    /// runs `project(&V)` directly under the shard's shared read lock without cloning `V`.
    ///
    /// # Errors
    /// Returns the error produced by `compile` when this caller acts as compilation leader.
    pub fn get_or_try_compile_with<R, E, F, W, P>(
        &self,
        hash: u64,
        key: K,
        weight_fn: W,
        compile: F,
        project: P,
    ) -> Result<R, E>
    where
        F: FnMut() -> Result<V, E>,
        W: FnMut(&V) -> usize,
        P: FnMut(&V) -> R,
    {
        self.get_or_try_compile_inner(hash, key, weight_fn, compile, project, |evicted| {
            self.retire_or_drop(evicted);
        })
    }

    fn get_or_try_compile_inner<R, E, F, W, P, D>(
        &self,
        hash: u64,
        key: K,
        weight_fn: W,
        compile: F,
        mut project: P,
        retire: D,
    ) -> Result<R, E>
    where
        F: FnMut() -> Result<V, E>,
        W: FnMut(&V) -> usize,
        P: FnMut(&V) -> R,
        D: FnOnce(Vec<(K, V)>),
    {
        let aligned = &self.shards[Self::shard_index(hash)];
        {
            let shard = aligned.0.read();
            if let Some(val_ref) = shard.lookup_shared_ref(hash, &key) {
                let projected = project(val_ref);
                drop(shard);
                self.record_hit();
                return Ok(projected);
            }
        }
        self.compile_on_miss(
            aligned,
            CompileMissArgs { hash, key, weight_fn, compile, project, retire },
        )
    }

    #[cold]
    fn compile_on_miss<R, E, F, W, P, D>(
        &self,
        aligned: &AlignedShard<K, V>,
        args: CompileMissArgs<K, W, F, P, D>,
    ) -> Result<R, E>
    where
        F: FnMut() -> Result<V, E>,
        W: FnMut(&V) -> usize,
        P: FnMut(&V) -> R,
        D: FnOnce(Vec<(K, V)>),
    {
        let CompileMissArgs { hash, key, mut weight_fn, mut compile, mut project, retire } = args;
        let shard_lock = &aligned.0;
        let limits = self.limits();
        loop {
            enum Lookup<R, V> {
                Hit(R),
                Wait(Arc<InFlight<V>>),
                Lead(Arc<InFlight<V>>, u64),
            }
            let action = {
                let mut shard = shard_lock.write();
                if let Some(val_ref) = shard.lookup_shared_ref(hash, &key) {
                    Lookup::Hit(project(val_ref))
                } else if let Some(existing) = shard.get_inflight(&key) {
                    Lookup::Wait(Arc::clone(existing))
                } else {
                    shard.misses = shard.misses.saturating_add(1);
                    let start_epoch = self.invalidation_epoch.load(Ordering::Acquire);
                    let slot = Arc::new(InFlight::new());
                    shard.insert_inflight(key.clone(), Arc::clone(&slot));
                    Lookup::Lead(slot, start_epoch)
                }
            };
            match action {
                Lookup::Hit(r) => {
                    self.record_hit();
                    return Ok(r);
                }
                Lookup::Wait(slot) => {
                    let mut st = slot.state.lock();
                    while matches!(*st, InFlightState::Running) {
                        slot.cvar.wait(&mut st);
                    }
                    if let InFlightState::Ready(ref v) = *st {
                        let out = project(v);
                        drop(st);
                        aligned.1.fetch_add(1, Ordering::Relaxed);
                        return Ok(out);
                    }
                }
                Lookup::Lead(slot, start_epoch) => {
                    let guard = InFlightLeaderGuard {
                        shard_lock,
                        invalidation_epoch: &self.invalidation_epoch,
                        l1_epoch: &self.l1_epoch,
                        start_epoch,
                        hash,
                        key: Some(key),
                        slot,
                    };
                    let compiled = compile()?;
                    let weight_bytes = weight_fn(&compiled);
                    let out = project(&compiled);
                    let evicted = guard.complete_ok(compiled, weight_bytes, &limits);
                    if !evicted.is_empty() {
                        retire(evicted);
                    }
                    return Ok(out);
                }
            }
        }
    }

    fn clear_with<T>(&self, mut map_entry: impl FnMut(K, V) -> T) -> Vec<T> {
        self.bump_invalidation_epoch();
        let mut evicted = Vec::new();
        for aligned in &self.shards {
            let mut shard = aligned.0.write();
            let removed_entries = shard.entry_count;
            let removed_bytes = shard.resident_bytes;
            shard.buckets.clear();
            evicted.extend(
                shard.ring.drain(..).flatten().map(|entry| map_entry(entry.key, entry.value)),
            );
            shard.free_slots.clear();
            shard.entry_count = 0;
            shard.clock_hand = 0;
            shard.resident_bytes = 0;
            self.total_entries.fetch_sub(removed_entries, Ordering::Relaxed);
            atomic_saturating_sub(&self.total_bytes, removed_bytes);
        }
        self.bump_invalidation_epoch();
        evicted
    }

    /// Clears all resident entries across every shard, advances [`epoch`](Self::epoch), and returns
    /// every evicted value **without** synchronously dropping it or invoking the cache-level
    /// eviction hook so callers can unchain live branches and QSBR-retire slots safely.
    #[must_use]
    pub fn clear_returning_evicted(&self) -> Vec<V> {
        self.clear_with(|_, value| value)
    }

    /// Clears all resident entries across every shard and advances [`epoch`](Self::epoch) so
    /// paired thread-local [`DirectMappedCache`] front caches invalidate stale entries in $O(1)$,
    /// handing drained entries to the registered eviction hook (if any) off-lock.
    pub fn clear(&self) {
        let evicted = self.clear_with(|key, value| (key, value));
        self.retire_or_drop(evicted);
    }

    /// Returns the total resident byte footprint tracked across all shards in $O(1)$.
    #[inline]
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        self.total_bytes.load(Ordering::Relaxed)
    }

    /// Returns the total number of resident compiled entries across all shards in $O(1)$.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.total_entries.load(Ordering::Relaxed)
    }

    /// Returns `true` if no compiled entries are currently resident.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns a snapshot of aggregate hit, miss, coalescing, eviction, and residency counts.
    #[must_use]
    pub fn stats(&self) -> CacheStats {
        let mut out = CacheStats::default();
        for stripe in &self.hit_stripes {
            out.hits = out.hits.saturating_add(stripe.0.load(Ordering::Relaxed));
        }
        for aligned in &self.shards {
            let s = aligned.0.read();
            out.misses = out.misses.saturating_add(s.misses);
            out.coalesced_hits =
                out.coalesced_hits.saturating_add(aligned.1.load(Ordering::Relaxed));
            out.evictions = out.evictions.saturating_add(s.evictions);
            out.entries = out.entries.saturating_add(s.entry_count);
            out.resident_bytes = out.resident_bytes.saturating_add(s.resident_bytes);
        }
        out
    }
}

#[cfg(test)]
mod tests;
