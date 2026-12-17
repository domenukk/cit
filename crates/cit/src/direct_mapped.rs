//! Lock-free 2-way set-associative thread-local L1 front cache ([`DirectMappedCache`]).

const VICTIM_MASK_SHIFT_MASK: usize = 63;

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

/// Fixed-size 2-way set-associative cache designed for lock-free `thread_local!` L1 front caches
/// (falling back to 1-way when `SLOTS == 1`).
///
/// When `SLOTS >= 2`, hashes map into `SLOTS / 2` two-way sets indexed by
/// `((hash ^ (hash >> 32)) as usize) & ((SLOTS / 2) - 1)` so two colliding hot keys remain
/// resident simultaneously instead of thrashing. Hot `(epoch, hash)` tags are stored contiguously
/// in a 64-byte-aligned prefix array so both ways of every 2-way set reside in the same 64-byte
/// cache line, separate from cold `(key, value)` storage. Each lookup verifies `epoch`, `hash`,
/// and a caller-supplied exact key predicate (for example `&str` equality) so neither hash
/// collisions nor post-[`CompileCache::clear`](crate::cache::CompileCache::clear) stale slots ever
/// alias.
#[repr(C, align(64))]
#[derive(Debug)]
pub struct DirectMappedCache<K, V, const SLOTS: usize = 16> {
    tags: [L1Tag; SLOTS],
    /// Per-set 1-bit victim toggle (`0` => evict way 0 next, `1` => evict way 1 next).
    victim_bits: u64,
    /// Most recent non-zero epoch purged into this cache, avoiding per-insert full-table scans.
    last_epoch: u64,
    entries: [Option<L1Entry<K, V>>; SLOTS],
}

impl<K, V, const SLOTS: usize> Default for DirectMappedCache<K, V, SLOTS> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K, V, const SLOTS: usize> DirectMappedCache<K, V, SLOTS> {
    /// Creates an empty `SLOTS`-entry L1 cache (`SLOTS` must be a non-zero power of two).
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

    /// Looks up the set for `hash` gated by `epoch` (typically
    /// [`CompileCache::epoch`](crate::cache::CompileCache::epoch)), invoking `f` directly on `&V`
    /// without cloning `V` iff `epoch`, `hash`, and `key_eq(&stored_key)` all match.
    ///
    /// If way 0 collides on `(epoch, hash)` but `key_eq` returns `false`, probes way 1 before
    /// returning `None`.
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

    /// Stores `(hash, key, value)` in its cache set (epoch `0`).
    #[inline]
    pub fn insert(&mut self, hash: u64, key: K, value: V) {
        self.insert_in_epoch(0, hash, key, value);
    }

    /// Stores `(epoch, hash, key, value)` in its cache set, pairing it with an L2
    /// [`CompileCache::epoch`](crate::cache::CompileCache::epoch) without needing cross-thread
    /// invalidation sweeps.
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
        let way0_matches = self.tags[base].matches(epoch, hash) && self.entries[base].is_some();
        if way0_matches {
            self.tags[base] = tag;
            self.entries[base] = entry;
            self.set_next_victim(set, 1);
            return;
        }
        let way1_matches =
            self.tags[base + 1].matches(epoch, hash) && self.entries[base + 1].is_some();
        if way1_matches {
            self.tags[base + 1] = tag;
            self.entries[base + 1] = entry;
            self.set_next_victim(set, 0);
            return;
        }
        let way0_free = self.entries[base].is_none() || self.tags[base].epoch != epoch;
        if way0_free {
            self.tags[base] = tag;
            self.entries[base] = entry;
            self.set_next_victim(set, 1);
            return;
        }
        let way1_free = self.entries[base + 1].is_none() || self.tags[base + 1].epoch != epoch;
        if way1_free {
            self.tags[base + 1] = tag;
            self.entries[base + 1] = entry;
            self.set_next_victim(set, 0);
            return;
        }
        let victim = self.take_and_flip_victim(set);
        self.tags[base + victim] = tag;
        self.entries[base + victim] = entry;
    }

    /// Clears only entries whose stored key matches `predicate`, returning the count removed.
    ///
    /// Useful for same-thread self-modifying-code (SMC) page invalidations without evicting
    /// unrelated hot blocks in this thread's L1 cache.
    pub fn invalidate_where<F>(&mut self, mut predicate: F) -> usize
    where
        F: FnMut(&K) -> bool,
    {
        let mut removed = 0_usize;
        for i in 0..SLOTS {
            if self.entries[i].as_ref().is_some_and(|entry| predicate(&entry.key)) {
                self.entries[i] = None;
                self.tags[i] = L1Tag::EMPTY;
                removed += 1;
            }
        }
        removed
    }

    /// Clears every slot in the table.
    pub fn clear(&mut self) {
        for i in 0..SLOTS {
            self.entries[i] = None;
            self.tags[i] = L1Tag::EMPTY;
        }
        self.victim_bits = 0;
        self.last_epoch = 0;
    }
}

impl<K, V: Clone, const SLOTS: usize> DirectMappedCache<K, V, SLOTS> {
    /// Looks up the set for `hash`, returning a clone of `V` iff `hash` and `key_eq(&stored_key)`
    /// both match (epoch `0`).
    #[inline]
    pub fn get_by<F>(&self, hash: u64, key_eq: F) -> Option<V>
    where
        F: FnMut(&K) -> bool,
    {
        self.get_in_epoch(0, hash, key_eq)
    }

    /// Looks up the set for `hash` gated by `epoch` (typically
    /// [`CompileCache::epoch`](crate::cache::CompileCache::epoch)), returning a clone of `V` iff
    /// `epoch`, `hash`, and `key_eq(&stored_key)` all match.
    #[inline]
    pub fn get_in_epoch<F>(&self, epoch: u64, hash: u64, key_eq: F) -> Option<V>
    where
        F: FnMut(&K) -> bool,
    {
        self.get_with_in_epoch(epoch, hash, key_eq, V::clone)
    }
}

#[cfg(test)]
mod tests {
    use super::DirectMappedCache;

    #[test]
    fn direct_mapped_cache_two_way_associativity_keeps_colliding_keys_resident() {
        let mut l1: DirectMappedCache<&'static str, u64, 16> = DirectMappedCache::new();
        // Both hashes satisfy `(h ^ (h >> 32)) % 8 == 3` (colliding into the same 2-way set).
        let h_a: u64 = 0x0000_0001_0000_0002; // (1 ^ 2) % 8 == 3
        let h_b: u64 = 0x0000_0010_0000_0013; // (0x10 ^ 0x13) % 8 == 3
        let h_c: u64 = 0x0000_0020_0000_0023; // (0x20 ^ 0x23) % 8 == 3
        assert_eq!((h_a ^ (h_a >> 32)) % 8, 3);
        assert_eq!((h_b ^ (h_b >> 32)) % 8, 3);
        assert_eq!((h_c ^ (h_c >> 32)) % 8, 3);

        l1.insert(h_a, "alpha", 111);
        l1.insert(h_b, "beta", 222);

        // Alternating accesses to both colliding hot keys must achieve 100% hit rate.
        for _ in 0..16 {
            assert_eq!(l1.get_by(h_a, |k| *k == "alpha"), Some(111));
            assert_eq!(l1.get_by(h_b, |k| *k == "beta"), Some(222));
        }

        // Re-inserting `alpha` updates way 0 in place without evicting `beta` from way 1.
        l1.insert(h_a, "alpha", 112);
        assert_eq!(l1.get_by(h_a, |k| *k == "alpha"), Some(112));
        assert_eq!(l1.get_by(h_b, |k| *k == "beta"), Some(222));

        // A third key in the same set replaces one victim way while preserving the other.
        l1.insert(h_c, "gamma", 333);
        assert_eq!(l1.get_by(h_c, |k| *k == "gamma"), Some(333));
        let survivors = usize::from(l1.get_by(h_a, |k| *k == "alpha").is_some())
            + usize::from(l1.get_by(h_b, |k| *k == "beta").is_some());
        assert_eq!(survivors, 1, "exactly one prior key must survive a 3-way collision");

        // Epoch bump lazily reclaims stale ways without calling clear().
        l1.insert_in_epoch(2, h_a, "alpha_ep2", 444);
        l1.insert_in_epoch(2, h_b, "beta_ep2", 555);
        assert_eq!(l1.get_in_epoch(2, h_a, |k| *k == "alpha_ep2"), Some(444));
        assert_eq!(l1.get_in_epoch(2, h_b, |k| *k == "beta_ep2"), Some(555));

        // Verify `SLOTS == 1` and `SLOTS == 2` edge configurations compile and behave cleanly.
        let mut single: DirectMappedCache<u64, u64, 1> = DirectMappedCache::new();
        single.insert(h_a, 1, 10);
        assert_eq!(single.get_by(h_a, |k| *k == 1), Some(10));
        single.insert(h_b, 2, 20);
        assert_eq!(single.get_by(h_a, |k| *k == 1), None);
        assert_eq!(single.get_by(h_b, |k| *k == 2), Some(20));

        let mut two: DirectMappedCache<u64, u64, 2> = DirectMappedCache::new();
        two.insert(h_a, 1, 10);
        two.insert(h_b, 2, 20);
        assert_eq!(two.get_by(h_a, |k| *k == 1), Some(10));
        assert_eq!(two.get_by(h_b, |k| *k == 2), Some(20));

        two.clear();
        assert_eq!(two.get_by(h_a, |k| *k == 1), None);
        assert_eq!(two.get_by(h_b, |k| *k == 2), None);
    }

    #[test]
    fn direct_mapped_cache_alignment_invalidate_where_and_epoch_zero_reset() {
        assert!(std::mem::align_of::<DirectMappedCache<u64, u64, 16>>() >= 64);
        let mut l1: DirectMappedCache<u64, u64, 16> = DirectMappedCache::new();
        l1.insert_in_epoch(5, 1, 0x1000, 1);
        l1.insert_in_epoch(5, 2, 0x2000, 2);
        // Preserved dirty-edit invariant: epoch 0 resets `last_epoch` so re-entering epoch 5
        // re-purges stale epoch-0 slots properly.
        l1.insert_in_epoch(0, 3, 0x3000, 3);
        l1.insert_in_epoch(5, 4, 0x4000, 4);
        assert_eq!(l1.get_in_epoch(0, 3, |k| *k == 0x3000), None);
        assert_eq!(l1.get_in_epoch(5, 4, |k| *k == 0x4000), Some(4));

        // Selective SMC invalidation drops only keys inside page 0x1000..0x2000.
        let removed = l1.invalidate_where(|&pc| (pc & !0xfff) == 0x1000);
        assert_eq!(removed, 1);
        assert_eq!(l1.get_in_epoch(5, 1, |k| *k == 0x1000), None);
        assert_eq!(l1.get_in_epoch(5, 2, |k| *k == 0x2000), Some(2));
    }

    #[test]
    fn direct_mapped_cache_way0_collision_probes_way1_and_zero_clone_projection() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        assert_eq!(std::mem::size_of::<super::L1Tag>() * 2, 32);

        #[derive(Debug)]
        struct Counted(u64, Arc<AtomicUsize>);
        impl Clone for Counted {
            fn clone(&self) -> Self {
                self.1.fetch_add(1, Ordering::Relaxed);
                Self(self.0, Arc::clone(&self.1))
            }
        }

        let clones = Arc::new(AtomicUsize::new(0));
        let mut l1: DirectMappedCache<&'static str, Counted, 16> = DirectMappedCache::new();
        let colliding_hash: u64 = 0xDEAD_BEEF_CAFE_BABE;
        let base = DirectMappedCache::<&'static str, Counted, 16>::set_index(colliding_hash) * 2;
        l1.tags[base] = super::L1Tag { epoch: 7, hash: colliding_hash };
        l1.entries[base] =
            Some(super::L1Entry { key: "way0_key", value: Counted(100, Arc::clone(&clones)) });
        l1.tags[base + 1] = super::L1Tag { epoch: 7, hash: colliding_hash };
        l1.entries[base + 1] =
            Some(super::L1Entry { key: "way1_key", value: Counted(200, Arc::clone(&clones)) });

        // Way 0 hit without cloning V.
        assert_eq!(
            l1.get_with_in_epoch(7, colliding_hash, |k| *k == "way0_key", |v| v.0),
            Some(100)
        );
        // Way 0 hash collision must fall through and probe way 1!
        assert_eq!(
            l1.get_with_in_epoch(7, colliding_hash, |k| *k == "way1_key", |v| v.0),
            Some(200)
        );
        assert_eq!(clones.load(Ordering::Relaxed), 0);
        // Epoch 0 + hash 0 on empty slot must not false-hit.
        let empty: DirectMappedCache<u64, u64, 16> = DirectMappedCache::new();
        assert_eq!(empty.get_by(0, |_| true), None);
    }
}
