//! Runtime-sized, power-of-two 2-way set-associative L1 front cache ([`DynamicL1Cache`]).
#![forbid(unsafe_code)]

use rust_alloc::boxed::Box;
use rust_alloc::vec;
use rust_alloc::vec::Vec;

const DEFAULT_DYNAMIC_L1_SLOTS: usize = 16;
const MIN_DYNAMIC_L1_SLOTS: usize = 2;
const MAX_POW2_SLOTS: usize = 1_usize << (usize::BITS - 1);
const BITS_PER_WORD: usize = 64;
const WORD_SHIFT: u32 = BITS_PER_WORD.trailing_zeros();
const BIT_MASK: usize = BITS_PER_WORD - 1;

#[derive(Debug)]
struct DynamicL1Slot<K, V> {
    epoch: u64,
    hash: u64,
    key: K,
    value: V,
}

/// Runtime-sized, power-of-two 2-way set-associative L1 cache designed for per-worker or
/// `thread_local!` front caches paired with [`CompileCache`](super::CompileCache).
///
/// Unlike compile-time-sized [`DirectMappedCache`](crate::DirectMappedCache), `DynamicL1Cache`
/// selects its slot count at runtime (rounded up to a power of two `>= 2`) and maintains an exact
/// 1-bit victim toggle per 2-way set (`ceil(sets / 64)` `u64` words) so large dynamic tables avoid
/// cross-set victim-bit aliasing. Every lookup checks `epoch`, `hash`, and a caller-supplied exact
/// key predicate so hash collisions and stale pre-clear entries never alias.
#[repr(align(64))]
#[derive(Debug)]
pub struct DynamicL1Cache<K, V> {
    slots: Box<[Option<DynamicL1Slot<K, V>>]>,
    set_mask: usize,
    victim_words: Box<[u64]>,
    last_epoch: u64,
}

impl<K, V> Default for DynamicL1Cache<K, V> {
    fn default() -> Self {
        Self::new(DEFAULT_DYNAMIC_L1_SLOTS)
    }
}

impl<K, V> DynamicL1Cache<K, V> {
    /// Creates an empty 2-way set-associative L1 cache with at least `min_slots` entries, rounded
    /// up to a power of two `>= 2`.
    #[must_use]
    pub fn new(min_slots: usize) -> Self {
        let cap = min_slots
            .max(MIN_DYNAMIC_L1_SLOTS)
            .checked_next_power_of_two()
            .unwrap_or(MAX_POW2_SLOTS);
        let set_count = cap >> 1;
        let mut slots = Vec::with_capacity(cap);
        slots.resize_with(cap, || None);
        let victim_words = vec![0_u64; set_count.div_ceil(BITS_PER_WORD)].into_boxed_slice();
        Self {
            slots: slots.into_boxed_slice(),
            set_mask: set_count - 1,
            victim_words,
            last_epoch: 0,
        }
    }

    /// Returns the total power-of-two slot capacity (`2 * set_count()`, always `>= 2`).
    #[inline]
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// Returns the number of 2-way associative sets (`capacity() / 2`).
    #[inline]
    #[must_use]
    pub fn set_count(&self) -> usize {
        self.slots.len() >> 1
    }

    #[inline]
    const fn set_index(&self, hash: u64) -> usize {
        ((hash ^ (hash >> 32)) as usize) & self.set_mask
    }

    #[inline]
    fn set_next_victim(&mut self, set: usize, way: usize) {
        let word = &mut self.victim_words[set >> WORD_SHIFT];
        let bit = 1_u64 << (set & BIT_MASK);
        if way == 0 {
            *word &= !bit;
        } else {
            *word |= bit;
        }
    }

    #[inline]
    fn take_and_flip_victim(&mut self, set: usize) -> usize {
        let word = &mut self.victim_words[set >> WORD_SHIFT];
        let shift = set & BIT_MASK;
        let bit = 1_u64 << shift;
        let victim = ((*word >> shift) & 1) as usize;
        *word ^= bit;
        victim
    }

    /// Borrows the cached value for `(epoch, hash)` iff `epoch`, `hash`, and `key_eq(&stored_key)`
    /// all match, without cloning `V`.
    #[inline]
    pub fn get_ref_in_epoch<F>(&self, epoch: u64, hash: u64, key_eq: F) -> Option<&V>
    where
        F: FnOnce(&K) -> bool,
    {
        let base = self.set_index(hash) * 2;
        if let Some(slot) = self.slots[base].as_ref() {
            if slot.epoch == epoch && slot.hash == hash {
                return key_eq(&slot.key).then_some(&slot.value);
            }
        }
        if let Some(slot) = self.slots[base + 1].as_ref() {
            if slot.epoch == epoch && slot.hash == hash {
                return key_eq(&slot.key).then_some(&slot.value);
            }
        }
        None
    }

    /// Looks up the set for `hash` in epoch `0`, returning a clone of `V` iff `hash` and
    /// `key_eq(&stored_key)` both match.
    #[inline]
    pub fn get_by<F>(&self, hash: u64, key_eq: F) -> Option<V>
    where
        V: Clone,
        F: FnOnce(&K) -> bool,
    {
        self.get_in_epoch(0, hash, key_eq)
    }

    /// Looks up the set for `hash` gated by `epoch` (typically
    /// [`CompileCache::epoch`](super::CompileCache::epoch)), returning a clone of `V` iff `epoch`,
    /// `hash`, and `key_eq(&stored_key)` all match.
    #[inline]
    pub fn get_in_epoch<F>(&self, epoch: u64, hash: u64, key_eq: F) -> Option<V>
    where
        V: Clone,
        F: FnOnce(&K) -> bool,
    {
        self.get_ref_in_epoch(epoch, hash, key_eq).cloned()
    }

    /// Stores `(hash, key, value)` in its 2-way set under epoch `0`.
    #[inline]
    pub fn insert(&mut self, hash: u64, key: K, value: V) {
        self.insert_in_epoch(0, hash, key, value);
    }

    /// Stores `(epoch, hash, key, value)` in its 2-way set, lazily purging entries from any
    /// previous epoch when entering a new non-zero `epoch`.
    #[inline]
    pub fn insert_in_epoch(&mut self, epoch: u64, hash: u64, key: K, value: V) {
        if epoch != 0 && self.last_epoch != epoch {
            for slot in &mut self.slots {
                if slot.as_ref().is_some_and(|s| s.epoch != epoch) {
                    *slot = None;
                }
            }
            self.last_epoch = epoch;
        } else if epoch == 0 {
            self.last_epoch = 0;
        }
        let entry = Some(DynamicL1Slot { epoch, hash, key, value });
        let set = self.set_index(hash);
        let base = set * 2;
        if self.slots[base].as_ref().is_some_and(|s| s.epoch == epoch && s.hash == hash) {
            self.slots[base] = entry;
            self.set_next_victim(set, 1);
            return;
        }
        if self.slots[base + 1].as_ref().is_some_and(|s| s.epoch == epoch && s.hash == hash) {
            self.slots[base + 1] = entry;
            self.set_next_victim(set, 0);
            return;
        }
        if self.slots[base].as_ref().is_none_or(|s| s.epoch != epoch) {
            self.slots[base] = entry;
            self.set_next_victim(set, 1);
            return;
        }
        if self.slots[base + 1].as_ref().is_none_or(|s| s.epoch != epoch) {
            self.slots[base + 1] = entry;
            self.set_next_victim(set, 0);
            return;
        }
        let victim = self.take_and_flip_victim(set);
        self.slots[base + victim] = entry;
    }

    /// Clears only entries whose stored key matches `predicate`, returning the count removed.
    pub fn invalidate_where<F>(&mut self, mut predicate: F) -> usize
    where
        F: FnMut(&K) -> bool,
    {
        let mut removed = 0_usize;
        for slot in &mut self.slots {
            if slot.as_ref().is_some_and(|entry| predicate(&entry.key)) {
                *slot = None;
                removed += 1;
            }
        }
        removed
    }

    /// Clears every slot in the table and resets victim toggles and epoch tracking.
    pub fn clear(&mut self) {
        for slot in &mut self.slots {
            *slot = None;
        }
        self.victim_words.fill(0);
        self.last_epoch = 0;
    }
}
