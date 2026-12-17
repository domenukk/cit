//! Memoized string-key hashing, free-string-slot bitset tracking, constant-string lookup table
//! synchronization, and single-byte string pre-interning for [`GeneralHostArena`].

use super::table_index::{hash_str_bytes, EMPTY_MAP_SLOT};
use super::{make_tagged, GeneralHostArena, KIND_STR};

impl GeneralHostArena {
    /// Ensure string slot `sid` has a memoized non-zero 64-bit hash and return it.
    #[inline]
    pub fn ensure_str_hash(&mut self, sid: u32) -> u64 {
        let i = sid as usize;
        if let Some(&h) = self.const_str_hashes.get(i) {
            if h != 0 {
                return h;
            }
            let computed = hash_str_bytes(self.str_bytes(sid));
            self.const_str_hashes[i] = computed;
            return computed;
        }
        if let Some(d) = i.checked_sub(self.const_str_count) {
            if let Some(&h) = self.dyn_str_hashes.get(d) {
                if h != 0 {
                    return h;
                }
            }
            let bytes = self.str_bytes(sid);
            let h = hash_str_bytes(bytes);
            if d >= self.dyn_str_hashes.len() {
                self.dyn_str_hashes.resize(d + 1, 0);
            }
            self.dyn_str_hashes[d] = h;
            if d + 1 > self.dyn_str_hashes_dirty_end {
                self.dyn_str_hashes_dirty_end = d + 1;
            }
            return h;
        }
        let bytes = self.str_bytes(sid);
        hash_str_bytes(bytes)
    }

    /// Bump the monotonic descriptor epoch whenever arena slots or tables relocate.
    #[inline]
    pub(crate) fn bump_desc_epoch(&mut self) {
        self.desc_epoch = self.desc_epoch.wrapping_add(1);
    }

    /// Push a reclaimed string slot into `free_str_slots` and mark `free_str_bitset` incrementally.
    #[inline]
    pub(crate) fn push_free_str_slot(&mut self, sid: u32) {
        let idx = sid as usize;
        let word = idx >> 6;
        if word >= self.free_str_bitset.len() {
            self.free_str_bitset.resize(word + 1, 0);
        }
        self.free_str_bitset[word] |= 1u64 << (idx & 63);
        self.free_str_slots.push(sid);
        self.free_str_dirty = true;
    }

    /// Pop a reclaimed string slot and clear its bit in `free_str_bitset`.
    #[inline]
    pub(crate) fn pop_free_str_slot(&mut self) -> Option<u32> {
        let sid = self.free_str_slots.pop()?;
        let idx = sid as usize;
        if let Some(word) = self.free_str_bitset.get_mut(idx >> 6) {
            *word &= !(1u64 << (idx & 63));
        }
        self.free_str_dirty = true;
        Some(sid)
    }

    /// Remove `free_str_slots[pos]` via swap-remove and clear its bit in `free_str_bitset`.
    #[inline]
    pub(crate) fn remove_free_str_slot_at(&mut self, pos: usize) {
        let sid = self.free_str_slots.swap_remove(pos);
        let idx = sid as usize;
        if let Some(word) = self.free_str_bitset.get_mut(idx >> 6) {
            *word &= !(1u64 << (idx & 63));
        }
        self.free_str_dirty = true;
    }

    /// Clear `free_str_slots` and `free_str_bitset`, marking dirty only if any slots were freed.
    #[inline]
    pub(crate) fn clear_free_str_slots(&mut self) {
        if !self.free_str_slots.is_empty() {
            self.free_str_slots.clear();
            self.free_str_bitset.fill(0);
            self.free_str_dirty = true;
        }
    }

    #[inline]
    #[must_use]
    fn is_free_str_slot(&self, idx: usize) -> bool {
        self.free_str_bitset.get(idx >> 6).is_some_and(|&word| (word & (1u64 << (idx & 63))) != 0)
    }

    /// Ensure `self.const_str_hashes` and `self.const_str_lookup` index all `0..self.const_str_count` strings.
    pub fn sync_const_str_hashes(&mut self) {
        let target = self.const_str_count.min(self.strings.len());
        if self.const_str_hashes.len() == target && !self.free_str_dirty {
            return;
        }
        if self.const_str_hashes.len() != target && self.dyn_str_hashes_dirty_end > 0 {
            let n = self.dyn_str_hashes_dirty_end.min(self.dyn_str_hashes.len());
            self.dyn_str_hashes[..n].fill(0);
            self.dyn_str_hashes_dirty_end = 0;
        }
        if self.const_str_hashes.len() > target {
            self.const_str_hashes.truncate(target);
            self.const_str_lookup.clear();
        }
        let mut rebuilt_hole = false;
        let prev_len = self.const_str_hashes.len();
        if self.free_str_dirty || !self.free_str_slots.is_empty() {
            for idx in 0..prev_len {
                if self.is_free_str_slot(idx) {
                    if self.const_str_hashes[idx] != 0 {
                        self.const_str_hashes[idx] = 0;
                        rebuilt_hole = true;
                    }
                } else if self.const_str_hashes[idx] == 0 {
                    self.const_str_hashes[idx] = hash_str_bytes(&self.strings[idx]);
                    rebuilt_hole = true;
                }
            }
        }
        for idx in prev_len..target {
            if self.is_free_str_slot(idx) {
                self.const_str_hashes.push(0);
                continue;
            }
            let is_direct_buf =
                self.direct_host_buf_view && self.current_buf_str_id == Some(idx as u32);
            let s = &self.strings[idx];
            if !is_direct_buf && s.len() == 1 {
                if self.single_byte_vals.len() < 256 {
                    self.single_byte_vals.resize(256, 0);
                }
                let b = s[0] as usize;
                let prev = self.single_byte_vals[b];
                if prev == 0 || ((prev & 0xFFFF_FFFF) as usize) >= target {
                    self.single_byte_vals[b] = make_tagged(KIND_STR, idx as u32);
                }
            }
            self.const_str_hashes.push(if is_direct_buf { 0 } else { hash_str_bytes(s) });
        }
        let need_cap = target.saturating_mul(2).next_power_of_two().max(16);
        if target == 0 {
            self.const_str_lookup.clear();
        } else if self.const_str_lookup.len() < need_cap || prev_len == 0 || rebuilt_hole {
            self.const_str_lookup.clear();
            self.const_str_lookup.resize(need_cap, EMPTY_MAP_SLOT);
            let mask = need_cap - 1;
            for (idx, &h) in self.const_str_hashes.iter().enumerate() {
                if h == 0 {
                    continue;
                }
                let mut slot = (h as usize) & mask;
                while self.const_str_lookup[slot] != EMPTY_MAP_SLOT {
                    slot = (slot + 1) & mask;
                }
                self.const_str_lookup[slot] = idx as u32;
            }
        } else if prev_len < target {
            let mask = self.const_str_lookup.len() - 1;
            for idx in prev_len..target {
                let h = self.const_str_hashes[idx];
                if h == 0 {
                    continue;
                }
                let mut slot = (h as usize) & mask;
                while self.const_str_lookup[slot] != EMPTY_MAP_SLOT {
                    slot = (slot + 1) & mask;
                }
                self.const_str_lookup[slot] = idx as u32;
            }
        }
        self.free_str_dirty = false;
    }

    /// Look up `bytes` in `0..self.const_str_count` in $O(1)$ time without allocating.
    #[inline]
    #[must_use]
    pub fn find_const_str_id(&self, bytes: &[u8]) -> Option<u32> {
        self.find_const_str_id_with_hash(bytes).0
    }

    /// Look up `bytes` in `0..self.const_str_count` returning `(found_sid, precomputed_hash)` so
    /// callers (`find_interned_short_str`) never hash `bytes` twice on a constant-pool miss.
    #[inline]
    #[must_use]
    pub(crate) fn find_const_str_id_with_hash(&self, bytes: &[u8]) -> (Option<u32>, u64) {
        if bytes.is_empty() && self.const_str_count > 0 && self.strings[0].is_empty() {
            return (Some(0), 0);
        }
        if bytes.len() == 1 && !self.single_byte_vals.is_empty() {
            let cached = self.single_byte_vals[bytes[0] as usize];
            if cached != 0 {
                let sid = (cached & 0xFFFF_FFFF) as usize;
                if !(self.direct_host_buf_view && self.current_buf_str_id == Some(sid as u32))
                    && sid < self.const_str_count
                    && self.strings[sid].as_slice() == bytes
                {
                    return (Some(sid as u32), 0);
                }
            }
        }
        let h = hash_str_bytes(bytes);
        if self.const_str_lookup.is_empty() {
            return (None, h);
        }
        let mask = self.const_str_lookup.len() - 1;
        let mut slot = (h as usize) & mask;
        loop {
            let entry = self.const_str_lookup[slot];
            if entry == EMPTY_MAP_SLOT {
                return (None, h);
            }
            let idx = entry as usize;
            if idx < self.const_str_count
                && self.const_str_hashes.get(idx) == Some(&h)
                && self.strings[idx].as_slice() == bytes
            {
                return (Some(entry), h);
            }
            slot = (slot + 1) & mask;
        }
    }

    /// Return a pre-interned 1-byte `KIND_STR` value for `b` (`0` dynamic allocations in steady state).
    #[inline]
    pub fn alloc_single_byte(&mut self, b: u8) -> u64 {
        if self.single_byte_vals.len() < 256 {
            self.single_byte_vals.resize(256, 0);
        }
        let cached = self.single_byte_vals[b as usize];
        if cached != 0 {
            let sid = (cached & 0xFFFF_FFFF) as usize;
            if !(self.direct_host_buf_view && self.current_buf_str_id == Some(sid as u32))
                && sid < self.strings_len
                && self.strings[sid].as_slice() == [b]
            {
                return cached;
            }
        }
        if self.strings_len == self.const_str_count
            && self.const_str_count + 1 < self.max_arena_items()
        {
            let v = self.alloc_bytes(&[b]);
            if !self.oom_raised {
                self.const_str_count = self.strings_len;
                self.sync_const_str_hashes();
                return v;
            }
        }
        let v = self.alloc_bytes(&[b]);
        if !self.oom_raised {
            self.single_byte_vals[b as usize] = v;
            self.pending_const_bytes_mask[(b >> 6) as usize] |= 1u64 << (b & 63);
        }
        v
    }

    /// Promote any single-byte strings requested mid-call on the previous invocation into `0..const_str_count`.
    #[inline]
    pub fn promote_pending_single_byte_consts(&mut self) {
        if self.pending_const_bytes_mask == [0; 4] || self.strings_len != self.const_str_count {
            return;
        }
        let mask = core::mem::take(&mut self.pending_const_bytes_mask);
        if self.single_byte_vals.len() < 256 {
            self.single_byte_vals.resize(256, 0);
        }
        for (word_idx, mut bits) in mask.into_iter().enumerate() {
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let byte_val = ((word_idx << 6) | bit) as u8;
                let cur = self.single_byte_vals[byte_val as usize];
                let cur_sid = (cur & 0xFFFF_FFFF) as usize;
                let already_const = cur != 0
                    && !(self.direct_host_buf_view
                        && self.current_buf_str_id == Some(cur_sid as u32))
                    && cur_sid < self.const_str_count
                    && self.strings.get(cur_sid).map(Vec::as_slice) == Some(&[byte_val]);
                if !already_const {
                    self.single_byte_vals[byte_val as usize] = 0;
                    if self.const_str_count + 1 < self.max_arena_items() {
                        let v = self.alloc_bytes(&[byte_val]);
                        if !self.oom_raised {
                            self.const_str_count = self.strings_len;
                            self.single_byte_vals[byte_val as usize] = v;
                        }
                    }
                }
            }
        }
        self.sync_const_str_hashes();
    }
}
