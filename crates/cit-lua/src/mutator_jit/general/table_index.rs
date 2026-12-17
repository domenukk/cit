//! $O(1)$ open-addressed hash index for [`super::JitTable::map`] (`Vec<JitMapEntry>`, 16 B/entry)
//! preserving deterministic insertion order for `pairs()` / `next()`, plus slot-hinted
//! `ConstStr` lookup/set helpers and bounded per-call arena capacity trimming.

pub(super) use super::arena_trim::trim_arena_dynamic_capacities;
pub use super::arena_trim::{select_general_arena_slot, MAX_RETAINED_TABLE_INDEX_CAP};
use super::fast_types::{JitMapEntry, MAP_SLOT_HINTS_MASK};
use super::{
    decode_dyn, decode_tag, encode_inline_int, fits_inline_int, is_unboxed_int, make_tagged,
    DecodedDynVal, GeneralHostArena, JitIterState, JitTableKey, DYN_NIL, KIND_BOOL, KIND_BOXED_INT,
    KIND_CLOSURE, KIND_STR, KIND_TABLE, KIND_THREAD, KIND_USERDATA, TOMBSTONE_KEY,
};
use crate::jit::mutator_jit::JitMutatorContext;

/// Sentinel slot value in [`super::JitTable::map_index`] marking an unoccupied bucket.
pub const EMPTY_MAP_SLOT: u32 = u32::MAX;
/// Sentinel slot value in [`super::JitTable::map_index`] marking a hard-tombstoned bucket (preserving probe chains).
pub const TOMBSTONE_MAP_SLOT: u32 = u32::MAX - 1;

/// Maximum `JitTable::map` length scanned linearly before activating `JitTable::map_index`.
pub const SMALL_MAP_LINEAR_MAX: usize = 8;

const FX_PRIME: u64 = 0x517c_c1b7_2722_0a95;
const TAG_HASH_INT: u64 = 0x1111_2222_3333_4444;
const TAG_HASH_STR: u64 = 0x2222_3333_4444_5555;
const TAG_HASH_BOOL: u64 = 0x3333_4444_5555_6666;
const TAG_HASH_FLOAT: u64 = 0x4444_5555_6666_7777;
const TAG_HASH_TABLE: u64 = 0x5555_6666_7777_8888;
const TAG_HASH_CLOSURE: u64 = 0x6666_7777_8888_9999;
const TAG_HASH_THREAD: u64 = 0x7777_8888_9999_aaaa;
const TAG_HASH_USERDATA: u64 = 0x8888_9999_aaaa_bbbb;

#[inline]
#[must_use]
const fn mix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Compute a fast deterministic 64-bit word-chunked hash over `bytes`.
#[inline]
#[must_use]
pub fn hash_bytes_fx(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64 ^ (bytes.len() as u64);
    let (chunks, remainder) = bytes.as_chunks::<8>();
    for &chunk in chunks {
        h = (h.rotate_left(5) ^ u64::from_le_bytes(chunk)).wrapping_mul(FX_PRIME);
    }
    for &b in remainder {
        h = (h.rotate_left(5) ^ u64::from(b)).wrapping_mul(FX_PRIME);
    }
    mix64(h)
}

/// Canonical non-zero hash for a string table key (`0` is reserved as the uncomputed sentinel).
#[inline]
#[must_use]
pub fn hash_str_bytes(bytes: &[u8]) -> u64 {
    mix64(TAG_HASH_STR ^ hash_bytes_fx(bytes)) | 1
}

/// Canonical hash for an integer table key (`JitTableKey::Int`).
#[inline]
#[must_use]
pub const fn hash_int_key(k: i64) -> u64 {
    mix64(TAG_HASH_INT ^ (k as u64))
}

impl GeneralHostArena {
    /// Look up integer key `k` across both `tables[tid].array` (`1..=array.len()`) and `map`.
    #[inline]
    #[must_use]
    pub fn table_get_int_key(&self, tid: u32, k: i64) -> u64 {
        let Some(tbl) = self.tables.get(tid as usize) else {
            return DYN_NIL;
        };
        if let Some(u_idx) = crate::lua::seq_index::LuaSeqIndex::from_1based(k)
            .map(|s| s.zero_based())
            .filter(|&u| u < tbl.array.len())
        {
            let v = tbl.array[u_idx];
            if v != DYN_NIL {
                return v;
            }
        }
        if !tbl.has_int_map_keys {
            return DYN_NIL;
        }
        self.find_int_in_map(tid, k).map_or(DYN_NIL, |idx| tbl.map[idx].val)
    }

    /// Probe `tables[tid].map` (via `map_index` when active) for integer key `k`.
    #[inline]
    #[must_use]
    pub fn find_int_in_map(&self, tid: u32, k: i64) -> Option<usize> {
        let tbl = self.tables.get(tid as usize)?;
        if !tbl.has_int_map_keys {
            return None;
        }
        let is_inl = fits_inline_int(k);
        let inl_dyn = if is_inl { encode_inline_int(k) } else { 0 };
        if !tbl.map_index.is_empty() {
            let mask = tbl.map_index.len() - 1;
            let mut slot = (hash_int_key(k) as usize) & mask;
            loop {
                let entry_idx = tbl.map_index[slot];
                if entry_idx == EMPTY_MAP_SLOT {
                    return None;
                }
                if entry_idx != TOMBSTONE_MAP_SLOT {
                    let idx = entry_idx as usize;
                    let mk = tbl.map[idx].key;
                    if mk != TOMBSTONE_KEY
                        && ((is_inl && mk == inl_dyn) || (!is_inl && self.get_int(mk) == Some(k)))
                    {
                        return Some(idx);
                    }
                }
                slot = (slot + 1) & mask;
            }
        }
        tbl.map.iter().position(|e| {
            e.key != TOMBSTONE_KEY
                && ((is_inl && e.key == inl_dyn) || (!is_inl && self.get_int(e.key) == Some(k)))
        })
    }

    /// Compare a stored canonical `JitMapEntry::key` (`entry_key`) against a probe [`JitTableKey`].
    #[inline]
    #[must_use]
    pub fn entry_matches_key(&self, entry_key: u64, probe: JitTableKey) -> bool {
        match probe {
            JitTableKey::Str(sb) => {
                let Some((KIND_STR, sa)) = decode_tag(entry_key) else {
                    return false;
                };
                if sa == sb {
                    return true;
                }
                let (ia, ib) = (sa as usize, sb as usize);
                if ia < self.dedup_const_str_count && ib < self.dedup_const_str_count {
                    return false;
                }
                let (ha, hb) = (self.cached_str_hash(ia), self.cached_str_hash(ib));
                if ha != 0 && hb != 0 && ha != hb {
                    return false;
                }
                ia < self.strings_len
                    && ib < self.strings_len
                    && self.str_bytes(sa) == self.str_bytes(sb)
            }
            JitTableKey::Int(k) => {
                if fits_inline_int(k) {
                    entry_key == encode_inline_int(k)
                } else {
                    matches!(decode_tag(entry_key), Some((KIND_BOXED_INT, idx)) if self.boxed_ints.get(idx as usize) == Some(&k))
                }
            }
            JitTableKey::Bool(b) => entry_key == if b { super::DYN_TRUE } else { super::DYN_FALSE },
            JitTableKey::FloatBits(bits) => entry_key == bits,
            JitTableKey::Table(id) => entry_key == make_tagged(KIND_TABLE, id),
            JitTableKey::Closure(id) => entry_key == make_tagged(KIND_CLOSURE, id),
            JitTableKey::Thread(id) => entry_key == make_tagged(KIND_THREAD, id),
            JitTableKey::UserData(id) => entry_key == make_tagged(KIND_USERDATA, id),
        }
    }

    #[inline]
    #[must_use]
    fn cached_str_hash(&self, i: usize) -> u64 {
        if let Some(&h) = self.const_str_hashes.get(i) {
            return h;
        }
        i.checked_sub(self.const_str_count)
            .and_then(|d| self.dyn_str_hashes.get(d).copied())
            .unwrap_or(0)
    }

    /// Return `true` if dynamic string slot `s_idx` currently has a memoized map-key hash.
    #[inline]
    #[must_use]
    pub fn is_dyn_str_hashed(&self, s_idx: usize) -> bool {
        s_idx
            .checked_sub(self.const_str_count)
            .and_then(|d| self.dyn_str_hashes.get(d).copied())
            .unwrap_or(0)
            != 0
    }

    /// Return the canonical `u64` hash for string slot `sid`.
    #[inline]
    #[must_use]
    pub fn hash_str_id(&self, sid: u32) -> u64 {
        let i = sid as usize;
        let cached = self.cached_str_hash(i);
        if cached != 0 {
            return cached;
        }
        let bytes = self.strings.get(i).map_or(&[][..], Vec::as_slice);
        hash_str_bytes(bytes)
    }

    /// Return the canonical `u64` hash for any [`JitTableKey`].
    #[inline]
    #[must_use]
    pub fn hash_table_key(&self, key: JitTableKey) -> u64 {
        match key {
            JitTableKey::Int(k) => hash_int_key(k),
            JitTableKey::Str(sid) => self.hash_str_id(sid),
            JitTableKey::Bool(b) => mix64(TAG_HASH_BOOL ^ u64::from(b)),
            JitTableKey::FloatBits(bits) => mix64(TAG_HASH_FLOAT ^ bits),
            JitTableKey::Table(id) => mix64(TAG_HASH_TABLE ^ u64::from(id)),
            JitTableKey::Closure(id) => mix64(TAG_HASH_CLOSURE ^ u64::from(id)),
            JitTableKey::Thread(id) => mix64(TAG_HASH_THREAD ^ u64::from(id)),
            JitTableKey::UserData(id) => mix64(TAG_HASH_USERDATA ^ u64::from(id)),
        }
    }

    #[inline]
    #[must_use]
    fn hash_dyn_map_key(&self, key_dyn: u64) -> u64 {
        match decode_dyn(key_dyn) {
            DecodedDynVal::Int48(i) => hash_int_key(i),
            DecodedDynVal::Float(f) => {
                let norm = if f == 0.0 { 0.0f64.to_bits() } else { f.to_bits() };
                mix64(TAG_HASH_FLOAT ^ norm)
            }
            DecodedDynVal::Tag(KIND_STR, sid) => self.hash_str_id(sid),
            DecodedDynVal::Tag(KIND_BOOL, b) => mix64(TAG_HASH_BOOL ^ u64::from(b != 0)),
            DecodedDynVal::Tag(KIND_BOXED_INT, idx) => {
                hash_int_key(self.boxed_ints.get(idx as usize).copied().unwrap_or(0))
            }
            DecodedDynVal::Tag(KIND_TABLE, id) => mix64(TAG_HASH_TABLE ^ u64::from(id)),
            DecodedDynVal::Tag(KIND_CLOSURE, id) => mix64(TAG_HASH_CLOSURE ^ u64::from(id)),
            DecodedDynVal::Tag(KIND_THREAD, id) => mix64(TAG_HASH_THREAD ^ u64::from(id)),
            DecodedDynVal::Tag(super::KIND_USERDATA, id) => {
                mix64(TAG_HASH_USERDATA ^ u64::from(id))
            }
            DecodedDynVal::Tag(_, _) => 0,
        }
    }

    /// Return `true` if any active `pairs()`/`Table` iterator currently points at `tid`.
    #[inline]
    #[must_use]
    pub fn has_active_table_iter(&self, tid: u32) -> bool {
        self.iters
            .iter()
            .any(|it| matches!(*it, JitIterState::Table { table_id, .. } if table_id == tid))
    }

    /// Compact soft/hard tombstones out of `tables[tid].map` when no `pairs()` iterator is active.
    fn compact_table_map_tombstones(&mut self, tid: u32) {
        let dedup_n = self.dedup_const_str_count;
        let tbl = &mut self.tables[tid as usize];
        tbl.map.retain(|e| e.val != DYN_NIL && e.key != TOMBSTONE_KEY);
        tbl.tombstones = 0;
        tbl.map_version = tbl.map_version.wrapping_add(1);
        tbl.has_dyn_str_key = tbl.map.iter().any(
            |e| matches!(decode_tag(e.key), Some((KIND_STR, sid)) if (sid as usize) >= dedup_n),
        );
        tbl.has_int_map_keys = tbl.map.iter().any(|e| {
            is_unboxed_int(e.key) || matches!(decode_tag(e.key), Some((KIND_BOXED_INT, _)))
        });
        self.rebuild_table_map_index(tid);
        self.sync_table_header(tid);
    }

    /// Rebuild `self.tables[tid].map_index` from `self.tables[tid].map`.
    pub fn rebuild_table_map_index(&mut self, tid: u32) {
        let Some(map_len) = self.tables.get(tid as usize).map(|t| t.map.len()) else {
            return;
        };
        if map_len <= SMALL_MAP_LINEAR_MAX {
            self.tables[tid as usize].map_index.clear();
            return;
        }
        let cap = (map_len * 2).next_power_of_two().max(8);
        let mask = cap - 1;
        let mut idx_vec = core::mem::take(&mut self.tables[tid as usize].map_index);
        idx_vec.clear();
        idx_vec.resize(cap, EMPTY_MAP_SLOT);
        for entry_idx in 0..map_len {
            let key_dyn = self.tables[tid as usize].map[entry_idx].key;
            if key_dyn == TOMBSTONE_KEY {
                continue;
            }
            let mut slot = (self.hash_dyn_map_key(key_dyn) as usize) & mask;
            while idx_vec[slot] != EMPTY_MAP_SLOT {
                slot = (slot + 1) & mask;
            }
            idx_vec[slot] = entry_idx as u32;
        }
        self.tables[tid as usize].map_index = idx_vec;
    }

    /// Find the 0-based index of `tkey` inside `self.tables[tid].map` in $O(1)$ expected time.
    #[inline]
    #[must_use]
    pub fn table_map_find_pos(&self, tid: u32, tkey: JitTableKey) -> Option<usize> {
        let tbl = self.tables.get(tid as usize)?;
        if !tbl.map_index.is_empty() {
            let mask = tbl.map_index.len() - 1;
            let mut slot = (self.hash_table_key(tkey) as usize) & mask;
            loop {
                let entry_idx = tbl.map_index[slot];
                if entry_idx == EMPTY_MAP_SLOT {
                    return None;
                }
                if entry_idx != TOMBSTONE_MAP_SLOT {
                    let idx = entry_idx as usize;
                    let ek = tbl.map[idx].key;
                    if ek != TOMBSTONE_KEY && self.entry_matches_key(ek, tkey) {
                        return Some(idx);
                    }
                }
                slot = (slot + 1) & mask;
            }
        }
        tbl.map.iter().position(|e| e.key != TOMBSTONE_KEY && self.entry_matches_key(e.key, tkey))
    }

    /// Look up `tkey` inside `self.tables[tid].map`, returning `DYN_NIL` if absent.
    #[inline]
    #[must_use]
    pub fn table_map_get(&self, tid: u32, tkey: JitTableKey) -> u64 {
        let Some(pos) = self.table_map_find_pos(tid, tkey) else {
            return DYN_NIL;
        };
        self.tables[tid as usize].map[pos].val
    }

    /// Look up raw byte-slice string key `key_bytes` inside `self.tables[tid].map` without allocating.
    #[inline]
    #[must_use]
    pub fn table_map_get_by_bytes(&self, tid: u32, key_bytes: &[u8]) -> u64 {
        let Some(tbl) = self.tables.get(tid as usize) else {
            return DYN_NIL;
        };
        if !tbl.map_index.is_empty() {
            let mask = tbl.map_index.len() - 1;
            let mut slot = (hash_str_bytes(key_bytes) as usize) & mask;
            loop {
                let entry_idx = tbl.map_index[slot];
                if entry_idx == EMPTY_MAP_SLOT {
                    return DYN_NIL;
                }
                if entry_idx != TOMBSTONE_MAP_SLOT {
                    let e = tbl.map[entry_idx as usize];
                    if let Some((KIND_STR, sid)) = decode_tag(e.key) {
                        if self.try_str_bytes(sid) == Some(key_bytes) {
                            return e.val;
                        }
                    }
                }
                slot = (slot + 1) & mask;
            }
        }
        for &e in &tbl.map {
            if let Some((KIND_STR, sid)) = decode_tag(e.key) {
                if self.try_str_bytes(sid) == Some(key_bytes) {
                    return e.val;
                }
            }
        }
        DYN_NIL
    }

    /// Insert, update, or soft-tombstone (`val == DYN_NIL`) `tkey` in `self.tables[tid].map`,
    /// returning `(slot_pos_if_present, addresses_invalidated)` and keeping `table_headers[tid]` synced.
    #[inline]
    pub fn table_map_set_with_pos(
        &mut self,
        tid: u32,
        tkey: JitTableKey,
        val: u64,
    ) -> (Option<usize>, bool) {
        if (tid as usize) >= self.tables_len {
            return (None, false);
        }
        if let JitTableKey::Str(sid) = tkey {
            self.ensure_str_hash(sid);
        }
        self.mark_table_mutated(tid);
        if let Some(pos) = self.table_map_find_pos(tid, tkey) {
            if val == DYN_NIL {
                let tbl = &mut self.tables[tid as usize];
                if tbl.map[pos].val != DYN_NIL {
                    tbl.map[pos].val = DYN_NIL;
                    tbl.tombstones = tbl.tombstones.saturating_add(1);
                    tbl.map_version = tbl.map_version.wrapping_add(1);
                    self.sync_table_header(tid);
                }
                return (None, false);
            }
            let dedup_n = self.dedup_const_str_count;
            let cleared_tombstones = {
                let tbl = &mut self.tables[tid as usize];
                let was_dead = tbl.map[pos].val == DYN_NIL;
                if let JitTableKey::Str(sid) = tkey {
                    if (sid as usize) < dedup_n {
                        tbl.map[pos].key = make_tagged(KIND_STR, sid);
                    }
                }
                tbl.map[pos].val = val;
                if was_dead {
                    tbl.tombstones = tbl.tombstones.saturating_sub(1);
                    tbl.map_version = tbl.map_version.wrapping_add(1);
                    tbl.tombstones == 0
                } else {
                    false
                }
            };
            if cleared_tombstones {
                self.sync_table_header(tid);
            }
            return (Some(pos), false);
        }
        if val == DYN_NIL {
            return (None, false);
        }
        let mut compacted = false;
        let max_items = self.max_arena_items();
        let should_compact = {
            let tbl = &self.tables[tid as usize];
            tbl.tombstones > 0
                && ((tbl.tombstones as usize).saturating_mul(2) >= tbl.map.len()
                    || tbl.map.len() >= max_items)
        };
        if should_compact && !self.has_active_table_iter(tid) {
            self.compact_table_map_tombstones(tid);
            compacted = true;
        }
        if self.tables[tid as usize].map.len() >= max_items {
            self.raise_arena_oom();
            return (None, compacted);
        }
        if !self.charge_table_map_slot() {
            return (None, compacted);
        }
        let key_dyn = self.encode_map_key(tkey);
        if self.oom_raised {
            return (None, compacted);
        }
        let dedup_n = self.dedup_const_str_count;
        let (reallocated, new_idx, cur_cap) = {
            let tbl = &mut self.tables[tid as usize];
            match tkey {
                JitTableKey::Str(sid) if (sid as usize) >= dedup_n => tbl.has_dyn_str_key = true,
                JitTableKey::Int(_) => tbl.has_int_map_keys = true,
                _ => {}
            }
            let old_ptr = tbl.map.as_ptr();
            let idx = tbl.map.len();
            tbl.map.push(JitMapEntry { key: key_dyn, val });
            tbl.map_version = tbl.map_version.wrapping_add(1);
            (tbl.map.as_ptr() != old_ptr, idx, tbl.map_index.len())
        };
        let new_len = new_idx + 1;
        if new_len > SMALL_MAP_LINEAR_MAX {
            if new_len * 2 > cur_cap {
                self.rebuild_table_map_index(tid);
            } else {
                let h = self.hash_table_key(tkey) as usize;
                let idx_vec = &mut self.tables[tid as usize].map_index;
                let mask = cur_cap - 1;
                let mut slot = h & mask;
                while idx_vec[slot] != EMPTY_MAP_SLOT && idx_vec[slot] != TOMBSTONE_MAP_SLOT {
                    slot = (slot + 1) & mask;
                }
                idx_vec[slot] = new_idx as u32;
            }
        }
        self.sync_table_header(tid);
        (Some(new_idx), compacted || reallocated)
    }

    /// Insert, update, or remove (`val == DYN_NIL`) `tkey` in `self.tables[tid].map`.
    #[inline]
    pub fn table_map_set(&mut self, tid: u32, tkey: JitTableKey, val: u64) -> bool {
        self.table_map_set_with_pos(tid, tkey, val).1
    }

    /// Reset `self.tables[tid]` in-place before streaming hydrated elements, preserving pooled `Vec` capacities.
    #[inline]
    pub fn reset_hydrated_table_storage(&mut self, tid: u32, arr_cap: usize, map_cap: usize) {
        if (tid as usize) >= self.tables_len {
            return;
        }
        if let Some(tbl) = self.tables.get_mut(tid as usize) {
            tbl.array.clear();
            tbl.array.reserve(arr_cap);
            tbl.has_sparse_tail = false;
            tbl.array_high_water = 0;
            tbl.map.clear();
            tbl.map.reserve(map_cap);
            tbl.map_index.clear();
            tbl.has_dyn_str_key = false;
            tbl.has_int_map_keys = false;
            tbl.tombstones = 0;
            tbl.map_version = 0;
        }
        self.set_table_dense_len(tid, 0);
    }

    /// Append a single hydrated array element directly into `self.tables[tid].array`.
    #[inline]
    pub fn push_hydrated_array_elem(&mut self, tid: u32, val: u64) {
        if (tid as usize) >= self.tables_len {
            return;
        }
        if let Some(tbl) = self.tables.get_mut(tid as usize) {
            tbl.array.push(val);
        }
    }

    /// Insert a single hydrated `(k, v)` map entry directly into `self.tables[tid]`.
    #[inline]
    pub fn insert_hydrated_table_entry(&mut self, tid: u32, k: JitTableKey, v: u64) {
        if v == DYN_NIL || (tid as usize) >= self.tables_len {
            return;
        }
        if let JitTableKey::Int(idx) = k {
            if let Some(seq) = crate::lua::seq_index::LuaSeqIndex::from_1based(idx) {
                let u = seq.zero_based();
                let alen = self.tables[tid as usize].array.len();
                if u < alen {
                    self.tables[tid as usize].array[u] = v;
                    self.update_table_dense_len_on_write(tid, u, v);
                    return;
                }
                if u == alen {
                    let _ = self.table_map_remove_int_key(tid, idx);
                    self.tables[tid as usize].array.push(v);
                    return;
                }
            }
        }
        let _inserted = self.table_map_set_with_pos(tid, k, v);
    }

    /// Finalize border length, adjacent integer promotion, and header sync on `self.tables[tid]`.
    pub fn finalize_hydrated_table(&mut self, tid: u32) {
        if (tid as usize) >= self.tables_len {
            return;
        }
        while let Some(mv) =
            self.table_map_remove_int_key(tid, (self.tables[tid as usize].array.len() as i64) + 1)
        {
            self.tables[tid as usize].array.push(mv);
        }
        self.recompute_table_dense_len(tid);
        if let Some(tbl) = self.tables.get_mut(tid as usize) {
            tbl.array_high_water = tbl.array.len().min(u32::MAX as usize) as u32;
        }
        self.sync_table_header(tid);
    }

    /// Populate hydrated `array` and `map` entries on `self.tables[tid]` while maintaining invariants.
    pub fn init_hydrated_table_entries(
        &mut self,
        tid: u32,
        array: Vec<u64>,
        map: Vec<(JitTableKey, u64)>,
    ) {
        self.reset_hydrated_table_storage(tid, array.len(), map.len());
        for elem in array {
            self.push_hydrated_array_elem(tid, elem);
        }
        for (k, v) in map {
            self.insert_hydrated_table_entry(tid, k, v);
        }
        self.finalize_hydrated_table(tid);
    }

    /// Remove integer key `int_k` from `self.tables[tid].map` if present, returning its value.
    #[inline]
    pub fn table_map_remove_int_key(&mut self, tid: u32, int_k: i64) -> Option<u64> {
        let pos = self.find_int_in_map(tid, int_k)?;
        let mv = self.tables[tid as usize].map[pos].val;
        if mv == DYN_NIL {
            return None;
        }
        let tbl = &mut self.tables[tid as usize];
        tbl.map[pos] = JitMapEntry { key: TOMBSTONE_KEY, val: DYN_NIL };
        tbl.tombstones = tbl.tombstones.saturating_add(1);
        tbl.map_version = tbl.map_version.wrapping_add(1);
        if !tbl.map_index.is_empty() {
            let mask = tbl.map_index.len() - 1;
            let mut slot = (hash_int_key(int_k) as usize) & mask;
            loop {
                let cur = tbl.map_index[slot];
                if cur == EMPTY_MAP_SLOT {
                    break;
                }
                if cur == pos as u32 {
                    tbl.map_index[slot] = TOMBSTONE_MAP_SLOT;
                    break;
                }
                slot = (slot + 1) & mask;
            }
        }
        tbl.has_int_map_keys = tbl.map.iter().any(|e| {
            e.val != DYN_NIL
                && e.key != TOMBSTONE_KEY
                && (is_unboxed_int(e.key) || matches!(decode_tag(e.key), Some((KIND_BOXED_INT, _))))
        });
        self.sync_table_header(tid);
        Some(mv)
    }

    /// Look up `ConstStr(sid)` in `tables[tid].map`, upgrading dynamic-string duplicates to
    /// canonical `make_tagged(KIND_STR, sid)` and returning `(value, slot_pos)`.
    #[inline]
    pub fn table_map_get_const_str_slot(&mut self, tid: u32, sid: u32) -> Option<(u64, usize)> {
        let target_key = make_tagged(KIND_STR, sid);
        let pos = {
            let tbl = self.tables.get(tid as usize)?;
            if !tbl.has_dyn_str_key && (sid as usize) < self.dedup_const_str_count {
                if !tbl.map_index.is_empty() {
                    let mask = tbl.map_index.len() - 1;
                    let h = self.const_str_hashes.get(sid as usize).copied().unwrap_or(0) as usize;
                    let mut slot = h & mask;
                    let mut found = None;
                    loop {
                        let entry_idx = tbl.map_index[slot];
                        if entry_idx == EMPTY_MAP_SLOT {
                            break;
                        }
                        if entry_idx != TOMBSTONE_MAP_SLOT
                            && tbl.map[entry_idx as usize].key == target_key
                        {
                            found = Some(entry_idx as usize);
                            break;
                        }
                        slot = (slot + 1) & mask;
                    }
                    found?
                } else {
                    tbl.map.iter().position(|e| e.key == target_key)?
                }
            } else {
                self.table_map_find_pos(tid, JitTableKey::Str(sid))?
            }
        };
        let entry = &mut self.tables[tid as usize].map[pos];
        let v = entry.val;
        if v == DYN_NIL {
            return None;
        }
        if entry.key != target_key && (sid as usize) < self.dedup_const_str_count {
            entry.key = target_key;
        }
        Some((v, pos))
    }
}

/// Record the 0-based map slot hint for constant string `sid` on `ctx`.
#[inline]
pub(crate) fn record_ctx_map_slot_hint(ctx: &mut JitMutatorContext, sid: u32, pos: usize) {
    ctx.map_slot_hints[(sid as usize) & MAP_SLOT_HINTS_MASK] = pos as u32;
}

/// Fast helper for `table.field` (`GeneralExpr::ConstStr(sid)`) reads, populating `map_slot_hints`.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) extern "C" fn jit_gen_table_get_const_str(
    ctx_ptr: *mut JitMutatorContext,
    table: u64,
    sid: u64,
) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, _, arena)) = (unsafe { super::runtime::ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let sid_u32 = sid as u32;
    if let Some((KIND_TABLE, tid)) = decode_tag(table) {
        if (tid as usize) >= arena.tables_len {
            return DYN_NIL;
        }
        if let Some((v, pos)) = arena.table_map_get_const_str_slot(tid, sid_u32) {
            record_ctx_map_slot_hint(ctx, sid_u32, pos);
            return v;
        }
        if let Some(mt_id) = arena.tables.get(tid as usize).and_then(|t| t.metatable) {
            let key = make_tagged(KIND_STR, sid_u32);
            return super::metatables::resolve_meta_index(ctx_ptr, table, mt_id, key);
        }
        return DYN_NIL;
    }
    let key = make_tagged(KIND_STR, sid_u32);
    super::runtime::jit_gen_table_get(ctx_ptr, table, key)
}

/// Single-probe fast helper for `table.field = val` (`GeneralExpr::ConstStr(sid)`), updating
/// `map_slot_hints` and `table_headers` in one lookup.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) extern "C" fn jit_gen_table_set_const_str(
    ctx_ptr: *mut JitMutatorContext,
    table: u64,
    sid: u64,
    val: u64,
) {
    let sid_u32 = sid as u32;
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, _, arena)) = (unsafe { super::runtime::ctx_and_arena(ctx_ptr) }) else {
        return;
    };
    let Some((KIND_TABLE, orig_tid)) = decode_tag(table) else {
        let key = make_tagged(KIND_STR, sid_u32);
        super::runtime::jit_gen_table_set(ctx_ptr, table, key, val);
        return;
    };
    if (orig_tid as usize) >= arena.tables_len {
        return;
    }
    if (arena.tables[orig_tid as usize].flags & super::fast_types::TBL_FLAG_READONLY) != 0 {
        let _ =
            super::runtime::raise_dynamic_error(ctx, arena, "attempt to modify a read-only table");
        return;
    }
    let target_tid = if arena.tables[orig_tid as usize].metatable.is_some() {
        let key = make_tagged(KIND_STR, sid_u32);
        let Some(resolved) =
            super::metatables::resolve_meta_newindex_target(ctx_ptr, orig_tid, key, val)
        else {
            return;
        };
        resolved
    } else {
        orig_tid
    };
    // SAFETY: `ctx_ptr` remains valid after resolving `__newindex` on the same JIT call frame.
    let Some((ctx, _, arena)) = (unsafe { super::runtime::ctx_and_arena(ctx_ptr) }) else {
        return;
    };
    if (target_tid as usize) >= arena.tables_len {
        return;
    }
    if (arena.tables[target_tid as usize].flags & super::fast_types::TBL_FLAG_READONLY) != 0 {
        let _ =
            super::runtime::raise_dynamic_error(ctx, arena, "attempt to modify a read-only table");
        return;
    }
    let (pos_opt, _) = arena.table_map_set_with_pos(target_tid, JitTableKey::Str(sid_u32), val);
    super::runtime_builtins::env_and_loader::mark_env_table_dirty(
        ctx,
        arena,
        target_tid,
        JitTableKey::Str(sid_u32),
    );
    arena.update_table_mm_cache(target_tid, sid_u32, val);
    if let Some(pos) = pos_opt {
        record_ctx_map_slot_hint(ctx, sid_u32, pos);
    }
    ctx.sync_arena_descriptors(arena);
    ctx.check_arena_oom(arena);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_indexed_table_map_preserves_insertion_order_and_dyn_str_equivalence() {
        let mut arena = GeneralHostArena::default();
        let consts = vec![
            b"".to_vec(),
            b"range".to_vec(),
            b"value".to_vec(),
            b"run".to_vec(),
            b"nb_bits".to_vec(),
            b"buf".to_vec(),
        ];
        arena.reset_with_constants(1, &consts, 0, 0, &[]);
        let (tid, _) = arena.alloc_table();
        for i in 1..=5u32 {
            arena.table_map_set(tid, JitTableKey::Str(i), encode_inline_int(i64::from(i * 10)));
        }
        for k in (100..220).step_by(3) {
            arena.table_map_set(tid, JitTableKey::Int(k), encode_inline_int(k * 2));
        }
        assert!(!arena.tables[tid as usize].map_index.is_empty());

        let interned_nb = arena.alloc_bytes(b"nb_bits");
        assert_eq!((interned_nb & 0xFFFF_FFFF) as u32, 4);
        let (raw_sid, slot) = arena.alloc_empty_str_slot();
        slot.extend_from_slice(b"nb_bits");
        let _ = arena.finish_str_slot(raw_sid);
        assert_ne!(raw_sid, 4);
        assert_eq!(arena.table_map_get(tid, JitTableKey::Str(raw_sid)), encode_inline_int(40));
        assert_eq!(arena.table_map_get_by_bytes(tid, b"nb_bits"), encode_inline_int(40));
        assert_eq!(arena.table_get_int_key(tid, 109), encode_inline_int(218));
        assert_eq!(arena.table_get_int_key(tid, 110), DYN_NIL);

        arena.table_map_set(tid, JitTableKey::Str(3), DYN_NIL);
        assert_eq!(arena.table_map_get(tid, JitTableKey::Str(3)), DYN_NIL);
        assert_eq!(arena.table_map_get(tid, JitTableKey::Str(5)), encode_inline_int(50));
        assert_eq!(arena.tables[tid as usize].map[0].key, make_tagged(KIND_STR, 1));
    }

    #[test]
    fn test_map2_dynamic_duplicate_keys_and_table_pack_route_through_table_map_set() {
        let out = crate::lua::eval_lua(
            r#"
            local k1 = "du" .. "p"
            local k2 = "d" .. "up"
            local t = { [k1] = 11, [k2] = 22 }
            local cnt = 0
            for _, _ in pairs(t) do cnt = cnt + 1 end
            local p = table.pack(7, nil, 9)
            return tostring(t.dup) .. ":" .. tostring(cnt) .. ":" .. tostring(p.n)
            "#,
        )
        .expect("Lua chunk should evaluate cleanly");
        assert_eq!(out, b"22:1:3");
    }

    #[test]
    fn test_associative_arena_slot_and_6_hop_transitive_require_and_hashed_key_cow() {
        let mut arenas: Vec<GeneralHostArena> = (0..64)
            .map(|i| GeneralHostArena {
                seeded_mutator_id: 1000 + i,
                last_used_tick: 10 + i,
                ..GeneralHostArena::default()
            })
            .collect();
        arenas[5].seeded_mutator_id = 5;
        arenas[5].last_used_tick = 999;
        let slot_for_69 = select_general_arena_slot(&arenas, 69);
        assert_eq!(slot_for_69, 0);
        arenas[slot_for_69].seeded_mutator_id = 69;
        arenas[slot_for_69].last_used_tick = 1000;
        assert_eq!(select_general_arena_slot(&arenas, 69), slot_for_69);
        assert_eq!(select_general_arena_slot(&arenas, 5), 5);

        let mut libs = std::collections::BTreeMap::new();
        for (i, next) in [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6)] {
            libs.insert(
                format!("m{i}"),
                format!(
                    "local M = {{}}\nfunction M.f{i}(x)\n  local m{next} = require('m{next}')\n  return m{next}.f{next}(x) + {i}\nend\nreturn M"
                ),
            );
        }
        libs.insert(
            String::from("m6"),
            String::from("local M = {}\nfunction M.f6(x)\n  return x + 6\nend\nreturn M"),
        );
        let src = r#"
            local m1 = require("m1")
            return function(buf, max_size)
                local k = "ab" .. "cd"
                local t = { [k] = 77 }
                local k2 = luafl.bit_patch(k, 0, 8, 90)
                return tostring(m1.f1(10)) .. ":" .. tostring(t.abcd) .. ":" .. k2
            end
        "#;
        let out = crate::lua::eval_lua_value_with_libs(src, b"x", 1024, 1, 50_000, None, &libs)
            .expect("6-hop transitive require + hashed-key bit_patch must compile and run");
        assert_eq!(out.0, crate::lua::LuaValue::Bytes(b"31:77:Zbcd".to_vec()));
    }

    #[test]
    fn test_inline_const_str_map_ic_invalidation_and_subfunc_cache_reuse() {
        let ic_src = r#"
            return function(buf, max_size)
                local rec = { acc = 0, step = 3 }
                for i = 1, 20 do
                    rec.acc = rec.acc + rec.step + i
                end
                for k = 1, 16 do
                    rec["extra_" .. tostring(k)] = k
                end
                rec.acc = rec.acc + 10
                local maybe_nil = nil
                rec.acc = maybe_nil
                assert(rec.acc == nil)
                setmetatable(rec, { __index = function(_, key) return key == "acc" and 999 or 0 end })
                return tostring(rec.acc) .. ":" .. tostring(rec.extra_16)
            end
        "#;
        let out = crate::lua::eval_lua(ic_src)
            .expect("inline ConstStr IC must handle reallocation, nil delete, and setmetatable");
        assert_eq!(out, b"999:16");

        #[cfg(all(feature = "jit", not(target_family = "wasm")))]
        {
            let shared_fn = r#"
                local function mix_unique_7731(x, n)
                    if n <= 0 then return x end
                    return mix_unique_7731((x * 131 + 17) & 0xFFFF, n - 1)
                end
            "#;
            let script_a = format!(
                "{shared_fn}\nreturn function(buf, max_size)\n  local function mk(seed)\n    local cap = seed + 1\n    return function(d) cap = cap + d; return cap end\n  end\n  local f = mk(4)\n  return tostring(mix_unique_7731(f(3), 5))\nend"
            );
            let script_b = format!(
                "{shared_fn}\nreturn function(buf, max_size)\n  return tostring(mix_unique_7731(8, 5))\nend"
            );
            let m_a = crate::jit::mutator_jit::compile_lua_mutator(&script_a)
                .expect("script_a must compile");
            let hits_before = crate::jit::mutator_jit::cache::sub_func_cache_hits();
            let m_b = crate::jit::mutator_jit::compile_lua_mutator(&script_b)
                .expect("script_b must compile");
            let hits_after = crate::jit::mutator_jit::cache::sub_func_cache_hits();
            assert!(hits_after > hits_before);
            assert_ne!(m_a.entry_ptr(), m_b.entry_ptr());
            assert_eq!(m_a.sub_func_ptrs()[0], m_b.sub_func_ptrs()[0]);
        }
    }
}
