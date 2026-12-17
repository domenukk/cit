//! Open-addressed short-string interning (`<= 40` bytes) for [`super::GeneralHostArena`].
//!
//! Deduplicates repeated dynamic short strings (such as `a .. b`, `tostring(i)`, and dynamic
//! table keys) to a single `KIND_STR` arena slot, checking `const_str_lookup` first and
//! `short_str_intern` second, without interning mutable in-place string-builder buffers or
//! direct host-buffer views.

use super::table_index::EMPTY_MAP_SLOT;
use super::{make_tagged, GeneralHostArena, KIND_STR};

/// Maximum byte length eligible for automatic dynamic short-string interning (matches PUC-Rio Lua 5.4).
pub const MAX_SHORT_STR_LEN: usize = 40;
/// Initial bucket count for [`GeneralHostArena::short_str_intern`] (power of two).
const INIT_SHORT_STR_INTERN_CAP: usize = 256;
/// Maximum bucket capacity retained when clearing `short_str_intern` across arena resets.
const MAX_RETAINED_INTERN_CAP: usize = 4_096;

impl GeneralHostArena {
    /// Reset the dynamic short-string intern table while retaining modest capacity.
    #[inline]
    pub(crate) fn clear_short_str_intern(&mut self) {
        if self.short_str_intern.len() > MAX_RETAINED_INTERN_CAP {
            self.short_str_intern.clear();
            self.short_str_intern.shrink_to(MAX_RETAINED_INTERN_CAP);
        } else if self.short_str_intern_len > 0 {
            self.short_str_intern.fill(EMPTY_MAP_SLOT);
        }
        self.short_str_intern_len = 0;
    }

    /// Look up `bytes` (`<= MAX_SHORT_STR_LEN`) in `const_str_lookup` and `short_str_intern`
    /// without allocating, returning `(existing_sid, precomputed_hash)`.
    #[inline]
    pub(crate) fn find_interned_short_str(&self, bytes: &[u8]) -> (Option<u32>, u64) {
        let (const_hit, h) = self.find_const_str_id_with_hash(bytes);
        if const_hit.is_some() {
            return (const_hit, 0);
        }
        if self.short_str_intern.is_empty() || self.short_str_intern_len == 0 {
            return (None, h);
        }
        let mask = self.short_str_intern.len() - 1;
        let mut slot = (h as usize) & mask;
        loop {
            let entry = self.short_str_intern[slot];
            if entry == EMPTY_MAP_SLOT {
                return (None, h);
            }
            let idx = entry as usize;
            if idx < self.strings_len
                && !(self.direct_host_buf_view && self.current_buf_str_id == Some(entry))
                && idx.checked_sub(self.const_str_count).is_none_or(|d| {
                    self.dyn_str_hashes.get(d).copied().is_none_or(|dh| dh == 0 || dh == h)
                })
                && self.strings.get(idx).is_some_and(|s| s.as_slice() == bytes)
            {
                return (Some(entry), h);
            }
            slot = (slot + 1) & mask;
        }
    }

    /// Register freshly allocated short string slot `sid` with precomputed non-zero hash `h`.
    #[inline]
    pub(crate) fn insert_short_str_intern(&mut self, sid: u32, h: u64) {
        let idx = sid as usize;
        if let Some(d) = idx.checked_sub(self.const_str_count) {
            if d >= self.dyn_str_hashes.len() {
                self.dyn_str_hashes.resize(d + 1, 0);
            }
            self.dyn_str_hashes[d] = h;
            if d + 1 > self.dyn_str_hashes_dirty_end {
                self.dyn_str_hashes_dirty_end = d + 1;
            }
        }
        let need = self.short_str_intern_len.saturating_add(1).saturating_mul(2);
        if self.short_str_intern.len() < need {
            let new_cap = need.next_power_of_two().max(INIT_SHORT_STR_INTERN_CAP);
            self.rebuild_short_str_intern(new_cap);
        }
        let mask = self.short_str_intern.len() - 1;
        let mut slot = (h as usize) & mask;
        while self.short_str_intern[slot] != EMPTY_MAP_SLOT {
            if self.short_str_intern[slot] == sid {
                return;
            }
            slot = (slot + 1) & mask;
        }
        self.short_str_intern[slot] = sid;
        self.short_str_intern_len += 1;
    }

    fn rebuild_short_str_intern(&mut self, new_cap: usize) {
        let old = core::mem::replace(&mut self.short_str_intern, vec![EMPTY_MAP_SLOT; new_cap]);
        let mask = new_cap - 1;
        let mut live = 0usize;
        for entry in old {
            if entry == EMPTY_MAP_SLOT {
                continue;
            }
            if (entry as usize) >= self.strings_len {
                continue;
            }
            let h = self.hash_str_id(entry);
            let mut slot = (h as usize) & mask;
            while self.short_str_intern[slot] != EMPTY_MAP_SLOT {
                slot = (slot + 1) & mask;
            }
            self.short_str_intern[slot] = entry;
            live += 1;
        }
        self.short_str_intern_len = live;
    }

    /// Deduplicate freshly populated slot `sid` when `strings[sid].len() <= MAX_SHORT_STR_LEN`.
    /// On hit, rewinds `sid` (or returns it to `free_str_slots`) and returns `Some(existing_tag)`.
    #[inline]
    pub(crate) fn try_intern_fresh_short_str_slot(&mut self, sid: u32) -> Option<u64> {
        let idx = sid as usize;
        let len = self.strings.get(idx)?.len();
        if len == 0 || len > MAX_SHORT_STR_LEN || self.oom_raised {
            return None;
        }
        let mut buf = [0u8; MAX_SHORT_STR_LEN];
        buf[..len].copy_from_slice(&self.strings[idx]);
        let bytes = &buf[..len];
        let (found, h) = self.find_interned_short_str(bytes);
        if let Some(existing) = found {
            if existing != sid {
                if idx + 1 == self.strings_len {
                    self.strings_len = idx;
                } else {
                    self.strings[idx].clear();
                    self.str_descs[idx] = super::JitStrDesc::default();
                    self.push_free_str_slot(sid);
                }
                return Some(make_tagged(KIND_STR, existing));
            }
            return None;
        }
        self.insert_short_str_intern(sid, h);
        None
    }
}
