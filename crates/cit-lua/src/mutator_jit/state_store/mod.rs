//! Persistent cross-call metadata state & inline per-testcase state (`boajit::jit::mutator_jit::state_store`).
//!
//! Provides [`JitStateMap`], [`JitPersistentVal`], and [`JitPersistentKey`] for:
//! 1. **Cross-call / corpus-wide mutator state (`LuaCrossCallStateMetadata`):**
//!    - Explicit key-value state via `luafl.meta_get(key [, default])`, `luafl.meta_set(key, val)`,
//!      and `luafl.meta_inc(key [, delta])`.
//!    - Persistent module-level preamble upvalues (`local seen = {}; local count = 0; return function(buf, max_size) ... end`)
//!      automatically preserved across calls and serialized across fuzzer restarts.
//! 2. **Testcase-specific inline state (`LuAflTestcase::tc_state`):**
//!    - Explicit per-testcase state via `luafl.tc_get(key [, default])`, `luafl.tc_set(key, val)`,
//!      and `luafl.tc_inc(key [, delta])`, stored directly on the custom testcase struct with
//!      zero `SerdeAnyMap` hash-map lookups.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::general::fast_types::exact_f64_to_i64;
use super::general::runtime::{coerce_to_int, ctx_and_arena, format_dyn_val_bytes};
use super::general::{
    decode_dyn, decode_tag, DecodedDynVal, GeneralHostArena, JitTableKey, DYN_FALSE, DYN_NIL,
    DYN_TRUE, KIND_BOOL, KIND_BOXED_INT, KIND_CLOSURE, KIND_NIL, KIND_STR, KIND_TABLE, KIND_THREAD,
};
use super::{HostBufferContext, JitMutatorContext};

/// Maximum recursion depth when exporting nested `JitTable`s to [`JitPersistentVal`].
pub const MAX_PERSIST_TABLE_DEPTH: usize = 16;
/// Maximum entries per table when exporting to [`JitPersistentVal`].
pub const MAX_PERSIST_TABLE_ENTRIES: usize = 4_096;

/// Operation code for `MutatorExpr::StateOp`: `luafl.meta_get(key, default)`.
pub const STATE_OP_META_GET: u8 = 0;
/// Operation code for `MutatorExpr::StateOp`: `luafl.meta_set(key, val)`.
pub const STATE_OP_META_SET: u8 = 1;
/// Operation code for `MutatorExpr::StateOp`: `luafl.meta_inc(key, delta)`.
pub const STATE_OP_META_INC: u8 = 2;
/// Operation code for `MutatorExpr::StateOp`: `luafl.tc_get(key, default)`.
pub const STATE_OP_TC_GET: u8 = 3;
/// Operation code for `MutatorExpr::StateOp`: `luafl.tc_set(key, val)`.
pub const STATE_OP_TC_SET: u8 = 4;
/// Operation code for `MutatorExpr::StateOp`: `luafl.tc_inc(key, delta)`.
pub const STATE_OP_TC_INC: u8 = 5;

/// Serializable map key in a persistent [`JitPersistentVal::Table`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum JitPersistentKey {
    Int(i64),
    Bool(bool),
    FloatBits(u64),
    Bytes(Vec<u8>),
}

/// Recursive, serializable Lua 5.4 value stored in [`JitStateMap`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub enum JitPersistentVal {
    #[default]
    Nil,
    Bool(bool),
    Int(i64),
    Float(f64),
    Bytes(Vec<u8>),
    Table {
        array: Vec<JitPersistentVal>,
        map: Vec<(JitPersistentKey, JitPersistentVal)>,
    },
}

impl JitPersistentVal {
    /// Return `true` if this value is `Nil`.
    #[inline]
    #[must_use]
    pub const fn is_nil(&self) -> bool {
        matches!(self, Self::Nil)
    }

    /// Extract an `i64` if this value is `Int` (or an integral `Float` within `[-2^63, 2^63)`).
    #[inline]
    #[must_use]
    pub fn as_int(&self) -> Option<i64> {
        match self {
            Self::Int(v) => Some(*v),
            Self::Float(f) => exact_f64_to_i64(*f),
            _ => None,
        }
    }

    /// Extract an `f64` if this value is `Float` or `Int`.
    #[inline]
    #[must_use]
    pub fn as_float(&self) -> Option<f64> {
        match self {
            Self::Float(f) => Some(*f),
            Self::Int(v) => Some(*v as f64),
            _ => None,
        }
    }

    /// Extract a `bool` if this value is `Bool`.
    #[inline]
    #[must_use]
    pub const fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Extract a byte slice if this value is `Bytes`.
    #[inline]
    #[must_use]
    pub fn as_bytes(&self) -> Option<&[u8]> {
        match self {
            Self::Bytes(b) => Some(b.as_slice()),
            _ => None,
        }
    }
}

/// Persistent state store holding named key-value entries (`kv`) and module-level preamble
/// upvalues (`upvalues`).
///
/// Used both inside `LuaCrossCallStateMetadata` (for cross-call fuzzer state in `State::metadata_map()`)
/// and directly inside `LuAflTestcase::tc_state` (for zero-lookup per-testcase state).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct JitStateMap {
    /// Key-value entries accessed via `luafl.meta_*` or `luafl.tc_*`.
    #[serde(default, with = "kv_vec_serde")]
    pub kv: BTreeMap<Vec<u8>, JitPersistentVal>,
    /// Module-level preamble upvalues persisted across calls (`local count = 0; return function(...)`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub upvalues: Vec<JitPersistentVal>,
}

mod kv_vec_serde {
    use super::JitPersistentVal;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use std::collections::BTreeMap;

    pub fn serialize<S>(
        map: &BTreeMap<Vec<u8>, JitPersistentVal>,
        serializer: S,
    ) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let vec: Vec<(&Vec<u8>, &JitPersistentVal)> = map.iter().collect();
        vec.serialize(serializer)
    }

    pub fn deserialize<'de, D>(
        deserializer: D,
    ) -> Result<BTreeMap<Vec<u8>, JitPersistentVal>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let vec = Vec::<(Vec<u8>, JitPersistentVal)>::deserialize(deserializer)?;
        Ok(vec.into_iter().collect())
    }
}

impl JitStateMap {
    /// Construct an empty [`JitStateMap`].
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self { kv: BTreeMap::new(), upvalues: Vec::new() }
    }

    /// Return `true` when both `kv` and `upvalues` are empty.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.kv.is_empty() && self.upvalues.is_empty()
    }

    /// Clear all stored entries and upvalues.
    #[inline]
    pub fn clear(&mut self) {
        self.kv.clear();
        self.upvalues.clear();
    }

    /// Look up a value by raw byte key.
    #[inline]
    #[must_use]
    pub fn get(&self, key: &[u8]) -> Option<&JitPersistentVal> {
        self.kv.get(key)
    }

    /// Look up a value by string key.
    #[inline]
    #[must_use]
    pub fn get_str(&self, key: &str) -> Option<&JitPersistentVal> {
        self.kv.get(key.as_bytes())
    }

    /// Insert or remove (`Nil`) a value under `key`.
    #[inline]
    pub fn set(&mut self, key: Vec<u8>, val: JitPersistentVal) {
        if val.is_nil() {
            self.kv.remove(&key);
        } else {
            self.kv.insert(key, val);
        }
    }

    /// Insert or remove (`Nil`) a value under a string key.
    #[inline]
    pub fn set_str(&mut self, key: &str, val: JitPersistentVal) {
        self.set(key.as_bytes().to_vec(), val);
    }

    /// Read an integer value at `key`, if present.
    #[inline]
    #[must_use]
    pub fn get_int(&self, key: &[u8]) -> Option<i64> {
        self.kv.get(key).and_then(JitPersistentVal::as_int)
    }

    /// Set an integer value at `key` without allocating when `key` is already present.
    #[inline]
    pub fn set_int(&mut self, key: Vec<u8>, val: i64) {
        if let Some(slot) = self.kv.get_mut(key.as_slice()) {
            *slot = JitPersistentVal::Int(val);
        } else {
            self.kv.insert(key, JitPersistentVal::Int(val));
        }
    }

    /// Set an integer value at a borrowed `key` slice without allocating when `key` is already present.
    #[inline]
    pub fn set_int_slice(&mut self, key: &[u8], val: i64) {
        if let Some(slot) = self.kv.get_mut(key) {
            *slot = JitPersistentVal::Int(val);
        } else {
            self.kv.insert(key.to_vec(), JitPersistentVal::Int(val));
        }
    }

    /// Set a byte-string value at a borrowed `key` slice without allocating when `key` or `Bytes` capacity already exists.
    #[inline]
    pub fn set_bytes_slice(&mut self, key: &[u8], val: &[u8]) {
        if let Some(slot) = self.kv.get_mut(key) {
            if let JitPersistentVal::Bytes(existing) = slot {
                existing.clear();
                existing.extend_from_slice(val);
            } else {
                *slot = JitPersistentVal::Bytes(val.to_vec());
            }
        } else {
            self.kv.insert(key.to_vec(), JitPersistentVal::Bytes(val.to_vec()));
        }
    }

    /// Increment an integer at `key` by `delta` (initializing missing/non-int keys to `0`) and return the new value.
    #[inline]
    pub fn inc_int(&mut self, key: &[u8], delta: i64) -> i64 {
        if let Some(slot) = self.kv.get_mut(key) {
            let next = slot.as_int().unwrap_or(0).wrapping_add(delta);
            *slot = JitPersistentVal::Int(next);
            next
        } else {
            self.kv.insert(key.to_vec(), JitPersistentVal::Int(delta));
            delta
        }
    }
}

/// Hydrate a [`JitPersistentVal`] into `arena`, returning its 64-bit tagged `DynVal`.
pub fn hydrate_val_into_arena(arena: &mut GeneralHostArena, val: &JitPersistentVal) -> u64 {
    hydrate_val_inner(arena, val, 0, false)
}

fn hydrate_val_inner(
    arena: &mut GeneralHostArena,
    val: &JitPersistentVal,
    depth: usize,
    track_dirty: bool,
) -> u64 {
    if depth > MAX_PERSIST_TABLE_DEPTH || arena.oom_raised {
        return DYN_NIL;
    }
    match val {
        JitPersistentVal::Nil => DYN_NIL,
        JitPersistentVal::Bool(b) => {
            if *b {
                DYN_TRUE
            } else {
                DYN_FALSE
            }
        }
        JitPersistentVal::Int(i) => arena.alloc_int(*i),
        JitPersistentVal::Float(f) => arena.alloc_float(*f),
        JitPersistentVal::Bytes(b) => {
            if b.len() == 1 {
                arena.alloc_single_byte(b[0])
            } else if b.len() <= 64 {
                if let Some(sid) = arena.find_const_str_id(b) {
                    super::general::make_tagged(KIND_STR, sid)
                } else {
                    arena.alloc_bytes(b)
                }
            } else {
                arena.alloc_bytes(b)
            }
        }
        JitPersistentVal::Table { array, map } => {
            if depth >= MAX_PERSIST_TABLE_DEPTH {
                return DYN_NIL;
            }
            let (tid, tval) = arena.alloc_table();
            if tval == DYN_NIL {
                return DYN_NIL;
            }
            let arr_take = array.len().min(MAX_PERSIST_TABLE_ENTRIES);
            let map_take = map.len().min(MAX_PERSIST_TABLE_ENTRIES);
            arena.reset_hydrated_table_storage(tid, arr_take, map_take);
            for elem in array.iter().take(arr_take) {
                let hval = hydrate_val_inner(arena, elem, depth + 1, track_dirty);
                arena.push_hydrated_array_elem(tid, hval);
            }
            for (k, v) in map.iter().take(map_take) {
                let Some(tkey) = persistent_key_to_table_key(arena, k) else {
                    continue;
                };
                let hval = hydrate_val_inner(arena, v, depth + 1, track_dirty);
                if hval != DYN_NIL {
                    arena.insert_hydrated_table_entry(tid, tkey, hval);
                }
            }
            arena.finalize_hydrated_table(tid);
            if track_dirty {
                arena.arm_table_dirty_tracking(tid);
            }
            tval
        }
    }
}

#[inline]
fn persistent_key_to_table_key(
    arena: &mut GeneralHostArena,
    key: &JitPersistentKey,
) -> Option<JitTableKey> {
    match key {
        JitPersistentKey::Int(i) => Some(JitTableKey::Int(*i)),
        JitPersistentKey::Bool(b) => Some(JitTableKey::Bool(*b)),
        JitPersistentKey::FloatBits(bits) => {
            let f = f64::from_bits(*bits);
            if f.is_nan() {
                return None;
            }
            if let Some(i) = exact_f64_to_i64(f) {
                return Some(JitTableKey::Int(i));
            }
            Some(JitTableKey::FloatBits(if f == 0.0 { 0.0f64.to_bits() } else { f.to_bits() }))
        }
        JitPersistentKey::Bytes(b) => {
            if let Some(sid) = arena.find_const_str_id(b) {
                return Some(JitTableKey::Str(sid));
            }
            let s_val = arena.alloc_bytes(b);
            if arena.oom_raised {
                return None;
            }
            let sid = decode_tag(s_val).map_or(0, |(_, idx)| idx);
            Some(JitTableKey::Str(sid))
        }
    }
}

/// Overlay non-serializable closure/thread entries and metatable from a seeded preamble template
/// table onto a freshly hydrated working table without mutating the template table.
fn overlay_template_closures_and_mt(
    arena: &mut GeneralHostArena,
    hydrated_val: u64,
    template_val: u64,
    depth: usize,
    track_dirty: bool,
) {
    if depth >= MAX_PERSIST_TABLE_DEPTH {
        return;
    }
    let (Some((KIND_TABLE, dst_tid)), Some((KIND_TABLE, tmpl_tid))) =
        (decode_tag(hydrated_val), decode_tag(template_val))
    else {
        return;
    };
    if dst_tid == tmpl_tid
        || (dst_tid as usize) >= arena.tables_len
        || (tmpl_tid as usize) >= arena.tables.len()
    {
        return;
    }
    let tmpl_mt = arena.tables[tmpl_tid as usize].metatable;
    let tmpl_arr_len = arena.tables[tmpl_tid as usize].array.len().min(MAX_PERSIST_TABLE_ENTRIES);
    for i in 0..tmpl_arr_len {
        let elem = arena.tables[tmpl_tid as usize].array[i];
        match decode_tag(elem) {
            Some((KIND_CLOSURE | KIND_THREAD, _)) => {
                if arena.tables[dst_tid as usize].array.len() <= i {
                    arena.tables[dst_tid as usize].array.resize(i + 1, DYN_NIL);
                }
                let int_key = (i as i64) + 1;
                if arena.tables[dst_tid as usize].array[i] == DYN_NIL
                    && arena.table_map_get(dst_tid, JitTableKey::Int(int_key)) == DYN_NIL
                {
                    arena.tables[dst_tid as usize].array[i] = elem;
                }
            }
            Some((KIND_TABLE, _)) => {
                let int_key = (i as i64) + 1;
                let dst_child = arena.tables[dst_tid as usize]
                    .array
                    .get(i)
                    .copied()
                    .filter(|&v| v != DYN_NIL)
                    .unwrap_or_else(|| arena.table_map_get(dst_tid, JitTableKey::Int(int_key)));
                if matches!(decode_tag(dst_child), Some((KIND_TABLE, _))) {
                    overlay_template_closures_and_mt(
                        arena,
                        dst_child,
                        elem,
                        depth + 1,
                        track_dirty,
                    );
                }
            }
            _ => {}
        }
    }
    let tmpl_map_len = arena.tables[tmpl_tid as usize].map.len();
    for i in 0..tmpl_map_len {
        let entry = arena.tables[tmpl_tid as usize].map[i];
        if entry.val == DYN_NIL {
            continue;
        }
        let tkey = arena.decode_map_key(entry.key);
        match decode_tag(entry.val) {
            Some((KIND_CLOSURE | KIND_THREAD, _)) => {
                if arena.table_map_get(dst_tid, tkey) == DYN_NIL {
                    arena.table_map_set(dst_tid, tkey, entry.val);
                    if let JitTableKey::Str(sid) = tkey {
                        arena.update_table_mm_cache(dst_tid, sid, entry.val);
                    }
                }
            }
            Some((KIND_TABLE, _)) => {
                let dst_child = arena.table_map_get(dst_tid, tkey);
                if matches!(decode_tag(dst_child), Some((KIND_TABLE, _))) {
                    overlay_template_closures_and_mt(
                        arena,
                        dst_child,
                        entry.val,
                        depth + 1,
                        track_dirty,
                    );
                }
            }
            _ => {}
        }
    }
    if let Some(mt_id) = tmpl_mt {
        if arena.tables[dst_tid as usize].metatable.is_none() {
            arena.tables[dst_tid as usize].metatable = Some(mt_id);
            arena.mark_table_as_metatable(mt_id);
        }
    }
    arena.finalize_hydrated_table(dst_tid);
    if track_dirty {
        arena.arm_table_dirty_tracking(dst_tid);
    }
}

fn instantiate_pristine_upval(arena: &mut GeneralHostArena, idx: usize) -> u64 {
    let tmpl = arena.seeded_upvalues.get(idx).copied().unwrap_or(DYN_NIL);
    if !matches!(decode_tag(tmpl), Some((KIND_TABLE, _))) {
        return tmpl;
    }
    let Some(pristine) = arena.pristine_persistent_upvalues.get(idx).cloned() else {
        return tmpl;
    };
    let hv = hydrate_val_inner(arena, &pristine, 0, false);
    overlay_template_closures_and_mt(arena, hv, tmpl, 0, false);
    hv
}

/// Maximum visited nodes when exporting structured tables from `GeneralHostArena` (`16,384`).
pub const MAX_EXPORT_NODES: usize = 16_384;

/// Export a 64-bit tagged `DynVal` from `arena` into a [`JitPersistentVal`].
#[must_use]
pub fn export_val_from_arena(arena: &GeneralHostArena, v: u64, depth: usize) -> JitPersistentVal {
    let mut budget = MAX_EXPORT_NODES;
    export_val_from_arena_bounded(arena, v, depth, &mut budget)
}

fn export_val_from_arena_bounded(
    arena: &GeneralHostArena,
    v: u64,
    depth: usize,
    budget: &mut usize,
) -> JitPersistentVal {
    if *budget == 0 {
        return JitPersistentVal::Nil;
    }
    *budget -= 1;
    match decode_dyn(v) {
        DecodedDynVal::Int48(i) => JitPersistentVal::Int(i),
        DecodedDynVal::Float(f) => JitPersistentVal::Float(f),
        DecodedDynVal::Tag(KIND_BOXED_INT, idx) => arena
            .boxed_ints
            .get(idx as usize)
            .copied()
            .map_or(JitPersistentVal::Nil, JitPersistentVal::Int),
        DecodedDynVal::Tag(KIND_NIL, _) => JitPersistentVal::Nil,
        DecodedDynVal::Tag(KIND_BOOL, b) => JitPersistentVal::Bool(b != 0),
        DecodedDynVal::Tag(KIND_STR, idx) => {
            let bytes = arena.strings.get(idx as usize).map_or_else(Vec::new, Clone::clone);
            JitPersistentVal::Bytes(bytes)
        }
        DecodedDynVal::Tag(KIND_TABLE, tid) => {
            if depth >= MAX_PERSIST_TABLE_DEPTH {
                return JitPersistentVal::Nil;
            }
            let Some(tbl) = arena.tables.get(tid as usize) else {
                return JitPersistentVal::Nil;
            };
            let live_arr_len =
                tbl.array.iter().rposition(|&e| e != DYN_NIL).map_or(0, |last| last + 1);
            let arr_take = live_arr_len.min(MAX_PERSIST_TABLE_ENTRIES).min(*budget);
            let mut array = Vec::with_capacity(arr_take);
            for &elem in tbl.array.iter().take(arr_take) {
                if *budget == 0 {
                    break;
                }
                array.push(export_val_from_arena_bounded(arena, elem, depth + 1, budget));
            }
            while array.last() == Some(&JitPersistentVal::Nil) {
                array.pop();
            }
            let map_take = tbl.map.len().min(MAX_PERSIST_TABLE_ENTRIES).min(*budget);
            let mut map = Vec::with_capacity(map_take);
            for entry in tbl.map.iter().take(map_take) {
                if *budget == 0 {
                    break;
                }
                if entry.val == DYN_NIL {
                    continue;
                }
                let pkey = match arena.decode_map_key(entry.key) {
                    JitTableKey::Int(i) => JitPersistentKey::Int(i),
                    JitTableKey::Bool(b) => JitPersistentKey::Bool(b),
                    JitTableKey::FloatBits(bits) => JitPersistentKey::FloatBits(bits),
                    JitTableKey::Str(sid) => {
                        let b = arena.strings.get(sid as usize).map_or_else(Vec::new, Clone::clone);
                        JitPersistentKey::Bytes(b)
                    }
                    JitTableKey::Table(_)
                    | JitTableKey::Closure(_)
                    | JitTableKey::Thread(_)
                    | JitTableKey::UserData(_) => {
                        continue;
                    }
                };
                let pval = export_val_from_arena_bounded(arena, entry.val, depth + 1, budget);
                if !pval.is_nil() {
                    map.push((pkey, pval));
                }
            }
            if map.len() > 1 {
                map.sort_unstable_by(|a, b| a.0.cmp(&b.0));
            }
            JitPersistentVal::Table { array, map }
        }
        DecodedDynVal::Tag(_, _) => JitPersistentVal::Nil,
    }
}

fn overlay_persistent_upvals_from_state(
    arena: &mut GeneralHostArena,
    cross_call_state: Option<&JitStateMap>,
    count: usize,
) {
    arena.hydrated_upval_tags.clear();
    if let Some(state) = cross_call_state.filter(|s| !s.upvalues.is_empty()) {
        let overlay_n = state.upvalues.len().min(count);
        let record_tags = state.upvalues.len() == count;
        if record_tags {
            arena.hydrated_upval_tags.reserve(count);
        }
        for idx in 0..count {
            let tmpl = arena.seeded_upvalues.get(idx).copied().unwrap_or(DYN_NIL);
            let hv = if idx < overlay_n {
                let raw = hydrate_val_inner(arena, &state.upvalues[idx], 0, true);
                overlay_template_closures_and_mt(arena, raw, tmpl, 0, true);
                raw
            } else {
                instantiate_pristine_upval(arena, idx)
            };
            arena.upvalues[idx] = hv;
            if record_tags {
                arena.hydrated_upval_tags.push(hv);
            }
        }
    } else {
        for idx in 0..count {
            arena.upvalues[idx] = instantiate_pristine_upval(arena, idx);
        }
    }
}

/// Hydrate persistent preamble upvalues from `cross_call_state` into `arena.upvalues` before execution.
pub fn hydrate_preamble_upvalues(
    arena: &mut GeneralHostArena,
    cross_call_state: Option<&JitStateMap>,
    num_persistent_upvalues: u32,
) {
    if num_persistent_upvalues == 0 {
        return;
    }
    let count = (num_persistent_upvalues as usize).min(arena.upvalues.len());
    let has_seeded = arena.seeded_num_upvalues.is_some()
        && arena.seeded_upvalues.len() >= arena.upval_remap.len();
    if !has_seeded {
        // Leave `preamble_hydrated = false` on the very first run so `IfPreambleNotHydrated`
        // captures pristine mutable initializers, hybrid module closure/metatable templates, and
        // any read-only tail before `jit_gen_finish_preamble_init` overlays `cross_call_state`.
        return;
    }
    overlay_persistent_upvals_from_state(arena, cross_call_state, count);
    arena.preamble_hydrated = true;
}

fn sync_cache_entries_into_map(
    arena: &GeneralHostArena,
    cache: &[(Vec<u8>, u64, bool)],
    dst_map: &mut JitStateMap,
) {
    for (key, val, explicitly_set) in cache {
        if !*explicitly_set && !arena.is_hydrated_table_dirty(*val) {
            continue;
        }
        if *val == DYN_NIL {
            dst_map.kv.remove(key);
        } else if let Some(i) = arena.get_int(*val) {
            dst_map.set_int_slice(key, i);
        } else if let Some((KIND_STR, idx)) = decode_tag(*val) {
            let src = arena.strings.get(idx as usize).map_or(&[][..], Vec::as_slice);
            dst_map.set_bytes_slice(key, src);
        } else {
            let exported = export_val_from_arena(arena, *val, 0);
            if exported.is_nil() {
                dst_map.kv.remove(key);
            } else if let Some(slot) = dst_map.kv.get_mut(key.as_slice()) {
                *slot = exported;
            } else {
                dst_map.kv.insert(key.clone(), exported);
            }
        }
    }
}

/// Export only mutated entries and dirty persistent preamble upvalues back to `JitStateMap`s.
pub fn sync_arena_states_on_exit(
    arena: &GeneralHostArena,
    cross_call_state: Option<&mut JitStateMap>,
    testcase_state: Option<&mut JitStateMap>,
    num_persistent_upvalues: u32,
) {
    if let Some(meta_state) = cross_call_state {
        if num_persistent_upvalues > 0 {
            let count = (num_persistent_upvalues as usize).min(arena.upvalues.len());
            if meta_state.upvalues.len() == count && arena.hydrated_upval_tags.len() == count {
                for idx in 0..count {
                    let cur = arena.upvalues[idx];
                    let orig = arena.hydrated_upval_tags[idx];
                    if cur == orig && !arena.is_hydrated_table_dirty(cur) {
                        continue;
                    }
                    meta_state.upvalues[idx] = export_val_from_arena(arena, cur, 0);
                }
            } else {
                meta_state.upvalues.clear();
                meta_state.upvalues.reserve(count);
                for &uval in &arena.upvalues[..count] {
                    meta_state.upvalues.push(export_val_from_arena(arena, uval, 0));
                }
            }
        }
        if arena.meta_dirty || arena.meta_has_live_table {
            sync_cache_entries_into_map(arena, &arena.meta_kv_cache, meta_state);
        }
    }
    if let Some(tc_state) = testcase_state {
        if arena.tc_dirty || arena.tc_has_live_table {
            sync_cache_entries_into_map(arena, &arena.tc_kv_cache, tc_state);
        }
        if arena.streams.ir_updated_this_call {
            if let Some(h) = arena.streams.last_buf_fnv1a {
                tc_state.set_int_slice(super::general::stream_codecs::RESERVED_TC_IR_HASH_KEY, h);
            } else {
                tc_state.kv.remove(super::general::stream_codecs::RESERVED_TC_IR_HASH_KEY);
            }
        }
    }
}

/// Tier-B runtime implementation for `luafl.meta_get(key [, default])` and `luafl.tc_get(key [, default])`.
pub(crate) fn exec_general_state_get(
    arena: &mut GeneralHostArena,
    host: &mut HostBufferContext<'_>,
    is_tc: bool,
    args: &[u64],
) -> u64 {
    let default_val = args.get(1).copied().unwrap_or(DYN_NIL);
    let Some(&key_val) = args.first() else {
        return default_val;
    };
    if key_val == DYN_NIL {
        return default_val;
    }
    if let Some(key_slice) = arena.get_bytes(key_val) {
        let cache = if is_tc { &arena.tc_kv_cache } else { &arena.meta_kv_cache };
        if let Some(&(_, cached_val, _)) = cache.iter().find(|(k, _, _)| k.as_slice() == key_slice)
        {
            return if cached_val == DYN_NIL { default_val } else { cached_val };
        }
    }
    let key_bytes = format_dyn_val_bytes(arena, key_val);
    let cache = if is_tc { &arena.tc_kv_cache } else { &arena.meta_kv_cache };
    if let Some(&(_, cached_val, _)) = cache.iter().find(|(k, _, _)| *k == key_bytes) {
        return if cached_val == DYN_NIL { default_val } else { cached_val };
    }
    let state_opt =
        if is_tc { host.testcase_state.as_deref() } else { host.cross_call_state.as_deref() };
    let Some(state_map) = state_opt else {
        return default_val;
    };
    let Some(persisted) = state_map.get(&key_bytes) else {
        if let Some((KIND_TABLE, tid)) = decode_tag(default_val) {
            arena.arm_table_dirty_tracking(tid);
            if is_tc {
                arena.tc_has_live_table = true;
                arena.tc_dirty = true;
                arena.tc_kv_cache.push((key_bytes, default_val, true));
            } else {
                arena.meta_has_live_table = true;
                arena.meta_dirty = true;
                arena.meta_kv_cache.push((key_bytes, default_val, true));
            }
        }
        return default_val;
    };
    let hydrated = hydrate_val_inner(arena, persisted, 0, true);
    if matches!(decode_tag(hydrated), Some((KIND_TABLE, _))) {
        if is_tc {
            arena.tc_has_live_table = true;
        } else {
            arena.meta_has_live_table = true;
        }
    }
    if is_tc {
        arena.tc_kv_cache.push((key_bytes, hydrated, false));
    } else {
        arena.meta_kv_cache.push((key_bytes, hydrated, false));
    }
    hydrated
}

/// Tier-B runtime implementation for `luafl.meta_set(key, val)` and `luafl.tc_set(key, val)`.
pub(crate) fn exec_general_state_set(
    arena: &mut GeneralHostArena,
    is_tc: bool,
    args: &[u64],
) -> u64 {
    let Some(&key_val) = args.first() else {
        return DYN_NIL;
    };
    if key_val == DYN_NIL {
        return DYN_NIL;
    }
    let val = args.get(1).copied().unwrap_or(DYN_NIL);
    if matches!(decode_tag(val), Some((KIND_TABLE, _))) {
        if is_tc {
            arena.tc_has_live_table = true;
        } else {
            arena.meta_has_live_table = true;
        }
    }
    if is_tc {
        arena.tc_dirty = true;
    } else {
        arena.meta_dirty = true;
    }
    if let Some((KIND_STR, sid)) = decode_tag(key_val) {
        if let Some(key_slice) = arena.strings.get(sid as usize) {
            let cache = if is_tc { &mut arena.tc_kv_cache } else { &mut arena.meta_kv_cache };
            if let Some(entry) =
                cache.iter_mut().find(|(k, _, _)| k.as_slice() == key_slice.as_slice())
            {
                entry.1 = val;
                entry.2 = true;
                return val;
            }
        }
    }
    let key_bytes = format_dyn_val_bytes(arena, key_val);
    let cache = if is_tc { &mut arena.tc_kv_cache } else { &mut arena.meta_kv_cache };
    if let Some(entry) = cache.iter_mut().find(|(k, _, _)| *k == key_bytes) {
        entry.1 = val;
        entry.2 = true;
    } else {
        cache.push((key_bytes, val, true));
    }
    val
}

/// Tier-B runtime implementation for `luafl.meta_inc(key [, delta])` and `luafl.tc_inc(key [, delta])`.
pub(crate) fn exec_general_state_inc(
    arena: &mut GeneralHostArena,
    host: &mut HostBufferContext<'_>,
    is_tc: bool,
    args: &[u64],
) -> u64 {
    let Some(&key_val) = args.first() else {
        return arena.alloc_int(0);
    };
    let delta = args.get(1).and_then(|&v| coerce_to_int(arena, v)).unwrap_or(1);
    let cur_val = exec_general_state_get(arena, host, is_tc, &[key_val]);
    let cur_int = coerce_to_int(arena, cur_val).unwrap_or(0);
    let next_int = cur_int.wrapping_add(delta);
    let boxed = arena.alloc_int(next_int);
    exec_general_state_set(arena, is_tc, &[key_val, boxed])
}

/// Reloc-free `extern "C"` helper for Tier-A scalar state operations (`MutatorExpr::StateOp`).
///
/// `packed_op_key` encodes `(op as u64) << 32 | (key_const_idx as u64)`.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) extern "C" fn jit_host_state_op(
    ctx_ptr: *mut JitMutatorContext,
    packed_op_key: u64,
    arg: i64,
) -> i64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some(ctx) = (unsafe { ctx_ptr.as_mut() }) else {
        return arg;
    };
    // SAFETY: `ctx.host_ptr` points to the live stack `HostBufferContext` for this JIT invocation.
    let Some(host) = (unsafe { ctx.host_ptr.cast::<HostBufferContext<'_>>().as_mut() }) else {
        return arg;
    };
    let op = (packed_op_key >> 32) as u8;
    let key_idx = (packed_op_key & 0xFFFF_FFFF) as usize;
    let Some(key_bytes) = host.constants.get(key_idx) else {
        return arg;
    };
    let is_tc = matches!(op, STATE_OP_TC_GET | STATE_OP_TC_SET | STATE_OP_TC_INC);
    let state_opt = if is_tc {
        host.testcase_state.as_deref_mut()
    } else {
        host.cross_call_state.as_deref_mut()
    };
    let Some(state_map) = state_opt else {
        return match op {
            STATE_OP_META_INC | STATE_OP_TC_INC => arg,
            _ => arg,
        };
    };
    match op {
        STATE_OP_META_GET | STATE_OP_TC_GET => state_map.get_int(key_bytes).unwrap_or(arg),
        STATE_OP_META_SET | STATE_OP_TC_SET => {
            state_map.set_int_slice(key_bytes, arg);
            arg
        }
        STATE_OP_META_INC | STATE_OP_TC_INC => state_map.inc_int(key_bytes, arg),
        _ => arg,
    }
}

/// Snapshot read-only preamble objects and pristine persistent templates after one-time init,
/// then instantiate dynamic persistent upvalues above `const_tables_count` and clamp any overlay
/// strictly to `[0..arena.num_persistent_upvalues)`.
pub(crate) extern "C" fn jit_gen_finish_preamble_init(ctx_ptr: *mut JitMutatorContext) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, host, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return;
    };
    if ctx.status == 0 && !arena.preamble_hydrated && !arena.oom_raised {
        arena.const_str_count = arena.strings_len;
        arena.sync_const_str_hashes();
        arena.const_tables_count = arena.tables_len;
        arena.const_closures_count = arena.closures.len();
        arena.const_boxed_ints_count = arena.boxed_ints.len();
        arena.seeded_upvalues.clear();
        arena.seeded_upvalues.extend_from_slice(&arena.upvalues);
        arena.seeded_num_upvalues = Some(arena.upval_remap.len() as u32);
        arena.const_global_env_table_id = arena.global_env_table_id;
        for tid in 0..arena.const_tables_count {
            arena.arm_table_dirty_tracking(tid as u32);
        }
        let p_count = arena.num_persistent_upvalues.min(arena.upvalues.len());
        arena.pristine_persistent_upvalues.clear();
        arena.pristine_persistent_upvalues.reserve(p_count);
        for idx in 0..p_count {
            let pv = export_val_from_arena(arena, arena.upvalues[idx], 0);
            arena.pristine_persistent_upvalues.push(pv);
        }
        if p_count > 0 {
            overlay_persistent_upvals_from_state(arena, host.cross_call_state.as_deref(), p_count);
        }
        arena.preamble_hydrated = true;
        ctx.sync_arena_descriptors(arena);
        ctx.check_arena_oom(arena);
    }
}

mod preamble_analysis;
pub use preamble_analysis::{
    collect_mutated_preamble_locals, is_cacheable_readonly_preamble, preamble_has_mutable_state,
    script_has_mutable_preamble_state, script_mutated_preamble_locals,
};

#[cfg(test)]
mod tests;
