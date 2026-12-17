//! Bounded per-call arena capacity trimming and associative LRU arena pool selection
//! for [`super::GeneralHostArena`].

use super::{
    GeneralHostArena, MAX_COMPACT_STR_SLOT_CAP, MAX_COMPACT_TABLE_ARRAY_CAP,
    MAX_COMPACT_TABLE_MAP_CAP, MAX_LARGE_DYNAMIC_STR_SLOTS, MAX_LARGE_DYNAMIC_TABLE_SLOTS,
    MAX_RETAINED_DYNAMIC_STR_SLOTS, MAX_RETAINED_DYNAMIC_TABLE_SLOTS, MAX_RETAINED_FMT_SCRATCH_CAP,
    MAX_RETAINED_STR_SLOT_CAP, MAX_RETAINED_TABLE_ARRAY_CAP, MAX_RETAINED_TABLE_MAP_CAP,
};

/// Maximum open-addressed bucket capacity retained per dynamic [`super::JitTable`] across arena resets.
pub const MAX_RETAINED_TABLE_INDEX_CAP: usize = 1_024;

/// Hysteresis multiplier (`2x`) preventing repeated malloc/free churn when dynamic buffers
/// fluctuate slightly above their steady-state retention target.
const ARENA_TRIM_HYSTERESIS_FACTOR: usize = 2;

/// Enforce two-tier hot/compact `Vec` capacity bounds across only touched dynamic slots.
pub(super) fn trim_arena_dynamic_capacities(
    arena: &mut GeneralHostArena,
    prev_strs_len: usize,
    prev_tables_len: usize,
    mutator_swapped: bool,
) {
    let keep_strs = arena.const_str_count.saturating_add(MAX_RETAINED_DYNAMIC_STR_SLOTS);
    if arena.strings.len() > keep_strs {
        arena.strings.truncate(keep_strs);
        arena.str_descs.truncate(keep_strs);
    }
    if arena.dyn_str_hashes.len() > MAX_RETAINED_DYNAMIC_STR_SLOTS {
        arena.dyn_str_hashes.truncate(MAX_RETAINED_DYNAMIC_STR_SLOTS);
    }
    let str_scan_end = if mutator_swapped || arena.strings.len() != arena.trimmed_strs_len {
        arena.strings.len()
    } else {
        prev_strs_len.min(arena.strings.len())
    };
    if arena.const_str_count < str_scan_end {
        for (i, slot) in arena.strings[arena.const_str_count..str_scan_end].iter_mut().enumerate() {
            let cap_lim = if i < MAX_LARGE_DYNAMIC_STR_SLOTS {
                MAX_RETAINED_STR_SLOT_CAP
            } else {
                MAX_COMPACT_STR_SLOT_CAP
            };
            if slot.capacity() > cap_lim.saturating_mul(ARENA_TRIM_HYSTERESIS_FACTOR) {
                slot.clear();
                if slot.capacity() > arena.fmt_scratch.capacity()
                    && slot.capacity() <= MAX_RETAINED_FMT_SCRATCH_CAP
                {
                    arena.fmt_scratch.clear();
                    core::mem::swap(slot, &mut arena.fmt_scratch);
                }
                if slot.capacity() > cap_lim.saturating_mul(ARENA_TRIM_HYSTERESIS_FACTOR) {
                    slot.shrink_to(cap_lim);
                }
            }
        }
    }
    arena.trimmed_strs_len = arena.strings.len();

    let keep_tbls = arena.const_tables_count.saturating_add(MAX_RETAINED_DYNAMIC_TABLE_SLOTS);
    if arena.tables.len() > keep_tbls {
        arena.tables.truncate(keep_tbls);
        arena.table_headers.truncate(keep_tbls);
    }
    let tbl_scan_end = if mutator_swapped || arena.tables.len() != arena.trimmed_tables_len {
        arena.tables.len()
    } else {
        prev_tables_len.min(arena.tables.len())
    };
    if arena.const_tables_count < tbl_scan_end {
        for (i, tbl) in arena.tables[arena.const_tables_count..tbl_scan_end].iter_mut().enumerate()
        {
            let (arr_lim, map_lim, idx_lim) = if i < MAX_LARGE_DYNAMIC_TABLE_SLOTS {
                (
                    MAX_RETAINED_TABLE_ARRAY_CAP,
                    MAX_RETAINED_TABLE_MAP_CAP,
                    MAX_RETAINED_TABLE_INDEX_CAP,
                )
            } else {
                (
                    MAX_COMPACT_TABLE_ARRAY_CAP,
                    MAX_COMPACT_TABLE_MAP_CAP,
                    MAX_COMPACT_TABLE_MAP_CAP * 2,
                )
            };
            if tbl.array.capacity() > arr_lim.saturating_mul(ARENA_TRIM_HYSTERESIS_FACTOR) {
                tbl.array.clear();
                tbl.array.shrink_to(arr_lim);
            }
            if tbl.map.capacity() > map_lim.saturating_mul(ARENA_TRIM_HYSTERESIS_FACTOR) {
                tbl.map.clear();
                tbl.map.shrink_to(map_lim);
            }
            if tbl.map_index.capacity() > idx_lim.saturating_mul(ARENA_TRIM_HYSTERESIS_FACTOR) {
                tbl.map_index.clear();
                tbl.map_index.shrink_to(idx_lim);
            }
        }
    }
    arena.trimmed_tables_len = arena.tables.len();

    if arena.fmt_scratch.capacity()
        > MAX_RETAINED_FMT_SCRATCH_CAP.saturating_mul(ARENA_TRIM_HYSTERESIS_FACTOR)
    {
        arena.fmt_scratch.clear();
        arena.fmt_scratch.shrink_to(MAX_RETAINED_FMT_SCRATCH_CAP);
    }
}

/// Select an associative LRU [`GeneralHostArena`] slot for `instance_id` without modulo eviction thrashing.
#[inline]
#[must_use]
pub fn select_general_arena_slot(arenas: &[GeneralHostArena], instance_id: u64) -> usize {
    if arenas.is_empty() {
        return 0;
    }
    let fast_slot = (instance_id as usize) & (arenas.len() - 1);
    if arenas[fast_slot].seeded_mutator_id == instance_id {
        return fast_slot;
    }
    if let Some(pos) = arenas.iter().position(|a| a.seeded_mutator_id == instance_id) {
        return pos;
    }
    arenas
        .iter()
        .enumerate()
        .min_by_key(|(_, a)| a.last_used_tick)
        .map_or(fast_slot, |(idx, _)| idx)
}
