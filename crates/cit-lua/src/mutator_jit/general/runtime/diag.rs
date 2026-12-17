//! Compact Lua 5.4 runtime error provenance hints (`global`, `local`, `upvalue`, `field`,
//! `method`, `metamethod`), `__name` metatable object type names, method-call `bad self` / `#1`
//! argument shifting, and cold-path `_G` / `package.loaded` global builtin name discovery.

use std::borrow::Cow;

use super::super::fast_types::BUILTIN_CLOSURE_BIT;
use super::super::metatables::{get_metamethod, raw_table_get_by_bytes};
use super::super::vm_meta::{unpack_frame_entry, FRAME_TAG_BUILTIN_BIT, FRAME_TAG_HOST_BIT};
use super::super::{decode_tag, make_tagged, GeneralHostArena, KIND_CLOSURE, KIND_STR, KIND_TABLE};
use super::dyn_val_type_name;
use crate::jit::mutator_jit::JitMutatorContext;

/// No source provenance hint.
pub(crate) const DIAG_NONE: u32 = 0;
/// Provenance kind: global variable lookup (`global 'x'`).
pub(crate) const DIAG_GLOBAL: u32 = 1;
/// Provenance kind: local variable (`local 'a'`).
pub(crate) const DIAG_LOCAL: u32 = 2;
/// Provenance kind: captured upvalue (`upvalue 'b'`).
pub(crate) const DIAG_UPVALUE: u32 = 3;
/// Provenance kind: table field (`field 'f'`).
pub(crate) const DIAG_FIELD: u32 = 4;
/// Provenance kind: method call receiver/callee (`method 'm'`).
pub(crate) const DIAG_METHOD: u32 = 5;

const DIAG_KIND_SHIFT: u32 = 28;
const DIAG_SID_MASK: u32 = 0x0FFF_FFFF;

/// Pack `(kind, const_str_id)` into one 32-bit half of `ctx.diag_hint`.
#[inline]
#[must_use]
pub(crate) const fn pack_diag_half(kind: u32, sid: u32) -> u32 {
    if kind == DIAG_NONE || sid > DIAG_SID_MASK {
        0
    } else {
        ((kind & 0xF) << DIAG_KIND_SHIFT) | (sid & DIAG_SID_MASK)
    }
}

/// Unpack `(kind, const_str_id)` from one 32-bit half of `ctx.diag_hint`.
#[inline]
#[must_use]
pub(crate) const fn unpack_diag_half(half: u32) -> (u32, u32) {
    ((half >> DIAG_KIND_SHIFT) & 0xF, half & DIAG_SID_MASK)
}

/// Pack two operand provenance halves `(lhs_or_primary, rhs)` into one `u64`.
#[inline]
#[must_use]
pub(crate) const fn pack_diag_pair(h0: u32, h1: u32) -> u64 {
    (h0 as u64) | ((h1 as u64) << 32)
}

/// Unpack `(lhs_or_primary, rhs)` from a packed `u64` diagnostic hint word.
#[inline]
#[must_use]
pub(crate) const fn unpack_diag_pair(word: u64) -> (u32, u32) {
    (word as u32, (word >> 32) as u32)
}

/// Remap both constant-string IDs inside a packed `SetDiag` word via `const_map`.
#[must_use]
pub(crate) fn rebase_diag_pair(word: u64, const_map: &[u32]) -> u64 {
    let remap = |half: u32| -> u32 {
        let (kind, sid) = unpack_diag_half(half);
        if kind == DIAG_NONE {
            return 0;
        }
        const_map.get(sid as usize).copied().map_or(0, |mapped| pack_diag_half(kind, mapped))
    };
    let (h0, h1) = unpack_diag_pair(word);
    pack_diag_pair(remap(h0), remap(h1))
}

/// Remap both constant-string IDs inside a packed `SetDiag` word via a closure `f`.
pub(crate) fn map_diag_pair(word: u64, mut f: impl FnMut(u32) -> u32) -> u64 {
    let mut map_half = |half: u32| -> u32 {
        let (kind, sid) = unpack_diag_half(half);
        if kind == DIAG_NONE {
            0
        } else {
            pack_diag_half(kind, f(sid))
        }
    };
    let (h0, h1) = unpack_diag_pair(word);
    let m0 = map_half(h0);
    let m1 = map_half(h1);
    pack_diag_pair(m0, m1)
}

/// Return `true` when the active `diag_hint` represents a method (`:`) call site.
#[inline]
#[must_use]
pub(crate) const fn is_method_diag_hint(word: u64) -> bool {
    unpack_diag_half(word as u32).0 == DIAG_METHOD
}

/// Format `" (global 'x')"` / `" (local 'a')"` / etc., or `""` when `half == 0`.
#[must_use]
pub(crate) fn format_diag_suffix(arena: &GeneralHostArena, half: u32) -> String {
    let (kind, sid) = unpack_diag_half(half);
    let label = match kind {
        DIAG_GLOBAL => "global",
        DIAG_LOCAL => "local",
        DIAG_UPVALUE => "upvalue",
        DIAG_FIELD => "field",
        DIAG_METHOD => "method",
        _ => return String::new(),
    };
    let Some(bytes) = arena.try_str_bytes(sid) else {
        return String::new();
    };
    let name = String::from_utf8_lossy(bytes);
    format!(" ({label} '{name}')")
}

/// Return the Lua 5.4 diagnostic object type name (`luaT_objtypename` / `luaL_typeerror`),
/// honoring a string `__name` field in `val`'s metatable when present.
#[must_use]
pub(crate) fn dyn_val_diag_type_name(arena: &GeneralHostArena, val: u64) -> Cow<'_, str> {
    if let Some(name_val) = get_metamethod(arena, val, b"__name") {
        if let Some((KIND_STR, sid)) = decode_tag(name_val) {
            if let Some(bytes) = arena.try_str_bytes(sid) {
                return String::from_utf8_lossy(bytes);
            }
        }
    }
    Cow::Borrowed(dyn_val_type_name(arena, val))
}

/// Format a Lua 5.4 relational comparison type error (`two <T> values` vs `<T1> with <T2>`).
#[must_use]
pub(crate) fn format_compare_error(arena: &GeneralHostArena, lhs: u64, rhs: u64) -> String {
    let tl = dyn_val_diag_type_name(arena, lhs);
    let tr = dyn_val_diag_type_name(arena, rhs);
    if tl == tr {
        format!("attempt to compare two {tl} values")
    } else {
        format!("attempt to compare {tl} with {tr}")
    }
}

/// Search `_G` (and 1-level module tables inside `_G` and `package.loaded`) for `target`,
/// mirroring Lua 5.4 `pushglobalfuncname` on the cold argument-error path.
#[must_use]
pub(crate) fn lookup_global_func_name(arena: &GeneralHostArena, target: u64) -> Option<String> {
    let gid = arena.global_env_table_id?;
    if let Some(found) = search_table_for_func(arena, gid, target, None) {
        return Some(found);
    }
    let pkg_loaded =
        arena.vm_modules.as_ref().and_then(|vm| vm.package_table_id).and_then(
            |pid| match decode_tag(raw_table_get_by_bytes(arena, pid, b"loaded")) {
                Some((KIND_TABLE, lid)) => Some(lid),
                _ => None,
            },
        );
    if let Some(lid) = pkg_loaded {
        return search_nested_tables_for_func(arena, lid, target, gid);
    }
    None
}

fn search_table_for_func(
    arena: &GeneralHostArena,
    tid: u32,
    target: u64,
    skip_tid: Option<u32>,
) -> Option<String> {
    let tbl = arena.tables.get(tid as usize)?;
    for entry in &tbl.map {
        if entry.val == target {
            if let Some((KIND_STR, sid)) = decode_tag(entry.key) {
                if let Some(bytes) = arena.try_str_bytes(sid) {
                    return Some(String::from_utf8_lossy(bytes).into_owned());
                }
            }
        }
    }
    search_nested_tables_for_func(arena, tid, target, skip_tid.unwrap_or(tid))
}

fn search_nested_tables_for_func(
    arena: &GeneralHostArena,
    root_tid: u32,
    target: u64,
    skip_tid: u32,
) -> Option<String> {
    let root = arena.tables.get(root_tid as usize)?;
    for entry in &root.map {
        let Some((KIND_STR, mod_sid)) = decode_tag(entry.key) else {
            continue;
        };
        let Some((KIND_TABLE, sub_tid)) = decode_tag(entry.val) else {
            continue;
        };
        if sub_tid == root_tid || sub_tid == skip_tid {
            continue;
        }
        let Some(mod_bytes) = arena.try_str_bytes(mod_sid) else {
            continue;
        };
        if mod_bytes == b"_G" {
            continue;
        }
        let Some(sub_tbl) = arena.tables.get(sub_tid as usize) else {
            continue;
        };
        for sub_entry in &sub_tbl.map {
            if sub_entry.val == target {
                if let Some((KIND_STR, fn_sid)) = decode_tag(sub_entry.key) {
                    if let Some(fn_bytes) = arena.try_str_bytes(fn_sid) {
                        let m = String::from_utf8_lossy(mod_bytes);
                        let f = String::from_utf8_lossy(fn_bytes);
                        return Some(format!("{m}.{f}"));
                    }
                }
            }
        }
    }
    None
}

/// Format a Lua 5.4 builtin argument error honoring method-call `bad self` / `#1` index shifting
/// and cold-path global function lookup (`'table.sort'`, `'collectgarbage'`, `'setmetatable'`).
#[must_use]
pub(crate) fn format_bad_arg_error(
    ctx: &JitMutatorContext,
    arena: &GeneralHostArena,
    idx: usize,
    default_fname: &str,
    detail: &str,
) -> String {
    if is_method_diag_hint(ctx.diag_hint) {
        return if idx == 0 {
            format!("calling '{default_fname}' on bad self ({detail})")
        } else {
            format!("bad argument #{idx} to '{default_fname}' ({detail})")
        };
    }
    let resolved = resolve_indirect_builtin_name(ctx, arena);
    let fname = resolved.as_deref().unwrap_or(default_fname);
    let arg_no = idx + 1;
    format!("bad argument #{arg_no} to '{fname}' ({detail})")
}

fn resolve_indirect_builtin_name(
    ctx: &JitMutatorContext,
    arena: &GeneralHostArena,
) -> Option<String> {
    if ctx.call_depth == 0 || ctx.diag_hint != 0 {
        return None;
    }
    let fidx = (ctx.call_depth - 1) as usize;
    let (tag, _) = unpack_frame_entry(*arena.frame_trace.get(fidx)?);
    if (tag & FRAME_TAG_HOST_BIT) == FRAME_TAG_HOST_BIT || (tag & FRAME_TAG_BUILTIN_BIT) == 0 {
        return None;
    }
    let bid = tag & !FRAME_TAG_BUILTIN_BIT;
    let target = make_tagged(KIND_CLOSURE, BUILTIN_CLOSURE_BIT | bid);
    lookup_global_func_name(arena, target)
}
