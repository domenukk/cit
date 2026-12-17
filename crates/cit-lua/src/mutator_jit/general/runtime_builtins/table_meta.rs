//! Strict Lua 5.4 argument validators and metamethod-aware (`__len`, `__index`, `__newindex`)
//! implementations for `table.{insert, remove, concat, unpack, sort}`.

use super::super::fast_types::{exact_f64_to_i64, TBL_FLAG_READONLY};
use super::super::metatables::{get_metamethod, get_metatable_id};
use super::super::runtime::{
    append_dyn_val_bytes, coerce_to_int, ctx_and_arena, dyn_val_diag_type_name, dyn_val_type_name,
    format_bad_arg_error, format_dyn_val_bytes, is_string_or_number, jit_gen_table_get,
    jit_gen_table_set, jit_gen_unary, raise_dynamic_error,
};
use super::super::{
    decode_tag, make_tagged, GeneralHostArena, DYN_NIL, ERR_RESULTING_STRING_TOO_LARGE, KIND_STR,
    KIND_TABLE, MULTI_RET_ZERO,
};
use super::table_sort::sort_lua_slice_safe;
use super::{GeneralBuiltin, TempArgsPinGuard};
use crate::jit::mutator_jit::{JitMutatorContext, JIT_STATUS_TIMEOUT};

/// Lua 5.4 `ltablib.c` `checktab` requirement flags (`TAB_R`, `TAB_W`, `TAB_L`).
pub(crate) const TAB_R: u8 = 1;
pub(crate) const TAB_W: u8 = 2;
pub(crate) const TAB_L: u8 = 4;
const TAB_RW: u8 = TAB_R | TAB_W;

/// Initial lazy `Vec` reservation cap for `table.{unpack, sort}` so hostile `__len` proxies hit
/// fuel timeout or arena caps before allocating large host buffers.
pub(super) const LAZY_TABLE_BUF_CAP: usize = 1_024;

/// Decrement instruction fuel by `amount`, aborting with [`JIT_STATUS_TIMEOUT`] on exhaustion.
#[inline]
pub(super) fn tick_fuel(ctx: &mut JitMutatorContext, amount: i64) -> bool {
    ctx.fuel = ctx.fuel.saturating_sub(amount);
    if ctx.fuel <= 0 {
        ctx.status = JIT_STATUS_TIMEOUT;
        return false;
    }
    true
}

/// Strictly validate required argument `idx` (0-based) as a Lua 5.4 number (or numeric string).
pub(crate) fn check_number_arg(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    args: &[u64],
    idx: usize,
    fname: &str,
) -> Option<f64> {
    let Some(&val) = args.get(idx) else {
        let msg = format_bad_arg_error(ctx, arena, idx, fname, "number expected, got no value");
        let _ = raise_dynamic_error(ctx, arena, msg);
        return None;
    };
    if let Some(f) = arena.get_number_as_f64(val) {
        return Some(f);
    }
    let got = dyn_val_diag_type_name(arena, val);
    let msg = format_bad_arg_error(ctx, arena, idx, fname, &format!("number expected, got {got}"));
    let _ = raise_dynamic_error(ctx, arena, msg);
    None
}

/// Strictly validate required argument `idx` (0-based) as a Lua 5.4 integer (or integral float/numeric string).
pub(crate) fn check_integer_arg(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    args: &[u64],
    idx: usize,
    fname: &str,
) -> Option<i64> {
    let Some(&val) = args.get(idx) else {
        let msg = format_bad_arg_error(ctx, arena, idx, fname, "number expected, got no value");
        let _ = raise_dynamic_error(ctx, arena, msg);
        return None;
    };
    if let Some(i) = coerce_to_int(arena, val) {
        return Some(i);
    }
    if arena.get_number_as_f64(val).is_some() {
        let msg =
            format_bad_arg_error(ctx, arena, idx, fname, "number has no integer representation");
        let _ = raise_dynamic_error(ctx, arena, msg);
        return None;
    }
    let got = dyn_val_diag_type_name(arena, val);
    let msg = format_bad_arg_error(ctx, arena, idx, fname, &format!("number expected, got {got}"));
    let _ = raise_dynamic_error(ctx, arena, msg);
    None
}

/// Validate optional integer argument `idx` (0-based), defaulting to `default` when absent or `nil`.
pub(crate) fn opt_integer_arg(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    args: &[u64],
    idx: usize,
    default: i64,
    fname: &str,
) -> Option<i64> {
    match args.get(idx).copied() {
        None => Some(default),
        Some(v) if v == DYN_NIL => Some(default),
        Some(_) => check_integer_arg(ctx, arena, args, idx, fname),
    }
}

/// Strictly validate required argument `idx` (0-based) as a Lua 5.4 string (or number coercible to string).
pub(crate) fn check_string_arg(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    args: &[u64],
    idx: usize,
    fname: &str,
) -> Option<u64> {
    let Some(&val) = args.get(idx) else {
        let msg = format_bad_arg_error(ctx, arena, idx, fname, "string expected, got no value");
        let _ = raise_dynamic_error(ctx, arena, msg);
        return None;
    };
    if is_string_or_number(arena, val) {
        return Some(val);
    }
    let got = dyn_val_diag_type_name(arena, val);
    let msg = format_bad_arg_error(ctx, arena, idx, fname, &format!("string expected, got {got}"));
    let _ = raise_dynamic_error(ctx, arena, msg);
    None
}

/// Return `true` if `t_val` is a plain metatable-free table without sparse map integer keys
/// (eligible for zero-overhead direct `tbl.array` fast paths).
#[inline]
pub(super) fn is_plain_dense_table(arena: &GeneralHostArena, t_val: u64) -> Option<u32> {
    let (KIND_TABLE, tid) = decode_tag(t_val)? else {
        return None;
    };
    let tbl = arena.tables.get(tid as usize)?;
    if (tid as usize) < arena.tables_len && tbl.metatable.is_none() && !tbl.has_int_map_keys {
        Some(tid)
    } else {
        None
    }
}

/// Validate argument `idx` (0-based) against Lua 5.4 `ltablib.c` `checktab` flags (`TAB_R/W/L`).
pub(crate) fn validate_table_like_arg_at(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    args: &[u64],
    idx: usize,
    fname: &str,
    req_mask: u8,
) -> Option<u64> {
    let t_val = args.get(idx).copied().unwrap_or(DYN_NIL);
    if let Some((KIND_TABLE, tid)) = decode_tag(t_val) {
        if (tid as usize) < arena.tables_len {
            if (req_mask & TAB_W) != 0
                && (arena.tables[tid as usize].flags & TBL_FLAG_READONLY) != 0
            {
                let _ = raise_dynamic_error(ctx, arena, "attempt to modify a read-only table");
                return None;
            }
            return Some(t_val);
        }
    }
    if get_metatable_id(arena, t_val).is_some() {
        let has_r = (req_mask & TAB_R) == 0 || get_metamethod(arena, t_val, b"__index").is_some();
        let has_w =
            (req_mask & TAB_W) == 0 || get_metamethod(arena, t_val, b"__newindex").is_some();
        let has_l = (req_mask & TAB_L) == 0 || get_metamethod(arena, t_val, b"__len").is_some();
        if has_r && has_w && has_l {
            return Some(t_val);
        }
    }
    let detail = if idx >= args.len() {
        String::from("table expected, got no value")
    } else {
        format!("table expected, got {}", dyn_val_diag_type_name(arena, t_val))
    };
    let msg = format_bad_arg_error(ctx, arena, idx, fname, &detail);
    let _ = raise_dynamic_error(ctx, arena, msg);
    None
}

fn validate_table_like_arg(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    args: &[u64],
    fname: &str,
    req_mask: u8,
) -> Option<u64> {
    validate_table_like_arg_at(ctx, arena, args, 0, fname, req_mask)
}

fn lua_obj_len(ctx_ptr: *mut JitMutatorContext, t_val: u64) -> Option<i64> {
    super::super::coroutines::adjust_running_coro_non_yieldable(ctx_ptr, 1);
    let len_v = jit_gen_unary(ctx_ptr, 2, t_val);
    super::super::coroutines::adjust_running_coro_non_yieldable(ctx_ptr, -1);
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let (ctx, _, arena) = unsafe { ctx_and_arena(ctx_ptr) }?;
    if ctx.status != 0 {
        return None;
    }
    if let Some(i) = arena.get_int(len_v) {
        return Some(i);
    }
    if let Some(f) = arena.get_float(len_v) {
        if let Some(i) = exact_f64_to_i64(f) {
            return Some(i);
        }
    }
    let _ = raise_dynamic_error(ctx, arena, "object length is not an integer");
    None
}

fn lua_get_i(ctx_ptr: *mut JitMutatorContext, t_val: u64, idx: i64) -> Option<u64> {
    let k = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        let (ctx, _, arena) = unsafe { ctx_and_arena(ctx_ptr) }?;
        if ctx.status != 0 || !tick_fuel(ctx, 1) {
            return None;
        }
        let k = arena.alloc_int(idx);
        ctx.check_arena_oom(arena);
        if ctx.status != 0 {
            return None;
        }
        k
    };
    super::super::coroutines::adjust_running_coro_non_yieldable(ctx_ptr, 1);
    let v = jit_gen_table_get(ctx_ptr, t_val, k);
    super::super::coroutines::adjust_running_coro_non_yieldable(ctx_ptr, -1);
    // SAFETY: `ctx_ptr` remains valid after `jit_gen_table_get`.
    if unsafe { ctx_ptr.as_ref().is_none_or(|c| c.status != 0) } {
        return None;
    }
    Some(v)
}

fn lua_set_i(ctx_ptr: *mut JitMutatorContext, t_val: u64, idx: i64, val: u64) -> bool {
    let k = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return false;
        };
        if ctx.status != 0 || !tick_fuel(ctx, 1) {
            return false;
        }
        let k = arena.alloc_int(idx);
        ctx.check_arena_oom(arena);
        if ctx.status != 0 {
            return false;
        }
        k
    };
    super::super::coroutines::adjust_running_coro_non_yieldable(ctx_ptr, 1);
    jit_gen_table_set(ctx_ptr, t_val, k, val);
    super::super::coroutines::adjust_running_coro_non_yieldable(ctx_ptr, -1);
    // SAFETY: `ctx_ptr` remains valid after `jit_gen_table_set`.
    unsafe { ctx_ptr.as_ref().is_some_and(|c| c.status == 0) }
}

/// Dispatch `table.{insert, remove, concat, unpack}` taking the zero-overhead fast path on plain
/// tables and full Lua 5.4 `__len`/`__index`/`__newindex` metamethods on metatable-bearing objects.
pub(super) fn dispatch_table_builtin_ctx(
    ctx_ptr: *mut JitMutatorContext,
    builtin_id: u64,
    args: &[u64],
) -> u64 {
    let t_val = args.first().copied().unwrap_or(DYN_NIL);
    {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        if let Some(tid) = is_plain_dense_table(arena, t_val) {
            return super::table_ops::dispatch_plain_table_builtin(
                ctx, arena, builtin_id, tid, args,
            );
        }
    }
    match builtin_id {
        x if x == GeneralBuiltin::TableInsert as u64 => eval_table_insert_meta(ctx_ptr, args),
        x if x == GeneralBuiltin::TableRemove as u64 => eval_table_remove_meta(ctx_ptr, args),
        x if x == GeneralBuiltin::TableConcat as u64 => eval_table_concat_meta(ctx_ptr, args),
        x if x == GeneralBuiltin::TableUnpack as u64 => eval_table_unpack_meta(ctx_ptr, args),
        _ => DYN_NIL,
    }
}

fn eval_table_insert_meta(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    let t_val = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        let Some(tv) = validate_table_like_arg(ctx, arena, args, "insert", TAB_RW | TAB_L) else {
            return DYN_NIL;
        };
        tv
    };
    let Some(size) = lua_obj_len(ctx_ptr, t_val) else {
        return DYN_NIL;
    };
    let e = size.wrapping_add(1);
    let (pos, val) = if args.len() == 2 {
        (e, args[1])
    } else if args.len() == 3 {
        let p = {
            // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
            let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
                return DYN_NIL;
            };
            let Some(p) = check_integer_arg(ctx, arena, args, 1, "insert") else {
                return DYN_NIL;
            };
            if size < 0 || (p as u64).wrapping_sub(1) >= (e as u64) {
                return raise_dynamic_error(
                    ctx,
                    arena,
                    "bad argument #2 to 'insert' (position out of bounds)",
                );
            }
            p
        };
        let mut i = e;
        while i > p {
            let Some(prev_v) = lua_get_i(ctx_ptr, t_val, i - 1) else {
                return DYN_NIL;
            };
            let _pin = TempArgsPinGuard::pin(ctx_ptr, &[prev_v]);
            if !lua_set_i(ctx_ptr, t_val, i, prev_v) {
                return DYN_NIL;
            }
            i -= 1;
        }
        (p, args[2])
    } else {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
            return raise_dynamic_error(ctx, arena, "wrong number of arguments to 'insert'");
        }
        return DYN_NIL;
    };
    let _ = lua_set_i(ctx_ptr, t_val, pos, val);
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    if let Some((ctx, _, _)) = unsafe { ctx_and_arena(ctx_ptr) } {
        ctx.multi_rets_dirty = MULTI_RET_ZERO;
    }
    DYN_NIL
}

fn eval_table_remove_meta(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    let t_val = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        let Some(tv) = validate_table_like_arg(ctx, arena, args, "remove", TAB_RW | TAB_L) else {
            return DYN_NIL;
        };
        tv
    };
    let Some(size) = lua_obj_len(ctx_ptr, t_val) else {
        return DYN_NIL;
    };
    let pos = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        let Some(p) = opt_integer_arg(ctx, arena, args, 1, size, "remove") else {
            return DYN_NIL;
        };
        if p != size && (p < 1 || p > size.saturating_add(1)) {
            return raise_dynamic_error(
                ctx,
                arena,
                "bad argument #2 to 'remove' (position out of bounds)",
            );
        }
        p
    };
    let Some(result) = lua_get_i(ctx_ptr, t_val, pos) else {
        return DYN_NIL;
    };
    let _res_pin = TempArgsPinGuard::pin(ctx_ptr, &[result]);
    let mut cur = pos;
    while cur < size {
        let Some(next_v) = lua_get_i(ctx_ptr, t_val, cur + 1) else {
            return DYN_NIL;
        };
        let _next_pin = TempArgsPinGuard::pin(ctx_ptr, &[next_v]);
        if !lua_set_i(ctx_ptr, t_val, cur, next_v) {
            return DYN_NIL;
        }
        cur += 1;
    }
    let _ = lua_set_i(ctx_ptr, t_val, cur, DYN_NIL);
    result
}

fn eval_table_concat_meta(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    let (t_val, sep, i, j_opt) = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        let Some(tv) = validate_table_like_arg(ctx, arena, args, "concat", TAB_R | TAB_L) else {
            return DYN_NIL;
        };
        let sep = match args.get(1).copied().filter(|&v| v != DYN_NIL) {
            None => Vec::new(),
            Some(v) => {
                if !is_string_or_number(arena, v) {
                    let got = dyn_val_type_name(arena, v);
                    return raise_dynamic_error(
                        ctx,
                        arena,
                        format!("bad argument #2 to 'concat' (string expected, got {got})"),
                    );
                }
                format_dyn_val_bytes(arena, v)
            }
        };
        let Some(i) = opt_integer_arg(ctx, arena, args, 2, 1, "concat") else {
            return DYN_NIL;
        };
        let j_opt = match args.get(3).copied().filter(|&v| v != DYN_NIL) {
            None => None,
            Some(_) => match check_integer_arg(ctx, arena, args, 3, "concat") {
                Some(j) => Some(j),
                None => return DYN_NIL,
            },
        };
        (tv, sep, i, j_opt)
    };
    let j = match j_opt {
        Some(v) => v,
        None => match lua_obj_len(ctx_ptr, t_val) {
            Some(l) => l,
            None => return DYN_NIL,
        },
    };
    if i > j {
        return make_tagged(KIND_STR, 0);
    }
    let mut out = Vec::new();
    let mut k = i;
    loop {
        let Some(elem) = lua_get_i(ctx_ptr, t_val, k) else {
            return DYN_NIL;
        };
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        if !is_string_or_number(arena, elem) {
            let ty = dyn_val_type_name(arena, elem);
            return raise_dynamic_error(
                ctx,
                arena,
                format!("invalid value ({ty}) at index {k} in table for 'concat'"),
            );
        }
        if k > i && !sep.is_empty() {
            out.extend_from_slice(&sep);
        }
        append_dyn_val_bytes(arena, elem, &mut out);
        if out.len() > arena.max_str_bytes() {
            return raise_dynamic_error(ctx, arena, ERR_RESULTING_STRING_TOO_LARGE);
        }
        if k == j {
            break;
        }
        k += 1;
    }
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some((_, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    arena.alloc_owned_bytes(out)
}

fn eval_table_unpack_meta(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    let (t_val, i, j_opt) = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        // Per PUC-Rio Lua 5.4.8 (`ltablib.c:198-212`), `table.unpack` does NOT call `checktab`;
        // it invokes `luaL_len` only when `j` is omitted and `lua_geti` for each element.
        let tv = args.first().copied().unwrap_or(DYN_NIL);
        let Some(i) = opt_integer_arg(ctx, arena, args, 1, 1, "unpack") else {
            return DYN_NIL;
        };
        let j_opt = match args.get(2).copied().filter(|&v| v != DYN_NIL) {
            None => None,
            Some(_) => match check_integer_arg(ctx, arena, args, 2, "unpack") {
                Some(j) => Some(j),
                None => return DYN_NIL,
            },
        };
        (tv, i, j_opt)
    };
    let j = match j_opt {
        Some(v) => v,
        None => match lua_obj_len(ctx_ptr, t_val) {
            Some(l) => l,
            None => return DYN_NIL,
        },
    };
    if i > j {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
            arena.multi_rets.clear();
            ctx.multi_rets_dirty = MULTI_RET_ZERO;
        }
        return DYN_NIL;
    }
    let Some(span) = j.checked_sub(i).and_then(|d| d.checked_add(1)).filter(|&s| s <= 1_000_000)
    else {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
            return raise_dynamic_error(ctx, arena, "too many results to unpack");
        }
        return DYN_NIL;
    };
    let mut vals = Vec::with_capacity((span as usize).min(LAZY_TABLE_BUF_CAP));
    let mut pin = TempArgsPinGuard::scope(ctx_ptr);
    for off in 0..(span as usize) {
        let Some(v) = lua_get_i(ctx_ptr, t_val, i + (off as i64)) else {
            return DYN_NIL;
        };
        pin.push_if_heap(v);
        vals.push(v);
    }
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    if let Some((_, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
        arena.multi_rets.clear();
        if vals.len() > 1 {
            arena.multi_rets.extend_from_slice(&vals[1..]);
        }
    }
    vals[0]
}

/// Metamethod-aware (`__len`, `__index`, `__newindex`) `table.sort` path.
pub(super) fn exec_table_sort_meta(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    let (t_val, comp_opt, max_items) = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        let Some(tv) = validate_table_like_arg(ctx, arena, args, "sort", TAB_RW | TAB_L) else {
            return DYN_NIL;
        };
        (tv, args.get(1).copied().filter(|&v| v != DYN_NIL), arena.max_arena_items())
    };
    let Some(n) = lua_obj_len(ctx_ptr, t_val) else {
        return DYN_NIL;
    };
    if n <= 1 {
        return DYN_NIL;
    }
    if n >= i64::from(i32::MAX) {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
            return raise_dynamic_error(ctx, arena, "array too big");
        }
        return DYN_NIL;
    }
    if (n as usize) > max_items {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
            return raise_dynamic_error(ctx, arena, "not enough memory");
        }
        return DYN_NIL;
    }
    let mut arr = Vec::with_capacity((n as usize).min(LAZY_TABLE_BUF_CAP));
    let mut pin = TempArgsPinGuard::scope(ctx_ptr);
    for k in 1..=n {
        let Some(v) = lua_get_i(ctx_ptr, t_val, k) else {
            return DYN_NIL;
        };
        pin.push_if_heap(v);
        arr.push(v);
    }
    if !sort_lua_slice_safe(ctx_ptr, &mut arr, comp_opt) {
        return DYN_NIL;
    }
    for (idx, v) in arr.into_iter().enumerate() {
        if !lua_set_i(ctx_ptr, t_val, (idx as i64) + 1, v) {
            return DYN_NIL;
        }
    }
    DYN_NIL
}
