//! Lua 5.4 `table.{insert, remove, concat, unpack}` runtime builtins for [`super`].

use super::super::fast_types::TBL_FLAG_READONLY;
use super::super::runtime::{
    append_dyn_val_bytes, coerce_to_int, format_dyn_val_bytes, format_i64_into,
    is_string_or_number, raise_dynamic_error, update_ctx_table_cache,
};
use super::super::{
    decode_inline_int, decode_tag, make_tagged, GeneralHostArena, DYN_NIL,
    ERR_RESULTING_STRING_TOO_LARGE, KIND_STR,
};
use super::GeneralBuiltin;
use crate::jit::mutator_jit::JitMutatorContext;

/// Formats signed `v` into `dst` in base 10 (caller ensures `dst.len() >= 21`), returning byte count.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
#[inline]
fn format_i64_stack(v: i64, dst: &mut [u8]) -> usize {
    let neg = v < 0;
    let mut mag = v.unsigned_abs();
    let mut tmp = [0u8; 20];
    let mut k = 20usize;
    loop {
        k -= 1;
        tmp[k] = b'0' + (mag % 10) as u8;
        mag /= 10;
        if mag == 0 {
            break;
        }
    }
    let mut out = 0usize;
    if neg {
        dst[0] = b'-';
        out = 1;
    }
    let digits = 20 - k;
    dst[out..out + digits].copy_from_slice(&tmp[k..20]);
    out + digits
}

/// Fused `lhs .. tostring(arg)` helper when global `tostring` is unmodified: avoids allocating an
/// intermediate string for `tostring(arg)` whenever both `lhs` and `arg` are strings or numbers.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) extern "C" fn jit_gen_concat_tostring(
    ctx_ptr: *mut JitMutatorContext,
    lhs: u64,
    arg: u64,
) -> u64 {
    let fast = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this call.
        let Some((ctx, _, arena)) = (unsafe { super::super::runtime::ctx_and_arena(ctx_ptr) })
        else {
            return DYN_NIL;
        };
        let no_prim_tostring = arena.string_metatable_id.is_none_or(|mt| {
            super::super::metatables::raw_table_get_by_bytes(arena, mt, b"__tostring") == DYN_NIL
        }) && arena.type_metatables[2].is_none_or(|mt| {
            super::super::metatables::raw_table_get_by_bytes(arena, mt, b"__tostring") == DYN_NIL
        });
        if no_prim_tostring {
            if let (Some((KIND_STR, lsid)), Some(iv)) = (decode_tag(lhs), decode_inline_int(arg)) {
                let l_len = arena.try_str_bytes(lsid).map_or(0, <[u8]>::len);
                if l_len.saturating_add(24) <= arena.max_str_bytes() {
                    let res = if l_len <= 40 {
                        let mut stack_buf = [0u8; 64];
                        if let Some(lb) = arena.try_str_bytes(lsid) {
                            stack_buf[..l_len].copy_from_slice(lb);
                        }
                        let n_len = format_i64_stack(iv, &mut stack_buf[l_len..]);
                        arena.alloc_bytes(&stack_buf[..l_len + n_len])
                    } else {
                        let mut scratch = core::mem::take(&mut arena.fmt_scratch);
                        scratch.clear();
                        if let Some(lb) = arena.try_str_bytes(lsid) {
                            scratch.extend_from_slice(lb);
                        }
                        format_i64_into(iv, &mut scratch);
                        let out = arena.alloc_bytes(&scratch);
                        arena.fmt_scratch = scratch;
                        out
                    };
                    if arena.str_descs.as_ptr() != ctx.strings_ptr {
                        ctx.sync_arena_descriptors(arena);
                    } else {
                        ctx.strings_len = arena.strings_len;
                    }
                    ctx.check_arena_oom(arena);
                    return res;
                }
            }
        }
        no_prim_tostring && is_string_or_number(arena, lhs) && is_string_or_number(arena, arg)
    };
    if fast {
        return super::super::runtime::jit_gen_concat(ctx_ptr, lhs, arg);
    }
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let root_base = unsafe { super::ctx_and_arena(ctx_ptr) }.map(|(_, _, arena)| {
        let base = arena.gc_state.c_temp_args.len();
        arena.gc_state.c_temp_args.push(lhs);
        base
    });
    let packed = (1u64 << 32) | (GeneralBuiltin::Tostring as u64);
    let rhs = super::jit_gen_builtin_call_reg(ctx_ptr, packed, arg, DYN_NIL, DYN_NIL, DYN_NIL);
    // SAFETY: `ctx_ptr` remains valid after `tostring`.
    if let (Some(base), Some((_, _, arena))) = (root_base, unsafe { super::ctx_and_arena(ctx_ptr) })
    {
        arena.gc_state.c_temp_args.truncate(base);
    }
    // SAFETY: `ctx_ptr` remains valid after `tostring`.
    if unsafe { ctx_ptr.as_ref().is_none_or(|c| c.status != 0) } {
        return DYN_NIL;
    }
    super::super::runtime::jit_gen_concat(ctx_ptr, lhs, rhs)
}

pub(super) fn dispatch_plain_table_builtin(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    builtin_id: u64,
    tid: u32,
    args: &[u64],
) -> u64 {
    if matches!(
        builtin_id,
        x if x == GeneralBuiltin::TableInsert as u64 || x == GeneralBuiltin::TableRemove as u64
    ) && (arena.tables[tid as usize].flags & TBL_FLAG_READONLY) != 0
    {
        return raise_dynamic_error(ctx, arena, "attempt to modify a read-only table");
    }
    match builtin_id {
        x if x == GeneralBuiltin::TableInsert as u64 => eval_table_insert(ctx, arena, tid, args),
        x if x == GeneralBuiltin::TableRemove as u64 => eval_table_remove(ctx, arena, tid, args),
        x if x == GeneralBuiltin::TableConcat as u64 => eval_table_concat(ctx, arena, tid, args),
        x if x == GeneralBuiltin::TableUnpack as u64 => eval_table_unpack(ctx, arena, tid, args),
        _ => DYN_NIL,
    }
}

fn eval_table_insert(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    tid: u32,
    args: &[u64],
) -> u64 {
    let max_items = arena.max_arena_items();
    if args.len() == 2 {
        let v = args[1];
        arena.mark_table_mutated(tid);
        let border = arena.table_dense_len(tid) as usize;
        if let Some(arr_len) = arena.tables.get(tid as usize).map(|t| t.array.len()) {
            if border < arr_len {
                arena.write_table_array_elem(tid, border, v);
            } else if v != DYN_NIL {
                if arr_len >= max_items {
                    arena.raise_arena_oom();
                    return DYN_NIL;
                }
                if arena.reserve_table_array_len(tid, arr_len + 1, arr_len + 1).is_none() {
                    return DYN_NIL;
                }
                arena.tables[tid as usize].array.push(v);
                arena.update_table_dense_len_on_write(tid, arr_len, v);
            }
        }
    } else if args.len() == 3 {
        let Some(pos) = coerce_to_int(arena, args[1]) else {
            return raise_dynamic_error(
                ctx,
                arena,
                "bad argument #2 to 'insert' (number expected)",
            );
        };
        let v = args[2];
        let border = arena.table_dense_len(tid) as usize;
        let Some(seq) = crate::lua::seq_index::LuaSeqIndex::from_1based(pos)
            .filter(|s| s.zero_based() <= border)
        else {
            return raise_dynamic_error(
                ctx,
                arena,
                "bad argument #2 to 'insert' (position out of bounds)",
            );
        };
        arena.mark_table_mutated(tid);
        if let Some(tbl) = arena.tables.get_mut(tid as usize) {
            let idx = seq.zero_based().min(tbl.array.len());
            if border < tbl.array.len() {
                tbl.array.copy_within(idx..border, idx + 1);
                tbl.array[idx] = v;
            } else {
                if tbl.array.len() >= max_items {
                    arena.raise_arena_oom();
                    return DYN_NIL;
                }
                let next_len = tbl.array.len() + 1;
                if arena.reserve_table_array_len(tid, next_len, next_len).is_none() {
                    return DYN_NIL;
                }
                arena.tables[tid as usize].array.insert(idx, v);
            }
            arena.recompute_table_dense_len(tid);
        }
    } else {
        return raise_dynamic_error(ctx, arena, "wrong number of arguments to 'insert'");
    }
    arena.sync_table_header(tid);
    update_ctx_table_cache(ctx, arena, tid);
    ctx.multi_rets_dirty = super::super::MULTI_RET_ZERO;
    DYN_NIL
}

fn eval_table_remove(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    tid: u32,
    args: &[u64],
) -> u64 {
    let has_pos_arg = args.len() >= 2 && args[1] != DYN_NIL;
    let pos_opt = if has_pos_arg {
        let Some(p) = coerce_to_int(arena, args[1]) else {
            return raise_dynamic_error(
                ctx,
                arena,
                "bad argument #2 to 'remove' (number expected)",
            );
        };
        Some(p)
    } else {
        None
    };
    let border = arena.table_dense_len(tid) as usize;
    let idx = if let Some(p) = pos_opt {
        if border == 0 {
            if p == 0 || p == 1 {
                return DYN_NIL;
            }
            return raise_dynamic_error(
                ctx,
                arena,
                "bad argument #2 to 'remove' (position out of bounds)",
            );
        }
        let Some(seq) =
            crate::lua::seq_index::LuaSeqIndex::from_1based(p).filter(|s| s.zero_based() <= border)
        else {
            return raise_dynamic_error(
                ctx,
                arena,
                "bad argument #2 to 'remove' (position out of bounds)",
            );
        };
        if seq.zero_based() == border {
            return DYN_NIL;
        }
        seq.zero_based()
    } else if border == 0 {
        return DYN_NIL;
    } else {
        border - 1
    };
    arena.mark_table_mutated(tid);
    let removed = {
        let tbl = &mut arena.tables[tid as usize];
        tbl.array_high_water = tbl.array_high_water.max(border.min(u32::MAX as usize) as u32);
        let old = tbl.array[idx];
        tbl.array.copy_within((idx + 1)..border, idx);
        tbl.array[border - 1] = DYN_NIL;
        old
    };
    arena.recompute_table_dense_len(tid);
    arena.sync_table_header(tid);
    update_ctx_table_cache(ctx, arena, tid);
    removed
}

enum DenseConcatOutcome {
    Done,
    Fallback,
    TooLarge,
}

fn try_concat_dense_str_array(
    arena: &GeneralHostArena,
    tid: u32,
    start0: usize,
    end0: usize,
    sep: &[u8],
    out: &mut Vec<u8>,
) -> DenseConcatOutcome {
    let tbl = &arena.tables[tid as usize];
    if end0 > tbl.array.len() {
        return DenseConcatOutcome::Fallback;
    }
    let slice = &tbl.array[start0..end0];
    let max_bytes = arena.max_str_bytes();
    let mut total = match sep.len().checked_mul(slice.len().saturating_sub(1)) {
        Some(v) => v,
        None => return DenseConcatOutcome::TooLarge,
    };
    for &elem in slice {
        let Some((KIND_STR, sid)) = decode_tag(elem) else {
            return DenseConcatOutcome::Fallback;
        };
        if (sid as usize) >= arena.strings_len {
            return DenseConcatOutcome::Fallback;
        }
        let Some(next) = total.checked_add(arena.str_descs[sid as usize].len) else {
            return DenseConcatOutcome::TooLarge;
        };
        if next > max_bytes {
            return DenseConcatOutcome::TooLarge;
        }
        total = next;
    }
    if arena.direct_host_buf_view {
        return DenseConcatOutcome::Fallback;
    }
    if out.capacity() < total {
        out.reserve(total);
    }
    for (idx, &elem) in slice.iter().enumerate() {
        if idx > 0 && !sep.is_empty() {
            out.extend_from_slice(sep);
        }
        let sid = (elem as u32) as usize;
        out.extend_from_slice(&arena.strings[sid]);
    }
    DenseConcatOutcome::Done
}

fn concat_slow_elements(
    arena: &GeneralHostArena,
    tid: u32,
    start_i: i64,
    span: usize,
    sep_slice: &[u8],
    out: &mut Vec<u8>,
) -> Result<(), String> {
    let max_bytes = arena.max_str_bytes();
    out.clear();
    for idx in 0..span {
        let k = start_i.wrapping_add(idx as i64);
        if idx > 0 && !sep_slice.is_empty() {
            if out.len().saturating_add(sep_slice.len()) > max_bytes {
                return Err(String::from(ERR_RESULTING_STRING_TOO_LARGE));
            }
            out.extend_from_slice(sep_slice);
        }
        let elem = arena.table_get_int_key(tid, k);
        if let Some(s) = arena.get_bytes(elem) {
            if out.len().saturating_add(s.len()) > max_bytes {
                return Err(String::from(ERR_RESULTING_STRING_TOO_LARGE));
            }
            out.extend_from_slice(s);
        } else if let Some(iv) = decode_inline_int(elem) {
            format_i64_into(iv, out);
            if out.len() > max_bytes {
                return Err(String::from(ERR_RESULTING_STRING_TOO_LARGE));
            }
        } else if arena.get_int(elem).is_some() || arena.get_float(elem).is_some() {
            append_dyn_val_bytes(arena, elem, out);
            if out.len() > max_bytes {
                return Err(String::from(ERR_RESULTING_STRING_TOO_LARGE));
            }
        } else {
            let ty = super::super::runtime::dyn_val_type_name(arena, elem);
            return Err(format!("invalid value ({ty}) at index {k} in table for 'concat'"));
        }
    }
    Ok(())
}

fn eval_table_concat(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    tid: u32,
    args: &[u64],
) -> u64 {
    let mut stack_sep = [0u8; 64];
    let mut heap_sep: Option<Vec<u8>> = None;
    let sep_len = match args.get(1).copied().filter(|&v| v != DYN_NIL) {
        None => 0,
        Some(v) => {
            if let Some(b) = arena.get_bytes(v) {
                if b.len() <= stack_sep.len() {
                    stack_sep[..b.len()].copy_from_slice(b);
                    b.len()
                } else {
                    let l = b.len();
                    heap_sep = Some(b.to_vec());
                    l
                }
            } else if is_string_or_number(arena, v) {
                let hb = format_dyn_val_bytes(arena, v);
                let l = hb.len();
                heap_sep = Some(hb);
                l
            } else {
                return raise_dynamic_error(
                    ctx,
                    arena,
                    "bad argument #2 to 'concat' (string expected)",
                );
            }
        }
    };
    let sep_slice: &[u8] = match heap_sep.as_deref() {
        Some(h) => h,
        None => &stack_sep[..sep_len],
    };
    let Some(i) = super::table_meta::opt_integer_arg(ctx, arena, args, 2, 1, "concat") else {
        return DYN_NIL;
    };
    let border = arena.table_border_len(tid);
    let Some(j) = super::table_meta::opt_integer_arg(ctx, arena, args, 3, border, "concat") else {
        return DYN_NIL;
    };
    if i > j {
        return make_tagged(KIND_STR, 0);
    }
    let max_items = arena.max_arena_items();
    let Some(span) =
        j.checked_sub(i).and_then(|d| d.checked_add(1)).filter(|&s| s <= max_items as i64)
    else {
        return raise_dynamic_error(ctx, arena, "too many elements to concat");
    };
    let mut scratch = core::mem::take(&mut arena.fmt_scratch);
    scratch.clear();
    let fast_res = crate::lua::seq_index::LuaSeqIndex::from_1based(i)
        .and_then(|s| s.zero_based().checked_add(span as usize).map(|end0| (s.zero_based(), end0)))
        .map_or(DenseConcatOutcome::Fallback, |(start0, end0)| {
            try_concat_dense_str_array(arena, tid, start0, end0, sep_slice, &mut scratch)
        });
    match fast_res {
        DenseConcatOutcome::TooLarge => {
            arena.fmt_scratch = scratch;
            return raise_dynamic_error(ctx, arena, ERR_RESULTING_STRING_TOO_LARGE);
        }
        DenseConcatOutcome::Done => {}
        DenseConcatOutcome::Fallback => {
            if let Err(msg) =
                concat_slow_elements(arena, tid, i, span as usize, sep_slice, &mut scratch)
            {
                arena.fmt_scratch = scratch;
                return raise_dynamic_error(ctx, arena, msg);
            }
        }
    }
    if scratch.is_empty() && arena.strings.first().is_some_and(Vec::is_empty) {
        arena.fmt_scratch = scratch;
        return make_tagged(KIND_STR, 0);
    }
    if arena.strings_len >= max_items || arena.oom_raised {
        arena.raise_arena_oom();
        arena.fmt_scratch = scratch;
        return make_tagged(KIND_STR, 0);
    }
    let (dst_idx, dst_slot) = arena.alloc_empty_str_slot();
    core::mem::swap(dst_slot, &mut scratch);
    arena.fmt_scratch = scratch;
    arena.finish_str_slot(dst_idx)
}

fn eval_table_unpack(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    tid: u32,
    args: &[u64],
) -> u64 {
    let Some(i) = super::table_meta::opt_integer_arg(ctx, arena, args, 1, 1, "unpack") else {
        return DYN_NIL;
    };
    let border = arena.table_border_len(tid);
    let Some(j) = super::table_meta::opt_integer_arg(ctx, arena, args, 2, border, "unpack") else {
        return DYN_NIL;
    };
    if i > j {
        ctx.multi_rets_dirty = super::super::MULTI_RET_ZERO;
        return DYN_NIL;
    }
    let Some(span) = j.checked_sub(i).and_then(|d| d.checked_add(1)).filter(|&s| s <= 1_000_000)
    else {
        return raise_dynamic_error(ctx, arena, "too many results to unpack");
    };
    if !super::table_meta::tick_fuel(ctx, span) {
        return DYN_NIL;
    }
    let first = arena.table_get_int_key(tid, i);
    arena
        .multi_rets
        .reserve((span as usize).saturating_sub(1).min(super::table_meta::LAZY_TABLE_BUF_CAP));
    for off in 1..(span as usize) {
        let v = arena.table_get_int_key(tid, i + (off as i64));
        arena.multi_rets.push(v);
    }
    first
}
