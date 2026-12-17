//! Lua 5.4 `utf8.*` library, `string.match`/`gmatch`/callable-`gsub`, `table.pack`/`move`,
//! `xpcall`, and vararg/multi-return expansion helpers (`boajit::jit::mutator_jit::general::utf8_lib`).

use super::fast_types::{ERR_RESULTING_STRING_TOO_LARGE, MULTI_RET_ZERO};
use super::runtime::{
    append_dyn_val_bytes, coerce_to_int, ctx_and_arena, dyn_val_type_name, format_dyn_val_bytes,
    is_string_or_number, jit_gen_call, jit_gen_call_reg, jit_gen_table_get, raise_dynamic_error,
};
use super::runtime_builtins::table_meta::{check_integer_arg, check_string_arg, opt_integer_arg};
use super::{
    decode_tag, is_truthy, make_tagged, GeneralHostArena, JitIterState, DYN_NIL, KIND_CLOSURE,
    KIND_STR, KIND_TABLE,
};
use crate::jit::mutator_jit::host_helpers::resolve_lua_sub_bounds;
use crate::jit::mutator_jit::lua_pattern::{
    try_lua_gsub_plain_into_counted, try_lua_str_find_multi_budgeted, MAX_PATTERN_CAPS,
};
use crate::jit::mutator_jit::JitMutatorContext;

/// High payload bit in a `KIND_CLOSURE` value marking a stateful iterator (`gmatch`, `utf8.codes`, `pairs`).
pub const ITER_CLOSURE_BIT: u32 = 0x4000_0000;
/// Standard Lua 5.4 `utf8.charpattern` byte string (`"[\0-\x7F\xC2-\xFD][\x80-\xBF]*"`).
pub const UTF8_CHARPATTERN: &[u8] = b"[\x00-\x7F\xC2-\xFD][\x80-\xBF]*";

/// Convert a single pattern capture `(cs, ce)` into a `DynVal` (handling `()` position captures).
#[inline]
pub(crate) fn alloc_capture_val(
    arena: &mut GeneralHostArena,
    hay: &[u8],
    cs: usize,
    ce: usize,
) -> u64 {
    if ce == usize::MAX {
        arena.alloc_int((cs + 1) as i64)
    } else {
        let e = ce.min(hay.len());
        let s = cs.min(e);
        arena.alloc_bytes(&hay[s..e])
    }
}

/// Evaluate `string.match(s, pattern [, init])` zero-copy on `KIND_STR` operands.
pub(crate) fn eval_string_match(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    _a0: u64,
    args: &[u64],
) -> u64 {
    let Some(a0) = check_string_arg(ctx, arena, args, 0, "match") else {
        return DYN_NIL;
    };
    let Some(pat_arg) = check_string_arg(ctx, arena, args, 1, "match") else {
        return DYN_NIL;
    };
    let Some(init) = opt_integer_arg(ctx, arena, args, 2, 1, "match") else {
        return DYN_NIL;
    };
    if let Some((KIND_STR, hay_id)) = decode_tag(a0) {
        let h_idx = hay_id as usize;
        if h_idx < arena.strings_len {
            let found_res = if let Some((KIND_STR, pat_id)) = decode_tag(pat_arg) {
                if let Some(pat_b) = arena.try_str_bytes(pat_id) {
                    try_lua_str_find_multi_budgeted(
                        arena.str_bytes(hay_id),
                        pat_b,
                        init,
                        false,
                        &mut ctx.fuel,
                    )
                } else {
                    Ok(None)
                }
            } else {
                let pat = format_dyn_val_bytes(arena, pat_arg);
                try_lua_str_find_multi_budgeted(
                    arena.str_bytes(hay_id),
                    &pat,
                    init,
                    false,
                    &mut ctx.fuel,
                )
            };
            let found = match found_res {
                Ok(m) => m,
                Err(msg) => return raise_dynamic_error(ctx, arena, msg),
            };
            let Some((s1, e1, caps)) = found else {
                return DYN_NIL;
            };
            let h_len = arena.str_bytes(hay_id).len();
            if caps[0].is_none() {
                let s0 = s1.saturating_sub(1).min(h_len);
                let e0 = e1.min(h_len);
                return alloc_capture_from_str_id(arena, hay_id, s0, e0);
            }
            let mut iter = caps.into_iter().flatten();
            let Some((cs0, ce0)) = iter.next() else {
                return DYN_NIL;
            };
            let first = alloc_capture_from_str_id(arena, hay_id, cs0, ce0);
            for (cs, ce) in iter {
                let v = alloc_capture_from_str_id(arena, hay_id, cs, ce);
                arena.multi_rets.push(v);
            }
            return first;
        }
    }
    let hay = format_dyn_val_bytes(arena, a0);
    let pat = format_dyn_val_bytes(arena, pat_arg);
    let found = match try_lua_str_find_multi_budgeted(&hay, &pat, init, false, &mut ctx.fuel) {
        Ok(m) => m,
        Err(msg) => return raise_dynamic_error(ctx, arena, msg),
    };
    let Some((s1, e1, caps)) = found else {
        return DYN_NIL;
    };
    if caps[0].is_none() {
        let s0 = s1.saturating_sub(1).min(hay.len());
        let e0 = e1.min(hay.len());
        return arena.alloc_bytes(&hay[s0..e0]);
    }
    let mut iter = caps.into_iter().flatten();
    let Some((cs0, ce0)) = iter.next() else {
        return DYN_NIL;
    };
    let first = alloc_capture_val(arena, &hay, cs0, ce0);
    for (cs, ce) in iter {
        let v = alloc_capture_val(arena, &hay, cs, ce);
        arena.multi_rets.push(v);
    }
    first
}

/// Convert a single pattern capture `(cs, ce)` from `arena.str_bytes(str_id)` into a `DynVal` without cloning `hay`.
#[inline]
pub(crate) fn alloc_capture_from_str_id(
    arena: &mut GeneralHostArena,
    str_id: u32,
    cs: usize,
    ce: usize,
) -> u64 {
    if ce == usize::MAX {
        return arena.alloc_int((cs + 1) as i64);
    }
    let s_idx = str_id as usize;
    let is_direct_buf = arena.direct_host_buf_view && arena.current_buf_str_id == Some(str_id);
    let src_len = arena.str_bytes(str_id).len();
    let e = ce.min(src_len);
    let s = cs.min(e);
    if s >= e {
        return make_tagged(KIND_STR, 0);
    }
    if !is_direct_buf && s == 0 && e == src_len && s_idx < arena.const_str_count {
        return make_tagged(KIND_STR, str_id);
    }
    if is_direct_buf {
        let slice = arena.str_bytes(str_id)[s..e].to_vec();
        return arena.alloc_owned_bytes(slice);
    }
    let max_items = arena.max_arena_items();
    let idx = arena.strings_len;
    if !arena.oom_raised && idx < arena.strings.len() && idx < max_items && s_idx < idx {
        arena.strings_len = idx + 1;
        {
            let (left, right) = arena.strings.split_at_mut(idx);
            let src = &left[s_idx];
            right[0].clear();
            right[0].extend_from_slice(&src[s..e]);
        }
        return arena.finish_str_slot(idx as u32);
    }
    if arena.oom_raised || idx >= max_items {
        arena.raise_arena_oom();
        return make_tagged(KIND_STR, 0);
    }
    let slice = arena.strings[s_idx][s..e].to_vec();
    arena.alloc_owned_bytes(slice)
}

/// Evaluate `string.gmatch(s, pattern [, init])`, returning a callable iterator closure.
pub(crate) fn eval_string_gmatch(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    _a0: u64,
    args: &[u64],
) -> u64 {
    let Some(a0) = check_string_arg(ctx, arena, args, 0, "gmatch") else {
        return DYN_NIL;
    };
    let Some(pat_arg) = check_string_arg(ctx, arena, args, 1, "gmatch") else {
        return DYN_NIL;
    };
    let Some(init) = opt_integer_arg(ctx, arena, args, 2, 1, "gmatch") else {
        return DYN_NIL;
    };
    let str_id = if let Some((KIND_STR, sid)) = decode_tag(a0) {
        sid
    } else {
        let hay = format_dyn_val_bytes(arena, a0);
        let v = arena.alloc_owned_bytes(hay);
        decode_tag(v).map_or(0, |(_, id)| id)
    };
    let pat_id = if let Some((KIND_STR, pid)) = decode_tag(pat_arg) {
        pid
    } else {
        let pat = format_dyn_val_bytes(arena, pat_arg);
        let v = arena.alloc_owned_bytes(pat);
        decode_tag(v).map_or(0, |(_, id)| id)
    };
    let h_len = arena.str_bytes(str_id).len();
    let eff_init = if init < 0 {
        let neg_mag = usize::try_from(init.unsigned_abs()).unwrap_or(usize::MAX);
        h_len.saturating_add(1).saturating_sub(neg_mag).max(1)
    } else {
        usize::try_from(init.max(1)).unwrap_or(usize::MAX)
    };
    let Some(iter_id) = arena.alloc_iter_slot(JitIterState::Gmatch {
        str_id,
        pat_id,
        next_pos_1based: eff_init,
        last_match_end: None,
    }) else {
        return DYN_NIL;
    };
    make_tagged(KIND_CLOSURE, ITER_CLOSURE_BIT | iter_id)
}

/// Advance a `Gmatch` or `Utf8Codes` iterator by one step.
pub(crate) fn step_special_iter(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    iter_id: usize,
) -> u64 {
    let Some(state) = arena.iters.get(iter_id).cloned() else {
        return DYN_NIL;
    };
    match state {
        JitIterState::Gmatch { str_id, pat_id, mut next_pos_1based, last_match_end } => {
            let mut found_match = None;
            let mut pat_err: Option<String> = None;
            let hay_len = arena.str_bytes(str_id).len();
            if let (Some(hay), Some(pat)) =
                (arena.try_str_bytes(str_id), arena.try_str_bytes(pat_id))
            {
                while next_pos_1based <= hay_len + 1 {
                    let found = match try_lua_str_find_multi_budgeted(
                        hay,
                        pat,
                        next_pos_1based as i64,
                        false,
                        &mut ctx.fuel,
                    ) {
                        Ok(Some(m)) => m,
                        Ok(None) => break,
                        Err(msg) => {
                            pat_err = Some(msg);
                            break;
                        }
                    };
                    let (s1, e1, caps) = found;
                    if e1 < s1 && last_match_end == Some(e1) {
                        next_pos_1based = s1 + 1;
                        continue;
                    }
                    found_match = Some((s1, e1, caps));
                    break;
                }
            }
            if let Some(msg) = pat_err {
                arena.iters[iter_id] = JitIterState::Gmatch {
                    str_id,
                    pat_id,
                    next_pos_1based: hay_len + 2,
                    last_match_end,
                };
                arena.multi_rets.clear();
                return raise_dynamic_error(ctx, arena, msg);
            }
            let Some((s1, e1, caps)) = found_match else {
                arena.iters[iter_id] = JitIterState::Gmatch {
                    str_id,
                    pat_id,
                    next_pos_1based: hay_len + 2,
                    last_match_end,
                };
                return DYN_NIL;
            };
            let new_next = if e1 < s1 { s1 + 1 } else { e1 + 1 };
            arena.iters[iter_id] = JitIterState::Gmatch {
                str_id,
                pat_id,
                next_pos_1based: new_next,
                last_match_end: Some(e1),
            };
            arena.multi_rets.clear();
            if caps[0].is_none() {
                let s0 = s1.saturating_sub(1).min(hay_len);
                let e0 = e1.min(hay_len);
                return alloc_capture_from_str_id(arena, str_id, s0, e0);
            }
            let mut cap_iter = caps.into_iter().flatten();
            let Some((cs0, ce0)) = cap_iter.next() else {
                return DYN_NIL;
            };
            let first = alloc_capture_from_str_id(arena, str_id, cs0, ce0);
            for (cs, ce) in cap_iter {
                let v = alloc_capture_from_str_id(arena, str_id, cs, ce);
                arena.multi_rets.push(v);
            }
            first
        }
        JitIterState::Free | JitIterState::Table { .. } | JitIterState::CustomPairs { .. } => {
            DYN_NIL
        }
    }
}

/// Evaluate `string.gsub(s, pat, repl [, n])` supporting string, function, and table replacements.
pub(crate) fn eval_string_gsub_full(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    let (src_id, pat_id, repl_val, max_reps, is_callable_or_tbl) = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        let Some(a0) = check_string_arg(ctx, arena, args, 0, "gsub") else {
            return DYN_NIL;
        };
        let sid = if let Some((KIND_STR, id)) = decode_tag(a0) {
            id
        } else {
            let s = format_dyn_val_bytes(arena, a0);
            decode_tag(arena.alloc_owned_bytes(s)).map_or(0, |(_, id)| id)
        };
        let Some(p_arg) = check_string_arg(ctx, arena, args, 1, "gsub") else {
            return DYN_NIL;
        };
        let pid = if let Some((KIND_STR, id)) = decode_tag(p_arg) {
            id
        } else {
            let p = format_dyn_val_bytes(arena, p_arg);
            decode_tag(arena.alloc_owned_bytes(p)).map_or(0, |(_, id)| id)
        };
        let repl_v = args.get(2).copied().unwrap_or(DYN_NIL);
        let is_ct = matches!(decode_tag(repl_v), Some((KIND_CLOSURE | KIND_TABLE, _)));
        if !is_ct && !is_string_or_number(arena, repl_v) {
            let got = dyn_val_type_name(arena, repl_v);
            return raise_dynamic_error(
                ctx,
                arena,
                format!("bad argument #3 to 'gsub' (string/function/table expected, got {got})"),
            );
        }
        let max_n = match args.get(3).copied() {
            None => None,
            Some(v) if v == DYN_NIL => None,
            Some(v) => match coerce_to_int(arena, v) {
                Some(n) => Some(usize::try_from(n.max(0)).unwrap_or(usize::MAX)),
                None => {
                    return raise_dynamic_error(
                        ctx,
                        arena,
                        "bad argument #4 to 'gsub' (number expected)",
                    );
                }
            },
        };
        (sid, pid, repl_v, max_n, is_ct)
    };

    if !is_callable_or_tbl {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        let repl_bytes = format_dyn_val_bytes(arena, repl_val);
        let src_len = arena.try_str_bytes(src_id).map_or(0, <[u8]>::len);
        let max_bytes = if arena.max_total_bytes > 0 {
            arena.max_str_bytes().min(arena.remaining_total_bytes().max(src_len))
        } else {
            arena.max_str_bytes()
        };
        let mut scratch = core::mem::take(&mut arena.fmt_scratch);
        scratch.clear();
        let count_res = if let (Some(src), Some(pat)) =
            (arena.try_str_bytes(src_id), arena.try_str_bytes(pat_id))
        {
            try_lua_gsub_plain_into_counted(
                src,
                pat,
                &repl_bytes,
                max_reps,
                max_bytes,
                &mut scratch,
                Some(&mut ctx.fuel),
            )
        } else {
            Ok(0)
        };
        let count = match count_res {
            Ok(c) => c,
            Err(msg) => {
                arena.fmt_scratch = scratch;
                return raise_dynamic_error(ctx, arena, msg);
            }
        };
        let res =
            if count == 0 { make_tagged(KIND_STR, src_id) } else { arena.alloc_bytes(&scratch) };
        arena.fmt_scratch = scratch;
        ctx.check_arena_oom(arena);
        let count_val = arena.alloc_int(count as i64);
        arena.multi_rets.clear();
        arena.multi_rets.push(count_val);
        return res;
    }

    eval_gsub_callable_pinned(ctx_ptr, src_id, pat_id, repl_val, max_reps)
}

fn eval_gsub_callable_pinned(
    ctx_ptr: *mut JitMutatorContext,
    src_id: u32,
    pat_id: u32,
    repl_val: u64,
    max_reps: Option<usize>,
) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`; pin coerced `src_id`/`pat_id`
    // strings across arbitrary Lua callbacks (which may invoke `collectgarbage()`).
    let pin_base = unsafe { ctx_and_arena(ctx_ptr) }.map(|(_, _, arena)| {
        let base = arena.gc_state.c_temp_args.len();
        arena.gc_state.c_temp_args.push(make_tagged(KIND_STR, src_id));
        arena.gc_state.c_temp_args.push(make_tagged(KIND_STR, pat_id));
        base
    });
    super::coroutines::adjust_running_coro_non_yieldable(ctx_ptr, 1);
    let out = eval_string_gsub_callable_or_table(ctx_ptr, src_id, pat_id, repl_val, max_reps);
    super::coroutines::adjust_running_coro_non_yieldable(ctx_ptr, -1);
    if let Some(base) = pin_base {
        // SAFETY: `ctx_ptr` remains live after `eval_string_gsub_callable_or_table`.
        if let Some((_, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
            arena.gc_state.c_temp_args.truncate(base);
        }
    }
    out
}

fn append_gsub_repl_result(
    ctx_ptr: *mut JitMutatorContext,
    src_id: u32,
    (m_start, m_end): (usize, usize),
    rep_res: u64,
    max_bytes: usize,
    out: &mut Vec<u8>,
    changed: &mut bool,
) -> bool {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return false;
    };
    if ctx.status != 0 {
        return false;
    }
    let effective = if ctx.multi_rets_dirty == MULTI_RET_ZERO { DYN_NIL } else { rep_res };
    if is_truthy(effective) {
        if !is_string_or_number(arena, effective) {
            let got = dyn_val_type_name(arena, effective);
            let _ = raise_dynamic_error(ctx, arena, format!("invalid replacement value (a {got})"));
            return false;
        }
        *changed = true;
        append_dyn_val_bytes(arena, effective, out);
        if out.len() > max_bytes {
            let _ = raise_dynamic_error(ctx, arena, ERR_RESULTING_STRING_TOO_LARGE);
            return false;
        }
    } else if let Some(src) = arena.try_str_bytes(src_id) {
        let e = m_end.min(src.len());
        let s = m_start.min(e);
        if out.len().saturating_add(e - s) > max_bytes {
            let _ = raise_dynamic_error(ctx, arena, ERR_RESULTING_STRING_TOO_LARGE);
            return false;
        }
        out.extend_from_slice(&src[s..e]);
    }
    true
}

type GsubMatchSpan = (usize, usize, [Option<(usize, usize)>; MAX_PATTERN_CAPS]);

fn find_next_gsub_match(
    ctx_ptr: *mut JitMutatorContext,
    src_id: u32,
    pat_id: u32,
    pos: usize,
    max_bytes: usize,
    out: &mut Vec<u8>,
) -> Option<Option<GsubMatchSpan>> {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let (ctx, _, arena) = unsafe { ctx_and_arena(ctx_ptr) }?;
    let (Some(src), Some(pat)) = (arena.try_str_bytes(src_id), arena.try_str_bytes(pat_id)) else {
        return Some(None);
    };
    let m = match try_lua_str_find_multi_budgeted(src, pat, (pos + 1) as i64, false, &mut ctx.fuel)
    {
        Ok(m) => m,
        Err(msg) => {
            arena.fmt_scratch = core::mem::take(out);
            let _err_val = raise_dynamic_error(ctx, arena, msg);
            return None;
        }
    };
    if m.is_none() && pos < src.len() {
        if out.len().saturating_add(src.len() - pos) > max_bytes {
            arena.fmt_scratch = core::mem::take(out);
            let _err_val = raise_dynamic_error(ctx, arena, ERR_RESULTING_STRING_TOO_LARGE);
            return None;
        }
        out.extend_from_slice(&src[pos..]);
    }
    Some(m)
}

fn eval_string_gsub_callable_or_table(
    ctx_ptr: *mut JitMutatorContext,
    src_id: u32,
    pat_id: u32,
    repl_val: u64,
    max_replacements: Option<usize>,
) -> u64 {
    let max_reps = max_replacements.unwrap_or(usize::MAX);
    let (mut out, src_len, anchored, max_bytes) = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        let Some((_, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        let mut sc = core::mem::take(&mut arena.fmt_scratch);
        sc.clear();
        let slen = arena.str_bytes(src_id).len();
        let anch = arena.try_str_bytes(pat_id).is_some_and(|p| p.first() == Some(&b'^'));
        let limit = if arena.max_total_bytes > 0 {
            arena.max_str_bytes().min(arena.remaining_total_bytes().max(slen))
        } else {
            arena.max_str_bytes()
        };
        (sc, slen, anch, limit)
    };
    let (mut pos, mut count, mut changed, mut last_empty_end) = (0usize, 0usize, false, None);

    while pos <= src_len && count < max_reps {
        let Some(found) = find_next_gsub_match(ctx_ptr, src_id, pat_id, pos, max_bytes, &mut out)
        else {
            return DYN_NIL;
        };
        let Some((s1, e1, caps)) = found else {
            break;
        };
        if e1 < s1 && last_empty_end == Some(e1) {
            if !append_src_slice_checked(ctx_ptr, src_id, pos, pos + 1, max_bytes, &mut out) {
                restore_gsub_scratch(ctx_ptr, out);
                return DYN_NIL;
            }
            pos += 1;
            continue;
        }
        last_empty_end = Some(e1);
        let m_start = s1.saturating_sub(1).min(src_len);
        let m_end = e1.min(src_len);
        if m_start > pos
            && !append_src_slice_checked(ctx_ptr, src_id, pos, m_start, max_bytes, &mut out)
        {
            restore_gsub_scratch(ctx_ptr, out);
            return DYN_NIL;
        }
        let rep_res = invoke_gsub_repl_by_id(ctx_ptr, src_id, m_start, m_end, &caps, repl_val);
        if !append_gsub_repl_result(
            ctx_ptr,
            src_id,
            (m_start, m_end),
            rep_res,
            max_bytes,
            &mut out,
            &mut changed,
        ) {
            restore_gsub_scratch(ctx_ptr, out);
            return DYN_NIL;
        }
        count += 1;
        if anchored || count >= max_reps {
            if !append_src_slice_checked(ctx_ptr, src_id, m_end, src_len, max_bytes, &mut out) {
                restore_gsub_scratch(ctx_ptr, out);
                return DYN_NIL;
            }
            break;
        }
        if m_end > m_start {
            pos = m_end;
            if pos == src_len {
                break;
            }
        } else if m_start < src_len {
            if !append_src_slice_checked(ctx_ptr, src_id, m_start, m_start + 1, max_bytes, &mut out)
            {
                restore_gsub_scratch(ctx_ptr, out);
                return DYN_NIL;
            }
            pos = m_start + 1;
        } else {
            break;
        }
    }
    finish_gsub_result(ctx_ptr, src_id, changed, out, count)
}

fn finish_gsub_result(
    ctx_ptr: *mut JitMutatorContext,
    src_id: u32,
    changed: bool,
    out: Vec<u8>,
    count: usize,
) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((_, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let res = if !changed { make_tagged(KIND_STR, src_id) } else { arena.alloc_bytes(&out) };
    arena.fmt_scratch = out;
    let count_val = arena.alloc_int(count as i64);
    arena.multi_rets.clear();
    arena.multi_rets.push(count_val);
    res
}

fn restore_gsub_scratch(ctx_ptr: *mut JitMutatorContext, out: Vec<u8>) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    if let Some((_, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
        arena.fmt_scratch = out;
    }
}

fn append_src_slice_checked(
    ctx_ptr: *mut JitMutatorContext,
    src_id: u32,
    start: usize,
    end: usize,
    max_bytes: usize,
    out: &mut Vec<u8>,
) -> bool {
    if start >= end {
        return true;
    }
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
        if let Some(src) = arena.try_str_bytes(src_id) {
            let e = end.min(src.len());
            let s = start.min(e);
            if s < e {
                if out.len().saturating_add(e - s) > max_bytes {
                    let _ = raise_dynamic_error(ctx, arena, ERR_RESULTING_STRING_TOO_LARGE);
                    return false;
                }
                out.extend_from_slice(&src[s..e]);
            }
        }
    }
    true
}

fn invoke_gsub_repl_by_id(
    ctx_ptr: *mut JitMutatorContext,
    src_id: u32,
    m_start: usize,
    m_end: usize,
    caps: &[Option<(usize, usize)>; MAX_PATTERN_CAPS],
    repl_val: u64,
) -> u64 {
    if matches!(decode_tag(repl_val), Some((KIND_TABLE, _))) {
        let key = {
            // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
            let Some((_, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
                return DYN_NIL;
            };
            if let Some((cs, ce)) = caps[0] {
                alloc_capture_from_str_id(arena, src_id, cs, ce)
            } else {
                alloc_capture_from_str_id(arena, src_id, m_start, m_end)
            }
        };
        return jit_gen_table_get(ctx_ptr, repl_val, key);
    }
    let (nargs, a0, a1, a2) = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        let Some((_, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        if caps[0].is_none() {
            let v = alloc_capture_from_str_id(arena, src_id, m_start, m_end);
            (1u64, v, DYN_NIL, DYN_NIL)
        } else {
            let mut reg_args = [DYN_NIL; 3];
            let mut n = 0usize;
            for (cs, ce) in caps.iter().copied().flatten() {
                let v = alloc_capture_from_str_id(arena, src_id, cs, ce);
                if n < 3 {
                    reg_args[n] = v;
                } else {
                    if n == 3 {
                        arena.call_args.extend_from_slice(&reg_args);
                    }
                    arena.call_args.push(v);
                }
                n += 1;
            }
            (n as u64, reg_args[0], reg_args[1], reg_args[2])
        }
    };
    if nargs <= 3 {
        jit_gen_call_reg(ctx_ptr, repl_val, nargs, a0, a1, a2)
    } else {
        jit_gen_call(ctx_ptr, repl_val, nargs)
    }
}

/// Decode one UTF-8 codepoint starting at `pos` (`0`-based), returning `Ok((cp, next_pos))` or `Err(pos_1based)`.
pub(crate) fn decode_utf8_one(bytes: &[u8], pos: usize, lax: bool) -> Result<(u32, usize), usize> {
    let b0 = *bytes.get(pos).ok_or(pos + 1)?;
    if b0 < 0x80 {
        return Ok((u32::from(b0), pos + 1));
    }
    let (width, mut cp, min_cp): (usize, u32, u32) = if (b0 & 0xE0) == 0xC0 {
        (2, u32::from(b0 & 0x1F), 0x80)
    } else if (b0 & 0xF0) == 0xE0 {
        (3, u32::from(b0 & 0x0F), 0x800)
    } else if (b0 & 0xF8) == 0xF0 {
        (4, u32::from(b0 & 0x07), 0x10000)
    } else if lax && (b0 & 0xFC) == 0xF8 {
        (5, u32::from(b0 & 0x03), 0x20_0000)
    } else if lax && (b0 & 0xFE) == 0xFC {
        (6, u32::from(b0 & 0x01), 0x400_0000)
    } else {
        return Err(pos + 1);
    };
    if pos + width > bytes.len() {
        return Err(pos + 1);
    }
    for k in 1..width {
        let bk = bytes[pos + k];
        if (bk & 0xC0) != 0x80 {
            return Err(pos + 1);
        }
        cp = (cp << 6) | u32::from(bk & 0x3F);
    }
    if cp < min_cp || (!lax && (cp > 0x10FFFF || (0xD800..=0xDFFF).contains(&cp))) {
        return Err(pos + 1);
    }
    Ok((cp, pos + width))
}

/// Evaluate `utf8.char(...)`.
pub(crate) fn eval_utf8_char(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    args: &[u64],
) -> u64 {
    let mut out = Vec::with_capacity(args.len() * 2);
    for &arg in args {
        let Some(cp_i64) = coerce_to_int(arena, arg) else {
            return raise_dynamic_error(
                ctx,
                arena,
                "bad argument to 'utf8.char' (integer expected)",
            );
        };
        if !(0..=0x7FFF_FFFF).contains(&cp_i64) {
            return raise_dynamic_error(
                ctx,
                arena,
                "bad argument to 'utf8.char' (value out of range)",
            );
        }
        let cp = cp_i64 as u32;
        if let Some(ch) = char::from_u32(cp) {
            let mut buf = [0u8; 4];
            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
        } else if cp < 0x800 {
            out.push(0xC0 | ((cp >> 6) as u8));
            out.push(0x80 | ((cp & 0x3F) as u8));
        } else if cp < 0x1_0000 {
            out.push(0xE0 | ((cp >> 12) as u8));
            out.push(0x80 | (((cp >> 6) & 0x3F) as u8));
            out.push(0x80 | ((cp & 0x3F) as u8));
        } else if cp < 0x20_0000 {
            out.push(0xF0 | ((cp >> 18) as u8));
            out.push(0x80 | (((cp >> 12) & 0x3F) as u8));
            out.push(0x80 | (((cp >> 6) & 0x3F) as u8));
            out.push(0x80 | ((cp & 0x3F) as u8));
        } else if cp < 0x400_0000 {
            out.push(0xF8 | ((cp >> 24) as u8));
            out.push(0x80 | (((cp >> 18) & 0x3F) as u8));
            out.push(0x80 | (((cp >> 12) & 0x3F) as u8));
            out.push(0x80 | (((cp >> 6) & 0x3F) as u8));
            out.push(0x80 | ((cp & 0x3F) as u8));
        } else {
            out.push(0xFC | ((cp >> 30) as u8));
            out.push(0x80 | (((cp >> 24) & 0x3F) as u8));
            out.push(0x80 | (((cp >> 18) & 0x3F) as u8));
            out.push(0x80 | (((cp >> 12) & 0x3F) as u8));
            out.push(0x80 | (((cp >> 6) & 0x3F) as u8));
            out.push(0x80 | ((cp & 0x3F) as u8));
        }
    }
    arena.alloc_owned_bytes(out)
}

/// Evaluate `utf8.len(s [, i [, j [, lax]]])` zero-copy on `KIND_STR`.
pub(crate) fn eval_utf8_len(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    args: &[u64],
) -> u64 {
    let Some(a0) = check_string_arg(ctx, arena, args, 0, "len") else {
        return DYN_NIL;
    };
    let Some(i) = opt_integer_arg(ctx, arena, args, 1, 1, "len") else {
        return DYN_NIL;
    };
    let Some(j) = opt_integer_arg(ctx, arena, args, 2, -1, "len") else {
        return DYN_NIL;
    };
    let lax = args.get(3).is_some_and(|&v| is_truthy(v));
    let owned_tmp;
    let s: &[u8] = if let Some(b) = arena.get_bytes(a0) {
        b
    } else {
        owned_tmp = format_dyn_val_bytes(arena, a0);
        &owned_tmp
    };
    let slen = s.len() as i128;
    let posi = if i >= 0 { i128::from(i) } else { slen + 1 + i128::from(i) };
    let posj = if j >= 0 { i128::from(j) } else { slen + 1 + i128::from(j) };
    if posi < 1 || posi > slen + 1 {
        return raise_dynamic_error(
            ctx,
            arena,
            "bad argument #2 to 'len' (initial position out of bounds)",
        );
    }
    if posj > slen {
        return raise_dynamic_error(
            ctx,
            arena,
            "bad argument #3 to 'len' (final position out of bounds)",
        );
    }
    let outcome = scan_utf8_len(s, i, j, lax);
    match outcome {
        Ok(count) => arena.alloc_int(count),
        Err(bad_pos) => {
            let bp = arena.alloc_int(bad_pos as i64);
            arena.multi_rets.push(bp);
            DYN_NIL
        }
    }
}

fn scan_utf8_len(s: &[u8], i: i64, j: i64, lax: bool) -> Result<i64, usize> {
    let (s0, e0) = resolve_lua_sub_bounds(s.len(), i, j);
    let mut pos = s0;
    let mut count = 0i64;
    while pos < e0 {
        match decode_utf8_one(s, pos, lax) {
            Ok((_, next_pos)) if next_pos <= s.len() => {
                count += 1;
                pos = next_pos;
            }
            Err(bad_pos) => return Err(bad_pos),
            Ok(_) => return Err(pos + 1),
        }
    }
    Ok(count)
}

/// Evaluate `utf8.codepoint(s [, i [, j [, lax]]])` zero-copy on `KIND_STR`.
pub(crate) fn eval_utf8_codepoint(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    args: &[u64],
) -> u64 {
    let Some(a0) = check_string_arg(ctx, arena, args, 0, "codepoint") else {
        return DYN_NIL;
    };
    let Some(i) = opt_integer_arg(ctx, arena, args, 1, 1, "codepoint") else {
        return DYN_NIL;
    };
    let Some(j) = opt_integer_arg(ctx, arena, args, 2, i, "codepoint") else {
        return DYN_NIL;
    };
    let lax = args.get(3).is_some_and(|&v| is_truthy(v));
    let owned: Option<Vec<u8>> =
        if arena.get_bytes(a0).is_some() { None } else { Some(format_dyn_val_bytes(arena, a0)) };
    let mut first_opt: Option<u64> = None;
    let bad = {
        let s: &[u8] = if let Some(ref b) = owned {
            b.as_slice()
        } else if let Some((KIND_STR, sid)) = decode_tag(a0) {
            GeneralHostArena::resolve_str_slice(
                &arena.strings,
                &arena.str_descs,
                arena.strings_len,
                arena.direct_host_buf_view,
                arena.current_buf_str_id,
                sid,
            )
            .unwrap_or(&[])
        } else {
            &[]
        };
        let slen = s.len() as i128;
        let posi = if i >= 0 { i128::from(i) } else { slen + 1 + i128::from(i) };
        let pose = if j >= 0 { i128::from(j) } else { slen + 1 + i128::from(j) };
        if posi < 1 {
            return raise_dynamic_error(
                ctx,
                arena,
                "bad argument #2 to 'codepoint' (out of bounds)",
            );
        }
        if pose > slen {
            return raise_dynamic_error(
                ctx,
                arena,
                "bad argument #3 to 'codepoint' (out of bounds)",
            );
        }
        if posi > pose {
            ctx.multi_rets_dirty = super::MULTI_RET_ZERO;
            return DYN_NIL;
        }
        let s0 = (posi - 1) as usize;
        let e0 = pose as usize;
        let mut pos = s0;
        let mut err = false;
        const MAX_CODEPOINT_RESULTS: usize = 1_000_000;
        let mut count = 0usize;
        let mut too_many = false;
        while pos < e0 {
            if count >= MAX_CODEPOINT_RESULTS {
                too_many = true;
                break;
            }
            match decode_utf8_one(s, pos, lax) {
                Ok((cp, next_pos)) => {
                    let v = super::encode_inline_int(i64::from(cp));
                    if first_opt.is_none() {
                        first_opt = Some(v);
                    } else {
                        arena.multi_rets.push(v);
                    }
                    count += 1;
                    pos = next_pos;
                }
                Err(_) => {
                    err = true;
                    break;
                }
            }
        }
        (err, too_many, count)
    };
    let (bad, too_many, cp_count) = bad;
    ctx.fuel = ctx.fuel.saturating_sub(cp_count as i64);
    if too_many {
        arena.multi_rets.clear();
        return raise_dynamic_error(ctx, arena, "too many results to unpack");
    }
    if bad {
        arena.multi_rets.clear();
        return raise_dynamic_error(ctx, arena, "invalid UTF-8 code");
    }
    first_opt.unwrap_or(DYN_NIL)
}

/// Evaluate `utf8.offset(s, n [, i])` zero-copy on `KIND_STR`.
pub(crate) fn eval_utf8_offset(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    args: &[u64],
) -> u64 {
    let Some(a0) = check_string_arg(ctx, arena, args, 0, "offset") else {
        return DYN_NIL;
    };
    let Some(n) = check_integer_arg(ctx, arena, args, 1, "offset") else {
        return DYN_NIL;
    };
    let raw_i_opt = match args.get(2).copied() {
        None => None,
        Some(v) if v == DYN_NIL => None,
        Some(_) => match check_integer_arg(ctx, arena, args, 2, "offset") {
            Some(v) => Some(v),
            None => return DYN_NIL,
        },
    };
    let res = if let Some(s) = arena.get_bytes(a0) {
        compute_utf8_offset(s, n, raw_i_opt)
    } else {
        let s = format_dyn_val_bytes(arena, a0);
        compute_utf8_offset(&s, n, raw_i_opt)
    };
    match res {
        Ok(Some(pos1)) => arena.alloc_int(pos1 as i64),
        Ok(None) => DYN_NIL,
        Err(msg) => raise_dynamic_error(ctx, arena, msg),
    }
}

fn compute_utf8_offset(
    s: &[u8],
    n: i64,
    raw_i_opt: Option<i64>,
) -> Result<Option<usize>, &'static str> {
    let default_i = if n >= 0 { 1 } else { (s.len() as i64) + 1 };
    let raw_i = raw_i_opt.unwrap_or(default_i);
    let eff_i = if raw_i < 0 { (s.len() as i64) + raw_i + 1 } else { raw_i };
    let Some(seq) = crate::lua::seq_index::LuaSeqIndex::from_1based(eff_i)
        .filter(|i| i.zero_based() <= s.len())
    else {
        return Err("position out of bounds in 'utf8.offset'");
    };
    let mut pos = seq.zero_based();
    let is_cont = |b: u8| (b & 0xC0) == 0x80;
    if n == 0 {
        while pos > 0 && pos < s.len() && is_cont(s[pos]) {
            pos -= 1;
        }
        return Ok(Some(pos + 1));
    }
    if pos < s.len() && is_cont(s[pos]) {
        return Err("initial position is a continuation byte");
    }
    if n < 0 {
        let mut rem = n.unsigned_abs().min(s.len() as u64 + 1) as usize;
        while rem > 0 {
            if pos == 0 {
                return Ok(None);
            }
            pos -= 1;
            while pos > 0 && is_cont(s[pos]) {
                pos -= 1;
            }
            rem -= 1;
        }
        return Ok(Some(pos + 1));
    }
    let mut rem = ((n - 1) as u64).min(s.len() as u64 + 1) as usize;
    while rem > 0 {
        if pos >= s.len() {
            return Ok(None);
        }
        pos += 1;
        while pos < s.len() && is_cont(s[pos]) {
            pos += 1;
        }
        rem -= 1;
    }
    Ok(Some(pos + 1))
}

/// Evaluate ISO Lua 5.4 `utf8.codes(s [, lax])`, returning the stateless triple `(iter, s, 0)`.
pub(crate) fn eval_utf8_codes(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    args: &[u64],
) -> u64 {
    let Some(a0) = check_string_arg(ctx, arena, args, 0, "codes") else {
        return DYN_NIL;
    };
    let lax = args.get(1).is_some_and(|&v| is_truthy(v));
    if arena.get_bytes(a0).and_then(|s| s.first()).is_some_and(|&b0| (b0 & 0xC0) == 0x80) {
        return raise_dynamic_error(ctx, arena, "bad argument #1 to 'codes' (invalid UTF-8 code)");
    }
    let iter_builtin = if lax {
        super::runtime_builtins::GeneralBuiltin::Utf8IterLax
    } else {
        super::runtime_builtins::GeneralBuiltin::Utf8IterStrict
    };
    let iter_fn =
        make_tagged(KIND_CLOSURE, super::fast_types::BUILTIN_CLOSURE_BIT | (iter_builtin as u32));
    arena.multi_rets.clear();
    arena.multi_rets.push(a0);
    arena.multi_rets.push(super::encode_inline_int(0));
    ctx.multi_rets_dirty = super::MULTI_RET_MANY;
    iter_fn
}

/// Stateless iterator returned by `utf8.codes(s [, lax])` matching PUC-Rio `lutf8lib.c:iter_aux`.
pub(crate) fn eval_utf8_codes_iter(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    args: &[u64],
    strict: bool,
) -> u64 {
    let Some(a0) = check_string_arg(ctx, arena, args, 0, "utf8.codes") else {
        return DYN_NIL;
    };
    let raw_n = args.get(1).copied().and_then(|v| coerce_to_int(arena, v)).unwrap_or(0);
    let owned_tmp: Vec<u8>;
    let s: &[u8] = if let Some(b) = arena.get_bytes(a0) {
        b
    } else {
        owned_tmp = format_dyn_val_bytes(arena, a0);
        &owned_tmp
    };
    let Ok(mut n) = usize::try_from(raw_n as u64) else {
        arena.multi_rets.clear();
        ctx.multi_rets_dirty = super::MULTI_RET_ZERO;
        return DYN_NIL;
    };
    if n < s.len() {
        while n < s.len() && (s[n] & 0xC0) == 0x80 {
            n += 1;
        }
    }
    if n >= s.len() {
        arena.multi_rets.clear();
        ctx.multi_rets_dirty = super::MULTI_RET_ZERO;
        return DYN_NIL;
    }
    let Ok((cp, next_pos)) = decode_utf8_one(s, n, !strict) else {
        arena.multi_rets.clear();
        return raise_dynamic_error(ctx, arena, "invalid UTF-8 code");
    };
    if s.get(next_pos).is_some_and(|&b| (b & 0xC0) == 0x80) {
        arena.multi_rets.clear();
        return raise_dynamic_error(ctx, arena, "invalid UTF-8 code");
    }
    arena.multi_rets.clear();
    arena.multi_rets.push(super::encode_inline_int(i64::from(cp)));
    ctx.multi_rets_dirty = super::MULTI_RET_MANY;
    arena.alloc_int((n + 1) as i64)
}

mod table_and_xpcall;
pub(crate) use self::table_and_xpcall::*;
