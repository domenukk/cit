//! Single-pass lexical scanner, identifier extractor, and `cit.{pick,lex,extract_idents}`
//! arena evaluators for [`super`].

use rustc_hash::FxHashSet;

use super::super::fast_types::{
    JitMapEntry, JitStrDesc, JitTableFast, TBL_FLAG_DENSE_BORDER, TBL_FLAG_IS_METATABLE,
};
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
use super::super::runtime::ctx_and_arena_fast;
use super::super::runtime::{coerce_to_int, format_dyn_val_bytes};
use super::super::runtime_builtins::{next_splitmix_u64, GeneralBuiltin};
use super::super::table_index::record_ctx_map_slot_hint;
use super::super::{
    decode_tag, make_tagged, GeneralHostArena, JitTable, DYN_NIL, KIND_STR, KIND_TABLE,
    MAX_ARENA_ITEMS,
};
use super::{
    eval_grammar_expand, LexToken, LexTokenKind, DEFAULT_IDENT_MAX_COUNT, DEFAULT_IDENT_MIN_LEN,
    DEFAULT_LEX_MAX_TOKENS, MAX_EXTRACTED_IDENTS, MAX_LEX_TOKENS,
};
use crate::jit::mutator_jit::JitMutatorContext;

const LEX_FIELD_NAMES: [&[u8]; 5] = [b"kind", b"text", b"pos", b"end_pos", b"depth"];
const EIGHT_SPACES_U64: u64 = 0x2020_2020_2020_2020;

const WS_LUT: [bool; 256] = {
    let mut lut = [false; 256];
    let mut i = 0usize;
    while i < 256 {
        let b = i as u8;
        lut[i] = matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0c);
        i += 1;
    }
    lut
};

pub(super) const IDENT_START_LUT: [bool; 256] = {
    let mut lut = [false; 256];
    let mut i = 0usize;
    while i < 256 {
        let b = i as u8;
        lut[i] = b.is_ascii_alphabetic() || b == b'_' || b == b'$';
        i += 1;
    }
    lut
};

const IDENT_CONT_LUT: [bool; 256] = {
    let mut lut = [false; 256];
    let mut i = 0usize;
    while i < 256 {
        let b = i as u8;
        lut[i] = b.is_ascii_alphanumeric() || b == b'_' || b == b'$';
        i += 1;
    }
    lut
};

#[inline]
const fn is_two_char_op(a: u8, b: u8) -> bool {
    matches!(
        (a, b),
        (b'=' | b'~' | b'!' | b'<' | b'>', b'=')
            | (b'<', b'<')
            | (b'>', b'>')
            | (b'/', b'/')
            | (b'.', b'.')
            | (b':', b':')
            | (b'-' | b'=', b'>')
            | (b'&', b'&')
            | (b'|', b'|')
    )
}

#[inline]
fn skip_ascii_ws(src: &[u8], mut i: usize) -> usize {
    let n = src.len();
    while i + 8 <= n {
        let w = u64::from_le_bytes([
            src[i],
            src[i + 1],
            src[i + 2],
            src[i + 3],
            src[i + 4],
            src[i + 5],
            src[i + 6],
            src[i + 7],
        ]);
        if w == EIGHT_SPACES_U64 {
            i += 8;
            continue;
        }
        if !WS_LUT[src[i] as usize] {
            return i;
        }
        if WS_LUT[src[i + 1] as usize] && WS_LUT[src[i + 2] as usize] && WS_LUT[src[i + 3] as usize]
        {
            i += 4;
        } else {
            i += 1;
        }
    }
    while i < n && WS_LUT[src[i] as usize] {
        i += 1;
    }
    i
}

#[inline]
fn scan_ident_end(src: &[u8], start: usize) -> usize {
    let n = src.len();
    let mut e = start + 1;
    while e + 8 <= n {
        let s = &src[e..e + 8];
        if IDENT_CONT_LUT[s[0] as usize]
            && IDENT_CONT_LUT[s[1] as usize]
            && IDENT_CONT_LUT[s[2] as usize]
            && IDENT_CONT_LUT[s[3] as usize]
        {
            if IDENT_CONT_LUT[s[4] as usize]
                && IDENT_CONT_LUT[s[5] as usize]
                && IDENT_CONT_LUT[s[6] as usize]
                && IDENT_CONT_LUT[s[7] as usize]
            {
                e += 8;
                continue;
            }
            e += 4;
            break;
        }
        break;
    }
    while e < n && IDENT_CONT_LUT[src[e] as usize] {
        e += 1;
    }
    e
}

fn skip_ws_and_comments(src: &[u8], mut i: usize, line_comment: &[u8]) -> usize {
    let n = src.len();
    let cmt_first = line_comment.first().copied();
    while i < n {
        let ws_end = skip_ascii_ws(src, i);
        if ws_end >= n {
            return n;
        }
        i = ws_end;
        let b = src[i];
        if cmt_first == Some(b) && src[i..].starts_with(line_comment) {
            i += line_comment.len();
            match memchr::memchr(b'\n', &src[i..]) {
                Some(rel) => i += rel + 1,
                None => return n,
            }
        } else if b == b'/' && i + 1 < n && src[i + 1] == b'*' {
            i += 2;
            loop {
                let Some(rel) = memchr::memchr(b'*', &src[i..]) else {
                    return n;
                };
                let star = i + rel;
                if star + 1 >= n {
                    return n;
                }
                if src[star + 1] == b'/' {
                    i = star + 2;
                    break;
                }
                i = star + 1;
            }
        } else {
            break;
        }
    }
    i
}

fn scan_quoted_literal(src: &[u8], start: usize) -> usize {
    let quote = src[start];
    let n = src.len();
    let mut i = start + 1;
    while i < n {
        let Some(rel) = memchr::memchr2(quote, b'\\', &src[i..]) else {
            return n;
        };
        let pos = i + rel;
        if src[pos] == b'\\' {
            i = (pos + 2).min(n);
        } else if pos + 1 < n && src[pos + 1] == quote {
            i = pos + 2;
        } else {
            return pos + 1;
        }
    }
    n
}

fn scan_number_literal(src: &[u8], start: usize) -> (usize, LexTokenKind) {
    let n = src.len();
    let mut i = start;
    if i + 1 < n && src[i] == b'0' && matches!(src[i + 1], b'x' | b'X') {
        i += 2;
        while i < n && (src[i].is_ascii_hexdigit() || src[i] == b'_') {
            i += 1;
        }
        return (i, LexTokenKind::Int);
    }
    let mut is_float = false;
    while i < n && (src[i].is_ascii_digit() || src[i] == b'_') {
        i += 1;
    }
    if i < n && src[i] == b'.' && (i + 1 >= n || src[i + 1] != b'.') {
        is_float = true;
        i += 1;
        while i < n && src[i].is_ascii_digit() {
            i += 1;
        }
    }
    if i < n && matches!(src[i], b'e' | b'E') {
        let mut e = i + 1;
        if e < n && matches!(src[e], b'+' | b'-') {
            e += 1;
        }
        if e < n && src[e].is_ascii_digit() {
            is_float = true;
            i = e + 1;
            while i < n && src[i].is_ascii_digit() {
                i += 1;
            }
        }
    }
    (i, if is_float { LexTokenKind::Float } else { LexTokenKind::Int })
}

pub(super) fn lex_source_tokens_into(
    src: &[u8],
    line_comment: &[u8],
    max_tokens: usize,
    out: &mut Vec<LexToken>,
) {
    let cap = max_tokens.min(MAX_LEX_TOKENS);
    out.clear();
    if out.capacity() < cap.min(64) {
        out.reserve(cap.min(64) - out.capacity());
    }
    let mut depth = 0u32;
    let mut i = 0usize;
    let n = src.len();
    while i < n && out.len() < cap {
        i = skip_ws_and_comments(src, i, line_comment);
        if i >= n {
            break;
        }
        let b = src[i];
        if IDENT_START_LUT[b as usize] {
            let e = scan_ident_end(src, i);
            out.push(LexToken { kind: LexTokenKind::Ident, start: i, end: e, depth });
            i = e;
        } else if b.is_ascii_digit() {
            let (e, kind) = scan_number_literal(src, i);
            out.push(LexToken { kind, start: i, end: e, depth });
            i = e;
        } else if matches!(b, b'\'' | b'"' | b'`') {
            let e = scan_quoted_literal(src, i);
            out.push(LexToken { kind: LexTokenKind::Str, start: i, end: e, depth });
            i = e;
        } else if matches!(b, b'(' | b'[' | b'{') {
            out.push(LexToken { kind: LexTokenKind::Delim, start: i, end: i + 1, depth });
            depth = depth.saturating_add(1);
            i += 1;
        } else if matches!(b, b')' | b']' | b'}') {
            depth = depth.saturating_sub(1);
            out.push(LexToken { kind: LexTokenKind::Delim, start: i, end: i + 1, depth });
            i += 1;
        } else if i + 1 < n && is_two_char_op(b, src[i + 1]) {
            out.push(LexToken { kind: LexTokenKind::Op, start: i, end: i + 2, depth });
            i += 2;
        } else {
            out.push(LexToken { kind: LexTokenKind::Op, start: i, end: i + 1, depth });
            i += 1;
        }
    }
}

/// Tokenize `src` in a single $O(n)$ pass while respecting quotes, escapes, comments, and nesting.
#[must_use]
pub fn lex_source_tokens(src: &[u8], line_comment: &[u8], max_tokens: usize) -> Vec<LexToken> {
    let mut out = Vec::new();
    lex_source_tokens_into(src, line_comment, max_tokens, &mut out);
    out
}

fn extract_unique_ident_spans_into<'a>(
    src: &'a [u8],
    min_len: usize,
    max_count: usize,
    line_comment: &[u8],
    out: &mut Vec<(usize, usize)>,
) {
    out.clear();
    let cap = max_count.min(MAX_EXTRACTED_IDENTS);
    if cap == 0 {
        return;
    }
    let mut inline_fp = [0u32; 24];
    let mut seen: Option<FxHashSet<&'a [u8]>> = None;
    let mut i = 0usize;
    let n = src.len();
    while i < n && out.len() < cap {
        i = skip_ws_and_comments(src, i, line_comment);
        if i >= n {
            break;
        }
        let b = src[i];
        if IDENT_START_LUT[b as usize] {
            let e = scan_ident_end(src, i);
            let slice = &src[i..e];
            if slice.len() >= min_len {
                let fp = ((slice.len() as u32) << 8) | u32::from(b);
                let is_new = if let Some(ref mut set) = seen {
                    set.insert(slice)
                } else if out.len() < inline_fp.len() {
                    let dup = inline_fp[..out.len()]
                        .iter()
                        .enumerate()
                        .any(|(k, &pfp)| pfp == fp && &src[out[k].0..out[k].1] == slice);
                    if !dup {
                        inline_fp[out.len()] = fp;
                    }
                    !dup
                } else {
                    let mut set = FxHashSet::with_capacity_and_hasher(cap, Default::default());
                    for &(s, en) in out.iter() {
                        set.insert(&src[s..en]);
                    }
                    let inserted = set.insert(slice);
                    seen = Some(set);
                    inserted
                };
                if is_new {
                    out.push((i, e));
                }
            }
            i = e;
        } else if matches!(b, b'\'' | b'"' | b'`') {
            i = scan_quoted_literal(src, i);
        } else if b.is_ascii_digit() {
            i = scan_number_literal(src, i).0;
        } else {
            i += 1;
        }
    }
}

/// Extract unique live identifiers outside string literals and comments in first-seen order.
#[must_use]
pub fn extract_unique_idents(
    src: &[u8],
    min_len: usize,
    max_count: usize,
    line_comment: &[u8],
) -> Vec<Vec<u8>> {
    let mut spans = Vec::new();
    extract_unique_ident_spans_into(src, min_len, max_count, line_comment, &mut spans);
    spans.into_iter().map(|(s, e)| src[s..e].to_vec()).collect()
}

/// Dispatch `builtin_id` in `185..=189` (`pick`, `lex`, `extract_idents`, `grammar_expand`, `remap_idents`).
pub(crate) fn dispatch_grammar_builtin(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    builtin_id: u64,
    args: &[u64],
) -> u64 {
    match builtin_id {
        x if x == GeneralBuiltin::LuaflPick as u64 => eval_pick(ctx, arena, args),
        x if x == GeneralBuiltin::LuaflLex as u64 => eval_lex(ctx, arena, args),
        x if x == GeneralBuiltin::LuaflExtractIdents as u64 => eval_extract_idents(arena, args),
        x if x == GeneralBuiltin::LuaflGrammarExpand as u64 => {
            eval_grammar_expand(ctx, arena, args)
        }
        x if x == GeneralBuiltin::LuaflRemapIdents as u64 => {
            super::preparsed::eval_remap_idents(ctx, arena, args)
        }
        _ => DYN_NIL,
    }
}

/// Direct leaf helper for `cit.pick(tbl)`.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) extern "C" fn jit_gen_pick_fast(ctx_ptr: *mut JitMutatorContext, tval: u64) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, arena)) = (unsafe { ctx_and_arena_fast(ctx_ptr) }) else {
        return DYN_NIL;
    };
    ctx.multi_rets_dirty = 0;
    eval_pick(ctx, arena, &[tval])
}

/// Direct leaf helper for `cit.lex(src [, comment [, max_tokens]])`.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) extern "C" fn jit_gen_lex_fast(
    ctx_ptr: *mut JitMutatorContext,
    a0: u64,
    a1: u64,
    a2: u64,
) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, arena)) = (unsafe { ctx_and_arena_fast(ctx_ptr) }) else {
        return DYN_NIL;
    };
    ctx.multi_rets_dirty = 0;
    let out = eval_lex(ctx, arena, &[a0, a1, a2]);
    ctx.tables_ptr = arena.table_headers.as_mut_ptr();
    ctx.tables_len = arena.tables_len;
    ctx.strings_ptr = arena.str_descs.as_ptr();
    ctx.strings_len = arena.strings_len;
    ctx.check_arena_oom(arena);
    out
}

/// Direct leaf helper for `cit.extract_idents(src [, min_len [, max_count [, comment]]])`.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) extern "C" fn jit_gen_extract_idents_fast(
    ctx_ptr: *mut JitMutatorContext,
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, arena)) = (unsafe { ctx_and_arena_fast(ctx_ptr) }) else {
        return DYN_NIL;
    };
    ctx.multi_rets_dirty = 0;
    let out = eval_extract_idents(arena, &[a0, a1, a2, a3]);
    ctx.tables_ptr = arena.table_headers.as_mut_ptr();
    ctx.tables_len = arena.tables_len;
    ctx.strings_ptr = arena.str_descs.as_ptr();
    ctx.strings_len = arena.strings_len;
    ctx.check_arena_oom(arena);
    out
}

/// Direct leaf helper for `cit.grammar_expand(rules, start_sym [, max_depth [, env]])`.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) extern "C" fn jit_gen_grammar_expand_fast(
    ctx_ptr: *mut JitMutatorContext,
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, arena)) = (unsafe { ctx_and_arena_fast(ctx_ptr) }) else {
        return DYN_NIL;
    };
    ctx.multi_rets_dirty = 0;
    let out = eval_grammar_expand(ctx, arena, &[a0, a1, a2, a3]);
    ctx.strings_ptr = arena.str_descs.as_ptr();
    ctx.strings_len = arena.strings_len;
    ctx.check_arena_oom(arena);
    out
}

fn eval_pick(ctx: &mut JitMutatorContext, arena: &mut GeneralHostArena, args: &[u64]) -> u64 {
    let Some(tval) = args.first().copied() else {
        return DYN_NIL;
    };
    let Some((KIND_TABLE, tid)) = decode_tag(tval) else {
        return DYN_NIL;
    };
    let border = arena.table_border_len(tid);
    if border <= 0 {
        return DYN_NIL;
    }
    let idx = 1 + (next_splitmix_u64(&mut ctx.seed) % (border as u64)) as i64;
    arena.table_get_int_key(tid, idx)
}

fn find_or_intern_const_str(arena: &mut GeneralHostArena, bytes: &[u8]) -> Option<u32> {
    if let Some(sid) = arena.find_const_str_id(bytes) {
        return Some(sid);
    }
    if arena.strings_len == arena.const_str_count && arena.const_str_count + 1 < MAX_ARENA_ITEMS {
        let v = arena.alloc_bytes(bytes);
        if !arena.oom_raised {
            if let Some((KIND_STR, sid)) = decode_tag(v) {
                arena.const_str_count = arena.strings_len;
                arena.sync_const_str_hashes();
                return Some(sid);
            }
        }
    }
    let v = arena.alloc_bytes(bytes);
    if arena.oom_raised {
        return None;
    }
    decode_tag(v).and_then(|(k, sid)| (k == KIND_STR).then_some(sid))
}

fn ensure_lex_interns(arena: &mut GeneralHostArena) -> bool {
    if arena.grammar_scratch.interns_ready {
        return true;
    }
    let mut key_sids = [0u32; 5];
    let mut key_tags = [0u64; 5];
    let mut has_non_dedup = false;
    for (i, name) in LEX_FIELD_NAMES.into_iter().enumerate() {
        let Some(sid) = find_or_intern_const_str(arena, name) else {
            return false;
        };
        arena.ensure_str_hash(sid);
        if (sid as usize) >= arena.dedup_const_str_count {
            has_non_dedup = true;
        }
        key_sids[i] = sid;
        key_tags[i] = make_tagged(KIND_STR, sid);
    }
    let mut kind_vals = [DYN_NIL; 6];
    for k in LexTokenKind::ALL {
        let Some(sid) = find_or_intern_const_str(arena, k.as_bytes()) else {
            return false;
        };
        arena.ensure_str_hash(sid);
        kind_vals[k as usize] = make_tagged(KIND_STR, sid);
    }
    let mut ascii_vals = [0u64; 128];
    for (sid, s) in arena.strings[..arena.const_str_count].iter().enumerate() {
        if s.len() == 1 && s[0] < 128 && ascii_vals[s[0] as usize] == 0 {
            ascii_vals[s[0] as usize] = make_tagged(KIND_STR, sid as u32);
        }
    }
    arena.grammar_scratch.lex_key_sids = key_sids;
    arena.grammar_scratch.lex_key_tags = key_tags;
    arena.grammar_scratch.lex_has_non_dedup_key = has_non_dedup;
    arena.grammar_scratch.lex_kind_vals = kind_vals;
    arena.grammar_scratch.const_ascii_vals = ascii_vals;
    if key_sids.iter().all(|&s| (s as usize) < arena.const_str_count)
        && kind_vals
            .iter()
            .all(|&v| decode_tag(v).is_some_and(|(_, s)| (s as usize) < arena.const_str_count))
    {
        arena.grammar_scratch.interns_ready = true;
    }
    true
}

#[inline]
pub(super) fn resolve_str_arg_sid(arena: &mut GeneralHostArena, val: Option<u64>) -> Option<u32> {
    let v = val?;
    if v == DYN_NIL {
        return Some(0);
    }
    if let Some((KIND_STR, sid)) = decode_tag(v) {
        if (sid as usize) < arena.strings_len {
            return Some(sid);
        }
    }
    let formatted = format_dyn_val_bytes(arena, v);
    let av = arena.alloc_owned_bytes(formatted);
    decode_tag(av).and_then(|(k, sid)| (k == KIND_STR).then_some(sid))
}

#[inline]
fn alloc_substr_from_sid(
    arena: &mut GeneralHostArena,
    src_sid: u32,
    start: usize,
    end: usize,
) -> u64 {
    if start >= end {
        return make_tagged(KIND_STR, 0);
    }
    let s_idx = src_sid as usize;
    let new_idx = arena.strings_len;
    if !arena.oom_raised
        && s_idx < new_idx
        && new_idx < arena.strings.len()
        && new_idx < MAX_ARENA_ITEMS
    {
        arena.strings_len = new_idx + 1;
        let (ptr, len) = {
            let (left, right) = arena.strings.split_at_mut(new_idx);
            let src_full = GeneralHostArena::resolve_str_slice(
                left,
                &arena.str_descs,
                new_idx,
                arena.direct_host_buf_view,
                arena.current_buf_str_id,
                src_sid,
            )
            .unwrap_or(&[]);
            let Some(slice) = src_full.get(start..end) else {
                return make_tagged(KIND_STR, 0);
            };
            let out = &mut right[0];
            out.clear();
            out.extend_from_slice(slice);
            (out.as_ptr(), out.len())
        };
        if new_idx >= arena.str_descs.len() {
            arena.str_descs.resize(new_idx + 1, JitStrDesc::default());
        }
        arena.str_descs[new_idx] = JitStrDesc { ptr, len };
        return make_tagged(KIND_STR, new_idx as u32);
    }
    if new_idx >= MAX_ARENA_ITEMS || arena.oom_raised {
        arena.raise_arena_oom();
        return make_tagged(KIND_STR, 0);
    }
    let Some(slice) = arena.str_bytes(src_sid).get(start..end) else {
        return make_tagged(KIND_STR, 0);
    };
    let bytes = slice.to_vec();
    arena.alloc_owned_bytes(bytes)
}

#[inline]
fn fast_span_hash32(slice: &[u8]) -> u32 {
    let n = slice.len();
    let head =
        u32::from(slice[0]) | (u32::from(slice[n >> 1]) << 8) | (u32::from(slice[n - 1]) << 16);
    let tail = if n >= 4 {
        u32::from_le_bytes([slice[n - 4], slice[n - 3], slice[n - 2], slice[n - 1]])
    } else {
        head
    };
    let h = head.wrapping_mul(0x9E37_79B9) ^ tail.rotate_left(13) ^ ((n as u32) << 24);
    (h ^ (h >> 16)).max(1)
}

#[inline]
fn alloc_interned_call_substr(
    arena: &mut GeneralHostArena,
    src_sid: u32,
    start: usize,
    end: usize,
) -> u64 {
    let len = end.saturating_sub(start);
    if len == 0 {
        return make_tagged(KIND_STR, 0);
    }
    if len == 1 {
        let Some(&b) = arena.str_bytes(src_sid).get(start) else {
            return make_tagged(KIND_STR, 0);
        };
        return arena.alloc_single_byte(b);
    }
    if len <= 24 {
        let Some(span) = arena.str_bytes(src_sid).get(start..end) else {
            return make_tagged(KIND_STR, 0);
        };
        if let Some(csid) = arena.find_const_str_id(span) {
            return make_tagged(KIND_STR, csid);
        }
    }
    if len > 48 {
        return alloc_substr_from_sid(arena, src_sid, start, end);
    }
    if arena.grammar_scratch.span_cache.len() < 256 {
        arena.grammar_scratch.span_cache.resize(256, (0, 0));
    }
    let epoch = arena.grammar_scratch.call_epoch;
    let Some(src_span) = arena.str_bytes(src_sid).get(start..end) else {
        return make_tagged(KIND_STR, 0);
    };
    let h32 = fast_span_hash32(src_span);
    let slot = (h32 as usize) & 255;
    let tag_key = (u64::from(epoch) << 32) | u64::from(h32);
    let (cached_k, cached_v) = arena.grammar_scratch.span_cache[slot];
    if cached_k == tag_key {
        let csid = (cached_v & 0xFFFF_FFFF) as usize;
        if csid < arena.strings_len
            && csid != (src_sid as usize)
            && arena.str_descs.get(csid).is_some_and(|d| d.len == len)
            && arena.str_bytes(csid as u32) == src_span
        {
            return cached_v;
        }
    }
    let v = alloc_substr_from_sid(arena, src_sid, start, end);
    if !arena.oom_raised {
        arena.grammar_scratch.span_cache[slot] = (tag_key, v);
    }
    v
}

#[inline]
fn alloc_token_text_cached(
    arena: &mut GeneralHostArena,
    src_sid: u32,
    start: usize,
    end: usize,
) -> u64 {
    if end == start + 1 {
        let Some(&b) = arena.str_bytes(src_sid).get(start) else {
            return make_tagged(KIND_STR, 0);
        };
        if b < 128 {
            let const_v = arena.grammar_scratch.const_ascii_vals[b as usize];
            if const_v != 0 {
                return const_v;
            }
        }
        return arena.alloc_single_byte(b);
    }
    alloc_interned_call_substr(arena, src_sid, start, end)
}

#[inline]
fn try_reuse_lex_table_slot(
    tbl: &mut JitTable,
    hdr_opt: Option<&JitTableFast>,
    entry_tmpl: &[JitMapEntry; 5],
    has_dyn_key: bool,
) -> bool {
    if tbl.flags != TBL_FLAG_DENSE_BORDER
        || !tbl.array.is_empty()
        || !tbl.map_index.is_empty()
        || tbl.has_int_map_keys
        || tbl.has_dyn_str_key != has_dyn_key
        || tbl.map.len() != 5
    {
        return false;
    }
    let Some(hdr) = hdr_opt else {
        return false;
    };
    if hdr.map_ptr.cast_const() != tbl.map.as_ptr()
        || hdr.map_len != 5
        || hdr.array_dense_len != 0
        || hdr.flags != TBL_FLAG_DENSE_BORDER
        || hdr.array_len != 0
    {
        return false;
    }
    if tbl.map[0].key != entry_tmpl[0].key
        || tbl.map[1].key != entry_tmpl[1].key
        || tbl.map[2].key != entry_tmpl[2].key
        || tbl.map[3].key != entry_tmpl[3].key
        || tbl.map[4].key != entry_tmpl[4].key
    {
        return false;
    }
    tbl.map[0].val = entry_tmpl[0].val;
    tbl.map[1].val = entry_tmpl[1].val;
    tbl.map[2].val = entry_tmpl[2].val;
    tbl.map[3].val = entry_tmpl[3].val;
    tbl.map[4].val = entry_tmpl[4].val;
    true
}

#[inline]
fn alloc_preshaped_lex_table(
    arena: &mut GeneralHostArena,
    entry_tmpl: &[JitMapEntry; 5],
    has_dyn_key: bool,
) -> Option<u64> {
    let tid_idx = arena.tables_len;
    if tid_idx >= MAX_ARENA_ITEMS || arena.oom_raised {
        arena.raise_arena_oom();
        return None;
    }
    arena.tables_len = tid_idx + 1;
    if tid_idx < arena.tables.len()
        && try_reuse_lex_table_slot(
            &mut arena.tables[tid_idx],
            arena.table_headers.get(tid_idx),
            entry_tmpl,
            has_dyn_key,
        )
    {
        return Some(make_tagged(KIND_TABLE, tid_idx as u32));
    }
    let map_ptr = if tid_idx < arena.tables.len() {
        let tbl = &mut arena.tables[tid_idx];
        if !tbl.array.is_empty() {
            tbl.array.clear();
        }
        if !tbl.map_index.is_empty() {
            tbl.map_index.clear();
        }
        if (tbl.flags & TBL_FLAG_IS_METATABLE) != 0 {
            tbl.mm_index = DYN_NIL;
            tbl.mm_arith = [DYN_NIL; 7];
            tbl.has_protected_mt = false;
        }
        tbl.has_sparse_tail = false;
        tbl.array_high_water = 0;
        tbl.flags = TBL_FLAG_DENSE_BORDER;
        tbl.metatable = None;
        tbl.has_dyn_str_key = has_dyn_key;
        tbl.has_int_map_keys = false;
        tbl.tombstones = 0;
        tbl.map_version = 0;
        tbl.map.clear();
        tbl.map.extend_from_slice(entry_tmpl);
        tbl.map.as_mut_ptr()
    } else {
        let mut map = Vec::with_capacity(8);
        map.extend_from_slice(entry_tmpl);
        let ptr = map.as_mut_ptr();
        arena.tables.push(JitTable {
            array: Vec::new(),
            map,
            map_index: Vec::new(),
            has_sparse_tail: false,
            array_high_water: 0,
            flags: TBL_FLAG_DENSE_BORDER,
            metatable: None,
            mm_index: DYN_NIL,
            mm_arith: [DYN_NIL; 7],
            has_protected_mt: false,
            has_dyn_str_key: has_dyn_key,
            has_int_map_keys: false,
            tombstones: 0,
            map_version: 0,
        });
        ptr
    };
    let arr_ptr = arena.tables[tid_idx].array.as_mut_ptr();
    if tid_idx >= arena.table_headers.len() {
        arena.table_headers.resize(tid_idx + 1, JitTableFast::default());
    }
    arena.table_headers[tid_idx] = JitTableFast {
        map_ptr,
        map_len: 5,
        array_dense_len: 0,
        array_ptr: arr_ptr,
        flags: TBL_FLAG_DENSE_BORDER,
        array_len: 0,
    };
    Some(make_tagged(KIND_TABLE, tid_idx as u32))
}

fn eval_lex(ctx: &mut JitMutatorContext, arena: &mut GeneralHostArena, args: &[u64]) -> u64 {
    if !ensure_lex_interns(arena) {
        return DYN_NIL;
    }
    let Some(src_sid) = resolve_str_arg_sid(arena, args.first().copied()) else {
        return DYN_NIL;
    };
    let comment_sid = resolve_str_arg_sid(arena, args.get(1).copied()).unwrap_or(0);
    let max_toks = args
        .get(2)
        .and_then(|&v| coerce_to_int(arena, v))
        .map_or(DEFAULT_LEX_MAX_TOKENS, |n| n.max(0) as usize)
        .min(MAX_LEX_TOKENS);
    let mut tokens = core::mem::take(&mut arena.grammar_scratch.tokens);
    {
        let src_b = arena.str_bytes(src_sid);
        let cmt_b = arena.str_bytes(comment_sid);
        let used_cache = super::preparsed::with_cached_preparsed(src_b, cmt_b, |pre| {
            tokens.clear();
            let take = max_toks.min(pre.tokens().len());
            tokens.extend_from_slice(&pre.tokens()[..take]);
        })
        .is_some();
        if !used_cache {
            lex_source_tokens_into(src_b, cmt_b, max_toks, &mut tokens);
        }
    }
    let (out_tid, out_val) = arena.alloc_table();
    if out_val == DYN_NIL || tokens.is_empty() {
        arena.grammar_scratch.tokens = tokens;
        return out_val;
    }
    let key_sids = arena.grammar_scratch.lex_key_sids;
    let key_tags = arena.grammar_scratch.lex_key_tags;
    let has_dyn_key = arena.grammar_scratch.lex_has_non_dedup_key;
    let kind_vals = arena.grammar_scratch.lex_kind_vals;
    for (pos, &sid) in key_sids.iter().enumerate() {
        if (sid as usize) < arena.dedup_const_str_count {
            record_ctx_map_slot_hint(ctx, sid, pos);
        }
    }
    let mut entry_tmpl = [
        JitMapEntry { key: key_tags[0], val: 0 },
        JitMapEntry { key: key_tags[1], val: 0 },
        JitMapEntry { key: key_tags[2], val: 0 },
        JitMapEntry { key: key_tags[3], val: 0 },
        JitMapEntry { key: key_tags[4], val: 0 },
    ];
    let need_hdrs = arena.tables_len.saturating_add(tokens.len()).min(MAX_ARENA_ITEMS);
    if arena.table_headers.len() < need_hdrs {
        arena.table_headers.resize(need_hdrs, JitTableFast::default());
    }
    if let Some(out_tbl) = arena.tables.get_mut(out_tid as usize) {
        if out_tbl.array.capacity() < tokens.len() {
            out_tbl.array.reserve(tokens.len() - out_tbl.array.capacity());
        }
    }
    for &tok in &tokens {
        if arena.oom_raised || arena.tables_len + 1 >= MAX_ARENA_ITEMS {
            if !arena.oom_raised {
                arena.raise_arena_oom();
            }
            break;
        }
        let text_val = alloc_token_text_cached(arena, src_sid, tok.start, tok.end);
        entry_tmpl[0].val = kind_vals[tok.kind as usize];
        entry_tmpl[1].val = text_val;
        entry_tmpl[2].val = super::super::encode_inline_int((tok.start + 1) as i64);
        entry_tmpl[3].val = super::super::encode_inline_int(tok.end as i64);
        entry_tmpl[4].val = super::super::encode_inline_int(i64::from(tok.depth));
        let Some(tval) = alloc_preshaped_lex_table(arena, &entry_tmpl, has_dyn_key) else {
            break;
        };
        arena.tables[out_tid as usize].array.push(tval);
    }
    let out_len = arena.tables[out_tid as usize].array.len() as u32;
    arena.tables[out_tid as usize].has_sparse_tail = false;
    arena.tables[out_tid as usize].flags = TBL_FLAG_DENSE_BORDER;
    arena.set_table_dense_len(out_tid, out_len);
    arena.sync_table_header(out_tid);
    tokens.clear();
    arena.grammar_scratch.tokens = tokens;
    out_val
}

fn eval_extract_idents(arena: &mut GeneralHostArena, args: &[u64]) -> u64 {
    let Some(src_sid) = resolve_str_arg_sid(arena, args.first().copied()) else {
        return DYN_NIL;
    };
    let min_len = args
        .get(1)
        .and_then(|&v| coerce_to_int(arena, v))
        .map_or(DEFAULT_IDENT_MIN_LEN, |n| n.max(1) as usize);
    let max_cnt = args
        .get(2)
        .and_then(|&v| coerce_to_int(arena, v))
        .map_or(DEFAULT_IDENT_MAX_COUNT, |n| n.max(0) as usize)
        .min(MAX_EXTRACTED_IDENTS);
    let comment_sid = resolve_str_arg_sid(arena, args.get(3).copied()).unwrap_or(0);
    let mut spans = core::mem::take(&mut arena.grammar_scratch.ident_spans);
    {
        let src_b = arena.str_bytes(src_sid);
        let cmt_b = arena.str_bytes(comment_sid);
        let used_cache = super::preparsed::with_cached_preparsed(src_b, cmt_b, |pre| {
            if !pre.exhausted_all_idents() && min_len > 1 {
                return false;
            }
            spans.clear();
            for &(s, e) in pre.ident_spans() {
                if spans.len() >= max_cnt {
                    break;
                }
                let (su, eu) = (s as usize, e as usize);
                if eu.saturating_sub(su) >= min_len {
                    spans.push((su, eu));
                }
            }
            true
        })
        .unwrap_or(false);
        if !used_cache {
            extract_unique_ident_spans_into(src_b, min_len, max_cnt, cmt_b, &mut spans);
        }
    }
    let (tid, tval) = arena.alloc_table();
    if tval == DYN_NIL {
        arena.grammar_scratch.ident_spans = spans;
        return DYN_NIL;
    }
    if let Some(tbl) = arena.tables.get_mut(tid as usize) {
        if tbl.array.capacity() < spans.len() {
            tbl.array.reserve(spans.len() - tbl.array.capacity());
        }
    }
    for &(s, e) in &spans {
        if arena.oom_raised {
            break;
        }
        let iv = alloc_interned_call_substr(arena, src_sid, s, e);
        arena.tables[tid as usize].array.push(iv);
    }
    let n = arena.tables[tid as usize].array.len() as u32;
    arena.tables[tid as usize].has_sparse_tail = false;
    arena.tables[tid as usize].flags = TBL_FLAG_DENSE_BORDER;
    arena.set_table_dense_len(tid, n);
    arena.sync_table_header(tid);
    spans.clear();
    arena.grammar_scratch.ident_spans = spans;
    tval
}
