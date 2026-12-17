//! Extended Lua 5.4 `string.pack` / `string.unpack` / `string.packsize` (`s[n]`, `c[n]`, `z`, `x`),
//! `string.match`, `string.gmatch`, and pattern unit tests (`boajit::jit::mutator_jit::lua_pattern_ext`).

use super::general::runtime::{coerce_to_int, format_dyn_val_bytes, raise_dynamic_error};
use super::general::{GeneralHostArena, DYN_NIL};
use super::lua_pattern::{
    class_end, is_pattern_meta_byte, lookup_compiled_charset, match_here, rand_below_usize,
    AsciiCharSet, FirstByteFilter, LuaMultiFindSpan, MatchState, PatternAtom, MAX_PATTERN_CAPS,
    MAX_SAMPLED_SPANS,
};
use super::JitMutatorContext;

pub(crate) use super::lua_simd::{
    adler32_slice_simd, advance_to_balanced_special_simd, advance_to_top_level_special_simd,
};

const MAX_BOUNDED_QUANT_REP: usize = 4_096;
const MAX_BOUNDED_QUANT_DIGITS: usize = 4;
/// Native endianness flag used by Lua 5.4 default and `'='` pack/unpack options.
pub(crate) const LUA_PACK_NATIVE_BE: bool = cfg!(target_endian = "big");
/// Byte width of Lua 5.4 `j`/`J` (`lua_Integer` / `lua_Unsigned` = 64-bit).
pub(crate) const LUA_PACK_INT_BYTES: usize = 8;
/// Byte width of Lua 5.4 `l`/`L` (platform C `long` / `unsigned long`).
pub(crate) const LUA_PACK_LONG_BYTES: usize = core::mem::size_of::<std::os::raw::c_long>();
/// Byte width of Lua 5.4 `T` (`size_t`).
const LUA_PACK_SIZET_BYTES: usize = core::mem::size_of::<usize>();
/// Default byte width of Lua 5.4 `i`/`I` without an explicit digit suffix.
pub(crate) const LUA_PACK_DEFAULT_INT_BYTES: usize = 4;
/// Maximum supported explicit integer byte width in `iN`/`IN`/`sN` (`1..=16`, Lua 5.4 §6.4.2).
pub(crate) const LUA_PACK_MAX_INT_BYTES: usize = 16;
/// Lua 5.4 error text for out-of-range integer pack/unpack widths (`0` or `> 16`).
pub(crate) const LUA_PACK_INT_LIMIT_ERR: &str = "integral size out of limits [1,16]";

#[inline]
fn push_checked_slice(
    out: &mut Vec<u8>,
    bytes: &[u8],
    max_limit: usize,
) -> Result<(), &'static str> {
    if out.len().saturating_add(bytes.len()) > max_limit {
        return Err(super::general::ERR_RESULTING_STRING_TOO_LARGE);
    }
    out.extend_from_slice(bytes);
    Ok(())
}

/// Format `src` with Lua 5.4 `string.format("%q", s)` escaping, returning an error if `max_limit` is exceeded.
pub(crate) fn lua_quote_bytes_checked(
    src: &[u8],
    out: &mut Vec<u8>,
    max_limit: usize,
) -> Result<(), &'static str> {
    push_checked_slice(out, b"\"", max_limit)?;
    for (i, &b) in src.iter().enumerate() {
        match b {
            b'"' | b'\\' => push_checked_slice(out, &[b'\\', b], max_limit)?,
            b'\n' => push_checked_slice(out, b"\\\n", max_limit)?,
            0..=31 | 127 => {
                let next_is_digit = src.get(i + 1).is_some_and(u8::is_ascii_digit);
                if next_is_digit || b >= 100 {
                    let esc = [b'\\', b'0' + (b / 100), b'0' + ((b / 10) % 10), b'0' + (b % 10)];
                    push_checked_slice(out, &esc, max_limit)?;
                } else if b >= 10 {
                    let esc = [b'\\', b'0' + (b / 10), b'0' + (b % 10)];
                    push_checked_slice(out, &esc, max_limit)?;
                } else {
                    let esc = [b'\\', b'0' + b];
                    push_checked_slice(out, &esc, max_limit)?;
                }
            }
            _ => {
                if out.len() >= max_limit {
                    return Err(super::general::ERR_RESULTING_STRING_TOO_LARGE);
                }
                out.push(b);
            }
        }
    }
    push_checked_slice(out, b"\"", max_limit)
}

#[cfg(test)]
pub(crate) fn lua_quote_bytes(src: &[u8], out: &mut Vec<u8>) {
    let _ = lua_quote_bytes_checked(src, out, usize::MAX);
}

#[inline]
fn parse_quant_digits(pat: &[u8], start: usize) -> Option<(usize, usize)> {
    let mut k = start;
    let mut val = 0usize;
    let mut digits = 0usize;
    while digits < MAX_BOUNDED_QUANT_DIGITS {
        let Some(&b) = pat.get(k) else { break };
        if !b.is_ascii_digit() {
            break;
        }
        val = val * 10 + usize::from(b - b'0');
        k += 1;
        digits += 1;
    }
    (digits > 0).then_some((val, k))
}

#[inline]
fn can_attach_bounded_quant(pat: &[u8], p_idx: usize) -> bool {
    match pat.get(p_idx).copied() {
        Some(b'[' | b'.') => true,
        Some(b'%') => pat.get(p_idx + 1).is_some_and(u8::is_ascii_alphabetic),
        Some(b) => b.is_ascii_alphanumeric(),
        None => false,
    }
}

#[inline]
pub(crate) fn try_parse_post_atom_bounded_quant(
    pat: &[u8],
    p_idx: usize,
    q_idx: usize,
) -> Option<(usize, usize, usize)> {
    if !can_attach_bounded_quant(pat, p_idx) || pat.get(q_idx) != Some(&b'{') {
        return None;
    }
    let (min_rep, after_min) = parse_quant_digits(pat, q_idx + 1)?;
    if min_rep > MAX_BOUNDED_QUANT_REP {
        return None;
    }
    match pat.get(after_min).copied()? {
        b'}' => Some((min_rep, min_rep, after_min + 1)),
        b',' => {
            if pat.get(after_min + 1) == Some(&b'}') {
                return Some((min_rep, usize::MAX, after_min + 2));
            }
            let (max_rep, after_max) = parse_quant_digits(pat, after_min + 1)?;
            (min_rep <= max_rep
                && max_rep <= MAX_BOUNDED_QUANT_REP
                && pat.get(after_max) == Some(&b'}'))
            .then_some((min_rep, max_rep, after_max + 1))
        }
        _ => None,
    }
}

#[inline]
pub(crate) fn is_optional_quantifier(
    pat: &[u8],
    item_p: usize,
    item_end: usize,
    quant: Option<u8>,
) -> bool {
    matches!(quant, Some(b'?' | b'*' | b'-'))
        || matches!(try_parse_post_atom_bounded_quant(pat, item_p, item_end), Some((0, _, _)))
}

#[inline]
pub(crate) fn has_post_atom_quantifier(pat: &[u8], p_idx: usize, q_idx: usize) -> bool {
    matches!(pat.get(q_idx).copied(), Some(b'?' | b'*' | b'-'))
        || try_parse_post_atom_bounded_quant(pat, p_idx, q_idx).is_some()
}

pub(crate) fn match_bounded_quantified_item(
    st: &mut MatchState<'_>,
    h_idx: usize,
    p_idx: usize,
    atom: PatternAtom,
    depth: usize,
) -> Result<Option<usize>, &'static str> {
    let item_end = atom.item_end as usize;
    let Some((min_rep, max_rep, next_p)) =
        try_parse_post_atom_bounded_quant(st.compiled.pat(), p_idx, item_end)
    else {
        return Ok(None);
    };
    let rem = &st.haystack[h_idx..];
    let cap = rem.len().min(max_rep);
    let avail = st.compiled.atom_count_prefix(atom, &rem[..cap]);
    if avail < min_rep {
        return Ok(None);
    }
    let mut count = avail;
    loop {
        if let Some(res) = match_here(st, h_idx + count, next_p, depth)? {
            return Ok(Some(res));
        }
        if count == min_rep {
            return Ok(None);
        }
        count -= 1;
    }
}

#[inline]
pub(crate) fn try_build_tail_plus_set(
    pat: &[u8],
    tail_idx: usize,
    atoms: &[Option<PatternAtom>],
    charsets: &[AsciiCharSet],
) -> Option<AsciiCharSet> {
    if tail_idx >= pat.len() {
        return None;
    }
    let item_end = atoms
        .get(tail_idx)
        .copied()
        .flatten()
        .map_or_else(|| class_end(pat, tail_idx), |a| a.item_end as usize);
    if item_end + 1 == pat.len() && pat.get(item_end) == Some(&b'+') {
        lookup_compiled_charset(atoms, charsets, tail_idx)
    } else {
        None
    }
}

/// Find top-level separator byte `sep_b` in `haystack` at nesting depth 0 outside `()`, `[]`, `{}`,
/// and quoted string literals.
#[must_use]
pub fn lua_find_top_level(
    haystack: &[u8],
    sep_b: u8,
    start_1based: Option<i64>,
    seed: &mut u64,
) -> Option<usize> {
    if haystack.is_empty() {
        return None;
    }
    let start_idx = match start_1based {
        Some(pos) if pos < 0 => {
            let neg_mag = usize::try_from(pos.unsigned_abs()).unwrap_or(usize::MAX);
            haystack.len().saturating_sub(neg_mag)
        }
        Some(pos) => usize::try_from(pos.saturating_sub(1)).unwrap_or(usize::MAX),
        None => 0usize,
    };
    if start_idx >= haystack.len() {
        return None;
    }
    let (mut positions, mut pos_len) = ([0usize; MAX_SAMPLED_SPANS * 2], 0usize);
    let (mut dp, mut db, mut dbr, mut i) = (0usize, 0usize, 0usize, start_idx);
    while i < haystack.len() && pos_len < MAX_SAMPLED_SPANS * 2 {
        i = advance_to_top_level_special_simd(haystack, i, sep_b);
        if i >= haystack.len() {
            break;
        }
        let b = haystack[i];
        if b == b'\'' || b == b'"' {
            i = skip_quoted_literal_simd(haystack, i + 1, b);
            continue;
        }
        if dp == 0 && db == 0 && dbr == 0 && b == sep_b {
            positions[pos_len] = i + 1;
            pos_len += 1;
            if start_1based.is_some() {
                return Some(i + 1);
            }
        }
        match b {
            b'(' => dp = dp.saturating_add(1),
            b')' => dp = dp.saturating_sub(1),
            b'[' => db = db.saturating_add(1),
            b']' => db = db.saturating_sub(1),
            b'{' => dbr = dbr.saturating_add(1),
            b'}' => dbr = dbr.saturating_sub(1),
            _ => {}
        }
        i += 1;
    }
    (pos_len > 0).then(|| positions[rand_below_usize(seed, pos_len)])
}

#[inline]
pub(crate) fn try_build_cap_pair_lit_filter(
    pat: &[u8],
    first_item_end: usize,
    set1: AsciiCharSet,
    atoms: &[Option<PatternAtom>],
    charsets: &[AsciiCharSet],
) -> Option<FirstByteFilter> {
    if pat.first() != Some(&b'(') || pat.get(first_item_end) != Some(&b'+') {
        return None;
    }
    let close1 = first_item_end + 1;
    if pat.get(close1) != Some(&b')') {
        return None;
    }
    let lit = *pat.get(close1 + 1)?;
    if is_pattern_meta_byte(lit) || set1.contains(lit) || pat.get(close1 + 2) != Some(&b'(') {
        return None;
    }
    let p2 = close1 + 3;
    let end2 = atoms
        .get(p2)
        .copied()
        .flatten()
        .map_or_else(|| class_end(pat, p2), |a| a.item_end as usize);
    if end2 + 2 == pat.len() && pat.get(end2) == Some(&b'+') && pat.get(end2 + 1) == Some(&b')') {
        let set2 = lookup_compiled_charset(atoms, charsets, p2)?;
        Some(FirstByteFilter::CapPairLit { set1, lit, set2 })
    } else {
        None
    }
}

#[inline]
pub(crate) fn find_short_prefix(hay: &[u8], prefix: &[u8]) -> Option<usize> {
    if prefix.len() == 2 {
        let (b0, b1) = (prefix[0], prefix[1]);
        let mut off = 0usize;
        while off + 2 <= hay.len() {
            let rel = memchr::memchr(b0, &hay[off..hay.len() - 1])?;
            let pos = off + rel;
            if hay[pos + 1] == b1 {
                return Some(pos);
            }
            off = pos + 1;
        }
        None
    } else {
        memchr::memmem::find(hay, prefix)
    }
}

#[inline]
pub(crate) fn find_cap_pair_lit(
    haystack: &[u8],
    mut s0: usize,
    set1: &AsciiCharSet,
    lit: u8,
    set2: &AsciiCharSet,
) -> Option<LuaMultiFindSpan> {
    while s0 + 2 < haystack.len() {
        let rel = memchr::memchr(lit, &haystack[s0 + 1..haystack.len() - 1])?;
        let eq_pos = s0 + 1 + rel;
        if set1.contains(haystack[eq_pos - 1]) && set2.contains(haystack[eq_pos + 1]) {
            let mut c1_start = eq_pos - 1;
            while c1_start > s0 && set1.contains(haystack[c1_start - 1]) {
                c1_start -= 1;
            }
            let c2_len = set2.count_matching_prefix(&haystack[eq_pos + 1..]).max(1);
            let e0 = eq_pos + 1 + c2_len;
            let mut caps = [None; MAX_PATTERN_CAPS];
            caps[0] = Some((c1_start, eq_pos));
            caps[1] = Some((eq_pos + 1, e0));
            return Some((c1_start + 1, e0, caps));
        }
        s0 = eq_pos;
    }
    None
}

/// Fast-forward past a `'...'` or `"..."` quoted string literal starting at `start` (after the opening quote),
/// using SIMD `memchr::memchr2(quote, b'\\')` to skip non-special interior spans in 32-byte chunks.
#[inline]
pub(crate) fn skip_quoted_literal_simd(haystack: &[u8], mut i: usize, quote: u8) -> usize {
    while i < haystack.len() {
        let Some(rel) = memchr::memchr2(quote, b'\\', &haystack[i..]) else {
            return haystack.len();
        };
        i += rel;
        if haystack[i] == b'\\' {
            i = (i + 2).min(haystack.len());
        } else {
            return i + 1;
        }
    }
    haystack.len()
}

const MAX_PACKSIZE_RESULT: usize = i32::MAX as usize;
const PACK_RESULT_TOO_LARGE_ERR: &str = "format result too large";

fn parse_decimal_checked(fmt: &[u8], i: &mut usize) -> Result<Option<usize>, String> {
    let start = *i;
    let mut val = 0usize;
    while *i < fmt.len() && fmt[*i].is_ascii_digit() {
        let digit = usize::from(fmt[*i] - b'0');
        let Some(next) = val
            .checked_mul(10)
            .and_then(|v| v.checked_add(digit))
            .filter(|&v| v <= MAX_PACKSIZE_RESULT)
        else {
            break;
        };
        val = next;
        *i += 1;
    }
    if *i == start {
        return Ok(None);
    }
    Ok(Some(val))
}

#[inline]
fn checked_pack_add(total: usize, delta: usize) -> Result<usize, String> {
    total
        .checked_add(delta)
        .filter(|&sum| sum <= MAX_PACKSIZE_RESULT)
        .ok_or_else(|| String::from(PACK_RESULT_TOO_LARGE_ERR))
}

#[inline]
fn ensure_pack_out_budget(out_len: usize, extra: usize, max_bytes: usize) -> Result<(), String> {
    match out_len.checked_add(extra) {
        Some(total) if total <= max_bytes => Ok(()),
        _ => Err(String::from(super::general::ERR_RESULTING_STRING_TOO_LARGE)),
    }
}

pub(crate) fn parse_decimal_opt(fmt: &[u8], i: &mut usize) -> Option<usize> {
    let start = *i;
    let mut val = 0usize;
    while *i < fmt.len() && fmt[*i].is_ascii_digit() {
        val = val.saturating_mul(10).saturating_add(usize::from(fmt[*i] - b'0'));
        *i += 1;
    }
    (*i > start).then_some(val)
}

#[inline]
pub(crate) fn parse_checked_pack_int_width(
    fmt: &[u8],
    i: &mut usize,
    default_width: usize,
) -> Result<usize, String> {
    let w = parse_decimal_opt(fmt, i).unwrap_or(default_width);
    if w == 0 || w > LUA_PACK_MAX_INT_BYTES {
        Err(format!("integral size ({w}) out of limits [1,{LUA_PACK_MAX_INT_BYTES}]"))
    } else {
        Ok(w)
    }
}

/// Decoded item produced by zero-copy [`lua_string_unpack_slices`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum LuaUnpackItem {
    /// Unpacked signed or unsigned integer value.
    Int(i64),
    /// Unpacked IEEE-754 `f32`/`f64` value widened to `f64`.
    Float(f64),
    /// Zero-copy 0-based byte range `start..end` inside the input `data` slice (`'z'`, `'c'`, `'s'`).
    BytesSpan(usize, usize),
}

#[inline]
fn parse_pack_max_align(fmt: &[u8], i: &mut usize) -> Result<usize, String> {
    let align = parse_decimal_opt(fmt, i).unwrap_or(LUA_PACK_INT_BYTES);
    if align == 0 || align > 16 {
        Err(format!("integral size ({align}) out of limits [1,16]"))
    } else {
        Ok(align)
    }
}

#[inline]
fn compute_pack_pad(pos: usize, field_size: usize, max_align: usize) -> Result<usize, String> {
    let align = field_size.min(max_align);
    if align <= 1 {
        return Ok(0);
    }
    if !align.is_power_of_two() {
        return Err(String::from("format asks for alignment not power of 2"));
    }
    Ok((align - (pos & (align - 1))) & (align - 1))
}

#[inline]
fn parse_x_align_target(fmt: &[u8], i: &mut usize) -> Result<usize, String> {
    let ch = *fmt.get(*i).ok_or_else(|| String::from("invalid next option for option 'X'"))?;
    *i += 1;
    match ch {
        b'b' | b'B' => Ok(1),
        b'h' | b'H' => Ok(2),
        b'f' => Ok(4),
        b'l' | b'L' => Ok(LUA_PACK_LONG_BYTES),
        b'j' | b'J' | b'd' | b'n' => Ok(LUA_PACK_INT_BYTES),
        b'T' => Ok(LUA_PACK_SIZET_BYTES),
        b'i' | b'I' => parse_checked_pack_int_width(fmt, i, LUA_PACK_DEFAULT_INT_BYTES),
        _ => Err(String::from("invalid next option for option 'X'")),
    }
}

/// Compute `string.packsize(fmt)` with structured error diagnostics and `!n`/`X` alignment.
pub fn try_lua_string_packsize(fmt: &[u8]) -> Result<usize, String> {
    let mut total = 0usize;
    let mut max_align = 1usize;
    let mut i = 0usize;
    while i < fmt.len() {
        let ch = fmt[i];
        i += 1;
        let sz = match ch {
            b' ' | b'>' | b'<' | b'=' => continue,
            b'!' => {
                max_align = parse_pack_max_align(fmt, &mut i)?;
                continue;
            }
            b'X' => {
                let target = parse_x_align_target(fmt, &mut i)?;
                let pad = compute_pack_pad(total, target, max_align)?;
                total = checked_pack_add(total, pad)?;
                continue;
            }
            b'x' => {
                total = checked_pack_add(total, 1)?;
                continue;
            }
            b'c' => {
                let n = parse_decimal_checked(fmt, &mut i)?
                    .ok_or_else(|| String::from("missing size for format option 'c'"))?;
                total = checked_pack_add(total, n)?;
                continue;
            }
            b'b' | b'B' => 1,
            b'h' | b'H' => 2,
            b'f' => 4,
            b'l' | b'L' => LUA_PACK_LONG_BYTES,
            b'j' | b'J' | b'd' | b'n' => LUA_PACK_INT_BYTES,
            b'T' => LUA_PACK_SIZET_BYTES,
            b'i' | b'I' => parse_checked_pack_int_width(fmt, &mut i, LUA_PACK_DEFAULT_INT_BYTES)?,
            b'z' => return Err(String::from("variable-length format")),
            b's' => {
                let _ = parse_checked_pack_int_width(fmt, &mut i, LUA_PACK_SIZET_BYTES)?;
                return Err(String::from("variable-length format"));
            }
            other => return Err(format!("invalid format option '{}'", char::from(other))),
        };
        let pad = compute_pack_pad(total, sz, max_align)?;
        total = checked_pack_add(total, pad)?;
        total = checked_pack_add(total, sz)?;
    }
    Ok(total)
}

/// Compute `string.packsize(fmt)` for fixed-size Lua 5.4 pack formats (returns `None` on invalid, `z`, or `s`).
#[must_use]
pub fn lua_string_packsize(fmt: &[u8]) -> Option<usize> {
    try_lua_string_packsize(fmt).ok()
}

/// Fallible Lua 5.4 `string.pack(fmt, v1, v2, ...)` validating integer widths (`1..=16`) and option syntax.
pub(crate) fn try_eval_lua_string_pack_ext(
    arena: &GeneralHostArena,
    fmt: &[u8],
    args: &[u64],
) -> Result<Vec<u8>, String> {
    let max_bytes = arena.max_str_bytes();
    let mut out = Vec::new();
    let mut is_be = LUA_PACK_NATIVE_BE;
    let mut max_align = 1usize;
    let mut i = 0usize;
    let mut arg_idx = 0usize;
    while i < fmt.len() {
        let ch = fmt[i];
        i += 1;
        match ch {
            b' ' => continue,
            b'>' => {
                is_be = true;
                continue;
            }
            b'<' => {
                is_be = false;
                continue;
            }
            b'=' => {
                is_be = LUA_PACK_NATIVE_BE;
                continue;
            }
            b'!' => {
                max_align = parse_pack_max_align(fmt, &mut i)?;
                continue;
            }
            b'X' => {
                let target = parse_x_align_target(fmt, &mut i)?;
                let pad = compute_pack_pad(out.len(), target, max_align)?;
                ensure_pack_out_budget(out.len(), pad, max_bytes)?;
                out.resize(out.len() + pad, 0);
                continue;
            }
            b'x' => {
                ensure_pack_out_budget(out.len(), 1, max_bytes)?;
                out.push(0);
                continue;
            }
            b'f' => {
                let pad = compute_pack_pad(out.len(), 4, max_align)?;
                ensure_pack_out_budget(out.len(), pad + 4, max_bytes)?;
                out.resize(out.len() + pad, 0);
                let f = check_pack_number_arg(arena, args, arg_idx)? as f32;
                arg_idx += 1;
                out.extend_from_slice(&if is_be { f.to_be_bytes() } else { f.to_le_bytes() });
                continue;
            }
            b'd' | b'n' => {
                let pad = compute_pack_pad(out.len(), 8, max_align)?;
                ensure_pack_out_budget(out.len(), pad + 8, max_bytes)?;
                out.resize(out.len() + pad, 0);
                let f = check_pack_number_arg(arena, args, arg_idx)?;
                arg_idx += 1;
                out.extend_from_slice(&if is_be { f.to_be_bytes() } else { f.to_le_bytes() });
                continue;
            }
            b'z' | b'c' | b's' => {
                pack_string_spec(
                    arena,
                    ch,
                    fmt,
                    &mut i,
                    (is_be, max_align),
                    (args, &mut arg_idx),
                    &mut out,
                )?;
                continue;
            }
            _ => {}
        }
        let width = match ch {
            b'B' | b'b' => 1usize,
            b'H' | b'h' => 2usize,
            b'L' | b'l' => LUA_PACK_LONG_BYTES,
            b'J' | b'j' => LUA_PACK_INT_BYTES,
            b'T' => LUA_PACK_SIZET_BYTES,
            b'I' | b'i' => parse_checked_pack_int_width(fmt, &mut i, LUA_PACK_DEFAULT_INT_BYTES)?,
            other => return Err(format!("invalid format option '{}'", char::from(other))),
        };
        let pad = compute_pack_pad(out.len(), width, max_align)?;
        ensure_pack_out_budget(out.len(), pad + width, max_bytes)?;
        out.resize(out.len() + pad, 0);
        let val = check_pack_int_arg(arena, args, arg_idx)?;
        arg_idx += 1;
        let signed = matches!(ch, b'b' | b'h' | b'l' | b'j' | b'i');
        append_checked_int_bytes(&mut out, val, width, signed, is_be)?;
    }
    Ok(out)
}

fn check_pack_number_arg(
    arena: &GeneralHostArena,
    args: &[u64],
    arg_idx: usize,
) -> Result<f64, String> {
    let arg_no = arg_idx + 2;
    let Some(&v) = args.get(arg_idx) else {
        return Err(format!("bad argument #{arg_no} to 'pack' (number expected, got no value)"));
    };
    arena.get_number_as_f64(v).ok_or_else(|| {
        let got = super::general::runtime::dyn_val_type_name(arena, v);
        format!("bad argument #{arg_no} to 'pack' (number expected, got {got})")
    })
}

fn check_pack_int_arg(
    arena: &GeneralHostArena,
    args: &[u64],
    arg_idx: usize,
) -> Result<i64, String> {
    let arg_no = arg_idx + 2;
    let Some(&v) = args.get(arg_idx) else {
        return Err(format!("bad argument #{arg_no} to 'pack' (number expected, got no value)"));
    };
    if let Some(iv) = coerce_to_int(arena, v) {
        return Ok(iv);
    }
    if arena.get_number_as_f64(v).is_some() {
        Err(format!("bad argument #{arg_no} to 'pack' (number has no integer representation)"))
    } else {
        let got = super::general::runtime::dyn_val_type_name(arena, v);
        Err(format!("bad argument #{arg_no} to 'pack' (number expected, got {got})"))
    }
}

#[inline]
fn append_checked_int_bytes(
    out: &mut Vec<u8>,
    val: i64,
    width: usize,
    signed: bool,
    is_be: bool,
) -> Result<(), String> {
    if width < 8 {
        let bits = width * 8;
        if signed {
            let lim = 1i64 << (bits - 1);
            if val < -lim || val >= lim {
                return Err(String::from("integer overflow"));
            }
        } else if (val as u64) >= (1u64 << bits) {
            return Err(String::from("unsigned overflow"));
        }
    }
    let ext = if signed && val < 0 { 0xFFu8 } else { 0x00u8 };
    let raw = val as u64;
    for b_idx in 0..width {
        let pos = if is_be { width - 1 - b_idx } else { b_idx };
        let byte = if pos < 8 { ((raw >> (pos * 8)) & 0xFF) as u8 } else { ext };
        out.push(byte);
    }
    Ok(())
}

#[inline]
fn append_int_bytes(out: &mut Vec<u8>, raw: u64, width: usize, is_be: bool) {
    for b_idx in 0..width {
        let pos = if is_be { width - 1 - b_idx } else { b_idx };
        let byte = if pos < 8 { ((raw >> (pos * 8)) & 0xFF) as u8 } else { 0 };
        out.push(byte);
    }
}

fn pack_string_spec(
    arena: &GeneralHostArena,
    ch: u8,
    fmt: &[u8],
    fmt_idx: &mut usize,
    (is_be, max_align): (bool, usize),
    (args, arg_idx): (&[u64], &mut usize),
    out: &mut Vec<u8>,
) -> Result<(), String> {
    let max_bytes = arena.max_str_bytes();
    let spec_len = if ch == b's' {
        Some(parse_checked_pack_int_width(fmt, fmt_idx, LUA_PACK_SIZET_BYTES)?)
    } else if ch == b'c' {
        Some(
            parse_decimal_checked(fmt, fmt_idx)?
                .ok_or_else(|| String::from("missing size for format option 'c'"))?,
        )
    } else {
        None
    };
    let arg_no = *arg_idx + 2;
    let Some(&raw_v) = args.get(*arg_idx) else {
        return Err(format!("bad argument #{arg_no} to 'pack' (string expected, got no value)"));
    };
    if !super::general::runtime::is_string_or_number(arena, raw_v) {
        let got = super::general::runtime::dyn_val_type_name(arena, raw_v);
        return Err(format!("bad argument #{arg_no} to 'pack' (string expected, got {got})"));
    }
    let s = format_dyn_val_bytes(arena, raw_v);
    *arg_idx += 1;
    match ch {
        b'z' => {
            if memchr::memchr(0, &s).is_some() {
                return Err(String::from("string contains zeros"));
            }
            ensure_pack_out_budget(out.len(), s.len().saturating_add(1), max_bytes)?;
            out.extend_from_slice(&s);
            out.push(0);
        }
        b'c' => {
            let n = spec_len.unwrap_or(0);
            if s.len() > n {
                return Err(String::from("string longer than given size"));
            }
            ensure_pack_out_budget(out.len(), n, max_bytes)?;
            out.extend_from_slice(&s);
            if n > s.len() {
                out.resize(out.len() + (n - s.len()), 0);
            }
        }
        _ => {
            let len_width = spec_len.unwrap_or(LUA_PACK_SIZET_BYTES);
            if len_width < 8 && (s.len() as u64) >= (1u64 << (len_width * 8)) {
                return Err(String::from("string length does not fit in given size"));
            }
            let pad = compute_pack_pad(out.len(), len_width, max_align)?;
            let extra = pad.saturating_add(len_width).saturating_add(s.len());
            ensure_pack_out_budget(out.len(), extra, max_bytes)?;
            out.resize(out.len() + pad, 0);
            append_int_bytes(out, s.len() as u64, len_width, is_be);
            out.extend_from_slice(&s);
        }
    }
    Ok(())
}

/// Zero-copy slice-based Lua 5.4 `string.unpack(fmt, data [, init_1based])` helper.
///
/// Returns `(unpacked_items, next_pos_1based)` with borrowed `BytesSpan(start, end)` descriptors
/// into `data` for `'z'`, `'cN'`, and `'s[N]'` so callers never have to clone `data`.
pub(crate) fn lua_string_unpack_slices(
    fmt: &[u8],
    data: &[u8],
    init_1based: i64,
) -> Result<(Vec<LuaUnpackItem>, usize), String> {
    let cur = if init_1based > 0 {
        let pos0 = usize::try_from(init_1based - 1)
            .map_err(|_| String::from("initial position out of string"))?;
        if pos0 > data.len() {
            return Err(String::from("initial position out of string"));
        }
        pos0
    } else if init_1based == 0 {
        0usize
    } else {
        let neg_mag = usize::try_from(init_1based.unsigned_abs()).unwrap_or(usize::MAX);
        data.len().saturating_sub(neg_mag)
    };
    let mut cur = cur;
    let mut is_be = LUA_PACK_NATIVE_BE;
    let mut max_align = 1usize;
    let mut i = 0usize;
    let mut items = Vec::new();
    while i < fmt.len() {
        let ch = fmt[i];
        i += 1;
        match ch {
            b' ' => continue,
            b'>' => {
                is_be = true;
                continue;
            }
            b'<' => {
                is_be = false;
                continue;
            }
            b'=' => {
                is_be = LUA_PACK_NATIVE_BE;
                continue;
            }
            b'!' => {
                max_align = parse_pack_max_align(fmt, &mut i)?;
                continue;
            }
            b'X' => {
                let target = parse_x_align_target(fmt, &mut i)?;
                let pad = compute_pack_pad(cur, target, max_align)?;
                cur = cur
                    .checked_add(pad)
                    .filter(|&e| e <= data.len())
                    .ok_or("data string too short for string.unpack")?;
                continue;
            }
            b'x' => {
                cur = cur
                    .checked_add(1)
                    .filter(|&e| e <= data.len())
                    .ok_or("data string too short for string.unpack")?;
                continue;
            }
            b'f' | b'd' | b'n' | b'z' | b'c' | b's' => {
                items.push(unpack_float_or_span_item(
                    ch,
                    fmt,
                    &mut i,
                    (is_be, max_align),
                    data,
                    &mut cur,
                )?);
                continue;
            }
            _ => {}
        }
        let signed = ch.is_ascii_lowercase();
        let width = match ch {
            b'B' | b'b' => 1usize,
            b'H' | b'h' => 2usize,
            b'L' | b'l' => LUA_PACK_LONG_BYTES,
            b'J' | b'j' => LUA_PACK_INT_BYTES,
            b'T' => LUA_PACK_SIZET_BYTES,
            b'I' | b'i' => parse_checked_pack_int_width(fmt, &mut i, LUA_PACK_DEFAULT_INT_BYTES)?,
            other => return Err(format!("invalid format option '{}'", char::from(other))),
        };
        let pad = compute_pack_pad(cur, width, max_align)?;
        cur = cur
            .checked_add(pad)
            .filter(|&e| e <= data.len())
            .ok_or_else(|| String::from("data string too short for string.unpack"))?;
        items.push(LuaUnpackItem::Int(unpack_int_item(data, &mut cur, width, signed, is_be)?));
    }
    Ok((items, cur + 1))
}

#[inline]
fn unpack_int_item(
    data: &[u8],
    cur: &mut usize,
    width: usize,
    signed: bool,
    is_be: bool,
) -> Result<i64, String> {
    let end = cur
        .checked_add(width)
        .filter(|&e| e <= data.len())
        .ok_or_else(|| String::from("data string too short for string.unpack"))?;
    let mut raw = 0u64;
    for b_idx in 0..width {
        let b = data[*cur + b_idx];
        let pos = if is_be { width - 1 - b_idx } else { b_idx };
        if pos < 8 {
            raw |= u64::from(b) << (pos * 8);
        }
    }
    if width > 8 {
        let ext = if signed && (raw as i64) < 0 { 0xFFu8 } else { 0x00u8 };
        for b_idx in 0..width {
            let pos = if is_be { width - 1 - b_idx } else { b_idx };
            if pos >= 8 && data[*cur + b_idx] != ext {
                return Err(format!("{width}-byte integer does not fit into Lua Integer"));
            }
        }
    }
    *cur = end;
    if signed && width < 8 {
        let sign_bit = 1u64 << (width * 8 - 1);
        if (raw & sign_bit) != 0 {
            return Ok((raw | (!0u64 << (width * 8))) as i64);
        }
    }
    Ok(raw as i64)
}

fn unpack_float_or_span_item(
    ch: u8,
    fmt: &[u8],
    fmt_idx: &mut usize,
    (is_be, max_align): (bool, usize),
    data: &[u8],
    cur: &mut usize,
) -> Result<LuaUnpackItem, String> {
    match ch {
        b'f' => {
            let pad = compute_pack_pad(*cur, 4, max_align)?;
            *cur = cur
                .checked_add(pad)
                .filter(|&e| e <= data.len())
                .ok_or("data string too short for string.unpack")?;
            let end = cur
                .checked_add(4)
                .filter(|&e| e <= data.len())
                .ok_or("data string too short for string.unpack")?;
            let arr = [data[*cur], data[*cur + 1], data[*cur + 2], data[*cur + 3]];
            *cur = end;
            let f = if is_be { f32::from_be_bytes(arr) } else { f32::from_le_bytes(arr) };
            Ok(LuaUnpackItem::Float(f64::from(f)))
        }
        b'd' | b'n' => {
            let pad = compute_pack_pad(*cur, 8, max_align)?;
            *cur = cur
                .checked_add(pad)
                .filter(|&e| e <= data.len())
                .ok_or("data string too short for string.unpack")?;
            let end = cur
                .checked_add(8)
                .filter(|&e| e <= data.len())
                .ok_or("data string too short for string.unpack")?;
            let mut arr = [0u8; 8];
            arr.copy_from_slice(&data[*cur..end]);
            *cur = end;
            let f = if is_be { f64::from_be_bytes(arr) } else { f64::from_le_bytes(arr) };
            Ok(LuaUnpackItem::Float(f))
        }
        b'z' => {
            let rel_nul = data
                .get(*cur..)
                .and_then(|s| memchr::memchr(0, s))
                .ok_or("unfinished string for format 'z'")?;
            let span = LuaUnpackItem::BytesSpan(*cur, *cur + rel_nul);
            *cur += rel_nul + 1;
            Ok(span)
        }
        b'c' => {
            let n = parse_decimal_opt(fmt, fmt_idx).ok_or("missing size for format option 'c'")?;
            let end = cur
                .checked_add(n)
                .filter(|&e| e <= data.len())
                .ok_or("data string too short for string.unpack")?;
            let span = LuaUnpackItem::BytesSpan(*cur, end);
            *cur = end;
            Ok(span)
        }
        _ => {
            let len_width = parse_checked_pack_int_width(fmt, fmt_idx, LUA_PACK_SIZET_BYTES)?;
            let pad = compute_pack_pad(*cur, len_width, max_align)?;
            *cur = cur
                .checked_add(pad)
                .filter(|&e| e <= data.len())
                .ok_or("data string too short for string.unpack")?;
            let raw_len = unpack_int_item(data, cur, len_width, false, is_be)? as u64;
            let slen =
                usize::try_from(raw_len).map_err(|_| "data string too short for string.unpack")?;
            let end = cur
                .checked_add(slen)
                .filter(|&e| e <= data.len())
                .ok_or("data string too short for string.unpack")?;
            let span = LuaUnpackItem::BytesSpan(*cur, end);
            *cur = end;
            Ok(span)
        }
    }
}

/// Evaluate Lua 5.4 `string.unpack(fmt, s [, pos])` supporting `b/B/h/H/l/L/j/J/T/iN/IN`, `f/d/n`, `z`, `cN`, `s[N]`, and `x`.
pub(crate) fn eval_lua_string_unpack_ext(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    fmt: &[u8],
    data: &[u8],
    pos_1based: i64,
) -> u64 {
    let (items, next_1based) = match lua_string_unpack_slices(fmt, data, pos_1based) {
        Ok(ok) => ok,
        Err(msg) => return raise_dynamic_error(ctx, arena, msg),
    };
    let mut results = Vec::with_capacity(items.len() + 1);
    for item in items {
        let dyn_v = match item {
            LuaUnpackItem::Int(v) => arena.alloc_int(v),
            LuaUnpackItem::Float(f) => arena.alloc_float(f),
            LuaUnpackItem::BytesSpan(s, e) => arena.alloc_bytes(&data[s..e]),
        };
        results.push(dyn_v);
    }
    results.push(arena.alloc_int(next_1based as i64));
    let first = results.first().copied().unwrap_or(DYN_NIL);
    for &extra in results.iter().skip(1) {
        arena.multi_rets.push(extra);
    }
    first
}

#[cfg(test)]
mod tests;
