//! Pure-Rust Lua 5.4 `string.find` (plain & precompiled pattern), `string.format("%q")`, `gmatch`,
//! and `string.gsub` engine for Cranelift-compiled Lua mutators (`boajit::jit::mutator_jit::lua_pattern`).

pub(crate) mod compile;

pub(crate) use compile::{
    get_compiled_pattern_checked, is_pattern_meta_byte, lookup_compiled_charset, AsciiCharSet,
    AtomKind, CompiledPattern, FirstByteFilter, PatternAtom,
};

const MAX_MATCH_DEPTH: usize = 200;
/// Base cumulative backtracking step budget per pattern search (`100,000`).
pub(crate) const MAX_MATCH_STEPS: usize = 100_000;
/// Hard ceiling on scaled linear-scan step budget for very large haystacks (`4,000,000`).
const MAX_MATCH_STEPS_CAP: usize = 4_000_000;
/// Maximum number of pattern capture groups (ISO Lua 5.4 `LUA_MAXCAPTURES = 32`).
pub const MAX_PATTERN_CAPS: usize = 32;
const ERR_PATTERN_TOO_COMPLEX: &str = "pattern too complex";

pub(crate) const MAX_SAMPLED_SPANS: usize = 256;
const RANDOM_PROBE_WINDOW_THRESHOLD: usize = 256;
const LOCAL_PROBE_MATCH_CAP: usize = 8;

#[derive(Clone, Copy)]
pub(crate) struct MatchState<'a> {
    pub(crate) haystack: &'a [u8],
    pub(crate) compiled: &'a CompiledPattern,
    pub(crate) caps: [(Option<usize>, Option<usize>); MAX_PATTERN_CAPS],
    pub(crate) next_cap: usize,
    pub(crate) steps_left: usize,
}

/// Match span returned by `lua_str_find`: `(start_1based, end_1based, first_capture_0based_range)`.
pub(crate) type LuaStrFindSpan = (usize, usize, Option<(usize, usize)>);

/// Multi-capture match span returned by [`lua_str_find_multi`] and [`lua_find_random_multi`].
pub type LuaMultiFindSpan = (usize, usize, [Option<(usize, usize)>; MAX_PATTERN_CAPS]);

/// Execute Lua 5.4 `string.find(haystack, pattern, init_1based, plain)`.
#[cfg(test)]
#[must_use]
pub(crate) fn lua_str_find(
    haystack: &[u8],
    pattern: &[u8],
    init_1based: i64,
    plain: bool,
) -> Option<LuaStrFindSpan> {
    let (s, e, caps) = lua_str_find_multi(haystack, pattern, init_1based, plain)?;
    Some((s, e, caps[0]))
}

#[inline]
fn resolve_find_start_pos(haystack_len: usize, init_1based: i64) -> Option<usize> {
    let h_len = haystack_len as i64;
    let eff_init = if init_1based < 0 {
        h_len.saturating_add(init_1based).saturating_add(1).max(1)
    } else {
        init_1based.max(1)
    };
    if eff_init > h_len.saturating_add(1) {
        None
    } else {
        Some((eff_init - 1) as usize)
    }
}

/// Strict Lua 5.4 `string.find` metering pattern backtracking directly against `fuel` so
/// pathological patterns cannot amplify CPU cost above the caller's instruction budget.
pub(crate) fn try_lua_str_find_multi_budgeted(
    haystack: &[u8],
    pattern: &[u8],
    init_1based: i64,
    plain: bool,
    fuel: &mut i64,
) -> Result<Option<LuaMultiFindSpan>, String> {
    if *fuel <= 0 {
        return Err(String::from("pattern match exceeded fuel budget"));
    }
    let Some(start_pos) = resolve_find_start_pos(haystack.len(), init_1based) else {
        if !plain {
            let _ = get_compiled_pattern_checked(pattern, false)?;
        }
        return Ok(None);
    };
    if plain {
        let scan_cost = (haystack.len().saturating_sub(start_pos) >> 6).max(1);
        let cost_i64 = i64::try_from(scan_cost).unwrap_or(i64::MAX);
        *fuel = fuel.saturating_sub(cost_i64);
        if *fuel <= 0 {
            *fuel = 0;
            return Err(String::from("pattern match exceeded fuel budget"));
        }
        if pattern.is_empty() {
            return Ok(Some((start_pos + 1, start_pos, [None; MAX_PATTERN_CAPS])));
        }
        let Some(sub) = haystack.get(start_pos..) else {
            return Ok(None);
        };
        return Ok(memchr::memmem::find(sub, pattern).map(|rel| {
            let s0 = start_pos + rel;
            (s0 + 1, s0 + pattern.len(), [None; MAX_PATTERN_CAPS])
        }));
    }
    let compiled = get_compiled_pattern_checked(pattern, false)?;
    compiled.try_find_multi_from_budgeted(haystack, start_pos, Some(fuel))
}

/// Strict Lua 5.4 `string.find` returning `Err(msg)` on malformed patterns or excessive complexity.
pub(crate) fn try_lua_str_find_multi(
    haystack: &[u8],
    pattern: &[u8],
    init_1based: i64,
    plain: bool,
) -> Result<Option<LuaMultiFindSpan>, String> {
    let Some(start_pos) = resolve_find_start_pos(haystack.len(), init_1based) else {
        if !plain {
            let _ = get_compiled_pattern_checked(pattern, false)?;
        }
        return Ok(None);
    };
    if plain {
        if pattern.is_empty() {
            return Ok(Some((start_pos + 1, start_pos, [None; MAX_PATTERN_CAPS])));
        }
        let Some(sub) = haystack.get(start_pos..) else {
            return Ok(None);
        };
        return Ok(memchr::memmem::find(sub, pattern).map(|rel| {
            let s0 = start_pos + rel;
            (s0 + 1, s0 + pattern.len(), [None; MAX_PATTERN_CAPS])
        }));
    }
    let compiled = get_compiled_pattern_checked(pattern, false)?;
    compiled.try_find_multi_from_budgeted(haystack, start_pos, None)
}

/// Multi-capture variant of `lua_str_find` returning up to [`MAX_PATTERN_CAPS`] capture ranges.
#[must_use]
pub fn lua_str_find_multi(
    haystack: &[u8],
    pattern: &[u8],
    init_1based: i64,
    plain: bool,
) -> Option<LuaMultiFindSpan> {
    try_lua_str_find_multi(haystack, pattern, init_1based, plain).ok().flatten()
}

fn compute_pattern_step_budget(
    hay_len: usize,
    fuel: Option<&i64>,
) -> Result<(usize, bool), String> {
    let default_cap = MAX_MATCH_STEPS.max(hay_len.saturating_mul(4)).min(MAX_MATCH_STEPS_CAP);
    match fuel {
        Some(&f) if f <= 0 => Err(String::from("pattern match exceeded fuel budget")),
        Some(&f) => {
            let f_usize = usize::try_from(f).unwrap_or(MAX_MATCH_STEPS_CAP);
            Ok(if f_usize < default_cap { (f_usize, true) } else { (default_cap, false) })
        }
        None => Ok((default_cap, false)),
    }
}

#[inline]
fn charge_pattern_fuel(fuel: Option<&mut i64>, used: usize) {
    if let Some(f) = fuel {
        *f = f.saturating_sub(i64::try_from(used).unwrap_or(i64::MAX)).max(0);
    }
}

#[inline]
fn zero_pattern_fuel(fuel: Option<&mut i64>) {
    if let Some(f) = fuel {
        *f = 0;
    }
}

fn collect_match_caps(
    st: &MatchState<'_>,
    hay_len: usize,
) -> [Option<(usize, usize)>; MAX_PATTERN_CAPS] {
    let mut out_caps = [None; MAX_PATTERN_CAPS];
    for (out_slot, &(cs_opt, ce_opt)) in
        out_caps.iter_mut().zip(st.caps.iter()).take(st.next_cap.min(MAX_PATTERN_CAPS))
    {
        if let (Some(cs), Some(ce)) = (cs_opt, ce_opt) {
            if ce == usize::MAX || (cs <= ce && ce <= hay_len) {
                *out_slot = Some((cs, ce));
            }
        }
    }
    out_caps
}

use self::compile::{advance_first_byte_filter, charge_scan_steps, FilterAdvance};

impl CompiledPattern {
    /// Find the next match in `haystack` starting at 0-based `start_pos` (`<= haystack.len()`),
    /// returning `Err("pattern too complex")` if backtracking depth or step budget is exhausted.
    #[inline]
    pub(crate) fn try_find_multi_from(
        &self,
        haystack: &[u8],
        start_pos: usize,
    ) -> Result<Option<LuaMultiFindSpan>, String> {
        self.try_find_multi_from_budgeted(haystack, start_pos, None)
    }

    #[inline]
    pub(crate) fn try_find_multi_from_budgeted(
        &self,
        haystack: &[u8],
        start_pos: usize,
        mut fuel: Option<&mut i64>,
    ) -> Result<Option<LuaMultiFindSpan>, String> {
        let mut s0 = start_pos;
        let (initial_steps, fuel_capped) =
            compute_pattern_step_budget(haystack.len(), fuel.as_deref())?;
        let mut steps_left = initial_steps;
        while s0 <= haystack.len() {
            match advance_first_byte_filter(
                &self.filter,
                haystack,
                s0,
                &mut steps_left,
                fuel.as_deref_mut(),
                fuel_capped,
            )? {
                FilterAdvance::MatchAt(pos) => s0 = pos,
                FilterAdvance::RetryFrom(next) => {
                    s0 = next;
                    continue;
                }
                FilterAdvance::NoMatch => return Ok(None),
                FilterAdvance::Matched(span) => return Ok(Some(*span)),
            }
            let iter_start_steps = steps_left;
            let mut st = MatchState {
                haystack,
                compiled: self,
                caps: [(None, None); MAX_PATTERN_CAPS],
                next_cap: 0,
                steps_left,
            };
            match match_here(&mut st, s0, 0, 0) {
                Ok(Some(e0)) => {
                    charge_pattern_fuel(
                        fuel,
                        iter_start_steps.saturating_sub(st.steps_left).max(1),
                    );
                    return Ok(Some((s0 + 1, e0, collect_match_caps(&st, haystack.len()))));
                }
                Ok(None) => {
                    let spent = iter_start_steps.saturating_sub(st.steps_left).max(1);
                    charge_pattern_fuel(fuel.as_deref_mut(), spent);
                    steps_left = st.steps_left.saturating_sub(1);
                    if steps_left == 0 && fuel_capped {
                        zero_pattern_fuel(fuel);
                        return Err(String::from("pattern match exceeded fuel budget"));
                    }
                }
                Err(msg) => {
                    charge_pattern_fuel(
                        fuel.as_deref_mut(),
                        iter_start_steps.saturating_sub(st.steps_left).max(1),
                    );
                    if fuel_capped && st.steps_left == 0 {
                        zero_pattern_fuel(fuel);
                        return Err(String::from("pattern match exceeded fuel budget"));
                    }
                    return Err(String::from(msg));
                }
            }
            if self.anchored {
                break;
            }
            s0 += 1;
        }
        Ok(None)
    }

    #[inline]
    #[must_use]
    pub(crate) fn find_multi_from(
        &self,
        haystack: &[u8],
        start_pos: usize,
    ) -> Option<LuaMultiFindSpan> {
        self.try_find_multi_from(haystack, start_pos).ok().flatten()
    }

    /// Advance a PUC-Rio Lua 5.4 `gmatch` / `gsub` cursor `(next_pos_1based, last_match_end)` by one
    /// non-duplicate match, skipping empty matches that land on `last_match_end` (`e == lastmatch`).
    #[inline]
    pub(crate) fn try_next_match_skipping_last_empty(
        &self,
        haystack: &[u8],
        next_pos_1based: &mut usize,
        last_match_end: &mut Option<usize>,
        mut fuel: Option<&mut i64>,
    ) -> Result<Option<LuaMultiFindSpan>, String> {
        let hay_len = haystack.len();
        while *next_pos_1based <= hay_len + 1 {
            let s0 = next_pos_1based.saturating_sub(1);
            let Some((s1, e1, caps)) =
                self.try_find_multi_from_budgeted(haystack, s0, fuel.as_deref_mut())?
            else {
                *next_pos_1based = hay_len + 2;
                return Ok(None);
            };
            if e1 < s1 && *last_match_end == Some(e1) {
                *next_pos_1based = s1 + 1;
                continue;
            }
            *last_match_end = Some(e1);
            *next_pos_1based = if self.anchored {
                hay_len + 2
            } else if e1 < s1 {
                s1 + 1
            } else {
                e1 + 1
            };
            return Ok(Some((s1, e1, caps)));
        }
        *next_pos_1based = hay_len + 2;
        Ok(None)
    }
}

/// Recursive Lua 5.4 pattern matcher with single-slot capture undo (zero array copies on stack).
pub(crate) fn match_here(
    st: &mut MatchState<'_>,
    mut h_idx: usize,
    mut p_idx: usize,
    depth: usize,
) -> Result<Option<usize>, &'static str> {
    if depth > MAX_MATCH_DEPTH {
        return Err(ERR_PATTERN_TOO_COMPLEX);
    }
    loop {
        if st.steps_left == 0 {
            return Err(ERR_PATTERN_TOO_COMPLEX);
        }
        st.steps_left -= 1;
        let pat = st.compiled.pat();
        if p_idx >= pat.len() {
            return Ok(Some(h_idx));
        }

        match pat[p_idx] {
            b'(' => {
                let slot = st.next_cap;
                let is_pos_cap = pat.get(p_idx + 1) == Some(&b')');
                let prev = st.caps[slot];
                st.caps[slot] =
                    if is_pos_cap { (Some(h_idx), Some(usize::MAX)) } else { (Some(h_idx), None) };
                st.next_cap = slot + 1;
                let next_p = if is_pos_cap { p_idx + 2 } else { p_idx + 1 };
                if let Some(res) = match_here(st, h_idx, next_p, depth + 1)? {
                    return Ok(Some(res));
                }
                st.caps[slot] = prev;
                st.next_cap = slot;
                return Ok(None);
            }
            b')' => {
                let mut closed_slot = None;
                for i in (0..st.next_cap).rev() {
                    if st.caps[i].0.is_some() && st.caps[i].1.is_none() {
                        st.caps[i].1 = Some(h_idx);
                        closed_slot = Some(i);
                        break;
                    }
                }
                if let Some(res) = match_here(st, h_idx, p_idx + 1, depth + 1)? {
                    return Ok(Some(res));
                }
                if let Some(slot) = closed_slot {
                    st.caps[slot].1 = None;
                }
                return Ok(None);
            }
            b'$' if p_idx + 1 == pat.len() => {
                return Ok((h_idx == st.haystack.len()).then_some(h_idx));
            }
            b'%' if pat.get(p_idx + 1) == Some(&b'b') => {
                let Some(next_h) = match_balance(st.haystack, h_idx, pat, p_idx) else {
                    return Ok(None);
                };
                h_idx = next_h;
                p_idx += 4;
            }
            b'%' if pat.get(p_idx + 1) == Some(&b'f') && pat.get(p_idx + 2) == Some(&b'[') => {
                let Some(next_p) = step_frontier(st, h_idx, p_idx) else {
                    return Ok(None);
                };
                p_idx = next_p;
            }
            b'%' if pat.get(p_idx + 1).is_some_and(|&c| c.is_ascii_digit() && c != b'0') => {
                let Some(next_h) = step_backref(st, h_idx, p_idx) else {
                    return Ok(None);
                };
                h_idx = next_h;
                p_idx += 2;
            }
            _ => {
                let Some(atom) = st.compiled.atom_at(p_idx) else {
                    return Ok(None);
                };
                let item_end = atom.item_end as usize;
                let quant = pat.get(item_end).copied();
                let is_quant = matches!(quant, Some(b'?' | b'*' | b'+' | b'-'))
                    || (quant == Some(b'{')
                        && st.compiled.allow_bounded_quant
                        && super::lua_pattern_ext::try_parse_post_atom_bounded_quant(
                            pat, p_idx, item_end,
                        )
                        .is_some());
                if is_quant {
                    return match_quantified_item(st, h_idx, p_idx, depth);
                }
                if h_idx < st.haystack.len() && st.compiled.atom_matches(atom, st.haystack[h_idx]) {
                    h_idx += 1;
                    p_idx = item_end;
                } else {
                    return Ok(None);
                }
            }
        }
    }
}

fn step_frontier(st: &MatchState<'_>, h_idx: usize, p_idx: usize) -> Option<usize> {
    let atom = st.compiled.atom_at(p_idx + 2)?;
    let AtomKind::CharSet(cs_id) = atom.kind else {
        return None;
    };
    let set = st.compiled.charset(cs_id);
    let prev_b = if h_idx == 0 { 0u8 } else { st.haystack[h_idx - 1] };
    let cur_b = st.haystack.get(h_idx).copied().unwrap_or(0u8);
    (!set.contains(prev_b) && set.contains(cur_b)).then_some(atom.item_end as usize)
}

fn step_backref(st: &MatchState<'_>, h_idx: usize, p_idx: usize) -> Option<usize> {
    let cap_idx = (st.compiled.pat()[p_idx + 1] - b'1') as usize;
    let (Some(cs), Some(ce)) = st.caps.get(cap_idx).copied().unwrap_or((None, None)) else {
        return None;
    };
    if ce > st.haystack.len() || cs > ce {
        return None;
    }
    let cap_len = ce - cs;
    (h_idx + cap_len <= st.haystack.len()
        && st.haystack[h_idx..h_idx + cap_len] == st.haystack[cs..ce])
        .then_some(h_idx + cap_len)
}

fn match_quantified_item(
    st: &mut MatchState<'_>,
    h_idx: usize,
    p_idx: usize,
    depth: usize,
) -> Result<Option<usize>, &'static str> {
    let Some(atom) = st.compiled.atom_at(p_idx) else {
        return Ok(None);
    };
    let item_end = atom.item_end as usize;
    let pat = st.compiled.pat();
    let quant = pat.get(item_end).copied();
    match quant {
        Some(b'?') => {
            if h_idx < st.haystack.len() && st.compiled.atom_matches(atom, st.haystack[h_idx]) {
                if let Some(res) = match_here(st, h_idx + 1, item_end + 1, depth + 1)? {
                    return Ok(Some(res));
                }
            }
            match_here(st, h_idx, item_end + 1, depth + 1)
        }
        Some(b'*') => max_expand(st, h_idx, atom, item_end, depth + 1),
        Some(b'+') => {
            if h_idx < st.haystack.len() && st.compiled.atom_matches(atom, st.haystack[h_idx]) {
                max_expand(st, h_idx + 1, atom, item_end, depth + 1)
            } else {
                Ok(None)
            }
        }
        Some(b'-') => min_expand(st, h_idx, atom, item_end, depth + 1),
        Some(b'{')
            if st.compiled.allow_bounded_quant
                && super::lua_pattern_ext::try_parse_post_atom_bounded_quant(
                    pat, p_idx, item_end,
                )
                .is_some() =>
        {
            super::lua_pattern_ext::match_bounded_quantified_item(st, h_idx, p_idx, atom, depth + 1)
        }
        _ => {
            if h_idx < st.haystack.len() && st.compiled.atom_matches(atom, st.haystack[h_idx]) {
                match_here(st, h_idx + 1, item_end, depth + 1)
            } else {
                Ok(None)
            }
        }
    }
}

fn max_expand(
    st: &mut MatchState<'_>,
    h_idx: usize,
    atom: PatternAtom,
    item_end: usize,
    depth: usize,
) -> Result<Option<usize>, &'static str> {
    let mut count = st.compiled.atom_count_prefix(atom, &st.haystack[h_idx..]);
    loop {
        if let Some(res) = match_here(st, h_idx + count, item_end + 1, depth)? {
            return Ok(Some(res));
        }
        if count == 0 {
            return Ok(None);
        }
        count -= 1;
    }
}

fn min_expand(
    st: &mut MatchState<'_>,
    mut h_idx: usize,
    atom: PatternAtom,
    item_end: usize,
    depth: usize,
) -> Result<Option<usize>, &'static str> {
    loop {
        if let Some(res) = match_here(st, h_idx, item_end + 1, depth)? {
            return Ok(Some(res));
        }
        if h_idx < st.haystack.len() && st.compiled.atom_matches(atom, st.haystack[h_idx]) {
            h_idx += 1;
        } else {
            return Ok(None);
        }
    }
}

fn match_balance(haystack: &[u8], h_idx: usize, pat: &[u8], p_idx: usize) -> Option<usize> {
    if p_idx + 3 >= pat.len() || h_idx >= haystack.len() {
        return None;
    }
    let open = pat[p_idx + 2];
    let close = pat[p_idx + 3];
    if haystack[h_idx] != open {
        return None;
    }
    if open == close {
        let rel = memchr::memchr(close, &haystack[h_idx + 1..])?;
        return Some(h_idx + 2 + rel);
    }
    let mut count = 1usize;
    let mut k = h_idx + 1;
    while k < haystack.len() {
        let rel = memchr::memchr2(open, close, &haystack[k..])?;
        k += rel;
        if haystack[k] == close {
            count -= 1;
            if count == 0 {
                return Some(k + 1);
            }
        } else {
            count += 1;
        }
        k += 1;
    }
    None
}

pub(crate) fn class_end(pat: &[u8], p_idx: usize) -> usize {
    match pat.get(p_idx).copied() {
        Some(b'%') => (p_idx + 2).min(pat.len()),
        Some(b'[') => {
            let mut k = p_idx + 1;
            if pat.get(k) == Some(&b'^') {
                k += 1;
            }
            if pat.get(k) == Some(&b']') {
                k += 1;
            }
            while k < pat.len() {
                if pat[k] == b'%' {
                    k = (k + 2).min(pat.len());
                } else if pat[k] == b']' {
                    return k + 1;
                } else {
                    k += 1;
                }
            }
            pat.len()
        }
        _ => (p_idx + 1).min(pat.len()),
    }
}

#[inline]
fn push_checked_gsub_slice(
    out: &mut Vec<u8>,
    bytes: &[u8],
    max_limit: usize,
) -> Result<(), String> {
    if out.len().saturating_add(bytes.len()) > max_limit {
        return Err(String::from(super::general::ERR_RESULTING_STRING_TOO_LARGE));
    }
    out.extend_from_slice(bytes);
    Ok(())
}

#[cfg(test)]
pub(crate) use super::lua_pattern_ext::lua_quote_bytes;
pub(crate) use super::lua_pattern_ext::lua_quote_bytes_checked;

fn try_append_lua_gsub_repl_multi(
    out: &mut Vec<u8>,
    src: &[u8],
    repl: &[u8],
    matched: &[u8],
    caps: &[Option<(usize, usize)>; MAX_PATTERN_CAPS],
    cap_count: usize,
    max_limit: usize,
) -> Result<(), String> {
    if !repl.contains(&b'%') {
        return push_checked_gsub_slice(out, repl, max_limit);
    }
    let mut k = 0usize;
    while k < repl.len() {
        if repl[k] == b'%' {
            let Some(&next_b) = repl.get(k + 1) else {
                return Err(String::from("invalid use of '%' in replacement string"));
            };
            match next_b {
                b'%' => push_checked_gsub_slice(out, b"%", max_limit)?,
                b'0' => push_checked_gsub_slice(out, matched, max_limit)?,
                d @ b'1'..=b'9' => {
                    let idx = (d - b'1') as usize;
                    if cap_count == 0 {
                        if idx == 0 {
                            push_checked_gsub_slice(out, matched, max_limit)?;
                        } else {
                            return Err(format!("invalid capture index %{}", d as char));
                        }
                    } else if idx >= cap_count {
                        return Err(format!("invalid capture index %{}", d as char));
                    } else if let Some((cs, ce)) = caps.get(idx).copied().flatten() {
                        if ce == usize::MAX {
                            let pos_str = (cs + 1).to_string();
                            push_checked_gsub_slice(out, pos_str.as_bytes(), max_limit)?;
                        } else {
                            push_checked_gsub_slice(out, &src[cs..ce], max_limit)?;
                        }
                    } else {
                        return Err(format!("invalid capture index %{}", d as char));
                    }
                }
                _ => return Err(String::from("invalid use of '%' in replacement string")),
            }
            k += 2;
        } else {
            push_checked_gsub_slice(out, &repl[k..k + 1], max_limit)?;
            k += 1;
        }
    }
    Ok(())
}

/// Replace occurrences of Lua pattern `needle` in `src` with `repl`, writing into `out` bounded by `max_limit`.
#[cfg(any(test, all(feature = "jit", not(target_family = "wasm"))))]
pub(crate) fn lua_gsub_plain_into(
    src: &[u8],
    needle: &[u8],
    repl: &[u8],
    max_limit: usize,
    out: &mut Vec<u8>,
) {
    if try_lua_gsub_plain_into_counted(src, needle, repl, None, max_limit, out, None).is_err() {
        out.truncate(max_limit);
    }
}

/// Strict Lua 5.4 `string.gsub` string-replacement engine returning replacement count or an explicit
/// Lua error (malformed pattern, invalid `%` escape/capture index, or `"resulting string too large"`).
pub(crate) fn try_lua_gsub_plain_into_counted(
    src: &[u8],
    needle: &[u8],
    repl: &[u8],
    max_replacements: Option<usize>,
    max_limit: usize,
    out: &mut Vec<u8>,
    mut fuel: Option<&mut i64>,
) -> Result<usize, String> {
    out.clear();
    let max_reps = max_replacements.unwrap_or(usize::MAX);
    if max_reps == 0 {
        push_checked_gsub_slice(out, src, max_limit)?;
        return Ok(0);
    }
    out.reserve(src.len().min(max_limit));
    if !needle.is_empty()
        && !needle.iter().copied().any(is_pattern_meta_byte)
        && !repl.contains(&b'%')
    {
        let (mut steps_left, fuel_capped) =
            compute_pattern_step_budget(src.len(), fuel.as_deref())?;
        let finder = memchr::memmem::Finder::new(needle);
        let n_len = needle.len();
        let (mut pos, mut count) = (0usize, 0usize);
        while pos + n_len <= src.len() && count < max_reps {
            let Some(rel) = finder.find(&src[pos..]) else {
                charge_scan_steps(
                    &mut steps_left,
                    fuel.as_deref_mut(),
                    fuel_capped,
                    src.len() - pos,
                )?;
                break;
            };
            charge_scan_steps(&mut steps_left, fuel.as_deref_mut(), fuel_capped, rel + n_len)?;
            if rel > 0 {
                push_checked_gsub_slice(out, &src[pos..pos + rel], max_limit)?;
            }
            push_checked_gsub_slice(out, repl, max_limit)?;
            pos += rel + n_len;
            count += 1;
        }
        if pos < src.len() {
            push_checked_gsub_slice(out, &src[pos..], max_limit)?;
        }
        return Ok(count);
    }

    let mut copied_until = 0usize;
    let mut next_pos_1based = 1usize;
    let mut last_match_end: Option<usize> = None;
    let mut count = 0usize;
    let compiled = get_compiled_pattern_checked(needle, false)?;
    let cap_count = usize::from(compiled.cap_count);
    while count < max_reps {
        let Some((s1, e1, caps)) = compiled.try_next_match_skipping_last_empty(
            src,
            &mut next_pos_1based,
            &mut last_match_end,
            fuel.as_deref_mut(),
        )?
        else {
            break;
        };
        let m_start = s1.saturating_sub(1).min(src.len());
        let m_end = e1.min(src.len());
        if m_start > copied_until {
            push_checked_gsub_slice(out, &src[copied_until..m_start], max_limit)?;
        }
        try_append_lua_gsub_repl_multi(
            out,
            src,
            repl,
            &src[m_start..m_end],
            &caps,
            cap_count,
            max_limit,
        )?;
        copied_until = m_end;
        count += 1;
        if compiled.anchored || count >= max_reps {
            break;
        }
        if e1 < s1 {
            if m_start < src.len() {
                push_checked_gsub_slice(out, &src[m_start..m_start + 1], max_limit)?;
                copied_until = m_start + 1;
            } else {
                break;
            }
        }
    }
    if copied_until < src.len() {
        push_checked_gsub_slice(out, &src[copied_until..], max_limit)?;
    }
    Ok(count)
}

#[cfg(test)]
#[must_use]
pub(crate) fn lua_gsub_plain(src: &[u8], needle: &[u8], repl: &[u8], max_limit: usize) -> Vec<u8> {
    let mut out = Vec::new();
    lua_gsub_plain_into(src, needle, repl, max_limit, &mut out);
    out
}

#[inline]
fn next_splitmix_u64(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_add(super::SPLITMIX_GAMMA);
    let mut z = *seed;
    z = (z ^ (z >> 30)).wrapping_mul(super::SPLITMIX_MUL1);
    z = (z ^ (z >> 27)).wrapping_mul(super::SPLITMIX_MUL2);
    z ^ (z >> 31)
}

#[inline]
pub(crate) fn rand_below_usize(seed: &mut u64, bound: usize) -> usize {
    if bound <= 1 {
        0
    } else {
        (next_splitmix_u64(seed) % (bound as u64)) as usize
    }
}

/// Find a random match of `pattern` in `haystack` starting at `init_1based`.
#[must_use]
pub fn lua_find_random(
    haystack: &[u8],
    pattern: &[u8],
    init_1based: i64,
    plain: bool,
    seed: &mut u64,
) -> Option<LuaStrFindSpan> {
    lua_find_random_in_range(haystack, pattern, init_1based, None, plain, seed)
}

/// Slice-bounded variant of [`lua_find_random`] restricting search to 1-based `[init_1based..=end_1based]`.
#[must_use]
pub fn lua_find_random_in_range(
    haystack: &[u8],
    pattern: &[u8],
    init_1based: i64,
    end_1based: Option<i64>,
    plain: bool,
    seed: &mut u64,
) -> Option<LuaStrFindSpan> {
    let (s, e, caps) =
        lua_find_random_multi_in_range(haystack, pattern, init_1based, end_1based, plain, seed)?;
    Some((s, e, caps[0]))
}

/// Multi-capture variant of [`lua_find_random`] returning up to [`MAX_PATTERN_CAPS`] capture ranges.
#[must_use]
pub fn lua_find_random_multi(
    haystack: &[u8],
    pattern: &[u8],
    init_1based: i64,
    plain: bool,
    seed: &mut u64,
) -> Option<LuaMultiFindSpan> {
    lua_find_random_multi_in_range(haystack, pattern, init_1based, None, plain, seed)
}

/// Slice-bounded multi-capture `luafl.find_random(buf, pat [, init, end_pos])` with $O(1)$ expected
/// random-offset start probing on large windows (`> 256` bytes), cached `CompiledPattern`, and `memchr::memmem`.
#[must_use]
pub fn lua_find_random_multi_in_range(
    haystack: &[u8],
    pattern: &[u8],
    init_1based: i64,
    end_1based: Option<i64>,
    plain: bool,
    seed: &mut u64,
) -> Option<LuaMultiFindSpan> {
    if pattern.is_empty() || haystack.is_empty() {
        return None;
    }
    let h_len = haystack.len() as i64;
    let eff_init = if init_1based < 0 {
        h_len.saturating_add(init_1based).saturating_add(1).max(1)
    } else {
        init_1based.max(1)
    };
    let eff_end = match end_1based {
        Some(eb) if eb < 0 => h_len.saturating_add(eb).saturating_add(1).clamp(0, h_len),
        Some(eb) => eb.clamp(0, h_len),
        None => h_len,
    };
    if eff_init > eff_end || eff_end <= 0 {
        return None;
    }
    let bounded_hay = &haystack[..(eff_end as usize)];
    let compiled_opt =
        if plain { None } else { Some(get_compiled_pattern_checked(pattern, true).ok()?) };
    let plain_finder = plain.then(|| memchr::memmem::Finder::new(pattern));
    let anchored = compiled_opt.as_deref().is_some_and(|c| c.anchored);
    let span_bytes = (eff_end - eff_init + 1) as usize;
    if !anchored && span_bytes > RANDOM_PROBE_WINDOW_THRESHOLD {
        let mut probe_matches = [(0usize, 0usize, [None; MAX_PATTERN_CAPS]); LOCAL_PROBE_MATCH_CAP];
        let probe_init = eff_init + (rand_below_usize(seed, span_bytes) as i64);
        let tail_len = collect_matches_from(
            bounded_hay,
            pattern.len(),
            probe_init,
            plain_finder.as_ref(),
            compiled_opt.as_deref(),
            &mut probe_matches,
        );
        if tail_len > 0 {
            return Some(probe_matches[rand_below_usize(seed, tail_len)]);
        }
    }
    let mut matches: Vec<LuaMultiFindSpan> = Vec::with_capacity(16);
    collect_matches_into_vec(
        bounded_hay,
        pattern.len(),
        eff_init,
        plain_finder.as_ref(),
        compiled_opt.as_deref(),
        &mut matches,
    );
    (!matches.is_empty()).then(|| matches[rand_below_usize(seed, matches.len())])
}

fn collect_matches_from(
    bounded_hay: &[u8],
    plain_len: usize,
    start_1based: i64,
    plain_finder: Option<&memchr::memmem::Finder<'_>>,
    compiled: Option<&CompiledPattern>,
    out: &mut [LuaMultiFindSpan],
) -> usize {
    let mut tmp = Vec::with_capacity(out.len());
    collect_matches_into_vec_capped(
        bounded_hay,
        plain_len,
        start_1based,
        plain_finder,
        compiled,
        &mut tmp,
        out.len(),
    );
    let n = tmp.len().min(out.len());
    out[..n].copy_from_slice(&tmp[..n]);
    n
}

fn collect_matches_into_vec(
    bounded_hay: &[u8],
    plain_len: usize,
    start_1based: i64,
    plain_finder: Option<&memchr::memmem::Finder<'_>>,
    compiled: Option<&CompiledPattern>,
    out: &mut Vec<LuaMultiFindSpan>,
) {
    collect_matches_into_vec_capped(
        bounded_hay,
        plain_len,
        start_1based,
        plain_finder,
        compiled,
        out,
        MAX_SAMPLED_SPANS,
    );
}

fn collect_matches_into_vec_capped(
    bounded_hay: &[u8],
    plain_len: usize,
    start_1based: i64,
    plain_finder: Option<&memchr::memmem::Finder<'_>>,
    compiled: Option<&CompiledPattern>,
    out: &mut Vec<LuaMultiFindSpan>,
    cap: usize,
) {
    let h_len = bounded_hay.len() as i64;
    let anchored = compiled.is_some_and(|c| c.anchored);
    let mut cur = start_1based.max(1);
    while cur <= h_len && out.len() < cap {
        let s_pos = (cur - 1) as usize;
        let found = if let Some(finder) = plain_finder {
            finder.find(&bounded_hay[s_pos..]).map(|rel| {
                let s0 = s_pos + rel;
                (s0 + 1, s0 + plain_len, [None; MAX_PATTERN_CAPS])
            })
        } else if let Some(comp) = compiled {
            comp.find_multi_from(bounded_hay, s_pos)
        } else {
            None
        };
        let Some((s, e, mut caps)) = found else { break };
        if caps[0].is_none() {
            let (s0, e0) = (s.saturating_sub(1), e.min(bounded_hay.len()));
            if s0 <= e0 {
                caps[0] = Some((s0, e0));
            }
        }
        out.push((s, e, caps));
        if anchored {
            break;
        }
        let next_pos = e.max(s).saturating_add(1) as i64;
        cur = if next_pos <= cur { cur + 1 } else { next_pos };
    }
}

struct BalancedStack {
    inl: [usize; 16],
    ovf: Vec<usize>,
    len: usize,
}

impl BalancedStack {
    #[inline]
    const fn new() -> Self {
        Self { inl: [0; 16], ovf: Vec::new(), len: 0 }
    }

    #[inline]
    fn push(&mut self, pos: usize) {
        if self.len < 16 {
            self.inl[self.len] = pos;
            self.len += 1;
        } else if self.len < MAX_SAMPLED_SPANS {
            self.ovf.push(pos);
            self.len += 1;
        }
    }

    #[inline]
    fn pop(&mut self) -> usize {
        self.len -= 1;
        if self.len < 16 {
            self.inl[self.len]
        } else {
            self.ovf.pop().unwrap_or(0)
        }
    }
}

#[inline]
fn push_balanced_span(
    spans_inl: &mut [(usize, usize); 16],
    spans_ovf: &mut Vec<(usize, usize)>,
    spans_len: &mut usize,
    span: (usize, usize),
) {
    if *spans_len < 16 {
        spans_inl[*spans_len] = span;
    } else {
        spans_ovf.push(span);
    }
    *spans_len += 1;
}

/// Find balanced delimiter spans `(open_b .. close_b)` in `haystack`, skipping quoted string literals.
#[must_use]
pub fn lua_find_balanced(
    haystack: &[u8],
    open_b: u8,
    close_b: u8,
    start_1based: Option<i64>,
    seed: &mut u64,
) -> Option<LuaStrFindSpan> {
    if haystack.len() < 2 {
        return None;
    }
    let start_idx = match start_1based {
        Some(pos) if pos < 0 => (haystack.len() as i64).saturating_add(pos).max(0) as usize,
        Some(pos) => pos.saturating_sub(1) as usize,
        None => 0usize,
    };
    if start_idx >= haystack.len() {
        return None;
    }
    let skip_quotes = open_b != b'\'' && open_b != b'"' && close_b != b'\'' && close_b != b'"';
    let mut stack = BalancedStack::new();
    let mut best_first: Option<(usize, usize)> = None;
    let mut spans_inl = [(0usize, 0usize); 16];
    let mut spans_ovf: Vec<(usize, usize)> = Vec::new();
    let mut spans_len = 0usize;
    let mut i = start_idx;

    while i < haystack.len() && spans_len < MAX_SAMPLED_SPANS {
        i = super::lua_pattern_ext::advance_to_balanced_special_simd(
            haystack,
            i,
            open_b,
            close_b,
            skip_quotes,
        );
        if i >= haystack.len() {
            break;
        }
        let b = haystack[i];
        if skip_quotes && (b == b'\'' || b == b'"') {
            i = super::lua_pattern_ext::skip_quoted_literal_simd(haystack, i + 1, b);
            continue;
        }
        if open_b == close_b {
            if b == open_b {
                if stack.len > 0 {
                    let span = (stack.pop() + 1, i + 1);
                    if start_1based.is_some() {
                        best_first = Some(span);
                        break;
                    }
                    push_balanced_span(&mut spans_inl, &mut spans_ovf, &mut spans_len, span);
                } else {
                    stack.push(i);
                }
            }
        } else if b == open_b {
            stack.push(i);
        } else if b == close_b && stack.len > 0 {
            let span = (stack.pop() + 1, i + 1);
            if start_1based.is_some() {
                if best_first.is_none_or(|(bs, _)| span.0 < bs) {
                    best_first = Some(span);
                }
                spans_len += 1;
                if stack.len == 0 {
                    break;
                }
            } else {
                push_balanced_span(&mut spans_inl, &mut spans_ovf, &mut spans_len, span);
            }
        }
        i += 1;
    }
    let (s1, e1) = if start_1based.is_some() {
        best_first?
    } else {
        if spans_len == 0 {
            return None;
        }
        let pick = rand_below_usize(seed, spans_len);
        if pick < 16 {
            spans_inl[pick]
        } else {
            spans_ovf[pick - 16]
        }
    };
    let inner = (s1.min(haystack.len()), e1.saturating_sub(1).min(haystack.len()));
    Some((s1, e1, Some((inner.0, inner.1.max(inner.0)))))
}

pub use super::lua_pattern_ext::lua_find_top_level;

pub use super::lua_module_loader::{
    expand_lua_requires, is_safe_lua_module_name, lua_bit_patch_slice, lua_bit_read,
    lua_pack_leb128_into, lua_u64_leb128,
};
