//! Pattern compiler, `AsciiCharSet`, `FirstByteFilter`, and 64-slot thread-local LRU cache
//! for [`super`] (`boajit::jit::mutator_jit::lua_pattern::compile`).

use std::cell::RefCell;
use std::rc::Rc;

use super::class_end;

/// Number of compiled patterns retained per worker thread (power of two).
pub(crate) const COMPILED_PATTERN_CACHE_SLOTS: usize = 64;
/// Open-addressed hash index size (`2 * COMPILED_PATTERN_CACHE_SLOTS`, load factor <= 0.5).
const CACHE_HASH_BUCKETS: usize = COMPILED_PATTERN_CACHE_SLOTS * 2;
/// Empty bucket sentinel in `PatternLruCache::buckets`.
const EMPTY_BUCKET: u8 = u8::MAX;
/// Maximum raw pattern length cached in TLS (oversized fuzz patterns compile on demand without polluting LRU).
const MAX_CACHED_PATTERN_BYTES: usize = 4_096;

/// 256-bit lookup table + precomputed AVX2/NEON nibble LUTs for $O(1)$ character class membership testing.
#[derive(Clone, Copy)]
pub(crate) struct AsciiCharSet {
    pub(crate) bits: [u64; 4],
    #[cfg(any(
        test,
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_feature = "neon")
    ))]
    pub(crate) lut_lo: [u8; 16],
    #[cfg(any(
        test,
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_feature = "neon")
    ))]
    pub(crate) lut_hi: [u8; 16],
}

impl AsciiCharSet {
    /// Empty character set matching zero bytes.
    pub(crate) const EMPTY: Self = Self::from_bits([0; 4]);

    #[inline]
    pub(crate) const fn from_bits(bits: [u64; 4]) -> Self {
        #[cfg(any(
            test,
            target_arch = "x86_64",
            all(target_arch = "aarch64", target_feature = "neon")
        ))]
        {
            const SPREAD_MASK: u64 = 0x0001_0001_0001_0001;
            const GATHER_MUL: u64 = 0x0001_0002_0004_0008;
            let mut lut_lo = [0u8; 16];
            let mut lut_hi = [0u8; 16];
            let mut lo = 0usize;
            while lo < 16 {
                let n0 =
                    (((bits[0] >> lo) & SPREAD_MASK).wrapping_mul(GATHER_MUL) >> 48) as u8 & 0x0F;
                let n1 =
                    (((bits[1] >> lo) & SPREAD_MASK).wrapping_mul(GATHER_MUL) >> 48) as u8 & 0x0F;
                let n2 =
                    (((bits[2] >> lo) & SPREAD_MASK).wrapping_mul(GATHER_MUL) >> 48) as u8 & 0x0F;
                let n3 =
                    (((bits[3] >> lo) & SPREAD_MASK).wrapping_mul(GATHER_MUL) >> 48) as u8 & 0x0F;
                lut_lo[lo] = n0 | (n1 << 4);
                lut_hi[lo] = n2 | (n3 << 4);
                lo += 1;
            }
            Self { bits, lut_lo, lut_hi }
        }
        #[cfg(not(any(
            test,
            target_arch = "x86_64",
            all(target_arch = "aarch64", target_feature = "neon")
        )))]
        {
            Self { bits }
        }
    }

    #[inline]
    pub(crate) fn set_escape_bits(bits: &mut [u64; 4], cl: u8) {
        let mut tmp = [0u64; 4];
        match cl.to_ascii_lowercase() {
            b'a' => tmp[1] = 0x07FF_FFFE_07FF_FFFE,
            b'd' => tmp[0] = 0x03FF_0000_0000_0000,
            b'l' => tmp[1] = 0x07FF_FFFE_0000_0000,
            b'u' => tmp[1] = 0x0000_0000_07FF_FFFE,
            b'w' => {
                tmp[0] = 0x03FF_0000_0000_0000;
                tmp[1] = 0x07FF_FFFE_07FF_FFFE;
            }
            b'x' => {
                tmp[0] = 0x03FF_0000_0000_0000;
                tmp[1] = 0x0000_007E_0000_007E;
            }
            b's' => {
                tmp[0] = (1u64 << 9)
                    | (1u64 << 10)
                    | (1u64 << 11)
                    | (1u64 << 12)
                    | (1u64 << 13)
                    | (1u64 << 32);
            }
            b'z' => tmp[0] = 1,
            b'c' => {
                tmp[0] = 0xFFFF_FFFF;
                tmp[1] = 1u64 << 63;
            }
            b'g' => {
                tmp[0] = 0xFFFF_FFFE_0000_0000;
                tmp[1] = 0x7FFF_FFFF_FFFF_FFFF;
            }
            b'p' => {
                tmp[0] = 0xFC00_FFFE_0000_0000;
                tmp[1] = 0x7800_0001_F800_0001;
            }
            _ => {
                bits[(cl >> 6) as usize] |= 1u64 << (cl & 63);
                return;
            }
        }
        if cl.is_ascii_uppercase() {
            for w in &mut tmp {
                *w = !*w;
            }
        }
        for i in 0..4 {
            bits[i] |= tmp[i];
        }
    }

    /// Compile a single `%x` or `[...]` pattern item at `pat[p_idx..item_end]` into a SIMD `AsciiCharSet`.
    ///
    /// Bracket ranges `[lo-hi]` reject `%` escapes as range endpoints (`[a-%d]` matches `'a'`, `'-'`, and `%d`).
    pub(crate) fn from_pattern_item(pat: &[u8], p_idx: usize, item_end: usize) -> Option<Self> {
        let first = *pat.get(p_idx)?;
        let mut bits = [0u64; 4];
        if first == b'%' {
            let cl = *pat.get(p_idx + 1)?;
            Self::set_escape_bits(&mut bits, cl);
            return Some(Self::from_bits(bits));
        }
        if first != b'[' {
            return None;
        }
        let rbracket = if item_end > p_idx + 1 && pat.get(item_end - 1) == Some(&b']') {
            item_end - 1
        } else {
            item_end.min(pat.len())
        };
        let mut k = p_idx + 1;
        let negated = if k < rbracket && pat[k] == b'^' {
            k += 1;
            true
        } else {
            false
        };
        while k < rbracket {
            if pat[k] == b'%' {
                if let Some(&cl) = pat.get(k + 1) {
                    if k + 1 < rbracket {
                        Self::set_escape_bits(&mut bits, cl);
                    }
                }
                k += 2;
            } else if k + 2 < rbracket && pat[k + 1] == b'-' && pat[k + 2] != b'%' {
                let lo = pat[k];
                let hi = pat[k + 2];
                if lo <= hi {
                    for b in lo..=hi {
                        bits[(b >> 6) as usize] |= 1u64 << (b & 63);
                    }
                }
                k += 3;
            } else {
                let b = pat[k];
                bits[(b >> 6) as usize] |= 1u64 << (b & 63);
                k += 1;
            }
        }
        if negated {
            for w in &mut bits {
                *w = !*w;
            }
        }
        Some(Self::from_bits(bits))
    }

    #[inline]
    pub(crate) const fn contains(&self, b: u8) -> bool {
        (self.bits[(b >> 6) as usize] & (1u64 << (b & 63))) != 0
    }
}

/// Compact precompiled single-byte matcher kind stored in [`CompiledPattern::atoms`].
#[derive(Clone, Copy)]
pub(crate) enum AtomKind {
    /// Never matches (e.g. malformed trailing lone `%`).
    Never,
    /// Matches any single byte (`.`).
    AnyByte,
    /// Matches exact byte `u8` (ordinary char or non-alphanumeric `%`-escaped literal).
    Literal(u8),
    /// Index into [`CompiledPattern::charsets`] (`%class` or `[...]`).
    CharSet(u32),
}

/// Precompiled pattern atom indexed by byte offset `p_idx` in [`CompiledPattern::pat`].
#[derive(Clone, Copy)]
pub(crate) struct PatternAtom {
    pub(crate) item_end: u32,
    pub(crate) kind: AtomKind,
}

pub(crate) enum FirstByteFilter {
    None,
    Literal(u8),
    LiteralPrefix { bytes: [u8; 8], len: u8, tail_plus: Option<AsciiCharSet> },
    CharSet { set: AsciiCharSet, fast_mode: u8 },
    CapPairLit { set1: AsciiCharSet, lit: u8, set2: AsciiCharSet },
}

/// Validate a `[...]` character class starting at `pat[p_idx] == b'['`, returning the byte index
/// immediately past the closing `']'`, or an ISO Lua 5.4 malformed-pattern error message.
pub(crate) fn validate_bracket_end(pat: &[u8], p_idx: usize) -> Result<usize, String> {
    let mut k = p_idx + 1;
    if pat.get(k) == Some(&b'^') {
        k += 1;
    }
    if pat.get(k) == Some(&b']') {
        k += 1;
    }
    while k < pat.len() {
        if pat[k] == b'%' {
            if k + 1 >= pat.len() {
                return Err(String::from("malformed pattern (ends with '%')"));
            }
            k += 2;
        } else if pat[k] == b']' {
            return Ok(k + 1);
        } else {
            k += 1;
        }
    }
    Err(String::from("malformed pattern (missing ']')"))
}

/// Precompiled Lua 5.4 pattern with $O(1)$ cached [`AsciiCharSet`] atoms and SIMD [`FirstByteFilter`].
pub(crate) struct CompiledPattern {
    raw_pattern: Box<[u8]>,
    pub(crate) anchored: bool,
    pub(crate) allow_bounded_quant: bool,
    pub(crate) cap_count: u8,
    pat_start: usize,
    pub(crate) filter: FirstByteFilter,
    atoms: Box<[Option<PatternAtom>]>,
    charsets: Box<[AsciiCharSet]>,
}

struct PatternBuilder<'a> {
    pat: &'a [u8],
    allow_bounded_quant: bool,
    atoms: Vec<Option<PatternAtom>>,
    charsets: Vec<AsciiCharSet>,
    open_caps: Vec<usize>,
    cap_count: usize,
    pos_caps: u64,
}

impl<'a> PatternBuilder<'a> {
    fn compile_percent(&mut self, p_idx: usize) -> Result<usize, String> {
        let Some(&next_b) = self.pat.get(p_idx + 1) else {
            return Err(String::from("malformed pattern (ends with '%')"));
        };
        match next_b {
            b'b' => {
                if p_idx + 3 >= self.pat.len() {
                    return Err(String::from("malformed pattern (missing arguments to '%b')"));
                }
                Ok(p_idx + 4)
            }
            b'f' => {
                if self.pat.get(p_idx + 2) != Some(&b'[') {
                    return Err(String::from("missing '[' after '%f' in pattern"));
                }
                let set_end = validate_bracket_end(self.pat, p_idx + 2)?;
                let cs = AsciiCharSet::from_pattern_item(self.pat, p_idx + 2, set_end)
                    .unwrap_or(AsciiCharSet::EMPTY);
                let cs_id = intern_charset(&mut self.charsets, cs);
                self.atoms[p_idx + 2] =
                    Some(PatternAtom { item_end: set_end as u32, kind: AtomKind::CharSet(cs_id) });
                Ok(set_end)
            }
            d @ b'0'..=b'9' => {
                if d == b'0' {
                    return Err(String::from("invalid capture index %0"));
                }
                let cidx = (d - b'1') as usize;
                if cidx >= self.cap_count
                    || self.open_caps.contains(&cidx)
                    || (self.pos_caps & (1u64 << cidx)) != 0
                {
                    return Err(format!("invalid capture index %{}", d as char));
                }
                Ok(p_idx + 2)
            }
            _ => {
                let item_end = p_idx + 2;
                let kind = compile_single_atom(self.pat, p_idx, item_end, b'%', &mut self.charsets);
                self.atoms[p_idx] = Some(PatternAtom { item_end: item_end as u32, kind });
                Ok(advance_past_quantifier(self.pat, p_idx, item_end, self.allow_bounded_quant))
            }
        }
    }
}

impl CompiledPattern {
    /// Validate and compile `raw_pattern` once into a reusable `CompiledPattern`.
    pub(crate) fn try_compile(
        raw_pattern: &[u8],
        allow_bounded_quant: bool,
    ) -> Result<Self, String> {
        let anchored = raw_pattern.first() == Some(&b'^');
        let pat_start = usize::from(anchored);
        let pat = &raw_pattern[pat_start..];
        let mut b = PatternBuilder {
            pat,
            allow_bounded_quant,
            atoms: vec![None; pat.len()],
            charsets: Vec::new(),
            open_caps: Vec::new(),
            cap_count: 0,
            pos_caps: 0,
        };

        let mut p_idx = 0usize;
        while p_idx < pat.len() {
            match pat[p_idx] {
                b'(' => {
                    if b.cap_count >= super::MAX_PATTERN_CAPS {
                        return Err(String::from("too many captures"));
                    }
                    if pat.get(p_idx + 1) == Some(&b')') {
                        b.pos_caps |= 1u64 << b.cap_count;
                        b.cap_count += 1;
                        p_idx += 2;
                    } else {
                        b.open_caps.push(b.cap_count);
                        b.cap_count += 1;
                        p_idx += 1;
                    }
                }
                b')' => {
                    if b.open_caps.pop().is_none() {
                        return Err(String::from("invalid pattern capture"));
                    }
                    p_idx += 1;
                }
                b'$' if p_idx + 1 == pat.len() => p_idx += 1,
                b'%' => p_idx = b.compile_percent(p_idx)?,
                b'[' => {
                    let item_end = validate_bracket_end(pat, p_idx)?;
                    let kind = compile_single_atom(pat, p_idx, item_end, b'[', &mut b.charsets);
                    b.atoms[p_idx] = Some(PatternAtom { item_end: item_end as u32, kind });
                    p_idx = advance_past_quantifier(pat, p_idx, item_end, allow_bounded_quant);
                }
                first => {
                    let item_end = p_idx + 1;
                    let kind = compile_single_atom(pat, p_idx, item_end, first, &mut b.charsets);
                    b.atoms[p_idx] = Some(PatternAtom { item_end: item_end as u32, kind });
                    p_idx = advance_past_quantifier(pat, p_idx, item_end, allow_bounded_quant);
                }
            }
        }
        if !b.open_caps.is_empty() {
            return Err(String::from("unfinished capture"));
        }

        let filter =
            build_first_byte_filter(pat, anchored, allow_bounded_quant, &b.atoms, &b.charsets);
        Ok(Self {
            raw_pattern: Box::from(raw_pattern),
            anchored,
            allow_bounded_quant,
            cap_count: b.cap_count as u8,
            pat_start,
            filter,
            atoms: b.atoms.into_boxed_slice(),
            charsets: b.charsets.into_boxed_slice(),
        })
    }

    #[inline]
    pub(crate) fn pat(&self) -> &[u8] {
        &self.raw_pattern[self.pat_start..]
    }

    #[inline]
    pub(crate) fn atom_at(&self, p_idx: usize) -> Option<PatternAtom> {
        self.atoms.get(p_idx).copied().flatten()
    }

    #[inline]
    pub(crate) fn charset(&self, cs_id: u32) -> &AsciiCharSet {
        &self.charsets[cs_id as usize]
    }

    #[inline]
    pub(crate) fn atom_matches(&self, atom: PatternAtom, byte: u8) -> bool {
        match atom.kind {
            AtomKind::Never => false,
            AtomKind::AnyByte => true,
            AtomKind::Literal(lit) => byte == lit,
            AtomKind::CharSet(cs_id) => self.charsets[cs_id as usize].contains(byte),
        }
    }

    #[inline]
    pub(crate) fn atom_count_prefix(&self, atom: PatternAtom, bytes: &[u8]) -> usize {
        match atom.kind {
            AtomKind::Never => 0,
            AtomKind::AnyByte => bytes.len(),
            AtomKind::Literal(lit) => bytes.iter().take_while(|&&b| b == lit).count(),
            AtomKind::CharSet(cs_id) => self.charsets[cs_id as usize].count_matching_prefix(bytes),
        }
    }
}

#[inline]
fn intern_charset(charsets: &mut Vec<AsciiCharSet>, cs: AsciiCharSet) -> u32 {
    if let Some(pos) = charsets.iter().position(|existing| existing.bits == cs.bits) {
        return pos as u32;
    }
    let idx = charsets.len() as u32;
    charsets.push(cs);
    idx
}

#[inline]
fn compile_single_atom(
    pat: &[u8],
    p_idx: usize,
    item_end: usize,
    first: u8,
    charsets: &mut Vec<AsciiCharSet>,
) -> AtomKind {
    match first {
        b'.' => AtomKind::AnyByte,
        b'%' => match pat.get(p_idx + 1).copied() {
            None => AtomKind::Never,
            Some(cl) if !cl.is_ascii_alphanumeric() => AtomKind::Literal(cl),
            Some(cl) => {
                let mut bits = [0u64; 4];
                AsciiCharSet::set_escape_bits(&mut bits, cl);
                AtomKind::CharSet(intern_charset(charsets, AsciiCharSet::from_bits(bits)))
            }
        },
        b'[' => match AsciiCharSet::from_pattern_item(pat, p_idx, item_end) {
            Some(cs) => AtomKind::CharSet(intern_charset(charsets, cs)),
            None => AtomKind::Never,
        },
        lit => AtomKind::Literal(lit),
    }
}

#[inline]
fn advance_past_quantifier(
    pat: &[u8],
    p_idx: usize,
    item_end: usize,
    allow_bounded_quant: bool,
) -> usize {
    match pat.get(item_end).copied() {
        Some(b'?' | b'*' | b'+' | b'-') => item_end + 1,
        Some(b'{') if allow_bounded_quant => {
            if let Some((_, _, next_p)) =
                super::super::lua_pattern_ext::try_parse_post_atom_bounded_quant(
                    pat, p_idx, item_end,
                )
            {
                next_p
            } else {
                item_end
            }
        }
        _ => item_end,
    }
}

#[inline]
pub(crate) fn is_pattern_meta_byte(b: u8) -> bool {
    matches!(b, b'^' | b'$' | b'(' | b')' | b'%' | b'.' | b'[' | b']' | b'*' | b'+' | b'-' | b'?')
}

#[inline]
pub(crate) fn lookup_compiled_charset(
    atoms: &[Option<PatternAtom>],
    charsets: &[AsciiCharSet],
    p_idx: usize,
) -> Option<AsciiCharSet> {
    match atoms.get(p_idx).copied().flatten()?.kind {
        AtomKind::CharSet(cs_id) => charsets.get(cs_id as usize).copied(),
        AtomKind::Literal(lit) => {
            let mut bits = [0u64; 4];
            bits[(lit >> 6) as usize] = 1u64 << (lit & 63);
            Some(AsciiCharSet::from_bits(bits))
        }
        AtomKind::Never | AtomKind::AnyByte => None,
    }
}

fn build_first_byte_filter(
    pat: &[u8],
    anchored: bool,
    allow_bquant: bool,
    atoms: &[Option<PatternAtom>],
    charsets: &[AsciiCharSet],
) -> FirstByteFilter {
    if anchored || pat.is_empty() {
        return FirstByteFilter::None;
    }
    let item_p = usize::from(pat[0] == b'(');
    let Some(&b0) = pat.get(item_p) else {
        return FirstByteFilter::None;
    };
    if matches!(b0, b'(' | b')' | b'$' | b'.') {
        return FirstByteFilter::None;
    }
    let item_end = atoms
        .get(item_p)
        .copied()
        .flatten()
        .map_or_else(|| class_end(pat, item_p), |a| a.item_end as usize);
    let quant = pat.get(item_end).copied();
    if matches!(quant, Some(b'?' | b'*' | b'-'))
        || (allow_bquant
            && super::super::lua_pattern_ext::is_optional_quantifier(pat, item_p, item_end, quant))
    {
        return FirstByteFilter::None;
    }
    if b0 == b'%' && pat.get(item_p + 1) == Some(&b'b') {
        return pat
            .get(item_p + 2)
            .copied()
            .map_or(FirstByteFilter::None, FirstByteFilter::Literal);
    }
    if b0 == b'%' && pat.get(item_p + 1) == Some(&b'f') {
        return FirstByteFilter::None;
    }
    if b0 == b'%'
        && quant.is_none()
        && pat.get(item_p + 1).is_some_and(|b| !b.is_ascii_alphanumeric())
    {
        return build_literal_prefix_filter(pat, item_p, allow_bquant, atoms, charsets);
    }
    if b0 == b'%' || b0 == b'[' {
        let Some(set) = lookup_compiled_charset(atoms, charsets, item_p) else {
            return FirstByteFilter::None;
        };
        if item_p == 1 && quant == Some(b'+') {
            if let Some(pair) = super::super::lua_pattern_ext::try_build_cap_pair_lit_filter(
                pat, item_end, set, atoms, charsets,
            ) {
                return pair;
            }
        }
        let fast_mode = if item_p == 0 && item_end == pat.len() {
            1
        } else if item_p == 0 && item_end + 1 == pat.len() && quant == Some(b'+') {
            2
        } else if item_p == 1
            && pat[0] == b'('
            && item_end + 2 == pat.len()
            && quant == Some(b'+')
            && pat[item_end + 1] == b')'
        {
            3
        } else {
            0
        };
        return FirstByteFilter::CharSet { set, fast_mode };
    }
    build_literal_prefix_filter(pat, item_p, allow_bquant, atoms, charsets)
}

fn build_literal_prefix_filter(
    pat: &[u8],
    item_p: usize,
    allow_bquant: bool,
    atoms: &[Option<PatternAtom>],
    charsets: &[AsciiCharSet],
) -> FirstByteFilter {
    let mut prefix = [0u8; 8];
    let mut plen = 0usize;
    let mut p = item_p;
    while p < pat.len() && plen < prefix.len() {
        let b = pat[p];
        if b == b'%' {
            if let Some(&esc) = pat.get(p + 1) {
                if !esc.is_ascii_alphanumeric()
                    && !matches!(pat.get(p + 2).copied(), Some(b'?' | b'*' | b'-'))
                {
                    prefix[plen] = esc;
                    plen += 1;
                    p += 2;
                    continue;
                }
            }
            break;
        }
        if is_pattern_meta_byte(b) {
            break;
        }
        if matches!(pat.get(p + 1).copied(), Some(b'?' | b'*' | b'-'))
            || (allow_bquant
                && super::super::lua_pattern_ext::has_post_atom_quantifier(pat, p, p + 1))
        {
            break;
        }
        prefix[plen] = b;
        plen += 1;
        p += 1;
    }
    if plen >= 2 {
        let tail_plus = (item_p == 0)
            .then(|| {
                super::super::lua_pattern_ext::try_build_tail_plus_set(pat, p, atoms, charsets)
            })
            .flatten();
        return FirstByteFilter::LiteralPrefix { bytes: prefix, len: plen as u8, tail_plus };
    }
    if plen == 1 {
        FirstByteFilter::Literal(prefix[0])
    } else {
        FirstByteFilter::None
    }
}

struct CachedPatternSlot {
    hash: u64,
    last_used: u64,
    compiled: Rc<CompiledPattern>,
}

struct PatternLruCache {
    slots: Vec<CachedPatternSlot>,
    buckets: [u8; CACHE_HASH_BUCKETS],
    mru_slot: u8,
    clock: u64,
}

impl PatternLruCache {
    const fn new() -> Self {
        Self {
            slots: Vec::new(),
            buckets: [EMPTY_BUCKET; CACHE_HASH_BUCKETS],
            mru_slot: EMPTY_BUCKET,
            clock: 0,
        }
    }

    #[inline]
    fn hash_key(raw_pattern: &[u8], allow_bounded_quant: bool) -> u64 {
        use core::hash::{Hash, Hasher};
        let mut h = rustc_hash::FxHasher::default();
        allow_bounded_quant.hash(&mut h);
        raw_pattern.hash(&mut h);
        h.finish()
    }

    #[inline]
    fn get_or_try_compile(
        &mut self,
        raw_pattern: &[u8],
        allow_bquant: bool,
    ) -> Result<Rc<CompiledPattern>, String> {
        if raw_pattern.len() > MAX_CACHED_PATTERN_BYTES {
            return CompiledPattern::try_compile(raw_pattern, allow_bquant).map(Rc::new);
        }
        if self.mru_slot != EMPTY_BUCKET {
            let slot = &mut self.slots[self.mru_slot as usize];
            if slot.compiled.allow_bounded_quant == allow_bquant
                && slot.compiled.raw_pattern.as_ref() == raw_pattern
            {
                self.clock = self.clock.wrapping_add(1);
                slot.last_used = self.clock;
                return Ok(Rc::clone(&slot.compiled));
            }
        }
        let hash = Self::hash_key(raw_pattern, allow_bquant);
        let mask = CACHE_HASH_BUCKETS - 1;
        let mut b = (hash as usize) & mask;
        loop {
            let idx = self.buckets[b];
            if idx == EMPTY_BUCKET {
                break;
            }
            let slot = &mut self.slots[idx as usize];
            if slot.hash == hash
                && slot.compiled.allow_bounded_quant == allow_bquant
                && slot.compiled.raw_pattern.as_ref() == raw_pattern
            {
                self.clock = self.clock.wrapping_add(1);
                slot.last_used = self.clock;
                self.mru_slot = idx;
                return Ok(Rc::clone(&slot.compiled));
            }
            b = (b + 1) & mask;
        }
        let compiled = Rc::new(CompiledPattern::try_compile(raw_pattern, allow_bquant)?);
        self.insert_compiled(hash, Rc::clone(&compiled));
        Ok(compiled)
    }

    fn insert_compiled(&mut self, hash: u64, compiled: Rc<CompiledPattern>) {
        self.clock = self.clock.wrapping_add(1);
        let tick = self.clock;
        if self.slots.len() < COMPILED_PATTERN_CACHE_SLOTS {
            let slot_idx = self.slots.len() as u8;
            self.slots.push(CachedPatternSlot { hash, last_used: tick, compiled });
            let mask = CACHE_HASH_BUCKETS - 1;
            let mut b = (hash as usize) & mask;
            while self.buckets[b] != EMPTY_BUCKET {
                b = (b + 1) & mask;
            }
            self.buckets[b] = slot_idx;
            self.mru_slot = slot_idx;
            return;
        }
        let mut victim = 0usize;
        let mut oldest = self.slots[0].last_used;
        for (idx, slot) in self.slots.iter().enumerate().skip(1) {
            if slot.last_used < oldest {
                oldest = slot.last_used;
                victim = idx;
            }
        }
        self.slots[victim] = CachedPatternSlot { hash, last_used: tick, compiled };
        self.mru_slot = victim as u8;
        self.rebuild_buckets();
    }

    fn rebuild_buckets(&mut self) {
        self.buckets.fill(EMPTY_BUCKET);
        let mask = CACHE_HASH_BUCKETS - 1;
        for (idx, slot) in self.slots.iter().enumerate() {
            let mut b = (slot.hash as usize) & mask;
            while self.buckets[b] != EMPTY_BUCKET {
                b = (b + 1) & mask;
            }
            self.buckets[b] = idx as u8;
        }
    }
}

thread_local! {
    static TLS_PATTERN_CACHE: RefCell<PatternLruCache> = const { RefCell::new(PatternLruCache::new()) };
}

/// Fetch or validate-and-compile `(raw_pattern, allow_bounded_quant)` from the 64-slot thread-local LRU cache.
#[inline]
pub(crate) fn get_compiled_pattern_checked(
    raw_pattern: &[u8],
    allow_bounded_quant: bool,
) -> Result<Rc<CompiledPattern>, String> {
    TLS_PATTERN_CACHE
        .with(|cell| cell.borrow_mut().get_or_try_compile(raw_pattern, allow_bounded_quant))
}

#[inline]
pub(super) fn charge_scan_steps(
    steps_left: &mut usize,
    fuel: Option<&mut i64>,
    fuel_capped: bool,
    scanned: usize,
) -> Result<(), String> {
    let cost = (scanned >> 6).max(1);
    if fuel_capped && cost > *steps_left {
        super::zero_pattern_fuel(fuel);
        return Err(String::from("pattern match exceeded fuel budget"));
    }
    *steps_left = steps_left.saturating_sub(cost);
    super::charge_pattern_fuel(fuel, cost);
    Ok(())
}

pub(super) enum FilterAdvance {
    MatchAt(usize),
    RetryFrom(usize),
    NoMatch,
    Matched(Box<super::LuaMultiFindSpan>),
}

pub(super) fn advance_first_byte_filter(
    filter: &FirstByteFilter,
    haystack: &[u8],
    s0: usize,
    steps_left: &mut usize,
    mut fuel: Option<&mut i64>,
    fuel_capped: bool,
) -> Result<FilterAdvance, String> {
    match filter {
        FirstByteFilter::Literal(lit) => {
            if s0 >= haystack.len() {
                return Ok(FilterAdvance::NoMatch);
            }
            let Some(rel) = memchr::memchr(*lit, &haystack[s0..]) else {
                charge_scan_steps(steps_left, fuel, fuel_capped, haystack.len() - s0)?;
                return Ok(FilterAdvance::NoMatch);
            };
            charge_scan_steps(steps_left, fuel, fuel_capped, rel + 1)?;
            Ok(FilterAdvance::MatchAt(s0 + rel))
        }
        FirstByteFilter::LiteralPrefix { bytes, len, tail_plus } => {
            if s0 >= haystack.len() {
                return Ok(FilterAdvance::NoMatch);
            }
            let plen = *len as usize;
            let Some(rel) =
                super::super::lua_pattern_ext::find_short_prefix(&haystack[s0..], &bytes[..plen])
            else {
                charge_scan_steps(steps_left, fuel, fuel_capped, haystack.len() - s0)?;
                return Ok(FilterAdvance::NoMatch);
            };
            charge_scan_steps(steps_left, fuel.as_deref_mut(), fuel_capped, rel + plen)?;
            let pos = s0 + rel;
            if let Some(tset) = tail_plus {
                let after = pos + plen;
                if haystack.get(after).is_some_and(|&b| tset.contains(b)) {
                    let run = tset.count_matching_prefix(&haystack[after..]).max(1);
                    charge_scan_steps(steps_left, fuel, fuel_capped, run)?;
                    return Ok(FilterAdvance::Matched(Box::new((
                        pos + 1,
                        after + run,
                        [None; super::MAX_PATTERN_CAPS],
                    ))));
                }
                return Ok(FilterAdvance::RetryFrom(pos + 1));
            }
            Ok(FilterAdvance::MatchAt(pos))
        }
        FirstByteFilter::CapPairLit { set1, lit, set2 } => {
            let hit =
                super::super::lua_pattern_ext::find_cap_pair_lit(haystack, s0, set1, *lit, set2);
            let scanned =
                hit.map_or(haystack.len().saturating_sub(s0), |(_, e, _)| e.saturating_sub(s0));
            charge_scan_steps(steps_left, fuel, fuel_capped, scanned)?;
            Ok(match hit {
                Some(span) => FilterAdvance::Matched(Box::new(span)),
                None => FilterAdvance::NoMatch,
            })
        }
        FirstByteFilter::CharSet { set, fast_mode } => {
            if s0 >= haystack.len() {
                return Ok(FilterAdvance::NoMatch);
            }
            let Some(rel) = set.find_first_in(&haystack[s0..]) else {
                charge_scan_steps(steps_left, fuel, fuel_capped, haystack.len() - s0)?;
                return Ok(FilterAdvance::NoMatch);
            };
            charge_scan_steps(steps_left, fuel.as_deref_mut(), fuel_capped, rel + 1)?;
            let pos = s0 + rel;
            match *fast_mode {
                1 => Ok(FilterAdvance::Matched(Box::new((
                    pos + 1,
                    pos + 1,
                    [None; super::MAX_PATTERN_CAPS],
                )))),
                2 | 3 => {
                    let run = set.count_matching_prefix(&haystack[pos..]).max(1);
                    charge_scan_steps(steps_left, fuel, fuel_capped, run)?;
                    let mut caps = [None; super::MAX_PATTERN_CAPS];
                    if *fast_mode == 3 {
                        caps[0] = Some((pos, pos + run));
                    }
                    Ok(FilterAdvance::Matched(Box::new((pos + 1, pos + run, caps))))
                }
                _ => Ok(FilterAdvance::MatchAt(pos)),
            }
        }
        FirstByteFilter::None => Ok(FilterAdvance::MatchAt(s0)),
    }
}
