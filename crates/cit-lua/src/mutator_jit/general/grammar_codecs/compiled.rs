//! Pre-compiled weighted CFG cache for read-only preamble grammar tables (`cit.grammar_expand`).
//!
//! Compiles a constant `JitTable` grammar (`rules_tid < arena.const_tables_count`) once per mutator
//! into flat contiguous Rust vectors with pre-resolved `u16` non-terminal indices, pre-scanned
//! `has_nt` flags, and pre-extracted production weights. Preserves 100% bit-for-bit SplitMix64
//! PRNG draw order and byte output parity with [`super::expand_grammar_into`].

use rustc_hash::FxHashMap;

use super::super::runtime_builtins::next_splitmix_u64;
use super::super::{
    decode_tag, GeneralHostArena, DYN_NIL, KIND_CLOSURE, KIND_STR, KIND_TABLE, KIND_THREAD,
};
use super::{
    push_decimal_i64, GrammarTableSource, BOUNDARY_INTEGERS, KEY_WEIGHT, MAX_GRAMMAR_DEPTH,
    MAX_GRAMMAR_NEST_DEPTH, MAX_GRAMMAR_OUTPUT_BYTES, MAX_GRAMMAR_REP, MAX_GRAMMAR_STEPS,
    MAX_PRODUCTION_WEIGHT,
};

const MAX_COMPILED_GRAMMAR_NODES: usize = 8_192;

#[derive(Debug, Clone)]
pub(crate) enum NtTarget {
    Known(u16),
    Missing,
}

#[derive(Debug, Clone)]
pub(crate) enum CompiledDirective {
    Nt(NtTarget),
    Seq(Box<[CompiledAtom]>),
    OneOf(Box<[CompiledAtom]>),
    Env { key_bytes: Box<[u8]>, key_const_sid: Option<u32>, fallback: Option<Box<CompiledAtom>> },
    IntRange(i64, i64),
    BoundaryInt,
    FuzzIntRange(i64, i64),
    Opt { pct: u64, inner: Box<CompiledAtom> },
    Rep { lo: usize, hi: usize, sep: Box<[u8]>, body: Box<CompiledAtom> },
}

#[derive(Debug, Clone)]
pub(crate) enum CompiledAtom {
    Empty,
    Scalar(Box<[u8]>),
    Directive(CompiledDirective),
    TableSeq(Box<[CompiledAtom]>),
}

#[derive(Debug, Clone)]
pub(crate) enum CompiledProdKind {
    Empty,
    Scalar(Box<[u8]>),
    Directive(CompiledDirective),
    TableSeq(Box<[CompiledAtom]>),
}

#[derive(Debug, Clone)]
pub(crate) struct CompiledProd {
    pub(crate) weight: u64,
    pub(crate) has_nt: bool,
    pub(crate) kind: CompiledProdKind,
}

#[derive(Debug, Clone)]
pub(crate) enum CompiledRule {
    Scalar(Box<[u8]>),
    Alts {
        prods: Box<[CompiledProd]>,
        total_weight: u64,
        term_indices: Box<[u16]>,
        term_total_weight: u64,
    },
}

/// Cached flat representation of a read-only Lua grammar table.
#[derive(Debug, Clone)]
pub struct CompiledGrammar {
    rules: Box<[CompiledRule]>,
    by_name: FxHashMap<Box<[u8]>, u16>,
    by_const_sid: FxHashMap<u32, u16>,
}

struct GrammarCompiler<'a> {
    arena: &'a GeneralHostArena,
    by_name: &'a FxHashMap<Box<[u8]>, u16>,
    budget: usize,
}

impl<'a> GrammarCompiler<'a> {
    fn is_clean_const_table(&self, tid: u32) -> bool {
        (tid as usize) < self.arena.const_tables_count
            && !self.arena.is_hydrated_table_dirty(super::super::make_tagged(KIND_TABLE, tid))
    }

    fn scalar_bytes(&self, val: u64) -> Option<Box<[u8]>> {
        if val == DYN_NIL {
            return Some(Box::new([]));
        }
        if matches!(decode_tag(val), Some((KIND_TABLE | KIND_CLOSURE | KIND_THREAD, _))) {
            return Some(Box::new([]));
        }
        let mut out = Vec::new();
        self.arena.append_scalar_bytes(val, &mut out);
        Some(out.into_boxed_slice())
    }

    fn atom_has_nt_raw(&self, val: u64, scan_depth: usize) -> bool {
        if scan_depth == 0 {
            return false;
        }
        let Some(tid) = self.arena.as_table(val) else {
            return false;
        };
        let len = self.arena.border_len(tid);
        if len == 0 {
            return false;
        }
        match self.arena.classify_directive_op(self.arena.table_get_int_key(tid, 1)) {
            Some(1) => return true,
            Some(3..=6) => return false,
            _ => {}
        }
        (1..=len.min(16)).any(|k| {
            self.atom_has_nt_raw(self.arena.table_get_int_key(tid, k as i64), scan_depth - 1)
        })
    }

    fn compile_table_directive(&mut self, tid: u32) -> Result<Option<CompiledDirective>, ()> {
        let len = self.arena.border_len(tid);
        if len == 0 {
            return Ok(None);
        }
        let Some(raw_op) = self.arena.classify_directive_op(self.arena.table_get_int_key(tid, 1))
        else {
            return Ok(None);
        };
        let op_code = match raw_op {
            1 if len == 2 => 1u8,
            2 if len >= 2 => 2,
            3 if len >= 2 => 3,
            4 if (2..=3).contains(&len) => 4,
            5 if len == 3 => 5,
            6 if (1..=3).contains(&len) => 6,
            7 if len == 3 => 7,
            8 if len == 5 => 8,
            _ => 0,
        };
        match op_code {
            1 => {
                let target = match self.arena.get_bytes(self.arena.table_get_int_key(tid, 2)) {
                    Some(nm) => match self.by_name.get(nm) {
                        Some(&id) => NtTarget::Known(id),
                        None => NtTarget::Missing,
                    },
                    None => NtTarget::Missing,
                };
                Ok(Some(CompiledDirective::Nt(target)))
            }
            2 => {
                let take = len.min(128);
                let mut items = Vec::with_capacity(take.saturating_sub(1));
                for i in 2..=take {
                    items.push(self.compile_atom(self.arena.table_get_int_key(tid, i as i64))?);
                }
                Ok(Some(CompiledDirective::Seq(items.into_boxed_slice())))
            }
            3 => {
                let mut items = Vec::with_capacity(len - 1);
                for i in 2..=len {
                    items.push(self.compile_atom(self.arena.table_get_int_key(tid, i as i64))?);
                }
                Ok(Some(CompiledDirective::OneOf(items.into_boxed_slice())))
            }
            4 => self.compile_env_directive(tid, len).map(Some),
            5 => {
                let a = self.arena.as_int(self.arena.table_get_int_key(tid, 2)).unwrap_or(0);
                let b = self.arena.as_int(self.arena.table_get_int_key(tid, 3)).unwrap_or(0);
                let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
                Ok(Some(CompiledDirective::IntRange(lo, hi)))
            }
            6 => {
                if len == 3 {
                    let a = self.arena.as_int(self.arena.table_get_int_key(tid, 2)).unwrap_or(0);
                    let b = self.arena.as_int(self.arena.table_get_int_key(tid, 3)).unwrap_or(0);
                    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
                    Ok(Some(CompiledDirective::FuzzIntRange(lo, hi)))
                } else {
                    Ok(Some(CompiledDirective::BoundaryInt))
                }
            }
            7 => {
                let pct = self
                    .arena
                    .as_int(self.arena.table_get_int_key(tid, 2))
                    .unwrap_or(50)
                    .clamp(0, 100) as u64;
                let inner = Box::new(self.compile_atom(self.arena.table_get_int_key(tid, 3))?);
                Ok(Some(CompiledDirective::Opt { pct, inner }))
            }
            8 => {
                let raw_lo =
                    self.arena.as_int(self.arena.table_get_int_key(tid, 2)).unwrap_or(0).max(0)
                        as usize;
                let raw_hi =
                    self.arena.as_int(self.arena.table_get_int_key(tid, 3)).unwrap_or(0).max(0)
                        as usize;
                let lo = raw_lo.min(MAX_GRAMMAR_REP);
                let hi = raw_hi.max(lo).min(MAX_GRAMMAR_REP);
                let sep = self.scalar_bytes(self.arena.table_get_int_key(tid, 4)).ok_or(())?;
                let body = Box::new(self.compile_atom(self.arena.table_get_int_key(tid, 5))?);
                Ok(Some(CompiledDirective::Rep { lo, hi, sep, body }))
            }
            _ => Ok(None),
        }
    }

    fn compile_env_directive(&mut self, tid: u32, len: usize) -> Result<CompiledDirective, ()> {
        let key_val = self.arena.table_get_int_key(tid, 2);
        let (key_bytes, key_const_sid) = match decode_tag(key_val) {
            Some((KIND_STR, sid)) if (sid as usize) < self.arena.strings_len => {
                let b = self.arena.str_bytes(sid).to_vec().into_boxed_slice();
                let csid = ((sid as usize) < self.arena.dedup_const_str_count).then_some(sid);
                (b, csid)
            }
            _ => (Box::new([]) as Box<[u8]>, None),
        };
        let fallback = if len >= 3 {
            Some(Box::new(self.compile_atom(self.arena.table_get_int_key(tid, 3))?))
        } else {
            None
        };
        Ok(CompiledDirective::Env { key_bytes, key_const_sid, fallback })
    }

    fn compile_atom(&mut self, val: u64) -> Result<CompiledAtom, ()> {
        if self.budget == 0 {
            return Err(());
        }
        self.budget -= 1;
        if val == DYN_NIL {
            return Ok(CompiledAtom::Empty);
        }
        let Some(tid) = self.arena.as_table(val) else {
            let bytes = self.scalar_bytes(val).ok_or(())?;
            return Ok(if bytes.is_empty() {
                CompiledAtom::Empty
            } else {
                CompiledAtom::Scalar(bytes)
            });
        };
        if !self.is_clean_const_table(tid) {
            return Err(());
        }
        if let Some(dir) = self.compile_table_directive(tid)? {
            return Ok(CompiledAtom::Directive(dir));
        }
        let len = self.arena.border_len(tid).min(128);
        let mut seq = Vec::with_capacity(len);
        for idx in 1..=len {
            seq.push(self.compile_atom(self.arena.table_get_int_key(tid, idx as i64))?);
        }
        Ok(CompiledAtom::TableSeq(seq.into_boxed_slice()))
    }

    fn compile_prod(&mut self, alt: u64) -> Result<CompiledProd, ()> {
        let has_nt = self.atom_has_nt_raw(alt, 3);
        let Some(tid) = self.arena.as_table(alt) else {
            let bytes = self.scalar_bytes(alt).ok_or(())?;
            let kind = if bytes.is_empty() {
                CompiledProdKind::Empty
            } else {
                CompiledProdKind::Scalar(bytes)
            };
            return Ok(CompiledProd { weight: 1, has_nt, kind });
        };
        if !self.is_clean_const_table(tid) {
            return Err(());
        }
        let weight = self
            .arena
            .as_int(self.arena.get_bytes_key(tid, KEY_WEIGHT))
            .filter(|&w| w > 0)
            .map_or(1, |w| (w as u64).min(MAX_PRODUCTION_WEIGHT));
        let kind = if let Some(dir) = self.compile_table_directive(tid)? {
            CompiledProdKind::Directive(dir)
        } else {
            let len = self.arena.border_len(tid).min(128);
            let mut seq = Vec::with_capacity(len);
            for idx in 1..=len {
                seq.push(self.compile_atom(self.arena.table_get_int_key(tid, idx as i64))?);
            }
            CompiledProdKind::TableSeq(seq.into_boxed_slice())
        };
        Ok(CompiledProd { weight, has_nt, kind })
    }
}

/// Attempt to compile a read-only preamble `rules_tid` into a [`CompiledGrammar`].
pub(super) fn try_compile_const_grammar(
    arena: &GeneralHostArena,
    rules_tid: u32,
) -> Option<CompiledGrammar> {
    if (rules_tid as usize) >= arena.const_tables_count
        || arena.is_hydrated_table_dirty(super::super::make_tagged(KIND_TABLE, rules_tid))
    {
        return None;
    }
    let root_tbl = arena.tables.get(rules_tid as usize)?;
    if !root_tbl.array.is_empty() || root_tbl.has_int_map_keys || root_tbl.map.is_empty() {
        return None;
    }
    if root_tbl.map.len() > (u16::MAX as usize) {
        return None;
    }

    let mut by_name: FxHashMap<Box<[u8]>, u16> =
        FxHashMap::with_capacity_and_hasher(root_tbl.map.len(), Default::default());
    let mut by_const_sid: FxHashMap<u32, u16> =
        FxHashMap::with_capacity_and_hasher(root_tbl.map.len(), Default::default());
    let mut raw_entries: Vec<u64> = Vec::with_capacity(root_tbl.map.len());

    for entry in &root_tbl.map {
        if entry.val == DYN_NIL {
            continue;
        }
        let (KIND_STR, ksid) = decode_tag(entry.key)? else {
            return None;
        };
        let key_slice = arena.strings.get(ksid as usize)?.as_slice();
        let rule_id = raw_entries.len() as u16;
        by_name.insert(key_slice.into(), rule_id);
        if (ksid as usize) < arena.dedup_const_str_count {
            by_const_sid.insert(ksid, rule_id);
        }
        raw_entries.push(entry.val);
    }

    let mut compiler =
        GrammarCompiler { arena, by_name: &by_name, budget: MAX_COMPILED_GRAMMAR_NODES };
    let mut rules = Vec::with_capacity(raw_entries.len());
    for rule_val in raw_entries {
        if let Some(rtid) = arena.as_table(rule_val) {
            if !compiler.is_clean_const_table(rtid) {
                return None;
            }
            let count = arena.border_len(rtid).min(256);
            let mut prods = Vec::with_capacity(count);
            let mut total_weight = 0u64;
            let mut term_indices = Vec::with_capacity(count);
            let mut term_total_weight = 0u64;
            for idx in 1..=count {
                let prod = compiler.compile_prod(arena.table_get_int_key(rtid, idx as i64)).ok()?;
                total_weight = total_weight.saturating_add(prod.weight);
                if !prod.has_nt {
                    term_indices.push((idx - 1) as u16);
                    term_total_weight = term_total_weight.saturating_add(prod.weight);
                }
                prods.push(prod);
            }
            rules.push(CompiledRule::Alts {
                prods: prods.into_boxed_slice(),
                total_weight,
                term_indices: term_indices.into_boxed_slice(),
                term_total_weight,
            });
        } else {
            let bytes = compiler.scalar_bytes(rule_val)?;
            rules.push(CompiledRule::Scalar(bytes));
        }
    }

    Some(CompiledGrammar { rules: rules.into_boxed_slice(), by_name, by_const_sid })
}

struct CompiledExpander<'a> {
    grammar: &'a CompiledGrammar,
    arena: &'a mut GeneralHostArena,
    env_tid: Option<u32>,
    seed: &'a mut u64,
    steps_rem: usize,
    out: &'a mut Vec<u8>,
}

impl CompiledExpander<'_> {
    #[inline]
    fn rand_below(&mut self, n: u64) -> u64 {
        if n <= 1 {
            0
        } else {
            next_splitmix_u64(self.seed) % n
        }
    }

    #[inline]
    fn push_bytes(&mut self, bytes: &[u8]) {
        if bytes.is_empty() || self.out.len() >= MAX_GRAMMAR_OUTPUT_BYTES {
            return;
        }
        let avail = MAX_GRAMMAR_OUTPUT_BYTES - self.out.len();
        self.out.extend_from_slice(&bytes[..bytes.len().min(avail)]);
    }

    #[inline]
    fn push_dyn_val(&mut self, val: u64) {
        if val == DYN_NIL || self.out.len() >= MAX_GRAMMAR_OUTPUT_BYTES {
            return;
        }
        self.arena.append_scalar_bytes(val, self.out);
        if self.out.len() > MAX_GRAMMAR_OUTPUT_BYTES {
            self.out.truncate(MAX_GRAMMAR_OUTPUT_BYTES);
        }
    }

    fn choose_compiled_prod<'g>(
        &mut self,
        prods: &'g [CompiledProd],
        total_weight: u64,
        term_indices: &[u16],
        term_total_weight: u64,
        prefer_terminal: bool,
    ) -> Option<&'g CompiledProd> {
        if prods.is_empty() {
            return None;
        }
        if prefer_terminal {
            if !term_indices.is_empty() && term_total_weight > 0 {
                let mut pick = self.rand_below(term_total_weight);
                for &t_idx in term_indices {
                    let prod = &prods[t_idx as usize];
                    if pick < prod.weight {
                        return Some(prod);
                    }
                    pick -= prod.weight;
                }
            }
            return self.choose_compiled_prod(prods, total_weight, term_indices, 0, false);
        }
        if total_weight == 0 {
            return None;
        }
        let mut pick = self.rand_below(total_weight);
        for prod in prods {
            if pick < prod.weight {
                return Some(prod);
            }
            pick -= prod.weight;
        }
        None
    }

    fn expand_rule_id(&mut self, rule_opt: Option<u16>, depth: usize, nest_depth: usize) {
        if self.steps_rem == 0
            || nest_depth >= MAX_GRAMMAR_NEST_DEPTH
            || self.out.len() >= MAX_GRAMMAR_OUTPUT_BYTES
        {
            return;
        }
        self.steps_rem -= 1;
        let Some(rule_id) = rule_opt else {
            return;
        };
        let Some(rule) = self.grammar.rules.get(rule_id as usize) else {
            return;
        };
        match rule {
            CompiledRule::Scalar(bytes) => self.push_bytes(bytes),
            CompiledRule::Alts { prods, total_weight, term_indices, term_total_weight } => {
                if let Some(chosen) = self.choose_compiled_prod(
                    prods,
                    *total_weight,
                    term_indices,
                    *term_total_weight,
                    depth == 0,
                ) {
                    self.expand_prod(chosen, depth, nest_depth + 1);
                }
            }
        }
    }

    fn expand_prod(&mut self, prod: &CompiledProd, depth: usize, nest_depth: usize) {
        if self.steps_rem == 0
            || nest_depth >= MAX_GRAMMAR_NEST_DEPTH
            || self.out.len() >= MAX_GRAMMAR_OUTPUT_BYTES
        {
            return;
        }
        match &prod.kind {
            CompiledProdKind::Empty => {}
            CompiledProdKind::Scalar(b) => self.push_bytes(b),
            CompiledProdKind::Directive(dir) => {
                if self.steps_rem > 0 && nest_depth + 1 < MAX_GRAMMAR_NEST_DEPTH {
                    self.expand_directive(dir, depth, nest_depth + 1);
                }
            }
            CompiledProdKind::TableSeq(seq) => {
                for atom in seq.iter() {
                    if self.steps_rem == 0 || self.out.len() >= MAX_GRAMMAR_OUTPUT_BYTES {
                        break;
                    }
                    self.expand_atom(atom, depth, nest_depth + 1);
                }
            }
        }
    }

    fn expand_atom(&mut self, atom: &CompiledAtom, depth: usize, nest_depth: usize) {
        if self.steps_rem == 0
            || nest_depth >= MAX_GRAMMAR_NEST_DEPTH
            || self.out.len() >= MAX_GRAMMAR_OUTPUT_BYTES
        {
            return;
        }
        self.steps_rem -= 1;
        match atom {
            CompiledAtom::Empty => {}
            CompiledAtom::Scalar(b) => self.push_bytes(b),
            CompiledAtom::Directive(dir) => {
                if self.steps_rem > 0 && nest_depth + 1 < MAX_GRAMMAR_NEST_DEPTH {
                    self.expand_directive(dir, depth, nest_depth + 1);
                }
            }
            CompiledAtom::TableSeq(seq) => {
                if nest_depth + 1 < MAX_GRAMMAR_NEST_DEPTH {
                    for item in seq.iter() {
                        if self.steps_rem == 0 || self.out.len() >= MAX_GRAMMAR_OUTPUT_BYTES {
                            break;
                        }
                        self.expand_atom(item, depth, nest_depth + 2);
                    }
                }
            }
        }
    }

    fn expand_directive(&mut self, dir: &CompiledDirective, depth: usize, nest_depth: usize) {
        match dir {
            CompiledDirective::Nt(target) => {
                if depth > 0 {
                    let id_opt = match target {
                        NtTarget::Known(id) => Some(*id),
                        NtTarget::Missing => None,
                    };
                    self.expand_rule_id(id_opt, depth - 1, nest_depth + 1);
                }
            }
            CompiledDirective::Seq(items) => {
                for item in items.iter() {
                    if self.steps_rem == 0 || self.out.len() >= MAX_GRAMMAR_OUTPUT_BYTES {
                        break;
                    }
                    self.expand_atom(item, depth, nest_depth + 1);
                }
            }
            CompiledDirective::OneOf(items) => {
                if !items.is_empty() {
                    let pick = self.rand_below(items.len() as u64) as usize;
                    self.expand_atom(&items[pick], depth, nest_depth + 1);
                }
            }
            CompiledDirective::Env { key_bytes, key_const_sid, fallback } => {
                self.expand_env(
                    key_bytes,
                    *key_const_sid,
                    fallback.as_deref(),
                    depth,
                    nest_depth + 1,
                );
            }
            CompiledDirective::IntRange(lo, hi) => self.expand_int_range(*lo, *hi),
            CompiledDirective::BoundaryInt => {
                let v = BOUNDARY_INTEGERS[self.rand_below(BOUNDARY_INTEGERS.len() as u64) as usize];
                push_decimal_i64(v, self.out);
            }
            CompiledDirective::FuzzIntRange(lo, hi) => {
                let mode = self.rand_below(8);
                let chosen = match mode {
                    0 => lo.saturating_sub(1),
                    1 => hi.saturating_add(1),
                    2 => {
                        BOUNDARY_INTEGERS[self.rand_below(BOUNDARY_INTEGERS.len() as u64) as usize]
                    }
                    3 => {
                        if self.rand_below(2) == 0 {
                            *lo
                        } else {
                            *hi
                        }
                    }
                    _ => {
                        self.expand_int_range(*lo, *hi);
                        return;
                    }
                };
                push_decimal_i64(chosen, self.out);
            }
            CompiledDirective::Opt { pct, inner } => {
                if self.rand_below(100) < *pct {
                    self.expand_atom(inner, depth, nest_depth + 1);
                }
            }
            CompiledDirective::Rep { lo, hi, sep, body } => {
                if nest_depth + 1 < MAX_GRAMMAR_NEST_DEPTH {
                    let count = if depth == 0 {
                        *lo
                    } else {
                        *lo + self.rand_below((*hi - *lo + 1) as u64) as usize
                    };
                    for k in 0..count {
                        if self.steps_rem == 0 || self.out.len() >= MAX_GRAMMAR_OUTPUT_BYTES {
                            break;
                        }
                        if k > 0 {
                            self.push_bytes(sep);
                        }
                        self.expand_atom(body, depth.saturating_sub(1), nest_depth + 2);
                    }
                }
            }
        }
    }

    fn expand_env(
        &mut self,
        key_bytes: &[u8],
        key_const_sid: Option<u32>,
        fallback: Option<&CompiledAtom>,
        depth: usize,
        nest_depth: usize,
    ) {
        if let Some(etid) = self.env_tid {
            let pool = if let Some(csid) = key_const_sid {
                self.arena.table_map_get_const_str_slot(etid, csid).map_or(DYN_NIL, |(v, _)| v)
            } else {
                self.arena.get_bytes_key(etid, key_bytes)
            };
            if let Some(ptid) = self.arena.as_table(pool) {
                let plen = self.arena.border_len(ptid);
                if plen > 0 {
                    let idx = 1 + (self.rand_below(plen as u64) as i64);
                    let chosen = self.arena.table_get_int_key(ptid, idx);
                    self.push_dyn_val(chosen);
                    return;
                }
            } else if pool != DYN_NIL {
                self.push_dyn_val(pool);
                return;
            }
        }
        if let Some(fb) = fallback {
            self.expand_atom(fb, depth, nest_depth + 1);
        }
    }

    fn expand_int_range(&mut self, lo: i64, hi: i64) {
        let span = (i128::from(hi) - i128::from(lo)) as u128;
        let offset = if span >= u128::from(u64::MAX) {
            u128::from(next_splitmix_u64(self.seed))
        } else {
            u128::from(self.rand_below((span + 1) as u64))
        };
        let chosen = (i128::from(lo) + (offset as i128)) as i64;
        push_decimal_i64(chosen, self.out);
    }
}

/// Call-site parameters passed to [`expand_compiled_grammar_into`].
pub(super) struct CompiledExpandCall<'a> {
    pub(super) start_arg: Option<u64>,
    pub(super) start_slice: &'a [u8],
    pub(super) max_depth: usize,
    pub(super) env_tid: Option<u32>,
}

/// Expand `call.start_slice` using a cached [`CompiledGrammar`] into `out`.
pub(super) fn expand_compiled_grammar_into(
    grammar: &CompiledGrammar,
    arena: &mut GeneralHostArena,
    call: CompiledExpandCall<'_>,
    seed: &mut u64,
    out: &mut Vec<u8>,
) {
    out.clear();
    if call.start_slice.is_empty() {
        return;
    }
    let start_id = call
        .start_arg
        .and_then(decode_tag)
        .and_then(|(k, sid)| {
            (k == KIND_STR && (sid as usize) < arena.dedup_const_str_count)
                .then(|| grammar.by_const_sid.get(&sid).copied())
                .flatten()
        })
        .or_else(|| grammar.by_name.get(call.start_slice).copied());
    let mut exp = CompiledExpander {
        grammar,
        arena,
        env_tid: call.env_tid,
        seed,
        steps_rem: MAX_GRAMMAR_STEPS,
        out,
    };
    exp.expand_rule_id(start_id, call.max_depth.min(MAX_GRAMMAR_DEPTH), 0);
}
