//! Compositional language, token-stream, live-identifier, and weighted grammar intrinsics
//! (`cit.pick`, `cit.lex`, `cit.extract_idents`, `cit.grammar_expand`).
//!
//! Gives grammar- and language-oriented Lua programs the same zero-copy, bounded,
//! deterministic native building blocks that [`super::stream_codecs`] provides for binary formats.

mod compiled;
mod lex_impl;
mod preparsed;

use std::sync::Arc;

use rustc_hash::FxHashMap;

pub use self::compiled::CompiledGrammar;
pub(crate) use self::lex_impl::dispatch_grammar_builtin;
pub use self::lex_impl::{extract_unique_idents, lex_source_tokens};
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) use self::lex_impl::{
    jit_gen_extract_idents_fast, jit_gen_grammar_expand_fast, jit_gen_lex_fast, jit_gen_pick_fast,
};
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) use self::preparsed::jit_gen_remap_idents_fast;
pub use self::preparsed::{
    preparse_source_input, remap_source_idents, with_preparsed_input_scope,
    with_seed_preparsed_slot_scope, PreParsedInput, SeedPreParsedSlot,
};

use super::runtime::{append_dyn_val_bytes, coerce_to_int, format_dyn_val_bytes};
use super::runtime_builtins::next_splitmix_u64;
use super::{decode_tag, make_tagged, GeneralHostArena, DYN_NIL, KIND_STR, KIND_TABLE};
use crate::jit::mutator_jit::JitMutatorContext;

/// Default token cap for `cit.lex(str)`.
pub const DEFAULT_LEX_MAX_TOKENS: usize = 512;
/// Hard per-call token cap for `cit.lex(str, comment, max_tokens)`.
pub const MAX_LEX_TOKENS: usize = 2_048;
/// Default minimum identifier byte length for `cit.extract_idents`.
pub const DEFAULT_IDENT_MIN_LEN: usize = 2;
/// Default maximum unique identifiers returned by `cit.extract_idents`.
pub const DEFAULT_IDENT_MAX_COUNT: usize = 64;
/// Hard per-call identifier cap for `cit.extract_idents`.
pub const MAX_EXTRACTED_IDENTS: usize = 256;
/// Default recursion depth limit for `cit.grammar_expand`.
pub const DEFAULT_GRAMMAR_DEPTH: usize = 6;
/// Hard recursion depth limit for `cit.grammar_expand`.
pub const MAX_GRAMMAR_DEPTH: usize = 24;
/// Hard AST/directive structural nesting depth limit for `cit.grammar_expand`.
pub const MAX_GRAMMAR_NEST_DEPTH: usize = 32;
/// Hard expansion step budget per `cit.grammar_expand` call.
pub const MAX_GRAMMAR_STEPS: usize = 2_048;
/// Hard repetition count per `{"rep", min, max, sep, atom}` directive.
pub const MAX_GRAMMAR_REP: usize = 32;
/// Hard output byte cap per `cit.grammar_expand` call.
pub const MAX_GRAMMAR_OUTPUT_BYTES: usize = 65_536;
/// Maximum weight accepted on a weighted production `{ w = N, ... }`.
const MAX_PRODUCTION_WEIGHT: u64 = 10_000;

const KEY_WEIGHT: &[u8] = b"w";
const OP_NT: &[u8] = b"nt";
const OP_SEQ: &[u8] = b"seq";
const OP_ONEOF: &[u8] = b"oneof";
const OP_ENV: &[u8] = b"env";
const OP_INT: &[u8] = b"int";
const OP_BOUNDARY_INT: &[u8] = b"boundary_int";
const OP_FUZZ_INT: &[u8] = b"fuzz_int";
const OP_OPT: &[u8] = b"opt";
const OP_REP: &[u8] = b"rep";

const BOUNDARY_INTEGERS: [i64; 32] = [
    0,
    1,
    -1,
    2,
    -2,
    7,
    8,
    15,
    16,
    31,
    32,
    63,
    64,
    127,
    128,
    -128,
    255,
    256,
    511,
    512,
    1_023,
    1_024,
    4_095,
    4_096,
    32_767,
    32_768,
    -32_768,
    65_535,
    65_536,
    i32::MAX as i64,
    i32::MIN as i64,
    i64::MAX,
];

/// Pooled scratch buffers and pre-interned `cit.lex` / `cit.grammar_expand` string descriptors.
#[derive(Debug)]
pub struct GrammarArenaScratch {
    pub(super) tokens: Vec<LexToken>,
    pub(super) ident_spans: Vec<(usize, usize)>,
    pub(super) expand_out: Vec<u8>,
    pub(super) interns_ready: bool,
    pub(super) ops_ready: bool,
    pub(super) lex_key_sids: [u32; 5],
    pub(super) lex_key_tags: [u64; 5],
    pub(super) lex_has_non_dedup_key: bool,
    pub(super) lex_kind_vals: [u64; 6],
    pub(super) w_key_tag: u64,
    pub(super) op_tags: [u64; 9],
    pub(super) const_ascii_vals: [u64; 128],
    pub(super) call_epoch: u32,
    pub(super) span_cache: Vec<(u64, u64)>,
    pub(super) compiled_grammars: FxHashMap<u32, Option<Arc<CompiledGrammar>>>,
}

impl Default for GrammarArenaScratch {
    fn default() -> Self {
        Self {
            tokens: Vec::new(),
            ident_spans: Vec::new(),
            expand_out: Vec::new(),
            interns_ready: false,
            ops_ready: false,
            lex_key_sids: [0; 5],
            lex_key_tags: [0; 5],
            lex_has_non_dedup_key: false,
            lex_kind_vals: [0; 6],
            w_key_tag: 0,
            op_tags: [0; 9],
            const_ascii_vals: [0; 128],
            call_epoch: 1,
            span_cache: vec![(0, 0); 256],
            compiled_grammars: FxHashMap::default(),
        }
    }
}

impl GrammarArenaScratch {
    pub(crate) fn invalidate_interns(&mut self) {
        self.interns_ready = false;
        self.ops_ready = false;
        self.w_key_tag = 0;
        self.op_tags = [0; 9];
        self.const_ascii_vals.fill(0);
        self.span_cache.fill((0, 0));
        self.compiled_grammars.clear();
    }

    #[inline]
    pub(crate) fn bump_call_epoch(&mut self) {
        self.call_epoch = self.call_epoch.wrapping_add(1);
        if self.call_epoch == 0 {
            self.call_epoch = 1;
            self.span_cache.fill((0, 0));
        }
    }
}

/// Lexical category produced by [`lex_source_tokens`] and `cit.lex`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum LexTokenKind {
    Ident = 0,
    Int = 1,
    Float = 2,
    Str = 3,
    Delim = 4,
    Op = 5,
}

impl LexTokenKind {
    pub(super) const ALL: [Self; 6] =
        [Self::Ident, Self::Int, Self::Float, Self::Str, Self::Delim, Self::Op];

    /// Canonical lowercase name stored in each Lua token table's `kind` field.
    #[must_use]
    pub const fn as_bytes(self) -> &'static [u8] {
        match self {
            Self::Ident => b"ident",
            Self::Int => b"int",
            Self::Float => b"float",
            Self::Str => b"str",
            Self::Delim => b"delim",
            Self::Op => b"op",
        }
    }
}

/// Zero-copy lexical token span (`start..end` 0-based byte indices) with delimiter nesting depth.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LexToken {
    pub kind: LexTokenKind,
    pub start: usize,
    pub end: usize,
    pub depth: u32,
}

/// Read-only host-table adapter enabling zero-cost generic grammar expansion across runtimes
/// (native `cit-lua` [`GeneralHostArena`] and external reference Lua 5.4 VMs).
pub trait GrammarTableSource {
    /// Opaque runtime value representation.
    type Val: Copy;
    /// Opaque table handle representation.
    type TableId: Copy;

    /// Return `true` if `val` is Lua `nil`.
    fn is_nil(&self, val: Self::Val) -> bool;
    /// Extract a table handle when `val` references a table.
    fn as_table(&self, val: Self::Val) -> Option<Self::TableId>;
    /// Sequence border length (`#t`) of `table`.
    fn border_len(&self, table: Self::TableId) -> usize;
    /// Read 1-based integer key `idx` from `table`.
    fn get_int(&self, table: Self::TableId, idx: i64) -> Self::Val;
    /// Read byte-string key `key` from `table`.
    fn get_bytes_key(&self, table: Self::TableId, key: &[u8]) -> Self::Val;
    /// Extract raw string bytes when `val` is a Lua string.
    fn as_string_bytes(&self, val: Self::Val) -> Option<Vec<u8>>;
    /// Borrow raw string bytes when `val` is a Lua string without allocating when supported.
    fn with_string_bytes<R>(&self, val: Self::Val, f: impl FnOnce(&[u8]) -> R) -> Option<R> {
        self.as_string_bytes(val).map(|b| f(&b))
    }
    /// Classify a directive opcode string (`1=nt..8=rep`, `0=other`, `None=non-string`).
    fn classify_directive_op(&self, val: Self::Val) -> Option<u8> {
        self.with_string_bytes(val, |op| match op {
            OP_NT => 1,
            OP_SEQ => 2,
            OP_ONEOF => 3,
            OP_ENV => 4,
            OP_INT => 5,
            OP_BOUNDARY_INT | OP_FUZZ_INT => 6,
            OP_OPT => 7,
            OP_REP => 8,
            _ => 0,
        })
    }
    /// Coerce `val` to a Lua 5.4 integer when exact.
    fn as_int(&self, val: Self::Val) -> Option<i64>;
    /// Append `tostring`-style scalar bytes of `val` into `out` (ignoring `nil`/tables).
    fn append_scalar_bytes(&self, val: Self::Val, out: &mut Vec<u8>);
}

impl GrammarTableSource for GeneralHostArena {
    type Val = u64;
    type TableId = u32;

    #[inline]
    fn is_nil(&self, val: u64) -> bool {
        val == DYN_NIL
    }

    #[inline]
    fn as_table(&self, val: u64) -> Option<u32> {
        decode_tag(val).and_then(|(k, tid)| (k == KIND_TABLE).then_some(tid))
    }

    #[inline]
    fn border_len(&self, table: u32) -> usize {
        self.table_dense_len(table) as usize
    }

    #[inline]
    fn get_int(&self, table: u32, idx: i64) -> u64 {
        self.table_get_int_key(table, idx)
    }

    #[inline]
    fn get_bytes_key(&self, table: u32, key: &[u8]) -> u64 {
        let Some(tbl) = self.tables.get(table as usize) else {
            return DYN_NIL;
        };
        if key == KEY_WEIGHT && self.grammar_scratch.w_key_tag != 0 && !tbl.has_dyn_str_key {
            let wt = self.grammar_scratch.w_key_tag;
            for e in &tbl.map {
                if e.key == wt {
                    return e.val;
                }
            }
            return DYN_NIL;
        }
        if tbl.map_index.is_empty() {
            let klen = key.len();
            for e in &tbl.map {
                if let Some((KIND_STR, sid)) = decode_tag(e.key) {
                    let s_idx = sid as usize;
                    if self.str_descs.get(s_idx).is_some_and(|d| d.len == klen)
                        && self.strings.get(s_idx).is_some_and(|s| s.as_slice() == key)
                    {
                        return e.val;
                    }
                }
            }
            return DYN_NIL;
        }
        self.table_map_get_by_bytes(table, key)
    }

    #[inline]
    fn as_string_bytes(&self, val: u64) -> Option<Vec<u8>> {
        self.get_bytes(val).map(<[u8]>::to_vec)
    }

    #[inline]
    fn with_string_bytes<R>(&self, val: u64, f: impl FnOnce(&[u8]) -> R) -> Option<R> {
        self.get_bytes(val).map(f)
    }

    #[inline]
    fn classify_directive_op(&self, val: u64) -> Option<u8> {
        let (KIND_STR, sid) = decode_tag(val)? else {
            return None;
        };
        if self.grammar_scratch.ops_ready && (sid as usize) < self.dedup_const_str_count {
            let t = &self.grammar_scratch.op_tags;
            return Some(if val == t[0] {
                1
            } else if val == t[1] {
                2
            } else if val == t[2] {
                3
            } else if val == t[3] {
                4
            } else if val == t[4] {
                5
            } else if val == t[5] || val == t[6] {
                6
            } else if val == t[7] {
                7
            } else if val == t[8] {
                8
            } else {
                0
            });
        }
        self.get_bytes(val).map(|op| match op {
            OP_NT => 1,
            OP_SEQ => 2,
            OP_ONEOF => 3,
            OP_ENV => 4,
            OP_INT => 5,
            OP_BOUNDARY_INT | OP_FUZZ_INT => 6,
            OP_OPT => 7,
            OP_REP => 8,
            _ => 0,
        })
    }

    #[inline]
    fn as_int(&self, val: u64) -> Option<i64> {
        coerce_to_int(self, val)
    }

    #[inline]
    fn append_scalar_bytes(&self, val: u64, out: &mut Vec<u8>) {
        if let Some(b) = self.get_bytes(val) {
            out.extend_from_slice(b);
        } else {
            append_dyn_val_bytes(self, val, out);
        }
    }
}

/// Deterministically expand `start_sym` against weighted CFG `rules` and optional live `env`
/// using `seed` (SplitMix64), bounded by [`MAX_GRAMMAR_DEPTH`], [`MAX_GRAMMAR_STEPS`], and
/// [`MAX_GRAMMAR_OUTPUT_BYTES`].
pub fn expand_grammar_with_source<S: GrammarTableSource>(
    src: &S,
    rules: S::TableId,
    start_sym: &[u8],
    max_depth: usize,
    env: Option<S::TableId>,
    seed: &mut u64,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(128);
    expand_grammar_into(src, rules, start_sym, max_depth, env, seed, &mut out);
    out
}

fn expand_grammar_into<S: GrammarTableSource>(
    src: &S,
    rules: S::TableId,
    start_sym: &[u8],
    max_depth: usize,
    env: Option<S::TableId>,
    seed: &mut u64,
    out: &mut Vec<u8>,
) {
    out.clear();
    if start_sym.is_empty() {
        return;
    }
    let mut exp = GrammarExpander {
        seed,
        src,
        rules_tid: rules,
        env_tid: env,
        steps_rem: MAX_GRAMMAR_STEPS,
        out,
    };
    exp.expand_rule(start_sym, max_depth.min(MAX_GRAMMAR_DEPTH), 0);
}

#[inline]
fn push_decimal_i64(val: i64, out: &mut Vec<u8>) {
    let mut buf = [0u8; 24];
    let mut pos = buf.len();
    let neg = val < 0;
    let mut mag = val.unsigned_abs();
    if mag == 0 {
        pos -= 1;
        buf[pos] = b'0';
    } else {
        while mag > 0 {
            pos -= 1;
            buf[pos] = b'0' + (mag % 10) as u8;
            mag /= 10;
        }
    }
    if neg {
        pos -= 1;
        buf[pos] = b'-';
    }
    let avail = MAX_GRAMMAR_OUTPUT_BYTES.saturating_sub(out.len());
    let slice = &buf[pos..];
    if avail > 0 {
        out.extend_from_slice(&slice[..slice.len().min(avail)]);
    }
}

struct GrammarExpander<'a, S: GrammarTableSource> {
    seed: &'a mut u64,
    src: &'a S,
    rules_tid: S::TableId,
    env_tid: Option<S::TableId>,
    steps_rem: usize,
    out: &'a mut Vec<u8>,
}

impl<S: GrammarTableSource> GrammarExpander<'_, S> {
    #[inline]
    fn rand_below(&mut self, n: u64) -> u64 {
        if n <= 1 {
            0
        } else {
            next_splitmix_u64(self.seed) % n
        }
    }

    #[inline]
    fn push_val(&mut self, val: S::Val) {
        if self.src.is_nil(val) || self.out.len() >= MAX_GRAMMAR_OUTPUT_BYTES {
            return;
        }
        self.src.append_scalar_bytes(val, self.out);
        if self.out.len() > MAX_GRAMMAR_OUTPUT_BYTES {
            self.out.truncate(MAX_GRAMMAR_OUTPUT_BYTES);
        }
    }

    fn atom_has_nt(&self, val: S::Val, scan_depth: usize) -> bool {
        if scan_depth == 0 {
            return false;
        }
        let Some(tid) = self.src.as_table(val) else {
            return false;
        };
        let len = self.src.border_len(tid);
        if len == 0 {
            return false;
        }
        match self.src.classify_directive_op(self.src.get_int(tid, 1)) {
            Some(1) => return true,
            Some(3..=6) => return false,
            _ => {}
        }
        (1..=len.min(16)).any(|k| self.atom_has_nt(self.src.get_int(tid, k as i64), scan_depth - 1))
    }

    #[inline]
    fn prod_weight(&self, val: S::Val) -> u64 {
        let Some(tid) = self.src.as_table(val) else {
            return 1;
        };
        self.src
            .as_int(self.src.get_bytes_key(tid, KEY_WEIGHT))
            .filter(|&w| w > 0)
            .map_or(1, |w| (w as u64).min(MAX_PRODUCTION_WEIGHT))
    }

    fn choose_production(&mut self, rule_tid: S::TableId, prefer_terminal: bool) -> Option<S::Val> {
        let count = self.src.border_len(rule_tid);
        if count == 0 {
            return None;
        }
        let n = count.min(256);
        let mut total_w = 0u64;
        let mut cands_inl: [(Option<S::Val>, u64); 16] = [(None, 0); 16];
        let mut cands_ovf: Vec<(S::Val, u64)> = Vec::new();
        let mut cands_len = 0usize;
        for idx in 1..=n {
            let alt = self.src.get_int(rule_tid, idx as i64);
            if prefer_terminal && self.atom_has_nt(alt, 3) {
                continue;
            }
            let w = self.prod_weight(alt);
            total_w = total_w.saturating_add(w);
            if cands_len < 16 {
                cands_inl[cands_len] = (Some(alt), w);
            } else {
                cands_ovf.push((alt, w));
            }
            cands_len += 1;
        }
        if cands_len == 0 || total_w == 0 {
            return prefer_terminal.then(|| self.choose_production(rule_tid, false)).flatten();
        }
        let mut pick = self.rand_below(total_w);
        for &(alt_opt, w) in &cands_inl[..cands_len.min(16)] {
            if pick < w {
                return alt_opt;
            }
            pick -= w;
        }
        for (alt, w) in cands_ovf {
            if pick < w {
                return Some(alt);
            }
            pick -= w;
        }
        None
    }

    fn expand_rule(&mut self, name: &[u8], depth: usize, nest_depth: usize) {
        if self.steps_rem == 0
            || nest_depth >= MAX_GRAMMAR_NEST_DEPTH
            || self.out.len() >= MAX_GRAMMAR_OUTPUT_BYTES
        {
            return;
        }
        self.steps_rem -= 1;
        let rule_val = self.src.get_bytes_key(self.rules_tid, name);
        let Some(rtid) = self.src.as_table(rule_val) else {
            self.push_val(rule_val);
            return;
        };
        if let Some(chosen) = self.choose_production(rtid, depth == 0) {
            self.expand_production(chosen, depth, nest_depth + 1);
        }
    }

    fn expand_production(&mut self, prod: S::Val, depth: usize, nest_depth: usize) {
        if self.steps_rem == 0
            || nest_depth >= MAX_GRAMMAR_NEST_DEPTH
            || self.out.len() >= MAX_GRAMMAR_OUTPUT_BYTES
        {
            return;
        }
        let Some(tid) = self.src.as_table(prod) else {
            self.push_val(prod);
            return;
        };
        if self.try_expand_directive(tid, depth, nest_depth + 1) {
            return;
        }
        let len = self.src.border_len(tid);
        for idx in 1..=len.min(128) {
            if self.steps_rem == 0 || self.out.len() >= MAX_GRAMMAR_OUTPUT_BYTES {
                break;
            }
            self.expand_atom(self.src.get_int(tid, idx as i64), depth, nest_depth + 1);
        }
    }

    fn expand_atom(&mut self, atom: S::Val, depth: usize, nest_depth: usize) {
        if self.steps_rem == 0
            || nest_depth >= MAX_GRAMMAR_NEST_DEPTH
            || self.out.len() >= MAX_GRAMMAR_OUTPUT_BYTES
        {
            return;
        }
        self.steps_rem -= 1;
        let Some(tid) = self.src.as_table(atom) else {
            self.push_val(atom);
            return;
        };
        if !self.try_expand_directive(tid, depth, nest_depth + 1)
            && nest_depth + 1 < MAX_GRAMMAR_NEST_DEPTH
        {
            let len = self.src.border_len(tid);
            for idx in 1..=len.min(128) {
                if self.steps_rem == 0 || self.out.len() >= MAX_GRAMMAR_OUTPUT_BYTES {
                    break;
                }
                self.expand_atom(self.src.get_int(tid, idx as i64), depth, nest_depth + 2);
            }
        }
    }

    fn try_expand_directive(&mut self, tid: S::TableId, depth: usize, nest_depth: usize) -> bool {
        if self.steps_rem == 0 || nest_depth >= MAX_GRAMMAR_NEST_DEPTH {
            return true;
        }
        let len = self.src.border_len(tid);
        if len == 0 {
            return false;
        }
        let Some(raw_op) = self.src.classify_directive_op(self.src.get_int(tid, 1)) else {
            return false;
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
                self.expand_nt_directive(tid, depth, nest_depth);
                true
            }
            2 => {
                for i in 2..=len.min(128) {
                    if self.steps_rem == 0 || self.out.len() >= MAX_GRAMMAR_OUTPUT_BYTES {
                        break;
                    }
                    self.expand_atom(self.src.get_int(tid, i as i64), depth, nest_depth + 1);
                }
                true
            }
            3 => {
                let pick = 2 + (self.rand_below((len - 1) as u64) as i64);
                self.expand_atom(self.src.get_int(tid, pick), depth, nest_depth + 1);
                true
            }
            4 => {
                self.expand_env_directive(tid, len, depth, nest_depth + 1);
                true
            }
            5 => {
                self.expand_int_directive(tid);
                true
            }
            6 => {
                if len == 3 {
                    self.expand_fuzz_int_range(tid);
                } else {
                    let v =
                        BOUNDARY_INTEGERS[self.rand_below(BOUNDARY_INTEGERS.len() as u64) as usize];
                    push_decimal_i64(v, self.out);
                }
                true
            }
            7 => {
                let pct =
                    self.src.as_int(self.src.get_int(tid, 2)).unwrap_or(50).clamp(0, 100) as u64;
                if self.rand_below(100) < pct {
                    self.expand_atom(self.src.get_int(tid, 3), depth, nest_depth + 1);
                }
                true
            }
            8 => {
                self.expand_rep_directive(tid, depth, nest_depth + 1);
                true
            }
            _ => false,
        }
    }

    fn expand_nt_directive(&mut self, tid: S::TableId, depth: usize, nest_depth: usize) {
        if depth == 0 {
            return;
        }
        let mut inline_nm = [0u8; 64];
        let mut heap_nm: Option<Vec<u8>> = None;
        let nm_len = self.src.with_string_bytes(self.src.get_int(tid, 2), |nm| {
            if nm.len() <= 64 {
                inline_nm[..nm.len()].copy_from_slice(nm);
            } else {
                heap_nm = Some(nm.to_vec());
            }
            nm.len()
        });
        if let Some(nlen) = nm_len {
            let sym = match heap_nm.as_deref() {
                Some(h) => h,
                None => &inline_nm[..nlen],
            };
            self.expand_rule(sym, depth - 1, nest_depth + 1);
        }
    }

    fn expand_env_directive(
        &mut self,
        tid: S::TableId,
        len: usize,
        depth: usize,
        nest_depth: usize,
    ) {
        if let Some(etid) = self.env_tid {
            let pool_opt = self
                .src
                .with_string_bytes(self.src.get_int(tid, 2), |kb| self.src.get_bytes_key(etid, kb));
            if let Some(pool) = pool_opt {
                if let Some(ptid) = self.src.as_table(pool) {
                    let plen = self.src.border_len(ptid);
                    if plen > 0 {
                        let idx = 1 + (self.rand_below(plen as u64) as i64);
                        self.push_val(self.src.get_int(ptid, idx));
                        return;
                    }
                } else if !self.src.is_nil(pool) {
                    self.push_val(pool);
                    return;
                }
            }
        }
        if len >= 3 {
            self.expand_atom(self.src.get_int(tid, 3), depth, nest_depth + 1);
        }
    }

    fn expand_int_directive(&mut self, tid: S::TableId) {
        let a = self.src.as_int(self.src.get_int(tid, 2)).unwrap_or(0);
        let b = self.src.as_int(self.src.get_int(tid, 3)).unwrap_or(0);
        let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
        let span = (i128::from(hi) - i128::from(lo)) as u128;
        let offset = if span >= u128::from(u64::MAX) {
            u128::from(next_splitmix_u64(self.seed))
        } else {
            u128::from(self.rand_below((span + 1) as u64))
        };
        let chosen = (i128::from(lo) + (offset as i128)) as i64;
        push_decimal_i64(chosen, self.out);
    }

    fn expand_fuzz_int_range(&mut self, tid: S::TableId) {
        let a = self.src.as_int(self.src.get_int(tid, 2)).unwrap_or(0);
        let b = self.src.as_int(self.src.get_int(tid, 3)).unwrap_or(0);
        let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
        let mode = self.rand_below(8);
        let chosen = match mode {
            0 => lo.saturating_sub(1),
            1 => hi.saturating_add(1),
            2 => BOUNDARY_INTEGERS[self.rand_below(BOUNDARY_INTEGERS.len() as u64) as usize],
            3 => {
                if self.rand_below(2) == 0 {
                    lo
                } else {
                    hi
                }
            }
            _ => {
                self.expand_int_directive(tid);
                return;
            }
        };
        push_decimal_i64(chosen, self.out);
    }

    fn expand_rep_directive(&mut self, tid: S::TableId, depth: usize, nest_depth: usize) {
        if nest_depth >= MAX_GRAMMAR_NEST_DEPTH {
            return;
        }
        let raw_lo = self.src.as_int(self.src.get_int(tid, 2)).unwrap_or(0).max(0) as usize;
        let raw_hi = self.src.as_int(self.src.get_int(tid, 3)).unwrap_or(0).max(0) as usize;
        let lo = raw_lo.min(MAX_GRAMMAR_REP);
        let hi = raw_hi.max(lo).min(MAX_GRAMMAR_REP);
        let count =
            if depth == 0 { lo } else { lo + self.rand_below((hi - lo + 1) as u64) as usize };
        let sep_val = self.src.get_int(tid, 4);
        let body = self.src.get_int(tid, 5);
        for k in 0..count {
            if self.steps_rem == 0 || self.out.len() >= MAX_GRAMMAR_OUTPUT_BYTES {
                break;
            }
            if k > 0 {
                self.push_val(sep_val);
            }
            self.expand_atom(body, depth.saturating_sub(1), nest_depth + 1);
        }
    }
}

fn ensure_grammar_ops_interned(arena: &mut GeneralHostArena) {
    if arena.grammar_scratch.ops_ready {
        return;
    }
    let dedup = arena.dedup_const_str_count;
    if arena.grammar_scratch.w_key_tag == 0 {
        if let Some(pos) = arena.strings[..dedup].iter().position(|s| s.as_slice() == KEY_WEIGHT) {
            arena.grammar_scratch.w_key_tag = make_tagged(KIND_STR, pos as u32);
        }
    }
    let ops =
        [OP_NT, OP_SEQ, OP_ONEOF, OP_ENV, OP_INT, OP_BOUNDARY_INT, OP_FUZZ_INT, OP_OPT, OP_REP];
    let mut all_in_dedup = arena.grammar_scratch.w_key_tag != 0;
    let mut tags = [u64::MAX; 9];
    for (i, kw) in ops.into_iter().enumerate() {
        if let Some(pos) = arena.strings[..dedup].iter().position(|s| s.as_slice() == kw) {
            tags[i] = make_tagged(KIND_STR, pos as u32);
        } else {
            all_in_dedup = false;
        }
    }
    if all_in_dedup {
        arena.grammar_scratch.op_tags = tags;
        arena.grammar_scratch.ops_ready = true;
    }
}

fn lookup_or_compile_const_grammar(
    arena: &mut GeneralHostArena,
    rules_tid: u32,
) -> Option<Arc<CompiledGrammar>> {
    if (rules_tid as usize) >= arena.const_tables_count
        || arena.is_hydrated_table_dirty(make_tagged(KIND_TABLE, rules_tid))
    {
        return None;
    }
    if let Some(existing) = arena.grammar_scratch.compiled_grammars.get(&rules_tid) {
        return existing.clone();
    }
    let compiled = compiled::try_compile_const_grammar(arena, rules_tid).map(Arc::new);
    if arena.grammar_scratch.compiled_grammars.len() >= 16 {
        arena.grammar_scratch.compiled_grammars.clear();
    }
    arena.grammar_scratch.compiled_grammars.insert(rules_tid, compiled.clone());
    compiled
}

pub(super) fn eval_grammar_expand(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    args: &[u64],
) -> u64 {
    let Some((KIND_TABLE, rules_tid)) = args.first().copied().and_then(decode_tag) else {
        return make_tagged(KIND_STR, 0);
    };
    let mut start_inl = [0u8; 64];
    let mut start_heap: Option<Vec<u8>> = None;
    let start_len = match args.get(1).copied() {
        None | Some(DYN_NIL) => 0,
        Some(v) => {
            if let Some(b) = arena.get_bytes(v) {
                if b.len() <= 64 {
                    start_inl[..b.len()].copy_from_slice(b);
                } else {
                    start_heap = Some(b.to_vec());
                }
                b.len()
            } else {
                let fb = format_dyn_val_bytes(arena, v);
                let l = fb.len();
                start_heap = Some(fb);
                l
            }
        }
    };
    if start_len == 0 {
        return make_tagged(KIND_STR, 0);
    }
    let start_slice = match start_heap.as_deref() {
        Some(heap) => heap,
        None => &start_inl[..start_len],
    };
    let max_depth = args
        .get(2)
        .and_then(|&v| coerce_to_int(arena, v))
        .map_or(DEFAULT_GRAMMAR_DEPTH, |d| d.max(0) as usize)
        .min(MAX_GRAMMAR_DEPTH);
    let env_tid = args
        .get(3)
        .copied()
        .and_then(decode_tag)
        .and_then(|(k, tid)| (k == KIND_TABLE).then_some(tid));
    ensure_grammar_ops_interned(arena);
    let mut out_buf = core::mem::take(&mut arena.grammar_scratch.expand_out);
    if let Some(cg) = lookup_or_compile_const_grammar(arena, rules_tid) {
        compiled::expand_compiled_grammar_into(
            &cg,
            arena,
            compiled::CompiledExpandCall {
                start_arg: args.get(1).copied(),
                start_slice,
                max_depth,
                env_tid,
            },
            &mut ctx.seed,
            &mut out_buf,
        );
    } else {
        expand_grammar_into(
            arena,
            rules_tid,
            start_slice,
            max_depth,
            env_tid,
            &mut ctx.seed,
            &mut out_buf,
        );
    }
    let res = arena.alloc_bytes(&out_buf);
    if out_buf.capacity() > MAX_GRAMMAR_OUTPUT_BYTES {
        out_buf.clear();
        out_buf.shrink_to(4096);
    } else {
        out_buf.clear();
    }
    arena.grammar_scratch.expand_out = out_buf;
    res
}
