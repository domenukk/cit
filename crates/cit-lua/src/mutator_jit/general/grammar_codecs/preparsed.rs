//! Pre-parsed lexical token & unique-identifier cache (`PreParsedInput`) plus zero-table
//! native `cit.remap_idents` / `luafl.remap_idents` arena and reference evaluators.

use std::cell::{Cell, RefCell};
use std::sync::Arc;

use rustc_hash::{FxHashMap, FxHashSet};

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
use super::super::runtime::ctx_and_arena_fast;
use super::super::runtime::format_dyn_val_bytes;
use super::super::runtime_builtins::next_splitmix_u64;
use super::super::stream_codecs::fnv1a_64_bytes;
use super::super::{
    decode_tag, is_truthy, make_tagged, GeneralHostArena, DYN_NIL, KIND_STR, KIND_TABLE,
};
use super::lex_impl::{lex_source_tokens_into, resolve_str_arg_sid, IDENT_START_LUT};
use super::{LexToken, LexTokenKind, MAX_LEX_TOKENS};
use crate::jit::mutator_jit::JitMutatorContext;

const PREPARSED_TLS_SLOTS: usize = 16;
const MIN_TLS_CACHE_INPUT_BYTES: usize = 64;
const MAX_PREPARSED_UNIQUE_IDENTS: usize = 512;
const REMAP_LEX_CAP: usize = 512;
const MAX_REMAP_OUTPUT_BYTES: usize = 262_144;

/// Immutable pre-parsed token stream and unique identifier span index for a corpus seed or input buffer.
#[derive(Debug, Clone)]
pub struct PreParsedInput {
    src_fnv1a: u64,
    src_len: usize,
    head_word: u64,
    tail_word: u64,
    line_comment: Box<[u8]>,
    tokens: Box<[LexToken]>,
    ident_spans: Box<[(u32, u32)]>,
    exhausted_all_idents: bool,
}

#[inline]
fn sample_edge_words(bytes: &[u8]) -> (u64, u64) {
    if bytes.len() >= 8 {
        let mut h = [0u8; 8];
        let mut t = [0u8; 8];
        h.copy_from_slice(&bytes[..8]);
        t.copy_from_slice(&bytes[bytes.len() - 8..]);
        (u64::from_le_bytes(h), u64::from_le_bytes(t))
    } else if !bytes.is_empty() {
        let mut h = [0u8; 8];
        h[..bytes.len()].copy_from_slice(bytes);
        let w = u64::from_le_bytes(h);
        (w, w.rotate_left(17))
    } else {
        (0, 0)
    }
}

impl PreParsedInput {
    /// Return the 64-bit FNV-1a digest of the source bytes.
    #[inline]
    #[must_use]
    pub const fn src_fnv1a(&self) -> u64 {
        self.src_fnv1a
    }

    /// Return the byte length of the source buffer when pre-parsed.
    #[inline]
    #[must_use]
    pub const fn src_len(&self) -> usize {
        self.src_len
    }

    /// Return the line-comment delimiter used during pre-parsing.
    #[inline]
    #[must_use]
    pub fn line_comment(&self) -> &[u8] {
        &self.line_comment
    }

    /// Return the pre-parsed lexical tokens (up to [`MAX_LEX_TOKENS`]).
    #[inline]
    #[must_use]
    pub fn tokens(&self) -> &[LexToken] {
        &self.tokens
    }

    /// Return the pre-extracted unique identifier `(start, end)` byte spans.
    #[inline]
    #[must_use]
    pub fn ident_spans(&self) -> &[(u32, u32)] {
        &self.ident_spans
    }

    /// Return `true` if `self` matches `(src, line_comment)` via fast length + edge-word + FNV-1a verification.
    #[inline]
    #[must_use]
    pub fn matches_input(&self, src: &[u8], line_comment: &[u8]) -> bool {
        if self.src_len != src.len() || self.line_comment.as_ref() != line_comment {
            return false;
        }
        let (hw, tw) = sample_edge_words(src);
        self.head_word == hw
            && self.tail_word == tw
            && self.src_fnv1a == (fnv1a_64_bytes(src) as u64)
    }

    /// Return `true` if `self` captured 100% of unique identifiers in `src` (safe for any `min_len`).
    #[inline]
    #[must_use]
    pub const fn exhausted_all_idents(&self) -> bool {
        self.exhausted_all_idents
    }
}

/// Pre-parse `src` once into a reusable [`PreParsedInput`] covering both `cit.lex` and `cit.extract_idents`.
#[must_use]
pub fn preparse_source_input(src: &[u8], line_comment: &[u8]) -> PreParsedInput {
    let mut toks = Vec::new();
    lex_source_tokens_into(src, line_comment, MAX_LEX_TOKENS, &mut toks);

    let mut seen: FxHashSet<&[u8]> = FxHashSet::with_capacity_and_hasher(64, Default::default());
    let mut ident_spans: Vec<(u32, u32)> = Vec::with_capacity(64);
    let mut exhausted = toks.len() < MAX_LEX_TOKENS;

    for tok in &toks {
        if tok.kind == LexTokenKind::Ident && tok.end > tok.start && tok.end <= u32::MAX as usize {
            let slice = &src[tok.start..tok.end];
            if seen.insert(slice) {
                if ident_spans.len() >= MAX_PREPARSED_UNIQUE_IDENTS {
                    exhausted = false;
                    break;
                }
                ident_spans.push((tok.start as u32, tok.end as u32));
            }
        }
    }

    let (head_word, tail_word) = sample_edge_words(src);
    PreParsedInput {
        src_fnv1a: fnv1a_64_bytes(src) as u64,
        src_len: src.len(),
        head_word,
        tail_word,
        line_comment: line_comment.into(),
        tokens: toks.into_boxed_slice(),
        ident_spans: ident_spans.into_boxed_slice(),
        exhausted_all_idents: exhausted,
    }
}

/// Shared per-testcase cache slot populated lazily on first `cit.lex` / `cit.extract_idents` /
/// `cit.remap_idents` call and retained across stage iterations and epochs on the corpus seed.
pub type SeedPreParsedSlot = parking_lot::Mutex<Option<Arc<PreParsedInput>>>;

thread_local! {
    static ACTIVE_PREPARSED_PTR: Cell<*const PreParsedInput> = const { Cell::new(core::ptr::null()) };
    static ACTIVE_SEED_SLOT_PTR: Cell<*const SeedPreParsedSlot> = const { Cell::new(core::ptr::null()) };
    static TLS_PREPARSED_RING: RefCell<[Option<Arc<PreParsedInput>>; PREPARSED_TLS_SLOTS]> =
        const { RefCell::new([const { None }; PREPARSED_TLS_SLOTS]) };
}

struct ActivePreparsedResetGuard {
    prev: *const PreParsedInput,
}

impl Drop for ActivePreparsedResetGuard {
    fn drop(&mut self) {
        ACTIVE_PREPARSED_PTR.with(|c| c.set(self.prev));
    }
}

struct ActiveSeedSlotResetGuard {
    prev: *const SeedPreParsedSlot,
}

impl Drop for ActiveSeedSlotResetGuard {
    fn drop(&mut self) {
        ACTIVE_SEED_SLOT_PTR.with(|c| c.set(self.prev));
    }
}

/// Bind a corpus seed's persistent [`SeedPreParsedSlot`] onto the current thread for the duration of `f`.
pub fn with_seed_preparsed_slot_scope<R>(slot: &SeedPreParsedSlot, f: impl FnOnce() -> R) -> R {
    let ptr: *const SeedPreParsedSlot = core::ptr::from_ref(slot);
    let prev = ACTIVE_SEED_SLOT_PTR.with(|c| {
        let old = c.get();
        c.set(ptr);
        old
    });
    let guard = ActiveSeedSlotResetGuard { prev };
    let out = f();
    core::hint::black_box(&guard);
    out
}

/// Scope a pre-parsed corpus seed [`PreParsedInput`] onto the current thread so `cit.lex`,
/// `cit.extract_idents`, and `cit.remap_idents` skip re-lexing unchanged seed bytes in $O(1)$.
pub fn with_preparsed_input_scope<R>(preparsed: &Arc<PreParsedInput>, f: impl FnOnce() -> R) -> R {
    let ptr: *const PreParsedInput = Arc::as_ptr(preparsed);
    let prev = ACTIVE_PREPARSED_PTR.with(|c| {
        let old = c.get();
        c.set(ptr);
        old
    });
    let guard = ActivePreparsedResetGuard { prev };
    let out = f();
    core::hint::black_box(&guard);
    out
}

/// Look up or populate a cached [`Arc<PreParsedInput>`] in the thread-local ring for `(src, line_comment)`.
pub(crate) fn get_or_preparse_cached(
    src: &[u8],
    line_comment: &[u8],
) -> Option<Arc<PreParsedInput>> {
    if src.len() < MIN_TLS_CACHE_INPUT_BYTES {
        return None;
    }
    let fnv = fnv1a_64_bytes(src) as u64;
    let (hw, tw) = sample_edge_words(src);
    let slot =
        ((fnv ^ (fnv >> 19) ^ (line_comment.len() as u64)) as usize) & (PREPARSED_TLS_SLOTS - 1);
    let hit = TLS_PREPARSED_RING.with(|cell| {
        let Ok(guard) = cell.try_borrow() else {
            return None;
        };
        guard[slot].as_ref().and_then(|cand| {
            (cand.src_fnv1a == fnv
                && cand.src_len == src.len()
                && cand.head_word == hw
                && cand.tail_word == tw
                && cand.line_comment.as_ref() == line_comment)
                .then(|| Arc::clone(cand))
        })
    });
    if hit.is_some() {
        return hit;
    }
    let built = Arc::new(preparse_source_input(src, line_comment));
    TLS_PREPARSED_RING.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            guard[slot] = Some(Arc::clone(&built));
        }
    });
    Some(built)
}

/// Borrow a pre-parsed [`PreParsedInput`] if matched by `ACTIVE_PREPARSED_PTR` or `TLS_PREPARSED_RING`,
/// populating the TLS ring automatically on inputs `>= 64` bytes.
pub(super) fn with_cached_preparsed<R>(
    src: &[u8],
    line_comment: &[u8],
    f: impl FnOnce(&PreParsedInput) -> R,
) -> Option<R> {
    let scoped_ptr = ACTIVE_PREPARSED_PTR.with(|c| {
        let ptr = c.get();
        if ptr.is_null() {
            return None;
        }
        // SAFETY: `ptr` is valid on this thread stack while `ActivePreparsedResetGuard` is live.
        let pre = unsafe { &*ptr };
        let (hw, tw) = sample_edge_words(src);
        (pre.src_len == src.len()
            && pre.head_word == hw
            && pre.tail_word == tw
            && pre.line_comment.as_ref() == line_comment
            && pre.src_fnv1a == (fnv1a_64_bytes(src) as u64))
            .then_some(ptr)
    });
    if let Some(ptr) = scoped_ptr {
        // SAFETY: Same thread stack scope as checked above.
        return Some(f(unsafe { &*ptr }));
    }
    let slot_hit: Option<Arc<PreParsedInput>> = ACTIVE_SEED_SLOT_PTR.with(|c| {
        let sptr = c.get();
        if sptr.is_null() || src.is_empty() {
            return None;
        }
        // SAFETY: `sptr` is scoped on the current thread stack by `ActiveSeedSlotResetGuard`.
        let slot = unsafe { &*sptr };
        let mut guard = slot.lock();
        if let Some(ref existing) = *guard {
            if existing.matches_input(src, line_comment) {
                return Some(Arc::clone(existing));
            }
            return None;
        }
        let built = Arc::new(preparse_source_input(src, line_comment));
        *guard = Some(Arc::clone(&built));
        Some(built)
    });
    if let Some(arc) = slot_hit {
        return Some(f(&arc));
    }
    let arc = get_or_preparse_cached(src, line_comment)?;
    Some(f(&arc))
}

/// Deterministic single-pass identifier remapper shared by `cit-lua` and external Lua VMs.
///
/// Replaces standalone `Ident` tokens (up to 512 tokens, skipping `.prop`, `:method`, `label:`,
/// string literals, comments, and `skip_set`) consistently using `targets` and SplitMix64 `seed`.
pub fn remap_source_idents(
    src: &[u8],
    skip_set: &FxHashSet<Vec<u8>>,
    targets: &[Vec<u8>],
    line_comment: &[u8],
    seed: &mut u64,
) -> Vec<u8> {
    if src.is_empty() || targets.is_empty() {
        return src.to_vec();
    }
    let mut local_toks = Vec::new();
    let mut out = Vec::new();
    let changed = with_cached_preparsed(src, line_comment, |pre| {
        let take = pre.tokens().len().min(REMAP_LEX_CAP);
        remap_with_tokens(src, &pre.tokens()[..take], skip_set, targets, seed, &mut out)
    })
    .unwrap_or_else(|| {
        lex_source_tokens_into(src, line_comment, REMAP_LEX_CAP, &mut local_toks);
        remap_with_tokens(src, &local_toks, skip_set, targets, seed, &mut out)
    });
    if changed {
        out
    } else {
        src.to_vec()
    }
}

fn remap_with_tokens<'a>(
    src: &'a [u8],
    tokens: &[LexToken],
    skip_set: &FxHashSet<Vec<u8>>,
    targets: &[Vec<u8>],
    seed: &mut u64,
    out: &mut Vec<u8>,
) -> bool {
    out.clear();
    let mut assigned: FxHashMap<&'a [u8], usize> = FxHashMap::default();
    let mut cur = 0usize;
    let tlen = targets.len() as u64;
    for tok in tokens {
        if tok.kind != LexTokenKind::Ident || tok.start >= tok.end || tok.end > src.len() {
            continue;
        }
        let prev = if tok.start > 0 { src[tok.start - 1] } else { 0 };
        let next = src.get(tok.end).copied().unwrap_or(0);
        if prev == b'.' || prev == b':' || next == b':' {
            continue;
        }
        let ident = &src[tok.start..tok.end];
        if !IDENT_START_LUT[ident[0] as usize] || skip_set.contains(ident) {
            continue;
        }
        let rep_idx = *assigned.entry(ident).or_insert_with(|| {
            if tlen <= 1 {
                0
            } else {
                (next_splitmix_u64(seed) % tlen) as usize
            }
        });
        if out.is_empty() {
            out.reserve(src.len().saturating_add(32).min(MAX_REMAP_OUTPUT_BYTES));
        }
        if tok.start > cur {
            let gap = &src[cur..tok.start];
            let avail = MAX_REMAP_OUTPUT_BYTES.saturating_sub(out.len());
            out.extend_from_slice(&gap[..gap.len().min(avail)]);
        }
        let rep = targets[rep_idx].as_slice();
        let rep_bytes = if rep.is_empty() { ident } else { rep };
        let avail = MAX_REMAP_OUTPUT_BYTES.saturating_sub(out.len());
        out.extend_from_slice(&rep_bytes[..rep_bytes.len().min(avail)]);
        cur = tok.end;
    }
    if cur == 0 {
        return false;
    }
    if cur < src.len() {
        let tail = &src[cur..];
        let avail = MAX_REMAP_OUTPUT_BYTES.saturating_sub(out.len());
        out.extend_from_slice(&tail[..tail.len().min(avail)]);
    }
    true
}

fn collect_skip_set_from_arena(
    arena: &GeneralHostArena,
    skip_val: u64,
    out: &mut FxHashSet<Vec<u8>>,
) {
    out.clear();
    let Some((KIND_TABLE, stid)) = decode_tag(skip_val) else {
        return;
    };
    let Some(tbl) = arena.tables.get(stid as usize) else {
        return;
    };
    let blen = arena.table_dense_len(stid) as usize;
    if blen > 0 {
        for i in 1..=blen.min(512) {
            let v = arena.table_get_int_key(stid, i as i64);
            if let Some(b) = arena.get_bytes(v) {
                out.insert(b.to_vec());
            }
        }
    } else {
        for entry in tbl.map.iter().take(512) {
            if is_truthy(entry.val) {
                if let Some((KIND_STR, ksid)) = decode_tag(entry.key) {
                    if let Some(b) = arena.strings.get(ksid as usize) {
                        out.insert(b.clone());
                    }
                }
            }
        }
    }
}

pub(super) fn eval_remap_idents(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    args: &[u64],
) -> u64 {
    let Some(src_val) = args.first().copied() else {
        return make_tagged(KIND_STR, 0);
    };
    let Some((KIND_STR, src_sid)) = decode_tag(src_val) else {
        return src_val;
    };
    if (src_sid as usize) >= arena.strings_len || arena.str_bytes(src_sid).is_empty() {
        return src_val;
    }
    let Some((KIND_TABLE, targets_tid)) = args.get(2).copied().and_then(decode_tag) else {
        return src_val;
    };
    let t_border = arena.table_border_len(targets_tid);
    if t_border <= 0 {
        return src_val;
    }

    let mut targets: Vec<Vec<u8>> = Vec::with_capacity((t_border as usize).min(256));
    for idx in 1..=(t_border as usize).min(256) {
        let tv = arena.table_get_int_key(targets_tid, idx as i64);
        if tv == DYN_NIL {
            targets.push(Vec::new());
        } else if let Some(b) = arena.get_bytes(tv) {
            targets.push(b.to_vec());
        } else {
            targets.push(format_dyn_val_bytes(arena, tv));
        }
    }

    let mut skip_set: FxHashSet<Vec<u8>> = FxHashSet::default();
    if let Some(&skip_arg) = args.get(1) {
        collect_skip_set_from_arena(arena, skip_arg, &mut skip_set);
    }
    let comment_sid = resolve_str_arg_sid(arena, args.get(3).copied()).unwrap_or(0);

    let mut out_buf = core::mem::take(&mut arena.grammar_scratch.expand_out);
    let mut scratch_toks = core::mem::take(&mut arena.grammar_scratch.tokens);
    let changed = {
        let src_b = arena.str_bytes(src_sid);
        let cmt_b = arena.str_bytes(comment_sid);
        with_cached_preparsed(src_b, cmt_b, |pre| {
            let take = pre.tokens().len().min(REMAP_LEX_CAP);
            remap_with_tokens(
                src_b,
                &pre.tokens()[..take],
                &skip_set,
                &targets,
                &mut ctx.seed,
                &mut out_buf,
            )
        })
        .unwrap_or_else(|| {
            lex_source_tokens_into(src_b, cmt_b, REMAP_LEX_CAP, &mut scratch_toks);
            remap_with_tokens(
                src_b,
                &scratch_toks,
                &skip_set,
                &targets,
                &mut ctx.seed,
                &mut out_buf,
            )
        })
    };
    scratch_toks.clear();
    arena.grammar_scratch.tokens = scratch_toks;
    let res = if changed { arena.alloc_bytes(&out_buf) } else { src_val };
    if out_buf.capacity() > super::MAX_GRAMMAR_OUTPUT_BYTES {
        out_buf.clear();
        out_buf.shrink_to(4096);
    } else {
        out_buf.clear();
    }
    arena.grammar_scratch.expand_out = out_buf;
    res
}

/// Direct leaf helper for `cit.remap_idents(src, skip_tbl, targets_tbl [, comment])`.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) extern "C" fn jit_gen_remap_idents_fast(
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
    let out = eval_remap_idents(ctx, arena, &[a0, a1, a2, a3]);
    ctx.strings_ptr = arena.str_descs.as_ptr();
    ctx.strings_len = arena.strings_len;
    ctx.check_arena_oom(arena);
    out
}
