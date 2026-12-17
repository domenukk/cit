//! Sound proof cache for discharged SMT obligations (M3.4).
//!
//! Caches the verdict of a *self-contained* SMT-LIB2 obligation so an identical
//! obligation is not re-sent to Z3. Soundness rests on two properties:
//!
//! * **The key is the obligation.** The cache key is a Blake3 digest over the
//!   full SMT-LIB2 query text *plus* the compilation context that could change how
//!   that text is interpreted. A `crate::smt::check_smtlib2` call
//!   is a pure function of its query string, so a cache HIT returns exactly the
//!   verdict Z3 would have produced — never a stale or unrelated one.
//! * **Context is folded into the key.** [`OPS_SEMANTICS_VERSION`] (the digest of
//!   the entire `ops/*.ops` semantics surface), the target arch/OS, the pointer
//!   width, the `smt` feature flag, and the active codegen-flags configuration are
//!   all mixed in. If any op's SMT model changes, the build targets a different
//!   arch/width, or the codegen configuration differs, the key changes and old
//!   entries can never be reused. This is the "encoding can't silently drift"
//!   guard (C4 item E): a `.ops` edit — or a codegen-flags change — invalidates
//!   every cached proof.
//!
//! Unlike the previous static-whitelist cache, this one is **empty at
//! construction**: no obligation is "pre-proven". Every `ProvenUnsat` entry is put
//! there by the verifier after a real Z3 discharge (or a prior identical one).

use blake3::Hasher;
use parking_lot::RwLock;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use crate::jit::backend::alloc::{AllocParams, Placement};
use crate::jit::ir::ops::OPS_SEMANTICS_VERSION;

/// Domain-separation tag so a proof-cache digest can never collide with any other
/// Blake3 use in the crate.
const DOMAIN: &[u8] = b"boajit::proof_cache::v1";

/// Sub-tag + schema version for the codegen-flags contribution to the key (C4
/// item E). Bump the version when the codegen-flags SCHEMA changes (M4/M5 add SLH
/// / index-masking mode / constant blinding) so proofs discharged under the old
/// schema can never be reused.
const CODEGEN_FLAGS_TAG: &[u8] = b"boajit::proof_cache::codegen-flags::v1";

/// Hard upper bound on resident proof-cache entries to prevent unbounded memory growth
/// and continuous `generation` thrashing under adversarial unique obligations.
pub const MAX_PROOF_CACHE_ENTRIES: usize = 16_384;

/// A 256-bit content address of an SMT obligation *in a compilation context*.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ProofKey([u8; 32]);

/// The cached verdict of an obligation. Mirrors the trichotomy of
/// `crate::smt::SmtResult` but is defined here so the cache does not depend on
/// the `smt` feature (the cache compiles in every configuration).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CachedVerdict {
    /// Z3 proved the obligation unsatisfiable: the optimization is authorized.
    ProvenUnsat,
    /// Z3 found a model (obligation satisfiable): the optimization is withheld.
    Sat,
    /// Z3 could not decide (or a parse/creation error): withheld, fail-closed.
    Unknown,
}

/// Thread-safe cache mapping an obligation's [`ProofKey`] to its [`CachedVerdict`].
pub struct ProofCache {
    cache: RwLock<HashMap<ProofKey, CachedVerdict>>,
    entry_count: AtomicUsize,
    generation: AtomicU64,
}

impl Default for ProofCache {
    fn default() -> Self {
        Self::new()
    }
}

impl ProofCache {
    /// Creates an empty `ProofCache`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            cache: RwLock::new(HashMap::new()),
            entry_count: AtomicUsize::new(0),
            generation: AtomicU64::new(0),
        }
    }

    /// Computes the [`ProofKey`] for `query` in the current compilation context,
    /// using the M3 active codegen configuration ([`AllocParams::default`] — no
    /// codegen). See `ProofCache::key_with_codegen` for the full contract.
    #[must_use]
    pub fn key(query: &str) -> ProofKey {
        Self::key_with_codegen(query, &AllocParams::default())
    }

    /// Computes the [`ProofKey`] for `query` against an EXPLICIT codegen
    /// configuration.
    ///
    /// The digest binds, in order: the domain tag, [`OPS_SEMANTICS_VERSION`], the
    /// target arch and OS, the pointer width, whether the `smt` feature is on, the
    /// active codegen-flags configuration, and the full query bytes. Any change to
    /// these produces a different key, so a cached verdict is only ever reused for a
    /// byte-identical obligation built against an identical op-semantics surface,
    /// target, AND codegen configuration (C4 item E). Binding the codegen flags
    /// future-proofs the cache for obligation classes whose truth depends on codegen
    /// (M4/M5); the M3 no-overflow obligation is codegen-independent, so this only
    /// ADDS entropy and can never cause an unsound reuse.
    #[must_use]
    pub(crate) fn key_with_codegen(query: &str, codegen: &AllocParams) -> ProofKey {
        let mut hasher = Hasher::new();
        hasher.update(DOMAIN);
        hasher.update(&OPS_SEMANTICS_VERSION.to_le_bytes());
        // Target context. `std::env::consts` is resolved for the *build* target,
        // so a cross build (e.g. the aarch64 lane) keys distinctly from the host.
        hasher.update(std::env::consts::ARCH.as_bytes());
        hasher.update(b"\x1f");
        hasher.update(std::env::consts::OS.as_bytes());
        hasher.update(b"\x1f");
        hasher.update(&(usize::BITS).to_le_bytes());
        hasher.update(&[u8::from(cfg!(feature = "smt"))]);
        // Active codegen configuration (C4 item E): a proof discharged under one
        // codegen setup must never validate a compilation emitted under another.
        hasher.update(b"\x1f");
        fold_codegen_flags(&mut hasher, codegen);
        // Record separator, then the obligation text itself.
        hasher.update(b"\x1e");
        hasher.update(query.as_bytes());
        let digest = hasher.finalize();
        ProofKey(*digest.as_bytes())
    }

    /// Returns the cached verdict for `key`, if any.
    #[must_use]
    pub fn get(&self, key: &ProofKey) -> Option<CachedVerdict> {
        self.cache.read().get(key).copied()
    }

    /// Records `verdict` for `key`. Idempotent: re-inserting the same verdict is a
    /// no-op; the verdict for a given key is a pure function of the obligation, so
    /// a concurrent writer can only ever store the same value.
    ///
    /// Recording a NEW `ProvenUnsat` (one not already present for `key`) advances the
    /// [`generation`](Self::generation) with `Release` ordering, publishing the newly-
    /// authorized elision to any thread that later `Acquire`-loads the generation. The
    /// map mutation happens-before the generation bump (both under the write lock), so a
    /// reader that observes the new generation is guaranteed to also observe the verdict.
    pub fn insert(&self, key: ProofKey, verdict: CachedVerdict) {
        let mut map = self.cache.write();
        if !map.contains_key(&key) && map.len() >= MAX_PROOF_CACHE_ENTRIES {
            return;
        }
        let prev = map.insert(key, verdict);
        if prev.is_none() {
            self.entry_count.fetch_add(1, Ordering::Release);
        }
        if verdict == CachedVerdict::ProvenUnsat && prev != Some(CachedVerdict::ProvenUnsat) {
            self.generation.fetch_add(1, Ordering::Release);
        }
    }

    /// The current proof-cache generation (see [`generation`](Self::generation)). Loaded
    /// with `Acquire` so a caller that observes generation N also observes every verdict
    /// recorded before the bump to N.
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    /// Number of cached obligations (lock-free atomic read).
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.entry_count.load(Ordering::Acquire)
    }

    /// Whether the cache holds no obligations (lock-free atomic read).
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entry_count.load(Ordering::Acquire) == 0
    }
}

/// Folds a stable, order-fixed encoding of the ACTIVE codegen configuration into
/// `hasher`. Sourced from the [`AllocParams`] hardening-knob seam (SLH / blinding /
/// sandbox placement flags) so a proof discharged under one codegen configuration
/// can never validate a compilation emitted under a different one. The `placement`
/// match is exhaustive so adding a new [`Placement`] variant forces this encoding
/// to be revisited.
fn fold_codegen_flags(hasher: &mut Hasher, codegen: &AllocParams) {
    hasher.update(CODEGEN_FLAGS_TAG);
    hasher.update(&[u8::from(codegen.guard_pages)]);
    let placement_tag: u8 = match codegen.placement {
        Placement::Anywhere => 0,
        Placement::WithinSandbox => 1,
    };
    hasher.update(&[placement_tag]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_cache_is_empty_no_prepopulated_proofs() {
        let cache = ProofCache::new();
        assert!(cache.is_empty(), "a fresh proof cache must prove nothing");
    }

    #[test]
    fn identical_query_hashes_equal_distinct_query_differs() {
        let a = ProofCache::key("(assert false)(check-sat)");
        let b = ProofCache::key("(assert false)(check-sat)");
        let c = ProofCache::key("(assert true)(check-sat)");
        assert_eq!(a, b, "identical obligations must key identically");
        assert_ne!(a, c, "distinct obligations must key distinctly");
    }

    #[test]
    fn roundtrip_insert_get() {
        let cache = ProofCache::new();
        let key = ProofCache::key("(check-sat)");
        assert_eq!(cache.get(&key), None);
        cache.insert(key, CachedVerdict::ProvenUnsat);
        assert_eq!(cache.get(&key), Some(CachedVerdict::ProvenUnsat));
        assert_eq!(cache.len(), 1);
    }

    /// The active codegen configuration is BOUND into the key (C4 item E): the
    /// public `key` equals the default-codegen key, and a DIFFERENT codegen
    /// configuration keys the SAME obligation distinctly. Non-vacuous — it fails if
    /// `fold_codegen_flags` is ever removed from the derivation.
    #[test]
    fn codegen_flags_are_bound_into_the_key() {
        const Q: &str = "(assert false)(check-sat)";
        // `key` uses the M3 active codegen configuration (all defaults).
        assert_eq!(
            ProofCache::key(Q),
            ProofCache::key_with_codegen(Q, &AllocParams::default()),
            "public key must equal the default-codegen-flags key"
        );
        // A hardened (non-default) codegen configuration must key distinctly, so a
        // proof can never cross codegen configurations.
        let hardened = AllocParams::with_options(true, Placement::WithinSandbox);
        assert_ne!(
            ProofCache::key_with_codegen(Q, &hardened),
            ProofCache::key(Q),
            "distinct codegen flags must key distinctly"
        );
        // Deterministic for identical codegen flags.
        assert_eq!(
            ProofCache::key_with_codegen(Q, &hardened),
            ProofCache::key_with_codegen(Q, &hardened),
            "identical codegen flags must key identically"
        );
    }
}
