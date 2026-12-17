//! Sharded singleflight compile cache for Lua 5.4 and JavaScript mutators, backed by
//! `cit::CompileCache` (16-shard L2 with second-chance clock eviction) and
//! `cit::DirectMappedCache` (lock-free 16-slot thread-local L1).

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

#[cfg(not(feature = "jit"))]
use crate::portable_compat::cache::{CacheStats, CompileCache, DirectMappedCache};
#[cfg(feature = "jit")]
use cit::{CacheStats, CompileCache, DirectMappedCache};
use parking_lot::Mutex;

use super::{CompiledJitMutator, JitMutatorError};
use crate::lua::{JitTier, LuaCompileProfile};

/// Number of independent L2 cache shards (`16`).
pub const NUM_SHARDS: usize = 16;
/// Maximum cached mutator templates per shard (`16`, i.e. `256` across all shards).
pub const MAX_ENTRIES_PER_SHARD: usize = 16;
/// Maximum resident byte footprint (code + constants + tables + source) per shard (`4 MiB`, `64 MiB` total).
pub const MAX_BYTES_PER_SHARD: usize = 4 * 1024 * 1024;
/// Maximum cached Tier-B sub-functions per shard (`32`, i.e. `512` across all 16 shards).
pub const SUB_FUNC_MAX_ENTRIES_PER_SHARD: usize = 32;
/// Maximum resident byte footprint (code + IR) for Tier-B sub-functions per shard (`1 MiB`, `16 MiB` total).
pub const SUB_FUNC_MAX_BYTES_PER_SHARD: usize = 1024 * 1024;

/// All-zero schema digest used when compiling without custom [`crate::lua::LuaHostRegistry`] bindings.
pub(crate) const EMPTY_HOST_SCHEMA_DIGEST: [u8; 32] = [0u8; 32];

const L1_TLS_SLOTS: usize = 16;
const L1_HIT_STRIPES: usize = 16;
const FNV_GOLDEN_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_MIX_A: u64 = 0xBF58_476D_1CE4_E5B9;
const RETRY_EXHAUSTED_MSG: &str = "singleflight compile closure already consumed";

#[repr(align(64))]
struct AlignedHitCounter(AtomicU64);

/// Compilation mode discriminant included in [`MutatorCacheKey`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum MutatorCompileKind {
    /// Automatic 2-tier Lua 5.4 (`TierAUnboxed` falling through to `TierBGeneral`).
    LuaAuto = 0,
    /// Strict Tier-A Lua 5.4 (`compile_lua_tier_a_only`).
    LuaTierAOnly = 1,
    /// Strict Tier-B Lua 5.4 (`compile_lua_tier_b_only`).
    LuaTierBOnly = 2,
    /// Tier-B Lua 5.4 with 1-based byte-table marshaling (`compile_lua_byte_table`).
    LuaByteTable = 3,
    /// JavaScript mutator (`compile_js_mutator`).
    JsMutator = 4,
    /// Tier-B Lua 5.4 compiled against a [`crate::lua::LuaHostRegistry`] signature schema.
    LuaWithHost = 5,
}

/// Collision-free structural, schema, and source key for the mutator compile cache.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MutatorCacheKey {
    kind: MutatorCompileKind,
    schema_digest: [u8; 32],
    digest: [u8; 32],
    source: Arc<str>,
}

#[inline]
fn digest_prefix_u64(digest: &[u8; 32]) -> u64 {
    u64::from_le_bytes([
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
    ])
}

#[inline]
fn compute_cache_digest(
    kind: MutatorCompileKind,
    schema_digest: &[u8; 32],
    source: &str,
) -> ([u8; 32], u64) {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&[kind as u8]);
    if *schema_digest != EMPTY_HOST_SCHEMA_DIGEST {
        hasher.update(schema_digest);
    }
    hasher.update(source.as_bytes());
    let digest = *hasher.finalize().as_bytes();
    let hash64 = digest_prefix_u64(&digest);
    (digest, hash64)
}

impl MutatorCacheKey {
    /// Construct a cache key for `kind` and expanded `source`.
    #[must_use]
    pub fn new(kind: MutatorCompileKind, source: &str) -> Self {
        Self::with_schema(kind, EMPTY_HOST_SCHEMA_DIGEST, source)
    }

    /// Construct a cache key for `kind`, host `schema_digest`, and expanded `source`.
    #[must_use]
    pub(crate) fn with_schema(
        kind: MutatorCompileKind,
        schema_digest: [u8; 32],
        source: &str,
    ) -> Self {
        let (digest, _) = compute_cache_digest(kind, &schema_digest, source);
        Self { kind, schema_digest, digest, source: Arc::from(source) }
    }

    /// Return the shard index in `0..NUM_SHARDS` selected for this key.
    #[inline]
    #[must_use]
    pub fn shard(&self) -> usize {
        let h = digest_prefix_u64(&self.digest);
        let mixed = h ^ (h >> 32) ^ (h >> 16);
        (mixed as usize) & (NUM_SHARDS - 1)
    }
}

impl std::hash::Hash for MutatorCacheKey {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write(&self.digest[..8]);
    }
}

/// Cached immutable mutator template and its original compile profile.
#[derive(Debug)]
pub struct CachedMutatorEntry {
    /// Shared compiled mutator template cloned into fresh instances on cache hits.
    pub template: CompiledJitMutator,
    /// Cold compilation latency breakdown recorded when this template was built.
    pub profile: LuaCompileProfile,
    source: Arc<str>,
}

impl CachedMutatorEntry {
    #[must_use]
    pub(crate) fn footprint_bytes(&self) -> usize {
        self.template.footprint_bytes().saturating_add(self.source.len().saturating_mul(2))
    }
}

#[derive(Debug)]
struct L1CacheKey {
    kind: MutatorCompileKind,
    no_require: bool,
    schema_digest: Option<Box<[u8; 32]>>,
    source: Arc<str>,
}

type L2CompileCache = CompileCache<MutatorCacheKey, Arc<CachedMutatorEntry>, NUM_SHARDS>;
type L1TlsCache = DirectMappedCache<L1CacheKey, Arc<CachedMutatorEntry>, L1_TLS_SLOTS>;

const ZERO_CACHE_STATS: CacheStats = CacheStats {
    hits: 0,
    misses: 0,
    coalesced_hits: 0,
    evictions: 0,
    entries: 0,
    resident_bytes: 0,
};

static CACHE: OnceLock<L2CompileCache> = OnceLock::new();
static STATS_BASELINE: Mutex<CacheStats> = Mutex::new(ZERO_CACHE_STATS);
static L1_HITS: [AlignedHitCounter; L1_HIT_STRIPES] =
    [const { AlignedHitCounter(AtomicU64::new(0)) }; L1_HIT_STRIPES];
static NEXT_L1_HIT_STRIPE: AtomicUsize = AtomicUsize::new(0);
static COMPILES: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static TLS_L1_CACHE: std::cell::RefCell<L1TlsCache> =
        const { std::cell::RefCell::new(DirectMappedCache::new()) };
    static TLS_L1_HIT_STRIPE: usize =
        NEXT_L1_HIT_STRIPE.fetch_add(1, Ordering::Relaxed) & (L1_HIT_STRIPES - 1);
}

#[inline]
fn record_l1_hit() {
    let stripe = TLS_L1_HIT_STRIPE.with(|&s| s);
    L1_HITS[stripe].0.fetch_add(1, Ordering::Relaxed);
}

#[inline]
fn total_l1_hits() -> u64 {
    let mut total = 0u64;
    for stripe in &L1_HITS {
        total = total.saturating_add(stripe.0.load(Ordering::Relaxed));
    }
    total
}

fn reset_l1_hits() {
    for stripe in &L1_HITS {
        stripe.0.store(0, Ordering::Relaxed);
    }
}

fn global_cache() -> &'static L2CompileCache {
    CACHE.get_or_init(|| CompileCache::with_byte_budget(MAX_ENTRIES_PER_SHARD, MAX_BYTES_PER_SHARD))
}

#[inline]
fn l1_fingerprint_hash(kind: MutatorCompileKind, schema_digest: &[u8; 32], source: &str) -> u64 {
    let b = source.as_bytes();
    let n = b.len();
    let read_u64 = |off: usize| -> u64 {
        let mut tmp = [0u8; 8];
        let take = n.saturating_sub(off).min(8);
        tmp[..take].copy_from_slice(&b[off..off + take]);
        u64::from_le_bytes(tmp)
    };
    let (w0, wm, wl) = if n >= 8 {
        (read_u64(0), read_u64((n >> 1).saturating_sub(4)), read_u64(n - 8))
    } else if n > 0 {
        (read_u64(0), u64::from(b[n >> 1]), u64::from(b[n - 1]))
    } else {
        (0, 0, 0)
    };
    let schema_word =
        if kind == MutatorCompileKind::LuaWithHost { digest_prefix_u64(schema_digest) } else { 0 };
    let h = (n as u64).wrapping_mul(FNV_GOLDEN_GAMMA)
        ^ w0
        ^ wm.rotate_left(21)
        ^ wl.rotate_left(43)
        ^ schema_word.rotate_left(11)
        ^ ((kind as u64) << 56);
    let mixed = (h ^ (h >> 30)).wrapping_mul(SPLITMIX_MIX_A);
    mixed ^ (mixed >> 27)
}

/// Fast thread-local L1 lookup verifying exact byte-for-byte source equality (`0` mutexes, `0` BLAKE3).
#[inline]
#[must_use]
pub(crate) fn try_get_l1_cached(
    kind: MutatorCompileKind,
    source: &str,
    require_no_require_flag: bool,
) -> Option<(CompiledJitMutator, LuaCompileProfile)> {
    try_get_l1_cached_with_schema(kind, &EMPTY_HOST_SCHEMA_DIGEST, source, require_no_require_flag)
}

/// Fast thread-local L1 lookup keyed by `(kind, schema_digest, source)`.
#[inline]
#[must_use]
pub(crate) fn try_get_l1_cached_with_schema(
    kind: MutatorCompileKind,
    schema_digest: &[u8; 32],
    source: &str,
    require_no_require_flag: bool,
) -> Option<(CompiledJitMutator, LuaCompileProfile)> {
    let cur_epoch = global_cache().epoch();
    let hash = l1_fingerprint_hash(kind, schema_digest, source);
    TLS_L1_CACHE.with(|cell| {
        let guard = cell.try_borrow().ok()?;
        let hit = guard.get_with_in_epoch(
            cur_epoch,
            hash,
            |k| {
                k.kind == kind
                    && (!require_no_require_flag || k.no_require)
                    && (kind != MutatorCompileKind::LuaWithHost
                        || k.schema_digest.as_deref() == Some(schema_digest))
                    && k.source.len() == source.len()
                    && k.source.as_bytes() == source.as_bytes()
            },
            |entry| (entry.template.clone_fresh_instance(), entry.profile),
        )?;
        record_l1_hit();
        Some(hit)
    })
}

#[inline]
fn populate_l1_slot(
    kind: MutatorCompileKind,
    schema_digest: [u8; 32],
    source: &str,
    entry: &Arc<CachedMutatorEntry>,
) {
    let cur_epoch = global_cache().epoch();
    let hash = l1_fingerprint_hash(kind, &schema_digest, source);
    let boxed_schema = (kind == MutatorCompileKind::LuaWithHost).then(|| Box::new(schema_digest));
    let key = L1CacheKey {
        kind,
        no_require: !source.contains("require"),
        schema_digest: boxed_schema,
        source: Arc::clone(&entry.source),
    };
    TLS_L1_CACHE.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            guard.insert_in_epoch(cur_epoch, hash, key, Arc::clone(entry));
        }
    });
}

/// Look up or compile `(kind, expanded_source)` through the L1 + sharded singleflight L2 cache,
/// returning a fresh [`CompiledJitMutator`] instance and its [`LuaCompileProfile`].
pub fn get_or_compile_cached<F>(
    kind: MutatorCompileKind,
    expanded_source: &str,
    compile_fn: F,
) -> Result<(CompiledJitMutator, LuaCompileProfile), JitMutatorError>
where
    F: FnOnce() -> Result<(CompiledJitMutator, LuaCompileProfile), JitMutatorError>,
{
    get_or_compile_cached_with_schema(kind, EMPTY_HOST_SCHEMA_DIGEST, expanded_source, compile_fn)
}

/// Look up or compile `(kind, schema_digest, expanded_source)` through the L1 + sharded L2 cache.
pub(crate) fn get_or_compile_cached_with_schema<F>(
    kind: MutatorCompileKind,
    schema_digest: [u8; 32],
    expanded_source: &str,
    compile_fn: F,
) -> Result<(CompiledJitMutator, LuaCompileProfile), JitMutatorError>
where
    F: FnOnce() -> Result<(CompiledJitMutator, LuaCompileProfile), JitMutatorError>,
{
    if let Some(hit) = try_get_l1_cached_with_schema(kind, &schema_digest, expanded_source, false) {
        return Ok(hit);
    }
    let (digest, hash64) = compute_cache_digest(kind, &schema_digest, expanded_source);
    let mut compile_once = Some(compile_fn);
    let mut leader_instance: Option<(CompiledJitMutator, LuaCompileProfile)> = None;
    let entry = global_cache().get_or_try_compile_weighted_by(
        hash64,
        |k| {
            k.kind == kind
                && k.digest == digest
                && k.schema_digest == schema_digest
                && k.source.as_ref() == expanded_source
        },
        || MutatorCacheKey { kind, schema_digest, digest, source: Arc::from(expanded_source) },
        |cached| cached.footprint_bytes(),
        || {
            let run_compile = compile_once
                .take()
                .ok_or_else(|| JitMutatorError::CodegenError(String::from(RETRY_EXHAUSTED_MSG)))?;
            COMPILES.fetch_add(1, Ordering::Relaxed);
            let (compiled, profile) = run_compile()?;
            let ret_instance = compiled.clone_fresh_instance();
            leader_instance = Some((ret_instance, profile));
            Ok(Arc::new(CachedMutatorEntry {
                template: compiled,
                profile,
                source: Arc::from(expanded_source),
            }))
        },
    )?;
    populate_l1_slot(kind, schema_digest, expanded_source, &entry);
    if let Some(fresh) = leader_instance {
        return Ok(fresh);
    }
    Ok((entry.template.clone_fresh_instance(), entry.profile))
}

/// Look up or compile a mutator without profiling metadata (constructs a default [`LuaCompileProfile`]).
pub fn get_or_compile_simple<F>(
    kind: MutatorCompileKind,
    expanded_source: &str,
    compile_fn: F,
) -> Result<CompiledJitMutator, JitMutatorError>
where
    F: FnOnce() -> Result<CompiledJitMutator, JitMutatorError>,
{
    get_or_compile_simple_with_schema(kind, EMPTY_HOST_SCHEMA_DIGEST, expanded_source, compile_fn)
}

/// Look up or compile a schema-keyed mutator without explicit profiling metadata.
pub(crate) fn get_or_compile_simple_with_schema<F>(
    kind: MutatorCompileKind,
    schema_digest: [u8; 32],
    expanded_source: &str,
    compile_fn: F,
) -> Result<CompiledJitMutator, JitMutatorError>
where
    F: FnOnce() -> Result<CompiledJitMutator, JitMutatorError>,
{
    let (mutator, _) =
        get_or_compile_cached_with_schema(kind, schema_digest, expanded_source, || {
            #[cfg(not(target_family = "wasm"))]
            let t0 = std::time::Instant::now();
            let compiled = compile_fn()?;
            #[cfg(not(target_family = "wasm"))]
            let total_compile_ns = t0.elapsed().as_nanos() as u64;
            #[cfg(target_family = "wasm")]
            let total_compile_ns = 0u64;
            let tier = if compiled.is_general_tier() {
                JitTier::TierBGeneral
            } else {
                JitTier::TierAUnboxed
            };
            let prof = LuaCompileProfile {
                tier,
                code_len: compiled.code_len(),
                may_resize: compiled.may_resize(),
                parse_ns: 0,
                lower_and_opt_ns: 0,
                codegen_and_wx_ns: total_compile_ns,
                total_compile_ns,
            };
            Ok((compiled, prof))
        })?;
    Ok(mutator)
}

fn delta_stats() -> CacheStats {
    let raw = global_cache().stats();
    let base = *STATS_BASELINE.lock();
    CacheStats {
        hits: raw.hits.saturating_sub(base.hits),
        misses: raw.misses.saturating_sub(base.misses),
        coalesced_hits: raw.coalesced_hits.saturating_sub(base.coalesced_hits),
        evictions: raw.evictions.saturating_sub(base.evictions),
        entries: raw.entries,
        resident_bytes: raw.resident_bytes,
    }
}

/// Process-global compile cache hit count (thread-local L1 + sharded L2).
#[must_use]
pub fn lua_cache_hits() -> u64 {
    total_l1_hits().saturating_add(delta_stats().hits)
}

/// Process-global compile cache miss count.
#[must_use]
pub fn lua_cache_misses() -> u64 {
    delta_stats().misses
}

/// Process-global singleflight leader compile count.
#[must_use]
pub fn lua_cache_compiles() -> u64 {
    COMPILES.load(Ordering::Relaxed)
}

/// Process-global singleflight waiter coalesce count.
#[must_use]
pub fn lua_cache_singleflight_waits() -> u64 {
    delta_stats().coalesced_hits
}

/// Process-global L2 clock eviction count.
#[must_use]
pub fn lua_cache_evictions() -> u64 {
    delta_stats().evictions
}

/// Total number of cached mutator templates currently resident across all 16 shards.
#[must_use]
pub fn lua_cache_entry_count() -> usize {
    global_cache().len()
}

/// Total estimated resident byte footprint across all 16 L2 mutator + sub-function cache shards.
#[must_use]
pub fn lua_cache_resident_bytes() -> usize {
    #[cfg(all(feature = "jit", not(target_family = "wasm")))]
    {
        global_cache().resident_bytes().saturating_add(sub_func_cache::resident_bytes())
    }
    #[cfg(any(not(feature = "jit"), target_family = "wasm"))]
    {
        global_cache().resident_bytes()
    }
}

/// Clear only the calling thread's L1 mutator cache so short-lived validator/worker threads retain zero templates.
pub fn clear_current_thread_l1_cache() {
    TLS_L1_CACHE.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            guard.clear();
        }
    });
}

/// Clear all L1/L2 cache entries, the shared sub-function cache, and reset telemetry counters.
pub fn reset_lua_compile_cache() {
    let cache = global_cache();
    cache.clear();
    TLS_L1_CACHE.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            guard.clear();
        }
    });
    *STATS_BASELINE.lock() = cache.stats();
    reset_l1_hits();
    COMPILES.store(0, Ordering::Relaxed);
    #[cfg(all(feature = "jit", not(target_family = "wasm")))]
    sub_func_cache::clear_and_reset_baseline();
}

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
mod sub_func_cache {
    use super::*;

    struct Blake3StdHasher(blake3::Hasher);

    impl core::hash::Hasher for Blake3StdHasher {
        #[inline]
        fn finish(&self) -> u64 {
            digest_prefix_u64(self.0.finalize().as_bytes())
        }

        #[inline]
        fn write(&mut self, bytes: &[u8]) {
            self.0.update(bytes);
        }
    }

    #[inline]
    pub(crate) fn hash_sub_func_key(
        sub_fn: &super::super::general::GeneralFuncIr,
        sorted_upvals: &[u32],
    ) -> ([u8; 32], u64) {
        use core::hash::Hash;
        let mut h = Blake3StdHasher(blake3::Hasher::new());
        sub_fn.hash(&mut h);
        sorted_upvals.hash(&mut h);
        let digest = *h.0.finalize().as_bytes();
        (digest, digest_prefix_u64(&digest))
    }

    #[derive(Clone, Debug)]
    struct SubFuncCacheKey {
        digest: [u8; 32],
        func: Arc<super::super::general::GeneralFuncIr>,
        upvals: Arc<[u32]>,
    }

    impl SubFuncCacheKey {
        #[inline]
        fn new(
            digest: [u8; 32],
            sub_fn: &super::super::general::GeneralFuncIr,
            sorted_upvals: &[u32],
        ) -> Self {
            Self { digest, func: Arc::new(sub_fn.clone()), upvals: Arc::from(sorted_upvals) }
        }

        #[inline]
        fn matches(
            &self,
            digest: [u8; 32],
            sub_fn: &super::super::general::GeneralFuncIr,
            sorted_upvals: &[u32],
        ) -> bool {
            self.digest == digest
                && self.upvals.as_ref() == sorted_upvals
                && self.func.as_ref() == sub_fn
        }
    }

    impl PartialEq for SubFuncCacheKey {
        #[inline]
        fn eq(&self, other: &Self) -> bool {
            self.digest == other.digest
                && self.upvals.as_ref() == other.upvals.as_ref()
                && self.func.as_ref() == other.func.as_ref()
        }
    }

    impl Eq for SubFuncCacheKey {}

    impl core::hash::Hash for SubFuncCacheKey {
        #[inline]
        fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
            state.write(&self.digest[..8]);
        }
    }

    #[inline]
    fn estimate_sub_func_bytes(
        sub_fn: &super::super::general::GeneralFuncIr,
        upvals_len: usize,
        slot: &crate::jit::backend::ExecutableSlabSlot,
    ) -> usize {
        let ir_bytes = sub_fn
            .stmts
            .len()
            .saturating_mul(64)
            .saturating_add(sub_fn.param_vars.len().saturating_mul(4))
            .saturating_add(sub_fn.local_upvals.len().saturating_mul(4))
            .saturating_add(upvals_len.saturating_mul(4))
            .saturating_add(128);
        slot.len().saturating_add(128).saturating_add(ir_bytes)
    }

    type SubFuncCompileCache =
        CompileCache<SubFuncCacheKey, crate::jit::backend::ExecutableSlabSlot, NUM_SHARDS>;

    static SUB_FUNC_CACHE: OnceLock<SubFuncCompileCache> = OnceLock::new();
    static SUB_FUNC_STATS_BASELINE: Mutex<CacheStats> = Mutex::new(ZERO_CACHE_STATS);

    fn global_sub_func_cache() -> &'static SubFuncCompileCache {
        SUB_FUNC_CACHE.get_or_init(|| {
            CompileCache::with_byte_budget(
                SUB_FUNC_MAX_ENTRIES_PER_SHARD,
                SUB_FUNC_MAX_BYTES_PER_SHARD,
            )
        })
    }

    pub(super) fn resident_bytes() -> usize {
        global_sub_func_cache().resident_bytes()
    }

    pub(super) fn clear_and_reset_baseline() {
        let sub_cache = global_sub_func_cache();
        sub_cache.clear();
        *SUB_FUNC_STATS_BASELINE.lock() = sub_cache.stats();
    }

    pub(crate) fn lookup_sub_func_slot_hashed(
        digest: [u8; 32],
        hash64: u64,
        sub_fn: &super::super::general::GeneralFuncIr,
        sorted_upvals: &[u32],
    ) -> Option<crate::jit::backend::ExecutableSlabSlot> {
        global_sub_func_cache().get_by(hash64, |k| k.matches(digest, sub_fn, sorted_upvals))
    }

    pub(crate) fn insert_sub_func_slot_hashed(
        digest: [u8; 32],
        hash64: u64,
        sub_fn: &super::super::general::GeneralFuncIr,
        sorted_upvals: &[u32],
        slot: crate::jit::backend::ExecutableSlabSlot,
    ) -> crate::jit::backend::ExecutableSlabSlot {
        let cache = global_sub_func_cache();
        if let Some(existing) = cache.get_by(hash64, |k| k.matches(digest, sub_fn, sorted_upvals)) {
            return existing;
        }
        let key = SubFuncCacheKey::new(digest, sub_fn, sorted_upvals);
        let weight = estimate_sub_func_bytes(sub_fn, sorted_upvals.len(), &slot);
        cache.insert_weighted(hash64, key, slot.clone(), weight);
        slot
    }

    pub(crate) fn get_or_compile_sub_func_slot<F>(
        sub_fn: &super::super::general::GeneralFuncIr,
        sorted_upvals: &[u32],
        compile_fn: F,
    ) -> Result<crate::jit::backend::ExecutableSlabSlot, JitMutatorError>
    where
        F: FnOnce() -> Result<Vec<u8>, JitMutatorError>,
    {
        let (digest, hash64) = hash_sub_func_key(sub_fn, sorted_upvals);
        let upvals_len = sorted_upvals.len();
        let mut compile_once = Some(compile_fn);
        global_sub_func_cache().get_or_try_compile_weighted_by(
            hash64,
            |k| k.matches(digest, sub_fn, sorted_upvals),
            || SubFuncCacheKey::new(digest, sub_fn, sorted_upvals),
            |slot| estimate_sub_func_bytes(sub_fn, upvals_len, slot),
            || {
                let run_compile = compile_once.take().ok_or_else(|| {
                    JitMutatorError::CodegenError(String::from(RETRY_EXHAUSTED_MSG))
                })?;
                let bytes = run_compile()?;
                crate::jit::backend::ExecutableSlabSlot::new(&bytes)
                    .map_err(|e| JitMutatorError::CodegenError(e.to_string()))
            },
        )
    }

    #[cfg(test)]
    pub(crate) fn sub_func_cache_hits() -> u64 {
        let raw = global_sub_func_cache().stats();
        let base = *SUB_FUNC_STATS_BASELINE.lock();
        raw.hits
            .saturating_sub(base.hits)
            .saturating_add(raw.coalesced_hits.saturating_sub(base.coalesced_hits))
    }
}

#[cfg(all(test, feature = "jit", not(target_family = "wasm")))]
pub(crate) use sub_func_cache::sub_func_cache_hits;
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) use sub_func_cache::{
    get_or_compile_sub_func_slot, hash_sub_func_key, insert_sub_func_slot_hashed,
    lookup_sub_func_slot_hashed,
};
