//! Cross-runtime byte-budgeted [`cit::CompileCache`] (`64 MiB` across 16 shards), 16-slot
//! thread-local [`cit::DirectMappedCache`] L1 front cache, and parameterized per-function native
//! compilation/execution helpers (`boajit::jit::tiering::cache`).

use std::hash::Hash;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use super::*;
use crate::jit::ir_lower::{lower_function_entry, FnEntryParamSpec, LoweredScript};

const SHARED_CACHE_SHARDS: usize = 16;
const SHARED_CACHE_MAX_ENTRIES_PER_SHARD: usize = 256;
const SHARED_CACHE_MAX_BYTES_PER_SHARD: usize = 4 * 1024 * 1024;
const SHARED_L1_TLS_SLOTS: usize = 16;
const SHARED_L1_HIT_STRIPES: usize = 16;
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
const L1_FNV_GOLDEN_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
const L1_SPLITMIX_MIX_A: u64 = 0xBF58_476D_1CE4_E5B9;

#[repr(align(64))]
struct AlignedHitCounter(AtomicU64);

/// Collision-checked key for cross-runtime native artifact sharing.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SharedCompileKey {
    pub tier: u8,
    pub feature_flags: u8,
    pub blinding_key: u64,
    pub proof_gen: u64,
    pub source_blake3: [u8; 32],
}

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
#[derive(Debug, Clone)]
struct L1SharedCompileKey {
    tier_byte: u8,
    feature_flags: u8,
    blinding_key: u64,
    proof_gen: u64,
    src: Arc<str>,
}

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
type SharedL2Cache = cit::CompileCache<SharedCompileKey, Arc<CachedCode>, SHARED_CACHE_SHARDS>;
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
type SharedL1TlsCache =
    cit::DirectMappedCache<L1SharedCompileKey, Arc<CachedCode>, SHARED_L1_TLS_SLOTS>;

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
static SHARED_COMPILE_CACHE: OnceLock<SharedL2Cache> = OnceLock::new();
static SHARED_L1_HITS: [AlignedHitCounter; SHARED_L1_HIT_STRIPES] =
    [const { AlignedHitCounter(AtomicU64::new(0)) }; SHARED_L1_HIT_STRIPES];
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
static NEXT_L1_HIT_STRIPE: AtomicUsize = AtomicUsize::new(0);

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
std::thread_local! {
    static TLS_SHARED_L1: std::cell::RefCell<SharedL1TlsCache> =
        const { std::cell::RefCell::new(cit::DirectMappedCache::new()) };
    static TLS_L1_HIT_STRIPE: usize =
        NEXT_L1_HIT_STRIPE.fetch_add(1, Ordering::Relaxed) & (SHARED_L1_HIT_STRIPES - 1);
}

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
#[inline]
fn record_shared_l1_hit() {
    let stripe = TLS_L1_HIT_STRIPE.with(|&s| s);
    SHARED_L1_HITS[stripe].0.fetch_add(1, Ordering::Relaxed);
}

#[inline]
fn total_shared_l1_hits() -> u64 {
    let mut total = 0u64;
    for stripe in &SHARED_L1_HITS {
        total = total.saturating_add(stripe.0.load(Ordering::Relaxed));
    }
    total
}

fn reset_shared_l1_hits() {
    for stripe in &SHARED_L1_HITS {
        stripe.0.store(0, Ordering::Relaxed);
    }
}

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
fn global_compile_cache() -> &'static SharedL2Cache {
    SHARED_COMPILE_CACHE.get_or_init(|| {
        cit::CompileCache::with_byte_budget(
            SHARED_CACHE_MAX_ENTRIES_PER_SHARD,
            SHARED_CACHE_MAX_BYTES_PER_SHARD,
        )
    })
}

/// Returns aggregate lookup (L1 thread-local + L2 sharded), singleflight coalescing, and eviction
/// statistics for the process-wide [`cit::CompileCache`].
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
#[must_use]
pub fn shared_compile_cache_stats() -> cit::CacheStats {
    let mut stats = global_compile_cache().stats();
    stats.hits = stats.hits.saturating_add(total_shared_l1_hits());
    stats
}

/// Returns aggregate cache statistics (stub on non-JIT targets).
#[cfg(not(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
)))]
#[must_use]
pub fn shared_compile_cache_stats() -> cit::CacheStats {
    let _hits = total_shared_l1_hits();
    cit::CacheStats::default()
}

/// Returns the total resident byte footprint currently tracked across all 16 shards of the
/// process-wide [`cit::CompileCache`].
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
#[must_use]
pub fn shared_compile_cache_resident_bytes() -> usize {
    global_compile_cache().resident_bytes()
}

/// Returns the resident byte footprint of the shared compile cache (stub on non-JIT targets).
#[cfg(not(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
)))]
#[must_use]
pub fn shared_compile_cache_resident_bytes() -> usize {
    0
}

/// Clears all resident entries from the process-wide [`cit::CompileCache`] and invalidates all
/// thread-local [`cit::DirectMappedCache`] L1 entries via [`cit::CompileCache::epoch`].
pub fn clear_shared_compile_cache() {
    reset_shared_l1_hits();
    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "s390x",
        target_family = "wasm"
    ))]
    {
        global_compile_cache().clear();
        TLS_SHARED_L1.with(|cell| {
            if let Ok(mut l1) = cell.try_borrow_mut() {
                l1.clear();
            }
        });
    }
}

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
#[inline]
fn active_feature_flags() -> u8 {
    let mut flags = 0u8;
    if crate::jit::slh::is_enabled() {
        flags |= 1 << 0;
    }
    if cfg!(feature = "smt") {
        flags |= 1 << 1;
    }
    if cfg!(feature = "constant-blinding") {
        flags |= 1 << 2;
    }
    flags
}

#[inline]
pub(super) fn tier_discriminant(tier: JitTier) -> Option<u8> {
    match tier {
        JitTier::Tier0Interpreter => None,
        JitTier::Tier1Baseline => Some(1),
        JitTier::Tier2Optimized => Some(2),
    }
}

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
#[inline]
fn current_env_stamp() -> (u8, u64, u64) {
    let feature_flags = active_feature_flags();
    let blinding_key = crate::jit::constant_blinding::active_key().unwrap_or(0);
    let proof_gen = crate::jit::verifier::proof_cache().generation();
    (feature_flags, blinding_key, proof_gen)
}

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
#[inline]
fn hash_l1_shared_key(
    (tier_byte, feature_flags): (u8, u8),
    blinding_key: u64,
    proof_gen: u64,
    src: &str,
) -> u64 {
    let b = src.as_bytes();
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
    let stamp = (u64::from(tier_byte) << 56)
        ^ (u64::from(feature_flags) << 48)
        ^ blinding_key.rotate_left(13)
        ^ proof_gen.rotate_left(29);
    let h = (n as u64).wrapping_mul(L1_FNV_GOLDEN_GAMMA)
        ^ w0
        ^ wm.rotate_left(21)
        ^ wl.rotate_left(43)
        ^ stamp;
    let mixed = (h ^ (h >> 30)).wrapping_mul(L1_SPLITMIX_MIX_A);
    mixed ^ (mixed >> 27)
}

#[inline]
fn build_shared_key_from_stamp(
    tier_byte: u8,
    feature_flags: u8,
    blinding_key: u64,
    proof_gen: u64,
    blake3_bytes: [u8; 32],
) -> (u64, SharedCompileKey) {
    let mut prefix = [0u8; 8];
    prefix.copy_from_slice(&blake3_bytes[..8]);
    let shard_hash = u64::from_le_bytes(prefix)
        ^ u64::from(tier_byte).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ proof_gen;
    (
        shard_hash,
        SharedCompileKey {
            tier: tier_byte,
            feature_flags,
            blinding_key,
            proof_gen,
            source_blake3: blake3_bytes,
        },
    )
}

/// Compiles `src` for `tier` completely uncached (bypassing the shared [`cit::CompileCache`]).
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
#[must_use]
pub fn compile_uncached(src: &str, tier: JitTier) -> Option<CachedCode> {
    super::compile_tier(src, tier)
}

/// Compiles `src` for `tier` without consulting the shared cache (stub on non-JIT targets).
#[cfg(not(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
)))]
#[must_use]
pub fn compile_uncached(_src: &str, _tier: JitTier) -> Option<()> {
    None
}

/// Retrieves or compiles `src` for `tier` through the 16-slot thread-local
/// [`cit::DirectMappedCache`] L1 front cache and 16-shard byte-budgeted BLAKE3
/// [`cit::CompileCache`] L2 cache.
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
#[must_use]
pub fn compile_cached(src: &str, tier: JitTier) -> Option<Arc<CachedCode>> {
    get_or_compile_shared(src, tier, true)
}

/// Retrieves or compiles `src` for `tier` via the shared cache (stub on non-JIT targets).
#[cfg(not(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
)))]
#[must_use]
pub fn compile_cached(_src: &str, _tier: JitTier) -> Option<()> {
    None
}

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
pub(super) fn get_or_compile_shared(
    src: &str,
    tier: JitTier,
    use_shared_cache: bool,
) -> Option<Arc<CachedCode>> {
    get_or_compile_shared_with(src, tier, use_shared_cache, || {
        super::compile_tier(src, tier).map(Arc::new)
    })
}

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
pub(super) fn get_or_compile_shared_with<F>(
    src: &str,
    tier: JitTier,
    use_shared_cache: bool,
    mut compile_fn: F,
) -> Option<Arc<CachedCode>>
where
    F: FnMut() -> Option<Arc<CachedCode>>,
{
    if !use_shared_cache {
        return compile_fn();
    }
    let tier_byte = tier_discriminant(tier)?;
    let cache = global_compile_cache();
    let epoch = cache.epoch();
    let (feature_flags, blinding_key, proof_gen) = current_env_stamp();
    let l1_hash = hash_l1_shared_key((tier_byte, feature_flags), blinding_key, proof_gen, src);

    if let Some(hit) = TLS_SHARED_L1.with(|cell| {
        let Ok(l1) = cell.try_borrow() else { return None };
        l1.get_in_epoch(epoch, l1_hash, |stored| {
            stored.tier_byte == tier_byte
                && stored.feature_flags == feature_flags
                && stored.blinding_key == blinding_key
                && stored.proof_gen == proof_gen
                && ((std::ptr::eq(stored.src.as_ptr(), src.as_ptr())
                    && stored.src.len() == src.len())
                    || stored.src.as_ref() == src)
        })
    }) {
        record_shared_l1_hit();
        return Some(hit);
    }

    let digest = *blake3::hash(src.as_bytes()).as_bytes();
    let (shard_hash, key) =
        build_shared_key_from_stamp(tier_byte, feature_flags, blinding_key, proof_gen, digest);
    let compiled = cache
        .get_or_try_compile_weighted(
            shard_hash,
            key,
            |arc| arc.footprint_bytes(),
            || compile_fn().ok_or(()),
        )
        .ok()?;

    TLS_SHARED_L1.with(|cell| {
        if let Ok(mut l1) = cell.try_borrow_mut() {
            l1.insert_in_epoch(
                epoch,
                l1_hash,
                L1SharedCompileKey {
                    tier_byte,
                    feature_flags,
                    blinding_key,
                    proof_gen,
                    src: Arc::from(src),
                },
                Arc::clone(&compiled),
            );
        }
    });
    Some(compiled)
}

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
fn compute_param_i32_mask(func: &crate::jit::ir::IrFunction) -> u8 {
    use crate::jit::ir::IrType;
    let guarded: std::collections::HashSet<u32> =
        func.entry_guards().iter().map(|g| g.value.0).collect();
    let mut mask = 0u8;
    for (idx, &p) in func.block(func.entry()).params.iter().enumerate().take(6) {
        if !guarded.contains(&p.0) && matches!(func.value_type(p), IrType::I32 | IrType::Bool) {
            mask |= 1u8 << idx;
        }
    }
    mask
}

/// Publishes an already-lowered [`LoweredScript`] (either whole-script or parameterized function)
/// into a W^X [`CachedCode`] artifact, recording any custom object shape schema snapshot.
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x"
))]
pub(crate) fn publish_lowered_native(
    mut lowered: LoweredScript,
    src_tag: String,
    tier: NativeTier,
    shape_schema: (u64, Arc<[crate::value::shape::ShapeSchemaEntry]>),
) -> Option<CachedCode> {
    use crate::jit::verifier::{discharge_all_obligations, proof_cache};

    if tier == NativeTier::Tier1Cnp {
        if !proof_cache().is_empty()
            || lowered.func.value_count() <= 64
            || !crate::jit::backend::are_all_writes_unit_local(&lowered.func)
        {
            discharge_all_obligations(&mut lowered.func, proof_cache());
        }
        crate::jit::backend::check_side_effect_free_prefix(&lowered.func).ok()?;
    }
    let (callee_slots, callee_tiers) = super::compile_native_callees(&mut lowered, tier)?;
    let emitted = super::emit_native_main_unit(&mut lowered, tier)?;
    if tier == NativeTier::Tier2Cranelift {
        crate::jit::backend::check_side_effect_free_prefix(&lowered.func).ok()?;
    }
    let (slot, entry) = super::publish_emitted_to_slab(&emitted)?;
    let param_count = u8::try_from(lowered.func.block(lowered.func.entry()).params.len()).ok()?;
    let param_i32_mask = compute_param_i32_mask(&lowered.func);
    let (ret_kind, completion_ty) = super::resolve_return_kind_and_completion_ty(&lowered);
    let bailmap =
        crate::jit::deopt::BailMap::from_emitted(&lowered.func, &emitted.stackmaps, completion_ty)
            .ok()?;
    let may_allocate = super::lowered_unit_may_allocate(&lowered, tier, &callee_tiers);
    let raw_stores_bailout_free =
        super::store_safety::compute_raw_stores_bailout_free(&lowered.func, may_allocate);
    let uses_tls_budget = tier == NativeTier::Tier1Cnp
        || crate::jit::backend::cranelift::func_needs_tls_exec_budget(&lowered.func)
        || lowered.callees.values().any(crate::jit::backend::cranelift::func_needs_tls_exec_budget);
    Some(CachedCode {
        _slot: slot,
        entry,
        param_count,
        param_i32_mask,
        ret_kind,
        src: src_tag,
        bailmap,
        code_hash: super::hash_emitted_code(&emitted.code),
        _callee_slots: callee_slots,
        deopt_table: emitted.deopt_table,
        may_allocate,
        raw_stores_bailout_free,
        uses_tls_budget,
        shape_schema_id: shape_schema.0,
        shape_snapshot: shape_schema.1,
    })
}

/// Publishes an already-lowered [`LoweredScript`] as a dynamic WebAssembly 2.0 + SIMD128 JIT
/// module when a [`cit::wasm::WasmHostCompiler`] is active; returns `None` to fall back cleanly to
/// `boa_engine` Tier 0 when dynamic Wasm compilation is unavailable.
#[cfg(target_family = "wasm")]
pub(crate) fn publish_lowered_native(
    mut lowered: LoweredScript,
    src_tag: String,
    _tier: NativeTier,
    shape_schema: (u64, Arc<[crate::value::shape::ShapeSchemaEntry]>),
) -> Option<CachedCode> {
    use crate::jit::backend::wasm::{build_wasm_unit_module, WasmBackend};
    use crate::jit::verifier::{discharge_all_obligations, proof_cache};

    if !cit::wasm::is_wasm_jit_available() {
        return None;
    }

    crate::jit::opt::tco::fuse_tail_calls(&mut lowered.callees);
    crate::jit::opt::sra_provenance::propagate_whole_script_field_types(&mut lowered);
    let mut callee_summaries = std::collections::HashMap::new();
    let mut callee_ids: Vec<_> = lowered.callees.keys().copied().collect();
    callee_ids.sort_by_key(|c| c.0);
    for cid in &callee_ids {
        if let Some(cf) = lowered.callees.get_mut(cid) {
            let mut opt_c = cf.clone();
            crate::jit::opt::optimize_function_with_callees(&mut opt_c, &callee_summaries);
            discharge_all_obligations(&mut opt_c, proof_cache());
            crate::jit::opt::sra_phi::propagate_heap_shape_and_non_null_provenance_with_callees(
                &mut opt_c,
                &callee_summaries,
            );
            if WasmBackend::new().supports_function(&opt_c) {
                *cf = opt_c;
            } else {
                discharge_all_obligations(cf, proof_cache());
            }
            let sum =
                crate::jit::opt::sra::analyze_callee_escape_with_callees(cf, &callee_summaries);
            callee_summaries.insert(*cid, sum);
        }
    }

    let mut opt_main = lowered.func.clone();
    crate::jit::opt::optimize_function_with_callees(&mut opt_main, &callee_summaries);
    discharge_all_obligations(&mut opt_main, proof_cache());
    crate::jit::opt::sra_phi::propagate_heap_shape_and_non_null_provenance_with_callees(
        &mut opt_main,
        &callee_summaries,
    );
    crate::jit::opt::sra_provenance::propagate_closed_world_unit_field_types(
        &mut opt_main,
        &lowered.callees,
    );
    crate::jit::opt::sanitize_array_type_provenance(&mut opt_main, &callee_summaries);
    if WasmBackend::new().supports_function(&opt_main) {
        lowered.func = opt_main;
    } else if !WasmBackend::new().supports_function(&lowered.func) {
        return None;
    }
    crate::jit::backend::check_side_effect_free_prefix(&lowered.func).ok()?;

    let callees_ref: Vec<_> =
        callee_ids.iter().filter_map(|cid| lowered.callees.get(cid).map(|f| (*cid, f))).collect();
    let built = build_wasm_unit_module(&lowered.func, &callees_ref).ok()?;
    let slots = cit::wasm::WasmJitSlot::publish_module(&built).ok()?;
    let slot = slots.into_iter().next()?;
    let entry = slot.as_fn_addr() as *const u8;
    let param_count = u8::try_from(lowered.func.block(lowered.func.entry()).params.len()).ok()?;
    let param_i32_mask = compute_param_i32_mask(&lowered.func);
    let (ret_kind, completion_ty) = super::resolve_return_kind_and_completion_ty(&lowered);
    let stackmaps = crate::jit::backend::wasm::wasm_stackmaps_for_func(&lowered.func);
    let bailmap =
        crate::jit::deopt::BailMap::from_emitted(&lowered.func, &stackmaps, completion_ty).ok()?;
    let empty_tiers = std::collections::HashMap::new();
    let may_allocate =
        super::lowered_unit_may_allocate(&lowered, NativeTier::Tier2Wasm, &empty_tiers);
    let raw_stores_bailout_free =
        super::store_safety::compute_raw_stores_bailout_free(&lowered.func, may_allocate);
    Some(CachedCode {
        _wasm_slot: slot,
        wasm_code_len: built.len(),
        entry,
        param_count,
        param_i32_mask,
        ret_kind,
        src: src_tag,
        bailmap,
        code_hash: super::hash_emitted_code(&built.wasm_bytes),
        deopt_table: crate::jit::deopt::DeoptTable::new(),
        may_allocate,
        raw_stores_bailout_free,
        uses_tls_budget: false,
        shape_schema_id: shape_schema.0,
        shape_snapshot: shape_schema.1,
    })
}

/// Compiles (or retrieves from [`cit::CompileCache`]) a parameterized JS function entry point.
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
pub(crate) fn compile_function_entry_cached(
    bundle_src: &str,
    fn_name: &str,
    param_specs: &[FnEntryParamSpec],
    tier: JitTier,
    use_shared_cache: bool,
) -> Option<Arc<CachedCode>> {
    let native_tier = match tier {
        #[cfg(target_family = "wasm")]
        JitTier::Tier1Baseline | JitTier::Tier2Optimized => NativeTier::Tier2Wasm,
        #[cfg(not(target_family = "wasm"))]
        JitTier::Tier1Baseline => NativeTier::Tier1Cnp,
        #[cfg(not(target_family = "wasm"))]
        JitTier::Tier2Optimized => NativeTier::Tier2Cranelift,
        JitTier::Tier0Interpreter => return None,
    };
    let compile_once = || {
        crate::jit::with_compile_stack(|| {
            let lowered = lower_function_entry(bundle_src, fn_name, param_specs).ok()?;
            let schema = crate::value::shape::snapshot_custom_shapes();
            publish_lowered_native(lowered, format!("fn:{fn_name}"), native_tier, schema)
                .map(Arc::new)
        })
    };
    if !use_shared_cache {
        return compile_once();
    }
    let tier_byte = tier_discriminant(tier)? | 0x80;
    let (feature_flags, blinding_key, proof_gen) = current_env_stamp();
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"cit-js:fn-entry:v1\0");
    hasher.update(fn_name.as_bytes());
    hasher.update(&[0u8]);
    for spec in param_specs {
        let tag: [u8; 2] = match spec {
            FnEntryParamSpec::I32 => [1, 0],
            FnEntryParamSpec::F64 => [2, 0],
            FnEntryParamSpec::Bool => [3, 0],
            FnEntryParamSpec::Null => [4, 0],
            FnEntryParamSpec::Undefined => [5, 0],
            FnEntryParamSpec::DenseArray(crate::jit::ir::IrType::I32) => [6, 1],
            FnEntryParamSpec::DenseArray(_) => [6, 2],
            FnEntryParamSpec::TypedArray(k) => [7, *k as u8],
        };
        hasher.update(&tag);
    }
    hasher.update(&[0xFF]);
    hasher.update(bundle_src.as_bytes());
    let digest = *hasher.finalize().as_bytes();
    let (shard_hash, key) =
        build_shared_key_from_stamp(tier_byte, feature_flags, blinding_key, proof_gen, digest);
    global_compile_cache()
        .get_or_try_compile_weighted(
            shard_hash,
            key,
            |arc| arc.footprint_bytes(),
            || compile_once().ok_or(()),
        )
        .ok()
}

/// Converts an `f64` into an exact [`boa_engine::JsValue`], preserving `-0.0` (`Float64`)
/// while normalizing integral values in `[i32::MIN, i32::MAX]` to `Integer32`.
#[must_use]
#[inline]
pub(crate) fn f64_to_exact_js_value(n: f64) -> boa_engine::JsValue {
    if n.to_bits() != crate::value::NEGATIVE_ZERO_BITS
        && n.fract() == 0.0
        && n >= f64::from(i32::MIN)
        && n <= f64::from(i32::MAX)
    {
        boa_engine::JsValue::from(n as i32)
    } else {
        boa_engine::JsValue::from(n)
    }
}

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
fn invoke_parameterized_native(
    entry: *const u8,
    param_count: u8,
    param_i32_mask: u8,
    raw_args: &[u64; 6],
) -> Option<NativeRet> {
    let a = {
        #[cfg(target_arch = "riscv64")]
        {
            let mut a = *raw_args;
            // RISC-V LP64 ABI requires 32-bit signed/unsigned integer register arguments to be
            // sign-extended across all 64 bits when passed to a Cranelift `types::I32` parameter.
            for (idx, slot) in a.iter_mut().enumerate().take(usize::from(param_count)) {
                if (param_i32_mask & (1u8 << idx)) != 0 {
                    *slot = i64::from(*slot as u32 as i32) as u64;
                }
            }
            a
        }
        #[cfg(not(target_arch = "riscv64"))]
        {
            let _ = param_i32_mask;
            *raw_args
        }
    };
    if super::use_out_ptr_ret_abi() {
        let mut ret = NativeRet::default();
        let out = &raw mut ret;
        match param_count {
            0 => {
                // SAFETY: `entry` is a live W^X RX 0-param Cranelift unit using trailing `out_ret`.
                let f: extern "C" fn(*mut NativeRet) = unsafe { std::mem::transmute(entry) };
                f(out);
            }
            1 => {
                // SAFETY: `entry` is a live W^X RX 1-param Cranelift unit using trailing `out_ret`.
                let f: extern "C" fn(u64, *mut NativeRet) = unsafe { std::mem::transmute(entry) };
                f(a[0], out);
            }
            2 => {
                // SAFETY: `entry` is a live W^X RX 2-param Cranelift unit using trailing `out_ret`.
                let f: extern "C" fn(u64, u64, *mut NativeRet) =
                    unsafe { std::mem::transmute(entry) };
                f(a[0], a[1], out);
            }
            3 => {
                // SAFETY: `entry` is a live W^X RX 3-param Cranelift unit using trailing `out_ret`.
                let f: extern "C" fn(u64, u64, u64, *mut NativeRet) =
                    unsafe { std::mem::transmute(entry) };
                f(a[0], a[1], a[2], out);
            }
            4 => {
                // SAFETY: `entry` is a live W^X RX 4-param Cranelift unit using trailing `out_ret`.
                let f: extern "C" fn(u64, u64, u64, u64, *mut NativeRet) =
                    unsafe { std::mem::transmute(entry) };
                f(a[0], a[1], a[2], a[3], out);
            }
            5 => {
                // SAFETY: `entry` is a live W^X RX 5-param Cranelift unit using trailing `out_ret`.
                let f: extern "C" fn(u64, u64, u64, u64, u64, *mut NativeRet) =
                    unsafe { std::mem::transmute(entry) };
                f(a[0], a[1], a[2], a[3], a[4], out);
            }
            6 => {
                // SAFETY: `entry` is a live W^X RX 6-param Cranelift unit using trailing `out_ret`.
                let f: extern "C" fn(u64, u64, u64, u64, u64, u64, *mut NativeRet) =
                    unsafe { std::mem::transmute(entry) };
                f(a[0], a[1], a[2], a[3], a[4], a[5], out);
            }
            _ => return None,
        }
        Some(ret)
    } else {
        // SAFETY: `entry` points to a live W^X RX slab slot whose Unix SysV/AAPCS64 entry ABI
        // accepts up to 6 GP register args and returns dual-register `NativeRet`.
        let native: extern "C" fn(u64, u64, u64, u64, u64, u64) -> NativeRet =
            unsafe { std::mem::transmute(entry) };
        Some(native(a[0], a[1], a[2], a[3], a[4], a[5]))
    }
}

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
impl CachedCode {
    /// Invokes a parameterized native function with up to 6 raw 64-bit register arguments,
    /// marshaling the return value into a [`boa_engine::JsValue`] and executing `on_success`
    /// before collecting temporary JIT heap allocations. Returns `None` on runtime bailout.
    #[cfg(test)]
    pub(crate) fn call_with_js_ctx(
        &self,
        raw_args: &[u64; 6],
        has_heap_arg_allocs: bool,
        ctx: &mut boa_engine::Context,
        on_success: impl FnOnce(&mut boa_engine::Context),
    ) -> Option<boa_engine::JsValue> {
        let ret = self.invoke_raw_for_js(raw_args);
        self.finish_js_ctx_result(ret, has_heap_arg_allocs, &[], ctx, on_success)
    }

    /// Executes the compiled native unit directly with `raw_args` when the caller does not
    /// already hold a [`crate::value::GcPinGuard`]. Must be paired with
    /// [`Self::finish_js_ctx_result`].
    pub(crate) fn invoke_raw_for_js(&self, raw_args: &[u64; 6]) -> Option<NativeRet> {
        let _gc_pin = self.may_allocate.then(crate::value::GcPinGuard::enter);
        self.invoke_raw_for_js_pinned(raw_args)
    }

    /// Executes the compiled native unit directly with `raw_args` while caller-managed zero-copy
    /// `ArrayBuffer` borrows and a [`crate::value::GcPinGuard`] (when needed) are already alive
    /// on the stack. Must be paired with [`Self::finish_js_ctx_result`] once any `ArrayBuffer`
    /// borrow guards have been dropped.
    pub(crate) fn invoke_raw_for_js_pinned(&self, raw_args: &[u64; 6]) -> Option<NativeRet> {
        if !self.shape_snapshot.is_empty() {
            crate::value::shape::ensure_schema_installed(
                self.shape_schema_id,
                &self.shape_snapshot,
            );
        }
        let _budget = self.uses_tls_budget.then(crate::jit::exec_budget::ExecBudgetGuard::enter);
        invoke_parameterized_native(self.entry, self.param_count, self.param_i32_mask, raw_args)
    }

    /// Completes a parameterized native call after any borrowed `ArrayBuffer` guards have been
    /// dropped: checks for runtime bailout, resolves returned borrowed-argument object identities,
    /// invokes `on_success` for transactional copy-backs, and runs GC iff any heap allocs occurred.
    pub(crate) fn finish_js_ctx_result(
        &self,
        ret: Option<NativeRet>,
        has_heap_arg_allocs: bool,
        borrowed_identities: &[Option<(u64, &boa_engine::JsObject)>],
        ctx: &mut boa_engine::Context,
        on_success: impl FnOnce(&mut boa_engine::Context),
    ) -> Option<boa_engine::JsValue> {
        use crate::jit::backend::BAIL_SENTINEL;
        use crate::value::{JitValue, ValueTag};

        let needs_gc = self.may_allocate || has_heap_arg_allocs;
        let Some(ret) = ret else {
            if has_heap_arg_allocs {
                // SAFETY: Native unit was not entered; reclaim marshaled input buffers.
                unsafe { crate::value::collect(&[]) };
            }
            return None;
        };

        if ret.status & BAIL_SENTINEL != 0 {
            if needs_gc {
                // SAFETY: Native frame has returned and bailed result is discarded.
                unsafe { crate::value::collect(&[]) };
            }
            return None;
        }

        let js_out = {
            let _gc_pin = (needs_gc || matches!(self.ret_kind, ReturnKind::Val))
                .then(crate::value::GcPinGuard::enter);
            let js_out = match self.ret_kind {
                ReturnKind::I32 => Some(boa_engine::JsValue::from(ret.status as u32 as i32)),
                ReturnKind::Bool => Some(boa_engine::JsValue::from((ret.status & 1) != 0)),
                ReturnKind::F64 => Some(f64_to_exact_js_value(ret.fp)),
                ReturnKind::Undefined => Some(boa_engine::JsValue::undefined()),
                ReturnKind::Null => Some(boa_engine::JsValue::null()),
                ReturnKind::Val => match ret.status {
                    0 => Some(boa_engine::JsValue::undefined()),
                    1 => Some(boa_engine::JsValue::null()),
                    ptr => {
                        if let Some(&(_, orig_obj)) =
                            borrowed_identities.iter().flatten().find(|&&(addr, _)| addr == ptr)
                        {
                            Some(boa_engine::JsValue::from(orig_obj.clone()))
                        } else if crate::value::is_valid_live_heap_ptr(ptr) {
                            let jv = JitValue { tag: ValueTag::Object as u32, payload: ptr };
                            Some(jv.to_js_with_ctx(ctx))
                        } else {
                            None
                        }
                    }
                },
                ReturnKind::AsyncPromiseI32 | ReturnKind::AsyncPromiseF64 => None,
            };

            if js_out.is_some() {
                on_success(ctx);
            }
            js_out
        };
        if needs_gc {
            // SAFETY: Return value and copy-back buffers have already been materialized into Boa
            // values; zero JIT heap pointers survive past this boundary.
            unsafe { crate::value::collect(&[]) };
        }
        js_out
    }
}

#[cfg(all(
    test,
    any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "s390x"
    )
))]
mod tests {
    use super::*;

    #[test]
    fn shared_compile_cache_tracks_resident_bytes_and_epoch_invalidates_tls_l1() {
        static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _guard = TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);

        let epoch_before = global_compile_cache().epoch();
        clear_shared_compile_cache();
        assert!(global_compile_cache().epoch() > epoch_before);

        let src = "function sq_l1_epoch_test(n) { return (n * n) | 0; } var acc = 0; for (var k = 0; k < 16; k++) { acc = acc + sq_l1_epoch_test(k); } acc";
        let mut matched_l1 = None;
        for _ in 0..16 {
            let stamp_before = (global_compile_cache().epoch(), current_env_stamp());
            let first =
                compile_cached(src, JitTier::Tier2Optimized).expect("Tier-2 compile must work");
            let fp = first.footprint_bytes();
            assert!(fp > src.len(), "footprint_bytes ({fp}) must include slab + metadata + src");
            assert!(
                shared_compile_cache_resident_bytes() >= fp,
                "shared_compile_cache_resident_bytes ({}) must account for compiled artifact ({fp})",
                shared_compile_cache_resident_bytes()
            );

            let l1_before = total_shared_l1_hits();
            let second =
                compile_cached(src, JitTier::Tier2Optimized).expect("L1 cache hit must work");
            if (global_compile_cache().epoch(), current_env_stamp()) != stamp_before {
                // Another parallel unit test cleared the global cache or toggled global env; retry.
                continue;
            }
            assert!(Arc::ptr_eq(&first, &second), "L1 hit must return exact Arc<CachedCode>");
            assert!(
                total_shared_l1_hits() > l1_before,
                "second lookup on same thread must be satisfied directly by TLS DirectMappedCache"
            );
            matched_l1 = Some((first, stamp_before.0, stamp_before.1));
            break;
        }
        let (first, other_thread_l1_epoch, (ff, bk, pg)) =
            matched_l1.expect("L1 hit must succeed under stable env stamp");

        // Verify exact byte-budget accounting from 0 -> fp -> 0 on an isolated CompileCache
        // (parallel unit tests may concurrently insert into the process-global cache).
        let isolated =
            cit::CompileCache::<String, Arc<CachedCode>, SHARED_CACHE_SHARDS>::with_byte_budget(
                SHARED_CACHE_MAX_ENTRIES_PER_SHARD,
                SHARED_CACHE_MAX_BYTES_PER_SHARD,
            );
        assert_eq!(isolated.resident_bytes(), 0);
        let fp = first.footprint_bytes();
        let inserted = isolated
            .get_or_try_compile_weighted(
                1,
                src.to_string(),
                |arc| arc.footprint_bytes(),
                || Ok::<_, ()>(Arc::clone(&first)),
            )
            .expect("isolated insert must succeed");
        assert!(Arc::ptr_eq(&first, &inserted));
        assert_eq!(isolated.resident_bytes(), fp);
        isolated.clear();
        assert_eq!(isolated.resident_bytes(), 0);

        // Verify another thread's untouched TLS L1 slot is invalidated purely via CompileCache::epoch().
        let mut simulated_other_tls: SharedL1TlsCache = cit::DirectMappedCache::new();
        let l1_h = hash_l1_shared_key((2, ff), bk, pg, src);
        simulated_other_tls.insert_in_epoch(
            other_thread_l1_epoch,
            l1_h,
            L1SharedCompileKey {
                tier_byte: 2,
                feature_flags: ff,
                blinding_key: bk,
                proof_gen: pg,
                src: Arc::from(src),
            },
            Arc::clone(&first),
        );
        assert!(simulated_other_tls
            .get_in_epoch(other_thread_l1_epoch, l1_h, |k| k.src.as_ref() == src)
            .is_some());

        // Distinct source must never alias even if looked up back-to-back.
        let other_src = "var z_distinct_l1 = 41 + 1; z_distinct_l1";
        let other = compile_cached(other_src, JitTier::Tier2Optimized).expect("must compile");
        assert!(!Arc::ptr_eq(&first, &other));

        // Clearing shared cache must bump epoch, drop our cached entry, and invalidate TLS L1.
        clear_shared_compile_cache();
        let epoch_after = global_compile_cache().epoch();
        assert!(epoch_after > other_thread_l1_epoch);
        assert!(
            simulated_other_tls
                .get_in_epoch(epoch_after, l1_h, |k| k.src.as_ref() == src)
                .is_none(),
            "CompileCache::epoch() advance must invalidate cross-thread L1 entries in O(1)"
        );
        let recompiled =
            compile_cached(src, JitTier::Tier2Optimized).expect("post-clear recompile must work");
        assert!(!Arc::ptr_eq(&first, &recompiled), "post-clear lookup must recompile fresh entry");
    }
}
