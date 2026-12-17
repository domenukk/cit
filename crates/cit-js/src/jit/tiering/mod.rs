//! Adaptive tiering runtime (M2a wiring).
//!
//! This module is the seam that finally *wires* the [`HotnessTracker`] into the
//! Contract-C2 run path. Before M2a the JIT entry point (`run_jit`) unconditionally
//! attempted the Tier-1 native lane on every call and threw the compiled code away
//! immediately afterwards; the profiler existed but was never consulted. M2a
//! introduces a [`TieringRuntime`] that:
//!
//!  1. **Consults the profiler** on every invocation and picks a tier from the
//!     invocation count: cold (`Tier0Interpreter`) → warm (`Tier1Baseline`) → hot
//!     (`Tier2Optimized`). Cold code runs on the interpreter *by policy* (this is
//!     NOT a deopt).
//!  2. **Caches published native code** keyed by `(unit_id, tier)` so a warm/hot
//!     unit is compiled and published to W^X memory exactly ONCE and then
//!     re-invoked from the cache — the RX mapping is held live by the cache entry.
//!     This is what lets the ≥5x hot-loop performance floor hold *through the run
//!     path*: hot calls no longer repay compile cost per invocation.
//!  3. **Fails closed down a tier chain**: on x86-64 a hot unit is attempted on
//!     Tier-2 Cranelift and, if that backend cannot emit it (e.g. the f64 lane,
//!     which is Tier-1-only), falls back to the Tier-1 CNP baseline (still native,
//!     NOT a deopt); only a runtime bail or a unit no native tier can emit falls
//!     all the way back to the interpreter (a real deopt). aarch64 likewise
//!     attempts Tier-2 Cranelift for hot code and falls back to Tier-1 CNP.
//!  4. **Exposes the C5 counters** — compile latency (measured around emit+publish)
//!     and a deopt count with a blocklist that bounds compile→bail thrash: a unit
//!     that deopts [`DEOPT_BLOCKLIST_THRESHOLD`] times in a row is demoted to
//!     interpreter-only so pathological inputs cannot loop through compilation.
//!
//! The default entry points ([`crate::differential::run_jit`]) drive a
//! process-global [`TieringRuntime`] (see [`global_runtime`]); tests drive their
//! own runtimes via [`run_jit_with`] with injected low thresholds for determinism
//! and isolation.

use rustc_hash::FxHashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::OnceLock;

use parking_lot::{Mutex, RwLock};

use crate::differential::run_interpreter;
use crate::jit::hotness::{HotnessTracker, JitTier};
use crate::value::RunResult;

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
use crate::jit::backend::NativeRet;
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
use crate::value::NormValue;
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
use std::sync::Arc;
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x"
))]
use std::time::Instant;

/// Default warm threshold: invocations at which cold code is promoted to the
/// Tier-1 baseline JIT. Matches [`HotnessTracker`]'s production default.
pub const DEFAULT_TIER1_THRESHOLD: usize = 100;

/// Default hot threshold: invocations at which warm code is promoted to the
/// Tier-2 optimizing JIT. Matches [`HotnessTracker`]'s production default.
pub const DEFAULT_TIER2_THRESHOLD: usize = 1000;

/// Consecutive whole-unit deopts after which a unit is blocklisted (demoted to
/// interpreter-only). This bounds compile→bail thrash: a pathological unit that
/// keeps bailing cannot loop through compilation forever (C5 deopt-thrash bound).
pub const DEOPT_BLOCKLIST_THRESHOLD: usize = 8;

/// The v1 unit identity: a 64-bit hash of the source. Whole-script granularity is
/// all the current lowerer supports; finer (per-function/per-loop) identity is a
/// later-milestone refinement, but the run path already keys everything through
/// this single helper so that refinement is localized here.
#[must_use]
pub fn unit_id(src: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = crate::value::FastPtrHasher::default();
    src.hash(&mut h);
    h.finish()
}

/// Selects which codegen tier the JIT lane uses. Tier-1 is the
/// copy-and-patch baseline (default for warm code on Unix `x86_64`/`aarch64`);
/// Tier-2 is the Cranelift optimizing backend on 64-bit CPUs or the WebAssembly 2.0 + SIMD128
/// backend (`Tier2Wasm`) on `wasm32`.
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeTier {
    /// Tier-1 copy-and-patch (offline, patch-free stencils).
    Tier1Cnp,
    /// Tier-2 Cranelift optimizing codegen (M1c).
    Tier2Cranelift,
    /// Tier-2 WebAssembly 2.0 + SIMD128 dynamic JIT codegen (`wasm32`).
    Tier2Wasm,
}

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
#[inline]
pub(super) const fn use_out_ptr_ret_abi() -> bool {
    #[cfg(target_family = "wasm")]
    {
        true
    }
    #[cfg(not(target_family = "wasm"))]
    {
        crate::jit::backend::cranelift::USE_OUT_PTR_RET_ABI
    }
}

mod unwind;
pub use unwind::{ReturnAddressRewriter, ReturnFrameDeoptInfo, ReturnFrameUnwinder};
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
mod store_safety;

// --- Cached native code ------------------------------------------------------

/// The result of invoking a cached native unit: either it produced a marshaled JS
/// value, or it took the out-of-band overflow-bail sentinel (a clean whole-unit
/// deopt request).
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
#[derive(Debug, Clone)]
pub enum NativeOutcome {
    /// The unit ran to completion and produced this value.
    Ran(NormValue),
    /// The unit took its bail trampoline (bit-63 sentinel): the interpreter owns
    /// the value.
    Bailed,
    /// Mid-function deoptimization resume target with fine-grained state metadata.
    DeoptResume { bytecode_offset: u32, info: crate::jit::deopt::DeoptInfo },
    /// Lazy return-frame deoptimization during stack unwinding.
    LazyReturnDeopt(ReturnFrameDeoptInfo),
}

/// How a native unit's completion value is marshaled back to a [`NormValue`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReturnKind {
    /// 32-bit integer scalar (zero-extended in RAX/W0).
    I32,
    /// Boolean scalar (low bit in RAX/W0).
    Bool,
    /// 64-bit float scalar (in XMM0/D0 or x1).
    F64,
    /// Immediate `undefined` scalar completion (no heap root).
    Undefined,
    /// Immediate `null` scalar completion (no heap root).
    Null,
    /// Async Promise resolving to a 32-bit integer scalar.
    AsyncPromiseI32,
    /// Async Promise resolving to a 64-bit float scalar.
    AsyncPromiseF64,
    /// Boxed heap value (requires whole-unit bail).
    Val,
}

/// One published native compilation of a `(unit_id, tier)` pair.
///
/// The cache entry OWNS the [`crate::jit::backend::ExecutableSlabSlot`], which keeps the pooled
/// W^X slab RX mapping and forward-edge CFI handle alive for the entry's lifetime.
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
pub struct CachedCode {
    /// Owns the pooled W^X RX slab slot `entry` points into on native 64-bit targets.
    #[cfg(not(target_family = "wasm"))]
    _slot: crate::jit::backend::ExecutableSlabSlot,
    /// Owns the live `__indirect_function_table` slot on `wasm32`.
    #[cfg(target_family = "wasm")]
    _wasm_slot: cit::wasm::WasmJitSlot,
    /// Encoded `.wasm` byte length for cache byte-budget accounting on `wasm32`.
    #[cfg(target_family = "wasm")]
    wasm_code_len: usize,
    /// The RX entry point (or Wasm table index cast to pointer) of the published unit.
    entry: *const u8,
    /// Number of IR entry parameters accepted before any trailing `out_ret` pointer.
    param_count: u8,
    /// Bitmask of unguarded `I32 | Bool` entry parameters (`bit i` set for param `i < 6`).
    param_i32_mask: u8,
    /// How the [`NativeRet`] completion is marshaled back to a [`NormValue`].
    ret_kind: ReturnKind,
    /// The exact source this unit was compiled from. [`unit_id`] is a 64-bit hash,
    /// so two DISTINCT sources could (with ~2^-64 probability, or a crafted
    /// collision) share an id; storing the source lets the cache VERIFY content
    /// equality on every hit and recompile on mismatch, so a collision can never
    /// dispatch the wrong source's native code. Cheap (a small owned string).
    src: String,
    /// M7 Phase-1 (Option B) verified bail provenance: the entry-granular GC root
    /// provenance of this unit, cross-checked against the IR-derived live sets at
    /// publish time (see [`crate::jit::deopt::BailMap::from_emitted`]). Consulted at the
    /// native-return boundary in [`CachedCode::call`] to justify the empty-root collect
    /// from verified data rather than a bare invariant comment.
    bailmap: crate::jit::deopt::BailMap,
    /// A content hash of the emitted machine code (M7 Phase-1 Option B). A republish
    /// recompiles the unit against the advanced proof cache; comparing this hash tells
    /// whether a late-landing proof actually changed the code. Identical code => no swap
    /// (no RX-mapping churn); a differing hash => the newly-optimized unit is swapped in
    /// for subsequent invocations. See [`TieringRuntime::republish_if_proof_advanced`].
    code_hash: u64,
    /// Callee body-unit slab slots (M-CALLS P1) on native targets.
    #[cfg(not(target_family = "wasm"))]
    _callee_slots: Vec<crate::jit::backend::ExecutableSlabSlot>,
    /// Side-table mapping native bail offsets to fine-grained deopt metadata.
    pub deopt_table: crate::jit::deopt::DeoptTable,
    /// True if the compiled native unit or any of its callees may allocate on the GC heap.
    may_allocate: bool,
    /// True if once any `StoreRaw` executes, no subsequent instruction or loop budget can bail.
    raw_stores_bailout_free: bool,
    /// True if executing this native unit may read or mutate the thread-local `ExecBudget`.
    uses_tls_budget: bool,
    /// Snapshot ID for any custom object shapes (`shape_id >= 2`) baked into this unit.
    shape_schema_id: u64,
    /// Custom object shape descriptors installed into TLS before running on another thread/runtime.
    shape_snapshot: Arc<[crate::value::shape::ShapeSchemaEntry]>,
}

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x"
))]
impl Drop for CachedCode {
    fn drop(&mut self) {
        if !self._callee_slots.is_empty() {
            crate::jit::backend::ExecutableSlabSlot::drop_batch(std::mem::take(
                &mut self._callee_slots,
            ));
        }
    }
}

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
// SAFETY: `CachedCode` holds `entry` pointing into an immutable process-global W^X RX slab slot
// or Wasm table slot kept alive by `_slot`/`_wasm_slot` (`Send + Sync`).
unsafe impl Send for CachedCode {}
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
// SAFETY: `CachedCode` only holds immutable metadata and process-global W^X / Wasm slots.
unsafe impl Sync for CachedCode {}

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
impl CachedCode {
    /// Returns the raw RX entry point pointer (or Wasm table index) of the compiled unit.
    #[must_use]
    pub fn entry(&self) -> *const u8 {
        self.entry
    }

    /// Returns `true` if this compiled native unit (or any callee) may allocate on the GC heap.
    #[must_use]
    pub(crate) const fn may_allocate(&self) -> bool {
        self.may_allocate
    }

    /// Returns `true` if once any `StoreRaw` executes, no reachable instruction or loop budget can bail.
    #[must_use]
    pub(crate) const fn raw_stores_bailout_free(&self) -> bool {
        self.raw_stores_bailout_free
    }

    /// Estimates the total resident byte footprint owned by this compiled artifact across W^X
    /// executable slab slots (or `.wasm` bytes), bail/deopt metadata, source tag, and
    /// custom shape snapshots.
    #[must_use]
    pub fn footprint_bytes(&self) -> usize {
        #[cfg(not(target_family = "wasm"))]
        let code_bytes = {
            let callee_bytes: usize = self
                ._callee_slots
                .iter()
                .map(crate::jit::backend::ExecutableSlabSlot::footprint_bytes)
                .sum();
            self._slot.footprint_bytes().saturating_add(callee_bytes)
        };
        #[cfg(target_family = "wasm")]
        let code_bytes = self.wasm_code_len;
        let shape_bytes = self
            .shape_snapshot
            .len()
            .saturating_mul(core::mem::size_of::<crate::value::shape::ShapeSchemaEntry>());
        core::mem::size_of::<Self>()
            .saturating_add(code_bytes)
            .saturating_add(self.bailmap.footprint_bytes())
            .saturating_add(self.deopt_table.footprint_bytes())
            .saturating_add(self.src.capacity())
            .saturating_add(shape_bytes)
    }

    /// Invokes the cached native unit, marshals its result, then runs the M4.2
    /// mark-sweep collector at the native-execution boundary (a GC safepoint where
    /// no root survives — see [`crate::value::collect`]).
    pub fn call(&self) -> NativeOutcome {
        use crate::jit::backend::BAIL_SENTINEL;

        crate::value::shape::ensure_schema_installed(self.shape_schema_id, &self.shape_snapshot);
        let _budget = crate::jit::exec_budget::ExecBudgetGuard::enter();

        let ret = if use_out_ptr_ret_abi() {
            let mut out = NativeRet::default();
            // SAFETY: `self.entry` is a live W^X RX or Wasm table entry owned by `self` using the
            // trailing `out_ret: *mut NativeRet` ABI for zero-arg whole-script units.
            let native: extern "C" fn(*mut NativeRet) = unsafe { std::mem::transmute(self.entry) };
            native(&raw mut out);
            out
        } else {
            // SAFETY: `self.entry` is a live W^X RX entry point owned by `self._slot` using the
            // Unix SysV/AAPCS64 dual-register `NativeRet` ABI.
            let native: extern "C" fn() -> NativeRet = unsafe { std::mem::transmute(self.entry) };
            native()
        };

        // Marshal the dual-register return into an outcome FIRST, then collect.
        let outcome = if ret.status & BAIL_SENTINEL != 0 {
            let native_offset = (ret.status & !BAIL_SENTINEL) as u32;
            if let Some(info) = self.deopt_table.lookup(native_offset) {
                if crate::is_debug_deopt_enabled() {
                    eprintln!(
                        "RUNTIME DEOPT EXECUTED at offset 0x{:x} ({}): kind={:?}, bytecode_offset={}",
                        native_offset, native_offset, info.deopt_kind, info.bytecode_offset
                    );
                }
                NativeOutcome::DeoptResume {
                    bytecode_offset: info.bytecode_offset,
                    info: info.clone(),
                }
            } else {
                if crate::is_debug_deopt_enabled() {
                    eprintln!("DEOPT at offset {}: unknown bail", native_offset);
                }
                NativeOutcome::Bailed
            }
        } else {
            match self.ret_kind {
                // Low 32 bits hold the wrapping i32 result; JS Numbers are f64.
                ReturnKind::I32 => {
                    NativeOutcome::Ran(NormValue::Number(f64::from(ret.status as u32 as i32)))
                }
                // The comparison lowering returns 0/1 in the status low byte.
                ReturnKind::Bool => NativeOutcome::Ran(NormValue::Bool(ret.status & 1 != 0)),
                // f64 completions ride the SSE/x1 eightbyte verbatim.
                ReturnKind::F64 => NativeOutcome::Ran(NormValue::Number(ret.fp)),
                ReturnKind::Undefined => NativeOutcome::Ran(NormValue::Undefined),
                ReturnKind::Null => NativeOutcome::Ran(NormValue::Null),
                ReturnKind::AsyncPromiseI32 => {
                    let num = ret.status as u32 as i32;
                    NativeOutcome::Ran(NormValue::Object(format!("Promise {{ {num} }}")))
                }
                ReturnKind::AsyncPromiseF64 => {
                    let num = ret.fp;
                    NativeOutcome::Ran(NormValue::Object(format!("Promise {{ {num} }}")))
                }
                // A whole-array-literal completion is a `Val` (its ObjHeader* rides
                // the status eightbyte in RAX); the marshaler deopts it so the
                // interpreter owns the authoritative boxed result. Scalar `arr[i]`
                // reads complete as i32/f64/bool and are marshaled above.
                ReturnKind::Val => NativeOutcome::Bailed,
            }
        };

        // GC SAFEPOINT — the native-execution boundary. `native()` has fully
        // returned, so no native frame is live to hold a root, and (the binding
        // escape invariant) no boajit heap object escapes this unit as a LIVE
        // completion: an object `Val`/`Ptr` completion Bails above (its ObjHeader*
        // is discarded, never dereferenced) and a scalar completion carries no
        // pointer. The surviving-root set is therefore provably EMPTY, so an
        // empty-root mark-sweep reclaims every object this unit allocated with zero
        // use-after-free risk.
        debug_assert_eq!(
            self.bailmap.resume(),
            crate::jit::deopt::ResumeTarget::WholeUnitEntry,
            "Option B is entry-granular: the only resume target is a whole-unit re-run",
        );
        debug_assert!(
            self.bailmap.safepoint_offsets_are_ascending(),
            "bail provenance corrupt: emitted safepoint code offsets are not strictly ascending",
        );
        #[cfg(debug_assertions)]
        {
            let boundary_roots =
                self.bailmap.boundary_surviving_roots(matches!(outcome, NativeOutcome::Ran(_)));
            assert!(
                boundary_roots.is_empty(),
                "GC invariant violated: a heap object escaped a native unit as a live \
                 completion; the boundary collect(&[]) would free a still-referenced \
                 object. Thread the escaping object in as a GC root before collecting."
            );
        }
        // SAFETY: per the verified bail provenance above, no live object survives this
        // boundary, so collecting with an empty root set frees only unreachable garbage.
        // Skip the thread-local GC arena borrow + sweep when the unit and its callees
        // contain zero heap-allocating instructions (`!self.may_allocate`).
        if self.may_allocate {
            // SAFETY: Per the verified bail provenance above, no live heap object escapes this boundary.
            unsafe { crate::value::collect(&[]) };
        }

        outcome
    }

    /// Adapts [`CachedCode::call`] to the `Option<NormValue>` contract used by
    /// [`crate::differential::with_native_tier`] (`None` == clean deopt / bail).
    pub(crate) fn call_option(&self) -> Option<NormValue> {
        match self.call() {
            NativeOutcome::Ran(v) => Some(v),
            NativeOutcome::Bailed
            | NativeOutcome::DeoptResume { .. }
            | NativeOutcome::LazyReturnDeopt(_) => None,
        }
    }
}

// --- Per-arch compilation ----------------------------------------------------

/// A content hash of a unit's emitted machine code (M7 Phase-1 Option B). Used only
/// to compare a republished unit against the currently-cached one: an advanced proof
/// that does not touch THIS unit yields byte-identical code (equal hash => no swap),
/// while one that authorizes a new guard elision yields different code (=> swap in the
/// faster unit for subsequent invocations). Collision-resistance is irrelevant here —
/// a spurious equal hash would only skip a beneficial swap, never dispatch wrong code
/// (source identity is verified separately via [`CachedCode::src`]).
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
fn hash_emitted_code(code: &[u8]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    code.hash(&mut hasher);
    hasher.finish()
}

/// Resolves a freshly-published native entry through the TYPE-CHECKED CFI path
/// ([`CodePointerTable::get_code_ptr_typed`](crate::sandbox::CodePointerTable::get_code_ptr_typed)),
/// enforcing that the handle's forward-edge tag is
/// [`FunctionKind::JitEntry`](crate::sandbox::FunctionKind::JitEntry) — the kind
/// every production publish mints today.
#[cfg(all(
    test,
    any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "s390x"
    )
))]
fn resolve_native_entry_typed(
    cpt: &Mutex<crate::sandbox::CodePointerTable>,
    handle: crate::sandbox::CodePointerHandle,
) -> Option<*const u8> {
    cpt.lock().get_code_ptr_typed(handle, crate::sandbox::FunctionKind::JitEntry)
}

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x"
))]
fn prepare_patched_code_bytes(
    emitted: &crate::jit::backend::EmittedCode,
) -> Option<std::borrow::Cow<'_, [u8]>> {
    if emitted.holes.is_empty() {
        Some(std::borrow::Cow::Borrowed(emitted.code.as_slice()))
    } else {
        let mut patched = emitted.code.clone();
        crate::jit::backend::apply_fixups(&mut patched, &emitted.holes).ok()?;
        Some(std::borrow::Cow::Owned(patched))
    }
}

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x"
))]
fn publish_emitted_to_slab(
    emitted: &crate::jit::backend::EmittedCode,
) -> Option<(crate::jit::backend::ExecutableSlabSlot, *const u8)> {
    let bytes = prepare_patched_code_bytes(emitted)?;
    let slot = crate::jit::backend::ExecutableSlabSlot::new(&bytes).ok()?;
    let entry = slot.resolve_verified()?;
    Some((slot, entry))
}

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x"
))]
fn publish_emitted_batch_to_slab(
    batch: &[(crate::jit::ir::CalleeId, crate::jit::backend::EmittedCode)],
) -> Option<Vec<(crate::jit::ir::CalleeId, crate::jit::backend::ExecutableSlabSlot, *const u8)>> {
    let mut prepared: Vec<std::borrow::Cow<'_, [u8]>> = Vec::with_capacity(batch.len());
    for (_, em) in batch {
        prepared.push(prepare_patched_code_bytes(em)?);
    }
    let refs: Vec<&[u8]> = prepared.iter().map(std::borrow::Cow::as_ref).collect();
    let slots = crate::jit::backend::ExecutableSlabSlot::new_batch(&refs).ok()?;
    let mut out = Vec::with_capacity(slots.len());
    for ((cid, _), slot) in batch.iter().zip(slots) {
        let entry = slot.resolve_verified()?;
        out.push((*cid, slot, entry));
    }
    Some(out)
}

fn resolve_return_kind_and_completion_ty(
    lowered: &crate::jit::ir_lower::LoweredScript,
) -> (ReturnKind, crate::jit::ir::IrType) {
    if lowered.is_async_promise {
        match lowered.async_promise_inner_ty {
            Some(crate::jit::ir::IrType::F64) => {
                (ReturnKind::AsyncPromiseF64, crate::jit::ir::IrType::F64)
            }
            _ => (ReturnKind::AsyncPromiseI32, crate::jit::ir::IrType::I32),
        }
    } else {
        match lowered.func.value_type(lowered.ret) {
            crate::jit::ir::IrType::I32 => (ReturnKind::I32, crate::jit::ir::IrType::I32),
            crate::jit::ir::IrType::Bool => (ReturnKind::Bool, crate::jit::ir::IrType::Bool),
            crate::jit::ir::IrType::F64 => (ReturnKind::F64, crate::jit::ir::IrType::F64),
            crate::jit::ir::IrType::Val | crate::jit::ir::IrType::Ptr(_) => {
                match lowered.func.node(lowered.ret).map(|n| n.op) {
                    Some(crate::jit::ir::OpCode::ConstUndefined) => {
                        (ReturnKind::Undefined, crate::jit::ir::IrType::I32)
                    }
                    Some(crate::jit::ir::OpCode::ConstNull) => {
                        (ReturnKind::Null, crate::jit::ir::IrType::I32)
                    }
                    _ => (ReturnKind::Val, crate::jit::ir::IrType::Val),
                }
            }
        }
    }
}

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
fn func_may_allocate(func: &crate::jit::ir::IrFunction, tier: NativeTier) -> bool {
    use crate::jit::ir::{effect_of, ConstValue, Effect, OpCode};
    const MAX_STACK_ALLOC_SLOTS: i32 = crate::jit::backend::MAX_STACK_ALLOC_SLOTS as i32;
    let is_tier2 = tier == NativeTier::Tier2Cranelift;
    func.blocks().iter().any(|block| {
        block.insts().iter().any(|&inst_id| {
            func.node(inst_id).is_some_and(|node| {
                if node.op == OpCode::CallDirect {
                    return false;
                }
                let is_typed_array = func.alloc_shape_id(inst_id).is_some_and(|s| {
                    crate::value::TypedArrayKind::from_shape_id(s.as_u32()).is_some()
                });
                if is_tier2
                    && node.op == OpCode::Alloc
                    && !is_typed_array
                    && func.is_alloc_non_escaping(inst_id)
                    && matches!(
                        func.const_value(node.operands()[0]),
                        Some(ConstValue::I32(c)) if (0..=MAX_STACK_ALLOC_SLOTS).contains(&c)
                    )
                {
                    return false;
                }
                effect_of(node.op) == Effect::MayGC
            })
        })
    })
}

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
fn lowered_unit_may_allocate(
    lowered: &crate::jit::ir_lower::LoweredScript,
    tier: NativeTier,
    callee_tiers: &std::collections::HashMap<crate::jit::ir::CalleeId, NativeTier>,
) -> bool {
    func_may_allocate(&lowered.func, tier)
        || lowered.callees.iter().any(|(cid, callee)| {
            let actual_tier = callee_tiers.get(cid).copied().unwrap_or(tier);
            func_may_allocate(callee, actual_tier)
        })
}

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x"
))]
pub(super) fn emit_tier1_cnp(
    func: &crate::jit::ir::IrFunction,
) -> Option<crate::jit::backend::EmittedCode> {
    #[cfg(all(target_arch = "x86_64", unix))]
    {
        use crate::jit::backend::x86_64::X86_64CnpBackend;
        use crate::jit::backend::CodegenBackend;
        X86_64CnpBackend::new().emit(func).ok()
    }
    #[cfg(all(target_arch = "aarch64", unix))]
    {
        use crate::jit::backend::aarch64::Aarch64CnpBackend;
        use crate::jit::backend::CodegenBackend;
        Aarch64CnpBackend::new().emit(func).ok()
    }
    #[cfg(not(any(all(target_arch = "x86_64", unix), all(target_arch = "aarch64", unix))))]
    {
        let _ = func;
        None
    }
}

/// Compiles `src` for the host target using `tier`, publishes it via the shared W^X slab or Wasm
/// JIT table path, and returns a [`CachedCode`] entry — or `None` if `tier` is unavailable on this
/// OS/CPU or the program lies outside the backend's subset.
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
pub fn publish_native(src: &str, tier: NativeTier) -> Option<CachedCode> {
    let lowered = crate::jit::ir_lower::lower_script_i32(src).ok()?;
    let schema = crate::value::shape::snapshot_custom_shapes();
    cache::publish_lowered_native(lowered, src.to_string(), tier, schema)
}

/// Compiles `src` with the x86-64 native pipeline (`Tier1Cnp` on Unix SysV, `Tier2Cranelift` on
/// Unix and Windows), publishes it via the shared W^X path, and returns a cache entry.
#[cfg(target_arch = "x86_64")]
pub fn publish_native_x86(src: &str, tier: NativeTier) -> Option<CachedCode> {
    publish_native(src, tier)
}

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x"
))]
mod callees;
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x"
))]
use callees::{compile_native_callees, compute_callee_escape_summaries};

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x"
))]
fn emit_native_main_unit(
    lowered: &mut crate::jit::ir_lower::LoweredScript,
    tier: NativeTier,
) -> Option<crate::jit::backend::EmittedCode> {
    use crate::jit::backend::cranelift::CraneliftBackend;
    use crate::jit::backend::CodegenBackend;
    use crate::jit::verifier::{discharge_all_obligations, proof_cache};

    match tier {
        NativeTier::Tier1Cnp => emit_tier1_cnp(&lowered.func),
        NativeTier::Tier2Cranelift => {
            if !CraneliftBackend::new().supports_function(&lowered.func) {
                return None;
            }
            let callee_summaries = compute_callee_escape_summaries(lowered);
            let mut opt_func = lowered.func.clone();
            crate::jit::opt::optimize_function_with_callees(&mut opt_func, &callee_summaries);
            discharge_all_obligations(&mut opt_func, proof_cache());
            crate::jit::opt::sra_phi::propagate_heap_shape_and_non_null_provenance_with_callees(
                &mut opt_func,
                &callee_summaries,
            );
            crate::jit::opt::sra_provenance::propagate_closed_world_unit_field_types(
                &mut opt_func,
                &lowered.callees,
            );
            crate::jit::opt::sanitize_array_type_provenance(&mut opt_func, &callee_summaries);
            crate::jit::opt::sra_phi::mark_non_escaping_stack_allocs(
                &mut opt_func,
                &callee_summaries,
            );
            match CraneliftBackend::new().emit(&opt_func) {
                Ok(code) => {
                    lowered.func = opt_func;
                    Some(code)
                }
                Err(opt_err) => {
                    if crate::is_debug_deopt_enabled() {
                        eprintln!("cit-js: Tier-2 emit on optimized IR failed ({opt_err}); retrying unoptimized");
                    }
                    match CraneliftBackend::new().emit(&lowered.func) {
                        Ok(code) => Some(code),
                        Err(raw_err) => {
                            if crate::is_debug_deopt_enabled() {
                                eprintln!("cit-js: Tier-2 emit fallback failed: {raw_err}");
                            }
                            None
                        }
                    }
                }
            }
        }
        NativeTier::Tier2Wasm => None,
    }
}

/// Host tier compilation: maps a [`JitTier`] to its concrete backend and
/// publishes. Returns `None` (capability miss) if that backend cannot emit `src`.
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
fn compile_tier(src: &str, tier: JitTier) -> Option<CachedCode> {
    let native_tier = match tier {
        #[cfg(target_family = "wasm")]
        JitTier::Tier1Baseline | JitTier::Tier2Optimized => NativeTier::Tier2Wasm,
        #[cfg(not(target_family = "wasm"))]
        JitTier::Tier1Baseline => NativeTier::Tier1Cnp,
        #[cfg(not(target_family = "wasm"))]
        JitTier::Tier2Optimized => NativeTier::Tier2Cranelift,
        // Tier-0 is the interpreter; it is never compiled.
        JitTier::Tier0Interpreter => return None,
    };
    crate::jit::with_compile_stack(|| publish_native(src, native_tier))
}

/// The fail-closed native tier chain for a requested tier.
///
/// On Unix `x86_64` and Unix `aarch64`, warm code runs on Tier-1 CNP and hot code attempts
/// Tier-2 Cranelift with Tier-1 CNP fallback. On Windows (`x86_64`/`aarch64`), `riscv64`,
/// `s390x`, and `wasm32`, warm and hot code promote directly to Tier-2 (`Cranelift` / `Wasm`).
#[cfg(any(all(target_arch = "x86_64", unix), all(target_arch = "aarch64", unix)))]
pub(crate) fn tier_chain(requested: JitTier) -> &'static [JitTier] {
    match requested {
        JitTier::Tier2Optimized => &[JitTier::Tier2Optimized, JitTier::Tier1Baseline],
        _ => &[JitTier::Tier1Baseline],
    }
}

/// Fail-closed Tier-2-direct tier chain for Windows (`x86_64`/`aarch64`), `riscv64`, `s390x`,
/// and `wasm32`.
#[cfg(all(
    any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "s390x",
        target_family = "wasm"
    ),
    not(any(all(target_arch = "x86_64", unix), all(target_arch = "aarch64", unix)))
))]
pub(crate) fn tier_chain(requested: JitTier) -> &'static [JitTier] {
    match requested {
        JitTier::Tier1Baseline | JitTier::Tier2Optimized => &[JitTier::Tier2Optimized],
        JitTier::Tier0Interpreter => &[],
    }
}

// --- Per-unit dynamic state --------------------------------------------------

/// One tier's published unit plus the proof-cache generation it has been reconciled
/// against (M7 Phase-1 Option B). When the global proof-cache generation advances past
/// `proof_gen` (a safety proof landed AFTER this unit was published), the unit's next
/// invocation republishes it against the advanced cache and atomically swaps `code`.
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
struct CacheSlot {
    /// The currently-published unit for this tier. Cloned out to each caller; a republish
    /// swaps this pointer under the units lock, so an in-flight caller keeps its old clone
    /// (entry-granular: no mid-execution code transfer).
    code: Arc<CachedCode>,
    /// The proof-cache generation this slot has been reconciled against.
    proof_gen: u64,
}

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
pub(crate) type PendingTier2Ir = (
    Arc<str>,
    crate::jit::ir_lower::LoweredScript,
    (u64, Arc<[crate::value::shape::ShapeSchemaEntry]>),
);

/// Per-unit tiering state: inline zero-allocation 2-slot published-code cache,
/// capability-miss bitmask, consecutive-deopt counter, and blocklist flag.
#[derive(Default)]
struct UnitState {
    /// Exact source string for which `unsupported_mask` / `blocklisted` / `consecutive_deopts`
    /// were recorded, preventing 64-bit `unit_id` hash collisions from poisoning unrelated scripts.
    src: Option<std::sync::Arc<str>>,
    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "s390x",
        target_family = "wasm"
    ))]
    tier1: Option<CacheSlot>,
    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "s390x",
        target_family = "wasm"
    ))]
    tier2: Option<CacheSlot>,
    /// Pre-lowered IR captured during Tier-1 compilation and consumed once on Tier-2 promotion
    /// so `Tier1 -> Tier2` never re-parses or re-lowers identical JavaScript source.
    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "s390x",
        target_family = "wasm"
    ))]
    pending_tier2_ir: Option<PendingTier2Ir>,
    /// Bitmask of tiers known to be unsupported (`1 << 0` = Tier1, `1 << 1` = Tier2).
    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "s390x",
        target_family = "wasm"
    ))]
    unsupported_mask: u8,
    /// Consecutive whole-unit deopts; reset on any successful native run.
    consecutive_deopts: usize,
    /// Once blocklisted, the unit is interpreter-only (compile→bail thrash bound).
    blocklisted: bool,
}

impl UnitState {
    #[inline]
    fn matches_src(&self, src: &str) -> bool {
        self.src.as_deref() == Some(src)
    }

    #[inline]
    fn bind_src(&mut self, src: &str) {
        if self.src.as_deref() != Some(src) {
            self.src = Some(std::sync::Arc::from(src));
            self.consecutive_deopts = 0;
            self.blocklisted = false;
            #[cfg(any(
                target_arch = "x86_64",
                target_arch = "aarch64",
                target_arch = "riscv64",
                target_arch = "s390x",
                target_family = "wasm"
            ))]
            {
                self.unsupported_mask = 0;
                self.clear_cache();
            }
        }
    }
}

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
impl UnitState {
    #[inline]
    const fn tier_bit(tier: JitTier) -> u8 {
        match tier {
            JitTier::Tier0Interpreter => 0,
            JitTier::Tier1Baseline => 1 << 0,
            JitTier::Tier2Optimized => 1 << 1,
        }
    }

    #[inline]
    fn is_unsupported(&self, tier: JitTier) -> bool {
        (self.unsupported_mask & Self::tier_bit(tier)) != 0
    }

    #[inline]
    fn mark_unsupported(&mut self, tier: JitTier) {
        self.unsupported_mask |= Self::tier_bit(tier);
    }

    #[inline]
    fn slot(&self, tier: JitTier) -> Option<&CacheSlot> {
        match tier {
            JitTier::Tier1Baseline => self.tier1.as_ref(),
            JitTier::Tier2Optimized => self.tier2.as_ref(),
            JitTier::Tier0Interpreter => None,
        }
    }

    #[inline]
    fn slot_mut(&mut self, tier: JitTier) -> Option<&mut CacheSlot> {
        match tier {
            JitTier::Tier1Baseline => self.tier1.as_mut(),
            JitTier::Tier2Optimized => self.tier2.as_mut(),
            JitTier::Tier0Interpreter => None,
        }
    }

    #[inline]
    fn set_slot(&mut self, tier: JitTier, slot: CacheSlot) {
        match tier {
            JitTier::Tier1Baseline => self.tier1 = Some(slot),
            JitTier::Tier2Optimized => {
                self.pending_tier2_ir = None;
                self.tier2 = Some(slot);
            }
            JitTier::Tier0Interpreter => {}
        }
    }

    #[inline]
    fn clear_cache(&mut self) {
        self.tier1 = None;
        self.tier2 = None;
        self.pending_tier2_ir = None;
    }
}

pub(crate) mod cache;
pub use cache::{
    clear_shared_compile_cache, compile_cached, compile_uncached,
    shared_compile_cache_resident_bytes, shared_compile_cache_stats,
};
mod runtime;
pub use runtime::*;
#[cfg(test)]
mod runtime_tests;
