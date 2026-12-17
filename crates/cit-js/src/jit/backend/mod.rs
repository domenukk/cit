//! Tier-1 native codegen backend seam (M1b).
//!
//! This module owns the **swappable codegen contract** and the **W^X execution
//! mechanism** that every backend publishes code through. It is split into
//! two orthogonal responsibilities:
//!
//!  * [`CodegenBackend`] — turns backend-neutral [`IrFunction`] SSA into raw
//!    machine-code bytes + relocation/metadata ([`EmittedCode`]). A backend
//!    **only emits bytes**: it MUST NOT `mmap`, set page permissions, or register
//!    executable pointers. This keeps the Tier-1 copy-and-patch (CNP) backend and
//!    a future Tier-2 (Cranelift) backend interchangeable behind one trait, and
//!    keeps all page-permission authority in the allocator (below).
//!  * [`ExecAllocator`] — the ONLY component allowed to create executable memory.
//!    It implements the dual-mapping W^X mechanism: a writable **RW alias** for
//!    emission and a *separate* executable **RX view** of the same physical
//!    pages, such that **no page is ever simultaneously writable and executable**
//!    (`W^X`). The mandatory [`ExecAllocator::finalize_code`] hook performs
//!    architecture-specific cache maintenance before code is run.
//!
//! The [`publish`] free function ties them together: emit → `alloc` RW → copy →
//! `finalize` (drop RW, expose RX, `finalize_code`, register in the CPT).
//!
//! # M5 extension seams (do NOT implement hardening here)
//!
//! M1b owns only the *mechanism*. M5 layers hardening on top and MUST be able to
//! do so **without reworking this interface**. The seams left for M5 are:
//!
//!  * [`AllocParams`] — an extensible (`#[non_exhaustive]`, `Default`) knob struct
//!    threaded through [`ExecAllocator::alloc`]. M5 adds guard-page insertion and
//!    OOB-sandbox placement fields here; existing callers using
//!    `AllocParams::default()` keep compiling.
//!  * [`CodeRegistrar`] — CPT registration is routed through this trait object
//!    rather than hardwired, so M5 can swap in a type-tagged-handle CFI registrar
//!    (forward-edge control-flow integrity) without touching the allocator.
//!
//! No hardening (guard pages, blinding, SLH, BTI/PAC/CET, OOB-sandbox placement)
//! is implemented in M1b; the allocator fails **closed** on any hardening request
//! it cannot yet honor (see [`AllocParams`]).

pub use cit::alloc;
#[cfg(not(target_family = "wasm"))]
pub use cit::{ffi, slab};
pub mod patch;
pub mod wasm;

#[cfg(target_arch = "x86_64")]
pub mod x86_64;

// Tier-2 optimizing backend (M1c). Available on all 64-bit Cranelift-supported CPUs.
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x"
))]
pub mod cranelift;

#[cfg(target_arch = "aarch64")]
pub mod aarch64;

use std::collections::{HashMap, HashSet};

use crate::jit::ir::{
    effect_of, BlockId, Effect, EntryGuard, HoleRole, IrFunction, IrType, OpCode, Terminator,
    ValueId,
};

pub use alloc::{AllocError, AllocParams, CodeRegistrar, CptRegistrar};
#[cfg(not(target_family = "wasm"))]
pub use alloc::{CodeBuf, ExecAllocator, MemfdExecAllocator};
pub use patch::{apply_fixups, PatchError};
#[cfg(not(target_family = "wasm"))]
pub use slab::{ExecutableSlabSlot, JitPageArena, SLAB_SIZE, SLOT_ALIGN};

/// The concrete instruction-set architecture a backend/allocator targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TargetArch {
    /// x86-64 (SysV on Unix, Win64 on Windows).
    X86_64,
    /// AArch64 (AAPCS64 on Unix, ARM64 ABI on Windows).
    Aarch64,
    /// 64-bit RISC-V (LP64D).
    Riscv64,
    /// 64-bit IBM Z / s390x.
    S390x,
    /// 32-bit WebAssembly 2.0 + SIMD128 (`wasm32-unknown-unknown` / `wasm32-wasip1`).
    Wasm32,
}

/// The host architecture this crate was compiled for.
#[cfg(target_arch = "x86_64")]
pub const HOST_ARCH: TargetArch = TargetArch::X86_64;
/// The host architecture this crate was compiled for.
#[cfg(target_arch = "aarch64")]
pub const HOST_ARCH: TargetArch = TargetArch::Aarch64;
/// The host architecture this crate was compiled for.
#[cfg(target_arch = "riscv64")]
pub const HOST_ARCH: TargetArch = TargetArch::Riscv64;
/// The host architecture this crate was compiled for.
#[cfg(target_arch = "s390x")]
pub const HOST_ARCH: TargetArch = TargetArch::S390x;
/// The host architecture this crate was compiled for.
#[cfg(target_family = "wasm")]
pub const HOST_ARCH: TargetArch = TargetArch::Wasm32;

impl TargetArch {
    /// The architecture of the running host.
    #[must_use]
    pub fn host() -> Self {
        HOST_ARCH
    }
}

/// Identifies which codegen backend produced a [`CompiledFn`]/[`EmittedCode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BackendId {
    /// Tier-1 copy-and-patch (offline-generated, arch-parameterized stencils).
    Cnp,
    /// Tier-2 Cranelift optimizing codegen (see [`cranelift`]).
    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "s390x"
    ))]
    Cranelift,
    /// Tier-2 WebAssembly 2.0 + SIMD128 dynamic JIT codegen (see [`wasm`]).
    Wasm,
}

impl BackendId {
    /// A stable human-readable name.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            BackendId::Cnp => "cnp",
            #[cfg(any(
                target_arch = "x86_64",
                target_arch = "aarch64",
                target_arch = "riscv64",
                target_arch = "s390x"
            ))]
            BackendId::Cranelift => "cranelift",
            BackendId::Wasm => "wasm",
        }
    }
}

/// Native JIT execution completion record: `status` carries the i32/bool/ptr payload or bit-63
/// [`BAIL_SENTINEL`] on deopt, and `fp` carries an `f64` completion payload.
///
/// On Unix `x86_64` (SysV) and Unix `aarch64` (AAPCS64), this travels in dual return registers
/// (`{RAX, XMM0}` / `{x0, x1}`). On Windows (`x86_64` / `aarch64`) and non-`x86_64`/`aarch64`
/// 64-bit CPUs (`riscv64`, `s390x`), Tier-2 Cranelift receives a trailing `out_ret: *mut NativeRet`
/// parameter and stores both fields directly at [`NativeRet::STATUS_OFFSET`] and
/// [`NativeRet::FP_OFFSET`].
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct NativeRet {
    /// Status word (`0`/scalar/pointer payload, or bit-63 [`BAIL_SENTINEL`] on deopt).
    pub status: u64,
    /// Floating-point completion payload (`f64`).
    pub fp: f64,
}

impl NativeRet {
    /// Byte offset of `status` within [`NativeRet`].
    pub const STATUS_OFFSET: i32 = core::mem::offset_of!(Self, status) as i32;
    /// Byte offset of `fp` within [`NativeRet`].
    pub const FP_OFFSET: i32 = core::mem::offset_of!(Self, fp) as i32;
}

/// Out-of-band bail sentinel returned by a compiled function's bail trampoline
/// (IC-G, M1d). A supported whole-script function is called as `() -> u64`; a
/// successful i32/bool result is zero-extended into `RAX` and is therefore always
/// `< 2^32`, so **bit 63** can never be set by a real result. The overflow bail
/// trampoline sets bit 63, giving a collision-free out-of-band signal: the caller
/// treats any returned value with bit 63 set as "deopt to the interpreter".
pub const BAIL_SENTINEL: u64 = 1 << 63;

/// Why a backend could not emit code for a given IR function.
///
/// The backend fails **closed**: any op it has no stencil for, or any IR shape it
/// cannot lower, is rejected here rather than mis-compiled.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum BackendError {
    /// The backend has no lowering for this op (fail-closed; caller must deopt).
    #[error("backend has no lowering for op {0:?}")]
    UnsupportedOp(OpCode),
    /// The IR uses a control-flow/type shape the backend does not yet lower.
    #[error("backend cannot lower IR shape: {0}")]
    UnsupportedShape(&'static str),
}

// ---------------------------------------------------------------------------
// Relocation / metadata seam types (IC-E).
//
// M1b-1 lowers only PATCH-FREE ops, so `EmittedCode::holes` is empty and no
// `Fixup` is produced yet. These types are the interface M1b-2 (immediate
// patching) and M1d (guards/stackmaps) populate; each is exercised by a unit
// test below so nothing is dead.
// ---------------------------------------------------------------------------

/// Stable identifier of an immediate hole within an op's stencil.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HoleId(pub u32);

/// Where the value patched into a hole comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImmSource {
    /// A compile-time constant baked into the stencil.
    Const(u64),
    /// Deferred to another hole (chained patch); resolved by M1b-2.
    Hole(HoleId),
}

/// Symbolic target of a branch / PC-relative relocation, resolved to a concrete
/// address by the M1b-2 patcher. The `u32` is an index into the compilation's
/// symbol table (another compiled function, a runtime helper, or an
/// intra-function label); M1b-1 only models it — it emits no branches yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FixupTarget(pub u32);

/// An architecture-specific relocation the patcher applies to emitted bytes.
///
/// Arch-parameterized on purpose: the same logical immediate patches a single
/// contiguous slot on x86-64 but a set of 16-bit `MOVZ/MOVK` groups on AArch64.
/// This is the full IC-E relocation vocabulary (IC-E is binding); M1b-1 lowers
/// only PATCH-FREE ops so it produces none of these yet, but every variant is
/// exercised by a seam test so nothing is dead before M1b-2 attaches patch logic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fixup {
    /// x86-64 absolute immediate slot: `width` bytes at byte `offset`.
    X86AbsImm {
        /// Byte offset of the slot within the emitted function.
        offset: u32,
        /// Width of the immediate in bytes (e.g. 8 for `mov r64, imm64`).
        width: u8,
        /// Source of the value written into the slot.
        src: ImmSource,
    },
    /// AArch64 `MOVZ/MOVK` 16-bit unsigned-absolute immediate group
    /// (`group` in `0..=3` selects the 16-bit lane of the 64-bit immediate).
    AArch64MovwUabs {
        /// Byte offset of the instruction within the emitted function.
        offset: u32,
        /// Which 16-bit lane of the 64-bit immediate this instruction carries.
        group: u8,
        /// Source of the value written into the group.
        src: ImmSource,
    },
    /// AArch64 `BL` 26-bit PC-relative call (`±128 MiB`).
    Call26 {
        /// Byte offset of the `BL` instruction within the emitted function.
        offset: u32,
        /// Symbolic call target.
        target: FixupTarget,
    },
    /// AArch64 `B` 26-bit PC-relative unconditional jump (`±128 MiB`).
    Jump26 {
        /// Byte offset of the `B` instruction within the emitted function.
        offset: u32,
        /// Symbolic jump target.
        target: FixupTarget,
    },
    /// x86-64 32-bit PC-relative displacement (`call`/`jmp rel32`, RIP-relative).
    PcRel32 {
        /// Byte offset of the 4-byte displacement slot within the emitted function.
        offset: u32,
        /// Symbolic target the displacement is computed against.
        target: FixupTarget,
    },
    /// A slot holding an indirect entry pointer resolved through the Code Pointer
    /// Table (software forward-edge CFI): the patcher writes the CPT-resolved
    /// address for `handle`, never a raw embedded pointer.
    CptEntry {
        /// Byte offset of the pointer slot within the emitted function.
        offset: u32,
        /// CPT handle whose RX entry address is written into the slot.
        handle: crate::sandbox::CodePointerHandle,
    },
}

/// A resolved machine-code hole: an [`crate::jit::ir::HoleDesc`] bound to the
/// concrete emitted offset plus the [`Fixup`] that patches it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResolvedHole {
    /// Stable hole id (mirrors `HoleDesc::id`).
    pub id: &'static str,
    /// Byte offset of the hole within the emitted function.
    pub offset: u32,
    /// Width of the hole in bytes.
    pub width: u32,
    /// The role this hole plays.
    pub role: HoleRole,
    /// The relocation applied to the hole.
    pub fixup: Fixup,
}

/// A GC stack map: at `code_offset` the given SSA values are live roots the
/// collector must scan/relocate. Empty for M1b-1's pure ops (no safepoints).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StackMapRecord {
    /// Byte offset of the safepoint within the emitted function.
    pub code_offset: u32,
    /// SSA values live at the safepoint.
    pub live_values: Vec<ValueId>,
}

/// The prologue entry-guard bail plan (IC-G): the guards the prologue checks and,
/// once emitted, the offset of the bail trampoline. Populated with the function's
/// guards at emit time; `bail_trampoline_offset` is filled by M1d.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EntryGuardPlan {
    /// The entry guards mirrored from the [`IrFunction`].
    pub guards: Vec<EntryGuard>,
    /// Byte offset of the bail trampoline once emitted (M1d).
    pub bail_trampoline_offset: Option<u32>,
}

/// The raw output of a [`CodegenBackend`]: position-independent machine-code bytes
/// plus the metadata later stages need. No page permissions are set here — that is
/// the [`ExecAllocator`]'s job.
#[derive(Debug, Clone, PartialEq)]
pub struct EmittedCode {
    /// Which backend produced this.
    pub backend: BackendId,
    /// The architecture the bytes target.
    pub arch: TargetArch,
    /// The emitted machine code.
    pub code: Vec<u8>,
    /// Immediate holes to patch (empty for patch-free M1b-1 lowerings).
    pub holes: Vec<ResolvedHole>,
    /// GC stack maps (empty for M1b-1 pure ops).
    pub stackmaps: Vec<StackMapRecord>,
    /// Prologue entry-guard bail plan.
    pub entry_guards: EntryGuardPlan,
    /// Side-table mapping native bail offsets to fine-grained deopt metadata.
    pub deopt_table: crate::jit::deopt::DeoptTable,
}

/// A published, executable function: a CPT handle to its RX entry point.
///
/// Exec pointers are reached ONLY through the [`crate::sandbox::CodePointerTable`]
/// (software forward-edge CFI): the handle is the sole capability, never a raw
/// pointer embedded in a heap object.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CompiledFn {
    /// Producing backend.
    pub backend: BackendId,
    /// CPT handle to the RX entry point.
    pub handle: crate::sandbox::CodePointerHandle,
    /// Length of the published code in bytes.
    pub len: usize,
}

/// The swappable Tier-1/Tier-2 codegen contract: IR in, machine-code bytes out.
///
/// Implementors **emit bytes only**. They must never `mmap`, change page
/// permissions, or hand out executable pointers — that authority belongs solely
/// to [`ExecAllocator`]. Use [`publish`] to turn [`EmittedCode`] into a runnable
/// [`CompiledFn`].
pub trait CodegenBackend {
    /// The architecture this backend emits code for.
    fn arch(&self) -> TargetArch;

    /// This backend's identity.
    fn id(&self) -> BackendId;

    /// Whether this backend can lower `op` (fail-closed capability query).
    fn supports(&self, op: OpCode) -> bool;

    /// Emit machine code + metadata for `func`. MUST NOT touch page permissions.
    ///
    /// # Errors
    /// Returns [`BackendError`] if any op is unsupported or the IR shape cannot be
    /// lowered (fail-closed).
    fn emit(&self, func: &IrFunction) -> Result<EmittedCode, BackendError>;
}

/// Why [`publish`] could not turn emitted bytes into an executable function:
/// either the W^X allocator failed, or an immediate relocation could not be
/// applied. Fails **closed** — a patch error aborts publication rather than
/// running unpatched code.
#[derive(Debug, thiserror::Error)]
pub enum PublishError {
    /// The W^X allocator failed to allocate or finalize the code.
    #[error("allocation failed: {0}")]
    Alloc(#[from] AllocError),
    /// An immediate relocation could not be applied to the emitted bytes.
    #[error("fixup application failed: {0}")]
    Patch(#[from] PatchError),
}

/// Ties a backend's [`EmittedCode`] to the W^X allocator: allocate a writable RW
/// alias, copy the bytes, apply immediate relocations to that writable alias, then
/// `finalize` (drop RW, expose a separate RX view, run `finalize_code`, register
/// the RX entry in the CPT).
///
/// Relocations are applied via [`apply_fixups`] on the RW alias **before**
/// `finalize` removes write access, so patching never touches executable memory
/// (W^X is preserved end-to-end). This is the ONLY sanctioned path from emitted
/// bytes to executable code; a backend never performs these steps itself.
///
/// # Errors
/// Returns [`PublishError::Alloc`] on any [`AllocError`], or
/// [`PublishError::Patch`] if an immediate relocation cannot be applied.
#[cfg(not(target_family = "wasm"))]
pub fn publish(
    emitted: &EmittedCode,
    exec: &mut dyn ExecAllocator,
) -> Result<CompiledFn, PublishError> {
    let mut buf = exec.alloc(emitted.code.len(), &AllocParams::default())?;
    buf.as_mut_slice().copy_from_slice(&emitted.code);
    // Patch immediates into the WRITABLE alias before finalize drops write access.
    apply_fixups(buf.as_mut_slice(), &emitted.holes)?;
    let handle = exec.finalize(buf)?;
    Ok(CompiledFn { backend: emitted.backend, handle, len: emitted.code.len() })
}

// ---------------------------------------------------------------------------
// M2b — entry-guard prologue lowering support (shared across backends).
// ---------------------------------------------------------------------------

/// Validates a function's [`EntryGuard`]s against its entry-block parameters and
/// returns a map from each guarded entry-param [`ValueId`] raw index to its
/// expected [`IrType`].
///
/// The entry-only guard model (IC-G) checks incoming argument *types* in the
/// prologue and bails the whole unit on a mismatch, so a guard may only name an
/// entry-block parameter. Fails closed if a guard references any other value
/// (an interior result or a non-entry param) or if the same param carries two
/// guards demanding different types — either would let the prologue emit a check
/// that cannot be satisfied by the incoming ABI registers.
///
/// # Errors
/// Returns [`BackendError::UnsupportedShape`] on a non-entry-param guard or a
/// conflicting double-guard.
pub(crate) fn entry_guard_map(func: &IrFunction) -> Result<HashMap<u32, IrType>, BackendError> {
    let entry = func.entry();
    let entry_params: HashSet<u32> = func.block(entry).params.iter().map(|p| p.0).collect();
    let mut map: HashMap<u32, IrType> = HashMap::new();
    for g in func.entry_guards() {
        if !entry_params.contains(&g.value.0) {
            return Err(BackendError::UnsupportedShape(
                "entry guard references a value that is not an entry-block parameter",
            ));
        }
        if let Some(prev) = map.insert(g.value.0, g.expected) {
            if prev != g.expected {
                return Err(BackendError::UnsupportedShape(
                    "conflicting entry guards demand different types for one param",
                ));
            }
        }
    }
    Ok(map)
}

/// The [`crate::value::ValueTag`] discriminant a boxed entry argument must carry
/// to satisfy an [`EntryGuard`] whose expected [`IrType`] is `ty`. The prologue
/// loads the incoming `*const JitValue`'s tag word and compares it against this.
///
/// # Errors
/// Returns [`BackendError::UnsupportedShape`] for types with no scalar boxed
/// tag (`Val`/`Ptr`) — those are not representable in the CNP/Tier-2 scalar slot
/// model, so guarding them fails closed rather than emitting an unsatisfiable
/// check.
pub(crate) fn expected_value_tag(ty: IrType) -> Result<u32, BackendError> {
    use crate::value::ValueTag;
    Ok(match ty {
        IrType::I32 => ValueTag::I32 as u32,
        IrType::F64 => ValueTag::F64 as u32,
        IrType::Bool => ValueTag::Bool as u32,
        IrType::Val | IrType::Ptr(_) => {
            return Err(BackendError::UnsupportedShape(
                "entry guard expected type has no scalar boxed tag (Val/Ptr)",
            ))
        }
    })
}

/// Hard per-function stack frame ceiling for Tier-1 Copy-and-Patch backends (prevents stack-clash
/// over the OS guard page without stack probing).
#[cfg(not(target_family = "wasm"))]
pub(crate) const MAX_CNP_STACK_FRAME_BYTES: usize = 128 * 1024;

/// Maximum slot count eligible for Tier-2 Cranelift inline stack allocation.
pub(crate) const MAX_STACK_ALLOC_SLOTS: usize = 4096;

#[inline]
fn validate_inline_field_shape(shape_id: crate::jit::ir::ShapeId) -> Result<(), BackendError> {
    let sid = shape_id.as_u32();
    if crate::value::TypedArrayKind::from_shape_id(sid).is_some()
        || sid == crate::value::CONTEXT_SHAPE_ID
    {
        return Err(BackendError::UnsupportedShape(
            "field access targets non-inline reserved shape",
        ));
    }
    Ok(())
}

/// Rejects empty PIC stub lists and non-inline reserved shapes (`TypedArray`, `CONTEXT_SHAPE_ID`)
/// before emitting `GetField`/`SetField` code.
#[cfg(not(target_family = "wasm"))]
pub(crate) fn validate_inline_field_stubs(
    stubs: &[crate::jit::ic_guards::PicStub],
) -> Result<(), BackendError> {
    if stubs.is_empty() {
        return Err(BackendError::UnsupportedShape("field access has empty PIC stub list"));
    }
    for stub in stubs {
        validate_inline_field_shape(stub.shape_id)?;
    }
    Ok(())
}

/// Zero-allocation variant of [`validate_inline_field_stubs`] operating directly on [`FieldMeta`].
pub(crate) fn validate_inline_field_meta(
    meta: &crate::jit::ir::FieldMeta,
) -> Result<(), BackendError> {
    match meta {
        crate::jit::ir::FieldMeta::Mono { shape_id, .. } => validate_inline_field_shape(*shape_id),
        crate::jit::ir::FieldMeta::Poly(pic) => {
            if pic.stubs.is_empty() {
                return Err(BackendError::UnsupportedShape("field access has empty PIC stub list"));
            }
            for stub in &pic.stubs {
                validate_inline_field_shape(stub.shape_id)?;
            }
            Ok(())
        }
    }
}

#[inline]
fn checked_field_slot_bounds(
    slot_offset: usize,
    header_bytes: usize,
) -> Result<(usize, usize), BackendError> {
    use crate::value::ObjHeader;
    let slot_bytes = slot_offset
        .checked_mul(ObjHeader::SLOT_STRIDE)
        .ok_or(BackendError::UnsupportedShape("field slot byte offset overflow"))?;
    let base = header_bytes
        .checked_add(slot_bytes)
        .ok_or(BackendError::UnsupportedShape("field slot byte offset overflow"))?;
    let end = base
        .checked_add(ObjHeader::SLOT_STRIDE)
        .ok_or(BackendError::UnsupportedShape("field slot end offset overflow"))?;
    Ok((base, end))
}

/// Computes `header_bytes + slot_offset * SLOT_STRIDE` and verifies that the full `JitValue` slot
/// fits cleanly inside a non-negative `i32` displacement.
#[cfg(not(target_family = "wasm"))]
pub(crate) fn checked_field_slot_offset_i32(
    slot_offset: usize,
    header_bytes: usize,
) -> Result<i32, BackendError> {
    let (base, end) = checked_field_slot_bounds(slot_offset, header_bytes)?;
    if end > i32::MAX as usize {
        return Err(BackendError::UnsupportedShape("field slot displacement exceeds i32::MAX"));
    }
    Ok(base as i32)
}

/// Computes `header_bytes + slot_offset * SLOT_STRIDE` and verifies the full slot fits in `u32`.
pub(crate) fn checked_field_slot_offset_u32(
    slot_offset: usize,
    header_bytes: usize,
) -> Result<u32, BackendError> {
    let (base, end) = checked_field_slot_bounds(slot_offset, header_bytes)?;
    if end > u32::MAX as usize {
        return Err(BackendError::UnsupportedShape("field slot displacement exceeds u32::MAX"));
    }
    Ok(base as u32)
}

// ---------------------------------------------------------------------------
// Shared single-use / store-elision IR queries (arch-independent).
//
// These are pure queries over the SSA IR (use counts + the op whitelists that
// decide when a value's spill can be skipped because its sole consumer forwards
// it from a register). They are IDENTICAL across the x86_64 and aarch64 CNP
// backends, so they live here as the single source of truth: the two backends
// must never let their store-elision safety whitelists drift apart, or one could
// elide a spill the other's consumer does not actually forward.
// ---------------------------------------------------------------------------

/// Returns true if `iv` has exactly one use across the entire function.
#[cfg(not(target_family = "wasm"))]
#[inline]
pub(crate) fn is_single_use(use_counts: &HashMap<u32, u32>, iv: ValueId) -> bool {
    use_counts.get(&iv.0).copied().unwrap_or(0) == 1
}

/// Returns true if the store of `iv` to its stack slot can be safely skipped.
///
/// Safe when `iv` has exactly one use, that use is the immediately following
/// instruction in the same block (`next_iv`), AND the consumer op has register
/// forwarding so the value is read from the result register, not memory. The
/// commutative-swappable set lets a forwarded value match either operand; the
/// non-commutative set requires it to be the first operand.
#[cfg(not(target_family = "wasm"))]
pub(crate) fn can_elide_store(
    func: &IrFunction,
    use_counts: &HashMap<u32, u32>,
    next_iv: Option<ValueId>,
    _next2_iv: Option<ValueId>,
    iv: ValueId,
) -> bool {
    if !is_single_use(use_counts, iv) {
        return false;
    }
    let next = match next_iv {
        Some(niv) => niv,
        None => return false,
    };
    let next_node = match func.node(next) {
        Some(n) => n,
        None => return false,
    };
    let is_comm_swappable = matches!(
        next_node.op,
        OpCode::AddI32Ovf
            | OpCode::MulI32Ovf
            | OpCode::AddI32
            | OpCode::MulI32
            | OpCode::BitAndI32
            | OpCode::BitOrI32
            | OpCode::BitXorI32
            | OpCode::AddF64
            | OpCode::MulF64
    );
    let operand_matched = if is_comm_swappable {
        next_node.operands().contains(&iv)
    } else {
        next_node.operands().first() == Some(&iv)
    };
    if operand_matched {
        let ty = func.value_type(iv);
        let safe_direct = match ty {
            IrType::I32 | IrType::Bool => {
                matches!(
                    next_node.op,
                    OpCode::AddI32Ovf
                        | OpCode::SubI32Ovf
                        | OpCode::MulI32Ovf
                        | OpCode::AddI32
                        | OpCode::SubI32
                        | OpCode::MulI32
                        | OpCode::BitAndI32
                        | OpCode::BitOrI32
                        | OpCode::BitXorI32
                        | OpCode::ShlI32
                        | OpCode::ShrI32
                        | OpCode::CmpEqI32
                        | OpCode::CmpNeI32
                        | OpCode::CmpLtI32
                        | OpCode::CmpLeI32
                        | OpCode::CmpGtI32
                        | OpCode::CmpGeI32
                        | OpCode::NotBool
                )
            }
            IrType::F64 => {
                matches!(
                    next_node.op,
                    OpCode::AddF64
                        | OpCode::SubF64
                        | OpCode::MulF64
                        | OpCode::DivF64
                        | OpCode::CmpLtF64
                        | OpCode::CmpLeF64
                        | OpCode::CmpGtF64
                        | OpCode::CmpGeF64
                        | OpCode::CmpEqF64
                        | OpCode::CmpNeF64
                )
            }
            _ => false,
        };
        if safe_direct {
            return true;
        }
    }

    false
}

/// Returns true if an instruction is pure and has zero uses (a dead value whose
/// emission the block loop can skip entirely).
#[cfg(not(target_family = "wasm"))]
#[inline]
pub(crate) fn is_dead_pure(func: &IrFunction, iv: ValueId, use_counts: &HashMap<u32, u32>) -> bool {
    if use_counts.get(&iv.0).copied().unwrap_or(0) == 0 {
        if let Some(node) = func.node(iv) {
            return effect_of(node.op) == Effect::Pure;
        }
    }
    false
}

// ---------------------------------------------------------------------------
// M2c — GC-safepoint stackmap autogeneration support (shared across backends).
// ---------------------------------------------------------------------------

/// The CFG successor block indices of a terminator (empty for `Return`/`EntryBail`).
fn term_successors(term: &Terminator) -> Vec<usize> {
    match term {
        Terminator::Jump { target, .. } => vec![target.0 as usize],
        Terminator::Brif { then_block, else_block, .. } => {
            vec![then_block.0 as usize, else_block.0 as usize]
        }
        Terminator::Return { .. } | Terminator::EntryBail { .. } => Vec::new(),
    }
}

/// The SSA values USED by a terminator (its `cond` and all CFG-edge phi args, or
/// a `Return`'s value). These are live at the end of the owning block.
fn term_uses(term: &Terminator) -> Vec<ValueId> {
    match term {
        Terminator::Jump { args, .. } => args.clone(),
        Terminator::Brif { cond, then_args, else_args, .. } => {
            let mut u = Vec::with_capacity(1 + then_args.len() + else_args.len());
            u.push(*cond);
            u.extend_from_slice(then_args);
            u.extend_from_slice(else_args);
            u
        }
        Terminator::Return { value } => value.iter().copied().collect(),
        Terminator::EntryBail { .. } => Vec::new(),
    }
}

fn bitset_set(bits: &mut [u64], idx: u32) {
    let w = (idx as usize) >> 6;
    if w < bits.len() {
        bits[w] |= 1u64 << (idx & 63);
    }
}

fn bitset_clear(bits: &mut [u64], idx: u32) {
    let w = (idx as usize) >> 6;
    if w < bits.len() {
        bits[w] &= !(1u64 << (idx & 63));
    }
}

fn bitset_to_vec(bits: &[u64]) -> Vec<ValueId> {
    let mut out = Vec::new();
    for (w_idx, &word) in bits.iter().enumerate() {
        let mut rem = word;
        while rem != 0 {
            let bit = rem.trailing_zeros();
            out.push(ValueId(((w_idx as u32) << 6) + bit));
            rem &= rem - 1;
        }
    }
    out
}

/// Computes the live-in bitset of every block via a backward SSA dataflow fixpoint.
fn block_live_in_bits(func: &IrFunction, words: usize, succs: &[Vec<usize>]) -> Vec<Vec<u64>> {
    let blocks = func.blocks();
    let n = blocks.len();
    let mut live_in: Vec<Vec<u64>> = vec![vec![0u64; words]; n];
    let mut scratch = vec![0u64; words];
    let mut s_tmp = vec![0u64; words];

    let mut changed = true;
    while changed {
        changed = false;
        for bi in (0..n).rev() {
            let block = &blocks[bi];
            scratch.fill(0);
            for &s in &succs[bi] {
                s_tmp.copy_from_slice(&live_in[s]);
                for p in &blocks[s].params {
                    bitset_clear(&mut s_tmp, p.0);
                }
                for (dst, &src) in scratch.iter_mut().zip(s_tmp.iter()) {
                    *dst |= src;
                }
            }
            for u in term_uses(&block.term) {
                bitset_set(&mut scratch, u.0);
            }
            for &iv in block.insts.iter().rev() {
                bitset_clear(&mut scratch, iv.0);
                if let Some(node) = func.node(iv) {
                    for &inp in node.operands() {
                        bitset_set(&mut scratch, inp.0);
                    }
                }
            }
            for p in &block.params {
                bitset_clear(&mut scratch, p.0);
            }
            if scratch != live_in[bi] {
                live_in[bi].copy_from_slice(&scratch);
                changed = true;
            }
        }
    }
    live_in
}

/// Autogenerates the GC root set for every safepoint (an instruction whose op
/// effect is [`Effect::MayGC`]) in `func`, keyed by the safepoint instruction's
/// raw [`ValueId`]. Live sets are deterministic (ascending raw id order).
pub fn safepoint_live_sets(func: &IrFunction) -> HashMap<u32, Vec<ValueId>> {
    let blocks = func.blocks();
    let has_safepoint = blocks.iter().any(|b| {
        b.insts.iter().any(|&iv| {
            func.node(iv).is_some_and(|node| {
                effect_of(node.op) == Effect::MayGC && !func.is_alloc_non_escaping(iv)
            })
        })
    });
    if !has_safepoint {
        return HashMap::new();
    }
    let words = func.value_count().div_ceil(64).max(1);
    let succs: Vec<Vec<usize>> = blocks.iter().map(|b| term_successors(&b.term)).collect();
    let live_in = block_live_in_bits(func, words, &succs);

    let mut out: HashMap<u32, Vec<ValueId>> = HashMap::new();
    let mut live = vec![0u64; words];
    let mut s_tmp = vec![0u64; words];
    for (bi, block) in blocks.iter().enumerate() {
        live.fill(0);
        for &s in &succs[bi] {
            s_tmp.copy_from_slice(&live_in[s]);
            for p in &blocks[s].params {
                bitset_clear(&mut s_tmp, p.0);
            }
            for (dst, &src) in live.iter_mut().zip(s_tmp.iter()) {
                *dst |= src;
            }
        }
        for u in term_uses(&block.term) {
            bitset_set(&mut live, u.0);
        }
        for &iv in block.insts.iter().rev() {
            let is_safepoint = func.node(iv).is_some_and(|node| {
                effect_of(node.op) == Effect::MayGC && !func.is_alloc_non_escaping(iv)
            });
            bitset_clear(&mut live, iv.0);
            if let Some(node) = func.node(iv) {
                for &inp in node.operands() {
                    bitset_set(&mut live, inp.0);
                }
            }
            if is_safepoint {
                out.insert(iv.0, bitset_to_vec(&live));
            }
        }
    }
    out
}

/// Fail-closed GC-safepoint completeness check (M2c invariant): every emitted
/// instruction whose op effect is [`Effect::MayGC`] MUST have produced exactly
/// one [`StackMapRecord`]. The op effect mask (`ops/*.ops`, compiled into
/// [`effect_of`]) is the single source of truth for what is a safepoint, so a
/// backend that emits a `MayGC` op without a stackmap is rejected here rather
/// than shipping code the collector cannot scan (an unrooted-heap-value bug).
///
/// # Errors
/// Returns [`BackendError::UnsupportedShape`] if the safepoint count and the
/// emitted stackmap count disagree.
pub fn check_stackmap_completeness(
    func: &IrFunction,
    stackmaps: &[StackMapRecord],
) -> Result<(), BackendError> {
    let safepoints = func
        .blocks()
        .iter()
        .flat_map(|b| b.insts.iter())
        .filter(|&&v| {
            func.node(v)
                .is_some_and(|n| effect_of(n.op) == Effect::MayGC && !func.is_alloc_non_escaping(v))
        })
        .count();
    if safepoints != stackmaps.len() {
        let ops: Vec<_> = func
            .blocks()
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter_map(|&v| {
                let n = func.node(v)?;
                if effect_of(n.op) == Effect::MayGC && !func.is_alloc_non_escaping(v) {
                    Some(n.op)
                } else {
                    None
                }
            })
            .collect();
        if crate::is_debug_deopt_enabled() {
            eprintln!(
                "GC safepoint mismatch: safepoints={} vs stackmaps.len()={}, MayGC ops={:?}",
                safepoints,
                stackmaps.len(),
                ops
            );
        }
        return Err(BackendError::UnsupportedShape(
            "GC safepoint completeness: a MayGC op has no stackmap (effect-mask is the SSOT)",
        ));
    }
    Ok(())
}

/// Fail-closed **side-effect-free-prefix** gate (M7 Phase-1, Option B / INV-SEFP).
///
/// Entry-granular deopt re-runs a WHOLE unit from its entry on any bail (the
/// [`BAIL_SENTINEL`] path / an `EntryBail`). That is exactly-once ONLY if the native
/// attempt commits no **externally-observable** effect before a bail — otherwise the
/// interpreter re-run would double-apply it (the C3a "commit-then-deopt" trap).
///
/// The gate has two layers, both fail-closed:
///
/// 1. **Defensive escape guard.** The locality analysis below assumes the ONLY channel
///    that can make a pre-bail write externally observable is a [`Store`](OpCode::Store)
///    (the sole [`Effect::WritesMem`] op) whose base is not unit-local, AND that no op
///    can otherwise leak a unit-local heap reference into state that outlives the aborted
///    native attempt. That holds for today's op vocabulary: every `WritesMem` op is a
///    token-gated memory access (`OpCode::is_memory`, base at operand 0), and every
///    [`Effect::MayGC`] op is a fresh [`OpCode::Alloc`] or an identity
///    [`OpCode::GcSafepoint`], neither of which leaks a reference. If a FUTURE op violates
///    either assumption (a call taking a heap argument, a store-to-global with a different
///    operand layout, ...) the unit is refused for native publication.
///
/// 2. **Unit-locality of every store base.** A `Store` is NON-observable iff it writes
///    into memory freshly allocated within THIS invocation (see `unit_local_heap_refs`):
///    such an object is discarded with the aborted native attempt and recreated
///    identically on the interpreter re-run, so the write cannot be observed twice. Any
///    store whose base is not provably unit-local (a param, a global/context slot, a
///    reloaded/unknown pointer) is treated as OBSERVABLE.
///
/// Non-observability is LOAD-BEARING on the tiering escape invariant
/// (`crate::jit::tiering::CachedCode::call`: every `Val`/`Ptr` completion Bails and an
/// empty-root mark-sweep reclaims every allocation at the unit boundary, so no boajit
/// heap object escapes a native unit as a live completion). **If that invariant ever
/// weakens, this gate's soundness MUST be re-derived.**
///
/// When the gate refuses a unit the interpreter owns it, which is always sound (it runs
/// exactly once). Today the lowerer emits only unit-local literal-population stores, so
/// the gate never fires (zero regression); it fires the instant a future op writes state
/// that outlives the unit.
///
/// # Errors
/// Returns [`BackendError::UnsupportedShape`] if any observable write could precede a
/// bail, i.e. the unit is unsafe for entry-granular re-run.
pub fn check_side_effect_free_prefix(func: &IrFunction) -> Result<(), BackendError> {
    // Layer 1: defensive escape guard (see the doc comment). Reject any op whose shape
    // breaks the assumptions the locality analysis relies on.
    for block in func.blocks() {
        for &v in &block.insts {
            let Some(node) = func.node(v) else { continue };
            match effect_of(node.op) {
                // A memory mutation that is not a token-gated Store: our "base = operand 0"
                // reasoning does not apply — fail closed.
                Effect::WritesMem if !node.op.is_memory() => {
                    return Err(BackendError::UnsupportedShape(
                        "unknown memory-mutating op before a bail: SEFP base analysis \
                         assumes every WritesMem op is a token-gated Store (INV-SEFP)",
                    ));
                }
                // A safepoint that is neither a fresh alloc, an identity barrier, nor
                // a direct call could leak a unit-local heap reference to state that
                // outlives the attempt. CallDirect is safe: the callee is its own unit
                // with its own SEFP gate + BailMap; a callee bail triggers the callee's
                // own whole-unit re-run; P1 forbids recursion.
                Effect::MayGC
                    if !matches!(
                        node.op,
                        OpCode::Alloc
                            | OpCode::GcSafepoint
                            | OpCode::CallDirect
                            | OpCode::CallIndirect
                            | OpCode::CreateClosure
                            | OpCode::ConstNull
                            | OpCode::ConstUndefined
                            | OpCode::ToNumberVal
                            | OpCode::ToBoolVal
                            | OpCode::ToPrimitiveVal
                            | OpCode::CmpStrictVal
                            | OpCode::CmpLooseVal
                            | OpCode::IsNull
                            | OpCode::IsUndefined
                            | OpCode::IsNullOrUndefined
                            | OpCode::BoxI32Val
                            | OpCode::BoxF64Val
                            | OpCode::BoxBoolVal
                            | OpCode::ArrayLen
                            | OpCode::SliceArray
                            | OpCode::GetComputedProp
                    ) =>
                {
                    if crate::is_debug_deopt_enabled() {
                        eprintln!(
                            "check_side_effect_free_prefix failed on MayGC op: {:?}",
                            node.op
                        );
                    }
                    return Err(BackendError::UnsupportedShape(
                        "unknown MayGC op before a bail: may leak a unit-local heap \
                         reference to state that outlives the native attempt (INV-SEFP)",
                    ));
                }
                _ => {}
            }
        }
    }

    // Layer 2: every store must write into unit-local (freshly allocated) memory.
    let local = unit_local_heap_refs(func);
    for block in func.blocks() {
        for &v in &block.insts {
            let Some(node) = func.node(v) else { continue };
            // Only WritesMem ops mutate; MayGC (alloc / safepoint) is permitted, and
            // Pure/ReadsMem cannot mutate pre-existing state.
            if effect_of(node.op) != Effect::WritesMem {
                continue;
            }
            // Base is operand 0 (guaranteed a Store by layer 1: inputs [base, index, value]).
            let base = node.operands().first().copied();
            if !base.is_some_and(|b| local.contains(&b)) {
                let should_reject = if crate::is_strict_sefp_enabled() {
                    true
                } else {
                    has_subsequent_bail(func, block, v)
                };
                if should_reject {
                    if crate::is_debug_deopt_enabled() {
                        let def_op = base.and_then(|b| func.node(b)).map(|n| n.op);
                        eprintln!(
                            "SEFP rejected store at {:?} with base {:?} (def_op={:?}) not in local",
                            node.op, base, def_op
                        );
                    }
                    return Err(BackendError::UnsupportedShape(
                        "observable write before a bail: entry-granular re-run would \
                         double-apply it — store base is not a unit-local allocation (INV-SEFP)",
                    ));
                }
            }
        }
    }
    Ok(())
}

fn inst_can_bail(func: &IrFunction, v: crate::jit::ir::ValueId, op: OpCode) -> bool {
    match op {
        OpCode::AddI32Ovf | OpCode::SubI32Ovf | OpCode::MulI32Ovf => !func.is_overflow_proven(v),
        OpCode::Load | OpCode::LoadRaw | OpCode::Store | OpCode::StoreRaw => {
            !func.is_bounds_proven(v)
                || !func.is_shape_proven(v)
                || !func.is_receiver_non_null_proven(v)
        }
        OpCode::CallDirect => !matches!(
            func.callee_ref(v),
            Some(crate::jit::ir::CalleeRef::Direct { callee_id, .. })
                if func.is_callee_infallible(*callee_id)
        ),
        OpCode::CallIndirect
        | OpCode::GetField
        | OpCode::SetField
        | OpCode::ArrayLen
        | OpCode::ToNumberVal
        | OpCode::ToBoolVal
        | OpCode::ToPrimitiveVal
        | OpCode::DeleteProp
        | OpCode::CopyObjectProps => true,
        _ => false,
    }
}

fn has_subsequent_bail(
    func: &IrFunction,
    start_block: &crate::jit::ir::Block,
    inst_v: crate::jit::ir::ValueId,
) -> bool {
    use std::collections::VecDeque;

    let mut found = false;
    for &v in &start_block.insts {
        if v == inst_v {
            found = true;
            continue;
        }
        if found {
            if let Some(node) = func.node(v) {
                if inst_can_bail(func, v, node.op) {
                    return true;
                }
            }
        }
    }

    // Traverse forward CFG successors from start_block
    let mut visited = HashSet::new();
    let mut queue = VecDeque::new();
    match &start_block.term {
        Terminator::Jump { target, .. } => queue.push_back(*target),
        Terminator::Brif { then_block, else_block, .. } => {
            queue.push_back(*then_block);
            queue.push_back(*else_block);
        }
        Terminator::Return { .. } | Terminator::EntryBail { .. } => {}
    }

    let blocks = func.blocks();
    while let Some(blk_id) = queue.pop_front() {
        if !visited.insert(blk_id.0) {
            continue;
        }
        let Some(block) = blocks.get(blk_id.0 as usize) else {
            continue;
        };
        for &v in &block.insts {
            if let Some(node) = func.node(v) {
                if inst_can_bail(func, v, node.op) {
                    if crate::is_debug_deopt_enabled() {
                        eprintln!(
                            "has_subsequent_bail found bail op {:?} in block {:?}",
                            node.op, blk_id
                        );
                    }
                    return true;
                }
            }
        }
        match &block.term {
            Terminator::Jump { target, .. } => queue.push_back(*target),
            Terminator::Brif { then_block, else_block, .. } => {
                queue.push_back(*then_block);
                queue.push_back(*else_block);
            }
            Terminator::Return { .. } | Terminator::EntryBail { .. } => {}
        }
    }
    false
}

mod sefp;
use sefp::unit_local_heap_refs;

/// Returns `true` if every `Effect::WritesMem` instruction in `func` writes into a unit-local
/// allocation (meaning `check_side_effect_free_prefix` holds without consulting overflow/bounds proofs).
#[cfg(not(target_family = "wasm"))]
#[must_use]
pub(crate) fn are_all_writes_unit_local(func: &IrFunction) -> bool {
    let has_any_write = func.blocks().iter().any(|b| {
        b.insts
            .iter()
            .any(|&iv| func.node(iv).is_some_and(|n| effect_of(n.op) == Effect::WritesMem))
    });
    if !has_any_write {
        return true;
    }
    let local = unit_local_heap_refs(func);
    func.blocks().iter().all(|b| {
        b.insts.iter().all(|&iv| {
            let Some(node) = func.node(iv) else { return true };
            effect_of(node.op) != Effect::WritesMem
                || node.operands().first().is_some_and(|base| local.contains(base))
        })
    })
}
