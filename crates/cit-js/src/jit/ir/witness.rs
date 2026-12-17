//! Witness tokens for memory-access authorization (IC-D).
//!
//! A witness token is *proof*, carried in the type system, that a runtime safety
//! check has been discharged: an [`InBounds`] proves a bounds check for a specific
//! `base[idx] < len`, and a [`ShapeGuard<S>`] proves a shape check for a specific
//! `base`. The load/store builders in [`IrFunction`](crate::jit::ir::IrFunction)
//! require the matching token BY VALUE, so:
//!
//! * **Unforgeable** — tokens have no public fields and no public constructor. The
//!   only way to obtain one is `InBounds::from_runtime_check`
//!   (this module's privacy boundary), reached via `IrFunction::mint_inbounds` /
//!   `mint_shape_guard` at the site where the runtime check is emitted. Downstream
//!   crates cannot fabricate a token, and cannot even name its fields.
//! * **By-move / single-use** — tokens are neither `Copy` nor `Clone`, so passing
//!   one into a builder *consumes* it. A token cannot authorize two accesses, and a
//!   consumed token cannot be reused (that is a compile error: use-after-move).
//! * **Epoch-invalidated** — each token records the memory [`Epoch`] at which it was
//!   minted. Any instruction with effect `>= WritesMem` (a store) or `MayGC` (a GC
//!   safepoint) bumps the function's epoch, so a token minted before such an event no
//!   longer matches [`live_epoch`](crate::jit::ir::IrFunction::live_epoch) and the
//!   builder rejects it. For a non-moving collector this is the conservative
//!   "root-or-invalidate" choice: rather than prove roots survive, we invalidate.
//!
//! The net effect is *no token ⇒ no memory node*: there is no public path to a
//! `Load`/`Store`/`GetField` IR node that does not first consume a valid token.
//!
//! Only `InBounds::from_runtime_check` exists today. M3 (the proof/verifier milestone) will
//! add a second sanctioned minting site, `from_discharged_proof`, that produces the
//! same tokens from an SMT-discharged obligation instead of a runtime check; both
//! will live behind this same module boundary.

use core::marker::PhantomData;

use crate::jit::ir::{IrType, ValueId};

/// A monotonic memory epoch. Two tokens/accesses are contemporaneous iff their
/// epochs are equal; a later write or GC produces a strictly greater epoch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Epoch(u64);

impl Epoch {
    pub(crate) const ZERO: Self = Self(0);

    /// Returns the next epoch.
    #[must_use]
    pub(crate) fn next(self) -> Self {
        Self(self.0 + 1)
    }

    /// The raw counter value (for diagnostics/tests).
    #[must_use]
    pub fn raw(self) -> u64 {
        self.0
    }
}

/// Proof that a bounds check `base[idx] < len` was discharged at [`Epoch`].
///
/// No public fields, no public constructor, not `Copy`/`Clone`: unforgeable and
/// single-use. Consumed by-value by
/// [`IrFunction::build_load`](crate::jit::ir::IrFunction::build_load) /
/// [`build_store`](crate::jit::ir::IrFunction::build_store).
#[derive(Debug)]
pub struct InBounds {
    base: ValueId,
    idx: ValueId,
    len: ValueId,
    epoch: Epoch,
}

impl InBounds {
    /// Mints a token from a discharged runtime bounds check. `pub(crate)` — reached
    /// only through `IrFunction::mint_inbounds`, never by downstream code.
    #[must_use]
    pub(crate) fn from_runtime_check(
        base: ValueId,
        idx: ValueId,
        len: ValueId,
        epoch: Epoch,
    ) -> Self {
        Self { base, idx, len, epoch }
    }

    /// Mints a token from a discharged bounds proof (M4.4). `pub(crate)` — reached
    /// only through `IrFunction::mint_inbounds_from_proof`, itself called only after
    /// the verifier proves `0 <= idx < len` is always satisfied for the instruction's
    /// operand ranges. Downstream code can neither call this nor name the field.
    #[must_use]
    pub(crate) fn from_discharged_proof(
        base: ValueId,
        idx: ValueId,
        len: ValueId,
        epoch: Epoch,
    ) -> Self {
        Self { base, idx, len, epoch }
    }

    /// The base (provenance) this token authorizes.
    #[must_use]
    pub(crate) fn base(&self) -> ValueId {
        self.base
    }

    /// The index this token authorizes.
    #[must_use]
    pub(crate) fn idx(&self) -> ValueId {
        self.idx
    }

    /// The length the index was checked against.
    #[must_use]
    pub(crate) fn len(&self) -> ValueId {
        self.len
    }

    /// The epoch at which this token was minted.
    #[must_use]
    pub(crate) fn epoch(&self) -> Epoch {
        self.epoch
    }
}

/// Proof that `base` was shape-checked to have shape `S` at [`Epoch`].
///
/// Same discipline as [`InBounds`]: unforgeable, single-use, epoch-invalidated.
/// The phantom `S` lets a caller carry the checked shape at the type level so a
/// shape-specialized access cannot be paired with the wrong guard. Consumed by-value
/// by [`IrFunction::build_shape_load`](crate::jit::ir::IrFunction::build_shape_load).
#[derive(Debug)]
pub struct ShapeGuard<S> {
    base: ValueId,
    epoch: Epoch,
    _shape: PhantomData<S>,
}

impl<S> ShapeGuard<S> {
    /// The ONLY constructor: mints a token from a discharged runtime shape check.
    /// `pub(crate)` — reached only through `IrFunction::mint_shape_guard`.
    #[must_use]
    pub(crate) fn from_runtime_check(base: ValueId, epoch: Epoch) -> Self {
        Self { base, epoch, _shape: PhantomData }
    }

    /// The base (provenance) this guard authorizes.
    #[must_use]
    pub(crate) fn base(&self) -> ValueId {
        self.base
    }

    /// The epoch at which this guard was minted.
    #[must_use]
    pub(crate) fn epoch(&self) -> Epoch {
        self.epoch
    }
}

/// Proof that a specific overflow-guarded arithmetic instruction (`AddI32Ovf` /
/// `SubI32Ovf` / `MulI32Ovf`) *cannot* overflow for any runtime operand values in
/// its statically proven range, so its `jo`/overflow bail may be elided (M3).
///
/// Same discipline as [`InBounds`]: no public fields, no public constructor, not
/// `Copy`/`Clone` — unforgeable and single-use. Unlike memory tokens it carries NO
/// [`Epoch`]: the obligation is over pure, immutable SSA arithmetic (its operand
/// values do not change with the memory epoch), so a write or GC cannot invalidate
/// it. The ONLY constructor is
/// `from_discharged_proof`, reached solely via
/// `IrFunction::mint_no_overflow` after the SMT obligation is discharged `Unsat`;
/// it is consumed by-value by
/// `IrFunction::mark_overflow_proven`.
///
/// The net effect is *no token ⇒ overflow check retained*: the backend elides the
/// bail only for instructions the IR records as proven, and the IR can only record
/// one by consuming a token minted from a discharged proof (either the pure-Rust
/// convergent interval solver or the optional Z3 SMT fallback).
#[derive(Debug)]
pub struct NoOverflow {
    inst: ValueId,
}

impl NoOverflow {
    /// The ONLY constructor: mints a token from a discharged no-overflow proof for
    /// instruction `inst`. `pub(crate)` — reached only through
    /// `IrFunction::mint_no_overflow`, itself called only after the verifier proves
    /// the op cannot overflow. Downstream code can neither call this nor name the
    /// field.
    #[must_use]
    pub(crate) fn from_discharged_proof(inst: ValueId) -> Self {
        Self { inst }
    }

    /// The instruction whose overflow bail this token authorizes eliding.
    #[must_use]
    pub(crate) fn inst(&self) -> ValueId {
        self.inst
    }
}

/// Distinguishes full JS nullish checks (`x != null` / `x == null`, which rule out both
/// `null` and `undefined`) from strict `null`-only checks (`x !== null` / `x === null`,
/// which do NOT rule out `undefined`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NullCheckKind {
    /// Rules out both `null` and `undefined` (`!= null`, `== null`, or `Alloc`/`CreateContext`).
    Nullish,
    /// Rules out only `null`; `undefined` may still pass (`!== null`, `=== null`).
    NullOnly,
}

/// Unforgeable, single-use proof that an SSA **value** is neither `null` nor `undefined`.
///
/// Only [`NullCheckKind::Nullish`] checks or verified non-null allocations/provenance can
/// mint this token. [`NullCheckKind::NullOnly`] (`x !== null`) can NEVER mint it.
#[derive(Debug)]
pub struct NonNullish {
    val: ValueId,
}

impl NonNullish {
    /// Attempts to mint a [`NonNullish`] token from a null check of the given [`NullCheckKind`].
    /// Returns `None` for [`NullCheckKind::NullOnly`].
    #[must_use]
    pub(crate) fn from_null_check(val: ValueId, kind: NullCheckKind) -> Option<Self> {
        match kind {
            NullCheckKind::Nullish => Some(Self { val }),
            NullCheckKind::NullOnly => None,
        }
    }

    /// Mints a [`NonNullish`] token from a verified non-null origin (`Alloc`, `CreateContext`,
    /// or non-nullable interprocedural/SRA parameter provenance).
    #[must_use]
    pub(crate) fn from_proven_origin(val: ValueId) -> Self {
        Self { val }
    }

    /// The SSA value proven non-nullish.
    #[must_use]
    pub(crate) fn val(&self) -> ValueId {
        self.val
    }
}

/// Unforgeable, single-use proof that a memory load instruction reads a non-holey,
/// non-nullable slot with a concrete scalar type (`elem_ty != IrType::Val`), authorizing
/// runtime element tag-guard elision.
#[derive(Debug)]
pub struct SlotTypeProven {
    inst: ValueId,
}

impl SlotTypeProven {
    /// Attempts to mint a [`SlotTypeProven`] token. Returns `None` if the slot may be
    /// boxed (`IrType::Val`), holey, or nullable.
    #[must_use]
    pub(crate) fn try_from_proven_slot(
        inst: ValueId,
        elem_ty: IrType,
        maybe_holey: bool,
        elem_nullable: bool,
    ) -> Option<Self> {
        if elem_ty == IrType::Val || maybe_holey || elem_nullable {
            return None;
        }
        Some(Self { inst })
    }

    /// The instruction whose slot type check this token authorizes eliding.
    #[must_use]
    pub(crate) fn inst(&self) -> ValueId {
        self.inst
    }
}
