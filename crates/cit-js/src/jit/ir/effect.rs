//! Type-level effect lattice (IC-C, review item G): compile-time *forcing* layered
//! on top of the runtime [`Effect`] enum.
//!
//! The runtime `Effect` enum drives data-driven passes; this module makes the same
//! lattice `Pure < ReadsMem < WritesMem < MayGC` visible to the *type checker* so
//! that a pass which is only sound below a ceiling cannot even be *called* on a node
//! whose effect exceeds that ceiling — it fails to compile.
//!
//! # How the forcing works
//! - Each lattice level is a zero-sized marker type ([`Pure`], [`ReadsMem`],
//!   [`WritesMem`], [`MayGC`]).
//! - [`EffectLevel`] is a *sealed* trait (cannot be implemented downstream) that
//!   ties each marker back to its runtime [`Effect`] via [`EffectLevel::RUNTIME`].
//! - [`AtMost<Ceiling>`] is the compile-time order relation: `E: AtMost<C>` holds
//!   iff `E`'s level is `<=` `C`'s level. It is implemented ONLY for the legal
//!   pairs, so e.g. `WritesMem: AtMost<ReadsMem>` does not exist and any attempt to
//!   use it is a type error.
//! - [`Typed<E>`] tags a [`ValueId`] with its effect ceiling. A pass generic over
//!   `E: AtMost<ReadsMem>` accepts `Typed<Pure>`/`Typed<ReadsMem>` but rejects
//!   `Typed<WritesMem>`/`Typed<MayGC>` at compile time.
//!
//! # The single trusted bridge
//! `IrFunction::classify_effect` is
//! the ONLY place a runtime [`Effect`] is turned into a type-level marker (a single
//! `match`). Everywhere else the marker flows through generics and is checked by the
//! compiler.
//!
//! # Absence-by-construction of mid-function deopt
//! There is deliberately **no** `MayDeopt` marker in this lattice and **no** `Deopt`
//! instruction/terminator in the IR (see [`Terminator`](crate::jit::ir::Terminator)).
//! The runtime→type bridge `match` is exhaustive over the four [`Effect`] variants,
//! so introducing a fifth (e.g. a `MayDeopt`) would fail to compile until every
//! bridge is updated — the absence is enforced, not merely documented.

use core::marker::PhantomData;

use crate::jit::ir::{Effect, ValueId};

mod sealed {
    /// Seals [`EffectLevel`](super::EffectLevel) so no type outside this module can
    /// claim to be an effect level (keeps the lattice closed and the bridge total).
    pub trait Sealed {}
}

/// A type-level effect level. Sealed: the only implementors are the four markers
/// [`Pure`], [`ReadsMem`], [`WritesMem`], [`MayGC`].
pub trait EffectLevel: sealed::Sealed {
    /// The runtime [`Effect`] this level corresponds to (type→runtime direction;
    /// the reverse direction goes exclusively through the trusted bridge match).
    const RUNTIME: Effect;
}

/// Marker: no observable side effect (lattice bottom).
#[derive(Debug, Clone, Copy, Default)]
pub struct Pure;
/// Marker: may read memory but not mutate it.
#[derive(Debug, Clone, Copy, Default)]
pub struct ReadsMem;
/// Marker: may mutate memory.
#[derive(Debug, Clone, Copy, Default)]
pub struct WritesMem;
/// Marker: may trigger garbage collection (lattice top).
#[derive(Debug, Clone, Copy, Default)]
pub struct MayGC;

impl sealed::Sealed for Pure {}
impl sealed::Sealed for ReadsMem {}
impl sealed::Sealed for WritesMem {}
impl sealed::Sealed for MayGC {}

impl EffectLevel for Pure {
    const RUNTIME: Effect = Effect::Pure;
}
impl EffectLevel for ReadsMem {
    const RUNTIME: Effect = Effect::ReadsMem;
}
impl EffectLevel for WritesMem {
    const RUNTIME: Effect = Effect::WritesMem;
}
impl EffectLevel for MayGC {
    const RUNTIME: Effect = Effect::MayGC;
}

/// Compile-time lattice order: `E: AtMost<Ceiling>` holds iff `E`'s effect level is
/// `<=` `Ceiling`'s. Implemented ONLY for the legal pairs, so an out-of-ceiling use
/// (e.g. a `WritesMem` node given to a pass bounded by `AtMost<ReadsMem>`) is a
/// compile error.
///
/// # Compile-fail demonstration (documented; MUST NOT compile)
/// A `trybuild` test is intentionally not used here because it would require adding
/// a dev-dependency (reserved for M1d); the negative case is documented instead and
/// the positive cases are covered by the module tests.
///
/// ```compile_fail
/// use cit_js::jit::ir::effect::{AtMost, ReadsMem, Typed, WritesMem};
/// // A pass sound only up to ReadsMem.
/// fn reads_only<E: AtMost<ReadsMem>>(_n: &Typed<E>) {}
/// // A WritesMem node does NOT satisfy AtMost<ReadsMem> => this fails to compile.
/// fn call_it(n: &Typed<WritesMem>) {
///     reads_only(n);
/// }
/// ```
pub trait AtMost<Ceiling: EffectLevel>: EffectLevel {}

// Pure <= everything.
impl AtMost<Pure> for Pure {}
impl AtMost<ReadsMem> for Pure {}
impl AtMost<WritesMem> for Pure {}
impl AtMost<MayGC> for Pure {}
// ReadsMem <= ReadsMem, WritesMem, MayGC.
impl AtMost<ReadsMem> for ReadsMem {}
impl AtMost<WritesMem> for ReadsMem {}
impl AtMost<MayGC> for ReadsMem {}
// WritesMem <= WritesMem, MayGC.
impl AtMost<WritesMem> for WritesMem {}
impl AtMost<MayGC> for WritesMem {}
// MayGC <= MayGC only.
impl AtMost<MayGC> for MayGC {}

/// An SSA [`ValueId`] tagged at the type level with its op's effect ceiling `E`.
///
/// Instances are minted ONLY by the trusted bridge
/// (`IrFunction::classify_effect`),
/// which is the single point where a runtime effect is asserted as a type. Once
/// minted, the marker flows purely through generics and is compiler-checked.
#[derive(Debug, Clone, Copy)]
pub struct Typed<E: EffectLevel> {
    value: ValueId,
    _level: PhantomData<E>,
}

impl<E: EffectLevel> Typed<E> {
    /// Mints a typed handle. `pub(crate)` so only in-crate code (the trusted bridge)
    /// can assert an effect level; external code must obtain `Typed` values through
    /// the bridge and cannot fabricate a mismatched level.
    pub(crate) fn new(value: ValueId) -> Self {
        Self { value, _level: PhantomData }
    }

    /// The underlying SSA value.
    #[must_use]
    pub fn value(self) -> ValueId {
        self.value
    }

    /// The runtime effect this handle's level corresponds to.
    #[must_use]
    pub fn runtime_effect(self) -> Effect {
        E::RUNTIME
    }
}

/// A pass step that is sound ONLY for nodes with effect `<= ReadsMem`: such a node
/// has no observable write, so if its result is unused it may be eliminated (or
/// freely reordered w.r.t. writes). Callable ONLY on `Typed<E>` where
/// `E: AtMost<ReadsMem>`; passing a `WritesMem`/`MayGC` node fails to compile.
///
/// This is a real consumer of the type-level lattice: it is invoked from
/// [`IrFunction::eliminable_pure_values`](crate::jit::ir::IrFunction::eliminable_pure_values)
/// via the trusted bridge, where only the `Pure`/`ReadsMem` arms can call it.
#[must_use]
pub fn eliminable_if_unused<E: AtMost<ReadsMem>>(node: Typed<E>) -> ValueId {
    node.value()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Positive compile-time check: `AtMost` bounds are satisfied for every legal
    /// pair. If any legal `impl AtMost` were missing this generic helper would fail
    /// to instantiate below.
    fn assert_at_most<E: AtMost<C>, C: EffectLevel>() {}

    #[test]
    fn at_most_holds_for_all_legal_pairs() {
        // Pure <= all four.
        assert_at_most::<Pure, Pure>();
        assert_at_most::<Pure, ReadsMem>();
        assert_at_most::<Pure, WritesMem>();
        assert_at_most::<Pure, MayGC>();
        // ReadsMem <= ReadsMem/WritesMem/MayGC.
        assert_at_most::<ReadsMem, ReadsMem>();
        assert_at_most::<ReadsMem, WritesMem>();
        assert_at_most::<ReadsMem, MayGC>();
        // WritesMem <= WritesMem/MayGC.
        assert_at_most::<WritesMem, WritesMem>();
        assert_at_most::<WritesMem, MayGC>();
        // MayGC <= MayGC.
        assert_at_most::<MayGC, MayGC>();
    }

    #[test]
    fn runtime_projection_matches_lattice_order() {
        assert_eq!(Pure::RUNTIME, Effect::Pure);
        assert_eq!(ReadsMem::RUNTIME, Effect::ReadsMem);
        assert_eq!(WritesMem::RUNTIME, Effect::WritesMem);
        assert_eq!(MayGC::RUNTIME, Effect::MayGC);
        assert!(Pure::RUNTIME < ReadsMem::RUNTIME);
        assert!(ReadsMem::RUNTIME < WritesMem::RUNTIME);
        assert!(WritesMem::RUNTIME < MayGC::RUNTIME);
    }

    #[test]
    fn eliminable_accepts_reads_or_below() {
        // Legal: a Pure and a ReadsMem node are eliminable-when-unused.
        let p = Typed::<Pure>::new(ValueId(7));
        let r = Typed::<ReadsMem>::new(ValueId(9));
        assert_eq!(eliminable_if_unused(p), ValueId(7));
        assert_eq!(eliminable_if_unused(r), ValueId(9));
        // NOTE: `eliminable_if_unused(Typed::<WritesMem>::new(..))` is rejected by
        // the compiler (WritesMem: AtMost<ReadsMem> is not implemented) — see the
        // `compile_fail` doctest on `AtMost`.
    }
}
