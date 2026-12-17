//! Backend-neutral SSA IR for boajit (IC-B / IC-G).
//!
//! This module is deliberately backend-agnostic: it describes *what* a compiled
//! function computes (typed SSA values, blocks, terminators, entry guards) without
//! committing to any lowering (Cranelift stencils, copy-and-patch, etc. arrive in
//! M1b/M1d). The operation vocabulary itself is the single source of truth in
//! `ops/*.ops`, compiled by `build.rs` into [`ops`] (see [`OpCode`], [`OP_TABLE`]).
//!
//! Bail model (IC-G): the ONLY way to leave a compiled function early is the
//! function-prologue [`Terminator::EntryBail`], taken when an [`EntryGuard`] fails.
//! There is deliberately **no** mid-body `Deopt` terminator.

pub mod ops;

pub mod effect;
pub mod witness;

// The cross-check module validates the `eval_ref` oracle two independent ways:
// vs. the real Boa interpreter (needs NO libz3) and vs. SMT (needs `crate::smt`
// libz3 FFI). The module compiles in ALL test builds so the vs-Boa differential
// check keeps running under `--no-default-features` (e.g. the aarch64 lane); only
// the SMT-dependent items inside are additionally `#[cfg(feature = "smt")]`.
#[cfg(test)]
mod crosscheck;

pub use ops::{
    effect_of, eval_ref, smt_term, OpCode, PushableOp, ALL_OPS, LOWER_HOLE_TABLE, OP_TABLE,
};

use std::collections::{HashMap, HashSet};

/// Effect classification of an op, ordered as a lattice
/// `Pure < ReadsMem < WritesMem < MayGC` (derived `Ord` follows declaration order).
///
/// M1a-1 records this purely as *runtime* metadata (see [`OP_TABLE`] / [`effect_of`]).
/// The type-level effect *forcing* (witness tokens that make an ill-typed effect
/// composition fail to compile) is layered on top of this in M1a-2 — this enum is the
/// seam it will build upon.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Effect {
    /// No observable side effect; depends only on its operands.
    Pure,
    /// May read heap/context memory but does not mutate it.
    ReadsMem,
    /// May mutate heap/context memory.
    WritesMem,
    /// May trigger garbage collection (a safepoint); strongest effect.
    MayGC,
}

/// Backend lowering key: a stable string naming the lowering stencil for an op.
/// Resolved to real machine-code emitters in M1b; here it is just an identifier.
pub type LowerKey = &'static str;

/// Well-known JavaScript property names used during AST lowering, object layout, and runtime reflection.
pub mod js_prop {
    pub const PROTO: &str = "__proto__";
    pub const PROTOTYPE: &str = "prototype";
    pub const CONSTRUCTOR: &str = "constructor";
    pub const LENGTH: &str = "length";
    pub const NAME: &str = "name";
    pub const ITER_IDX: &str = "__iter_idx";
}

/// Well-known JavaScript identifier names.
pub mod js_ident {
    pub const NAN: &str = "NaN";
    pub const INFINITY: &str = "Infinity";
    pub const UNDEFINED: &str = "undefined";
    pub const ARRAY: &str = "Array";
    pub const MATH: &str = "Math";
    pub const NUMBER: &str = "Number";
    pub const IS_NAN: &str = "isNaN";
    pub const IS_FINITE: &str = "isFinite";
}

/// Well-known `Math.*` method and constant property names.
pub mod js_math {
    pub const IMUL: &str = "imul";
    pub const CLZ32: &str = "clz32";
    pub const FROUND: &str = "fround";
    pub const SIGN: &str = "sign";
    pub const HYPOT: &str = "hypot";
    pub const ABS: &str = "abs";
    pub const SQRT: &str = "sqrt";
    pub const FLOOR: &str = "floor";
    pub const CEIL: &str = "ceil";
    pub const ROUND: &str = "round";
    pub const TRUNC: &str = "trunc";
    pub const MIN: &str = "min";
    pub const MAX: &str = "max";
    pub const SIN: &str = "sin";
    pub const COS: &str = "cos";
    pub const TAN: &str = "tan";
    pub const ASIN: &str = "asin";
    pub const ACOS: &str = "acos";
    pub const ATAN: &str = "atan";
    pub const ATAN2: &str = "atan2";
    pub const SINH: &str = "sinh";
    pub const COSH: &str = "cosh";
    pub const TANH: &str = "tanh";
    pub const ASINH: &str = "asinh";
    pub const ACOSH: &str = "acosh";
    pub const ATANH: &str = "atanh";
    pub const EXP: &str = "exp";
    pub const EXPM1: &str = "expm1";
    pub const LOG: &str = "log";
    pub const LOG2: &str = "log2";
    pub const LOG10: &str = "log10";
    pub const LOG1P: &str = "log1p";
    pub const CBRT: &str = "cbrt";
    pub const POW: &str = "pow";
    pub const PI: &str = "PI";
    pub const E: &str = "E";
    pub const LN2: &str = "LN2";
    pub const LN10: &str = "LN10";
    pub const LOG2E: &str = "LOG2E";
    pub const LOG10E: &str = "LOG10E";
    pub const SQRT2: &str = "SQRT2";
    pub const SQRT1_2: &str = "SQRT1_2";
}

/// Well-known `Number.*` method and constant property names.
pub mod js_number {
    pub const IS_INTEGER: &str = "isInteger";
    pub const IS_FINITE: &str = "isFinite";
    pub const IS_NAN: &str = "isNaN";
    pub const IS_SAFE_INTEGER: &str = "isSafeInteger";
    pub const MAX_SAFE_INTEGER: &str = "MAX_SAFE_INTEGER";
    pub const MIN_SAFE_INTEGER: &str = "MIN_SAFE_INTEGER";
    pub const EPSILON: &str = "EPSILON";
    pub const NAN: &str = "NaN";
    pub const POSITIVE_INFINITY: &str = "POSITIVE_INFINITY";
    pub const NEGATIVE_INFINITY: &str = "NEGATIVE_INFINITY";
    pub const MAX_VALUE: &str = "MAX_VALUE";
    pub const MIN_VALUE: &str = "MIN_VALUE";
}

/// Higher-order array method names.
pub mod array_hoc {
    pub const FOR_EACH: &str = "forEach";
    pub const MAP: &str = "map";
    pub const FILTER: &str = "filter";
    pub const REDUCE: &str = "reduce";
}

/// A value type in the backend-neutral IR.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IrType {
    /// 32-bit signed integer (JS small-int fast-path domain).
    I32,
    /// IEEE-754 double (JS `Number`).
    F64,
    /// Boolean (comparison results / branch conditions).
    Bool,
    /// An opaque tagged runtime value (`JitValue`), used at effectful seams.
    Val,
    /// A pointer carrying points-to [`Provenance`] (heap/context references).
    Ptr(Provenance),
}

/// Static metadata for a single op, generated from `ops/*.ops` into [`OP_TABLE`].
#[derive(Debug, Clone, Copy)]
pub struct OpMeta {
    /// The op's name (matches its [`OpCode`] variant).
    pub name: &'static str,
    /// One-line human documentation.
    pub doc: &'static str,
    /// Typed operand list (drives differential fuzz input generation).
    pub inputs: &'static [IrType],
    /// Result type.
    pub output: IrType,
    /// Effect classification.
    pub effect: Effect,
    /// Backend lowering key.
    pub lower: LowerKey,
    /// Whether [`smt_term`] yields a faithful SMT model (`false` for `@opaque`).
    pub has_smt_model: bool,
    /// Whether the op's reference `semantics` is a pure Rust expression over its
    /// operands (`true`) rather than a `@runtime(helper)` dispatch (`false`).
    /// Used by the mask-validation test (IC-C item C): a pure-semantics op MUST be
    /// [`Effect::Pure`]; a `@runtime` op must be at least [`Effect::ReadsMem`].
    pub pure_semantics: bool,
}

/// The role a machine-code hole plays; extended by M1b/M5 (blinding sites).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HoleRole {
    /// A constant immediate embedded in the emitted stencil.
    Immediate,
}

/// Description of a single machine-code hole an op's lowering must patch.
/// `offset` is resolved by `build.rs` from the committed stencil manifests (M1b-2):
/// it is `Some` for every declared hole and `None` only for ops that declare none.
#[derive(Debug, Clone, Copy)]
pub struct HoleDesc {
    /// Stable identifier for the hole (e.g. `"imm"`).
    pub id: &'static str,
    /// Byte offset of the hole within the stencil body, resolved from the
    /// committed stencil manifest at build time (M1b-2).
    pub offset: Option<u32>,
    /// Width of the hole in bytes.
    pub width: u32,
    /// The role this hole plays.
    pub role: HoleRole,
}

/// Lowering hole descriptors for one op; entries are parallel to [`ALL_OPS`].
#[derive(Debug, Clone, Copy)]
pub struct LowerHoleEntry {
    /// The op these holes belong to.
    pub op: OpCode,
    /// The op's backend lowering key (mirrors [`OpMeta::lower`]).
    pub lower: LowerKey,
    /// The holes the lowering must patch (empty if none).
    pub holes: &'static [HoleDesc],
}

/// Identifies an SSA value: either an instruction result or a block parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ValueId(pub u32);

/// Identifies a basic block within an [`IrFunction`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlockId(pub u32);

/// Identifies an [`EntryGuard`] within an [`IrFunction`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct EntryGuardId(pub u32);

/// Points-to provenance for a pointer-typed value (the value it was derived from).
/// M1a-1 records only the defining value; alias/heap analysis arrives later.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Provenance(pub ValueId);

/// A speculated object **shape** identity (hidden-class id) — a newtype over the
/// raw `u32` so it can never be confused with a [`SlotIndex`] or any other bare
/// integer at a call site (M-types #4). `#[repr(transparent)]`, so it is ABI- and
/// layout-identical to `u32`: the conversion at the runtime seam
/// ([`ShapeId::as_u32`]) is zero-cost.
///
/// The two ids are distinct types, so swapping a [`ShapeId`] and a [`SlotIndex`]
/// at a [`FieldMeta`] call site is a **compile error** (the M-types #4 neuter-flip
/// proof — this is the illegal state made unrepresentable):
///
/// ```compile_fail
/// use cit_js::jit::ir::{FieldMeta, ShapeId, SlotIndex};
/// // shape_id wants a ShapeId and slot_index a SlotIndex; swapping them is a
/// // type error that the bare-`u32` representation could never have caught.
/// let _bad = FieldMeta {
///     shape_id: SlotIndex(1),
///     slot_index: ShapeId(0),
/// };
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct ShapeId(pub u32);

impl ShapeId {
    /// The reserved shape id for a dense array allocation — the default when an
    /// [`OpCode::Alloc`] carries no object shape (see
    /// [`IrFunction::alloc_shape_id`]).
    pub const ARRAY: ShapeId = ShapeId(0);

    /// The raw `u32`, for the runtime ABI seam (`boajit_rt_alloc`) and immediate
    /// emission. Zero-cost (`#[repr(transparent)]`).
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self.0
    }
}

/// A fixed **slot index** into an object's backing `[JitValue]` store — a newtype
/// over the raw `u32` so it can never be swapped with a [`ShapeId`] at a call site
/// (M-types #4). `#[repr(transparent)]`; the conversion for slot→byte-offset
/// arithmetic / immediate emission ([`SlotIndex::as_u32`]) is zero-cost.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct SlotIndex(pub u32);

impl SlotIndex {
    /// The raw `u32`, for slot→byte-offset arithmetic and immediate emission.
    /// Zero-cost (`#[repr(transparent)]`).
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self.0
    }
}

/// A callee **body-unit identity** (M-CALLS P1) — a newtype over `u64` so it can
/// never be confused with a [`ShapeId`] or any other bare integer at a call site
/// (M-types #4). `#[repr(transparent)]`; the conversion at the cache-key seam
/// ([`CalleeId::as_u64`]) is zero-cost.
///
/// Derived from `hash(enclosing_unit_id ++ normalized_fn_source_span)` so it is
/// stable and collision-checked the same way `unit_id` is (content-verified in the
/// cache, `tiering.rs:626-647`). The identity is carried on the `CalleeRef` in the
/// `Operands::Call` variant and is compile-time data, not an SSA value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct CalleeId(pub u64);

impl CalleeId {
    /// The raw `u64`, for cache-key construction and identity comparison.
    /// Zero-cost (`#[repr(transparent)]`).
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

/// The typed parameter/return signature of a callee (M-CALLS P1). Carries the
/// declared parameter types and return type so the `build_call_direct` builder can
/// validate arg count + arg types at IR construction time (fail-closed).
///
/// P1 restricts to scalar types (`I32`, `F64`, `Bool`); heap-typed args/returns
/// (`Val`) are P2+.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CalleeSig {
    /// The declared parameter types, in order.
    pub params: Box<[IrType]>,
    /// The declared return type.
    pub ret: IrType,
}

pub use crate::jit::ic_guards::{PicDescriptor, PicStub};

/// A resolved callee reference carried out-of-band on a `CallDirect` node
/// (M-CALLS P1). This is compile-time metadata — not an SSA value — mirroring the
/// [`FieldMeta`] / [`ShapeId`] pattern for out-of-band node data.
///
/// P1 supports only `Direct` (static callee identity); P2 adds `Indirect` (a
/// runtime `Val` callee for first-class function calls).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CalleeRef {
    /// A direct call to a statically-known callee body-unit.
    Direct {
        /// The callee's body-unit identity (cache key).
        callee_id: CalleeId,
        /// The callee's typed signature (param types + return type).
        sig: CalleeSig,
    },
    /// An indirect call via runtime function object.
    Indirect {
        /// The callee's typed signature.
        sig: CalleeSig,
        /// Monomorphic/polymorphic inline cache slot index.
        ic_slot_id: u32,
        /// Optional multi-stub PIC descriptor (up to 4 stubs).
        pic: Option<PicDescriptor>,
    },
}

/// Out-of-band metadata carried by [`OpCode::GetField`] / [`OpCode::SetField`] nodes (M4.3 ICs).
///
/// Represented as an exhaustive `Mono` / `Poly` enum so optimizer passes and backends cannot
/// read a monomorphic `slot_index` while ignoring a polymorphic inline cache (PIC).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FieldMeta {
    /// Monomorphic inline cache matching a single speculated shape and fixed slot index.
    Mono {
        /// The speculated shape the runtime object must match. A mismatch causes
        /// the backend to bail (whole-unit deopt, FAIL-CLOSED).
        shape_id: ShapeId,
        /// The fixed slot index within the backing `[JitValue]` store.
        slot_index: SlotIndex,
    },
    /// Polymorphic inline cache carrying `2..=MAX_PIC_STUBS` `(shape_id, slot_offset, elem_ty)` stubs.
    Poly(PicDescriptor),
}

impl FieldMeta {
    /// Constructs a monomorphic [`FieldMeta`].
    #[inline]
    #[must_use]
    pub const fn mono(shape_id: ShapeId, slot_index: SlotIndex) -> Self {
        Self::Mono { shape_id, slot_index }
    }

    /// Constructs a [`FieldMeta`] from a validated [`PicDescriptor`], normalizing 1-stub PICs to
    /// [`Self::Mono`].
    #[inline]
    #[must_use]
    pub fn from_pic(pic: PicDescriptor) -> Self {
        if pic.stubs.len() == 1 {
            let s = &pic.stubs[0];
            Self::Mono { shape_id: s.shape_id, slot_index: SlotIndex(s.slot_offset as u32) }
        } else {
            Self::Poly(pic)
        }
    }

    /// Returns `true` iff this access is monomorphic ([`Self::Mono`]).
    #[inline]
    #[must_use]
    pub const fn is_mono(&self) -> bool {
        matches!(self, Self::Mono { .. })
    }

    /// Returns `Some((shape_id, slot_index))` iff this access is monomorphic ([`Self::Mono`]).
    #[inline]
    #[must_use]
    pub const fn as_mono(&self) -> Option<(ShapeId, SlotIndex)> {
        match *self {
            Self::Mono { shape_id, slot_index } => Some((shape_id, slot_index)),
            Self::Poly(_) => None,
        }
    }

    /// Returns `Some(&PicDescriptor)` iff this access is polymorphic ([`Self::Poly`]).
    #[inline]
    #[must_use]
    pub const fn as_poly(&self) -> Option<&PicDescriptor> {
        match self {
            Self::Mono { .. } => None,
            Self::Poly(pic) => Some(pic),
        }
    }

    /// Resolves the exact slot index accessed when the receiver is statically known to have `shape`.
    #[inline]
    #[must_use]
    pub fn resolve_slot_for_shape(&self, shape: ShapeId) -> Option<u32> {
        match self {
            Self::Mono { shape_id, slot_index } => {
                (*shape_id == shape).then_some(slot_index.as_u32())
            }
            Self::Poly(pic) => pic
                .stubs
                .iter()
                .find(|s| s.shape_id == shape)
                .and_then(|s| u32::try_from(s.slot_offset).ok()),
        }
    }

    /// Visits every `(shape_id, slot_index)` target that this access may touch.
    #[inline]
    pub fn for_each_target(&self, mut f: impl FnMut(ShapeId, u32)) {
        match self {
            Self::Mono { shape_id, slot_index } => f(*shape_id, slot_index.as_u32()),
            Self::Poly(pic) => {
                for stub in &pic.stubs {
                    f(stub.shape_id, stub.slot_offset as u32);
                }
            }
        }
    }

    /// Returns `true` iff this access has at least one target and `pred(shape_id, slot_index)` holds
    /// for every target.
    #[inline]
    pub fn all_targets(&self, mut pred: impl FnMut(ShapeId, u32) -> bool) -> bool {
        match self {
            Self::Mono { shape_id, slot_index } => pred(*shape_id, slot_index.as_u32()),
            Self::Poly(pic) => {
                !pic.stubs.is_empty()
                    && pic.stubs.iter().all(|s| pred(s.shape_id, s.slot_offset as u32))
            }
        }
    }

    /// Expands this metadata into an owned list of [`crate::jit::ic_guards::PicStub`]s for codegen.
    #[must_use]
    pub fn stubs_for_type(&self, node_ty: IrType) -> Vec<crate::jit::ic_guards::PicStub> {
        match self {
            Self::Mono { shape_id, slot_index } => {
                vec![crate::jit::ic_guards::PicStub::new(
                    *shape_id,
                    slot_index.as_u32() as usize,
                    node_ty,
                )]
            }
            Self::Poly(pic) => pic.stubs.clone(),
        }
    }
}

/// Stack-frame metadata for a return frame (call site) supporting lazy deoptimization during unwinding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReturnFrame {
    /// The SSA instruction value of the call site (`CallDirect` or `CallIndirect`).
    pub call_site: ValueId,
    /// The interpreter bytecode offset to materialize when unwinding this return frame.
    pub bytecode_offset: u32,
    /// The size of the return frame in bytes on the native stack.
    pub frame_size: u32,
    /// Live SSA roots at this call return point, used for provenance tracking.
    pub live_roots: Vec<ValueId>,
    /// Target return address or deopt stub address to rewrite to for lazy deoptimization.
    pub deopt_return_address: Option<u64>,
}

/// A materialized constant carried by a `ConstI32`/`ConstF64` node.
///
/// A constant has no SSA operands: its value lives inline on [`Operands`]
/// (see [`IrFunction::const_value`]) rather than as an SSA operand slice.
/// The backend reads it from there to patch the stencil's immediate hole (M1b-2).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ConstValue {
    /// A 32-bit integer immediate (materialized by `ConstI32`).
    I32(i32),
    /// An IEEE-754 double immediate (materialized by `ConstF64`).
    F64(f64),
}

/// The SSA operands of an instruction, stored in an **arity-shaped** payload so an
/// instruction can never hold an operand count its op-code does not admit (M-types
/// #1). This replaces the old free-form `Vec<ValueId>`, whose length was validated
/// by scattered `inputs.len() != N => UnsupportedShape` runtime guards in both
/// backends; those guards are now dead (the wrong arity is unrepresentable) and
/// deleted. Construction goes exclusively through the typed builders on
/// [`IrFunction`] ([`push_unary`](IrFunction::push_unary) /
/// [`push_binary`](IrFunction::push_binary) / the token-gated `build_*` memory
/// builders / [`push_const_i32`](IrFunction::push_const_i32)), so a mis-arity node
/// cannot be built (see the `compile_fail` proof on `push_binary`).
#[derive(Debug, Clone, PartialEq)]
pub enum Operands {
    /// No SSA operands (e.g. a nullary value op). Constant materializers use the
    /// dedicated [`ConstI32`](Operands::ConstI32) / [`ConstF64`](Operands::ConstF64)
    /// variants, which fold the former `consts` side-table onto the node itself.
    Nullary,
    /// Exactly one SSA operand: unary arithmetic/conversions and `GcSafepoint`.
    Unary([ValueId; 1]),
    /// Exactly two SSA operands: binary arithmetic and comparisons.
    Binary([ValueId; 2]),
    /// Exactly three SSA operands: `Store` (`base`, `idx`, `value`).
    Ternary([ValueId; 3]),
    /// A `ConstI32` materializer: no SSA operands, carrying its `i32` immediate
    /// inline (M-types #2). Folds the former `consts` side-table onto the node, so
    /// a constant node can never exist without — or desync from — its immediate.
    ConstI32(i32),
    /// A `ConstF64` materializer: no SSA operands, carrying its IEEE-754 double
    /// immediate inline (M-types #2). This is why [`Operands`] is `PartialEq` but
    /// not `Eq` (`f64` has no total equality).
    ConstF64(f64),
    /// A static heap/string pointer constant (`IrType::Val`), kept strictly distinct
    /// from [`Operands::ConstF64`] so pointer bits can never be folded or cached as floats.
    ConstPtr(u64),
    /// A shape-guarded `GetField`. `base` is the sole SSA operand; `meta` (the
    /// speculated shape id + fixed slot index) is compile-time shape-IC metadata
    /// folded onto the node (M-types #2), replacing the former `field_metas`
    /// side-table. `meta` is a required field, so a `GetField` node without its
    /// shape-IC data is unrepresentable.
    GetField {
        /// The base object pointer — the only SSA operand.
        base: [ValueId; 1],
        /// Speculated shape + slot index (emitted as immediates by the backend).
        meta: FieldMeta,
    },
    /// A shape-guarded `SetField`. `[base, value]` are the SSA operands.
    SetField {
        /// The `[base, value]` SSA operands.
        addr: [ValueId; 2],
        /// Speculated shape + slot index metadata.
        meta: FieldMeta,
    },
    /// A heap `Alloc`. `count` is the sole SSA operand; `shape_id` is the
    /// compile-time allocation shape folded onto the node (M-types #2), replacing
    /// the former `alloc_shapes` side-table. [`ShapeId::ARRAY`] is the default
    /// (dense array); any other id is a plain object shape.
    Alloc {
        /// The slot count — the only SSA operand.
        count: [ValueId; 1],
        /// The allocation shape id (emitted as the `boajit_rt_alloc` shape arg).
        shape_id: ShapeId,
    },
    /// A bounds-checked `Load`. `addr` = `[base, idx]` are the SSA operands; `len`
    /// is **non-SSA metadata** (the array length the index was checked `< len`),
    /// carried out-of-band and deliberately **excluded from [`as_slice`](Self::as_slice)**
    /// so liveness/stackmaps are byte-identical to threading only `[base, idx]`.
    /// This folds the former `load_lens` side-table onto the node itself (M-types
    /// #1); the SMT verifier (M4.4) recovers the exact length via
    /// [`load_len`](IrFunction::load_len) instead of a fragile positional IR scan.
    Load {
        /// The `[base, idx]` SSA operands (the only live values).
        addr: [ValueId; 2],
        /// The checked array length — non-SSA metadata, never materialized.
        len: ValueId,
    },
    LoadRaw {
        addr: [ValueId; 2],
        len: ValueId,
        kind: crate::value::TypedArrayKind,
    },
    Store {
        addr_val: [ValueId; 3],
        len: ValueId,
    },
    StoreRaw {
        addr_val: [ValueId; 3],
        len: ValueId,
        kind: crate::value::TypedArrayKind,
    },
    /// A direct call (M-CALLS P1). `args` are the SSA operands (the callee's
    /// typed arguments, in order); `callee` is compile-time metadata (callee
    /// identity + typed signature), deliberately excluded from `as_slice`'s
    /// liveness (it is not an SSA value). This is the variadic variant the
    /// design requires (`Box<[ValueId]>`, not `Vec`, preserving the "no
    /// free-form operand vec" posture and byte-stable liveness).
    Call {
        /// The SSA arguments to the callee, in order.
        args: Box<[ValueId]>,
        /// Compile-time callee identity + typed signature (NOT an SSA value).
        callee: CalleeRef,
    },
}

impl Operands {
    /// The **SSA** operands as a slice, in order. `Load`'s out-of-band `len` is
    /// excluded (it is not a live value), so this is exactly the set the backend
    /// stackmap / liveness walk must see — preserving byte-identity with the prior
    /// `Vec<ValueId>` representation.
    #[must_use]
    pub fn as_slice(&self) -> &[ValueId] {
        match self {
            Operands::Nullary => &[],
            Operands::Unary(a) => a,
            Operands::Binary(a) => a,
            Operands::Ternary(a) => a,
            Operands::Load { addr, .. } | Operands::LoadRaw { addr, .. } => addr,
            Operands::Store { addr_val, .. } | Operands::StoreRaw { addr_val, .. } => addr_val,
            // Const materializers have no SSA operands (their immediate is inline).
            Operands::ConstI32(_) | Operands::ConstF64(_) | Operands::ConstPtr(_) => &[],
            // GetField/Alloc expose only their SSA operand; the folded immediate
            // (meta / shape_id) is deliberately excluded, preserving byte-identity
            // with the prior `[base]` / `[count]` liveness sets.
            Operands::GetField { base, .. } => base,
            Operands::SetField { addr, .. } => addr,
            Operands::Alloc { count, .. } => count,
            Operands::Call { args, .. } => args,
        }
    }

    #[must_use]
    pub fn as_slice_mut(&mut self) -> &mut [ValueId] {
        match self {
            Operands::Nullary => &mut [],
            Operands::Unary(a) => a,
            Operands::Binary(a) => a,
            Operands::Ternary(a) => a,
            Operands::Load { addr, .. } | Operands::LoadRaw { addr, .. } => addr,
            Operands::Store { addr_val, .. } | Operands::StoreRaw { addr_val, .. } => addr_val,
            Operands::ConstI32(_) | Operands::ConstF64(_) | Operands::ConstPtr(_) => &mut [],
            Operands::GetField { base, .. } => base,
            Operands::SetField { addr, .. } => addr,
            Operands::Alloc { count, .. } => count,
            Operands::Call { args, .. } => args,
        }
    }

    /// Rewrites every SSA operand matching `old_op` to `new_op`, including out-of-band
    /// `load_len` / `store_len` metadata on memory nodes.
    pub fn rewrite_operand(&mut self, old_op: ValueId, new_op: ValueId) -> bool {
        let mut changed = false;
        for v in self.as_slice_mut() {
            if *v == old_op {
                *v = new_op;
                changed = true;
            }
        }
        match self {
            Operands::Load { len, .. }
            | Operands::LoadRaw { len, .. }
            | Operands::Store { len, .. }
            | Operands::StoreRaw { len, .. }
                if *len == old_op =>
            {
                *len = new_op;
                changed = true;
            }
            _ => {}
        }
        changed
    }

    /// Rewrites every SSA operand mapped by `remap`, including out-of-band `load_len` /
    /// `store_len` metadata on memory nodes.
    pub fn rewrite_operands_batch(
        &mut self,
        mut remap: impl FnMut(ValueId) -> Option<ValueId>,
    ) -> bool {
        let mut changed = false;
        for v in self.as_slice_mut() {
            if let Some(new_v) = remap(*v) {
                *v = new_v;
                changed = true;
            }
        }
        match self {
            Operands::Load { len, .. }
            | Operands::LoadRaw { len, .. }
            | Operands::Store { len, .. }
            | Operands::StoreRaw { len, .. } => {
                if let Some(new_v) = remap(*len) {
                    *len = new_v;
                    changed = true;
                }
            }
            _ => {}
        }
        changed
    }

    /// The checked bounds length recorded on a [`Operands::Load`], else `None`.
    #[must_use]
    pub fn load_len(&self) -> Option<ValueId> {
        match self {
            Operands::Load { len, .. } | Operands::LoadRaw { len, .. } => Some(*len),
            _ => None,
        }
    }

    /// The checked bounds length recorded on a [`Operands::Store`], else `None`.
    #[must_use]
    pub fn store_len(&self) -> Option<ValueId> {
        match self {
            Operands::Store { len, .. } | Operands::StoreRaw { len, .. } => Some(*len),
            _ => None,
        }
    }

    /// Returns a new `Operands` with all `ValueId` operands mapped using `map`.
    #[must_use]
    pub fn map_values(&self, mut map: impl FnMut(ValueId) -> ValueId) -> Self {
        match self {
            Operands::Nullary => Operands::Nullary,
            Operands::Unary([a]) => Operands::Unary([map(*a)]),
            Operands::Binary([a, b]) => Operands::Binary([map(*a), map(*b)]),
            Operands::Ternary([a, b, c]) => Operands::Ternary([map(*a), map(*b), map(*c)]),
            Operands::ConstI32(v) => Operands::ConstI32(*v),
            Operands::ConstF64(v) => Operands::ConstF64(*v),
            Operands::ConstPtr(p) => Operands::ConstPtr(*p),
            Operands::GetField { base: [b], meta } => {
                Operands::GetField { base: [map(*b)], meta: meta.clone() }
            }
            Operands::SetField { addr: [a, b], meta } => {
                Operands::SetField { addr: [map(*a), map(*b)], meta: meta.clone() }
            }
            Operands::Alloc { count: [c], shape_id } => {
                Operands::Alloc { count: [map(*c)], shape_id: *shape_id }
            }
            Operands::Load { addr: [a, b], len } => {
                Operands::Load { addr: [map(*a), map(*b)], len: map(*len) }
            }
            Operands::LoadRaw { addr: [a, b], len, kind } => {
                Operands::LoadRaw { addr: [map(*a), map(*b)], len: map(*len), kind: *kind }
            }
            Operands::Store { addr_val: [a, b, c], len } => {
                Operands::Store { addr_val: [map(*a), map(*b), map(*c)], len: map(*len) }
            }
            Operands::StoreRaw { addr_val: [a, b, c], len, kind } => Operands::StoreRaw {
                addr_val: [map(*a), map(*b), map(*c)],
                len: map(*len),
                kind: *kind,
            },
            Operands::Call { args, callee } => Operands::Call {
                args: args.iter().map(|&v| map(v)).collect(),
                callee: callee.clone(),
            },
        }
    }

    /// Builds an arity-shaped payload from the flat operand list handed to
    /// [`push_inst`](IrFunction::push_inst). `push_inst` rejects the token-gated
    /// memory ops (`Load`/`Store`/`GetField`, built via their `build_*` methods)
    /// and the const ops (built via `push_const_*`), so `op` here is always a plain
    /// value op whose SSA arity equals `OP_TABLE[op].inputs.len()` (0..=3).
    ///
    /// # Panics
    /// Panics if `inputs.len()` exceeds 3, or (in debug) disagrees with the op's
    /// SSOT arity — an internal invariant violation, not reachable from valid IR.
    fn from_op_inputs(op: OpCode, inputs: &[ValueId]) -> Operands {
        debug_assert_eq!(
            inputs.len(),
            OP_TABLE[op as usize].inputs.len(),
            "{op:?}: operand count {} disagrees with OP_TABLE SSOT arity {}",
            inputs.len(),
            OP_TABLE[op as usize].inputs.len(),
        );
        // `Alloc` carries a folded `shape_id`; the flat-input path (e.g. a plain
        // array `Alloc` via `push_inst`) defaults it to `ShapeId::ARRAY`. Object
        // allocations set a non-default shape via `push_alloc`.
        if op == OpCode::Alloc {
            return Operands::Alloc { count: [inputs[0]], shape_id: ShapeId::ARRAY };
        }
        match inputs {
            [] => Operands::Nullary,
            [a] => Operands::Unary([*a]),
            [a, b] => Operands::Binary([*a, *b]),
            [a, b, c] => Operands::Ternary([*a, *b, *c]),
            _ => panic!("{op:?}: unsupported operand arity {}", inputs.len()),
        }
    }
}

/// A single SSA instruction: an op applied to typed operands, producing one value.
#[derive(Debug, Clone)]
pub struct Node {
    /// The operation performed.
    pub op: OpCode,
    /// The op's SSA operands, in an arity-shaped payload (M-types #1).
    pub operands: Operands,
    /// The result type of this instruction.
    pub ty: IrType,
}

impl Node {
    /// The instruction's SSA operands as a slice, in order (delegates to
    /// [`Operands::as_slice`]). This is the canonical positional accessor every
    /// consumer (verifier, both backends, liveness) uses in place of the former
    /// `node.inputs` field.
    #[must_use]
    pub fn operands(&self) -> &[ValueId] {
        self.operands.as_slice()
    }
}

/// A structural operand-typing violation reported by
/// [`IrFunction::verify_operand_types`]: an SSA operand whose value-type is
/// incompatible with its op's SSOT signature (`OP_TABLE[op].inputs`).
///
/// This is a "can't happen" for well-lowered IR — it is a compiler-internal
/// invariant. It is surfaced as a value (not a panic) so each caller chooses the
/// reaction: a `debug_assert` at the end of lowering makes a lowering bug loud in
/// debug/test builds, while tests assert on it directly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OperandTypeError {
    /// The block holding the offending instruction.
    pub block: BlockId,
    /// The op whose operand is mistyped.
    pub op: OpCode,
    /// The zero-based index of the offending SSA operand.
    pub operand_index: usize,
    /// The type the op's SSOT signature declares for that operand.
    pub expected: IrType,
    /// The value-type actually found on the operand.
    pub found: IrType,
}

/// How a basic block transfers control. `EntryBail` is the only early-exit (IC-G).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Terminator {
    /// Unconditional jump, passing block arguments to the target's parameters.
    Jump {
        /// Target block.
        target: BlockId,
        /// Arguments bound to the target block's parameters.
        args: Vec<ValueId>,
    },
    /// Conditional branch on a `Bool` value.
    Brif {
        /// The boolean condition value.
        cond: ValueId,
        /// Block taken when `cond` is true.
        then_block: BlockId,
        /// Arguments for `then_block`.
        then_args: Vec<ValueId>,
        /// Block taken when `cond` is false.
        else_block: BlockId,
        /// Arguments for `else_block`.
        else_args: Vec<ValueId>,
    },
    /// Return from the function, optionally with a value.
    Return {
        /// The returned value, if any.
        value: Option<ValueId>,
    },
    /// Prologue bail to the interpreter after a failed [`EntryGuard`] (IC-G).
    /// This is the ONLY early-exit mechanism; there is no mid-body deopt.
    EntryBail {
        /// The entry guard whose failure triggers this bail.
        guard: EntryGuardId,
    },
}

/// A basic block: parameters (phis), instructions (by result [`ValueId`]), terminator.
#[derive(Debug, Clone)]
pub struct Block {
    /// SSA values that are parameters of this block.
    pub params: Vec<ValueId>,
    /// SSA values produced by instructions in this block, in program order.
    ///
    /// `pub(crate)`, not `pub`: this instruction stream is appended to ONLY by the
    /// module-private `insert_inst`, which every builder funnels through. Keeping the
    /// write path off the public API means a hand-built memory/const node can never be
    /// spliced in behind the token/const gate (M-types #3 second-door seal).
    pub(crate) insts: Vec<ValueId>,
    /// How control leaves this block.
    pub term: Terminator,
}

impl Block {
    /// Public read-only access to instruction sequence IDs in sequence order.
    #[must_use]
    pub fn insts(&self) -> &[ValueId] {
        &self.insts
    }
}

/// A function-prologue type guard (IC-G): asserts an entry value's type; on failure
/// the prologue takes the [`Terminator::EntryBail`] edge to the interpreter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EntryGuard {
    /// The SSA value whose runtime type is asserted at entry.
    pub value: ValueId,
    /// The type the value is guarded to have.
    pub expected: IrType,
}

/// Definition site of an SSA value: an instruction result or a block parameter.
#[derive(Debug, Clone)]
enum ValueDef {
    /// Result of the given instruction.
    Inst(Node),
    /// A parameter of the given block, with its declared type.
    Param {
        /// The owning block.
        block: BlockId,
        /// The parameter's type.
        ty: IrType,
    },
}

/// A backend-neutral SSA function plus a minimal builder API.
///
/// Identifies a loop header within an [`IrFunction`] — a newtype over `u32`
/// so it cannot be swapped with a `ShapeId`, `SlotIndex`, or `BlockId` (M-types #4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct LoopId(pub u32);

impl LoopId {
    /// The raw `u32`, for immediate emission and indexing.
    /// Zero-cost (`#[repr(transparent)]`).
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self.0
    }
}

/// SSA values live in a single dense arena ([`ValueId`] indexes it), whether they
/// are instruction results or block parameters. Blocks reference their values by id.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoopHeader {
    pub loop_id: LoopId,
    pub block: BlockId,
}

/// A token type alias for a general shape guard (M1).
pub type ShapeGuard = witness::ShapeGuard<()>;

/// A hoisted pre-header bounds guard asserting `UInt32(idx_max) < UInt32(arr_len)`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PreHeaderBoundsGuard {
    pub preheader: BlockId,
    pub base: ValueId,
    pub idx_max: ValueId,
    pub arr_len: ValueId,
    pub entry_cond: Option<ValueId>,
}

#[derive(Debug, Clone)]
pub struct IrFunction {
    values: Vec<ValueDef>,
    blocks: Vec<Block>,
    entry: BlockId,
    entry_guards: Vec<EntryGuard>,
    /// Monotonic memory epoch (IC-D). Bumped whenever an instruction with effect
    /// `>= WritesMem` (a write or a GC safepoint) is inserted, invalidating every
    /// witness token minted at an earlier epoch. See [`witness`].
    mem_epoch: witness::Epoch,
    /// Instructions whose overflow bail has been proven elidable by a discharged
    /// SMT no-overflow obligation (M3). An entry is inserted ONLY by
    /// [`mark_overflow_proven`](Self::mark_overflow_proven), which consumes an
    /// unforgeable [`witness::NoOverflow`] token; the backend reads it via
    /// [`is_overflow_proven`](Self::is_overflow_proven) to decide whether to emit
    /// the `jo` guard. Empty by default, so *no proof ⇒ check retained*.
    proven_no_overflow: HashSet<ValueId>,
    /// Instructions whose bounds check has been proven elidable by a discharged
    /// SMT bounds obligation (M4.4). An entry is inserted ONLY by
    /// [`mark_bounds_proven`](Self::mark_bounds_proven), which consumes an
    /// unforgeable [`witness::InBounds`] token minted from proof; the backend reads
    /// it via [`is_bounds_proven`](Self::is_bounds_proven) to decide whether to
    /// emit the bounds-check branch. Empty by default: *no proof ⇒ check retained*.
    proven_inbounds: HashSet<ValueId>,
    proven_types: HashSet<ValueId>,
    proven_shape: HashSet<ValueId>,
    /// Memory/field instructions (`Load`, `LoadRaw`, `Store`, `StoreRaw`, `GetField`,
    /// `SetField`, `ArrayLen`) whose receiver operand (`ops[0]`) is proven non-nullish.
    proven_receiver_non_null: HashSet<ValueId>,
    /// SSA values (`BlockParam`, `Alloc`, `CreateContext`, or nullish-guarded values)
    /// proven non-nullish by consuming a [`witness::NonNullish`] token.
    proven_value_non_null: HashSet<ValueId>,
    preheader_bounds_guards: Vec<PreHeaderBoundsGuard>,
    /// P1 callee entry addresses (M-CALLS): populated by the compilation driver
    /// AFTER each callee body-unit is compiled + published. The backend reads this
    /// via [`callee_entry_addr`](Self::callee_entry_addr) to emit `CallDirect`
    /// nodes as native calls. Empty until the driver sets them — a missing entry
    /// at emit time is a fail-closed error.
    callee_entry_addrs: HashMap<CalleeId, u64>,
    loop_headers: Vec<LoopHeader>,
    self_callee_id: Option<CalleeId>,
    /// Return frame metadata for call sites to support lazy deoptimization during unwinding.
    return_frames: Vec<ReturnFrame>,
    /// Allocations proven non-escaping (suitable for stack allocation or SRA).
    non_escaping_allocs: HashSet<ValueId>,
    /// Entry block parameters backed by freshly marshaled transactional shadow buffers
    /// that are discarded on bail before any copy-back to live JS objects.
    transactional_shadow_params: HashSet<ValueId>,
    /// Guaranteed non-null heap shapes for specialized per-function entry parameters
    /// (`FnEntryParamSpec::DenseArray` -> `ShapeId::ARRAY`, `TypedArray(k)` -> `k.shape_id()`).
    entry_param_shapes: rustc_hash::FxHashMap<ValueId, ShapeId>,
    /// Direct callees proven infallible (acyclic and containing zero bail paths).
    infallible_callees: HashSet<CalleeId>,
    /// True when this internal Tier-2 Cranelift callee receives a trailing `call_depth: i32`
    /// register parameter instead of reading thread-local `ExecBudget`.
    uses_reg_call_depth: bool,
    /// True when this internal Tier-2 Cranelift callee uses a single `i64` return register
    /// (omitting the unused `f64` lane on dual-register Unix ABIs).
    uses_single_i64_ret: bool,
    /// Direct callees expecting a trailing `call_depth: i32` register argument.
    reg_call_depth_callees: HashSet<CalleeId>,
    /// Direct callees returning a single `i64` status/value register.
    single_i64_ret_callees: HashSet<CalleeId>,
    /// Fast lookup of entry-block `ConstI32` values by immediate `i32`.
    const_i32_map: rustc_hash::FxHashMap<i32, ValueId>,
    /// Fast lookup of entry-block `ConstF64` values by raw IEEE-754 `u64` bits.
    const_f64_map: rustc_hash::FxHashMap<u64, ValueId>,
}

impl Default for IrFunction {
    fn default() -> Self {
        Self::new()
    }
}

mod builder;
mod queries_and_metadata;
#[cfg(test)]
mod tests;
mod verification_and_proofs;
