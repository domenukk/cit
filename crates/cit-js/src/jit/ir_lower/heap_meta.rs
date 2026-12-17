//! Heap-metadata join-semilattice ([`HeapMeta`], [`ObjectMeta`]) and scoped
//! per-symbol metadata table ([`SymbolMetaTable`]) (`boajit::jit::ir_lower::heap_meta`).

use std::collections::HashMap;
use std::hash::{Hash, Hasher};

use boa_interner::Sym;

use crate::jit::ir::{IrType, ValueId};
use crate::value::{RopeString, TypedArrayKind};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct TypedArrayMeta {
    pub(super) kind: TypedArrayKind,
    pub(super) len: u32,
    pub(super) elem_ty: IrType,
    pub(super) elem_size: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ArrayMeta {
    pub(super) len: u32,
    pub(super) elem_ty: IrType,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct DynamicArrayMeta {
    pub(super) elem_ty: IrType,
    /// `true` for `new Array(len)` allocations whose slots start uninitialized (`ValueTag::Undefined`),
    /// so loads MUST retain runtime tag checks (never `mark_type_proven`) and array HOC methods
    /// (`.map`/`.filter`/`.forEach`/`.reduce`) MUST fail closed to Boa for exact hole-skipping semantics.
    pub(super) maybe_holey: bool,
}

/// Static metadata for a natively-allocated object literal, keyed by the `Alloc`'s
/// SSA `Val` in `Lowerer::object_meta`. `shape_id` is the identity assigned by
/// the shape registry; the registry itself tracks property name -> slot index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ObjectMeta {
    pub(super) shape_id: u32,
    pub(super) elem_ty: IrType,
    pub(super) slot_types: Vec<IrType>,
    pub(super) proto: Option<ValueId>,
    pub(super) possible_shapes: Vec<ObjectMeta>,
}

/// The heap metadata a loop/branch may carry across a CFG edge on an `IrType::Val` phi.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum HeapMeta {
    Array(ArrayMeta),
    DynamicArray(DynamicArrayMeta),
    Object(ObjectMeta),
    String(RopeString),
    DynamicString,
    TypedArray(TypedArrayMeta),
    DynamicTypedArray(TypedArrayKind),
    Function(Sym),
}

impl ObjectMeta {
    /// Collects flat, deduplicated shape entries (with empty nested `possible_shapes`),
    /// capped at [`crate::jit::ic_guards::MAX_PIC_STUBS`]. Returns `None` on cap overflow.
    pub(super) fn meet(lhs: &Self, rhs: &Self) -> Option<Self> {
        if lhs == rhs {
            return Some(lhs.clone());
        }
        let mut flat: Vec<ObjectMeta> = Vec::new();
        let mut push_flat = |src: &ObjectMeta| -> bool {
            let mut single = |m: &ObjectMeta| -> bool {
                if flat.iter().any(|u| u.shape_id == m.shape_id) {
                    return true;
                }
                if flat.len() >= crate::jit::ic_guards::MAX_PIC_STUBS {
                    return false;
                }
                flat.push(ObjectMeta {
                    shape_id: m.shape_id,
                    elem_ty: m.elem_ty,
                    slot_types: m.slot_types.clone(),
                    proto: None,
                    possible_shapes: Vec::new(),
                });
                true
            };
            if !single(src) {
                return false;
            }
            for ps in &src.possible_shapes {
                if !single(ps) {
                    return false;
                }
            }
            true
        };
        if !push_flat(lhs) || !push_flat(rhs) || flat.is_empty() {
            return None;
        }
        let mut primary = flat.remove(0);
        if flat.is_empty() && lhs.proto == rhs.proto {
            primary.proto = lhs.proto;
        }
        primary.possible_shapes = flat;
        Some(primary)
    }

    pub(super) fn all_shape_ids(&self) -> impl Iterator<Item = u32> + '_ {
        std::iter::once(self.shape_id).chain(self.possible_shapes.iter().map(|p| p.shape_id))
    }

    pub(super) fn is_subsumed_by(&self, target: &Self) -> bool {
        if self == target {
            return true;
        }
        if target.proto.is_some()
            && (self.shape_id != target.shape_id || self.proto != target.proto)
        {
            return false;
        }
        self.all_shape_ids().all(|sid| target.all_shape_ids().any(|tsid| tsid == sid))
    }

    pub(super) fn hash_into(&self, hasher: &mut impl Hasher) {
        self.shape_id.hash(hasher);
        self.elem_ty.hash(hasher);
        self.slot_types.hash(hasher);
        self.proto.is_some().hash(hasher);
        self.possible_shapes.len().hash(hasher);
        for ps in &self.possible_shapes {
            ps.shape_id.hash(hasher);
            ps.elem_ty.hash(hasher);
            ps.slot_types.hash(hasher);
        }
    }
}

impl HeapMeta {
    /// Single SSOT join-semilattice meet across CFG merges (`if`, `select`, `switch`, loops).
    /// Never merges `Some(meta)` with `None` (null/undefined/unknown) and bounds polymorphic
    /// object shapes to a flat, deduplicated set of at most `MAX_PIC_STUBS` entries.
    pub(super) fn meet(lhs: Option<&Self>, rhs: Option<&Self>) -> Option<Self> {
        let (Some(a), Some(b)) = (lhs, rhs) else {
            return None;
        };
        if a == b {
            return Some(a.clone());
        }
        match (a, b) {
            (Self::Object(m1), Self::Object(m2)) => ObjectMeta::meet(m1, m2).map(Self::Object),
            (Self::Array(a1), Self::Array(a2)) if a1.elem_ty == a2.elem_ty => {
                Some(Self::DynamicArray(DynamicArrayMeta {
                    elem_ty: a1.elem_ty,
                    maybe_holey: false,
                }))
            }
            (Self::Array(a1), Self::DynamicArray(d)) | (Self::DynamicArray(d), Self::Array(a1))
                if a1.elem_ty == d.elem_ty =>
            {
                Some(Self::DynamicArray(*d))
            }
            (Self::DynamicArray(d1), Self::DynamicArray(d2)) if d1.elem_ty == d2.elem_ty => {
                Some(Self::DynamicArray(DynamicArrayMeta {
                    elem_ty: d1.elem_ty,
                    maybe_holey: d1.maybe_holey || d2.maybe_holey,
                }))
            }
            (Self::TypedArray(t1), Self::TypedArray(t2)) if t1.kind == t2.kind => {
                Some(Self::DynamicTypedArray(t1.kind))
            }
            (Self::TypedArray(t), Self::DynamicTypedArray(k))
            | (Self::DynamicTypedArray(k), Self::TypedArray(t))
                if t.kind == *k =>
            {
                Some(Self::DynamicTypedArray(*k))
            }
            (Self::String(_) | Self::DynamicString, Self::String(_) | Self::DynamicString) => {
                Some(Self::DynamicString)
            }
            _ => None,
        }
    }

    /// Returns `true` iff a runtime value described by `self` is guaranteed to satisfy
    /// every invariant assumed by `target` (used as the sole CFG edge-argument check).
    pub(super) fn is_subsumed_by(&self, target: &Self) -> bool {
        if self == target {
            return true;
        }
        match (self, target) {
            (Self::String(_), Self::DynamicString) => true,
            (Self::Array(a), Self::DynamicArray(d)) => a.elem_ty == d.elem_ty,
            (Self::DynamicArray(a), Self::DynamicArray(d)) => {
                a.elem_ty == d.elem_ty && (!a.maybe_holey || d.maybe_holey)
            }
            (Self::TypedArray(t), Self::DynamicTypedArray(k)) => t.kind == *k,
            (Self::Object(a), Self::Object(t)) => a.is_subsumed_by(t),
            _ => false,
        }
    }

    pub(super) fn hash_into(&self, hasher: &mut impl Hasher) {
        std::mem::discriminant(self).hash(hasher);
        match self {
            Self::Array(m) => {
                m.len.hash(hasher);
                m.elem_ty.hash(hasher);
            }
            Self::DynamicArray(m) => {
                m.elem_ty.hash(hasher);
                m.maybe_holey.hash(hasher);
            }
            Self::Object(m) => m.hash_into(hasher),
            Self::String(r) => r.flatten().hash(hasher),
            Self::DynamicString => {}
            Self::TypedArray(m) => {
                m.kind.hash(hasher);
                m.len.hash(hasher);
                m.elem_ty.hash(hasher);
                m.elem_size.hash(hasher);
            }
            Self::DynamicTypedArray(k) => k.hash(hasher),
            Self::Function(s) => s.hash(hasher),
        }
    }
}

/// Scoped per-symbol heap metadata table, kept in atomic lockstep with `Lowerer::env`
/// across lexical scopes (`record_shadow`/`pop_scope`), assignments, destructuring, and joins.
#[derive(Debug, Clone, Default)]
pub(super) struct SymbolMetaTable {
    entries: HashMap<Sym, HeapMeta>,
}

impl SymbolMetaTable {
    pub(super) fn get(&self, sym: &Sym) -> Option<&HeapMeta> {
        self.entries.get(sym)
    }

    pub(super) fn set(&mut self, sym: Sym, meta: Option<HeapMeta>) {
        match meta {
            Some(m) => {
                self.entries.insert(sym, m);
            }
            None => {
                self.entries.remove(&sym);
            }
        }
    }

    pub(super) fn retain_syms(&mut self, keep: &[Sym]) {
        self.entries.retain(|sym, _| keep.contains(sym));
    }
}

#[derive(Debug, Clone)]
pub(super) struct ScopeShadowEntry {
    pub(super) sym: Sym,
    pub(super) prev_val: Option<ValueId>,
    pub(super) prev_immutable: bool,
    pub(super) prev_meta: Option<HeapMeta>,
}
