//! Shape registry (M4.3): maps ordered property-key sets to unique shape identities.
//!
//! A **shape** is a hidden-class / transition-map identity for a boajit object. Two
//! objects that carry the same ordered set of string keys share the same shape and
//! therefore the same property-to-slot-index mapping, so a shape-guarded field read
//! (`obj.field`) can skip the key lookup entirely.
//!
//! The registry is a global (thread-local) singleton: [`register`] interns a key set
//! and returns its `u32` shape id; [`slot_index`] resolves a (shape, key) pair to
//! the fixed slot index.

use crate::jit::ir::IrType;
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

/// Descriptor for an accessor property (`get` / `set`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub struct AccessorDescriptor {
    /// Optional getter function name or identity.
    pub getter: Option<String>,
    /// Optional setter function name or identity.
    pub setter: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlotTypeState {
    Known(IrType),
    Polymorphic,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ShapeInternKey {
    data_keys: Vec<String>,
    accessors: Vec<(String, AccessorDescriptor)>,
}

/// Descriptor for a single shape: the ordered property keys and their slot indices,
/// plus optional accessor descriptors for getter/setter properties.
#[derive(Debug, Clone)]
struct ShapeDescriptor {
    /// Property name → slot index. Built from the ordered key list at registration
    /// time, so `key_order[i]` maps to slot index `i`.
    slots: HashMap<String, u32>,
    /// Property name → accessor descriptor for get/set properties.
    accessors: HashMap<String, AccessorDescriptor>,
    /// Monotonic slot type state (`Known(ty)` widening to `Polymorphic` on conflict).
    slot_types: HashMap<u32, SlotTypeState>,
    /// Pre-materialized ordered property names.
    ordered_keys: Vec<String>,
    /// Pre-materialized shared SlotKey slice for zero-clone slow-path object allocation.
    slot_keys: Arc<[crate::value::SlotKey]>,
}

/// Thread-local shape registry singleton. Shape id 0 is reserved for arrays (which
/// have no named properties), so the first real object shape is id 1.
struct ShapeRegistry {
    /// shape_id → descriptor. Index 0 is unused (reserved for arrays).
    descriptors: Vec<Option<ShapeDescriptor>>,
    /// Collision-free structural interning table: ordered key list + accessors → shape_id.
    intern: HashMap<ShapeInternKey, u32>,
    /// Set to `true` when an existing `IrType::I32` slot is promoted to `IrType::F64`.
    slot_promoted: bool,
}

/// Reserved `shape_id` for dense JS arrays (no named properties).
pub const ARRAY_SHAPE_ID: u32 = 0;

/// Reserved `shape_id` for empty plain JS objects `{}`.
/// Distinct from [`ARRAY_SHAPE_ID`] (0) to eliminate shape confusion.
pub const EMPTY_OBJECT_SHAPE_ID: u32 = 1;

/// Reserved `shape_id` for internal static string wrapper objects (never reset or reused).
/// Placed strictly below [`TYPED_ARRAY_MIN_SHAPE_ID`] so all 9 `TypedArray` kinds form one
/// contiguous unsigned range `[TYPED_ARRAY_MIN_SHAPE_ID..=0xFFFF_FFFF]`.
pub const STRING_OBJECT_SHAPE_ID: u32 = 0xFFFF_FFF5;

/// Reserved `shape_id` for lexical scope environment records.
pub const CONTEXT_SHAPE_ID: u32 = 0xFFFF_FFF6;

/// Lowest `shape_id` in the contiguous 9-element ES2024 `TypedArray` range (`0xFFFF_FFF7..=0xFFFF_FFFF`).
pub const TYPED_ARRAY_MIN_SHAPE_ID: u32 = 0xFFFF_FFF7;

/// Reserved `shape_id` for `Float32Array` typed array buffers.
pub const TYPED_ARRAY_FLOAT32_SHAPE_ID: u32 = 0xFFFF_FFF7;

/// Reserved `shape_id` for `Uint32Array` typed array buffers.
pub const TYPED_ARRAY_UINT32_SHAPE_ID: u32 = 0xFFFF_FFF8;

/// Reserved `shape_id` for `Int16Array` typed array buffers.
pub const TYPED_ARRAY_INT16_SHAPE_ID: u32 = 0xFFFF_FFF9;

/// Reserved `shape_id` for `Uint8ClampedArray` typed array buffers.
pub const TYPED_ARRAY_UINT8_CLAMPED_SHAPE_ID: u32 = 0xFFFF_FFFA;

/// Reserved `shape_id` for `Int8Array` typed array buffers.
pub const TYPED_ARRAY_INT8_SHAPE_ID: u32 = 0xFFFF_FFFB;

/// Reserved `shape_id` for `Uint16Array` typed array buffers.
pub const TYPED_ARRAY_UINT16_SHAPE_ID: u32 = 0xFFFF_FFFC;

/// Reserved `shape_id` for `Float64Array` typed array buffers.
pub const TYPED_ARRAY_FLOAT64_SHAPE_ID: u32 = 0xFFFF_FFFD;

/// Reserved `shape_id` for `Int32Array` typed array buffers.
pub const TYPED_ARRAY_INT32_SHAPE_ID: u32 = 0xFFFF_FFFE;

/// Reserved `shape_id` for `Uint8Array` typed array buffers.
pub const TYPED_ARRAY_UINT8_SHAPE_ID: u32 = 0xFFFF_FFFF;

/// Canonical interning key for empty object shape `{}`.
pub const EMPTY_OBJECT_KEY: &str = "obj:empty";

/// Separator string used to join data keys in canonical shape strings.
pub const CANONICAL_FIELD_SEPARATOR_STR: &str = "\0";

/// Separator string used to join data keys part with accessor descriptors in canonical shape strings.
pub const CANONICAL_PART_SEPARATOR_STR: &str = "\x01";

/// Prefix identifying internal string shape keys.
pub const STRING_SHAPE_PREFIX: &str = "__str__";

/// Prefix identifying accessor descriptor entries in shape interning strings.
pub const ACCESSOR_ENTRY_PREFIX: &str = "acc";

impl ShapeRegistry {
    fn new() -> Self {
        let mut reg = Self {
            // Slot 0 is reserved for arrays (shape_id = 0, no named properties).
            descriptors: vec![None],
            intern: HashMap::new(),
            slot_promoted: false,
        };
        // Slot 1 is reserved for empty objects `{}` (shape_id = 1, no named properties).
        reg.descriptors.push(Some(ShapeDescriptor {
            slots: HashMap::new(),
            accessors: HashMap::new(),
            slot_types: HashMap::new(),
            ordered_keys: Vec::new(),
            slot_keys: Arc::from([]),
        }));
        reg.intern.insert(
            ShapeInternKey { data_keys: Vec::new(), accessors: Vec::new() },
            EMPTY_OBJECT_SHAPE_ID,
        );
        reg
    }

    /// Registers (or retrieves) a shape for the given ordered data property keys and
    /// accessor descriptors. Returns `(shape_id, added)` where `added` is `true` iff a new shape was inserted.
    fn register_with_accessors(
        &mut self,
        data_keys: &[String],
        accessors: &[(String, AccessorDescriptor)],
    ) -> (u32, bool) {
        let mut sorted_accessors = accessors.to_vec();
        sorted_accessors.sort_by(|a, b| a.0.cmp(&b.0));
        // Keep the last descriptor for duplicate accessor names, matching HashMap insertion order.
        let mut canonical_accessors: Vec<(String, AccessorDescriptor)> =
            Vec::with_capacity(sorted_accessors.len());
        for (name, acc) in sorted_accessors {
            if let Some(last) = canonical_accessors.last_mut().filter(|(n, _)| *n == name) {
                last.1 = acc;
            } else {
                canonical_accessors.push((name, acc));
            }
        }
        let intern_key =
            ShapeInternKey { data_keys: data_keys.to_vec(), accessors: canonical_accessors };
        if let Some(&id) = self.intern.get(&intern_key) {
            return (id, false);
        }
        let id = u32::try_from(self.descriptors.len())
            .expect("shape registry overflow (too many shapes)");
        assert!(id < STRING_OBJECT_SHAPE_ID, "shape registry collided with reserved shape IDs");
        let mut slots = HashMap::with_capacity(data_keys.len());
        for (i, key) in data_keys.iter().enumerate() {
            slots.insert(key.clone(), u32::try_from(i).expect("property count exceeds u32"));
        }
        let mut acc_map = HashMap::with_capacity(accessors.len());
        for (name, acc) in accessors {
            acc_map.insert(name.clone(), acc.clone());
        }
        let ordered_keys = data_keys.to_vec();
        let slot_keys_vec: Vec<crate::value::SlotKey> =
            data_keys.iter().map(|k| crate::value::SlotKey::Name(k.clone())).collect();
        self.descriptors.push(Some(ShapeDescriptor {
            slots,
            accessors: acc_map,
            slot_types: HashMap::new(),
            ordered_keys,
            slot_keys: Arc::from(slot_keys_vec),
        }));
        self.intern.insert(intern_key, id);
        (id, true)
    }

    fn set_slot_type(&mut self, shape_id: u32, slot: u32, ty: IrType) -> bool {
        let Some(Some(desc)) = self.descriptors.get_mut(shape_id as usize) else {
            return false;
        };
        let norm_ty = if matches!(ty, IrType::Ptr(_)) { IrType::Val } else { ty };
        match desc.slot_types.get(&slot).copied() {
            None => {
                desc.slot_types.insert(slot, SlotTypeState::Known(norm_ty));
                true
            }
            Some(SlotTypeState::Known(prev)) if prev == norm_ty => false,
            Some(SlotTypeState::Known(IrType::I32)) if norm_ty == IrType::F64 => {
                self.slot_promoted = true;
                desc.slot_types.insert(slot, SlotTypeState::Known(IrType::F64));
                true
            }
            Some(SlotTypeState::Known(IrType::F64)) if norm_ty == IrType::I32 => false,
            Some(SlotTypeState::Polymorphic) => false,
            Some(SlotTypeState::Known(_)) => {
                desc.slot_types.insert(slot, SlotTypeState::Polymorphic);
                true
            }
        }
    }

    fn get_slot_type(&self, shape_id: u32, slot: u32) -> Option<IrType> {
        match self.descriptors.get(shape_id as usize)?.as_ref()?.slot_types.get(&slot).copied() {
            Some(SlotTypeState::Known(ty)) => Some(ty),
            None | Some(SlotTypeState::Polymorphic) => None,
        }
    }

    /// Registers (or retrieves) a shape for the given ordered property keys.
    /// Returns `(shape_id, added)`.
    fn register(&mut self, keys: &[String]) -> (u32, bool) {
        self.register_with_accessors(keys, &[])
    }

    /// Returns the slot index for `key` under `shape_id`, or `None` if the key is
    /// not part of the shape or the shape_id is invalid / an array shape.
    fn slot_index(&self, shape_id: u32, key: &str) -> Option<u32> {
        self.descriptors.get(shape_id as usize)?.as_ref()?.slots.get(key).copied()
    }

    /// Returns the [`AccessorDescriptor`] for `key` under `shape_id`, or `None` if
    /// the key is not an accessor property on this shape.
    fn accessor(&self, shape_id: u32, key: &str) -> Option<AccessorDescriptor> {
        self.descriptors.get(shape_id as usize)?.as_ref()?.accessors.get(key).cloned()
    }

    /// Reconstructs the shape's property names in own-property (slot-index) order,
    /// or `None` if `shape_id` is invalid / the reserved array shape.
    fn key_names(&self, shape_id: u32) -> Option<Vec<String>> {
        let descriptor = self.descriptors.get(shape_id as usize)?.as_ref()?;
        Some(descriptor.ordered_keys.clone())
    }

    /// Returns pre-materialized [`crate::value::SlotKey`]s in own-property order.
    fn slot_keys(&self, shape_id: u32) -> Option<Vec<crate::value::SlotKey>> {
        let descriptor = self.descriptors.get(shape_id as usize)?.as_ref()?;
        Some(descriptor.slot_keys.to_vec())
    }

    fn slot_keys_arc(&self, shape_id: u32) -> Option<Arc<[crate::value::SlotKey]>> {
        let descriptor = self.descriptors.get(shape_id as usize)?.as_ref()?;
        Some(Arc::clone(&descriptor.slot_keys))
    }

    fn find_shapes_with_key(&self, key: &str) -> Vec<(u32, u32)> {
        let mut matches = Vec::new();
        for (id, desc) in self.descriptors.iter().enumerate().skip(1) {
            if let Some(desc) = desc {
                if let Some(&slot_idx) = desc.slots.get(key) {
                    matches.push((id as u32, slot_idx));
                }
            }
        }
        matches
    }
}

thread_local! {
    static REGISTRY: RefCell<ShapeRegistry> = RefCell::new(ShapeRegistry::new());
    static REGISTRY_EPOCH: std::cell::Cell<u64> = const { std::cell::Cell::new(1) };
    static ACTIVE_SCHEMA_ID: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Immutable snapshot of one registered custom object shape (`shape_id >= 2`).
#[derive(Debug, Clone)]
pub(crate) struct ShapeSchemaEntry {
    pub data_keys: Vec<String>,
    pub accessors: Vec<(String, AccessorDescriptor)>,
    pub slot_types: Vec<(u32, IrType)>,
    pub polymorphic_slots: Vec<u32>,
}

static NEXT_SHAPE_SCHEMA_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Captures an immutable snapshot of all custom object shapes (`shape_id >= 2`) registered
/// during compilation, returning `(0, empty)` when no custom object shapes exist.
#[must_use]
pub(crate) fn snapshot_custom_shapes() -> (u64, Arc<[ShapeSchemaEntry]>) {
    REGISTRY.with(|r| {
        let reg = r.borrow();
        if reg.descriptors.len() <= 2 {
            return (0, Arc::from([]));
        }
        let mut entries = Vec::with_capacity(reg.descriptors.len() - 2);
        for desc in reg.descriptors.iter().skip(2).flatten() {
            let mut accessors: Vec<(String, AccessorDescriptor)> =
                desc.accessors.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
            accessors.sort_by(|a, b| a.0.cmp(&b.0));
            let mut slot_types = Vec::new();
            let mut polymorphic_slots = Vec::new();
            for (&slot, &st) in &desc.slot_types {
                match st {
                    SlotTypeState::Known(ty) => slot_types.push((slot, ty)),
                    SlotTypeState::Polymorphic => polymorphic_slots.push(slot),
                }
            }
            entries.push(ShapeSchemaEntry {
                data_keys: desc.ordered_keys.clone(),
                accessors,
                slot_types,
                polymorphic_slots,
            });
        }
        if entries.is_empty() {
            return (0, Arc::from([]));
        }
        let id = NEXT_SHAPE_SCHEMA_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        ACTIVE_SCHEMA_ID.with(|c| c.set(id));
        (id, Arc::from(entries))
    })
}

/// Ensures the current thread's shape registry matches the compiled unit's `schema_id`
/// before native execution, preventing cross-thread or cross-runtime stale `ShapeId` hazards.
#[inline]
pub(crate) fn ensure_schema_installed(schema_id: u64, entries: &[ShapeSchemaEntry]) {
    if schema_id == 0 || entries.is_empty() {
        return;
    }
    if ACTIVE_SCHEMA_ID.with(std::cell::Cell::get) == schema_id {
        return;
    }
    REGISTRY.with(|r| {
        let mut reg = ShapeRegistry::new();
        for entry in entries {
            let (sid, _) = reg.register_with_accessors(&entry.data_keys, &entry.accessors);
            for &(slot, ty) in &entry.slot_types {
                let _ = reg.set_slot_type(sid, slot, ty);
            }
            if let Some(Some(desc)) = reg.descriptors.get_mut(sid as usize) {
                for &slot in &entry.polymorphic_slots {
                    desc.slot_types.insert(slot, SlotTypeState::Polymorphic);
                }
            }
        }
        *r.borrow_mut() = reg;
    });
    REGISTRY_EPOCH.with(|e| e.set(e.get().wrapping_add(1)));
    ACTIVE_SCHEMA_ID.with(|c| c.set(schema_id));
}

#[inline]
fn bump_registry_epoch() {
    REGISTRY_EPOCH.with(|e| e.set(e.get().wrapping_add(1)));
    ACTIVE_SCHEMA_ID.with(|c| c.set(0));
}

#[must_use]
pub(crate) fn registry_epoch() -> u64 {
    REGISTRY_EPOCH.with(std::cell::Cell::get)
}

/// Registers (or retrieves) a shape for the given ordered property keys and returns
/// the unique `u32` shape id. Thread-safe (thread-local). Arrays should pass an
/// empty slice, which yields shape id 0 (reserved).
///
/// The keys must be in own-property order (the same order `Object.keys` returns).
pub fn register(keys: &[String]) -> u32 {
    if keys.is_empty() {
        return 0; // Reserved array shape.
    }
    let (id, added) = REGISTRY.with(|r| r.borrow_mut().register(keys));
    if added {
        bump_registry_epoch();
    }
    id
}

/// Registers (or retrieves) a shape for the given ordered data property keys and
/// accessor descriptors and returns the unique `u32` shape id. Thread-safe (thread-local).
pub fn register_with_accessors(
    data_keys: &[String],
    accessors: &[(String, AccessorDescriptor)],
) -> u32 {
    if data_keys.is_empty() && accessors.is_empty() {
        return 0;
    }
    let (id, added) =
        REGISTRY.with(|r| r.borrow_mut().register_with_accessors(data_keys, accessors));
    if added {
        bump_registry_epoch();
    }
    id
}

/// Registers (or retrieves) an object shape for the given ordered property keys.
/// An empty slice represents an empty plain object `{}` and returns [`EMPTY_OBJECT_SHAPE_ID`] (1),
/// never 0 (which is reserved for arrays).
pub fn register_object(keys: &[String]) -> u32 {
    if keys.is_empty() {
        return EMPTY_OBJECT_SHAPE_ID;
    }
    let (id, added) = REGISTRY.with(|r| r.borrow_mut().register(keys));
    if added {
        bump_registry_epoch();
    }
    id
}

/// Registers (or retrieves) an object shape with optional accessors.
/// If both keys and accessors are empty, returns [`EMPTY_OBJECT_SHAPE_ID`] (1).
pub fn register_object_with_accessors(
    data_keys: &[String],
    accessors: &[(String, AccessorDescriptor)],
) -> u32 {
    if data_keys.is_empty() && accessors.is_empty() {
        return EMPTY_OBJECT_SHAPE_ID;
    }
    let (id, added) =
        REGISTRY.with(|r| r.borrow_mut().register_with_accessors(data_keys, accessors));
    if added {
        bump_registry_epoch();
    }
    id
}

/// Returns the slot index for `key` under `shape_id`, or `None` if the key is not
/// part of the shape. The lowerer calls this to resolve `obj.field` to a fixed
/// slot index at compile time.
pub fn slot_index(shape_id: u32, key: &str) -> Option<u32> {
    REGISTRY.with(|r| r.borrow().slot_index(shape_id, key))
}

/// Returns the [`AccessorDescriptor`] for `key` under `shape_id`, or `None` if the
/// key is not an accessor property on this shape.
pub fn accessor(shape_id: u32, key: &str) -> Option<AccessorDescriptor> {
    REGISTRY.with(|r| r.borrow().accessor(shape_id, key))
}

/// Returns the ordered property names for `shape_id` (own-property order), or
/// `None` for the reserved array shape (0) or an unregistered id. The native
/// allocation helper (`boajit_rt_alloc`) calls this to rebuild the
/// key list of an object it allocates so the value can be marshalled back to boa.
#[must_use]
pub fn key_names(shape_id: u32) -> Option<Vec<String>> {
    REGISTRY.with(|r| r.borrow().key_names(shape_id))
}

/// Returns the pre-materialized [`crate::value::SlotKey`] list for `shape_id` (own-property order),
/// or `None` for the reserved array shape (0) or an unregistered id.
#[must_use]
pub fn slot_keys(shape_id: u32) -> Option<Vec<crate::value::SlotKey>> {
    REGISTRY.with(|r| r.borrow().slot_keys(shape_id))
}

#[must_use]
pub(crate) fn slot_keys_arc(shape_id: u32) -> Option<Arc<[crate::value::SlotKey]>> {
    REGISTRY.with(|r| r.borrow().slot_keys_arc(shape_id))
}

/// Returns all registered (shape_id, slot_index) pairs that contain property `key`.
#[must_use]
pub fn find_shapes_with_key(key: &str) -> Vec<(u32, u32)> {
    REGISTRY.with(|r| r.borrow().find_shapes_with_key(key))
}

/// Records the [`IrType`] for a given (shape_id, slot_index).
pub fn record_slot_type(shape_id: u32, slot: u32, ty: IrType) {
    let changed = REGISTRY.with(|r| r.borrow_mut().set_slot_type(shape_id, slot, ty));
    if changed {
        bump_registry_epoch();
    }
}

/// Retrieves the recorded [`IrType`] for a given (shape_id, slot_index), if known.
#[must_use]
pub fn slot_type(shape_id: u32, slot: u32) -> Option<IrType> {
    REGISTRY.with(|r| r.borrow().get_slot_type(shape_id, slot))
}

#[must_use]
pub fn is_string_shape(shape_id: u32) -> bool {
    shape_id == STRING_OBJECT_SHAPE_ID
}

#[no_mangle]
pub extern "C" fn boajit_rt_is_string_shape(shape_id: u32) -> u32 {
    u32::from(is_string_shape(shape_id))
}

/// Returns `true` and clears the flag if any shape slot was promoted from `I32` to `F64`
/// since the last check or [`reset`].
pub(crate) fn take_slot_promoted() -> bool {
    REGISTRY.with(|r| {
        let mut reg = r.borrow_mut();
        let promoted = reg.slot_promoted;
        reg.slot_promoted = false;
        promoted
    })
}

/// Resets the global shape registry.
pub(crate) fn reset() {
    REGISTRY.with(|r| {
        *r.borrow_mut() = ShapeRegistry::new();
    });
    REGISTRY_EPOCH.with(|e| e.set(e.get().wrapping_add(1)));
    ACTIVE_SCHEMA_ID.with(|c| c.set(0));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_keys_return_array_shape() {
        reset();
        assert_eq!(register(&[]), 0);
        assert_eq!(register(&[]), 0);
    }

    #[test]
    fn same_key_set_returns_same_id() {
        reset();
        let keys = vec!["x".to_string(), "y".to_string()];
        let id1 = register(&keys);
        let id2 = register(&keys);
        assert_eq!(id1, id2);
        assert!(id1 > 0, "object shapes must not be the reserved array id 0");
    }

    #[test]
    fn different_key_sets_return_different_ids() {
        reset();
        let id_xy = register(&["x".into(), "y".into()]);
        let id_ab = register(&["a".into(), "b".into()]);
        assert_ne!(id_xy, id_ab);
    }

    #[test]
    fn different_key_order_returns_different_ids() {
        reset();
        let id_xy = register(&["x".into(), "y".into()]);
        let id_yx = register(&["y".into(), "x".into()]);
        assert_ne!(id_xy, id_yx);
    }

    #[test]
    fn slot_index_resolves_correctly() {
        reset();
        let keys = vec!["a".to_string(), "b".to_string(), "c".to_string()];
        let id = register(&keys);
        assert_eq!(slot_index(id, "a"), Some(0));
        assert_eq!(slot_index(id, "b"), Some(1));
        assert_eq!(slot_index(id, "c"), Some(2));
        assert_eq!(slot_index(id, "z"), None);
    }

    #[test]
    fn slot_index_for_array_shape_returns_none() {
        reset();
        assert_eq!(slot_index(0, "anything"), None);
    }

    #[test]
    fn slot_index_for_unknown_shape_returns_none() {
        reset();
        assert_eq!(slot_index(999, "x"), None);
    }

    #[test]
    fn key_names_reconstructs_registration_order() {
        reset();
        let keys = vec!["a".to_string(), "b".to_string(), "c".to_string()];
        let id = register(&keys);
        assert_eq!(key_names(id), Some(keys));
    }

    #[test]
    fn key_names_preserves_distinct_order() {
        reset();
        let id_xy = register(&["x".into(), "y".into()]);
        let id_yx = register(&["y".into(), "x".into()]);
        assert_eq!(key_names(id_xy), Some(vec!["x".to_string(), "y".to_string()]));
        assert_eq!(key_names(id_yx), Some(vec!["y".to_string(), "x".to_string()]));
    }

    #[test]
    fn key_names_for_array_and_unknown_shape_returns_none() {
        reset();
        assert_eq!(key_names(0), None, "array shape has no named properties");
        assert_eq!(key_names(999), None, "unregistered shape id");
    }

    #[test]
    fn accessor_properties_registration_and_lookup() {
        reset();
        let data_keys = vec!["_val".to_string()];
        let acc_desc = AccessorDescriptor {
            getter: Some("get_val".to_string()),
            setter: Some("set_val".to_string()),
        };
        let accessors = vec![("val".to_string(), acc_desc.clone())];
        let shape_id = register_with_accessors(&data_keys, &accessors);

        assert_eq!(slot_index(shape_id, "_val"), Some(0));
        assert_eq!(slot_index(shape_id, "val"), None);
        assert_eq!(accessor(shape_id, "val"), Some(acc_desc));
        assert_eq!(accessor(shape_id, "_val"), None);
        assert_eq!(accessor(shape_id, "non_existent"), None);
    }
}
