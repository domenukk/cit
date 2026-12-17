//! Bounded process-global static string pool with strict-provenance lookup.

use super::{try_inline_heap_object_layout, HeapObjectPrefix, JitValue, ObjHeader, ObjKind};
use crate::value::shape;

const MAX_STATIC_STRING_ENTRIES: usize = 16_384;
const MAX_STATIC_STRING_TOTAL_BYTES: usize = 8 * 1024 * 1024;

struct StaticStringEntry {
    text: std::sync::Arc<str>,
    /// Retained so static-root leak checkers (e.g. Miri) trace the immortal heap allocation.
    _raw_base: core::ptr::NonNull<u8>,
    header: core::ptr::NonNull<ObjHeader>,
}

// SAFETY: Static string entries are immutable after publication and remain live for process lifetime.
unsafe impl Send for StaticStringEntry {}

#[derive(Default)]
struct StaticStringPool {
    by_str: std::collections::HashMap<std::sync::Arc<str>, u64>,
    by_ptr: std::collections::HashMap<u64, StaticStringEntry>,
    total_bytes: usize,
}

static STATIC_STRING_POOL: std::sync::OnceLock<std::sync::Mutex<StaticStringPool>> =
    std::sync::OnceLock::new();

/// Interns `str_val` into the bounded process-global static string pool, returning `None`
/// (fail-closed) once `MAX_STATIC_STRING_ENTRIES` or `MAX_STATIC_STRING_TOTAL_BYTES` is reached.
pub(crate) fn try_get_or_intern_static_string(str_val: &str) -> Option<u64> {
    let lock =
        STATIC_STRING_POOL.get_or_init(|| std::sync::Mutex::new(StaticStringPool::default()));
    let mut guard = lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(&ptr) = guard.by_str.get(str_val) {
        return Some(ptr);
    }
    if guard.by_str.len() >= MAX_STATIC_STRING_ENTRIES {
        return None;
    }
    let next_bytes = guard.total_bytes.checked_add(str_val.len())?;
    if next_bytes > MAX_STATIC_STRING_TOTAL_BYTES {
        return None;
    }
    let layout = try_inline_heap_object_layout(1)?;
    // SAFETY: `layout` has non-zero size (`HeapObjectPrefix` + `ObjHeader` + 1 `JitValue`) and align 8.
    let raw_base = unsafe { std::alloc::alloc_zeroed(layout) };
    let raw_nn = core::ptr::NonNull::new(raw_base)?;
    let prefix_ptr = raw_base.cast::<HeapObjectPrefix>();
    // SAFETY: `raw_base` owns `prefix + header + 1 JitValue` aligned bytes, initialized once here.
    let header_ptr = unsafe {
        let hp = raw_base.add(core::mem::size_of::<HeapObjectPrefix>()).cast::<ObjHeader>();
        let slots_ptr = hp.byte_add(core::mem::size_of::<ObjHeader>()).cast::<JitValue>();
        prefix_ptr.write(HeapObjectPrefix {
            kind: ObjKind::Object,
            keys: std::sync::Arc::from([]),
            raw_bytes: None,
        });
        hp.write(ObjHeader {
            shape_id: shape::STRING_OBJECT_SHAPE_ID,
            gc_mark: 0,
            len: 1,
            cap: 1,
            slots: slots_ptr.expose_provenance() as u64,
        });
        slots_ptr.write(JitValue::undefined());
        hp
    };
    let header_nn = core::ptr::NonNull::new(header_ptr)?;
    let ptr = header_ptr.expose_provenance() as u64;
    let shared: std::sync::Arc<str> = std::sync::Arc::from(str_val);
    guard.by_str.insert(std::sync::Arc::clone(&shared), ptr);
    guard
        .by_ptr
        .insert(ptr, StaticStringEntry { text: shared, _raw_base: raw_nn, header: header_nn });
    guard.total_bytes = next_bytes;
    Some(ptr)
}

/// Resolves `addr` to a strict-provenance `*const ObjHeader` iff it lives in `STATIC_STRING_POOL`.
#[must_use]
pub(crate) fn resolve_static_string_header(addr: u64) -> Option<*const ObjHeader> {
    if addr == 0 || (addr & 7) != 0 {
        return None;
    }
    STATIC_STRING_POOL.get().and_then(|lock| {
        lock.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .by_ptr
            .get(&addr)
            .map(|e| e.header.as_ptr().cast_const())
    })
}

/// Returns `true` iff `addr` is an 8-byte-aligned live pointer in the static string pool.
#[must_use]
pub(crate) fn is_static_string_ptr(addr: u64) -> bool {
    resolve_static_string_header(addr).is_some()
}

pub(in crate::value) fn lookup_static_string(ptr: u64) -> Option<String> {
    STATIC_STRING_POOL.get().and_then(|lock| {
        lock.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .by_ptr
            .get(&ptr)
            .map(|e| e.text.to_string())
    })
}
