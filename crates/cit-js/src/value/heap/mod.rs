mod raw_buf;

use super::*;
use raw_buf::AlignedRawBuffer;

/// Discriminates all 9 numeric ES2024 `TypedArray` element layouts supported by `cit-js`.
///
/// Discriminants (`0..=8`) are unique per kind (used in cache keys and CSE partitions);
/// call [`Self::elem_size`] for the byte stride (`1`, `2`, `4`, or `8`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum TypedArrayKind {
    Int8 = 0,
    Uint8 = 1,
    Uint8Clamped = 2,
    Int16 = 3,
    Uint16 = 4,
    Int32 = 5,
    Uint32 = 6,
    Float32 = 7,
    Float64 = 8,
}

impl TypedArrayKind {
    #[must_use]
    pub const fn elem_size(self) -> usize {
        match self {
            Self::Int8 | Self::Uint8 | Self::Uint8Clamped => 1,
            Self::Int16 | Self::Uint16 => 2,
            Self::Int32 | Self::Uint32 | Self::Float32 => 4,
            Self::Float64 => 8,
        }
    }

    #[must_use]
    pub const fn elem_size_u8(self) -> u8 {
        self.elem_size() as u8
    }

    /// Returns the IR SSA value type produced by loading an element of this `TypedArray`.
    #[must_use]
    pub const fn ir_elem_ty(self) -> crate::jit::ir::IrType {
        match self {
            Self::Float64 | Self::Float32 | Self::Uint32 => crate::jit::ir::IrType::F64,
            Self::Int8
            | Self::Uint8
            | Self::Uint8Clamped
            | Self::Int16
            | Self::Uint16
            | Self::Int32 => crate::jit::ir::IrType::I32,
        }
    }

    /// Returns `true` iff a stored SSA value round-trips bit-identically without truncation,
    /// sign reinterpretation, rounding, or clamping (`Int32` and `Float64` only).
    #[must_use]
    pub const fn is_lossless_roundtrip_store(self) -> bool {
        matches!(self, Self::Int32 | Self::Float64)
    }

    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Int8 => TYPED_ARRAY_NAME_INT8,
            Self::Uint8 => TYPED_ARRAY_NAME_UINT8,
            Self::Uint8Clamped => TYPED_ARRAY_NAME_UINT8_CLAMPED,
            Self::Int16 => TYPED_ARRAY_NAME_INT16,
            Self::Uint16 => TYPED_ARRAY_NAME_UINT16,
            Self::Int32 => TYPED_ARRAY_NAME_INT32,
            Self::Uint32 => TYPED_ARRAY_NAME_UINT32,
            Self::Float32 => TYPED_ARRAY_NAME_FLOAT32,
            Self::Float64 => TYPED_ARRAY_NAME_FLOAT64,
        }
    }

    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            s if s == TYPED_ARRAY_NAME_INT8 => Some(Self::Int8),
            s if s == TYPED_ARRAY_NAME_UINT8 => Some(Self::Uint8),
            s if s == TYPED_ARRAY_NAME_UINT8_CLAMPED => Some(Self::Uint8Clamped),
            s if s == TYPED_ARRAY_NAME_INT16 => Some(Self::Int16),
            s if s == TYPED_ARRAY_NAME_UINT16 => Some(Self::Uint16),
            s if s == TYPED_ARRAY_NAME_INT32 => Some(Self::Int32),
            s if s == TYPED_ARRAY_NAME_UINT32 => Some(Self::Uint32),
            s if s == TYPED_ARRAY_NAME_FLOAT32 => Some(Self::Float32),
            s if s == TYPED_ARRAY_NAME_FLOAT64 => Some(Self::Float64),
            _ => None,
        }
    }

    #[must_use]
    pub const fn shape_id(self) -> u32 {
        match self {
            Self::Int8 => TYPED_ARRAY_INT8_SHAPE_ID,
            Self::Uint8 => TYPED_ARRAY_UINT8_SHAPE_ID,
            Self::Uint8Clamped => TYPED_ARRAY_UINT8_CLAMPED_SHAPE_ID,
            Self::Int16 => TYPED_ARRAY_INT16_SHAPE_ID,
            Self::Uint16 => TYPED_ARRAY_UINT16_SHAPE_ID,
            Self::Int32 => TYPED_ARRAY_INT32_SHAPE_ID,
            Self::Uint32 => TYPED_ARRAY_UINT32_SHAPE_ID,
            Self::Float32 => TYPED_ARRAY_FLOAT32_SHAPE_ID,
            Self::Float64 => TYPED_ARRAY_FLOAT64_SHAPE_ID,
        }
    }

    #[must_use]
    pub const fn from_shape_id(shape_id: u32) -> Option<Self> {
        match shape_id {
            TYPED_ARRAY_INT8_SHAPE_ID => Some(Self::Int8),
            TYPED_ARRAY_UINT8_SHAPE_ID => Some(Self::Uint8),
            TYPED_ARRAY_UINT8_CLAMPED_SHAPE_ID => Some(Self::Uint8Clamped),
            TYPED_ARRAY_INT16_SHAPE_ID => Some(Self::Int16),
            TYPED_ARRAY_UINT16_SHAPE_ID => Some(Self::Uint16),
            TYPED_ARRAY_INT32_SHAPE_ID => Some(Self::Int32),
            TYPED_ARRAY_UINT32_SHAPE_ID => Some(Self::Uint32),
            TYPED_ARRAY_FLOAT32_SHAPE_ID => Some(Self::Float32),
            TYPED_ARRAY_FLOAT64_SHAPE_ID => Some(Self::Float64),
            _ => None,
        }
    }

    /// Returns `true` for unsigned sub-32-bit element kinds (`Uint8`, `Uint8Clamped`, `Uint16`)
    /// whose raw loads zero-extend rather than sign-extend into `i32`.
    #[must_use]
    pub const fn is_unsigned_small(self) -> bool {
        matches!(self, Self::Uint8 | Self::Uint8Clamped | Self::Uint16)
    }

    /// Converts an IEEE-754 `f64` per ECMA-262 §7.1.11 `ToUint8Clamp` (ties-to-even).
    #[must_use]
    #[inline]
    pub fn to_uint8_clamp(x: f64) -> u8 {
        if x.is_nan() || x <= 0.0 {
            return 0;
        }
        if x >= 255.0 {
            return 255;
        }
        let f = x.floor();
        let half = f + 0.5;
        if half < x {
            (f as u8).saturating_add(1)
        } else if x < half {
            f as u8
        } else {
            let fi = f as u8;
            fi.saturating_add(fi & 1)
        }
    }

    /// Encodes a JS `Number` into little-endian bytes for element index `idx` in `dst_bytes`.
    #[inline]
    pub fn write_le_from_f64(self, dst_bytes: &mut [u8], idx: usize, num: f64) {
        match self {
            Self::Int8 => dst_bytes[idx] = crate::jit::ir::ops::js_to_int32(num) as i8 as u8,
            Self::Uint8 => dst_bytes[idx] = crate::jit::ir::ops::js_to_int32(num) as u8,
            Self::Uint8Clamped => dst_bytes[idx] = Self::to_uint8_clamp(num),
            Self::Int16 => {
                let b = (crate::jit::ir::ops::js_to_int32(num) as i16).to_le_bytes();
                dst_bytes[idx * 2..idx * 2 + 2].copy_from_slice(&b);
            }
            Self::Uint16 => {
                let b = (crate::jit::ir::ops::js_to_int32(num) as u16).to_le_bytes();
                dst_bytes[idx * 2..idx * 2 + 2].copy_from_slice(&b);
            }
            Self::Int32 => {
                let b = crate::jit::ir::ops::js_to_int32(num).to_le_bytes();
                dst_bytes[idx * 4..idx * 4 + 4].copy_from_slice(&b);
            }
            Self::Uint32 => {
                let b = (crate::jit::ir::ops::js_to_int32(num) as u32).to_le_bytes();
                dst_bytes[idx * 4..idx * 4 + 4].copy_from_slice(&b);
            }
            Self::Float32 => {
                let b = (num as f32).to_le_bytes();
                dst_bytes[idx * 4..idx * 4 + 4].copy_from_slice(&b);
            }
            Self::Float64 => {
                let b = num.to_le_bytes();
                dst_bytes[idx * 8..idx * 8 + 8].copy_from_slice(&b);
            }
        }
    }

    /// Decodes element index `idx` from little-endian `bytes` into an exact Boa [`JsValue`].
    #[inline]
    pub fn read_le_to_js_value(self, bytes: &[u8], idx: usize) -> JsValue {
        match self {
            Self::Int8 => JsValue::from(i32::from(bytes[idx] as i8)),
            Self::Uint8 | Self::Uint8Clamped => JsValue::from(i32::from(bytes[idx])),
            Self::Int16 => {
                let b: [u8; 2] = bytes[idx * 2..idx * 2 + 2].try_into().unwrap_or([0; 2]);
                JsValue::from(i32::from(i16::from_le_bytes(b)))
            }
            Self::Uint16 => {
                let b: [u8; 2] = bytes[idx * 2..idx * 2 + 2].try_into().unwrap_or([0; 2]);
                JsValue::from(i32::from(u16::from_le_bytes(b)))
            }
            Self::Int32 => {
                let b: [u8; 4] = bytes[idx * 4..idx * 4 + 4].try_into().unwrap_or([0; 4]);
                JsValue::from(i32::from_le_bytes(b))
            }
            Self::Uint32 => {
                let b: [u8; 4] = bytes[idx * 4..idx * 4 + 4].try_into().unwrap_or([0; 4]);
                JsValue::from(u32::from_le_bytes(b))
            }
            Self::Float32 => {
                let b: [u8; 4] = bytes[idx * 4..idx * 4 + 4].try_into().unwrap_or([0; 4]);
                JsValue::from(f64::from(f32::from_le_bytes(b)))
            }
            Self::Float64 => {
                let b: [u8; 8] = bytes[idx * 8..idx * 8 + 8].try_into().unwrap_or([0; 8]);
                JsValue::from(f64::from_le_bytes(b))
            }
        }
    }
}

/// Discriminates whether a boajit heap object models a plain JS object (keyed by
/// property name), a dense JS array (keyed by integer index), or a typed array.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObjKind {
    /// A plain object; `HeapObject::keys` names each slot in own-property order.
    Object,
    /// A dense array; slots are elements `0..len` and `HeapObject::keys` is empty.
    Array,
    /// A typed array (Float64Array, Int32Array, Uint8Array).
    TypedArray(TypedArrayKind),
}

#[derive(Debug)]
pub enum BufferStore {
    JitValues(Box<[JitValue]>),
    RawBytes(Box<[u8]>),
}

/// A property key preserved so a boajit object can be marshalled back to boa.
#[derive(Debug, Clone)]
pub enum SlotKey {
    /// An integer-index key (`obj[0]`).
    Index(u32),
    /// A string key (`obj.foo`).
    Name(String),
}

/// Rust-side metadata prefix stored immediately BEFORE [`ObjHeader`] on heap-allocated
/// objects (`[ HeapObjectPrefix | ObjHeader (24B) | JitValue[0..len] ]`), so every
/// `ObjKind::Object` and `ObjKind::Array` across stack, nursery, and GC heap shares
/// the identical inline `[JitValue]` backing layout at `header_ptr + 24` (`OBJ_HEADER_SIZE`).
#[repr(C, align(8))]
pub(super) struct HeapObjectPrefix {
    kind: ObjKind,
    keys: std::sync::Arc<[SlotKey]>,
    raw_bytes: Option<AlignedRawBuffer>,
}

const _: () = {
    assert!(core::mem::align_of::<HeapObjectPrefix>() == 8);
    assert!(core::mem::size_of::<HeapObjectPrefix>().is_multiple_of(8));
};

/// Hard per-object element ceiling enforced across native JIT allocations (`boajit_rt_alloc`,
/// `alloc_typed_array_object`, `alloc_heap_object_zeroed`) to prevent single-object OOM aborts
/// or `u32` byte-length overflow panics across `extern "C"`.
pub const MAX_NATIVE_ALLOC_ELEMS: usize = 1 << 20;

fn try_inline_heap_object_layout(slot_count: usize) -> Option<std::alloc::Layout> {
    let prefix_sz = core::mem::size_of::<HeapObjectPrefix>();
    let header_sz = core::mem::size_of::<ObjHeader>();
    let slots_sz = slot_count.checked_mul(core::mem::size_of::<JitValue>())?;
    let total = prefix_sz.checked_add(header_sz)?.checked_add(slots_sz)?;
    std::alloc::Layout::from_size_align(total, 8).ok()
}

#[inline]
pub(super) unsafe fn heap_object_prefix<'a>(hdr: *const ObjHeader) -> &'a HeapObjectPrefix {
    debug_assert!(
        !is_eden_chunk_ptr(hdr),
        "heap_object_prefix called on prefix-less Eden nursery pointer"
    );
    // SAFETY: Caller guarantees `hdr` points to an inline-allocated object preceded by `HeapObjectPrefix`.
    unsafe { &*hdr.byte_sub(core::mem::size_of::<HeapObjectPrefix>()).cast::<HeapObjectPrefix>() }
}

#[inline]
pub(crate) unsafe fn heap_object_kind(hdr: *const ObjHeader) -> ObjKind {
    // SAFETY: Forwarded to `heap_object_prefix`; caller guarantees `hdr` has a valid live prefix.
    unsafe { heap_object_prefix(hdr).kind }
}

#[inline]
pub(crate) unsafe fn heap_object_keys<'a>(hdr: *const ObjHeader) -> &'a [SlotKey] {
    // SAFETY: Forwarded to `heap_object_prefix`; caller guarantees `hdr` stays live for `'a`.
    unsafe { &heap_object_prefix(hdr).keys }
}

#[inline]
pub(crate) unsafe fn heap_object_slots<'a>(hdr: *const ObjHeader) -> &'a [JitValue] {
    // SAFETY: Caller guarantees `hdr` points to a live inline object with `len` initialized `JitValue` slots.
    unsafe {
        let len = (*hdr).len as usize;
        let slots_ptr = hdr.byte_add(core::mem::size_of::<ObjHeader>()).cast::<JitValue>();
        core::slice::from_raw_parts(slots_ptr, len)
    }
}

#[inline]
pub(crate) unsafe fn heap_object_raw_bytes<'a>(hdr: *const ObjHeader) -> &'a [u8] {
    debug_assert!(
        !is_eden_chunk_ptr(hdr),
        "heap_object_raw_bytes called on prefix-less Eden nursery pointer"
    );
    // SAFETY: Caller guarantees `hdr` is a live `TypedArray` heap object whose prefix owns `raw_bytes`.
    unsafe { heap_object_prefix(hdr).raw_bytes.as_ref().expect("typed array raw_bytes").as_slice() }
}

/// Fallibly reads the backing raw bytes of a GC-heap-prefixed `TypedArray`, returning `None`
/// for prefix-less Eden pointers or non-TypedArray objects instead of reading before `ObjHeader`.
#[inline]
pub(crate) unsafe fn try_heap_object_raw_bytes<'a>(hdr: *const ObjHeader) -> Option<&'a [u8]> {
    if is_eden_chunk_ptr(hdr) || !is_gc_prefixed_object(hdr) {
        return None;
    }
    // SAFETY: `is_gc_prefixed_object(hdr)` verified `hdr` is a live GC-heap object with a valid prefix.
    let has_raw = unsafe { heap_object_prefix(hdr).raw_bytes.is_some() };
    // SAFETY: `has_raw` confirmed `raw_bytes` is `Some` on this live prefixed object.
    has_raw.then(|| unsafe { heap_object_raw_bytes(hdr) })
}

/// Mutates a freshly allocated `TypedArray`'s aligned backing bytes via `writer` and refreshes
/// `ObjHeader.slots` mutable provenance afterward so no Stacked Borrows `&mut [u8]` retag can
/// invalidate native JIT pointers.
#[inline]
pub(crate) unsafe fn write_heap_object_raw_bytes<R>(
    hdr: *mut ObjHeader,
    writer: impl FnOnce(&mut [u8]) -> R,
) -> R {
    debug_assert!(
        !is_eden_chunk_ptr(hdr),
        "write_heap_object_raw_bytes called on prefix-less Eden nursery pointer"
    );
    // SAFETY: Caller guarantees exclusive access to a live `TypedArray` heap object.
    unsafe {
        let p = hdr.byte_sub(core::mem::size_of::<HeapObjectPrefix>()).cast::<HeapObjectPrefix>();
        let buf = (*p).raw_bytes.as_mut().expect("typed array raw_bytes");
        let res = writer(buf.as_mut_slice());
        (*hdr).slots = buf.as_mut_ptr().expose_provenance() as u64;
        res
    }
}

/// Maximum object/array nesting depth [`JitValue::from_js_with_ctx`] will eagerly
/// marshal before bailing (returns `None`). Bounds recursion / stack use on
/// pathological or cyclic inputs; deeper programs simply deopt-to-interpreter.
pub(super) const MAX_MARSHAL_DEPTH: u32 = 64;

/// Maximum number of array elements [`JitValue::from_js_with_ctx`] will eagerly
/// copy before bailing (returns `None`). Bounds the eager `Vec::with_capacity`/copy
/// so a huge *declared* array length (a sparse array's `length`, up to `u32::MAX`)
/// cannot drive a multi-gigabyte allocation that would OOM-ABORT the process; such
/// arrays simply deopt-to-interpreter. `1 << 20` elements ≈ 16 MiB of `JitValue`
/// backing store (`SLOT_STRIDE` = 16 B), a generous ceiling for the JIT fast path.
pub(super) const MAX_MARSHAL_ELEMS: usize = MAX_NATIVE_ALLOC_ELEMS;

fn try_alloc_heap_object_zeroed(
    shape_id: u32,
    kind: ObjKind,
    keys: std::sync::Arc<[SlotKey]>,
    count: usize,
) -> Option<(JitValue, *mut ObjHeader)> {
    debug_assert!(!matches!(kind, ObjKind::TypedArray(_)));
    if count > MAX_NATIVE_ALLOC_ELEMS {
        return None;
    }
    let len = u32::try_from(count).ok()?;
    let layout = try_inline_heap_object_layout(count)?;
    // SAFETY: `layout` has non-zero size (`HeapObjectPrefix` + `ObjHeader`) and 8-byte alignment.
    let raw_base = unsafe { std::alloc::alloc_zeroed(layout) };
    if raw_base.is_null() {
        if crate::is_debug_deopt_enabled() {
            eprintln!("cit-js: heap object allocation OOM (count={count}); failing closed");
        }
        return None;
    }
    let prefix_ptr = raw_base.cast::<HeapObjectPrefix>();
    // SAFETY: `raw_base` owns `prefix + header + count * JitValue` zeroed, 8-byte-aligned bytes;
    // zeroed `JitValue` bytes represent `ValueTag::Undefined` with payload `0`.
    let header_ptr = unsafe {
        let hp = raw_base.add(core::mem::size_of::<HeapObjectPrefix>()).cast::<ObjHeader>();
        let slots_ptr = hp.byte_add(core::mem::size_of::<ObjHeader>()).cast::<JitValue>();
        prefix_ptr.write(HeapObjectPrefix { kind, keys, raw_bytes: None });
        hp.write(ObjHeader {
            shape_id,
            gc_mark: 0,
            len,
            cap: len,
            slots: slots_ptr.expose_provenance() as u64,
        });
        hp
    };
    gc_register(header_ptr);
    let jv =
        JitValue { tag: ValueTag::Object as u32, payload: header_ptr.expose_provenance() as u64 };
    Some((jv, header_ptr))
}

/// Allocates a non-moving heap object from its parts and returns an owning
/// [`JitValue`] (tag [`ValueTag::Object`]) whose payload is the stable
/// `ObjHeader*`. `keys` must be empty for arrays and one-per-element for objects.
pub fn alloc_heap_object(
    shape_id: u32,
    kind: ObjKind,
    keys: Vec<SlotKey>,
    elems: Vec<JitValue>,
) -> JitValue {
    let count = elems.len();
    let Some((jv, header_ptr)) =
        try_alloc_heap_object_zeroed(shape_id, kind, std::sync::Arc::from(keys), count)
    else {
        // SAFETY: `elems` owns any heap-allocated children; reclaim them on allocation failure.
        unsafe { reclaim_object_slots(&elems) };
        return bail_payload();
    };
    if count > 0 {
        // SAFETY: `header_ptr` was just allocated with `count` trailing inline `JitValue` slots,
        // disjoint from `elems` (`JitValue: Copy`).
        unsafe {
            let slots_ptr =
                header_ptr.byte_add(core::mem::size_of::<ObjHeader>()).cast::<JitValue>();
            core::ptr::copy_nonoverlapping(elems.as_ptr(), slots_ptr, count);
        }
    }
    jv
}

pub(crate) fn try_alloc_typed_array_object_with_header(
    kind: TypedArrayKind,
    len: usize,
) -> Option<(JitValue, *mut ObjHeader)> {
    if len > MAX_NATIVE_ALLOC_ELEMS {
        return None;
    }
    let len_u32 = u32::try_from(len).ok()?;
    let byte_len = len.checked_mul(kind.elem_size())?;
    let cap_u32 = u32::try_from(byte_len).ok()?;
    let Some(raw_buf) = AlignedRawBuffer::try_alloc_zeroed(byte_len, kind.elem_size()) else {
        if crate::is_debug_deopt_enabled() {
            eprintln!(
                "cit-js: typed array buffer allocation OOM (byte_len={byte_len}); failing closed"
            );
        }
        return None;
    };
    let layout = try_inline_heap_object_layout(0)?;
    // SAFETY: `layout` has non-zero size (`HeapObjectPrefix` + `ObjHeader`) and 8-byte alignment.
    let raw_base = unsafe { std::alloc::alloc(layout) };
    if raw_base.is_null() {
        if crate::is_debug_deopt_enabled() {
            eprintln!("cit-js: typed array header allocation OOM; failing closed");
        }
        return None;
    }
    let prefix_ptr = raw_base.cast::<HeapObjectPrefix>();
    // SAFETY: `raw_base` holds space for an aligned `HeapObjectPrefix` followed by `ObjHeader`.
    let header_ptr = unsafe {
        let hp = raw_base.add(core::mem::size_of::<HeapObjectPrefix>()).cast::<ObjHeader>();
        prefix_ptr.write(HeapObjectPrefix {
            kind: ObjKind::TypedArray(kind),
            keys: std::sync::Arc::from([]),
            raw_bytes: Some(raw_buf),
        });
        let raw_slots_addr = (*prefix_ptr)
            .raw_bytes
            .as_ref()
            .expect("raw_bytes just initialized")
            .as_mut_ptr()
            .expose_provenance() as u64;
        hp.write(ObjHeader {
            shape_id: kind.shape_id(),
            gc_mark: 0,
            len: len_u32,
            cap: cap_u32,
            slots: raw_slots_addr,
        });
        hp
    };
    gc_register(header_ptr);
    let jv =
        JitValue { tag: ValueTag::Object as u32, payload: header_ptr.expose_provenance() as u64 };
    Some((jv, header_ptr))
}

pub fn alloc_typed_array_object(kind: TypedArrayKind, len: usize) -> JitValue {
    try_alloc_typed_array_object_with_header(kind, len)
        .map(|(jv, _)| jv)
        .unwrap_or_else(bail_payload)
}

/// Upper bound on the number of LIVE boajit heap objects one native execution may
/// accumulate before [`boajit_rt_alloc`] refuses to allocate and instead signals a
/// bail to generated code (see below). This BOUNDS NATIVE GARBAGE within a single
/// native run: the return-boundary [`collect`] only reclaims once `native()`
/// returns, so without this cap a hot native alloc-loop (whose per-iteration array
/// is dead after the iteration but not yet collected) could accumulate unboundedly
/// and OOM-abort the process — turning a program the interpreter runs correctly
/// into a crash. On exceed we hand the work to the interpreter (which GCs mid-loop)
/// via a clean whole-unit deopt. The registry is emptied by the boundary collect
/// after every native execution, so this counts only the CURRENT execution's
/// still-live objects. `1 << 16` is a generous ceiling for the JIT fast path (no
/// realistic single unit needs that many objects live at once) while capping peak
/// native garbage to a few MiB.
#[cfg(not(miri))]
pub(super) const MAX_LIVE_NATIVE_OBJECTS: usize = 1 << 16;
/// cfg(miri): a reduced live-object ceiling is a Miri-runtime accommodation —
/// 65536 interpreted allocations is pathologically slow under Miri. Off-Miri
/// builds are BYTE-IDENTICAL (this arm never compiles when `cfg(miri)` is unset)
/// and the fail-closed valve SEMANTICS are unchanged: the budget test still
/// asserts that `boajit_rt_alloc` returns a NULL payload once the ceiling is hit
/// AND succeeds with headroom below it — just at a smaller ceiling so the lane
/// finishes fast. 256 is comfortably above the test's incidental pre-loop
/// allocations, so the valve trips due to loop-exhaustion, not by accident.
#[cfg(miri)]
pub(super) const MAX_LIVE_NATIVE_OBJECTS: usize = 1 << 8;
/// Cumulative live-byte ceiling across native JIT GC-heap allocations (256 MiB).
pub(super) const MAX_LIVE_NATIVE_BYTES: usize = 256 * 1024 * 1024;

/// Runtime helper (M4.2 S1b) invoked by generated code to perform a heap
/// allocation: it allocates a fresh dense object/array of `count` `undefined`
/// slots on the non-moving heap and writes the owning [`JitValue`] (tag
/// [`ValueTag::Object`]) through `out`.
///
/// `shape_id` selects the object model (M4.3): the reserved id `0` allocates a
/// dense [`ObjKind::Array`] (no named properties), while any other id allocates a
/// plain [`ObjKind::Object`] whose property names are reconstructed, in
/// own-property order, from the shape registry via [`shape::key_names`]. Attaching
/// the keys here is what lets a natively-allocated object marshal back to boa
/// (`to_js_with_ctx`) with its original property names; generated store code then
/// fills the `count` slots. `count` MUST equal the shape's property count for an
/// object shape (the lowerer emits them together); a mismatch or an unknown
/// `shape_id` fails closed (NULL-payload bail, see the OOM valve below).
///
/// ABI (design §2.2, decoupled from the entry `NativeRet` ABI): the 16-byte result
/// travels by OUT-POINTER rather than the SysV/AAPCS64 two-register composite
/// return, so generated code passes `out` in the first integer-argument register,
/// `count` in the second, and `shape_id` in the third, then reads the payload back
/// from `*out`. This keeps the backend from having to classify a struct return and
/// matches the `extern "C"` calling convention the emitted `call`/`BLR` assumes.
///
/// A negative `count` is clamped to zero: the lowerer never emits one, but a
/// corrupted count must not drive an unbounded allocation (fail-closed).
///
/// OOM VALVE (M4.2 Phase B): when the thread-local GC heap already holds
/// [`MAX_LIVE_NATIVE_OBJECTS`] live objects, this allocates NOTHING and writes a
/// NULL-payload [`JitValue`] instead. The emitted `Alloc` site checks the returned
/// payload and, when zero, branches to the shared bail trampoline (bit-63
/// `BAIL_SENTINEL` path) so the whole unit deopts to the interpreter. Allocating a
/// not-yet-escaped array is NOT JS-observable, so an entry-only re-run applies no
/// side effect twice (EMPHASIS #1). A real allocation's payload is a non-null `Box`
/// pointer, so a zero payload unambiguously means "budget exceeded" (or the
/// fail-closed shape-mismatch path below).
///
/// # Safety
/// `out` must be a valid, aligned, writable pointer to exactly one [`JitValue`]
/// slot (generated code reserves this on its own frame before the call). Ownership
/// of the freshly allocated object transfers to `*out`; releasing it is the
/// caller's responsibility (the M4.2 collector / [`reclaim`]).
pub(crate) unsafe extern "C" fn boajit_rt_alloc(out: *mut JitValue, count: i32, shape_id: u32) {
    if out.is_null() {
        return;
    }
    // Per-native-execution allocation budget: bail (write a NULL payload) rather
    // than grow native garbage without bound. See MAX_LIVE_NATIVE_OBJECTS.
    if gc_live_count() >= MAX_LIVE_NATIVE_OBJECTS {
        // SAFETY: per the contract, `out` is a valid, aligned, writable JitValue slot.
        unsafe { out.write(bail_payload()) };
        return;
    }
    if count < 0 || (count as usize) > MAX_NATIVE_ALLOC_ELEMS {
        // SAFETY: per the contract, `out` is a valid, aligned, writable JitValue slot.
        unsafe { out.write(bail_payload()) };
        return;
    }
    let n = count as usize;
    let elem_bytes = TypedArrayKind::from_shape_id(shape_id)
        .map_or(core::mem::size_of::<JitValue>(), |k| k.elem_size_u8() as usize);
    let est_bytes = core::mem::size_of::<ObjHeader>().saturating_add(n.saturating_mul(elem_bytes));
    if gc_live_bytes().saturating_add(est_bytes) > MAX_LIVE_NATIVE_BYTES {
        // SAFETY: per the contract, `out` is a valid, aligned, writable JitValue slot.
        unsafe { out.write(bail_payload()) };
        return;
    }
    let value = if let Some(kind) = TypedArrayKind::from_shape_id(shape_id) {
        try_alloc_typed_array_object_with_header(kind, n)
            .map(|(jv, _)| jv)
            .unwrap_or_else(bail_payload)
    } else if shape_id == 0 {
        try_alloc_heap_object_zeroed(0, ObjKind::Array, std::sync::Arc::from([]), n)
            .map(|(jv, _)| jv)
            .unwrap_or_else(bail_payload)
    } else {
        match shape::slot_keys_arc(shape_id) {
            Some(keys) if keys.len() == n => {
                try_alloc_heap_object_zeroed(shape_id, ObjKind::Object, keys, n)
                    .map(|(jv, _)| jv)
                    .unwrap_or_else(bail_payload)
            }
            other => {
                if crate::is_debug_deopt_enabled() {
                    eprintln!(
                        "cit-js: boajit_rt_alloc: shape_id {shape_id} has no matching key set \
                         for count {n} (got {:?}); failing closed",
                        other.as_ref().map(|k| k.len())
                    );
                }
                // SAFETY: per the contract, `out` is a valid, aligned, writable JitValue slot.
                unsafe { out.write(bail_payload()) };
                return;
            }
        }
    };
    // SAFETY: per the contract, `out` is a valid, aligned, writable JitValue slot.
    unsafe { out.write(value) };
}

/// Runtime helper for JS `%` (`ModF64` / IEEE-754 fmod). Returns the floating
/// remainder of `a / b` carrying the SIGN OF THE DIVIDEND, exactly as ECMAScript
/// requires: `-6 % 3 == -0.0`, `5 % 0 == NaN`, `5 % Inf == 5`, `Inf % 3 == NaN`.
/// Rust's `f64` `%` operator IS fmod, so this is a one-line, total function over
/// every finite/Inf/NaN input pair (no trap, no zero-divisor guard needed).
///
/// Unlike [`boajit_rt_alloc`] this is PURE and allocation-free (never collects),
/// so the emitted `ModF64` call site records NO GC stackmap/safepoint — the op's
/// `Pure` effect is the single source of truth. It is reached through the same
/// reloc-free indirect-call ABI as `boajit_rt_alloc` (the backend materializes
/// this function's absolute address into a scratch register via an immediate hole
/// patched onto the RW alias, then `call`/`BLR`s it), so the generated code's
/// relocation table stays empty and W^X is preserved.
pub(crate) extern "C" fn boajit_rt_fmod(a: f64, b: f64) -> f64 {
    a % b
}

/// Runtime helper for JS `ToInt32` (`F64ToInt32`, ECMAScript 7.1.6): the modular
/// `f64 -> i32` narrowing that JS bitwise operators apply to their operands
/// (`x | 0`, `x & y`, ...). NaN and `±Inf` map to `0`; a finite value is truncated
/// toward zero and reduced modulo `2^32` into the signed 32-bit range (so e.g.
/// `3e9` wraps to a negative i32). This delegates to [`crate::jit::ir::ops::js_to_int32`]
/// — the SAME pure Rust reduction that `eval_ref`/crosscheck use as the oracle — so
/// the natively-emitted call is bit-identical to the reference semantics by construction.
///
/// Like [`boajit_rt_fmod`] (and unlike [`boajit_rt_alloc`]) it is PURE and
/// allocation-free (never collects), so the emitted `F64ToInt32` call site records
/// NO GC stackmap/safepoint — the op's `Pure` effect is the single source of truth.
/// It is reached through the same reloc-free indirect-call ABI as `boajit_rt_alloc`
/// (the backend materializes this function's absolute address into a scratch register
/// via an immediate hole patched onto the RW alias, then `call`/`BLR`s it), so the
/// generated code's relocation table stays empty and W^X is preserved.
pub(crate) extern "C" fn boajit_rt_f64_to_int32(a: f64) -> i32 {
    crate::jit::ir::ops::js_to_int32(a)
}

/// Runtime helper for ToNumber(JitValue) -> f64. Coerces any tagged JitValue
/// to its IEEE-754 double representation per ECMAScript specifications.
#[cfg(not(target_family = "wasm"))]
pub(crate) extern "C" fn boajit_rt_to_number(tag: u32, payload: u64) -> f64 {
    if tag == ValueTag::F64 as u32 {
        f64::from_bits(payload)
    } else if tag == ValueTag::I32 as u32 {
        (payload as u32 as i32) as f64
    } else if tag == ValueTag::Int as u32 {
        (payload as i64) as f64
    } else if tag == ValueTag::Bool as u32 {
        if (payload as u32) != 0 {
            1.0
        } else {
            0.0
        }
    } else if tag == ValueTag::Null as u32 {
        0.0
    } else {
        f64::NAN
    }
}

mod static_strings;
pub(super) use static_strings::lookup_static_string;
pub(crate) use static_strings::{
    is_static_string_ptr, resolve_static_string_header, try_get_or_intern_static_string,
};

pub(super) fn is_gc_prefixed_object(ptr: *const ObjHeader) -> bool {
    let addr = ptr.addr() as u64;
    if addr == 0 || (addr & 7) != 0 {
        return false;
    }
    let in_gc = GC_HEAP.with(|heap| heap.borrow().contains(&ptr.cast_mut()));
    if in_gc {
        // SAFETY: Membership in thread-local `GC_HEAP` guarantees `ptr` is a live `ObjHeader`.
        let shape_id = unsafe { (*ptr).shape_id };
        return shape_id != CONTEXT_SHAPE_ID;
    }
    is_static_string_ptr(addr)
}

/// The NULL-payload [`JitValue`] the generated `Alloc` site interprets as a bail
/// signal (budget exceeded or a fail-closed shape mismatch). A real allocation's
/// payload is a non-null `Box` pointer, so a zero payload is unambiguous.
pub(super) fn bail_payload() -> JitValue {
    JitValue { tag: ValueTag::Undefined as u32, payload: 0 }
}

/// Test-only: interprets `payload` as the `ObjHeader*` a [`boajit_rt_alloc`] result
/// carries, reads its element count, frees the object, and returns the count. Lets
/// the backend execution tests prove a natively-emitted `Alloc` produced a real,
/// well-formed heap array (of the requested length) without leaking it.
///
/// # Safety
/// `payload` must be the payload of a live [`JitValue`] produced by
/// [`boajit_rt_alloc`] (an owning `ObjHeader*`), not previously freed and with no
/// other live alias.
#[cfg(all(test, any(target_arch = "aarch64", all(unix, target_arch = "x86_64"))))]
pub(crate) unsafe fn take_alloc_result_len(payload: u64) -> u32 {
    let Some(ptr) = resolve_live_heap_ptr_mut(payload) else {
        panic!("take_alloc_result_len: payload must be a live heap object");
    };
    // SAFETY: per the contract, `ptr` is a live ObjHeader; read len before freeing.
    let len = unsafe { (*ptr).len };
    // SAFETY: `ptr` was produced by `alloc_heap_object`; reclaim it exactly once.
    unsafe { reclaim(ptr) };
    len
}

/// Recursively frees any Object-tagged entries in `slots` (deep free of a store).
///
/// # Safety
/// Every Object-tagged [`JitValue`] in `slots` must own a live [`ObjHeader`]
/// produced by [`alloc_heap_object`], reachable through no other live copy.
pub(super) unsafe fn reclaim_object_slots(slots: &[JitValue]) {
    for slot in slots {
        if slot.tag == ValueTag::Object as u32 {
            if let Some(ptr) = resolve_gc_heap_ptr_mut(slot.payload) {
                // SAFETY: forwarded from this function's contract; `ptr` carries original provenance.
                unsafe { reclaim(ptr) };
            }
        }
    }
}

/// Frees a boajit heap object previously produced by [`alloc_heap_object`],
/// recursively reclaiming any Object-tagged slots it owns. Registry-guarded and
/// idempotent: only a pointer still tracked on the thread-local GC heap is freed,
/// and unregistering it here makes a second `reclaim` (or a later [`collect`]) a
/// no-op — which closes the double-free window on the marshalling error paths that
/// deep-reclaim a partially-built object graph.
///
/// # Safety
/// `ptr` must be a non-dangling `ObjHeader*` returned (via a [`JitValue`] payload)
/// by [`alloc_heap_object`], with no other live alias. (Already-freed / untracked
/// pointers are ignored, so a benign double call is safe.)
unsafe fn free_inline_heap_object(ptr: *mut ObjHeader, deep_reclaim_children: bool) {
    // SAFETY: Caller unregistered `ptr` from `GC_HEAP` with exclusive ownership; `ptr` was allocated
    // via `inline_heap_object_layout(inline_cap)` with an initialized `HeapObjectPrefix`.
    unsafe {
        let prefix_ptr =
            ptr.byte_sub(core::mem::size_of::<HeapObjectPrefix>()).cast::<HeapObjectPrefix>();
        let kind = (*prefix_ptr).kind;
        let inline_cap = match kind {
            ObjKind::TypedArray(_) => 0,
            ObjKind::Object | ObjKind::Array => (*ptr).cap as usize,
        };
        if deep_reclaim_children && inline_cap > 0 {
            let slots_ptr = ptr.byte_add(core::mem::size_of::<ObjHeader>()).cast::<JitValue>();
            let slots = core::slice::from_raw_parts(slots_ptr, inline_cap);
            reclaim_object_slots(slots);
        }
        core::ptr::drop_in_place(prefix_ptr);
        if let Some(layout) = try_inline_heap_object_layout(inline_cap) {
            std::alloc::dealloc(prefix_ptr.cast::<u8>(), layout);
        }
    }
}

fn try_inline_context_record_layout(count: usize) -> Option<std::alloc::Layout> {
    let slots_bytes = count.checked_mul(core::mem::size_of::<JitValue>())?;
    let total = core::mem::size_of::<ContextRecord>().checked_add(slots_bytes)?;
    std::alloc::Layout::from_size_align(total, core::mem::align_of::<ContextRecord>()).ok()
}

pub fn alloc_context_record_heap(parent: *mut ContextRecord, count: usize) -> *mut ContextRecord {
    let clamped_count = count.min(u32::MAX as usize);
    let layout = try_inline_context_record_layout(clamped_count)
        .expect("cit-js: context record layout overflow");
    // SAFETY: `layout` has non-zero size (`ContextRecord` + `clamped_count * JitValue`), align 8;
    // zeroed `JitValue` bytes represent `ValueTag::Undefined` with payload `0`.
    let raw_bytes = unsafe { std::alloc::alloc_zeroed(layout) };
    assert!(!raw_bytes.is_null(), "cit-js: context record allocation OOM");
    let raw = raw_bytes.cast::<ContextRecord>();
    // SAFETY: `raw` points to a uniquely owned inline `[ContextRecord | JitValue[clamped_count]]`.
    unsafe {
        let slots_ptr = raw.byte_add(core::mem::size_of::<ContextRecord>()).cast::<JitValue>();
        raw.write(ContextRecord {
            header: ObjHeader {
                shape_id: CONTEXT_SHAPE_ID,
                gc_mark: 0,
                len: clamped_count as u32,
                cap: clamped_count as u32,
                slots: slots_ptr.expose_provenance() as u64,
            },
            parent_context: parent,
            slot_count: clamped_count as u32,
            _pad: 0,
        });
    }
    gc_register(raw.cast::<ObjHeader>());
    raw
}

unsafe fn free_inline_context_record(ptr: *mut ObjHeader, deep_reclaim_children: bool) {
    // SAFETY: Caller unregistered `ptr` from `GC_HEAP` with exclusive ownership; `ptr` was allocated
    // via `try_inline_context_record_layout(cap)` with `cap` inline `JitValue` slots.
    unsafe {
        let cap = (*ptr).cap as usize;
        if deep_reclaim_children && cap > 0 {
            let slots_ptr = ptr.byte_add(core::mem::size_of::<ContextRecord>()).cast::<JitValue>();
            let slots = core::slice::from_raw_parts(slots_ptr, cap);
            reclaim_object_slots(slots);
        }
        if let Some(layout) = try_inline_context_record_layout(cap) {
            std::alloc::dealloc(ptr.cast::<u8>(), layout);
        }
    }
}

pub(super) unsafe fn reclaim(ptr: *mut ObjHeader) {
    if ptr.is_null() || is_eden_ptr(ptr) {
        return;
    }
    if !gc_unregister(ptr) {
        return;
    }
    // SAFETY: `gc_unregister(ptr)` succeeded, confirming `ptr` is a uniquely owned live heap object.
    unsafe {
        if (*ptr).shape_id == CONTEXT_SHAPE_ID {
            free_inline_context_record(ptr, true);
        } else {
            free_inline_heap_object(ptr, true);
        }
    }
}

// --- M4.2 Phase B: non-moving mark-sweep collector + thread-local heap registry -
//
// The registry is the SINGLE source of truth for "every live boajit heap object on
// this thread". `alloc_heap_object` (the sole allocation choke point, reached by
// both the native `boajit_rt_alloc` producer and the boa marshaller) registers;
// `reclaim` and `collect` unregister+free. boajit heap objects are per-thread and
// never shared across threads — a native unit reads/writes only the objects it
// itself allocates, and no object escapes a unit as a LIVE completion (an object
// `Val`/`Ptr` completion bails and its pointer is discarded; see the collector
// trigger in `crate::jit::tiering`) — so a thread-local registry needs no locking
// and cannot be raced.

/// 64-bit FNV/Murmur mixed hash prime for chunk-wise fast pointer and ID hashing.
pub const FAST_HASHER_PRIME_64: u64 = 0x517c_c1b7_2722_0a95;

/// 64-bit SplitMix avalanche finalizer multiplier.
pub const FAST_HASHER_FINALIZER_PRIME_64: u64 = 0xff51_afd7_ed55_8ccd;

/// Ultra-fast pointer hash builder for thread-local GC collections.
/// Bypasses expensive SipHash overhead on pointer addresses.
#[derive(Default, Clone, Copy)]
pub struct FastPtrHasher(u64);

impl std::hash::Hasher for FastPtrHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let (chunks, rem) = bytes.as_chunks::<8>();
        for &c in chunks {
            self.0 = (self.0 ^ u64::from_ne_bytes(c)).wrapping_mul(FAST_HASHER_PRIME_64);
        }
        for &b in rem {
            self.0 = self.0.wrapping_mul(FAST_HASHER_PRIME_64) ^ (b as u64);
        }
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (i ^ (i >> 33)).wrapping_mul(FAST_HASHER_FINALIZER_PRIME_64);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
}

pub type FastPtrBuildHasher = std::hash::BuildHasherDefault<FastPtrHasher>;

thread_local! {
    /// The set of every live [`ObjHeader`] allocated on this thread and not yet
    /// reclaimed. Membership is what makes both `reclaim` and `collect` free each
    /// object exactly once.
    static GC_HEAP: RefCell<HashSet<*mut ObjHeader, FastPtrBuildHasher>> =
        RefCell::new(HashSet::with_hasher(FastPtrBuildHasher::default()));
    static GC_HEAP_NON_EMPTY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static GC_HEAP_LIVE_BYTES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Nesting depth of active [`GcPinGuard`] frames on this thread. While `> 0`,
    /// `collect` and `thread_eden_reset` defer reclamation until the outermost pin drops.
    static GC_PIN_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Records whether a `collect` or `thread_eden_reset` request was deferred while pinned.
    static GC_DEFERRED_COLLECT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(super) fn gc_is_pinned() -> bool {
    GC_PIN_DEPTH.with(std::cell::Cell::get) > 0
}

pub(super) fn gc_mark_deferred_collect() {
    GC_DEFERRED_COLLECT.with(|f| f.set(true));
}

/// RAII pin guard preventing re-entrant `collect(&[])` or `thread_eden_reset()` calls
/// from freeing GC heap objects or overwriting live Eden nursery allocations while
/// marshaling or copy-back frames still hold raw `ObjHeader` pointers.
pub(crate) struct GcPinGuard {
    _not_send: core::marker::PhantomData<*const ()>,
}

impl GcPinGuard {
    /// Enters a pinned scope on the current thread. Re-entrant: nested guards safely stack.
    #[must_use]
    pub(crate) fn enter() -> Self {
        GC_PIN_DEPTH.with(|d| d.set(d.get().saturating_add(1)));
        Self { _not_send: core::marker::PhantomData }
    }
}

impl Drop for GcPinGuard {
    fn drop(&mut self) {
        let remaining = GC_PIN_DEPTH.with(|d| {
            let next = d.get().saturating_sub(1);
            d.set(next);
            next
        });
        if remaining == 0 && GC_DEFERRED_COLLECT.with(|f| f.replace(false)) {
            // SAFETY: Pin depth returned to zero, so no active marshaler or copy-back
            // frame on this thread retains borrowed `ObjHeader` pointers.
            unsafe { collect(&[]) };
        }
    }
}

pub(crate) fn resolve_gc_heap_ptr_mut(addr: u64) -> Option<*mut ObjHeader> {
    if addr == 0 || (addr & 7) != 0 {
        return None;
    }
    let addr_usize = usize::try_from(addr).ok()?;
    let probe = core::ptr::without_provenance_mut::<ObjHeader>(addr_usize);
    GC_HEAP.with(|heap| heap.borrow().get(&probe).copied())
}

/// Resolves `addr` into a strict-provenance `*mut ObjHeader` in Eden or `GC_HEAP`.
#[must_use]
pub(crate) fn resolve_live_heap_ptr_mut(addr: u64) -> Option<*mut ObjHeader> {
    resolve_eden_live_ptr(addr).or_else(|| resolve_gc_heap_ptr_mut(addr))
}

/// Resolves `addr` into a strict-provenance `*const ObjHeader` in Eden, `GC_HEAP`, or static strings.
#[must_use]
pub(crate) fn resolve_live_heap_ptr(addr: u64) -> Option<*const ObjHeader> {
    resolve_live_heap_ptr_mut(addr)
        .and_then(core::ptr::NonNull::new)
        .map(|nn| nn.as_ptr().cast_const())
        .or_else(|| resolve_static_string_header(addr))
}

/// Returns `true` iff `addr` is a verified 8-byte-aligned live heap pointer in Eden,
/// `GC_HEAP`, or the static string pool.
#[must_use]
pub(crate) fn is_valid_live_heap_ptr(addr: u64) -> bool {
    resolve_live_heap_ptr(addr).is_some()
}

mod nursery;
pub use nursery::*;

/// Test-visible alias of `gc_live_count` used by the leak oracle, which asserts
/// the count returns to its baseline (or zero, after an empty-root collect) once
/// garbage is reclaimed.
pub fn heap_live_count() -> usize {
    gc_live_count()
}

/// Frees a single heap object WITHOUT recursing into its Object-tagged slots. The
/// mark-sweep [`collect`] sweeps each unreachable object exactly once, so a child
/// is freed by its OWN sweep step, not transitively here (recursing would
/// double-free a child that is itself in the sweep set). The caller has already
/// removed `ptr` from [`GC_HEAP`].
///
/// # Safety
/// `ptr` must be a non-dangling `ObjHeader*` produced by [`alloc_heap_object`],
/// already removed from the registry by the caller, with no other live alias.
pub(super) unsafe fn gc_free_one(ptr: *mut ObjHeader) {
    // SAFETY: Caller removed `ptr` from `GC_HEAP` as an unmarked object with no remaining live aliases.
    unsafe {
        if (*ptr).shape_id == CONTEXT_SHAPE_ID {
            free_inline_context_record(ptr, false);
        } else {
            free_inline_heap_object(ptr, false);
        }
    }
}

unsafe fn mark_reachable_from_roots(
    roots: &[*mut ObjHeader],
    live: &HashSet<*mut ObjHeader, FastPtrBuildHasher>,
) -> Vec<*mut ObjHeader> {
    let mut marked_eden: Vec<*mut ObjHeader> = Vec::new();
    let mut worklist: Vec<*mut ObjHeader> = Vec::new();
    for &root in roots {
        if live.contains(&root) || is_eden_ptr(root) {
            worklist.push(root);
        }
    }
    while let Some(ptr) = worklist.pop() {
        // SAFETY: `ptr` is verified above to belong to `live` (`GC_HEAP`) or the live thread nursery.
        let (shape_id, len, slots) = unsafe {
            if (*ptr).gc_mark != 0 {
                continue;
            }
            (*ptr).gc_mark = 1;
            if is_eden_ptr(ptr) {
                marked_eden.push(ptr);
            }
            ((*ptr).shape_id, (*ptr).len, (*ptr).slots)
        };

        if shape_id == CONTEXT_SHAPE_ID {
            let ctx_ptr = ptr.cast::<ContextRecord>();
            // SAFETY: `CONTEXT_SHAPE_ID` headers always begin a valid `ContextRecord`.
            let parent = unsafe { (*ctx_ptr).parent_context };
            if !parent.is_null() {
                let parent_hdr = parent.cast::<ObjHeader>();
                if live.contains(&parent_hdr) || is_eden_ptr(parent_hdr) {
                    worklist.push(parent_hdr);
                }
            }
        }

        if slots != 0 && TypedArrayKind::from_shape_id(shape_id).is_none() {
            // SAFETY: Non-TypedArray live objects store `len` initialized `JitValue` entries inline.
            let store: &[JitValue] = unsafe {
                let store_ptr = if shape_id == CONTEXT_SHAPE_ID {
                    ptr.byte_add(core::mem::size_of::<ContextRecord>()).cast::<JitValue>()
                } else {
                    ptr.byte_add(core::mem::size_of::<ObjHeader>()).cast::<JitValue>()
                };
                core::slice::from_raw_parts(store_ptr, len as usize)
            };
            for slot in store {
                if slot.tag == ValueTag::Object as u32 {
                    if let Ok(addr_usize) = usize::try_from(slot.payload) {
                        let probe = core::ptr::without_provenance_mut::<ObjHeader>(addr_usize);
                        if let Some(&child) = live.get(&probe) {
                            worklist.push(child);
                            continue;
                        }
                    }
                    if let Some(child) = resolve_eden_live_ptr(slot.payload) {
                        worklist.push(child);
                    }
                }
            }
        }
    }
    marked_eden
}

/// Runs one NON-MOVING MARK-SWEEP collection over the thread-local GC heap,
/// retaining every object reachable from `roots` (transitively, through
/// Object-tagged slots) and reclaiming the rest IN PLACE (addresses never move, so
/// every `ObjHeader*` generated code holds stays valid).
///
/// This is the M4.2 collector that replaces M4.1's explicit per-object free. Roots
/// are discovered at MayGC safepoints via the M2 stackmap machinery; at the
/// native-execution boundary the surviving-root set is provably EMPTY (a native
/// unit returns only a scalar completion — an object `Val` bails and its pointer is
/// discarded — so nothing it allocated escapes), which is why the trigger in
/// `crate::jit::tiering` passes `&[]`.
///
/// Marking uses the [`ObjHeader::gc_mark`] field reserved for exactly this purpose
/// and clears it again on every survivor, so between collections all mark bits are
/// zero. Only registered pointers are ever dereferenced (a `roots`/slot entry not
/// on the heap is ignored), so a stray or already-freed pointer cannot drive an
/// out-of-heap access or free.
///
/// # Safety
/// Every heap object that will still be USED after this call — by the caller, by
/// generated code, or after marshalling back to boa — MUST be reachable from
/// `roots`. Any live object NOT covered by `roots` is treated as garbage and
/// freed, so using it afterwards is a use-after-free. Callers at a point where no
/// object escapes (the native-execution boundary) pass an empty `roots`.
pub unsafe fn collect(roots: &[*mut ObjHeader]) {
    if gc_is_pinned() {
        gc_mark_deferred_collect();
        return;
    }
    // Fast path: if there are no live heap objects registered and roots are empty,
    // reset the thread bump nursery directly without borrowing `GC_HEAP`.
    if !GC_HEAP_NON_EMPTY.with(std::cell::Cell::get) && roots.is_empty() {
        thread_eden_reset();
        return;
    }
    let live_is_empty = GC_HEAP.with(|heap| heap.borrow().is_empty());
    if live_is_empty && roots.is_empty() {
        GC_HEAP_NON_EMPTY.with(|f| f.set(false));
        thread_eden_reset();
        return;
    }

    // Take the whole registry out so the mark/sweep below holds no `RefCell` borrow
    // across the frees. `collect` calls no user or generated code, so nothing can
    // allocate (and thus re-enter the thread-local) while it is taken.
    let live: HashSet<*mut ObjHeader, FastPtrBuildHasher> =
        GC_HEAP.with(|heap| std::mem::take(&mut *heap.borrow_mut()));

    // SAFETY: Caller guarantees every live root is in `roots`; `mark_reachable_from_roots`
    // only dereferences pointers verified against `live` or the live Eden nursery.
    let marked_eden = unsafe { mark_reachable_from_roots(roots, &live) };

    // SWEEP: survivors (marked) go back on the heap with their mark bit cleared;
    // everything else is unreachable garbage and is freed exactly once.
    let mut survivors: HashSet<*mut ObjHeader, FastPtrBuildHasher> =
        HashSet::with_capacity_and_hasher(live.len(), FastPtrBuildHasher::default());
    let mut survivor_bytes = 0usize;
    for ptr in live {
        // SAFETY: Every `ptr` in `live` was taken from `GC_HEAP`; unmarked entries are unreachable.
        unsafe {
            if (*ptr).gc_mark != 0 {
                (*ptr).gc_mark = 0;
                survivor_bytes = survivor_bytes.saturating_add(gc_object_byte_size(ptr));
                survivors.insert(ptr);
            } else {
                gc_free_one(ptr);
            }
        }
    }

    // Restore the survivors as the new registry contents.
    let has_survivors = !survivors.is_empty();
    GC_HEAP.with(|heap| {
        *heap.borrow_mut() = survivors;
    });
    GC_HEAP_LIVE_BYTES.with(|b| b.set(survivor_bytes));
    GC_HEAP_NON_EMPTY.with(|f| f.set(has_survivors));

    // Reset the thread bump nursery on empty-root (boundary) collections.
    if roots.is_empty() {
        thread_eden_reset();
    }

    for ptr in marked_eden {
        // SAFETY: Every `ptr` in `marked_eden` resides inside the thread nursery's allocated buffer.
        unsafe {
            (*ptr).gc_mark = 0;
        }
    }
}
