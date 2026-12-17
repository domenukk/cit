//! `boajit` value representation (Contract C1) + comparable normalization (C2).
//!
//! Two SEPARATE concerns live here:
//! 1. [`JitValue`] — the JIT's OWN `#[repr(C)]` internal value type whose field
//!    byte offsets are consumed by generated code and verified via `offset_of!`.
//! 2. [`NormValue`] / [`RunResult`] — the canonical, comparable normalization of a
//!    JS result used by the differential harness, built ONLY via public boa accessors.

use boa_engine::object::builtins::JsArray;
use boa_engine::object::ObjectInitializer;
use boa_engine::property::{Attribute, PropertyKey};
use boa_engine::{Context, JsObject, JsString, JsValue};
use std::cell::RefCell;
use std::collections::HashSet;

pub mod math_rt;
mod rope;
pub mod shape;
pub use math_rt::{boajit_rt_math_binary, boajit_rt_math_unary, MathBinaryOp, MathUnaryOp};
pub use rope::RopeString;

/// 32-byte AVX2 equality match-all bitmask (`_mm256_movemask_epi8` returning all 1s).
pub const AVX2_ALL_MATCH_MASK: i32 = -1;

/// 16-byte SSE2 equality match-all bitmask (`_mm_movemask_epi8` returning 16 1s).
pub const SSE2_ALL_MATCH_MASK: i32 = 0xFFFF;

/// 16-byte AArch64 NEON equality match-all lane minimum (`vminvq_u8(vceqq_u8(...)) == 0xFF`).
pub const NEON_ALL_MATCH_BYTE: u8 = 0xFF;

/// Vector and word sizes in bytes for whole-word SWAR/SIMD string comparisons.
pub const AVX2_VECTOR_BYTES: usize = 32;
pub const SSE2_VECTOR_BYTES: usize = 16;
pub const SWAR_U64_BYTES: usize = 8;
pub const SWAR_U32_BYTES: usize = 4;
pub const SWAR_U16_BYTES: usize = 2;

#[inline]
fn string_eq_vec_prefix(a: &[u8], b: &[u8]) -> Option<usize> {
    let len = a.len();
    let mut offset = 0;

    #[cfg(target_arch = "x86_64")]
    {
        // 32-byte AVX2 whole-word vector comparison
        if std::is_x86_feature_detected!("avx2") {
            use core::arch::x86_64::*;
            while offset + AVX2_VECTOR_BYTES <= len {
                // SAFETY: offset + AVX2_VECTOR_BYTES <= len, unaligned pointer loads valid
                unsafe {
                    let ptr_a = a.as_ptr().add(offset).cast::<__m256i>();
                    let ptr_b = b.as_ptr().add(offset).cast::<__m256i>();
                    let va = _mm256_loadu_si256(ptr_a);
                    let vb = _mm256_loadu_si256(ptr_b);
                    let cmp = _mm256_cmpeq_epi8(va, vb);
                    let mask = _mm256_movemask_epi8(cmp);
                    if mask != AVX2_ALL_MATCH_MASK {
                        return None;
                    }
                }
                offset += AVX2_VECTOR_BYTES;
            }
        }
        // 16-byte SSE2 whole-word vector comparison (baseline on x86-64)
        while offset + SSE2_VECTOR_BYTES <= len {
            use core::arch::x86_64::*;
            // SAFETY: offset + SSE2_VECTOR_BYTES <= len, unaligned pointer loads valid
            unsafe {
                let ptr_a = a.as_ptr().add(offset).cast::<__m128i>();
                let ptr_b = b.as_ptr().add(offset).cast::<__m128i>();
                let va = _mm_loadu_si128(ptr_a);
                let vb = _mm_loadu_si128(ptr_b);
                let cmp = _mm_cmpeq_epi8(va, vb);
                let mask = _mm_movemask_epi8(cmp);
                if mask != SSE2_ALL_MATCH_MASK {
                    return None;
                }
            }
            offset += SSE2_VECTOR_BYTES;
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        use core::arch::aarch64::{vceqq_u8, vld1q_u8, vminvq_u8};
        while offset + SSE2_VECTOR_BYTES <= len {
            // SAFETY: `offset + SSE2_VECTOR_BYTES <= len` guarantees valid 16-byte loads from
            // both equal-length slices `a` and `b`, and NEON is enabled by `target_feature = "neon"`.
            let all_eq = unsafe {
                let va = vld1q_u8(a.as_ptr().add(offset));
                let vb = vld1q_u8(b.as_ptr().add(offset));
                vminvq_u8(vceqq_u8(va, vb)) == NEON_ALL_MATCH_BYTE
            };
            if !all_eq {
                return None;
            }
            offset += SSE2_VECTOR_BYTES;
        }
    }

    #[cfg(not(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_feature = "neon")
    )))]
    {
        // Portable 16-byte whole-word comparison via u128
        while offset + SSE2_VECTOR_BYTES <= len {
            // SAFETY: `offset + SSE2_VECTOR_BYTES <= len` for both equal-length slices `a` and `b`.
            let (w_a, w_b) = unsafe {
                (
                    a.as_ptr().add(offset).cast::<u128>().read_unaligned(),
                    b.as_ptr().add(offset).cast::<u128>().read_unaligned(),
                )
            };
            if w_a != w_b {
                return None;
            }
            offset += SSE2_VECTOR_BYTES;
        }
    }

    Some(offset)
}

/// High-performance SIMD-accelerated (AVX2 / SSE2 / AArch64 NEON) and 8-byte SWAR (`u64`) string
/// comparison.
///
/// Tests whole words (32-byte AVX2 vectors, 16-byte SSE2/NEON/u128 words, and 8-byte `u64` words)
/// before testing any tail bytes. For string lengths $\ge 8$, an overlapping 8-byte SWAR
/// load checks the remaining tail in a single instruction without byte-by-byte loops.
#[must_use]
pub fn string_eq_simd_swar(a: &[u8], b: &[u8]) -> bool {
    let len = a.len();
    if len != b.len() {
        return false;
    }
    if len == 0 || a.as_ptr() == b.as_ptr() {
        return true;
    }

    let Some(mut offset) = string_eq_vec_prefix(a, b) else {
        return false;
    };

    // 8-byte SWAR (u64 integer whole-word comparison)
    while offset + SWAR_U64_BYTES <= len {
        // SAFETY: `offset + SWAR_U64_BYTES <= len` for both slices `a` and `b`.
        let (w_a, w_b) = unsafe {
            (
                a.as_ptr().add(offset).cast::<u64>().read_unaligned(),
                b.as_ptr().add(offset).cast::<u64>().read_unaligned(),
            )
        };
        if w_a != w_b {
            return false;
        }
        offset += SWAR_U64_BYTES;
    }

    string_eq_tail_swar(a, b, offset)
}

#[inline]
fn string_eq_tail_swar(a: &[u8], b: &[u8], offset: usize) -> bool {
    let len = a.len();
    // Tail handling without byte-by-byte loops when len >= 8
    let remaining = len - offset;
    if remaining == 0 {
        return true;
    }

    if len >= SWAR_U64_BYTES {
        let tail_idx = len - SWAR_U64_BYTES;
        // SAFETY: `tail_idx + SWAR_U64_BYTES == len` for both equal-length slices `a` and `b`.
        let (w_a, w_b) = unsafe {
            (
                a.as_ptr().add(tail_idx).cast::<u64>().read_unaligned(),
                b.as_ptr().add(tail_idx).cast::<u64>().read_unaligned(),
            )
        };
        return w_a == w_b;
    }

    if len >= SWAR_U32_BYTES {
        // SAFETY: `len >= SWAR_U32_BYTES` guarantees valid unaligned `u32` reads at head and tail.
        return unsafe {
            let w_a = a.as_ptr().cast::<u32>().read_unaligned();
            let w_b = b.as_ptr().cast::<u32>().read_unaligned();
            if w_a != w_b {
                false
            } else {
                let tail_a = a.as_ptr().add(len - SWAR_U32_BYTES).cast::<u32>().read_unaligned();
                let tail_b = b.as_ptr().add(len - SWAR_U32_BYTES).cast::<u32>().read_unaligned();
                tail_a == tail_b
            }
        };
    }

    if len >= SWAR_U16_BYTES {
        // SAFETY: `len >= SWAR_U16_BYTES` guarantees valid unaligned `u16` reads at offset 0.
        let (w_a, w_b) = unsafe {
            (a.as_ptr().cast::<u16>().read_unaligned(), b.as_ptr().cast::<u16>().read_unaligned())
        };
        if w_a != w_b {
            return false;
        }
        return a[len - 1] == b[len - 1];
    }

    a[0] == b[0]
}

/// IEEE-754 64-bit floating point negative zero (`-0.0f64`) bit pattern.
pub const NEGATIVE_ZERO_BITS: u64 = 0x8000_0000_0000_0000;

/// Canonical property name constants for runtime marshalling.
pub const PROP_CONSTRUCTOR: &str = "constructor";
pub const PROP_NAME: &str = "name";
pub const PROP_LENGTH: &str = "length";

/// Canonical typed array constructor names.
pub const TYPED_ARRAY_NAME_INT8: &str = "Int8Array";
pub const TYPED_ARRAY_NAME_UINT8: &str = "Uint8Array";
pub const TYPED_ARRAY_NAME_UINT8_CLAMPED: &str = "Uint8ClampedArray";
pub const TYPED_ARRAY_NAME_INT16: &str = "Int16Array";
pub const TYPED_ARRAY_NAME_UINT16: &str = "Uint16Array";
pub const TYPED_ARRAY_NAME_INT32: &str = "Int32Array";
pub const TYPED_ARRAY_NAME_UINT32: &str = "Uint32Array";
pub const TYPED_ARRAY_NAME_FLOAT32: &str = "Float32Array";
pub const TYPED_ARRAY_NAME_FLOAT64: &str = "Float64Array";

/// Discriminant for [`JitValue`]. `#[repr(u32)]` so codegen can emit these as
/// immediate constants and match on the in-memory tag field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum ValueTag {
    /// The JS `undefined` value; payload unused.
    Undefined = 0,
    /// The JS `null` value; payload unused.
    Null = 1,
    /// A boolean; payload is `0` (false) or `1` (true).
    Bool = 2,
    /// A 64-bit signed integer; payload is the `i64` bit-reinterpreted to `u64`.
    Int = 3,
    /// An IEEE-754 double; payload is the `f64` bit pattern (`f64::to_bits`). (M1a-1)
    F64 = 4,
    /// A 32-bit signed integer fast-path value; payload is the `i32` zero-extended. (M1a-1)
    I32 = 5,
    /// A JS object or array; payload is a non-moving-heap `ObjHeader*` bit-cast to
    /// `u64` (see [`ObjHeader`]). Whether the value is a plain object or a dense
    /// array is recorded on the Rust-side owner, keeping [`ObjHeader`] locked to its
    /// five codegen-facing fields. (M4.1)
    Object = 6,
}

/// The JIT's OWN value representation. `#[repr(C)]` guarantees a STABLE layout
/// whose field offsets are consumed by generated code and verified via `offset_of!`.
///
/// Layout (x86-64): `tag` @ 0 (u32 + 4B pad), `payload` @ 8 (u64); size 16, align 8.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct JitValue {
    /// Discriminant (a [`ValueTag`] reinterpreted as `u32`).
    pub tag: u32,
    /// Payload whose interpretation depends on `tag`.
    pub payload: u64,
}

impl JitValue {
    /// Byte offset of `tag` that generated code loads. MUST equal `offset_of!(JitValue, tag)`.
    pub const TAG_OFFSET: usize = 0;
    /// Byte offset of `payload` that generated code loads. MUST equal `offset_of!(JitValue, payload)`.
    pub const PAYLOAD_OFFSET: usize = 8;

    /// Constructs the `undefined` value.
    #[must_use]
    pub const fn undefined() -> Self {
        Self { tag: ValueTag::Undefined as u32, payload: 0 }
    }

    /// Constructs the `null` value.
    #[must_use]
    pub const fn null() -> Self {
        Self { tag: ValueTag::Null as u32, payload: 0 }
    }

    /// Constructs a boolean value.
    #[must_use]
    pub const fn bool(b: bool) -> Self {
        Self { tag: ValueTag::Bool as u32, payload: b as u64 }
    }

    /// Constructs a 64-bit integer value.
    #[must_use]
    pub const fn int(i: i64) -> Self {
        Self { tag: ValueTag::Int as u32, payload: i as u64 }
    }

    /// Returns the integer payload if this value is tagged as an integer.
    #[must_use]
    pub fn as_int(self) -> Option<i64> {
        (self.tag == ValueTag::Int as u32).then_some(self.payload as i64)
    }

    /// Returns the boolean payload if this value is tagged as a boolean.
    #[must_use]
    pub fn as_bool(self) -> Option<bool> {
        (self.tag == ValueTag::Bool as u32).then_some(self.payload != 0)
    }

    /// Constructs an IEEE-754 double value (M1a-1 f64 numeric domain).
    #[must_use]
    pub const fn f64(x: f64) -> Self {
        Self { tag: ValueTag::F64 as u32, payload: x.to_bits() }
    }

    /// Constructs a 32-bit signed integer value (M1a-1 i32 fast-path domain).
    #[must_use]
    pub const fn i32(x: i32) -> Self {
        Self { tag: ValueTag::I32 as u32, payload: x as u32 as u64 }
    }

    /// Reinterprets the payload as an `f64`. The caller guarantees this value carries
    /// a [`ValueTag::F64`] payload (the IR builder / differential fuzzer enforce typing).
    #[must_use]
    pub const fn as_f64(self) -> f64 {
        f64::from_bits(self.payload)
    }

    /// Reinterprets the low 32 payload bits as an `i32`. The caller guarantees this
    /// value carries a [`ValueTag::I32`] payload.
    #[must_use]
    pub const fn as_i32(self) -> i32 {
        self.payload as u32 as i32
    }

    /// Marshals a SCALAR value into a boa `JsValue` via PUBLIC constructors only.
    /// Object values require a [`Context`] to rebuild the JS object and are handled
    /// by [`JitValue::to_js_with_ctx`]; here an object marshals to `undefined`.
    #[must_use]
    pub fn to_js(self) -> JsValue {
        match self.tag {
            t if t == ValueTag::Undefined as u32 => JsValue::undefined(),
            t if t == ValueTag::Null as u32 => JsValue::null(),
            t if t == ValueTag::Bool as u32 => JsValue::from(self.payload != 0),
            t if t == ValueTag::Int as u32 => JsValue::from(self.payload as i64),
            t if t == ValueTag::F64 as u32 => JsValue::from(self.as_f64()),
            t if t == ValueTag::I32 as u32 => JsValue::from(self.as_i32()),
            // Objects (tag == Object) need a `Context` to rebuild the JS object,
            // which this ctx-free path lacks, so they fall through to `undefined`;
            // use [`JitValue::to_js_with_ctx`] to marshal objects/arrays.
            _ => JsValue::undefined(),
        }
    }

    /// Marshals a boa `JsValue` into the M0 `JitValue` domain, or `None` if outside it.
    ///
    /// Uses only PUBLIC accessors (`is_undefined`/`is_null`/`as_boolean`/`is_integer`/`as_number`).
    #[must_use]
    pub fn from_js(v: &JsValue) -> Option<Self> {
        if v.is_undefined() {
            return Some(Self::undefined());
        }
        if v.is_null() {
            return Some(Self::null());
        }
        if let Some(b) = v.as_boolean() {
            return Some(Self::bool(b));
        }
        if let Some(n) = v.as_number() {
            if n.to_bits() == NEGATIVE_ZERO_BITS {
                return Some(Self::f64(n));
            }
            if n.fract() == 0.0 && n >= (i32::MIN as f64) && n <= (i32::MAX as f64) {
                return Some(Self::int(n as i64));
            }
        }
        None // Rational/String/Object/Symbol/BigInt not in the scalar domain;
             // objects/arrays are handled by `from_js_with_ctx` (needs a Context).
    }

    /// Marshals a boa `JsValue` into the `JitValue` domain, EAGERLY deep-copying JS
    /// objects and arrays into boajit's OWN non-moving heap representation using
    /// only PUBLIC boa APIs (`own_property_keys` / `get` / `is_array`). Scalars
    /// delegate to [`JitValue::from_js`]. Returns `None` for values outside the
    /// supported domain: symbol-keyed properties, getters that throw, a
    /// non-marshalable leaf (e.g. a string/`BigInt`), or nesting deeper than
    /// `MAX_MARSHAL_DEPTH`. Such programs simply deopt-to-interpreter (M4.1).
    ///
    /// Unlike [`JitValue::from_js`] this needs a [`Context`] because boa property
    /// reads are context-threaded. An Object result is registered on the
    /// thread-local GC heap and is reclaimed by the M4.2 mark-sweep collector once
    /// it is no longer reachable from any root (e.g. at the native-execution
    /// boundary via `collect`), or eagerly on a marshalling error path.
    #[must_use]
    pub fn from_js_with_ctx(v: &JsValue, context: &mut Context) -> Option<Self> {
        Self::from_js_with_ctx_depth(v, context, 0)
    }

    /// Depth-bounded recursion backing [`JitValue::from_js_with_ctx`].
    fn from_js_with_ctx_depth(v: &JsValue, context: &mut Context, depth: u32) -> Option<Self> {
        // Scalars first: reuse the context-free marshaller.
        if let Some(scalar) = Self::from_js(v) {
            return Some(scalar);
        }
        let object = v.as_object()?;
        if depth >= MAX_MARSHAL_DEPTH {
            return None;
        }
        if object.is::<boa_engine::builtins::typed_array::TypedArray>() {
            return Self::marshal_typed_array(&object, context);
        }
        if object.is_array() {
            Self::marshal_array(&object, context, depth)
        } else {
            Self::marshal_object(&object, context, depth)
        }
    }

    fn marshal_typed_array(object: &JsObject, context: &mut Context) -> Option<Self> {
        use boa_engine::builtins::typed_array::{
            TypedArray as RawBoaTa, TypedArrayKind as BoaTaKind,
        };
        let (kind, raw_byte_off) = {
            let ta_ref = object.downcast_ref::<RawBoaTa>()?;
            let k = match ta_ref.kind() {
                BoaTaKind::Int8 => TypedArrayKind::Int8,
                BoaTaKind::Uint8 => TypedArrayKind::Uint8,
                BoaTaKind::Uint8Clamped => TypedArrayKind::Uint8Clamped,
                BoaTaKind::Int16 => TypedArrayKind::Int16,
                BoaTaKind::Uint16 => TypedArrayKind::Uint16,
                BoaTaKind::Int32 => TypedArrayKind::Int32,
                BoaTaKind::Uint32 => TypedArrayKind::Uint32,
                BoaTaKind::Float32 => TypedArrayKind::Float32,
                BoaTaKind::Float64 => TypedArrayKind::Float64,
                _ => return None,
            };
            (k, ta_ref.byte_offset())
        };
        let ta = boa_engine::object::builtins::JsTypedArray::from_object(object.clone()).ok()?;
        let backing_buf = ta.buffer(context).ok()?.as_object()?.clone();
        let ab = boa_engine::object::builtins::JsArrayBuffer::from_object(backing_buf).ok()?;
        let src_data = ab.data()?;
        let byte_len =
            usize::try_from(object.downcast_ref::<RawBoaTa>()?.byte_length(src_data.len())).ok()?;
        let byte_off = usize::try_from(raw_byte_off).ok()?;
        let length = byte_len / kind.elem_size();
        if length > MAX_MARSHAL_ELEMS {
            return None;
        }
        let src_slice = src_data.get(byte_off..byte_off.checked_add(byte_len)?)?;
        let (val, hdr) = heap::try_alloc_typed_array_object_with_header(kind, length)?;
        // SAFETY: `hdr` was freshly allocated with `byte_len` writable raw bytes.
        unsafe {
            write_heap_object_raw_bytes(hdr, |bytes| {
                if bytes.len() == src_slice.len() {
                    if cfg!(target_endian = "little") || kind.elem_size() == 1 {
                        bytes.copy_from_slice(src_slice);
                    } else {
                        let es = kind.elem_size();
                        for (dst_elem, src_elem) in
                            bytes.chunks_exact_mut(es).zip(src_slice.chunks_exact(es))
                        {
                            for (d, &s) in dst_elem.iter_mut().zip(src_elem.iter().rev()) {
                                *d = s;
                            }
                        }
                    }
                }
            });
        }
        Some(val)
    }

    /// Eagerly copies a dense JS array's `0..length` elements into a new heap object.
    fn marshal_array(object: &JsObject, context: &mut Context, depth: u32) -> Option<Self> {
        let array = JsArray::from_object(object.clone()).ok()?;
        let length = match array.length(context) {
            Ok(n) => n,
            Err(e) => {
                if crate::is_debug_deopt_enabled() {
                    eprintln!("cit-js: from_js_with_ctx: array length read failed: {e}");
                }
                return None;
            }
        };
        // A boa index is a `NonMaxU32`, so anything past the u32 range is unmarshalable.
        if length > u64::from(u32::MAX) {
            return None;
        }
        // Breadth cap (F2): a sparse array can carry a huge *declared* `length` (up
        // to `u32::MAX`) while holding almost no real elements. Eagerly sizing the
        // backing `Vec` to that length would drive a multi-gigabyte allocation
        // (`u32::MAX * size_of::<JitValue>()` ≈ 64 GiB) whose failure ABORTS the
        // process rather than bailing. Cap the eager copy at `MAX_MARSHAL_ELEMS` and
        // deopt-to-interpreter beyond it (the interpreter handles such arrays).
        if length > MAX_MARSHAL_ELEMS as u64 {
            return None;
        }
        let mut elems: Vec<JitValue> = Vec::with_capacity(length as usize);
        for index in 0..length {
            let element = match object.get(index as u32, context) {
                Ok(val) => val,
                Err(e) => {
                    if crate::is_debug_deopt_enabled() {
                        eprintln!(
                            "cit-js: from_js_with_ctx: array element {index} read failed: {e}"
                        );
                    }
                    // SAFETY: `elems` holds only heap objects allocated in this call.
                    unsafe { reclaim_object_slots(&elems) };
                    return None;
                }
            };
            match Self::from_js_with_ctx_depth(&element, context, depth + 1) {
                Some(child) => elems.push(child),
                None => {
                    // SAFETY: `elems` holds only heap objects allocated in this call.
                    unsafe { reclaim_object_slots(&elems) };
                    return None;
                }
            }
        }
        let jv = alloc_heap_object(0, ObjKind::Array, Vec::new(), elems);
        (jv.payload != 0).then_some(jv)
    }

    /// Eagerly copies a plain object's own properties (in own-key order) into a new
    /// heap object, preserving each key for the reverse marshal.
    fn marshal_object(object: &JsObject, context: &mut Context, depth: u32) -> Option<Self> {
        let prop_keys = match object.own_property_keys(context) {
            Ok(keys) => keys,
            Err(e) => {
                if crate::is_debug_deopt_enabled() {
                    eprintln!("cit-js: from_js_with_ctx: own_property_keys failed: {e}");
                }
                return None;
            }
        };
        let mut keys: Vec<SlotKey> = Vec::with_capacity(prop_keys.len());
        let mut elems: Vec<JitValue> = Vec::with_capacity(prop_keys.len());
        for key in prop_keys {
            let slot_key = match &key {
                PropertyKey::String(s) => SlotKey::Name(s.to_std_string_escaped()),
                PropertyKey::Index(i) => SlotKey::Index(i.get()),
                PropertyKey::Symbol(_) => {
                    // Symbol-keyed properties are outside the M4.1 marshalling domain.
                    // SAFETY: `elems` holds only heap objects allocated in this call.
                    unsafe { reclaim_object_slots(&elems) };
                    return None;
                }
            };
            let value = match object.get(key, context) {
                Ok(val) => val,
                Err(e) => {
                    if crate::is_debug_deopt_enabled() {
                        eprintln!("cit-js: from_js_with_ctx: property read failed: {e}");
                    }
                    // SAFETY: `elems` holds only heap objects allocated in this call.
                    unsafe { reclaim_object_slots(&elems) };
                    return None;
                }
            };
            match Self::from_js_with_ctx_depth(&value, context, depth + 1) {
                Some(child) => {
                    keys.push(slot_key);
                    elems.push(child);
                }
                None => {
                    // SAFETY: `elems` holds only heap objects allocated in this call.
                    unsafe { reclaim_object_slots(&elems) };
                    return None;
                }
            }
        }
        // Register the object's property key set to obtain a shape_id so native
        // shape-guarded field reads (M4.3) can match against it. Index keys are
        // converted to their string representation (matching the key names the
        // lowerer resolves `obj.field` against).
        let key_names: Vec<String> = keys
            .iter()
            .map(|k| match k {
                SlotKey::Name(n) => n.clone(),
                SlotKey::Index(i) => i.to_string(),
            })
            .collect();
        let shape_id = shape::register_object(&key_names);
        for (slot_idx, elem) in elems.iter().enumerate() {
            let ir_ty = if elem.tag == ValueTag::I32 as u32 || elem.tag == ValueTag::Int as u32 {
                crate::jit::ir::IrType::I32
            } else if elem.tag == ValueTag::F64 as u32 {
                crate::jit::ir::IrType::F64
            } else if elem.tag == ValueTag::Bool as u32 {
                crate::jit::ir::IrType::Bool
            } else {
                crate::jit::ir::IrType::Val
            };
            shape::record_slot_type(shape_id, slot_idx as u32, ir_ty);
        }
        let jv = alloc_heap_object(shape_id, ObjKind::Object, keys, elems);
        (jv.payload != 0).then_some(jv)
    }

    /// Marshals into a boa `JsValue`, rebuilding objects and arrays through PUBLIC
    /// boa constructors ([`ObjectInitializer`] / [`JsArray::from_iter`]). Scalars
    /// delegate to [`JitValue::to_js`]. A [`Context`] is required because building a
    /// JS object/array is context-threaded in boa (the ctx-free [`JitValue::to_js`]
    /// cannot rebuild objects and returns `undefined` for them).
    #[must_use]
    pub fn to_js_with_ctx(self, context: &mut Context) -> JsValue {
        self.to_js_with_ctx_depth(context, 0)
    }

    fn typed_array_bytes_to_js(
        kind: TypedArrayKind,
        raw_bytes: &[u8],
        len: usize,
        context: &mut Context,
    ) -> JsValue {
        use boa_engine::object::builtins::{
            JsFloat32Array, JsFloat64Array, JsInt16Array, JsInt32Array, JsInt8Array, JsUint16Array,
            JsUint32Array, JsUint8Array, JsUint8ClampedArray,
        };
        let Some(needed_bytes) = len.checked_mul(kind.elem_size()) else {
            return JsValue::undefined();
        };
        if raw_bytes.len() < needed_bytes {
            return JsValue::undefined();
        }
        // Snapshot raw bytes into an owned Rust buffer before invoking any Boa constructor
        // so re-entrant JS cannot invalidate or alias the underlying JIT buffer.
        let owned = raw_bytes[..needed_bytes].to_vec();
        let res = match kind {
            TypedArrayKind::Int8 => {
                JsInt8Array::from_iter(owned.iter().copied().map(|b| b as i8), context)
                    .map(JsValue::from)
            }
            TypedArrayKind::Uint8 => JsUint8Array::from_iter(owned, context).map(JsValue::from),
            TypedArrayKind::Uint8Clamped => {
                JsUint8ClampedArray::from_iter(owned, context).map(JsValue::from)
            }
            TypedArrayKind::Int16 => JsInt16Array::from_iter(
                owned.as_chunks::<2>().0.iter().copied().map(i16::from_le_bytes),
                context,
            )
            .map(JsValue::from),
            TypedArrayKind::Uint16 => JsUint16Array::from_iter(
                owned.as_chunks::<2>().0.iter().copied().map(u16::from_le_bytes),
                context,
            )
            .map(JsValue::from),
            TypedArrayKind::Int32 => JsInt32Array::from_iter(
                owned.as_chunks::<4>().0.iter().copied().map(i32::from_le_bytes),
                context,
            )
            .map(JsValue::from),
            TypedArrayKind::Uint32 => JsUint32Array::from_iter(
                owned.as_chunks::<4>().0.iter().copied().map(u32::from_le_bytes),
                context,
            )
            .map(JsValue::from),
            TypedArrayKind::Float32 => JsFloat32Array::from_iter(
                owned.as_chunks::<4>().0.iter().copied().map(f32::from_le_bytes),
                context,
            )
            .map(JsValue::from),
            TypedArrayKind::Float64 => JsFloat64Array::from_iter(
                owned.as_chunks::<8>().0.iter().copied().map(f64::from_le_bytes),
                context,
            )
            .map(JsValue::from),
        };
        match res {
            Ok(v) => v,
            Err(err) => {
                if crate::is_debug_deopt_enabled() {
                    eprintln!("cit-js: typed_array_bytes_to_js failed for {}: {err}", kind.name());
                }
                JsValue::undefined()
            }
        }
    }

    fn eden_object_to_js(
        hdr_addr: u64,
        hdr: *const ObjHeader,
        context: &mut Context,
        depth: u32,
    ) -> JsValue {
        // SAFETY: Caller verified `is_eden_ptr(hdr)` so `hdr` is an aligned live `ObjHeader` in Eden.
        let (shape_id, len, slots_addr) =
            unsafe { ((*hdr).shape_id, (*hdr).len as usize, (*hdr).slots) };
        if shape_id == shape::CONTEXT_SHAPE_ID {
            return JsValue::undefined();
        }
        let Some(inline_addr) = hdr_addr.checked_add(core::mem::size_of::<ObjHeader>() as u64)
        else {
            return JsValue::undefined();
        };
        if let Some(ta_kind) = TypedArrayKind::from_shape_id(shape_id) {
            let Some(byte_len) = len.checked_mul(ta_kind.elem_size()) else {
                return JsValue::undefined();
            };
            if slots_addr != inline_addr || !heap::is_eden_live_byte_span(inline_addr, byte_len) {
                return JsValue::undefined();
            }
            // SAFETY: `is_eden_live_byte_span` verified `[inline_addr, inline_addr + byte_len)` is live.
            let raw_bytes = unsafe {
                let data_ptr = hdr.byte_add(core::mem::size_of::<ObjHeader>()).cast::<u8>();
                core::slice::from_raw_parts(data_ptr, byte_len)
            };
            return Self::typed_array_bytes_to_js(ta_kind, raw_bytes, len, context);
        }
        let Some(slots_bytes) = len.checked_mul(core::mem::size_of::<JitValue>()) else {
            return JsValue::undefined();
        };
        if !heap::is_eden_live_byte_span(inline_addr, slots_bytes) {
            return JsValue::undefined();
        }
        // SAFETY: `is_eden_live_byte_span` verified `len` inline `JitValue` slots are live in Eden.
        let slots = unsafe { heap_object_slots(hdr) }.to_vec();
        if shape_id == shape::ARRAY_SHAPE_ID {
            let children: Vec<JsValue> =
                slots.into_iter().map(|s| s.to_js_with_ctx_depth(context, depth + 1)).collect();
            return JsValue::from(JsArray::from_iter(children, context));
        }
        let Some(keys) = shape::slot_keys_arc(shape_id) else {
            return JsValue::undefined();
        };
        let children: Vec<JsValue> =
            slots.into_iter().map(|s| s.to_js_with_ctx_depth(context, depth + 1)).collect();
        Self::build_js_object(&keys, children, context)
    }

    fn build_js_object(keys: &[SlotKey], children: Vec<JsValue>, context: &mut Context) -> JsValue {
        let mut init = ObjectInitializer::new(context);
        for (slot_key, child) in keys.iter().zip(children) {
            match slot_key {
                SlotKey::Name(name) => {
                    init.property(JsString::from(name.as_str()), child, Attribute::all());
                }
                SlotKey::Index(index) => {
                    init.property(*index, child, Attribute::all());
                }
            }
        }
        JsValue::from(init.build())
    }

    fn to_js_with_ctx_depth(self, context: &mut Context, depth: u32) -> JsValue {
        if self.tag != ValueTag::Object as u32 {
            return self.to_js();
        }
        if depth >= heap::MAX_MARSHAL_DEPTH {
            return JsValue::undefined();
        }
        let _gc_pin = GcPinGuard::enter();
        let Some(hdr) = resolve_live_heap_ptr(self.payload) else {
            return JsValue::undefined();
        };
        if is_eden_ptr(hdr) {
            return Self::eden_object_to_js(self.payload, hdr, context, depth);
        }
        if !heap::is_gc_prefixed_object(hdr) {
            return JsValue::undefined();
        }
        // SAFETY: `is_gc_prefixed_object(hdr)` verified `hdr` is a live prefixed heap object.
        let obj_kind = unsafe { heap_object_kind(hdr) };
        match obj_kind {
            ObjKind::TypedArray(kind) => {
                // SAFETY: `hdr` is a live `ObjKind::TypedArray(kind)` verified immediately above.
                let Some(bytes) = (unsafe { try_heap_object_raw_bytes(hdr) }) else {
                    return JsValue::undefined();
                };
                // SAFETY: `hdr` is a live `ObjHeader` pinned by `_gc_pin`.
                let len = unsafe { (*hdr).len as usize };
                Self::typed_array_bytes_to_js(kind, bytes, len, context)
            }
            ObjKind::Array => {
                // SAFETY: `hdr` is a live `ObjKind::Array` with `len` inline `JitValue` slots.
                let slots = unsafe { heap_object_slots(hdr) }.to_vec();
                let children: Vec<JsValue> = slots
                    .into_iter()
                    .map(|slot| slot.to_js_with_ctx_depth(context, depth + 1))
                    .collect();
                JsValue::from(JsArray::from_iter(children, context))
            }
            ObjKind::Object => {
                // SAFETY: `is_gc_prefixed_object(hdr)` verified `hdr` is a live `ObjHeader`.
                if shape::is_string_shape(unsafe { (*hdr).shape_id }) {
                    return heap::lookup_static_string(self.payload)
                        .map_or_else(JsValue::undefined, |s| JsValue::from(JsString::from(s)));
                }
                // SAFETY: `hdr` is a live `ObjKind::Object` with valid prefix keys and inline slots.
                let (slots, keys) =
                    unsafe { (heap_object_slots(hdr).to_vec(), heap_object_keys(hdr).to_vec()) };
                let children: Vec<JsValue> = slots
                    .into_iter()
                    .map(|slot| slot.to_js_with_ctx_depth(context, depth + 1))
                    .collect();
                Self::build_js_object(&keys, children, context)
            }
        }
    }
}

/// Compile-time, per-target layout guarantee for [`JitValue`]. Because the type is
/// `#[repr(C)]`, its field offsets/size/align are fixed on EVERY architecture, so
/// this assertion fires at compile time — including when M1d cross-compiles to
/// AArch64, where the runtime [`tests::jitvalue_layout_matches_codegen_offsets`]
/// check will not execute until the qemu harness lands. Near-zero cost, and it
/// keeps the offsets consumed by generated code from silently drifting.
const _: () = {
    assert!(core::mem::offset_of!(JitValue, tag) == JitValue::TAG_OFFSET);
    assert!(core::mem::offset_of!(JitValue, payload) == JitValue::PAYLOAD_OFFSET);
    assert!(core::mem::size_of::<JitValue>() == 16);
    assert!(core::mem::align_of::<JitValue>() == 8);
};

/// The codegen-facing, `#[repr(C)]` header of a boajit heap object (M4.1 object /
/// array value model). A [`JitValue`] with tag [`ValueTag::Object`] carries a
/// pointer to one of these in its `payload` (an `ObjHeader*` bit-cast to `u64`).
///
/// The GC is NON-MOVING (mark-sweep, M4.2), so once allocated a header's address is
/// stable for its lifetime and can be embedded directly in a [`JitValue`]. `slots`
/// points at a contiguous `[JitValue]` backing store of `cap` entries, of which
/// `len` are live; generated property/array-access code (M4.3+) loads `shape_id`,
/// `len`, and `slots` at the `*_OFFSET` byte offsets verified by `offset_of!`.
///
/// Only the `slots` entries are GC roots; the scalar header fields are not.
///
/// Layout (all targets, `#[repr(C)]`): `shape_id` @ 0, `gc_mark` @ 4, `len` @ 8,
/// `cap` @ 12, `slots` @ 16; size 24, align 8.
#[derive(Debug)]
#[repr(C)]
pub struct ObjHeader {
    /// Hidden-class / shape identity (cf. [`crate::jit::ic_guards::ShapeId`]); the
    /// shape-guard token machinery (M4.3) matches speculated shapes against this.
    pub shape_id: u32,
    /// Mark bit / colour reserved for the non-moving mark-sweep collector (M4.2).
    pub gc_mark: u32,
    /// Number of live entries in the backing store (array length / property count).
    pub len: u32,
    /// Allocated capacity of the backing store, in [`JitValue`] entries.
    pub cap: u32,
    /// Base pointer of the `[JitValue]` backing store (`*const JitValue` as `u64`).
    pub slots: u64,
}

impl ObjHeader {
    /// Byte offset of `shape_id` loaded by generated shape-guard code.
    pub const SHAPE_ID_OFFSET: usize = 0;
    /// Byte offset of `gc_mark`.
    pub const GC_MARK_OFFSET: usize = 4;
    /// Byte offset of `len` loaded by generated bounds/length code.
    pub const LEN_OFFSET: usize = 8;
    /// Byte offset of `cap`.
    pub const CAP_OFFSET: usize = 12;
    /// Byte offset of the `slots` base pointer loaded by generated element-access code.
    pub const SLOTS_OFFSET: usize = 16;
    /// Stride, in bytes, between consecutive [`JitValue`] entries in the backing
    /// store — what generated element-access code must scale the index by.
    pub const SLOT_STRIDE: usize = core::mem::size_of::<JitValue>();
}

/// Compile-time, per-target layout guarantee for [`ObjHeader`] (mirrors the
/// [`JitValue`] assertion above): because the type is `#[repr(C)]`, its field
/// offsets/size/align are fixed on EVERY architecture, so this fires at compile
/// time (including the AArch64 cross-build) and keeps the offsets consumed by
/// generated code from silently drifting.
const _: () = {
    assert!(core::mem::offset_of!(ObjHeader, shape_id) == ObjHeader::SHAPE_ID_OFFSET);
    assert!(core::mem::offset_of!(ObjHeader, gc_mark) == ObjHeader::GC_MARK_OFFSET);
    assert!(core::mem::offset_of!(ObjHeader, len) == ObjHeader::LEN_OFFSET);
    assert!(core::mem::offset_of!(ObjHeader, cap) == ObjHeader::CAP_OFFSET);
    assert!(core::mem::offset_of!(ObjHeader, slots) == ObjHeader::SLOTS_OFFSET);
    assert!(core::mem::size_of::<ObjHeader>() == 24);
    assert!(core::mem::align_of::<ObjHeader>() == 8);
    // The stride generated code assumes MUST equal the real JitValue size.
    assert!(ObjHeader::SLOT_STRIDE == 16);
};

/// Reserved shape_id for lexical scope environment records ([`ContextRecord`]).
pub const CONTEXT_SHAPE_ID: u32 = shape::CONTEXT_SHAPE_ID;

/// Reserved `shape_id` for dense JS arrays (no named properties).
pub const ARRAY_SHAPE_ID: u32 = shape::ARRAY_SHAPE_ID;

/// Reserved `shape_id` for empty plain JS objects `{}`.
pub const EMPTY_OBJECT_SHAPE_ID: u32 = shape::EMPTY_OBJECT_SHAPE_ID;

/// Reserved `shape_id` constants for all 9 ES2024 `TypedArray` buffer kinds.
pub const TYPED_ARRAY_MIN_SHAPE_ID: u32 = shape::TYPED_ARRAY_MIN_SHAPE_ID;
pub const TYPED_ARRAY_FLOAT32_SHAPE_ID: u32 = shape::TYPED_ARRAY_FLOAT32_SHAPE_ID;
pub const TYPED_ARRAY_FLOAT64_SHAPE_ID: u32 = shape::TYPED_ARRAY_FLOAT64_SHAPE_ID;
pub const TYPED_ARRAY_INT32_SHAPE_ID: u32 = shape::TYPED_ARRAY_INT32_SHAPE_ID;
pub const TYPED_ARRAY_UINT32_SHAPE_ID: u32 = shape::TYPED_ARRAY_UINT32_SHAPE_ID;
pub const TYPED_ARRAY_INT16_SHAPE_ID: u32 = shape::TYPED_ARRAY_INT16_SHAPE_ID;
pub const TYPED_ARRAY_UINT16_SHAPE_ID: u32 = shape::TYPED_ARRAY_UINT16_SHAPE_ID;
pub const TYPED_ARRAY_INT8_SHAPE_ID: u32 = shape::TYPED_ARRAY_INT8_SHAPE_ID;
pub const TYPED_ARRAY_UINT8_SHAPE_ID: u32 = shape::TYPED_ARRAY_UINT8_SHAPE_ID;
pub const TYPED_ARRAY_UINT8_CLAMPED_SHAPE_ID: u32 = shape::TYPED_ARRAY_UINT8_CLAMPED_SHAPE_ID;

/// Heap/nursery scope record representing a lexical environment frame and its parent chain.
#[derive(Debug)]
#[repr(C)]
pub struct ContextRecord {
    /// Codegen-facing header (shape_id == [`CONTEXT_SHAPE_ID`]). Must remain the first field (offset 0).
    pub header: ObjHeader,
    /// Parent lexical environment record in scope chain (NULL for global scope).
    pub parent_context: *mut ContextRecord,
    /// Number of `JitValue` slots allocated for local/captured variables in this frame.
    pub slot_count: u32,
    /// 32-bit padding ensuring 8-byte struct alignment.
    pub _pad: u32,
}

impl ContextRecord {
    /// Byte offset of `header`.
    pub const HEADER_OFFSET: usize = core::mem::offset_of!(Self, header);
    /// Byte offset of `parent_context`.
    pub const PARENT_CONTEXT_OFFSET: usize = core::mem::offset_of!(Self, parent_context);
    /// Byte offset of `slot_count`.
    pub const SLOT_COUNT_OFFSET: usize = core::mem::offset_of!(Self, slot_count);

    /// Creates a new `ContextRecord` initialized with `parent` and `slots`.
    /// Attempts nursery allocation via [`thread_eden_alloc_context`], falling back to heap allocation if nursery full.
    pub fn new(parent: *mut ContextRecord, slots: &[JitValue]) -> *mut ContextRecord {
        let count = slots.len().min(u32::MAX as usize);
        let ptr = if let Some(p) = thread_eden_alloc_context(parent, count) {
            p
        } else {
            alloc_context_record_heap(parent, count)
        };
        if count > 0 {
            // SAFETY: `ptr` was allocated inline as `[ContextRecord | JitValue[slot_count]]`.
            unsafe {
                let copy_len = ((*ptr).slot_count as usize).min(count);
                let slots_ptr =
                    ptr.byte_add(core::mem::size_of::<ContextRecord>()).cast::<JitValue>();
                core::ptr::copy_nonoverlapping(slots.as_ptr(), slots_ptr, copy_len);
            }
        }
        ptr
    }

    /// Reads slot value at lexical `depth` and slot `index` from a raw `ContextRecord` pointer.
    /// Returns [`JitValue::undefined()`] if out of bounds or if scope chain terminates early.
    ///
    /// # Safety
    /// `this` must be null or point to a live inline `ContextRecord` allocated by
    /// [`ContextRecord::new`], [`thread_eden_alloc_context`], or [`alloc_context_record_heap`]
    /// with provenance covering its trailing `slot_count` [`JitValue`] slots, and every non-null
    /// `parent_context` link along the chain must satisfy the same invariant.
    #[must_use]
    pub unsafe fn get_slot(this: *const Self, depth: u32, index: u32) -> JitValue {
        let mut current = this;
        for _ in 0..depth {
            if current.is_null() {
                return JitValue::undefined();
            }
            // SAFETY: Caller guarantees non-null links point to live inline `ContextRecord`s.
            current = unsafe { (*current).parent_context };
        }
        if current.is_null() {
            return JitValue::undefined();
        }
        // SAFETY: `current` carries full inline allocation provenance; `index < count` bounds read.
        unsafe {
            let slots_ptr =
                current.byte_add(core::mem::size_of::<ContextRecord>()).cast::<JitValue>();
            let count = (*current).slot_count;
            if index < count {
                *slots_ptr.add(index as usize)
            } else {
                JitValue::undefined()
            }
        }
    }

    /// Writes slot value at lexical `depth` and slot `index` on a raw `ContextRecord` pointer.
    ///
    /// # Safety
    /// `this` must be null or point to a live writable inline `ContextRecord` allocated by
    /// [`ContextRecord::new`], [`thread_eden_alloc_context`], or [`alloc_context_record_heap`]
    /// with provenance covering its trailing `slot_count` [`JitValue`] slots, and every non-null
    /// `parent_context` link along the chain must satisfy the same invariant.
    pub unsafe fn set_slot(this: *mut Self, depth: u32, index: u32, val: JitValue) {
        let mut current = this;
        for _ in 0..depth {
            if current.is_null() {
                return;
            }
            // SAFETY: Caller guarantees non-null links point to live inline `ContextRecord`s.
            current = unsafe { (*current).parent_context };
        }
        if current.is_null() {
            return;
        }
        // SAFETY: `current` carries full inline allocation provenance; `index < count` bounds write.
        unsafe {
            let slots_ptr =
                current.byte_add(core::mem::size_of::<ContextRecord>()).cast::<JitValue>();
            let count = (*current).slot_count;
            if index < count {
                *slots_ptr.add(index as usize) = val;
            }
        }
    }
}

const _: () = {
    assert!(core::mem::offset_of!(ContextRecord, header) == ContextRecord::HEADER_OFFSET);
    assert!(
        core::mem::offset_of!(ContextRecord, parent_context)
            == ContextRecord::PARENT_CONTEXT_OFFSET
    );
    assert!(core::mem::offset_of!(ContextRecord, slot_count) == ContextRecord::SLOT_COUNT_OFFSET);
    assert!(core::mem::size_of::<ContextRecord>() == 40);
    assert!(core::mem::align_of::<ContextRecord>() == 8);
};

mod heap;
mod norm;
#[cfg(test)]
use heap::resolve_live_heap_ptr_mut;
pub use heap::*;
use heap::{heap_object_keys, heap_object_kind, MAX_MARSHAL_DEPTH, MAX_MARSHAL_ELEMS};
pub(crate) use heap::{
    heap_object_slots, is_valid_live_heap_ptr, resolve_live_heap_ptr,
    try_alloc_typed_array_object_with_header, try_heap_object_raw_bytes,
    write_heap_object_raw_bytes, GcPinGuard,
};
pub use norm::*;

#[cfg(test)]
mod tests;
