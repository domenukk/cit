//! Fast single-downcast `TypedArray` inspection and fallback byte-copy helpers for [`super`].

use boa_engine::object::builtins::{
    JsArrayBuffer, JsFloat32Array, JsFloat64Array, JsInt16Array, JsInt32Array, JsInt8Array,
    JsTypedArray, JsUint16Array, JsUint32Array, JsUint8Array, JsUint8ClampedArray,
};
use boa_engine::property::PropertyKey;
use boa_engine::{js_string, Context, JsObject};

use super::{CopyBackKind, PreparedArg, MAX_FAST_ARRAY_ELEMS};
use crate::jit::ir_lower::FnEntryParamSpec;
use crate::value::TypedArrayKind;

pub(super) fn inspect_typed_array(
    obj: &JsObject,
    may_mutate: bool,
    context: &mut Context,
) -> Option<(FnEntryParamSpec, JsObject, PreparedArg)> {
    use boa_engine::builtins::typed_array::{TypedArray as RawBoaTa, TypedArrayKind as BoaTaKind};
    let (kind, raw_byte_off) = {
        let ta_ref = obj.downcast_ref::<RawBoaTa>()?;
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
    let ctors = context.intrinsics().constructors();
    let expected_proto = match kind {
        TypedArrayKind::Int8 => ctors.typed_int8_array().prototype(),
        TypedArrayKind::Uint8 => ctors.typed_uint8_array().prototype(),
        TypedArrayKind::Uint8Clamped => ctors.typed_uint8clamped_array().prototype(),
        TypedArrayKind::Int16 => ctors.typed_int16_array().prototype(),
        TypedArrayKind::Uint16 => ctors.typed_uint16_array().prototype(),
        TypedArrayKind::Int32 => ctors.typed_int32_array().prototype(),
        TypedArrayKind::Uint32 => ctors.typed_uint32_array().prototype(),
        TypedArrayKind::Float32 => ctors.typed_float32_array().prototype(),
        TypedArrayKind::Float64 => ctors.typed_float64_array().prototype(),
    };
    let ta_base_proto = ctors.typed_array().prototype();
    let obj_proto = ctors.object().prototype();
    let len_key = PropertyKey::from(js_string!("length"));
    if obj.prototype().as_ref() != Some(&expected_proto)
        || expected_proto.prototype().as_ref() != Some(&ta_base_proto)
        || ta_base_proto.prototype().as_ref() != Some(&obj_proto)
        || obj.borrow().properties().contains_key(&len_key)
        || expected_proto.borrow().properties().contains_key(&len_key)
    {
        return None;
    }
    let ta = JsTypedArray::from_object(obj.clone()).ok()?;
    let backing_buf = ta.buffer(context).ok()?.as_object()?.clone();
    let array_buffer = JsArrayBuffer::from_object(backing_buf.clone()).ok();
    let (len, byte_off, byte_len) = if let Some(ref ab) = array_buffer {
        let buf_len = ab.data()?.len();
        let computed_bl = obj.downcast_ref::<RawBoaTa>()?.byte_length(buf_len);
        if computed_bl > 0 {
            let bl = usize::try_from(computed_bl).ok()?;
            let bo = usize::try_from(raw_byte_off).ok()?;
            let elem_sz = usize::from(kind.elem_size_u8());
            (bl / elem_sz, bo, bl)
        } else {
            let l = ta.length(context).ok()?;
            let bo = ta.byte_offset(context).ok()?;
            let bl = ta.byte_length(context).ok()?;
            (l, bo, bl)
        }
    } else {
        let l = ta.length(context).ok()?;
        let bo = ta.byte_offset(context).ok()?;
        let bl = ta.byte_length(context).ok()?;
        (l, bo, bl)
    };
    if len > MAX_FAST_ARRAY_ELEMS {
        return None;
    }
    let arg = PreparedArg::TypedArray {
        js_obj: obj.clone(),
        backing_buf: backing_buf.clone(),
        array_buffer,
        kind,
        len,
        byte_off,
        byte_len,
        may_mutate,
    };
    Some((FnEntryParamSpec::TypedArray(kind), backing_buf, arg))
}

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
pub(super) struct TypedArrayCopySpec<'a> {
    pub(super) js_obj: &'a JsObject,
    pub(super) backing_buf: &'a JsObject,
    pub(super) kind: TypedArrayKind,
    pub(super) len: usize,
    pub(super) byte_off: usize,
    pub(super) byte_len: usize,
    pub(super) may_mutate: bool,
}

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
fn copy_typed_array_via_iter(
    js_obj: &JsObject,
    kind: TypedArrayKind,
    len: usize,
    dst_bytes: &mut [u8],
    context: &mut Context,
) -> bool {
    match kind {
        TypedArrayKind::Int8 => {
            let Ok(arr) = JsInt8Array::from_object(js_obj.clone()) else { return false };
            for (i, v) in arr.iter(context).take(len).enumerate() {
                dst_bytes[i] = v as u8;
            }
        }
        TypedArrayKind::Uint8 => {
            let Ok(arr) = JsUint8Array::from_object(js_obj.clone()) else { return false };
            for (i, v) in arr.iter(context).take(len).enumerate() {
                dst_bytes[i] = v;
            }
        }
        TypedArrayKind::Uint8Clamped => {
            let Ok(arr) = JsUint8ClampedArray::from_object(js_obj.clone()) else { return false };
            for (i, v) in arr.iter(context).take(len).enumerate() {
                dst_bytes[i] = v;
            }
        }
        TypedArrayKind::Int16 => {
            let Ok(arr) = JsInt16Array::from_object(js_obj.clone()) else { return false };
            for (i, v) in arr.iter(context).take(len).enumerate() {
                dst_bytes[i * 2..i * 2 + 2].copy_from_slice(&v.to_le_bytes());
            }
        }
        TypedArrayKind::Uint16 => {
            let Ok(arr) = JsUint16Array::from_object(js_obj.clone()) else { return false };
            for (i, v) in arr.iter(context).take(len).enumerate() {
                dst_bytes[i * 2..i * 2 + 2].copy_from_slice(&v.to_le_bytes());
            }
        }
        TypedArrayKind::Int32 => {
            let Ok(arr) = JsInt32Array::from_object(js_obj.clone()) else { return false };
            for (i, v) in arr.iter(context).take(len).enumerate() {
                dst_bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        TypedArrayKind::Uint32 => {
            let Ok(arr) = JsUint32Array::from_object(js_obj.clone()) else { return false };
            for (i, v) in arr.iter(context).take(len).enumerate() {
                dst_bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        TypedArrayKind::Float32 => {
            let Ok(arr) = JsFloat32Array::from_object(js_obj.clone()) else { return false };
            for (i, v) in arr.iter(context).take(len).enumerate() {
                dst_bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        TypedArrayKind::Float64 => {
            let Ok(arr) = JsFloat64Array::from_object(js_obj.clone()) else { return false };
            for (i, v) in arr.iter(context).take(len).enumerate() {
                dst_bytes[i * 8..i * 8 + 8].copy_from_slice(&v.to_le_bytes());
            }
        }
    }
    true
}

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_family = "wasm"
))]
pub(super) fn alloc_and_copy_typed_array(
    spec: &TypedArrayCopySpec<'_>,
    context: &mut Context,
) -> Option<(u64, Option<CopyBackKind>)> {
    let (jv, hdr) = crate::value::try_alloc_typed_array_object_with_header(spec.kind, spec.len)?;
    // SAFETY: `hdr` was freshly allocated by `try_alloc_typed_array_object_with_header`.
    let ok = unsafe {
        crate::value::write_heap_object_raw_bytes(hdr, |dst_bytes| {
            let fast_copied =
                cfg!(target_endian = "little") && spec.byte_len == dst_bytes.len() && {
                    if let Ok(ab) = JsArrayBuffer::from_object(spec.backing_buf.clone()) {
                        if let Some(src_data) = ab.data() {
                            if let Some(slice) = spec
                                .byte_off
                                .checked_add(spec.byte_len)
                                .and_then(|end| src_data.get(spec.byte_off..end))
                            {
                                dst_bytes.copy_from_slice(slice);
                                true
                            } else {
                                false
                            }
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                };
            if fast_copied {
                true
            } else {
                copy_typed_array_via_iter(spec.js_obj, spec.kind, spec.len, dst_bytes, context)
            }
        })
    };
    if !ok {
        return None;
    }
    let cb = spec.may_mutate.then(|| CopyBackKind::TypedArray {
        js_obj: spec.js_obj.clone(),
        jit_hdr_addr: jv.payload as usize,
        kind: spec.kind,
    });
    Some((jv.payload, cb))
}
