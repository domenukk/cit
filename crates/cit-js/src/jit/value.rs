//! IEEE 754 NaN-Boxing Tagged JS Value Representation
//!
//! Provides zero-cost tagged value representation for JS floats, 32-bit integers (Smi),
//! booleans, null, undefined, and CPT pointer handles inside 64-bit Cranelift registers.

use crate::sandbox::CodePointerHandle;

/// Quiet NaN tag prefix in IEEE 754 double precision (Bits 63..48 = 0x7FF8)
pub const QNAN_TAG_PREFIX: u64 = 0x7FF8_0000_0000_0000;

pub const TAG_INT32: u64 = QNAN_TAG_PREFIX | 0x0001_0000_0000;
pub const TAG_BOOL: u64 = QNAN_TAG_PREFIX | 0x0002_0000_0000;
pub const TAG_NULL: u64 = QNAN_TAG_PREFIX | 0x0003_0000_0000;
pub const TAG_UNDEFINED: u64 = QNAN_TAG_PREFIX | 0x0004_0000_0000;
pub const TAG_OBJECT_CPT: u64 = QNAN_TAG_PREFIX | 0x0005_0000_0000;

pub const TAG_MASK: u64 = 0xFFFF_FFFF_0000_0000;
pub const PAYLOAD_MASK: u64 = 0x0000_0000_FFFF_FFFF;

/// A 64-bit NaN-boxed JavaScript Value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct JsValue(pub u64);

impl JsValue {
    /// Encodes a 64-bit double precision float into a `JsValue`.
    #[must_use]
    pub fn from_f64(val: f64) -> Self {
        if val.is_nan() {
            Self(QNAN_TAG_PREFIX | 0x0000_0000_0000_0001)
        } else {
            Self(val.to_bits())
        }
    }

    /// Encodes a signed 32-bit integer into a NaN-boxed `JsValue`.
    #[must_use]
    pub fn from_i32(val: i32) -> Self {
        // Reinterpret the two's-complement bit pattern of `val` as u32, then
        // zero-extend to u64. `from_ne_bytes(to_ne_bytes())` is bit-identical to
        // the historical `val as u32` reinterpret but carries no sign-loss lint.
        let payload = u64::from(u32::from_ne_bytes(val.to_ne_bytes()));
        Self(TAG_INT32 | payload)
    }

    /// Encodes a boolean into a NaN-boxed `JsValue`.
    #[must_use]
    pub fn from_bool(val: bool) -> Self {
        Self(TAG_BOOL | u64::from(val))
    }

    /// Creates a JS `null` NaN-boxed `JsValue`.
    #[must_use]
    pub fn null() -> Self {
        Self(TAG_NULL)
    }

    /// Creates a JS `undefined` NaN-boxed `JsValue`.
    #[must_use]
    pub fn undefined() -> Self {
        Self(TAG_UNDEFINED)
    }

    /// Encodes a Code Pointer Table (CPT) handle into a NaN-boxed `JsValue`.
    #[must_use]
    pub fn from_cpt_handle(handle: CodePointerHandle) -> Self {
        Self(TAG_OBJECT_CPT | u64::from(handle.0))
    }

    #[must_use]
    pub fn is_f64(&self) -> bool {
        const ABS_BITS_MASK: u64 = 0x7FFF_FFFF_FFFF_FFFF;
        const POS_INF_BITS: u64 = f64::INFINITY.to_bits();
        let unflagged = self.0 & ABS_BITS_MASK;
        unflagged <= POS_INF_BITS || (self.0 & TAG_MASK) == QNAN_TAG_PREFIX
    }

    #[must_use]
    pub fn is_i32(&self) -> bool {
        (self.0 & TAG_MASK) == TAG_INT32
    }

    #[must_use]
    pub fn is_bool(&self) -> bool {
        (self.0 & TAG_MASK) == TAG_BOOL
    }

    #[must_use]
    pub fn is_null(&self) -> bool {
        self.0 == TAG_NULL
    }

    #[must_use]
    pub fn is_undefined(&self) -> bool {
        self.0 == TAG_UNDEFINED
    }

    #[must_use]
    pub fn is_cpt_handle(&self) -> bool {
        (self.0 & TAG_MASK) == TAG_OBJECT_CPT
    }

    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        if self.is_f64() {
            Some(f64::from_bits(self.0))
        } else {
            None
        }
    }

    #[must_use]
    pub fn as_i32(&self) -> Option<i32> {
        if self.is_i32() {
            let [b0, b1, b2, b3, ..] = (self.0 & PAYLOAD_MASK).to_le_bytes();
            Some(i32::from_le_bytes([b0, b1, b2, b3]))
        } else {
            None
        }
    }

    #[must_use]
    pub fn as_bool(&self) -> Option<bool> {
        if self.is_bool() {
            Some((self.0 & 1) != 0)
        } else {
            None
        }
    }

    #[must_use]
    pub fn as_cpt_handle(&self) -> Option<CodePointerHandle> {
        if self.is_cpt_handle() {
            let [b0, b1, b2, b3, ..] = (self.0 & PAYLOAD_MASK).to_le_bytes();
            Some(CodePointerHandle(u32::from_le_bytes([b0, b1, b2, b3])))
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_nan_boxing_roundtrips() {
        let f_val = JsValue::from_f64(3.5);
        assert!(f_val.is_f64());
        assert_eq!(f_val.as_f64(), Some(3.5));

        let i_val = JsValue::from_i32(-42);
        assert!(i_val.is_i32());
        assert_eq!(i_val.as_i32(), Some(-42));

        let b_val = JsValue::from_bool(true);
        assert!(b_val.is_bool());
        assert_eq!(b_val.as_bool(), Some(true));

        let null_val = JsValue::null();
        assert!(null_val.is_null());

        let undef_val = JsValue::undefined();
        assert!(undef_val.is_undefined());

        let cpt_val = JsValue::from_cpt_handle(CodePointerHandle(7));
        assert!(cpt_val.is_cpt_handle());
        assert_eq!(cpt_val.as_cpt_handle(), Some(CodePointerHandle(7)));
    }

    #[test]
    fn test_negative_nan_canonicalization() {
        let neg_nan = JsValue::from_f64(-f64::NAN);
        assert!(neg_nan.is_f64());
        assert!(neg_nan.as_f64().is_some_and(|f| f.is_nan()));

        let pos_nan = JsValue::from_f64(f64::NAN);
        assert!(pos_nan.is_f64());
        assert!(pos_nan.as_f64().is_some_and(|f| f.is_nan()));
    }
}
