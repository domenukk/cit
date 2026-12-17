//! Idiomatic, zero-lifetime Rust/Lua conversion traits ([`IntoLua`], [`FromLua`],
//! [`IntoLuaMulti`], [`FromLuaMulti`], and [`LuaMultiValue`]).

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};

use super::table::{lua_type_error, LuaBytes, LuaError, LuaTable};
use super::{LuaTableRef, LuaUserData, LuaValue};
use crate::jit::mutator_jit::JitMutatorError;

/// Convert a single Rust value into a [`LuaValue`].
pub trait IntoLua {
    /// Perform the conversion into [`LuaValue`].
    fn into_lua(self) -> Result<LuaValue, LuaError>;
}

/// Convert a single [`LuaValue`] into a typed Rust value.
pub trait FromLua: Sized {
    /// Perform the conversion from [`LuaValue`].
    fn from_lua(value: LuaValue) -> Result<Self, LuaError>;
}

/// Convert zero, one, or multiple Rust values into a Lua argument or return list.
///
/// Implemented for `()` (0 values), every single [`IntoLua`] type (1 value, no tuple wrapper
/// needed), tuples `(A,)` through 8-tuples (preserving embedded `nil`s), and [`LuaMultiValue`].
pub trait IntoLuaMulti {
    /// Convert `self` into an ordered list of [`LuaValue`]s.
    fn into_lua_multi(self) -> Result<Vec<LuaValue>, LuaError>;
}

/// Extract zero, one, or multiple typed Rust values from a Lua return or argument list.
///
/// Missing trailing elements automatically convert from [`LuaValue::Nil`], matching ISO Lua 5.4
/// multiple-assignment and parameter-passing rules.
pub trait FromLuaMulti: Sized {
    /// Convert a slice of [`LuaValue`]s into `Self`.
    fn from_lua_multi(values: &[LuaValue]) -> Result<Self, LuaError>;
}

/// Dynamically sized Lua argument or return-value list preserving embedded and trailing `nil`s.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct LuaMultiValue(pub Vec<LuaValue>);

impl LuaMultiValue {
    /// Create an empty multi-value list.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self(Vec::new())
    }

    /// Number of values in this list (including `nil` slots).
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Return `true` when no values are present.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Borrow the underlying [`LuaValue`] slice.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[LuaValue] {
        self.0.as_slice()
    }

    /// Consume `self` into the underlying `Vec<LuaValue>`.
    #[inline]
    #[must_use]
    pub fn into_vec(self) -> Vec<LuaValue> {
        self.0
    }

    /// Convert the value at 0-based position `index` (treating out-of-bounds as `nil`).
    pub fn get<T: FromLua>(&self, index: usize) -> Result<T, LuaError> {
        let val = self.0.get(index).cloned().unwrap_or(LuaValue::Nil);
        T::from_lua(val)
    }

    /// Iterate over borrowed [`LuaValue`]s.
    pub fn iter(&self) -> core::slice::Iter<'_, LuaValue> {
        self.0.iter()
    }
}

impl From<Vec<LuaValue>> for LuaMultiValue {
    #[inline]
    fn from(values: Vec<LuaValue>) -> Self {
        Self(values)
    }
}

impl FromIterator<LuaValue> for LuaMultiValue {
    fn from_iter<T: IntoIterator<Item = LuaValue>>(iter: T) -> Self {
        Self(iter.into_iter().collect())
    }
}

impl IntoIterator for LuaMultiValue {
    type Item = LuaValue;
    type IntoIter = std::vec::IntoIter<LuaValue>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}

impl IntoLua for LuaValue {
    #[inline]
    fn into_lua(self) -> Result<LuaValue, LuaError> {
        Ok(self)
    }
}

impl IntoLua for &LuaValue {
    #[inline]
    fn into_lua(self) -> Result<LuaValue, LuaError> {
        Ok(self.clone())
    }
}

impl FromLua for LuaValue {
    #[inline]
    fn from_lua(value: LuaValue) -> Result<Self, LuaError> {
        Ok(value)
    }
}

impl IntoLua for bool {
    #[inline]
    fn into_lua(self) -> Result<LuaValue, LuaError> {
        Ok(LuaValue::Bool(self))
    }
}

impl FromLua for bool {
    #[inline]
    fn from_lua(value: LuaValue) -> Result<Self, LuaError> {
        match value {
            LuaValue::Bool(b) => Ok(b),
            other => Err(lua_type_error("boolean", other.type_name())),
        }
    }
}

macro_rules! impl_widen_int {
    ($($ty:ty),* $(,)?) => {
        $(
            impl IntoLua for $ty {
                #[inline]
                fn into_lua(self) -> Result<LuaValue, LuaError> {
                    Ok(LuaValue::Int(i64::from(self)))
                }
            }

            impl FromLua for $ty {
                fn from_lua(value: LuaValue) -> Result<Self, LuaError> {
                    let Some(i) = value.as_i64() else {
                        return Err(lua_type_error(stringify!($ty), value.type_name()));
                    };
                    Self::try_from(i).map_err(|_| {
                        JitMutatorError::RuntimeError(format!(
                            "integer {i} out of range for {}",
                            stringify!($ty)
                        ))
                    })
                }
            }
        )*
    };
}

impl_widen_int!(i8, i16, i32, i64, u8, u16, u32);

macro_rules! impl_checked_int {
    ($($ty:ty),* $(,)?) => {
        $(
            impl IntoLua for $ty {
                #[inline]
                fn into_lua(self) -> Result<LuaValue, LuaError> {
                    let i = i64::try_from(self).map_err(|_| {
                        JitMutatorError::RuntimeError(format!(
                            "integer {self} exceeds Lua 5.4 signed 64-bit integer range (i64::MAX)"
                        ))
                    })?;
                    Ok(LuaValue::Int(i))
                }
            }

            impl FromLua for $ty {
                fn from_lua(value: LuaValue) -> Result<Self, LuaError> {
                    let Some(i) = value.as_i64() else {
                        return Err(lua_type_error(stringify!($ty), value.type_name()));
                    };
                    Self::try_from(i).map_err(|_| {
                        JitMutatorError::RuntimeError(format!(
                            "integer {i} out of range for {}",
                            stringify!($ty)
                        ))
                    })
                }
            }
        )*
    };
}

impl_checked_int!(isize, u64, usize);

impl IntoLua for f64 {
    #[inline]
    fn into_lua(self) -> Result<LuaValue, LuaError> {
        Ok(LuaValue::Float(self))
    }
}

impl FromLua for f64 {
    #[inline]
    fn from_lua(value: LuaValue) -> Result<Self, LuaError> {
        value.as_f64().ok_or_else(|| lua_type_error("number", value.type_name()))
    }
}

impl IntoLua for f32 {
    #[inline]
    fn into_lua(self) -> Result<LuaValue, LuaError> {
        Ok(LuaValue::Float(f64::from(self)))
    }
}

impl FromLua for f32 {
    #[inline]
    fn from_lua(value: LuaValue) -> Result<Self, LuaError> {
        value.as_f64().map(|f| f as f32).ok_or_else(|| lua_type_error("number", value.type_name()))
    }
}

impl IntoLua for String {
    #[inline]
    fn into_lua(self) -> Result<LuaValue, LuaError> {
        Ok(LuaValue::Bytes(self.into_bytes()))
    }
}

impl IntoLua for &str {
    #[inline]
    fn into_lua(self) -> Result<LuaValue, LuaError> {
        Ok(LuaValue::Bytes(self.as_bytes().to_vec()))
    }
}

impl IntoLua for Cow<'_, str> {
    #[inline]
    fn into_lua(self) -> Result<LuaValue, LuaError> {
        Ok(LuaValue::Bytes(self.into_owned().into_bytes()))
    }
}

impl FromLua for String {
    fn from_lua(value: LuaValue) -> Result<Self, LuaError> {
        match value {
            LuaValue::Bytes(bytes) => String::from_utf8(bytes).map_err(|err| {
                JitMutatorError::RuntimeError(format!(
                    "type error: Lua string is not valid UTF-8 ({err}); use LuaBytes for binary data"
                ))
            }),
            other => Err(lua_type_error("string", other.type_name())),
        }
    }
}

impl IntoLua for LuaBytes {
    #[inline]
    fn into_lua(self) -> Result<LuaValue, LuaError> {
        Ok(LuaValue::Bytes(self.0))
    }
}

impl IntoLua for &[u8] {
    #[inline]
    fn into_lua(self) -> Result<LuaValue, LuaError> {
        Ok(LuaValue::Bytes(self.to_vec()))
    }
}

impl FromLua for LuaBytes {
    #[inline]
    fn from_lua(value: LuaValue) -> Result<Self, LuaError> {
        match value {
            LuaValue::Bytes(bytes) => Ok(Self(bytes)),
            other => Err(lua_type_error("string", other.type_name())),
        }
    }
}

impl IntoLua for LuaTable {
    #[inline]
    fn into_lua(self) -> Result<LuaValue, LuaError> {
        Ok(self.into_value())
    }
}

impl IntoLua for &LuaTable {
    #[inline]
    fn into_lua(self) -> Result<LuaValue, LuaError> {
        Ok(self.clone().into_value())
    }
}

impl FromLua for LuaTable {
    #[inline]
    fn from_lua(value: LuaValue) -> Result<Self, LuaError> {
        let tname = value.type_name();
        value.into_table().ok_or_else(|| lua_type_error("table", tname))
    }
}

impl IntoLua for LuaUserData {
    #[inline]
    fn into_lua(self) -> Result<LuaValue, LuaError> {
        Ok(LuaValue::UserData(self))
    }
}

impl IntoLua for &LuaUserData {
    #[inline]
    fn into_lua(self) -> Result<LuaValue, LuaError> {
        Ok(LuaValue::UserData(self.clone()))
    }
}

impl FromLua for LuaUserData {
    #[inline]
    fn from_lua(value: LuaValue) -> Result<Self, LuaError> {
        match value {
            LuaValue::UserData(ud) => Ok(ud),
            other => Err(lua_type_error("userdata", other.type_name())),
        }
    }
}

impl IntoLua for LuaTableRef {
    #[inline]
    fn into_lua(self) -> Result<LuaValue, LuaError> {
        Ok(LuaValue::TableRef(self))
    }
}

impl IntoLua for &LuaTableRef {
    #[inline]
    fn into_lua(self) -> Result<LuaValue, LuaError> {
        Ok(LuaValue::TableRef(*self))
    }
}

impl FromLua for LuaTableRef {
    #[inline]
    fn from_lua(value: LuaValue) -> Result<Self, LuaError> {
        match value {
            LuaValue::TableRef(tr) => Ok(tr),
            other => Err(lua_type_error("table", other.type_name())),
        }
    }
}

impl<T: IntoLua> IntoLua for Option<T> {
    #[inline]
    fn into_lua(self) -> Result<LuaValue, LuaError> {
        match self {
            Some(v) => v.into_lua(),
            None => Ok(LuaValue::Nil),
        }
    }
}

impl<T: FromLua> FromLua for Option<T> {
    #[inline]
    fn from_lua(value: LuaValue) -> Result<Self, LuaError> {
        if value.is_nil() {
            Ok(None)
        } else {
            T::from_lua(value).map(Some)
        }
    }
}

impl<T: IntoLua> IntoLua for Vec<T> {
    fn into_lua(self) -> Result<LuaValue, LuaError> {
        LuaTable::from_array(self).map(LuaTable::into_value)
    }
}

impl<T: FromLua> FromLua for Vec<T> {
    fn from_lua(value: LuaValue) -> Result<Self, LuaError> {
        LuaTable::from_lua(value)?.sequence_values()
    }
}

impl<T: IntoLua, const N: usize> IntoLua for [T; N] {
    fn into_lua(self) -> Result<LuaValue, LuaError> {
        LuaTable::from_array(self).map(LuaTable::into_value)
    }
}

impl<T: FromLua, const N: usize> FromLua for [T; N] {
    fn from_lua(value: LuaValue) -> Result<Self, LuaError> {
        let vec = Vec::<T>::from_lua(value)?;
        let actual = vec.len();
        vec.try_into().map_err(|_| {
            JitMutatorError::RuntimeError(format!(
                "type error: expected Lua sequence of length {N}, got length {actual}"
            ))
        })
    }
}

impl<K: IntoLua, V: IntoLua> IntoLua for BTreeMap<K, V> {
    fn into_lua(self) -> Result<LuaValue, LuaError> {
        LuaTable::from_map(self).map(LuaTable::into_value)
    }
}

impl<K: FromLua + Ord, V: FromLua> FromLua for BTreeMap<K, V> {
    fn from_lua(value: LuaValue) -> Result<Self, LuaError> {
        let tbl = LuaTable::from_lua(value)?;
        let mut out = Self::new();
        for (k, v) in tbl.pairs() {
            out.insert(K::from_lua(k)?, V::from_lua(v.clone())?);
        }
        Ok(out)
    }
}

impl<K: IntoLua, V: IntoLua> IntoLua for HashMap<K, V> {
    fn into_lua(self) -> Result<LuaValue, LuaError> {
        LuaTable::from_map(self).map(LuaTable::into_value)
    }
}

impl<K, V, S> FromLua for HashMap<K, V, S>
where
    K: FromLua + Eq + core::hash::Hash,
    V: FromLua,
    S: core::hash::BuildHasher + Default,
{
    fn from_lua(value: LuaValue) -> Result<Self, LuaError> {
        let tbl = LuaTable::from_lua(value)?;
        let mut out = Self::default();
        for (k, v) in tbl.pairs() {
            out.insert(K::from_lua(k)?, V::from_lua(v.clone())?);
        }
        Ok(out)
    }
}

impl IntoLuaMulti for () {
    #[inline]
    fn into_lua_multi(self) -> Result<Vec<LuaValue>, LuaError> {
        Ok(Vec::new())
    }
}

impl FromLuaMulti for () {
    #[inline]
    fn from_lua_multi(_values: &[LuaValue]) -> Result<Self, LuaError> {
        Ok(())
    }
}

impl IntoLuaMulti for LuaMultiValue {
    #[inline]
    fn into_lua_multi(self) -> Result<Vec<LuaValue>, LuaError> {
        Ok(self.0)
    }
}

impl FromLuaMulti for LuaMultiValue {
    #[inline]
    fn from_lua_multi(values: &[LuaValue]) -> Result<Self, LuaError> {
        Ok(Self(values.to_vec()))
    }
}

macro_rules! impl_single_multi_both {
    ($($ty:ty),* $(,)?) => {
        $(
            impl IntoLuaMulti for $ty {
                #[inline]
                fn into_lua_multi(self) -> Result<Vec<LuaValue>, LuaError> {
                    Ok(vec![self.into_lua()?])
                }
            }

            impl FromLuaMulti for $ty {
                #[inline]
                fn from_lua_multi(values: &[LuaValue]) -> Result<Self, LuaError> {
                    let first = values.first().cloned().unwrap_or(LuaValue::Nil);
                    Self::from_lua(first)
                }
            }
        )*
    };
}

impl_single_multi_both!(
    LuaValue,
    bool,
    i8,
    i16,
    i32,
    i64,
    isize,
    u8,
    u16,
    u32,
    u64,
    usize,
    f32,
    f64,
    String,
    LuaBytes,
    LuaTable,
    LuaUserData,
    LuaTableRef,
);

impl IntoLuaMulti for &LuaUserData {
    #[inline]
    fn into_lua_multi(self) -> Result<Vec<LuaValue>, LuaError> {
        Ok(vec![self.into_lua()?])
    }
}

impl IntoLuaMulti for &LuaTableRef {
    #[inline]
    fn into_lua_multi(self) -> Result<Vec<LuaValue>, LuaError> {
        Ok(vec![self.into_lua()?])
    }
}

impl IntoLuaMulti for &LuaValue {
    #[inline]
    fn into_lua_multi(self) -> Result<Vec<LuaValue>, LuaError> {
        Ok(vec![self.clone()])
    }
}

impl IntoLuaMulti for &str {
    #[inline]
    fn into_lua_multi(self) -> Result<Vec<LuaValue>, LuaError> {
        Ok(vec![self.into_lua()?])
    }
}

impl IntoLuaMulti for Cow<'_, str> {
    #[inline]
    fn into_lua_multi(self) -> Result<Vec<LuaValue>, LuaError> {
        Ok(vec![self.into_lua()?])
    }
}

impl IntoLuaMulti for &[u8] {
    #[inline]
    fn into_lua_multi(self) -> Result<Vec<LuaValue>, LuaError> {
        Ok(vec![self.into_lua()?])
    }
}

impl IntoLuaMulti for &LuaTable {
    #[inline]
    fn into_lua_multi(self) -> Result<Vec<LuaValue>, LuaError> {
        Ok(vec![self.into_lua()?])
    }
}

impl<T: IntoLua> IntoLuaMulti for Option<T> {
    #[inline]
    fn into_lua_multi(self) -> Result<Vec<LuaValue>, LuaError> {
        Ok(vec![self.into_lua()?])
    }
}

impl<T: FromLua> FromLuaMulti for Option<T> {
    #[inline]
    fn from_lua_multi(values: &[LuaValue]) -> Result<Self, LuaError> {
        Self::from_lua(values.first().cloned().unwrap_or(LuaValue::Nil))
    }
}

impl<T: IntoLua> IntoLuaMulti for Vec<T> {
    #[inline]
    fn into_lua_multi(self) -> Result<Vec<LuaValue>, LuaError> {
        Ok(vec![self.into_lua()?])
    }
}

impl<T: FromLua> FromLuaMulti for Vec<T> {
    #[inline]
    fn from_lua_multi(values: &[LuaValue]) -> Result<Self, LuaError> {
        Self::from_lua(values.first().cloned().unwrap_or(LuaValue::Nil))
    }
}

impl<T: IntoLua, const N: usize> IntoLuaMulti for [T; N] {
    #[inline]
    fn into_lua_multi(self) -> Result<Vec<LuaValue>, LuaError> {
        Ok(vec![self.into_lua()?])
    }
}

impl<T: FromLua, const N: usize> FromLuaMulti for [T; N] {
    #[inline]
    fn from_lua_multi(values: &[LuaValue]) -> Result<Self, LuaError> {
        Self::from_lua(values.first().cloned().unwrap_or(LuaValue::Nil))
    }
}

impl<K: IntoLua, V: IntoLua> IntoLuaMulti for BTreeMap<K, V> {
    #[inline]
    fn into_lua_multi(self) -> Result<Vec<LuaValue>, LuaError> {
        Ok(vec![self.into_lua()?])
    }
}

impl<K: FromLua + Ord, V: FromLua> FromLuaMulti for BTreeMap<K, V> {
    #[inline]
    fn from_lua_multi(values: &[LuaValue]) -> Result<Self, LuaError> {
        Self::from_lua(values.first().cloned().unwrap_or(LuaValue::Nil))
    }
}

impl<K: IntoLua, V: IntoLua> IntoLuaMulti for HashMap<K, V> {
    #[inline]
    fn into_lua_multi(self) -> Result<Vec<LuaValue>, LuaError> {
        Ok(vec![self.into_lua()?])
    }
}

impl<K, V, S> FromLuaMulti for HashMap<K, V, S>
where
    K: FromLua + Eq + core::hash::Hash,
    V: FromLua,
    S: core::hash::BuildHasher + Default,
{
    #[inline]
    fn from_lua_multi(values: &[LuaValue]) -> Result<Self, LuaError> {
        Self::from_lua(values.first().cloned().unwrap_or(LuaValue::Nil))
    }
}

macro_rules! impl_tuple_multi {
    ($len:expr; $(($idx:tt, $name:ident)),+ $(,)?) => {
        impl<$($name: IntoLua),+> IntoLuaMulti for ($($name,)+) {
            #[inline]
            fn into_lua_multi(self) -> Result<Vec<LuaValue>, LuaError> {
                let mut out = Vec::with_capacity($len);
                $( out.push(self.$idx.into_lua()?); )+
                Ok(out)
            }
        }

        impl<$($name: FromLua),+> FromLuaMulti for ($($name,)+) {
            #[inline]
            fn from_lua_multi(values: &[LuaValue]) -> Result<Self, LuaError> {
                Ok(($(
                    $name::from_lua(values.get($idx).cloned().unwrap_or(LuaValue::Nil))?,
                )+))
            }
        }
    };
}

impl_tuple_multi!(1; (0, A));
impl_tuple_multi!(2; (0, A), (1, B));
impl_tuple_multi!(3; (0, A), (1, B), (2, C));
impl_tuple_multi!(4; (0, A), (1, B), (2, C), (3, D));
impl_tuple_multi!(5; (0, A), (1, B), (2, C), (3, D), (4, E));
impl_tuple_multi!(6; (0, A), (1, B), (2, C), (3, D), (4, E), (5, F));
impl_tuple_multi!(7; (0, A), (1, B), (2, C), (3, D), (4, E), (5, F), (6, G));
impl_tuple_multi!(8; (0, A), (1, B), (2, C), (3, D), (4, E), (5, F), (6, G), (7, H));
