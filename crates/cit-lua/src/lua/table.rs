//! Ergonomic [`LuaTable`], [`LuaBytes`], [`LuaError`], and [`LuaValue`] helpers.

use core::fmt;
use core::ops::Deref;

use super::convert::{FromLua, IntoLua};
use super::seq_index::LuaSeqIndex;
use super::LuaValue;
use crate::jit::mutator_jit::general::fast_types::exact_f64_to_i64;
use crate::jit::mutator_jit::JitMutatorError;

/// Unified error type returned by `cit-lua` compilation, execution, host registration, and
/// Rust/Lua value conversions (alias of [`JitMutatorError`]).
pub type LuaError = JitMutatorError;

/// Construct a descriptive Rust/Lua conversion mismatch [`LuaError`].
#[must_use]
pub fn lua_type_error(expected: &str, got: &str) -> LuaError {
    JitMutatorError::RuntimeError(format!("type error: expected {expected}, got {got}"))
}

/// Owned byte string for passing or extracting arbitrary non-UTF-8 Lua 5.4 strings.
///
/// Use `String` / `&str` when values are expected to be valid UTF-8, and [`LuaBytes`] / `&[u8]`
/// when working with raw binary payloads (e.g. `string.pack`, network packets, or file bytes).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct LuaBytes(pub Vec<u8>);

impl LuaBytes {
    /// Wrap an owned byte vector as [`LuaBytes`].
    #[inline]
    #[must_use]
    pub const fn new(bytes: Vec<u8>) -> Self {
        Self(bytes)
    }

    /// Borrow the underlying byte slice.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        self.0.as_slice()
    }

    /// Consume `self` and return the underlying `Vec<u8>`.
    #[inline]
    #[must_use]
    pub fn into_vec(self) -> Vec<u8> {
        self.0
    }
}

impl Deref for LuaBytes {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        self.0.as_slice()
    }
}

impl AsRef<[u8]> for LuaBytes {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.0.as_slice()
    }
}

impl From<Vec<u8>> for LuaBytes {
    #[inline]
    fn from(bytes: Vec<u8>) -> Self {
        Self(bytes)
    }
}

impl From<&[u8]> for LuaBytes {
    #[inline]
    fn from(bytes: &[u8]) -> Self {
        Self(bytes.to_vec())
    }
}

impl<const N: usize> From<&[u8; N]> for LuaBytes {
    #[inline]
    fn from(bytes: &[u8; N]) -> Self {
        Self(bytes.to_vec())
    }
}

impl From<String> for LuaBytes {
    #[inline]
    fn from(s: String) -> Self {
        Self(s.into_bytes())
    }
}

impl From<&str> for LuaBytes {
    #[inline]
    fn from(s: &str) -> Self {
        Self(s.as_bytes().to_vec())
    }
}

impl From<LuaBytes> for Vec<u8> {
    #[inline]
    fn from(b: LuaBytes) -> Self {
        b.0
    }
}

/// Owned, deterministic Lua 5.4 table combining a 1-based sequence prefix and an ordered map.
///
/// Pass [`LuaTable`] into [`super::Lua::set`] / [`super::Lua::call`], return it from host
/// callbacks, or extract any Lua table returned by [`super::Lua::eval`] / [`super::Lua::get`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct LuaTable {
    array: Vec<LuaValue>,
    map: Vec<(LuaValue, LuaValue)>,
}

impl LuaTable {
    /// Construct an empty [`LuaTable`].
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self { array: Vec::new(), map: Vec::new() }
    }

    /// Construct an empty [`LuaTable`] with pre-allocated sequence and map capacities.
    #[must_use]
    pub fn with_capacity(array_cap: usize, map_cap: usize) -> Self {
        Self { array: Vec::with_capacity(array_cap), map: Vec::with_capacity(map_cap) }
    }

    /// Construct a [`LuaTable`] directly from its raw 1-based sequence and ordered map parts.
    #[must_use]
    pub fn from_parts(array: Vec<LuaValue>, map: Vec<(LuaValue, LuaValue)>) -> Self {
        let mut tbl = Self { array, map: Vec::with_capacity(map.len()) };
        tbl.trim_trailing_array_nils();
        for (k, v) in map {
            if matches!(k, LuaValue::Nil) || matches!(k, LuaValue::Float(f) if f.is_nan()) {
                continue;
            }
            if let Err(err) = tbl.set_value(k, v) {
                debug_assert!(false, "unexpected LuaTable::from_parts key error: {err}");
            }
        }
        tbl
    }

    /// Build a 1-based sequence [`LuaTable`] from an iterator of [`IntoLua`] items.
    pub fn from_array<I, V>(iter: I) -> Result<Self, LuaError>
    where
        I: IntoIterator<Item = V>,
        V: IntoLua,
    {
        let it = iter.into_iter();
        let (lo, _) = it.size_hint();
        let mut tbl = Self::with_capacity(lo, 0);
        for item in it {
            tbl.push(item)?;
        }
        Ok(tbl)
    }

    /// Build a key-value [`LuaTable`] from an iterator of `(K, V)` pairs.
    pub fn from_map<I, K, V>(iter: I) -> Result<Self, LuaError>
    where
        I: IntoIterator<Item = (K, V)>,
        K: IntoLua,
        V: IntoLua,
    {
        let it = iter.into_iter();
        let (lo, _) = it.size_hint();
        let mut tbl = Self::with_capacity(0, lo);
        for (k, v) in it {
            tbl.set(k, v)?;
        }
        Ok(tbl)
    }

    /// Append `val` at 1-based index `self.len() + 1` (mirrors Lua `table.insert(t, val)`).
    pub fn push(&mut self, val: impl IntoLua) -> Result<&mut Self, LuaError> {
        let next_idx = i64::try_from(self.len().saturating_add(1))
            .map_err(|_| JitMutatorError::RuntimeError(String::from("table length overflow")))?;
        self.set_value(LuaValue::Int(next_idx), val.into_lua()?)
    }

    /// Set `table[key] = val`. Setting `val` to `nil` (or `None`) deletes `key`; rejects `nil`
    /// and `NaN` keys with a Lua 5.4 error.
    pub fn set(&mut self, key: impl IntoLua, val: impl IntoLua) -> Result<&mut Self, LuaError> {
        self.set_value(key.into_lua()?, val.into_lua()?)
    }

    fn set_value(&mut self, raw_key: LuaValue, val: LuaValue) -> Result<&mut Self, LuaError> {
        let key = normalize_table_key(raw_key)?;
        if let LuaValue::Int(idx) = key {
            if let Some(seq) = LuaSeqIndex::from_1based(idx) {
                let z = seq.zero_based();
                if z < self.array.len() {
                    self.array[z] = val;
                    self.trim_trailing_array_nils();
                    return Ok(self);
                }
                if z == self.array.len() {
                    if !val.is_nil() {
                        self.array.push(val);
                        self.promote_contiguous_int_keys();
                    }
                    return Ok(self);
                }
            }
        }
        if let Some(pos) = self.map.iter().position(|(k, _)| table_keys_equal(k, &key)) {
            if val.is_nil() {
                self.map.remove(pos);
            } else {
                self.map[pos].1 = val;
            }
        } else if !val.is_nil() {
            self.map.push((key, val));
        }
        Ok(self)
    }

    /// Read and convert `table[key]` to `T`. Missing keys convert from [`LuaValue::Nil`] (so
    /// `T = Option<U>` returns `Ok(None)` while `T = i64` returns a type error).
    pub fn get<T: FromLua>(&self, key: impl IntoLua) -> Result<T, LuaError> {
        let val = self.raw_get(key)?.cloned().unwrap_or(LuaValue::Nil);
        T::from_lua(val)
    }

    /// Read `table[key]`, returning `Ok(None)` when absent/`nil` or `Ok(Some(T))` when present.
    pub fn get_opt<T: FromLua>(&self, key: impl IntoLua) -> Result<Option<T>, LuaError> {
        match self.raw_get(key)? {
            None | Some(LuaValue::Nil) => Ok(None),
            Some(v) => T::from_lua(v.clone()).map(Some),
        }
    }

    /// Borrow the raw [`LuaValue`] stored at `key`, or `None` if absent or `nil`.
    pub fn raw_get(&self, key: impl IntoLua) -> Result<Option<&LuaValue>, LuaError> {
        let raw_key = key.into_lua()?;
        if raw_key.is_nil() || matches!(raw_key, LuaValue::Float(f) if f.is_nan()) {
            return Ok(None);
        }
        let norm = normalize_table_key(raw_key)?;
        if let LuaValue::Int(idx) = norm {
            if let Some(seq) = LuaSeqIndex::from_1based(idx) {
                if let Some(slot) = self.array.get(seq.zero_based()) {
                    return Ok((!slot.is_nil()).then_some(slot));
                }
            }
        }
        Ok(self.map.iter().find(|(k, _)| table_keys_equal(k, &norm)).map(|(_, v)| v))
    }

    /// Return `true` if `key` is present with a non-`nil` value.
    #[must_use]
    pub fn contains_key(&self, key: impl IntoLua) -> bool {
        self.raw_get(key).ok().flatten().is_some()
    }

    /// Remove `key` from the table and return its previous value ([`LuaValue::Nil`] if absent).
    pub fn remove(&mut self, key: impl IntoLua) -> Result<LuaValue, LuaError> {
        let k = key.into_lua()?;
        let prev = self.raw_get(k.clone())?.cloned().unwrap_or(LuaValue::Nil);
        if !prev.is_nil() {
            self.set_value(k, LuaValue::Nil)?;
        }
        Ok(prev)
    }

    /// Return the Lua 5.4 sequence border length (`#t`).
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        let mut border = self.array.len();
        while border > 0 && self.array[border - 1].is_nil() {
            border -= 1;
        }
        border
    }

    /// Return the number of non-sequence key-value pairs stored in the map part.
    #[inline]
    #[must_use]
    pub fn map_len(&self) -> usize {
        self.map.len()
    }

    /// Return `true` when both the sequence and map parts contain no non-`nil` entries.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.array.iter().all(LuaValue::is_nil) && self.map.is_empty()
    }

    /// Remove all sequence and map entries.
    #[inline]
    pub fn clear(&mut self) {
        self.array.clear();
        self.map.clear();
    }

    /// Borrow the 1-based sequence slice (`index 0` corresponds to Lua `t[1]`).
    #[inline]
    #[must_use]
    pub fn array_slice(&self) -> &[LuaValue] {
        self.array.as_slice()
    }

    /// Borrow the non-sequence `(key, value)` pairs in deterministic order.
    #[inline]
    #[must_use]
    pub fn map_slice(&self) -> &[(LuaValue, LuaValue)] {
        self.map.as_slice()
    }

    /// Iterate over contiguous 1-based `(index, &LuaValue)` entries (mirrors Lua `ipairs(t)`).
    pub fn ipairs(&self) -> impl Iterator<Item = (i64, &LuaValue)> {
        self.array.iter().take_while(|v| !v.is_nil()).enumerate().map(|(i, v)| ((i as i64) + 1, v))
    }

    /// Convert all contiguous 1-based `ipairs` elements into `Vec<T>`.
    pub fn sequence_values<T: FromLua>(&self) -> Result<Vec<T>, LuaError> {
        self.ipairs().map(|(_, v)| T::from_lua(v.clone())).collect()
    }

    /// Collect all non-`nil` `(key, value)` pairs across sequence and map parts (`pairs(t)`).
    pub fn pairs(&self) -> impl Iterator<Item = (LuaValue, &LuaValue)> {
        let arr_iter = self
            .array
            .iter()
            .enumerate()
            .filter(|(_, v)| !v.is_nil())
            .map(|(i, v)| (LuaValue::Int((i as i64) + 1), v));
        let map_iter = self.map.iter().filter(|(_, v)| !v.is_nil()).map(|(k, v)| (k.clone(), v));
        arr_iter.chain(map_iter)
    }

    /// Consume this [`LuaTable`] and convert it into [`LuaValue::Table`].
    #[inline]
    #[must_use]
    pub fn into_value(self) -> LuaValue {
        LuaValue::Table { array: self.array, map: self.map }
    }

    fn trim_trailing_array_nils(&mut self) {
        while matches!(self.array.last(), Some(LuaValue::Nil)) {
            self.array.pop();
        }
    }

    fn promote_contiguous_int_keys(&mut self) {
        while let Ok(next_i) = i64::try_from(self.array.len().saturating_add(1)) {
            let Some(pos) =
                self.map.iter().position(|(k, _)| matches!(k, LuaValue::Int(i) if *i == next_i))
            else {
                break;
            };
            let (_, v) = self.map.remove(pos);
            self.array.push(v);
        }
    }
}

fn normalize_table_key(key: LuaValue) -> Result<LuaValue, LuaError> {
    match key {
        LuaValue::Nil => Err(JitMutatorError::RuntimeError(String::from("table index is nil"))),
        LuaValue::Float(f) => {
            if f.is_nan() {
                return Err(JitMutatorError::RuntimeError(String::from("table index is NaN")));
            }
            if let Some(i) = exact_f64_to_i64(f) {
                Ok(LuaValue::Int(i))
            } else if f == 0.0 {
                Ok(LuaValue::Float(0.0))
            } else {
                Ok(LuaValue::Float(f))
            }
        }
        LuaValue::Table { .. } | LuaValue::UserData(_) | LuaValue::TableRef(_) => {
            Err(JitMutatorError::RuntimeError(String::from(
                "owned LuaTable keys must be scalar values (boolean, number, or string)",
            )))
        }
        other => Ok(other),
    }
}

fn table_keys_equal(a: &LuaValue, b: &LuaValue) -> bool {
    match (a, b) {
        (LuaValue::Bool(x), LuaValue::Bool(y)) => x == y,
        (LuaValue::Int(x), LuaValue::Int(y)) => x == y,
        (LuaValue::Float(x), LuaValue::Float(y)) => x.to_bits() == y.to_bits(),
        (LuaValue::Bytes(x), LuaValue::Bytes(y)) => x == y,
        _ => false,
    }
}

impl LuaValue {
    /// Return the ISO Lua 5.4 `type(v)` name of this value.
    #[inline]
    #[must_use]
    pub const fn type_name(&self) -> &'static str {
        match self {
            Self::Nil => "nil",
            Self::Bool(_) => "boolean",
            Self::Int(_) | Self::Float(_) => "number",
            Self::Bytes(_) => "string",
            Self::Table { .. } | Self::TableRef(_) => "table",
            Self::UserData(_) => "userdata",
        }
    }

    /// Return `true` if this value is [`LuaValue::Nil`].
    #[inline]
    #[must_use]
    pub const fn is_nil(&self) -> bool {
        matches!(self, Self::Nil)
    }

    /// Return Lua 5.4 truthiness (`false` only for `nil` and `false`; `0` and `""` are truthy).
    #[inline]
    #[must_use]
    pub const fn is_truthy(&self) -> bool {
        !matches!(self, Self::Nil | Self::Bool(false))
    }

    /// Return `Some(b)` when `self` is [`LuaValue::Bool`].
    #[inline]
    #[must_use]
    pub const fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Return `Some(i)` when `self` is [`LuaValue::Int`] or an exact integral [`LuaValue::Float`].
    #[inline]
    #[must_use]
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(i) => Some(*i),
            Self::Float(f) => exact_f64_to_i64(*f),
            _ => None,
        }
    }

    /// Return `Some(f)` when `self` is [`LuaValue::Float`] or [`LuaValue::Int`] (widened to `f64`).
    #[inline]
    #[must_use]
    pub const fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Float(f) => Some(*f),
            Self::Int(i) => Some(*i as f64),
            _ => None,
        }
    }

    /// Return `Some(&[u8])` when `self` is [`LuaValue::Bytes`].
    #[inline]
    #[must_use]
    pub fn as_bytes(&self) -> Option<&[u8]> {
        match self {
            Self::Bytes(b) => Some(b.as_slice()),
            _ => None,
        }
    }

    /// Return `Some(&str)` when `self` is valid UTF-8 [`LuaValue::Bytes`].
    #[inline]
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        core::str::from_utf8(self.as_bytes()?).ok()
    }

    /// Consume `self` into an ergonomic [`LuaTable`] when `self` is [`LuaValue::Table`].
    #[must_use]
    pub fn into_table(self) -> Option<LuaTable> {
        match self {
            Self::Table { array, map } => Some(LuaTable::from_parts(array, map)),
            _ => None,
        }
    }

    /// Clone `self` into a [`LuaTable`] when `self` is [`LuaValue::Table`].
    #[must_use]
    pub fn as_table(&self) -> Option<LuaTable> {
        self.clone().into_table()
    }
}

impl fmt::Display for LuaValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Nil => f.write_str("nil"),
            Self::Bool(b) => write!(f, "{b}"),
            Self::Int(i) => write!(f, "{i}"),
            Self::Float(v) => {
                if v.is_finite() && v.fract() == 0.0 {
                    write!(f, "{v:.1}")
                } else {
                    write!(f, "{v}")
                }
            }
            Self::Bytes(b) => f.write_str(&String::from_utf8_lossy(b)),
            Self::Table { array, map } => {
                write!(f, "table(len={}, map={})", array.len(), map.len())
            }
            Self::UserData(ud) => write!(f, "userdata#{}", ud.id()),
            Self::TableRef(tr) => write!(f, "table_ref#{}", tr.handle_id),
        }
    }
}

impl From<bool> for LuaValue {
    fn from(v: bool) -> Self {
        Self::Bool(v)
    }
}
impl From<i64> for LuaValue {
    fn from(v: i64) -> Self {
        Self::Int(v)
    }
}
impl From<i32> for LuaValue {
    fn from(v: i32) -> Self {
        Self::Int(i64::from(v))
    }
}
impl From<f64> for LuaValue {
    fn from(v: f64) -> Self {
        Self::Float(v)
    }
}
impl From<&str> for LuaValue {
    fn from(v: &str) -> Self {
        Self::Bytes(v.as_bytes().to_vec())
    }
}
impl From<String> for LuaValue {
    fn from(v: String) -> Self {
        Self::Bytes(v.into_bytes())
    }
}
impl From<&[u8]> for LuaValue {
    fn from(v: &[u8]) -> Self {
        Self::Bytes(v.to_vec())
    }
}
impl From<LuaBytes> for LuaValue {
    fn from(v: LuaBytes) -> Self {
        Self::Bytes(v.0)
    }
}
impl From<LuaTable> for LuaValue {
    fn from(v: LuaTable) -> Self {
        v.into_value()
    }
}
