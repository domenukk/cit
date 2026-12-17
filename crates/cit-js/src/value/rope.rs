//! Tree-structured persistent rope string (`RopeString`) for $O(1)$ concatenation.

use std::sync::Arc;

use super::string_eq_simd_swar;

/// A tree-structured Rope string (`Left + Right`) for high-frequency string concatenation.
///
/// Concatenation (`str_a + str_b`) via [`RopeString::concat`] is $O(1)$ time and space
/// because it constructs a binary `RopeNode::Concat` parent pointer around existing child
/// ropes without allocating or copying character content. Flattening into a contiguous
/// string is deferred until [`RopeString::flatten`] is called.
#[derive(Debug, Clone)]
pub struct RopeString {
    node: Arc<RopeNode>,
    len: usize,
    utf16_len: usize,
}

#[derive(Debug, Clone)]
enum RopeNode {
    /// A leaf string chunk.
    Leaf(String),
    /// Binary concatenation node representing `left + right`.
    Concat(RopeString, RopeString),
}

impl RopeString {
    /// Constructs an empty `RopeString` of length 0.
    #[must_use]
    pub fn empty() -> Self {
        Self::from_string(String::new())
    }

    /// Constructs a leaf `RopeString` from a string slice.
    ///
    /// Named `from_slice` rather than `from_str` because it infallibly returns
    /// `Self` (not the `Result` that [`std::str::FromStr::from_str`] mandates),
    /// so it deliberately does not implement that trait.
    #[must_use]
    pub fn from_slice(s: &str) -> Self {
        Self::from_string(s.to_string())
    }

    /// Constructs a leaf `RopeString` from an owned [`String`].
    #[must_use]
    pub fn from_string(s: String) -> Self {
        let len = s.len();
        let utf16_len = s.encode_utf16().count();
        Self { node: Arc::new(RopeNode::Leaf(s)), len, utf16_len }
    }

    /// Concatenates two `RopeString`s in $O(1)$ time and $O(1)$ space.
    ///
    /// Neither left nor right string contents are copied or reallocated;
    /// they are joined under a light [`Arc`] tree node whose length is `left.len + right.len`.
    #[must_use]
    pub fn concat(left: &Self, right: &Self) -> Self {
        if left.is_empty() {
            return right.clone();
        }
        if right.is_empty() {
            return left.clone();
        }
        let len = left.len.saturating_add(right.len);
        let utf16_len = left.utf16_len.saturating_add(right.utf16_len);
        Self { node: Arc::new(RopeNode::Concat(left.clone(), right.clone())), len, utf16_len }
    }

    /// Total string length in UTF-8 bytes. $O(1)$ query time.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Total ECMAScript string length in UTF-16 code units. $O(1)$ query time.
    #[must_use]
    pub const fn utf16_len(&self) -> usize {
        self.utf16_len
    }

    /// Returns `true` if this rope is zero-length. $O(1)$ query time.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Flattens the tree-structured rope into a single contiguous [`String`].
    ///
    /// Pre-allocates a buffer of exact capacity [`RopeString::len`] and performs an
    /// iterative depth-first traversal of all leaves without recursion, preserving
    /// memory safety and stack bounds.
    #[must_use]
    pub fn flatten(&self) -> String {
        let mut out = String::with_capacity(self.len);
        let mut stack = vec![self];
        while let Some(curr) = stack.pop() {
            match &*curr.node {
                RopeNode::Leaf(s) => out.push_str(s),
                RopeNode::Concat(l, r) => {
                    // Push right first so left is popped first (in-order concatenation sequence)
                    stack.push(r);
                    stack.push(l);
                }
            }
        }
        out
    }

    /// Compares two `RopeString` values for string equality (`==` / `===`) using
    /// SIMD-accelerated SWAR / AVX2 / SSE2 whole-word comparisons.
    #[must_use]
    pub fn eq_rope(&self, other: &Self) -> bool {
        if self.len != other.len {
            return false;
        }
        if Arc::ptr_eq(&self.node, &other.node) {
            return true;
        }
        if let (RopeNode::Leaf(a), RopeNode::Leaf(b)) = (&*self.node, &*other.node) {
            return string_eq_simd_swar(a.as_bytes(), b.as_bytes());
        }
        let flat_a = self.flatten();
        let flat_b = other.flatten();
        string_eq_simd_swar(flat_a.as_bytes(), flat_b.as_bytes())
    }

    /// Compares this `RopeString` for equality against a raw byte slice or `&str`.
    #[must_use]
    pub fn eq_str(&self, s: &str) -> bool {
        if self.len != s.len() {
            return false;
        }
        if let RopeNode::Leaf(a) = &*self.node {
            return string_eq_simd_swar(a.as_bytes(), s.as_bytes());
        }
        let flat = self.flatten();
        string_eq_simd_swar(flat.as_bytes(), s.as_bytes())
    }
}

impl Default for RopeString {
    fn default() -> Self {
        Self::empty()
    }
}

impl PartialEq for RopeString {
    fn eq(&self, other: &Self) -> bool {
        self.eq_rope(other)
    }
}

impl Eq for RopeString {}

impl std::ops::Add for RopeString {
    type Output = RopeString;
    fn add(self, rhs: RopeString) -> RopeString {
        RopeString::concat(&self, &rhs)
    }
}

impl std::ops::Add<&RopeString> for &RopeString {
    type Output = RopeString;
    fn add(self, rhs: &RopeString) -> RopeString {
        RopeString::concat(self, rhs)
    }
}
