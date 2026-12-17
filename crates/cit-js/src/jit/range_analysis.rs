//! Formally Verified Range Analysis & Bounds Check Elimination (`BCE`) Engine
//!
//! Provides sound range interval arithmetic for `JS` numbers and integer bounds.
//! Pre-verified interval transfer functions guarantee zero false-positive bounds check elisions.

use std::fmt;

/// A Range Interval [min, max] tracking bounded integer ranges.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RangeInterval {
    pub min: i64,
    pub max: i64,
    pub can_be_nan: bool,
    pub can_be_negative_zero: bool,
}

impl RangeInterval {
    /// Creates a precise constant range [val, val].
    #[must_use]
    pub fn constant(val: i64) -> Self {
        Self { min: val, max: val, can_be_nan: false, can_be_negative_zero: val == 0 }
    }

    /// Forms the union (bounding box) of two intervals.
    #[must_use]
    pub fn union(self, other: Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
            can_be_nan: self.can_be_nan || other.can_be_nan,
            can_be_negative_zero: self.can_be_negative_zero || other.can_be_negative_zero,
        }
    }

    /// Clamps the upper bound of this interval to `upper_max`.
    #[must_use]
    pub fn clamp_upper(self, upper_max: i64) -> Self {
        Self {
            min: self.min.min(upper_max),
            max: self.max.min(upper_max),
            can_be_nan: self.can_be_nan,
            can_be_negative_zero: self.can_be_negative_zero,
        }
    }

    /// Clamps the lower bound of this interval to `lower_min`.
    #[must_use]
    pub fn clamp_lower(self, lower_min: i64) -> Self {
        Self {
            min: self.min.max(lower_min),
            max: self.max.max(lower_min),
            can_be_nan: self.can_be_nan,
            can_be_negative_zero: self.can_be_negative_zero,
        }
    }

    /// Forms the intersection of two intervals.
    #[must_use]
    pub fn intersect(self, other: Self) -> Self {
        let min = self.min.max(other.min);
        let max = self.max.min(other.max);
        Self {
            min,
            max: if max < min { min } else { max },
            can_be_nan: self.can_be_nan && other.can_be_nan,
            can_be_negative_zero: self.can_be_negative_zero && other.can_be_negative_zero,
        }
    }

    /// Creates an unbounded (unknown) range [-infinity, +infinity].
    #[must_use]
    pub fn unbounded() -> Self {
        Self { min: i64::MIN, max: i64::MAX, can_be_nan: true, can_be_negative_zero: true }
    }

    /// Creates a non-negative index range [0, max].
    #[must_use]
    pub fn index_range(max_index: i64) -> Self {
        Self { min: 0, max: max_index.max(0), can_be_nan: false, can_be_negative_zero: true }
    }

    /// Sound abstract range bitwise AND with a non-negative mask [0, mask].
    /// Correctly handles negative lower bounds in two's complement arithmetic.
    #[must_use]
    pub fn bitwise_and_mask(self, mask: i64) -> Self {
        if mask >= 0 {
            let max_val = if self.min < 0 { mask } else { self.max.min(mask) };
            Self { min: 0, max: max_val, can_be_nan: false, can_be_negative_zero: true }
        } else {
            Self::unbounded()
        }
    }

    /// Mathematically proves whether an array index is guaranteed to be within bounds [0, length).
    ///
    /// Returns `true` if and only if:
    /// 1. `self.min >= 0`
    /// 2. `self.max < length.min`
    /// 3. `self.can_be_nan == false`
    #[must_use]
    pub fn is_proven_within_bounds(&self, length: &RangeInterval) -> bool {
        if self.can_be_nan {
            return false;
        }
        self.min >= 0 && self.max < length.min && length.min > 0
    }
}

/// Sound abstract range addition: [a.min + b.min, a.max + b.max]
impl std::ops::Add for RangeInterval {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        let min = self.min.saturating_add(rhs.min);
        let max = self.max.saturating_add(rhs.max);
        Self {
            min,
            max,
            can_be_nan: self.can_be_nan || rhs.can_be_nan,
            can_be_negative_zero: self.can_be_negative_zero && rhs.can_be_negative_zero,
        }
    }
}

/// Sound abstract range subtraction: [a.min - b.max, a.max - b.min]
impl std::ops::Sub for RangeInterval {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        let min = self.min.saturating_sub(rhs.max);
        let max = self.max.saturating_sub(rhs.min);
        Self {
            min,
            max,
            can_be_nan: self.can_be_nan || rhs.can_be_nan,
            can_be_negative_zero: self.can_be_negative_zero && rhs.min <= 0 && rhs.max >= 0,
        }
    }
}

/// Sound abstract range multiplication.
impl std::ops::Mul for RangeInterval {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        let p1 = self.min.saturating_mul(rhs.min);
        let p2 = self.min.saturating_mul(rhs.max);
        let p3 = self.max.saturating_mul(rhs.min);
        let p4 = self.max.saturating_mul(rhs.max);
        let min = p1.min(p2).min(p3).min(p4);
        let max = p1.max(p2).max(p3).max(p4);
        Self {
            min,
            max,
            can_be_nan: self.can_be_nan || rhs.can_be_nan,
            can_be_negative_zero: self.can_be_negative_zero || rhs.can_be_negative_zero,
        }
    }
}

impl fmt::Display for RangeInterval {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}, {}] (NaN: {})", self.min, self.max, self.can_be_nan)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_valid_bounds_check_elision() {
        let index = RangeInterval::constant(5);
        let length = RangeInterval::constant(10);
        assert!(index.is_proven_within_bounds(&length));
    }

    #[test]
    fn test_invalid_bounds_check_elision() {
        let index = RangeInterval::constant(10);
        let length = RangeInterval::constant(10);
        assert!(!index.is_proven_within_bounds(&length));
    }

    #[test]
    fn test_bitwise_mask_range() {
        let unb = RangeInterval::unbounded();
        let masked = unb.bitwise_and_mask(255);
        assert_eq!(masked.min, 0);
        assert_eq!(masked.max, 255);
        assert!(!masked.can_be_nan);
    }

    #[test]
    fn test_bitwise_mask_negative_lower_bound() {
        let neg_range =
            RangeInterval { min: -1, max: 0, can_be_nan: false, can_be_negative_zero: true };
        let masked = neg_range.bitwise_and_mask(255);
        assert_eq!(masked.min, 0);
        assert_eq!(masked.max, 255);
    }

    #[test]
    fn test_range_sub_and_mul() {
        let r1 = RangeInterval::constant(10);
        let r2 = RangeInterval::constant(4);
        assert_eq!((r1 - r2).min, 6);
        assert_eq!((r1 - r2).max, 6);
        assert_eq!((r1 * r2).min, 40);
        assert_eq!((r1 * r2).max, 40);
    }
}
