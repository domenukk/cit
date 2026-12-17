//! Sticky logarithmic and ratio band classifiers with `±1/SLACK_DIV` hysteresis for indexing
//! [`CostDuels`](super::CostDuels) without boundary thrashing.
#![forbid(unsafe_code)]

/// Default hysteresis slack divisor (`8`, giving `±1/8` deadband around band boundaries).
pub const DEFAULT_STICKY_BAND_SLACK_DIV: usize = 8;

#[inline]
const fn bit_width_usize(x: usize) -> usize {
    (usize::BITS - x.leading_zeros()) as usize
}

/// Stateful logarithmic magnitude band classifier with `±value / SLACK_DIV` boundary hysteresis.
///
/// Maps `value` into `0..BANDS` using `LOG2_WIDTH`-bit buckets starting at `min_value`'s bucket
/// (for example `LOG2_WIDTH = 2` produces `4x` size bands). Small oscillations around a power-of-2
/// boundary keep returning the previous band so [`CostDuels`](super::CostDuels) slots do not
/// thrash and lose warm-up history.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StickyLog2Band<
    const BANDS: usize,
    const LOG2_WIDTH: usize = 2,
    const SLACK_DIV: usize = DEFAULT_STICKY_BAND_SLACK_DIV,
> {
    first_band: usize,
    current: Option<usize>,
}

impl<const BANDS: usize, const LOG2_WIDTH: usize, const SLACK_DIV: usize> Default
    for StickyLog2Band<BANDS, LOG2_WIDTH, SLACK_DIV>
{
    fn default() -> Self {
        Self::new(0)
    }
}

impl<const BANDS: usize, const LOG2_WIDTH: usize, const SLACK_DIV: usize>
    StickyLog2Band<BANDS, LOG2_WIDTH, SLACK_DIV>
{
    /// Creates a classifier whose band `0` starts at the log2 bucket of `min_value`.
    #[must_use]
    pub const fn new(min_value: usize) -> Self {
        const {
            assert!(BANDS > 0, "BANDS must be non-zero");
            assert!(LOG2_WIDTH > 0, "LOG2_WIDTH must be non-zero");
            assert!(SLACK_DIV > 0, "SLACK_DIV must be non-zero");
        }
        Self { first_band: bit_width_usize(min_value) / LOG2_WIDTH, current: None }
    }

    #[inline]
    const fn raw_band(&self, value: usize) -> usize {
        let shifted = (bit_width_usize(value) / LOG2_WIDTH).saturating_sub(self.first_band);
        if shifted >= BANDS {
            BANDS - 1
        } else {
            shifted
        }
    }

    /// Computes the stateless band index (`0..BANDS`) for `value` relative to `min_value`.
    #[inline]
    #[must_use]
    pub const fn band_of(value: usize, min_value: usize) -> usize {
        Self::new(min_value).raw_band(value)
    }

    /// Classifies `value` into `0..BANDS`, retaining the previous band while `value ± value /
    /// SLACK_DIV` still overlaps it.
    #[inline]
    pub fn classify(&mut self, value: usize) -> usize {
        let band = self.raw_band(value);
        if let Some(prev) = self.current {
            if prev != band {
                let slack = value / SLACK_DIV;
                let lo = self.raw_band(value.saturating_sub(slack));
                let hi = self.raw_band(value.saturating_add(slack));
                if lo <= prev && prev <= hi {
                    return prev;
                }
            }
        }
        self.current = Some(band);
        band
    }

    /// Returns the most recently selected band, or `None` before the first [`Self::classify`] call.
    #[inline]
    #[must_use]
    pub const fn current(&self) -> Option<usize> {
        self.current
    }

    /// Clears sticky state so the next [`Self::classify`] selects the exact stateless band.
    #[inline]
    pub const fn reset(&mut self) {
        self.current = None;
    }
}

/// Stateful logarithmic ratio/selectivity band classifier (`numerator / denominator`) with
/// `±numerator / SLACK_DIV` hysteresis around partial-band boundaries.
///
/// Band `0` represents the dense/full regime (`numerator >= denominator`, including `0 / 0`);
/// bands `1..BANDS` count approximate halvings below `denominator`, clamped to `BANDS - 1`.
/// Transitions into or out of band `0` are immediate (never sticky) so full-density batches always
/// stay isolated from sparse batches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StickyRatioBand<
    const BANDS: usize = 8,
    const SLACK_DIV: usize = DEFAULT_STICKY_BAND_SLACK_DIV,
> {
    current: usize,
}

impl<const BANDS: usize, const SLACK_DIV: usize> Default for StickyRatioBand<BANDS, SLACK_DIV> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const BANDS: usize, const SLACK_DIV: usize> StickyRatioBand<BANDS, SLACK_DIV> {
    /// Creates a ratio-band classifier initialized at band `0`.
    #[must_use]
    pub const fn new() -> Self {
        const {
            assert!(BANDS > 0, "BANDS must be non-zero");
            assert!(SLACK_DIV > 0, "SLACK_DIV must be non-zero");
        }
        Self { current: 0 }
    }

    /// Computes the stateless ratio band (`0..BANDS`) for `numerator / denominator`.
    #[inline]
    #[must_use]
    pub const fn band_of(numerator: usize, denominator: usize) -> usize {
        const {
            assert!(BANDS > 0, "BANDS must be non-zero");
        }
        if BANDS == 1 || numerator >= denominator {
            return 0;
        }
        let halvings = bit_width_usize(denominator.saturating_sub(1))
            .saturating_sub(bit_width_usize(numerator));
        let band = 1_usize.saturating_add(halvings);
        if band >= BANDS {
            BANDS - 1
        } else {
            band
        }
    }

    /// Classifies `numerator / denominator` into `0..BANDS` with `±numerator / SLACK_DIV`
    /// hysteresis between partial bands (`>= 1`).
    #[inline]
    pub fn classify(&mut self, numerator: usize, denominator: usize) -> usize {
        let band = Self::band_of(numerator, denominator);
        let prev = self.current;
        if band == prev || band == 0 || prev == 0 {
            self.current = band;
            return band;
        }
        let slack = numerator / SLACK_DIV;
        let hi_num = numerator.saturating_add(slack).min(denominator.saturating_sub(1));
        let lo_num = numerator.saturating_sub(slack);
        let densest = Self::band_of(hi_num, denominator);
        let sparsest = Self::band_of(lo_num, denominator);
        if densest <= prev && prev <= sparsest {
            prev
        } else {
            self.current = band;
            band
        }
    }

    /// Returns the currently latched band index (`0..BANDS`).
    #[inline]
    #[must_use]
    pub const fn current(&self) -> usize {
        self.current
    }

    /// Resets the latched band back to `0`.
    #[inline]
    pub const fn reset(&mut self) {
        self.current = 0;
    }
}
