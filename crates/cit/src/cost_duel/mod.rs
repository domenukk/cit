//! Online two-arm runtime cost arbitration (`CostDuel` and `CostDuels<N>`).
//!
//! Arbitrates online between two execution arms (such as a fast baseline tier vs. an optimizing
//! tier, or two kernel strategies) from the caller's own execution timings:
//! - **Median-of-group-means estimation**: Groups span `500 µs` during an entry streak (`8`
//!   groups over `4 ms`) or `2 ms` on the running arm (`5` closed groups). Taking the median
//!   of group means filters out both minor page-fault/GC spikes and OS thread preemptions.
//! - **Two-stage cold-start streak filtering (`first_warm_group`)**: Drops initial cold groups
//!   until the group's cheapest sample is within `1.5x` of the streak's best (`DUEL_WARM_FACTOR`)
//!   AND the group mean is within `1.1x` of the subsequent median (`DUEL_WARM_MEAN_FACTOR`).
//! - **Randomized xorshift32 stride sampling**: Times `~1` execution per `16 µs` on the running
//!   arm (`< 1%` clock-read overhead) at randomized strides (`[1, 256]`) so periodic workload
//!   patterns cannot alias with the sampling cadence.
//! - **Host-slowdown recheck (`kept_by_cheapest_group`)**: If the running arm loses only because
//!   its own estimate rose during a transient host slowdown (while its cheapest recent group would
//!   still beat the challenger), schedules a fast `8.5 ms` recheck instead of backing off.

use rust_alloc::boxed::Box;

/// Exact IEEE-754 threshold (`2^52`) above which every finite `f64` is already an exact integer.
const F64_EXACT_INT_BOUND: f64 = 4_503_599_627_370_496.0;

#[inline]
fn ceil_positive_f64(x: f64) -> f64 {
    if !x.is_finite() || x <= 0.0 || x >= F64_EXACT_INT_BOUND {
        return x;
    }
    let truncated = (x as u64) as f64;
    if truncated < x {
        truncated + 1.0
    } else {
        truncated
    }
}

/// Number of arms in a [`CostDuel`] (`2`).
pub const DUEL_ARMS: usize = 2;
/// Discriminant for the first duel arm (`DuelArm::First`).
pub const DUEL_ARM_FIRST: u8 = 0;
/// Discriminant for the second duel arm (`DuelArm::Second`).
pub const DUEL_ARM_SECOND: u8 = 1;

/// Longest cold start measured (`2.5 ms`); the running arm is untimed for this duration after resuming.
pub const DUEL_COLD_NANOS: i64 = 2_500_000;
/// Minimum duration of a streak entering an arm (`4.0 ms`).
pub const DUEL_ENTRY_NANOS: i64 = 4_000_000;
/// Minimum number of timed samples in a streak (`3`).
pub const DUEL_STREAK_SAMPLES: u32 = 3;
/// Maximum number of timed samples in a streak (`4096`).
pub const DUEL_MAX_STREAK_SAMPLES: u32 = 4096;
/// Average running-arm time between timed executions (`16 µs`).
pub const DUEL_TIMING_BUDGET_NANOS: f64 = 16_000.0;
/// Average streak time between timed executions (`2 µs`).
pub const DUEL_STREAK_TIMING_NANOS: f64 = 2_000.0;
/// Longest mean stride between two timed executions (`256`).
pub const DUEL_MAX_STRIDE: u32 = 256;
/// Duration of each group within a streak (`500 µs`).
pub const DUEL_STREAK_GROUP_NANOS: i64 = DUEL_ENTRY_NANOS / 8;
/// Number of groups in a streak (`8`).
pub const DUEL_STREAK_GROUPS: usize = 8;
/// Maximum ratio of a warm group's cheapest sample to the streak's cheapest sample (`1.5`).
pub const DUEL_WARM_FACTOR: f64 = 1.5;
/// Maximum ratio of the first warm group's mean to the median of subsequent groups (`1.1`).
pub const DUEL_WARM_MEAN_FACTOR: f64 = 1.1;
/// Duration of each group of the running arm (`2.0 ms`).
pub const DUEL_RUNNING_GROUP_NANOS: i64 = DUEL_ENTRY_NANOS / 2;
/// Number of closed groups retained for the running arm's median estimate (`5`).
pub const DUEL_RUNNING_GROUPS: usize = 5;
/// Minimum number of closed groups before updating the running arm's estimate (`3`).
pub const DUEL_MIN_RUNNING_GROUPS: usize = 3;
/// Exploration budget multiplier (`32.0`).
pub const DUEL_EXPLORE_BUDGET: f64 = 32.0;
/// Minimum executions between explorations (`16.0`).
pub const DUEL_MIN_EXPLORE_WAIT: f64 = 16.0;
/// Maximum backoff doublings after lost explorations (`6`).
pub const DUEL_MAX_BACKOFF: u32 = 6;
/// Recheck wait duration (`8.5 ms`) when an arm lost only to a rise of its own estimate.
pub const DUEL_RECHECK_NANOS: i64 = DUEL_COLD_NANOS + 3 * DUEL_RUNNING_GROUP_NANOS;
/// Required cost advantage margin (`1.1`) to switch away from the running arm.
pub const DUEL_SWITCH_MARGIN: f64 = 1.1;
/// Maximum cold-start slowdown factor (`5.0`) before aborting an exploration streak early.
pub const DUEL_COLD_FACTOR: f64 = 5.0;
/// Sentinel elapsed duration (`-1`) marking a timed batch as unmeasured (for example when an
/// inner nested [`CostDuel`] has not yet settled). Distinct from `0`, which is reserved for
/// coarse-timer zero-nanosecond readings amortized into the next positive tick.
pub const DUEL_UNMEASURED: i64 = -1;

mod bands;
pub use self::bands::{StickyLog2Band, StickyRatioBand, DEFAULT_STICKY_BAND_SLACK_DIV};

const COLD_NANOS_F64: f64 = 2_500_000.0;
const ENTRY_NANOS_F64: f64 = 4_000_000.0;
const STREAK_GROUP_NANOS_F64: f64 = 500_000.0;
const RUNNING_GROUP_NANOS_F64: f64 = 2_000_000.0;
const RECHECK_NANOS_F64: f64 = 8_500_000.0;
const MAX_EXPLORE_WAIT: f64 = 1_099_511_627_776.0;
const INITIAL_XORSHIFT_SEED: u32 = 0x9E37_79B9;
const XORSHIFT_A: u32 = 13;
const XORSHIFT_B: u32 = 17;
const XORSHIFT_C: u32 = 5;

const _: () = {
    assert!(DUEL_RUNNING_GROUPS <= DUEL_STREAK_GROUPS);
    assert!(DUEL_MIN_RUNNING_GROUPS == 3);
};

#[inline]
fn f64_clamped_to_u64(val: f64, min_val: f64, max_val: f64) -> u64 {
    if val.is_nan() {
        return min_val.max(0.0) as u64;
    }
    val.clamp(min_val, max_val).max(0.0) as u64
}

/// Which of the two arms in a [`CostDuel`] is selected.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum DuelArm {
    /// First arm (e.g. primary JIT tier or fast path).
    First = DUEL_ARM_FIRST,
    /// Second arm (e.g. baseline tier or fallback path).
    Second = DUEL_ARM_SECOND,
}

impl DuelArm {
    /// Convert a raw `0`/`1` byte into a [`DuelArm`].
    #[inline]
    #[must_use]
    pub const fn from_u8(raw: u8) -> Self {
        if raw == DUEL_ARM_FIRST {
            Self::First
        } else {
            Self::Second
        }
    }

    /// Index (`0` or `1`) of this arm.
    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Return the opposing [`DuelArm`].
    #[inline]
    #[must_use]
    pub const fn other(self) -> Self {
        match self {
            Self::First => Self::Second,
            Self::Second => Self::First,
        }
    }
}

/// Decision returned by [`CostDuel::decide`] before executing a batch/invocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DuelDecision {
    /// Selected arm to execute.
    pub arm: DuelArm,
    /// True if the caller should measure elapsed nanoseconds and pass them to [`CostDuel::record`].
    pub timed: bool,
    /// True if both arms have settled cost estimates and the duel is not in a warm-up/exploration streak.
    pub settled: bool,
}

#[derive(Clone, Copy, Debug)]
struct Group {
    nanos: f64,
    units: f64,
    best: f64,
    samples: u32,
}

impl Default for Group {
    fn default() -> Self {
        Self::new()
    }
}

impl Group {
    const fn new() -> Self {
        Self { nanos: 0.0, units: 0.0, best: f64::INFINITY, samples: 0 }
    }

    #[inline]
    fn add_amortized(&mut self, batch_units: f64, batch_nanos: f64, sample_count: u32) -> bool {
        let next_nanos = self.nanos + batch_nanos;
        let next_units = self.units + batch_units;
        let recorded = next_nanos.is_finite() && next_units.is_finite();
        if recorded {
            self.nanos = next_nanos;
            self.units = next_units;
            self.samples = self.samples.saturating_add(sample_count);
        }
        let sample_npu = batch_nanos / batch_units;
        if sample_npu.is_finite() {
            self.best = self.best.min(sample_npu);
        }
        recorded
    }

    #[inline]
    fn nanos_per_unit(&self) -> f64 {
        self.nanos / self.units
    }

    #[inline]
    fn batch_nanos(&self) -> f64 {
        self.nanos / f64::from(self.samples)
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct ArmCost {
    nanos_per_unit: f64,
    batch_nanos: f64,
    sampled_at: u64,
    backoff: u32,
    known: bool,
    recheck: bool,
}

impl ArmCost {
    const fn new() -> Self {
        Self {
            nanos_per_unit: 0.0,
            batch_nanos: 0.0,
            sampled_at: 0,
            backoff: 0,
            known: false,
            recheck: false,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Streak {
    arm: DuelArm,
    samples: u32,
    nanos: f64,
    best: f64,
    untimed_left: u32,
    untimed_batches: u32,
    units: [f64; DUEL_ARMS],
    groups: [Group; DUEL_STREAK_GROUPS],
}

impl Default for Streak {
    fn default() -> Self {
        Self::new()
    }
}

impl Streak {
    const fn new() -> Self {
        Self {
            arm: DuelArm::First,
            samples: 0,
            nanos: 0.0,
            best: f64::INFINITY,
            untimed_left: 0,
            untimed_batches: 0,
            units: [0.0; DUEL_ARMS],
            groups: [Group::new(); DUEL_STREAK_GROUPS],
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct RunningGroups {
    open: Group,
    open_span: f64,
    closed: [Group; DUEL_RUNNING_GROUPS],
    count: usize,
    next: usize,
}

impl RunningGroups {
    const fn new() -> Self {
        Self {
            open: Group::new(),
            open_span: 0.0,
            closed: [Group::new(); DUEL_RUNNING_GROUPS],
            count: 0,
            next: 0,
        }
    }
}

/// Online two-arm cost estimator with cold-start streak filtering and group-median tracking.
///
/// `#[repr(C, align(64))]` pins the steady-state untimed [`CostDuel::decide`] and running-sample
/// fields (`batches`, `quiet_until`, `fast_npu`, `chosen`, `last_arm`, `streak_active`,
/// `running_stride`, `random`, `next_timed_at`, `cached_explore_at`) into the exact first 64-byte
/// cache line, keeping streak/running ring buffers out of hot L1D loads.
#[repr(C, align(64))]
#[derive(Clone, Debug)]
pub struct CostDuel {
    batches: u64,
    quiet_until: u64,
    /// Per-arm effective cost per unit in `[First, Second]` order (chosen arm unscaled, challenger
    /// pre-multiplied by `DUEL_SWITCH_MARGIN`) so [`Self::decide`] avoids dynamic array indexing.
    fast_npu: [f64; DUEL_ARMS],
    chosen: DuelArm,
    last_arm: DuelArm,
    streak_active: bool,
    running_stride: u32,
    random: u32,
    next_timed_at: u64,
    cached_explore_at: u64,
    pending_zero_units: f64,
    pending_zero_samples: u32,
    pending_zero_strides: u64,
    arm_npu: [f64; DUEL_ARMS],
    arms: [ArmCost; DUEL_ARMS],
    streak: Streak,
    running: RunningGroups,
}

const _: () = {
    assert!(core::mem::align_of::<CostDuel>() == 64);
    assert!(core::mem::offset_of!(CostDuel, streak_active) < 64);
    assert!(core::mem::offset_of!(CostDuel, cached_explore_at) + core::mem::size_of::<u64>() <= 64);
};

impl Default for CostDuel {
    fn default() -> Self {
        Self::new()
    }
}

impl CostDuel {
    /// Create a new [`CostDuel`] with both arms initially unmeasured.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            batches: 0,
            quiet_until: 0,
            fast_npu: [0.0; DUEL_ARMS],
            chosen: DuelArm::First,
            last_arm: DuelArm::First,
            streak_active: false,
            running_stride: 1,
            random: INITIAL_XORSHIFT_SEED,
            next_timed_at: 0,
            cached_explore_at: 0,
            pending_zero_units: 0.0,
            pending_zero_samples: 0,
            pending_zero_strides: 0,
            arm_npu: [0.0; DUEL_ARMS],
            arms: [ArmCost::new(); DUEL_ARMS],
            streak: Streak::new(),
            running: RunningGroups::new(),
        }
    }

    #[inline]
    fn clear_pending_zero(&mut self) {
        self.pending_zero_units = 0.0;
        self.pending_zero_samples = 0;
        self.pending_zero_strides = 0;
    }

    #[inline]
    fn accumulate_zero_sample(&mut self, units: f64, stride: u32) {
        if self.pending_zero_samples < DUEL_MAX_STREAK_SAMPLES {
            let next = self.pending_zero_units + units;
            if next.is_finite() {
                self.pending_zero_units = next;
                self.pending_zero_samples += 1;
                self.pending_zero_strides =
                    self.pending_zero_strides.saturating_add(u64::from(stride));
            }
        }
    }

    #[inline]
    fn consume_pending_zero(&mut self, units: f64, stride: u32) -> (f64, u32, u64) {
        let extra_units = self.pending_zero_units;
        let extra_samples = self.pending_zero_samples;
        let extra_strides = self.pending_zero_strides;
        self.clear_pending_zero();
        let sum_units = units + extra_units;
        if sum_units.is_finite() {
            (
                sum_units,
                1u32.saturating_add(extra_samples),
                u64::from(stride).saturating_add(extra_strides),
            )
        } else {
            (units, 1, u64::from(stride))
        }
    }

    #[inline]
    fn refresh_cached_explore_at(&mut self) {
        if self.arms[0].known && self.arms[1].known {
            self.cached_explore_at = self.explore_at();
        } else {
            self.cached_explore_at = 0;
        }
    }

    #[inline]
    fn rearm_quiet_until(&mut self) {
        if !self.streak_active
            && self.arms[0].known
            && self.arms[1].known
            && self.chosen == self.last_arm
        {
            self.quiet_until = self.cached_explore_at.min(self.next_timed_at).saturating_sub(1);
        } else {
            self.quiet_until = 0;
        }
    }

    #[inline]
    fn sync_fast_npu(&mut self) {
        match self.chosen {
            DuelArm::First => {
                self.fast_npu[0] = self.arm_npu[0];
                self.fast_npu[1] = self.arm_npu[1] * DUEL_SWITCH_MARGIN;
            }
            DuelArm::Second => {
                self.fast_npu[0] = self.arm_npu[0] * DUEL_SWITCH_MARGIN;
                self.fast_npu[1] = self.arm_npu[1];
            }
        }
    }

    /// Choose which arm to run for an upcoming batch with work `units` (`[units_first, units_second]`).
    ///
    /// Non-positive or non-finite unit entries are normalized to `1.0` when entering streaks or
    /// reconsidering arms, and keep the settled arm unchanged via IEEE-754 ordered comparison on
    /// the zero-overhead fast path.
    #[inline]
    pub fn decide(&mut self, prior: DuelArm, units: [f64; DUEL_ARMS]) -> DuelDecision {
        if self.batches < self.quiet_until {
            self.batches += 1;
            let chosen = self.chosen;
            let cost0 = self.fast_npu[0] * units[0];
            let cost1 = self.fast_npu[1] * units[1];
            let (current, challenger) = match chosen {
                DuelArm::First => (cost0, cost1),
                DuelArm::Second => (cost1, cost0),
            };
            let switch_candidate = challenger < current;
            if !switch_candidate {
                return DuelDecision { arm: chosen, timed: false, settled: true };
            }
        } else {
            self.batches = self.batches.saturating_add(1);
        }
        if self.streak_active {
            return self.streak_batch(units);
        }
        self.reconsider(prior, units)
    }

    #[inline]
    fn sanitize_units(units: [f64; DUEL_ARMS]) -> [f64; DUEL_ARMS] {
        [
            if units[0] > 0.0 && units[0].is_finite() { units[0] } else { 1.0 },
            if units[1] > 0.0 && units[1].is_finite() { units[1] } else { 1.0 },
        ]
    }

    /// Record the measured execution duration `nanos` for `arm` over `units` work units.
    ///
    /// - `nanos > 0`: normal timed sample.
    /// - `nanos == 0`: coarse-timer zero-tick reading, amortized into the next positive sample.
    /// - `nanos < 0` (e.g. [`DUEL_UNMEASURED`]): unmeasured sample; see [`Self::record_unmeasured`].
    #[inline]
    pub fn record(&mut self, arm: DuelArm, units: f64, nanos: i64) {
        if !(units > 0.0 && units.is_finite()) {
            return;
        }
        if self.streak_active {
            if arm == self.streak.arm {
                self.record_streak(units, nanos);
            }
        } else if arm == self.chosen {
            self.record_running(units, nanos);
        }
    }

    /// Discards a timed sample for `arm` without feeding its cost estimate or accumulating
    /// coarse-timer zero-nanosecond units (used for nested-duel composition while an inner duel is
    /// still warming up or exploring).
    #[inline]
    pub fn record_unmeasured(&mut self, arm: DuelArm) {
        self.record(arm, 1.0, DUEL_UNMEASURED);
    }

    /// Nested-duel helper: records `(arm, units, nanos)` when `inner_settled` is `true`, and calls
    /// [`Self::record_unmeasured`] while the inner duel is unsettled so inner exploration streaks
    /// do not bias the outer duel.
    #[inline]
    pub fn record_if_settled(&mut self, arm: DuelArm, units: f64, nanos: i64, inner_settled: bool) {
        if inner_settled {
            self.record(arm, units, nanos);
        } else {
            self.record_unmeasured(arm);
        }
    }

    /// Return the currently estimated nanoseconds per work unit for `arm`, if known.
    #[must_use]
    pub const fn estimated_nanos_per_unit(&self, arm: DuelArm) -> Option<f64> {
        let state = &self.arms[arm.index()];
        if state.known {
            Some(state.nanos_per_unit)
        } else {
            None
        }
    }

    /// Return the currently preferred [`DuelArm`] (`DuelArm::First` before any streak runs).
    #[inline]
    #[must_use]
    pub const fn chosen_arm(&self) -> DuelArm {
        self.chosen
    }

    /// Return `true` once both arms have settled cost estimates and no exploration streak is active.
    #[inline]
    #[must_use]
    pub const fn is_settled(&self) -> bool {
        !self.streak_active && self.arms[0].known && self.arms[1].known
    }

    /// Return the total number of [`CostDuel::decide`] calls observed since creation or [`reset`](Self::reset).
    #[inline]
    #[must_use]
    pub const fn total_batches(&self) -> u64 {
        self.batches
    }

    /// Reset all cost estimates, backoffs, and streak counters back to a fresh unmeasured state
    /// (for example after an environment/phase transition invalidates prior tier costs).
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    #[inline]
    fn draw_stride(&mut self, budget_nanos: f64, batch_nanos: f64) -> u32 {
        let mean = (budget_nanos / batch_nanos.max(1.0)).clamp(1.0, f64::from(DUEL_MAX_STRIDE));
        let spread_u64 = f64_clamped_to_u64(2.0 * mean, 2.0, f64::from(2 * DUEL_MAX_STRIDE));
        let spread = (spread_u64 as u32).saturating_sub(1).max(1);
        self.random ^= self.random << XORSHIFT_A;
        self.random ^= self.random >> XORSHIFT_B;
        self.random ^= self.random << XORSHIFT_C;
        1 + self.random % spread
    }

    #[inline]
    fn streak_batch(&mut self, units: [f64; DUEL_ARMS]) -> DuelDecision {
        self.streak.units = Self::sanitize_units(units);
        if self.streak.untimed_left == 0 {
            return DuelDecision { arm: self.streak.arm, timed: true, settled: false };
        }
        self.streak.untimed_left -= 1;
        self.streak.untimed_batches += 1;
        DuelDecision { arm: self.streak.arm, timed: false, settled: false }
    }

    #[cold]
    fn reconsider(&mut self, prior: DuelArm, raw_units: [f64; DUEL_ARMS]) -> DuelDecision {
        let units = Self::sanitize_units(raw_units);
        if !self.arms[prior.index()].known {
            self.chosen = prior;
            return self.begin_streak(prior, units);
        }
        let second = prior.other();
        if !self.arms[second.index()].known {
            self.chosen = prior;
            return self.begin_streak(second, units);
        }
        let running = self.cheaper(units);
        if running != self.chosen {
            self.switch_arm(running, units);
        }
        if running != self.last_arm {
            self.resume();
        }
        let explore_at = self.cached_explore_at;
        if self.batches >= explore_at {
            return self.begin_streak(self.chosen.other(), units);
        }
        if self.batches >= self.next_timed_at {
            return DuelDecision { arm: self.chosen, timed: true, settled: true };
        }
        self.quiet_until = explore_at.min(self.next_timed_at).saturating_sub(1);
        DuelDecision { arm: self.chosen, timed: false, settled: true }
    }

    #[cold]
    fn switch_arm(&mut self, next: DuelArm, units: [f64; DUEL_ARMS]) {
        let kept = self.kept_by_cheapest_group(units);
        let left = &mut self.arms[self.chosen.index()];
        left.sampled_at = self.batches;
        left.recheck = kept;
        let taking_over = &mut self.arms[next.index()];
        taking_over.backoff = 0;
        taking_over.recheck = false;
        self.chosen = next;
        self.sync_fast_npu();
        self.refresh_cached_explore_at();
        self.running = RunningGroups::default();
        self.clear_pending_zero();
    }

    fn kept_by_cheapest_group(&self, units: [f64; DUEL_ARMS]) -> bool {
        if self.running.count < DUEL_MIN_RUNNING_GROUPS {
            return false;
        }
        let mut cheapest_npu = f64::INFINITY;
        for group in &self.running.closed[..self.running.count] {
            cheapest_npu = cheapest_npu.min(group.nanos_per_unit());
        }
        self.predicted(self.chosen.other(), units) * DUEL_SWITCH_MARGIN
            >= cheapest_npu * units[self.chosen.index()]
    }

    fn resume(&mut self) {
        self.last_arm = self.chosen;
        let chosen_batch_nanos = self.arms[self.chosen.index()].batch_nanos.max(1.0);
        let cold_batches = ceil_positive_f64(COLD_NANOS_F64 / chosen_batch_nanos);
        self.next_timed_at =
            self.batches.saturating_add(f64_clamped_to_u64(cold_batches, 1.0, MAX_EXPLORE_WAIT));
        self.running_stride = 1;
        self.clear_pending_zero();
    }

    fn begin_streak(&mut self, arm: DuelArm, units: [f64; DUEL_ARMS]) -> DuelDecision {
        self.quiet_until = 0;
        self.streak_active = true;
        self.streak = Streak { arm, units, ..Streak::default() };
        self.last_arm = arm;
        self.clear_pending_zero();
        DuelDecision { arm, timed: true, settled: false }
    }

    #[cold]
    fn record_streak(&mut self, units: f64, nanos: i64) {
        if nanos < 0 {
            self.streak.untimed_batches = 0;
            return;
        }
        if nanos == 0 {
            self.accumulate_zero_sample(units, 1);
            return;
        }
        let (effective_units, sample_count, _) = self.consume_pending_zero(units, 1);
        let batch_nanos = nanos as f64;
        let per_batch_nanos = batch_nanos / f64::from(sample_count);
        let group_idx_u64 = if self.streak.nanos < STREAK_GROUP_NANOS_F64 {
            0
        } else {
            f64_clamped_to_u64(self.streak.nanos / STREAK_GROUP_NANOS_F64, 1.0, 7.0)
        };
        let group_idx = (group_idx_u64 as usize).min(DUEL_STREAK_GROUPS - 1);
        if !self.streak.groups[group_idx].add_amortized(effective_units, batch_nanos, sample_count)
        {
            self.streak.untimed_batches = 0;
            return;
        }
        self.streak.best = self.streak.best.min(batch_nanos / effective_units);
        self.streak.nanos += batch_nanos + per_batch_nanos * f64::from(self.streak.untimed_batches);
        self.streak.samples += 1;
        self.streak.untimed_batches = 0;
        self.streak.untimed_left = self.draw_stride(DUEL_STREAK_TIMING_NANOS, per_batch_nanos) - 1;
        if self.streak.samples < DUEL_STREAK_SAMPLES {
            return;
        }
        if self.streak.samples >= DUEL_MAX_STREAK_SAMPLES
            || self.lost_early()
            || self.streak.nanos >= ENTRY_NANOS_F64
        {
            self.end_streak();
        }
    }

    fn record_running(&mut self, units: f64, nanos: i64) {
        let stride = self.running_stride;
        let chosen_idx = self.chosen.index();
        let chosen_batch_nanos = self.arms[chosen_idx].batch_nanos;
        self.running_stride = self.draw_stride(DUEL_TIMING_BUDGET_NANOS, chosen_batch_nanos);
        self.next_timed_at = self.batches.saturating_add(u64::from(self.running_stride));
        if nanos < 0 {
            self.rearm_quiet_until();
            return;
        }
        if nanos == 0 {
            self.accumulate_zero_sample(units, stride);
            self.rearm_quiet_until();
            return;
        }
        let (effective_units, sample_count, total_strides) =
            self.consume_pending_zero(units, stride);
        let batch_nanos = nanos as f64;
        let per_batch_nanos = batch_nanos / f64::from(sample_count);
        self.running.open.add_amortized(effective_units, batch_nanos, sample_count);
        self.running.open_span +=
            per_batch_nanos.min(DUEL_COLD_FACTOR * chosen_batch_nanos) * (total_strides as f64);
        if self.running.open_span >= RUNNING_GROUP_NANOS_F64 {
            self.running.closed[self.running.next] = self.running.open;
            self.running.next = (self.running.next + 1) % DUEL_RUNNING_GROUPS;
            self.running.count = (self.running.count + 1).min(DUEL_RUNNING_GROUPS);
            self.running.open = Group::default();
            self.running.open_span = 0.0;
            if self.running.count >= DUEL_MIN_RUNNING_GROUPS {
                Self::set_from_groups(
                    &self.running.closed[..self.running.count],
                    &mut self.arms[chosen_idx],
                );
                self.arm_npu[chosen_idx] = self.arms[chosen_idx].nanos_per_unit;
                self.sync_fast_npu();
                self.refresh_cached_explore_at();
            }
        }
        self.rearm_quiet_until();
    }

    #[inline]
    fn cheaper(&self, units: [f64; DUEL_ARMS]) -> DuelArm {
        let other = self.chosen.other();
        if self.predicted(other, units) * DUEL_SWITCH_MARGIN < self.predicted(self.chosen, units) {
            other
        } else {
            self.chosen
        }
    }

    #[inline]
    fn predicted(&self, arm: DuelArm, units: [f64; DUEL_ARMS]) -> f64 {
        self.arm_npu[arm.index()] * units[arm.index()]
    }

    fn explore_at(&self) -> u64 {
        let other = &self.arms[self.chosen.other().index()];
        let running_batch_nanos = self.arms[self.chosen.index()].batch_nanos.max(1.0);
        if other.recheck {
            return other
                .sampled_at
                .saturating_add(Self::wait_batches(RECHECK_NANOS_F64 / running_batch_nanos));
        }
        let exploration_nanos = ENTRY_NANOS_F64
            .max(f64::from(DUEL_STREAK_SAMPLES) * other.batch_nanos)
            + COLD_NANOS_F64;
        let base_wait =
            Self::wait_batches(DUEL_EXPLORE_BUDGET * exploration_nanos / running_batch_nanos);
        let scaled_wait = base_wait.checked_shl(other.backoff).unwrap_or(u64::MAX);
        other.sampled_at.saturating_add(scaled_wait)
    }

    #[inline]
    fn wait_batches(batches: f64) -> u64 {
        f64_clamped_to_u64(batches, DUEL_MIN_EXPLORE_WAIT, MAX_EXPLORE_WAIT)
    }

    fn lost_early(&self) -> bool {
        if self.streak.arm == self.chosen {
            return false;
        }
        self.streak.best * self.streak.units[self.streak.arm.index()]
            > DUEL_COLD_FACTOR * self.predicted(self.chosen, self.streak.units)
    }

    #[cold]
    fn end_streak(&mut self) {
        self.streak_active = false;
        self.clear_pending_zero();
        let streak_arm = self.streak.arm;
        let streak_units = self.streak.units;
        let mut timed = [Group::default(); DUEL_STREAK_GROUPS];
        let mut count = 0usize;
        for group in &self.streak.groups {
            if group.samples != 0 {
                timed[count] = *group;
                count += 1;
            }
        }
        if count == 0 {
            return;
        }
        let warm = self.first_warm_group(&timed[..count]);
        let explored = self.arms[streak_arm.index()].known && streak_arm != self.chosen;
        {
            let idx = streak_arm.index();
            let cost = &mut self.arms[idx];
            cost.sampled_at = self.batches;
            Self::set_from_groups(&timed[warm..count], cost);
            cost.known = true;
            cost.recheck = false;
            self.arm_npu[idx] = cost.nanos_per_unit;
            self.sync_fast_npu();
        }
        if explored {
            let lost = self.predicted(streak_arm, streak_units) * DUEL_SWITCH_MARGIN
                >= self.predicted(self.chosen, streak_units);
            let cost = &mut self.arms[streak_arm.index()];
            cost.backoff = if lost { (cost.backoff + 1).min(DUEL_MAX_BACKOFF) } else { 0 };
        }
        self.refresh_cached_explore_at();
    }

    fn first_warm_group(&self, groups: &[Group]) -> usize {
        let first_idx =
            groups.iter().position(|g| g.best <= DUEL_WARM_FACTOR * self.streak.best).unwrap_or(0);
        let median = Self::median_of(&groups[first_idx..], Group::nanos_per_unit);
        let rel_idx = groups[first_idx..]
            .iter()
            .position(|g| g.nanos_per_unit() <= DUEL_WARM_MEAN_FACTOR * median)
            .unwrap_or(0);
        first_idx + rel_idx
    }

    fn set_from_groups(groups: &[Group], cost: &mut ArmCost) {
        cost.nanos_per_unit = Self::median_of(groups, Group::nanos_per_unit);
        cost.batch_nanos = Self::median_of(groups, Group::batch_nanos);
    }

    fn median_of(groups: &[Group], measure: fn(&Group) -> f64) -> f64 {
        debug_assert!(!groups.is_empty());
        debug_assert!(groups.len() <= DUEL_STREAK_GROUPS);
        let count = groups.len();
        let mut values = [0.0f64; DUEL_STREAK_GROUPS];
        for (idx, group) in groups.iter().enumerate() {
            let val = measure(group);
            let mut pos = idx;
            while pos > 0 && values[pos - 1].total_cmp(&val).is_gt() {
                values[pos] = values[pos - 1];
                pos -= 1;
            }
            values[pos] = val;
        }
        let middle = count / 2;
        if count % 2 == 1 {
            values[middle]
        } else {
            f64::midpoint(values[middle - 1], values[middle])
        }
    }
}

/// Lazily allocated table of `N` [`CostDuel`] instances (`[Option<Box<CostDuel>>; N]`)
/// so unvisited size/selectivity bands do not dirty L1D cache lines on initialization.
#[derive(Debug)]
pub struct CostDuels<const N: usize> {
    duels: [Option<Box<CostDuel>>; N],
}

impl<const N: usize> Default for CostDuels<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> CostDuels<N> {
    /// Create an empty lazy table of `N` duel slots (`0` heap allocations at construction).
    #[must_use]
    pub const fn new() -> Self {
        Self { duels: [const { None }; N] }
    }

    /// Return a shared reference to the [`CostDuel`] for `class_idx` if initialized and in bounds.
    #[inline]
    #[must_use]
    pub fn get(&self, class_idx: usize) -> Option<&CostDuel> {
        self.duels.get(class_idx)?.as_deref()
    }

    /// Return a mutable reference to the [`CostDuel`] for `class_idx`, lazily allocating it on
    /// first touch, or `None` if `class_idx >= N`.
    #[inline]
    pub fn try_get_or_insert(&mut self, class_idx: usize) -> Option<&mut CostDuel> {
        Some(self.duels.get_mut(class_idx)?.get_or_insert_with(|| Box::new(CostDuel::new())))
    }

    /// Return a mutable reference to the [`CostDuel`] for `class_idx`, lazily allocating it on first touch.
    ///
    /// # Panics
    /// Panics if `class_idx >= N`.
    #[inline]
    pub fn get_or_insert(&mut self, class_idx: usize) -> &mut CostDuel {
        self.duels[class_idx].get_or_insert_with(|| Box::new(CostDuel::new()))
    }
}

#[cfg(test)]
mod tests;
