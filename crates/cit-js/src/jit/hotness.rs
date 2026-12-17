//! Adaptive Hot-Code Execution Profiler & Dynamic Tiering Engine
//!
//! Tracks invocation counters for functions and loop headers, promoting execution
//! from Tier 0 (Interpreter) to Tier 1 (Baseline JIT) and Tier 2 (Optimized SLH JIT) on demand.

use parking_lot::RwLock;
use rustc_hash::FxHashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// Compilation and execution tier levels in `cit-js`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum JitTier {
    /// Tier 0: Bytecode Interpretation (Cold code, < 100 invocations)
    Tier0Interpreter,
    /// Tier 1: Baseline JIT Compilation (Warm code, 100..1000 invocations)
    Tier1Baseline,
    /// Tier 2: Optimized Native SLH JIT with BCE (Hot code, > 1000 invocations)
    Tier2Optimized,
}

/// Default warm-tier (Tier-1) promotion threshold: the invocation/back-edge count
/// at which code is promoted from the interpreter to the baseline JIT. Exposed as a
/// named constant so downstream gates can reason about the warm band without
/// hardcoding a magic literal.
pub const DEFAULT_TIER1_THRESHOLD: usize = 100;
/// Default hot-tier (Tier-2) promotion threshold: the invocation count at which
/// code is promoted from the baseline JIT to the optimizing JIT.
pub const DEFAULT_TIER2_THRESHOLD: usize = 1000;

/// Maximum distinct units tracked in [`HotnessTracker`] maps to prevent unbounded heap growth.
pub const MAX_TRACKED_UNITS: usize = 16_384;

/// Atomically increments `counter` without wrapping past `usize::MAX` (prevents 32-bit wasm
/// wrap-around back to cold tier or debug-mode overflow panics).
#[inline]
pub(crate) fn saturating_increment(counter: &AtomicUsize) -> usize {
    let mut cur = counter.load(Ordering::Relaxed);
    loop {
        let next = cur.saturating_add(1);
        if next == cur {
            return cur;
        }
        match counter.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return next,
            Err(actual) => cur = actual,
        }
    }
}

/// Dynamic Hot-Code Profiler and Threshold Tracker
pub struct HotnessTracker {
    counters: RwLock<FxHashMap<String, Arc<AtomicUsize>>>,
    id_counters: RwLock<FxHashMap<u64, Arc<AtomicUsize>>>,
    tier1_threshold: usize,
    tier2_threshold: usize,
}

impl Default for HotnessTracker {
    fn default() -> Self {
        Self::new(DEFAULT_TIER1_THRESHOLD, DEFAULT_TIER2_THRESHOLD)
    }
}

impl HotnessTracker {
    /// Creates a new `HotnessTracker` with customizable tiering thresholds.
    #[must_use]
    pub fn new(tier1_threshold: usize, tier2_threshold: usize) -> Self {
        Self {
            counters: RwLock::new(FxHashMap::default()),
            id_counters: RwLock::new(FxHashMap::default()),
            tier1_threshold,
            tier2_threshold,
        }
    }

    /// Increments the invocation counter for a numeric unit ID and returns its current `JitTier`.
    pub fn record_invocation_id(&self, id: u64) -> (usize, JitTier) {
        let (count, tier, _) = self.record_invocation_id_with_counter(id);
        (count, tier)
    }

    /// Increments the invocation counter for `id` and returns `(count, tier, counter_arc)`
    /// so hot-tier dispatch caches can increment the atomic counter directly without locks.
    pub(crate) fn record_invocation_id_with_counter(
        &self,
        id: u64,
    ) -> (usize, JitTier, Arc<AtomicUsize>) {
        let (current_count, counter) = {
            let read_lock = self.id_counters.read();
            if let Some(c) = read_lock.get(&id) {
                let next = saturating_increment(c);
                (next, Arc::clone(c))
            } else {
                drop(read_lock);
                let mut write_lock = self.id_counters.write();
                if let Some(c) = write_lock.get(&id) {
                    let next = saturating_increment(c);
                    (next, Arc::clone(c))
                } else if write_lock.len() >= MAX_TRACKED_UNITS {
                    (1, Arc::new(AtomicUsize::new(1)))
                } else {
                    let c = write_lock.entry(id).or_insert_with(|| Arc::new(AtomicUsize::new(0)));
                    let next = saturating_increment(c);
                    (next, Arc::clone(c))
                }
            }
        };

        let tier = self.determine_tier(current_count);
        (current_count, tier, counter)
    }

    /// Increments the invocation counter for a target function and returns its current `JitTier`.
    /// Uses lock-free atomic increment to minimize thread lock contention.
    pub fn record_invocation(&self, fn_name: &str) -> (usize, JitTier) {
        let current_count = {
            let read_lock = self.counters.read();
            if let Some(c) = read_lock.get(fn_name) {
                saturating_increment(c)
            } else {
                drop(read_lock);
                let mut write_lock = self.counters.write();
                if let Some(c) = write_lock.get(fn_name) {
                    saturating_increment(c)
                } else if write_lock.len() >= MAX_TRACKED_UNITS {
                    1
                } else {
                    let c = write_lock
                        .entry(fn_name.to_string())
                        .or_insert_with(|| Arc::new(AtomicUsize::new(0)));
                    saturating_increment(c)
                }
            }
        };

        let tier = self.determine_tier(current_count);
        (current_count, tier)
    }

    /// Evaluates the appropriate `JitTier` for a given invocation count.
    #[must_use]
    pub fn determine_tier(&self, count: usize) -> JitTier {
        if count >= self.tier2_threshold {
            JitTier::Tier2Optimized
        } else if count >= self.tier1_threshold {
            JitTier::Tier1Baseline
        } else {
            JitTier::Tier0Interpreter
        }
    }

    /// Queries the current invocation count for a function.
    #[must_use]
    pub fn get_invocation_count(&self, fn_name: &str) -> usize {
        let map = self.counters.read();
        map.get(fn_name).map_or(0, |c| c.load(Ordering::Relaxed))
    }

    /// Returns true if the function has crossed the threshold into hot tier.
    #[must_use]
    pub fn is_hot(&self, fn_name: &str) -> bool {
        self.get_invocation_count(fn_name) >= self.tier1_threshold
    }

    /// Returns the invocation count threshold at which units promote to [`JitTier::Tier2Optimized`].
    #[inline]
    #[must_use]
    pub const fn tier2_threshold(&self) -> usize {
        self.tier2_threshold
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hotness_tier_transitions() {
        let tracker = HotnessTracker::new(5, 10);
        let fn_name = "test_loop";

        for i in 1..=4 {
            let (count, tier) = tracker.record_invocation(fn_name);
            assert_eq!(count, i);
            assert_eq!(tier, JitTier::Tier0Interpreter);
        }

        let (count, tier) = tracker.record_invocation(fn_name);
        assert_eq!(count, 5);
        assert_eq!(tier, JitTier::Tier1Baseline);
        assert!(tracker.is_hot(fn_name));

        for _ in 6..10 {
            tracker.record_invocation(fn_name);
        }

        let (count, tier) = tracker.record_invocation(fn_name);
        assert_eq!(count, 10);
        assert_eq!(tier, JitTier::Tier2Optimized);
    }
}
