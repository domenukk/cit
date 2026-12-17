//! Speculative Load Hardening: runtime index masking (M5).
//!
//! ## Threat model
//!
//! On a speculative mis-prediction of a bounds check, the CPU may transiently
//! execute a load with an out-of-bounds index. Even though the result is
//! architecturally discarded (the branch resolves correctly), the speculative
//! load can leave a trace in the cache that an attacker reads via a side channel
//! (Spectre v1). Process isolation (the OOP sandbox) is the PRIMARY defense —
//! an attacker who controls JS cannot observe the oracle process's cache — but
//! runtime index masking provides defense-in-depth for builds that opt in.
//!
//! ## Mechanism (what the backend actually emits)
//!
//! This module is a *policy* switch; the masking itself is emitted per-backend as
//! real machine instructions on the RUNTIME index register (there is no
//! compile-time `u32` masking — that would harden nothing). On x86-64, directly
//! after the unsigned bounds check `cmp index, len; jae bail`, the backend emits:
//!
//! ```text
//! sbb  scratch, scratch   ; scratch = -CF  (all-ones iff the in-bounds fall-through)
//! and  index,   scratch   ; a speculatively-OOB index is poisoned to 0
//! ```
//!
//! A conditional jump does not disturb the flags, so `CF` at the `sbb` still
//! reflects `index < len` from the `cmp`. On the architectural (correctly
//! predicted) path the mask is all-ones and the index is unchanged; on a
//! mis-speculated bounds check the CPU sees `CF == 0`, the mask is `0`, and the
//! transient load address collapses to the buffer base — no out-of-bounds cache
//! line is fetched. Because the mask consumes the flag the bounds branch left, the
//! backend also RETAINS the bounds check under `slh` even when the index was
//! proven in-bounds (an elided check leaves no branch/flag to ride on).
//!
//! ## Feature gating
//!
//! The transform is emitted only when the `slh` feature is enabled (default OFF).
//! When disabled, [`is_enabled`] is `false` and the backend emits byte-for-byte
//! its historic code (no mask, elision preserved): the architectural bounds check
//! alone is sufficient for correctness and the OOP sandbox prevents cross-process
//! Spectre exploitation, so masking is a pay-for-what-you-use hardening.

/// Returns whether SLH (speculative load hardening) is compiled in.
///
/// This is the single policy switch the backends consult to decide whether to
/// emit the runtime index mask (and to retain otherwise-elidable bounds checks).
/// It is a `const fn` so the off-path folds away with zero overhead.
#[must_use]
#[inline]
pub const fn is_enabled() -> bool {
    cfg!(feature = "slh")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_enabled_reflects_feature_flag() {
        // The policy switch must agree with the compiled-in feature exactly.
        assert_eq!(is_enabled(), cfg!(feature = "slh"));
    }
}
