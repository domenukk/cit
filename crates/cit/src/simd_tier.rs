//! Process-wide and thread-scoped SIMD capability tier detection and proof-carrying tokens.
//!
//! Probes the host CPU once per process via `OnceLock`, supports both process-wide and
//! race-free thread-local tier capping (with panic-safe RAII [`TierCapGuard`] via
//! [`scoped_tier_cap`]), and mints zero-cost [`TierToken`] proofs at initialization or compile time
//! so hot helper loops avoid repeated atomic or CPUID probes.
//!
//! Caps can **only** lower the effective tier below [`host_tier`]; they can never enable
//! instructions unsupported by the running hardware.
#![forbid(unsafe_code)]

#[cfg(feature = "std")]
use core::cell::Cell;
#[cfg(not(feature = "std"))]
use core::sync::atomic::AtomicUsize;
use core::sync::atomic::{AtomicU8, Ordering};

use crate::sync::OnceLock;
#[cfg(not(feature = "std"))]
use crate::sync::{FxBuildHasher, HashMap, Mutex};

/// Totally ordered SIMD vector capability tier across `cit`'s supported target matrix
/// (`x86_64`, `aarch64`, `riscv64`, `s390x`, and `wasm32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum SimdTier {
    /// Scalar baseline only — disables all wide-vector and BMI2 helper paths.
    Scalar = 0,
    /// 128-bit baseline vector tier (`x86_64` SSE2, `aarch64` NEON, `riscv64` `V`, `s390x`
    /// `vector`, or `wasm32` `simd128`).
    Simd128 = 1,
    /// 256-bit `x86_64` AVX/AVX2 tier (also permits BMI2 when present on the host).
    Avx2 = 2,
    /// 512-bit `x86_64` AVX-512 tier (`AVX2` plus `AVX-512 F/CD/BW/DQ/VL` all guaranteed).
    Avx512 = 3,
}

impl SimdTier {
    /// Every [`SimdTier`] in strictly ascending order.
    pub const ALL: [Self; 4] = [Self::Scalar, Self::Simd128, Self::Avx2, Self::Avx512];

    /// Highest tier, used as the uncapped sentinel.
    pub const MAX: Self = Self::Avx512;

    /// Stable lowercase identifier suitable for flags, logs, and benchmark reports.
    #[inline]
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Simd128 => "simd128",
            Self::Avx2 => "avx2",
            Self::Avx512 => "avx512",
        }
    }

    /// Numeric discriminant of this tier (`0` scalar, `1` simd128, `2` avx2, `3` avx512).
    #[inline]
    #[must_use]
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// Parses a numeric tier code; returns `None` for any value outside [`Self::ALL`].
    #[inline]
    #[must_use]
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::Scalar),
            1 => Some(Self::Simd128),
            2 => Some(Self::Avx2),
            3 => Some(Self::Avx512),
            _ => None,
        }
    }

    /// Parses a tier name matching [`Self::name`].
    #[inline]
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "scalar" => Some(Self::Scalar),
            "simd128" => Some(Self::Simd128),
            "avx2" => Some(Self::Avx2),
            "avx512" => Some(Self::Avx512),
            _ => None,
        }
    }

    /// Fail-closed decoder used for atomic storage: any unknown byte maps to [`Self::Scalar`].
    #[inline]
    const fn from_repr(repr: u8) -> Self {
        match repr {
            0 => Self::Scalar,
            1 => Self::Simd128,
            2 => Self::Avx2,
            3 => Self::Avx512,
            _ => Self::Scalar,
        }
    }
}

/// Returns the highest [`SimdTier`] supported by the running host CPU, probed once per process.
#[must_use]
pub fn host_tier() -> SimdTier {
    static HOST_TIER: OnceLock<SimdTier> = OnceLock::new();
    *HOST_TIER.get_or_init(detect_host_tier)
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
fn detect_host_tier() -> SimdTier {
    let has_avx2 = std::is_x86_feature_detected!("avx2");
    let has_avx512 = has_avx2
        && std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512cd")
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("avx512dq")
        && std::is_x86_feature_detected!("avx512vl");
    if has_avx512 {
        SimdTier::Avx512
    } else if has_avx2 {
        SimdTier::Avx2
    } else if std::is_x86_feature_detected!("sse2") {
        SimdTier::Simd128
    } else {
        SimdTier::Scalar
    }
}

#[cfg(all(not(feature = "std"), target_arch = "x86_64"))]
fn detect_host_tier() -> SimdTier {
    let has_avx2 = cfg!(target_feature = "avx2");
    let has_avx512 = has_avx2
        && cfg!(target_feature = "avx512f")
        && cfg!(target_feature = "avx512cd")
        && cfg!(target_feature = "avx512bw")
        && cfg!(target_feature = "avx512dq")
        && cfg!(target_feature = "avx512vl");
    if has_avx512 {
        SimdTier::Avx512
    } else if has_avx2 {
        SimdTier::Avx2
    } else if cfg!(target_feature = "sse2") {
        SimdTier::Simd128
    } else {
        SimdTier::Scalar
    }
}

#[cfg(all(feature = "std", target_arch = "aarch64"))]
fn detect_host_tier() -> SimdTier {
    if std::arch::is_aarch64_feature_detected!("neon") {
        SimdTier::Simd128
    } else {
        SimdTier::Scalar
    }
}

#[cfg(all(not(feature = "std"), target_arch = "aarch64"))]
fn detect_host_tier() -> SimdTier {
    if cfg!(target_feature = "neon") {
        SimdTier::Simd128
    } else {
        SimdTier::Scalar
    }
}

#[cfg(target_arch = "riscv64")]
fn detect_host_tier() -> SimdTier {
    if cfg!(target_feature = "v") {
        SimdTier::Simd128
    } else {
        SimdTier::Scalar
    }
}

#[cfg(target_arch = "s390x")]
fn detect_host_tier() -> SimdTier {
    if cfg!(target_feature = "vector") {
        SimdTier::Simd128
    } else {
        SimdTier::Scalar
    }
}

#[cfg(target_arch = "wasm32")]
fn detect_host_tier() -> SimdTier {
    if cfg!(target_feature = "simd128") {
        SimdTier::Simd128
    } else {
        SimdTier::Scalar
    }
}

#[cfg(not(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x",
    target_arch = "wasm32"
)))]
fn detect_host_tier() -> SimdTier {
    SimdTier::Scalar
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
fn host_has_avx512_vpopcntdq() -> bool {
    static HOST_VPOPCNTDQ: OnceLock<bool> = OnceLock::new();
    *HOST_VPOPCNTDQ.get_or_init(|| std::is_x86_feature_detected!("avx512vpopcntdq"))
}

#[cfg(all(not(feature = "std"), target_arch = "x86_64"))]
const fn host_has_avx512_vpopcntdq() -> bool {
    cfg!(target_feature = "avx512vpopcntdq")
}

#[cfg(not(target_arch = "x86_64"))]
const fn host_has_avx512_vpopcntdq() -> bool {
    false
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
fn host_has_bmi2() -> bool {
    static HOST_BMI2: OnceLock<bool> = OnceLock::new();
    *HOST_BMI2.get_or_init(|| std::is_x86_feature_detected!("bmi2"))
}

#[cfg(all(not(feature = "std"), target_arch = "x86_64"))]
const fn host_has_bmi2() -> bool {
    cfg!(target_feature = "bmi2")
}

#[cfg(not(target_arch = "x86_64"))]
const fn host_has_bmi2() -> bool {
    false
}

static PROCESS_TIER_CAP: AtomicU8 = AtomicU8::new(SimdTier::MAX as u8);

#[cfg(feature = "std")]
std::thread_local! {
    static THREAD_TIER_CAP: Cell<SimdTier> = const { Cell::new(SimdTier::MAX) };
}

#[cfg(not(feature = "std"))]
static NOSTD_FALLBACK_TIER_CAP: AtomicU8 = AtomicU8::new(SimdTier::MAX as u8);
#[cfg(not(feature = "std"))]
static ACTIVE_NOSTD_THREAD_CAPS: AtomicUsize = AtomicUsize::new(0);
#[cfg(not(feature = "std"))]
static NOSTD_THREAD_TIER_CAPS: OnceLock<Mutex<HashMap<u64, SimdTier>>> = OnceLock::new();

#[cfg(not(feature = "std"))]
fn nostd_get_thread_cap() -> SimdTier {
    let tag = crate::platform::current_thread_tag();
    if tag == 0 {
        return SimdTier::from_repr(NOSTD_FALLBACK_TIER_CAP.load(Ordering::Relaxed));
    }
    if ACTIVE_NOSTD_THREAD_CAPS.load(Ordering::Acquire) == 0 {
        return SimdTier::MAX;
    }
    NOSTD_THREAD_TIER_CAPS.get().and_then(|m| m.lock().get(&tag).copied()).unwrap_or(SimdTier::MAX)
}

#[cfg(not(feature = "std"))]
fn nostd_replace_thread_cap(cap: SimdTier) -> SimdTier {
    let tag = crate::platform::current_thread_tag();
    if tag == 0 {
        return SimdTier::from_repr(NOSTD_FALLBACK_TIER_CAP.swap(cap.code(), Ordering::Relaxed));
    }
    if cap == SimdTier::MAX && ACTIVE_NOSTD_THREAD_CAPS.load(Ordering::Acquire) == 0 {
        return SimdTier::MAX;
    }
    let map =
        NOSTD_THREAD_TIER_CAPS.get_or_init(|| Mutex::new(HashMap::with_hasher(FxBuildHasher)));
    let mut guard = map.lock();
    if cap == SimdTier::MAX {
        if let Some(prev) = guard.remove(&tag) {
            ACTIVE_NOSTD_THREAD_CAPS.fetch_sub(1, Ordering::Release);
            prev
        } else {
            SimdTier::MAX
        }
    } else if let Some(prev) = guard.insert(tag, cap) {
        prev
    } else {
        ACTIVE_NOSTD_THREAD_CAPS.fetch_add(1, Ordering::Release);
        SimdTier::MAX
    }
}

/// Returns the current process-wide [`SimdTier`] ceiling.
#[inline]
#[must_use]
pub fn process_tier_cap() -> SimdTier {
    SimdTier::from_repr(PROCESS_TIER_CAP.load(Ordering::Relaxed))
}

/// Sets the process-wide [`SimdTier`] ceiling. Passing [`SimdTier::MAX`] removes the process cap.
#[inline]
pub fn set_process_tier_cap(cap: SimdTier) {
    PROCESS_TIER_CAP.store(cap.code(), Ordering::Relaxed);
}

/// Returns the active [`SimdTier`] cap on the calling thread (`min(thread_cap, process_cap)`).
#[inline]
#[must_use]
pub fn tier_cap() -> SimdTier {
    let proc_cap = process_tier_cap();
    #[cfg(feature = "std")]
    {
        THREAD_TIER_CAP.with(|cell| cell.get().min(proc_cap))
    }
    #[cfg(not(feature = "std"))]
    {
        nostd_get_thread_cap().min(proc_cap)
    }
}

/// Sets the calling thread's [`SimdTier`] ceiling without affecting parallel threads. Passing
/// [`SimdTier::MAX`] removes the thread cap.
#[inline]
pub fn set_tier_cap(cap: SimdTier) {
    #[cfg(feature = "std")]
    {
        THREAD_TIER_CAP.with(|cell| cell.set(cap));
    }
    #[cfg(not(feature = "std"))]
    {
        let _ = nostd_replace_thread_cap(cap);
    }
}

/// Panic-safe RAII guard restoring the calling thread's prior [`SimdTier`] cap on drop.
#[derive(Debug)]
#[must_use = "dropping TierCapGuard immediately restores the previous thread tier cap"]
pub struct TierCapGuard {
    previous: SimdTier,
}

impl Drop for TierCapGuard {
    fn drop(&mut self) {
        set_tier_cap(self.previous);
    }
}

/// Sets the calling thread's [`SimdTier`] ceiling to `cap` for the lifetime of the returned
/// [`TierCapGuard`], restoring the previous thread cap even on unwind.
#[inline]
pub fn scoped_tier_cap(cap: SimdTier) -> TierCapGuard {
    #[cfg(feature = "std")]
    let previous = THREAD_TIER_CAP.with(|cell| cell.replace(cap));
    #[cfg(not(feature = "std"))]
    let previous = nostd_replace_thread_cap(cap);
    TierCapGuard { previous }
}

/// Returns the effective [`SimdTier`] on the calling thread: `min(host_tier(), tier_cap())`.
#[inline]
#[must_use]
pub fn effective_tier() -> SimdTier {
    host_tier().min(tier_cap())
}

/// Proof token minted exclusively by [`tier_token`] capturing the active, host-verified SIMD
/// capabilities at a single point in time. Because caps can only lower capabilities below what the
/// CPU supports, a minted token stays valid for the lifetime of the process.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TierToken {
    tier: SimdTier,
    avx512_vpopcntdq: bool,
    bmi2: bool,
    neon: bool,
    wasm_simd128: bool,
    riscv_v: bool,
    s390x_vector: bool,
}

impl TierToken {
    /// Effective [`SimdTier`] attested by this token.
    #[inline]
    #[must_use]
    pub const fn tier(self) -> SimdTier {
        self.tier
    }

    /// Returns `true` when at least [`SimdTier::Simd128`] is permitted.
    #[inline]
    #[must_use]
    pub const fn has_simd128(self) -> bool {
        (self.tier as u8) >= (SimdTier::Simd128 as u8)
    }

    /// Returns `true` when `x86_64` 256-bit AVX2 kernels may execute.
    #[inline]
    #[must_use]
    pub const fn has_avx2(self) -> bool {
        cfg!(target_arch = "x86_64") && (self.tier as u8) >= (SimdTier::Avx2 as u8)
    }

    /// Returns `true` when `x86_64` 512-bit AVX-512 (`F/CD/BW/DQ/VL` + `AVX2`) kernels may execute.
    #[inline]
    #[must_use]
    pub const fn has_avx512(self) -> bool {
        cfg!(target_arch = "x86_64") && (self.tier as u8) >= (SimdTier::Avx512 as u8)
    }

    /// Returns `true` when `x86_64` `AVX512VPOPCNTDQ` is enabled alongside [`Self::has_avx512`].
    #[inline]
    #[must_use]
    pub const fn has_avx512_vpopcntdq(self) -> bool {
        self.avx512_vpopcntdq
    }

    /// Returns `true` when `x86_64` BMI2 (`pdep`/`pext`) is enabled under the active cap
    /// (`tier >= Avx2`).
    #[inline]
    #[must_use]
    pub const fn has_bmi2(self) -> bool {
        self.bmi2
    }

    /// Returns `true` when `aarch64` 128-bit NEON kernels may execute.
    #[inline]
    #[must_use]
    pub const fn has_neon(self) -> bool {
        self.neon
    }

    /// Returns `true` when `wasm32` `simd128` kernels may execute.
    #[inline]
    #[must_use]
    pub const fn has_wasm_simd128(self) -> bool {
        self.wasm_simd128
    }

    /// Returns `true` when `riscv64` vector (`V`) kernels may execute.
    #[inline]
    #[must_use]
    pub const fn has_riscv_v(self) -> bool {
        self.riscv_v
    }

    /// Returns `true` when `s390x` vector kernels may execute.
    #[inline]
    #[must_use]
    pub const fn has_s390x_vector(self) -> bool {
        self.s390x_vector
    }

    /// Returns `true` when any architecture's vector tier (`>= Simd128`) may execute.
    #[inline]
    #[must_use]
    pub const fn has_vector_tier(self) -> bool {
        self.has_simd128()
    }
}

/// Mints a [`TierToken`] reflecting the calling thread's current effective capabilities.
#[inline]
#[must_use]
pub fn tier_token() -> TierToken {
    let tier = effective_tier();
    let has_128 = tier >= SimdTier::Simd128;
    TierToken {
        tier,
        avx512_vpopcntdq: cfg!(target_arch = "x86_64")
            && tier >= SimdTier::Avx512
            && host_has_avx512_vpopcntdq(),
        bmi2: cfg!(target_arch = "x86_64") && tier >= SimdTier::Avx2 && host_has_bmi2(),
        neon: cfg!(target_arch = "aarch64") && has_128,
        wasm_simd128: cfg!(target_arch = "wasm32") && has_128,
        riscv_v: cfg!(target_arch = "riscv64") && has_128,
        s390x_vector: cfg!(target_arch = "s390x") && has_128,
    }
}

/// Dispatches to the highest architecture-specific SIMD arm attested by a [`TierToken`] (or
/// [`tier_token()`] when `token = ...;` is omitted), compiling each vector arm only on its
/// matching target architecture so callers avoid `#[cfg]` clutter at the call site.
///
/// Callers remain responsible for writing `unsafe` around any `#[target_feature]` function call.
#[macro_export]
macro_rules! dispatch_simd_tier {
    {
        avx512 => $avx512:expr,
        avx2 => $avx2:expr,
        neon => $neon:expr,
        $(wasm_simd128 => $wasm:expr,)?
        $(riscv_v => $riscv:expr,)?
        $(s390x_vector => $s390x:expr,)?
        scalar => $scalar:expr $(,)?
    } => {
        $crate::dispatch_simd_tier! {
            token = $crate::simd_tier::tier_token();
            avx512 => $avx512,
            avx2 => $avx2,
            neon => $neon,
            $(wasm_simd128 => $wasm,)?
            $(riscv_v => $riscv,)?
            $(s390x_vector => $s390x,)?
            scalar => $scalar,
        }
    };
    {
        token = $token:expr;
        avx512 => $avx512:expr,
        avx2 => $avx2:expr,
        neon => $neon:expr,
        $(wasm_simd128 => $wasm:expr,)?
        $(riscv_v => $riscv:expr,)?
        $(s390x_vector => $s390x:expr,)?
        scalar => $scalar:expr $(,)?
    } => {{
        let tok: $crate::simd_tier::TierToken = $token;
        #[cfg(target_arch = "x86_64")]
        let dispatched = match tok.tier() {
            $crate::simd_tier::SimdTier::Avx512 => $avx512,
            $crate::simd_tier::SimdTier::Avx2 => $avx2,
            $crate::simd_tier::SimdTier::Simd128 | $crate::simd_tier::SimdTier::Scalar => $scalar,
        };
        #[cfg(target_arch = "aarch64")]
        let dispatched = if tok.has_neon() { $neon } else { $scalar };
        #[cfg(target_arch = "wasm32")]
        let dispatched = $(if tok.has_wasm_simd128() { $wasm } else)? {
            let _unused = tok;
            $scalar
        };
        #[cfg(target_arch = "riscv64")]
        let dispatched = $(if tok.has_riscv_v() { $riscv } else)? {
            let _unused = tok;
            $scalar
        };
        #[cfg(target_arch = "s390x")]
        let dispatched = $(if tok.has_s390x_vector() { $s390x } else)? {
            let _unused = tok;
            $scalar
        };
        #[cfg(not(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "wasm32",
            target_arch = "riscv64",
            target_arch = "s390x"
        )))]
        let dispatched = {
            let _unused = tok;
            $scalar
        };
        dispatched
    }};
}

pub use crate::dispatch_simd_tier;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiers_are_ordered_round_trip_and_fail_closed() {
        assert!(SimdTier::Scalar < SimdTier::Simd128);
        assert!(SimdTier::Simd128 < SimdTier::Avx2);
        assert!(SimdTier::Avx2 < SimdTier::Avx512);
        for tier in SimdTier::ALL {
            assert_eq!(SimdTier::from_code(tier.code()), Some(tier));
            assert_eq!(SimdTier::from_name(tier.name()), Some(tier));
            assert_eq!(SimdTier::from_repr(tier.code()), tier);
        }
        assert_eq!(SimdTier::from_code(SimdTier::MAX.code() + 1), None);
        assert_eq!(SimdTier::from_name("unknown"), None);
        assert_eq!(SimdTier::from_repr(u8::MAX), SimdTier::Scalar);
    }

    #[test]
    fn thread_scoped_cap_only_lowers_and_restores_on_drop_and_panic() {
        let host = host_tier();
        assert_eq!(effective_tier(), host);
        for cap in SimdTier::ALL {
            let _guard = scoped_tier_cap(cap);
            let tok = tier_token();
            assert_eq!(tok.tier(), host.min(cap));
            assert_eq!(tok.has_vector_tier(), tok.tier() >= SimdTier::Simd128);
            if cap == SimdTier::Scalar {
                assert!(!tok.has_avx2() && !tok.has_avx512() && !tok.has_neon());
                assert!(!tok.has_avx512_vpopcntdq() && !tok.has_bmi2());
                let label = dispatch_simd_tier! {
                    token = tok;
                    avx512 => "avx512",
                    avx2 => "avx2",
                    neon => "neon",
                    wasm_simd128 => "wasm",
                    riscv_v => "rvv",
                    s390x_vector => "zvec",
                    scalar => "scalar",
                };
                assert_eq!(label, "scalar");
                let minimal = dispatch_simd_tier! {
                    token = tok;
                    avx512 => "avx512",
                    avx2 => "avx2",
                    neon => "neon",
                    scalar => "scalar",
                };
                assert_eq!(minimal, "scalar");
            }
        }
        assert_eq!(tier_cap(), SimdTier::MAX);

        let panicked = std::panic::catch_unwind(|| {
            let _guard = scoped_tier_cap(SimdTier::Scalar);
            assert_eq!(effective_tier(), SimdTier::Scalar);
            panic!("unwind test");
        });
        assert!(panicked.is_err());
        assert_eq!(tier_cap(), SimdTier::MAX);
    }

    #[test]
    fn thread_cap_is_isolated_across_parallel_threads() {
        let _guard = scoped_tier_cap(SimdTier::Scalar);
        assert_eq!(effective_tier(), SimdTier::Scalar);
        let other = std::thread::spawn(|| (tier_cap(), effective_tier())).join().expect("join");
        assert_eq!(other, (process_tier_cap(), host_tier().min(process_tier_cap())));
    }
}
