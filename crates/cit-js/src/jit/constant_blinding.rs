//! Constant blinding for embedded immediates (M5).
//!
//! JIT-compiled code embeds constants (e.g. hash seeds, IC keys, small integers)
//! directly into the instruction stream. An attacker who controls a heap value
//! that flows through the JIT can craft an immediate that doubles as a useful
//! gadget (e.g. `syscall`, `int 0x80`, `jmp rsp`). Constant blinding defeats
//! this by XOR-encoding every emitted immediate with a random per-compilation key:
//!
//! ```text
//! emit(const ^ key);   // blinded: embedded bytes are unpredictable
//! …
//! xor reg, key         // unblind at runtime: reg = const
//! ```
//!
//! The attacker cannot control the blinded immediate without knowing `key`, which
//! is random per compile. The extra XOR is a single cycle of latency on modern
//! x86-64 / AArch64 — negligible.
//!
//! ## Feature gating
//!
//! This module is compiled unconditionally, but the blinding transform is only
//! applied when the `constant-blinding` feature is enabled (default ON). When
//! disabled, [`blind`] and [`unblind`] are identity (no-ops) so benchmarks can
//! measure the overhead cleanly.

use std::sync::atomic::{AtomicU64, Ordering};

/// Per-compilation blinding key. Initialized once at startup from OS entropy.
static BLINDING_KEY: AtomicU64 = AtomicU64::new(0);

/// Initializes the per-process blinding key from OS entropy. Called once during
/// JIT initialization. If `getrandom` fails, falls back to a time-seeded value
/// (non-zero to ensure at least some blinding).
///
/// This is idempotent: the first call sets the key, subsequent calls are no-ops
/// (the key is fixed for the process lifetime to allow reproducible unblinding).
pub fn init_blinding_key() {
    // Only set once (0 → random).
    if BLINDING_KEY.load(Ordering::Relaxed) != 0 {
        return;
    }
    let key = generate_key();
    // CAS: if another thread raced us, their key wins (both are random, fine).
    let _ = BLINDING_KEY.compare_exchange(0, key, Ordering::SeqCst, Ordering::Relaxed);
}

/// Returns the current blinding key, initializing it on first use.
///
/// The key is **self-initializing**: if it has not yet been seeded (still 0),
/// this seeds it from OS entropy before returning, so a live key is always
/// non-zero. This closes the previously-decorative gap where the key stayed 0
/// (blinding inert) whenever no explicit `init_blinding_key` call ran — which
/// was the case on the production compile path.
#[must_use]
pub fn blinding_key() -> u64 {
    let k = BLINDING_KEY.load(Ordering::Relaxed);
    if k != 0 {
        return k;
    }
    // Not yet seeded (e.g. compile path never called init explicitly): seed now.
    init_blinding_key();
    BLINDING_KEY.load(Ordering::Relaxed)
}

/// Returns the live blinding key when constant blinding is compiled in, or `None`
/// when the `constant-blinding` feature is disabled so callers emit constants in
/// the clear.
///
/// This is the single decision point the codegen backends consult: `Some(key)`
/// means "blind the embedded immediate with `key` and emit a runtime unblinding
/// XOR"; `None` means "emit the plaintext immediate". Because [`blinding_key`]
/// self-initializes, the returned key is always non-zero when the feature is on,
/// so blinding is genuinely active on every compile — never silently inert.
#[must_use]
pub fn active_key() -> Option<u64> {
    #[cfg(feature = "constant-blinding")]
    {
        Some(blinding_key())
    }
    #[cfg(not(feature = "constant-blinding"))]
    {
        None
    }
}

/// Blinds a 64-bit immediate for embedding in the instruction stream.
///
/// With the `constant-blinding` feature enabled: `value ^ key`.
/// With the feature disabled: identity (returns `value` unchanged).
#[must_use]
#[inline]
pub fn blind(value: u64) -> u64 {
    #[cfg(feature = "constant-blinding")]
    {
        value ^ blinding_key()
    }
    #[cfg(not(feature = "constant-blinding"))]
    {
        value
    }
}

/// Unblinds a blinded immediate at runtime.
///
/// With the `constant-blinding` feature enabled: `blinded ^ key`.
/// With the feature disabled: identity (returns `blinded` unchanged).
#[must_use]
#[inline]
pub fn unblind(blinded: u64) -> u64 {
    // XOR is its own inverse.
    blind(blinded)
}

/// Non-zero salt folded into any all-zero 32-bit half of a key so that BOTH the
/// 64-bit blinding projection (used for f64) and the low-32-bit projection (used
/// for i32) are always genuinely active — never a silent identity no-op.
const HALF_SALT: u32 = 0x9E37_79B9; // fractional bits of the golden ratio (non-zero)

/// Time-seeded fallback key used only when `getrandom` fails; still non-zero in
/// both halves after normalization.
const FALLBACK_MIX: u64 = 0xA5A5_A5A5_A5A5_A5A5;

/// Ensures neither 32-bit half of `k` is zero by folding in [`HALF_SALT`]. A key
/// with a zero half would make that width's blinding an identity transform, so we
/// forbid it. Preserves the entropy of any already-non-zero half.
fn force_both_halves_nonzero(k: u64) -> u64 {
    let mut hi = (k >> 32) as u32;
    let mut lo = k as u32;
    if hi == 0 {
        hi = HALF_SALT;
    }
    if lo == 0 {
        lo = HALF_SALT;
    }
    (u64::from(hi) << 32) | u64::from(lo)
}

/// Generate a random key (with both 32-bit halves non-zero) from the OS CSPRNG
/// (`getrandom` on Linux/Android/Solaris/illumos, `arc4random_buf` on Apple/BSD,
/// `BCryptGenRandom` on Windows), falling back only if the OS call fails.
fn generate_key() -> u64 {
    #[cfg(any(
        target_os = "linux",
        target_os = "android",
        target_os = "illumos",
        target_os = "solaris"
    ))]
    {
        let mut buf = [0u8; 8];
        // SAFETY: `getrandom` writes random bytes into `buf`; the pointer and length
        // are valid and flags=0 requests blocking OS CSPRNG entropy.
        let ret = unsafe {
            extern "C" {
                fn getrandom(buf: *mut u8, buflen: usize, flags: std::os::raw::c_uint) -> isize;
            }
            getrandom(buf.as_mut_ptr(), buf.len(), 0)
        };
        if ret == 8 {
            let k = u64::from_ne_bytes(buf);
            if k != 0 {
                return force_both_halves_nonzero(k);
            }
        }
    }
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly",
        target_os = "freebsd"
    ))]
    {
        let mut buf = [0u8; 8];
        // SAFETY: `arc4random_buf` is the OS CSPRNG on Apple/BSD targets and writes `buf.len()`
        // valid bytes into `buf`.
        unsafe {
            extern "C" {
                fn arc4random_buf(buf: *mut core::ffi::c_void, nbytes: usize);
            }
            arc4random_buf(buf.as_mut_ptr().cast(), buf.len());
        }
        let k = u64::from_ne_bytes(buf);
        if k != 0 {
            return force_both_halves_nonzero(k);
        }
    }
    #[cfg(target_os = "windows")]
    {
        const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;
        let mut buf = [0u8; 8];
        // SAFETY: `BCryptGenRandom` writes `buf.len()` bytes from the OS CSPRNG into `buf`.
        let status = unsafe {
            #[link(name = "bcrypt")]
            extern "system" {
                fn BCryptGenRandom(
                    h_algorithm: *mut core::ffi::c_void,
                    pb_buffer: *mut u8,
                    cb_buffer: u32,
                    dw_flags: u32,
                ) -> i32;
            }
            BCryptGenRandom(
                core::ptr::null_mut(),
                buf.as_mut_ptr(),
                buf.len() as u32,
                BCRYPT_USE_SYSTEM_PREFERRED_RNG,
            )
        };
        if status == 0 {
            let k = u64::from_ne_bytes(buf);
            if k != 0 {
                return force_both_halves_nonzero(k);
            }
        }
    }
    #[cfg(not(target_family = "wasm"))]
    {
        // Fallback: mix current time and stack address only if the OS CSPRNG failed.
        let t = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let stack_ent = (&raw const t as usize as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let k = (t as u64) ^ ((t >> 64) as u64) ^ stack_ent ^ FALLBACK_MIX;
        force_both_halves_nonzero(k)
    }
    #[cfg(target_family = "wasm")]
    {
        let addr = (&raw const BLINDING_KEY as usize as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        force_both_halves_nonzero(addr ^ FALLBACK_MIX)
    }
}

/// Blinds a 32-bit immediate. Truncates the blinding key to 32 bits.
#[must_use]
#[inline]
pub fn blind_u32(value: u32) -> u32 {
    #[cfg(feature = "constant-blinding")]
    {
        value ^ (blinding_key() as u32)
    }
    #[cfg(not(feature = "constant-blinding"))]
    {
        value
    }
}

/// Unblinds a 32-bit blinded immediate.
#[must_use]
#[inline]
pub fn unblind_u32(blinded: u32) -> u32 {
    blind_u32(blinded)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn init_produces_nonzero_key() {
        init_blinding_key();
        let k = blinding_key();
        // After init, the key must be non-zero (it was generated from entropy
        // or the time-based fallback, both of which guarantee non-zero).
        assert_ne!(k, 0, "blinding key must be non-zero after init");
    }

    #[test]
    fn blind_unblind_roundtrip() {
        init_blinding_key();
        let values = [0u64, 1, 42, u64::MAX, 0xDEAD_BEEF, 0x1234_5678_9ABC_DEF0];
        for &v in &values {
            let blinded = blind(v);
            let recovered = unblind(blinded);
            assert_eq!(recovered, v, "blind/unblind roundtrip must be identity for {v:#x}");
        }
    }

    #[test]
    fn blind_unblind_u32_roundtrip() {
        init_blinding_key();
        let values = [0u32, 1, 42, u32::MAX, 0xDEAD_BEEF, 0x1234_5678];
        for &v in &values {
            let blinded = blind_u32(v);
            let recovered = unblind_u32(blinded);
            assert_eq!(recovered, v, "blind_u32/unblind_u32 roundtrip must be identity for {v:#x}");
        }
    }

    #[cfg(feature = "constant-blinding")]
    #[test]
    fn blinded_value_differs_from_original() {
        init_blinding_key();
        // With blinding enabled and a non-zero key, the blinded value must
        // differ from the original (unless the value XOR key == value, which
        // means key == 0, but we ensure key != 0).
        let v = 0x1234_5678_9ABC_DEF0u64;
        let blinded = blind(v);
        assert_ne!(blinded, v, "blinded value must differ from original when blinding is active");
    }

    #[test]
    fn init_is_idempotent() {
        init_blinding_key();
        let k1 = blinding_key();
        init_blinding_key();
        let k2 = blinding_key();
        assert_eq!(k1, k2, "init_blinding_key must be idempotent (key fixed for process lifetime)");
    }

    #[test]
    fn force_both_halves_nonzero_fills_zero_halves() {
        // A zero 32-bit half would make that width's blinding an identity no-op.
        assert_eq!(force_both_halves_nonzero(0), {
            (u64::from(HALF_SALT) << 32) | u64::from(HALF_SALT)
        });
        // Low half zero, high half preserved.
        let hi_only = force_both_halves_nonzero(0x1234_5678_0000_0000);
        assert_eq!(hi_only, 0x1234_5678_0000_0000 | u64::from(HALF_SALT));
        // High half zero, low half preserved.
        let lo_only = force_both_halves_nonzero(0x0000_0000_1234_5678);
        assert_eq!(lo_only, (u64::from(HALF_SALT) << 32) | 0x1234_5678);
        // Both halves already non-zero: unchanged.
        let both = 0xDEAD_BEEF_CAFE_BABE;
        assert_eq!(force_both_halves_nonzero(both), both);
    }

    #[test]
    fn generated_key_has_both_halves_nonzero() {
        // The i32 blinding path uses only the low 32 bits, so both halves must be
        // non-zero for blinding to be genuinely active at every width.
        init_blinding_key();
        let k = blinding_key();
        assert_ne!((k >> 32) as u32, 0, "high 32-bit half must be non-zero");
        assert_ne!(k as u32, 0, "low 32-bit half must be non-zero");
    }

    #[cfg(feature = "constant-blinding")]
    #[test]
    fn active_key_reports_live_key_when_enabled() {
        // With the feature on, active_key() must return the live, self-initialized
        // (non-zero) key so the backends actually blind.
        let k = active_key().expect("blinding is compiled in");
        assert_ne!(k, 0, "active key must be non-zero when blinding is enabled");
        assert_eq!(k, blinding_key(), "active_key must mirror the live key");
    }
}
