//! `cit-js` — Multi-tier native and WebAssembly 2.0 (`v128` SIMD128) JIT compiler for the Boa
//! JavaScript engine (`boa_engine`), built on [`cit`] and Cranelift.
//!
//! `cit-js` accelerates [`boa_engine::Context`] via [`BoaJitEngine`] without reimplementing
//! JavaScript from scratch: cold or unsupported ES2024+ code executes on Boa's interpreter while
//! eligible hot functions promote automatically to Tier 1 (copy-and-patch stencils on Unix
//! `x86_64`/`aarch64`) and Tier 2 (Cranelift SSA on 64-bit native targets, or dynamic WebAssembly
//! 2.0 + `v128` SIMD128 modules on `wasm32-unknown-unknown`, with unconditional pure-Rust interval
//! verification plus optional `smt` Z3 fallback), with fail-closed fallback to Boa on any
//! deoptimization or when dynamic Wasm compilation is unavailable (`wasm32-wasip1` / strict CSP).
//!
//! See the crate `README.md` and `ops/COVERAGE.md` for the exact native JS subset vs. Boa
//! Tier-0 fallback boundaries.
//!
//! # Example
//!
//! ```
//! use cit_js::{BoaJitConfig, BoaJitEngine};
//!
//! let mut engine = BoaJitEngine::with_config(BoaJitConfig {
//!     tier1_threshold: 1,
//!     tier2_threshold: 2,
//!     enable_per_function_jit: true,
//! });
//! let val = engine.eval(r#"
//!     function sum_range(n) {
//!         let s = 0;
//!         for (let i = 0; i < n; i++) s += i;
//!         return s;
//!     }
//!     let out = 0;
//!     for (let k = 0; k < 4; k++) out = sum_range(100);
//!     out
//! "#).unwrap();
//! assert_eq!(val.as_number(), Some(4950.0));
//! ```

#![warn(clippy::undocumented_unsafe_blocks)]

#[doc(hidden)]
pub use crate as boajit;
#[doc(hidden)]
pub use crate as cit_js;

#[doc(hidden)]
pub mod cli;
#[doc(hidden)]
pub use cli::{parse_seed_u64, set_flag_once};
pub mod differential;
#[doc(hidden)]
pub mod differential_shrink;
pub mod engine;
pub use engine::{BoaJitConfig, BoaJitEngine, BoaJitStats, FunctionJitStatus};
#[doc(hidden)]
pub mod fuzz;
pub mod jit;
pub use cit::{active_execution_mode, wasm, ExecutionMode};
#[cfg(feature = "lua-mutator")]
pub use cit_lua as lua;
pub use jit::tiering::shared_compile_cache_resident_bytes;
#[cfg(test)]
mod r5_r7_tests;
#[cfg(test)]
mod regression_locks;
pub mod sandbox;
#[cfg(feature = "smt")]
pub mod smt;
pub mod value;

/// Primary environment variable name controlling debug deoptimization logging.
pub const ENV_CIT_DEBUG_DEOPT: &str = "CIT_DEBUG_DEOPT";
/// Legacy environment variable alias controlling debug deoptimization logging.
pub const ENV_BOAJIT_DEBUG_DEOPT: &str = "BOAJIT_DEBUG_DEOPT";

/// Primary environment variable name controlling strict speculative execution fault prevention.
pub const ENV_CIT_STRICT_SEFP: &str = "CIT_STRICT_SEFP";
/// Legacy environment variable alias controlling strict speculative execution fault prevention.
pub const ENV_BOAJIT_STRICT_SEFP: &str = "BOAJIT_STRICT_SEFP";

fn is_env_flag_truthy(var_name: &str) -> bool {
    let Ok(raw) = std::env::var(var_name) else {
        return false;
    };
    let trimmed = raw.trim();
    !trimmed.is_empty()
        && !trimmed.eq_ignore_ascii_case("0")
        && !trimmed.eq_ignore_ascii_case("false")
        && !trimmed.eq_ignore_ascii_case("off")
        && !trimmed.eq_ignore_ascii_case("no")
}

/// Returns `true` if debug deopt logging is enabled via [`ENV_CIT_DEBUG_DEOPT`] or [`ENV_BOAJIT_DEBUG_DEOPT`].
///
/// Unset, empty, `"0"`, `"false"`, `"off"`, and `"no"` (case-insensitive) are treated as disabled.
#[must_use]
#[inline]
pub fn is_debug_deopt_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        is_env_flag_truthy(ENV_CIT_DEBUG_DEOPT) || is_env_flag_truthy(ENV_BOAJIT_DEBUG_DEOPT)
    })
}

/// Returns `true` if strict SEFP is enabled via [`ENV_CIT_STRICT_SEFP`] or [`ENV_BOAJIT_STRICT_SEFP`].
///
/// Unset, empty, `"0"`, `"false"`, `"off"`, and `"no"` (case-insensitive) are treated as disabled.
#[must_use]
#[inline]
pub fn is_strict_sefp_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        is_env_flag_truthy(ENV_CIT_STRICT_SEFP) || is_env_flag_truthy(ENV_BOAJIT_STRICT_SEFP)
    })
}

#[cfg(all(doctest, not(target_family = "wasm")))]
#[doc = include_str!("../README.md")]
mod crate_readme_doctests {}
