//! Sandboxed pure-Rust Lua 5.4 runtime with two-tier native Cranelift + dynamic WebAssembly 2.0
//! JIT compilation (and automatic portable IR interpreter fallback) built on `cit`.
//!
//! `cit-lua` compiles Lua 5.4 directly to native 64-bit machine code published in W^X executable
//! slabs — or to dynamic WebAssembly 2.0 modules on `wasm32-unknown-unknown` (falling back
//! automatically to its portable IR interpreter on `wasm32-wasip1` / strict-CSP browsers) —
//! delivering `10.5x–66.6x` higher throughput than PUC-Rio Lua 5.4 C on tight buffer, protocol,
//! and stateful workloads with zero `liblua` dependency. It runs across Linux (glibc and static
//! musl), macOS, Windows, Android, FreeBSD, OpenBSD/NetBSD/DragonFly, illumos/Solaris, and
//! WebAssembly (`wasm32`), enforcing deterministic per-call instruction fuel, bounded
//! memory/call-depth limits, and hermetic host I/O isolation by default (`LuaIoPolicy::Sandboxed`,
//! with opt-in `LuaIoPolicy::{Memory, ScopedDir}`).
//!
//! See the crate `README.md` for the exact Lua 5.4 compatibility matrix and sandbox limits
//! (notably: call depth `512` with proper tail calls, `1,048,576` items / `64 MiB` string default
//! `Lua` VM budgets — `65,536` per-call cap for standalone buffer mutators — adaptive mark-compact
//! GC with `__gc` finalizers and `__mode` weak tables, lexical `_ENV`, `<close>`/`<const>`,
//! stackful coroutines on native targets, and both snapshot `LuaTable` and live GC-rooted
//! `LuaTableRef`/`LuaFunctionRef`/`LuaUserData` handles).
//!
//! # Choosing an API
//!
//! - **General embedding (replacing C Lua / `mlua`)**: Use [`Lua`] for a stateful, [`Send`]
//!   Lua 5.4 VM (`set`, `get`, `exec`, `eval`, `call`, `load_chunk`, typed `register_fn` /
//!   `register_try_fn` / `register_module_fn`, `require` modules, `print` capture/stdout, and
//!   automatic mark-compact GC), [`LuaTable`] / [`LuaBytes`] / [`LuaMultiValue`] for structured
//!   values, and [`LuaFunction`] (`Clone + Send + Sync`) for lock-free multi-threaded execution.
//! - **High-throughput byte-buffer and grammar pipelines**: Use [`compile_lua`],
//!   [`compile_lua_with_host`], [`eval_lua`], and [`LuaHostRegistry`] for Tier-A unboxed in-place
//!   byte-slice compilation (`mutate_slice_in_place` / `mutate_vec_in_place`), binary stream and
//!   chunk codecs (`cit.bw_*`, `cit.br_*`, `cit.w_*`), and compositional language/grammar
//!   intrinsics (`cit.pick`, `cit.lex`, `cit.extract_idents`, `cit.grammar_expand`).
//!
//! # Quick Start
//!
//! ```
//! use cit_lua::{Lua, LuaFunction, LuaTable};
//!
//! // 1. Stateful Lua 5.4 VM with typed Rust callbacks, persistent closures, and print capture:
//! let mut lua = Lua::new();
//! lua.set("tax_rate", 0.2_f64).unwrap();
//! lua.register_fn("round_cents", |v: f64| (v * 100.0).round() / 100.0).unwrap();
//!
//! lua.exec(r#"
//!     local calls = 0
//!     function total_price(net)
//!         calls = calls + 1
//!         local gross = round_cents(net * (1.0 + tax_rate))
//!         print("quote", calls, gross)
//!         return gross, calls
//!     end
//! "#).unwrap();
//!
//! let (gross, n): (f64, i64) = lua.call("total_price", 49.99).unwrap();
//! assert_eq!((gross, n), (59.99, 1));
//! assert_eq!(lua.take_output(), "quote\t1\t59.99\n");
//!
//! // 2. Structured Lua tables with zero lifetime parameters:
//! let mut cfg = LuaTable::new();
//! cfg.set("retries", 3_i64).unwrap();
//! cfg.set("hosts", vec!["a.internal", "b.internal"]).unwrap();
//! lua.set("cfg", &cfg).unwrap();
//! assert_eq!(lua.eval::<String>("cfg.hosts[2]").unwrap(), "b.internal");
//!
//! // 3. Thread-safe compiled LuaFunction (`Clone + Send + Sync`):
//! let divmod = LuaFunction::compile("return function(a, b) return a // b, a % b end").unwrap();
//! assert_eq!(divmod.call::<(i64, i64)>((47, 5)).unwrap(), (9, 2));
//! ```

#![warn(clippy::undocumented_unsafe_blocks)]

#[doc(hidden)]
pub use crate as boajit;
#[doc(hidden)]
pub use crate as cit_lua;

pub mod lua;
#[doc(hidden)]
pub mod mutator_jit;
#[cfg(not(feature = "jit"))]
mod portable_compat;

#[cfg(feature = "jit")]
pub use cit::sandbox;
#[cfg(feature = "jit")]
pub use cit::{active_execution_mode, wasm, ExecutionMode};
pub use lua::*;
#[cfg(not(feature = "jit"))]
pub use portable_compat::{active_execution_mode, sandbox, ExecutionMode};

/// Internal compatibility namespace so shared `crate::jit::*` paths resolve seamlessly.
#[doc(hidden)]
pub mod jit {
    pub use crate::mutator_jit;
    #[cfg(not(feature = "jit"))]
    pub use crate::portable_compat::compile_stack::{self, with_compile_stack};
    #[cfg(feature = "jit")]
    pub use cit::compile_stack::{self, with_compile_stack};
    #[cfg(feature = "jit")]
    pub use cit::cost_duel;

    #[cfg(feature = "jit")]
    pub mod backend {
        pub use cit::alloc::*;
        #[cfg(not(target_family = "wasm"))]
        pub use cit::ffi;
        #[cfg(not(target_family = "wasm"))]
        pub use cit::slab::*;
    }
}

#[cfg(all(doctest, feature = "jit", not(target_family = "wasm")))]
#[doc = include_str!("../README.md")]
mod readme_doctests {}
