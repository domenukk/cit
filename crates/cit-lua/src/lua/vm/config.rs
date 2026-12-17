//! Configuration types ([`LuaConfig`], [`LuaIoPolicy`], [`LuaPrintMode`], [`LuaWarnCallback`]) and
//! default VM limits for [`super::Lua`].

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use crate::jit::mutator_jit::general::fast_types::{
    DEFAULT_VM_MAX_ARENA_ITEMS, DEFAULT_VM_MAX_STRING_BYTES,
};

/// Default per-call instruction/loop fuel budget for [`super::Lua`] and [`super::LuaFunction`]
/// (`1,000,000`).
pub const DEFAULT_VM_FUEL: u32 = 1_000_000;
/// Default maximum captured `print(...)` output buffer size (`1 MiB`).
pub const DEFAULT_VM_MAX_OUTPUT_BYTES: usize = 1024 * 1024;
/// Default soft arena object threshold triggering automatic garbage collection between calls.
pub const DEFAULT_VM_GC_THRESHOLD: usize = 8_192;
/// Default invocation threshold promoting a Tier-0 interpreted function to native Cranelift JIT.
pub const DEFAULT_VM_JIT_THRESHOLD: u32 = 2;
/// Default cumulative arena byte ceiling (`256 MiB`) across live strings and tables per VM.
pub const DEFAULT_VM_MAX_TOTAL_BYTES: usize = 256 * 1024 * 1024;
pub(super) const DEFAULT_VM_MAX_SIZE: usize = 1024 * 1024;

/// Destination for Lua 5.4 `print(...)` output inside a [`super::Lua`] VM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LuaPrintMode {
    /// Append newline-terminated lines to the VM's bounded capture buffer (read via
    /// [`super::Lua::output`] / [`super::Lua::take_output`]). Default so embedded scripts never
    /// write to host `stdout` unless opted in.
    #[default]
    Capture,
    /// Write newline-terminated lines directly to `std::io::stdout()` (standard Lua CLI behavior).
    Stdout,
    /// Write newline-terminated lines directly to `std::io::stderr()`.
    Stderr,
    /// Silently discard all `print(...)` output while still honoring `__tostring` and fuel costs.
    Discard,
}

/// Filesystem, `io` standard library, and `loadfile`/`dofile` access policy for a [`super::Lua`] VM.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum LuaIoPolicy {
    /// Default hermetic sandbox: `io`, `loadfile`, `dofile`, `os.getenv`, `os.remove`,
    /// `os.rename`, and `os.tmpname` remain absent (`nil`).
    #[default]
    Sandboxed,
    /// Pure in-memory virtual filesystem exposing ISO Lua 5.4 `io.*`, `loadfile`, `dofile`,
    /// `os.remove`, `os.rename`, `os.tmpname`, and scoped `os.getenv` with zero host disk access.
    Memory,
    /// Host filesystem access strictly confined to a single root directory (`io.*`, `loadfile`,
    /// `dofile`, `os.remove`, `os.rename`, `os.tmpname`, `os.getenv`). Rejects `..` escapes,
    /// symlinks, and out-of-root paths; never exposes shell execution (`io.popen`/`os.execute`).
    ///
    /// On `wasm32` targets without direct host filesystem scoping, falls back automatically to
    /// [`Self::Memory`] (pure in-memory virtual filesystem).
    ScopedDir(PathBuf),
}

/// Callback type invoked for each enabled Lua 5.4 `warn(...)` or `__gc` error warning.
pub type LuaWarnCallback = Arc<dyn Fn(&str) + Send + Sync>;

/// Configuration for constructing a [`super::Lua`] instance via [`super::Lua::with_config`].
#[derive(Clone)]
pub struct LuaConfig {
    /// Default instruction/backedge fuel budget per [`super::Lua::exec`], [`super::Lua::eval`],
    /// or [`super::Lua::call`].
    pub default_fuel: u32,
    /// Maximum cumulative bytes retained when `print_mode` is [`LuaPrintMode::Capture`].
    pub max_output_bytes: usize,
    /// Initial deterministic SplitMix64 seed for `math.random`.
    pub seed: u64,
    /// Initial destination for Lua `print(...)` calls.
    pub print_mode: LuaPrintMode,
    /// Optional filesystem directory searched for `require("mod")` `.lua` modules.
    pub module_dir: Option<PathBuf>,
    /// Soft object-count threshold triggering automatic mark-compact GC between calls.
    pub gc_threshold: usize,
    /// Number of Tier-0 interpreter invocations before promoting a loopless function to native JIT
    /// (`0` compiles every defined function immediately with Cranelift).
    pub jit_threshold: u32,
    /// Hard maximum number of live arena objects (strings, tables, closures) per VM (`1,048,576`).
    pub max_arena_items: usize,
    /// Maximum byte length of a single Lua string (`64 MiB`). Exceeding this raises a runtime error.
    pub max_string_bytes: usize,
    /// Cumulative byte budget across allocated arena strings and tables (`256 MiB` default;
    /// `0` disables the cumulative cap). Prevents multi-GiB `string.rep` allocation loops.
    pub max_total_bytes: usize,
    /// When `true`, enables strict untrusted-script sandboxing: omits `debug`, `collectgarbage`,
    /// `os`, `package`, `require`, `io`, and `string.dump` from `_ENV`, and forbids binary-chunk
    /// `load(..., "b"/"bt")` payloads (default `false` for full ISO Lua 5.4 compatibility).
    pub strict_sandbox: bool,
    /// Whether Lua 5.4 `warn(...)` and `__gc` error warnings are initially enabled (`false`,
    /// matching ISO Lua 5.4 `@off` default).
    pub warnings_enabled: bool,
    /// Whether `a <= b` falls back to `not (b < a)` when `__le` is absent (PUC-Rio `LUA_COMPAT_LT_LE`,
    /// default `true` for `lua-src`/`mlua` compatibility; set `false` for strict ISO Lua 5.4.8).
    pub compat_lt_le: bool,
    /// Optional callback invoked for each enabled Lua `warn(...)` or `__gc` error warning.
    pub on_warn: Option<LuaWarnCallback>,
    /// Filesystem and `io` library policy (defaults to [`LuaIoPolicy::Sandboxed`]).
    pub io_policy: LuaIoPolicy,
    /// Explicit environment variable map exposed to `os.getenv` when `io_policy` is non-sandboxed.
    pub env_vars: BTreeMap<String, String>,
}

impl core::fmt::Debug for LuaConfig {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("LuaConfig")
            .field("default_fuel", &self.default_fuel)
            .field("max_output_bytes", &self.max_output_bytes)
            .field("seed", &self.seed)
            .field("print_mode", &self.print_mode)
            .field("module_dir", &self.module_dir)
            .field("gc_threshold", &self.gc_threshold)
            .field("jit_threshold", &self.jit_threshold)
            .field("max_arena_items", &self.max_arena_items)
            .field("max_string_bytes", &self.max_string_bytes)
            .field("max_total_bytes", &self.max_total_bytes)
            .field("strict_sandbox", &self.strict_sandbox)
            .field("warnings_enabled", &self.warnings_enabled)
            .field("compat_lt_le", &self.compat_lt_le)
            .field("has_on_warn", &self.on_warn.is_some())
            .field("io_policy", &self.io_policy)
            .field("env_var_count", &self.env_vars.len())
            .finish()
    }
}

impl Default for LuaConfig {
    fn default() -> Self {
        Self {
            default_fuel: DEFAULT_VM_FUEL,
            max_output_bytes: DEFAULT_VM_MAX_OUTPUT_BYTES,
            seed: 1,
            print_mode: LuaPrintMode::Capture,
            module_dir: None,
            gc_threshold: DEFAULT_VM_GC_THRESHOLD,
            jit_threshold: DEFAULT_VM_JIT_THRESHOLD,
            max_arena_items: DEFAULT_VM_MAX_ARENA_ITEMS,
            max_string_bytes: DEFAULT_VM_MAX_STRING_BYTES,
            max_total_bytes: DEFAULT_VM_MAX_TOTAL_BYTES,
            strict_sandbox: false,
            warnings_enabled: false,
            compat_lt_le: true,
            on_warn: None,
            io_policy: LuaIoPolicy::Sandboxed,
            env_vars: BTreeMap::new(),
        }
    }
}

impl LuaConfig {
    /// Set the default per-call instruction fuel budget.
    #[inline]
    #[must_use]
    pub const fn with_fuel(mut self, default_fuel: u32) -> Self {
        self.default_fuel = default_fuel;
        self
    }

    /// Set the maximum byte capacity of the [`LuaPrintMode::Capture`] output buffer.
    #[inline]
    #[must_use]
    pub const fn with_max_output_bytes(mut self, max_output_bytes: usize) -> Self {
        self.max_output_bytes = max_output_bytes;
        self
    }

    /// Set the initial deterministic PRNG seed for `math.random`.
    #[inline]
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Set the [`LuaPrintMode`] sink for `print(...)`.
    #[inline]
    #[must_use]
    pub const fn with_print_mode(mut self, print_mode: LuaPrintMode) -> Self {
        self.print_mode = print_mode;
        self
    }

    /// Set the filesystem directory searched by `require(...)`.
    #[must_use]
    pub fn with_module_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.module_dir = Some(dir.into());
        self
    }

    /// Set the soft arena object threshold for automatic between-call garbage collection.
    #[inline]
    #[must_use]
    pub const fn with_gc_threshold(mut self, gc_threshold: usize) -> Self {
        self.gc_threshold = gc_threshold;
        self
    }

    /// Set the invocation threshold before promoting Tier-0 interpreted functions to native JIT
    /// (`0` forces eager Cranelift compilation for every defined function).
    #[inline]
    #[must_use]
    pub const fn with_jit_threshold(mut self, jit_threshold: u32) -> Self {
        self.jit_threshold = jit_threshold;
        self
    }

    /// Set the maximum arena object capacity (strings, tables, closures) for this VM.
    #[inline]
    #[must_use]
    pub const fn with_max_arena_items(mut self, max_arena_items: usize) -> Self {
        self.max_arena_items = max_arena_items;
        self
    }

    /// Set the maximum byte length allowed for any Lua string constructed in this VM.
    #[inline]
    #[must_use]
    pub const fn with_max_string_bytes(mut self, max_string_bytes: usize) -> Self {
        self.max_string_bytes = max_string_bytes;
        self
    }

    /// Set the cumulative byte ceiling across allocated arena strings and tables in this VM
    /// (`0` disables the cumulative limit; default `256 MiB`).
    #[inline]
    #[must_use]
    pub const fn with_max_total_bytes(mut self, max_total_bytes: usize) -> Self {
        self.max_total_bytes = max_total_bytes;
        self
    }

    /// Enable or disable strict untrusted-script sandboxing (strips `debug`, `collectgarbage`,
    /// `os`, `package`, `require`, `io`, and `string.dump`, and rejects binary chunk `load`).
    #[inline]
    #[must_use]
    pub const fn with_strict_sandbox(mut self, strict_sandbox: bool) -> Self {
        self.strict_sandbox = strict_sandbox;
        self
    }

    /// Set whether Lua 5.4 `warn(...)` delivery is initially enabled.
    #[inline]
    #[must_use]
    pub const fn with_warnings_enabled(mut self, enabled: bool) -> Self {
        self.warnings_enabled = enabled;
        self
    }

    /// Set whether `a <= b` falls back to `not (b < a)` when `__le` is absent (`LUA_COMPAT_LT_LE`).
    #[inline]
    #[must_use]
    pub const fn with_compat_lt_le(mut self, enabled: bool) -> Self {
        self.compat_lt_le = enabled;
        self
    }

    /// Install a callback invoked for each enabled Lua `warn(...)` or `__gc` error warning.
    #[must_use]
    pub fn with_on_warn<F>(mut self, handler: F) -> Self
    where
        F: Fn(&str) + Send + Sync + 'static,
    {
        self.on_warn = Some(Arc::new(handler));
        self
    }

    /// Configure the filesystem / `io` library policy (default [`LuaIoPolicy::Sandboxed`]).
    #[must_use]
    pub fn with_io_policy(mut self, io_policy: LuaIoPolicy) -> Self {
        self.io_policy = io_policy;
        self
    }

    /// Expose a single explicit key/value pair to `os.getenv(key)` when `io_policy` is enabled.
    #[must_use]
    pub fn with_env_var(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.env_vars.insert(key.into(), value.into());
        self
    }
}
