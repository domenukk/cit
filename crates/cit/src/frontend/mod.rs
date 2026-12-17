//! Pluggable language-frontend SDK (`cit::frontend`).
//!
//! Gives any language frontend (`cit-lua`, `cit-js`, or a new language such as HR-Lang, Python,
//! Ruby, or a custom DSL) one unified, cross-platform compilation, publication, forward-edge CFI,
//! singleflight caching, and adaptive tiering pipeline spanning:
//! - **Native 64-bit CPUs** (`x86_64`, `aarch64`, `riscv64`, `s390x` across Linux, macOS, Windows,
//!   Android, BSDs, and illumos/Solaris) via bounded W^X [`crate::JitPageArena`] slabs, and
//! - **WebAssembly (`wasm32`)** via runtime `.wasm` JIT modules ([`crate::wasm::WasmJitArena`])
//!   with automatic fallback to a frontend's optional interpreter when dynamic module compilation
//!   is unavailable (such as standalone `wasm32-wasip1` CLIs or strict CSP environments).

use core::hash::Hash;

use rust_alloc::sync::Arc;
use rust_alloc::vec::Vec;

mod rss;

pub use self::rss::current_process_rss_bytes;
use crate::alloc::AllocError;
use crate::cache::{CacheStats, CompileCache};
use crate::compile_stack::with_compile_stack;
use crate::sandbox::{CodePointerHandle, FunctionKind};
#[cfg(not(target_family = "wasm"))]
use crate::slab::{ExecutableSlabSlot, JitPageArena};
use crate::sync::MonotonicInstant;
#[cfg(target_family = "wasm")]
use crate::wasm::is_wasm_jit_available;
use crate::wasm::{BuiltWasmJitModule, WasmJitArena, WasmJitSlot};

/// Target instruction-set architecture supported by [`crate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum JitTarget {
    /// 64-bit x86-64 (System V AMD64 on Unix, Microsoft x64 on Windows).
    X86_64,
    /// 64-bit ARM AArch64 (AAPCS64 on Unix, ARM64 ABI on Windows).
    Aarch64,
    /// 64-bit RISC-V (`riscv64gc` / LP64D).
    Riscv64,
    /// 64-bit IBM Z (`s390x`).
    S390x,
    /// 32-bit WebAssembly (`wasm32-unknown-unknown`, `wasm32-wasip1`, `wasm32-wasip2`).
    Wasm32,
}

impl JitTarget {
    /// Returns the compile-time host [`JitTarget`].
    #[inline]
    #[must_use]
    pub const fn host() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            Self::X86_64
        }
        #[cfg(target_arch = "aarch64")]
        {
            Self::Aarch64
        }
        #[cfg(target_arch = "riscv64")]
        {
            Self::Riscv64
        }
        #[cfg(target_arch = "s390x")]
        {
            Self::S390x
        }
        #[cfg(target_arch = "wasm32")]
        {
            Self::Wasm32
        }
    }

    /// Returns `true` if `self` is a 64-bit native CPU with OS W^X page mapping support.
    #[inline]
    #[must_use]
    pub const fn is_native_64(self) -> bool {
        !matches!(self, Self::Wasm32)
    }

    /// Returns `true` if `self` is WebAssembly (`wasm32`).
    #[inline]
    #[must_use]
    pub const fn is_wasm(self) -> bool {
        matches!(self, Self::Wasm32)
    }

    /// Target pointer size in bytes (`8` on native 64-bit, `4` on `wasm32`).
    #[inline]
    #[must_use]
    pub const fn pointer_bytes(self) -> usize {
        if self.is_wasm() {
            4
        } else {
            8
        }
    }

    /// Canonical lowercase target identifier string.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::X86_64 => "x86_64",
            Self::Aarch64 => "aarch64",
            Self::Riscv64 => "riscv64",
            Self::S390x => "s390x",
            Self::Wasm32 => "wasm32",
        }
    }
}

/// Active execution tier for a compiled unit or the running host environment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExecutionMode {
    /// Native 64-bit machine code published in hardware W^X executable slabs.
    NativeJit,
    /// Dynamically emitted WebAssembly 2.0 + SIMD128 bytecode JIT-compiled by the host Wasm engine.
    WasmJit,
    /// Portable interpreter fallback (used when cold or when dynamic Wasm JIT is not installed).
    Interpreter,
}

/// Returns the best JIT [`ExecutionMode`] currently available on this process (`NativeJit` on
/// 64-bit CPUs, `WasmJit` on `wasm32` when a [`crate::wasm::WasmHostCompiler`] is installed, or
/// `Interpreter` otherwise).
#[inline]
#[must_use]
pub fn active_execution_mode() -> ExecutionMode {
    #[cfg(not(target_family = "wasm"))]
    {
        ExecutionMode::NativeJit
    }
    #[cfg(target_family = "wasm")]
    {
        if is_wasm_jit_available() {
            ExecutionMode::WasmJit
        } else {
            ExecutionMode::Interpreter
        }
    }
}

enum CompiledCodeRepr {
    #[cfg(not(target_family = "wasm"))]
    Native(Vec<ExecutableSlabSlot>),
    Wasm(Vec<WasmJitSlot>),
}

/// Cross-platform RAII executable module wrapping either 64-bit W^X [`ExecutableSlabSlot`]s or
/// `wasm32` indirect-table [`WasmJitSlot`]s behind one uniform forward-edge CFI interface.
pub struct CompiledCode {
    repr: CompiledCodeRepr,
    code_bytes: usize,
}

impl core::fmt::Debug for CompiledCode {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CompiledCode")
            .field("mode", &self.mode())
            .field("functions", &self.len())
            .field("code_bytes", &self.code_bytes)
            .finish()
    }
}

impl Drop for CompiledCode {
    fn drop(&mut self) {
        match &mut self.repr {
            #[cfg(not(target_family = "wasm"))]
            CompiledCodeRepr::Native(slots) => {
                if slots.len() > 1 {
                    ExecutableSlabSlot::drop_batch(core::mem::take(slots));
                }
            }
            CompiledCodeRepr::Wasm(slots) => {
                if slots.len() > 1 {
                    WasmJitSlot::drop_batch(core::mem::take(slots));
                }
            }
        }
    }
}

impl CompiledCode {
    /// Wraps already-published native W^X [`ExecutableSlabSlot`]s.
    #[cfg(not(target_family = "wasm"))]
    #[must_use]
    pub fn from_native_slots(slots: Vec<ExecutableSlabSlot>) -> Self {
        let code_bytes = slots.iter().map(ExecutableSlabSlot::len).sum();
        Self { repr: CompiledCodeRepr::Native(slots), code_bytes }
    }

    /// Publishes a single native 64-bit machine-code entrypoint into `arena` under forward-edge
    /// CFI tag `kind`.
    ///
    /// # Errors
    /// Returns [`AllocError`] if the slab arena budget is exhausted or OS W^X mapping fails.
    #[cfg(not(target_family = "wasm"))]
    pub fn publish_native(
        arena: &JitPageArena,
        code: &[u8],
        kind: FunctionKind,
    ) -> Result<Self, AllocError> {
        let slot = arena.alloc_exec_typed(code, kind)?;
        Ok(Self::from_native_slots(rust_alloc::vec![slot]))
    }

    /// Wraps already-published WebAssembly [`WasmJitSlot`]s.
    #[must_use]
    pub fn from_wasm_slots(slots: Vec<WasmJitSlot>) -> Self {
        let code_bytes = slots.first().map_or(0, WasmJitSlot::wasm_len);
        Self { repr: CompiledCodeRepr::Wasm(slots), code_bytes }
    }

    /// Compiles and publishes a finalized [`BuiltWasmJitModule`] into `arena`.
    ///
    /// # Errors
    /// Returns [`AllocError`] if no [`crate::wasm::WasmHostCompiler`] is active, compilation fails,
    /// or `arena` exceeds its byte cap.
    pub fn publish_wasm(
        arena: &WasmJitArena,
        module: &BuiltWasmJitModule,
    ) -> Result<Self, AllocError> {
        let slots = arena.publish(module)?;
        Ok(Self::from_wasm_slots(slots))
    }

    /// Returns the [`ExecutionMode`] backing this module (`NativeJit` or `WasmJit`).
    #[inline]
    #[must_use]
    pub const fn mode(&self) -> ExecutionMode {
        match self.repr {
            #[cfg(not(target_family = "wasm"))]
            CompiledCodeRepr::Native(_) => ExecutionMode::NativeJit,
            CompiledCodeRepr::Wasm(_) => ExecutionMode::WasmJit,
        }
    }

    /// Number of exported entrypoints in this compiled module.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        match &self.repr {
            #[cfg(not(target_family = "wasm"))]
            CompiledCodeRepr::Native(s) => s.len(),
            CompiledCodeRepr::Wasm(s) => s.len(),
        }
    }

    /// Returns `true` when this module holds zero entrypoints.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Total machine-code or `.wasm` bytecode size in bytes.
    #[inline]
    #[must_use]
    pub const fn code_bytes(&self) -> usize {
        self.code_bytes
    }

    /// Returns the [`CodePointerHandle`] of entrypoint `index`.
    #[must_use]
    pub fn handle(&self, index: usize) -> Option<CodePointerHandle> {
        match &self.repr {
            #[cfg(not(target_family = "wasm"))]
            CompiledCodeRepr::Native(s) => s.get(index).map(ExecutableSlabSlot::handle),
            CompiledCodeRepr::Wasm(s) => s.get(index).map(WasmJitSlot::handle),
        }
    }

    /// Returns the raw callable address of entrypoint `index` (RX virtual address on native 64-bit
    /// CPUs; `__indirect_function_table` index on `wasm32`).
    #[must_use]
    pub fn entry_addr(&self, index: usize) -> Option<usize> {
        match &self.repr {
            #[cfg(not(target_family = "wasm"))]
            CompiledCodeRepr::Native(s) => s.get(index).map(|slot| slot.as_ptr().addr()),
            CompiledCodeRepr::Wasm(s) => s.get(index).map(WasmJitSlot::as_fn_addr),
        }
    }

    /// Verifies forward-edge CFI (`expected` [`FunctionKind`]) and the 8-bit ABA generation counter
    /// before returning the callable address of entrypoint `index`.
    #[must_use]
    pub fn verified_entry_addr(&self, index: usize, expected: FunctionKind) -> Option<usize> {
        match &self.repr {
            #[cfg(not(target_family = "wasm"))]
            CompiledCodeRepr::Native(s) => {
                s.get(index)?.resolve_verified_typed(expected).map(pointer_addr)
            }
            CompiledCodeRepr::Wasm(s) => {
                s.get(index)?.resolve_verified_typed(expected).map(|idx| idx as usize)
            }
        }
    }
}

/// Cached compilation artifact produced by a [`JitFrontend`] and managed by [`JitEngine`].
#[derive(Debug)]
pub struct CompiledUnit<M> {
    code: Option<CompiledCode>,
    meta: M,
}

impl<M> CompiledUnit<M> {
    /// Active [`ExecutionMode`] of this unit (`NativeJit`, `WasmJit`, or `Interpreter`).
    #[inline]
    #[must_use]
    pub const fn mode(&self) -> ExecutionMode {
        match &self.code {
            Some(c) => c.mode(),
            None => ExecutionMode::Interpreter,
        }
    }

    /// Borrows the published [`CompiledCode`], or `None` when prepared in interpreter mode.
    #[inline]
    #[must_use]
    pub const fn code(&self) -> Option<&CompiledCode> {
        self.code.as_ref()
    }

    /// Borrows the frontend-defined metadata (`M`) attached to this unit.
    #[inline]
    #[must_use]
    pub const fn meta(&self) -> &M {
        &self.meta
    }

    /// Number of exported executable entrypoints (`0` when prepared in interpreter mode).
    #[inline]
    #[must_use]
    pub fn entry_count(&self) -> usize {
        self.code.as_ref().map_or(0, CompiledCode::len)
    }

    /// Published machine-code or `.wasm` byte size (`0` when prepared in interpreter mode).
    #[inline]
    #[must_use]
    pub const fn code_bytes(&self) -> usize {
        match &self.code {
            Some(c) => c.code_bytes(),
            None => 0,
        }
    }

    /// Returns the forward-edge CFI [`CodePointerHandle`] for entrypoint `index`, if compiled.
    #[inline]
    #[must_use]
    pub fn handle(&self, index: usize) -> Option<CodePointerHandle> {
        self.code.as_ref()?.handle(index)
    }

    /// Returns the CFI-verified callable address for entrypoint `index` expecting `kind`.
    #[inline]
    #[must_use]
    pub fn verified_entry_addr(&self, index: usize, kind: FunctionKind) -> Option<usize> {
        self.code.as_ref()?.verified_entry_addr(index, kind)
    }
}

/// Pluggable trait implemented by any language frontend (`cit-lua`, `cit-js`, HR-Lang, DSLs) to
/// target both native 64-bit W^X execution and dynamic WebAssembly JIT execution through
/// [`JitEngine`].
pub trait JitFrontend: Send + Sync {
    /// Cache key uniquely identifying a compilation request (e.g. a 32-byte BLAKE3 digest).
    type Key: Eq + Hash + Clone + Send + Sync + 'static;
    /// Input program representation (source text, bytecode, or typed AST/IR).
    type Source: ?Sized;
    /// Frontend metadata persisted alongside the compiled code (constant pool, type descriptors,
    /// or lowered IR for optional fallback execution).
    type Meta: Send + Sync + 'static;
    /// Error returned on syntax, type, lowering, or executable-memory failure.
    type Error: From<AllocError>;

    /// Computes `(key, hash64)` for singleflight cache lookup and sharding.
    fn cache_key(&self, source: &Self::Source) -> (Self::Key, u64);

    /// Estimates any extra heap footprint (in bytes) owned by `meta` for byte-budgeted cache
    /// eviction (added to the published code size).
    fn meta_footprint_bytes(&self, _meta: &Self::Meta) -> usize {
        64
    }

    /// Compiles `source` into native 64-bit W^X slab slots inside `arena`.
    ///
    /// # Errors
    /// Returns `Self::Error` if parsing, verification, code generation, or W^X allocation fails.
    #[cfg(not(target_family = "wasm"))]
    fn compile_native(
        &self,
        source: &Self::Source,
        arena: &JitPageArena,
    ) -> Result<(CompiledCode, Self::Meta), Self::Error>;

    /// Compiles `source` into a binary WebAssembly 2.0 + SIMD128 JIT module.
    ///
    /// # Errors
    /// Returns `Self::Error` if lowering or Wasm emission fails.
    fn compile_wasm(
        &self,
        _source: &Self::Source,
    ) -> Result<(BuiltWasmJitModule, Self::Meta), Self::Error> {
        Err(AllocError::Unsupported("frontend does not implement compile_wasm").into())
    }

    /// Optional fallback lowering used on `wasm32` when no [`crate::wasm::WasmHostCompiler`] is
    /// installed (e.g. pure `wasm32-wasip1` CLI or strict browser CSP without `'wasm-unsafe-eval'`).
    ///
    /// # Errors
    /// Returns `Self::Error` if the frontend requires JIT compilation or lowering fails.
    fn prepare_interpreted(&self, _source: &Self::Source) -> Result<Self::Meta, Self::Error> {
        Err(AllocError::Unsupported(
            "dynamic Wasm JIT compiler not installed and frontend has no interpreter fallback",
        )
        .into())
    }
}

/// Default per-shard entry capacity for [`JitEngineConfig`] (`1,024` entries across `16` shards).
pub const DEFAULT_ENGINE_MAX_ENTRIES_PER_SHARD: usize = 64;

/// Default per-shard cache byte budget for [`JitEngineConfig`] (`4 MiB` per shard, `64 MiB` total).
pub const DEFAULT_ENGINE_MAX_CACHE_BYTES_PER_SHARD: usize = 4 * 1024 * 1024;

/// Default executable arena ceiling for [`JitEngineConfig`] (`64 MiB`).
pub const DEFAULT_ENGINE_MAX_EXEC_BYTES: usize = 64 * 1024 * 1024;

/// Resource limits for constructing a [`JitEngine`] via [`JitEngine::with_config`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JitEngineConfig {
    /// Maximum cached entries per shard (`16` shards total).
    pub max_entries_per_shard: usize,
    /// Maximum weighted cache bytes per shard (`16` shards total).
    pub max_cache_bytes_per_shard: usize,
    /// Optional hard cap on resident executable memory bytes (`None` for unbounded).
    pub max_exec_bytes: Option<usize>,
}

impl Default for JitEngineConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl JitEngineConfig {
    /// Creates a [`JitEngineConfig`] with production defaults (`64` entries/shard, `4 MiB`/shard,
    /// `64 MiB` executable arena cap).
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            max_entries_per_shard: DEFAULT_ENGINE_MAX_ENTRIES_PER_SHARD,
            max_cache_bytes_per_shard: DEFAULT_ENGINE_MAX_CACHE_BYTES_PER_SHARD,
            max_exec_bytes: Some(DEFAULT_ENGINE_MAX_EXEC_BYTES),
        }
    }

    /// Sets the maximum resident entry count per cache shard (`16` shards total).
    #[inline]
    #[must_use]
    pub const fn with_max_entries_per_shard(mut self, max_entries_per_shard: usize) -> Self {
        self.max_entries_per_shard = max_entries_per_shard;
        self
    }

    /// Sets the maximum weighted cache byte budget per shard (`16` shards total).
    #[inline]
    #[must_use]
    pub const fn with_max_cache_bytes_per_shard(
        mut self,
        max_cache_bytes_per_shard: usize,
    ) -> Self {
        self.max_cache_bytes_per_shard = max_cache_bytes_per_shard;
        self
    }

    /// Sets the optional hard executable arena byte cap (`None` for unbounded).
    #[inline]
    #[must_use]
    pub const fn with_max_exec_bytes(mut self, max_exec_bytes: Option<usize>) -> Self {
        self.max_exec_bytes = max_exec_bytes;
        self
    }
}

/// Sub-phase reported in nanoseconds to the observer passed to
/// [`JitEngine::get_or_compile_observed`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CompilePhase {
    /// Time spent computing `(key, hash64)` via [`JitFrontend::cache_key`].
    CacheKey,
    /// Time spent in the frontend's compilation hook on a cache miss (`compile_native`,
    /// `compile_wasm`, or `prepare_interpreted`). Note that native frontends publish into the W^X
    /// arena inside [`JitFrontend::compile_native`].
    Compile,
    /// Time spent publishing an emitted [`BuiltWasmJitModule`] into [`WasmJitArena`] on a Wasm JIT
    /// cache miss.
    Publish,
    /// End-to-end duration of the [`JitEngine::get_or_compile_observed`] call (hit or miss).
    Total,
}

#[cfg(not(target_family = "wasm"))]
#[inline]
fn pointer_addr(ptr: *const u8) -> usize {
    ptr.addr()
}

#[inline]
fn now_if_timed<const TIMED: bool>() -> Option<MonotonicInstant> {
    if !TIMED {
        return None;
    }
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    {
        Some(MonotonicInstant::now())
    }
    #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
    {
        None
    }
}

#[inline]
fn elapsed_nanos(start: Option<MonotonicInstant>) -> u64 {
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    {
        start.map_or(0, |t| u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX))
    }
    #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
    {
        let _unused = start;
        0
    }
}

/// Turnkey multi-target JIT engine combining a [`JitFrontend`] with bounded native/Wasm executable
/// arenas, 16-shard singleflight byte-budgeted caching, forward-edge CFI, and stack guards.
///
/// # Example
///
/// ```
/// use cit::wasm::{BuiltWasmJitModule, Instruction, ValType, WasmJitModuleBuilder};
/// use cit::{AllocError, CompiledCode, FunctionKind, JitEngine, JitFrontend};
/// #[cfg(not(target_family = "wasm"))]
/// use cit::JitPageArena;
///
/// struct ConstFrontend;
///
/// impl JitFrontend for ConstFrontend {
///     type Key = i32;
///     type Source = i32;
///     type Meta = i32;
///     type Error = AllocError;
///
///     fn cache_key(&self, val: &i32) -> (i32, u64) {
///         (*val, *val as u64)
///     }
///
///     #[cfg(not(target_family = "wasm"))]
///     fn compile_native(
///         &self,
///         val: &i32,
///         arena: &JitPageArena,
///     ) -> Result<(CompiledCode, i32), AllocError> {
///         #[cfg(target_arch = "x86_64")]
///         let mut bytes = vec![0xB8]; // mov eax, imm32; ret
///         #[cfg(target_arch = "x86_64")]
///         {
///             bytes.extend_from_slice(&val.to_le_bytes());
///             bytes.push(0xC3);
///         }
///         #[cfg(not(target_arch = "x86_64"))]
///         let bytes = vec![0xC3];
///         let code = CompiledCode::publish_native(arena, &bytes, FunctionKind::User0)?;
///         Ok((code, *val))
///     }
///
///     fn compile_wasm(&self, val: &i32) -> Result<(BuiltWasmJitModule, i32), AllocError> {
///         let mut m = WasmJitModuleBuilder::new_standalone();
///         m.define_function(Some("main"), FunctionKind::User0, &[], &[ValType::I32], [], |f| {
///             f.instruction(&Instruction::I32Const(*val));
///         });
///         Ok((m.finish(), *val))
///     }
/// }
///
/// let engine = JitEngine::with_defaults(ConstFrontend);
/// let (wasm_mod, meta) = engine.frontend().compile_wasm(&42).expect("emit wasm");
/// assert_eq!(meta, 42);
/// assert!(wasm_mod.wasm_bytes.starts_with(b"\0asm\x01\0\0\0"));
/// ```
pub struct JitEngine<F: JitFrontend> {
    frontend: F,
    cache: CompileCache<F::Key, Arc<CompiledUnit<F::Meta>>>,
    #[cfg(not(target_family = "wasm"))]
    native_arena: JitPageArena,
    wasm_arena: WasmJitArena,
    max_process_rss_bytes: Option<usize>,
}

impl<F: JitFrontend> core::fmt::Debug for JitEngine<F> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("JitEngine")
            .field("target", &JitTarget::host())
            .field("cache_stats", &self.cache.stats())
            .field("wasm_arena", &self.wasm_arena.stats())
            .finish()
    }
}

impl<F: JitFrontend> JitEngine<F> {
    /// Creates a [`JitEngine`] with [`JitEngineConfig::default`] resource bounds.
    #[must_use]
    pub fn with_defaults(frontend: F) -> Self {
        Self::with_config(frontend, JitEngineConfig::default())
    }

    /// Creates a [`JitEngine`] configured from `config`.
    #[must_use]
    pub fn with_config(frontend: F, config: JitEngineConfig) -> Self {
        Self::new(
            frontend,
            config.max_entries_per_shard,
            config.max_cache_bytes_per_shard,
            config.max_exec_bytes,
        )
    }

    /// Creates a [`JitEngine`] with `max_entries_per_shard` (`16` shards total), a cache memory
    /// limit of `max_cache_bytes_per_shard` per shard, and an optional executable-arena byte cap
    /// (`max_exec_bytes`).
    #[must_use]
    pub fn new(
        frontend: F,
        max_entries_per_shard: usize,
        max_cache_bytes_per_shard: usize,
        max_exec_bytes: Option<usize>,
    ) -> Self {
        #[cfg(not(target_family = "wasm"))]
        let native_arena =
            max_exec_bytes.map_or_else(JitPageArena::new, JitPageArena::with_max_bytes);
        let wasm_arena =
            max_exec_bytes.map_or_else(WasmJitArena::new, WasmJitArena::with_max_bytes);
        Self {
            frontend,
            cache: CompileCache::with_byte_budget(max_entries_per_shard, max_cache_bytes_per_shard),
            #[cfg(not(target_family = "wasm"))]
            native_arena,
            wasm_arena,
            max_process_rss_bytes: None,
        }
    }

    /// Configures an optional pre-compile process RSS ceiling in bytes (`None` disables the check).
    ///
    /// Probed allocation-free via `/proc/self/statm` on Linux/Android **only on cache misses**
    /// (zero syscalls on cache hits), failing closed with [`AllocError::BudgetExceeded`] before
    /// invoking backend codegen when current RSS exceeds `limit`.
    #[must_use]
    pub const fn with_max_process_rss_bytes(mut self, limit: Option<usize>) -> Self {
        self.max_process_rss_bytes = limit;
        self
    }

    /// Creates a [`JitEngine`] targeting a dedicated [`WasmJitArena`] (useful for unit testing
    /// `compile_wasm` natively or running isolated multi-tenant Wasm sandboxes).
    #[must_use]
    pub fn with_wasm_arena(mut self, wasm_arena: WasmJitArena) -> Self {
        self.wasm_arena = wasm_arena;
        self
    }

    /// Borrows the underlying [`JitFrontend`].
    #[inline]
    #[must_use]
    pub const fn frontend(&self) -> &F {
        &self.frontend
    }

    /// Returns the active [`ExecutionMode`] this engine will use for [`Self::get_or_compile`].
    #[inline]
    #[must_use]
    pub fn execution_mode(&self) -> ExecutionMode {
        #[cfg(not(target_family = "wasm"))]
        {
            ExecutionMode::NativeJit
        }
        #[cfg(target_family = "wasm")]
        {
            if self.wasm_arena.is_available() || is_wasm_jit_available() {
                ExecutionMode::WasmJit
            } else {
                ExecutionMode::Interpreter
            }
        }
    }

    /// Borrows this engine's [`WasmJitArena`].
    #[inline]
    #[must_use]
    pub const fn wasm_arena(&self) -> &WasmJitArena {
        &self.wasm_arena
    }

    /// Borrows this engine's native W^X [`JitPageArena`].
    #[cfg(not(target_family = "wasm"))]
    #[inline]
    #[must_use]
    pub const fn native_arena(&self) -> &JitPageArena {
        &self.native_arena
    }

    /// Returns aggregate singleflight compile cache statistics.
    #[inline]
    #[must_use]
    pub fn cache_stats(&self) -> CacheStats {
        self.cache.stats()
    }

    /// Evicts the cached compiled unit for `source`, if resident, returning `true` when an entry
    /// was removed.
    pub fn invalidate(&self, source: &F::Source) -> bool {
        let (key, hash64) = self.frontend.cache_key(source);
        self.cache.remove(hash64, &key).is_some()
    }

    /// Clears all cached compiled units (revoking any unreferenced W^X or Wasm table slots).
    pub fn clear_cache(&self) {
        self.cache.clear();
        #[cfg(not(target_family = "wasm"))]
        {
            self.native_arena.release_unused_slabs();
        }
    }

    /// Looks up or compiles `source` for the active host target (Native 64-bit W^X JIT on
    /// `x86_64`/`aarch64`/`riscv64`/`s390x`; dynamic Wasm JIT on `wasm32` when a host compiler is
    /// available, automatically falling back to [`JitFrontend::prepare_interpreted`] otherwise).
    ///
    /// # Errors
    /// Propagates any `F::Error` from compilation, RSS-ceiling rejection, or publication.
    pub fn get_or_compile(
        &self,
        source: &F::Source,
    ) -> Result<Arc<CompiledUnit<F::Meta>>, F::Error> {
        self.get_or_compile_impl::<false, _>(source, |_, _| {})
    }

    /// Variant of [`Self::get_or_compile`] reporting elapsed nanoseconds per [`CompilePhase`] to
    /// `observe`. Shares the exact compilation pipeline with [`Self::get_or_compile`] while keeping
    /// zero clock reads on the unobserved path.
    ///
    /// # Errors
    /// Propagates any `F::Error` from compilation, RSS-ceiling rejection, or publication.
    pub fn get_or_compile_observed<O>(
        &self,
        source: &F::Source,
        observe: O,
    ) -> Result<Arc<CompiledUnit<F::Meta>>, F::Error>
    where
        O: FnMut(CompilePhase, u64),
    {
        self.get_or_compile_impl::<true, _>(source, observe)
    }

    fn get_or_compile_impl<const TIMED: bool, O>(
        &self,
        source: &F::Source,
        mut observe: O,
    ) -> Result<Arc<CompiledUnit<F::Meta>>, F::Error>
    where
        O: FnMut(CompilePhase, u64),
    {
        let total_start = now_if_timed::<TIMED>();
        let key_start = now_if_timed::<TIMED>();
        let (key, hash64) = self.frontend.cache_key(source);
        if TIMED {
            observe(CompilePhase::CacheKey, elapsed_nanos(key_start));
        }
        let result = self.cache.get_or_try_compile_weighted(
            hash64,
            key,
            |unit| {
                let code_b = unit.code.as_ref().map_or(0, CompiledCode::code_bytes);
                code_b.saturating_add(self.frontend.meta_footprint_bytes(&unit.meta)).max(1)
            },
            || {
                with_compile_stack(|| {
                    self.compile_uncached_impl::<TIMED, _>(source, &mut observe).map(Arc::new)
                })
            },
        );
        if TIMED {
            observe(CompilePhase::Total, elapsed_nanos(total_start));
        }
        result
    }

    /// Explicitly compiles and publishes `source` through the frontend's [`JitFrontend::compile_wasm`]
    /// path using this engine's [`WasmJitArena`] (callable on both `wasm32` and native hosts).
    ///
    /// # Errors
    /// Propagates any `F::Error` from Wasm lowering, RSS-ceiling rejection, or publication.
    pub fn compile_and_publish_wasm(
        &self,
        source: &F::Source,
    ) -> Result<CompiledUnit<F::Meta>, F::Error> {
        self.check_process_rss_ceiling()?;
        with_compile_stack(|| {
            let (module, meta) = self.frontend.compile_wasm(source)?;
            let slots = self.wasm_arena.publish(&module)?;
            Ok(CompiledUnit { code: Some(CompiledCode::from_wasm_slots(slots)), meta })
        })
    }

    fn check_process_rss_ceiling(&self) -> Result<(), AllocError> {
        let Some(limit) = self.max_process_rss_bytes else {
            return Ok(());
        };
        if let Some(live) = current_process_rss_bytes() {
            if live > limit {
                return Err(AllocError::BudgetExceeded { requested: 0, live, limit });
            }
        }
        Ok(())
    }

    fn compile_uncached_impl<const TIMED: bool, O>(
        &self,
        source: &F::Source,
        observe: &mut O,
    ) -> Result<CompiledUnit<F::Meta>, F::Error>
    where
        O: FnMut(CompilePhase, u64),
    {
        self.check_process_rss_ceiling()?;
        #[cfg(not(target_family = "wasm"))]
        {
            let compile_start = now_if_timed::<TIMED>();
            let (code, meta) = self.frontend.compile_native(source, &self.native_arena)?;
            if TIMED {
                observe(CompilePhase::Compile, elapsed_nanos(compile_start));
            }
            Ok(CompiledUnit { code: Some(code), meta })
        }
        #[cfg(target_family = "wasm")]
        {
            if self.wasm_arena.is_available() || is_wasm_jit_available() {
                let compile_start = now_if_timed::<TIMED>();
                let (module, meta) = self.frontend.compile_wasm(source)?;
                if TIMED {
                    observe(CompilePhase::Compile, elapsed_nanos(compile_start));
                }
                let pub_start = now_if_timed::<TIMED>();
                let slots = self.wasm_arena.publish(&module)?;
                if TIMED {
                    observe(CompilePhase::Publish, elapsed_nanos(pub_start));
                }
                Ok(CompiledUnit { code: Some(CompiledCode::from_wasm_slots(slots)), meta })
            } else {
                let compile_start = now_if_timed::<TIMED>();
                let meta = self.frontend.prepare_interpreted(source)?;
                if TIMED {
                    observe(CompilePhase::Compile, elapsed_nanos(compile_start));
                }
                Ok(CompiledUnit { code: None, meta })
            }
        }
    }
}

#[cfg(test)]
mod tests;
