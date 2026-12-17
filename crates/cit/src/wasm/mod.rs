//! Dynamic WebAssembly 2.0 + SIMD128 JIT backend, table-slot allocator, and forward-edge CFI
//! (`cit::wasm`).
//!
//! Enables `cit`-powered language frontends (`cit-lua`, `cit-js`, and custom languages implementing
//! [`crate::frontend::JitFrontend`]) to perform real runtime JIT compilation when compiled to
//! `wasm32`:
//! 1. Lower optimized language IR into a compact binary `.wasm` module via
//!    [`WasmJitModuleBuilder`] (importing the host instance's linear `memory`,
//!    `__indirect_function_table`, and direct Wasm-to-Wasm runtime helpers).
//! 2. Compile and link that module through the registered [`WasmHostCompiler`] (see
//!    [`JS_HOST_BRIDGE_ESM`] for browsers, Node.js, Deno, Bun, and Web Workers, or supply a custom
//!    two-method implementation for Wasmtime/Wasmer hosts). The host engine (V8 Liftoff/TurboFan,
//!    SpiderMonkey Ion, JavaScriptCore BBQ/OMG, or Wasmtime Cranelift) JIT-compiles the emitted
//!    `.wasm` directly to hardware-W^X native machine code (including `v128` SIMD).
//! 3. Track every allocated `__indirect_function_table` slot in [`WasmJitArena`]'s out-of-heap
//!    [`CodePointerTable`] with a 4-bit [`FunctionKind`] tag, an 8-bit ABA generation counter,
//!    optional per-isolate byte budgets, and fail-closed `null` revocation on [`Drop`].

pub mod bridge;
pub mod builder;

use rust_alloc::format;

/// Re-exported Bytecode Alliance `wasm-encoder` crate for emitting WebAssembly 2.0 + SIMD128 IR.
pub use wasm_encoder;
pub use wasm_encoder::{BlockType, Function, Instruction, MemArg, ValType};

#[cfg(target_family = "wasm")]
pub use self::bridge::{install_extern_c_wasm_compiler, ExternCWasmHostCompiler};
pub use self::bridge::{
    RawWasmHelperDesc, RawWasmStrDesc, CIT_HOST_IMPORT_MODULE, JS_HOST_BRIDGE_ESM,
};
pub use self::builder::{
    emit_v128_swizzle_mask, mem_arg, mem_arg_unaligned, mem_arg_v128, v128_const_bytes,
    BuiltWasmJitModule, WasmBuildError, WasmExportSpec, WasmHelperBinding, WasmJitModuleBuilder,
    WasmMemoryLimits, V128_BSWAP128_LANES, V128_BSWAP16_LANES, V128_BSWAP32_LANES,
    V128_BSWAP64_LANES, WASM_BINARY_MAGIC_VERSION, WASM_ENV_MODULE, WASM_INDIRECT_TABLE_NAME,
    WASM_MAX_32BIT_PAGES, WASM_MEMORY_NAME,
};

use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use rust_alloc::boxed::Box;
use rust_alloc::string::String;
use rust_alloc::sync::Arc;
use rust_alloc::vec::Vec;

use crate::sync::{cit_warn, Mutex, OnceLock, RwLock};

use crate::alloc::AllocError;
use crate::sandbox::{CodePointerHandle, CodePointerTable, FunctionKind};

/// Default maximum number of concurrently live WebAssembly JIT functions per [`WasmJitArena`].
pub const DEFAULT_WASM_CPT_CAPACITY: usize = 65_536;

/// Lock-free atomic mirror length (`1,025` entries = `8 KiB`) covering indices `0..1025`.
const FAST_WASM_CPT_LEN: usize = 1_025;
/// Empty/revoked sentinel for `fast_cpt` (`low 4 bits == 0xF == FunctionKind::Invalid`).
const EMPTY_WASM_FAST_CPT: u64 = u64::MAX;
const HANDLE_KIND_MASK: u32 = 0xF;

static GLOBAL_COMPILER_INSTALLED: AtomicBool = AtomicBool::new(false);

#[inline]
fn pack_wasm_fast_cpt(table_index: u32, handle: CodePointerHandle) -> Option<u64> {
    if table_index == 0 {
        return None;
    }
    let packed = (u64::from(table_index) << 32) | u64::from(handle.as_raw());
    (packed != EMPTY_WASM_FAST_CPT).then_some(packed)
}

#[inline]
fn unpack_wasm_fast_cpt(packed: u64, handle: CodePointerHandle) -> Option<u32> {
    if packed == EMPTY_WASM_FAST_CPT || (packed as u32) != handle.as_raw() {
        return None;
    }
    let idx = (packed >> 32) as u32;
    (idx != 0).then_some(idx)
}

/// Pluggable host callback that compiles dynamic `.wasm` modules and installs their exports into
/// the active WebAssembly instance's `__indirect_function_table`.
pub trait WasmHostCompiler: Send + Sync + 'static {
    /// Compiles `wasm_bytes`, links `"env"` imports (`memory`, `__indirect_function_table`, and
    /// `helpers`), installs each symbol in `export_names` into `__indirect_function_table`, and
    /// returns the corresponding non-zero `u32` table slot indices in exact `export_names` order.
    ///
    /// # Errors
    /// Returns a human-readable error message if validation, compilation, linking, or table growth
    /// fails (for example, under a strict CSP lacking `'wasm-unsafe-eval'`).
    fn compile_and_link(
        &self,
        wasm_bytes: &[u8],
        helpers: &[WasmHelperBinding],
        export_names: &[&str],
    ) -> Result<Vec<u32>, String>;

    /// Clears `table_indices` back to `null` in `__indirect_function_table` and recycles them onto
    /// the host's slot free-list.
    fn revoke_slots(&self, table_indices: &[u32]);
}

fn global_compiler_cell() -> &'static RwLock<Option<Arc<dyn WasmHostCompiler>>> {
    static CELL: OnceLock<RwLock<Option<Arc<dyn WasmHostCompiler>>>> = OnceLock::new();
    CELL.get_or_init(|| RwLock::new(None))
}

/// Registers the process-wide [`WasmHostCompiler`] used by [`WasmJitArena::global`] and
/// [`WasmJitSlot::publish_module`].
pub fn install_wasm_host_compiler(compiler: Arc<dyn WasmHostCompiler>) {
    let mut slot = global_compiler_cell().write();
    *slot = Some(compiler);
    GLOBAL_COMPILER_INSTALLED.store(true, Ordering::Release);
}

/// Removes any registered process-wide [`WasmHostCompiler`] (causing [`is_wasm_jit_available`] to
/// return `false` so frontends cleanly route to their fallback tier).
pub fn clear_wasm_host_compiler() {
    let mut slot = global_compiler_cell().write();
    *slot = None;
    GLOBAL_COMPILER_INSTALLED.store(false, Ordering::Release);
}

/// Returns a clone of the currently installed global [`WasmHostCompiler`], if any.
#[must_use]
pub fn active_wasm_host_compiler() -> Option<Arc<dyn WasmHostCompiler>> {
    if !GLOBAL_COMPILER_INSTALLED.load(Ordering::Acquire) {
        return None;
    }
    global_compiler_cell().read().clone()
}

/// Returns `true` when a [`WasmHostCompiler`] is registered and ready to compile dynamic `.wasm`
/// JIT modules.
#[inline]
#[must_use]
pub fn is_wasm_jit_available() -> bool {
    GLOBAL_COMPILER_INSTALLED.load(Ordering::Acquire)
}

/// Live occupancy snapshot of a [`WasmJitArena`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WasmArenaStats {
    /// Number of currently live exported Wasm JIT function slots.
    pub live_slots: usize,
    /// Total `.wasm` binary code bytes accounted against live modules in this arena.
    pub live_wasm_bytes: usize,
    /// Optional hard `.wasm` code byte ceiling (`None` when unbounded).
    pub max_bytes: Option<usize>,
}

struct WasmJitArenaInner {
    cpt: Mutex<CodePointerTable>,
    fast_cpt: Box<[AtomicU64]>,
    compiler_override: Option<Arc<dyn WasmHostCompiler>>,
    live_slots: AtomicUsize,
    live_wasm_bytes: AtomicUsize,
    max_bytes: Option<usize>,
}

impl WasmJitArenaInner {
    #[inline]
    fn publish_fast_cpt(&self, handle: CodePointerHandle, table_index: u32) {
        if let Some(slot) = self.fast_cpt.get(handle.index() as usize) {
            if let Some(packed) = pack_wasm_fast_cpt(table_index, handle) {
                slot.store(packed, Ordering::Release);
            }
        }
    }

    #[inline]
    fn clear_fast_cpt(&self, handle: CodePointerHandle) {
        if let Some(slot) = self.fast_cpt.get(handle.index() as usize) {
            slot.store(EMPTY_WASM_FAST_CPT, Ordering::Release);
        }
    }

    #[inline]
    fn resolve_fast(&self, handle: CodePointerHandle, expected: FunctionKind) -> Option<u32> {
        if expected == FunctionKind::Invalid || (handle.0 & HANDLE_KIND_MASK) != (expected as u32) {
            return None;
        }
        if let Some(slot) = self.fast_cpt.get(handle.index() as usize) {
            return unpack_wasm_fast_cpt(slot.load(Ordering::Acquire), handle);
        }
        let ptr = self.cpt.lock().get_code_ptr_typed(handle, expected)?;
        u32::try_from(ptr.addr()).ok().filter(|&idx| idx != 0)
    }
}

/// Arena managing dynamically compiled WebAssembly JIT function slots, forward-edge CFI
/// [`CodePointerHandle`]s, and optional per-isolate code-size budgets.
#[derive(Clone)]
pub struct WasmJitArena {
    inner: Arc<WasmJitArenaInner>,
}

impl core::fmt::Debug for WasmJitArena {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("WasmJitArena").field("stats", &self.stats()).finish()
    }
}

impl Default for WasmJitArena {
    fn default() -> Self {
        Self::new()
    }
}

impl WasmJitArena {
    /// Creates an unbounded [`WasmJitArena`] delegating module compilation to the global
    /// [`WasmHostCompiler`].
    #[must_use]
    pub fn new() -> Self {
        Self::build(None, None)
    }

    /// Creates a [`WasmJitArena`] enforcing a hard ceiling of `max_bytes` of live `.wasm` JIT
    /// bytecode (returning [`AllocError::BudgetExceeded`] when exceeded).
    #[must_use]
    pub fn with_max_bytes(max_bytes: usize) -> Self {
        Self::build(Some(max_bytes), None)
    }

    /// Creates a [`WasmJitArena`] bound to a dedicated `compiler` (with an optional `max_bytes`
    /// code budget), isolated from the process-wide compiler registry.
    #[must_use]
    pub fn with_compiler(compiler: Arc<dyn WasmHostCompiler>, max_bytes: Option<usize>) -> Self {
        Self::build(max_bytes, Some(compiler))
    }

    fn build(max_bytes: Option<usize>, compiler: Option<Arc<dyn WasmHostCompiler>>) -> Self {
        let mut fast_vec = Vec::with_capacity(FAST_WASM_CPT_LEN);
        fast_vec.resize_with(FAST_WASM_CPT_LEN, || AtomicU64::new(EMPTY_WASM_FAST_CPT));
        Self {
            inner: Arc::new(WasmJitArenaInner {
                cpt: Mutex::new(CodePointerTable::new(DEFAULT_WASM_CPT_CAPACITY)),
                fast_cpt: fast_vec.into_boxed_slice(),
                compiler_override: compiler,
                live_slots: AtomicUsize::new(0),
                live_wasm_bytes: AtomicUsize::new(0),
                max_bytes,
            }),
        }
    }

    /// Returns the shared process-wide default [`WasmJitArena`].
    #[must_use]
    pub fn global() -> &'static Self {
        static GLOBAL: OnceLock<WasmJitArena> = OnceLock::new();
        GLOBAL.get_or_init(Self::new)
    }

    /// Returns `true` if this arena has an active [`WasmHostCompiler`].
    #[inline]
    #[must_use]
    pub fn is_available(&self) -> bool {
        self.inner.compiler_override.is_some() || is_wasm_jit_available()
    }

    /// Returns a live snapshot of slot count and accounted `.wasm` code bytes.
    #[must_use]
    pub fn stats(&self) -> WasmArenaStats {
        WasmArenaStats {
            live_slots: self.inner.live_slots.load(Ordering::Relaxed),
            live_wasm_bytes: self.inner.live_wasm_bytes.load(Ordering::Relaxed),
            max_bytes: self.inner.max_bytes,
        }
    }

    fn resolve_compiler(&self) -> Option<Arc<dyn WasmHostCompiler>> {
        self.inner.compiler_override.clone().or_else(active_wasm_host_compiler)
    }

    fn try_reserve_bytes(&self, bytes: usize) -> Result<(), AllocError> {
        let Some(limit) = self.inner.max_bytes else {
            self.inner.live_wasm_bytes.fetch_add(bytes, Ordering::Relaxed);
            return Ok(());
        };
        let mut cur = self.inner.live_wasm_bytes.load(Ordering::Relaxed);
        loop {
            let next = cur.checked_add(bytes).ok_or(AllocError::BudgetExceeded {
                requested: bytes,
                live: cur,
                limit,
            })?;
            if next > limit {
                return Err(AllocError::BudgetExceeded { requested: bytes, live: cur, limit });
            }
            match self.inner.live_wasm_bytes.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Ok(()),
                Err(actual) => cur = actual,
            }
        }
    }

    /// Compiles, links, and registers all exports of `module`, returning one RAII [`WasmJitSlot`]
    /// per exported function in declaration order.
    ///
    /// # Errors
    /// Returns [`AllocError`] if `module` is empty, has no exports, contains an invalid
    /// [`FunctionKind`], exceeds the arena byte budget, exhausts [`CodePointerTable`] capacity, or
    /// is rejected by the active [`WasmHostCompiler`].
    pub fn publish(&self, module: &BuiltWasmJitModule) -> Result<Vec<WasmJitSlot>, AllocError> {
        if module.wasm_bytes.is_empty() || module.exports.is_empty() {
            return Err(AllocError::ZeroLen);
        }
        if !module.wasm_bytes.starts_with(&WASM_BINARY_MAGIC_VERSION) {
            return Err(AllocError::WasmCompile(String::from(
                "invalid WebAssembly binary preamble (expected \\0asm v1)",
            )));
        }
        if module.exports.iter().any(|e| !e.kind.is_valid()) {
            return Err(AllocError::Unsupported("invalid FunctionKind tag for Wasm export"));
        }
        validate_module_names(module)?;
        let compiler = self.resolve_compiler().ok_or(AllocError::Unsupported(
            "no WebAssembly JIT host compiler installed (call install_wasm_host_compiler)",
        ))?;

        let wasm_len = module.wasm_bytes.len();
        self.try_reserve_bytes(wasm_len)?;
        let lease = Arc::new(WasmModuleLease { arena: Arc::clone(&self.inner), wasm_len });

        let export_names: Vec<&str> = module.exports.iter().map(|e| e.name.as_str()).collect();
        let raw_slots =
            match compiler.compile_and_link(&module.wasm_bytes, &module.helpers, &export_names) {
                Ok(slots)
                    if slots.len() == export_names.len()
                        && !slots.contains(&0)
                        && all_unique_slots(&slots) =>
                {
                    slots
                }
                Ok(slots) => {
                    let mut non_zero: Vec<u32> = slots.into_iter().filter(|&s| s != 0).collect();
                    non_zero.sort_unstable();
                    non_zero.dedup();
                    if !non_zero.is_empty() {
                        compiler.revoke_slots(&non_zero);
                    }
                    return Err(AllocError::WasmCompile(String::from(
                        "host compiler returned mismatched, zero, or duplicate slot indices",
                    )));
                }
                Err(msg) => return Err(AllocError::WasmCompile(msg)),
            };

        let mut cpt = self.inner.cpt.lock();
        if !cpt.can_register_n_within(raw_slots.len(), DEFAULT_WASM_CPT_CAPACITY) {
            drop(cpt);
            compiler.revoke_slots(&raw_slots);
            return Err(AllocError::Unsupported("Wasm CodePointerTable capacity exhausted"));
        }

        let mut registered: Vec<(u32, CodePointerHandle)> = Vec::with_capacity(raw_slots.len());
        for (&table_index, spec) in raw_slots.iter().zip(module.exports.iter()) {
            let synthetic_ptr = ptr::without_provenance::<u8>(table_index as usize);
            let Ok(handle) = cpt.try_register_code_typed(synthetic_ptr, spec.kind) else {
                for &(_, prev_handle) in &registered {
                    if cpt.revoke_handle(prev_handle) {
                        self.inner.clear_fast_cpt(prev_handle);
                    }
                }
                drop(cpt);
                compiler.revoke_slots(&raw_slots);
                return Err(AllocError::Unsupported("Wasm CPT registration failed"));
            };
            self.inner.publish_fast_cpt(handle, table_index);
            registered.push((table_index, handle));
        }
        drop(cpt);
        self.inner.live_slots.fetch_add(registered.len(), Ordering::Relaxed);
        let out = registered
            .into_iter()
            .map(|(table_index, handle)| WasmJitSlot {
                arena: Arc::clone(&self.inner),
                compiler: Arc::clone(&compiler),
                _lease: Arc::clone(&lease),
                table_index,
                handle,
                wasm_len,
                revoked: false,
            })
            .collect();
        Ok(out)
    }

    /// Resolves `handle` in this arena's [`CodePointerTable`], verifying `expected`
    /// [`FunctionKind`] and the 8-bit ABA generation counter before returning the `u32` table slot.
    #[inline]
    #[must_use]
    pub fn resolve_typed(&self, handle: CodePointerHandle, expected: FunctionKind) -> Option<u32> {
        self.inner.resolve_fast(handle, expected)
    }
}

fn validate_module_names(module: &BuiltWasmJitModule) -> Result<(), AllocError> {
    let mut seen_exports: Vec<&str> = Vec::with_capacity(module.exports.len());
    for spec in &module.exports {
        let name = spec.name.as_str();
        if name.is_empty()
            || name.as_bytes().contains(&0)
            || builder::RESERVED_JS_PROPERTY_NAMES.contains(&name)
        {
            return Err(AllocError::WasmCompile(format!(
                "invalid or reserved export name '{name}'"
            )));
        }
        seen_exports.push(name);
    }
    seen_exports.sort_unstable();
    if seen_exports.windows(2).any(|w| w[0] == w[1]) {
        return Err(AllocError::WasmCompile(String::from("duplicate Wasm export name in module")));
    }
    let mut seen_helpers: Vec<&str> = Vec::with_capacity(module.helpers.len());
    for helper in &module.helpers {
        let name = helper.name.as_str();
        if name.is_empty()
            || name.as_bytes().contains(&0)
            || name == WASM_MEMORY_NAME
            || name == WASM_INDIRECT_TABLE_NAME
            || builder::RESERVED_JS_PROPERTY_NAMES.contains(&name)
        {
            return Err(AllocError::WasmCompile(format!(
                "invalid or reserved helper import name '{name}'"
            )));
        }
        seen_helpers.push(name);
    }
    seen_helpers.sort_unstable();
    if seen_helpers.windows(2).any(|w| w[0] == w[1]) {
        return Err(AllocError::WasmCompile(String::from(
            "duplicate Wasm helper import name in module",
        )));
    }
    Ok(())
}

fn all_unique_slots(slots: &[u32]) -> bool {
    if slots.len() <= 1 {
        return true;
    }
    let mut sorted = slots.to_vec();
    sorted.sort_unstable();
    sorted.windows(2).all(|w| w[0] != w[1])
}

struct WasmModuleLease {
    arena: Arc<WasmJitArenaInner>,
    wasm_len: usize,
}

impl Drop for WasmModuleLease {
    fn drop(&mut self) {
        self.arena.live_wasm_bytes.fetch_sub(self.wasm_len, Ordering::Relaxed);
    }
}

/// Owned RAII lease for one dynamically JIT-compiled WebAssembly function installed in
/// `__indirect_function_table` and protected by [`CodePointerTable`] forward-edge CFI.
///
/// Dropping a [`WasmJitSlot`] immediately revokes its [`CodePointerHandle`] (advancing the 8-bit
/// ABA generation counter) and clears its `__indirect_function_table` slot back to `null`.
pub struct WasmJitSlot {
    arena: Arc<WasmJitArenaInner>,
    compiler: Arc<dyn WasmHostCompiler>,
    _lease: Arc<WasmModuleLease>,
    table_index: u32,
    handle: CodePointerHandle,
    wasm_len: usize,
    revoked: bool,
}

impl core::fmt::Debug for WasmJitSlot {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("WasmJitSlot")
            .field("table_index", &self.table_index)
            .field("handle", &self.handle)
            .field("kind", &self.handle.kind())
            .field("wasm_len", &self.wasm_len)
            .finish()
    }
}

impl WasmJitSlot {
    /// Publishes `module` into [`WasmJitArena::global`].
    ///
    /// # Errors
    /// Propagates any [`AllocError`] from [`WasmJitArena::publish`].
    pub fn publish_module(module: &BuiltWasmJitModule) -> Result<Vec<Self>, AllocError> {
        WasmJitArena::global().publish(module)
    }

    /// Non-zero function-table index in `__indirect_function_table`.
    #[inline]
    #[must_use]
    pub const fn table_index(&self) -> u32 {
        self.table_index
    }

    /// Returns `table_index as usize`, matching the `extern "C" fn` representation on `wasm32`.
    #[inline]
    #[must_use]
    pub const fn as_fn_addr(&self) -> usize {
        self.table_index as usize
    }

    /// Forward-edge CFI + ABA generation handle registered in the owning [`WasmJitArena`].
    #[inline]
    #[must_use]
    pub const fn handle(&self) -> CodePointerHandle {
        self.handle
    }

    /// Forward-edge CFI [`FunctionKind`] of this exported Wasm function.
    #[inline]
    #[must_use]
    pub const fn kind(&self) -> FunctionKind {
        self.handle.kind()
    }

    /// Byte length of the parent `.wasm` module containing this export.
    #[inline]
    #[must_use]
    pub const fn wasm_len(&self) -> usize {
        self.wasm_len
    }

    /// Re-verifies this slot's [`CodePointerHandle`] against `expected` [`FunctionKind`] and ABA
    /// generation counter, returning `Some(table_index)` on match or `None` on mismatch.
    #[inline]
    #[must_use]
    pub fn resolve_verified_typed(&self, expected: FunctionKind) -> Option<u32> {
        let idx = self.arena.resolve_fast(self.handle, expected)?;
        (idx == self.table_index).then_some(idx)
    }

    /// Re-verifies this slot under [`FunctionKind::JitEntry`].
    #[inline]
    #[must_use]
    pub fn resolve_verified(&self) -> Option<u32> {
        self.resolve_verified_typed(FunctionKind::JitEntry)
    }

    /// Revokes a batch of [`WasmJitSlot`]s in a single host table call whenever consecutive slots
    /// share the same compiler and arena.
    pub fn drop_batch(mut slots: Vec<Self>) {
        if slots.len() <= 1 {
            return;
        }
        let first_arena = Arc::as_ptr(&slots[0].arena);
        let uniform = slots.iter().all(|s| {
            Arc::as_ptr(&s.arena) == first_arena && Arc::ptr_eq(&s.compiler, &slots[0].compiler)
        });
        if !uniform {
            return;
        }
        let shared_arena = Arc::clone(&slots[0].arena);
        let shared_compiler = Arc::clone(&slots[0].compiler);
        let mut indices = Vec::with_capacity(slots.len());
        {
            let mut cpt = shared_arena.cpt.lock();
            for slot in &mut slots {
                if !slot.revoked {
                    if cpt.revoke_handle(slot.handle) {
                        shared_arena.clear_fast_cpt(slot.handle);
                    } else {
                        cit_warn!(
                            "cit: WasmJitSlot::drop_batch CPT handle {:#x} already revoked",
                            slot.handle.as_raw()
                        );
                    }
                    indices.push(slot.table_index);
                    slot.revoked = true;
                }
            }
        }
        if !indices.is_empty() {
            shared_compiler.revoke_slots(&indices);
            shared_arena.live_slots.fetch_sub(indices.len(), Ordering::Relaxed);
        }
    }
}

impl Drop for WasmJitSlot {
    fn drop(&mut self) {
        if self.revoked {
            return;
        }
        self.revoked = true;
        {
            let mut cpt = self.arena.cpt.lock();
            if cpt.revoke_handle(self.handle) {
                self.arena.clear_fast_cpt(self.handle);
            } else {
                cit_warn!(
                    "cit: WasmJitSlot::drop CPT handle {:#x} already revoked",
                    self.handle.as_raw()
                );
            }
        }
        self.compiler.revoke_slots(&[self.table_index]);
        self.arena.live_slots.fetch_sub(1, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests;
