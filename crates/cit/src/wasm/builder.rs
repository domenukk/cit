//! Structured WebAssembly 2.0 + SIMD128 JIT module builder ([`WasmJitModuleBuilder`]).
//!
//! Available on every host target (native 64-bit and `wasm32`) so language frontends (`cit-lua`,
//! `cit-js`, and custom frontends built on [`crate::frontend::JitFrontend`]) can emit compact,
//! relocation-free `.wasm` JIT modules sharing the host module's linear memory and indirect
//! function table, and unit-test their output natively alongside `wasm32` execution.

use rust_alloc::borrow::ToOwned;
use rust_alloc::string::{String, ToString};
use rust_alloc::vec::Vec;

use thiserror::Error;
use wasm_encoder::{
    CodeSection, DataSection, EntityType, ExportKind, ExportSection, Function, FunctionSection,
    ImportSection, Instruction, MemArg, MemArgTarget, MemoryType, Module, RefType, TableType,
    TypeSection, ValType,
};

use crate::sandbox::FunctionKind;
use crate::sync::{FxBuildHasher, HashSet};

/// Export count threshold above which duplicate-export checks promote from a linear scan to a
/// `BTreeSet`.
const EXPORT_DEDUP_SET_THRESHOLD: usize = 8;

/// Canonical 8-byte WebAssembly binary preamble (`\0asm` + version `1`).
pub const WASM_BINARY_MAGIC_VERSION: [u8; 8] = [0x00, b'a', b's', b'm', 0x01, 0x00, 0x00, 0x00];

/// Reserved JS/object prototype property names rejected on both helper imports and exports.
pub(super) const RESERVED_JS_PROPERTY_NAMES: [&str; 3] = ["__proto__", "constructor", "prototype"];

/// Errors returned by fallible [`WasmJitModuleBuilder`] and [`WasmMemoryLimits`] APIs so
/// WebAssembly 2.0 JIT callers (such as Wasm-in-Wasm P-code compilers) never panic on bad inputs.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum WasmBuildError {
    /// Declared 32-bit linear memory page limit exceeded [`WASM_MAX_32BIT_PAGES`] or `max < min`.
    #[error(
        "invalid 32-bit Wasm memory limits (min={min_pages}, max={max_pages:?}, limit={WASM_MAX_32BIT_PAGES})"
    )]
    InvalidMemoryLimits {
        /// Requested initial page count.
        min_pages: u32,
        /// Requested maximum page count, if specified.
        max_pages: Option<u32>,
    },
    /// Helper import declared after at least one defined function had already been added.
    #[error("Wasm helper import '{name}' must be declared before adding defined functions")]
    LateHelperImport {
        /// Helper import identifier.
        name: String,
    },
    /// Import or export name is empty or contains a NUL byte.
    #[error("Wasm {kind} name must be non-empty and free of NUL bytes")]
    InvalidIdentifier {
        /// `"helper import"` or `"export"`.
        kind: &'static str,
    },
    /// Import or export name collides with a reserved `"env"` / JavaScript prototype property.
    #[error("Wasm {kind} name '{name}' collides with a reserved env/JS property name")]
    ReservedName {
        /// `"helper import"` or `"export"`.
        kind: &'static str,
        /// Offending identifier.
        name: String,
    },
    /// Same helper import name was re-declared with a different type signature or table index.
    #[error("Wasm helper import '{name}' re-declared with mismatched signature or table_index")]
    HelperMismatch {
        /// Helper import identifier.
        name: String,
    },
    /// Two defined functions requested the same exported symbol name (invalid Wasm 2.0 module).
    #[error("duplicate Wasm export name '{name}'")]
    DuplicateExport {
        /// Duplicated export identifier.
        name: String,
    },
    /// Exported function specified [`FunctionKind::Invalid`].
    #[error("invalid FunctionKind tag for Wasm export '{name}'")]
    InvalidFunctionKind {
        /// Export identifier.
        name: String,
    },
    /// Index space (`type`, `func`, or `data`) exceeded `u32::MAX`.
    #[error("Wasm {space} index space overflow")]
    IndexOverflow {
        /// Section name.
        space: &'static str,
    },
}

/// Constructs a [`MemArg`] targeting default linear memory `0` at byte `offset` with `align`
/// (`log2` alignment: `0` = 1-byte, `2` = 4-byte, `3` = 8-byte, `4` = 16-byte `v128`).
#[inline]
#[must_use]
pub const fn mem_arg(offset: u64, align: u32) -> MemArg {
    MemArg { offset, align, target: MemArgTarget::Memory(0), ordering: None }
}

/// Constructs a 16-byte naturally aligned (`align = 4`) [`MemArg`] targeting linear memory `0` for
/// SIMD128 `v128.load` / `v128.store` instructions.
#[inline]
#[must_use]
pub const fn mem_arg_v128(offset: u64) -> MemArg {
    mem_arg(offset, 4)
}

/// Constructs a 1-byte unaligned (`align = 0`) [`MemArg`] targeting linear memory `0` (for
/// arbitrary-alignment guest scalar or `v128` memory accesses).
#[inline]
#[must_use]
pub const fn mem_arg_unaligned(offset: u64) -> MemArg {
    mem_arg(offset, 0)
}

/// SIMD128 `i8x16.swizzle` / `i8x16.shuffle` lane mask byte-swapping each `i16x8` lane (endian flip).
pub const V128_BSWAP16_LANES: [u8; 16] = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14];

/// SIMD128 `i8x16.swizzle` / `i8x16.shuffle` lane mask byte-swapping each `i32x4` lane (endian flip).
pub const V128_BSWAP32_LANES: [u8; 16] = [3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12];

/// SIMD128 `i8x16.swizzle` / `i8x16.shuffle` lane mask byte-swapping each `i64x2` lane (endian flip).
pub const V128_BSWAP64_LANES: [u8; 16] = [7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8];

/// SIMD128 `i8x16.swizzle` / `i8x16.shuffle` lane mask reversing all 16 bytes of a 128-bit vector.
pub const V128_BSWAP128_LANES: [u8; 16] = [15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0];

/// Encodes 16 raw little-endian bytes as the `i128` immediate expected by
/// [`Instruction::V128Const`].
#[inline]
#[must_use]
pub const fn v128_const_bytes(bytes: [u8; 16]) -> i128 {
    i128::from_le_bytes(bytes)
}

/// Emits `v128.const <lanes>; i8x16.swizzle` into `func` to permute/byte-swap the `v128` value on
/// top of the Wasm operand stack (for example with [`V128_BSWAP32_LANES`]).
#[inline]
pub fn emit_v128_swizzle_mask(func: &mut Function, lanes: [u8; 16]) {
    func.instruction(&Instruction::V128Const(v128_const_bytes(lanes)));
    func.instruction(&Instruction::I8x16Swizzle);
}

/// Default WebAssembly import module name (`"env"`) for shared linear memory, the indirect
/// function table, and host runtime helpers.
pub const WASM_ENV_MODULE: &str = "env";
/// Standard export/import name (`"memory"`) for shared WebAssembly linear memory.
pub const WASM_MEMORY_NAME: &str = "memory";
/// Standard export/import name (`"__indirect_function_table"`) emitted by LLVM `wasm-ld`.
pub const WASM_INDIRECT_TABLE_NAME: &str = "__indirect_function_table";
/// Maximum page count (`65,536` x `64 KiB` = `4 GiB`) addressable by 32-bit WebAssembly linear
/// memory, used as the default upper bound when enabling shared memory via
/// [`WasmJitModuleBuilder::set_shared_memory`].
pub const WASM_MAX_32BIT_PAGES: u32 = 65_536;

/// Reserved `"env"` import field names that helper imports must never shadow or pollute.
const RESERVED_ENV_HELPER_NAMES: [&str; 5] =
    [WASM_MEMORY_NAME, WASM_INDIRECT_TABLE_NAME, "__proto__", "constructor", "prototype"];

/// Linear-memory limits for the imported `("env", "memory")` descriptor in [`WasmJitModuleBuilder`].
///
/// The WebAssembly Threads specification requires every shared linear memory to declare an
/// explicit maximum page limit (`limits` flag `0x03`). Encoding shared vs. unshared memory as
/// distinct enum variants makes emitting an invalid `shared: true, maximum: None` module
/// unrepresentable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WasmMemoryLimits {
    /// Standard unshared linear memory (`limits` flag `0x00` without maximum, `0x01` with maximum).
    Unshared {
        /// Initial minimum page count (`64 KiB` per page).
        min_pages: u32,
        /// Optional maximum page count (must be `>= min_pages` when `Some`).
        max_pages: Option<u32>,
    },
    /// Shared (`atomics`) linear memory (`limits` flag `0x03`), requiring an explicit maximum page
    /// limit (`max_pages >= min_pages`).
    Shared {
        /// Initial minimum page count (`64 KiB` per page).
        min_pages: u32,
        /// Required maximum page count (`>= min_pages`).
        max_pages: u32,
    },
}

impl WasmMemoryLimits {
    /// Validates that 32-bit linear-memory limits satisfy `min <= max` and `<= WASM_MAX_32BIT_PAGES`.
    ///
    /// # Errors
    /// Returns [`WasmBuildError::InvalidMemoryLimits`] on out-of-range or inverted bounds.
    pub const fn validate(self) -> Result<(), WasmBuildError> {
        match self {
            Self::Unshared { min_pages, max_pages: Some(max_pages) } => {
                if min_pages > WASM_MAX_32BIT_PAGES
                    || max_pages > WASM_MAX_32BIT_PAGES
                    || max_pages < min_pages
                {
                    return Err(WasmBuildError::InvalidMemoryLimits {
                        min_pages,
                        max_pages: Some(max_pages),
                    });
                }
            }
            Self::Unshared { min_pages, max_pages: None } => {
                if min_pages > WASM_MAX_32BIT_PAGES {
                    return Err(WasmBuildError::InvalidMemoryLimits { min_pages, max_pages: None });
                }
            }
            Self::Shared { min_pages, max_pages } => {
                if min_pages > WASM_MAX_32BIT_PAGES
                    || max_pages > WASM_MAX_32BIT_PAGES
                    || max_pages < min_pages
                {
                    return Err(WasmBuildError::InvalidMemoryLimits {
                        min_pages,
                        max_pages: Some(max_pages),
                    });
                }
            }
        }
        Ok(())
    }

    const fn to_memory_type(self) -> MemoryType {
        match self {
            Self::Unshared { min_pages, max_pages } => MemoryType {
                minimum: min_pages as u64,
                maximum: match max_pages {
                    Some(max) => Some(max as u64),
                    None => None,
                },
                memory64: false,
                shared: false,
                page_size_log2: None,
            },
            Self::Shared { min_pages, max_pages } => MemoryType {
                minimum: min_pages as u64,
                maximum: Some(max_pages as u64),
                memory64: false,
                shared: true,
                page_size_log2: None,
            },
        }
    }
}

/// Binding of an imported host runtime helper function inside a [`BuiltWasmJitModule`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WasmHelperBinding {
    /// Import field name inside module `"env"` (e.g. `"rt_alloc"` or `"jit_gen_add"`).
    pub name: String,
    /// Non-zero function-table index of the Rust `extern "C" fn` in `__indirect_function_table`
    /// (`helper_fn as usize as u32` on `wasm32`).
    pub table_index: u32,
}

/// Exported JIT function descriptor in a [`BuiltWasmJitModule`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WasmExportSpec {
    /// Exported symbol name inside the emitted `.wasm` module.
    pub name: String,
    /// Forward-edge CFI [`FunctionKind`] registered when the function is installed into
    /// [`crate::CodePointerTable`].
    pub kind: FunctionKind,
}

/// Finalized binary WebAssembly JIT module ready for dynamic instantiation via
/// [`super::WasmJitArena::publish`] or [`super::WasmJitSlot::publish_module`].
#[derive(Debug, Clone)]
pub struct BuiltWasmJitModule {
    /// Complete binary `.wasm` module (`\0asm\x01\0\0\0...`).
    pub wasm_bytes: Vec<u8>,
    /// Host runtime helpers imported under `"env"` that the loader binds from
    /// `__indirect_function_table`.
    pub helpers: Vec<WasmHelperBinding>,
    /// Exported JIT entrypoints (in declaration order) to install into the executable table.
    pub exports: Vec<WasmExportSpec>,
}

impl BuiltWasmJitModule {
    /// Byte length of the encoded binary `.wasm` module.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.wasm_bytes.len()
    }

    /// Returns `true` if `wasm_bytes` is empty.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.wasm_bytes.is_empty()
    }
}

#[derive(Clone, PartialEq, Eq)]
struct SigKey {
    params: Vec<ValType>,
    results: Vec<ValType>,
}

struct DefinedFunc {
    type_idx: u32,
    export: Option<WasmExportSpec>,
    body: Vec<u8>,
}

enum DataSeg {
    Passive(Vec<u8>),
}

/// Builder for compact binary WebAssembly 2.0 + SIMD128 JIT modules sharing the host instance's
/// linear memory and optional `__indirect_function_table`.
///
/// Function indices follow the standard WebAssembly index space: all [`Self::import_helper`] calls
/// MUST precede [`Self::add_function`] (see [`Self::imported_function_count`]) so imported helper
/// indices occupy `0..num_imports` and defined functions occupy `num_imports..(num_imports + num_defined)`.
pub struct WasmJitModuleBuilder {
    memory_limits: Option<WasmMemoryLimits>,
    indirect_table_min: Option<u64>,
    sigs: Vec<SigKey>,
    helper_imports: Vec<(String, u32, u32)>,
    defined: Vec<DefinedFunc>,
    data_segs: Vec<DataSeg>,
    export_count: usize,
    export_names: Option<HashSet<String>>,
}

impl Default for WasmJitModuleBuilder {
    fn default() -> Self {
        Self::new(1)
    }
}

impl WasmJitModuleBuilder {
    /// Creates a new JIT module builder importing `("env", "memory")` with at least
    /// `min_memory_pages` (`64 KiB` each).
    #[must_use]
    pub const fn new(min_memory_pages: u32) -> Self {
        Self {
            memory_limits: Some(WasmMemoryLimits::Unshared {
                min_pages: min_memory_pages,
                max_pages: None,
            }),
            indirect_table_min: None,
            sigs: Vec::new(),
            helper_imports: Vec::new(),
            defined: Vec::new(),
            data_segs: Vec::new(),
            export_count: 0,
            export_names: None,
        }
    }

    /// Creates a standalone `.wasm` module builder that does not import linear memory (useful for
    /// pure scalar kernels and unit tests).
    #[must_use]
    pub const fn new_standalone() -> Self {
        Self {
            memory_limits: None,
            indirect_table_min: None,
            sigs: Vec::new(),
            helper_imports: Vec::new(),
            defined: Vec::new(),
            data_segs: Vec::new(),
            export_count: 0,
            export_names: None,
        }
    }

    /// Configures explicit linear-memory limits for the imported `("env", "memory")` descriptor.
    ///
    /// # Errors
    /// Returns [`WasmBuildError::InvalidMemoryLimits`] if `max_pages < min_pages` or exceeds 4 GiB.
    #[inline]
    pub fn set_memory_limits(
        &mut self,
        limits: WasmMemoryLimits,
    ) -> Result<&mut Self, WasmBuildError> {
        self.try_set_memory_limits(limits)
    }

    /// Configures whether the imported `("env", "memory")` is a shared (`atomics`) memory.
    ///
    /// When `shared == true`, guarantees a spec-compliant explicit maximum page limit (preserving
    /// any previously configured maximum or defaulting to `WASM_MAX_32BIT_PAGES.max(min_pages)`).
    /// Prefer [`Self::set_memory_limits`] when an exact maximum page bound is known.
    #[inline]
    pub fn set_shared_memory(&mut self, shared: bool) -> &mut Self {
        if let Some(current) = self.memory_limits {
            self.memory_limits = Some(match (current, shared) {
                (WasmMemoryLimits::Unshared { min_pages, max_pages }, true) => {
                    WasmMemoryLimits::Shared {
                        min_pages,
                        max_pages: max_pages.unwrap_or(WASM_MAX_32BIT_PAGES).max(min_pages),
                    }
                }
                (WasmMemoryLimits::Shared { min_pages, max_pages }, true) => {
                    WasmMemoryLimits::Shared { min_pages, max_pages: max_pages.max(min_pages) }
                }
                (
                    WasmMemoryLimits::Shared { min_pages, .. }
                    | WasmMemoryLimits::Unshared { min_pages, .. },
                    false,
                ) => WasmMemoryLimits::Unshared { min_pages, max_pages: None },
            });
        }
        self
    }

    /// Imports `("env", "__indirect_function_table")` (`funcref`) with at least `min_elements`
    /// slots, enabling `Instruction::CallIndirect` across dynamic closures and host callbacks.
    #[inline]
    pub fn import_indirect_table(&mut self, min_elements: u32) -> &mut Self {
        self.indirect_table_min = Some(u64::from(min_elements));
        self
    }

    /// Interns a `(params) -> (results)` function type signature and returns its `type_idx`
    /// (usable directly in `Instruction::CallIndirect { type_index, table_index: 0 }`).
    pub fn intern_type(&mut self, params: &[ValType], results: &[ValType]) -> u32 {
        if let Some(pos) = self.sigs.iter().position(|s| s.params == params && s.results == results)
        {
            return pos as u32;
        }
        let idx = self.sigs.len() as u32;
        self.sigs.push(SigKey { params: params.to_vec(), results: results.to_vec() });
        idx
    }

    /// Imports a host runtime helper function `("env", name)` backed by `table_index` in the
    /// host's `__indirect_function_table`, returning its WebAssembly `func_idx` for
    /// `Instruction::Call`.
    ///
    /// If `name` was already imported with an identical `(params, results)` signature and
    /// `table_index`, returns its existing `func_idx`.
    ///
    /// # Panics
    /// Panics if:
    /// - called after [`Self::add_function`], because WebAssembly numbers all imported functions
    ///   before defined functions;
    /// - `name` collides with a reserved `"env"`/JS property name (`"memory"`,
    ///   `"__indirect_function_table"`, `"__proto__"`, `"constructor"`, `"prototype"`); or
    /// - `name` was previously imported with a different signature or `table_index`.
    pub fn import_helper(
        &mut self,
        name: &str,
        params: &[ValType],
        results: &[ValType],
        table_index: u32,
    ) -> u32 {
        assert!(
            self.defined.is_empty(),
            "all Wasm helper imports must be declared before adding defined functions"
        );
        assert!(
            !RESERVED_ENV_HELPER_NAMES.contains(&name),
            "Wasm helper import name '{name}' collides with a reserved env/JS property name"
        );
        if let Some(pos) = self.helper_imports.iter().position(|(n, _, _)| n == name) {
            let (_, existing_type_idx, existing_table_index) = self.helper_imports[pos];
            let existing_sig = &self.sigs[existing_type_idx as usize];
            assert!(
                existing_sig.params == params && existing_sig.results == results,
                "Wasm helper import '{name}' re-declared with mismatched signature"
            );
            assert_eq!(
                existing_table_index, table_index,
                "Wasm helper import '{name}' re-declared with mismatched table_index \
                 (existing={existing_table_index}, new={table_index})"
            );
            return pos as u32;
        }
        let type_idx = self.intern_type(params, results);
        let func_idx = self.helper_imports.len() as u32;
        self.helper_imports.push((name.to_string(), type_idx, table_index));
        func_idx
    }

    /// Number of imported helper functions declared so far (also the `func_idx` of the first
    /// function added via [`Self::add_function`]).
    #[inline]
    #[must_use]
    pub fn imported_function_count(&self) -> u32 {
        self.helper_imports.len() as u32
    }

    fn push_function_raw(
        &mut self,
        export_name: Option<&str>,
        kind: FunctionKind,
        params: &[ValType],
        results: &[ValType],
        raw_body: Vec<u8>,
    ) -> u32 {
        let type_idx = self.intern_type(params, results);
        let func_idx = (self.helper_imports.len() + self.defined.len()) as u32;
        let export = export_name.map(|n| WasmExportSpec { name: n.to_string(), kind });
        self.record_export_name(export.as_ref());
        self.defined.push(DefinedFunc { type_idx, export, body: raw_body });
        func_idx
    }

    /// Adds a compiled WebAssembly function body (optionally exported under `export_name` with
    /// forward-edge CFI tag `kind`) and returns its WebAssembly `func_idx` for direct sibling
    /// calls (`Instruction::Call` / `Instruction::ReturnCall`).
    pub fn add_function(
        &mut self,
        export_name: Option<&str>,
        kind: FunctionKind,
        params: &[ValType],
        results: &[ValType],
        body: &Function,
    ) -> u32 {
        self.push_function_raw(export_name, kind, params, results, body.clone().into_raw_body())
    }

    /// Emits a new WebAssembly function body via `emit` (automatically appending the terminating
    /// `Instruction::End`), registers it with optional `export_name` and forward-edge CFI tag
    /// `kind`, and returns its WebAssembly `func_idx`.
    pub fn define_function<L>(
        &mut self,
        export_name: Option<&str>,
        kind: FunctionKind,
        params: &[ValType],
        results: &[ValType],
        locals: L,
        emit: impl FnOnce(&mut Function),
    ) -> u32
    where
        L: IntoIterator<Item = (u32, ValType)>,
        L::IntoIter: ExactSizeIterator,
    {
        let mut body = Function::new(locals);
        emit(&mut body);
        body.instruction(&Instruction::End);
        self.push_function_raw(export_name, kind, params, results, body.into_raw_body())
    }

    /// Fallibly configures `("env", "memory")` limits, validating `<= WASM_MAX_32BIT_PAGES`.
    ///
    /// # Errors
    /// Returns [`WasmBuildError::InvalidMemoryLimits`] when page limits are inverted or exceed 4 GiB.
    pub fn try_set_memory_limits(
        &mut self,
        limits: WasmMemoryLimits,
    ) -> Result<&mut Self, WasmBuildError> {
        limits.validate()?;
        self.memory_limits = Some(limits);
        Ok(self)
    }

    /// Fallibly imports a host runtime helper function without panicking on invalid inputs.
    ///
    /// # Errors
    /// Returns [`WasmBuildError`] on late import, empty/NUL/reserved name, mismatch, or overflow.
    pub fn try_import_helper(
        &mut self,
        name: &str,
        params: &[ValType],
        results: &[ValType],
        table_index: u32,
    ) -> Result<u32, WasmBuildError> {
        if !self.defined.is_empty() {
            return Err(WasmBuildError::LateHelperImport { name: name.to_owned() });
        }
        if name.is_empty() || name.as_bytes().contains(&0) {
            return Err(WasmBuildError::InvalidIdentifier { kind: "helper import" });
        }
        if RESERVED_ENV_HELPER_NAMES.contains(&name) {
            return Err(WasmBuildError::ReservedName {
                kind: "helper import",
                name: name.to_owned(),
            });
        }
        if let Some(pos) = self.helper_imports.iter().position(|(n, _, _)| n == name) {
            let (_, existing_type_idx, existing_table_index) = self.helper_imports[pos];
            let existing_sig = &self.sigs[existing_type_idx as usize];
            if existing_sig.params != params
                || existing_sig.results != results
                || existing_table_index != table_index
            {
                return Err(WasmBuildError::HelperMismatch { name: name.to_owned() });
            }
            return u32::try_from(pos).map_err(|_| WasmBuildError::IndexOverflow { space: "func" });
        }
        let func_idx = u32::try_from(self.helper_imports.len())
            .map_err(|_| WasmBuildError::IndexOverflow { space: "func" })?;
        let type_idx = self.try_intern_type(params, results)?;
        self.helper_imports.push((name.to_owned(), type_idx, table_index));
        Ok(func_idx)
    }

    fn try_intern_type(
        &mut self,
        params: &[ValType],
        results: &[ValType],
    ) -> Result<u32, WasmBuildError> {
        if let Some(pos) = self.sigs.iter().position(|s| s.params == params && s.results == results)
        {
            return u32::try_from(pos).map_err(|_| WasmBuildError::IndexOverflow { space: "type" });
        }
        let idx = u32::try_from(self.sigs.len())
            .map_err(|_| WasmBuildError::IndexOverflow { space: "type" })?;
        self.sigs.push(SigKey { params: params.to_vec(), results: results.to_vec() });
        Ok(idx)
    }

    fn has_export(&self, name: &str) -> bool {
        if let Some(set) = &self.export_names {
            set.contains(name)
        } else {
            self.defined.iter().any(|d| d.export.as_ref().is_some_and(|e| e.name == name))
        }
    }

    fn record_export_name(&mut self, export: Option<&WasmExportSpec>) {
        let Some(spec) = export else {
            return;
        };
        self.export_count = self.export_count.saturating_add(1);
        if let Some(set) = &mut self.export_names {
            set.insert(spec.name.clone());
        } else if self.export_count > EXPORT_DEDUP_SET_THRESHOLD {
            let mut set: HashSet<String> =
                HashSet::with_capacity_and_hasher(self.export_count, FxBuildHasher);
            for def in &self.defined {
                if let Some(prev) = &def.export {
                    set.insert(prev.name.clone());
                }
            }
            set.insert(spec.name.clone());
            self.export_names = Some(set);
        }
    }

    #[cfg(test)]
    pub(super) fn uses_export_set(&self) -> bool {
        self.export_names.is_some()
    }

    fn validate_export_name(name: &str, kind: FunctionKind) -> Result<(), WasmBuildError> {
        if name.is_empty() || name.as_bytes().contains(&0) {
            return Err(WasmBuildError::InvalidIdentifier { kind: "export" });
        }
        if RESERVED_JS_PROPERTY_NAMES.contains(&name) {
            return Err(WasmBuildError::ReservedName { kind: "export", name: name.to_owned() });
        }
        if !kind.is_valid() {
            return Err(WasmBuildError::InvalidFunctionKind { name: name.to_owned() });
        }
        Ok(())
    }

    fn prepare_try_add_function(
        &mut self,
        export_name: Option<&str>,
        kind: FunctionKind,
        params: &[ValType],
        results: &[ValType],
    ) -> Result<(u32, u32), WasmBuildError> {
        if let Some(name) = export_name {
            Self::validate_export_name(name, kind)?;
            if self.has_export(name) {
                return Err(WasmBuildError::DuplicateExport { name: name.to_owned() });
            }
        }
        let total = self
            .helper_imports
            .len()
            .checked_add(self.defined.len())
            .ok_or(WasmBuildError::IndexOverflow { space: "func" })?;
        let func_idx =
            u32::try_from(total).map_err(|_| WasmBuildError::IndexOverflow { space: "func" })?;
        let type_idx = self.try_intern_type(params, results)?;
        Ok((func_idx, type_idx))
    }

    /// Fallibly adds a compiled WebAssembly function body without panicking on invalid export names,
    /// duplicate exports, invalid [`FunctionKind`], or index overflow.
    ///
    /// Prefer [`Self::try_add_function_owned`] when the caller already owns `body` to avoid
    /// cloning the encoded bytecode buffer.
    ///
    /// # Errors
    /// Returns [`WasmBuildError`] on validation failure.
    pub fn try_add_function(
        &mut self,
        export_name: Option<&str>,
        kind: FunctionKind,
        params: &[ValType],
        results: &[ValType],
        body: &Function,
    ) -> Result<u32, WasmBuildError> {
        self.try_add_function_owned(export_name, kind, params, results, body.clone())
    }

    /// Zero-copy fallible variant of [`Self::try_add_function`] consuming an owned [`Function`]
    /// directly via [`Function::into_raw_body`] without cloning its encoded bytecode.
    ///
    /// # Errors
    /// Returns [`WasmBuildError`] on invalid/duplicate export metadata, invalid [`FunctionKind`],
    /// or index overflow.
    pub fn try_add_function_owned(
        &mut self,
        export_name: Option<&str>,
        kind: FunctionKind,
        params: &[ValType],
        results: &[ValType],
        body: Function,
    ) -> Result<u32, WasmBuildError> {
        let (func_idx, type_idx) =
            self.prepare_try_add_function(export_name, kind, params, results)?;
        let export = export_name.map(|n| WasmExportSpec { name: n.to_owned(), kind });
        self.record_export_name(export.as_ref());
        self.defined.push(DefinedFunc { type_idx, export, body: body.into_raw_body() });
        Ok(func_idx)
    }

    /// Fallible variant of [`Self::define_function`] appending `Instruction::End` automatically.
    ///
    /// # Errors
    /// Returns [`WasmBuildError`] on invalid/duplicate export metadata or index overflow.
    pub fn try_define_function<L>(
        &mut self,
        export_name: Option<&str>,
        kind: FunctionKind,
        params: &[ValType],
        results: &[ValType],
        locals: L,
        emit: impl FnOnce(&mut Function),
    ) -> Result<u32, WasmBuildError>
    where
        L: IntoIterator<Item = (u32, ValType)>,
        L::IntoIter: ExactSizeIterator,
    {
        let mut body = Function::new(locals);
        emit(&mut body);
        body.instruction(&Instruction::End);
        self.try_add_function_owned(export_name, kind, params, results, body)
    }

    /// Fallibly encodes the complete WebAssembly 2.0 binary after re-checking memory limits and
    /// export uniqueness.
    ///
    /// # Errors
    /// Returns [`WasmBuildError`] if limits or export metadata fail validation.
    pub fn try_finish(self) -> Result<BuiltWasmJitModule, WasmBuildError> {
        if let Some(limits) = self.memory_limits {
            limits.validate()?;
        }
        if self.export_count > EXPORT_DEDUP_SET_THRESHOLD {
            let mut seen: HashSet<&str> =
                HashSet::with_capacity_and_hasher(self.export_count, FxBuildHasher);
            for def in &self.defined {
                if let Some(spec) = &def.export {
                    Self::validate_export_name(&spec.name, spec.kind)?;
                    if !seen.insert(spec.name.as_str()) {
                        return Err(WasmBuildError::DuplicateExport { name: spec.name.clone() });
                    }
                }
            }
        } else {
            for (idx, def) in self.defined.iter().enumerate() {
                if let Some(spec) = &def.export {
                    Self::validate_export_name(&spec.name, spec.kind)?;
                    if self.defined[..idx]
                        .iter()
                        .any(|prev| prev.export.as_ref().is_some_and(|e| e.name == spec.name))
                    {
                        return Err(WasmBuildError::DuplicateExport { name: spec.name.clone() });
                    }
                }
            }
        }
        Ok(self.finish())
    }

    /// Appends a passive data segment (usable with `memory.init` / `data.drop`) and returns its
    /// `data_index`.
    pub fn add_passive_data(&mut self, bytes: Vec<u8>) -> u32 {
        let idx = self.data_segs.len() as u32;
        self.data_segs.push(DataSeg::Passive(bytes));
        idx
    }

    /// Fallibly appends a passive data segment (usable with `memory.init` / `data.drop`) and
    /// returns its `data_index`.
    ///
    /// # Errors
    /// Returns [`WasmBuildError::IndexOverflow`] if the data-segment index exceeds `u32::MAX`.
    pub fn try_add_passive_data(&mut self, bytes: Vec<u8>) -> Result<u32, WasmBuildError> {
        let idx = u32::try_from(self.data_segs.len())
            .map_err(|_| WasmBuildError::IndexOverflow { space: "data" })?;
        self.data_segs.push(DataSeg::Passive(bytes));
        Ok(idx)
    }

    /// Encodes the complete, spec-compliant binary WebAssembly module.
    #[must_use]
    pub fn finish(self) -> BuiltWasmJitModule {
        let mut module = Module::new();

        if !self.sigs.is_empty() {
            let mut types = TypeSection::new();
            for sig in &self.sigs {
                types.ty().function(sig.params.iter().copied(), sig.results.iter().copied());
            }
            module.section(&types);
        }

        let has_imports = self.memory_limits.is_some()
            || self.indirect_table_min.is_some()
            || !self.helper_imports.is_empty();
        let mut helpers = Vec::with_capacity(self.helper_imports.len());
        if has_imports {
            let mut imports = ImportSection::new();
            if let Some(limits) = self.memory_limits {
                imports.import(WASM_ENV_MODULE, WASM_MEMORY_NAME, limits.to_memory_type());
            }
            if let Some(min_elems) = self.indirect_table_min {
                imports.import(
                    WASM_ENV_MODULE,
                    WASM_INDIRECT_TABLE_NAME,
                    TableType {
                        element_type: RefType::FUNCREF,
                        table64: false,
                        minimum: min_elems,
                        maximum: None,
                        shared: false,
                    },
                );
            }
            for (name, type_idx, table_index) in self.helper_imports {
                imports.import(WASM_ENV_MODULE, &name, EntityType::Function(type_idx));
                helpers.push(WasmHelperBinding { name, table_index });
            }
            module.section(&imports);
        }

        let mut exports_meta = Vec::new();
        if !self.defined.is_empty() {
            let mut funcs = FunctionSection::new();
            let mut exports = ExportSection::new();
            let mut codes = CodeSection::new();
            let base = helpers.len() as u32;
            for (offset, def) in self.defined.into_iter().enumerate() {
                funcs.function(def.type_idx);
                if let Some(spec) = def.export {
                    exports.export(&spec.name, ExportKind::Func, base + offset as u32);
                    exports_meta.push(spec);
                }
                codes.raw(&def.body);
            }
            module.section(&funcs);
            if !exports_meta.is_empty() {
                module.section(&exports);
            }
            if !self.data_segs.is_empty() {
                module.section(&wasm_encoder::DataCountSection {
                    count: self.data_segs.len() as u32,
                });
            }
            module.section(&codes);
        }

        if !self.data_segs.is_empty() {
            let mut data = DataSection::new();
            for seg in self.data_segs {
                match seg {
                    DataSeg::Passive(bytes) => {
                        data.passive(bytes);
                    }
                }
            }
            module.section(&data);
        }

        BuiltWasmJitModule { wasm_bytes: module.finish(), helpers, exports: exports_meta }
    }
}
