//! Sandboxed, deterministic, fuel-charged custom Rust host callbacks ([`LuaHostRegistry`]).
//!
//! Allows embedders to expose strongly-typed global (`fn_name(...)`) and module-namespaced
//! (`module.fn_name(...)`) Rust closures to Tier-B Lua 5.4 scripts while preserving `cit-lua`'s
//! execution guarantees:
//! - Deterministic per-call instruction fuel deduction (base call cost + return-payload byte cost
//!   + explicit [`LuaHostCall::charge_fuel`]).
//! - Deterministic SplitMix64 PRNG access ([`LuaHostCall::next_rand_u64`]).
//! - Bounded argument and return marshaling (`<= 32` table nesting depth, cycle rejection,
//!   string byte caps, and arena item caps).
//! - Catchable Lua runtime errors on `Err(msg)` (`pcall`/`xpcall` compatible) and full
//!   `std::panic::catch_unwind` isolation across the `extern "C"` JIT boundary.

use std::collections::BTreeMap;
use std::sync::Arc;

use parking_lot::Mutex;

use super::{LuaUserData, LuaValue};
use crate::jit::mutator_jit::general::fast_types::exact_f64_to_i64;
use crate::jit::mutator_jit::general::runtime_builtins::{next_splitmix_u64, GeneralBuiltin};
use crate::jit::mutator_jit::general::{
    decode_dyn, decode_tag, make_tagged, DecodedDynVal, GeneralHostArena, JitTableKey, DYN_FALSE,
    DYN_NIL, DYN_TRUE, KIND_BOOL, KIND_BOXED_INT, KIND_NIL, KIND_STR, KIND_TABLE, KIND_USERDATA,
    MAX_ARENA_ITEMS,
};
use crate::jit::mutator_jit::state_store::MAX_EXPORT_NODES;
use crate::jit::mutator_jit::{JitMutatorContext, JitMutatorError, JIT_STATUS_TIMEOUT};

/// Base instruction fuel charged automatically before every host callback invocation.
pub const HOST_CALL_BASE_FUEL: i64 = 1;
/// Number of returned string/table payload bytes per additional unit of fuel deducted (`256 B`).
pub const HOST_FUEL_BYTES_PER_UNIT: usize = 256;
/// Maximum table nesting depth permitted when marshaling [`LuaValue`] arguments or return values.
pub const MAX_HOST_TABLE_DEPTH: usize = 32;
/// Maximum byte length permitted for a single string across the host callback boundary (`256 KiB`).
pub const MAX_HOST_STRING_BYTES: usize = 262_144;
/// Maximum total payload bytes permitted per host callback invocation (`1 MiB`).
pub const MAX_HOST_PAYLOAD_BYTES: usize = 1024 * 1024;
/// Maximum number of return values allowed from a multi-return host callback.
pub const MAX_HOST_MULTI_RETURNS: usize = 1_024;
/// Maximum identifier byte length for registered host modules and functions.
const MAX_HOST_IDENT_LEN: usize = 128;
/// Maximum number of functions registered in a single [`LuaHostRegistry`].
const MAX_HOST_REGISTRY_FNS: usize = 4_096;
/// Nominal byte cost attributed to each returned table entry for fuel and size accounting.
const HOST_TABLE_ENTRY_BYTES: usize = 16;

const LUA54_KEYWORDS: &[&str] = &[
    "and", "break", "do", "else", "elseif", "end", "false", "for", "function", "goto", "if", "in",
    "local", "nil", "not", "or", "repeat", "return", "then", "true", "until", "while",
];

const FORBIDDEN_HOST_IO_NAMES: &[&str] = &[
    "os",
    "io",
    "package",
    "debug",
    "load",
    "loadfile",
    "dofile",
    "loadstring",
    "require",
    "collectgarbage",
];

const RESERVED_CORE_NAMESPACES: &[&str] = &[
    "string",
    "table",
    "math",
    "utf8",
    "bit32",
    "coroutine",
    "cit",
    "boajit",
    "luafl",
    "_G",
    "_ENV",
    "_VERSION",
];

const RESERVED_METAMETHOD_FIELDS: &[&str] = &["__index", "__newindex", "__metatable"];

type SingleHostFn =
    dyn Fn(&mut LuaHostCall<'_>, &[LuaValue]) -> Result<LuaValue, String> + Send + Sync + 'static;
type MultiHostFn = dyn Fn(&mut LuaHostCall<'_>, &[LuaValue]) -> Result<Vec<LuaValue>, String>
    + Send
    + Sync
    + 'static;
type SingleHostFnMut =
    dyn FnMut(&mut LuaHostCall<'_>, &[LuaValue]) -> Result<LuaValue, String> + Send + 'static;
type MultiHostFnMut =
    dyn FnMut(&mut LuaHostCall<'_>, &[LuaValue]) -> Result<Vec<LuaValue>, String> + Send + 'static;
/// Thread-safe sink invoked with the tab-joined byte line produced by each Lua `print(...)` call
/// (without a trailing `'\n'`).
pub(crate) type PrintSink = dyn Fn(&[u8]) -> Result<(), String> + Send + Sync + 'static;
/// Thread-safe sink invoked with each Lua 5.4 `warn(...)` or `__gc` error warning message.
pub(crate) type WarnSink = dyn Fn(&str) + Send + Sync + 'static;

#[derive(Clone)]
pub(super) enum HostCallback {
    Single(Arc<SingleHostFn>),
    Multi(Arc<MultiHostFn>),
    SingleMut(Arc<Mutex<Box<SingleHostFnMut>>>),
    MultiMut(Arc<Mutex<Box<MultiHostFnMut>>>),
}

/// Canonical `(module, name)` signature key for a registered host callback.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct HostFnKey {
    pub(crate) module: Option<String>,
    pub(crate) name: String,
}

impl HostFnKey {
    pub(super) fn display_name(&self) -> String {
        match &self.module {
            Some(m) => format!("{m}.{}", self.name),
            None => self.name.clone(),
        }
    }
}

#[derive(Clone)]
pub(super) struct HostFnEntry {
    pub(super) key: HostFnKey,
    pub(super) callback: HostCallback,
}

#[derive(Debug, Clone)]
pub(crate) struct HostModuleSpec {
    pub(crate) name: String,
    pub(crate) members: Vec<(String, u32)>,
}

/// Compile-time signature layout extracted from a [`LuaHostRegistry`] for AST lowering.
#[derive(Debug, Clone, Default)]
pub(crate) struct HostSchema {
    globals: BTreeMap<String, u32>,
    modules: BTreeMap<String, u32>,
    module_fns: BTreeMap<String, BTreeMap<String, u32>>,
}

impl HostSchema {
    #[inline]
    #[must_use]
    pub(crate) fn lookup_global_fn(&self, name: &str) -> Option<u32> {
        self.globals.get(name).copied()
    }

    #[inline]
    #[must_use]
    pub(crate) fn lookup_module_id(&self, module: &str) -> Option<u32> {
        self.modules.get(module).copied()
    }

    #[inline]
    #[must_use]
    pub(crate) fn lookup_module_fn(&self, module: &str, name: &str) -> Option<u32> {
        self.module_fns.get(module)?.get(name).copied()
    }
}

#[derive(Clone, Default)]
pub(super) struct LuaHostRegistryInner {
    map: BTreeMap<HostFnKey, HostCallback>,
    pub(super) indexed: Vec<HostFnEntry>,
    modules: Vec<HostModuleSpec>,
    schema: HostSchema,
    schema_digest: [u8; 32],
    print_sink: Option<Arc<PrintSink>>,
    warn_sink: Option<Arc<WarnSink>>,
}

impl LuaHostRegistryInner {
    fn rebuild_indices(&mut self) {
        self.indexed.clear();
        self.modules.clear();
        self.schema = HostSchema::default();
        if self.map.is_empty() {
            self.schema_digest = crate::jit::mutator_jit::cache::EMPTY_HOST_SCHEMA_DIGEST;
            return;
        }
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"cit-lua-host-schema-v1\0");
        let mut mod_groups: BTreeMap<String, Vec<(String, u32)>> = BTreeMap::new();
        for (idx, (key, cb)) in self.map.iter().enumerate() {
            let fn_id = idx as u32;
            self.indexed.push(HostFnEntry { key: key.clone(), callback: cb.clone() });
            match &key.module {
                None => {
                    hasher.update(&[0u8]);
                    hasher.update(&(key.name.len() as u32).to_le_bytes());
                    hasher.update(key.name.as_bytes());
                    self.schema.globals.insert(key.name.clone(), fn_id);
                }
                Some(m) => {
                    hasher.update(&[1u8]);
                    hasher.update(&(m.len() as u32).to_le_bytes());
                    hasher.update(m.as_bytes());
                    hasher.update(&(key.name.len() as u32).to_le_bytes());
                    hasher.update(key.name.as_bytes());
                    self.schema
                        .module_fns
                        .entry(m.clone())
                        .or_default()
                        .insert(key.name.clone(), fn_id);
                    mod_groups.entry(m.clone()).or_default().push((key.name.clone(), fn_id));
                }
            }
        }
        for (mod_idx, (m_name, members)) in mod_groups.into_iter().enumerate() {
            self.schema.modules.insert(m_name.clone(), mod_idx as u32);
            self.modules.push(HostModuleSpec { name: m_name, members });
        }
        self.schema_digest = *hasher.finalize().as_bytes();
    }
}

/// Execution context passed to custom Rust host callbacks registered in [`LuaHostRegistry`].
pub struct LuaHostCall<'a> {
    pub(super) ctx: &'a mut JitMutatorContext,
    pub(super) timed_out: bool,
}

impl LuaHostCall<'_> {
    /// Return the remaining instruction fuel available to the running Lua 5.4 execution.
    #[inline]
    #[must_use]
    pub fn remaining_fuel(&self) -> i64 {
        self.ctx.fuel.max(0)
    }

    /// Deduct `cost` fuel units directly from the running execution's fuel budget.
    ///
    /// When remaining fuel drops to `<= 0`, marks the execution as timed out so it terminates
    /// cleanly with [`JitMutatorError::Timeout`] and returns `Err`.
    pub fn charge_fuel(&mut self, cost: u32) -> Result<(), String> {
        self.ctx.fuel = self.ctx.fuel.saturating_sub(i64::from(cost));
        if self.ctx.fuel <= 0 {
            self.ctx.fuel = 0;
            self.ctx.status = JIT_STATUS_TIMEOUT;
            self.timed_out = true;
            return Err(String::from("instruction fuel exhausted in host callback"));
        }
        Ok(())
    }

    /// Draw the next deterministic 64-bit value from the active execution's SplitMix64 PRNG.
    #[inline]
    pub fn next_rand_u64(&mut self) -> u64 {
        next_splitmix_u64(&mut self.ctx.seed)
    }
}

/// Registry of sandboxed, fuel-charged Rust host functions and module namespaces callable from Lua.
///
/// Cloning a [`LuaHostRegistry`] is an $O(1)$ reference-count bump (`Arc`). Mutating a cloned
/// registry performs copy-on-write without affecting previously compiled [`crate::CompiledJitMutator`]s.
#[derive(Clone, Default)]
pub struct LuaHostRegistry {
    pub(super) inner: Arc<LuaHostRegistryInner>,
}

impl core::fmt::Debug for LuaHostRegistry {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let names: Vec<String> = self.inner.indexed.iter().map(|e| e.key.display_name()).collect();
        f.debug_struct("LuaHostRegistry")
            .field("functions", &names)
            .field("module_count", &self.inner.modules.len())
            .finish()
    }
}

impl LuaHostRegistry {
    /// Create an empty [`LuaHostRegistry`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Return `true` if no host functions have been registered.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.inner.indexed.is_empty()
    }

    /// Return the total number of registered global and module host functions.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.inner.indexed.len()
    }

    /// Register a single-return top-level global Lua function `name(...)`.
    pub fn register_fn<F>(&mut self, name: &str, func: F) -> Result<&mut Self, JitMutatorError>
    where
        F: Fn(&mut LuaHostCall<'_>, &[LuaValue]) -> Result<LuaValue, String>
            + Send
            + Sync
            + 'static,
    {
        validate_top_level_host_name(name, "global host function")?;
        let key = HostFnKey { module: None, name: name.to_string() };
        self.insert_entry(key, HostCallback::Single(Arc::new(func)))
    }

    /// Register a multi-return top-level global Lua function `name(...)` (`local a, b = name(x)`).
    pub fn register_multi_fn<F>(
        &mut self,
        name: &str,
        func: F,
    ) -> Result<&mut Self, JitMutatorError>
    where
        F: Fn(&mut LuaHostCall<'_>, &[LuaValue]) -> Result<Vec<LuaValue>, String>
            + Send
            + Sync
            + 'static,
    {
        validate_top_level_host_name(name, "global host function")?;
        let key = HostFnKey { module: None, name: name.to_string() };
        self.insert_entry(key, HostCallback::Multi(Arc::new(func)))
    }

    /// Register a mutable (`FnMut`) single-return top-level global Lua function `name(...)`.
    pub fn register_fn_mut<F>(&mut self, name: &str, func: F) -> Result<&mut Self, JitMutatorError>
    where
        F: FnMut(&mut LuaHostCall<'_>, &[LuaValue]) -> Result<LuaValue, String> + Send + 'static,
    {
        validate_top_level_host_name(name, "global host function")?;
        let key = HostFnKey { module: None, name: name.to_string() };
        self.insert_entry(key, HostCallback::SingleMut(Arc::new(Mutex::new(Box::new(func)))))
    }

    /// Register a mutable (`FnMut`) multi-return top-level global Lua function `name(...)`.
    pub fn register_multi_fn_mut<F>(
        &mut self,
        name: &str,
        func: F,
    ) -> Result<&mut Self, JitMutatorError>
    where
        F: FnMut(&mut LuaHostCall<'_>, &[LuaValue]) -> Result<Vec<LuaValue>, String>
            + Send
            + 'static,
    {
        validate_top_level_host_name(name, "global host function")?;
        let key = HostFnKey { module: None, name: name.to_string() };
        self.insert_entry(key, HostCallback::MultiMut(Arc::new(Mutex::new(Box::new(func)))))
    }

    /// Register a single-return namespaced Lua function `module.name(...)`, exposing `module` as a
    /// read-only table in Lua (multiple functions may share the same `module`).
    pub fn register_module_fn<F>(
        &mut self,
        module: &str,
        name: &str,
        func: F,
    ) -> Result<&mut Self, JitMutatorError>
    where
        F: Fn(&mut LuaHostCall<'_>, &[LuaValue]) -> Result<LuaValue, String>
            + Send
            + Sync
            + 'static,
    {
        validate_top_level_host_name(module, "host module")?;
        validate_module_member_name(module, name)?;
        let key = HostFnKey { module: Some(module.to_string()), name: name.to_string() };
        self.insert_entry(key, HostCallback::Single(Arc::new(func)))
    }

    /// Register a multi-return namespaced Lua function `module.name(...)`.
    pub fn register_module_multi_fn<F>(
        &mut self,
        module: &str,
        name: &str,
        func: F,
    ) -> Result<&mut Self, JitMutatorError>
    where
        F: Fn(&mut LuaHostCall<'_>, &[LuaValue]) -> Result<Vec<LuaValue>, String>
            + Send
            + Sync
            + 'static,
    {
        validate_top_level_host_name(module, "host module")?;
        validate_module_member_name(module, name)?;
        let key = HostFnKey { module: Some(module.to_string()), name: name.to_string() };
        self.insert_entry(key, HostCallback::Multi(Arc::new(func)))
    }

    fn insert_entry(
        &mut self,
        key: HostFnKey,
        cb: HostCallback,
    ) -> Result<&mut Self, JitMutatorError> {
        if self.inner.map.len() >= MAX_HOST_REGISTRY_FNS {
            return Err(JitMutatorError::UnsupportedConstruct(format!(
                "host registry exceeds maximum of {MAX_HOST_REGISTRY_FNS} functions"
            )));
        }
        if self.inner.map.contains_key(&key) {
            return Err(JitMutatorError::SyntaxError(format!(
                "duplicate host function registration '{}'",
                key.display_name()
            )));
        }
        match &key.module {
            None => {
                if self.inner.schema.modules.contains_key(&key.name) {
                    return Err(JitMutatorError::SyntaxError(format!(
                        "global host function '{}' collides with registered host module '{}'",
                        key.name, key.name
                    )));
                }
            }
            Some(m) => {
                if self.inner.schema.globals.contains_key(m) {
                    return Err(JitMutatorError::SyntaxError(format!(
                        "host module '{m}' collides with registered global host function '{m}'"
                    )));
                }
            }
        }
        let inner = Arc::make_mut(&mut self.inner);
        inner.map.insert(key, cb);
        inner.rebuild_indices();
        Ok(self)
    }

    /// Install a UTF-8 callback invoked for each Lua `print(...)` call (arguments joined with
    /// `'\t'`, without a trailing `'\n'`). Non-UTF-8 byte sequences are converted lossily; use
    /// [`Self::on_print_bytes`] for exact raw byte lines.
    ///
    /// Configuring a print handler does not alter [`Self::schema_digest`], so cached compiled
    /// code is reused across different print sinks.
    pub fn on_print<F>(&mut self, handler: F) -> &mut Self
    where
        F: Fn(&str) + Send + Sync + 'static,
    {
        self.on_print_bytes(move |bytes| {
            let line = String::from_utf8_lossy(bytes);
            handler(&line);
            Ok(())
        })
    }

    /// Install a fallible raw-byte callback invoked for each Lua `print(...)` call (arguments
    /// formatted via Lua `tostring` and joined with `'\t'`, without a trailing `'\n'`).
    ///
    /// Returning `Err(msg)` raises a catchable Lua runtime error (`pcall`/`xpcall` compatible).
    pub fn on_print_bytes<F>(&mut self, handler: F) -> &mut Self
    where
        F: Fn(&[u8]) -> Result<(), String> + Send + Sync + 'static,
    {
        let inner = Arc::make_mut(&mut self.inner);
        inner.print_sink = Some(Arc::new(handler));
        self
    }

    /// Remove any configured Lua `print(...)` handler (reverting to silent discard).
    pub fn clear_print_handler(&mut self) -> &mut Self {
        let inner = Arc::make_mut(&mut self.inner);
        inner.print_sink = None;
        self
    }

    #[inline]
    #[must_use]
    pub(crate) fn print_sink(&self) -> Option<&Arc<PrintSink>> {
        self.inner.print_sink.as_ref()
    }

    /// Install a UTF-8 callback invoked for each enabled Lua `warn(...)` or `__gc` error warning.
    pub fn on_warn<F>(&mut self, handler: F) -> &mut Self
    where
        F: Fn(&str) + Send + Sync + 'static,
    {
        let inner = Arc::make_mut(&mut self.inner);
        inner.warn_sink = Some(Arc::new(handler));
        self
    }

    /// Remove any configured Lua `warn(...)` handler.
    pub fn clear_warn_handler(&mut self) -> &mut Self {
        let inner = Arc::make_mut(&mut self.inner);
        inner.warn_sink = None;
        self
    }

    #[inline]
    #[must_use]
    pub(crate) fn warn_sink(&self) -> Option<&Arc<WarnSink>> {
        self.inner.warn_sink.as_ref()
    }

    /// Return the deterministic BLAKE3 digest of the registry's `(module, name)` signature schema.
    #[inline]
    #[must_use]
    pub fn schema_digest(&self) -> [u8; 32] {
        self.inner.schema_digest
    }

    #[inline]
    #[must_use]
    pub(crate) fn schema(&self) -> &HostSchema {
        &self.inner.schema
    }

    #[inline]
    #[must_use]
    pub(crate) fn modules(&self) -> &[HostModuleSpec] {
        &self.inner.modules
    }

    #[inline]
    #[must_use]
    pub(crate) fn globals(&self) -> &BTreeMap<String, u32> {
        &self.inner.schema.globals
    }

    /// Register or replace a dynamic VM host callback slot with a monotonically stable `fn_id`,
    /// preserving every previously issued `fn_id` across live [`crate::lua::Lua`] registrations.
    pub(crate) fn upsert_vm_fn<F>(
        &mut self,
        module: Option<&str>,
        name: &str,
        func: F,
    ) -> Result<u32, JitMutatorError>
    where
        F: Fn(&mut LuaHostCall<'_>, &[LuaValue]) -> Result<Vec<LuaValue>, String>
            + Send
            + Sync
            + 'static,
    {
        self.upsert_vm_callback(module, name, HostCallback::Multi(Arc::new(func)))
    }

    /// Register or replace a mutable (`FnMut`) dynamic VM host callback slot with a stable `fn_id`.
    pub(crate) fn upsert_vm_fn_mut<F>(
        &mut self,
        module: Option<&str>,
        name: &str,
        func: F,
    ) -> Result<u32, JitMutatorError>
    where
        F: FnMut(&mut LuaHostCall<'_>, &[LuaValue]) -> Result<Vec<LuaValue>, String>
            + Send
            + 'static,
    {
        self.upsert_vm_callback(
            module,
            name,
            HostCallback::MultiMut(Arc::new(Mutex::new(Box::new(func)))),
        )
    }

    fn upsert_vm_callback(
        &mut self,
        module: Option<&str>,
        name: &str,
        cb: HostCallback,
    ) -> Result<u32, JitMutatorError> {
        match module {
            None => validate_top_level_host_name(name, "global host function")?,
            Some(m) => {
                validate_top_level_host_name(m, "host module")?;
                validate_module_member_name(m, name)?;
            }
        }
        let key = HostFnKey { module: module.map(str::to_string), name: name.to_string() };
        let inner = Arc::make_mut(&mut self.inner);
        if let Some((existing_idx, entry)) =
            inner.indexed.iter_mut().enumerate().find(|(_, e)| e.key == key)
        {
            entry.callback = cb;
            return Ok(existing_idx as u32);
        }
        if inner.indexed.len() >= MAX_HOST_REGISTRY_FNS {
            return Err(JitMutatorError::UnsupportedConstruct(format!(
                "host registry exceeds maximum of {MAX_HOST_REGISTRY_FNS} functions"
            )));
        }
        let fn_id = inner.indexed.len() as u32;
        inner.indexed.push(HostFnEntry { key, callback: cb });
        Ok(fn_id)
    }

    /// Validate a top-level global variable name written from the Rust embedding API.
    pub(crate) fn validate_global_var_name(name: &str) -> Result<(), JitMutatorError> {
        validate_top_level_host_name(name, "global variable")
    }
}

fn validate_lua_identifier(ident: &str, role: &str) -> Result<(), JitMutatorError> {
    if ident.is_empty() {
        return Err(JitMutatorError::SyntaxError(format!("{role} name must not be empty")));
    }
    if ident.len() > MAX_HOST_IDENT_LEN {
        return Err(JitMutatorError::SyntaxError(format!(
            "{role} name '{ident}' exceeds {MAX_HOST_IDENT_LEN}-byte limit"
        )));
    }
    let bytes = ident.as_bytes();
    let first_ok = bytes[0].is_ascii_alphabetic() || bytes[0] == b'_';
    let rest_ok = bytes[1..].iter().all(|b| b.is_ascii_alphanumeric() || *b == b'_');
    if !first_ok || !rest_ok {
        return Err(JitMutatorError::SyntaxError(format!(
            "invalid Lua 5.4 identifier '{ident}' for {role}"
        )));
    }
    if LUA54_KEYWORDS.contains(&ident) {
        return Err(JitMutatorError::SyntaxError(format!(
            "invalid {role} name '{ident}': collides with Lua 5.4 keyword"
        )));
    }
    if ident.starts_with("__cit") {
        return Err(JitMutatorError::SyntaxError(format!(
            "reserved internal prefix in {role} name '{ident}'"
        )));
    }
    Ok(())
}

fn validate_top_level_host_name(name: &str, role: &str) -> Result<(), JitMutatorError> {
    validate_lua_identifier(name, role)?;
    if FORBIDDEN_HOST_IO_NAMES.contains(&name) {
        return Err(JitMutatorError::UnsupportedConstruct(format!(
            "cannot register {role} '{name}': collides with forbidden host I/O global"
        )));
    }
    if RESERVED_CORE_NAMESPACES.contains(&name)
        || GeneralBuiltin::from_user_name(name).is_some()
        || name == "print"
    {
        return Err(JitMutatorError::UnsupportedConstruct(format!(
            "cannot register {role} '{name}': collides with reserved Lua 5.4 core namespace or builtin"
        )));
    }
    Ok(())
}

fn validate_module_member_name(module: &str, name: &str) -> Result<(), JitMutatorError> {
    validate_lua_identifier(name, "host module function")?;
    if RESERVED_METAMETHOD_FIELDS.contains(&name) {
        return Err(JitMutatorError::UnsupportedConstruct(format!(
            "cannot register '{module}.{name}': reserved metamethod field name"
        )));
    }
    Ok(())
}

pub(super) struct MarshalBudget {
    nodes_left: usize,
    pub(super) bytes_used: usize,
    ancestors: [u32; MAX_HOST_TABLE_DEPTH + 1],
}

impl MarshalBudget {
    pub(super) const fn new() -> Self {
        Self {
            nodes_left: MAX_EXPORT_NODES,
            bytes_used: 0,
            ancestors: [u32::MAX; MAX_HOST_TABLE_DEPTH + 1],
        }
    }

    fn charge_bytes(&mut self, n: usize, dir: &str) -> Result<(), String> {
        self.bytes_used = self.bytes_used.saturating_add(n);
        if self.bytes_used > MAX_HOST_PAYLOAD_BYTES {
            return Err(format!(
                "host callback {dir} payload exceeds {MAX_HOST_PAYLOAD_BYTES}-byte limit"
            ));
        }
        Ok(())
    }
}

pub(super) fn marshal_arg_from_arena(
    arena: &GeneralHostArena,
    val: u64,
    depth: usize,
    budget: &mut MarshalBudget,
) -> Result<LuaValue, String> {
    if depth > MAX_HOST_TABLE_DEPTH {
        return Err(format!(
            "host callback argument table exceeds maximum nesting depth ({MAX_HOST_TABLE_DEPTH})"
        ));
    }
    if val == DYN_NIL {
        return Ok(LuaValue::Nil);
    }
    if budget.nodes_left == 0 {
        return Err(format!(
            "host callback argument exceeds maximum node budget ({MAX_EXPORT_NODES})"
        ));
    }
    budget.nodes_left -= 1;
    match decode_dyn(val) {
        DecodedDynVal::Int48(i) => Ok(LuaValue::Int(i)),
        DecodedDynVal::Float(f) => Ok(LuaValue::Float(f)),
        DecodedDynVal::Tag(KIND_BOXED_INT, idx) => {
            Ok(arena.boxed_ints.get(idx as usize).copied().map_or(LuaValue::Nil, LuaValue::Int))
        }
        DecodedDynVal::Tag(KIND_NIL, _) => Ok(LuaValue::Nil),
        DecodedDynVal::Tag(KIND_BOOL, payload) => Ok(LuaValue::Bool(payload != 0)),
        DecodedDynVal::Tag(KIND_STR, payload) => {
            let Some(bytes) = arena.strings.get(payload as usize) else {
                return Ok(LuaValue::Nil);
            };
            if bytes.len() > MAX_HOST_STRING_BYTES {
                return Err(format!(
                    "host callback argument string ({} bytes) exceeds {MAX_HOST_STRING_BYTES}-byte limit",
                    bytes.len()
                ));
            }
            budget.charge_bytes(bytes.len(), "argument")?;
            Ok(LuaValue::Bytes(bytes.clone()))
        }
        DecodedDynVal::Tag(KIND_USERDATA, uid) => {
            if let Some(ud) = arena.userdata.get(uid as usize) {
                if ud.alive {
                    if let Some(ref cell) = ud.data {
                        return Ok(LuaValue::UserData(LuaUserData {
                            id: uid,
                            generation: ud.generation,
                            cell: Arc::downgrade(cell),
                        }));
                    }
                }
            }
            Ok(LuaValue::Nil)
        }
        DecodedDynVal::Tag(KIND_TABLE, payload) => marshal_table_arg(arena, payload, depth, budget),
        DecodedDynVal::Tag(_, _) => Ok(LuaValue::Nil),
    }
}

fn marshal_table_arg(
    arena: &GeneralHostArena,
    tid: u32,
    depth: usize,
    budget: &mut MarshalBudget,
) -> Result<LuaValue, String> {
    if depth >= MAX_HOST_TABLE_DEPTH {
        return Err(format!(
            "host callback argument table exceeds maximum nesting depth ({MAX_HOST_TABLE_DEPTH})"
        ));
    }
    if budget.ancestors[..depth].contains(&tid) {
        return Err(String::from("host callback argument table contains a cycle"));
    }
    let Some(tbl) = arena.tables.get(tid as usize) else {
        return Ok(LuaValue::Nil);
    };
    budget.ancestors[depth] = tid;
    let border = arena.table_dense_len(tid) as usize;
    budget.charge_bytes(border.saturating_mul(HOST_TABLE_ENTRY_BYTES), "argument")?;
    let mut array = Vec::with_capacity(border.min(budget.nodes_left));
    for &elem in tbl.array.iter().take(border) {
        array.push(marshal_arg_from_arena(arena, elem, depth + 1, budget)?);
    }
    let mut map = Vec::with_capacity(tbl.map.len().min(budget.nodes_left));
    for entry in &tbl.map {
        if entry.val == DYN_NIL {
            continue;
        }
        budget.charge_bytes(HOST_TABLE_ENTRY_BYTES, "argument")?;
        let key_val = match arena.decode_map_key(entry.key) {
            JitTableKey::Int(i) => LuaValue::Int(i),
            JitTableKey::Bool(b) => LuaValue::Bool(b),
            JitTableKey::FloatBits(bits) => LuaValue::Float(f64::from_bits(bits)),
            JitTableKey::Str(sidx) => {
                let Some(kb) = arena.strings.get(sidx as usize) else {
                    continue;
                };
                if kb.len() > MAX_HOST_STRING_BYTES {
                    return Err(format!(
                        "host callback table key exceeds {MAX_HOST_STRING_BYTES}-byte limit"
                    ));
                }
                budget.charge_bytes(kb.len(), "argument")?;
                LuaValue::Bytes(kb.clone())
            }
            JitTableKey::Table(_)
            | JitTableKey::Closure(_)
            | JitTableKey::Thread(_)
            | JitTableKey::UserData(_) => continue,
        };
        let mapped_v = marshal_arg_from_arena(arena, entry.val, depth + 1, budget)?;
        map.push((key_val, mapped_v));
    }
    Ok(LuaValue::Table { array, map })
}

pub(super) fn measure_return_value(
    val: &LuaValue,
    depth: usize,
    budget: &mut MarshalBudget,
) -> Result<(), String> {
    if depth > MAX_HOST_TABLE_DEPTH {
        return Err(format!(
            "host callback return table exceeds maximum nesting depth ({MAX_HOST_TABLE_DEPTH})"
        ));
    }
    if budget.nodes_left == 0 {
        return Err(format!(
            "host callback return value exceeds maximum node budget ({MAX_EXPORT_NODES})"
        ));
    }
    budget.nodes_left -= 1;
    match val {
        LuaValue::Nil
        | LuaValue::Bool(_)
        | LuaValue::Int(_)
        | LuaValue::Float(_)
        | LuaValue::UserData(_)
        | LuaValue::TableRef(_) => Ok(()),
        LuaValue::Bytes(b) => {
            if b.len() > MAX_HOST_STRING_BYTES {
                return Err(format!(
                    "host callback return string ({} bytes) exceeds {MAX_HOST_STRING_BYTES}-byte limit",
                    b.len()
                ));
            }
            budget.charge_bytes(b.len(), "return")
        }
        LuaValue::Table { array, map } => {
            if depth >= MAX_HOST_TABLE_DEPTH {
                return Err(format!(
                    "host callback return table exceeds maximum nesting depth ({MAX_HOST_TABLE_DEPTH})"
                ));
            }
            if array.len() > MAX_ARENA_ITEMS || map.len() > MAX_ARENA_ITEMS {
                return Err(format!(
                    "host callback return table exceeds {MAX_ARENA_ITEMS}-entry arena cap"
                ));
            }
            let entry_bytes =
                array.len().saturating_add(map.len()).saturating_mul(HOST_TABLE_ENTRY_BYTES);
            budget.charge_bytes(entry_bytes, "return")?;
            for elem in array {
                measure_return_value(elem, depth + 1, budget)?;
            }
            for (k, v) in map {
                measure_return_value(k, depth + 1, budget)?;
                measure_return_value(v, depth + 1, budget)?;
            }
            Ok(())
        }
    }
}

pub(crate) fn marshal_ret_into_arena(
    val: &LuaValue,
    arena: &mut GeneralHostArena,
    depth: usize,
) -> Result<u64, &'static str> {
    if arena.oom_raised {
        return Err("not enough memory");
    }
    if depth > MAX_HOST_TABLE_DEPTH {
        return Err("host callback return table exceeds maximum nesting depth");
    }
    match val {
        LuaValue::Nil => Ok(DYN_NIL),
        LuaValue::Bool(b) => Ok(if *b { DYN_TRUE } else { DYN_FALSE }),
        LuaValue::Int(i) => {
            let v = arena.alloc_int(*i);
            if arena.oom_raised {
                Err("not enough memory")
            } else {
                Ok(v)
            }
        }
        LuaValue::Float(f) => {
            let v = arena.alloc_float(*f);
            if arena.oom_raised {
                Err("not enough memory")
            } else {
                Ok(v)
            }
        }
        LuaValue::Bytes(b) => {
            let v = arena.alloc_bytes(b);
            if arena.oom_raised {
                Err("not enough memory")
            } else {
                Ok(v)
            }
        }
        LuaValue::UserData(ud) => {
            if ud.matches_arena(arena) {
                Ok(make_tagged(KIND_USERDATA, ud.id))
            } else {
                Err("userdata has been garbage collected")
            }
        }
        LuaValue::TableRef(r) => arena
            .host_handles
            .get(r.handle_id as usize)
            .copied()
            .filter(|&v| v != DYN_NIL)
            .ok_or("live LuaTableRef has been released"),
        LuaValue::Table { array, map } => marshal_ret_table_into_arena(array, map, arena, depth),
    }
}

fn marshal_ret_table_into_arena(
    array: &[LuaValue],
    map: &[(LuaValue, LuaValue)],
    arena: &mut GeneralHostArena,
    depth: usize,
) -> Result<u64, &'static str> {
    let (tid, t_val) = arena.alloc_table();
    if t_val == DYN_NIL || arena.oom_raised {
        return Err("not enough memory");
    }
    let mut arr_vals = Vec::with_capacity(array.len());
    for elem in array {
        arr_vals.push(marshal_ret_into_arena(elem, arena, depth + 1)?);
    }
    let mut map_vals = Vec::with_capacity(map.len());
    for (k, v) in map {
        let vv = marshal_ret_into_arena(v, arena, depth + 1)?;
        if vv == DYN_NIL {
            continue;
        }
        let tk = match k {
            LuaValue::Int(i) => JitTableKey::Int(*i),
            LuaValue::Bool(b) => JitTableKey::Bool(*b),
            LuaValue::Float(f) => {
                if f.is_nan() {
                    continue;
                }
                if let Some(i) = exact_f64_to_i64(*f) {
                    JitTableKey::Int(i)
                } else {
                    JitTableKey::FloatBits(if *f == 0.0 { 0.0f64.to_bits() } else { f.to_bits() })
                }
            }
            LuaValue::Bytes(b) => {
                let sv = arena.alloc_bytes(b);
                if arena.oom_raised {
                    return Err("not enough memory");
                }
                let Some((KIND_STR, sidx)) = decode_tag(sv) else {
                    continue;
                };
                JitTableKey::Str(sidx)
            }
            LuaValue::Nil
            | LuaValue::Table { .. }
            | LuaValue::UserData(_)
            | LuaValue::TableRef(_) => continue,
        };
        map_vals.push((tk, vv));
    }
    arena.init_hydrated_table_entries(tid, arr_vals, map_vals);
    Ok(t_val)
}

mod dispatch;
pub(crate) use self::dispatch::*;
