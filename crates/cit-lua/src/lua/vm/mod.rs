//! Stateful, sandboxed, pure-Rust Lua 5.4 JIT virtual machine ([`Lua`]).
//!
//! Designed as a clean, zero-C-dependency replacement for embedded C Lua bindings (`mlua`, `rlua`,
//! `lua-sys`) across Linux (glibc & static musl), macOS, Windows, FreeBSD, and Android on both
//! `x86_64` and `aarch64`. [`Lua`] owns its entire heap, implements [`Send`] with zero `'lua`
//! lifetimes, compiles Lua 5.4 directly to W^X native machine code via Cranelift, enforces
//! deterministic per-call instruction fuel, and preserves globals (`_G`), tables, metatables,
//! lexical closures, upvalues, and stackful coroutines across [`Lua::exec`], [`Lua::eval`], and
//! [`Lua::call`].

mod config;
mod eval;
mod fast_call;
mod func;
pub(crate) mod gc;
mod handles;
mod runtime_state;

use self::config::DEFAULT_VM_MAX_SIZE;
pub use self::config::{
    LuaConfig, LuaIoPolicy, LuaPrintMode, LuaWarnCallback, DEFAULT_VM_FUEL,
    DEFAULT_VM_GC_THRESHOLD, DEFAULT_VM_JIT_THRESHOLD, DEFAULT_VM_MAX_OUTPUT_BYTES,
};
pub use self::func::LuaFunction;
pub use self::handles::{LuaFuncRef, LuaFunctionRef, LuaTableRef, LuaUserData, LuaUserDataRef};

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Display;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;

use parking_lot::Mutex;

use self::func::VmCodeStore;
use self::gc::{
    collect_garbage, collect_garbage_in_place_ctx, estimate_arena_bytes, freeze_live_strings,
    has_live_suspended_fiber, intern_vm_const_str,
};
use self::runtime_state::{check_ctx_error, extract_call_returns_as, VmRuntimeState};
use super::convert::{FromLua, FromLuaMulti, IntoLua, IntoLuaMulti};
use super::host::{marshal_ret_into_arena, seal_table_readonly, seed_core_into_global_env};
use super::table::LuaError;
use super::{LuaHostCall, LuaHostRegistry, LuaValue};
use crate::jit::mutator_jit::general::fast_types::{HOST_CLOSURE_BIT, TBL_FLAG_READONLY};
use crate::jit::mutator_jit::general::runtime::jit_gen_table_get;
use crate::jit::mutator_jit::general::runtime_builtins::env_and_loader::{
    mark_env_table_dirty_arena, seed_package_into_global_env, update_package_path_in_arena,
};
use crate::jit::mutator_jit::general::{
    decode_tag, make_tagged, GeneralHostArena, JitTableKey, DYN_NIL, KIND_CLOSURE, KIND_STR,
    KIND_TABLE,
};
use crate::jit::mutator_jit::lua_module_loader::check_lua_source_size;
use crate::jit::mutator_jit::lua_parser::{parse_lua_chunk_stmts_lined, LuaAstStmt};
use crate::jit::mutator_jit::{JitMutatorContext, JitMutatorError};

/// Handle to a precompiled chunk inside a [`Lua`] VM, returned by [`Lua::load_chunk`] and
/// executed repeatedly without re-parsing via [`Lua::call_chunk`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LuaChunkId(u32);

/// Stateful, pure-Rust Lua 5.4 JIT virtual machine.
///
/// # Example
///
/// ```
/// use cit_lua::Lua;
///
/// let mut lua = Lua::new();
/// lua.set("multiplier", 10).unwrap();
/// lua.register_fn("clamp", |(x, lo, hi): (i64, i64, i64)| x.clamp(lo, hi)).unwrap();
///
/// lua.exec(r#"
///     local calls = 0
///     function score(raw)
///         calls = calls + 1
///         return clamp(raw, 0, 100) * multiplier, calls
///     end
/// "#).unwrap();
///
/// let (pts, n): (i64, i64) = lua.call("score", 150).unwrap();
/// assert_eq!((pts, n), (1000, 1));
/// ```
pub struct Lua {
    config: LuaConfig,
    seed: u64,
    last_fuel_used: u32,
    next_gc_threshold: usize,
    next_gc_bytes: usize,
    arena: Box<GeneralHostArena>,
    runtime_state: VmRuntimeState,
    code_store: VmCodeStore,
    slow_call_mask: u64,
    const_intern: HashMap<Vec<u8>, u32>,
    pinned_const_sids: HashSet<u32>,
    pinned_chunk_protos: HashSet<u32>,
    proto_children: Vec<Vec<u32>>,
    host: LuaHostRegistry,
    registered_globals: Vec<(String, u32)>,
    registered_modules: BTreeMap<String, Vec<(String, u32)>>,
    host_mod_tables: HashMap<String, u32>,
    in_memory_modules: BTreeMap<String, String>,
    output_buf: Arc<Mutex<Vec<u8>>>,
    warn_buf: Arc<Mutex<Vec<String>>>,
}

// SAFETY: `Lua` uniquely owns its `Box<GeneralHostArena>` (whose raw descriptor pointers mirror
// heap buffers owned solely by that same arena and are never shared across threads); all W^X
// `ExecutableSlabSlot`s, `LuaHostRegistry` callbacks, and output buffers are `Send`.
unsafe impl Send for Lua {}

impl Default for Lua {
    fn default() -> Self {
        Self::new()
    }
}

impl core::fmt::Debug for Lua {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Lua")
            .field("default_fuel", &self.config.default_fuel)
            .field("print_mode", &self.config.print_mode)
            .field("compiled_functions", &self.arena.sub_func_ptrs.len())
            .field("host_functions", &self.host.len())
            .field("memory_used_bytes", &self.memory_used_bytes())
            .finish()
    }
}

impl Drop for Lua {
    fn drop(&mut self) {
        self.unwind_all_suspended_fibers();
        if !self.arena.gc_state.in_finalizer && !self.arena.finalizable_objs.is_empty() {
            let mut remaining = core::mem::take(&mut self.arena.finalizable_objs);
            remaining.reverse();
            self.run_finalizers(remaining);
        }
        for ud in &mut self.arena.userdata {
            ud.data = None;
            ud.alive = false;
        }
        self.code_store.clear();
    }
}

impl Lua {
    /// Create a fresh Lua 5.4 JIT VM with [`LuaConfig::default`] (standard library enabled,
    /// `1,000,000` default instruction fuel, bounded `print` capture).
    #[must_use]
    pub fn new() -> Self {
        Self::with_config(LuaConfig::default())
    }

    /// Create a fresh Lua 5.4 JIT VM configured to write `print(...)` directly to `stdout`.
    #[must_use]
    pub fn stdout() -> Self {
        Self::with_config(LuaConfig::default().with_print_mode(LuaPrintMode::Stdout))
    }

    /// Create a fresh Lua 5.4 JIT VM with explicit [`LuaConfig`].
    #[must_use]
    pub fn with_config(config: LuaConfig) -> Self {
        let output_buf = Arc::new(Mutex::new(Vec::new()));
        let warn_buf = Arc::new(Mutex::new(Vec::new()));
        let runtime_state = VmRuntimeState::new(config.seed, config.default_fuel);
        let next_gc_threshold = config.gc_threshold;
        let next_gc_bytes = config.max_total_bytes >> 1;
        let mut vm = Self {
            seed: config.seed,
            last_fuel_used: 0,
            next_gc_threshold,
            next_gc_bytes,
            arena: Box::new(GeneralHostArena::default()),
            runtime_state,
            code_store: VmCodeStore::default(),
            slow_call_mask: 0,
            const_intern: HashMap::new(),
            pinned_const_sids: HashSet::new(),
            pinned_chunk_protos: HashSet::new(),
            proto_children: Vec::new(),
            host: LuaHostRegistry::new(),
            registered_globals: Vec::new(),
            registered_modules: BTreeMap::new(),
            host_mod_tables: HashMap::new(),
            in_memory_modules: BTreeMap::new(),
            output_buf,
            warn_buf,
            config,
        };
        vm.apply_print_mode(vm.config.print_mode);
        vm.apply_warn_sink();
        vm.init_fresh_arena();
        vm
    }

    /// Returns the active [`crate::ExecutionMode`] used when compiling chunks in this VM
    /// (`NativeJit` on 64-bit CPUs with `jit` enabled, `WasmJit` on `wasm32` when a host compiler
    /// is registered, or `Interpreter` otherwise).
    #[inline]
    #[must_use]
    pub fn execution_mode(&self) -> crate::ExecutionMode {
        crate::active_execution_mode()
    }

    fn init_fresh_arena(&mut self) {
        *self.arena = GeneralHostArena::default();
        self.arena.is_vm_mode = true;
        self.arena.max_items = self.config.max_arena_items;
        self.arena.max_string_bytes = self.config.max_string_bytes;
        self.arena.max_total_bytes = self.config.max_total_bytes;
        self.arena.strict_sandbox = self.config.strict_sandbox;
        self.arena.jit_threshold = self.config.jit_threshold;
        self.arena.gc_state.warnings_enabled = self.config.warnings_enabled;
        self.arena.gc_state.compat_lt_le = self.config.compat_lt_le;
        self.arena.ensure_frame_trace();
        self.const_intern.clear();
        self.pinned_const_sids.clear();
        self.pinned_chunk_protos.clear();
        self.proto_children.clear();
        self.host_mod_tables.clear();
        self.slow_call_mask = 0;
        self.next_gc_threshold = self.config.gc_threshold;
        self.next_gc_bytes = self.config.max_total_bytes >> 1;
        if let Err(err) = intern_vm_const_str(
            &mut self.arena,
            &mut self.const_intern,
            &mut self.pinned_const_sids,
            b"",
        ) {
            debug_assert!(false, "empty-string intern on fresh VM arena failed: {err}");
        }

        let (gid, _) = self.arena.alloc_table();
        self.arena.global_env_table_id = Some(gid);
        let io_sink = (self.config.io_policy != LuaIoPolicy::Sandboxed)
            .then(|| self.build_io_stream_sink(self.config.print_mode))
            .flatten();
        {
            let mut call_guard = self.runtime_state.begin_call(
                &mut self.arena,
                None,
                self.seed,
                self.slow_call_mask,
                self.config.default_fuel,
            );
            let (ctx, arena) = call_guard.ctx_and_arena_mut();
            seed_core_into_global_env(ctx, arena, gid);
            if self.config.strict_sandbox {
                use crate::jit::mutator_jit::general::fast_types::{
                    ENV_DIRTY_BASE, ENV_DIRTY_DEBUG, ENV_DIRTY_IO, ENV_DIRTY_OS, ENV_DIRTY_PACKAGE,
                    ENV_DIRTY_STRING,
                };
                arena.env_dirty_mask |= ENV_DIRTY_BASE
                    | ENV_DIRTY_OS
                    | ENV_DIRTY_DEBUG
                    | ENV_DIRTY_PACKAGE
                    | ENV_DIRTY_STRING
                    | ENV_DIRTY_IO;
            } else {
                seed_package_into_global_env(
                    arena,
                    gid,
                    self.config.module_dir.clone(),
                    self.in_memory_modules.clone(),
                );
                if self.config.io_policy != LuaIoPolicy::Sandboxed {
                    crate::jit::mutator_jit::general::runtime_builtins::io_lib::seed_io_into_global_env(
                        arena,
                        gid,
                        &self.config.io_policy,
                        self.config.env_vars.clone(),
                        io_sink,
                    );
                }
            }
        }

        let globals = self.registered_globals.clone();
        for (name, fn_id) in globals {
            self.bind_global_host_closure(&name, fn_id);
        }
        let mods = self.registered_modules.clone();
        for (mod_name, members) in mods {
            for (fname, fn_id) in members {
                self.bind_module_host_closure(&mod_name, &fname, fn_id);
            }
        }
        freeze_live_strings(&mut self.arena);
    }

    /// Borrow the active [`LuaConfig`].
    #[inline]
    #[must_use]
    pub const fn config(&self) -> &LuaConfig {
        &self.config
    }

    /// Update the default instruction fuel budget used by [`Self::exec`], [`Self::eval`], and [`Self::call`].
    #[inline]
    pub fn set_default_fuel(&mut self, fuel: u32) {
        self.config.default_fuel = fuel;
    }

    /// Return the instruction fuel consumed by the most recent execution.
    #[inline]
    #[must_use]
    pub const fn last_fuel_used(&self) -> u32 {
        self.last_fuel_used
    }

    /// Return the approximate live VM arena memory footprint in bytes (excluding W^X code).
    #[must_use]
    pub fn memory_used_bytes(&self) -> usize {
        estimate_arena_bytes(&self.arena)
    }

    /// Return the number of live compiled native/WebAssembly JIT code slots owned by this VM.
    #[must_use]
    pub fn compiled_code_slots(&self) -> usize {
        self.code_store.live_slot_count()
    }

    /// Explicitly run mark-compact garbage collection over the VM heap.
    pub fn gc(&mut self) {
        self.sync_after_dynamic_loads();
        if has_live_suspended_fiber(&self.arena) {
            let to_fin = {
                let mut call_guard = self.runtime_state.begin_call(
                    &mut self.arena,
                    Some(&self.host),
                    self.seed,
                    self.slow_call_mask,
                    self.config.default_fuel,
                );
                collect_garbage_in_place_ctx(call_guard.ctx_ptr())
            };
            if !to_fin.is_empty() {
                self.run_finalizers(to_fin);
            }
        }
        if let Some(outcome) = collect_garbage(
            &mut self.arena,
            &self.pinned_const_sids,
            &self.pinned_chunk_protos,
            &self.proto_children,
            &mut self.host_mod_tables,
        ) {
            self.reclaim_dead_protos(&outcome.live_protos);
            if !outcome.to_finalize.is_empty() {
                self.run_finalizers(outcome.to_finalize);
            }
        }
        let live_after = live_gc_object_count(&self.arena);
        self.next_gc_threshold = live_after.saturating_mul(2).max(self.config.gc_threshold);
        if self.config.max_total_bytes > 0 {
            let half = (self.config.max_total_bytes >> 1).max(1);
            let head = self.config.max_total_bytes.saturating_sub(self.config.max_total_bytes >> 3);
            let live_bytes = self.arena.total_allocated_bytes;
            self.next_gc_bytes = live_bytes.saturating_mul(2).max(half).min(head.max(1));
        }
    }

    fn unwind_all_suspended_fibers(&mut self) {
        if has_live_suspended_fiber(&self.arena) {
            let mut call_guard = self.runtime_state.begin_call(
                &mut self.arena,
                Some(&self.host),
                self.seed,
                self.slow_call_mask,
                self.config.default_fuel,
            );
            crate::jit::mutator_jit::general::coroutines::unwind_all_suspended_coroutines(
                call_guard.ctx_ptr(),
            );
        }
    }

    /// Reset all Lua globals, closures, upvalues, coroutines, and captured output while keeping
    /// registered Rust host callbacks, pure-Lua modules, and [`LuaConfig`].
    pub fn reset(&mut self) {
        self.unwind_all_suspended_fibers();
        self.code_store.clear();
        self.output_buf.lock().clear();
        self.warn_buf.lock().clear();
        self.seed = self.config.seed;
        self.last_fuel_used = 0;
        self.init_fresh_arena();
    }

    /// Set global variable `_G[name] = value` (passing `None` or [`LuaValue::Nil`] deletes it).
    pub fn set(&mut self, name: &str, value: impl IntoLua) -> Result<(), LuaError> {
        LuaHostRegistry::validate_global_var_name(name)?;
        let lua_val = value.into_lua()?;
        let Some(gid) = self.arena.global_env_table_id else {
            return Ok(());
        };
        let dyn_val = marshal_ret_into_arena(&lua_val, &mut self.arena, 0)
            .map_err(|msg| JitMutatorError::RuntimeError(msg.to_string()))?;
        let key_v = self.arena.alloc_bytes(name.as_bytes());
        let Some((KIND_STR, sid)) = decode_tag(key_v) else {
            return Err(JitMutatorError::RuntimeError(String::from("not enough memory")));
        };
        self.arena.table_map_set(gid, JitTableKey::Str(sid), dyn_val);
        self.arena.update_table_mm_cache(gid, sid, dyn_val);
        mark_env_table_dirty_arena(&mut self.arena, gid, JitTableKey::Str(sid));
        self.arena.sync_table_header(gid);
        freeze_live_strings(&mut self.arena);
        self.maybe_auto_gc();
        Ok(())
    }

    /// Read and convert global variable `_G[name]` to `T`.
    pub fn get<T: FromLua>(&self, name: &str) -> Result<T, LuaError> {
        T::from_lua(self.raw_global_value(name)?)
    }

    /// Read global variable `_G[name]`, returning `Ok(None)` when absent or `nil`.
    pub fn get_opt<T: FromLua>(&self, name: &str) -> Result<Option<T>, LuaError> {
        let val = self.raw_global_value(name)?;
        if val.is_nil() {
            Ok(None)
        } else {
            T::from_lua(val).map(Some)
        }
    }

    /// Return `true` if `_G[name]` is set to any non-`nil` value (including Lua/host functions).
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        let Some(gid) = self.arena.global_env_table_id else {
            return false;
        };
        self.arena.table_map_get_by_bytes(gid, name.as_bytes()) != DYN_NIL
    }

    /// Return `true` if `func_path` (e.g. `"on_event"` or `"plugin.handle"`) resolves to a Lua
    /// function or callable table (with a `__call` metamethod).
    #[must_use]
    pub fn has_function(&self, func_path: &str) -> bool {
        let Some(val) = self.peek_dotted_global(func_path) else {
            return false;
        };
        match decode_tag(val) {
            Some((KIND_CLOSURE, _)) => true,
            Some((KIND_TABLE, tid)) => self
                .arena
                .tables
                .get(tid as usize)
                .and_then(|t| t.metatable)
                .is_some_and(|mt| self.arena.table_map_get_by_bytes(mt, b"__call") != DYN_NIL),
            _ => false,
        }
    }

    /// Delete `_G[name]` and return its previous value ([`LuaValue::Nil`] if unset).
    pub fn remove(&mut self, name: &str) -> Result<LuaValue, LuaError> {
        let prev = self.raw_global_value(name)?;
        self.set(name, LuaValue::Nil)?;
        Ok(prev)
    }

    fn raw_global_value(&self, name: &str) -> Result<LuaValue, LuaError> {
        let Some(gid) = self.arena.global_env_table_id else {
            return Ok(LuaValue::Nil);
        };
        let raw = self.arena.table_map_get_by_bytes(gid, name.as_bytes());
        if raw == DYN_NIL {
            Ok(LuaValue::Nil)
        } else {
            LuaValue::try_from_arena_val(&self.arena, raw, 0)
        }
    }

    fn peek_dotted_global(&self, path: &str) -> Option<u64> {
        if path.is_empty() {
            return None;
        }
        let mut cur = make_tagged(KIND_TABLE, self.arena.global_env_table_id?);
        for part in path.split('.') {
            if part.is_empty() {
                return None;
            }
            let (KIND_TABLE, tid) = decode_tag(cur)? else {
                return None;
            };
            cur = self.arena.table_map_get_by_bytes(tid, part.as_bytes());
            if cur == DYN_NIL {
                return None;
            }
        }
        Some(cur)
    }

    /// Compile and execute a Lua 5.4 chunk, persisting any globals, functions, tables, and
    /// captured closure upvalues inside this [`Lua`] VM.
    pub fn exec(&mut self, chunk: &str) -> Result<(), LuaError> {
        self.exec_with_fuel(chunk, self.config.default_fuel)
    }

    /// Compile and execute a Lua 5.4 chunk with an explicit instruction `fuel` budget.
    pub fn exec_with_fuel(&mut self, chunk: &str, fuel: u32) -> Result<(), LuaError> {
        let expanded = self.expand_modules(chunk)?;
        let stmts = parse_lua_chunk_stmts_lined(&expanded)?;
        self.eval_or_exec_stmts(stmts, chunk, fuel, |_, _, _| Ok(()))
    }

    /// Compile and evaluate either a Lua 5.4 expression (`"1 + 2"`, `"a, b"`) or a full chunk
    /// (`"local s = 0; for i = 1, 10 do s = s + i end; return s"`), converting the return value(s)
    /// to `R` (supports single values, `Option<T>`, and multi-return tuples).
    pub fn eval<R: FromLuaMulti>(&mut self, chunk_or_expr: &str) -> Result<R, LuaError> {
        self.eval_with_fuel(chunk_or_expr, self.config.default_fuel)
    }

    /// Compile and evaluate a Lua 5.4 expression or chunk with an explicit instruction `fuel` budget.
    pub fn eval_with_fuel<R: FromLuaMulti>(
        &mut self,
        chunk_or_expr: &str,
        fuel: u32,
    ) -> Result<R, LuaError> {
        let expanded = self.expand_modules(chunk_or_expr)?;
        let stmts = parse_eval_stmts(&expanded)?;
        self.eval_or_exec_stmts(stmts, chunk_or_expr, fuel, extract_call_returns_as::<R>)
    }

    /// Compile a Lua 5.4 chunk into this VM without executing it yet (mirrors `luaL_loadstring`),
    /// returning a [`LuaChunkId`] callable repeatedly via [`Self::call_chunk`].
    pub fn load_chunk(&mut self, chunk: &str) -> Result<LuaChunkId, LuaError> {
        let expanded = self.expand_modules(chunk)?;
        let stmts = parse_lua_chunk_stmts_lined(&expanded)?;
        self.compile_chunk_stmts(stmts, chunk)
    }

    /// Execute a precompiled [`LuaChunkId`] with vararg `args` (`...`) using default fuel.
    pub fn call_chunk<R: FromLuaMulti>(
        &mut self,
        chunk: LuaChunkId,
        args: impl IntoLuaMulti,
    ) -> Result<R, LuaError> {
        self.call_chunk_with_fuel(chunk, args, self.config.default_fuel)
    }

    /// Execute a precompiled [`LuaChunkId`] with vararg `args` (`...`) and explicit `fuel`.
    pub fn call_chunk_with_fuel<R: FromLuaMulti>(
        &mut self,
        chunk: LuaChunkId,
        args: impl IntoLuaMulti,
        fuel: u32,
    ) -> Result<R, LuaError> {
        let arg_vals = args.into_lua_multi()?;
        let callee = make_tagged(KIND_CLOSURE, chunk.0);
        self.run_callable_in_vm_as(callee, &arg_vals, fuel)
    }

    /// Call a Lua function (or `__call` table) by global name (`"process"`) or dotted table path
    /// (`"plugin.handlers.on_request"`) directly in native Cranelift code with zero recompilation.
    pub fn call<R: FromLuaMulti>(
        &mut self,
        func_path: &str,
        args: impl IntoLuaMulti,
    ) -> Result<R, LuaError> {
        self.call_with_fuel(func_path, args, self.config.default_fuel)
    }

    /// Call a global or dotted-path Lua function with an explicit instruction `fuel` budget.
    pub fn call_with_fuel<R: FromLuaMulti>(
        &mut self,
        func_path: &str,
        args: impl IntoLuaMulti,
        fuel: u32,
    ) -> Result<R, LuaError> {
        let arg_vals = args.into_lua_multi()?;
        let (callee, remaining_fuel, resolve_fuel_used) =
            self.resolve_callable_path(func_path, fuel)?;
        if remaining_fuel == 0 {
            self.last_fuel_used = resolve_fuel_used;
            return Err(JitMutatorError::Timeout { max_fuel: fuel });
        }
        let res = self.run_callable_in_vm_as(callee, &arg_vals, remaining_fuel);
        self.last_fuel_used = resolve_fuel_used.saturating_add(self.last_fuel_used);
        res
    }

    /// Register an infallible, strongly-typed global Rust function `name(...)`.
    ///
    /// Supports 0 arguments (`|(): ()| ...`), single arguments (`|x: i64| ...`), tuples up to 8
    /// elements (`|(a, b): (String, Option<i64>)| ...`), [`super::LuaMultiValue`], and single or
    /// tuple multi-returns. May be called before or after [`Self::exec`].
    pub fn register_fn<A, R, F>(&mut self, name: &str, func: F) -> Result<&mut Self, LuaError>
    where
        A: FromLuaMulti,
        R: IntoLuaMulti,
        F: Fn(A) -> R + Send + Sync + 'static,
    {
        self.register_raw_fn(name, move |_call, args| {
            let typed = A::from_lua_multi(args).map_err(|e| e.to_string())?;
            func(typed).into_lua_multi().map_err(|e| e.to_string())
        })
    }

    /// Register a fallible, strongly-typed global Rust function `name(...)`. Returning `Err(e)`
    /// raises a catchable Lua 5.4 runtime error (`pcall`/`xpcall` compatible).
    pub fn register_try_fn<A, R, E, F>(
        &mut self,
        name: &str,
        func: F,
    ) -> Result<&mut Self, LuaError>
    where
        A: FromLuaMulti,
        R: IntoLuaMulti,
        E: Display,
        F: Fn(A) -> Result<R, E> + Send + Sync + 'static,
    {
        self.register_raw_fn(name, move |_call, args| {
            let typed = A::from_lua_multi(args).map_err(|e| e.to_string())?;
            let ret = func(typed).map_err(|e| e.to_string())?;
            ret.into_lua_multi().map_err(|e| e.to_string())
        })
    }

    /// Register an infallible, strongly-typed namespaced Rust function `module.name(...)`, exposing
    /// `module` as a read-only global Lua table. Multiple functions can be added to the same module.
    pub fn register_module_fn<A, R, F>(
        &mut self,
        module: &str,
        name: &str,
        func: F,
    ) -> Result<&mut Self, LuaError>
    where
        A: FromLuaMulti,
        R: IntoLuaMulti,
        F: Fn(A) -> R + Send + Sync + 'static,
    {
        self.register_raw_module_fn(module, name, move |_call, args| {
            let typed = A::from_lua_multi(args).map_err(|e| e.to_string())?;
            func(typed).into_lua_multi().map_err(|e| e.to_string())
        })
    }

    /// Register a fallible, strongly-typed namespaced Rust function `module.name(...)`.
    pub fn register_module_try_fn<A, R, E, F>(
        &mut self,
        module: &str,
        name: &str,
        func: F,
    ) -> Result<&mut Self, LuaError>
    where
        A: FromLuaMulti,
        R: IntoLuaMulti,
        E: Display,
        F: Fn(A) -> Result<R, E> + Send + Sync + 'static,
    {
        self.register_raw_module_fn(module, name, move |_call, args| {
            let typed = A::from_lua_multi(args).map_err(|e| e.to_string())?;
            let ret = func(typed).map_err(|e| e.to_string())?;
            ret.into_lua_multi().map_err(|e| e.to_string())
        })
    }

    /// Register a global host callback with direct access to [`LuaHostCall`] (for custom fuel
    /// charging via [`LuaHostCall::charge_fuel`] and deterministic PRNG access).
    pub fn register_raw_fn<F>(&mut self, name: &str, func: F) -> Result<&mut Self, LuaError>
    where
        F: Fn(&mut LuaHostCall<'_>, &[LuaValue]) -> Result<Vec<LuaValue>, String>
            + Send
            + Sync
            + 'static,
    {
        if self.registered_modules.contains_key(name) {
            return Err(JitMutatorError::SyntaxError(format!(
                "global host function '{name}' collides with registered host module '{name}'"
            )));
        }
        let fn_id = self.host.upsert_vm_fn(None, name, func)?;
        if !self.registered_globals.iter().any(|(n, _)| n == name) {
            self.registered_globals.push((name.to_string(), fn_id));
        }
        self.bind_global_host_closure(name, fn_id);
        freeze_live_strings(&mut self.arena);
        Ok(self)
    }

    /// Register a module-namespaced host callback `module.name(...)` with direct [`LuaHostCall`] access.
    pub fn register_raw_module_fn<F>(
        &mut self,
        module: &str,
        name: &str,
        func: F,
    ) -> Result<&mut Self, LuaError>
    where
        F: Fn(&mut LuaHostCall<'_>, &[LuaValue]) -> Result<Vec<LuaValue>, String>
            + Send
            + Sync
            + 'static,
    {
        if self.registered_globals.iter().any(|(g, _)| g == module) {
            return Err(JitMutatorError::SyntaxError(format!(
                "host module '{module}' collides with registered global host function '{module}'"
            )));
        }
        let fn_id = self.host.upsert_vm_fn(Some(module), name, func)?;
        let members = self.registered_modules.entry(module.to_string()).or_default();
        if !members.iter().any(|(n, _)| n == name) {
            members.push((name.to_string(), fn_id));
        }
        self.bind_module_host_closure(module, name, fn_id);
        freeze_live_strings(&mut self.arena);
        Ok(self)
    }

    /// Register an in-memory pure-Lua module importable via `local m = require("name")`.
    pub fn add_module(&mut self, name: &str, lua_source: impl Into<String>) -> &mut Self {
        let src = lua_source.into();
        if let Some(ref mut vm) = self.arena.vm_modules {
            vm.in_memory_modules.insert(name.to_string(), src.clone());
        }
        self.in_memory_modules.insert(name.to_string(), src);
        self
    }

    /// Configure a filesystem directory searched when resolving `require("name")`.
    pub fn set_module_dir(&mut self, dir: impl Into<PathBuf>) -> &mut Self {
        let path = dir.into();
        if let Some(ref mut vm) = self.arena.vm_modules {
            vm.module_dir = Some(path.clone());
        }
        update_package_path_in_arena(&mut self.arena, &path);
        self.config.module_dir = Some(path);
        self
    }

    /// Switch the active [`LuaPrintMode`] sink for Lua `print(...)` and opt-in `io.write` calls.
    pub fn set_print_mode(&mut self, mode: LuaPrintMode) -> &mut Self {
        self.config.print_mode = mode;
        self.apply_print_mode(mode);
        let sink = self.build_io_stream_sink(mode);
        if let Some(ref mut io_st) = self.arena.io_state {
            io_st.stream_sink = sink;
        }
        self
    }

    fn build_io_stream_sink(
        &self,
        mode: LuaPrintMode,
    ) -> Option<crate::jit::mutator_jit::general::runtime_builtins::io_lib::IoStreamSink> {
        match mode {
            LuaPrintMode::Capture => {
                let buf = Arc::clone(&self.output_buf);
                let cap = self.config.max_output_bytes;
                Some(Arc::new(move |bytes: &[u8]| {
                    let mut g = buf.lock();
                    let room = cap.saturating_sub(g.len());
                    g.extend_from_slice(&bytes[..bytes.len().min(room)]);
                }))
            }
            LuaPrintMode::Stdout => Some(Arc::new(|bytes: &[u8]| {
                let _ = std::io::stdout().lock().write_all(bytes);
            })),
            LuaPrintMode::Stderr => Some(Arc::new(|bytes: &[u8]| {
                let _ = std::io::stderr().lock().write_all(bytes);
            })),
            LuaPrintMode::Discard => None,
        }
    }

    /// Install a custom UTF-8 callback invoked once per Lua `print(...)` line (without `'\n'`).
    pub fn on_print<F>(&mut self, handler: F) -> &mut Self
    where
        F: Fn(&str) + Send + Sync + 'static,
    {
        self.host.on_print(handler);
        self
    }

    /// Install a fallible raw-byte callback invoked once per Lua `print(...)` line (without `'\n'`).
    pub fn on_print_bytes<F>(&mut self, handler: F) -> &mut Self
    where
        F: Fn(&[u8]) -> Result<(), String> + Send + Sync + 'static,
    {
        self.host.on_print_bytes(handler);
        self
    }

    /// Return a UTF-8 snapshot of all captured `print(...)` output without clearing it.
    #[must_use]
    pub fn output(&self) -> String {
        String::from_utf8_lossy(&self.output_buf.lock()).into_owned()
    }

    /// Return a raw-byte snapshot of all captured `print(...)` output without clearing it.
    #[must_use]
    pub fn output_bytes(&self) -> Vec<u8> {
        self.output_buf.lock().clone()
    }

    /// Drain and return all captured `print(...)` output as a UTF-8 `String`.
    #[must_use]
    pub fn take_output(&mut self) -> String {
        let bytes = self.take_output_bytes();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Drain and return all captured `print(...)` output as raw bytes.
    #[must_use]
    pub fn take_output_bytes(&mut self) -> Vec<u8> {
        core::mem::take(&mut *self.output_buf.lock())
    }

    /// Clear the captured `print(...)` buffer.
    pub fn clear_output(&mut self) {
        self.output_buf.lock().clear();
    }

    fn apply_print_mode(&mut self, mode: LuaPrintMode) {
        match mode {
            LuaPrintMode::Capture => {
                let buf = Arc::clone(&self.output_buf);
                let cap = self.config.max_output_bytes;
                self.host.on_print_bytes(move |line| {
                    let mut guard = buf.lock();
                    let needed = line.len().saturating_add(1);
                    if guard.len().saturating_add(needed) > cap {
                        return Err(format!("captured print output exceeded {cap}-byte limit"));
                    }
                    guard.extend_from_slice(line);
                    guard.push(b'\n');
                    Ok(())
                });
            }
            LuaPrintMode::Stdout => {
                self.host.on_print_bytes(|line| {
                    let mut out = std::io::stdout().lock();
                    out.write_all(line)
                        .and_then(|()| out.write_all(b"\n"))
                        .map_err(|e| e.to_string())
                });
            }
            LuaPrintMode::Stderr => {
                self.host.on_print_bytes(|line| {
                    let mut err = std::io::stderr().lock();
                    err.write_all(line)
                        .and_then(|()| err.write_all(b"\n"))
                        .map_err(|e| e.to_string())
                });
            }
            LuaPrintMode::Discard => {
                self.host.clear_print_handler();
            }
        }
    }

    fn bind_global_host_closure(&mut self, name: &str, fn_id: u32) {
        let Some(gid) = self.arena.global_env_table_id else {
            return;
        };
        let kv = self.arena.alloc_bytes(name.as_bytes());
        if let Some((KIND_STR, sid)) = decode_tag(kv) {
            let fv = make_tagged(KIND_CLOSURE, HOST_CLOSURE_BIT | fn_id);
            self.arena.table_map_set(gid, JitTableKey::Str(sid), fv);
            self.arena.update_table_mm_cache(gid, sid, fv);
            mark_env_table_dirty_arena(&mut self.arena, gid, JitTableKey::Str(sid));
            self.arena.sync_table_header(gid);
        }
    }

    fn bind_module_host_closure(&mut self, module: &str, name: &str, fn_id: u32) {
        let Some(gid) = self.arena.global_env_table_id else {
            return;
        };
        let mod_tid = if let Some(&tid) = self.host_mod_tables.get(module) {
            tid
        } else {
            let (tid, t_val) = self.arena.alloc_table();
            if t_val == DYN_NIL {
                return;
            }
            seal_table_readonly(&mut self.arena, tid);
            let mk = self.arena.alloc_bytes(module.as_bytes());
            if let Some((KIND_STR, msid)) = decode_tag(mk) {
                self.arena.table_map_set(gid, JitTableKey::Str(msid), t_val);
                self.arena.sync_table_header(gid);
            }
            self.host_mod_tables.insert(module.to_string(), tid);
            self.arena.vm_host_mod_tids.push(tid);
            tid
        };
        let fk = self.arena.alloc_bytes(name.as_bytes());
        if let Some((KIND_STR, fsid)) = decode_tag(fk) {
            let fv = make_tagged(KIND_CLOSURE, HOST_CLOSURE_BIT | fn_id);
            self.arena.tables[mod_tid as usize].flags &= !TBL_FLAG_READONLY;
            self.arena.table_map_set(mod_tid, JitTableKey::Str(fsid), fv);
            self.arena.tables[mod_tid as usize].flags |= TBL_FLAG_READONLY;
            self.arena.sync_table_header(mod_tid);
        }
    }

    fn expand_modules(&self, src: &str) -> Result<String, LuaError> {
        check_lua_source_size(src)?;
        Ok(src.to_string())
    }

    pub(super) fn sync_after_dynamic_loads(&mut self) {
        if self.arena.dynamic_slow_call_mask != 0 {
            self.slow_call_mask |= self.arena.dynamic_slow_call_mask;
            self.arena.dynamic_slow_call_mask = 0;
        }
        let total_protos = self.arena.sub_func_ptrs.len();
        let cur_slots = self.code_store.len();
        if total_protos > cur_slots {
            self.code_store.extend_empty(total_protos - cur_slots);
        }
        if self.proto_children.len() < total_protos {
            self.proto_children.resize_with(total_protos, Vec::new);
        }
        if self.arena.proto_debug_info.len() < total_protos {
            self.arena.proto_debug_info.resize_with(total_protos, Default::default);
        }
        if let Some(ref mut vm) = self.arena.vm_modules {
            for (gpid, children) in vm.dynamic_proto_children.drain(..) {
                let idx = gpid as usize;
                if idx < self.proto_children.len() {
                    self.proto_children[idx] = children;
                }
            }
        }
    }

    pub(super) fn resolve_callable_path(
        &mut self,
        path: &str,
        fuel: u32,
    ) -> Result<(u64, u32, u32), LuaError> {
        if path.is_empty() {
            return Err(JitMutatorError::RuntimeError(String::from("function name is empty")));
        }
        if let Some(fast) = self.peek_dotted_global(path) {
            return Ok((fast, fuel.max(1), 0));
        }
        let Some(gid) = self.arena.global_env_table_id else {
            return Err(JitMutatorError::RuntimeError(format!(
                "attempt to call a nil value (global '{path}')"
            )));
        };
        let start_fuel = i64::from(fuel.max(1));
        let (res, next_seed, rem_fuel) = {
            let mut call_guard = self.runtime_state.begin_call(
                &mut self.arena,
                Some(&self.host),
                self.seed,
                self.slow_call_mask,
                fuel,
            );
            let mut cur = make_tagged(KIND_TABLE, gid);
            let mut err_out: Option<LuaError> = None;
            for seg in path.split('.') {
                if seg.is_empty() {
                    err_out = Some(JitMutatorError::RuntimeError(format!(
                        "invalid function path '{path}'"
                    )));
                    break;
                }
                let (key, use_raw) = {
                    let (ctx, arena) = call_guard.ctx_and_arena_mut();
                    let k = arena.alloc_bytes(seg.as_bytes());
                    ctx.sync_arena_descriptors(arena);
                    let raw = decode_tag(cur) == Some((KIND_TABLE, gid))
                        && arena.tables[gid as usize].metatable.is_none();
                    (k, raw)
                };
                cur = if use_raw {
                    call_guard.raw_table_get(gid, key)
                } else {
                    jit_gen_table_get(call_guard.ctx_ptr(), cur, key)
                };
                let chk = {
                    let (ctx, arena) = call_guard.ctx_and_arena_mut();
                    check_ctx_error(ctx, arena, fuel)
                };
                if let Err(e) = chk {
                    err_out = Some(e);
                    break;
                }
                if cur == DYN_NIL {
                    err_out = Some(JitMutatorError::RuntimeError(format!(
                        "attempt to call a nil value ('{path}')"
                    )));
                    break;
                }
            }
            let next_seed = call_guard.ctx().seed;
            let rem_fuel = call_guard.ctx().fuel;
            let res = match err_out {
                Some(e) => Err(e),
                None => Ok(cur),
            };
            (res, next_seed, rem_fuel)
        };
        self.seed = next_seed;
        self.sync_after_dynamic_loads();
        let used = start_fuel.saturating_sub(rem_fuel.max(0)).clamp(0, i64::from(u32::MAX)) as u32;
        let remaining = rem_fuel.clamp(0, i64::from(u32::MAX)) as u32;
        freeze_live_strings(&mut self.arena);
        res.map(|callee| (callee, remaining, used))
    }

    pub(super) fn run_callable_in_vm_with<R>(
        &mut self,
        callee: u64,
        args: &[LuaValue],
        fuel: u32,
        convert: impl FnOnce(&JitMutatorContext, &GeneralHostArena, u64) -> Result<R, LuaError>,
    ) -> Result<R, LuaError> {
        let start_fuel = i64::from(fuel.max(1));
        self.arena.jit_threshold = self.config.jit_threshold;
        let (out, next_seed, remaining_fuel) = {
            let mut call_guard = self.runtime_state.begin_call(
                &mut self.arena,
                Some(&self.host),
                self.seed,
                self.slow_call_mask,
                fuel,
            );
            let res = call_guard.invoke_callable(callee, args, fuel);
            let next_seed = call_guard.ctx().seed;
            let remaining_fuel = call_guard.ctx().fuel;
            let out = res.and_then(|first| convert(call_guard.ctx(), call_guard.arena(), first));
            (out, next_seed, remaining_fuel)
        };
        self.seed = next_seed;
        self.last_fuel_used =
            start_fuel.saturating_sub(remaining_fuel.max(0)).clamp(0, i64::from(u32::MAX)) as u32;
        self.sync_after_dynamic_loads();
        freeze_live_strings(&mut self.arena);
        self.promote_hot_interp_protos();
        self.maybe_auto_gc();
        out
    }

    #[inline]
    fn run_callable_in_vm_as<R: FromLuaMulti>(
        &mut self,
        callee: u64,
        args: &[LuaValue],
        fuel: u32,
    ) -> Result<R, LuaError> {
        self.run_callable_in_vm_with(callee, args, fuel, extract_call_returns_as::<R>)
    }

    #[inline]
    pub(super) fn maybe_auto_gc(&mut self) {
        if !self.arena.gc_state.running {
            return;
        }
        let compact_ready =
            self.arena.gc_state.needs_compact && !self::gc::has_live_suspended_fiber(&self.arena);
        let byte_pressure = self.arena.max_total_bytes > 0
            && self.arena.total_allocated_bytes >= self.next_gc_bytes.max(1);
        if compact_ready
            || byte_pressure
            || live_gc_object_count(&self.arena) >= self.next_gc_threshold
        {
            self.gc();
        }
    }
}

#[inline]
fn live_gc_object_count(arena: &GeneralHostArena) -> usize {
    let dyn_strs = arena
        .strings_len
        .saturating_sub(arena.dedup_const_str_count)
        .saturating_sub(arena.free_str_slots.len());
    dyn_strs
        .saturating_add(arena.tables_len)
        .saturating_add(arena.closures.len())
        .saturating_add(arena.boxed_ints.len())
        .saturating_add(arena.iters.len().saturating_sub(arena.free_iter_slots.len()))
}

pub(super) fn parse_eval_stmts(expanded: &str) -> Result<Vec<LuaAstStmt>, JitMutatorError> {
    parse_eval_stmts_bytes(expanded.as_bytes())
}

pub(super) fn parse_eval_stmts_bytes(bytes: &[u8]) -> Result<Vec<LuaAstStmt>, JitMutatorError> {
    let no_bom = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(bytes);
    let trimmed = no_bom.trim_ascii();
    if !trimmed.is_empty() && !trimmed.starts_with(b"return") {
        let mut as_return = Vec::with_capacity(no_bom.len() + 8);
        as_return.extend_from_slice(b"return ");
        as_return.extend_from_slice(no_bom);
        as_return.push(b'\n');
        if let Ok(expr_stmts) =
            crate::jit::mutator_jit::lua_parser::parse_lua_chunk_stmts_lined_bytes(&as_return)
        {
            return Ok(expr_stmts);
        }
    }
    crate::jit::mutator_jit::lua_parser::parse_lua_chunk_stmts_lined_bytes(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_auto_gc_threshold_grows_above_live_set_and_recovers() {
        let mut lua = Lua::with_config(LuaConfig::default().with_gc_threshold(300));
        assert_eq!(lua.next_gc_threshold, 300);
        lua.exec(
            r#"
            live = {}
            for i = 1, 250 do live[i] = { x = i } end
            function noop() return 1 end
            "#,
        )
        .expect("allocate live tables");
        let live_now = live_gc_object_count(&lua.arena);
        assert!(live_now >= 300, "expected >= 300 live objects, got {live_now}");
        assert!(
            lua.next_gc_threshold >= live_now.saturating_mul(2),
            "threshold {} must be >= 2x live set ({})",
            lua.next_gc_threshold,
            live_now
        );
        let threshold_after_seed = lua.next_gc_threshold;
        for _ in 0..10 {
            assert_eq!(lua.call::<i64>("noop", ()).expect("noop"), 1);
        }
        assert_eq!(lua.next_gc_threshold, threshold_after_seed);

        lua.exec("live = nil").expect("clear live tables");
        lua.gc();
        let live_after_clear = live_gc_object_count(&lua.arena);
        assert_eq!(lua.next_gc_threshold, live_after_clear.saturating_mul(2).max(300));
        assert!(lua.next_gc_threshold < threshold_after_seed);
    }
}
