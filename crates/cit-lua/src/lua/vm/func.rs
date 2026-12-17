//! Thread-safe, precompiled Lua 5.4 function handle ([`LuaFunction`], `Clone + Send + Sync`) and
//! target-neutral executable slot storage ([`VmCodeStore`]) shared with [`super::Lua`].

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

#[cfg(feature = "jit")]
use cit::wasm::WasmJitSlot;

use super::runtime_state::{extract_call_returns_as, invoke_arena_callable_raw};
use super::{DEFAULT_VM_FUEL, DEFAULT_VM_MAX_SIZE};
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
use crate::jit::backend::ExecutableSlabSlot;
use crate::jit::compile_stack::with_compile_stack;
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
use crate::jit::mutator_jit::general::codegen::vm_link::compile_rebased_sub_funcs;
use crate::jit::mutator_jit::general::lower::lower_general_lua_program_with_options;
use crate::jit::mutator_jit::general::opt::optimize_general_program;
use crate::jit::mutator_jit::general::rebase::rebase_general_program;
#[cfg(all(feature = "jit", target_family = "wasm"))]
use crate::jit::mutator_jit::general::wasm_codegen::compile_rebased_sub_funcs_wasm;
use crate::jit::mutator_jit::general::{
    make_tagged, GeneralExpr, GeneralFuncIr, GeneralHostArena, GeneralIrProgram, GeneralStmt,
    StaticTableTemplate, KIND_CLOSURE,
};
use crate::jit::mutator_jit::lua_intrinsics::expand_lua_requires;
use crate::jit::mutator_jit::lua_parser::{parse_lua_chunk_stmts, LuaAstExpr, LuaAstStmt};
use crate::jit::mutator_jit::{HostBufferContext, JitMutatorContext, JitMutatorError};
use crate::lua::convert::{FromLuaMulti, IntoLuaMulti};
use crate::lua::table::LuaError;
use crate::lua::LuaHostRegistry;

static NEXT_LUA_FN_ID: AtomicU64 = AtomicU64::new(1 << 48);

/// Cross-platform RAII holder keeping native W^X slab slots or WebAssembly indirect-table slots
/// alive per prototype ID for [`super::Lua`] and [`LuaFunction`].
#[derive(Default)]
pub(super) struct VmCodeStore {
    #[cfg(all(feature = "jit", not(target_family = "wasm")))]
    native_by_proto: Vec<Option<ExecutableSlabSlot>>,
    #[cfg(feature = "jit")]
    wasm_by_proto: Vec<Option<WasmJitSlot>>,
    #[cfg(not(feature = "jit"))]
    proto_count: usize,
}

impl VmCodeStore {
    pub(super) fn clear(&mut self) {
        #[cfg(all(feature = "jit", not(target_family = "wasm")))]
        {
            let slots: Vec<ExecutableSlabSlot> = self.native_by_proto.drain(..).flatten().collect();
            if slots.len() > 1 {
                ExecutableSlabSlot::drop_batch(slots);
            }
        }
        #[cfg(feature = "jit")]
        {
            let wslots: Vec<WasmJitSlot> = self.wasm_by_proto.drain(..).flatten().collect();
            if wslots.len() > 1 {
                WasmJitSlot::drop_batch(wslots);
            }
        }
        #[cfg(not(feature = "jit"))]
        {
            self.proto_count = 0;
        }
    }

    pub(super) fn extend_empty(&mut self, count: usize) {
        #[cfg(all(feature = "jit", not(target_family = "wasm")))]
        self.native_by_proto.resize_with(self.native_by_proto.len() + count, || None);
        #[cfg(feature = "jit")]
        self.wasm_by_proto.resize_with(self.wasm_by_proto.len() + count, || None);
        #[cfg(not(feature = "jit"))]
        {
            self.proto_count = self.proto_count.saturating_add(count);
        }
    }

    #[must_use]
    pub(super) fn len(&self) -> usize {
        #[cfg(feature = "jit")]
        {
            self.wasm_by_proto.len()
        }
        #[cfg(not(feature = "jit"))]
        {
            self.proto_count
        }
    }

    #[cfg(all(feature = "jit", not(target_family = "wasm")))]
    pub(super) fn set_native_slot(&mut self, proto_id: usize, slot: ExecutableSlabSlot) {
        if proto_id >= self.native_by_proto.len() {
            self.native_by_proto.resize_with(proto_id + 1, || None);
        }
        self.native_by_proto[proto_id] = Some(slot);
    }

    pub(super) fn release_slot(&mut self, proto_id: usize) {
        #[cfg(all(feature = "jit", not(target_family = "wasm")))]
        if let Some(entry) = self.native_by_proto.get_mut(proto_id) {
            let _ = entry.take();
        }
        #[cfg(feature = "jit")]
        if let Some(entry) = self.wasm_by_proto.get_mut(proto_id) {
            let _ = entry.take();
        }
        #[cfg(not(feature = "jit"))]
        let _ = proto_id;
    }

    pub(super) fn trim_tail(&mut self, new_len: usize) {
        #[cfg(all(feature = "jit", not(target_family = "wasm")))]
        if new_len < self.native_by_proto.len() {
            let dropped: Vec<ExecutableSlabSlot> =
                self.native_by_proto.drain(new_len..).flatten().collect();
            if dropped.len() > 1 {
                ExecutableSlabSlot::drop_batch(dropped);
            }
        }
        #[cfg(feature = "jit")]
        if new_len < self.wasm_by_proto.len() {
            let dropped: Vec<WasmJitSlot> = self.wasm_by_proto.drain(new_len..).flatten().collect();
            if dropped.len() > 1 {
                WasmJitSlot::drop_batch(dropped);
            }
        }
        #[cfg(not(feature = "jit"))]
        if new_len < self.proto_count {
            self.proto_count = new_len;
        }
    }

    #[must_use]
    pub(super) fn live_slot_count(&self) -> usize {
        #[cfg(all(feature = "jit", not(target_family = "wasm")))]
        {
            self.native_by_proto.iter().filter(|s| s.is_some()).count()
        }
        #[cfg(all(feature = "jit", target_family = "wasm"))]
        {
            self.wasm_by_proto.iter().filter(|s| s.is_some()).count()
        }
        #[cfg(not(feature = "jit"))]
        {
            0
        }
    }
}

impl Drop for VmCodeStore {
    fn drop(&mut self) {
        self.clear();
    }
}

pub(super) struct LinkedSubFuncs {
    pub(super) fn_ptrs: Vec<usize>,
    pub(super) is_vararg: Vec<bool>,
    pub(super) is_slow_call: Vec<bool>,
    pub(super) captured_upvals: Vec<Vec<u32>>,
    pub(super) interp_funcs: Vec<Arc<GeneralFuncIr>>,
}

/// Compile rebased `ir.sub_funcs` for the active host target, appending any owned native or Wasm
/// code leases into `store`.
pub(super) fn compile_and_store_sub_funcs(
    ir: &GeneralIrProgram,
    const_slice: &[Vec<u8>],
    dedup_const_count: usize,
    static_tables: &mut Vec<StaticTableTemplate>,
    (proto_base, interp_base, chunk_upval_base): (u32, usize, Option<u32>),
    store: &mut VmCodeStore,
) -> Result<LinkedSubFuncs, JitMutatorError> {
    #[cfg(all(feature = "jit", not(target_family = "wasm")))]
    {
        let _ = interp_base;
        let batch = compile_rebased_sub_funcs(
            ir,
            const_slice,
            dedup_const_count,
            static_tables,
            proto_base,
            chunk_upval_base,
        )?;
        let count = batch.slots.len();
        store.native_by_proto.extend(batch.slots);
        store.wasm_by_proto.resize_with(store.wasm_by_proto.len() + count, || None);
        Ok(LinkedSubFuncs {
            fn_ptrs: batch.fn_ptrs,
            is_vararg: batch.is_vararg,
            is_slow_call: batch.is_slow_call,
            captured_upvals: batch.captured_upvals,
            interp_funcs: Vec::new(),
        })
    }
    #[cfg(all(feature = "jit", target_family = "wasm"))]
    {
        let _ = (dedup_const_count, static_tables);
        let batch = compile_rebased_sub_funcs_wasm(
            ir,
            const_slice.len(),
            proto_base,
            interp_base,
            chunk_upval_base,
        )?;
        store.wasm_by_proto.extend(batch.wasm_slots);
        Ok(LinkedSubFuncs {
            fn_ptrs: batch.fn_ptrs,
            is_vararg: batch.is_vararg,
            is_slow_call: batch.is_slow_call,
            captured_upvals: batch.captured_upvals,
            interp_funcs: batch.interp_funcs,
        })
    }
    #[cfg(not(feature = "jit"))]
    {
        let _ = (dedup_const_count, static_tables);
        crate::jit::mutator_jit::general::validate::validate_general_program_rebased(
            ir,
            const_slice.len(),
            proto_base,
        )?;
        let is_vararg: Vec<bool> = ir.sub_funcs.iter().map(|f| f.is_vararg).collect();
        let captured_upvals =
            crate::jit::mutator_jit::general::rebase::compute_vm_chunk_captured_upvals(
                ir,
                proto_base,
                chunk_upval_base,
            );
        let mut is_slow_call: Vec<bool> = ir
            .sub_funcs
            .iter()
            .map(|f| {
                f.is_vararg
                    || !f.local_upvals.is_empty()
                    || !f.param_upvals.is_empty()
                    || crate::jit::mutator_jit::general::stmts_have_tail_call(&f.stmts)
            })
            .collect();
        let mut fn_ptrs = vec![0usize; ir.sub_funcs.len()];
        let mut interp_funcs = Vec::new();
        for (idx, sf) in ir.sub_funcs.iter().enumerate() {
            let is_empty =
                sf.stmts.is_empty() && sf.local_upvals.is_empty() && sf.param_upvals.is_empty();
            if is_empty {
                continue;
            }
            let interp_id = interp_base + interp_funcs.len();
            interp_funcs.push(Arc::new(sf.clone()));
            fn_ptrs[idx] = crate::jit::mutator_jit::general::interp::INTERP_SUBFUNC_BIT | interp_id;
            is_slow_call[idx] = true;
        }
        store.extend_empty(ir.sub_funcs.len());
        Ok(LinkedSubFuncs { fn_ptrs, is_vararg, is_slow_call, captured_upvals, interp_funcs })
    }
}

struct LuaFunctionShared {
    id: u64,
    _code: VmCodeStore,
    fn_ptrs: Vec<usize>,
    is_vararg: Vec<bool>,
    is_slow_call: Vec<bool>,
    captured_upvals: Vec<Vec<u32>>,
    interp_sub_funcs: Vec<Arc<GeneralFuncIr>>,
    constants: Vec<Vec<u8>>,
    static_tables: Vec<StaticTableTemplate>,
    num_upvalues: u32,
    preamble_upvals: Vec<(u32, u32)>,
    vararg_mask: u64,
    slow_call_mask: u64,
    entry_proto: u32,
}

thread_local! {
    static LUA_FN_ARENA_POOL: std::cell::RefCell<Vec<GeneralHostArena>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Immutable, thread-safe (`Clone + Send + Sync`) compiled Lua 5.4 function.
///
/// Compile a Lua function once and invoke it concurrently across worker threads, async task pools,
/// or request handlers with zero lock contention, typed multi-arguments, and typed multi-returns.
/// Cloning a [`LuaFunction`] is an $O(1)$ reference-count increment.
///
/// # Example
///
/// ```
/// use cit_lua::LuaFunction;
///
/// let divmod = LuaFunction::compile("return function(a, b) return a // b, a % b end").unwrap();
/// let (q, r): (i64, i64) = divmod.call((47, 5)).unwrap();
/// assert_eq!((q, r), (9, 2));
/// ```
#[derive(Clone)]
pub struct LuaFunction {
    shared: Arc<LuaFunctionShared>,
    host: Option<LuaHostRegistry>,
    default_fuel: u32,
}

impl core::fmt::Debug for LuaFunction {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("LuaFunction")
            .field("id", &self.shared.id)
            .field("sub_funcs", &self.shared.fn_ptrs.len())
            .field("default_fuel", &self.default_fuel)
            .finish()
    }
}

impl LuaFunction {
    /// Compile a Lua 5.4 function (`return function(a, b, ...) ... end`) or vararg chunk
    /// (`local a, b = ...; return a + b`) into a shareable native or WebAssembly [`LuaFunction`].
    pub fn compile(source: &str) -> Result<Self, LuaError> {
        Self::compile_with_options(source, None, None, &BTreeMap::new())
    }

    /// Compile a Lua 5.4 function bound to the sandboxed Rust callbacks in `host`.
    pub fn compile_with_host(source: &str, host: &LuaHostRegistry) -> Result<Self, LuaError> {
        Self::compile_with_options(source, Some(host), None, &BTreeMap::new())
    }

    /// Compile a Lua 5.4 function with optional `host` callbacks and `require(...)` module sources.
    pub fn compile_with_options(
        source: &str,
        host: Option<&LuaHostRegistry>,
        module_dir: Option<&Path>,
        in_memory_modules: &BTreeMap<String, String>,
    ) -> Result<Self, LuaError> {
        crate::jit::mutator_jit::lua_module_loader::check_lua_source_size(source)?;
        let expanded = if source.contains("require") {
            expand_lua_requires(source, module_dir, in_memory_modules)?
        } else {
            source.to_string()
        };
        let shared = with_compile_stack(|| compile_shared_lua_fn(&expanded, host))?;
        Ok(Self { shared: Arc::new(shared), host: host.cloned(), default_fuel: DEFAULT_VM_FUEL })
    }

    /// Return a copy of this handle with a customized default per-call instruction fuel budget.
    #[inline]
    #[must_use]
    pub const fn with_default_fuel(mut self, fuel: u32) -> Self {
        self.default_fuel = fuel;
        self
    }

    /// Returns the [`crate::ExecutionMode`] compiled into this function handle (`NativeJit` on
    /// native 64-bit targets with `jit` enabled, `WasmJit` on `wasm32` when dynamically compiled,
    /// or `Interpreter` when backed by the portable IR interpreter fallback).
    #[inline]
    #[must_use]
    pub fn execution_mode(&self) -> crate::ExecutionMode {
        #[cfg(all(feature = "jit", not(target_family = "wasm")))]
        {
            crate::ExecutionMode::NativeJit
        }
        #[cfg(all(feature = "jit", target_family = "wasm"))]
        {
            if !self.shared.interp_sub_funcs.is_empty() {
                crate::ExecutionMode::Interpreter
            } else {
                crate::ExecutionMode::WasmJit
            }
        }
        #[cfg(not(feature = "jit"))]
        {
            crate::ExecutionMode::Interpreter
        }
    }

    /// Rebind the [`LuaHostRegistry`] (for example, to swap a `print` capture sink per thread)
    /// when its [`LuaHostRegistry::schema_digest`] matches the schema used at compile time.
    pub fn with_host(mut self, host: LuaHostRegistry) -> Result<Self, LuaError> {
        let expected = self
            .host
            .as_ref()
            .map_or(crate::jit::mutator_jit::cache::EMPTY_HOST_SCHEMA_DIGEST, |h| {
                h.schema_digest()
            });
        if host.schema_digest() != expected {
            return Err(JitMutatorError::UnsupportedConstruct(String::from(
                "host registry schema does not match compiled LuaFunction",
            )));
        }
        self.host = Some(host);
        Ok(self)
    }

    /// Invoke the compiled function with `args` using its configured default fuel budget.
    pub fn call<R: FromLuaMulti>(&self, args: impl IntoLuaMulti) -> Result<R, LuaError> {
        self.call_with_fuel(args, self.default_fuel)
    }

    /// Invoke the compiled function with `args` and an explicit instruction `fuel` budget.
    pub fn call_with_fuel<R: FromLuaMulti>(
        &self,
        args: impl IntoLuaMulti,
        fuel: u32,
    ) -> Result<R, LuaError> {
        let arg_vals = args.into_lua_multi()?;
        let mut arena = LUA_FN_ARENA_POOL.with(|pool| pool.borrow_mut().pop()).unwrap_or_default();
        let sh = &self.shared;
        let same_fn = arena.seeded_mutator_id == sh.id && sh.id != 0;
        arena.reset_with_constants(sh.id, &sh.constants, sh.num_upvalues, 0, &sh.fn_ptrs);
        arena.vararg_func_mask = sh.vararg_mask;
        if !same_fn || arena.vararg_subfuncs.len() != sh.is_vararg.len() {
            arena.vararg_subfuncs.clone_from(&sh.is_vararg);
            arena.slow_call_subfuncs.clone_from(&sh.is_slow_call);
            arena.proto_captured_upvals.clone_from(&sh.captured_upvals);
            arena.static_tables.clone_from(&sh.static_tables);
            arena.interp_sub_funcs.clone_from(&sh.interp_sub_funcs);
        }
        for &(uv, pid) in &sh.preamble_upvals {
            if let Some(slot) = arena.upvalues.get_mut(uv as usize) {
                *slot = make_tagged(KIND_CLOSURE, pid);
            }
        }

        let rets_res = {
            arena.is_vm_mode = true;
            arena.max_items = crate::jit::mutator_jit::general::DEFAULT_VM_MAX_ARENA_ITEMS;
            arena.max_string_bytes = crate::jit::mutator_jit::general::DEFAULT_VM_MAX_STRING_BYTES;
            let arena_ptr: *mut GeneralHostArena = &raw mut arena;
            let mut empty_buf = Vec::new();
            let mut host_ctx = HostBufferContext {
                buf: &mut empty_buf,
                is_slice_backed: false,
                donors: &[],
                constants: &sh.constants,
                snippet_pools: &[],
                dyn_bytes: &mut [],
                dyn_int_lists: &mut [],
                general_arena_ptr: Some(arena_ptr),
                cross_call_state: None,
                testcase_state: None,
                host_registry: self.host.as_ref(),
            };
            let mut ctx = JitMutatorContext::new(
                core::ptr::null_mut(),
                0,
                DEFAULT_VM_MAX_SIZE,
                1,
                i64::from(fuel.max(1)),
                (&raw mut host_ctx).cast::<c_void>(),
            );
            ctx.sub_func_ptrs_ptr = sh.fn_ptrs.as_ptr();
            ctx.sub_func_count = sh.fn_ptrs.len().min(u32::MAX as usize) as u32;
            ctx.vararg_func_mask = sh.vararg_mask;
            ctx.slow_call_func_mask = sh.slow_call_mask;
            // SAFETY: `arena_ptr` points to our uniquely owned local `arena` before JIT entry.
            ctx.sync_arena_descriptors(unsafe { &mut *arena_ptr });
            let ctx_ptr: *mut JitMutatorContext = &raw mut ctx;

            let entry_callee = make_tagged(KIND_CLOSURE, sh.entry_proto);
            // SAFETY: `ctx_ptr` and `arena_ptr` are disjoint live stack allocations uniquely owned
            // by this call frame, and `host_ctx.general_arena_ptr` shares `arena_ptr`'s provenance.
            let raw_res = unsafe {
                invoke_arena_callable_raw(ctx_ptr, arena_ptr, entry_callee, &arg_vals, fuel)
            };
            // SAFETY: `invoke_arena_callable_raw` has returned; no JIT code is active.
            let extracted = raw_res.and_then(|first| unsafe {
                extract_call_returns_as::<R>(&*ctx_ptr, &*arena_ptr, first)
            });
            crate::jit::mutator_jit::general::coroutines::unwind_all_suspended_coroutines(ctx_ptr);
            let pending_fin = {
                // SAFETY: `arena_ptr` is uniquely owned by this frame and no JIT code is active.
                let arena_ref = unsafe { &mut *arena_ptr };
                let mut f = core::mem::take(&mut arena_ref.finalizable_objs);
                f.reverse();
                f
            };
            if !pending_fin.is_empty() {
                crate::jit::mutator_jit::general::runtime_builtins::debug_gc::run_finalizers_in_vm(
                    ctx_ptr,
                    pending_fin,
                );
            }
            extracted
        };

        LUA_FN_ARENA_POOL.with(|pool| {
            let mut p = pool.borrow_mut();
            if p.len() < 8 {
                p.push(arena);
            }
        });

        rets_res
    }
}

fn extract_pure_preamble_upvals(stmts: &[GeneralStmt]) -> Option<Vec<(u32, u32)>> {
    let mut out = Vec::new();
    for stmt in stmts {
        match stmt {
            GeneralStmt::AssignUpval { upval, expr: GeneralExpr::ClosureNew { proto_id } } => {
                out.push((*upval, *proto_id));
            }
            GeneralStmt::IfPreambleNotHydrated(inner) => {
                out.extend(extract_pure_preamble_upvals(inner)?);
            }
            GeneralStmt::Return(exprs)
                if matches!(exprs.as_slice(), [GeneralExpr::ClosureNew { .. }]) => {}
            _ => return None,
        }
    }
    Some(out)
}

fn compile_shared_lua_fn(
    expanded: &str,
    host: Option<&LuaHostRegistry>,
) -> Result<LuaFunctionShared, JitMutatorError> {
    let parsed = parse_lua_chunk_stmts(expanded)?;
    let schema = host.map(LuaHostRegistry::schema);

    // Fast path for chunks of the form `local function helper(...) ... end; return function(...) ... end`:
    // lower `FuncDecl` helpers as top-level preamble upvalues so they bind directly without per-call
    // `AllocUpvalCell` / `CLOSURE_INST_BIT` heap closures or a vararg wrapper frame.
    let pure_local_func_preamble = parsed.len() >= 2
        && parsed[..parsed.len() - 1].iter().all(|s| matches!(s, LuaAstStmt::FuncDecl { .. }))
        && matches!(parsed.last(), Some(LuaAstStmt::Return(Some(LuaAstExpr::FuncLit { .. }))));

    let (mut ir, preamble_upvals) = if pure_local_func_preamble {
        let split = parsed.len() - 1;
        let mut try_ir = lower_general_lua_program_with_options(
            &[],
            &parsed[..split],
            &parsed[split..],
            schema,
            false,
        )?;
        optimize_general_program(&mut try_ir);
        if let Some(upvals) = extract_pure_preamble_upvals(&try_ir.main_func.stmts) {
            (try_ir, upvals)
        } else {
            let entry_lit = build_entry_func_lit(parsed);
            let wrapper_body = vec![LuaAstStmt::Return(Some(entry_lit))];
            let mut fb_ir =
                lower_general_lua_program_with_options(&[], &[], &wrapper_body, schema, false)?;
            optimize_general_program(&mut fb_ir);
            (fb_ir, Vec::new())
        }
    } else {
        let entry_lit = build_entry_func_lit(parsed);
        let wrapper_body = vec![LuaAstStmt::Return(Some(entry_lit))];
        let mut fb_ir =
            lower_general_lua_program_with_options(&[], &[], &wrapper_body, schema, false)?;
        optimize_general_program(&mut fb_ir);
        (fb_ir, Vec::new())
    };
    let entry_proto = find_returned_proto(&ir.main_func.stmts)?;
    let constants = core::mem::take(&mut ir.constants);
    let identity: Vec<u32> = (0..constants.len() as u32).collect();
    rebase_general_program(&mut ir, &identity, 0, 0);

    let mut static_tables = Vec::new();
    let mut code = VmCodeStore::default();
    let linked = compile_and_store_sub_funcs(
        &ir,
        &constants,
        constants.len(),
        &mut static_tables,
        (0, 0, None),
        &mut code,
    )?;
    let mut vararg_mask = 0u64;
    let mut slow_call_mask = 0u64;
    for (idx, (&va, &slow)) in
        linked.is_vararg.iter().zip(linked.is_slow_call.iter()).enumerate().take(64)
    {
        if va {
            vararg_mask |= 1u64 << idx;
        }
        if slow {
            slow_call_mask |= 1u64 << idx;
        }
    }

    Ok(LuaFunctionShared {
        id: NEXT_LUA_FN_ID.fetch_add(1, Ordering::Relaxed),
        _code: code,
        fn_ptrs: linked.fn_ptrs,
        is_vararg: linked.is_vararg,
        is_slow_call: linked.is_slow_call,
        captured_upvals: linked.captured_upvals,
        interp_sub_funcs: linked.interp_funcs,
        constants,
        static_tables,
        num_upvalues: ir.num_upvalues,
        preamble_upvals,
        vararg_mask,
        slow_call_mask,
        entry_proto,
    })
}

fn build_entry_func_lit(mut stmts: Vec<LuaAstStmt>) -> LuaAstExpr {
    if stmts.len() == 1 {
        if let LuaAstStmt::Return(Some(expr @ LuaAstExpr::FuncLit { .. })) = &stmts[0] {
            return expr.clone();
        }
    }
    if matches!(stmts.last(), Some(LuaAstStmt::Return(Some(LuaAstExpr::FuncLit { .. })))) {
        if let Some(LuaAstStmt::Return(Some(fn_lit))) = stmts.pop() {
            stmts.push(LuaAstStmt::Return(Some(LuaAstExpr::Call {
                callee: Box::new(fn_lit),
                method: None,
                args: vec![LuaAstExpr::Vararg],
            })));
            return LuaAstExpr::FuncLit { params: Vec::new(), is_vararg: true, body: stmts };
        }
    }
    LuaAstExpr::FuncLit { params: Vec::new(), is_vararg: true, body: stmts }
}

pub(super) fn find_returned_proto(stmts: &[GeneralStmt]) -> Result<u32, JitMutatorError> {
    let mut var_proto: BTreeMap<u32, u32> = BTreeMap::new();
    for stmt in stmts {
        match stmt {
            GeneralStmt::AssignVar { var, expr: GeneralExpr::ClosureNew { proto_id } } => {
                var_proto.insert(*var, *proto_id);
            }
            GeneralStmt::Return(exprs) => match exprs.first() {
                Some(GeneralExpr::ClosureNew { proto_id }) => return Ok(*proto_id),
                Some(GeneralExpr::Var(v)) => {
                    if let Some(&pid) = var_proto.get(v) {
                        return Ok(pid);
                    }
                }
                _ => {}
            },
            _ => {}
        }
    }
    Err(JitMutatorError::CodegenError(String::from("failed to resolve compiled entry prototype")))
}
