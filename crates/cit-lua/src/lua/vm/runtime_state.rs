//! Heap-pinned runtime context ([`VmRuntimeState`]) and alias-free raw-pointer call invocation
//! for [`super::Lua`] and [`super::LuaFunction`].
//!
//! Stackful Lua 5.4 coroutines keep a raw `*mut JitMutatorContext` across `coroutine.yield`
//! suspensions, across separate [`super::Lua::exec`] / [`super::Lua::eval`] / [`super::Lua::call`]
//! invocations, and across `Lua: Send` thread moves. Pinning the scratch buffer,
//! [`HostBufferContext`], and [`JitMutatorContext`] on the heap inside [`VmRuntimeState`] gives
//! every suspended fiber a permanently valid pointer address for the entire lifetime of [`super::Lua`].

use std::ffi::c_void;
use std::marker::PhantomData;

use super::DEFAULT_VM_MAX_SIZE;
use crate::jit::mutator_jit::general::fast_types::INVALID_CACHE_TAG;
use crate::jit::mutator_jit::general::interp::eval_interpreted_chunk_body;
use crate::jit::mutator_jit::general::metatables::raw_table_get_val;
use crate::jit::mutator_jit::general::runtime::{jit_gen_call, jit_gen_call_reg};
use crate::jit::mutator_jit::general::{
    decode_tag, GeneralFuncIr, GeneralHostArena, DYN_NIL, KIND_TABLE,
};
use crate::jit::mutator_jit::{
    HostBufferContext, JitMutatorContext, JitMutatorError, JIT_STATUS_RUNTIME_ERROR,
    JIT_STATUS_SKIPPED, JIT_STATUS_TIMEOUT,
};
use crate::lua::convert::FromLuaMulti;
use crate::lua::host::marshal_ret_into_arena;
use crate::lua::table::LuaError;
use crate::lua::{LuaHostRegistry, LuaValue, MAX_HOST_MULTI_RETURNS};

/// Maximum register-passed Lua call arguments handled without touching `arena.call_args`.
const INLINE_CALL_REG_ARGS: usize = 3;
/// Maximum return values converted on the stack without allocating a `Vec<LuaValue>`.
const INLINE_CALL_RET_CAP: usize = 8;

/// Heap-pinned execution context owned uniquely by [`super::Lua`].
///
/// Each inner allocation is stored behind an owned raw pointer (`Box::into_raw`) so that:
/// 1. Moving [`super::Lua`] across stack frames or threads never invalidates `ctx_ptr`,
///    `host_ctx_ptr`, or `empty_buf_ptr`.
/// 2. Mutating fields through `ctx_ptr` and `host_ctx_ptr` inside `extern "C"` JIT helpers never
///    aliases sibling struct fields under Stacked Borrows / Tree Borrows.
pub(super) struct VmRuntimeState {
    empty_buf_ptr: *mut Vec<u8>,
    host_ctx_ptr: *mut HostBufferContext<'static>,
    ctx_ptr: *mut JitMutatorContext,
    cached_arena_ptr: *mut GeneralHostArena,
    cached_desc_epoch: u64,
}

// SAFETY: `VmRuntimeState` uniquely owns all three heap allocations (`empty_buf_ptr`,
// `host_ctx_ptr`, `ctx_ptr`). Outside an active `VmCallGuard`, `host_ctx.host_registry` and
// `host_ctx.general_arena_ptr` are guaranteed `None`, so transferring `VmRuntimeState` to another
// thread transfers exclusive ownership with zero shared references.
unsafe impl Send for VmRuntimeState {}

impl VmRuntimeState {
    /// Allocate a fresh heap-pinned [`VmRuntimeState`] initialized with `seed` and `fuel`.
    #[must_use]
    pub(super) fn new(seed: u64, fuel: u32) -> Self {
        let empty_buf_ptr = Box::into_raw(Box::new(Vec::<u8>::new()));
        // SAFETY: `empty_buf_ptr` was just produced by `Box::into_raw` and is uniquely owned by
        // `host_ctx_ptr` until `VmRuntimeState::drop` frees `host_ctx_ptr` first and `empty_buf_ptr`
        // afterwards.
        let buf_ref: &'static mut Vec<u8> = unsafe { &mut *empty_buf_ptr };
        let host_ctx = HostBufferContext {
            buf: buf_ref,
            is_slice_backed: false,
            donors: &[],
            constants: &[],
            snippet_pools: &[],
            dyn_bytes: &mut [],
            dyn_int_lists: &mut [],
            general_arena_ptr: None,
            cross_call_state: None,
            testcase_state: None,
            host_registry: None,
        };
        let host_ctx_ptr = Box::into_raw(Box::new(host_ctx));
        let ctx = JitMutatorContext::new(
            core::ptr::null_mut(),
            0,
            DEFAULT_VM_MAX_SIZE,
            seed,
            i64::from(fuel.max(1)),
            host_ctx_ptr.cast::<c_void>(),
        );
        let ctx_ptr = Box::into_raw(Box::new(ctx));
        Self {
            empty_buf_ptr,
            host_ctx_ptr,
            ctx_ptr,
            cached_arena_ptr: core::ptr::null_mut(),
            cached_desc_epoch: 0,
        }
    }

    /// Prepare the heap-pinned [`JitMutatorContext`] and [`HostBufferContext`] in-place for a
    /// single VM invocation, returning a [`VmCallGuard`] that uniquely borrows `arena` for the
    /// duration of the call and clears borrowed pointers on drop.
    pub(super) fn begin_call<'a>(
        &'a mut self,
        arena: &'a mut GeneralHostArena,
        host_registry: Option<&'a LuaHostRegistry>,
        seed: u64,
        slow_call_mask: u64,
        fuel: u32,
    ) -> VmCallGuard<'a> {
        let arena_ptr: *mut GeneralHostArena = &raw mut *arena;
        // SAFETY: `self` uniquely owns `host_ctx_ptr` and `ctx_ptr`, and `arena_ptr` is the sole
        // raw pointer derived from `arena: &'a mut GeneralHostArena` for the lifetime of the guard.
        unsafe {
            let host_ctx = &mut *self.host_ctx_ptr;
            host_ctx.buf.clear();
            host_ctx.general_arena_ptr = Some(arena_ptr);
            // SAFETY: `VmCallGuard<'a>` ties the lifetime `'a` of `host_registry` to this guard
            // and unconditionally restores `host_ctx.host_registry = None` in `Drop`.
            host_ctx.host_registry = host_registry
                .map(|reg| core::mem::transmute::<&LuaHostRegistry, &'static LuaHostRegistry>(reg));

            let arena_ref = &mut *arena_ptr;
            let ctx = &mut *self.ctx_ptr;
            ctx.buf_ptr = core::ptr::null_mut();
            ctx.buf_len = 0;
            ctx.max_size = DEFAULT_VM_MAX_SIZE;
            ctx.seed = seed;
            ctx.fuel = i64::from(fuel.max(1));
            ctx.mutated = 0;
            ctx.status = JIT_STATUS_SKIPPED;
            ctx.error_code = 0;
            ctx.host_ptr = self.host_ctx_ptr.cast::<c_void>();
            let warm_hints = self.cached_arena_ptr == arena_ptr
                && self.cached_desc_epoch == arena_ref.desc_epoch;
            if warm_hints {
                let mut keep_last_table = false;
                if let Some((KIND_TABLE, tid)) = decode_tag(ctx.last_table_tag) {
                    if (tid as usize) < arena_ref.tables_len {
                        if let Some(tbl) = arena_ref.tables.get(tid as usize) {
                            if tbl.metatable.is_none() {
                                ctx.last_table_array_ptr = tbl.array.as_ptr();
                                ctx.last_table_array_len = arena_ref.table_dense_len(tid) as usize;
                                keep_last_table = true;
                            }
                        }
                    }
                }
                if !keep_last_table {
                    ctx.last_table_tag = INVALID_CACHE_TAG;
                    ctx.last_table_array_ptr = core::ptr::null();
                    ctx.last_table_array_len = 0;
                }
            } else {
                ctx.last_table_tag = INVALID_CACHE_TAG;
                ctx.last_table_array_ptr = core::ptr::null();
                ctx.last_table_array_len = 0;
                ctx.map_slot_hints.fill(0);
                self.cached_arena_ptr = arena_ptr;
                self.cached_desc_epoch = arena_ref.desc_epoch;
            }
            ctx.last_inplace_owned_tag = INVALID_CACHE_TAG;
            ctx.sub_func_ptrs_ptr = arena_ref.sub_func_ptrs.as_ptr();
            ctx.sub_func_count = arena_ref.sub_func_ptrs.len().min(u32::MAX as usize) as u32;
            ctx.vararg_func_mask = arena_ref.vararg_func_mask;
            ctx.slow_call_func_mask = slow_call_mask;
            ctx.call_depth = 0;
            ctx.multi_rets_dirty = 0;
            ctx.current_line = 0;
            ctx.gc_frame_head = core::ptr::null();
            ctx.last_iter_closer = DYN_NIL;
            arena_ref.ensure_frame_trace();
            arena_ref.error_call_frames.clear();
            ctx.clear_active_builder();
            ctx.sync_arena_descriptors(arena_ref);
        }
        VmCallGuard {
            state: self,
            arena_ptr,
            _arena_marker: PhantomData,
            _host_marker: PhantomData,
        }
    }
}

impl Drop for VmRuntimeState {
    fn drop(&mut self) {
        // SAFETY: Drop in strict reverse ownership order (`ctx_ptr`, then `host_ctx_ptr` which
        // holds `&'static mut Vec<u8>` into `empty_buf_ptr`, then `empty_buf_ptr` itself).
        unsafe {
            drop(Box::from_raw(self.ctx_ptr));
            drop(Box::from_raw(self.host_ctx_ptr));
            drop(Box::from_raw(self.empty_buf_ptr));
        }
    }
}

/// Scoped RAII guard binding `host_registry` and `arena` onto [`VmRuntimeState`] for one call
/// and unconditionally clearing those borrowed pointers on exit or unwind.
///
/// Holding `_arena_marker: PhantomData<&'a mut GeneralHostArena>` prevents callers from creating
/// overlapping `&mut GeneralHostArena` references while raw `extern "C"` JIT helpers dereference
/// `host_ctx.general_arena_ptr`.
pub(super) struct VmCallGuard<'a> {
    state: &'a mut VmRuntimeState,
    arena_ptr: *mut GeneralHostArena,
    _arena_marker: PhantomData<&'a mut GeneralHostArena>,
    _host_marker: PhantomData<&'a LuaHostRegistry>,
}

impl VmCallGuard<'_> {
    /// Borrow the active heap-pinned [`JitMutatorContext`] immutably.
    #[inline]
    pub(super) fn ctx(&self) -> &JitMutatorContext {
        // SAFETY: `self.state` uniquely owns `ctx_ptr` for the lifetime of this guard.
        unsafe { &*self.state.ctx_ptr }
    }

    /// Borrow the active [`GeneralHostArena`] immutably.
    #[inline]
    pub(super) fn arena(&self) -> &GeneralHostArena {
        // SAFETY: `self` uniquely borrows `arena_ptr` for `'a` and no JIT call is running.
        unsafe { &*self.arena_ptr }
    }

    /// Temporarily borrow both `ctx` and `arena` mutably for non-reentrant Rust setup/teardown.
    /// The returned references MUST NOT be held across any `extern "C"` JIT helper call.
    #[inline]
    pub(super) fn ctx_and_arena_mut(&mut self) -> (&mut JitMutatorContext, &mut GeneralHostArena) {
        // SAFETY: `self` uniquely owns `ctx_ptr` and uniquely borrows `arena_ptr`; the two
        // pointers refer to disjoint allocations.
        unsafe { (&mut *self.state.ctx_ptr, &mut *self.arena_ptr) }
    }

    /// Return the raw `*mut JitMutatorContext` without creating an `&mut` reference.
    #[inline]
    pub(super) fn ctx_ptr(&mut self) -> *mut JitMutatorContext {
        self.state.ctx_ptr
    }

    /// Return the raw `*mut GeneralHostArena` without creating an `&mut` reference.
    #[inline]
    pub(super) fn arena_ptr(&mut self) -> *mut GeneralHostArena {
        self.arena_ptr
    }

    /// Perform a non-reentrant raw table lookup against `gid` using the pinned host context.
    #[inline]
    pub(super) fn raw_table_get(&mut self, gid: u32, key: u64) -> u64 {
        // SAFETY: `arena_ptr` and `host_ctx_ptr` are disjoint live allocations uniquely accessible
        // through `self`, and `raw_table_get_val` never re-enters JIT code.
        unsafe { raw_table_get_val(&mut *self.arena_ptr, &*self.state.host_ctx_ptr, gid, key) }
    }

    /// Invoke `callee` with `args` through raw pointers so zero Rust `&mut` references alias
    /// `ctx` or `arena` while JIT code and `extern "C"` callbacks execute.
    #[inline]
    pub(super) fn invoke_callable(
        &mut self,
        callee: u64,
        args: &[LuaValue],
        max_fuel: u32,
    ) -> Result<u64, LuaError> {
        let ctx_ptr = self.ctx_ptr();
        let arena_ptr = self.arena_ptr();
        // SAFETY: `self` uniquely owns `ctx_ptr` and borrows `arena_ptr`, and `host_ctx` holds
        // `Some(arena_ptr)` derived from the same borrow.
        unsafe { invoke_arena_callable_raw(ctx_ptr, arena_ptr, callee, args, max_fuel) }
    }

    /// Invoke `callee` with unboxed `i64` scalar arguments (`0..=3` in registers, zero `LuaValue`
    /// or `Vec` heap allocation) through raw pointers.
    #[inline]
    pub(super) fn invoke_i64_callable(
        &mut self,
        callee: u64,
        args: &[i64],
        max_fuel: u32,
    ) -> Result<u64, LuaError> {
        let ctx_ptr = self.ctx_ptr();
        let arena_ptr = self.arena_ptr();
        // SAFETY: `self` uniquely owns `ctx_ptr` and borrows `arena_ptr`, and `host_ctx` holds
        // `Some(arena_ptr)` derived from the same borrow.
        unsafe { invoke_arena_i64_raw(ctx_ptr, arena_ptr, callee, args, max_fuel) }
    }

    /// Execute a one-shot chunk `func` through the portable IR interpreter without creating any
    /// overlapping Rust `&mut` references across `extern "C"` helper calls.
    #[inline]
    pub(super) fn invoke_interpreted_chunk(
        &mut self,
        func: &GeneralFuncIr,
        max_fuel: u32,
    ) -> Result<u64, LuaError> {
        let ctx_ptr = self.ctx_ptr();
        let arena_ptr = self.arena_ptr();
        let saved_tbc_len = {
            // SAFETY: Exclusive pre-call setup; both `&mut` references end before interpreter entry.
            let ctx = unsafe { &mut *ctx_ptr };
            // SAFETY: Disjoint from `ctx_ptr`.
            let arena = unsafe { &mut *arena_ptr };
            arena.multi_rets.clear();
            arena.call_args.clear();
            arena.vararg_stack.clear();
            arena.dynamic_error.clear();
            arena.dynamic_error_val = None;
            arena.error_call_frames.clear();
            arena.oom_raised = false;
            ctx.status = 0;
            ctx.error_code = 0;
            ctx.multi_rets_dirty = 0;
            ctx.sync_arena_descriptors(arena);
            arena.tbc_stack.len()
        };
        let first = eval_interpreted_chunk_body(ctx_ptr, func);
        unwind_tbc_on_top_level_error(ctx_ptr, arena_ptr, saved_tbc_len);
        // SAFETY: Interpreter call has returned; exclusive access resumes.
        let ctx = unsafe { &mut *ctx_ptr };
        // SAFETY: Disjoint from `ctx_ptr`.
        let arena = unsafe { &mut *arena_ptr };
        ctx.flush_active_builder(arena);
        ctx.check_arena_oom(arena);
        check_ctx_error(ctx, arena, max_fuel)?;
        Ok(first)
    }
}

impl Drop for VmCallGuard<'_> {
    fn drop(&mut self) {
        // SAFETY: `self.state` uniquely owns `host_ctx_ptr` and `ctx_ptr`; clearing borrowed
        // pointers ensures zero dangling references survive past the guarded call.
        unsafe {
            let host_ctx = &mut *self.state.host_ctx_ptr;
            host_ctx.host_registry = None;
            host_ctx.general_arena_ptr = None;
            let ctx = &mut *self.state.ctx_ptr;
            ctx.general_arena_ptr = core::ptr::null_mut();
            ctx.clear_active_builder();
        }
    }
}

enum CallDispatchMode {
    Reg([u64; INLINE_CALL_REG_ARGS]),
    Stack,
}

fn unwind_tbc_on_top_level_error(
    ctx_ptr: *mut JitMutatorContext,
    arena_ptr: *mut GeneralHostArena,
    saved_tbc_len: usize,
) {
    let unwind_err_opt = {
        // SAFETY: Exclusive post-call access; no active JIT frame.
        let ctx = unsafe { &mut *ctx_ptr };
        // SAFETY: Disjoint from `ctx_ptr`.
        let arena = unsafe { &mut *arena_ptr };
        if arena.tbc_stack.len() <= saved_tbc_len {
            return;
        }
        if ctx.status == JIT_STATUS_RUNTIME_ERROR {
            let err_val = arena.dynamic_error_val.unwrap_or_else(|| {
                let bytes = arena.dynamic_error.as_bytes().to_vec();
                arena.alloc_bytes(&bytes)
            });
            Some((
                err_val,
                ctx.status,
                ctx.error_code,
                arena.dynamic_error.clone(),
                arena.dynamic_error_val,
            ))
        } else {
            arena.tbc_stack.truncate(saved_tbc_len);
            None
        }
    };
    if let Some((err_val, saved_status, saved_ec, saved_msg, saved_ev)) = unwind_err_opt {
        let (_had_err, final_err) = crate::jit::mutator_jit::general::metatables::unwind_tbc_stack(
            ctx_ptr,
            saved_tbc_len,
            err_val,
            true,
        );
        // SAFETY: Exclusive post-unwind access resumes.
        let ctx = unsafe { &mut *ctx_ptr };
        // SAFETY: Disjoint from `ctx_ptr`.
        let arena = unsafe { &mut *arena_ptr };
        if ctx.status == 0 {
            ctx.status = saved_status;
            ctx.error_code = saved_ec;
            if final_err != err_val {
                arena.dynamic_error_val = Some(final_err);
                arena.dynamic_error = String::from_utf8_lossy(
                    &crate::jit::mutator_jit::general::runtime::format_dyn_val_bytes(
                        arena, final_err,
                    ),
                )
                .into_owned();
            } else {
                arena.dynamic_error = saved_msg;
                arena.dynamic_error_val = saved_ev;
            }
        }
    }
}

struct CallFrameMeta {
    callee: u64,
    nargs: u64,
    saved_tbc_len: usize,
    saved_temp_roots: usize,
    max_fuel: u32,
}

#[inline]
fn reset_call_scratch(ctx: &mut JitMutatorContext, arena: &mut GeneralHostArena) -> (usize, usize) {
    arena.multi_rets.clear();
    arena.call_args.clear();
    arena.vararg_stack.clear();
    arena.dynamic_error.clear();
    arena.dynamic_error_val = None;
    arena.error_call_frames.clear();
    arena.oom_raised = false;
    ctx.status = 0;
    ctx.error_code = 0;
    ctx.multi_rets_dirty = 0;
    (arena.tbc_stack.len(), arena.gc_state.c_temp_args.len())
}

/// # Safety
/// `ctx_ptr` and `arena_ptr` must be valid, non-aliasing, exclusively accessible pointers for the
/// duration of this call, and `ctx_ptr`'s `HostBufferContext::general_arena_ptr` must point to the
/// same `arena_ptr` provenance.
#[inline]
unsafe fn dispatch_and_finalize_raw(
    ctx_ptr: *mut JitMutatorContext,
    arena_ptr: *mut GeneralHostArena,
    mode: CallDispatchMode,
    meta: CallFrameMeta,
) -> Result<u64, LuaError> {
    let first = match mode {
        CallDispatchMode::Reg(reg) => {
            jit_gen_call_reg(ctx_ptr, meta.callee, meta.nargs, reg[0], reg[1], reg[2])
        }
        CallDispatchMode::Stack => jit_gen_call(ctx_ptr, meta.callee, meta.nargs),
    };

    unwind_tbc_on_top_level_error(ctx_ptr, arena_ptr, meta.saved_tbc_len);
    // SAFETY: `jit_gen_call*` has returned; exclusive access to `ctx_ptr` and `arena_ptr` resumes.
    let ctx = unsafe { &mut *ctx_ptr };
    // SAFETY: Disjoint from `ctx_ptr`.
    let arena = unsafe { &mut *arena_ptr };
    arena.gc_state.c_temp_args.truncate(meta.saved_temp_roots);
    ctx.flush_active_builder(arena);
    ctx.check_arena_oom(arena);
    check_ctx_error(ctx, arena, meta.max_fuel)?;
    Ok(first)
}

/// Invoke `callee` with `args` using raw `ctx_ptr` and `arena_ptr`, ensuring that NO Rust
/// `&mut JitMutatorContext` or `&mut GeneralHostArena` reference is live across `jit_gen_call*`.
///
/// # Safety
/// `ctx_ptr` and `arena_ptr` must be valid, non-aliasing, exclusively accessible pointers for the
/// duration of this call, and `ctx_ptr`'s `HostBufferContext::general_arena_ptr` must point to the
/// same `arena_ptr` provenance.
#[inline]
pub(super) unsafe fn invoke_arena_callable_raw(
    ctx_ptr: *mut JitMutatorContext,
    arena_ptr: *mut GeneralHostArena,
    callee: u64,
    args: &[LuaValue],
    max_fuel: u32,
) -> Result<u64, LuaError> {
    let (mode, saved_tbc_len, saved_temp_roots) = {
        // SAFETY: Exclusive pre-call setup; both `&mut` references end before `jit_gen_call*`.
        let ctx = unsafe { &mut *ctx_ptr };
        // SAFETY: Exclusive pre-call setup; disjoint from `ctx_ptr`.
        let arena = unsafe { &mut *arena_ptr };
        let (tbc_base, temp_base) = reset_call_scratch(ctx, arena);

        let dispatch = if args.len() <= INLINE_CALL_REG_ARGS {
            let mut reg = [DYN_NIL; INLINE_CALL_REG_ARGS];
            for (dst, arg) in reg.iter_mut().zip(args) {
                *dst = marshal_ret_into_arena(arg, arena, 0)
                    .map_err(|msg| JitMutatorError::RuntimeError(msg.to_string()))?;
            }
            ctx.sync_arena_descriptors(arena);
            CallDispatchMode::Reg(reg)
        } else {
            arena.call_args.reserve(args.len());
            for arg in args {
                let v = marshal_ret_into_arena(arg, arena, 0)
                    .map_err(|msg| JitMutatorError::RuntimeError(msg.to_string()))?;
                arena.call_args.push(v);
            }
            ctx.sync_arena_descriptors(arena);
            CallDispatchMode::Stack
        };
        (dispatch, tbc_base, temp_base)
    };
    let meta = CallFrameMeta {
        callee,
        nargs: args.len() as u64,
        saved_tbc_len,
        saved_temp_roots,
        max_fuel,
    };
    // SAFETY: Caller guarantees exclusive validity of `ctx_ptr` and `arena_ptr`.
    unsafe { dispatch_and_finalize_raw(ctx_ptr, arena_ptr, mode, meta) }
}

/// Invoke `callee` with unboxed `i64` scalar arguments using raw `ctx_ptr` and `arena_ptr` without
/// allocating `LuaValue` or `Vec` buffers (`args.len() <= 3` stays entirely in registers).
///
/// # Safety
/// Same requirements as [`invoke_arena_callable_raw`].
#[inline]
unsafe fn invoke_arena_i64_raw(
    ctx_ptr: *mut JitMutatorContext,
    arena_ptr: *mut GeneralHostArena,
    callee: u64,
    args: &[i64],
    max_fuel: u32,
) -> Result<u64, LuaError> {
    let (mode, saved_tbc_len, saved_temp_roots) = {
        // SAFETY: Exclusive pre-call setup; both `&mut` references end before `jit_gen_call*`.
        let ctx = unsafe { &mut *ctx_ptr };
        // SAFETY: Exclusive pre-call setup; disjoint from `ctx_ptr`.
        let arena = unsafe { &mut *arena_ptr };
        let (tbc_base, temp_base) = reset_call_scratch(ctx, arena);

        let dispatch = if args.len() <= INLINE_CALL_REG_ARGS {
            let mut reg = [DYN_NIL; INLINE_CALL_REG_ARGS];
            for (dst, &arg) in reg.iter_mut().zip(args) {
                *dst = arena.alloc_int_arg(arg);
                if arena.oom_raised {
                    arena.oom_raised = false;
                    return Err(JitMutatorError::RuntimeError(String::from("not enough memory")));
                }
            }
            ctx.sync_arena_descriptors(arena);
            CallDispatchMode::Reg(reg)
        } else {
            arena.call_args.reserve(args.len());
            for &arg in args {
                let v = arena.alloc_int_arg(arg);
                if arena.oom_raised {
                    arena.oom_raised = false;
                    return Err(JitMutatorError::RuntimeError(String::from("not enough memory")));
                }
                arena.call_args.push(v);
            }
            ctx.sync_arena_descriptors(arena);
            CallDispatchMode::Stack
        };
        (dispatch, tbc_base, temp_base)
    };
    let meta = CallFrameMeta {
        callee,
        nargs: args.len() as u64,
        saved_tbc_len,
        saved_temp_roots,
        max_fuel,
    };
    // SAFETY: Caller guarantees exclusive validity of `ctx_ptr` and `arena_ptr`.
    unsafe { dispatch_and_finalize_raw(ctx_ptr, arena_ptr, mode, meta) }
}

#[inline]
pub(super) fn check_ctx_error(
    ctx: &JitMutatorContext,
    arena: &mut GeneralHostArena,
    max_fuel: u32,
) -> Result<(), LuaError> {
    match ctx.status {
        0 | 1 => Ok(()),
        JIT_STATUS_TIMEOUT => Err(JitMutatorError::Timeout { max_fuel }),
        JIT_STATUS_RUNTIME_ERROR => {
            let msg = if arena.dynamic_error.is_empty() {
                if arena.oom_raised {
                    String::from("not enough memory")
                } else {
                    String::from("Lua runtime error")
                }
            } else {
                core::mem::take(&mut arena.dynamic_error)
            };
            Err(JitMutatorError::RuntimeError(msg))
        }
        other => Err(JitMutatorError::RuntimeError(format!("unexpected VM status {other}"))),
    }
}

#[inline]
pub(super) fn extract_call_returns_as<R: FromLuaMulti>(
    ctx: &JitMutatorContext,
    arena: &GeneralHostArena,
    first: u64,
) -> Result<R, LuaError> {
    if ctx.multi_rets_dirty == crate::jit::mutator_jit::general::MULTI_RET_ZERO {
        return R::from_lua_multi(&[]);
    }
    let extra_len = if ctx.multi_rets_dirty == crate::jit::mutator_jit::general::MULTI_RET_MANY {
        arena.multi_rets.len().min(MAX_HOST_MULTI_RETURNS)
    } else {
        0
    };
    if extra_len == 0 {
        let single = [LuaValue::try_from_arena_val(arena, first, 0)?];
        return R::from_lua_multi(&single);
    }
    let total = 1 + extra_len;
    if total <= INLINE_CALL_RET_CAP {
        let mut stack_buf = [const { LuaValue::Nil }; INLINE_CALL_RET_CAP];
        stack_buf[0] = LuaValue::try_from_arena_val(arena, first, 0)?;
        for (dst, &raw) in stack_buf[1..total].iter_mut().zip(&arena.multi_rets[..extra_len]) {
            *dst = LuaValue::try_from_arena_val(arena, raw, 0)?;
        }
        return R::from_lua_multi(&stack_buf[..total]);
    }
    let mut out = Vec::with_capacity(total);
    out.push(LuaValue::try_from_arena_val(arena, first, 0)?);
    for &raw in &arena.multi_rets[..extra_len] {
        out.push(LuaValue::try_from_arena_val(arena, raw, 0)?);
    }
    R::from_lua_multi(&out)
}
