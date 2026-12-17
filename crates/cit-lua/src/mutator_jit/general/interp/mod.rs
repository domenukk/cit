//! Portable ISO Lua 5.4 IR interpreter fallback over [`GeneralIrProgram`] / [`GeneralFuncIr`].
//!
//! Used automatically on WebAssembly targets when no dynamic [`cit::wasm::WasmHostCompiler`] is
//! installed (such as unmodified `wasm32-wasip1` CLIs or strict CSP browsers without
//! `'wasm-unsafe-eval'`), and available on native targets as an independent differential oracle
//! against Tier-A / Tier-B Cranelift codegen.
//!
//! Reuses the exact same `jit_gen_*` runtime helpers, 64-bit tagged `DynVal` representation,
//! `GeneralHostArena`, fuel accounting, host callbacks, and `JitMutatorContext` ABI as the native
//! and WebAssembly JIT backends.

mod expr;

use self::expr::{eval_expr, push_call_args};
use super::metatables::{
    jit_gen_alloc_local_upval, jit_gen_close_var, jit_gen_iter_init, jit_gen_iter_next,
    jit_gen_iter_release, jit_gen_unwind_upval_trail,
};
use super::runtime::{
    ctx_and_arena, dispatch_pending_tail_call, jit_gen_box_int, jit_gen_buf_set_byte,
    jit_gen_forprep, jit_gen_get_arg, jit_gen_get_multi_ret, jit_gen_prepare_tail_call,
    jit_gen_prepare_tail_call_reg, jit_gen_prepend_multi_ret, jit_gen_push_multi_ret,
    jit_gen_set_buf, jit_gen_table_set, jit_gen_upval_set,
};
use super::{
    encode_f64, is_truthy, GeneralAssignTarget, GeneralExpr, GeneralForInKind, GeneralFuncIr,
    GeneralIrProgram, GeneralStmt, DYN_NIL,
};
use crate::jit::mutator_jit::state_store::jit_gen_finish_preamble_init;
use crate::jit::mutator_jit::{
    JitMutatorContext, JIT_STATUS_MUTATED, JIT_STATUS_SKIPPED, JIT_STATUS_TIMEOUT,
};

/// High tag bit in `arena.sub_func_ptrs[pid]` identifying an interpreted [`GeneralFuncIr`] entry
/// inside `arena.interp_sub_funcs` rather than a native or Wasm function pointer.
pub(crate) const INTERP_SUBFUNC_BIT: usize = 1usize << (usize::BITS - 1);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Flow {
    Next,
    Break,
    Goto(u32),
    Return(u64),
    Abort,
}

pub(super) struct InterpFrame {
    vars: Box<[core::cell::UnsafeCell<u64>]>,
    pub(super) num_params: u32,
    is_main: bool,
    linedefined: u32,
}

impl InterpFrame {
    fn new(num_vars: u32, num_params: u32, is_main: bool, linedefined: u32) -> Self {
        let mut v = Vec::with_capacity(num_vars as usize);
        for _ in 0..(num_vars as usize) {
            v.push(core::cell::UnsafeCell::new(DYN_NIL));
        }
        Self { vars: v.into_boxed_slice(), num_params, is_main, linedefined }
    }

    #[inline]
    pub(super) fn get_var(&self, idx: usize) -> u64 {
        self.vars.get(idx).map_or(DYN_NIL, |cell| {
            // SAFETY: Single-threaded VM execution; `UnsafeCell` permits aliased updates from
            // `debug.setlocal` through `GcShadowFrame::slots_ptr` without `&mut [u64]` UB.
            unsafe { *cell.get() }
        })
    }

    #[inline]
    pub(super) fn set_var(&self, idx: usize, val: u64) {
        if let Some(cell) = self.vars.get(idx) {
            // SAFETY: Single-threaded VM execution; interior mutability via `UnsafeCell`.
            unsafe {
                *cell.get() = val;
            }
        }
    }

    #[inline]
    fn slots_raw_ptr(&self) -> *mut u64 {
        self.vars.as_ptr().cast::<u64>().cast_mut()
    }
}

/// RAII guard pushing an interpreted frame's `vars` slice onto `ctx.gc_frame_head` so
/// mid-execution `collectgarbage()` accurately roots every local variable in this frame.
///
/// Allocates `GcShadowFrame` via `Box::into_raw` so no move retag can invalidate
/// `ctx.gc_frame_head` and `debug.setlocal` can update `flags` without `*const -> &mut` UB.
struct InterpGcRootGuard {
    ctx_ptr: *mut JitMutatorContext,
    prev: *const super::GcShadowFrame,
    frame_ptr: *mut super::GcShadowFrame,
}

impl InterpGcRootGuard {
    fn push(ctx_ptr: *mut JitMutatorContext, frame: &InterpFrame, proto_id: u32) -> Option<Self> {
        if frame.vars.is_empty() {
            return None;
        }
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for the active frame.
        let ctx = unsafe { ctx_ptr.as_mut()? };
        let prev = ctx.gc_frame_head;
        let frame_ptr = Box::into_raw(Box::new(super::GcShadowFrame {
            prev,
            count: frame.vars.len(),
            slots_ptr: frame.slots_raw_ptr(),
            proto_id,
            flags: super::vm_meta::GC_SHADOW_FLAG_DENSE,
        }));
        ctx.gc_frame_head = frame_ptr.cast_const();
        Some(Self { ctx_ptr, prev, frame_ptr })
    }
}

impl Drop for InterpGcRootGuard {
    fn drop(&mut self) {
        // SAFETY: `ctx_ptr` remains valid while unwinding this interpreted frame.
        if let Some(ctx) = unsafe { self.ctx_ptr.as_mut() } {
            ctx.gc_frame_head = self.prev;
        }
        // SAFETY: `self.frame_ptr` was allocated by `Box::into_raw` in `push` and unlinked above.
        unsafe {
            drop(Box::from_raw(self.frame_ptr));
        }
    }
}

/// Execute `ir.main_func` through the portable IR interpreter, returning the `JIT_STATUS_*` word.
pub(crate) fn eval_interpreted_main(ctx_ptr: *mut JitMutatorContext, ir: &GeneralIrProgram) -> u64 {
    let frame = InterpFrame::new(
        ir.main_func.num_vars,
        ir.main_func.num_params,
        true,
        ir.main_func.linedefined,
    );
    let _gc_root_guard =
        InterpGcRootGuard::push(ctx_ptr, &frame, super::vm_meta::FRAME_TAG_MAIN_CHUNK);
    let flow = eval_stmt_block(ctx_ptr, &frame, &ir.main_func.stmts);
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this invocation.
    let Some(ctx) = (unsafe { ctx_ptr.as_ref() }) else {
        return JIT_STATUS_SKIPPED;
    };
    if ctx.status != 0 {
        return ctx.status;
    }
    match flow {
        Flow::Return(status) => status,
        Flow::Abort => ctx.status,
        _ => {
            if ctx.mutated != 0 {
                JIT_STATUS_MUTATED
            } else {
                JIT_STATUS_SKIPPED
            }
        }
    }
}

/// Execute a standalone Lua chunk body (`is_main: false`, returning Lua `DynVal` + `multi_rets`)
/// directly via the portable IR interpreter without allocating a `code_store` or `sub_func_ptrs` slot.
pub(crate) fn eval_interpreted_chunk_body(
    ctx_ptr: *mut JitMutatorContext,
    func: &GeneralFuncIr,
) -> u64 {
    let (trail_mark, prev_line, pushed_chunk) = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this call.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        ctx.fuel -= 1;
        if ctx.fuel <= 0 {
            ctx.fuel = 0;
            ctx.status = JIT_STATUS_TIMEOUT;
            return DYN_NIL;
        }
        let (sl, pc) = super::runtime::push_c_frame(ctx, arena, super::FRAME_TAG_MAIN_CHUNK);
        (arena.upval_trail.len() as u64, sl, pc)
    };
    let out =
        eval_func_ir_body_with_pid(ctx_ptr, func, super::FRAME_TAG_MAIN_CHUNK, [DYN_NIL; 3], 0, 0);
    jit_gen_unwind_upval_trail(ctx_ptr, trail_mark);
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this call.
    let pending_tc = unsafe { ctx_and_arena(ctx_ptr) }.is_some_and(|(ctx, _, arena)| {
        super::runtime::pop_c_frame(ctx, arena, prev_line, pushed_chunk);
        ctx.tail_call_pending != 0 && ctx.status == 0
    });
    if pending_tc {
        return dispatch_pending_tail_call(ctx_ptr);
    }
    out
}

/// Execute interpreted sub-function `interp_idx` stored in `arena.interp_sub_funcs`.
#[inline(always)]
pub(crate) fn eval_interpreted_subfunc(
    ctx_ptr: *mut JitMutatorContext,
    interp_idx: usize,
    a0: u64,
    a1: u64,
    a2: u64,
    args_base: u64,
    nargs: u64,
) -> u64 {
    let (func_arc, trail_mark, proto_id) = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this call.
        let Some((_, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        if let Some(cnt) = arena.interp_call_counts.get_mut(interp_idx) {
            *cnt = cnt.saturating_add(1);
            if arena.jit_threshold > 0 && *cnt == arena.jit_threshold {
                if let Some(&pid) = arena.interp_proto_ids.get(interp_idx) {
                    if pid != u32::MAX {
                        arena.hot_interp_protos.push(pid);
                    }
                }
            }
        }
        let pid = arena.interp_proto_ids.get(interp_idx).copied().unwrap_or(u32::MAX);
        let use_debug_ir =
            super::runtime_builtins::debug_hooks::active_hook_mask(arena) != 0 && pid != u32::MAX;
        let f = if use_debug_ir {
            arena
                .proto_debug_info
                .get(pid as usize)
                .and_then(|d| d.func_ir.clone())
                .or_else(|| arena.interp_sub_funcs.get(interp_idx).cloned())
        } else {
            arena.interp_sub_funcs.get(interp_idx).cloned()
        };
        let Some(f) = f else {
            return DYN_NIL;
        };
        (f, arena.upval_trail.len() as u64, pid)
    };
    let out =
        eval_func_ir_body_with_pid(ctx_ptr, &func_arc, proto_id, [a0, a1, a2], args_base, nargs);
    jit_gen_unwind_upval_trail(ctx_ptr, trail_mark);
    out
}

pub(crate) fn eval_func_ir_body(
    ctx_ptr: *mut JitMutatorContext,
    func: &GeneralFuncIr,
    reg_args: [u64; 3],
    args_base: u64,
    nargs: u64,
) -> u64 {
    let pid = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        unsafe { ctx_and_arena(ctx_ptr) }
            .and_then(|(ctx, _, arena)| {
                let d = (ctx.call_depth as usize).checked_sub(1)?;
                let (tag, _) = super::vm_meta::unpack_frame_entry(*arena.frame_trace.get(d)?);
                Some(if tag == super::FRAME_TAG_MAIN_CHUNK {
                    tag
                } else {
                    tag & !super::vm_meta::FRAME_TAG_LUA_FLAGS_MASK
                })
            })
            .unwrap_or(u32::MAX)
    };
    eval_func_ir_body_with_pid(ctx_ptr, func, pid, reg_args, args_base, nargs)
}

#[inline(never)]
fn setup_interp_frame(
    ctx_ptr: *mut JitMutatorContext,
    func: &GeneralFuncIr,
    proto_id: u32,
    reg_args: [u64; 3],
    args_base: u64,
    nargs: u64,
) -> (InterpFrame, Option<InterpGcRootGuard>) {
    let frame = InterpFrame::new(func.num_vars, func.num_params, false, func.linedefined);
    let guard = InterpGcRootGuard::push(ctx_ptr, &frame, proto_id);
    for &uv in &func.local_upvals {
        jit_gen_alloc_local_upval(ctx_ptr, u64::from(uv));
    }
    for (i, &pv) in func.param_vars.iter().enumerate() {
        let val = if (i as u64) >= nargs {
            DYN_NIL
        } else if i < 3 {
            reg_args[i]
        } else {
            jit_gen_get_arg(ctx_ptr, args_base, nargs, i as u64)
        };
        frame.set_var(pv as usize, val);
    }
    for &(param_var, uv) in &func.param_upvals {
        if !func.local_upvals.contains(&uv) {
            jit_gen_alloc_local_upval(ctx_ptr, u64::from(uv));
        }
        let val = frame.get_var(param_var as usize);
        jit_gen_upval_set(ctx_ptr, u64::from(uv), val);
    }
    (frame, guard)
}

#[inline(never)]
fn maybe_fire_interp_exit_return_hook(
    ctx_ptr: *mut JitMutatorContext,
    proto_id: u32,
    res: u64,
    num_vars: u32,
) {
    // SAFETY: `ctx_ptr` remains valid at frame exit.
    let fire_ret = unsafe {
        ctx_ptr.as_ref().is_some_and(|c| {
            c.status == 0
                && c.tail_call_pending == 0
                && (c.hook_mask & super::runtime_builtins::debug_hooks::HOOK_MASK_RET) != 0
        })
    };
    if fire_ret && proto_id != super::FRAME_TAG_MAIN_CHUNK {
        super::runtime_builtins::debug_hooks::fire_return_hook(
            ctx_ptr,
            res,
            num_vars.saturating_add(1),
        );
    }
}

pub(crate) fn eval_func_ir_body_with_pid(
    ctx_ptr: *mut JitMutatorContext,
    func: &GeneralFuncIr,
    proto_id: u32,
    reg_args: [u64; 3],
    args_base: u64,
    nargs: u64,
) -> u64 {
    let (frame, _gc_root_guard) =
        setup_interp_frame(ctx_ptr, func, proto_id, reg_args, args_base, nargs);
    // Fire `"return"` hook while `_gc_root_guard` & `frame.vars` are STILL live (`db.lua:491`).
    let res = match eval_stmt_block(ctx_ptr, &frame, &func.stmts) {
        Flow::Return(v) => v,
        _ => {
            set_zero_rets_flag(ctx_ptr);
            DYN_NIL
        }
    };
    maybe_fire_interp_exit_return_hook(ctx_ptr, proto_id, res, func.num_vars);
    res
}

#[inline]
pub(super) fn ctx_aborted(ctx_ptr: *mut JitMutatorContext) -> bool {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    unsafe { ctx_ptr.as_ref().is_none_or(|c| c.status != 0) }
}

#[inline]
fn consume_loop_fuel(ctx_ptr: *mut JitMutatorContext) -> bool {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some(ctx) = (unsafe { ctx_ptr.as_mut() }) else {
        return false;
    };
    ctx.fuel -= 1;
    if ctx.fuel <= 0 {
        ctx.fuel = 0;
        ctx.status = JIT_STATUS_TIMEOUT;
        return false;
    }
    if (ctx.hook_mask & super::runtime_builtins::debug_hooks::HOOK_MASK_COUNT) != 0 {
        super::runtime_builtins::debug_hooks::jit_gen_tick_count_hook(ctx_ptr);
        // SAFETY: `ctx_ptr` remains valid after count hook.
        if unsafe { ctx_ptr.as_ref().is_none_or(|c| c.status != 0) } {
            return false;
        }
    }
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some(ctx) = (unsafe { ctx_ptr.as_mut() }) else {
        return false;
    };
    if (ctx.fuel & 0xFFF) == 0 && ctx.status == 0 {
        super::runtime_builtins::debug_gc::jit_gen_gc_safepoint(ctx_ptr);
        // SAFETY: `ctx_ptr` remains valid after `jit_gen_gc_safepoint`.
        return unsafe { ctx_ptr.as_ref().is_some_and(|c| c.status == 0) };
    }
    ctx.status == 0
}

fn find_label_pos(stmts: &[GeneralStmt], target: u32) -> Option<usize> {
    stmts.iter().position(|s| matches!(s, GeneralStmt::Label(id) if *id == target))
}

fn eval_stmt_block(
    ctx_ptr: *mut JitMutatorContext,
    frame: &InterpFrame,
    stmts: &[GeneralStmt],
) -> Flow {
    let mut pc = 0usize;
    while pc < stmts.len() {
        let s = &stmts[pc];
        if !s.is_meta() {
            // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
            if unsafe {
                ctx_ptr.as_ref().is_some_and(|c| {
                    (c.hook_mask & super::runtime_builtins::debug_hooks::HOOK_MASK_COUNT) != 0
                })
            } {
                super::runtime_builtins::debug_hooks::jit_gen_tick_count_hook(ctx_ptr);
                if ctx_aborted(ctx_ptr) {
                    return Flow::Abort;
                }
            }
        }
        let flow = eval_stmt(ctx_ptr, frame, s);
        match flow {
            Flow::Next => {
                if ctx_aborted(ctx_ptr) {
                    return Flow::Abort;
                }
                pc += 1;
            }
            Flow::Goto(lbl) => {
                if let Some(target_pc) = find_label_pos(stmts, lbl) {
                    if target_pc <= pc && !consume_loop_fuel(ctx_ptr) {
                        return Flow::Abort;
                    }
                    pc = target_pc + 1;
                } else {
                    return Flow::Goto(lbl);
                }
            }
            other => return other,
        }
    }
    Flow::Next
}

#[inline(always)]
fn eval_stmt(ctx_ptr: *mut JitMutatorContext, frame: &InterpFrame, stmt: &GeneralStmt) -> Flow {
    match stmt {
        GeneralStmt::AssignVar { var, expr } => {
            let v = eval_expr(ctx_ptr, frame, expr);
            if ctx_aborted(ctx_ptr) {
                return Flow::Abort;
            }
            frame.set_var(*var as usize, v);
            Flow::Next
        }
        GeneralStmt::AssignUpval { upval, expr } => {
            let v = eval_expr(ctx_ptr, frame, expr);
            if ctx_aborted(ctx_ptr) {
                return Flow::Abort;
            }
            jit_gen_upval_set(ctx_ptr, u64::from(*upval), v);
            Flow::Next
        }
        GeneralStmt::AssignBuf { expr } => {
            let v = eval_expr(ctx_ptr, frame, expr);
            if ctx_aborted(ctx_ptr) {
                return Flow::Abort;
            }
            jit_gen_set_buf(ctx_ptr, v);
            Flow::Next
        }
        GeneralStmt::TableSet { table, key, val } => {
            eval_table_set_stmt(ctx_ptr, frame, table, key, val)
        }
        GeneralStmt::MultiAssignCall { call, targets } => {
            eval_multi_assign_stmt(ctx_ptr, frame, call, targets)
        }
        GeneralStmt::ExprStmt(expr) => {
            let _ = eval_expr(ctx_ptr, frame, expr);
            Flow::Next
        }
        GeneralStmt::If { cond, then_body, else_body } => {
            let c = eval_expr(ctx_ptr, frame, cond);
            if ctx_aborted(ctx_ptr) {
                return Flow::Abort;
            }
            let branch = if is_truthy(c) { then_body } else { else_body };
            eval_stmt_block(ctx_ptr, frame, branch)
        }
        GeneralStmt::While { cond, body } => eval_while_stmt(ctx_ptr, frame, cond, body),
        GeneralStmt::RepeatUntil { body, cond } => eval_repeat_stmt(ctx_ptr, frame, body, cond),
        GeneralStmt::ForRange { loop_var, start, end, step, body } => {
            eval_for_range_stmt(ctx_ptr, frame, *loop_var, (start, end, step), body)
        }
        GeneralStmt::ForIn { key_var, val_vars, closer_var, iter_kind, iter_arg, body } => {
            eval_for_in_stmt(
                ctx_ptr,
                frame,
                (*key_var, val_vars, *closer_var),
                *iter_kind,
                iter_arg,
                body,
            )
        }
        GeneralStmt::AllocUpvalCell(uv) => {
            jit_gen_alloc_local_upval(ctx_ptr, u64::from(*uv));
            Flow::Next
        }
        GeneralStmt::CloseVar(var) => {
            let v = frame.get_var(*var as usize);
            frame.set_var(*var as usize, DYN_NIL);
            jit_gen_close_var(ctx_ptr, v, DYN_NIL);
            Flow::Next
        }
        GeneralStmt::ClearVar(var) => {
            frame.set_var(*var as usize, DYN_NIL);
            Flow::Next
        }
        GeneralStmt::SetLine(line) => {
            handle_interp_set_line(ctx_ptr, *line, frame.linedefined);
            Flow::Next
        }
        GeneralStmt::SetDiag(hint) => {
            // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
            if let Some(ctx) = unsafe { ctx_ptr.as_mut() } {
                ctx.diag_hint = *hint;
            }
            Flow::Next
        }
        GeneralStmt::Break => Flow::Break,
        GeneralStmt::Goto(lbl) => Flow::Goto(*lbl),
        GeneralStmt::Label(_) => Flow::Next,
        GeneralStmt::Return(exprs) => eval_return_stmt(ctx_ptr, frame, exprs),
        GeneralStmt::TailCall { callee, args } => eval_tail_call_stmt(ctx_ptr, frame, callee, args),
        GeneralStmt::IfPreambleNotHydrated(body) => eval_if_preamble_stmt(ctx_ptr, frame, body),
    }
}

#[inline(never)]
fn handle_interp_set_line(ctx_ptr: *mut JitMutatorContext, line: u32, _linedefined: u32) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let fire_line = if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
        let prev = ctx.current_line;
        ctx.current_line = line;
        prev != line
            && line > 0
            && (super::runtime_builtins::debug_hooks::active_hook_mask(arena)
                & super::runtime_builtins::debug_hooks::HOOK_MASK_LINE)
                != 0
    } else {
        false
    };
    if fire_line {
        super::runtime_builtins::debug_hooks::fire_debug_hook(
            ctx_ptr,
            super::runtime_builtins::debug_hooks::HOOK_MASK_LINE,
            b"line",
            Some(line),
        );
    }
}

#[inline(never)]
fn eval_if_preamble_stmt(
    ctx_ptr: *mut JitMutatorContext,
    frame: &InterpFrame,
    body: &[GeneralStmt],
) -> Flow {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let hydrated = unsafe { ctx_ptr.as_ref().is_some_and(|c| c.preamble_hydrated != 0) };
    if hydrated {
        return Flow::Next;
    }
    let flow = eval_stmt_block(ctx_ptr, frame, body);
    if matches!(flow, Flow::Next) && !ctx_aborted(ctx_ptr) {
        jit_gen_finish_preamble_init(ctx_ptr);
    }
    flow
}

#[inline(never)]
fn eval_multi_assign_stmt(
    ctx_ptr: *mut JitMutatorContext,
    frame: &InterpFrame,
    call: &GeneralExpr,
    targets: &[GeneralAssignTarget],
) -> Flow {
    let first = eval_expr(ctx_ptr, frame, call);
    if ctx_aborted(ctx_ptr) {
        return Flow::Abort;
    }
    let mut roots = expr::TempRootScope::new(ctx_ptr);
    let mut vals = Vec::with_capacity(targets.len());
    for idx in 0..targets.len() {
        let v = if idx == 0 { first } else { jit_gen_get_multi_ret(ctx_ptr, (idx - 1) as u64) };
        roots.root(v);
        vals.push(v);
    }
    for (target, val) in targets.iter().zip(vals) {
        assign_target(ctx_ptr, frame, target, val);
        if ctx_aborted(ctx_ptr) {
            return Flow::Abort;
        }
    }
    Flow::Next
}

fn assign_target(
    ctx_ptr: *mut JitMutatorContext,
    frame: &InterpFrame,
    target: &GeneralAssignTarget,
    val: u64,
) {
    match target {
        GeneralAssignTarget::Var(v) => {
            frame.set_var(*v as usize, val);
        }
        GeneralAssignTarget::Upval(u) => jit_gen_upval_set(ctx_ptr, u64::from(*u), val),
        GeneralAssignTarget::Buf => jit_gen_set_buf(ctx_ptr, val),
        GeneralAssignTarget::TableField { table_var, key_var } => {
            let t = frame.get_var(*table_var as usize);
            let k = frame.get_var(*key_var as usize);
            jit_gen_table_set(ctx_ptr, t, k, val);
        }
        GeneralAssignTarget::Discard => {}
    }
}

#[inline(never)]
fn eval_table_set_stmt(
    ctx_ptr: *mut JitMutatorContext,
    frame: &InterpFrame,
    table: &GeneralExpr,
    key: &GeneralExpr,
    val: &GeneralExpr,
) -> Flow {
    if matches!(table, GeneralExpr::GetBuf) {
        let k = eval_expr(ctx_ptr, frame, key);
        if ctx_aborted(ctx_ptr) {
            return Flow::Abort;
        }
        let v = eval_expr(ctx_ptr, frame, val);
        if ctx_aborted(ctx_ptr) {
            return Flow::Abort;
        }
        jit_gen_buf_set_byte(ctx_ptr, k, v);
        return Flow::Next;
    }
    let mut roots = expr::TempRootScope::new(ctx_ptr);
    let t = eval_expr(ctx_ptr, frame, table);
    if ctx_aborted(ctx_ptr) {
        return Flow::Abort;
    }
    roots.root(t);
    let k = eval_expr(ctx_ptr, frame, key);
    if ctx_aborted(ctx_ptr) {
        return Flow::Abort;
    }
    roots.root(k);
    let v = eval_expr(ctx_ptr, frame, val);
    if ctx_aborted(ctx_ptr) {
        return Flow::Abort;
    }
    jit_gen_table_set(ctx_ptr, t, k, v);
    Flow::Next
}

#[inline]
fn current_ctx_line(ctx_ptr: *mut JitMutatorContext) -> u32 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    unsafe { ctx_ptr.as_ref().map_or(0, |c| c.current_line) }
}

#[inline]
fn fire_interp_loop_backedge(ctx_ptr: *mut JitMutatorContext, line: u32) {
    if line == 0 {
        return;
    }
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let fire = if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
        ctx.current_line = line;
        (super::runtime_builtins::debug_hooks::active_hook_mask(arena)
            & super::runtime_builtins::debug_hooks::HOOK_MASK_LINE)
            != 0
    } else {
        false
    };
    if fire {
        super::runtime_builtins::debug_hooks::fire_debug_hook(
            ctx_ptr,
            super::runtime_builtins::debug_hooks::HOOK_MASK_LINE,
            b"line",
            Some(line),
        );
    }
}

#[inline(never)]
fn eval_while_stmt(
    ctx_ptr: *mut JitMutatorContext,
    frame: &InterpFrame,
    cond: &GeneralExpr,
    body: &[GeneralStmt],
) -> Flow {
    let header_line = current_ctx_line(ctx_ptr);
    let mut first_iter = true;
    loop {
        if !first_iter {
            fire_interp_loop_backedge(ctx_ptr, header_line);
            if ctx_aborted(ctx_ptr) {
                return Flow::Abort;
            }
        }
        first_iter = false;
        if !consume_loop_fuel(ctx_ptr) {
            return Flow::Abort;
        }
        let c = eval_expr(ctx_ptr, frame, cond);
        if ctx_aborted(ctx_ptr) {
            return Flow::Abort;
        }
        if !is_truthy(c) {
            return Flow::Next;
        }
        match eval_stmt_block(ctx_ptr, frame, body) {
            Flow::Next => {}
            Flow::Break => return Flow::Next,
            other => return other,
        }
    }
}

#[inline(never)]
fn eval_repeat_stmt(
    ctx_ptr: *mut JitMutatorContext,
    frame: &InterpFrame,
    body: &[GeneralStmt],
    cond: &GeneralExpr,
) -> Flow {
    let body_has_line = body.iter().any(|s| matches!(s, GeneralStmt::SetLine(l) if *l > 0));
    let mut first_iter = true;
    loop {
        if !first_iter && !body_has_line {
            let cur = current_ctx_line(ctx_ptr);
            fire_interp_loop_backedge(ctx_ptr, cur);
            if ctx_aborted(ctx_ptr) {
                return Flow::Abort;
            }
        }
        first_iter = false;
        if !consume_loop_fuel(ctx_ptr) {
            return Flow::Abort;
        }
        match eval_stmt_block(ctx_ptr, frame, body) {
            Flow::Next => {}
            Flow::Break => return Flow::Next,
            other => return other,
        }
        let c = eval_expr(ctx_ptr, frame, cond);
        if ctx_aborted(ctx_ptr) {
            return Flow::Abort;
        }
        if is_truthy(c) {
            return Flow::Next;
        }
    }
}

#[inline(never)]
fn eval_for_range_stmt(
    ctx_ptr: *mut JitMutatorContext,
    frame: &InterpFrame,
    loop_var: u32,
    bounds: (&GeneralExpr, &GeneralExpr, &GeneralExpr),
    body: &[GeneralStmt],
) -> Flow {
    let header_line = current_ctx_line(ctx_ptr);
    let mut roots = expr::TempRootScope::new(ctx_ptr);
    let s = eval_expr(ctx_ptr, frame, bounds.0);
    if ctx_aborted(ctx_ptr) {
        return Flow::Abort;
    }
    roots.root(s);
    let e = eval_expr(ctx_ptr, frame, bounds.1);
    if ctx_aborted(ctx_ptr) {
        return Flow::Abort;
    }
    roots.root(e);
    let st = eval_expr(ctx_ptr, frame, bounds.2);
    if ctx_aborted(ctx_ptr) {
        return Flow::Abort;
    }
    let mut state = [0u64; 3];
    let mode = jit_gen_forprep(ctx_ptr, s, e, st, state.as_mut_ptr());
    drop(roots);
    if ctx_aborted(ctx_ptr) {
        return Flow::Abort;
    }
    if mode == 1 {
        let mut cur = state[0] as i64;
        let step_i = state[1] as i64;
        let mut rem = state[2];
        loop {
            if !consume_loop_fuel(ctx_ptr) {
                return Flow::Abort;
            }
            let boxed = jit_gen_box_int(ctx_ptr, cur);
            if ctx_aborted(ctx_ptr) {
                return Flow::Abort;
            }
            frame.set_var(loop_var as usize, boxed);
            match eval_stmt_block(ctx_ptr, frame, body) {
                Flow::Next => {}
                Flow::Break => return Flow::Next,
                other => return other,
            }
            if rem == 0 {
                if current_ctx_line(ctx_ptr) != header_line {
                    handle_interp_set_line(ctx_ptr, header_line, frame.linedefined);
                }
                return Flow::Next;
            }
            fire_interp_loop_backedge(ctx_ptr, header_line);
            if ctx_aborted(ctx_ptr) {
                return Flow::Abort;
            }
            rem -= 1;
            cur = cur.wrapping_add(step_i);
        }
    } else if mode == 2 {
        let mut cur = f64::from_bits(state[0]);
        let limit = f64::from_bits(state[1]);
        let step_f = f64::from_bits(state[2]);
        while (step_f > 0.0 && cur <= limit) || (step_f <= 0.0 && cur >= limit) {
            if !consume_loop_fuel(ctx_ptr) {
                return Flow::Abort;
            }
            let boxed = encode_f64(cur);
            frame.set_var(loop_var as usize, boxed);
            match eval_stmt_block(ctx_ptr, frame, body) {
                Flow::Next => {}
                Flow::Break => return Flow::Next,
                other => return other,
            }
            cur += step_f;
            if (step_f > 0.0 && cur <= limit) || (step_f <= 0.0 && cur >= limit) {
                fire_interp_loop_backedge(ctx_ptr, header_line);
                if ctx_aborted(ctx_ptr) {
                    return Flow::Abort;
                }
            } else if current_ctx_line(ctx_ptr) != header_line {
                handle_interp_set_line(ctx_ptr, header_line, frame.linedefined);
            }
        }
    }
    Flow::Next
}

#[inline(never)]
fn eval_for_in_stmt(
    ctx_ptr: *mut JitMutatorContext,
    frame: &InterpFrame,
    vars: (u32, &[u32], Option<u32>),
    iter_kind: GeneralForInKind,
    iter_arg: &GeneralExpr,
    body: &[GeneralStmt],
) -> Flow {
    let header_line = current_ctx_line(ctx_ptr);
    let (key_var, val_vars, closer_var) = vars;
    let arg_v = eval_expr(ctx_ptr, frame, iter_arg);
    if ctx_aborted(ctx_ptr) {
        return Flow::Abort;
    }
    let kind_u64 = match iter_kind {
        GeneralForInKind::Pairs => 0,
        GeneralForInKind::Ipairs => 1,
        GeneralForInKind::CustomCallable => 2,
    };
    let iter_id = jit_gen_iter_init(ctx_ptr, arg_v, kind_u64);
    if ctx_aborted(ctx_ptr) {
        return Flow::Abort;
    }
    if let Some(cv) = closer_var {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        let cl_v = unsafe { ctx_ptr.as_ref().map_or(DYN_NIL, |c| c.last_iter_closer) };
        frame.set_var(cv as usize, cl_v);
    }
    if iter_id == u64::MAX {
        return Flow::Next;
    }
    let body_has_other_line =
        body.iter().any(|s| matches!(s, GeneralStmt::SetLine(l) if *l > 0 && *l != header_line));
    let mut first_iter = true;
    let result = loop {
        if !first_iter && !body_has_other_line {
            fire_interp_loop_backedge(ctx_ptr, header_line);
            if ctx_aborted(ctx_ptr) {
                break Flow::Abort;
            }
        }
        first_iter = false;
        if !consume_loop_fuel(ctx_ptr) {
            break Flow::Abort;
        }
        let k = jit_gen_iter_next(ctx_ptr, iter_id);
        if ctx_aborted(ctx_ptr) {
            break Flow::Abort;
        }
        if k == DYN_NIL {
            break Flow::Next;
        }
        frame.set_var(key_var as usize, k);
        for (idx, &vv) in val_vars.iter().enumerate() {
            let v = jit_gen_get_multi_ret(ctx_ptr, idx as u64);
            frame.set_var(vv as usize, v);
        }
        match eval_stmt_block(ctx_ptr, frame, body) {
            Flow::Next => {}
            Flow::Break => break Flow::Next,
            other => break other,
        }
    };
    jit_gen_iter_release(ctx_ptr, iter_id);
    result
}

fn eval_return_stmt(
    ctx_ptr: *mut JitMutatorContext,
    frame: &InterpFrame,
    exprs: &[GeneralExpr],
) -> Flow {
    if frame.is_main {
        if let Some(first) = exprs.first() {
            let v = eval_expr(ctx_ptr, frame, first);
            if ctx_aborted(ctx_ptr) {
                return Flow::Abort;
            }
            jit_gen_set_buf(ctx_ptr, v);
        }
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        let status = unsafe {
            ctx_ptr.as_ref().map_or(JIT_STATUS_SKIPPED, |c| {
                if c.status != 0 {
                    c.status
                } else if c.mutated != 0 {
                    JIT_STATUS_MUTATED
                } else {
                    JIT_STATUS_SKIPPED
                }
            })
        };
        return Flow::Return(status);
    }
    let Some((first_e, tail)) = exprs.split_first() else {
        set_zero_rets_flag(ctx_ptr);
        return Flow::Return(DYN_NIL);
    };
    if tail.is_empty() {
        let v = eval_expr(ctx_ptr, frame, first_e);
        if !is_multi_val_expr(first_e) {
            clear_multi_rets_flag(ctx_ptr);
        }
        return Flow::Return(v);
    }
    eval_multi_return_stmt(ctx_ptr, frame, exprs)
}

#[inline(never)]
fn eval_multi_return_stmt(
    ctx_ptr: *mut JitMutatorContext,
    frame: &InterpFrame,
    exprs: &[GeneralExpr],
) -> Flow {
    let mut roots = expr::TempRootScope::new(ctx_ptr);
    let mut vals = Vec::with_capacity(exprs.len());
    for (idx, e) in exprs.iter().enumerate() {
        let v = eval_expr(ctx_ptr, frame, e);
        if ctx_aborted(ctx_ptr) {
            return Flow::Abort;
        }
        if idx + 1 < exprs.len() {
            roots.root(v);
        }
        vals.push(v);
    }
    drop(roots);
    let last_is_multi = exprs.last().is_some_and(is_multi_val_expr);
    if last_is_multi {
        // Tail expression already populated `multi_rets` for its 2nd+ returns; prepend intermediate values.
        for &v in vals[1..].iter().rev() {
            jit_gen_prepend_multi_ret(ctx_ptr, v);
        }
    } else {
        clear_multi_rets_flag(ctx_ptr);
        for (i, &v) in vals[1..].iter().enumerate() {
            jit_gen_push_multi_ret(ctx_ptr, u64::from(i == 0), v);
        }
    }
    Flow::Return(vals[0])
}

#[inline(never)]
fn eval_tail_call_stmt(
    ctx_ptr: *mut JitMutatorContext,
    frame: &InterpFrame,
    callee: &GeneralExpr,
    args: &[GeneralExpr],
) -> Flow {
    if frame.is_main {
        return eval_return_stmt(
            ctx_ptr,
            frame,
            &[GeneralExpr::Call { callee: Box::new(callee.clone()), args: args.to_vec() }],
        );
    }
    let mut roots = expr::TempRootScope::new(ctx_ptr);
    let c = eval_expr(ctx_ptr, frame, callee);
    if ctx_aborted(ctx_ptr) {
        return Flow::Abort;
    }
    if !args.is_empty() {
        roots.root(c);
    }
    let has_multi_tail = args.last().is_some_and(is_multi_val_expr);
    if args.len() <= 3 && !has_multi_tail {
        let mut r = [DYN_NIL; 3];
        for (i, a) in args.iter().enumerate() {
            r[i] = eval_expr(ctx_ptr, frame, a);
            if ctx_aborted(ctx_ptr) {
                return Flow::Abort;
            }
            if i + 1 < args.len() {
                roots.root(r[i]);
            }
        }
        drop(roots);
        jit_gen_prepare_tail_call_reg(ctx_ptr, c, args.len() as u64, r[0], r[1], r[2]);
    } else {
        let Some(nargs) = push_call_args(ctx_ptr, frame, args) else {
            return Flow::Abort;
        };
        drop(roots);
        jit_gen_prepare_tail_call(ctx_ptr, c, nargs);
    }
    Flow::Return(DYN_NIL)
}

#[inline]
pub(super) fn is_multi_val_expr(expr: &GeneralExpr) -> bool {
    matches!(
        expr,
        GeneralExpr::Call { .. } | GeneralExpr::BuiltinCall { .. } | GeneralExpr::VarargFirst
    )
}

#[inline]
pub(super) fn clear_multi_rets_flag(ctx_ptr: *mut JitMutatorContext) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
        arena.multi_rets.clear();
        ctx.multi_rets_dirty = super::MULTI_RET_ONE;
    }
}

#[inline]
fn set_zero_rets_flag(ctx_ptr: *mut JitMutatorContext) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
        arena.multi_rets.clear();
        ctx.multi_rets_dirty = super::MULTI_RET_ZERO;
    }
}
