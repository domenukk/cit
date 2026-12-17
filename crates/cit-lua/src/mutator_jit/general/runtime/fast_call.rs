//! Fast stack-unwound call helper for stateless or captured (`<= 4` upvalues) non-vararg Lua
//! closures when no debug hook is active, avoiding heap `upval_trail` churn and full descriptor
//! re-syncs.

use super::super::fast_types::MULTI_RET_ONE;
use super::super::metatables::CLOSURE_INST_BIT;
use super::super::{
    decode_tag, pack_frame_entry, unpack_frame_entry, GeneralHostArena, DYN_NIL, KIND_CLOSURE,
    MAX_LUA_CALL_DEPTH,
};
use super::calls::{consume_pending_tail_call, exec_call_trampoline_tail, SPECIAL_CLOSURE_BITS};
use crate::jit::mutator_jit::{JitMutatorContext, JIT_STATUS_TIMEOUT};

const MAX_STACK_UPVALS: usize = 4;

struct FastCallPrep {
    fn_ptr: usize,
    prev_line: u32,
    pre_args_base: usize,
    pre_temp_roots: usize,
    trail_base: usize,
    pre_strs: usize,
    pre_tbls: usize,
    pre_uvlen: usize,
}

#[inline]
fn prepare_fast_closure_call(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    callee: u64,
) -> Option<Result<FastCallPrep, u64>> {
    if ctx.hook_mask != 0
        || (ctx.call_depth as usize) >= MAX_LUA_CALL_DEPTH
        || ctx.tables_ptr.is_null()
        || arena.gc_state.next_call_is_close_mm
        || arena.gc_state.next_call_is_hook
        || arena.gc_state.next_call_is_for_iter
        || arena.gc_state.pending_mm_name.is_some()
    {
        return None;
    }
    let (KIND_CLOSURE, raw_cid) = decode_tag(callee)? else {
        return None;
    };
    if (raw_cid & SPECIAL_CLOSURE_BITS) != 0 {
        return None;
    }
    let (pid, upvals_opt) = if (raw_cid & CLOSURE_INST_BIT) == 0 {
        (raw_cid, None)
    } else {
        let cl = arena.closures.get((raw_cid & !CLOSURE_INST_BIT) as usize)?;
        if cl.upvals.len() > MAX_STACK_UPVALS {
            return None;
        }
        (cl.proto_id, Some(&cl.upvals))
    };
    let is_va = if pid < 64 {
        (arena.vararg_func_mask & (1u64 << pid)) != 0
    } else {
        arena.vararg_subfuncs.get(pid as usize).copied().unwrap_or(true)
    };
    if is_va {
        return None;
    }
    let fn_ptr = *arena.sub_func_ptrs.get(pid as usize)?;
    if fn_ptr == 0 || (fn_ptr & super::super::interp::INTERP_SUBFUNC_BIT) != 0 {
        return None;
    }
    ctx.fuel -= 1;
    if ctx.fuel <= 0 {
        ctx.fuel = 0;
        ctx.status = JIT_STATUS_TIMEOUT;
        return Some(Err(DYN_NIL));
    }
    let trail_base = arena.upval_trail.len();
    if let Some(upvals) = upvals_opt {
        for &(u, target_cell) in upvals {
            if let Some(slot) = arena.upval_remap.get_mut(u as usize) {
                if *slot != target_cell {
                    arena.upval_trail.push((u, *slot));
                    *slot = target_cell;
                }
            }
        }
        ctx.upval_trail_len = arena.upval_trail.len() as u32;
    }
    let prev_line = ctx.current_line;
    let d = ctx.call_depth as usize;
    if d > 0 && d <= arena.frame_trace.len() {
        let (ctag, _) = unpack_frame_entry(arena.frame_trace[d - 1]);
        arena.frame_trace[d - 1] = pack_frame_entry(ctag, prev_line);
    }
    if d < arena.frame_trace.len() {
        arena.frame_trace[d] = pack_frame_entry(pid, 0);
    }
    if d < arena.frame_meta.len() {
        arena.frame_meta[d] = super::super::vm_meta::FrameCallMeta {
            func_val: callee,
            call_diag: (ctx.diag_hint & 0xFFFF_FFFF) as u32,
            mm_name: None,
            is_tail: false,
            is_hook: false,
            is_for_iter: false,
            vararg_idx: u32::MAX,
            stmt_line_hint: 0,
        };
    }
    ctx.diag_hint = 0;
    ctx.call_depth = (d + 1) as u32;
    arena.call_depth = d + 1;
    ctx.current_line = 0;
    ctx.multi_rets_dirty = MULTI_RET_ONE;
    Some(Ok(FastCallPrep {
        fn_ptr,
        prev_line,
        pre_args_base: arena.call_args.len(),
        pre_temp_roots: arena.gc_state.c_temp_args.len(),
        trail_base,
        pre_strs: arena.strings_len,
        pre_tbls: arena.tables_len,
        pre_uvlen: arena.upvalues.len(),
    }))
}

/// Attempt zero-heap-churn execution of a `0..=3`-arg captured Lua closure call.
#[inline]
pub(super) fn try_fast_captured_closure_call(
    ctx_ptr: *mut JitMutatorContext,
    callee: u64,
    nargs: u64,
    args: [u64; 3],
) -> Option<u64> {
    let prep = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this invocation.
        let ctx = unsafe { ctx_ptr.as_mut()? };
        // SAFETY: `ctx.general_arena_ptr` exclusively mirrors the active arena when non-null.
        let arena = unsafe { ctx.general_arena_ptr.as_mut()? };
        match prepare_fast_closure_call(ctx, arena, callee)? {
            Ok(p) => p,
            Err(early) => return Some(early),
        }
    };
    // SAFETY: `prep.fn_ptr` is a verified native Cranelift or WebAssembly sub-function entry.
    let sub_fn: extern "C" fn(*mut JitMutatorContext, u64, u64, u64, u64, u64) -> u64 =
        unsafe { core::mem::transmute(prep.fn_ptr) };
    let mut ret = sub_fn(ctx_ptr, args[0], args[1], args[2], 0, nargs.min(3));
    // SAFETY: `ctx_ptr` remains valid across the callee execution.
    if let Some(ctx) = unsafe { ctx_ptr.as_mut() } {
        // SAFETY: `ctx.general_arena_ptr` remains valid for the active VM call frame.
        if let Some(arena) = unsafe { ctx.general_arena_ptr.as_mut() } {
            while arena.upval_trail.len() > prep.trail_base {
                let Some((u, prev_cell)) = arena.upval_trail.pop() else {
                    break;
                };
                if let Some(slot) = arena.upval_remap.get_mut(u as usize) {
                    *slot = prev_cell;
                }
            }
            ctx.upval_trail_len = arena.upval_trail.len() as u32;
            ctx.call_depth = ctx.call_depth.saturating_sub(1);
            let popped_idx = ctx.call_depth as usize;
            if popped_idx < arena.frame_meta.len() {
                arena.frame_meta[popped_idx] = super::super::vm_meta::FrameCallMeta::default();
            }
            if popped_idx < arena.frame_call_diag.len() {
                arena.frame_call_diag[popped_idx] = 0;
            }
            arena.call_depth = popped_idx;
            ctx.diag_hint = 0;
            if arena.gc_state.c_temp_args.len() > prep.pre_temp_roots {
                arena.gc_state.c_temp_args.truncate(prep.pre_temp_roots);
            }
            if ctx.tail_call_pending != 0 && ctx.status == 0 {
                ctx.tail_call_pending = 0;
                let args_base = prep.pre_args_base;
                let next = consume_pending_tail_call(arena, args_base);
                ctx.current_line = prep.prev_line;
                ret = exec_call_trampoline_tail(ctx_ptr, next, args_base);
            } else {
                ctx.current_line = prep.prev_line;
                if arena.strings_len != prep.pre_strs
                    || arena.tables_len != prep.pre_tbls
                    || arena.upvalues.len() != prep.pre_uvlen
                    || arena.env_dirty_mask != ctx.env_dirty_mask
                    || arena.oom_raised
                    || ctx.hook_mask != 0
                {
                    ctx.sync_arena_descriptors(arena);
                    ctx.check_arena_oom(arena);
                }
            }
        }
    }
    Some(ret)
}
