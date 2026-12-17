//! Comparator- and `NaN`-safe $O(N \log N)$ merge sort for Lua 5.4 `table.sort`.

use super::super::fast_types::TBL_FLAG_READONLY;
use super::super::runtime::{
    compare_dyn_vals, ctx_and_arena, jit_gen_call_reg, jit_gen_cmp, raise_dynamic_error,
    update_ctx_table_cache,
};
use super::super::{decode_inline_int_unchecked, is_truthy, is_unboxed_int, DYN_NIL};
use super::DynCmpResult;
use crate::jit::mutator_jit::JitMutatorContext;

pub(super) fn exec_table_sort(ctx_ptr: *mut JitMutatorContext, nargs: u64) -> u64 {
    let mut reg_args = [DYN_NIL; 2];
    let len = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        let Some((_, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        let n = (nargs as usize).min(arena.call_args.len());
        let base = arena.call_args.len() - n;
        for (i, slot) in reg_args.iter_mut().enumerate().take(n.min(2)) {
            *slot = arena.call_args[base + i];
        }
        arena.call_args.truncate(base);
        n.min(2)
    };
    let _arg_pin = super::TempArgsPinGuard::pin(ctx_ptr, &reg_args[..len]);
    exec_table_sort_slice(ctx_ptr, &reg_args[..len])
}

pub(super) fn exec_table_sort_slice(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    let mut stack_arr = [0u64; 32];
    let mut heap_arr: Option<Vec<u64>> = None;
    let fast_opt = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        let t_val = args.first().copied().unwrap_or(DYN_NIL);
        let comp = args.get(1).copied().filter(|&v| v != DYN_NIL);
        if let Some(tid) = super::table_meta::is_plain_dense_table(arena, t_val) {
            let tbl = &arena.tables[tid as usize];
            if (tbl.flags & TBL_FLAG_READONLY) != 0 {
                return raise_dynamic_error(ctx, arena, "attempt to modify a read-only table");
            }
            let b = arena.table_dense_len(tid) as usize;
            if b <= stack_arr.len() {
                stack_arr[..b].copy_from_slice(&tbl.array[..b]);
            } else {
                heap_arr = Some(tbl.array[..b].to_vec());
            }
            Some((tid, comp, b))
        } else {
            None
        }
    };
    let Some((tid, comp_opt, border)) = fast_opt else {
        return super::table_meta::exec_table_sort_meta(ctx_ptr, args);
    };
    let arr: &mut [u64] = match &mut heap_arr {
        Some(v) => v.as_mut_slice(),
        None => &mut stack_arr[..border],
    };
    let _arr_pin = (comp_opt.is_some() || arr.iter().any(|&v| !is_unboxed_int(v)))
        .then(|| super::TempArgsPinGuard::pin(ctx_ptr, arr));
    if !sort_lua_slice_safe(ctx_ptr, arr, comp_opt) {
        return DYN_NIL;
    }
    // SAFETY: `ctx_ptr` remains valid after comparator callbacks complete on the same JIT frame.
    if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
        arena.mark_table_mutated(tid);
        let cur_border = arena.table_dense_len(tid) as usize;
        if let Some(tbl) = arena.tables.get_mut(tid as usize) {
            let write_len = cur_border.min(tbl.array.len());
            for (dst, &src) in tbl.array[..write_len].iter_mut().zip(arr.iter()) {
                *dst = src;
            }
        }
        arena.recompute_table_dense_len(tid);
        arena.sync_table_header(tid);
        update_ctx_table_cache(ctx, arena, tid);
    }
    DYN_NIL
}

pub(super) fn sort_lua_slice_safe(
    ctx_ptr: *mut JitMutatorContext,
    arr: &mut [u64],
    comp_opt: Option<u64>,
) -> bool {
    if arr.len() <= 1 {
        return true;
    }
    if comp_opt.is_none() && arr.iter().all(|&v| is_unboxed_int(v)) {
        arr.sort_unstable_by_key(|&v| decode_inline_int_unchecked(v));
        return true;
    }
    let mut stack_tmp = [0u64; 32];
    let mut heap_tmp = (arr.len() > stack_tmp.len()).then(|| vec![0u64; arr.len()]);
    let scratch: &mut [u64] = match &mut heap_tmp {
        Some(v) => v.as_mut_slice(),
        None => &mut stack_tmp[..arr.len()],
    };
    super::super::coroutines::adjust_running_coro_non_yieldable(ctx_ptr, 1);
    let sorted = merge_sort_lua_slice(ctx_ptr, arr, scratch, comp_opt);
    super::super::coroutines::adjust_running_coro_non_yieldable(ctx_ptr, -1);
    if !sorted {
        return false;
    }
    if comp_opt.is_some() && arr.len() >= 2 {
        super::super::coroutines::adjust_running_coro_non_yieldable(ctx_ptr, 1);
        let bad_opt = lua_sort_less_than(ctx_ptr, comp_opt, arr[1], arr[0]);
        super::super::coroutines::adjust_running_coro_non_yieldable(ctx_ptr, -1);
        let Some(bad) = bad_opt else {
            return false;
        };
        if bad {
            // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
            if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
                let _ = raise_dynamic_error(ctx, arena, "invalid order function for sorting");
            }
            return false;
        }
    }
    true
}

fn merge_sort_lua_slice(
    ctx_ptr: *mut JitMutatorContext,
    arr: &mut [u64],
    scratch: &mut [u64],
    comp_opt: Option<u64>,
) -> bool {
    let n = arr.len();
    if n <= 1 {
        return true;
    }
    let mid = n / 2;
    if !merge_sort_lua_slice(ctx_ptr, &mut arr[..mid], &mut scratch[..mid], comp_opt)
        || !merge_sort_lua_slice(ctx_ptr, &mut arr[mid..], &mut scratch[mid..], comp_opt)
    {
        return false;
    }
    scratch[..n].copy_from_slice(arr);
    let (left, right) = scratch[..n].split_at(mid);
    let (mut i, mut j, mut k) = (0usize, 0usize, 0usize);
    while i < left.len() && j < right.len() {
        let Some(right_lt_left) = lua_sort_less_than(ctx_ptr, comp_opt, right[j], left[i]) else {
            return false;
        };
        if right_lt_left {
            arr[k] = right[j];
            j += 1;
        } else {
            arr[k] = left[i];
            i += 1;
        }
        k += 1;
    }
    if i < left.len() {
        arr[k..k + (left.len() - i)].copy_from_slice(&left[i..]);
    } else if j < right.len() {
        arr[k..k + (right.len() - j)].copy_from_slice(&right[j..]);
    }
    true
}

fn lua_sort_less_than(
    ctx_ptr: *mut JitMutatorContext,
    comp_opt: Option<u64>,
    a: u64,
    b: u64,
) -> Option<bool> {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this call.
    if let Some(ctx) = unsafe { ctx_ptr.as_mut() } {
        if ctx.status != 0 || !super::table_meta::tick_fuel(ctx, 1) {
            return None;
        }
    }
    if let Some(comp_fn) = comp_opt {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this call.
        if let Some(ctx) = unsafe { ctx_ptr.as_mut() } {
            ctx.diag_hint = 0;
        }
        let r = jit_gen_call_reg(ctx_ptr, comp_fn, 2, a, b, DYN_NIL);
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this call.
        if unsafe { ctx_ptr.as_ref() }.is_some_and(|c| c.status != 0) {
            return None;
        }
        return Some(is_truthy(r));
    }
    {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this call.
        let (ctx, _, arena) = unsafe { ctx_and_arena(ctx_ptr) }?;
        match compare_dyn_vals(arena, a, b) {
            DynCmpResult::Ordered(ord) => return Some(ord.is_lt()),
            DynCmpResult::UnorderedNan => {
                let _ = raise_dynamic_error(ctx, arena, "invalid order function for sorting");
                return None;
            }
            DynCmpResult::Incompatible => {}
        }
    }
    let r = jit_gen_cmp(ctx_ptr, 2, a, b);
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this call.
    if unsafe { ctx_ptr.as_ref() }.is_some_and(|c| c.status != 0) {
        return None;
    }
    Some(is_truthy(r))
}
