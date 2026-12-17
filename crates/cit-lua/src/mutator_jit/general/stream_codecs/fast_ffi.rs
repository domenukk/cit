//! Direct leaf `extern "C"` FFI helpers for `cit.bw_*`, `cit.w_*`, and `return out, ir`
//! bypassing generic 4-layer builtin dispatch.

use super::super::runtime::{
    coerce_to_int, ctx_and_arena, ctx_and_arena_fast, format_dyn_val_bytes,
};
use super::super::runtime_builtins::GeneralBuiltin;
use super::super::{
    decode_inline_int, decode_tag, encode_inline_int, is_truthy, make_tagged, GeneralHostArena,
    DYN_NIL, KIND_STR,
};
use super::{eval_byte_writer_chunk_op, parse_msb_flag, RESERVED_TC_IR_KEY};
use crate::jit::mutator_jit::state_store::exec_general_state_set;
use crate::jit::mutator_jit::JitMutatorContext;

#[inline]
fn fast_int(arena: &GeneralHostArena, v: u64) -> Option<i64> {
    decode_inline_int(v).or_else(|| coerce_to_int(arena, v))
}

/// Direct leaf helper for `cit.bw_new([order])`.
pub(crate) extern "C" fn jit_gen_bw_new_fast(ctx_ptr: *mut JitMutatorContext, order_v: u64) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, arena)) = (unsafe { ctx_and_arena_fast(ctx_ptr) }) else {
        return encode_inline_int(0);
    };
    ctx.multi_rets_dirty = 0;
    let msb = parse_msb_flag(arena, (order_v != DYN_NIL).then_some(order_v));
    let id = arena.streams.alloc_bw(msb);
    arena.alloc_int(id)
}

/// Direct leaf helper for `cit.bw_write(bw, val, width)` using the 64-bit word accumulator.
pub(crate) extern "C" fn jit_gen_bw_write_fast(
    ctx_ptr: *mut JitMutatorContext,
    id_v: u64,
    val_v: u64,
    width_v: u64,
) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, arena)) = (unsafe { ctx_and_arena_fast(ctx_ptr) }) else {
        return encode_inline_int(0);
    };
    ctx.multi_rets_dirty = 0;
    let id = fast_int(arena, id_v).unwrap_or(-1);
    if id < 0 || (id as usize) >= arena.streams.bw_len {
        return encode_inline_int(0);
    }
    let val = fast_int(arena, val_v).unwrap_or(0) as u64;
    let width = fast_int(arena, width_v).unwrap_or(0).max(0) as usize;
    let nbits = arena.streams.bit_writers[id as usize].write_bits_fast(val, width) as i64;
    arena.alloc_int(nbits)
}

/// Direct leaf helper for `cit.bw_align(bw, [fill_one])`.
pub(crate) extern "C" fn jit_gen_bw_align_fast(
    ctx_ptr: *mut JitMutatorContext,
    id_v: u64,
    fill_v: u64,
) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, arena)) = (unsafe { ctx_and_arena_fast(ctx_ptr) }) else {
        return encode_inline_int(0);
    };
    ctx.multi_rets_dirty = 0;
    let id = fast_int(arena, id_v).unwrap_or(-1);
    if id < 0 || (id as usize) >= arena.streams.bw_len {
        return encode_inline_int(0);
    }
    let fill_one = fill_v != DYN_NIL && is_truthy(fill_v) && fast_int(arena, fill_v) != Some(0);
    let nbits = arena.streams.bit_writers[id as usize].align(fill_one) as i64;
    arena.alloc_int(nbits)
}

/// Direct leaf helper for `cit.bw_finish(bw)`.
pub(crate) extern "C" fn jit_gen_bw_finish_fast(ctx_ptr: *mut JitMutatorContext, id_v: u64) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, arena)) = (unsafe { ctx_and_arena_fast(ctx_ptr) }) else {
        return make_tagged(KIND_STR, 0);
    };
    ctx.multi_rets_dirty = 0;
    let id = fast_int(arena, id_v).unwrap_or(-1);
    if id < 0 || (id as usize) >= arena.streams.bw_len {
        return make_tagged(KIND_STR, 0);
    }
    let b_idx = id as usize;
    arena.streams.bit_writers[b_idx].flush_pending_tail();
    let n = arena.streams.bit_writers[b_idx]
        .bit_len
        .div_ceil(8)
        .min(arena.streams.bit_writers[b_idx].bytes.len());
    if n == 0 {
        return make_tagged(KIND_STR, 0);
    }
    let bw_bytes = core::mem::take(&mut arena.streams.bit_writers[b_idx].bytes);
    let res = arena.alloc_bytes(&bw_bytes[..n]);
    arena.streams.bit_writers[b_idx].bytes = bw_bytes;
    ctx.sync_arena_descriptors(arena);
    ctx.check_arena_oom(arena);
    res
}

/// Direct leaf helper for `cit.w_new()`.
pub(crate) extern "C" fn jit_gen_w_new_fast(ctx_ptr: *mut JitMutatorContext) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, arena)) = (unsafe { ctx_and_arena_fast(ctx_ptr) }) else {
        return encode_inline_int(0);
    };
    ctx.multi_rets_dirty = 0;
    let id = arena.streams.alloc_w();
    arena.alloc_int(id)
}

/// Direct leaf helper for `cit.w_bytes(w, data)`.
pub(crate) extern "C" fn jit_gen_w_bytes_fast(
    ctx_ptr: *mut JitMutatorContext,
    id_v: u64,
    data_v: u64,
) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, arena)) = (unsafe { ctx_and_arena_fast(ctx_ptr) }) else {
        return encode_inline_int(0);
    };
    ctx.multi_rets_dirty = 0;
    let id = fast_int(arena, id_v).unwrap_or(-1);
    if id < 0 || (id as usize) >= arena.streams.w_len {
        return encode_inline_int(0);
    }
    let w_idx = id as usize;
    let n = if data_v == DYN_NIL {
        arena.streams.byte_writers[w_idx].bytes.len()
    } else if let Some((KIND_STR, sid)) =
        decode_tag(data_v).filter(|&(_, s)| (s as usize) < arena.strings_len)
    {
        let slice = GeneralHostArena::resolve_str_slice(
            &arena.strings,
            &arena.str_descs,
            arena.strings_len,
            arena.direct_host_buf_view,
            arena.current_buf_str_id,
            sid,
        )
        .unwrap_or(&[]);
        arena.streams.byte_writers[w_idx].write_bytes(slice)
    } else {
        let data = format_dyn_val_bytes(arena, data_v);
        arena.streams.byte_writers[w_idx].write_bytes(&data)
    };
    arena.alloc_int(n as i64)
}

/// Direct leaf helper for `cit.w_begin_chunk(w, tag, [kind])`.
pub(crate) extern "C" fn jit_gen_w_begin_chunk_fast(
    ctx_ptr: *mut JitMutatorContext,
    id_v: u64,
    tag_v: u64,
    kind_v: u64,
) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, arena)) = (unsafe { ctx_and_arena_fast(ctx_ptr) }) else {
        return encode_inline_int(0);
    };
    ctx.multi_rets_dirty = 0;
    let id = fast_int(arena, id_v).unwrap_or(-1);
    if id < 0 || (id as usize) >= arena.streams.w_len {
        return encode_inline_int(0);
    }
    eval_byte_writer_chunk_op(
        arena,
        id as usize,
        GeneralBuiltin::LuaflWBeginChunk as u64,
        &[id_v, tag_v, kind_v],
    )
}

/// Direct leaf helper for `cit.w_end_chunk(w, [scope], [align], [csum])`.
pub(crate) extern "C" fn jit_gen_w_end_chunk_fast(
    ctx_ptr: *mut JitMutatorContext,
    id_v: u64,
    scope_v: u64,
    align_v: u64,
    csum_v: u64,
) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, arena)) = (unsafe { ctx_and_arena_fast(ctx_ptr) }) else {
        return encode_inline_int(0);
    };
    ctx.multi_rets_dirty = 0;
    let id = fast_int(arena, id_v).unwrap_or(-1);
    if id < 0 || (id as usize) >= arena.streams.w_len {
        return encode_inline_int(0);
    }
    eval_byte_writer_chunk_op(
        arena,
        id as usize,
        GeneralBuiltin::LuaflWEndChunk as u64,
        &[id_v, scope_v, align_v, csum_v],
    )
}

/// Direct leaf helper for `cit.w_finish(w)`.
pub(crate) extern "C" fn jit_gen_w_finish_fast(ctx_ptr: *mut JitMutatorContext, id_v: u64) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, arena)) = (unsafe { ctx_and_arena_fast(ctx_ptr) }) else {
        return make_tagged(KIND_STR, 0);
    };
    ctx.multi_rets_dirty = 0;
    let id = fast_int(arena, id_v).unwrap_or(-1);
    if id < 0 || (id as usize) >= arena.streams.w_len {
        return make_tagged(KIND_STR, 0);
    }
    let w_idx = id as usize;
    let w_bytes = core::mem::take(&mut arena.streams.byte_writers[w_idx].bytes);
    let res = arena.alloc_bytes(&w_bytes);
    arena.streams.byte_writers[w_idx].bytes = w_bytes;
    ctx.sync_arena_descriptors(arena);
    ctx.check_arena_oom(arena);
    res
}

/// Direct top-level `return cit.w_finish(w)` helper copying `w.bytes` straight into `host.buf`
/// (allocating `last_return_val` lazily only when `eval_structured_value` requests it).
pub(crate) extern "C" fn jit_gen_w_finish_to_buf_fast(ctx_ptr: *mut JitMutatorContext, id_v: u64) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, host, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return;
    };
    ctx.multi_rets_dirty = 0;
    arena.custom_input_val = None;
    arena.buf_table_id = None;
    arena.current_buf_str_id = None;
    arena.buf_str_pending_sync = false;
    let id = fast_int(arena, id_v).unwrap_or(-1);
    if id >= 0
        && (id as usize) < arena.streams.w_len
        && arena.streams.byte_writers[id as usize].bytes.len() > ctx.max_size
    {
        let w_idx = id as usize;
        let w_bytes = core::mem::take(&mut arena.streams.byte_writers[w_idx].bytes);
        arena.last_return_val = arena.alloc_bytes(&w_bytes);
        arena.streams.byte_writers[w_idx].bytes = w_bytes;
        arena.last_return_is_host_buf = false;
    } else {
        arena.last_return_is_host_buf = true;
    }
    let src: &[u8] = if id >= 0 && (id as usize) < arena.streams.w_len {
        arena.streams.byte_writers[id as usize].bytes.as_slice()
    } else {
        &[]
    };
    let take = src.len().min(ctx.max_size);
    if host.buf.as_slice() != &src[..take] {
        host.buf.clear();
        host.buf.extend_from_slice(&src[..take]);
        ctx.mutated = 1;
    }
    ctx.buf_len = host.buf.len();
    ctx.buf_ptr = host.buf.as_mut_ptr();
    ctx.current_buf_dyn = super::super::INVALID_CACHE_TAG;
}

/// Reloc-free `extern "C"` helper persisting a 2nd return value (`return out_bytes, new_ir`)
/// into `tc_state[RESERVED_TC_IR_KEY]`.
pub(crate) extern "C" fn jit_gen_set_ir_return(ctx_ptr: *mut JitMutatorContext, ir_val: u64) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, arena)) = (unsafe { ctx_and_arena_fast(ctx_ptr) }) else {
        return;
    };
    if ir_val == DYN_NIL {
        return;
    }
    let key_val = arena.alloc_bytes(RESERVED_TC_IR_KEY);
    exec_general_state_set(arena, true, &[key_val, ir_val]);
    arena.streams.ir_updated_this_call = true;
    ctx.sync_arena_descriptors(arena);
    ctx.check_arena_oom(arena);
}
