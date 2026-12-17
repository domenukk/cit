//! Reloc-free `extern "C"` runtime helpers for `boajit::jit::mutator_jit::general`.
//!
//! Implements Lua 5.4 dynamic arithmetic, bitwise operators, comparisons, string concatenation,
//! table operations (`JitTable`), string-metatable method resolution, and buffer marshaling.

mod call_helpers;
mod calls;
mod diag;
#[cfg(feature = "jit")]
mod fast_call;

pub(crate) use self::diag::{
    dyn_val_diag_type_name, format_bad_arg_error, format_compare_error, format_diag_suffix,
    map_diag_pair, pack_diag_half, pack_diag_pair, rebase_diag_pair, unpack_diag_half,
    unpack_diag_pair, DIAG_FIELD, DIAG_GLOBAL, DIAG_LOCAL, DIAG_METHOD, DIAG_NONE, DIAG_UPVALUE,
};

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) use self::call_helpers::jit_gen_str_eq_const;
pub(crate) use self::call_helpers::{
    eval_string_arith_mm, jit_gen_buf_get, jit_gen_buf_set_byte, jit_gen_forprep, jit_gen_get_arg,
    jit_gen_get_multi_ret, jit_gen_push_arg, jit_gen_push_multi_ret, jit_gen_upval_get,
    jit_gen_upval_set, take_caught_error_val,
};
#[cfg(feature = "jit")]
pub(crate) use self::call_helpers::{
    jit_gen_forprep_ctx, jit_gen_temp_root_pop, jit_gen_temp_root_push,
};
pub(crate) use self::calls::{
    dispatch_pending_tail_call, jit_gen_call, jit_gen_call_reg, jit_gen_pcall,
    jit_gen_prepare_tail_call, jit_gen_prepare_tail_call_reg, jit_gen_prepend_multi_ret,
    jit_gen_vararg_first, pop_c_frame, push_c_frame,
};
use super::coroutines::format_thread_bytes;
use super::fast_types::{
    exact_f64_to_i64, HOST_CLOSURE_BIT, INITIAL_ARRAY_GROW_LEN, INVALID_CACHE_TAG,
    TBL_FLAG_READONLY,
};
use super::metatables::{
    get_metatable_id, raw_table_get_val, resolve_meta_index, resolve_meta_newindex_target,
    resolve_non_table_newindex, try_arith_metamethod, try_bitop_metamethod, try_concat_metamethod,
    try_eq_metamethod, try_order_metamethod, try_unary_metamethod,
};
use super::runtime_builtins::{cmp_int_float_lua54, DynCmpResult};
use super::{
    decode_dyn, decode_inline_int, decode_tag, encode_inline_int, fits_inline_int, is_float,
    is_unboxed_int, make_tagged, DecodedDynVal, GeneralHostArena, JitTableKey,
    DYNAMIC_ERROR_CODE_SENTINEL, DYN_FALSE, DYN_NIL, DYN_TRUE, KIND_BOOL, KIND_BOXED_INT,
    KIND_CLOSURE, KIND_NIL, KIND_STR, KIND_TABLE, KIND_THREAD, KIND_USERDATA, MAX_ARENA_ITEMS,
};
use crate::jit::mutator_jit::{
    HostBufferContext, JitMutatorContext, JIT_STATUS_RUNTIME_ERROR, JIT_STATUS_TIMEOUT,
};

#[inline]
pub(crate) unsafe fn ctx_and_arena<'a>(
    ctx_ptr: *mut JitMutatorContext,
) -> Option<(&'a mut JitMutatorContext, &'a mut HostBufferContext<'a>, &'a mut GeneralHostArena)> {
    // SAFETY: Caller guarantees `ctx_ptr`, `ctx.host_ptr`, and `host.general_arena_ptr` are valid disjoint stack/TLS pointers for the active call.
    unsafe {
        let ctx = ctx_ptr.as_mut()?;
        let host = ctx.host_ptr.cast::<HostBufferContext<'a>>().as_mut()?;
        let arena_ptr = host.general_arena_ptr?;
        let arena = arena_ptr.as_mut()?;
        ctx.flush_active_builder(arena);
        Some((ctx, host, arena))
    }
}

#[inline]
pub(crate) unsafe fn ctx_and_arena_fast<'a>(
    ctx_ptr: *mut JitMutatorContext,
) -> Option<(&'a mut JitMutatorContext, &'a mut GeneralHostArena)> {
    // SAFETY: Caller guarantees `ctx_ptr` and `ctx.general_arena_ptr` are valid disjoint pointers for the active call.
    unsafe {
        let ctx = ctx_ptr.as_mut()?;
        let arena = ctx.general_arena_ptr.as_mut()?;
        ctx.flush_active_builder(arena);
        Some((ctx, arena))
    }
}

#[inline]
pub(crate) fn raise_dynamic_error(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    msg: impl Into<String>,
) -> u64 {
    if ctx.status == JIT_STATUS_TIMEOUT {
        return DYN_NIL;
    }
    let raw = msg.into();
    if arena.is_vm_mode {
        arena.error_call_frames = arena.snapshot_call_frames(ctx.call_depth, ctx.current_line);
        if raw != "not enough memory" {
            if let Some(prefix) = arena.error_location_prefix(ctx.call_depth, ctx.current_line, 1) {
                if !raw.starts_with(&prefix) {
                    arena.dynamic_error = format!("{prefix}{raw}");
                    arena.dynamic_error_val = None;
                    ctx.error_code = DYNAMIC_ERROR_CODE_SENTINEL;
                    ctx.status = JIT_STATUS_RUNTIME_ERROR;
                    return DYN_NIL;
                }
            }
        }
    }
    arena.dynamic_error = raw;
    arena.dynamic_error_val = None;
    ctx.error_code = DYNAMIC_ERROR_CODE_SENTINEL;
    ctx.status = JIT_STATUS_RUNTIME_ERROR;
    DYN_NIL
}

/// Convert any `DynVal` into its canonical `JitTableKey` (returns `None` for `nil` or `NaN`).
#[inline]
pub(crate) fn val_to_table_key(arena: &GeneralHostArena, key: u64) -> Option<JitTableKey> {
    match decode_dyn(key) {
        DecodedDynVal::Int48(i) => Some(JitTableKey::Int(i)),
        DecodedDynVal::Float(f) => {
            if f.is_nan() {
                return None;
            }
            if let Some(i) = exact_f64_to_i64(f) {
                return Some(JitTableKey::Int(i));
            }
            let norm = if f == 0.0 { 0.0f64.to_bits() } else { f.to_bits() };
            Some(JitTableKey::FloatBits(norm))
        }
        DecodedDynVal::Tag(KIND_BOXED_INT, idx) => {
            arena.boxed_ints.get(idx as usize).copied().map(JitTableKey::Int)
        }
        DecodedDynVal::Tag(KIND_NIL, _) => None,
        DecodedDynVal::Tag(KIND_BOOL, b) => Some(JitTableKey::Bool(b != 0)),
        DecodedDynVal::Tag(KIND_STR, idx) if (idx as usize) < arena.strings_len => {
            Some(JitTableKey::Str(idx))
        }
        DecodedDynVal::Tag(KIND_TABLE, id) => Some(JitTableKey::Table(id)),
        DecodedDynVal::Tag(KIND_CLOSURE, id) => Some(JitTableKey::Closure(id)),
        DecodedDynVal::Tag(KIND_THREAD, id) => Some(JitTableKey::Thread(id)),
        DecodedDynVal::Tag(KIND_USERDATA, id) => Some(JitTableKey::UserData(id)),
        DecodedDynVal::Tag(_, _) => None,
    }
}

#[inline]
pub(crate) fn table_key_to_val(arena: &mut GeneralHostArena, key: &JitTableKey) -> u64 {
    arena.encode_map_key(*key)
}

#[inline]
pub(crate) fn format_i64_into(val: i64, out: &mut Vec<u8>) {
    let neg = val < 0;
    let mut mag: u64 = val.unsigned_abs();
    let mut buf = [0u8; 24];
    let mut pos = buf.len();
    loop {
        pos -= 1;
        buf[pos] = b'0' + (mag % 10) as u8;
        mag /= 10;
        if mag == 0 {
            break;
        }
    }
    if neg {
        pos -= 1;
        buf[pos] = b'-';
    }
    out.extend_from_slice(&buf[pos..]);
}

/// Append the string representation of `v` into `out` without intermediate `Vec` allocations.
#[inline]
pub(crate) fn append_dyn_val_bytes(arena: &GeneralHostArena, v: u64, out: &mut Vec<u8>) {
    match decode_dyn(v) {
        DecodedDynVal::Int48(i) => format_i64_into(i, out),
        DecodedDynVal::Float(f) => {
            use std::io::Write;
            if f.is_nan() {
                out.extend_from_slice(b"-nan");
            } else if f.is_infinite() {
                out.extend_from_slice(if f.is_sign_negative() { b"-inf" } else { b"inf" });
            } else if f.fract() == 0.0 && f.abs() < 1e14 {
                assert!(write!(out, "{f:.1}").is_ok());
            } else {
                assert!(write!(out, "{f}").is_ok());
            }
        }
        DecodedDynVal::Tag(KIND_BOXED_INT, idx) => {
            if let Some(&i) = arena.boxed_ints.get(idx as usize) {
                format_i64_into(i, out);
            } else {
                out.extend_from_slice(b"nil");
            }
        }
        DecodedDynVal::Tag(KIND_NIL, _) => out.extend_from_slice(b"nil"),
        DecodedDynVal::Tag(KIND_BOOL, b) => {
            out.extend_from_slice(if b != 0 { b"true" } else { b"false" });
        }
        DecodedDynVal::Tag(KIND_STR, idx) => {
            if let Some(s) = arena.try_str_bytes(idx) {
                out.extend_from_slice(s);
            }
        }
        DecodedDynVal::Tag(KIND_TABLE, id) => {
            use std::io::Write;
            assert!(write!(out, "table: 0x{id:x}").is_ok());
        }
        DecodedDynVal::Tag(KIND_CLOSURE, id) => {
            if (id & HOST_CLOSURE_BIT) != 0 {
                crate::lua::host::format_host_closure_bytes(id & !HOST_CLOSURE_BIT, out);
            } else {
                use std::io::Write;
                assert!(write!(out, "function: 0x{id:x}").is_ok());
            }
        }
        DecodedDynVal::Tag(KIND_THREAD, id) => format_thread_bytes(id, out),
        DecodedDynVal::Tag(KIND_USERDATA, id) => {
            use std::io::Write;
            assert!(write!(out, "userdata: 0x{id:x}").is_ok());
        }
        DecodedDynVal::Tag(_, _) => out.extend_from_slice(b"nil"),
    }
}

#[inline]
pub(crate) fn dyn_val_type_name(_arena: &GeneralHostArena, v: u64) -> &'static str {
    match decode_dyn(v) {
        DecodedDynVal::Float(_) | DecodedDynVal::Int48(_) => "number",
        DecodedDynVal::Tag(KIND_NIL, _) => "nil",
        DecodedDynVal::Tag(KIND_BOOL, _) => "boolean",
        DecodedDynVal::Tag(KIND_BOXED_INT, _) => "number",
        DecodedDynVal::Tag(KIND_STR, _) => "string",
        DecodedDynVal::Tag(KIND_TABLE, _) => "table",
        DecodedDynVal::Tag(KIND_CLOSURE, _) => "function",
        DecodedDynVal::Tag(KIND_THREAD, _) => "thread",
        DecodedDynVal::Tag(KIND_USERDATA, _) => "userdata",
        DecodedDynVal::Tag(_, _) => "nil",
    }
}

/// Format any `DynVal` as a Lua `tostring` byte vector.
pub(crate) fn format_dyn_val_bytes(arena: &GeneralHostArena, v: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(32);
    append_dyn_val_bytes(arena, v, &mut out);
    out
}

#[inline]
pub(crate) fn coerce_to_int(arena: &GeneralHostArena, v: u64) -> Option<i64> {
    if let Some(i) = arena.get_or_coerce_str_int(v) {
        return Some(i);
    }
    arena.get_number_as_f64(v).and_then(exact_f64_to_i64)
}

/// Strict Lua 5.4 `tointegerns`: converts ONLY integers and exact integral floats (NEVER strings),
/// as required by bitwise operators (`&`, `|`, `~`, `<<`, `>>`, unary `~`).
#[inline]
pub(crate) fn number_to_exact_int(arena: &GeneralHostArena, v: u64) -> Option<i64> {
    if let Some(i) = arena.get_int(v) {
        return Some(i);
    }
    arena.get_float(v).and_then(exact_f64_to_i64)
}

/// Box an `i64` into a `DynVal` (`int48` inline when in `INT48_MIN..=INT48_MAX`, else `KIND_BOXED_INT`).
pub(crate) extern "C" fn jit_gen_box_int(ctx_ptr: *mut JitMutatorContext, v: i64) -> u64 {
    if fits_inline_int(v) {
        return encode_inline_int(v);
    }
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return encode_inline_int(0);
    };
    let out = arena.alloc_int(v);
    ctx.check_arena_oom(arena);
    out
}

/// Read the current `buf` as a `DynVal` (`KIND_STR` in `ByteString` mode, or `KIND_TABLE` if `ByteTable`).
pub(crate) extern "C" fn jit_gen_get_buf(ctx_ptr: *mut JitMutatorContext) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, host, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    if let Some(custom) = arena.custom_input_val {
        return custom;
    }
    if let Some(tid) = arena.buf_table_id {
        return make_tagged(KIND_TABLE, tid);
    }
    if let Some(sid) = arena.current_buf_str_id {
        return make_tagged(KIND_STR, sid);
    }
    let val = arena.alloc_bytes(host.buf.as_slice());
    if let Some((KIND_STR, sid)) = decode_tag(val) {
        arena.current_buf_str_id = Some(sid);
    }
    ctx.sync_arena_descriptors(arena);
    ctx.check_arena_oom(arena);
    val
}

/// Replace `host.buf` from a `DynVal` (`KIND_STR`, `KIND_TABLE`, or `DYN_NIL`) without hashing.
pub(crate) extern "C" fn jit_gen_set_buf(ctx_ptr: *mut JitMutatorContext, val: u64) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, host, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return;
    };
    arena.last_return_val = val;
    arena.last_return_is_host_buf = false;
    arena.custom_input_val = None;
    if val == DYN_NIL {
        arena.buf_str_pending_sync = false;
        arena.direct_host_buf_view = false;
        arena.buf_table_id = None;
        arena.current_buf_str_id = None;
        ctx.direct_host_buf_view = 0;
        ctx.current_buf_dyn = INVALID_CACHE_TAG;
        ctx.mutated = 0;
        return;
    }
    if let Some((KIND_STR, idx)) = decode_tag(val) {
        if arena.current_buf_str_id == Some(idx) {
            if arena.direct_host_buf_view {
                arena.last_return_is_host_buf = true;
                ctx.direct_host_buf_view = 1;
            }
            return;
        }
        arena.direct_host_buf_view = false;
        ctx.direct_host_buf_view = 0;
        if let Some(src) = arena.strings.get(idx as usize) {
            let take = src.len().min(ctx.max_size);
            if ctx.mutated == 0 && host.buf.as_slice() != &src[..take] {
                ctx.mutated = 1;
            }
            arena.buf_table_id = None;
            arena.current_buf_str_id = Some(idx);
            arena.buf_str_pending_sync = true;
            ctx.current_buf_dyn = val;
            return;
        }
    } else if let Some((KIND_TABLE, tid)) = decode_tag(val) {
        arena.buf_str_pending_sync = false;
        arena.direct_host_buf_view = false;
        ctx.direct_host_buf_view = 0;
        let len = (arena.table_dense_len(tid) as usize).min(ctx.max_size.min(MAX_ARENA_ITEMS));
        if host.buf.len() != len {
            host.buf.resize(len, 0);
            ctx.mutated = 1;
        }
        for (k, dst) in host.buf.iter_mut().enumerate() {
            let elem = arena.tables[tid as usize].array.get(k).copied().unwrap_or(DYN_NIL);
            let nb = if let Some(i) = decode_inline_int(elem) {
                (i & 0xFF) as u8
            } else {
                (coerce_to_int(arena, elem).unwrap_or(0) & 0xFF) as u8
            };
            if *dst != nb {
                *dst = nb;
                ctx.mutated = 1;
            }
        }
        arena.buf_table_id = Some(tid);
        arena.current_buf_str_id = None;
        ctx.buf_ptr = host.buf.as_mut_ptr();
        ctx.buf_len = host.buf.len();
        ctx.current_buf_dyn = val;
    } else if arena.get_int(val).is_some() || arena.get_float(val).is_some() {
        arena.buf_str_pending_sync = false;
        arena.direct_host_buf_view = false;
        ctx.direct_host_buf_view = 0;
        let formatted = format_dyn_val_bytes(arena, val);
        let take = formatted.len().min(ctx.max_size);
        if host.buf.as_slice() != &formatted[..take] {
            host.buf.clear();
            host.buf.extend_from_slice(&formatted[..take]);
            ctx.mutated = 1;
        }
        arena.buf_table_id = None;
        arena.current_buf_str_id = None;
        ctx.buf_ptr = host.buf.as_mut_ptr();
        ctx.buf_len = host.buf.len();
        ctx.current_buf_dyn = INVALID_CACHE_TAG;
    }
    ctx.buf_len = host.buf.len();
    ctx.buf_ptr = host.buf.as_mut_ptr();
    ctx.sync_arena_descriptors(arena);
}

/// Binary arithmetic dispatcher: `op_code`: `0=Add, 1=Sub, 2=Mul, 3=Div(/), 4=IDiv(//), 5=Mod(%), 6=Pow(^)`.
pub(crate) extern "C" fn jit_gen_arith(
    ctx_ptr: *mut JitMutatorContext,
    op_code: u64,
    lhs: u64,
    rhs: u64,
) -> u64 {
    {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        if call_helpers::is_primitive_number(arena, lhs)
            && call_helpers::is_primitive_number(arena, rhs)
        {
            if let Some(res) =
                call_helpers::eval_numeric_binary_arith(ctx, arena, op_code, lhs, rhs)
            {
                return res;
            }
        }
        let has_str = matches!(decode_tag(lhs), Some((KIND_STR, _)))
            || matches!(decode_tag(rhs), Some((KIND_STR, _)));
        if has_str
            && arena.string_metatable_id.is_none()
            && !arena.gc_state.string_metatable_explicit
            && arena.type_metatables[2].is_none()
        {
            if let Some(res) =
                call_helpers::eval_numeric_binary_arith(ctx, arena, op_code, lhs, rhs)
            {
                return res;
            }
        }
        if has_str {
            let _ = super::metatables::ensure_string_metatable(ctx, arena);
        }
    }
    if let Some(res) = try_arith_metamethod(ctx_ptr, op_code, lhs, rhs) {
        return res;
    }
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    raise_arith_type_error(ctx, arena, lhs, rhs)
}

fn raise_arith_type_error(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    lhs: u64,
    rhs: u64,
) -> u64 {
    let (h0, h1) = unpack_diag_pair(ctx.diag_hint);
    let (bad, hint) = if arena.get_number_as_f64(lhs).is_none() { (lhs, h0) } else { (rhs, h1) };
    let ty = dyn_val_diag_type_name(arena, bad);
    let sfx = format_diag_suffix(arena, hint);
    let msg = format!("attempt to perform arithmetic on a {ty} value{sfx}");
    raise_dynamic_error(ctx, arena, msg)
}

/// Bitwise binary dispatcher: `op_code`: `0=BitAnd, 1=BitOr, 2=BitXor, 3=Shl(<<), 4=Shr(>>)`.
pub(crate) extern "C" fn jit_gen_bitop(
    ctx_ptr: *mut JitMutatorContext,
    op_code: u64,
    lhs: u64,
    rhs: u64,
) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let (Some(li), Some(ri)) = (number_to_exact_int(arena, lhs), number_to_exact_int(arena, rhs))
    else {
        if let Some(res) = try_bitop_metamethod(ctx_ptr, op_code, lhs, rhs) {
            return res;
        }
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        let (h0, h1) = unpack_diag_pair(ctx.diag_hint);
        let (bad, hint) =
            if number_to_exact_int(arena, lhs).is_none() { (lhs, h0) } else { (rhs, h1) };
        let sfx = format_diag_suffix(arena, hint);
        let msg = if arena.get_float(bad).is_some() {
            format!("number{sfx} has no integer representation")
        } else {
            let ty = dyn_val_diag_type_name(arena, bad);
            format!("attempt to perform bitwise operation on a {ty} value{sfx}")
        };
        return raise_dynamic_error(ctx, arena, msg);
    };
    let res = match op_code {
        0 => li & ri,
        1 => li | ri,
        2 => li ^ ri,
        3 => {
            if ri <= -64 || ri >= 64 {
                0
            } else if ri >= 0 {
                ((li as u64) << (ri as u32)) as i64
            } else {
                ((li as u64) >> ((-ri) as u32)) as i64
            }
        }
        4 => {
            if ri <= -64 || ri >= 64 {
                0
            } else if ri >= 0 {
                ((li as u64) >> (ri as u32)) as i64
            } else {
                ((li as u64) << ((-ri) as u32)) as i64
            }
        }
        _ => 0,
    };
    let out = arena.alloc_int(res);
    ctx.check_arena_oom(arena);
    out
}

/// Unary operator dispatcher: `op_code`: `0=Neg(-), 1=BitNot(~), 2=Len(#)`.
pub(crate) extern "C" fn jit_gen_unary(
    ctx_ptr: *mut JitMutatorContext,
    op_code: u64,
    val: u64,
) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    match op_code {
        0 => {
            if let Some(i) = arena.get_int(val) {
                let r = arena.alloc_int(i.wrapping_neg());
                ctx.check_arena_oom(arena);
                return r;
            }
            if let Some(f) = arena.get_float(val) {
                let r = arena.alloc_float(-f);
                ctx.check_arena_oom(arena);
                return r;
            }
            if matches!(decode_tag(val), Some((KIND_STR, _))) {
                if arena.string_metatable_id.is_none() && !arena.gc_state.string_metatable_explicit
                {
                    if let Some(i) = arena.get_or_coerce_str_int(val) {
                        let r = arena.alloc_int(i.wrapping_neg());
                        ctx.check_arena_oom(arena);
                        return r;
                    }
                    if let Some(f) = arena.get_number_as_f64(val) {
                        let r = arena.alloc_float(-f);
                        ctx.check_arena_oom(arena);
                        return r;
                    }
                }
                let _ = super::metatables::ensure_string_metatable(ctx, arena);
            }
            if let Some(res) = try_unary_metamethod(ctx_ptr, 0, val) {
                return res;
            }
            // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
            let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
                return DYN_NIL;
            };
            let ty = dyn_val_diag_type_name(arena, val);
            let sfx = format_diag_suffix(arena, ctx.diag_hint as u32);
            let msg = format!("attempt to perform arithmetic on a {ty} value{sfx}");
            raise_dynamic_error(ctx, arena, msg)
        }
        1 => {
            if let Some(i) = number_to_exact_int(arena, val) {
                let r = arena.alloc_int(!i);
                ctx.check_arena_oom(arena);
                return r;
            }
            if let Some(res) = try_unary_metamethod(ctx_ptr, 1, val) {
                return res;
            }
            // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
            let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
                return DYN_NIL;
            };
            let sfx = format_diag_suffix(arena, ctx.diag_hint as u32);
            let msg = if arena.get_float(val).is_some() {
                format!("number{sfx} has no integer representation")
            } else {
                let ty = dyn_val_diag_type_name(arena, val);
                format!("attempt to perform bitwise operation on a {ty} value{sfx}")
            };
            raise_dynamic_error(ctx, arena, msg)
        }
        2 => {
            if let Some(s) = arena.get_bytes(val) {
                return arena.alloc_int(s.len() as i64);
            }
            if let Some((KIND_TABLE, tid)) = decode_tag(val) {
                if let Some(res) = try_unary_metamethod(ctx_ptr, 2, val) {
                    return res;
                }
                // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
                let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
                    return DYN_NIL;
                };
                update_ctx_table_cache(ctx, arena, tid);
                let len = arena.table_border_len(tid);
                return arena.alloc_int(len);
            }
            if let Some(res) = try_unary_metamethod(ctx_ptr, 2, val) {
                return res;
            }
            // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
            let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
                return DYN_NIL;
            };
            let ty = dyn_val_diag_type_name(arena, val);
            let sfx = format_diag_suffix(arena, ctx.diag_hint as u32);
            let msg = format!("attempt to get length of a {ty} value{sfx}");
            raise_dynamic_error(ctx, arena, msg)
        }
        _ => DYN_NIL,
    }
}

/// Comparison dispatcher: `op_code`: `0=Eq(==), 1=Ne(~=), 2=Lt(<), 3=Le(<=), 4=Gt(>), 5=Ge(>=)`.
pub(crate) extern "C" fn jit_gen_cmp(
    ctx_ptr: *mut JitMutatorContext,
    op_code: u64,
    lhs: u64,
    rhs: u64,
) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((_, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_FALSE;
    };
    if op_code == 0 || op_code == 1 {
        let mut eq = dyn_vals_equal(arena, lhs, rhs);
        if !eq {
            if let Some(meta_eq) = try_eq_metamethod(ctx_ptr, lhs, rhs) {
                eq = meta_eq;
            }
        }
        let res = if op_code == 0 { eq } else { !eq };
        return if res { DYN_TRUE } else { DYN_FALSE };
    }
    let ord = match compare_dyn_vals(arena, lhs, rhs) {
        DynCmpResult::Ordered(o) => o,
        DynCmpResult::UnorderedNan => return DYN_FALSE,
        DynCmpResult::Incompatible => {
            if let Some(meta_ok) = try_order_metamethod(ctx_ptr, op_code, lhs, rhs) {
                return if meta_ok { DYN_TRUE } else { DYN_FALSE };
            }
            // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
            let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
                return DYN_FALSE;
            };
            let msg = format_compare_error(arena, lhs, rhs);
            let _ = raise_dynamic_error(ctx, arena, msg);
            return DYN_FALSE;
        }
    };
    let ok = match op_code {
        2 => ord.is_lt(),
        3 => ord.is_le(),
        4 => ord.is_gt(),
        5 => ord.is_ge(),
        _ => false,
    };
    if ok {
        DYN_TRUE
    } else {
        DYN_FALSE
    }
}

#[inline]
pub(crate) fn dyn_vals_equal(arena: &GeneralHostArena, a: u64, b: u64) -> bool {
    if a == b {
        if let Some(f) = arena.get_float(a) {
            return !f.is_nan();
        }
        return true;
    }
    if let (Some(KIND_STR), Some(KIND_STR)) =
        (decode_tag(a).map(|t| t.0), decode_tag(b).map(|t| t.0))
    {
        let (sa, sb) = ((a & 0xFFFF_FFFF) as usize, (b & 0xFFFF_FFFF) as usize);
        if sa < arena.dedup_const_str_count && sb < arena.dedup_const_str_count {
            return false;
        }
        return sa < arena.strings_len
            && sb < arena.strings_len
            && arena.strings[sa] == arena.strings[sb];
    }
    if let (Some(ia), Some(ib)) = (arena.get_int(a), arena.get_int(b)) {
        return ia == ib;
    }
    if let (Some(ia), Some(fb)) = (arena.get_int(a), arena.get_float(b)) {
        return cmp_int_float_lua54(ia, fb) == Some(core::cmp::Ordering::Equal);
    }
    if let (Some(fa), Some(ib)) = (arena.get_float(a), arena.get_int(b)) {
        return cmp_int_float_lua54(ib, fa) == Some(core::cmp::Ordering::Equal);
    }
    if let (Some(fa), Some(fb)) = (arena.get_float(a), arena.get_float(b)) {
        return fa == fb;
    }
    false
}

#[inline]
pub(crate) fn compare_dyn_vals(arena: &GeneralHostArena, a: u64, b: u64) -> DynCmpResult {
    if let (Some(ia), Some(ib)) = (arena.get_int(a), arena.get_int(b)) {
        return DynCmpResult::Ordered(ia.cmp(&ib));
    }
    if let (Some(ia), Some(fb)) = (arena.get_int(a), arena.get_float(b)) {
        return cmp_int_float_lua54(ia, fb)
            .map_or(DynCmpResult::UnorderedNan, DynCmpResult::Ordered);
    }
    if let (Some(fa), Some(ib)) = (arena.get_float(a), arena.get_int(b)) {
        return cmp_int_float_lua54(ib, fa)
            .map(core::cmp::Ordering::reverse)
            .map_or(DynCmpResult::UnorderedNan, DynCmpResult::Ordered);
    }
    if let (Some(fa), Some(fb)) = (arena.get_float(a), arena.get_float(b)) {
        return fa.partial_cmp(&fb).map_or(DynCmpResult::UnorderedNan, DynCmpResult::Ordered);
    }
    if let (Some(sa), Some(sb)) = (arena.get_bytes(a), arena.get_bytes(b)) {
        return DynCmpResult::Ordered(sa.cmp(sb));
    }
    DynCmpResult::Incompatible
}

/// Return `true` iff `val` is a Lua 5.4 string or number (valid operand for `..` and `table.concat`).
#[inline]
pub(crate) fn is_string_or_number(arena: &GeneralHostArena, val: u64) -> bool {
    is_float(val)
        || is_unboxed_int(val)
        || matches!(decode_tag(val), Some((KIND_STR | KIND_BOXED_INT, _)))
        || arena.get_int(val).is_some()
}

/// Concatenate two values (`lhs .. rhs`) into a new `KIND_STR` in `arena.strings`.
pub(crate) extern "C" fn jit_gen_concat(
    ctx_ptr: *mut JitMutatorContext,
    lhs: u64,
    rhs: u64,
) -> u64 {
    if let Some(res) = try_concat_metamethod(ctx_ptr, lhs, rhs) {
        return res;
    }
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    match super::metatables::try_concat_strs_single_copy(arena, &[lhs, rhs]) {
        super::metatables::SingleCopyConcat::Ok(fast) => {
            ctx.sync_arena_descriptors(arena);
            return fast;
        }
        super::metatables::SingleCopyConcat::TooLarge => {
            return raise_dynamic_error(ctx, arena, super::ERR_RESULTING_STRING_TOO_LARGE);
        }
        super::metatables::SingleCopyConcat::Oom => {
            ctx.check_arena_oom(arena);
            return make_tagged(KIND_STR, 0);
        }
        super::metatables::SingleCopyConcat::Fallback => {}
    }
    let (h0, h1) = unpack_diag_pair(ctx.diag_hint);
    for (bad, hint) in [(lhs, h0), (rhs, h1)] {
        if !is_string_or_number(arena, bad) {
            let ty = dyn_val_diag_type_name(arena, bad);
            let sfx = format_diag_suffix(arena, hint);
            let msg = format!("attempt to concatenate a {ty} value{sfx}");
            return raise_dynamic_error(ctx, arena, msg);
        }
    }
    let max_bytes = arena.max_str_bytes();
    let is_vm = arena.is_vm_mode;
    let mut scratch = core::mem::take(&mut arena.fmt_scratch);
    scratch.clear();
    append_dyn_val_bytes(arena, lhs, &mut scratch);
    if is_vm {
        if scratch.len() > max_bytes {
            scratch.clear();
            arena.fmt_scratch = scratch;
            return raise_dynamic_error(ctx, arena, super::ERR_RESULTING_STRING_TOO_LARGE);
        }
        append_dyn_val_bytes(arena, rhs, &mut scratch);
        if scratch.len() > max_bytes {
            scratch.clear();
            arena.fmt_scratch = scratch;
            return raise_dynamic_error(ctx, arena, super::ERR_RESULTING_STRING_TOO_LARGE);
        }
    } else if scratch.len() < max_bytes {
        append_dyn_val_bytes(arena, rhs, &mut scratch);
        if scratch.len() > max_bytes {
            scratch.truncate(max_bytes);
        }
    }
    let res = arena.alloc_bytes(&scratch);
    arena.fmt_scratch = scratch;
    ctx.sync_arena_descriptors(arena);
    ctx.check_arena_oom(arena);
    res
}

#[inline]
pub(crate) fn update_ctx_table_cache(
    ctx: &mut JitMutatorContext,
    arena: &GeneralHostArena,
    tid: u32,
) {
    if (tid as usize) < arena.tables_len {
        if let Some(tbl) = arena.tables.get(tid as usize) {
            if tbl.metatable.is_none() {
                ctx.last_table_tag = make_tagged(KIND_TABLE, tid);
                ctx.last_table_array_ptr = tbl.array.as_ptr();
                ctx.last_table_array_len = arena.table_dense_len(tid) as usize;
                return;
            }
        }
    }
    ctx.last_table_tag = INVALID_CACHE_TAG;
    ctx.last_table_array_ptr = core::ptr::null();
    ctx.last_table_array_len = 0;
}

/// Allocate a new empty [`super::JitTable`].
pub(crate) extern "C" fn jit_gen_table_new(ctx_ptr: *mut JitMutatorContext) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let (tid, tagged) = arena.alloc_table();
    if tagged != DYN_NIL {
        update_ctx_table_cache(ctx, arena, tid);
    }
    ctx.sync_arena_descriptors(arena);
    ctx.check_arena_oom(arena);
    tagged
}

/// Maximum 1-based gap above `tbl.array.len()` promoted directly into `tbl.array` (padded with
/// `DYN_NIL` holes) on non-nil integer writes, keeping dense-with-small-holes tables (such as
/// sieves or 2-based arrays) out of `tbl.map` while keeping genuinely sparse keys in `tbl.map`.
const MAX_SPARSE_ARRAY_GROW_GAP: usize = 8;

/// Read `table[key]`, resolving string indexing (`("hello").sub` / `s["byte"]`) via `string.*`.
pub(crate) extern "C" fn jit_gen_table_get(
    ctx_ptr: *mut JitMutatorContext,
    table: u64,
    key: u64,
) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, host, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    if let Some((KIND_TABLE, tid)) = decode_tag(table) {
        if (tid as usize) >= arena.tables_len {
            return DYN_NIL;
        }
        if let Some(int_k) = decode_inline_int(key) {
            let tbl = &arena.tables[tid as usize];
            if let Some(u_idx) = crate::lua::seq_index::LuaSeqIndex::from_1based(int_k)
                .map(|s| s.zero_based())
                .filter(|&u| u < tbl.array.len())
            {
                let v = tbl.array[u_idx];
                if v != DYN_NIL {
                    return v;
                }
            }
            if !tbl.has_int_map_keys && tbl.metatable.is_none() {
                return DYN_NIL;
            }
        }
        if let Some((KIND_STR, sid)) = decode_tag(key) {
            arena.ensure_str_hash(sid);
            if let Some(pos) = arena.table_map_find_pos(tid, JitTableKey::Str(sid)) {
                let v = arena.tables[tid as usize].map[pos].val;
                if v != DYN_NIL {
                    if (sid as usize) < arena.dedup_const_str_count {
                        super::table_index::record_ctx_map_slot_hint(ctx, sid, pos);
                    }
                    return v;
                }
            }
            if let Some(mt_id) = arena.tables.get(tid as usize).and_then(|t| t.metatable) {
                return resolve_meta_index(ctx_ptr, table, mt_id, key);
            }
            return DYN_NIL;
        }
        update_ctx_table_cache(ctx, arena, tid);
        let raw = raw_table_get_val(arena, host, tid, key);
        if raw != DYN_NIL {
            return raw;
        }
        if let Some(mt_id) = arena.tables.get(tid as usize).and_then(|t| t.metatable) {
            return resolve_meta_index(ctx_ptr, table, mt_id, key);
        }
        return DYN_NIL;
    }
    if arena.get_bytes(table).is_some() {
        if let Some(mt_id) = get_metatable_id(arena, table) {
            return resolve_meta_index(ctx_ptr, table, mt_id, key);
        }
        if !arena.gc_state.string_metatable_explicit {
            return call_helpers::resolve_default_string_index(arena, host, key);
        }
    }
    if let Some(mt_id) = get_metatable_id(arena, table) {
        return resolve_meta_index(ctx_ptr, table, mt_id, key);
    }
    raise_index_error(ctx, arena, table)
}

/// Raise `"attempt to index a <type> value..."` with call-site diagnostic provenance.
pub(crate) fn raise_index_error(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    val: u64,
) -> u64 {
    let ty = dyn_val_diag_type_name(arena, val);
    let (h0, h1) = unpack_diag_pair(ctx.diag_hint);
    let k0 = h0 >> 28;
    let hint = if k0 == DIAG_METHOD || (k0 == DIAG_FIELD && h1 != 0) { h1 } else { h0 };
    let sfx = format_diag_suffix(arena, hint);
    raise_dynamic_error(ctx, arena, format!("attempt to index a {ty} value{sfx}"))
}

/// Write `table[key] = val`, honoring `__newindex` on tables, userdata, and typed metatables.
pub(crate) extern "C" fn jit_gen_table_set(
    ctx_ptr: *mut JitMutatorContext,
    table: u64,
    key: u64,
    val: u64,
) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return;
    };
    let Some((KIND_TABLE, orig_tid)) = decode_tag(table) else {
        if let Some(mt_id) = get_metatable_id(arena, table) {
            match resolve_non_table_newindex(ctx_ptr, table, mt_id, key, val) {
                Ok(Some(target_tid)) => {
                    // SAFETY: `ctx_ptr` remains valid after `__newindex` chain resolution.
                    if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
                        raw_table_set_val(ctx, arena, target_tid, key, val);
                    }
                    return;
                }
                Ok(None) => return,
                Err(()) => {}
            }
            // SAFETY: `ctx_ptr` remains valid when no `__newindex` metamethod was present.
            let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
                return;
            };
            let ty = dyn_val_diag_type_name(arena, table);
            let sfx = format_diag_suffix(arena, ctx.diag_hint as u32);
            let msg = format!("attempt to index a {ty} value{sfx}");
            let _ = raise_dynamic_error(ctx, arena, msg);
            return;
        }
        let ty = dyn_val_diag_type_name(arena, table);
        let sfx = format_diag_suffix(arena, ctx.diag_hint as u32);
        let msg = format!("attempt to index a {ty} value{sfx}");
        let _ = raise_dynamic_error(ctx, arena, msg);
        return;
    };
    if (orig_tid as usize) >= arena.tables_len {
        return;
    }
    let tbl = &arena.tables[orig_tid as usize];
    if (tbl.flags & TBL_FLAG_READONLY) != 0 {
        let _ = raise_dynamic_error(ctx, arena, "attempt to modify a read-only table");
        return;
    }
    if tbl.metatable.is_none() {
        raw_table_set_val(ctx, arena, orig_tid, key, val);
        return;
    }
    let Some(target_tid) = resolve_meta_newindex_target(ctx_ptr, orig_tid, key, val) else {
        return;
    };
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return;
    };
    raw_table_set_val(ctx, arena, target_tid, key, val);
}

fn try_raw_table_set_array(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    tid: u32,
    idx: i64,
    val: u64,
) -> bool {
    let Some(u_idx) = crate::lua::seq_index::LuaSeqIndex::from_1based(idx).map(|s| s.zero_based())
    else {
        return false;
    };
    let arr_len = arena.tables[tid as usize].array.len();
    if u_idx < arr_len {
        arena.mark_table_mutated(tid);
        let old_sparse = arena.tables[tid as usize].has_sparse_tail;
        let old_flags = arena.tables[tid as usize].flags;
        arena.write_table_array_elem(tid, u_idx, val);
        let filled_to_end = arena.tables[tid as usize].has_int_map_keys
            && (arena.table_dense_len(tid) as usize) == arr_len;
        if filled_to_end {
            promote_contiguous_int_map_keys(ctx, arena, tid);
        }
        let tbl = &arena.tables[tid as usize];
        if filled_to_end || tbl.has_sparse_tail != old_sparse || tbl.flags != old_flags {
            arena.sync_table_header(tid);
        }
        return true;
    }
    let max_items = arena.max_arena_items();
    if u_idx == arr_len {
        arena.mark_table_mutated(tid);
        if val != DYN_NIL {
            if arr_len >= max_items {
                arena.raise_arena_oom();
                ctx.check_arena_oom(arena);
                return true;
            }
            let has_int_keys = arena.tables[tid as usize].has_int_map_keys;
            if !has_int_keys {
                let doubled =
                    if arr_len == 0 { INITIAL_ARRAY_GROW_LEN } else { arr_len.saturating_mul(2) };
                let desired = doubled.min(max_items).max(u_idx + 1);
                let Some(new_len) = arena.reserve_table_array_len(tid, u_idx + 1, desired) else {
                    ctx.check_arena_oom(arena);
                    return true;
                };
                let tbl = &mut arena.tables[tid as usize];
                tbl.array.resize(new_len, DYN_NIL);
                tbl.array[u_idx] = val;
                arena.update_table_dense_len_on_write(tid, u_idx, val);
            } else {
                if arena.reserve_table_array_len(tid, arr_len + 1, arr_len + 1).is_none() {
                    ctx.check_arena_oom(arena);
                    return true;
                }
                arena.tables[tid as usize].array.push(val);
                arena.update_table_dense_len_on_write(tid, u_idx, val);
                promote_contiguous_int_map_keys(ctx, arena, tid);
            }
        }
        arena.sync_table_header(tid);
        return true;
    }
    if val != DYN_NIL
        && u_idx <= arr_len.saturating_add(MAX_SPARSE_ARRAY_GROW_GAP)
        && u_idx < max_items
    {
        arena.mark_table_mutated(tid);
        if arena.tables[tid as usize].has_int_map_keys {
            if arena.reserve_table_array_len(tid, u_idx + 1, u_idx + 1).is_none() {
                ctx.check_arena_oom(arena);
                return true;
            }
            for k_pos in (arr_len + 1)..=(u_idx + 1) {
                let existing = arena.table_map_remove_int_key(tid, k_pos as i64);
                let elem = if k_pos == u_idx + 1 { val } else { existing.unwrap_or(DYN_NIL) };
                let cur_n = arena.tables[tid as usize].array.len();
                arena.tables[tid as usize].array.push(elem);
                arena.update_table_dense_len_on_write(tid, cur_n, elem);
            }
            promote_contiguous_int_map_keys(ctx, arena, tid);
        } else {
            let desired = (u_idx + 1).max(arr_len.saturating_mul(2)).min(max_items);
            let Some(new_len) = arena.reserve_table_array_len(tid, u_idx + 1, desired) else {
                ctx.check_arena_oom(arena);
                return true;
            };
            let tbl = &mut arena.tables[tid as usize];
            tbl.array.resize(new_len, DYN_NIL);
            tbl.array[u_idx] = val;
            tbl.has_sparse_tail = true;
            tbl.array_high_water =
                tbl.array_high_water.max((u_idx + 1).min(u32::MAX as usize) as u32);
        }
        arena.sync_table_header(tid);
        return true;
    }
    false
}

fn promote_contiguous_int_map_keys(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    tid: u32,
) {
    if !arena.tables[tid as usize].has_int_map_keys {
        return;
    }
    while let Some(mv) =
        arena.table_map_remove_int_key(tid, (arena.tables[tid as usize].array.len() as i64) + 1)
    {
        let old_n = arena.tables[tid as usize].array.len();
        if old_n >= arena.max_arena_items() {
            arena.raise_arena_oom();
            ctx.check_arena_oom(arena);
            break;
        }
        if arena.reserve_table_array_len(tid, old_n + 1, old_n + 1).is_none() {
            ctx.check_arena_oom(arena);
            break;
        }
        arena.tables[tid as usize].array.push(mv);
        arena.update_table_dense_len_on_write(tid, old_n, mv);
    }
}

/// Perform a raw table set `arena.tables[tid][key] = val` without invoking `__newindex`.
pub(crate) fn raw_table_set_val(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    tid: u32,
    key: u64,
    val: u64,
) {
    if (tid as usize) >= arena.tables_len {
        return;
    }
    if (arena.tables[tid as usize].flags & TBL_FLAG_READONLY) != 0 {
        let _ = raise_dynamic_error(ctx, arena, "attempt to modify a read-only table");
        return;
    }
    if let Some(int_k) = decode_inline_int(key) {
        if try_raw_table_set_array(ctx, arena, tid, int_k, val) {
            return;
        }
    }
    let Some(tkey) = val_to_table_key(arena, key) else {
        let msg = if key == DYN_NIL { "table index is nil" } else { "table index is NaN" };
        let _ = raise_dynamic_error(ctx, arena, msg);
        return;
    };
    if let JitTableKey::Int(idx) = tkey {
        if try_raw_table_set_array(ctx, arena, tid, idx, val) {
            return;
        }
    }
    let (pos_opt, _) = arena.table_map_set_with_pos(tid, tkey, val);
    super::runtime_builtins::env_and_loader::mark_env_table_dirty(ctx, arena, tid, tkey);
    if let JitTableKey::Str(sid) = tkey {
        arena.update_table_mm_cache(tid, sid, val);
        if let Some(pos) = pos_opt {
            if (sid as usize) < arena.dedup_const_str_count {
                super::table_index::record_ctx_map_slot_hint(ctx, sid, pos);
            }
        }
    }
    if ctx.last_table_tag == make_tagged(KIND_TABLE, tid) {
        update_ctx_table_cache(ctx, arena, tid);
    }
    ctx.check_arena_oom(arena);
}
