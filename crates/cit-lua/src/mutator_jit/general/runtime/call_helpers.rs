//! Buffer byte accessors, string-method resolution, ISO Lua 5.4 numeric `for` preparation,
//! upvalue/argument/multi-return accessors, and caught-error extraction for [`super::calls`].

use super::super::fast_types::{BUILTIN_CLOSURE_BIT, MULTI_RET_MANY, TWO_POW_63_F64};
use super::super::runtime_builtins::GeneralBuiltin;
use super::super::{
    encode_f64, encode_inline_int, make_tagged, parse_lua_float_str, parse_lua_int_str,
    GeneralHostArena, DYN_NIL, KIND_CLOSURE, KIND_TABLE,
};
use super::{ctx_and_arena, jit_gen_table_get, jit_gen_table_set, raise_dynamic_error};
use crate::jit::mutator_jit::JitMutatorContext;

/// Resolve a field name on a Lua `string` value via the standard Lua 5.4 `string` library.
#[inline]
#[must_use]
pub(crate) fn resolve_string_lib_method(name: &[u8]) -> Option<u64> {
    let builtin = match name {
        b"byte" => GeneralBuiltin::StringByte,
        b"char" => GeneralBuiltin::StringChar,
        b"dump" => GeneralBuiltin::StringDump,
        b"find" => GeneralBuiltin::StringFind,
        b"format" => GeneralBuiltin::StringFormat,
        b"gmatch" => GeneralBuiltin::StringGmatch,
        b"gsub" => GeneralBuiltin::StringGsub,
        b"len" => GeneralBuiltin::StringLen,
        b"lower" => GeneralBuiltin::StringLower,
        b"match" => GeneralBuiltin::StringMatch,
        b"pack" => GeneralBuiltin::StringPack,
        b"packsize" => GeneralBuiltin::StringPacksize,
        b"rep" => GeneralBuiltin::StringRep,
        b"reverse" => GeneralBuiltin::StringReverse,
        b"sub" => GeneralBuiltin::StringSub,
        b"unpack" => GeneralBuiltin::StringUnpack,
        b"upper" => GeneralBuiltin::StringUpper,
        _ => return None,
    };
    Some(make_tagged(KIND_CLOSURE, BUILTIN_CLOSURE_BIT | (builtin as u32)))
}

/// Resolve `str_val[key]` under the default (non-`debug.setmetatable`-replaced) string metatable,
/// consulting the live `string` table whenever `ENV_DIRTY_STRING` is set or `key` is a user-added
/// field on `string` (e.g. `function string:custom() ... end`).
pub(crate) fn resolve_default_string_index(
    arena: &mut GeneralHostArena,
    host: &crate::jit::mutator_jit::HostBufferContext<'_>,
    key: u64,
) -> u64 {
    use super::super::fast_types::ENV_DIRTY_STRING;
    const STDLIB_STRING_IDX: usize = 0;
    let dirty_str = (arena.env_dirty_mask & ENV_DIRTY_STRING) != 0;
    if !dirty_str {
        if let Some(kbytes) = arena.get_bytes(key) {
            if let Some(fn_val) = resolve_string_lib_method(kbytes) {
                return fn_val;
            }
        }
    }
    if let Some(str_tid) = arena.stdlib_tables.get(STDLIB_STRING_IDX).and_then(|&o| o) {
        let found = super::super::metatables::raw_table_get_val(arena, host, str_tid, key);
        if found != DYN_NIL || dirty_str {
            return found;
        }
    }
    if let Some(kbytes) = arena.get_bytes(key) {
        if let Some(fn_val) = resolve_string_lib_method(kbytes) {
            return fn_val;
        }
    }
    DYN_NIL
}

/// Returns `true` if `val` is a primitive Lua number (`int48`, `boxed_int`, or `f64`).
#[inline]
pub(super) fn is_primitive_number(arena: &GeneralHostArena, val: u64) -> bool {
    arena.get_int(val).is_some() || arena.get_float(val).is_some()
}

/// Evaluate primitive numeric or coerced-string binary arithmetic (`op_code 0..=6`).
pub(super) fn eval_numeric_binary_arith(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    op_code: u64,
    lhs: u64,
    rhs: u64,
) -> Option<u64> {
    if op_code != 3 && op_code != 6 {
        if let (Some(li), Some(ri)) =
            (arena.get_or_coerce_str_int(lhs), arena.get_or_coerce_str_int(rhs))
        {
            let int_res = match op_code {
                0 => arena.alloc_int(li.wrapping_add(ri)),
                1 => arena.alloc_int(li.wrapping_sub(ri)),
                2 => arena.alloc_int(li.wrapping_mul(ri)),
                4 => {
                    if ri == 0 {
                        return Some(raise_dynamic_error(ctx, arena, "attempt to divide by zero"));
                    }
                    let q = if ri == -1 {
                        li.wrapping_neg()
                    } else {
                        let (d, r) = (li / ri, li % ri);
                        if r != 0 && (r ^ ri) < 0 {
                            d - 1
                        } else {
                            d
                        }
                    };
                    arena.alloc_int(q)
                }
                5 => {
                    if ri == 0 {
                        return Some(raise_dynamic_error(ctx, arena, "attempt to perform 'n%0'"));
                    }
                    let r = if ri == -1 {
                        0
                    } else {
                        let rem = li % ri;
                        if rem != 0 && (rem ^ ri) < 0 {
                            rem + ri
                        } else {
                            rem
                        }
                    };
                    arena.alloc_int(r)
                }
                _ => DYN_NIL,
            };
            ctx.check_arena_oom(arena);
            return Some(int_res);
        }
    }
    let (lf, rf) = (arena.get_number_as_f64(lhs)?, arena.get_number_as_f64(rhs)?);
    let res = match op_code {
        0 => lf + rf,
        1 => lf - rf,
        2 => lf * rf,
        3 => lf / rf,
        4 => (lf / rf).floor(),
        5 => {
            let mut m = lf % rf;
            if (m > 0.0 && rf < 0.0) || (m < 0.0 && rf > 0.0) {
                m += rf;
            }
            m
        }
        6 => lf.powf(rf),
        _ => 0.0,
    };
    Some(encode_f64(res))
}

/// Evaluate Lua 5.4 `lstrlib.c` string arithmetic metamethods (`__add`..`__unm`, `op_code 0..=7`).
pub(crate) fn eval_string_arith_mm(
    ctx_ptr: *mut JitMutatorContext,
    op_code: u64,
    args: &[u64],
) -> u64 {
    const ARITH_MM_NAMES: [(&[u8], &str); 8] = [
        (b"__add", "add"),
        (b"__sub", "sub"),
        (b"__mul", "mul"),
        (b"__div", "div"),
        (b"__idiv", "idiv"),
        (b"__mod", "mod"),
        (b"__pow", "pow"),
        (b"__unm", "unm"),
    ];
    let lhs = args.first().copied().unwrap_or(DYN_NIL);
    let rhs = args.get(1).copied().unwrap_or(if op_code == 7 { lhs } else { DYN_NIL });
    let try_rhs_mm = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        if op_code == 7 {
            if let Some(i) = arena.get_or_coerce_str_int(lhs) {
                let r = arena.alloc_int(i.wrapping_neg());
                ctx.check_arena_oom(arena);
                return r;
            }
            if let Some(f) = arena.get_number_as_f64(lhs) {
                let r = arena.alloc_float(-f);
                ctx.check_arena_oom(arena);
                return r;
            }
        } else if let Some(res) = eval_numeric_binary_arith(ctx, arena, op_code, lhs, rhs) {
            return res;
        }
        let Some(&(mm_key, mm_short)) = ARITH_MM_NAMES.get(op_code as usize) else {
            return DYN_NIL;
        };
        let rhs_is_str = matches!(super::super::decode_tag(rhs), Some((super::super::KIND_STR, _)));
        let rhs_mm = (!rhs_is_str)
            .then(|| super::super::metatables::get_metamethod(arena, rhs, mm_key))
            .flatten();
        match rhs_mm {
            Some(mm) => Some((mm, mm_short)),
            None => {
                let t1 = super::dyn_val_type_name(arena, lhs);
                let t2 = super::dyn_val_type_name(arena, rhs);
                return raise_dynamic_error(
                    ctx,
                    arena,
                    format!("attempt to {mm_short} a '{t1}' with a '{t2}'"),
                );
            }
        }
    };
    if let Some((mm, mm_short)) = try_rhs_mm {
        super::super::coroutines::adjust_running_coro_non_yieldable(ctx_ptr, 1);
        let res =
            super::super::metatables::invoke_metamethod_named(ctx_ptr, mm, mm_short, &[lhs, rhs]);
        super::super::coroutines::adjust_running_coro_non_yieldable(ctx_ptr, -1);
        return res;
    }
    DYN_NIL
}

/// Read `buf[key]` for Tier-A/Tier-B mutator parity (supporting integer byte index, string lib
/// method resolution, `ByteTable`, and custom `LuaValue` arguments).
pub(crate) extern "C" fn jit_gen_buf_get(ctx_ptr: *mut JitMutatorContext, key: u64) -> u64 {
    let custom_or_tbl = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        let Some((_ctx, host, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        if let Some(cv) = arena.custom_input_val {
            Some(cv)
        } else if let Some(tid) = arena.buf_table_id {
            Some(make_tagged(KIND_TABLE, tid))
        } else {
            if let Some(idx) = arena.get_int(key) {
                let bytes = match arena.current_buf_str_id {
                    Some(sid) => arena.try_str_bytes(sid).unwrap_or(host.buf.as_slice()),
                    None => host.buf.as_slice(),
                };
                if let Some(u_idx) = idx.checked_sub(1).and_then(|v| usize::try_from(v).ok()) {
                    if let Some(&b) = bytes.get(u_idx) {
                        return encode_inline_int(i64::from(b));
                    }
                }
                return DYN_NIL;
            }
            if let Some(kbytes) = arena.get_bytes(key) {
                if let Some(fn_val) = resolve_string_lib_method(kbytes) {
                    return fn_val;
                }
            }
            return DYN_NIL;
        }
    };
    if let Some(target) = custom_or_tbl {
        return jit_gen_table_get(ctx_ptr, target, key);
    }
    DYN_NIL
}

/// Mutate `buf[key] = val` when targeting the mutator buffer parameter (`VarBinding::Buf`),
/// raising `"attempt to index a string value"` on non-integer keys/values or custom string args.
pub(crate) extern "C" fn jit_gen_buf_set_byte(ctx_ptr: *mut JitMutatorContext, key: u64, val: u64) {
    let delegate_tbl = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        let Some((ctx, host, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return;
        };
        if let Some(cv) = arena.custom_input_val {
            Some(cv)
        } else if let Some(tid) = arena.buf_table_id {
            Some(make_tagged(KIND_TABLE, tid))
        } else {
            arena.flush_pending_buf_to_host(ctx, host);
            let (Some(idx), Some(bval)) = (arena.get_int(key), arena.get_int(val)) else {
                let _ = raise_dynamic_error(ctx, arena, "attempt to index a string value");
                return;
            };
            let nb = (bval & 0xFF) as u8;
            if idx == (host.buf.len() as i64) + 1 && host.buf.len() < ctx.max_size {
                host.buf.push(nb);
                arena.current_buf_str_id = None;
                ctx.mutated = 1;
                ctx.buf_len = host.buf.len();
                ctx.buf_ptr = host.buf.as_mut_ptr();
                ctx.sync_arena_descriptors(arena);
            } else if let Some(u_idx) = idx.checked_sub(1).and_then(|v| usize::try_from(v).ok()) {
                if let Some(slot) = host.buf.get_mut(u_idx) {
                    if *slot != nb {
                        *slot = nb;
                        arena.current_buf_str_id = None;
                        ctx.mutated = 1;
                        ctx.sync_arena_descriptors(arena);
                    }
                }
            }
            return;
        }
    };
    if let Some(tbl) = delegate_tbl {
        jit_gen_table_set(ctx_ptr, tbl, key, val);
    }
}

/// Leaf byte-equality helper for dynamic `KIND_STR(sid) == ConstStr(cid)` with equal lengths `> 8`.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) extern "C" fn jit_gen_str_eq_const(
    ctx_ptr: *mut JitMutatorContext,
    sid: u64,
    cid: u64,
) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((_, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return 0;
    };
    let (sa, sb) = (sid as usize, cid as usize);
    if sa < arena.strings_len && sb < arena.strings_len && arena.strings[sa] == arena.strings[sb] {
        1
    } else {
        0
    }
}

#[derive(Clone, Copy)]
enum ForNum {
    Int(i64),
    Float(f64),
}

impl ForNum {
    #[inline]
    fn as_f64(self) -> f64 {
        match self {
            Self::Int(i) => i as f64,
            Self::Float(f) => f,
        }
    }
}

#[inline]
fn parse_for_num(arena: &GeneralHostArena, v: u64) -> Option<ForNum> {
    if let Some(i) = arena.get_int(v) {
        return Some(ForNum::Int(i));
    }
    if let Some(f) = arena.get_float(v) {
        return Some(ForNum::Float(f));
    }
    let bytes = arena.get_bytes(v)?;
    let s = core::str::from_utf8(bytes).ok()?;
    if let Some(i) = parse_lua_int_str(s) {
        return Some(ForNum::Int(i));
    }
    parse_lua_float_str(s).map(ForNum::Float)
}

/// Prepare an ISO Lua 5.4 numeric `for` loop directly into `ctx.forprep_scratch` (`[u64; 3]`),
/// avoiding stack-slot address passing for WebAssembly JIT codegen.
#[cfg(feature = "jit")]
pub(crate) extern "C" fn jit_gen_forprep_ctx(
    ctx_ptr: *mut JitMutatorContext,
    start_v: u64,
    end_v: u64,
    step_v: u64,
) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some(out_ptr) = (unsafe { ctx_ptr.as_mut().map(|c| c.forprep_scratch.as_mut_ptr()) })
    else {
        return 0;
    };
    jit_gen_forprep(ctx_ptr, start_v, end_v, step_v, out_ptr)
}

/// Prepare an ISO Lua 5.4 numeric `for` loop into `out_state` (`[u64; 3]`):
/// - returns `0`: loop runs `0` iterations (or raised a runtime error on `ctx.status`),
/// - returns `1`: integer loop (`out = [init_i64, step_i64, remaining_steps_u64]`),
/// - returns `2`: float loop (`out = [init_f64_bits, limit_f64_bits, step_f64_bits]`).
pub(crate) extern "C" fn jit_gen_forprep(
    ctx_ptr: *mut JitMutatorContext,
    start_v: u64,
    end_v: u64,
    step_v: u64,
    out_ptr: *mut u64,
) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return 0;
    };
    let Some(n_init) = parse_for_num(arena, start_v) else {
        let got = super::dyn_val_diag_type_name(arena, start_v);
        let msg = format!("bad 'for' initial value (number expected, got {got})");
        let _ = raise_dynamic_error(ctx, arena, msg);
        return 0;
    };
    let Some(n_limit) = parse_for_num(arena, end_v) else {
        let got = super::dyn_val_diag_type_name(arena, end_v);
        let msg = format!("bad 'for' limit (number expected, got {got})");
        let _ = raise_dynamic_error(ctx, arena, msg);
        return 0;
    };
    let Some(n_step) = parse_for_num(arena, step_v) else {
        let got = super::dyn_val_diag_type_name(arena, step_v);
        let msg = format!("bad 'for' step (number expected, got {got})");
        let _ = raise_dynamic_error(ctx, arena, msg);
        return 0;
    };
    if let (ForNum::Int(init), ForNum::Int(step)) = (n_init, n_step) {
        if step == 0 {
            let _ = raise_dynamic_error(ctx, arena, "'for' step is zero");
            return 0;
        }
        let ilimit = match n_limit {
            ForNum::Int(l) => l,
            ForNum::Float(lf) => {
                if lf.is_nan() {
                    return 0;
                }
                if step > 0 {
                    let fl = lf.floor();
                    if fl < (i64::MIN as f64) {
                        return 0;
                    }
                    if fl >= TWO_POW_63_F64 {
                        i64::MAX
                    } else {
                        fl as i64
                    }
                } else {
                    let cl = lf.ceil();
                    if cl >= TWO_POW_63_F64 {
                        return 0;
                    }
                    if cl < (i64::MIN as f64) {
                        i64::MIN
                    } else {
                        cl as i64
                    }
                }
            }
        };
        if (step > 0 && init > ilimit) || (step < 0 && init < ilimit) {
            return 0;
        }
        let rem = if step > 0 {
            (ilimit as u64).wrapping_sub(init as u64) / (step as u64)
        } else {
            (init as u64).wrapping_sub(ilimit as u64) / step.unsigned_abs()
        };
        // SAFETY: `out_ptr` points to a 24-byte aligned Cranelift stack slot.
        unsafe {
            *out_ptr = init as u64;
            *out_ptr.add(1) = step as u64;
            *out_ptr.add(2) = rem;
        }
        let tick =
            (ctx.hook_mask & super::super::runtime_builtins::debug_hooks::HOOK_MASK_COUNT) != 0;
        let _ = (ctx, arena);
        if tick {
            super::super::runtime_builtins::debug_hooks::jit_gen_tick_count_hook_forprep(ctx_ptr);
        }
        return 1;
    }
    let (fi, fl, fs) = (n_init.as_f64(), n_limit.as_f64(), n_step.as_f64());
    if fs == 0.0 {
        let _ = raise_dynamic_error(ctx, arena, "'for' step is zero");
        return 0;
    }
    let enters = if fs > 0.0 { fi <= fl } else { fs < 0.0 && fi >= fl };
    if !enters {
        return 0;
    }
    // SAFETY: `out_ptr` points to a 24-byte aligned Cranelift stack slot.
    unsafe {
        *out_ptr = encode_f64(fi);
        *out_ptr.add(1) = fl.to_bits();
        *out_ptr.add(2) = fs.to_bits();
    }
    let tick = (ctx.hook_mask & super::super::runtime_builtins::debug_hooks::HOOK_MASK_COUNT) != 0;
    let _ = (ctx, arena);
    if tick {
        super::super::runtime_builtins::debug_hooks::jit_gen_tick_count_hook_forprep(ctx_ptr);
    }
    2
}

/// Extract a caught runtime error object (`error(obj)` verbatim, or allocated error message string).
#[inline]
pub(crate) fn take_caught_error_val(arena: &mut GeneralHostArena, fallback: &[u8]) -> u64 {
    arena.oom_raised = false;
    if let Some(ev) = arena.dynamic_error_val.take() {
        arena.dynamic_error.clear();
        return ev;
    }
    if arena.dynamic_error.is_empty() {
        return arena.alloc_caught_error_bytes(fallback);
    }
    let mut scratch = core::mem::take(&mut arena.fmt_scratch);
    scratch.clear();
    scratch.extend_from_slice(arena.dynamic_error.as_bytes());
    arena.dynamic_error.clear();
    let v = arena.alloc_caught_error_bytes(&scratch);
    arena.fmt_scratch = scratch;
    v
}

/// Read upvalue cell `upval_id`.
pub(crate) extern "C" fn jit_gen_upval_get(ctx_ptr: *mut JitMutatorContext, upval_id: u64) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((_, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let Some(&cell) = arena.upval_remap.get(upval_id as usize) else {
        return DYN_NIL;
    };
    arena.upvalues.get(cell as usize).copied().unwrap_or(DYN_NIL)
}

/// Write upvalue cell `upval_id`.
pub(crate) extern "C" fn jit_gen_upval_set(
    ctx_ptr: *mut JitMutatorContext,
    upval_id: u64,
    val: u64,
) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((_, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return;
    };
    let Some(&cell) = arena.upval_remap.get(upval_id as usize) else {
        return;
    };
    if let Some(slot) = arena.upvalues.get_mut(cell as usize) {
        *slot = val;
    }
}

/// Push an argument onto `arena.call_args` before invoking a Lua function or builtin.
pub(crate) extern "C" fn jit_gen_push_arg(ctx_ptr: *mut JitMutatorContext, val: u64) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((_, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return;
    };
    arena.call_args.push(val);
}

/// Read secondary return value `idx` (`0` = 2nd return value) from `multi_rets`.
pub(crate) extern "C" fn jit_gen_get_multi_ret(ctx_ptr: *mut JitMutatorContext, idx: u64) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    if ctx.multi_rets_dirty != MULTI_RET_MANY {
        return DYN_NIL;
    }
    arena.multi_rets.get(idx as usize).copied().unwrap_or(DYN_NIL)
}

/// Store a secondary return value before returning from a multi-return Lua function.
pub(crate) extern "C" fn jit_gen_push_multi_ret(
    ctx_ptr: *mut JitMutatorContext,
    clear_first: u64,
    val: u64,
) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return;
    };
    if clear_first != 0 || ctx.multi_rets_dirty != MULTI_RET_MANY {
        arena.multi_rets.clear();
    }
    arena.multi_rets.push(val);
    ctx.multi_rets_dirty = MULTI_RET_MANY;
}

/// Read argument `param_idx` for a call frame starting at `args_base` with `nargs` arguments.
pub(crate) extern "C" fn jit_gen_get_arg(
    ctx_ptr: *mut JitMutatorContext,
    args_base: u64,
    nargs: u64,
    param_idx: u64,
) -> u64 {
    if param_idx >= nargs {
        return DYN_NIL;
    }
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((_, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    arena.call_args.get((args_base + param_idx) as usize).copied().unwrap_or(DYN_NIL)
}

/// Root a live intermediate JIT expression value in `arena.gc_state.c_temp_args` across a
/// potentially GC-triggering sibling sub-expression evaluation.
#[cfg(feature = "jit")]
pub(crate) extern "C" fn jit_gen_temp_root_push(ctx_ptr: *mut JitMutatorContext, val: u64) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    if let Some((_, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
        arena.gc_state.c_temp_args.push(val);
    }
}

/// Pop `count` temporary GC roots previously pushed by [`jit_gen_temp_root_push`].
#[cfg(feature = "jit")]
pub(crate) extern "C" fn jit_gen_temp_root_pop(ctx_ptr: *mut JitMutatorContext, count: u64) {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    if let Some((_, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
        let new_len = arena.gc_state.c_temp_args.len().saturating_sub(count as usize);
        arena.gc_state.c_temp_args.truncate(new_len);
    }
}
