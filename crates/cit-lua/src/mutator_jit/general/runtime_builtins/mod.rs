//! Standard library (`table.*`, `math.*`, `bit32.*`, `tonumber`, `tostring`, `type`, `select`,
//! `rawget`/`rawset`/`rawequal`/`rawlen`, `next`, `assert`, `error`, `pcall`) runtime dispatchers
//! for `boajit::jit::mutator_jit::general`.

pub(crate) mod binary_chunk;
mod builtin_ids;
pub(crate) mod debug_gc;
pub(crate) mod debug_hooks;
pub(crate) mod debug_info;
pub(crate) mod debug_locals;
pub(crate) mod env_and_loader;
pub(crate) mod env_override;
pub(crate) mod io_lib;
mod math_bit32;
pub(crate) mod os_lib;
pub(crate) mod table_meta;
pub(crate) mod table_ops;
mod table_sort;

pub use self::builtin_ids::GeneralBuiltin;
pub use self::env_and_loader::VmModuleRuntime;

pub(crate) use self::math_bit32::{cmp_int_float_lua54, DynCmpResult};
use self::math_bit32::{dispatch_bit32_builtin, dispatch_math_builtin};
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) use self::math_bit32::{
    jit_gen_f64_cos, jit_gen_f64_exp, jit_gen_f64_sin, jit_gen_f64_tan,
};
use self::table_meta::{dispatch_table_builtin_ctx, opt_integer_arg};
use self::table_sort::{exec_table_sort, exec_table_sort_slice};
use super::fast_types::TBL_FLAG_READONLY;
use super::runtime::{
    coerce_to_int, ctx_and_arena, dyn_val_type_name, dyn_vals_equal, format_dyn_val_bytes,
    jit_gen_pcall, raise_dynamic_error, raw_table_set_val,
};
use super::{
    decode_dyn, decode_tag, is_truthy, DecodedDynVal, GeneralHostArena,
    DYNAMIC_ERROR_CODE_SENTINEL, DYN_FALSE, DYN_NIL, DYN_TRUE, KIND_BOOL, KIND_BOXED_INT,
    KIND_CLOSURE, KIND_NIL, KIND_STR, KIND_TABLE, KIND_THREAD, KIND_USERDATA,
};
use crate::jit::mutator_jit::{
    JitMutatorContext, JIT_STATUS_RUNTIME_ERROR, SPLITMIX_GAMMA, SPLITMIX_MUL1, SPLITMIX_MUL2,
};

#[inline]
pub(crate) fn next_splitmix_u64(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_add(SPLITMIX_GAMMA);
    let mut z = *seed;
    z = (z ^ (z >> 30)).wrapping_mul(SPLITMIX_MUL1);
    z = (z ^ (z >> 27)).wrapping_mul(SPLITMIX_MUL2);
    z ^ (z >> 31)
}

/// Dispatch a builtin call with up to 4 arguments passed directly in SysV64 registers (`RDX..R9`),
/// where `packed_id_nargs` encodes `((nargs as u64) << 32) | (builtin_id & 0xFFFF_FFFF)`.
pub(crate) extern "C" fn jit_gen_builtin_call_reg(
    ctx_ptr: *mut JitMutatorContext,
    packed_id_nargs: u64,
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
) -> u64 {
    dispatch_builtin_call_reg_inner(ctx_ptr, packed_id_nargs, [a0, a1, a2, a3], true)
}

/// Direct first-class builtin call (`BUILTIN_CLOSURE_BIT`) bypassing `_G` override lookup.
pub(crate) fn jit_gen_builtin_call_direct_reg(
    ctx_ptr: *mut JitMutatorContext,
    packed_id_nargs: u64,
    reg_args: [u64; 4],
) -> u64 {
    dispatch_builtin_call_reg_inner(ctx_ptr, packed_id_nargs, reg_args, false)
}

#[inline]
const fn is_internal_cit_builtin(id: u64) -> bool {
    matches!(id, 190..=193 | 210..=212)
}

const PIN_GC_TAG_START: u64 = super::make_tagged(super::KIND_BOXED_INT, 0);
const PIN_GC_TAG_LEN: u64 = super::INT48_PREFIX_VAL - PIN_GC_TAG_START;

/// RAII guard pinning transient `DynVal` arguments in `arena.gc_state.c_temp_args` across re-entrant
/// builtin executions (`string.gsub`, `xpcall`, `table.sort`, debug hooks, etc.).
pub(crate) struct TempArgsPinGuard {
    ctx_ptr: *mut JitMutatorContext,
    saved_len: usize,
    active: bool,
}

impl TempArgsPinGuard {
    #[inline]
    pub(crate) fn pin(ctx_ptr: *mut JitMutatorContext, vals: &[u64]) -> Self {
        if !vals.iter().any(|&v| v.wrapping_sub(PIN_GC_TAG_START) < PIN_GC_TAG_LEN) {
            return Self { ctx_ptr, saved_len: 0, active: false };
        }
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this invocation.
        if let Some((_, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
            let saved_len = arena.gc_state.c_temp_args.len();
            arena.gc_state.c_temp_args.extend_from_slice(vals);
            Self { ctx_ptr, saved_len, active: true }
        } else {
            Self { ctx_ptr, saved_len: 0, active: false }
        }
    }

    /// Open a LIFO stack-restore scope on `arena.gc_state.c_temp_args` for incremental pinning.
    #[inline]
    pub(crate) fn scope(ctx_ptr: *mut JitMutatorContext) -> Self {
        Self { ctx_ptr, saved_len: 0, active: false }
    }

    /// Pin `val` into this scope when it carries a GC-managed heap tag.
    #[inline]
    pub(crate) fn push_if_heap(&mut self, val: u64) {
        if val.wrapping_sub(PIN_GC_TAG_START) >= PIN_GC_TAG_LEN {
            return;
        }
        // SAFETY: `self.ctx_ptr` points to the live stack `JitMutatorContext` for this invocation.
        if let Some((_, _, arena)) = unsafe { ctx_and_arena(self.ctx_ptr) } {
            if !self.active {
                self.saved_len = arena.gc_state.c_temp_args.len();
                self.active = true;
            }
            arena.gc_state.c_temp_args.push(val);
        }
    }
}

impl Drop for TempArgsPinGuard {
    #[inline]
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        // SAFETY: `ctx_ptr` remains valid for the active call frame when unwinding/returning.
        if let Some((_, _, arena)) = unsafe { ctx_and_arena(self.ctx_ptr) } {
            if arena.gc_state.c_temp_args.len() > self.saved_len {
                arena.gc_state.c_temp_args.truncate(self.saved_len);
            }
        }
    }
}

fn dispatch_builtin_call_reg_inner(
    ctx_ptr: *mut JitMutatorContext,
    packed_id_nargs: u64,
    reg_args: [u64; 4],
    check_env_override: bool,
) -> u64 {
    let builtin_id = packed_id_nargs & 0xffff_ffff;
    let nargs = ((packed_id_nargs >> 32) as usize).min(4);
    let args = &reg_args[..nargs];
    let _arg_pin = if builtin_id != GeneralBuiltin::CoroutineYield as u64 {
        Some(TempArgsPinGuard::pin(ctx_ptr, args))
    } else {
        None
    };
    let override_fn = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        let ov = if check_env_override && arena.env_dirty_mask != 0 {
            env_and_loader::lookup_overridden_builtin(arena, builtin_id)
        } else {
            None
        };
        if ov.is_none()
            && arena.strict_sandbox
            && GeneralBuiltin::is_blocked_in_strict_sandbox(builtin_id)
        {
            arena.multi_rets.clear();
            ctx.multi_rets_dirty = 0;
            return raise_dynamic_error(ctx, arena, "builtin disabled in strict_sandbox mode");
        }
        if ov.is_none() && builtin_id != GeneralBuiltin::SaveRets as u64 {
            arena.multi_rets.clear();
            ctx.multi_rets_dirty = 0;
        }
        ov
    };
    if let Some(ov) = override_fn {
        return env_and_loader::invoke_overridden_builtin(ctx_ptr, ov, args);
    }
    let want_c_hook = check_env_override && !is_internal_cit_builtin(builtin_id) && {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        let hm = unsafe { ctx_ptr.as_ref().map_or(0, |c| c.hook_mask) };
        (hm & (debug_hooks::HOOK_MASK_CALL | debug_hooks::HOOK_MASK_RET)) != 0
            || builtin_id == GeneralBuiltin::DebugSethook as u64
    };
    if want_c_hook {
        return debug_hooks::run_hooked_c_builtin(ctx_ptr, builtin_id, args, |cp| {
            if builtin_id == GeneralBuiltin::TableSort as u64 {
                let r = exec_table_sort_slice(cp, args);
                // SAFETY: `cp` points to the live stack `JitMutatorContext`.
                if let Some((ctx, _, _)) = unsafe { ctx_and_arena(cp) } {
                    ctx.multi_rets_dirty = super::MULTI_RET_ZERO;
                }
                r
            } else if builtin_id >= 70 {
                super::runtime_strings::dispatch_string_or_luafl_builtin(cp, builtin_id, args)
            } else {
                dispatch_core_or_lib_builtin(cp, builtin_id, args)
            }
        });
    }
    let out = if builtin_id == GeneralBuiltin::TableSort as u64 {
        let out = exec_table_sort_slice(ctx_ptr, args);
        // SAFETY: `ctx_ptr` remains valid after `exec_table_sort_slice` on the same JIT call frame.
        if let Some((ctx, _, _)) = unsafe { ctx_and_arena(ctx_ptr) } {
            ctx.multi_rets_dirty = super::MULTI_RET_ZERO;
        }
        out
    } else if builtin_id >= 70 {
        super::runtime_strings::dispatch_string_or_luafl_builtin(ctx_ptr, builtin_id, args)
    } else {
        dispatch_core_or_lib_builtin(ctx_ptr, builtin_id, args)
    };
    // SAFETY: `ctx_ptr` remains valid after builtin dispatch on the same JIT call frame.
    if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
        if !arena.multi_rets.is_empty() {
            ctx.multi_rets_dirty = super::MULTI_RET_MANY;
        } else if ctx.multi_rets_dirty != super::MULTI_RET_ZERO {
            ctx.multi_rets_dirty = super::MULTI_RET_ONE;
        }
        ctx.sync_arena_descriptors(arena);
        ctx.check_arena_oom(arena);
    }
    out
}

/// Dispatch a builtin call whose `nargs` arguments have been pushed onto `arena.call_args`.
pub(crate) extern "C" fn jit_gen_builtin_call(
    ctx_ptr: *mut JitMutatorContext,
    builtin_id: u64,
    nargs: u64,
) -> u64 {
    dispatch_builtin_call_stack_inner(ctx_ptr, builtin_id, nargs, true)
}

/// Direct first-class stack builtin call (`BUILTIN_CLOSURE_BIT`) bypassing `_G` override lookup.
pub(crate) fn jit_gen_builtin_call_direct(
    ctx_ptr: *mut JitMutatorContext,
    builtin_id: u64,
    nargs: u64,
) -> u64 {
    dispatch_builtin_call_stack_inner(ctx_ptr, builtin_id, nargs, false)
}

fn dispatch_builtin_call_stack_inner(
    ctx_ptr: *mut JitMutatorContext,
    builtin_id: u64,
    nargs: u64,
    check_env_override: bool,
) -> u64 {
    if check_env_override {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        let ov_opt = unsafe { ctx_and_arena(ctx_ptr) }
            .and_then(|(_, _, a)| env_and_loader::lookup_overridden_builtin(a, builtin_id));
        if let Some(ov) = ov_opt {
            return super::runtime::jit_gen_call(ctx_ptr, ov, nargs);
        }
    }
    if GeneralBuiltin::is_blocked_in_strict_sandbox(builtin_id) {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
            if arena.strict_sandbox {
                let n = (nargs as usize).min(arena.call_args.len());
                let base = arena.call_args.len() - n;
                arena.call_args.truncate(base);
                arena.multi_rets.clear();
                ctx.multi_rets_dirty = 0;
                return raise_dynamic_error(ctx, arena, "builtin disabled in strict_sandbox mode");
            }
        }
    }
    if builtin_id == GeneralBuiltin::Pcall as u64 {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_FALSE;
        };
        let n = (nargs as usize).min(arena.call_args.len());
        if n == 0 {
            ctx.multi_rets_dirty = 0;
            return raise_dynamic_error(ctx, arena, "bad argument #1 to 'pcall' (value expected)");
        }
        let base = arena.call_args.len() - n;
        let callee = arena.call_args.remove(base);
        return jit_gen_pcall(ctx_ptr, callee, (n - 1) as u64);
    }
    if builtin_id == GeneralBuiltin::Xpcall as u64 {
        return super::utf8_lib::exec_xpcall(ctx_ptr, nargs);
    }
    if builtin_id == GeneralBuiltin::TableSort as u64 {
        let out = exec_table_sort(ctx_ptr, nargs);
        // SAFETY: `ctx_ptr` remains valid after `exec_table_sort` on the same JIT call frame.
        if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
            ctx.multi_rets_dirty = super::MULTI_RET_ZERO;
            ctx.sync_arena_descriptors(arena);
            ctx.check_arena_oom(arena);
        }
        return out;
    }

    let mut inline_args = [0u64; 16];
    let mut heap_args: Vec<u64> = Vec::new();
    let args_len = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        let n = (nargs as usize).min(arena.call_args.len());
        let base = arena.call_args.len() - n;
        arena.multi_rets.clear();
        ctx.multi_rets_dirty = 0;
        if n <= inline_args.len() {
            inline_args[..n].copy_from_slice(&arena.call_args[base..]);
        } else {
            heap_args.extend_from_slice(&arena.call_args[base..]);
        }
        arena.call_args.truncate(base);
        n
    };
    let args: &[u64] =
        if args_len <= inline_args.len() { &inline_args[..args_len] } else { &heap_args };
    let _arg_pin = if builtin_id != GeneralBuiltin::CoroutineYield as u64 {
        Some(TempArgsPinGuard::pin(ctx_ptr, args))
    } else {
        None
    };

    let want_c_hook = check_env_override && !is_internal_cit_builtin(builtin_id) && {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        let hm = unsafe { ctx_ptr.as_ref().map_or(0, |c| c.hook_mask) };
        (hm & (debug_hooks::HOOK_MASK_CALL | debug_hooks::HOOK_MASK_RET)) != 0
            || builtin_id == GeneralBuiltin::DebugSethook as u64
    };
    if want_c_hook {
        return debug_hooks::run_hooked_c_builtin(ctx_ptr, builtin_id, args, |cp| {
            if builtin_id >= 70 {
                super::runtime_strings::dispatch_string_or_luafl_builtin(cp, builtin_id, args)
            } else {
                dispatch_core_or_lib_builtin(cp, builtin_id, args)
            }
        });
    }
    let out = if builtin_id >= 70 {
        super::runtime_strings::dispatch_string_or_luafl_builtin(ctx_ptr, builtin_id, args)
    } else {
        dispatch_core_or_lib_builtin(ctx_ptr, builtin_id, args)
    };
    // SAFETY: `ctx_ptr` remains valid after builtin dispatch on the same JIT call frame.
    if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
        if !arena.multi_rets.is_empty() {
            ctx.multi_rets_dirty = super::MULTI_RET_MANY;
        } else if ctx.multi_rets_dirty != super::MULTI_RET_ZERO {
            ctx.multi_rets_dirty = super::MULTI_RET_ONE;
        }
        ctx.sync_arena_descriptors(arena);
        ctx.check_arena_oom(arena);
    }
    out
}

fn eval_error_builtin(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    args: &[u64],
) -> u64 {
    let err_obj = args.first().copied().unwrap_or(DYN_NIL);
    let Some(level) = opt_integer_arg(ctx, arena, args, 1, 1, "error") else {
        return DYN_NIL;
    };
    if ctx.status == crate::jit::mutator_jit::JIT_STATUS_TIMEOUT {
        return DYN_NIL;
    }
    if arena.is_vm_mode && arena.error_call_frames.is_empty() {
        let mut frames = arena.snapshot_call_frames(ctx.call_depth, ctx.current_line);
        let has_err =
            frames.last().is_some_and(|f| f.what == "C" && f.name.as_deref() == Some("error"));
        if !has_err {
            frames.push(arena.resolve_frame_tag(
                super::FRAME_TAG_BUILTIN_BIT | (GeneralBuiltin::Error as u32),
                0,
            ));
        }
        arena.error_call_frames = frames;
    }
    let (msg, final_val) = if args.is_empty() || err_obj == DYN_NIL {
        (String::from("nil"), DYN_NIL)
    } else {
        let raw_msg = String::from_utf8_lossy(&format_dyn_val_bytes(arena, err_obj)).into_owned();
        if arena.is_vm_mode && level > 0 && matches!(decode_tag(err_obj), Some((KIND_STR, _))) {
            if let Some(pref) = arena.error_location_prefix(ctx.call_depth, ctx.current_line, level)
            {
                let full = format!("{pref}{raw_msg}");
                let boxed = arena.alloc_bytes(full.as_bytes());
                (full, boxed)
            } else {
                (raw_msg, err_obj)
            }
        } else {
            (raw_msg, err_obj)
        }
    };
    arena.dynamic_error = msg;
    arena.dynamic_error_val = Some(final_val);
    ctx.error_code = DYNAMIC_ERROR_CODE_SENTINEL;
    ctx.status = JIT_STATUS_RUNTIME_ERROR;
    DYN_NIL
}

fn eval_type_builtin(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    args: &[u64],
) -> u64 {
    let Some(&v) = args.first() else {
        return raise_dynamic_error(ctx, arena, "bad argument #1 to 'type' (value expected)");
    };
    let t_str: &[u8] = match decode_dyn(v) {
        DecodedDynVal::Float(_)
        | DecodedDynVal::Int48(_)
        | DecodedDynVal::Tag(KIND_BOXED_INT, _) => b"number",
        DecodedDynVal::Tag(KIND_BOOL, _) => b"boolean",
        DecodedDynVal::Tag(KIND_STR, _) => b"string",
        DecodedDynVal::Tag(KIND_TABLE, _) => b"table",
        DecodedDynVal::Tag(KIND_CLOSURE, _) => b"function",
        DecodedDynVal::Tag(KIND_THREAD, _) => b"thread",
        DecodedDynVal::Tag(KIND_USERDATA, _) => b"userdata",
        DecodedDynVal::Tag(KIND_NIL, _) | DecodedDynVal::Tag(_, _) => b"nil",
    };
    arena.alloc_bytes(t_str)
}

fn eval_assert_builtin(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    args: &[u64],
) -> u64 {
    if args.is_empty() {
        return raise_dynamic_error(ctx, arena, "bad argument #1 to 'assert' (value expected)");
    }
    let cond = args[0];
    if !is_truthy(cond) {
        if let Some(&err_obj) = args.get(1) {
            let msg = String::from_utf8_lossy(&format_dyn_val_bytes(arena, err_obj)).into_owned();
            let _ = raise_dynamic_error(ctx, arena, msg);
            if !matches!(decode_tag(err_obj), Some((KIND_STR, _))) {
                arena.dynamic_error_val = Some(err_obj);
            }
            return DYN_NIL;
        }
        return raise_dynamic_error(ctx, arena, "assertion failed!");
    }
    arena.multi_rets.extend_from_slice(&args[1..]);
    cond
}

fn dispatch_core_or_lib_builtin(
    ctx_ptr: *mut JitMutatorContext,
    builtin_id: u64,
    args: &[u64],
) -> u64 {
    match builtin_id {
        x if x == GeneralBuiltin::Tostring as u64 => {
            let Some(&v) = args.first() else {
                // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
                if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
                    return raise_dynamic_error(
                        ctx,
                        arena,
                        "bad argument #1 to 'tostring' (value expected)",
                    );
                }
                return DYN_NIL;
            };
            return super::metatables::eval_tostring_with_meta(ctx_ptr, v);
        }
        x if x == GeneralBuiltin::Setmetatable as u64 => {
            return super::metatables::eval_setmetatable(ctx_ptr, args);
        }
        x if x == GeneralBuiltin::Pairs as u64 => {
            return super::utf8_lib::eval_pairs_builtin(ctx_ptr, args);
        }
        x if x == GeneralBuiltin::Ipairs as u64 => {
            return super::utf8_lib::eval_ipairs_builtin(ctx_ptr, args);
        }
        x if x == GeneralBuiltin::Warn as u64 => {
            return debug_gc::eval_warn_builtin(ctx_ptr, args);
        }
        x if x == GeneralBuiltin::Print as u64 => {
            return crate::lua::host::eval_print_builtin(ctx_ptr, args);
        }
        x if x == GeneralBuiltin::TableMove as u64 => {
            return super::utf8_lib::eval_table_move(ctx_ptr, args);
        }
        x if x == GeneralBuiltin::MathMin as u64 || x == GeneralBuiltin::MathMax as u64 => {
            return math_bit32::eval_math_minmax_ctx(
                ctx_ptr,
                x == GeneralBuiltin::MathMin as u64,
                args,
            );
        }
        x if x == GeneralBuiltin::TableInsert as u64
            || x == GeneralBuiltin::TableRemove as u64
            || x == GeneralBuiltin::TableConcat as u64
            || x == GeneralBuiltin::TableUnpack as u64 =>
        {
            return dispatch_table_builtin_ctx(ctx_ptr, x, args);
        }
        _ => {}
    }
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, host, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    match builtin_id {
        x if x == GeneralBuiltin::Assert as u64 => eval_assert_builtin(ctx, arena, args),
        x if x == GeneralBuiltin::Error as u64 => eval_error_builtin(ctx, arena, args),
        x if x == GeneralBuiltin::Type as u64 => eval_type_builtin(ctx, arena, args),
        x if x == GeneralBuiltin::Tonumber as u64 => eval_tonumber_builtin(ctx, arena, args),
        x if x == GeneralBuiltin::Select as u64 => {
            super::utf8_lib::eval_select_builtin(ctx, arena, args)
        }
        x if x == GeneralBuiltin::Next as u64 => {
            super::utf8_lib::eval_next_builtin(ctx, arena, args)
        }
        x if x == GeneralBuiltin::Rawget as u64
            || x == GeneralBuiltin::Rawset as u64
            || x == GeneralBuiltin::Rawequal as u64
            || x == GeneralBuiltin::Rawlen as u64 =>
        {
            dispatch_raw_table_builtin(ctx, host, arena, x, args)
        }
        x if x == GeneralBuiltin::Getmetatable as u64 => {
            super::metatables::eval_getmetatable(ctx, arena, args)
        }
        x if x == GeneralBuiltin::TablePack as u64 => {
            super::utf8_lib::eval_table_pack(ctx, arena, args)
        }
        x if (30..60).contains(&x) => dispatch_math_builtin(ctx, arena, x, args),
        x if (60..70).contains(&x) => dispatch_bit32_builtin(arena, x, args),
        _ => DYN_NIL,
    }
}

fn dispatch_raw_table_builtin(
    ctx: &mut JitMutatorContext,
    host: &crate::jit::mutator_jit::HostBufferContext<'_>,
    arena: &mut GeneralHostArena,
    builtin_id: u64,
    args: &[u64],
) -> u64 {
    match builtin_id {
        x if x == GeneralBuiltin::Rawget as u64 => {
            let t = args.first().copied().unwrap_or(DYN_NIL);
            let k = args.get(1).copied().unwrap_or(DYN_NIL);
            let Some((KIND_TABLE, tid)) = decode_tag(t) else {
                return raise_dynamic_error(
                    ctx,
                    arena,
                    "bad argument #1 to 'rawget' (table expected)",
                );
            };
            super::metatables::raw_table_get_val(arena, host, tid, k)
        }
        x if x == GeneralBuiltin::Rawset as u64 => {
            let t = args.first().copied().unwrap_or(DYN_NIL);
            let k = args.get(1).copied().unwrap_or(DYN_NIL);
            let v = args.get(2).copied().unwrap_or(DYN_NIL);
            let Some((KIND_TABLE, tid)) = decode_tag(t) else {
                return raise_dynamic_error(
                    ctx,
                    arena,
                    "bad argument #1 to 'rawset' (table expected)",
                );
            };
            if (tid as usize) >= arena.tables_len {
                return DYN_NIL;
            }
            if (arena.tables[tid as usize].flags & TBL_FLAG_READONLY) != 0 {
                return raise_dynamic_error(ctx, arena, "attempt to modify a read-only table");
            }
            raw_table_set_val(ctx, arena, tid, k, v);
            t
        }
        x if x == GeneralBuiltin::Rawequal as u64 => {
            let a = args.first().copied().unwrap_or(DYN_NIL);
            let b = args.get(1).copied().unwrap_or(DYN_NIL);
            if dyn_vals_equal(arena, a, b) {
                DYN_TRUE
            } else {
                DYN_FALSE
            }
        }
        _ => {
            let v = args.first().copied().unwrap_or(DYN_NIL);
            if let Some(s) = arena.get_bytes(v) {
                return arena.alloc_int(s.len() as i64);
            }
            if let Some((KIND_TABLE, tid)) = decode_tag(v) {
                let len =
                    if (tid as usize) < arena.tables_len { arena.table_border_len(tid) } else { 0 };
                return arena.alloc_int(len);
            }
            raise_dynamic_error(
                ctx,
                arena,
                "bad argument #1 to 'rawlen' (table or string expected)",
            )
        }
    }
}

fn eval_tonumber_builtin(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    args: &[u64],
) -> u64 {
    if args.is_empty() {
        return raise_dynamic_error(ctx, arena, "bad argument #1 to 'tonumber' (value expected)");
    }
    let v = args[0];
    if let Some(&base_val) = args.get(1).filter(|&&b| b != DYN_NIL) {
        let Some(radix) = coerce_to_int(arena, base_val) else {
            return raise_dynamic_error(
                ctx,
                arena,
                "bad argument #2 to 'tonumber' (number has no integer representation)",
            );
        };
        if !(2..=36).contains(&radix) {
            return raise_dynamic_error(
                ctx,
                arena,
                "bad argument #2 to 'tonumber' (base out of range)",
            );
        }
        let Some(bytes) = arena.get_bytes(v) else {
            let got = dyn_val_type_name(arena, v);
            return raise_dynamic_error(
                ctx,
                arena,
                format!("bad argument #1 to 'tonumber' (string expected, got {got})"),
            );
        };
        let Some(parsed) = parse_lua_base_int_bytes(bytes, radix as u32) else {
            return DYN_NIL;
        };
        return arena.alloc_int(parsed);
    }
    if arena.get_int(v).is_some() || arena.get_float(v).is_some() {
        return v;
    }
    let Some(bytes) = arena.get_bytes(v) else {
        return DYN_NIL;
    };
    let Ok(raw_str) = core::str::from_utf8(bytes) else {
        return DYN_NIL;
    };
    if lua_num_str_is_float_syntax(raw_str) {
        return super::parse_lua_float_str(raw_str).map_or(DYN_NIL, |f| arena.alloc_float(f));
    }
    if let Some(i) = super::parse_lua_int_str(raw_str) {
        return arena.alloc_int(i);
    }
    if let Some(f) = super::parse_lua_float_str(raw_str) {
        return arena.alloc_float(f);
    }
    DYN_NIL
}

fn lua_num_str_is_float_syntax(s: &str) -> bool {
    let trimmed = s.trim_matches(|c: char| matches!(c, ' ' | '\t' | '\n' | '\r' | '\x0b' | '\x0c'));
    let body = trimmed.strip_prefix(['+', '-']).unwrap_or(trimmed);
    if body.starts_with("0x") || body.starts_with("0X") {
        body.bytes().any(|b| matches!(b, b'.' | b'p' | b'P'))
    } else {
        body.bytes().any(|b| matches!(b, b'.' | b'e' | b'E'))
    }
}

fn parse_lua_base_int_bytes(bytes: &[u8], radix: u32) -> Option<i64> {
    let is_lua_space = |b: u8| matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c);
    let mut start = 0usize;
    while start < bytes.len() && is_lua_space(bytes[start]) {
        start += 1;
    }
    let mut end = bytes.len();
    while end > start && is_lua_space(bytes[end - 1]) {
        end -= 1;
    }
    let trimmed = &bytes[start..end];
    let (neg, digits) = if let Some(r) = trimmed.strip_prefix(b"-") {
        (true, r)
    } else if let Some(r) = trimmed.strip_prefix(b"+") {
        (false, r)
    } else {
        (false, trimmed)
    };
    if digits.is_empty() {
        return None;
    }
    let mut acc: u64 = 0;
    let base_u64 = u64::from(radix);
    for &b in digits {
        let d = match b {
            b'0'..=b'9' => u32::from(b - b'0'),
            b'a'..=b'z' => u32::from(b - b'a') + 10,
            b'A'..=b'Z' => u32::from(b - b'A') + 10,
            _ => return None,
        };
        if d >= radix {
            return None;
        }
        acc = acc.wrapping_mul(base_u64).wrapping_add(u64::from(d));
    }
    Some(if neg { (acc as i64).wrapping_neg() } else { acc as i64 })
}
