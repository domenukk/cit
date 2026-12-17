//! `string.*` and `luafl.*` builtin dispatchers for `boajit::jit::mutator_jit::general`.

mod format;
mod luafl_ops;

use self::format::eval_lua_string_format_into;
use self::luafl_ops::dispatch_luafl_builtin;
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) use self::luafl_ops::{
    jit_gen_buf_patch_packed_inplace, jit_gen_buf_xor_u8_inplace, jit_gen_crc32_fast,
    jit_gen_patch_packed_int_fast, jit_gen_splice_fast, jit_gen_xor_u8_fast,
};
use super::runtime::{coerce_to_int, ctx_and_arena, format_dyn_val_bytes, raise_dynamic_error};
use super::runtime_builtins::table_meta::{check_integer_arg, check_string_arg, opt_integer_arg};
use super::runtime_builtins::GeneralBuiltin;
use super::{
    decode_inline_int, decode_tag, encode_inline_int, is_truthy, make_tagged, GeneralHostArena,
    DYN_NIL, KIND_STR,
};
use crate::jit::mutator_jit::host_helpers::resolve_lua_sub_bounds;
use crate::jit::mutator_jit::lua_pattern::try_lua_str_find_multi_budgeted;
use crate::jit::mutator_jit::lua_pattern_ext::{
    eval_lua_string_unpack_ext, try_eval_lua_string_pack_ext, try_lua_string_packsize,
};
use crate::jit::mutator_jit::JitMutatorContext;

pub(crate) fn dispatch_string_or_luafl_builtin(
    ctx_ptr: *mut JitMutatorContext,
    builtin_id: u64,
    args: &[u64],
) -> u64 {
    if (70..90).contains(&builtin_id) {
        if let Some((super::KIND_TABLE, tid)) = args.first().and_then(|&v| decode_tag(v)) {
            // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
            let is_buf_tbl = unsafe { ctx_and_arena(ctx_ptr) }
                .is_some_and(|(_, _, a)| a.buf_table_id == Some(tid));
            if !is_buf_tbl {
                if let Some(res) =
                    super::utf8_lib::try_table_string_method_override(ctx_ptr, builtin_id, args)
                {
                    return res;
                }
            }
        }
    }
    if builtin_id == GeneralBuiltin::StringGsub as u64 {
        return super::utf8_lib::eval_string_gsub_full(ctx_ptr, args);
    }
    if builtin_id >= 200 {
        return dispatch_wave_c2_builtin(ctx_ptr, builtin_id, args);
    }
    if builtin_id >= 194 {
        return match builtin_id as u32 {
            x if x == GeneralBuiltin::Require as u32 => {
                super::runtime_builtins::env_and_loader::eval_require_builtin(ctx_ptr, args)
            }
            x if x == GeneralBuiltin::Load as u32 => {
                super::runtime_builtins::env_and_loader::eval_load_builtin(ctx_ptr, args)
            }
            x if x == GeneralBuiltin::PackageSearchpath as u32 => {
                super::runtime_builtins::env_and_loader::eval_package_searchpath(ctx_ptr, args)
            }
            x if x == GeneralBuiltin::PackageSearcherPreload as u32 => {
                super::runtime_builtins::env_and_loader::eval_package_searcher_preload(
                    ctx_ptr, args,
                )
            }
            x if x == GeneralBuiltin::PackageSearcherLua as u32 => {
                super::runtime_builtins::env_and_loader::eval_package_searcher_lua(ctx_ptr, args)
            }
            _ => DYN_NIL,
        };
    }
    if builtin_id >= 190 {
        return dispatch_internal_host_builtin(ctx_ptr, builtin_id, args);
    }
    if builtin_id == GeneralBuiltin::StringFormat as u64 {
        return eval_string_format_builtin(ctx_ptr, args);
    }
    if builtin_id >= 150 {
        return super::stream_codecs::dispatch_stream_or_codec_builtin(ctx_ptr, builtin_id, args);
    }
    if builtin_id >= 140 {
        return dispatch_coroutine_builtin(ctx_ptr, builtin_id, args);
    }
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, host, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    if builtin_id >= 130 {
        return dispatch_utf8_builtin(ctx, arena, builtin_id, args);
    }
    if builtin_id >= 88 {
        return dispatch_luafl_builtin(ctx, host, arena, builtin_id, args);
    }
    dispatch_pure_string_builtin(ctx, arena, builtin_id, args)
}

fn dispatch_wave_c2_builtin(ctx_ptr: *mut JitMutatorContext, builtin_id: u64, args: &[u64]) -> u64 {
    match builtin_id as u32 {
        x if x == GeneralBuiltin::Collectgarbage as u32 => {
            super::runtime_builtins::debug_gc::eval_collectgarbage_builtin(ctx_ptr, args)
        }
        x if x == GeneralBuiltin::OsClock as u32 => {
            super::runtime_builtins::os_lib::eval_os_clock(ctx_ptr, args)
        }
        x if x == GeneralBuiltin::OsTime as u32 => {
            super::runtime_builtins::os_lib::eval_os_time(ctx_ptr, args)
        }
        x if x == GeneralBuiltin::OsDate as u32 => {
            super::runtime_builtins::os_lib::eval_os_date(ctx_ptr, args)
        }
        x if x == GeneralBuiltin::OsDifftime as u32 => {
            super::runtime_builtins::os_lib::eval_os_difftime(ctx_ptr, args)
        }
        x if x == GeneralBuiltin::OsSetlocale as u32 => {
            super::runtime_builtins::os_lib::eval_os_setlocale(ctx_ptr, args)
        }
        x if x == GeneralBuiltin::PackageSearcherC as u32 => {
            super::runtime_builtins::binary_chunk::eval_package_searcher_c(ctx_ptr, args)
        }
        x if x == GeneralBuiltin::StringDump as u32 => {
            // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this call.
            if let Some((ctx, _, arena)) = unsafe { super::runtime::ctx_and_arena(ctx_ptr) } {
                if arena.strict_sandbox {
                    return raise_dynamic_error(
                        ctx,
                        arena,
                        "string.dump is disabled in strict sandbox mode",
                    );
                }
            }
            super::runtime_builtins::binary_chunk::eval_string_dump(ctx_ptr, args)
        }
        x if (GeneralBuiltin::IoOpen as u32..=GeneralBuiltin::OsTmpname as u32).contains(&x) => {
            dispatch_io_or_fs_builtin(x, ctx_ptr, args)
        }
        x if x == GeneralBuiltin::IpairsAux as u32 => {
            super::utf8_lib::eval_ipairs_aux(ctx_ptr, args)
        }
        x if x == GeneralBuiltin::Utf8IterStrict as u32
            || x == GeneralBuiltin::Utf8IterLax as u32 =>
        {
            // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this invocation.
            let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
                return DYN_NIL;
            };
            super::utf8_lib::eval_utf8_codes_iter(
                ctx,
                arena,
                args,
                x == GeneralBuiltin::Utf8IterStrict as u32,
            )
        }
        x if (GeneralBuiltin::StringArithAdd as u32..=GeneralBuiltin::StringArithUnm as u32)
            .contains(&x) =>
        {
            super::runtime::eval_string_arith_mm(
                ctx_ptr,
                u64::from(x - GeneralBuiltin::StringArithAdd as u32),
                args,
            )
        }
        x if x == GeneralBuiltin::TbcMark as u32
            || x == GeneralBuiltin::SaveRets as u32
            || x == GeneralBuiltin::RestoreRets as u32 =>
        {
            // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this invocation.
            let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
                return DYN_NIL;
            };
            if x == GeneralBuiltin::TbcMark as u32 {
                super::metatables::eval_tbc_mark(ctx, arena, args)
            } else if x == GeneralBuiltin::SaveRets as u32 {
                super::metatables::eval_save_rets(ctx, arena, args)
            } else {
                super::metatables::eval_restore_rets(ctx, arena)
            }
        }
        x => dispatch_debug_builtin(x, ctx_ptr, args),
    }
}

fn dispatch_debug_builtin(id: u32, ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    match id {
        x if x == GeneralBuiltin::DebugGetmetatable as u32 => {
            super::runtime_builtins::debug_gc::eval_debug_getmetatable(ctx_ptr, args)
        }
        x if x == GeneralBuiltin::DebugSetmetatable as u32 => {
            super::runtime_builtins::debug_gc::eval_debug_setmetatable(ctx_ptr, args)
        }
        x if x == GeneralBuiltin::DebugTraceback as u32 => {
            super::runtime_builtins::debug_info::eval_debug_traceback(ctx_ptr, args)
        }
        x if x == GeneralBuiltin::DebugGetinfo as u32 => {
            super::runtime_builtins::debug_info::eval_debug_getinfo(ctx_ptr, args)
        }
        x if x == GeneralBuiltin::DebugGetlocal as u32 => {
            super::runtime_builtins::debug_locals::eval_debug_getlocal(ctx_ptr, args)
        }
        x if x == GeneralBuiltin::DebugSetlocal as u32 => {
            super::runtime_builtins::debug_locals::eval_debug_setlocal(ctx_ptr, args)
        }
        x if x == GeneralBuiltin::DebugGetregistry as u32 => {
            super::runtime_builtins::debug_locals::eval_debug_getregistry(ctx_ptr, args)
        }
        x if x == GeneralBuiltin::DebugUpvalueid as u32 => {
            super::runtime_builtins::debug_gc::eval_debug_upvalueid(ctx_ptr, args)
        }
        x if x == GeneralBuiltin::DebugUpvaluejoin as u32 => {
            super::runtime_builtins::debug_gc::eval_debug_upvaluejoin(ctx_ptr, args)
        }
        x if x == GeneralBuiltin::DebugGetupvalue as u32 => {
            super::runtime_builtins::debug_gc::eval_debug_getupvalue(ctx_ptr, args)
        }
        x if x == GeneralBuiltin::DebugSetupvalue as u32 => {
            super::runtime_builtins::debug_gc::eval_debug_setupvalue(ctx_ptr, args)
        }
        x if x == GeneralBuiltin::DebugSethook as u32 => {
            super::runtime_builtins::debug_hooks::eval_debug_sethook(ctx_ptr, args)
        }
        x if x == GeneralBuiltin::DebugGethook as u32 => {
            super::runtime_builtins::debug_hooks::eval_debug_gethook(ctx_ptr, args)
        }
        x if x == GeneralBuiltin::DebugGetuservalue as u32 => {
            super::runtime_builtins::debug_gc::eval_debug_getuservalue(ctx_ptr, args)
        }
        x if x == GeneralBuiltin::DebugSetuservalue as u32 => {
            super::runtime_builtins::debug_gc::eval_debug_setuservalue(ctx_ptr, args)
        }
        _ => DYN_NIL,
    }
}

fn dispatch_io_or_fs_builtin(id: u32, ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    use super::runtime_builtins::io_lib;
    match id {
        x if x == GeneralBuiltin::IoOpen as u32 => io_lib::eval_io_open(ctx_ptr, args),
        x if x == GeneralBuiltin::IoClose as u32 => io_lib::eval_io_close(ctx_ptr, args),
        x if x == GeneralBuiltin::IoInput as u32 => io_lib::eval_io_input(ctx_ptr, args),
        x if x == GeneralBuiltin::IoOutput as u32 => io_lib::eval_io_output(ctx_ptr, args),
        x if x == GeneralBuiltin::IoRead as u32 => io_lib::eval_io_read(ctx_ptr, args),
        x if x == GeneralBuiltin::IoWrite as u32 => io_lib::eval_io_write(ctx_ptr, args),
        x if x == GeneralBuiltin::IoFlush as u32 => io_lib::eval_io_flush(ctx_ptr, args),
        x if x == GeneralBuiltin::IoLines as u32 => io_lib::eval_io_lines(ctx_ptr, args),
        x if x == GeneralBuiltin::IoTmpfile as u32 => io_lib::eval_io_tmpfile(ctx_ptr, args),
        x if x == GeneralBuiltin::IoType as u32 => io_lib::eval_io_type(ctx_ptr, args),
        x if x == GeneralBuiltin::FileClose as u32 => io_lib::eval_file_close(ctx_ptr, args),
        x if x == GeneralBuiltin::FileFlush as u32 => io_lib::eval_file_flush(ctx_ptr, args),
        x if x == GeneralBuiltin::FileLines as u32 => io_lib::eval_file_lines(ctx_ptr, args),
        x if x == GeneralBuiltin::FileRead as u32 => io_lib::eval_file_read(ctx_ptr, args),
        x if x == GeneralBuiltin::FileSeek as u32 => io_lib::eval_file_seek(ctx_ptr, args),
        x if x == GeneralBuiltin::FileSetvbuf as u32 => io_lib::eval_file_setvbuf(ctx_ptr, args),
        x if x == GeneralBuiltin::FileWrite as u32 => io_lib::eval_file_write(ctx_ptr, args),
        x if x == GeneralBuiltin::FileTostring as u32 => io_lib::eval_file_tostring(ctx_ptr, args),
        x if x == GeneralBuiltin::FileGc as u32 => io_lib::eval_file_gc(ctx_ptr, args),
        x if x == GeneralBuiltin::Loadfile as u32 => io_lib::eval_loadfile(ctx_ptr, args),
        x if x == GeneralBuiltin::Dofile as u32 => io_lib::eval_dofile(ctx_ptr, args),
        x if x == GeneralBuiltin::OsGetenv as u32 => io_lib::eval_os_getenv(ctx_ptr, args),
        x if x == GeneralBuiltin::OsRemove as u32 => io_lib::eval_os_remove(ctx_ptr, args),
        x if x == GeneralBuiltin::OsRename as u32 => io_lib::eval_os_rename(ctx_ptr, args),
        x if x == GeneralBuiltin::OsTmpname as u32 => io_lib::eval_os_tmpname(ctx_ptr, args),
        _ => DYN_NIL,
    }
}

fn eval_string_sub_builtin(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    args: &[u64],
) -> u64 {
    let Some(a0) = check_string_arg(ctx, arena, args, 0, "sub") else {
        return DYN_NIL;
    };
    let Some(i) = check_integer_arg(ctx, arena, args, 1, "sub") else {
        return DYN_NIL;
    };
    let Some(j) = opt_integer_arg(ctx, arena, args, 2, -1, "sub") else {
        return DYN_NIL;
    };
    if let Some((KIND_STR, sid)) = decode_tag(a0) {
        let bytes = arena.str_bytes(sid);
        let slen = bytes.len();
        let (s0, e0) = resolve_lua_sub_bounds(slen, i, j);
        if s0 >= e0 {
            return make_tagged(KIND_STR, 0);
        }
        if e0 == s0 + 1 {
            let b = bytes[s0];
            return arena.alloc_single_byte(b);
        }
        if s0 == 0
            && e0 == slen
            && (sid as usize) < arena.const_str_count
            && !(arena.direct_host_buf_view && arena.current_buf_str_id == Some(sid))
        {
            return a0;
        }
        return super::utf8_lib::alloc_capture_from_str_id(arena, sid, s0, e0);
    }
    let s = format_dyn_val_bytes(arena, a0);
    let (s0, e0) = resolve_lua_sub_bounds(s.len(), i, j);
    if s0 >= e0 {
        make_tagged(KIND_STR, 0)
    } else {
        arena.alloc_bytes(&s[s0..e0])
    }
}

fn dispatch_pure_string_builtin(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    builtin_id: u64,
    args: &[u64],
) -> u64 {
    let a0 = args.first().copied().unwrap_or(DYN_NIL);
    match builtin_id {
        x if x == GeneralBuiltin::StringLen as u64 => {
            if let Some(s) = arena.get_bytes(a0) {
                return arena.alloc_int(s.len() as i64);
            }
            if arena.get_int(a0).is_some() || arena.get_float(a0).is_some() {
                let s = format_dyn_val_bytes(arena, a0);
                return arena.alloc_int(s.len() as i64);
            }
            if let Some((super::KIND_TABLE, tid)) = decode_tag(a0) {
                if arena.buf_table_id == Some(tid) {
                    return arena.alloc_int(arena.table_border_len(tid));
                }
            }
            raise_dynamic_error(ctx, arena, "bad argument #1 to 'len' (string expected)")
        }
        x if x == GeneralBuiltin::StringByte as u64 => eval_string_byte_builtin(ctx, arena, args),
        x if x == GeneralBuiltin::StringChar as u64 => eval_string_char_builtin(ctx, arena, args),
        x if x == GeneralBuiltin::StringSub as u64 => eval_string_sub_builtin(ctx, arena, args),
        x if x == GeneralBuiltin::StringRep as u64 => eval_string_rep(ctx, arena, args),
        x if x == GeneralBuiltin::StringReverse as u64 => {
            let Some(v0) = check_string_arg(ctx, arena, args, 0, "reverse") else {
                return DYN_NIL;
            };
            let mut s = format_dyn_val_bytes(arena, v0);
            s.reverse();
            arena.alloc_owned_bytes(s)
        }
        x if x == GeneralBuiltin::StringUpper as u64 => {
            let Some(v0) = check_string_arg(ctx, arena, args, 0, "upper") else {
                return DYN_NIL;
            };
            let mut s = format_dyn_val_bytes(arena, v0);
            s.make_ascii_uppercase();
            arena.alloc_owned_bytes(s)
        }
        x if x == GeneralBuiltin::StringLower as u64 => {
            let Some(v0) = check_string_arg(ctx, arena, args, 0, "lower") else {
                return DYN_NIL;
            };
            let mut s = format_dyn_val_bytes(arena, v0);
            s.make_ascii_lowercase();
            arena.alloc_owned_bytes(s)
        }
        x if x == GeneralBuiltin::StringFind as u64 => eval_string_find(ctx, arena, args),
        x if x == GeneralBuiltin::StringMatch as u64 => {
            super::utf8_lib::eval_string_match(ctx, arena, a0, args)
        }
        x if x == GeneralBuiltin::StringGmatch as u64 => {
            super::utf8_lib::eval_string_gmatch(ctx, arena, a0, args)
        }
        x if x == GeneralBuiltin::StringPack as u64 => {
            let Some(v0) = check_string_arg(ctx, arena, args, 0, "pack") else {
                return DYN_NIL;
            };
            let fmt = format_dyn_val_bytes(arena, v0);
            match try_eval_lua_string_pack_ext(arena, &fmt, &args[1..]) {
                Ok(out) => arena.alloc_owned_bytes(out),
                Err(msg) => raise_dynamic_error(ctx, arena, msg),
            }
        }
        x if x == GeneralBuiltin::StringUnpack as u64 => {
            eval_string_unpack_zero_copy(ctx, arena, args)
        }
        x if x == GeneralBuiltin::StringPacksize as u64 => {
            let Some(v0) = check_string_arg(ctx, arena, args, 0, "packsize") else {
                return DYN_NIL;
            };
            let res = if let Some(fmt) = arena.get_bytes(v0) {
                try_lua_string_packsize(fmt)
            } else {
                let fmt = format_dyn_val_bytes(arena, v0);
                try_lua_string_packsize(&fmt)
            };
            match res {
                Ok(sz) => arena.alloc_int(sz as i64),
                Err(msg) => raise_dynamic_error(ctx, arena, msg),
            }
        }
        _ => DYN_NIL,
    }
}

fn coerce_char_byte_arg(arena: &GeneralHostArena, arg: u64) -> Result<u8, &'static str> {
    let code = if let Some(i) = decode_inline_int(arg) {
        i
    } else if let Some(v) = coerce_to_int(arena, arg) {
        v
    } else if arena.get_float(arg).is_some() {
        return Err("bad argument to 'char' (number has no integer representation)");
    } else {
        return Err("bad argument to 'char' (number expected)");
    };
    u8::try_from(code).map_err(|_| "bad argument to 'char' (value out of range)")
}

fn eval_string_char_builtin(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    args: &[u64],
) -> u64 {
    if args.is_empty() {
        return make_tagged(KIND_STR, 0);
    }
    if args.len() == 1 {
        return match coerce_char_byte_arg(arena, args[0]) {
            Ok(b) => arena.alloc_single_byte(b),
            Err(msg) => raise_dynamic_error(ctx, arena, msg),
        };
    }
    let mut stack_buf = [0u8; 16];
    if args.len() <= stack_buf.len() {
        for (dst, &arg) in stack_buf[..args.len()].iter_mut().zip(args.iter()) {
            match coerce_char_byte_arg(arena, arg) {
                Ok(b) => *dst = b,
                Err(msg) => return raise_dynamic_error(ctx, arena, msg),
            }
        }
        return arena.alloc_bytes(&stack_buf[..args.len()]);
    }
    let mut out = Vec::with_capacity(args.len());
    for &arg in args {
        match coerce_char_byte_arg(arena, arg) {
            Ok(b) => out.push(b),
            Err(msg) => return raise_dynamic_error(ctx, arena, msg),
        }
    }
    arena.alloc_owned_bytes(out)
}

/// Zero-copy `string.unpack(fmt, data [, pos])`: temporarily detaches `arena.strings[data_sid]`'s
/// `Vec<u8>` header in $O(1)$ so 8-64 KiB buffers are never cloned onto the heap.
fn eval_string_unpack_zero_copy(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    args: &[u64],
) -> u64 {
    let Some(a0) = check_string_arg(ctx, arena, args, 0, "unpack") else {
        return DYN_NIL;
    };
    let Some(data_arg) = check_string_arg(ctx, arena, args, 1, "unpack") else {
        return DYN_NIL;
    };
    let Some(pos) = opt_integer_arg(ctx, arena, args, 2, 1, "unpack") else {
        return DYN_NIL;
    };
    let mut stack_fmt = [0u8; 128];
    let mut heap_fmt: Option<Vec<u8>> = None;
    let fmt_len = if let Some(fb) = arena.get_bytes(a0) {
        if fb.len() <= stack_fmt.len() {
            stack_fmt[..fb.len()].copy_from_slice(fb);
            fb.len()
        } else {
            let l = fb.len();
            heap_fmt = Some(fb.to_vec());
            l
        }
    } else {
        let fv = format_dyn_val_bytes(arena, a0);
        let l = fv.len();
        heap_fmt = Some(fv);
        l
    };
    let fmt_slice: &[u8] = match heap_fmt.as_deref() {
        Some(h) => h,
        None => &stack_fmt[..fmt_len],
    };

    if let Some((KIND_STR, data_sid)) = decode_tag(data_arg) {
        let d_idx = data_sid as usize;
        if d_idx < arena.strings_len {
            if arena.direct_host_buf_view && arena.current_buf_str_id == Some(data_sid) {
                let copy = arena.str_bytes(data_sid).to_vec();
                return eval_lua_string_unpack_ext(ctx, arena, fmt_slice, &copy, pos);
            }
            let detached = core::mem::take(&mut arena.strings[d_idx]);
            let res = eval_lua_string_unpack_ext(ctx, arena, fmt_slice, &detached, pos);
            arena.strings[d_idx] = detached;
            arena.sync_str_desc(d_idx);
            return res;
        }
    }
    let data = format_dyn_val_bytes(arena, data_arg);
    eval_lua_string_unpack_ext(ctx, arena, fmt_slice, &data, pos)
}

fn dispatch_utf8_builtin(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    builtin_id: u64,
    args: &[u64],
) -> u64 {
    match builtin_id {
        x if x == GeneralBuiltin::Utf8Char as u64 => {
            super::utf8_lib::eval_utf8_char(ctx, arena, args)
        }
        x if x == GeneralBuiltin::Utf8Len as u64 => {
            super::utf8_lib::eval_utf8_len(ctx, arena, args)
        }
        x if x == GeneralBuiltin::Utf8Codepoint as u64 => {
            super::utf8_lib::eval_utf8_codepoint(ctx, arena, args)
        }
        x if x == GeneralBuiltin::Utf8Offset as u64 => {
            super::utf8_lib::eval_utf8_offset(ctx, arena, args)
        }
        x if x == GeneralBuiltin::Utf8Codes as u64 => {
            super::utf8_lib::eval_utf8_codes(ctx, arena, args)
        }
        _ => DYN_NIL,
    }
}

fn dispatch_coroutine_builtin(
    ctx_ptr: *mut JitMutatorContext,
    builtin_id: u64,
    args: &[u64],
) -> u64 {
    match builtin_id {
        x if x == GeneralBuiltin::CoroutineCreate as u64 => {
            super::coroutines::eval_coroutine_create(ctx_ptr, args)
        }
        x if x == GeneralBuiltin::CoroutineResume as u64 => {
            super::coroutines::eval_coroutine_resume(ctx_ptr, args)
        }
        x if x == GeneralBuiltin::CoroutineYield as u64 => {
            super::coroutines::eval_coroutine_yield(ctx_ptr, args)
        }
        x if x == GeneralBuiltin::CoroutineWrap as u64 => {
            super::coroutines::eval_coroutine_wrap(ctx_ptr, args)
        }
        x if x == GeneralBuiltin::CoroutineClose as u64 => {
            super::coroutines::eval_coroutine_close(ctx_ptr, args)
        }
        _ => {
            // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
            let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
                return DYN_NIL;
            };
            match builtin_id {
                x if x == GeneralBuiltin::CoroutineStatus as u64 => {
                    super::coroutines::eval_coroutine_status(ctx, arena, args)
                }
                x if x == GeneralBuiltin::CoroutineIsyieldable as u64 => {
                    super::coroutines::eval_coroutine_isyieldable(ctx, arena, args)
                }
                x if x == GeneralBuiltin::CoroutineRunning as u64 => {
                    super::coroutines::eval_coroutine_running(arena)
                }
                _ => DYN_NIL,
            }
        }
    }
}

/// Zero-copy single- and multi-return `string.byte(s [, i [, j]])`.
fn eval_string_byte_builtin(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    args: &[u64],
) -> u64 {
    let Some(a0) = check_string_arg(ctx, arena, args, 0, "byte") else {
        return DYN_NIL;
    };
    let Some(i) = opt_integer_arg(ctx, arena, args, 1, 1, "byte") else {
        return DYN_NIL;
    };
    let Some(j) = opt_integer_arg(ctx, arena, args, 2, i, "byte") else {
        return DYN_NIL;
    };
    const MAX_STRING_BYTE_RESULTS: usize = 1_000_000;
    let mut multi_rets = core::mem::take(&mut arena.multi_rets);
    if let Some(s) = arena.get_bytes(a0) {
        let (s0, e0) = resolve_lua_sub_bounds(s.len(), i, j);
        if s0 >= e0 {
            arena.multi_rets = multi_rets;
            ctx.multi_rets_dirty = super::MULTI_RET_ZERO;
            return DYN_NIL;
        }
        let span = e0 - s0;
        if span > MAX_STRING_BYTE_RESULTS {
            arena.multi_rets = multi_rets;
            return raise_dynamic_error(ctx, arena, "string slice too long");
        }
        ctx.fuel = ctx.fuel.saturating_sub(span as i64);
        let first = encode_inline_int(i64::from(s[s0]));
        if e0 > s0 + 1 {
            multi_rets.reserve(e0 - s0 - 1);
            multi_rets.extend(s[s0 + 1..e0].iter().map(|&b| encode_inline_int(i64::from(b))));
        }
        arena.multi_rets = multi_rets;
        return first;
    }
    arena.multi_rets = multi_rets;
    let s = format_dyn_val_bytes(arena, a0);
    let (s0, e0) = resolve_lua_sub_bounds(s.len(), i, j);
    if s0 >= e0 {
        ctx.multi_rets_dirty = super::MULTI_RET_ZERO;
        return DYN_NIL;
    }
    if e0 - s0 > MAX_STRING_BYTE_RESULTS {
        return raise_dynamic_error(ctx, arena, "string slice too long");
    }
    ctx.fuel = ctx.fuel.saturating_sub((e0 - s0) as i64);
    let slice = &s[s0..e0];
    if slice.len() > 1 {
        arena.multi_rets.reserve(slice.len() - 1);
        arena.multi_rets.extend(slice[1..].iter().map(|&b| encode_inline_int(i64::from(b))));
    }
    encode_inline_int(i64::from(slice[0]))
}

fn dispatch_internal_host_builtin(
    ctx_ptr: *mut JitMutatorContext,
    builtin_id: u64,
    args: &[u64],
) -> u64 {
    if builtin_id == GeneralBuiltin::HostCall as u64 {
        let Some(id_val) = args.first().copied() else {
            return DYN_NIL;
        };
        let fn_id = (id_val & 0xFFFF_FFFF) as u32;
        return crate::lua::host::invoke_host_callback(ctx_ptr, fn_id, &args[1..]);
    }
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, host, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let id = (args.first().copied().unwrap_or(0) & 0xFFFF_FFFF) as u32;
    match builtin_id {
        x if x == GeneralBuiltin::HostFnVal as u64 => {
            let max_id = host.host_registry.map_or(0, |r| r.len());
            let clean_id = id & (super::fast_types::HOST_CLOSURE_BIT - 1);
            if clean_id != id || (clean_id as usize) >= max_id {
                return DYN_NIL;
            }
            make_tagged(super::KIND_CLOSURE, super::fast_types::HOST_CLOSURE_BIT | clean_id)
        }
        x if x == GeneralBuiltin::HostModule as u64 => {
            let Some(reg) = host.host_registry else {
                return DYN_NIL;
            };
            crate::lua::host::ensure_host_module_table(ctx, arena, reg, id)
        }
        x if x == GeneralBuiltin::StdlibTable as u64 => {
            crate::lua::host::ensure_stdlib_namespace_table(ctx, arena, id)
        }
        _ => DYN_NIL,
    }
}

fn eval_string_format_builtin(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    let a0 = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        let Some(v0) = check_string_arg(ctx, arena, args, 0, "format") else {
            return DYN_NIL;
        };
        v0
    };
    let tail = if args.len() > 1 { &args[1..] } else { &[] };
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let needs_ts = unsafe { ctx_and_arena(ctx_ptr) }.is_some_and(|(_, _, arena)| {
        tail.iter().any(|&v| {
            super::metatables::get_metamethod(arena, v, b"__tostring").is_some()
                || super::metatables::get_metamethod(arena, v, b"__name").is_some()
        })
    });
    if needs_ts {
        let fmt_bytes = {
            // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
            let Some((_, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
                return DYN_NIL;
            };
            format_dyn_val_bytes(arena, a0)
        };
        let _pin = super::runtime_builtins::TempArgsPinGuard::pin(ctx_ptr, tail);
        let mut out_buf = Vec::with_capacity(fmt_bytes.len().saturating_add(32));
        let res = format::eval_lua_string_format_with_meta(ctx_ptr, &fmt_bytes, tail, &mut out_buf);
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        if ctx.status != 0 {
            return DYN_NIL;
        }
        arena.multi_rets.clear();
        ctx.multi_rets_dirty = 0;
        if let Err(err_opt) = res {
            return match err_opt {
                Some(msg) => raise_dynamic_error(ctx, arena, msg),
                None => DYN_NIL,
            };
        }
        return arena.alloc_owned_bytes(out_buf);
    }
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this JIT invocation.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    arena.multi_rets.clear();
    ctx.multi_rets_dirty = 0;
    let mut scratch = core::mem::take(&mut arena.fmt_scratch);
    scratch.clear();
    let res = if let Some(fmt) = arena.get_bytes(a0) {
        eval_lua_string_format_into(arena, fmt, tail, &mut scratch)
    } else {
        let fmt = format_dyn_val_bytes(arena, a0);
        eval_lua_string_format_into(arena, &fmt, tail, &mut scratch)
    };
    if let Err(msg) = res {
        arena.fmt_scratch = scratch;
        return raise_dynamic_error(ctx, arena, msg);
    }
    let out = arena.alloc_bytes(&scratch);
    arena.fmt_scratch = scratch;
    out
}

fn eval_string_rep(ctx: &mut JitMutatorContext, arena: &mut GeneralHostArena, args: &[u64]) -> u64 {
    let Some(a0) = check_string_arg(ctx, arena, args, 0, "rep") else {
        return DYN_NIL;
    };
    let Some(raw_n) = check_integer_arg(ctx, arena, args, 1, "rep") else {
        return DYN_NIL;
    };
    let has_sep = args.get(2).is_some_and(|&v| v != DYN_NIL);
    let sep_val = if has_sep {
        let Some(sv) = check_string_arg(ctx, arena, args, 2, "rep") else {
            return DYN_NIL;
        };
        Some(sv)
    } else {
        None
    };
    if raw_n <= 0 {
        return make_tagged(KIND_STR, 0);
    }
    let Ok(n) = usize::try_from(raw_n) else {
        let s = format_dyn_val_bytes(arena, a0);
        let sep = sep_val.map(|v| format_dyn_val_bytes(arena, v)).unwrap_or_default();
        if s.is_empty() && sep.is_empty() {
            return make_tagged(KIND_STR, 0);
        }
        return raise_dynamic_error(ctx, arena, super::ERR_RESULTING_STRING_TOO_LARGE);
    };
    let max_bytes = arena.max_str_bytes();
    if !has_sep {
        if let Some(s) = arena.get_bytes(a0) {
            if s.is_empty() {
                return make_tagged(KIND_STR, 0);
            }
            if n == 1
                && matches!(decode_tag(a0), Some((KIND_STR, sid)) if (sid as usize) < arena.const_str_count)
            {
                return a0;
            }
            let Some(total) = s.len().checked_mul(n).filter(|&t| t <= max_bytes) else {
                return raise_dynamic_error(ctx, arena, super::ERR_RESULTING_STRING_TOO_LARGE);
            };
            if !arena.can_reserve_total_bytes(total) {
                arena.raise_arena_oom();
                ctx.check_arena_oom(arena);
                return DYN_NIL;
            }
            if s.len() == 1 {
                let b = s[0];
                let out = arena.alloc_str_with(|slot| slot.resize(total, b));
                ctx.check_arena_oom(arena);
                return out;
            }
        }
    }
    let s = format_dyn_val_bytes(arena, a0);
    let sep = sep_val.map(|v| format_dyn_val_bytes(arena, v)).unwrap_or_default();
    if s.is_empty() && (n <= 1 || sep.is_empty()) {
        return make_tagged(KIND_STR, 0);
    }
    let total_opt = s
        .len()
        .checked_mul(n)
        .and_then(|sl| sep.len().checked_mul(n - 1).and_then(|sepl| sl.checked_add(sepl)))
        .filter(|&t| t <= max_bytes);
    let Some(total) = total_opt else {
        return raise_dynamic_error(ctx, arena, super::ERR_RESULTING_STRING_TOO_LARGE);
    };
    if !arena.can_reserve_total_bytes(total) {
        arena.raise_arena_oom();
        ctx.check_arena_oom(arena);
        return DYN_NIL;
    }
    let out = arena.alloc_str_with(|out| {
        out.reserve(total);
        for k in 0..n {
            if k > 0 && !sep.is_empty() {
                out.extend_from_slice(&sep);
            }
            out.extend_from_slice(&s);
        }
    });
    ctx.check_arena_oom(arena);
    out
}

fn eval_string_find(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    args: &[u64],
) -> u64 {
    let Some(a0) = check_string_arg(ctx, arena, args, 0, "find") else {
        return DYN_NIL;
    };
    let Some(a1) = check_string_arg(ctx, arena, args, 1, "find") else {
        return DYN_NIL;
    };
    let Some(init) = opt_integer_arg(ctx, arena, args, 2, 1, "find") else {
        return DYN_NIL;
    };
    let plain = args.get(3).is_some_and(|&v| is_truthy(v));
    if let (Some((KIND_STR, hay_id)), Some((KIND_STR, pat_id))) = (decode_tag(a0), decode_tag(a1)) {
        let found = if let (Some(hay_b), Some(pat_b)) =
            (arena.try_str_bytes(hay_id), arena.try_str_bytes(pat_id))
        {
            match try_lua_str_find_multi_budgeted(hay_b, pat_b, init, plain, &mut ctx.fuel) {
                Ok(m) => m,
                Err(msg) => return raise_dynamic_error(ctx, arena, msg),
            }
        } else {
            None
        };
        let Some((s1, e1, caps)) = found else {
            return DYN_NIL;
        };
        let end_val = arena.alloc_int(e1 as i64);
        arena.multi_rets.push(end_val);
        for (cs, ce) in caps.into_iter().flatten() {
            let cap_val = super::utf8_lib::alloc_capture_from_str_id(arena, hay_id, cs, ce);
            arena.multi_rets.push(cap_val);
        }
        return arena.alloc_int(s1 as i64);
    }
    let hay = format_dyn_val_bytes(arena, a0);
    let pat = format_dyn_val_bytes(arena, a1);
    let found = match try_lua_str_find_multi_budgeted(&hay, &pat, init, plain, &mut ctx.fuel) {
        Ok(m) => m,
        Err(msg) => return raise_dynamic_error(ctx, arena, msg),
    };
    let Some((s1, e1, caps)) = found else {
        return DYN_NIL;
    };
    let end_val = arena.alloc_int(e1 as i64);
    arena.multi_rets.push(end_val);
    for (cs, ce) in caps.into_iter().flatten() {
        let cap_val = super::utf8_lib::alloc_capture_val(arena, &hay, cs, ce);
        arena.multi_rets.push(cap_val);
    }
    arena.alloc_int(s1 as i64)
}
