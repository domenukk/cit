//! Opt-in sandboxed ISO Lua 5.4 `loadfile`, yieldable `dofile`, and scoped
//! `os.{getenv, remove, rename, tmpname}` helpers for [`super`].

#[cfg(not(target_family = "wasm"))]
use std::io::Read;

use super::super::super::fast_types::MULTI_RET_ONE;
use super::super::super::runtime::{
    ctx_and_arena, format_dyn_val_bytes, is_string_or_number, jit_gen_call_reg, raise_dynamic_error,
};
use super::super::super::{GeneralHostArena, DYN_NIL, DYN_TRUE};
use super::super::env_and_loader::eval_load_builtin;
use super::super::table_meta::check_string_arg;
use super::{
    normalize_mem_path, open_file_backend, return_io_fail, FileBackend, IoStorage, ERRNO_EACCES,
    ERRNO_EIO, ERRNO_ENOENT,
};
use crate::jit::mutator_jit::JitMutatorContext;

use std::sync::atomic::{AtomicUsize, Ordering};

#[cfg(not(target_family = "wasm"))]
use super::scoped_fs::ScopedDirHandle;

/// Attach `O_NOFOLLOW` to `opts` on supported Unix platforms to refuse leaf symlinks atomically.
#[cfg(not(target_family = "wasm"))]
pub(crate) fn apply_open_nofollow(opts: &mut std::fs::OpenOptions) {
    #[cfg(any(
        target_os = "linux",
        target_os = "android",
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly",
        target_os = "illumos",
        target_os = "solaris"
    ))]
    {
        use std::os::unix::fs::OpenOptionsExt as _;

        use super::scoped_fs::O_NOFOLLOW_FLAG;
        opts.custom_flags(O_NOFOLLOW_FLAG);
    }
    #[cfg(not(any(
        target_os = "linux",
        target_os = "android",
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly",
        target_os = "illumos",
        target_os = "solaris"
    )))]
    let _ = opts;
}

/// Atomically reserve `add` units on `counter` without exceeding `limit`.
pub(crate) fn try_reserve_budget(counter: &AtomicUsize, add: usize, limit: usize) -> bool {
    if add == 0 {
        return true;
    }
    let mut cur = counter.load(Ordering::Relaxed);
    loop {
        let Some(next) = cur.checked_add(add).filter(|&n| n <= limit) else {
            return false;
        };
        match counter.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return true,
            Err(actual) => cur = actual,
        }
    }
}

/// Read the entire contents of `filename` via the active opt-in `LuaIoPolicy`.
pub(crate) fn open_file_bytes_for_read(
    arena: &mut GeneralHostArena,
    filename: &str,
) -> Result<Vec<u8>, (String, i64)> {
    let pm = super::ParsedMode::READ_ONLY;
    let backend = open_file_backend(arena, filename, pm)?;
    let max_bytes = arena.max_str_bytes();
    match backend {
        FileBackend::Memory { data, .. } => {
            let g = data.lock();
            if g.len() > max_bytes {
                return Err((String::from("File too large"), ERRNO_EIO));
            }
            Ok(g.clone())
        }
        #[cfg(not(target_family = "wasm"))]
        FileBackend::Host { file, .. } => {
            let mut out = Vec::new();
            file.take((max_bytes as u64).saturating_add(1)).read_to_end(&mut out).map_err(|e| {
                (format!("{filename}: {e}"), e.raw_os_error().map_or(ERRNO_EIO, i64::from))
            })?;
            if out.len() > max_bytes {
                return Err((String::from("File too large"), ERRNO_EIO));
            }
            Ok(out)
        }
        _ => Err((String::from("Bad file descriptor"), ERRNO_EIO)),
    }
}

/// Strip UTF-8 BOM (`\xEF\xBB\xBF`) and initial `#...` shebang line per Lua 5.4 `luaL_loadfilex`,
/// preserving line numbers for text chunks and handling `#comment\0\n\x1bLua` binary files.
fn preprocess_loadfile_bytes(raw: &[u8]) -> Vec<u8> {
    let after_bom = raw.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(raw);
    let Some(after_hash) = after_bom.strip_prefix(b"#") else {
        return after_bom.to_vec();
    };
    let Some(nl_pos) = after_hash.iter().position(|&b| b == b'\n') else {
        return Vec::new();
    };
    let tail = &after_hash[nl_pos + 1..];
    if tail.starts_with(b"\x1b") {
        // Binary chunk preceded by `#...\n`: drop the entire comment line including `\n`.
        tail.to_vec()
    } else {
        // Text chunk preceded by `#...\n`: keep the leading `\n` so line 2 stays line 2!
        let mut out = Vec::with_capacity(1 + tail.len());
        out.push(b'\n');
        out.extend_from_slice(tail);
        out
    }
}

/// Evaluate ISO Lua 5.4 §6.1 `loadfile([filename [, mode [, env]]])`.
pub(crate) fn eval_loadfile(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    let load_args = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        let fname = match args.first().copied() {
            None => return return_io_fail(ctx, arena, "stdin loadfile unsupported", ERRNO_EIO),
            Some(v) if v == DYN_NIL => {
                return return_io_fail(ctx, arena, "stdin loadfile unsupported", ERRNO_EIO);
            }
            Some(_) => {
                let Some(fv) = check_string_arg(ctx, arena, args, 0, "loadfile") else {
                    return DYN_NIL;
                };
                String::from_utf8_lossy(&format_dyn_val_bytes(arena, fv)).into_owned()
            }
        };
        let raw = match open_file_bytes_for_read(arena, &fname) {
            Ok(b) => b,
            Err((msg, errno)) => {
                let full = if msg.starts_with(&fname) {
                    format!("cannot open {msg}")
                } else {
                    format!("cannot open {fname}: {msg}")
                };
                return return_io_fail(ctx, arena, &full, errno);
            }
        };
        let prepared = preprocess_loadfile_bytes(&raw);
        let chunk_v = arena.alloc_owned_bytes(prepared);
        let cname_v = arena.alloc_bytes(format!("@{fname}").as_bytes());
        let mut la = vec![chunk_v, cname_v];
        if args.len() >= 2 {
            la.push(args[1]);
        }
        if args.len() >= 3 {
            la.push(args[2]);
        }
        la
    };
    eval_load_builtin(ctx_ptr, &load_args)
}

/// Evaluate ISO Lua 5.4 §6.1 `dofile([filename])` (yieldable across `coroutine.yield`).
pub(crate) fn eval_dofile(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    let first_only: &[u64] = if args.is_empty() { &[] } else { &args[..1] };
    let fn_val = eval_loadfile(ctx_ptr, first_only);
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let aborted_or_err = unsafe { ctx_and_arena(ctx_ptr) }.and_then(|(ctx, _, arena)| {
        if ctx.status != 0 {
            return Some(DYN_NIL);
        }
        if fn_val == DYN_NIL {
            let msg = arena
                .multi_rets
                .first()
                .copied()
                .filter(|&v| is_string_or_number(arena, v))
                .map(|v| String::from_utf8_lossy(&format_dyn_val_bytes(arena, v)).into_owned())
                .unwrap_or_else(|| String::from("cannot open file"));
            arena.multi_rets.clear();
            return Some(raise_dynamic_error(ctx, arena, msg));
        }
        arena.multi_rets.clear();
        ctx.multi_rets_dirty = MULTI_RET_ONE;
        None
    });
    if let Some(err_ret) = aborted_or_err {
        return err_ret;
    }
    jit_gen_call_reg(ctx_ptr, fn_val, 0, DYN_NIL, DYN_NIL, DYN_NIL)
}

/// Evaluate scoped ISO Lua 5.4 §6.9 `os.getenv(varname)` against `LuaConfig::env_vars`.
pub(crate) fn eval_os_getenv(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let Some(kv) = check_string_arg(ctx, arena, args, 0, "getenv") else {
        return DYN_NIL;
    };
    let key = String::from_utf8_lossy(&format_dyn_val_bytes(arena, kv)).into_owned();
    ctx.multi_rets_dirty = MULTI_RET_ONE;
    let val_opt = arena.io_state.as_ref().and_then(|s| s.env_vars.get(&key).cloned());
    match val_opt {
        Some(v) => arena.alloc_bytes(v.as_bytes()),
        None => DYN_NIL,
    }
}

#[cfg(not(target_family = "wasm"))]
fn create_scoped_tmp_in_dir(
    dir: &ScopedDirHandle,
    seq_ctr: &std::sync::atomic::AtomicU64,
) -> Result<String, String> {
    let pid = std::process::id();
    for _ in 0..256 {
        let seq = seq_ctr.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let name = format!(".cit_lua_tmp_{pid}_{seq}");
        match dir.create_tmpfile(&name) {
            Ok(Some(path)) => return Ok(path),
            Ok(None) => continue,
            Err(msg) => return Err(msg),
        }
    }
    Err(String::from("unable to generate a unique filename"))
}

/// Evaluate scoped ISO Lua 5.4 §6.9 `os.tmpname()`, creating an empty unique file inside the root.
pub(crate) fn eval_os_tmpname(ctx_ptr: *mut JitMutatorContext, _args: &[u64]) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let Some(io_st) = arena.io_state.as_mut() else {
        return DYN_NIL;
    };
    static TMPNAME_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let vfs_bytes = std::sync::Arc::clone(&io_st.vfs_bytes);
    let path_str = match &mut io_st.storage {
        IoStorage::Memory { files } => {
            if files.len() >= super::MAX_MEMORY_VFS_FILES {
                return raise_dynamic_error(ctx, arena, "unable to generate a unique filename");
            }
            let mut chosen = None;
            for _ in 0..1_024 {
                let seq = TMPNAME_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let name = format!("cit_tmp_{seq}");
                if !files.contains_key(&name) {
                    files.insert(name.clone(), super::VfsFileData::new(vfs_bytes));
                    chosen = Some(format!("/tmp/{name}"));
                    break;
                }
            }
            let Some(path) = chosen else {
                return raise_dynamic_error(ctx, arena, "unable to generate a unique filename");
            };
            path
        }
        #[cfg(not(target_family = "wasm"))]
        IoStorage::ScopedDir { dir } => match create_scoped_tmp_in_dir(dir, &TMPNAME_SEQ) {
            Ok(path) => path,
            Err(msg) => return raise_dynamic_error(ctx, arena, msg),
        },
    };
    ctx.multi_rets_dirty = MULTI_RET_ONE;
    arena.alloc_bytes(path_str.as_bytes())
}

/// Evaluate scoped ISO Lua 5.4 §6.9 `os.remove(filename)`.
pub(crate) fn eval_os_remove(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let Some(fv) = check_string_arg(ctx, arena, args, 0, "remove") else {
        return DYN_NIL;
    };
    let fname = String::from_utf8_lossy(&format_dyn_val_bytes(arena, fv)).into_owned();
    let res: Result<(), (String, i64)> = match arena.io_state.as_mut().map(|s| &mut s.storage) {
        None => Err((String::from("I/O disabled by sandbox policy"), ERRNO_EACCES)),
        Some(IoStorage::Memory { files }) => normalize_mem_path(&fname).and_then(|k| {
            files
                .remove(&k)
                .map(|_| ())
                .ok_or_else(|| (format!("{fname}: No such file or directory"), ERRNO_ENOENT))
        }),
        #[cfg(not(target_family = "wasm"))]
        Some(IoStorage::ScopedDir { dir }) => dir.remove_file(&fname),
    };
    match res {
        Ok(()) => {
            ctx.multi_rets_dirty = MULTI_RET_ONE;
            DYN_TRUE
        }
        Err((msg, errno)) => return_io_fail(ctx, arena, &msg, errno),
    }
}

/// Evaluate scoped ISO Lua 5.4 §6.9 `os.rename(oldname, newname)`.
pub(crate) fn eval_os_rename(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let Some(ov) = check_string_arg(ctx, arena, args, 0, "rename") else {
        return DYN_NIL;
    };
    let Some(nv) = check_string_arg(ctx, arena, args, 1, "rename") else {
        return DYN_NIL;
    };
    let old_s = String::from_utf8_lossy(&format_dyn_val_bytes(arena, ov)).into_owned();
    let new_s = String::from_utf8_lossy(&format_dyn_val_bytes(arena, nv)).into_owned();
    let res: Result<(), (String, i64)> = match arena.io_state.as_mut().map(|s| &mut s.storage) {
        None => Err((String::from("I/O disabled by sandbox policy"), ERRNO_EACCES)),
        Some(IoStorage::Memory { files }) => {
            let ok = normalize_mem_path(&old_s);
            let nk = normalize_mem_path(&new_s);
            match (ok, nk) {
                (Ok(k1), Ok(k2)) => match files.remove(&k1) {
                    Some(data) => {
                        files.insert(k2, data);
                        Ok(())
                    }
                    None => Err((String::from("No such file or directory"), ERRNO_ENOENT)),
                },
                (Err(e), _) | (_, Err(e)) => Err(e),
            }
        }
        #[cfg(not(target_family = "wasm"))]
        Some(IoStorage::ScopedDir { dir }) => dir.rename_file(&old_s, &new_s),
    };
    match res {
        Ok(()) => {
            ctx.multi_rets_dirty = MULTI_RET_ONE;
            DYN_TRUE
        }
        Err((msg, errno)) => return_io_fail(ctx, arena, &msg, errno),
    }
}
