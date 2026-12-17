//! Opt-in sandboxed ISO Lua 5.4 §6.8 `io` library, `FILE*` userdata handles, `loadfile`/`dofile`,
//! and scoped `os.{getenv, remove, rename, tmpname}`.
//!
//! Disabled by default ([`crate::lua::LuaIoPolicy::Sandboxed`]). When opted into `Memory` or
//! `ScopedDir(root)`, exposes complete Lua 5.4 file I/O without ever exposing shell execution
//! (`io.popen` / `os.execute`) or allowing path/symlink traversal outside `root`.

mod load_and_os;
mod read_write;
mod scoped_fs;

pub(crate) use self::load_and_os::{
    eval_dofile, eval_loadfile, eval_os_getenv, eval_os_remove, eval_os_rename, eval_os_tmpname,
};
pub(crate) use self::read_write::{
    eval_file_lines, eval_file_read, eval_file_write, eval_io_lines, eval_io_lines_next,
    eval_io_read, eval_io_write, IO_LINES_CLOSURE_BIT,
};

use std::collections::BTreeMap;
#[cfg(not(target_family = "wasm"))]
use std::io::{Seek, SeekFrom, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use parking_lot::Mutex;

use super::super::fast_types::{
    BUILTIN_CLOSURE_BIT, MULTI_RET_MANY, MULTI_RET_ONE, TBL_FLAG_ENV_WATCH,
};
use super::super::metatables::raw_table_get_by_bytes;
use super::super::runtime::{
    ctx_and_arena, dyn_val_diag_type_name, format_bad_arg_error, format_dyn_val_bytes,
    is_string_or_number, raise_dynamic_error,
};
use super::super::vm_meta::UserDataCell;
use super::super::{
    decode_tag, make_tagged, GeneralHostArena, JitTableKey, DYN_NIL, DYN_TRUE, KIND_CLOSURE,
    KIND_STR, KIND_TABLE, KIND_USERDATA,
};
use super::table_meta::{check_string_arg, opt_integer_arg};
use super::GeneralBuiltin;
use crate::jit::mutator_jit::JitMutatorContext;
use crate::lua::LuaIoPolicy;

/// Maximum aggregate bytes stored across all in-memory virtual files and `io.tmpfile()` handles (`64 MiB`).
pub(super) const MAX_MEMORY_VFS_BYTES: usize = 64 * 1024 * 1024;
/// Maximum number of distinct files retained in `LuaIoPolicy::Memory`.
pub(super) const MAX_MEMORY_VFS_FILES: usize = 1_024;
/// Maximum number of simultaneously open non-standard file handles (including `io.tmpfile()`).
pub(super) const MAX_OPEN_FILES: usize = 1_024;
/// Default buffer capacity for `f:setvbuf("full")` and `f:setvbuf("line")`.
pub(super) const DEFAULT_VBUF_SIZE: usize = 8_192;
/// POSIX-compatible error code constants returned as the 3rd value of failing `io`/`os` calls.
pub(super) const ERRNO_ENOENT: i64 = 2;
pub(super) const ERRNO_EIO: i64 = 5;
pub(super) const ERRNO_EBADF: i64 = 9;
pub(super) const ERRNO_EACCES: i64 = 13;
pub(super) const ERRNO_EINVAL: i64 = 22;
pub(super) const ERRNO_EMFILE: i64 = 24;
pub(super) const ERRNO_ESPIPE: i64 = 29;
#[cfg(not(target_family = "wasm"))]
pub(in super::super) use self::load_and_os::apply_open_nofollow;
pub(super) use self::load_and_os::try_reserve_budget;

/// Owned host output sink callback used by `io.stdout` / `io.write`.
pub(crate) type IoStreamSink = Arc<dyn Fn(&[u8]) + Send + Sync>;
/// Borrowed host output callback reference passed through file handle flush/write methods.
pub(super) type HostPrintFn<'a> = &'a dyn Fn(&[u8]);

/// Quota-accounted in-memory file buffer shared between [`IoStorage::Memory`] and open handles.
#[derive(Debug)]
pub(super) struct VfsFileData {
    bytes: Mutex<Vec<u8>>,
    vfs_bytes: Arc<AtomicUsize>,
}

impl VfsFileData {
    pub(super) fn new(vfs_bytes: Arc<AtomicUsize>) -> Arc<Self> {
        Arc::new(Self { bytes: Mutex::new(Vec::new()), vfs_bytes })
    }

    #[inline]
    pub(super) fn lock(&self) -> parking_lot::MutexGuard<'_, Vec<u8>> {
        self.bytes.lock()
    }

    pub(super) fn truncate_clear(&self) {
        let mut g = self.bytes.lock();
        let old = g.len();
        *g = Vec::new();
        if old > 0 {
            self.vfs_bytes.fetch_sub(old, Ordering::Relaxed);
        }
    }

    pub(super) fn write_at(
        &self,
        pos: &mut usize,
        append: bool,
        src: &[u8],
    ) -> Result<usize, (String, i64)> {
        let mut guard = self.bytes.lock();
        if append {
            *pos = guard.len();
        }
        let end = pos
            .checked_add(src.len())
            .ok_or_else(|| (String::from("File too large"), ERRNO_EIO))?;
        let old_len = guard.len();
        let growth = end.saturating_sub(old_len);
        if growth > 0 {
            if !try_reserve_budget(&self.vfs_bytes, growth, MAX_MEMORY_VFS_BYTES) {
                return Err((String::from("File too large"), ERRNO_EIO));
            }
            guard.resize(end, 0);
        }
        guard[*pos..end].copy_from_slice(src);
        *pos = end;
        Ok(growth)
    }
}

impl Drop for VfsFileData {
    fn drop(&mut self) {
        let len = self.bytes.get_mut().len();
        if len > 0 {
            self.vfs_bytes.fetch_sub(len, Ordering::Relaxed);
        }
    }
}

/// Write-buffering mode configured via `file:setvbuf(mode [, size])`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum FileBufMode {
    No,
    Full(usize),
    Line(usize),
}

/// Underlying stream backing a Lua `FILE*` userdata handle.
pub(super) enum FileBackend {
    StdIn,
    StdOut,
    StdErr,
    Memory {
        data: Arc<VfsFileData>,
        pos: usize,
        readable: bool,
        writable: bool,
        append: bool,
    },
    #[cfg(not(target_family = "wasm"))]
    Host {
        file: std::fs::File,
        readable: bool,
        writable: bool,
        append: bool,
    },
}

/// Mutable state stored inside each Lua `FILE*` full userdata slot.
pub(crate) struct LuaFileHandle {
    pub(super) backend: FileBackend,
    pub(super) closed: bool,
    pub(super) is_std: bool,
    pub(super) id_tag: u64,
    pub(super) buf_mode: FileBufMode,
    pub(super) write_buf: Vec<u8>,
    pub(super) vfs_bytes: Arc<AtomicUsize>,
    pub(super) open_files: Option<Arc<AtomicUsize>>,
}

impl Drop for LuaFileHandle {
    fn drop(&mut self) {
        if !self.write_buf.is_empty() {
            self.vfs_bytes.fetch_sub(self.write_buf.len(), Ordering::Relaxed);
        }
        if let Some(cnt) = self.open_files.take() {
            cnt.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

impl LuaFileHandle {
    pub(super) fn flush_buf(
        &mut self,
        host_print: Option<HostPrintFn<'_>>,
    ) -> Result<(), (String, i64)> {
        if self.write_buf.is_empty() {
            return Ok(());
        }
        let pending = core::mem::take(&mut self.write_buf);
        self.vfs_bytes.fetch_sub(pending.len(), Ordering::Relaxed);
        self.write_raw(&pending, host_print)
    }

    pub(super) fn write_raw(
        &mut self,
        bytes: &[u8],
        host_print: Option<HostPrintFn<'_>>,
    ) -> Result<(), (String, i64)> {
        match &mut self.backend {
            FileBackend::StdIn => Err((String::from("Bad file descriptor"), ERRNO_EBADF)),
            FileBackend::StdOut => {
                if let Some(cb) = host_print {
                    cb(bytes);
                }
                Ok(())
            }
            FileBackend::StdErr => Ok(()),
            FileBackend::Memory { data, pos, writable, append, .. } => {
                if !*writable {
                    return Err((String::from("Bad file descriptor"), ERRNO_EBADF));
                }
                let _ = data.write_at(pos, *append, bytes)?;
                Ok(())
            }
            #[cfg(not(target_family = "wasm"))]
            FileBackend::Host { file, writable, append, .. } => {
                if !*writable {
                    return Err((String::from("Bad file descriptor"), ERRNO_EBADF));
                }
                if *append {
                    file.seek(SeekFrom::End(0)).map_err(|e| {
                        (e.to_string(), e.raw_os_error().map_or(ERRNO_EIO, i64::from))
                    })?;
                }
                file.write_all(bytes)
                    .map_err(|e| (e.to_string(), e.raw_os_error().map_or(ERRNO_EIO, i64::from)))
            }
        }
    }

    pub(super) fn close_inner(
        &mut self,
        host_print: Option<HostPrintFn<'_>>,
    ) -> Result<(), (String, i64)> {
        if self.is_std {
            return Err((String::from("cannot close standard file"), ERRNO_EBADF));
        }
        if self.closed {
            return Err((String::from("attempt to use a closed file"), ERRNO_EBADF));
        }
        let flush_res = self.flush_buf(host_print);
        self.closed = true;
        self.backend = FileBackend::StdErr;
        if let Some(cnt) = self.open_files.take() {
            cnt.fetch_sub(1, Ordering::Relaxed);
        }
        flush_res
    }
}

/// Active virtual or directory-confined storage backend owned by [`VmIoState`].
#[derive(Debug)]
pub(super) enum IoStorage {
    Memory {
        files: BTreeMap<String, Arc<VfsFileData>>,
    },
    #[cfg(not(target_family = "wasm"))]
    ScopedDir {
        dir: scoped_fs::ScopedDirHandle,
    },
}

/// State of one active `io.lines` / `file:lines` iterator closure.
#[derive(Debug, Clone)]
pub(crate) struct IoLinesIter {
    pub(crate) file_val: u64,
    pub(crate) formats: Vec<u64>,
    pub(crate) auto_close: bool,
    pub(crate) alive: bool,
}

/// Per-VM runtime state for opt-in `io.*`, `loadfile`/`dofile`, and scoped `os.*`.
pub struct VmIoState {
    pub(super) storage: IoStorage,
    pub(super) vfs_bytes: Arc<AtomicUsize>,
    pub(super) open_files: Arc<AtomicUsize>,
    pub(super) env_vars: BTreeMap<String, String>,
    pub(crate) file_mt_id: u32,
    pub(crate) io_table_id: Option<u32>,
    pub(crate) stdin_val: u64,
    pub(crate) stdout_val: u64,
    pub(crate) stderr_val: u64,
    pub(crate) default_input: u64,
    pub(crate) default_output: u64,
    pub(super) next_id: u64,
    pub(crate) line_iters: Vec<IoLinesIter>,
    pub(crate) stream_sink: Option<IoStreamSink>,
}

impl core::fmt::Debug for VmIoState {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("VmIoState")
            .field("storage", &self.storage)
            .field("file_mt_id", &self.file_mt_id)
            .field("default_input", &self.default_input)
            .field("default_output", &self.default_output)
            .finish()
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct ParsedMode {
    pub readable: bool,
    pub writable: bool,
    pub create: bool,
    pub truncate: bool,
    pub append: bool,
}

impl ParsedMode {
    pub(super) const READ_ONLY: Self =
        Self { readable: true, writable: false, create: false, truncate: false, append: false };

    pub(super) const WRITE_TRUNCATE: Self =
        Self { readable: false, writable: true, create: true, truncate: true, append: false };
}

/// Strictly validate an ISO Lua 5.4 `io.open` mode string (`^[rwa]\+?b?$`).
pub(super) fn parse_open_mode(mode: &[u8]) -> Option<ParsedMode> {
    let (&first, rest) = mode.split_first()?;
    let (plus, rest2) = match rest.split_first() {
        Some((b'+', tail)) => (true, tail),
        _ => (false, rest),
    };
    let rest3 = match rest2.split_first() {
        Some((b'b', tail)) => tail,
        _ => rest2,
    };
    if !rest3.is_empty() {
        return None;
    }
    match first {
        b'r' => Some(ParsedMode {
            readable: true,
            writable: plus,
            create: false,
            truncate: false,
            append: false,
        }),
        b'w' => Some(ParsedMode {
            readable: plus,
            writable: true,
            create: true,
            truncate: true,
            append: false,
        }),
        b'a' => Some(ParsedMode {
            readable: plus,
            writable: true,
            create: true,
            truncate: false,
            append: true,
        }),
        _ => None,
    }
}

/// Normalize an in-memory VFS path, rejecting empty, NUL-containing, or out-of-root paths.
pub(super) fn normalize_mem_path(raw: &str) -> Result<String, (String, i64)> {
    if raw.is_empty() || raw.bytes().any(|b| b == 0) {
        return Err((String::from("No such file or directory"), ERRNO_ENOENT));
    }
    let trimmed = raw.strip_prefix("/tmp/").or_else(|| raw.strip_prefix("./")).unwrap_or(raw);
    if trimmed.starts_with('/') || trimmed.starts_with('\\') || trimmed.is_empty() {
        return Err((String::from("Permission denied"), ERRNO_EACCES));
    }
    let mut parts: Vec<&str> = Vec::new();
    for seg in trimmed.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            if parts.pop().is_none() {
                return Err((String::from("Permission denied"), ERRNO_EACCES));
            }
        } else {
            parts.push(seg);
        }
    }
    if parts.is_empty() {
        return Err((String::from("Invalid argument"), ERRNO_EINVAL));
    }
    Ok(parts.join("/"))
}

#[cfg(windows)]
pub(super) fn is_forbidden_windows_component(seg: &str) -> bool {
    if seg.contains(':') {
        return true;
    }
    let trimmed = seg.trim_end_matches([' ', '.']);
    let stem = trimmed.split('.').next().unwrap_or(trimmed).trim_end_matches(' ');
    matches!(
        stem.to_ascii_uppercase().as_str(),
        "CON"
            | "PRN"
            | "AUX"
            | "NUL"
            | "COM1"
            | "COM2"
            | "COM3"
            | "COM4"
            | "COM5"
            | "COM6"
            | "COM7"
            | "COM8"
            | "COM9"
            | "LPT1"
            | "LPT2"
            | "LPT3"
            | "LPT4"
            | "LPT5"
            | "LPT6"
            | "LPT7"
            | "LPT8"
            | "LPT9"
    )
}

#[inline]
pub(super) fn return_io_fail(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    msg: &str,
    errno: i64,
) -> u64 {
    let mv = arena.alloc_bytes(msg.as_bytes());
    let cv = arena.alloc_int(errno);
    arena.multi_rets.clear();
    arena.multi_rets.push(mv);
    arena.multi_rets.push(cv);
    ctx.multi_rets_dirty = MULTI_RET_MANY;
    DYN_NIL
}

pub(super) fn alloc_file_userdata(
    arena: &mut GeneralHostArena,
    backend: FileBackend,
    is_std: bool,
) -> u64 {
    let Some(io_st) = arena.io_state.as_mut() else {
        return DYN_NIL;
    };
    let open_files = if is_std {
        None
    } else {
        if !try_reserve_budget(&io_st.open_files, 1, MAX_OPEN_FILES) {
            return DYN_NIL;
        }
        Some(Arc::clone(&io_st.open_files))
    };
    io_st.next_id = io_st.next_id.wrapping_add(1);
    let id_tag = 0x1000_0000u64.wrapping_add(io_st.next_id.wrapping_mul(16));
    let mt_id = io_st.file_mt_id;
    let vfs_bytes = Arc::clone(&io_st.vfs_bytes);
    let handle = LuaFileHandle {
        backend,
        closed: false,
        is_std,
        id_tag,
        buf_mode: FileBufMode::No,
        write_buf: Vec::new(),
        vfs_bytes,
        open_files,
    };
    arena.alloc_userdata(handle, Some(mt_id)).map_or(DYN_NIL, |(_, _, tagged, _)| tagged)
}

pub(super) fn get_file_cell(arena: &GeneralHostArena, val: u64) -> Option<UserDataCell> {
    let file_mt = arena.io_state.as_ref()?.file_mt_id;
    let (KIND_USERDATA, uid) = decode_tag(val)? else {
        return None;
    };
    let slot = arena.userdata.get(uid as usize)?;
    if !slot.alive || slot.metatable != Some(file_mt) {
        return None;
    }
    let cell = slot.data.as_ref()?.clone();
    let is_file = cell.lock().is::<LuaFileHandle>();
    is_file.then_some(cell)
}

pub(super) fn require_file_cell(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    args: &[u64],
    idx: usize,
    fname: &str,
    allow_closed: bool,
) -> Option<UserDataCell> {
    let Some(&v) = args.get(idx) else {
        let msg = format_bad_arg_error(ctx, arena, idx, fname, "FILE* expected, got no value");
        let _ = raise_dynamic_error(ctx, arena, msg);
        return None;
    };
    let Some(cell) = get_file_cell(arena, v) else {
        let got = dyn_val_diag_type_name(arena, v);
        let msg =
            format_bad_arg_error(ctx, arena, idx, fname, &format!("FILE* expected, got {got}"));
        let _ = raise_dynamic_error(ctx, arena, msg);
        return None;
    };
    if !allow_closed {
        let is_closed = cell.lock().downcast_ref::<LuaFileHandle>().is_none_or(|h| h.closed);
        if is_closed {
            let _ = raise_dynamic_error(ctx, arena, "attempt to use a closed file");
            return None;
        }
    }
    Some(cell)
}

fn insert_fn(arena: &mut GeneralHostArena, tid: u32, name: &[u8], b: GeneralBuiltin) {
    let kv = arena.alloc_bytes(name);
    let fv = make_tagged(KIND_CLOSURE, BUILTIN_CLOSURE_BIT | (b as u32));
    if let Some((KIND_STR, sid)) = decode_tag(kv) {
        arena.table_map_set(tid, JitTableKey::Str(sid), fv);
    }
}

fn insert_kv(arena: &mut GeneralHostArena, tid: u32, name: &[u8], val: u64) {
    let kv = arena.alloc_bytes(name);
    if let Some((KIND_STR, sid)) = decode_tag(kv) {
        arena.table_map_set(tid, JitTableKey::Str(sid), val);
    }
}

fn build_file_metatable(arena: &mut GeneralHostArena) -> u32 {
    let (mt_id, _) = arena.alloc_table();
    let (methods_id, methods_val) = arena.alloc_table();
    for &(n, b) in &[
        (b"close".as_slice(), GeneralBuiltin::FileClose),
        (b"flush", GeneralBuiltin::FileFlush),
        (b"lines", GeneralBuiltin::FileLines),
        (b"read", GeneralBuiltin::FileRead),
        (b"seek", GeneralBuiltin::FileSeek),
        (b"setvbuf", GeneralBuiltin::FileSetvbuf),
        (b"write", GeneralBuiltin::FileWrite),
    ] {
        insert_fn(arena, methods_id, n, b);
    }
    let name_v = arena.alloc_bytes(b"FILE*");
    insert_kv(arena, mt_id, b"__name", name_v);
    insert_kv(arena, mt_id, b"__index", methods_val);
    insert_fn(arena, mt_id, b"__tostring", GeneralBuiltin::FileTostring);
    insert_fn(arena, mt_id, b"__close", GeneralBuiltin::FileGc);
    insert_fn(arena, mt_id, b"__gc", GeneralBuiltin::FileGc);
    arena.mark_table_as_metatable(mt_id);
    arena.sync_table_header(methods_id);
    arena.sync_table_header(mt_id);
    mt_id
}

/// Seed opt-in `io.*`, `loadfile`, `dofile`, and scoped `os.{getenv, remove, rename, tmpname}`.
pub(crate) fn seed_io_into_global_env(
    arena: &mut GeneralHostArena,
    gid: u32,
    policy: &LuaIoPolicy,
    env_vars: BTreeMap<String, String>,
    stream_sink: Option<IoStreamSink>,
) {
    let storage = match policy {
        LuaIoPolicy::Sandboxed => return,
        LuaIoPolicy::Memory => IoStorage::Memory { files: BTreeMap::new() },
        LuaIoPolicy::ScopedDir(dir) => {
            #[cfg(not(target_family = "wasm"))]
            {
                IoStorage::ScopedDir { dir: scoped_fs::ScopedDirHandle::open_root(dir) }
            }
            #[cfg(target_family = "wasm")]
            {
                let _ = dir;
                IoStorage::Memory { files: BTreeMap::new() }
            }
        }
    };
    let mt_id = build_file_metatable(arena);
    let (io_tid, io_val) = arena.alloc_table();
    arena.tables[io_tid as usize].flags |= TBL_FLAG_ENV_WATCH;

    arena.io_state = Some(VmIoState {
        storage,
        vfs_bytes: Arc::new(AtomicUsize::new(0)),
        open_files: Arc::new(AtomicUsize::new(0)),
        env_vars,
        file_mt_id: mt_id,
        io_table_id: Some(io_tid),
        stdin_val: DYN_NIL,
        stdout_val: DYN_NIL,
        stderr_val: DYN_NIL,
        default_input: DYN_NIL,
        default_output: DYN_NIL,
        next_id: 0,
        line_iters: Vec::new(),
        stream_sink,
    });
    let stdin_v = alloc_file_userdata(arena, FileBackend::StdIn, true);
    let stdout_v = alloc_file_userdata(arena, FileBackend::StdOut, true);
    let stderr_v = alloc_file_userdata(arena, FileBackend::StdErr, true);
    if let Some(io_st) = arena.io_state.as_mut() {
        io_st.stdin_val = stdin_v;
        io_st.stdout_val = stdout_v;
        io_st.stderr_val = stderr_v;
        io_st.default_input = stdin_v;
        io_st.default_output = stdout_v;
    }
    for &(n, b) in &[
        (b"close".as_slice(), GeneralBuiltin::IoClose),
        (b"flush", GeneralBuiltin::IoFlush),
        (b"input", GeneralBuiltin::IoInput),
        (b"lines", GeneralBuiltin::IoLines),
        (b"open", GeneralBuiltin::IoOpen),
        (b"output", GeneralBuiltin::IoOutput),
        (b"read", GeneralBuiltin::IoRead),
        (b"tmpfile", GeneralBuiltin::IoTmpfile),
        (b"type", GeneralBuiltin::IoType),
        (b"write", GeneralBuiltin::IoWrite),
    ] {
        insert_fn(arena, io_tid, n, b);
    }
    insert_kv(arena, io_tid, b"stdin", stdin_v);
    insert_kv(arena, io_tid, b"stdout", stdout_v);
    insert_kv(arena, io_tid, b"stderr", stderr_v);
    arena.sync_table_header(io_tid);

    insert_kv(arena, gid, b"io", io_val);
    insert_fn(arena, gid, b"loadfile", GeneralBuiltin::Loadfile);
    insert_fn(arena, gid, b"dofile", GeneralBuiltin::Dofile);
    if let Some(loaded_id) = arena.vm_modules.as_ref().and_then(|m| m.package_loaded_id) {
        insert_kv(arena, loaded_id, b"io", io_val);
        arena.sync_table_header(loaded_id);
    }
    if let Some((KIND_TABLE, os_tid)) = decode_tag(raw_table_get_by_bytes(arena, gid, b"os")) {
        insert_fn(arena, os_tid, b"getenv", GeneralBuiltin::OsGetenv);
        insert_fn(arena, os_tid, b"remove", GeneralBuiltin::OsRemove);
        insert_fn(arena, os_tid, b"rename", GeneralBuiltin::OsRename);
        insert_fn(arena, os_tid, b"tmpname", GeneralBuiltin::OsTmpname);
        arena.sync_table_header(os_tid);
    }
    arena.sync_table_header(gid);
}

pub(super) fn open_file_backend(
    arena: &mut GeneralHostArena,
    filename: &str,
    pm: ParsedMode,
) -> Result<FileBackend, (String, i64)> {
    let Some(io_st) = arena.io_state.as_mut() else {
        return Err((String::from("I/O disabled by sandbox policy"), ERRNO_EACCES));
    };
    let vfs_bytes = Arc::clone(&io_st.vfs_bytes);
    match &mut io_st.storage {
        IoStorage::Memory { files } => {
            const MAX_MEM_VFS_PATH_BYTES: usize = 4096;
            if filename.len() > MAX_MEM_VFS_PATH_BYTES {
                return Err((String::from("File name too long"), ERRNO_EIO));
            }
            let key = normalize_mem_path(filename)?;
            let data = if let Some(existing) = files.get(&key) {
                let arc = Arc::clone(existing);
                if pm.truncate {
                    arc.truncate_clear();
                }
                arc
            } else if pm.create {
                if files.len() >= MAX_MEMORY_VFS_FILES {
                    return Err((String::from("Too many open files"), ERRNO_EIO));
                }
                let arc = VfsFileData::new(vfs_bytes);
                files.insert(key, Arc::clone(&arc));
                arc
            } else {
                return Err((format!("{filename}: No such file or directory"), ERRNO_ENOENT));
            };
            let init_pos = if pm.append { data.lock().len() } else { 0 };
            Ok(FileBackend::Memory {
                data,
                pos: init_pos,
                readable: pm.readable,
                writable: pm.writable,
                append: pm.append,
            })
        }
        #[cfg(not(target_family = "wasm"))]
        IoStorage::ScopedDir { dir } => {
            let file = dir.open_file(filename, pm)?;
            Ok(FileBackend::Host {
                file,
                readable: pm.readable,
                writable: pm.writable,
                append: pm.append,
            })
        }
    }
}

/// Evaluate `io.open(filename [, mode])`.
pub(crate) fn eval_io_open(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let Some(fn_v) = check_string_arg(ctx, arena, args, 0, "open") else {
        return DYN_NIL;
    };
    let fname = String::from_utf8_lossy(&format_dyn_val_bytes(arena, fn_v)).into_owned();
    let mode_bytes = match args.get(1).copied() {
        None => b"r".to_vec(),
        Some(v) if v == DYN_NIL => b"r".to_vec(),
        Some(_) => {
            let Some(mv) = check_string_arg(ctx, arena, args, 1, "open") else {
                return DYN_NIL;
            };
            format_dyn_val_bytes(arena, mv)
        }
    };
    let Some(pm) = parse_open_mode(&mode_bytes) else {
        let msg = format_bad_arg_error(ctx, arena, 1, "open", "invalid mode");
        return raise_dynamic_error(ctx, arena, msg);
    };
    match open_file_backend(arena, &fname, pm) {
        Ok(backend) => {
            let fv = alloc_file_userdata(arena, backend, false);
            if fv == DYN_NIL {
                return return_io_fail(ctx, arena, "Too many open files", ERRNO_EMFILE);
            }
            ctx.multi_rets_dirty = MULTI_RET_ONE;
            fv
        }
        Err((msg, errno)) => return_io_fail(ctx, arena, &msg, errno),
    }
}

/// Evaluate `io.tmpfile()` using an isolated in-memory read/write stream.
pub(crate) fn eval_io_tmpfile(ctx_ptr: *mut JitMutatorContext, _args: &[u64]) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let Some(vfs_bytes) = arena.io_state.as_ref().map(|s| Arc::clone(&s.vfs_bytes)) else {
        return return_io_fail(ctx, arena, "I/O disabled by sandbox policy", ERRNO_EACCES);
    };
    let fv = alloc_file_userdata(
        arena,
        FileBackend::Memory {
            data: VfsFileData::new(vfs_bytes),
            pos: 0,
            readable: true,
            writable: true,
            append: false,
        },
        false,
    );
    if fv == DYN_NIL {
        return return_io_fail(ctx, arena, "Too many open files", ERRNO_EMFILE);
    }
    ctx.multi_rets_dirty = MULTI_RET_ONE;
    fv
}

/// Evaluate `io.type(obj)` -> `"file"`, `"closed file"`, or `nil`.
pub(crate) fn eval_io_type(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let Some(&v) = args.first() else {
        let msg = format_bad_arg_error(ctx, arena, 0, "type", "value expected");
        return raise_dynamic_error(ctx, arena, msg);
    };
    ctx.multi_rets_dirty = MULTI_RET_ONE;
    let Some(cell) = get_file_cell(arena, v) else {
        return DYN_NIL;
    };
    let is_closed = cell.lock().downcast_ref::<LuaFileHandle>().is_none_or(|h| h.closed);
    arena.alloc_bytes(if is_closed { b"closed file" } else { b"file" })
}

fn eval_io_default_stream(ctx_ptr: *mut JitMutatorContext, args: &[u64], is_output: bool) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let fname = if is_output { "output" } else { "input" };
    if let Some(&arg) = args.first().filter(|&&v| v != DYN_NIL) {
        let new_f = if is_string_or_number(arena, arg) {
            let path = String::from_utf8_lossy(&format_dyn_val_bytes(arena, arg)).into_owned();
            let pm = if is_output { ParsedMode::WRITE_TRUNCATE } else { ParsedMode::READ_ONLY };
            match open_file_backend(arena, &path, pm) {
                Ok(b) => {
                    let fv = alloc_file_userdata(arena, b, false);
                    if fv == DYN_NIL {
                        return raise_dynamic_error(
                            ctx,
                            arena,
                            format!("cannot open file '{path}' (Too many open files)"),
                        );
                    }
                    fv
                }
                Err((msg, _)) => {
                    return raise_dynamic_error(
                        ctx,
                        arena,
                        format!("cannot open file '{path}' ({msg})"),
                    );
                }
            }
        } else {
            if require_file_cell(ctx, arena, args, 0, fname, false).is_none() {
                return DYN_NIL;
            }
            arg
        };
        if let Some(io_st) = arena.io_state.as_mut() {
            if is_output {
                io_st.default_output = new_f;
            } else {
                io_st.default_input = new_f;
            }
        }
    }
    ctx.multi_rets_dirty = MULTI_RET_ONE;
    arena.io_state.as_ref().map_or(DYN_NIL, |s| {
        if is_output {
            s.default_output
        } else {
            s.default_input
        }
    })
}

pub(crate) fn eval_io_input(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    eval_io_default_stream(ctx_ptr, args, false)
}

pub(crate) fn eval_io_output(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    eval_io_default_stream(ctx_ptr, args, true)
}

fn finish_close_cell(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    cell: &UserDataCell,
) -> u64 {
    let sink = arena.io_state.as_ref().and_then(|s| s.stream_sink.clone());
    let cb = sink.as_deref().map(|f| f as &dyn Fn(&[u8]));
    let res = {
        let mut g = cell.lock();
        match g.downcast_mut::<LuaFileHandle>() {
            Some(h) => h.close_inner(cb),
            None => Err((String::from("attempt to use a closed file"), ERRNO_EBADF)),
        }
    };
    match res {
        Ok(()) => {
            ctx.multi_rets_dirty = MULTI_RET_ONE;
            DYN_TRUE
        }
        Err((msg, errno)) => return_io_fail(ctx, arena, &msg, errno),
    }
}

/// Evaluate `file:close()` (and `FILE*` `__close`).
pub(crate) fn eval_file_close(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let Some(cell) = require_file_cell(ctx, arena, args, 0, "close", false) else {
        return DYN_NIL;
    };
    finish_close_cell(ctx, arena, &cell)
}

/// Evaluate `FILE*` `__gc` (silently flushes & closes open non-standard files).
pub(crate) fn eval_file_gc(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let Some(cell) = require_file_cell(ctx, arena, args, 0, "__gc", true) else {
        return DYN_NIL;
    };
    let sink = arena.io_state.as_ref().and_then(|s| s.stream_sink.clone());
    let cb = sink.as_deref().map(|f| f as &dyn Fn(&[u8]));
    if let Some(h) = cell.lock().downcast_mut::<LuaFileHandle>() {
        if !h.is_std && !h.closed {
            let _ = h.close_inner(cb);
        }
    }
    DYN_NIL
}

/// Evaluate `io.close([file])`.
pub(crate) fn eval_io_close(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    if args.is_empty() {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        let Some((_, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        let def_out = arena.io_state.as_ref().map_or(DYN_NIL, |s| s.default_output);
        return eval_file_close(ctx_ptr, &[def_out]);
    }
    eval_file_close(ctx_ptr, args)
}

/// Evaluate `file:flush()` and `io.flush()`.
pub(crate) fn eval_file_flush(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let Some(cell) = require_file_cell(ctx, arena, args, 0, "flush", false) else {
        return DYN_NIL;
    };
    let sink = arena.io_state.as_ref().and_then(|s| s.stream_sink.clone());
    let cb = sink.as_deref().map(|f| f as &dyn Fn(&[u8]));
    let res = cell
        .lock()
        .downcast_mut::<LuaFileHandle>()
        .ok_or_else(|| (String::from("Bad file descriptor"), ERRNO_EBADF))
        .and_then(|h| h.flush_buf(cb));
    match res {
        Ok(()) => {
            ctx.multi_rets_dirty = MULTI_RET_ONE;
            DYN_TRUE
        }
        Err((msg, errno)) => return_io_fail(ctx, arena, &msg, errno),
    }
}

pub(crate) fn eval_io_flush(ctx_ptr: *mut JitMutatorContext, _args: &[u64]) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let def_out = arena.io_state.as_ref().map_or(DYN_NIL, |s| s.default_output);
    let Some(cell) = get_file_cell(arena, def_out) else {
        return DYN_NIL;
    };
    if cell.lock().downcast_ref::<LuaFileHandle>().is_none_or(|h| h.closed) {
        return raise_dynamic_error(ctx, arena, "default output file is closed");
    }
    eval_file_flush(ctx_ptr, &[def_out])
}

/// Evaluate `file:seek([whence [, offset]])`.
pub(crate) fn eval_file_seek(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let Some(cell) = require_file_cell(ctx, arena, args, 0, "seek", false) else {
        return DYN_NIL;
    };
    let whence = match args.get(1).copied() {
        None => b"cur".to_vec(),
        Some(v) if v == DYN_NIL => b"cur".to_vec(),
        Some(_) => {
            let Some(wv) = check_string_arg(ctx, arena, args, 1, "seek") else {
                return DYN_NIL;
            };
            format_dyn_val_bytes(arena, wv)
        }
    };
    if !matches!(whence.as_slice(), b"set" | b"cur" | b"end") {
        let msg = format_bad_arg_error(ctx, arena, 1, "seek", "invalid option");
        return raise_dynamic_error(ctx, arena, msg);
    }
    let Some(offset) = opt_integer_arg(ctx, arena, args, 2, 0, "seek") else {
        return DYN_NIL;
    };
    let sink = arena.io_state.as_ref().and_then(|s| s.stream_sink.clone());
    let cb = sink.as_deref().map(|f| f as &dyn Fn(&[u8]));
    let res = seek_handle(&cell, &whence, offset, cb);
    match res {
        Ok(pos) => {
            ctx.multi_rets_dirty = MULTI_RET_ONE;
            arena.alloc_int(pos)
        }
        Err((msg, errno)) => return_io_fail(ctx, arena, &msg, errno),
    }
}

fn seek_handle(
    cell: &UserDataCell,
    whence: &[u8],
    offset: i64,
    host_print: Option<HostPrintFn<'_>>,
) -> Result<i64, (String, i64)> {
    let mut g = cell.lock();
    let h = g
        .downcast_mut::<LuaFileHandle>()
        .ok_or_else(|| (String::from("Bad file descriptor"), ERRNO_EBADF))?;
    h.flush_buf(host_print)?;
    match &mut h.backend {
        FileBackend::StdIn | FileBackend::StdOut | FileBackend::StdErr => {
            Err((String::from("Illegal seek"), ERRNO_ESPIPE))
        }
        FileBackend::Memory { data, pos, .. } => {
            let len = data.lock().len() as i64;
            let base = match whence {
                b"set" => 0i64,
                b"cur" => *pos as i64,
                _ => len,
            };
            let next = base
                .checked_add(offset)
                .filter(|&p| p >= 0)
                .ok_or_else(|| (String::from("Invalid argument"), ERRNO_EINVAL))?;
            let next_pos = usize::try_from(next)
                .map_err(|_| (String::from("Invalid argument"), ERRNO_EINVAL))?;
            *pos = next_pos;
            Ok(next)
        }
        #[cfg(not(target_family = "wasm"))]
        FileBackend::Host { file, .. } => {
            let sf = match whence {
                b"set" => {
                    let u = u64::try_from(offset)
                        .map_err(|_| (String::from("Invalid argument"), ERRNO_EINVAL))?;
                    SeekFrom::Start(u)
                }
                b"cur" => SeekFrom::Current(offset),
                _ => SeekFrom::End(offset),
            };
            file.seek(sf)
                .map(|p| p as i64)
                .map_err(|e| (e.to_string(), e.raw_os_error().map_or(ERRNO_EINVAL, i64::from)))
        }
    }
}

/// Evaluate `file:setvbuf(mode [, size])`.
pub(crate) fn eval_file_setvbuf(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let Some(cell) = require_file_cell(ctx, arena, args, 0, "setvbuf", false) else {
        return DYN_NIL;
    };
    let Some(mv) = check_string_arg(ctx, arena, args, 1, "setvbuf") else {
        return DYN_NIL;
    };
    let mode_b = format_dyn_val_bytes(arena, mv);
    let Some(sz) = opt_integer_arg(ctx, arena, args, 2, DEFAULT_VBUF_SIZE as i64, "setvbuf") else {
        return DYN_NIL;
    };
    let cap = sz.clamp(1, 1024 * 1024) as usize;
    let new_mode = match mode_b.as_slice() {
        b"no" => FileBufMode::No,
        b"full" => FileBufMode::Full(cap),
        b"line" => FileBufMode::Line(cap),
        _ => {
            let msg = format_bad_arg_error(ctx, arena, 1, "setvbuf", "invalid option");
            return raise_dynamic_error(ctx, arena, msg);
        }
    };
    let sink = arena.io_state.as_ref().and_then(|s| s.stream_sink.clone());
    let cb = sink.as_deref().map(|f| f as &dyn Fn(&[u8]));
    let flush_res = cell.lock().downcast_mut::<LuaFileHandle>().map(|h| {
        let r = h.flush_buf(cb);
        h.buf_mode = new_mode;
        r
    });
    if let Some(Err((msg, errno))) = flush_res {
        return return_io_fail(ctx, arena, &msg, errno);
    }
    ctx.multi_rets_dirty = MULTI_RET_ONE;
    DYN_TRUE
}

/// Evaluate `tostring(file)` -> `"file (0x...)"` or `"file (closed)"`.
pub(crate) fn eval_file_tostring(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let Some(cell) = require_file_cell(ctx, arena, args, 0, "__tostring", true) else {
        return DYN_NIL;
    };
    let text = {
        let g = cell.lock();
        match g.downcast_ref::<LuaFileHandle>() {
            Some(h) if !h.closed => format!("file (0x{:x})", h.id_tag),
            _ => String::from("file (closed)"),
        }
    };
    ctx.multi_rets_dirty = MULTI_RET_ONE;
    arena.alloc_bytes(text.as_bytes())
}
