//! ISO Lua 5.4 §6.8 `file:read` / `io.read`, `file:write` / `io.write`, and `file:lines` /
//! `io.lines` (with 4th `<close>` variable support) for [`super`].

#[cfg(not(target_family = "wasm"))]
use std::io::{Read, Seek, SeekFrom};

use super::super::super::fast_types::{MULTI_RET_MANY, MULTI_RET_ONE};
use super::super::super::num_parse::{parse_lua_float_str, parse_lua_int_str};
use super::super::super::runtime::{
    ctx_and_arena, dyn_val_diag_type_name, format_bad_arg_error, format_dyn_val_bytes,
    is_string_or_number, raise_dynamic_error,
};
use super::super::super::vm_meta::UserDataCell;
use super::super::super::{
    decode_tag, make_tagged, GeneralHostArena, DYN_NIL, KIND_CLOSURE, KIND_STR,
};
#[cfg(not(target_family = "wasm"))]
use super::ERRNO_EIO;
use super::{
    alloc_file_userdata, get_file_cell, open_file_backend, require_file_cell, return_io_fail,
    FileBackend, FileBufMode, IoLinesIter, LuaFileHandle, ERRNO_EBADF,
};
use crate::jit::mutator_jit::JitMutatorContext;

/// Maximum number of format specifiers accepted by `io.lines` / `file:lines` (Lua 5.4 `MAXARGLINE`).
const MAX_LINE_FORMATS: usize = 250;
/// Maximum byte length of a numeric literal scanned by `file:read("n")` (Lua 5.4 `L_MAXLENNUM`).
const MAX_READ_NUM_LEN: usize = 200;
/// High payload bit in `KIND_CLOSURE` encoding an `io.lines`/`file:lines` iterator (`0x0400_0000`).
pub(crate) const IO_LINES_CLOSURE_BIT: u32 = 0x0400_0000;

#[derive(Debug, Clone, Copy)]
enum ReadFormat {
    Number,
    All,
    LineChop,
    LineKeep,
    Bytes(usize),
}

enum ReadItem {
    Bytes(Vec<u8>),
    Int(i64),
    Float(f64),
    Eof,
}

fn parse_read_format(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    val: u64,
    arg_idx: usize,
    fname: &str,
) -> Option<ReadFormat> {
    if let Some(n) = arena.get_int(val).or_else(|| {
        arena.get_float(val).and_then(super::super::super::fast_types::exact_f64_to_i64)
    }) {
        return Some(ReadFormat::Bytes(usize::try_from(n.max(0)).unwrap_or(usize::MAX)));
    }
    if !is_string_or_number(arena, val) {
        let got = dyn_val_diag_type_name(arena, val);
        let msg = format_bad_arg_error(
            ctx,
            arena,
            arg_idx,
            fname,
            &format!("string expected, got {got}"),
        );
        let _ = raise_dynamic_error(ctx, arena, msg);
        return None;
    }
    let b = format_dyn_val_bytes(arena, val);
    let tail = b.strip_prefix(b"*").unwrap_or(&b);
    match tail.first().copied() {
        Some(b'n') => Some(ReadFormat::Number),
        Some(b'a') => Some(ReadFormat::All),
        Some(b'l') => Some(ReadFormat::LineChop),
        Some(b'L') => Some(ReadFormat::LineKeep),
        _ => {
            let msg = format_bad_arg_error(ctx, arena, arg_idx, fname, "invalid format");
            let _ = raise_dynamic_error(ctx, arena, msg);
            None
        }
    }
}

fn peek_byte(backend: &mut FileBackend) -> Result<Option<u8>, (String, i64)> {
    match backend {
        FileBackend::StdIn => Ok(None),
        FileBackend::StdOut | FileBackend::StdErr => {
            Err((String::from("Bad file descriptor"), ERRNO_EBADF))
        }
        FileBackend::Memory { data, pos, readable, .. } => {
            if !*readable {
                return Err((String::from("Bad file descriptor"), ERRNO_EBADF));
            }
            Ok(data.lock().get(*pos).copied())
        }
        #[cfg(not(target_family = "wasm"))]
        FileBackend::Host { file, readable, .. } => {
            if !*readable {
                return Err((String::from("Bad file descriptor"), ERRNO_EBADF));
            }
            let mut buf = [0u8; 1];
            match file.read(&mut buf) {
                Ok(0) => Ok(None),
                Ok(_) => {
                    file.seek(SeekFrom::Current(-1)).map_err(|e| {
                        (e.to_string(), e.raw_os_error().map_or(ERRNO_EIO, i64::from))
                    })?;
                    Ok(Some(buf[0]))
                }
                Err(e) => Err((e.to_string(), e.raw_os_error().map_or(ERRNO_EIO, i64::from))),
            }
        }
    }
}

fn next_byte(backend: &mut FileBackend) -> Result<Option<u8>, (String, i64)> {
    match backend {
        FileBackend::StdIn => Ok(None),
        FileBackend::StdOut | FileBackend::StdErr => {
            Err((String::from("Bad file descriptor"), ERRNO_EBADF))
        }
        FileBackend::Memory { data, pos, readable, .. } => {
            if !*readable {
                return Err((String::from("Bad file descriptor"), ERRNO_EBADF));
            }
            let g = data.lock();
            let Some(&b) = g.get(*pos) else {
                return Ok(None);
            };
            *pos += 1;
            Ok(Some(b))
        }
        #[cfg(not(target_family = "wasm"))]
        FileBackend::Host { file, readable, .. } => {
            if !*readable {
                return Err((String::from("Bad file descriptor"), ERRNO_EBADF));
            }
            let mut buf = [0u8; 1];
            match file.read(&mut buf) {
                Ok(0) => Ok(None),
                Ok(_) => Ok(Some(buf[0])),
                Err(e) => Err((e.to_string(), e.raw_os_error().map_or(ERRNO_EIO, i64::from))),
            }
        }
    }
}

fn unget_byte(backend: &mut FileBackend) {
    match backend {
        FileBackend::Memory { pos, .. } => {
            *pos = pos.saturating_sub(1);
        }
        #[cfg(not(target_family = "wasm"))]
        FileBackend::Host { file, .. } => {
            let _ = file.seek(SeekFrom::Current(-1));
        }
        _ => {}
    }
}

fn read_bytes_n(
    backend: &mut FileBackend,
    n: usize,
    max_bytes: usize,
) -> Result<ReadItem, (String, i64)> {
    if n == 0 {
        return Ok(match peek_byte(backend)? {
            Some(_) => ReadItem::Bytes(Vec::new()),
            None => ReadItem::Eof,
        });
    }
    let cap = n.min(max_bytes);
    match backend {
        FileBackend::StdIn => Ok(ReadItem::Eof),
        FileBackend::StdOut | FileBackend::StdErr => {
            Err((String::from("Bad file descriptor"), ERRNO_EBADF))
        }
        FileBackend::Memory { data, pos, readable, .. } => {
            if !*readable {
                return Err((String::from("Bad file descriptor"), ERRNO_EBADF));
            }
            let g = data.lock();
            if *pos >= g.len() {
                return Ok(ReadItem::Eof);
            }
            let end = (*pos).saturating_add(cap).min(g.len());
            let out = g[*pos..end].to_vec();
            *pos = end;
            Ok(ReadItem::Bytes(out))
        }
        #[cfg(not(target_family = "wasm"))]
        FileBackend::Host { file, readable, .. } => {
            if !*readable {
                return Err((String::from("Bad file descriptor"), ERRNO_EBADF));
            }
            let mut out = vec![0u8; cap.min(65_536)];
            let mut acc = Vec::new();
            let mut rem = cap;
            while rem > 0 {
                let ask = rem.min(out.len());
                match file.read(&mut out[..ask]) {
                    Ok(0) => break,
                    Ok(k) => {
                        acc.extend_from_slice(&out[..k]);
                        rem -= k;
                    }
                    Err(e) => {
                        return Err((e.to_string(), e.raw_os_error().map_or(ERRNO_EIO, i64::from)));
                    }
                }
            }
            Ok(if acc.is_empty() { ReadItem::Eof } else { ReadItem::Bytes(acc) })
        }
    }
}

fn read_all(backend: &mut FileBackend, max_bytes: usize) -> Result<ReadItem, (String, i64)> {
    match backend {
        FileBackend::StdIn => Ok(ReadItem::Bytes(Vec::new())),
        FileBackend::StdOut | FileBackend::StdErr => {
            Err((String::from("Bad file descriptor"), ERRNO_EBADF))
        }
        FileBackend::Memory { data, pos, readable, .. } => {
            if !*readable {
                return Err((String::from("Bad file descriptor"), ERRNO_EBADF));
            }
            let g = data.lock();
            if *pos >= g.len() {
                return Ok(ReadItem::Bytes(Vec::new()));
            }
            let end = (*pos).saturating_add(max_bytes).min(g.len());
            let out = g[*pos..end].to_vec();
            *pos = end;
            Ok(ReadItem::Bytes(out))
        }
        #[cfg(not(target_family = "wasm"))]
        FileBackend::Host { file, readable, .. } => {
            if !*readable {
                return Err((String::from("Bad file descriptor"), ERRNO_EBADF));
            }
            let mut out = Vec::new();
            file.take(max_bytes as u64)
                .read_to_end(&mut out)
                .map_err(|e| (e.to_string(), e.raw_os_error().map_or(ERRNO_EIO, i64::from)))?;
            Ok(ReadItem::Bytes(out))
        }
    }
}

fn read_line(
    backend: &mut FileBackend,
    keep_nl: bool,
    max_bytes: usize,
) -> Result<ReadItem, (String, i64)> {
    let mut out = Vec::new();
    let mut any = false;
    while out.len() < max_bytes {
        let Some(b) = next_byte(backend)? else {
            break;
        };
        any = true;
        if b == b'\n' {
            if keep_nl {
                out.push(b'\n');
            }
            break;
        }
        out.push(b);
    }
    Ok(if any { ReadItem::Bytes(out) } else { ReadItem::Eof })
}

fn read_digits(
    backend: &mut FileBackend,
    buf: &mut Vec<u8>,
    hex: bool,
    cur: &mut Option<u8>,
) -> Result<usize, (String, i64)> {
    let mut count = 0usize;
    while let Some(c) = *cur {
        let ok = if hex { c.is_ascii_hexdigit() } else { c.is_ascii_digit() };
        if !ok {
            break;
        }
        if buf.len() >= MAX_READ_NUM_LEN {
            buf.push(b'!');
            return Ok(count);
        }
        buf.push(c);
        count += 1;
        *cur = next_byte(backend)?;
    }
    Ok(count)
}

/// Scan an ISO Lua 5.4 numeral (`liolib.c:read_number`, max `L_MAXLENNUM = 200` bytes).
fn read_number(backend: &mut FileBackend) -> Result<ReadItem, (String, i64)> {
    let mut cur = next_byte(backend)?;
    while cur.is_some_and(|b| matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C)) {
        cur = next_byte(backend)?;
    }
    let mut buf = Vec::with_capacity(32);
    if let Some(s @ (b'+' | b'-')) = cur {
        buf.push(s);
        cur = next_byte(backend)?;
    }
    let mut is_hex = false;
    let mut digits = 0usize;
    if cur == Some(b'0') {
        buf.push(b'0');
        digits += 1;
        cur = next_byte(backend)?;
        if let Some(x @ (b'x' | b'X')) = cur {
            buf.push(x);
            is_hex = true;
            digits = 0;
            cur = next_byte(backend)?;
        }
    }
    digits += read_digits(backend, &mut buf, is_hex, &mut cur)?;
    if cur == Some(b'.') && buf.len() < MAX_READ_NUM_LEN {
        buf.push(b'.');
        cur = next_byte(backend)?;
        digits += read_digits(backend, &mut buf, is_hex, &mut cur)?;
    }
    let exp_byte = match (is_hex, cur) {
        (true, Some(b @ (b'p' | b'P'))) | (false, Some(b @ (b'e' | b'E'))) if digits > 0 => Some(b),
        _ => None,
    };
    if let Some(eb) = exp_byte.filter(|_| buf.len() < MAX_READ_NUM_LEN) {
        buf.push(eb);
        cur = next_byte(backend)?;
        if let Some(s @ (b'+' | b'-')) = cur {
            if buf.len() < MAX_READ_NUM_LEN {
                buf.push(s);
                cur = next_byte(backend)?;
            }
        }
        let exp_digits = read_digits(backend, &mut buf, false, &mut cur)?;
        if exp_digits == 0 {
            if cur.is_some() {
                unget_byte(backend);
            }
            return Ok(ReadItem::Eof);
        }
    }
    if cur.is_some() {
        unget_byte(backend);
    }
    if digits == 0 || buf.len() > MAX_READ_NUM_LEN {
        return Ok(ReadItem::Eof);
    }
    let Ok(s) = core::str::from_utf8(&buf) else {
        return Ok(ReadItem::Eof);
    };
    if let Some(i) = parse_lua_int_str(s) {
        return Ok(ReadItem::Int(i));
    }
    if let Some(f) = parse_lua_float_str(s) {
        return Ok(ReadItem::Float(f));
    }
    Ok(ReadItem::Eof)
}

fn exec_read_formats(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    cell: &UserDataCell,
    fmts: &[ReadFormat],
) -> u64 {
    let max_bytes = arena.max_str_bytes();
    let sink = arena.io_state.as_ref().and_then(|s| s.stream_sink.clone());
    let cb = sink.as_deref().map(|f| f as &dyn Fn(&[u8]));
    let mut items = Vec::with_capacity(fmts.len().max(1));
    let io_res: Result<(), (String, i64)> = (|| {
        let mut g = cell.lock();
        let h = g
            .downcast_mut::<LuaFileHandle>()
            .ok_or_else(|| (String::from("Bad file descriptor"), ERRNO_EBADF))?;
        h.flush_buf(cb)?;
        let default_fmt = [ReadFormat::LineChop];
        let eff = if fmts.is_empty() { &default_fmt[..] } else { fmts };
        for &fmt in eff {
            let item = match fmt {
                ReadFormat::Number => read_number(&mut h.backend)?,
                ReadFormat::All => read_all(&mut h.backend, max_bytes)?,
                ReadFormat::LineChop => read_line(&mut h.backend, false, max_bytes)?,
                ReadFormat::LineKeep => read_line(&mut h.backend, true, max_bytes)?,
                ReadFormat::Bytes(n) => read_bytes_n(&mut h.backend, n, max_bytes)?,
            };
            let is_eof = matches!(item, ReadItem::Eof);
            items.push(item);
            if is_eof {
                break;
            }
        }
        Ok(())
    })();
    if let Err((msg, errno)) = io_res {
        return return_io_fail(ctx, arena, &msg, errno);
    }
    let mut vals = Vec::with_capacity(items.len());
    for item in items {
        let v = match item {
            ReadItem::Bytes(b) => arena.alloc_owned_bytes(b),
            ReadItem::Int(i) => arena.alloc_int(i),
            ReadItem::Float(f) => arena.alloc_float(f),
            ReadItem::Eof => DYN_NIL,
        };
        vals.push(v);
    }
    let first = vals.first().copied().unwrap_or(DYN_NIL);
    arena.multi_rets.clear();
    if vals.len() > 1 {
        arena.multi_rets.extend_from_slice(&vals[1..]);
        ctx.multi_rets_dirty = MULTI_RET_MANY;
    } else {
        ctx.multi_rets_dirty = MULTI_RET_ONE;
    }
    first
}

/// Evaluate `file:read(...)`.
pub(crate) fn eval_file_read(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let Some(cell) = require_file_cell(ctx, arena, args, 0, "read", false) else {
        return DYN_NIL;
    };
    let mut fmts = Vec::with_capacity(args.len().saturating_sub(1));
    for (i, &a) in args.iter().enumerate().skip(1) {
        let Some(f) = parse_read_format(ctx, arena, a, i, "read") else {
            return DYN_NIL;
        };
        fmts.push(f);
    }
    exec_read_formats(ctx, arena, &cell, &fmts)
}

/// Evaluate `io.read(...)` on the default input file.
pub(crate) fn eval_io_read(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let def_in = arena.io_state.as_ref().map_or(DYN_NIL, |s| s.default_input);
    let Some(cell) = get_file_cell(arena, def_in) else {
        return raise_dynamic_error(ctx, arena, "standard input file is closed");
    };
    if cell.lock().downcast_ref::<LuaFileHandle>().is_none_or(|h| h.closed) {
        return raise_dynamic_error(ctx, arena, "default input file is closed");
    }
    let mut fmts = Vec::with_capacity(args.len());
    for (i, &a) in args.iter().enumerate() {
        let Some(f) = parse_read_format(ctx, arena, a, i, "read") else {
            return DYN_NIL;
        };
        fmts.push(f);
    }
    exec_read_formats(ctx, arena, &cell, &fmts)
}

fn exec_write_args(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    file_val: u64,
    cell: &UserDataCell,
    val_args: &[u64],
    arg_bias: usize,
) -> u64 {
    let max_write = arena.max_str_bytes();
    let mut combined = Vec::new();
    for (i, &v) in val_args.iter().enumerate() {
        if !is_string_or_number(arena, v) {
            let got = dyn_val_diag_type_name(arena, v);
            let msg = format_bad_arg_error(
                ctx,
                arena,
                i + arg_bias,
                "write",
                &format!("string expected, got {got}"),
            );
            return raise_dynamic_error(ctx, arena, msg);
        }
        let chunk = format_dyn_val_bytes(arena, v);
        if combined.len().saturating_add(chunk.len()) > max_write {
            return return_io_fail(ctx, arena, "File too large", super::ERRNO_EIO);
        }
        combined.extend_from_slice(&chunk);
    }
    let sink = arena.io_state.as_ref().and_then(|s| s.stream_sink.clone());
    let cb = sink.as_deref().map(|f| f as &dyn Fn(&[u8]));
    let pre_vfs = arena
        .io_state
        .as_ref()
        .map_or(0, |s| s.vfs_bytes.load(std::sync::atomic::Ordering::Relaxed));
    let res = {
        let mut g = cell.lock();
        match g.downcast_mut::<LuaFileHandle>() {
            None => Err((String::from("Bad file descriptor"), ERRNO_EBADF)),
            Some(h) => write_with_buf_mode(h, &combined, cb),
        }
    };
    let post_vfs = arena
        .io_state
        .as_ref()
        .map_or(0, |s| s.vfs_bytes.load(std::sync::atomic::Ordering::Relaxed));
    let growth = post_vfs.saturating_sub(pre_vfs);
    let fuel_cost = (combined.len().max(growth) / 256) as i64;
    if fuel_cost > 0 {
        ctx.fuel = ctx.fuel.saturating_sub(fuel_cost);
    }
    match res {
        Ok(()) => {
            ctx.multi_rets_dirty = MULTI_RET_ONE;
            file_val
        }
        Err((msg, errno)) => return_io_fail(ctx, arena, &msg, errno),
    }
}

fn write_with_buf_mode(
    h: &mut LuaFileHandle,
    bytes: &[u8],
    cb: Option<super::HostPrintFn<'_>>,
) -> Result<(), (String, i64)> {
    // Validate writability even before buffering so `io.open(f, "r"):write("x")` fails immediately.
    let writable = match &h.backend {
        FileBackend::StdIn => false,
        FileBackend::StdOut | FileBackend::StdErr => true,
        FileBackend::Memory { writable, .. } => *writable,
        #[cfg(not(target_family = "wasm"))]
        FileBackend::Host { writable, .. } => *writable,
    };
    if !writable {
        return Err((String::from("Bad file descriptor"), ERRNO_EBADF));
    }
    match h.buf_mode {
        FileBufMode::No => {
            h.flush_buf(cb)?;
            h.write_raw(bytes, cb)
        }
        FileBufMode::Full(cap) => {
            if !super::try_reserve_budget(&h.vfs_bytes, bytes.len(), super::MAX_MEMORY_VFS_BYTES) {
                h.flush_buf(cb)?;
                if bytes.len() >= cap {
                    return h.write_raw(bytes, cb);
                }
                if !super::try_reserve_budget(
                    &h.vfs_bytes,
                    bytes.len(),
                    super::MAX_MEMORY_VFS_BYTES,
                ) {
                    return Err((String::from("File too large"), super::ERRNO_EIO));
                }
            }
            h.write_buf.extend_from_slice(bytes);
            if h.write_buf.len() >= cap {
                h.flush_buf(cb)?;
            }
            Ok(())
        }
        FileBufMode::Line(cap) => {
            if !super::try_reserve_budget(&h.vfs_bytes, bytes.len(), super::MAX_MEMORY_VFS_BYTES) {
                h.flush_buf(cb)?;
                if bytes.len() >= cap {
                    return h.write_raw(bytes, cb);
                }
                if !super::try_reserve_budget(
                    &h.vfs_bytes,
                    bytes.len(),
                    super::MAX_MEMORY_VFS_BYTES,
                ) {
                    return Err((String::from("File too large"), super::ERRNO_EIO));
                }
            }
            h.write_buf.extend_from_slice(bytes);
            if let Some(last_nl) = h.write_buf.iter().rposition(|&b| b == b'\n') {
                let tail = h.write_buf.split_off(last_nl + 1);
                let head = core::mem::replace(&mut h.write_buf, tail);
                h.vfs_bytes.fetch_sub(head.len(), core::sync::atomic::Ordering::Relaxed);
                h.write_raw(&head, cb)?;
            }
            if h.write_buf.len() >= cap {
                h.flush_buf(cb)?;
            }
            Ok(())
        }
    }
}

/// Evaluate `file:write(...)` returning `file` on success or `(nil, msg, code)` on error.
pub(crate) fn eval_file_write(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let Some(cell) = require_file_cell(ctx, arena, args, 0, "write", false) else {
        return DYN_NIL;
    };
    exec_write_args(ctx, arena, args[0], &cell, &args[1..], 1)
}

/// Evaluate `io.write(...)` on the default output file.
pub(crate) fn eval_io_write(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let def_out = arena.io_state.as_ref().map_or(DYN_NIL, |s| s.default_output);
    let Some(cell) = get_file_cell(arena, def_out) else {
        return raise_dynamic_error(ctx, arena, "standard output file is closed");
    };
    if cell.lock().downcast_ref::<LuaFileHandle>().is_none_or(|h| h.closed) {
        return raise_dynamic_error(ctx, arena, "default output file is closed");
    }
    exec_write_args(ctx, arena, def_out, &cell, args, 0)
}

fn alloc_lines_iter(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    file_val: u64,
    fmt_args: &[u64],
    auto_close: bool,
    fname: &str,
) -> Option<u64> {
    if fmt_args.len() > MAX_LINE_FORMATS {
        let msg =
            format_bad_arg_error(ctx, arena, MAX_LINE_FORMATS + 1, fname, "too many arguments");
        let _ = raise_dynamic_error(ctx, arena, msg);
        return None;
    }
    let max_iters = arena.max_arena_items();
    let io_st = arena.io_state.as_mut()?;
    let idx = if let Some(pos) = io_st.line_iters.iter().position(|it| !it.alive) {
        io_st.line_iters[pos] =
            IoLinesIter { file_val, formats: fmt_args.to_vec(), auto_close, alive: true };
        pos as u32
    } else {
        if io_st.line_iters.len() >= max_iters {
            let _ = raise_dynamic_error(ctx, arena, "not enough memory");
            return None;
        }
        let id = io_st.line_iters.len() as u32;
        io_st.line_iters.push(IoLinesIter {
            file_val,
            formats: fmt_args.to_vec(),
            auto_close,
            alive: true,
        });
        id
    };
    Some(make_tagged(KIND_CLOSURE, IO_LINES_CLOSURE_BIT | idx))
}

/// Evaluate `file:lines(...)`.
pub(crate) fn eval_file_lines(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let Some(_) = require_file_cell(ctx, arena, args, 0, "lines", false) else {
        return DYN_NIL;
    };
    let Some(iter_fn) = alloc_lines_iter(ctx, arena, args[0], &args[1..], false, "lines") else {
        return DYN_NIL;
    };
    ctx.multi_rets_dirty = MULTI_RET_ONE;
    iter_fn
}

/// Evaluate `io.lines([filename, ...])`, returning `(iter, nil, nil, file)` when opening a file.
pub(crate) fn eval_io_lines(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let (file_val, fmt_slice, to_close) = match args.first().copied() {
        None => {
            let def_in = arena.io_state.as_ref().map_or(DYN_NIL, |s| s.default_input);
            (def_in, &[][..], false)
        }
        Some(v) if v == DYN_NIL => {
            let def_in = arena.io_state.as_ref().map_or(DYN_NIL, |s| s.default_input);
            (def_in, &args[1..], false)
        }
        Some(_) => {
            let Some(pv) = super::check_string_arg(ctx, arena, args, 0, "lines") else {
                return DYN_NIL;
            };
            if args.len().saturating_sub(1) > MAX_LINE_FORMATS {
                let msg = format_bad_arg_error(
                    ctx,
                    arena,
                    MAX_LINE_FORMATS + 1,
                    "lines",
                    "too many arguments",
                );
                return raise_dynamic_error(ctx, arena, msg);
            }
            let path = String::from_utf8_lossy(&format_dyn_val_bytes(arena, pv)).into_owned();
            let pm = super::ParsedMode::READ_ONLY;
            let fv = match open_file_backend(arena, &path, pm) {
                Ok(b) => {
                    let v = alloc_file_userdata(arena, b, false);
                    if v == DYN_NIL {
                        return raise_dynamic_error(
                            ctx,
                            arena,
                            format!("cannot open file '{path}' (Too many open files)"),
                        );
                    }
                    v
                }
                Err((msg, _)) => {
                    return raise_dynamic_error(
                        ctx,
                        arena,
                        format!("cannot open file '{path}' ({msg})"),
                    );
                }
            };
            (fv, &args[1..], true)
        }
    };
    let Some(cell) = get_file_cell(arena, file_val) else {
        return raise_dynamic_error(ctx, arena, "default input file is closed");
    };
    if cell.lock().downcast_ref::<LuaFileHandle>().is_none_or(|h| h.closed) {
        return raise_dynamic_error(ctx, arena, "default input file is closed");
    }
    let Some(iter_fn) = alloc_lines_iter(ctx, arena, file_val, fmt_slice, to_close, "lines") else {
        return DYN_NIL;
    };
    arena.multi_rets.clear();
    if to_close {
        arena.multi_rets.push(DYN_NIL);
        arena.multi_rets.push(DYN_NIL);
        arena.multi_rets.push(file_val);
        ctx.multi_rets_dirty = MULTI_RET_MANY;
    } else {
        ctx.multi_rets_dirty = MULTI_RET_ONE;
    }
    iter_fn
}

/// Step an `io.lines` / `file:lines` iterator closure (`IO_LINES_CLOSURE_BIT | iter_idx`).
pub(crate) fn eval_io_lines_next(ctx_ptr: *mut JitMutatorContext, iter_idx: u32) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let Some(entry) = arena
        .io_state
        .as_ref()
        .and_then(|s| s.line_iters.get(iter_idx as usize))
        .filter(|it| it.alive)
        .cloned()
    else {
        return DYN_NIL;
    };
    let Some(cell) = get_file_cell(arena, entry.file_val) else {
        return raise_dynamic_error(ctx, arena, "file is already closed");
    };
    if cell.lock().downcast_ref::<LuaFileHandle>().is_none_or(|h| h.closed) {
        return raise_dynamic_error(ctx, arena, "file is already closed");
    }
    let mut fmts = Vec::with_capacity(entry.formats.len());
    for (i, &fv) in entry.formats.iter().enumerate() {
        let Some(f) = parse_read_format(ctx, arena, fv, i, "lines") else {
            return DYN_NIL;
        };
        fmts.push(f);
    }
    let first = exec_read_formats(ctx, arena, &cell, &fmts);
    if ctx.status != 0 {
        return DYN_NIL;
    }
    // Note: if `read` failed with `(nil, msg, errno)`, `io.lines` raises `msg` as a Lua error!
    if first == DYN_NIL
        && ctx.multi_rets_dirty == MULTI_RET_MANY
        && arena.multi_rets.len() == 2
        && decode_tag(arena.multi_rets[0]).is_some_and(|(k, _)| k == KIND_STR)
        && arena.get_int(arena.multi_rets[1]).is_some()
    {
        let err_msg =
            String::from_utf8_lossy(&format_dyn_val_bytes(arena, arena.multi_rets[0])).into_owned();
        arena.multi_rets.clear();
        return raise_dynamic_error(ctx, arena, err_msg);
    }
    if first == DYN_NIL {
        arena.multi_rets.clear();
        ctx.multi_rets_dirty = MULTI_RET_ONE;
        if entry.auto_close {
            let sink = arena.io_state.as_ref().and_then(|s| s.stream_sink.clone());
            let cb = sink.as_deref().map(|f| f as &dyn Fn(&[u8]));
            if let Some(h) = cell.lock().downcast_mut::<LuaFileHandle>() {
                if !h.is_std && !h.closed {
                    let _ = h.close_inner(cb);
                }
            }
        }
    }
    first
}
