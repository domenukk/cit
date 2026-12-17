//! Complete ISO Lua 5.4 §6.10 `debug.getinfo` (`S`, `l`, `n`, `u`, `t`, `f`, `L`, `r`) and
//! `debug.traceback` (10+11 frame truncation, hooks, metamethods, qualified C names, coroutines).

use core::fmt::Write as _;

use super::super::coroutines::{
    find_saved_thread_holder, is_running_thread, CoroutineStatus, CORO_WRAP_BIT, MAIN_THREAD_ID,
};
use super::super::fast_types::{BUILTIN_CLOSURE_BIT, HOST_CLOSURE_BIT, MULTI_RET_ONE};
use super::super::ir::{GeneralFuncIr, GeneralStmt};
use super::super::metatables::CLOSURE_INST_BIT;
use super::super::runtime::{
    coerce_to_int, ctx_and_arena, dyn_val_diag_type_name, format_bad_arg_error,
    format_dyn_val_bytes, is_string_or_number, raise_dynamic_error,
};
use super::super::utf8_lib::ITER_CLOSURE_BIT;
use super::super::vm_meta::{
    builtin_traceback_name, unpack_frame_entry, ResolvedFrame, FRAME_TAG_BUILTIN_BIT,
    FRAME_TAG_MAIN_CHUNK,
};
use super::super::{
    decode_tag, make_tagged, GeneralHostArena, JitTableKey, DYN_FALSE, DYN_NIL, DYN_TRUE,
    KIND_CLOSURE, KIND_STR, KIND_THREAD,
};
use super::io_lib::IO_LINES_CLOSURE_BIT;
use super::table_meta::{check_string_arg, opt_integer_arg};
use super::GeneralBuiltin;
use crate::jit::mutator_jit::JitMutatorContext;

/// Maximum frames printed in the head/tail of a truncated Lua 5.4 `debug.traceback`.
const LEVELS1: usize = 10;
const LEVELS2: usize = 11;

fn collect_stmt_lines(stmts: &[GeneralStmt], out: &mut Vec<u32>) {
    for s in stmts {
        match s {
            GeneralStmt::SetLine(ln) if *ln > 0 => out.push(*ln),
            GeneralStmt::If { then_body, else_body, .. } => {
                collect_stmt_lines(then_body, out);
                collect_stmt_lines(else_body, out);
            }
            GeneralStmt::While { body, .. }
            | GeneralStmt::RepeatUntil { body, .. }
            | GeneralStmt::ForRange { body, .. }
            | GeneralStmt::ForIn { body, .. }
            | GeneralStmt::IfPreambleNotHydrated(body) => collect_stmt_lines(body, out),
            _ => {}
        }
    }
}

fn build_activelines_table(
    arena: &mut GeneralHostArena,
    func_ir: Option<&GeneralFuncIr>,
    lastlinedefined: i64,
    is_stripped: bool,
) -> u64 {
    let (tid, t_val) = arena.alloc_table();
    if t_val == DYN_NIL || is_stripped {
        return t_val;
    }
    let mut lines = Vec::new();
    if let Some(ir) = func_ir {
        collect_stmt_lines(&ir.stmts, &mut lines);
    }
    if lastlinedefined > 0 {
        lines.push(lastlinedefined as u32);
    }
    lines.sort_unstable();
    lines.dedup();
    for ln in lines {
        let is_next_arr =
            arena.tables.get(tid as usize).is_some_and(|t| ln as usize == t.array.len() + 1);
        if is_next_arr {
            if let Some(tbl) = arena.tables.get_mut(tid as usize) {
                tbl.array.push(DYN_TRUE);
                let new_len = tbl.array.len() as u32;
                arena.set_table_dense_len(tid, new_len);
            }
        } else {
            arena.table_map_set(tid, JitTableKey::Int(i64::from(ln)), DYN_TRUE);
        }
    }
    if let Some(tbl) = arena.tables.get_mut(tid as usize) {
        tbl.has_int_map_keys = !tbl.map.is_empty();
    }
    arena.sync_table_header(tid);
    t_val
}

fn format_one_frame(out: &mut String, frame: &ResolvedFrame) {
    out.push_str("\n\t");
    if frame.is_hook {
        let loc = if frame.what == "C" {
            String::from("[C]")
        } else if frame.currentline > 0 {
            format!("{}:{}", frame.short_src, frame.currentline)
        } else {
            frame.short_src.clone()
        };
        let _ = write!(out, "{loc}: in hook '?'");
        return;
    }
    if frame.what == "C" {
        if let Some(cname) = frame.traceback_c_name {
            if cname == "__close" {
                out.push_str("[C]: in metamethod 'close'");
            } else {
                let _ = write!(out, "[C]: in function '{cname}'");
            }
        } else if let Some(ref name) = frame.name {
            let _ = write!(out, "[C]: in function '{name}'");
        } else {
            out.push_str("[C]: in ?");
        }
        return;
    }
    let loc = if frame.currentline > 0 {
        format!("{}:{}", frame.short_src, frame.currentline)
    } else {
        frame.short_src.clone()
    };
    if frame.what == "main" {
        let _ = write!(out, "{loc}: in main chunk");
    } else if frame.namewhat == "metamethod" || frame.is_close_mm {
        let mm = frame.name.as_deref().unwrap_or("close");
        let _ = write!(out, "{loc}: in metamethod '{mm}'");
    } else if frame.namewhat == "for iterator" {
        let _ = write!(out, "{loc}: in for iterator 'for iterator'");
    } else if let Some(ref name) = frame.name {
        let _ = write!(out, "{loc}: in function '{name}'");
    } else if frame.linedefined > 0 {
        let _ = write!(out, "{loc}: in function <{}:{}>", frame.short_src, frame.linedefined);
    } else {
        let _ = write!(out, "{loc}: in function '?'");
    }
}

fn format_traceback_string(
    message: Option<&str>,
    frames: &[ResolvedFrame],
    skip_levels: usize,
) -> String {
    let mut out = String::new();
    if let Some(msg) = message {
        out.push_str(msg);
        out.push('\n');
    }
    out.push_str("stack traceback:");
    let slice: Vec<&ResolvedFrame> = frames.iter().rev().skip(skip_levels).collect();
    let total = slice.len();
    if total > LEVELS1 + LEVELS2 {
        for f in &slice[..LEVELS1] {
            format_one_frame(&mut out, f);
        }
        let skipped = total - (LEVELS1 + LEVELS2);
        let _ = write!(out, "\n\t...\t(skipping {skipped} levels)");
        for f in &slice[(total - LEVELS2)..] {
            format_one_frame(&mut out, f);
        }
    } else {
        for f in slice {
            format_one_frame(&mut out, f);
        }
    }
    out
}

pub(crate) fn collect_frames_for_debug(
    ctx: &JitMutatorContext,
    arena: &GeneralHostArena,
    thread_opt: Option<u32>,
    prefer_error_frames: bool,
) -> Vec<ResolvedFrame> {
    if let Some(co_id) = thread_opt {
        if is_running_thread(arena, Some(co_id)) {
            return arena.snapshot_call_frames(ctx.call_depth, ctx.current_line);
        }
        if let Some((holder_cid, saved_depth)) = find_saved_thread_holder(arena, Some(co_id)) {
            let co = &arena.coroutines[holder_cid];
            let d = saved_depth.min(co.saved_frame_trace.len());
            let mut out = Vec::with_capacity(d);
            for idx in 0..d {
                let word = co.saved_frame_trace[idx];
                let (tag, saved_line) = unpack_frame_entry(word);
                let eff_line = if idx + 1 == d && co.saved_current_line != 0 {
                    co.saved_current_line
                } else {
                    saved_line
                };
                let mut meta = co.saved_frame_meta.get(idx).copied().unwrap_or_default();
                if meta.call_diag == 0 && !meta.is_tail {
                    meta.call_diag = co.saved_frame_diag.get(idx).copied().unwrap_or(0);
                }
                out.push(arena.resolve_frame_with_meta(tag, eff_line, meta));
            }
            return out;
        }
        if co_id != MAIN_THREAD_ID {
            if let Some(co) = arena.coroutines.get(co_id as usize) {
                if matches!(co.status, CoroutineStatus::Dead) {
                    return co.error_frames.clone();
                }
            }
        }
        return Vec::new();
    }
    if prefer_error_frames && !arena.error_call_frames.is_empty() {
        return arena.error_call_frames.clone();
    }
    arena.snapshot_call_frames(ctx.call_depth, ctx.current_line)
}

/// Evaluate ISO Lua 5.4 §6.10 `debug.traceback([thread,] [message [, level]])`.
pub(crate) fn eval_debug_traceback(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let (thread_opt, base_idx) = match args.first().and_then(|&v| decode_tag(v)) {
        Some((KIND_THREAD, tid)) => (Some(tid), 1usize),
        _ => (None, 0usize),
    };
    let msg_val = args.get(base_idx).copied();
    let msg_str = match msg_val {
        None => None,
        Some(v) if v == DYN_NIL => None,
        Some(v) if is_string_or_number(arena, v) => {
            Some(String::from_utf8_lossy(&format_dyn_val_bytes(arena, v)).into_owned())
        }
        Some(other) => {
            ctx.multi_rets_dirty = MULTI_RET_ONE;
            return other;
        }
    };
    let default_level = if thread_opt.is_some() { 0 } else { 1 };
    let Some(level) = opt_integer_arg(ctx, arena, args, base_idx + 1, default_level, "traceback")
    else {
        return DYN_NIL;
    };
    let prefer_err = thread_opt.is_none() && !arena.error_call_frames.is_empty();
    let mut frames = collect_frames_for_debug(ctx, arena, thread_opt, prefer_err);
    let is_self_thread = thread_opt.is_none()
        || (thread_opt == Some(MAIN_THREAD_ID) && arena.running_coro.is_none())
        || thread_opt == arena.running_coro;
    if is_self_thread && !prefer_err {
        let has_tb = frames
            .last()
            .is_some_and(|f| f.what == "C" && f.traceback_c_name == Some("debug.traceback"));
        if !has_tb {
            frames.push(arena.resolve_frame_tag(
                FRAME_TAG_BUILTIN_BIT | (GeneralBuiltin::DebugTraceback as u32),
                0,
            ));
        }
    }
    let skip = usize::try_from(level.max(0)).unwrap_or(usize::MAX);
    let tb = format_traceback_string(msg_str.as_deref(), &frames, skip);
    ctx.multi_rets_dirty = MULTI_RET_ONE;
    arena.alloc_bytes(tb.as_bytes())
}

fn c_resolved_frame(name: Option<String>, cname: Option<&'static str>, fv: u64) -> ResolvedFrame {
    ResolvedFrame {
        source: String::from("=[C]"),
        short_src: String::from("[C]"),
        name,
        namewhat: "",
        traceback_c_name: cname,
        linedefined: -1,
        lastlinedefined: -1,
        currentline: -1,
        what: "C",
        is_close_mm: false,
        is_tail_call: false,
        is_hook: false,
        is_stripped: false,
        func_val: Some(fv),
        proto_id: None,
        vararg_idx: u32::MAX,
    }
}

fn resolve_closure_for_getinfo(
    arena: &GeneralHostArena,
    f_val: u64,
    payload: u32,
) -> ResolvedFrame {
    if payload != FRAME_TAG_MAIN_CHUNK
        && (payload & (HOST_CLOSURE_BIT | ITER_CLOSURE_BIT | IO_LINES_CLOSURE_BIT | CORO_WRAP_BIT))
            != 0
    {
        return c_resolved_frame(None, None, f_val);
    }
    if (payload & BUILTIN_CLOSURE_BIT) != 0 {
        let bid = payload & !BUILTIN_CLOSURE_BIT;
        return c_resolved_frame(None, builtin_traceback_name(bid), f_val);
    }
    let pid = if (payload & CLOSURE_INST_BIT) != 0 {
        arena.closures.get((payload & !CLOSURE_INST_BIT) as usize).map_or(0, |c| c.proto_id)
    } else {
        payload
    };
    let mut fr = arena.resolve_frame_tag(pid, 0);
    // Inspecting a function value directly has no active call site, so `name = nil, namewhat = ""`.
    fr.name = None;
    fr.namewhat = "";
    fr.currentline = -1;
    fr.func_val = Some(f_val);
    fr
}

fn compute_arity_info(arena: &GeneralHostArena, frame: &ResolvedFrame) -> (i64, i64, bool) {
    if frame.what == "C" {
        let nups = match frame.func_val.and_then(decode_tag) {
            Some((KIND_CLOSURE, p)) if (p & (ITER_CLOSURE_BIT | IO_LINES_CLOSURE_BIT)) != 0 => 3,
            _ => 0,
        };
        return (nups, 0, true);
    }
    if frame.what == "main" {
        let nups = match frame.func_val.and_then(decode_tag) {
            Some((KIND_CLOSURE, p)) if (p & CLOSURE_INST_BIT) != 0 => arena
                .closures
                .get((p & !CLOSURE_INST_BIT) as usize)
                .map_or(1, |c| c.upvals.len().max(1) as i64),
            _ => 1,
        };
        return (nups, 0, true);
    }
    let mut nups = match frame.func_val.and_then(decode_tag) {
        Some((KIND_CLOSURE, p)) if (p & CLOSURE_INST_BIT) != 0 => arena
            .closures
            .get((p & !CLOSURE_INST_BIT) as usize)
            .map_or(0, |c| c.upvals.len() as i64),
        Some((KIND_CLOSURE, p)) => {
            arena.proto_captured_upvals.get(p as usize).map_or(0, |v| v.len() as i64)
        }
        None => frame
            .proto_id
            .and_then(|pid| arena.proto_captured_upvals.get(pid as usize))
            .map_or(0, |v| v.len() as i64),
        _ => 0,
    };
    let ir_opt = frame.proto_id.and_then(|pid| {
        if pid == FRAME_TAG_MAIN_CHUNK {
            arena.active_chunk_debug.as_ref()?.func_ir.as_deref()
        } else {
            arena.proto_debug_info.get(pid as usize)?.func_ir.as_deref()
        }
    });
    if let Some(ir) = ir_opt {
        let has_env_name = frame.proto_id.is_some_and(|pid| {
            arena
                .proto_debug_info
                .get(pid as usize)
                .is_some_and(|d| d.upval_names.iter().any(|n| n == "_ENV"))
        });
        if !has_env_name && super::binary_chunk::stmts_use_global_env(&ir.stmts) {
            nups += 1;
        }
    }
    let (nparams, isvararg) =
        ir_opt.map_or((0, true), |ir| (i64::from(ir.num_params), ir.is_vararg));
    (nups, nparams, isvararg)
}

fn set_kv(arena: &mut GeneralHostArena, tid: u32, k: &[u8], v: u64) {
    let kv = arena.alloc_bytes(k);
    if let Some((KIND_STR, sid)) = decode_tag(kv) {
        arena.table_map_set(tid, JitTableKey::Str(sid), v);
    }
}

fn set_str(arena: &mut GeneralHostArena, tid: u32, k: &[u8], s: &str) {
    let v = arena.alloc_bytes(s.as_bytes());
    set_kv(arena, tid, k, v);
}

fn set_int(arena: &mut GeneralHostArena, tid: u32, k: &[u8], n: i64) {
    let v = arena.alloc_int(n);
    set_kv(arena, tid, k, v);
}

fn populate_getinfo_table(
    arena: &mut GeneralHostArena,
    frame: &ResolvedFrame,
    what: &[u8],
    is_hooked_frame: bool,
) -> u64 {
    let (tid, t_val) = arena.alloc_table();
    if t_val == DYN_NIL {
        return DYN_NIL;
    }
    if what.contains(&b'S') {
        set_str(arena, tid, b"source", &frame.source);
        set_str(arena, tid, b"short_src", &frame.short_src);
        set_str(arena, tid, b"what", frame.what);
        set_int(arena, tid, b"linedefined", frame.linedefined);
        set_int(arena, tid, b"lastlinedefined", frame.lastlinedefined);
    }
    if what.contains(&b'l') {
        set_int(arena, tid, b"currentline", frame.currentline);
    }
    if what.contains(&b'n') {
        set_str(arena, tid, b"namewhat", frame.namewhat);
        if let Some(ref name) = frame.name {
            if !frame.namewhat.is_empty() {
                set_str(arena, tid, b"name", name);
            }
        }
    }
    if what.contains(&b'u') {
        let (nups, nparams, isvararg) = compute_arity_info(arena, frame);
        set_int(arena, tid, b"nups", nups);
        set_int(arena, tid, b"nparams", nparams);
        set_kv(arena, tid, b"isvararg", if isvararg { DYN_TRUE } else { DYN_FALSE });
    }
    if what.contains(&b't') {
        set_kv(arena, tid, b"istailcall", if frame.is_tail_call { DYN_TRUE } else { DYN_FALSE });
    }
    if what.contains(&b'r') {
        let (ft, nt) = if is_hooked_frame {
            (i64::from(arena.gc_state.hook_ftransfer), i64::from(arena.gc_state.hook_ntransfer))
        } else {
            (0, 0)
        };
        set_int(arena, tid, b"ftransfer", ft);
        set_int(arena, tid, b"ntransfer", nt);
    }
    if what.contains(&b'f') {
        if let Some(fv) = frame.func_val {
            if let Some(pid) = frame.proto_id {
                if pid != FRAME_TAG_MAIN_CHUNK {
                    arena.gc_state.escaped_frame_protos.insert(pid);
                }
            }
            if let Some((KIND_CLOSURE, raw_cid)) = decode_tag(fv) {
                let special = HOST_CLOSURE_BIT
                    | ITER_CLOSURE_BIT
                    | IO_LINES_CLOSURE_BIT
                    | CORO_WRAP_BIT
                    | BUILTIN_CLOSURE_BIT;
                if raw_cid != FRAME_TAG_MAIN_CHUNK && (raw_cid & special) == 0 {
                    let pid = if (raw_cid & CLOSURE_INST_BIT) != 0 {
                        arena
                            .closures
                            .get((raw_cid & !CLOSURE_INST_BIT) as usize)
                            .map(|c| c.proto_id)
                    } else {
                        Some(raw_cid)
                    };
                    if let Some(p) = pid {
                        arena.gc_state.escaped_frame_protos.insert(p);
                    }
                }
            }
            set_kv(arena, tid, b"func", fv);
        } else if frame.what == "main" {
            // Synthesize a lightweight closure handle representing the running main chunk so
            // `debug.getupvalue(debug.getinfo(1).func, 1) == ("_ENV", _G)` succeeds cleanly.
            let main_fv = make_tagged(KIND_CLOSURE, FRAME_TAG_MAIN_CHUNK);
            set_kv(arena, tid, b"func", main_fv);
        }
    }
    if what.contains(&b'L') && frame.what != "C" {
        let ir_arc = frame.proto_id.and_then(|pid| {
            if pid == FRAME_TAG_MAIN_CHUNK {
                arena.active_chunk_debug.as_ref()?.func_ir.clone()
            } else {
                arena.proto_debug_info.get(pid as usize)?.func_ir.clone()
            }
        });
        let act = build_activelines_table(
            arena,
            ir_arc.as_deref(),
            frame.lastlinedefined,
            frame.is_stripped,
        );
        set_kv(arena, tid, b"activelines", act);
    }
    arena.sync_table_header(tid);
    t_val
}

/// Evaluate ISO Lua 5.4 §6.10 `debug.getinfo([thread,] f [, what])`.
pub(crate) fn eval_debug_getinfo(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let (thread_opt, base_idx) = match args.first().and_then(|&v| decode_tag(v)) {
        Some((KIND_THREAD, tid)) => (Some(tid), 1usize),
        _ => (None, 0usize),
    };
    let Some(&f_arg) = args.get(base_idx) else {
        let msg =
            format_bad_arg_error(ctx, arena, base_idx, "getinfo", "function or level expected");
        return raise_dynamic_error(ctx, arena, msg);
    };
    let what_bytes = match args.get(base_idx + 1).copied() {
        None => b"flnSrtu".to_vec(),
        Some(v) if v == DYN_NIL => b"flnSrtu".to_vec(),
        Some(_) => {
            let Some(wv) = check_string_arg(ctx, arena, args, base_idx + 1, "getinfo") else {
                return DYN_NIL;
            };
            format_dyn_val_bytes(arena, wv)
        }
    };
    for &b in &what_bytes {
        if !matches!(b, b'n' | b'S' | b'l' | b't' | b'u' | b'f' | b'L' | b'r') {
            let msg = format_bad_arg_error(ctx, arena, base_idx + 1, "getinfo", "invalid option");
            return raise_dynamic_error(ctx, arena, msg);
        }
    }
    ctx.multi_rets_dirty = MULTI_RET_ONE;
    if let Some((KIND_CLOSURE, payload)) = decode_tag(f_arg) {
        let info = resolve_closure_for_getinfo(arena, f_arg, payload);
        return populate_getinfo_table(arena, &info, &what_bytes, false);
    }
    let Some(level) = coerce_to_int(arena, f_arg) else {
        let got = dyn_val_diag_type_name(arena, f_arg);
        let msg = format_bad_arg_error(
            ctx,
            arena,
            base_idx,
            "getinfo",
            &format!("function or level expected, got {got}"),
        );
        return raise_dynamic_error(ctx, arena, msg);
    };
    if level < 0 {
        return DYN_NIL;
    }
    let is_current = is_running_thread(arena, thread_opt);
    if level == 0 && is_current {
        let self_fn =
            make_tagged(KIND_CLOSURE, BUILTIN_CLOSURE_BIT | (GeneralBuiltin::DebugGetinfo as u32));
        let self_fr = arena
            .resolve_frame_tag(FRAME_TAG_BUILTIN_BIT | (GeneralBuiltin::DebugGetinfo as u32), 0);
        let mut fr = self_fr;
        fr.func_val = Some(self_fn);
        return populate_getinfo_table(arena, &fr, &what_bytes, false);
    }
    let mut frames = collect_frames_for_debug(ctx, arena, thread_opt, false);
    let other_co = (!is_current).then_some(thread_opt).flatten();
    if other_co.is_none()
        && frames.last().is_some_and(|f| f.what == "C" && f.name.as_deref() == Some("getinfo"))
    {
        frames.pop();
    }
    if other_co.is_some()
        && frames
            .last()
            .is_some_and(|f| f.what == "C" && f.traceback_c_name == Some("coroutine.yield"))
        && level >= 1
    {
        frames.pop();
        let Ok(idx) = usize::try_from(level - 1) else {
            return DYN_NIL;
        };
        let Some(fr) = frames.iter().rev().nth(idx).cloned() else {
            return DYN_NIL;
        };
        return populate_getinfo_table(arena, &fr, &what_bytes, false);
    }
    let raw_idx = if other_co.is_some() { level } else { level - 1 };
    let Ok(idx_from_top) = usize::try_from(raw_idx) else {
        return DYN_NIL;
    };
    let Some(frame) = frames.iter().rev().nth(idx_from_top).cloned() else {
        return DYN_NIL;
    };
    let is_hooked = other_co.is_none() && arena.gc_state.in_hook && idx_from_top == 1;
    populate_getinfo_table(arena, &frame, &what_bytes, is_hooked)
}
