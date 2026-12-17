//! Runtime invocation, panic/error isolation, and read-only namespace sealing for [`super::LuaHostRegistry`].

use std::panic::{catch_unwind, AssertUnwindSafe};

use super::{
    marshal_arg_from_arena, marshal_ret_into_arena, measure_return_value, HostCallback,
    LuaHostCall, LuaHostRegistry, LuaValue, MarshalBudget, HOST_CALL_BASE_FUEL,
    HOST_FUEL_BYTES_PER_UNIT, MAX_HOST_MULTI_RETURNS,
};
use crate::jit::mutator_jit::general::fast_types::{
    BUILTIN_CLOSURE_BIT, HOST_CLOSURE_BIT, STDLIB_NAMESPACE_COUNT, TBL_FLAG_ENV_WATCH,
    TBL_FLAG_READONLY,
};
use crate::jit::mutator_jit::general::runtime::{
    ctx_and_arena, raise_dynamic_error, update_ctx_table_cache,
};
use crate::jit::mutator_jit::general::runtime_builtins::GeneralBuiltin;
use crate::jit::mutator_jit::general::{
    decode_tag, make_tagged, GeneralHostArena, JitTableKey, DYN_FALSE, DYN_NIL, KIND_CLOSURE,
    KIND_STR, KIND_TABLE, MAX_LUA_CALL_DEPTH,
};
use crate::jit::mutator_jit::{JitMutatorContext, JIT_STATUS_RUNTIME_ERROR, JIT_STATUS_TIMEOUT};

fn extract_panic_message(payload: Box<dyn core::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&'static str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        String::from("unknown panic payload")
    }
}

/// Allocate or retrieve the read-only Lua table for registered host module `mod_id`.
pub(crate) fn ensure_host_module_table(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    registry: &LuaHostRegistry,
    mod_id: u32,
) -> u64 {
    let idx = mod_id as usize;
    if let Some(Some(tid)) = arena.host_module_tables.get(idx).copied() {
        if (tid as usize) < arena.tables_len {
            return make_tagged(KIND_TABLE, tid);
        }
    }
    let Some(spec) = registry.modules().get(idx) else {
        return DYN_NIL;
    };
    let (tid, t_val) = arena.alloc_table();
    if t_val == DYN_NIL {
        ctx.check_arena_oom(arena);
        return DYN_NIL;
    }
    for (member_name, fn_id) in &spec.members {
        let key_v = arena.alloc_bytes(member_name.as_bytes());
        let Some((KIND_STR, sid)) = decode_tag(key_v) else {
            break;
        };
        let fn_v = make_tagged(KIND_CLOSURE, HOST_CLOSURE_BIT | *fn_id);
        arena.table_map_set(tid, JitTableKey::Str(sid), fn_v);
        if arena.oom_raised {
            break;
        }
    }
    let sealed = !arena.oom_raised && seal_table_readonly(arena, tid);
    if arena.oom_raised || !sealed {
        if let Some(tbl) = arena.tables.get_mut(tid as usize) {
            tbl.flags |= TBL_FLAG_READONLY;
        }
        arena.sync_table_header(tid);
        ctx.sync_arena_descriptors(arena);
        ctx.check_arena_oom(arena);
        return DYN_NIL;
    }
    if arena.host_module_tables.len() <= idx {
        arena.host_module_tables.resize(idx + 1, None);
    }
    arena.host_module_tables[idx] = Some(tid);
    update_ctx_table_cache(ctx, arena, tid);
    ctx.sync_arena_descriptors(arena);
    ctx.check_arena_oom(arena);
    t_val
}

/// Attach a protected metatable (`__metatable = false`) and mark table `tid` with `TBL_FLAG_READONLY`.
/// Returns `false` if arena OOM prevented sealing the protected metatable.
pub(crate) fn seal_table_readonly(arena: &mut GeneralHostArena, tid: u32) -> bool {
    if let Some(tbl) = arena.tables.get_mut(tid as usize) {
        tbl.flags |= TBL_FLAG_READONLY;
    }
    let (mt_id, mt_val) = arena.alloc_table();
    if mt_val == DYN_NIL || arena.oom_raised {
        arena.sync_table_header(tid);
        return false;
    }
    let mm_key = arena.alloc_bytes(b"__metatable");
    let Some((KIND_STR, sid)) = decode_tag(mm_key) else {
        arena.tables[mt_id as usize].flags |= TBL_FLAG_READONLY;
        arena.sync_table_header(mt_id);
        arena.sync_table_header(tid);
        return false;
    };
    arena.table_map_set(mt_id, JitTableKey::Str(sid), DYN_FALSE);
    if arena.oom_raised {
        arena.tables[mt_id as usize].flags |= TBL_FLAG_READONLY;
        arena.sync_table_header(mt_id);
        arena.sync_table_header(tid);
        return false;
    }
    arena.update_table_mm_cache(mt_id, sid, DYN_FALSE);
    arena.tables[mt_id as usize].flags |= TBL_FLAG_READONLY;
    arena.mark_table_as_metatable(mt_id);
    arena.sync_table_header(mt_id);
    if let Some(tbl) = arena.tables.get_mut(tid as usize) {
        tbl.metatable = Some(mt_id);
    }
    arena.sync_table_header(tid);
    true
}

/// Seed standard Lua 5.4 base globals (`_G`, `_VERSION`, `print`, `tostring`, `pcall`, and the
/// standard library tables) into `_G`.
pub(crate) fn seed_core_into_global_env(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    gid: u32,
) {
    const BASE_FNS: &[(&[u8], GeneralBuiltin)] = &[
        (b"assert", GeneralBuiltin::Assert),
        (b"error", GeneralBuiltin::Error),
        (b"getmetatable", GeneralBuiltin::Getmetatable),
        (b"ipairs", GeneralBuiltin::Ipairs),
        (b"next", GeneralBuiltin::Next),
        (b"pairs", GeneralBuiltin::Pairs),
        (b"pcall", GeneralBuiltin::Pcall),
        (b"print", GeneralBuiltin::Print),
        (b"rawequal", GeneralBuiltin::Rawequal),
        (b"rawlen", GeneralBuiltin::Rawlen),
        (b"select", GeneralBuiltin::Select),
        (b"setmetatable", GeneralBuiltin::Setmetatable),
        (b"tonumber", GeneralBuiltin::Tonumber),
        (b"tostring", GeneralBuiltin::Tostring),
        (b"type", GeneralBuiltin::Type),
        (b"unpack", GeneralBuiltin::TableUnpack),
        (b"warn", GeneralBuiltin::Warn),
        (b"xpcall", GeneralBuiltin::Xpcall),
    ];
    const STDLIB_NAMES: &[(&[u8], u32)] = &[
        (b"string", 0),
        (b"table", 1),
        (b"math", 2),
        (b"utf8", 3),
        (b"bit32", 4),
        (b"coroutine", 5),
    ];
    if !arena.strict_sandbox {
        insert_named_val(arena, gid, b"_G", make_tagged(KIND_TABLE, gid));
        for &(name, builtin) in
            &[(b"rawget".as_slice(), GeneralBuiltin::Rawget), (b"rawset", GeneralBuiltin::Rawset)]
        {
            let fv = make_tagged(KIND_CLOSURE, BUILTIN_CLOSURE_BIT | (builtin as u32));
            insert_named_val(arena, gid, name, fv);
        }
    }
    let ver = arena.alloc_bytes(b"Lua 5.4");
    insert_named_val(arena, gid, b"_VERSION", ver);
    for &(name, builtin) in BASE_FNS {
        let fv = make_tagged(KIND_CLOSURE, BUILTIN_CLOSURE_BIT | (builtin as u32));
        insert_named_val(arena, gid, name, fv);
    }
    if arena.is_vm_mode {
        let load_fv =
            make_tagged(KIND_CLOSURE, BUILTIN_CLOSURE_BIT | (GeneralBuiltin::Load as u32));
        insert_named_val(arena, gid, b"load", load_fv);
        if !arena.strict_sandbox {
            for &(name, builtin) in &[
                (b"require".as_slice(), GeneralBuiltin::Require),
                (b"collectgarbage", GeneralBuiltin::Collectgarbage),
            ] {
                let fv = make_tagged(KIND_CLOSURE, BUILTIN_CLOSURE_BIT | (builtin as u32));
                insert_named_val(arena, gid, name, fv);
            }
            for &(lib_name, lib_id) in &[(b"os".as_slice(), 7u32), (b"debug", 8u32)] {
                let lib_val = ensure_stdlib_namespace_table(ctx, arena, lib_id);
                insert_named_val(arena, gid, lib_name, lib_val);
            }
        }
        arena.tables[gid as usize].flags |= TBL_FLAG_ENV_WATCH;
    }
    for &(lib_name, lib_id) in STDLIB_NAMES {
        let lib_val = ensure_stdlib_namespace_table(ctx, arena, lib_id);
        insert_named_val(arena, gid, lib_name, lib_val);
    }
    arena.sync_table_header(gid);
}

/// Evaluate ISO Lua 5.4 §6.1 `print(...)`, formatting each argument with `tostring` (honoring
/// `__tostring`), joining with `'\t'`, charging deterministic fuel, and delivering the line to the
/// configured [`LuaHostRegistry`] print handler (silently discarding when none is configured).
pub(crate) fn eval_print_builtin(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    let mut line: Vec<u8> = Vec::new();
    for (idx, &arg) in args.iter().enumerate() {
        let str_val =
            crate::jit::mutator_jit::general::metatables::eval_tostring_with_meta(ctx_ptr, arg);
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this call.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        if ctx.status != 0 {
            return DYN_NIL;
        }
        let Some(bytes) = arena.get_bytes(str_val) else {
            return raise_dynamic_error(ctx, arena, "'tostring' must return a string to 'print'");
        };
        let sep_len = usize::from(idx > 0);
        let next_len = line.len().saturating_add(sep_len).saturating_add(bytes.len());
        if next_len > super::MAX_HOST_STRING_BYTES {
            return raise_dynamic_error(
                ctx,
                arena,
                format!(
                    "print line ({next_len} bytes) exceeds {}-byte limit",
                    super::MAX_HOST_STRING_BYTES
                ),
            );
        }
        if idx > 0 {
            line.push(b'\t');
        }
        line.extend_from_slice(bytes);
    }

    // SAFETY: `ctx_ptr` remains live after argument formatting.
    let Some((ctx, host, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    arena.multi_rets.clear();
    ctx.multi_rets_dirty = 0;

    let fuel_cost = HOST_CALL_BASE_FUEL
        .saturating_add((line.len() / HOST_FUEL_BYTES_PER_UNIT).min(i64::MAX as usize) as i64);
    ctx.fuel = ctx.fuel.saturating_sub(fuel_cost);
    if ctx.fuel <= 0 {
        ctx.fuel = 0;
        ctx.status = JIT_STATUS_TIMEOUT;
        ctx.sync_arena_descriptors(arena);
        return DYN_NIL;
    }

    if let Some(sink) = host.host_registry.and_then(LuaHostRegistry::print_sink).cloned() {
        match catch_unwind(AssertUnwindSafe(|| sink(&line))) {
            Ok(Ok(())) => {}
            Ok(Err(msg)) => {
                let _ = raise_dynamic_error(ctx, arena, msg);
                ctx.sync_arena_descriptors(arena);
                return DYN_NIL;
            }
            Err(payload) => {
                let pmsg = extract_panic_message(payload);
                let _ =
                    raise_dynamic_error(ctx, arena, format!("host print handler panicked: {pmsg}"));
                ctx.status = JIT_STATUS_RUNTIME_ERROR;
                ctx.sync_arena_descriptors(arena);
                return DYN_NIL;
            }
        }
    }
    ctx.multi_rets_dirty = crate::jit::mutator_jit::general::MULTI_RET_ZERO;
    ctx.sync_arena_descriptors(arena);
    DYN_NIL
}

/// Populate all registered host globals and module tables into `_G` (`gid`).
pub(crate) fn seed_host_bindings_into_global_env(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    registry: &LuaHostRegistry,
    gid: u32,
) {
    for (gname, &fn_id) in registry.globals() {
        let kv = arena.alloc_bytes(gname.as_bytes());
        if let Some((KIND_STR, sid)) = decode_tag(kv) {
            let fv = make_tagged(KIND_CLOSURE, HOST_CLOSURE_BIT | fn_id);
            arena.table_map_set(gid, JitTableKey::Str(sid), fv);
        }
    }
    let mod_count = registry.modules().len();
    for mod_idx in 0..mod_count {
        let mod_val = ensure_host_module_table(ctx, arena, registry, mod_idx as u32);
        let mname = &registry.modules()[mod_idx].name;
        let kv = arena.alloc_bytes(mname.as_bytes());
        if let Some((KIND_STR, sid)) = decode_tag(kv) {
            arena.table_map_set(gid, JitTableKey::Str(sid), mod_val);
        }
    }
    arena.sync_table_header(gid);
}

/// Stack buffer capacity for host callback arguments marshaled without heap allocation.
const INLINE_HOST_ARG_CAP: usize = 8;

struct MarshaledHostArgs {
    inline: [LuaValue; INLINE_HOST_ARG_CAP],
    heap: Vec<LuaValue>,
    len: usize,
}

impl MarshaledHostArgs {
    #[inline]
    fn from_raw(arena: &GeneralHostArena, raw_args: &[u64]) -> Result<Self, String> {
        let mut arg_budget = MarshalBudget::new();
        let mut inline = [const { LuaValue::Nil }; INLINE_HOST_ARG_CAP];
        if raw_args.len() <= INLINE_HOST_ARG_CAP {
            for (dst, &raw) in inline.iter_mut().zip(raw_args) {
                *dst = marshal_arg_from_arena(arena, raw, 0, &mut arg_budget)?;
            }
            Ok(Self { inline, heap: Vec::new(), len: raw_args.len() })
        } else {
            let mut heap = Vec::with_capacity(raw_args.len());
            for &raw in raw_args {
                heap.push(marshal_arg_from_arena(arena, raw, 0, &mut arg_budget)?);
            }
            Ok(Self { inline, heap, len: raw_args.len() })
        }
    }

    #[inline]
    fn as_slice(&self) -> &[LuaValue] {
        if self.len <= INLINE_HOST_ARG_CAP {
            &self.inline[..self.len]
        } else {
            self.heap.as_slice()
        }
    }
}

fn invoke_callback_guarded(
    ctx: &mut JitMutatorContext,
    callback: &HostCallback,
    args_slice: &[LuaValue],
    in_coro: bool,
) -> (std::thread::Result<Result<CallbackReturn, String>>, bool) {
    let mut call_ctx = LuaHostCall { ctx, timed_out: false };
    let mut run_cb = || {
        catch_unwind(AssertUnwindSafe(|| match callback {
            HostCallback::Single(f) => f(&mut call_ctx, args_slice).map(CallbackReturn::One),
            HostCallback::Multi(f) => f(&mut call_ctx, args_slice).map(CallbackReturn::Many),
            HostCallback::SingleMut(m) => match m.try_lock() {
                Some(mut f) => f(&mut call_ctx, args_slice).map(CallbackReturn::One),
                None => {
                    Err(String::from("re-entrant call to FnMut host callback is not permitted"))
                }
            },
            HostCallback::MultiMut(m) => match m.try_lock() {
                Some(mut f) => f(&mut call_ctx, args_slice).map(CallbackReturn::Many),
                None => {
                    Err(String::from("re-entrant call to FnMut host callback is not permitted"))
                }
            },
        }))
    };
    let caught = if in_coro {
        crate::jit::compile_stack::with_fresh_compile_stack(
            crate::jit::compile_stack::COMPILE_STACK_BYTES,
            run_cb,
        )
    } else {
        run_cb()
    };
    (caught, call_ctx.timed_out)
}

/// Invoke registered host callback `fn_id` with raw tagged `DynVal` `raw_args`.
pub(crate) fn invoke_host_callback(
    ctx_ptr: *mut JitMutatorContext,
    fn_id: u32,
    raw_args: &[u64],
) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` and `HostBufferContext` for this call.
    let Some((ctx, host, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    arena.multi_rets.clear();
    ctx.multi_rets_dirty = 0;

    if (ctx.call_depth as usize) >= MAX_LUA_CALL_DEPTH {
        let out = raise_dynamic_error(ctx, arena, "C stack overflow (max recursion depth 512)");
        ctx.sync_arena_descriptors(arena);
        return out;
    }
    ctx.fuel = ctx.fuel.saturating_sub(HOST_CALL_BASE_FUEL);
    if ctx.fuel <= 0 {
        ctx.fuel = 0;
        ctx.status = JIT_STATUS_TIMEOUT;
        ctx.sync_arena_descriptors(arena);
        return DYN_NIL;
    }

    let Some(entry) =
        host.host_registry.and_then(|reg| reg.inner.indexed.get(fn_id as usize)).cloned()
    else {
        let out = raise_dynamic_error(ctx, arena, format!("unbound host callback slot #{fn_id}"));
        ctx.sync_arena_descriptors(arena);
        return out;
    };

    let lua_args = match MarshaledHostArgs::from_raw(arena, raw_args) {
        Ok(v) => v,
        Err(msg) => {
            let out = raise_dynamic_error(ctx, arena, msg);
            ctx.sync_arena_descriptors(arena);
            return out;
        }
    };

    let saved_depth = ctx.call_depth;
    let in_coro = arena.running_coro.is_some();
    if arena.is_vm_mode {
        let d = saved_depth as usize;
        if d < arena.frame_trace.len() {
            arena.frame_trace[d] = crate::jit::mutator_jit::general::vm_meta::pack_frame_entry(
                crate::jit::mutator_jit::general::vm_meta::FRAME_TAG_HOST_BIT
                    | (fn_id & 0x3FFF_FFFF),
                0,
            );
        }
    }
    ctx.call_depth += 1;
    arena.call_depth = ctx.call_depth as usize;
    let (invoke_res, timed_out) =
        invoke_callback_guarded(ctx, &entry.callback, lua_args.as_slice(), in_coro);
    ctx.call_depth = saved_depth;
    arena.call_depth = ctx.call_depth as usize;

    if timed_out || ctx.fuel <= 0 || ctx.status == JIT_STATUS_TIMEOUT {
        ctx.fuel = 0;
        ctx.status = JIT_STATUS_TIMEOUT;
        ctx.error_code = 0;
        arena.dynamic_error.clear();
        arena.dynamic_error_val = None;
        ctx.sync_arena_descriptors(arena);
        return DYN_NIL;
    }

    let ret_vals = match invoke_res {
        Err(panic_payload) => {
            let pmsg = extract_panic_message(panic_payload);
            let full = format!("host callback '{}' panicked: {pmsg}", entry.key.display_name());
            let _ = raise_dynamic_error(ctx, arena, full);
            ctx.status = JIT_STATUS_RUNTIME_ERROR;
            ctx.sync_arena_descriptors(arena);
            return DYN_NIL;
        }
        Ok(Err(err_msg)) => {
            let _ = raise_dynamic_error(ctx, arena, err_msg);
            ctx.sync_arena_descriptors(arena);
            return DYN_NIL;
        }
        Ok(Ok(v)) => v,
    };

    finalize_host_return(ctx, arena, ret_vals)
}

enum CallbackReturn {
    One(LuaValue),
    Many(Vec<LuaValue>),
}

impl CallbackReturn {
    fn as_slice(&self) -> &[LuaValue] {
        match self {
            Self::One(v) => core::slice::from_ref(v),
            Self::Many(vs) => vs.as_slice(),
        }
    }
}

fn finalize_host_return(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    ret: CallbackReturn,
) -> u64 {
    let slice = ret.as_slice();
    if slice.len() > MAX_HOST_MULTI_RETURNS {
        let out = raise_dynamic_error(
            ctx,
            arena,
            format!(
                "host callback returned too many values ({} > {MAX_HOST_MULTI_RETURNS})",
                slice.len()
            ),
        );
        ctx.sync_arena_descriptors(arena);
        return out;
    }
    let mut ret_budget = MarshalBudget::new();
    for v in slice {
        if let Err(msg) = measure_return_value(v, 0, &mut ret_budget) {
            let out = raise_dynamic_error(ctx, arena, msg);
            ctx.sync_arena_descriptors(arena);
            return out;
        }
    }
    let payload_fuel =
        (ret_budget.bytes_used / HOST_FUEL_BYTES_PER_UNIT).min(i64::MAX as usize) as i64;
    if payload_fuel > 0 {
        ctx.fuel = ctx.fuel.saturating_sub(payload_fuel);
        if ctx.fuel <= 0 {
            ctx.fuel = 0;
            ctx.status = JIT_STATUS_TIMEOUT;
            ctx.sync_arena_descriptors(arena);
            return DYN_NIL;
        }
    }
    let Some((first, tail)) = slice.split_first() else {
        ctx.multi_rets_dirty = crate::jit::mutator_jit::general::MULTI_RET_ZERO;
        ctx.sync_arena_descriptors(arena);
        return DYN_NIL;
    };
    let first_dyn = match marshal_ret_into_arena(first, arena, 0) {
        Ok(v) => v,
        Err(msg) => {
            let out = raise_dynamic_error(ctx, arena, msg);
            ctx.sync_arena_descriptors(arena);
            return out;
        }
    };
    arena.multi_rets.clear();
    if !tail.is_empty() {
        arena.multi_rets.reserve(tail.len());
        for extra in tail {
            match marshal_ret_into_arena(extra, arena, 0) {
                Ok(v) => arena.multi_rets.push(v),
                Err(msg) => {
                    arena.multi_rets.clear();
                    ctx.multi_rets_dirty = 0;
                    let out = raise_dynamic_error(ctx, arena, msg);
                    ctx.sync_arena_descriptors(arena);
                    return out;
                }
            }
        }
    }
    ctx.multi_rets_dirty = u8::from(!arena.multi_rets.is_empty());
    ctx.sync_arena_descriptors(arena);
    ctx.check_arena_oom(arena);
    first_dyn
}

/// Internal IR builtin name invoking a registered host callback (`args = [fn_id, ...]`).
pub(crate) const INTERNAL_HOST_CALL_NAME: &str = "__cit.host_call";
/// Internal IR builtin name materializing a first-class host callback closure (`args = [fn_id]`).
pub(crate) const INTERNAL_HOST_FN_NAME: &str = "__cit.host_fn";
/// Internal IR builtin name materializing a read-only host module table (`args = [mod_id]`).
pub(crate) const INTERNAL_HOST_MOD_NAME: &str = "__cit.host_mod";
/// Internal IR builtin name materializing a read-only Lua 5.4 stdlib table (`args = [lib_id]`).
pub(crate) const INTERNAL_STDLIB_TBL_NAME: &str = "__cit.stdlib_tbl";

/// Format a `HOST_CLOSURE_BIT` closure for `tostring`.
pub(crate) fn format_host_closure_bytes(fn_id: u32, out: &mut Vec<u8>) {
    use std::io::Write;
    let _ = write!(out, "function: host#{fn_id}");
}

/// Map a standard Lua 5.4 library global name to its compact namespace index (`0..9`).
#[inline]
#[must_use]
pub(crate) fn stdlib_namespace_id(name: &str) -> Option<u32> {
    match name {
        "string" => Some(0),
        "table" => Some(1),
        "math" => Some(2),
        "utf8" => Some(3),
        "bit32" => Some(4),
        "coroutine" => Some(5),
        "package" => Some(6),
        "os" => Some(7),
        "debug" => Some(8),
        _ => None,
    }
}

/// Allocate or retrieve a Lua 5.4 standard library namespace table (`lib_id` in `0..7`).
/// Sealed read-only in LuAFL mutator mode; mutable and env-watched in `Lua` VM mode.
pub(crate) fn ensure_stdlib_namespace_table(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    lib_id: u32,
) -> u64 {
    let idx = lib_id as usize;
    if idx >= STDLIB_NAMESPACE_COUNT || (arena.strict_sandbox && matches!(idx, 6..=8)) {
        return DYN_NIL;
    }
    if let Some(tid) = arena.stdlib_tables[idx] {
        if (tid as usize) < arena.tables_len {
            return make_tagged(KIND_TABLE, tid);
        }
    }
    let (tid, t_val) = arena.alloc_table();
    if t_val == DYN_NIL {
        ctx.check_arena_oom(arena);
        return DYN_NIL;
    }
    populate_stdlib_entries(arena, tid, idx);
    if arena.is_vm_mode {
        if arena.oom_raised {
            ctx.sync_arena_descriptors(arena);
            ctx.check_arena_oom(arena);
            return DYN_NIL;
        }
        arena.tables[tid as usize].flags |= TBL_FLAG_ENV_WATCH;
        arena.sync_table_header(tid);
    } else {
        let sealed = !arena.oom_raised && seal_table_readonly(arena, tid);
        if arena.oom_raised || !sealed {
            if let Some(tbl) = arena.tables.get_mut(tid as usize) {
                tbl.flags |= TBL_FLAG_READONLY;
            }
            arena.sync_table_header(tid);
            ctx.sync_arena_descriptors(arena);
            ctx.check_arena_oom(arena);
            return DYN_NIL;
        }
    }
    arena.stdlib_tables[idx] = Some(tid);
    update_ctx_table_cache(ctx, arena, tid);
    ctx.sync_arena_descriptors(arena);
    ctx.check_arena_oom(arena);
    t_val
}

fn insert_named_val(arena: &mut GeneralHostArena, tid: u32, name: &[u8], val: u64) {
    let kv = arena.alloc_bytes(name);
    if let Some((KIND_STR, sid)) = decode_tag(kv) {
        arena.table_map_set(tid, JitTableKey::Str(sid), val);
    }
}

const DEBUG_LIB_ENTRIES: &[(&[u8], GeneralBuiltin)] = &[
    (b"gethook", GeneralBuiltin::DebugGethook),
    (b"getinfo", GeneralBuiltin::DebugGetinfo),
    (b"getlocal", GeneralBuiltin::DebugGetlocal),
    (b"getmetatable", GeneralBuiltin::DebugGetmetatable),
    (b"getregistry", GeneralBuiltin::DebugGetregistry),
    (b"getupvalue", GeneralBuiltin::DebugGetupvalue),
    (b"getuservalue", GeneralBuiltin::DebugGetuservalue),
    (b"sethook", GeneralBuiltin::DebugSethook),
    (b"setlocal", GeneralBuiltin::DebugSetlocal),
    (b"setmetatable", GeneralBuiltin::DebugSetmetatable),
    (b"setupvalue", GeneralBuiltin::DebugSetupvalue),
    (b"setuservalue", GeneralBuiltin::DebugSetuservalue),
    (b"traceback", GeneralBuiltin::DebugTraceback),
    (b"upvalueid", GeneralBuiltin::DebugUpvalueid),
    (b"upvaluejoin", GeneralBuiltin::DebugUpvaluejoin),
];

fn stdlib_fn_entries(lib_idx: usize) -> &'static [(&'static [u8], GeneralBuiltin)] {
    match lib_idx {
        0 => &[
            (b"byte", GeneralBuiltin::StringByte),
            (b"char", GeneralBuiltin::StringChar),
            (b"dump", GeneralBuiltin::StringDump),
            (b"find", GeneralBuiltin::StringFind),
            (b"format", GeneralBuiltin::StringFormat),
            (b"gmatch", GeneralBuiltin::StringGmatch),
            (b"gsub", GeneralBuiltin::StringGsub),
            (b"len", GeneralBuiltin::StringLen),
            (b"lower", GeneralBuiltin::StringLower),
            (b"match", GeneralBuiltin::StringMatch),
            (b"pack", GeneralBuiltin::StringPack),
            (b"packsize", GeneralBuiltin::StringPacksize),
            (b"rep", GeneralBuiltin::StringRep),
            (b"reverse", GeneralBuiltin::StringReverse),
            (b"sub", GeneralBuiltin::StringSub),
            (b"unpack", GeneralBuiltin::StringUnpack),
            (b"upper", GeneralBuiltin::StringUpper),
        ],
        1 => &[
            (b"concat", GeneralBuiltin::TableConcat),
            (b"insert", GeneralBuiltin::TableInsert),
            (b"move", GeneralBuiltin::TableMove),
            (b"pack", GeneralBuiltin::TablePack),
            (b"remove", GeneralBuiltin::TableRemove),
            (b"sort", GeneralBuiltin::TableSort),
            (b"unpack", GeneralBuiltin::TableUnpack),
        ],
        2 => &[
            (b"abs", GeneralBuiltin::MathAbs),
            (b"acos", GeneralBuiltin::MathAcos),
            (b"asin", GeneralBuiltin::MathAsin),
            (b"atan", GeneralBuiltin::MathAtan),
            (b"ceil", GeneralBuiltin::MathCeil),
            (b"cos", GeneralBuiltin::MathCos),
            (b"deg", GeneralBuiltin::MathDeg),
            (b"exp", GeneralBuiltin::MathExp),
            (b"floor", GeneralBuiltin::MathFloor),
            (b"fmod", GeneralBuiltin::MathFmod),
            (b"log", GeneralBuiltin::MathLog),
            (b"max", GeneralBuiltin::MathMax),
            (b"min", GeneralBuiltin::MathMin),
            (b"modf", GeneralBuiltin::MathModf),
            (b"rad", GeneralBuiltin::MathRad),
            (b"random", GeneralBuiltin::MathRandom),
            (b"randomseed", GeneralBuiltin::MathRandomseed),
            (b"sin", GeneralBuiltin::MathSin),
            (b"sqrt", GeneralBuiltin::MathSqrt),
            (b"tan", GeneralBuiltin::MathTan),
            (b"tointeger", GeneralBuiltin::MathTointeger),
            (b"type", GeneralBuiltin::MathType),
            (b"ult", GeneralBuiltin::MathUlt),
        ],
        3 => &[
            (b"char", GeneralBuiltin::Utf8Char),
            (b"codepoint", GeneralBuiltin::Utf8Codepoint),
            (b"codes", GeneralBuiltin::Utf8Codes),
            (b"len", GeneralBuiltin::Utf8Len),
            (b"offset", GeneralBuiltin::Utf8Offset),
        ],
        4 => &[
            (b"arshift", GeneralBuiltin::Bit32Arshift),
            (b"band", GeneralBuiltin::Bit32Band),
            (b"bnot", GeneralBuiltin::Bit32Bnot),
            (b"bor", GeneralBuiltin::Bit32Bor),
            (b"bxor", GeneralBuiltin::Bit32Bxor),
            (b"lshift", GeneralBuiltin::Bit32Lshift),
            (b"rshift", GeneralBuiltin::Bit32Rshift),
        ],
        5 => &[
            (b"close", GeneralBuiltin::CoroutineClose),
            (b"create", GeneralBuiltin::CoroutineCreate),
            (b"isyieldable", GeneralBuiltin::CoroutineIsyieldable),
            (b"resume", GeneralBuiltin::CoroutineResume),
            (b"running", GeneralBuiltin::CoroutineRunning),
            (b"status", GeneralBuiltin::CoroutineStatus),
            (b"wrap", GeneralBuiltin::CoroutineWrap),
            (b"yield", GeneralBuiltin::CoroutineYield),
        ],
        7 => &[
            (b"clock", GeneralBuiltin::OsClock),
            (b"date", GeneralBuiltin::OsDate),
            (b"difftime", GeneralBuiltin::OsDifftime),
            (b"setlocale", GeneralBuiltin::OsSetlocale),
            (b"time", GeneralBuiltin::OsTime),
        ],
        8 => DEBUG_LIB_ENTRIES,
        _ => &[],
    }
}

fn populate_stdlib_entries(arena: &mut GeneralHostArena, tid: u32, lib_idx: usize) {
    for &(fname, b_id) in stdlib_fn_entries(lib_idx) {
        if arena.strict_sandbox && matches!(b_id, GeneralBuiltin::StringDump) {
            continue;
        }
        let fn_val = make_tagged(KIND_CLOSURE, BUILTIN_CLOSURE_BIT | (b_id as u32));
        insert_named_val(arena, tid, fname, fn_val);
    }
    if lib_idx == 2 {
        let pi_v = arena.alloc_float(core::f64::consts::PI);
        let huge_v = arena.alloc_float(f64::INFINITY);
        let maxi_v = arena.alloc_int(i64::MAX);
        let mini_v = arena.alloc_int(i64::MIN);
        insert_named_val(arena, tid, b"pi", pi_v);
        insert_named_val(arena, tid, b"huge", huge_v);
        insert_named_val(arena, tid, b"maxinteger", maxi_v);
        insert_named_val(arena, tid, b"mininteger", mini_v);
    } else if lib_idx == 3 {
        let pat_v = arena.alloc_bytes(crate::jit::mutator_jit::general::utf8_lib::UTF8_CHARPATTERN);
        insert_named_val(arena, tid, b"charpattern", pat_v);
    }
}
