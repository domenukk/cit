//! Runtime `_ENV` override dispatch, mutable per-VM `package.*` / `require(modname)`, and
//! dynamic `load(chunk [, chunkname [, mode [, env]]])` for `Lua` VM mode.

use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use super::super::fast_types::{
    BUILTIN_CLOSURE_BIT, MULTI_RET_MANY, MULTI_RET_ONE, MULTI_RET_ZERO, TBL_FLAG_ENV_WATCH,
};
use super::super::interp::INTERP_SUBFUNC_BIT;
use super::super::lower::lower_general_lua_program_full;
use super::super::metatables::{get_metamethod, jit_gen_get_global_env, raw_table_get_by_bytes};
use super::super::opt::optimize_general_program;
use super::super::rebase::{
    collect_child_protos_in_stmts, collect_program_frame_local_upvals,
    compute_proto_captured_upvals, rebase_general_program, rebase_sub_func_ir,
};
use super::super::runtime::{
    ctx_and_arena, dyn_val_type_name, format_dyn_val_bytes, is_string_or_number, jit_gen_call_reg,
    jit_gen_table_get, jit_gen_table_set, raise_dynamic_error,
};
use super::super::vm_meta::ProtoDebugInfo;
use super::super::{
    decode_tag, is_truthy, make_tagged, GeneralExpr, GeneralHostArena, GeneralStmt, JitTableKey,
    DYN_NIL, DYN_TRUE, KIND_CLOSURE, KIND_STR, KIND_TABLE,
};
use super::GeneralBuiltin;
use crate::jit::compile_stack::{
    with_compile_stack, with_fresh_compile_stack, COMPILE_STACK_BYTES,
};
use crate::jit::mutator_jit::lua_module_loader::{
    check_lua_source_bytes_size, MAX_EXPANDED_SOURCE_BYTES,
};
use crate::jit::mutator_jit::lua_parser::{
    parse_lua_chunk_stmts_lined_bytes_opts, LuaAstExpr, LuaAstStmt,
};
use crate::jit::mutator_jit::JitMutatorContext;

/// Per-VM runtime module, `package.*` table IDs, and dynamic-chunk GC tracking state.
#[derive(Debug, Default)]
pub struct VmModuleRuntime {
    pub module_dir: Option<PathBuf>,
    pub in_memory_modules: BTreeMap<String, String>,
    pub package_table_id: Option<u32>,
    pub package_loaded_id: Option<u32>,
    pub package_preload_id: Option<u32>,
    pub package_searchers_id: Option<u32>,
    pub loading_stack: Vec<String>,
    pub dynamic_proto_children: Vec<(u32, Vec<u32>)>,
}

const PACKAGE_CONFIG_STR: &[u8] =
    if cfg!(windows) { b"\\\n;\n?\n!\n-\n" } else { b"/\n;\n?\n!\n-\n" };
const DEFAULT_PACKAGE_PATH: &str = "./?.lua;./?/init.lua";

/// Build the default `package.path` string for an optional sandboxed `module_dir`.
#[must_use]
pub(crate) fn build_package_path(module_dir: Option<&Path>) -> String {
    match module_dir {
        Some(dir) => {
            let sep = if cfg!(windows) { '\\' } else { '/' };
            let raw = dir.to_string_lossy();
            let base = raw.trim_end_matches(['/', '\\']);
            format!("{base}{sep}?.lua;{base}{sep}?{sep}init.lua")
        }
        None => String::from(DEFAULT_PACKAGE_PATH),
    }
}

fn insert_str_kv(arena: &mut GeneralHostArena, tid: u32, key: &[u8], val: u64) {
    let kv = arena.alloc_bytes(key);
    if let Some((KIND_STR, sid)) = decode_tag(kv) {
        arena.table_map_set(tid, JitTableKey::Str(sid), val);
    }
}

/// Seed the Lua 5.4 `package` library (`loaded`, `preload`, `searchers`, `path`, `config`,
/// `searchpath`) into `_G` (`gid`) for a stateful `Lua` VM.
pub(crate) fn seed_package_into_global_env(
    arena: &mut GeneralHostArena,
    gid: u32,
    module_dir: Option<PathBuf>,
    in_memory_modules: BTreeMap<String, String>,
) {
    let (pkg_tid, pkg_val) = arena.alloc_table();
    let (loaded_tid, loaded_val) = arena.alloc_table();
    let (preload_tid, preload_val) = arena.alloc_table();
    let (searchers_tid, searchers_val) = arena.alloc_table();
    if pkg_val == DYN_NIL
        || loaded_val == DYN_NIL
        || preload_val == DYN_NIL
        || searchers_val == DYN_NIL
    {
        return;
    }

    // Populate `package.loaded` with `_G`, `package`, and every live stdlib table.
    insert_str_kv(arena, loaded_tid, b"_G", make_tagged(KIND_TABLE, gid));
    insert_str_kv(arena, loaded_tid, b"package", pkg_val);
    const LIB_SLOTS: &[(&[u8], usize)] = &[
        (b"string", 0),
        (b"table", 1),
        (b"math", 2),
        (b"utf8", 3),
        (b"coroutine", 5),
        (b"os", 7),
        (b"debug", 8),
    ];
    for &(name, idx) in LIB_SLOTS {
        if let Some(tid) = arena.stdlib_tables[idx] {
            insert_str_kv(arena, loaded_tid, name, make_tagged(KIND_TABLE, tid));
        }
    }

    // Populate `package.searchers = { searcher_preload, searcher_lua }`.
    let s1 = make_tagged(
        KIND_CLOSURE,
        BUILTIN_CLOSURE_BIT | (GeneralBuiltin::PackageSearcherPreload as u32),
    );
    let s2 = make_tagged(
        KIND_CLOSURE,
        BUILTIN_CLOSURE_BIT | (GeneralBuiltin::PackageSearcherLua as u32),
    );
    let s3 =
        make_tagged(KIND_CLOSURE, BUILTIN_CLOSURE_BIT | (GeneralBuiltin::PackageSearcherC as u32));
    if let Some(tbl) = arena.tables.get_mut(searchers_tid as usize) {
        tbl.array.push(s1);
        tbl.array.push(s2);
        tbl.array.push(s3);
    }
    arena.set_table_dense_len(searchers_tid, 3);

    let path_str = build_package_path(module_dir.as_deref());
    let path_val = arena.alloc_bytes(path_str.as_bytes());
    let cfg_val = arena.alloc_bytes(PACKAGE_CONFIG_STR);
    let sp_fn =
        make_tagged(KIND_CLOSURE, BUILTIN_CLOSURE_BIT | (GeneralBuiltin::PackageSearchpath as u32));
    insert_str_kv(arena, pkg_tid, b"loaded", loaded_val);
    insert_str_kv(arena, pkg_tid, b"preload", preload_val);
    insert_str_kv(arena, pkg_tid, b"searchers", searchers_val);
    insert_str_kv(arena, pkg_tid, b"path", path_val);
    insert_str_kv(arena, pkg_tid, b"config", cfg_val);
    let empty_cpath = arena.alloc_bytes(b"");
    insert_str_kv(arena, pkg_tid, b"cpath", empty_cpath);
    insert_str_kv(arena, pkg_tid, b"searchpath", sp_fn);
    arena.tables[pkg_tid as usize].flags |= TBL_FLAG_ENV_WATCH;
    arena.stdlib_tables[6] = Some(pkg_tid);

    insert_str_kv(arena, gid, b"package", pkg_val);
    for tid in [pkg_tid, loaded_tid, preload_tid, searchers_tid, gid] {
        arena.sync_table_header(tid);
    }

    arena.vm_modules = Some(Box::new(VmModuleRuntime {
        module_dir,
        in_memory_modules,
        package_table_id: Some(pkg_tid),
        package_loaded_id: Some(loaded_tid),
        package_preload_id: Some(preload_tid),
        package_searchers_id: Some(searchers_tid),
        loading_stack: Vec::new(),
        dynamic_proto_children: Vec::new(),
    }));
}

/// Update `package.path` inside the live VM `package` table after `Lua::set_module_dir`.
pub(crate) fn update_package_path_in_arena(arena: &mut GeneralHostArena, dir: &Path) {
    let pkg_tid = arena.vm_modules.as_ref().and_then(|m| m.package_table_id);
    if let Some(tid) = pkg_tid {
        let path_str = build_package_path(Some(dir));
        let pv = arena.alloc_bytes(path_str.as_bytes());
        insert_str_kv(arena, tid, b"path", pv);
        arena.sync_table_header(tid);
    }
}

pub(crate) use super::env_override::{
    invoke_overridden_builtin, lookup_overridden_builtin, mark_env_table_dirty,
    mark_env_table_dirty_arena,
};

pub(super) fn intern_dynamic_chunk_consts(
    arena: &mut GeneralHostArena,
    chunk_consts: &[Vec<u8>],
) -> Result<Vec<u32>, String> {
    let mut const_map = Vec::with_capacity(chunk_consts.len());
    for bytes in chunk_consts {
        let v = arena.alloc_bytes(bytes);
        if arena.oom_raised {
            return Err(String::from("not enough memory"));
        }
        let Some((KIND_STR, sid)) = decode_tag(v) else {
            return Err(String::from("not enough memory"));
        };
        const_map.push(sid);
    }
    Ok(const_map)
}

/// Associate dynamically interned chunk constant `sid`s with each installed prototype in
/// `proto_base..proto_base + count` so GC pins them only while at least one chunk proto lives.
pub(super) fn attach_dynamic_proto_consts(
    arena: &mut GeneralHostArena,
    proto_base: u32,
    count: usize,
    const_map: &[u32],
) {
    if const_map.is_empty() || count == 0 {
        return;
    }
    let end = (proto_base as usize).saturating_add(count);
    let empty: std::sync::Arc<[u32]> = std::sync::Arc::from([]);
    if arena.dynamic_proto_const_sids.len() < end {
        arena.dynamic_proto_const_sids.resize(end, empty);
    }
    let shared: std::sync::Arc<[u32]> = std::sync::Arc::from(const_map);
    for slot in &mut arena.dynamic_proto_const_sids[proto_base as usize..end] {
        *slot = std::sync::Arc::clone(&shared);
    }
}

fn install_dynamic_sub_funcs(
    arena: &mut GeneralHostArena,
    ir: super::super::GeneralIrProgram,
    raw_sub_funcs: Vec<super::super::GeneralFuncIr>,
    proto_base: u32,
    upval_base: u32,
    raw_entry: u32,
    chunk_name: &str,
) {
    let mut frame_local = collect_program_frame_local_upvals(&ir);
    frame_local.extend(upval_base..ir.num_upvalues);
    if ir.upval_names.first().map(String::as_str) == Some("_ENV") {
        frame_local.insert(upval_base);
    }
    let captured = compute_proto_captured_upvals(&ir.sub_funcs, &frame_local, proto_base);
    let upval_names = ir.upval_names;
    for (i, ((sf, raw_sf), cap)) in
        ir.sub_funcs.into_iter().zip(raw_sub_funcs).zip(captured).enumerate()
    {
        let gpid = proto_base.saturating_add(i as u32);
        let children = collect_child_protos_in_stmts(&raw_sf.stmts);
        let va = sf.is_vararg;
        let mut debug_info = if i as u32 == raw_entry {
            ProtoDebugInfo::for_chunk(chunk_name)
        } else {
            ProtoDebugInfo::for_func_span(
                chunk_name,
                sf.debug_name.clone(),
                sf.linedefined,
                sf.lastlinedefined,
            )
        };
        if i as u32 == raw_entry {
            debug_info.upval_names = vec![String::from("_ENV")];
        } else {
            debug_info.upval_names = cap
                .iter()
                .map(|&u| {
                    u.checked_sub(upval_base)
                        .and_then(|rel| upval_names.get(rel as usize))
                        .cloned()
                        .unwrap_or_default()
                })
                .collect();
        }
        let arc_raw = Arc::new(raw_sf);
        debug_info.func_ir = Some(Arc::clone(&arc_raw));
        let is_empty =
            sf.stmts.is_empty() && sf.local_upvals.is_empty() && sf.param_upvals.is_empty();
        let raw_empty = arc_raw.stmts.is_empty()
            && arc_raw.local_upvals.is_empty()
            && arc_raw.param_upvals.is_empty();
        let fn_ptr = if is_empty && raw_empty {
            0usize
        } else {
            let exec_sf = if is_empty { arc_raw } else { Arc::new(sf) };
            let interp_idx = arena.interp_sub_funcs.len();
            arena.interp_sub_funcs.push(exec_sf);
            arena.interp_proto_ids.push(gpid);
            arena.interp_call_counts.push(0);
            INTERP_SUBFUNC_BIT | interp_idx
        };
        if (gpid as usize) < 64 {
            if va {
                arena.vararg_func_mask |= 1u64 << gpid;
            }
            arena.dynamic_slow_call_mask |= 1u64 << gpid;
        }
        arena.sub_func_ptrs.push(fn_ptr);
        arena.vararg_subfuncs.push(va);
        arena.slow_call_subfuncs.push(true);
        arena.proto_captured_upvals.push(cap);
        arena.proto_debug_info.push(debug_info);
        if let Some(ref mut vm) = arena.vm_modules {
            vm.dynamic_proto_children.push((gpid, children));
        }
    }
}

/// Compile a dynamic Lua 5.4 chunk string into `arena` as Tier-0 `interp_sub_funcs`, returning its
/// callable `KIND_CLOSURE` value (binding `env_override` as lexical `_ENV` when `Some`).
pub(crate) fn compile_dynamic_chunk_into_arena(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    src: &str,
    chunk_name: &str,
    env_override: Option<u64>,
) -> Result<u64, String> {
    compile_dynamic_chunk_bytes_into_arena(ctx, arena, src.as_bytes(), chunk_name, env_override)
}

fn parse_and_lower_dynamic_chunk(
    src: &[u8],
    chunk_name: &str,
    in_coro: bool,
) -> Result<(super::super::GeneralIrProgram, Vec<super::super::GeneralFuncIr>), String> {
    check_lua_source_bytes_size(src).map_err(|e| {
        crate::jit::mutator_jit::lua_parser_diag::format_load_compile_error(chunk_name, &e)
    })?;
    let skip_shebang = chunk_name.starts_with('@');
    let stmts = parse_lua_chunk_stmts_lined_bytes_opts(src, skip_shebang).map_err(|e| {
        crate::jit::mutator_jit::lua_parser_diag::format_load_compile_error(chunk_name, &e)
    })?;
    let mut body = Vec::with_capacity(stmts.len() + 2);
    body.push(LuaAstStmt::Line(0));
    body.extend(stmts);
    body.push(LuaAstStmt::Line(0));
    let wrapper = vec![LuaAstStmt::Return(Some(LuaAstExpr::FuncLit {
        params: Vec::new(),
        is_vararg: true,
        body,
    }))];
    let lower_fn = || {
        let mut gen_ir = lower_general_lua_program_full(&[], &[], &wrapper, None, false, true)?;
        let mut raw_subs = gen_ir.sub_funcs.clone();
        optimize_general_program(&mut gen_ir);
        if gen_ir.sub_funcs.len() > raw_subs.len() {
            raw_subs.extend_from_slice(&gen_ir.sub_funcs[raw_subs.len()..]);
        }
        Ok::<_, crate::jit::mutator_jit::JitMutatorError>((gen_ir, raw_subs))
    };
    if in_coro {
        with_fresh_compile_stack(COMPILE_STACK_BYTES, lower_fn)
    } else {
        with_compile_stack(lower_fn)
    }
    .map_err(|e| {
        crate::jit::mutator_jit::lua_parser_diag::format_load_compile_error(chunk_name, &e)
    })
}

/// Compile raw Lua 5.4 chunk bytes (which may contain arbitrary non-UTF-8 string/comment bytes)
/// into `arena` as Tier-0 `interp_sub_funcs`, returning its callable `KIND_CLOSURE` value.
pub(crate) fn compile_dynamic_chunk_bytes_into_arena(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    src: &[u8],
    chunk_name: &str,
    env_override: Option<u64>,
) -> Result<u64, String> {
    let (mut ir, mut raw_sub_funcs) =
        parse_and_lower_dynamic_chunk(src, chunk_name, arena.running_coro.is_some())?;

    let raw_entry = match ir.main_func.stmts.first() {
        Some(GeneralStmt::Return(exprs)) => match exprs.first() {
            Some(GeneralExpr::ClosureNew { proto_id }) => *proto_id,
            _ => return Err(String::from("failed to lower dynamic chunk entry")),
        },
        _ => return Err(String::from("failed to lower dynamic chunk wrapper")),
    };

    let max_items = arena.max_arena_items();
    let new_upvals = arena.upvalues.len().checked_add(ir.num_upvalues as usize);
    let new_remap = arena.upval_remap.len().checked_add(ir.num_upvalues as usize);
    let new_protos = arena.sub_func_ptrs.len().checked_add(ir.sub_funcs.len());
    let new_closures = arena.closures.len().checked_add(usize::from(ir.num_upvalues > 0));
    if new_upvals.is_none_or(|n| n > max_items)
        || new_remap.is_none_or(|n| n > max_items)
        || new_protos.is_none_or(|n| n > max_items)
        || new_closures.is_none_or(|n| n > max_items)
    {
        return Err(String::from("not enough memory"));
    }
    let upval_base =
        u32::try_from(arena.upval_remap.len()).map_err(|_| String::from("not enough memory"))?;
    let proto_base =
        u32::try_from(arena.sub_func_ptrs.len()).map_err(|_| String::from("not enough memory"))?;
    let num_subs = ir.sub_funcs.len();
    if upval_base.checked_add(ir.num_upvalues).is_none()
        || proto_base.checked_add(num_subs as u32).is_none()
    {
        return Err(String::from("not enough memory"));
    }
    let chunk_consts = core::mem::take(&mut ir.constants);
    let const_map = intern_dynamic_chunk_consts(arena, &chunk_consts)?;
    for _ in 0..ir.num_upvalues {
        let cell = arena.upvalues.len() as u32;
        arena.upvalues.push(DYN_NIL);
        arena.upval_remap.push(cell);
    }
    // Root `_ENV` upvalue is allocated first (`upval_base + 0`) for every loaded chunk.
    let initial_env = env_override
        .or_else(|| arena.global_env_table_id.map(|gid| make_tagged(KIND_TABLE, gid)))
        .unwrap_or(DYN_NIL);
    let env_cell = arena.upval_remap.get(upval_base as usize).copied();
    if let Some(cell) = env_cell {
        arena.upvalues[cell as usize] = initial_env;
    }
    rebase_general_program(&mut ir, &const_map, upval_base, proto_base);
    for rsf in &mut raw_sub_funcs {
        rebase_sub_func_ir(rsf, &const_map, upval_base, proto_base);
    }
    install_dynamic_sub_funcs(
        arena,
        ir,
        raw_sub_funcs,
        proto_base,
        upval_base,
        raw_entry,
        chunk_name,
    );
    attach_dynamic_proto_consts(arena, proto_base, num_subs, &const_map);

    let entry_pid = proto_base.saturating_add(raw_entry);
    let result = if let Some(cell) = env_cell {
        let cl_idx = arena.closures.len() as u32;
        arena.closures.push(super::super::JitClosure {
            proto_id: entry_pid,
            upvals: vec![(upval_base, cell)],
        });
        make_tagged(KIND_CLOSURE, super::super::metatables::CLOSURE_INST_BIT | cl_idx)
    } else {
        make_tagged(KIND_CLOSURE, entry_pid)
    };
    ctx.sync_arena_descriptors(arena);
    Ok(result)
}

fn return_load_err(ctx: &mut JitMutatorContext, arena: &mut GeneralHostArena, msg: &str) -> u64 {
    let err_s = arena.alloc_bytes(msg.as_bytes());
    arena.multi_rets.clear();
    arena.multi_rets.push(err_s);
    ctx.multi_rets_dirty = MULTI_RET_MANY;
    ctx.sync_arena_descriptors(arena);
    DYN_NIL
}

fn read_chunk_from_reader(
    ctx_ptr: *mut JitMutatorContext,
    reader: u64,
) -> Result<Option<Vec<u8>>, String> {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let tbc_base = unsafe { ctx_and_arena(ctx_ptr) }.map_or(0, |(_, _, a)| a.tbc_stack.len());
    let mut out = Vec::new();
    super::super::coroutines::adjust_running_coro_non_yieldable(ctx_ptr, 1);
    let res = loop {
        let piece = jit_gen_call_reg(ctx_ptr, reader, 0, DYN_NIL, DYN_NIL, DYN_NIL);
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            break Ok(None);
        };
        if ctx.status == crate::jit::mutator_jit::JIT_STATUS_RUNTIME_ERROR {
            ctx.status = 0;
            ctx.error_code = 0;
            arena.oom_raised = false;
            let err_v = super::super::runtime::take_caught_error_val(arena, b"reader error");
            arena.error_call_frames.clear();
            let (_, final_err) =
                super::super::metatables::unwind_tbc_stack(ctx_ptr, tbc_base, err_v, true);
            // SAFETY: `ctx_ptr` remains valid after TBC unwind.
            let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
                break Ok(None);
            };
            if ctx.status != 0 {
                break Ok(None);
            }
            let msg = String::from_utf8_lossy(&format_dyn_val_bytes(arena, final_err)).into_owned();
            break Err(msg);
        }
        if ctx.status != 0 {
            break Ok(None);
        }
        if ctx.multi_rets_dirty == MULTI_RET_ZERO || piece == DYN_NIL {
            break Ok(Some(out));
        }
        if !is_string_or_number(arena, piece) {
            break Err(String::from("reader function must return a string"));
        }
        let bytes = format_dyn_val_bytes(arena, piece);
        if bytes.is_empty() {
            break Ok(Some(out));
        }
        if out.len().saturating_add(bytes.len()) > MAX_EXPANDED_SOURCE_BYTES {
            break Err(format!(
                "chunk exceeds maximum source size ({MAX_EXPANDED_SOURCE_BYTES} bytes)"
            ));
        }
        out.extend_from_slice(&bytes);
    };
    super::super::coroutines::adjust_running_coro_non_yieldable(ctx_ptr, -1);
    res
}

fn eval_load_binary_bytes(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    raw_bytes: &[u8],
    mode_bytes: &[u8],
    chunk_label: &str,
    has_chunkname: bool,
    env_override: Option<u64>,
) -> u64 {
    if arena.strict_sandbox {
        return return_load_err(
            ctx,
            arena,
            "binary chunk loading is disabled in strict sandbox mode",
        );
    }
    if !mode_bytes.contains(&b'b') {
        let mode_s = String::from_utf8_lossy(mode_bytes);
        return return_load_err(
            ctx,
            arena,
            &format!("attempt to load a binary chunk (mode is '{mode_s}')"),
        );
    }
    let cname = if has_chunkname { chunk_label } else { "=(load)" };
    match super::binary_chunk::load_binary_chunk_into_arena(
        ctx,
        arena,
        raw_bytes,
        cname,
        env_override,
    ) {
        Ok(cl) => {
            arena.multi_rets.clear();
            ctx.multi_rets_dirty = MULTI_RET_ONE;
            cl
        }
        Err(err) => {
            let short = super::super::vm_meta::lua_short_src(cname);
            return_load_err(ctx, arena, &format!("{short}: {err}"))
        }
    }
}

fn opt_load_str_bytes(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    arg: Option<u64>,
    arg_no: usize,
    default: &[u8],
) -> Option<Vec<u8>> {
    match arg {
        None => Some(default.to_vec()),
        Some(v) if is_string_or_number(arena, v) => Some(format_dyn_val_bytes(arena, v)),
        Some(v) => {
            let got = dyn_val_type_name(arena, v);
            let _ = raise_dynamic_error(
                ctx,
                arena,
                format!("bad argument #{arg_no} to 'load' (string expected, got {got})"),
            );
            None
        }
    }
}

/// Evaluate ISO Lua 5.4 §6.1 `load(chunk [, chunkname [, mode [, env]]])`.
pub(crate) fn eval_load_builtin(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    let chunk_arg = args.first().copied().unwrap_or(DYN_NIL);
    let chunkname_arg = args.get(1).copied().filter(|&v| v != DYN_NIL);
    let mode_arg = args.get(2).copied().filter(|&v| v != DYN_NIL);
    let env_override = (args.len() >= 4).then(|| args[3]);

    let (chunk_bytes, mode_bytes, chunk_label) = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        let Some(label_b) = opt_load_str_bytes(ctx, arena, chunkname_arg, 2, b"[load]") else {
            return DYN_NIL;
        };
        let label = String::from_utf8_lossy(&label_b).into_owned();
        let default_mode: &[u8] = if arena.strict_sandbox { b"t" } else { b"bt" };
        let Some(mode) = opt_load_str_bytes(ctx, arena, mode_arg, 3, default_mode) else {
            return DYN_NIL;
        };
        if arena.strict_sandbox && mode.contains(&b'b') {
            return return_load_err(
                ctx,
                arena,
                "binary chunk mode is disabled in strict sandbox mode",
            );
        }
        if is_string_or_number(arena, chunk_arg) {
            (Some(format_dyn_val_bytes(arena, chunk_arg)), mode, label)
        } else if matches!(decode_tag(chunk_arg), Some((KIND_CLOSURE, _))) {
            (None, mode, label)
        } else {
            let got = dyn_val_type_name(arena, chunk_arg);
            return raise_dynamic_error(
                ctx,
                arena,
                format!("bad argument #1 to 'load' (function expected, got {got})"),
            );
        }
    };

    let from_reader = chunk_bytes.is_none();
    let raw_bytes = match chunk_bytes {
        Some(b) => b,
        None => match read_chunk_from_reader(ctx_ptr, chunk_arg) {
            Ok(Some(b)) => b,
            Ok(None) => return DYN_NIL,
            Err(msg) => {
                // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
                if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
                    return return_load_err(ctx, arena, &msg);
                }
                return DYN_NIL;
            }
        },
    };

    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    if raw_bytes.starts_with(b"\x1b") {
        return eval_load_binary_bytes(
            ctx,
            arena,
            &raw_bytes,
            &mode_bytes,
            &chunk_label,
            chunkname_arg.is_some(),
            env_override,
        );
    }
    if !mode_bytes.contains(&b't') {
        let mode_s = String::from_utf8_lossy(&mode_bytes);
        return return_load_err(
            ctx,
            arena,
            &format!("attempt to load a text chunk (mode is '{mode_s}')"),
        );
    }
    let lossy_name = String::from_utf8_lossy(&raw_bytes);
    let effective_chunk_name = if chunkname_arg.is_some() {
        chunk_label.as_str()
    } else if from_reader {
        "=(load)"
    } else {
        lossy_name.as_ref()
    };
    match compile_dynamic_chunk_bytes_into_arena(
        ctx,
        arena,
        &raw_bytes,
        effective_chunk_name,
        env_override,
    ) {
        Ok(cl) => {
            arena.multi_rets.clear();
            ctx.multi_rets_dirty = MULTI_RET_ONE;
            cl
        }
        Err(err) => return_load_err(ctx, arena, &err),
    }
}

fn validate_safe_rel_modname(name: &str) -> bool {
    if name.is_empty()
        || name.bytes().any(|b| b == 0)
        || name.starts_with(['/', '\\'])
        || name.contains("..")
    {
        return false;
    }
    !Path::new(name)
        .components()
        .any(|c| matches!(c, Component::ParentDir | Component::RootDir | Component::Prefix(_)))
}

const MAX_SEARCHPATH_BYTES: usize = 65_536;

/// Replace all occurrences of `needle` in `src` with `rep`, returning `None` if the resulting
/// string would exceed `max_bytes` (preventing quadratic string amplification in `searchpath`).
pub(super) fn bounded_replace(
    src: &str,
    needle: &str,
    rep: &str,
    max_bytes: usize,
) -> Option<String> {
    if needle.is_empty() {
        return (src.len() <= max_bytes).then(|| src.to_string());
    }
    let mut out = String::new();
    let mut last = 0usize;
    for (pos, _) in src.match_indices(needle) {
        let chunk = &src[last..pos];
        let next_len = out.len().checked_add(chunk.len())?.checked_add(rep.len())?;
        if next_len > max_bytes {
            return None;
        }
        out.push_str(chunk);
        out.push_str(rep);
        last = pos + needle.len();
    }
    let tail = &src[last..];
    if out.len().checked_add(tail.len())? > max_bytes {
        return None;
    }
    out.push_str(tail);
    Some(out)
}

fn resolve_sandboxed_module_file(base_dir: &Path, candidate: &Path) -> Option<PathBuf> {
    let base_canon = std::fs::canonicalize(base_dir).ok()?;
    // Walk pre-canonicalized relative components inside `base_dir` (or `base_canon`) so even
    // intermediate symlinks whose target stays inside `base_canon` are rejected.
    let (walk_root, rel_raw) = if let Ok(rel) = candidate.strip_prefix(base_dir) {
        (base_dir, rel)
    } else if let Ok(rel) = candidate.strip_prefix(&base_canon) {
        (base_canon.as_path(), rel)
    } else {
        return None;
    };
    let mut probe = walk_root.to_path_buf();
    for comp in rel_raw.components() {
        match comp {
            Component::Normal(seg) => {
                probe.push(seg);
                if std::fs::symlink_metadata(&probe).ok()?.file_type().is_symlink() {
                    return None;
                }
            }
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return None,
        }
    }
    let meta = std::fs::symlink_metadata(candidate).ok()?;
    if !meta.is_file() || meta.file_type().is_symlink() {
        return None;
    }
    let cand_canon = std::fs::canonicalize(candidate).ok()?;
    if !cand_canon.starts_with(&base_canon) {
        return None;
    }
    Some(cand_canon)
}

fn search_module_in_path(
    name: &str,
    path_template: &str,
    sep: &str,
    rep: &str,
    sandbox_dir: Option<&Path>,
) -> Result<(PathBuf, String), String> {
    let mut err_buf = String::new();
    let Some(base_dir) = sandbox_dir else {
        err_buf.push_str("\n\tno module_dir configured for filesystem search");
        return Err(err_buf);
    };
    let Some(mapped) = bounded_replace(name, sep, rep, MAX_SEARCHPATH_BYTES) else {
        err_buf.push_str("\n\tmodule path exceeds maximum length");
        return Err(err_buf);
    };
    if !validate_safe_rel_modname(&mapped) {
        let shown = &name[..name.floor_char_boundary(name.len().min(256))];
        err_buf.push_str(&format!("\n\tinvalid module path '{shown}'"));
        return Err(err_buf);
    }
    for tmpl in path_template.split(';') {
        if tmpl.is_empty() {
            continue;
        }
        let Some(filled) = bounded_replace(tmpl, "?", &mapped, MAX_SEARCHPATH_BYTES) else {
            err_buf.push_str("\n\tsearch path template exceeds maximum length");
            return Err(err_buf);
        };
        let cand_path = PathBuf::from(&filled);
        let full = if cand_path.is_absolute() { cand_path } else { base_dir.join(&cand_path) };
        if let Some(resolved) = resolve_sandboxed_module_file(base_dir, &full) {
            return Ok((resolved, filled));
        }
        if err_buf.len().saturating_add(filled.len()).saturating_add(16) <= MAX_SEARCHPATH_BYTES {
            err_buf.push_str(&format!("\n\tno file '{filled}'"));
        }
    }
    Err(err_buf)
}

/// Evaluate ISO Lua 5.4 §6.3 `package.searchpath(name, path [, sep [, rep]])`.
pub(crate) fn eval_package_searchpath(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let a0 = args.first().copied().unwrap_or(DYN_NIL);
    let a1 = args.get(1).copied().unwrap_or(DYN_NIL);
    if !is_string_or_number(arena, a0) {
        return raise_dynamic_error(
            ctx,
            arena,
            "bad argument #1 to 'searchpath' (string expected)",
        );
    }
    if !is_string_or_number(arena, a1) {
        return raise_dynamic_error(
            ctx,
            arena,
            "bad argument #2 to 'searchpath' (string expected)",
        );
    }
    let name = String::from_utf8_lossy(&format_dyn_val_bytes(arena, a0)).into_owned();
    let path_tmpl = String::from_utf8_lossy(&format_dyn_val_bytes(arena, a1)).into_owned();
    let sep = args
        .get(2)
        .copied()
        .filter(|&v| v != DYN_NIL)
        .map(|v| String::from_utf8_lossy(&format_dyn_val_bytes(arena, v)).into_owned())
        .unwrap_or_else(|| String::from("."));
    let default_rep = if cfg!(windows) { "\\" } else { "/" };
    let rep = args
        .get(3)
        .copied()
        .filter(|&v| v != DYN_NIL)
        .map(|v| String::from_utf8_lossy(&format_dyn_val_bytes(arena, v)).into_owned())
        .unwrap_or_else(|| String::from(default_rep));
    let sandbox_dir = arena.vm_modules.as_ref().and_then(|vm| vm.module_dir.clone());
    match search_module_in_path(&name, &path_tmpl, &sep, &rep, sandbox_dir.as_deref()) {
        Ok((_resolved, display_path)) => {
            arena.multi_rets.clear();
            ctx.multi_rets_dirty = MULTI_RET_ONE;
            arena.alloc_bytes(display_path.as_bytes())
        }
        Err(err_msg) => return_load_err(ctx, arena, &err_msg),
    }
}

/// Searcher [1]: look up `modname` in `package.preload`.
pub(crate) fn eval_package_searcher_preload(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    let mod_arg = args.first().copied().unwrap_or(DYN_NIL);
    let (preload_tbl, mod_name) = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
            return DYN_NIL;
        };
        let name = String::from_utf8_lossy(&format_dyn_val_bytes(arena, mod_arg)).into_owned();
        let pkg_tid = arena.vm_modules.as_ref().and_then(|m| m.package_table_id);
        let pre =
            pkg_tid.map(|tid| raw_table_get_by_bytes(arena, tid, b"preload")).unwrap_or(DYN_NIL);
        if !matches!(decode_tag(pre), Some((KIND_TABLE, _))) {
            return raise_dynamic_error(ctx, arena, "'package.preload' must be a table");
        }
        (pre, name)
    };
    let loader = jit_gen_table_get(ctx_ptr, preload_tbl, mod_arg);
    // SAFETY: `ctx_ptr` remains live after `jit_gen_table_get`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    if ctx.status != 0 {
        return DYN_NIL;
    }
    if loader == DYN_NIL {
        let msg = format!("\n\tno field package.preload['{mod_name}']");
        arena.multi_rets.clear();
        ctx.multi_rets_dirty = MULTI_RET_ONE;
        return arena.alloc_bytes(msg.as_bytes());
    }
    let tag = arena.alloc_bytes(b":preload:");
    arena.multi_rets.clear();
    arena.multi_rets.push(tag);
    ctx.multi_rets_dirty = MULTI_RET_MANY;
    loader
}

/// Searcher [2]: look up `modname` in `Lua::add_module` in-memory map, then sandboxed `module_dir`.
pub(crate) fn eval_package_searcher_lua(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let mod_arg = args.first().copied().unwrap_or(DYN_NIL);
    let mod_name = String::from_utf8_lossy(&format_dyn_val_bytes(arena, mod_arg)).into_owned();

    // 1. Check in-memory modules registered via `Lua::add_module`.
    let mem_src = arena.vm_modules.as_ref().and_then(|vm| {
        vm.in_memory_modules
            .get(&mod_name)
            .or_else(|| vm.in_memory_modules.get(&mod_name.replace('.', "/")))
            .cloned()
    });
    if let Some(src) = mem_src {
        let chunk_name = format!("@{mod_name}.lua");
        return match compile_dynamic_chunk_into_arena(ctx, arena, &src, &chunk_name, None) {
            Ok(loader) => {
                let tag = arena.alloc_bytes(b":memory:");
                arena.multi_rets.clear();
                arena.multi_rets.push(tag);
                ctx.multi_rets_dirty = MULTI_RET_MANY;
                loader
            }
            Err(err) => raise_dynamic_error(
                ctx,
                arena,
                format!("error loading module '{mod_name}' from memory:\n\t{err}"),
            ),
        };
    }

    // 2. Check sandboxed filesystem `module_dir` using live `package.path`.
    let (module_dir, path_tmpl) = {
        let dir = arena.vm_modules.as_ref().and_then(|vm| vm.module_dir.clone());
        let p_val = arena
            .vm_modules
            .as_ref()
            .and_then(|vm| vm.package_table_id)
            .map(|tid| raw_table_get_by_bytes(arena, tid, b"path"))
            .unwrap_or(DYN_NIL);
        let p_str = if is_string_or_number(arena, p_val) {
            String::from_utf8_lossy(&format_dyn_val_bytes(arena, p_val)).into_owned()
        } else {
            return raise_dynamic_error(ctx, arena, "'package.path' must be a string");
        };
        (dir, p_str)
    };
    let sep_rep = if cfg!(windows) { "\\" } else { "/" };
    match search_module_in_path(&mod_name, &path_tmpl, ".", sep_rep, module_dir.as_deref()) {
        Ok((file_path, display_path)) => {
            let src = match read_module_file_nofollow(&file_path, &mod_name) {
                Ok(s) => s,
                Err(msg) => return raise_dynamic_error(ctx, arena, msg),
            };
            let chunk_name = format!("@{display_path}");
            match compile_dynamic_chunk_bytes_into_arena(ctx, arena, &src, &chunk_name, None) {
                Ok(loader) => {
                    let path_val = arena.alloc_bytes(display_path.as_bytes());
                    arena.multi_rets.clear();
                    arena.multi_rets.push(path_val);
                    ctx.multi_rets_dirty = MULTI_RET_MANY;
                    loader
                }
                Err(err) => raise_dynamic_error(
                    ctx,
                    arena,
                    format!(
                        "error loading module '{mod_name}' from file '{display_path}':\n\t{err}",
                    ),
                ),
            }
        }
        Err(diag) => {
            arena.multi_rets.clear();
            ctx.multi_rets_dirty = MULTI_RET_ONE;
            arena.alloc_bytes(diag.as_bytes())
        }
    }
}

fn read_module_file_nofollow(file_path: &Path, mod_name: &str) -> Result<Vec<u8>, String> {
    use std::io::Read as _;
    let max = crate::mutator_jit::lua_module_loader::MAX_EXPANDED_SOURCE_BYTES;
    let mut open_opts = std::fs::OpenOptions::new();
    open_opts.read(true);
    #[cfg(not(target_family = "wasm"))]
    super::io_lib::apply_open_nofollow(&mut open_opts);
    let mut buf = Vec::new();
    open_opts
        .open(file_path)
        .and_then(|f| f.take((max as u64) + 1).read_to_end(&mut buf))
        .map_err(|e| format!("error reading module '{mod_name}': {e}"))?;
    if buf.len() > max {
        return Err(format!("error reading module '{mod_name}': file too large"));
    }
    Ok(buf)
}

fn find_module_loader(
    ctx_ptr: *mut JitMutatorContext,
    searchers_tbl: u64,
    mod_arg: u64,
    mod_name: &str,
) -> Option<(u64, u64)> {
    let mut err_acc = String::new();
    let mut idx = 1_i64;
    loop {
        let key_v = super::super::encode_inline_int(idx);
        let searcher = jit_gen_table_get(ctx_ptr, searchers_tbl, key_v);
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        let (ctx, _, arena) = (unsafe { ctx_and_arena(ctx_ptr) })?;
        if ctx.status != 0 {
            return None;
        }
        if searcher == DYN_NIL {
            let _ =
                raise_dynamic_error(ctx, arena, format!("module '{mod_name}' not found:{err_acc}"));
            return None;
        }
        let res = jit_gen_call_reg(ctx_ptr, searcher, 1, mod_arg, DYN_NIL, DYN_NIL);
        // SAFETY: `ctx_ptr` remains live after searcher call.
        let (ctx, _, arena) = (unsafe { ctx_and_arena(ctx_ptr) })?;
        if ctx.status != 0 {
            return None;
        }
        let loader_data = if ctx.multi_rets_dirty == MULTI_RET_MANY {
            arena.multi_rets.first().copied().unwrap_or(DYN_NIL)
        } else {
            DYN_NIL
        };
        if matches!(decode_tag(res), Some((KIND_CLOSURE, _)))
            || get_metamethod(arena, res, b"__call").is_some()
        {
            return Some((res, loader_data));
        }
        if is_string_or_number(arena, res) {
            const MAX_REQUIRE_ERR_BYTES: usize = 64 * 1024;
            let bytes = format_dyn_val_bytes(arena, res);
            if err_acc.len() < MAX_REQUIRE_ERR_BYTES {
                let rem = MAX_REQUIRE_ERR_BYTES - err_acc.len();
                let chunk = String::from_utf8_lossy(&bytes[..bytes.len().min(rem)]);
                err_acc.push_str(&chunk);
            }
        }
        idx += 1;
    }
}

fn resolve_require_tables(
    ctx_ptr: *mut JitMutatorContext,
    mod_arg: u64,
) -> Option<(u64, u64, String)> {
    let _ = jit_gen_get_global_env(ctx_ptr);
    let (pkg_tbl, mod_name) = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        let (ctx, _, arena) = (unsafe { ctx_and_arena(ctx_ptr) })?;
        if !is_string_or_number(arena, mod_arg) {
            let got = dyn_val_type_name(arena, mod_arg);
            let _ = raise_dynamic_error(
                ctx,
                arena,
                format!("bad argument #1 to 'require' (string expected, got {got})"),
            );
            return None;
        }
        let name = String::from_utf8_lossy(&format_dyn_val_bytes(arena, mod_arg)).into_owned();
        let pkg = arena
            .global_env_table_id
            .map(|gid| raw_table_get_by_bytes(arena, gid, b"package"))
            .filter(|&v| matches!(decode_tag(v), Some((KIND_TABLE, _))))
            .or_else(|| {
                arena
                    .vm_modules
                    .as_ref()
                    .and_then(|vm| vm.package_table_id)
                    .map(|tid| make_tagged(KIND_TABLE, tid))
            });
        let Some(pkg_v) = pkg else {
            let _ = raise_dynamic_error(ctx, arena, "'package' table is not available");
            return None;
        };
        (pkg_v, name)
    };
    let (loaded_key, searchers_key) = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        let (ctx, _, arena) = (unsafe { ctx_and_arena(ctx_ptr) })?;
        let lk = arena.alloc_bytes(b"loaded");
        let sk = arena.alloc_bytes(b"searchers");
        ctx.sync_arena_descriptors(arena);
        (lk, sk)
    };
    let loaded_tbl = jit_gen_table_get(ctx_ptr, pkg_tbl, loaded_key);
    let searchers_tbl = jit_gen_table_get(ctx_ptr, pkg_tbl, searchers_key);
    // SAFETY: `ctx_ptr` remains valid after table reads.
    if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
        if ctx.status != 0 {
            return None;
        }
        if !matches!(decode_tag(loaded_tbl), Some((KIND_TABLE, _))) {
            let _ = raise_dynamic_error(ctx, arena, "'package.loaded' must be a table");
            return None;
        }
        if !matches!(decode_tag(searchers_tbl), Some((KIND_TABLE, _))) {
            let _ = raise_dynamic_error(ctx, arena, "'package.searchers' must be a table");
            return None;
        }
    }
    Some((loaded_tbl, searchers_tbl, mod_name))
}

/// Evaluate ISO Lua 5.4 §6.3 `require(modname)`.
pub(crate) fn eval_require_builtin(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    let mod_arg = args.first().copied().unwrap_or(DYN_NIL);
    let Some((loaded_tbl, searchers_tbl, mod_name)) = resolve_require_tables(ctx_ptr, mod_arg)
    else {
        return DYN_NIL;
    };
    let existing = jit_gen_table_get(ctx_ptr, loaded_tbl, mod_arg);
    // SAFETY: `ctx_ptr` remains valid after table read.
    if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
        if ctx.status != 0 {
            return DYN_NIL;
        }
        if is_truthy(existing) {
            arena.multi_rets.clear();
            ctx.multi_rets_dirty = MULTI_RET_ONE;
            return existing;
        }
        if let Some(ref vm) = arena.vm_modules {
            if vm.loading_stack.iter().any(|s| s == &mod_name) {
                return raise_dynamic_error(
                    ctx,
                    arena,
                    format!("loop or previous error loading module '{mod_name}'"),
                );
            }
        }
    }

    super::super::coroutines::adjust_running_coro_non_yieldable(ctx_ptr, 1);
    let loader_opt = find_module_loader(ctx_ptr, searchers_tbl, mod_arg, &mod_name);
    super::super::coroutines::adjust_running_coro_non_yieldable(ctx_ptr, -1);
    let Some((loader, loader_data)) = loader_opt else {
        return DYN_NIL;
    };

    // SAFETY: `ctx_ptr` remains valid; push cycle-guard entry before invoking loader.
    if let Some((_, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
        if let Some(ref mut vm) = arena.vm_modules {
            vm.loading_stack.push(mod_name.clone());
        }
    }
    super::super::coroutines::adjust_running_coro_non_yieldable(ctx_ptr, 1);
    let loader_ret = jit_gen_call_reg(ctx_ptr, loader, 2, mod_arg, loader_data, DYN_NIL);
    super::super::coroutines::adjust_running_coro_non_yieldable(ctx_ptr, -1);
    // SAFETY: `ctx_ptr` remains valid; remove our matching entry even across coroutine yields.
    let (aborted, is_zero_ret) = match unsafe { ctx_and_arena(ctx_ptr) } {
        Some((ctx, _, arena)) => {
            if let Some(ref mut vm) = arena.vm_modules {
                if let Some(pos) = vm.loading_stack.iter().rposition(|m| m == &mod_name) {
                    vm.loading_stack.remove(pos);
                }
            }
            (ctx.status != 0, ctx.multi_rets_dirty == MULTI_RET_ZERO)
        }
        None => return DYN_NIL,
    };
    if aborted {
        return DYN_NIL;
    }

    let effective_ret = if is_zero_ret { DYN_NIL } else { loader_ret };
    if effective_ret != DYN_NIL {
        jit_gen_table_set(ctx_ptr, loaded_tbl, mod_arg, effective_ret);
    }
    let mut final_val = jit_gen_table_get(ctx_ptr, loaded_tbl, mod_arg);
    if final_val == DYN_NIL {
        final_val = DYN_TRUE;
        jit_gen_table_set(ctx_ptr, loaded_tbl, mod_arg, DYN_TRUE);
    }
    // SAFETY: `ctx_ptr` remains live after finalizing `package.loaded`.
    if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
        arena.multi_rets.clear();
        if loader_data != DYN_NIL {
            arena.multi_rets.push(loader_data);
            ctx.multi_rets_dirty = MULTI_RET_MANY;
        } else {
            ctx.multi_rets_dirty = MULTI_RET_ONE;
        }
    }
    final_val
}
