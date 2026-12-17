//! Pure-Rust Lua 5.4 `string.dump(fn [, strip])` and binary `load(chunk, name, mode, env)`
//! serializer/deserializer over [`GeneralFuncIr`] using the standard 31-byte Lua 5.4 header
//! followed by a CRC32-verified compact IR payload.

mod codec;

use std::collections::hash_map::Entry;
use std::collections::VecDeque;

use self::codec::{read_func_ir, write_bytes, write_func_ir, write_u32, BinReader};
use std::sync::Arc;

use rustc_hash::FxHashMap;

use super::super::coroutines::CORO_WRAP_BIT;
use super::super::fast_types::{BUILTIN_CLOSURE_BIT, HOST_CLOSURE_BIT};
use super::super::interp::INTERP_SUBFUNC_BIT;
use super::super::metatables::CLOSURE_INST_BIT;
use super::super::rebase::{collect_child_protos_in_stmts, compute_proto_captured_upvals};
use super::super::runtime::{ctx_and_arena, dyn_val_type_name, raise_dynamic_error};
use super::super::utf8_lib::ITER_CLOSURE_BIT;
use super::super::vm_meta::ProtoDebugInfo;
use super::super::{
    decode_tag, is_truthy, make_tagged, GeneralAssignTarget, GeneralExpr, GeneralFuncIr,
    GeneralHostArena, GeneralStmt, JitClosure, DYN_NIL, KIND_CLOSURE, KIND_TABLE,
};
use super::env_and_loader::{attach_dynamic_proto_consts, intern_dynamic_chunk_consts};
use crate::jit::mutator_jit::JitMutatorContext;

/// Standard 15-byte Lua 5.4 binary header prefix before `LUAC_INT` (8B) and `LUAC_NUM` (8B).
const LUA54_BIN_PREFIX: &[u8; 15] = b"\x1bLua\x54\x00\x19\x93\r\n\x1a\n\x04\x08\x08";
const LUAC_INT: i64 = 0x5678;
const LUAC_NUM: f64 = 370.5;
const HEADER_TOTAL_LEN: usize = 15 + 8 + 8;
pub(super) const ERR_TRUNCATED: &str = "truncated precompiled chunk";
pub(super) const ERR_CORRUPTED: &str = "corrupted precompiled chunk";
const MAX_BIN_FUNCS: usize = 4_096;
const MAX_BIN_CONSTS: usize = 65_536;
const MAX_BIN_UPVALS: usize = 65_536;
const MAX_BIN_VARS: u32 = 16_384;
const MAX_BIN_TOTAL_VARS: usize = 262_144;
const MAX_BIN_TOTAL_UPVAL_NAMES: usize = 262_144;
const MAX_BIN_LABELS: u32 = 16_384;
const MAX_CPATH_DIAG_BYTES: usize = 65_536;

/// Searcher [3]: sandboxed C-library searcher reporting `package.cpath` misses without `dlopen`.
pub(crate) fn eval_package_searcher_c(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let mod_name = args
        .first()
        .map(|&v| {
            String::from_utf8_lossy(&super::super::runtime::format_dyn_val_bytes(arena, v))
                .into_owned()
        })
        .unwrap_or_default();
    let cp_val = arena
        .vm_modules
        .as_ref()
        .and_then(|vm| vm.package_table_id)
        .map(|tid| super::super::metatables::raw_table_get_by_bytes(arena, tid, b"cpath"))
        .unwrap_or(DYN_NIL);
    if !super::super::runtime::is_string_or_number(arena, cp_val) {
        return raise_dynamic_error(ctx, arena, "'package.cpath' must be a string");
    }
    let cpath =
        String::from_utf8_lossy(&super::super::runtime::format_dyn_val_bytes(arena, cp_val))
            .into_owned();
    let sep_rep = if cfg!(windows) { "\\" } else { "/" };
    let Some(rel) =
        super::env_and_loader::bounded_replace(&mod_name, ".", sep_rep, MAX_CPATH_DIAG_BYTES)
    else {
        return raise_dynamic_error(ctx, arena, "not enough memory");
    };
    let mut msg = String::new();
    for tmpl in cpath.split(';').filter(|t| !t.is_empty()) {
        let Some(filled) =
            super::env_and_loader::bounded_replace(tmpl, "?", &rel, MAX_CPATH_DIAG_BYTES)
        else {
            return raise_dynamic_error(ctx, arena, "not enough memory");
        };
        if msg.len().saturating_add(filled.len()).saturating_add(16) > MAX_CPATH_DIAG_BYTES {
            return raise_dynamic_error(ctx, arena, "not enough memory");
        }
        msg.push_str("\n\tno file '");
        msg.push_str(&filled);
        msg.push('\'');
    }
    arena.alloc_bytes(msg.as_bytes())
}

/// Evaluate ISO Lua 5.4 §6.4 `string.dump(function [, strip])`.
pub(crate) fn eval_string_dump(ctx_ptr: *mut JitMutatorContext, args: &[u64]) -> u64 {
    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
    let Some((ctx, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
        return DYN_NIL;
    };
    let f_val = args.first().copied().unwrap_or(DYN_NIL);
    let Some((KIND_CLOSURE, payload)) = decode_tag(f_val) else {
        let got = dyn_val_type_name(arena, f_val);
        return raise_dynamic_error(
            ctx,
            arena,
            format!("bad argument #1 to 'dump' (function expected, got {got})"),
        );
    };
    if payload == super::super::vm_meta::FRAME_TAG_MAIN_CHUNK
        || (payload
            & (BUILTIN_CLOSURE_BIT
                | HOST_CLOSURE_BIT
                | ITER_CLOSURE_BIT
                | CORO_WRAP_BIT
                | super::io_lib::IO_LINES_CLOSURE_BIT))
            != 0
    {
        return raise_dynamic_error(ctx, arena, "unable to dump given function");
    }
    let strip = args.get(1).is_some_and(|&v| is_truthy(v));
    let (root_pid, root_cl_upvals) = if (payload & CLOSURE_INST_BIT) != 0 {
        let cid = (payload & !CLOSURE_INST_BIT) as usize;
        let Some(cl) = arena.closures.get(cid) else {
            return raise_dynamic_error(ctx, arena, "unable to dump given function");
        };
        let uvs: Vec<u32> = cl.upvals.iter().map(|&(u, _)| u).collect();
        (cl.proto_id, Some(uvs))
    } else {
        (payload, None)
    };
    match serialize_proto_tree(arena, root_pid, root_cl_upvals.as_deref(), strip) {
        Ok(bytes) => arena.alloc_owned_bytes(bytes),
        Err(msg) => raise_dynamic_error(ctx, arena, msg),
    }
}

/// Deserialize a binary chunk produced by `string.dump` into `arena` as a callable closure.
pub(crate) fn load_binary_chunk_into_arena(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    raw: &[u8],
    chunk_name: &str,
    env_override: Option<u64>,
) -> Result<u64, String> {
    if raw.len() < 4 {
        return Err(String::from(if b"\x1bLua".starts_with(raw) {
            ERR_TRUNCATED
        } else {
            ERR_CORRUPTED
        }));
    }
    if &raw[..4] != b"\x1bLua" {
        return Err(String::from(ERR_CORRUPTED));
    }
    if raw.len() < HEADER_TOTAL_LEN {
        return Err(String::from(ERR_TRUNCATED));
    }
    if &raw[..15] != LUA54_BIN_PREFIX {
        return Err(String::from(ERR_CORRUPTED));
    }
    let ci = i64::from_ne_bytes(raw[15..23].try_into().map_err(|_| ERR_CORRUPTED)?);
    let cn = f64::from_ne_bytes(raw[23..31].try_into().map_err(|_| ERR_CORRUPTED)?);
    if ci != LUAC_INT || cn.to_bits() != LUAC_NUM.to_bits() {
        return Err(String::from(ERR_CORRUPTED));
    }
    let mut rd = BinReader { bytes: raw, pos: HEADER_TOTAL_LEN };
    let payload_len = rd.read_u32()? as usize;
    let expected_crc = rd.read_u32()?;
    let payload = rd.read_slice(payload_len)?;
    if rd.pos != raw.len() {
        return Err(String::from(ERR_CORRUPTED));
    }
    if crc32fast::hash(payload) != expected_crc {
        return Err(String::from(ERR_CORRUPTED));
    }
    let mut prd = BinReader { bytes: payload, pos: 0 };
    let flags = prd.read_u8()?;
    let stripped = (flags & 1) != 0;
    let root_is_main = (flags & 2) != 0;
    let saved_source = prd.read_string()?;
    let num_upvals = prd.read_u32()?;
    let root_upval_count = prd.read_u32()?;
    if (num_upvals as usize) > MAX_BIN_UPVALS || root_upval_count > num_upvals {
        return Err(String::from(ERR_CORRUPTED));
    }
    let const_count = prd.read_u32()? as usize;
    if const_count > MAX_BIN_CONSTS {
        return Err(String::from(ERR_CORRUPTED));
    }
    let mut constants = Vec::with_capacity(const_count.min(256));
    for _ in 0..const_count {
        constants.push(prd.read_bytes()?);
    }
    let fn_count = prd.read_u32()? as usize;
    if fn_count == 0 || fn_count > MAX_BIN_FUNCS {
        return Err(String::from(ERR_CORRUPTED));
    }
    let mut funcs = Vec::with_capacity(fn_count.min(256));
    let mut upval_names_per_fn = Vec::with_capacity(fn_count.min(256));
    let mut total_upval_names = 0usize;
    for _ in 0..fn_count {
        funcs.push(read_func_ir(&mut prd)?);
        let n_names = prd.read_u32()? as usize;
        total_upval_names = total_upval_names
            .checked_add(n_names)
            .filter(|&t| t <= MAX_BIN_TOTAL_UPVAL_NAMES)
            .ok_or(ERR_CORRUPTED)?;
        if n_names > MAX_BIN_UPVALS {
            return Err(String::from(ERR_CORRUPTED));
        }
        let mut names = Vec::with_capacity(n_names.min(256));
        for _ in 0..n_names {
            names.push(prd.read_string()?);
        }
        upval_names_per_fn.push(names);
    }
    if prd.pos != payload.len() {
        return Err(String::from(ERR_CORRUPTED));
    }
    let eff_chunk_name = if stripped || saved_source.is_empty() {
        if chunk_name.is_empty() || chunk_name == "=(load)" {
            "=?"
        } else {
            chunk_name
        }
    } else if chunk_name.is_empty() || chunk_name == "=(load)" {
        saved_source.as_str()
    } else {
        chunk_name
    };
    let loaded = LoadedBinaryChunk {
        funcs,
        constants,
        upval_names_per_fn,
        num_upvals,
        root_upval_count,
        stripped,
        root_is_main,
    };
    validate_loaded_binary_chunk(&loaded, env_override.is_some(), arena.io_state.is_some())?;
    install_loaded_binary_funcs(ctx, arena, loaded, eff_chunk_name, env_override)
}

fn is_safe_lua54_internal_op(name: &str) -> bool {
    matches!(name, "__cit.tbc_mark" | "__cit.save_rets" | "__cit.restore_rets" | "__cit.ipairs_aux")
}

fn is_disallowed_binary_builtin(name: &str, custom_env: bool, has_io: bool) -> bool {
    // Never allow untrusted binary chunks to forge internal VM/host/mutator dispatch builtins,
    // except pure ISO Lua 5.4 `<close>` and `ipairs` opcodes lowered from standard syntax.
    if (name.starts_with("__cit.") && !is_safe_lua54_internal_op(name))
        || name.starts_with("luafl.")
        || name.starts_with("cit.")
        || name.starts_with("boajit.")
    {
        return true;
    }
    let Some(builtin) = super::GeneralBuiltin::from_name(name) else {
        return true;
    };
    if !has_io
        && matches!(
            builtin,
            super::GeneralBuiltin::IoOpen
                | super::GeneralBuiltin::IoClose
                | super::GeneralBuiltin::IoInput
                | super::GeneralBuiltin::IoOutput
                | super::GeneralBuiltin::IoRead
                | super::GeneralBuiltin::IoWrite
                | super::GeneralBuiltin::IoFlush
                | super::GeneralBuiltin::IoLines
                | super::GeneralBuiltin::IoTmpfile
                | super::GeneralBuiltin::IoType
                | super::GeneralBuiltin::Loadfile
                | super::GeneralBuiltin::Dofile
                | super::GeneralBuiltin::OsGetenv
                | super::GeneralBuiltin::OsRemove
                | super::GeneralBuiltin::OsRename
                | super::GeneralBuiltin::OsTmpname
        )
    {
        return true;
    }
    // Under a custom `_ENV` sandbox, forbid direct BuiltinCalls that bypass `_ENV` lookup.
    if custom_env
        && (name.starts_with("debug.")
            || name.starts_with("io.")
            || name.starts_with("os.")
            || name.starts_with("package.")
            || name.starts_with("coroutine.")
            || matches!(
                builtin,
                super::GeneralBuiltin::Require
                    | super::GeneralBuiltin::Load
                    | super::GeneralBuiltin::Loadfile
                    | super::GeneralBuiltin::Dofile
                    | super::GeneralBuiltin::Collectgarbage
                    | super::GeneralBuiltin::Print
                    | super::GeneralBuiltin::Warn
                    | super::GeneralBuiltin::StringDump
                    | super::GeneralBuiltin::Setmetatable
                    | super::GeneralBuiltin::Getmetatable
                    | super::GeneralBuiltin::Rawget
                    | super::GeneralBuiltin::Rawset
                    | super::GeneralBuiltin::MathRandom
                    | super::GeneralBuiltin::MathRandomseed
            ))
    {
        return true;
    }
    false
}

fn validate_loaded_binary_chunk(
    loaded: &LoadedBinaryChunk,
    custom_env: bool,
    has_io: bool,
) -> Result<(), String> {
    let fn_count = loaded.funcs.len();
    let const_count = loaded.constants.len();
    let mut total_vars = 0usize;
    for sf in &loaded.funcs {
        total_vars = total_vars
            .checked_add(sf.num_vars as usize)
            .filter(|&t| t <= MAX_BIN_TOTAL_VARS)
            .ok_or(ERR_CORRUPTED)?;
        if sf.num_vars > MAX_BIN_VARS
            || sf.num_labels > MAX_BIN_LABELS
            || sf.num_params > MAX_BIN_VARS
            || sf.param_vars.len() != sf.num_params as usize
        {
            return Err(String::from(ERR_CORRUPTED));
        }
        for ld in &sf.local_debug {
            match ld.slot {
                super::super::ir::DebugLocalSlot::Var(v) if v >= sf.num_vars => {
                    return Err(String::from(ERR_CORRUPTED));
                }
                super::super::ir::DebugLocalSlot::Upval(u) if u >= loaded.num_upvals => {
                    return Err(String::from(ERR_CORRUPTED));
                }
                _ => {}
            }
        }
        super::super::validate::validate_single_func_ir(
            sf,
            loaded.num_upvals,
            const_count,
            0,
            fn_count,
            false,
        )
        .map_err(|_| String::from(ERR_CORRUPTED))?;
        validate_binary_sandbox_stmts(&sf.stmts, custom_env, has_io)?;
    }
    Ok(())
}

fn validate_binary_sandbox_stmts(
    stmts: &[GeneralStmt],
    custom_env: bool,
    has_io: bool,
) -> Result<(), String> {
    for stmt in stmts {
        match stmt {
            GeneralStmt::AssignVar { expr, .. }
            | GeneralStmt::AssignUpval { expr, .. }
            | GeneralStmt::AssignBuf { expr }
            | GeneralStmt::ExprStmt(expr) => {
                validate_binary_sandbox_expr(expr, custom_env, has_io)?;
            }
            GeneralStmt::TableSet { table, key, val } => {
                validate_binary_sandbox_expr(table, custom_env, has_io)?;
                validate_binary_sandbox_expr(key, custom_env, has_io)?;
                validate_binary_sandbox_expr(val, custom_env, has_io)?;
            }
            GeneralStmt::MultiAssignCall { call, .. } => {
                validate_binary_sandbox_expr(call, custom_env, has_io)?;
            }
            GeneralStmt::If { cond, then_body, else_body } => {
                validate_binary_sandbox_expr(cond, custom_env, has_io)?;
                validate_binary_sandbox_stmts(then_body, custom_env, has_io)?;
                validate_binary_sandbox_stmts(else_body, custom_env, has_io)?;
            }
            GeneralStmt::While { cond, body } | GeneralStmt::RepeatUntil { body, cond } => {
                validate_binary_sandbox_expr(cond, custom_env, has_io)?;
                validate_binary_sandbox_stmts(body, custom_env, has_io)?;
            }
            GeneralStmt::ForRange { start, end, step, body, .. } => {
                validate_binary_sandbox_expr(start, custom_env, has_io)?;
                validate_binary_sandbox_expr(end, custom_env, has_io)?;
                validate_binary_sandbox_expr(step, custom_env, has_io)?;
                validate_binary_sandbox_stmts(body, custom_env, has_io)?;
            }
            GeneralStmt::ForIn { iter_arg, body, .. } => {
                validate_binary_sandbox_expr(iter_arg, custom_env, has_io)?;
                validate_binary_sandbox_stmts(body, custom_env, has_io)?;
            }
            GeneralStmt::Return(es) => {
                for e in es {
                    validate_binary_sandbox_expr(e, custom_env, has_io)?;
                }
            }
            GeneralStmt::TailCall { callee, args } => {
                validate_binary_sandbox_expr(callee, custom_env, has_io)?;
                for a in args {
                    validate_binary_sandbox_expr(a, custom_env, has_io)?;
                }
            }
            GeneralStmt::IfPreambleNotHydrated(b) => {
                validate_binary_sandbox_stmts(b, custom_env, has_io)?;
            }
            _ => {}
        }
    }
    Ok(())
}

fn validate_binary_sandbox_expr(
    expr: &GeneralExpr,
    custom_env: bool,
    has_io: bool,
) -> Result<(), String> {
    match expr {
        GeneralExpr::GetGlobalEnv => Err(String::from(ERR_CORRUPTED)),
        GeneralExpr::BuiltinCall { name, args } => {
            if is_disallowed_binary_builtin(name, custom_env, has_io) {
                return Err(String::from(ERR_CORRUPTED));
            }
            for a in args {
                validate_binary_sandbox_expr(a, custom_env, has_io)?;
            }
            Ok(())
        }
        GeneralExpr::SingleVal(inner) | GeneralExpr::Unary { expr: inner, .. } => {
            validate_binary_sandbox_expr(inner, custom_env, has_io)
        }
        GeneralExpr::TableNew { array_items, map_items } => {
            for e in array_items {
                validate_binary_sandbox_expr(e, custom_env, has_io)?;
            }
            for (k, v) in map_items {
                validate_binary_sandbox_expr(k, custom_env, has_io)?;
                validate_binary_sandbox_expr(v, custom_env, has_io)?;
            }
            Ok(())
        }
        GeneralExpr::TableGet { table, key } => {
            validate_binary_sandbox_expr(table, custom_env, has_io)?;
            validate_binary_sandbox_expr(key, custom_env, has_io)
        }
        GeneralExpr::Binary { lhs, rhs, .. } => {
            validate_binary_sandbox_expr(lhs, custom_env, has_io)?;
            validate_binary_sandbox_expr(rhs, custom_env, has_io)
        }
        GeneralExpr::Call { callee, args } => {
            validate_binary_sandbox_expr(callee, custom_env, has_io)?;
            for a in args {
                validate_binary_sandbox_expr(a, custom_env, has_io)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

struct LoadedBinaryChunk {
    funcs: Vec<GeneralFuncIr>,
    constants: Vec<Vec<u8>>,
    upval_names_per_fn: Vec<Vec<String>>,
    num_upvals: u32,
    root_upval_count: u32,
    stripped: bool,
    root_is_main: bool,
}

fn install_loaded_binary_funcs(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    mut loaded: LoadedBinaryChunk,
    chunk_name: &str,
    env_override: Option<u64>,
) -> Result<u64, String> {
    let max_items = arena.max_arena_items();
    let new_upvals = arena.upvalues.len().checked_add(loaded.num_upvals as usize);
    let new_remap = arena.upval_remap.len().checked_add(loaded.num_upvals as usize);
    let new_protos = arena.sub_func_ptrs.len().checked_add(loaded.funcs.len());
    let new_closures = arena.closures.len().checked_add(usize::from(loaded.root_upval_count > 0));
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
    if upval_base.checked_add(loaded.num_upvals).is_none()
        || proto_base.checked_add(loaded.funcs.len() as u32).is_none()
    {
        return Err(String::from("not enough memory"));
    }
    let const_map = intern_dynamic_chunk_consts(arena, &loaded.constants)?;
    let mut root_cells = Vec::with_capacity((loaded.root_upval_count as usize).min(256));
    for idx in 0..loaded.num_upvals {
        let cell = arena.upvalues.len() as u32;
        arena.upvalues.push(DYN_NIL);
        arena.upval_remap.push(cell);
        if idx < loaded.root_upval_count {
            root_cells.push((upval_base + idx, cell));
        }
    }
    if let Some(&(_, first_cell)) = root_cells.first() {
        let first_val = env_override
            .or_else(|| arena.global_env_table_id.map(|gid| make_tagged(KIND_TABLE, gid)))
            .unwrap_or(DYN_NIL);
        arena.upvalues[first_cell as usize] = first_val;
    }
    loaded.funcs =
        demote_loaded_binary_funcs(loaded.funcs, loaded.num_upvals, loaded.root_upval_count);
    let mut frame_local = std::collections::HashSet::new();
    for u in 0..loaded.num_upvals {
        frame_local.insert(upval_base.saturating_add(u));
    }
    for sf in &mut loaded.funcs {
        super::super::rebase::rebase_sub_func_ir(sf, &const_map, upval_base, proto_base);
        for &u in &sf.local_upvals {
            frame_local.insert(u);
        }
        for &(_, u) in &sf.param_upvals {
            frame_local.insert(u);
        }
        super::super::rebase::collect_alloc_upval_cells(&sf.stmts, &mut frame_local);
    }
    let captured = compute_proto_captured_upvals(&loaded.funcs, &frame_local, proto_base);
    let num_funcs = loaded.funcs.len();
    for (i, ((sf, cap), uv_names)) in
        loaded.funcs.into_iter().zip(captured).zip(loaded.upval_names_per_fn).enumerate()
    {
        register_loaded_binary_proto(
            arena,
            proto_base.saturating_add(i as u32),
            (sf, cap, uv_names),
            (chunk_name, i == 0 && loaded.root_is_main, loaded.stripped),
        );
    }
    attach_dynamic_proto_consts(arena, proto_base, num_funcs, &const_map);
    let result = if !root_cells.is_empty() {
        let cl_idx = arena.closures.len() as u32;
        arena.closures.push(JitClosure { proto_id: proto_base, upvals: root_cells });
        make_tagged(KIND_CLOSURE, CLOSURE_INST_BIT | cl_idx)
    } else {
        make_tagged(KIND_CLOSURE, proto_base)
    };
    ctx.sync_arena_descriptors(arena);
    Ok(result)
}

fn demote_loaded_binary_funcs(
    funcs: Vec<GeneralFuncIr>,
    num_upvalues: u32,
    root_upval_count: u32,
) -> Vec<GeneralFuncIr> {
    let mut prog = super::super::GeneralIrProgram {
        main_func: GeneralFuncIr {
            num_vars: 0,
            num_params: 0,
            param_vars: Vec::new(),
            param_upvals: Vec::new(),
            local_upvals: Vec::new(),
            is_vararg: false,
            num_labels: 0,
            debug_name: None,
            linedefined: 0,
            lastlinedefined: 0,
            param_names: Vec::new(),
            local_debug: Vec::new(),
            stmts: if funcs.is_empty() {
                Vec::new()
            } else {
                vec![GeneralStmt::Return(vec![GeneralExpr::ClosureNew { proto_id: 0 }])]
            },
        },
        sub_funcs: funcs,
        num_upvalues,
        num_persistent_upvalues: root_upval_count,
        uses_cross_call_state: false,
        uses_testcase_state: false,
        constants: Vec::new(),
        uses_donors: false,
        upval_names: Vec::new(),
    };
    let _ = super::super::opt::demote_unshared_main_upvals(&mut prog);
    prog.sub_funcs
}

fn register_loaded_binary_proto(
    arena: &mut GeneralHostArena,
    gpid: u32,
    (sf, cap, uv_names): (GeneralFuncIr, Vec<u32>, Vec<String>),
    (chunk_name, is_main, is_stripped): (&str, bool, bool),
) {
    let children = collect_child_protos_in_stmts(&sf.stmts);
    let va = sf.is_vararg;
    let arc_sf = Arc::new(sf);
    let mut dinfo = if is_main {
        ProtoDebugInfo::for_chunk(chunk_name)
    } else {
        ProtoDebugInfo::for_func_span(
            chunk_name,
            arc_sf.debug_name.clone(),
            arc_sf.linedefined,
            arc_sf.lastlinedefined,
        )
    };
    dinfo.is_stripped = is_stripped;
    dinfo.upval_names = uv_names;
    dinfo.func_ir = Some(Arc::clone(&arc_sf));
    let is_empty =
        arc_sf.stmts.is_empty() && arc_sf.local_upvals.is_empty() && arc_sf.param_upvals.is_empty();
    let fn_ptr = if is_empty {
        0usize
    } else {
        let interp_idx = arena.interp_sub_funcs.len();
        arena.interp_sub_funcs.push(arc_sf);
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
    arena.proto_debug_info.push(dinfo);
    if let Some(ref mut vm) = arena.vm_modules {
        vm.dynamic_proto_children.push((gpid, children));
    }
}

fn serialize_proto_tree(
    arena: &GeneralHostArena,
    root_pid: u32,
    root_cl_upvals: Option<&[u32]>,
    strip: bool,
) -> Result<Vec<u8>, String> {
    let mut proto_order = Vec::new();
    let mut proto_map: FxHashMap<u32, u32> = FxHashMap::default();
    let mut queue = VecDeque::new();
    proto_map.insert(root_pid, 0);
    proto_order.push(root_pid);
    queue.push_back(root_pid);
    while let Some(pid) = queue.pop_front() {
        let sf = lookup_proto_ir(arena, pid)
            .ok_or_else(|| String::from("unable to dump given function"))?;
        for child in collect_child_protos_in_stmts(&sf.stmts) {
            if let Entry::Vacant(entry) = proto_map.entry(child) {
                let local_id = proto_order.len() as u32;
                entry.insert(local_id);
                proto_order.push(child);
                queue.push_back(child);
            }
        }
    }

    let mut funcs: Vec<GeneralFuncIr> = Vec::with_capacity(proto_order.len());
    let mut upval_names_per_fn: Vec<Vec<String>> = Vec::with_capacity(proto_order.len());
    for &pid in &proto_order {
        let sf = lookup_proto_ir(arena, pid)
            .ok_or_else(|| String::from("unable to dump given function"))?;
        let mut cloned = (*sf).clone();
        if strip {
            strip_func_debug(&mut cloned);
            upval_names_per_fn.push(Vec::new());
        } else {
            let names = arena
                .proto_debug_info
                .get(pid as usize)
                .map(|d| d.upval_names.clone())
                .unwrap_or_default();
            upval_names_per_fn.push(names);
        }
        funcs.push(cloned);
    }

    let mut remapper = DumpRemapper::new(arena);
    let root_caps: Vec<u32> = root_cl_upvals
        .map(<[u32]>::to_vec)
        .or_else(|| arena.proto_captured_upvals.get(root_pid as usize).cloned())
        .unwrap_or_default();
    for u in &root_caps {
        remapper.map_upval(*u);
    }
    let uses_global_env = funcs.iter().any(|f| stmts_use_global_env(&f.stmts));
    let synth_env_uv = if uses_global_env {
        let uv = remapper.alloc_synth_upval();
        if !strip {
            while upval_names_per_fn[0].len() < uv as usize {
                upval_names_per_fn[0].push(String::new());
            }
            upval_names_per_fn[0].push(String::from("_ENV"));
        }
        Some(uv)
    } else {
        None
    };
    let root_upval_count = remapper.next_upval;
    for sf in &mut funcs {
        remapper.remap_func(sf, &proto_map, synth_env_uv);
    }

    let root_di = arena.proto_debug_info.get(root_pid as usize);
    let eff_strip = strip || root_di.is_some_and(|d| d.is_stripped);
    let root_is_main = root_di.is_some_and(|d| d.is_main);
    let root_source = if eff_strip { "" } else { root_di.map_or("=?", |d| d.source.as_str()) };
    let mut payload = Vec::new();
    payload.push(u8::from(eff_strip) | (u8::from(root_is_main) << 1));
    write_bytes(&mut payload, root_source.as_bytes());
    write_u32(&mut payload, remapper.next_upval);
    write_u32(&mut payload, root_upval_count);
    write_u32(&mut payload, remapper.constants.len() as u32);
    for c in &remapper.constants {
        write_bytes(&mut payload, c);
    }
    write_u32(&mut payload, funcs.len() as u32);
    for (sf, names) in funcs.iter().zip(upval_names_per_fn.iter()) {
        write_func_ir(&mut payload, sf);
        write_u32(&mut payload, names.len() as u32);
        for n in names {
            write_bytes(&mut payload, n.as_bytes());
        }
    }

    let crc = crc32fast::hash(&payload);
    let mut out = Vec::with_capacity(HEADER_TOTAL_LEN + 8 + payload.len());
    out.extend_from_slice(LUA54_BIN_PREFIX);
    out.extend_from_slice(&LUAC_INT.to_ne_bytes());
    out.extend_from_slice(&LUAC_NUM.to_ne_bytes());
    write_u32(&mut out, payload.len() as u32);
    write_u32(&mut out, crc);
    out.extend_from_slice(&payload);
    Ok(out)
}

fn lookup_proto_ir(arena: &GeneralHostArena, pid: u32) -> Option<Arc<GeneralFuncIr>> {
    if let Some(ir) = arena.proto_debug_info.get(pid as usize).and_then(|d| d.func_ir.as_ref()) {
        return Some(Arc::clone(ir));
    }
    let fn_ptr = *arena.sub_func_ptrs.get(pid as usize)?;
    if fn_ptr == 0 {
        return Some(Arc::new(GeneralFuncIr {
            num_vars: 0,
            num_params: 0,
            param_vars: Vec::new(),
            param_upvals: Vec::new(),
            local_upvals: Vec::new(),
            is_vararg: arena.vararg_subfuncs.get(pid as usize).copied().unwrap_or(false),
            num_labels: 0,
            debug_name: None,
            linedefined: 0,
            lastlinedefined: 0,
            param_names: Vec::new(),
            local_debug: Vec::new(),
            stmts: Vec::new(),
        }));
    }
    if (fn_ptr & INTERP_SUBFUNC_BIT) != 0 {
        return arena.interp_sub_funcs.get(fn_ptr & !INTERP_SUBFUNC_BIT).map(Arc::clone);
    }
    None
}

fn strip_func_debug(sf: &mut GeneralFuncIr) {
    sf.debug_name = None;
    sf.lastlinedefined = sf.linedefined;
    sf.param_names.clear();
    for ld in &mut sf.local_debug {
        ld.name = String::from("(temporary)");
        ld.start_line = 0;
        ld.end_line = u32::MAX;
    }
    strip_stmts(&mut sf.stmts);
}

fn strip_stmts(stmts: &mut Vec<GeneralStmt>) {
    stmts.retain_mut(|s| match s {
        GeneralStmt::SetLine(_) | GeneralStmt::SetDiag(_) => false,
        GeneralStmt::If { then_body, else_body, .. } => {
            strip_stmts(then_body);
            strip_stmts(else_body);
            true
        }
        GeneralStmt::While { body, .. }
        | GeneralStmt::RepeatUntil { body, .. }
        | GeneralStmt::ForRange { body, .. }
        | GeneralStmt::ForIn { body, .. }
        | GeneralStmt::IfPreambleNotHydrated(body) => {
            strip_stmts(body);
            true
        }
        _ => true,
    });
}

pub(crate) fn stmts_use_global_env(stmts: &[GeneralStmt]) -> bool {
    fn expr_uses(e: &GeneralExpr) -> bool {
        match e {
            GeneralExpr::GetGlobalEnv => true,
            GeneralExpr::SingleVal(i) | GeneralExpr::Unary { expr: i, .. } => expr_uses(i),
            GeneralExpr::Binary { lhs, rhs, .. }
            | GeneralExpr::TableGet { table: lhs, key: rhs } => expr_uses(lhs) || expr_uses(rhs),
            GeneralExpr::TableNew { array_items, map_items } => {
                array_items.iter().any(expr_uses)
                    || map_items.iter().any(|(k, v)| expr_uses(k) || expr_uses(v))
            }
            GeneralExpr::Call { callee, args } => expr_uses(callee) || args.iter().any(expr_uses),
            GeneralExpr::BuiltinCall { args, .. } => args.iter().any(expr_uses),
            _ => false,
        }
    }
    stmts.iter().any(|s| match s {
        GeneralStmt::AssignVar { expr, .. }
        | GeneralStmt::AssignUpval { expr, .. }
        | GeneralStmt::AssignBuf { expr }
        | GeneralStmt::ExprStmt(expr)
        | GeneralStmt::MultiAssignCall { call: expr, .. } => expr_uses(expr),
        GeneralStmt::TableSet { table, key, val } => {
            expr_uses(table) || expr_uses(key) || expr_uses(val)
        }
        GeneralStmt::If { cond, then_body, else_body } => {
            expr_uses(cond) || stmts_use_global_env(then_body) || stmts_use_global_env(else_body)
        }
        GeneralStmt::While { cond, body } | GeneralStmt::RepeatUntil { body, cond } => {
            expr_uses(cond) || stmts_use_global_env(body)
        }
        GeneralStmt::ForRange { start, end, step, body, .. } => {
            expr_uses(start) || expr_uses(end) || expr_uses(step) || stmts_use_global_env(body)
        }
        GeneralStmt::ForIn { iter_arg, body, .. } => {
            expr_uses(iter_arg) || stmts_use_global_env(body)
        }
        GeneralStmt::Return(es) => es.iter().any(expr_uses),
        GeneralStmt::TailCall { callee, args } => expr_uses(callee) || args.iter().any(expr_uses),
        GeneralStmt::IfPreambleNotHydrated(b) => stmts_use_global_env(b),
        _ => false,
    })
}

struct DumpRemapper<'a> {
    arena: &'a GeneralHostArena,
    const_map: FxHashMap<u32, u32>,
    constants: Vec<Vec<u8>>,
    upval_map: FxHashMap<u32, u32>,
    next_upval: u32,
}

impl<'a> DumpRemapper<'a> {
    fn new(arena: &'a GeneralHostArena) -> Self {
        Self {
            arena,
            const_map: FxHashMap::default(),
            constants: Vec::new(),
            upval_map: FxHashMap::default(),
            next_upval: 0,
        }
    }

    fn map_const(&mut self, sid: u32) -> u32 {
        if let Some(&idx) = self.const_map.get(&sid) {
            return idx;
        }
        let idx = self.constants.len() as u32;
        let bytes = self.arena.try_str_bytes(sid).unwrap_or(&[]).to_vec();
        self.constants.push(bytes);
        self.const_map.insert(sid, idx);
        idx
    }

    fn map_upval(&mut self, uv: u32) -> u32 {
        if let Some(&idx) = self.upval_map.get(&uv) {
            return idx;
        }
        let idx = self.next_upval;
        self.next_upval = self.next_upval.saturating_add(1);
        self.upval_map.insert(uv, idx);
        idx
    }

    fn alloc_synth_upval(&mut self) -> u32 {
        let idx = self.next_upval;
        self.next_upval = self.next_upval.saturating_add(1);
        idx
    }

    fn remap_func(
        &mut self,
        sf: &mut GeneralFuncIr,
        proto_map: &FxHashMap<u32, u32>,
        synth_env_uv: Option<u32>,
    ) {
        for (_, u) in &mut sf.param_upvals {
            *u = self.map_upval(*u);
        }
        for u in &mut sf.local_upvals {
            *u = self.map_upval(*u);
        }
        for ld in &mut sf.local_debug {
            if let super::super::ir::DebugLocalSlot::Upval(u) = &mut ld.slot {
                *u = self.map_upval(*u);
            }
        }
        self.remap_stmts(&mut sf.stmts, proto_map, synth_env_uv);
    }

    fn remap_stmts(
        &mut self,
        stmts: &mut [GeneralStmt],
        proto_map: &FxHashMap<u32, u32>,
        synth_env_uv: Option<u32>,
    ) {
        for s in stmts {
            match s {
                GeneralStmt::AssignVar { expr, .. }
                | GeneralStmt::AssignBuf { expr }
                | GeneralStmt::ExprStmt(expr) => self.remap_expr(expr, proto_map, synth_env_uv),
                GeneralStmt::AssignUpval { upval, expr } => {
                    *upval = self.map_upval(*upval);
                    self.remap_expr(expr, proto_map, synth_env_uv);
                }
                GeneralStmt::AllocUpvalCell(u) => *u = self.map_upval(*u),
                GeneralStmt::TableSet { table, key, val } => {
                    self.remap_expr(table, proto_map, synth_env_uv);
                    self.remap_expr(key, proto_map, synth_env_uv);
                    self.remap_expr(val, proto_map, synth_env_uv);
                }
                GeneralStmt::MultiAssignCall { call, targets } => {
                    self.remap_expr(call, proto_map, synth_env_uv);
                    for t in targets {
                        if let GeneralAssignTarget::Upval(u) = t {
                            *u = self.map_upval(*u);
                        }
                    }
                }
                GeneralStmt::If { cond, then_body, else_body } => {
                    self.remap_expr(cond, proto_map, synth_env_uv);
                    self.remap_stmts(then_body, proto_map, synth_env_uv);
                    self.remap_stmts(else_body, proto_map, synth_env_uv);
                }
                GeneralStmt::While { cond, body } | GeneralStmt::RepeatUntil { body, cond } => {
                    self.remap_expr(cond, proto_map, synth_env_uv);
                    self.remap_stmts(body, proto_map, synth_env_uv);
                }
                GeneralStmt::ForRange { start, end, step, body, .. } => {
                    self.remap_expr(start, proto_map, synth_env_uv);
                    self.remap_expr(end, proto_map, synth_env_uv);
                    self.remap_expr(step, proto_map, synth_env_uv);
                    self.remap_stmts(body, proto_map, synth_env_uv);
                }
                GeneralStmt::ForIn { iter_arg, body, .. } => {
                    self.remap_expr(iter_arg, proto_map, synth_env_uv);
                    self.remap_stmts(body, proto_map, synth_env_uv);
                }
                GeneralStmt::Return(es) => {
                    for e in es {
                        self.remap_expr(e, proto_map, synth_env_uv);
                    }
                }
                GeneralStmt::TailCall { callee, args } => {
                    self.remap_expr(callee, proto_map, synth_env_uv);
                    for a in args {
                        self.remap_expr(a, proto_map, synth_env_uv);
                    }
                }
                GeneralStmt::SetDiag(word) => {
                    *word = super::super::runtime::map_diag_pair(*word, |sid| self.map_const(sid));
                }
                GeneralStmt::IfPreambleNotHydrated(b) => {
                    self.remap_stmts(b, proto_map, synth_env_uv);
                }
                _ => {}
            }
        }
    }

    fn remap_expr(
        &mut self,
        expr: &mut GeneralExpr,
        proto_map: &FxHashMap<u32, u32>,
        synth_env_uv: Option<u32>,
    ) {
        match expr {
            GeneralExpr::ConstStr(sid) => *sid = self.map_const(*sid),
            GeneralExpr::Upval(u) => *u = self.map_upval(*u),
            GeneralExpr::GetGlobalEnv => {
                if let Some(uv) = synth_env_uv {
                    *expr = GeneralExpr::Upval(uv);
                }
            }
            GeneralExpr::ClosureNew { proto_id } => {
                if let Some(&mapped) = proto_map.get(proto_id) {
                    *proto_id = mapped;
                }
            }
            GeneralExpr::SingleVal(i) | GeneralExpr::Unary { expr: i, .. } => {
                self.remap_expr(i, proto_map, synth_env_uv);
            }
            GeneralExpr::Binary { lhs, rhs, .. }
            | GeneralExpr::TableGet { table: lhs, key: rhs } => {
                self.remap_expr(lhs, proto_map, synth_env_uv);
                self.remap_expr(rhs, proto_map, synth_env_uv);
            }
            GeneralExpr::TableNew { array_items, map_items } => {
                for e in array_items {
                    self.remap_expr(e, proto_map, synth_env_uv);
                }
                for (k, v) in map_items {
                    self.remap_expr(k, proto_map, synth_env_uv);
                    self.remap_expr(v, proto_map, synth_env_uv);
                }
            }
            GeneralExpr::Call { callee, args } => {
                self.remap_expr(callee, proto_map, synth_env_uv);
                for a in args {
                    self.remap_expr(a, proto_map, synth_env_uv);
                }
            }
            GeneralExpr::BuiltinCall { args, .. } => {
                for a in args {
                    self.remap_expr(a, proto_map, synth_env_uv);
                }
            }
            _ => {}
        }
    }
}
