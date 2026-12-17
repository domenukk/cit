//! First-class Lua 5.4 frontend, two-tier Cranelift JIT compiler, and Tier-A vs. Tier-B
//! differential verification (`cit_lua::lua`).
//!
//! Provides a clean, modular entry point for compiling and executing Lua 5.4 programs and
//! buffer mutators directly to native x86-64 machine code via Cranelift:
//! - **Tier A (`JitTier::TierAUnboxed`):** Specialized unboxed scalar & in-place byte-slice
//!   Cranelift compiler with 4-pass monotone interval analysis (`range_analysis`) and zero-copy
//!   `mutate_slice_in_place` execution.
//! - **Tier B (`JitTier::TierBGeneral`):** Full ISO / PUC-Rio Lua 5.4 multi-function tagged-value
//!   (`DynVal`) Cranelift compiler with middle-end constant/branch/LICM optimization (`general::opt`),
//!   supporting arbitrary tables, metatables, closures, upvalues, coroutines, patterns, `string.pack`,
//!   `utf8.*`, and `pcall`/`xpcall`.

pub mod convert;
pub mod host;
pub(crate) mod seq_index;
pub mod shrink;
pub mod table;
pub mod vm;

use std::collections::BTreeMap;
use std::path::Path;

pub use self::convert::{FromLua, FromLuaMulti, IntoLua, IntoLuaMulti, LuaMultiValue};
pub use self::host::{
    LuaHostCall, LuaHostRegistry, HOST_CALL_BASE_FUEL, HOST_FUEL_BYTES_PER_UNIT,
    MAX_HOST_MULTI_RETURNS, MAX_HOST_PAYLOAD_BYTES, MAX_HOST_STRING_BYTES, MAX_HOST_TABLE_DEPTH,
};
#[doc(hidden)]
pub use self::seq_index::LuaSeqIndex;
pub use self::table::{lua_type_error, LuaBytes, LuaError, LuaTable};
pub use self::vm::{
    Lua, LuaChunkId, LuaConfig, LuaFuncRef, LuaFunction, LuaFunctionRef, LuaIoPolicy, LuaPrintMode,
    LuaTableRef, LuaUserData, LuaUserDataRef, LuaWarnCallback, DEFAULT_VM_FUEL,
    DEFAULT_VM_GC_THRESHOLD, DEFAULT_VM_JIT_THRESHOLD, DEFAULT_VM_MAX_OUTPUT_BYTES,
};

pub use crate::jit::compile_stack::with_compile_stack;
pub use crate::jit::mutator_jit::{
    compile_lua_mutator, compile_lua_mutator_with_libs, dispatch_host_havoc_range,
    dispatch_host_kraft_lengths, get_or_compile_cached, get_or_compile_simple, lua_cache_compiles,
    lua_cache_entry_count, lua_cache_evictions, lua_cache_hits, lua_cache_misses,
    lua_cache_resident_bytes, lua_cache_singleflight_waits, register_host_fuzzer_hooks,
    reset_lua_compile_cache, script_has_mutable_preamble_state, script_mutated_preamble_locals,
    CompiledJitMutator, HostHavocRangeFn, HostKraftLengthsFn, JitBenchmarkOptions, JitDisasmMode,
    JitFunctionProfile, JitHelperCallStat, JitHotLoopBenchmark, JitMutationOutcome,
    JitMutatorError, JitMutatorProfileReport, JitPersistentKey, JitPersistentVal, JitStateMap,
    JitTierKind, MutatorCacheKey, MutatorCompileKind,
};
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub use crate::jit::mutator_jit::{
    profile_and_benchmark_lua_mutator, profile_and_benchmark_lua_mutator_with_libs,
};
pub use shrink::{
    ast_program_node_count, divergence_class, format_lua_program, shrink_lua_tier_diff,
    shrink_lua_with_classifier,
};

use crate::jit::mutator_jit::cache::{
    get_or_compile_simple_with_schema, try_get_l1_cached_with_schema,
};
use crate::jit::mutator_jit::general::lower::{
    lower_general_lua_program_with_preamble, lower_general_lua_program_with_preamble_and_host,
};
use crate::jit::mutator_jit::general::opt::optimize_general_program;
use crate::jit::mutator_jit::lua_intrinsics::expand_lua_requires;
use crate::jit::mutator_jit::lua_lower::LuaMutatorLowerer;
use crate::jit::mutator_jit::lua_parser::parse_lua_mutator_chunk_parts;
use crate::jit::mutator_jit::state_store::preamble_has_mutable_state;
use crate::jit::mutator_jit::{compile_general_for_target, compile_ir_for_target};

/// Default instruction/backedge fuel for standalone Lua 5.4 evaluation.
pub const DEFAULT_EVAL_MAX_FUEL: u32 = 100_000;
/// Default maximum output buffer size for standalone Lua 5.4 evaluation.
pub const DEFAULT_EVAL_MAX_SIZE: usize = 65_536;

/// Compilation tier selected by the Lua 5.4 JIT pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JitTier {
    /// Tier A: Unboxed 64-bit integer + zero-copy byte-slice Cranelift IR.
    TierAUnboxed,
    /// Tier B: Full Lua 5.4 64-bit tagged `DynVal` + multi-function Cranelift IR.
    TierBGeneral,
}

/// Structured Lua 5.4 value returned across the host boundary by [`eval_lua_value`].
#[derive(Debug, Clone, PartialEq)]
pub enum LuaValue {
    /// Lua `nil`.
    Nil,
    /// Lua `boolean` (`true` or `false`).
    Bool(bool),
    /// Lua 64-bit signed `integer`.
    Int(i64),
    /// Lua 64-bit IEEE-754 `float`.
    Float(f64),
    /// Lua arbitrary byte `string`.
    Bytes(Vec<u8>),
    /// Lua `table` with 1-based sequence `array` and ordered key-value `map`.
    Table {
        /// 1-based sequence prefix.
        array: Vec<LuaValue>,
        /// Non-array entries in deterministic insertion order.
        map: Vec<(LuaValue, LuaValue)>,
    },
    /// GC-managed Rust `userdata` handle inside a [`Lua`] VM.
    UserData(LuaUserData),
    /// Live, GC-rooted reference to an in-VM Lua table (preserves table identity across host calls).
    TableRef(LuaTableRef),
}

impl LuaValue {
    /// Extract a structured [`LuaValue`] from a 64-bit tagged `DynVal` inside `arena`, returning
    /// `Err` if the table graph contains a cycle.
    pub fn try_from_arena_val(
        arena: &crate::jit::mutator_jit::general::GeneralHostArena,
        val: u64,
        depth: usize,
    ) -> Result<Self, LuaError> {
        let mut budget = crate::jit::mutator_jit::state_store::MAX_EXPORT_NODES;
        let mut ancestors = Vec::new();
        Self::try_from_arena_val_inner(arena, val, depth, &mut budget, &mut ancestors)
    }

    /// Extract a structured [`LuaValue`] from a 64-bit tagged `DynVal` inside `arena` without
    /// panicking (cyclic back-edges truncate safely to [`LuaValue::Nil`]; prefer
    /// [`Self::try_from_arena_val`] when explicit cycle errors are desired).
    #[must_use]
    pub fn from_arena_val(
        arena: &crate::jit::mutator_jit::general::GeneralHostArena,
        val: u64,
        depth: usize,
    ) -> Self {
        let mut budget = crate::jit::mutator_jit::state_store::MAX_EXPORT_NODES;
        let mut ancestors = Vec::new();
        Self::from_arena_val_bounded(arena, val, depth, &mut budget, &mut ancestors)
    }

    fn try_from_arena_val_inner(
        arena: &crate::jit::mutator_jit::general::GeneralHostArena,
        val: u64,
        depth: usize,
        budget: &mut usize,
        ancestors: &mut Vec<u32>,
    ) -> Result<Self, LuaError> {
        use crate::jit::mutator_jit::general::{
            decode_dyn, DecodedDynVal, DYN_NIL, KIND_BOOL, KIND_BOXED_INT, KIND_NIL, KIND_STR,
            KIND_TABLE, KIND_USERDATA,
        };
        if depth > MAX_HOST_TABLE_DEPTH {
            return Err(JitMutatorError::RuntimeError(format!(
                "Lua table exceeds maximum export nesting depth ({MAX_HOST_TABLE_DEPTH})"
            )));
        }
        if val == DYN_NIL || *budget == 0 {
            return Ok(Self::Nil);
        }
        *budget -= 1;
        match decode_dyn(val) {
            DecodedDynVal::Int48(i) => Ok(Self::Int(i)),
            DecodedDynVal::Float(f) => Ok(Self::Float(f)),
            DecodedDynVal::Tag(KIND_BOXED_INT, idx) => {
                Ok(arena.boxed_ints.get(idx as usize).copied().map_or(Self::Nil, Self::Int))
            }
            DecodedDynVal::Tag(KIND_NIL, _) => Ok(Self::Nil),
            DecodedDynVal::Tag(KIND_BOOL, payload) => Ok(Self::Bool(payload != 0)),
            DecodedDynVal::Tag(KIND_STR, _) => {
                Ok(arena.get_bytes(val).map_or(Self::Nil, |b| Self::Bytes(b.to_vec())))
            }
            DecodedDynVal::Tag(KIND_USERDATA, uid) => Ok(arena
                .userdata
                .get(uid as usize)
                .and_then(|u| {
                    if !u.alive {
                        return None;
                    }
                    let cell = std::sync::Arc::downgrade(u.data.as_ref()?);
                    Some(Self::UserData(LuaUserData { id: uid, generation: u.generation, cell }))
                })
                .unwrap_or(Self::Nil)),
            DecodedDynVal::Tag(KIND_TABLE, payload) => {
                Self::try_table_from_arena_val(arena, payload, depth, budget, ancestors)
            }
            DecodedDynVal::Tag(_, _) => Ok(Self::Nil),
        }
    }

    fn try_table_from_arena_val(
        arena: &crate::jit::mutator_jit::general::GeneralHostArena,
        payload: u32,
        depth: usize,
        budget: &mut usize,
        ancestors: &mut Vec<u32>,
    ) -> Result<Self, LuaError> {
        use crate::jit::mutator_jit::general::{make_tagged, JitTableKey, DYN_NIL, KIND_STR};
        if (payload as usize) >= arena.tables_len {
            return Ok(Self::Nil);
        }
        if ancestors.contains(&payload) {
            return Err(JitMutatorError::RuntimeError(String::from(
                "cannot convert cyclic Lua table to owned LuaValue",
            )));
        }
        let Some(tbl) = arena.tables.get(payload as usize) else {
            return Ok(Self::Nil);
        };
        ancestors.push(payload);
        let border = arena.table_dense_len(payload) as usize;
        let mut array = Vec::with_capacity(border.min(*budget));
        for &elem in tbl.array.iter().take(border) {
            if *budget == 0 {
                break;
            }
            match Self::try_from_arena_val_inner(arena, elem, depth + 1, budget, ancestors) {
                Ok(v) => array.push(v),
                Err(e) => {
                    ancestors.pop();
                    return Err(e);
                }
            }
        }
        let mut map = Vec::with_capacity(tbl.map.len().min(*budget));
        for entry in &tbl.map {
            if *budget == 0 {
                break;
            }
            if entry.val == DYN_NIL {
                continue;
            }
            let key_val = match arena.decode_map_key(entry.key) {
                JitTableKey::Int(i) => Self::Int(i),
                JitTableKey::Bool(b) => Self::Bool(b),
                JitTableKey::FloatBits(bits) => Self::Float(f64::from_bits(bits)),
                JitTableKey::Str(sidx) => arena
                    .get_bytes(make_tagged(KIND_STR, sidx))
                    .map_or(Self::Nil, |b| Self::Bytes(b.to_vec())),
                JitTableKey::Table(_)
                | JitTableKey::Closure(_)
                | JitTableKey::Thread(_)
                | JitTableKey::UserData(_) => continue,
            };
            match Self::try_from_arena_val_inner(arena, entry.val, depth + 1, budget, ancestors) {
                Ok(v) => map.push((key_val, v)),
                Err(e) => {
                    ancestors.pop();
                    return Err(e);
                }
            }
        }
        ancestors.pop();
        Ok(Self::Table { array, map })
    }

    fn from_arena_val_bounded(
        arena: &crate::jit::mutator_jit::general::GeneralHostArena,
        val: u64,
        depth: usize,
        budget: &mut usize,
        ancestors: &mut Vec<u32>,
    ) -> Self {
        use crate::jit::mutator_jit::general::{
            decode_dyn, make_tagged, DecodedDynVal, JitTableKey, DYN_NIL, KIND_BOOL,
            KIND_BOXED_INT, KIND_NIL, KIND_STR, KIND_TABLE, KIND_USERDATA,
        };
        if depth > MAX_HOST_TABLE_DEPTH || val == DYN_NIL || *budget == 0 {
            return Self::Nil;
        }
        *budget -= 1;
        match decode_dyn(val) {
            DecodedDynVal::Int48(i) => Self::Int(i),
            DecodedDynVal::Float(f) => Self::Float(f),
            DecodedDynVal::Tag(KIND_BOXED_INT, idx) => {
                arena.boxed_ints.get(idx as usize).copied().map_or(Self::Nil, Self::Int)
            }
            DecodedDynVal::Tag(KIND_NIL, _) => Self::Nil,
            DecodedDynVal::Tag(KIND_BOOL, payload) => Self::Bool(payload != 0),
            DecodedDynVal::Tag(KIND_STR, _) => {
                arena.get_bytes(val).map_or(Self::Nil, |b| Self::Bytes(b.to_vec()))
            }
            DecodedDynVal::Tag(KIND_USERDATA, uid) => arena
                .userdata
                .get(uid as usize)
                .and_then(|u| {
                    if !u.alive {
                        return None;
                    }
                    let cell = std::sync::Arc::downgrade(u.data.as_ref()?);
                    Some(Self::UserData(LuaUserData { id: uid, generation: u.generation, cell }))
                })
                .unwrap_or(Self::Nil),
            DecodedDynVal::Tag(KIND_TABLE, payload) => {
                if (payload as usize) >= arena.tables_len || ancestors.contains(&payload) {
                    return Self::Nil;
                }
                let Some(tbl) = arena.tables.get(payload as usize) else {
                    return Self::Nil;
                };
                ancestors.push(payload);
                let border = arena.table_dense_len(payload) as usize;
                let mut array = Vec::with_capacity(border.min(*budget));
                for &elem in tbl.array.iter().take(border) {
                    if *budget == 0 {
                        break;
                    }
                    array.push(Self::from_arena_val_bounded(
                        arena,
                        elem,
                        depth + 1,
                        budget,
                        ancestors,
                    ));
                }
                let mut map = Vec::with_capacity(tbl.map.len().min(*budget));
                for entry in &tbl.map {
                    if *budget == 0 {
                        break;
                    }
                    if entry.val == DYN_NIL {
                        continue;
                    }
                    let key_val = match arena.decode_map_key(entry.key) {
                        JitTableKey::Int(i) => Self::Int(i),
                        JitTableKey::Bool(b) => Self::Bool(b),
                        JitTableKey::FloatBits(bits) => Self::Float(f64::from_bits(bits)),
                        JitTableKey::Str(sidx) => arena
                            .get_bytes(make_tagged(KIND_STR, sidx))
                            .map_or(Self::Nil, |b| Self::Bytes(b.to_vec())),
                        JitTableKey::Table(_)
                        | JitTableKey::Closure(_)
                        | JitTableKey::Thread(_)
                        | JitTableKey::UserData(_) => continue,
                    };
                    map.push((
                        key_val,
                        Self::from_arena_val_bounded(
                            arena,
                            entry.val,
                            depth + 1,
                            budget,
                            ancestors,
                        ),
                    ));
                }
                ancestors.pop();
                Self::Table { array, map }
            }
            DecodedDynVal::Tag(_, _) => Self::Nil,
        }
    }

    /// Allocate this [`LuaValue`] into `arena`, returning its 64-bit tagged `DynVal`.
    pub fn into_arena_val(
        &self,
        arena: &mut crate::jit::mutator_jit::general::GeneralHostArena,
        depth: usize,
    ) -> u64 {
        let mut node_budget = crate::jit::mutator_jit::state_store::MAX_EXPORT_NODES;
        let mut byte_budget = MAX_HOST_PAYLOAD_BYTES;
        self.to_arena_val_bounded(arena, depth, &mut node_budget, &mut byte_budget)
    }

    fn to_arena_val_bounded(
        &self,
        arena: &mut crate::jit::mutator_jit::general::GeneralHostArena,
        depth: usize,
        node_budget: &mut usize,
        byte_budget: &mut usize,
    ) -> u64 {
        use crate::jit::mutator_jit::general::{DYN_FALSE, DYN_NIL, DYN_TRUE};
        if depth > MAX_HOST_TABLE_DEPTH || arena.oom_raised {
            return DYN_NIL;
        }
        if *node_budget == 0 {
            arena.raise_arena_oom();
            return DYN_NIL;
        }
        *node_budget -= 1;
        match self {
            Self::Nil => DYN_NIL,
            Self::Bool(b) => {
                if *b {
                    DYN_TRUE
                } else {
                    DYN_FALSE
                }
            }
            Self::Int(i) => arena.alloc_int(*i),
            Self::Float(f) => arena.alloc_float(*f),
            Self::Bytes(b) => {
                if b.len() > MAX_HOST_STRING_BYTES || b.len() > *byte_budget {
                    arena.raise_arena_oom();
                    return DYN_NIL;
                }
                *byte_budget -= b.len();
                arena.alloc_bytes(b)
            }
            Self::UserData(ud) => {
                if arena
                    .userdata
                    .get(ud.id as usize)
                    .is_some_and(|u| u.alive && u.generation == ud.generation)
                {
                    crate::jit::mutator_jit::general::make_tagged(
                        crate::jit::mutator_jit::general::KIND_USERDATA,
                        ud.id,
                    )
                } else {
                    DYN_NIL
                }
            }
            Self::TableRef(r) => {
                arena.host_handles.get(r.handle_id as usize).copied().unwrap_or(DYN_NIL)
            }
            Self::Table { array, map } => {
                Self::table_to_arena_val_bounded(array, map, arena, depth, node_budget, byte_budget)
            }
        }
    }

    fn table_to_arena_val_bounded(
        array: &[Self],
        map: &[(Self, Self)],
        arena: &mut crate::jit::mutator_jit::general::GeneralHostArena,
        depth: usize,
        node_budget: &mut usize,
        byte_budget: &mut usize,
    ) -> u64 {
        use crate::jit::mutator_jit::general::{
            decode_tag, exact_f64_to_i64, JitTableKey, DYN_NIL, KIND_STR,
        };
        let (tid, t_val) = arena.alloc_table();
        if t_val == DYN_NIL {
            return DYN_NIL;
        }
        let mut arr_vals = Vec::with_capacity(array.len().min(*node_budget));
        for elem in array {
            if arena.oom_raised {
                return DYN_NIL;
            }
            arr_vals.push(elem.to_arena_val_bounded(arena, depth + 1, node_budget, byte_budget));
        }
        let mut map_vals = Vec::with_capacity(map.len().min(*node_budget));
        for (k, v) in map {
            if arena.oom_raised {
                return DYN_NIL;
            }
            let vv = v.to_arena_val_bounded(arena, depth + 1, node_budget, byte_budget);
            if vv == DYN_NIL {
                continue;
            }
            let tk = match k {
                Self::Int(i) => JitTableKey::Int(*i),
                Self::Bool(b) => JitTableKey::Bool(*b),
                Self::Float(f) => {
                    if f.is_nan() {
                        continue;
                    }
                    if let Some(i) = exact_f64_to_i64(*f) {
                        JitTableKey::Int(i)
                    } else {
                        JitTableKey::FloatBits(f.to_bits())
                    }
                }
                Self::Bytes(b) => {
                    if b.len() > MAX_HOST_STRING_BYTES || b.len() > *byte_budget {
                        arena.raise_arena_oom();
                        return DYN_NIL;
                    }
                    *byte_budget -= b.len();
                    let sv = arena.alloc_bytes(b);
                    let Some((KIND_STR, sidx)) = decode_tag(sv) else {
                        continue;
                    };
                    JitTableKey::Str(sidx)
                }
                Self::Nil | Self::Table { .. } | Self::UserData(_) | Self::TableRef(_) => continue,
            };
            map_vals.push((tk, vv));
        }
        arena.init_hydrated_table_entries(tid, arr_vals, map_vals);
        t_val
    }
}

/// Compile and evaluate a Lua 5.4 script on a structured [`LuaValue`] argument via Tier B,
/// returning both the resulting [`LuaValue`] and any populated [`JitStateMap`] `tc_state`.
pub fn eval_lua_value_with_arg(
    src: &str,
    arg: &LuaValue,
    max_size: usize,
    seed: u64,
    max_fuel: u32,
    lib_dir: Option<&Path>,
    in_memory_libs: &BTreeMap<String, String>,
) -> Result<(LuaValue, JitStateMap), JitMutatorError> {
    let jit = compile_lua_tier_b_with_libs(src, lib_dir, in_memory_libs)?;
    let mut prng = seed;
    let mut tc_state = JitStateMap::new();
    let (_, val) = jit.eval_structured_value_with_arg(
        arg,
        max_size,
        &mut prng,
        max_fuel,
        &[],
        (None, Some(&mut tc_state)),
    )?;
    Ok((val, tc_state))
}

/// Compile and evaluate a Lua 5.4 script via Tier B, returning both the structured [`LuaValue`]
/// and any per-testcase [`JitStateMap`] populated via `cit.tc_set` / `luafl.tc_set`.
pub fn eval_lua_value(src: &str, input: &[u8]) -> Result<(LuaValue, JitStateMap), JitMutatorError> {
    eval_lua_value_with_libs(
        src,
        input,
        DEFAULT_EVAL_MAX_SIZE,
        1,
        DEFAULT_EVAL_MAX_FUEL,
        None,
        &BTreeMap::new(),
    )
}

/// Compile and evaluate a Lua 5.4 script (with `require(...)` support) via Tier B, returning
/// both the structured [`LuaValue`] and any populated [`JitStateMap`] `tc_state`.
pub fn eval_lua_value_with_libs(
    src: &str,
    input: &[u8],
    max_size: usize,
    seed: u64,
    max_fuel: u32,
    lib_dir: Option<&Path>,
    in_memory_libs: &BTreeMap<String, String>,
) -> Result<(LuaValue, JitStateMap), JitMutatorError> {
    let jit = compile_lua_tier_b_with_libs(src, lib_dir, in_memory_libs)?;
    let mut buf = input.to_vec();
    let mut prng = seed;
    let mut tc_state = JitStateMap::new();
    let (_, val) = jit.eval_structured_value(
        &mut buf,
        max_size,
        &mut prng,
        max_fuel,
        &[],
        (None, Some(&mut tc_state)),
    )?;
    Ok((val, tc_state))
}

/// Phase-by-phase compilation latency breakdown (in nanoseconds) and metadata for a compiled Lua script.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LuaCompileProfile {
    /// Selected compilation tier (`TierAUnboxed` or `TierBGeneral`).
    pub tier: JitTier,
    /// Size in bytes of the emitted x86-64 machine code.
    pub code_len: usize,
    /// True if the compiled mutator may resize the input buffer.
    pub may_resize: bool,
    /// Time spent expanding `require(...)` and lexing/parsing the Lua AST (ns).
    pub parse_ns: u64,
    /// Time spent lowering AST to IR and running middle-end optimization passes (ns).
    pub lower_and_opt_ns: u64,
    /// Time spent in Cranelift SSA/regalloc2 codegen and `MemfdExecAllocator` W^X publication (ns).
    pub codegen_and_wx_ns: u64,
    /// Total end-to-end compilation time (`parse_ns + lower_and_opt_ns + codegen_and_wx_ns`, ns).
    pub total_compile_ns: u64,
}

/// Compile a Lua 5.4 script and return both the [`CompiledJitMutator`] and its [`LuaCompileProfile`].
pub fn compile_lua_profiled(
    src: &str,
) -> Result<(CompiledJitMutator, LuaCompileProfile), JitMutatorError> {
    compile_lua_with_libs_profiled(src, None, &BTreeMap::new(), false)
}

#[cfg(not(target_family = "wasm"))]
#[inline]
fn start_timer() -> std::time::Instant {
    std::time::Instant::now()
}

#[cfg(not(target_family = "wasm"))]
#[inline]
fn elapsed_nanos(t: std::time::Instant) -> u64 {
    t.elapsed().as_nanos() as u64
}

#[cfg(target_family = "wasm")]
#[derive(Clone, Copy)]
struct WasmTimer;

#[cfg(target_family = "wasm")]
#[inline]
fn start_timer() -> WasmTimer {
    WasmTimer
}

#[cfg(target_family = "wasm")]
#[inline]
fn elapsed_nanos(_t: WasmTimer) -> u64 {
    0
}

/// Compile a Lua 5.4 script (with optional `require(...)` libraries and `byte_table_abi` mode)
/// through the sharded singleflight compile cache and return both the [`CompiledJitMutator`]
/// and its phase-by-phase [`LuaCompileProfile`].
pub fn compile_lua_with_libs_profiled(
    src: &str,
    lib_dir: Option<&Path>,
    in_memory_libs: &BTreeMap<String, String>,
    byte_table_abi: bool,
) -> Result<(CompiledJitMutator, LuaCompileProfile), JitMutatorError> {
    let kind =
        if byte_table_abi { MutatorCompileKind::LuaByteTable } else { MutatorCompileKind::LuaAuto };
    if lib_dir.is_none() && in_memory_libs.is_empty() {
        if let Some(hit) = crate::jit::mutator_jit::cache::try_get_l1_cached(kind, src, true) {
            return Ok(hit);
        }
    }
    let t0 = start_timer();
    crate::jit::mutator_jit::lua_module_loader::check_lua_source_size(src)?;
    let expanded_cow = if src.contains("require") {
        std::borrow::Cow::Owned(expand_lua_requires(src, lib_dir, in_memory_libs)?)
    } else {
        std::borrow::Cow::Borrowed(src)
    };
    let expand_ns = elapsed_nanos(t0);
    get_or_compile_cached(kind, &expanded_cow, || {
        compile_expanded_lua_uncached_profiled(&expanded_cow, expand_ns, byte_table_abi)
    })
}

/// Compile a Lua 5.4 script directly via the active backend without consulting or populating the
/// compile cache, returning both the [`CompiledJitMutator`] and its cold [`LuaCompileProfile`].
pub fn compile_lua_with_libs_uncached_profiled(
    src: &str,
    lib_dir: Option<&Path>,
    in_memory_libs: &BTreeMap<String, String>,
    byte_table_abi: bool,
) -> Result<(CompiledJitMutator, LuaCompileProfile), JitMutatorError> {
    let t0 = start_timer();
    crate::jit::mutator_jit::lua_module_loader::check_lua_source_size(src)?;
    let expanded_cow = if src.contains("require") {
        std::borrow::Cow::Owned(expand_lua_requires(src, lib_dir, in_memory_libs)?)
    } else {
        std::borrow::Cow::Borrowed(src)
    };
    let expand_ns = elapsed_nanos(t0);
    compile_expanded_lua_uncached_profiled(&expanded_cow, expand_ns, byte_table_abi)
}

/// Compile a Lua 5.4 script directly without consulting the compile cache.
pub fn compile_lua_uncached(src: &str) -> Result<CompiledJitMutator, JitMutatorError> {
    compile_lua_with_libs_uncached_profiled(src, None, &BTreeMap::new(), false).map(|(c, _)| c)
}

fn compile_expanded_lua_uncached_profiled(
    expanded: &str,
    expand_ns: u64,
    byte_table_abi: bool,
) -> Result<(CompiledJitMutator, LuaCompileProfile), JitMutatorError> {
    with_compile_stack(|| {
        let t_parse = start_timer();
        let (params, mut pre_stmts, mut body) = parse_lua_mutator_chunk_parts(expanded)?;
        let parse_ns = expand_ns + elapsed_nanos(t_parse);

        let t1 = start_timer();
        crate::jit::mutator_jit::general::opt::prune_unreachable_ast_funcs(
            &mut pre_stmts,
            &mut body,
        );
        if !byte_table_abi
            && crate::jit::mutator_jit::lua_lower::ast_requires_tier_b(&pre_stmts, &body).is_none()
            && !preamble_has_mutable_state(&pre_stmts, &body)
        {
            let mut combined_storage = Vec::new();
            let full_body: &[crate::jit::mutator_jit::lua_parser::LuaAstStmt] =
                if pre_stmts.is_empty() {
                    &body
                } else {
                    combined_storage.reserve(pre_stmts.len() + body.len());
                    combined_storage.extend(pre_stmts.iter().cloned());
                    combined_storage.extend(body.iter().cloned());
                    &combined_storage
                };
            if let Ok(ir) = LuaMutatorLowerer::lower_program(&params, full_body) {
                let lower_and_opt_ns = elapsed_nanos(t1);
                let t2 = start_timer();
                if let Ok(compiled) = compile_ir_for_target(ir) {
                    let codegen_and_wx_ns = elapsed_nanos(t2);
                    let prof = LuaCompileProfile {
                        tier: JitTier::TierAUnboxed,
                        code_len: compiled.code_len(),
                        may_resize: compiled.may_resize(),
                        parse_ns,
                        lower_and_opt_ns,
                        codegen_and_wx_ns,
                        total_compile_ns: parse_ns + lower_and_opt_ns + codegen_and_wx_ns,
                    };
                    return Ok((compiled, prof));
                }
            }
        }

        let mut gen_ir = lower_general_lua_program_with_preamble(&params, &pre_stmts, &body)?;
        optimize_general_program(&mut gen_ir);
        let lower_and_opt_ns = elapsed_nanos(t1);
        let t2 = start_timer();
        let compiled = compile_general_for_target(gen_ir)?.with_byte_table_abi(byte_table_abi);
        let codegen_and_wx_ns = elapsed_nanos(t2);
        let prof = LuaCompileProfile {
            tier: JitTier::TierBGeneral,
            code_len: compiled.code_len(),
            may_resize: compiled.may_resize(),
            parse_ns,
            lower_and_opt_ns,
            codegen_and_wx_ns,
            total_compile_ns: parse_ns + lower_and_opt_ns + codegen_and_wx_ns,
        };
        Ok((compiled, prof))
    })
}

/// Compile a Lua 5.4 chunk or mutator (`return function(buf, max_size) ... end`) using the
/// automatic 2-tier pipeline (Tier A first, transparently falling through to Tier B).
#[inline]
pub fn compile_lua(src: &str) -> Result<CompiledJitMutator, JitMutatorError> {
    compile_lua_mutator(src)
}

/// Compile a Lua 5.4 script strictly through Tier A (unboxed scalar/slice IR), failing with
/// [`JitMutatorError::UnsupportedConstruct`] if the script requires Tier-B constructs.
pub fn compile_lua_tier_a_only(src: &str) -> Result<CompiledJitMutator, JitMutatorError> {
    compile_lua_tier_a_with_libs(src, None, &BTreeMap::new())
}

/// Compile a Lua 5.4 script strictly through Tier A after expanding `require(...)` libraries.
pub fn compile_lua_tier_a_with_libs(
    src: &str,
    lib_dir: Option<&Path>,
    in_memory_libs: &BTreeMap<String, String>,
) -> Result<CompiledJitMutator, JitMutatorError> {
    let expanded = expand_lua_requires(src, lib_dir, in_memory_libs)?;
    get_or_compile_simple(MutatorCompileKind::LuaTierAOnly, &expanded, || {
        with_compile_stack(|| {
            let (params, mut pre_stmts, mut body) = parse_lua_mutator_chunk_parts(&expanded)?;
            crate::jit::mutator_jit::general::opt::prune_unreachable_ast_funcs(
                &mut pre_stmts,
                &mut body,
            );
            if preamble_has_mutable_state(&pre_stmts, &body) {
                return Err(JitMutatorError::UnsupportedConstruct(String::from(
                    "mutable module-level preamble upvalues require Tier-B compilation",
                )));
            }
            let mut full_body = Vec::with_capacity(pre_stmts.len() + body.len());
            full_body.extend(pre_stmts);
            full_body.extend(body);
            let ir = LuaMutatorLowerer::lower_program(&params, &full_body)?;
            compile_ir_for_target(ir)
        })
    })
}

/// Compile a Lua 5.4 script strictly through Tier B (general tagged-value multi-function IR +
/// middle-end optimizer), bypassing Tier A even when Tier A would also accept the script.
pub fn compile_lua_tier_b_only(src: &str) -> Result<CompiledJitMutator, JitMutatorError> {
    compile_lua_tier_b_with_libs(src, None, &BTreeMap::new())
}

/// Compile a Lua 5.4 script strictly through Tier B after expanding `require(...)` libraries.
pub fn compile_lua_tier_b_with_libs(
    src: &str,
    lib_dir: Option<&Path>,
    in_memory_libs: &BTreeMap<String, String>,
) -> Result<CompiledJitMutator, JitMutatorError> {
    let expanded = expand_lua_requires(src, lib_dir, in_memory_libs)?;
    get_or_compile_simple(MutatorCompileKind::LuaTierBOnly, &expanded, || {
        with_compile_stack(|| {
            let (params, mut pre_stmts, mut body) = parse_lua_mutator_chunk_parts(&expanded)?;
            crate::jit::mutator_jit::general::opt::prune_unreachable_ast_funcs(
                &mut pre_stmts,
                &mut body,
            );
            let mut gen_ir = lower_general_lua_program_with_preamble(&params, &pre_stmts, &body)?;
            optimize_general_program(&mut gen_ir);
            compile_general_for_target(gen_ir)
        })
    })
}

/// Compile a Lua 5.4 `ByteTable` mutator (`return function(tbl, max_size) ... end`) to native
/// Cranelift x86-64 machine code via Tier B with 1-based byte-table marshaling.
pub fn compile_lua_byte_table(src: &str) -> Result<CompiledJitMutator, JitMutatorError> {
    compile_lua_byte_table_with_libs(src, None, &BTreeMap::new())
}

/// Compile a Lua 5.4 `ByteTable` mutator after expanding `require(...)` libraries.
pub fn compile_lua_byte_table_with_libs(
    src: &str,
    lib_dir: Option<&Path>,
    in_memory_libs: &BTreeMap<String, String>,
) -> Result<CompiledJitMutator, JitMutatorError> {
    let expanded = expand_lua_requires(src, lib_dir, in_memory_libs)?;
    get_or_compile_simple(MutatorCompileKind::LuaByteTable, &expanded, || {
        with_compile_stack(|| {
            let (params, mut pre_stmts, mut body) = parse_lua_mutator_chunk_parts(&expanded)?;
            crate::jit::mutator_jit::general::opt::prune_unreachable_ast_funcs(
                &mut pre_stmts,
                &mut body,
            );
            let mut gen_ir = lower_general_lua_program_with_preamble(&params, &pre_stmts, &body)?;
            optimize_general_program(&mut gen_ir);
            compile_general_for_target(gen_ir).map(|c| c.with_byte_table_abi(true))
        })
    })
}

/// Inspect which tier [`compile_lua`] selects for `src`.
pub fn selected_tier(compiled: &CompiledJitMutator) -> JitTier {
    if compiled.is_general_tier() {
        JitTier::TierBGeneral
    } else {
        JitTier::TierAUnboxed
    }
}

/// Compile and evaluate a standalone Lua 5.4 chunk or `return function(buf, max_size)` script,
/// returning the resulting byte string.
pub fn eval_lua(src: &str) -> Result<Vec<u8>, JitMutatorError> {
    eval_lua_with_input(src, b"", DEFAULT_EVAL_MAX_SIZE, 1, DEFAULT_EVAL_MAX_FUEL)
}

/// Compile and evaluate a Lua 5.4 script on `input` with explicit `max_size`, `seed`, and `max_fuel`.
pub fn eval_lua_with_input(
    src: &str,
    input: &[u8],
    max_size: usize,
    seed: u64,
    max_fuel: u32,
) -> Result<Vec<u8>, JitMutatorError> {
    let jit = compile_lua(src)?;
    let mut buf = input.to_vec();
    let mut prng = seed;
    jit.mutate_vec_in_place(&mut buf, max_size, &mut prng, max_fuel, &[])?;
    Ok(buf)
}

/// Compile a Lua 5.4 script against the custom Rust callbacks in `host`, caching the compiled
/// native code by `host.schema_digest()` and binding the live `host` closures onto the returned
/// [`CompiledJitMutator`].
pub fn compile_lua_with_host(
    source: &str,
    host: &LuaHostRegistry,
) -> Result<CompiledJitMutator, JitMutatorError> {
    compile_lua_with_host_and_libs(source, host, None, &BTreeMap::new())
}

/// Compile a Lua 5.4 script with both `require(...)` libraries and custom `host` callbacks.
pub fn compile_lua_with_host_and_libs(
    source: &str,
    host: &LuaHostRegistry,
    lib_dir: Option<&Path>,
    in_memory_libs: &BTreeMap<String, String>,
) -> Result<CompiledJitMutator, JitMutatorError> {
    let schema_digest = host.schema_digest();
    if lib_dir.is_none() && in_memory_libs.is_empty() {
        if let Some((hit, _)) = try_get_l1_cached_with_schema(
            MutatorCompileKind::LuaWithHost,
            &schema_digest,
            source,
            true,
        ) {
            return Ok(hit.with_host_registry(host.clone()));
        }
    }
    crate::jit::mutator_jit::lua_module_loader::check_lua_source_size(source)?;
    let expanded_cow = if source.contains("require") {
        std::borrow::Cow::Owned(expand_lua_requires(source, lib_dir, in_memory_libs)?)
    } else {
        std::borrow::Cow::Borrowed(source)
    };
    let compiled = get_or_compile_simple_with_schema(
        MutatorCompileKind::LuaWithHost,
        schema_digest,
        &expanded_cow,
        || {
            with_compile_stack(|| {
                let (params, mut pre_stmts, mut body) =
                    parse_lua_mutator_chunk_parts(&expanded_cow)?;
                crate::jit::mutator_jit::general::opt::prune_unreachable_ast_funcs(
                    &mut pre_stmts,
                    &mut body,
                );
                let mut gen_ir = lower_general_lua_program_with_preamble_and_host(
                    &params,
                    &pre_stmts,
                    &body,
                    Some(host.schema()),
                )?;
                optimize_general_program(&mut gen_ir);
                compile_general_for_target(gen_ir)
            })
        },
    )?;
    Ok(compiled.with_host_registry(host.clone()))
}

/// Compile and evaluate a Lua 5.4 script on `input` with sandboxed custom `host` callbacks,
/// returning the resulting byte buffer.
pub fn eval_lua_with_host(
    source: &str,
    input: &[u8],
    host: &LuaHostRegistry,
) -> Result<Vec<u8>, JitMutatorError> {
    let jit = compile_lua_with_host(source, host)?;
    let mut buf = input.to_vec();
    let mut prng = 1_u64;
    jit.mutate_vec_in_place(
        &mut buf,
        DEFAULT_EVAL_MAX_SIZE,
        &mut prng,
        DEFAULT_EVAL_MAX_FUEL,
        &[],
    )?;
    Ok(buf)
}

/// Compile and evaluate a Lua 5.4 script on `input` with sandboxed custom `host` callbacks,
/// returning the structured [`LuaValue`] and per-testcase [`JitStateMap`].
pub fn eval_lua_value_with_host(
    source: &str,
    input: &[u8],
    host: &LuaHostRegistry,
) -> Result<(LuaValue, JitStateMap), JitMutatorError> {
    eval_lua_value_with_host_and_fuel(source, input, DEFAULT_EVAL_MAX_FUEL, host)
}

/// Compile and evaluate a Lua 5.4 script on `input` with explicit `fuel` and sandboxed custom
/// `host` callbacks, returning the structured [`LuaValue`] and per-testcase [`JitStateMap`].
pub fn eval_lua_value_with_host_and_fuel(
    source: &str,
    input: &[u8],
    fuel: u32,
    host: &LuaHostRegistry,
) -> Result<(LuaValue, JitStateMap), JitMutatorError> {
    let jit = compile_lua_with_host(source, host)?;
    let mut buf = input.to_vec();
    let mut prng = 1_u64;
    let mut tc_state = JitStateMap::new();
    let (_, val) = jit.eval_structured_value(
        &mut buf,
        DEFAULT_EVAL_MAX_SIZE,
        &mut prng,
        fuel,
        &[],
        (None, Some(&mut tc_state)),
    )?;
    Ok((val, tc_state))
}

/// Compile `src` through both Tier A and Tier B, execute both on `(input, max_size, seed, max_fuel)`,
/// and verify bit-exact parity of output bytes, [`JitMutationOutcome`], runtime errors, and PRNG state.
pub fn diff_lua_tiers(
    src: &str,
    input: &[u8],
    max_size: usize,
    seed: u64,
    max_fuel: u32,
) -> Result<Vec<u8>, String> {
    let tier_a = compile_lua_tier_a_only(src).map_err(|e| format!("Tier-A compile failed: {e}"))?;
    let tier_b = compile_lua_tier_b_only(src).map_err(|e| format!("Tier-B compile failed: {e}"))?;
    assert!(!tier_a.is_general_tier());
    assert!(tier_b.is_general_tier());

    let mut buf_a = input.to_vec();
    let mut buf_b = input.to_vec();
    let mut seed_a = seed;
    let mut seed_b = seed;

    let res_a = tier_a.mutate_vec_in_place(&mut buf_a, max_size, &mut seed_a, max_fuel, &[]);
    let res_b = tier_b.mutate_vec_in_place(&mut buf_b, max_size, &mut seed_b, max_fuel, &[]);

    match (res_a, res_b) {
        (Ok(out_a), Ok(out_b)) => {
            if out_a != out_b {
                return Err(format!("outcome mismatch: Tier-A={out_a:?} vs Tier-B={out_b:?}"));
            }
            if buf_a != buf_b {
                return Err(format!("buffer mismatch: Tier-A={buf_a:?} vs Tier-B={buf_b:?}"));
            }
            if seed_a != seed_b {
                return Err(format!(
                    "PRNG state mismatch: Tier-A={seed_a:#x} vs Tier-B={seed_b:#x}"
                ));
            }
            Ok(buf_a)
        }
        (Err(_), Err(_)) => Ok(input.to_vec()),
        (a, b) => Err(format!("error parity mismatch: Tier-A={a:?} vs Tier-B={b:?}")),
    }
}

#[cfg(test)]
mod tests;
