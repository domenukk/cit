//! General-purpose Lua 5.4 native Cranelift compiler (`boajit::jit::mutator_jit::general`).
//!
//! Compiles arbitrary Lua 5.4 mutators and generators — including nested/record tables,
//! recursive functions, first-class closures, function-dispatch rule tables, floating-point
//! math, `pcall`, `goto`/`::label::`, varargs (`...`), and `table.*` / `string.*` / `math.*` /
//! `luafl.*` libraries — to reloc-free native x86-64 machine code via Cranelift.
//!
//! ### Value & Memory Architecture
//! 1. **64-Bit IEEE-754 NaN-Boxed `DynVal` (`u64` in Cranelift `types::I64`):**
//!    - **Unboxed `f64` (`v < NAN_TAG_START = 0xFFF9_0000_0000_0000`):** Every IEEE-754 `f64`
//!      (positive/negative finites, `±0.0`, `±Inf`, `+qNaN` `0x7FF8...`, and x86-64/SSE `-qNaN`
//!      `0xFFF8_0000_0000_0000`) is stored directly as its 64-bit IEEE-754 bit pattern with zero
//!      heap allocation (`encode_f64` canonicalizes exotic payload NaNs whose magnitude bits are
//!      `>= 0x7FF9_0000_0000_0000` to `CANON_NAN_BITS = 0x7FF8_0000_0000_0000`).
//!    - **48-bit Inline Signed Integers (`0xFFFA_xxxx_xxxx_xxxx`):** All signed integers in
//!      `INT48_MIN..=INT48_MAX` (`[-2^47, 2^47 - 1]`) live inline with zero heap allocation and
//!      sign-extend via `((v as i64) << 16) >> 16`.
//!    - **Structured Heap / Singleton Tags (`0xFFF9_kkkk_pppp_pppp`):** Carry a 16-bit tag kind
//!      `((v >> 32) & 0xFFFF) as u16` and a 32-bit payload `(v & 0xFFFF_FFFF) as u32`:
//!      - `KIND_NIL (0)`: `DYN_NIL = 0xFFF9_0000_0000_0000`
//!      - `KIND_BOOL (1)`: `DYN_FALSE = 0xFFF9_0001_0000_0000`, `DYN_TRUE = 0xFFF9_0001_0000_0001`
//!      - `KIND_BOXED_INT (2)`: index into `GeneralHostArena::boxed_ints` (64-bit `i64` outside `int48`)
//!      - `KIND_STR (4)`: index into `GeneralHostArena::strings` (`Vec<u8>`)
//!      - `KIND_TABLE (5)`: index into `GeneralHostArena::tables` (`JitTable`)
//!      - `KIND_CLOSURE (6)`: index into `GeneralHostArena::closures` (`JitClosure`)
//!      - `KIND_THREAD (7)`: index into `GeneralHostArena::coroutines` (`JitCoroutine`)
//!      - `KIND_USERDATA (8)`: reserved host userdata handle
//!    - Because `DYN_NIL` and `DYN_FALSE` differ only in bit 32 (`0x0000_0001_0000_0000`),
//!      Lua 5.4 truthiness compiles to 2 branchless instructions:
//!      `(v & !0x0000_0001_0000_0000) != DYN_NIL`.
//! 2. **Per-Call Bump Arena (`GeneralHostArena`):**
//!    - Thread-local arena cleared in $O(1)$ at the start of each mutation, retaining capacity
//!      across mutations with zero GC pauses and bounded by `MAX_ARENA_OBJECTS`.

mod arena_trim;
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub mod codegen;
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
mod codegen_expr;
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
mod codegen_ops;
pub mod coroutines;
#[cfg(feature = "jit")]
mod dense_table_analysis;
pub mod fast_types;
pub mod grammar_codecs;
pub(crate) mod interp;
mod ir;
pub mod lower;
pub mod metatables;
mod num_parse;
pub mod opt;
pub mod opt_sra;
pub(crate) mod rebase;
pub mod runtime;
pub mod runtime_builtins;
pub mod runtime_strings;
#[cfg(feature = "jit")]
mod self_rec_analysis;
pub mod short_str_intern;
mod str_hash_pool;
pub mod stream_codecs;
pub mod table_index;
pub mod utf8_lib;
pub(crate) mod validate;
pub mod vm_meta;
#[cfg(feature = "jit")]
pub mod wasm_codegen;

pub use fast_types::*;
pub use ir::*;
pub use num_parse::{parse_c99_hex_float, parse_lua_float_str, parse_lua_int_str};
pub use vm_meta::*;

/// Exclusive upper bit bound for inline IEEE-754 `f64` values (`v < NAN_TAG_START` is a float).
pub const NAN_TAG_START: u64 = 0xFFF9_0000_0000_0000;
/// Canonical quiet NaN bit pattern emitted when canonicalizing exotic payload NaNs.
pub const CANON_NAN_BITS: u64 = 0x7FF8_0000_0000_0000;
/// High 16-bit mask isolating the NaN-box tag prefix.
pub const TAG_PREFIX_MASK: u64 = 0xFFFF_0000_0000_0000;
/// High 16-bit prefix shared by structured heap and singleton `DynVal` tags.
pub const TAG_PREFIX_VAL: u64 = 0xFFF9_0000_0000_0000;
/// High 16-bit mask identifying an inline 48-bit signed integer.
pub const INT48_PREFIX_MASK: u64 = 0xFFFF_0000_0000_0000;
/// High 16-bit prefix shared by all inline 48-bit signed integers.
pub const INT48_PREFIX_VAL: u64 = 0xFFFA_0000_0000_0000;
/// Low 48-bit payload mask for inline signed integers.
pub const INT48_PAYLOAD_MASK: u64 = 0x0000_FFFF_FFFF_FFFF;
/// Minimum inline 48-bit signed integer (`-2^47`).
pub const INT48_MIN: i64 = -(1i64 << 47);
/// Maximum inline 48-bit signed integer (`2^47 - 1`).
pub const INT48_MAX: i64 = (1i64 << 47) - 1;
/// Reserved tombstone sentinel for open-addressed table maps.
pub const TOMBSTONE_KEY: u64 = 0xFFFB_0000_0000_0000;
/// Bit mask clearing bit 32 so `DYN_NIL` and `DYN_FALSE` map to `DYN_NIL`.
pub const FALSY_CLEAR_BIT32_MASK: i64 = !0x0000_0001_0000_0000_i64;
/// Canonical `nil` value.
pub const DYN_NIL: u64 = 0xFFF9_0000_0000_0000;
/// Canonical `false` value.
pub const DYN_FALSE: u64 = 0xFFF9_0001_0000_0000;
/// Canonical `true` value.
pub const DYN_TRUE: u64 = 0xFFF9_0001_0000_0001;

/// Sub-tag for `nil`.
pub const KIND_NIL: u16 = 0;
/// Sub-tag for `boolean`.
pub const KIND_BOOL: u16 = 1;
/// Sub-tag for boxed 64-bit integer outside `INT48_MIN..=INT48_MAX`.
pub const KIND_BOXED_INT: u16 = 2;
/// Sub-tag for byte string in `arena.strings`.
pub const KIND_STR: u16 = 4;
/// Sub-tag for Lua table in `arena.tables`.
pub const KIND_TABLE: u16 = 5;
/// Sub-tag for Lua function closure in `arena.closures`.
pub const KIND_CLOSURE: u16 = 6;
/// Sub-tag for Lua coroutine thread in `arena.coroutines`.
pub const KIND_THREAD: u16 = 7;
/// Sub-tag reserved for host userdata handles.
pub const KIND_USERDATA: u16 = 8;

/// Sentinel `ctx.error_code` indicating the error message is stored in `arena.dynamic_error`.
pub const DYNAMIC_ERROR_CODE_SENTINEL: u64 = u64::MAX;
/// Maximum arena allocations per mutation call to prevent runaway OOM.
pub const MAX_ARENA_ITEMS: usize = 65_536;
/// Maximum Lua call stack depth before raising stack overflow.
pub const MAX_LUA_CALL_DEPTH: usize = 512;
/// Maximum nested C/builtin/metamethod call depth before raising stack overflow (`LUAI_MAXCCALLS`).
pub const MAX_C_CALL_DEPTH: u32 = 200;
/// Maximum dynamic string `Vec<u8>` slots retained across calls in a [`GeneralHostArena`].
pub const MAX_RETAINED_DYNAMIC_STR_SLOTS: usize = 2_048;
/// Number of hot dynamic string slots retaining [`MAX_RETAINED_STR_SLOT_CAP`] (`64 KiB`); tail slots retain [`MAX_COMPACT_STR_SLOT_CAP`].
pub const MAX_LARGE_DYNAMIC_STR_SLOTS: usize = 16;
/// Maximum byte capacity retained per hot dynamic string slot across calls in a [`GeneralHostArena`].
pub const MAX_RETAINED_STR_SLOT_CAP: usize = 65_536;
/// Compact byte capacity retained per tail dynamic string slot (`16..2048`) across calls.
pub const MAX_COMPACT_STR_SLOT_CAP: usize = 64;
/// Maximum dynamic [`JitTable`] slots retained across calls in a [`GeneralHostArena`].
pub const MAX_RETAINED_DYNAMIC_TABLE_SLOTS: usize = 576;
/// Number of hot dynamic [`JitTable`] slots retaining full array/map capacities; tail tables retain compact caps.
pub const MAX_LARGE_DYNAMIC_TABLE_SLOTS: usize = 16;
/// Maximum sequence capacity retained per hot dynamic [`JitTable`] across calls.
pub const MAX_RETAINED_TABLE_ARRAY_CAP: usize = 16_384;
/// Compact sequence capacity retained per tail dynamic [`JitTable`] (`32..2560`).
pub const MAX_COMPACT_TABLE_ARRAY_CAP: usize = 32;
/// Maximum hash/map capacity retained per hot dynamic [`JitTable`] across calls.
pub const MAX_RETAINED_TABLE_MAP_CAP: usize = 512;
/// Compact hash/map capacity retained per tail dynamic [`JitTable`] (`32..2560`).
pub const MAX_COMPACT_TABLE_MAP_CAP: usize = 16;
/// Maximum byte capacity retained for `GeneralHostArena::fmt_scratch` across calls.
pub const MAX_RETAINED_FMT_SCRATCH_CAP: usize = 16_384;

/// Comparable key in a [`JitTable`]'s map part (`Copy`, zero heap allocation).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JitTableKey {
    Int(i64),
    Str(u32),
    Bool(bool),
    FloatBits(u64),
    Table(u32),
    Closure(u32),
    Thread(u32),
    UserData(u32),
}

/// Lua 5.4 table with a 1-based sequence part (`array`), an ordered 16B hash/record part (`map`),
/// and an optional metatable (`metatable`).
#[derive(Debug, Clone)]
pub struct JitTable {
    /// 1-based sequence elements (`index 1` at `array[0]`; `DYN_NIL` marks holes).
    pub array: Vec<u64>,
    /// Non-array keys as compact 16-byte canonical `DynVal` `(key, val)` entries in insertion order.
    pub map: Vec<JitMapEntry>,
    /// Open-addressed hash index into `self.map` when `self.map.len() > SMALL_MAP_LINEAR_MAX`.
    pub map_index: Vec<u32>,
    /// True if any element in `self.array[array_dense_len..]` may be non-`DYN_NIL`.
    pub has_sparse_tail: bool,
    /// Highest 1-based array index ever assigned non-nil (for `next(t, k)` validity across deletions).
    pub array_high_water: u32,
    /// Bitmask of `TBL_FLAG_*` state bits mirrored in `GeneralHostArena::table_headers`.
    pub flags: u32,
    /// Optional metatable index in `GeneralHostArena::tables`.
    pub metatable: Option<u32>,
    /// Cached `__index` metamethod when this table is used as a metatable (`DYN_NIL` if unset).
    pub mm_index: u64,
    /// Cached `__add` (0), `__sub` (1), `__mul` (2), `__div` (3), `__idiv` (4), `__mod` (5), `__pow` (6).
    pub mm_arith: [u64; 7],
    /// True if `__metatable` is non-nil in `self.map`.
    pub has_protected_mt: bool,
    /// True if `self.map` contains any string key outside `0..dedup_const_str_count`.
    pub has_dyn_str_key: bool,
    /// True if `self.map` contains any `JitTableKey::Int` entry.
    pub has_int_map_keys: bool,
    /// Number of deleted soft/hard tombstone slots currently sitting in `self.map`.
    pub tombstones: u32,
    /// Monotonic structural map version bumped on key insertion, deletion, resurrection, or compaction.
    pub map_version: u32,
}

impl Default for JitTable {
    fn default() -> Self {
        Self {
            array: Vec::new(),
            map: Vec::new(),
            map_index: Vec::new(),
            has_sparse_tail: false,
            array_high_water: 0,
            flags: TBL_FLAG_DENSE_BORDER,
            metatable: None,
            mm_index: DYN_NIL,
            mm_arith: [DYN_NIL; 7],
            has_protected_mt: false,
            has_dyn_str_key: false,
            has_int_map_keys: false,
            tombstones: 0,
            map_version: 0,
        }
    }
}

/// First-class Lua function closure capturing compact `(upval_id, cell_id)` pairs.
#[derive(Debug, Clone)]
pub struct JitClosure {
    /// Index into `GeneralIrProgram::funcs` / `sub_func_offsets`.
    pub proto_id: u32,
    /// Compact `(upval_id, cell_id)` snapshot of only the dynamic upvalues captured by `proto_id`.
    pub upvals: Vec<(u32, u32)>,
}

/// Active `for ... in` or first-class (`string.gmatch`, `pairs`) iterator state.
#[derive(Debug, Clone)]
pub enum JitIterState {
    Free,
    Table { table_id: u32, is_ipairs: bool, array_idx: usize, map_idx: usize, auto_free: bool },
    Gmatch { str_id: u32, pat_id: u32, next_pos_1based: usize, last_match_end: Option<usize> },
    CustomPairs { iter_fn: u64, state: u64, ctrl_var: u64, auto_free: bool },
}

/// Compile-time constant element inside a [`StaticTableTemplate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StaticConstVal {
    Nil,
    Bool(bool),
    Int(i64),
    FloatBits(u64),
    Str(u32),
    Table(u32),
}

/// Pre-lowered static table template instantiated in one FFI call without per-element Cranelift codegen.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct StaticTableTemplate {
    pub array: Vec<StaticConstVal>,
    pub map: Vec<(StaticConstVal, StaticConstVal)>,
}

/// Thread-local bump arena reset in $O(1)$ before each Tier-B mutation execution.
#[derive(Debug, Default)]
pub struct GeneralHostArena {
    /// Interned + dynamic byte strings (`index 0` is always `b""`; `0..const_str_count` are constants).
    pub strings: Vec<Vec<u8>>,
    /// Parallel 16B `(ptr, len)` descriptors for inline Cranelift `#s`, `string.byte`, and `u16`/`u32`.
    pub str_descs: Vec<JitStrDesc>,
    /// Number of active strings in `self.strings` (`const_str_count..strings_len` are dynamic).
    pub strings_len: usize,
    /// Last `self.strings.len()` observed after capacity trimming (detects direct test pushes).
    pub trimmed_strs_len: usize,
    /// Number of seeded compile-time constant strings at the prefix of `self.strings`.
    pub const_str_count: usize,
    /// Number of deduplicated compile-time constant strings (`0..constants.len()`).
    pub dedup_const_str_count: usize,
    /// Precomputed 64-bit hashes for `self.strings[..const_str_count]` enabling $O(1)$ field lookups.
    pub const_str_hashes: Vec<u64>,
    /// Open-addressed hash index mapping `hash_str_bytes(bytes)` to `0..const_str_count` slots.
    pub const_str_lookup: Vec<u32>,
    /// Pre-interned 1-byte `KIND_STR` values (`0x00..=0xFF`; `0` = not yet interned).
    pub single_byte_vals: Vec<u64>,
    /// 256-bit mask of single-byte strings allocated dynamically mid-call to promote at next reset.
    pub pending_const_bytes_mask: [u64; 4],
    /// Memoized non-zero 64-bit hashes for dynamic strings (`const_str_count..strings_len`; `0` = uncomputed).
    pub dyn_str_hashes: Vec<u64>,
    /// High-water mark of non-zero entries in `self.dyn_str_hashes` during the current call.
    pub dyn_str_hashes_dirty_end: usize,
    /// Open-addressed intern table mapping `hash_str_bytes(b)` to dynamic short-string slots (`<= 40 B`).
    pub short_str_intern: Vec<u32>,
    /// Number of occupied slots in `self.short_str_intern`.
    pub short_str_intern_len: usize,
    /// Reclaimed unpinned string slots below a pinned constant string available for reuse.
    pub free_str_slots: Vec<u32>,
    /// Incremental 64-bit word bitset mirroring `free_str_slots` for zero-alloc hash sync.
    pub free_str_bitset: Vec<u64>,
    /// Set whenever `free_str_slots` changes so `sync_const_str_hashes` only scans when dirty.
    pub free_str_dirty: bool,
    /// Monotonic epoch bumped on GC compaction, arena reset, or string-slot relocation so
    /// `VmRuntimeState` can keep `map_slot_hints` and `last_table_tag` warm across fast calls.
    pub desc_epoch: u64,
    /// Unique monotonic ID of the `CompiledJitMutator` whose `constants` and `sub_func_offsets` are cached.
    pub seeded_mutator_id: u64,
    /// Monotonic arena-access tick used for LRU slot replacement across hot-swaps.
    pub last_used_tick: u64,
    /// Scratch byte buffer for formatting operations.
    pub fmt_scratch: Vec<u8>,
    /// Sink buffer returned by `alloc_empty_str_slot` on OOM so live string slots are never overwritten.
    pub oom_str_sink: Vec<u8>,
    /// True once an arena capacity cap (`MAX_ARENA_ITEMS`) was exceeded during the current call.
    pub oom_raised: bool,
    /// Boxed `i64` values outside `INT48_MIN..=INT48_MAX`.
    pub boxed_ints: Vec<i64>,
    /// Three cached `boxed_ints` indices for `call_ref_i64_3` register arguments (cleared on GC/reset).
    pub boxed_int_arg_slots: [u32; 3],
    /// Round-robin cursor into `boxed_int_arg_slots`.
    pub boxed_int_arg_cursor: u8,
    /// Number of seeded read-only preamble boxed ints at the prefix of `self.boxed_ints`.
    pub const_boxed_ints_count: usize,
    /// Allocated Lua tables (capacity retained across mutations; `0..tables_len` are active).
    pub tables: Vec<JitTable>,
    /// Parallel 32B inline-IC headers for active tables (`0..tables_len`).
    pub table_headers: Vec<JitTableFast>,
    /// Number of active tables in `self.tables`.
    pub tables_len: usize,
    /// Last `self.tables.len()` observed after capacity trimming.
    pub trimmed_tables_len: usize,
    /// Number of seeded read-only preamble tables at the prefix of `self.tables`.
    pub const_tables_count: usize,
    /// Allocated Lua closures.
    pub closures: Vec<JitClosure>,
    /// Number of seeded read-only preamble closures at the prefix of `self.closures`.
    pub const_closures_count: usize,
    /// Shared mutable upvalue cells.
    pub upvalues: Vec<u64>,
    /// Number of mutable persistent preamble upvalues (`[0..num_persistent_upvalues)`).
    pub num_persistent_upvalues: usize,
    /// Cached post-preamble upvalues (holding immutable template IDs in `[0..num_persistent_upvalues)`
    /// plus any extra closure cells allocated by preamble IIFEs).
    pub seeded_upvalues: Vec<u64>,
    /// Compile-time `num_upvalues` for which `seeded_upvalues` was captured (`None` when unseeded).
    pub seeded_num_upvalues: Option<u32>,
    /// Cached read-only preamble `_G` / `_ENV` table ID populated during one-time init.
    pub const_global_env_table_id: Option<u32>,
    /// Pristine initial values of `[0..num_persistent_upvalues)` captured on first preamble init.
    pub pristine_persistent_upvalues: Vec<super::state_store::JitPersistentVal>,
    /// Original hydrated `DynVal` tags placed into `upvalues[..num_persistent_upvalues]` on entry.
    pub hydrated_upval_tags: Vec<u64>,
    /// Remap from compile-time `upval_id` to runtime cell index in `self.upvalues`.
    pub upval_remap: Vec<u32>,
    /// Undo log `(upval_id, previous_cell)` for zero-allocation call-frame upvalue restoration.
    pub upval_trail: Vec<(u32, u32)>,
    /// Active count of stack-unwound captured closure calls (`fast_call.rs`) binding dynamic upvalues.
    pub fast_bound_upval_depth: u32,
    /// Argument passing stack for multi-arg / recursive Lua calls.
    pub call_args: Vec<u64>,
    /// Vararg slices `(start, len)` into `call_args` for active vararg frames.
    pub vararg_stack: Vec<(usize, usize)>,
    /// Secondary return values (`ret_1, ret_2, ...`) from the most recent multi-return call.
    pub multi_rets: Vec<u64>,
    /// Active generic-`for` iterator states.
    pub iters: Vec<JitIterState>,
    /// Recycled loop-owned iterator slots available for O(1) reuse.
    pub free_iter_slots: Vec<u32>,
    /// Per-arena object cap (`0` => `MAX_ARENA_ITEMS`).
    pub max_items: usize,
    /// Per-arena string byte cap (`0` => `MAX_DYN_STR_BYTES`).
    pub max_string_bytes: usize,
    /// Cumulative byte cap across allocated arena strings and tables (`0` => disabled).
    pub max_total_bytes: usize,
    /// Cumulative bytes charged across allocated arena strings and tables since last reset.
    pub total_allocated_bytes: usize,
    /// True when strict untrusted-script sandbox mode is active (strips `debug`/`os`/`package`/
    /// `require`/`collectgarbage`/`io`/`string.dump` and rejects binary-chunk `load`).
    pub strict_sandbox: bool,
    /// True when executing inside a general-purpose `Lua` VM / `LuaFunction` (not a LuAFL mutator sandbox).
    pub is_vm_mode: bool,
    /// Bitmask of `_G` / stdlib namespaces mutated at runtime (`ENV_DIRTY_*`).
    pub env_dirty_mask: u32,
    /// Slow-call bitmask accumulated by dynamically loaded chunks (`load()` / `require()`).
    pub dynamic_slow_call_mask: u64,
    /// Pending proper tail-call target and arguments for the dispatcher trampoline.
    pub tail_call: TailCallState,
    /// Per-VM runtime `package.*` tables, in-memory/filesystem modules, and dynamic-chunk roots.
    pub vm_modules: Option<Box<runtime_builtins::VmModuleRuntime>>,
    /// Current Lua call recursion depth (mirrored from `ctx.call_depth`).
    pub call_depth: usize,
    /// Active C/builtin/metamethod call nesting depth (`MAX_C_CALL_DEPTH`).
    pub c_call_depth: u32,
    /// Dynamic error message raised via `error(...)` or runtime type errors.
    pub dynamic_error: String,
    /// Exact non-coerced `DynVal` thrown by `error(obj)` / `assert(false, obj)` for `pcall`/`xpcall`.
    pub dynamic_error_val: Option<u64>,
    /// Base executable address of the published `CompiledJitMutator`.
    pub code_base: usize,
    /// Bitmask of `proto_id < 64` sub-functions that declare `is_vararg == true`.
    pub vararg_func_mask: u64,
    /// Exact per-sub-function `is_vararg` flags (used when `proto_id >= 64`).
    pub vararg_subfuncs: Vec<bool>,
    /// Exact per-sub-function slow-call flags (mirroring `slow_call_func_mask` for `proto_id >= 64`).
    pub slow_call_subfuncs: Vec<bool>,
    /// Minimal dynamic upvalue IDs captured by each global `proto_id` (empty => zero `CLOSURE_INST_BIT`).
    pub proto_captured_upvals: Vec<Vec<u32>>,
    /// Direct W^X RX entry addresses of compiled sub-functions (`0` if empty/unused).
    pub sub_func_ptrs: Vec<usize>,
    /// Cached static table templates for the currently seeded mutator.
    pub static_tables: Vec<StaticTableTemplate>,
    /// True if the input buffer was passed as a 1-based byte table (`LuaAbiMode::ByteTable`).
    pub buf_table_id: Option<u32>,
    /// Cached `KIND_STR` index for `host.buf` when unmodified or pending exit writeback.
    pub current_buf_str_id: Option<u32>,
    /// True when `current_buf_str_id` holds a newly assigned `buf` string not yet flushed to `host.buf`.
    pub buf_str_pending_sync: bool,
    /// True when `current_buf_str_id`'s `str_descs` entry points directly into `host.buf` (`unaliased_buf`).
    pub direct_host_buf_view: bool,
    /// True when `last_return_val` was written straight into `host.buf` without an arena string copy.
    pub last_return_is_host_buf: bool,
    /// Per-key hydrated `(key, val, explicitly_set)` cache for `luafl.meta_*` during the current call.
    pub meta_kv_cache: Vec<(Vec<u8>, u64, bool)>,
    /// Per-key hydrated `(key, val, explicitly_set)` cache for `luafl.tc_*` during the current call.
    pub tc_kv_cache: Vec<(Vec<u8>, u64, bool)>,
    /// True if `luafl.meta_set` or `luafl.meta_inc` was called during the current call.
    pub meta_dirty: bool,
    /// True if `luafl.tc_set` or `luafl.tc_inc` was called during the current call.
    pub tc_dirty: bool,
    /// True if a `KIND_TABLE` was hydrated from or stored into `meta_kv_cache`.
    pub meta_has_live_table: bool,
    /// True if a `KIND_TABLE` was hydrated from or stored into `tc_kv_cache`.
    pub tc_has_live_table: bool,
    /// True if module-level preamble upvalues were hydrated from `cross_call_state` on entry.
    pub preamble_hydrated: bool,
    /// Pooled stackful coroutines (`0..coroutines_len` are active).
    pub coroutines: Vec<coroutines::JitCoroutine>,
    /// Number of active coroutines in `self.coroutines`.
    pub coroutines_len: usize,
    /// Free-list of GC-swept unreachable dead coroutine indices inside `0..coroutines_len`.
    pub free_coro_slots: Vec<u32>,
    /// Currently executing coroutine ID (`None` when on the main thread).
    pub running_coro: Option<u32>,
    /// Lazily allocated `_G` / `_ENV` global table ID for the current execution.
    pub global_env_table_id: Option<u32>,
    /// Lazily allocated read-only host module namespace table IDs indexed by `mod_id`.
    pub host_module_tables: Vec<Option<u32>>,
    /// Lazily allocated read-only stdlib namespace table IDs (`string`, `table`, `math`, `utf8`, `bit32`, `coroutine`).
    pub stdlib_tables: [Option<u32>; STDLIB_NAMESPACE_COUNT],
    /// Lazily allocated read-only string metatable `{ __index = string }` returned by `getmetatable(<str>)`.
    pub string_metatable_id: Option<u32>,
    /// Raw tagged `DynVal` returned by the most recent main Tier-B chunk execution.
    pub last_return_val: u64,
    /// Optional structured `DynVal` input argument passed directly as `arg0` via `eval_structured_value_with_arg`.
    pub custom_input_val: Option<u64>,
    /// Pooled growable `BitWriter`, `BitReader`, and `ByteWriter` buffers for the current call.
    pub streams: stream_codecs::StreamArenaState,
    /// Pooled token/identifier/grammar expansion scratch and interned `cit.lex` field/kind IDs.
    pub grammar_scratch: grammar_codecs::GrammarArenaScratch,
    /// Portable interpreted sub-function IR bodies indexed by `fn_ptr & !INTERP_SUBFUNC_BIT`
    /// when running in Tier-0 interpreter fallback mode.
    pub interp_sub_funcs: Vec<std::sync::Arc<GeneralFuncIr>>,
    /// Global `proto_id` owning each slot in `interp_sub_funcs` (for lazy Tier-0 -> JIT promotion).
    pub interp_proto_ids: Vec<u32>,
    /// Per-interpreted-subfunc invocation counter used by adaptive JIT promotion.
    pub interp_call_counts: Vec<u32>,
    /// Call-count threshold promoting Tier-0 interpreted functions to native Cranelift JIT (`0` = eager).
    pub jit_threshold: u32,
    /// Global `proto_id`s whose `interp_call_counts` reached `jit_threshold` and await promotion.
    pub hot_interp_protos: Vec<u32>,
    /// Full Rust host userdata objects indexed by `KIND_USERDATA` payload (`uid`).
    pub userdata: Vec<JitUserData>,
    /// Recycled `userdata` slot indices available for reuse after GC sweep.
    pub free_userdata_slots: Vec<u32>,
    /// Pinned host handles (`LuaTableRef`, `LuaFunctionRef`) rooted and remapped across GC compaction.
    pub host_handles: Vec<u64>,
    /// Objects (`KIND_TABLE` or `KIND_USERDATA`) marked finalizable in registration order (`__gc`).
    pub finalizable_objs: Vec<u64>,
    /// Per-thread LIFO stack of open `<close>` variables awaiting close or error unwind.
    pub tbc_stack: Vec<TbcEntry>,
    /// Saved multi-return value frames preserved across `<close>` metamethods on `return`.
    pub saved_ret_frames: Vec<SavedRetFrame>,
    /// Per-type metatables for non-table/non-string primitives (`nil`, `bool`, `number`, `fn`, `thread`).
    pub type_metatables: [Option<u32>; TYPE_METATABLE_SLOTS],
    /// GC running/mode/pacing state and `warn` enable flag.
    pub gc_state: VmGcState,
    /// Pre-allocated inline call-frame trace stack (`(line << 32) | frame_tag`) indexed by `call_depth`.
    pub frame_trace: Vec<u64>,
    /// Pre-allocated inline call-site diagnostic hint parallel to `frame_trace` (written by JIT fast calls).
    pub frame_call_diag: Vec<u32>,
    /// Per-frame call-site metadata parallel to `frame_trace` (callee closure, namewhat, tail-call flag).
    pub frame_meta: Vec<vm_meta::FrameCallMeta>,
    /// Per-prototype source/line debug metadata indexed by global `proto_id`.
    pub proto_debug_info: Vec<ProtoDebugInfo>,
    /// Active top-level interpreted chunk debug metadata (referenced by `FRAME_TAG_MAIN_CHUNK`).
    pub active_chunk_debug: Option<ProtoDebugInfo>,
    /// Captured call-frame trace at the most recent uncaught/caught runtime error (for `xpcall`).
    pub error_call_frames: Vec<ResolvedFrame>,
    /// Lazily allocated registry table returned by `debug.getregistry()` (holds weak `_HOOKKEY`).
    pub debug_registry_id: Option<u32>,
    /// Active opt-in sandboxed `io.*` / `loadfile` / scoped-`os` state (`None` when `Sandboxed`).
    pub io_state: Option<runtime_builtins::io_lib::VmIoState>,
    /// Per-prototype constant string IDs owned by dynamically `load()`ed chunks, reclaimed with the proto.
    pub dynamic_proto_const_sids: Vec<std::sync::Arc<[u32]>>,
    /// Mirror of `Lua::host_mod_tables` table IDs so mid-execution GC keeps registered host modules live.
    pub vm_host_mod_tids: Vec<u32>,
    /// Dedicated GC root stack for active WebAssembly JIT frames (indexed via `ctx.wasm_roots_ptr`).
    pub wasm_frame_roots: Vec<u64>,
}

impl GeneralHostArena {
    fn clear_seeded_preamble(&mut self) {
        self.const_tables_count = 0;
        self.const_closures_count = 0;
        self.const_boxed_ints_count = 0;
        self.seeded_upvalues.clear();
        self.seeded_num_upvalues = None;
        self.const_global_env_table_id = None;
        self.host_module_tables.clear();
        self.stdlib_tables = [None; STDLIB_NAMESPACE_COUNT];
        self.string_metatable_id = None;
        self.pristine_persistent_upvalues.clear();
    }

    fn seed_mutator_constants(
        &mut self,
        mutator_id: u64,
        constants: &[Vec<u8>],
        sub_func_ptrs: &[usize],
    ) {
        let need_strs = constants.len();
        if self.strings.len() < need_strs {
            self.strings.resize_with(need_strs, Vec::new);
        }
        if self.str_descs.len() < need_strs {
            self.str_descs.resize(need_strs, JitStrDesc::default());
        }
        for (idx, src) in constants.iter().enumerate().take(need_strs) {
            let dst = &mut self.strings[idx];
            dst.clear();
            dst.extend_from_slice(src);
            self.str_descs[idx] = JitStrDesc { ptr: dst.as_ptr(), len: dst.len() };
        }
        self.seeded_mutator_id = mutator_id;
        self.const_str_count = need_strs;
        self.dedup_const_str_count = need_strs;
        self.const_str_hashes.clear();
        self.const_str_lookup.clear();
        self.single_byte_vals.fill(0);
        self.pending_const_bytes_mask = [0; 4];
        self.sync_const_str_hashes();
        self.dyn_str_hashes.clear();
        self.dyn_str_hashes_dirty_end = 0;
        self.clear_short_str_intern();
        self.clear_free_str_slots();
        self.num_persistent_upvalues = 0;
        self.bump_desc_epoch();
        self.boxed_int_arg_slots = [u32::MAX; 3];
        self.clear_seeded_preamble();
        self.grammar_scratch.invalidate_interns();
        self.sub_func_ptrs.clear();
        self.sub_func_ptrs.extend_from_slice(sub_func_ptrs);
        self.vararg_subfuncs.clear();
        self.slow_call_subfuncs.clear();
        self.proto_captured_upvals.clear();
        self.interp_sub_funcs.clear();
        self.interp_proto_ids.clear();
        self.interp_call_counts.clear();
        self.hot_interp_protos.clear();
    }

    /// Reset the arena in $O(1)$ amortized time, bounding only touched dynamic `Vec` capacities.
    pub fn reset_with_constants(
        &mut self,
        mutator_id: u64,
        constants: &[Vec<u8>],
        num_upvalues: u32,
        code_base: usize,
        sub_func_ptrs: &[usize],
    ) {
        let prev_strs_len = self.strings_len;
        let prev_tables_len = self.tables_len;
        let prev_coros_len = self.coroutines_len;
        static ARENA_LRU_CLOCK: core::sync::atomic::AtomicU64 =
            core::sync::atomic::AtomicU64::new(1);
        self.last_used_tick = ARENA_LRU_CLOCK.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        let mutator_swapped = self.seeded_mutator_id != mutator_id
            || self.strings.first().is_none_or(|s| !s.is_empty());
        if mutator_swapped {
            self.seed_mutator_constants(mutator_id, constants, sub_func_ptrs);
        } else if self
            .const_global_env_table_id
            .is_some_and(|gid| self.is_hydrated_table_dirty(make_tagged(KIND_TABLE, gid)))
            || self.tables[..self.const_tables_count.min(self.tables_len)]
                .iter()
                .any(|t| (t.flags & TBL_FLAG_DIRTY) != 0)
        {
            self.const_str_count = self.dedup_const_str_count;
            self.const_str_hashes.truncate(self.const_str_count);
            self.const_str_lookup.clear();
            self.single_byte_vals.fill(0);
            self.pending_const_bytes_mask = [0; 4];
            self.sync_const_str_hashes();
            self.clear_seeded_preamble();
            self.grammar_scratch.invalidate_interns();
        }
        table_index::trim_arena_dynamic_capacities(
            self,
            prev_strs_len,
            prev_tables_len,
            mutator_swapped,
        );
        if self.dyn_str_hashes_dirty_end > 0 {
            let n = self.dyn_str_hashes_dirty_end.min(self.dyn_str_hashes.len());
            self.dyn_str_hashes[..n].fill(0);
            self.dyn_str_hashes_dirty_end = 0;
        }
        self.clear_short_str_intern();
        self.clear_free_str_slots();
        self.strings_len = self.const_str_count;
        self.bump_desc_epoch();
        self.promote_pending_single_byte_consts();
        self.boxed_ints.truncate(self.const_boxed_ints_count);
        self.boxed_int_arg_slots = [u32::MAX; 3];
        self.boxed_int_arg_cursor = 0;
        self.tables_len = self.const_tables_count;
        self.closures.truncate(self.const_closures_count);
        self.hydrated_upval_tags.clear();
        self.upvalues.clear();
        let need_uv = num_upvalues as usize;
        let has_seeded_preamble =
            self.seeded_num_upvalues == Some(num_upvalues) && self.seeded_upvalues.len() >= need_uv;
        if has_seeded_preamble {
            self.upvalues.extend_from_slice(&self.seeded_upvalues);
        } else {
            self.upvalues.resize(need_uv, DYN_NIL);
        }
        if !mutator_swapped && prev_coros_len == 0 && self.upval_remap.len() == need_uv {
            if !self.upval_trail.is_empty() {
                metatables::unwind_upval_trail(self, 0);
            }
        } else {
            self.upval_remap.clear();
            self.upval_remap.extend(0..num_upvalues);
            self.upval_trail.clear();
        }
        self.reset_ephemeral_call_fields(code_base, has_seeded_preamble);
    }

    fn reset_ephemeral_call_fields(&mut self, code_base: usize, has_seeded_preamble: bool) {
        self.call_args.clear();
        self.vararg_stack.clear();
        self.multi_rets.clear();
        self.iters.clear();
        self.free_iter_slots.clear();
        self.reset_vm_meta_state();
        self.env_dirty_mask = 0;
        self.dynamic_slow_call_mask = 0;
        self.tail_call = TailCallState::default();
        self.call_depth = 0;
        self.c_call_depth = 0;
        self.oom_raised = false;
        self.total_allocated_bytes = 0;
        self.oom_str_sink.clear();
        self.dynamic_error.clear();
        self.dynamic_error_val = None;
        self.code_base = code_base;
        self.buf_table_id = None;
        self.current_buf_str_id = None;
        self.buf_str_pending_sync = false;
        self.direct_host_buf_view = false;
        self.last_return_is_host_buf = false;
        self.meta_kv_cache.clear();
        self.tc_kv_cache.clear();
        self.meta_dirty = false;
        self.tc_dirty = false;
        self.meta_has_live_table = false;
        self.tc_has_live_table = false;
        self.preamble_hydrated = has_seeded_preamble;
        self.coroutines_len = 0;
        self.free_coro_slots.clear();
        self.running_coro = None;
        self.global_env_table_id =
            if has_seeded_preamble { self.const_global_env_table_id } else { None };
        self.evict_dynamic_namespace_tables();
        self.last_return_val = DYN_NIL;
        self.custom_input_val = None;
        self.grammar_scratch.bump_call_epoch();
        self.streams.reset();
    }

    fn reset_vm_meta_state(&mut self) {
        self.tbc_stack.clear();
        self.saved_ret_frames.clear();
        self.error_call_frames.clear();
        self.finalizable_objs.clear();
        self.userdata.clear();
        self.free_userdata_slots.clear();
        self.host_handles.clear();
        self.type_metatables = [None; TYPE_METATABLE_SLOTS];
        self.gc_state = VmGcState::default();
        self.dynamic_proto_const_sids.clear();
        self.vm_host_mod_tids.clear();
        self.wasm_frame_roots.clear();
    }

    #[inline]
    fn evict_dynamic_namespace_tables(&mut self) {
        let keep_tbl_limit = self.const_tables_count;
        for slot in &mut self.host_module_tables {
            if slot.is_some_and(|tid| (tid as usize) >= keep_tbl_limit) {
                *slot = None;
            }
        }
        for slot in &mut self.stdlib_tables {
            if slot.is_some_and(|tid| (tid as usize) >= keep_tbl_limit) {
                *slot = None;
            }
        }
        if self.string_metatable_id.is_some_and(|tid| (tid as usize) >= keep_tbl_limit) {
            self.string_metatable_id = None;
        }
    }

    /// Materialize any deferred `buf = <str>` assignment from `current_buf_str_id` into `host.buf`.
    #[inline]
    pub(crate) fn flush_pending_buf_to_host(
        &mut self,
        ctx: &mut super::JitMutatorContext,
        host: &mut super::HostBufferContext<'_>,
    ) {
        ctx.flush_active_builder(self);
        if !self.buf_str_pending_sync {
            return;
        }
        self.buf_str_pending_sync = false;
        let Some(sid) = self.current_buf_str_id else {
            return;
        };
        let Some(src) = self.strings.get(sid as usize) else {
            return;
        };
        let take = src.len().min(ctx.max_size);
        if host.buf.as_slice() != &src[..take] {
            host.buf.clear();
            host.buf.extend_from_slice(&src[..take]);
        }
        if take != src.len() {
            self.current_buf_str_id = None;
        }
        ctx.buf_len = host.buf.len();
        ctx.buf_ptr = host.buf.as_mut_ptr();
    }

    /// Allocate (or reuse one of the 3 cached arg slots for) an `i64` argument to `call_ref_i64_*`.
    /// Sound even when the callee escapes the value because entries in `boxed_ints` are immutable.
    #[inline]
    pub fn alloc_int_arg(&mut self, v: i64) -> u64 {
        if fits_inline_int(v) {
            return encode_inline_int(v);
        }
        for &slot_idx in &self.boxed_int_arg_slots {
            if slot_idx != u32::MAX && self.boxed_ints.get(slot_idx as usize) == Some(&v) {
                return make_tagged(KIND_BOXED_INT, slot_idx);
            }
        }
        let tagged = self.alloc_int(v);
        if let Some((KIND_BOXED_INT, idx)) = decode_tag(tagged) {
            let slot = usize::from(self.boxed_int_arg_cursor % 3);
            self.boxed_int_arg_slots[slot] = idx;
            self.boxed_int_arg_cursor = ((slot + 1) % 3) as u8;
        }
        tagged
    }

    #[inline]
    pub fn alloc_int(&mut self, v: i64) -> u64 {
        const BOXED_INT_SCRATCH_DEDUP_SLOTS: usize = 3;
        if fits_inline_int(v) {
            return encode_inline_int(v);
        }
        let tail_start = self.boxed_ints.len().saturating_sub(BOXED_INT_SCRATCH_DEDUP_SLOTS);
        if let Some(rel) = self.boxed_ints[tail_start..].iter().position(|&x| x == v) {
            return make_tagged(KIND_BOXED_INT, (tail_start + rel) as u32);
        }
        if self.boxed_ints.len() >= self.max_arena_items() {
            self.raise_arena_oom();
            return encode_inline_int(0);
        }
        let idx = self.boxed_ints.len() as u32;
        self.boxed_ints.push(v);
        make_tagged(KIND_BOXED_INT, idx)
    }

    #[inline]
    pub fn alloc_float(&mut self, f: f64) -> u64 {
        encode_f64(f)
    }

    #[inline]
    pub fn alloc_empty_str_slot(&mut self) -> (u32, &mut Vec<u8>) {
        if self.oom_raised {
            self.oom_str_sink.clear();
            return (0, &mut self.oom_str_sink);
        }
        let idx = self.strings_len;
        if idx >= self.max_arena_items() {
            self.raise_arena_oom();
            self.oom_str_sink.clear();
            return (0, &mut self.oom_str_sink);
        }
        self.strings_len = idx + 1;
        if idx >= self.strings.len() {
            self.strings.push(Vec::with_capacity(64));
        } else {
            self.strings[idx].clear();
        }
        if idx >= self.str_descs.len() {
            self.str_descs.resize(idx + 1, JitStrDesc::default());
        }
        self.str_descs[idx] = JitStrDesc { ptr: self.strings[idx].as_ptr(), len: 0 };
        (idx as u32, &mut self.strings[idx])
    }

    /// Allocate a slot for an immutable string, reusing reclaimed GC holes in `free_str_slots` first.
    #[inline]
    pub fn alloc_immutable_str_slot(&mut self) -> (u32, &mut Vec<u8>) {
        if self.oom_raised {
            self.oom_str_sink.clear();
            return (0, &mut self.oom_str_sink);
        }
        while let Some(reused) = self.pop_free_str_slot() {
            let idx = reused as usize;
            if idx < self.strings_len && idx < self.strings.len() {
                self.strings[idx].clear();
                if idx < self.const_str_hashes.len() {
                    self.const_str_hashes[idx] = 0;
                }
                if idx < self.str_descs.len() {
                    self.str_descs[idx] = JitStrDesc { ptr: self.strings[idx].as_ptr(), len: 0 };
                }
                return (reused, &mut self.strings[idx]);
            }
        }
        self.alloc_empty_str_slot()
    }

    #[inline]
    pub fn alloc_bytes(&mut self, bytes: &[u8]) -> u64 {
        if bytes.is_empty() && self.strings_len > 0 && self.strings[0].is_empty() {
            return make_tagged(KIND_STR, 0);
        }
        if bytes.len() == 1 {
            if let Some(cached) =
                self.single_byte_vals.get(bytes[0] as usize).copied().filter(|&v| v != 0)
            {
                let sid = (cached & 0xFFFF_FFFF) as u32;
                if !(self.direct_host_buf_view && self.current_buf_str_id == Some(sid))
                    && (sid as usize) < self.strings_len
                    && self.strings.get(sid as usize).map(Vec::as_slice) == Some(bytes)
                {
                    return cached;
                }
            }
        }
        let short_hash = if bytes.len() <= short_str_intern::MAX_SHORT_STR_LEN {
            let (found, h) = self.find_interned_short_str(bytes);
            if let Some(sid) = found {
                return make_tagged(KIND_STR, sid);
            }
            Some(h)
        } else {
            None
        };
        if !self.charge_total_bytes(bytes.len()) {
            return make_tagged(KIND_STR, 0);
        }
        let (idx, slot) = self.alloc_immutable_str_slot();
        slot.extend_from_slice(bytes);
        if self.oom_raised {
            self.oom_str_sink.clear();
            return make_tagged(KIND_STR, 0);
        }
        let tagged = self.finish_str_slot_precharged(idx);
        if let Some(h) = short_hash {
            self.insert_short_str_intern(idx, h);
        }
        tagged
    }

    #[inline]
    pub fn alloc_owned_bytes(&mut self, bytes: Vec<u8>) -> u64 {
        if bytes.is_empty() && self.strings_len > 0 && self.strings[0].is_empty() {
            return make_tagged(KIND_STR, 0);
        }
        if bytes.len() <= short_str_intern::MAX_SHORT_STR_LEN {
            return self.alloc_bytes(&bytes);
        }
        if self.oom_raised || !self.charge_total_bytes(bytes.len()) {
            return make_tagged(KIND_STR, 0);
        }
        if let Some(reused) = self.pop_free_str_slot() {
            let idx = reused as usize;
            if idx < self.strings_len && idx < self.strings.len() {
                if self.strings[idx].capacity() < bytes.len() {
                    self.strings[idx] = bytes;
                } else {
                    self.strings[idx].clear();
                    self.strings[idx].extend_from_slice(&bytes);
                }
                if idx < self.const_str_hashes.len() {
                    self.const_str_hashes[idx] = 0;
                }
                self.sync_str_desc(idx);
                return make_tagged(KIND_STR, reused);
            }
        }
        let idx = self.strings_len;
        if idx >= self.max_arena_items() {
            self.raise_arena_oom();
            return make_tagged(KIND_STR, 0);
        }
        self.strings_len = idx + 1;
        if idx >= self.strings.len() {
            self.strings.push(bytes);
        } else if self.strings[idx].capacity() < bytes.len() {
            self.strings[idx] = bytes;
        } else {
            self.strings[idx].clear();
            self.strings[idx].extend_from_slice(&bytes);
        }
        self.sync_str_desc(idx);
        make_tagged(KIND_STR, idx as u32)
    }

    #[inline]
    pub fn alloc_table(&mut self) -> (u32, u64) {
        const TABLE_BASE_BYTES: usize = 256;
        let idx = self.tables_len;
        if idx >= self.max_arena_items()
            || self.oom_raised
            || !self.charge_total_bytes(TABLE_BASE_BYTES)
        {
            self.raise_arena_oom();
            return (u32::MAX, DYN_NIL);
        }
        self.tables_len = idx + 1;
        if idx >= self.tables.len() {
            self.tables.push(JitTable {
                array: Vec::with_capacity(16),
                map: Vec::with_capacity(8),
                ..JitTable::default()
            });
        } else {
            let t = &mut self.tables[idx];
            t.array.clear();
            t.map.clear();
            t.map_index.clear();
            t.has_sparse_tail = false;
            t.array_high_water = 0;
            t.flags = TBL_FLAG_DENSE_BORDER;
            t.metatable = None;
            t.mm_index = DYN_NIL;
            t.mm_arith = [DYN_NIL; 7];
            t.has_protected_mt = false;
            t.has_dyn_str_key = false;
            t.has_int_map_keys = false;
            t.tombstones = 0;
            t.map_version = 0;
        }
        let tid = idx as u32;
        self.set_table_dense_len(tid, 0);
        self.sync_table_header(tid);
        (tid, make_tagged(KIND_TABLE, tid))
    }

    #[inline]
    pub fn update_table_mm_cache(&mut self, tid: u32, sid: u32, val: u64) {
        let Some(key_bytes) = self.strings.get(sid as usize).map(Vec::as_slice) else {
            return;
        };
        if !key_bytes.starts_with(b"__") {
            return;
        }
        let Some(tbl) = self.tables.get_mut(tid as usize) else {
            return;
        };
        match key_bytes {
            b"__index" => tbl.mm_index = val,
            b"__add" => tbl.mm_arith[0] = val,
            b"__sub" => tbl.mm_arith[1] = val,
            b"__mul" => tbl.mm_arith[2] = val,
            b"__div" => tbl.mm_arith[3] = val,
            b"__idiv" => tbl.mm_arith[4] = val,
            b"__mod" => tbl.mm_arith[5] = val,
            b"__pow" => tbl.mm_arith[6] = val,
            b"__metatable" => tbl.has_protected_mt = val != DYN_NIL,
            _ => {}
        }
    }

    /// Initialize `buf` as a 1-based Lua byte table (`LuaAbiMode::ByteTable`).
    pub fn init_buf_table(&mut self, buf: &[u8]) -> u32 {
        let (tid, _) = self.alloc_table();
        if let Some(tbl) = self.tables.get_mut(tid as usize) {
            tbl.array.reserve(buf.len());
            tbl.array.extend(buf.iter().map(|&b| encode_inline_int(i64::from(b))));
            tbl.has_sparse_tail = false;
            tbl.array_high_water = buf.len().min(u32::MAX as usize) as u32;
            self.buf_table_id = Some(tid);
        }
        self.set_table_dense_len(tid, buf.len().min(u32::MAX as usize) as u32);
        self.sync_table_header(tid);
        tid
    }

    /// Return `Some(i64)` if `v` is an integer (`get_int`) or a string formatted as an exact integer.
    #[inline]
    pub fn get_or_coerce_str_int(&self, v: u64) -> Option<i64> {
        self.get_int(v).or_else(|| {
            self.get_bytes(v).and_then(|b| core::str::from_utf8(b).ok()).and_then(parse_lua_int_str)
        })
    }

    #[inline]
    pub fn get_int(&self, v: u64) -> Option<i64> {
        match decode_dyn(v) {
            DecodedDynVal::Int48(i) => Some(i),
            DecodedDynVal::Tag(KIND_BOXED_INT, idx) => self.boxed_ints.get(idx as usize).copied(),
            DecodedDynVal::Float(_) | DecodedDynVal::Tag(_, _) => None,
        }
    }

    #[inline]
    pub fn get_float(&self, v: u64) -> Option<f64> {
        decode_f64(v)
    }

    #[inline]
    pub fn get_number_as_f64(&self, v: u64) -> Option<f64> {
        match decode_dyn(v) {
            DecodedDynVal::Float(f) => Some(f),
            DecodedDynVal::Int48(i) => Some(i as f64),
            DecodedDynVal::Tag(KIND_BOXED_INT, idx) => {
                self.boxed_ints.get(idx as usize).map(|&i| i as f64)
            }
            DecodedDynVal::Tag(KIND_STR, _) => self
                .get_bytes(v)
                .and_then(|bytes| core::str::from_utf8(bytes).ok())
                .and_then(parse_lua_float_str),
            DecodedDynVal::Tag(_, _) => None,
        }
    }

    /// Bind a zero-copy `JitStrDesc` view over `host.buf` (`(buf_ptr, buf_len)`) for unaliased Tier-B mutators.
    #[inline]
    pub(crate) fn bind_direct_host_buf_desc(&mut self, buf_ptr: *const u8, buf_len: usize) -> u32 {
        let idx = self.strings_len;
        self.strings_len = idx + 1;
        if idx >= self.strings.len() {
            self.strings.push(Vec::new());
        } else {
            self.strings[idx].clear();
        }
        if idx >= self.str_descs.len() {
            self.str_descs.resize(idx + 1, JitStrDesc::default());
        }
        self.str_descs[idx] = JitStrDesc { ptr: buf_ptr, len: buf_len };
        let sid = idx as u32;
        self.current_buf_str_id = Some(sid);
        self.direct_host_buf_view = true;
        self.last_return_val = make_tagged(KIND_STR, sid);
        self.last_return_is_host_buf = true;
        sid
    }

    /// Borrow the live bytes of string slot `sid` (honoring `direct_host_buf_view` and
    /// `strings_len` bounds). Single Source of Truth for all `sid`-based runtime readers.
    #[inline]
    #[must_use]
    pub fn try_str_bytes(&self, sid: u32) -> Option<&[u8]> {
        self.get_bytes(make_tagged(KIND_STR, sid))
    }

    /// Borrow the live bytes of string slot `sid`, returning `&[]` if out-of-range.
    #[inline]
    #[must_use]
    pub fn str_bytes(&self, sid: u32) -> &[u8] {
        self.try_str_bytes(sid).unwrap_or(&[])
    }

    /// Resolve live bytes of string slot `sid` from split arena fields (honoring `strings_len`
    /// and `direct_host_buf_view`) without borrowing the entire `GeneralHostArena`.
    #[inline]
    #[must_use]
    pub(crate) fn resolve_str_slice<'a>(
        strings: &'a [Vec<u8>],
        str_descs: &'a [JitStrDesc],
        strings_len: usize,
        direct_host_buf_view: bool,
        current_buf_str_id: Option<u32>,
        sid: u32,
    ) -> Option<&'a [u8]> {
        let i = sid as usize;
        if i >= strings_len {
            return None;
        }
        if direct_host_buf_view && current_buf_str_id == Some(sid) {
            let desc = str_descs.get(i)?;
            if desc.len == 0 || desc.ptr.is_null() {
                return Some(&[]);
            }
            // SAFETY: When `direct_host_buf_view` is active for `sid`, `desc` mirrors live `host.buf`.
            return Some(unsafe { core::slice::from_raw_parts(desc.ptr, desc.len) });
        }
        strings.get(i).map(Vec::as_slice)
    }

    pub fn get_bytes(&self, v: u64) -> Option<&[u8]> {
        if let Some((KIND_STR, idx)) = decode_tag(v) {
            Self::resolve_str_slice(
                &self.strings,
                &self.str_descs,
                self.strings_len,
                self.direct_host_buf_view,
                self.current_buf_str_id,
                idx,
            )
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests;
