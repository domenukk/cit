//! Shared `#[repr(C)]` execution ABI context ([`JitMutatorContext`]) and host buffer descriptor
//! ([`HostBufferContext`]) passed across native Cranelift, WebAssembly 2.0, and IR interpreter calls.

use std::ffi::c_void;

use super::general;
use super::state_store::JitStateMap;
use super::{JIT_STATUS_RUNTIME_ERROR, JIT_STATUS_SKIPPED};

/// ABI context struct passed by pointer in `RDI` (`arg0`) to compiled native mutators.
#[repr(C)]
#[derive(Debug)]
pub struct JitMutatorContext {
    /// Raw pointer to the active testcase byte buffer.
    pub buf_ptr: *mut u8,
    /// Current length of the testcase buffer in bytes.
    pub buf_len: usize,
    /// Maximum allowed output byte length (`max_size`).
    pub max_size: usize,
    /// SplitMix64 PRNG state updated in-place by native `RandBelow` instructions.
    pub seed: u64,
    /// Remaining loop/instruction fuel decremented at every loop header.
    pub fuel: i64,
    /// Non-zero if the buffer was modified during execution.
    pub mutated: u64,
    /// Execution status code (`JIT_STATUS_*`).
    pub status: u64,
    /// Index into `CompiledJitMutator::error_messages` when `status == JIT_STATUS_RUNTIME_ERROR`.
    pub error_code: u64,
    /// Opaque pointer to [`HostBufferContext`] for resizing helper calls.
    pub host_ptr: *mut c_void,
    /// Tagged `DynVal` (`make_tagged(KIND_TABLE, tid)`) of the most recently accessed Tier-B table.
    pub last_table_tag: u64,
    /// Raw pointer to `arena.tables[tid].array[0]` for inline Tier-B integer-key array loads (`1..=64`).
    pub last_table_array_ptr: *const u64,
    /// Non-hole prefix length (`<= 64`) of the cached table array.
    pub last_table_array_len: usize,
    /// Raw pointer to `arena.upvalues[0]` for inline Tier-B top-level upvalue loads/stores.
    pub upvalues_ptr: *mut u64,
    /// Raw pointer to `arena.upval_remap[0]` for inline Tier-B frame-local upvalue loads/stores.
    pub upval_remap_ptr: *const u32,
    /// Raw pointer to `arena.table_headers[0]` for inline multi-table field & array ICs.
    pub tables_ptr: *mut general::JitTableFast,
    /// Active table count (`arena.tables_len`) bounds-checking `tables_ptr` loads.
    pub tables_len: usize,
    /// Raw pointer to `arena.str_descs[0]` for inline `#s`, `string.byte`, and `u16`/`u32` reads.
    pub strings_ptr: *const general::JitStrDesc,
    /// Active string count (`arena.strings_len`) bounds-checking `strings_ptr` loads.
    pub strings_len: usize,
    /// Deduplicated constant-string prefix length (`arena.dedup_const_str_count`).
    pub dedup_const_str_count: usize,
    /// Raw pointer to `sub_func_ptrs[0]` for direct inline sub-function `call_indirect`.
    pub sub_func_ptrs_ptr: *const usize,
    /// Raw pointer to `arena.slow_call_subfuncs[0]` (`0` = fast inline call, `1` = slow call) for `proto_id >= 64`.
    pub slow_call_subfuncs_ptr: *const u8,
    /// Bitmask of `proto_id < 64` sub-functions with `is_vararg == true`.
    pub vararg_func_mask: u64,
    /// Bitmask of `proto_id < 64` sub-functions requiring `jit_gen_call_reg` (`vararg` or `upval_trail` unwind).
    pub slow_call_func_mask: u64,
    /// Cached `DynVal` for `GetBuf` (`INVALID_CACHE_TAG` when unpopulated).
    pub current_buf_dyn: u64,
    /// Direct pointer to `GeneralHostArena` avoiding `host_ptr` indirection in leaf helpers.
    pub general_arena_ptr: *mut general::GeneralHostArena,
    /// Updated `owned_tag` returned by `jit_gen_concat_inplace` (`INVALID_CACHE_TAG` after `__concat`).
    pub last_inplace_owned_tag: u64,
    /// Raw mutable byte pointer into the active loop string-builder `Vec<u8>` buffer.
    pub builder_ptr: *mut u8,
    /// Current initialized byte length of the active loop string-builder.
    pub builder_len: usize,
    /// Bounded byte capacity (`<= MAX_DYN_STR_BYTES`) of the active loop string-builder.
    pub builder_cap: usize,
    /// Tagged `DynVal` (`make_tagged(KIND_STR, lsid)`) of the active builder (`INVALID_CACHE_TAG` when inactive).
    pub builder_dynval: u64,
    /// Raw pointer to `arena.frame_trace[0]` for O(1) inline `file:line` call-frame tracking.
    pub frame_trace_ptr: *mut u64,
    /// Raw pointer to `arena.frame_call_diag[0]` for O(1) inline call-site `name`/`namewhat` tracking.
    pub frame_diag_ptr: *mut u32,
    /// Raw pointer to `arena.wasm_frame_roots[0]` for zero-FFI inline Wasm local GC root stores.
    pub wasm_roots_ptr: *mut u64,
    /// Active length of `arena.wasm_frame_roots` bounds-checking inline Wasm root stores.
    pub wasm_roots_len: usize,
    /// Head of the active shadow-stack GC root linked list (`GcShadowFrame`) for mid-call GC.
    pub gc_frame_head: *const general::GcShadowFrame,
    /// 4th to-be-closed value returned by the most recent `jit_gen_iter_init` (`DYN_NIL` when none).
    pub last_iter_closer: u64,
    /// Packed `(hint0: u32, hint1: u32)` Lua 5.4 runtime error provenance hint (`0` when untracked).
    pub diag_hint: u64,
    /// Number of entries in `sub_func_ptrs`.
    pub sub_func_count: u32,
    /// Live Lua call stack depth shared between inline `call_indirect` and runtime helpers.
    pub call_depth: u32,
    /// Active 1-based Lua source line in the innermost executing frame (`0` when untracked).
    pub current_line: u32,
    /// Live length of `arena.upval_trail` for inline Cranelift epilogue upvalue unwinding.
    pub upval_trail_len: u32,
    /// Bitmask of `_G` / stdlib namespaces mutated by Lua code (zero when pristine).
    pub env_dirty_mask: u32,
    /// Non-zero when `arena.multi_rets` holds live secondary return values.
    pub multi_rets_dirty: u8,
    /// Non-zero when module-level preamble upvalues are already initialized/hydrated.
    pub preamble_hydrated: u8,
    /// Non-zero when `arena.direct_host_buf_view` is active (`ctx.buf_ptr[..ctx.buf_len]` is live `buf`).
    pub direct_host_buf_view: u8,
    /// Non-zero when a proper tail call (`GeneralStmt::TailCall`) awaits dispatch in the trampoline.
    pub tail_call_pending: u8,
    /// Active debug hook bitmask (`HOOK_MASK_*`, `0` when disabled or currently executing a hook).
    pub hook_mask: u8,
    /// Remaining instructions before the next `"count"` debug hook fires (`0` when inactive).
    pub hook_countdown: i32,
    /// Direct-mapped 0-based `JitTable::map` slot hints indexed by `sid & MAP_SLOT_HINTS_MASK`.
    pub map_slot_hints: [u32; general::MAP_SLOT_HINTS_LEN],
    /// Scratch `[init, step_or_limit, rem_or_step]` written by `jit_gen_forprep_ctx` for Wasm JIT.
    pub forprep_scratch: [u64; 3],
}

impl JitMutatorContext {
    pub const BUF_PTR_OFFSET: i32 = core::mem::offset_of!(Self, buf_ptr) as i32;
    pub const BUF_LEN_OFFSET: i32 = core::mem::offset_of!(Self, buf_len) as i32;
    pub const MAX_SIZE_OFFSET: i32 = core::mem::offset_of!(Self, max_size) as i32;
    pub const SEED_OFFSET: i32 = core::mem::offset_of!(Self, seed) as i32;
    pub const FUEL_OFFSET: i32 = core::mem::offset_of!(Self, fuel) as i32;
    pub const MUTATED_OFFSET: i32 = core::mem::offset_of!(Self, mutated) as i32;
    pub const STATUS_OFFSET: i32 = core::mem::offset_of!(Self, status) as i32;
    pub const ERROR_CODE_OFFSET: i32 = core::mem::offset_of!(Self, error_code) as i32;
    pub const HOST_PTR_OFFSET: i32 = core::mem::offset_of!(Self, host_ptr) as i32;
    pub const LAST_TABLE_TAG_OFFSET: i32 = core::mem::offset_of!(Self, last_table_tag) as i32;
    pub const LAST_TABLE_ARRAY_PTR_OFFSET: i32 =
        core::mem::offset_of!(Self, last_table_array_ptr) as i32;
    pub const LAST_TABLE_ARRAY_LEN_OFFSET: i32 =
        core::mem::offset_of!(Self, last_table_array_len) as i32;
    pub const UPVALUES_PTR_OFFSET: i32 = core::mem::offset_of!(Self, upvalues_ptr) as i32;
    pub const UPVAL_REMAP_PTR_OFFSET: i32 = core::mem::offset_of!(Self, upval_remap_ptr) as i32;
    pub const TABLES_PTR_OFFSET: i32 = core::mem::offset_of!(Self, tables_ptr) as i32;
    pub const TABLES_LEN_OFFSET: i32 = core::mem::offset_of!(Self, tables_len) as i32;
    pub const STRINGS_PTR_OFFSET: i32 = core::mem::offset_of!(Self, strings_ptr) as i32;
    pub const STRINGS_LEN_OFFSET: i32 = core::mem::offset_of!(Self, strings_len) as i32;
    pub const DEDUP_CONST_STR_COUNT_OFFSET: i32 =
        core::mem::offset_of!(Self, dedup_const_str_count) as i32;
    pub const SUB_FUNC_PTRS_PTR_OFFSET: i32 = core::mem::offset_of!(Self, sub_func_ptrs_ptr) as i32;
    pub const SLOW_CALL_SUBFUNCS_PTR_OFFSET: i32 =
        core::mem::offset_of!(Self, slow_call_subfuncs_ptr) as i32;
    pub const VARARG_FUNC_MASK_OFFSET: i32 = core::mem::offset_of!(Self, vararg_func_mask) as i32;
    pub const SLOW_CALL_FUNC_MASK_OFFSET: i32 =
        core::mem::offset_of!(Self, slow_call_func_mask) as i32;
    pub const CURRENT_BUF_DYN_OFFSET: i32 = core::mem::offset_of!(Self, current_buf_dyn) as i32;
    pub const LAST_INPLACE_OWNED_TAG_OFFSET: i32 =
        core::mem::offset_of!(Self, last_inplace_owned_tag) as i32;
    pub const BUILDER_PTR_OFFSET: i32 = core::mem::offset_of!(Self, builder_ptr) as i32;
    pub const BUILDER_LEN_OFFSET: i32 = core::mem::offset_of!(Self, builder_len) as i32;
    pub const BUILDER_CAP_OFFSET: i32 = core::mem::offset_of!(Self, builder_cap) as i32;
    pub const BUILDER_DYNVAL_OFFSET: i32 = core::mem::offset_of!(Self, builder_dynval) as i32;
    pub const FRAME_TRACE_PTR_OFFSET: i32 = core::mem::offset_of!(Self, frame_trace_ptr) as i32;
    pub const FRAME_DIAG_PTR_OFFSET: i32 = core::mem::offset_of!(Self, frame_diag_ptr) as i32;
    pub const WASM_ROOTS_PTR_OFFSET: i32 = core::mem::offset_of!(Self, wasm_roots_ptr) as i32;
    pub const WASM_ROOTS_LEN_OFFSET: i32 = core::mem::offset_of!(Self, wasm_roots_len) as i32;
    pub const GC_FRAME_HEAD_OFFSET: i32 = core::mem::offset_of!(Self, gc_frame_head) as i32;
    pub const LAST_ITER_CLOSER_OFFSET: i32 = core::mem::offset_of!(Self, last_iter_closer) as i32;
    pub const DIAG_HINT_OFFSET: i32 = core::mem::offset_of!(Self, diag_hint) as i32;
    pub const SUB_FUNC_COUNT_OFFSET: i32 = core::mem::offset_of!(Self, sub_func_count) as i32;
    pub const CALL_DEPTH_OFFSET: i32 = core::mem::offset_of!(Self, call_depth) as i32;
    pub const CURRENT_LINE_OFFSET: i32 = core::mem::offset_of!(Self, current_line) as i32;
    pub const UPVAL_TRAIL_LEN_OFFSET: i32 = core::mem::offset_of!(Self, upval_trail_len) as i32;
    pub const ENV_DIRTY_MASK_OFFSET: i32 = core::mem::offset_of!(Self, env_dirty_mask) as i32;
    pub const MULTI_RETS_DIRTY_OFFSET: i32 = core::mem::offset_of!(Self, multi_rets_dirty) as i32;
    pub const PREAMBLE_HYDRATED_OFFSET: i32 = core::mem::offset_of!(Self, preamble_hydrated) as i32;
    pub const DIRECT_HOST_BUF_VIEW_OFFSET: i32 =
        core::mem::offset_of!(Self, direct_host_buf_view) as i32;
    pub const TAIL_CALL_PENDING_OFFSET: i32 = core::mem::offset_of!(Self, tail_call_pending) as i32;
    pub const HOOK_MASK_OFFSET: i32 = core::mem::offset_of!(Self, hook_mask) as i32;
    pub const HOOK_COUNTDOWN_OFFSET: i32 = core::mem::offset_of!(Self, hook_countdown) as i32;
    pub const MAP_SLOT_HINTS_OFFSET: i32 = core::mem::offset_of!(Self, map_slot_hints) as i32;
    pub const FORPREP_SCRATCH_OFFSET: i32 = core::mem::offset_of!(Self, forprep_scratch) as i32;

    #[inline]
    #[must_use]
    pub(crate) fn new(
        buf_ptr: *mut u8,
        buf_len: usize,
        max_size: usize,
        seed: u64,
        fuel: i64,
        host_ptr: *mut c_void,
    ) -> Self {
        Self {
            buf_ptr,
            buf_len,
            max_size: max_size.min(1usize << (usize::BITS - 2)),
            seed,
            fuel,
            mutated: 0,
            status: JIT_STATUS_SKIPPED,
            error_code: 0,
            host_ptr,
            last_table_tag: general::INVALID_CACHE_TAG,
            last_table_array_ptr: core::ptr::null(),
            last_table_array_len: 0,
            upvalues_ptr: core::ptr::null_mut(),
            upval_remap_ptr: core::ptr::null(),
            tables_ptr: core::ptr::null_mut(),
            tables_len: 0,
            strings_ptr: core::ptr::null(),
            strings_len: 0,
            dedup_const_str_count: 0,
            sub_func_ptrs_ptr: core::ptr::null(),
            slow_call_subfuncs_ptr: core::ptr::null(),
            vararg_func_mask: 0,
            slow_call_func_mask: 0,
            current_buf_dyn: general::INVALID_CACHE_TAG,
            general_arena_ptr: core::ptr::null_mut(),
            last_inplace_owned_tag: general::INVALID_CACHE_TAG,
            builder_ptr: core::ptr::null_mut(),
            builder_len: 0,
            builder_cap: 0,
            builder_dynval: general::INVALID_CACHE_TAG,
            frame_trace_ptr: core::ptr::null_mut(),
            frame_diag_ptr: core::ptr::null_mut(),
            wasm_roots_ptr: core::ptr::null_mut(),
            wasm_roots_len: 0,
            gc_frame_head: core::ptr::null(),
            last_iter_closer: general::DYN_NIL,
            diag_hint: 0,
            sub_func_count: 0,
            call_depth: 0,
            current_line: 0,
            upval_trail_len: 0,
            env_dirty_mask: 0,
            multi_rets_dirty: 0,
            preamble_hydrated: 0,
            direct_host_buf_view: 0,
            tail_call_pending: 0,
            hook_mask: 0,
            hook_countdown: 0,
            map_slot_hints: [0; general::MAP_SLOT_HINTS_LEN],
            forprep_scratch: [0; 3],
        }
    }

    /// Mirror active `GeneralHostArena` descriptor pointers and lengths into `self`.
    #[inline]
    pub(crate) fn sync_arena_descriptors(&mut self, arena: &mut general::GeneralHostArena) {
        arena.ensure_frame_trace();
        self.general_arena_ptr = &raw mut *arena;
        self.tables_ptr = arena.table_headers.as_mut_ptr();
        self.tables_len = arena.tables_len;
        self.strings_ptr = arena.str_descs.as_ptr();
        self.strings_len = arena.strings_len;
        self.dedup_const_str_count = arena.dedup_const_str_count;
        self.upvalues_ptr = arena.upvalues.as_mut_ptr();
        self.upval_remap_ptr = arena.upval_remap.as_ptr();
        self.upval_trail_len = arena.upval_trail.len().min(u32::MAX as usize) as u32;
        self.env_dirty_mask = arena.env_dirty_mask;
        self.frame_trace_ptr = arena.frame_trace.as_mut_ptr();
        self.frame_diag_ptr = arena.frame_call_diag.as_mut_ptr();
        self.wasm_roots_ptr = arena.wasm_frame_roots.as_mut_ptr();
        self.wasm_roots_len = arena.wasm_frame_roots.len();
        self.sub_func_ptrs_ptr = arena.sub_func_ptrs.as_ptr();
        self.sub_func_count = arena.sub_func_ptrs.len().min(u32::MAX as usize) as u32;
        self.vararg_func_mask = arena.vararg_func_mask;
        self.slow_call_func_mask |= arena.dynamic_slow_call_mask;
        self.slow_call_subfuncs_ptr = if arena.slow_call_subfuncs.len() >= arena.sub_func_ptrs.len()
        {
            arena.slow_call_subfuncs.as_ptr().cast::<u8>()
        } else {
            core::ptr::null()
        };
        self.preamble_hydrated = u8::from(arena.preamble_hydrated);
        self.direct_host_buf_view = u8::from(arena.direct_host_buf_view);
        self.hook_mask = general::runtime_builtins::debug_hooks::active_hook_mask(arena);
        self.current_buf_dyn = if let Some(cv) = arena.custom_input_val {
            cv
        } else if let Some(tid) = arena.buf_table_id {
            general::make_tagged(general::KIND_TABLE, tid)
        } else if let Some(sid) = arena.current_buf_str_id {
            general::make_tagged(general::KIND_STR, sid)
        } else {
            general::INVALID_CACHE_TAG
        };
    }

    /// Clear active inline loop string-builder pointers and tag on `self`.
    #[inline]
    pub(crate) fn clear_active_builder(&mut self) {
        self.builder_ptr = core::ptr::null_mut();
        self.builder_len = 0;
        self.builder_cap = 0;
        self.builder_dynval = general::INVALID_CACHE_TAG;
    }

    /// Expose `arena.strings[lsid]`'s mutable buffer and bounded capacity (`<= max_str_bytes`) on `self`.
    #[cfg(all(feature = "jit", not(target_family = "wasm")))]
    #[inline]
    pub(crate) fn set_active_builder(
        &mut self,
        arena: &mut general::GeneralHostArena,
        lsid: usize,
        dynval: u64,
    ) {
        let max_bytes = arena.max_str_bytes();
        let rem_bytes = arena.remaining_total_bytes();
        if let Some(slot) = arena.strings.get_mut(lsid) {
            let len = slot.len();
            let budget_cap = len.saturating_add(rem_bytes);
            let cap = slot.capacity().min(max_bytes).min(budget_cap).max(len);
            self.builder_ptr = slot.as_mut_ptr();
            self.builder_len = len;
            self.builder_cap = cap;
            self.builder_dynval = dynval;
        } else {
            self.clear_active_builder();
        }
    }

    /// Synchronize any bytes appended inline by Cranelift (`self.builder_len`) back into `arena.strings[lsid]`.
    #[inline]
    pub(crate) fn flush_active_builder(&mut self, arena: &mut general::GeneralHostArena) {
        if self.builder_dynval == general::INVALID_CACHE_TAG {
            return;
        }
        let lsid = (self.builder_dynval & 0xFFFF_FFFF) as usize;
        let new_len = self.builder_len;
        if lsid >= arena.const_str_count && lsid < arena.strings_len {
            let mut appended = 0usize;
            let mut updated = false;
            if let Some(slot) = arena.strings.get_mut(lsid) {
                let old_len = slot.len();
                if new_len > old_len
                    && new_len <= slot.capacity()
                    && slot.as_mut_ptr() == self.builder_ptr
                {
                    // SAFETY: Inline Cranelift string-builder fast path initialized `slot[old_len..new_len]`
                    // within `self.builder_cap <= slot.capacity()`.
                    unsafe {
                        slot.set_len(new_len);
                    }
                    appended = new_len - old_len;
                    updated = true;
                    let rel = lsid - arena.const_str_count;
                    if rel < arena.dyn_str_hashes.len() {
                        arena.dyn_str_hashes[rel] = 0;
                    }
                    if let Some(desc) = arena.str_descs.get_mut(lsid) {
                        desc.ptr = slot.as_ptr();
                        desc.len = new_len;
                    }
                }
            }
            if updated && !arena.charge_total_bytes(appended) {
                self.builder_cap = self.builder_len;
            }
        }
    }

    /// Arm a zero-copy `host.buf` view when `unaliased_buf` holds for this Tier-B invocation.
    #[inline]
    pub(crate) fn arm_direct_buf_view_if_eligible(
        &mut self,
        arena: &mut general::GeneralHostArena,
        unaliased_buf: bool,
        byte_table_mode: bool,
    ) {
        if unaliased_buf
            && !byte_table_mode
            && arena.custom_input_val.is_none()
            && arena.buf_table_id.is_none()
            && self.buf_len <= self.max_size
        {
            let sid = arena.bind_direct_host_buf_desc(self.buf_ptr, self.buf_len);
            self.strings_ptr = arena.str_descs.as_ptr();
            self.strings_len = arena.strings_len;
            self.current_buf_dyn = general::make_tagged(general::KIND_STR, sid);
            self.direct_host_buf_view = 1;
        }
    }

    /// Promote any pending `arena.oom_raised` flag into `JIT_STATUS_RUNTIME_ERROR`.
    #[inline]
    pub(crate) fn check_arena_oom(&mut self, arena: &general::GeneralHostArena) {
        if arena.oom_raised && self.status == JIT_STATUS_SKIPPED {
            self.error_code = general::DYNAMIC_ERROR_CODE_SENTINEL;
            self.status = JIT_STATUS_RUNTIME_ERROR;
        }
    }
}

/// Maximum dynamic byte scratch slots permitted in Tier-A IR (`0xFFFE` so 16-bit packed
/// `src_slot + 1` encoding in `DynBytesHavocRange1` never wraps to `0` and `dst_slot` never aliases).
pub(crate) const MAX_DYN_BYTES_SLOTS: u32 = 0xFFFE;

/// Host state accessible by reloc-free `extern "C"` buffer-resizing helpers.
pub struct HostBufferContext<'a> {
    pub buf: &'a mut Vec<u8>,
    /// True when executing against a fixed-size `&mut [u8]` slice (`mutate_slice_in_place`) where
    /// `self.buf` is a dummy empty `Vec` and MUST NEVER be resized or exposed as `ctx.buf_ptr`.
    pub is_slice_backed: bool,
    pub donors: &'a [Vec<u8>],
    pub constants: &'a [Vec<u8>],
    pub snippet_pools: &'a [Vec<Vec<u8>>],
    pub dyn_bytes: &'a mut [Vec<u8>],
    pub dyn_int_lists: &'a mut [Vec<i64>],
    pub general_arena_ptr: Option<*mut general::GeneralHostArena>,
    pub cross_call_state: Option<&'a mut JitStateMap>,
    pub testcase_state: Option<&'a mut JitStateMap>,
    pub host_registry: Option<&'a crate::lua::LuaHostRegistry>,
}
