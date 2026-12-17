//! Root tracing, ephemeron (`__mode = "k"`), weak-value (`"v"`), weak-kv (`"kv"`),
//! reverse-order `__gc` finalizer separation, and mid-execution non-moving mark-sweep GC.

use std::collections::{HashMap, HashSet};

use crate::jit::mutator_jit::general::coroutines::{CoroutineStatus, CORO_WRAP_BIT};
use crate::jit::mutator_jit::general::fast_types::{
    BUILTIN_CLOSURE_BIT, HOST_CLOSURE_BIT, TBL_FLAG_FINALIZABLE,
};
use crate::jit::mutator_jit::general::metatables::{raw_table_get_by_bytes, CLOSURE_INST_BIT};
use crate::jit::mutator_jit::general::utf8_lib::ITER_CLOSURE_BIT;
use crate::jit::mutator_jit::general::{
    decode_dyn, decode_tag, DecodedDynVal, GcShadowFrame, GeneralHostArena, JitIterState, DYN_NIL,
    KIND_BOXED_INT, KIND_CLOSURE, KIND_STR, KIND_TABLE, KIND_THREAD, KIND_USERDATA, TOMBSTONE_KEY,
};
use crate::jit::mutator_jit::JitMutatorContext;

#[derive(Default)]
pub(super) struct MarkSets {
    pub(super) strings: Vec<bool>,
    pub(super) tables: Vec<bool>,
    pub(super) closures: Vec<bool>,
    pub(super) upvalues: Vec<bool>,
    pub(super) boxed_ints: Vec<bool>,
    pub(super) coroutines: Vec<bool>,
    pub(super) iters: Vec<bool>,
    pub(super) protos: Vec<bool>,
    pub(super) userdata: Vec<bool>,
    pub(super) line_iters: Vec<bool>,
    table_work: Vec<u32>,
    closure_work: Vec<u32>,
    coro_work: Vec<u32>,
    iter_work: Vec<u32>,
    line_iter_work: Vec<u32>,
    proto_work: Vec<u32>,
    ud_work: Vec<u32>,
    ephemeron_tables: Vec<u32>,
    weak_val_tables: Vec<u32>,
    weak_kv_tables: Vec<u32>,
}

/// Detect Lua 5.4 `__mode` weak-table flags `(weak_keys, weak_values)` on `tid`'s metatable.
#[inline]
fn table_weak_mode(arena: &GeneralHostArena, tid: u32) -> (bool, bool) {
    let Some(mt_id) = arena.tables.get(tid as usize).and_then(|t| t.metatable) else {
        return (false, false);
    };
    let mode_val = raw_table_get_by_bytes(arena, mt_id, b"__mode");
    let Some(bytes) = arena.get_bytes(mode_val) else {
        return (false, false);
    };
    (bytes.contains(&b'k'), bytes.contains(&b'v'))
}

/// Return `true` iff `val` is a collectable object subject to weak-table removal in Lua 5.4
/// (tables, userdata, Lua closures/iterators, and coroutines; strings & numbers are values!).
#[inline]
fn is_weak_collectable(val: u64) -> bool {
    let Some((kind, payload)) = decode_tag(val) else {
        return false;
    };
    match kind {
        KIND_TABLE => true,
        KIND_USERDATA => {
            (payload & crate::jit::mutator_jit::general::fast_types::LIGHT_USERDATA_BIT) == 0
        }
        KIND_THREAD => payload != crate::jit::mutator_jit::general::coroutines::MAIN_THREAD_ID,
        KIND_CLOSURE => {
            payload != crate::jit::mutator_jit::general::vm_meta::FRAME_TAG_MAIN_CHUNK
                && (payload & (BUILTIN_CLOSURE_BIT | HOST_CLOSURE_BIT)) == 0
        }
        _ => false,
    }
}

impl MarkSets {
    pub(super) fn new(
        arena: &GeneralHostArena,
        pinned_sids: &HashSet<u32>,
        pinned_chunk_protos: &HashSet<u32>,
    ) -> Self {
        let mut strings = vec![false; arena.strings_len];
        for slot in strings.iter_mut().take(arena.dedup_const_str_count.min(arena.strings_len)) {
            *slot = true;
        }
        for &sid in pinned_sids {
            if let Some(slot) = strings.get_mut(sid as usize) {
                *slot = true;
            }
        }
        let mut upvalues = vec![false; arena.upvalues.len()];
        for &cell in &arena.upval_remap {
            if let Some(slot) = upvalues.get_mut(cell as usize) {
                *slot = true;
            }
        }
        let mut protos = vec![false; arena.sub_func_ptrs.len()];
        let mut proto_work = Vec::new();
        for &pid in pinned_chunk_protos {
            if let Some(slot) = protos.get_mut(pid as usize) {
                if !*slot {
                    *slot = true;
                    proto_work.push(pid);
                }
            }
        }
        Self {
            strings,
            tables: vec![false; arena.tables_len],
            closures: vec![false; arena.closures.len()],
            upvalues,
            boxed_ints: vec![false; arena.boxed_ints.len()],
            coroutines: vec![false; arena.coroutines_len],
            iters: vec![false; arena.iters.len()],
            protos,
            userdata: vec![false; arena.userdata.len()],
            line_iters: vec![false; arena.io_state.as_ref().map_or(0, |s| s.line_iters.len())],
            table_work: Vec::new(),
            closure_work: Vec::new(),
            coro_work: Vec::new(),
            iter_work: Vec::new(),
            line_iter_work: Vec::new(),
            proto_work,
            ud_work: Vec::new(),
            ephemeron_tables: Vec::new(),
            weak_val_tables: Vec::new(),
            weak_kv_tables: Vec::new(),
        }
    }

    pub(super) fn mark_proto(&mut self, pid: u32) {
        if let Some(slot) = self.protos.get_mut(pid as usize) {
            if !*slot {
                *slot = true;
                self.proto_work.push(pid);
            }
        }
    }

    pub(super) fn mark_table(&mut self, tid: u32) {
        if let Some(slot) = self.tables.get_mut(tid as usize) {
            if !*slot {
                *slot = true;
                self.table_work.push(tid);
            }
        }
    }

    pub(super) fn mark_str(&mut self, sid: u32) {
        if let Some(s) = self.strings.get_mut(sid as usize) {
            *s = true;
        }
    }

    pub(super) fn mark_userdata(&mut self, uid: u32) {
        if let Some(slot) = self.userdata.get_mut(uid as usize) {
            if !*slot {
                *slot = true;
                self.ud_work.push(uid);
            }
        }
    }

    pub(super) fn mark_val(&mut self, val: u64) {
        let DecodedDynVal::Tag(kind, payload) = decode_dyn(val) else {
            return;
        };
        match kind {
            KIND_STR => self.mark_str(payload),
            KIND_BOXED_INT => {
                if let Some(b) = self.boxed_ints.get_mut(payload as usize) {
                    *b = true;
                }
            }
            KIND_TABLE => self.mark_table(payload),
            KIND_USERDATA => self.mark_userdata(payload),
            KIND_CLOSURE => self.mark_closure(payload),
            KIND_THREAD => {
                if let Some(c) = self.coroutines.get_mut(payload as usize) {
                    if !*c {
                        *c = true;
                        self.coro_work.push(payload);
                    }
                }
            }
            _ => {}
        }
    }

    fn mark_non_collectable_val(&mut self, val: u64) {
        if !is_weak_collectable(val) {
            self.mark_val(val);
        }
    }

    fn is_val_marked(&self, val: u64) -> bool {
        let Some((kind, payload)) = decode_tag(val) else {
            return true;
        };
        match kind {
            KIND_TABLE => self.tables.get(payload as usize).copied().unwrap_or(false),
            KIND_USERDATA => {
                (payload & crate::jit::mutator_jit::general::fast_types::LIGHT_USERDATA_BIT) != 0
                    || self.userdata.get(payload as usize).copied().unwrap_or(false)
            }
            KIND_THREAD => {
                payload == crate::jit::mutator_jit::general::coroutines::MAIN_THREAD_ID
                    || self.coroutines.get(payload as usize).copied().unwrap_or(false)
            }
            KIND_CLOSURE => if payload
                == crate::jit::mutator_jit::general::vm_meta::FRAME_TAG_MAIN_CHUNK
                || (payload & (BUILTIN_CLOSURE_BIT | HOST_CLOSURE_BIT)) != 0
            {
                true
            } else if (payload & CORO_WRAP_BIT) != 0 {
                let cid = (payload & !CORO_WRAP_BIT) as usize;
                self.coroutines.get(cid).copied().unwrap_or(false)
            } else if (payload
                & crate::jit::mutator_jit::general::runtime_builtins::io_lib::IO_LINES_CLOSURE_BIT)
                != 0
            {
                let lid = (payload
                        & !crate::jit::mutator_jit::general::runtime_builtins::io_lib::IO_LINES_CLOSURE_BIT)
                        as usize;
                self.line_iters.get(lid).copied().unwrap_or(false)
            } else if (payload & ITER_CLOSURE_BIT) != 0 {
                let iid = (payload & !ITER_CLOSURE_BIT) as usize;
                self.iters.get(iid).copied().unwrap_or(false)
            } else if (payload & CLOSURE_INST_BIT) != 0 {
                let idx = (payload & !CLOSURE_INST_BIT) as usize;
                self.closures.get(idx).copied().unwrap_or(false)
            } else {
                self.protos.get(payload as usize).copied().unwrap_or(false)
            },
            _ => true,
        }
    }

    fn mark_closure(&mut self, payload: u32) {
        if payload == crate::jit::mutator_jit::general::vm_meta::FRAME_TAG_MAIN_CHUNK {
            return;
        }
        if (payload & CORO_WRAP_BIT) != 0 {
            let cid = payload & !CORO_WRAP_BIT;
            if let Some(c) = self.coroutines.get_mut(cid as usize) {
                if !*c {
                    *c = true;
                    self.coro_work.push(cid);
                }
            }
        } else if (payload
            & crate::jit::mutator_jit::general::runtime_builtins::io_lib::IO_LINES_CLOSURE_BIT)
            != 0
        {
            let lid = payload
                & !crate::jit::mutator_jit::general::runtime_builtins::io_lib::IO_LINES_CLOSURE_BIT;
            if let Some(slot) = self.line_iters.get_mut(lid as usize) {
                if !*slot {
                    *slot = true;
                    self.line_iter_work.push(lid);
                }
            }
        } else if (payload & ITER_CLOSURE_BIT) != 0 {
            let iter_id = payload & !ITER_CLOSURE_BIT;
            if let Some(slot) = self.iters.get_mut(iter_id as usize) {
                if !*slot {
                    *slot = true;
                    self.iter_work.push(iter_id);
                }
            }
        } else if (payload & (BUILTIN_CLOSURE_BIT | HOST_CLOSURE_BIT)) == 0 {
            if (payload & CLOSURE_INST_BIT) != 0 {
                let idx = payload & !CLOSURE_INST_BIT;
                if let Some(cl) = self.closures.get_mut(idx as usize) {
                    if !*cl {
                        *cl = true;
                        self.closure_work.push(idx);
                    }
                }
            } else {
                self.mark_proto(payload);
            }
        }
    }

    /// Mark all VM-global roots (shared between full mark-compact and mid-execution mark-sweep).
    pub(super) fn mark_common_roots(
        &mut self,
        arena: &GeneralHostArena,
        host_mod_tables: Option<&HashMap<String, u32>>,
    ) {
        if let Some(gid) = arena.global_env_table_id {
            self.mark_table(gid);
        }
        for tid in arena.stdlib_tables.iter().copied().flatten() {
            self.mark_table(tid);
        }
        if let Some(tid) = arena.string_metatable_id {
            self.mark_table(tid);
        }
        for tid in arena.type_metatables.iter().copied().flatten() {
            self.mark_table(tid);
        }
        if let Some(ref vm) = arena.vm_modules {
            for tid in [
                vm.package_table_id,
                vm.package_loaded_id,
                vm.package_preload_id,
                vm.package_searchers_id,
            ]
            .into_iter()
            .flatten()
            {
                self.mark_table(tid);
            }
        }
        if let Some(reg_id) = arena.debug_registry_id {
            self.mark_table(reg_id);
        }
        if let Some(ref io_st) = arena.io_state {
            self.mark_table(io_st.file_mt_id);
            if let Some(io_tid) = io_st.io_table_id {
                self.mark_table(io_tid);
            }
            for v in [
                io_st.stdin_val,
                io_st.stdout_val,
                io_st.stderr_val,
                io_st.default_input,
                io_st.default_output,
            ] {
                self.mark_val(v);
            }
        }
        for tid in arena.host_module_tables.iter().copied().flatten() {
            self.mark_table(tid);
        }
        for &tid in &arena.vm_host_mod_tids {
            self.mark_table(tid);
        }
        for &root in &arena.wasm_frame_roots {
            self.mark_val(root);
        }
        if let Some(hmt) = host_mod_tables {
            for &tid in hmt.values() {
                self.mark_table(tid);
            }
        }
        for &hv in &arena.host_handles {
            if hv != DYN_NIL {
                self.mark_val(hv);
            }
        }
        if arena.gc_state.hook_fn != DYN_NIL {
            self.mark_val(arena.gc_state.hook_fn);
        }
        for &tv in &arena.gc_state.hook_transfer_vals {
            self.mark_val(tv);
        }
        for &ca in &arena.gc_state.c_temp_args {
            self.mark_val(ca);
        }
        for &(_, pinned_old) in &arena.gc_state.setlocal_pinned_old {
            self.mark_val(pinned_old);
        }
        let fdepth = arena.call_depth.min(arena.frame_meta.len());
        for fm in &arena.frame_meta[..fdepth] {
            if fm.func_val != 0 && fm.func_val != DYN_NIL {
                self.mark_val(fm.func_val);
            }
        }
        for entry in &arena.tbc_stack {
            self.mark_val(entry.val);
        }
        for rf in &arena.saved_ret_frames {
            self.mark_val(rf.first);
            for &v in &rf.extra {
                self.mark_val(v);
            }
        }
        for idx in 0..arena.upvalues.len() {
            if self.upvalues[idx] {
                self.mark_val(arena.upvalues[idx]);
            }
        }
    }

    /// Walk a linked list of live [`GcShadowFrame`] stack frames and mark all local slots.
    pub(super) fn mark_shadow_chain(&mut self, mut head: *const GcShadowFrame) {
        let mut steps = 0usize;
        while !head.is_null() && steps < 4_096 {
            // SAFETY: Every `GcShadowFrame` on the active `ctx.gc_frame_head` or suspended fiber
            // chain lives on an active Rust/Cranelift stack frame and is unlinked before frame exit.
            let frame = unsafe { *head };
            if frame.proto_id != crate::jit::mutator_jit::general::vm_meta::FRAME_TAG_MAIN_CHUNK {
                self.mark_proto(frame.proto_id);
            }
            if !frame.slots_ptr.is_null() && frame.count > 0 {
                // SAFETY: `frame.slots_ptr` points to `frame.count` initialized `DynVal` words.
                let slots = unsafe { core::slice::from_raw_parts(frame.slots_ptr, frame.count) };
                for &v in slots {
                    self.mark_val(v);
                }
            }
            head = frame.prev;
            steps += 1;
        }
    }

    /// Run strong worklists + Lua 5.4 ephemeron (`__mode = "k"`) convergence to fixpoint.
    pub(super) fn trace_to_fixpoint(
        &mut self,
        arena: &GeneralHostArena,
        proto_children: &[Vec<u32>],
    ) {
        loop {
            self.drain_strong_worklists(arena, proto_children);
            let mut ephem_marked = false;
            let ephem_len = self.ephemeron_tables.len();
            for i in 0..ephem_len {
                let tid = self.ephemeron_tables[i];
                let tbl = &arena.tables[tid as usize];
                for entry in &tbl.map {
                    if entry.val == DYN_NIL || entry.key == TOMBSTONE_KEY {
                        continue;
                    }
                    if is_weak_collectable(entry.key)
                        && self.is_val_marked(entry.key)
                        && !self.is_val_marked(entry.val)
                    {
                        self.mark_val(entry.val);
                        ephem_marked = true;
                    } else if is_weak_collectable(entry.key) && self.is_val_marked(entry.key) {
                        self.mark_non_collectable_val(entry.val);
                    }
                }
            }
            if !ephem_marked
                && self.table_work.is_empty()
                && self.closure_work.is_empty()
                && self.coro_work.is_empty()
                && self.iter_work.is_empty()
                && self.line_iter_work.is_empty()
                && self.proto_work.is_empty()
                && self.ud_work.is_empty()
            {
                break;
            }
        }
    }

    fn drain_strong_worklists(&mut self, arena: &GeneralHostArena, proto_children: &[Vec<u32>]) {
        loop {
            let mut progressed = false;
            while let Some(tid) = self.table_work.pop() {
                progressed = true;
                self.trace_table(arena, tid);
            }
            while let Some(uid) = self.ud_work.pop() {
                progressed = true;
                if let Some(ud) = arena.userdata.get(uid as usize) {
                    if let Some(mt) = ud.metatable {
                        self.mark_table(mt);
                    }
                    self.mark_val(ud.user_value);
                }
            }
            while let Some(cidx) = self.closure_work.pop() {
                progressed = true;
                let cl = &arena.closures[cidx as usize];
                self.mark_proto(cl.proto_id);
                for &(_, cell) in &cl.upvals {
                    if let Some(slot) = self.upvalues.get_mut(cell as usize) {
                        if !*slot {
                            *slot = true;
                            self.mark_val(arena.upvalues[cell as usize]);
                        }
                    }
                }
            }
            while let Some(co_id) = self.coro_work.pop() {
                progressed = true;
                self.trace_coroutine(arena, co_id);
            }
            while let Some(iter_id) = self.iter_work.pop() {
                progressed = true;
                self.trace_iter(arena, iter_id);
            }
            while let Some(lid) = self.line_iter_work.pop() {
                progressed = true;
                if let Some(it) =
                    arena.io_state.as_ref().and_then(|s| s.line_iters.get(lid as usize))
                {
                    if it.alive {
                        self.mark_val(it.file_val);
                        for &fv in &it.formats {
                            self.mark_val(fv);
                        }
                    }
                }
            }
            while let Some(pid) = self.proto_work.pop() {
                progressed = true;
                if let Some(sids) = arena.dynamic_proto_const_sids.get(pid as usize) {
                    for &sid in sids.iter() {
                        self.mark_str(sid);
                    }
                }
                if let Some(children) = proto_children.get(pid as usize) {
                    for &child in children {
                        self.mark_proto(child);
                    }
                }
            }
            if !progressed {
                break;
            }
        }
    }

    fn trace_table(&mut self, arena: &GeneralHostArena, tid: u32) {
        let tbl = &arena.tables[tid as usize];
        if let Some(mt) = tbl.metatable {
            self.mark_table(mt);
        }
        match table_weak_mode(arena, tid) {
            (false, false) => {
                for &elem in &tbl.array {
                    self.mark_val(elem);
                }
                for entry in &tbl.map {
                    if entry.val != DYN_NIL && entry.key != TOMBSTONE_KEY {
                        self.mark_val(entry.key);
                        self.mark_val(entry.val);
                    }
                }
            }
            (false, true) => {
                self.weak_val_tables.push(tid);
                for &elem in &tbl.array {
                    self.mark_non_collectable_val(elem);
                }
                for entry in &tbl.map {
                    if entry.val != DYN_NIL && entry.key != TOMBSTONE_KEY {
                        self.mark_val(entry.key);
                        self.mark_non_collectable_val(entry.val);
                    }
                }
            }
            (true, false) => {
                self.ephemeron_tables.push(tid);
                for &elem in &tbl.array {
                    self.mark_val(elem);
                }
                for entry in &tbl.map {
                    if entry.val != DYN_NIL
                        && entry.key != TOMBSTONE_KEY
                        && !is_weak_collectable(entry.key)
                    {
                        self.mark_val(entry.key);
                        self.mark_val(entry.val);
                    }
                }
            }
            (true, true) => {
                self.weak_kv_tables.push(tid);
                for &elem in &tbl.array {
                    self.mark_non_collectable_val(elem);
                }
                for entry in &tbl.map {
                    if entry.val != DYN_NIL
                        && entry.key != TOMBSTONE_KEY
                        && !is_weak_collectable(entry.key)
                        && !is_weak_collectable(entry.val)
                    {
                        self.mark_val(entry.key);
                        self.mark_val(entry.val);
                    }
                }
            }
        }
    }

    fn trace_coroutine(&mut self, arena: &GeneralHostArena, co_id: u32) {
        let co = &arena.coroutines[co_id as usize];
        self.mark_val(co.func);
        if let Some(caller) = co.caller_coro {
            self.mark_val(crate::jit::mutator_jit::general::make_tagged(KIND_THREAD, caller));
        }
        if let Some(ev) = co.error_val {
            self.mark_val(ev);
        }
        for &tv in &co.transfer_vals {
            self.mark_val(tv);
        }
        for &arg in &co.saved_call_args {
            self.mark_val(arg);
        }
        for &ca in &co.saved_c_temp_args {
            self.mark_val(ca);
        }
        if co.hook_fn != DYN_NIL {
            self.mark_val(co.hook_fn);
        }
        for &htv in &co.saved_hook_transfer_vals {
            self.mark_val(htv);
        }
        for fm in &co.saved_frame_meta {
            if fm.func_val != 0 && fm.func_val != DYN_NIL {
                self.mark_val(fm.func_val);
            }
        }
        for entry in &co.saved_tbc_stack {
            self.mark_val(entry.val);
        }
        for rf in &co.saved_ret_frames {
            self.mark_val(rf.first);
            for &v in &rf.extra {
                self.mark_val(v);
            }
        }
        for &cell in &co.saved_upval_remap {
            if let Some(slot) = self.upvalues.get_mut(cell as usize) {
                if !*slot {
                    *slot = true;
                    self.mark_val(arena.upvalues[cell as usize]);
                }
            }
        }
        if co.started && co.status != CoroutineStatus::Dead && co.saved_gc_frame_head != 0 {
            self.mark_shadow_chain(co.saved_gc_frame_head as *const GcShadowFrame);
        }
    }

    fn trace_iter(&mut self, arena: &GeneralHostArena, iter_id: u32) {
        match arena.iters[iter_id as usize] {
            JitIterState::Free => {}
            JitIterState::Table { table_id, .. } => {
                if table_id != u32::MAX {
                    self.mark_table(table_id);
                }
            }
            JitIterState::Gmatch { str_id, pat_id, .. } => {
                self.mark_str(str_id);
                self.mark_str(pat_id);
            }
            JitIterState::CustomPairs { iter_fn, state, ctrl_var, .. } => {
                self.mark_val(iter_fn);
                self.mark_val(state);
                self.mark_val(ctrl_var);
            }
        }
    }

    /// Lua 5.4 §2.5.3–2.5.4 atomic weak-clearing and reverse-order finalizer resurrection sequence:
    /// 1. Clear weak values (`"v"` and `"kv"`) BEFORE finalizer resurrection (`gc.lua` lines 304–322).
    /// 2. Separate unmarked `finalizable_objs` in reverse registration order and resurrect them.
    /// 3. Re-run strong + ephemeron mark fixpoint for resurrected graphs.
    /// 4. Mark non-collectable keys/values of surviving `"kv"` entries, then clear all dead weak
    ///    keys/values across `"k"`, `"v"`, and `"kv"` tables.
    pub(super) fn finalize_and_clear_weak(
        &mut self,
        arena: &mut GeneralHostArena,
        proto_children: &[Vec<u32>],
    ) -> Vec<u64> {
        // Phase 2: Clear weak VALUES before finalizer resurrection.
        for i in 0..self.weak_val_tables.len() {
            clear_table_weak_values(arena, self.weak_val_tables[i], self);
        }
        for i in 0..self.weak_kv_tables.len() {
            clear_table_weak_values(arena, self.weak_kv_tables[i], self);
        }

        // Phase 3: Separate unmarked finalizable objects in REVERSE registration order.
        let mut surviving_finalizable = Vec::with_capacity(arena.finalizable_objs.len());
        let mut to_finalize = Vec::new();
        for &obj in &arena.finalizable_objs {
            if self.is_val_marked(obj) {
                surviving_finalizable.push(obj);
            } else {
                // Clear finalizable flag so it won't finalize twice unless re-marked by `setmetatable`.
                match decode_tag(obj) {
                    Some((KIND_TABLE, tid)) if (tid as usize) < arena.tables_len => {
                        arena.tables[tid as usize].flags &= !TBL_FLAG_FINALIZABLE;
                    }
                    Some((KIND_USERDATA, uid)) if (uid as usize) < arena.userdata.len() => {
                        arena.userdata[uid as usize].finalizable = false;
                    }
                    _ => {}
                }
                to_finalize.push(obj);
            }
        }
        arena.finalizable_objs = surviving_finalizable;
        to_finalize.reverse();

        if !to_finalize.is_empty() {
            for &obj in &to_finalize {
                self.mark_val(obj);
            }
            self.trace_to_fixpoint(arena, proto_children);
        }

        // Phase 4: Ensure non-collectable strings/boxed ints in surviving `"kv"` entries stay marked.
        for i in 0..self.weak_kv_tables.len() {
            let tid = self.weak_kv_tables[i];
            let tbl = &arena.tables[tid as usize];
            for entry in &tbl.map {
                if entry.val == DYN_NIL || entry.key == TOMBSTONE_KEY {
                    continue;
                }
                if self.is_val_marked(entry.key) && self.is_val_marked(entry.val) {
                    self.mark_non_collectable_val(entry.key);
                    self.mark_non_collectable_val(entry.val);
                }
            }
        }

        // Phase 5: Clear all remaining dead weak keys and values.
        for i in 0..self.ephemeron_tables.len() {
            clear_table_weak_keys(arena, self.ephemeron_tables[i], self);
        }
        for i in 0..self.weak_val_tables.len() {
            clear_table_weak_values(arena, self.weak_val_tables[i], self);
        }
        for i in 0..self.weak_kv_tables.len() {
            let tid = self.weak_kv_tables[i];
            clear_table_weak_values(arena, tid, self);
            clear_table_weak_keys(arena, tid, self);
        }
        to_finalize
    }
}

fn clear_table_weak_values(arena: &mut GeneralHostArena, tid: u32, marks: &MarkSets) {
    let idx = tid as usize;
    if idx >= arena.tables_len {
        return;
    }
    let mut changed = false;
    let tbl = &mut arena.tables[idx];
    for elem in &mut tbl.array {
        if *elem != DYN_NIL && is_weak_collectable(*elem) && !marks.is_val_marked(*elem) {
            *elem = DYN_NIL;
            changed = true;
        }
    }
    let mut map_changed = false;
    for entry in &mut tbl.map {
        if entry.val != DYN_NIL
            && entry.key != TOMBSTONE_KEY
            && is_weak_collectable(entry.val)
            && !marks.is_val_marked(entry.val)
        {
            entry.key = TOMBSTONE_KEY;
            entry.val = DYN_NIL;
            tbl.tombstones = tbl.tombstones.saturating_add(1);
            map_changed = true;
        }
    }
    if map_changed {
        tbl.map_version = tbl.map_version.wrapping_add(1);
        arena.rebuild_table_map_index(tid);
        arena.refresh_table_mm_cache(tid);
    }
    if changed {
        arena.recompute_table_dense_len(tid);
    }
    if changed || map_changed {
        arena.sync_table_header(tid);
    }
}

fn clear_table_weak_keys(arena: &mut GeneralHostArena, tid: u32, marks: &MarkSets) {
    let idx = tid as usize;
    if idx >= arena.tables_len {
        return;
    }
    let mut map_changed = false;
    let tbl = &mut arena.tables[idx];
    for entry in &mut tbl.map {
        if entry.val != DYN_NIL
            && entry.key != TOMBSTONE_KEY
            && is_weak_collectable(entry.key)
            && !marks.is_val_marked(entry.key)
        {
            entry.key = TOMBSTONE_KEY;
            entry.val = DYN_NIL;
            tbl.tombstones = tbl.tombstones.saturating_add(1);
            map_changed = true;
        }
    }
    if map_changed {
        tbl.map_version = tbl.map_version.wrapping_add(1);
        arena.rebuild_table_map_index(tid);
        arena.refresh_table_mm_cache(tid);
        arena.sync_table_header(tid);
    }
}

/// Drop unmarked dead `userdata` slots in-place, recycling their indices via `free_userdata_slots`.
pub(super) fn sweep_dead_userdata(arena: &mut GeneralHostArena, live_ud: &[bool]) {
    for (uid, ud) in arena.userdata.iter_mut().enumerate() {
        if ud.alive && !live_ud.get(uid).copied().unwrap_or(false) {
            ud.data = None;
            ud.metatable = None;
            ud.user_value = DYN_NIL;
            ud.finalizable = false;
            ud.alive = false;
            ud.generation = ud.generation.wrapping_add(1).max(1);
            arena.free_userdata_slots.push(uid as u32);
        }
    }
}

/// Sweep unmarked dead or never-started suspended coroutines in-place, recycling their indices.
///
/// Started `Suspended` coroutines still hold live native frames on `co.stack` and MUST be unwound
/// via `coroutines::unwind_suspended_coroutine` before calling this sweeper.
fn sweep_dead_coroutines(arena: &mut GeneralHostArena, live_coros: &[bool]) {
    for (cid, co) in arena.coroutines[..arena.coroutines_len].iter_mut().enumerate() {
        if co.alive
            && !live_coros.get(cid).copied().unwrap_or(false)
            && matches!(co.status, CoroutineStatus::Dead | CoroutineStatus::Suspended)
        {
            if co.started && co.status != CoroutineStatus::Dead {
                continue;
            }
            co.alive = false;
            co.func = DYN_NIL;
            co.status = CoroutineStatus::Dead;
            co.force_unwind = false;
            co.caller_coro = None;
            co.caller_call_depth = 0;
            co.saved_in_hook = false;
            co.saved_next_call_is_hook = false;
            co.saved_hook_ftransfer = 0;
            co.saved_hook_ntransfer = 0;
            co.saved_hook_transfer_vals.clear();
            co.started = false;
            co.error_val = None;
            co.transfer_vals.clear();
            co.saved_call_args.clear();
            co.saved_c_temp_args.clear();
            co.saved_vararg_stack.clear();
            co.saved_upval_remap.clear();
            co.saved_upval_trail.clear();
            co.saved_fast_bound_upval_depth = 0;
            co.saved_c_call_depth = 0;
            co.saved_tbc_stack.clear();
            co.saved_ret_frames.clear();
            co.saved_gc_frame_head = 0;
            co.saved_frame_trace.clear();
            co.saved_frame_diag.clear();
            co.saved_frame_meta.clear();
            co.saved_current_line = 0;
            co.saved_diag_hint = 0;
            co.non_yieldable_depth = 0;
            co.error_frames.clear();
            co.hook_fn = DYN_NIL;
            co.hook_mask = 0;
            co.hook_count = 0;
            arena.free_coro_slots.push(cid as u32);
        }
    }
}

/// Drop unmarked dead `io.lines` iterator entries so their underlying files become collectable.
pub(super) fn sweep_dead_line_iters(arena: &mut GeneralHostArena, live: &[bool]) {
    let Some(ref mut io_st) = arena.io_state else {
        return;
    };
    for (idx, it) in io_st.line_iters.iter_mut().enumerate() {
        if it.alive && !live.get(idx).copied().unwrap_or(false) {
            it.file_val = DYN_NIL;
            it.formats.clear();
            it.alive = false;
        }
    }
}

/// Non-moving mark-sweep GC safe to invoke mid-execution from Lua's `collectgarbage("collect")`.
///
/// Roots all live shadow-stack frames (`ctx.gc_frame_head`), active call arguments, return slots,
/// coroutines, and VM globals; clears weak tables and ephemerons; drops dead userdata & dead table
/// buffers; and returns the resurrected finalizable objects in reverse registration order so the
/// caller can run their `__gc` metamethods cleanly.
fn prune_dead_setlocal_pins(ctx: &JitMutatorContext, arena: &mut GeneralHostArena) {
    if arena.gc_state.setlocal_pinned_old.is_empty() {
        return;
    }
    let mut live_frames: Vec<usize> = Vec::new();
    let mut collect_chain = |mut head: *const GcShadowFrame| {
        let mut steps = 0usize;
        while !head.is_null() && steps < 4_096 {
            live_frames.push(head as usize);
            // SAFETY: Every `GcShadowFrame` on active/suspended chains lives on an active frame.
            head = unsafe { (*head).prev };
            steps += 1;
        }
    };
    collect_chain(ctx.gc_frame_head);
    for co in &arena.coroutines {
        if co.started && co.status != CoroutineStatus::Dead && co.saved_gc_frame_head != 0 {
            collect_chain(co.saved_gc_frame_head as *const GcShadowFrame);
        }
    }
    arena.gc_state.setlocal_pinned_old.retain(|(addr, _)| live_frames.contains(addr));
}

fn collect_garbage_in_place_inner(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
) -> (Vec<u64>, Vec<bool>, Vec<usize>) {
    arena.call_depth = ctx.call_depth as usize;
    arena.gc_state.step_accum_kb = 0;
    let empty_pins = HashSet::new();
    let mut marks = MarkSets::new(arena, &empty_pins, &empty_pins);
    // Mid-execution does not relocate strings or protos; keep const prefix & all protos marked
    // unless a closure is unreferenced.
    for slot in marks.strings.iter_mut().take(arena.const_str_count.min(arena.strings_len)) {
        *slot = true;
    }
    prune_dead_setlocal_pins(ctx, arena);
    marks.mark_common_roots(arena, None);
    marks.mark_shadow_chain(ctx.gc_frame_head);
    let trace_depth = arena.call_depth.min(arena.frame_trace.len());
    for &entry in &arena.frame_trace[..trace_depth] {
        let raw_tag = (entry & 0xFFFF_FFFF) as u32;
        if (raw_tag & crate::jit::mutator_jit::general::vm_meta::FRAME_TAG_BUILTIN_BIT) == 0 {
            let clean =
                raw_tag & !crate::jit::mutator_jit::general::vm_meta::FRAME_TAG_LUA_FLAGS_MASK;
            if clean != crate::jit::mutator_jit::general::vm_meta::FRAME_TAG_MAIN_CHUNK {
                marks.mark_proto(clean);
            }
        }
    }

    // Mark active mid-call transient registers & buffers.
    for &arg in &arena.call_args {
        marks.mark_val(arg);
    }
    for &ret in &arena.multi_rets {
        marks.mark_val(ret);
    }
    if let Some(ev) = arena.dynamic_error_val {
        marks.mark_val(ev);
    }
    marks.mark_val(arena.last_return_val);
    if let Some(cv) = arena.custom_input_val {
        marks.mark_val(cv);
    }
    marks.mark_val(ctx.last_iter_closer);
    if let Some(rc) = arena.running_coro {
        marks.mark_val(crate::jit::mutator_jit::general::make_tagged(KIND_THREAD, rc));
    }
    // Active `ForIn` loop iterator slots (`Table`/`CustomPairs`) are held in raw integer registers
    // until loop exit, so keep them rooted here; `Gmatch`/`Utf8Codes` are traced via closures.
    for (idx, it) in arena.iters.iter().enumerate() {
        if matches!(it, JitIterState::Table { .. } | JitIterState::CustomPairs { .. }) {
            if let Some(slot) = marks.iters.get_mut(idx) {
                if !*slot {
                    *slot = true;
                    marks.iter_work.push(idx as u32);
                }
            }
        }
    }

    marks.trace_to_fixpoint(arena, &[]);
    // Resurrect unreachable started `Suspended` coroutines *before* weak-table clearing,
    // finalizer collection, or sweeping so their `saved_*` stacks, call args, and `<close>`
    // variables stay live while `unwind_suspended_coroutine` executes Lua `__close` handlers.
    // The unwound `Dead` slots are reclaimed on the next GC cycle unless re-referenced.
    let dead_started_coros: Vec<usize> = arena.coroutines[..arena.coroutines_len]
        .iter()
        .enumerate()
        .filter(|&(cid, co)| {
            co.alive
                && co.started
                && co.status == CoroutineStatus::Suspended
                && !marks.coroutines.get(cid).copied().unwrap_or(false)
        })
        .map(|(cid, _)| cid)
        .collect();
    if !dead_started_coros.is_empty() {
        for &cid in &dead_started_coros {
            marks.mark_val(crate::jit::mutator_jit::general::make_tagged(KIND_THREAD, cid as u32));
        }
        marks.trace_to_fixpoint(arena, &[]);
    }
    let to_finalize = marks.finalize_and_clear_weak(arena, &[]);

    // Sweep dead tables and dead dynamic strings in-place (non-moving) so `collectgarbage("count")`
    // accurately reflects freed memory without invalidating any live `DynVal` handles.
    sweep_dead_tables_and_strings_in_place(arena, &marks);
    sweep_dead_userdata(arena, &marks.userdata);
    if dead_started_coros.is_empty() {
        sweep_dead_coroutines(arena, &marks.coroutines);
    }
    sweep_dead_line_iters(arena, &marks.line_iters);
    arena.gc_state.needs_compact = true;
    ctx.sync_arena_descriptors(arena);
    (to_finalize, marks.coroutines, dead_started_coros)
}

fn sweep_dead_tables_and_strings_in_place(arena: &mut GeneralHostArena, marks: &MarkSets) {
    let mut freed_bytes = 0usize;
    for tid in 0..arena.tables_len {
        if !marks.tables[tid] {
            let tbl = &mut arena.tables[tid];
            freed_bytes = freed_bytes
                .saturating_add(tbl.array.len().saturating_mul(8))
                .saturating_add(tbl.map.len().saturating_mul(16));
            tbl.array.clear();
            tbl.array.shrink_to_fit();
            tbl.map.clear();
            tbl.map.shrink_to_fit();
            tbl.map_index.clear();
            tbl.map_index.shrink_to_fit();
            tbl.has_sparse_tail = false;
            tbl.array_high_water = 0;
            tbl.metatable = None;
            tbl.mm_index = DYN_NIL;
            tbl.mm_arith = [DYN_NIL; 7];
            tbl.has_protected_mt = false;
            tbl.flags = crate::jit::mutator_jit::general::fast_types::TBL_FLAG_SWEPT;
            tbl.tombstones = 0;
            arena.sync_table_header(tid as u32);
        }
    }
    for sid in arena.const_str_count..arena.strings_len {
        if !marks.strings[sid] && !arena.strings[sid].is_empty() {
            freed_bytes = freed_bytes.saturating_add(arena.strings[sid].len());
            arena.strings[sid].clear();
            arena.strings[sid].shrink_to_fit();
            arena.sync_str_desc(sid);
        }
    }
    arena.release_total_bytes(freed_bytes);
}

/// Alias-free `ctx_ptr` entry point for mid-execution non-moving GC that also cleanly unwinds any
/// unreachable suspended coroutine fiber stacks before recycling their slots.
pub(crate) fn collect_garbage_in_place_ctx(ctx_ptr: *mut JitMutatorContext) -> Vec<u64> {
    let (to_finalize, coro_marks, dead_started_coros) = {
        // SAFETY: `ctx_ptr` points to the live `JitMutatorContext` at a GC safepoint or builtin.
        let Some((ctx, _, arena)) =
            (unsafe { crate::jit::mutator_jit::general::runtime::ctx_and_arena(ctx_ptr) })
        else {
            return Vec::new();
        };
        collect_garbage_in_place_inner(ctx, arena)
    };
    if !dead_started_coros.is_empty() {
        for cid in dead_started_coros {
            crate::jit::mutator_jit::general::coroutines::unwind_suspended_coroutine(ctx_ptr, cid);
        }
        if let Some((ctx, _, arena)) =
            // SAFETY: `ctx_ptr` remains valid after coroutine fiber unwinds complete.
            unsafe { crate::jit::mutator_jit::general::runtime::ctx_and_arena(ctx_ptr) }
        {
            sweep_dead_coroutines(arena, &coro_marks);
            ctx.sync_arena_descriptors(arena);
        }
    }
    to_finalize
}
