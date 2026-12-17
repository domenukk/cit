//! Adaptive Tier-0 IR interpreter fast-path, lazy Cranelift JIT promotion, and prototype
//! reclamation for [`Lua::eval`], [`Lua::exec`], and [`Lua::load_chunk`].

use std::sync::Arc;

use super::func::{compile_and_store_sub_funcs, find_returned_proto};
use super::gc::{freeze_live_strings, intern_vm_const_str};
use super::{Lua, LuaChunkId};
use crate::jit::compile_stack::with_compile_stack;
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
use crate::jit::mutator_jit::general::codegen::vm_link::compile_single_promoted_sub_func;
use crate::jit::mutator_jit::general::interp::INTERP_SUBFUNC_BIT;
use crate::jit::mutator_jit::general::lower::lower_general_lua_program_with_options;
use crate::jit::mutator_jit::general::opt::optimize_general_program;
use crate::jit::mutator_jit::general::rebase::{
    collect_child_protos_in_stmts, compute_vm_chunk_captured_upvals, rebase_general_program,
    rebase_sub_func_ir,
};
use crate::jit::mutator_jit::general::vm_meta::ProtoDebugInfo;
use crate::jit::mutator_jit::general::{
    decode_tag, make_tagged, GeneralExpr, GeneralFuncIr, GeneralHostArena, GeneralIrProgram,
    GeneralStmt, DYN_NIL, KIND_CLOSURE, KIND_STR,
};
use crate::jit::mutator_jit::lua_parser::{LuaAstExpr, LuaAstStmt};
use crate::jit::mutator_jit::{JitMutatorContext, JitMutatorError};
use crate::lua::table::LuaError;

fn empty_func_ir() -> GeneralFuncIr {
    GeneralFuncIr {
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
        stmts: Vec::new(),
    }
}

#[inline]
pub(super) fn is_empty_sub_func(sf: &GeneralFuncIr) -> bool {
    sf.stmts.is_empty() && sf.local_upvals.is_empty() && sf.param_upvals.is_empty()
}

#[inline]
pub(super) fn is_slow_call_sub_func(sf: &GeneralFuncIr) -> bool {
    sf.is_vararg
        || !sf.local_upvals.is_empty()
        || !sf.param_upvals.is_empty()
        || crate::jit::mutator_jit::general::stmts_have_tail_call(&sf.stmts)
}

pub(super) fn func_ir_has_loop(stmts: &[GeneralStmt]) -> bool {
    stmts.iter().any(|stmt| match stmt {
        GeneralStmt::While { .. }
        | GeneralStmt::RepeatUntil { .. }
        | GeneralStmt::ForRange { .. }
        | GeneralStmt::ForIn { .. }
        | GeneralStmt::Goto(_) => true,
        GeneralStmt::If { then_body, else_body, .. } => {
            func_ir_has_loop(then_body) || func_ir_has_loop(else_body)
        }
        GeneralStmt::IfPreambleNotHydrated(body) => func_ir_has_loop(body),
        _ => false,
    })
}

impl Lua {
    pub(super) fn eval_or_exec_stmts<R>(
        &mut self,
        stmts: Vec<LuaAstStmt>,
        chunk_name: &str,
        fuel: u32,
        convert: impl FnOnce(&JitMutatorContext, &GeneralHostArena, u64) -> Result<R, LuaError>,
    ) -> Result<R, LuaError> {
        let (mut ir, mut raw_main, mut raw_subs) = with_compile_stack(|| {
            let mut gen_ir = lower_general_lua_program_with_options(&[], &[], &stmts, None, false)?;
            let rm = gen_ir.main_func.clone();
            let mut rs = gen_ir.sub_funcs.clone();
            optimize_general_program(&mut gen_ir);
            if gen_ir.sub_funcs.len() > rs.len() {
                rs.extend_from_slice(&gen_ir.sub_funcs[rs.len()..]);
            }
            Ok::<_, JitMutatorError>((gen_ir, rm, rs))
        })?;

        let has_loop = func_ir_has_loop(&ir.main_func.stmts);
        let has_closures = !collect_child_protos_in_stmts(&ir.main_func.stmts).is_empty();

        // Path 1: One-shot loopless chunk with zero upvalues and zero escaping closures.
        // Executes directly through `interp.rs` with zero Cranelift compile, zero `code_store`
        // slots, zero `sub_func_ptrs` growth, and zero pinned `const_intern` entries.
        if !has_loop && !has_closures && ir.num_upvalues == 0 {
            let chunk_consts = core::mem::take(&mut ir.constants);
            let saved_temp_roots = self.arena.gc_state.c_temp_args.len();
            let const_map = match self.map_ephemeral_constants(&chunk_consts) {
                Ok(m) => m,
                Err(e) => {
                    self.arena.gc_state.c_temp_args.truncate(saved_temp_roots);
                    return Err(e);
                }
            };
            rebase_general_program(&mut ir, &const_map, 0, 0);
            rebase_sub_func_ir(&mut raw_main, &const_map, 0, 0);
            let mut cdi = ProtoDebugInfo::for_chunk(chunk_name);
            cdi.func_ir = Some(Arc::new(raw_main));
            self.arena.active_chunk_debug = Some(cdi);
            let res = self.run_interpreted_chunk_with(&ir.main_func, fuel, convert);
            self.arena.gc_state.c_temp_args.truncate(saved_temp_roots);
            self.arena.active_chunk_debug = None;
            return res;
        }

        // Path 2: Loopless top-level chunk defining closures/upvalues (e.g. `function foo(...) ... end`).
        // Registers loopless sub-functions at Tier-0 (`INTERP_SUBFUNC_BIT`) for lazy JIT promotion
        // and runs the one-shot chunk body directly in `interp.rs` without leaking a chunk slot.
        if !has_loop {
            let chunk_consts = core::mem::take(&mut ir.constants);
            let const_map = self.intern_pinned_chunk_constants(&chunk_consts)?;
            let upval_base = self.alloc_chunk_upvalues(ir.num_upvalues);
            let proto_base = self.arena.sub_func_ptrs.len() as u32;
            rebase_general_program(&mut ir, &const_map, upval_base, proto_base);
            rebase_sub_func_ir(&mut raw_main, &const_map, upval_base, proto_base);
            for rsf in &mut raw_subs {
                rebase_sub_func_ir(rsf, &const_map, upval_base, proto_base);
            }
            if self.config.jit_threshold == 0 {
                self.compile_and_append_sub_funcs(
                    &ir, &raw_subs, proto_base, upval_base, chunk_name, None,
                )?;
            } else {
                self.register_tier0_or_loop_sub_funcs(
                    &ir, &raw_subs, proto_base, upval_base, chunk_name, None,
                )?;
            }
            let mut cdi = ProtoDebugInfo::for_chunk(chunk_name);
            cdi.func_ir = Some(Arc::new(raw_main));
            self.arena.active_chunk_debug = Some(cdi);
            let res = self.run_interpreted_chunk_with(&ir.main_func, fuel, convert);
            self.arena.active_chunk_debug = None;
            return res;
        }

        // Path 3: Chunk with a top-level loop — compile with Cranelift JIT (after direct `opt_sra`
        // optimization on `ir.main_func`), run once, then immediately reclaim the one-shot entry slot.
        let main_body = core::mem::replace(&mut ir.main_func, empty_func_ir());
        let raw_entry = ir.sub_funcs.len() as u32;
        ir.sub_funcs.push(main_body);
        raw_subs.push(raw_main);
        ir.main_func
            .stmts
            .push(GeneralStmt::Return(vec![GeneralExpr::ClosureNew { proto_id: raw_entry }]));

        let chunk_consts = core::mem::take(&mut ir.constants);
        let const_map = self.intern_pinned_chunk_constants(&chunk_consts)?;
        let upval_base = self.alloc_chunk_upvalues(ir.num_upvalues);
        let proto_base = self.arena.sub_func_ptrs.len() as u32;
        rebase_general_program(&mut ir, &const_map, upval_base, proto_base);
        for rsf in &mut raw_subs {
            rebase_sub_func_ir(rsf, &const_map, upval_base, proto_base);
        }
        self.compile_and_append_sub_funcs(
            &ir,
            &raw_subs,
            proto_base,
            upval_base,
            chunk_name,
            Some(raw_entry),
        )?;

        let entry_pid = proto_base.saturating_add(raw_entry);
        let res =
            self.run_callable_in_vm_with(make_tagged(KIND_CLOSURE, entry_pid), &[], fuel, convert);
        self.reclaim_one_shot_entry_proto(entry_pid);
        res
    }

    pub(super) fn compile_chunk_stmts(
        &mut self,
        stmts: Vec<LuaAstStmt>,
        chunk_name: &str,
    ) -> Result<LuaChunkId, LuaError> {
        let assigns_env =
            crate::jit::mutator_jit::general::lower::stmts_assign_ident(&stmts, "_ENV");
        let mut body = Vec::with_capacity(stmts.len() + 2);
        body.push(LuaAstStmt::Line(0));
        body.extend(stmts);
        body.push(LuaAstStmt::Line(0));
        let wrapper = vec![LuaAstStmt::Return(Some(LuaAstExpr::FuncLit {
            params: Vec::new(),
            is_vararg: true,
            body,
        }))];
        let (mut ir, mut raw_subs) = with_compile_stack(|| {
            let mut gen_ir =
                crate::jit::mutator_jit::general::lower::lower_general_lua_program_full(
                    &[],
                    &[],
                    &wrapper,
                    None,
                    false,
                    assigns_env,
                )?;
            let mut rs = gen_ir.sub_funcs.clone();
            optimize_general_program(&mut gen_ir);
            if gen_ir.sub_funcs.len() > rs.len() {
                rs.extend_from_slice(&gen_ir.sub_funcs[rs.len()..]);
            }
            Ok::<_, JitMutatorError>((gen_ir, rs))
        })?;

        let raw_entry = find_returned_proto(&ir.main_func.stmts)?;
        let chunk_consts = core::mem::take(&mut ir.constants);
        let const_map = self.intern_pinned_chunk_constants(&chunk_consts)?;
        let upval_base = self.alloc_chunk_upvalues(ir.num_upvalues);
        if assigns_env {
            if let (Some(gid), Some(&env_cell)) =
                (self.arena.global_env_table_id, self.arena.upval_remap.get(upval_base as usize))
            {
                self.arena.upvalues[env_cell as usize] =
                    make_tagged(crate::jit::mutator_jit::general::KIND_TABLE, gid);
            }
        }
        let proto_base = self.arena.sub_func_ptrs.len() as u32;
        rebase_general_program(&mut ir, &const_map, upval_base, proto_base);
        for rsf in &mut raw_subs {
            rebase_sub_func_ir(rsf, &const_map, upval_base, proto_base);
        }
        self.compile_and_append_sub_funcs(
            &ir,
            &raw_subs,
            proto_base,
            upval_base,
            chunk_name,
            Some(raw_entry),
        )?;

        let entry_pid = proto_base.saturating_add(raw_entry);
        self.pinned_chunk_protos.insert(entry_pid);
        Ok(LuaChunkId(entry_pid))
    }

    /// Allocates ephemeral chunk string constants while immediately rooting each allocated tag
    /// in `arena.gc_state.c_temp_args` so a mid-loop `self.gc()` (moving mark-compact) keeps
    /// every earlier constant alive and remaps its string ID in-place.
    fn map_ephemeral_constants(&mut self, chunk_consts: &[Vec<u8>]) -> Result<Vec<u32>, LuaError> {
        let base_root = self.arena.gc_state.c_temp_args.len();
        for bytes in chunk_consts {
            if let Some(&sid) = self.const_intern.get(bytes) {
                self.arena.gc_state.c_temp_args.push(make_tagged(KIND_STR, sid));
                continue;
            }
            let mut val = self.arena.alloc_bytes(bytes);
            if self.arena.oom_raised {
                self.arena.oom_raised = false;
                self.gc();
                val = self.arena.alloc_bytes(bytes);
                if self.arena.oom_raised {
                    self.arena.oom_raised = false;
                    return Err(JitMutatorError::RuntimeError(String::from("not enough memory")));
                }
            }
            if !matches!(decode_tag(val), Some((KIND_STR, _))) {
                return Err(JitMutatorError::RuntimeError(String::from("not enough memory")));
            }
            self.arena.gc_state.c_temp_args.push(val);
        }
        let mut const_map = Vec::with_capacity(chunk_consts.len());
        for &rooted in &self.arena.gc_state.c_temp_args[base_root..] {
            let Some((KIND_STR, sid)) = decode_tag(rooted) else {
                return Err(JitMutatorError::RuntimeError(String::from("not enough memory")));
            };
            const_map.push(sid);
        }
        Ok(const_map)
    }

    fn intern_pinned_chunk_constants(
        &mut self,
        chunk_consts: &[Vec<u8>],
    ) -> Result<Vec<u32>, LuaError> {
        let mut const_map = Vec::with_capacity(chunk_consts.len());
        for bytes in chunk_consts {
            let sid = intern_vm_const_str(
                &mut self.arena,
                &mut self.const_intern,
                &mut self.pinned_const_sids,
                bytes,
            )?;
            const_map.push(sid);
        }
        Ok(const_map)
    }

    fn alloc_chunk_upvalues(&mut self, chunk_upvals: u32) -> u32 {
        let upval_base = self.arena.upval_remap.len() as u32;
        for _ in 0..chunk_upvals {
            let cell = self.arena.upvalues.len() as u32;
            self.arena.upvalues.push(DYN_NIL);
            self.arena.upval_remap.push(cell);
        }
        upval_base
    }

    fn compile_and_append_sub_funcs(
        &mut self,
        ir: &GeneralIrProgram,
        raw_subs: &[GeneralFuncIr],
        proto_base: u32,
        upval_base: u32,
        chunk_name: &str,
        main_sub_idx: Option<u32>,
    ) -> Result<(), LuaError> {
        let interp_base = self.arena.interp_sub_funcs.len();
        let linked = with_compile_stack(|| {
            let arena_ref = &mut *self.arena;
            let const_slice = &arena_ref.strings[..arena_ref.const_str_count];
            compile_and_store_sub_funcs(
                ir,
                const_slice,
                arena_ref.dedup_const_str_count,
                &mut arena_ref.static_tables,
                (proto_base, interp_base, Some(upval_base)),
                &mut self.code_store,
            )
        })?;
        for (i, (&va, &slow)) in linked.is_vararg.iter().zip(linked.is_slow_call.iter()).enumerate()
        {
            let gpid = (proto_base as usize) + i;
            if gpid < 64 {
                if va {
                    self.arena.vararg_func_mask |= 1u64 << gpid;
                }
                if slow {
                    self.slow_call_mask |= 1u64 << gpid;
                }
            }
        }
        for (i, sf) in ir.sub_funcs.iter().enumerate() {
            let gpid = proto_base.saturating_add(i as u32);
            let dbg_sf = raw_subs.get(i).unwrap_or(sf);
            self.proto_children.push(collect_child_protos_in_stmts(&dbg_sf.stmts));
            let mut dinfo = if main_sub_idx == Some(i as u32) {
                ProtoDebugInfo::for_chunk(chunk_name)
            } else {
                ProtoDebugInfo::for_func_span(
                    chunk_name,
                    sf.debug_name.clone(),
                    sf.linedefined,
                    sf.lastlinedefined,
                )
            };
            dinfo.upval_names = linked.captured_upvals[i]
                .iter()
                .map(|&u| {
                    u.checked_sub(upval_base)
                        .and_then(|rel| ir.upval_names.get(rel as usize))
                        .cloned()
                        .unwrap_or_default()
                })
                .collect();
            dinfo.func_ir = Some(Arc::new(dbg_sf.clone()));
            self.arena.proto_debug_info.push(dinfo);
            if (linked.fn_ptrs[i] & INTERP_SUBFUNC_BIT) != 0 {
                self.arena.interp_proto_ids.push(gpid);
                self.arena.interp_call_counts.push(0);
            }
        }
        self.arena.sub_func_ptrs.extend_from_slice(&linked.fn_ptrs);
        self.arena.vararg_subfuncs.extend_from_slice(&linked.is_vararg);
        self.arena.slow_call_subfuncs.extend_from_slice(&linked.is_slow_call);
        self.arena.proto_captured_upvals.extend(linked.captured_upvals);
        self.arena.interp_sub_funcs.extend(linked.interp_funcs);
        Ok(())
    }

    fn register_tier0_or_loop_sub_funcs(
        &mut self,
        ir: &GeneralIrProgram,
        raw_subs: &[GeneralFuncIr],
        proto_base: u32,
        upval_base: u32,
        chunk_name: &str,
        main_sub_idx: Option<u32>,
    ) -> Result<(), LuaError> {
        #[cfg(all(feature = "jit", target_family = "wasm"))]
        {
            let any_loop =
                ir.sub_funcs.iter().any(|sf| !is_empty_sub_func(sf) && func_ir_has_loop(&sf.stmts));
            if any_loop {
                return self.compile_and_append_sub_funcs(
                    ir,
                    raw_subs,
                    proto_base,
                    upval_base,
                    chunk_name,
                    main_sub_idx,
                );
            }
        }
        let captured = compute_vm_chunk_captured_upvals(ir, proto_base, Some(upval_base));
        #[cfg(all(feature = "jit", not(target_family = "wasm")))]
        let total_upvals = self.arena.upval_remap.len() as u32;
        for (i, (sf, cap)) in ir.sub_funcs.iter().zip(captured).enumerate() {
            let gpid = (proto_base as usize) + i;
            let dbg_sf = raw_subs.get(i).unwrap_or(sf);
            let children = collect_child_protos_in_stmts(&dbg_sf.stmts);
            let va = sf.is_vararg;
            let (fn_ptr, slow) = if is_empty_sub_func(sf) {
                if !is_empty_sub_func(dbg_sf) {
                    self.push_tier0_interp_proto(gpid as u32, dbg_sf)
                } else {
                    self.code_store.extend_empty(1);
                    (0usize, is_slow_call_sub_func(sf))
                }
            } else {
                #[cfg(all(feature = "jit", not(target_family = "wasm")))]
                if func_ir_has_loop(&sf.stmts) {
                    let slot = with_compile_stack(|| {
                        let arena_ref = &mut *self.arena;
                        let const_slice = &arena_ref.strings[..arena_ref.const_str_count];
                        compile_single_promoted_sub_func(
                            sf,
                            total_upvals,
                            &cap,
                            const_slice,
                            arena_ref.dedup_const_str_count,
                            &mut arena_ref.static_tables,
                            gpid as u32,
                        )
                    })?;
                    let addr = slot.as_ptr() as usize;
                    self.code_store.set_native_slot(gpid, slot);
                    (addr, is_slow_call_sub_func(sf))
                } else {
                    self.push_tier0_interp_proto(gpid as u32, sf)
                }
                #[cfg(any(not(feature = "jit"), target_family = "wasm"))]
                {
                    self.push_tier0_interp_proto(gpid as u32, sf)
                }
            };
            if gpid < 64 {
                if va {
                    self.arena.vararg_func_mask |= 1u64 << gpid;
                }
                if slow {
                    self.slow_call_mask |= 1u64 << gpid;
                }
            }
            let mut dinfo = if main_sub_idx == Some(i as u32) {
                ProtoDebugInfo::for_chunk(chunk_name)
            } else {
                ProtoDebugInfo::for_func_span(
                    chunk_name,
                    sf.debug_name.clone(),
                    sf.linedefined,
                    sf.lastlinedefined,
                )
            };
            dinfo.upval_names = cap
                .iter()
                .map(|&u| {
                    u.checked_sub(upval_base)
                        .and_then(|rel| ir.upval_names.get(rel as usize))
                        .cloned()
                        .unwrap_or_default()
                })
                .collect();
            self.arena.sub_func_ptrs.push(fn_ptr);
            self.arena.vararg_subfuncs.push(va);
            self.arena.slow_call_subfuncs.push(slow);
            self.arena.proto_captured_upvals.push(cap);
            dinfo.func_ir = Some(Arc::new(dbg_sf.clone()));
            self.arena.proto_debug_info.push(dinfo);
            self.proto_children.push(children);
        }
        Ok(())
    }

    fn push_tier0_interp_proto(&mut self, gpid: u32, sf: &GeneralFuncIr) -> (usize, bool) {
        let interp_idx = self.arena.interp_sub_funcs.len();
        self.arena.interp_sub_funcs.push(Arc::new(sf.clone()));
        self.arena.interp_proto_ids.push(gpid);
        self.arena.interp_call_counts.push(0);
        self.code_store.extend_empty(1);
        (INTERP_SUBFUNC_BIT | interp_idx, true)
    }

    fn run_interpreted_chunk_with<R>(
        &mut self,
        func: &GeneralFuncIr,
        fuel: u32,
        convert: impl FnOnce(&JitMutatorContext, &GeneralHostArena, u64) -> Result<R, LuaError>,
    ) -> Result<R, LuaError> {
        let start_fuel = i64::from(fuel.max(1));
        self.arena.jit_threshold = self.config.jit_threshold;
        let (out, next_seed, remaining_fuel) = {
            let mut call_guard = self.runtime_state.begin_call(
                &mut self.arena,
                Some(&self.host),
                self.seed,
                self.slow_call_mask,
                fuel,
            );
            let res = call_guard.invoke_interpreted_chunk(func, fuel);
            let next_seed = call_guard.ctx().seed;
            let remaining_fuel = call_guard.ctx().fuel;
            let out = res.and_then(|first| convert(call_guard.ctx(), call_guard.arena(), first));
            (out, next_seed, remaining_fuel)
        };
        self.seed = next_seed;
        self.last_fuel_used =
            start_fuel.saturating_sub(remaining_fuel.max(0)).clamp(0, i64::from(u32::MAX)) as u32;
        self.sync_after_dynamic_loads();
        freeze_live_strings(&mut self.arena);
        self.promote_hot_interp_protos();
        self.maybe_auto_gc();
        out
    }

    pub(super) fn promote_hot_interp_protos(&mut self) {
        if self.arena.hot_interp_protos.is_empty() {
            return;
        }
        let hot = core::mem::take(&mut self.arena.hot_interp_protos);
        #[cfg(any(not(feature = "jit"), target_family = "wasm"))]
        {
            let _ = hot;
        }
        #[cfg(all(feature = "jit", not(target_family = "wasm")))]
        {
            let total_upvals = self.arena.upval_remap.len() as u32;
            for gpid in hot {
                let idx = gpid as usize;
                let Some(&cur_ptr) = self.arena.sub_func_ptrs.get(idx) else {
                    continue;
                };
                if (cur_ptr & INTERP_SUBFUNC_BIT) == 0 {
                    continue;
                }
                let interp_idx = cur_ptr & !INTERP_SUBFUNC_BIT;
                let Some(sf) = self.arena.interp_sub_funcs.get(interp_idx).cloned() else {
                    continue;
                };
                let cap = self.arena.proto_captured_upvals.get(idx).cloned().unwrap_or_default();
                let compiled = with_compile_stack(|| {
                    let arena_ref = &mut *self.arena;
                    let const_slice = &arena_ref.strings[..arena_ref.const_str_count];
                    compile_single_promoted_sub_func(
                        &sf,
                        total_upvals,
                        &cap,
                        const_slice,
                        arena_ref.dedup_const_str_count,
                        &mut arena_ref.static_tables,
                        gpid,
                    )
                });
                if let Ok(slot) = compiled {
                    if let Some(pid_slot) = self.arena.interp_proto_ids.get_mut(interp_idx) {
                        *pid_slot = u32::MAX;
                    }
                    let fn_ptr = slot.as_ptr() as usize;
                    let is_slow = is_slow_call_sub_func(&sf);
                    self.code_store.set_native_slot(idx, slot);
                    self.arena.sub_func_ptrs[idx] = fn_ptr;
                    if let Some(slow_slot) = self.arena.slow_call_subfuncs.get_mut(idx) {
                        *slow_slot = is_slow;
                    }
                    if idx < 64 {
                        if is_slow {
                            self.slow_call_mask |= 1u64 << idx;
                        } else {
                            self.slow_call_mask &= !(1u64 << idx);
                        }
                    }
                    self.arena.interp_sub_funcs[interp_idx] = Arc::new(empty_func_ir());
                }
            }
            self.trim_trailing_dead_interp_slots();
        }
    }

    fn reclaim_one_shot_entry_proto(&mut self, entry_pid: u32) {
        let idx = entry_pid as usize;
        if idx >= self.arena.sub_func_ptrs.len()
            || self.arena.gc_state.escaped_frame_protos.contains(&entry_pid)
        {
            return;
        }
        self.code_store.release_slot(idx);
        let cur_ptr = self.arena.sub_func_ptrs[idx];
        if (cur_ptr & INTERP_SUBFUNC_BIT) != 0 {
            let interp_idx = cur_ptr & !INTERP_SUBFUNC_BIT;
            if let Some(slot) = self.arena.interp_proto_ids.get_mut(interp_idx) {
                *slot = u32::MAX;
            }
            if let Some(slot) = self.arena.interp_sub_funcs.get_mut(interp_idx) {
                *slot = Arc::new(empty_func_ir());
            }
        }
        self.arena.sub_func_ptrs[idx] = 0;
        if let Some(cap) = self.arena.proto_captured_upvals.get_mut(idx) {
            cap.clear();
        }
        if let Some(ch) = self.proto_children.get_mut(idx) {
            ch.clear();
        }
        if idx < 64 {
            self.arena.vararg_func_mask &= !(1u64 << idx);
            self.slow_call_mask &= !(1u64 << idx);
        }
        self.trim_trailing_dead_protos();
        self.trim_trailing_dead_interp_slots();
    }

    pub(super) fn reclaim_dead_protos(&mut self, live_protos: &[bool]) {
        for (pid, &live) in live_protos.iter().enumerate() {
            if live {
                continue;
            }
            self.arena.gc_state.escaped_frame_protos.remove(&(pid as u32));
            self.code_store.release_slot(pid);
            let cur_ptr = self.arena.sub_func_ptrs.get(pid).copied().unwrap_or(0);
            if (cur_ptr & INTERP_SUBFUNC_BIT) != 0 {
                let interp_idx = cur_ptr & !INTERP_SUBFUNC_BIT;
                if let Some(slot) = self.arena.interp_proto_ids.get_mut(interp_idx) {
                    *slot = u32::MAX;
                }
                if let Some(slot) = self.arena.interp_sub_funcs.get_mut(interp_idx) {
                    *slot = Arc::new(empty_func_ir());
                }
            }
            if let Some(ptr) = self.arena.sub_func_ptrs.get_mut(pid) {
                *ptr = 0;
            }
            if let Some(cap) = self.arena.proto_captured_upvals.get_mut(pid) {
                cap.clear();
            }
            if let Some(ch) = self.proto_children.get_mut(pid) {
                ch.clear();
            }
            if let Some(sids) = self.arena.dynamic_proto_const_sids.get_mut(pid) {
                *sids = std::sync::Arc::from([]);
            }
            if pid < 64 {
                self.arena.vararg_func_mask &= !(1u64 << pid);
                self.slow_call_mask &= !(1u64 << pid);
            }
        }
        self.trim_trailing_dead_protos();
        self.trim_trailing_dead_interp_slots();
    }

    fn trim_trailing_dead_protos(&mut self) {
        while self.arena.sub_func_ptrs.last() == Some(&0) {
            let pid = self.arena.sub_func_ptrs.len() - 1;
            if self.pinned_chunk_protos.contains(&(pid as u32)) {
                break;
            }
            self.arena.sub_func_ptrs.pop();
            self.arena.vararg_subfuncs.pop();
            self.arena.slow_call_subfuncs.pop();
            self.arena.proto_captured_upvals.pop();
            self.arena.proto_debug_info.pop();
            self.proto_children.pop();
        }
        if self.arena.dynamic_proto_const_sids.len() > self.arena.sub_func_ptrs.len() {
            self.arena.dynamic_proto_const_sids.truncate(self.arena.sub_func_ptrs.len());
        }
        self.code_store.trim_tail(self.arena.sub_func_ptrs.len());
    }

    fn trim_trailing_dead_interp_slots(&mut self) {
        while self.arena.interp_proto_ids.last() == Some(&u32::MAX) {
            self.arena.interp_proto_ids.pop();
            self.arena.interp_sub_funcs.pop();
            self.arena.interp_call_counts.pop();
        }
    }
}
